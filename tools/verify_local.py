#!/usr/bin/env python3
"""Run a named local verification profile from any directory."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import platform
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time
from xml.etree import ElementTree

if __package__:
    from . import suite_queue
else:
    import suite_queue


ROOT = Path(__file__).resolve().parents[1]
PROFILES = ("quick", "standard", "integration", "performance", "release")
RESERVED = {"integration", "performance", "release"}

QUICK = ("verify_local", "modes", "ckpt_never_overwrite", "suite_games", "bank_split")
STANDARD = QUICK + (
    "model", "trainer", "suite_splits", "suite_queue", "training_audit", "readme_markdown",
)
INTEGRATION = STANDARD + (
    "backgammon_engine", "collect_positions", "collect_siblings", "distill",
    "gm_tooling", "training_dashboard", "apple_silicon_pipeline", "tier_b_pipeline",
)

BENCH_MODELS = (
    "cubeless_money_512_512_256_256.bin", "cubeless_prob5_512_512_256_256.bin",
    "cubeful_money_512_512_256_256.bin",
)
PERFORMANCE_ASSETS = BENCH_MODELS + (
    "bg_bearoff_c.bin", "experimental/cubeless_prob5_768_768_512_256_256.bin",
)
RELEASE_ASSETS = BENCH_MODELS + (
    "bg_bearoff_c.bin", "cubeful_money_512_512_256.bin", "cubeless_money_512_512_256.bin",
    "dmp_512_512_256.bin", "dmp_512_512_256_256.bin",
)


def plan(profile):
    """Build the same argument vectors for preview and execution."""
    rust = ("--frozen", "--release", "--manifest-path", "rust/Cargo.toml")
    if profile == "performance":
        return [
            ("2-ply latency", ["cargo", "test", *rust, "-p", "puretd-search",
                               "--test", "phase3_2ply_parity", "--test", "phase4_match_parity",
                               "--", "--include-ignored", "--test-threads=1", "--nocapture", "_2ply_latency"]),
            ("fixed-pool 2-ply benchmark",
             ["cargo", "run", *rust, "-p", "puretd-search", "--example", "bench_2ply"]),
        ]

    steps = []
    native = profile in ("integration", "release")
    if native:
        steps.extend([
            ("move engine", ["bash", "c_engine/build_unix.sh"]),
            ("n-ply engine", ["bash", "c_engine/build_nply.sh"]),
            ("native backends", ["bash", "c_api/build.sh", "neon", "cblas", "ref"]),
        ])
    tests = INTEGRATION if native else STANDARD if profile == "standard" else QUICK
    command = [sys.executable, "-m", "pytest", "-q", "-rs"]
    if native:
        command.append("--slow")
    elif profile == "standard":
        # The paired Python case runs here. Exercise NEON after building it.
        command.append("--deselect=tests/test_training_audit.py::test_actual_collectors_sample_training_rows[True]")
    steps.append(("pytest", command + [f"tests/test_{name}.py" for name in tests]))
    if profile == "release":
        docs = os.environ.get("PURETD_DOCS_PYTHON", str(ROOT / ".venv-docs/bin/python"))
        steps.extend([
            ("workspace format", ["cargo", "fmt", "--manifest-path", "rust/Cargo.toml", "--all", "--check"]),
            ("binding format", ["cargo", "fmt", "--manifest-path", "rust/puretd-py/Cargo.toml", "--check"]),
            ("Rust parity", ["cargo", "test", *rust, "--workspace", "--", "--skip", "_2ply_latency"]),
            ("production cube parity", ["cargo", "test", *rust, "-p", "puretd-search",
                                        "--test", "phase6_3ply_cube", "--", "--ignored", "--exact",
                                        "production_model_money_and_match_parity"]),
            ("strict handbook", [str(Path(docs).with_name("zensical")), "build", "--clean", "--strict"]),
        ])
    return steps


def environment():
    env = os.environ.copy()
    # Local pytest options must not narrow a gate or opt into longer runs.
    for name in (
        "PYTEST_ADDOPTS", "PYTEST_PLUGINS", "BG_TESTS_SLOW", "CAPI_FULL", "CCOLLECT_FULL",
        "BG_METRICS_LOG", "BG_RUN_ID", "BG_COLLECT_DUMP", "BG_SERVER_FAULTLOG",
        "OUT", "PURETD_LIBDIR", "PURETD_BACKEND",
    ):
        env.pop(name, None)
    env.update(PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", CARGO_NET_OFFLINE="true",
               CARGO_TARGET_DIR=str(ROOT / "rust/target"), SUITE_PURETD=str(ROOT))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env.setdefault(name, "4")
    for name in ("no_proxy", "NO_PROXY"):
        env[name] = ",".join(filter(None, (env.get(name), "localhost,127.0.0.1,::1")))
    return env


def check_reservation(args):
    if args.profile not in RESERVED:
        return
    active = suite_queue.status()["active"]
    if not active or (active["run_id"], active["owner"]) != (args.run_id, args.owner):
        raise ValueError("No matching active suite reservation. Check tools/suite_queue.py status.")
    if suite_queue.reference(Path(active["plan"]))[1] != active["plan_sha256"]:
        raise ValueError("The reserved plan changed")


@contextmanager
def reservation(args):
    """Serialize verifier processes across checkouts, even for the same owner."""
    if args.profile not in RESERVED:
        yield
        return
    check_reservation(args)
    with suite_queue.DATABASE.with_suffix(".verify.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("A reserved verification profile is already running") from exc
        yield


def check_assets(profile):
    assets = {"performance": PERFORMANCE_ASSETS, "release": RELEASE_ASSETS}.get(profile, ())
    for name in assets:
        path = ROOT / "local-exports" / name
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Missing {path}. See docs/testing-guide.md for preparation.")


def pytest_counts(path):
    # A missing native backend otherwise turns required parity tests into a green run.
    root = ElementTree.parse(path)
    cases = root.findall(".//testcase")
    skipped = sum(case.find("skipped") is not None for case in cases)
    return dict(collected=len(cases), skipped=skipped)


def run(args, steps, result):
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("Run verification with a native arm64 Python on Apple Silicon macOS")
    env = environment()
    check_assets(args.profile)
    with tempfile.TemporaryDirectory(prefix="puretd-verify-") as tmp:
        xml = Path(tmp) / "pytest.xml"
        for name, command in steps:
            check_reservation(args)
            print(f"\n==> {name}\n{shlex.join(command)}", flush=True)
            record = {"name": name, "command": command, "status": "failed"}
            result["steps"].append(record)
            start = time.monotonic()
            if name == "pytest":
                command = [*command, f"--junitxml={xml}"]
            proc = subprocess.run(command, cwd=ROOT, env=env)
            record.update(seconds=round(time.monotonic() - start, 3), exit_code=proc.returncode)
            if proc.returncode:
                raise ValueError(f"{name} exited with {proc.returncode}")
            if name == "pytest":
                record.update(pytest_counts(xml))
                if not record["collected"] or record["skipped"]:
                    raise ValueError(f"Required tests missing or skipped ({record['skipped']} skips)")
            record["status"] = "passed"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", choices=PROFILES, nargs="?", default="quick")
    parser.add_argument("--dry-run", action="store_true", help="print commands without running checks or writing files")
    parser.add_argument("--report", type=Path, help="new JSON report path, relative to the calling directory")
    parser.add_argument("--run-id", help="active suite reservation for integration, performance or release")
    parser.add_argument("--owner", help="owner of that reservation")
    args = parser.parse_args(argv)
    steps = plan(args.profile)
    if args.dry_run:
        for name, command in steps:
            print(f"{name}\n  {shlex.join(command)}")
        return 0
    if args.profile in RESERVED and not (args.run_id and args.owner):
        parser.error(f"{args.profile} requires --run-id and --owner from tools/suite_queue.py")
    report = None
    result = dict(profile=args.profile, run_id=args.run_id, owner=args.owner, status="failed", steps=[])
    try:
        if args.report:
            report = args.report.open("x", encoding="utf-8")
        with reservation(args):
            run(args, steps, result)
        result["status"] = "passed"
    except KeyboardInterrupt:
        result["status"] = "interrupted"
        return 130
    except (OSError, ValueError, sqlite3.Error, ElementTree.ParseError) as error:
        result["error"] = str(error)
        print(error, file=sys.stderr)
        return 1
    finally:
        if report:
            with report:
                json.dump(result, report, indent=2)
                report.write("\n")
        print(f"{args.profile} {result['status']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
