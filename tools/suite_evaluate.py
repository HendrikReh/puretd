"""Freeze and evaluate the two contact checkpoints. No fitting or test-driven choices."""

import argparse
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import batched
from pathlib import Path

import numpy as np
import suite_contact as study
import suite_eval_stats as stats
import suite_fit as fit_driver
import suite_fit_data as fit_data
import suite_label_engines as engines
import suite_labels as labels
import suite_queue as queue

ROOT = study.ROOT
TEST = study.SPLIT["partitions"]["test"]
RUN = "suite-contact-evaluation-01"
OWNER = "codex/suite-contact-evaluation"
FIT_SHA = "56554d5d64f72f9d8337f815d8ee494adceedff3faa3f59f8974d15973ad3f21"
REFERENCE = "fbb8a9b89efc83b4cd0eb6381d9c57141a5b0334890ecce917774ebe35dcce7f"
VR = "experiments/head_to_head/variance.py"
TASKS = ("tachi", "broad", "targeted", "gnubg")
GAMES = {
    "game_mode": "cubeless-money",
    "seed": 13087903,
    "pair_start": 0,
    "pairs": 5000,
    "workers": 9,
    "chunk_pairs": 50,
    "single_pass": True,
    "every": 1,
    "beta": 1.0,
    "backend": "neon",
    "bf16": "0",
    "plies": [0, 0],
    "opening_correction": False,
    "seed_namespace": "puretd-cubeless-vr-v1",
}
SOURCES = (
    "tools/suite_evaluate.py",
    "tools/suite_eval_stats.py",
    "tools/suite_contact.py",
    "tools/suite_fit.py",
    "tools/suite_fit_data.py",
    "tools/suite_label_engines.py",
    "tools/suite_labels.py",
    "tools/suite_teacher.py",
    "tools/suite_queue.py",
    "tools/export_bgnv_stdlib.py",
    VR,
    "c_api/puretd_py.py",
    "c_api/libpuretd_neon.so",
)


def fit_receipt():
    folder = ROOT / "logs" / fit_driver.RUN
    rec = next(r for r in queue.status()["history"] if r["run_id"] == fit_driver.RUN)
    if rec["decision"] != "continue" or not rec["finished_utc"]:
        raise ValueError("Incomplete fit")
    report = study.load(folder / "report.json", rec["report_sha256"])
    summary = study.load(folder / "fit.json", FIT_SHA)
    plan = study.load(folder / "plan.json", rec["plan_sha256"])
    if (
        report["summary_sha256"] != FIT_SHA
        or report["decision"] != "continue"
        or summary["plan_sha256"] != report["plan_sha256"]
        or summary["plan_sha256"] != rec["plan_sha256"]
        or plan["protocol"] != study.PLAN
        or summary["manifest_sha256"] != plan["labels"]["manifest"]
    ):
        raise ValueError("Fit receipt mismatch")
    label_plan, _, chain = fit_data.receipt(
        Path(plan["label_folder"]), plan["labels"]["label_plan"]
    )
    if chain["manifest"] != summary["manifest_sha256"]:
        raise ValueError("Wrong label source")
    return (
        folder,
        summary,
        {k: Path(v) for k, v in label_plan["paths"].items()},
        label_plan["inputs"],
    )


def artifacts(paths, tachi, home):
    weights = sorted((home / "system/bot/tachiai").glob("v6_192_nf.*"))
    if len(weights) != 6:
        raise ValueError("TachiAI requires the six pinned weight files")
    assets = [*weights, home / "system/bebop/bebop.dat"]
    return {
        "source_sha256": {name: study.digest(ROOT / name) for name in SOURCES},
        "tachi": {
            "depth": "BGBlitz 2-ply",
            "seed": 0,
            "binary": study.digest(tachi),
            "assets": {p.name: study.digest(p) for p in assets},
        },
        "teacher": study.PLAN["teacher"],
        "tools": {
            name: study.digest(paths["tools"] / name) for name in labels.ARTIFACTS
        },
    }


def verify_inputs(out, freeze):
    local = study.load(out / "paths.json", freeze["paths_sha256"])
    paths = {k: Path(v) for k, v in local["paths"].items()}
    tachi, home = Path(local["tachi"]), Path(local["home"])
    if artifacts(paths, tachi, home) != freeze["artifacts"]:
        raise ValueError("Referee, tools or sources changed")
    teacher = study.PLAN["teacher"]
    study.checked(paths["gnubg"], teacher["sha256"])
    for filename, digest in teacher["data_sha256"].items():
        study.checked(paths["gnubg_data"] / filename, digest)
    for name, digest in freeze["models"].items():
        study.checked(out / "models" / name, digest)
    study.checked(study.SUITE / "suite-contact-01.json", study.PLAN_SHA256)
    study.checked(
        study.SUITE / study.PLAN["split"]["receipt"], study.PLAN["split"]["sha256"]
    )
    study.checked(paths["bank"] / "manifest.json", study.SPLIT["manifest_sha256"])
    paths["parent"] = out / "models/parent.bin"
    return paths, tachi, home


def freeze_models(dest, folder, summary, paths):
    from suite_fit_train import fit

    parent = study.PLAN["parent"]
    expected = {"reference.pt": REFERENCE}
    dest.mkdir()
    shutil.copyfile(
        ROOT / "best_models/cubeless_prob5_512_512_256_256.pt", dest / "reference.pt"
    )
    for model in stats.MODELS:
        if model == "parent":
            pt = ROOT / parent["checkpoint"]
            binary = paths["dojo_data"] / "puretd" / parent["export"]
            checkpoint, export = parent["sha256"], parent["export_sha256"]
        else:
            chosen = summary["selected"][model]
            pt, binary = folder / model / "selected.pt", folder / model / "selected.bin"
            checkpoint, export = chosen["checkpoint_sha256"], chosen["export_sha256"]
        expected[model + ".pt"] = checkpoint
        expected[model + ".bin"] = export
        study.checked(binary, export)
        local = dest / (model + ".pt")
        shutil.copyfile(study.checked(pt, checkpoint), local)
        fit.export_live(
            fit.ProbNetwork.load(str(local)).eval(), str(dest / (model + ".bin"))
        )
    for name, digest in expected.items():
        study.checked(dest / name, digest).chmod(0o400)
    return expected


def freeze(out, tachi, home):
    # This command reads the split receipt and development files only.
    folder, summary, paths, inputs = fit_receipt()
    if labels.inputs(paths) != inputs:
        raise ValueError("Changed development provenance")
    out.mkdir(mode=0o700, parents=True)
    models = freeze_models(out / "models", folder, summary, paths)
    local = {
        "paths": {k: str(v) for k, v in paths.items()},
        "tachi": str(tachi),
        "home": str(home),
    }
    labels.write_json(out / "paths.json", local)
    spec = {
        "run": RUN,
        "owner": OWNER,
        "phases": list(TASKS),
        "fit_sha256": FIT_SHA,
        "manifest_sha256": summary["manifest_sha256"],
        "protocol_sha256": study.PLAN_SHA256,
        "split": study.PLAN["split"],
        "test": TEST,
        "paths_sha256": study.digest(out / "paths.json"),
        "models": models,
        "revisions": {
            **study.PLAN["revisions"],
            "evaluation_base": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip(),
        },
        "artifacts": artifacts(paths, tachi, home),
        "numpy": np.__version__,
        "python": sys.version.split()[0],
        "routing": "Every root uses its raw wide Prob5 model at PureTD 0-ply, exact terminals first, first best in legal order. No cube, lookup, specialist, search or app change.",
        "checker": {
            "slots": list(stats.SLOTS),
            "formula": "500 x mean(best - picked) mover equity, agreements included",
            "contrasts": [list(pair) for pair in stats.CONTRASTS],
            "sampling": "ASCII SHA-256 ascending "
            + stats.SAMPLE_KEY
            + "/{game}/{turn}",
            "secondary_decisions": stats.SAMPLE,
            "workers": labels.WORKERS,
            "bootstrap": "paired PCG64 whole games including empty games, decision-weighted percentile 95%",
            "resamples": stats.BOOTSTRAPS,
            "seed": stats.BOOT_SEED,
        },
        "strength": GAMES,
        "screen": "Healthy if absolute luck z < 3 and legal single-pass outcomes. Tier 1 requires +1.5 adjusted mEq/game and a positive upper bound. Report positive lower bound separately.",
        "stop": "Stop each phase on a changed digest, incomplete coverage, invalid score or lost slot. No retuning, extra pairs, deployment or Tier 2.",
    }
    verify_inputs(out, spec)
    labels.write_json(out / "freeze.json", spec)
    (out / "freeze.json").chmod(0o400)
    print("Frozen", out / "freeze.json", study.digest(out / "freeze.json"))


def sealed(paths):
    file = study.checked(paths["bank"] / study.SPLIT["sealed"], TEST["sha256"])
    records = list(fit_data.rows(file))
    ids = [(row["game"], row["turn"]) for row in records]
    if (
        len(records) != TEST["retained"]
        or ids != sorted(set(ids))
        or sum(len(r["candidates"]) for r in records) != TEST["legal_alternatives"]
    ):
        raise ValueError("Incomplete sealed coverage or changed order")
    for row in records:
        if (
            row["game"] not in range(TEST["games"])
            or row["slot"] not in range(1, 17)
            or row["seed"] != study.SPLIT["seed"] + row["game"]
            or row["player"] != row["turn"] % 2
            or sorted(row["candidates"]) != row["candidates"]
        ):
            raise ValueError("Unexpected sealed decision")
    return records


def referee(task, paths, tachi, home, folder, progress):
    records = sealed(paths)
    sample = stats.sample_indices(records)
    selected = [records[i] for i in sample] if task == "tachi" else records
    engine = engines.Engines(paths, time.monotonic() + 86400)
    lab = paths["tools"] / "stage12_lab"
    engine.commands["parent"] = [lab, "prob5", paths["parent"]]
    for model in stats.MODELS:
        engine.commands[model] = [
            lab,
            "prob5",
            paths["parent"].with_name(model + ".bin"),
        ]
    engine.commands["tachi"] = [tachi]
    engine.env["BGBLITZ_HOME"] = str(home)

    def grade(batch):
        lines = [
            (json.dumps(row, separators=(",", ":")) + "\n").encode() for row in batch
        ]
        payload = b"".join(lines)
        picks = [{} for _ in batch]
        if task == "gnubg":
            graded = engine.grade(lines)
            grades = [row["eq"] for row in graded]
            for item, row in zip(picks, graded, strict=True):
                item["parent"] = row["parent"]
        else:
            requests = b"".join(
                (
                    json.dumps([r["board"], r["dice"], r["candidates"], 0]) + "\n"
                ).encode()
                for r in batch
            )
            grades = list(
                map(json.loads, engine.execute("tachi", requests).stdout.splitlines())
            )
        for model in stats.MODELS:
            if model in picks[0]:
                continue
            responses = engine.execute(model, payload).stdout.splitlines()
            for row, choice, line in zip(batch, picks, responses, strict=True):
                result = json.loads(line)
                if result["slot"] != row["slot"]:
                    raise ValueError("Changed raw root slot")
                (choice[model],) = result["picks"]
        return [
            stats.observation(row, score, choice)
            for row, score, choice in zip(batch, grades, picks, strict=True)
        ]

    scored = []
    output = folder / "grades.jsonl"
    with (
        output.open("x") as stream,
        ThreadPoolExecutor(max_workers=labels.WORKERS) as pool,
    ):
        for chunk in labels.ordered(pool, grade, batched(selected, labels.SHARD_ROWS)):
            for row in chunk:
                print(
                    json.dumps(row, allow_nan=False, separators=(",", ":")), file=stream
                )
            scored.extend(chunk)
            stream.flush()
            progress(task, decisions=len(scored), target=len(selected))
    if len(scored) != len(selected):
        raise ValueError("Missing sealed grades")
    result = {
        "decisions": len(scored),
        "plays": sum(len(r["eq"]) for r in scored),
        "grades_sha256": study.digest(output),
        "pr": stats.paired_pr(scored, TEST["games"]),
    }
    if task == "gnubg":
        matched = [scored[i] for i in sample]
        prior = folder.parent / "tachi"
        report = completed(prior, "tachi")
        secondary = study.checked(
            prior / "grades.jsonl", report["results"]["grades_sha256"]
        )
        for a, b in zip(matched, fit_data.rows(secondary), strict=True):
            if any(a[k] != b[k] for k in ("game", "turn", "slot", "picks")) or len(
                a["eq"]
            ) != len(b["eq"]):
                raise ValueError("Mismatched independent control")
        result["on_secondary_sample"] = stats.paired_pr(matched, TEST["games"])
    return result


def strength_args(arm, folder):
    models = folder.parent / "models"
    return [
        sys.executable,
        "-B",
        str(ROOT / VR),
        "--backend",
        "neon",
        "--game-mode",
        "cubeless-money",
        "--side1",
        str(models / (arm + ".pt")),
        "--side2",
        str(models / "parent.pt"),
        "--reference",
        str(models / "reference.pt"),
        "--single-pass",
        "--pairs",
        str(GAMES["pairs"]),
        "--workers",
        str(GAMES["workers"]),
        "--chunk-pairs",
        str(GAMES["chunk_pairs"]),
        "--seed",
        str(GAMES["seed"]),
        "--out",
        str(folder / "pairs.npz"),
    ]


def audit_pairs(arm, folder, spec):
    archive = folder / "pairs.npz"
    saved = json.loads((folder / "pairs.json").read_bytes())
    with np.load(archive, allow_pickle=False) as arrays:
        metadata = json.loads(str(arrays["metadata"]))
        expected = {
            **spec["strength"],
            "side1_sha256": spec["models"][arm + ".pt"],
            "side2_sha256": spec["models"]["parent.pt"],
            "reference_sha256": spec["models"]["reference.pt"],
            "engine_sha256": spec["artifacts"]["source_sha256"][
                "c_api/libpuretd_neon.so"
            ],
        }
        if metadata != saved["metadata"] or any(
            metadata[k] != v for k, v in expected.items()
        ):
            raise ValueError("Wrong paired match settings, networks or engine")
        result, pairs = stats.pair_scores(arrays, GAMES["pairs"])
    original = saved["summary"]
    if (
        original["tails"]["games_over_128"]
        or not original["single_pass"]
        or not math.isclose(
            result["luck_z"], original["luck_centering"]["pair_z"], abs_tol=1e-10
        )
    ):
        raise ValueError("Invalid pair diagnostics")
    for mode in ("raw", "adjusted"):
        for key in ("mean_mEq", "se_mEq", "ci95_mEq"):
            np.testing.assert_allclose(
                result[mode][key], original[mode][key], atol=1e-10, rtol=0
            )
    return {
        **result,
        "pairs": len(pairs),
        "pairs_sha256": study.digest(archive),
        "summary_sha256": study.digest(folder / "pairs.json"),
    }, pairs


def strength(arm, folder, spec):
    env = dict(
        os.environ,
        BGC_BF16="0",
        BGC_EXPAND_DEDUP="1",
        PURETD_LIBDIR=str(ROOT / "c_api"),
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
    )
    with (folder / "games.log").open("x") as log:
        subprocess.run(
            strength_args(arm, folder),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=ROOT,
            check=True,
        )
    results, values = audit_pairs(arm, folder, spec)
    if arm == "targeted":
        broad = folder.parent / "broad"
        earlier = completed(broad, "broad")
        prior, common = audit_pairs("broad", broad, spec)
        if earlier["results"] != prior:
            raise ValueError("Broad pair results changed")
        results["targeted_minus_broad_vs_parent"] = stats.strength(values - common)
    return results


def run_id(task):
    return f"suite-contact-{task}-01"


def completed(folder, task):
    record = next(r for r in queue.status()["history"] if r["run_id"] == run_id(task))
    if (
        record["owner"] != OWNER
        or Path(record["report"]) != folder / "report.json"
        or not record["finished_utc"]
    ):
        raise ValueError("Wrong predecessor")
    report = study.load(folder / "report.json", record["report_sha256"])
    if "results" not in report or report["freeze_sha256"] != study.digest(
        folder.parent / "freeze.json"
    ):
        raise ValueError("Incomplete predecessor or mismatched freeze")
    return report


def phase(out, digest, spec, task):
    folder = out / task
    rid = run_id(task)

    def progress(stage, **details):
        info = {
            "stage": stage,
            "run_id": rid,
            "pid": os.getpid(),
            "utc": time.strftime("%FT%TZ", time.gmtime()),
            **details,
        }
        labels.write_json(out / "progress.json", info)
        print(json.dumps(info), flush=True)

    while queue.status()["active"] or fit_driver.other_work():
        progress("waiting-for-mac")
        time.sleep(30)
    study.checked(out / "freeze.json", digest)
    paths, tachi, home = verify_inputs(out, spec)
    folder.mkdir()
    plan = {
        "owner": OWNER,
        "run_id": rid,
        "freeze_sha256": digest,
        "settings": spec,
        "command": strength_args(task, folder)
        if task in ("broad", "targeted")
        else sys.argv,
    }
    path = folder / "plan.json"
    labels.write_json(path, plan)
    entry = queue.update(
        argparse.Namespace(command="reserve", run_id=rid, owner=OWNER, plan=path)
    )
    report = {
        "run_id": rid,
        "decision": "stop",
        "freeze_sha256": digest,
        "plan_sha256": entry["plan_sha256"],
    }
    start = time.monotonic()
    try:
        if study.load(path, entry["plan_sha256"]) != plan:
            raise ValueError("Unexpected reservation plan")
        progress(task)
        if task in ("broad", "targeted"):
            results = strength(task, folder, spec)
        else:
            results = referee(task, paths, tachi, home, folder, progress)
        study.checked(out / "freeze.json", digest)
        study.checked(path, entry["plan_sha256"])
        verify_inputs(out, spec)
        active = queue.status()["active"]
        if (
            not active
            or active["run_id"] != rid
            or active["plan_sha256"] != entry["plan_sha256"]
        ):
            raise ValueError("Lost evaluation reservation")
        report.update(
            results=results,
            decision="continue" if results.get("tier1", True) else "stop",
        )
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        progress("failed", error=report["error"])
        raise
    finally:
        report["seconds"] = time.monotonic() - start
        dest = folder / "report.json"
        labels.write_json(dest, report)
        queue.update(
            argparse.Namespace(
                command="finish",
                run_id=rid,
                owner=OWNER,
                decision=report["decision"],
                report=dest,
            )
        )
    progress("finished", decision=report["decision"])


def run(out, digest):
    spec = study.load(out / "freeze.json", digest)
    if (
        spec["phases"] != list(TASKS)
        or spec["protocol_sha256"] != study.PLAN_SHA256
        or spec["strength"] != GAMES
        or spec["test"] != TEST
        or spec["numpy"] != np.__version__
        or spec["python"] != sys.version.split()[0]
    ):
        raise ValueError("Incompatible evaluation plan")
    # Exclusive one-shot launch. A failed gate does not censor the other arm.
    (out / "started").touch(exist_ok=False)
    for task in TASKS:
        phase(out, digest, spec, task)
    reports = {t: completed(out / t, t) for t in TASKS}
    labels.write_json(
        out / "summary.json", {"freeze_sha256": digest, "reports": reports}
    )
    labels.write_json(
        out / "progress.json",
        {"stage": "complete", "summary_sha256": study.digest(out / "summary.json")},
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "logs" / RUN)
    commands = parser.add_subparsers(dest="action", required=True)
    lock = commands.add_parser("freeze")
    lock.add_argument("--tachi", type=Path, required=True)
    lock.add_argument("--home", type=Path, default=Path("/Applications/BGBlitz"))
    commands.add_parser("run").add_argument("--sha256", required=True)
    args = parser.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM, labels.interrupt)
    if args.action == "freeze":
        freeze(
            args.out.resolve(),
            args.tachi.resolve(strict=True),
            args.home.resolve(strict=True),
        )
    else:
        run(args.out.resolve(strict=True), args.sha256)


if __name__ == "__main__":
    main()
