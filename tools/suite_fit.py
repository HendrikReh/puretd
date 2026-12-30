"""Follow the registered labels, verify the shared bank, then fit both contact arms."""

import argparse
import http.client
import importlib.metadata
import json
import os
import platform
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

import suite_contact as study
import suite_fit_data as data
import suite_labels as labels
import suite_queue as queue

RUN = study.PLAN["runs"]["paired_fit"]
VERSIONS = {"numpy": "2.5.5", "torch": "2.15.0", "mlx": "0.32.5"}
SOURCES = (
    "tools/suite_fit.py",
    "tools/suite_fit_data.py",
    "tools/suite_fit_train.py",
    "tools/build_suite_fit.sh",
    "tools/suite_contact_validate.rs",
    "tools/stage122_contact.py",
    "tools/stage124_distill.py",
    "tools/grandmaster_contact.py",
    "tools/grandmaster_ranking.py",
    "model.py",
    "encoding.py",
    "export_weights.py",
    "puretd/training/mlx_trainer.py",
    *("tools/" + s for s in labels.SOURCES),
)


def environment(validator):
    versions = {k: importlib.metadata.version(k) for k in VERSIONS}
    cpu = subprocess.check_output(
        ["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], text=True
    ).strip()
    if versions != VERSIONS or cpu != "Apple M4 Pro" or platform.machine() != "arm64":
        raise ValueError(f"Unexpected fit environment {cpu} {versions}")
    sources = {name: study.digest(study.ROOT / name) for name in SOURCES}
    digest, name = (validator.parent / "build.sha256").read_text().split()
    if name != "suite_contact_validate" or validator.name != name:
        raise ValueError("Unexpected validation executable")
    study.checked(validator, digest)
    study.checked(
        validator.parent
        / "neondojo/crates/neongammon-engine/examples/suite_contact_validate.rs",
        sources["tools/suite_contact_validate.rs"],
    )
    return {
        "versions": versions,
        "cpu": cpu,
        "validator_sha256": digest,
        "sources": sources,
        "python": platform.python_version(),
        "host_threads": 1,
    }


def label_state(state, folder, expected):
    records = [*state["history"]]
    if state["active"]:
        records.append(state["active"])
    if any(entry["run_id"] == RUN for entry in records):
        raise ValueError("Paired run ID already used")
    label = next((entry for entry in records if entry["run_id"] == labels.RUN), None)
    if (
        not label
        or Path(label["plan"]) != folder / "plan.json"
        or label["plan_sha256"] != expected
    ):
        raise ValueError("No matching registered development plan")
    if label["finished_utc"] is None:
        return "waiting-for-labels"
    if label["decision"] != "continue":
        raise ValueError("Label generation stopped. Both arms are blocked.")
    if state["active"]:
        return "waiting-for-mac"
    return "ready"


def other_work():
    """Check busy engines outside the shared reservation database."""
    dashboard = http.client.HTTPConnection("127.0.0.1", 8765, timeout=3)
    try:
        dashboard.request("GET", "/api/health")
        response = dashboard.getresponse()
        if response.status != 200 or json.load(response).get("busy") is not False:
            return True
    except ConnectionRefusedError:
        pass
    finally:
        dashboard.close()
    processes = subprocess.check_output(["/bin/ps", "-axo", "comm=,args="], text=True)
    for line in processes.splitlines():
        # A dormant CrossOver menu helper is independent of the actual XG engine.
        if re.search(
            r"(?i)(?:^|[/ ])(?:[a-z]*gammon2?\.exe|xg\.exe|gnubg|suite_contact_review|"
            r"train_prob5\.py|train_batch\.py|play_models\.py|distill\.py|label_bank|"
            r"suite_labels\.py run|stage12[0-9]_.*\.py|train_one_ply\.py)(?: |$)",
            line,
        ):
            return True
    return False


def fit(out, folder, owner, validator, expected, progress):
    initial = environment(validator)
    study.checked(folder / "plan.json", expected)
    while True:
        state = label_state(queue.status(), folder, expected)
        if state == "ready" and not other_work():
            break
        progress(state if state != "ready" else "waiting-for-mac")
        time.sleep(30)
    progress("checking-labels")
    verified = data.verify(folder, expected)
    if environment(validator) != initial:
        raise ValueError("Training sources or validator changed while waiting")
    plan = {
        "run_id": RUN,
        "owner": owner,
        "labels": verified,
        "label_folder": str(folder),
        "protocol": study.PLAN,
        "protocol_sha256": study.PLAN_SHA256,
        "environment": initial,
        "validator": str(validator),
        "command": [sys.executable, *sys.argv],
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=study.ROOT, text=True
        ).strip(),
        "question": "Does doubling the relative ranking weight of confirmed errors improve raw checker PR?",
        "metric": "Unweighted 500 x mean native 2-ply GNUbg mover equity loss on 12,888 validation decisions",
        "selection": "PureTD 0-ply. Validation is for selection only. Paired whole-game intervals belong to sealed evaluation.",
        "stop": "Stop both on any mismatch, invalid value or arm over 30 active minutes. No test access or adoption.",
    }
    path = out / "plan.json"
    labels.write_json(path, plan)
    digest = study.digest(path)
    while True:
        if (
            label_state(queue.status(), folder, expected) == "ready"
            and not other_work()
        ):
            try:
                entry = queue.update(
                    argparse.Namespace(
                        command="reserve", run_id=RUN, owner=owner, plan=path
                    )
                )
                break
            except ValueError:
                # Another participating job may claim the slot between status and reserve.
                if not queue.status()["active"]:
                    raise
        progress("waiting-for-mac")
        time.sleep(30)
    report = {"run_id": RUN, "plan_sha256": digest, "decision": "stop"}
    try:
        if entry["plan_sha256"] != digest or environment(validator) != initial:
            raise ValueError("Fit reservation or sources changed")
        _, manifest, chain = data.receipt(folder, expected)
        if any(verified[k] != v for k, v in chain.items()):
            raise ValueError("Label receipt changed before fitting")
        data.check_files(folder, manifest)
        from suite_fit_train import fit_both

        def monitor(stage, **status):
            active = queue.status()["active"]
            if not active or active["run_id"] != RUN or active["plan_sha256"] != digest:
                raise ValueError("Lost fit reservation")
            progress(stage, **status)

        monitor("parent")
        results = fit_both(folder, out, plan, monitor)
        if environment(validator) != initial:
            raise ValueError("Fit environment changed before export")
        _, manifest, chain = data.receipt(folder, expected)
        if any(verified[k] != v for k, v in chain.items()):
            raise ValueError("Changed development receipt")
        data.check_files(folder, manifest)
        study.checked(path, digest)
        monitor("sealing")
        summary = out / "fit.json"
        labels.write_json(
            summary,
            {
                **results,
                "plan_sha256": digest,
                "manifest_sha256": verified["manifest"],
                "routing": "unchanged",
                "decision": "Review both exports before any separate evaluation.",
            },
        )
        report.update(decision="continue", summary_sha256=study.digest(summary))
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        report_path = out / "report.json"
        labels.write_json(report_path, report)
        queue.update(
            argparse.Namespace(
                command="finish",
                run_id=RUN,
                owner=owner,
                decision=report["decision"],
                report=report_path,
            )
        )
    progress("complete", report=report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--owner", required=True, type=queue.label)
    parser.add_argument("--validator", type=Path, required=True)
    parser.add_argument("--label-plan-sha256", required=True)
    parser.add_argument("--labels", type=Path, default=study.ROOT / "logs" / labels.RUN)
    parser.add_argument("--out", type=Path, default=study.ROOT / "logs" / RUN)
    args = parser.parse_args()
    os.umask(0o077)
    os.environ.update(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    out = args.out.resolve()
    out.mkdir(mode=0o700, parents=True)

    def progress(stage, **detail):
        state = {
            "stage": stage,
            "run_id": RUN,
            "pid": os.getpid(),
            "utc": time.strftime("%FT%TZ", time.gmtime()),
            **detail,
        }
        labels.write_json(out / "progress.json", state)
        print(json.dumps(state, allow_nan=False), flush=True)

    signal.signal(signal.SIGTERM, labels.interrupt)
    try:
        fit(
            out,
            args.labels.resolve(strict=True),
            args.owner,
            args.validator.resolve(strict=True),
            args.label_plan_sha256,
            progress,
        )
    except BaseException as exc:
        progress("stopped", error=f"{type(exc).__name__}: {exc}")
        raise


if __name__ == "__main__":
    main()
