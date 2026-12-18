"""Run receipts and shared inputs for the paired contact experiments."""

import argparse
import os
import platform
import subprocess
import time
from dataclasses import dataclass

import suite_contact as study
import suite_evaluate as evaluation
import suite_fit
import suite_labels as labels
import suite_queue as queue

ROOT = study.ROOT
LOG = ROOT / "logs"
OWNER = "codex/suite-contact-02"
PLAN_SHA = "10621dbcf852533c1adb49409872ad9284ab5d1ec2b55ddcfa195be320cc7e0c"
PLAN = study.load(study.SUITE / "suite-contact-02.json", PLAN_SHA)
LIMIT = PLAN["limits"]
PART = PLAN["partition"]
PIN = PLAN["pinned_inputs"]
OLD = LOG / evaluation.RUN
FROZEN = study.load(
    study.SUITE / "suite-contact-evaluation-01.json", PLAN["previous_freeze_sha256"]
)
PARENT = OLD / "models/parent.bin"
MODEL = OLD / "models/parent.pt"
REF = LOG / "suite-contact-replay-01/reference.bin"
ROUTE = REF.with_name("route.dylib")
ENV = {
    "OMP_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "BGC_BF16": "0",
    "BGC_EXPAND_DEDUP": "1",
    "PURETD_LIBDIR": str(ROOT / "c_api"),
    "PYTHONDONTWRITEBYTECODE": "1",
}


def inputs():
    study.checked(OLD / "freeze.json", PLAN["previous_freeze_sha256"])
    paths, tachi, home = evaluation.verify_inputs(OLD, FROZEN)
    study.checked(MODEL, PIN["parent_pt"])
    study.checked(PARENT, PIN["parent_bin"])
    study.checked(OLD / "models/reference.pt", PIN["reference_pt"])
    study.checked(
        REF, "962aa7337f2f69e4421b44b7891ad100a58cc3b8394b3a27dc3dd3d4b5a0248f"
    )
    study.checked(
        ROUTE, "9012ab9ffd2099f47d6652af642ad1ff9caaa2c217fc147abcbf5fac22070a31"
    )
    return paths, tachi, home


@dataclass(frozen=True)
class Experiment:
    plan: dict
    sha: str
    owner: str

    @property
    def name(self):
        return self.plan["protocol"]

    @property
    def seed_base(self):
        return self.plan["partition"]["seed_base"]

    def run_id(self, phase):
        return f"suite-contact-{phase}-{self.name.rsplit('-', 1)[1]}"


CONTACT02 = Experiment(PLAN, PLAN_SHA, OWNER)


def previous(phase, experiment=CONTACT02):
    prefix = experiment.run_id(phase)
    record = next(
        (
            x
            for x in queue.status()["history"]
            if x["run_id"] == prefix or x["run_id"].startswith(prefix + "-retry")
        ),
        None,
    )
    if (
        not record
        or record["owner"] != experiment.owner
        or record["decision"] != "continue"
    ):
        raise ValueError(f"No successful predecessor for {phase}")
    out = LOG / record["run_id"]
    plan = study.load(out / "plan.json", record["plan_sha256"])
    report = study.load(out / "report.json", record["report_sha256"])
    if (
        plan["protocol_sha256"] != experiment.sha
        or plan["protocol"] != experiment.plan
        or plan["owner"] != experiment.owner
        or report["plan_sha256"] != record["plan_sha256"]
        or report["decision"] != "continue"
        or plan["run_id"] != out.name
    ):
        raise ValueError("Wrong or incomplete receipt")
    return out, report["results"]


def remaining(deadline):
    left = deadline - time.monotonic()
    if left <= 0:
        raise TimeoutError("Contact phase budget exhausted")
    return left


def run(phase, minutes, details, work, retry=0, *, experiment=CONTACT02):
    """Claim the single slot, close only after work has drained its worker pools."""
    if queue.status()["active"] or suite_fit.other_work():
        raise ValueError("Shared Mac busy")
    os.environ.update(ENV)
    run_id = experiment.run_id(phase) + (f"-retry{retry}" if retry else "")
    out = LOG / run_id
    tools = ROOT / "tools"
    sources = list(tools.glob("suite02*.py"))
    if experiment != CONTACT02:
        sources.extend(tools.glob("suite03*.py"))
        sources.append(tools / "suite_audit_review_02.py")
    if experiment.name == "suite-contact-04":
        sources.extend(tools.glob("suite04*.py"))
        sources.extend(
            tools / name
            for name in (
                "suite_replay.py",
                "suite_continuation.py",
                "suite_splits.py",
                "suite_audit_diagnosis_03.py",
            )
        )
    plan = {
        "protocol_sha256": experiment.sha,
        "run_id": run_id,
        "owner": experiment.owner,
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
        ).strip(),
        "source_sha256": {p.name: study.digest(p) for p in sorted(sources)},
        "inputs": PIN,
        "protocol": experiment.plan,
        "python": platform.python_version(),
        "environment": ENV,
        "minutes": minutes,
        "phase": details,
        "stop": "Abort on mismatch, missing evidence, nonfinite value, failed worker or budget. Keep the parent and all defaults.",
    }
    out.mkdir(mode=0o700)
    labels.write_json(out / "plan.json", plan)
    receipt = queue.update(
        argparse.Namespace(
            command="reserve",
            run_id=run_id,
            owner=experiment.owner,
            plan=out / "plan.json",
        )
    )
    start = time.monotonic()
    report = {"decision": "stop", "plan_sha256": receipt["plan_sha256"]}
    print("Reserved", run_id, receipt["plan_sha256"], flush=True)
    try:
        study.checked(out / "plan.json", receipt["plan_sha256"])
        deadline = start + minutes * 60
        result = work(out, deadline)
        remaining(deadline)
        for name, digest in plan["source_sha256"].items():
            study.checked(ROOT / "tools" / name, digest)
        report.update(
            results=result,
            decision="continue" if result.get("advance", True) else "stop",
        )
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        report["seconds"] = time.monotonic() - start
        labels.write_json(out / "report.json", report)
        finished = queue.update(
            argparse.Namespace(
                command="finish",
                run_id=run_id,
                owner=experiment.owner,
                decision=report["decision"],
                report=out / "report.json",
            )
        )
        print(
            "Closed", run_id, report["decision"], finished["report_sha256"], flush=True
        )
