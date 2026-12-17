"""Diagnose only the two stopped Contact 03 development archives."""

import argparse
import json

import suite02 as protocol
import suite02_play as play
import suite03 as driver
import suite_contact as study
import suite_continuation as continuation
import suite_diagnose as diagnosis
import suite_eval_stats as stats
import suite_labels as labels
import suite_replay as replay

RUN = driver.RUN
RECEIPT_SHA = "1adb345fd8c3b9a84d559ba948536ee7238f5b0bff924ec7d57ed07fb78cdc35"
PHASES = ("replay", "diagnosis", "continuation")
ARTIFACTS = {
    "replay": ("games.npz", "changes.jsonl", "roots.bin"),
    "diagnosis": ("contrasts.jsonl",),
    "continuation": ("differences.npy", "roots.bin"),
}


def receipt(phase, decision):
    name = RUN.run_id(phase)
    folder = protocol.LOG / name
    record = next(
        (r for r in protocol.queue.status()["history"] if r["run_id"] == name), None
    )
    if (
        not record
        or record["owner"] != RUN.owner
        or record["decision"] != decision
        or not record["finished_utc"]
    ):
        raise ValueError(f"Missing completed {name} with decision {decision}")
    plan = study.load(folder / "plan.json", record["plan_sha256"])
    report = study.load(folder / "report.json", record["report_sha256"])
    if (
        plan["run_id"] != name
        or plan["owner"] != RUN.owner
        or plan["protocol_sha256"] != RUN.sha
        or plan["protocol"] != RUN.plan
        or report["plan_sha256"] != record["plan_sha256"]
        or report["decision"] != decision
        or "results" not in report
    ):
        raise ValueError("Wrong archive receipt")
    return folder, plan["phase"], report["results"], record


def archives():
    driver.validate()
    protocol.inputs()
    evidence = study.load(study.SUITE / "suite-contact-games-03.json", RECEIPT_SHA)
    folder, spec, digest = play.frozen(RUN)
    stage = spec["comparison"]["stages"]["development"]
    if (
        evidence["stage"] != "development"
        or evidence["decision"] != "stop"
        or evidence["passers"]
        or evidence["freeze_sha256"] != digest
        or evidence["seed"] != stage["strength"]["seed"]
        or evidence["pair_seeds_sha256"] != stage["pair_seeds_sha256"]
    ):
        raise ValueError("Expected the stopped development screen")
    inputs, scores, values = {}, {}, {}
    for arm in replay.ARMS:
        path, details, result, record = receipt(
            "development-" + arm, "continue" if arm == "broad" else "stop"
        )
        published = evidence["arms"][arm]
        inputs[arm] = path
        scores[arm], values[arm] = play.audit(path, arm, spec, "development", RUN)
        if (
            record["run_id"] != published["run"]
            or any(record[k] != published[k] for k in ("plan_sha256", "report_sha256"))
            or details["strength"] != stage["strength"]
            or details["models"] != spec["models"]
            or details["freeze_sha256"] != digest
            or result["freeze_sha256"] != digest
            or result["scores"] != scores[arm]
            or scores[arm] != published["scores"]
        ):
            raise ValueError("Development archive mismatch")
    delta = stats.strength(values["targeted"] - values["broad"])
    if (
        play.eligible(scores)
        or result["advance"]
        or result["passers"]
        or result["targeted_minus_broad"] != delta
        or evidence["targeted_minus_broad"]["adjusted"] != delta
    ):
        raise ValueError("Changed development outcome")
    return inputs, folder / "models", evidence


def files(folder, phase):
    return {f: study.digest(folder / f) for f in ARTIFACTS[phase]}


def prior(phase):
    folder, plan, result, record = receipt(
        phase, "stop" if phase == "continuation" else "continue"
    )
    if plan["games_sha256"] != RECEIPT_SHA or result["files"] != files(folder, phase):
        raise ValueError("Changed diagnostic input")
    return folder, result, record


def analyze(phase):
    inputs, models, evidence = archives()
    seed = evidence["seed"]
    sources = {
        str(p.relative_to(study.ROOT)): study.digest(p)
        for p in (
            study.ROOT / "backgammon_engine.py",
            study.ROOT / "c_engine/bg_cstructs.py",
            *(
                study.ROOT / "tools" / f
                for f in (
                    "suite_replay.py",
                    "suite_continuation.py",
                    "suite_diagnose.py",
                    "suite_splits.py",
                )
            ),
        )
    }
    details = {
        "games_sha256": RECEIPT_SHA,
        "freeze_sha256": evidence["freeze_sha256"],
        "sources": sources,
        "reference": study.digest(protocol.REF),
        "routing": study.digest(protocol.ROUTE),
        "question": "Where did both candidates lose equity? Diagnostic use only. Preserve both development stops, no independent games or checker tests.",
        "sample": "Development only. All 5000 swapped-seat pairs per arm, raw 0-ply cubeless NEON, 4L correction on every post-opening turn.",
        "seed": seed,
        "pair_seeds_sha256": evidence["pair_seeds_sha256"],
        "standard_error": "Signed candidate mEq per original game. 95% normal intervals over 5000 pair means. Unchanged moves count as zero.",
        "groups": [
            "all",
            "ordinary",
            "race",
            "special",
            "individual root slots",
            "shared vs other changes",
            "referee agreement",
        ],
        "workers": labels.WORKERS if phase == "diagnosis" else replay.WORKERS,
        "action": {
            "replay": "Match every original payoff, turn count and signed luck within 1e-11. Compare contact-only and outside-only policies on identical dice.",
            "diagnosis": "Check changed moves on full paths only. GNUbg native 2-ply both choices and TachiAI BGBlitz 2-ply all legal moves.",
            "continuation": "Reconstruct both arms using original remaining rolls, then separately average eight new paired streams per change. Parent plays both sides to convergence or terminal. No promotion.",
        }[phase],
    }
    if phase != "replay":
        folder, source, rec = prior("replay")
        details["replay_sha256"] = rec["report_sha256"]
    if phase == "continuation":
        _, _, rec = prior("diagnosis")
        details.update(
            diagnosis_sha256=rec["report_sha256"],
            repeats=continuation.REPEATS,
            stream="SHA256 little-endian suite-contact-continuation-03/{pair}/{leg}/{turn}/{rep}, rep 1..8",
        )

    def execute(out, deadline):
        if phase == "replay":
            results = replay.replay(
                out,
                deadline,
                inputs=inputs,
                models=models,
                assets=protocol.REF.parent,
                seed=seed,
            )
        elif phase == "diagnosis":
            counts = {arm: source["summary"][arm]["counts"] for arm in replay.ARMS}
            results = diagnosis.grade_changes(
                out, deadline, *protocol.inputs(), folder, counts
            )
        else:
            results = continuation.run(
                out,
                deadline,
                folder=folder,
                seed=seed,
                namespace=RUN.run_id(phase),
                model=models / "parent.bin",
                ref=protocol.REF,
            )
        for name, digest in sources.items():
            study.checked(study.ROOT / name, digest)
        if phase != "replay":
            prior("replay")
        archives()
        return {
            "summary": results,
            "files": files(out, phase),
            "advance": phase != "continuation",
        }

    protocol.run(phase, 30, details, execute, experiment=RUN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("verify", *PHASES))
    args = parser.parse_args()
    if args.phase == "verify":
        print(json.dumps(archives()[2], sort_keys=True, indent=2, allow_nan=False))
    else:
        analyze(args.phase)
