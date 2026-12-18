"""Run one reserved Contact 03 development phase, or audit the completed review."""

import argparse
import hashlib
import json
import math
from collections import Counter
from functools import partial

import suite02 as protocol
import suite02_history as history
import suite02_labels as teacher
import suite02_review as review
import suite02_split as split
import suite_audit_review_02 as audit
import suite_contact as study
import suite_fit_data as data
import suite_labels as labels
import suite_queue as queue
import suite_replay as replay

SHA = "a7d35fc3661b8f6651f927190299f0a4e9909c30ab1c601875f644f46f2a76f3"
PLAN = study.load(study.SUITE / "suite-contact-03.json", SHA)
RUN = protocol.Experiment(PLAN, SHA, PLAN["queue_owner"])
RULE = PLAN["review"]
LIMIT = PLAN["limits"]
SIZE = PLAN["partition"]["train"]["decisions"]


def validate():
    """Only sample size, stream IDs and extra exclusions change in development."""
    original = protocol.PLAN
    if (
        PLAN != study.load(study.SUITE / "suite-contact-03.json", SHA)
        or PLAN["previous_protocol_sha256"] != protocol.PLAN_SHA
        or PLAN["pinned_inputs"] != protocol.PIN
        or PLAN["previous_freeze_sha256"] != original["previous_freeze_sha256"]
        or LIMIT != protocol.LIMIT
        or PLAN["partition"] != {**protocol.PART, "seed_base": 13300000000}
        or any(
            RULE[k] != v
            for k, v in original["review"].items()
            if k not in ("maximum_changes", "max_trial_plays")
        )
        or RULE["maximum_changes"] * review.TRIALS != RULE["max_paired_trials"]
        or 2 * RULE["max_paired_trials"] != RULE["max_trial_plays"]
        or math.ceil(
            SIZE * RULE["confirmed_ranking_share"] / RULE["individual_weight_limit"]
        )
        != RULE["min_confirmed"]
    ):
        raise ValueError("Changed Contact 03 settings")
    for name, digest in PLAN["evidence"].items():
        study.checked(study.SUITE / name, digest)


def check_split(manifest, plan=PLAN):
    for name, spec in plan["additional_exclusions"].items():
        if (
            manifest["history"]["additional_exclusions"][name]["records"]
            != spec["records"]
        ):
            raise ValueError(f"Incomplete historical exclusions for {name}")
    for name in ("test", "validation", "train"):
        part = manifest["partitions"][name]
        config = plan["partition"][name]
        if (
            part["first"] != config["first"]
            or part["games"] != config["games"]
            or part["generator"] != config["generator"]
            or sum(part["counts"].values()) < config["games"]
        ):
            raise ValueError("Wrong source population")
    if (
        manifest["partitions"]["test"]["retained"]
        < plan["partition"]["minimum_test_decisions"]
    ):
        raise ValueError("Insufficient sealed decisions")


def weight_audit(count):
    """Check both complete ranking sums independently of the training driver."""
    if not RULE["min_confirmed"] <= count <= RULE["maximum_changes"]:
        raise ValueError("Invalid confirmed count")
    w = review.weights(SIZE, count, RULE)
    a, b = w[True], w[False]
    total = math.fsum([count * a, (SIZE - count) * b])
    if (
        not math.isclose(
            count * a, SIZE * RULE["confirmed_ranking_share"], rel_tol=1e-12
        )
        or not math.isclose(total, SIZE, rel_tol=1e-12)
        or not 0 < min(a, b) <= max(a, b) <= RULE["individual_weight_limit"]
    ):
        raise ValueError("Invalid ranking weights")
    return {
        "confirmed": a,
        "other": b,
        "sum": total,
        "effective_size": SIZE**2 / (count * a**2 + (SIZE - count) * b**2),
    }


def verify_review(out, result):
    """Rebuild the sample from training labels and recompute every paired statistic."""
    folder, graded = teacher.completed(RUN)
    eligible = []
    count = 0
    for row in data.rows(folder / "train.jsonl"):
        count += 1
        game, turn = row["game"], row["turn"]
        best = max(range(len(row["eq"])), key=row["eq"].__getitem__)
        parent = row["parent"]
        gap = (row["eq"][best] - row["eq"][parent]) * 1000
        if gap >= RULE["gap_mEq_inclusive"]:
            order = hashlib.sha256(
                f"suite-contact-03/review/{game}/{turn}".encode("ascii")
            ).hexdigest()
            eligible.append(
                (
                    order,
                    {
                        "game": game,
                        "turn": turn,
                        "slot": row["slot"],
                        "player": row["player"],
                        "teacher": row["candidates"][best],
                        "parent": row["candidates"][parent],
                        "gap_mEq": gap,
                    },
                )
            )
    if count != SIZE or result["eligible"] != len(eligible):
        raise ValueError("Different training population")
    if len(eligible) < RULE["min_confirmed"]:
        if (
            result["advance"]
            or result["reviewed"]
            or result["trial_plays"]
            or result["confirmed"]
        ):
            raise ValueError("Infeasible review started")
        return {"insufficient_eligible": True}
    for name in ("selected.jsonl", "reviews.jsonl", "roots.bin"):
        study.checked(out / name, result["files"][name])
    rows = list(data.rows(out / "reviews.jsonl"))
    selected = data.rows(out / "selected.jsonl")
    sample = sorted(eligible)[: RULE["maximum_changes"]]
    for (_, expected), frozen, row in zip(sample, selected, rows, strict=True):
        if frozen != expected or any(row[k] != v for k, v in expected.items()):
            raise ValueError("Review differs from fixed training choices")
    stats = audit.summary(rows)
    passed = stats["confirmed"]
    advance = passed >= RULE["min_confirmed"]
    slots = Counter(r["slot"] for r in rows)
    hits = Counter(r["slot"] for r in rows if r["confirmed"])
    roots, tail = divmod((out / "roots.bin").stat().st_size, replay.ROOT_ROLL.size)
    pairs = len(sample) * review.TRIALS
    if (
        not roots
        or tail
        or pairs > RULE["max_paired_trials"]
        or result["trial_plays"] != 2 * pairs
        or result["labels"] != graded["files"]
        or result["reviewed"] != len(sample)
        or result["confirmed"] != passed
        or {int(k): v for k, v in result["reviewed_by_slot"].items()} != slots
        or {int(k): v for k, v in result["confirmed_by_slot"].items()}
        != {k: hits[k] for k in slots}
        or result["advance"] != advance
        or result.get("targeted") != (weight_audit(passed) if advance else None)
    ):
        raise ValueError("Inconsistent review coverage, decision or weight budget")
    return {
        **stats,
        "roll_records": roots,
        "paired_trials": pairs,
        "source_games": len({r["game"] for r in rows}),
    }


def reviewed(out, deadline):
    result = review.review(out, deadline, RUN)
    result["audit"] = verify_review(out, result)
    print("Verified", result["audit"], flush=True)
    return result


def launch(phase):
    validate()
    protocol.inputs()
    if phase == "splits":
        sources = history.checked_inputs(RUN)
        details = {
            "action": "Generate fresh ungraded Stage 11R and parent games, expand all protected roots and successors, independently verify routing and zero retained overlaps.",
            "sources": sources,
            "checker_sha256": study.digest(study.ROOT / "backgammon_engine.py"),
            "dice": "Seed base plus game index. Python random(), reroll second opening die until unequal, high die first.",
            "workers": LIMIT["game_workers"],
        }

        def work(out, deadline):
            result = split.freeze(out, deadline, sources, RUN)
            check_split(result)
            return result

        minutes = LIMIT["split_minutes"]
    else:
        bank, manifest = teacher.development(RUN)
        check_split(manifest)
        details = {"bank": study.digest(bank / "manifest.json")}
        if phase == "labels":
            details.update(
                action="All development alternatives, raw parent picks, GNUbg native 2-ply. Verify mover equities and next-roller probabilities.",
                teacher=study.PLAN["teacher"],
                tools=protocol.FROZEN["artifacts"]["tools"],
                plays=manifest["development_plays"],
                workers=LIMIT["label_workers"],
                shard_size=labels.SHARD_ROWS,
            )
            work = partial(teacher.grade, experiment=RUN)
            minutes = LIMIT["development_label_minutes"]
        elif phase == "review":
            _, graded = teacher.completed(RUN)
            details.update(
                action="Freeze all eligible training comparisons up to the cap before 64 paired parent continuations per comparison. No fit or test access.",
                labels=graded["files"],
                units="Mover mEq with paired sample SE and signed 4L correction on every roll.",
                seed="SHA256 little-endian of ASCII suite-contact-03/rollout/{game}/{turn}/{trial}",
                reference_sha256=study.digest(protocol.REF),
                workers=LIMIT["game_workers"],
            )
            work = reviewed
            minutes = LIMIT["review_minutes"]
        else:
            raise ValueError("Unknown phase")
    protocol.run(phase, minutes, details, work, experiment=RUN)


def completed():
    """Read closed reservations, including a valid decision to stop before fitting."""
    validate()
    records = {r["run_id"]: r for r in queue.status()["history"]}
    receipts = {}
    for phase in ("splits", "labels", "review"):
        run = RUN.run_id(phase)
        record = records[run]
        out = protocol.LOG / run
        plan = study.load(out / "plan.json", record["plan_sha256"])
        report = study.load(out / "report.json", record["report_sha256"])
        if (
            record["owner"] != RUN.owner
            or not record["finished_utc"]
            or plan["run_id"] != run
            or plan["protocol_sha256"] != SHA
            or plan["protocol"] != PLAN
            or report["plan_sha256"] != record["plan_sha256"]
            or report["decision"] != record["decision"]
            or "error" in report
        ):
            raise ValueError("Invalid phase receipt")
        receipts[phase] = {
            "run": run,
            "report_sha256": record["report_sha256"],
            **report,
        }
    _, manifest = teacher.development(RUN)
    check_split(manifest)
    result = receipts["review"]["results"]
    if (
        plan["phase"]["bank"] != receipts["splits"]["results"]["manifest_sha256"]
        or plan["phase"]["labels"] != receipts["labels"]["results"]["files"]
        or verify_review(out, result) != result["audit"]
        or report["decision"] != ("continue" if result["advance"] else "stop")
    ):
        raise ValueError("Invalid review receipt")
    return {"owner": RUN.owner, "protocol_sha256": SHA, **receipts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["splits", "labels", "review", "audit"])
    args = parser.parse_args()
    if args.phase == "audit":
        print(json.dumps(completed(), indent=2, sort_keys=True, allow_nan=False))
    else:
        launch(args.phase)
