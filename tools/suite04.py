"""Run one reserved Contact 04 data phase. No fitting or test grading."""

import argparse
import hashlib
import json
from functools import partial

import suite02 as protocol
import suite02_history as history
import suite02_labels as teacher
import suite02_review as paired
import suite02_split as split
import suite03
import suite_contact as study
import suite_labels as labels

SHA = "67d9cea1399fbfaf9977bb033a804763b8ff3f87d9da6c3e3dc9bd4f068c402f"
PLAN = study.load(study.SUITE / "suite-contact-04.json", SHA)
RUN = protocol.Experiment(PLAN, SHA, PLAN["queue_owner"])
LIMIT = PLAN["limits"]
PART = PLAN["partition"]
RULE = PLAN["review"]
FIT = PLAN["fit"]
PHASES = ("splits", "labels", "review")


def validate():
    """Only the seed base changes in the shared game and label pipeline."""
    recipe = study.load(study.SUITE / "suite-contact-04.json", SHA)
    if (
        recipe != PLAN
        or PLAN["previous_protocol_sha256"] != suite03.SHA
        or PLAN["pinned_inputs"] != protocol.PIN
        or LIMIT != protocol.LIMIT
        or PART != {**protocol.PART, "seed_base": 13400000000}
        or RULE["paired_trials"] != paired.TRIALS
        or RULE["maximum_changes"] * paired.TRIALS != RULE["max_paired_trials"]
        or 2 * RULE["max_paired_trials"] != RULE["max_trial_plays"]
        or RULE["target_trials_inclusive"] != [0, 31]
        or RULE["check_trials_inclusive"] != [32, 63]
        or labels.WORKERS != LIMIT["label_workers"]
        or FIT["arms"] != ["broad", "softened", "guarded"]
        or FIT["rank_weight"] != 1
        or FIT["temperature_mEq"] != 1000 * study.FIT["temperature"]
    ):
        raise ValueError("Incompatible Contact 04 settings")
    for name, digest in PLAN["evidence"].items():
        study.checked(study.SUITE / name, digest)
    order = study.orders(FIT["order_seed"], PART["train"]["decisions"])
    if (
        hashlib.sha256(b"".join(row.tobytes() for row in order)).hexdigest()
        != FIT["shuffle_sha256"]
    ):
        raise ValueError("Unexpected batch order")


def check_split(manifest):
    suite03.check_split(manifest, PLAN)
    earlier = json.loads((study.SUITE / "suite-contact-results-03.json").read_bytes())[
        "splits"
    ]["results"]
    if (
        manifest["protocol"] != SHA
        or manifest["raw_sha256"] == earlier["raw_sha256"]
        or set(manifest["history"]["additional_exclusions"])
        != set(PLAN["additional_exclusions"])
        or any(manifest["checks"].values())
        or any(
            manifest["partitions"][k]["retained"] != PART[k]["decisions"]
            for k in ("train", "validation")
        )
        or manifest["development_plays"] > LIMIT["maximum_development_plays"]
    ):
        raise ValueError("Fresh partition verification failed")


def freeze(out, deadline, sources):
    result = split.freeze(out, deadline, sources, RUN)
    check_split(result)
    return result


def launch(phase):
    validate()
    protocol.inputs()
    if phase == "splits":
        sources = history.checked_inputs(RUN)
        details = {
            "action": "Generate fresh ungraded Stage 11R and parent games. Check legal plays, routes and full historical exclusions. Require zero retained overlaps.",
            "sources": sources,
            "checker_sha256": study.digest(study.ROOT / "backgammon_engine.py"),
            "dice": "Base plus game index. Python random(), reroll second opening die until unequal, high die first.",
            "workers": LIMIT["game_workers"],
        }
        work = partial(freeze, sources=sources)
        minutes = LIMIT["split_minutes"]
    else:
        bank, manifest = teacher.development(RUN)
        check_split(manifest)
        details = {"bank": study.digest(bank / "manifest.json")}
        if phase == "labels":
            details.update(
                action="GNUbg native 2-ply on every training and validation play. Verify mover equities, next-roller probabilities, coverage and parent picks. No sealed games.",
                teacher=study.PLAN["teacher"],
                tools=protocol.FROZEN["artifacts"]["tools"],
                plays=manifest["development_plays"],
                workers=LIMIT["label_workers"],
                shard_size=labels.SHARD_ROWS,
            )
            work = partial(teacher.grade, experiment=RUN)
            minutes = LIMIT["development_label_minutes"]
        elif phase == "review":
            import suite04_review

            _, graded = teacher.completed(RUN)
            details.update(
                action="Freeze the deterministic training sample. Compare teacher and parent on 64 paired trials. Only trials 0-31 can set targets. Stop unless both upper 95% limits are negative. No fitting.",
                labels=graded["files"],
                units="Mover mEq, conditional log loss in nats. Game-clustered normal intervals.",
                seed=RULE["trial_seed"],
                reference_sha256=study.digest(protocol.REF),
                workers=LIMIT["game_workers"],
            )
            work = suite04_review.run
            minutes = LIMIT["review_minutes"]
        else:
            raise ValueError("Unknown Contact 04 phase")
    protocol.run(phase, minutes, details, work, experiment=RUN)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(*PHASES, "audit", "verify"))
    args = parser.parse_args()
    if args.phase == "audit":
        import suite04_review

        print(
            json.dumps(
                suite04_review.audit(), sort_keys=True, indent=2, allow_nan=False
            )
        )
    elif args.phase == "verify":
        validate()
        sources = history.checked_inputs(RUN)
        print(
            RUN.name,
            SHA,
            len(sources["additional_exclusions"]),
            "additional archives verified",
        )
    else:
        launch(args.phase)
