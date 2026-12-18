"""Fit and seal both Contact 03 arms. No game or sealed checker evaluation."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import suite02 as protocol
import suite02_fit as paired
import suite02_labels as teacher
import suite02_play as play
import suite03 as driver
import suite_contact as study
import suite_eval_stats as stats
import suite_fit
import suite_fit_data as data
import suite_labels as labels

RUN = driver.RUN
RECIPE = RUN.plan["fit"]
ARMS = RECIPE["arms"]
RECEIPT_SHA = "fce6a6d2abe13ed6b29eaee49cc86e9d9649de13961552419526615302e277e6"


def inputs():
    """Reproduce the exact published review before spending either arm's budget."""
    protocol.inputs()
    evidence = study.load(study.SUITE / "suite-contact-results-03.json", RECEIPT_SHA)
    if driver.completed() != evidence:
        raise ValueError("Contact 03 receipts have changed")
    result = evidence["review"]["results"]
    if not result["advance"] or result["targeted"] != driver.weight_audit(
        result["confirmed"]
    ):
        raise ValueError("Review did not qualify for paired training")
    order = study.orders(RECIPE["order_seed"], driver.SIZE)
    if (
        hashlib.sha256(b"".join(x.tobytes() for x in order)).hexdigest()
        != RECIPE["shuffle_sha256"]
    ):
        raise ValueError("Wrong order for Contact 03")
    return evidence


def check_curve(curve, selected, experiment=RUN):
    recipe = experiment.plan["fit"]
    arms = recipe["arms"]
    size = experiment.plan["partition"]["train"]["decisions"]
    if len(curve) != len(arms) * recipe["epochs"] or set(selected) != set(arms):
        raise ValueError("Incomplete paired fit")
    expected = [(arm, e) for arm in arms for e in range(1, recipe["epochs"] + 1)]
    for row, (arm, epoch) in zip(curve, expected, strict=True):
        if (
            row["arm"] != arm
            or row["epoch"] != epoch
            or row["seed"] != recipe["order_seed"]
            or row["visits"] != size
            or row["updates"] * recipe["batch"] != size
            or not all(
                math.isfinite(row[k]) for k in ("loss", "pr", "probability_rmse")
            )
        ):
            raise ValueError("Unexpected epoch order, seed, compute or score")
        if epoch == recipe["selected_epoch"] and any(
            selected[arm][k] != v for k, v in row.items()
        ):
            raise ValueError("Selected export is not the fixed fourth epoch")


def validation(records, picks):
    """Diagnostic paired PR, resampling validation games only."""
    part = RUN.plan["partition"]["validation"]
    if (
        len(records) != part["decisions"]
        or set(picks) != set(stats.MODELS)
        or any(len(indices) != len(records) for indices in picks.values())
    ):
        raise ValueError("Incomplete validation")
    rows = []
    for i, record in enumerate(records):
        if (
            record["seed"] != RUN.seed_base + record["game"]
            or record["game"] not in range(part["first"], part["first"] + part["games"])
            or picks["parent"][i] != record["parent"]
        ):
            raise ValueError("Out-of-bank validation row or parent pick")
        rows.append(
            {
                "game": record["game"] - part["first"],
                "slot": record["slot"],
                "eq": record["eq"],
                "picks": {m: picks[m][i] for m in stats.MODELS},
            }
        )
    return stats.paired_pr(rows, part["games"])


def verify_exports(out, spec, deadline, *, experiment=RUN, estimate=validation):
    """Restore each checkpoint, verify frozen layers and independently rescore BGNV."""
    import suite_fit_train as train
    import torch

    models = out / "models"
    picks = study.load(out / "validation-picks.json", spec["picks_sha256"])
    names = ("parent", *experiment.plan["fit"]["arms"])
    folder, _ = teacher.completed(experiment)
    records = list(data.rows(folder / "valid.jsonl"))
    validator = train.Validation(
        study.checked(paired.VALIDATOR, paired.VALIDATOR_SHA), records
    )
    parent = train.fit.ProbNetwork.load(str(models / "parent.pt")).eval()
    original = parent.trunk[:6].state_dict()
    with TemporaryDirectory(dir=out) as tmp:
        for name in names:
            binary = models / (name + ".bin")
            entry = spec["baseline"] if name == "parent" else spec["arms"][name]
            if name != "parent":
                model = train.fit.ProbNetwork.load(str(models / (name + ".pt"))).eval()
                frozen = model.trunk[:6].state_dict()
                if frozen.keys() != original.keys() or not all(
                    torch.equal(frozen[k], v) for k, v in original.items()
                ):
                    raise ValueError("Changed one of the first three hidden layers")
                restored = Path(tmp) / (name + ".bin")
                train.fit.export_live(model, str(restored))
                study.checked(restored, entry["export_sha256"])
                study.checked(binary, entry["export_sha256"])
                study.checked(models / (name + ".pt"), entry["checkpoint_sha256"])
            observed = validator.score(binary, protocol.remaining(deadline))
            if validator.picks != picks[name] or any(
                entry[k] != v for k, v in observed.items()
            ):
                raise ValueError("Frozen model validation mismatch")
    estimates = estimate(records, picks)
    for name in names:
        entry = spec["baseline"] if name == "parent" else spec["arms"][name]
        if not math.isclose(estimates["all"][name]["pr"], entry["pr"], abs_tol=1e-10):
            raise ValueError("PR reconstruction failed")
    return estimates


def environment():
    return suite_fit.environment(study.checked(paired.VALIDATOR, paired.VALIDATOR_SHA))


def fit(out, deadline, details):
    result = paired.fit(out, deadline, RUN)
    spec = study.load(out / "freeze.json", result["freeze_sha256"])
    curve = study.load(out / "curve.json", spec["curve_sha256"])
    check_curve(curve, result["selected"])
    estimates = verify_exports(out, spec, deadline)
    if (
        inputs()["review"]["report_sha256"] != spec["review_sha256"]
        or environment() != details["environment"]
    ):
        raise ValueError("Fit inputs changed")
    spec.update(
        protocol=RUN.name,
        protocol_base=RUN.plan["base"],
        review_receipt_sha256=RECEIPT_SHA,
        fit_plan_sha256=study.digest(out / "plan.json"),
        routing=protocol.PIN["routing"],
        validation={
            "bootstrap_seed": stats.BOOT_SEED,
            "game_bootstraps": stats.BOOTSTRAPS,
            "paired_pr": estimates,
        },
        comparison=play.comparison(RUN),
    )
    play.check_freeze(out, spec, result, RUN)
    labels.write_json(out / "freeze.json", spec)
    for path in [
        out / "freeze.json",
        out / "curve.json",
        out / "validation-picks.json",
        *(out / "models").iterdir(),
    ]:
        path.chmod(0o400)
    result["freeze_sha256"] = study.digest(out / "freeze.json")
    print("Verified fourth-epoch models", spec["models"], flush=True)
    return result


def launch():
    evidence = inputs()
    details = {
        "action": "Fit broad then targeted, four epochs per arm. Use the same parent and fixed rank-only weighting. Re-export and verify both epoch-four models. No games or sealed checker access.",
        "environment": environment(),
        "review_receipt_sha256": RECEIPT_SHA,
        "review": evidence["review"]["report_sha256"],
        "bank": evidence["splits"]["results"]["manifest_sha256"],
        "labels": evidence["labels"]["results"]["files"],
        "weights": evidence["review"]["results"]["targeted"],
        "comparison": play.comparison(RUN),
        "validation": "GNUbg native 2-ply training teacher. Unweighted PR on all validation decisions. Whole-game bootstrap for diagnostics only.",
    }
    protocol.run(
        "fit",
        2 * driver.LIMIT["fit_minutes_per_arm"],
        details,
        lambda out, deadline: fit(out, deadline, details),
        experiment=RUN,
    )


def audit():
    evidence = inputs()
    out, spec, digest = play.frozen(RUN)
    _, result = protocol.previous("fit", RUN)
    plan = study.load(out / "plan.json", spec["fit_plan_sha256"])
    curve = study.load(out / "curve.json", spec["curve_sha256"])
    check_curve(curve, result["selected"])
    if (
        plan["phase"]["comparison"] != spec["comparison"]
        or plan["phase"]["weights"] != spec["weights"]
        or plan["phase"]["review_receipt_sha256"] != RECEIPT_SHA
        or spec["review_sha256"] != evidence["review"]["report_sha256"]
    ):
        raise ValueError("Unverified comparison inputs")
    picks = study.load(out / "validation-picks.json", spec["picks_sha256"])
    folder, _ = teacher.completed(RUN)
    if (
        validation(list(data.rows(folder / "valid.jsonl")), picks)
        != spec["validation"]["paired_pr"]
    ):
        raise ValueError("Validation report changed")
    return {
        "run": out.name,
        "freeze_sha256": digest,
        "report_sha256": study.digest(out / "report.json"),
        "fit_revision": plan["revision"],
        "active_seconds": result["active_seconds"],
        "curve": curve,
        "freeze": spec,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "audit"))
    args = parser.parse_args()
    if args.action == "fit":
        launch()
    else:
        print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))
