"""Fit the matched contact arms. Publish only the fixed fourth epoch."""

import argparse
import json
import math
import shutil
import time
from collections import defaultdict

import suite02 as protocol
import suite02_labels as teacher
import suite02_review as review
import suite_contact as study
import suite_fit
import suite_fit_data as data
import suite_labels as labels

VALIDATOR = protocol.LOG / "suite-contact-fit-tools-01/suite_contact_validate"
VALIDATOR_SHA = "b22fa53687a75506bf190d944da3c37db4714da2085a99ea2bc26e421f4f2692"


def prepared(experiment=protocol.CONTACT02):
    folder, graded = teacher.completed(experiment)
    reviews, receipt = protocol.previous("review", experiment)
    if (
        receipt["labels"] != graded["files"]
        or receipt["confirmed"] < experiment.plan["review"]["min_confirmed"]
    ):
        raise ValueError("Wrong bank or insufficient confirmations")
    for name, digest in receipt["files"].items():
        study.checked(reviews / name, digest)
    return folder, graded, reviews, receipt


def training_rows(folder, graded, reviews, receipt, experiment=protocol.CONTACT02):
    eligible, sample = review.choose(data.rows(folder / "train.jsonl"), experiment)
    if eligible != receipt["eligible"] or len(sample) != receipt["reviewed"]:
        raise ValueError("Review population changed")
    confirmed = set()
    for item, saved, row in zip(
        sample,
        data.rows(reviews / "selected.jsonl"),
        data.rows(reviews / "reviews.jsonl"),
        strict=True,
    ):
        if item != saved or row != {
            **item,
            "scores": row["scores"],
            **review.confirm(row["scores"]),
        }:
            raise ValueError("Review confirmation changed")
        if row["confirmed"]:
            confirmed.add((item["game"], item["turn"]))
    size = graded["counts"]["train"]
    if (
        len(confirmed) != receipt["confirmed"]
        or size != protocol.PART["train"]["decisions"]
    ):
        raise ValueError("Review coverage changed")
    weights = review.weights(size, len(confirmed), experiment.plan["review"])
    if (
        weights[True] != receipt["targeted"]["confirmed"]
        or weights[False] != receipt["targeted"]["other"]
    ):
        raise ValueError("Review weight mismatch")
    result = []
    for row in data.rows(folder / "train.jsonl"):
        hit = (row["game"], row["turn"]) in confirmed
        result.append(labels.shortlist(row, {"broad": 1.0, "targeted": weights[hit]}))
    if len(result) != size or any(
        abs(math.fsum(r["weights"][arm] for r in result) - size) > 1e-7
        for arm in experiment.plan["fit"]["arms"]
    ):
        raise ValueError("Unmatched fit weights")
    return result


def changes(rows, picks):
    """Signed mover gain in PR units across all choices, including agreements."""
    groups = defaultdict(list)
    for row, pick in zip(rows, picks, strict=True):
        parent = row["parent"]
        gain = 500 * (row["eq"][pick] - row["eq"][parent])
        for name in ("all", str(row["slot"])):
            groups[name].append((pick != parent, gain))
    return {
        key: {
            "decisions": len(values),
            "changed": sum(x for x, _ in values),
            "gains_pr": math.fsum(max(0, g) for _, g in values) / len(values),
            "regressions_pr": math.fsum(min(0, g) for _, g in values) / len(values),
        }
        for key, values in groups.items()
    }


def fit(out, deadline, experiment=protocol.CONTACT02):
    folder, graded, reviews, receipt = prepared(experiment)
    records = training_rows(folder, graded, reviews, receipt, experiment)
    return fit_arms(
        out, deadline, experiment, folder, graded, reviews, records, receipt["targeted"]
    )


def fit_arms(
    out,
    deadline,
    experiment,
    folder,
    graded,
    reviews,
    records,
    weight_spec,
    *,
    targets=None,
):
    """Share the parent, feature cache, training loop and native scoring across arms."""
    import suite_fit_train as train
    import torch

    recipe = experiment.plan["fit"]
    torch.set_num_threads(1)
    protocol.inputs()
    if (
        recipe["batch"] != train.FIT["batch"]
        or recipe["epochs"] != train.FIT["epochs"]
        or (targets is None and recipe["arms"] != train.FIT["arms"])
        or (targets is not None and list(targets) != recipe["arms"])
        or recipe["selected_epoch"] != recipe["epochs"]
        or train.distill.TEMPERATURE != train.FIT["temperature"]
        or train.FIT["frozen_hidden_layers"] != 3
    ):
        raise ValueError("Changed matched recipe")
    bank, manifest = teacher.development(experiment)
    models = out / "models"
    models.mkdir()
    parent = train.fit.ProbNetwork.load(str(protocol.MODEL)).eval()
    train.fit.export_live(parent, str(models / "parent.bin"))
    study.checked(models / "parent.bin", protocol.PIN["parent_bin"])
    shutil.copyfile(protocol.MODEL, models / "parent.pt")
    shutil.copyfile(protocol.OLD / "models/reference.pt", models / "reference.pt")
    validation = list(data.rows(folder / "valid.jsonl"))
    scorer = train.Validation(VALIDATOR, validation)
    baseline = scorer.score(models / "parent.bin", protocol.remaining(deadline))
    if (
        baseline["plays"] != manifest["partitions"]["validation"]["legal_alternatives"]
        or baseline["decisions"] != protocol.PART["validation"]["decisions"]
    ):
        raise ValueError("Changed validation coverage")
    arrays, weights = train.training_bank(
        parent,
        records,
        arms=recipe["arms"],
        limits={
            "trainable_decisions": len(records),
            "train_shortlist_plays": graded["counts"]["shortlist"],
        },
    )
    del records
    selected = {}
    picks_by_model = {"parent": scorer.picks}
    curve = []
    elapsed = {}
    for arm in recipe["arms"]:
        started = time.monotonic()
        limit = min(
            deadline, started + 60 * experiment.plan["limits"]["fit_minutes_per_arm"]
        )
        epochs = train.epochs(
            parent,
            arrays,
            weights[arm],
            recipe["order_seed"],
            limit,
            shuffle_sha=recipe["shuffle_sha256"],
            rank_target=None if targets is None else targets[arm],
        )
        path = models / (arm + ".bin")
        for model, epoch in epochs:
            train.fit.export_live(model, str(path))
            score = scorer.score(path, protocol.remaining(limit))
            stats = {**epoch, **score, "arm": arm, "export_sha256": study.digest(path)}
            curve.append(stats)
            print(json.dumps(stats), flush=True)
            labels.write_json(out / "curve.json", curve)
            if epoch["epoch"] == recipe["selected_epoch"]:
                picks = scorer.picks
                meta = {
                    **stats,
                    "protocol": experiment.name,
                    "manifest": graded["bank_sha256"],
                }
                saved = train.publish(out, model, meta)
                shutil.copyfile(out / arm / "selected.pt", models / (arm + ".pt"))
                if (
                    scorer.score(out / arm / "selected.bin", protocol.remaining(limit))
                    != score
                    or picks != scorer.picks
                ):
                    raise ValueError("Export validation picks changed")
                picks_by_model[arm] = picks
                selected[arm] = {**saved, "changes": changes(validation, picks)}
        results = [r for r in curve if r["arm"] == arm]
        if (
            len(results) != recipe["epochs"]
            or sum(r["visits"] for r in results) != recipe["visits_per_arm"]
            or sum(r["updates"] for r in results) != recipe["updates_per_arm"]
            or arm not in selected
        ):
            raise ValueError("Compute budget mismatch")
        protocol.remaining(limit)
        elapsed[arm] = time.monotonic() - started
    labels.write_json(out / "validation-picks.json", picks_by_model)
    study.checked(bank / "manifest.json", graded["bank_sha256"])
    freeze = {
        "models": {f.name: study.digest(f) for f in models.iterdir()},
        "recipe": recipe,
        "curve_sha256": study.digest(out / "curve.json"),
        "picks_sha256": study.digest(out / "validation-picks.json"),
        "weights": weight_spec,
        "arms": selected,
        "baseline": baseline,
        "split": manifest,
        "teacher": study.PLAN["teacher"],
        "artifacts": protocol.FROZEN["artifacts"],
        "protocol_sha256": experiment.sha,
        "review_sha256": study.digest(reviews / "report.json"),
        "labels": graded["files"],
        "policy": "Raw 0-ply all phases, no cube, no table",
        "games": experiment.plan["paired_games"],
        "referees": experiment.plan["checker"],
    }
    labels.write_json(out / "freeze.json", freeze)
    return {
        "selected": selected,
        "active_seconds": elapsed,
        "baseline": baseline,
        "freeze_sha256": study.digest(out / "freeze.json"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--retry", type=int, default=0)
    args = parser.parse_args()
    folder, graded, reviews, receipt = prepared()
    details = {
        "action": "Fit matched arms on the same features and order, freeze both epoch-four exports. Report validation PR and gross gains and regressions, with no test decisions.",
        "environment": suite_fit.environment(study.checked(VALIDATOR, VALIDATOR_SHA)),
        "review": study.digest(reviews / "report.json"),
        "labels": study.digest(folder / "report.json"),
        "bank": graded["bank_sha256"],
        "weights": receipt["targeted"],
    }
    protocol.run(
        "fit", 2 * protocol.LIMIT["fit_minutes_per_arm"], details, fit, args.retry
    )
