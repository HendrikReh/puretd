"""Verify the label chain and reconstruct both arms from the full development lists."""

import json
import math
from collections import Counter
from itertools import batched
from pathlib import Path

import suite_contact as study
import suite_label_engines as engines
import suite_labels as labels
import suite_queue as queue


def rows(path):
    with path.open("rb") as stream:
        for line in stream:
            yield json.loads(line)


def receipt(folder, plan_sha):
    """Only the completed, queue-authenticated label run can supply a manifest."""
    entry = next(
        (r for r in queue.status()["history"] if r["run_id"] == labels.RUN), None
    )
    if not entry or not entry["finished_utc"] or entry["decision"] != "continue":
        raise ValueError("No successful label reservation")
    if (
        entry["plan_sha256"] != plan_sha
        or Path(entry["plan"]) != folder / "plan.json"
        or Path(entry["report"]) != folder / "report.json"
    ):
        raise ValueError("Unexpected label plan or report path")
    plan = study.load(folder / "plan.json", plan_sha)
    report = study.load(folder / "report.json", entry["report_sha256"])
    if (
        plan["owner"] != entry["owner"]
        or plan["run_id"] != labels.RUN
        or report["run_id"] != labels.RUN
        or report["decision"] != "continue"
        or report["plan_sha256"] != plan_sha
        or report["last_progress"]["stage"] != "complete"
    ):
        raise ValueError("Incomplete label report")
    digest = report["manifest_sha256"]
    manifest = study.load(folder / "manifest.json", digest)
    if (
        manifest["plan_sha256"] != plan_sha
        or manifest["slots"] != report["last_progress"]["slots"]
        or manifest["counts"] != report["last_progress"]["counts"]
    ):
        raise ValueError("Manifest and report disagree")
    return (
        plan,
        manifest,
        {
            "label_plan": plan_sha,
            "label_report": entry["report_sha256"],
            "manifest": digest,
        },
    )


def check_files(folder, manifest):
    expected = {"train.jsonl", "valid.jsonl", "reviews.jsonl"}
    shards = {
        f"shards/{split}-{i:04d}.jsonl"
        for split in labels.SPLITS
        for i in range(
            math.ceil(study.SPLIT["partitions"][split]["retained"] / labels.SHARD_ROWS)
        )
    }
    if set(manifest["files"]) != expected or set(manifest["shards"]) != shards:
        raise ValueError("Unexpected development files or shard coverage")
    for group in ("files", "shards"):
        for name, digest in manifest[group].items():
            study.checked(folder / name, digest)


def check_full(raw, graded, check_probs):
    """Replay the grade checks without consulting an engine or sealed record."""
    scores = []
    original = graded.get("original_probabilities", {})
    for i, (p, e) in enumerate(zip(graded["teacher"], graded["eq"], strict=True)):
        scores.append(None if graded["exact"] else [*original.get(str(i), p), -e])
    checked = engines.label(
        raw,
        {"slot": raw["slot"], "picks": [graded["parent"]]},
        [raw["game"], raw["turn"], scores],
        check_probs,
    )
    if "original_probabilities" in checked:
        checked["original_probabilities"] = {
            str(i): p for i, p in checked["original_probabilities"].items()
        }
    if checked != graded:
        raise ValueError("Full grade disagrees with frozen row or roundoff rule")


def full_rows(folder, paths, split, check_probs, counts):
    source = paths["bank"] / study.PLAN["split"][labels.SPLITS[split]]
    for i, batch in enumerate(batched(rows(source), labels.SHARD_ROWS)):
        shard = folder / f"shards/{split}-{i:04d}.jsonl"
        for raw, graded in zip(batch, rows(shard), strict=True):
            check_full(raw, graded, check_probs)
            n = len(graded["eq"])
            counts[split] += 1
            counts[split + "_plays"] += n
            counts["roundoff_plays"] += len(graded.get("original_probabilities", {}))
            if graded["exact"]:
                counts["exact_plays"] += n
                if split == "train":
                    continue
            else:
                counts["teacher_nonterminal"] += n
                if split == "train":
                    counts["trainable_decisions"] += 1
                    counts["train_shortlist_plays"] += min(n, study.FIT["shortlist"])
                else:
                    counts["validation_nonterminal"] += 1
            yield graded


def check_reviews(train, reviews, slots):
    actual = {
        str(s): {"eligible": 0, "reviewed": 0, "confirmed": 0}
        for s in study.REVIEW["slots"]
    }
    for row in train:
        if labels.eligible(row):
            actual[str(row["slot"])]["eligible"] += 1
    results = {}
    for expected, record in zip(study.review_sample(train), reviews, strict=True):
        blocks = record["blocks"]
        hit = study.confirmed(expected, blocks)
        if record != {
            **vars(expected),
            "seeds": list(expected.seeds),
            "confirmed": hit,
            "blocks": blocks,
        }:
            raise ValueError("Review order, seeds or confirmation changed")
        results[expected] = blocks
        stats = actual[str(expected.slot)]
        stats["reviewed"] += 1
        stats["confirmed"] += int(hit)
    if slots != actual:
        raise ValueError("Review counts differ")
    return study.ranking_weights(train, results), len(results) * 2 * study.REVIEW[
        "blocks"
    ] * study.REVIEW["trials_per_block"]


def verify(folder, plan_sha):
    plan, manifest, chain = receipt(folder, plan_sha)
    paths = {name: Path(path) for name, path in plan["paths"].items()}
    if labels.inputs(paths) != plan["inputs"]:
        raise ValueError("Label inputs or sources changed")
    check_files(folder, manifest)
    check_probs = engines.Engines(paths, 0).check_probs
    counts = Counter()
    train = list(full_rows(folder, paths, "train", check_probs, counts))
    weights, trials = check_reviews(
        train, rows(folder / "reviews.jsonl"), manifest["slots"]
    )
    counts["review_trial_plays"] = trials
    for i, (full, record) in enumerate(
        zip(train, rows(folder / "train.jsonl"), strict=True)
    ):
        expected = labels.shortlist(full, {arm: w[i] for arm, w in weights.items()})
        if record != expected:
            raise ValueError(f"Incorrect training shortlist or weights at row {i}")
    del train
    for full, record in zip(
        full_rows(folder, paths, "valid", check_probs, counts),
        rows(folder / "valid.jsonl"),
        strict=True,
    ):
        if record != full:
            raise ValueError("Changed validation grades or order")
    sums = {arm: math.fsum(w) for arm, w in weights.items()}
    for key in (
        "trainable_decisions",
        "train_shortlist_plays",
        "teacher_nonterminal",
        "exact_plays",
        "validation_nonterminal",
    ):
        if counts[key] != labels.LIMITS[key]:
            raise ValueError(f"Label budget mismatch for {key}")
    if (
        dict(counts) != manifest["counts"]
        or trials > labels.LIMITS["review_trial_plays_max"]
        or sums != manifest["weight_sums"]
        or any(abs(v - counts["trainable_decisions"]) > 1e-7 for v in sums.values())
    ):
        raise ValueError("Incomplete label coverage or incorrect weight totals")
    return {
        **chain,
        "files": manifest["files"],
        "slots": manifest["slots"],
        "counts": dict(counts),
        "weight_sums": sums,
    }
