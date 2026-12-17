"""Reproduce the Contact 02 decision from local development receipts, without play."""

import json
from collections import Counter

import numpy as np
import suite02 as protocol
import suite02_labels as teacher
import suite02_review as review
import suite_contact as study
import suite_fit_data as data
import suite_queue as queue
import suite_replay as replay


def summary(rows):
    """Independently recompute the two thresholds from all paired scores."""
    rule = review.REVIEW
    n = rule["paired_trials"]
    scores = np.asarray([row["scores"] for row in rows], dtype=np.float64)
    if scores.shape != (len(rows), n) or not np.isfinite(scores).all():
        raise ValueError("Invalid trial scores")
    mean = scores.mean(axis=1) * 1000
    se = scores.std(axis=1, ddof=1) * (1000 / np.sqrt(n))
    large = mean >= rule["min_gain_mEq"]
    precise = mean > rule["min_se_exclusive"] * se
    passed = large & precise
    for name, actual in (("mean_mEq", mean), ("se_mEq", se)):
        if not np.allclose([r[name] for r in rows], actual, atol=1e-10, rtol=0):
            raise ValueError(f"Incorrect {name}")
    if not np.array_equal([r["confirmed"] for r in rows], passed):
        raise ValueError("Incorrect confirmation")
    return {
        "below_minimum_gain": int((~large).sum()),
        "sufficient_gain_but_imprecise": int((large & ~precise).sum()),
        "confirmed": int(passed.sum()),
        "median_paired_se_mEq": round(float(np.median(se)), 6),
    }


def audit():
    labels, graded = teacher.completed()
    out = protocol.LOG / "suite-contact-review-02"
    record = next(
        (r for r in queue.status()["history"] if r["run_id"] == out.name), None
    )
    if not record or record["owner"] != protocol.OWNER or not record["finished_utc"]:
        raise ValueError("Missing or active review")
    plan = study.load(out / "plan.json", record["plan_sha256"])
    report = study.load(out / "report.json", record["report_sha256"])
    if (
        plan["protocol_sha256"] != protocol.PLAN_SHA
        or plan["run_id"] != out.name
        or plan["phase"]["bank"] != graded["bank_sha256"]
        or plan["phase"]["labels"] != graded["files"]
        or report["plan_sha256"] != record["plan_sha256"]
        or report["decision"] != record["decision"]
        or "error" in report
    ):
        raise ValueError("Mismatched or failed review")
    result = report["results"]
    for name in ("selected.jsonl", "reviews.jsonl", "roots.bin"):
        study.checked(out / name, result["files"][name])
    eligible, sample = review.choose(data.rows(labels / "train.jsonl"))
    rows = list(data.rows(out / "reviews.jsonl"))
    for source, selected, row in zip(
        sample, data.rows(out / "selected.jsonl"), rows, strict=True
    ):
        if source != selected or any(row[k] != v for k, v in source.items()):
            raise ValueError("Review differs from fixed training sample")
    stats = summary(rows)
    by_slot = Counter(str(r["slot"]) for r in rows)
    confirmed = {s: 0 for s in by_slot}
    for row in rows:
        confirmed[str(row["slot"])] += int(row["confirmed"])
    proceed = stats["confirmed"] >= review.REVIEW["min_confirmed"]
    plays = 2 * len(sample) * review.TRIALS
    roots, remainder = divmod((out / "roots.bin").stat().st_size, replay.ROOT_ROLL.size)
    if (
        remainder
        or not roots
        or result["labels"] != graded["files"]
        or eligible != result["eligible"]
        or len(sample) != result["reviewed"]
        or by_slot != result["reviewed_by_slot"]
        or confirmed != result["confirmed_by_slot"]
        or stats["confirmed"] != result["confirmed"]
        or result["trial_plays"] != plays
        or plays > review.REVIEW["max_trial_plays"]
        or result["advance"] != proceed
        or report["decision"] != ("continue" if proceed else "stop")
    ):
        raise ValueError("Wrong coverage or decision")
    return {
        "protocol_sha256": protocol.PLAN_SHA,
        "owner": protocol.OWNER,
        "labels": {
            "run": labels.name,
            "report_sha256": study.digest(labels / "report.json"),
            **json.loads((labels / "report.json").read_bytes()),
        },
        "review": {"run": out.name, "report_sha256": record["report_sha256"], **report},
        "audit": {**stats, "roll_records": roots},
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, indent=2, allow_nan=False))
