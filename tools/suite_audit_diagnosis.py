"""Reproduce the contact diagnosis from local receipts, without launching games."""

import json

import numpy as np
import suite_contact as study
import suite_continuation as continuation
import suite_diagnose as diagnosis
import suite_eval_stats as stats
import suite_fit_data as data
import suite_queue as queue
import suite_replay as replay


def receipt(folder):
    record = next(x for x in queue.status()["history"] if x["run_id"] == folder.name)
    if record["owner"] != replay.OWNER or record["decision"] != "stop":
        raise ValueError("Missing or active diagnosis")
    plan = study.load(folder / "plan.json", record["plan_sha256"])
    report = study.load(folder / "report.json", record["report_sha256"])
    if (
        report["plan_sha256"] != record["plan_sha256"]
        or plan["freeze_sha256"] != replay.SHA
        or plan["replay_sha256"] != study.digest(diagnosis.REPLAY / "report.json")
    ):
        raise ValueError("Mismatched inputs")
    for name, digest in report["sha256"].items():
        study.checked(folder / name, digest)
    return report["results"]


def partition(rows, values, pairs):
    """Descriptive only. Tie on either side belongs with disagreement."""
    groups = ("both_favor", "both_oppose", "mixed_or_tied")
    contributions = {arm: np.zeros((pairs, 3)) for arm in replay.ARMS}
    gaps = {arm: np.zeros((pairs, 2)) for arm in replay.ARMS}
    for row, scores in zip(rows, values, strict=True):
        arm, pair = row["arm"], row["pair"]
        g, t = row["gnubg"], row["tachi"]
        k = 0 if min(g, t) > 0 else 1 if max(g, t) < 0 else 2
        gain = float(scores[1:, 1].mean())
        contributions[arm][pair, k] += gain / 2
        gaps[arm][pair] += (gain - np.array([g, t])) / 2
    return {
        arm: {
            "by_judgment": {
                name: stats.strength(z)
                for name, z in zip(groups, contributions[arm].T, strict=True)
            },
            "continuation_minus_judge": {
                name: stats.strength(z)
                for name, z in zip(diagnosis.REFS, gaps[arm].T, strict=True)
            },
        }
        for arm in replay.ARMS
    }


def audit():
    prior = diagnosis.previous()["results"]
    counts = {arm: prior[arm]["counts"] for arm in replay.ARMS}
    with np.load(diagnosis.REPLAY / "games.npz", allow_pickle=False) as archive:
        for arm in replay.ARMS:
            if {**replay.contrasts(archive[arm]), "counts": counts[arm]} != prior[arm]:
                raise ValueError("Inconsistent phase contrasts")
            with np.load(
                replay.FROZEN / arm / "pairs.npz", allow_pickle=False
            ) as original:
                expected = np.stack(
                    [original[k] for k in ("raw", "luck", "turns")], axis=-1
                )
                np.testing.assert_allclose(
                    archive[arm][:, 0], expected, atol=1e-11, rtol=0
                )
    grades = study.ROOT / "logs/suite-contact-diagnosis-01"
    paths = receipt(grades)
    rows = list(data.rows(grades / "contrasts.jsonl"))
    for source, row in zip(
        data.rows(diagnosis.REPLAY / "changes.jsonl"), rows, strict=True
    ):
        if any(source[k] != row[k] for k in source):
            raise ValueError("Misaligned changes")
    if (
        diagnosis.aggregate(rows, counts, replay.PAIRS) != paths["paths"]
        or diagnosis.sealed_contrasts() != paths["matched_pr_gap"]
    ):
        raise ValueError("Inconsistent referee contrasts")
    folder = study.ROOT / "logs" / continuation.NAMESPACE
    saved = receipt(folder)
    values = np.load(folder / "differences.npy", allow_pickle=False)
    if continuation.summary(rows, values) != saved["estimates"]:
        raise ValueError("Inconsistent continuations")
    return partition(rows, values, replay.PAIRS)


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2, allow_nan=False))
