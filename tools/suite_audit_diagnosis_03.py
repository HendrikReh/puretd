"""Audit Contact 03 development diagnosis and summarize changes per original pair."""

import json
from collections import Counter

import numpy as np
import suite03_diagnose as driver
import suite_contact as study
import suite_continuation as continuation
import suite_diagnose as diagnosis
import suite_eval_stats as stats
import suite_fit_data as data
import suite_replay as replay


def change_groups(row, shared):
    slot = row["slot"]
    g, t = row["gnubg"], row["tachi"]
    phase = "race" if not slot else "ordinary" if slot <= 16 else "special"
    agreement = (
        "both_favor"
        if min(g, t) > 0
        else "both_oppose"
        if max(g, t) < 0
        else "mixed_or_tied"
    )
    groups = ("all", phase, f"slot{slot}", "shared" if shared else "other", agreement)
    if slot == 1:
        # Exploratory timing split. Turn 0 is the opening roll, counting both sides.
        return (*groups, "slot1_early" if row["turn"] < 20 else "slot1_later")
    return groups


def contributions(rows, values, pairs):
    """Each contrast includes zero contributions for all other pairs and moves."""
    if (
        values.shape != (len(rows), 1 + continuation.REPEATS, 2)
        or not np.isfinite(values).all()
    ):
        raise ValueError("Incomplete continuation matrix")
    keys = [continuation.identity(row) for row in rows]
    frequency = Counter(keys)
    by_arm = {arm: {} for arm in replay.ARMS}
    counts = {arm: Counter() for arm in replay.ARMS}
    seen = set()
    for row, key, delta in zip(rows, keys, values, strict=True):
        arm, pid, leg, turn = (row[k] for k in ("arm", "pair", "leg", "turn"))
        ident = (arm, pid, leg, turn)
        if (
            ident in seen
            or pid not in range(pairs)
            or leg not in (0, 1)
            or row["slot"] not in range(24)
        ):
            raise ValueError("Wrong or duplicate occurrence")
        seen.add(ident)
        gain = np.array([delta[0, 1], delta[1:, 1].mean(), row["gnubg"], row["tachi"]])
        for group in change_groups(row, frequency[key] == 2):
            counts[arm][group] += 1
            if group not in by_arm[arm]:
                by_arm[arm][group] = np.zeros((pairs, 4))
            by_arm[arm][group][pid] += gain / 2

    def summary(a):
        original, extra, gnu, tachi = a.T
        return {
            key: stats.strength(x)
            for key, x in (
                ("original", original),
                ("additional", extra),
                ("gnubg", gnu),
                ("tachi", tachi),
                ("additional_minus_original", extra - original),
                ("additional_minus_gnubg", extra - gnu),
                ("additional_minus_tachi", extra - tachi),
            )
        }

    empty = np.zeros((pairs, 4))
    broad, targeted = (by_arm[k] for k in replay.ARMS)
    groups = sorted(broad.keys() | targeted.keys())
    if not np.array_equal(broad.get("shared", empty), targeted.get("shared", empty)):
        raise ValueError("Shared changes must cancel")
    return {
        group: {
            **{
                arm: {
                    "changes": counts[arm][group],
                    **summary(by_arm[arm].get(group, empty)),
                }
                for arm in replay.ARMS
            },
            "targeted_minus_broad": summary(
                targeted.get(group, empty) - broad.get(group, empty)
            ),
        }
        for group in groups
    }


def audit():
    inputs, _, evidence = driver.archives()
    folder, original, first = driver.prior("replay")
    graded, judgments, second = driver.prior("diagnosis")
    runs, simulation, last = driver.prior("continuation")
    records = {}
    for rec, result in ((first, original), (second, judgments), (last, simulation)):
        plan = study.load(
            study.ROOT / "logs" / rec["run_id"] / "plan.json", rec["plan_sha256"]
        )
        phase = plan["phase"]
        if (
            phase["freeze_sha256"] != evidence["freeze_sha256"]
            or phase["seed"] != evidence["seed"]
            or phase["pair_seeds_sha256"] != evidence["pair_seeds_sha256"]
            or (rec != first and phase["replay_sha256"] != first["report_sha256"])
            or (rec == last and phase["diagnosis_sha256"] != second["report_sha256"])
        ):
            raise ValueError("Different diagnostic inputs")
        records[rec["run_id"]] = {
            k: rec[k] for k in ("decision", "plan_sha256", "report_sha256")
        }
        records[rec["run_id"]]["files"] = result["files"]
        if "roots.bin" in result["files"]:
            n, rest = divmod(
                (study.ROOT / "logs" / rec["run_id"] / "roots.bin").stat().st_size,
                replay.ROOT_ROLL.size,
            )
            if not n or rest:
                raise ValueError("Incomplete exclusion archive")
            records[rec["run_id"]]["roots"] = n

    policies = original["summary"]
    counts = {arm: policies[arm]["counts"] for arm in replay.ARMS}
    with np.load(folder / "games.npz", allow_pickle=False) as archive:
        for arm in replay.ARMS:
            values = archive[arm]
            with np.load(inputs[arm] / "pairs.npz", allow_pickle=False) as raw:
                expected = np.stack([raw[k] for k in ("raw", "luck", "turns")], axis=-1)
                np.testing.assert_allclose(values[:, 0], expected, atol=1e-11, rtol=0)
            if {**replay.contrasts(values), "counts": counts[arm]} != policies[arm]:
                raise ValueError("Different counterfactual results")
    rows = list(data.rows(graded / "contrasts.jsonl"))
    for source, row in zip(data.rows(folder / "changes.jsonl"), rows, strict=True):
        if any(row[k] != v for k, v in source.items()):
            raise ValueError("Misaligned changes")
    if (
        diagnosis.aggregate(rows, counts, replay.PAIRS) != judgments["summary"]["paths"]
        or len({diagnosis.request_key(r) for r in rows})
        != judgments["summary"]["unique"]
    ):
        raise ValueError("Referee contrasts changed")
    deltas = np.load(runs / "differences.npy", allow_pickle=False)
    saved = simulation["summary"]
    if (
        len(rows) != saved["changes"]
        or len({continuation.identity(r) for r in rows}) != saved["unique"]
        or continuation.summary(rows, deltas, folder) != saved["estimates"]
    ):
        raise ValueError("Different continuation results")
    groups = contributions(rows, deltas, replay.PAIRS)
    for arm in replay.ARMS:
        for group in diagnosis.GROUPS:
            for field in ("additional", "original"):
                np.testing.assert_allclose(
                    groups[group][arm][field]["ci95_mEq"],
                    saved["estimates"][arm][group][field]["ci95_mEq"],
                    atol=1e-10,
                    rtol=0,
                )
    return {
        "games_sha256": driver.RECEIPT_SHA,
        "records": records,
        "policies": policies,
        "distinct_grades": judgments["summary"]["unique"],
        "distinct_paths": saved["unique"],
        "changes": len(rows),
        "extra_per_change": continuation.REPEATS,
        "contributions": groups,
    }


def review_transfer(scores, teacher_mEq, game_ids, games):
    """Retrospective training-only check. Never fit the mixture on the second half."""
    n = len(scores)
    if (
        scores.shape != (n, 64)
        or teacher_mEq.shape != (n,)
        or game_ids.shape != (n,)
        or not np.isfinite(scores).all()
        or not np.isfinite(teacher_mEq).all()
        or np.any(teacher_mEq < 5)
        or games < 2
        or not np.isin(game_ids, np.arange(games)).all()
    ):
        raise ValueError("Invalid training comparisons")
    a, b = (s.mean(axis=1) * 1000 for s in np.split(scores, 2, axis=1))
    first_pass = (a >= 5) & (
        a > 2000 * scores[:, :32].std(axis=1, ddof=1) / np.sqrt(32)
    )
    mixed = (teacher_mEq + a) / 2

    def mean(values, mask):
        v = values[mask]
        if len(v) == 0:
            raise ValueError("Empty review group")
        avg = float(v.mean())
        residual = np.bincount(game_ids[mask], weights=v - avg, minlength=games)
        se = float(np.sqrt(games / (games - 1) * (residual @ residual)) / len(v))
        return {"mean": avg, "ci95": [avg - 1.96 * se, avg + 1.96 * se]}

    def loss(prediction):
        # Conditional teacher vs parent log loss with temperature 20 mEq.
        z = prediction / 20
        return np.logaddexp(0, z) - z / (1 + np.exp(-b / 20))

    # A softer teacher with no continuation information controls for weaker margins.
    softened = teacher_mEq / 2
    guarded = (teacher_mEq + np.minimum(a, 0)) / 2
    result = {}
    for key, mask in (
        ("all", np.ones(n, dtype=bool)),
        ("negative_first", a < 0),
        ("confirmed_first", first_pass),
        ("other_first", (a >= 0) & ~first_pass),
    ):
        result[key] = {
            "count": int(mask.sum()),
            "source_games": len(np.unique(game_ids[mask])),
            "teacher_mEq": mean(teacher_mEq, mask),
            "first_mEq": mean(a, mask),
            "second_mEq": mean(b, mask),
            "teacher_log_loss": mean(loss(teacher_mEq), mask),
            "softened_log_loss": mean(loss(softened), mask),
            "mixed_minus_softened": mean(loss(mixed) - loss(softened), mask),
            "guarded_log_loss": mean(loss(guarded), mask),
            "guarded_minus_teacher": mean(loss(guarded) - loss(teacher_mEq), mask),
            "guarded_minus_softened": mean(loss(guarded) - loss(softened), mask),
            "mixed_log_loss": mean(loss(mixed), mask),
            "mixed_minus_teacher": mean(loss(mixed) - loss(teacher_mEq), mask),
            "guarded_reversals": int((mask & (guarded < 0)).sum()),
        }
    return result


def training_review():
    run = driver.RUN
    folder, review = driver.protocol.previous("review", run)
    source = study.checked(folder / "reviews.jsonl", review["files"]["reviews.jsonl"])
    rows = list(data.rows(source))
    part = run.plan["partition"]["train"]
    if len(rows) != review["reviewed"] or len(
        {(r["game"], r["turn"]) for r in rows}
    ) != len(rows):
        raise ValueError("Changed training review")
    return review_transfer(
        np.array([r["scores"] for r in rows]),
        np.array([r["gap_mEq"] for r in rows]),
        np.array([r["game"] - part["first"] for r in rows]),
        part["games"],
    )


def aggregate_report():
    """Publish only counts, checksums and paired estimates. Round after auditing."""
    report = audit()

    def interval(x):
        return [round(v, 6) for v in (x["mean_mEq"], *x["ci95_mEq"])]

    report["units"] = (
        "mEq per original game [mean, lower 95%, upper 95%]. Review uses mEq per choice or log loss in nats."
    )
    report["training_review"] = training_review()
    report["policies"] = {
        arm: {
            "turns_choices_changes_by_slot": v["counts"],
            **{name: interval(x) for name, x in v["adjusted"].items()},
            **{
                key: interval(v[key])
                for key in ("full_minus_contact", "full_minus_outside", "interaction")
            },
        }
        for arm, v in report["policies"].items()
    }
    groups = report.pop("contributions")
    report["contributions"] = {
        group: {
            arm: {
                key: interval(x) if key != "changes" else x
                for key, x in metrics.items()
                if group == "all"
                or key in ("changes", "original", "additional", "gnubg", "tachi")
            }
            for arm, metrics in values.items()
            if arm != "targeted_minus_broad" or not group.startswith("slot")
        }
        for group, values in groups.items()
    }
    return report


if __name__ == "__main__":
    print(json.dumps(aggregate_report(), sort_keys=True, indent=2, allow_nan=False))
