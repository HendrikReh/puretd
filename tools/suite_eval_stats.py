"""Prespecified paired estimates for the two contact candidates and their parent."""

import hashlib
import math

import numpy as np

MODELS = ("parent", "broad", "targeted")
CONTRASTS = (("targeted", "broad"), ("broad", "parent"), ("targeted", "parent"))
SLOTS = (8, 13, 1)
BOOTSTRAPS = 10000
BOOT_SEED = 1309101
SAMPLE = 8192
SAMPLE_KEY = "suite-contact-01/referee"


def sample_indices(records, size=SAMPLE):
    def order(i):
        row = records[i]
        key = f"{SAMPLE_KEY}/{row['game']}/{row['turn']}"
        return hashlib.sha256(key.encode("ascii")).digest()

    if len(records) < size:
        raise ValueError("Incomplete referee population")
    return sorted(range(len(records)), key=order)[:size]


def observation(row, grades, picks):
    n = len(row["candidates"])
    if (
        len(grades) != n
        or n < 2
        or set(picks) != set(MODELS)
        or not all(math.isfinite(x) and abs(x) <= 3.000001 for x in grades)
        or any(type(i) is not int or i not in range(n) for i in picks.values())
    ):
        raise ValueError("Invalid checker grades or picks")
    return {
        "game": row["game"],
        "turn": row["turn"],
        "slot": row["slot"],
        "eq": grades,
        "picks": picks,
    }


def paired_pr(records, games, resamples=BOOTSTRAPS):
    """Resample entire games once per draw. Use decision-weighted ratios in each slice."""
    names = ("all", "targets", "remaining", *map(str, SLOTS))
    totals = np.zeros((games, len(names), 1 + len(MODELS)), dtype=np.float64)
    changed = np.zeros((len(names), len(CONTRASTS)), dtype=np.int64)
    for row in records:
        g, slot, grades, picks = row["game"], row["slot"], row["eq"], row["picks"]
        if g not in range(games) or slot not in range(1, 17):
            raise ValueError("Out-of-scope game or slot")
        best = max(grades)
        losses = [1.0, *(500 * (best - grades[picks[m]]) for m in MODELS)]
        differences = [int(picks[a] != picks[b]) for a, b in CONTRASTS]
        for j in (0, 1, 3 + SLOTS.index(slot)) if slot in SLOTS else (0, 2):
            totals[g, j] += losses
            changed[j] += differences
    sums = totals.sum(axis=0)
    if np.any(sums[:, 0] == 0):
        raise ValueError("Missing contact group")
    point = sums[:, 1:] / sums[:, :1]
    rng = np.random.Generator(np.random.PCG64(BOOT_SEED))
    draws = np.empty((resamples, len(names), len(MODELS)))
    flat = totals.reshape(games, -1)
    for start in range(0, resamples, 128):
        n = min(128, resamples - start)
        ids = rng.integers(0, games, size=(n, games)) + np.arange(n)[:, None] * games
        counts = np.bincount(ids.ravel(), minlength=n * games).reshape(n, games)
        aggregate = (counts @ flat).reshape(n, len(names), -1)
        if np.any(aggregate[:, :, 0] == 0):
            raise ValueError("Empty bootstrap stratum")
        draws[start : start + n] = aggregate[:, :, 1:] / aggregate[:, :, :1]

    def estimate(value, distribution):
        return {
            "pr": float(value),
            "ci95": np.percentile(distribution, [2.5, 97.5]).tolist(),
        }

    result = {}
    for j, name in enumerate(names):
        stats = {
            "decisions": int(sums[j, 0]),
            "games_with_decisions": int(np.count_nonzero(totals[:, j, 0])),
        }
        for k, m in enumerate(MODELS):
            stats[m] = estimate(point[j, k], draws[:, j, k])
        for k, (a, b) in enumerate(CONTRASTS):
            i, h = MODELS.index(a), MODELS.index(b)
            stats[f"{a}-{b}"] = {
                **estimate(point[j, i] - point[j, h], draws[:, j, i] - draws[:, j, h]),
                "disagreements": int(changed[j, k]),
            }
        result[name] = stats
    return result


def strength(values):
    if values.ndim != 1 or len(values) < 2 or not np.isfinite(values).all():
        raise ValueError("Invalid pair means")
    mean = 1000 * float(values.mean())
    se = 1000 * float(values.std(ddof=1)) / math.sqrt(len(values))
    return {
        "mean_mEq": mean,
        "se_mEq": se,
        "ci95_mEq": [mean - 1.96 * se, mean + 1.96 * se],
    }


def pair_scores(archive, n):
    if not np.array_equal(archive["pair_id"], np.arange(n)):
        raise ValueError("Incorrect pair order")
    for field in ("raw", "luck", "turns", "corrected", "cube_value", "ended_by_drop"):
        if archive[field].shape != (n, 2):
            raise ValueError("Incomplete paired games")
    if (
        not np.isin(abs(archive["raw"]), [1, 2, 3]).all()
        or np.any(archive["cube_value"] != 1)
        or archive["ended_by_drop"].any()
        or np.any(archive["turns"] < 1)
        or np.any(archive["corrected"] != archive["turns"] - 1)
    ):
        raise ValueError("Invalid money outcome, cube or luck correction coverage")
    raw = archive["raw"].mean(axis=1)
    luck = archive["luck"].mean(axis=1)
    correction = strength(luck)
    if not correction["se_mEq"]:
        raise ValueError("Degenerate luck distribution")
    z = correction["mean_mEq"] / correction["se_mEq"]
    adjusted = strength(raw - luck)
    healthy = abs(z) < 3
    passed = healthy and adjusted["mean_mEq"] >= 1.5 and adjusted["ci95_mEq"][1] > 0
    return {
        "raw": strength(raw),
        "adjusted": adjusted,
        "luck_z": z,
        "max_abs_raw": float(np.abs(archive["raw"]).max()),
        "max_abs_adjusted": float(np.abs(archive["raw"] - archive["luck"]).max()),
        "healthy": healthy,
        "tier1": passed,
        "stage124_positive_lower_bound": bool(adjusted["ci95_mEq"][0] > 0),
    }, raw - luck
