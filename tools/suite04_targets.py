"""Contact 04 conditional ranking targets and the paired, game-clustered gate."""

import math
import statistics
from collections import defaultdict

import numpy as np
import suite04 as driver
import suite_contact as study
import suite_fit_data as data

ARMS = tuple(driver.FIT["arms"])
TEMPERATURE = driver.FIT["temperature_mEq"]
WIDTH = study.FIT["shortlist"]
TRAIN = driver.PART["train"]
CONTRASTS = ("guarded_minus_softened", "guarded_minus_broad")


def block_mean(scores):
    """Mean mover advantage in mEq for one disjoint 32-trial block."""
    if len(scores) != 32 or not all(math.isfinite(x) for x in scores):
        raise ValueError("Invalid 32-trial block")
    return 1000 * statistics.fmean(scores)


def margins(gap, first):
    if (
        not math.isfinite(gap)
        or gap < driver.RULE["gap_mEq_inclusive"]
        or not math.isfinite(first)
    ):
        raise ValueError("Invalid teacher gap or first block")
    return (gap, gap / 2, (gap + min(0.0, first)) / 2)


def sigmoid(z):
    p = math.exp(-abs(z))
    return 1 / (1 + p) if z >= 0 else p / (1 + p)


def losses(gap, first, second):
    """Use B only to score the three fixed A-based predictions."""
    if not math.isfinite(second):
        raise ValueError("Nonfinite check block")
    target = sigmoid(second / TEMPERATURE)
    result = {}
    for arm, margin in zip(ARMS, margins(gap, first), strict=True):
        z = margin / TEMPERATURE
        result[arm] = math.log1p(math.exp(-abs(z))) + (
            (1 - target) * z if z >= 0 else -target * z
        )
    for control in ("softened", "broad"):
        result["guarded_minus_" + control] = result["guarded"] - result[control]
    return result


def estimate(ids, values, games=TRAIN["games"]):
    """All source games are clusters, including those with no selected moves."""
    if not values or games < 2 or not all(map(math.isfinite, values)):
        raise ValueError("Invalid loss population")
    mean = statistics.fmean(values)
    clusters = defaultdict(list)
    for game, v in zip(ids, values, strict=True):
        if game not in range(games):
            raise ValueError("Out-of-split game")
        clusters[game].append(v - mean)
    variance = (
        games / (games - 1) * math.fsum(math.fsum(v) ** 2 for v in clusters.values())
    )
    se = math.sqrt(variance) / len(values)
    return {"mean": mean, "se": se, "ci95": [mean - 1.96 * se, mean + 1.96 * se]}


def gate(sample, first, second):
    if not sample:
        raise ValueError("Empty review")
    ids, metrics = [], defaultdict(list)
    negative = reversed_count = 0
    for row, a, b in zip(sample, first, second, strict=True):
        ids.append(row["game"] - TRAIN["first"])
        gap = row["gap_mEq"]
        for key, value in losses(gap, a, b).items():
            metrics[key].append(value)
        negative += int(a < 0)
        reversed_count += int(gap + min(a, 0) < 0)
    estimates = {k: estimate(ids, v) for k, v in metrics.items()}
    return {
        "advance": all(estimates[k]["ci95"][1] < 0 for k in CONTRASTS),
        "log_loss_nats": estimates,
        "negative_first": negative,
        "guarded_reversals": reversed_count,
        "source_games": len(set(ids)),
        "clusters": TRAIN["games"],
    }


def distributions(equities, parent, first=None):
    """Keep the original pair mass, all other alternatives and all padding intact."""
    if (
        not 2 <= len(equities) <= WIDTH
        or parent not in range(len(equities))
        or not all(math.isfinite(x) for x in equities)
        or equities[0] != max(equities)
    ):
        raise ValueError("Bad shortlist")
    exp = [math.exp((v - equities[0]) * 1000 / TEMPERATURE) for v in equities]
    total = math.fsum(exp)
    result = np.zeros((len(ARMS), WIDTH), dtype=np.float64)
    result[:, : len(exp)] = [v / total for v in exp]
    if first is not None:
        gap = 1000 * (equities[0] - equities[parent])
        pair_mass = result[0, 0] + result[0, parent]
        for arm, margin in enumerate(margins(gap, first)[1:], start=1):
            p = sigmoid(margin / TEMPERATURE)
            result[arm, 0] = pair_mass * p
            result[arm, parent] = pair_mass * (1 - p)
    return result


def bank(path, first_by_id, *, size=TRAIN["decisions"]):
    """Build the training payload from labels and block A alone, in label order."""
    result = {
        "identity": np.empty((size, 2), dtype=np.int64),
        "parent": np.empty(size, dtype=np.int32),
        "indices": np.full((size, WIDTH), -1, dtype=np.int32),
        "targets": np.empty((size, len(ARMS), WIDTH), dtype=np.float64),
    }
    remaining = dict(first_by_id)
    last = (-1, -1)
    for i, row in zip(range(size), data.rows(path), strict=True):
        key = row["game"], row["turn"]
        if (
            key <= last
            or row["exact"]
            or key[0] not in range(TRAIN["first"], TRAIN["first"] + TRAIN["games"])
            or row["slot"] not in range(1, 17)
        ):
            raise ValueError("Wrong training identity")
        last = key
        order = study.training_indices(row)
        parent = order.index(row["parent"])
        result["identity"][i] = key
        result["parent"][i] = parent
        result["indices"][i, : len(order)] = order
        result["targets"][i] = distributions(
            [row["eq"][j] for j in order], parent, remaining.pop(key, None)
        )
    if remaining:
        raise ValueError("Unknown reviewed row")
    result["mask"] = result["indices"] >= 0
    return result
