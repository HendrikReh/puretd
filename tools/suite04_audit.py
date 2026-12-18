"""Independent checks for the fixed training sample, two loss contrasts and masks."""

import hashlib
import math

import numpy as np
import suite04 as driver
import suite_contact as study
import suite_fit_data as data

TRAIN = driver.PART["train"]


def independent_sample(path, *, size=TRAIN["decisions"]):
    """Derive the sample from full legal lists, independently of shortlist selection."""
    candidates = []
    last = (-1, -1)
    for _, row in zip(range(size), data.rows(path), strict=True):
        game, turn = row["game"], row["turn"]
        if (
            game not in range(TRAIN["first"], TRAIN["first"] + TRAIN["games"])
            or row["seed"] != driver.RUN.seed_base + game
            or row["player"] != turn % 2
            or row["slot"] not in range(1, 17)
            or turn < 0
            or (game, turn) <= last
            or row["exact"]
        ):
            raise ValueError("Invalid training source")
        last = game, turn
        scores = row["eq"]
        winner = scores.index(max(scores))
        parent = row["parent"]
        gap = (scores[winner] - scores[parent]) * 1000
        if gap >= 5:
            key = hashlib.sha256(
                f"suite-contact-04/review/{game}/{turn}".encode("ascii")
            ).hexdigest()
            candidates.append(
                (
                    key,
                    {
                        "game": game,
                        "turn": turn,
                        "player": row["player"],
                        "slot": row["slot"],
                        "gap_mEq": gap,
                        "teacher": row["candidates"][winner],
                        "parent": row["candidates"][parent],
                    },
                )
            )
    return len(candidates), [r for _, r in sorted(candidates)[:6144]]


def check_losses(sample, first, second, result):
    """Vectorized check of soft-label cross entropy and game-clustered errors."""
    n = len(sample)
    x, y = np.asarray(first), np.asarray(second)
    if (
        n == 0
        or x.shape != (n, 32)
        or y.shape != (n, 32)
        or not np.isfinite(x).all()
        or not np.isfinite(y).all()
    ):
        raise ValueError("Invalid paired review shape")
    a, b = 1000 * x.mean(axis=1), 1000 * y.mean(axis=1)
    gap = np.array([r["gap_mEq"] for r in sample])
    ids = np.array([r["game"] for r in sample]) - TRAIN["first"]
    if not np.isin(ids, np.arange(8192)).all():
        raise ValueError("Wrong source games")
    z = np.stack([gap, gap / 2, (gap + np.minimum(a, 0)) / 2], axis=1) / 20
    t = np.exp(-np.logaddexp(0, -b / 20))
    loss = np.logaddexp(0, z) - t[:, None] * z
    cols = np.column_stack((loss, loss[:, 2] - loss[:, 1], loss[:, 2] - loss[:, 0]))
    avg = cols.mean(axis=0)
    residual = np.zeros((8192, 5))
    np.add.at(residual, ids, cols - avg)
    se = np.sqrt((residual**2).sum(axis=0) * 8192 / 8191) / n
    lo, hi = avg - 1.96 * se, avg + 1.96 * se
    keys = [
        "broad",
        "softened",
        "guarded",
        "guarded_minus_softened",
        "guarded_minus_broad",
    ]
    for i, k in enumerate(keys):
        actual = result["log_loss_nats"][k]
        np.testing.assert_allclose(
            [actual["mean"], actual["se"], *actual["ci95"]],
            [avg[i], se[i], lo[i], hi[i]],
            rtol=0,
            atol=1e-12,
        )
    if (
        result["advance"] != bool(np.all(hi[3:] < 0))
        or result["source_games"] != len(np.unique(ids))
        or result["clusters"] != 8192
        or result["negative_first"] != int((a < 0).sum())
        or result["guarded_reversals"] != int((gap + a < 0).sum())
    ):
        raise ValueError("Gate decision or coverage differs")


def check_bank(bank, path, first_by_id, expected_plays, *, size=TRAIN["decisions"]):
    """Rebuild the distributions directly from the ordered raw teacher labels."""
    if set(bank) != {"identity", "parent", "indices", "mask", "targets"}:
        raise ValueError("Unexpected data in training payload")
    scores = np.full((size, 4), -np.inf)
    indices = np.full((size, 4), -1, dtype=np.int32)
    parents = np.empty(size, dtype=np.int32)
    ids = np.empty((size, 2), dtype=np.int64)
    subset = []
    block = []
    for i, row in zip(range(size), data.rows(path), strict=True):
        key = row["game"], row["turn"]
        ids[i] = key
        eq = row["eq"]
        choices = sorted(range(len(eq)), key=lambda j: -eq[j])[:4]
        if row["parent"] not in choices:
            choices[3] = row["parent"]
        indices[i, : len(choices)] = choices
        scores[i, : len(choices)] = [eq[j] for j in choices]
        parents[i] = choices.index(row["parent"])
        if key in first_by_id:
            subset.append(i)
            block.append(first_by_id[key])
    mask = np.isfinite(scores)
    if mask.sum() != expected_plays or not subset or len(subset) != len(first_by_id):
        raise ValueError("Incomplete target bank")
    for k, v in (
        ("identity", ids),
        ("parent", parents),
        ("indices", indices),
        ("mask", mask),
    ):
        np.testing.assert_array_equal(bank[k], v, strict=True)
    probability = np.exp((scores - scores[:, :1]) / 0.020)
    probability /= probability.sum(axis=1, keepdims=True)
    expected = np.repeat(probability[:, None, :], 3, axis=1)
    rows = np.asarray(subset)
    p = parents[rows]
    pair = probability[rows, 0] + probability[rows, p]
    g = scores[rows, 0] - scores[rows, p]
    for j, diff in ((1, g / 2), (2, (g + np.minimum(block, 0) / 1000) / 2)):
        z = diff / 0.020
        expected[rows, j, 0] = pair * np.exp(-np.logaddexp(0, -z))
        expected[rows, j, p] = pair * np.exp(-np.logaddexp(0, z))
    targets = bank["targets"]
    if (
        targets.shape != expected.shape
        or not np.isfinite(targets).all()
        or np.any(targets < 0)
        or np.any(targets.transpose(0, 2, 1)[~mask] != 0)
    ):
        raise ValueError("Invalid probabilities or padding")
    np.testing.assert_allclose(targets, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(targets.sum(axis=2), 1, rtol=0, atol=1e-12)


def receipt(phase):
    name = driver.RUN.run_id(phase)
    rec = next(
        (r for r in driver.protocol.queue.status()["history"] if r["run_id"] == name),
        None,
    )
    if not rec or rec["owner"] != driver.RUN.owner or not rec["finished_utc"]:
        raise ValueError("Missing completed Contact 04 reservation")
    folder = driver.protocol.LOG / name
    plan = study.load(folder / "plan.json", rec["plan_sha256"])
    report = study.load(folder / "report.json", rec["report_sha256"])
    if (
        plan["protocol_sha256"] != driver.SHA
        or plan["protocol"] != driver.PLAN
        or plan["owner"] != rec["owner"]
        or plan["run_id"] != name
        or rec["decision"] != report["decision"]
        or report["plan_sha256"] != rec["plan_sha256"]
        or "error" in report
        or "results" not in report
        or not math.isfinite(report["seconds"])
        or not 0 <= report["seconds"] <= plan["minutes"] * 60
    ):
        raise ValueError("Invalid Contact 04 receipt")
    return (
        folder,
        plan["phase"],
        {
            "run": name,
            "revision": plan["revision"],
            "report_sha256": rec["report_sha256"],
            **report,
        },
    )
