"""Attribute a paired screen to changed moves with paired parent continuations."""

import hashlib
import os
import random
import time
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import suite_contact as study
import suite_diagnose as diagnosis
import suite_eval_stats as stats
import suite_evaluate as evaluation
import suite_fit_data as data
import suite_replay as replay

from backgammon_engine import BoardState

REPEATS = 8
NAMESPACE = "suite-contact-continuation-01"
SEED = evaluation.GAMES["seed"]


def after(board, mover):
    """The saved successor is in the previous mover's frame. Keep native tie order."""
    b = replay.splits.flip(board) if mover else board
    points = list(b[1:25])
    bar = [b[25], b[0]]
    off = [
        15 - bar[0] - sum(max(0, x) for x in points),
        15 - bar[1] + sum(min(0, x) for x in points),
    ]
    return BoardState(points, bar, off, 1 - mover)


def stream(pair, leg, turn, rep, original, seed=SEED, namespace=NAMESPACE):
    if rep:
        token = f"{namespace}/{pair}/{leg}/{turn}/{rep}".encode("ascii")
        return random.Random(int.from_bytes(hashlib.sha256(token).digest(), "little"))
    rng = random.Random(replay.pair_seed(seed, pair))
    state, dice = replay.opening_roll(rng)
    for _ in range(turn):
        dice = rng.randint(1, 6), rng.randint(1, 6)
    if (state.turn + turn) % 2 != leg or list(dice) != original:
        raise ValueError("Wrong next roll or player")
    return rng


def start(model, ref):
    global parent, reference
    from c_api.puretd_py import Engine

    parent = Engine(str(model), backend="neon")
    reference = Engine(str(ref), backend="neon")


def difference(row, rep, roots, seed, namespace):
    leg = row["leg"]
    rng = stream(row["pair"], leg, row["turn"], rep, row["dice"], seed, namespace)
    a, b = (after(row[name], leg) for name in ("candidate", "parent"))
    luck = 0.0

    def advance(state, dice, sign):
        nonlocal luck
        if state.is_game_over():
            return state
        roots.extend(replay.ROOT_ROLL.pack(*replay.view(state, state.turn), *dice))
        delta = replay.correction(reference.dice_values(state), dice)
        luck += sign * (delta if state.turn == leg else -delta)
        _, successor, _ = parent.best_move(state, dice)
        return replay.switch_turn(state) if successor is None else successor

    for _ in range(1024):
        # If both paths merge, all subsequent moves and corrections cancel.
        if a.turn == b.turn and a.points == b.points and a.bar == b.bar:
            return 0, -luck
        if a.is_game_over() and b.is_game_over():
            raw = sum(
                sign * s.game_result() * (1 if s.winner() == leg else -1)
                for sign, s in [(1, a), (-1, b)]
            )
            return raw, raw - luck
        dice = rng.randint(1, 6), rng.randint(1, 6)
        a, b = advance(a, dice, 1), advance(b, dice, -1)
    raise ValueError("Continuation exceeded 1024 turns")


def simulate(row, *, seed, namespace):
    roots = bytearray()
    return [
        difference(row, rep, roots, seed, namespace) for rep in range(REPEATS + 1)
    ], roots


def identity(row):
    return row["pair"], row["leg"], row["turn"], diagnosis.request_key(row)


def validate(samples, original):
    """Addition of all one-turn deviations must reproduce the archived paired score."""
    raw = original[:, 0, :, 0].mean(axis=1)
    adjusted = raw - original[:, 0, :, 1].mean(axis=1)
    if not np.allclose(
        samples[:, 0, :], np.stack((raw, adjusted), axis=1), rtol=0, atol=1e-10
    ):
        raise ValueError("Continuation sums do not reproduce the archived pair")


def summary(rows, values, folder=diagnosis.REPLAY):
    output = {}
    with np.load(folder / "games.npz", allow_pickle=False) as archive:
        for arm in replay.ARMS:
            samples = np.zeros((replay.PAIRS, 24, 1 + REPEATS, 2))
            for row, delta in zip(rows, values, strict=True):
                if row["arm"] == arm:
                    samples[row["pair"], row["slot"]] += delta / 2
            validate(samples.sum(axis=1), archive[arm])
            output[arm] = {}
            for name, slots in diagnosis.GROUPS.items():
                sample = samples[:, list(slots)].sum(axis=1)
                original = sample[:, 0, 1]
                extra = sample[:, 1:, 1].mean(axis=1)
                output[arm][name] = {
                    "original": stats.strength(original),
                    "additional": stats.strength(extra),
                    "additional_raw": stats.strength(sample[:, 1:, 0].mean(axis=1)),
                    "additional_minus_original": stats.strength(extra - original),
                }
    return output


def run(
    out,
    deadline,
    *,
    folder=diagnosis.REPLAY,
    seed=SEED,
    namespace=NAMESPACE,
    model=replay.FROZEN / "models/parent.bin",
    ref=diagnosis.REPLAY / "reference.bin",
):
    rows = list(data.rows(folder / "changes.jsonl"))
    unique = {identity(row): row for row in rows}
    answers = {}
    with (
        (out / "roots.bin").open("xb") as roots,
        ProcessPoolExecutor(
            max_workers=replay.WORKERS, initializer=start, initargs=(model, ref)
        ) as pool,
    ):
        tasks = pool.map(
            partial(simulate, seed=seed, namespace=namespace),
            unique.values(),
            chunksize=2,
            buffersize=2 * replay.WORKERS,
        )
        for key, (scores, positions) in zip(unique, tasks, strict=True):
            if time.monotonic() > deadline:
                raise TimeoutError("Continuation budget")
            roots.write(positions)
            answers[key] = scores
            if len(answers) % 100 == 0:
                print(len(answers), "/", len(unique), flush=True)
    values = np.asarray([answers[identity(row)] for row in rows])
    if not np.isfinite(values).all() or values.shape != (len(rows), 1 + REPEATS, 2):
        raise ValueError("Incomplete continuation set")
    np.save(out / "differences.npy", values, allow_pickle=False)
    return {
        "unique": len(unique),
        "changes": len(rows),
        "estimates": summary(rows, values, folder),
    }


if __name__ == "__main__":
    os.environ.update(
        BGC_BF16="0",
        BGC_EXPAND_DEDUP="1",
        PURETD_LIBDIR=str(study.ROOT / "c_api"),
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    spec = study.load(replay.FROZEN / "freeze.json", replay.SHA)
    evaluation.verify_inputs(replay.FROZEN, spec)
    prior = diagnosis.previous()
    out = study.ROOT / "logs" / NAMESPACE
    out.mkdir(mode=0o700)
    replay.reserved(
        out,
        {
            "hypothesis": "Single remaining dice sequences obscure the expected effect of the changed moves.",
            "replay_sha256": study.digest(diagnosis.REPLAY / "report.json"),
            "changes_sha256": prior["sha256"]["changes.jsonl"],
            "sources": {
                name: study.digest(study.ROOT / "tools" / name)
                for name in (
                    "suite_diagnose.py",
                    "suite_replay.py",
                    "suite_continuation.py",
                )
            },
            "networks": spec["models"],
            "games": spec["strength"],
            "groups": list(diagnosis.GROUPS),
            "sample": "All changes on full-policy paths. Play out both choices with raw parent on both sides until terminal or convergence. Same 4L correction every remaining turn.",
            "streams": "Original remaining dice (require pairwise reconstruction) then SHA256 little-endian of run_id/pair/leg/turn/rep for rep 1..8, common to moves and arms. Report separately.",
            "units": "Candidate mover mEq per original game. Sum within legs and average within original pair IDs. 95% normal intervals over 5000 pairs.",
            "workers": replay.WORKERS,
            "extra_per_decision": REPEATS,
        },
        run,
    )
