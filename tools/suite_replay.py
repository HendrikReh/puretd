"""Paired phase ablations on archived dice. Never a qualification run."""

import argparse
import ctypes
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import suite_contact as study
import suite_eval_stats as stats
import suite_evaluate as evaluation
import suite_labels as labels
import suite_queue as queue
import suite_splits as splits
from export_bgnv_stdlib import export_pt_to_bgnv

ROOT = study.ROOT
FROZEN = ROOT / "logs" / evaluation.RUN
SHA = "b51d51e28c9202e585f70f7542b4821ddcdbcf2f062b3fa3a291c4824ee0f356"
OWNER = "codex/suite-contact-diagnosis"
ARMS = ("broad", "targeted")
MODES = ("full", "contact", "outside")
DICE = [(a, b) for a in range(1, 7) for b in range(a, 7)]
PROB = [(1 if a == b else 2) / 36 for a, b in DICE]
ROOT_ROLL = struct.Struct("26b2B")
WORKERS = 9
PAIRS = evaluation.GAMES["pairs"]
sys.path.insert(0, str(ROOT))
from backgammon_engine import opening_roll, switch_turn
from experiments.head_to_head.variance import pair_seed


def view(state, mover):
    board = (state.bar[1], *state.points, state.bar[0])
    return splits.flip(board) if mover else board


def policy(mode, slot, arm):
    """Choose at the root, never by the phase of a successor."""
    ordinary = 1 <= slot <= 16
    if (
        mode == "full"
        or (mode == "contact" and ordinary)
        or (mode == "outside" and not ordinary)
    ):
        return arm
    return "parent"


def correction(values, dice):
    mean = 0.0
    for p, v in zip(PROB, values, strict=True):
        mean += p * float(v)
    return float(values[DICE.index(tuple(sorted(dice)))]) - mean


class Replay:
    def __init__(self, out, models, seed):
        from c_api import puretd_py as api

        self.seed = seed
        self.api = api
        self.players = {
            k: api.Engine(str(models / (k + ".bin")), backend="neon")
            for k in stats.MODELS
        }
        self.reference = api.Engine(str(out / "reference.bin"), backend="neon")
        self.slot = ctypes.CDLL(str(out / "route.dylib")).suite_slot
        self.slot.argtypes = [ctypes.POINTER(ctypes.c_int32)]
        self.slot.restype = ctypes.c_size_t
        self.legal = self.reference.lib.get_legal_plays
        self.legal.argtypes = [
            ctypes.POINTER(api._CBoardState),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(api._CPlay),
            ctypes.c_int,
        ]
        self.legal.restype = ctypes.c_int
        self.plays = (api._CPlay * api.MAX_PLAYS)()

    def game(self, cache, changes, counts, pid, leg, arm, mode):
        rng = random.Random(pair_seed(self.seed, pid))
        state, dice = opening_roll(rng)
        luck = 0.0
        turn = 0
        while not state.is_game_over():
            if turn:
                dice = (rng.randint(1, 6), rng.randint(1, 6))
            board = view(state, state.turn)
            key = ROOT_ROLL.pack(*board, *dice)
            # Absolute color matters for native move order. Never share a
            # switched successor or an opening correction across colors/turns.
            key_id = (state.turn, turn == 0, key)
            if key_id not in cache:
                slot = self.slot((ctypes.c_int32 * 26)(*board))
                delta = (
                    correction(self.reference.dice_values(state), dice) if turn else 0.0
                )
                cache[key_id] = (slot, delta, {})
            slot, delta, moves = cache[key_id]
            own = state.turn == leg
            luck += delta if own else -delta
            player = policy(mode, slot, arm) if own else "parent"
            if player not in moves:
                moves[player] = self.players[player].best_move(state, dice)[:2]
            index, successor = moves[player]
            if own and mode == "full":
                n = self.legal(
                    ctypes.byref(self.api._python_to_c(state)),
                    *dice,
                    self.plays,
                    len(self.plays),
                )
                if (
                    not 0 <= n < len(self.plays)
                    or (index == -1) != (n == 0)
                    or index >= n
                ):
                    raise ValueError("Inconsistent legal move count")
                counts[slot, 0] += 1
                if n > 1:
                    counts[slot, 1] += 1
                    if "parent" not in moves:
                        moves["parent"] = self.players["parent"].best_move(state, dice)[
                            :2
                        ]
                    other, base = moves["parent"]
                    if other != index:
                        counts[slot, 2] += 1
                        changes.append(
                            {
                                "arm": arm,
                                "pair": pid,
                                "leg": leg,
                                "turn": turn,
                                "board": board,
                                "dice": dice,
                                "slot": slot,
                                "n": n,
                                "candidate": view(successor, state.turn),
                                "parent": view(base, state.turn),
                            }
                        )
            state = switch_turn(state) if index == -1 else successor
            turn += 1
            if turn > 1024:
                raise ValueError("Unexpected game length")
        raw = state.game_result() * (1 if state.winner() == leg else -1)
        return raw, luck, turn


def init(out, models, seed):
    global worker
    worker = Replay(out, models, seed)


def replay_pair(pid):
    cache, changes, games, counts = {}, [], {}, {}
    for arm in ARMS:
        counts[arm] = np.zeros((24, 3), dtype=np.int64)
        games[arm] = {
            mode: [
                worker.game(cache, changes, counts[arm], pid, leg, arm, mode)
                for leg in range(2)
            ]
            for mode in MODES
        }
    return pid, games, counts, changes, b"".join(k[-1] for k in cache)


def check_full(games, expected):
    got = np.asarray(games["full"])
    if got.shape != (2, 3) or not np.allclose(got, expected, rtol=0, atol=1e-11):
        raise ValueError(f"Full replay differs from archive: {got} vs {expected}")


def contrasts(values):
    """Input shape is (pairs, policies, legs, fields). Keep the common dice paired."""
    if not np.isfinite(values).all() or values.shape[1:] != (3, 2, 3):
        raise ValueError("Incomplete replay")
    raw = values[:, :, :, 0].mean(axis=2)
    adjusted = raw - values[:, :, :, 1].mean(axis=2)
    full, contact, outside = adjusted.T
    return {
        "raw": {k: stats.strength(v) for k, v in zip(MODES, raw.T, strict=True)},
        "adjusted": {
            k: stats.strength(v) for k, v in zip(MODES, adjusted.T, strict=True)
        },
        "full_minus_contact": stats.strength(full - contact),
        "full_minus_outside": stats.strength(full - outside),
        "interaction": stats.strength(full - contact - outside),
    }


def replay(
    out,
    deadline,
    *,
    inputs=None,
    models=FROZEN / "models",
    assets=None,
    seed=evaluation.GAMES["seed"],
):
    expected = {}
    for arm in ARMS:
        path = FROZEN / arm if inputs is None else inputs[arm]
        with np.load(path / "pairs.npz", allow_pickle=False) as archive:
            expected[arm] = np.stack(
                [archive[k] for k in ("raw", "luck", "turns")], axis=-1
            )
    totals = {arm: np.zeros((24, 3), dtype=np.int64) for arm in ARMS}
    values = {arm: np.empty((PAIRS, 3, 2, 3)) for arm in ARMS}
    with (
        (out / "changes.jsonl").open("x") as stream,
        (out / "roots.bin").open("xb") as roots,
        ProcessPoolExecutor(
            max_workers=WORKERS,
            initializer=init,
            initargs=(assets or out, models, seed),
        ) as pool,
    ):
        for i, (pid, games, counts, changes, keys) in enumerate(
            pool.map(replay_pair, range(PAIRS), chunksize=2, buffersize=WORKERS * 2)
        ):
            if pid != i or time.monotonic() > deadline:
                raise ValueError("Replay budget or order violated")
            for arm in ARMS:
                check_full(games[arm], expected[arm][pid])
                totals[arm] += counts[arm]
                values[arm][pid] = [games[arm][m] for m in MODES]
            roots.write(keys)
            for row in changes:
                print(json.dumps(row, separators=(",", ":")), file=stream)
            if (i + 1) % 100 == 0:
                print(i + 1, flush=True)
    np.savez(out / "games.npz", **values)
    return {
        arm: {"counts": totals[arm].tolist(), **contrasts(values[arm])} for arm in ARMS
    }


def reserved(out, plan, run):
    plan["owner"] = OWNER
    plan["run_id"] = out.name
    plan["freeze_sha256"] = SHA
    plan["budget_seconds"] = 7200
    plan["scope"] = (
        "Retrospective diagnosis only. Keep both Tier 1 stops. Abort on mismatch, failed worker or time limit."
    )
    labels.write_json(out / "plan.json", plan)
    receipt = queue.update(
        argparse.Namespace(
            command="reserve", run_id=out.name, owner=OWNER, plan=out / "plan.json"
        )
    )
    report = {"decision": "stop", "plan_sha256": receipt["plan_sha256"]}
    try:
        study.checked(out / "plan.json", receipt["plan_sha256"])
        report["results"] = run(out, time.monotonic() + plan["budget_seconds"])
        report["sha256"] = {
            f.name: study.digest(f)
            for f in out.iterdir()
            if f.is_file() and f.name != "plan.json"
        }
    except BaseException as exc:
        report["error"] = repr(exc)
        raise
    finally:
        labels.write_json(out / "report.json", report)
        queue.update(
            argparse.Namespace(
                command="finish",
                run_id=out.name,
                owner=OWNER,
                decision="stop",
                report=out / "report.json",
            )
        )


def setup(out):
    spec = study.load(FROZEN / "freeze.json", SHA)
    paths, _, _ = evaluation.verify_inputs(FROZEN, spec)
    inputs = {}
    for arm in ARMS:
        past = evaluation.completed(FROZEN / arm, arm)
        results, pairs = evaluation.audit_pairs(arm, FROZEN / arm, spec)
        if arm == "targeted":
            results["targeted_minus_broad_vs_parent"] = stats.strength(
                pairs - evaluation.audit_pairs("broad", FROZEN / "broad", spec)[1]
            )
        if past["decision"] != "stop" or results != past["results"]:
            raise ValueError("Changed baseline or decision")
        inputs[arm] = results["pairs_sha256"]
    source = paths["tools"] / "neondojo/crates/neongammon-engine/src"
    out.mkdir(mode=0o700)
    for name, digest in {
        "board.rs": "dc53f92a161d96008a2b78ff9162e4e6c9afb75f81a9243f0d1bfa4d6efa3eac",
        "routing.rs": "d2ffc2b44485effd5d0bb6e1ded04399f5b44d2f8b11f23749527da62b3a66ff",
    }.items():
        shutil.copyfile(study.checked(source / name, digest), out / name)
    shutil.copyfile(ROOT / "tools/suite_route.rs", out / "suite_route.rs")
    subprocess.run(
        [
            "rustc",
            "--edition=2024",
            "-O",
            "--crate-type=cdylib",
            "suite_route.rs",
            "-o",
            "route.dylib",
        ],
        cwd=out,
        check=True,
    )
    export_pt_to_bgnv(FROZEN / "models/reference.pt", out / "reference.bin")
    return {
        "hypothesis": "Off-route changes reduce the effect of ordinary contact improvements. Test full minus contact, outside alone, and interaction.",
        "inputs": inputs,
        "games": spec["strength"],
        "networks": spec["models"],
        "revisions": spec["revisions"],
        "routing": "Stage11R root slots 1..16 vs complement. Parent fallback and opponent. Raw cubeless, no table or search.",
        "modes": MODES,
        "workers": WORKERS,
        "interval": "95% normal interval over 5000 same-dice pair means, candidate mEq/game",
        "source_sha256": {
            str(f.relative_to(ROOT)): study.digest(f)
            for f in [
                *out.iterdir(),
                Path(__file__).resolve(),
                ROOT / "backgammon_engine.py",
                ROOT / "tools/suite_splits.py",
                ROOT / "c_engine/bg_cstructs.py",
            ]
        },
    }


if __name__ == "__main__":
    os.environ.update(
        BGC_BF16="0",
        BGC_EXPAND_DEDUP="1",
        PURETD_LIBDIR=str(ROOT / "c_api"),
        OMP_NUM_THREADS="1",
        VECLIB_MAXIMUM_THREADS="1",
    )
    out = ROOT / "logs/suite-contact-replay-01"
    reserved(out, setup(out), replay)
