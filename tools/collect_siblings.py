#!/usr/bin/env python3
"""Collect sibling-complete cubeful-money position banks for DAgger distillation.

Unlike `tools/collect_positions.py` (which saves only the single chosen state per
turn), this collector records:
  1. Every non-terminal legal post-move sibling on each checker turn (with the
     exact opponent cube perspective & `is_cube_action` bit queried during play).
  2. All three cube-phase encodings (`W_no_double`, `W_doubled`, `V_pre_cube`)
     whenever a player can offer the cube, upweighted on borderline decisions.

Per-turn balanced sample weights (`w`) ensure close rival moves and cube
decisions are never drowned out by high-branching doubles turns while still
supervising every blunder sibling so off-policy argmax jitter cannot occur.

Output `.npz` is directly compatible with
`tools/distill.py --teacher ... --use-weights`.

npz keys: `enc` (N x 200 cubeful features), `w` (N per-row sample weights),
`game_mode` ("cubeful-money"), `model` (acting model basenames joined by "+"),
`game_offsets`, `game_ids` and `meta` (JSON with counts, models and seed).

Usage:
  python tools/collect_siblings.py \\
      --models best_models/cubeful_money_512_512_256_256.pt \\
      --games 20000 --workers 14 --seed 1 --out working_models/cf_sib_bank.npz
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO_ROOT, os.path.join(_REPO_ROOT, "c_engine")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def _worker(args):
    (
        wid,
        n_games,
        model_path,
        jacoby,
        base_seed,
        explore_prob,
        max_plies,
    ) = args
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

    import torch

    torch.set_num_threads(1)

    import bg_fast

    from backgammon_engine import BLACK, WHITE, BoardState
    from encoding import OPP_OFF_INDEX, TERMINAL_OFF_THRESHOLD, CubePerspective
    from model import load_model
    from modes import CubeOwner, MatchState, cube_perspective
    from td_agent import TDAgent

    rng = random.Random(base_seed * 100_003 + wid)
    net = load_model(model_path)
    net.eval()

    enc_chunks: list[np.ndarray] = []
    w_chunks: list[np.ndarray] = []
    lengths = []
    n_kept = 0
    n_disc = 0
    n_checker_rows = 0
    n_cube_rows = 0

    cube_buf = np.zeros((3, 200), dtype=np.float32)

    with torch.no_grad():
        for _ in range(n_games):
            state = BoardState.initial()
            ms = MatchState(cube_owner=CubeOwner.CENTERED, cube_value=1, jacoby=jacoby)
            game_encs: list[np.ndarray] = []
            game_ws: list[np.ndarray] = []
            game_chk = 0
            game_cub = 0

            # Opening roll (non-doubles determines who moves first)
            while True:
                d1, d2 = rng.randint(1, 6), rng.randint(1, 6)
                if d1 != d2:
                    break
            state.turn = WHITE if d1 > d2 else BLACK

            finished = False
            for ply in range(max_plies):
                player = state.turn
                if ply > 0:
                    # Cube phase
                    if ms.can_offer(player) and ms.cube_value < 64:
                        no_double_persp = cube_perspective(ms.cube_owner, player)
                        base196 = bg_fast.encode_state(state)
                        cube_buf[:, :196] = base196
                        cube_buf[:, 196:] = 0.0
                        # Row 0: W_no_double (is_cube_action=0)
                        cube_buf[0, 196 + int(no_double_persp)] = 1.0
                        # Row 1: W_doubled (THEIRS, is_cube_action=0)
                        cube_buf[1, 196 + int(CubePerspective.THEIRS)] = 1.0
                        # Row 2: V_pre_cube (no_double_persp, is_cube_action=1)
                        cube_buf[2, 196 + int(no_double_persp)] = 1.0
                        cube_buf[2, 199] = 1.0

                        vals = net(torch.from_numpy(cube_buf[:2])).flatten().numpy()
                        v_nd = float(vals[0])
                        v_dt = 2.0 * float(vals[1])

                        borderline = (abs(v_dt - v_nd) < 0.15) or (
                            abs(v_dt - 1.0) < 0.15
                        )
                        cw = 3.0 if borderline else 1.5
                        game_encs.append(cube_buf.copy())
                        game_ws.append(np.full(3, cw, dtype=np.float32))
                        game_cub += 3

                        should_double = TDAgent._money_cube_decision(
                            v_nd, v_dt, no_double_persp, jacoby
                        )
                        if should_double:
                            if v_dt > 1.0:
                                finished = True
                                break
                            ms = ms.after_take(player)

                    d1, d2 = rng.randint(1, 6), rng.randint(1, 6)

                base_feats, lazy_next = bg_fast.get_legal_plays_encoded(state, (d1, d2))
                n_plays = len(lazy_next)
                if n_plays == 0:
                    state = state.copy()
                    state.turn = 1 - player
                    continue

                opp = 1 - player
                opp_persp = cube_perspective(ms.cube_owner, opp)
                opp_can_double = ms.can_offer(opp) and ms.cube_value < 64

                feats = np.empty((n_plays, 200), dtype=np.float32)
                feats[:, :196] = base_feats
                feats[:, 196:] = 0.0
                feats[:, 196 + int(opp_persp)] = 1.0
                if opp_can_double:
                    feats[:, 199] = 1.0

                opp_vals = net(torch.from_numpy(feats)).flatten().numpy()

                term_mask = base_feats[:, OPP_OFF_INDEX] >= TERMINAL_OFF_THRESHOLD
                if term_mask.any():
                    gammons_count = (not jacoby) or (
                        ms.cube_owner != CubeOwner.CENTERED
                    )
                    for i in np.flatnonzero(term_mask):
                        gr = float(lazy_next[int(i)].game_result())
                        opp_vals[i] = -gr if gammons_count else -1.0

                non_term_idx = np.flatnonzero(~term_mask)
                if len(non_term_idx) > 0:
                    nt_vals = opp_vals[non_term_idx]
                    order = np.argsort(nt_vals, kind="stable")
                    best_v = float(nt_vals[order[0]])
                    w_nt = np.empty(len(non_term_idx), dtype=np.float32)

                    # Top-3 + close rivals within 100 mEq (capped at 6) get w=1.0;
                    # remaining blunder siblings share a capped budget of 2.0.
                    hi_count = 0
                    for rank, pos in enumerate(order):
                        if rank < 3 or (
                            hi_count < 6 and (float(nt_vals[pos]) - best_v) <= 0.10
                        ):
                            w_nt[pos] = 1.0
                            hi_count += 1
                        else:
                            w_nt[pos] = -1.0  # sentinel for rest
                    n_rest = len(non_term_idx) - hi_count
                    if n_rest > 0:
                        rest_w = min(1.0, 2.0 / n_rest)
                        w_nt[w_nt < 0.0] = rest_w

                    game_encs.append(feats[non_term_idx])
                    game_ws.append(w_nt)
                    game_chk += len(non_term_idx)

                # Choose move (optionally explore among top-3 to widen sibling coverage)
                if (
                    explore_prob > 0.0
                    and ply > 0
                    and n_plays > 1
                    and rng.random() < explore_prob
                ):
                    k_top = min(3, n_plays)
                    top_k = np.argsort(opp_vals, kind="stable")[:k_top]
                    chosen_idx = int(top_k[rng.randrange(k_top)])
                else:
                    chosen_idx = int(np.argmin(opp_vals))

                state = lazy_next[chosen_idx]
                if state.is_game_over():
                    finished = True
                    break

            if finished and game_encs:
                enc_chunks.append(np.concatenate(game_encs, axis=0))
                w_chunks.append(np.concatenate(game_ws, axis=0))
                lengths.append(game_chk + game_cub)
                n_kept += 1
                n_checker_rows += game_chk
                n_cube_rows += game_cub
            else:
                lengths.append(0)
                n_disc += 1

    enc_out = (
        np.concatenate(enc_chunks, axis=0)
        if enc_chunks
        else np.empty((0, 200), dtype=np.float32)
    )
    w_out = (
        np.concatenate(w_chunks, axis=0)
        if w_chunks
        else np.empty((0,), dtype=np.float32)
    )
    return enc_out, w_out, n_kept, n_disc, n_checker_rows, n_cube_rows, lengths


def _run_tasks(tasks, workers):
    """Yield `(task_index, result)` pairs as tasks finish.

    `workers == 1` runs in-process (no pickling, easy to debug); the
    caller's torch thread count is restored afterwards.
    """
    if workers == 1:
        import torch

        n_threads = torch.get_num_threads()
        try:
            for idx, task in enumerate(tasks):
                yield idx, _worker(task)
        finally:
            torch.set_num_threads(n_threads)
        return
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_worker, t): idx for idx, t in enumerate(tasks)}
        for fut in as_completed(futs):
            yield futs[fut], fut.result()


def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Collect sibling-complete cubeful-money bank."
    )
    ap.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="One or more acting models (.pt); games are split evenly "
        "across them (DAgger mix).",
    )
    ap.add_argument(
        "--games",
        type=int,
        required=True,
        help="Total self-play games across all models.",
    )
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--seed", type=int, default=20261209)
    ap.add_argument("--jacoby", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--explore-prob", type=float, default=0.05)
    ap.add_argument("--max-plies", type=int, default=1500)
    ap.add_argument("--out", required=True, help="Output .npz path")
    args = ap.parse_args(argv)

    # Fail fast on a non-cubeful net instead of a shape error inside a worker.
    from model import load_model
    from tools.collect_positions import check_game_mode

    for mpath in args.models:
        check_game_mode(load_model(mpath), "cubeful-money")

    # Spawned workers inherit these before numpy/torch load Accelerate.
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

    t0 = time.perf_counter()
    n_models = len(args.models)
    tasks = []
    wid = 0
    for m_idx, mpath in enumerate(args.models):
        m_games = args.games // n_models + (1 if m_idx < (args.games % n_models) else 0)
        # Split into ~4 chunks per worker for good load balance
        n_chunks = min(m_games, max(args.workers * 4, 1))
        for c in range(n_chunks):
            g = m_games // n_chunks + (1 if c < (m_games % n_chunks) else 0)
            if g > 0:
                tasks.append(
                    (
                        wid,
                        g,
                        mpath,
                        args.jacoby,
                        args.seed,
                        args.explore_prob,
                        args.max_plies,
                    )
                )
                wid += 1

    lengths = [None] * len(tasks)
    encs = [None] * len(tasks)
    ws = [None] * len(tasks)
    tot_kept = tot_disc = tot_chk = tot_cub = 0
    done_tasks = 0

    for idx, (e, w, kept, disc, chk, cub, sizes) in _run_tasks(tasks, args.workers):
        lengths[idx] = sizes
        encs[idx] = e
        ws[idx] = w
        tot_kept += kept
        tot_disc += disc
        tot_chk += chk
        tot_cub += cub
        done_tasks += 1
        if done_tasks == len(tasks) or done_tasks % max(len(tasks) // 10, 1) == 0:
            el = time.perf_counter() - t0
            print(
                f"  [{done_tasks:3d}/{len(tasks)}] kept={tot_kept}/{args.games} "
                f"rows={tot_chk + tot_cub:,} (chk={tot_chk:,}, cube={tot_cub:,}) "
                f"in {el:.1f}s ({tot_kept / max(el, 1e-6):.1f} games/s)",
                flush=True,
            )

    total_rows = sum(len(a) for a in encs if a is not None)
    enc_all = np.empty((total_rows, 200), dtype=np.float32)
    w_all = np.empty((total_rows,), dtype=np.float32)
    pos = 0
    for i in range(len(encs)):
        e = encs[i]
        w = ws[i]
        encs[i] = None
        ws[i] = None
        if e is not None and len(e):
            n = len(e)
            enc_all[pos : pos + n] = e
            w_all[pos : pos + n] = w
            pos += n

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    meta = json.dumps(
        {
            "mode": "cubeful",
            "models": [os.path.basename(m) for m in args.models],
            "games": args.games,
            "kept": tot_kept,
            "discarded": tot_disc,
            "checker_rows": tot_chk,
            "cube_rows": tot_cub,
            "explore_prob": args.explore_prob,
            "jacoby": args.jacoby,
            "seed": args.seed,
        }
    )
    from tools.bank_split import game_index
    sizes = [size for chunk in lengths for size in chunk]
    np.savez(
        args.out,
        **game_index(enc_all, sizes, args.games, tot_disc),
        enc=enc_all,
        w=w_all,
        game_mode=np.array("cubeful-money"),
        model=np.array("+".join(os.path.basename(m) for m in args.models)),
        meta=np.array(meta.encode("utf-8")),
    )
    el = time.perf_counter() - t0
    w_mean = float(w_all.mean()) if total_rows else 0.0
    print(
        f"Saved {args.out}: {total_rows:,} rows "
        f"(chk={tot_chk:,}, cube={tot_cub:,}, w_mean={w_mean:.3f}) "
        f"from {tot_kept} games (disc={tot_disc}) in {el:.1f}s "
        f"({os.path.getsize(args.out) / 1e6:.1f} MB)",
        flush=True,
    )


if __name__ == "__main__":
    main()
