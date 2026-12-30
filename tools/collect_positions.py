#!/usr/bin/env python3
"""Collect self-play positions for distillation.

Plays `--games` self-play games with the acting model through the
trainers' own episode collectors and writes every encoded row to an
npz, so the rows are exactly what TD training would see for that net:
  cubeless-prob5   train_prob5._collect_one_episode: one row per turn,
                   196 features
  cubeful-money    trainer.collect_episode: cube-phase rows
                   (is_cube_action=1) plus checker-phase rows, 200 features
  cubeless-money,  trainer.collect_episode: one row per turn, 196 features
  dmp
Over-length episodes (1500 plies) are discarded, as in training.

Targets are not written unless --targets: a bank is labelled later
(tools/distill.py) by whichever teacher is wanted.

npz keys: `enc` (N x features); with --targets `tgt` (N for scalar nets,
N x 5 for prob5); metadata model, model_md5, game_mode, jacoby, oneply,
seed, games, argv, game_offsets, game_ids.

Usage:
  python tools/collect_positions.py --model best_models/cubeful_money_512_512_256_256.pt \\
      --games 40000 --seed 1 --out bank.npz
"""
import argparse
from concurrent.futures import as_completed
import hashlib
import multiprocessing as mp
import os
import random
import sys
import tempfile
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from c_api.puretd_py import BACKENDS as CAPI_BACKENDS, PLAY_BACKEND as DEFAULT_C_COLLECT_BACKEND
from tools.metrics_log import MetricsLogger

GAME_MODES = ("dmp", "cubeless-money", "cubeful-money", "cubeless-prob5")
_C_COLLECT_ENCODERS = ("perspective196", "cubeful_perspective196")


def derive_game_mode(net) -> str:
    """Game mode a net was trained for. An equity net with a plain
    encoder can also play dmp. Pass --game-mode for that."""
    if getattr(net, "output_mode", None) == "prob5":
        return "cubeless-prob5"
    if net.encoder_name.startswith("cubeful_"):
        return "cubeful-money"
    if net.output_mode == "probability":
        return "dmp"
    return "cubeless-money"


def check_game_mode(net, game_mode: str) -> None:
    """Reject net/mode pairs the collectors cannot play."""
    is_p5 = getattr(net, "output_mode", None) == "prob5"
    if is_p5 != (game_mode == "cubeless-prob5"):
        raise SystemExit(f"{game_mode} needs a {'prob5' if not is_p5 else 'scalar'} net")
    cubeful_net = net.encoder_name.startswith("cubeful_")
    if cubeful_net != (game_mode == "cubeful-money"):
        raise SystemExit(f"{game_mode} needs a {'cubeful' if not cubeful_net else 'plain'} encoder")
    if not is_p5:
        from puretd.training.train_cli import build_mode
        try:
            build_mode(game_mode).validate_agent(net)
        except ValueError as e:
            raise SystemExit(str(e))


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _assemble_and_free(chunks: list, tail_shape: tuple[int, ...], dtype):
    """Assemble non-empty chunk arrays into one contiguous array while freeing
    each source chunk immediately after copying to avoid 2x peak RAM."""
    import numpy as np

    non_empty = [c for c in chunks if c is not None and len(c) > 0]
    chunks.clear()
    if not non_empty:
        return np.empty((0, *tail_shape), dtype=dtype)
    if len(non_empty) == 1:
        return np.ascontiguousarray(non_empty.pop(), dtype=dtype)
    total_rows = sum(len(c) for c in non_empty)
    out = np.empty((total_rows, *tail_shape), dtype=dtype)
    pos = 0
    for i in range(len(non_empty)):
        arr = non_empty[i]
        non_empty[i] = None  # release reference immediately after copy
        n = len(arr)
        out[pos:pos + n] = arr
        pos += n
        del arr
    return out


def _plan_python_chunks(total_games: int, workers: int) -> list[int]:
    """Guided decreasing chunk schedule for multi-process Python collection."""
    if total_games <= 0:
        return []
    if workers <= 1 or total_games <= workers:
        return [total_games // workers + (1 if i < total_games % workers else 0)
                for i in range(workers) if total_games // workers + (1 if i < total_games % workers else 0) > 0]
    cap = max(1, min(64, (total_games + 2 * workers - 1) // (2 * workers)))
    denom = max(2 * workers, 2)
    chunks: list[int] = []
    remaining = total_games
    while remaining > 0:
        sz = max(1, min(cap, (remaining + denom - 1) // denom))
        chunks.append(sz)
        remaining -= sz
    return chunks


def _worker(args):
    """Play n_games. Preserve attempted game order, including empty discards."""
    if len(args) == 8:
        (wid, n_games, model_path, game_mode, jacoby, oneply, base_seed, want_targets) = args
    else:
        (wid, n_games, model_path, game_mode, jacoby, oneply, base_seed) = args
        want_targets = True
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    import numpy as np
    import torch
    torch.set_num_threads(1)
    from model import load_model
    rng = random.Random(base_seed * 100_003 + wid)
    net = load_model(model_path)
    net.eval()
    if game_mode == "cubeless-prob5":
        from train_prob5 import NUM_OUTPUTS, _collect_one_episode, _resolve_engine_fns
        encode_fn, gpe_fn = _resolve_engine_fns(net.encoder_name)
        tgt_tail = (NUM_OUTPUTS,)

        def play():
            return _collect_one_episode(net, rng, encode_fn, gpe_fn, oneply=False, device="cpu")
    else:
        from td_agent import TDAgent
        from puretd.training.train_cli import build_mode
        from trainer import collect_episode
        agent = TDAgent(net, oneply=oneply)
        mode = build_mode(game_mode, jacoby=jacoby)
        tgt_tail = ()

        def play():
            return collect_episode(agent, mode, rng, oneply=oneply)

    encs, tgts, n_disc, n_kept = [], [], 0, 0
    lengths = []
    for _ in range(n_games):
        enc, tgt = play()
        lengths.append(len(enc))
        if len(enc):
            encs.append(enc.astype(np.float32, copy=False))
            if want_targets:
                tgts.append(tgt.astype(np.float32, copy=False))
            n_kept += 1
        else:
            n_disc += 1
    enc_out = _assemble_and_free(encs, (net.input_size,), np.float32)
    tgt_out = (
        _assemble_and_free(tgts, tgt_tail, np.float32)
        if want_targets
        else np.empty((0, *tgt_tail), np.float32)
    )
    return enc_out, tgt_out, n_disc, n_kept, lengths


def _worker_indexed(args):
    chunk_idx, worker_args = args
    return chunk_idx, _worker(worker_args)


def _c_collect_reason(net, game_mode: str, oneply: bool) -> str | None:
    """Return None if C/NEON threaded collection supports this config, else a reason."""
    if oneply:
        return "--oneply (1-ply acting has no C collector twin)"
    enc = getattr(net, "encoder_name", "perspective196")
    if enc not in _C_COLLECT_ENCODERS:
        return f"unsupported encoder {enc!r}"
    if game_mode == "dmp" and getattr(net, "output_mode", "probability") != "probability":
        return "dmp with equity-output net"
    return None


def _collect_via_c(
    net,
    game_mode: str,
    games: int,
    workers: int,
    seed: int,
    jacoby: bool,
    backend: str,
    mlog: MetricsLogger,
    t0: float,
    want_targets: bool = True,
    game_lengths=None,
):
    """Collect `games` episodes via in-process ThreadedCollector + C/NEON.

    Indexed collection bounds per-game futures and preserves submission order.
    Aggregate callers can still use a single dynamic round. Both paths assemble
    output progressively to release source chunks as they are copied.
    """
    import numpy as np
    import export_weights
    from puretd.training import threaded_collect
    from c_api.puretd_py import Engine
    from trainer import DEFAULT_MAX_EPISODE_PLIES

    is_p5 = game_mode == "cubeless-prob5"
    tgt_tail = (5,) if is_p5 else ()
    jac = bool(jacoby) if game_mode == "cubeful-money" else False

    enc_chunks: list = []
    tgt_chunks: list = []
    n_disc = 0

    with tempfile.TemporaryDirectory(prefix="bg_posbank_") as td:
        bin_path = os.path.join(td, "model.bin")
        export_weights.export_live(net, bin_path)

        if game_lengths is not None:
            # One task per game retains exact discard boundaries. Compact live
            # rows in bounded rounds so futures cannot pin an entire bank of
            # oversized native output buffers.
            tc = threaded_collect.ThreadedCollector(workers, backend, arena_slots=1)
            rng = random.Random(seed * 100_003)
            limit = max(64, 16 * workers)
            last_progress = t0
            try:
                for start in range(0, games, limit):
                    count = min(limit, games - start)
                    enc, tgt, discarded, sizes = tc.submit_round(
                        bin_path, count, rng, oneply=False, jacoby=jac,
                        max_plies=DEFAULT_MAX_EPISODE_PLIES, use_arena=False, chunk_eps=1,
                    ).get_assembled()
                    if (len(sizes) != count or sizes.count(0) != discarded
                            or sum(sizes) != (0 if enc is None else len(enc))):
                        raise RuntimeError("Inconsistent native game boundaries")
                    game_lengths.extend(sizes)
                    n_disc += discarded
                    if enc is not None:
                        enc_chunks.append(enc if enc.flags.owndata else enc.copy())
                        if want_targets:
                            tgt_chunks.append(tgt if tgt.flags.owndata else tgt.copy())
                    done = start + count
                    now = time.perf_counter()
                    if done == games or now - last_progress >= 2.0:
                        elapsed = now - t0
                        mlog.progress(
                            items=done, total_items=games, discarded_overlong=n_disc,
                            items_per_sec=round(done / max(elapsed, 1e-9), 2),
                            elapsed_s=round(elapsed, 3),
                            eta_s=round(elapsed * (games - done) / done, 2),
                        )
                        last_progress = now
            finally:
                tc.close()
        elif workers <= 1:
            eng = Engine(bin_path, backend)
            try:
                w_enc, w_tgt, w_disc = eng.collect(
                    None, seed * 100_003, games,
                    oneply=False, jacoby=jac, max_plies=DEFAULT_MAX_EPISODE_PLIES,
                )
            finally:
                eng.close()
            if len(w_enc) > 0:
                enc_chunks.append(w_enc)
                if want_targets:
                    tgt_chunks.append(w_tgt)
            del w_tgt
            n_disc += int(w_disc)
            elapsed_s = time.perf_counter() - t0
            mlog.progress(
                items=games,
                total_items=games,
                items_per_sec=round(games / max(elapsed_s, 1e-9), 2),
                elapsed_s=round(elapsed_s, 3),
                eta_s=0.0,
                discarded_overlong=n_disc,
            )
        else:
            tc = threaded_collect.ThreadedCollector(workers, backend, arena_slots=1)
            rng = random.Random(seed * 100_003)
            try:
                handle = tc.submit_round(
                    bin_path,
                    games,
                    rng,
                    oneply=False,
                    jacoby=jac,
                    max_plies=DEFAULT_MAX_EPISODE_PLIES,
                    use_arena=False,
                )
                futs = getattr(handle, "_futures", None)
                if futs:
                    n_futs = len(futs)
                    enc_chunks = [None] * n_futs
                    tgt_chunks = [None] * n_futs if want_targets else []
                    fut_to_idx = {fut: idx for idx, fut in enumerate(futs)}
                    done_futs = 0
                    last_prog = t0
                    try:
                        for fut in as_completed(fut_to_idx):
                            idx = fut_to_idx[fut]
                            w_enc, w_tgt, w_disc = fut.result()
                            if len(w_enc) > 0:
                                enc_chunks[idx] = w_enc
                                if want_targets:
                                    tgt_chunks[idx] = w_tgt
                            del w_tgt
                            n_disc += int(w_disc)
                            done_futs += 1
                            now = time.perf_counter()
                            if done_futs == n_futs or (now - last_prog) >= 2.0:
                                done_est = games if done_futs == n_futs else int(games * done_futs / n_futs)
                                elapsed_s = now - t0
                                eta_s = elapsed_s / max(done_est, 1) * max(games - done_est, 0)
                                mlog.progress(
                                    items=done_est,
                                    total_items=games,
                                    items_per_sec=round(done_est / max(elapsed_s, 1e-9), 2),
                                    elapsed_s=round(elapsed_s, 3),
                                    eta_s=round(eta_s, 2),
                                    discarded_overlong=n_disc,
                                )
                                last_prog = now
                    finally:
                        cleanup = getattr(handle, "_cleanup", None)
                        if callable(cleanup):
                            cleanup()
                else:
                    w_encs, w_tgts, w_disc, _ = handle.get()
                    enc_chunks = list(w_encs)
                    tgt_chunks = list(w_tgts) if want_targets else []
                    del w_encs, w_tgts
                    n_disc += int(w_disc)
                    elapsed_s = time.perf_counter() - t0
                    mlog.progress(
                        items=games,
                        total_items=games,
                        items_per_sec=round(games / max(elapsed_s, 1e-9), 2),
                        elapsed_s=round(elapsed_s, 3),
                        eta_s=0.0,
                        discarded_overlong=n_disc,
                    )
            finally:
                tc.close()

    n_kept = games - n_disc
    enc_out = _assemble_and_free(enc_chunks, (net.input_size,), np.float32)
    tgt_out = (
        _assemble_and_free(tgt_chunks, tgt_tail, np.float32)
        if want_targets
        else np.empty((0, *tgt_tail), np.float32)
    )
    return enc_out, tgt_out, n_disc, n_kept


def main(argv=None):
    ap = argparse.ArgumentParser(description="Self-play position bank (npz) for distillation.")
    ap.add_argument("--model", required=True, help="acting model (.pt)")
    ap.add_argument("--game-mode", choices=GAME_MODES, default=None,
                    help="default: derived from the model")
    ap.add_argument("--games", type=int, required=True)
    ap.add_argument("--workers", type=int, default=None, help="default: physical cores")
    ap.add_argument("--seed", type=int, required=True,
                    help="base seed; use a different one per bank so banks never overlap")
    ap.add_argument("--jacoby", action=argparse.BooleanOptionalAction, default=True,
                    help="cubeful-money only")
    ap.add_argument("--oneply", action="store_true",
                    help="1-ply acting (and 1-ply targets), as train_batch --oneply-acting; "
                         "scalar nets only")
    ap.add_argument("--targets", action="store_true",
                    help="also save the collector's TD targets as `tgt`")
    ap.add_argument("--python-collect", action="store_true",
                    help="force the Python multiprocessing collector instead of C/NEON threaded_collect")
    ap.add_argument("--c-collect", action="store_true",
                    help="require C/NEON threaded_collect (error if unavailable)")
    ap.add_argument("--backend", choices=CAPI_BACKENDS, default=DEFAULT_C_COLLECT_BACKEND,
                    help="libpuretd_<backend>.so for threaded C collection")
    ap.add_argument("--metrics-log", default=None,
                    help="Path to write JSONL telemetry (or set BG_METRICS_LOG)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.games <= 0:
        ap.error("--games must be positive")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    import numpy as np
    from c_api import puretd_py as P
    from puretd.training.gpu_context import physical_cores
    from model import load_model

    if a.python_collect and a.c_collect:
        raise SystemExit("ERROR: --python-collect and --c-collect are mutually exclusive")
    if os.path.exists(a.out):
        raise SystemExit(f"refusing to overwrite {a.out}")
    net = load_model(a.model)
    game_mode = a.game_mode or derive_game_mode(net)
    check_game_mode(net, game_mode)
    if a.oneply and game_mode == "cubeless-prob5":
        raise SystemExit("--oneply: the prob5 collector acts at 0-ply only")
    workers = max(1, min(a.workers or physical_cores(), a.games))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    # Route through threaded_collect + C/NEON by default when supported.
    # Keep single-worker --targets on Python unless --c-collect is explicit so
    # bit-exact float32 parity tests against Python's trainer collector hold.
    use_c = False
    if not a.python_collect:
        reason = _c_collect_reason(net, game_mode, a.oneply)
        if reason is None and not (not a.c_collect and a.workers == 1 and a.targets):
            lib_why = P.ready_lib(a.backend)
            if lib_why is None:
                use_c = True
            elif a.c_collect:
                raise SystemExit(f"ERROR: --c-collect: {lib_why}")
            else:
                print(f"NOTE: C collector ({a.backend}) unavailable ({lib_why}); "
                      f"falling back to Python collector.", flush=True)
        elif a.c_collect and reason is not None:
            raise SystemExit(f"ERROR: --c-collect unsupported: {reason}")

    collector_backend = a.backend if use_c else "python"
    mlog = MetricsLogger(a.metrics_log, tool="collect_positions")
    mlog.run_start(
        game_mode=game_mode,
        output_mode=getattr(net, "output_mode", "unknown"),
        hidden_sizes=list(net.hidden_sizes),
        input_size=net.input_size,
        encoder=net.encoder_name,
        workers=workers,
        oneply=a.oneply,
        total_items=a.games,
        collector_backend=collector_backend,
        base_ckpt=a.model,
        save_path=a.out,
        argv=sys.argv if argv is None else ["tools/collect_positions.py", *argv],
    )

    t0 = time.perf_counter()
    try:
        lengths = []
        if use_c:
            enc, tgt, n_disc, n_games = _collect_via_c(
                net, game_mode, a.games, workers, a.seed, a.jacoby,
                a.backend, mlog, t0, want_targets=a.targets, game_lengths=lengths,
            )
        else:
            tgt_tail = (5,) if game_mode == "cubeless-prob5" else ()
            chunk_sizes = _plan_python_chunks(a.games, workers)
            jobs = [
                (i, n, a.model, game_mode, a.jacoby, a.oneply, a.seed, a.targets)
                for i, n in enumerate(chunk_sizes) if n
            ]
            if len(jobs) == 1:
                enc, tgt, n_disc, n_games, lengths = _worker(jobs[0])
            else:
                ordered_lengths = [None] * len(jobs)
                ordered_enc = [None] * len(jobs)
                ordered_tgt = [None] * len(jobs) if a.targets else []
                n_disc = 0
                n_games = 0
                done_games = 0
                last_prog = t0
                indexed_jobs = list(enumerate(jobs))
                with mp.get_context("spawn").Pool(min(workers, len(jobs))) as pool:
                    for idx, (w_enc, w_tgt, w_disc, w_kept, w_lengths) in pool.imap_unordered(
                        _worker_indexed, indexed_jobs, chunksize=1
                    ):
                        ordered_lengths[idx] = w_lengths
                        ordered_enc[idx] = w_enc
                        if a.targets:
                            ordered_tgt[idx] = w_tgt
                        del w_tgt
                        n_disc += w_disc
                        n_games += w_kept
                        done_games += chunk_sizes[idx]
                        now = time.perf_counter()
                        if done_games == a.games or (now - last_prog) >= 2.0:
                            elapsed_s = now - t0
                            eta_s = elapsed_s / max(done_games, 1) * max(a.games - done_games, 0)
                            mlog.progress(
                                items=done_games,
                                total_items=a.games,
                                items_per_sec=round(done_games / max(elapsed_s, 1e-9), 2),
                                elapsed_s=round(elapsed_s, 3),
                                eta_s=round(eta_s, 2),
                                discarded_overlong=n_disc,
                            )
                            last_prog = now
                lengths = [n for chunk in ordered_lengths for n in chunk]
                enc = _assemble_and_free(ordered_enc, (net.input_size,), np.float32)
                tgt = (
                    _assemble_and_free(ordered_tgt, tgt_tail, np.float32)
                    if a.targets
                    else np.empty((0, *tgt_tail), np.float32)
                )
            if len(jobs) == 1:
                elapsed_s = time.perf_counter() - t0
                mlog.progress(
                    items=a.games,
                    total_items=a.games,
                    items_per_sec=round(a.games / max(elapsed_s, 1e-9), 2),
                    elapsed_s=round(elapsed_s, 3),
                    eta_s=0.0,
                    discarded_overlong=n_disc,
                )
        dt = time.perf_counter() - t0
        from tools.bank_split import game_index
        extra = game_index(enc, lengths, a.games, n_disc)
        if a.targets:
            extra["tgt"] = tgt
        np.savez(a.out, enc=enc, **extra, model=os.path.basename(a.model),
                 model_md5=_md5(a.model), game_mode=game_mode, jacoby=a.jacoby,
                 oneply=a.oneply, seed=a.seed, games=n_games, argv=" ".join(sys.argv))
        print(f"{a.out}: {len(enc)} rows x {enc.shape[1]} ({game_mode}, {collector_backend}) "
              f"from {n_games} games ({n_disc} discarded) in {dt:.1f}s = "
              f"{n_games/max(dt,1e-9):.1f} g/s, {len(enc)/max(n_games,1):.1f} rows/game")
        mlog.run_end(
            status="ok",
            elapsed_s=round(dt, 3),
            items=n_games,
            rows=int(len(enc)),
            items_per_sec=round(n_games / max(dt, 1e-9), 2),
            collector_backend=collector_backend,
            final_checkpoint=a.out,
        )
    except BaseException as e:
        mlog.run_end(status="error", elapsed_s=round(time.perf_counter() - t0, 3), error=str(e))
        raise
    finally:
        mlog.close()


if __name__ == "__main__":
    main()
