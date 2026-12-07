"""Regression & parity tests for C-engine, C-API, cblas/neon backends, ABI v6,
Janowski batching, and macOS bench_forward fixes."""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import os
import platform
import random
import shutil
import struct
import subprocess
import sys
import threading

import numpy as np
import pytest

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (_REPO, os.path.join(_REPO, "c_engine")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import backgammon_engine as py_be
import bg_fast
from c_api import puretd_py as P
from encoding import Perspective196Encoder
from modes import MatchState

PROD_CUBEFUL = os.path.join(_REPO, "best_models", "cubeful_money_512_512_256_256.pt")
PROD_EQUITY = os.path.join(_REPO, "best_models", "cubeless_money_512_512_256_256.pt")
PROD_PROB5 = os.path.join(_REPO, "best_models", "cubeless_prob5_512_512_256_256.pt")

BACKENDS = [b for b in ("ref", "neon", "cblas") if os.path.isfile(P.lib_path(b))]
SHARED_CACHE_BACKENDS = [b for b in ("neon", "cblas") if b in BACKENDS]


def _make_layers(in_dim, hidden, out_dim, seed=0):
    rng = np.random.default_rng(seed)
    layers = []
    prev = in_dim
    for h in list(hidden) + [out_dim]:
        w = (rng.standard_normal((h, prev)) * 0.12).astype(np.float32)
        b = (rng.standard_normal((h,)) * 0.05).astype(np.float32)
        layers.append((np.ascontiguousarray(w), np.ascontiguousarray(b)))
        prev = h
    return layers


def _random_playout_states(n=40, seed=123):
    rng = random.Random(seed)
    states = []
    while len(states) < n:
        s, dice = py_be.opening_roll(rng)
        for _ in range(12):
            states.append(s.copy())
            if len(states) >= n:
                break
            plays = py_be.get_legal_plays(s, dice)
            if not plays:
                s = py_be.switch_turn(s)
            else:
                s = rng.choice(plays)[1]
            if s.is_game_over():
                break
            dice = (rng.randint(1, 6), rng.randint(1, 6))
    return states


# ── P4: build script sanity ──────────────────────────────────────────────────


def test_build_scripts_flags_and_no_fast_math():
    scripts = [
        os.path.join(_REPO, "c_api", "build.sh"),
        os.path.join(_REPO, "c_api", "backend_neon.build.sh"),
        os.path.join(_REPO, "c_engine", "build_unix.sh"),
        os.path.join(_REPO, "c_engine", "build_nply.sh"),
        os.path.join(_REPO, "c_engine", "bg_fast.py"),
    ]
    for path in scripts:
        txt = open(path, "r", encoding="utf-8").read()
        for line in txt.splitlines():
            s = line.strip()
            if s.startswith("#"):
                continue
            assert "-ffast-math" not in s, f"-ffast-math found in {path}: {line}"
        assert "PORTABLE" in txt, f"PORTABLE guard missing in {path}"
    assert "-mcpu=native" in open(os.path.join(_REPO, "c_api", "build.sh")).read()
    assert "-mcpu=native" in open(os.path.join(_REPO, "c_engine", "build_unix.sh")).read()
    assert "-mcpu=native" in open(os.path.join(_REPO, "c_engine", "build_nply.sh")).read()
    assert "target-cpu=native" in open(os.path.join(_REPO, "c_api", "backend_neon.build.sh")).read()


def test_neon_build_links_with_space_in_cargo_target_dir(tmp_path):
    """The NEON archive lives under CARGO_TARGET_DIR. A target directory with
    a space in its path must reach the linker as one argument for both shared
    libraries (libbgt_neon.so and libpuretd_neon.so)."""
    if platform.machine() not in ("arm64", "aarch64"):
        pytest.skip("neon backend needs arm64")
    if shutil.which("gcc") is None or shutil.which("cargo") is None:
        pytest.skip("gcc or cargo not found")
    target = tmp_path / "cargo target"
    out = tmp_path / "out dir"
    r = subprocess.run(
        ["bash", os.path.join(_REPO, "c_api", "build.sh"), "neon"],
        capture_output=True, text=True,
        env=dict(os.environ, CARGO_TARGET_DIR=str(target), OUT=str(out)))
    log = r.stdout + r.stderr
    assert r.returncode == 0 and "built: neon" in log, log
    assert (target / "release" / "libpuretd_capi_neon.a").is_file(), log
    assert (out / "libbgt_neon.so").is_file(), log
    lib = ctypes.CDLL(str(out / "libpuretd_neon.so"))
    assert hasattr(lib, "bgc_open_ex")


# ── P5: LUT+NEON encode_state & CompactBoard bitmask movegen ─────────────────


def test_encode_state_lut_zero_ulp_vs_python():
    enc = Perspective196Encoder()
    states = _random_playout_states(60, seed=7)
    # Add edge boards covering counts 0..15, bar 0..15, off 0..15, both turns.
    for turn in (0, 1):
        for k in range(16):
            pts = [0] * 24
            if k > 0:
                pts[0] = k
                pts[23] = -k
            s = py_be.BoardState(pts, [15 - k, k // 2], [k, 15 - k], turn)
            states.append(s)
    for s in states:
        got = bg_fast.encode_state(s)
        ref = enc.encode(s)
        assert got.shape == ref.shape == (196,)
        assert np.array_equal(got.view(np.uint32), ref.view(np.uint32))


def test_movegen_compact_board_exact_order_and_states():
    states = _random_playout_states(25, seed=99)
    # Add bear-off & bar-entry edge states.
    bo_white = py_be.BoardState(
        [3, 3, 2, 2, 3, 2] + [0] * 12 + [-3, -3, -2, -2, -3, -2],
        [0, 0], [0, 0], 0,
    )
    bo_black = py_be.BoardState(
        [2, 2, 0, 0, 0, 0] + [0] * 12 + [0, 0, -2, -3, -1, 0],
        [0, 0], [11, 9], 1,
    )
    bar_state = py_be.BoardState(
        [-2, -2, -1, 0, 0, 0] + [0] * 12 + [2, 2, 1, 2, 2, 2],
        [2, 1], [0, 0], 0,
    )
    states.extend([bo_white, bo_black, bar_state])

    dice_list = [(1, 2), (6, 1), (3, 5), (4, 4), (6, 6), (1, 1), (2, 5)]
    for s in states:
        for d in dice_list:
            py_plays = py_be.get_legal_plays(s, d)
            feats, c_states = bg_fast.get_legal_plays_encoded(s, d)
            assert len(c_states) == len(py_plays)
            assert feats.shape == (len(py_plays), 196)
            for i, (_mv, ps) in enumerate(py_plays):
                cs = c_states[i]
                assert cs == ps, f"Mismatch at dice={d} idx={i}: {cs} != {ps}"


# ── P2: cblas adaptive chunking (wide 1024) + NEON epilogue + nonexact reuse ─


@pytest.mark.skipif("cblas" not in BACKENDS or "ref" not in BACKENDS, reason="need cblas and ref")
@pytest.mark.parametrize("hidden", [[256, 128], [768, 512], [1024, 512]])
@pytest.mark.parametrize("activation", ["relu", "leaky_relu", "hardsigmoid", "sigmoid", "tanh"])
def test_cblas_adaptive_chunk_and_neon_epilogue_parity(hidden, activation):
    layers = _make_layers(200, hidden, 1, seed=42 + hidden[0])
    e_ref = P.Engine.from_weights(layers, "cubeful_perspective196", "equity",
                                  activation=activation, version=101, backend="ref")
    e_cb = P.Engine.from_weights(layers, "cubeful_perspective196", "equity",
                                 activation=activation, version=101, backend="cblas")
    try:
        ms = MatchState(cube_owner=0, cube_value=1, jacoby=True)
        for s in _random_playout_states(6, seed=11):
            vr = e_ref.value(s, ms, False)
            vc = e_cb.value(s, ms, False)
            assert abs(vr - vc) < 1e-4
            # Also exercise larger batch via 1-ply value (hits adaptive chunking)
            v1r = e_ref.value_1ply(s, ms)
            v1c = e_cb.value_1ply(s, ms)
            assert abs(v1r - v1c) < 1e-4
    finally:
        e_ref.close()
        e_cb.close()


@pytest.mark.skipif("cblas" not in BACKENDS, reason="need cblas")
def test_cblas_collect_nonexact_reuse_flag_and_strict_standalone():
    layers = _make_layers(200, [128, 64], 1, seed=55)
    eng = P.Engine.from_weights(layers, "cubeful_perspective196", "equity",
                                activation="relu", version=201, backend="cblas")
    try:
        # Standalone value_1ply_play must remain strict (identical to separate calls).
        ms = MatchState(cube_owner=0, cube_value=1, jacoby=True)
        s = py_be.BoardState.initial()
        idx_c, ns_c, sc_c, v1_c = eng.value_1ply_play(s, (3, 1), ms)
        idx_s, ns_s, sc_s = eng.best_move(s, (3, 1), ms, plies=0)
        v1_s = eng.value_1ply(s, ms)
        assert idx_c == idx_s and ns_c == ns_s
        assert sc_c == sc_s and v1_c == v1_s

        # Collection with default nonexact_reuse=None (ON) vs explicit False (strict)
        enc_on, tgt_on, nd_on = eng.collect(seed=77, n_episodes=2, oneply=True)
        enc_off, tgt_off, nd_off = eng.collect(
            seed=77, n_episodes=2, oneply=True, nonexact_reuse=False,
        )
        assert len(enc_on) > 0 and len(enc_off) > 0
        assert np.all(np.isfinite(tgt_on)) and np.all(np.isfinite(tgt_off))
        assert nd_on == nd_off
    finally:
        eng.close()


# ── P6: prewarm_weights + reload_version + collect_shared_counter ────────────


@pytest.mark.parametrize("backend", SHARED_CACHE_BACKENDS)
def test_prewarm_and_reload_version_multithreaded(backend):
    layers_v1 = _make_layers(200, [64, 32], 1, seed=1)
    layers_v2 = _make_layers(200, [64, 32], 1, seed=2)
    ver1, ver2 = 90001, 90002

    assert P.prewarm_weights(layers_v1, "cubeful_perspective196", "equity",
                             activation="relu", version=ver1, backend=backend) is True
    engines = [
        P.Engine.from_weights(layers_v1, "cubeful_perspective196", "equity",
                              activation="relu", version=ver1, backend=backend)
        for _ in range(8)
    ]
    try:
        ms = MatchState(cube_owner=0, cube_value=1, jacoby=True)
        s = py_be.BoardState.initial()
        v1_vals = [e.value(s, ms, False) for e in engines]
        assert all(v == v1_vals[0] for v in v1_vals)

        # Uncached version returns False and leaves weights intact.
        assert engines[0].reload_version(9999999) is False
        assert engines[0].value(s, ms, False) == v1_vals[0]

        # Prewarm v2 once on main thread, then O(1) swap across 8 worker threads.
        assert P.prewarm_weights(layers_v2, "cubeful_perspective196", "equity",
                                 activation="relu", version=ver2, backend=backend) is True
        with ThreadPoolExecutor(max_workers=8) as pool:
            ok = list(pool.map(lambda e: e.reload_version(ver2), engines))
        assert all(ok)
        v2_vals = [e.value(s, ms, False) for e in engines]
        assert all(v == v2_vals[0] for v in v2_vals)
        assert v2_vals[0] != v1_vals[0]
    finally:
        for e in engines:
            e.close()


@pytest.mark.skipif("ref" not in BACKENDS, reason="need ref")
def test_prewarm_and_reload_version_unsupported_on_ref():
    layers = _make_layers(196, [32], 1, seed=3)
    assert P.prewarm_weights(layers, "perspective196", "equity",
                             activation="relu", version=8888, backend="ref") is False
    eng = P.Engine.from_weights(layers, "perspective196", "equity",
                                activation="relu", version=8888, backend="ref")
    try:
        assert eng.reload_version(8888) is False
    finally:
        eng.close()


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("shared_arena", [False, True])
def test_collect_shared_counter_multithreaded_0ply_and_1ply(backend, shared_arena):
    layers = _make_layers(200, [64, 32], 1, seed=17)
    n_workers = 4
    total_eps = 16
    seed = 5050
    ver = 70001 if backend != "ref" else 0
    engines = [
        P.Engine.from_weights(layers, "cubeful_perspective196", "equity",
                              activation="relu", version=ver, backend=backend)
        for _ in range(n_workers)
    ]
    try:
        # 0-ply batched work-stealing across 4 threads.
        shared_ep = ctypes.c_int(0)
        if shared_arena:
            arena_cap = 20000
            enc_arena = np.empty((arena_cap, 200), dtype=np.float32)
            tgt_arena = np.empty((arena_cap,), dtype=np.float32)
            shared_out_n = ctypes.c_long(0)

            def _run(e):
                return e.collect_shared_counter(
                    seed=seed, total_episodes=total_eps, batch_games=4,
                    shared_next_ep=shared_ep, out=(enc_arena, tgt_arena),
                    shared_out_n=shared_out_n,
                )

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                res = list(pool.map(_run, engines))
            tot_rows = sum(r[0] for r in res)
            tot_eps = sum(r[1] for r in res)
            tot_disc = sum(r[2] for r in res)
            assert tot_eps == total_eps
            assert tot_rows == shared_out_n.value
            enc_all = enc_arena[:tot_rows]
            tgt_all = tgt_arena[:tot_rows]
        else:
            def _run(e):
                return e.collect_shared_counter(
                    seed=seed, total_episodes=total_eps, batch_games=4,
                    shared_next_ep=shared_ep, max_rows=8000,
                )

            with ThreadPoolExecutor(max_workers=n_workers) as pool:
                res = list(pool.map(_run, engines))
            tot_eps = sum(r[2] for r in res)
            tot_disc = sum(r[3] for r in res)
            assert tot_eps == total_eps
            enc_all = np.concatenate([r[0] for r in res if len(r[0]) > 0], axis=0)
            tgt_all = np.concatenate([r[1] for r in res if len(r[1]) > 0], axis=0)

        assert len(enc_all) > 0
        assert np.all(np.isfinite(tgt_all))

        # On row-exact backends, total rows + sum of targets match collect_batched exactly!
        if backend in ("ref", "neon"):
            ref_enc, ref_tgt, ref_disc = engines[0].collect_batched(
                seed=seed, n_episodes=total_eps, batch_games=4,
            )
            assert tot_disc == ref_disc
            assert len(enc_all) == len(ref_enc)
            # Every row multiset matches (sort by target + first 4 features).
            assert np.allclose(np.sort(tgt_all), np.sort(ref_tgt), atol=0.0, rtol=0.0)

        # 1-ply single-episode work-stealing across 2 threads (small total_eps=4).
        shared_ep1 = ctypes.c_int(0)
        if shared_arena:
            shared_out1 = ctypes.c_long(0)
            with ThreadPoolExecutor(max_workers=2) as pool:
                res1 = list(pool.map(
                    lambda e: e.collect_shared_counter(
                        seed=seed + 100, total_episodes=4, batch_games=1,
                        shared_next_ep=shared_ep1, out=(enc_arena, tgt_arena),
                        shared_out_n=shared_out1, oneply=True,
                    ),
                    engines[:2],
                ))
            assert sum(r[1] for r in res1) == 4
            assert sum(r[0] for r in res1) == shared_out1.value > 0
        else:
            with ThreadPoolExecutor(max_workers=2) as pool:
                res1 = list(pool.map(
                    lambda e: e.collect_shared_counter(
                        seed=seed + 100, total_episodes=4, batch_games=1,
                        shared_next_ep=shared_ep1, max_rows=4000, oneply=True,
                    ),
                    engines[:2],
                ))
            assert sum(r[2] for r in res1) == 4
            assert sum(len(r[0]) for r in res1) > 0

        # Capacity overflow raises BufferError.
        tiny_enc = np.empty((2, 200), dtype=np.float32)
        tiny_tgt = np.empty((2,), dtype=np.float32)
        with pytest.raises(BufferError):
            engines[0].collect_shared_counter(
                seed=seed, total_episodes=4, batch_games=2,
                shared_next_ep=ctypes.c_int(0), out=(tiny_enc, tiny_tgt),
            )
    finally:
        for e in engines:
            e.close()


# ── P7: bgc_backend_forward_cubeful2 parity across all call sites ────────────


@pytest.mark.skipif("ref" not in BACKENDS, reason="need ref")
@pytest.mark.parametrize("backend", SHARED_CACHE_BACKENDS)
def test_forward_cubeful2_parity_offer_1ply_and_batched_collect(backend):
    layers = _make_layers(200, [128, 64], 1, seed=33)
    e_ref = P.Engine.from_weights(layers, "cubeful_perspective196", "equity",
                                  activation="relu", version=301, backend="ref")
    e_be = P.Engine.from_weights(layers, "cubeful_perspective196", "equity",
                                 activation="relu", version=301, backend=backend)
    try:
        tol = 0.0 if backend == "neon" else 1e-4
        states = _random_playout_states(8, seed=21)
        for s in states:
            for owner in (0, 1, 2):
                ms = MatchState(cube_owner=owner, cube_value=2 if owner else 1, jacoby=True)
                # 0-ply offer_double (hits forward_cubeful2 n=1)
                d_r, ce_r = e_ref.offer_double(s, ms, plies=0)
                d_b, ce_b = e_be.offer_double(s, ms, plies=0)
                if not np.isnan(ce_r.v_no_double):
                    if tol == 0.0:
                        assert abs(ce_r.v_no_double - ce_b.v_no_double) < 1e-5
                        assert abs(ce_r.v_double_take - ce_b.v_double_take) < 1e-5
                    else:
                        assert abs(ce_r.v_no_double - ce_b.v_no_double) < tol
                        assert abs(ce_r.v_double_take - ce_b.v_double_take) < tol
        # 1-ply offer_double (value1_pair) + 1-ply checker (flush1)
        s0 = states[2]
        ms0 = MatchState(cube_owner=0, cube_value=1, jacoby=True)
        _, ce1_r = e_ref.offer_double(s0, ms0, plies=1)
        _, ce1_b = e_be.offer_double(s0, ms0, plies=1)
        assert abs(ce1_r.v_no_double - ce1_b.v_no_double) < 1e-4
        assert abs(ce1_r.v_double_take - ce1_b.v_double_take) < 1e-4

        sc_r, _ = e_ref.score_moves(s0, (4, 2), ms0, plies=1)
        sc_b, _ = e_be.score_moves(s0, (4, 2), ms0, plies=1)
        assert np.max(np.abs(sc_r - sc_b)) < 1e-4

        # Batched collect Phase A (mixed CENTERED and MINE perspectives)
        if backend == "neon":
            enc_1, tgt_1, nd_1 = e_be.collect(seed=777, n_episodes=1, batch_games=0)
            enc_b, tgt_b, nd_b = e_be.collect_batched(seed=777, n_episodes=1, batch_games=8)
            assert nd_1 == nd_b
            assert np.array_equal(enc_1, enc_b)
            assert np.array_equal(tgt_1.view(np.uint32), tgt_b.view(np.uint32))
    finally:
        e_ref.close()
        e_be.close()


# ── P8: Janowski fused equity_folded + bearoff skip + batched 1-ply ──────────


@pytest.mark.parametrize("backend", BACKENDS)
def test_janowski_folded_bitwise_and_batched_choose(backend):
    import janowski as py_jan
    jc = P.JanowskiC(backend=backend, bearoff=False)
    rng = np.random.default_rng(1234)
    for _ in range(100):
        raw = rng.random(5)
        p0 = float(raw[0])
        p1 = float(raw[1] * p0)
        p2 = float(raw[2] * p1)
        p3 = float(raw[3] * (1.0 - p0))
        p4 = float(raw[4] * p3)
        p = [p0, p1, p2, p3, p4]
        for persp in (0, 1, 2):
            for jacoby in (False, True):
                c_val = jc.janowski_equity_folded(p, persp, 0.76, jacoby)
                py_val = py_jan.janowski_equity_folded(p, persp, 0.76, jacoby)
                assert struct.pack("<d", c_val) == struct.pack("<d", py_val)

    # Batched 1-ply bgc_i_jan_choose + integer prob5_impossible_state parity vs ref
    if "ref" in BACKENDS:
        layers = _make_layers(196, [64, 32], 5, seed=77)
        e_ref = P.Engine.from_weights(layers, "perspective196", "prob5",
                                      activation="relu", backend="ref",
                                      janowski=True, bearoff=False)
        e_be = P.Engine.from_weights(layers, "perspective196", "prob5",
                                     activation="relu", backend=backend,
                                     janowski=True, bearoff=False)
        try:
            ms = MatchState(cube_owner=0, cube_value=1, jacoby=True)
            for s in _random_playout_states(4, seed=44):
                sc_r, _ = e_ref.score_moves(s, (3, 1), ms, plies=1)
                sc_b, _ = e_be.score_moves(s, (3, 1), ms, plies=1)
                assert np.max(np.abs(sc_r - sc_b)) < 1e-4
                p_r, eq_r = e_ref.value_prob5(s)
                p_b, eq_b = e_be.value_prob5(s)
                assert np.max(np.abs(p_r - p_b)) < 1e-5
                assert abs(eq_r - eq_b) < 1e-5
        finally:
            e_ref.close()
            e_be.close()


# ── P9: bench_forward.thread_count() on macOS ────────────────────────────────


@pytest.mark.skipif(sys.platform != "darwin", reason="macOS proc_pidinfo check")
def test_bench_forward_macos_thread_count():
    import torch
    grad = torch.is_grad_enabled()
    try:
        from c_api import bench_forward
        t0 = bench_forward.thread_count()
        assert t0 >= 1
        ev_ready = threading.Event()
        ev_stop = threading.Event()

        def _worker():
            ev_ready.set()
            ev_stop.wait(timeout=5.0)

        th = threading.Thread(target=_worker, daemon=True)
        th.start()
        ev_ready.wait(timeout=5.0)
        try:
            t1 = bench_forward.thread_count()
            assert t1 >= t0 + 1
        finally:
            ev_stop.set()
            th.join(timeout=5.0)
    finally:
        torch.set_grad_enabled(grad)
