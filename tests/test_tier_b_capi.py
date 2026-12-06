"""Tier B C-API tests:
1. In-memory zero-disk weight loading & reload (`Engine.from_weights`, `Engine.reload_weights`,
   `version_id` monotonic cache key, 14-thread single-flight sharing on `neon` and `cblas`).
2. Apple Accelerate AMX `cblas` backend (`libpuretd_cblas.so`, `row_exact == 0`,
   forward parity <= 1e-5 vs `ref` across batch sizes, modes, and activations).
3. Cross-game lockstep batched 0-ply collector (`bgc_collect_batched` / `Engine.collect_batched`,
   bit-exact parity vs `bgc_collect` on row-exact backends `ref` and `neon`, `max_plies`,
   `out=` direct-write + `-2` replay fallback, `oneply` fallback, and `cblas` parity).
"""

import ctypes
import os
import platform
import sys
import threading

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from c_api import puretd_py as P  # noqa: E402
from backgammon_engine import BoardState, opening_roll  # noqa: E402
from export_weights import _layers as _export_layers, ACTIVATION_MAP  # noqa: E402
from model import load_model  # noqa: E402
from modes import MatchState  # noqa: E402

PROD_CUBEFUL = os.path.join(REPO, "best_models", "cubeful_money_512_512_256_256.pt")
PROD_PROB5 = os.path.join(REPO, "best_models", "cubeless_prob5_512_512_256_256.pt")
PROD_EQUITY = os.path.join(REPO, "best_models", "cubeless_money_512_512_256_256.pt")
PROD_DMP = os.path.join(REPO, "best_models", "dmp_512_512_256_256.pt")

BACKENDS = [
    b for b in ("ref", "neon", "cblas")
    if os.path.isfile(P.lib_path(b))
]


def _extract_layers(net, with_act=True):
    hidden_layers, output_layer, om_id, _, _ = _export_layers(net)
    act_id = ACTIVATION_MAP[net.activation]
    layers = []
    for layer in hidden_layers:
        w = np.ascontiguousarray(layer.weight.detach().cpu().numpy(), dtype=np.float32)
        b = np.ascontiguousarray(layer.bias.detach().cpu().numpy(), dtype=np.float32)
        layers.append((w, b, act_id) if with_act else (w, b))
    w_out = np.ascontiguousarray(output_layer.weight.detach().cpu().numpy(), dtype=np.float32)
    b_out = np.ascontiguousarray(output_layer.bias.detach().cpu().numpy(), dtype=np.float32)
    layers.append((w_out, b_out, None) if with_act else (w_out, b_out))
    return layers, net.encoder_name, om_id, act_id


def _make_synthetic_layers(in_dim, hidden, out_dim, act_code=0, seed=1234):
    rng = np.random.default_rng(seed)
    layers = []
    prev = in_dim
    for h in hidden:
        w = np.ascontiguousarray(rng.uniform(-0.2, 0.2, size=(h, prev)).astype(np.float32))
        b = np.ascontiguousarray(rng.uniform(-0.1, 0.1, size=(h,)).astype(np.float32))
        layers.append((w, b, act_code))
        prev = h
    w_out = np.ascontiguousarray(rng.uniform(-0.2, 0.2, size=(out_dim, prev)).astype(np.float32))
    b_out = np.ascontiguousarray(rng.uniform(-0.1, 0.1, size=(out_dim,)).astype(np.float32))
    layers.append((w_out, b_out, None))
    return layers


def _sample_positions():
    s0 = BoardState.initial()
    s1 = s0.copy()
    s1.points[23] -= 2
    s1.points[19] += 2
    s1.turn = 1
    s2 = s0.copy()
    s2.bar[0] = 1
    s2.points[23] -= 1
    return [s0, s1, s2]


# ── 1. ABI & backend contract ────────────────────────────────────────


@pytest.mark.parametrize("backend", BACKENDS)
def test_abi_version_and_row_exact(backend):
    lib = P.load_lib(backend)
    assert P.ABI_VERSION == 6
    assert lib.bgc_abi_version() == 6

    # Check bgc_backend_row_exact via the libbgt_<backend>.so test shim / symbol.
    bgt_path = os.path.join(P.lib_dir(), f"libbgt_{backend}.so")
    bgt = ctypes.CDLL(bgt_path)
    bgt.bgc_backend_row_exact.restype = ctypes.c_int
    row_exact = bgt.bgc_backend_row_exact()
    if backend in ("ref", "neon"):
        assert row_exact == 1
    elif backend == "cblas":
        assert row_exact == 0
        if platform.system() == "Darwin":
            layers = _make_synthetic_layers(196, [32], 1, seed=7)
            eng = P.Engine.from_weights(layers, "perspective196", "equity", backend="cblas")
            try:
                assert "Apple Accelerate" in eng.describe
            finally:
                eng.close()


# ── 2. In-memory open & reload parity vs .bin ────────────────────────


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize(
    "pt_path,janowski",
    [
        (PROD_DMP, False),
        (PROD_EQUITY, False),
        (PROD_CUBEFUL, False),
        (PROD_PROB5, False),
        (PROD_PROB5, True),
    ],
)
def test_from_weights_matches_file_open_bitwise(backend, pt_path, janowski):
    if not os.path.isfile(pt_path):
        pytest.skip(f"missing {pt_path}")
    net = load_model(pt_path)
    layers, enc_name, om_id, act_id = _extract_layers(net, with_act=True)

    e_file = P.Engine(pt_path, backend=backend, janowski=janowski, bearoff=False)
    e_mem = P.Engine.from_weights(
        layers,
        enc_name,
        om_id,
        activation=act_id,
        version=1000 + om_id * 10 + (1 if janowski else 0),
        backend=backend,
        janowski=janowski,
        bearoff=False,
    )
    try:
        assert e_mem.kind == e_file.kind
        assert e_mem.input_size == e_file.input_size
        assert e_mem.encoder == e_file.encoder
        ms = MatchState() if e_file.kind in (P.KIND_CUBEFUL, P.KIND_PROB5JAN) else None
        for st in _sample_positions():
            v_file = e_file.value(st, ms)
            v_mem = e_mem.value(st, ms)
            assert np.float32(v_mem).tobytes() == np.float32(v_file).tobytes()
            idx_f, _, val_f = e_file.best_move(st, (3, 1), ms, plies=0)
            idx_m, _, val_m = e_mem.best_move(st, (3, 1), ms, plies=0)
            assert idx_m == idx_f
            if idx_f >= 0:
                assert np.float32(val_m).tobytes() == np.float32(val_f).tobytes()
        if e_file.kind != P.KIND_PROB5JAN:
            enc_f, tgt_f, nd_f = e_file.collect(seed=42, n_episodes=2)
            enc_m, tgt_m, nd_m = e_mem.collect(seed=42, n_episodes=2)
            assert nd_m == nd_f
            assert np.array_equal(enc_m, enc_f)
            assert np.array_equal(tgt_m, tgt_f)
    finally:
        e_file.close()
        e_mem.close()


@pytest.mark.parametrize("backend", BACKENDS)
def test_reload_weights_in_place_and_error_safety(backend):
    layers_a = _make_synthetic_layers(200, [64, 32], 1, act_code=0, seed=101)
    layers_b = _make_synthetic_layers(200, [64, 32], 1, act_code=0, seed=202)
    layers_c = _make_synthetic_layers(200, [96, 48], 1, act_code=3, seed=303)

    eng = P.Engine.from_weights(
        layers_a, "cubeful_perspective196", "equity", version=2001, backend=backend
    )
    eng_b_ref = P.Engine.from_weights(
        layers_b, "cubeful_perspective196", "equity", version=2002, backend=backend
    )
    eng_c_ref = P.Engine.from_weights(
        layers_c, "cubeful_perspective196", "equity", version=0, backend=backend
    )
    try:
        orig_handle = eng.h
        ms = MatchState()
        st = BoardState.initial()

        va = eng.value(st, ms)
        vb_ref = eng_b_ref.value(st, ms)
        assert va != vb_ref

        # Reload to B in-place: handle stays identical, values match B bitwise.
        eng.reload_weights(layers_b, version=2002)
        assert eng.h == orig_handle
        assert np.float32(eng.value(st, ms)).tobytes() == np.float32(vb_ref).tobytes()

        # Reload with different hidden layer widths & activation (leaky_relu) and version=0.
        layers_c_2tup = [(w, b) for w, b, _ in layers_c]
        eng.reload_weights(layers_c_2tup, version=0, activation="leaky_relu")
        assert eng.h == orig_handle
        vc_ref = eng_c_ref.value(st, ms)
        assert np.float32(eng.value(st, ms)).tobytes() == np.float32(vc_ref).tobytes()

        # Mismatched encoder/input_size must fail and leave engine intact at C!
        bad_layers = _make_synthetic_layers(196, [32], 1, act_code=0, seed=404)
        with pytest.raises(RuntimeError):
            eng.reload_weights(bad_layers, encoder="perspective196", version=2004)
        assert eng.h == orig_handle
        assert np.float32(eng.value(st, ms)).tobytes() == np.float32(vc_ref).tobytes()
    finally:
        eng.close()
        eng_b_ref.close()
        eng_c_ref.close()


# ── 3. 14-thread single-flight version_id sharing ────────────────────


@pytest.mark.parametrize("backend", [b for b in ("neon", "cblas") if b in BACKENDS])
def test_14_thread_concurrent_versioned_open_and_reload(backend):
    n_threads = 14
    layers_v1 = _make_synthetic_layers(200, [128, 64], 1, act_code=0, seed=555)
    layers_v2 = _make_synthetic_layers(200, [128, 64], 1, act_code=0, seed=666)
    barrier = threading.Barrier(n_threads)
    results_v1 = [None] * n_threads
    results_v2 = [None] * n_threads
    errors = []

    st = BoardState.initial()
    ms = MatchState()
    ver_base = 80000 if backend == "neon" else 90000

    def worker(tid):
        try:
            barrier.wait()
            eng = P.Engine.from_weights(
                layers_v1, "cubeful_perspective196", "equity",
                version=ver_base + 1, backend=backend,
            )
            try:
                v1 = eng.value(st, ms)
                enc1, tgt1, _ = eng.collect(seed=700 + tid, n_episodes=1, batch_games=1)
                results_v1[tid] = (v1, len(enc1), float(tgt1[0]))

                barrier.wait()
                eng.reload_weights(layers_v2, version=ver_base + 2)
                v2 = eng.value(st, ms)
                enc2, tgt2, _ = eng.collect(seed=700 + tid, n_episodes=1, batch_games=1)
                results_v2[tid] = (v2, len(enc2), float(tgt2[0]))
            finally:
                eng.close()
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors, f"worker errors: {errors}"
    v1_vals = [r[0] for r in results_v1]
    v2_vals = [r[0] for r in results_v2]
    assert all(np.float32(v).tobytes() == np.float32(v1_vals[0]).tobytes() for v in v1_vals)
    assert all(np.float32(v).tobytes() == np.float32(v2_vals[0]).tobytes() for v in v2_vals)
    assert v1_vals[0] != v2_vals[0]


# ── 4. Apple Accelerate AMX cblas forward parity <= 1e-5 vs ref ──────


@pytest.mark.skipif("cblas" not in BACKENDS or "ref" not in BACKENDS, reason="need cblas and ref")
@pytest.mark.parametrize("act_name", list(P.ACTIVATION_CODES.keys()))
@pytest.mark.parametrize("om_name,out_dim", [("probability", 1), ("equity", 1), ("prob5", 5)])
def test_cblas_forward_parity_vs_ref(act_name, om_name, out_dim):
    import struct
    import tempfile

    in_dim = 196
    hidden_sizes = [128, 64]
    act_code = P.ACTIVATION_CODES[act_name]
    om_code = P.OUTPUT_MODE_CODES[om_name]
    layers = _make_synthetic_layers(
        in_dim, hidden_sizes, out_dim, act_code=act_code,
        seed=3141 + act_code * 10 + out_dim,
    )

    with tempfile.NamedTemporaryFile(suffix=".bin", delete=False) as tf:
        bin_path = tf.name
        tf.write(b"BGNV")
        tf.write(struct.pack("<i", 2))
        tf.write(b"perspective196".ljust(64, b"\0"))
        tf.write(struct.pack("<iiii", len(hidden_sizes), in_dim, act_code, om_code))
        for hs in hidden_sizes:
            tf.write(struct.pack("<i", hs))
        for w, b, _ in layers:
            tf.write(w.tobytes())
            tf.write(b.tobytes())
    try:
        bgt_ref = ctypes.CDLL(os.path.join(P.lib_dir(), "libbgt_ref.so"))
        bgt_cblas = ctypes.CDLL(os.path.join(P.lib_dir(), "libbgt_cblas.so"))
        for lib in (bgt_ref, bgt_cblas):
            lib.bgt_load.argtypes = [ctypes.c_char_p]
            lib.bgt_load.restype = ctypes.c_void_p
            lib.bgt_free.argtypes = [ctypes.c_void_p]
            lib.bgt_forward.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_float),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_float),
            ]
        hr = bgt_ref.bgt_load(bin_path.encode())
        hc = bgt_cblas.bgt_load(bin_path.encode())
        assert hr and hc
        try:
            rng = np.random.default_rng(2026)
            FP = ctypes.POINTER(ctypes.c_float)
            # Covers sgemv (1..4), small sgemm (5, 7, 17), medium (128), multi-chunk (>2048).
            for n in (1, 4, 5, 17, 128, 2100):
                for pad in (0, 12):
                    ldx = in_dim + pad
                    x = np.zeros((n, ldx), dtype=np.float32)
                    x[:, :in_dim] = rng.uniform(0.0, 1.0, size=(n, in_dim)).astype(np.float32)
                    # Mask ~80% zeros to match realistic sparse backgammon inputs
                    x[:, :in_dim] *= (rng.random((n, in_dim)) < 0.2).astype(np.float32)
                    yr = np.empty((n, out_dim), dtype=np.float32)
                    yc = np.empty((n, out_dim), dtype=np.float32)
                    bgt_ref.bgt_forward(hr, x.ctypes.data_as(FP), ldx, n, yr.ctypes.data_as(FP))
                    bgt_cblas.bgt_forward(hc, x.ctypes.data_as(FP), ldx, n, yc.ctypes.data_as(FP))
                    max_err = float(np.max(np.abs(yr - yc)))
                    assert max_err <= 1e-5, (
                        f"cblas vs ref drift {max_err:.3e} > 1e-5 for act={act_name}, "
                        f"om={om_name}, n={n}, pad={pad}"
                    )
        finally:
            bgt_ref.bgt_free(hr)
            bgt_cblas.bgt_free(hc)
    finally:
        if os.path.exists(bin_path):
            os.remove(bin_path)


# ── 5. Batched 0-ply collector exact parity ──────────────────────────


@pytest.mark.parametrize("backend", [b for b in ("ref", "neon") if b in BACKENDS])
@pytest.mark.parametrize(
    "pt_path,jacoby",
    [
        (PROD_DMP, True),
        (PROD_EQUITY, True),
        (PROD_CUBEFUL, True),
        (PROD_CUBEFUL, False),
        (PROD_PROB5, True),
    ],
)
def test_collect_batched_exact_bitwise_parity_vs_bgc_collect(backend, pt_path, jacoby):
    if not os.path.isfile(pt_path):
        pytest.skip(f"missing {pt_path}")
    eng = P.Engine(pt_path, backend=backend)
    try:
        seed = 123456
        n_eps = 12 if backend == "neon" else 6

        # Reference: concatenating bgc_collect(seed + ep, n_episodes=1) for ep in 0..n_eps-1.
        ref_encs, ref_tgts, ref_disc = [], [], 0
        for ep in range(n_eps):
            e_ep, t_ep, d_ep = eng.collect(seed=seed + ep, n_episodes=1, jacoby=jacoby)
            ref_encs.append(e_ep)
            ref_tgts.append(t_ep)
            ref_disc += d_ep
        ref_enc = np.concatenate(ref_encs, axis=0)
        ref_tgt = np.concatenate(ref_tgts, axis=0)

        for bg in (1, 4, 16, 32):
            enc, tgt, nd = eng.collect(
                seed=seed, n_episodes=n_eps, jacoby=jacoby, batch_games=bg
            )
            assert nd == ref_disc
            assert enc.shape == ref_enc.shape
            assert tgt.shape == ref_tgt.shape
            assert np.array_equal(enc, ref_enc), f"enc mismatch at batch_games={bg}"
            assert np.array_equal(tgt, ref_tgt), f"tgt mismatch at batch_games={bg}"
    finally:
        eng.close()


@pytest.mark.parametrize("backend", [b for b in ("neon", "cblas") if b in BACKENDS])
def test_collect_batched_max_plies_out_arena_and_oneply_fallback(backend):
    if not os.path.isfile(PROD_CUBEFUL):
        pytest.skip(f"missing {PROD_CUBEFUL}")
    eng = P.Engine(PROD_CUBEFUL, backend=backend)
    try:
        seed = 98765
        n_eps = 10

        # 1. max_plies discarding matches per-episode bgc_collect on row-exact neon.
        enc_mp, tgt_mp, nd_mp = eng.collect_batched(
            seed=seed, n_episodes=n_eps, batch_games=8, max_plies=25
        )
        assert nd_mp > 0, "expected some episodes to exceed max_plies=25"
        if backend == "neon":
            ref_e, ref_t, ref_d = [], [], 0
            for ep in range(n_eps):
                ee, tt, dd = eng.collect(seed=seed + ep, n_episodes=1, max_plies=25)
                if len(ee):
                    ref_e.append(ee)
                    ref_t.append(tt)
                ref_d += dd
            assert nd_mp == ref_d
            if ref_e:
                assert np.array_equal(enc_mp, np.concatenate(ref_e, axis=0))
                assert np.array_equal(tgt_mp, np.concatenate(ref_t, axis=0))
            else:
                assert len(enc_mp) == 0

        # 2. Direct-write `out=` arena: zero-copy when it fits, clean replay on -2 overflow.
        cap_big = 20000
        out_enc = np.empty((cap_big, eng.input_size), dtype=np.float32)
        out_tgt = np.empty((cap_big,), dtype=np.float32)
        e_fit, t_fit, nd_fit = eng.collect_batched(
            seed=seed, n_episodes=6, batch_games=6, out=(out_enc, out_tgt)
        )
        assert e_fit.ctypes.data == out_enc.ctypes.data
        assert t_fit.ctypes.data == out_tgt.ctypes.data

        # Deliberately tiny `out=` forces -2 replay into fresh buffers.
        out_small_e = np.empty((5, eng.input_size), dtype=np.float32)
        out_small_t = np.empty((5,), dtype=np.float32)
        e_ovf, t_ovf, nd_ovf = eng.collect_batched(
            seed=seed, n_episodes=6, batch_games=6, out=(out_small_e, out_small_t)
        )
        assert e_ovf.ctypes.data != out_small_e.ctypes.data
        assert nd_ovf == nd_fit
        assert np.array_equal(e_ovf, e_fit)
        assert np.array_equal(t_ovf, t_fit)

        # 3. `n_episodes=0` returns empty cleanly.
        e0, t0, d0 = eng.collect_batched(seed=seed, n_episodes=0, batch_games=16)
        assert e0.shape == (0, eng.input_size)
        assert t0.shape == (0,)
        assert d0 == 0

        # 4. `oneply=True` falls back cleanly to `bgc_collect`.
        e1_ref, t1_ref, d1_ref = eng.collect(seed=seed, n_episodes=2, oneply=True, batch_games=0)
        e1_bat, t1_bat, d1_bat = eng.collect(seed=seed, n_episodes=2, oneply=True, batch_games=16)
        assert d1_bat == d1_ref
        assert np.array_equal(e1_bat, e1_ref)
        assert np.array_equal(t1_bat, t1_ref)
    finally:
        eng.close()


@pytest.mark.skipif("cblas" not in BACKENDS or "ref" not in BACKENDS, reason="need cblas and ref")
@pytest.mark.parametrize("pt_path", [PROD_DMP, PROD_EQUITY, PROD_CUBEFUL, PROD_PROB5])
def test_collect_batched_cblas_valid_and_close_to_ref(pt_path):
    if not os.path.isfile(pt_path):
        pytest.skip(f"missing {pt_path}")
    e_cblas = P.Engine(pt_path, backend="cblas")
    e_ref = P.Engine(pt_path, backend="ref")
    try:
        enc_c, tgt_c, nd_c = e_cblas.collect_batched(seed=4242, n_episodes=8, batch_games=8)
        assert len(enc_c) > 0
        assert np.all(np.isfinite(enc_c))
        assert np.all(np.isfinite(tgt_c))
        assert nd_c == 0
        # Compare 1-episode output with ref up to first floating-point near-tie.
        enc_c1, tgt_c1, _ = e_cblas.collect_batched(seed=4242, n_episodes=1, batch_games=1)
        enc_r1, tgt_r1, _ = e_ref.collect_batched(seed=4242, n_episodes=1, batch_games=1)
        # First row encoding is always the exact opening board!
        assert np.array_equal(enc_c1[0], enc_r1[0])
        assert float(np.max(np.abs(tgt_c1[0] - tgt_r1[0]))) <= 1e-4
    finally:
        e_cblas.close()
        e_ref.close()
