"""Unit, parity, and integration tests for Tier B Python Training Pipeline wins:
  1. In-memory MLX/PyTorch -> C-API weight export (`export_weights_memory`, `get_weights_memory`)
  2. Persistent worker Engines + double-buffered direct-write `ArenaPool` (`threaded_collect.py`)
  3. macOS QoS hierarchy + default-on MLX pipelining + CLI wiring (`trainer.py`, `train_batch.py`, `train_prob5.py`)
  4. Non-blocking background `AsyncCheckpointWriter` for `.pt` and `.resume.pt`
"""

import argparse
import inspect
import os
import random
import subprocess
import sys
import threading
import time

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import export_weights
from puretd.training import mlx_trainer
from puretd.training import threaded_collect
import train_batch
import train_prob5 as TP
from c_api import puretd_py as P
from model import ProbNetwork, TDNetwork
from modes import CubefulMoneyMode, DMPMode
from td_agent import TDAgent
from tools.metrics_log import load_resume_state
from trainer import (
    AsyncCheckpointWriter,
    Trainer,
    set_macos_qos_user_initiated,
    set_macos_qos_user_interactive,
    snapshot_model_payload,
)


def _mlx_metal_available() -> bool:
    try:
        r = subprocess.run(
            [sys.executable, "-c",
             "import mlx.core as mx; x = mx.array([1.0, 2.0]); mx.eval(x + 1.0)"],
            capture_output=True, text=True, timeout=15,
        )
        return r.returncode == 0
    except Exception:
        return False


_HAS_MLX = _mlx_metal_available()
_NEON_OK = os.path.isfile(P.lib_path("neon"))
_CBLAS_OK = os.path.isfile(P.lib_path("cblas"))


@pytest.fixture(autouse=True)
def _preserve_torch_rng():
    """Keep global torch RNG isolated so downstream unseeded tests stay stable."""
    state = torch.random.get_rng_state()
    yield
    torch.random.set_rng_state(state)


# ── 1. In-memory weight export (PyTorch & MLX) ──────────────────────────────


def test_get_weights_memory_td_and_prob5_detached_and_monotonic():
    torch.manual_seed(1)
    td = TDNetwork(
        hidden_sizes=[32, 16],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
        activation="relu",
    )
    p5 = ProbNetwork(hidden_sizes=[24, 12], activation="tanh")

    mw1 = mlx_trainer.get_weights_memory(td)
    mw2 = mlx_trainer.get_weights_memory(p5)
    mw3 = mlx_trainer.get_weights_memory(td)

    assert mw1.version_id < mw2.version_id < mw3.version_id
    assert mw1.input_size == 200 and mw1.output_size == 1
    assert mw1.hidden_sizes == (32, 16)
    assert mw1.encoder_name == "cubeful_perspective196"
    assert mw1.output_mode == "equity"
    assert len(mw1.layers) == 3
    for w, b, act in mw1.layers:
        assert w.dtype == np.float32 and w.flags.c_contiguous
        assert b.dtype == np.float32 and b.flags.c_contiguous
        assert isinstance(act, int)
    assert mw1.layers[0][2] == mlx_trainer.ACTIVATION_CODES["relu"]
    assert mw1.layers[-1][2] == -1  # linear output for equity

    assert mw2.input_size == 196 and mw2.output_size == 5
    assert mw2.output_mode == "prob5"
    assert mw2.layers[0][2] == mlx_trainer.ACTIVATION_CODES["tanh"]
    assert mw2.layers[-1][2] == mlx_trainer.ACTIVATION_CODES["sigmoid"]

    # Detached copy check: mutating live PyTorch weights must not alter mw1
    w0_orig = mw1.layers[0][0].copy()
    with torch.no_grad():
        td.hidden_layers[0].weight.zero_()
    assert np.array_equal(mw1.layers[0][0], w0_orig)


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable")
def test_mlx_export_weights_memory_single_eval_and_matches_sync(monkeypatch):
    import mlx.core as mx
    from puretd.training.mlx_trainer import MlxProb5Trainer, MlxTDTrainer

    torch.manual_seed(11)
    td = TDNetwork(
        hidden_sizes=[32, 16],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    td_tr = MlxTDTrainer(td, lr=1e-3)

    p5 = ProbNetwork(hidden_sizes=[32, 16])
    p5_tr = MlxProb5Trainer(p5, lr=1e-3, pw_weight=1.0, use_mse=False)

    # Train 1 step so MLX weights diverge from the PyTorch container
    rng = np.random.default_rng(3)
    td_tr.train_epoch(
        rng.standard_normal((64, 200)).astype(np.float32),
        rng.standard_normal(64).astype(np.float32),
        np.arange(64, dtype=np.int32),
        batch_size=32,
        return_batch_losses=False,
    )
    p5_tr.train_round(
        rng.standard_normal((64, 196)).astype(np.float32),
        rng.random((64, 5)).astype(np.float32),
        np.arange(64, dtype=np.int32),
        batch_size=32,
        return_batch_losses=False,
    )

    eval_calls = 0
    orig_eval = mx.eval

    def _count_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _count_eval)

    eval_calls = 0
    mw_td = td_tr.export_weights_memory()
    assert eval_calls == 1, f"expected 1 mx.eval in MlxTDTrainer.export_weights_memory, got {eval_calls}"

    eval_calls = 0
    mw_p5 = p5_tr.export_weights_memory()
    assert eval_calls == 1, f"expected 1 mx.eval in MlxProb5Trainer.export_weights_memory, got {eval_calls}"
    assert mw_p5.version_id > mw_td.version_id

    monkeypatch.setattr(mx, "eval", orig_eval)

    # PyTorch container was NOT synced by export_weights_memory; after sync_to_torch it matches bit-for-bit
    td_tr.sync_to_torch(td)
    for (w_m, b_m, _), layer in zip(mw_td.layers, list(td.hidden_layers) + [td.fc_output]):
        assert np.array_equal(w_m, layer.weight.detach().numpy())
        assert np.array_equal(b_m, layer.bias.detach().numpy())

    p5_tr.sync_to_torch(p5)
    p5_layers = [m for m in p5.trunk if isinstance(m, torch.nn.Linear)] + [p5.head]
    for (w_m, b_m, _), layer in zip(mw_p5.layers, p5_layers):
        assert np.array_equal(w_m, layer.weight.detach().numpy())
        assert np.array_equal(b_m, layer.bias.detach().numpy())


# ── 2. Double-buffered ArenaPool & persistent ThreadedCollector ─────────────


def test_arena_pool_in_place_compaction_double_buffering_and_overflow():
    pool = threaded_collect.ArenaPool(input_size=4, out_dim=5, num_slots=2, pad_per_chunk=64)
    chunks = [2, 2, 1]

    # Round 0 -> slot 0
    slot0, slices0 = pool.allocate_round(0, chunks)
    assert pool.allocations == 1
    expected_encs, expected_tgts = [], []
    results0 = []
    for idx, (off, cap) in enumerate(slices0):
        enc_v, tgt_v = slot0.slice_views(off, cap)
        n = 5 + idx * 3
        e_val = np.full((n, 4), float(idx + 1), dtype=np.float32)
        t_val = np.full((n, 5), float(idx + 10), dtype=np.float32)
        enc_v[:n] = e_val
        tgt_v[:n] = t_val
        expected_encs.append(e_val)
        expected_tgts.append(t_val)
        results0.append((enc_v[:n], tgt_v[:n], 0))

    p_enc0, p_tgt0, disc0, rows0, ov0 = pool.compact_slot(slot0, results0, slices0, sum(chunks))
    assert ov0 == 0 and disc0 == 0 and rows0 == [5, 8, 11]
    assert p_enc0.ctypes.data == slot0.enc.ctypes.data
    assert p_tgt0.ctypes.data == slot0.tgt.ctypes.data
    assert np.array_equal(p_enc0, np.concatenate(expected_encs, axis=0))
    assert np.array_equal(p_tgt0, np.concatenate(expected_tgts, axis=0))

    # Round 1 -> slot 1 must not alias slot 0!
    slot1, slices1 = pool.allocate_round(1, chunks)
    assert pool.allocations == 2
    assert slot1.enc.ctypes.data != slot0.enc.ctypes.data
    snap0 = p_enc0.copy()
    results1 = []
    for off, cap in slices1:
        enc_v, tgt_v = slot1.slice_views(off, cap)
        enc_v[:4] = 99.0
        tgt_v[:4] = 88.0
        results1.append((enc_v[:4], tgt_v[:4], 0))
    p_enc1, _, _, _, ov1 = pool.compact_slot(slot1, results1, slices1, sum(chunks))
    assert ov1 == 0
    assert np.array_equal(p_enc0, snap0)  # slot 0 completely untouched!
    assert np.all(p_enc1 == 99.0)

    # Steady-state rounds 2..5 reuse existing slots with ZERO new allocations
    for r in range(2, 6):
        sl, slc = pool.allocate_round(r, chunks)
        res = [(sl.slice_views(o, c)[0][:3], sl.slice_views(o, c)[1][:3], 0) for o, c in slc]
        pool.compact_slot(sl, res, slc, sum(chunks))
    assert pool.allocations == 2

    # Overflow fallback: chunk 0 overflows into a fresh heap array larger than cap_0
    sl_ov, slc_ov = pool.allocate_round(0, chunks)
    big_n = slc_ov[0][1] + 50
    ov_enc0 = np.full((big_n, 4), 7.0, dtype=np.float32)
    ov_tgt0 = np.full((big_n, 5), 3.0, dtype=np.float32)
    enc1_v, tgt1_v = sl_ov.slice_views(*slc_ov[1])
    enc1_v[:6] = 2.0
    tgt1_v[:6] = 4.0
    enc2_v, tgt2_v = sl_ov.slice_views(*slc_ov[2])
    enc2_v[:4] = 5.0
    tgt2_v[:4] = 6.0
    res_ov = [(ov_enc0, ov_tgt0, 1), (enc1_v[:6], tgt1_v[:6], 0), (enc2_v[:4], tgt2_v[:4], 0)]
    p_enc_ov, p_tgt_ov, disc_ov, rows_ov, ov_count = pool.compact_slot(
        sl_ov, res_ov, slc_ov, sum(chunks),
    )
    assert ov_count == 1 and disc_ov == 1 and rows_ov == [big_n, 6, 4]
    assert np.all(p_enc_ov[:big_n] == 7.0)
    assert np.all(p_enc_ov[big_n:big_n + 6] == 2.0)
    assert np.all(p_enc_ov[big_n + 6:] == 5.0)
    assert np.all(p_tgt_ov[:big_n] == 3.0)
    assert np.all(p_tgt_ov[big_n:big_n + 6] == 4.0)
    assert np.all(p_tgt_ov[big_n + 6:] == 6.0)


def test_threaded_collector_persistent_engine_mock_inmem_and_batch_games(monkeypatch):
    """Verify ThreadedCollector opens at most (workers + 1) Engines across many
    rounds, swaps weights via reload_weights (zero disk), writes directly into
    double-buffered arena slices, and forwards batch_games."""
    open_count = 0
    reload_count = 0
    seen_batch_games = []
    seen_versions = set()
    lock = threading.Lock()

    class _FakeEngine:
        def __init__(self, version, in_size, out_dim):
            self.version = version
            self.input_size = in_size
            self.kind = P.KIND_PROB5 if out_dim == 5 else P.KIND_CUBEFUL
            self.closed = False

        @classmethod
        def from_weights(cls, layers, encoder, output_mode, activation=None, version=0, backend=None):
            nonlocal open_count
            with lock:
                open_count += 1
                seen_versions.add(version)
            in_size = int(layers[0][0].shape[1])
            out_dim = int(layers[-1][0].shape[0])
            return cls(version, in_size, out_dim)

        def reload_weights(self, layers, version=0, *, encoder=None, output_mode=None, activation=None):
            nonlocal reload_count
            with lock:
                reload_count += 1
                seen_versions.add(version)
            self.version = version

        def collect(self, opts=None, seed=0, n_episodes=1, max_rows=None, out=None, batch_games=0, **kwargs):
            with lock:
                seen_batch_games.append(batch_games)
            n = n_episodes * 5
            if out is not None and len(out[0]) >= n:
                enc, tgt = out[0][:n], out[1][:n]
            else:
                enc = np.empty((n, self.input_size), dtype=np.float32)
                tgt = np.empty((n,), dtype=np.float32)
            enc.fill(float(self.version))
            tgt.fill(float(seed % 100))
            return enc, tgt, 0

        def close(self):
            self.closed = True

    monkeypatch.setattr(threaded_collect, "Engine", _FakeEngine)
    monkeypatch.setattr(threaded_collect, "load_lib", lambda backend: None)
    monkeypatch.setattr(threaded_collect, "_COLLECT_FN_CACHE", None)

    net = TDNetwork(
        hidden_sizes=[16], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    tc = threaded_collect.ThreadedCollector(workers=3, backend="neon")
    try:
        slot_ptrs = []
        for r in range(5):
            mw = mlx_trainer.get_weights_memory(net)
            h = tc.submit_round(
                mw, 12, random.Random(100 + r),
                oneply=False, jacoby=True, max_plies=1500,
                chunk_eps=3, use_arena=True, slot_idx=r % 2,
                collect_batch_games=16,
            )
            enc, tgt, disc, rows = h.get_assembled()
            assert disc == 0 and sum(rows) == 60
            assert enc.shape == (60, 200) and tgt.shape == (60,)
            assert np.all(enc == float(mw.version_id))
            slot_ptrs.append(enc.ctypes.data)
    finally:
        tc.close()

    # Persistent engines: at most 1 warm + 3 workers = 4 opens across 5 rounds!
    assert open_count <= 4
    assert reload_count >= 4
    assert len(seen_versions) == 5
    assert all(bg == 16 for bg in seen_batch_games)
    # Double-buffered slots: slot 0 != slot 1, and round 2 reuses slot 0
    assert slot_ptrs[0] != slot_ptrs[1]
    assert slot_ptrs[0] == slot_ptrs[2] == slot_ptrs[4]
    assert slot_ptrs[1] == slot_ptrs[3]
    assert tc.arena_pool.allocations == 2
    assert tc.arena_pool.overflows == 0


@pytest.mark.skipif(not _NEON_OK, reason="libpuretd_neon.so not built")
def test_threaded_collector_arena_bit_exact_with_real_neon(tmp_path):
    """Real neon ThreadedCollector with use_arena=True + get_assembled() is
    bit-identical to legacy get() + np.concatenate."""
    torch.manual_seed(42)
    net = TDNetwork(
        hidden_sizes=[32, 16],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    mw = mlx_trainer.get_weights_memory(net)
    bin_path = str(tmp_path / "m.bin")
    export_weights.export_live(net, bin_path)

    tc = threaded_collect.ThreadedCollector(workers=4, backend="neon")
    try:
        h_leg = tc.submit_round(
            bin_path, 24, random.Random(77),
            oneply=False, jacoby=True, max_plies=1500, chunk_eps=6,
            use_arena=False,
        )
        e_leg, t_leg, d_leg, r_leg = h_leg.get()

        h_ar = tc.submit_round(
            mw, 24, random.Random(77),
            oneply=False, jacoby=True, max_plies=1500, chunk_eps=6,
            use_arena=True, slot_idx=0,
        )
        e_ar, t_ar, d_ar, r_ar = h_ar.get_assembled()
    finally:
        tc.close()

    assert d_ar == d_leg
    assert r_ar == r_leg
    assert np.array_equal(e_ar, np.concatenate(e_leg, axis=0))
    assert np.array_equal(t_ar, np.concatenate(t_leg, axis=0))
    assert tc.arena_pool.overflows == 0


# ── 3. macOS QoS hierarchy & default-on MLX pipelining CLI ──────────────────


def test_macos_qos_helpers():
    if sys.platform == "darwin":
        assert threaded_collect.set_macos_qos_user_initiated() is True
        assert threaded_collect.set_macos_qos_user_interactive() is True
    else:
        set_macos_qos_user_initiated()
        set_macos_qos_user_interactive()


@pytest.mark.parametrize("mod", [train_batch, TP], ids=["train_batch", "train_prob5"])
def test_default_pipeline_collect_policy(mod):
    def _ns(**kw):
        d = dict(
            device="mlx", workers=4, pipeline_collect=False,
            no_pipeline_collect=False, vectorized_collect=0,
            gpu_eval_server=False,
        )
        d.update(kw)
        return argparse.Namespace(**d)

    # Auto-enabled for --device mlx with workers > 1
    a = _ns()
    notes = mod.resolve_default_pipeline_collect(a)
    assert a.pipeline_collect is True
    assert len(notes) == 1 and "AUTO:" in notes[0]

    # Explicit opt-out via --no-pipeline-collect
    b = _ns(no_pipeline_collect=True)
    assert mod.resolve_default_pipeline_collect(b) == []
    assert b.pipeline_collect is False

    # Mutually exclusive error
    with pytest.raises(SystemExit, match="mutually exclusive"):
        mod.resolve_default_pipeline_collect(_ns(pipeline_collect=True, no_pipeline_collect=True))

    # Not auto-enabled on CPU or workers == 1 or vectorized_collect
    for kw in ({"device": "cpu"}, {"workers": 1}, {"vectorized_collect": 16}):
        c = _ns(**kw)
        assert mod.resolve_default_pipeline_collect(c) == []
        assert c.pipeline_collect is False


def test_python_api_pipeline_collect_defaults_remain_false():
    assert inspect.signature(Trainer.train).parameters["pipeline_collect"].default is False
    assert inspect.signature(TP.train).parameters["pipeline_collect"].default is False


# ── 4. AsyncCheckpointWriter & end-to-end non-blocking checkpointing ────────


def test_async_checkpoint_writer_snapshot_isolation_and_never_overwrite(tmp_path):
    torch.manual_seed(5)
    net = TDNetwork(hidden_sizes=[16], input_size=196, output_mode="probability")
    w_before = net.hidden_layers[0].weight.detach().clone()

    writer = AsyncCheckpointWriter()
    try:
        base = str(tmp_path / "m_ep100.pt")
        p1 = writer.reserve_unique_path(base)
        p2 = writer.reserve_unique_path(base)
        assert p1 == base
        assert p2.endswith("m_ep100_r2.pt")

        snap1 = snapshot_model_payload(net, train_params={"tag": "first"})
        writer.submit(p1, snap1)

        # Mutate live weights immediately before background thread flushes
        with torch.no_grad():
            net.hidden_layers[0].weight.fill_(123.0)
        snap2 = snapshot_model_payload(net, train_params={"tag": "second"})
        writer.submit(p2, snap2)
    finally:
        writer.close()

    m1 = TDNetwork.load(p1)
    m2 = TDNetwork.load(p2)
    assert torch.equal(m1.hidden_layers[0].weight, w_before)
    assert m1._train_params["tag"] == "first"
    assert torch.all(m2.hidden_layers[0].weight == 123.0)
    assert m2._train_params["tag"] == "second"


def test_async_checkpoint_writer_propagates_errors(tmp_path):
    writer = AsyncCheckpointWriter()
    # Passing a directory path as target file triggers an OSError on os.replace
    bad_dir = str(tmp_path / "already_a_dir")
    os.makedirs(bad_dir)
    writer.submit(bad_dir, {"state_dict": {}})
    with pytest.raises(OSError):
        writer.close()


@pytest.mark.skipif(not (_HAS_MLX and _NEON_OK), reason="needs MLX Metal + neon backend")
def test_mlx_threaded_skips_per_round_sync_and_async_checkpoints(tmp_path, monkeypatch):
    """When in-memory weights are active on MLX + ThreadedCollector,
    sync_to_torch() is skipped on non-checkpoint rounds and only called on
    checkpoints + final exit; async checkpoints + resume sidecar flush cleanly."""
    from puretd.training.mlx_trainer import MlxTDTrainer

    sync_calls = 0
    orig_sync = MlxTDTrainer.sync_to_torch

    def _counting_sync(self, net):
        nonlocal sync_calls
        sync_calls += 1
        return orig_sync(self, net)

    monkeypatch.setattr(MlxTDTrainer, "sync_to_torch", _counting_sync)
    monkeypatch.setenv("BG_COLLECT_THREADS", "1")
    monkeypatch.delenv("BG_COLLECT_SHM", raising=False)

    torch.manual_seed(9)
    net = TDNetwork(
        hidden_sizes=[32, 16],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    save_path = str(tmp_path / "td_async.pt")
    sidecar = str(tmp_path / "td_async.pt.resume.pt")
    tr = Trainer(TDAgent(net, device="cpu"), lr=1e-4, device="mlx")
    metrics = {}
    tr.train(
        CubefulMoneyMode(jacoby=True),
        num_episodes=48,
        episodes_per_round=12,  # 4 rounds
        batch_size=32,
        workers=4,
        seed=13,
        log_every=0,
        pipeline_collect=True,
        c_collect=True,
        c_collect_backend="neon",
        save_path=save_path,
        save_every=24,  # checkpoints at ep 24 and ep 48
        resume_state_path=sidecar,
        metrics_out=metrics,
    )

    assert metrics["c_collect_transport"] == "threads"
    assert (tmp_path / "td_async_ep24.pt").is_file()
    assert (tmp_path / "td_async_ep48.pt").is_file()
    assert os.path.isfile(sidecar)
    rs = load_resume_state(sidecar)
    assert rs["schedule"]["episodes_done"] == 48

    # If Engine.from_weights is active: sync_to_torch ran ONLY on the 2 checkpoints
    # (rounds 2 and 4) and NOT on rounds 1 and 3!
    if threaded_collect.supports_in_memory_weights():
        assert sync_calls <= 2, f"expected sync_to_torch skipped on non-checkpoint rounds, got {sync_calls}"


@pytest.mark.skipif(not (_HAS_MLX and _NEON_OK), reason="needs MLX Metal + neon backend")
def test_cli_mlx_auto_pipeline_and_opt_out(tmp_path):
    """CLI auto-enables --pipeline-collect for --device mlx --workers > 1
    and honors --no-pipeline-collect."""
    r_auto = subprocess.run(
        [
            sys.executable, "train_batch.py",
            "--game-mode", "cubeful-money",
            "--hidden", "16",
            "--num-episodes", "16",
            "--episodes-per-round", "8",
            "--batch-size", "32",
            "--workers", "2",
            "--device", "mlx",
            "--lr", "1e-4",
            "--seed", "3",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r_auto.returncode == 0, r_auto.stdout + r_auto.stderr
    assert "AUTO: --device mlx" in r_auto.stdout
    assert "pipelined collection: ON" in r_auto.stdout

    r_no = subprocess.run(
        [
            sys.executable, "train_prob5.py",
            "--hidden", "16",
            "--num-episodes", "16",
            "--episodes-per-round", "8",
            "--batch-size", "32",
            "--workers", "2",
            "--device", "mlx",
            "--no-pipeline-collect",
            "--lr", "1e-4",
            "--seed", "3",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r_no.returncode == 0, r_no.stdout + r_no.stderr
    assert "AUTO: --device mlx" not in r_no.stdout
    assert "pipelined collection: ON" not in r_no.stdout


@pytest.mark.skipif(
    not (_HAS_MLX and _CBLAS_OK and threaded_collect.supports_in_memory_weights()
         and threaded_collect.supports_batched_collect()),
    reason="needs MLX Metal + cblas backend + Tier B C-API",
)
def test_cli_mlx_cblas_batched_inmem_end_to_end(tmp_path):
    """Real end-to-end Tier B stack: --device mlx + --c-api-backend cblas +
    --collect-batch-games 16 + auto --pipeline-collect + in-memory zero-disk
    reload + double-buffered arenas + async checkpointing."""
    td_save = tmp_path / "td_cblas.pt"
    r1 = subprocess.run(
        [
            sys.executable, "train_batch.py",
            "--game-mode", "cubeful-money",
            "--hidden", "32,16",
            "--num-episodes", "48",
            "--episodes-per-round", "24",
            "--batch-size", "64",
            "--workers", "4",
            "--device", "mlx",
            "--c-api-backend", "cblas",
            "--collect-batch-games", "16",
            "--save-every", "24",
            "--save", str(td_save),
            "--lr", "1e-4",
            "--seed", "7",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r1.returncode == 0, r1.stdout + r1.stderr
    assert "in-memory weights (zero disk I/O)" in r1.stdout
    assert "batch_games=16" in r1.stdout
    assert "pipelined collection: ON" in r1.stdout
    assert td_save.is_file()
    assert (tmp_path / "td_cblas_ep24.pt").is_file()
    assert (tmp_path / "td_cblas_ep48.pt").is_file()

    p5_save = tmp_path / "p5_cblas.pt"
    r2 = subprocess.run(
        [
            sys.executable, "train_prob5.py",
            "--hidden", "32,16",
            "--num-episodes", "48",
            "--episodes-per-round", "24",
            "--batch-size", "64",
            "--workers", "4",
            "--device", "mlx",
            "--c-api-backend", "cblas",
            "--collect-batch-games", "16",
            "--save-every", "24",
            "--save", str(p5_save),
            "--lr", "1e-4",
            "--seed", "7",
        ],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "in-memory weights (zero disk I/O)" in r2.stdout
    assert "batch_games=16" in r2.stdout
    assert "pipelined collection: ON" in r2.stdout
    assert p5_save.is_file()
    assert (tmp_path / "p5_cblas_ep24.pt").is_file()
    assert (tmp_path / "p5_cblas_ep48.pt").is_file()

