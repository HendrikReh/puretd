"""Unit and parity tests for Tier A MLX GPU training, distillation,
memory-leak fixes, and master PyTorch thread-pinning improvements.
"""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import train_prob5 as TP
from model import ProbNetwork, TDNetwork, load_model
from modes import CubefulMoneyMode, DMPMode
from td_agent import TDAgent
from tools import collect_positions as cp
from tools import distill
from tools.metrics_log import MetricsLogger
from trainer import (
    Trainer,
    configure_master_torch_threads,
    resolve_master_torch_threads,
)


def _mlx_metal_available() -> bool:
    """Probe MLX Metal availability in a subprocess so a failed Metal init
    inside a sandbox never poisons in-process `mlx.core` module init."""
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


# ── 1. MLX async_eval, single-sync barrier, & return_batch_losses=False ────


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable")
def test_mlx_td_single_eval_and_summary_mode_parity(monkeypatch):
    """MlxTDTrainer.train_epoch uses a single mx.eval barrier per epoch,
    supports resident to_device_pool(), and matches return_batch_losses=True
    when return_batch_losses=False."""
    import mlx.core as mx
    from puretd.training.mlx_trainer import MlxTDTrainer

    monkeypatch.setenv("BG_MLX_EVAL_EVERY", "4")
    torch.manual_seed(11)
    net_full = TDNetwork(
        hidden_sizes=[48, 24],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    net_sum = TDNetwork(
        hidden_sizes=[48, 24],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    net_sum.load_state_dict(net_full.state_dict())

    tr_full = MlxTDTrainer(net_full, lr=1e-3, grad_clip=1.0)
    tr_sum = MlxTDTrainer(net_sum, lr=1e-3, grad_clip=1.0)

    rng = np.random.default_rng(7)
    # 700 rows, batch_size=32 -> 21 full batches + 1 tail batch (28), >5 async chunks
    x = rng.standard_normal((700, 200)).astype(np.float32)
    y = rng.standard_normal(700).astype(np.float32)
    x_mx, y_mx = tr_sum.to_device_pool(x, y)

    eval_calls = 0
    orig_eval = mx.eval

    def _counting_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _counting_eval)

    for _ in range(2):
        perm = rng.permutation(len(x)).astype(np.int32)
        eval_calls = 0
        losses = tr_full.train_epoch(x, y, perm, batch_size=32, return_batch_losses=True)
        assert eval_calls == 1, f"expected 1 mx.eval per epoch, got {eval_calls}"

        eval_calls = 0
        mean_loss, n_batches = tr_sum.train_epoch(
            x_mx, y_mx, perm, batch_size=32, return_batch_losses=False,
        )
        assert eval_calls == 1, f"expected 1 mx.eval per epoch (summary), got {eval_calls}"

        assert n_batches == len(losses)
        assert mean_loss == pytest.approx(sum(losses) / len(losses), abs=1e-6)

    # Verify optimizer export uses 1 single mx.eval call
    eval_calls = 0
    opt_state = tr_sum.export_optimizer_state()
    assert eval_calls == 1, f"expected 1 mx.eval in export_optimizer_state, got {eval_calls}"
    assert opt_state["type"] == "adam"
    assert opt_state["step"] > 0

    monkeypatch.setattr(mx, "eval", orig_eval)
    tr_full.sync_to_torch(net_full)
    tr_sum.sync_to_torch(net_sum)
    max_diff = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(net_full.parameters(), net_sum.parameters())
    )
    assert max_diff < 1e-6


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable")
def test_mlx_prob5_single_eval_and_summary_mode_parity(monkeypatch):
    """MlxProb5Trainer.train_round uses 1 mx.eval barrier per round and
    matches between return_batch_losses=True and False."""
    import mlx.core as mx
    from puretd.training.mlx_trainer import MlxProb5Trainer

    monkeypatch.setenv("BG_MLX_EVAL_EVERY", "4")
    torch.manual_seed(23)
    net_a = ProbNetwork(hidden_sizes=[48, 24], raw_logits=True)
    net_b = ProbNetwork(hidden_sizes=[48, 24], raw_logits=True)
    net_b.load_state_dict(net_a.state_dict())

    tr_a = MlxProb5Trainer(net_a, lr=1e-3, pw_weight=2.0, use_mse=False, grad_clip=0.5)
    tr_b = MlxProb5Trainer(net_b, lr=1e-3, pw_weight=2.0, use_mse=False, grad_clip=0.5)

    rng = np.random.default_rng(19)
    x = rng.standard_normal((660, 196)).astype(np.float32)
    y = rng.random((660, 5)).astype(np.float32)
    perm = rng.permutation(len(x)).astype(np.int32)

    eval_calls = 0
    orig_eval = mx.eval

    def _counting_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _counting_eval)

    eval_calls = 0
    losses_a, per_a = tr_a.train_round(x, y, perm, batch_size=32, return_batch_losses=True)
    assert eval_calls == 1, f"expected 1 mx.eval per round, got {eval_calls}"

    eval_calls = 0
    avg_b, per_b = tr_b.train_round(x, y, perm, batch_size=32, return_batch_losses=False)
    assert eval_calls == 1, f"expected 1 mx.eval per round (summary), got {eval_calls}"

    monkeypatch.setattr(mx, "eval", orig_eval)
    assert avg_b == pytest.approx(sum(losses_a) / len(losses_a), abs=1e-6)
    assert np.allclose(per_a, per_b, atol=1e-6)

    tr_a.sync_to_torch(net_a)
    tr_b.sync_to_torch(net_b)
    max_diff = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(net_a.parameters(), net_b.parameters())
    )
    assert max_diff < 1e-6


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable")
def test_mlx_distill_caches_dataset_and_single_eval(monkeypatch):
    """MlxDistillTrainer caches NumPy datasets across epochs, uses 1 mx.eval
    per train_epoch / evaluate, and compiled evaluate tracks updated weights."""
    import mlx.core as mx
    from puretd.training.mlx_trainer import MlxDistillTrainer

    monkeypatch.setenv("BG_MLX_EVAL_EVERY", "4")
    torch.manual_seed(31)
    net = ProbNetwork(hidden_sizes=[32, 16])
    tr = MlxDistillTrainer(
        net, lr=3e-3, end_lr=3e-4, total_steps=60, lr_schedule="cosine", grad_clip=1.0,
    )

    rng = np.random.default_rng(31)
    x_tr = rng.standard_normal((500, 196)).astype(np.float32)
    y_tr = rng.uniform(0.05, 0.95, size=(500, 5)).astype(np.float32)
    w_tr = rng.uniform(0.5, 2.0, size=500).astype(np.float32)
    x_val = rng.standard_normal((150, 196)).astype(np.float32)
    y_val = rng.uniform(0.05, 0.95, size=(150, 5)).astype(np.float32)
    w_val = rng.uniform(0.5, 2.0, size=150).astype(np.float32)

    val0, _ = tr.evaluate(x_val, y_val, w_val, chunk_size=64)
    val_cache_0 = tr._val_cache[4]

    eval_calls = 0
    orig_eval = mx.eval

    def _counting_eval(*args, **kwargs):
        nonlocal eval_calls
        eval_calls += 1
        return orig_eval(*args, **kwargs)

    monkeypatch.setattr(mx, "eval", _counting_eval)

    order1 = rng.permutation(len(x_tr)).astype(np.int32)
    eval_calls = 0
    tr.train_epoch(x_tr, y_tr, w_tr, order1, batch_size=32)
    assert eval_calls == 1
    train_cache_1 = tr._train_cache[4]

    eval_calls = 0
    val1, _ = tr.evaluate(x_val, y_val, w_val, chunk_size=64)
    assert eval_calls == 1
    assert tr._val_cache[4] is val_cache_0

    order2 = rng.permutation(len(x_tr)).astype(np.int32)
    eval_calls = 0
    tr.train_epoch(x_tr, y_tr, w_tr, order2, batch_size=32)
    assert eval_calls == 1
    assert tr._train_cache[4] is train_cache_1

    eval_calls = 0
    val2, _ = tr.evaluate(x_val, y_val, w_val, chunk_size=64)
    assert eval_calls == 1
    monkeypatch.setattr(mx, "eval", orig_eval)

    # Compiled evaluate must reflect updated weights across epochs
    assert val1 != val0 and val2 != val1


# ── 2. MLX GPU teacher labeling & distill.py optimizations ──────────────────


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable")
@pytest.mark.parametrize("kind", ["prob5", "prob5_logits", "equity", "probability"])
def test_mlx_teacher_labels_matches_pytorch(kind):
    """MLX GPU teacher labeling matches PyTorch CPU teacher_labels within fp32
    tolerance across ProbNetwork (raw_logits on/off) and TDNetwork modes."""
    from puretd.training.mlx_trainer import mlx_teacher_labels

    torch.manual_seed(42)
    if kind == "prob5":
        net = ProbNetwork(hidden_sizes=[64, 32], raw_logits=False).eval()
        in_dim = 196
    elif kind == "prob5_logits":
        net = ProbNetwork(hidden_sizes=[64, 32], raw_logits=True).eval()
        in_dim = 196
    elif kind == "equity":
        net = TDNetwork(
            hidden_sizes=[64, 32], input_size=200,
            output_mode="equity", encoder_name="cubeful_perspective196",
        ).eval()
        in_dim = 200
    else:
        net = TDNetwork(
            hidden_sizes=[64, 32], input_size=196,
            output_mode="probability", encoder_name="perspective196",
        ).eval()
        in_dim = 196

    rng = np.random.default_rng(42)
    x_np = rng.standard_normal((275, in_dim)).astype(np.float32)

    y_pt = distill.teacher_labels(net, torch.from_numpy(x_np), torch.device("cpu")).numpy()
    # Multi-chunk with tail (64*4 + 19)
    y_mx = mlx_teacher_labels(net, x_np, chunk_size=64)
    y_via_fn = distill.teacher_labels(net, torch.from_numpy(x_np), "mlx").numpy()

    assert y_mx.shape == y_pt.shape and y_mx.dtype == np.float32
    assert np.max(np.abs(y_mx - y_pt)) < 2e-5
    assert np.max(np.abs(y_via_fn - y_pt)) < 2e-5


def test_teacher_labels_mlx_falls_back_cleanly_to_cpu(monkeypatch):
    """When mlx_teacher_labels raises, teacher_labels(..., 'mlx') falls back
    to PyTorch CPU cleanly."""
    from puretd.training import mlx_trainer

    torch.manual_seed(5)
    net = TDNetwork(hidden_sizes=[16], output_mode="equity").eval()
    x = torch.randn(32, 196)
    ref = distill.teacher_labels(net, x, torch.device("cpu"))

    def _boom(*args, **kwargs):
        raise RuntimeError("Metal unavailable")

    monkeypatch.setattr(mlx_trainer, "mlx_teacher_labels", _boom)
    got = distill.teacher_labels(net, x, "mlx")
    assert torch.allclose(got, ref, atol=1e-6)


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable")
def test_distill_teacher_mode_mlx_matches_cpu(tmp_path):
    """End-to-end tools/distill.py with --teacher and --device mlx (GPU teacher
    labeling + resident MLX datasets + async_eval) matches --device cpu."""
    torch.manual_seed(13)
    teacher = ProbNetwork(hidden_sizes=[24, 12])
    t_path = str(tmp_path / "teacher.pt")
    teacher.save(t_path)
    bank_path = str(tmp_path / "bank.npz")
    cp.main(["--model", t_path, "--games", "2", "--workers", "1", "--seed", "13", "--out", bank_path])

    common = [
        "--teacher", t_path,
        "--rows", bank_path,
        "--hidden", "24,12",
        "--init-from", t_path,
        "--epochs", "3",
        "--batch", "16",
        "--lr", "2e-3",
        "--end-lr", "2e-4",
        "--val-frac", "0.2",
        "--seed", "9",
    ]
    out_cpu = str(tmp_path / "stu_cpu.pt")
    out_mlx = str(tmp_path / "stu_mlx.pt")
    r_cpu = distill.main([*common, "--device", "cpu", "--out", out_cpu])
    r_mlx = distill.main([*common, "--device", "mlx", "--out", out_mlx])

    assert abs(r_cpu["val_loss"] - r_mlx["val_loss"]) < 5e-4
    net_cpu = load_model(out_cpu)
    net_mlx = load_model(out_mlx)
    max_diff = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(net_cpu.parameters(), net_mlx.parameters())
    )
    assert max_diff < 5e-4


def test_distill_caches_md5_and_fast_npz_fingerprint(tmp_path, monkeypatch):
    """load_rows_np uses fast ZIP central-directory fingerprinting without
    re-reading the .npz through _md5, and teacher _md5 is computed once."""
    torch.manual_seed(3)
    teacher = TDNetwork(hidden_sizes=[8], output_mode="equity")
    t_path = str(tmp_path / "t.pt")
    teacher.save(t_path)
    bank_path = str(tmp_path / "b.npz")
    cp.main(["--model", t_path, "--games", "2", "--workers", "1", "--seed", "3", "--out", bank_path])

    md5_calls = []
    orig_md5 = distill._md5

    def _track_md5(path):
        md5_calls.append(path)
        return orig_md5(path)

    monkeypatch.setattr(distill, "_md5", _track_md5)
    out = str(tmp_path / "stu.pt")
    distill.main([
        "--teacher", t_path, "--rows", bank_path,
        "--hidden", "8", "--epochs", "2", "--batch", "16",
        "--device", "cpu", "--seed", "3", "--out", out,
    ])
    # Bank .npz should NOT have been re-hashed via full-file _md5
    assert bank_path not in md5_calls
    # Teacher .pt should have been hashed exactly once
    assert md5_calls.count(t_path) == 1
    stu = load_model(out)
    assert len(stu._train_params["rows_md5"]) == 1
    assert len(stu._train_params["rows_md5"][0]) == 32


# ── 3. Bounded loss history / no unbounded batch_losses memory leak ─────────


def test_trainer_max_loss_history_bounds_memory_and_matches_weights(tmp_path):
    """Trainer.train with max_loss_history=0 or N bounds returned list,
    records total_batches, logs round mean loss, and produces identical weights."""
    torch.manual_seed(17)
    net_ref = TDNetwork(hidden_sizes=[16], output_mode="probability")
    net_zero = TDNetwork(hidden_sizes=[16], output_mode="probability")
    net_cap = TDNetwork(hidden_sizes=[16], output_mode="probability")
    net_zero.load_state_dict(net_ref.state_dict())
    net_cap.load_state_dict(net_ref.state_dict())

    tr_ref = Trainer(TDAgent(net_ref, device="cpu"), lr=1e-3)
    tr_zero = Trainer(TDAgent(net_zero, device="cpu"), lr=1e-3)
    tr_cap = Trainer(TDAgent(net_cap, device="cpu"), lr=1e-3)

    common = dict(
        mode=DMPMode(), num_episodes=8, episodes_per_round=4,
        epochs_per_round=2, batch_size=16, seed=21, log_every=1,
        workers=1, c_collect=False,
    )
    losses_ref = tr_ref.train(**common)
    m_zero = {}
    mlog = MetricsLogger(str(tmp_path / "m.jsonl"), tool="train_batch")
    losses_zero = tr_zero.train(
        **common, max_loss_history=0, metrics_out=m_zero, metrics_logger=mlog,
    )
    mlog.close()
    losses_cap = tr_cap.train(**common, max_loss_history=5)

    assert len(losses_ref) > 5
    assert losses_zero == []
    assert m_zero["total_batches"] == len(losses_ref)
    assert tr_zero._last_train_status["total_batches"] == len(losses_ref)
    assert len(losses_cap) == 5
    assert losses_cap == pytest.approx(losses_ref[-5:], abs=1e-7)

    for p1, p2, p3 in zip(net_ref.parameters(), net_zero.parameters(), net_cap.parameters()):
        assert torch.equal(p1, p2)
        assert torch.equal(p1, p3)


def test_train_prob5_collect_batch_losses_false_omits_leak_and_preserves_default():
    """train_prob5.train(..., collect_batch_losses=False) avoids storing
    batch_losses in metrics_out while keeping weights identical; default
    preserves batch_losses for callers/tests passing metrics_out."""
    torch.manual_seed(29)
    net_default = ProbNetwork(hidden_sizes=[16])
    net_noleak = ProbNetwork(hidden_sizes=[16])
    net_noleak.load_state_dict(net_default.state_dict())

    common = dict(
        num_episodes=6, lr=1e-3, end_lr=None, episodes_per_round=3,
        batch_size=16, workers=1, device="cpu", oneply=False,
        pw_weight=2.0, use_mse=False, seed=29, log_every=1,
        save_path=None, save_every=0, warmup_cycles=0, c_collect=False,
    )
    torch.manual_seed(100)
    m_def = {}
    TP.train(net_default, **common, metrics_out=m_def)

    torch.manual_seed(100)
    m_noleak = {}
    TP.train(net_noleak, **common, metrics_out=m_noleak, collect_batch_losses=False)

    assert "batch_losses" in m_def and len(m_def["batch_losses"]) > 0
    assert "batch_losses" not in m_noleak
    assert len(m_noleak["per_output"]) == len(m_def["per_output"]) == 2
    for p1, p2 in zip(net_default.parameters(), net_noleak.parameters()):
        assert torch.equal(p1, p2)


# ── 4. Master PyTorch thread policy ─────────────────────────────────────────


def test_resolve_and_configure_master_torch_threads():
    expected_cpu = min(4, os.cpu_count() or 1)
    assert resolve_master_torch_threads("cpu", pipeline_collect=False, workers=1) == expected_cpu
    assert resolve_master_torch_threads("cpu", pipeline_collect=False, workers=8) == expected_cpu
    assert resolve_master_torch_threads("cpu", pipeline_collect=True, workers=1) == expected_cpu
    assert resolve_master_torch_threads("cpu", pipeline_collect=True, workers=4) == 1
    assert resolve_master_torch_threads("mlx", pipeline_collect=False, workers=1) == 1
    assert resolve_master_torch_threads("cuda", pipeline_collect=False, workers=1) == 1
    assert resolve_master_torch_threads("cuda:0", pipeline_collect=False, workers=1) == 1
    assert resolve_master_torch_threads("mps", pipeline_collect=False, workers=1) == 1

    orig = torch.get_num_threads()
    try:
        assert configure_master_torch_threads("mlx") == 1
        assert torch.get_num_threads() == 1
        assert configure_master_torch_threads("cpu", pipeline_collect=False, workers=4) == expected_cpu
        assert torch.get_num_threads() == expected_cpu
    finally:
        torch.set_num_threads(orig)


def test_importing_train_scripts_does_not_clobber_torch_threads():
    """Importing train_batch / train_prob5 / train_online must not
    unconditionally force torch.set_num_threads(1) at module import time."""
    code = (
        "import torch; "
        "torch.set_num_threads(3); "
        "import train_batch, train_prob5, train_online; "
        "assert torch.get_num_threads() == 3, torch.get_num_threads()"
    )
    r = subprocess.run(
        [sys.executable, "-c", code],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, r.stdout + r.stderr
