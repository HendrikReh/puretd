"""Parity and end-to-end tests for Apple Silicon Phase 1 + Phase 2 optimizations:
  - Phase 2A: in-process dynamic-chunked threaded C collector (`threaded_collect.py`)
  - Phase 2B: compiled MLX GPU master trainers (`mlx_trainer.py`, `--device mlx`)
"""

import os
import random
import subprocess
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import export_weights
from puretd.training import threaded_collect
import train_prob5 as TP
from c_api import puretd_py as P
from model import ProbNetwork, TDNetwork
from modes import CubefulMoneyMode, DMPMode
from td_agent import TDAgent, td_mse_loss
from trainer import Trainer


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
_NEON_OK = os.path.isfile(P.lib_path("neon"))


@pytest.mark.skipif(not _NEON_OK, reason="libpuretd_neon.so not built")
def test_threaded_collector_deterministic_and_exact_per_chunk(tmp_path):
    """ThreadedCollector produces bit-exact encodings/targets matching
    sequential Engine.collect on each chunk's (n_eps, seed)."""
    torch.manual_seed(0)
    net = TDNetwork(
        hidden_sizes=[32, 16],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    bin_path = str(tmp_path / "m.bin")
    export_weights.export_live(net, bin_path)

    tc = threaded_collect.ThreadedCollector(workers=4, backend="neon")
    try:
        h1 = tc.submit_round(
            bin_path, 25, random.Random(123),
            oneply=False, jacoby=True, max_plies=1500, chunk_eps=6,
        )
        enc1, tgt1, disc1, rows1 = h1.get()

        h2 = tc.submit_round(
            bin_path, 25, random.Random(123),
            oneply=False, jacoby=True, max_plies=1500, chunk_eps=6,
        )
        enc2, tgt2, disc2, rows2 = h2.get()
    finally:
        tc.close()

    assert disc1 == disc2
    assert rows1 == rows2
    assert np.array_equal(np.concatenate(enc1), np.concatenate(enc2))
    assert np.array_equal(np.concatenate(tgt1), np.concatenate(tgt2))

    # Compare chunk-by-chunk against a single Engine with the exact same seeds.
    chunks = threaded_collect.split_chunks(25, 6)
    assert len(h1.seeds) == len(chunks)
    eng = P.Engine(bin_path, "neon")
    try:
        ref_encs, ref_tgts, ref_disc = [], [], 0
        for n_eps, seed in zip(chunks, h1.seeds):
            e, t, d = eng.collect(None, seed, n_eps, oneply=False, jacoby=True)
            if len(e):
                ref_encs.append(e)
                ref_tgts.append(t)
            ref_disc += d
    finally:
        eng.close()

    assert disc1 == ref_disc
    assert np.array_equal(np.concatenate(enc1), np.concatenate(ref_encs))
    assert np.array_equal(np.concatenate(tgt1), np.concatenate(ref_tgts))


@pytest.mark.skipif(not _NEON_OK, reason="libpuretd_neon.so not built")
def test_trainer_and_prob5_threaded_pipelined_end_to_end(monkeypatch, tmp_path):
    """Both Trainer.train and train_prob5.train run cleanly with threaded C
    collection + pipelining and record transport='threads'."""
    monkeypatch.setenv("BG_COLLECT_THREADS", "1")
    monkeypatch.delenv("BG_COLLECT_SHM", raising=False)

    torch.manual_seed(7)
    td_net = TDNetwork(
        hidden_sizes=[32, 16],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    agent = TDAgent(td_net, device="cpu")
    tr = Trainer(agent, lr=1e-4)
    td_metrics = {}
    tr.train(
        CubefulMoneyMode(jacoby=True),
        num_episodes=32,
        episodes_per_round=16,
        batch_size=64,
        workers=4,
        seed=5,
        log_every=0,
        pipeline_collect=True,
        c_collect=True,
        c_collect_backend="neon",
        metrics_out=td_metrics,
    )
    assert td_metrics["c_collect_transport"] == "threads"
    assert len(td_metrics["round_sizes"]) == 2

    torch.manual_seed(8)
    p5_net = ProbNetwork(hidden_sizes=[32, 16])
    p5_metrics = {}
    TP.train(
        p5_net,
        num_episodes=32,
        lr=1e-4,
        end_lr=5e-5,
        episodes_per_round=16,
        batch_size=64,
        workers=4,
        device="cpu",
        oneply=False,
        pw_weight=2.0,
        use_mse=False,
        seed=5,
        log_every=0,
        save_path=None,
        save_every=0,
        warmup_cycles=1,
        pipeline_collect=True,
        c_collect=True,
        c_collect_backend="neon",
        metrics_out=p5_metrics,
    )
    assert p5_metrics["c_collect_transport"] == "threads"
    assert len(p5_metrics["per_output"]) == 2


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable")
@pytest.mark.parametrize("output_mode", ["equity", "probability"])
@pytest.mark.parametrize("opt_kind", ["adam", "sgd"])
def test_mlx_td_trainer_matches_pytorch(output_mode, opt_kind):
    """MlxTDTrainer matches PyTorch Trainer weights and batch losses within
    fp32 tolerance (including partial tail batch, grad_clip, and LR change)."""
    from puretd.training.mlx_trainer import MlxTDTrainer

    torch.manual_seed(42)
    in_size = 200 if output_mode == "equity" else 196
    enc_name = "cubeful_perspective196" if output_mode == "equity" else "perspective196"
    net_pt = TDNetwork(
        hidden_sizes=[64, 32],
        input_size=in_size,
        activation="relu",
        encoder_name=enc_name,
        output_mode=output_mode,
    )
    net_mx = TDNetwork(
        hidden_sizes=[64, 32],
        input_size=in_size,
        activation="relu",
        encoder_name=enc_name,
        output_mode=output_mode,
    )
    net_mx.load_state_dict(net_pt.state_dict())

    opt_cls = torch.optim.Adam if opt_kind == "adam" else torch.optim.SGD
    opt_kw = {"momentum": 0.9} if opt_kind == "sgd" else {}
    grad_clip = 1.0 if opt_kind == "adam" else None

    opt_pt = opt_cls(net_pt.parameters(), lr=1e-3, **opt_kw)
    mx_tr = MlxTDTrainer(
        net_mx, lr=1e-3, optimizer_cls=opt_cls,
        optimizer_kwargs=opt_kw, grad_clip=grad_clip,
    )

    rng = np.random.default_rng(123)
    # 700 rows with batch_size=64 -> 10 full batches + 1 partial tail batch (60)
    x = rng.standard_normal((700, in_size)).astype(np.float32)
    y = (rng.standard_normal(700) if output_mode == "equity"
         else rng.random(700)).astype(np.float32)

    for round_i, cur_lr in enumerate((1e-3, 5e-4)):
        for pg in opt_pt.param_groups:
            pg["lr"] = cur_lr
        mx_tr.set_lr(cur_lr)
        perm = rng.permutation(len(x))

        pt_losses = []
        for s in range(0, len(x), 64):
            idx = perm[s:s + 64]
            xb = torch.from_numpy(x[idx])
            yb = torch.from_numpy(y[idx])
            loss = td_mse_loss(net_pt(xb), yb)
            opt_pt.zero_grad()
            loss.backward()
            if grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(net_pt.parameters(), grad_clip)
            opt_pt.step()
            pt_losses.append(loss.item())

        mx_losses = mx_tr.train_epoch(x, y, perm, batch_size=64)
        mx_tr.sync_to_torch(net_mx)

        assert len(mx_losses) == len(pt_losses)
        max_loss_diff = max(abs(a - b) for a, b in zip(pt_losses, mx_losses))
        assert max_loss_diff < 2e-5, f"round {round_i} loss diff {max_loss_diff}"

    max_w_diff = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(net_pt.parameters(), net_mx.parameters())
    )
    assert max_w_diff < 5e-5, f"max weight diff {max_w_diff}"


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable")
@pytest.mark.parametrize("raw_logits,use_mse", [
    (False, False),
    (True, False),
    (False, True),
])
def test_mlx_prob5_trainer_matches_pytorch(raw_logits, use_mse):
    """MlxProb5Trainer matches PyTorch train_prob5 weights, losses, and
    per-output losses across BCE, BCEWithLogits, and MSE."""
    from puretd.training.mlx_trainer import MlxProb5Trainer

    torch.manual_seed(99)
    net_pt = ProbNetwork(hidden_sizes=[64, 32], raw_logits=raw_logits)
    net_mx = ProbNetwork(hidden_sizes=[64, 32], raw_logits=raw_logits)
    net_mx.load_state_dict(net_pt.state_dict())

    opt_pt = torch.optim.Adam(net_pt.parameters(), lr=1e-3)
    w = torch.tensor([2.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    loss_fn_pt = TP._make_loss_fn(raw_logits, use_mse, w)
    mx_tr = MlxProb5Trainer(net_mx, lr=1e-3, pw_weight=2.0, use_mse=use_mse)

    rng = np.random.default_rng(77)
    x = rng.standard_normal((550, 196)).astype(np.float32)
    y = rng.random((550, 5)).astype(np.float32)
    perm = rng.permutation(len(x))

    pt_losses = []
    pt_per_sum = torch.zeros(5)
    for s in range(0, len(x), 64):
        idx = perm[s:s + 64]
        loss, per_out = TP._train_step(
            net_pt, opt_pt, loss_fn_pt,
            torch.from_numpy(x[idx]), torch.from_numpy(y[idx]),
        )
        pt_losses.append(loss.item())
        pt_per_sum += per_out
    pt_per_avg = (pt_per_sum / len(pt_losses)).numpy()

    mx_losses, mx_per_avg = mx_tr.train_round(x, y, perm, batch_size=64)
    mx_tr.sync_to_torch(net_mx)

    assert max(abs(a - b) for a, b in zip(pt_losses, mx_losses)) < 2e-5
    assert float(np.max(np.abs(pt_per_avg - mx_per_avg))) < 2e-5
    max_w_diff = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(net_pt.parameters(), net_mx.parameters())
    )
    assert max_w_diff < 5e-5, f"max weight diff {max_w_diff}"


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable")
def test_mlx_prob5_saturated_logits_stay_finite():
    """MlxProb5Trainer and MlxDistillTrainer stay finite when trained ProbNetwork
    weights emit saturated logits (|z| > 1000, sigmoid(z) == 0 or 1 in float32)."""
    from puretd.training.mlx_trainer import MlxDistillTrainer, MlxProb5Trainer

    torch.manual_seed(7)
    net = ProbNetwork(hidden_sizes=[32, 16], raw_logits=False)
    with torch.no_grad():
        net.head.bias.copy_(torch.tensor([1200.0, -1200.0, 0.0, 800.0, -1400.0]))

    rng = np.random.default_rng(123)
    x = rng.standard_normal((128, 196)).astype(np.float32)
    y = rng.random((128, 5)).astype(np.float32)
    y[0] = np.array([1.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    y[1] = np.array([0.0, 0.0, 0.0, 1.0, 1.0], dtype=np.float32)
    perm = np.arange(len(x), dtype=np.int64)

    tr = MlxProb5Trainer(net, lr=1e-4, pw_weight=1.0, use_mse=False, grad_clip=1.0)
    losses, per_out = tr.train_round(x, y, perm, batch_size=32)
    assert np.all(np.isfinite(losses)), f"non-finite MlxProb5Trainer losses: {losses}"
    assert np.all(np.isfinite(per_out)), f"non-finite per_out: {per_out}"
    mw = tr.export_weights_memory()
    assert all(np.isfinite(w).all() and np.isfinite(b).all() for w, b, _ in mw.layers)

    net_d = ProbNetwork(hidden_sizes=[32, 16], raw_logits=False)
    with torch.no_grad():
        net_d.head.bias.copy_(torch.tensor([1200.0, -1200.0, 0.0, 800.0, -1400.0]))
    dtr = MlxDistillTrainer(
        net_d, lr=1e-4, end_lr=1e-5, total_steps=4, grad_clip=1.0
    )
    loss_d = dtr.train_epoch(x, y, None, perm, batch_size=32)
    val_loss_d, val_ae_d = dtr.evaluate(x, y, None, chunk_size=32)
    assert np.isfinite(loss_d) and np.isfinite(val_loss_d) and np.isfinite(val_ae_d)
    dtr.sync_to_torch(net_d)
    assert all(torch.isfinite(p).all() for p in net_d.parameters())


@pytest.mark.skipif(not (_HAS_MLX and _NEON_OK), reason="needs MLX Metal + neon backend")
def test_cli_mlx_end_to_end_checkpoints(tmp_path):
    """CLI smoke test: train_batch.py and train_prob5.py with --device mlx,
    threaded neon C collection, and --pipeline-collect save valid checkpoints."""
    td_save = tmp_path / "td_mlx.pt"
    r1 = subprocess.run(
        [
            sys.executable, "train_batch.py",
            "--game-mode", "cubeful-money",
            "--hidden", "32,16",
            "--num-episodes", "40",
            "--episodes-per-round", "20",
            "--batch-size", "64",
            "--workers", "4",
            "--device", "mlx",
            "--pipeline-collect",
            "--lr", "1e-4",
            "--end-lr", "5e-5",
            "--seed", "11",
            "--save", str(td_save),
        ],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r1.returncode == 0, r1.stdout + r1.stderr
    assert "MLX GPU master: ON" in r1.stdout
    assert "in-process thread pool" in r1.stdout
    loaded_td = TDNetwork.load(str(td_save))
    assert loaded_td.hidden_sizes == [32, 16]

    p5_save = tmp_path / "p5_mlx.pt"
    r2 = subprocess.run(
        [
            sys.executable, "train_prob5.py",
            "--hidden", "32,16",
            "--num-episodes", "40",
            "--episodes-per-round", "20",
            "--batch-size", "64",
            "--workers", "4",
            "--device", "mlx",
            "--pipeline-collect",
            "--lr", "1e-4",
            "--end-lr", "5e-5",
            "--seed", "11",
            "--save", str(p5_save),
        ],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert "MLX GPU master: ON" in r2.stdout
    assert "in-process thread pool" in r2.stdout
    loaded_p5 = ProbNetwork.load(str(p5_save))
    assert loaded_p5.hidden_sizes == [32, 16]
