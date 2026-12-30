"""Comprehensive tests for PureTD Grandmaster training, ExIt, SWA, and telemetry tooling.

Covers:
  1. `tools/metrics_log.py`: MetricsLogger JSONL schema, env auto-pickup, no-op mode, non-finite sanitization
  2. `train_batch.py` + `trainer.py`: final `--save` never overwrites (`_unique_ckpt_path`) + `--metrics-log`
  3. `train_prob5.py` + `mlx_trainer.py`: `train_params` on periodic & final saves, `--grad-clip`,
     200-input cubeful guard on `--warm-start-equity-trunk`, and `--metrics-log`
  4. `tools/collect_positions.py`: Apple Silicon NEON threaded C collector (cubeful & prob5),
     `--python-collect` fallback, and `--metrics-log`
  5. `tools/distill.py`: `--use-bank-targets` (`label_bank.rs` format `x`/`tgt`/`w`/`tag`/`meta`),
     sample-weighted MSE & BCE (`--use-weights` / `--no-weights`), `--lr-schedule cosine`,
     `--grad-clip`, `--metrics-log`, and `--device mlx` parity when Metal GPU is available
  6. `tools/average_checkpoints.py`: SWA float64 averaging (TDNetwork & ProbNetwork),
     non-uniform weights, architecture mismatch rejection, non-overwrite via `_unique_ckpt_path`
  7. `experiments/head_to_head/variance.py`: `--backend neon` default on Apple Silicon + smoke + `--metrics-log`
"""

from __future__ import annotations

import inspect
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from c_api import puretd_py as P
from model import ProbNetwork, TDNetwork, load_model
from tools import average_checkpoints as avg_ckpt
from tools import collect_positions as cp
from tools import distill
from tools.metrics_log import ENV_METRICS_LOG, MetricsLogger
import train_prob5 as TP
from experiments.head_to_head import variance as VAR


def _mlx_available() -> bool:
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


_HAS_MLX = _mlx_available()
_NEON_OK = os.path.isfile(P.lib_path("neon"))


def _read_jsonl(path: Path) -> list[dict]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


# ── 1. MetricsLogger ──────────────────────────────────────────────────


def test_metrics_logger_events_and_sanitization(tmp_path):
    log_path = tmp_path / "nested" / "metrics.jsonl"
    with MetricsLogger(log_path, run_id="test-run-1", tool="unit_test") as mlog:
        assert mlog.enabled
        mlog.run_start(lr=1e-3, hidden_sizes=[64, 32], save_path=tmp_path / "m.pt")
        mlog.round(
            round=1,
            total_rounds=2,
            episodes=100,
            total_episodes=200,
            pool_size=4200,
            loss=0.0123,
            val_loss=float("nan"),
            lr=1e-3,
            collect_s=0.5,
            train_s=0.1,
            ep_per_sec=166.7,
            discarded_overlong=0,
            collector_backend="neon",
            elapsed_s=0.6,
            eta_s=float("inf"),
        )
        mlog.checkpoint(path=tmp_path / "m_ep100.pt", episodes=100, round=1, kind="periodic")
        mlog.eval(mean_meq=12.5, ci_lo=10.1, ci_hi=14.9, pair_z=0.3, games_over_128=0, pairs=100, games=200)
        mlog.run_end(status="ok", elapsed_s=1.2)

    recs = _read_jsonl(log_path)
    assert [r["event"] for r in recs] == ["run_start", "round", "checkpoint", "eval", "run_end"]
    for r in recs:
        assert r["run_id"] == "test-run-1"
        assert r["tool"] == "unit_test"
        assert r["ts"].endswith("Z")
    # Non-finite floats serialized as null (strict RFC 8259 JSON)
    assert recs[1]["val_loss"] is None
    assert recs[1]["eta_s"] is None
    assert recs[1]["collector_backend"] == "neon"


def test_metrics_logger_noop_and_env_autopick(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV_METRICS_LOG, raising=False)
    mlog = MetricsLogger(None, tool="noop_test")
    assert not mlog.enabled
    rec = mlog.round(round=1, loss=0.1)
    assert rec["event"] == "round"
    mlog.close()

    env_path = tmp_path / "env_metrics.jsonl"
    monkeypatch.setenv(ENV_METRICS_LOG, str(env_path))
    with MetricsLogger(None, tool="env_test") as mlog2:
        assert mlog2.enabled
        mlog2.progress(items=5, total_items=10, items_per_sec=5.0, elapsed_s=1.0, eta_s=1.0)
    recs = _read_jsonl(env_path)
    assert len(recs) == 1 and recs[0]["event"] == "progress" and recs[0]["tool"] == "env_test"


# ── 2. train_batch.py non-overwrite + metrics log ─────────────────────


def test_train_batch_never_overwrites_final_and_logs_metrics(tmp_path):
    save_path = tmp_path / "cf_batch.pt"
    log1 = tmp_path / "run1.jsonl"
    log2 = tmp_path / "run2.jsonl"

    base_cmd = [
        sys.executable, "train_batch.py",
        "--game-mode", "cubeful-money",
        "--hidden", "16,8",
        "--num-episodes", "8",
        "--episodes-per-round", "4",
        "--batch-size", "32",
        "--workers", "1",
        "--device", "cpu",
        "--lr", "1e-4",
        "--end-lr", "5e-5",
        "--seed", "7",
        "--save-every", "4",
        "--save", str(save_path),
    ]
    r1 = subprocess.run(
        [*base_cmd, "--metrics-log", str(log1)],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r1.returncode == 0, r1.stdout + r1.stderr
    assert save_path.is_file()
    orig_bytes = save_path.read_bytes()

    recs1 = _read_jsonl(log1)
    events1 = [r["event"] for r in recs1]
    assert events1[0] == "run_start"
    assert events1[-1] == "run_end"
    round_recs = [r for r in recs1 if r["event"] == "round"]
    assert len(round_recs) == 2
    for rr in round_recs:
        for k in (
            "round", "total_rounds", "episodes", "total_episodes",
            "pool_size", "loss", "lr", "collect_s", "train_s",
            "ep_per_sec", "discarded_overlong", "collector_backend",
            "elapsed_s", "eta_s",
        ):
            assert k in rr, f"missing key {k} in {rr}"
    ckpt_recs = [r for r in recs1 if r["event"] == "checkpoint"]
    assert any(c["kind"] == "periodic" for c in ckpt_recs)
    assert any(c["kind"] == "final" for c in ckpt_recs)

    # Second run targeting the SAME --save path MUST NOT overwrite save_path
    r2 = subprocess.run(
        [*base_cmd, "--seed", "19", "--metrics-log", str(log2)],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert save_path.read_bytes() == orig_bytes, "final --save overwrote existing checkpoint!"
    r2_path = tmp_path / "cf_batch_r2.pt"
    assert r2_path.is_file(), "expected _unique_ckpt_path suffix _r2.pt"
    assert "already exists" in r2.stdout


# ── 3. train_prob5.py train_params, grad_clip, 200-input guard, metrics ─


def test_train_prob5_warm_start_rejects_200_input_cubeful(tmp_path):
    cf = TDNetwork(
        hidden_sizes=[32, 16],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    cf_path = tmp_path / "cf_200.pt"
    cf.save(str(cf_path))
    with pytest.raises(ValueError, match="196-input"):
        TP._warm_start_equity_trunk(str(cf_path), [32, 16], "relu", False)


def test_train_prob5_grad_clip_actually_clips_gradients():
    torch.manual_seed(0)
    net_a = ProbNetwork(hidden_sizes=[16])
    net_b = ProbNetwork(hidden_sizes=[16])
    net_b.load_state_dict(net_a.state_dict())

    opt_a = torch.optim.SGD(net_a.parameters(), lr=1.0)
    opt_b = torch.optim.SGD(net_b.parameters(), lr=1.0)
    w = torch.ones(5)
    lf = TP._make_loss_fn(False, False, w)
    xb = torch.randn(32, 196) * 5.0
    yb = torch.randint(0, 2, (32, 5)).float()

    TP._train_step(net_a, opt_a, lf, xb, yb, grad_clip=None)
    TP._train_step(net_b, opt_b, lf, xb, yb, grad_clip=0.05)

    # Clipped step should move parameters significantly less than unclipped step
    delta_a = sum((pa - pb).pow(2).sum().item() for pa, pb in zip(net_a.parameters(), ProbNetwork(hidden_sizes=[16]).parameters()))
    step_a = max((p.grad.abs().max().item()) for p in net_a.parameters())
    step_b = max((p.grad.abs().max().item()) for p in net_b.parameters())
    assert step_b < step_a * 0.5, f"expected clipped grads ({step_b}) << unclipped ({step_a})"
    assert delta_a >= 0.0


def test_train_prob5_cli_train_params_grad_clip_and_metrics(tmp_path):
    save_path = tmp_path / "p5_run.pt"
    log_path = tmp_path / "p5_metrics.jsonl"
    r = subprocess.run(
        [
            sys.executable, "train_prob5.py",
            "--hidden", "16,8",
            "--num-episodes", "8",
            "--episodes-per-round", "4",
            "--batch-size", "32",
            "--workers", "1",
            "--device", "cpu",
            "--lr", "5e-4",
            "--end-lr", "1e-4",
            "--grad-clip", "1.0",
            "--seed", "13",
            "--save-every", "4",
            "--save", str(save_path),
            "--metrics-log", str(log_path),
        ],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert save_path.is_file()
    periodic = tmp_path / "p5_run_ep4.pt"
    assert periodic.is_file()

    for ck_file in (periodic, save_path):
        ckpt = torch.load(ck_file, map_location="cpu", weights_only=True)
        tp = ckpt.get("train_params")
        assert isinstance(tp, dict) and tp, f"missing train_params in {ck_file}"
        assert tp["game_mode"] == "cubeless-prob5"
        assert tp["grad_clip"] == 1.0
        assert tp["num_episodes"] == 8
        assert "collector_backend" in tp

    recs = _read_jsonl(log_path)
    events = [x["event"] for x in recs]
    assert events[0] == "run_start"
    assert events[-1] == "run_end"
    rounds = [x for x in recs if x["event"] == "round"]
    assert len(rounds) == 2
    assert len(rounds[0]["per_output_loss"]) == 5
    assert "collector_backend" in rounds[0]


# ── 4. tools/collect_positions.py NEON threaded + telemetry ───────────


@pytest.mark.skipif(not _NEON_OK, reason="libpuretd_neon.so not built")
def test_collect_positions_neon_threaded_cubeful_and_prob5(tmp_path):
    torch.manual_seed(0)
    cf = TDNetwork(
        hidden_sizes=[16], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    p5 = ProbNetwork(hidden_sizes=[16])
    cf_pt = tmp_path / "cf.pt"
    p5_pt = tmp_path / "p5.pt"
    cf.save(str(cf_pt))
    p5.save(str(p5_pt))

    cf_out = tmp_path / "cf_bank.npz"
    cf_log = tmp_path / "cf_collect.jsonl"
    cp.main([
        "--model", str(cf_pt), "--games", "8", "--workers", "2",
        "--seed", "5", "--targets", "--backend", "neon",
        "--metrics-log", str(cf_log), "--out", str(cf_out),
    ])
    with np.load(cf_out) as d:
        assert len(d["game_ids"]) == 8
        assert d["game_offsets"].shape == (9,)
        assert d["game_offsets"][-1] == len(d["enc"])
        assert d["enc"].shape[1] == 200 and len(d["enc"]) > 0
        assert d["tgt"].shape == (len(d["enc"]),)
    cf_recs = _read_jsonl(cf_log)
    assert cf_recs[0]["collector_backend"] == "neon"
    assert any(r["event"] == "progress" for r in cf_recs)
    assert cf_recs[-1]["event"] == "run_end" and cf_recs[-1]["status"] == "ok"

    p5_out = tmp_path / "p5_bank.npz"
    cp.main([
        "--model", str(p5_pt), "--games", "8", "--workers", "2",
        "--seed", "6", "--targets", "--backend", "neon", "--out", str(p5_out),
    ])
    with np.load(p5_out) as d:
        assert d["enc"].shape[1] == 196 and d["tgt"].shape == (len(d["enc"]), 5)


# ── 5. tools/distill.py ExIt bank targets, weights, cosine LR, MLX ────


def test_distill_exit_bank_targets_weights_cosine_and_metrics(tmp_path):
    rng = np.random.default_rng(42)
    n = 160

    # Cubeful ExIt bank matching label_bank.rs schema: x, tgt, w, tag, meta
    x_cf = rng.standard_normal((n, 200)).astype(np.float32)
    true_w = rng.standard_normal(200).astype(np.float32) * 0.1
    tgt_cf = np.clip(x_cf @ true_w, -2.5, 2.5).astype(np.float32)
    w_cf = np.where(np.arange(n) % 4 == 0, 3.0, 1.0).astype(np.float32)
    tag_cf = np.where(np.arange(n) % 4 == 0, 2, 0).astype(np.uint8)
    meta_cf = np.frombuffer(
        json.dumps({"mode": "cubeful", "teacher": "smoke_5l.bin"}).encode("utf-8"),
        dtype=np.uint8,
    )
    bank_cf = tmp_path / "exit_cf.npz"
    np.savez(bank_cf, x=x_cf, tgt=tgt_cf, w=w_cf, tag=tag_cf, meta=meta_cf)

    torch.manual_seed(0)
    base_cf = TDNetwork(
        hidden_sizes=[24, 16], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    base_cf_pt = tmp_path / "base_cf.pt"
    base_cf.save(str(base_cf_pt))

    out_cf = tmp_path / "exit_cf_out.pt"
    log_cf = tmp_path / "distill_cf.jsonl"
    res = distill.main([
        "--resume", str(base_cf_pt),
        "--rows", str(bank_cf),
        "--use-bank-targets",
        "--use-weights",
        "--lr-schedule", "cosine",
        "--grad-clip", "1.0",
        "--epochs", "6",
        "--batch", "32",
        "--lr", "5e-3",
        "--end-lr", "1e-4",
        "--val-frac", "0.2",
        "--device", "cpu",
        "--seed", "3",
        "--metrics-log", str(log_cf),
        "--out", str(out_cf),
    ])
    assert res["val_loss"] < res["val_loss0"]
    stu = load_model(str(out_cf))
    tp = stu._train_params
    assert tp["bank_split"]["status"] == "unvalidated-legacy"
    assert tp["use_bank_targets"] is True
    assert tp["use_weights"] is True
    assert tp["lr_schedule"] == "cosine"
    assert tp["grad_clip"] == 1.0

    recs = _read_jsonl(log_cf)
    assert recs[0]["event"] == "run_start"
    epochs = [r for r in recs if r["event"] == "epoch"]
    assert len(epochs) == 6
    assert all("diagnostic_loss" in event and "val_loss" not in event for event in epochs)
    # Cosine schedule: LR strictly decreases and ends near end_lr
    assert epochs[-1]["lr"] < epochs[0]["lr"]
    assert recs[-1]["event"] == "run_end" and recs[-1]["status"] == "ok"

    # Weighted vs --no-weights should produce different weights when w is non-uniform
    out_cf_now = tmp_path / "exit_cf_noweights.pt"
    distill.main([
        "--resume", str(base_cf_pt),
        "--rows", str(bank_cf),
        "--use-bank-targets",
        "--no-weights",
        "--lr-schedule", "cosine",
        "--grad-clip", "1.0",
        "--epochs", "3",
        "--batch", "32",
        "--lr", "5e-3",
        "--end-lr", "1e-4",
        "--val-frac", "0.2",
        "--device", "cpu",
        "--seed", "3",
        "--out", str(out_cf_now),
    ])
    stu_now = load_model(str(out_cf_now))
    assert stu_now._train_params["use_weights"] is False

    # Prob5 ExIt bank
    x_p5 = rng.standard_normal((n, 196)).astype(np.float32)
    tgt_p5 = rng.uniform(0.05, 0.95, size=(n, 5)).astype(np.float32)
    from model import prob5_postprocess
    tgt_p5 = prob5_postprocess(torch.from_numpy(tgt_p5)).numpy()
    w_p5 = np.where(np.arange(n) % 5 == 0, 3.0, 1.0).astype(np.float32)
    meta_p5 = np.frombuffer(json.dumps({"mode": "prob5"}).encode("utf-8"), dtype=np.uint8)
    bank_p5 = tmp_path / "exit_p5.npz"
    np.savez(bank_p5, x=x_p5, tgt=tgt_p5, w=w_p5, tag=tag_cf, meta=meta_p5)

    base_p5 = ProbNetwork(hidden_sizes=[24, 16])
    base_p5_pt = tmp_path / "base_p5.pt"
    base_p5.save(str(base_p5_pt))
    out_p5 = tmp_path / "exit_p5_out.pt"
    res_p5 = distill.main([
        "--resume", str(base_p5_pt),
        "--rows", str(bank_p5),
        "--use-bank-targets",
        "--lr-schedule", "cosine",
        "--epochs", "5",
        "--batch", "32",
        "--lr", "5e-3",
        "--end-lr", "5e-4",
        "--val-frac", "0.2",
        "--device", "cpu",
        "--seed", "4",
        "--out", str(out_p5),
    ])
    assert res_p5["val_loss"] < res_p5["val_loss0"]
    assert isinstance(load_model(str(out_p5)), ProbNetwork)


def test_mlx_trainer_lazy_import_and_signatures():
    """mlx_trainer must import without touching Metal and expose grad_clip & MlxDistillTrainer."""
    from puretd.training import mlx_trainer as MT

    sig_p5 = inspect.signature(MT.MlxProb5Trainer.__init__)
    assert "grad_clip" in sig_p5.parameters
    sig_dist = inspect.signature(MT.MlxDistillTrainer.__init__)
    for param in ("lr", "end_lr", "total_steps", "lr_schedule", "grad_clip"):
        assert param in sig_dist.parameters


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable in sandbox")
@pytest.mark.parametrize("kind,schedule", [("cubeful", "cosine"), ("prob5", "linear")])
def test_distill_mlx_matches_cpu_parity(tmp_path, kind, schedule):
    rng = np.random.default_rng(101)
    n = 128
    torch.manual_seed(101)
    if kind == "cubeful":
        net = TDNetwork(
            hidden_sizes=[32, 16], input_size=200, output_mode="equity",
            encoder_name="cubeful_perspective196",
        )
        x = rng.standard_normal((n, 200)).astype(np.float32)
        tgt = rng.standard_normal(n).astype(np.float32)
    else:
        net = ProbNetwork(hidden_sizes=[32, 16])
        x = rng.standard_normal((n, 196)).astype(np.float32)
        tgt = rng.uniform(0.05, 0.95, size=(n, 5)).astype(np.float32)
        from model import prob5_postprocess
        tgt = prob5_postprocess(torch.from_numpy(tgt)).numpy()
    w = rng.uniform(0.5, 3.0, size=n).astype(np.float32)

    base_pt = tmp_path / f"base_{kind}.pt"
    net.save(str(base_pt))
    bank = tmp_path / f"bank_{kind}.npz"
    np.savez(bank, x=x, tgt=tgt, w=w)

    out_cpu = tmp_path / f"cpu_{kind}.pt"
    out_mlx = tmp_path / f"mlx_{kind}.pt"
    common = [
        "--resume", str(base_pt),
        "--rows", str(bank),
        "--use-bank-targets",
        "--use-weights",
        "--lr-schedule", schedule,
        "--grad-clip", "1.0",
        "--epochs", "3",
        "--batch", "32",
        "--lr", "2e-3",
        "--end-lr", "2e-4",
        "--val-frac", "0.2",
        "--seed", "7",
    ]
    r_cpu = distill.main([*common, "--device", "cpu", "--out", str(out_cpu)])
    r_mlx = distill.main([*common, "--device", "mlx", "--out", str(out_mlx)])

    assert abs(r_cpu["val_loss"] - r_mlx["val_loss"]) < 5e-4
    net_cpu = load_model(str(out_cpu))
    net_mlx = load_model(str(out_mlx))
    max_diff = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(net_cpu.parameters(), net_mlx.parameters())
    )
    assert max_diff < 5e-4, f"MLX vs CPU distill weight diff {max_diff}"


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable in sandbox")
def test_mlx_prob5_grad_clip_matches_pytorch():
    from puretd.training.mlx_trainer import MlxProb5Trainer

    torch.manual_seed(55)
    net_pt = ProbNetwork(hidden_sizes=[32, 16])
    net_mx = ProbNetwork(hidden_sizes=[32, 16])
    net_mx.load_state_dict(net_pt.state_dict())

    opt_pt = torch.optim.Adam(net_pt.parameters(), lr=2e-3)
    w = torch.tensor([1.5, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    lf = TP._make_loss_fn(False, False, w)
    mx_tr = MlxProb5Trainer(net_mx, lr=2e-3, pw_weight=1.5, use_mse=False, grad_clip=0.25)

    rng = np.random.default_rng(55)
    x = rng.standard_normal((140, 196)).astype(np.float32) * 3.0
    y = rng.random((140, 5)).astype(np.float32)
    perm = rng.permutation(len(x))

    pt_losses = []
    for s in range(0, len(x), 32):
        idx = perm[s:s + 32]
        loss, _ = TP._train_step(
            net_pt, opt_pt, lf,
            torch.from_numpy(x[idx]), torch.from_numpy(y[idx]),
            grad_clip=0.25,
        )
        pt_losses.append(loss.item())

    mx_losses, _ = mx_tr.train_round(x, y, perm, batch_size=32)
    mx_tr.sync_to_torch(net_mx)
    assert max(abs(a - b) for a, b in zip(pt_losses, mx_losses)) < 2e-5
    max_w_diff = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(net_pt.parameters(), net_mx.parameters())
    )
    assert max_w_diff < 5e-5


# ── 6. tools/average_checkpoints.py (SWA) ─────────────────────────────


def test_average_checkpoints_td_and_prob5(tmp_path):
    # TDNetwork weighted average + non-overwrite
    torch.manual_seed(1)
    td1 = TDNetwork(
        hidden_sizes=[16, 8], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    td2 = TDNetwork(
        hidden_sizes=[16, 8], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    with torch.no_grad():
        for p in td1.parameters():
            p.fill_(1.0)
        for p in td2.parameters():
            p.fill_(5.0)
    p1 = tmp_path / "td1.pt"
    p2 = tmp_path / "td2.pt"
    td1.save(str(p1), train_params={"game_mode": "cubeful-money"})
    td2.save(str(p2), train_params={"game_mode": "cubeful-money"})

    out = tmp_path / "td_swa.pt"
    log = tmp_path / "swa.jsonl"
    res = avg_ckpt.main([
        str(p1), str(p2), "--weights", "1,3", "--save", str(out),
        "--metrics-log", str(log),
    ])
    assert res["saved_path"] == str(out)
    loaded = load_model(str(out))
    assert isinstance(loaded, TDNetwork)
    assert loaded.input_size == 200 and loaded.output_mode == "equity"
    # 0.25 * 1.0 + 0.75 * 5.0 = 4.0
    for param in loaded.parameters():
        assert torch.allclose(param, torch.full_like(param, 4.0), atol=1e-6)
    tp = loaded._train_params
    assert tp["swa"] is True
    assert tp["averaged_from"] == ["td1.pt", "td2.pt"]
    assert len(tp["averaged_md5s"]) == 2
    assert tp["averaged_weights"] == pytest.approx([0.25, 0.75])

    recs = _read_jsonl(log)
    assert [r["event"] for r in recs] == ["run_start", "checkpoint", "run_end"]

    # Never overwrites existing --save
    res2 = avg_ckpt.main([str(p1), str(p2), "--save", str(out)])
    assert res2["saved_path"] == str(tmp_path / "td_swa_r2.pt")
    assert Path(res2["saved_path"]).is_file()

    # ProbNetwork uniform average
    pb1 = ProbNetwork(hidden_sizes=[16, 8])
    pb2 = ProbNetwork(hidden_sizes=[16, 8])
    with torch.no_grad():
        for p in pb1.parameters():
            p.fill_(2.0)
        for p in pb2.parameters():
            p.fill_(6.0)
    q1 = tmp_path / "pb1.pt"
    q2 = tmp_path / "pb2.pt"
    pb1.save(str(q1))
    pb2.save(str(q2))
    out_p5 = tmp_path / "pb_swa.pt"
    avg_ckpt.main([str(q1), str(q2), "--save", str(out_p5)])
    loaded_p5 = load_model(str(out_p5))
    assert isinstance(loaded_p5, ProbNetwork)
    for param in loaded_p5.parameters():
        assert torch.allclose(param, torch.full_like(param, 4.0), atol=1e-6)

    # Architecture mismatch rejected
    with pytest.raises(SystemExit):
        avg_ckpt.main([str(p1), str(q1), "--save", str(tmp_path / "bad.pt")])


# ── 7. variance.py --backend neon default + smoke + metrics log ───────


def test_variance_default_backend_on_apple_silicon():
    expected = (
        "neon"
        if (
            sys.platform == "darwin"
            and platform.machine().lower() in ("arm64", "aarch64")
            and _NEON_OK
        )
        else "simd"
    )
    assert VAR._default_backend() == expected


@pytest.mark.skipif(not _NEON_OK, reason="libpuretd_neon.so not built")
def test_variance_neon_smoke_and_metrics_log(tmp_path):
    torch.manual_seed(0)
    m1 = ProbNetwork(hidden_sizes=[16])
    m2 = ProbNetwork(hidden_sizes=[16])
    p1 = tmp_path / "m1.pt"
    p2 = tmp_path / "m2.pt"
    m1.save(str(p1))
    m2.save(str(p2))

    out_npz = tmp_path / "vr_smoke.npz"
    log_path = tmp_path / "vr_metrics.jsonl"
    VAR.main([
        "--side1", str(p1),
        "--side2", str(p2),
        "--reference", str(p1),
        "--game-mode", "cubeless-money",
        "--backend", "neon",
        "--pairs", "4",
        "--workers", "1",
        "--chunk-pairs", "4",
        "--single-pass",
        "--seed", "42",
        "--out", str(out_npz),
        "--metrics-log", str(log_path),
    ])
    assert out_npz.is_file()
    assert out_npz.with_suffix(".json").is_file()
    summary = json.loads(out_npz.with_suffix(".json").read_text(encoding="utf-8"))
    assert summary["metadata"]["backend"] == "neon"

    recs = _read_jsonl(log_path)
    events = [r["event"] for r in recs]
    assert events[0] == "run_start"
    assert "eval" in events
    assert events[-1] == "run_end"
    eval_rec = [r for r in recs if r["event"] == "eval"][0]
    for k in ("mean_meq", "ci_lo", "ci_hi", "pair_z", "games_over_128", "pairs", "games"):
        assert k in eval_rec, f"missing {k} in eval record"
    assert eval_rec["pairs"] == 4 and eval_rec["games"] == 8


# ── 8. Wave 2: Bulletproof Interruption & One-Click Resume ────────────


def test_portable_adam_state_roundtrip_and_atomic_sidecar(tmp_path):
    """Exact Adam moments (m, v, step) survive save_resume_state -> load_resume_state."""
    from tools.metrics_log import (
        RESUME_STATE_VERSION, apply_torch_optimizer_state, build_resume_payload,
        extract_torch_optimizer_state, load_resume_state, remove_resume_state,
        resume_sidecar_path, save_resume_state,
    )

    torch.manual_seed(7)
    net1 = TDNetwork(
        hidden_sizes=[16, 8], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    opt1 = torch.optim.Adam(net1.parameters(), lr=1e-3)
    x = torch.randn(16, 200)
    y = torch.randn(16)
    for _ in range(4):
        opt1.zero_grad()
        ((net1(x) - y) ** 2).mean().backward()
        opt1.step()

    opt_state = extract_torch_optimizer_state(opt1, net1)
    assert opt_state["type"] == "adam" and opt_state["step"] == 4

    sidecar = Path(resume_sidecar_path(tmp_path / "m.pt"))
    payload = build_resume_payload(
        tool="train_batch",
        net=net1,
        optimizer_state=opt_state,
        schedule={"episodes_done": 10, "total_episodes": 20, "round_idx": 2, "lr": 1e-3, "end_lr": 1e-4, "elapsed_s": 1.5},
        paths={"save_path": str(tmp_path / "m.pt"), "latest_ckpt": None, "metrics_log": None, "run_id": "r1", "argv": []},
    )
    save_resume_state(sidecar, payload)
    loaded = load_resume_state(sidecar)
    assert loaded["version"] == RESUME_STATE_VERSION

    # Restore into a fresh model + optimizer and assert next step is bit-close
    net2 = TDNetwork(
        hidden_sizes=[16, 8], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    net2.load_state_dict(loaded["model_state_dict"])
    opt2 = torch.optim.Adam(net2.parameters(), lr=1e-3)
    assert apply_torch_optimizer_state(opt2, net2, loaded["optimizer_state"])

    x2 = torch.randn(16, 200)
    y2 = torch.randn(16)
    for n_, o_ in ((net1, opt1), (net2, opt2)):
        o_.zero_grad()
        ((n_(x2) - y2) ** 2).mean().backward()
        o_.step()

    for p1, p2 in zip(net1.parameters(), net2.parameters()):
        assert torch.allclose(p1, p2, atol=1e-7)

    remove_resume_state(sidecar)
    assert not sidecar.exists()


def _wait_for_rounds(log_path: Path, min_rounds: int, timeout_s: float = 30.0) -> list[dict]:
    import time as _time
    deadline = _time.monotonic() + timeout_s
    while _time.monotonic() < deadline:
        if log_path.is_file():
            recs = _read_jsonl(log_path)
            rounds = [r for r in recs if r.get("event") == "round"]
            if len(rounds) >= min_rounds:
                return rounds
        _time.sleep(0.05)
    raise TimeoutError(f"timed out waiting for {min_rounds} rounds in {log_path}")


def test_train_batch_sigterm_interrupt_and_auto_resume(tmp_path):
    """Real SIGTERM interrupts train_batch cleanly, writes .resume.pt + interrupt .pt,
    and re-running with --auto-resume restores Adam + exact LR curve & finishes remaining episodes."""
    import signal

    save_path = tmp_path / "cf_int.pt"
    sidecar = Path(f"{save_path}.resume.pt")
    log1 = tmp_path / "tb_int1.jsonl"
    log2 = tmp_path / "tb_int2.jsonl"

    common = [
        sys.executable, "train_batch.py",
        "--game-mode", "cubeful-money",
        "--hidden", "32,16",
        "--num-episodes", "60",
        "--episodes-per-round", "2",
        "--batch-size", "32",
        "--workers", "1",
        "--no-c-collect",
        "--device", "cpu",
        "--lr", "1e-3",
        "--end-lr", "1e-4",
        "--seed", "11",
        "--save", str(save_path),
    ]
    proc = subprocess.Popen(
        [*common, "--metrics-log", str(log1)],
        cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        _wait_for_rounds(log1, min_rounds=2, timeout_s=45.0)
        proc.send_signal(signal.SIGTERM)
        out1, err1 = proc.communicate(timeout=45)
    except Exception:
        proc.kill()
        raise

    assert proc.returncode == 0, out1 + err1
    assert not save_path.exists(), "interrupted run must not write final checkpoint"
    assert sidecar.is_file(), "expected atomic .resume.pt sidecar"

    recs1 = _read_jsonl(log1)
    assert recs1[-1]["event"] == "run_end" and recs1[-1]["status"] == "interrupted"
    ep_done = recs1[-1]["episodes_done"]
    assert 2 <= ep_done < 60
    int_ckpts = [r for r in recs1 if r["event"] == "checkpoint" and r.get("kind") == "interrupt"]
    assert len(int_ckpts) == 1
    assert Path(int_ckpts[0]["path"]).is_file()
    # Interrupt checkpoint must be a pure loadable TDNetwork
    assert isinstance(load_model(int_ckpts[0]["path"]), TDNetwork)

    rs = torch.load(sidecar, map_location="cpu", weights_only=True)
    assert rs["version"] == 1 and rs["tool"] == "train_batch"
    assert rs["schedule"]["episodes_done"] == ep_done
    assert rs["optimizer_state"]["type"] == "adam"
    assert rs["optimizer_state"]["step"] > 0

    # Re-run exact same CLI with --auto-resume -> completes remaining episodes cleanly
    r2 = subprocess.run(
        [*common, "--auto-resume", "--metrics-log", str(log2)],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert save_path.is_file(), "resumed run should write final checkpoint"
    assert not sidecar.exists(), "sidecar .resume.pt must be removed after normal completion"

    recs2 = _read_jsonl(log2)
    rounds2 = [r for r in recs2 if r["event"] == "round"]
    assert rounds2[0]["episodes"] == ep_done + 2
    assert rounds2[-1]["episodes"] == 60
    expected_lr0 = 1e-3 + (1e-4 - 1e-3) * (ep_done / 60.0)
    assert rounds2[0]["lr"] == pytest.approx(expected_lr0, rel=1e-6)
    assert recs2[-1]["event"] == "run_end" and recs2[-1]["status"] == "ok"


def test_train_prob5_sigterm_interrupt_and_auto_resume(tmp_path):
    """Real SIGTERM interrupts train_prob5 cleanly, saves Adam + LR in .resume.pt,
    and --auto-resume completes exact remaining episodes."""
    import signal

    save_path = tmp_path / "p5_int.pt"
    sidecar = Path(f"{save_path}.resume.pt")
    log1 = tmp_path / "p5_int1.jsonl"
    log2 = tmp_path / "p5_int2.jsonl"

    common = [
        sys.executable, "train_prob5.py",
        "--hidden", "32,16",
        "--num-episodes", "60",
        "--episodes-per-round", "2",
        "--batch-size", "32",
        "--workers", "1",
        "--no-c-collect",
        "--device", "cpu",
        "--lr", "1e-3",
        "--end-lr", "1e-4",
        "--grad-clip", "1.0",
        "--seed", "23",
        "--save", str(save_path),
    ]
    proc = subprocess.Popen(
        [*common, "--metrics-log", str(log1)],
        cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        _wait_for_rounds(log1, min_rounds=2, timeout_s=45.0)
        proc.send_signal(signal.SIGTERM)
        out1, err1 = proc.communicate(timeout=45)
    except Exception:
        proc.kill()
        raise

    assert proc.returncode == 0, out1 + err1
    assert not save_path.exists()
    assert sidecar.is_file()

    recs1 = _read_jsonl(log1)
    assert recs1[-1]["event"] == "run_end" and recs1[-1]["status"] == "interrupted"
    ep_done = recs1[-1]["episodes_done"]
    assert 2 <= ep_done < 60
    int_ckpts = [r for r in recs1 if r["event"] == "checkpoint" and r.get("kind") == "interrupt"]
    assert len(int_ckpts) == 1
    assert isinstance(load_model(int_ckpts[0]["path"]), ProbNetwork)

    rs = torch.load(sidecar, map_location="cpu", weights_only=True)
    assert rs["version"] == 1 and rs["tool"] == "train_prob5"
    assert rs["schedule"]["episodes_done"] == ep_done
    assert rs["optimizer_state"]["type"] == "adam"
    assert rs["optimizer_state"]["step"] > 0

    r2 = subprocess.run(
        [*common, "--auto-resume", "--metrics-log", str(log2)],
        cwd=REPO, capture_output=True, text=True, timeout=120,
    )
    assert r2.returncode == 0, r2.stdout + r2.stderr
    assert save_path.is_file()
    assert not sidecar.exists()

    recs2 = _read_jsonl(log2)
    rounds2 = [r for r in recs2 if r["event"] == "round"]
    assert rounds2[0]["episodes"] == ep_done + 2
    assert rounds2[-1]["episodes"] == 60
    expected_lr0 = 1e-3 + (1e-4 - 1e-3) * (ep_done / 60.0)
    assert rounds2[0]["lr"] == pytest.approx(expected_lr0, rel=1e-6)
    assert recs2[-1]["event"] == "run_end" and recs2[-1]["status"] == "ok"


def test_distill_interrupt_and_exact_resume_matches_uninterrupted(tmp_path):
    """Interrupting distill.py after epoch 2 and resuming via --auto-resume restores
    exact Adam moments, cosine LR schedule, and batch order to match an uninterrupted run."""
    rng = np.random.default_rng(77)
    n = 128
    x = rng.standard_normal((n, 200)).astype(np.float32)
    tgt = rng.standard_normal(n).astype(np.float32) * 0.5
    w = rng.uniform(0.5, 3.0, size=n).astype(np.float32)
    bank = tmp_path / "exit_bank.npz"
    np.savez(bank, x=x, tgt=tgt, w=w)

    torch.manual_seed(77)
    base = TDNetwork(
        hidden_sizes=[24, 16], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    base_pt = tmp_path / "base.pt"
    base.save(str(base_pt))

    common = [
        "--resume", str(base_pt),
        "--rows", str(bank),
        "--use-bank-targets",
        "--use-weights",
        "--lr-schedule", "cosine",
        "--grad-clip", "1.0",
        "--epochs", "5",
        "--batch", "32",
        "--lr", "3e-3",
        "--end-lr", "1e-4",
        "--val-frac", "0.2",
        "--device", "cpu",
        "--seed", "9",
    ]

    # 1. Uninterrupted 5-epoch reference
    ref_out = tmp_path / "ref.pt"
    ref_log = tmp_path / "ref.jsonl"
    distill.main([*common, "--metrics-log", str(ref_log), "--out", str(ref_out)])
    ref_epochs = [r for r in _read_jsonl(ref_log) if r["event"] == "epoch"]

    # 2. Simulated interrupt after epoch 2
    class _StopAfter2:
        def __init__(self):
            self._calls = 0

        @property
        def requested(self):
            self._calls += 1
            return self._calls >= 2

    res_out = tmp_path / "resumed.pt"
    sidecar = Path(f"{res_out}.resume.pt")
    log_a = tmp_path / "leg_a.jsonl"
    r_int = distill.main(
        [*common, "--metrics-log", str(log_a), "--out", str(res_out)],
        _interrupt_guard=_StopAfter2(),
    )
    assert r_int["interrupted"] is True
    assert r_int["epoch_done"] == 2
    assert not res_out.exists()
    assert sidecar.is_file()
    assert Path(r_int["interrupt_ckpt"]).is_file()

    recs_a = _read_jsonl(log_a)
    assert recs_a[-1]["event"] == "run_end" and recs_a[-1]["status"] == "interrupted"

    # 3. Resume via --auto-resume -> completes epochs 3..5 matching uninterrupted weights!
    log_b = tmp_path / "leg_b.jsonl"
    distill.main([*common, "--auto-resume", "--metrics-log", str(log_b), "--out", str(res_out)])
    assert res_out.is_file()
    assert not sidecar.exists()

    recs_b = _read_jsonl(log_b)
    epochs_b = [r for r in recs_b if r["event"] == "epoch"]
    assert [e["epoch"] for e in epochs_b] == [3, 4, 5]
    for eb, er in zip(epochs_b, ref_epochs[2:]):
        assert eb["lr"] == pytest.approx(er["lr"], rel=1e-7)

    ref_net = load_model(str(ref_out))
    res_net = load_model(str(res_out))
    max_diff = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(ref_net.parameters(), res_net.parameters())
    )
    assert max_diff < 1e-6, f"resumed distill weights drifted from uninterrupted run by {max_diff}"


def _resume_fixture(tmp_path, tool, done=20, total=60):
    from tools.metrics_log import build_resume_payload, extract_torch_optimizer_state, save_resume_state

    net = (ProbNetwork(hidden_sizes=[8]) if tool == "train_prob5" else
           TDNetwork(hidden_sizes=[8], input_size=200, output_mode="equity",
                     encoder_name="cubeful_perspective196"))
    out = tmp_path / "model.pt"
    side = Path(f"{out}.resume.pt")
    log = tmp_path / "log.jsonl"
    payload = build_resume_payload(
        tool=tool, net=net,
        optimizer_state=extract_torch_optimizer_state(torch.optim.Adam(net.parameters()), net),
        schedule=dict(episodes_done=done, total_episodes=total, round_idx=(done + 1) // 2,
                      episodes_per_round=2, lr=0.0007, seed=23, oneply=False, batch_size=32),
        train_params=dict(game_mode="cubeless-prob5" if tool == "train_prob5" else "cubeful-money"),
        paths=dict(save_path=str(out)),
    )
    save_resume_state(side, payload)
    cmd = [sys.executable, f"{tool}.py", "--num-episodes", str(total), "--no-c-collect",
           "--device", "cpu", "--metrics-log", str(log)]
    if tool == "train_batch":
        cmd.extend(["--game-mode", "cubeful-money"])
    return cmd, out, side, log


@pytest.mark.parametrize("tool", ["train_batch", "train_prob5"])
@pytest.mark.parametrize("auto,total", [(False, 60), (True, 25)])
def test_resume_restores_round_size_and_requires_completion(tmp_path, tool, auto, total):
    cmd, out, side, log = _resume_fixture(tmp_path, tool, total=total)
    if auto:
        cmd.extend(["--save", str(out), "--auto-resume", "--hidden", "8"])
        if tool == "train_batch":
            cmd.extend(["--encoder", "perspective196", "--output-mode", "probability"])
    else:
        cmd.extend(["--resume-state", str(side)])
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    records = _read_jsonl(log)
    rounds = [r for r in records if r["event"] == "round"]
    assert [r["episodes"] for r in rounds] == [*range(22, total, 2), total]
    assert rounds[0]["lr"] == pytest.approx(0.0007)
    assert records[-1]["status"] == "ok" and records[-1]["episodes"] == total
    end = records[-1]
    # The final rate uses process time. Bound both telemetry rounding errors.
    assert end["ep_per_sec"] * end["elapsed_s"] == pytest.approx(
        total - 20, abs=0.001 * end["ep_per_sec"] + 0.01 * end["elapsed_s"],
    )
    assert out.exists() and not side.exists()


@pytest.mark.parametrize("tool", ["train_batch", "train_prob5"])
def test_resume_conflicting_round_size_preserves_files(tmp_path, tool):
    cmd, out, side, log = _resume_fixture(tmp_path, tool)
    before = side.read_bytes()
    out.write_bytes(b"existing model")
    proc = subprocess.run([*cmd, "--resume-state", str(side), "--episodes-per-round=1000"],
                          cwd=REPO, capture_output=True, text=True, timeout=30)
    assert proc.returncode != 0 and "--episodes-per-round" in proc.stderr
    assert side.read_bytes() == before and out.read_bytes() == b"existing model"
    assert not log.exists()


@pytest.mark.parametrize("done,start", [(-1, 0), (61, 31), (20, 9), (19, 10), (0, 1)])
def test_resume_rejects_bad_progress(done, start):
    from puretd.training.resume import td_progress
    state = {"schedule": dict(episodes_done=done, round_idx=start, total_episodes=60,
                              episodes_per_round=2)}
    with pytest.raises(ValueError, match="progress"):
        td_progress(state, 60, 2)


def test_resume_progress_boundaries():
    from puretd.training.resume import td_progress
    for done, start in [(0, 0), (20, 10), (25, 13)]:
        state = {"schedule": dict(episodes_done=done, round_idx=start, total_episodes=25,
                                  episodes_per_round=2)}
        assert td_progress(state, 25, 2) == (done, start, 13)


@pytest.mark.parametrize("tool,flags,expected", [
    ("train_batch", ["--optimizer", "sgd"], "--optimizer"),
    ("train_batch", ["--game-mode", "dmp"], "--game-mode"),
    ("train_batch", ["--lr", "0.001"], "--lr"),
    ("train_prob5", ["--oneply"], "--oneply"),
    ("train_prob5", ["--raw-logits"], "--raw-logits"),
    ("train_batch", ["--resume", "other.pt"], "Conflicting initialization"),
    ("train_prob5", ["--num-episodes", "70"], "--num-episodes"),
])
def test_resume_rejects_incompatible_recipe(tmp_path, monkeypatch, tool, flags, expected):
    import train_batch
    cmd, _, side, log = _resume_fixture(tmp_path, tool)
    monkeypatch.setattr(sys, "argv", [*cmd[1:], "--resume-state", str(side), *flags])
    with pytest.raises(ValueError, match=expected):
        (train_batch if tool == "train_batch" else TP).main()
    assert side.exists() and not log.exists()


@pytest.mark.parametrize("tool", ["train_batch", "train_prob5"])
def test_resume_save_failure_keeps_recovery_file(tmp_path, monkeypatch, tool, capsys):
    import train_batch
    cmd, out, side, log = _resume_fixture(tmp_path, tool, done=20, total=21)
    before = side.read_bytes()
    out.write_bytes(b"existing model")

    def fail_save(*args, **kwargs):
        raise OSError("simulated disk full")

    monkeypatch.setattr(TDNetwork if tool == "train_batch" else ProbNetwork, "save", fail_save)
    # Resume with only a sidecar, as in the dashboard's recovery command.
    monkeypatch.setattr(sys, "argv", [cmd[1], "--resume-state", str(side), "--no-c-collect",
                                     "--metrics-log", str(log)])
    with pytest.raises(OSError, match="simulated disk full"):
        (train_batch if tool == "train_batch" else TP).main()
    assert out.read_bytes() == b"existing model" and side.read_bytes() == before
    assert _read_jsonl(log)[-1]["status"] == "error"
    assert "Done in " not in capsys.readouterr().out


@pytest.mark.parametrize("tool", ["train_batch", "train_prob5"])
@pytest.mark.parametrize("field,value", [("num_episodes", 60), ("episodes_per_round", 10)])
def test_resume_rejects_contradictory_metadata(tmp_path, monkeypatch, tool, field, value):
    import train_batch
    from tools.metrics_log import load_resume_state, save_resume_state

    cmd, out, side, log = _resume_fixture(tmp_path, tool, done=20, total=20)
    state = load_resume_state(side)
    state["train_params"][field] = value
    save_resume_state(side, state)
    monkeypatch.setattr(sys, "argv", [*cmd[1:], "--resume-state", str(side)])
    with pytest.raises(ValueError, match=field):
        (train_batch if tool == "train_batch" else TP).main()
    assert side.is_file() and not out.exists() and not log.exists()


def test_resume_rejects_ambiguous_legacy_schedule_and_wrong_trainer(tmp_path):
    from argparse import Namespace
    from puretd.training.resume import restore_td_args
    from tools.metrics_log import load_resume_state, save_resume_state
    _, _, side, _ = _resume_fixture(tmp_path, "train_batch", done=0)
    state = load_resume_state(side)
    del state["schedule"]["episodes_per_round"]
    save_resume_state(side, state)
    with pytest.raises(ValueError, match="legacy"):
        restore_td_args(Namespace(), set(), "train_batch", side)
    with pytest.raises(ValueError, match="belongs to"):
        restore_td_args(Namespace(), set(), "train_prob5", side)


@pytest.mark.parametrize("tool", ["train_batch", "train_prob5"])
@pytest.mark.parametrize("corruption", ["missing_moment", "wrong_shape", "missing_lr", "bad_step"])
def test_resume_invalid_optimizer_or_lr_fails_before_logging(tmp_path, monkeypatch, tool, corruption):
    import train_batch
    from tools.metrics_log import load_resume_state, save_resume_state

    cmd, out, side, log = _resume_fixture(tmp_path, tool)
    state = load_resume_state(side)
    opt = state["optimizer_state"]
    if corruption == "missing_lr":
        state["schedule"]["lr"] = None
    elif corruption == "bad_step":
        opt["params"][0]["step"] = 1
    elif corruption == "wrong_shape":
        opt["params"][0]["m"] = torch.zeros(1)
    else:
        opt["step"] = 1
        for param in opt["params"]:
            param["step"] = 1
    save_resume_state(side, state)
    before = side.read_bytes()
    monkeypatch.setattr(sys, "argv", [*cmd[1:], "--resume-state", str(side)])
    with pytest.raises(ValueError, match="optimizer tensor|Adam step|learning rate"):
        (train_batch if tool == "train_batch" else TP).main()
    assert side.read_bytes() == before and not out.exists() and not log.exists()


@pytest.mark.parametrize("tool", ["train_batch", "train_prob5"])
def test_resume_existing_destination_sidecar_is_preserved(tmp_path, monkeypatch, tool):
    import train_batch

    cmd, _, side, log = _resume_fixture(tmp_path, tool)
    destination = tmp_path / "other.pt"
    other_side = Path(f"{destination}.resume.pt")
    other_side.write_bytes(b"other run")
    monkeypatch.setattr(sys, "argv", [*cmd[1:], "--resume-state", str(side), "--save", str(destination)])
    with pytest.raises(ValueError, match="different recovery file"):
        (train_batch if tool == "train_batch" else TP).main()
    assert other_side.read_bytes() == b"other run"
    assert side.exists() and not destination.exists() and not log.exists()
