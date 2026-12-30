"""Unit, parity, and regression tests for P1 / P6 / P9 / P10 MLX, collector,
training loop, and distillation performance fixes.

Includes:
  - Full numerical parity tests for `MlxTDTrainer`, `MlxProb5Trainer`, and
    `MlxDistillTrainer` using both a PyTorch-autograd-backed MLX API shim
    (runs even inside sandboxes without Metal) and native MLX Metal tests
    (when Metal is accessible).
  - `ArenaSlot` 16 KiB page-aligned mmap, in-place overflow compaction,
    zero-memmove `index_slot` / `get_indexed`, bound-method cache fix,
    2 MiB worker thread stack size, topology-aware `recommended_workers`,
    and `prewarm_weights` / `reload_version` / `collect_shared_counter` hooks.
  - `Trainer` MLX optimizer skip, shared checkpoint `state_dict`, `train_online`
    `--device mlx` fallback, `--momentum` honoring, bounded loss history,
    `cblas` 0-ply `--collect-batch-games 32` auto-default, `train_prob5` P10
    opt-in flags (`--epochs-per-round`, `--replay-rounds`, `--online-swa-tail`),
    and `tools/distill.py` fused Adam + epoch-end loss sync + AsyncCheckpointWriter.
"""

import argparse
import ctypes
import inspect
import math
import mmap
import os
import random
import subprocess
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from puretd.training import mlx_trainer
from puretd.training import threaded_collect
import train_batch
import train_online
import train_prob5 as TP
from model import ProbNetwork, TDNetwork, load_model, prob5_postprocess
from modes import CubefulMoneyMode, DMPMode
from td_agent import TDAgent, td_mse_loss
from tools import distill
from trainer import (
    Trainer,
    build_resume_payload_shared,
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


# ── Autograd-backed MLX API shim (runs without Metal in sandbox) ─────────────


class _FakeArray:
    """Thin torch.Tensor wrapper exposing the subset of `mlx.core.array`
    used by `mlx_trainer.py` for exact autograd numerical verification."""

    def __init__(self, data, dtype=None):
        if isinstance(data, _FakeArray):
            t = data._t
            if dtype is not None and t.dtype != dtype:
                t = t.to(dtype)
            self._t = t
        elif isinstance(data, torch.Tensor):
            self._t = data.to(dtype) if (dtype is not None and data.dtype != dtype) else data
        elif isinstance(data, np.ndarray):
            t = torch.from_numpy(np.ascontiguousarray(data))
            self._t = t.to(dtype) if (dtype is not None and t.dtype != dtype) else t
        else:
            t = torch.tensor(data, dtype=dtype if dtype is not None else torch.float32)
            self._t = t

    @property
    def shape(self):
        return tuple(self._t.shape)

    @property
    def dtype(self):
        return self._t.dtype

    @property
    def T(self):
        return _FakeArray(self._t.T)

    def astype(self, dtype):
        return _FakeArray(self._t.to(dtype))

    def reshape(self, *shape):
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            shape = tuple(shape[0])
        return _FakeArray(self._t.reshape(*shape))

    def squeeze(self, dim=-1):
        return _FakeArray(self._t.squeeze(dim))

    def item(self):
        return self._t.item()

    def __len__(self):
        return len(self._t)

    def __getitem__(self, idx):
        if isinstance(idx, _FakeArray):
            idx = idx._t.long()
        elif isinstance(idx, tuple):
            idx = tuple(i._t.long() if isinstance(i, _FakeArray) else i for i in idx)
        return _FakeArray(self._t[idx])

    def __array__(self, dtype=None, copy=None):
        arr = self._t.detach().cpu().numpy()
        if dtype is not None:
            arr = arr.astype(dtype, copy=bool(copy))
        elif copy:
            arr = arr.copy()
        return arr

    @staticmethod
    def _unwrap(other):
        return other._t if isinstance(other, _FakeArray) else other

    def __add__(self, other):
        return _FakeArray(self._t + self._unwrap(other))

    def __radd__(self, other):
        return _FakeArray(self._unwrap(other) + self._t)

    def __sub__(self, other):
        return _FakeArray(self._t - self._unwrap(other))

    def __rsub__(self, other):
        return _FakeArray(self._unwrap(other) - self._t)

    def __mul__(self, other):
        return _FakeArray(self._t * self._unwrap(other))

    def __rmul__(self, other):
        return _FakeArray(self._unwrap(other) * self._t)

    def __truediv__(self, other):
        return _FakeArray(self._t / self._unwrap(other))

    def __rtruediv__(self, other):
        return _FakeArray(self._unwrap(other) / self._t)

    def __matmul__(self, other):
        a = self._t
        b = self._unwrap(other)
        if a.dtype == torch.bfloat16 or b.dtype == torch.bfloat16:
            _FakeMx._last_matmul_dtypes.append((a.dtype, b.dtype))
        return _FakeArray(a @ b)

    def __neg__(self):
        return _FakeArray(-self._t)


class _FakeRandom:
    def __init__(self):
        self.perm_calls = 0

    def permutation(self, n):
        self.perm_calls += 1
        g = torch.Generator().manual_seed(12345 + self.perm_calls)
        return _FakeArray(torch.randperm(int(n), dtype=torch.int32, generator=g))


class _FakeMx:
    array = _FakeArray
    float32 = torch.float32
    bfloat16 = torch.bfloat16
    int32 = torch.int32
    uint64 = torch.int64
    _last_matmul_dtypes = []

    def __init__(self, *, fail_dlpack: bool = False):
        self.eval_calls = 0
        self.async_eval_calls = 0
        self.dlpack_calls = 0
        self.compile_calls = []
        self.cache_limit_bytes = None
        self.fail_dlpack = fail_dlpack
        self.random = _FakeRandom()

    def set_cache_limit(self, limit: int) -> int:
        self.cache_limit_bytes = int(limit)
        return self.cache_limit_bytes

    def from_dlpack(self, arr, *, copy=None):
        self.dlpack_calls += 1
        if self.fail_dlpack:
            raise RuntimeError("mock dlpack rejected")
        return _FakeArray(torch.from_numpy(arr))

    def eval(self, *args):
        self.eval_calls += 1

    def async_eval(self, *args):
        self.async_eval_calls += 1

    def compile(self, fn, inputs=None, outputs=None, shapeless=False):
        self.compile_calls.append({"fn": fn, "shapeless": bool(shapeless)})
        return fn

    def zeros(self, shape, dtype=torch.float32):
        return _FakeArray(torch.zeros(shape, dtype=dtype))

    def mean(self, x, axis=None):
        t = x._t
        return _FakeArray(t.mean() if axis is None else t.mean(dim=axis))

    def sum(self, x, axis=None):
        t = x._t
        return _FakeArray(t.sum() if axis is None else t.sum(dim=axis))

    def square(self, x):
        return _FakeArray(x._t ** 2)

    def stack(self, xs, axis=0):
        return _FakeArray(torch.stack([a._t for a in xs], dim=axis))

    def concatenate(self, xs, axis=0):
        return _FakeArray(torch.cat([a._t for a in xs], dim=axis))

    def reshape(self, x, shape):
        return x.reshape(shape)

    def maximum(self, a, b):
        ta = a._t if isinstance(a, _FakeArray) else torch.tensor(a, dtype=torch.float32)
        tb = b._t if isinstance(b, _FakeArray) else torch.tensor(b, dtype=ta.dtype)
        return _FakeArray(torch.maximum(ta, tb))

    def minimum(self, a, b):
        ta = a._t if isinstance(a, _FakeArray) else torch.tensor(a, dtype=torch.float32)
        tb = b._t if isinstance(b, _FakeArray) else torch.tensor(b, dtype=ta.dtype)
        return _FakeArray(torch.minimum(ta, tb))

    def abs(self, x):
        return _FakeArray(torch.abs(x._t))

    def log(self, x):
        return _FakeArray(torch.log(x._t))

    def log1p(self, x):
        return _FakeArray(torch.log1p(x._t))

    def exp(self, x):
        return _FakeArray(torch.exp(x._t))

    def cos(self, x):
        return _FakeArray(torch.cos(x._t))

    def clip(self, x, lo, hi):
        return _FakeArray(torch.clamp(x._t, lo, hi))

    def sigmoid(self, x):
        return _FakeArray(torch.sigmoid(x._t))

    def tanh(self, x):
        return _FakeArray(torch.tanh(x._t))


def _make_fake_mlx(fail_dlpack: bool = False):
    mx = _FakeMx(fail_dlpack=fail_dlpack)

    class _Module:
        @property
        def state(self):
            return self.layers

        def trainable_parameters(self):
            return [{"weight": l.weight, "bias": l.bias} for l in self.layers]

    class _Linear:
        def __init__(self, in_f, out_f):
            self.weight = _FakeArray(torch.zeros((out_f, in_f), dtype=torch.float32))
            self.bias = _FakeArray(torch.zeros((out_f,), dtype=torch.float32))

        def __call__(self, x):
            return x @ self.weight.T + self.bias

    def _value_and_grad(model, fn):
        def _wrapped(m, *args):
            params = []
            for l in m.layers:
                l.weight = _FakeArray(l.weight._t.detach().clone().requires_grad_(True))
                l.bias = _FakeArray(l.bias._t.detach().clone().requires_grad_(True))
                params.extend([l.weight._t, l.bias._t])
            res = fn(m, *args)
            loss_arr = res[0] if isinstance(res, tuple) else res
            grads_t = torch.autograd.grad(loss_arr._t, params)
            grads = []
            for i in range(len(m.layers)):
                grads.append({
                    "weight": _FakeArray(grads_t[2 * i].detach()),
                    "bias": _FakeArray(grads_t[2 * i + 1].detach()),
                })
            # Detach model weights after backward
            for l in m.layers:
                l.weight = _FakeArray(l.weight._t.detach())
                l.bias = _FakeArray(l.bias._t.detach())
            return res, grads
        return _wrapped

    class _Adam:
        def __init__(self, learning_rate=1e-3, betas=(0.9, 0.999), eps=1e-8, bias_correction=True):
            self._lr_spec = learning_rate
            self.b1, self.b2 = float(betas[0]), float(betas[1])
            self.eps = float(eps)
            self.bias_correction = bool(bias_correction)
            self.state = {}

        @property
        def learning_rate(self):
            if callable(self._lr_spec):
                return self._lr_spec(self.state["step"])
            return _FakeArray(float(self._lr_spec), dtype=torch.float32)

        @learning_rate.setter
        def learning_rate(self, v):
            self._lr_spec = float(v)

        def init(self, params):
            self.state = {
                "step": _FakeArray(0, dtype=torch.int64),
                "layers": [
                    {
                        "weight": {
                            "m": _FakeArray(torch.zeros_like(p["weight"]._t)),
                            "v": _FakeArray(torch.zeros_like(p["weight"]._t)),
                        },
                        "bias": {
                            "m": _FakeArray(torch.zeros_like(p["bias"]._t)),
                            "v": _FakeArray(torch.zeros_like(p["bias"]._t)),
                        },
                    }
                    for p in params
                ],
            }

        def update(self, model, grads):
            step_prev = int(self.state["step"].item())
            lr_val = float(self.learning_rate.item())
            step_new = step_prev + 1
            self.state["step"] = _FakeArray(step_new, dtype=torch.int64)
            bc1 = 1.0 - self.b1 ** step_new if self.bias_correction else 1.0
            bc2 = 1.0 - self.b2 ** step_new if self.bias_correction else 1.0
            for i, (layer, g) in enumerate(zip(model.layers, grads)):
                ls = self.state["layers"][i]
                for pname in ("weight", "bias"):
                    p_t = getattr(layer, pname)._t
                    g_t = g[pname]._t
                    m_t = self.b1 * ls[pname]["m"]._t + (1.0 - self.b1) * g_t
                    v_t = self.b2 * ls[pname]["v"]._t + (1.0 - self.b2) * (g_t * g_t)
                    ls[pname]["m"] = _FakeArray(m_t)
                    ls[pname]["v"] = _FakeArray(v_t)
                    step_size = lr_val / bc1
                    denom = torch.sqrt(v_t / bc2) + self.eps
                    setattr(layer, pname, _FakeArray(p_t - step_size * (m_t / denom)))

    class _SGD:
        def __init__(self, learning_rate=1e-2, momentum=0.0):
            self.learning_rate = float(learning_rate)
            self.momentum = float(momentum)
            self.state = {}

        def init(self, params):
            self.state = {
                "step": _FakeArray(0, dtype=torch.int64),
                "layers": [
                    {
                        "weight": {"v": _FakeArray(torch.zeros_like(p["weight"]._t))},
                        "bias": {"v": _FakeArray(torch.zeros_like(p["bias"]._t))},
                    }
                    for p in params
                ],
            }

        def update(self, model, grads):
            lr_val = float(self.learning_rate)
            self.state["step"] = _FakeArray(int(self.state["step"].item()) + 1, dtype=torch.int64)
            for i, (layer, g) in enumerate(zip(model.layers, grads)):
                ls = self.state["layers"][i]
                for pname in ("weight", "bias"):
                    p_t = getattr(layer, pname)._t
                    g_t = g[pname]._t
                    if self.momentum != 0.0:
                        v_t = self.momentum * ls[pname]["v"]._t + g_t
                        ls[pname]["v"] = _FakeArray(v_t)
                        upd = v_t
                    else:
                        upd = g_t
                    setattr(layer, pname, _FakeArray(p_t - lr_val * upd))

    def _clip_grad_norm(grads, max_norm):
        sq = sum(
            float((g["weight"]._t ** 2).sum()) + float((g["bias"]._t ** 2).sum())
            for g in grads
        )
        norm = math.sqrt(sq)
        if norm > max_norm and norm > 0.0:
            scale = max_norm / norm
            grads = [
                {
                    "weight": _FakeArray(g["weight"]._t * scale),
                    "bias": _FakeArray(g["bias"]._t * scale),
                }
                for g in grads
            ]
        return grads, _FakeArray(norm)

    mnn = SimpleNamespace(
        Module=_Module,
        Linear=_Linear,
        relu=lambda x: _FakeArray(F.relu(x._t)),
        leaky_relu=lambda x, negative_slope=0.01: _FakeArray(F.leaky_relu(x._t, negative_slope)),
        value_and_grad=_value_and_grad,
    )
    mopt = SimpleNamespace(
        Adam=_Adam,
        SGD=_SGD,
        clip_grad_norm=_clip_grad_norm,
    )
    return mx, mnn, mopt


# ── 1. P1: MLX super-step, windowed gather, shapeless tail, zero-copy, cache ──


def test_mlx_env_helpers_and_cache_limit(monkeypatch):
    assert mlx_trainer.DEFAULT_EVAL_EVERY == 64
    assert mlx_trainer.DEFAULT_SUPERSTEP_K == 8

    monkeypatch.delenv("BG_MLX_SUPERSTEP_K", raising=False)
    assert mlx_trainer._superstep_k() == 8
    monkeypatch.setenv("BG_MLX_SUPERSTEP_K", "1")
    assert mlx_trainer._superstep_k() == 1
    monkeypatch.setenv("BG_MLX_SUPERSTEP_K", "0")
    with pytest.raises(ValueError):
        mlx_trainer._superstep_k()

    mx, _, _ = _make_fake_mlx()
    monkeypatch.delenv("BG_MLX_CACHE_LIMIT_MB", raising=False)
    assert mlx_trainer.apply_mlx_cache_limit(mx) is None
    assert mx.cache_limit_bytes is None

    monkeypatch.setenv("BG_MLX_CACHE_LIMIT_MB", "4096")
    applied = mlx_trainer.apply_mlx_cache_limit(mx)
    assert applied == 4096 * 1024 * 1024
    assert mx.cache_limit_bytes == 4096 * 1024 * 1024

    monkeypatch.setenv("BG_MLX_CACHE_LIMIT_MB", "-1")
    with pytest.raises(ValueError):
        mlx_trainer.apply_mlx_cache_limit(mx)


def test_mlx_from_numpy_zero_copy_and_fallback():
    mx_ok, _, _ = _make_fake_mlx(fail_dlpack=False)
    arr = np.arange(16, dtype=np.float32).reshape(4, 4)
    out = mlx_trainer._from_numpy_zero_copy(mx_ok, arr)
    assert mx_ok.dlpack_calls == 1
    assert np.array_equal(np.asarray(out), arr)

    # Graceful fallback when from_dlpack raises
    mx_fail, _, _ = _make_fake_mlx(fail_dlpack=True)
    out2 = mlx_trainer._from_numpy_zero_copy(mx_fail, arr)
    assert mx_fail.dlpack_calls == 1
    assert np.array_equal(np.asarray(out2), arr)


def test_mlx_td_superstep_k_windowed_valid_idx_and_pytorch_parity(monkeypatch):
    """MlxTDTrainer with K=8 super-steps, windowed gathers, shapeless ragged tail,
    and uncompacted valid_idx matches K=1 and PyTorch reference to < 1e-5, with
    exactly 1 mx.eval per epoch and skip_eval export_weights_memory."""
    mx, mnn, mopt = _make_fake_mlx()
    monkeypatch.setattr(mlx_trainer, "_import_mlx", lambda: (mx, mnn, mopt))
    monkeypatch.setenv("BG_MLX_EVAL_EVERY", "16")

    torch.manual_seed(42)
    net_pt = TDNetwork(
        hidden_sizes=[32, 16], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    net_k8 = TDNetwork(
        hidden_sizes=[32, 16], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    net_k1 = TDNetwork(
        hidden_sizes=[32, 16], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    net_k8.load_state_dict(net_pt.state_dict())
    net_k1.load_state_dict(net_pt.state_dict())

    monkeypatch.setenv("BG_MLX_SUPERSTEP_K", "8")
    tr_k8 = mlx_trainer.MlxTDTrainer(net_k8, lr=1e-3, grad_clip=1.0)
    monkeypatch.setenv("BG_MLX_SUPERSTEP_K", "1")
    tr_k1 = mlx_trainer.MlxTDTrainer(net_k1, lr=1e-3, grad_clip=1.0)

    opt_pt = torch.optim.Adam(net_pt.parameters(), lr=1e-3)

    # 600 rows with batch_size=32 -> 18 full batches (= 2 supersteps of 8 + 2 rem) + 24 tail
    rng = np.random.default_rng(7)
    x = rng.standard_normal((600, 200)).astype(np.float32)
    y = rng.standard_normal(600).astype(np.float32)
    perm = rng.permutation(600).astype(np.int32)

    # Also construct an uncompacted arena with gaps + valid_idx
    arena_x = np.full((900, 200), 999.0, dtype=np.float32)
    arena_y = np.full(900, 999.0, dtype=np.float32)
    arena_x[10:310] = x[:300]
    arena_y[10:310] = y[:300]
    arena_x[400:700] = x[300:]
    arena_y[400:700] = y[300:]
    valid_idx = np.concatenate([
        np.arange(10, 310, dtype=np.int32),
        np.arange(400, 700, dtype=np.int32),
    ])

    pt_losses = []
    for s in range(0, 600, 32):
        idx = perm[s:s + 32]
        loss = td_mse_loss(net_pt(torch.from_numpy(x[idx])), torch.from_numpy(y[idx]))
        opt_pt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net_pt.parameters(), 1.0)
        opt_pt.step()
        pt_losses.append(loss.item())

    mx.eval_calls = 0
    losses_k8 = tr_k8.train_epoch(
        arena_x, arena_y, perm, batch_size=32, return_batch_losses=True, valid_idx=valid_idx,
    )
    assert mx.eval_calls == 1
    assert any(c["shapeless"] for c in mx.compile_calls), "expected shapeless=True tail compile"
    assert set(tr_k8.last_phases.keys()) == {"mx_copy", "mx_gather", "mx_steps"}

    mx.eval_calls = 0
    losses_k1 = tr_k1.train_epoch(x, y, perm, batch_size=32, return_batch_losses=True)
    assert mx.eval_calls == 1

    assert len(losses_k8) == len(pt_losses) == len(losses_k1)
    assert max(abs(a - b) for a, b in zip(pt_losses, losses_k8)) < 1e-5
    assert max(abs(a - b) for a, b in zip(losses_k1, losses_k8)) < 1e-6

    tr_k8.sync_to_torch(net_k8)
    tr_k1.sync_to_torch(net_k1)
    max_diff_pt = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(net_pt.parameters(), net_k8.parameters())
    )
    max_diff_k1 = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(net_k1.parameters(), net_k8.parameters())
    )
    assert max_diff_pt < 2e-5
    assert max_diff_k1 < 1e-6

    # export_weights_memory: default evaluates once, already_evaled=True skips eval
    mx.eval_calls = 0
    mw_def = tr_k8.export_weights_memory()
    assert mx.eval_calls == 1
    mx.eval_calls = 0
    mw_fast = tr_k8.export_weights_memory(copy=False, already_evaled=True)
    assert mx.eval_calls == 0
    assert np.array_equal(mw_def.layers[0][0], mw_fast.layers[0][0])

    # perm=None triggers GPU mx.random.permutation
    prev_perms = mx.random.perm_calls
    mean_l, nb = tr_k8.train_epoch(
        arena_x, arena_y, None, batch_size=32, return_batch_losses=False, valid_idx=valid_idx,
    )
    assert mx.random.perm_calls == prev_perms + 1
    assert nb == len(pt_losses) and math.isfinite(mean_l)


def test_mlx_prob5_superstep_swa_and_amp_bf16(monkeypatch):
    """MlxProb5Trainer K=4 parity vs PyTorch, to_device_pool(), SWA tail
    averaging, and opt-in amp_bf16 (FP32 master weights + BF16 matmuls)."""
    mx, mnn, mopt = _make_fake_mlx()
    _FakeMx._last_matmul_dtypes.clear()
    monkeypatch.setattr(mlx_trainer, "_import_mlx", lambda: (mx, mnn, mopt))
    monkeypatch.setenv("BG_MLX_SUPERSTEP_K", "4")
    monkeypatch.setenv("BG_MLX_EVAL_EVERY", "8")

    torch.manual_seed(99)
    net_pt = ProbNetwork(hidden_sizes=[32, 16], raw_logits=True)
    net_mx = ProbNetwork(hidden_sizes=[32, 16], raw_logits=True)
    net_bf16 = ProbNetwork(hidden_sizes=[32, 16], raw_logits=True)
    net_mx.load_state_dict(net_pt.state_dict())
    net_bf16.load_state_dict(net_pt.state_dict())

    opt_pt = torch.optim.Adam(net_pt.parameters(), lr=1e-3)
    w = torch.tensor([2.0, 1.0, 1.0, 1.0, 1.0], dtype=torch.float32)
    loss_fn_pt = TP._make_loss_fn(True, False, w)

    tr_mx = mlx_trainer.MlxProb5Trainer(net_mx, lr=1e-3, pw_weight=2.0, use_mse=False)
    tr_bf16 = mlx_trainer.MlxProb5Trainer(
        net_bf16, lr=1e-3, pw_weight=2.0, use_mse=False, amp_bf16=True,
    )

    rng = np.random.default_rng(17)
    x = rng.standard_normal((310, 196)).astype(np.float32)
    y = rng.random((310, 5)).astype(np.float32)
    perm = rng.permutation(310).astype(np.int32)

    pt_losses = []
    pt_per = torch.zeros(5)
    for s in range(0, 310, 32):
        idx = perm[s:s + 32]
        l, po = TP._train_step(net_pt, opt_pt, loss_fn_pt, torch.from_numpy(x[idx]), torch.from_numpy(y[idx]))
        pt_losses.append(l.item())
        pt_per += po
    pt_per_avg = (pt_per / len(pt_losses)).numpy()

    x_dev, y_dev = tr_mx.to_device_pool(x, y)
    mx.eval_calls = 0
    mx_losses, mx_per_avg = tr_mx.train_round(x_dev, y_dev, perm, batch_size=32)
    assert mx.eval_calls == 1
    assert max(abs(a - b) for a, b in zip(pt_losses, mx_losses)) < 1e-5
    assert np.allclose(pt_per_avg, mx_per_avg, atol=1e-5)

    # SWA update + apply averages snapshots accurately
    w_snap1 = np.array(tr_mx.model.layers[0].weight, copy=True)
    tr_mx.swa_update()
    tr_mx.train_round(x_dev, y_dev, perm, batch_size=32, return_batch_losses=False)
    w_snap2 = np.array(tr_mx.model.layers[0].weight, copy=True)
    tr_mx.swa_update()
    assert tr_mx.swa_count == 2
    assert tr_mx.swa_apply() is True
    w_swa = np.array(tr_mx.model.layers[0].weight, copy=True)
    assert np.allclose(w_swa, 0.5 * (w_snap1 + w_snap2), atol=1e-6)

    # AMP BF16 runs BF16 matmuls while keeping FP32 master weights
    _FakeMx._last_matmul_dtypes.clear()
    bf16_avg, _ = tr_bf16.train_round(x, y, perm, batch_size=32, return_batch_losses=False)
    assert math.isfinite(bf16_avg)
    assert any(dt == (torch.bfloat16, torch.bfloat16) for dt in _FakeMx._last_matmul_dtypes)
    for layer in tr_bf16.model.layers:
        assert layer.weight.dtype == torch.float32
        assert layer.bias.dtype == torch.float32


def test_mlx_distill_unweighted_pipelined_single_eval_and_parity(monkeypatch):
    """MlxDistillTrainer unweighted fast path matches w=ones bit-closely,
    and train_epoch_and_evaluate() runs train + val behind 1 single mx.eval."""
    mx, mnn, mopt = _make_fake_mlx()
    monkeypatch.setattr(mlx_trainer, "_import_mlx", lambda: (mx, mnn, mopt))
    monkeypatch.setenv("BG_MLX_SUPERSTEP_K", "4")
    monkeypatch.setenv("BG_MLX_EVAL_EVERY", "8")

    torch.manual_seed(31)
    net_w = ProbNetwork(hidden_sizes=[24, 12], raw_logits=True)
    net_u = ProbNetwork(hidden_sizes=[24, 12], raw_logits=True)
    net_u.load_state_dict(net_w.state_dict())

    tr_w = mlx_trainer.MlxDistillTrainer(
        net_w, lr=2e-3, end_lr=2e-4, total_steps=40, lr_schedule="cosine", grad_clip=1.0,
    )
    tr_u = mlx_trainer.MlxDistillTrainer(
        net_u, lr=2e-3, end_lr=2e-4, total_steps=40, lr_schedule="cosine", grad_clip=1.0,
    )

    rng = np.random.default_rng(13)
    x_tr = rng.standard_normal((290, 196)).astype(np.float32)
    y_tr = rng.uniform(0.05, 0.95, size=(290, 5)).astype(np.float32)
    w_ones = np.ones(290, dtype=np.float32)
    x_val = rng.standard_normal((80, 196)).astype(np.float32)
    y_val = rng.uniform(0.05, 0.95, size=(80, 5)).astype(np.float32)
    w_val_ones = np.ones(80, dtype=np.float32)
    order = rng.permutation(290).astype(np.int32)

    loss_w = tr_w.train_epoch(x_tr, y_tr, w_ones, order, batch_size=32)
    val_w, mae_w = tr_w.evaluate(x_val, y_val, w_val_ones, chunk_size=32)

    mx.eval_calls = 0
    loss_u, val_u, mae_u = tr_u.train_epoch_and_evaluate(
        x_tr, y_tr, None, order, 32, x_val, y_val, None, chunk_size=32,
    )
    assert mx.eval_calls == 1, f"expected 1 combined mx.eval, got {mx.eval_calls}"
    assert loss_u == pytest.approx(loss_w, abs=1e-6)
    assert val_u == pytest.approx(val_w, abs=1e-6)
    assert mae_u == pytest.approx(mae_w, abs=1e-4)


# ── 2. P1 & P6: ArenaSlot mmap, in-place overflow, index_slot, P6 fixes ──────


def test_arena_slot_16k_mmap_alignment_and_fallback(monkeypatch):
    slot = threaded_collect.ArenaSlot(cap=256, input_size=200, out_dim=5)
    assert slot.enc.shape == (256, 200) and slot.enc.dtype == np.float32
    assert slot.tgt.shape == (256, 5) and slot.tgt.dtype == np.float32
    assert slot.enc.flags.c_contiguous and slot.enc.flags.writeable
    if sys.platform == "darwin":
        assert slot.is_page_aligned

    # Clean fallback to np.empty if mmap fails
    def _boom(*args, **kwargs):
        raise OSError("mmap blocked")

    monkeypatch.setattr(mmap, "mmap", _boom)
    slot_fb = threaded_collect.ArenaSlot(cap=64, input_size=196, out_dim=1)
    assert slot_fb._enc_mm is None and slot_fb._tgt_mm is None
    assert slot_fb.enc.shape == (64, 196) and slot_fb.tgt.shape == (64,)


def test_arena_pool_in_place_overflow_compaction_and_index_slot():
    pool = threaded_collect.ArenaPool(input_size=4, out_dim=5, num_slots=1, pad_per_chunk=64)
    chunks = [2, 2, 2]
    slot, slices = pool.allocate_round(0, chunks)

    # index_slot returns exact uncompacted valid_idx matching compact_slot bit-for-bit
    results = []
    expected_e, expected_t = [], []
    for idx, (off, cap) in enumerate(slices):
        ev, tv = slot.slice_views(off, cap)
        n = 7 + idx * 5
        ev[:n] = float(idx + 1)
        tv[:n] = float(idx + 10)
        expected_e.append(ev[:n].copy())
        expected_t.append(tv[:n].copy())
        results.append((ev[:n], tv[:n], 0))

    enc_buf, tgt_buf, valid_idx, disc, rows, ov = pool.index_slot(slot, results, slices, sum(chunks))
    assert ov == 0 and disc == 0 and rows == [7, 12, 17]
    assert valid_idx is not None and valid_idx.dtype == np.int32 and len(valid_idx) == 36
    assert enc_buf.ctypes.data == slot.enc.ctypes.data
    assert np.array_equal(enc_buf[valid_idx], np.concatenate(expected_e, axis=0))
    assert np.array_equal(tgt_buf[valid_idx], np.concatenate(expected_t, axis=0))

    # In-place overflow compaction when chunk 0 overflows (shifting chunk 1 right
    # and chunk 2 left) while total_n <= slot.cap: zero np.concatenate!
    slot_ov, slc_ov = pool.allocate_round(0, chunks)
    big_n = slc_ov[0][1] + 40  # overflows slice 0 into slice 1's original offset
    ov_e0 = np.full((big_n, 4), 7.0, dtype=np.float32)
    ov_t0 = np.full((big_n, 5), 3.0, dtype=np.float32)
    e1, t1 = slot_ov.slice_views(*slc_ov[1])
    e1[:15] = 2.0
    t1[:15] = 4.0
    e2, t2 = slot_ov.slice_views(*slc_ov[2])
    e2[:10] = 5.0
    t2[:10] = 6.0
    assert big_n + 15 + 10 <= slot_ov.cap
    p_e, p_t, d_ov, r_ov, ov_c = pool.compact_slot(
        slot_ov,
        [(ov_e0, ov_t0, 1), (e1[:15], t1[:15], 0), (e2[:10], t2[:10], 0)],
        slc_ov,
        sum(chunks),
    )
    assert ov_c == 1 and d_ov == 1 and r_ov == [big_n, 15, 10]
    assert p_e.ctypes.data == slot_ov.enc.ctypes.data, "expected in-place compaction inside slot!"
    assert p_t.ctypes.data == slot_ov.tgt.ctypes.data
    assert np.all(p_e[:big_n] == 7.0)
    assert np.all(p_e[big_n:big_n + 15] == 2.0)
    assert np.all(p_e[big_n + 15:] == 5.0)
    assert np.all(p_t[:big_n] == 3.0)
    assert np.all(p_t[big_n:big_n + 15] == 4.0)
    assert np.all(p_t[big_n + 15:] == 6.0)


def test_supports_batched_collect_caches_bound_methods_thread_safely(monkeypatch):
    sig_calls = 0
    orig_sig = inspect.signature

    def _counting_sig(fn, *a, **kw):
        nonlocal sig_calls
        sig_calls += 1
        return orig_sig(fn, *a, **kw)

    class _Eng:
        def collect(self, opts=None, seed=0, n_eps=1, batch_games=0):
            return None

    monkeypatch.setattr(threaded_collect, "_COLLECT_FN_CACHE", {})
    monkeypatch.setattr(inspect, "signature", _counting_sig)

    e1, e2 = _Eng(), _Eng()
    assert threaded_collect.supports_batched_collect(e1) is True
    assert threaded_collect.supports_batched_collect(e2) is True
    for _ in range(20):
        assert threaded_collect.supports_batched_collect(_Eng()) is True
    assert sig_calls == 1, f"expected 1 inspect.signature call across instances, got {sig_calls}"


def test_threaded_collector_stack_size_and_topology_recommendation(monkeypatch):
    # Stack size restored cleanly after ThreadedCollector creation
    monkeypatch.setattr(threaded_collect, "load_lib", lambda backend: None)
    before = threading.stack_size()
    tc = threaded_collect.ThreadedCollector(workers=2, backend="neon", arena_slots=1)
    try:
        assert threading.stack_size() == before
        assert tc.arena_slots == 1
    finally:
        tc.close()

    # Topology-aware worker recommendation on Darwin
    monkeypatch.setattr(threaded_collect, "_TOPOLOGY_CACHE", (10, 14))
    monkeypatch.setattr(sys, "platform", "darwin")
    small_net = TDNetwork(hidden_sizes=[256, 128], input_size=200, output_mode="equity")
    wide_net = TDNetwork(hidden_sizes=[1024, 1024, 512, 512], input_size=200, output_mode="equity")
    assert threaded_collect.recommended_workers(net=small_net, backend="neon") == 14
    assert threaded_collect.recommended_workers(net=wide_net, backend="neon", pipeline_collect=False) == 10
    assert threaded_collect.recommended_workers(net=wide_net, backend="neon", pipeline_collect=True) == 9
    assert threaded_collect.recommended_workers(net=small_net, backend="cblas", pipeline_collect=False) == 10
    assert threaded_collect.recommended_workers(net=small_net, backend="cblas", pipeline_collect=True) == 9


def test_threaded_collector_reload_version_and_shared_counter_hooks(monkeypatch):
    """Every reused worker must pick up the new version before collecting."""
    workers = 3
    ready = threading.Barrier(workers, timeout=10)
    reload_ver_calls = []
    lock = threading.Lock()

    class _FakeV6Engine:
        def __init__(self, version, in_size, out_dim):
            self.version = version
            self.input_size = in_size
            self.kind = 0

        @classmethod
        def from_weights(cls, layers, encoder, output_mode, activation=None, version=0, backend=None):
            return cls(version, int(layers[0][0].shape[1]), int(layers[-1][0].shape[0]))

        def reload_version(self, version: int) -> bool:
            with lock:
                reload_ver_calls.append(version)
            self.version = version
            return True

        def reload_weights(self, layers, version=0, **kw):
            self.version = version

        def collect_shared_counter(
            self, opts=None, seed=0, total_episodes=1, batch_games=32,
            shared_next_ep=None, out=None, shared_out_n=None, **kw,
        ):
            # Engines are thread-local. Make every thread enter both rounds
            # before a fast worker can finish and take another worker's task.
            ready.wait()
            rows_written = 0
            eps_done = 0
            while True:
                with lock:
                    ep = shared_next_ep.value
                    if ep >= total_episodes:
                        break
                    shared_next_ep.value = ep + 1
                    pos = shared_out_n.value
                    shared_out_n.value = pos + 4
                out[0][pos:pos + 4] = float(self.version)
                out[1][pos:pos + 4] = float(seed + ep)
                rows_written += 4
                eps_done += 1
            return rows_written, eps_done, 0

        def close(self):
            pass

    monkeypatch.setattr(threaded_collect, "Engine", _FakeV6Engine)
    monkeypatch.setattr(threaded_collect, "load_lib", lambda backend: None)

    net = TDNetwork(hidden_sizes=[16], input_size=200, output_mode="equity", encoder_name="cubeful_perspective196")
    tc = threaded_collect.ThreadedCollector(workers=workers, backend="neon", arena_slots=1)
    try:
        mw1 = mlx_trainer.get_weights_memory(net)
        h1 = tc.submit_round(
            mw1, 10, random.Random(5),
            oneply=False, jacoby=True, max_plies=1500,
            use_arena=True, collect_batch_games=32, shared_counter=True,
        )
        e1, t1, v_idx1, d1, _ = h1.get_indexed()
        assert v_idx1 is None and d1 == 0 and e1.shape == (40, 200) and t1.shape == (40,)
        assert np.all(e1 == float(mw1.version_id))

        mw2 = mlx_trainer.get_weights_memory(net)
        h2 = tc.submit_round(
            mw2, 6, random.Random(6),
            oneply=False, jacoby=True, max_plies=1500,
            use_arena=True, collect_batch_games=32, shared_counter=True,
        )
        e2, t2, d2, _ = h2.get_assembled()
        assert d2 == 0 and e2.shape == (24, 200)
        assert np.all(e2 == float(mw2.version_id))
        assert reload_ver_calls == [mw2.version_id] * workers
    finally:
        tc.close()


# ── 3. P6/P9/P10: CLI defaults, Trainer, train_online, train_prob5, distill ──


@pytest.mark.parametrize("mod", [train_batch, TP], ids=["train_batch", "train_prob5"])
def test_cblas_0ply_auto_defaults_collect_batch_games_32(mod):
    def _ns(**kw):
        d = dict(c_collect=True, c_collect_backend="cblas", oneply=False, collect_batch_games=None)
        d.update(kw)
        return argparse.Namespace(**d)

    # Auto-defaults to 32 for cblas 0-ply when unset
    a = _ns()
    notes = mod.resolve_default_collect_batch_games(a)
    assert a.collect_batch_games == 32
    assert notes and "32" in notes[0]

    # Explicit 0 is honored
    a0 = _ns(collect_batch_games=0)
    assert mod.resolve_default_collect_batch_games(a0) == []
    assert a0.collect_batch_games == 0

    # Explicit 16 is honored
    a16 = _ns(collect_batch_games=16)
    assert mod.resolve_default_collect_batch_games(a16) == []
    assert a16.collect_batch_games == 16

    # 1-ply stays 0
    a1p = _ns(oneply=True)
    assert mod.resolve_default_collect_batch_games(a1p) == []
    assert a1p.collect_batch_games == 0

    # neon stays 0
    an = _ns(c_collect_backend="neon")
    assert mod.resolve_default_collect_batch_games(an) == []
    assert an.collect_batch_games == 0


def test_trainer_skips_torch_adam_on_mlx_and_shares_checkpoint_state_dict():
    net = TDNetwork(hidden_sizes=[16], output_mode="probability")
    agent = TDAgent(net, device="cpu")
    tr_mlx = Trainer(agent, lr=1e-3, device="mlx")
    assert tr_mlx.optimizer is None

    tr_cpu = Trainer(agent, lr=1e-3, device="cpu")
    assert tr_cpu.optimizer is not None

    snap = snapshot_model_payload(net, train_params={"k": "v"})
    res_payload = build_resume_payload_shared(
        tool="train_batch",
        net=net,
        state_dict=snap["state_dict"],
        optimizer_state={"type": "adam", "step": 1, "params": []},
        schedule={"episodes_done": 10},
        paths={"save_path": "x.pt"},
    )
    assert res_payload["model_state_dict"] is snap["state_dict"]


def test_train_online_momentum_bounded_losses_and_mlx_fallback(tmp_path):
    torch.manual_seed(5)
    net0 = TDNetwork(hidden_sizes=[16], output_mode="probability")
    net1 = TDNetwork(hidden_sizes=[16], output_mode="probability")
    net2 = TDNetwork(hidden_sizes=[16], output_mode="probability")
    net1.load_state_dict(net0.state_dict())
    net2.load_state_dict(net0.state_dict())

    # Plain SGD (momentum=0) vs bounded max_loss_history=0 -> identical weights
    tr0 = Trainer(TDAgent(net0, device="cpu"), lr=0.05, optimizer_cls=torch.optim.SGD)
    tr1 = Trainer(TDAgent(net1, device="cpu"), lr=0.05, optimizer_cls=torch.optim.SGD)
    losses_full = tr0.train_online(DMPMode(), num_episodes=3, seed=11, log_every=0)
    losses_zero = tr1.train_online(DMPMode(), num_episodes=3, seed=11, log_every=0, max_loss_history=0)
    assert len(losses_full) > 0
    assert losses_zero == []
    assert tr1._last_online_steps == len(losses_full)
    for p0, p1 in zip(net0.parameters(), net1.parameters()):
        assert torch.allclose(p0, p1, atol=1e-7)

    # Momentum=0.9 actually updates via optimizer (distinct from momentum=0)
    tr_mom = Trainer(
        TDAgent(net2, device="cpu"),
        lr=0.05,
        optimizer_cls=torch.optim.SGD,
        optimizer_kwargs={"momentum": 0.9},
    )
    losses_mom = tr_mom.train_online(DMPMode(), num_episodes=3, seed=11, log_every=0, max_loss_history=10)
    assert len(losses_mom) <= 10 and tr_mom._last_online_steps > 0
    diff = max((p0 - p2).abs().max().item() for p0, p2 in zip(net0.parameters(), net2.parameters()))
    assert diff > 1e-4, "momentum=0.9 should visibly change online TD updates"

    # CLI --device mlx falls back cleanly to CPU without crashing
    out_pt = tmp_path / "online_mlx_fallback.pt"
    r = subprocess.run(
        [
            sys.executable, "train_online.py",
            "--game-mode", "dmp", "--output-mode", "probability",
            "--hidden", "8", "--num-episodes", "2",
            "--lr", "0.05", "--momentum", "0.5",
            "--device", "mlx", "--seed", "7",
            "--log-every", "0", "--save", str(out_pt),
        ],
        cwd=REPO, capture_output=True, text=True, timeout=60,
    )
    assert r.returncode == 0, r.stdout + r.stderr
    assert "falling back to --device cpu" in r.stdout
    assert out_pt.is_file()


def test_train_prob5_p10_opt_in_flags_cpu():
    """Opt-in epochs_per_round, replay_rounds, online_swa_tail work cleanly on CPU
    while default flags preserve exact parity."""
    torch.manual_seed(19)
    net_a = ProbNetwork(hidden_sizes=[16])
    net_b = ProbNetwork(hidden_sizes=[16])
    net_b.load_state_dict(net_a.state_dict())

    TP.train(
        net_a,
        num_episodes=6, lr=1e-3, end_lr=5e-4,
        episodes_per_round=3, batch_size=32, workers=1, device="cpu",
        oneply=False, pw_weight=1.0, use_mse=False, seed=42, log_every=0,
        save_path=None, save_every=0, warmup_cycles=0, c_collect=False,
    )
    TP.train(
        net_b,
        num_episodes=6, lr=1e-3, end_lr=5e-4,
        episodes_per_round=3, batch_size=32, workers=1, device="cpu",
        oneply=False, pw_weight=1.0, use_mse=False, seed=42, log_every=0,
        save_path=None, save_every=0, warmup_cycles=0, c_collect=False,
        epochs_per_round=2, replay_rounds=2, online_swa_tail=2,
    )
    # Opt-in flags change weights cleanly with finite outputs
    for p in net_b.parameters():
        assert torch.isfinite(p).all()
    diff = max((pa - pb).abs().max().item() for pa, pb in zip(net_a.parameters(), net_b.parameters()))
    assert diff > 0.0


def test_distill_pytorch_fused_adam_lr_clamp_and_async_autosave(tmp_path):
    assert distill._lr_at_step(1e-3, 1e-5, 100, 100, "linear") == pytest.approx(1e-5)
    assert distill._lr_at_step(1e-3, 1e-5, 100, 100, "cosine") == pytest.approx(1e-5)

    torch.manual_seed(7)
    teacher = ProbNetwork(hidden_sizes=[16])
    t_path = str(tmp_path / "t.pt")
    teacher.save(t_path)

    rng = np.random.default_rng(7)
    bank_path = str(tmp_path / "bank.npz")
    np.savez(
        bank_path,
        enc=rng.standard_normal((120, 196)).astype(np.float32),
        tgt=prob5_postprocess(torch.from_numpy(rng.uniform(0.05, 0.95, size=(120, 5)).astype(np.float32))).numpy(),
        game_mode="cubeless-prob5",
    )

    out_pt = str(tmp_path / "stu.pt")
    res = distill.main([
        "--resume", t_path,
        "--rows", bank_path,
        "--use-bank-targets",
        "--epochs", "3",
        "--batch", "32",
        "--lr", "2e-3",
        "--end-lr", "2e-4",
        "--lr-schedule", "cosine",
        "--val-frac", "0.2",
        "--device", "cpu",
        "--seed", "3",
        "--save-every-minutes", "0.00001",
        "--out", out_pt,
    ])
    assert os.path.isfile(res["saved_path"])
    assert math.isfinite(res["val_loss"]) and math.isfinite(res["val_mae"])
    # Timed autosave ran via AsyncCheckpointWriter
    autosaves = [p for p in os.listdir(tmp_path) if "_autosave_ep" in p]
    assert len(autosaves) >= 1


def test_distill_mlx_resident_split_unweighted_pipelined_and_bf16(tmp_path, monkeypatch):
    """End-to-end tools/distill.py --device mlx via fake-MLX shim exercises
    resident GPU split, unweighted fast path, CPU LR, pipelined train+val
    single mx.eval, and --amp-bf16."""
    mx, mnn, mopt = _make_fake_mlx()
    monkeypatch.setattr(mlx_trainer, "_import_mlx", lambda: (mx, mnn, mopt))
    monkeypatch.setenv("BG_MLX_SUPERSTEP_K", "4")

    torch.manual_seed(29)
    teacher = ProbNetwork(hidden_sizes=[16], raw_logits=True)
    t_path = str(tmp_path / "t.pt")
    teacher.save(t_path)

    rng = np.random.default_rng(29)
    bank_path = str(tmp_path / "bank.npz")
    np.savez(
        bank_path,
        enc=rng.standard_normal((160, 196)).astype(np.float32),
        tgt=prob5_postprocess(torch.from_numpy(rng.uniform(0.05, 0.95, size=(160, 5)).astype(np.float32))).numpy(),
        game_mode="cubeless-prob5",
    )

    out_cpu = str(tmp_path / "stu_cpu.pt")
    out_mlx = str(tmp_path / "stu_mlx.pt")
    out_bf16 = str(tmp_path / "stu_bf16.pt")
    common = [
        "--resume", t_path,
        "--rows", bank_path,
        "--use-bank-targets",
        "--epochs", "2",
        "--batch", "32",
        "--lr", "2e-3",
        "--end-lr", "2e-4",
        "--lr-schedule", "cosine",
        "--val-frac", "0.2",
        "--seed", "5",
    ]
    r_cpu = distill.main([*common, "--device", "cpu", "--out", out_cpu])
    r_mlx = distill.main([*common, "--device", "mlx", "--out", out_mlx])
    r_bf16 = distill.main([*common, "--device", "mlx", "--amp-bf16", "--out", out_bf16])

    assert abs(r_cpu["val_loss"] - r_mlx["val_loss"]) < 1e-4
    assert math.isfinite(r_bf16["val_loss"]) and os.path.isfile(r_bf16["saved_path"])


def test_round_phases_telemetry_reports_mlx_split(monkeypatch):
    """BG_ROUND_PHASES=1 records mx_copy, mx_gather, mx_steps on MLX runs."""
    mx, mnn, mopt = _make_fake_mlx()
    monkeypatch.setattr(mlx_trainer, "_import_mlx", lambda: (mx, mnn, mopt))
    monkeypatch.setenv("BG_ROUND_PHASES", "1")
    monkeypatch.setenv("BG_MLX_SUPERSTEP_K", "4")

    torch.manual_seed(3)
    td_net = TDNetwork(hidden_sizes=[16], output_mode="probability")
    td_metrics = {}
    tr = Trainer(TDAgent(td_net, device="cpu"), lr=1e-3, device="mlx")
    tr.train(
        DMPMode(), num_episodes=4, episodes_per_round=2,
        batch_size=32, workers=1, seed=9, log_every=0,
        c_collect=False, metrics_out=td_metrics,
    )
    assert "round_phases" in td_metrics and len(td_metrics["round_phases"]) == 2
    for ph in td_metrics["round_phases"]:
        assert {"mx_copy", "mx_gather", "mx_steps"}.issubset(ph.keys())

    p5_net = ProbNetwork(hidden_sizes=[16])
    p5_metrics = {}
    TP.train(
        p5_net,
        num_episodes=4, lr=1e-3, end_lr=5e-4,
        episodes_per_round=2, batch_size=32, workers=1, device="mlx",
        oneply=False, pw_weight=1.0, use_mse=False, seed=9, log_every=0,
        save_path=None, save_every=0, warmup_cycles=0, c_collect=False,
        metrics_out=p5_metrics,
    )
    assert "round_phases" in p5_metrics and len(p5_metrics["round_phases"]) == 2
    for ph in p5_metrics["round_phases"]:
        assert {"mx_copy", "mx_gather", "mx_steps"}.issubset(ph.keys())


# ── 4. Real neon ABI v6 integration & Native MLX Metal tests ────────────────


def test_real_neon_prewarm_reload_version_indexed_and_shared_counter():
    """Real libpuretd_neon.so ABI v6: prewarm_weights + reload_version,
    get_indexed() bit-exactness vs get_assembled(), and shared_counter mode."""
    from c_api import puretd_py as P
    if not os.path.isfile(P.lib_path("neon")):
        pytest.skip("libpuretd_neon.so not built")
    if not threaded_collect.supports_reload_version():
        pytest.skip("ABI v6 reload_version unavailable")

    torch.manual_seed(101)
    net = TDNetwork(
        hidden_sizes=[32, 16],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    mw1 = mlx_trainer.get_weights_memory(net)
    with torch.no_grad():
        net.fc_output.bias.add_(0.05)
    mw2 = mlx_trainer.get_weights_memory(net)

    tc = threaded_collect.ThreadedCollector(workers=4, backend="neon", arena_slots=2)
    try:
        # 1. prewarm_weights skips warm_mem_engine allocation on neon
        h_asm = tc.submit_round(
            mw1, 16, random.Random(55),
            oneply=False, jacoby=True, max_plies=1500,
            chunk_eps=4, use_arena=True, slot_idx=0,
        )
        e_asm, t_asm, d_asm, r_asm = h_asm.get_assembled()
        assert tc._warm_mem_engine is None  # zero-scratch prewarm_weights used!

        # 2. get_indexed() returns valid_idx matching get_assembled() bit-for-bit
        h_idx = tc.submit_round(
            mw1, 16, random.Random(55),
            oneply=False, jacoby=True, max_plies=1500,
            chunk_eps=4, use_arena=True, slot_idx=1,
        )
        e_buf, t_buf, v_idx, d_idx, r_idx = h_idx.get_indexed()
        assert d_idx == d_asm and r_idx == r_asm
        assert v_idx is not None
        assert np.array_equal(e_buf[v_idx], e_asm)
        assert np.array_equal(t_buf[v_idx], t_asm)

        # 3. Version swap + shared_counter atomic arena packing
        if threaded_collect.supports_shared_counter_collect():
            h_sc = tc.submit_round(
                mw2, 16, random.Random(77),
                oneply=False, jacoby=True, max_plies=1500,
                use_arena=True, slot_idx=0,
                collect_batch_games=4, shared_counter=True,
            )
            e_sc, t_sc, v_sc, d_sc, _ = h_sc.get_indexed()
            assert v_sc is None and d_sc >= 0
            assert e_sc is not None and e_sc.shape[1] == 200 and len(e_sc) == len(t_sc) > 0
            assert np.isfinite(e_sc).all() and np.isfinite(t_sc).all()
    finally:
        tc.close()


@pytest.mark.skipif(not _HAS_MLX, reason="MLX Metal GPU unavailable")
def test_native_mlx_superstep_k8_vs_k1_parity(monkeypatch):
    import mlx.core as mx

    torch.manual_seed(71)
    net_k8 = TDNetwork(
        hidden_sizes=[48, 24], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    net_k1 = TDNetwork(
        hidden_sizes=[48, 24], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    net_k1.load_state_dict(net_k8.state_dict())

    monkeypatch.setenv("BG_MLX_SUPERSTEP_K", "8")
    tr_k8 = mlx_trainer.MlxTDTrainer(net_k8, lr=1e-3, grad_clip=1.0)
    monkeypatch.setenv("BG_MLX_SUPERSTEP_K", "1")
    tr_k1 = mlx_trainer.MlxTDTrainer(net_k1, lr=1e-3, grad_clip=1.0)

    rng = np.random.default_rng(71)
    x = rng.standard_normal((700, 200)).astype(np.float32)
    y = rng.standard_normal(700).astype(np.float32)
    perm = rng.permutation(700).astype(np.int32)

    l8 = tr_k8.train_epoch(x, y, perm, batch_size=32)
    l1 = tr_k1.train_epoch(x, y, perm, batch_size=32)
    assert max(abs(a - b) for a, b in zip(l8, l1)) < 1e-5

    tr_k8.sync_to_torch(net_k8)
    tr_k1.sync_to_torch(net_k1)
    max_diff = max(
        (p1 - p2).abs().max().item()
        for p1, p2 in zip(net_k8.parameters(), net_k1.parameters())
    )
    assert max_diff < 2e-5
