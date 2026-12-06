"""MLX Apple Silicon GPU master trainers for PureTD (Phase 2B).

Provides compiled Metal GPU training steps (`mx.compile` with batched
`mx.eval`) for both `TDNetwork` (`trainer.py` / `train_batch.py`) and
`ProbNetwork` (`train_prob5.py`), while keeping the PyTorch network on
CPU as the canonical checkpoint / C-collector export container.

Key design details:
  - Lazy-imports `mlx` inside constructors so CPU / non-macOS runs never
    touch Metal.
  - Uses `Adam(..., bias_correction=True)` so optimizer updates match
    PyTorch `torch.optim.Adam` to float32 rounding (~1e-6).
  - Compiles full `batch_size` steps with `mx.compile(inputs=state,
    outputs=state)` and runs any trailing partial batch eagerly so the
    compiled Metal graph never recompiles on tail shapes.
  - Batches `mx.eval()` every `BG_MLX_EVAL_EVERY` steps (default 16) to
    amortize host-GPU sync overhead.
  - Syncs updated weights back into the PyTorch `nn.Module` once per
    round over Apple Silicon unified memory (<0.3 ms for 4L/5L nets).
"""

import os
from typing import List, Optional, Tuple

import numpy as np
import torch


DEFAULT_EVAL_EVERY = 16


def _eval_every() -> int:
    raw = os.environ.get("BG_MLX_EVAL_EVERY", "").strip()
    if not raw:
        return DEFAULT_EVAL_EVERY
    val = int(raw)
    if val <= 0:
        raise ValueError(f"BG_MLX_EVAL_EVERY must be > 0 (got {raw!r})")
    return val


def _import_mlx():
    try:
        import mlx.core as mx
        import mlx.nn as mnn
        import mlx.optimizers as mopt
    except Exception as e:
        raise RuntimeError(
            f"--device mlx requires Apple Silicon MLX with Metal access: {e}"
        ) from e
    return mx, mnn, mopt


def _make_activation(mx, mnn, name: str):
    key = name.lower()
    if key == "relu":
        return mnn.relu
    if key == "sigmoid":
        return mx.sigmoid
    if key == "tanh":
        return mx.tanh
    if key == "leaky_relu":
        return lambda x: mnn.leaky_relu(x, negative_slope=0.01)
    if key == "hardsigmoid":
        return lambda x: mx.clip(x / 6.0 + 0.5, 0.0, 1.0)
    raise ValueError(f"MlxTrainer: unsupported activation {name!r}")


def _build_mlp_module(mx, mnn, dims: List[int], activation: str, final_sigmoid: bool):
    act_fn = _make_activation(mx, mnn, activation)

    class _MlxMLP(mnn.Module):
        def __init__(self):
            super().__init__()
            self.layers = [
                mnn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)
            ]

        def __call__(self, x):
            for layer in self.layers[:-1]:
                x = act_fn(layer(x))
            x = self.layers[-1](x)
            if final_sigmoid:
                x = mx.sigmoid(x)
            return x

    return _MlxMLP()


def _copy_torch_layers_to_mlx(mx, torch_layers, mlx_layers) -> None:
    for t_layer, m_layer in zip(torch_layers, mlx_layers):
        m_layer.weight = mx.array(
            t_layer.weight.detach().cpu().numpy().astype(np.float32, copy=False)
        )
        m_layer.bias = mx.array(
            t_layer.bias.detach().cpu().numpy().astype(np.float32, copy=False)
        )


def _copy_mlx_layers_to_torch(mx, mlx_layers, torch_layers) -> None:
    arrs = []
    for m_layer in mlx_layers:
        arrs.append(m_layer.weight)
        arrs.append(m_layer.bias)
    mx.eval(*arrs)
    with torch.no_grad():
        for m_layer, t_layer in zip(mlx_layers, torch_layers):
            w_np = np.asarray(m_layer.weight, dtype=np.float32)
            b_np = np.asarray(m_layer.bias, dtype=np.float32)
            t_layer.weight.copy_(torch.from_numpy(w_np))
            t_layer.bias.copy_(torch.from_numpy(b_np))


def _torch_td_layers(net):
    return list(net.hidden_layers) + [net.fc_output]


def _torch_prob5_layers(net):
    return [m for m in net.trunk if isinstance(m, torch.nn.Linear)] + [net.head]


class MlxTDTrainer:
    """Compiled MLX GPU master trainer for `TDNetwork` (`trainer.py`)."""

    def __init__(
        self,
        net,
        *,
        lr: float,
        optimizer_cls: type = torch.optim.Adam,
        optimizer_kwargs: Optional[dict] = None,
        grad_clip: Optional[float] = None,
    ):
        mx, mnn, mopt = _import_mlx()
        self.mx = mx
        self.mnn = mnn
        self.mopt = mopt
        self.eval_every = _eval_every()
        self.grad_clip = grad_clip
        self._compiled_bs: Optional[int] = None
        self._compiled_step = None

        dims = [int(net.input_size)] + [int(h) for h in net.hidden_sizes] + [1]
        final_sigmoid = getattr(net, "output_mode", "probability") != "equity"
        self.model = _build_mlp_module(
            mx, mnn, dims, getattr(net, "activation", "relu"), final_sigmoid
        )
        _copy_torch_layers_to_mlx(mx, _torch_td_layers(net), self.model.layers)

        kwargs = dict(optimizer_kwargs or {})
        if optimizer_cls is torch.optim.Adam:
            betas = kwargs.get("betas", (0.9, 0.999))
            eps = kwargs.get("eps", 1e-8)
            self.opt = mopt.Adam(
                learning_rate=float(lr),
                betas=list(betas),
                eps=float(eps),
                bias_correction=True,
            )
        elif optimizer_cls is torch.optim.SGD:
            momentum = float(kwargs.get("momentum", 0.0))
            self.opt = mopt.SGD(learning_rate=float(lr), momentum=momentum)
        else:
            raise ValueError(
                f"MlxTDTrainer supports Adam and SGD (got {optimizer_cls.__name__})"
            )

        self.opt.init(self.model.trainable_parameters())
        self.state = [self.model.state, self.opt.state]
        mx.eval(self.state)

        def _loss_fn(model, xb, yb):
            pred = model(xb).squeeze(-1)
            # Matches td_agent.td_mse_loss: 0.5 * MSE
            return 0.5 * mx.mean(mx.square(pred - yb))

        val_and_grad = mnn.value_and_grad(self.model, _loss_fn)

        def _step_eager(xb, yb):
            loss, grads = val_and_grad(self.model, xb, yb)
            if grad_clip is not None:
                grads, _ = mopt.clip_grad_norm(grads, float(grad_clip))
            self.opt.update(self.model, grads)
            return loss

        self._step_eager = _step_eager

    def _get_compiled_step(self, batch_size: int):
        if self._compiled_step is None or self._compiled_bs != batch_size:
            self._compiled_bs = batch_size
            self._compiled_step = self.mx.compile(
                self._step_eager, inputs=self.state, outputs=self.state
            )
        return self._compiled_step

    def set_lr(self, lr: float) -> None:
        self.opt.learning_rate = float(lr)

    def sync_to_torch(self, net) -> None:
        _copy_mlx_layers_to_torch(self.mx, self.model.layers, _torch_td_layers(net))

    def train_epoch(
        self,
        pool_enc: np.ndarray,
        pool_tgt: np.ndarray,
        perm: np.ndarray,
        batch_size: int,
    ) -> List[float]:
        mx = self.mx
        n = len(perm)
        if n == 0:
            return []
        x_pool = mx.array(np.ascontiguousarray(pool_enc, dtype=np.float32))
        y_pool = mx.array(np.ascontiguousarray(pool_tgt, dtype=np.float32))
        perm_mx = mx.array(np.ascontiguousarray(perm, dtype=np.int32))
        step_compiled = self._get_compiled_step(batch_size)

        losses: List[float] = []
        pending = []
        eval_every = self.eval_every

        def _flush():
            if not pending:
                return
            stacked = mx.stack(pending)
            mx.eval(self.state, stacked)
            losses.extend(np.asarray(stacked, dtype=np.float32).tolist())
            pending.clear()

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = perm_mx[start:end]
            xb = x_pool[idx]
            yb = y_pool[idx]
            if end - start == batch_size:
                loss = step_compiled(xb, yb)
                pending.append(loss)
                if len(pending) >= eval_every:
                    _flush()
            else:
                _flush()
                loss = self._step_eager(xb, yb)
                mx.eval(self.state, loss)
                losses.append(float(loss.item()))

        _flush()
        return losses


class MlxProb5Trainer:
    """Compiled MLX GPU master trainer for `ProbNetwork` (`train_prob5.py`)."""

    def __init__(
        self,
        net,
        *,
        lr: float,
        pw_weight: float,
        use_mse: bool,
    ):
        mx, mnn, mopt = _import_mlx()
        self.mx = mx
        self.mnn = mnn
        self.mopt = mopt
        self.eval_every = _eval_every()
        self._compiled_bs: Optional[int] = None
        self._compiled_step = None

        dims = [int(net.input_size)] + [int(h) for h in net.hidden_sizes] + [5]
        raw_logits = bool(net.raw_logits)
        self.model = _build_mlp_module(
            mx, mnn, dims, getattr(net, "activation", "relu"), not raw_logits
        )
        _copy_torch_layers_to_mlx(mx, _torch_prob5_layers(net), self.model.layers)

        weights = mx.array(
            [float(pw_weight), 1.0, 1.0, 1.0, 1.0], dtype=mx.float32
        )
        self.opt = mopt.Adam(
            learning_rate=float(lr),
            betas=[0.9, 0.999],
            eps=1e-8,
            bias_correction=True,
        )
        self.opt.init(self.model.trainable_parameters())
        self.state = [self.model.state, self.opt.state]
        mx.eval(self.state, weights)

        def _loss_and_per_out(model, xb, yb):
            pred = model(xb)
            if raw_logits:
                # Numerically stable BCEWithLogits matching PyTorch.
                elem = (
                    mx.maximum(pred, 0.0)
                    - pred * yb
                    + mx.log1p(mx.exp(-mx.abs(pred)))
                )
            elif use_mse:
                elem = mx.square(pred - yb)
            else:
                # Matches PyTorch F.binary_cross_entropy log clamp (-100).
                log_p = mx.maximum(mx.log(mx.maximum(pred, 1e-38)), -100.0)
                log_1mp = mx.maximum(mx.log(mx.maximum(1.0 - pred, 1e-38)), -100.0)
                elem = -(yb * log_p + (1.0 - yb) * log_1mp)
            per_out = mx.mean(elem, axis=0)
            loss = mx.mean(per_out * weights)
            return loss, per_out

        val_and_grad = mnn.value_and_grad(self.model, _loss_and_per_out)

        def _step_eager(xb, yb):
            (loss, per_out), grads = val_and_grad(self.model, xb, yb)
            self.opt.update(self.model, grads)
            return loss, per_out

        self._step_eager = _step_eager

    def _get_compiled_step(self, batch_size: int):
        if self._compiled_step is None or self._compiled_bs != batch_size:
            self._compiled_bs = batch_size
            self._compiled_step = self.mx.compile(
                self._step_eager, inputs=self.state, outputs=self.state
            )
        return self._compiled_step

    def set_lr(self, lr: float) -> None:
        self.opt.learning_rate = float(lr)

    def sync_to_torch(self, net) -> None:
        _copy_mlx_layers_to_torch(self.mx, self.model.layers, _torch_prob5_layers(net))

    def train_round(
        self,
        pool_enc: np.ndarray,
        pool_tgt: np.ndarray,
        perm: np.ndarray,
        batch_size: int,
    ) -> Tuple[List[float], np.ndarray]:
        mx = self.mx
        n = len(perm)
        if n == 0:
            return [], np.zeros(5, dtype=np.float32)
        x_pool = mx.array(np.ascontiguousarray(pool_enc, dtype=np.float32))
        y_pool = mx.array(np.ascontiguousarray(pool_tgt, dtype=np.float32))
        perm_mx = mx.array(np.ascontiguousarray(perm, dtype=np.int32))
        step_compiled = self._get_compiled_step(batch_size)

        batch_losses: List[float] = []
        per_out_sum = np.zeros(5, dtype=np.float64)
        pending_l = []
        pending_p = []
        eval_every = self.eval_every

        def _flush():
            if not pending_l:
                return
            l_vec = mx.stack(pending_l)
            p_sum = mx.sum(mx.stack(pending_p), axis=0)
            mx.eval(self.state, l_vec, p_sum)
            batch_losses.extend(np.asarray(l_vec, dtype=np.float32).tolist())
            per_out_sum[:] += np.asarray(p_sum, dtype=np.float64)
            pending_l.clear()
            pending_p.clear()

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = perm_mx[start:end]
            xb = x_pool[idx]
            yb = y_pool[idx]
            if end - start == batch_size:
                loss, per_out = step_compiled(xb, yb)
                pending_l.append(loss)
                pending_p.append(per_out)
                if len(pending_l) >= eval_every:
                    _flush()
            else:
                _flush()
                loss, per_out = self._step_eager(xb, yb)
                mx.eval(self.state, loss, per_out)
                batch_losses.append(float(loss.item()))
                per_out_sum[:] += np.asarray(per_out, dtype=np.float64)

        _flush()
        per_out_avg = (per_out_sum / max(len(batch_losses), 1)).astype(np.float32)
        return batch_losses, per_out_avg
