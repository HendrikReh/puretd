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

import math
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


def _export_mlx_optimizer_state(mx, mopt, opt, n_layers: int) -> dict:
    """Export MLX Adam/SGD state into the portable `.resume.pt` format."""
    is_adam = isinstance(opt, mopt.Adam)
    is_sgd = isinstance(opt, mopt.SGD)
    opt_type = "adam" if is_adam else ("sgd" if is_sgd else type(opt).__name__.lower())

    step_arr = opt.state.get("step")
    if step_arr is not None:
        mx.eval(step_arr)
        step_int = int(step_arr.item())
    else:
        step_int = 0

    layers_state = opt.state.get("layers", [])
    arrs_to_eval = []
    for i in range(min(n_layers, len(layers_state))):
        ls = layers_state[i]
        for pname in ("weight", "bias"):
            ps = ls.get(pname, {})
            for k in ("m", "v"):
                if k in ps:
                    arrs_to_eval.append(ps[k])
    if arrs_to_eval:
        mx.eval(*arrs_to_eval)

    params_out = []
    for i in range(n_layers):
        ls = layers_state[i] if i < len(layers_state) else {}
        for pname in ("weight", "bias"):
            ps = ls.get(pname, {})
            if is_adam:
                m_arr = ps.get("m")
                v_arr = ps.get("v")
                params_out.append({
                    "step": step_int,
                    "m": torch.from_numpy(np.array(m_arr, dtype=np.float32, copy=True)) if m_arr is not None else None,
                    "v": torch.from_numpy(np.array(v_arr, dtype=np.float32, copy=True)) if v_arr is not None else None,
                })
            elif is_sgd:
                v_arr = ps.get("v")
                params_out.append({
                    "v": torch.from_numpy(np.array(v_arr, dtype=np.float32, copy=True)) if v_arr is not None else None,
                })
            else:
                params_out.append({})
    return {
        "type": opt_type,
        "step": step_int,
        "params": params_out,
    }


def _load_mlx_optimizer_state(mx, mopt, opt, model_layers, state_refs, opt_state: Optional[dict]) -> bool:
    """Restore portable `.resume.pt` Adam/SGD state into an MLX optimizer."""
    if not opt_state:
        return False
    saved_type = opt_state.get("type")
    saved_params = opt_state.get("params") or []
    is_adam = isinstance(opt, mopt.Adam)
    is_sgd = isinstance(opt, mopt.SGD)
    if is_adam and saved_type != "adam":
        return False
    if is_sgd and saved_type != "sgd":
        return False
    if len(saved_params) != 2 * len(model_layers):
        return False

    step_int = int(opt_state.get("step", 0))
    if "step" in opt.state:
        opt.state["step"] = mx.array(step_int, dtype=opt.state["step"].dtype)
    else:
        opt.state["step"] = mx.array(step_int, dtype=mx.uint64)

    layers_state = opt.state.get("layers", [])
    for i, layer in enumerate(model_layers):
        if i >= len(layers_state):
            break
        ls = layers_state[i]
        for j, pname in enumerate(("weight", "bias")):
            entry = saved_params[2 * i + j]
            ps = ls.get(pname)
            if ps is None:
                continue
            target_param = getattr(layer, pname)
            if is_adam:
                m = entry.get("m")
                v = entry.get("v")
                if m is not None and tuple(m.shape) == tuple(target_param.shape):
                    ps["m"] = mx.array(m.detach().cpu().numpy().astype(np.float32, copy=False))
                if v is not None and tuple(v.shape) == tuple(target_param.shape):
                    ps["v"] = mx.array(v.detach().cpu().numpy().astype(np.float32, copy=False))
            elif is_sgd:
                v = entry.get("v")
                if v is not None and tuple(v.shape) == tuple(target_param.shape):
                    ps["v"] = mx.array(v.detach().cpu().numpy().astype(np.float32, copy=False))
    mx.eval(state_refs)
    return True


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
        self.grad_clip = (
            float(grad_clip) if (grad_clip is not None and float(grad_clip) > 0.0) else None
        )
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

        clip_val = self.grad_clip

        def _step_eager(xb, yb):
            loss, grads = val_and_grad(self.model, xb, yb)
            if clip_val is not None:
                grads, _ = mopt.clip_grad_norm(grads, clip_val)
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

    def export_optimizer_state(self) -> dict:
        return _export_mlx_optimizer_state(
            self.mx, self.mopt, self.opt, len(self.model.layers)
        )

    def load_optimizer_state(self, opt_state: Optional[dict]) -> bool:
        ok = _load_mlx_optimizer_state(
            self.mx, self.mopt, self.opt, self.model.layers, self.state, opt_state
        )
        if ok:
            self._compiled_step = None
        return ok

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
        grad_clip: Optional[float] = None,
    ):
        mx, mnn, mopt = _import_mlx()
        self.mx = mx
        self.mnn = mnn
        self.mopt = mopt
        self.eval_every = _eval_every()
        self.grad_clip = (
            float(grad_clip) if (grad_clip is not None and float(grad_clip) > 0.0) else None
        )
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

        clip_val = self.grad_clip

        def _step_eager(xb, yb):
            (loss, per_out), grads = val_and_grad(self.model, xb, yb)
            if clip_val is not None:
                grads, _ = mopt.clip_grad_norm(grads, clip_val)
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

    def export_optimizer_state(self) -> dict:
        return _export_mlx_optimizer_state(
            self.mx, self.mopt, self.opt, len(self.model.layers)
        )

    def load_optimizer_state(self, opt_state: Optional[dict]) -> bool:
        ok = _load_mlx_optimizer_state(
            self.mx, self.mopt, self.opt, self.model.layers, self.state, opt_state
        )
        if ok:
            self._compiled_step = None
        return ok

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


class MlxDistillTrainer:
    """Compiled MLX GPU supervised / ExIt distillation trainer for `tools/distill.py`.

    Supports both `TDNetwork` (weighted MSE) and `ProbNetwork` (weighted BCE /
    BCEWithLogits), per-step linear or cosine LR scheduling inside `mx.compile`,
    optional gradient norm clipping, and held-out validation evaluation.
    """

    def __init__(
        self,
        net,
        *,
        lr: float,
        end_lr: float,
        total_steps: int,
        lr_schedule: str = "linear",
        grad_clip: Optional[float] = None,
    ):
        mx, mnn, mopt = _import_mlx()
        self.mx = mx
        self.mnn = mnn
        self.mopt = mopt
        self.eval_every = _eval_every()
        self.is_prob5 = getattr(net, "output_mode", None) == "prob5"
        self.raw_logits = bool(getattr(net, "raw_logits", False)) if self.is_prob5 else False
        self.grad_clip = (
            float(grad_clip) if (grad_clip is not None and float(grad_clip) > 0.0) else None
        )
        self._compiled_bs: Optional[int] = None
        self._compiled_step = None

        out_dim = 5 if self.is_prob5 else 1
        dims = [int(net.input_size)] + [int(h) for h in net.hidden_sizes] + [out_dim]
        if self.is_prob5:
            final_sigmoid = not self.raw_logits
            torch_layers = _torch_prob5_layers(net)
        else:
            final_sigmoid = getattr(net, "output_mode", "probability") != "equity"
            torch_layers = _torch_td_layers(net)

        self.model = _build_mlp_module(
            mx, mnn, dims, getattr(net, "activation", "relu"), final_sigmoid
        )
        _copy_torch_layers_to_mlx(mx, torch_layers, self.model.layers)

        lr0 = float(lr)
        lr1 = float(end_lr)
        denom = float(max(int(total_steps) - 1, 1))
        if lr_schedule == "cosine":
            def _lr_sched(step):
                frac = mx.minimum(step.astype(mx.float32) / denom, 1.0)
                return mx.array(lr1, dtype=mx.float32) + (
                    0.5 * (lr0 - lr1) * (1.0 + mx.cos(math.pi * frac))
                )
        elif lr_schedule == "linear":
            def _lr_sched(step):
                frac = mx.minimum(step.astype(mx.float32) / denom, 1.0)
                return mx.array(lr0, dtype=mx.float32) + (lr1 - lr0) * frac
        else:
            raise ValueError(f"MlxDistillTrainer: unsupported lr_schedule {lr_schedule!r}")

        self.opt = mopt.Adam(
            learning_rate=_lr_sched,
            betas=[0.9, 0.999],
            eps=1e-8,
            bias_correction=True,
        )
        self.opt.init(self.model.trainable_parameters())
        self.state = [self.model.state, self.opt.state]
        mx.eval(self.state)

        is_prob5 = self.is_prob5
        raw_logits = self.raw_logits
        clip_val = self.grad_clip

        def _weighted_loss(model, xb, yb, wb):
            pred = model(xb)
            if is_prob5:
                if raw_logits:
                    elem = (
                        mx.maximum(pred, 0.0)
                        - pred * yb
                        + mx.log1p(mx.exp(-mx.abs(pred)))
                    )
                else:
                    log_p = mx.maximum(mx.log(mx.maximum(pred, 1e-38)), -100.0)
                    log_1mp = mx.maximum(mx.log(mx.maximum(1.0 - pred, 1e-38)), -100.0)
                    elem = -(yb * log_p + (1.0 - yb) * log_1mp)
                per_row = mx.mean(elem, axis=-1)
            else:
                pred = pred.squeeze(-1)
                per_row = mx.square(pred - yb)
            w_sum = mx.maximum(mx.sum(wb), 1e-12)
            return mx.sum(per_row * wb) / w_sum

        self._loss_fn = _weighted_loss
        val_and_grad = mnn.value_and_grad(self.model, _weighted_loss)

        def _step_eager(xb, yb, wb):
            loss, grads = val_and_grad(self.model, xb, yb, wb)
            if clip_val is not None:
                grads, _ = mopt.clip_grad_norm(grads, clip_val)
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

    def sync_to_torch(self, net) -> None:
        torch_layers = (
            _torch_prob5_layers(net) if self.is_prob5 else _torch_td_layers(net)
        )
        _copy_mlx_layers_to_torch(self.mx, self.model.layers, torch_layers)

    def export_optimizer_state(self) -> dict:
        return _export_mlx_optimizer_state(
            self.mx, self.mopt, self.opt, len(self.model.layers)
        )

    def load_optimizer_state(self, opt_state: Optional[dict]) -> bool:
        ok = _load_mlx_optimizer_state(
            self.mx, self.mopt, self.opt, self.model.layers, self.state, opt_state
        )
        if ok:
            self._compiled_step = None
        return ok

    def current_lr(self) -> float:
        lr_arr = self.opt.learning_rate
        self.mx.eval(lr_arr)
        return float(lr_arr.item())

    def train_epoch(
        self,
        x_train: np.ndarray,
        y_train: np.ndarray,
        w_train: np.ndarray,
        order: np.ndarray,
        batch_size: int,
    ) -> float:
        """Train one shuffled epoch; returns mean per-row weighted loss."""
        mx = self.mx
        n = len(order)
        if n == 0:
            return float("nan")
        x_mx = mx.array(np.ascontiguousarray(x_train, dtype=np.float32))
        y_mx = mx.array(np.ascontiguousarray(y_train, dtype=np.float32))
        w_mx = mx.array(np.ascontiguousarray(w_train, dtype=np.float32))
        ord_mx = mx.array(np.ascontiguousarray(order, dtype=np.int32))
        step_compiled = self._get_compiled_step(batch_size)

        run_sum = 0.0
        pending = []
        pending_sizes: List[int] = []
        eval_every = self.eval_every

        def _flush():
            nonlocal run_sum
            if not pending:
                return
            stacked = mx.stack(pending)
            mx.eval(self.state, stacked)
            vals = np.asarray(stacked, dtype=np.float64)
            for v, sz in zip(vals, pending_sizes):
                run_sum += float(v) * sz
            pending.clear()
            pending_sizes.clear()

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            idx = ord_mx[start:end]
            xb = x_mx[idx]
            yb = y_mx[idx]
            wb = w_mx[idx]
            sz = end - start
            if sz == batch_size:
                loss = step_compiled(xb, yb, wb)
                pending.append(loss)
                pending_sizes.append(sz)
                if len(pending) >= eval_every:
                    _flush()
            else:
                _flush()
                loss = self._step_eager(xb, yb, wb)
                mx.eval(self.state, loss)
                run_sum += float(loss.item()) * sz

        _flush()
        return run_sum / n

    def evaluate(
        self,
        x_val: np.ndarray,
        y_val: np.ndarray,
        w_val: np.ndarray,
        chunk_size: int = 65536,
    ) -> Tuple[float, float]:
        """Return (weighted_val_loss, val_mae_x1000) on held-out rows."""
        mx = self.mx
        nv = len(x_val)
        if nv == 0:
            return float("nan"), float("nan")

        eq_w = mx.array([2.0, 1.0, 1.0, -1.0, -1.0], dtype=mx.float32)
        loss_num = 0.0
        w_tot = 0.0
        ae_sum = 0.0
        for i in range(0, nv, chunk_size):
            xb = mx.array(np.ascontiguousarray(x_val[i:i + chunk_size], dtype=np.float32))
            yb = mx.array(np.ascontiguousarray(y_val[i:i + chunk_size], dtype=np.float32))
            wb = mx.array(np.ascontiguousarray(w_val[i:i + chunk_size], dtype=np.float32))
            pred = self.model(xb)
            if self.is_prob5:
                if self.raw_logits:
                    elem = (
                        mx.maximum(pred, 0.0)
                        - pred * yb
                        + mx.log1p(mx.exp(-mx.abs(pred)))
                    )
                    probs = mx.sigmoid(pred)
                else:
                    log_p = mx.maximum(mx.log(mx.maximum(pred, 1e-38)), -100.0)
                    log_1mp = mx.maximum(mx.log(mx.maximum(1.0 - pred, 1e-38)), -100.0)
                    elem = -(yb * log_p + (1.0 - yb) * log_1mp)
                    probs = pred
                per_row = mx.mean(elem, axis=-1)
                # prob5_postprocess nested constraints
                p0 = probs[:, 0]
                p1 = mx.minimum(p0, probs[:, 1])
                p2 = mx.minimum(p1, probs[:, 2])
                p3 = mx.minimum(1.0 - p0, probs[:, 3])
                p4 = mx.minimum(p3, probs[:, 4])
                pp = mx.stack([p0, p1, p2, p3, p4], axis=-1)
                p_eq = mx.sum(pp * eq_w, axis=-1) - 1.0
                y_eq = mx.sum(yb * eq_w, axis=-1) - 1.0
                ae = mx.sum(mx.abs(p_eq - y_eq))
            else:
                pred1 = pred.squeeze(-1)
                per_row = mx.square(pred1 - yb)
                ae = mx.sum(mx.abs(pred1 - yb))
            l_chunk = mx.sum(per_row * wb)
            w_chunk = mx.sum(wb)
            mx.eval(l_chunk, w_chunk, ae)
            loss_num += float(l_chunk.item())
            w_tot += float(w_chunk.item())
            ae_sum += float(ae.item())
        return loss_num / max(w_tot, 1e-12), 1000.0 * ae_sum / nv
