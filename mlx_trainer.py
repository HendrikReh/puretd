"""MLX Apple Silicon GPU master trainers for PureTD (Phase 2B).

Provides compiled Metal GPU training steps (`mx.compile` with asynchronous
`mx.async_eval` pipelining and a single host-GPU sync per round/epoch) for
`TDNetwork` (`trainer.py` / `train_batch.py`), `ProbNetwork`
(`train_prob5.py`), and supervised / ExIt distillation (`tools/distill.py`),
plus compiled MLX GPU teacher labeling, while keeping the PyTorch network on
CPU as the canonical checkpoint / C-collector export container.

Key design details:
  - Lazy-imports `mlx` inside constructors / helpers so CPU / non-macOS runs
    never touch Metal.
  - Uses `Adam(..., bias_correction=True)` so optimizer updates match
    PyTorch `torch.optim.Adam` to float32 rounding (~1e-6).
  - Compiles full `batch_size` steps with `mx.compile(inputs=state,
    outputs=state)` and runs any trailing partial batch eagerly so the
    compiled Metal graph never recompiles on tail shapes.
  - Pre-gathers contiguous shuffled arrays once per epoch/round so inner
    minibatches are zero-copy contiguous slices.
  - Dispatches `mx.async_eval(...)` every `BG_MLX_EVAL_EVERY` steps (default
    16) to keep Metal command buffers streaming without host stalls, and
    performs a single `mx.eval(...)` barrier at round/epoch end.
  - Syncs updated weights back into the PyTorch `nn.Module` once per
    round over Apple Silicon unified memory (<0.3 ms for 4L/5L nets).
"""

from dataclasses import dataclass
import math
import os
import struct
import threading
from typing import List, Optional, Tuple, Union

import numpy as np
import torch


DEFAULT_EVAL_EVERY = 16

ACTIVATION_CODES = {
    "relu": 0,
    "sigmoid": 1,
    "tanh": 2,
    "leaky_relu": 3,
    "hardsigmoid": 4,
}

OUTPUT_MODE_CODES = {
    "probability": 0,
    "equity": 1,
    "prob5": 2,
}

_WEIGHT_VERSION_LOCK = threading.Lock()
_WEIGHT_VERSION_COUNTER = 0


def next_weight_version() -> int:
    """Return a strictly increasing process-wide weight version ID (> 0)."""
    global _WEIGHT_VERSION_COUNTER
    with _WEIGHT_VERSION_LOCK:
        _WEIGHT_VERSION_COUNTER += 1
        return _WEIGHT_VERSION_COUNTER


@dataclass(frozen=True)
class MemoryWeights:
    """In-memory contiguous float32 MLP weights + metadata for zero-disk C-API reload.

    `layers` is a tuple of `(W, b, act_code)` triples where `W` is C-contiguous
    float32 `(out_dim, in_dim)`, `b` is C-contiguous float32 `(out_dim,)`, and
    `act_code` matches `NN_ACTIVATION_*` (`0=relu..4=hardsigmoid`) for hidden
    layers and `1` (sigmoid) / `-1` (linear) for the output layer.
    """

    layers: Tuple[Tuple[np.ndarray, np.ndarray, int], ...]
    input_size: int
    hidden_sizes: Tuple[int, ...]
    output_size: int
    activation: str
    activation_id: int
    output_mode: str
    output_mode_id: int
    encoder_name: str
    version_id: int

    @property
    def shape_key(self) -> Tuple:
        """Structural identity key (excluding weights/version) for persistent Engines."""
        return (
            self.encoder_name,
            self.input_size,
            self.hidden_sizes,
            self.output_size,
            self.output_mode,
            self.activation,
        )


def _resolve_activation_id(activation: str) -> int:
    key = str(activation).lower()
    if key not in ACTIVATION_CODES:
        raise ValueError(
            f"Unsupported activation {activation!r}; expected one of {list(ACTIVATION_CODES)}"
        )
    return ACTIVATION_CODES[key]


def _resolve_output_mode_id(output_mode: str) -> int:
    key = str(output_mode).lower()
    if key not in OUTPUT_MODE_CODES:
        raise ValueError(
            f"Unsupported output_mode {output_mode!r}; expected one of {list(OUTPUT_MODE_CODES)}"
        )
    return OUTPUT_MODE_CODES[key]


def _output_layer_act_code(output_mode: str) -> int:
    return -1 if str(output_mode).lower() == "equity" else ACTIVATION_CODES["sigmoid"]


def _export_mlx_layers_memory(
    mx,
    mlx_layers,
    *,
    input_size: int,
    hidden_sizes: Tuple[int, ...],
    output_size: int,
    activation: str,
    output_mode: str,
    encoder_name: str,
) -> MemoryWeights:
    """Materialize MLX layers into contiguous float32 NumPy tuples in a single `mx.eval`."""
    arrs = []
    for m_layer in mlx_layers:
        arrs.append(m_layer.weight)
        arrs.append(m_layer.bias)
    if arrs:
        mx.eval(*arrs)
    act_id = _resolve_activation_id(activation)
    out_mode_id = _resolve_output_mode_id(output_mode)
    out_act = _output_layer_act_code(output_mode)
    n_layers = len(mlx_layers)
    layers_out = []
    for i, m_layer in enumerate(mlx_layers):
        # Explicit copy=True detaches from MLX unified buffers so pipelined
        # workers never observe mutated weights while the next round trains.
        w_np = np.array(m_layer.weight, dtype=np.float32, copy=True, order="C")
        b_np = np.array(m_layer.bias, dtype=np.float32, copy=True, order="C")
        layer_act = act_id if i < n_layers - 1 else out_act
        layers_out.append((w_np, b_np, layer_act))
    return MemoryWeights(
        layers=tuple(layers_out),
        input_size=int(input_size),
        hidden_sizes=tuple(int(h) for h in hidden_sizes),
        output_size=int(output_size),
        activation=str(activation).lower(),
        activation_id=act_id,
        output_mode=str(output_mode).lower(),
        output_mode_id=out_mode_id,
        encoder_name=str(encoder_name),
        version_id=next_weight_version(),
    )


def get_weights_memory(net) -> MemoryWeights:
    """Extract contiguous float32 NumPy `(W, b, act)` tuples + metadata +
    monotonic `version_id` from a PyTorch `TDNetwork` or `ProbNetwork`
    (CPU or GPU) for zero-disk C-API reload."""
    output_mode = str(getattr(net, "output_mode", "probability")).lower()
    is_prob5 = output_mode == "prob5"
    torch_layers = _torch_prob5_layers(net) if is_prob5 else _torch_td_layers(net)
    activation = str(getattr(net, "activation", "relu")).lower()
    act_id = _resolve_activation_id(activation)
    out_mode_id = _resolve_output_mode_id(output_mode)
    out_act = _output_layer_act_code(output_mode)
    input_size = int(getattr(net, "input_size", 196))
    hidden_sizes = tuple(int(h) for h in net.hidden_sizes)
    output_size = 5 if is_prob5 else 1
    encoder_name = str(getattr(net, "encoder_name", "perspective196"))

    n_layers = len(torch_layers)
    layers_out = []
    with torch.no_grad():
        for i, t_layer in enumerate(torch_layers):
            w_np = np.array(
                t_layer.weight.detach().cpu().numpy(),
                dtype=np.float32,
                copy=True,
                order="C",
            )
            b_np = np.array(
                t_layer.bias.detach().cpu().numpy(),
                dtype=np.float32,
                copy=True,
                order="C",
            )
            layer_act = act_id if i < n_layers - 1 else out_act
            layers_out.append((w_np, b_np, layer_act))
    return MemoryWeights(
        layers=tuple(layers_out),
        input_size=input_size,
        hidden_sizes=hidden_sizes,
        output_size=output_size,
        activation=activation,
        activation_id=act_id,
        output_mode=output_mode,
        output_mode_id=out_mode_id,
        encoder_name=encoder_name,
        version_id=next_weight_version(),
    )


def write_memory_weights_bgnn(mw: MemoryWeights, output_path: str) -> None:
    """Fallback serializer writing `MemoryWeights` in format-2 BGNV binary."""
    raw_enc = mw.encoder_name.encode("utf-8")
    if not raw_enc or len(raw_enc) >= 64:
        raise ValueError(f"Invalid encoder_name for BGNV header: {mw.encoder_name!r}")
    enc_field = raw_enc.ljust(64, b"\0")
    tmp = f"{output_path}.tmp"
    with open(tmp, "wb") as f:
        f.write(b"BGNV")
        f.write(struct.pack("<i", 2))
        f.write(enc_field)
        f.write(struct.pack("<iiii", len(mw.hidden_sizes), mw.input_size, mw.activation_id, mw.output_mode_id))
        for hs in mw.hidden_sizes:
            f.write(struct.pack("<i", hs))
        for w, b, _ in mw.layers:
            f.write(np.ascontiguousarray(w, dtype=np.float32).tobytes())
            f.write(np.ascontiguousarray(b, dtype=np.float32).tobytes())
    os.replace(tmp, output_path)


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


def _as_mx_f32(mx, arr):
    """Return a float32 `mx.array`, reusing already-resident MLX arrays."""
    if isinstance(arr, mx.array):
        return arr if arr.dtype == mx.float32 else arr.astype(mx.float32)
    return mx.array(np.ascontiguousarray(arr, dtype=np.float32))


def _as_mx_i32(mx, arr):
    """Return an int32 `mx.array`, reusing already-resident MLX arrays."""
    if isinstance(arr, mx.array):
        return arr if arr.dtype == mx.int32 else arr.astype(mx.int32)
    return mx.array(np.ascontiguousarray(arr, dtype=np.int32))


def _np_array_sig(arr: np.ndarray) -> Tuple:
    """Cheap O(1) signature to guard NumPy-to-MLX dataset caches."""
    n = arr.size
    if n == 0:
        sample = ()
    else:
        flat = arr.reshape(-1)
        sample = (float(flat[0]), float(flat[n // 2]), float(flat[-1]))
    return (arr.shape, str(arr.dtype), arr.__array_interface__["data"][0], sample)


def _prob5_postprocess_mx(mx, probs):
    """Clamp `(..., 5)` prob5 predictions to nested-event constraints."""
    p0 = probs[:, 0]
    p1 = mx.minimum(p0, probs[:, 1])
    p2 = mx.minimum(p1, probs[:, 2])
    p3 = mx.minimum(1.0 - p0, probs[:, 3])
    p4 = mx.minimum(p3, probs[:, 4])
    return mx.stack([p0, p1, p2, p3, p4], axis=-1)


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


def mlx_teacher_labels(
    teacher,
    x_data: Union[np.ndarray, "object"],
    *,
    chunk_size: int = 65536,
    return_mx: bool = False,
):
    """Evaluate a PyTorch teacher network (`TDNetwork` or `ProbNetwork`) on MLX GPU.

    Matches `tools.distill.teacher_labels`:
      - `ProbNetwork`: sigmoid (if `raw_logits`) + `prob5_postprocess` -> `(N, 5)` float32.
      - `TDNetwork`: forward (sigmoid for probability, linear for equity) -> `(N,)` float32.
    """
    mx, mnn, _ = _import_mlx()
    is_prob5 = getattr(teacher, "output_mode", None) == "prob5"
    n = int(x_data.shape[0]) if isinstance(x_data, mx.array) else len(x_data)
    if n == 0:
        empty = (
            mx.zeros((0, 5), dtype=mx.float32)
            if is_prob5 else mx.zeros((0,), dtype=mx.float32)
        )
        return empty if return_mx else np.asarray(empty, dtype=np.float32)

    out_dim = 5 if is_prob5 else 1
    dims = [int(teacher.input_size)] + [int(h) for h in teacher.hidden_sizes] + [out_dim]
    if is_prob5:
        final_sigmoid = True
        torch_layers = _torch_prob5_layers(teacher)
    else:
        final_sigmoid = getattr(teacher, "output_mode", "probability") != "equity"
        torch_layers = _torch_td_layers(teacher)

    model = _build_mlp_module(
        mx, mnn, dims, getattr(teacher, "activation", "relu"), final_sigmoid
    )
    _copy_torch_layers_to_mlx(mx, torch_layers, model.layers)
    mx.eval(model.state)

    def _fwd_eager(xb):
        out = model(xb)
        if is_prob5:
            return _prob5_postprocess_mx(mx, out)
        return out.squeeze(-1)

    compiled_fwd = mx.compile(_fwd_eager, inputs=model.state)
    is_mx_in = isinstance(x_data, mx.array)

    outs = []
    for i in range(0, n, chunk_size):
        end = min(i + chunk_size, n)
        if is_mx_in:
            xb = x_data[i:end]
            if xb.dtype != mx.float32:
                xb = xb.astype(mx.float32)
        else:
            xb = mx.array(np.ascontiguousarray(x_data[i:end], dtype=np.float32))
        y_chunk = compiled_fwd(xb) if (end - i == chunk_size) else _fwd_eager(xb)
        mx.async_eval(y_chunk)
        outs.append(y_chunk)

    y_all = mx.concatenate(outs, axis=0) if len(outs) > 1 else outs[0]
    mx.eval(y_all)
    if return_mx:
        return y_all
    return np.asarray(y_all, dtype=np.float32)


def _export_mlx_optimizer_state(mx, mopt, opt, n_layers: int) -> dict:
    """Export MLX Adam/SGD state into the portable `.resume.pt` format."""
    is_adam = isinstance(opt, mopt.Adam)
    is_sgd = isinstance(opt, mopt.SGD)
    opt_type = "adam" if is_adam else ("sgd" if is_sgd else type(opt).__name__.lower())

    step_arr = opt.state.get("step")
    layers_state = opt.state.get("layers", [])
    arrs_to_eval = []
    if step_arr is not None:
        arrs_to_eval.append(step_arr)
    for i in range(min(n_layers, len(layers_state))):
        ls = layers_state[i]
        for pname in ("weight", "bias"):
            ps = ls.get(pname, {})
            for k in ("m", "v"):
                if k in ps:
                    arrs_to_eval.append(ps[k])
    if arrs_to_eval:
        mx.eval(*arrs_to_eval)
    step_int = int(step_arr.item()) if step_arr is not None else 0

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

        self.input_size = int(net.input_size)
        self.hidden_sizes = tuple(int(h) for h in net.hidden_sizes)
        self.output_size = 1
        self.activation = str(getattr(net, "activation", "relu")).lower()
        self.output_mode = str(getattr(net, "output_mode", "probability")).lower()
        self.encoder_name = str(getattr(net, "encoder_name", "perspective196"))

        dims = [self.input_size] + list(self.hidden_sizes) + [1]
        final_sigmoid = self.output_mode != "equity"
        self.model = _build_mlp_module(
            mx, mnn, dims, self.activation, final_sigmoid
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

    def to_device_pool(self, pool_enc: np.ndarray, pool_tgt: np.ndarray):
        """Convert `(pool_enc, pool_tgt)` to resident float32 MLX arrays once
        per round (useful when `epochs_per_round > 1`)."""
        mx = self.mx
        x_mx = _as_mx_f32(mx, pool_enc)
        y_mx = _as_mx_f32(mx, pool_tgt)
        mx.async_eval(x_mx, y_mx)
        return x_mx, y_mx

    def sync_to_torch(self, net) -> None:
        _copy_mlx_layers_to_torch(self.mx, self.model.layers, _torch_td_layers(net))

    def export_weights_memory(self) -> MemoryWeights:
        """Export current MLX weights directly to contiguous float32 NumPy
        tuples with a monotonic `version_id` in a single `mx.eval(...)` —
        zero PyTorch copy and zero disk I/O."""
        return _export_mlx_layers_memory(
            self.mx,
            self.model.layers,
            input_size=self.input_size,
            hidden_sizes=self.hidden_sizes,
            output_size=self.output_size,
            activation=self.activation,
            output_mode=self.output_mode,
            encoder_name=self.encoder_name,
        )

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
        pool_enc,
        pool_tgt,
        perm,
        batch_size: int,
        *,
        return_batch_losses: bool = True,
    ) -> Union[List[float], Tuple[float, int]]:
        """Train one shuffled epoch over `(pool_enc, pool_tgt)`.

        Accepts NumPy arrays or already-resident MLX arrays.
        When `return_batch_losses=True` (default), returns the per-batch loss
        list via a single host sync at epoch end.
        When `return_batch_losses=False`, returns `(mean_loss, n_batches)`
        without transferring individual batch floats.
        """
        mx = self.mx
        n = int(perm.shape[0]) if isinstance(perm, mx.array) else len(perm)
        if n == 0:
            return [] if return_batch_losses else (0.0, 0)
        x_pool = _as_mx_f32(mx, pool_enc)
        y_pool = _as_mx_f32(mx, pool_tgt)
        perm_mx = _as_mx_i32(mx, perm)

        # Pre-gather contiguous shuffled arrays once per epoch so inner
        # minibatches are zero-copy slices instead of scattered gathers.
        x_shuf = x_pool[perm_mx]
        y_shuf = y_pool[perm_mx]
        mx.async_eval(x_shuf, y_shuf)

        step_compiled = self._get_compiled_step(batch_size)
        eval_every = self.eval_every
        pending = []
        loss_chunks = []
        n_batches = 0

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = x_shuf[start:end]
            yb = y_shuf[start:end]
            if end - start == batch_size:
                loss = step_compiled(xb, yb)
            else:
                loss = self._step_eager(xb, yb)
            pending.append(loss)
            n_batches += 1
            if len(pending) >= eval_every:
                chunk = (
                    mx.stack(pending)
                    if return_batch_losses
                    else mx.sum(mx.stack(pending))
                )
                mx.async_eval(self.state, chunk)
                loss_chunks.append(chunk)
                pending.clear()

        if pending:
            chunk = (
                mx.stack(pending)
                if return_batch_losses
                else mx.sum(mx.stack(pending))
            )
            loss_chunks.append(chunk)
            pending.clear()

        if return_batch_losses:
            all_losses = (
                mx.concatenate(loss_chunks, axis=0)
                if len(loss_chunks) > 1
                else loss_chunks[0]
            )
            mx.eval(self.state, all_losses)
            return np.asarray(all_losses, dtype=np.float32).tolist()

        stacked_sums = mx.stack(loss_chunks)
        mx.eval(self.state, stacked_sums)
        total_loss = float(np.asarray(stacked_sums, dtype=np.float64).sum())
        return total_loss / max(n_batches, 1), n_batches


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

        self.input_size = int(net.input_size)
        self.hidden_sizes = tuple(int(h) for h in net.hidden_sizes)
        self.output_size = 5
        self.activation = str(getattr(net, "activation", "relu")).lower()
        self.output_mode = "prob5"
        self.encoder_name = str(getattr(net, "encoder_name", "perspective196"))

        dims = [self.input_size] + list(self.hidden_sizes) + [5]
        raw_logits = bool(net.raw_logits)
        self.model = _build_mlp_module(
            mx, mnn, dims, self.activation, not raw_logits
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

    def export_weights_memory(self) -> MemoryWeights:
        """Export current MLX weights directly to contiguous float32 NumPy
        tuples with a monotonic `version_id` in a single `mx.eval(...)` —
        zero PyTorch copy and zero disk I/O."""
        return _export_mlx_layers_memory(
            self.mx,
            self.model.layers,
            input_size=self.input_size,
            hidden_sizes=self.hidden_sizes,
            output_size=self.output_size,
            activation=self.activation,
            output_mode=self.output_mode,
            encoder_name=self.encoder_name,
        )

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
        pool_enc,
        pool_tgt,
        perm,
        batch_size: int,
        *,
        return_batch_losses: bool = True,
    ) -> Union[Tuple[List[float], np.ndarray], Tuple[float, np.ndarray]]:
        """Train one shuffled round over `(pool_enc, pool_tgt)`.

        When `return_batch_losses=True` (default), returns
        `(batch_losses, per_out_avg)` via one host sync at round end.
        When `return_batch_losses=False`, returns `(avg_loss, per_out_avg)`
        without transferring individual batch floats.
        """
        mx = self.mx
        n = int(perm.shape[0]) if isinstance(perm, mx.array) else len(perm)
        if n == 0:
            z = np.zeros(5, dtype=np.float32)
            return ([], z) if return_batch_losses else (0.0, z)
        x_pool = _as_mx_f32(mx, pool_enc)
        y_pool = _as_mx_f32(mx, pool_tgt)
        perm_mx = _as_mx_i32(mx, perm)

        # Pre-gather contiguous shuffled arrays once per round.
        x_shuf = x_pool[perm_mx]
        y_shuf = y_pool[perm_mx]
        mx.async_eval(x_shuf, y_shuf)

        step_compiled = self._get_compiled_step(batch_size)
        eval_every = self.eval_every
        pending_l = []
        pending_p = []
        loss_chunks = []
        per_out_chunks = []
        n_batches = 0

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = x_shuf[start:end]
            yb = y_shuf[start:end]
            if end - start == batch_size:
                loss, per_out = step_compiled(xb, yb)
            else:
                loss, per_out = self._step_eager(xb, yb)
            pending_l.append(loss)
            pending_p.append(per_out)
            n_batches += 1
            if len(pending_l) >= eval_every:
                l_chunk = (
                    mx.stack(pending_l)
                    if return_batch_losses
                    else mx.sum(mx.stack(pending_l))
                )
                p_chunk = mx.sum(mx.stack(pending_p), axis=0)
                mx.async_eval(self.state, l_chunk, p_chunk)
                loss_chunks.append(l_chunk)
                per_out_chunks.append(p_chunk)
                pending_l.clear()
                pending_p.clear()

        if pending_l:
            l_chunk = (
                mx.stack(pending_l)
                if return_batch_losses
                else mx.sum(mx.stack(pending_l))
            )
            p_chunk = mx.sum(mx.stack(pending_p), axis=0)
            loss_chunks.append(l_chunk)
            per_out_chunks.append(p_chunk)
            pending_l.clear()
            pending_p.clear()

        p_all = mx.stack(per_out_chunks)
        if return_batch_losses:
            all_losses = (
                mx.concatenate(loss_chunks, axis=0)
                if len(loss_chunks) > 1
                else loss_chunks[0]
            )
            mx.eval(self.state, all_losses, p_all)
            batch_losses = np.asarray(all_losses, dtype=np.float32).tolist()
            per_out_sum = np.asarray(p_all, dtype=np.float64).sum(axis=0)
            per_out_avg = (per_out_sum / max(len(batch_losses), 1)).astype(np.float32)
            return batch_losses, per_out_avg

        l_all = mx.stack(loss_chunks)
        mx.eval(self.state, l_all, p_all)
        avg_loss = float(np.asarray(l_all, dtype=np.float64).sum()) / max(n_batches, 1)
        per_out_sum = np.asarray(p_all, dtype=np.float64).sum(axis=0)
        per_out_avg = (per_out_sum / max(n_batches, 1)).astype(np.float32)
        return avg_loss, per_out_avg


class MlxDistillTrainer:
    """Compiled MLX GPU supervised / ExIt distillation trainer for `tools/distill.py`.

    Supports both `TDNetwork` (weighted MSE) and `ProbNetwork` (weighted BCE /
    BCEWithLogits), per-step linear or cosine LR scheduling inside `mx.compile`,
    optional gradient norm clipping, cross-epoch resident dataset caching, and
    compiled held-out validation evaluation.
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
        self._compiled_evals = {}
        self._train_cache = None
        self._val_cache = None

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
        eq_w = mx.array([2.0, 1.0, 1.0, -1.0, -1.0], dtype=mx.float32)
        mx.eval(self.state, eq_w)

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

        def _eval_chunk_eager(xb, yb, wb):
            pred = self.model(xb)
            if is_prob5:
                if raw_logits:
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
                pp = _prob5_postprocess_mx(mx, probs)
                p_eq = mx.sum(pp * eq_w, axis=-1) - 1.0
                y_eq = mx.sum(yb * eq_w, axis=-1) - 1.0
                ae = mx.sum(mx.abs(p_eq - y_eq))
            else:
                pred1 = pred.squeeze(-1)
                per_row = mx.square(pred1 - yb)
                ae = mx.sum(mx.abs(pred1 - yb))
            l_chunk = mx.sum(per_row * wb)
            w_chunk = mx.sum(wb)
            return l_chunk, w_chunk, ae

        self._eval_chunk_eager = _eval_chunk_eager

    def _get_compiled_step(self, batch_size: int):
        if self._compiled_step is None or self._compiled_bs != batch_size:
            self._compiled_bs = batch_size
            self._compiled_step = self.mx.compile(
                self._step_eager, inputs=self.state, outputs=self.state
            )
        return self._compiled_step

    def _get_compiled_eval(self, chunk_len: int):
        fn = self._compiled_evals.get(chunk_len)
        if fn is None:
            if len(self._compiled_evals) >= 4:
                self._compiled_evals.clear()
            fn = self.mx.compile(self._eval_chunk_eager, inputs=self.model.state)
            self._compiled_evals[chunk_len] = fn
        return fn

    def to_device_arrays(self, x, y, w):
        """Convert `(x, y, w)` to resident float32 MLX arrays once."""
        mx = self.mx
        x_mx = _as_mx_f32(mx, x)
        y_mx = _as_mx_f32(mx, y)
        w_mx = _as_mx_f32(mx, w)
        mx.async_eval(x_mx, y_mx, w_mx)
        return x_mx, y_mx, w_mx

    def _resolve_dataset(self, cache_attr: str, x, y, w):
        mx = self.mx
        if isinstance(x, mx.array) and isinstance(y, mx.array) and isinstance(w, mx.array):
            return _as_mx_f32(mx, x), _as_mx_f32(mx, y), _as_mx_f32(mx, w)
        if isinstance(x, np.ndarray) and isinstance(y, np.ndarray) and isinstance(w, np.ndarray):
            cached = getattr(self, cache_attr)
            sig = (_np_array_sig(x), _np_array_sig(y), _np_array_sig(w))
            if (
                cached is not None
                and cached[0] is x
                and cached[1] is y
                and cached[2] is w
                and cached[3] == sig
            ):
                return cached[4]
            res = self.to_device_arrays(x, y, w)
            setattr(self, cache_attr, (x, y, w, sig, res))
            return res
        return _as_mx_f32(mx, x), _as_mx_f32(mx, y), _as_mx_f32(mx, w)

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
        x_train,
        y_train,
        w_train,
        order,
        batch_size: int,
    ) -> float:
        """Train one shuffled epoch; returns mean per-row weighted loss.

        Accepts NumPy arrays (cached across epochs) or already-resident MLX arrays.
        """
        mx = self.mx
        n = int(order.shape[0]) if isinstance(order, mx.array) else len(order)
        if n == 0:
            return float("nan")
        x_mx, y_mx, w_mx = self._resolve_dataset("_train_cache", x_train, y_train, w_train)
        ord_mx = _as_mx_i32(mx, order)

        # Pre-gather contiguous shuffled arrays once per epoch.
        x_shuf = x_mx[ord_mx]
        y_shuf = y_mx[ord_mx]
        w_shuf = w_mx[ord_mx]
        mx.async_eval(x_shuf, y_shuf, w_shuf)

        step_compiled = self._get_compiled_step(batch_size)
        eval_every = self.eval_every
        pending_full = []
        full_chunks = []
        tail_loss = None
        tail_sz = 0

        for start in range(0, n, batch_size):
            end = min(start + batch_size, n)
            xb = x_shuf[start:end]
            yb = y_shuf[start:end]
            wb = w_shuf[start:end]
            sz = end - start
            if sz == batch_size:
                loss = step_compiled(xb, yb, wb)
                pending_full.append(loss)
                if len(pending_full) >= eval_every:
                    chunk_sum = mx.sum(mx.stack(pending_full))
                    mx.async_eval(self.state, chunk_sum)
                    full_chunks.append(chunk_sum)
                    pending_full.clear()
            else:
                tail_loss = self._step_eager(xb, yb, wb)
                tail_sz = sz

        if pending_full:
            full_chunks.append(mx.sum(mx.stack(pending_full)))
            pending_full.clear()

        to_eval = [self.state]
        full_stacked = None
        if full_chunks:
            full_stacked = mx.stack(full_chunks)
            to_eval.append(full_stacked)
        if tail_loss is not None:
            to_eval.append(tail_loss)
        mx.eval(*to_eval)

        run_sum = 0.0
        if full_stacked is not None:
            run_sum += float(np.asarray(full_stacked, dtype=np.float64).sum()) * batch_size
        if tail_loss is not None:
            run_sum += float(tail_loss.item()) * tail_sz
        return run_sum / n

    def evaluate(
        self,
        x_val,
        y_val,
        w_val,
        chunk_size: int = 65536,
    ) -> Tuple[float, float]:
        """Return (weighted_val_loss, val_mae_x1000) on held-out rows.

        Accepts NumPy arrays (cached across epochs) or already-resident MLX arrays.
        """
        mx = self.mx
        x_mx, y_mx, w_mx = self._resolve_dataset("_val_cache", x_val, y_val, w_val)
        nv = int(x_mx.shape[0])
        if nv == 0:
            return float("nan"), float("nan")

        l_chunks = []
        w_chunks = []
        ae_chunks = []
        for i in range(0, nv, chunk_size):
            end = min(i + chunk_size, nv)
            xb = x_mx[i:end]
            yb = y_mx[i:end]
            wb = w_mx[i:end]
            eval_fn = self._get_compiled_eval(end - i)
            l_c, w_c, ae_c = eval_fn(xb, yb, wb)
            mx.async_eval(l_c, w_c, ae_c)
            l_chunks.append(l_c)
            w_chunks.append(w_c)
            ae_chunks.append(ae_c)

        l_all = mx.stack(l_chunks)
        w_all = mx.stack(w_chunks)
        ae_all = mx.stack(ae_chunks)
        mx.eval(l_all, w_all, ae_all)
        loss_num = float(np.asarray(l_all, dtype=np.float64).sum())
        w_tot = float(np.asarray(w_all, dtype=np.float64).sum())
        ae_sum = float(np.asarray(ae_all, dtype=np.float64).sum())
        return loss_num / max(w_tot, 1e-12), 1000.0 * ae_sum / nv
