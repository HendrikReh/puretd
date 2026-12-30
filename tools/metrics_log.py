"""Shared zero-dependency JSONL telemetry logger for PureTD training & eval tools.

Usage::

    from tools.metrics_log import MetricsLogger

    with MetricsLogger(args.metrics_log, tool="train_batch") as mlog:
        mlog.run_start(game_mode="cubeful-money", total_episodes=10000, ...)
        mlog.round(round=1, total_rounds=10, episodes=1000, ...)
        mlog.checkpoint(path="out_ep1000.pt", episodes=1000, round=1, kind="periodic")
        mlog.run_end(status="ok", elapsed_s=12.3)

When `path` is None, `MetricsLogger` checks the `BG_METRICS_LOG` environment
variable. If still unset or empty, all logging calls are silent no-ops.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import signal
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Sequence


ENV_METRICS_LOG = "BG_METRICS_LOG"
ENV_RUN_ID = "BG_RUN_ID"


def utc_iso() -> str:
    """Current UTC timestamp in ISO-8601 format with trailing 'Z'."""
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _sanitize(value: Any) -> Any:
    """Convert Python / NumPy / Path values into strict RFC-8259 JSON primitives."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): _sanitize(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize(v) for v in value]
    # Duck-type NumPy / Torch scalars & arrays without importing them.
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        return _sanitize(tolist())
    item = getattr(value, "item", None)
    if callable(item):
        try:
            return _sanitize(item())
        except Exception:
            pass
    return str(value)


class MetricsLogger:
    """Thread-safe, flushed JSONL event logger (no-op when disabled)."""

    def __init__(
        self,
        path: Optional[str | os.PathLike] = None,
        *,
        run_id: Optional[str] = None,
        tool: Optional[str] = None,
        auto_env: bool = True,
    ) -> None:
        if path is None and auto_env:
            env_path = os.environ.get(ENV_METRICS_LOG, "").strip()
            path = env_path or None
        elif path is not None:
            path_str = os.fspath(path)
            path = path_str.strip() if isinstance(path_str, str) else path_str
            if not path:
                path = None

        self.path: Optional[str] = str(path) if path else None
        self.enabled: bool = self.path is not None
        self.tool: Optional[str] = tool
        if run_id:
            self.run_id = str(run_id)
        else:
            env_rid = os.environ.get(ENV_RUN_ID, "").strip()
            if env_rid:
                self.run_id = env_rid
            else:
                prefix = tool or "run"
                stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
                self.run_id = f"{prefix}_{stamp}_{os.getpid()}"

        self._lock = threading.Lock()
        self._fp = None
        if self.enabled:
            parent = os.path.dirname(os.path.abspath(self.path))
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._fp = open(self.path, "a", encoding="utf-8")

    def log(self, event: str, **fields: Any) -> Dict[str, Any]:
        """Emit one flushed JSONL record for `event` and return the record dict."""
        if not self.enabled:
            return {"event": str(event)}

        record: Dict[str, Any] = {
            "ts": utc_iso(),
            "run_id": self.run_id,
            "event": str(event),
        }
        if event in ("run_start", "run_end") and os.environ.get("BG_EXECUTION_ID"):
            record["execution_id"] = os.environ["BG_EXECUTION_ID"]
        if self.tool is not None:
            record["tool"] = self.tool
        for k, v in fields.items():
            record[str(k)] = _sanitize(v)

        line = json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
        with self._lock:
            if self._fp is None or self._fp.closed:
                parent = os.path.dirname(os.path.abspath(self.path))
                if parent:
                    os.makedirs(parent, exist_ok=True)
                self._fp = open(self.path, "a", encoding="utf-8")
            self._fp.write(line)
            self._fp.flush()
        return record

    # ── Standard event helpers ───────────────────────────────────────

    def run_start(self, **fields: Any) -> Dict[str, Any]:
        return self.log("run_start", **fields)

    def round(self, **fields: Any) -> Dict[str, Any]:
        return self.log("round", **fields)

    def epoch(self, **fields: Any) -> Dict[str, Any]:
        return self.log("epoch", **fields)

    def progress(self, **fields: Any) -> Dict[str, Any]:
        return self.log("progress", **fields)

    def checkpoint(self, **fields: Any) -> Dict[str, Any]:
        return self.log("checkpoint", **fields)

    def eval(self, **fields: Any) -> Dict[str, Any]:
        return self.log("eval", **fields)

    def run_end(self, **fields: Any) -> Dict[str, Any]:
        return self.log("run_end", **fields)

    def close(self) -> None:
        with self._lock:
            if self._fp is not None and not self._fp.closed:
                try:
                    self._fp.flush()
                finally:
                    self._fp.close()
                self._fp = None

    def __enter__(self) -> "MetricsLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# ── Atomic sidecar resume state (.resume.pt) & InterruptGuard ────────

RESUME_STATE_VERSION = 1


def resume_sidecar_path(save_path: str | os.PathLike) -> str:
    """Canonical sidecar path `<save_path>.resume.pt` keeping `.pt` weights pure."""
    return f"{os.fspath(save_path)}.resume.pt"


def save_resume_state(path: str | os.PathLike, payload: Dict[str, Any]) -> str:
    """Atomically persist a resume sidecar via temp file + `os.replace`."""
    import torch

    dst = os.fspath(path)
    parent = os.path.dirname(os.path.abspath(dst))
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = f"{dst}.tmp.{os.getpid()}"
    try:
        torch.save(payload, tmp)
        os.replace(tmp, dst)
    except BaseException:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        raise
    return dst


def load_resume_state(path: str | os.PathLike) -> Dict[str, Any]:
    """Load and validate a `.resume.pt` sidecar (safe `weights_only=True`)."""
    import torch

    src = os.fspath(path)
    if not os.path.isfile(src):
        raise FileNotFoundError(f"Resume state not found: {src}")
    data = torch.load(src, map_location="cpu", weights_only=True)
    if not isinstance(data, dict) or data.get("version") != RESUME_STATE_VERSION:
        raise ValueError(
            f"Unsupported resume state file {src} (version={data.get('version') if isinstance(data, dict) else None!r})"
        )
    return data


def remove_resume_state(path: Optional[str | os.PathLike]) -> None:
    """Remove a `.resume.pt` sidecar after normal completion."""
    if not path:
        return
    try:
        os.remove(os.fspath(path))
    except FileNotFoundError:
        pass


def extract_model_meta(net) -> Dict[str, Any]:
    output_mode = str(getattr(net, "output_mode", "probability"))
    is_prob5 = output_mode == "prob5"
    return {
        "model_type": "prob5" if is_prob5 else "td",
        "hidden_sizes": [int(h) for h in net.hidden_sizes],
        "input_size": int(net.input_size),
        "activation": str(getattr(net, "activation", "relu")),
        "encoder_name": str(getattr(net, "encoder_name", "perspective196")),
        "output_mode": output_mode,
        "raw_logits": bool(getattr(net, "raw_logits", False)) if is_prob5 else False,
    }


def build_network_from_meta(meta: Dict[str, Any]):
    """Construct a fresh `TDNetwork` or `ProbNetwork` matching `model_meta`."""
    from model import ProbNetwork, TDNetwork

    if meta.get("model_type") == "prob5" or meta.get("output_mode") == "prob5":
        return ProbNetwork(
            hidden_sizes=list(meta["hidden_sizes"]),
            input_size=int(meta.get("input_size", 196)),
            activation=str(meta.get("activation", "relu")),
            encoder_name=str(meta.get("encoder_name", "perspective196")),
            raw_logits=bool(meta.get("raw_logits", False)),
        )
    return TDNetwork(
        hidden_sizes=list(meta["hidden_sizes"]),
        input_size=int(meta.get("input_size", 196)),
        activation=str(meta.get("activation", "relu")),
        encoder_name=str(meta.get("encoder_name", "perspective196")),
        output_mode=str(meta.get("output_mode", "probability")),
    )


def validate_resume_model_meta(net, resume_state: Dict[str, Any], path: str) -> None:
    meta = resume_state.get("model_meta") or {}
    cur = extract_model_meta(net)
    for key in ("model_type", "hidden_sizes", "input_size", "activation", "encoder_name", "output_mode", "raw_logits"):
        if key in meta and meta[key] != cur[key]:
            raise ValueError(
                f"Resume state {path} mismatches model {key}: "
                f"resume has {meta[key]!r}, current model has {cur[key]!r}"
            )


def extract_torch_optimizer_state(optimizer, net) -> Dict[str, Any]:
    """Export portable PyTorch Adam/SGD state ordered by `net.parameters()`."""
    import torch

    if optimizer is None:
        return {"type": "none", "step": 0, "params": []}

    is_adam = isinstance(optimizer, torch.optim.Adam)
    is_sgd = isinstance(optimizer, torch.optim.SGD)
    opt_type = "adam" if is_adam else ("sgd" if is_sgd else type(optimizer).__name__.lower())

    params_out: List[Dict[str, Any]] = []
    max_step = 0
    for p in net.parameters():
        st = optimizer.state.get(p, {})
        if is_adam:
            step_val = st.get("step", 0)
            if isinstance(step_val, torch.Tensor):
                step_int = int(step_val.item())
            else:
                step_int = int(step_val)
            max_step = max(max_step, step_int)
            m = st.get("exp_avg")
            v = st.get("exp_avg_sq")
            params_out.append({
                "step": step_int,
                "m": m.detach().cpu().to(torch.float32).clone() if m is not None else None,
                "v": v.detach().cpu().to(torch.float32).clone() if v is not None else None,
            })
        elif is_sgd:
            buf = st.get("momentum_buffer")
            params_out.append({
                "v": buf.detach().cpu().to(torch.float32).clone() if buf is not None else None,
            })
        else:
            params_out.append({})

    return {
        "type": opt_type,
        "step": int(max_step),
        "params": params_out,
    }


def apply_torch_optimizer_state(optimizer, net, opt_state: Optional[Dict[str, Any]]) -> bool:
    """Restore portable Adam/SGD state into a PyTorch optimizer. Returns True if applied."""
    import torch

    if optimizer is None or not opt_state:
        return False
    saved_type = opt_state.get("type")
    saved_params = opt_state.get("params") or []
    net_params = list(net.parameters())
    if len(saved_params) != len(net_params):
        return False

    is_adam = isinstance(optimizer, torch.optim.Adam)
    is_sgd = isinstance(optimizer, torch.optim.SGD)
    if is_adam and saved_type != "adam":
        return False
    if is_sgd and saved_type != "sgd":
        return False

    global_step = int(opt_state.get("step", 0))
    for p, entry in zip(net_params, saved_params):
        if is_adam:
            m = entry.get("m")
            v = entry.get("v")
            step_int = int(entry.get("step", global_step))
            if m is None or v is None or step_int <= 0:
                continue
            if tuple(m.shape) != tuple(p.shape) or tuple(v.shape) != tuple(p.shape):
                continue
            # PyTorch Adam stores step as a 0-D float32 tensor on CPU (or device for fused).
            pg0 = optimizer.param_groups[0] if optimizer.param_groups else {}
            step_dev = p.device if pg0.get("fused") else torch.device("cpu")
            optimizer.state[p] = {
                "step": torch.tensor(float(step_int), dtype=torch.float32, device=step_dev),
                "exp_avg": m.to(device=p.device, dtype=p.dtype).clone(),
                "exp_avg_sq": v.to(device=p.device, dtype=p.dtype).clone(),
            }
        elif is_sgd:
            v = entry.get("v")
            if v is not None and tuple(v.shape) == tuple(p.shape):
                optimizer.state[p] = {
                    "momentum_buffer": v.to(device=p.device, dtype=p.dtype).clone(),
                }
    return True


def build_resume_payload(
    *,
    tool: str,
    net,
    optimizer_state: Dict[str, Any],
    schedule: Dict[str, Any],
    paths: Dict[str, Any],
    train_params: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble canonical version-1 `.resume.pt` payload."""
    return {
        "version": RESUME_STATE_VERSION,
        "tool": str(tool),
        "saved_at": utc_iso(),
        "model_state_dict": {
            k: v.detach().cpu().clone() for k, v in net.state_dict().items()
        },
        "model_meta": extract_model_meta(net),
        "optimizer_state": optimizer_state,
        "schedule": dict(schedule),
        "paths": dict(paths),
        "train_params": dict(train_params or {}),
    }


class InterruptGuard:
    """Graceful SIGINT/SIGTERM catcher for training & distillation loops.

    First signal sets `.requested = True` and prints a short status line so the
    loop finishes the current step/round and flushes an atomic interrupt
    checkpoint + `.resume.pt` sidecar. A second signal restores default abort.
    Safe no-op on non-main threads.
    """

    def __init__(self, label: str = "training") -> None:
        self.label = label
        self.requested: bool = False
        self.signum: Optional[int] = None
        self._prev: Dict[int, Any] = {}

    def _handle(self, signum: int, _frame: Any) -> None:
        if not self.requested:
            self.requested = True
            self.signum = signum
            try:
                sig_name = signal.Signals(signum).name
            except Exception:
                sig_name = str(signum)
            print(
                f"\n[{self.label}] Received {sig_name} -- finishing current step "
                f"and saving interrupt checkpoint + .resume.pt...",
                flush=True,
            )
            # Second signal falls back to OS default so user can always force-abort.
            try:
                signal.signal(signum, signal.SIG_DFL)
            except (ValueError, OSError):
                pass

    def __enter__(self) -> "InterruptGuard":
        if threading.current_thread() is not threading.main_thread():
            return self
        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                self._prev[sig] = signal.signal(sig, self._handle)
            except (ValueError, OSError):
                pass
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        for sig, prev in self._prev.items():
            try:
                signal.signal(sig, prev)
            except (ValueError, OSError):
                pass
        self._prev.clear()

