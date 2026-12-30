"""Safe allowlisted job launcher, M4 Pro hardware estimator & linter, and SSE broadcaster.

Strictly zero `shell=True` execution; every launched command is built from an
explicit allowlisted tool registry with validated arguments.
"""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import queue
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from typing import Any

from .. import suite_queue
from . import label_bank, lifecycle
from .paths import OUTPUTS, confined, job_path, safe_run, valid_id
from .advisor import POWER_PROFILES
from .registry import (
    compute_l2_footprint,
    compute_params,
    inspect_checkpoint,
    parse_metrics_jsonl,
    read_run_detail,
    recommended_collect_workers,
    reconcile_job,
    worker_reported_pause,
)

GRACEFUL_STOP_TIMEOUT_S = 20.0
ONEPLY_GRACEFUL_STOP_TIMEOUT_S = 60.0
AUTO_EVAL_CONCURRENT_MAX_WORKERS = 4
DEFAULT_CORUN_MLX_CACHE_LIMIT_MB = 4096


ALLOWED_TOOLS = frozenset(OUTPUTS)

CPU_HEAVY_TOOLS: frozenset[str] = frozenset({
    "train_batch",
    "train_prob5",
    "collect_positions",
    "label_bank",
    "variance",
    "play_models",
})

GPU_HEAVY_TOOLS: frozenset[str] = frozenset({
    "train_batch",
    "train_prob5",
    "distill",
})

# Backward-compatible union of all resource-heavy tools
HEAVY_TOOLS: frozenset[str] = CPU_HEAVY_TOOLS | GPU_HEAVY_TOOLS


def _extract_cli_flag(tokens: list[str], flag: str) -> str | None:
    """Return value for `--flag val` or `--flag=val` in a tokenized command."""
    prefix = flag + "="
    for idx, tok in enumerate(tokens):
        if tok == flag and idx + 1 < len(tokens):
            return tokens[idx + 1]
        if tok.startswith(prefix):
            return tok[len(prefix):]
    return None


def _job_resource_classes(
    tool: str,
    cmd: list[str] | tuple[str, ...] | str | None = None,
) -> frozenset[str]:
    """Classify the compute resources (`cpu` / `gpu`) claimed by a job.

    - `distill` on `--device mlx` (or default Apple Silicon MLX) claims `{"gpu"}` only,
      allowing concurrent CPU-bound `label_bank`, `collect_positions`, `variance`,
      `play_models`, or 1-ply training without artificial HTTP 409 conflicts.
    - `distill` on `--device cpu` claims `{"cpu"}`.
    - `train_batch` / `train_prob5`:
      - 0-ply with `--device mlx` claims `{"cpu", "gpu"}`.
      - 1-ply (`--oneply` or `--plies 1`) is ~96% CPU NEON with only brief end-of-round
        MLX steps, so it claims `{"cpu"}` (allowing GPU-only `distill --device mlx` to run
        concurrently).
      - `--device cpu` claims `{"cpu"}`.
    - `label_bank`, `collect_positions`, `variance`, `play_models` claim `{"cpu"}`.
    - Lightweight utilities (`export_bgnv`, `average_checkpoints`) claim no locks.
    """
    t = str(tool or "").strip()
    if t not in HEAVY_TOOLS:
        return frozenset()

    if cmd is None:
        tokens: list[str] = []
    elif isinstance(cmd, str):
        try:
            tokens = shlex.split(cmd)
        except ValueError:
            tokens = cmd.split()
    else:
        tokens = [str(x) for x in cmd]

    default_dev = "mlx" if sys.platform == "darwin" else "cpu"
    device = (_extract_cli_flag(tokens, "--device") or default_dev).strip().lower()
    uses_gpu = device in ("mlx", "mps", "cuda")

    if t == "distill":
        return frozenset({"gpu"}) if uses_gpu else frozenset({"cpu"})

    if t in ("train_batch", "train_prob5"):
        plies_raw = _extract_cli_flag(tokens, "--plies")
        is_oneply = ("--oneply" in tokens) or (
            plies_raw is not None and plies_raw.strip() not in ("", "0")
        )
        if uses_gpu and not is_oneply:
            return frozenset({"cpu", "gpu"})
        return frozenset({"cpu"})

    if t in CPU_HEAVY_TOOLS:
        return frozenset({"cpu"})
    if t in GPU_HEAVY_TOOLS:
        return frozenset({"gpu"})
    return frozenset()

# Environment variable keys permitted via env_overrides (strict allowlist)
ALLOWED_ENV_KEYS: frozenset[str] = frozenset({
    "BG_COLLECT_CHUNK_EPS",
    "BG_COLLECT_THREADS",
    "BG_EVAL_QOS",
    "BG_MLX_CACHE_LIMIT_MB",
    "BG_MLX_EVAL_EVERY",
    "BG_MLX_SUPERSTEP_K",
    "BG_ROUND_PHASES",
    "BG_ROUND_TIMING",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "RAYON_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
})


_CHOICES = {
    "device": ("cpu", "mlx"),
    "backend": ("auto", "neon", "rust", "ref", "cblas", "torch"),
    "c_collect_backend": ("neon", "cblas", "ref", "simd", "torch"),
    "game_mode": ("dmp", "cubeful-money", *label_bank.PROB5_MODES),
    "mode": ("cubeful", *label_bank.PROB5_MODES),
    "lr_schedule": ("linear", "cosine"),
}

_SWITCHES = frozenset("""
    allow_concurrent auto_resume caffeinate check_inputs expand include_siblings oneply
    oneply_acting pipeline_collect use_bank_targets warm_start_cubeful
""".split())
_NUMBERS = frozenset("""
    auto_eval_pairs auto_eval_workers batch_size boltzmann_temp cube_plies end_lr episodes
    episodes_per_round epochs epochs_per_round expand_noise_std games grad_clip lr pair_start
    pairs plies1 plies2 save_every save_every_minutes seed warmup_cycles workers
""".split())
_FIELDS = _SWITCHES.union(_NUMBERS, _CHOICES, label_bank.RECIPE_KEYS, """
    tool auto_eval_backend auto_eval_kinds auto_eval_ref auto_eval_side2
    bank_path ckpts depends_on env_overrides hidden post_checkpoint_eval reference
    reservation resumed_from resume_state_path run_id side1 side2 stage_id teacher_ckpt
""".split())


def _invalid_option(payload):
    if payload.keys() - _FIELDS:
        return "Unknown job option"
    for key in ("run_id", "resumed_from"):
        if payload.get(key) not in (None, "") and not valid_id(payload[key]):
            return f"Invalid {key}"
    for key in payload.keys() & _SWITCHES:
        if type(payload[key]) is not bool:
            return f"Expected a boolean for {key}"
    for key, choices in _CHOICES.items():
        if payload.get(key) not in (None, "", *choices):
            return f"Unsupported {key}"
    for key in payload.keys() & _NUMBERS:
        value = payload[key]
        if value in (None, ""):
            continue
        try:
            if key == "cube_plies" and isinstance(value, bool):
                continue
            number = float(value)
            if isinstance(value, bool) or not math.isfinite(number) or abs(number) > 2**64:
                return f"Invalid {key}"
        except (ValueError, TypeError, OverflowError):
            return f"Invalid {key}"
    if not isinstance(payload.get("ckpts", []), (list, str)):
        return "Expected a list of checkpoints"
    env = payload.get("env_overrides", {})
    if not isinstance(env, dict) or env.keys() - ALLOWED_ENV_KEYS:
        return "Unsupported environment override"
    for key, value in env.items():
        if key == "BG_EVAL_QOS":
            if value not in ("utility", "default", "background"):
                return "Invalid evaluation QoS"
        elif not re.fullmatch(r"[0-9]{1,9}", str(value)):
            return f"Invalid {key}"
    return None


def _parse_hidden(raw: Any, fallback: list[int] | None = None) -> tuple[list[int], str | None]:
    if raw is None or raw == "":
        return list(fallback or [512, 512, 256, 256]), None
    if isinstance(raw, list):
        try:
            vals = [int(x) for x in raw if str(x).strip() != ""]
        except (ValueError, TypeError):
            return [], f"Invalid hidden layer specification: {raw!r}"
    elif isinstance(raw, str):
        parts = [p.strip() for p in raw.replace("[", "").replace("]", "").split(",") if p.strip()]
        try:
            vals = [int(x) for x in parts]
        except ValueError:
            return [], f"Invalid hidden layer specification: {raw!r}"
    else:
        return [], f"Invalid hidden layer type: {type(raw).__name__}"
    if not vals or any(v <= 0 or v > 4096 for v in vals):
        return [], f"Hidden widths must be positive integers <= 4096, got {vals!r}"
    return vals, None


def _format_duration(hours: float | None) -> str:
    if hours is None:
        return "—"
    secs = hours * 3600.0
    if secs < 60:
        return f"~{max(1, int(round(secs)))} s"
    if secs < 3600:
        return f"~{secs / 60.0:.1f} min"
    if hours < 48:
        return f"~{hours:.1f} h"
    return f"~{hours / 24.0:.1f} d ({hours:.0f} h)"


def _python_bin(repo_root: Path, use_rust_venv: bool = False) -> str:
    if use_rust_venv:
        rp = repo_root / "rust" / "puretd-py" / ".venv" / "bin" / "python"
        if rp.is_file():
            return str(rp)
    vp = repo_root / ".venv" / "bin" / "python"
    if vp.is_file():
        return str(vp)
    return sys.executable


def _format_cli(argv: list[str], env: dict[str, str], repo_root: Path) -> str:
    root_prefix = str(repo_root) + "/"
    pretty_argv = [a[len(root_prefix):] if a.startswith(root_prefix) else a for a in argv]
    env_prefix = " ".join(f"{k}={shlex.quote(v)}" for k, v in sorted(env.items()))
    cmd_str = " ".join(shlex.quote(a) for a in pretty_argv)
    return f"{env_prefix} {cmd_str}".strip() if env_prefix else cmd_str


# ---------------------------------------------------------------------------
# Hardware Estimator, Safety Linter & Safe Command Builder
# ---------------------------------------------------------------------------


def estimate_job(
    repo_root: Path,
    payload: dict[str, Any],
    *,
    metrics_log_path: str | None = None,
    strict_inputs: bool = False,
) -> dict[str, Any]:
    """Validate payload, build safe argv/env, estimate M4 Pro runtime & L2 footprint, and lint traps."""
    errors: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []

    tool = str(payload.get("tool") or "").strip()
    option_error = _invalid_option(payload)
    if tool not in ALLOWED_TOOLS:
        errors.append({
            "code": "disallowed_tool",
            "message": f"Tool {tool!r} is not in allowlist: {sorted(ALLOWED_TOOLS)}",
        })
    elif option_error:
        errors.append({"code": "invalid_option", "message": option_error})
    else:
        eval_config, eval_error = _parse_post_checkpoint_eval(payload, repo_root, tool)
        if eval_error:
            errors.append({"code": "invalid_option", "message": eval_error})
    if errors:
        return {
            "ok": False,
            "tool": tool,
            "argv": [],
            "command": "",
            "env": {},
            "params": 0,
            "hidden_sizes": [],
            "input_size": 0,
            "output_size": 0,
            "l2_mb_10t": 0.0,
            "l2_budget_mb": 16.0,
            "l2_pct": 0.0,
            "l2_verdict": "green",
            "chunk_rows": 144,
            "est_ep_per_sec": None,
            "est_items_per_sec": None,
            "wall_clock_hours": None,
            "wall_clock_label": "—",
            "bottleneck": "—",
            "warnings": warnings,
            "errors": errors,
            "resources": [],
            "auto_resume": bool(payload.get("auto_resume", True)),
            "save_every_minutes": 15.0,
        }

    game_mode = str(payload.get("game_mode") or ("cubeless-money" if tool == "train_prob5" else "cubeful-money")).strip()
    if game_mode == "cubeless_prob5":
        game_mode = "cubeless-money"
    is_prob5 = (tool == "train_prob5") or (game_mode == "cubeless-money" and "prob5" in str(payload.get("base_ckpt") or payload.get("teacher_ckpt") or ""))
    if tool == "label_bank":
        is_prob5 = (payload.get("mode") or game_mode) in label_bank.PROB5_MODES
    is_cubeful = game_mode == "cubeful-money" and not is_prob5

    def checked_path(raw, role="model"):
        path, err = job_path(raw, repo_root, role)
        if err:
            errors.append({"code": "invalid_path", "message": err})
        return path

    base_ckpt = checked_path(payload.get("base_ckpt"), "binary" if tool == "label_bank" else "model")
    teacher_ckpt = checked_path(payload.get("teacher_ckpt"))
    bank_path = checked_path(payload.get("bank_path"), "bank")
    save_path = checked_path(payload.get("save_path"), OUTPUTS[tool])
    resume_state_path = checked_path(payload.get("resume_state_path"), "resume")
    if metrics_log_path:
        metrics = Path(metrics_log_path)
        if (len(metrics.parts) != 3 or metrics.parts[0] != "runs" or metrics.name != "metrics.jsonl"
                or not safe_run(repo_root, metrics.parent.name)):
            errors.append({"code": "invalid_path", "message": "Invalid run directory"})

    def output(default):
        return save_path or checked_path(default, OUTPUTS[tool]) or ""

    default_model = "best_models/experimental/cubeful_money_768_768_256_256_256.pt"

    # Inspect base checkpoint metadata if present on disk
    base_meta: dict[str, Any] | None = None
    if base_ckpt and base_ckpt.endswith(".pt") and (repo_root / base_ckpt).is_file():
        try:
            base_meta = inspect_checkpoint(repo_root / base_ckpt)
        except Exception:
            base_meta = None

    fallback_hidden = base_meta["hidden_sizes"] if base_meta else [512, 512, 256, 256]
    hidden_sizes, h_err = _parse_hidden(payload.get("hidden"), fallback=fallback_hidden)
    if h_err:
        errors.append({"code": "invalid_hidden", "message": h_err})
        hidden_sizes = [512, 512, 256, 256]

    if len(hidden_sizes) > 8:
        errors.append({
            "code": "max_layers_exceeded",
            "message": f"BGNV v2 supports at most 8 hidden layers (got {len(hidden_sizes)}).",
        })

    # Input/output dimensions
    if base_meta and not payload.get("warm_start_cubeful"):
        input_size = int(base_meta["input_size"])
        output_size = int(base_meta["output_size"])
    else:
        input_size = 200 if is_cubeful else 196
        output_size = 5 if is_prob5 else 1

    # Check 200-input cubeful checkpoint passed to train_prob5
    if tool == "train_prob5" and base_meta and base_meta["input_size"] != 196:
        errors.append({
            "code": "prob5_input_mismatch",
            "message": f"`train_prob5.py` requires 196-input checkpoints, but `{base_ckpt}` has input_size={base_meta['input_size']}.",
        })

    params = compute_params(input_size, hidden_sizes, output_size)
    l2 = compute_l2_footprint(input_size, hidden_sizes, output_size, threads=10, adaptive_chunk=True)

    # Linter checks for architecture & L2 cache
    non_m32 = [h for h in hidden_sizes if h % 32 != 0]
    if non_m32:
        warnings.append({
            "code": "non_multiple_of_32",
            "severity": "warning",
            "message": f"Hidden widths {non_m32} are not multiples of 32 (PANEL_WIDTH=32 / 128B cache line).",
            "fix": "Round widths to multiples of 64/128/256 for optimal sparse NEON packing.",
        })
    if l2["l2_mb_10t"] > 16.0:
        warnings.append({
            "code": "l2_spill",
            "severity": "critical",
            "message": (
                f"10-thread live L2 footprint ({l2['l2_mb_10t']} MB) exceeds Apple M4 Pro's 16 MB shared L2! "
                "Expect 25–40% memory-bandwidth slowdown."
            ),
            "fix": "Keep width <= [768,768,512,256,256] (10.6 MB live L2 with adaptive CHUNK_ROWS=72).",
        })
    elif l2["l2_mb_10t"] > 15.0:
        warnings.append({
            "code": "l2_tight",
            "severity": "warning",
            "message": f"10-thread L2 footprint ({l2['l2_mb_10t']} MB) is very close to M4 Pro's 16 MB L2 ceiling.",
            "fix": "Ensure adaptive CHUNK_ROWS=72 is compiled into libpuretd_neon.so.",
        })

    # Shared numeric params
    oneply = bool(payload.get("oneply", False))
    expand = bool(payload.get("expand", False))
    episodes = max(1, int(float(payload.get("episodes") or 10_000_000)))
    episodes_per_round = max(100, int(float(payload.get("episodes_per_round") or 4000)))
    batch_size = max(64, int(float(payload.get("batch_size") or 256)))
    lr = float(payload.get("lr") if payload.get("lr") not in (None, "") else (1.5e-5 if oneply else 3e-5))
    end_lr = payload.get("end_lr")
    end_lr_f = float(end_lr) if end_lr not in (None, "") else None
    grad_clip = float(payload.get("grad_clip") if payload.get("grad_clip") not in (None, "") else 1.0)
    save_every = int(float(payload.get("save_every") or 0))
    warmup_cycles = int(float(payload.get("warmup_cycles") or 0))
    device = str(payload.get("device") or "mlx").strip().lower()
    c_collect_backend = str(payload.get("c_collect_backend") or "neon").strip().lower()
    if payload.get("workers") not in (None, ""):
        workers = max(1, min(64, int(float(payload["workers"]))))
    elif tool in ("train_batch", "train_prob5", "collect_positions"):
        workers = recommended_collect_workers(
            input_size, hidden_sizes, output_size,
            backend=c_collect_backend, oneply=oneply, device=device,
        )
    else:
        workers = max(1, min(64, os.cpu_count() or 14))
    pipeline_collect = bool(payload.get("pipeline_collect", True))
    boltzmann_temp = float(payload.get("boltzmann_temp") or 0.0)
    oneply_acting = bool(payload.get("oneply_acting", False))
    use_caffeinate = bool(payload.get("caffeinate", True))
    auto_resume = bool(payload.get("auto_resume", True))
    save_every_minutes = max(
        0.0,
        float(payload.get("save_every_minutes") if payload.get("save_every_minutes") not in (None, "") else 15.0),
    )

    env: dict[str, str] = {}
    raw_env_ov = payload.get("env_overrides") or {}
    if isinstance(raw_env_ov, dict):
        for k, v in raw_env_ov.items():
            if k in ALLOWED_ENV_KEYS and v is not None and str(v).strip() != "":
                env[str(k)] = str(v).strip()

    # Build tool-specific argv, estimates, and safety lints
    argv: list[str] = []
    est_ep_per_sec: float | None = None
    est_items_per_sec: float | None = None
    wall_clock_hours: float | None = None
    bottleneck = "—"

    base_4l_params = compute_params(200, [512, 512, 256, 256], 1)  # 562,945
    param_scale = base_4l_params / max(params, 100_000)
    l2_speed_factor = 0.72 if l2["l2_mb_10t"] > 16.0 else (0.90 if l2["l2_mb_10t"] > 14.5 else 1.0)

    if tool in ("train_batch", "train_prob5"):
        py = _python_bin(repo_root)
        script = f"{tool}.py"
        argv = [py, str(repo_root / script)]

        if tool == "train_batch" and (not resume_state_path or payload.get("game_mode")):
            argv.extend(["--game-mode", game_mode])
            if game_mode == "cubeful-money" and not resume_state_path:
                argv.append("--jacoby")

        if resume_state_path:
            argv.extend(["--resume-state", resume_state_path])
            if strict_inputs and not (repo_root / resume_state_path).is_file():
                errors.append({"code": "missing_input", "message": f"Resume state not found: {resume_state_path}"})
        elif base_ckpt:
            if expand:
                argv.extend(["--expand", base_ckpt, "--hidden", ",".join(str(h) for h in hidden_sizes)])
                if tool == "train_batch" and payload.get("expand_noise_std") not in (None, ""):
                    argv.extend(["--expand-noise-std", f"{float(payload['expand_noise_std']):g}"])
            else:
                argv.extend(["--resume", base_ckpt])
            if strict_inputs and not (repo_root / base_ckpt).is_file():
                errors.append({"code": "missing_input", "message": f"Base checkpoint not found: {base_ckpt}"})
        else:
            argv.extend(["--hidden", ",".join(str(h) for h in hidden_sizes)])

        if oneply:
            argv.append("--oneply")
        cube_plies = int(payload.get("cube_plies") or 0)
        if tool == "train_batch" and oneply and game_mode == "cubeful-money" and cube_plies >= 1:
            argv.extend(["--cube-plies", "1"])
        if tool == "train_batch" and oneply_acting:
            argv.append("--oneply-acting")
            warnings.append({
                "code": "oneply_acting_trap",
                "severity": "critical",
                "message": "`--oneply-acting` silently disables the fast C/NEON collector and falls back to slow Python CPU collection!",
                "fix": "Use `--oneply` (0-ply acting + exact 21-roll 1-ply Bellman targets) to stay on the NEON fast path.",
            })
        if tool == "train_batch" and boltzmann_temp != 0.0:
            argv.extend(["--boltzmann-temp", f"{boltzmann_temp:g}"])
            warnings.append({
                "code": "boltzmann_temp_trap",
                "severity": "critical",
                "message": "`--boltzmann-temp != 0` silently disables the fast C/NEON collector (~15× slowdown on M4 Pro)!",
                "fix": "Set `boltzmann_temp = 0` for self-play RL; use Rust ExIt `--explore-prob` for exploration instead.",
            })
        elif tool == "train_prob5" and boltzmann_temp != 0.0:
            warnings.append({
                "code": "boltzmann_unsupported",
                "severity": "warning",
                "message": "`train_prob5.py` does not support `--boltzmann-temp`; flag omitted.",
                "fix": "Leave `boltzmann_temp = 0` for prob5 runs.",
            })

        # Recovery uses the checkpoint recipe. UI estimates can
        # contain defaults and clamped values from a different run.
        if not resume_state_path:
            argv.extend([
                "--num-episodes", str(episodes),
                "--episodes-per-round", str(episodes_per_round),
                "--batch-size", str(batch_size),
                "--lr", f"{lr:g}",
            ])
            epochs_per_round = int(payload.get("epochs_per_round") or 1)
            if tool == "train_batch" and epochs_per_round > 1:
                argv.extend(["--epochs-per-round", str(epochs_per_round)])
            if end_lr_f is not None:
                argv.extend(["--end-lr", f"{end_lr_f:g}"])
            if grad_clip > 0:
                argv.extend(["--grad-clip", f"{grad_clip:g}"])
            else:
                warnings.append({
                    "code": "no_grad_clip",
                    "severity": "warning",
                    "message": "`--grad-clip` is disabled (`0`). Wide/1-ply runs risk occasional TD gradient spikes.",
                    "fix": "Set `--grad-clip 1.0` for stable convergence.",
                })
            if warmup_cycles > 0:
                argv.extend(["--warmup-cycles", str(warmup_cycles)])
        if save_every > 0:
            argv.extend(["--save-every", str(save_every)])
        argv.extend(["--workers", str(workers), "--device", device])
        if c_collect_backend in ("cblas", "simd", "ref", "torch"):
            argv.extend(["--c-collect-backend", c_collect_backend])
        if pipeline_collect:
            argv.append("--pipeline-collect")
        if workers > 1:
            env.setdefault("VECLIB_MAXIMUM_THREADS", "1")

        out_pt = output(f"working_models/{tool}_{'_'.join(str(h) for h in hidden_sizes)}.pt")
        argv.extend(["--save", out_pt])
        if auto_resume and not resume_state_path:
            argv.append("--auto-resume")
        if save_every_minutes >= 0:
            argv.extend(["--save-every-minutes", f"{save_every_minutes:g}"])
        if metrics_log_path:
            argv.extend(["--metrics-log", metrics_log_path])

        # E-core chunk straggler prevention for 5L+ 1-ply
        if oneply and (len(hidden_sizes) >= 5 or max(hidden_sizes) >= 768):
            if "BG_COLLECT_CHUNK_EPS" not in env:
                env["BG_COLLECT_CHUNK_EPS"] = "4"
            elif env["BG_COLLECT_CHUNK_EPS"] != "4":
                warnings.append({
                    "code": "ecore_chunk_straggler",
                    "severity": "warning",
                    "message": f"`BG_COLLECT_CHUNK_EPS={env['BG_COLLECT_CHUNK_EPS']}` on 5L+ 1-ply may trigger M4 Pro E-core stragglers.",
                    "fix": "Set `BG_COLLECT_CHUNK_EPS=4`.",
                })

        if device != "mlx":
            warnings.append({
                "code": "cpu_training_slow",
                "severity": "warning",
                "message": f"Training on `--device {device}` misses 5.6×–10× Metal GPU speedup on M4 Pro.",
                "fix": "Select `--device mlx`.",
            })

        # Throughput estimate anchored to measured M4 Pro table
        if oneply:
            base_rate = 210.0 if tool == "train_batch" else 200.0
            bottleneck = "CPU NEON 1-ply (~96%)"
        else:
            base_rate = 4545.0 if tool == "train_batch" else 2650.0
            bottleneck = "MLX Metal GPU" if device == "mlx" else "PyTorch CPU train"

        rate = base_rate * (param_scale ** (0.85 if oneply else 1.05)) * l2_speed_factor
        rate *= min(1.0, workers / 14.0)
        if boltzmann_temp != 0.0 or oneply_acting:
            rate *= 0.08
            bottleneck = "Python CPU Collector Fallback (SLOW)"
        elif device != "mlx" and not oneply:
            rate *= 0.22
        est_ep_per_sec = round(max(1.0, rate), 1)
        wall_clock_hours = round(episodes / (est_ep_per_sec * 3600.0), 3)

    elif tool == "distill":
        py = _python_bin(repo_root)
        argv = [py, str(repo_root / "tools" / "distill.py")]
        use_bank_targets = bool(payload.get("use_bank_targets", False))
        t_ckpt = teacher_ckpt or base_ckpt or checked_path(default_model) or ""
        if not use_bank_targets:
            argv.extend(["--teacher", t_ckpt])
        if resume_state_path:
            argv.extend(["--resume-state", resume_state_path])
            if strict_inputs and not (repo_root / resume_state_path).is_file():
                errors.append({"code": "missing_input", "message": f"Resume state not found: {resume_state_path}"})
        elif base_ckpt:
            argv.extend(["--resume", base_ckpt])
        else:
            argv.extend(["--hidden", ",".join(str(h) for h in hidden_sizes)])

        rows_npz = bank_path or checked_path("working_models/gm_cf_p0_bank.npz", "bank") or ""
        argv.extend(["--rows", rows_npz])
        if strict_inputs and not resume_state_path:
            if not use_bank_targets and not (repo_root / t_ckpt).is_file():
                errors.append({"code": "missing_input", "message": f"Teacher checkpoint not found: {t_ckpt}"})
            if not (repo_root / rows_npz).is_file():
                errors.append({"code": "missing_input", "message": f"Position bank .npz not found: {rows_npz}"})

        if use_bank_targets:
            argv.append("--use-bank-targets")
        epochs = max(1, int(float(payload.get("epochs") or 20)))
        distill_bs = max(64, int(float(payload.get("batch_size") or 2048)))
        distill_lr = float(payload.get("lr") if payload.get("lr") not in (None, "") else 3e-4)
        distill_end_lr = float(payload.get("end_lr") if payload.get("end_lr") not in (None, "") else 3e-6)
        lr_schedule = str(payload.get("lr_schedule") or "cosine")
        argv.extend([
            "--epochs", str(epochs),
            "--batch", str(distill_bs),
            "--lr", f"{distill_lr:g}",
            "--end-lr", f"{distill_end_lr:g}",
            "--lr-schedule", lr_schedule,
            "--grad-clip", f"{max(0.0, grad_clip):g}",
            "--device", device,
            "--out", output("working_models/distilled.pt"),
        ])
        if auto_resume and not resume_state_path:
            argv.append("--auto-resume")
        if save_every_minutes >= 0:
            argv.extend(["--save-every-minutes", f"{save_every_minutes:g}"])
        if metrics_log_path:
            argv.extend(["--metrics-log", metrics_log_path])

        if device != "mlx":
            warnings.append({
                "code": "cpu_distill_slow",
                "severity": "warning",
                "message": "Distillation on CPU takes 10–25× longer than `--device mlx` on M4 Pro.",
                "fix": "Select `--device mlx` (~30s for 2.5M rows × 20 epochs).",
            })
        base_sec = (35.0 if device == "mlx" else 540.0) * (epochs / 20.0) / max(0.35, param_scale)
        wall_clock_hours = round(base_sec / 3600.0, 4)
        bottleneck = "MLX Metal GPU (mx.compile)" if device == "mlx" else "PyTorch CPU"

    elif tool == "collect_positions":
        py = _python_bin(repo_root)
        model_pt = base_ckpt or teacher_ckpt or checked_path(default_model) or ""
        games = max(100, int(float(payload.get("episodes") or payload.get("games") or 40_000)))
        out_npz = output(bank_path or "working_models/positions.npz")
        seed = int(float(payload.get("seed") or 20261206))
        argv = [
            py, str(repo_root / "tools" / "collect_positions.py"),
            "--model", model_pt,
            "--game-mode", game_mode,
            "--games", str(games),
            "--workers", str(workers),
            "--seed", str(seed),
            "--out", out_npz,
        ]
        if oneply:
            argv.append("--oneply")
        if workers > 1:
            env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        if metrics_log_path:
            argv.extend(["--metrics-log", metrics_log_path])
        if strict_inputs and not (repo_root / model_pt).is_file():
            errors.append({"code": "missing_input", "message": f"Acting model not found: {model_pt}"})
        rate = (200.0 if oneply else 3800.0) * (param_scale ** 0.8) * min(1.0, workers / 14.0)
        est_ep_per_sec = round(max(1.0, rate), 1)
        wall_clock_hours = round(games / (est_ep_per_sec * 3600.0), 4)
        bottleneck = "CPU NEON Threaded Collector"

    elif tool == "label_bank":
        try:
            options = label_bank.numeric_options(payload)
        except (TypeError, ValueError, OverflowError) as err:
            errors.append({"code": "invalid_label_bank", "message": str(err)})
            options = label_bank.numeric_options({})
        broad = options["broad_positions"]
        hard = options["hard_positions"]
        trials = options["rollout_trials"]
        bearoff = checked_path(payload.get("bearoff"), "bearoff")
        if not bearoff:
            # Rust tolerates a missing default table only when --bearoff is omitted.
            checked_path("local-exports/bg_bearoff_c.bin", "bearoff")
        mode_arg = "prob5" if is_prob5 else "cubeful"
        model_bin = base_ckpt or checked_path(
            "local-exports/cubeless_prob5_512_512_256_256.bin"
            if is_prob5
            else "local-exports/cubeful_money_512_512_256_256.bin", "binary",
        ) or ""
        out_npz = output(f"working_models/exit_{mode_arg}_bank.npz")
        # Use precompiled binary if available, else cargo run --release
        compiled_bin = repo_root / "rust" / "target" / "release" / "examples" / "label_bank"
        if compiled_bin.is_file():
            argv = [str(compiled_bin)]
        else:
            argv = [
                "cargo", "run", "--release",
                "--manifest-path", str(repo_root / "rust" / "Cargo.toml"),
                "-p", "puretd-search", "--example", "label_bank", "--",
            ]
        argv.extend(label_bank.flags({
            **options, "base_ckpt": model_bin, "bearoff": bearoff, "mode": mode_arg,
            "workers": workers, "save_path": out_npz,
        }))
        if auto_resume or resume_state_path:
            argv.append("--resume")
        if strict_inputs and resume_state_path and not (repo_root / resume_state_path).is_file():
            errors.append({"code": "missing_input", "message": f"Partial bank not found: {resume_state_path}"})
        if metrics_log_path:
            argv.extend(["--metrics-log", metrics_log_path])
        if workers > 1:
            env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        if strict_inputs and not (repo_root / model_bin).is_file():
            errors.append({"code": "missing_input", "message": f"BGNV teacher .bin not found: {model_bin} (run export_bgnv first)"})
        if broad == 0 and hard > 0:
            warnings.append({
                "code": "narrow_subset_trap",
                "severity": "critical",
                "message": "`broad_positions=0` trains on a narrow hard-contact subset alone, which causes severe OOD money regression!",
                "fix": "Mix broad 2-ply positions (weight 1.0) with hard rollout positions (weight 2.0–3.0).",
            })
        # Throughput anchored to M4 Pro 14-core measured 2-ply & VR rollout speeds
        broad_rate = 95.0 * (param_scale ** 0.85) * min(1.0, workers / 14.0) * l2_speed_factor
        hard_rate = 6.7 * (72.0 / trials) * (param_scale ** 0.85) * min(1.0, workers / 14.0) * l2_speed_factor
        total_secs = (broad / max(1.0, broad_rate)) + (hard / max(0.2, hard_rate))
        total_items = max(1, broad + hard)
        est_items_per_sec = round(total_items / max(1.0, total_secs), 1)
        wall_clock_hours = round(total_secs / 3600.0, 3)
        bottleneck = "14-Core Rust 2-Ply & VR Rollouts"

    elif tool == "average_checkpoints":
        py = _python_bin(repo_root)
        raw_ckpts = payload.get("ckpts") or []
        if isinstance(raw_ckpts, str):
            raw_ckpts = [c.strip() for c in raw_ckpts.split(",") if c.strip()]
        valid_ckpts: list[str] = []
        for c in raw_ckpts:
            cp, cerr = job_path(c, repo_root)
            if cerr:
                errors.append({"code": "invalid_path", "message": cerr})
            elif cp:
                valid_ckpts.append(cp)
                if strict_inputs and not (repo_root / cp).is_file():
                    errors.append({"code": "missing_input", "message": f"Checkpoint not found: {cp}"})
        if len(valid_ckpts) < 2 and strict_inputs:
            errors.append({"code": "too_few_ckpts", "message": "SWA requires at least 2 checkpoints."})
        out_pt = output("working_models/swa_avg.pt")
        argv = [py, str(repo_root / "tools" / "average_checkpoints.py"), *valid_ckpts, "--save", out_pt]
        wall_clock_hours = 0.003
        bottleneck = "CPU float64 Weight Averaging"

    elif tool == "variance":
        backend = str(payload.get("backend") or "neon").strip().lower()
        if backend == "auto":
            backend = "neon"
        plies1 = int(float(payload.get("plies1") or 0))
        plies2 = int(float(payload.get("plies2") or 0))
        if (plies1 > 0 or plies2 > 0) and backend != "rust":
            backend = "rust"
            warnings.append({
                "code": "rust_required_for_nply",
                "severity": "warning",
                "message": "Switched `--backend` to `rust` because multi-ply H2H requires `puretd_rs`.",
                "fix": "Use `rust` with `workers=10, rust_threads=1, cache_mb=16` on M4 Pro.",
            })
        side1, err1 = job_path(payload.get("side1") or base_ckpt or "best_models/experimental/cubeful_money_768_768_256_256_256.pt", repo_root, "opponent")
        side2, err2 = job_path(payload.get("side2") or "best_models/cubeful_money_512_512_256_256.pt", repo_root, "opponent")
        ref_p, err3 = job_path(
            payload.get("reference")
            or ("best_models/cubeless_prob5_512_512_256_256.pt" if is_prob5 else "best_models/cubeful_money_512_512_256_256.pt"),
            repo_root,
        )
        for e in (err1, err2, err3):
            if e:
                errors.append({"code": "invalid_path", "message": e})
        pairs = max(10, min(1_000_000, int(float(payload.get("pairs") or 5000))))
        use_rust = backend == "rust"
        py = _python_bin(repo_root, use_rust_venv=use_rust)
        eval_workers = min(10, workers) if use_rust else workers
        var_mode = "cubeful-money" if game_mode == "cubeful-money" else "cubeless-money"
        out_npz = save_path
        if not out_npz:
            if metrics_log_path:
                out_npz = str(Path(metrics_log_path).with_name("variance_results.npz"))
            else:
                out_npz = output("logs/vr_eval.npz")
        argv = [
            py, str(repo_root / "experiments" / "head_to_head" / "variance.py"),
            "--backend", backend,
            "--single-pass",
            "--game-mode", var_mode,
            "--side1", side1 or "",
            "--side2", side2 or "",
            "--reference", ref_p or "",
            "--pairs", str(pairs),
            "--workers", str(eval_workers),
            "--out", out_npz,
        ]
        if payload.get("pair_start") not in (None, ""):
            argv.extend(["--pair-start", str(max(0, int(float(payload["pair_start"]))))])
        if payload.get("seed") not in (None, ""):
            argv.extend(["--seed", str(int(float(payload["seed"])))])
        if use_rust:
            argv.extend(["--rust-threads", "1", "--rust-cache-mb", "16"])
            if plies1 > 0:
                argv.extend(["--plies1", str(plies1)])
            if plies2 > 0:
                argv.extend(["--plies2", str(plies2)])
            if plies1 >= 2 or plies2 >= 2:
                argv.extend(["--rust-preset", "play-2ply"])
        if metrics_log_path:
            argv.extend(["--metrics-log", metrics_log_path])
        if eval_workers > 1:
            env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        if strict_inputs:
            for sp in (side1, side2, ref_p):
                if sp and sp not in ("gnubg-ext", "gnubg-ext-full", "gnubg-nn") and not (repo_root / sp).is_file():
                    errors.append({"code": "missing_input", "message": f"Model not found: {sp}"})

        prof_key = (
            ("prob5_2v1" if is_prob5 else "cubeful_2v1")
            if (plies1 >= 2 or plies2 >= 2)
            else (
                ("prob5_vs_gnubg0" if is_prob5 else "cubeful_vs_gnubg0")
                if (side2 and "gnubg" in side2)
                else ("prob5_0p" if is_prob5 else "cubeful_0p")
            )
        )
        prof = POWER_PROFILES[prof_key]
        pps = prof["rust_pairs_per_sec"] if use_rust else (prof["neon_pairs_per_sec"] or prof["rust_pairs_per_sec"])
        est_items_per_sec = round(pps, 1)
        wall_clock_hours = round((pairs / max(0.1, pps)) / 3600.0, 4)
        bottleneck = "Rust 10P-Core VR H2H" if use_rust else "14-Core NEON C-API VR H2H"

    elif tool == "export_bgnv":
        py = _python_bin(repo_root)
        in_pt = base_ckpt or checked_path(default_model) or ""
        out_bin = output(f"local-exports/{Path(in_pt).stem}.bin")
        argv = [py, str(repo_root / "tools" / "export_bgnv_stdlib.py"), in_pt, out_bin]
        if strict_inputs and not (repo_root / in_pt).is_file():
            errors.append({"code": "missing_input", "message": f"Checkpoint not found: {in_pt}"})
        wall_clock_hours = 0.001
        bottleneck = "Pure-Stdlib BGNV Export"

    # Optional macOS caffeinate -i wrapper (prevents sleep during multi-hour runs)
    if use_caffeinate and sys.platform == "darwin" and shutil.which("caffeinate"):
        argv = ["caffeinate", "-i", *argv]

    return {
        "ok": len(errors) == 0,
        "tool": tool,
        "argv": argv,
        "command": _format_cli(argv, env, repo_root),
        "env": env,
        "params": params,
        "hidden_sizes": hidden_sizes,
        "input_size": input_size,
        "output_size": output_size,
        "l2_mb_10t": l2["l2_mb_10t"],
        "l2_budget_mb": l2["l2_budget_mb"],
        "l2_pct": l2["l2_pct"],
        "l2_verdict": l2["l2_verdict"],
        "chunk_rows": l2["chunk_rows"],
        "est_ep_per_sec": est_ep_per_sec,
        "est_items_per_sec": est_items_per_sec,
        "wall_clock_hours": wall_clock_hours,
        "wall_clock_label": _format_duration(wall_clock_hours),
        "bottleneck": bottleneck,
        "warnings": warnings,
        "errors": errors,
        "resources": sorted(_job_resource_classes(tool, argv)),
        "requires_reservation": tool in HEAVY_TOOLS or eval_config is not None,
        "auto_resume": auto_resume,
        "save_every_minutes": save_every_minutes,
    }


# ---------------------------------------------------------------------------
# SSE Broadcaster & Safe Subprocess Manager
# ---------------------------------------------------------------------------


class EventBroadcaster:
    """Thread-safe fan-out queue for Server-Sent Events (`/api/events`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: list[queue.Queue[tuple[str, dict[str, Any]]]] = []

    def subscribe(self) -> queue.Queue[tuple[str, dict[str, Any]]]:
        q: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue(maxsize=256)
        with self._lock:
            self._subscribers.append(q)
        return q

    def unsubscribe(self, q: queue.Queue[tuple[str, dict[str, Any]]]) -> None:
        with self._lock:
            if q in self._subscribers:
                self._subscribers.remove(q)

    def publish(self, event_name: str, data: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for q in subs:
            try:
                q.put_nowait((event_name, data))
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait((event_name, data))
                except queue.Empty:
                    pass


def _is_terminal_success(info: dict[str, Any] | None) -> bool:
    if not info:
        return False
    return (not info.get("active")) and info.get("status") == "completed" and info.get("exit_code") in (0, None)


def _is_terminal_failure(info: dict[str, Any] | None) -> bool:
    if not info:
        return False
    status = str(info.get("status") or "")
    if status in ("failed", "stopped", "killed", "cancelled"):
        return True
    if not info.get("active") and status not in ("queued", "starting", "running", "stopping", "completed", "interrupted"):
        return True
    if not info.get("active") and status == "completed" and info.get("exit_code") not in (0, None):
        return True
    return False


def _normalize_depends_on(raw: Any) -> tuple[list[str], str | None]:
    if raw is None or raw == "" or raw == []:
        return [], None
    if isinstance(raw, str):
        s = raw.strip()
        return ([s], None) if valid_id(s) else ([], "Invalid dependency")
    if isinstance(raw, (list, tuple)):
        out: list[str] = []
        seen: set[str] = set()
        for item in raw:
            if not valid_id(item):
                return [], f"Invalid depends_on entry: {item!r}"
            s = item.strip()
            if s not in seen:
                seen.add(s)
                out.append(s)
        return out, None
    return [], f"depends_on must be a string or list of run_ids, got {type(raw).__name__}"


def _parse_post_checkpoint_eval(
    payload: dict[str, Any],
    repo_root: Path,
    tool: str,
) -> tuple[dict[str, Any] | None, str | None]:
    """Parse opt-in post-checkpoint Tier-1 NEON VR eval configuration."""
    raw_cfg = payload.get("post_checkpoint_eval")
    auto_ref = payload.get("auto_eval_ref")
    if raw_cfg and not isinstance(raw_cfg, (dict, bool)):
        return None, "Invalid evaluation options"
    if isinstance(raw_cfg, dict) and raw_cfg.keys() - {"reference", "ref", "side2", "pairs", "workers", "backend", "kinds"}:
        return None, "Unknown evaluation option"
    if not raw_cfg and not auto_ref:
        return None, None

    cfg_in = raw_cfg if isinstance(raw_cfg, dict) else {}
    is_prob5 = (tool == "train_prob5") or (
        str(payload.get("game_mode") or "").strip() in ("cubeless-money", "cubeless_prob5")
    )
    default_ref = (
        "best_models/cubeless_prob5_512_512_256_256.pt"
        if is_prob5
        else "best_models/cubeful_money_512_512_256_256.pt"
    )
    ref_raw = cfg_in.get("reference") or cfg_in.get("ref") or auto_ref or default_ref
    side2_raw = cfg_in.get("side2") or payload.get("auto_eval_side2") or ref_raw

    ref_rel, err1 = job_path(ref_raw, repo_root)
    if err1 or not ref_rel:
        return None, err1 or f"Invalid auto_eval_ref: {ref_raw!r}"
    side2_rel, err2 = job_path(side2_raw, repo_root, "opponent")
    if err2 or not side2_rel:
        return None, err2 or f"Invalid auto_eval_side2: {side2_raw!r}"

    pairs_raw = cfg_in.get("pairs", payload.get("auto_eval_pairs", 5000))
    workers_raw = cfg_in.get("workers", payload.get("auto_eval_workers", 4))
    backend = str(cfg_in.get("backend") or payload.get("auto_eval_backend") or "neon").strip().lower()
    if backend not in ("neon", "rust", "ref", "cblas", "torch"):
        return None, "Unsupported evaluation backend"
    raw_kinds = cfg_in.get("kinds") or payload.get("auto_eval_kinds") or ["periodic", "final"]
    if isinstance(raw_kinds, str):
        kinds = [k.strip() for k in raw_kinds.split(",") if k.strip()]
    elif isinstance(raw_kinds, (list, tuple)):
        kinds = [str(k).strip() for k in raw_kinds if str(k).strip()]
    else:
        kinds = ["periodic", "final"]

    try:
        pairs = int(float(pairs_raw or 5000))
        workers = int(float(workers_raw or 4))
    except (TypeError, ValueError, OverflowError):
        return None, "Invalid evaluation pairs or workers"
    return {
        "reference": ref_rel,
        "side2": side2_rel,
        "pairs": max(10, min(1_000_000, pairs)),
        "workers": max(1, min(64, workers)),
        "backend": backend,
        "kinds": kinds,
    }, None


def _reservation_failure(exc):
    return (503 if exc.unavailable else 409), {
        "ok": False,
        "error": str(exc),
        "code": "reservation_unavailable" if exc.unavailable else "reservation_required",
    }


def _preflight_reservation(reservation):
    """Reject invalid submissions before enqueueing or starting any step of a chain."""
    try:
        with suite_queue.launch_guard(reservation):
            return None
    except suite_queue.ReservationError as exc:
        return _reservation_failure(exc)


class _WorkerConflict(Exception):
    """A previous session may still be using the shared Mac."""

    def response(self):
        return 409, {
            "ok": False, "active_run_id": self.args[0],
            "error": "Check the worker from the previous dashboard session before starting heavy work.",
        }


class JobManager:
    """Manages allowlisted background jobs with resource-aware concurrency, DAG chaining, and SSE streaming."""

    def __init__(self, repo_root: Path, broadcaster: EventBroadcaster) -> None:
        self.repo_root = repo_root
        self.broadcaster = broadcaster
        self._lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._procs: dict[str, subprocess.Popen[str]] = {}
        self._queue_order: list[str] = []
        self._verified_completed_deps: dict[str, set[str]] = {}
        self._resuming: set[str] = set()
        self._shutting_down = False
        self._recovery_lock = threading.Lock()
        self._next_probe = 0.0
        self._launch_lock = threading.RLock()
        self._refresh_recovery()

    def _refresh_recovery(self, *, force=False) -> None:
        """Observe previous sessions without adopting processes or replaying queues."""
        with self._recovery_lock:
            if not force and time.monotonic() < self._next_probe:
                return
            with self._lock:
                previous = {rid for rid, job in self._jobs.items() if job.get("recovered")}
                owned = self._jobs.keys() - previous
            # Discover workers started by another dashboard since our last check.
            # Read identities before the process snapshot to avoid inferring an
            # exit for a worker launched between these two operations.
            records = lifecycle.observed_records(self.repo_root, owned, previous)
            table = lifecycle.processes() if any(map(lifecycle.pending, records.values())) else None
            observed = {
                rid: (reconcile_job(self.repo_root, rid, record, table)
                      if lifecycle.pending(record) else {**record, "recovered": True})
                for rid, record in records.items()
            }
            with self._lock:
                for rid in previous - records.keys():
                    job = self._jobs.get(rid)
                    if job and job.get("recovered") and not job.get("active"):
                        del self._jobs[rid]
                for rid, info in observed.items():
                    current = self._jobs.get(rid)
                    if current is None or current.get("recovered"):
                        self._jobs[rid] = {**info, "run_id": rid}
            self._next_probe = time.monotonic() + 2.0

    def snapshot(self) -> dict[str, dict[str, Any]]:
        self._refresh_recovery()
        with self._lock:
            return {k: dict(v) for k, v in self._jobs.items()}

    def active_job(self) -> dict[str, Any] | None:
        self._refresh_recovery()
        with self._lock:
            for info in self._jobs.values():
                if info.get("active"):
                    return dict(info)
        return None

    def active_jobs(self) -> list[dict[str, Any]]:
        self._refresh_recovery()
        with self._lock:
            return [dict(info) for info in self._jobs.values() if info.get("active")]

    def queued_jobs(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                dict(self._jobs[rid])
                for rid in self._queue_order
                if rid in self._jobs and self._jobs[rid].get("status") == "queued"
            ]

    def _find_resource_conflict_locked(
        self,
        req_resources: frozenset[str],
        *,
        exclude_run_id: str | None = None,
    ) -> tuple[dict[str, Any], set[str]] | None:
        """Return `(conflicting_job, overlapping_resources)` if any active job holds overlapping resources."""
        if not req_resources:
            return None
        for rid, running in self._jobs.items():
            if rid == exclude_run_id:
                continue
            if not running.get("active") and running.get("status") != "starting":
                continue
            running_res = frozenset(
                running.get("resources")
                if running.get("resources") is not None
                else _job_resource_classes(running.get("tool", ""), running.get("argv"))
            )
            overlap = set(req_resources & running_res)
            if overlap:
                return running, overlap
        return None

    def _allocate_run_id_locked(self, tool: str, raw_rid: str) -> str:
        if raw_rid:
            base = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw_rid)[:64]
        else:
            ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            base = f"{ts}_{tool}"
        cand = base
        suffix = 0
        while cand in self._jobs or (self.repo_root / "runs" / cand).exists():
            suffix += 1
            cand = f"{base}_{int(time.time() * 1000) % 10000}_{suffix}" if suffix > 1 else f"{base}_{int(time.time() * 1000) % 10000}"
        return cand

    def _write_job_meta(self, run_id: str, info: dict[str, Any]) -> bool:
        try:
            info.pop("persistence_error", None)
            lifecycle.write_record(self.repo_root, run_id, info)
            return True
        except (OSError, ValueError, TypeError) as exc:
            info["persistence_error"] = f"Cannot save job state: {exc}"
            return False

    def _read_job_meta(self, run_id: str) -> dict[str, Any]:
        return lifecycle.read_record(self.repo_root, run_id)

    def _replacement_run_id_locked(self, run_id: str) -> str:
        """Follow the resume chain for a dependency on an earlier run."""
        seen = set()
        while run_id not in seen:
            seen.add(run_id)
            meta = self._jobs.get(run_id)
            if meta is None:
                meta = self._read_job_meta(run_id)
            replacement = meta.get("resumed_as")
            if not isinstance(replacement, str) or not replacement:
                break
            run_id = replacement
        return run_id

    def _inspect_dep_status_locked(self, dep_id: str) -> tuple[str, dict[str, Any] | None]:
        """Classify a dependency run as completed, pending, failed, or missing."""
        if not safe_run(self.repo_root, dep_id):
            return "missing", None
        dep = self._jobs.get(dep_id)
        # A provisional immediate start may still fail its launch check. It has
        # no durable job record to notify dependants until the worker exists.
        if dep and dep.get("status") == "starting" and not dep.get("queued_at"):
            return "missing", None
        if dep and dep.get("recovered") and (dep.get("active") or dep.get("status") == "held"):
            return "failed", dep
        if dep_id in self._resuming:
            return "pending", dep
        if dep is None:
            detail = read_run_detail(self.repo_root, dep_id)
            if detail is None:
                return "missing", None
            dep = detail["run"]
            if dep.get("status") == "interrupted":
                return ("pending" if dep.get("resumable") else "failed"), dep
        elif dep.get("status") == "interrupted":
            run = parse_metrics_jsonl(
                self.repo_root / "runs" / dep_id / "metrics.jsonl",
                dep_id, active_info=dep, repo_root=self.repo_root,
            )["run"]
            return ("pending" if run.get("resumable") else "failed"), dep
        if _is_terminal_success(dep):
            return "completed", dep
        if _is_terminal_failure(dep):
            return "failed", dep
        return "pending", dep

    def start_job(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        tool = str(payload.get("tool") or "").strip()
        if tool not in ALLOWED_TOOLS:
            return 400, {
                "ok": False,
                "error": f"Disallowed tool: {tool!r}",
                "errors": [{"code": "disallowed_tool", "message": f"Tool {tool!r} is not in allowlist."}],
            }

        option_error = _invalid_option(payload)
        if option_error:
            return 400, {"ok": False, "error": option_error}
        if not confined(self.repo_root, self.repo_root / "runs"):
            return 400, {"ok": False, "error": "Invalid runs directory"}
        dep_ids, dep_err = _normalize_depends_on(payload.get("depends_on"))
        if dep_err is not None:
            return 400, {"ok": False, "error": dep_err}

        pce_cfg, pce_err = _parse_post_checkpoint_eval(payload, self.repo_root, tool)
        if pce_err is not None:
            return 400, {"ok": False, "error": pce_err}

        allow_concurrent = bool(payload.get("allow_concurrent", False))

        self._refresh_recovery(force=True)
        # Validate dependencies & reserve run_id under lock
        verified_done: set[str] = set()
        has_pending_deps = False
        with self._lock:
            if self._shutting_down:
                return 409, {"ok": False, "error": "Dashboard is shutting down."}
            dep_ids = list(dict.fromkeys(self._replacement_run_id_locked(dep) for dep in dep_ids))
            for dep_id in dep_ids:
                dep_state, dep_info = self._inspect_dep_status_locked(dep_id)
                if dep_state == "missing":
                    return 400, {
                        "ok": False,
                        "error": f"Unknown parent job in depends_on: {dep_id!r}",
                    }
                if dep_state == "failed":
                    st_lbl = (dep_info or {}).get("status", "failed")
                    return 400, {
                        "ok": False,
                        "error": f"Cannot depend on job `{dep_id}` with terminal status `{st_lbl}`.",
                    }
                if dep_state == "completed":
                    verified_done.add(dep_id)
                else:
                    has_pending_deps = True

            raw_rid = str(payload.get("run_id") or "").strip()
            safe_rid = self._allocate_run_id_locked(tool, raw_rid)
            metrics_rel = f"runs/{safe_rid}/metrics.jsonl"

        if dep_ids:
            payload = {**payload, "depends_on": dep_ids}

        # Soft validation first (catches path traversal / invalid params & builds argv for resource class)
        est_soft = estimate_job(
            self.repo_root,
            payload,
            metrics_log_path=metrics_rel,
            strict_inputs=False,
        )
        if not est_soft["ok"]:
            return 400, {
                "ok": False,
                "error": est_soft["errors"][0]["message"] if est_soft["errors"] else "Validation failed",
                "errors": est_soft["errors"],
            }

        req_resources = _job_resource_classes(tool, est_soft["argv"])
        if est_soft["requires_reservation"]:
            with self._lock:
                for other in self._jobs.values():
                    if other.get("recovered") and other.get("active"):
                        return _WorkerConflict(other["run_id"]).response()
        run_dir = self.repo_root / "runs" / safe_rid
        metrics_abs = self.repo_root / metrics_rel
        log_abs = run_dir / "stdout.log"
        track = (
            "cubeless_prob5"
            if (tool == "train_prob5" or payload.get("game_mode") in label_bank.PROB5_MODES
                or (tool == "label_bank" and payload.get("mode") == "prob5"))
            else "cubeful-money"
        )

        # If parent jobs are still pending, enqueue cleanly (strict_inputs deferred until parent succeeds)
        if has_pending_deps:
            if est_soft["requires_reservation"]:
                failure = _preflight_reservation(payload.get("reservation"))
                if failure:
                    return failure
            queued_iso = datetime.now(timezone.utc).isoformat()
            meta = {
                **lifecycle.new_execution(),
                "run_id": safe_rid,
                "tool": tool,
                "status": "queued",
                "active": False,
                "pid": None,
                "stage_id": payload.get("stage_id"),
                "track": track,
                "started_at": queued_iso,
                "queued_at": queued_iso,
                "started_epoch": None,
                "ended_at": None,
                "exit_code": None,
                "command": est_soft["command"],
                "argv": est_soft["argv"],
                "env": est_soft["env"],
                "resources": sorted(req_resources),
                "depends_on": list(dep_ids),
                "cancel_reason": None,
                "allow_concurrent": allow_concurrent,
                "post_checkpoint_eval": pce_cfg,
                "auto_eval_jobs": [],
                "arch_label": f"{len(est_soft['hidden_sizes'])}L [{','.join(str(x) for x in est_soft['hidden_sizes'])}]",
                "base_ckpt": payload.get("base_ckpt"),
                "save_path": payload.get("save_path"),
                "device": payload.get("device"),
                "oneply": bool(payload.get("oneply", False)),
                "metrics_path": str(metrics_abs),
                "log_path": str(log_abs),
                "resumed_from": payload.get("resumed_from"),
                "original_payload": dict(payload),
            }
            with self._lock:
                if self._shutting_down:
                    return 409, {"ok": False, "error": "Dashboard is shutting down."}
                if safe_rid in self._jobs:
                    return 409, {"ok": False, "error": "Job ID already claimed. Retry the request."}
                # A resume can replace a parent while command estimation is in progress.
                dep_ids = list(dict.fromkeys(self._replacement_run_id_locked(dep) for dep in dep_ids))
                meta["depends_on"] = dep_ids
                meta["original_payload"]["depends_on"] = dep_ids
                try:
                    if not safe_run(self.repo_root, safe_rid):
                        raise OSError("Invalid run directory")
                    run_dir.mkdir(parents=True, exist_ok=False)
                except OSError as exc:
                    return 500, {"ok": False, "error": f"Cannot reserve job directory: {exc}"}
                if not self._write_job_meta(safe_rid, meta):
                    return 500, {"ok": False, "error": meta["persistence_error"]}
                self._jobs[safe_rid] = meta
                self._queue_order.append(safe_rid)
                if verified_done:
                    self._verified_completed_deps[safe_rid] = verified_done

            self.broadcaster.publish("job_status", {
                "run_id": safe_rid,
                "status": "queued",
                "pid": None,
                "exit_code": None,
                "tool": tool,
                "stage_id": payload.get("stage_id"),
                "depends_on": list(dep_ids),
                "resources": sorted(req_resources),
                "resumed_from": payload.get("resumed_from"),
                "graceful": False,
                "ts": queued_iso,
            })

            # Re-check queue in case parent completed between validation and enqueue
            self._process_queue()

            with self._lock:
                cur = dict(self._jobs.get(safe_rid, meta))
            return (202 if cur.get("status") == "queued" else 201), {
                "ok": True,
                "run_id": safe_rid,
                "pid": cur.get("pid"),
                "command": cur.get("command"),
                "argv": cur.get("argv"),
                "env": cur.get("env"),
                "metrics_path": metrics_rel,
                "log_path": f"runs/{safe_rid}/stdout.log",
                "status": cur.get("status"),
                "depends_on": list(cur["depends_on"]),
                "resources": sorted(req_resources),
            }

        # Immediate start: enforce resource-aware concurrency check before launching
        with self._lock:
            if not allow_concurrent:
                conflict = self._find_resource_conflict_locked(req_resources)
                if conflict is not None:
                    running, overlap = conflict
                    res_lbl = ", ".join(sorted(overlap))
                    return 409, {
                        "ok": False,
                        "error": (
                            f"Resource conflict ({res_lbl}) with running job `{running['run_id']}` "
                            f"({running.get('tool')}). Stop it or pass allow_concurrent=true."
                        ),
                        "active_run_id": running["run_id"],
                        "conflicting_resources": sorted(overlap),
                    }

        est = estimate_job(
            self.repo_root,
            payload,
            metrics_log_path=metrics_rel,
            strict_inputs=True,
        )
        if not est["ok"]:
            return 400, {
                "ok": False,
                "error": est["errors"][0]["message"] if est["errors"] else "Validation failed",
                "errors": est["errors"],
            }

        # Re-check under lock and reserve resource slot before spawning
        with self._lock:
            if safe_rid in self._jobs:
                return 409, {"ok": False, "error": "Job ID already claimed. Retry the request."}
            if not allow_concurrent:
                conflict = self._find_resource_conflict_locked(req_resources)
                if conflict is not None:
                    running, overlap = conflict
                    res_lbl = ", ".join(sorted(overlap))
                    return 409, {
                        "ok": False,
                        "error": (
                            f"Resource conflict ({res_lbl}) with running job `{running['run_id']}` "
                            f"({running.get('tool')}). Stop it or pass allow_concurrent=true."
                        ),
                        "active_run_id": running["run_id"],
                        "conflicting_resources": sorted(overlap),
                    }
            self._jobs[safe_rid] = {
                "run_id": safe_rid,
                "tool": tool,
                "status": "starting",
                "active": True,
                "resources": sorted(req_resources),
                "argv": est["argv"],
            }

        with self._launch_lock:
            return self._spawn_job_process(
                safe_rid=safe_rid,
                tool=tool,
                payload=payload,
                est=est,
                req_resources=req_resources,
                dep_ids=dep_ids,
                allow_concurrent=allow_concurrent,
                pce_cfg=pce_cfg,
                metrics_rel=metrics_rel,
                track=track,
            )

    def _spawn_job_process(
        self,
        *,
        safe_rid: str,
        tool: str,
        payload: dict[str, Any],
        est: dict[str, Any],
        req_resources: frozenset[str],
        dep_ids: list[str],
        allow_concurrent: bool,
        pce_cfg: dict[str, Any] | None,
        metrics_rel: str,
        track: str,
        queued_at: str | None = None,
    ) -> tuple[int, dict[str, Any]]:
        run_dir = self.repo_root / "runs" / safe_rid
        metrics_abs = self.repo_root / metrics_rel
        log_abs = run_dir / "stdout.log"

        effective_env = dict(est["env"])
        w_flag = _extract_cli_flag(est["argv"], "--workers") or _extract_cli_flag(est["argv"], "--threads")
        try:
            is_multi_worker = w_flag is not None and int(w_flag) > 1
        except ValueError:
            is_multi_worker = False
        if is_multi_worker:
            effective_env.setdefault("VECLIB_MAXIMUM_THREADS", "1")
        if "gpu" in req_resources:
            with self._lock:
                has_corunning_cpu = any(
                    rid != safe_rid
                    and (j.get("active") or j.get("status") == "starting")
                    and "cpu" in (j.get("resources") or ())
                    for rid, j in self._jobs.items()
                )
            if has_corunning_cpu or pce_cfg is not None or ("cpu" in req_resources and allow_concurrent):
                effective_env.setdefault("BG_MLX_CACHE_LIMIT_MB", str(DEFAULT_CORUN_MLX_CACHE_LIMIT_MB))

        proc_env = os.environ.copy()
        proc_env.update(effective_env)
        proc_env["BG_METRICS_LOG"] = str(metrics_abs)
        proc_env["BG_RUN_ID"] = safe_rid
        proc_env["PYTHONUNBUFFERED"] = "1"

        started_iso = datetime.now(timezone.utc).isoformat()
        identity = lifecycle.new_execution()
        if queued_at is not None:
            with self._lock:
                identity["execution_id"] = self._jobs[safe_rid]["execution_id"]
        meta = {
            **identity,
            "run_id": safe_rid,
            "tool": tool,
            "status": "starting",
            "active": True,
            "pid": None,
            "stage_id": payload.get("stage_id"),
            "track": track,
            "started_at": started_iso,
            "queued_at": queued_at,
            "started_epoch": time.time(),
            "ended_at": None,
            "exit_code": None,
            "command": est["command"],
            "argv": est["argv"],
            "env": effective_env,
            "resources": sorted(req_resources),
            "depends_on": list(dep_ids),
            "cancel_reason": None,
            "allow_concurrent": allow_concurrent,
            "post_checkpoint_eval": pce_cfg,
            "auto_eval_jobs": [],
            "arch_label": f"{len(est['hidden_sizes'])}L [{','.join(str(x) for x in est['hidden_sizes'])}]",
            "base_ckpt": payload.get("base_ckpt"),
            "save_path": payload.get("save_path"),
            "device": payload.get("device"),
            "oneply": bool(payload.get("oneply", False)),
            "metrics_path": str(metrics_abs),
            "log_path": str(log_abs),
            "resumed_from": payload.get("resumed_from"),
            "original_payload": dict(payload),
        }
        proc_env["BG_EXECUTION_ID"] = identity["execution_id"]
        recorded = False
        # Immediate, dequeued, resumed and automatic jobs all pass this final gate.
        # The local resource override never bypasses the shared suite reservation.
        guard = (suite_queue.launch_guard(payload.get("reservation"))
                 if est["requires_reservation"] else nullcontext())
        try:
            with guard:
                if self._shutting_down:
                    raise OSError("Dashboard is shutting down")
                if est["requires_reservation"]:
                    self._refresh_recovery(force=True)
                    with self._lock:
                        for job in self._jobs.values():
                            if job.get("recovered") and job.get("active"):
                                raise _WorkerConflict(job["run_id"])
                if not safe_run(self.repo_root, safe_rid):
                    raise OSError("Invalid run directory")
                run_dir.mkdir(parents=True, exist_ok=queued_at is not None)
                (self.repo_root / "working_models").mkdir(parents=True, exist_ok=True)
                lifecycle.write_record(self.repo_root, safe_rid, meta)
                recorded = True
                proc = subprocess.Popen(
                    est["argv"],
                    cwd=str(self.repo_root),
                    env=proc_env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                    start_new_session=True,
                )
        except (_WorkerConflict, suite_queue.ReservationError, OSError, ValueError, TypeError) as exc:
            if recorded and queued_at is None:
                meta.update(status="failed", active=False, error=str(exc), ended_at=datetime.now(timezone.utc).isoformat())
                self._write_job_meta(safe_rid, meta)
            # Queued failures are persisted and cascaded by _launch_queued_job.
            if queued_at is None:
                with self._lock:
                    self._jobs.pop(safe_rid, None)
                self._process_queue()
            if isinstance(exc, _WorkerConflict):
                return exc.response()
            if isinstance(exc, suite_queue.ReservationError):
                return _reservation_failure(exc)
            return 500, {"ok": False, "error": f"Failed to launch process: {exc}"}

        meta.update(lifecycle.worker_identity(proc.pid), status="running")
        self._write_job_meta(safe_rid, meta)

        with self._lock:
            self._jobs[safe_rid] = meta
            self._procs[safe_rid] = proc

        self.broadcaster.publish("job_status", {
            "run_id": safe_rid,
            "status": "running",
            "pid": proc.pid,
            "exit_code": None,
            "tool": tool,
            "stage_id": payload.get("stage_id"),
            "depends_on": list(dep_ids),
            "resources": sorted(req_resources),
            "resumed_from": payload.get("resumed_from"),
            "graceful": False,
            "ts": started_iso,
        })

        threading.Thread(
            target=self._watch_process,
            args=(safe_rid, proc, log_abs),
            daemon=True,
        ).start()
        threading.Thread(
            target=self._tail_metrics,
            args=(safe_rid, metrics_abs),
            daemon=True,
        ).start()

        return 201, {
            "ok": True,
            "run_id": safe_rid,
            "pid": proc.pid,
            "command": est["command"],
            "argv": est["argv"],
            "env": effective_env,
            "metrics_path": metrics_rel,
            "log_path": f"runs/{safe_rid}/stdout.log",
            "status": "running",
            "depends_on": list(dep_ids),
            "resources": sorted(req_resources),
        }

    def start_chain(self, steps: list[dict[str, Any]], *, reservation=None) -> tuple[int, dict[str, Any]]:
        """Launch a multi-step DAG / sequential pipeline cleanly.

        Unless a step specifies its own `depends_on`, step `i > 0` automatically depends on
        step `i - 1`. Integer indices in `depends_on` resolve to earlier steps in the chain.
        """
        if not isinstance(steps, list) or not 1 <= len(steps) <= 64:
            return 400, {"ok": False, "error": "Chain requires 1 to 64 jobs."}

        # Pre-validate all steps before starting step 0
        needs_reservation = False
        for idx, step in enumerate(steps):
            if not isinstance(step, dict):
                return 400, {"ok": False, "error": f"Chain step {idx} must be a JSON object."}
            if "reservation" in step:
                return 400, {"ok": False, "error": "Supply one reservation for the whole chain.", "step_index": idx}
            tool = str(step.get("tool") or "").strip()
            if tool not in ALLOWED_TOOLS:
                return 400, {
                    "ok": False,
                    "error": f"Chain step {idx} has disallowed tool: {tool!r}",
                    "step_index": idx,
                }
            deps = step.get("depends_on")
            if isinstance(deps, list):
                if any(not valid_id(d) and not (type(d) is int and 0 <= d < idx) for d in deps):
                    return 400, {"ok": False, "error": "Invalid chain dependency", "step_index": idx}
            elif _normalize_depends_on(deps)[1]:
                return 400, {"ok": False, "error": "Invalid chain dependency", "step_index": idx}
            est = estimate_job(self.repo_root, step, strict_inputs=False)
            if not est["ok"]:
                return 400, {
                    "ok": False,
                    "error": f"Chain step {idx}: {est['errors'][0]['message']}",
                    "errors": est["errors"],
                    "step_index": idx,
                }

            needs_reservation |= est["requires_reservation"]

        if needs_reservation:
            failure = _preflight_reservation(reservation)
            if failure:
                return failure

        launched_ids: list[str] = []
        results: list[dict[str, Any]] = []
        for idx, step in enumerate(steps):
            step_payload = dict(step)
            if needs_reservation:
                step_payload["reservation"] = reservation
            raw_deps = step_payload.get("depends_on")
            if raw_deps is None:
                if idx > 0:
                    step_payload["depends_on"] = [launched_ids[idx - 1]]
            elif isinstance(raw_deps, list):
                resolved_deps: list[str] = []
                for item in raw_deps:
                    if isinstance(item, int):
                        if 0 <= item < idx:
                            resolved_deps.append(launched_ids[item])
                        else:
                            return 400, {
                                "ok": False,
                                "error": f"Chain step {idx} has invalid integer depends_on index: {item}",
                                "step_index": idx,
                                "launched_run_ids": launched_ids,
                            }
                    else:
                        resolved_deps.append(str(item))
                step_payload["depends_on"] = resolved_deps

            status, res = self.start_job(step_payload)
            if status not in (201, 202):
                if idx == 0:
                    return status, res
                return status, {
                    "ok": False,
                    "error": res.get("error") or f"Chain step {idx} failed to enqueue",
                    "step_index": idx,
                    "launched_run_ids": launched_ids,
                }
            launched_ids.append(res["run_id"])
            results.append(res)

        return 201, {
            "ok": True,
            "run_ids": launched_ids,
            "jobs": results,
        }

    def _launch_queued_job(self, run_id: str) -> None:
        with self._lock:
            info = self._jobs.get(run_id)
            if not info:
                return
            payload = dict(info.get("original_payload") or {})
            tool = str(info.get("tool") or payload.get("tool") or "")
            dep_ids = list(info.get("depends_on") or [])
            allow_concurrent = bool(info.get("allow_concurrent", False))
            pce_cfg = info.get("post_checkpoint_eval")
            track = str(info.get("track") or "cubeful-money")
            queued_at = info.get("queued_at")

        metrics_rel = f"runs/{run_id}/metrics.jsonl"
        est = estimate_job(
            self.repo_root,
            payload,
            metrics_log_path=metrics_rel,
            strict_inputs=True,
        )
        if not est["ok"]:
            err_msg = est["errors"][0]["message"] if est["errors"] else "Queued job validation failed"
            now_iso = datetime.now(timezone.utc).isoformat()
            with self._lock:
                cur = self._jobs.get(run_id)
                if cur:
                    cur["active"] = False
                    cur["status"] = "failed"
                    cur["exit_code"] = -1
                    cur["ended_at"] = now_iso
                    cur["error"] = err_msg
                    self._write_job_meta(run_id, cur)
            self.broadcaster.publish("job_status", {
                "run_id": run_id,
                "status": "failed",
                "pid": None,
                "exit_code": -1,
                "tool": tool,
                "stage_id": payload.get("stage_id"),
                "error": err_msg,
                "graceful": False,
                "ts": now_iso,
            })
            self._process_queue()
            return

        req_resources = _job_resource_classes(tool, est["argv"])
        status, res = self._spawn_job_process(
            safe_rid=run_id,
            tool=tool,
            payload=payload,
            est=est,
            req_resources=req_resources,
            dep_ids=dep_ids,
            allow_concurrent=allow_concurrent,
            pce_cfg=pce_cfg,
            metrics_rel=metrics_rel,
            track=track,
            queued_at=queued_at,
        )
        if status != 201:
            now_iso = datetime.now(timezone.utc).isoformat()
            err_msg = res.get("error") or "Failed to launch queued job"
            with self._lock:
                failed_meta = {
                    **(info if isinstance(info, dict) else {}),
                    "run_id": run_id,
                    "tool": tool,
                    "status": "failed",
                    "active": False,
                    "exit_code": -1,
                    "ended_at": now_iso,
                    "error": err_msg,
                }
                self._jobs[run_id] = failed_meta
                self._write_job_meta(run_id, failed_meta)
            self.broadcaster.publish("job_status", {
                "run_id": run_id,
                "status": "failed",
                "pid": None,
                "exit_code": -1,
                "tool": tool,
                "error": err_msg,
                "graceful": False,
                "ts": now_iso,
            })
            self._process_queue()

    def _process_queue(self) -> None:
        """Advance queued DAG jobs: cascade-cancel on parent failure, auto-launch when ready."""
        cancelled_events: list[dict[str, Any]] = []
        ready_ids: list[str] = []

        with self._lock:
            # 1. Fixed-point cascade cancellation for failed/stopped/cancelled parents
            changed = True
            while changed:
                changed = False
                for rid in list(self._queue_order):
                    info = self._jobs.get(rid)
                    if not info or info.get("status") != "queued":
                        continue
                    verified_done = self._verified_completed_deps.get(rid, set())
                    bad_dep: dict[str, Any] | None = None
                    for dep_id in info.get("depends_on") or []:
                        if dep_id in verified_done:
                            continue
                        dep_status, dep = self._inspect_dep_status_locked(dep_id)
                        if dep_status == "failed":
                            bad_dep = dep
                            break
                    if bad_dep is not None:
                        now_iso = datetime.now(timezone.utc).isoformat()
                        reason = (
                            f"Parent job `{bad_dep['run_id']}` ended with status "
                            f"`{bad_dep.get('status')}` (exit_code={bad_dep.get('exit_code')})"
                        )
                        if bad_dep.get("status") == "interrupted":
                            reason += " without a recovery checkpoint"
                        info["status"] = "cancelled"
                        info["active"] = False
                        info["ended_at"] = now_iso
                        info["cancel_reason"] = reason
                        self._write_job_meta(rid, info)
                        cancelled_events.append({
                            "run_id": rid,
                            "status": "cancelled",
                            "pid": None,
                            "exit_code": None,
                            "tool": info.get("tool"),
                            "stage_id": info.get("stage_id"),
                            "depends_on": list(info.get("depends_on") or []),
                            "cancel_reason": reason,
                            "graceful": False,
                            "ts": now_iso,
                        })
                        changed = True

            # 2. Launch queued jobs whose parents all succeeded with exit_code == 0
            if not self._shutting_down:
                for rid in list(self._queue_order):
                    info = self._jobs.get(rid)
                    if not info or info.get("status") != "queued":
                        continue
                    verified_done = self._verified_completed_deps.get(rid, set())
                    deps = info.get("depends_on") or []
                    all_ok = all(
                        (d in verified_done) or _is_terminal_success(self._jobs.get(d))
                        for d in deps
                    )
                    if not all_ok:
                        continue
                    req_res = frozenset(info.get("resources") or [])
                    if not info.get("allow_concurrent") and self._find_resource_conflict_locked(req_res, exclude_run_id=rid) is not None:
                        continue
                    info["status"] = "starting"
                    info["active"] = True
                    ready_ids.append(rid)

        for ev in cancelled_events:
            self.broadcaster.publish("job_status", ev)

        for rid in ready_ids:
            with self._launch_lock:
                self._launch_queued_job(rid)

    def _signal_owned_locked(self, run_id, proc, sig):
        """Signal only our unreaped child in its own session. The watcher takes the same lock."""
        info = self._jobs.get(run_id)
        if (self._procs.get(run_id) is not proc or not info or not info.get("active")
                or info.get("recovered") or info.get("pid") != proc.pid
                or info.get("pgid") != proc.pid or proc.poll() is not None):
            return False
        try:
            if os.getpgid(proc.pid) != proc.pid:
                return False
            os.killpg(proc.pid, sig)
            return True
        except OSError:
            return False

    def stop_job(
        self,
        run_id: str,
        *,
        force: bool = False,
        timeout_s: float | None = None,
    ) -> tuple[int, dict[str, Any]]:
        """Graceful Save & Pause (`SIGTERM` with flush watchdog), `SIGKILL` (`force=True`), or cancel queued job."""
        with self._lock:
            proc = self._procs.get(run_id)
            info = self._jobs.get(run_id)
            if info and info.get("recovered"):
                return 409, {"ok": False, "error": "Recovered jobs are read-only in this session."}
            if timeout_s is None:
                effective_timeout_s = (
                    ONEPLY_GRACEFUL_STOP_TIMEOUT_S
                    if (info and info.get("oneply"))
                    else GRACEFUL_STOP_TIMEOUT_S
                )
            else:
                effective_timeout_s = float(timeout_s)
            if info and info.get("status") == "queued":
                now_iso = datetime.now(timezone.utc).isoformat()
                info["status"] = "cancelled"
                info["active"] = False
                info["ended_at"] = now_iso
                info["cancel_reason"] = "Cancelled by user"
                self._write_job_meta(run_id, info)
                cancelled_queued = True
            else:
                cancelled_queued = False

        if cancelled_queued:
            self.broadcaster.publish("job_status", {
                "run_id": run_id,
                "status": "cancelled",
                "pid": None,
                "exit_code": None,
                "tool": info.get("tool") if info else None,
                "stage_id": info.get("stage_id") if info else None,
                "cancel_reason": "Cancelled by user",
                "graceful": True,
                "ts": datetime.now(timezone.utc).isoformat(),
            })
            self._process_queue()
            return 200, {
                "ok": True,
                "run_id": run_id,
                "status": "cancelled",
                "forced": force,
                "timeout_s": 0,
            }

        if not info or not proc:
            return 404, {"ok": False, "error": f"Active job {run_id!r} not found"}
        if not info.get("active"):
            return 200, {"ok": True, "run_id": run_id, "status": info.get("status", "stopped"), "forced": force}

        sig = signal.SIGKILL if force else signal.SIGTERM
        with self._lock:
            if info.get("stop_requested") and (not force or info.get("force_killed")):
                return 200, {"ok": True, "run_id": run_id, "status": info["status"],
                             "forced": info["force_killed"], "timeout_s": info.get("graceful_stop_timeout_s", 0)}
            if not self._signal_owned_locked(run_id, proc, sig):
                return 409, {"ok": False, "error": "Cannot verify a live worker in this session."}
            info["stop_requested"] = True
            info["force_killed"] = bool(force)
            info["status"] = "stopping"
            info["graceful_stop_timeout_s"] = 0 if force else effective_timeout_s
            self._write_job_meta(run_id, info)

        if not force:
            def _escalation_watchdog() -> None:
                deadline = time.monotonic() + max(0.5, float(effective_timeout_s))
                while time.monotonic() < deadline:
                    with self._lock:
                        if self._procs.get(run_id) is not proc or info.get("force_killed"):
                            return
                    time.sleep(0.2)
                with self._lock:
                    if not info.get("force_killed") and self._signal_owned_locked(run_id, proc, signal.SIGKILL):
                        info["force_killed"] = True
                        self._write_job_meta(run_id, info)

            threading.Thread(target=_escalation_watchdog, daemon=True).start()

        self.broadcaster.publish("job_status", {
            "run_id": run_id,
            "status": "stopping",
            "pid": proc.pid,
            "exit_code": None,
            "tool": info.get("tool"),
            "stage_id": info.get("stage_id"),
            "resumed_from": info.get("resumed_from"),
            "graceful": not force,
            "timeout_s": 0 if force else effective_timeout_s,
            "ts": datetime.now(timezone.utc).isoformat(),
        })
        return 200, {
            "ok": True,
            "run_id": run_id,
            "status": "stopping",
            "forced": force,
            "timeout_s": 0 if force else effective_timeout_s,
        }

    def resume_job(self, old_run_id: str, overrides: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """One-click seamless resume of an interrupted/paused run preserving Adam+LR or partial bank."""
        self._refresh_recovery(force=True)
        detail = read_run_detail(self.repo_root, old_run_id, self.snapshot())
        if detail is None:
            return 404, {"ok": False, "error": f"Run {old_run_id!r} not found"}

        run = detail["run"]
        if run.get("recovered") and (run["active"] or run["status"] == "held"):
            return 409, {"ok": False, "error": "This run belongs to another dashboard session."}
        if not run.get("resumable"):
            if run.get("status") == "interrupted":
                self._process_queue()
            return 400, {
                "ok": False,
                "error": f"Run {old_run_id!r} is not resumable (status={run.get('status')!r}, no resume state or checkpoint found).",
            }

        old_meta = self._read_job_meta(old_run_id)
        orig_payload = old_meta.get("original_payload")
        if not isinstance(orig_payload, dict):
            orig_payload = {}

        tool = run.get("tool") or orig_payload.get("tool")
        resume_kind = run.get("resume_kind")
        resume_state = run.get("resume_state_path")

        payload: dict[str, Any] = {
            **orig_payload,
            "tool": tool,
            "stage_id": run.get("stage_id") or orig_payload.get("stage_id"),
            "game_mode": (
                orig_payload.get("game_mode")
                or ("cubeless-money" if run.get("track") == "cubeless_prob5" else "cubeful-money")
            ),
            "save_path": run.get("save_path") or orig_payload.get("save_path"),
            "device": run.get("device") or orig_payload.get("device") or "mlx",
            "oneply": bool(run.get("oneply") if run.get("oneply") is not None else orig_payload.get("oneply", False)),
            "auto_resume": True,
            "save_every_minutes": orig_payload.get("save_every_minutes", 15.0),
            "resumed_from": old_run_id,
            # A resume is a new operator action. Never reuse a saved reservation.
            "reservation": (overrides or {}).get("reservation"),
        }
        payload.pop("depends_on", None)
        payload.pop("run_id", None)
        if resume_kind == "exact_state" and resume_state:
            payload["resume_state_path"] = resume_state
            payload.pop("expand", None)
            if tool == "train_batch" and not orig_payload.get("game_mode"):
                # An imported run need not have the default cubeful recipe.
                payload.pop("game_mode", None)
        elif resume_kind == "partial_bank":
            for key in label_bank.RECIPE_KEYS:
                payload.pop(key, None)
            payload.update(run["label_bank_settings"])
            payload["resume_state_path"] = resume_state
            if not payload.get("base_ckpt"):
                return 400, {"ok": False, "error": "Cannot resume label bank without the original teacher model."}
        elif resume_kind == "checkpoint_only" and resume_state:
            payload["base_ckpt"] = resume_state
            payload["expand"] = False
            payload.pop("resume_state_path", None)
            if run.get("episodes_remaining") and int(run["episodes_remaining"]) > 0:
                payload["episodes"] = int(run["episodes_remaining"])

        if overrides and isinstance(overrides, dict):
            for k in ("caffeinate", "save_every_minutes", "workers", "device", "allow_concurrent"):
                if k in overrides:
                    payload[k] = overrides[k]

        with self._lock:
            if old_run_id in self._resuming or self._replacement_run_id_locked(old_run_id) != old_run_id:
                return 409, {"ok": False, "error": f"Run {old_run_id!r} is already resuming or has been resumed."}
            self._resuming.add(old_run_id)

        try:
            status, res = self.start_job(payload)
            if status not in (201, 202):
                return status, res

            new_run_id = res["run_id"]
            now_iso = datetime.now(timezone.utc).isoformat()
            rebound_children: list[str] = []
            rebound_events: list[dict[str, Any]] = []
            with self._lock:
                current = self._jobs.get(old_run_id)
                if current is None or current.get("recovered"):
                    # Merge the link into the latest owner result. The launch may
                    # have taken long enough for an inferred exit to be resolved.
                    predecessor = self._read_job_meta(old_run_id)
                    if lifecycle.pending(predecessor):
                        predecessor.update(active=False, status=run["status"])
                    predecessor.setdefault("run_id", old_run_id)
                    predecessor.setdefault("status", run["status"])
                else:
                    predecessor = current
                predecessor.setdefault("resumed_as", new_run_id)
                if current is not None:
                    current["resumed_as"] = predecessor["resumed_as"]
                self._write_job_meta(old_run_id, predecessor)
                for child_id, child_info in self._jobs.items():
                    deps = child_info.get("depends_on") or []
                    if child_info.get("status") != "queued" or old_run_id not in deps:
                        continue
                    new_deps = list(dict.fromkeys(new_run_id if dep == old_run_id else dep for dep in deps))
                    child_info["depends_on"] = new_deps
                    if isinstance(child_info.get("original_payload"), dict):
                        child_info["original_payload"]["depends_on"] = list(new_deps)
                    self._write_job_meta(child_id, child_info)
                    rebound_children.append(child_id)
                    rebound_events.append({
                        "run_id": child_id,
                        "status": "queued",
                        "pid": None,
                        "exit_code": None,
                        "tool": child_info.get("tool"),
                        "stage_id": child_info.get("stage_id"),
                        "depends_on": list(new_deps),
                        "resources": list(child_info.get("resources") or []),
                        "graceful": False,
                        "ts": now_iso,
                    })
            for ev in rebound_events:
                self.broadcaster.publish("job_status", ev)
            res["resumed_from"] = old_run_id
            res["resume_kind"] = resume_kind
            res["resume_state_path"] = resume_state
            res["rebound_children"] = rebound_children
            return status, res
        finally:
            with self._lock:
                self._resuming.remove(old_run_id)
            self._process_queue()

    def _watch_process(self, run_id: str, proc: subprocess.Popen[str], log_abs: Path) -> None:
        try:
            with log_abs.open("a", encoding="utf-8", buffering=1) as lf:
                assert proc.stdout is not None
                for line in proc.stdout:
                    lf.write(line)
                    text = line.rstrip("\r\n")
                    self.broadcaster.publish("log", {
                        "run_id": run_id,
                        "line": text,
                        "ts": datetime.now(timezone.utc).isoformat(),
                    })
        except Exception:
            pass
        # Do not reap between the stop handler's identity check and killpg.
        while True:
            with self._lock:
                rc = proc.poll()
                if rc is not None:
                    break
            time.sleep(0.05)
        ended_iso = datetime.now(timezone.utc).isoformat()
        with self._lock:
            self._procs.pop(run_id, None)
            info = self._jobs.get(run_id)
            if info:
                was_stopped = bool(info.get("stop_requested")) or rc in (-signal.SIGTERM, 143)
                # Detect clean interrupt save from metrics.jsonl or sidecar files
                interrupted_clean = worker_reported_pause(log_abs.with_name("metrics.jsonl"), run_id, info)
                sp = info.get("save_path")
                if not interrupted_clean and was_stopped and sp:
                    if any((self.repo_root / f"{sp}{suffix}").is_file()
                           for suffix in (".resume.pt", *label_bank.PARTIAL_SUFFIXES)):
                        interrupted_clean = True

                if info.get("force_killed"):
                    final_status = "killed"
                elif interrupted_clean:
                    final_status = "interrupted"
                elif was_stopped:
                    final_status = "stopped"
                else:
                    final_status = "completed" if rc == 0 else "failed"

                info["active"] = False
                info["status"] = final_status
                info["exit_code"] = rc
                info["ended_at"] = ended_iso
                self._write_job_meta(run_id, info)
                tool = info.get("tool")
                stage_id = info.get("stage_id")
                resumed_from = info.get("resumed_from")
            else:
                final_status = "completed" if rc == 0 else "failed"
                tool = None
                stage_id = None
                resumed_from = None

        self.broadcaster.publish("job_status", {
            "run_id": run_id,
            "status": final_status,
            "pid": proc.pid,
            "exit_code": rc,
            "tool": tool,
            "stage_id": stage_id,
            "resumed_from": resumed_from,
            "graceful": False,
            "ts": ended_iso,
        })

        # Advance any queued DAG children or resource-waiting jobs
        self._process_queue()

    def _maybe_trigger_post_checkpoint_eval(
        self,
        run_id: str,
        ev: dict[str, Any],
        seen_ckpts: set[str],
    ) -> None:
        """Optionally trigger a non-blocking Tier-1 NEON VR eval (`--single-pass`) on checkpoint events."""
        if self._shutting_down:
            return
        with self._lock:
            info = self._jobs.get(run_id)
            if not info:
                return
            cfg = info.get("post_checkpoint_eval")
            if not isinstance(cfg, dict):
                return
            track = str(info.get("track") or "cubeful-money")
            stage_id = info.get("stage_id")
            prev_eval_ids = list(info.get("auto_eval_jobs") or [])
            reservation = (info.get("original_payload") or {}).get("reservation")

        kind = ev.get("kind")
        allowed_kinds = cfg.get("kinds") or ["periodic", "final"]
        if kind is not None and str(kind) not in allowed_kinds:
            return

        raw_path = ev.get("path") or ev.get("save_path")
        if not isinstance(raw_path, str) or not raw_path.strip().endswith(".pt"):
            return
        ckpt_rel, err = job_path(raw_path, self.repo_root)
        if err or not ckpt_rel or ckpt_rel in seen_ckpts:
            return
        if not (self.repo_root / ckpt_rel).is_file():
            return
        seen_ckpts.add(ckpt_rel)

        # Serialize multiple auto-evals for the same training run if a prior one is still pending
        depends_on: list[str] = []
        training_active = False
        with self._lock:
            if prev_eval_ids:
                last_eval_id = prev_eval_ids[-1]
                last_info = self._jobs.get(last_eval_id)
                if last_info and (last_info.get("active") or last_info.get("status") in ("queued", "starting")):
                    depends_on = [last_eval_id]
            training_active = any(
                (j.get("active") or j.get("status") == "starting")
                and j.get("tool") in ("train_batch", "train_prob5", "distill")
                for j in self._jobs.values()
            )

        eval_workers = (
            min(int(cfg["workers"]), AUTO_EVAL_CONCURRENT_MAX_WORKERS)
            if training_active
            else int(cfg["workers"])
        )
        eval_seq = len(prev_eval_ids) + 1
        eval_payload: dict[str, Any] = {
            "tool": "variance",
            "reservation": reservation,
            "game_mode": "cubeless-money" if track == "cubeless_prob5" else "cubeful-money",
            "side1": ckpt_rel,
            "side2": cfg["side2"],
            "reference": cfg["reference"],
            "pairs": cfg["pairs"],
            "backend": cfg["backend"],
            "workers": eval_workers,
            "allow_concurrent": True,
            "caffeinate": False,
            "run_id": f"{run_id}_eval_{eval_seq}",
            "stage_id": stage_id,
            "env_overrides": {"BG_EVAL_QOS": "utility"},
        }
        if depends_on:
            eval_payload["depends_on"] = depends_on

        status, res = self.start_job(eval_payload)
        if status in (201, 202) and res.get("run_id"):
            eval_rid = res["run_id"]
            with self._lock:
                cur = self._jobs.get(run_id)
                if cur is not None:
                    cur.setdefault("auto_eval_jobs", []).append(eval_rid)
                    self._write_job_meta(run_id, cur)
            self.broadcaster.publish("auto_eval", {
                "parent_run_id": run_id,
                "eval_run_id": eval_rid,
                "checkpoint": ckpt_rel,
                "status": res.get("status"),
                "pairs": cfg["pairs"],
                "ts": datetime.now(timezone.utc).isoformat(),
            })
        else:
            error = res.get("error", "Could not start checkpoint evaluation")
            with self._lock:
                cur = self._jobs.get(run_id)
                if cur is not None:
                    cur["auto_eval_error"] = error
                    self._write_job_meta(run_id, cur)
            self.broadcaster.publish("auto_eval", {
                "parent_run_id": run_id, "checkpoint": ckpt_rel, "status": "failed", "error": error,
            })

    def _tail_metrics(self, run_id: str, metrics_abs: Path) -> None:
        offset = 0
        seen_eval_ckpts: set[str] = set()
        while True:
            with self._lock:
                info = self._jobs.get(run_id)
                active = bool(info and info.get("active"))
            try:
                file_size = metrics_abs.stat().st_size
            except OSError:
                file_size = -1
            if file_size > offset:
                try:
                    with metrics_abs.open("r", encoding="utf-8", errors="replace") as mf:
                        mf.seek(offset)
                        while True:
                            line = mf.readline()
                            if not line:
                                break
                            if not line.endswith("\n") and active:
                                break
                            offset = mf.tell()
                            s = line.strip()
                            if not s:
                                continue
                            try:
                                ev = json.loads(s)
                            except json.JSONDecodeError:
                                continue
                            self.broadcaster.publish("metric", {"run_id": run_id, "data": ev})
                            if isinstance(ev, dict) and ev.get("event") == "checkpoint":
                                self._maybe_trigger_post_checkpoint_eval(run_id, ev, seen_eval_ckpts)
                except OSError:
                    pass
            elif 0 <= file_size < offset:
                offset = 0
            if not active:
                break
            time.sleep(0.2)

    def shutdown(self) -> None:
        # Wait until any child between Popen and watcher registration is visible.
        with self._launch_lock, self._lock:
            self._shutting_down = True
            queued_ids = [
                rid for rid in self._queue_order
                if rid in self._jobs and self._jobs[rid].get("status") == "queued"
            ]
            workers = list(self._procs.items())
        for rid in queued_ids:
            self.stop_job(rid)
        # A child may have exited just before stop_job checked it. Its watcher
        # still needs to finish persisting the result before the process exits.
        active_ids = [
            rid for rid, proc in workers
            if self.stop_job(rid)[0] == 200 or getattr(proc, "returncode", None) is not None
        ]
        # Let the watcher publish the final record before the launcher exits.
        deadline = time.monotonic() + ONEPLY_GRACEFUL_STOP_TIMEOUT_S + 2
        while active_ids and time.monotonic() < deadline:
            with self._lock:
                if not any(self._jobs[rid].get("active") for rid in active_ids):
                    break
            time.sleep(0.05)
