#!/usr/bin/env python3
"""Standalone SWA / tail checkpoint averager for PureTD (`TDNetwork` & `ProbNetwork`).

Averages multiple checkpoints from a training tail in float64 precision (then
casts back to the source dtype), preserving full architecture metadata and
recording source paths, md5 digests, and weights in `train_params`. Never
overwrites an existing `--save` target (uses `_unique_ckpt_path`).

Usage:
    python tools/average_checkpoints.py ckpt1.pt ckpt2.pt ckpt3.pt --save out.pt
    python tools/average_checkpoints.py ckpt1.pt ckpt2.pt --weights 0.3,0.7 --save out.pt
"""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import sys
import time
from typing import Dict, List, Optional, Sequence

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from tools.metrics_log import MetricsLogger


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _parse_weights(raw: Optional[str], n: int) -> List[float]:
    if raw is None:
        return [1.0 / n] * n
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if len(parts) != n:
        raise SystemExit(
            f"ERROR: --weights has {len(parts)} value(s), expected {n} to match checkpoints"
        )
    vals: List[float] = []
    for p in parts:
        try:
            v = float(p)
        except ValueError:
            raise SystemExit(f"ERROR: invalid float in --weights: {p!r}")
        if not math.isfinite(v) or v < 0.0:
            raise SystemExit(f"ERROR: --weights entries must be finite and >= 0 (got {v})")
        vals.append(v)
    total = sum(vals)
    if total <= 0.0:
        raise SystemExit("ERROR: --weights sum must be > 0")
    return [v / total for v in vals]


def _extract_spec(ckpt: dict, path: str) -> dict:
    mt = ckpt.get("model_type")
    sd = ckpt.get("state_dict")
    if not isinstance(sd, dict) or not sd:
        raise ValueError(f"{path}: missing or empty state_dict")
    is_prob5 = (mt == "prob5") or ("head.weight" in sd) or (ckpt.get("output_mode") == "prob5")
    if is_prob5:
        model_type = "prob5"
        output_mode = "prob5"
        raw_logits = bool(ckpt.get("raw_logits", False))
    else:
        if mt is not None and mt != "td":
            raise ValueError(f"{path}: unsupported model_type={mt!r}")
        model_type = "td"
        output_mode = ckpt.get("output_mode", "probability")
        raw_logits = False
    hidden_sizes = list(ckpt["hidden_sizes"])
    input_size = int(ckpt.get("input_size", 196))
    encoder_name = str(ckpt.get("encoder_name", "perspective196"))
    activation = str(ckpt.get("activation", "relu")).lower()
    return {
        "model_type": model_type,
        "hidden_sizes": hidden_sizes,
        "input_size": input_size,
        "output_mode": output_mode,
        "encoder_name": encoder_name,
        "activation": activation,
        "raw_logits": raw_logits,
    }


def average_checkpoints(
    paths: Sequence[str],
    save_path: str,
    weights: Optional[Sequence[float]] = None,
    *,
    argv: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """Validate and average checkpoints in float64, saving via `_unique_ckpt_path`."""
    import torch
    from model import ProbNetwork, TDNetwork
    from trainer import _unique_ckpt_path

    if len(paths) < 2:
        raise ValueError("average_checkpoints requires at least 2 input checkpoints")

    if weights is None:
        norm_w = [1.0 / len(paths)] * len(paths)
    else:
        if len(weights) != len(paths):
            raise ValueError(f"weights length ({len(weights)}) != checkpoints ({len(paths)})")
        if any((not math.isfinite(w)) or w < 0.0 for w in weights):
            raise ValueError("weights must be finite and >= 0")
        s = float(sum(weights))
        if s <= 0.0:
            raise ValueError("weights sum must be > 0")
        norm_w = [float(w) / s for w in weights]

    ckpts = []
    specs = []
    md5s = []
    for p in paths:
        if not os.path.isfile(p):
            raise FileNotFoundError(f"checkpoint not found: {p}")
        ckpt = torch.load(p, map_location="cpu", weights_only=True)
        spec = _extract_spec(ckpt, p)
        ckpts.append(ckpt)
        specs.append(spec)
        md5s.append(_md5(p))

    ref_spec = specs[0]
    ref_sd = ckpts[0]["state_dict"]
    ref_keys = list(ref_sd.keys())

    for idx in range(1, len(paths)):
        sp = specs[idx]
        for field in (
            "model_type",
            "hidden_sizes",
            "input_size",
            "output_mode",
            "encoder_name",
            "activation",
            "raw_logits",
        ):
            if sp[field] != ref_spec[field]:
                raise ValueError(
                    f"checkpoint mismatch at {paths[idx]}: {field}={sp[field]!r} "
                    f"!= {ref_spec[field]!r} (from {paths[0]})"
                )
        sd = ckpts[idx]["state_dict"]
        if list(sd.keys()) != ref_keys:
            raise ValueError(
                f"state_dict keys mismatch between {paths[0]} and {paths[idx]}"
            )
        for k in ref_keys:
            if sd[k].shape != ref_sd[k].shape:
                raise ValueError(
                    f"tensor shape mismatch for {k!r} in {paths[idx]}: "
                    f"{tuple(sd[k].shape)} != {tuple(ref_sd[k].shape)}"
                )

    avg_sd = {}
    for k in ref_keys:
        t0 = ref_sd[k]
        if t0.is_floating_point():
            acc = torch.zeros_like(t0, dtype=torch.float64)
            for ckpt, w in zip(ckpts, norm_w):
                acc.add_(ckpt["state_dict"][k].to(dtype=torch.float64), alpha=w)
            avg_sd[k] = acc.to(dtype=t0.dtype)
        else:
            for idx in range(1, len(ckpts)):
                if not torch.equal(ckpts[idx]["state_dict"][k], t0):
                    raise ValueError(
                        f"non-floating tensor {k!r} differs between {paths[0]} and {paths[idx]}"
                    )
            avg_sd[k] = t0.clone()

    if ref_spec["model_type"] == "prob5":
        net = ProbNetwork(
            hidden_sizes=ref_spec["hidden_sizes"],
            input_size=ref_spec["input_size"],
            activation=ref_spec["activation"],
            encoder_name=ref_spec["encoder_name"],
            raw_logits=ref_spec["raw_logits"],
        )
    else:
        net = TDNetwork(
            hidden_sizes=ref_spec["hidden_sizes"],
            input_size=ref_spec["input_size"],
            activation=ref_spec["activation"],
            encoder_name=ref_spec["encoder_name"],
            output_mode=ref_spec["output_mode"],
        )
    net.load_state_dict(avg_sd)

    last_tp = ckpts[-1].get("train_params") or {}
    train_params: Dict[str, object] = {
        "swa": True,
        "encoder": ref_spec["encoder_name"],
        "averaged_from": [os.path.basename(p) for p in paths],
        "averaged_paths": [os.path.abspath(p) for p in paths],
        "averaged_md5s": md5s,
        "averaged_weights": norm_w,
    }
    if "game_mode" in last_tp:
        train_params["game_mode"] = last_tp["game_mode"]
    if argv is not None:
        train_params["argv"] = " ".join(["tools/average_checkpoints.py", *argv])

    parent = os.path.dirname(os.path.abspath(save_path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    final_path = _unique_ckpt_path(save_path)
    net.save(final_path, train_params=train_params)
    if final_path != save_path:
        print(
            f"NOTE: {save_path} already exists -- averaged checkpoint saved to "
            f"{final_path} instead (never overwrite)."
        )
    else:
        print(f"Saved SWA checkpoint to {final_path}")

    return {
        "saved_path": final_path,
        "n_checkpoints": len(paths),
        "weights": norm_w,
        "spec": ref_spec,
        "md5s": md5s,
    }


def main(argv: Optional[Sequence[str]] = None) -> Dict[str, object]:
    ap = argparse.ArgumentParser(
        description="Average multiple PureTD checkpoints (SWA tail averaging) in float64."
    )
    ap.add_argument(
        "checkpoints",
        nargs="+",
        help="2 or more input .pt checkpoints with identical architecture",
    )
    ap.add_argument("--save", required=True, help="Output .pt checkpoint path")
    ap.add_argument(
        "--weights",
        default=None,
        help="Optional comma-separated non-negative weights (normalized to sum to 1)",
    )
    ap.add_argument(
        "--metrics-log",
        default=None,
        help="Path to write JSONL telemetry (or set BG_METRICS_LOG)",
    )
    args = ap.parse_args(argv)
    if len(args.checkpoints) < 2:
        raise SystemExit("ERROR: provide at least 2 checkpoints to average")
    weights = _parse_weights(args.weights, len(args.checkpoints))
    args_list = sys.argv[1:] if argv is None else list(argv)

    mlog = MetricsLogger(args.metrics_log, tool="average_checkpoints")
    mlog.run_start(
        total_items=len(args.checkpoints),
        checkpoints=list(args.checkpoints),
        weights=weights,
        save_path=args.save,
        argv=["tools/average_checkpoints.py", *args_list],
    )
    t0 = time.perf_counter()
    try:
        res = average_checkpoints(
            args.checkpoints, args.save, weights=weights, argv=args_list
        )
        dt = time.perf_counter() - t0
        spec = res["spec"]
        print(
            f"Averaged {len(args.checkpoints)} {spec['model_type']} checkpoints "
            f"(hidden={spec['hidden_sizes']}, in={spec['input_size']}, "
            f"mode={spec['output_mode']}) in {dt:.2f}s"
        )
        mlog.checkpoint(path=res["saved_path"], kind="final")
        mlog.run_end(
            status="ok",
            elapsed_s=round(dt, 3),
            final_checkpoint=res["saved_path"],
            n_checkpoints=len(args.checkpoints),
        )
        return res
    except ValueError as e:
        mlog.run_end(status="error", elapsed_s=round(time.perf_counter() - t0, 3), error=str(e))
        raise SystemExit(f"ERROR: {e}")
    except BaseException as e:
        mlog.run_end(status="error", elapsed_s=round(time.perf_counter() - t0, 3), error=str(e))
        raise
    finally:
        mlog.close()


if __name__ == "__main__":
    main()
