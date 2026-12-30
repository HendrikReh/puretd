"""PureTD Steering Advisor & VR H2H Statistical Power Calculator.

Grounded in PureTD's measured Apple Silicon M4 Pro physics and empirical
playing-strength laws (no guesswork, no placeholder recommendations).
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
import os
from pathlib import Path
import re
import shlex
import statistics
from typing import Any

from .paths import confined
from .registry import compute_l2_footprint, recommended_collect_workers


def _default_neon_workers() -> int:
    return max(1, os.cpu_count() or 14)


def _hidden_from_run(run: dict[str, Any] | None) -> list[int]:
    if not isinstance(run, dict):
        return [512, 512, 256, 256]
    hs = run.get("hidden_sizes")
    if isinstance(hs, list) and hs:
        try:
            return [int(x) for x in hs]
        except (ValueError, TypeError):
            pass
    arch_lbl = str(run.get("arch_label") or "")
    m = re.search(r"\[([0-9,\s]+)\]", arch_lbl)
    if m:
        vals = [int(x.strip()) for x in m.group(1).split(",") if x.strip().isdigit()]
        if vals:
            return vals
    return [512, 512, 256, 256]


# ---------------------------------------------------------------------------
# VR H2H Statistical Power Calculator
# ---------------------------------------------------------------------------

# Measured on M4 Pro (10P+4E) via experiments/head_to_head/variance.py (beta=1)
POWER_PROFILES: dict[str, dict[str, Any]] = {
    "cubeful_0p": {
        "label": "Cubeful 0-ply vs Incumbent 0-ply",
        "game_mode": "cubeful-money",
        "sigma_pair_meq": 145.0,
        "neon_pairs_per_sec": 92.0,
        "rust_pairs_per_sec": 62.0,
        "default_side1": "working_models/cand_cf.pt",
        "default_side2": "best_models/experimental/cubeful_money_768_768_256_256_256.pt",
        "default_reference": "best_models/cubeful_money_512_512_256_256.pt",
        "plies1": 0,
        "plies2": 0,
    },
    "prob5_0p": {
        "label": "Prob5 0-ply vs Incumbent 0-ply",
        "game_mode": "cubeless-money",
        "sigma_pair_meq": 60.0,
        "neon_pairs_per_sec": 82.0,
        "rust_pairs_per_sec": 54.0,
        "default_side1": "working_models/cand_p5.pt",
        "default_side2": "best_models/experimental/cubeless_prob5_768_768_256_256_256.pt",
        "default_reference": "best_models/cubeless_prob5_512_512_256_256.pt",
        "plies1": 0,
        "plies2": 0,
    },
    "cubeful_vs_gnubg0": {
        "label": "Cubeful 0-ply vs GNUbg 1.08 0-ply",
        "game_mode": "cubeful-money",
        "sigma_pair_meq": 205.0,
        "neon_pairs_per_sec": 12.0,
        "rust_pairs_per_sec": 10.5,
        "default_side1": "working_models/cand_cf.pt",
        "default_side2": "gnubg-ext",
        "default_reference": "best_models/cubeful_money_512_512_256_256.pt",
        "plies1": 0,
        "plies2": 0,
    },
    "prob5_vs_gnubg0": {
        "label": "Prob5 0-ply vs GNUbg 1.08 0-ply",
        "game_mode": "cubeless-money",
        "sigma_pair_meq": 83.0,
        "neon_pairs_per_sec": 12.0,
        "rust_pairs_per_sec": 10.5,
        "default_side1": "working_models/cand_p5.pt",
        "default_side2": "gnubg-ext",
        "default_reference": "best_models/cubeless_prob5_512_512_256_256.pt",
        "plies1": 0,
        "plies2": 0,
    },
    "cubeful_2v1": {
        "label": "Cubeful 2-ply vs 2-ply / 1-ply (Rust)",
        "game_mode": "cubeful-money",
        "sigma_pair_meq": 145.0,
        "neon_pairs_per_sec": 0.0,
        "rust_pairs_per_sec": 0.47,
        "default_side1": "working_models/cand_cf.pt",
        "default_side2": "best_models/experimental/cubeful_money_768_768_256_256_256.pt",
        "default_reference": "best_models/cubeful_money_512_512_256_256.pt",
        "plies1": 2,
        "plies2": 2,
    },
    "prob5_2v1": {
        "label": "Prob5 2-ply vs 2-ply / 1-ply (Rust)",
        "game_mode": "cubeless-money",
        "sigma_pair_meq": 60.0,
        "neon_pairs_per_sec": 0.0,
        "rust_pairs_per_sec": 0.73,
        "default_side1": "working_models/cand_p5.pt",
        "default_side2": "best_models/experimental/cubeless_prob5_768_768_256_256_256.pt",
        "default_reference": "best_models/cubeless_prob5_512_512_256_256.pt",
        "plies1": 2,
        "plies2": 2,
    },
}


def calculate_power(payload: dict[str, Any]) -> dict[str, Any]:
    """Compute exact paired-game VR statistical power & M4 Pro wall-clock estimates."""
    matchup = str(payload.get("matchup") or "cubeful_0p")
    if matchup not in POWER_PROFILES:
        matchup = "cubeful_0p"
    prof = POWER_PROFILES[matchup]
    sigma = float(prof["sigma_pair_meq"])

    pairs_in = payload.get("pairs")
    target_ci_in = payload.get("target_ci_meq")

    if pairs_in is not None and str(pairs_in).strip() != "":
        pairs = max(100, min(1_000_000, int(float(pairs_in))))
    elif target_ci_in is not None and str(target_ci_in).strip() != "":
        target_ci = max(0.2, min(50.0, float(target_ci_in)))
        pairs = int(math.ceil((1.96 * sigma / target_ci) ** 2))
        # Round nicely up to nearest 100
        pairs = max(100, min(1_000_000, ((pairs + 99) // 100) * 100))
    else:
        pairs = 5000 if "2v1" not in matchup else 1000

    games = pairs * 2
    ci_half_width = round(1.96 * sigma / math.sqrt(pairs), 2)
    mde_80 = round(2.8016 * sigma / math.sqrt(pairs), 2)

    neon_pps = float(prof["neon_pairs_per_sec"])
    rust_pps = float(prof["rust_pairs_per_sec"])
    est_min_neon = round((pairs / neon_pps) / 60.0, 2) if neon_pps > 0 else None
    est_min_rust = round((pairs / rust_pps) / 60.0, 2) if rust_pps > 0 else None

    side1 = str(payload.get("side1") or prof["default_side1"]).strip()
    side2 = str(payload.get("side2") or prof["default_side2"]).strip()
    reference = str(payload.get("reference") or prof["default_reference"]).strip()
    game_mode = prof["game_mode"]
    plies1 = int(payload.get("plies1") if payload.get("plies1") is not None else prof["plies1"])
    plies2 = int(payload.get("plies2") if payload.get("plies2") is not None else prof["plies2"])

    if pairs < 2500:
        tier_label = "Sanity / 2-Ply Spot Check" if "2v1" in matchup else "Quick Smoke"
    elif pairs <= 10000:
        tier_label = "Tier 1 — Fast Checkpoint Screening"
    elif pairs <= 50000:
        tier_label = "Tier 2 — Promotion Gate"
    else:
        tier_label = "Tier 3 — Grandmaster Certification"

    ply_flags = ""
    if plies1 > 0 or plies2 > 0:
        ply_flags = f" --plies1 {plies1} --plies2 {plies2} --rust-preset play-2ply"

    neon_workers = _default_neon_workers()
    cmd_neon = (
        f".venv/bin/python experiments/head_to_head/variance.py --backend neon --single-pass "
        f"--game-mode {game_mode} --side1 {shlex.quote(side1)} --side2 {shlex.quote(side2)} "
        f"--reference {shlex.quote(reference)} --pairs {pairs} --workers {neon_workers}"
    ) if neon_pps > 0 else None

    cmd_rust = (
        f"rust/puretd-py/.venv/bin/python experiments/head_to_head/variance.py --backend rust --single-pass "
        f"--game-mode {game_mode} --side1 {shlex.quote(side1)} --side2 {shlex.quote(side2)}{ply_flags} "
        f"--reference {shlex.quote(reference)} --pairs {pairs} --workers 10 --rust-threads 1 --rust-cache-mb 16"
    )

    composer_neon = (
        {
            "tool": "variance",
            "game_mode": game_mode,
            "side1": side1,
            "side2": side2,
            "reference": reference,
            "pairs": pairs,
            "backend": "neon",
            "workers": neon_workers,
            "plies1": 0,
            "plies2": 0,
        }
        if neon_pps > 0
        else None
    )
    composer_rust = {
        "tool": "variance",
        "game_mode": game_mode,
        "side1": side1,
        "side2": side2,
        "reference": reference,
        "pairs": pairs,
        "backend": "rust",
        "workers": 10,
        "plies1": plies1,
        "plies2": plies2,
    }

    return {
        "matchup": matchup,
        "label": prof["label"],
        "sigma_pair_meq": sigma,
        "pairs": pairs,
        "games": games,
        "ci_half_width_meq": ci_half_width,
        "mde_80_meq": mde_80,
        "est_minutes_m4_neon": est_min_neon,
        "est_minutes_m4_rust": est_min_rust,
        "neon_pairs_per_sec": neon_pps if neon_pps > 0 else None,
        "rust_pairs_per_sec": rust_pps,
        "command_neon": cmd_neon,
        "command_rust": cmd_rust,
        "composer_payload_neon": composer_neon,
        "composer_payload_rust": composer_rust,
        "tier_label": tier_label,
    }


# ---------------------------------------------------------------------------
# Steering Advisor Diagnostic Engine
# ---------------------------------------------------------------------------

GUARDRAILS: list[str] = [
    "Never judge playing strength from TD self-play loss alone — the opponent co-evolves; always gate via fixed-baseline VR H2H (`variance.py`).",
    "Gate every ExIt / distillation checkpoint at BOTH 0-ply AND 2-ply H2H — avoid low-anchor ranking loss which hurts 2-ply absolute equity averaging.",
    "Never train on narrow hard-contact subsets alone — mix broad self-play corpus (weight 1.0) with 2×–4× upweighted hard contact/cube/rival rows.",
    "Keep ReLU activation and hidden widths as multiples of 32/64/128/256 for BGNV v2 & sparse NEON speed (17–28% active neurons).",
]


def _detect_swa_groups(repo_root: Path) -> list[dict[str, Any]]:
    """Find periodic checkpoint clusters (`*_ep<N>.pt`) in `working_models/` eligible for tail-5 SWA."""
    wm = repo_root / "working_models"
    if not confined(repo_root, wm) or not wm.is_dir():
        return []
    groups: dict[str, list[tuple[int, str]]] = {}
    pat = re.compile(r"^(.+)_ep(\d+)\.pt$")
    for p in sorted(wm.glob("*_ep*.pt")):
        if not confined(repo_root, p) or not p.is_file():
            continue
        m = pat.match(p.name)
        if not m:
            continue
        stem, ep = m.group(1), int(m.group(2))
        groups.setdefault(stem, []).append((ep, f"working_models/{p.name}"))
    eligible: list[dict[str, Any]] = []
    for stem, entries in groups.items():
        if len(entries) < 2:
            continue
        swa_out = wm / f"{stem}_swa.pt"
        if not confined(repo_root, swa_out) or swa_out.exists():
            continue
        entries.sort(key=lambda x: x[0])
        tail = [path for _, path in entries[-5:]]
        eligible.append({
            "stem": stem,
            "count": len(entries),
            "tail_paths": tail,
            "save_path": f"working_models/{stem}_swa.pt",
        })
    return eligible


def build_advisor(
    repo_root: Path,
    models: list[dict[str, Any]],
    runs_data: dict[str, Any],
    run_detail: dict[str, Any] | None = None,
    system_info: dict[str, Any] | None = None,
    track: str = "cubeful-money",
) -> dict[str, Any]:
    """Generate prioritized, actionable steering diagnostics from live runs + repo state."""
    items: list[dict[str, Any]] = []
    is_cf = track != "cubeless_prob5"
    train_tool = "train_batch" if is_cf else "train_prob5"
    game_mode = "cubeful-money" if is_cf else "cubeless-money"

    active_run = runs_data.get("active_job")
    all_runs = runs_data.get("runs") or []
    target_run = (run_detail or {}).get("run") if run_detail else active_run
    series = (run_detail or {}).get("series") or []
    checkpoints = (run_detail or {}).get("checkpoints") or []
    evals = (run_detail or {}).get("evals") or runs_data.get("evals") or []

    # 0. High-priority card if any resumable interrupted/paused run exists
    resumable_runs = [r for r in all_runs if r.get("resumable") and not r.get("active")]
    if resumable_runs:
        rr = resumable_runs[0]
        r_kind = rr.get("resume_kind") or "checkpoint_only"
        r_note = rr.get("resume_note") or "Saved checkpoint ready to resume"
        items.append({
            "id": "resumable_run_available",
            "severity": "warning",
            "category": "strategy",
            "title": f"`{rr['run_id']}` stopped early and can resume",
            "evidence": f"{r_note} (`{rr.get('resume_state_path') or 'checkpoint'}`).",
            "recommendation": (
                "Click Resume Run to pick up seamlessly with exact Adam optimizer moments and LR schedule preserved."
                if r_kind == "exact_state"
                else (
                    "Click Resume Run to continue Rust ExIt labeling from the saved bank or shard journal."
                    if r_kind == "partial_bank"
                    else "Click Resume Run to continue from the latest saved weights checkpoint."
                )
            ),
            "composer_action": None,
            "power_action": None,
            "resume_action": {
                "run_id": rr["run_id"],
                "label": "Resume Run",
                "resume_kind": r_kind,
                "resume_note": r_note,
            },
        })

    # ------------------------------------------------------------------
    # A. Active / Selected Run Anomaly & Throughput Diagnostics
    # ------------------------------------------------------------------
    if target_run and series:
        run_id = target_run.get("run_id", "")
        run_tool = target_run.get("tool", train_tool)
        is_training_run = run_tool in ("train_batch", "train_prob5", "distill")
        run_hidden = _hidden_from_run(target_run)
        run_in = 200 if is_cf else 196
        run_out = 1 if is_cf else 5
        run_backend = str(target_run.get("collector_backend") or "neon").strip().lower()
        rec_backend = "cblas" if run_backend == "cblas" else "neon"
        rec_workers_cur = recommended_collect_workers(
            run_in, run_hidden, run_out,
            backend=rec_backend, oneply=bool(target_run.get("oneply")), device="mlx",
        )
        rec_workers_1ply = recommended_collect_workers(
            run_in, run_hidden, run_out,
            backend=rec_backend, oneply=True, device="mlx",
        )

        # 1. NaN / Inf or Loss Spike
        recent = series[-8:]
        has_nan = any(p.get("loss_raw_missing") for p in recent)
        valid_losses = [p["loss"] for p in series if p.get("loss") is not None]
        spike_detected = False
        spike_evidence = ""
        if len(valid_losses) >= 5:
            baseline_med = statistics.median(valid_losses[-6:-1])
            latest_loss = valid_losses[-1]
            if baseline_med > 1e-6 and latest_loss > max(baseline_med * 2.5, baseline_med + 0.01):
                spike_detected = True
                spike_evidence = (
                    f"Latest loss {latest_loss:.5f} spiked {latest_loss / baseline_med:.1f}× "
                    f"above trailing median {baseline_med:.5f} in run `{run_id}`."
                )

        if has_nan or spike_detected:
            latest_lr = target_run.get("lr") or 1e-5
            safe_lr = round(float(latest_lr) * 0.5, 9)
            rollback_ckpt = (
                checkpoints[-1]["path"]
                if checkpoints and checkpoints[-1].get("path")
                else (target_run.get("base_ckpt") or "best_models/cubeful_money_512_512_256_256.pt")
            )
            items.append({
                "id": "nan_loss_spike",
                "severity": "critical",
                "category": "anomaly",
                "title": "Loss spiked or became invalid: go back to a good checkpoint",
                "evidence": (
                    f"Non-finite (NaN/Inf) loss serialized in recent rounds of `{run_id}`."
                    if has_nan
                    else spike_evidence
                ),
                "recommendation": (
                    f"Stop the run, roll back to `{rollback_ckpt}`, cut LR to `{safe_lr:g}`, "
                    "and enforce `--grad-clip 1.0`."
                ),
                "composer_action": {
                    "label": "Compose Safe Rollback",
                    "payload": {
                        "tool": run_tool if run_tool in ("train_batch", "train_prob5") else train_tool,
                        "game_mode": game_mode,
                        "base_ckpt": rollback_ckpt,
                        "oneply": bool(target_run.get("oneply")),
                        "lr": safe_lr,
                        "end_lr": round(safe_lr * 0.05, 9),
                        "grad_clip": 1.0,
                        "workers": rec_workers_cur,
                        "device": "mlx",
                        "pipeline_collect": True,
                    },
                },
                "power_action": None,
            })

        # 2. Accidental Python Collector Fallback
        cb = target_run.get("collector_backend")
        if is_training_run and run_tool in ("train_batch", "train_prob5") and cb and str(cb).lower() not in ("neon", "cblas"):
            items.append({
                "id": "python_collector_fallback",
                "severity": "critical",
                "category": "throughput",
                "title": f"Games are being collected the slow way (`{cb}` instead of `neon`)",
                "evidence": (
                    f"Run `{run_id}` reports `collector_backend={cb}` "
                    f"(throughput: {target_run.get('ep_per_sec') or 'n/a'} ep/s). "
                    "Falling off `neon` costs 10×–20× wall-clock time on M4 Pro."
                ),
                "recommendation": (
                    "Remove flags that disable the C/NEON collector (`--boltzmann-temp`, `--oneply-acting`, "
                    "`--bf16-collect`, or explicit `BG_COLLECT_SHM`), and verify `c_api/libpuretd_neon.so`."
                ),
                "composer_action": {
                    "label": "Fix & Relaunch on NEON + MLX",
                    "payload": {
                        "tool": run_tool,
                        "game_mode": game_mode,
                        "base_ckpt": target_run.get("base_ckpt") or "best_models/cubeful_money_512_512_256_256.pt",
                        "oneply": bool(target_run.get("oneply")),
                        "boltzmann_temp": 0.0,
                        "oneply_acting": False,
                        "workers": rec_workers_cur,
                        "device": "mlx",
                        "pipeline_collect": True,
                    },
                },
                "power_action": None,
            })

        # 3. 0-Ply Loss Floor / Flat Trend -> Switch to --oneply
        if run_tool in ("train_batch", "train_prob5") and not target_run.get("oneply") and len(valid_losses) >= 6:
            tail_losses = valid_losses[-6:]
            rel_drop = (tail_losses[0] - tail_losses[-1]) / max(tail_losses[0], 1e-9)
            near_floor = tail_losses[-1] <= 0.0045
            flat_trend = abs(rel_drop) < 0.015
            if near_floor or flat_trend:
                next_ckpt = target_run.get("save_path") or target_run.get("base_ckpt") or "best_models/cubeful_money_512_512_256_256.pt"
                items.append({
                    "id": "zero_ply_loss_floor",
                    "severity": "warning",
                    "category": "strategy",
                    "title": "Loss has flattened: switch to one-ply training targets",
                    "evidence": (
                        f"Recent 6-round 0-ply loss is {tail_losses[-1]:.5f} "
                        f"(Δ = {rel_drop * 100:+.2f}% over 6 rounds; floor ~0.004)."
                    ),
                    "recommendation": (
                        "Further 0-ply episodes yield minimal strength gain. Switch to `--oneply` exact 21-roll "
                        "Bellman targets with annealed LR (`1.5e-5 -> 2e-7` cubeful / `1.2e-4 -> 1.5e-6` prob5)."
                    ),
                    "composer_action": {
                        "label": "Compose 1-Ply Continuation",
                        "payload": {
                            "tool": run_tool,
                            "game_mode": game_mode,
                            "base_ckpt": next_ckpt,
                            "oneply": True,
                            "episodes": 15_000_000,
                            "lr": 1.5e-5 if run_tool == "train_batch" else 1.2e-4,
                            "end_lr": 2e-7 if run_tool == "train_batch" else 1.5e-6,
                            "grad_clip": 1.0,
                            "save_every": 3_000_000,
                            "workers": rec_workers_1ply,
                            "device": "mlx",
                            "pipeline_collect": True,
                        },
                    },
                    "power_action": None,
                })

        # 4. E-Core Chunk Stragglers on 5L+ 1-Ply
        arch_lbl = str(target_run.get("arch_label") or "")
        is_5l_plus = any(tok in arch_lbl for tok in ("5L", "6L", "768", "1024"))
        cmd_str = str(target_run.get("command") or "")
        if target_run.get("oneply") and is_5l_plus and "BG_COLLECT_CHUNK_EPS=4" not in cmd_str:
            wide_1ply_workers = recommended_collect_workers(
                run_in,
                run_hidden if len(run_hidden) >= 5 or max(run_hidden) >= 768 else [768, 768, 512, 256, 256],
                run_out,
                backend=rec_backend,
                oneply=True,
                device="mlx",
            )
            items.append({
                "id": "ecore_chunk_straggler",
                "severity": "warning",
                "category": "throughput",
                "title": "Use smaller collection chunks for this large model",
                "evidence": (
                    f"1-ply run `{run_id}` ({arch_lbl}) is running without `BG_COLLECT_CHUNK_EPS=4` "
                    f"(current throughput: {target_run.get('ep_per_sec') or 'n/a'} ep/s)."
                ),
                "recommendation": (
                    "Default 1-ply chunk size (8 eps) causes M4 Pro's 4 E-cores to straggle behind the 10 P-cores "
                    "at round barriers. Export `BG_COLLECT_CHUNK_EPS=4` and use P-core workers to tighten round completion."
                ),
                "composer_action": {
                    "label": "Apply Chunk=4 Preset",
                    "payload": {
                        "tool": run_tool,
                        "game_mode": game_mode,
                        "base_ckpt": target_run.get("base_ckpt") or "best_models/experimental/cubeful_money_768_768_256_256_256.pt",
                        "oneply": True,
                        "workers": wide_1ply_workers,
                        "device": "mlx",
                        "pipeline_collect": True,
                        "env_overrides": {"BG_COLLECT_CHUNK_EPS": "4"},
                    },
                },
                "power_action": None,
            })

        # 5. Collect vs Train Bottleneck Ratio
        c_pct = target_run.get("collect_pct")
        if c_pct is not None:
            c_s = target_run.get("collect_s") or 0.0
            t_s = target_run.get("train_s") or 0.0
            if c_pct >= 90.0:
                items.append({
                    "id": "bottleneck_ratio",
                    "severity": "warning",
                    "category": "throughput",
                    "title": f"Collecting games takes most of the time ({c_pct:.0f}%)",
                    "evidence": f"Round timing: `collect_s={c_s:.2f}s` vs `train_s={t_s:.2f}s` (MLX GPU mostly idle).",
                    "recommendation": (
                        "Expected for 1-ply TD on M4 Pro (~96% CPU-bound). Ensure `--pipeline-collect` is enabled "
                        "to overlap GPU updates, and use Rust 14-core ExIt (`label_bank`) to get higher value per CPU-hour."
                    ),
                    "composer_action": None,
                    "power_action": None,
                })
            elif c_pct <= 35.0 and str(target_run.get("device") or "").lower() != "mlx":
                items.append({
                    "id": "bottleneck_ratio",
                    "severity": "warning",
                    "category": "throughput",
                    "title": f"Training on the CPU takes most of the time ({100 - c_pct:.0f}%)",
                    "evidence": f"Round timing: `train_s={t_s:.2f}s` vs `collect_s={c_s:.2f}s` on `{target_run.get('device') or 'cpu'}`.",
                    "recommendation": "Switch to `--device mlx` for 5.6×–10× faster Metal GPU updates on M4 Pro.",
                    "composer_action": {
                        "label": "Enable MLX GPU",
                        "payload": {
                            "tool": run_tool,
                            "game_mode": game_mode,
                            "device": "mlx",
                            "pipeline_collect": True,
                            "workers": rec_workers_cur,
                        },
                    },
                    "power_action": None,
                })
            else:
                items.append({
                    "id": "bottleneck_ratio",
                    "severity": "healthy",
                    "category": "throughput",
                    "title": f"Collecting ({c_pct:.0f}%) and training ({100 - c_pct:.0f}%) are balanced",
                    "evidence": f"`collect_s={c_s:.2f}s`, `train_s={t_s:.2f}s`, throughput `{target_run.get('ep_per_sec') or '—'} ep/s`.",
                    "recommendation": "Hardware utilization is healthy; keep monitoring loss stability and schedule Tier-1 VR eval at the next checkpoint.",
                    "composer_action": None,
                    "power_action": None,
                })

        # 6. Overlong game discards check
        disc = target_run.get("discarded_overlong")
        if disc and int(disc) > 20:
            items.append({
                "id": "overlong_discards",
                "severity": "warning",
                "category": "anomaly",
                "title": f"Many overlong games were discarded ({disc} in the last round)",
                "evidence": f"`discarded_overlong={disc}` in `{run_id}` suggests policy oscillation or weak bearoff play.",
                "recommendation": "Inspect recent checkpoint with a quick 1,000-pair VR H2H and check LR / `--grad-clip 1.0`.",
                "composer_action": None,
                "power_action": {"matchup": "cubeful_0p" if is_cf else "prob5_0p", "pairs": 2500},
            })

    # ------------------------------------------------------------------
    # B. Strategic Grandmaster Steering (Real Repo Inventory + Gaps)
    # ------------------------------------------------------------------
    cf_4l = next((m for m in models if m["path"] == "best_models/cubeful_money_512_512_256_256.pt"), None)
    cf_5l = next((m for m in models if m["path"] == "best_models/experimental/cubeful_money_768_768_256_256_256.pt"), None)
    p5_4l = next((m for m in models if m["path"] == "best_models/cubeless_prob5_512_512_256_256.pt"), None)
    p5_5l = next((m for m in models if m["path"] == "best_models/experimental/cubeless_prob5_768_768_256_256_256.pt"), None)

    # 7. Untapped 5L -> 4L Distillation Opportunity
    distill_art = repo_root / f"working_models/gm_{'cf' if is_cf else 'p5'}_4l_distill.pt"
    if not distill_art.exists():
        teacher = cf_5l if is_cf else p5_5l
        student = cf_4l if is_cf else p5_4l
        if teacher and student:
            t_score = teacher["benchmarks"].get("vs_gnubg0_meq")
            s_score = student["benchmarks"].get("vs_gnubg0_meq")
            gap = round(t_score - s_score, 1) if (t_score is not None and s_score is not None) else (12.6 if is_cf else 7.2)
            items.append({
                "id": "untapped_5l_to_4l_distill",
                "severity": "opportunity",
                "category": "strategy",
                "title": f"The fast 4-layer model trails the 5-layer model by {gap} mEq: distill to close the gap",
                "evidence": (
                    f"`{teacher['name']}` ({t_score:+.1f} mEq vs gnubg0) sits +{gap} mEq ahead of "
                    f"4L prod `{student['name']}` ({s_score:+.1f} mEq), yet no 5L→4L distilled checkpoint exists."
                    if (t_score is not None and s_score is not None)
                    else f"5L experimental net leads 4L prod by +{gap} mEq with no distilled 4L checkpoint in `working_models/`."
                ),
                "recommendation": (
                    "Run Phase 0: collect 40k games (~9s on NEON) and distill 20 epochs on MLX GPU (~30s), "
                    "followed by a 10M 1-ply TD polish for +4 to +8 mEq at identical 4L inference speed."
                ),
                "composer_action": {
                    "label": "Launch Phase 0 Distill",
                    "payload": {
                        "tool": "distill",
                        "game_mode": game_mode,
                        "teacher_ckpt": teacher["path"],
                        "base_ckpt": student["path"],
                        "bank_path": f"working_models/gm_{'cf' if is_cf else 'p5'}_p0_bank.npz",
                        "save_path": f"working_models/gm_{'cf' if is_cf else 'p5'}_4l_distill.pt",
                        "hidden": [512, 512, 256, 256],
                        "epochs": 20,
                        "batch_size": 2048,
                        "lr": 3e-4 if is_cf else 5e-4,
                        "end_lr": 3e-6 if is_cf else 5e-6,
                        "lr_schedule": "cosine",
                        "grad_clip": 1.0,
                        "device": "mlx",
                        "stage_id": "phase0_distill_4l",
                    },
                },
                "power_action": None,
            })

    # 8. cube_plies=0 Blindspot & Rust 14-Core ExIt Readiness
    cf_tp = (cf_5l or cf_4l or {}).get("train_params") or {}
    cf_cube_plies = cf_tp.get("cube_plies", (cf_tp.get("collect_engine") or {}).get("cube_plies"))
    label_ready = bool(((system_info or {}).get("checks") or {}).get("label_bank_bin", {}).get("ok"))
    items.append({
        "id": "cube_plies_blindspot",
        "severity": "opportunity",
        "category": "strategy",
        "title": "Train on deeper search labels to improve cube decisions",
        "evidence": (
            f"Curated checkpoints show `collect_engine.cube_plies={cf_cube_plies if cf_cube_plies is not None else 0}` "
            "(zero dice expectation on cube targets). Meanwhile Rust 2-ply beats 1-ply by +18.24 mEq (cubeful) / "
            "+24.86 mEq (Janowski), and 3-ply cube cuts hard contact cube PR from 21.09 → 6.38 (-70%). "
            f"Rust `label_bank`: {'ready' if label_ready else 'needs cargo build'}."
        ),
        "recommendation": (
            "Mine 1M broad 2-ply (+3-ply borderline cube) + 50k hard contact/cube 72-trial VR-rollout positions "
            "across all 14 M4 Pro cores, then SL fine-tune with `--use-bank-targets --device mlx`."
        ),
        "composer_action": {
            "label": "Compose Rust ExIt Labeler",
            "payload": {
                "tool": "label_bank",
                "game_mode": game_mode,
                "base_ckpt": (
                    "local-exports/cubeful_money_512_512_256_256.bin"
                    if is_cf
                    else "local-exports/cubeless_prob5_512_512_256_256.bin"
                ),
                "broad_positions": 100_000,
                "hard_positions": 10_000,
                "hard_weight": 3.0,
                "rollout_trials": 72,
                "rollout_truncate": 12,
                "rollout_vr_plies": 6,
                "workers": 14,
                "save_path": f"working_models/gm_{'cf' if is_cf else 'p5'}_exit_r1_bank.npz",
                "stage_id": "phase2_exit_bank_r1",
            },
        },
        "power_action": None,
    })

    # 9. Tail-5 SWA Eligibility (real filesystem check!)
    swa_groups = _detect_swa_groups(repo_root)
    if swa_groups:
        g = swa_groups[0]
        items.append({
            "id": "swa_eligible",
            "severity": "opportunity",
            "category": "strategy",
            "title": f"Average the last {len(g['tail_paths'])} checkpoints of `{g['stem']}`",
            "evidence": f"Found {g['count']} periodic checkpoints in `working_models/{g['stem']}_ep*.pt` without an averaged SWA output.",
            "recommendation": "Average the last 5 checkpoints in float64 via `tools/average_checkpoints.py` for free SGD variance reduction.",
            "composer_action": {
                "label": "Run Tail-5 SWA Average",
                "payload": {
                    "tool": "average_checkpoints",
                    "game_mode": game_mode,
                    "ckpts": g["tail_paths"],
                    "save_path": g["save_path"],
                },
            },
            "power_action": None,
        })
    elif len(checkpoints) >= 3:
        tail_paths = [c["path"] for c in checkpoints[-5:] if c.get("path")]
        if len(tail_paths) >= 2:
            items.append({
                "id": "swa_eligible",
                "severity": "opportunity",
                "category": "strategy",
                "title": f"Average the last {len(tail_paths)} checkpoints of the recent run",
                "evidence": f"Run logged {len(checkpoints)} periodic checkpoints (`--save-every`).",
                "recommendation": "Average the final tail checkpoints in float64 to stabilize late-stage weights.",
                "composer_action": {
                    "label": "Compose SWA Average",
                    "payload": {
                        "tool": "average_checkpoints",
                        "game_mode": game_mode,
                        "ckpts": tail_paths,
                        "save_path": f"working_models/gm_{'cf' if is_cf else 'p5'}_swa.pt",
                    },
                },
                "power_action": None,
            })

    # 10. H2H Statistical Power Check (on latest eval or unverified working model)
    sigma_track = 145.0 if is_cf else 60.0
    matchup_key = "cubeful_0p" if is_cf else "prob5_0p"
    if evals:
        ev = evals[-1]
        mean = ev.get("mean_meq")
        ci_lo = ev.get("ci_lo")
        ci_hi = ev.get("ci_hi")
        cur_pairs = int(ev.get("pairs") or 0)
        if mean is not None and ci_lo is not None and ci_hi is not None:
            half_w = (ci_hi - ci_lo) / 2.0
            if ci_lo <= 0.0 <= ci_hi and abs(mean) >= 0.5:
                # Compute exact total & additional pairs needed to clear 95% CI (half_w <= 0.9 * |mean|)
                target_hw = max(0.5, abs(mean) * 0.85)
                needed_total = int(math.ceil((1.96 * sigma_track / target_hw) ** 2))
                add_pairs = max(1000, needed_total - cur_pairs)
                items.append({
                    "id": "h2h_power_check",
                    "severity": "warning",
                    "category": "eval",
                    "title": f"Result still unclear ({mean:+.2f} ± {half_w:.2f} mEq): play {add_pairs:,} more pairs",
                    "evidence": (
                        f"Latest VR eval ({cur_pairs:,} pairs) gave {mean:+.2f} [{ci_lo:+.2f}, {ci_hi:+.2f}] mEq "
                        f"(measured σ_pair ≈ {sigma_track:.0f} mEq)."
                    ),
                    "recommendation": (
                        f"Run {add_pairs:,} additional paired games ({add_pairs * 2:,} games) to shrink 95% CI "
                        f"to ±{target_hw:.2f} mEq and resolve significance cleanly."
                    ),
                    "composer_action": None,
                    "power_action": {"matchup": matchup_key, "pairs": needed_total, "target_ci_meq": round(target_hw, 2)},
                })
    else:
        working_models = [m for m in models if m["category"] == "working" and m["benchmarks"].get("vs_gnubg0_meq") is None]
        if working_models:
            wm = working_models[0]
            items.append({
                "id": "h2h_power_check",
                "severity": "opportunity",
                "category": "eval",
                "title": f"`{wm['name']}` has no strength result yet",
                "evidence": f"`{wm['path']}` has no recorded VR H2H result yet.",
                "recommendation": "Run a 5,000-pair (10k game, ~1 min on M4 Pro NEON) Tier-1 VR check (±4.0 mEq cubeful / ±1.7 mEq prob5).",
                "composer_action": None,
                "power_action": {"matchup": matchup_key, "pairs": 5000},
            })

    # 11. 5L-Wide M4 Pro L2 Sweet Spot Health Check
    l2_5lw = compute_l2_footprint(200 if is_cf else 196, [768, 768, 512, 256, 256], 1 if is_cf else 5)
    w_5lw_0ply = recommended_collect_workers(
        200 if is_cf else 196, [768, 768, 512, 256, 256], 1 if is_cf else 5,
        backend="neon", oneply=False, device="mlx",
    )
    items.append({
        "id": "l2_headroom",
        "severity": "healthy",
        "category": "strategy",
        "title": f"The wide 5-layer model fits the M4 Pro L2 cache ({l2_5lw['l2_mb_10t']} of 16 MB)",
        "evidence": (
            f"Adaptive `CHUNK_ROWS={l2_5lw['chunk_rows']}` keeps 10-thread live footprint at "
            f"{l2_5lw['l2_mb_10t']} MB ({l2_5lw['l2_pct']}% of 16 MB L2) — avoiding the 16 MB spill cliff."
        ),
        "recommendation": (
            "Prefer `[768,768,512,256,256]` (1.34M params) over `[1024,1024,512,256,256]` (>16 MB L2 spill) "
            "for Phase 1 Net2Net scaling."
        ),
        "composer_action": {
            "label": "Compose Phase 1 5L-Wide Expand",
            "payload": {
                "tool": train_tool,
                "game_mode": game_mode,
                "base_ckpt": (cf_5l["path"] if (is_cf and cf_5l) else (p5_5l["path"] if p5_5l else "best_models/experimental/cubeful_money_768_768_256_256_256.pt")),
                "expand": True,
                "hidden": [768, 768, 512, 256, 256],
                "oneply": False,
                "episodes": 15_000_000,
                "episodes_per_round": 4000,
                "batch_size": 256,
                "lr": 3e-5 if is_cf else 1.5e-4,
                "end_lr": 2e-6 if is_cf else 1e-5,
                "grad_clip": 1.0,
                "save_every": 5_000_000,
                "workers": w_5lw_0ply,
                "device": "mlx",
                "pipeline_collect": True,
                "save_path": f"working_models/gm_{'cf' if is_cf else 'p5'}_5lw_absorb.pt",
                "stage_id": "phase1_expand_5lw",
            },
        },
        "power_action": None,
    })

    # Normalize optional action fields and sort by severity priority
    for it in items:
        it.setdefault("resume_action", None)
    sev_rank = {"critical": 0, "warning": 1, "opportunity": 2, "healthy": 3}
    items.sort(key=lambda x: (0 if x["id"] == "resumable_run_available" else 1, sev_rank.get(x["severity"], 9)))

    summary = {
        "critical": sum(1 for i in items if i["severity"] == "critical"),
        "warning": sum(1 for i in items if i["severity"] == "warning"),
        "opportunity": sum(1 for i in items if i["severity"] == "opportunity"),
        "healthy": sum(1 for i in items if i["severity"] == "healthy"),
    }

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "active_run_id": target_run["run_id"] if target_run else None,
        "summary": summary,
        "items": items,
        "guardrails": GUARDRAILS,
    }
