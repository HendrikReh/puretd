# PureTD Super-Grandmaster Roadmap

This guide lays out the engineering and reinforcement-learning roadmap for pushing PureTD beyond its current **0.72 XG++ PR** production baseline into **Super-Grandmaster** territory on Apple Silicon (`M4 Pro`, 10P + 4E cores, 64 GB RAM).

## Table of Contents

1. [Baseline & Target Playing Strength](#1-baseline--target-playing-strength)
2. [Three Structural Ceilings Blocking the Next Jump](#2-three-structural-ceilings-blocking-the-next-jump)
3. [Architecture & M4 Pro 16 MB L2 Cache Budget](#3-architecture--m4-pro-16-mb-l2-cache-budget)
4. [The Four-Phase Training Pipeline](#4-the-four-phase-training-pipeline)
5. [Copy-Paste Recipes by Phase](#5-copy-paste-recipes-by-phase)
6. [Proven Dead Ends (Do Not Spend Compute Here)](#6-proven-dead-ends-do-not-spend-compute-here)

---

## 1. Baseline & Target Playing Strength

PureTD ships two deployment tiers across both **money play (`cubeful-money`)** and **match play (`cubeless_prob5` + Kazaross-XG2 MET + Janowski)**:

- **Fast Tier (`4L [512,512,256,256]`, 563k params):** Zero-latency drop-in for desktop study apps like NeonDojo (`94 ms` cubeful / `41 ms` prob5 2-ply).
- **Flagship Tier (`5L [768,768,256,256,256]` → `5L-wide [768,768,512,256,256]`, 1.07M–1.34M params):** Peak strength while remaining L2-resident on M4 Pro.

| Model / Tier | Current Baseline | Grandmaster Target | Super-Grandmaster Target |
|---|---:|---:|---:|
| **0-ply Cubeful 4L** (`4e25e4f7`) | **PR 0.72** · `+94.1` vs gnubg0 · `+36.7` vs gnubg1 | **PR ≤ 0.60** (`+105–108` vs gnubg0) | **PR ≤ 0.50** (`+115+` vs gnubg0) |
| **0-ply Cubeful 5L+** (`16039ea7`) | Est. PR ~0.60 · **`+106.8`** vs gnubg0 (`+12.6` vs 4L) | **PR ≤ 0.50** (`+115–120` vs gnubg0) | **PR ≤ 0.40–0.45** (`+125+` vs gnubg0) |
| **0-ply Prob5** (`88b03c1c` / `b8d4306c`) | 4L `+48.5` / 5L **`+55.6`** vs gnubg0 · `Prob5Jan` PR `1.13` | 4L **≥ +55** / 5L **≥ +60** vs gnubg0 | 5L+ **≥ +65** vs gnubg0 · `Prob5Jan` PR **≤ 0.75** |
| **2-ply Analysis (+ 3-ply Cube)** | Contact 2p checker `4.79` · 3p cube `6.38` (`n=334`) | Overall **PR ≤ 0.15** · contact 2p `≤ 4.0`, 3p cube `≤ 5.0` | Overall **PR ≤ 0.12** · contact 2p `≤ 3.5`, 3p cube `≤ 4.0` |

---

## 2. Three Structural Ceilings Blocking the Next Jump

1. **The `cube_plies=0` Blindspot in Default `--oneply` TD:** By default, `train_batch.py --oneply` computes cube-action targets (`is_cube_action=1`) at **0-ply** (`v_nd = V_0ply(s)`, `v_dt = 2·V_0ply(s, THEIRS)` — zero dice expectation). On the 334-position hard contact rollout suite, 4L cubeful cube PR is **21.09 (0-ply) / 20.16 (1-ply)**, dropping to **10.61 (2-ply)** and **6.38 (3-ply cube)** (`prob5jan`: **29.01 → 9.17 → 3.51**). Since v0.1.2 (ABI v7), `train_batch.py --oneply --cube-plies 1` (cubeful money) trains on fused 1-ply cube targets to close the 0-ply gap, while Rust ExIt (`label_bank`) goes further with 2-ply / 3-ply cube (`Analysis3PlyCube`) and VR rollout targets.
2. **The 1-Ply Bellman Horizon Ceiling:** Rust 2-ply beats 1-ply by **`+18.24 mEq`** (cubeful) and **`+24.86 mEq`** (`janowski:prob5`) on current 4L weights, while an extra `+125M` 1-ply TD episodes yielded only `+7.2 mEq`. Pure 1-ply self-play cannot teach multi-roll priming, containment, or backgame timing, and spends ~40% of updates on simple races/bearoffs.
3. **Untapped Capacity & 5L→4L Distillation:** Width scaling is not saturated at 1.07M params (`[768,768,256,256,256]` gained `+11.4 mEq` over `[768,512,256,256,256]`), and distilling a wider teacher into a smaller student previously gained **`+26.6 mEq`** at identical parameter count (`small_models/` 3L `27a728cf` vs top-level 3L `799f8c75`).

---

## 3. Architecture & M4 Pro 16 MB L2 Cache Budget

`rust/puretd-nn` uses adaptive chunk sizing (`CHUNK_ROWS=144` for `max_dim < 768`, **`WIDE_CHUNK_ROWS=72`** for `max_dim >= 768`) with 0-ULP determinism, keeping wide 5-layer ReLU MLPs comfortably inside Apple M4 Pro's 16 MB shared L2 cache:

| Architecture | Params | Hot Weights | 10-Thread Live L2 (`adaptive`) | Est. 2-Ply Moves (cf / p5) | Role |
|---|---:|---:|---:|---:|---|
| `4L [512,512,256,256]` | 563k | 2.25 MB | **9.8 MB** (`CHUNK=144`) | **94 ms / 41 ms** *(meas.)* | Fast Tier (NeonDojo drop-in) |
| `5L [768,768,256,256,256]` | 1,074k | 4.29 MB | **9.6 MB** (`CHUNK=72`) | ~200 ms / ~75 ms | Current best experimental |
| **`5L-wide [768,768,512,256,256]`** | **1,336k** | **5.34 MB** | **10.6 MB** (`CHUNK=72`) | **~240 ms / ~90 ms** | **Recommended Flagship** (removes 768→256 bottleneck; keeps `max_dim=768`) |
| `5L [1024,768,512,256,256]` | 1,584k | 6.33 MB | 13.6 MB (`CHUNK=72`) | ~320 ms / ~130 ms | Optional stretch |

### M4 Pro Throughput Anchors (`--device mlx --pipeline-collect`)

*(Use `--workers 14` for `4L` and `--workers 9`–`10` P-cores for `> 3 MB` `5L`/`5L-wide` nets or `--c-collect-backend cblas`.)*

| Workload | 4L `[512,512,256,256]` | 5L `[768,768,256,256,256]` | 5L-wide `[768,768,512,256,256]` |
|---|---:|---:|---:|
| **0-ply Cubeful / Prob5** (per 10M eps) | `0.61 h` / `1.05 h` | `1.8 h` / `2.0 h` | `~2.2 h` / `~2.4 h` |
| **1-ply Cubeful / Prob5** (per 10M eps) | `12–15 h` / `13–15 h` | `24–33 h` / `23–28 h` | `~28–38 h` / `~27–33 h` |
| **MLX Distillation (`distill.py --device mlx`, 2.5M rows × 20 ep)** | **~25 s** | **~40 s** | **~50 s** |
| **Rust 2-ply labels (`label_bank`, 14 cores)** | 1M in `2.3–3.5 h` | 1M in `4.6–7.0 h` | 1M in `~5.5–8.5 h` |
| **Rust VR rollout labels (72t 12-ply VR, 14 cores)** | 100k in `4.1 h` | 100k in `8.3 h` | 100k in `~10 h` |

---

## 4. The Four-Phase Training Pipeline

```mermaid
flowchart LR
    P0["Phase 0: Immediate Wins\n5L->4L DAgger + 10M 1-Ply\n+ Tail-5 SWA (~15 h)"]
    P1["Phase 1: Width Scaling\nNet2Net -> 5L-Wide (1.34M)\n0-Ply Absorb + 1-Ply RL (~5 d)"]
    P2["Phase 2: Rust ExIt Round 1\n1M 2-Ply/3-Ply-Cube + 50k VR\nMLX Weighted SL + 8M Polish (~35 h)"]
    P3["Phase 3: ExIt Round 2 & Match\nRe-Mine with Phase-2 Teacher\nMatch Janowski Calib + Tier-3 Cert"]

    P0 -->|"Tier-2 Gate"| P1
    P1 -->|"Tier-2 Gate"| P2
    P2 -->|"0-Ply & 2-Ply Gate"| P3
```

![Grandmaster Pipeline DAG in the Control Room](assets/dashboard-pipeline.png)

> **Fastest Shortcut to Super-Grandmaster:** You can skip Phase 1 initially and run **Phase 2 (Rust ExIt Round 1)** directly from the existing `5L [768,768,256,256,256]` teacher (`16039ea7` / `b8d4306c`), distilling its 2-ply / 3-ply-cube / VR-rollout bank into **both** `5L` and `4L` in under 2 minutes on MLX GPU.

---

## 5. Copy-Paste Recipes by Phase

Every command below is **interrupt-safe** (`--auto-resume` + `--save-every-minutes 15`, or `--resume` for `label_bank`), uses `caffeinate -i` to prevent macOS sleep, and logs JSONL telemetry for the [Control Room Web App](dashboard.md).

### Phase 0 — 5L → 4L DAgger Distillation + 1-Ply Polish + SWA

```bash
# 0a. Collect 60k 5L teacher games in ~15 seconds via 14-thread NEON
.venv/bin/python tools/collect_positions.py \
  --model best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --game-mode cubeful-money --jacoby --games 60000 --workers 14 --seed 20261206 \
  --metrics-log runs/p0_collect/metrics.jsonl --out working_models/gm_cf_p0_bank.npz

# 0b. Distill into fast 4L on MLX GPU (~45 s)
caffeinate -i .venv/bin/python tools/distill.py \
  --teacher best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --resume best_models/cubeful_money_512_512_256_256.pt \
  --rows working_models/gm_cf_p0_bank.npz \
  --epochs 15 --batch 2048 --lr 3e-4 --end-lr 3e-6 --lr-schedule cosine \
  --grad-clip 1.0 --device mlx --auto-resume --save-every-minutes 15 \
  --metrics-log runs/p0_distill/metrics.jsonl --out working_models/gm_cf_4l_p0_distilled.pt

# 0c. 10M 1-ply on-policy polish (~13 h overnight)
caffeinate -i env BG_ROUND_TIMING=1 .venv/bin/python train_batch.py \
  --game-mode cubeful-money --jacoby \
  --resume working_models/gm_cf_4l_p0_distilled.pt --oneply \
  --num-episodes 10000000 --episodes-per-round 4000 --batch-size 256 \
  --lr 1e-5 --end-lr 2e-7 --grad-clip 1.0 \
  --save-every 2000000 --save-every-minutes 15 --auto-resume \
  --workers 14 --device mlx --pipeline-collect \
  --metrics-log runs/p0_polish/metrics.jsonl --save working_models/gm_cf_4l_p0_polish.pt

# 0d. Float64 SWA average of the tail 5 checkpoints (~10 s)
.venv/bin/python tools/average_checkpoints.py \
  working_models/gm_cf_4l_p0_polish_ep2000000.pt \
  working_models/gm_cf_4l_p0_polish_ep4000000.pt \
  working_models/gm_cf_4l_p0_polish_ep6000000.pt \
  working_models/gm_cf_4l_p0_polish_ep8000000.pt \
  working_models/gm_cf_4l_p0_polish_ep10000000.pt \
  --save working_models/gm_cf_4l_p0_swa.pt
```

### Phase 1 — Net2Net Width Scaling to 5L-Wide `[768,768,512,256,256]`

```bash
# 1a. Exact function-preserving width expand + 15M 0-ply absorb (~3.5 h)
caffeinate -i env BG_ROUND_TIMING=1 .venv/bin/python train_batch.py \
  --game-mode cubeful-money --jacoby \
  --expand best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --hidden 768,768,512,256,256 \
  --num-episodes 15000000 --episodes-per-round 4000 --batch-size 256 \
  --lr 3e-5 --end-lr 2e-6 --grad-clip 1.0 \
  --save-every 5000000 --save-every-minutes 15 --auto-resume \
  --workers 14 --device mlx --pipeline-collect \
  --metrics-log runs/p1_expand/metrics.jsonl --save working_models/gm_cf_5lw_p1_expand.pt

# 1b. 1-ply RL descent (10 P-cores keep 5L-wide in 16 MiB P-L2; add --cube-plies 1 for fused 1-ply cube targets)
caffeinate -i env BG_ROUND_TIMING=1 BG_COLLECT_CHUNK_EPS=4 .venv/bin/python train_batch.py \
  --game-mode cubeful-money --jacoby \
  --resume working_models/gm_cf_5lw_p1_expand.pt --oneply \
  --num-episodes 35000000 --episodes-per-round 4000 --batch-size 256 \
  --lr 1.5e-5 --end-lr 2e-7 --grad-clip 1.0 \
  --save-every 5000000 --save-every-minutes 15 --auto-resume \
  --workers 10 --device mlx --pipeline-collect \
  --metrics-log runs/p1_1ply/metrics.jsonl --save working_models/gm_cf_5lw_p1_1ply.pt

# 1c. Export BGNV v2 teacher binary for Phase 2 ExIt
python3 tools/export_bgnv_stdlib.py \
  working_models/gm_cf_5lw_p1_1ply.pt local-exports/gm_cf_5lw_p1_1ply.bin
```

### Phase 2 — Native Rust Expert Iteration (ExIt Round 1)

To continue a label bank, rerun the original command with `--resume` and the same `--out`. Keep the original teacher, bearoff tables, seed, position counts, exploration, sibling and rollout settings. Changing the worker count or checkpoint interval is safe. Use a new output path for a different recipe.

The labeler re-mines the positions and checks each restored board, tag and weight. New checkpoints also record the labeling settings and file checksums. Older shard journals contain only the mode, seed and feature count in their header, so they cannot confirm the original teacher or rollout settings.

```bash
# 2a. Mine & label 1M broad 2-ply (+3-ply borderline cube) + 50k hard VR-rollout positions (~10 h overnight)
#     --resume reads .partial.npz from a clean pause and .partial.shards from periodic saves.
caffeinate -i ./rust/target/release/examples/label_bank \
  --model local-exports/cubeful_money_768_768_256_256_256.bin \
  --bearoff local-exports/bg_bearoff_c.bin \
  --mode cubeful \
  --broad-positions 1000000 --hard-positions 50000 --hard-weight 3.0 \
  --rollout-trials 72 --rollout-truncate 12 --rollout-vr-plies 6 \
  --explore-prob 0.12 --threads 14 --resume \
  --metrics-log runs/p2_bank/metrics.jsonl \
  --out working_models/gm_cf_exit_r1_bank.npz

# 2b. Weighted MLX SL fine-tune into 5L flagship (~1 min) — and repeat with 4L for NeonDojo!
caffeinate -i .venv/bin/python tools/distill.py \
  --resume best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --rows working_models/gm_cf_exit_r1_bank.npz --use-bank-targets \
  --epochs 15 --batch 2048 --lr 2e-4 --end-lr 2e-6 --lr-schedule cosine \
  --grad-clip 1.0 --device mlx --auto-resume --save-every-minutes 15 \
  --metrics-log runs/p2_sl/metrics.jsonl --out working_models/gm_cf_5l_exit_r1_sl.pt

# 2c. Short 8M 1-ply on-policy TD polish (~20 h) -> gate at BOTH 0-ply and 2-ply!
caffeinate -i env BG_ROUND_TIMING=1 BG_COLLECT_CHUNK_EPS=4 .venv/bin/python train_batch.py \
  --game-mode cubeful-money --jacoby \
  --resume working_models/gm_cf_5l_exit_r1_sl.pt --oneply \
  --num-episodes 8000000 --episodes-per-round 4000 --batch-size 256 \
  --lr 5e-6 --end-lr 1.5e-7 --grad-clip 1.0 \
  --save-every 2000000 --save-every-minutes 15 --auto-resume \
  --workers 14 --device mlx --pipeline-collect \
  --metrics-log runs/p2_polish/metrics.jsonl --save working_models/gm_cf_5l_exit_r1_polish.pt
```

### Phase 3 — ExIt Round 2 & `prob5` Match Calibration

1. Export the Phase-2 winner to `BGNV v2`, re-run `label_bank` with a fresh `--seed` as the stronger Round-2 teacher, and run a second MLX SL + `5M` polish + SWA pass.
2. Run the exact same Phase 2/3 workflow with `--mode prob5` and `train_prob5.py` so `label_bank` emits 2-ply `value_2ply_prob5` and `stats.probs5_mean` rollout targets for NeonDojo match play.
3. Certify every candidate through the [Evaluation & Promotion Gates](evaluation-and-gates.md).

---

## 6. Proven Dead Ends (Do Not Spend Compute Here)

- **Extra handcrafted features:** Pip counts, game-phase gating, and GNUbg's 25 expert features gave **zero gain** over `perspective196`.
- **Non-ReLU activations, skip links, or 24-NN phase ensembles:** `BGNV v2` sparse NEON requires ReLU MLPs (`<= 8` layers, widths multiples of 32/64); non-ReLU activations lose `3×–5×` speed, and multi-net routing causes 2-ply calibration cliffs at phase boundaries.
- **Low-anchor ranking loss:** Improves 0-ply picks while distorting absolute equities and **regressing 2-ply search**. Always keep calibrated absolute MSE (cubeful) and BCE (`prob5`).
- **Narrow hard-subset-only training:** Causes severe OOD regression on normal games. Always mix broad 2-ply rows (`weight=1.0`) with hard contact/cube/rival rows (`weight=2.0–4.0`).
- **3-ply checker expectimax:** Failed Phase 6 hard kill gate; keep 3-ply strictly for cube decisions (`Analysis3PlyCube`).
- **`--boltzmann-temp` or `--oneply-acting` in `train_batch.py`:** Silently disables the 41–74× faster NEON C collector. Use `--explore-prob` inside `label_bank` instead.
- **Offline `label_bank` ExIt fine-tuning on converged `5L` / `5L-Wide` MLPs:** Naive `label_bank` ExIt (`369k` rows with 72-trial `vr_plies=6` rollouts at `--hard-weight 3.0` and no sibling supervision) collapsed by **`-20.42 ± 0.85 mEq`** on `5L` cubeful (`16039ea7`) due to `65–78 mEq` rollout sampling noise and unsupervised blunder-sibling drift (and remained flat at `-0.25 ± 0.94 mEq` even with 3.8M anchor rows). Adding `--include-siblings` (`3.54M` clean `prob5` rows = `500k` pure 2-ply top-3 contenders + `3.04M` 0-ply sibling anchors, zero rollouts) eliminated the collapse completely, but still landed flat on `5L-Wide` `3084f468` (**`+0.04 ± 0.28 mEq`** at `lr=1e-5`, `-0.07 ± 0.35 mEq` at `lr=3e-5`, `-0.85 ± 0.45 mEq` at `lr=1e-4`; held-out 2-ply RMSE `13.82 → 13.73 mEq`) and regressed `4L` `88b03c1c` (**`-1.77 ± 0.82 mEq`**) without on-policy TD. Converged `5L-Wide` models (`20510cbd`, `3084f468`) already sit near the representational ceiling of a 5-layer `perspective196` MLP.
