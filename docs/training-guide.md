# PureTD Training Guide

This guide explains how PureTD trains backgammon neural networks through self-play reinforcement learning, how to configure local M4 Pro runs, and how to safely pause, resume, and SWA-average long training campaigns.

> **Just setting up?** Start with [Getting Started](getting-started.md). Looking for the full 4-phase path past 0.72 PR? See the [Grandmaster Roadmap](grandmaster-roadmap.md).

## Table of Contents

1. [How Self-Play RL Works in PureTD](#1-how-self-play-rl-works-in-puretd)
2. [Model Families & Ply Numbering](#2-model-families--ply-numbering)
3. [0-Ply vs. 1-Ply Bellman Backups](#3-0-ply-vs-1-ply-bellman-backups)
4. [Recommended Local Run Templates (M4 Pro)](#4-recommended-local-run-templates-m4-pro)
5. [CLI Flags & Safe Learning-Rate Reference](#5-cli-flags--safe-learning-rate-reference)
6. [Pausing and resuming training](#6-pausing-and-resuming-training)
7. [SWA Checkpoint Averaging (`average_checkpoints.py`)](#7-swa-checkpoint-averaging-average_checkpointspy)
8. [Fast Position Collection & MLX Distillation](#8-fast-position-collection--mlx-distillation)
9. [Advanced Environment Overrides & Glossary](#9-advanced-environment-overrides--glossary)

---

## 1. How Self-Play RL Works in PureTD

PureTD trains without human master games or handcrafted strategy rules. A ReLU MLP rates board positions (`196` or `200` perspective features) and improves through **Temporal-Difference Learning — TD(0)**:

```mermaid
flowchart LR
    A["Current Model\n(.pt weights)"] --> B["Self-Play Collector\n(14 CPU threads in C/NEON\nplay 4,000 games)"]
    B --> C["Shuffled Pool\n~256,000 (board, target) pairs"]
    C --> D["MLX Metal GPU Step\n(mx.compile Adam updates\n+ grad-clip)"]
    D -->|"Updated Weights"| A
    D -. "Every --save-every &\n--save-every-minutes" .-> E["Pure .pt Checkpoint +\nAtomic .resume.pt Sidecar"]
```

1. **Collect:** 14 CPU threads share one immutable `Arc<Model>` in L2 cache (`puretd/training/threaded_collect.py` + `libpuretd_neon.so`) and play `4,000` self-play games per round.
2. **Backup:** Each turn's prediction is nudged toward the next turn's evaluation (anchored to exact terminal payoffs `±1 / ±2 / ±3` when games end).
3. **Train:** The MLX Metal GPU (`--device mlx`) trains one shuffled epoch (`batch_size=256`) while `--pipeline-collect` overlaps round `N+1` CPU collection with round `N` GPU training.

---

## 2. Model Families & Ply Numbering

| Script | Mode | Inputs | Output | Purpose |
|---|---|---|---|---|
| `train_batch.py` | **DMP** (`--game-mode dmp`) | `196` | `P(win)` (`0..1`) | 1-point matches; foundation trunk for all other models |
| `train_batch.py` | **Cubeless Money** (`--game-mode cubeless-money`) | `196` | Money equity (`-3..+3`) | Stepping stone from DMP to Cubeful Money & `prob5` |
| `train_batch.py` | **Cubeful Money** (`--game-mode cubeful-money`) | `200` (`196` + 4 cube) | Cubeful equity (cube=1) | Flagship money play — learns double/take/drop directly via RL |
| `train_prob5.py` | **Prob5** (cubeless money) | `196` | `[P(w), P(wg), P(wbg), P(lg), P(lbg)]` | Match play (paired with Kazaross-XG2 MET + Janowski) and detailed equity breakdowns |

> **Ply Numbering Convention:** PureTD uses **GNUbg / Tesauro numbering** everywhere (`0-ply` = raw neural-network evaluation, `1-ply` = one opponent dice expansion over all 21 rolls, `2-ply` = two rolls ahead). In eXtreme Gammon (XG) and NeonGammon, those same depths are numbered `+1` higher (`1-ply`, `2-ply`, `3-ply`).

---

## 3. 0-Ply vs. 1-Ply Bellman Backups

| Mode | Target Calculation | M4 Pro Speed (4L Cubeful) | Bottleneck | When to Use |
|---|---|---:|---|---|
| **0-ply** (default) | Sampled single dice roll (`loss floor ~0.004`) | **~4,545 ep/s** (`0.61 h / 10M`) | MLX GPU | Seeding, task transfers (`--warm-start-*`), and Net2Net `--expand` absorption |
| **1-ply** (`--oneply`) | Exact probability-weighted expectation over all 21 rolls (`loss floor ~0.0001`) | **~185–240 ep/s** (`12–15 h / 10M`) | CPU NEON (~96%) | High-precision refinement and post-ExIt on-policy polish |
| **1-ply + fused cube** (`--oneply --cube-plies 1`, ABI v7) | Exact 21-roll expectation for **both** checker and cube-phase (`is_cube_action=1`) targets & decisions | Shared 21-dice expansion (cubeful-money only) | CPU NEON | Addressing the `cube_plies=0` blindspot on-policy during cubeful 1-ply training |

> **Cube lookahead & Expert Iteration:** By default, cube-action targets (`is_cube_action=1`) in `train_batch.py` are computed at 0-ply (`--cube-plies 0`) even under `--oneply`. For `--game-mode cubeful-money --oneply`, pass **`--cube-plies 1`** (C-API ABI v7; supported by the C and CPU collectors, refused by `--vectorized-collect`) to compute fused 1-ply cube targets and decisions from the same 21-roll expansion as the checker target while checker play stays 0-ply. To push past the 1-ply horizon altogether (2-ply / 3-ply cube / VR rollouts), use **Rust Expert Iteration (`label_bank`)** covered in the [Grandmaster Roadmap](grandmaster-roadmap.md).

---

## 4. Recommended Local Run Templates (M4 Pro)

### Cubeful Money — 0-Ply (Fast Seeding / Expansion Absorb)

```bash
caffeinate -i env BG_ROUND_TIMING=1 .venv/bin/python train_batch.py \
  --game-mode cubeful-money --jacoby \
  --resume best_models/cubeful_money_512_512_256_256.pt \
  --num-episodes 4000000 --episodes-per-round 4000 --batch-size 256 \
  --lr 3e-5 --end-lr 2e-6 --grad-clip 1.0 \
  --workers 14 --device mlx --pipeline-collect \
  --save-every 1000000 --save-every-minutes 15 --auto-resume \
  --metrics-log runs/cf_0ply/metrics.jsonl \
  --save working_models/cf_0ply.pt
```

### Cubeful Money — 1-Ply Refinement (Overnight / Multi-Day)

```bash
caffeinate -i env BG_ROUND_TIMING=1 BG_COLLECT_CHUNK_EPS=4 .venv/bin/python train_batch.py \
  --game-mode cubeful-money --jacoby \
  --resume best_models/experimental/cubeful_money_768_768_256_256_256.pt --oneply \
  --num-episodes 15000000 --episodes-per-round 4000 --batch-size 256 \
  --lr 8e-6 --end-lr 1.5e-7 --grad-clip 1.0 \
  --workers 10 --device mlx --pipeline-collect \
  --save-every 2000000 --save-every-minutes 15 --auto-resume \
  --metrics-log runs/cf_5l_1ply/metrics.jsonl \
  --save working_models/cf_5l_1ply.pt
```

*(Add `--cube-plies 1` to enable fused on-policy 1-ply cube Bellman targets and decisions during cubeful 1-ply refinement.)*

### Prob5 (`train_prob5.py`) — 1-Ply Refinement

```bash
caffeinate -i env BG_ROUND_TIMING=1 BG_COLLECT_CHUNK_EPS=4 .venv/bin/python train_prob5.py \
  --resume best_models/experimental/cubeless_prob5_768_768_256_256_256.pt --oneply \
  --num-episodes 15000000 --episodes-per-round 4000 --batch-size 256 \
  --lr 6e-5 --end-lr 1e-6 --grad-clip 1.0 \
  --workers 10 --device mlx --pipeline-collect \
  --save-every 2000000 --save-every-minutes 15 --auto-resume \
  --metrics-log runs/p5_5l_1ply/metrics.jsonl \
  --save working_models/p5_5l_1ply.pt
```

> **M4 Pro L2 Worker Sizing:** Use `--workers 14` (`10P + 4E`) for `<= 2.5 MB` `neon` models (`4L`), and prefer **`--workers 9` or `10`** (P-cores only) for `> 3 MB` wide models (`5L`/`5L-wide`/`1024`) or `--c-collect-backend cblas` so hot weights stay inside the 16 MiB P-cluster L2 cache instead of thrashing the 4 MiB E-cluster L2.

---

## 5. CLI Flags & Safe Learning-Rate Reference

### Essential Training Flags

| Flag | Default / Recommended | Purpose |
|---|---|---|
| `--num-episodes` | `10000000`–`35000000` | Total self-play games for this leg |
| `--episodes-per-round` | `4000` | Games collected per round (`~256k` boards, optimal for M4 Pro MLX) |
| `--batch-size` | `256` | Mini-batch size for Adam updates (matches published PureTD recipe) |
| `--lr` / `--end-lr` | See table below | Linear LR anneal from start to end of the leg |
| `--grad-clip` | `1.0` | Global gradient norm clip (supported in both `train_batch.py` and `train_prob5.py`, PyTorch + MLX) |
| `--warmup-cycles` | `20` on transfers, `0` otherwise | Ramps LR `0.1× → 1.0×` over the first 20 rounds after adding a fresh head or cube columns |
| `--expand` / `--expand-depth` | Function-preserving Net2Net | Grow width (`--expand PATH --hidden ...`) or append a square layer (`--expand-depth PATH --expand-depth-eps 1e-4`) |
| `--workers 14 --device mlx --pipeline-collect` | `14` (`4L`), `9–10` (`5L+`/`cblas`) | In-process threaded C collection overlapped with compiled MLX Metal GPU training |
| `--cube-plies {0,1}` | `0` (default) | Cubeful `--oneply` only (ABI v7): `1` enables fused 1-ply cube Bellman targets & decisions from the shared 21-dice expansion |
| `--c-collect-backend {neon,cblas,simd,torch,ref}` | `neon` on arm64 | Choose C-API collector backend (`cblas` uses Apple Accelerate AMX/SME with auto `--collect-batch-games 32` in 0-ply for wide `768`/`1024` nets) |
| `--epochs-per-round` / `--amp-bf16` | `1` / off *(opt-in)* | Extra epochs per round or BF16 MLX matmuls (FP32 master weights, loss & Adam) for higher GPU utilization |
| `--replay-rounds` / `--online-swa-tail` | `1` / `0` *(opt-in, `train_prob5.py`)* | FIFO multi-round replay window and online tail-weight averaging |
| `--save-every` / `--save-every-minutes` | `2000000` / `15` | Episode checkpoints + time-based atomic `.resume.pt` autosave |
| `--auto-resume` / `--resume-state PATH` | Always ON for long runs | Seamlessly restores weights + Adam moments + exact LR curve after any interruption |
| `--metrics-log PATH` | `runs/<id>/metrics.jsonl` | Structured JSONL telemetry streamed live by the [Control Room Web App](dashboard.md) |

### Safe Learning-Rate Guidelines

| Scenario | `--lr` | `--end-lr` | `--warmup-cycles` | `--grad-clip` |
|---|---:|---:|---:|---:|
| Fresh tiny DMP `[80]` from scratch | `1e-3` | *(none)* | `0` | `0` |
| Net2Net width expansion (`--expand`, 0-ply absorb) | `3e-5` (cf) / `8e-5` (`prob5`) | `2e-6` / `5e-6` | `0` | `1.0` |
| Transfer DMP → Cubeless (`--warm-start-equity`) | `5e-5` | `5e-6` | `20` | `1.0` |
| Transfer Cubeless → Cubeful (`--warm-start-cubeful`) | `1e-4` (2M adapt), then `6e-5` | `5e-7` | `20` *(adapt)* | `1.0` |
| Cubeful 1-ply descent / warm restart | `1.5e-5` (or `8e-6` restart) | `2e-7` | `0` | `1.0` |
| Prob5 0-ply transfer (`--warm-start-equity-trunk`, 196-in only) | `1e-4` | `1e-5` | `20` | `1.0` |
| Prob5 1-ply descent / warm restart | `1.2e-4` (or `6e-5` restart) | `1.5e-6` | `0` | `1.0` |
| Post-ExIt on-policy 1-ply polish | `5e-6` (cf) / `4e-5` (`prob5`) | `1.5e-7` / `1e-6` | `0` | `1.0` |
| ExIt / DAgger SL (`tools/distill.py`, cosine) | `2e-4` (SL) / `3e-4` (DAgger) | `2e-6` / `3e-6` | `0` | `1.0` |

---

## 6. Pausing and resuming training

For self-play training, use `--save working_models/run.pt`. Press **Ctrl+C** or choose **Save and pause** in the [Control Room](dashboard.md) to finish the current round and save progress. Wait for the interruption message before closing the terminal.

The trainer writes a regular weights checkpoint and a separate `.resume.pt` file with the model, optimizer and schedule. It replaces the recovery file atomically. With `--save`, the trainer checks the 15-minute autosave interval at round boundaries. A long round can extend that interval. Set `--save-every-minutes 0` to disable timed saves.

### Continue a run

Use the original trainer and the saved sidecar. For example, to continue a batch run on the CPU, run

```sh
.venv/bin/python train_batch.py --resume-state working_models/run.pt.resume.pt --device cpu --workers 1
```

For Prob5 use `train_prob5.py`. Alternatively, repeat the original command with `--auto-resume` and the same save destination. A directory destination needs enough architecture and mode information to locate its sidecar. If no sidecar exists, `--auto-resume` starts a new run.

The saved episode total, round size, objective, optimizer and learning-rate schedule govern continuation. Conflicting explicit options fail before collection. For a different recipe use `--resume` with a regular weights checkpoint and a new output path. If an old sidecar lacks a round size, the trainers can infer it from completed full rounds before the final round. Ambiguous progress is rejected. Repeat any nondefault options absent from a legacy record.

A successful restart processes only the remaining episodes, including a partial last round. The final speed covers episodes processed in this session. The trainer removes the sidecar after saving the completed model and chooses a new filename if the destination already exists.

**Reproducibility limit.** Version 1 sidecars omit self-play random streams, replay history and online weight averaging state. Final weights can differ from an uninterrupted run.

---

## 7. SWA Checkpoint Averaging (`average_checkpoints.py`)

Averaging the last 5–8 low-LR `--save-every` checkpoints (Stochastic Weight Averaging) smooths terminal Adam noise for a free **~+1 to +3 mEq** boost at **0% inference cost** and 100% `BGNV v2` compatibility:

```bash
.venv/bin/python tools/average_checkpoints.py \
  working_models/cf_4l_p0_ep6000000.pt \
  working_models/cf_4l_p0_ep7000000.pt \
  working_models/cf_4l_p0_ep8000000.pt \
  working_models/cf_4l_p0_ep9000000.pt \
  working_models/cf_4l_p0_ep10000000.pt \
  --save working_models/cf_4l_p0_swa.pt
```

- Works identically for `TDNetwork` and `ProbNetwork`.
- Averages in `float64`, validates identical architecture/encoder/activation, records source paths & MD5s in `train_params`, and never overwrites an existing `--save` file.

---

## 8. Fast Position Collection & MLX Distillation

Both collectors write game offsets including zero-length discards and content IDs for identical trajectories. Native position collection schedules one game per task to retain boundaries, so an older collection seed may give different games. Distillation allocates whole games across all input files, dropping training rows that share a board with validation in either orientation, regardless of cube context. This is a development check. Self-play encodings cannot prove complete exclusion of unseen legal alternatives. Legacy banks with no game index produce **unvalidated diagnostics** only. The dashboard omits their validation curve. Do not mix indexed and legacy banks.

For independent split evidence, prepare the bank from a frozen, label-free suite manifest. Supply its canonical SHA-256 from the run plan and a JSON array of protected board IDs to both commands. Use the same mode as the teacher. The preparation step regenerates legal plays and checks the raw catalogue before deriving rows. Use money scores `[0, 0]` for money modes and `[1, 1]` for DMP. Choose `roots` for checker roots or `siblings` for nonterminal alternatives and applicable cubeful rows.

~~~sh
.venv/bin/python -m tools.bank_split --split-manifest "$MANIFEST" --split-sha256 "$DIGEST" --protected "$CATALOGUE" --kind siblings --mode cubeless-prob5 --out development.npz
.venv/bin/python tools/distill.py --split-manifest "$MANIFEST" --split-sha256 "$DIGEST" --protected "$CATALOGUE" --rows development.npz --teacher "$TEACHER" --hidden 128 --metrics-log metrics.jsonl --out student.pt
~~~

Any positive validation fraction uses the frozen membership exactly. Zero omits validation rows completely. Keep the turn IDs and split metadata aligned with the rows when adding targets or weights. Across all files, supply each derived row of the selected kind exactly once. Missing, duplicate or unverified derivations fail before teacher inference. A verified split establishes membership only. Teacher provenance and historical catalogue completeness require separate review. An exact sidecar resume requires the original training inputs and split receipt. Older sidecars without this evidence fail the check. A weights-only `--resume` needs the same verified manifest to retain verified status. Other warm starts, including `--init-from`, produce diagnostics only on frozen banks.

### Training preflight and candidate support

For a frozen bank add `--coverage-plan scope.json` to distillation. Freeze the thresholds with the run plan before looking at outcomes. For example, `{"mode":"cubeless-prob5","scope":"narrow","minimum":{"contact":10,"bar":2}}` supports a contact study only. The numeric example checks presence and does not establish statistical power. The preflight counts training rows with positive sample weight. It counts forced passes and Jacoby states once per contributing parent turn. Overlapping slices are intentional.

Full coverage requires explicit positive minima for `race`, `bearoff`, `contact`, `bar` and `forced_pass`. Money models also require `gammon` and `backgammon` potential. Cubeful money adds `centered`, `owned`, `jacoby_on` and `jacoby_off`. Use a narrow scope for specialists or single-rule experiments. Feature-only banks cannot establish which rolls were blocked. Jacoby counts describe the source turns. The encoder has no Jacoby bit, so a frozen cubeful run using a single teacher requires one rule setting matching its recorded `jacoby` flag. For mixed settings supply precomputed targets and review their rule provenance separately.

Frozen precomputed labels need scalar NPZ fields `perspective="on-roll"` and `unit` equal to `prob5`, `equity` or `probability` as appropriate. The fit checks Prob5 nesting, finite encodings, target ranges and effective weight separately in each selected partition. The suite contact fit additionally compares teacher probabilities to the mover's equity with a single sign reversal. The existing suite replay checks exact terminal grades. The TD trainers record up to 256 live rows per round under `sampled_regimes`. These counts describe the sample only. They cannot establish full coverage or whole-game isolation.

Record the bank SHA-256 from the printed split or run-start metrics and the split digest independently. Recheck a candidate against those inputs and the frozen scope.

```sh
.venv/bin/python -m tools.training_audit student.pt --coverage-plan scope.json --bank-sha256 "$BANK_DIGEST" --split-sha256 "$DIGEST"
```

The check requires a verified split, validation rows, finite scores and the original thresholds. A passing narrow plan remains narrow. Strength, model selection and release checks are separate.

### Collecting new self-play games

Both position-bank collection and distillation run on the native Apple Silicon stack.

```bash
# 1. Collect 60,000 teacher games via 14-thread NEON
.venv/bin/python tools/collect_positions.py \
  --model best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --game-mode cubeful-money --jacoby \
  --games 60000 --workers 14 --seed 20261206 \
  --out working_models/cf_5l_bank_r0.npz

# 2. Distill on MLX Metal GPU
.venv/bin/python tools/distill.py \
  --teacher best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --resume best_models/cubeful_money_512_512_256_256.pt \
  --rows working_models/cf_5l_bank_r0.npz \
  --epochs 15 --batch 2048 --lr 3e-4 --end-lr 3e-6 --lr-schedule cosine \
  --grad-clip 1.0 --device mlx --auto-resume --save-every-minutes 15 \
  --out working_models/cf_4l_distilled.pt
```

For cubeful-money DAgger rounds, **`tools/collect_siblings.py`** is a sibling-complete alternative to step 1. Besides the chosen move it records every non-terminal legal sibling of each checker turn, plus all three cube-phase rows (`W_no_double`, `W_doubled`, `V_pre_cube`) whenever the cube can be offered. Per-turn balanced weights `w` keep the top moves, close rivals, and borderline cube decisions from being drowned out by high-branching turns. `--models` accepts several acting nets (games are split evenly) and `--explore-prob` (default `0.05`) picks among the top 3 to widen coverage. It runs PyTorch forwards per worker, so it is much slower than the NEON `collect_positions.py` path; label the bank with `distill.py --teacher ... --use-weights`.

```bash
.venv/bin/python tools/collect_siblings.py \
  --models best_models/cubeful_money_512_512_256_256.pt \
  --games 20000 --workers 14 --seed 1 \
  --out working_models/cf_sib_bank_r0.npz
```

To train directly on Rust 2-ply / 3-ply-cube / VR-rollout ExIt banks (`label_bank`), replace `--teacher ...` with **`--use-bank-targets`** (sample weights `w` from the `.npz` are applied automatically unless `--no-weights` is passed).

---

## 9. Advanced Environment Overrides & Glossary

### Optional Environment Overrides

| Variable | Effect |
|---|---|
| `BG_ROUND_TIMING=1` | Prints `collect Xs train Ys` on every round |
| `BG_ROUND_PHASES=1` | Prints granular MLX phase timings (`compact`, `mx_copy`, `mx_gather`, `mx_steps`) |
| `BG_COLLECT_CHUNK_EPS=4` | Smaller dynamic chunks for 5L+ 1-ply runs so M4 Pro E-cores never stall the tail |
| `BG_COLLECT_THREADS=0` | Disables in-process threading and falls back to multiprocessing (use `--workers 10`) |
| `BG_MLX_SUPERSTEP_K=8` | Number of compiled Adam steps fused into each MLX Metal super-step |
| `BG_MLX_CACHE_LIMIT_MB` | Caps MLX Metal allocator cache size (MiB) |
| `VECLIB_MAXIMUM_THREADS=1` | Pins Apple Accelerate threading in multi-worker Python scripts (set alongside `OMP_NUM_THREADS=1`) |
| `BG_METRICS_LOG=PATH` | Sets the default JSONL telemetry log path when `--metrics-log` is omitted |

### Concise Glossary

- **Bellman Backup:** Target computed from next-state evaluation (`0-ply` = 1 sampled roll; `1-ply` = exact 21-roll average).
- **BGNV v2 (`.bin`):** Compact binary weight format loaded by `rust/puretd-nn` and `libpuretd_neon.so`.
- **ExIt (Expert Iteration):** Using a deeper search/rollout teacher (`label_bank`) to generate stronger targets, distilling them back into the fast 0-ply network, and repeating.
- **mEq (milli-equity):** `0.001` equity points per game (`+10 mEq/game` ≈ `~1.0` PR improvement in cubeful money).
- **Prob5:** 5-output probability head `[P(win), P(wg), P(wbg), P(lg), P(lbg)]` used for match play (MET + Janowski).
- **SWA (Stochastic Weight Averaging):** Averaging weights across tail checkpoints of an LR anneal.
