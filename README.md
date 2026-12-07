# PureTD: Self-Play Reinforcement Learning for Backgammon

[![Paper: arXiv:2608.15146](https://img.shields.io/badge/paper-arXiv%3A2608.15146-B31B1B)](https://arxiv.org/abs/2608.15146)
[![Upstream: alexstrehl/puretd](https://img.shields.io/badge/upstream-alexstrehl%2Fpuretd-181717?logo=github)](https://github.com/alexstrehl/puretd)
[![Rust Engine: Apple Silicon](https://img.shields.io/badge/Rust%20engine-Apple%20Silicon%20%28arm64%29-000000?logo=apple&logoColor=white)](#rust-analysis-engine-apple-silicon)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

A backgammon AI trained entirely through self-play [reinforcement learning](https://en.wikipedia.org/wiki/Reinforcement_learning). The core method is temporal-difference learning with a neural network over Tesauro's original feature encoding ([TD-Gammon](https://en.wikipedia.org/wiki/TD-Gammon)). Besides sampled Bellman backups, the trainer implements exact Bellman backups (1-ply backups), a step toward AlphaZero-style targets, with multiprocess and GPU training.

The RL training pipeline covers 1-point matches (DMP) and money games (direct RL match-play training is in progress on the experimental `matchplay` branch). This fork (`HendrikReh/puretd`) also adds a native **Rust analysis engine (`rust/`)** for Apple Silicon Macs delivering bit-exact 0- to 2-ply expectimax, **cube-only 3-ply (`Analysis3PlyCube`)**, full **match play** (via `prob5` + Kazaross-XG2 MET + Janowski), and 14-core **truncated cubeful VR rollouts** for money and match play.

**Key results:** A 563k-parameter network scores **+36.7 mEq/game** against gnubg 1-ply¹ (400k luck-adjusted games, 95% CI [+36.0, +37.5]) in cubeful money games. XG++ analysis of 1,000 self-play games gives this model a Performance Rating (PR) of **0.72** (95% CI [0.68, 0.76]).

Two core findings:
1. For money games, simple self-play RL produces a 0-ply base model nearly as strong as or stronger than gnubg's base model.
2. Cube action for money games can be learned directly by RL by adding cube actions (offer double, take, drop) to the agent's action set and training from self-play with no take-point formulas. The same approach is expected to extend to match play as future work.

To our knowledge this is the first open-source backgammon AI trained entirely through self-play RL, with the complete training pipeline included, to reach near-SOTA 0-ply strength in DMP and cubeful money games, and the first open-source implementation to learn cube action directly through self-play RL. The approach follows the one described, but not evaluated for money games, by [Andrew Lin](https://ieeexplore.ieee.org/document/9382451/). ([BGBlitz](https://bgblitz.com/) is a closed-source backgammon AI trained with pure RL; see its [technical presentation](https://bgblitz.com/download/blog/Aachen_BGBlitz.pdf).)

> **Apple Silicon fork.** This repository ([HendrikReh/puretd](https://github.com/HendrikReh/puretd)) forks [alexstrehl/puretd](https://github.com/alexstrehl/puretd) to add:
> 1. Embeddable Rust analysis crates under [`rust/`](#rust-analysis-engine-apple-silicon) (`puretd-sys`, `puretd-nn`, `puretd-search`), zero-torch `BGNV` weight export (`tools/export_bgnv_stdlib.py`), and native macOS Accelerate support in `c_engine/bg_nply.c` for desktop study apps such as [NeonDojo](https://github.com/HendrikReh/neondojo).
> 2. A native **Apple Silicon training & Super-Grandmaster ExIt stack**: `rust/puretd-capi-neon` (`neon`, 41×–74× faster 0-ULP self-play) and Apple Accelerate AMX/SME (`cblas`, L2-tuned for `5L-wide`/`1024`-wide batches), ABI v6 zero-disk O(1) weight reload & atomic work-stealing, page-aligned double-buffered `mmap` arenas in [`threaded_collect.py`](puretd/training/threaded_collect.py), K-step compiled Metal GPU training with SLC-resident windowed gather via [`mlx_trainer.py`](puretd/training/mlx_trainer.py) (`--device mlx`), 14-core native Rust ExIt labeling via `label_bank.rs`, in-process Rust/NEON/Accelerate H2H (`play_batch_vr`), SWA checkpoint averaging, and bulletproof `SIGINT`/`SIGTERM` `--auto-resume`.
> 3. The local **[Grandmaster Control Room](docs/dashboard.md)** web app (`tools/training_dashboard.py`) for visualizing the training pipeline, live telemetry, CPU/GPU job concurrency & DAG chaining, model Pareto comparison, steering diagnostics, and one-click pause/resume.
>
> Explore the full **[Documentation Hub](docs/README.md)** ([Getting Started](docs/getting-started.md) · [Training Guide](docs/training-guide.md) · [Grandmaster Roadmap](docs/grandmaster-roadmap.md) · [Control Room Web App](docs/dashboard.md) · [Evaluation & Gates](docs/evaluation-and-gates.md) · [Changelog](CHANGELOG.md)). All upstream Python training scripts, C APIs, models, and paper reproductions remain intact.

[Models & Results](#current-models-and-results) · [Rust Analysis Engine](#rust-analysis-engine-apple-silicon) · [Apple Silicon Training](#apple-silicon-training-macos-arm64) · [Control Room](docs/dashboard.md) · [Docs Hub](docs/README.md) · [Changelog](CHANGELOG.md) · [How It Works](#how-it-works) · [Quick Start](#quick-start) · [File Overview](#file-overview) · [Key Findings](#key-findings) · [Attribution](#attribution) · [License](#license)

## Current Models and Results

| Model | Type | Output | Architecture | Params | vs gnubg 0-ply | XG++ PR (0-ply) | md5 | File |
|-------|------|--------|-------------|--------|----------------|-----------------|-----|------|
| Best 4L cubeful | cubeful-money | equity | [512,512,256,256] | 563k | **+94.1 mEq/game** [+93.3, +94.9] | **0.72** [0.68, 0.76] | `4e25e4f7` | `best_models/cubeful_money_512_512_256_256.pt` |
| Wide 5L cubeful | cubeful-money | equity | [768,768,256,256,256] | 1,074k | **+106.8 mEq/game** [+105.5, +108.0] | — | `16039ea7` | `best_models/experimental/cubeful_money_768_768_256_256_256.pt` |
| Best 3L cubeful | cubeful-money | equity | [512,512,256] | 497k | **+54.1 mEq/game** [+53.0, +55.3] | — | `799f8c75` | `best_models/cubeful_money_512_512_256.pt` |
| 4L cubeless prob5 | cubeless-money | prob5 | [512,512,256,256] | 562k | **+48.5 mEq/game** [+48.1, +48.8] | — | `88b03c1c` | `best_models/cubeless_prob5_512_512_256_256.pt` |
| Wide 5L cubeless prob5 | cubeless-money | prob5 | [768,768,256,256,256] | 1,072k | **+55.6 mEq/game** [+55.1, +56.1] | — | `b8d4306c` | `best_models/experimental/cubeless_prob5_768_768_256_256_256.pt` |

*"vs gnubg 0-ply": 200k games (100k paired-dice pairs) per row (4L cubeful and 4L prob5: 400k games), scored with the luck-adjusted estimator ([variance.py](experiments/head_to_head/variance.py), beta 1, luck reference the former 4L net of the same family, `6afda0f8` or `ac95a983`), 95% CIs over pairs. Cubeful rows are capped at ±128 (no game exceeded the cap) and use Jacoby. All rows play the real gnubg 1.08.003 binary over its external-player socket. XG++ PR is the eXtreme Gammon (XG++) Performance Rating, lower is better, measured at 0-ply on 1,000 self-play games with bootstrap 95% CIs. Pooled outputs: [results/gnubg_vr_20261105/](experiments/head_to_head/results/gnubg_vr_20261105/).*

`best_models/experimental/` holds larger cubeful and `prob5` checkpoints that evaluate stronger at higher compute cost.

## Rust Analysis Engine (Apple Silicon)

The [`rust/`](rust/Cargo.toml) workspace provides an embeddable, deterministic Rust analysis engine tuned for Apple Silicon (tested on Mac mini M4 Pro, 10 P-cores). Ply numbering in PureTD follows gnubg: **0-ply** is the direct neural-network evaluation and **2-ply** searches two dice rolls ahead.

### Workspace Crates

| Crate | Responsibility |
|-------|----------------|
| [`rust/puretd-sys`](rust/puretd-sys/Cargo.toml) | Zero-alloc C FFI bindings to `c_engine/bg_engine.c`, board encoders, Janowski money-cube math, mmapped bearoff tables, and an opt-in `oracle` feature linking `libpuretd` for parity tests |
| [`rust/puretd-nn`](rust/puretd-nn/Cargo.toml) | Format-2 `"BGNV"` weight loader (tiled 4×4 NEON packing), 0-ULP batch-invariant sparse/dense NEON forward pass (`MR=3` cube-only Layer-0 sharing across `cols 196..199`, adaptive L2 chunking up to `1024`-wide, unrolled output layers, fused NEON `LeakyRelu`/`Hardsigmoid`), reusable `EvalScratch`, and integer `prob5` board sanity masking |
| [`rust/puretd-search`](rust/puretd-search/Cargo.toml) | Pure-Rust 0- to 2-ply expectimax + **cube-only 3-ply** (`AnalysisPreset::Analysis3PlyCube`), pure-Rust LUT board encoding, `expand21` cross-roll dedup, GNUbg-style `MoveFilter`, single-pass zero-alloc mmap bearoff store (`examples/build_bearoff.rs`), 32 MiB L2/SLC shared cache + 512 KiB thread-local cache, macOS P-core / all-core `rayon` pools + `CancelToken`, full **match play** (`prob5` + Kazaross-XG2 MET + recursive match Janowski), 14-core lockstep micro-batched **truncated cubeful VR rollouts** (`RolloutPreset::{Fast, Std, Deep}`), native VR match runner (`vr_match.rs`), and ExIt bank labeler (`examples/label_bank.rs`) |
| [`rust/puretd-capi-neon`](rust/puretd-capi-neon/Cargo.toml) | C-ABI `staticlib` exposing `puretd-nn` (including `forward_cubeful_contexts_batch` and versioned O(1) reload) to `c_api/backend_neon.c` (`libpuretd_neon.so`) with process-wide `Arc<Model>` L2 weight sharing across threaded collectors |
| [`rust/puretd-py`](rust/puretd-py/README.md) | Optional localized PyO3/maturin dev & benchmarking harness (`puretd_rs`) exposing `RustEngine`, `RustAgent(agents.Agent)`, and multi-threaded in-process `play_batch_vr` to `play_models.py --rust-api`, `variance.py --backend rust`, and `pytest` (excluded from core Cargo workspace builds) |

### Highlights & M4 Pro Performance

- **All money & DMP modes + cube-only 3-ply:** `PROB` (DMP), `EQUITY` (cubeless money), `CUBEFUL` (cubeful money), `PROB5`, and `PROB5JAN` (money Janowski), verified against the C `ref` oracle (0/1-ply) and native `libbg_nply.so` (2-ply, max diff ≤ `1.73e-7`), plus Phase 6 `AnalysisPreset::Analysis3PlyCube` for deeper money and match cube decisions.
- **First-class match play:** Single-forward multi-cube-value match `W`/`V` recursion using `prob5` + Kazaross-XG2 MET (pre- and post-Crawford, arbitrary scores up to 25-away) and match-safe bearoff routing (`ts_win_prob` / `exact_probs5`).
- **Truncated cubeful VR rollouts (money & match):** Deterministic per-trial Xoshiro256\*\* RNG, `36×36` opening stratification with common random dice, exact unbiased 1-ply luck control variate (`87×–319×` variance reduction), lockstep micro-batched trials (`B ≤ 16`) + ply-1 cube sharing, streaming `on_progress` callbacks, and `< 5 ms` cancellation across all 14 M4 Pro cores (`10P + 4E`).
- **Deterministic across cache & threads:** Fixed `0..21` `f64` roll accumulation, strict ascending trial-index/pair-index reduction, and row-exact sparse/dense NEON give 0-ULP cache, 10-thread expectimax, 14-thread rollout, and `play_batch_vr` invariance.

| Workload (M4 Pro) | Result |
|-------------------|--------|
| `puretd-nn` `expand21` sparse NEON forward (4L cubeful) | `2.78 µs/row` (1 P-core) · `3.34M rows/s` (10 P-cores, `9.26×`) |
| `puretd-search` `analysis-2ply` moves (cubeless / prob5 / Janowski, 10P) | `35.5 – 46.1 ms` |
| `puretd-search` `analysis-2ply` moves (cubeful money, 10P) | `94.4 ms` |
| `puretd-search` `analysis-2ply` cube (money Janowski / cubeful, 10P) | `10.8 ms` / `25.0 ms` |
| `puretd-search` `analysis-2ply` match play (moves / cube, 10P) | `53.3 ms` / `9.5 ms` |
| `puretd-search` VR rollouts, 5 candidates (`rollout-fast` / `std` / `deep`, 14 cores) | `1.61–1.89 s` / `12.78–14.01 s` / `16.50–17.36 s` |

### Build, Export & Run the Rust Engine

```bash
# 1. Export the 7 top-level checkpoints to BGNV v2 binaries in local-exports/ (no PyTorch or NumPy required)
python3 tools/export_bgnv_stdlib.py

# 2. Build the BGBO v1 one-sided (15-checker) and two-sided (8-checker) bearoff tables (~1.5 s on M4 Pro)
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example build_bearoff

# 3. Run the Rust workspace test suite (oracle, match-play, and rollout parity/gate tests)
cargo test --release --manifest-path rust/Cargo.toml

# 4. Run the Apple Silicon forward-pass, 2-ply expectimax, and VR rollout benchmarks
cargo run --release --manifest-path rust/Cargo.toml -p puretd-nn --example bench_forward
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_2ply
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_rollout

# 5. Optional: build the localized PyO3 harness for play_models.py / variance.py (see rust/puretd-py/README.md)
(cd rust/puretd-py && maturin develop --release)
```

Architecture details, parity gates, and optional gated 3-ply expectimax criteria are documented in [experiments/rust_nply/PLAN.md](experiments/rust_nply/PLAN.md). Python bindings and H2H/VR benchmarking recipes are documented in [rust/puretd-py/README.md](rust/puretd-py/README.md).

## Apple Silicon Training (macOS arm64)

On Apple Silicon Macs, PureTD uses a native training stack tuned for unified memory and heterogeneous P+E cores (measured on Mac mini M4 Pro, 10P + 4E cores, 64 GB RAM). See the **[Documentation Hub](docs/README.md)** for [Getting Started](docs/getting-started.md), the [Training Guide](docs/training-guide.md), the [Super-Grandmaster Roadmap](docs/grandmaster-roadmap.md), and the [Control Room Web App](docs/dashboard.md).

- **NEON (`neon`, default) & Accelerate AMX/SME (`cblas`) C-API backends (ABI v6):** `rust/puretd-capi-neon` bridges `puretd-nn` into `c_api/libpuretd_neon.so` (**41×–74× faster** than scalar `ref`, strictly 0-ULP `row_exact=1`, adaptive L2 chunking for `512`/`768`/`1024`-wide), while `c_api/libpuretd_cblas.so` uses single-threaded Apple Accelerate AMX/SME (adaptive `CHUNK=128/256`, NEON ReLU epilogue, auto `--collect-batch-games 32` in 0-ply) for wide `768`/`1024` training batches. Both share L2-cached weights across threads with zero-disk O(1) `prewarm_weights` / `reload_version` and `bgc_backend_forward_cubeful2` Layer-0 sharing, compiled with `-mcpu=native` on Darwin arm64 (`PORTABLE=1` opts out).
- **In-process threaded C collector ([`threaded_collect.py`](puretd/training/threaded_collect.py), default on macOS):** Runs `bgc_collect` / `bgc_collect_batched` / atomic work-stealing `bgc_collect_shared_counter` across an in-process thread pool (GIL released in C, 2 MB worker stacks, macOS QoS pinning) backed by 16 KiB page-aligned double-buffered `mmap` arenas and zero-`memmove` MLX indexing. Uses `14` workers on `<= 2.5 MB` `neon` models (`4L`) and recommends `9–10` P-cores on `> 3 MB` wide models (`5L-wide`/`1024`) or `cblas` so weights stay inside the 16 MiB P-cluster L2. Opt out with `BG_COLLECT_THREADS=0`.
- **Compiled MLX Metal GPU master ([`mlx_trainer.py`](puretd/training/mlx_trainer.py), `--device mlx`):** Runs forward, loss, backward, gradient clipping (`--grad-clip`), and Adam (`bias_correction=True`) / SGD in compiled K-step Metal super-steps (`BG_MLX_SUPERSTEP_K=8`, `mx.compile(..., shapeless=True)` tail, SLC-resident windowed gather, zero-copy `mx.from_dlpack` arena ingestion) for `train_batch.py`, `train_prob5.py`, and GPU-resident `tools/distill.py`. Opt-in flags (`--epochs-per-round`, `--replay-rounds`, `--online-swa-tail`, `--amp-bf16`) unlock extra GPU utilization in 1-ply and distillation without changing default training semantics.
- **Async checkpoints, bulletproof `--auto-resume` & ExIt resumption:** Non-blocking background `.pt` writers, graceful `SIGINT`/`SIGTERM` handlers atomically flushing `.resume.pt` sidecars (portable CPU ↔ MLX Adam state + exact LR schedule), and append-only `.partial.shards`/`.partial.npz` resume in `label_bank.rs` with per-worker 512 KiB L2 caches and trial-level tail work-splitting.
- **Local Control Room Web App ([`tools/training_dashboard.py`](tools/training_dashboard.py)):** Zero-dependency browser dashboard for pipeline DAG tracking & chaining, CPU/GPU concurrent job scheduling, live SSE metrics, model Pareto comparison, Steering Advisor diagnostics, `utility`-QoS background `auto_eval`, and one-click Save & Pause / Resume.

![PureTD Grandmaster Control Room](docs/assets/dashboard-command-center.png)

| Workload (M4 Pro, `--pipeline-collect`, `batch_size=256`) | Steady Throughput | Master Train / Round |
|---|---:|---:|
| 4L cubeful 0-ply (`[512,512,256,256]`, `4,000 eps/round`) | **~4,545 ep/s** | `0.74 s` (`--device mlx`) |
| 4L prob5 0-ply (`[512,512,256,256]`, `4,000 eps/round`) | **~2,300–3,000 ep/s** | `1.24 s` (`--device mlx`) / `1.73 s` (`cpu`) |
| 4L cubeful 1-ply (`[512,512,256,256]`, `400–4,000 eps/round`) | **~183–240 ep/s** | `0.07–0.74 s` (`--device mlx`) |
| 5L wide 0-ply (`[768,768,256,256,256]`) | **5.6× faster train step** vs CPU | `2.49 s` (`mlx`) vs `13.95 s` (`cpu`) |

```bash
# One-time Apple Silicon setup (uv + Rust toolchain required)
uv venv --python python3 .venv
uv pip install --python .venv/bin/python numpy pytest torch mlx
bash c_api/build.sh neon cblas ref

# Example: cubeful 0-ply, cubeful 1-ply, or prob5 on M4 Pro (14 cores + MLX GPU, interrupt-safe)
BG_ROUND_TIMING=1 .venv/bin/python train_batch.py --game-mode cubeful-money \
  --resume best_models/cubeful_money_512_512_256_256.pt \
  --num-episodes 40000 --episodes-per-round 4000 --batch-size 256 \
  --workers 14 --device mlx --pipeline-collect --grad-clip 1.0 \
  --auto-resume --save-every-minutes 15 --lr 6e-5 --save working_models/cf.pt

# Launch the local Grandmaster Control Room web app
.venv/bin/python tools/training_dashboard.py --host 127.0.0.1 --port 8765 --open
```

## How It Works

### Training Pipeline

1. **Batch TD(0) self-play:** Play N (typically 1,000) games with the current network, collecting `(position, target)` pairs.
2. **Compute targets:** Use a sampled Bellman backup (`target = 1 - V(next_state)`, one dice roll) or an exact Bellman backup (`target = E_dice[max_move(1 - V(next))]`, averaged over all 21 dice).
3. **Train:** Run one epoch of minibatch SGD (Adam) on the collected batch.
4. **Repeat** with the updated weights.

### Sampled vs Exact Bellman Backups

Standard TD(0) uses a **sampled Bellman backup** whose target depends on a single dice roll:

```text
target = 1 - V(next_state)              # high variance: one dice roll
```

The 1-ply method computes the **exact Bellman backup**, averaging over all 21 unordered dice outcomes:

```text
target = E_dice[max_move(1 - V(next))]  # lower variance: all 21 dice
```

This removes dice variance from the training signal; terminal states take their exact value (0 or 1) instead of the network estimate. The 1-ply value iteration was inspired by and validated against the "1-ply amplified equity estimate" of [jacobhilton/backgammon](https://github.com/jacobhilton/backgammon). Sampled backups (0-ply) are ~5× faster and build a strong base model; exact backups (1-ply) refine it further when initialized from 0-ply weights.

### Cubeful and Cubeless Money Models

Money-game models output equity (+1 for winning one point, −1 for losing one; undoubled gammons and backgammons are ±2 and ±3).

Cubeful play adds 4 binary inputs: `cube_centered`, `cube_own`, and `cube_opponent_own` form a one-hot cube-ownership encoding, and `is_cube_action` is `1` for a cube decision and `0` for a checker decision. Cube decisions are ordinary state-action-next_state transitions trained with bootstrapped targets. The network predicts expected equity normalized to cube value `1` (true equity is output × cube value).

## Quick Start

The commands below cover Python training, evaluation, and C API usage. For the Apple Silicon Rust analysis engine, see [Rust Analysis Engine (Apple Silicon)](#rust-analysis-engine-apple-silicon) above.

### Requirements

- **Apple Silicon (macOS arm64):** Python 3.10–3.14 with `torch`, `numpy`, `mlx`, `pytest`, plus Rust (`cargo`) and Clang (`xcode-select --install`) for the `neon` C-API backend (see [Apple Silicon Training](#apple-silicon-training-macos-arm64) and [docs/training-guide.md](docs/training-guide.md)).
- **Linux / CUDA (upstream):** Python 3.10–3.13 (`gnubg-nn` has no wheels for newer interpreters) with PyTorch + NumPy (+ `gnubg-nn` for evaluation vs GNU Backgammon), pinned in [`requirements.txt`](requirements.txt).
- C compiler (optional): builds the C engine (~20× faster training) and C API (`c_api/`) on demand at first use; without it, scripts fall back to the Python path (`--python-api`).
- GNU Backgammon 1.08.003 for the `gnubg-ext` opponent: install per [`experiments/head_to_head/README.md`](experiments/head_to_head/README.md).

```bash
# one-time setup; every `python` below is this venv's interpreter
python3 -m venv .venv        # python3 must be 3.10–3.13
. .venv/bin/activate
pip install -r requirements.txt
```

### Play the Cubeful Model Against gnubg

```bash
python play_models.py --model1 best_models/cubeful_money_512_512_256_256.pt \
    --model2 gnubg-ext --plies 0 --games 1000 --game-mode cubeful-money --jacoby
```

### DMP Training

The DMP model is the shared parent of every model. Full recipes for training 4L models from scratch are in [`experiments/retraining/README.md`](experiments/retraining/README.md). Training supports multiprocessing via `--workers` and GPU via `--device cuda`.

### Cubeless Money Training

Warm-start a cubeless money model from a DMP model. `--warm-start-equity` replaces the probability head with an equity head while keeping the hidden-layer weights:

```bash
mkdir -p models

# Warm-start from DMP [512,512,256] and train cubeless money
python train_batch.py --game-mode cubeless-money \
  --warm-start-equity best_models/dmp_512_512_256.pt \
  --num-episodes 10000000 --optimizer adam --lr 5e-5 --end-lr 5e-6 \
  --workers 48 --episodes-per-round 2000 \
  --device cuda --save models/cubeless_money_512_512_256.pt
```

The DMP warm start accelerates cubeless money training considerably; training from scratch works but can stall on plateaus.

### 5-Output Probability Model (prob5)

Cubeless money can also be trained with a **5-output probability head**: `P(win)`, `P(win gammon)`, `P(win backgammon)`, `P(lose gammon)`, `P(lose backgammon)`. Equity is `2·P(win) + P(wg) + P(wbg) − P(lg) − P(lbg) − 1`. `ProbNetwork` (`model.py`) is the network and `ProbAgent` (`prob_agent.py`) is the play-time wrapper. `play_models.py` auto-detects `prob5` checkpoints and plays them through the C API's `prob5` kind (`ProbAgent` with `--python-api`).

```bash
# Train a prob5 model (TD(0) self-play; cubeless money), then 1-ply refinement
python train_prob5.py --hidden 512,512,256,256 \
  --num-episodes 2000000 --lr 1e-3 --save models/cubeless_prob5_512_512_256_256.pt

# 1-ply refinement (GPU: see experiments/gpu_1ply_bench/README.md)
python train_prob5.py --oneply --device cuda --workers 32 \
  --resume models/cubeless_prob5_512_512_256_256.pt \
  --num-episodes 500000 --lr 1.5e-4 --save models/cubeless_prob5_512_512_256_256_1ply.pt

# Play the prob5 model against gnubg-nn (cubeless money)
python play_models.py --model1 best_models/cubeless_prob5_512_512_256_256.pt \
  --gnubg-nn --game-mode cubeless-money --games 1000
```

`prob5` checkpoints are cubeless-money nets (no learned cube head); combine them with Janowski and a match equity table for money/match cube decisions (as in `janowski_agent.py` and `rust/puretd-search`).

### Cubeful Money Training

Warm-start a cubeful money model from a cubeless money model. `--warm-start-cubeful` extends the 196-input model to 200 inputs (3-way cube ownership one-hot + `is_cube_action`):

```bash
mkdir -p models

# 1. Warm-start from cubeless money model and train cubeful
python train_batch.py --game-mode cubeful-money \
  --warm-start-cubeful models/cubeless_money_512_512_256.pt \
  --num-episodes 10000000 --optimizer adam --lr 5e-5 --end-lr 5e-6 \
  --warmup-cycles 20 --workers 48 --episodes-per-round 2000 \
  --device cuda --save models/cubeful_512_512_256.pt

# 2. 1-ply refinement (exact Bellman backups for cubeful play)
python train_batch.py --game-mode cubeful-money \
  --resume models/cubeful_512_512_256.pt \
  --num-episodes 500000 --oneply \
  --optimizer adam --lr 1e-5 --end-lr 5e-6 \
  --workers 48 --episodes-per-round 1000 \
  --save models/cubeful_512_512_256_1ply.pt
```

The full pipeline is **DMP → cubeless money → cubeful money → 1-ply**. Leg sizes, LR schedules, and the closing 1-ply anneal are in [`experiments/retraining/README.md`](experiments/retraining/README.md).

### Evaluate

Cubeful evaluation plays the real GNU Backgammon 1.08 binary over its external-player socket (`--model2 gnubg-ext`, `third_party_opponents/gnubg/gnubg_external.py`): gnubg picks its own checker plays and makes its native money-cube decisions (Jacoby).

Checkpoint sides play through the C API (`neon` backend by default on Apple Silicon, `simd` on x86-64), matching Python agent decisions up to float near-ties. 2-ply sides and `--bf16` prob5 sides fall back to Python with a NOTE (`--python-api` forces Python; `--c-api` turns fallback into an error).

```bash
# 1. Best 4L cubeful model vs gnubg (real 1.08 binary, cubeful money, mEq/game)
python play_models.py \
    --model1 best_models/cubeful_money_512_512_256_256.pt \
    --model2 gnubg-ext --plies 0 --games 50000 --workers 32 \
    --game-mode cubeful-money --jacoby --paired-dice

# 2. Best 4L cubeful model self-play with .mat game files
python play_models.py \
    --model1 best_models/cubeful_money_512_512_256_256.pt \
    --model2 best_models/cubeful_money_512_512_256_256.pt \
    --game-mode cubeful-money --jacoby \
    --games 100 --save-games cubeful_selfplay_games

# 3. Same as above with 1-ply checker and cube play (stronger; ~200× slower per game: 2.2 s vs 11 ms)
python play_models.py \
    --model1 best_models/cubeful_money_512_512_256_256.pt \
    --model2 best_models/cubeful_money_512_512_256_256.pt \
    --game-mode cubeful-money --jacoby --oneply1 --oneply2 \
    --games 100 --save-games cubeful_selfplay_1ply_games

# 4. 4L cubeless prob5 model vs gnubg-nn (cubeless money, mEq/game)
python play_models.py \
    --model1 best_models/cubeless_prob5_512_512_256_256.pt \
    --gnubg-nn --games 50000 --workers 32 \
    --game-mode cubeless-money

# 5. Best DMP model vs gnubg-nn (win rate)
python play_models.py \
    --model1 best_models/dmp_512_512_256_256.pt \
    --gnubg-nn --games 10000 --workers 32
```

`--paired-dice` plays each dice sequence twice with sides swapped; CIs are bootstrapped over pairs (`--games` must be even).

### Inspect a Model

```bash
python tools/describe_model.py best_models/dmp_512_512_256_256.pt
```

Prints architecture, parameter count, encoder, and output mode of a saved `.pt` checkpoint.

### Tests

```bash
pytest                                              # Python default tier (no CUDA; OMP/BLAS/VECLIB pinned to 4 threads)
pytest --slow                                       # full Python suite (or BG_TESTS_SLOW=1)
pytest tests/test_apple_silicon_pipeline.py         # Apple Silicon threaded C collector & MLX GPU parity
pytest tests/test_perf_capi_fixes.py tests/test_perf_mlx_fixes.py tests/test_perf_eval_fixes.py
cargo test --release --manifest-path rust/Cargo.toml  # Apple Silicon Rust engine & parity tests
```

## File Overview

| Path | Description |
|------|-------------|
| `CHANGELOG.md` | Release history, ABI v6 changes, and Apple Silicon performance milestones |
| `AGENTS.md` | Agent repository guide: build commands, domain invariants, ABI lockstep rules, and Apple Silicon gotchas |
| `docs/` | Structured Apple Silicon documentation hub ([Index](docs/README.md), [Getting Started](docs/getting-started.md), [Training Guide](docs/training-guide.md), [Grandmaster Roadmap](docs/grandmaster-roadmap.md), [Control Room Web App](docs/dashboard.md), [Evaluation & Gates](docs/evaluation-and-gates.md)) |
| `tools/training_dashboard.py` & `tools/dashboard/` | Zero-dependency local Grandmaster Control Room web app (HTTP + SSE live metrics, DAG pipeline & chaining, CPU/GPU concurrency, Steering Advisor, Pareto comparison, Save & Pause / One-Click Resume) |
| `tools/metrics_log.py` | Shared JSONL telemetry logger, atomic `.resume.pt` sidecars, portable CPU ↔ MLX Adam state, and `SIGINT`/`SIGTERM` `InterruptGuard` |
| `tools/average_checkpoints.py` | Float64 SWA tail-checkpoint averager for `TDNetwork` and `ProbNetwork` |
| `rust/puretd-search/examples/label_bank.rs` | 14-core native Rust ExIt position miner & `.npz` labeler (2-ply, 3-ply cube, VR rollouts, per-worker L2 cache, tail trial splitting, `--resume` `.partial.shards`/`.partial.npz`) |
| [`puretd/training/`](puretd/training/) | Shared Python training code for threaded and vectorized collection, MLX and CUDA training, worker pools, row transport, and CLI options |
| `rust/puretd-capi-neon/` | C-ABI `staticlib` bridging `puretd-nn` (including `forward_cubeful_contexts_batch` & versioned reload) to `c_api/backend_neon.c` (`libpuretd_neon.so`) |
| `rust/puretd-search/` | Pure-Rust 0–2 ply expectimax + cube-only 3-ply (`Analysis3PlyCube`), mmap bearoff store, 32 MiB shared / 512 KiB local cache, P-core / all-core rayon, match play (`prob5` + Kazaross-XG2 MET + Janowski), native VR match runner (`vr_match.rs`), and 14-core lockstep micro-batched VR rollouts |
| [`puretd-search/src/expectimax/`](rust/puretd-search/src/expectimax/) | Money and DMP search, dice expansion, leaf evaluation, and transposition caches |
| [`puretd-search/src/match_play/`](rust/puretd-search/src/match_play/) | Match search, cube decisions, and the Kazaross-XG2 match equity table |
| [`puretd-search/src/bearoff/`](rust/puretd-search/src/bearoff/) | Exact bearoff lookup and memory-mapped tables |
| [`puretd-search/src/rollout/`](rust/puretd-search/src/rollout/) | Money and match rollouts, deterministic dice streams, and variance-reduced head-to-head play |
| `rust/puretd-py/` | Localized PyO3/maturin Python harness (`puretd_rs`, incl. in-process `play_batch_vr`) for `play_models.py --rust-api`, `variance.py --backend rust`, and `pytest`; see [`rust/puretd-py/README.md`](rust/puretd-py/README.md) |
| `rust/puretd-nn/` | Format-2 `BGNV` loader (tiled NEON pack) and 0-ULP batch-invariant sparse/dense NEON forward pass |
| `rust/puretd-sys/` | C FFI bindings to `bg_engine.c`, encoders, bearoff/Janowski math, and opt-in `oracle` parity bindings |
| `tools/export_bgnv_stdlib.py` | Pure-stdlib (zero-torch, zero-numpy) `.pt` → `BGNV` v2 binary exporter |
| `experiments/rust_nply/PLAN.md` | Architecture specification, parity gates, and Phase 6 cube-only 3-ply report for the Apple Silicon Rust analysis engine |
| `backgammon_engine.py` | Board representation and move generation (Python) |
| `encoding.py` | Perspective encoding (196 features) |
| `model.py` | PyTorch network: configurable hidden layers, sigmoid/linear scalar output, or 5-output `prob5` head |
| `train_batch.py` | **Main training script:** batch TD(0) with optional 1-ply value iteration |
| `train_online.py` | Online TD(0) training (simpler, slower) |
| `train_prob5.py` | Train a 5-output `prob5` model (cubeless money, TD(0) and 1-ply) |
| `trainer.py` | Trainer class: optimizer, round-based and online training loops |
| `modes.py` | Game modes (DMP, Money) with terminal handling |
| `td_agent.py` | Agent wrapper for trained models |
| `prob_agent.py` | Play-time wrapper for `prob5` models |
| `agents.py` | Agent interface and `RandomAgent` |
| `play_models.py` | Head-to-head evaluation with parallel workers |
| `third_party_opponents/` | Opponent adapters: gnubg (game recording, `.mat` export, binary preflight), HedgeHog, Open Sage; see [`third_party_opponents/README.md`](third_party_opponents/README.md) |
| `tools/describe_model.py` | Print architecture and training info of a saved `.pt` model |
| `tools/collect_positions.py` | Self-play position banks (`.npz`) for distillation via single-round progressive assembly |
| `tools/distill.py` | Distil a student net from teacher 0-ply or ExIt `.npz` labels (GPU-resident MLX / PyTorch fused Adam, async autosave) |
| `tools/gpu_eval_server_validity.py` | Validity checks for the `prob5` GPU eval server (requires CUDA) |
| `c_engine/` | C move generation (`CompactBoard`/bitmask DFS, LUT+NEON `encode_state`, `-O3 -mcpu=native`) and `bg_nply.c` 2-ply value reference (with macOS Accelerate support) |
| `c_inference/` | C loader and forward pass for exported weights (`nn_eval.c/h`, `prob5` included) |
| `c_api/` | PureTD C API (`libpuretd`, ABI v6): 0/1-ply checker play, money cube, self-play (`neon`, Accelerate `cblas`, `simd`, `ref`), Python binding; see [`c_api/README.md`](c_api/README.md) |
| `experiments/benchmarks/` | Single-core per-decision compute benchmarks (PureTD vs official gnubg binary vs Open Sage); see [`experiments/benchmarks/README.md`](experiments/benchmarks/README.md) |
| `experiments/gpu_1ply_bench/` | GPU 1-ply training collector: topology/VRAM benchmark and NVIDIA setup; see [`experiments/gpu_1ply_bench/README.md`](experiments/gpu_1ply_bench/README.md) |
| `experiments/retraining/` | Training recipe for the current `best_models/` (chain order, leg sizes, LR schedules) |

Paper tables → code, commands, and results: [EXPERIMENTS.md](EXPERIMENTS.md).

## Key Findings

- **Exact Bellman backups reduce training noise.** Under sampled backups (0-ply) the loss floor is ~0.004 regardless of network size — the irreducible variance of single-dice-roll targets. Under exact backups (1-ply) it drops to ~0.0001, letting the network learn finer positional distinctions.
- **Progressive expansion beats training from scratch.** Width and depth expansion (warm-starting larger models from smaller trained ones via [Net2Net](https://arxiv.org/abs/1511.05641)) is far more efficient than training large models from scratch: an expanded `[256,256,128]` (149k params) beat a from-scratch `[512,256,256]` (298k params) at half the size. Depth expansion appends a square layer only; widen with `--expand`.
- **Reusing weights helps across tasks.** Initializing cubeless money from DMP weights converges faster with fewer plateaus than training from scratch despite the output change (probability vs equity); initializing cubeful money from a mature cubeless money model helps likewise.
- **LR warmup on task transfers.** Warm-starting a new task places a fresh head on a trained trunk; `--warmup-cycles 20` ramps the learning rate from `0.1×` to full rate over the first 20 rounds on top of any anneal.
- **Extra input features do not improve evaluation accuracy.** Extended encodings (pip counts, game-phase gating, gnubg's 25 expert contact features) produced no model stronger than the 196-feature perspective encoding. The bottleneck is training-signal quality, not input features.

## TODO

- Extend direct self-play RL training to match play (work in progress on upstream branch `matchplay`)
- Scale Super-Grandmaster ExIt cycles (2-ply / 3-ply cube / VR rollout banks distilled into `5L-wide` nets)
- Evaluate an optional unified-memory MLX GPU eval server for `5L-wide`/`1024`-wide 1-ply training inference

## Attribution

PureTD, its training pipeline, models, and paper were written by **Alexander Strehl** ([alexstrehl/puretd](https://github.com/alexstrehl/puretd)), with coding assistance from Claude (Anthropic). The Apple Silicon Rust analysis engine (`rust/`, `tools/export_bgnv_stdlib.py`, macOS Accelerate `bg_nply` support), Apple Silicon training stack (`rust/puretd-capi-neon`, `c_api/backend_cblas.c`, `threaded_collect.py`, `mlx_trainer.py`), and Grandmaster Control Room (`tools/training_dashboard.py`) in this fork are maintained by **Hendrik Reh**.

Inspired by and references:
- **Øystein Schønning-Johansen**: discussions, bugs found in the backgammon engine, and the conceptual fix treating cube actions as state transitions
- [jacobhilton/backgammon](https://github.com/jacobhilton/backgammon): 1-ply value iteration and OCaml implementation with experience replay
- [carsten-wenderdel/wildbg](https://github.com/carsten-wenderdel/wildbg): supervised-learning settings, topology, and discussions
- Gerry Tesauro's TD-Gammon and related work
- GNU Backgammon, in particular as the baseline to compare against
- The Janowski cube layer (`janowski.py`) implements R. Janowski, "Take-Points in Money Games" (1993), with GNU Backgammon 1.08 as the reference implementation

## License

MIT ([LICENSE](LICENSE)), except [third_party_opponents/gnubg/gnubg_bench/benchpool.patch](third_party_opponents/gnubg/gnubg_bench/benchpool.patch), which modifies GNU Backgammon and is GPL-3.0-or-later (see its header).

---

¹ GNU Backgammon 1.08.003 (neural-net weights `gnubg.wd`, md5 `14184acc9c60ef67be0fad88548fd51a`), played over its external-player socket as shipped: pruning nets on, Normal move filter (`gnubg-ext`), native money cube (Jacoby). Against unpruned gnubg 1-ply (`gnubg-ext-full`) the edge is +27.8 [+25.9, +29.6], statistically indistinguishable.
