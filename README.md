<a id="puretd-self-play-reinforcement-learning-for-backgammon"></a>

# ![PureTD: Self-Play Reinforcement Learning for Backgammon](docs/assets/puretd-banner.svg)

[![Paper: arXiv:2608.15146](https://img.shields.io/badge/paper-arXiv%3A2608.15146-B31B1B)](https://arxiv.org/abs/2608.15146)
[![Handbook: GitHub Pages](https://img.shields.io/badge/handbook-GitHub%20Pages-3F51B5?logo=githubpages&logoColor=white)](https://hendrikreh.github.io/puretd/)
[![Upstream: alexstrehl/puretd](https://img.shields.io/badge/upstream-alexstrehl%2Fpuretd-181717?logo=github)](https://github.com/alexstrehl/puretd)
[![Rust Engine: Apple Silicon](https://img.shields.io/badge/Rust%20engine-Apple%20Silicon%20%28arm64%29-000000?logo=apple&logoColor=white)](docs/integration-guide.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

PureTD is an open-source backgammon AI trained entirely through self-play [reinforcement learning](https://en.wikipedia.org/wiki/Reinforcement_learning) over Tesauro's 196-feature encoding ([TD-Gammon](https://en.wikipedia.org/wiki/TD-Gammon)). It combines sampled TD(0) backups, exact 1-ply Bellman backups, and learned money-cube actions (offer double, take, drop) with no human games and no take-point formulas during training.

**Key results:** A 563k-parameter 4-layer network scores **+36.7 mEq/game** against gnubg 1-ply¹ (400k luck-adjusted games, 95% CI [+36.0, +37.5]) in cubeful money games and achieves an eXtreme Gammon (XG++) Performance Rating (PR) of **0.72** (95% CI [0.68, 0.76]) at 0-ply over 1,000 self-play games.

> **Apple Silicon fork (`HendrikReh/puretd`):** Extends [alexstrehl/puretd](https://github.com/alexstrehl/puretd) with an embeddable **Rust analysis engine** (`rust/` — 0–2 ply expectimax, cube-only 3-ply `Analysis3PlyCube`, full `prob5` + Kazaross-XG2 MET match play, 14-core truncated cubeful VR rollouts), a native **Apple Silicon training & ExIt stack** (0-ULP `neon` + Accelerate AMX `cblas` ABI v7 backends, fused `--cube-plies 1`, in-process threaded collection, compiled MLX Metal GPU training, 14-core Rust `label_bank`), and the local **[Grandmaster Control Room](docs/dashboard.md)** web app. All upstream Python training scripts, C APIs, models, and paper reproductions remain intact.

---

## Start Here — Documentation by Role

Jump straight to the guide built for your workflow — browse the online **[PureTD Handbook](https://hendrikreh.github.io/puretd/)** or the in-repo **[Documentation Hub](docs/README.md)**:

| If you are a… | Start with | Also useful |
|---|---|---|
| **New User** setting up PureTD | **[Getting Started](docs/getting-started.md)** | [Control Room Web App](docs/dashboard.md) |
| **Data Scientist / ML Researcher** training or distilling models | **[NeonGammonSuite roadmap](experiments/suite/README.md)** · **[Training Guide](docs/training-guide.md)** | [Control Room](docs/dashboard.md) · [Paper Experiments](EXPERIMENTS.md) · [4L Retraining Recipe](experiments/retraining/README.md) |
| **Tester / QA & Benchmark Engineer** verifying parity or strength | **[Testing, Parity & QA Guide](docs/testing-guide.md)** · **[Evaluation & Promotion Gates](docs/evaluation-and-gates.md)** | [H2H & VR Methodology](experiments/head_to_head/README.md) · [Third-Party Opponents](third_party_opponents/README.md) |
| **Developer / Contributor** working on Python, C, or Rust code | **[Developer & Architecture Guide](docs/developer-guide.md)** | [C API Reference](c_api/README.md) · [Rust Engine Plan](experiments/rust_nply/PLAN.md) · [Changelog](CHANGELOG.md) |
| **App Integrator / Embedder** shipping PureTD in an app (e.g. NeonDojo) | **[Integration & Embedding Guide](docs/integration-guide.md)** | [PyO3 Harness (`puretd_rs`)](rust/puretd-py/README.md) · [C API Reference](c_api/README.md) |

---

## Current Models and Results

| Model | Type | Output | Architecture | Params | vs gnubg 0-ply | XG++ PR (0-ply) | md5 | File |
|-------|------|--------|-------------|--------|----------------|-----------------|-----|------|
| Best 4L cubeful | cubeful-money | equity | [512,512,256,256] | 563k | **+94.1 mEq/game** [+93.3, +94.9] | **0.72** [0.68, 0.76] | `4e25e4f7` | `best_models/cubeful_money_512_512_256_256.pt` |
| Wide 5L cubeful | cubeful-money | equity | [768,768,256,256,256] | 1,074k | **+106.8 mEq/game** [+105.5, +108.0] | — | `16039ea7` | `best_models/experimental/cubeful_money_768_768_256_256_256.pt` |
| 5L-Wide cubeful | cubeful-money | equity | [768,768,512,256,256] | 1,336k | **+107.5 mEq/game** [+105.4, +109.6]² | — | `20510cbd` | `best_models/experimental/cubeful_money_768_768_512_256_256.pt` |
| Best 3L cubeful | cubeful-money | equity | [512,512,256] | 497k | **+54.1 mEq/game** [+53.0, +55.3] | — | `799f8c75` | `best_models/cubeful_money_512_512_256.pt` |
| 4L cubeless prob5 | cubeless-money | prob5 | [512,512,256,256] | 562k | **+48.5 mEq/game** [+48.1, +48.8] | — | `88b03c1c` | `best_models/cubeless_prob5_512_512_256_256.pt` |
| Wide 5L cubeless prob5 | cubeless-money | prob5 | [768,768,256,256,256] | 1,072k | **+55.6 mEq/game** [+55.1, +56.1] | — | `b8d4306c` | `best_models/experimental/cubeless_prob5_768_768_256_256_256.pt` |
| 5L-Wide cubeless prob5 | cubeless-money | prob5 | [768,768,512,256,256] | 1,334k | **+54.9 mEq/game** [+53.9, +55.8]³ | — | `3084f468` | `best_models/experimental/cubeless_prob5_768_768_512_256_256.pt` |

*"vs gnubg 0-ply": 200k games (100k paired-dice pairs) per row (4L cubeful and 4L prob5: 400k games), scored with the luck-adjusted estimator ([variance.py](experiments/head_to_head/variance.py), beta 1, luck reference the former 4L net of the same family, `6afda0f8` or `ac95a983`), 95% CIs over pairs. Cubeful rows are capped at ±128 (no game exceeded the cap) and use Jacoby. All rows play the real gnubg 1.08.003 binary over its external-player socket. XG++ PR is the eXtreme Gammon (XG++) Performance Rating, lower is better, measured at 0-ply on 1,000 self-play games with bootstrap 95% CIs. Pooled outputs: [results/gnubg_vr_20261105/](experiments/head_to_head/results/gnubg_vr_20261105/).*

*² `20510cbd` (`[768,768,512,256,256]`, Net2WiderNet from `16039ea7` + 4.0M 1-ply episodes + tail-5 float64 SWA on M4 Pro): **+107.52 mEq** [+105.44, +109.60] vs `gnubg-ext` 0-ply (50k games, Rust VR, luck reference `16039ea7`), **+0.49 mEq** [+0.08, +0.90] vs `16039ea7` at 0-ply (250k games pooled across two independent seeds: 100k-pair Tier-3 **+0.46 mEq** [+0.01, +0.92] and 25k-pair Tier-2 +0.61 mEq [-0.32, +1.55]), and **+0.63 mEq** [-2.24, +3.49] vs `16039ea7` at 2-ply (2k games, Rust VR).*

*³ `3084f468` (`[768,768,512,256,256]`, Net2WiderNet from `b8d4306c` + 3.5M 1-ply episodes + 500k low-LR tail + tail-5 float64 SWA on M4 Pro): **+54.85 mEq** [+53.87, +55.84] vs `gnubg-ext` 0-ply (50k games, Rust VR, luck reference `88b03c1c`), **+0.36 mEq** [+0.17, +0.56] vs `b8d4306c` at 0-ply (250k games pooled across two independent seeds: 100k-pair Tier-3 **+0.29 mEq** [+0.07, +0.50] and 25k-pair Tier-2 **+0.67 mEq** [+0.25, +1.10]), and **-0.04 mEq** [-0.75, +0.66] vs `b8d4306c` at 2-ply (6k games pooled across 3k pairs, Rust VR).*

`best_models/experimental/` holds larger cubeful and `prob5` checkpoints that evaluate stronger at higher compute cost; see [best_models/experimental/README.md](best_models/experimental/README.md).

---

## Quick Start

### Apple Silicon (`macOS arm64` — Recommended)

Requires Xcode Command Line Tools (`xcode-select --install`), Rust (`cargo`), and `uv` (`brew install uv`) or Python 3.10–3.14. See **[Getting Started](docs/getting-started.md)** for a full walkthrough.

```bash
# 1. Create venv and build native NEON + Accelerate C-API backends (ABI v7)
uv venv --python python3 .venv
uv pip install --python .venv/bin/python numpy pytest torch mlx
bash c_api/build.sh neon cblas ref

# 2. Export BGNV v2 weights (zero PyTorch) & build exact bearoff tables (~1.5 s)
python3 tools/export_bgnv_stdlib.py --all
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example build_bearoff

# 3. Smoke-test play (500 paired-dice self-play games) or launch the Control Room web app
.venv/bin/python play_models.py --game-mode cubeful-money --jacoby --paired-dice \
  --model1 best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --model2 best_models/cubeful_money_512_512_256_256.pt --games 500 --workers 14

.venv/bin/python tools/training_dashboard.py --host 127.0.0.1 --port 8765 --open
```

### Linux / x86-64 / CUDA (Upstream Path)

```bash
python3 -m venv .venv        # Python 3.10–3.13 (required for gnubg-nn wheels)
. .venv/bin/activate
pip install -r requirements.txt

# Evaluate the best 4L cubeful model against GNU Backgammon 1.08 (cubeful money, Jacoby)
python play_models.py --model1 best_models/cubeful_money_512_512_256_256.pt \
  --model2 gnubg-ext --plies 0 --games 1000 --game-mode cubeful-money --jacoby
```

> **Quick verification:** Run `.venv/bin/pytest` (Python default tier) and `cargo test --release --manifest-path rust/Cargo.toml` (Rust engine & parity suite). See **[Testing, Parity & QA Guide](docs/testing-guide.md)** for full and targeted test tiers.

---

## NeonGammonSuite training

PureTD maintains the [shared roadmap and experiment register](experiments/suite/README.md). Start there before scheduling a run. PureTD trains separate Prob5 and cubeful money networks. [NeonGammon](https://github.com/HendrikReh/neongammon) supplies the Stage 11R reference and specialists. [NeonDojo](https://github.com/HendrikReh/neondojo) validates routing, search, scoring and releases.

On the shared Mac, check `python3 tools/suite_queue.py status` and [reserve one heavy job](experiments/suite/README.md#reserve-the-mac) across all three repositories, including dashboard jobs. Record the report and decision before handing off. A successful training run produces a candidate for [independent evaluation](docs/evaluation-and-gates.md).

## PureTD in NeonDojo and NeonGammon Stage 12

[NeonDojo](https://github.com/HendrikReh/neondojo) uses PureTD in two ways. Selecting **PureTD** runs its Rust search and rollouts. Selecting **NeonGammon** uses Stage 11R by default. Its [experimental Stage 12 evaluator](https://github.com/HendrikReh/neondojo/blob/main/docs/neongammon-native.md#experimental-stage-12) reuses PureTD’s 5L-Wide Prob5 and cubeful money networks and the two-sided bearoff table. NeonGammon retains its Snake specialist, checker search through 4-ply, cube rules, rollouts and difficulty presets.

Use PureTD’s [training pipeline](docs/training-guide.md) for new Stage 12 networks. To reproduce the pinned exports from the PureTD repository root, use the [revision selected by NeonDojo](https://github.com/HendrikReh/neondojo/blob/main/tools/puretd/revision). The following commands place both networks, the table and the license in one directory for packaging. The Quick Start’s `--all` export puts both networks under `local-exports/experimental/`.

```sh
out=local-exports/stage12
python3 tools/export_bgnv_stdlib.py best_models/experimental/cubeless_prob5_768_768_512_256_256.pt --out-dir "$out"
python3 tools/export_bgnv_stdlib.py best_models/experimental/cubeful_money_768_768_512_256_256.pt --out-dir "$out"
cargo run --locked --release --manifest-path rust/Cargo.toml -p puretd-search --example build_bearoff -- "$out/bg_bearoff_c.bin"
cp LICENSE "$out/"
```

Check the four files against [NeonDojo’s SHA-256 manifest](https://github.com/HendrikReh/neondojo/blob/main/tools/puretd/assets.sha256). Set `NEONDOJO_PURETD_HOME` to the absolute path of this directory when building NeonDojo. Stage 12 also needs the NeonGammon 5.0.0 assets.

The [Stage 12 target](https://github.com/HendrikReh/neondojo/blob/main/docs/neongammon-native.md#reproduce-the-stage-12-comparison) is **0.6–0.8 PR** on independent raw checker decisions. That is PureTD **0-ply** and NeonDojo **1-ply**. The 4L cubeful XG++ result above uses a different model and protocol.

The [Stage 12.2 contact experiment](experiments/grandmaster/STAGE122.md) trains a separate candidate for five frequent contact categories. It uses a development split from NeonDojo and keeps the independent test games outside the trainer. The [Stage 12.3 priming specialist](experiments/grandmaster/STAGE122.md#stage-123-priming-specialist) uses a separate schedule for priming against an attacking opponent. [Stage 12.4](experiments/grandmaster/STAGE124.md) distils move rankings and next-roller probabilities across all 16 ordinary contact categories using MLX. [Stage 12.5](experiments/grandmaster/STAGE125.md) tests targeted retraining from the sealed Stage 12.4 checkpoint.

## Capabilities at a Glance

### 1. Rust Analysis Engine (`rust/`) — Apple Silicon
An embeddable, **0-ULP deterministic** engine (`puretd-sys`, `puretd-nn`, `puretd-search`, `puretd-capi-neon`, plus optional PyO3 `puretd-py`) designed for desktop study apps such as [NeonDojo](https://github.com/HendrikReh/neondojo). Ply numbering follows gnubg (`0-ply` = static NN, `2-ply` = 2 rolls ahead).
- **Expectimax + Cube-Only 3-Ply:** Bit-exact 0–2 ply across `PROB`, `EQUITY`, `CUBEFUL`, `PROB5`, and `PROB5JAN`, plus `AnalysisPreset::Analysis3PlyCube` for deeper money and match cube decisions.
- **First-Class Match Play:** `prob5` + built-in 25×25 Kazaross-XG2 MET + recursive match Janowski (Crawford, post-Crawford, arbitrary scores up to 25-away) and mmapped `BGBO v1` bearoff tables.
- **14-Core Truncated Cubeful VR Rollouts:** Stratified `36×36` openings, common random dice, 1-ply luck control variate (`87×–319×` VR), streaming progress, and `< 5 ms` `CancelToken` abort.

| Rust Engine Workload (Mac mini M4 Pro, 4L model) | Latency / Throughput |
|---|---:|
| `puretd-nn` sparse NEON forward (`expand21`, 4L cubeful) | `2.78 µs/row` (1P) · `3.34M rows/s` (10P) |
| `analysis-2ply` moves (cubeless / `prob5` / Janowski · cubeful, 10P) | `35.5–46.1 ms` · `94.4 ms` |
| `analysis-2ply` cube (money Janowski · cubeful, 10P) | `10.8 ms` · `25.0 ms` |
| `analysis-2ply` match play (moves · cube, 10P) | `53.3 ms` · `9.5 ms` |
| VR rollouts, 5 candidates (`rollout-fast` / `std` / `deep`, 14 cores) | `1.61–1.89 s` / `12.78–14.01 s` / `16.50–17.36 s` |

See **[Integration & Embedding Guide](docs/integration-guide.md)** and **[experiments/rust_nply/PLAN.md](experiments/rust_nply/PLAN.md)** for APIs and benchmarks.

### 2. Apple Silicon Training & ExIt Stack
Tuned for unified memory and heterogeneous M4 Pro cores (`10P + 4E`, 16 MiB P-L2):
- **ABI v7 C-API Backends (`neon` & Accelerate `cblas`):** 41×–74× faster 0-ULP NEON self-play (`neon`, default) and L2-tuned Apple Accelerate AMX/SME (`cblas`, great for wide `768`/`1024` batches), with zero-disk O(1) `reload_version`, Layer-0 cube sharing (`bgc_backend_forward_cubeful2`), and fused on-policy **`--cube-plies 1`** 1-ply cube Bellman targets.
- **Threaded C Collector + Compiled MLX Metal GPU Master:** In-process thread pool + double-buffered `mmap` arenas (`puretd/training/threaded_collect.py`) pipelined with compiled K-step Metal super-steps (`puretd/training/mlx_trainer.py`, `--device mlx`), plus bulletproof `SIGINT`/`SIGTERM` `--auto-resume` and float64 SWA checkpoint averaging.
- **14-Core Rust Expert Iteration (`label_bank.rs`) + MLX Distillation (`tools/distill.py`):** Mines broad 2-ply / 3-ply-cube + hard VR-rollout position banks and distills them into fast 4L or flagship `5L-wide` networks in under a minute.

| Training Workload (M4 Pro, `--pipeline-collect`, `batch_size=256`) | Steady Throughput | Master Train / Round |
|---|---:|---:|
| 4L cubeful 0-ply (`[512,512,256,256]`, `4,000 eps/round`) | **~4,545 ep/s** | `0.74 s` (`--device mlx`) |
| 4L `prob5` 0-ply (`[512,512,256,256]`, `4,000 eps/round`) | **~2,300–3,000 ep/s** | `1.24 s` (`--device mlx`) / `1.73 s` (`cpu`) |
| 4L cubeful 1-ply (`[512,512,256,256]`, `400–4,000 eps/round`) | **~183–240 ep/s** | `0.07–0.74 s` (`--device mlx`) |
| 5L wide 0-ply (`[768,768,256,256,256]`) | **5.6× faster train step** vs CPU | `2.49 s` (`mlx`) vs `13.95 s` (`cpu`) |

See **[Training Guide](docs/training-guide.md)** and **[Grandmaster Roadmap](docs/grandmaster-roadmap.md)** for full CLI flags, safe LRs, and 4-phase recipes.

### 3. Grandmaster Control Room (Local Web App)
Zero-dependency browser dashboard (`tools/training_dashboard.py`) for live SSE telemetry, interactive 12-stage pipeline DAG tracking, CPU/GPU concurrent job scheduling, model Pareto comparison, Steering Advisor diagnostics, and one-click Save & Pause / Resume. See **[docs/dashboard.md](docs/dashboard.md)**.

![PureTD Grandmaster Control Room](docs/assets/dashboard-command-center.png)

---

## How It Works & Key Findings

PureTD trains ReLU MLPs (`196` perspective features; `+4` cube inputs for cubeful money) via batch self-play temporal-difference learning (`DMP → cubeless money → cubeful money / prob5 → 1-ply / ExIt`):

- **Sampled vs. Exact Bellman Backups:** Standard 0-ply TD(0) (`target = 1 − V(next_state)`) hits a dice-variance loss floor around `~0.004`, building a strong base quickly; 1-ply exact backups (`target = E_dice[max_move(1 − V(next))]`) average over all 21 rolls, dropping the loss floor to `~0.0001` for fine positional learning.
- **Cube Actions Learned by RL:** Treating offer double / take / drop as ordinary state-action transitions lets cubeful money models learn strong doubling strategy directly from self-play with no take-point formulas (with optional `--cube-plies 1` fused 1-ply cube backups or Rust ExIt 2-ply/3-ply-cube targets).
- **Progressive Expansion & Transfer:** Net2Net width/depth expansion (`--expand`, `--expand-depth`) and cross-task warm starts (`--warm-start-equity`, `--warm-start-cubeful` with `--warmup-cycles 20`) outperform training large networks from scratch.
- **Features Are Not the Bottleneck:** Extra handcrafted features (pip counts, phase gating, gnubg's 25 contact features) gave zero accuracy gain over `perspective196`.

Paper tables mapped to exact scripts and results: **[EXPERIMENTS.md](EXPERIMENTS.md)**.

---

## Project Map

| Area | Path | Summary |
|---|---|---|
| **Documentation Hub** | `docs/` | Persona-targeted guides ([Index](docs/README.md), [Getting Started](docs/getting-started.md), [Training](docs/training-guide.md), [Roadmap](docs/grandmaster-roadmap.md), [Control Room](docs/dashboard.md), [Testing](docs/testing-guide.md), [Evaluation](docs/evaluation-and-gates.md), [Developer](docs/developer-guide.md), [Integration](docs/integration-guide.md)) |
| **Core Python & Training** | `train_batch.py`, `train_prob5.py`, `puretd/training/` | Batch TD(0)/1-ply/`--cube-plies 1` trainers, threaded C collector, MLX Metal GPU trainer, CUDA vectorized collector |
| **Play & Evaluation** | `play_models.py`, `experiments/head_to_head/` | Parallel H2H runner, `.mat` export, and luck-adjusted VR evaluator (`variance.py`) |
| **Tools & Control Room** | `tools/`, `tools/dashboard/` | Local Control Room web app, zero-torch `BGNV v2` exporter, MLX distillation, SWA averaging, checkpoint inspection |
| **C Engine & C API** | `c_engine/`, `c_api/`, `c_inference/` | Fast C movegen (`CompactBoard` + LUT/NEON encode) and `libpuretd` ABI v7 (`neon`, `cblas`, `simd`, `torch`, `ref`) |
| **Rust Analysis Engine** | `rust/` | Workspace crates (`puretd-sys`, `puretd-nn`, `puretd-search`, `puretd-capi-neon`) + localized PyO3 harness (`rust/puretd-py/`) |
| **Models & Benchmarks** | `best_models/`, `experiments/`, `third_party_opponents/` | Curated `.pt` baselines, retraining & benchmark studies, and GNUbg / HedgeHog / Open Sage adapters |
| **Tests & History** | `tests/`, `CHANGELOG.md`, `AGENTS.md` | Fast/slow pytest regression suites, release changelog, and agent repo rules |

See **[Developer & Architecture Guide](docs/developer-guide.md#2-repository-layout)** for the full file-by-file breakdown.

---

## Roadmap Highlights

Follow the [suite priorities](experiments/suite/README.md#work-in-priority-order) when selecting from these longer-term research directions.

- Extend direct self-play RL training to match play (work in progress on upstream branch `matchplay`)
- Use the [Grandmaster pilot results](experiments/grandmaster/RESULTS.md) and [matched training protocol](experiments/grandmaster/README.md) to screen changes before scaling training
- Evaluate `--cube-plies 1` fused on-policy cube backups and optional unified-memory MLX GPU eval servers for `5L-wide` / `1024`-wide 1-ply inference

---

## Attribution

PureTD, its training pipeline, models, and paper were written by **Alexander Strehl** ([alexstrehl/puretd](https://github.com/alexstrehl/puretd)), with coding assistance from Claude (Anthropic). The Apple Silicon Rust analysis engine (`rust/`, `tools/export_bgnv_stdlib.py`, macOS Accelerate `bg_nply` support), Apple Silicon training stack (`rust/puretd-capi-neon`, `c_api/backend_cblas.c`, `threaded_collect.py`, `mlx_trainer.py`, fused `--cube-plies 1`), and Grandmaster Control Room (`tools/training_dashboard.py`) in this fork are maintained by **Hendrik Reh**.

Inspired by and references:
- **Øystein Schønning-Johansen**: discussions, bugs found in the backgammon engine, and the conceptual fix treating cube actions as state transitions
- [jacobhilton/backgammon](https://github.com/jacobhilton/backgammon): 1-ply value iteration and OCaml implementation with experience replay
- [carsten-wenderdel/wildbg](https://github.com/carsten-wenderdel/wildbg): supervised-learning settings, topology, and discussions
- Gerry Tesauro's TD-Gammon and related work, and Andrew Lin's self-play RL cube formulation ([IEEE](https://ieeexplore.ieee.org/document/9382451/))
- GNU Backgammon (baseline & reference for Janowski cube handling) and [BGBlitz](https://bgblitz.com/) ([technical presentation](https://bgblitz.com/download/blog/Aachen_BGBlitz.pdf))
- R. Janowski, "Take-Points in Money Games" (1993) (`janowski.py`)

## License

MIT ([LICENSE](LICENSE)), except [third_party_opponents/gnubg/gnubg_bench/benchpool.patch](third_party_opponents/gnubg/gnubg_bench/benchpool.patch), which modifies GNU Backgammon and is GPL-3.0-or-later (see its header).

---

¹ GNU Backgammon 1.08.003 (neural-net weights `gnubg.wd`, md5 `14184acc9c60ef67be0fad88548fd51a`), played over its external-player socket as shipped: pruning nets on, Normal move filter (`gnubg-ext`), native money cube (Jacoby). Against unpruned gnubg 1-ply (`gnubg-ext-full`) the edge is +27.8 [+25.9, +29.6], statistically indistinguishable.
