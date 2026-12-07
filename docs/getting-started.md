# Getting Started on Apple Silicon (macOS)

This guide gets PureTD installed, compiled, and running on an Apple Silicon Mac (M1/M2/M3/M4; timings assume a Mac mini M4 Pro with 10P + 4E cores and 64 GB RAM) in under 5 minutes.

## Table of Contents

1. [Prerequisites](#1-prerequisites)
2. [One-Time Environment Setup](#2-one-time-environment-setup)
3. [Your First 2-Minute Training Run](#3-your-first-2-minute-training-run)
4. [Reading the Training Output](#4-reading-the-training-output)
5. [Launching the Live Control Room Web App](#5-launching-the-live-control-room-web-app)
6. [Common Issues & Quick Fixes](#6-common-issues--quick-fixes)

---

## 1. Prerequisites

1. **Apple Silicon Mac (`arm64`)** running macOS.
2. **Xcode Command Line Tools** (`xcode-select --install`) for Clang.
3. **Rust toolchain** (`cargo` / `rustc` via [rustup.rs](https://rustup.rs/)).
4. **`uv`** (`brew install uv`) or Python `3.10–3.14`.

---

## 2. One-Time Environment Setup

Run these commands once from the repository root:

```bash
# 1. Create the Python virtual environment with PyTorch, NumPy, MLX, and pytest
uv venv --python python3 .venv
uv pip install --python .venv/bin/python numpy pytest torch mlx

# 2. Build the Apple Silicon NEON C-API collector (~15 s first time, <1 s incremental)
bash c_api/build.sh neon

# 3. Export curated checkpoints to BGNV v2 binaries (including experimental 5L teachers)
python3 tools/export_bgnv_stdlib.py --all

# 4. Build the exact 1-sided & 2-sided bearoff tables (~1.5 s on M4 Pro)
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example build_bearoff

# 5. Pre-compile the 14-core Rust ExIt labeler (needed for Phase 2/3)
cargo build --release --manifest-path rust/Cargo.toml -p puretd-search --example label_bank

# 6. Verify the Apple Silicon training pipeline & tooling
.venv/bin/pytest -v tests/test_apple_silicon_pipeline.py tests/test_gm_tooling.py
```

When the tests pass, your Mac has:
- **`neon` C-API collector** (`41×–74×` faster self-play collection than scalar C, auto-selected on `arm64`),
- **In-process 14-core dynamic-chunked threading** (`puretd/training/threaded_collect.py`, sharing one `Arc<Model>` in M4 Pro's 16 MB L2 cache),
- **Compiled MLX Metal GPU training** (`--device mlx`), and
- **Native Rust 2-ply / 3-ply-cube / 14-core VR rollout engine** (`rust/puretd-search`).

---

## 3. Your First 2-Minute Training Run

Before running multi-hour production jobs, train a tiny 1-layer `[80]` DMP network from random weights and watch it climb past 95% win rate against a random player in ~30 seconds:

```bash
mkdir -p working_models logs

BG_ROUND_TIMING=1 .venv/bin/python train_batch.py \
  --game-mode dmp \
  --hidden 80 \
  --num-episodes 100000 \
  --episodes-per-round 4000 \
  --batch-size 256 \
  --lr 1e-3 \
  --workers 14 \
  --device cpu \
  --pipeline-collect \
  --eval-vs-random 200 \
  --auto-resume \
  --save-every-minutes 15 \
  --metrics-log logs/first_dmp.jsonl \
  --save working_models/my_first_dmp.pt
```

> **Tip:** For tiny `[80]` networks, `--device cpu` (~0.18 s/round) beats GPU launch overhead. Switch to **`--device mlx`** for all 4-layer and 5-layer models (`5.6×` faster training steps on wide 5L nets).

Inspect the trained checkpoint:

```bash
.venv/bin/python tools/describe_model.py working_models/my_first_dmp.pt
```

---

## 4. Reading the Training Output

```text
Batch TD(0) | game=dmp | output=probability | hidden=[80] | opt=adam lr=0.001
Training for 100000 episodes (batch=256, ep/round=4000, epochs/round=1)...
C collection: ON (bgc_collect on neon aarch64 puretd-nn panel32 mr<=3, 14 threads, 0-ply targets, 0-ply play)
  pipelined collection: ON (round N+1 collects during round N's training step)
  MLX GPU master: ON (mx.compile, eval_every=16)   <-- shown when using --device mlx
Round    1/25 | episodes 4000/100000 | pool 298412 | recent batch loss 0.0184 | collect 1.42s train 0.21s
Round   25/25 | episodes 100000/100000 | pool 241880 | recent batch loss 0.0044 | collect 0.72s train 0.18s
```

| Field | What It Tells You |
|---|---|
| `neon aarch64 puretd-nn` | Fast Apple Silicon NEON collector is active. **Stop immediately** if you ever see `falling back to the Python collector`. |
| `pool 241880` | Total board states generated in the round (`~60` turns/game). Notice pool size shrinks early in training as the net learns to bear off cleanly. |
| `recent batch loss` | Average TD error. On **0-ply**, loss plateaus near `~0.004` (DMP) or `~0.01–0.05` (equity) because of dice luck. On **1-ply**, it drops `~40×` lower. `nan` means `--lr` is too high. |
| `collect Xs train Ys` | Printed when `BG_ROUND_TIMING=1`. Under `--pipeline-collect`, `collect 0.00s` means collection finished before GPU training (**GPU-bound**, normal for 0-ply); high `collect` time means **CPU NEON-bound** (normal for 1-ply). |
| `discarded N overlong episodes` | Games exceeding `1500` plies are dropped safely. Healthy models report `0`. |

---

## 5. Launching the Live Control Room Web App

Visualize your pipeline, live metrics, model Pareto frontier, and Steering Advisor in the browser:

```bash
.venv/bin/python tools/training_dashboard.py --host 127.0.0.1 --port 8765 --open
```

See the **[Grandmaster Control Room Guide](dashboard.md)** for a full walkthrough with screenshots.

---

## 6. Common Issues & Quick Fixes

| Symptom | Likely Cause | Fix |
|---|---|---|
| `recent batch loss nan` | `--lr` too high (especially on linear `equity` nets) | Resume from the last healthy checkpoint with lower `--lr` and `--grad-clip 1.0`. |
| `falling back to the Python collector` | `libpuretd_neon.so` missing, or used `--boltzmann-temp` / `--oneply-acting` | Rebuild via `bash c_api/build.sh neon`; avoid `--boltzmann-temp` and `--oneply-acting` in TD runs. |
| `--device mlx` Metal error | Running inside a headless SSH session or restricted sandbox | Run from a normal macOS Terminal session, or fall back to `--device cpu`. |
| Slow 5L 1-ply tail latency | M4 Pro E-cores stuck on large chunks at round end | Set `BG_COLLECT_CHUNK_EPS=4` (applied automatically by the Dashboard Composer). |
| `gnubg-ext` binary not found | GNUbg is missing from the executable search path or `GNUBG_CMD` points to a missing executable | Check `command -v gnubg`. Add the installation’s bin directory to `PATH` or set `GNUBG_CMD` to the executable’s absolute path. |
| `ERROR: --resume and --hidden` | `--resume` inherits the saved checkpoint's shape | Omit `--hidden` when resuming; use `--expand` or `--expand-depth` to grow the network. |

---

**Next:** Read the **[Training Guide](training-guide.md)** to master model types, learning rates, SWA, and seamless interruption/resume, or jump straight to the **[Grandmaster Roadmap](grandmaster-roadmap.md)**.
