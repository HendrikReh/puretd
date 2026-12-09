# Developer & Architecture Guide

This guide is for **engine developers and contributors** working on PureTD's Python training pipeline, C move engine & C API (`libpuretd`), Apple Silicon Rust analysis crates (`rust/`), or local Control Room web app.

> **Looking for another role?** See the [Documentation Hub](README.md) for [Getting Started](getting-started.md) (new users), [Training Guide](training-guide.md) (data scientists), [Testing & QA Guide](testing-guide.md) (testers), or [Integration & Embedding Guide](integration-guide.md) (app embedders).

## Table of Contents

1. [System Architecture](#1-system-architecture)
2. [Repository Layout](#2-repository-layout)
3. [Building Every Component](#3-building-every-component)
4. [Core Domain Invariants](#4-core-domain-invariants)
5. [Engineering Guardrails & Gotchas](#5-engineering-guardrails--gotchas)
6. [How to Extend PureTD](#6-how-to-extend-puretd)

---

## 1. System Architecture

PureTD combines three layers that share a single board representation (`points[0..23]`, `bar[2]`, `off[2]`, `turn`), a single perspective encoding (`196` / `200` features), and format-2 `BGNV` binary weights:

```mermaid
flowchart TD
    subgraph Train["Python Training & Orchestration"]
        TB["train_batch.py / train_prob5.py\ntools/distill.py / trainer.py"]
        TC["puretd/training/\nthreaded_collect.py · mlx_trainer.py\nvectorized_collect.py · row_transport.py"]
        DASH["tools/training_dashboard.py\ntools/dashboard/ (HTTP + SSE)"]
    end

    subgraph CAPI["C Engine & C API (ABI v7)"]
        CE["c_engine/bg_engine.c\nCompactBoard movegen + LUT/NEON encode"]
        CA["c_api/libpuretd_<backend>.so\n0/1-ply play, cube, VR, collectors\n(neon · cblas · simd · torch · ref)"]
    end

    subgraph Rust["Rust Analysis & ExIt Engine (Apple Silicon)"]
        SYS["puretd-sys\nC FFI + bearoff/Janowski\n(+ opt-in oracle feature)"]
        NN["puretd-nn\nBGNV v2 loader + 0-ULP sparse/dense NEON"]
        SRCH["puretd-search\n0–2 ply expectimax · 3-ply cube\nMatch play (MET+Janowski) · 14-core VR rollouts\nExIt label_bank.rs"]
        CNEON["puretd-capi-neon\nstaticlib -> libpuretd_neon.so"]
        PYO["puretd-py (localized PyO3)\npuretd_rs -> play_models / variance"]
    end

    TB --> TC
    DASH -. "launches & streams" .-> TB
    TC -->|"ctypes + mmap arenas"| CA
    CA --> CE
    CNEON -->|"links into neon backend"| CA
    CNEON --> NN
    SRCH --> NN
    SRCH --> SYS
    SYS --> CE
    PYO --> SRCH
```

### Platform Scope & Portability

- **Primary target (`HendrikReh/puretd`):** Apple Silicon macOS (`arm64`, tuned for M4 Pro: 10P + 4E cores, 16 MiB P-L2, 4 MiB E-L2, 64 GB unified memory) with Rust NEON (`puretd-nn` / `neon`), Apple Accelerate AMX/SME (`cblas`), in-process threaded C collection, and compiled MLX Metal GPU training (`--device mlx`).
- **Upstream compatibility:** Keep upstream Linux/x86-64 Python training, AVX2/AVX-512 `simd` C-API kernels, `PORTABLE=1` builds, and non-Rust `pytest` suites green. Keep `rust/puretd-py` excluded from `rust/Cargo.toml` workspace members and guard Python bindings with `pytest.importorskip("puretd_rs")`.

---

## 2. Repository Layout

### Core Python Engine & Training

| Path | Responsibility |
|---|---|
| `backgammon_engine.py`, `modes.py`, `encoding.py` | Pure-Python board state, move generation, game modes (`DMP`, `CubelessMoney`, `CubefulMoney`), and `perspective196` / `cubeful_perspective196` encoders |
| `model.py`, `agents.py`, `td_agent.py`, `prob_agent.py` | PyTorch `TDNetwork` / `ProbNetwork` architectures and reference Python agents |
| `janowski.py`, `janowski_agent.py`, `bearoff.py`, `bearoff_td.py` | Money Janowski cube conversion, exact 1-sided (15-checker) and 2-sided (8-checker) bearoff tables, and bearoff-routed agents |
| `train_batch.py`, `train_prob5.py`, `train_online.py`, `trainer.py` | Main batch TD(0) / 1-ply / fused `--cube-plies 1` trainers and online TD trainer |
| `puretd/training/` | Modular training helpers: `threaded_collect.py` (in-process thread pool + double-buffered `mmap` arenas), `mlx_trainer.py` (compiled K-step Metal super-steps), `vectorized_collect.py`, `gpu_eval_server.py`, `gpu_context.py`, `cuda_graph_step.py`, `row_transport.py`, `pool_guard.py`, `train_cli.py` |
| `play_models.py`, `stats.py` | Parallel head-to-head match runner, `.mat` export, and bootstrap statistics |
| `export_weights.py` | PyTorch-based `.pt` → `BGNV v2` binary weight exporter |

### C Engine & C API (`ABI v7`)

| Path | Responsibility |
|---|---|
| `c_engine/` | Fast C move generator (`bg_engine.c`, 32-byte `CompactBoard` + bitmask DFS, LUT+NEON `encode_state`) and 2-ply C reference (`bg_nply.c`, links Accelerate on macOS) |
| `c_inference/` | Minimal C weight loader and forward pass (`nn_eval.c/h`, `prob5` supported) |
| `c_api/` | `libpuretd_<backend>.so` (`puretd.h`, `puretd.c`, `puretd_collect.c`, `puretd_janowski.c`, `puretd_py.py`): 0/1-ply checker & cube play, VR dice luck, self-play collectors (`neon`, `cblas`, `simd`, `torch`, `ref`). See [c_api/README.md](https://github.com/HendrikReh/puretd/blob/main/c_api/README.md) |

### Rust Analysis & ExIt Engine (`rust/`)

| Path | Responsibility |
|---|---|
| `rust/puretd-sys/` | Zero-alloc C FFI bindings to `bg_engine.c`, bearoff/Janowski C core, and opt-in `oracle` Cargo feature linking `libpuretd` for parity tests |
| `rust/puretd-nn/` | Format-2 `BGNV` loader (tiled 4×4 NEON pack), 0-ULP batch-invariant sparse/dense NEON kernels (`MR=3` cube Layer-0 sharing, adaptive L2 chunks up to `1024`-wide), `EvalScratch`, integer `prob5` board sanity masking |
| `rust/puretd-search/` | Pure-Rust analysis engine split into `expectimax/` (0–2 ply `W`/`V` search, `Analysis3PlyCube`, transposition caches), `match_play/` (`prob5` + Kazaross-XG2 MET + recursive match Janowski), `bearoff/` (mmapped `BGBO v1` lookup), and `rollout/` (14-core lockstep micro-batched VR rollouts & `vr_match.rs`), plus examples (`build_bearoff`, `label_bank`, `bench_2ply`, `bench_rollout`, `bench_phase6_3ply`) |
| `rust/puretd-capi-neon/` | C-ABI `staticlib` bridging `puretd-nn` into `c_api/backend_neon.c` (`libpuretd_neon.so`) with process-wide `Arc<Model>` L2 sharing |
| `rust/puretd-py/` | Localized PyO3/maturin Python harness (`puretd_rs`), intentionally excluded from `rust/Cargo.toml` workspace members. See [rust/puretd-py/README.md](https://github.com/HendrikReh/puretd/blob/main/rust/puretd-py/README.md) |

### Tools, Control Room, Third-Party & Experiments

| Path | Responsibility |
|---|---|
| `tools/training_dashboard.py`, `tools/dashboard/` | Zero-dependency local Grandmaster Control Room web app (`server.py`, `registry.py`, `runner.py`, `advisor.py`, `static/`) |
| `tools/` | `export_bgnv_stdlib.py` (zero-torch exporter), `collect_positions.py`, `collect_siblings.py`, `distill.py`, `average_checkpoints.py`, `metrics_log.py`, `describe_model.py`, `analyze_xg_results.py`, `gpu_eval_server_validity.py` |
| `third_party_opponents/` | Opponent adapters for GNUbg 1.08.003 (`gnubg-ext`), HedgeHog, and Open Sage (`bgsage`). See [third_party_opponents/README.md](https://github.com/HendrikReh/puretd/blob/main/third_party_opponents/README.md) |
| `experiments/` | Head-to-head VR runner (`head_to_head/variance.py`, `run.py`), compute benchmarks (`benchmarks/`), retraining recipe (`retraining/`), Rust engine design spec (`rust_nply/PLAN.md`), capacity & Janowski studies |
| `best_models/` | Tracked curated `.pt` baseline checkpoints (`experimental/`, `history/`, `small_models/`) |
| `working_models/`, `models/`, `local-exports/`, `logs/`, `runs/` | Gitignored scratch checkpoints, exported `.bin`/bearoff files, and telemetry logs |

---

## 3. Building Every Component

### Apple Silicon (`macOS arm64`)

```bash
# Python venv (PyTorch + NumPy + MLX + pytest)
uv venv --python python3 .venv
uv pip install --python .venv/bin/python numpy pytest torch mlx

# C-API backends (explicit names fail loudly if any dependency is missing)
bash c_api/build.sh neon cblas ref

# Standalone C engine & 2-ply C reference (links Apple Accelerate)
bash c_engine/build_unix.sh
bash c_engine/build_nply.sh

# Export BGNV v2 binaries & build exact bearoff tables (~155 MB)
python3 tools/export_bgnv_stdlib.py --all
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example build_bearoff

# Build all Rust workspace crates + examples
cargo build --release --manifest-path rust/Cargo.toml --examples

# Optional: build localized PyO3 harness (puretd_rs) into active venv
(cd rust/puretd-py && maturin develop --release)
```

### Linux / x86-64 & Portable Builds

```bash
python3 -m venv .venv        # Python 3.10–3.13 for gnubg-nn compatibility
. .venv/bin/activate
pip install -r requirements.txt

bash c_api/build.sh ref simd torch     # x86-64 AVX2/AVX-512 + libtorch
PORTABLE=1 bash c_api/build.sh ref simd # omit native CPU tuning (-march/-mcpu=native)
bash c_engine/build_unix.sh
```

> **Git worktrees:** When working in a worktree, run every read, edit, build, and test inside the worktree path so `.so` libraries and `rust/target/` stay isolated from the main checkout.

---

## 4. Core Domain Invariants

Every C, Rust, and Python module must preserve these invariants:

1. **Ply numbering (GNUbg / Tesauro convention everywhere in PureTD):**
   - `0-ply` = direct neural-network evaluation
   - `1-ply` = one opponent dice expansion (21 unordered rolls)
   - `2-ply` = two rolls ahead
   - *(Note: XG and NeonGammon number these `+1` higher: PureTD `0-ply` = XG `1-ply`.)*
2. **Board & turn convention (`backgammon_engine.py`, `c_engine/bg_engine.h`):**
   - `points[0..23]`: `> 0` WHITE moving `24 → 1`, `< 0` BLACK moving `1 → 24`; `bar[2]`, `off[2]`, `turn` (`WHITE = 0`, `BLACK = 1`).
   - `.turn` is always the player to act next. `get_legal_plays` returns **turn-switched** successors, so at terminal states `.turn` is the **loser**.
   - Ties always break to the **first candidate** in `get_legal_plays` order.
3. **Encoding & NN output semantics (`encoding.py`, `model.py`):**
   - Boards are encoded from the **on-roll player's perspective** (`perspective196`: 98 self + 98 opponent, mirrored when BLACK is on roll; `cubeful_perspective196` appends `[centered, mine, theirs, is_cube_action]`).
   - Network outputs are in the on-roll player's view:
     - `probability`: sigmoid `P(win)` (DMP)
     - `equity`: linear money equity per unit of cube in `[-3, +3]`
     - `prob5`: 5 sigmoids `[P(win), P(wg), P(wbg), P(lg), P(lbg)]` with equity `2·P(win) + P(wg) + P(wbg) − P(lg) − P(lbg) − 1`
4. **Terminals before bearoff:** Always score terminal successors with exact payoffs (`1/2/3`, or `1` under centered-cube Jacoby; `1.0` for DMP) **before** checking bearoff short-circuits. Never short-circuit gammon-possible bearoffs above `d = 0`.
5. **Expectimax `W`/`V` split & 3-ply scope (`rust/puretd-search`):**
   - `W` = post-cube value (`is_cube_action = 0`); `V` = pre-cube value (`is_cube_action = can_offer`).
   - 3-ply is **cube-only** (`AnalysisPreset::Analysis3PlyCube`). 3-ply checker search failed the falsification gate and is deliberately excluded.

---

## 5. Engineering Guardrails & Gotchas

### Build & ABI Rules

- **C-API ABI v7 (3-file lockstep):** Whenever you change any public struct or function signature in `c_api/puretd.h`, bump `BGC_ABI_VERSION` in **all three** files simultaneously:
  1. `c_api/puretd.h` (`#define BGC_ABI_VERSION 7`)
  2. `c_api/puretd_py.py` (`ABI_VERSION = 7`)
  3. `rust/puretd-sys/src/ffi.rs` (`pub const BGC_ABI_VERSION: c_int = 7;`)
- **Atomic `.so` replacement:** Always link `.so` libraries to a temp filename and `mv`/`os.replace` into place so concurrent readers and macOS code-signature inode caches stay valid (overwriting an `.so` in place causes silent `SIGKILL` / exit 137 on macOS).
- **Keep `-ffast-math` OFF in all C builds:** Sigmoid `expf()` legitimately overflows to `+inf`, which `-ffinite-math-only` turns into `NaN`.
- **Keep `strip = "none"` in Rust release profiles:** Both `rust/Cargo.toml` and `rust/puretd-py/Cargo.toml` must keep `strip = "none"` (stripping breaks proc-macro loading on macOS with Rust 1.94.1+; `lto = "fat"` is safe).
- **Use `-mcpu=native` on Darwin arm64:** Apple Clang maps `-march=native` to `apple-m1`; always use `-mcpu=native` on Darwin arm64 (guarded by `PORTABLE=1`).

### Determinism, Concurrency & Apple Silicon Memory Budgets

- **0-ULP Rust determinism:** Default `puretd-nn` kernels are strictly row-exact (Layer-0 pre-activations are shared only across same-board cube columns `196..199`, never across parent/child boards). Roll expectations sum in fixed `0..21` `f64` order, and rollouts / `play_batch_vr` reduce in ascending trial/pair index order so 1-thread and multi-thread runs match to **0 ULP**.
- **C engine thread confinement & stack size:** Keep each `bgc_engine` confined to a single thread. `get_legal_plays` uses ~0.5 MB of stack, so worker threads must have `>= 1 MB` stack (`puretd/training/threaded_collect.py` sets `threading.stack_size(2 * 1024 * 1024)`). Always use thread-safe `get_legal_plays` (never `get_legal_plays_encoded_21` in multi-threaded code).
- **Accelerate / BLAS thread pinning:** Both `numpy` and `torch` link Apple Accelerate on macOS. Always pin `VECLIB_MAXIMUM_THREADS=1` alongside `OMP_NUM_THREADS=1` in multi-worker Python code.
- **M4 Pro L2 sizing (16 MiB P-L2, 4 MiB E-L2):**
  - `neon` models `<= 2.5 MB` (`4L`): up to `14` workers (`10P + 4E`).
  - Wide models `> 3 MB` (`5L-wide`/`1024`) or `cblas`: prefer `9–10` P-cores to keep weights inside the 16 MiB P-cluster L2 and avoid E-cluster thrash or Metal/SME contention.
  - Background dashboard `auto_eval` runs at `QOS_CLASS_UTILITY` with `<= 4` workers.
- **Import-time `torch` grad side effect:** `experiments/benchmarks/bench_common.py` (and `c_api/bench_forward.py`) calls `torch.set_grad_enabled(False)` at module import time. Always import it lazily inside a function or subprocess, and restore `torch.is_grad_enabled()` in tests.
- **Checkpoint immutability:** Trainers and `average_checkpoints.py` refuse to overwrite an existing `.pt` path (appending a unique suffix instead). Never silently clobber checkpoints.

---

## 6. How to Extend PureTD

| Task | Where to Start | Required Verification |
|---|---|---|
| **Add or edit a C-API function / collector option** | `c_api/puretd.h`, `puretd.c` / `puretd_collect.c`, `puretd_py.py`, `rust/puretd-sys/src/ffi.rs` (bump ABI version if public struct/signature changes) | `bash c_api/build.sh neon cblas ref` + `pytest tests/test_c_api.py tests/test_c_collect.py tests/test_tier_b_capi.py` + `cargo test --release --manifest-path rust/Cargo.toml` |
| **Add a base feature encoder** | `encoding.py` + one row in `BGC_BASES` (`c_api/puretd.c`) with bit-exact C encode function; `cubeful_<name>` follows automatically | `tests/test_c_api_encoder.py` + `tests/test_c_collect.py` |
| **Modify Rust search, match play, or rollouts** | `rust/puretd-search/src/{expectimax,match_play,bearoff,rollout}/` + [experiments/rust_nply/PLAN.md](https://github.com/HendrikReh/puretd/blob/main/experiments/rust_nply/PLAN.md) | `cargo test --release --manifest-path rust/Cargo.toml` + `tests/test_rust_py.py` |
| **Modify MLX trainer or threaded collector** | `puretd/training/{mlx_trainer,threaded_collect}.py`, `train_batch.py`, `train_prob5.py`, `tools/distill.py` | `pytest tests/test_apple_silicon_pipeline.py tests/test_tier_a_mlx.py tests/test_tier_a_collector.py tests/test_perf_mlx_fixes.py` |
| **Extend Control Room dashboard** | `tools/dashboard/{registry,runner,advisor,server}.py` and `tools/dashboard/static/` | `pytest tests/test_training_dashboard.py` |
| **Update docs or publish the handbook** | Keep `README.md` 9-column model table intact (`tools/dashboard/registry.py` parses it) and use GitHub URLs for files outside `docs/` | `pytest tests/test_readme_markdown.py` + `bash tools/publish_docs.sh --dry-run` (or `bash tools/publish_docs.sh` to publish to GitHub Pages) |

---

**Next:** Verify your changes using the **[Testing & QA Guide](testing-guide.md)**, or dive into the low-level specs in **[c_api/README.md](https://github.com/HendrikReh/puretd/blob/main/c_api/README.md)** and **[experiments/rust_nply/PLAN.md](https://github.com/HendrikReh/puretd/blob/main/experiments/rust_nply/PLAN.md)**.
