# Integration & Embedding Guide

This guide is for **application developers and integrators** embedding PureTD into a native desktop study app (such as [NeonDojo](https://github.com/HendrikReh/neondojo)), a Python analysis tool, or a C/C++ program.

> **Looking to train or benchmark models instead?** See the [Training Guide](training-guide.md) or [Evaluation & Promotion Gates](evaluation-and-gates.md).

## Table of Contents

1. [Choosing an Integration Surface](#1-choosing-an-integration-surface)
2. [Preparing Runtime Assets (`BGNV v2` & Bearoff Tables)](#2-preparing-runtime-assets-bgnv-v2--bearoff-tables)
3. [Embedding in Rust (`puretd-search` + `puretd-nn`)](#3-embedding-in-rust-puretd-search--puretd-nn)
4. [Embedding in Python (`puretd_rs` vs `c_api.puretd_py`)](#4-embedding-in-python-puretd_rs-vs-c_apipuretd_py)
5. [Embedding in C (`libpuretd`, ABI v7)](#5-embedding-in-c-libpuretd-abi-v7)
6. [Presets, Threading & M4 Pro Latency Budgets](#6-presets-threading--m4-pro-latency-budgets)
7. [Deployment Checklist (e.g. NeonDojo)](#7-deployment-checklist-eg-neondojo)

---

## 1. Choosing an Integration Surface

| Consumer | Recommended Surface | Capabilities | Runtime Dependencies |
|---|---|---|---|
| **Native Rust desktop app** *(recommended)* | Cargo crates `puretd-search` + `puretd-nn` (`rust/`) | Full 0–2 ply expectimax, **cube-only 3-ply** (`Analysis3PlyCube`), **match play** (`prob5` + Kazaross-XG2 MET + Janowski), **14-core VR rollouts**, `CancelToken`, streaming progress, 0-ULP determinism | Zero Python, zero PyTorch — just `.bin` weights + `bg_bearoff_c.bin` |
| **Python analysis / 2-ply / match / rollouts** | `puretd_rs` (`RustAgent`, `RustEngine`) in `rust/puretd-py/` | Full Rust engine exposed to Python with GIL release, `Ctrl-C` cancellation, and auto `.pt → .bin` export | Python + NumPy (zero PyTorch required) |
| **Python 0/1-ply money play or collection** | `c_api/puretd_py.py` (`Engine`, `CAgent`) | 0/1-ply money/DMP/Prob5Jan, seeded self-play, `bgc_collect` | `libpuretd_neon.so` (arm64) or `libpuretd_simd.so` (x86-64) |
| **C / C++ host program** | `c_api/puretd.h` + `libpuretd_<backend>.so` | 0/1-ply checker & money cube, VR dice luck, self-play (`ABI v7`) | Shared library + `.bin` weights |

> **Ply Numbering Reminder:** PureTD APIs use **GNUbg / Tesauro numbering** (`0-ply` = raw NN evaluation, `1-ply` = 1 dice expansion, `2-ply` = 2 rolls ahead). If your UI displays **XG / NeonGammon numbering**, add `+1` at the presentation boundary (`PureTD 2-ply` → `XG 3-ply`).

---

## 2. Preparing Runtime Assets (`BGNV v2` & Bearoff Tables)

Native Rust and C consumers never load PyTorch `.pt` files directly; they load compact format-2 **`BGNV` (`.bin`)** weight files and an optional read-only mmapped **`BGBO v1` bearoff database** (`bg_bearoff_c.bin`, ~155 MB).

### Export Weights (Zero PyTorch Required)

```bash
# Export the 7 top-level production checkpoints to local-exports/*.bin
python3 tools/export_bgnv_stdlib.py

# Export all curated checkpoints including experimental 5L models
python3 tools/export_bgnv_stdlib.py --all

# Export a single custom checkpoint
python3 tools/export_bgnv_stdlib.py working_models/my_model.pt local-exports/my_model.bin
```

### Build the Exact Bearoff Database (~1.5 s on M4 Pro)

```bash
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example build_bearoff
# Writes local-exports/bg_bearoff_c.bin (~155 MB: 1-sided 15-checker + 2-sided 8-checker)
```

### Model Selection for Production Apps

| Tier | Money Play (`cubeful`) | Match Play (`prob5` + MET + Janowski) | Hot Weight Footprint | 2-Ply Latency (M4 Pro, 10P) |
|---|---|---|---|---|
| **Fast Tier (`4L`)** | `cubeful_money_512_512_256_256.bin` (`4e25e4f7`) | `cubeless_prob5_512_512_256_256.bin` (`88b03c1c`) | `2.25 MB` | `86–94 ms` cubeful · `53 ms` match moves · `9.5 ms` match cube |
| **Flagship Tier (`5L`)** | `experimental/cubeful_money_768_768_256_256_256.bin` (`16039ea7`) | `experimental/cubeless_prob5_768_768_256_256_256.bin` (`b8d4306c`) | `4.29 MB` | `192 ms` cubeful · `~75 ms` match moves |
| **Experimental (`5L-Wide`)** | `experimental/cubeful_money_768_768_512_256_256.bin` (`20510cbd`) | `experimental/cubeless_prob5_768_768_512_256_256.bin` (`3084f468`) | `5.34 MB` | `243 ms` cubeful (`125 ms` `play-2ply`, `1.50 s` `3ply-cube`, `3.90 s` `rollout-fast`) · `188 ms` match moves (`28 ms` match cube, `0.97 s` `3ply-cube`, `3.05 s` `rollout-fast`) |

Verified `BGNV v2` SHA-256 checksums for the `5L-Wide` bundle:

- `local-exports/experimental/cubeful_money_768_768_512_256_256.bin` (`5,344,368` bytes): `0fbf9b205301d7898b2a5af5a8b753334a933fbcd8ddb8fea49fec3cb69aa189`
- `local-exports/experimental/cubeless_prob5_768_768_512_256_256.bin` (`5,336,192` bytes): `8acaf7315f8a4640fbae74cd24380a123e13ae7cfd271c2458c0bf785fd9b37f`
- `local-exports/bg_bearoff_c.bin` (`155,050,458` bytes): `7cf0dce9bedfae022557a169ba52cecfcc183d8de671ad90f48c53845224c1f1`

---

## 3. Embedding in Rust (`puretd-search` + `puretd-nn`)

Add path (or git) dependencies on `puretd-search`, `puretd-nn`, and `puretd-sys` in your host crate's `Cargo.toml`.

### Money Play, 3-Ply Cube & Streaming Rollouts

```rust
use std::sync::Arc;
use puretd_search::{
    AnalysisPreset, BearoffStore, CancelToken, CubeOwner, CubeState, Engine,
    RolloutConfig, RolloutPreset,
};
use puretd_sys::board_initial;

// Load shared mmapped bearoff store once per process (~155 MB read-only mmap)
let bearoff = Arc::new(BearoffStore::open("local-exports/bg_bearoff_c.bin")?);

// Open a cubeful money engine (auto-uses P-core rayon pool + 32 MiB transposition cache)
let engine = Engine::open("local-exports/cubeful_money_512_512_256_256.bin")?
    .with_bearoff(bearoff.clone());

let board = board_initial();
let cube = CubeState { value: 1, owner: CubeOwner::Centered, jacoby: true };
let cancel = CancelToken::new();

// 1. Streaming 2-ply checker analysis (emits depth 1 preview, then depth 2)
let moves = engine.analyze_moves_streaming(
    &board, (3, 1), Some(cube), AnalysisPreset::Analysis2Ply, &cancel,
    |update| {
        // Push progressive depth updates to your UI
        let _ = (update.depth, update.moves.first());
    },
)?;

// 2. Cube-only 3-ply money cube decision (streaming + cancellable)
let cube_decision = engine.analyze_cube_streaming(
    &board, cube, AnalysisPreset::Analysis3PlyCube, &cancel,
    |_update| {},
)?;

// 3. 14-core truncated cubeful VR rollout over the top 5 candidates
let top_plays: Vec<_> = moves.iter().take(5).map(|m| m.play).collect();
let ro_cfg = RolloutConfig::from_preset(RolloutPreset::Std);
let rollout = engine.rollout_moves(
    &board, Some(cube), &top_plays, &ro_cfg, &cancel,
    |progress| {
        // Stream live completed_trials / ±SE updates; call cancel.cancel() to abort in <5 ms
        let _ = (progress.completed_trials, progress.target_trials);
    },
)?;
```

### Match Play (`prob5` + Kazaross-XG2 MET + Recursive Match Janowski)

```rust
use puretd_search::{
    AnalysisPreset, Engine, MatchContext, MatchCubeOwner,
};
use puretd_sys::board_initial;

// prob5 engine automatically carries the built-in 25x25 Kazaross-XG2 MET
let match_engine = Engine::open("local-exports/cubeless_prob5_512_512_256_256.bin")?
    .with_bearoff(bearoff);

let ctx = MatchContext {
    my_away: 5,
    opp_away: 3,
    cube_value: 2,
    cube_owner: MatchCubeOwner::Mine,
    crawford: false,
};

let match_moves = match_engine.analyze_match_moves(
    &board_initial(), (3, 1), ctx, AnalysisPreset::Analysis2Ply,
)?;
let match_cube = match_engine.analyze_match_cube(
    &board_initial(), ctx, AnalysisPreset::Analysis3PlyCube,
)?;
```

> **Lifecycle & Cancellation Notes:**
> - Share one `Arc<BearoffStore>` and one `Arc<Model>` across engines to avoid duplicating memory.
> - Trigger `cancel.cancel()` from your UI thread to abort 2-ply expectimax or 14-core rollouts in **`< 5 ms`**.
> - Ensure your host workspace Cargo profile keeps **`strip = "none"`** on macOS (see [Developer Guide](developer-guide.md#5-engineering-guardrails--gotchas)).

---

## 4. Embedding in Python (`puretd_rs` vs `c_api.puretd_py`)

### Full Analysis & Rollouts (`puretd_rs.RustAgent`)

Build the localized PyO3 package once (`(cd rust/puretd-py && maturin develop --release)` — works with or without PyTorch). Full API reference: [rust/puretd-py/README.md](https://github.com/HendrikReh/puretd/blob/main/rust/puretd-py/README.md).

```python
from backgammon_engine import BoardState
from modes import MatchState
from puretd_rs import RustAgent

with RustAgent(
    "best_models/cubeful_money_512_512_256_256.pt",
    plies=2,
    preset="analysis-2ply",
    cache_mb=32,
) as agent:
    state, ms = BoardState.initial(), MatchState()
    moves = agent.analyze_moves(state, (3, 1), ms, preset="analysis-2ply")
    cube = agent.analyze_cube(state, ms, preset="analysis-3ply-cube")
    ro = agent.rollout_moves(state, (3, 1), ms, top_k=5, preset="std")
```

### Lightweight 0/1-Ply C API (`c_api.puretd_py`)

For 0/1-ply money/DMP/Prob5Jan scripting without building PyO3:

```python
from backgammon_engine import BoardState
from modes import MatchState
from c_api.puretd_py import Engine

eng = Engine("best_models/cubeful_money_512_512_256_256.pt")  # auto-uses neon on arm64
idx, next_state, value = eng.best_move(BoardState.initial(), (6, 5), MatchState(), plies=1)
```

---

## 5. Embedding in C (`libpuretd`, ABI v7)

Link against `c_api/libpuretd_neon.so` (Apple Silicon) or `c_api/libpuretd_simd.so` (x86-64) and include `c_api/puretd.h`:

```c
#include "puretd.h"

char err[256];
bgc_engine *e = bgc_open_ex("local-exports/cubeful_money_512_512_256_256.bin", err, sizeof err);
/* One bgc_engine per thread; worker threads require >= 1 MB stack. */
/* Check bgc_abi_version() == BGC_ABI_VERSION (7) when loading dynamically. */
```

See [c_api/README.md](https://github.com/HendrikReh/puretd/blob/main/c_api/README.md) for the complete C API table, Prob5Jan setup, and `example_selfplay.c`.

---

## 6. Presets, Threading & M4 Pro Latency Budgets

### Analysis & Rollout Presets (`puretd-search`)

| Preset | Purpose | Measured M4 Pro Latency (4L) |
|---|---|---:|
| `AnalysisPreset::Analysis1Ply` | Instant 1-ply preview (`root: min 1, thresh 0.16`) | `< 5 ms` |
| `AnalysisPreset::Play2Ply` | Fast 2-ply play (`root: 1..5 / 0.12`, `L1: 1..2 / 0.06`) | `20–50 ms` |
| `AnalysisPreset::Analysis2Ply` | Default interactive 2-ply (`root: 2..8 / 0.16`, `L1: 1..3 / 0.08`) | `35–46 ms` (cubeless/p5/Jan) · `94 ms` (cubeful) · `53 ms` (match moves) · `9.5 ms` (match cube) |
| `AnalysisPreset::Analysis3PlyCube` | Cube-only 3-ply (money & match, leaf clamping on) | Interactive cube analysis |
| `RolloutPreset::Fast` | 1,296 full-game 0-ply stratified common-dice trials (14 cores) | `1.61–1.89 s` (5 candidates) |
| `RolloutPreset::Std` | 1,296 12-ply truncated 1-ply VR stratified trials (14 cores) | `12.78–14.01 s` (5 candidates) |
| `RolloutPreset::Deep` | 2,592 hybrid full-game + 6-ply 1-ply VR trials (14 cores) | `16.50–17.36 s` (5 candidates) |

### Recommended Threading & Cache Settings

| Scenario | Threads | Cache | Why |
|---|---|---|---|
| **Single-position interactive UI** | Default (`10` P-cores for expectimax; `14` all-core for rollouts) | `32 MiB` | Lowest single-position latency; keeps cache inside L2/SLC |
| **Background batch analysis (N concurrent workers)** | `workers = 10`, `threads = 1` per engine | `16 MiB` per engine | Prevents `10×10` thread oversubscription; bounds RAM |
| **C API (`libpuretd`) multi-threading** | 1 `bgc_engine` per thread, `>= 1 MB` stack | Shared L2 weights (`Arc<Model>` / `cblas_weights`) | Backends never spawn internal threads |

---

## 7. Deployment Checklist (e.g. NeonDojo)

Before shipping upgraded weights or a new PureTD crate version into a host application:

1. **Certify strength & latency:** Pass the Tier 2/3 gates in [Evaluation & Promotion Gates](evaluation-and-gates.md).
2. **Export `BGNV v2` weights:**
   ```bash
   python3 tools/export_bgnv_stdlib.py working_models/<winner>.pt local-exports/<winner>.bin
   ```
3. **Verify Rust parity & match play:**
   ```bash
   cargo test --release --manifest-path rust/Cargo.toml
   cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_2ply
   cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_rollout
   ```
4. **Package assets:** Copy the certified `.bin` files + `local-exports/bg_bearoff_c.bin` into the host app's data directory (e.g., NeonDojo's `local-data/puretd/`), and record SHA-256 digests if the host app verifies bundled weights.
5. **Confirm 4L vs 5L drop-in:** Upgraded `4L [512,512,256,256]` weights drop directly into `cubeful_money_512_512_256_256.bin` and `cubeless_prob5_512_512_256_256.bin`; adopting a `5L` / `5L-wide` model only requires updating the target filenames in the host adapter.
