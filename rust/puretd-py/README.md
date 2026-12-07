# `puretd-py` (`puretd_rs`)

Thin, localized PyO3/maturin dev and benchmarking harness exposing PureTD's Apple Silicon Rust analysis engine (`puretd-search` + `puretd-nn`) to Python (`play_models.py`, `experiments/head_to_head/variance.py`, and `pytest`).

> **Scope note:** The primary consumer of `puretd-search` and `puretd-nn` is native Rust (embedded directly as Cargo crates, e.g., in NeonDojo). `puretd-py` is kept localized under `rust/puretd-py/` and excluded from the core `rust/Cargo.toml` workspace members so pure-Rust builds and Linux x86\_64 `pytest` runs never require Python headers or PyO3.

---

## What It Provides

- **`RustEngine`** (`puretd_rs._puretd_rs`): Direct PyO3 bindings to `puretd_search::Engine`:
  - **Bit-exact 0-, 1-, and 2-ply expectimax** across `prob` (DMP), `equity` (cubeless money), `cubeful` (cubeful money), `prob5`, and `prob5jan` (money Janowski + bearoff).
  - **Match play** (`prob5` + built-in 25×25 Kazaross-XG2 MET + recursive match Janowski, Crawford and post-Crawford).
  - **14-core truncated cubeful VR rollouts** (money and match play, `36×36` stratification, common random dice, 1-ply luck control variate, streaming `on_progress` snapshots).
  - **`dice_values()`**: Single-expansion 21-roll money values for fast luck-adjusted variance reduction in `variance.py`.
  - **GIL-released execution & prompt cancellation**: Releases the Python GIL during all neural-net, search, and rollout work, re-acquires the GIL strictly on the calling thread for `on_depth` / `on_progress` callbacks, and polls `py.check_signals()` so `Ctrl-C` (`KeyboardInterrupt`) or callback exceptions cancel immediately via `CancelToken`.
  - **Process-shared `mmap` bearoff tables**: Multiple `RustEngine` instances in the same process share one read-only `mmap` of `bg_bearoff_c.bin`.
- **`RustAgent`** (`puretd_rs.RustAgent`): Drop-in `agents.Agent` subclass for `play_models.py`, `variance.py`, and `pytest`:
  - Accepts either format-2 BGNV `.bin` files **or** `.pt` PyTorch checkpoints directly—`.pt` checkpoints are exported once per process into a private `0700` temp directory via the zero-PyTorch `tools/export_bgnv_stdlib.py` exporter.
  - Implements `choose_checker_action`, `choose_next_state`, `choose_checker_action_cubeful`, `offer_double -> CubeOffer`, `respond_to_double(hint=...)`, `evaluate`, `evaluate_batch`, `value_prob5`, `value_oneply_checker`, `value_oneply_checker_cubeful`, `dice_values`, plus the full `analyze_*` and `rollout_*` methods.

---

## Installation & Build

`puretd-py` is localized under `rust/puretd-py/pyproject.toml` and builds into whichever Python virtual environment is active (no repo-wide `uv` or `pyproject.toml` migration).

### Option A: Build into an existing PureTD venv

```bash
source /path/to/your/venv/bin/activate
pip install "maturin>=1.7,<2.0"
cd rust/puretd-py
maturin develop --release
```

### Option B: Lightweight zero-PyTorch venv (Apple Silicon benchmarking)

Because `RustAgent` uses `tools/export_bgnv_stdlib.py` for `.pt` checkpoints, you can run `play_models.py --rust-api`, `variance.py --backend rust`, and `tests/test_rust_py.py` without installing PyTorch:

```bash
uv venv rust/puretd-py/.venv --python 3.12
uv pip install --python rust/puretd-py/.venv/bin/python maturin numpy pytest
source rust/puretd-py/.venv/bin/activate
cd rust/puretd-py
maturin develop --release
```

### Optional: Build exact bearoff tables (required for `janowski:` and `bo:` sides)

```bash
cd rust
cargo run --release -p puretd-search --example build_bearoff
# Writes local-exports/bg_bearoff_c.bin (~155 MB)
```

`RustAgent(..., bearoff=True)` (and `janowski=True` by default) automatically resolves `local-exports/bg_bearoff_c.bin` or `bearoff.c_table_path()`.

---

## Python API Quick Reference

### `RustAgent` (recommended for scripts, benchmarks, and `agents.Agent` callers)

```python
from backgammon_engine import BoardState
from modes import MatchState
from puretd_rs import RustAgent

# 2-ply cubeful money analysis (auto-exports .pt -> BGNV with zero torch)
with RustAgent(
    "best_models/cubeful_money_512_512_256_256.pt",
    plies=2,
    preset="analysis-2ply",
    cache_mb=32,
) as agent:
    state = BoardState.initial()
    ms = MatchState()

    # Streaming iterative deepening (1-ply -> 2-ply); Ctrl-C cancels promptly
    moves = agent.analyze_moves(
        state, (3, 1), ms,
        preset="analysis-2ply",
        on_depth=lambda u: print(f"depth {u['depth']}: best={u['moves'][0]['score']:+.4f}"),
    )
    cube = agent.analyze_cube(state, ms, preset="analysis-2ply")

    # 14-core truncated cubeful VR rollout over top 5 candidates
    ro = agent.rollout_moves(
        state, (3, 1), ms,
        top_k=5,
        preset="std",  # 1,296 trials, 12-ply truncation + 1-ply VR, 36x36 stratified
        on_progress=lambda p: print(f"{p['completed_trials']}/{p['target_trials']}"),
    )
    top = ro["candidates"][0]
    print(top["moves"], f"{top['stats']['mean']:+.4f} ± {top['stats']['std_err']:.4f}")
```

For three-ply money cube analysis, call
`agent.analyze_cube(state, ms, preset="analysis-3ply-cube")`. This preset applies
the benchmarked inner move filters and clamps cubeful network leaves at each
depth, including the previews delivered to `on_depth`.

### Match Play (`prob5` + Kazaross-XG2 MET + Janowski)

```python
from backgammon_engine import BoardState
from puretd_rs import RustAgent

ctx = dict(my_away=5, opp_away=3, cube_value=2, cube_owner="mine", crawford=False)
with RustAgent(
    "best_models/cubeless_prob5_512_512_256_256.pt",
    plies=2,
    preset="analysis-2ply",
    bearoff=True,
) as agent:
    moves = agent.analyze_match_moves(BoardState.initial(), (3, 1), ctx, preset="analysis-2ply")
    cube = agent.analyze_match_cube(BoardState.initial(), ctx, preset="analysis-2ply")
    ro = agent.rollout_match_moves(BoardState.initial(), (3, 1), ctx, top_k=3, preset="fast")
```

### Constructor & Preset Reference

| Parameter | Default | Meaning |
| --- | --- | --- |
| `model` | *(required)* | Path to format-2 BGNV `.bin` or PyTorch `.pt` checkpoint |
| `plies` | `0` | Default decision depth (`0`, `1`, or `2`) for `Agent` methods |
| `preset` | `None` | Fixed-depth search configuration: `"analysis-1ply"`, `"analysis-2ply"`, `"play-2ply"`, `"exact"`, `"analysis-3ply-cube"` |
| `twoply_k` | `None` | Fixed top-`k` non-terminal L1 filter (`MoveFilter::top_k(k)`), for `TDAgent`/`bg_nply` parity |
| `root_filter` | `None` | Root filter: `float` threshold, `(min_keep, max_keep, thresh)`, dict, or filter preset name |
| `level1_filter` | `None` | Level-1 (`d = 2`) filter: same formats as `root_filter` |
| `janowski` | `False` | Wrap a `prob5` net with the money Janowski cube layer (`prob5jan`) |
| `bearoff` | `None` (`True` if `janowski`) | `False`/`None` (off), `True` (auto-locate `bg_bearoff_c.bin`), or explicit `.bin` path |
| `bearoff_hazard` | `True` | Enable conditional-hazard DP (`TIER_HAZ`) for gammon-free races |
| `prob5_bearoff` | `False` | Route cubeless `prob5` `TIER_TS` positions to exact two-sided bearoff |
| `board_sanity` | `None` (`True` for `janowski`) | Apply GNUbg 1.08 impossible gammon/backgammon zeroing |
| `janowski_x` | `0.76` | Janowski cube-life index `x` |
| `clamp_cubeful_leaves` | `None` | Override the fixed-depth leaf clamp. Defaults to enabled for `"analysis-3ply-cube"` and disabled for other configurations |
| `threads` | `None` (P-core count) | Per-engine expectimax `rayon` thread count (`1` recommended inside worker pools) |
| `cache_mb` | `32` | Per-engine L2/SLC transposition cache budget in MiB (`0` disables; `16` recommended in pools) |

Always call `agent.close()` (or use `with RustAgent(...) as agent:`) when creating many agents in long-lived scripts so transposition caches and scratch buffers are freed immediately.

---

## Benchmarking Recipes

### 1. Head-to-head & `.mat` export in `play_models.py`

`play_models.py --rust-api` routes checkpoint, `janowski:`, and `bo:` sides through `RustAgent`. When `--workers > 1`, `--rust-threads` defaults to `1` and `--rust-cache-mb` defaults to `16` to avoid process × thread oversubscription.

```bash
# 2-ply vs 1-ply cubeful money (paired dice, 10 workers x 1 thread, save .npz for pooling)
python play_models.py \
  --rust-api --game-mode cubeful-money --paired-dice \
  --model1 best_models/cubeful_money_512_512_256_256.pt --plies1 2 --rust-preset play-2ply \
  --model2 best_models/cubeful_money_512_512_256_256.pt --plies2 1 \
  --games 200 --workers 10 --save-hh /tmp/hh_2v1_cf

# 2-ply Janowski (prob5 + bearoff) vs 2-ply cubeful net + bearoff
python play_models.py \
  --rust-api --game-mode cubeful-money --paired-dice \
  --model1 janowski:best_models/cubeless_prob5_512_512_256_256.pt --plies1 2 \
  --model2 bo:best_models/cubeful_money_512_512_256_256.pt --plies2 2 \
  --games 100 --workers 10

# Export 2-ply self-play games as .mat for independent XG++ Performance Rating (PR)
python play_models.py \
  --rust-api --game-mode cubeful-money \
  --model1 best_models/cubeful_money_512_512_256_256.pt --plies1 2 --rust-preset analysis-2ply \
  --model2 best_models/cubeful_money_512_512_256_256.pt --plies2 2 --rust-preset analysis-2ply \
  --games 100 --save-games /tmp/mat_2ply_selfplay
```

Saved `.npz` runs record `rust_api="1"`, `rust_preset`, `side1_depth`, `side2_depth` (pooling identity) and `rust_describe` (host ISA/threads, provenance only), so runs with different presets or depths never silently pool in `combine_head_to_head`.

### 2. Luck-adjusted H2H in `experiments/head_to_head/variance.py`

`variance.py --backend rust` provides a macOS-safe in-process runner backed by `puretd_rs` (both for players and the 21-roll `dice_values` luck reference), with `--single-pass` to skip the redundant ordinary-only dual replay during long 2-ply runs.

By default under `--backend rust`, `variance.py` uses **`workers=10 × threads=1` and `16 MiB` cache per worker** (matching M4 Pro's 10 P-cores without thread oversubscription).

```bash
# Quick dual-replay sanity check (verifies luck observation does not perturb play/dice)
python experiments/head_to_head/variance.py \
  --backend rust --game-mode cubeful-money \
  --side1 best_models/cubeful_money_512_512_256_256.pt --plies1 2 \
  --side2 best_models/cubeful_money_512_512_256_256.pt --plies2 1 \
  --reference best_models/cubeful_money_512_512_256_256.pt \
  --pairs 20 --workers 10 --chunk-pairs 2 \
  --out /tmp/vr_2v1_sanity.npz

# 2-ply vs 1-ply cubeful money confirmation (--single-pass, pilot + confirmation)
python experiments/head_to_head/variance.py \
  --backend rust --single-pass --game-mode cubeful-money \
  --side1 best_models/cubeful_money_512_512_256_256.pt --plies1 2 --rust-preset play-2ply \
  --side2 best_models/cubeful_money_512_512_256_256.pt --plies2 1 \
  --reference best_models/cubeful_money_512_512_256_256.pt \
  --pairs 1000 --pair-start 0 --workers 10 --chunk-pairs 10 \
  --out /tmp/vr_cf_2v1_pilot.npz

# 2-ply vs 1-ply cubeless prob5
python experiments/head_to_head/variance.py \
  --backend rust --single-pass --game-mode cubeless-money \
  --side1 best_models/cubeless_prob5_512_512_256_256.pt --plies1 2 --rust-preset play-2ply \
  --side2 best_models/cubeless_prob5_512_512_256_256.pt --plies2 1 \
  --reference best_models/cubeless_prob5_512_512_256_256.pt \
  --pairs 1000 --workers 10 --chunk-pairs 10 \
  --out /tmp/vr_p5_2v1.npz

# 2-ply vs 1-ply Janowski using a fast CUBEFUL luck reference
python experiments/head_to_head/variance.py \
  --backend rust --single-pass --game-mode cubeful-money \
  --side1 janowski:best_models/cubeless_prob5_512_512_256_256.pt --plies1 2 \
  --side2 janowski:best_models/cubeless_prob5_512_512_256_256.pt --plies2 1 \
  --reference best_models/cubeful_money_512_512_256_256.pt \
  --pairs 1000 --workers 10 --chunk-pairs 10 \
  --out /tmp/vr_jan_2v1.npz

# Pool disjoint pair ranges and inspect capped128 / luck_centering diagnostics
python experiments/head_to_head/variance.py --summarize /tmp/vr_cf_2v1_pilot.npz /tmp/vr_cf_2v1_conf.npz
```

---

## Threading & Memory Guidelines (Apple Silicon M4 Pro)

| Workload | Recommended Settings | Why |
| --- | --- | --- |
| Single-position interactive / scripting (`analyze_moves`, `analyze_cube`) | `threads=None` (10 P-cores), `cache_mb=32` | Minimizes single-move latency (`~35–46 ms` cubeless/Janowski, `~0.2–0.4 s` cubeful 2-ply) |
| Rollouts (`rollout_moves`, `rollout_cube`) | `threads=None` (14 cores: 10P + 4E) | Rollouts are embarrassingly parallel with zero shared cache |
| Multi-worker H2H (`play_models.py` / `variance.py`) | `workers=10`, `rust_threads=1`, `rust_cache_mb=16` | Avoids 10×10 thread oversubscription; keeps total cache ~160–320 MiB while keeping every P-core 100% saturated |

---

## Testing

All Python tests for `puretd_rs` live in `tests/test_rust_py.py` and guard with `pytest.importorskip("puretd_rs")` (plus `@pytest.mark.slow` for 2-ply/rollout tests), so non-Rust test environments stay green unchanged.

```bash
# Default fast tier (parity, dice_values, match play, play_models.py, variance.py)
pytest -v tests/test_rust_py.py

# Full tier including 2-ply streaming and 14-core rollout determinism tests
pytest -v --slow tests/test_rust_py.py

# Core Rust unit + oracle parity tests (pure Rust, no Python required)
cd rust && cargo test --release
```
