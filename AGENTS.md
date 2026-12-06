# PureTD (`puretd`)

Self-play reinforcement learning backgammon engine (Python/PyTorch + MLX training, C move/API layer `c_engine/` & `c_api/`, and an embeddable Apple Silicon Rust analysis engine under `rust/`). MIT licensed (except `third_party_opponents/gnubg/gnubg_bench/benchpool.patch`, GPL-3.0-or-later).

## Platform Scope & Repo Boundaries

- **Fork scope (`HendrikReh/puretd` of `alexstrehl/puretd`):** Primary dev target is Apple Silicon macOS (arm64; M4 Pro, 10P+4E cores, 64 GB), where the Rust analysis crates (`rust/puretd-{sys,nn,search,capi-neon}`), NEON C-API collector (`c_api/backend_neon.c`), threaded C collector (`threaded_collect.py`), and MLX GPU master (`mlx_trainer.py`) live.
- **Preserve upstream compatibility:** Keep upstream Python training/eval scripts, the x86-64 `simd` C-API backend, and non-Rust `pytest` runs green. Keep `rust/puretd-py` excluded from `rust/Cargo.toml` workspace members and guard Python bindings with `pytest.importorskip("puretd_rs")` so pure-Rust and non-PyO3 builds never require Python headers.
- **Gitignore & checkpoint boundaries:** Put scratch training runs, exports, logs, and raw `.npz` outputs in gitignored `working_models/`, `models/`, `local-exports/`, `logs/`, `runs/`, and `runlogs/`. Only `best_models/**/*.pt` checkpoints are tracked; treat them as curated baselines.
- **Git worktrees:** When working in a worktree, run every read, edit, build, and test against the worktree path so `.so` libraries and `rust/target/` stay local to the worktree.

## Build, Export & Test

### Apple Silicon Setup & C-API Build

```bash
uv venv --python python3 .venv
uv pip install --python .venv/bin/python numpy pytest torch mlx
bash c_api/build.sh neon          # builds c_api/libpuretd_neon.so via rust/puretd-capi-neon
```

- `c_api/build.sh` builds all backends whose dependencies are present (`ref simd neon cblas torch`); pass explicit names (`bash c_api/build.sh neon ref`) to fail if skipped.
- Build the native 2-ply C reference library on macOS (links Accelerate) with `bash c_engine/build_nply.sh`.

### Rust Analysis Engine (`rust/`)

```bash
python3 tools/export_bgnv_stdlib.py                                             # .pt -> local-exports/*.bin (BGNV v2, zero torch/numpy)
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example build_bearoff   # local-exports/bg_bearoff_c.bin (~155 MB)
cargo test --release --manifest-path rust/Cargo.toml                            # unit, oracle parity, match-play, rollout & 3-ply cube tests
```

- Optional localized PyO3 harness (`puretd_rs` for `play_models.py --rust-api` and `variance.py --backend rust`): `(cd rust/puretd-py && maturin develop --release)`.

### Python Tests

```bash
.venv/bin/pytest                                          # default tier (no CUDA; OMP/BLAS pinned to 4 threads in conftest.py)
.venv/bin/pytest --slow                                   # full suite including long training/1-ply/CLI tests (or BG_TESTS_SLOW=1)
.venv/bin/pytest -v tests/test_apple_silicon_pipeline.py  # threaded C collector + MLX GPU parity
.venv/bin/pytest -v tests/test_rust_py.py                 # PyO3 harness parity (skips if puretd_rs not installed)
```

Key targeted checks when touching sensitive areas:
- `tests/test_c_api.py`, `tests/test_c_collect.py`, `tests/test_janowski_c.py` — C-API / collector / Prob5Jan parity against Python (`CAPI_FULL=1 CCOLLECT_FULL=1 pytest --slow ...` for full pools).
- `tests/test_readme_markdown.py` — guards `README.md` and `experiments/**/README.md` against accidental mid-paragraph list markers and indented `#` headings.

## Core Domain Invariants

- **Ply convention (GNUbg / Tesauro numbering everywhere in PureTD):** `0-ply` = direct NN evaluation, `1-ply` = one opponent dice expansion (21 unordered rolls), `2-ply` = two rolls ahead. This is shifted by `-1` relative to eXtreme Gammon (XG) and NeonGammon (`0-ply` here = XG `1-ply`).
- **Board representation & turn convention (`backgammon_engine.py`, `c_engine/bg_engine.h`):** `points[0..23]` (`>0` WHITE moving `24 -> 1`, `<0` BLACK moving `1 -> 24`), `bar[2]`, `off[2]`, `turn` (`WHITE=0`, `BLACK=1`). `.turn` is always the player to act next; `get_legal_plays` returns turn-switched successors (`resulting_state.turn` is the opponent, so at terminal states `.turn` is the **loser**). Ties go to the first candidate in `get_legal_plays` order.
- **Encoding & NN output semantics (`encoding.py`, `model.py`):** Boards are encoded from the **on-roll player's** perspective (`perspective196`: my 98 features + opponent 98, mirrored when BLACK is on roll; `cubeful_perspective196`: 196 + `[centered, mine, theirs, is_cube_action]`). Network output is on-roll player's view: `probability` (sigmoid `P(win)` for DMP), `equity` (linear money equity per unit of cube in `[-3, +3]`), or `prob5` (5 sigmoids `[P(win), P(wg), P(wbg), P(lg), P(lbg)]` with equity `2*P(win) + P(wg) + P(wbg) - P(lg) - P(lbg) - 1`).
- **Terminals & bearoff routing:** Terminal successors always score exact payoffs (`1/2/3`, or `1` under centered-cube Jacoby; `1.0` for DMP), never NN output. Always check terminals before bearoff short-circuits; in match play and money gammon-possible bearoffs, keep positions expanded above `d = 0` (`TIER_TS` / `TIER_HAZ` short-circuits apply only where exact).
- **Expectimax `W`/`V` & 3-ply scope (`rust/puretd-search`):** Expectimax splits explicitly into `W` (post-cube, `is_cube_action=0`) and `V` (pre-cube, `is_cube_action=can_offer`). Checker 3-ply failed the falsification gate and was dropped; 3-ply is **cube-only** (`AnalysisPreset::Analysis3PlyCube` for money and match cube analysis). 4-ply expectimax is out of scope; use truncated cubeful VR rollouts (`RolloutPreset::{Fast, Std, Deep}`) for deeper analysis.

## Technical Gotchas

- **Keep `-ffast-math` off in all C builds:** Sigmoid `expf()` legitimately overflows to `inf`, which `-ffinite-math-only` turns into `NaN`.
- **Keep `strip = "none"` in `rust/Cargo.toml`:** Stripping can break procedural-macro loading on macOS 27 with Rust 1.94.1.
- **C-API ABI & atomic `.so` replacement:** Bump both `BGC_ABI_VERSION` (`c_api/puretd.h`) and `ABI_VERSION` (`c_api/puretd_py.py`) on any public struct or signature change. Link shared libraries to a temp filename and `mv` into place (as `c_api/build.sh` does) so concurrent readers and macOS code-signature caches stay valid.
- **C engine thread & stack limits:** Each `bgc_engine` is thread-confined (use one per thread); `get_legal_plays` uses ~0.5 MB on the stack, so worker threads require `>= 1 MB` stacks. Avoid non-thread-local `get_legal_plays_encoded_21` in multi-threaded code.
- **Bit-exact Rust determinism:** `puretd-nn` uses strictly row-exact sparse k-list NEON (sharing layer-0 pre-activations across same-board cube columns `196..199` only — avoid parent-dependent `delta0` or shape-dependent BLAS dispatch); roll expectations accumulate in fixed `0..21` `f64` order and rollouts reduce in ascending trial index order so 1-thread and multi-thread runs match to 0 ULP.
- **Apple Silicon threading & cache budgets (M4 Pro 10P+4E):** Single-position Rust expectimax defaults to 10 P-cores + 32 MiB cache; rollouts use all 14 cores; multi-worker H2H (`play_models.py --rust-api`, `variance.py --backend rust`) defaults to `workers=10`, `threads=1`, `cache_mb=16` to avoid process × thread oversubscription. Multi-worker training on macOS defaults to the in-process threaded C collector (`threaded_collect.py`, shared `Arc<Model>` in L2; set `BG_COLLECT_THREADS=0` for multiprocessing) and `--device mlx` (lazy-imported so CPU/non-macOS runs never touch Metal).
- **Checkpoints & playing-strength evaluation:** Trainers refuse to overwrite existing `.pt` files (saving with a unique suffix instead). Never judge playing strength from TD self-play loss alone because the opponent co-evolves; measure against a fixed baseline with `--paired-dice` or luck-adjusted `variance.py`.

## Documentation Index (Read Before Touching a Subsystem)

| When working on… | Read |
|---|---|
| Repo overview, current `best_models/` benchmarks, quick-start commands | [README.md](README.md) |
| Documentation sitemap & Apple Silicon setup | [docs/README.md](docs/README.md) · [docs/getting-started.md](docs/getting-started.md) |
| Apple Silicon training (`train_batch.py`, `train_prob5.py`, `--device mlx`, `--auto-resume`, SWA, `distill.py`) | [docs/training-guide.md](docs/training-guide.md) |
| Super-Grandmaster 4-phase roadmap, Rust ExIt (`label_bank.rs`), L2-fit 5L-wide scaling | [docs/grandmaster-roadmap.md](docs/grandmaster-roadmap.md) |
| Grandmaster Control Room web app (`tools/training_dashboard.py`, `tools/dashboard/`, SSE, Steering Advisor) | [docs/dashboard.md](docs/dashboard.md) |
| Statistical power, Tier 1–3 promotion gates, `variance.py --backend neon`, NeonDojo deployment | [docs/evaluation-and-gates.md](docs/evaluation-and-gates.md) |
| Multi-stage training curriculum (DMP → cubeless → cubeful / prob5) & production recipes | [experiments/retraining/README.md](experiments/retraining/README.md) |
| C API (`libpuretd`), backends, ABI versioning, Prob5Jan, dice-luck VR, encoders | [c_api/README.md](c_api/README.md) |
| Rust analysis engine architecture (`puretd-sys`, `puretd-nn`, `puretd-search`), `W`/`V` recursion, parity gates, Phase 6 cube-only 3-ply | [experiments/rust_nply/PLAN.md](experiments/rust_nply/PLAN.md) |
| PyO3 harness (`puretd_rs`), `RustAgent`, `play_models.py --rust-api`, `variance.py --backend rust` | [rust/puretd-py/README.md](rust/puretd-py/README.md) |
| Head-to-head evaluation, luck-adjusted `variance.py`, GNUbg 1.08.003 binary setup | [experiments/head_to_head/README.md](experiments/head_to_head/README.md) |
| Third-party opponents (gnubg, HedgeHog, Open Sage) | [third_party_opponents/README.md](third_party_opponents/README.md) |
| Paper tables, experiment commands, and benchmark reproductions | [EXPERIMENTS.md](EXPERIMENTS.md) |
