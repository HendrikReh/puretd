# Changelog

All notable changes to **PureTD** (`HendrikReh/puretd`, Apple Silicon fork of `alexstrehl/puretd`) are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

## [0.1.8] — 2026-12-23

### Added
- The Control Room has an **About PureTD** dialog with the version, Git commit, copyright, licence and technical details, and a button that copies them. `/api/system` returns the same facts as `about`.

## [0.1.7] — 2026-12-22

### Changed
- 5L-Wide Prob5 money searches now score batches of 32 positions with Apple Silicon SME when available, as match searches have since 0.1.6. Large cached 2-ply searches also reuse repeated board evaluations in a temporary 14 MiB table. On an idle M4 Pro, the slowest of 21 difficult money positions fell from 429.47 ms to 177.69 ms with the same network, and every ranked move kept its exact score. See the [money search measurements](experiments/grandmaster/MONEY_LATENCY.md).
- The Control Room dashboard is redesigned around six pages: Overview, Runs, Models, Roadmap, New run and System. Each page and run has its own address. Run pages show only what the job recorded, and evaluations open with a verdict, 95% interval and quality checks. The dashboard supports light and dark themes, keyboard use and narrow windows.
- New run shows and sends only the settings that the chosen job uses. It checks for missing input files before the start. Starting, pausing, resuming and stopping a run all ask for confirmation. The roadmap and model comparison now open this form instead of starting jobs directly.
- Evaluations started from the dashboard save to their own `logs/vr_eval_<time>.npz` file instead of overwriting `logs/vr_eval.npz`.

### Added
- The Rust `label_bank` tool can mine specific Prob5 positions: `--trapped-contact` for blockades with two close moves, `--extreme-contact` for contact with a gap of at least 140 pips, and `--pre-bearoff` for positions at least 170 pips behind.
- `tools/suite_queue.py` reserves the shared Mac so that only one heavy NeonGammonSuite job runs at a time. The [shared roadmap and experiment register](experiments/suite/README.md) records the training studies and their outcomes. None of the candidates replaced a production model.
- PureTD has a [project homepage](https://hendrikreh.github.io/puretd/), a logo and revised setup guides.
- `/api/runs` includes the latest evaluation of each run as `latest_eval`. `/api/estimate` accepts `check_inputs` to report missing input files.
- The dashboard shows who has reserved the shared Mac, and for which run, on Overview, in the New run summary and when you confirm a heavy job or a resume. It reads the queue through the new `/api/reservation` endpoint and does not block the start.

### Fixed
- The `puretd_selfplay_*` programs find `libpuretd` beside them, so the packaged copies run from any folder. Earlier downloads looked in a folder that existed only on the build Mac.
- The elapsed time of a run that ended before recording metrics no longer keeps counting.

## [0.1.6] — 2026-12-14

### Changed
- The Rust engine and `puretd_rs` evaluate 5L-Wide Prob5 match positions in batches of 32 using Apple Silicon SME when available. Other Macs and partial batches use NEON. Large cached 2-ply searches reuse identical board evaluations in a temporary 14 MiB table (#57).
- On an idle M4 Pro, the slowest move in the [20-position comparison](experiments/grandmaster/RESULTS.md#5l-wide-latency-follow-up) fell from 330.60 ms to 175.68 ms. All 1,362 ranked moves across 100 positions retained their move index, depth and exact match-winning chance. Production defaults, model weights and C ABI v7 are unchanged.

### Added
- The [Grandmaster pilot](experiments/grandmaster/README.md) includes paired training and evaluation tools, match-score benchmarks and results for the experimental models (#56).
- A 5L-Wide regression test checks move decisions and cold-cache latency on the M4 Pro. The `bench_match_scores --profile` mode records both search passes and every ranked move for bitwise comparison (#57).

## [0.1.5] — 2026-12-13

### Fixed
- The Rust `label_bank` tool rejects incompatible checkpoints before reusing labels. New partial banks and v2 shard journals record the mining and rollout settings plus checksums for the teacher and bearoff files. The labeler also checks each restored board, tag and weight against the re-mined positions. For v1 journals, keep the original teacher, bearoff tables and rollout settings because the header cannot verify them (#54).
- The dashboard can resume partial NPZ banks and shard-only saves from dashboard and command-line runs. It recovers the original labeling options, including the full 64-bit seed, sibling settings and explicit zero values. A new launch in the same log clears the previous interruption status (#54).

### Changed
- The Rust workspace crates and the `puretd_rs` Python package now use version `0.1.5`.

### Added
- The Rust labeler supports `--include-siblings` and `--sibling-top-k`. It evaluates the highest-ranked moves at 2-ply and uses 0-ply targets for the remaining legal alternatives. The dashboard exposes these settings alongside the seed and exploration probability.
- **Experimental 5L-Wide `cubeless_prob5` match-play checkpoint (`best_models/experimental/cubeless_prob5_768_768_512_256_256.pt`, md5 `3084f468`):** Net2WiderNet width expansion of `b8d4306c` (`[768,768,512,256,256]`, 1,334k params, `5.34 MB` BGNV v2 — L2-resident on M4 Pro) trained 3.5M 1-ply BCE episodes (`lr 6e-5 → 4e-6`) + 500k low-LR tail (`4e-6 → 1.2e-6`) and float64 tail-5 SWA. Tier-3 certified: **+0.29 mEq** `[+0.07, +0.50]` vs `b8d4306c` over 100k independent pairs (**+0.36 mEq** `[+0.17, +0.56]` pooled across 125k pairs / 250k games, `z = +3.69`), **-0.04 mEq** `[-0.75, +0.66]` at 2-ply (3k pairs / 6k games pooled, Rust VR), and **+54.85 mEq** `[+53.87, +55.84]` vs `gnubg-ext` 0-ply (25k pairs, Rust VR), with `5.66e-7` PyTorch-vs-Rust BGNV parity, 0-ULP 1T-vs-10T determinism, and M4 Pro latencies of `188 ms` match 2-ply moves, `28 ms` match 2-ply cube, `0.97 s` match 3-ply cube, and `3.05 s` match `rollout-fast`.

## [0.1.4] — 2026-12-12

### Fixed
- Fixed NaNs in MLX Prob5 training and distillation when the model emits saturated logits. Both trainers compute binary cross-entropy directly from logits, with a Metal regression test for finite losses and weights (`2218760`).

### Changed
- Rust workspace crates and the `puretd_rs` package are versioned `0.1.4`.

## [0.1.3] — 2026-12-12

### Added
- **Experimental 5L-Wide cubeful checkpoint (`best_models/experimental/cubeful_money_768_768_512_256_256.pt`, md5 `20510cbd`):** Net2WiderNet width expansion of `16039ea7` (`[768,768,512,256,256]`, 1,336k params, `5.34 MB` BGNV v2 — L2-resident on M4 Pro) trained 4.0M 1-ply episodes with a flat low-LR tail (`5e-7 → 1.5e-7`) and float64 tail-5 SWA. Benchmarks measured **+0.46 mEq** `[+0.01, +0.92]` vs `16039ea7` over 100k independent pairs (**+0.49 mEq** `[+0.08, +0.90]` pooled across 125k pairs / 250k games, `z = +2.35`), **+0.63 mEq** `[-2.24, +3.49]` at 2-ply (1k pairs), and **+107.52 mEq** `[+105.44, +109.60]` vs `gnubg-ext` 0-ply (25k pairs, Rust VR), with `1.01e-6` PyTorch-vs-NEON parity and `0.116 ms` single-thread 0-ply latency. The 2-ply confidence interval crosses zero, and fast rollout took `3.90 s` on M4 Pro against the `3.5 s` promotion target.
- **CLI & Control Room flags (`puretd/training/train_cli.py`, `tools/dashboard/runner.py`):** Added `--expand-noise-std` for Net2WiderNet twin symmetry breaking and Control Room pass-through for `expand_noise_std` and `epochs_per_round` (`88b64a2`).
- **Persona-targeted documentation hub (`docs/`):** Added dedicated [Developer & Architecture Guide](docs/developer-guide.md), [Testing, Parity & QA Guide](docs/testing-guide.md), and [Integration & Embedding Guide](docs/integration-guide.md).
- **Zensical GitHub Pages handbook (`zensical.toml`, `requirements-docs.txt`, `docs-theme/`, `.github/workflows/docs.yml`, `tools/publish_docs.sh`):** Added strict Zensical `0.1.4` handbook build and GitHub Pages publishing matching NeonDojo and NeonGammon (`https://hendrikreh.github.io/puretd/`).
- **Sibling-complete cubeful DAgger banks (`tools/collect_siblings.py`, `tests/test_collect_siblings.py`):** New collector that records every non-terminal legal post-move sibling per checker turn and all three cube-phase encodings (`W_no_double`, `W_doubled`, `V_pre_cube`) with per-turn balanced sample weights `w`, so `tools/distill.py --use-weights` supervises close rivals, blunder siblings, and borderline cube decisions. Supports multi-model DAgger mixes (`--models`) and top-3 exploration (`--explore-prob`).

### Changed
- Rust workspace crates and the `puretd_rs` package are versioned `0.1.3`.
- **Net2WiderNet zero-sum neuron splitting (`model.py`, `tests/test_prob5.py`):** Replaced zero-outgoing width-expansion padding in `TDNetwork.width_expand` and `ProbNetwork.width_expand` with round-robin neuron splitting plus zero-sum antithetic outgoing noise (`noise_std=0.05`). Expanded layers preserve the source network's output function at init while keeping new units at full incoming/outgoing weight scale so split twins diverge immediately even at low 1-ply learning rates (`f68d5a9`).
- Reorganized `README.md` and `docs/README.md` around clear role-based navigation tracks (New User, Data Scientist / ML Researcher, Tester / QA Engineer, Developer / Contributor, App Integrator) and refreshed `docs/` guides, `c_api/README.md`, and `AGENTS.md` for ABI v7, `--cube-plies 1`, and Wave 2 flags.

### Fixed
- **Control Room detached-PTY logging (`tools/dashboard/server.py`):** `DashboardRequestHandler.log_message` now swallows `OSError` when stderr's controlling PTY has detached, keeping HTTP endpoints responsive across background/server restarts (`f68d5a9`).

## [0.1.2] — 2026-12-08 (`eedcdbe`, #50)

### Added
- **Fused 1-ply cube targets (`train_batch.py --cube-plies 1`, `c_api/puretd.c`, `c_api/puretd_collect.c`, `trainer.py`, `puretd/training/threaded_collect.py`):** For `--game-mode cubeful-money --oneply`, cube-action targets and double/take decisions come from a 1-ply expansion instead of 0-ply. The C collector computes the 1-ply cube values, the 1-ply checker target, and the 0-ply checker play from one shared 21-roll expansion with a shared Layer-0 forward. The Python collector matches it within `5e-5` (`tests/test_c_collect.py::test_collect_cubeful_cube_plies_1_parity`). The default stays `--cube-plies 0`; the Control Room composer passes `cube_plies` through for 1-ply cubeful runs (`eedcdbe`).

### Changed
- **C-API ABI v7 (`c_api/puretd.h`, `c_api/puretd_py.py`, `rust/puretd-sys/src/ffi.rs`):** `bgc_collect_opts` gains a trailing `int cube_plies` field. Rebuild every `libpuretd_*.so` (and `libbgt_*.so`) after upgrading; `puretd_py` refuses v6 libraries.
- `docs/training-guide.md`, `docs/grandmaster-roadmap.md`, `README.md`, and `AGENTS.md` describe `--cube-plies 1` and ABI v7.
- Rust workspace crates and the `puretd_rs` package are versioned `0.1.2`.

### Fixed
- **`--cube-plies 1` with the vectorized collector (`trainer.py`):** `Trainer.train` refuses `cube_plies > 0` with `--vectorized-collect` (including CUDA auto-routing), which computes 0-ply cube targets only, instead of silently ignoring it.
- **Steering Advisor cube-plies evidence (`tools/dashboard/advisor.py`):** The `cube_plies=0` blindspot card reads the `train_params.cube_plies` value trainers record, falling back to `collect_engine.cube_plies`.

## [0.1.1] — 2026-12-08 (`2f09b07`..`7166fab`)

### Fixed
- **Exact-state resume restores the saved architecture (`train_batch.py`):** Without an explicit `--hidden`, `--resume-state` rebuilds the network from the `.resume.pt` sidecar's `model_meta` instead of the default hidden sizes, so wide models (for example `[768,768,512,256,256]`) resume after a pause or crash. `--hidden` abbreviations are now recognized as explicit (`7a20144`, #47).
- **Control Room queue across pause and resume (`tools/dashboard/runner.py`):** An interrupted parent with recovery state keeps its queued dependents waiting for the resume; one without recovery state cancels them and their dependents. Dependents follow a resumed run's replacement ID, including jobs submitted during or after the resume. **Resume Run** passes the saved `--hidden` sizes, and **Save & Pause** waits up to 60 s for 1-ply trainers (20 s otherwise) (`7a20144`, #47).
- **Test portability off macOS (`tests/test_perf_eval_fixes.py`, `tests/test_c_api_root_filter.py`):** The mocked-Darwin core-count test pins CPU affinity, and the Janowski environment test skips when the Python bearoff table is not built, so the default tier passes on Linux.

### Changed
- `docs/dashboard.md` describes the 1-ply stop grace period and how queued dependents behave across pause and resume.
- Rust workspace crates and the `puretd_rs` package are versioned `0.1.1`.

## [0.1.0] — 2026-12-07 (`0d71554`..`dee37a3`)

First tagged release ([GitHub release](https://github.com/HendrikReh/puretd/releases/tag/v0.1.0)).

### Changed
- **Source layout (#39, #40):** Shared Python training helpers moved to `puretd/training/`; `rust/puretd-search/src/` split into `bearoff/`, `expectimax/`, `match_play/`, and `rollout/` with re-exports preserving existing Rust imports.
- **3-ply cube preset (#35):** `Analysis3PlyCube` applies the benchmarked leaf policy, and fixed-depth candidate evaluation validates the cube before searching (closes #19, #24, #30).

### Fixed
- **NEON link with spaces in the Cargo target path (`c_api/build.sh`, `c_api/backend_neon.build.sh`, #32):** `bash c_api/build.sh neon` links `libbgt_neon.so` and `libpuretd_neon.so` when `CARGO_TARGET_DIR` is an absolute path containing a space. Backend build files pass path arguments in the new `BACKEND_LINK_ARGS` array (one linker argument per element); `BACKEND_LDFLAGS` stays a whitespace-split flag string.
- **CPU Adam & arm64 workflows (#34):** Fixed the CPU Adam fallback exhausting the parameter iterator, let the head-to-head CLI accept `neon`, rebuilt stale NEON libraries before parity tests, and corrected the arm64 C-API guide and bfloat16 reproducibility notes (closes #15, #16, #17, #25, #31).
- **Phase 6 benchmark scoring (#36):** Checker, cube, and pruning comparisons use the named 2-ply preset, rollout-graded references, and a predetermined sample; the harness fails on missing references and reports only the tiers it ran (closes #20–#23, #26–#29).
- **Prob5 equity rounding (#37):** PyTorch float32 `prob5` equity matches the native engine's rounding order, so move ordering agrees.
- **GNUbg integration (#38, #41, #45):** GNUbg is discovered on `PATH`, its process is reaped when a macOS worker dies, the fake server launches with space-safe Python paths, and the stored 148-candidate fixture equity is corrected.
- **Dashboard variance jobs (`77831c6`):** `variance.py` jobs receive `--out`, `--pair-start`, and `--seed`.
- **Tests (#33, #42, #44):** Fixed `_play_matches_worker` arguments, the vectorized-collector subprocess import, and macOS crash dialogs in the worker fault test.

## [2026-12-06] — Apple Silicon Performance Wave 2 (`1741e14`..`7e79aa2`)

### Added
- **C-API ABI v6 (`c_api/puretd.h`, `c_api/puretd_py.py`, `rust/puretd-sys/src/ffi.rs`):**
  - `bgc_prewarm_memory` / `prewarm_weights()` and `bgc_reload_version` / `Engine.reload_version()` for O(1) version-keyed worker weight swaps without redundant descriptor marshaling or `getenv` lookups.
  - `bgc_collect_shared_counter` / `Engine.collect_shared_counter()` cross-thread atomic work-stealing collector keeping lockstep `batch_games` slots full through the round tail, with optional atomic `shared_out_n` direct arena packing.
  - `bgc_backend_forward_cubeful2` hook wired to `puretd_nn::Model::forward_cubeful_contexts_batch` (`neon`, 0-ULP) and single Layer-0 `sgemm` + fused NEON epilogue (`cblas`), eliminating duplicated Layer-0 forwards and `flush1`'s 3.4 MB `memcpy`.
  - Tri-state `nonexact_reuse` option in `bgc_collect_opts` enabling `expand21` dedup and `play_from_replies` on `cblas` during TD self-play collection while keeping standalone eval APIs strict.
- **MLX & training loops (`mlx_trainer.py`, `train_batch.py`, `train_prob5.py`, `tools/distill.py`):**
  - Compiled K-step MLX super-steps (`BG_MLX_SUPERSTEP_K`, default `8`), `mx.compile(..., shapeless=True)` for ragged tail batches, SLC-resident windowed gathers (replacing full-pool `x_pool[perm_mx]` copies), zero-copy `mx.from_dlpack` arena ingestion, and `BG_MLX_CACHE_LIMIT_MB` cache-limit control.
  - Opt-in algorithmic/throughput flags (all default OFF): `--epochs-per-round`, `--replay-rounds` (FIFO replay window), `--online-swa-tail`, `--amp-bf16` (BF16 matmuls with FP32 master weights, loss, and Adam moments), and on-device `mx.random.permutation`.
  - Granular `BG_ROUND_PHASES=1` split reporting `compact`, `mx_copy`, `mx_gather`, and `mx_steps`.
- **Rust analysis & ExIt (`rust/puretd-{nn,search,py}`):**
  - Integer `prob5_impossible_mask_board(&points, bar, off, turn)` and pure-Rust LUT `encode_board_196` writing directly into `Vec::spare_capacity_mut` (0-ULP identical to `c_engine::encode_state`).
  - L2-resident non-atomic `LocalTranspositionCache` (512 KiB) per `label_bank.rs` worker, trial-level tail work-splitting (eliminating E-core tail stragglers with 0-ULP determinism), pip-count LPT sub-sorting, streaming CRC32 NPZ writer, and append-only `.partial.shards` checkpoints (`--resume` compatible).
  - Lockstep micro-batched rollout trials (`MICRO_BATCH_MAX_LANES = 16`) for bulk `threads == 1` money and match rollouts, ply-1 expansion sharing in `rollout_cube` / `rollout_match_cube`, and single-pass `BearoffLookup::{playout_eval, exact_prob5_with_ts, jan_leaf_eval}` with inline non-contact pre-filtering.
  - `Analysis3PlyCube` exposed in `puretd_rs` (`rust/puretd-py/src/lib.rs`).
- **Regression suites:** `tests/test_perf_capi_fixes.py`, `tests/test_perf_mlx_fixes.py`, and `tests/test_perf_eval_fixes.py`.

### Changed
- **Build flags (`c_api/build.sh`, `c_api/backend_neon.build.sh`, `c_engine/build_{unix,nply}.sh`, `rust/Cargo.toml`, `rust/puretd-sys/build.rs`, `rust/puretd-py/Cargo.toml`):**
  - Switched Darwin arm64 C builds from `-march=native` (which Apple Clang mapped to `apple-m1`) to `-mcpu=native` (`apple-m4`, respecting `PORTABLE=1` and Linux/x86-64 `-march=native`), upgraded `libbg_engine.so` from `-O2` to `-O3` with atomic temp-file + `mv`/`os.replace` linking, added `-C target-cpu=native` to `backend_neon.build.sh`, and switched Rust release LTO to `lto = "fat"` while strictly keeping `strip = "none"` and `-ffast-math` off.
- **Accelerate `cblas` & C engine (`c_api/backend_cblas.c`, `c_engine/bg_engine.c`, `c_api/puretd_janowski.c`, `c_api/puretd_collect.c`):**
  - Reduced `backend_cblas.c` `CHUNK` from `2048` (which evicted 16 MiB P-L2 across 10 workers) to adaptive `256`/`128`, vectorized `epilogue()` ReLU with NEON, and moved `cblas_weights` construction outside `g_wcache_mu`.
  - Rewrote `bg_engine.c` `encode_state` with branchless LUT+NEON stores, internal DFS on 32-byte `CompactBoard` + 24-bit bitmasks, and an L1D-resident 40 B AoS hash table (512-slot for non-doubles, 4096-slot for doubles).
  - Compacted `bgc_collect_batched` candidate storage from 116 B `BoardState` to 10 B `compact_play`, and batched 1-ply candidates + skipped bearoff-exact NN forwards + fused `(nd, dt)` math in `puretd_janowski.c`.
- **NEON micro-kernels (`rust/puretd-nn/src/{neon,bgnv}.rs`):**
  - Added `CHUNK_1024 = 48`, 2-tile sparsity probe + `dense_thresh = 3 * in_dim / 4` + 0-ULP dense `kern_mr6_nv4_dense`, `MR=3` `run_layer0_cubeful`, unrolled `run_output_layer` (`MR=16` scalar / `MR=6` prob5), fused 0-ULP NEON `LeakyRelu`/`Hardsigmoid`, and tiled 4×4 NEON panel packing in `Layer::from_row_major` (+6–13% 1-core, `1.19M → 1.85M rows/s` 10-core `fixedpool`).
- **H2H evaluation, distillation & dashboard (`variance.py`, `play_models.py`, `tools/distill.py`, `tools/collect_positions.py`, `tools/dashboard/`):**
  - Routed `variance.py --backend rust` and Rust-vs-Rust `play_models.py --rust-api` through in-process `puretd_rs.play_batch_vr(..., threads=workers)`, extended `_ThreadedNeonRunner` to `--backend cblas` with macOS QoS, and pre-exported `.pt → .bin` once for mixed-opponent spawns.
  - Eliminated multi-GB `X_np`/`Y_np`/`W_np` retention in `tools/distill.py`, kept splits GPU-resident (`return_mx=True`), fused epoch+val `mx.eval`, wired `AsyncCheckpointWriter`, and switched PyTorch distill to fused Adam + epoch-end `.item()`.
  - Injected `VECLIB_MAXIMUM_THREADS` caps across Accelerate-linked multi-worker entry points, steered concurrent dashboard `auto_eval` to `QOS_CLASS_UTILITY` (`<= 4` workers), added P-core topology-aware worker recommendations (`9–10` P-cores for `> 3 MB` wide nets or `cblas`), fixed macOS `sysctl` / `proc_pidinfo` hardware probes, and replaced wave barriers in `tools/collect_positions.py` with single-round progressive assembly.

### Fixed
- `threaded_collect.py`: Fixed `supports_batched_collect(eng)` per-chunk `inspect.signature()` reflection bug and module-global race, enforced `threading.stack_size(2 MB)` on worker threads, and fixed single-chunk overflow compaction in `ArenaPool.compact_slot`.
- `trainer.py` & `train_online.py`: Skipped unused PyTorch CPU Adam allocation under `--device mlx`, enabled `pool_on_dev` on `mps`, shared a single detached `state_dict` snapshot in `_submit_checkpoint`, honored `--momentum`/grad-clip in `train_online`, and bounded `losses` memory growth.

## [2026-12-06] — Apple Silicon Performance Wave 1 (`ff72af2`..`d3455f4`)

### Added
- Native Rust luck-adjusted VR match runner (`rust/puretd-search/src/vr_match.rs`) exposed via `puretd_rs.play_batch_vr` and LPT scheduling in `label_bank.rs`.
- Zero-disk in-memory weight reload (`bgc_backend_reload`, `MemoryWeights`), Apple Accelerate AMX/SME `cblas` C-API backend with single-threaded BLAS + refcounted L2 weight cache, and lockstep batched 0-ply collection (`bgc_collect_batched`).
- Async MLX training (`mx.compile` + `mx.async_eval`), MLX GPU distillation (`tools/distill.py`), double-buffered direct-write `ArenaPool`, `AsyncCheckpointWriter`, guided decreasing chunks with macOS QoS (`USER_INTERACTIVE`/`USER_INITIATED`), and CPU fused Adam.
- `_ThreadedNeonRunner` in `variance.py`, dynamic tapering H2H chunks in `play_models.py`, `proc_pidinfo` child CPU accounting, vectorized multinomial bootstrap (`stats.py`), and dashboard CPU/GPU job concurrency, DAG chaining, and `auto_eval`.

## [2026-12-06] — Super-GM ExIt Stack, MLX Training & Control Room (`e2ab08e`..`f16a4f5`)

### Added
- Apple Silicon NEON C-API backend (`rust/puretd-capi-neon`, `c_api/backend_neon.c`) delivering 41×–74× faster self-play collection than scalar `ref` with 0-ULP batch invariance (#13).
- Phase 6 cube-only 3-ply analysis preset (`AnalysisPreset::Analysis3PlyCube`) for money and match play, plus 3-ply checker falsification report (#14).
- In-process threaded C collector (`threaded_collect.py`), compiled MLX Metal GPU trainer (`mlx_trainer.py`), 14-core native Rust ExIt miner/labeler (`rust/puretd-search/examples/label_bank.rs`), float64 SWA checkpoint averaging (`tools/average_checkpoints.py`), and `SIGINT`/`SIGTERM` `--auto-resume` with portable `.resume.pt` sidecars (`tools/metrics_log.py`).
- Local Grandmaster Control Room web app (`tools/training_dashboard.py`, `tools/dashboard/`) with SSE telemetry, pipeline DAG tracking, Pareto comparison, Steering Advisor, and one-click pause/resume.
- Structured documentation hub under `docs/` (`getting-started.md`, `training-guide.md`, `grandmaster-roadmap.md`, `dashboard.md`, `evaluation-and-gates.md`) and `AGENTS.md` / `CLAUDE.md` / `GEMINI.md`.

## [2026-12-05] — Apple Silicon Rust Analysis Engine & PyO3 Harness (`c2c032a`..`acf5ed1`)

### Added
- **Phase 1 (#3):** `rust/puretd-sys` C FFI + oracle bindings, `rust/puretd-nn` format-2 `BGNV` loader and 0-ULP sparse k-list NEON forward pass, pure-stdlib `tools/export_bgnv_stdlib.py`, and macOS Accelerate support in `c_engine/bg_nply.c`.
- **Phase 2 (#4):** `rust/puretd-search` 0/1-ply `W`/`V` expectimax, `expand21` cross-roll dedup, and zero-alloc mmapped `BGBO` v1 bearoff tables (`examples/build_bearoff.rs`).
- **Phase 3 (#5):** 2-ply expectimax with GNUbg-style `MoveFilter`, 32 MiB L2/SLC transposition cache, macOS P-core `rayon` pool, and `libbg_nply.so` parity.
- **Phase 4 (#6):** First-class match play (`prob5` + 25×25 Kazaross-XG2 MET + recursive match Janowski, Crawford/post-Crawford, match-safe bearoff routing).
- **Phase 5 (#8, #9):** 14-core deterministic truncated cubeful VR rollouts (`RolloutPreset::{Fast, Std, Deep}`) with 36×36 opening stratification, common dice, 1-ply luck control variate (87×–319× VR), and `< 5 ms` cancellation.
- **PyO3 harness (#11, #12):** Localized `rust/puretd-py` (`puretd_rs`) bindings for `play_models.py --rust-api` and `variance.py --backend rust`, plus 2-ply vs 1-ply luck-adjusted H2H results.

## [2026-03 – 2026-11] — Upstream `alexstrehl/puretd` Milestones (`8a0d7da`..`ea604e7`)

### Highlights
- **2026-11:** Refreshed production models (`cubeful_money_512_512_256_256.pt`, +94.1 mEq/game vs gnubg 0-ply, 0.72 XG++ PR) and luck-adjusted variance reduction for head-to-head play (`ea604e7`, `c373141`).
- **2026-10:** AVX2 `simd` C-API kernel (3–8× faster on x86-64) and ~1M-parameter experimental 5L models (`18b0a80`).
- **2026-08:** Move-generator fix, official GNUbg 1.08.003 two-sided bearoff evaluation, and single-core compute benchmark suite (`2b98f8b`, `5c9aa87`, `94a158a`, `20fad44`).
- **2026-06:** 5-output `prob5` probability model, 1/2-ply evaluation results, and rename to PureTD (`ed68504`, `b2750df`).
- **2026-03 – 2026-05:** C inference API, cubeless/cubeful money training curriculum (`DMP → cubeless → cubeful`), and cube decisions modeled as state-action transitions (`36cf149`, `cd44518`, `49f848b`, `b6f448b`).
