# Testing, Parity & QA Guide

This guide is for **testers, QA engineers, and benchmark engineers** verifying PureTD builds, checking numerical parity across Python/C/Rust/MLX backends, validating third-party opponents, and running statistical strength evaluations.

> **Looking for promotion gates & VR H2H power tables?** Pair this guide with [Evaluation, Statistical Power & Promotion Gates](evaluation-and-gates.md).

## Table of Contents

1. [Quick Verification Matrix](#1-quick-verification-matrix)
2. [Targeted Regression Suites by Subsystem](#2-targeted-regression-suites-by-subsystem)
3. [Rust Engine & Oracle Parity Tests](#3-rust-engine--oracle-parity-tests)
4. [Parity Bounds & Determinism Invariants](#4-parity-bounds--determinism-invariants)
5. [Performance & Rollout Benchmarks](#5-performance--rollout-benchmarks)
6. [Third-Party Opponent Preflight](#6-third-party-opponent-preflight)
7. [Troubleshooting Common Test Failures](#7-troubleshooting-common-test-failures)

---

## 1. Quick Verification Matrix

Run `.venv/bin/python tools/verify_local.py` from the checkout root to start with **quick**. The runner uses that interpreter, runs commands from its own checkout and keeps Cargo output in `rust/target`. It never installs dependencies. See [Getting Started](getting-started.md) for the native Apple Silicon setup. Install `markdown-it-py` in the same environment for standard and higher test profiles.

| Profile | Checks | Preparation |
| --- | --- | --- |
| `quick` (default) | Runner, game modes, checkpoint protection, synthetic game partitions, bank membership and interrupted distillation | Python, NumPy, PyTorch, pytest and Xcode Command Line Tools |
| `standard` | Quick plus model and trainer tests, split and queue fixtures, Python collector preflight and Markdown rendering | Add `markdown-it-py` |
| `integration` | Rebuild both C engines plus NEON, Accelerate and reference backends. Run the expanded Python selection with slow tests, native collectors, MLX parity, Control Room and checkpoint recovery | Reserve the Mac. Install MLX and populate the local Cargo cache first |
| `performance` | Run Rust 2-ply latency tests serially and the `bench_2ply` fixed-pool benchmark | Separate idle M4 Pro reservation, exported networks and bearoff table |
| `release` | Integration plus workspace and PyO3 formatting, frozen Rust workspace tests and a strict handbook build | Reserve the Mac. Prepare the exports, bearoff table, rustfmt and docs environment first |

Quick and standard use synthetic fixtures and require no live reservation, protected games or downloads. Importing the move generator can build a missing or stale local C library. Standard tests the reservation CLI against a disposable home directory. Integration exercises interruption, resume, stale banks, native evaluation and dashboard failure handling in separate tests. These checks do not qualify a model for promotion.

```sh
.venv/bin/python tools/verify_local.py
.venv/bin/python tools/verify_local.py standard
.venv/bin/python tools/verify_local.py release --dry-run
```

Use `--dry-run` with any profile to inspect commands without executing them, checking a reservation or writing a report. A real run stops at the first failed step. An empty pytest run or skipped required tests fail the profile. The quick and standard selections omit long tests. Existing direct pytest commands retain their own selection and skip behavior.

### Reserved runs

Follow the [shared Mac reservation procedure](https://github.com/HendrikReh/puretd/blob/main/experiments/suite/README.md#reserve-the-mac). Prepare a nonempty plan with the inputs, budget and stopping rule. Use a fresh run ID and report path per attempt. The example uses an existing plan and a shell variable for each identifier.

```sh
export SUITE_PURETD="$PWD"
mkdir -p logs/verify
python3 tools/suite_queue.py status
python3 tools/suite_queue.py reserve "$RUN_ID" --owner "$OWNER" --plan "$PLAN"
```

After a successful reservation, run one profile. The runner checks the active run ID, owner and plan digest before starting each step. A shared lock prevents concurrent reserved verification runs across worktrees. It leaves the reservation with the operator for review and cleanup.

```sh
.venv/bin/python tools/verify_local.py integration --run-id "$RUN_ID" --owner "$OWNER" \
  --report "logs/verify/$RUN_ID.json"
```

For **performance**, prepare all networks and the bearoff table in the benchmark checkout using the build commands below before the idle reservation. Use `performance` in place of `integration`. Keep the console output for timings. A successful exit confirms that the benchmark ran. Compare measurements separately under matching conditions.

For **release**, use a clean checkout at the candidate commit. Follow the build commands below to prepare all exports and the bearoff table in that checkout. Install `requirements-docs.txt` into `.venv-docs` or set `PURETD_DOCS_PYTHON` to an existing docs interpreter with `zensical` alongside it. Use `release` in place of `integration`. The profile excludes idle-only latency tests and includes production cube parity. It checks local files and does not publish, install bindings, run latency measurements or change production assets.

### Evidence and recovery

`--report` is optional for every profile. Its parent directory must exist. The runner creates a new JSON file and refuses to replace an existing one. Keep the report, console log, source revision, plan and any interrupted checkpoint or sidecar together outside Git. A missing, empty or interrupted report leaves verification incomplete. Inspect the first failed step, fix its cause and repeat the profile with a fresh report. See [training recovery](training-guide.md#6-pausing-and-resuming-training) for resume instructions.

Once all workers stop, review the outcome and finish the reservation. Use `stop` for failures or interruptions and `continue` for successful verification. If the process could not write a report, provide a nonempty failure report describing the last completed step.

```sh
python3 tools/suite_queue.py finish "$RUN_ID" --owner "$OWNER" --decision "$DECISION" \
  --report "logs/verify/$RUN_ID.json"
```

### Direct checks

Use the underlying commands to investigate individual failures.

| Scope | Command | Typical Runtime (M4 Pro) |
|---|---|---:|
| **Fast Python default tier** (OMP/BLAS/VECLIB pinned to 4 threads) | `.venv/bin/pytest` | ~20–40 s |
| **Full Python suite** (long training, 1-ply prod games, CLI subprocesses) | `.venv/bin/pytest --slow` *(or `BG_TESTS_SLOW=1`)* | ~3–5 min |
| **Rust workspace suite** (unit, oracle parity, match play, rollouts, 3-ply cube) | `cargo test --release --manifest-path rust/Cargo.toml` | ~15–30 s |
| **PyO3 `puretd_rs` harness** (skips cleanly if `puretd_rs` is not installed) | `rust/puretd-py/.venv/bin/pytest -v tests/test_rust_py.py` | ~10 s *(~60 s with `--slow`)* |
| **C-API & collector full pools** | `CAPI_FULL=1 CCOLLECT_FULL=1 .venv/bin/pytest --slow tests/test_c_api.py tests/test_c_collect.py` | ~1–2 min |
| **Documentation & Markdown hygiene** | `.venv/bin/pytest -v tests/test_readme_markdown.py tests/test_training_dashboard.py` | ~2 s |

> **Pre-test build check:** Before running C-API or Rust parity tests after pulling changes, make sure compiled libraries match the current ABI (`ABI v7`):
> ```bash
> bash c_api/build.sh neon cblas ref
> python3 tools/export_bgnv_stdlib.py --all
> cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example build_bearoff
> ```

---

## 2. Targeted Regression Suites by Subsystem

Use this map to run focused checks immediately after modifying a component:

| Subsystem Touched | Recommended Test Command | What It Verifies |
|---|---|---|
| **Move gen & rules** | `.venv/bin/pytest tests/test_backgammon_engine.py tests/test_modes.py tests/test_movegen_order_stable.py tests/test_movegen_dedup_table.py tests/test_movegen_maximal_dedup.py` | Legal move generation, stable ordering, forced passes, terminal payoffs, dedup tables |
| **C API (`libpuretd`, ABI v7) & Janowski** | `.venv/bin/pytest tests/test_c_api.py tests/test_c_api_encoder.py tests/test_c_api_root_filter.py tests/test_c_collect.py tests/test_janowski_c.py tests/test_tier_b_capi.py tests/test_perf_capi_fixes.py` | Backend parity (`neon`/`cblas`/`simd`/`ref`), ABI v7 lockstep, `--cube-plies 1`, `prewarm_weights`/`reload_version`, `forward_cubeful2`, Prob5Jan & bearoff |
| **Threaded collector & MLX GPU** | `.venv/bin/pytest -v tests/test_apple_silicon_pipeline.py tests/test_tier_a_collector.py tests/test_tier_a_mlx.py tests/test_tier_b_pipeline.py tests/test_perf_mlx_fixes.py` | In-process threaded C collector, double-buffered `mmap` arenas, compiled K-step MLX super-steps, PyTorch ↔ MLX parity, `--auto-resume` |
| **Distillation, ExIt & GM tooling** | `.venv/bin/pytest tests/test_distill.py tests/test_collect_positions.py tests/test_gm_tooling.py tests/test_ckpt_never_overwrite.py` | MLX/PyTorch distillation, weighted ExIt `.npz` targets, SWA averaging, atomic `.resume.pt`, non-overwrite guarantee |
| **Evaluation, VR & H2H** | `.venv/bin/pytest tests/test_variance_reduction.py tests/test_paired_dice.py tests/test_eval_h2h_perf.py tests/test_perf_eval_fixes.py tests/test_hh_provenance_md5.py` | Luck-adjusted VR centering, paired-dice invariants, `_ThreadedNeonRunner`, pooling identity guards |
| **Control Room dashboard** | `.venv/bin/pytest tests/test_training_dashboard.py` | HTTP/SSE endpoints, `README.md` benchmark table parsing, DAG dependency tracking, Save & Pause / Resume |
| **GNUbg / third-party adapters** | `.venv/bin/pytest tests/test_gnubg_preflight.py tests/test_gnubg_external.py tests/test_gnubg_ext_replies.py tests/test_export_mat_jacoby.py tests/test_export_mat_drop_attribution.py` | External-player socket protocol, macOS kqueue process reaping, `.mat` export & Jacoby/drop attribution |
| **Docs & Markdown linting** | `.venv/bin/pytest tests/test_readme_markdown.py` | Guards `README.md`, `docs/**/*.md`, and `experiments/**/README.md` against accidental list openers and 1–3 space `#` headings |

---

## 3. Rust Engine & Oracle Parity Tests

The Rust test suite under `rust/puretd-search/tests/` validates each phase of the analysis engine independently:

```bash
# Run the complete Rust workspace suite (puretd-sys, puretd-nn, puretd-search, puretd-capi-neon)
cargo test --release --manifest-path rust/Cargo.toml

# Run targeted integration suites inside puretd-search
cargo test --release --manifest-path rust/Cargo.toml -p puretd-search --test bearoff_parity
cargo test --release --manifest-path rust/Cargo.toml -p puretd-search --test phase2_oracle_parity
cargo test --release --manifest-path rust/Cargo.toml -p puretd-search --test phase3_2ply_parity
cargo test --release --manifest-path rust/Cargo.toml -p puretd-search --test phase4_match_parity
cargo test --release --manifest-path rust/Cargo.toml -p puretd-search --test match_math_tests
cargo test --release --manifest-path rust/Cargo.toml -p puretd-search --test phase5_rollout_gate
cargo test --release --manifest-path rust/Cargo.toml -p puretd-search --test phase6_3ply_cube
```

| Test File | What It Checks |
|---|---|
| `bearoff_parity.rs` | `BGBO v1` 1-sided / 2-sided bearoff tables vs C `bgc_bo_*` lookup |
| `phase2_oracle_parity.rs` | 0- and 1-ply `W`/`V` expectimax across `PROB`, `EQUITY`, `CUBEFUL`, `PROB5`, `PROB5JAN` vs C `ref` oracle |
| `phase3_2ply_parity.rs` | 2-ply expectimax parity vs `libbg_nply.so` + cache and multi-thread 0-ULP determinism |
| `phase4_match_parity.rs` & `match_math_tests.rs` | `prob5` + Kazaross-XG2 MET + recursive match Janowski (DMP `1a-1a`, Crawford, post-Crawford `2a-1a`, gammon-go/save, dead cube) |
| `phase5_rollout_gate.rs` | 14-core truncated cubeful VR rollout determinism, stratification, control variate centering, and `< 5 ms` `CancelToken` abort |
| `phase6_3ply_cube.rs` | `AnalysisPreset::Analysis3PlyCube` money & match cube validation and leaf clamping |

---

## 4. Parity Bounds & Determinism Invariants

When investigating a parity failure, compare observed deltas against the project's documented acceptance bounds:

| Check | Expected Bound | Notes |
|---|---|---|
| **Rust 1-thread vs N-thread (`puretd-search`, `play_batch_vr`)** | **0 ULP (bit-exact)** | Fixed `0..21` `f64` roll order + ascending trial/pair reduction |
| **Rust cold cache vs warm cache (`puretd-search`)** | **0 ULP (bit-exact)** | Keyed by board, depth, active filter hash, and config hash |
| **Rust `puretd-nn` (`neon`) batch size `1` vs `N`** | **0 ULP (bit-exact)** | Row-exact sparse/dense NEON kernels; cube Layer-0 sharing only |
| **Rust 2-ply vs native `libbg_nply.so`** | `<= 1.73e-7` | Verified across `PROB`, `EQUITY`, `CUBEFUL`, `PROB5` |
| **C API forward & 0-ply values vs PyTorch** | `<= 1e-5` *(rel `1e-4` above `1.0`)* | Checked by `tests/test_c_api.py` on committed pools |
| **C API 1-ply values vs PyTorch** | `<= 1e-4` | Decisions match 100% outside near-ties within the bound |
| **C API collector (`bgc_collect`) vs `trainer.collect_episode`** | Encodings bit-exact; targets `<= 1e-5` (0-ply) / `<= 1e-4` (1-ply) | Matches per seed up to the first near-tie decision |
| **Prob5Jan C vs Python `JanowskiAgent`** | Conversion & bearoff bitwise; `exact_probs5 <= 2.2e-16`; 0-ply `<= 4.2e-6`, 1-ply `<= 1.5e-6` | 100% decision agreement on 20k 0-ply / 2k 1-ply paired-dice games |
| **VR H2H health checks (`variance.py`)** | `\|luck_centering.pair_z\| < 3.0` and `games_over_128 == 0` | Run 20-pair dual-replay check whenever an evaluator changes |

---

## 5. Performance & Rollout Benchmarks

### Apple Silicon Rust Micro-Benchmarks

```bash
# Forward-pass throughput (1 P-core & 10 P-cores, sparse/dense NEON)
cargo run --release --manifest-path rust/Cargo.toml -p puretd-nn --example bench_forward

# 2-ply expectimax latency (cubeless, prob5, Janowski, cubeful, match play)
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_2ply

# 14-core VR rollout latency (rollout-fast / std / deep)
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_rollout

# Phase 6 3-ply cube benchmark (contact + cube rollout reference suite)
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_phase6_3ply
```

### C-API & Cross-Engine Fixed-Pool Benchmarks

- **C-API bare forward & self-play:** `c_api/bench_forward.py` and `c_api/puretd_selfplay_neon` (see [c_api/README.md](https://github.com/HendrikReh/puretd/blob/main/c_api/README.md#example)).
- **Single-core cross-engine suite (PureTD vs GNUbg vs Open Sage vs HedgeHog):** See [experiments/benchmarks/README.md](https://github.com/HendrikReh/puretd/blob/main/experiments/benchmarks/README.md).
- **Luck-adjusted VR H2H & 3-Tier Promotion Gates:** See [Evaluation, Statistical Power & Promotion Gates](evaluation-and-gates.md).

---

## 6. Third-Party Opponent Preflight

Before running external strength gates (`gnubg-ext`, HedgeHog, or Open Sage):

```bash
# 1. Verify GNU Backgammon 1.08.003 discovery (PATH or GNUBG_CMD) + weights MD5 + bearoff
.venv/bin/python -c "import third_party_opponents.gnubg.gnubg_eval as g; g.assert_gnubg_bearoff(); print('gnubg OK')"

# 2. Optional: select a specific gnubg installation
export GNUBG_CMD=/path/to/gnubg

# 3. Quick 20-pair dual-replay VR check (<20 s)
.venv/bin/python experiments/head_to_head/variance.py \
  --backend neon --game-mode cubeful-money \
  --side1 best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --side2 best_models/cubeful_money_512_512_256_256.pt \
  --reference best_models/cubeful_money_512_512_256_256.pt \
  --pairs 20 --workers 14 --chunk-pairs 2 --out logs/vr_sanity_20p.npz
```

Setup instructions for **HedgeHog** (`libhhagent.so`) and **Open Sage** (`bgsage==2.0.20260907`) live in [third_party_opponents/README.md](https://github.com/HendrikReh/puretd/blob/main/third_party_opponents/README.md).

---

## 7. Troubleshooting Common Test Failures

| Failure / Symptom | Cause | Fix |
|---|---|---|
| `C API ABI 6, this module expects 7` | Stale `libpuretd_<backend>.so` from before an ABI bump | Rebuild all backends: `bash c_api/build.sh neon cblas ref` |
| Silent `SIGKILL` (exit 137) on macOS when loading `.so` | Shared library was overwritten in place instead of atomic rename | Re-run `bash c_api/build.sh` or `bash c_engine/build_unix.sh` (both link to a temp file and `mv`) |
| `tests/test_rust_py.py` skipped | `puretd_rs` not installed in the active venv | Run with `rust/puretd-py/.venv/bin/pytest` or rebuild via `(cd rust/puretd-py && maturin develop --release)` |
| `tests/test_readme_markdown.py` fails on `#` heading | A line starts with 1–3 spaces followed by `#` (even inside a fenced code block) | Align comments at column 0 or 4+ spaces inside code blocks |
| `tests/test_training_dashboard.py` fails after editing `README.md` | Model leaderboard table columns changed (`registry.py` parses the 9-column table) | Restore the 9-column table schema with `` `md5` `` in column 8 |
| Unexpected `torch.is_grad_enabled() == False` in a test | Importing `experiments/benchmarks/bench_common.py` disables grad globally at import time | Import `bench_common` lazily in a helper/subprocess and restore grad state |
| `gnubg-ext` tests fail to find binary | `gnubg` not on `PATH` or `GNUBG_CMD` invalid | Install GNUbg 1.08.003 and put it on `PATH` or export `GNUBG_CMD=/abs/path/to/gnubg` |

---

**Next:** Ready to certify a candidate checkpoint? Follow the 3-tier protocol in **[Evaluation, Statistical Power & Promotion Gates](evaluation-and-gates.md)**.
