# PureTD: 3- and 4-ply search in Rust (plan)

Approved plan, 4 December 2026. No code has been written yet. Ply numbering follows gnubg: 0-ply is the static net evaluation.

## Summary

Build a new Rust crate, `puretd-search`, with one generic n-ply search for analysis on Apple Silicon. It covers 0- to 4-ply for cubeful money nets, prob5 nets and Janowski. It is exposed to Python through PyO3/maturin. Move generation stays in the existing portable C code. The net forward pass is new Rust code using NEON and Apple Accelerate, because the existing fast C backends only accelerate x86 (AVX2/AVX-512 or OpenBLAS).

- **Why Rust and not more C:** today's 2-ply is two levels written out by hand in Python (`td_agent.py:742`, `td_agent.py:1706`). A recursive search with per-level filters, a shared cache and threads is easier to get right in Rust.
- **Ply numbering stays gnubg's:** 0-ply is the static net eval, and each further ply adds one 21-roll expansion plus a move choice.
- **Built for analysis:** the defaults favour accuracy on a single position over throughput across many games. Root and level-1 filters are wider, and results report the equity of every candidate (plus win, gammon and backgammon probabilities for prob5).
- **The main cost driver:** with k = 1 at the deepest levels, one evaluation needs about 420 net forwards at 1-ply, 9.2k at 2-ply, 194k at 3-ply and 4.1M at 4-ply. 4-ply is only practical with filters, a cache and every performance core in use.
- **Validation anchor:** the Rust engine must reproduce the existing 0/1-ply results (C API, `ProbAgent`, `JanowskiAgent`) and the Python 2-ply exactly, at the same k. Then 3- and 4-ply are checked against exact bearoff tables and in paired-dice matches.

## Current state

The codebase searches to 2-ply at most, and only the slow Python `TDAgent` reaches it. Every fast path stops at 1-ply.

| Component | Depths | Where | What carries over to Rust |
| --- | --- | --- | --- |
| `TDAgent` (Python) | 0, 1, 2 | `td_agent.py:742` (cubeless), `td_agent.py:1706` (cubeful), cube at `td_agent.py:977` | The 2-ply semantics: top-k filter at level 1, opponent cube decision at level 2, terminal handling |
| `libpuretd` C API | 0, 1 | `c_api/puretd.c:1157` rejects plies > 1 | Move generation, encoders, 1-ply root filter (`bgc_set_search`), bearoff routing |
| `bg_nply.c` | 0, 1, 2 (values only) | `bgn_value_2ply_cubeful`, `bgn_value_2ply_generic` | A second C reference for 2-ply values, used for training targets |
| `ProbAgent` (prob5) | 0, 1 | `prob_agent.py:171` | Cubeless prob5 reduction (5 outputs to equity) |
| Janowski / bearoff agents | 0, 1 | `play_models.py:329` | Cube layer on top of cubeless probabilities |

Facts that shape the design:

- **The net sees the cube.** Cubeful nets take 200 inputs: 196 board inputs plus 4 cube features (centered, mine, theirs, is_cube_action). Each cube state therefore needs its own forward, but they share the board encoding.
- **Only the cubeless 2-ply has a cache.** The Python transposition table caches 1-ply values by board key (`td_agent.py:243`, capped at 2M entries and cleared all at once when full). The cubeful 2-ply has no cache.
- **The opponent's cube is handled by hand.** At level 2 the cubeful 2-ply weighs the opponent's double as max(no double, min(2 × after-take, 1)), using 1-ply values (`td_agent.py:1786`).
- **Measured speed today**, per decision on one Zen 3 core with the simd backend: 0-ply checker play 0.12 ms, 1-ply checker play 39 ms, 1-ply cube 2.4 ms (`c_api/README.md`). That works out to roughly 4.6 µs per evaluated position at 1-ply.

## Architecture

One recursive function evaluates a position at depth d for a small set of cube contexts at once. It is the same function for cubeless and cubeful play and for every depth from 0 to 4.

```mermaid
flowchart TD
    PY["play_models.py and Python agents"] --> PYO["puretd-py: PyO3 + maturin, GIL released"]
    CC["C or app consumers (if needed)"] -.-> CAPI["puretd-capi: optional, cbindgen"]
    PYO --> S["puretd-search (pure Rust)<br/>eval(pos, cubes, d) for 0 to 4 ply, per-level MoveFilter<br/>up to 3 cube contexts per node, shared cache, rayon"]
    CAPI -.-> S
    S --> SYS["puretd-sys: cc builds bg_engine.c, bindgen bindings"]
    S --> NN["puretd-nn (Rust): NEON + Accelerate forward"]
    S --> BO["Bearoff tables: exact leaves at any depth"]
    SYS --> BG["bg_engine.c (C): move generation, encoding"]
    BIN["BGNN .bin weights<br/>export_weights.py from .pt"] --> NN
```

Python calls into Rust through PyO3. The search makes no direct C calls. It goes through two traits: `puretd-sys` implements move generation with the existing C code, and `puretd-nn` implements the forward pass in Rust for Apple Silicon.

### The recursion

```text
eval(pos, cubes[1..=3], d) -> equity per cube context, mover's view
  d == 0: one batched forward (one row per cube context)
  d >= 1: for each of the 21 rolls (weight 1/36 or 2/36):
      moves = movegen(pos, roll)                  forced pass: child = pos with turn switched
      score every move at 0-ply, all cube contexts in one batch
      keep = filter[d].apply(scores)              top-k within threshold, terminals always kept
      for each kept child: v = -eval(child, flip(cubes), d - 1)
      per cube context: best over terminals and kept children
  apply the mover's cube decision per context (below), then return the weighted sum
```

- **Checker decision at n-ply:** score each root candidate as `-eval(child, cubes, n)`, after a root filter. This matches today's meaning: 0-ply scores the children statically, and a 1-ply decision expands the opponent's 21 rolls once.
- **Cube decision at n-ply:** `eval(pos, {no double, after take}, n)` in one call, then the usual offer/take rule.

### Per-level move filter

`MoveFilter { keep: u8, thresh: f32 }` per depth, in the style of gnubg's move filters. It generalises the two filters we already have:

- the root filter: `bgc_set_search.root_thresh`, with 0.08 in the benchmarks;
- the inner filter: `twoply_k`. Setting `keep = all` gives exact full-width search, which is the validation mode.

The defaults are analysis presets: wide at the top, narrow at the bottom. The values below are starting points to tune in phase 6.

| Preset | Root | Level 1 | Level 2 | Level 3 |
| --- | --- | --- | --- | --- |
| `analysis-2ply` | keep 8, within 0.16 | keep 3 | — | — |
| `analysis-3ply` | keep 8, within 0.16 | keep 3 | keep 1 | — |
| `analysis-4ply` | keep 5, within 0.12 | keep 2 | keep 1 | keep 1 |
| `exact` | all | all | all | all |

2-ply parity runs use the k the Python reference was called with.

### Cubeful handling without a 2^d blow-up

- **Values are per cube unit.** Then the cube's value never needs its own context. Only the owner (centered, mover, opponent) and whether gammons count are left, so at most 3 contexts per node.
- **The contexts share movegen and encoding.** Their rows differ only in the 4 cube inputs, so the layer-0 delta in `puretd-nn` makes the extra rows almost free.
- **Cube decisions happen at the mover's node:** v = max(v_nd, min(2 × v_take, +1)). This is the rule from the current 2-ply, applied wherever the mover may double.
- **A compatibility flag keeps 2-ply parity:** `cube_levels = OpponentOnly` restricts cube decisions to the levels today's 2-ply uses.
- **Move choice is made per cube context.** The kept set is the union of each context's top-k. As a result, a context never gets a worse move just because it shares the tree with another one.

### prob5 and Janowski

Both plug into the same recursion as leaf evaluators. The search itself doesn't change.

- **prob5, cubeless:** the leaf returns the 5 clamped probabilities. The recursion backs up the probability vector of the move it chose, ranked by cubeless equity. Analysis can then show win, gammon and backgammon chances at any depth, not only equity.
- **Janowski, cubeful:** the leaf turns prob5 probabilities into per-unit cubeful equity for each cube context, using the formula and settings in `janowski_agent.py` (`cube_fold` and `fold_0ply`). From there the cube contexts, cube decisions and move choice work exactly as they do for cubeful nets.
- **The same bearoff tables** supply exact probabilities as leaves for both, as `JanowskiAgent` does today (`_bearoff_probs`).

### Transposition cache

- **Key:** 64-bit Zobrist hash of (board, turn) plus cube owner, gammons-count flag and depth. **Value:** equity.
- **Store:** a fixed-size table shared by all threads, sharded with 2-way buckets, replacing the shallower entry. The analysis default is 1 GB (about 2^26 entries of 16 bytes).
- **Results stay deterministic.** A cached value is an exact function of its key, so threading changes speed, never results.
- **Bearoff positions** go to the existing exact tables at any depth and are treated as leaves.

### Parallelism

- `rayon` runs root candidates and first-level rolls in parallel.
- Each thread gets its own scratch space (move buffers, input rows) through `map_init`, so nothing in the inner loop allocates or locks, apart from the cache.

On Apple Silicon, the default thread count equals the number of performance cores (10 on the M4 Pro). The search runs with the user-interactive QoS class, so macOS schedules it on the performance cores. Efficiency cores are opt-in.

## Integration with Python and C

Use PyO3/maturin for Python. Link the existing C move generator. Write the forward pass in Rust, because the existing fast backends don't accelerate Apple Silicon: `simd` dispatches to AVX2/AVX-512 and otherwise falls back to scalar code, and `cblas` links OpenBLAS `.so` files found the Linux way. The existing `libpuretd` C ABI stays as it is. A Rust C ABI is deferred until a C or app consumer turns up.

### Cargo workspace

| Crate | Role | Depends on |
| --- | --- | --- |
| `puretd-sys` | Compiles `c_engine/bg_engine.c` (move generation, encoding) and `c_inference/nn_eval.c` with the `cc` crate (clang on macOS), plus `bindgen` bindings | existing C sources, unchanged |
| `puretd-nn` | Rust forward pass: NEON kernels through `std::arch::aarch64`, Accelerate `cblas_sgemm` for large batches, a layer-0 delta like the simd backend's | BGNN `.bin` |
| `puretd-search` | Pure-Rust search: the `MoveGen` and `Evaluator` traits, recursion, filters, cube contexts, leaf evaluators (cubeful, prob5, Janowski), cache, rayon | `puretd-sys`, `puretd-nn` |
| `puretd-py` | PyO3 module `puretd_rs`, built by maturin, with `.pyi` stubs for Pyright | `puretd-search` |
| `puretd-capi` (deferred) | `bgr_*` C ABI via cbindgen, only if a non-Python consumer appears | `puretd-search` |

- **Forward-pass parity:** `nn_eval.c`'s scalar forward is the reference. The Rust forward must match it within 1e-5 on every net in `best_models/` before any search work relies on it. That way search bugs and forward bugs never mix.
- **NEON or Accelerate:** both get benchmarked in phase 1. Accelerate's `cblas_sgemm` should win on large batches (a 1-ply expansion has hundreds of rows). Hand-written NEON with the layer-0 delta should win on small ones. The `Evaluator` can choose by batch size.
- **Keeping the C ABI possible:** search code never touches Python types. Adding `puretd-capi` later is a thin wrapper, so the open question about outside consumers doesn't block anything.

### Loading nets

- **Rust reads the same BGNN `.bin` files** that `export_weights.py` writes and `bgc_open` reads. Rust never loads `.pt` files and never needs torch.
- **The engine kind is derived the same way `bgc_open` does it.** The encoder name and output mode give `PROB`, `EQUITY`, `CUBEFUL` or `PROB5`, so a net opens in Rust exactly when it opens in C.
- **First milestone check:** open every file in `best_models/` and compare 0-ply values against `bgc_value`.

### Python surface

The agent matches `CAgent`'s interface, so `play_models.py` can use it as another side type. It needs per-side depth flags such as `--depth1` and `--depth2`, because `--plies` already sets gnubg's depth.

```python
from puretd_rs import Engine

engine = Engine.open("best_models/cubeful_money_512_512_256_256.bin")  # threads = P-cores
rows = engine.analyze_moves(state, dice=(3, 1), cube=cube, preset="analysis-3ply")
for r in rows[:5]:
    print(r.move, r.equity, r.depth)      # prob5: r.probs = (win, gammon, bg, ...)
cube_eval = engine.analyze_cube(state, cube=cube, plies=4)

jan = Engine.open_janowski("best_models/cubeless_prob5_512_512_256_256.bin")
```

Build with uv and maturin as the PEP 517 backend: `uv run maturin develop --release`, with an `aarch64-apple-darwin` wheel as the main target. CI runs `cargo clippy`, `cargo fmt --check`, Ruff and Pyright on the stubs, on a macOS arm64 runner.

## Phases and milestones

There are seven phases. Each ends at a gate that can be tested, and no phase starts until the one before it passes its gate. Phases 1 to 3 rebuild what already exists on Apple Silicon. New depth arrives in phase 4.

1. **Scaffold, nets and the forward pass.** Build the Cargo workspace, `puretd-sys` (C movegen through `cc`), `puretd-nn` (NEON and Accelerate) and a maturin wheel for arm64.
   - Gate: every net in `best_models/` opens with the same kind as `bgc_open`. Rust forwards match `nn_eval.c` within 1e-5. Forwards per second are measured on the M4 Pro, and the cost model under Performance targets is updated with those numbers.
2. **0/1-ply search, all net types.** Write the recursion at d ≤ 1, the root filter, terminals, forced passes and bearoff leaves, plus the cubeful, prob5 and Janowski leaf evaluators.
   - Gate: checker and cube decisions match `libpuretd` built with the `ref` backend on the Mac (kinds CUBEFUL, PROB5 and PROB5JAN) 100%, on the same counts as `c_api/README.md`, outside near-ties.
3. **Generic n-ply, cubeless.** Add per-level filters, the transposition cache and rayon.
   - Gate: 2-ply values match `TDAgent.value_twoply_checker` and `bgn_value_2ply_generic` within 1e-4 for k = 1, 3 and all.
4. **Cubeful n-ply.** Add cube contexts, the cube decision at each node and the `OpponentOnly` compatibility flag.
   - Gate: with the flag on, cubeful 2-ply matches `value_twoply_checker_cubeful_filtered` and `bgn_value_2ply_cubeful` within 1e-4. Offer and take at 2-ply match `TDAgent` at `twoply_k > 0`.
5. **prob5 and Janowski beyond 1-ply.** There is no 2-ply reference for these nets, so they are checked by consistency.
   - Gate: Janowski n-ply with all folds off equals prob5 n-ply equity. Full-width (`exact`) results agree with exact bearoff tables. Every invariant under Validation holds.
6. **3-ply, 4-ply and the analysis presets.** Turn on depths 3 and 4. Tune the presets and the cache, and batch across rolls.
   - Gate: the correctness checks under Validation pass and the Apple Silicon targets are met.
7. **Strength and rollout.** Add the analysis API and a `play_models.py` side type, then run paired-dice matches. Document the presets.
   - Gate: n-ply vs (n-1)-ply results for the cubeful, prob5 and Janowski nets are published in `experiments/`.

Deferred until needed: the `puretd-capi` C ABI, and porting move generation from C to Rust.

## Validation

Depths 0 to 2 have references in the repo, so they are checked for exact parity. Depths 3 and 4 have none, so they are checked against exact answers where those exist, against brute force on small cases, and by playing strength.

| Depth | Reference | Positions | Pass bar |
| --- | --- | --- | --- |
| forward | `nn_eval.c` scalar forward | `experiments/benchmarks/fixedpool_positions.json` and `fixedpool_cubeful_positions.json`, every net | within 1e-5 |
| 0, 1 cubeful | `bgc_value`, `bgc_value_1ply`, `bgc_best_move`, `bgc_offer_double` (`ref` backend) | the same counts as `c_api/README.md` | values within 1e-4, decisions 100% outside near-ties |
| 0, 1 prob5 | `ProbAgent` at plies 0 and 1, C API kind PROB5 | 2k pool positions | probabilities within 1e-5, decisions as above |
| 0, 1 Janowski | `JanowskiAgent` defaults, `bgc_open_janowski` | 2k cubeful pool positions, centered and owned cubes | offer, take and checker play as above |
| 2 cubeless | `TDAgent.value_twoply_checker`, `bgn_value_2ply_generic` | 2k pool positions, k = 1, 3, all | values within 1e-4, decisions equal outside near-ties (gap < 1e-4) |
| 2 cubeful | `value_twoply_checker_cubeful_filtered`, `bgn_value_2ply_cubeful`, TDAgent cube at `twoply_k` | 2k pool positions, centered and owned cubes, Jacoby on and off | same as above, with `OpponentOnly` set |
| 2 to 4, prob5 and Janowski | Janowski with folds off vs prob5 equity, at the same depth | 2k pool positions | equal within 1e-5 |
| 3, 4 | exact bearoff tables (`bearoff.py`, `tests/bearoff_gnubg_ts.json`) | bearoff and late-race positions | error vs exact shrinks or holds as depth grows |
| 3, 4 | the Rust search itself under the `exact` preset | 200 short-race positions where full width is cheap | analysis presets pick the same move in at least 98% |
| 3, 4 | paired-dice matches (`experiments/head_to_head/variance.py`) | 20k games per pairing | n-ply beats (n-1)-ply with a 95% CI above 0 |

Invariants to check on every run:

- **Symmetry:** mirroring the board and swapping the turn negates the equity.
- **Cube monotonicity:** a cube owned by the mover is worth at least as much to them as a centered cube, which is worth at least as much as one the opponent owns.
- **Cache transparency:** results are identical with the cache on and off, and with 1 or 10 threads.
- **Python tests:** the parity cases go into `tests/` as pytest files next to `test_c_api.py`, so the existing suite guards them.

## Performance targets

With the analysis presets, a full move analysis should take about 3 s at 3-ply and about 25 s at 4-ply on the M4 Pro's 10 performance cores. Both figures rest on one assumption that hasn't been checked: that a forward pass on an M-series performance core costs about what it costs on Zen 3 today. Phase 1 measures the real figure and the targets get recalibrated then.

Forwards for one n-ply evaluation, with m legal moves per roll on average (assumed to be 20) and k children kept per roll:

```math
C(0) = 1,\quad C(1) = 21\,m,\quad C(d) = 21\,\bigl(m + k\,C(d-1)\bigr)\ \text{for } d \ge 2
```

A move analysis costs R × the top-level cost, where R is the number of root candidates the preset keeps. The level-1 term uses that level's k. Today's 1-ply decision is about 8.4k forwards in 39 ms on one Zen 3 core, about 4.6 µs per forward. That is the stand-in figure until the Mac is measured. Parallel times assume an 8× speed-up on the M4 Pro's 10 performance cores.

| Preset | Forwards per move analysis | 1 core (estimate) | 10 P-cores (estimate) | Target |
| --- | --- | --- | --- | --- |
| `analysis-2ply` (R 8, k 3) | 215k | 1.0 s | 0.13 s | ≤ 0.5 s |
| `analysis-3ply` (R 8, k 3, 1) | 4.7M | 21 s | 2.7 s | ≤ 5 s |
| `analysis-4ply` (R 5, k 2, 1, 1) | 41M | 188 s | 24 s | ≤ 60 s |

Other targets, all on Apple Silicon:

- **Forward pass (phase 1 gate):** at least as fast per position as the `simd` backend on Zen 3 (about 4.6 µs within a 1-ply batch). If NEON plus Accelerate falls short, every target above scales up by the same factor.
- **Cube analysis at 4-ply:** ≤ 30 s, with both cube contexts in one pass.
- **Cubeful and Janowski overhead:** no more than 1.5× the cubeless time at the same depth.
- **Thread scaling:** at least 7.5× at 3- and 4-ply on the 10 performance cores.
- **Memory:** a 1 GB cache by default for analysis (the Mac has 64 GB), configurable. No allocation in the inner loop.
- **Progress:** an analysis returns its shallower results first (1-ply, then 2-ply, and so on), so a 4-ply run shows useful numbers within a second.

## Risks and decisions

The biggest risk is not the port. It's that deeper search may add little strength to nets that were trained on 0- and 1-ply targets. Phase 7 measures that before anyone relies on 4-ply.

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Deeper search gains little, or values swing between odd and even depths | 4-ply analysis costs about 9× more than 3-ply for no gain | Measure n vs n-1 in paired-dice matches for every net type. Show the depth next to each number in analysis output |
| The Rust forward on Apple Silicon is slower than assumed | Every time target scales up by the same factor | Phase 1 measures it before any search work. Try both NEON and Accelerate. Fall back to the narrower presets |
| The Rust forward drifts from `nn_eval.c` (summation order, fused multiply-add) | Parity failures that look like search bugs | 1e-5 forward gate in phase 1. The `ref` backend is the oracle for 0/1-ply on the Mac |
| 2-ply parity breaks on float order or tie-breaking | Phase 3 or 4 stalls | Compare decisions with a near-tie tolerance and log every mismatch with its position |
| Janowski at depth has no reference beyond 1-ply | A subtle cube error at 3- and 4-ply | Folds-off equals prob5, bearoff exactness, cube monotonicity, and paired-dice play against Janowski 1-ply |
| Cubeful recursion is wrong in a subtle way (Jacoby, owned cube, gammons) | Bad cube actions at depth | Use the `OpponentOnly` flag for parity first, then the invariants. Test Jacoby on and off |
| macOS puts search threads on efficiency cores | Uneven, slower analysis | Default threads = P-cores, user-interactive QoS. Report the core count used |

### Decisions (4 December 2026)

- **Net types:** cubeful money, prob5 and Janowski are all in the main plan (phases 2 and 5).
- **Main use:** analysis. The filter defaults are the analysis presets, and output lists every candidate with its depth.
- **Outside consumers:** probably none, but not certain. `puretd-capi` is deferred, and nothing in the design blocks adding it later.
- **Hardware:** only Apple Silicon matters. The forward pass moves to Rust (NEON and Accelerate), and all targets are for the Mac.
- **Inner move ranking:** cubeful 0-ply per cube context, as planned.
- **Target machine:** Mac mini with an M4 Pro and 64 GB of memory. It has 14 cores, 10 of them performance cores and 4 efficiency cores. All time targets assume this machine.
