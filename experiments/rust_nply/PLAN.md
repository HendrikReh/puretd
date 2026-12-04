# PureTD: 3- and 4-ply search in Rust (plan)

Approved plan, 4 December 2026, revised the same day after a review against the code (the changes are listed under Review corrections). No code has been written yet. Ply numbering follows gnubg: 0-ply is the static net evaluation.

## Summary

Build a new Rust crate, `puretd-search`, with one generic n-ply search for analysis on Apple Silicon. It covers 0- to 4-ply for cubeful money nets, prob5 nets and Janowski. The cubeless-money and DMP nets are supported too, because the existing 2-ply references run on them. It is exposed to Python through PyO3/maturin. Move generation stays in the existing portable C code. The net forward pass is new Rust code using NEON and Apple Accelerate, because the existing fast C backends only accelerate x86 (AVX2/AVX-512 or OpenBLAS).

- **Why Rust and not more C:** today's 2-ply is two levels written out by hand in Python (`td_agent.py:742`, `td_agent.py:1706`). A recursive search with per-level filters, a shared cache and threads is easier to get right in Rust.
- **Ply numbering stays gnubg's:** 0-ply is the static net eval, and each further ply adds one 21-roll expansion plus a move choice.
- **Built for analysis:** the defaults favour accuracy on a single position over throughput across many games. Root and level-1 filters are wider, and results report the equity of every candidate (plus win, gammon and backgammon probabilities for prob5).
- **The main cost driver:** with k = 1 at the deepest levels, one evaluation needs about 420 net forwards at 1-ply, 9.2k at 2-ply, 194k at 3-ply and 4.1M at 4-ply. Cubeful nets pay this once per live cube context (2 or 3). 4-ply is only practical with filters, a cache and every performance core in use.
- **Validation anchor:** the Rust engine must reproduce the existing 0/1-ply results (C API, `ProbAgent`, `JanowskiAgent`) and the Python 2-ply exactly, at the same k. Then 3- and 4-ply are checked against exact bearoff values and in paired-dice matches.
- **Go/no-go after 2-ply:** once fast 2-ply passes its parity gates, a 2-ply vs 1-ply match decides whether the deeper phases go ahead.

## Current state

The codebase searches to 2-ply at most, and only the slow Python `TDAgent` reaches it. Every fast path stops at 1-ply.

| Component | Depths | Where | What carries over to Rust |
| --- | --- | --- | --- |
| `TDAgent` (Python) | 0, 1, 2 | `td_agent.py:742` (cubeless), `td_agent.py:1706` (cubeful), cube at `td_agent.py:977` | The 2-ply semantics: top-k filter at level 1, opponent cube decision at level 2, terminal handling |
| `libpuretd` C API | 0, 1 | `c_api/puretd.c:1157` rejects plies > 1 | Move generation, encoders, 1-ply root filter (`bgc_set_search`), bearoff routing |
| `bg_nply.c` | 0, 1, 2 (values only) | `bgn_value_2ply_cubeful`, `bgn_value_2ply_generic` | A second C reference for 2-ply values, used for training targets |
| `ProbAgent` (prob5) | 0, 1 | `prob_agent.py:171` | Cubeless prob5 reduction (5 outputs to equity) |
| Janowski / bearoff agents | 0, 1 | `play_models.py:329` | Cube layer on top of cubeless probabilities |
| Bearoff tables and Janowski conversion (C) | 0, 1 | `c_api/puretd_janowski.c` (`bgc_bo_*`, `bgc_jan_equity`) | Linked as they are through `puretd-sys` |

Facts that shape the design:

- **The net sees the cube.** Cubeful nets take 200 inputs: 196 board inputs plus 4 cube features (centered, mine, theirs, is_cube_action). Each cube state therefore needs its own forward, but they share the board encoding.
- **The cubeful net folds the leaf player's cube decision.** The fourth cube input is set when the player on roll at the leaf may double (`td_agent.py:1613`). Explicit cube decisions are only needed above the leaves.
- **Most of a forward is past layer 0.** The 4-layer cubeful net costs about 561k multiply-adds per row, and layer 0 (200 × 512) is under a fifth of that. Rows that share a board but differ in their cube inputs share only layer 0.
- **Only the cubeless 2-ply has a cache.** The Python transposition table caches 1-ply values by board key (`td_agent.py:243`, capped at 2M entries and cleared all at once when full). The cubeful 2-ply has no cache.
- **The opponent's cube is handled by hand.** At level 2 the cubeful 2-ply weighs the opponent's double as max(no double, min(2 × after-take, 1)), using 1-ply values (`td_agent.py:1786`).
- **The 2-ply references run on cubeless-money and DMP nets.** `TDAgent` takes those nets, and DMP values flip as 1 − p (`td_agent.py:297`). prob5 has no 2-ply today: `ProbAgent` accepts plies 0 and 1 only.
- **`best_models/` holds only `.pt` checkpoints.** The BGNN `.bin` files Rust reads have to be exported first.
- **What builds on the Mac today:** the C API with the `ref` backend builds as it is (`bash c_api/build.sh ref`, checked 4 December 2026). The `simd` backend does not compile there (x86 intrinsics), so `ref` is the only C backend on the Mac. `bg_nply.c` does not build either, because `build_nply.sh` needs an OpenBLAS found through `ldconfig`.
- **Measured speed today**, per decision on one Zen 3 core with the simd backend: 0-ply checker play 0.12 ms, 1-ply checker play 39 ms, 1-ply cube 2.4 ms (`c_api/README.md`). That works out to roughly 4.6 µs per evaluated position at 1-ply.

## Architecture

One recursive function evaluates a position at depth d for a small set of cube contexts at once. It is the same function for cubeless and cubeful play and for every depth from 0 to 4.

```mermaid
flowchart TD
    PY["play_models.py and Python agents"] --> PYO["puretd-py: PyO3 + maturin, GIL released"]
    CC["C or app consumers (if needed)"] -.-> CAPI["puretd-capi: optional, cbindgen"]
    PYO --> S["puretd-search (pure Rust)<br/>eval(pos, cubes, d) for 0 to 4 ply, per-level MoveFilter<br/>up to 3 cube contexts per node, shared cache, rayon"]
    CAPI -.-> S
    S --> SYS["puretd-sys: cc builds bg_engine.c and the C API core, bindgen bindings"]
    S --> NN["puretd-nn (Rust): NEON + Accelerate forward"]
    SYS --> BG["bg_engine.c (C): move generation, encoding"]
    SYS --> BO["puretd_janowski.c (C): bearoff tables, Janowski conversion"]
    BIN["BGNN .bin weights<br/>export_weights.py from .pt"] --> NN
```

Python calls into Rust through PyO3. The search makes no direct C calls. It goes through traits: `puretd-sys` implements move generation, bearoff lookups and the Janowski conversion with the existing C code, and `puretd-nn` implements the forward pass in Rust for Apple Silicon.

### The recursion

```text
eval(pos, cubes[1..=3], d) -> value per cube context, mover's view
  d == 0: leaf evaluator, one row per cube context
  d >= 1: for each of the 21 rolls (weight 1/36 or 2/36):
      moves = movegen(pos, roll)                  forced pass: child = pos with turn switched
      score every move at 0-ply, all cube contexts in one batch
      d == 1: v[c] = best 0-ply score             no second forward
      d >= 2: keep[c] = filter[d].apply(scores[c])    top-k within threshold, terminals always kept
              each kept child, for the contexts that kept it:
                  flip(eval(child, flip(cubes), d - 1))
              v[c] = best over terminals and keep[c]
      sum[c] += weight * v[c]
  then apply the mover's cube decision to the sums, per context (below)
```

- **Checker decision at n-ply:** score each root candidate as `flip(eval(child, cubes, n))`, after a root filter. This matches today's meaning: 0-ply scores the children statically, and a 1-ply decision expands the opponent's 21 rolls once.
- **Cube decision at n-ply:** `eval(pos, {no double, after take}, n)` in one call, then the usual offer/take rule.
- **Flip:** negation for equities, 1 − p for the DMP nets, and swapping the winner's and loser's entries for a prob5 vector.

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

2-ply parity runs use the k the Python reference was called with. The go/no-go match after phase 4 adds a narrower play preset for matches.

### Cubeful handling without a 2^d blow-up

- **Values are per cube unit.** Then the cube's value never needs its own context. Only the owner (centered, mover, opponent) and whether gammons count are left, so at most 3 contexts per node.
- **How many contexts are live:** 2 when a player owns the cube. With a centered cube it is 2 at the first level and 3 below it.
- **The contexts share movegen, encoding and layer 0.** Their rows differ only in the 4 cube inputs, so the layer-0 delta in `puretd-nn` covers layer 0. Every later layer runs in full for every row, and those layers are most of the cost. A cubeful net therefore costs about one forward per live context.
- **Janowski gets its contexts almost free.** Its net is cubeless, so one forward per position serves every context. Extra cost arises only where contexts keep different moves and their subtrees part.
- **The leaf rule for cubeful nets:** is_cube_action is set when the player on roll at the leaf may double (cube centered or their own), as in `td_agent.py:1613`. An explicit cube decision at a node replaces the net's folded one there, so nothing is counted twice.
- **Cube decisions happen at the mover's node:** v = max(v_nd, min(2 × v_take, +1)), applied to the roll sums. This is the rule from the current 2-ply and equals `janowski.fold_cube_decision`. It applies wherever the mover may double.
- **A compatibility flag keeps 2-ply parity:** `cube_levels = OpponentOnly` restricts cube decisions to the levels today's 2-ply uses. `cube_levels = None` turns them all off, for the dead-cube check in phase 5.
- **Move choice is made per cube context.** Each context keeps its own top-k and takes its best over that set only. A child kept by several contexts is expanded once, for those contexts. A context's value therefore never depends on which other contexts share the tree, which the cache relies on.
- **Tie-breaks follow the references:** Janowski breaks float32 ties by the better cubeless equity (`_pick` in `janowski_agent.py`). With bearoff tables on a cubeful net, table-valued candidates win ties.

### Leaf evaluators

All of them plug into the same recursion. The search itself doesn't change.

- **Cubeful net:** per-unit equity for each cube context, with the leaf rule above.
- **Cubeless money and DMP:** one scalar per position (equity, or P(win) with the 1 − p flip). They exist because the 2-ply references run on these nets.
- **prob5, cubeless:** the leaf returns the 5 clamped probabilities. The recursion backs up the probability vector of the move it chose, ranked by cubeless equity. Analysis can then show win, gammon and backgammon chances at any depth, not only equity.
- **Janowski, cubeful:** the leaf turns prob5 probabilities into per-unit cubeful equity for each cube context, using the formula and settings in `janowski_agent.py` (x = 0.76 by default, `cube_fold` and `fold_0ply`). From there the cube contexts, cube decisions and move choice work exactly as they do for cubeful nets.
- **Bearoff leaves follow today's routing.** Janowski takes exact cubeful values (`race_equity`) for gammon-free positions and exact probabilities through the conversion otherwise. Cubeful nets take `race_equity` as `BearoffTDAgent` does. Cubeless prob5 has no bearoff routing today. In Rust it can take exact probabilities (`bgc_bo_exact_probs5`) as an option, which stays off in parity runs.

### Transposition cache

- **Key:** 64-bit Zobrist hash of (board, turn) plus cube owner, gammons-count flag, depth and the filter settings below that depth.
- **Value:** equity, in 16-byte entries. Cubeless prob5 stores the five probabilities, in 32-byte entries.
- **Store:** a fixed-size table shared by all threads, sharded with 2-way buckets, replacing the shallower entry. The analysis default is 1 GB (about 2^26 equity entries, or 2^25 prob5 entries).
- **Results stay deterministic.** A cached value is an exact function of its key, because each context chooses only among its own kept moves. Threading changes speed, never results.
- **Bearoff positions** go to the existing exact tables at any depth and are treated as leaves.

### Parallelism

- `rayon` runs root candidates and first-level rolls in parallel.
- Each thread gets its own scratch space (move buffers, input rows) through `map_init`, so nothing in the inner loop allocates or locks, apart from the cache.

On Apple Silicon, the default thread count equals the number of performance cores (10 on the M4 Pro). The search runs with the user-interactive QoS class, so macOS schedules it on the performance cores. Efficiency cores are opt-in.

## Integration with Python and C

Use PyO3/maturin for Python. Link the existing C move generator and bearoff code. Write the forward pass in Rust, because the existing fast backends don't accelerate Apple Silicon: `simd` is x86-only and doesn't compile on arm64 (it includes `immintrin.h`), and `cblas` links OpenBLAS `.so` files found the Linux way. The existing `libpuretd` C ABI stays as it is. A Rust C ABI is deferred until a C or app consumer turns up.

### Cargo workspace

| Crate | Role | Depends on |
| --- | --- | --- |
| `puretd-sys` | Compiles `c_engine/bg_engine.c` (move generation, encoding), `c_inference/nn_eval.c` and the C API core with the `ref` backend (`c_api/puretd.c`, `puretd_collect.c`, `puretd_janowski.c`, `backend_ref.c`) with the `cc` crate (clang on macOS), plus `bindgen` bindings | existing C sources, unchanged |
| `puretd-nn` | Rust forward pass: NEON kernels through `std::arch::aarch64`, Accelerate `cblas_sgemm` for large batches, a layer-0 delta like the simd backend's | BGNN `.bin` |
| `puretd-search` | Pure-Rust search: the `MoveGen` and `Evaluator` traits, recursion, filters, cube contexts, leaf evaluators (cubeful, cubeless money, DMP, prob5, Janowski), cache, rayon | `puretd-sys`, `puretd-nn` |
| `puretd-py` | PyO3 module `puretd_rs`, built by maturin, with `.pyi` stubs for Pyright | `puretd-search` |
| `puretd-capi` (deferred) | `bgr_*` C ABI via cbindgen, only if a non-Python consumer appears | `puretd-search` |

- **What the C API core adds to `puretd-sys`:** the bearoff lookups (`bgc_bearoff_open`, `bgc_bo_*`, reading the flat file `bearoff.export_c_tables` writes), the Janowski conversion (`bgc_jan_equity`), and the `bgc_*` 0/1-ply calls as an in-process oracle, so the parity tests run under `cargo test`.
- **Forward-pass parity:** `nn_eval.c`'s scalar forward is the reference. The Rust forward must match it within 1e-5 on every net in `best_models/` before any search work relies on it. That way search bugs and forward bugs never mix. The Rust side also ports the prob5 clamps and, for Janowski, the board-sanity zeroing in `nn_eval.c`. Both are checked against `bgc_value_prob5`.
- **NEON or Accelerate:** both get benchmarked in phase 1. Accelerate's `cblas_sgemm` should win on large batches (a 1-ply expansion has hundreds of rows). Hand-written NEON with the layer-0 delta should win on small ones. The `Evaluator` can choose by batch size.
- **Keeping the C ABI possible:** search code never touches Python types. Adding `puretd-capi` later is a thin wrapper, so the open question about outside consumers doesn't block anything.

### Loading nets

- **Rust reads the same BGNN `.bin` files** that `export_weights.py` writes and `bgc_open` reads. Rust never loads `.pt` files and never needs torch.
- **Exporting comes first.** `best_models/` holds only `.pt` checkpoints. Phase 1 adds a step that exports each one with `export_weights.py` (this needs torch, once) into a git-ignored directory, and the gates run on those exports.
- **The engine kind is derived the same way `bgc_open` does it.** The encoder name and output mode give `PROB`, `EQUITY`, `CUBEFUL` or `PROB5`, so a net opens in Rust exactly when it opens in C.
- **First milestone check:** export and open every net in `best_models/` and compare 0-ply values against `bgc_value`.

### Python surface

The agent matches `CAgent`'s interface, so `play_models.py` can use it as another side type. It needs per-side depth flags such as `--depth1` and `--depth2`, because `--plies` already sets gnubg's depth. `variance.py` handles its sides itself and needs the same side type.

```python
from puretd_rs import Engine

# a BGNN export of best_models/cubeful_money_512_512_256_256.pt
engine = Engine.open("cubeful_money_512_512_256_256.bin")  # threads = P-cores
rows = engine.analyze_moves(state, dice=(3, 1), cube=cube, preset="analysis-3ply")
for r in rows[:5]:
    print(r.move, r.equity, r.depth)      # prob5: r.probs = (win, gammon, bg, ...)
cube_eval = engine.analyze_cube(state, cube=cube, plies=4)

jan = Engine.open_janowski("cubeless_prob5_512_512_256_256.bin")
```

`analyze_moves` and `analyze_cube` take an optional `on_depth` callback, called with the results after each completed depth. That is how a long analysis shows its shallower results first.

Build with uv and maturin as the PEP 517 backend: `uv run maturin develop --release`, with an `aarch64-apple-darwin` wheel as the main target. CI runs `cargo clippy`, `cargo fmt --check`, Ruff and Pyright on the stubs, on a macOS arm64 runner.

## Phases and milestones

There are seven phases. Each ends at a gate that can be tested, and no phase starts until the one before it passes its gate. Phases 1 to 3 rebuild what already exists on Apple Silicon. New depth arrives in phase 4. After phase 4, a strength match decides whether phases 5 to 7 go ahead.

1. **Scaffold, nets and the forward pass.** Build the Cargo workspace, `puretd-sys` (C movegen and the C API core through `cc`), `puretd-nn` (NEON and Accelerate), the BGNN export step and a maturin wheel for arm64.
   - Gate: every net in `best_models/`, exported to BGNN, opens with the same kind as `bgc_open`. Rust forwards match `nn_eval.c` within 1e-5. Forwards per second are measured on the M4 Pro, and the cost model under Performance targets is updated with those numbers.
2. **0/1-ply search, all net types.** Write the recursion at d ≤ 1, the root filter, terminals, forced passes and bearoff leaves, plus the cubeful, cubeless-money, DMP, prob5 and Janowski leaf evaluators.
   - Gate: checker and cube decisions match the `ref` backend linked into `puretd-sys` (kinds PROB, EQUITY, CUBEFUL, PROB5 and PROB5JAN) 100%, on the same counts as `c_api/README.md`, outside near-ties.
3. **Generic n-ply, cubeless.** Add per-level filters, the transposition cache and rayon.
   - Gate: on the cubeless-money and DMP nets, 2-ply values match `TDAgent.value_twoply_checker` and `bgn_value_2ply_generic` within 1e-4 for k = 1, 3 and all. The `bgn_*` values come from fixtures generated on Linux, because `bg_nply.c` doesn't build on the Mac.
4. **Cubeful n-ply.** Add cube contexts, the cube decision at each node and the `OpponentOnly` compatibility flag.
   - Gate: with the flag on, cubeful 2-ply matches `value_twoply_checker_cubeful_filtered` and `bgn_value_2ply_cubeful` (fixtures again) within 1e-4. Offer and take at 2-ply match `TDAgent` at `twoply_k > 0`.
   - Go/no-go match for phases 5 to 7: add the side type for `play_models.py` and `variance.py` and a 2-ply play preset. Then play 2-ply against 1-ply on paired dice, both sides in the Rust engine, with the cubeful, cubeless-money and cubeless prob5 nets. prob5 has no 2-ply reference, so before its match it must pass the symmetry and cache invariants and the two-sided bearoff table check under Validation. A pilot of about 1k pairs per net measures seconds per game and the luck-adjusted standard deviation per pair, and sets the game count for a CI half-width chosen before the run. `variance.py` plays its native sides and its luck reference through the C API and defaults to the `simd` backend, so on the Mac the reference runs on `ref` and the Rust sides plug in the way the gnubg sides do.
   - Go: 2-ply beats 1-ply by at least the threshold set beforehand (see Open decisions), with a 95% CI above 0. The decision is taken per net type: the cubeful result decides deeper search for cubeful nets, and the prob5 result decides it for prob5 and Janowski. If no net passes, phases 5 to 7 don't start without a new decision, and what ships is fast 0- to 2-ply for the cubeful and cubeless nets, with the analysis API for those depths.
5. **prob5 and Janowski beyond 1-ply.** There is no 2-ply reference for these nets, so they are checked by consistency. Cubeless prob5 at 2-ply has already played in the go/no-go match; this phase adds its remaining checks and all of Janowski.
   - Gate: Janowski n-ply in dead-cube mode equals prob5 n-ply equity. Dead-cube mode is x = 0, folds off, `cube_levels = None`, Jacoby off and bearoff routing off, with the same board-sanity setting on both sides (`JanowskiAgent` defaults to on, `ProbAgent` to off). Full-width (`exact`) search reproduces the two-sided bearoff table (see Validation). Every invariant under Validation holds.
6. **3-ply, 4-ply and the analysis presets.** Turn on depths 3 and 4. Tune the presets and the cache, and batch across rolls.
   - Gate: the correctness checks under Validation pass and the Apple Silicon targets are met.
7. **Strength and rollout.** Add the analysis API and play presets for 3- and 4-ply. Run the remaining paired-dice matches: 2-ply vs 1-ply for Janowski, then 3-ply vs 2-ply and 4-ply vs 3-ply for every net type. Document the presets.
   - Game counts: set as in the go/no-go match, from a pilot of about 1k pairs per pairing.
   - Gate: n-ply vs (n-1)-ply results for the cubeful, prob5 and Janowski nets are published in `experiments/`, for every pairing that fits the machine-time budget (see Open decisions).

Deferred until needed: the `puretd-capi` C ABI, and porting move generation from C to Rust.

## Validation

Depths 0 to 2 have references in the repo, so they are checked for exact parity. Depths 3 and 4 have none, so they are checked against exact answers where those exist, against brute force on small cases, and by playing strength.

| Depth | Reference | Positions | Pass bar |
| --- | --- | --- | --- |
| forward | `nn_eval.c` scalar forward | `experiments/benchmarks/fixedpool_positions.json` and `fixedpool_cubeful_positions.json`, every net | within 1e-5 |
| 0, 1 cubeful | `bgc_value`, `bgc_value_1ply`, `bgc_best_move`, `bgc_offer_double` (`ref` backend) | the same counts as `c_api/README.md` | values within 1e-4, decisions 100% outside near-ties |
| 0, 1 cubeless money, DMP | the same calls on kinds EQUITY and PROB | 2k pool positions | as above |
| 0, 1 prob5 | `ProbAgent` at plies 0 and 1, C API kind PROB5 | 2k pool positions | probabilities within 1e-5, decisions as above |
| 0, 1 Janowski | `JanowskiAgent` defaults, `bgc_open_janowski` | 2k cubeful pool positions, centered and owned cubes | offer, take and checker play as above |
| 2 cubeless | `TDAgent.value_twoply_checker`, `bgn_value_2ply_generic` (Linux fixtures), on the cubeless-money and DMP nets | 2k pool positions, k = 1, 3, all | values within 1e-4, decisions equal outside near-ties (gap < 1e-4) |
| 2 cubeful | `value_twoply_checker_cubeful_filtered`, `bgn_value_2ply_cubeful` (Linux fixtures), TDAgent cube at `twoply_k` | 2k pool positions, centered and owned cubes, Jacoby on and off | same as above, with `OpponentOnly` set |
| 2 to 4, prob5 and Janowski | Janowski in dead-cube mode vs prob5 equity, at the same depth | 2k pool positions | equal within 1e-5 |
| 1 to 4 | the two-sided bearoff table at the root, with table routing at the leaves only | gammon-free table positions where full width is cheap, `exact` preset | n-ply P(win) equals the table within 1e-5 |
| 3, 4 | exact bearoff values (`bearoff.py`, `tests/bearoff_gnubg_ts.json`), with bearoff routing off | bearoff and late-race positions | the net-only error vs exact shrinks or holds as depth grows |
| 3, 4 | the Rust search itself under the `exact` preset | 200 short-race positions where full width is cheap | analysis presets pick the same move in at least 98% |
| 2 to 4 | paired-dice matches (`experiments/head_to_head/variance.py`), play preset | game count per pairing from its pilot | n-ply beats (n-1)-ply with a 95% CI above 0. 2-ply vs 1-ply on the cubeful, cubeless-money and cubeless prob5 nets is the go/no-go match after phase 4 |

Two of the bearoff rows need a word of explanation. With routing on, a bearoff position is a table leaf at every depth, so comparing it against the table shows nothing. The table row instead turns routing off above the leaves: the table satisfies the same one-roll recurrence as the search, so full-width search must reproduce it, which tests move generation, flips, roll weights and terminals. The routing-off row tests whether deeper search brings the net closer to the truth.

Invariants to check on every run:

- **Symmetry:** mirroring the board and swapping the turn negates the equity.
- **Cube monotonicity:** a cube owned by the mover is worth at least as much to them as a centered cube, which is worth at least as much as one the opponent owns.
- **Cache transparency:** results are identical with the cache on and off, and with 1 or 10 threads.
- **Python tests:** the parity cases go into `tests/` as pytest files next to `test_c_api.py`, so the existing suite guards them.

## Performance targets

With the analysis presets, a full move analysis on a cubeless net or Janowski should take about 3 s at 3-ply and about 25 s at 4-ply on the M4 Pro's 10 performance cores. A cubeful net takes two to three times as long, because it needs a forward per live cube context. All figures rest on one assumption that hasn't been checked: that a forward pass on an M-series performance core costs about what it costs on Zen 3 today. Phase 1 measures the real figure and the targets get recalibrated then.

Positions evaluated for one n-ply evaluation, with m legal moves per roll on average (assumed to be 20) and k children kept per roll:

```math
C(0) = 1,\quad C(1) = 21\,m,\quad C(d) = 21\,\bigl(m + k\,C(d-1)\bigr)\ \text{for } d \ge 2
```

A move analysis costs R × the top-level cost, where R is the number of root candidates the preset keeps. The level-1 term uses that level's k. Today's 1-ply decision is about 8.4k forwards in 39 ms on one Zen 3 core, about 4.6 µs per forward. That is the stand-in figure until the Mac is measured. Parallel times assume a 7.5× speed-up on the M4 Pro's 10 performance cores, the same figure as the thread-scaling target.

| Preset | Positions per move analysis | 1 core, one context (estimate) | 10 P-cores, cubeless or Janowski (estimate) | 10 P-cores, cubeful net (estimate) | Target |
| --- | --- | --- | --- | --- | --- |
| `analysis-2ply` (R 8, k 3) | 215k | 1.0 s | 0.13 s | 0.3–0.4 s | ≤ 0.5 s |
| `analysis-3ply` (R 8, k 3, 1) | 4.7M | 21 s | 2.9 s | 6–9 s | ≤ 5 s |
| `analysis-4ply` (R 5, k 2, 1, 1) | 41M | 188 s | 25 s | 50–75 s | ≤ 60 s |

On these estimates a cubeful net misses the 3-ply target and is marginal at 4-ply. Phase 6 settles that with measured numbers (see Open decisions).

Other targets, all on Apple Silicon:

- **Forward pass (phase 1 gate):** at least as fast per position as the `simd` backend on Zen 3 (about 4.6 µs within a 1-ply batch). If NEON plus Accelerate falls short, every target above scales up by the same factor.
- **Cube analysis at 4-ply:** ≤ 30 s, with both cube contexts in one pass.
- **Janowski overhead:** no more than 1.5× the cubeless prob5 time at the same depth.
- **Cubeful-net overhead:** no more than 1.1× the cubeless time per live cube context, so at most 3.3× with a centered cube.
- **Thread scaling:** at least 7.5× at 3- and 4-ply on the 10 performance cores.
- **Memory:** a 1 GB cache by default for analysis (the Mac has 64 GB), configurable. No allocation in the inner loop.
- **Progress:** an analysis reports its shallower results first through `on_depth` (1-ply, then 2-ply, and so on), so a 4-ply run shows useful numbers within a second.

## Risks and decisions

The biggest risk is not the port. It's that deeper search may add little strength to nets that were trained on 0- and 1-ply targets. The go/no-go match after phase 4 measures it at 2-ply before any deeper work starts, and phase 7 measures 3- and 4-ply before anyone relies on them.

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Deeper search gains little, or values swing between odd and even depths | 4-ply analysis costs about 9× more than 3-ply for no gain | The 2-ply vs 1-ply match after phase 4 is the go/no-go for deeper search. Measure n vs n-1 in paired-dice matches for every net type. Show the depth next to each number in analysis output |
| The strength matches are too slow or too noisy to settle the question | At the analysis presets, 20k games take about two weeks at 3-ply and about four months at 4-ply, per pairing, assuming roughly 22 decisions per side per game. The unadjusted 10M-game cubeful rows have a ±1.75 mEq interval, which is about ±39 mEq at 20k games | A narrower play preset. A pilot that measures seconds per game and the luck-adjusted spread, and sets the game counts. A machine-time budget for the 4-ply pairing |
| Cubeful nets need a forward per cube context | Cubeful analysis takes 2–3× the cubeless time and misses the 3-ply target | Measure in phase 6. Narrow the cubeful presets or accept the longer times |
| The Rust forward on Apple Silicon is slower than assumed | Every time target scales up by the same factor | Phase 1 measures it before any search work. Try both NEON and Accelerate. Fall back to the narrower presets |
| The Rust forward drifts from `nn_eval.c` (summation order, fused multiply-add) | Parity failures that look like search bugs | 1e-5 forward gate in phase 1. The `ref` backend is the oracle for 0/1-ply on the Mac |
| 2-ply parity breaks on float order or tie-breaking | Phase 3 or 4 stalls | Compare decisions with a near-tie tolerance and log every mismatch with its position |
| `bg_nply.c` doesn't build on the Mac | The second 2-ply reference is missing there | Generate its values on Linux and commit them as fixtures. `TDAgent` stays the live reference on the Mac |
| Janowski at depth has no reference beyond 1-ply | A subtle cube error at 3- and 4-ply | Dead-cube mode equals prob5, the bearoff table check, cube monotonicity, and paired-dice play against Janowski 1-ply |
| Cubeful recursion is wrong in a subtle way (Jacoby, owned cube, gammons) | Bad cube actions at depth | Use the `OpponentOnly` flag for parity first, then the invariants. Test Jacoby on and off |
| macOS puts search threads on efficiency cores | Uneven, slower analysis | Default threads = P-cores, user-interactive QoS. Report the core count used |

### Decisions (4 December 2026)

- **Net types:** cubeful money, prob5 and Janowski are all in the main plan (phases 2 and 5).
- **Main use:** analysis. The filter defaults are the analysis presets, and output lists every candidate with its depth.
- **Outside consumers:** probably none, but not certain. `puretd-capi` is deferred, and nothing in the design blocks adding it later.
- **Hardware:** only Apple Silicon matters. The forward pass moves to Rust (NEON and Accelerate), and all targets are for the Mac.
- **Inner move ranking:** cubeful 0-ply per cube context, as planned.
- **Target machine:** Mac mini with an M4 Pro and 64 GB of memory. It has 14 cores, 10 of them performance cores and 4 efficiency cores. All time targets assume this machine.
- **Go/no-go after 2-ply:** the 2-ply vs 1-ply match runs right after phase 4, not in phase 7, and gates phases 5 to 7. It covers the cubeful, cubeless-money and cubeless prob5 nets, and the decision is taken per net type.

### Open decisions

- **Go threshold:** the smallest 2-ply gain over 1-ply, in mEq per game, that justifies phases 5 to 7. Set it before the match runs.
- **Cubeful time targets:** either narrow the presets for cubeful nets until they meet the targets above, or keep the presets and accept two to three times the cubeless time. Decide in phase 6, with measured numbers.
- **Machine time for the 4-ply matches:** how long the Mac may spend on each 4-ply vs 3-ply pairing. If the pilot shows a pairing doesn't fit, it is dropped and 4-ply is judged on the position checks under Validation alone.

### Review corrections (4 December 2026)

Changes made after checking the plan against the code:

- **Janowski consistency check:** it now uses dead-cube mode. With folds off alone, Janowski at x = 0.76 doesn't equal prob5 equity.
- **Cubeless-money and DMP nets:** added as leaf evaluators in phase 2, because phase 3's 2-ply references run on those nets and DMP flips as 1 − p.
- **Move choice per context:** each context chooses among its own kept moves instead of a union. With a union, a cached value depended on which contexts shared the tree.
- **Cache entries:** the key now includes the filter settings, and prob5 entries hold five probabilities.
- **Cubeful cost:** extra cube contexts share only layer 0, so a cubeful net costs a forward per context. The estimates, the overhead targets and a risk row reflect that.
- **Bearoff checks:** the old rows compared table leaves against the table. They now run with routing off, or with routing at the leaves only.
- **Strength matches:** a pilot, a play preset and a machine-time budget replace the fixed 20k games per pairing.
- **`puretd-sys`:** it also compiles the C API core, which supplies the bearoff lookups, the Janowski conversion and an in-process 0/1-ply oracle.
- **Nets and references on the Mac:** phase 1 exports the `.pt` checkpoints to BGNN, and the `bgn_*` 2-ply values come from Linux fixtures.
- **Smaller fixes:** the recursion no longer re-evaluates children at d = 1 and applies the cube decision to the roll sums. The estimates use the 7.5× thread scaling of the target. `on_depth` delivers shallow-first progress.
