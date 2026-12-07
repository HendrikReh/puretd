# PureTD: Rust Analysis Engine for Apple Silicon (plan)

Revised plan, 5 December 2026, updated after a two-round technical and adversarial review against the codebase (changes are listed under Review corrections). No code has been written yet. Ply numbering follows gnubg: 0-ply is the static net evaluation.

## Summary

Build a native Rust analysis engine (`puretd-search` + `puretd-nn`) designed to embed directly as Cargo crates into a **native Rust desktop backgammon study app** on Apple Silicon (Mac mini M4 Pro, 10 P-cores + 4 E-cores, 64 GB RAM).

The engine delivers two complementary analysis tiers instead of deep `k = 1` expectimax:

1. **Instant interactive tier (`≤ 0.4 s`): bit-exact 0- to 2-ply expectimax** across cubeful money, cubeless money, DMP, cubeless `prob5`, money `Janowski`, and **match play (`prob5` + MET + Janowski)** including Crawford, post-Crawford, and arbitrary match scores.
2. **Deep analysis tier (`3–60 s`): anytime truncated cubeful VR rollouts** (0-ply playouts with common random dice, 36×36 opening stratification, optional 6–12 ply 1-ply variance reduction, live `±SE` error bars, and instant cancellation) for both money and match play.

Optional **3-ply expectimax** (threshold-gated inner filters, no `k = 1`, clamped cubeful outputs) is strictly gated on a contact+cube position-PR benchmark. **4-ply expectimax is out of scope**: forcing 4-ply into 60 s via `k = 1` strips move optimization from plies 2–3, cannot be validated in money H2H on one Mac (2–9 machine-years), and is dominated by truncated cubeful VR rollouts on the same compute budget.

- **Primary consumer is Rust, not Python:** `puretd-search` and `puretd-nn` are embedded directly as Cargo dependencies. `puretd-capi` is dropped. `puretd-py` (PyO3/maturin, localized under `rust/puretd-py/`) is a thin parity, benchmark, and Python-tooling harness.
- **Bit-exact determinism across cache and threads:** `puretd-nn` uses a strictly row-exact **sparse k-list NEON** kernel (sharing layer-0 base across same-board cube columns `196..199` only — never parent-dependent `delta0`, never batch-size kernel switching to `cblas_sgemm`). Roll expectations sum in fixed `0..21` `f64` order, and rollouts seed deterministically per trial index.
- **Move generation and bearoff stay in C:** `puretd-sys` compiles `bg_engine.c` and the bearoff/Janowski lookup core. The C API oracle (`puretd.c`, `puretd_collect.c`, `backend_ref.c`, `nn_eval.c`) sits behind an opt-in `oracle` Cargo feature used only by tests.
- **Validation anchor:** 0/1-ply matches the `ref` C API oracle, `ProbAgent`, `JanowskiAgent`, and `BearoffTDAgent` 100% outside near-ties; 2-ply matches `TDAgent` and natively built `bg_nply.c` (including 2-ply `prob5`); match play (`prob5` + MET + Janowski) matches GNUbg's match formulas on a diverse score/Crawford suite; deeper tiers (rollouts and optional 3-ply) are judged on a **1,000–2,000-position XG++/deep-rollout contact+cube PR benchmark**, not unvalidatable multi-year H2H matches.

## Current state

The codebase searches to 2-ply at most (slow Python `TDAgent` and Linux-centric `bg_nply.c`). Every fast path stops at 1-ply, and only money play (Jacoby on/off) and DMP are implemented in `main` (`modes.py:59-64`, `README.md:3`).

| Component | Depths | Where | What carries over to Rust |
| --- | --- | --- | --- |
| `TDAgent` (Python) | 0, 1, 2 | `td_agent.py:742` (cubeless), `td_agent.py:1706` (cubeful), cube at `td_agent.py:977` | 2-ply semantics: non-terminal top-`k` filter, post-cube `W(pos, c, 2)`, terminal handling |
| `libpuretd` C API | 0, 1 | `c_api/puretd.c:1157` rejects plies > 1 | Move generation, encoders, `expand21` cross-roll dedup (`puretd.c:251-272`), bearoff routing, test oracle |
| `bg_nply.c` | 0, 1, 2 (values only, `k <= 8`) | `c_engine/bg_nply.c:382` (`bgn_value_2ply_generic`), `:509` (`bgn_value_2ply_cubeful`) | Fast C 2-ply value reference for cubeful, cubeless-money, DMP, **and `prob5`** (`bg_nply.py:75`) |
| `ProbAgent` (`prob5`) | 0, 1 | `prob_agent.py:171` | Cubeless `prob5` reduction, 5-vector flip, clamps |
| Janowski / bearoff agents | 0, 1 | `janowski.py`, `janowski_agent.py`, `bearoff_td.py`, `play_models.py:498-536` | Money Janowski formulas, bearoff tiering, tie-breaks |
| Bearoff tables and Janowski (C) | 0, 1 | `c_api/puretd_janowski.c` (`bgc_bo_*`, `bgc_jan_equity`) | Linked through `puretd-sys` (with zero-alloc Rust wrappers for hot paths) |

Facts that shape the design:

- **The cubeful net sees the cube.** Cubeful money nets take 200 inputs: 196 board features plus 4 cube features (`centered`, `mine`, `theirs`, `is_cube_action`). Layer 0 (`200 × 512`) is 18.2% of the 561,408 dense MACs (`13.0%` sparse); later layers run per live cube context.
- **Sparsity is essential on Apple Silicon.** One M4 P-core's 4×128-bit NEON FMA pipes (~72 GMAC/s peak) have a **7.8 µs/pos dense theoretical floor** for 561k MACs. Zen 3 `simd` reaches **~2.0–2.5 µs/row** bare forward (`experiments/benchmarks/results/zen3_5950x_20261014/aggregate.txt:91,95`; `experiments/c_collect/results/baseline.md:82-85`) only via **sparse k-list zero-skipping** (`c_api/backend_simd.c:12-17`: 14% input / 17–28% ReLU density). Dense NEON cannot hit that speed.
- **`prob5` nets are cubeless and compose directly with match play.** One `prob5` forward produces `[P(win), P(wg), P(wbg), P(lg), P(lbg)]` regardless of match score or cube value, making `prob5` + MET + Janowski the fastest path to full match-score analysis for the desktop app.
- **Historical 2-ply gain is already known.** In commit `ed68504`, an older 4L cubeful net (`0-ply PR 1.06` vs today's `0.72` at `README.md:21`) dropped to `PR 0.50` at 1-ply and **`PR 0.22` at 2-ply**. At `PR ~ 0.22`, total remaining error from 2-ply to perfection is only **~6.6–8.8 mEq/game**.
- **PureTD 0-ply is uniquely strong for rollouts.** PureTD 0-ply beats GNUbg 1-ply by `+36.7 mEq/game` (`README.md:5`), costs only **~763 net forwards per full cubeful game** (`experiments/c_collect/results/p5_profile.md:37-39`), and PureTD's luck-adjusted control variate achieves **89.8×–114.5× variance reduction** (`experiments/head_to_head/results/gnubg_vr_20261105/`).
- **`best_models/` holds 29 `.pt` checkpoints (7 top-level production + 22 in `experimental/` & `history/`).** All 29 use ReLU activations and `perspective196` / `cubeful_perspective196` encoders, and export cleanly with `export_weights.py` into **format 2 (`BGNV`)** binary files (`export_weights.py:6-24`).
- **Native macOS build status:** `c_api` `ref` builds cleanly on Apple clang arm64. `bg_nply.c` only needs `openblas_set_num_threads(1)` guarded with `#ifdef __APPLE__` (`BLASSetThreading(BLAS_THREADING_SINGLE_THREADED)` + `-framework Accelerate`, ~5 LOC) or Homebrew OpenBLAS via `BLAS_LIB` to build natively on macOS — Linux fixtures are unnecessary.

## Architecture

The engine exposes a pure-Rust library API (`puretd-search`) backed by `puretd-nn` (sparse row-exact NEON) and `puretd-sys` (C movegen + bearoff data). Both the 0–2 ply expectimax engine and the truncated VR rollout engine share the same `MoveGen`, `Evaluator`, `Bearoff`, `MatchEquityTable`, and `CancelToken` primitives.

```mermaid
flowchart TD
    APP["Native Rust desktop app<br/>(Apple Silicon M4 Pro)"] --> S["puretd-search (pure Rust)<br/>W/V expectimax (0-2 ply, opt. 3-ply)<br/>Truncated cubeful VR rollouts<br/>Match play (prob5 + MET + Janowski)<br/>32 MB L2/SLC cache, rayon, CancelToken"]
    PY["Python parity & bench harness<br/>(play_models.py, variance.py, pytest)"] --> PYO["puretd-py (dev harness)<br/>PyO3 + maturin, GIL released"]
    PYO --> S
    S --> SYS["puretd-sys: cc + bindgen<br/>bg_engine.c, bearoff/Janowski math<br/>(oracle feature: puretd.c, backend_ref.c, nn_eval.c)"]
    S --> NN["puretd-nn (Rust)<br/>Row-exact sparse k-list NEON<br/>cube-only layer-0 sharing, BGNV v2"]
    BIN["BGNV v2 .bin weights<br/>export_weights.py from .pt"] --> NN
    MET["MatchEquityTable<br/>(Kazaross-XG2 default + pluggable)"] --> S
```

### Expectimax recursion: explicit `W` (post-cube) and `V` (pre-cube)

To keep cube decisions, 0-ply leaves, and 2-ply references mathematically clean, the recursion splits into two explicit functions (matching `bearoff.py:271-312`):

- **`eval_post_cube` (`W(pos, ctxs, d)`):** value *after* any cube decision at `pos` has already been made (the mover rolls immediately).
- **`eval_pre_cube` (`V(pos, ctxs, d)`):** value *before* the mover's cube decision at `pos` (includes the mover's double/no-double option when legal).

```text
V(pos, req_ctxs, d) -> value per context in req_ctxs, mover's view
  if d == 0:
      return leaf_pre_cube(pos, req_ctxs)         # cubeful MLP: is_cube_action = can_offer;
                                                  # Janowski: folded (money or match);
                                                  # bearoff TIER_TS/HAZ: with_own_fold = true
  # Context closure: any context where mover can double needs its doubled-after-take context
  w_ctxs = req_ctxs ∪ { after_take(c) for c in req_ctxs if can_offer(c) }
  w = W(pos, w_ctxs, d)
  for c in req_ctxs:
      if can_offer(c) and cube_levels != None:
          V[c] = fold_cube(w[c], w[after_take(c)], drop_value(c), c)
      else:
          V[c] = w[c]
  return V

W(pos, ctxs, d) -> value per context in ctxs, mover's view
  if d == 0:
      return leaf_post_cube(pos, ctxs)            # cubeful MLP: is_cube_action = false;
                                                  # Janowski: unfolded (money or match);
                                                  # bearoff TIER_TS/HAZ: with_own_fold = false
  if bearoff_short_circuit(pos, ctxs):            # TIER_TS / TIER_HAZ only (money); TIER_TS only (match)
      return bearoff_post_cube(pos, ctxs)         # NEVER before terminal checks; NEVER for gammon-possible bearoff
  if cache_hit(W, pos, ctxs, d, filter[d..=2], config_hash):
      return cached
  # Phase 2 from day one: expand21 + cross-roll board dedup (~9-10% fewer rows)
  (rolls, unique_boards, forced_pass_weight) = expand21_dedup(pos)
  # One batched 0-ply forward for all unique non-terminal boards (typically ~380-420 boards)
  # Cubeful MLP runs one row per live context (sharing layer-0 base across cols 196..199);
  # cubeless/prob5/Janowski runs ONE row per unique board for all contexts.
  scores0 = leaf_pre_cube_batch(unique_boards, flip(ctxs))   # flipped to mover's view
  # Forced-pass rolls are grouped and evaluated ONCE, weighted by forced_pass_weight
  for roll in 0..21:                              # parallelized at top levels; summed in fixed 0..21 f64 order
      if forced_pass(roll):
          v[c] = flip(V(switch_turn(pos), flip(ctxs), d - 1))
      elif d == 1:
          v[c] = best over terminals and scores0[roll][c]
      else: # d >= 2
          # Filter applies to NON-TERMINAL moves only; terminals never consume a keep slot
          keep[c] = filter[d].apply(non_terminal_scores0[roll][c])
          for child in union_kept(keep):          # expand each child once for the subset of ctxs that kept it
              child_val = flip(V(child, flip(ctxs_that_kept(child)), d - 1))
          v[c] = best over terminals and { child_val[c] for child in keep[c] }
      sum[c] += weight[roll] * v[c]               # fixed 0..21 f64 accumulation
  store_cache(W, pos, ctxs, d, filter[d..=2], config_hash, sum)
  return sum
```

Entry points:

- **Checker decision at `n`-ply:** screen legal root plays at 0-ply (`root_filter`), then score each kept child as `flip(V(child, flip(cube_ctx), n))` (terminals scored directly).
  - *Note on `TDAgent` 2-ply parity:* `value_twoply_checker_cubeful_filtered` (`td_agent.py:1706`), `bgn_value_2ply_cubeful` (`bg_nply.c:509`), and 2-ply `offer_double` (`td_agent.py:977`) all compute exact `W(pos, c, 2)` — no `OpponentOnly` flag is needed. `TDAgent._choose_checker_twoply_cubeful` (`td_agent.py:1694-1697`) has a quirk that accidentally calls `W(child, ..., 2)` instead of `V(child, ..., 2)` (omitting the opponent's immediate cube decision); parity tests compare `W` directly against `value_twoply_checker_cubeful_filtered` / `bgn_value_2ply_cubeful`, while live play and analysis use the correct `V(child, ...)`.
- **Cube decision at `n`-ply:** compute `(v_nd, v_dt_raw) = W(pos, {c, after_take(c)}, n)` in one call, then apply the money or match cube rule (for money: `v_dt = 2.0 * v_dt_raw`, `v_dp = 1.0`, using `_money_cube_decision` from `td_agent.py:942-959` / `puretd.c:130-136`; for match: `v_dt = v_dt_raw` at cube `2c`, `v_dp = MET(max(0, my_away - c), opp_away)`).
- **Flips and terminal values (mover's view):**
  - Equities (cubeful money, cubeless money, money Janowski): `-v`; terminal = `gammons_count ? game_result : 1.0`.
  - DMP (`PROB`): `1.0 - p`; terminal = `1.0` (opponent `0.0`).
  - `prob5`: `[1.0 - p[0], p[3], p[4], p[1], p[2]]` (`puretd.c:930-934`); terminal = `[1, gr >= 2, gr >= 3, 0, 0]`; equity reduction uses `puretd.c:146-154`'s summation order `(((2*p0 - p4) + p1) + p2) - p3 - 1`.
  - Match MWC (`prob5` + MET + Janowski): `1.0 - mwc`; terminal = `MET(max(0, my_away - gr*c), opp_away)` (no Jacoby in match play).
- **Jacoby cash-vs-fold & cubeful leaf clamping:**
  - Root cube decisions and 1-ply money checker folds follow `_money_cube_decision` (`puretd.c:130-136`): when `jacoby && centered && v_dt > 1.0`, force a cash (`1.0`), even if an unbounded cubeful MLP outputs `v_nd > 1.0`.
  - For 2-ply parity against `td_agent.py:1786` / `bg_nply.c:599`, internal `d >= 2` folds use `max(v_nd, min(2 * v_take, 1.0))` in parity mode; for analysis / optional 3-ply on unbounded cubeful MLPs, clamp leaf outputs to legal payoff bounds (`[-3, +3]`, or `[-1, +1]` where `prob5_impossible_mask` rules out gammons/backgammons).

### Per-level move filter

Replace the ambiguous `{ keep, thresh }` pair with GNUbg-style threshold-gated filtering:

```rust
struct MoveFilter {
    min_keep: u8,    // always keep at least this many non-terminal moves (e.g. 1)
    max_keep: u8,    // hard cap on non-terminal moves (u8::MAX = all)
    thresh: f32,     // keep moves beyond min_keep only if within thresh of best 0-ply score
}
```

- **Terminals never consume a `keep` slot:** best terminal per roll is tracked separately and always included in `v[c]`.
- **Single-survivor behavior:** in `analysis` mode, even 1 surviving candidate is evaluated at the requested depth (never returning a 0-ply score as `select1_root` does in `puretd.c:1117-1120`); in `bgc_set_search` parity mode, `select1_root`'s exact behavior is reproduced (noting `puretd.c:1147` rejects `root_thresh > 0` for `PROB5JAN`).
- **Forced pass at root:** `analyze_moves` returns an empty move list (no legal plays) and the position's pass equity if requested.

| Preset | Root (`0-ply` screen) | Level 1 (`d = 2`) | Level 2 (`d = 3`, optional) | Use |
| --- | --- | --- | --- | --- |
| `analysis-1ply` | `min 1, max all, thresh 0.16` | — | — | Instant preview (~2–5 ms) |
| `analysis-2ply` | `min 2, max 8, thresh 0.16` | `min 1, max 3, thresh 0.08` | — | Default interactive analysis (`≤ 0.4 s`) |
| `play-2ply` | `min 1, max 5, thresh 0.12` | `min 1, max 2, thresh 0.06` | — | Match play / H2H validation |
| `analysis-3ply` *(gated)* | `min 2, max 8` *(from 2-ply)* | `min 1, max 3, thresh 0.06` | `min 1, max 2, thresh 0.04` | Only if Phase 5 position-PR gate passes |
| `exact` | `all` | `all` | `all` | Full-width validation |

No preset uses bare `k = 1` without a threshold: clear rolls automatically expand 1 move while razor-close contact rolls expand 2–3. When iterative deepening runs (`1 → 2` ply, or `2 → 3` ply), deeper root screening re-uses the previous depth's equities rather than 0-ply scores.

### Match play (`prob5` + MET + Janowski)

Match play is a first-class evaluator in `puretd-search`, powered by the existing cubeless `prob5` net plus a pluggable `MatchEquityTable` (defaulting to Kazaross-XG2, matching GNUbg/XG):

- **State representation:** `MatchContext { my_away: u8, opp_away: u8, cube_value: u8, cube_owner: CubeOwner, crawford: bool }`.
- **Live-cube rule:** mover can offer a double iff `!crawford && cube_owner ∈ {CENTERED, MINE} && my_away > cube_value`. Otherwise the cube is dead for the mover (captures Crawford, 1-away leader, and `cube_value >= my_away`, while preserving post-Crawford trailer auto-doubles such as 2-away vs 1-away).
- **Cube-context count in match play:** unlike money play, `cube_value` does not factor out because `c`, `2c`, `4c` map to different MET entries. At `d <= 2`, at most 4 `(cube_value, cube_owner)` contexts are reachable (and fewer near 1-away/Crawford), and because `prob5` is cubeless, **all of them share one single neural-net forward per position**.
- **Leaf conversion (0-ply MWC):**
  - Compute exact dead-cube MWC `E_dead` from the 5 mutually-exclusive outcome probabilities and MET payoffs `M(max(0, a - k*c), b)` / `M(a, max(0, b - k*c))` (handling Crawford and post-Crawford transitions when either side reaches 1-away; no Jacoby in match play).
  - When cube is dead, return `E_dead`. Otherwise compute Janowski live-cube MWC `E_live` using the match-normalized take point and cash point for cube `c → 2c` (generalized Janowski / GNUbg `EvalCubeful` match formulation) and blend `E_match = (1 - x) * E_dead + x * E_live` (`x = 0.76` default, configurable).
  - Pre-cube leaf folds `max(V_nd, min(V_dt, V_dp))` where `V_dp = M(max(0, a - c), b)`.
- **Bearoff routing in match play:** `TIER_TS` (`<= 8` checkers/side, gammon-free) routes to `bgc_bo_ts_win_prob` returning `[P, 0, 0, 0, 0]`, then converts through `MET + Janowski`. Gammon-possible bearoffs expand above `d = 0` and use `bgc_bo_exact_probs5` at `d = 0` leaves. **Match play never routes to money-only `race_equity` / `TIER_HAZ`.**
- **Validation:** 0-ply and 2-ply match equities, cube decisions, Crawford, post-Crawford (including 2-away vs 1-away free-drop / auto-double), gammon-go/gammon-save scores, and dead-cube cases are cross-checked against GNUbg (using Kazaross-XG2 MET and the same `prob5` probabilities / board suite).

### Truncated cubeful VR rollouts (deep analysis tier)

For deep analysis (`3–60 s`) in the desktop app, `puretd-search` provides a first-class rollout engine alongside 0–2 ply expectimax:

- **Playout policy:** PureTD 0-ply checker & cube decisions (stronger than GNUbg 1-ply, ~763 forwards/full game; optional 1-ply playout mode for highest accuracy) with exact bearoff table short-circuiting (`TIER_TS`/`TIER_HAZ` in money play; `TIER_TS` + `exact_probs5` in match play).
- **Variance reduction (VR):**
  1. **Common random dice** across all root candidates in each trial (eliminating shared-dice variance in pairwise candidate differences).
  2. **Quasi-random stratification** of the first 2 rolls (`36 × 36 = 1,296` balanced trials per full stratum, extensible in multiples of 1,296).
  3. **Optional 1-ply luck control variate** (`V(r) - E_R[V(R)]`) for the first `T_vr` plies (e.g., 6 or 12 plies), reusing the exact variance-reduction math already proven at `89.8×–114.5×` VR in `experiments/head_to_head/variance.py`.
  4. **Truncation:** configurable full-game playouts or `T`-ply truncation (`T = 12` default) with cubeful leaf evaluation (`W` or `V` at 0-ply / 1-ply).
- **Bit-exact parallel determinism:** trial `i` derives its dice stream deterministically from `(seed, trial_index = i)` (e.g. SplitMix64/ChaCha8). Workers execute batches of trials independently across **all 14 M4 Pro cores (10P + 4E)** with zero shared transposition cache and zero lock contention, and reduce statistics in fixed `trial_index` order (`f64` Welford/Kahan sum). Results are bit-identical for 1 vs 14 threads.
- **Anytime streaming & cancellation:** emits a `RolloutProgress` update after every completed batch (e.g., every 36 or 108 trials) with per-candidate mean equity/MWC, `±SE`, pairwise difference `±SE` vs current leader, win/gammon/bg breakdown, and trial count. Checks `CancelToken` (`Arc<AtomicBool>`) between trials for sub-5 ms cancellation.

| Rollout Preset | Playout | Truncation / VR | Trials / cand (5 cands) | Est. M4 Pro time (14 cores) | Est. Pairwise Diff SE |
| --- | --- | --- | ---: | ---: | ---: |
| `rollout-fast` | 0-ply cubeful | Full game, 36×36 stratified, common dice | 1,296 | **~2–3 s** | ~6–8 mEq |
| `rollout-std` | 0-ply cubeful | 12-ply + 1-ply VR, stratified, common dice | 1,296 | **~15–20 s** | **~1.5–2.5 mEq** |
| `rollout-deep` | 0-ply cubeful | Hybrid: 6-ply 1-ply VR + full game, common dice | 2,592 | **~25–35 s** | **~1.2–2.0 mEq** |

### Bearoff routing summary

- **Always check terminals first:** `bgc_bo_exact_probs5` does not guard `off >= 15` (`puretd_janowski.c:493-500`) and returns zeros on terminal boards.
- **Money cubeful (`BearoffTDAgent`) and money Janowski:** short-circuit `TIER_TS` and `TIER_HAZ` at any `d >= 0` (dispatching `V` vs `W` to `with_own_fold = true / false`, honoring `bearoff_hazard`). Gammon-possible bearoffs (`off == 0`, `TIER_NONE`) **expand** above `d = 0` and use `bgc_bo_exact_probs5` only at `d = 0` leaves.
- **Cubeless `prob5` (optional, off in parity runs) and Match Janowski:** route `TIER_TS` (`<= 8` checkers/side, automatically gammon-free) to `bgc_bo_ts_win_prob` returning `[P, 0, 0, 0, 0]`; use `bgc_bo_exact_probs5` only outside `TIER_TS` at `d = 0`.
- **Zero inner-loop allocations:** `bgc_bo_race_equity` (`TIER_HAZ`) currently calls `malloc(34 KB)` + full DP with no cache, and `bgc_bo_race_cube_values` / `fold == 0` calls `malloc(608 KB)` (`puretd_janowski.c:375-386, 511-561`). `puretd-search` either ports the ~100-line `exact_tier` / `race_dp3` / `ts_wnd` directly over the `mmap`'d `bgc_bearoff` tables using per-thread scratch + a small per-thread `(im, io)` hazard cache, or wraps lookups with a dedicated bearoff cache so hot loops allocate **zero bytes**.

### Transposition cache (bit-exact, L2/SLC-sized)

`analysis-2ply` visits `< 600` internal `d >= 1` nodes per move (and even optional 3-ply visits `< 12k` internal nodes — `< 1 MB`). Allocating 1 GB wastes 99.5% of RAM and stalls 50–200 ms on first-touch / `memset`.

- **Sizing:** **32 MB default** (fits in M4 Pro's L2/SLC), configurable (`0` to disable, `16 MB` for match workers, up to `256 MB` for multi-position session reuse). Persistent across moves in a session via a generation counter (zero `memset` clear stalls).
- **Concurrency on `aarch64`:** sharded 2-way buckets with **128-byte-aligned** striped spinlocks or per-bucket seqlocks (matching Apple Silicon's 128-byte cache lines; avoids torn reads on 16–48 byte entries and eliminates false sharing across 10 P-cores).
- **Complete key (for bit-exact transparency):**
  - 128-bit Zobrist hash (or 64-bit hash + 29-byte packed board verification as in `puretd.c:214`) — eliminates birthday collisions.
  - `folded: bool` (`W` vs `V`), `depth: u8`, `filter[d..=2]` (filter settings **at and below** `d`), `config_hash` (`cube_levels`, Janowski `x`/`cube_fold`/`fold_0ply`, `board_sanity`, bearoff/hazard, MET id), and cube/match context (`(cube_owner, gammons_count)` for money; `(my_away, opp_away, cube_value, cube_owner, crawford)` for match).
- **Stored values (no precision loss on hits):** full `f64` equity (24–32 B with metadata), `(f64, f64)` `(val, sec)` for Janowski if `_pick` tie-breaking is enabled at `d >= 2`, and `[f64; 5]` for cubeless `prob5`.

### Parallelism & Apple Silicon scheduling

- **Expectimax (`0–2 ply`, opt. `3-ply`):** flat `rayon` `par_iter` over `(root_cand, roll)` (and `(root_cand, roll, kept_l1)` for cube decisions where `R = 1`, eliminating the 21-roll `7.0×` scaling ceiling on 10 P-cores). Each worker holds pre-allocated depth-indexed scratch (`[DepthScratch; MAX_DEPTH]`, heap-allocated `Play[4096]` buffers — never on thread stacks, never nested `map_init`). Default pool: **10 P-cores** with `QOS_CLASS_USER_INITIATED` (targets P-cores without starving macOS UI during interactive use).
- **Rollouts:** embarrassingly parallel across **all 14 cores (10P + 4E)** with per-worker scratch, zero shared cache, and fixed `trial_index` reduction.
- **Native progress & cancellation:** `analyze_moves`, `analyze_cube`, and `rollout` accept a Rust `CancelToken` (`Arc<AtomicBool>`) and a progress callback (`FnMut(ProgressUpdate)` invoked strictly on the orchestrating thread between iterative-deepening passes or rollout batches).

## Crate layout & Apple Silicon NN backend

### Cargo workspace

Located under `rust/` inside the repo (keeping root `requirements.txt` and existing Python workflows untouched):

| Crate | Role | Depends on |
| --- | --- | --- |
| `puretd-sys` | Compiles `c_engine/bg_engine.c` and bearoff/Janowski data access with `cc` (`-std=c11 -O3 -fvisibility=hidden`, **never** `-ffast-math`, `-DBGC_PROFILE`, or `-DBGC_BF16`), plus `bindgen` bindings. Optional `oracle` feature also compiles `nn_eval.c`, `puretd.c`, `puretd_collect.c`, `puretd_janowski.c`, `backend_ref.c` for in-process `cargo test` parity. | existing C sources |
| `puretd-nn` | Row-exact **sparse k-list NEON** forward pass (`std::arch::aarch64`, 128-byte aligned weight panels, ARM64 32-register tiling), BGNV v2 loader, cube-only layer-0 sharing (`cols 196..199`), prob5 clamps, `prob5_impossible_mask`, `equity5` (`puretd.c:146-154` order). | BGNV `.bin` |
| `puretd-search` | Pure-Rust search & rollout library: `MoveGen` & `Evaluator` traits, `W`/`V` recursion, `expand21` dedup, `MoveFilter`, money + match play (`MatchEquityTable` + Janowski), truncated VR rollouts, 32 MB deterministic cache, `rayon`, `CancelToken`. **Primary embeddable crate for the desktop app.** | `puretd-sys`, `puretd-nn` |
| `puretd-py` *(dev harness)* | Thin PyO3 module `puretd_rs` with localized `rust/puretd-py/pyproject.toml` (built via `maturin develop --release`), `RustAgent(agents.Agent)` adapter for `play_models.py` / `variance.py` / `pytest`. Re-acquires GIL on calling thread for callbacks and calls `py.check_signals()`. | `puretd-search` |

### Thread-safety & C boundary rules (`puretd-sys`)

- **Forbidden C symbol:** never call `get_legal_plays_encoded_21` (`c_engine/bg_engine.c:675`), which uses a non-thread-local `static Play splays[MAX_PLAYS]`. Call `get_legal_plays` (uses `_Thread_local` `movegen_seen`) + `encode_state` with caller-owned scratch buffers.
- **`!Sync` wrappers:** `NNModel` (`nn_eval.c` mutates `buf_a`/`buf_b` despite `const NNModel *`) and `bgc_engine` (`puretd.c:60-106`) remain strictly `!Sync` (thread-confined, oracle tests only).
- **Safe shared C state:** `bgc_bearoff` (`mmap PROT_READ`), `prob5_impossible_mask`, `bgc_jan_equity`, `board_*`.

### Sparse row-exact NEON (`puretd-nn`) & bit-exactness

- **Why sparse k-list NEON (no Accelerate `cblas_sgemm`):**
  1. `cblas_sgemm` is not row-exact (`bgc_backend_row_exact() == 0`), which breaks bit-exact cache/thread transparency (`3A`).
  2. M4 Pro's 10 P-cores sit in 2 clusters of 5 sharing only 2 SME/AMX units, causing severe multi-thread contention under 10 rayon workers, whereas per-core NEON scales cleanly across all 10 P-cores (and 4 E-cores for rollouts).
  3. ReLU hidden layers are 17–28% dense and inputs are ~14% dense (`backend_simd.c:12-17`); sparse k-list zero-skipping cuts MACs 2–5× while keeping accumulation strictly row-exact in fixed `k`-ascending order.
- **Cube-only layer-0 sharing:** for cubeful nets, compute the `0..196` board contribution once per unique board, then add the 1–3 sparse cube columns (`196..199`) in fixed ascending column order. This is **100% bit-identical** to evaluating each full 200-column row independently (unlike parent-based `delta0`, which is forbidden).
- **Weight loading:** `puretd-nn` reads format 2 **`BGNV`** files (magic `"BGNV"`, version `2`, 64-byte `encoder_name`, matching `export_weights.py:6-24` and `bgc_open`). Phase 1 provides a one-time export script (using a local torch venv or pure-stdlib PyTorch zip/tensor reader) into a git-ignored `local-exports/` directory.

### Rust API surface (primary)

```rust
use puretd_search::{
    AnalysisPreset, CancelToken, CubeState, Engine, MatchContext,
    MatchEquityTable, RolloutPreset,
};

// Direct embedding in the native desktop app (no Python, no C ABI)
let cf = Engine::open("cubeful_money_512_512_256_256.bin")?;
let p5 = Engine::open_prob5("cubeless_prob5_512_512_256_256.bin")?
    .with_bearoff("bg_bearoff_c.bin")?
    .with_met(MatchEquityTable::kazaross_xg2());

let cancel = CancelToken::new();

// 1) Instant 0->2 ply interactive analysis (money or match)
let moves = p5.analyze_moves(
    &board,
    (3, 1),
    MatchContext::match_score(5, 3, 2, CubeOwner::Mine, false),
    AnalysisPreset::Analysis2Ply,
    &cancel,
    |depth_update| { /* stream 1-ply, then 2-ply to UI */ },
)?;

// 2) Anytime deep truncated cubeful VR rollout (14 cores, live ±SE)
let rollout = p5.rollout_moves(
    &board,
    (3, 1),
    MatchContext::match_score(5, 3, 2, CubeOwner::Mine, false),
    &moves.top_candidates(5),
    RolloutPreset::Std,
    &cancel,
    |batch_update| { /* stream mean, ±SE, diff ±SE, trials to UI */ },
)?;
```

### Python dev harness (`puretd-py`)

Only what is needed for `pytest` parity, `play_models.py`, and `variance.py`:

- Localized `rust/puretd-py/pyproject.toml` (`maturin develop --release` into the active venv; no repo-wide `uv` migration).
- Thin `RustAgent(agents.Agent)` implementing `choose_checker_action`, `choose_next_state`, `choose_checker_action_cubeful`, `offer_double -> CubeOffer`, `respond_to_double(hint=...)`, `is_cubeful`, `output_mode`, `close()`, plus `.npz` pooling-identity fields in `play_models.py` and `variance.py`.
- All Rust pytest files guard with `pytest.importorskip("puretd_rs")` and `@pytest.mark.slow` so Linux x86_64 `pytest -q tests/` keeps passing unchanged.
- `variance.py` gets a macOS-safe in-process runner (no Linux `/proc`), a `--single-pass` flag (dual-replay restricted to a small sanity check), `workers=10 × threads=1` + 16 MB cache for H2H, `puretd_rs` as the fast luck reference, and permission to use a `CUBEFUL` reference for Janowski matches.

## Phases and milestones

Six focused phases. Each ends at a hard, non-rescalable gate. No phase begins until the previous gate passes.

1. **Phase 1 — Workspace, `puretd-sys`, BGNV export, and sparse row-exact NEON (`puretd-nn`).**
   - Build `rust/` Cargo workspace (`puretd-sys`, `puretd-nn`, `puretd-search`, `puretd-py`), BGNV v2 export for the 7 top-level production nets in `best_models/` (plus optional sweep over all 29), and sparse k-list NEON with cube-only layer-0 sharing.
   - Patch `c_engine/bg_nply.c` (~5 LOC `#ifdef __APPLE__` Accelerate threading) so `libbg_nply.so` builds natively on macOS.
   - **Gate:**
     - Every top-level net opens with the same kind as `bgc_open`.
     - Rust forwards match `nn_eval.c` within `max(1e-5, 1e-4 * |ref|)` (and `bgc_value_prob5` via `bgc_open_janowski` for board-sanity + clamps).
     - **Hard speed gate (no rescaling):** bare sparse NEON forward `≤ 2.5 µs/row` on 1 M4 Pro P-core (batch `n = 400`) **and** `≥ 8.0×` aggregate throughput scaling on 10 P-cores.
2. **Phase 2 — 0/1-ply search, `expand21` dedup, zero-alloc bearoff, and all money/DMP leaf evaluators.**
   - Prerequisite: build bearoff tables + `bearoff.export_c_tables()` locally (`bg_bearoff_c.bin`).
   - Implement `W`/`V` at `d <= 1`, `expand21` 21-roll batching + cross-roll dedup, grouped forced passes, zero-alloc bearoff (`TIER_TS` / `TIER_HAZ` with Rust scratch/cache), `MoveFilter`, and all 5 leaf evaluators (`PROB`, `EQUITY`, `CUBEFUL`, `PROB5`, `PROB5JAN`).
   - **Gate:** 0-ply values within `1e-5` (`test_c_api.py:70`), 1-ply within `1e-4`, checker and cube decisions 100% outside near-ties against `puretd-sys` `oracle` (`ref`), `ProbAgent`, `JanowskiAgent`, and `BearoffTDAgent` (`hazard=True/False`, synthesized `jacoby=False` cases, `dance_state`, `closed_board_state`, bar entry, gammon/bg terminals, `tests/bearoff_gnubg_ts.json`).
3. **Phase 3 — 2-ply expectimax (money, DMP, `prob5`, Janowski), 32 MB deterministic cache, and rayon.**
   - Implement `W`/`V` at `d = 2` with `THEIRS` context closure, 32 MB 128 B-aligned deterministic cache, flat `par_iter` over `(cand, roll)` / `(cand, roll, kept_l1)` with `QOS_CLASS_USER_INITIATED`, iterative-deepening `1 → 2` ply progress callback + `CancelToken`.
   - **Gate:**
     - Cubeless money, DMP, and **`prob5`** 2-ply match natively built `bgn_value_2ply_generic` (`k ∈ {1, 3, 8}` on 2k pool positions) within `1e-4` and `TDAgent` (`k = all` on 50–100 prod + 200 small-net).
     - Cubeful 2-ply `W` matches `bgn_value_2ply_cubeful` (`k ∈ {1, 3, 8}`, Jacoby on & off) within `1e-4`, and 2-ply cube matches `TDAgent(..., oneply=False, twoply_k=k)`.
     - Money Janowski dead-cube mode (`x = 0`, folds off, `cube_levels = None`, Jacoby off, bearoff off, matched `board_sanity`) equals `prob5` equity within `1e-5`.
     - Two-sided bearoff table check (`exact`, leaves-only routing) reproduces **both** cubeless `P(win)` (`bgc_bo_ts_win_prob`) **and** cubeful `V` (`bgc_bo_race_equity`) within `1e-5` at `d = 1, 2`.
     - **Bit-exact invariants hold:** cache on == cache off, 1 thread == 10 threads (0 ULP diff); symmetry preserves mover's-view value; cube monotonicity holds on `jacoby = false`, `exact`, Janowski / bearoff.
     - Latency: `analysis-2ply` cubeless/Janowski `≤ 0.20 s`, cubeful `≤ 0.45 s` on 10 P-cores.
     - Quick sanity H2H (disjoint 1k-pair pilot + 3k-pair confirmation, `variance.py --single-pass`, `capped128` + bootstrap CI, < 0.5 day total) confirms 2-ply beats 1-ply on cubeful, `prob5`, and Janowski (`CI_lo > 0`).
4. **Phase 4 — Match play (`prob5` + MET + Janowski) at 0–2 ply.**
   - Implement `MatchEquityTable` (Kazaross-XG2 default + pluggable loader), `MatchContext` (Crawford, post-Crawford, live/dead cube rules, score transitions), match Janowski conversion, multi-context `cube_value` sharing over single `prob5` forwards, and match bearoff routing (`TIER_TS` + `exact_probs5` only, never money `race_equity`).
   - **Gate:**
     - 0-ply and 2-ply match equities, take/pass/double/too-good decisions, Crawford, post-Crawford (including 2a-1a trailer auto-double), DMP (`1a-1a` matches DMP `P(win)`), dead-cube, and gammon-go/gammon-save scores cross-checked against GNUbg (same Kazaross-XG2 MET + `prob5` inputs) within `1e-4` MWC and 100% decision agreement outside near-ties.
     - All bit-exact cache/thread/symmetry invariants pass in match mode.
5. **Phase 5 — Truncated cubeful VR rollout engine (money & match play).**
   - Implement deterministic per-trial RNG, common random dice, 36×36 opening stratification, 0-ply (and optional 1-ply) cubeful playouts with bearoff short-circuiting, 6–12 ply 1-ply variance reduction (`V(r) - E[V]`), 14-core (10P + 4E) `rayon` execution, anytime `RolloutProgress` streaming (`mean`, `±SE`, pairwise diff `±SE`, win/g/bg breakdown), and sub-5 ms `CancelToken` stop.
   - **Gate:**
     - Bit-exact determinism: 1 thread == 14 threads for identical `(seed, trials)`.
     - Unbiasedness: on gammon-free two-sided bearoff positions (`TIER_TS`), 0-ply / VR rollout mean matches exact cubeless `P(win)` and cubeful `V` within `2 × SE`; on DMP/money/match sanity suites, VR reduces trial variance by `≥ 40×` over raw rollouts.
     - Speed: `rollout-fast` (1,296 full-game trials × 5 cands) `≤ 3.5 s`; `rollout-std` (1,296 12-ply VR trials × 5 cands) `≤ 25 s` on 14 M4 Pro cores.
     - **Position-PR benchmark:** score a committed 1,000–2,000-position contact/prime/blitz/cube benchmark (money + match, labeled by XG++ / deep rollouts) comparing 0-ply, 1-ply, 2-ply, and `rollout-std` — verifying `rollout-std` achieves lower PR than `analysis-2ply` (paired 95% CI on `ΔPR > 0`) in hours, not months.
6. **Phase 6 *(Optional, strictly gated)* — Threshold-gated 3-ply expectimax *(COMPLETED: cube-only 3-ply shipped; checker 3-ply dropped)*.**
   - **Pre-condition (hard kill gate):** Only starts if a 1-day prototype of threshold-gated 3-ply (`min 1, max 3, thresh 0.06` at L1; `min 1, max 2, thresh 0.04` at L2; progressive 2-ply root filter; clamped cubeful outputs) reduces XG++ PR over `analysis-2ply` by **`≥ 0.05` PR** (or `≥ 20%` of remaining error) on the contact+cube benchmark **and** runs cubeful `≤ 10 s` on 10 P-cores with `≤ 0.02` PR pruning loss vs `exact` on contact positions.
   - The money and match cube preset shipped. Checker play stays at 0–2 ply plus truncated VR rollouts. The original report measured pruning against a wider filtered policy. Verification of the 0.02 PR threshold requires an adequately sized full-width comparison.

## Validation

| Layer | Reference | Positions | Pass bar |
| --- | --- | --- | --- |
| Forward pass | `nn_eval.c` scalar forward, `bgc_value_prob5` (`bgc_open_janowski`) | `fixedpool_positions.json` & `fixedpool_cubeful_positions.json`, all 7 top-level nets | `max(1e-5, 1e-4 * |ref|)` |
| 0, 1 ply (all 5 money/DMP kinds) | `puretd-sys` `oracle` (`ref`), `ProbAgent`, `JanowskiAgent`, `BearoffTDAgent` | 2k pool positions + synthesized `jacoby=False` + edge-case suite (`dance_state`, `closed_board_state`, bar, terminals, `bearoff_gnubg_ts.json`) | 0-ply `1e-5`, 1-ply `1e-4`; decisions 100% outside near-ties (gap `< 1e-4`, rate capped) |
| 2-ply cubeless, DMP, **`prob5`** | Native `bgn_value_2ply_generic` (`k ∈ {1, 3, 8}`), `TDAgent` (`k = all`) | 2k pool positions (`k = 1, 3, 8`); 50–100 prod + 200 small-net (`k = all`) | values within `1e-4`, decisions 100% outside near-ties |
| 2-ply cubeful | Native `bgn_value_2ply_cubeful` (`k ∈ {1, 3, 8}`), `TDAgent(..., oneply=False, twoply_k=k)` | 2k cubeful pool + synthesized `jacoby=False`, centered & owned | `W` and offer/take within `1e-4`, decisions 100% outside near-ties |
| 2-ply Janowski consistency | Janowski dead-cube mode vs `prob5` equity at `d = 2` | 2k pool positions (matched `board_sanity` & precision) | equal within `1e-5` |
| Two-sided bearoff recurrence | `t->P` (`bgc_bo_ts_win_prob`) and cubeful `V` (`bgc_bo_race_equity`), leaves-only routing | Gammon-free `TIER_TS` positions, `exact` preset, `d = 1, 2` | both `P(win)` and cubeful `V` match within `1e-5` |
| Match play (`0–2 ply`) | GNUbg (Kazaross-XG2 MET) + DMP (`1a-1a`) identity | Diverse score matrix (Crawford, post-Crawford `2a-1a`, gammon-go/save, dead cube, contact + race) | MWC within `1e-4`, cube/checker decisions 100% outside near-ties |
| Rollouts (money & match) | Exact `TIER_TS` bearoff `P(win)` & `V`; paired XG++/deep-rollout contact+cube benchmark | `TIER_TS` sample + 1,000–2,000 contact/prime/blitz/cube positions | Unbiased within `2×SE`; VR `≥ 40×`; `rollout-std` beats `analysis-2ply` on paired ΔPR (95% CI > 0) |
| 2v1 H2H sanity | `variance.py --single-pass` (disjoint pilot + confirmation, `capped128` + bootstrap CI) | Pilot-sized (~3k–6k games, < 0.5 day) on cubeful, `prob5`, Janowski | 2-ply beats 1-ply with 95% CI > 0 (matched root filters) |

Invariants checked on every test run:

- **Bit-exact determinism:** cache on == cache off, 1 thread == 10 threads (expectimax) and 1 thread == 14 threads (rollouts).
- **Symmetry:** mirroring board + swapping turn + mirroring `cube_owner` **preserves** mover's-view value (equal, not negated; documented tie-order caveat on filtered/prob5 exact ties).
- **Cube monotonicity:** `MINE >= CENTERED >= THEIRS` checked strictly on `jacoby = false` (or gammon-free), `exact` full-width search, and monotone leaves (Janowski / two-sided bearoff).
- **Aggregate bearoff accuracy:** net-only MAE/RMSE on `tests/bearoff_gnubg_ts.json` (76 cases) + late-race set tracked across depths `0 → 1 → 2`.

## Performance targets (M4 Pro: 10P + 4E, 64 GB)

Targets are **hard gates** — if Phase 1 misses bare forward speed, the kernel is fixed before Phase 2 starts (no target rescaling).

- **Bare sparse NEON forward (Phase 1 gate):** `≤ 2.5 µs/row` on 1 P-core (`n = 400`, 4L cubeful net) and `≥ 8.0×` scaling across 10 P-cores (`≥ 3.2M rows/s` aggregate).
- **1-ply analysis (`analysis-1ply`):** `≤ 5 ms` cubeless/match, `≤ 12 ms` cubeful.
- **2-ply move analysis (`analysis-2ply`, `R <= 8`, `L1 <= 3`, `thresh 0.08`):** `≤ 0.20 s` cubeless / `prob5` / match Janowski; `≤ 0.45 s` cubeful money.
- **2-ply cube analysis:** `≤ 0.08 s` cubeless/match; `≤ 0.20 s` cubeful.
- **Rollouts (14 cores, 5 candidates):** `rollout-fast` (1,296 full-game 0-ply trials) `≤ 3.5 s`; `rollout-std` (1,296 12-ply VR trials) `≤ 25 s`; cancellation latency `< 5 ms`.
- **Memory:** `32 MB` default cache (L2/SLC-resident), zero heap allocations inside search or rollout loops.

## Risks and decisions

| Risk | Impact | Mitigation |
| --- | --- | --- |
| Sparse NEON misses `≤ 2.5 µs/row` on M4 Pro | Slows both 2-ply and rollouts | Hard Phase 1 gate before any search code; use 128 B-aligned panels, 32-register ARM64 microkernels (`MR=4×NV=6` / `MR=6×NV=4`), and profile sparsity overhead early |
| Match Janowski (`x = 0.76`) drifts at extreme away scores or 2-ply | Mis-calibrated match cube thresholds | Cross-check against GNUbg across Crawford / post-Crawford / gammon-go / gammon-save scores in Phase 4; keep rollouts (which play explicit cube trajectories) as the deep-analysis ground truth |
| Unbounded cubeful MLP outputs cause odd-even / OOD distortion | Bad cube evaluations at `d >= 2` | Clamp cubeful MLP leaf outputs to legal payoff bounds (via `prob5_impossible_mask`) in analysis mode and optional 3-ply |
| `puretd-sys` C code introduces thread-safety or alloc bugs | Data races or latency spikes under `rayon` | Ban `get_legal_plays_encoded_21`, keep `NNModel`/`bgc_engine` `!Sync` (`oracle` feature only), eliminate `race_dp3`/`tier_cube_values` inner-loop `malloc`s |
| Cross-engine drift between `puretd` Python/C and Rust | Maintenance tax on future net/rule changes | Keep `puretd-search` slim (no 4-ply complexity, no `puretd-capi`), gate parity via in-process `oracle` tests + `pytest.importorskip("puretd_rs")` |

### Settled decisions (5 December 2026)

- **Primary consumer:** native Rust desktop backgammon study app on Apple Silicon M4 Pro (10P + 4E, 64 GB). `puretd-search` + `puretd-nn` embed directly as Cargo crates; `puretd-capi` is dropped; `puretd-py` is a thin dev/parity harness.
- **Deep analysis tier (`1A`):** `0–2 ply` expectimax + **anytime truncated cubeful VR rollouts**. Optional threshold-gated 3-ply expectimax only if it beats `analysis-2ply` by `≥ 0.05` PR on contact+cube positions; **4-ply expectimax is dropped**.
- **Match play (`2B`):** first-class **`prob5` + MET (Kazaross-XG2) + Janowski** match-score evaluation in `puretd-search` (0–2 ply and rollouts).
- **Determinism (`3A`):** strict **bit-exact** determinism across cache on/off and thread counts (row-exact sparse NEON with cube-only layer-0 sharing, fixed `0..21` `f64` sum, 128-bit cache tags, per-trial seeded rollout RNG; no `cblas_sgemm` or parent-dependent `delta0`).

### Review corrections (5 December 2026)

Changes made after a two-round technical and adversarial swarm review against the codebase:

- **Strategic redesign (consumer, rollouts, match play, kill 4-ply):** named the native Rust desktop app as primary consumer (dropping `puretd-capi`, demoting `puretd-py` to a localized dev harness); replaced 4-ply `k = 1` expectimax with **truncated cubeful VR rollouts** (anytime `±SE`, 14-core linear scaling, full-game/12-ply horizon); added **match play (`prob5` + MET + Janowski)**; replaced unvalidatable multi-year 4-ply H2H matches with a 1,000–2,000-position XG++/deep-rollout contact+cube PR benchmark; deleted all rubber-ruler escape hatches.
- **Recursion & cube semantics:** split `eval` into explicit `W` (post-cube) and `V` (pre-cube) with `THEIRS` context closure inside `V`; dropped unnecessary `OpponentOnly` flag (documenting `TDAgent._choose_checker_twoply_cubeful`'s root-child quirk); fixed 0-ply cube leaf `is_cube_action = false` and `_money_cube_decision` Jacoby cash rules; clamped unbounded cubeful MLP leaves in analysis mode.
- **Validation invariants & references:** fixed symmetry sign (equal, not negated); restricted cube monotonicity to `jacoby = false`, `exact`, monotone leaves; routed `TIER_TS` prob5 bearoff leaves to `bgc_bo_ts_win_prob` (fixing one-sided vs two-sided divergence) and added cubeful `V` to the bearoff recurrence gate; checked terminals before bearoff and kept gammon-possible bearoffs expanded above `d = 0`; used `bgn_value_2ply_generic` (`k ∈ {1, 3, 8}`, built natively on macOS via 5-line Accelerate patch) as the existing 2-ply `prob5` C reference; fixed `TDAgent(..., oneply=False, twoply_k=k)` parity trap and added synthesized `jacoby=False` + edge-case tests.
- **NN backend, C bridge & cache:** switched `puretd-nn` to **row-exact sparse k-list NEON** (dropping `cblas_sgemm` and parent-based `delta0` for bit-exact determinism and 10-core scaling); tightened Phase 1 gate to `≤ 2.5 µs/row` bare forward + 10-core scaling; named `BGNV` format 2 explicitly; moved `expand21` 21-roll dedup to Phase 2; banned non-thread-local `get_legal_plays_encoded_21`; eliminated `race_dp3`/`tier_cube_values` inner-loop `malloc`s; right-sized the deterministic cache from 1 GB to **32 MB** (128 B-aligned locking, 128-bit tags, `folded` + `filter[d..=2]` + `config_hash`, full `f64` values); replaced fixed `k = 1` with threshold-gated `MoveFilter` excluding terminals from `keep`; fixed `variance.py` macOS/single-pass/thread-oversubscription plan.

### Phase 6 benchmark

Use the production exports in `local-exports/` and the NeonGammon `backgame_ref_positions/benchmark/` directory. The harness reads the `containment`, `snake`, `Positions XG gets wrong`, and `21/31/42/53 backgame` rollout JSONL files. Run the following command from the PureTD repository root.

```bash
cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_phase6_3ply -- \
  --reference-dir "/path/to/backgame_ref_positions/benchmark" \
  --mode cubeful --n-checker 240 --n-cube 94 --stride 7 --threads 10
```

Repeat with `--mode prob5jan` for Janowski money evaluation. The counts are upper limits across the stratified suites. The harness reports the actual sample sizes, malformed inputs and checker exclusions. Every checker policy in a paired comparison must pick a rolled move. Cube PR counts each eligible double or take separately, with eligibility fixed by the reference for all policies.

`--skip-3ply` runs baselines only. Add `--rollout-cube` to include rollout-fast. Select either `--wide-check N` for the wider filtered reference or `--exact-check N` for the full-width reference. Each compares the first N sampled positions in each requested category, including positions where the prototype kept only one checker move. Exact depth 3 can be expensive in contact. Use `--n-checker 0` or `--n-cube 0` to limit the comparison to one category.

#### Corrected paired results, 7 December 2026

Both modes loaded 231 checker positions and 66 cube positions from the seven reference files, with zero missing files or malformed records. Missing rollouts for a selected move excluded 15 checker positions in cubeful mode and 14 in Janowski mode. Each cube tier was scored on the same 66 offers and 24 takes.

| Mode | Decision | Scored decisions | 0-ply PR | 1-ply PR | 2-ply base PR | 2-ply clamp PR | 3-ply PR | Paired gain over 2-ply base, PR |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| cubeful | Checker | 216 | 6.705 | 5.338 | 5.421 | 5.421 | 4.477 | +0.943 ± 1.546 |
| cubeful | Cube | 90 | 11.521 | 9.484 | 5.080 | 5.185 | 4.410 | +0.670 ± 2.129 |
| prob5jan | Checker | 217 | 6.663 | 5.530 | 4.013 | 4.013 | 3.808 | +0.205 ± 1.225 |
| prob5jan | Cube | 90 | 9.501 | 9.586 | 9.933 | 9.933 | 3.955 | +5.978 ± 9.492 |

Positive gain means lower error at 3-ply. Each reported margin is 1.96 times the standard error of paired decision differences. All four intervals include zero. The two cube subdecisions from the same position can be correlated. These runs measured decision quality under concurrent local workloads.

On 7 December 2026 the full-width path was checked on the first eligible containment cube position (`a109dbbeb0b58aa59e9a426574d2b962`, `--n-checker 0 --n-cube 1 --exact-check 1`). The narrow and full-width policies chose the same action, for 0.000 PR pruning loss on that single decision. The sample is too small to establish the 0.02 PR pruning criterion. A separate checker check on containment position `28732d34354d522af40c48d892633464` verified that a single survivor entered the wide comparison and contributed one paired decision.

### Historical Phase 6 measurements (6 December 2026)

The historical checker comparison included shallow reference equities and used a fixed-depth baseline with a different root screen from the public 2-ply preset. The historical cube comparison normalized by position and let an engine's decision affect eligibility. Both tables below record the inputs to the original shipping decision. Use the corrected harness for current PR estimates.

Measured via `cargo run --release -p puretd-search --example bench_phase6_3ply` on **334 hard contact+cube money positions** (`240` contact checker + `94` contact cube, stratified across `containment`, `snake`, `Positions XG gets wrong`, and `21/31/42/53` backgame 5,184-trial cubeful rollouts; `10` P-cores expectimax / `14` cores `rollout-fast`; `L1 = 1..3 / 0.06`, `L2 = 1..2 / 0.04`, `clamp_cubeful_leaves = true`):

#### Historical checker results (`n = 240`)

| Tier | `cubeful` PR | `prob5jan` PR | `cubeful` Lat (mean / p95 / max) | `prob5jan` Lat (mean / p95 / max) |
| --- | ---: | ---: | ---: | ---: |
| 0-ply (XG 1-ply) | `8.287` | `7.010` | — | — |
| 1-ply (XG 2-ply) | `6.538` | `6.494` | — | — |
| 2-ply (fixed-depth) | `4.792` (`4.787` clamp) | `4.579` | `0.14s / 0.55s / 1.09s` | `0.08s / 0.24s / 0.71s` |
| 3-ply proto | `4.958` (`-0.17 ± 1.49`, `z=-0.22`, `14/11/215`) | `4.447` (`+0.13 ± 1.62`, `z=+0.16`, `19/12/209`) | `1.28s / 6.56s / 24.41s` | `0.68s / 3.34s / 11.69s` |

Pruning loss vs wide 3-ply (`L1 1..6 / 0.12`, `L2 1..4 / 0.08`, `n = 12`): `0.000 PR` (`0/0/12`).

#### Historical cube results (`n = 94`)

| Tier | `cubeful` PR (`RMSE ND / DT`) | `prob5jan` PR (`RMSE ND / DT`) | `cubeful` Lat (mean / p95 / max) | `prob5jan` Lat (mean / p95 / max) |
| --- | ---: | ---: | ---: | ---: |
| 0-ply (XG 1-ply) | `21.088` | `29.008` | — | — |
| 1-ply (XG 2-ply) | `20.159` | `9.168` | — | — |
| 2-ply (`analysis-2ply`) | `11.376` (`10.612` clamp; `0.341 / 0.494`) | `11.130` (`0.382 / 0.575`) | `0.04s / 0.10s / 0.22s` | `0.03s / 0.06s / 0.09s` |
| **3-ply cube (`Analysis3PlyCube`)** | **`6.383`** (`+4.99 ± 3.83`, `z=+2.56`, `9/1/84`, `-43.9%`; `0.320 / 0.459`) | **`3.511`** (`+7.62 ± 8.95`, `z=+1.67`, `6/1/87`, `-68.5%`; `0.404 / 0.619`) | **`1.37s / 5.25s / 9.22s`** | **`0.68s / 1.78s / 7.00s`** |
| `rollout-fast` (`360` trials, 14c) | `7.093` (`+4.28 ± 5.41`, `z=+1.55`, `11/6/77`; `0.177 / 0.340`) | `7.240` (`+3.89 ± 9.42`, `z=+0.81`, `7/7/80`; `0.191 / 0.355`) | `1.92s / 4.01s / 5.41s` | `2.08s / 4.48s / 5.88s` |

Pruning loss vs wide 3-ply (`n = 20`): `0.000 PR` (`0/0/20`). `clamp_cubeful_leaves = true` alone reduced 2-ply cubeful cube PR from `11.376 -> 10.612` (`+0.76 PR`) at zero runtime cost.

#### Shipped Roadmap Status
- **Phases 1–5:** Shipped and merged (`puretd-sys`, `puretd-nn`, `puretd-search`, `puretd-py`, 2-ply vs 1-ply H2H confirmation, and NeonDojo integration Slices 1–3).
- **Phase 6:** Shipped cube-only 3-ply (`AnalysisPreset::Analysis3PlyCube`, `SearchConfig::analysis_3ply_cube`, `SearchConfig::level2_filter`, money + match cube streaming `1 -> 2 -> 3` ply); 3-ply checker search dropped by hard gate.
