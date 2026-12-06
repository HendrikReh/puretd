//! Leaf evaluators for all 5 money/DMP modes (`Prob`, `Equity`, `Cubeful`, `Prob5`, `Prob5Jan`),
//! cleanly separated into post-cube (`W` at `d = 0`) and pre-cube (`V` at `d = 0`),
//! with batched zero-allocation execution and strict bearoff routing.
//!
//! # Invariants
//! 1. **Terminals are ALWAYS checked first** before any NN forward or bearoff lookup
//!    (`bgc_bo_exact_probs5` does not guard `off >= 15`).
//! 2. **Strict 0-ULP batch invariance:** batched evaluators use `Model::forward_batch` and
//!    `Model::forward_cubeful_contexts_batch` (cube-only layer-0 sharing).
//! 3. **Exact tie-breaking:** [`jan_pick_better_opp`] reproduces `puretd_janowski.c:720-726`
//!    (`(v as f32, sec as f32)` lexicographic comparison).

use puretd_nn::{
    prob5_impossible_mask, prob5_postprocess, CubeContext, CubePerspective, EvalScratch, Model,
    BASE_FEATURES_196,
};
use puretd_sys::{
    bgc_jan_cubeless_equity, bgc_jan_equity, bgc_jan_equity_folded, encode_state, BoardState,
    NUM_FEATURES_196,
};

use crate::bearoff_api::{BearoffLookup, BearoffScratch, BearoffTier};
use crate::types::{persp_to_c, CubeLevels, CubeState, EngineMode, SearchConfig};

/// Maximum simultaneous money-game cube contexts (`Centered`, `Mine`, `Theirs`).
pub const MAX_MONEY_CTXS: usize = 3;

/// Reusable scratch buffers for batched leaf evaluation (zero allocations after warm-up).
pub struct LeafScratch {
    /// Raw NN float outputs (`n` for scalar, `5 * n` for prob5, `n * n_ctx` for cubeful).
    pub raw_out: Vec<f32>,
    /// Evaluated scalar values (`n * n_ctx`, row-major `[board * n_ctx + ctx]`).
    pub vals: Vec<f64>,
    /// Evaluated `Prob5Jan` leaves (`n`).
    pub jan_leaves: Vec<JanLeaf>,
    /// Per-board bearoff exact-tier flag for `Cubeful` / `Prob5Jan`.
    pub is_exact: Vec<bool>,
    /// Compacted 196-feature rows for mixed bearoff/NN batches (allocated lazily on demand).
    pub compact_feats: Vec<f32>,
    /// Original board indices corresponding to each row in `compact_feats`.
    pub compact_idx: Vec<usize>,
}

impl Default for LeafScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl LeafScratch {
    pub fn new() -> Self {
        Self {
            raw_out: Vec::with_capacity(4096 * 5),
            vals: Vec::with_capacity(4096 * MAX_MONEY_CTXS),
            jan_leaves: Vec::with_capacity(4096),
            is_exact: Vec::with_capacity(4096),
            compact_feats: Vec::new(),
            compact_idx: Vec::new(),
        }
    }
}

/// One branch context for `Prob5Jan` leaf evaluation (leaf-player's view).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JanBranch {
    pub persp: CubePerspective,
    pub jacoby: bool,
    pub gammons_count: bool,
}

impl JanBranch {
    #[inline]
    pub const fn from_cube(cube: CubeState, leaf_player: i32) -> Self {
        Self {
            persp: cube.persp_for(leaf_player),
            jacoby: cube.jacoby,
            gammons_count: cube.gammons_count(),
        }
    }
}

/// Evaluated leaf for `Prob5Jan` (leaf-player's view), matching `puretd_janowski.c:567`.
#[derive(Debug, Clone, Copy, Default)]
pub struct JanLeaf {
    /// Cubeful money equity per branch (`v[0..nb]`, up to `MAX_MONEY_CTXS = 3`).
    pub v: [f64; MAX_MONEY_CTXS],
    /// Cubeless money equity (gammons counted) for float32 tie-breaking.
    pub sec: f64,
    /// 5-outcome probabilities `[P(w), P(wg), P(wbg), P(lg), P(lbg)]` used for this leaf.
    pub p: [f64; 5],
    /// True if terminal or exact gammon-free bearoff tier (`TIER_TS`/`TIER_HAZ`), which
    /// stays unexpanded at 1-ply.
    pub exact_tier: bool,
}

/// Terminal value from the **winner's** (previous mover's) view when `gr` (`1`/`2`/`3`) was won.
#[inline]
pub fn terminal_mover_value(mode: EngineMode, gr: i32, gammons_count: bool) -> f64 {
    match mode {
        EngineMode::Prob => 1.0,
        EngineMode::Equity | EngineMode::Prob5 => gr as f64,
        EngineMode::Cubeful | EngineMode::Prob5Jan => {
            if gammons_count {
                gr as f64
            } else {
                1.0
            }
        }
    }
}

/// Terminal value from the **loser's** (player on roll at the terminal board) view.
#[inline]
pub fn terminal_opp_value(mode: EngineMode, gr: i32, gammons_count: bool) -> f64 {
    match mode {
        EngineMode::Prob => 0.0,
        EngineMode::Equity | EngineMode::Prob5 => -(gr as f64),
        EngineMode::Cubeful | EngineMode::Prob5Jan => {
            if gammons_count {
                -(gr as f64)
            } else {
                -1.0
            }
        }
    }
}

/// Flip a scalar evaluation across turns (`1 - p` for `Prob`, `-v` for equities).
#[inline]
pub fn flip_scalar(mode: EngineMode, v: f64) -> f64 {
    match mode {
        EngineMode::Prob => 1.0 - v,
        EngineMode::Equity | EngineMode::Cubeful | EngineMode::Prob5 | EngineMode::Prob5Jan => -v,
    }
}

/// Construct a terminal [`JanLeaf`] for a board where the leaf player (on roll) just lost `gr`.
///
/// Matches `leaf_terminal` (`c_api/puretd_janowski.c:643-649`).
#[inline]
pub fn jan_terminal_leaf(branches: &[JanBranch], gr: i32) -> JanLeaf {
    let p = [
        0.0,
        0.0,
        0.0,
        if gr >= 2 { 1.0 } else { 0.0 },
        if gr >= 3 { 1.0 } else { 0.0 },
    ];
    let mut v = [0.0; MAX_MONEY_CTXS];
    for (b, br) in branches.iter().enumerate() {
        v[b] = -(if br.gammons_count { gr as f64 } else { 1.0 });
    }
    let sec = bgc_jan_cubeless_equity(&p);
    JanLeaf {
        v,
        sec,
        p,
        exact_tier: true,
    }
}

/// Janowski `_pick` comparison (`puretd_janowski.c:720-726`):
/// minimizes `(v as f32, sec as f32)` lexicographically, keeping the first on exact ties.
#[inline]
pub fn jan_pick_better_opp(
    v: f64,
    sec: f64,
    have: bool,
    best_v: &mut f32,
    best_sec: &mut f32,
) -> bool {
    let fv = v as f32;
    let fs = sec as f32;
    if have && !(fv < *best_v || (fv == *best_v && fs < *best_sec)) {
        return false;
    }
    *best_v = fv;
    *best_sec = fs;
    true
}

/// Mover-view counterpart of [`jan_pick_better_opp`]: maximizes `(v as f32, sec as f32)`
/// lexicographically, keeping the first on exact ties.
#[inline]
pub fn jan_pick_better_mover(
    v: f64,
    sec: f64,
    have: bool,
    best_v: &mut f32,
    best_sec: &mut f32,
) -> bool {
    let fv = v as f32;
    let fs = sec as f32;
    if have && !(fv > *best_v || (fv == *best_v && fs > *best_sec)) {
        return false;
    }
    *best_v = fv;
    *best_sec = fs;
    true
}

/// Compute legal gammon-aware cubeful equity bounds `(lo, hi)` from 196-feature board encoding.
#[inline]
fn cubeful_gammon_bounds(feat196: &[f32]) -> (f64, f64) {
    let mask = prob5_impossible_mask(feat196);
    let hi = if mask[0] {
        1.0
    } else if mask[1] {
        2.0
    } else {
        3.0
    };
    let lo = if mask[2] {
        -1.0
    } else if mask[3] {
        -2.0
    } else {
        -3.0
    };
    (lo, hi)
}

/// Clamp an unbounded cubeful MLP leaf output to legal payoff bounds using
/// GNUbg's `prob5_impossible_mask` (enabled only when `config.clamp_cubeful_leaves == true`).
#[inline]
pub fn clamp_cubeful_leaf(val: f64, feat196: &[f32], gammons_count: bool) -> f64 {
    if !gammons_count {
        return val.clamp(-1.0, 1.0);
    }
    let (lo, hi) = cubeful_gammon_bounds(feat196);
    val.clamp(lo, hi)
}

#[inline]
fn jan_eval_probs(p: &[f64; 5], persp: CubePerspective, x: f64, jacoby: bool, fold: bool) -> f64 {
    let cp = persp_to_c(persp);
    if fold {
        bgc_jan_equity_folded(p, cp, x, jacoby)
    } else {
        bgc_jan_equity(p, cp, x, jacoby)
    }
}

/// Evaluate a terminal board from `board.turn`'s view.
#[inline]
fn eval_terminal_on_roll(board: &BoardState, mode: EngineMode, cube: Option<CubeState>) -> f64 {
    let gr = board.game_result();
    let gc = cube.is_none_or(|c| c.gammons_count());
    let winner = board.winner().expect("terminal board has winner");
    if winner == board.turn {
        terminal_mover_value(mode, gr, gc)
    } else {
        terminal_opp_value(mode, gr, gc)
    }
}

/// Evaluate raw `prob5` probabilities and cubeless equity on a single board (no bearoff routing),
/// matching `bgc_value_prob5` (`puretd.c:678-686` and `puretd_janowski.c:907-923`).
pub fn eval_prob5_net_single(
    model: &Model,
    board: &BoardState,
    board_sanity: bool,
    eval_scratch: &mut EvalScratch,
) -> ([f32; 5], f32) {
    let mut feat = [0.0f32; NUM_FEATURES_196];
    encode_state(board, &mut feat);
    model.eval_prob5(&feat, board_sanity, eval_scratch)
}

/// Evaluate a single board in post-cube (`W` at `d = 0`) mode from `board.turn`'s view.
///
/// - Checks terminals FIRST.
/// - `Cubeful`: routes `TIER_TS` / `TIER_HAZ` (if `bearoff_hazard`) via `race_equity(..., fold=false)`,
///   else NN with `is_cube_action = false`.
/// - `Prob5Jan`: routes `TIER_TS` / `TIER_HAZ` via `race_equity(..., fold=false)`,
///   `TIER_NONE` bearoff via `exact_probs5` -> unfolded `bgc_jan_equity`, else NN -> unfolded `bgc_jan_equity`.
/// - `Prob5`: if `config.prob5_bearoff` and bearoff attached, routes `TIER_TS` via `ts_win_prob`
///   and `TIER_NONE` via `exact_probs5`, else NN.
/// - `Prob` / `Equity`: NN forward.
#[allow(clippy::too_many_arguments)]
pub fn leaf_post_cube_single(
    model: &Model,
    mode: EngineMode,
    board: &BoardState,
    cube: Option<CubeState>,
    bearoff: Option<&dyn BearoffLookup>,
    config: &SearchConfig,
    eval_scratch: &mut EvalScratch,
    bo_scratch: &mut BearoffScratch,
) -> f64 {
    if board.is_game_over() {
        return eval_terminal_on_roll(board, mode, cube);
    }

    match mode {
        EngineMode::Prob | EngineMode::Equity => {
            let mut feat = [0.0f32; NUM_FEATURES_196];
            encode_state(board, &mut feat);
            let mut out = [0.0f32; 1];
            model.forward_single(&feat, &mut out, eval_scratch);
            out[0] as f64
        }
        EngineMode::Prob5 => {
            if config.prob5_bearoff {
                if let Some(bo) = bearoff {
                    if bo.exact_tier(board, false) == BearoffTier::TwoSided {
                        if let Some(p0) = bo.ts_win_prob(board) {
                            return 2.0 * p0 - 1.0;
                        }
                    } else if let Some(p) = bo.exact_probs5(board) {
                        return bgc_jan_cubeless_equity(&p);
                    }
                }
            }
            let (_, eq) = eval_prob5_net_single(model, board, config.board_sanity, eval_scratch);
            eq as f64
        }
        EngineMode::Cubeful => {
            let cube = cube.expect("Cubeful leaf requires CubeState");
            let persp = cube.persp_for(board.turn);
            if let Some(bo) = bearoff {
                if let Some(v) =
                    bo.race_equity(board, persp, false, config.bearoff_hazard, bo_scratch)
                {
                    return v;
                }
            }
            let mut feat = [0.0f32; NUM_FEATURES_196];
            encode_state(board, &mut feat);
            let ctx = [CubeContext::new(persp, false)];
            let mut out = [0.0f32; 1];
            model.forward_cubeful_contexts(&feat, &ctx, &mut out, eval_scratch);
            let val = out[0] as f64;
            if config.clamp_cubeful_leaves {
                clamp_cubeful_leaf(val, &feat, cube.gammons_count())
            } else {
                val
            }
        }
        EngineMode::Prob5Jan => {
            let cube = cube.expect("Prob5Jan leaf requires CubeState");
            let persp = cube.persp_for(board.turn);
            if let Some(bo) = bearoff {
                let tier = bo.exact_tier(board, config.bearoff_hazard);
                if tier != BearoffTier::None {
                    if let Some(v) =
                        bo.race_equity(board, persp, false, config.bearoff_hazard, bo_scratch)
                    {
                        return v;
                    }
                } else if let Some(p) = bo.exact_probs5(board) {
                    return bgc_jan_equity(&p, persp_to_c(persp), config.janowski_x, cube.jacoby);
                }
            }
            let (clamped, _) =
                eval_prob5_net_single(model, board, config.board_sanity, eval_scratch);
            let p = [
                clamped[0] as f64,
                clamped[1] as f64,
                clamped[2] as f64,
                clamped[3] as f64,
                clamped[4] as f64,
            ];
            bgc_jan_equity(&p, persp_to_c(persp), config.janowski_x, cube.jacoby)
        }
    }
}

/// Evaluate a single board in pre-cube (`V` at `d = 0`) mode from `board.turn`'s view.
///
/// - Checks terminals FIRST.
/// - `Cubeful`: routes `TIER_TS` / `TIER_HAZ` via `race_equity(..., fold=true)`, else NN
///   with `is_cube_action = cube.can_offer(board.turn)`.
/// - `Prob5Jan`: routes `TIER_TS` / `TIER_HAZ` via `race_equity(..., fold=config.cube_fold)`,
///   `TIER_NONE` bearoff via `exact_probs5`, else NN; folds via `bgc_jan_equity_folded` iff
///   `config.cube_fold`.
/// - Cubeless modes (`Prob`, `Equity`, `Prob5`): identical to [`leaf_post_cube_single`].
#[allow(clippy::too_many_arguments)]
pub fn leaf_pre_cube_single(
    model: &Model,
    mode: EngineMode,
    board: &BoardState,
    cube: Option<CubeState>,
    bearoff: Option<&dyn BearoffLookup>,
    config: &SearchConfig,
    eval_scratch: &mut EvalScratch,
    bo_scratch: &mut BearoffScratch,
) -> f64 {
    if board.is_game_over() {
        return eval_terminal_on_roll(board, mode, cube);
    }

    match mode {
        EngineMode::Prob | EngineMode::Equity | EngineMode::Prob5 => leaf_post_cube_single(
            model,
            mode,
            board,
            cube,
            bearoff,
            config,
            eval_scratch,
            bo_scratch,
        ),
        EngineMode::Cubeful => {
            let cube = cube.expect("Cubeful leaf requires CubeState");
            let persp = cube.persp_for(board.turn);
            let allow_fold = config.cube_levels != CubeLevels::None;
            if let Some(bo) = bearoff {
                if let Some(v) =
                    bo.race_equity(board, persp, allow_fold, config.bearoff_hazard, bo_scratch)
                {
                    return v;
                }
            }
            let mut feat = [0.0f32; NUM_FEATURES_196];
            encode_state(board, &mut feat);
            let ctx = [CubeContext::new(
                persp,
                allow_fold && cube.can_offer(board.turn),
            )];
            let mut out = [0.0f32; 1];
            model.forward_cubeful_contexts(&feat, &ctx, &mut out, eval_scratch);
            let val = out[0] as f64;
            if config.clamp_cubeful_leaves {
                clamp_cubeful_leaf(val, &feat, cube.gammons_count())
            } else {
                val
            }
        }
        EngineMode::Prob5Jan => {
            let cube = cube.expect("Prob5Jan leaf requires CubeState");
            let persp = cube.persp_for(board.turn);
            let fold = config.cube_fold && config.cube_levels != CubeLevels::None;
            if let Some(bo) = bearoff {
                let tier = bo.exact_tier(board, config.bearoff_hazard);
                if tier != BearoffTier::None {
                    if let Some(v) =
                        bo.race_equity(board, persp, fold, config.bearoff_hazard, bo_scratch)
                    {
                        return v;
                    }
                } else if let Some(p) = bo.exact_probs5(board) {
                    return jan_eval_probs(&p, persp, config.janowski_x, cube.jacoby, fold);
                }
            }
            let (clamped, _) =
                eval_prob5_net_single(model, board, config.board_sanity, eval_scratch);
            let p = [
                clamped[0] as f64,
                clamped[1] as f64,
                clamped[2] as f64,
                clamped[3] as f64,
                clamped[4] as f64,
            ];
            jan_eval_probs(&p, persp, config.janowski_x, cube.jacoby, fold)
        }
    }
}

/// Batched leaf evaluation for `Prob`, `Equity`, `Prob5`, and `Cubeful` over non-terminal
/// boards `boards[0..n]` with pre-encoded 196-feature rows `feats196[0..n*196]`.
///
/// - For `Cubeful`, evaluates `cubes` (`1` or `2` cube states) in one layer-0-shared batch
///   (`Model::forward_cubeful_contexts_batch`), writing `leaf_scratch.vals[i * n_ctx + c]`.
///   `pre_cube == true` uses `is_cube_action = c.can_offer(leaf_player)` and `race_equity(..., fold=true)`;
///   `pre_cube == false` uses `is_cube_action = false` and `race_equity(..., fold=false)`.
///   All boards must share the same `turn` (`leaf_player`).
/// - For `Prob`, `Equity`, `Prob5`, `cubes` is ignored (`n_ctx = 1`), writing `leaf_scratch.vals[i]`.
/// - Also populates `leaf_scratch.is_exact[i]` (true when an exact bearoff table replaced the net).
#[allow(clippy::too_many_arguments)]
pub fn leaf_scalar_batch(
    model: &Model,
    mode: EngineMode,
    boards: &[BoardState],
    feats196: &[f32],
    cubes: &[CubeState],
    pre_cube: bool,
    bearoff: Option<&dyn BearoffLookup>,
    route_bearoff: bool,
    config: &SearchConfig,
    eval_scratch: &mut EvalScratch,
    bo_scratch: &mut BearoffScratch,
    leaf_scratch: &mut LeafScratch,
) {
    let n = boards.len();
    leaf_scratch.vals.clear();
    leaf_scratch.is_exact.clear();
    if n == 0 {
        return;
    }

    match mode {
        EngineMode::Prob | EngineMode::Equity => {
            leaf_scratch.raw_out.resize(n, 0.0);
            model.forward_batch(
                feats196,
                BASE_FEATURES_196,
                n,
                &mut leaf_scratch.raw_out,
                eval_scratch,
            );
            leaf_scratch.vals.reserve(n);
            for &y in &leaf_scratch.raw_out[..n] {
                leaf_scratch.vals.push(y as f64);
            }
            leaf_scratch.is_exact.resize(n, false);
        }
        EngineMode::Prob5 => {
            leaf_scratch.vals.resize(n, 0.0);
            leaf_scratch.is_exact.resize(n, false);
            let mut n_nn = n;
            if config.prob5_bearoff {
                if let Some(bo) = bearoff {
                    n_nn = 0;
                    for (i, b) in boards.iter().enumerate() {
                        if bo.exact_tier(b, false) == BearoffTier::TwoSided {
                            if let Some(p0) = bo.ts_win_prob(b) {
                                leaf_scratch.vals[i] = 2.0 * p0 - 1.0;
                                leaf_scratch.is_exact[i] = true;
                                continue;
                            }
                        } else if let Some(p) = bo.exact_probs5(b) {
                            leaf_scratch.vals[i] = bgc_jan_cubeless_equity(&p);
                            // Gammon-possible bearoff: exact at d=0, not short-circuited at d>=1.
                            leaf_scratch.is_exact[i] = true;
                            continue;
                        }
                        n_nn += 1;
                    }
                }
            }
            if n_nn == n {
                leaf_scratch.raw_out.resize(n * 5, 0.0);
                model.forward_batch(
                    feats196,
                    BASE_FEATURES_196,
                    n,
                    &mut leaf_scratch.raw_out,
                    eval_scratch,
                );
                for i in 0..n {
                    let base = i * 5;
                    let raw = [
                        leaf_scratch.raw_out[base],
                        leaf_scratch.raw_out[base + 1],
                        leaf_scratch.raw_out[base + 2],
                        leaf_scratch.raw_out[base + 3],
                        leaf_scratch.raw_out[base + 4],
                    ];
                    let sanity = if config.board_sanity {
                        Some(&feats196[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196])
                    } else {
                        None
                    };
                    let (_, eq) = prob5_postprocess(raw, sanity);
                    leaf_scratch.vals[i] = eq as f64;
                }
            } else if n_nn > 0 {
                leaf_scratch.compact_feats.clear();
                leaf_scratch.compact_idx.clear();
                leaf_scratch.compact_feats.reserve(n_nn * BASE_FEATURES_196);
                leaf_scratch.compact_idx.reserve(n_nn);
                for i in 0..n {
                    if !leaf_scratch.is_exact[i] {
                        leaf_scratch.compact_feats.extend_from_slice(
                            &feats196[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196],
                        );
                        leaf_scratch.compact_idx.push(i);
                    }
                }
                leaf_scratch.raw_out.resize(n_nn * 5, 0.0);
                model.forward_batch(
                    &leaf_scratch.compact_feats,
                    BASE_FEATURES_196,
                    n_nn,
                    &mut leaf_scratch.raw_out,
                    eval_scratch,
                );
                for (ci, &orig_i) in leaf_scratch.compact_idx.iter().enumerate() {
                    let base = ci * 5;
                    let raw = [
                        leaf_scratch.raw_out[base],
                        leaf_scratch.raw_out[base + 1],
                        leaf_scratch.raw_out[base + 2],
                        leaf_scratch.raw_out[base + 3],
                        leaf_scratch.raw_out[base + 4],
                    ];
                    let sanity = if config.board_sanity {
                        Some(
                            &leaf_scratch.compact_feats
                                [ci * BASE_FEATURES_196..(ci + 1) * BASE_FEATURES_196],
                        )
                    } else {
                        None
                    };
                    let (_, eq) = prob5_postprocess(raw, sanity);
                    leaf_scratch.vals[orig_i] = eq as f64;
                }
            }
        }
        EngineMode::Cubeful => {
            let n_ctx = cubes.len();
            assert!(
                (1..=MAX_MONEY_CTXS).contains(&n_ctx),
                "Cubeful batch expects 1..={MAX_MONEY_CTXS} cube contexts, got {n_ctx}"
            );
            let leaf_player = boards[0].turn;
            debug_assert!(boards.iter().all(|b| b.turn == leaf_player));

            let effective_pre_cube = pre_cube && config.cube_levels != CubeLevels::None;

            leaf_scratch.vals.resize(n * n_ctx, 0.0);
            leaf_scratch.is_exact.resize(n, false);

            let mut persps = [CubePerspective::Centered; MAX_MONEY_CTXS];
            let mut ctxs = [CubeContext::new(CubePerspective::Centered, false); MAX_MONEY_CTXS];
            let mut gcs = [true; MAX_MONEY_CTXS];
            let mut any_gc = false;
            for (c_idx, &cube) in cubes.iter().enumerate() {
                let p = cube.persp_for(leaf_player);
                persps[c_idx] = p;
                let ica = effective_pre_cube && cube.can_offer(leaf_player);
                ctxs[c_idx] = CubeContext::new(p, ica);
                let gc = cube.gammons_count();
                gcs[c_idx] = gc;
                any_gc |= gc;
            }

            // Route exact bearoff tiers first if requested; skip NN completely if all boards are exact.
            let mut n_nn = n;
            if route_bearoff {
                if let Some(bo) = bearoff {
                    n_nn = 0;
                    for (i, b) in boards.iter().enumerate() {
                        if n_ctx == 1 {
                            if let Some(v) = bo.race_equity(
                                b,
                                persps[0],
                                effective_pre_cube,
                                config.bearoff_hazard,
                                bo_scratch,
                            ) {
                                leaf_scratch.is_exact[i] = true;
                                leaf_scratch.vals[i] = v;
                                continue;
                            }
                        } else if let Some(eqs) = bo.race_equities_all(
                            b,
                            effective_pre_cube,
                            config.bearoff_hazard,
                            bo_scratch,
                        ) {
                            leaf_scratch.is_exact[i] = true;
                            for c_idx in 0..n_ctx {
                                leaf_scratch.vals[i * n_ctx + c_idx] = eqs[persps[c_idx] as usize];
                            }
                            continue;
                        }
                        n_nn += 1;
                    }
                }
            }

            if n_nn == n {
                leaf_scratch.raw_out.resize(n * n_ctx, 0.0);
                model.forward_cubeful_contexts_batch(
                    feats196,
                    BASE_FEATURES_196,
                    n,
                    &ctxs[..n_ctx],
                    &mut leaf_scratch.raw_out,
                    eval_scratch,
                );
                for i in 0..n {
                    let feat = &feats196[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196];
                    let bounds = if config.clamp_cubeful_leaves && any_gc {
                        cubeful_gammon_bounds(feat)
                    } else {
                        (-3.0, 3.0)
                    };
                    for c_idx in 0..n_ctx {
                        let raw = leaf_scratch.raw_out[i * n_ctx + c_idx] as f64;
                        leaf_scratch.vals[i * n_ctx + c_idx] = if config.clamp_cubeful_leaves {
                            if gcs[c_idx] {
                                raw.clamp(bounds.0, bounds.1)
                            } else {
                                raw.clamp(-1.0, 1.0)
                            }
                        } else {
                            raw
                        };
                    }
                }
            } else if n_nn > 0 {
                leaf_scratch.compact_feats.clear();
                leaf_scratch.compact_idx.clear();
                leaf_scratch.compact_feats.reserve(n_nn * BASE_FEATURES_196);
                leaf_scratch.compact_idx.reserve(n_nn);
                for i in 0..n {
                    if !leaf_scratch.is_exact[i] {
                        leaf_scratch.compact_feats.extend_from_slice(
                            &feats196[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196],
                        );
                        leaf_scratch.compact_idx.push(i);
                    }
                }
                leaf_scratch.raw_out.resize(n_nn * n_ctx, 0.0);
                model.forward_cubeful_contexts_batch(
                    &leaf_scratch.compact_feats,
                    BASE_FEATURES_196,
                    n_nn,
                    &ctxs[..n_ctx],
                    &mut leaf_scratch.raw_out,
                    eval_scratch,
                );
                for (ci, &orig_i) in leaf_scratch.compact_idx.iter().enumerate() {
                    let feat = &leaf_scratch.compact_feats
                        [ci * BASE_FEATURES_196..(ci + 1) * BASE_FEATURES_196];
                    let bounds = if config.clamp_cubeful_leaves && any_gc {
                        cubeful_gammon_bounds(feat)
                    } else {
                        (-3.0, 3.0)
                    };
                    for c_idx in 0..n_ctx {
                        let raw = leaf_scratch.raw_out[ci * n_ctx + c_idx] as f64;
                        leaf_scratch.vals[orig_i * n_ctx + c_idx] = if config.clamp_cubeful_leaves {
                            if gcs[c_idx] {
                                raw.clamp(bounds.0, bounds.1)
                            } else {
                                raw.clamp(-1.0, 1.0)
                            }
                        } else {
                            raw
                        };
                    }
                }
            }
        }
        EngineMode::Prob5Jan => {
            unreachable!("use leaf_jan_batch for Prob5Jan");
        }
    }
}

/// Batched leaf evaluation for `Prob5Jan` over non-terminal boards `boards[0..n]`
/// with pre-encoded 196-feature rows `feats196[0..n*196]`, populating
/// `leaf_scratch.jan_leaves[..n]`.
///
/// Matches `row_leaf` (`c_api/puretd_janowski.c:669-705`) and `JanowskiAgent._succ_values`
/// (`janowski_agent.py:148-188`):
/// - `fold`: folds the leaf player's cube decision in Janowski leaves (`cube_fold` / `fold_0ply`).
/// - `exact_fold`: folds the leaf player's cube decision in exact bearoff table leaves.
#[allow(clippy::too_many_arguments)]
pub fn leaf_jan_batch(
    model: &Model,
    boards: &[BoardState],
    feats196: &[f32],
    branches: &[JanBranch],
    fold: bool,
    exact_fold: bool,
    bearoff: Option<&dyn BearoffLookup>,
    config: &SearchConfig,
    eval_scratch: &mut EvalScratch,
    bo_scratch: &mut BearoffScratch,
    leaf_scratch: &mut LeafScratch,
) {
    let n = boards.len();
    let nb = branches.len();
    assert!(
        (1..=MAX_MONEY_CTXS).contains(&nb),
        "Prob5Jan batch expects 1..={MAX_MONEY_CTXS} branches, got {nb}"
    );
    let fold = fold && config.cube_levels != CubeLevels::None;
    let exact_fold = exact_fold && config.cube_levels != CubeLevels::None;
    leaf_scratch.jan_leaves.clear();
    if n == 0 {
        return;
    }
    leaf_scratch.jan_leaves.resize(n, JanLeaf::default());

    // First pass: check bearoff routing if attached.
    let mut n_nn = n;
    if let Some(bo) = bearoff {
        leaf_scratch.is_exact.clear();
        leaf_scratch.is_exact.resize(n, false);
        n_nn = 0;
        for (i, b) in boards.iter().enumerate() {
            let tier = bo.exact_tier(b, config.bearoff_hazard);
            match tier {
                BearoffTier::TwoSided => {
                    let mut v = [0.0; MAX_MONEY_CTXS];
                    if nb == 1 {
                        v[0] = bo
                            .race_equity(
                                b,
                                branches[0].persp,
                                exact_fold,
                                config.bearoff_hazard,
                                bo_scratch,
                            )
                            .expect("TwoSided tier must yield race_equity");
                    } else {
                        let eqs = bo
                            .race_equities_all(b, exact_fold, config.bearoff_hazard, bo_scratch)
                            .expect("TwoSided tier must yield race_equities_all");
                        for (k, br) in branches.iter().enumerate() {
                            v[k] = eqs[br.persp as usize];
                        }
                    }
                    let p0 = bo
                        .ts_win_prob(b)
                        .expect("TwoSided tier must yield ts_win_prob");
                    let p = [p0, 0.0, 0.0, 0.0, 0.0];
                    let sec = bgc_jan_cubeless_equity(&p);
                    leaf_scratch.jan_leaves[i] = JanLeaf {
                        v,
                        sec,
                        p,
                        exact_tier: true,
                    };
                    leaf_scratch.is_exact[i] = true;
                }
                BearoffTier::Hazard => {
                    let mut v = [0.0; MAX_MONEY_CTXS];
                    if nb == 1 {
                        v[0] = bo
                            .race_equity(
                                b,
                                branches[0].persp,
                                exact_fold,
                                config.bearoff_hazard,
                                bo_scratch,
                            )
                            .expect("Hazard tier must yield race_equity");
                    } else {
                        let eqs = bo
                            .race_equities_all(b, exact_fold, config.bearoff_hazard, bo_scratch)
                            .expect("Hazard tier must yield race_equities_all");
                        for (k, br) in branches.iter().enumerate() {
                            v[k] = eqs[br.persp as usize];
                        }
                    }
                    let ep = bo
                        .exact_probs5(b)
                        .expect("Hazard tier must yield exact_probs5");
                    let p = [ep[0], 0.0, 0.0, 0.0, 0.0];
                    let sec = bgc_jan_cubeless_equity(&p);
                    leaf_scratch.jan_leaves[i] = JanLeaf {
                        v,
                        sec,
                        p,
                        exact_tier: true,
                    };
                    leaf_scratch.is_exact[i] = true;
                }
                BearoffTier::None => {
                    if let Some(p) = bo.exact_probs5(b) {
                        // Gammon-possible bearoff: exact probabilities through Janowski, NOT exact_tier.
                        let mut v = [0.0; MAX_MONEY_CTXS];
                        for (k, br) in branches.iter().enumerate() {
                            v[k] = jan_eval_probs(&p, br.persp, config.janowski_x, br.jacoby, fold);
                        }
                        let sec = bgc_jan_cubeless_equity(&p);
                        leaf_scratch.jan_leaves[i] = JanLeaf {
                            v,
                            sec,
                            p,
                            exact_tier: false,
                        };
                        leaf_scratch.is_exact[i] = true;
                    } else {
                        n_nn += 1;
                    }
                }
            }
        }
    }

    if n_nn == 0 {
        return;
    }

    // Forward NN for remaining boards (0-ULP batch invariant; compact mixed bearoff/NN batches).
    if n_nn == n {
        leaf_scratch.raw_out.resize(n * 5, 0.0);
        model.forward_batch(
            feats196,
            BASE_FEATURES_196,
            n,
            &mut leaf_scratch.raw_out,
            eval_scratch,
        );

        for i in 0..n {
            let base = i * 5;
            let raw = [
                leaf_scratch.raw_out[base],
                leaf_scratch.raw_out[base + 1],
                leaf_scratch.raw_out[base + 2],
                leaf_scratch.raw_out[base + 3],
                leaf_scratch.raw_out[base + 4],
            ];
            let sanity = if config.board_sanity {
                Some(&feats196[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196])
            } else {
                None
            };
            let (clamped, _) = prob5_postprocess(raw, sanity);
            let p = [
                clamped[0] as f64,
                clamped[1] as f64,
                clamped[2] as f64,
                clamped[3] as f64,
                clamped[4] as f64,
            ];
            let mut v = [0.0; MAX_MONEY_CTXS];
            for (k, br) in branches.iter().enumerate() {
                v[k] = jan_eval_probs(&p, br.persp, config.janowski_x, br.jacoby, fold);
            }
            let sec = bgc_jan_cubeless_equity(&p);
            leaf_scratch.jan_leaves[i] = JanLeaf {
                v,
                sec,
                p,
                exact_tier: false,
            };
        }
    } else {
        leaf_scratch.compact_feats.clear();
        leaf_scratch.compact_idx.clear();
        leaf_scratch.compact_feats.reserve(n_nn * BASE_FEATURES_196);
        leaf_scratch.compact_idx.reserve(n_nn);
        for i in 0..n {
            if !leaf_scratch.is_exact[i] {
                leaf_scratch.compact_feats.extend_from_slice(
                    &feats196[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196],
                );
                leaf_scratch.compact_idx.push(i);
            }
        }
        leaf_scratch.raw_out.resize(n_nn * 5, 0.0);
        model.forward_batch(
            &leaf_scratch.compact_feats,
            BASE_FEATURES_196,
            n_nn,
            &mut leaf_scratch.raw_out,
            eval_scratch,
        );

        for (ci, &orig_i) in leaf_scratch.compact_idx.iter().enumerate() {
            let base = ci * 5;
            let raw = [
                leaf_scratch.raw_out[base],
                leaf_scratch.raw_out[base + 1],
                leaf_scratch.raw_out[base + 2],
                leaf_scratch.raw_out[base + 3],
                leaf_scratch.raw_out[base + 4],
            ];
            let sanity = if config.board_sanity {
                Some(
                    &leaf_scratch.compact_feats
                        [ci * BASE_FEATURES_196..(ci + 1) * BASE_FEATURES_196],
                )
            } else {
                None
            };
            let (clamped, _) = prob5_postprocess(raw, sanity);
            let p = [
                clamped[0] as f64,
                clamped[1] as f64,
                clamped[2] as f64,
                clamped[3] as f64,
                clamped[4] as f64,
            ];
            let mut v = [0.0; MAX_MONEY_CTXS];
            for (k, br) in branches.iter().enumerate() {
                v[k] = jan_eval_probs(&p, br.persp, config.janowski_x, br.jacoby, fold);
            }
            let sec = bgc_jan_cubeless_equity(&p);
            leaf_scratch.jan_leaves[orig_i] = JanLeaf {
                v,
                sec,
                p,
                exact_tier: false,
            };
        }
    }
}
