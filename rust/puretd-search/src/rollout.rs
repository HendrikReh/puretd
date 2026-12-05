//! Phase 5 Truncated Cubeful Variance-Reduced Rollout Engine (Money & Match Play).
//!
//! Features:
//! - Deterministic per-trial RNG with `36 × 36` opening stratification and common random dice
//!   across all root candidates (or `NoDouble` / `DoubleTake` cube branches).
//! - Exact unbiased 1-ply luck control variate (`V_ref(board, r) - E_R[V_ref(board, R)]`)
//!   accumulated in fixed `0..21` `f64` order for the first `vr_plies` plies.
//! - Zero inner-loop heap allocations via reusable per-worker `RolloutScratch`.
//! - Dynamic work-stealing across all physical cores (`10P + 4E = 14` on M4 Pro) with
//!   strict ascending `trial_index` reduction -> **0-ULP bit-identical** 1t == 14t.
//! - Match-safe bearoff routing (`ts_win_prob` / `exact_probs5` only — NEVER `race_equity`).
//! - Anytime `on_progress` streaming strictly on the calling thread + sub-5 ms `CancelToken`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use puretd_nn::{
    flip_prob5_f64, prob5_postprocess, CubeContext, CubePerspective, EvalScratch, Model,
    BASE_FEATURES_196,
};
use puretd_sys::{
    bgc_jan_cubeless_equity, bgc_jan_equity, bgc_jan_equity_folded, encode_state,
    encode_state_slice, get_legal_plays, BoardState, Play, NUM_FEATURES_196,
};
use rayon::prelude::*;

use crate::bearoff_api::{BearoffLookup, BearoffScratch, BearoffTier};
use crate::engine::Engine;
use crate::expand::{dice_index, expand21_dedup, ExpandScratch, ReplyRef, DICE_WEIGHTS};
use crate::leaves::{
    clamp_cubeful_leaf, eval_prob5_net_single, flip_scalar, jan_pick_better_mover, leaf_jan_batch,
    leaf_scalar_batch, terminal_mover_value, JanBranch, LeafScratch,
};
use crate::met::{
    fold_match_cube, match_cube_decision, match_janowski_mwc, match_janowski_mwc_folded,
    MatchContext, MatchEquityTable,
};
use crate::parallel::{build_all_core_pool, default_all_core_threads, CancelToken};
use crate::rollout_rng::{
    CandidateRolloutStats, RolloutAccumulator, TrialDiceStream, TrialOutcome, STRATUM_TRIALS,
};
use crate::types::{
    fold_money_cube, money_cube_decision, persp_to_c, CubeLevels, CubeState, EngineMode,
    SearchError,
};

/// Default deterministic rollout seed (`"PURETDRO"` in ASCII).
pub const DEFAULT_ROLLOUT_SEED: u64 = 0x5055_5245_5444_524F;

/// Hard safety cap on plies per trial to prevent infinite loops on degenerate boards.
pub const MAX_SAFETY_PLIES: u16 = 512;

/// Maximum money-game cube value allowed during rollout redoubles (overflow guard).
const MAX_ROLLOUT_MONEY_CUBE: u32 = 1 << 24;

/// Built-in rollout presets from `PLAN.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RolloutPreset {
    /// 1,296 full-game 0-ply stratified common-dice trials (`vr_plies = 0`; target `<= 3.5 s`).
    Fast,
    /// 1,296 12-ply truncated 1-ply VR stratified trials (`vr_plies = 12`; target `<= 25 s`).
    Std,
    /// 2,592 hybrid full-game + 6-ply 1-ply VR stratified trials (`vr_plies = 6`; target `<= 35 s`).
    Deep,
}

/// Configuration for money and match rollouts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RolloutConfig {
    /// Total number of trials to run per candidate.
    pub trials: u32,
    /// Number of trials per streaming batch (default `36`, one balanced ply-0 sub-block).
    pub batch_size: u32,
    /// Optional ply truncation horizon (`None` = play full game to terminal or bearoff).
    pub truncate_plies: Option<u16>,
    /// Number of opening plies (`0..vr_plies`) applying exact 1-ply luck control variate VR.
    pub vr_plies: u16,
    /// Playout move & cube evaluation depth (`0` = 0-ply fast playouts, `1` = 1-ply playouts).
    pub playout_plies: u8,
    /// Enable `36 × 36` quasi-random opening stratification across the first 2 rolls.
    pub stratified: bool,
    /// Deterministic base seed.
    pub seed: u64,
    /// Worker thread count (defaults to [`default_all_core_threads()`], e.g. 14 on M4 Pro).
    pub threads: usize,
    /// Skip the pre-cube bearoff early-termination short-circuit during playouts so bearoff
    /// positions actually play out to terminal (used by unbiasedness tests).
    pub disable_playout_bearoff: bool,
}

impl Default for RolloutConfig {
    fn default() -> Self {
        Self::from_preset(RolloutPreset::Std)
    }
}

impl RolloutConfig {
    /// Construct a [`RolloutConfig`] from one of the standard [`RolloutPreset`]s.
    pub fn from_preset(preset: RolloutPreset) -> Self {
        let threads = default_all_core_threads().max(1);
        match preset {
            RolloutPreset::Fast => Self {
                trials: STRATUM_TRIALS,
                batch_size: 36,
                truncate_plies: None,
                vr_plies: 0,
                playout_plies: 0,
                stratified: true,
                seed: DEFAULT_ROLLOUT_SEED,
                threads,
                disable_playout_bearoff: false,
            },
            RolloutPreset::Std => Self {
                trials: STRATUM_TRIALS,
                batch_size: 36,
                truncate_plies: Some(12),
                vr_plies: 12,
                playout_plies: 0,
                stratified: true,
                seed: DEFAULT_ROLLOUT_SEED,
                threads,
                disable_playout_bearoff: false,
            },
            RolloutPreset::Deep => Self {
                trials: STRATUM_TRIALS * 2,
                batch_size: 36,
                truncate_plies: None,
                vr_plies: 6,
                playout_plies: 0,
                stratified: true,
                seed: DEFAULT_ROLLOUT_SEED,
                threads,
                disable_playout_bearoff: false,
            },
        }
    }

    /// Validate configuration parameters.
    pub fn validate(&self) -> Result<(), SearchError> {
        if self.trials == 0 {
            return Err(SearchError::InvalidArguments(
                "rollout trials must be >= 1".to_string(),
            ));
        }
        if self.batch_size == 0 {
            return Err(SearchError::InvalidArguments(
                "rollout batch_size must be >= 1".to_string(),
            ));
        }
        if self.playout_plies > 1 {
            return Err(SearchError::InvalidArguments(format!(
                "rollout playout_plies must be 0 or 1, got {}",
                self.playout_plies
            )));
        }
        Ok(())
    }
}

/// Rollout result for a single root checker candidate.
#[derive(Debug, Clone, Copy)]
pub struct RolloutCandidateResult {
    /// Original index of the candidate in the caller's slice.
    pub index: usize,
    /// Legal play metadata + resulting board state.
    pub play: Play,
    /// Resulting board state (turn switched to opponent).
    pub state: BoardState,
    /// Accumulated rollout statistics (root player's view).
    pub stats: CandidateRolloutStats,
}

/// Anytime progress snapshot emitted after each completed batch (on the calling thread).
#[derive(Debug, Clone)]
pub struct RolloutProgress {
    pub completed_trials: u32,
    pub target_trials: u32,
    /// Candidates sorted best-first (`stats.mean` descending, tie-breaking by `index`).
    pub candidates: Vec<RolloutCandidateResult>,
}

/// Final result returned by [`Engine::rollout_moves`] / [`Engine::rollout_match_moves`].
#[derive(Debug, Clone)]
pub struct RolloutResult {
    pub completed_trials: u32,
    pub cancelled: bool,
    /// Candidates sorted best-first (`stats.mean` descending, tie-breaking by `index`).
    pub candidates: Vec<RolloutCandidateResult>,
}

/// Anytime progress snapshot for cube rollouts (on the calling thread).
#[derive(Debug, Clone, Copy)]
pub struct CubeRolloutProgress {
    pub completed_trials: u32,
    pub target_trials: u32,
    pub no_double: CandidateRolloutStats,
    pub double_take: CandidateRolloutStats,
    pub drop_value: f64,
    pub offer_double: bool,
    pub take: bool,
}

/// Final result returned by [`Engine::rollout_cube`] / [`Engine::rollout_match_cube`].
#[derive(Debug, Clone, Copy)]
pub struct CubeRolloutResult {
    pub completed_trials: u32,
    pub cancelled: bool,
    pub no_double: CandidateRolloutStats,
    pub double_take: CandidateRolloutStats,
    pub drop_value: f64,
    pub offer_double: bool,
    pub take: bool,
}

/// Reusable per-worker scratch memory for rollout trials (zero heap allocations after warm-up).
struct RolloutScratch {
    eval: EvalScratch,
    bearoff: BearoffScratch,
    expand: ExpandScratch,
    leaves: LeafScratch,
    match_raw_out: Vec<f32>,
    match_probs5: Vec<[f64; 5]>,
    match_handled_by_bo: Vec<bool>,
    match_opp_mwc: Vec<f64>,
    // Lazy secondary scratch used only when `playout_plies == 1`.
    ply1_expand: Option<ExpandScratch>,
    ply1_leaves: Option<LeafScratch>,
    ply1_match_raw: Vec<f32>,
    ply1_match_probs5: Vec<[f64; 5]>,
    ply1_match_bo: Vec<bool>,
}

/// Model-independent heavy buffers (`BearoffScratch` ~608 KB + `ExpandScratch` ~608 KB +
/// `LeafScratch` ~160 KB) pooled across rollout calls so repeated rollouts do zero large allocs.
struct HeavyRolloutBuffers {
    bearoff: BearoffScratch,
    expand: ExpandScratch,
    leaves: LeafScratch,
    match_raw_out: Vec<f32>,
    match_probs5: Vec<[f64; 5]>,
    match_handled_by_bo: Vec<bool>,
    match_opp_mwc: Vec<f64>,
    ply1_expand: Option<ExpandScratch>,
    ply1_leaves: Option<LeafScratch>,
    ply1_match_raw: Vec<f32>,
    ply1_match_probs5: Vec<[f64; 5]>,
    ply1_match_bo: Vec<bool>,
}

impl HeavyRolloutBuffers {
    fn new(need_ply1: bool) -> Self {
        Self {
            bearoff: BearoffScratch::new(),
            expand: ExpandScratch::new(),
            leaves: LeafScratch::new(),
            match_raw_out: Vec::with_capacity(1024 * 5),
            match_probs5: Vec::with_capacity(1024),
            match_handled_by_bo: Vec::with_capacity(1024),
            match_opp_mwc: Vec::with_capacity(1024),
            ply1_expand: if need_ply1 {
                Some(ExpandScratch::new())
            } else {
                None
            },
            ply1_leaves: if need_ply1 {
                Some(LeafScratch::new())
            } else {
                None
            },
            ply1_match_raw: if need_ply1 {
                Vec::with_capacity(1024 * 5)
            } else {
                Vec::new()
            },
            ply1_match_probs5: if need_ply1 {
                Vec::with_capacity(1024)
            } else {
                Vec::new()
            },
            ply1_match_bo: if need_ply1 {
                Vec::with_capacity(1024)
            } else {
                Vec::new()
            },
        }
    }
}

fn heavy_buffer_pool() -> &'static Mutex<Vec<HeavyRolloutBuffers>> {
    static POOL: OnceLock<Mutex<Vec<HeavyRolloutBuffers>>> = OnceLock::new();
    POOL.get_or_init(|| Mutex::new(Vec::new()))
}

struct RolloutScratchGuard {
    scratches: Vec<RolloutScratch>,
}

impl RolloutScratchGuard {
    fn checkout(model: &Model, count: usize, need_ply1: bool) -> Self {
        let mut pooled = Vec::with_capacity(count);
        if let Ok(mut guard) = heavy_buffer_pool().lock() {
            while pooled.len() < count {
                if let Some(mut buf) = guard.pop() {
                    if need_ply1 {
                        if buf.ply1_expand.is_none() {
                            buf.ply1_expand = Some(ExpandScratch::new());
                        }
                        if buf.ply1_leaves.is_none() {
                            buf.ply1_leaves = Some(LeafScratch::new());
                        }
                    }
                    pooled.push(buf);
                } else {
                    break;
                }
            }
        }
        while pooled.len() < count {
            pooled.push(HeavyRolloutBuffers::new(need_ply1));
        }
        let scratches = pooled
            .into_iter()
            .map(|b| RolloutScratch {
                eval: EvalScratch::new(model),
                bearoff: b.bearoff,
                expand: b.expand,
                leaves: b.leaves,
                match_raw_out: b.match_raw_out,
                match_probs5: b.match_probs5,
                match_handled_by_bo: b.match_handled_by_bo,
                match_opp_mwc: b.match_opp_mwc,
                ply1_expand: b.ply1_expand,
                ply1_leaves: b.ply1_leaves,
                ply1_match_raw: b.ply1_match_raw,
                ply1_match_probs5: b.ply1_match_probs5,
                ply1_match_bo: b.ply1_match_bo,
            })
            .collect();
        Self { scratches }
    }
}

impl Drop for RolloutScratchGuard {
    fn drop(&mut self) {
        if let Ok(mut guard) = heavy_buffer_pool().lock() {
            for s in self.scratches.drain(..) {
                guard.push(HeavyRolloutBuffers {
                    bearoff: s.bearoff,
                    expand: s.expand,
                    leaves: s.leaves,
                    match_raw_out: s.match_raw_out,
                    match_probs5: s.match_probs5,
                    match_handled_by_bo: s.match_handled_by_bo,
                    match_opp_mwc: s.match_opp_mwc,
                    ply1_expand: s.ply1_expand,
                    ply1_leaves: s.ply1_leaves,
                    ply1_match_raw: s.ply1_match_raw,
                    ply1_match_probs5: s.ply1_match_probs5,
                    ply1_match_bo: s.ply1_match_bo,
                });
            }
        }
    }
}

/// Process-wide cache of all-core rollout thread pools keyed by thread count,
/// eliminating thread-creation overhead across repeated rollout calls.
fn cached_all_core_pool(threads: usize) -> Result<Arc<rayon::ThreadPool>, SearchError> {
    static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    let n = threads.max(1);
    let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = map
        .lock()
        .map_err(|_| SearchError::InvalidArguments("rollout pool mutex poisoned".to_string()))?;
    if let Some(pool) = guard.get(&n) {
        return Ok(Arc::clone(pool));
    }
    let pool =
        Arc::new(build_all_core_pool(n).map_err(|e| {
            SearchError::InvalidArguments(format!("rollout thread pool error: {e}"))
        })?);
    guard.insert(n, Arc::clone(&pool));
    Ok(pool)
}

#[inline]
fn validate_match_ctx(ctx: &MatchContext) -> Result<(), SearchError> {
    if ctx.my_away == 0 || ctx.opp_away == 0 {
        return Err(SearchError::InvalidArguments(format!(
            "match away scores must be >= 1, got ({}, {})",
            ctx.my_away, ctx.opp_away
        )));
    }
    if ctx.cube_value == 0 || !ctx.cube_value.is_power_of_two() {
        return Err(SearchError::InvalidArguments(format!(
            "match cube_value must be a positive power of two, got {}",
            ctx.cube_value
        )));
    }
    Ok(())
}

#[inline]
fn terminal_probs5_for_root(winner: i32, root_player: i32, gr: i32) -> [f64; 5] {
    if winner == root_player {
        [
            1.0,
            if gr >= 2 { 1.0 } else { 0.0 },
            if gr >= 3 { 1.0 } else { 0.0 },
            0.0,
            0.0,
        ]
    } else {
        [
            0.0,
            0.0,
            0.0,
            if gr >= 2 { 1.0 } else { 0.0 },
            if gr >= 3 { 1.0 } else { 0.0 },
        ]
    }
}

#[inline]
fn probs5_to_root(p_mover: [f64; 5], mover_turn: i32, root_player: i32) -> [f64; 5] {
    if mover_turn == root_player {
        p_mover
    } else {
        flip_prob5_f64(p_mover)
    }
}

#[inline]
fn drop_probs5_for_root(doubler_turn: i32, root_player: i32) -> [f64; 5] {
    if doubler_turn == root_player {
        [1.0, 0.0, 0.0, 0.0, 0.0]
    } else {
        [0.0; 5]
    }
}

/// Fast single-roll expansion that skips feature encoding on forced passes (`n == 0`)
/// and forced single legal moves (`n == 1`).
enum SingleRollKind {
    ForcedPass,
    SingleMove(BoardState),
    Multi(usize),
}

#[inline]
fn expand_single_roll_fast(
    board: &BoardState,
    d1: i32,
    d2: i32,
    expand: &mut ExpandScratch,
) -> SingleRollKind {
    let n = get_legal_plays(board, d1, d2, &mut expand.plays);
    if n == 0 {
        return SingleRollKind::ForcedPass;
    }
    if n == 1 {
        return SingleRollKind::SingleMove(expand.plays[0].resulting_state);
    }
    expand.replies.clear();
    expand.unique_boards.clear();
    expand.feats196.clear();
    expand.replies.reserve(n);
    for i in 0..n {
        let rs = expand.plays[i].resulting_state;
        if rs.is_game_over() {
            expand.replies.push(ReplyRef::terminal(rs.game_result()));
        } else {
            let idx = expand.unique_boards.len() as u32;
            expand.unique_boards.push(rs);
            let start = expand.feats196.len();
            expand.feats196.resize(start + NUM_FEATURES_196, 0.0);
            encode_state_slice(&rs, &mut expand.feats196[start..start + NUM_FEATURES_196]);
            expand.replies.push(ReplyRef::non_terminal(idx));
        }
    }
    SingleRollKind::Multi(n)
}

/// Evaluate a single non-terminal board to `prob5` using match-safe bearoff routing
/// (`ts_win_prob` / `exact_probs5` only — NEVER `race_equity` or `race_cube_values`).
#[inline]
fn eval_match_prob5_single_safe(
    model: &Model,
    board: &BoardState,
    bearoff: Option<&dyn BearoffLookup>,
    board_sanity: bool,
    eval_scratch: &mut EvalScratch,
) -> [f64; 5] {
    if let Some(bo) = bearoff {
        if let Some(p0) = bo.ts_win_prob(board) {
            return [p0, 0.0, 0.0, 0.0, 0.0];
        }
        if let Some(p) = bo.exact_probs5(board) {
            return p;
        }
    }
    let (clamped, _) = eval_prob5_net_single(model, board, board_sanity, eval_scratch);
    [
        clamped[0] as f64,
        clamped[1] as f64,
        clamped[2] as f64,
        clamped[3] as f64,
        clamped[4] as f64,
    ]
}

/// Evaluate a batch of non-terminal boards to `prob5` using match-safe bearoff routing
/// (`ts_win_prob` / `exact_probs5` only — NEVER `race_equity` or `race_cube_values`).
#[allow(clippy::too_many_arguments)]
fn eval_match_prob5_batch_safe(
    model: &Model,
    boards: &[BoardState],
    feats196: &[f32],
    bearoff: Option<&dyn BearoffLookup>,
    board_sanity: bool,
    eval_scratch: &mut EvalScratch,
    raw_out: &mut Vec<f32>,
    probs_out: &mut Vec<[f64; 5]>,
    handled_by_bo: &mut Vec<bool>,
) {
    let n = boards.len();
    probs_out.clear();
    handled_by_bo.clear();
    if n == 0 {
        return;
    }
    probs_out.resize(n, [0.0; 5]);

    let mut need_nn = true;
    if let Some(bo) = bearoff {
        handled_by_bo.resize(n, false);
        let mut all_handled = true;
        for (i, b) in boards.iter().enumerate() {
            if let Some(p0) = bo.ts_win_prob(b) {
                probs_out[i] = [p0, 0.0, 0.0, 0.0, 0.0];
                handled_by_bo[i] = true;
            } else if let Some(p) = bo.exact_probs5(b) {
                probs_out[i] = p;
                handled_by_bo[i] = true;
            } else {
                all_handled = false;
            }
        }
        need_nn = !all_handled;
    }

    if !need_nn {
        return;
    }

    raw_out.resize(n * 5, 0.0);
    model.forward_batch(feats196, BASE_FEATURES_196, n, raw_out, eval_scratch);

    let check_bo = !handled_by_bo.is_empty();
    for i in 0..n {
        if check_bo && handled_by_bo[i] {
            continue;
        }
        let base = i * 5;
        let raw = [
            raw_out[base],
            raw_out[base + 1],
            raw_out[base + 2],
            raw_out[base + 3],
            raw_out[base + 4],
        ];
        let sanity = if board_sanity {
            Some(&feats196[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196])
        } else {
            None
        };
        let (clamped, _) = prob5_postprocess(raw, sanity);
        probs_out[i] = [
            clamped[0] as f64,
            clamped[1] as f64,
            clamped[2] as f64,
            clamped[3] as f64,
            clamped[4] as f64,
        ];
    }
}

/// One starting branch specification for a money-play rollout trial.
#[derive(Clone, Copy)]
struct MoneyBranchSpec {
    board: BoardState,
    cube: Option<CubeState>,
    cube_mult: f64,
    pre_cube_at_start: bool,
}

/// One starting branch specification for a match-play rollout trial.
#[derive(Clone, Copy)]
struct MatchBranchSpec {
    board: BoardState,
    ctx: MatchContext,
    pre_cube_at_start: bool,
}

fn build_sorted_candidates(
    candidates: &[Play],
    stats: &[CandidateRolloutStats],
) -> Vec<RolloutCandidateResult> {
    let mut out: Vec<RolloutCandidateResult> = candidates
        .iter()
        .zip(stats.iter())
        .enumerate()
        .map(|(index, (&play, &st))| RolloutCandidateResult {
            index,
            play,
            state: play.resulting_state,
            stats: st,
        })
        .collect();
    out.sort_by(|a, b| {
        b.stats
            .mean
            .total_cmp(&a.stats.mean)
            .then_with(|| a.index.cmp(&b.index))
    });
    out
}

impl Engine {
    // ── Public Money & DMP Rollout APIs ──────────────────────────────

    /// Run a truncated cubeful VR rollout over `candidates` (root legal plays from `board`)
    /// in any money/DMP mode (`Prob`, `Equity`, `Cubeful`, `Prob5`, `Prob5Jan`).
    ///
    /// - Shares identical per-trial dice streams across all candidates for exact paired SE.
    /// - Invokes `on_progress` strictly on the calling thread after each completed batch.
    /// - Returns `Err(SearchError::Cancelled)` if cancelled before any batch completes, or
    ///   `Ok(RolloutResult { cancelled: true, completed_trials, candidates })` if cancelled
    ///   after one or more completed batches.
    pub fn rollout_moves<F>(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        candidates: &[Play],
        config: &RolloutConfig,
        cancel: &CancelToken,
        mut on_progress: F,
    ) -> Result<RolloutResult, SearchError>
    where
        F: FnMut(&RolloutProgress),
    {
        config.validate()?;
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }
        let cube = self.validate_money_cube(cube)?;
        if candidates.is_empty() {
            return Ok(RolloutResult {
                completed_trials: 0,
                cancelled: false,
                candidates: Vec::new(),
            });
        }

        let root_player = board.turn;
        let specs: Vec<MoneyBranchSpec> = candidates
            .iter()
            .map(|p| MoneyBranchSpec {
                board: p.resulting_state,
                cube,
                cube_mult: 1.0,
                pre_cube_at_start: true,
            })
            .collect();

        let (completed_trials, cancelled, stats) =
            self.run_money_branches(root_player, &specs, config, cancel, |done, snap| {
                let prog = RolloutProgress {
                    completed_trials: done,
                    target_trials: config.trials,
                    candidates: build_sorted_candidates(candidates, snap),
                };
                on_progress(&prog);
            })?;

        Ok(RolloutResult {
            completed_trials,
            cancelled,
            candidates: build_sorted_candidates(candidates, &stats),
        })
    }

    /// Run a money-game cube rollout comparing `NoDouble` vs `DoubleTake` (sharing exact
    /// common random dice per trial, with `drop_value = 1.0`).
    pub fn rollout_cube<F>(
        &self,
        board: &BoardState,
        cube: CubeState,
        config: &RolloutConfig,
        cancel: &CancelToken,
        mut on_progress: F,
    ) -> Result<CubeRolloutResult, SearchError>
    where
        F: FnMut(&CubeRolloutProgress),
    {
        config.validate()?;
        if !self.mode().is_cubeful() {
            return Err(SearchError::IncompatibleModel(format!(
                "rollout_cube requires Cubeful or Prob5Jan mode, got {:?}",
                self.mode()
            )));
        }
        cube.validate()?;
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        let root_player = board.turn;
        let persp = cube.persp_for(root_player);
        let can_offer = cube.can_offer(root_player);
        let drop_value = 1.0_f64;

        let specs = if can_offer {
            vec![
                MoneyBranchSpec {
                    board: *board,
                    cube: Some(cube),
                    cube_mult: 1.0,
                    pre_cube_at_start: false,
                },
                MoneyBranchSpec {
                    board: *board,
                    cube: Some(cube.after_take(root_player)),
                    cube_mult: 2.0,
                    pre_cube_at_start: false,
                },
            ]
        } else {
            vec![MoneyBranchSpec {
                board: *board,
                cube: Some(cube),
                cube_mult: 1.0,
                pre_cube_at_start: false,
            }]
        };

        let (completed_trials, cancelled, stats) =
            self.run_money_branches(root_player, &specs, config, cancel, |done, snap| {
                let nd = snap[0];
                let dt = if can_offer {
                    snap[1]
                } else {
                    CandidateRolloutStats::default()
                };
                let (offer_double, take) = if can_offer {
                    money_cube_decision(nd.mean, dt.mean, persp, cube.jacoby)
                } else {
                    (false, false)
                };
                let prog = CubeRolloutProgress {
                    completed_trials: done,
                    target_trials: config.trials,
                    no_double: nd,
                    double_take: dt,
                    drop_value,
                    offer_double,
                    take,
                };
                on_progress(&prog);
            })?;

        let nd = stats[0];
        let dt = if can_offer {
            stats[1]
        } else {
            CandidateRolloutStats::default()
        };
        let (offer_double, take) = if can_offer {
            money_cube_decision(nd.mean, dt.mean, persp, cube.jacoby)
        } else {
            (false, false)
        };

        Ok(CubeRolloutResult {
            completed_trials,
            cancelled,
            no_double: nd,
            double_take: dt,
            drop_value,
            offer_double,
            take,
        })
    }

    /// Roll out a single money/DMP board position directly from `board.turn`'s view
    /// (`pre_cube == true` includes `board.turn`'s ply-0 cube decision; `false` rolls immediately).
    pub fn rollout_position<F>(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        pre_cube: bool,
        config: &RolloutConfig,
        cancel: &CancelToken,
        mut on_progress: F,
    ) -> Result<(u32, bool, CandidateRolloutStats), SearchError>
    where
        F: FnMut(u32, CandidateRolloutStats),
    {
        config.validate()?;
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }
        let cube = self.validate_money_cube(cube)?;
        let specs = [MoneyBranchSpec {
            board: *board,
            cube,
            cube_mult: 1.0,
            pre_cube_at_start: pre_cube,
        }];
        let (done, cancelled, stats) =
            self.run_money_branches(board.turn, &specs, config, cancel, |d, snap| {
                on_progress(d, snap[0]);
            })?;
        Ok((done, cancelled, stats[0]))
    }

    // ── Public Match-Play Rollout APIs ───────────────────────────────

    /// Run a truncated cubeful VR rollout over `candidates` in match play (`Prob5` / `Prob5Jan`
    /// + `MatchEquityTable`), returning MWC statistics from `board.turn`'s view.
    ///
    /// Strictly match-safe: NEVER calls money-only `race_equity` or `race_cube_values`.
    pub fn rollout_match_moves<F>(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        candidates: &[Play],
        config: &RolloutConfig,
        cancel: &CancelToken,
        mut on_progress: F,
    ) -> Result<RolloutResult, SearchError>
    where
        F: FnMut(&RolloutProgress),
    {
        config.validate()?;
        self.require_match_rollout_mode()?;
        validate_match_ctx(&ctx)?;
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }
        if candidates.is_empty() {
            return Ok(RolloutResult {
                completed_trials: 0,
                cancelled: false,
                candidates: Vec::new(),
            });
        }

        let root_player = board.turn;
        let opp_ctx = ctx.flipped();
        let specs: Vec<MatchBranchSpec> = candidates
            .iter()
            .map(|p| MatchBranchSpec {
                board: p.resulting_state,
                ctx: opp_ctx,
                pre_cube_at_start: true,
            })
            .collect();

        let (completed_trials, cancelled, stats) =
            self.run_match_branches(root_player, &specs, config, cancel, |done, snap| {
                let prog = RolloutProgress {
                    completed_trials: done,
                    target_trials: config.trials,
                    candidates: build_sorted_candidates(candidates, snap),
                };
                on_progress(&prog);
            })?;

        Ok(RolloutResult {
            completed_trials,
            cancelled,
            candidates: build_sorted_candidates(candidates, &stats),
        })
    }

    /// Run a match-play cube rollout comparing `NoDouble` vs `DoubleTake` (sharing exact
    /// common random dice per trial, with `drop_value = ctx.drop_mwc(self.met())`).
    ///
    /// Strictly match-safe: NEVER calls money-only `race_equity` or `race_cube_values`.
    pub fn rollout_match_cube<F>(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        config: &RolloutConfig,
        cancel: &CancelToken,
        mut on_progress: F,
    ) -> Result<CubeRolloutResult, SearchError>
    where
        F: FnMut(&CubeRolloutProgress),
    {
        config.validate()?;
        self.require_match_rollout_mode()?;
        validate_match_ctx(&ctx)?;
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        let root_player = board.turn;
        let can_offer = ctx.can_offer();
        let drop_value = ctx.drop_mwc(self.met());

        let specs = if can_offer {
            vec![
                MatchBranchSpec {
                    board: *board,
                    ctx,
                    pre_cube_at_start: false,
                },
                MatchBranchSpec {
                    board: *board,
                    ctx: ctx.after_take(),
                    pre_cube_at_start: false,
                },
            ]
        } else {
            vec![MatchBranchSpec {
                board: *board,
                ctx,
                pre_cube_at_start: false,
            }]
        };

        let (completed_trials, cancelled, stats) =
            self.run_match_branches(root_player, &specs, config, cancel, |done, snap| {
                let nd = snap[0];
                let dt = if can_offer {
                    snap[1]
                } else {
                    CandidateRolloutStats::default()
                };
                let (offer_double, take) = if can_offer {
                    match_cube_decision(nd.mean, dt.mean, drop_value, true)
                } else {
                    (false, false)
                };
                let prog = CubeRolloutProgress {
                    completed_trials: done,
                    target_trials: config.trials,
                    no_double: nd,
                    double_take: dt,
                    drop_value,
                    offer_double,
                    take,
                };
                on_progress(&prog);
            })?;

        let nd = stats[0];
        let dt = if can_offer {
            stats[1]
        } else {
            CandidateRolloutStats::default()
        };
        let (offer_double, take) = if can_offer {
            match_cube_decision(nd.mean, dt.mean, drop_value, true)
        } else {
            (false, false)
        };

        Ok(CubeRolloutResult {
            completed_trials,
            cancelled,
            no_double: nd,
            double_take: dt,
            drop_value,
            offer_double,
            take,
        })
    }

    /// Roll out a single match-play board position directly from `board.turn`'s view.
    pub fn rollout_match_position<F>(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        pre_cube: bool,
        config: &RolloutConfig,
        cancel: &CancelToken,
        mut on_progress: F,
    ) -> Result<(u32, bool, CandidateRolloutStats), SearchError>
    where
        F: FnMut(u32, CandidateRolloutStats),
    {
        config.validate()?;
        self.require_match_rollout_mode()?;
        validate_match_ctx(&ctx)?;
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }
        let specs = [MatchBranchSpec {
            board: *board,
            ctx,
            pre_cube_at_start: pre_cube,
        }];
        let (done, cancelled, stats) =
            self.run_match_branches(board.turn, &specs, config, cancel, |d, snap| {
                on_progress(d, snap[0]);
            })?;
        Ok((done, cancelled, stats[0]))
    }

    // ── Shared Batch Orchestrator (1t == 14t 0-ULP Determinism) ──────

    #[inline]
    fn validate_money_cube(
        &self,
        cube: Option<CubeState>,
    ) -> Result<Option<CubeState>, SearchError> {
        if self.mode().is_cubeful() {
            let c = cube.ok_or(SearchError::MissingCube)?;
            c.validate()?;
            Ok(Some(c))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn require_match_rollout_mode(&self) -> Result<(), SearchError> {
        if matches!(self.mode(), EngineMode::Prob5 | EngineMode::Prob5Jan) {
            Ok(())
        } else {
            Err(SearchError::UnsupportedMode)
        }
    }

    fn run_money_branches<F>(
        &self,
        root_player: i32,
        specs: &[MoneyBranchSpec],
        config: &RolloutConfig,
        cancel: &CancelToken,
        on_batch: F,
    ) -> Result<(u32, bool, Vec<CandidateRolloutStats>), SearchError>
    where
        F: FnMut(u32, &[CandidateRolloutStats]),
    {
        self.run_branches_generic(
            specs.len(),
            config,
            cancel,
            on_batch,
            |trial_idx, cand_idx, scratch| {
                self.play_money_trial(
                    root_player,
                    &specs[cand_idx],
                    trial_idx,
                    config,
                    cancel,
                    scratch,
                )
            },
        )
    }

    fn run_match_branches<F>(
        &self,
        root_player: i32,
        specs: &[MatchBranchSpec],
        config: &RolloutConfig,
        cancel: &CancelToken,
        on_batch: F,
    ) -> Result<(u32, bool, Vec<CandidateRolloutStats>), SearchError>
    where
        F: FnMut(u32, &[CandidateRolloutStats]),
    {
        self.run_branches_generic(
            specs.len(),
            config,
            cancel,
            on_batch,
            |trial_idx, cand_idx, scratch| {
                self.play_match_trial(
                    root_player,
                    &specs[cand_idx],
                    trial_idx,
                    config,
                    cancel,
                    scratch,
                )
            },
        )
    }

    /// Execute batched trials in parallel across all physical cores (or sequentially when
    /// `threads <= 1`), merging into `RolloutAccumulator` in strict ascending `trial_index`
    /// order for 0-ULP 1t == 14t bit-exactness.
    fn run_branches_generic<EvalTrial, OnBatch>(
        &self,
        n_cands: usize,
        config: &RolloutConfig,
        cancel: &CancelToken,
        mut on_batch: OnBatch,
        eval_trial: EvalTrial,
    ) -> Result<(u32, bool, Vec<CandidateRolloutStats>), SearchError>
    where
        EvalTrial: Fn(u32, usize, &mut RolloutScratch) -> Result<TrialOutcome, SearchError> + Sync,
        OnBatch: FnMut(u32, &[CandidateRolloutStats]),
    {
        let mut acc = RolloutAccumulator::new(n_cands);
        let need_ply1 = config.playout_plies == 1;
        let requested_threads = config.threads.max(1);
        let use_parallel = requested_threads > 1 && rayon::current_thread_index().is_none();

        let pool = if use_parallel {
            Some(cached_all_core_pool(requested_threads)?)
        } else {
            None
        };

        let max_batch_items = (config.batch_size.min(config.trials) as usize) * n_cands;
        let n_workers = if use_parallel {
            requested_threads.min(max_batch_items).max(1)
        } else {
            1
        };

        // Check out pooled reusable per-worker scratches ONCE for the entire rollout.
        let mut scratch_guard = RolloutScratchGuard::checkout(self.model(), n_workers, need_ply1);
        let scratches = &mut scratch_guard.scratches;
        let mut batch_outcomes: Vec<TrialOutcome> = vec![TrialOutcome::default(); max_batch_items];

        let mut trial_start: u32 = 0;
        let mut cancelled = false;

        while trial_start < config.trials {
            if cancel.is_cancelled() {
                cancelled = true;
                break;
            }
            let trial_end = trial_start
                .saturating_add(config.batch_size)
                .min(config.trials);
            let batch_trials = (trial_end - trial_start) as usize;
            let total_items = batch_trials * n_cands;
            batch_outcomes.resize(total_items, TrialOutcome::default());

            let batch_res: Result<(), SearchError> = if let Some(ref pool) = pool {
                let next_item = AtomicUsize::new(0);
                let aborted = AtomicBool::new(false);
                // Each worker returns `(item_idx, outcome)` pairs in its own local Vec,
                // avoiding any false sharing on the output slice and requiring zero unsafe.
                let worker_results: Vec<Result<Vec<(usize, TrialOutcome)>, SearchError>> = pool
                    .install(|| {
                        scratches
                            .par_iter_mut()
                            .map(|scratch| {
                                let mut local = Vec::with_capacity((total_items / n_workers) + 4);
                                loop {
                                    if aborted.load(Ordering::Relaxed) || cancel.is_cancelled() {
                                        aborted.store(true, Ordering::Relaxed);
                                        return Err(SearchError::Cancelled);
                                    }
                                    let item = next_item.fetch_add(1, Ordering::Relaxed);
                                    if item >= total_items {
                                        break;
                                    }
                                    let t_off = item / n_cands;
                                    let c_idx = item % n_cands;
                                    let trial_idx = trial_start + (t_off as u32);
                                    match eval_trial(trial_idx, c_idx, scratch) {
                                        Ok(out) => local.push((item, out)),
                                        Err(e) => {
                                            aborted.store(true, Ordering::Relaxed);
                                            return Err(e);
                                        }
                                    }
                                }
                                Ok(local)
                            })
                            .collect()
                    });

                let mut err: Option<SearchError> = None;
                for res in worker_results {
                    match res {
                        Ok(local) => {
                            for (item, out) in local {
                                batch_outcomes[item] = out;
                            }
                        }
                        Err(e) => {
                            if err.is_none() {
                                err = Some(e);
                            }
                        }
                    }
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            } else {
                let scratch = &mut scratches[0];
                let mut res = Ok(());
                for (item, slot) in batch_outcomes.iter_mut().enumerate().take(total_items) {
                    if cancel.is_cancelled() {
                        res = Err(SearchError::Cancelled);
                        break;
                    }
                    let t_off = item / n_cands;
                    let c_idx = item % n_cands;
                    let trial_idx = trial_start + (t_off as u32);
                    match eval_trial(trial_idx, c_idx, scratch) {
                        Ok(out) => *slot = out,
                        Err(e) => {
                            res = Err(e);
                            break;
                        }
                    }
                }
                res
            };

            match batch_res {
                Ok(()) => {
                    // Merge in STRICT ascending trial_index order (0-ULP 1t == 14t).
                    for t_off in 0..batch_trials {
                        let base = t_off * n_cands;
                        acc.push_trial(&batch_outcomes[base..base + n_cands]);
                    }
                    trial_start = trial_end;
                    let snap = acc.snapshot();
                    on_batch(acc.trials(), &snap);
                }
                Err(SearchError::Cancelled) => {
                    cancelled = true;
                    break;
                }
                Err(other) => return Err(other),
            }
        }

        if cancelled && acc.trials() == 0 {
            return Err(SearchError::Cancelled);
        }

        let final_snap = acc.snapshot();
        Ok((acc.trials(), cancelled, final_snap))
    }

    // ── Money & DMP Single-Trial Playout Engine ──────────────────────

    fn play_money_trial(
        &self,
        root_player: i32,
        spec: &MoneyBranchSpec,
        trial_idx: u32,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
    ) -> Result<TrialOutcome, SearchError> {
        let mut board = spec.board;
        let mut cube = spec.cube;
        let mut cube_mult = spec.cube_mult;
        let mut stream = TrialDiceStream::new(config.seed, trial_idx, config.stratified);
        let mut luck_sum = 0.0_f64;

        let mode = self.mode();
        let is_cubeful = mode.is_cubeful();
        let is_prob = mode == EngineMode::Prob;
        let fold_enabled = is_cubeful
            && self.config().cube_levels != CubeLevels::None
            && (mode == EngineMode::Cubeful || self.config().cube_fold);

        let mut t: u16 = 0;
        loop {
            // 1. Sub-5 ms cancellation check every ply.
            if cancel.is_cancelled() {
                return Err(SearchError::Cancelled);
            }

            let root_sign = if board.turn == root_player { 1.0 } else { -1.0 };

            // 2. Terminal check FIRST (before bearoff / NN).
            if board.is_game_over() {
                let winner = board.winner().expect("terminal board has winner");
                let gr = board.game_result();
                let gc = cube.is_none_or(|c| c.gammons_count());
                let raw_val = if is_prob {
                    if winner == root_player {
                        1.0
                    } else {
                        0.0
                    }
                } else {
                    let sign = if winner == root_player { 1.0 } else { -1.0 };
                    let pts = terminal_mover_value(mode, gr, gc);
                    sign * cube_mult * pts
                };
                return Ok(TrialOutcome {
                    value: raw_val - luck_sum,
                    raw_value: raw_val,
                    probs5: terminal_probs5_for_root(winner, root_player, gr),
                    plies_played: t,
                });
            }

            let pre_cube_now = t > 0 || spec.pre_cube_at_start;

            // 3. Pre-cube bearoff short-circuit (skipped if `disable_playout_bearoff`).
            if !config.disable_playout_bearoff {
                if let Some(bo) = self.bearoff_ref() {
                    if let Some((mover_val, p_mover)) = self.try_money_playout_bearoff(
                        &board,
                        cube,
                        pre_cube_now && fold_enabled,
                        bo,
                        &mut scratch.bearoff,
                    ) {
                        let raw_val = if is_prob {
                            if board.turn == root_player {
                                mover_val
                            } else {
                                1.0 - mover_val
                            }
                        } else {
                            root_sign * cube_mult * mover_val
                        };
                        return Ok(TrialOutcome {
                            value: raw_val - luck_sum,
                            raw_value: raw_val,
                            probs5: probs5_to_root(p_mover, board.turn, root_player),
                            plies_played: t,
                        });
                    }
                }
            }

            // 4. Truncation or safety-ply horizon check.
            if config.truncate_plies.is_some_and(|lim| t >= lim) || t >= MAX_SAFETY_PLIES {
                let (mover_val, p_mover) = self.eval_money_truncation_leaf(
                    &board,
                    cube,
                    pre_cube_now,
                    config.playout_plies,
                    scratch,
                );
                let raw_val = if is_prob {
                    if board.turn == root_player {
                        mover_val
                    } else {
                        1.0 - mover_val
                    }
                } else {
                    root_sign * cube_mult * mover_val
                };
                return Ok(TrialOutcome {
                    value: raw_val - luck_sum,
                    raw_value: raw_val,
                    probs5: probs5_to_root(p_mover, board.turn, root_player),
                    plies_played: t,
                });
            }

            // 5. Pre-roll cube decision (cubeful money modes only).
            if fold_enabled && pre_cube_now {
                if let Some(c) = cube {
                    if c.can_offer(board.turn) && c.value < MAX_ROLLOUT_MONEY_CUBE {
                        let persp = c.persp_for(board.turn);
                        let (v_nd, v_dt) =
                            self.eval_money_cube_pair(&board, c, config.playout_plies, scratch);
                        let (offer, take) = money_cube_decision(v_nd, v_dt, persp, c.jacoby);
                        if offer {
                            if !take {
                                // Opponent drops: doubler wins 1.0 * current cube_mult.
                                let raw_val = root_sign * cube_mult;
                                return Ok(TrialOutcome {
                                    value: raw_val - luck_sum,
                                    raw_value: raw_val,
                                    probs5: drop_probs5_for_root(board.turn, root_player),
                                    plies_played: t,
                                });
                            }
                            cube = Some(c.after_take(board.turn));
                            cube_mult *= 2.0;
                        }
                    }
                }
            }

            // 6. Dice roll + optional 1-ply Variance Reduction + move selection.
            let (d1, d2) = stream.next_dice();
            let gc = cube.is_none_or(|c| c.gammons_count());

            if t < config.vr_plies {
                let rolled_r = dice_index(d1, d2);
                expand21_dedup(&board, &mut scratch.expand);
                self.eval_money_expand_batch(&board, cube, scratch);

                let mut v_roll = [0.0_f64; 21];
                let mut rolled_best_rep = ReplyRef::default();
                let mut rolled_is_pass = false;

                for (r, slot) in v_roll.iter_mut().enumerate() {
                    if scratch.expand.roll_is_pass[r] {
                        let pass_u = scratch
                            .expand
                            .forced_pass_unique_idx
                            .expect("forced pass must record unique_idx");
                        let mover_v = self.money_reply_value(pass_u as usize, scratch);
                        *slot = mover_v;
                        if r == rolled_r {
                            rolled_is_pass = true;
                            rolled_best_rep = ReplyRef::non_terminal(pass_u);
                        }
                    } else {
                        let replies = scratch.expand.roll_replies(r);
                        let (best_v, best_rep) = self.pick_best_money_reply(replies, gc, scratch);
                        *slot = best_v;
                        if r == rolled_r {
                            rolled_best_rep = best_rep;
                        }
                    }
                }

                // Fixed 0..21 f64 accumulation order for bit-exact VR expectation.
                let mut v_expected = 0.0_f64;
                for r in 0..21 {
                    v_expected += DICE_WEIGHTS[r] * v_roll[r];
                }
                let v_actual = v_roll[rolled_r];
                if is_prob {
                    luck_sum += root_sign * (v_actual - v_expected);
                } else {
                    luck_sum += root_sign * cube_mult * (v_actual - v_expected);
                }

                // Choose next board (0-ply reuses `rolled_best_rep`; 1-ply refines rolled replies).
                let chosen_rep = if config.playout_plies == 1 && !rolled_is_pass {
                    let n_rep = scratch.expand.roll_replies(rolled_r).len();
                    if n_rep > 1 {
                        self.pick_best_money_reply_1ply(rolled_r, cube, gc, scratch)
                    } else {
                        rolled_best_rep
                    }
                } else {
                    rolled_best_rep
                };

                if chosen_rep.is_terminal() {
                    let gr = chosen_rep.terminal_gr as i32;
                    let winner = board.turn;
                    let raw_val = if is_prob {
                        if winner == root_player {
                            1.0
                        } else {
                            0.0
                        }
                    } else {
                        let sign = if winner == root_player { 1.0 } else { -1.0 };
                        sign * cube_mult * terminal_mover_value(mode, gr, gc)
                    };
                    return Ok(TrialOutcome {
                        value: raw_val - luck_sum,
                        raw_value: raw_val,
                        probs5: terminal_probs5_for_root(winner, root_player, gr),
                        plies_played: t + 1,
                    });
                }

                board = scratch.expand.unique_boards[chosen_rep.unique_idx as usize];
            } else {
                // Non-VR fast playout: expand only rolled (d1, d2).
                match expand_single_roll_fast(&board, d1, d2, &mut scratch.expand) {
                    SingleRollKind::ForcedPass => {
                        board = board.switched_turn();
                    }
                    SingleRollKind::SingleMove(next_board) => {
                        board = next_board;
                    }
                    SingleRollKind::Multi(n) => {
                        let best_i = if config.playout_plies == 1 {
                            self.pick_best_money_single_roll_1ply(n, cube, gc, scratch)
                        } else {
                            if !scratch.expand.unique_boards.is_empty() {
                                self.eval_money_expand_batch(&board, cube, scratch);
                            }
                            self.pick_best_money_reply_index(
                                &scratch.expand.replies[..n],
                                gc,
                                scratch,
                            )
                        };
                        board = scratch.expand.plays[best_i].resulting_state;
                    }
                }
            }

            t = t.saturating_add(1);
        }
    }

    /// Check bearoff short-circuit during money/DMP playout (`TIER_TS` / `TIER_HAZ`).
    #[inline]
    fn try_money_playout_bearoff(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        fold: bool,
        bo: &dyn BearoffLookup,
        bo_scratch: &mut BearoffScratch,
    ) -> Option<(f64, [f64; 5])> {
        match self.mode() {
            EngineMode::Cubeful | EngineMode::Prob5Jan => {
                let c = cube.expect("cubeful mode requires cube");
                let tier = bo.exact_tier(board, self.config().bearoff_hazard);
                if tier == BearoffTier::None {
                    return None;
                }
                let persp = c.persp_for(board.turn);
                let v =
                    bo.race_equity(board, persp, fold, self.config().bearoff_hazard, bo_scratch)?;
                let p0 = match tier {
                    BearoffTier::TwoSided => bo.ts_win_prob(board).unwrap_or(0.5),
                    BearoffTier::Hazard => bo.exact_probs5(board).map_or(0.5, |p| p[0]),
                    BearoffTier::None => unreachable!(),
                };
                Some((v, [p0, 0.0, 0.0, 0.0, 0.0]))
            }
            EngineMode::Prob5 if self.config().prob5_bearoff => {
                if bo.exact_tier(board, false) == BearoffTier::TwoSided {
                    let p0 = bo.ts_win_prob(board)?;
                    Some((2.0 * p0 - 1.0, [p0, 0.0, 0.0, 0.0, 0.0]))
                } else {
                    None
                }
            }
            EngineMode::Prob => {
                if bo.exact_tier(board, false) == BearoffTier::TwoSided {
                    let p0 = bo.ts_win_prob(board)?;
                    Some((p0, [p0, 0.0, 0.0, 0.0, 0.0]))
                } else {
                    None
                }
            }
            EngineMode::Equity => {
                if bo.exact_tier(board, false) == BearoffTier::TwoSided {
                    let p0 = bo.ts_win_prob(board)?;
                    Some((2.0 * p0 - 1.0, [p0, 0.0, 0.0, 0.0, 0.0]))
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Evaluate a money/DMP truncation leaf (mover's view, per unit cube) along with `probs5`.
    fn eval_money_truncation_leaf(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        pre_cube: bool,
        playout_plies: u8,
        scratch: &mut RolloutScratch,
    ) -> (f64, [f64; 5]) {
        if playout_plies == 1 {
            let v = if pre_cube {
                self.eval_money_v_1ply_seq(board, cube, scratch)
            } else {
                self.eval_money_w_1ply_seq(board, cube, scratch)
            };
            let p_est = if self.mode() == EngineMode::Prob {
                [v.clamp(0.0, 1.0), 0.0, 0.0, 0.0, 0.0]
            } else {
                [((v + 1.0) * 0.5).clamp(0.0, 1.0), 0.0, 0.0, 0.0, 0.0]
            };
            return (v, p_est);
        }

        let bo = self.bearoff_ref();
        let cfg = self.config();
        match self.mode() {
            EngineMode::Prob => {
                let mut feat = [0.0f32; NUM_FEATURES_196];
                encode_state(board, &mut feat);
                let mut out = [0.0f32; 1];
                self.model()
                    .forward_single(&feat, &mut out, &mut scratch.eval);
                let v = out[0] as f64;
                (v, [v.clamp(0.0, 1.0), 0.0, 0.0, 0.0, 0.0])
            }
            EngineMode::Equity => {
                let mut feat = [0.0f32; NUM_FEATURES_196];
                encode_state(board, &mut feat);
                let mut out = [0.0f32; 1];
                self.model()
                    .forward_single(&feat, &mut out, &mut scratch.eval);
                let v = out[0] as f64;
                (v, [((v + 1.0) * 0.5).clamp(0.0, 1.0), 0.0, 0.0, 0.0, 0.0])
            }
            EngineMode::Prob5 => {
                if cfg.prob5_bearoff {
                    if let Some(bo) = bo {
                        if bo.exact_tier(board, false) == BearoffTier::TwoSided {
                            if let Some(p0) = bo.ts_win_prob(board) {
                                return (2.0 * p0 - 1.0, [p0, 0.0, 0.0, 0.0, 0.0]);
                            }
                        } else if let Some(p) = bo.exact_probs5(board) {
                            return (bgc_jan_cubeless_equity(&p), p);
                        }
                    }
                }
                let (clamped, eq) =
                    eval_prob5_net_single(self.model(), board, cfg.board_sanity, &mut scratch.eval);
                let p = [
                    clamped[0] as f64,
                    clamped[1] as f64,
                    clamped[2] as f64,
                    clamped[3] as f64,
                    clamped[4] as f64,
                ];
                (eq as f64, p)
            }
            EngineMode::Cubeful => {
                let c = cube.expect("Cubeful requires cube");
                let persp = c.persp_for(board.turn);
                let allow_fold = pre_cube && cfg.cube_levels != CubeLevels::None;
                if let Some(bo) = bo {
                    let tier = bo.exact_tier(board, cfg.bearoff_hazard);
                    if tier != BearoffTier::None {
                        if let Some(v) = bo.race_equity(
                            board,
                            persp,
                            allow_fold,
                            cfg.bearoff_hazard,
                            &mut scratch.bearoff,
                        ) {
                            let p0 = match tier {
                                BearoffTier::TwoSided => bo.ts_win_prob(board).unwrap_or(0.5),
                                BearoffTier::Hazard => bo.exact_probs5(board).map_or(0.5, |p| p[0]),
                                BearoffTier::None => unreachable!(),
                            };
                            return (v, [p0, 0.0, 0.0, 0.0, 0.0]);
                        }
                    }
                }
                let mut feat = [0.0f32; NUM_FEATURES_196];
                encode_state(board, &mut feat);
                let ctx = [CubeContext::new(
                    persp,
                    allow_fold && c.can_offer(board.turn),
                )];
                let mut out = [0.0f32; 1];
                self.model()
                    .forward_cubeful_contexts(&feat, &ctx, &mut out, &mut scratch.eval);
                let mut val = out[0] as f64;
                if cfg.clamp_cubeful_leaves {
                    val = clamp_cubeful_leaf(val, &feat, c.gammons_count());
                }
                (
                    val,
                    [((val + 1.0) * 0.5).clamp(0.0, 1.0), 0.0, 0.0, 0.0, 0.0],
                )
            }
            EngineMode::Prob5Jan => {
                let c = cube.expect("Prob5Jan requires cube");
                let persp = c.persp_for(board.turn);
                let fold = pre_cube && cfg.cube_fold && cfg.cube_levels != CubeLevels::None;
                if let Some(bo) = bo {
                    let tier = bo.exact_tier(board, cfg.bearoff_hazard);
                    if tier != BearoffTier::None {
                        if let Some(v) = bo.race_equity(
                            board,
                            persp,
                            fold,
                            cfg.bearoff_hazard,
                            &mut scratch.bearoff,
                        ) {
                            let p0 = match tier {
                                BearoffTier::TwoSided => bo.ts_win_prob(board).unwrap_or(0.5),
                                BearoffTier::Hazard => bo.exact_probs5(board).map_or(0.5, |p| p[0]),
                                BearoffTier::None => unreachable!(),
                            };
                            return (v, [p0, 0.0, 0.0, 0.0, 0.0]);
                        }
                    } else if let Some(p) = bo.exact_probs5(board) {
                        let v = if fold {
                            bgc_jan_equity_folded(&p, persp_to_c(persp), cfg.janowski_x, c.jacoby)
                        } else {
                            bgc_jan_equity(&p, persp_to_c(persp), cfg.janowski_x, c.jacoby)
                        };
                        return (v, p);
                    }
                }
                let (clamped, _) =
                    eval_prob5_net_single(self.model(), board, cfg.board_sanity, &mut scratch.eval);
                let p = [
                    clamped[0] as f64,
                    clamped[1] as f64,
                    clamped[2] as f64,
                    clamped[3] as f64,
                    clamped[4] as f64,
                ];
                let v = if fold {
                    bgc_jan_equity_folded(&p, persp_to_c(persp), cfg.janowski_x, c.jacoby)
                } else {
                    bgc_jan_equity(&p, persp_to_c(persp), cfg.janowski_x, c.jacoby)
                };
                (v, p)
            }
        }
    }

    /// Evaluate money pre-roll `(v_nd, v_dt)` (mover's view, per unit cube) in one NN pass.
    fn eval_money_cube_pair(
        &self,
        board: &BoardState,
        cube: CubeState,
        playout_plies: u8,
        scratch: &mut RolloutScratch,
    ) -> (f64, f64) {
        if playout_plies == 1 {
            let (w_nd, w_at) = self.eval_money_w_1ply_pair_seq(board, cube, scratch);
            return (w_nd, 2.0 * w_at);
        }

        let persp = cube.persp_for(board.turn);
        let cfg = self.config();
        match self.mode() {
            EngineMode::Cubeful => {
                if let Some(bo) = self.bearoff_ref() {
                    if let Some((nd, dt)) =
                        bo.race_cube_values(board, persp, cfg.bearoff_hazard, &mut scratch.bearoff)
                    {
                        return (nd, dt);
                    }
                }
                let mut feat = [0.0f32; NUM_FEATURES_196];
                encode_state(board, &mut feat);
                let ctxs = [
                    CubeContext::new(persp, false),
                    CubeContext::new(CubePerspective::Theirs, false),
                ];
                let mut out = [0.0f32; 2];
                self.model()
                    .forward_cubeful_contexts(&feat, &ctxs, &mut out, &mut scratch.eval);
                let mut w_nd = out[0] as f64;
                let mut w_at = out[1] as f64;
                if cfg.clamp_cubeful_leaves {
                    w_nd = clamp_cubeful_leaf(w_nd, &feat, cube.gammons_count());
                    w_at = clamp_cubeful_leaf(w_at, &feat, true);
                }
                (w_nd, 2.0 * w_at)
            }
            EngineMode::Prob5Jan => {
                if let Some(bo) = self.bearoff_ref() {
                    if let Some((nd, dt)) =
                        bo.race_cube_values(board, persp, cfg.bearoff_hazard, &mut scratch.bearoff)
                    {
                        return (nd, dt);
                    }
                    if let Some(p) = bo.exact_probs5(board) {
                        let nd = bgc_jan_equity(&p, persp_to_c(persp), cfg.janowski_x, cube.jacoby);
                        let at = bgc_jan_equity(
                            &p,
                            persp_to_c(CubePerspective::Theirs),
                            cfg.janowski_x,
                            cube.jacoby,
                        );
                        return (nd, 2.0 * at);
                    }
                }
                let (clamped, _) =
                    eval_prob5_net_single(self.model(), board, cfg.board_sanity, &mut scratch.eval);
                let p = [
                    clamped[0] as f64,
                    clamped[1] as f64,
                    clamped[2] as f64,
                    clamped[3] as f64,
                    clamped[4] as f64,
                ];
                let nd = bgc_jan_equity(&p, persp_to_c(persp), cfg.janowski_x, cube.jacoby);
                let at = bgc_jan_equity(
                    &p,
                    persp_to_c(CubePerspective::Theirs),
                    cfg.janowski_x,
                    cube.jacoby,
                );
                (nd, 2.0 * at)
            }
            _ => unreachable!("eval_money_cube_pair only called for cubeful modes"),
        }
    }

    /// Run a batched 0-ply pre-cube evaluation over `scratch.expand.unique_boards` for money/DMP.
    fn eval_money_expand_batch(
        &self,
        parent_board: &BoardState,
        cube: Option<CubeState>,
        scratch: &mut RolloutScratch,
    ) {
        if scratch.expand.unique_boards.is_empty() {
            return;
        }
        let cfg = self.config();
        match self.mode() {
            EngineMode::Prob5Jan => {
                let c = cube.expect("Prob5Jan requires cube");
                let branch = [JanBranch::from_cube(c, 1 - parent_board.turn)];
                leaf_jan_batch(
                    self.model(),
                    &scratch.expand.unique_boards,
                    &scratch.expand.feats196,
                    &branch,
                    cfg.cube_fold,
                    cfg.cube_fold,
                    self.bearoff_ref(),
                    cfg,
                    &mut scratch.eval,
                    &mut scratch.bearoff,
                    &mut scratch.leaves,
                );
            }
            mode => {
                let route_bearoff = match mode {
                    EngineMode::Cubeful => self
                        .bearoff_ref()
                        .is_some_and(|bo| bo.may_reach(parent_board, 1, cfg.bearoff_hazard)),
                    EngineMode::Prob5 => cfg.prob5_bearoff && self.bearoff_ref().is_some(),
                    _ => false,
                };
                let cubes_buf;
                let cubes_arg: &[CubeState] = if mode == EngineMode::Cubeful {
                    cubes_buf = [cube.expect("Cubeful requires cube")];
                    &cubes_buf
                } else {
                    &[]
                };
                leaf_scalar_batch(
                    self.model(),
                    mode,
                    &scratch.expand.unique_boards,
                    &scratch.expand.feats196,
                    cubes_arg,
                    true,
                    self.bearoff_ref(),
                    route_bearoff,
                    cfg,
                    &mut scratch.eval,
                    &mut scratch.bearoff,
                    &mut scratch.leaves,
                );
            }
        }
    }

    #[inline]
    fn money_reply_value(&self, unique_idx: usize, scratch: &RolloutScratch) -> f64 {
        if self.mode() == EngineMode::Prob5Jan {
            -scratch.leaves.jan_leaves[unique_idx].v[0]
        } else {
            flip_scalar(self.mode(), scratch.leaves.vals[unique_idx])
        }
    }

    #[inline]
    fn pick_best_money_reply(
        &self,
        replies: &[ReplyRef],
        gc: bool,
        scratch: &RolloutScratch,
    ) -> (f64, ReplyRef) {
        let mode = self.mode();
        if mode == EngineMode::Prob5Jan {
            let mut best_v = f64::NEG_INFINITY;
            let mut best_rep = replies[0];
            let mut bv = 0.0_f32;
            let mut bs = 0.0_f32;
            let mut have = false;
            for &rep in replies {
                let (v, sec) = if rep.is_terminal() {
                    let gr = rep.terminal_gr as i32;
                    (terminal_mover_value(mode, gr, gc), gr as f64)
                } else {
                    let lf = scratch.leaves.jan_leaves[rep.unique_idx as usize];
                    (-lf.v[0], -lf.sec)
                };
                if jan_pick_better_mover(v, sec, have, &mut bv, &mut bs) {
                    best_v = v;
                    best_rep = rep;
                    have = true;
                }
            }
            (best_v, best_rep)
        } else {
            let mut best_v = f64::NEG_INFINITY;
            let mut best_rep = replies[0];
            for &rep in replies {
                let v = if rep.is_terminal() {
                    terminal_mover_value(mode, rep.terminal_gr as i32, gc)
                } else {
                    flip_scalar(mode, scratch.leaves.vals[rep.unique_idx as usize])
                };
                if v > best_v {
                    best_v = v;
                    best_rep = rep;
                }
            }
            (best_v, best_rep)
        }
    }

    #[inline]
    fn pick_best_money_reply_index(
        &self,
        replies: &[ReplyRef],
        gc: bool,
        scratch: &RolloutScratch,
    ) -> usize {
        let mode = self.mode();
        if mode == EngineMode::Prob5Jan {
            let mut best_i = 0usize;
            let mut bv = 0.0_f32;
            let mut bs = 0.0_f32;
            let mut have = false;
            for (i, &rep) in replies.iter().enumerate() {
                let (v, sec) = if rep.is_terminal() {
                    let gr = rep.terminal_gr as i32;
                    (terminal_mover_value(mode, gr, gc), gr as f64)
                } else {
                    let lf = scratch.leaves.jan_leaves[rep.unique_idx as usize];
                    (-lf.v[0], -lf.sec)
                };
                if jan_pick_better_mover(v, sec, have, &mut bv, &mut bs) {
                    best_i = i;
                    have = true;
                }
            }
            best_i
        } else {
            let mut best_v = f64::NEG_INFINITY;
            let mut best_i = 0usize;
            for (i, &rep) in replies.iter().enumerate() {
                let v = if rep.is_terminal() {
                    terminal_mover_value(mode, rep.terminal_gr as i32, gc)
                } else {
                    flip_scalar(mode, scratch.leaves.vals[rep.unique_idx as usize])
                };
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            best_i
        }
    }

    // ── Optional 1-Ply Sequential Money Playout Helpers ──────────────

    fn eval_money_w_1ply_pair_seq(
        &self,
        board: &BoardState,
        cube: CubeState,
        scratch: &mut RolloutScratch,
    ) -> (f64, f64) {
        let cfg = self.config();
        let persp = cube.persp_for(board.turn);
        if let Some(bo) = self.bearoff_ref() {
            if let Some((nd, dt)) =
                bo.race_cube_values(board, persp, cfg.bearoff_hazard, &mut scratch.bearoff)
            {
                return (nd, dt * 0.5);
            }
        }
        let p_exp = scratch.ply1_expand.get_or_insert_with(ExpandScratch::new);
        let p_lf = scratch.ply1_leaves.get_or_insert_with(LeafScratch::new);
        expand21_dedup(board, p_exp);
        let cubes = [cube, cube.after_take(board.turn)];
        let leaf_player = 1 - board.turn;
        let mode = self.mode();

        if mode == EngineMode::Prob5Jan {
            let branches = [
                JanBranch::from_cube(cubes[0], leaf_player),
                JanBranch::from_cube(cubes[1], leaf_player),
            ];
            leaf_jan_batch(
                self.model(),
                &p_exp.unique_boards,
                &p_exp.feats196,
                &branches,
                cfg.cube_fold,
                cfg.cube_fold,
                self.bearoff_ref(),
                cfg,
                &mut scratch.eval,
                &mut scratch.bearoff,
                p_lf,
            );
            let mut sums = [0.0_f64; 2];
            for (r, &w) in DICE_WEIGHTS.iter().enumerate() {
                let replies = p_exp.roll_replies(r);
                for (m, sum_slot) in sums.iter_mut().enumerate() {
                    let gc = cubes[m].gammons_count();
                    let mut best_v = f64::NEG_INFINITY;
                    let mut bv = 0.0_f32;
                    let mut bs = 0.0_f32;
                    let mut have = false;
                    for &rep in replies {
                        let (v, sec) = if rep.is_terminal() {
                            let gr = rep.terminal_gr as i32;
                            (terminal_mover_value(mode, gr, gc), gr as f64)
                        } else {
                            let lf = p_lf.jan_leaves[rep.unique_idx as usize];
                            (-lf.v[m], -lf.sec)
                        };
                        if jan_pick_better_mover(v, sec, have, &mut bv, &mut bs) {
                            best_v = v;
                            have = true;
                        }
                    }
                    *sum_slot += w * best_v;
                }
            }
            (sums[0], sums[1])
        } else {
            let route_bo = self
                .bearoff_ref()
                .is_some_and(|bo| bo.may_reach(board, 1, cfg.bearoff_hazard));
            leaf_scalar_batch(
                self.model(),
                mode,
                &p_exp.unique_boards,
                &p_exp.feats196,
                &cubes,
                true,
                self.bearoff_ref(),
                route_bo,
                cfg,
                &mut scratch.eval,
                &mut scratch.bearoff,
                p_lf,
            );
            let mut sums = [0.0_f64; 2];
            for (r, &w) in DICE_WEIGHTS.iter().enumerate() {
                let replies = p_exp.roll_replies(r);
                for (m, sum_slot) in sums.iter_mut().enumerate() {
                    let gc = cubes[m].gammons_count();
                    let mut best_v = f64::NEG_INFINITY;
                    for &rep in replies {
                        let v = if rep.is_terminal() {
                            terminal_mover_value(mode, rep.terminal_gr as i32, gc)
                        } else {
                            flip_scalar(mode, p_lf.vals[rep.unique_idx as usize * 2 + m])
                        };
                        if v > best_v {
                            best_v = v;
                        }
                    }
                    *sum_slot += w * best_v;
                }
            }
            (sums[0], sums[1])
        }
    }

    fn eval_money_w_1ply_seq(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        scratch: &mut RolloutScratch,
    ) -> f64 {
        let cfg = self.config();
        let mode = self.mode();
        if let Some(bo) = self.bearoff_ref() {
            if let Some((v, _)) =
                self.try_money_playout_bearoff(board, cube, false, bo, &mut scratch.bearoff)
            {
                return v;
            }
        }
        let p_exp = scratch.ply1_expand.get_or_insert_with(ExpandScratch::new);
        let p_lf = scratch.ply1_leaves.get_or_insert_with(LeafScratch::new);
        expand21_dedup(board, p_exp);
        let gc = cube.is_none_or(|c| c.gammons_count());

        if mode == EngineMode::Prob5Jan {
            let c = cube.expect("Prob5Jan requires cube");
            let branch = [JanBranch::from_cube(c, 1 - board.turn)];
            leaf_jan_batch(
                self.model(),
                &p_exp.unique_boards,
                &p_exp.feats196,
                &branch,
                cfg.cube_fold,
                cfg.cube_fold,
                self.bearoff_ref(),
                cfg,
                &mut scratch.eval,
                &mut scratch.bearoff,
                p_lf,
            );
            let mut sum = 0.0_f64;
            for (r, &w) in DICE_WEIGHTS.iter().enumerate() {
                let mut best_v = f64::NEG_INFINITY;
                let mut bv = 0.0_f32;
                let mut bs = 0.0_f32;
                let mut have = false;
                for &rep in p_exp.roll_replies(r) {
                    let (v, sec) = if rep.is_terminal() {
                        let gr = rep.terminal_gr as i32;
                        (terminal_mover_value(mode, gr, gc), gr as f64)
                    } else {
                        let lf = p_lf.jan_leaves[rep.unique_idx as usize];
                        (-lf.v[0], -lf.sec)
                    };
                    if jan_pick_better_mover(v, sec, have, &mut bv, &mut bs) {
                        best_v = v;
                        have = true;
                    }
                }
                sum += w * best_v;
            }
            sum
        } else {
            let route_bo = match mode {
                EngineMode::Cubeful => self
                    .bearoff_ref()
                    .is_some_and(|bo| bo.may_reach(board, 1, cfg.bearoff_hazard)),
                EngineMode::Prob5 => cfg.prob5_bearoff && self.bearoff_ref().is_some(),
                _ => false,
            };
            let cubes_buf;
            let cubes_arg: &[CubeState] = if mode == EngineMode::Cubeful {
                cubes_buf = [cube.expect("Cubeful requires cube")];
                &cubes_buf
            } else {
                &[]
            };
            leaf_scalar_batch(
                self.model(),
                mode,
                &p_exp.unique_boards,
                &p_exp.feats196,
                cubes_arg,
                true,
                self.bearoff_ref(),
                route_bo,
                cfg,
                &mut scratch.eval,
                &mut scratch.bearoff,
                p_lf,
            );
            let mut sum = 0.0_f64;
            for (r, &w) in DICE_WEIGHTS.iter().enumerate() {
                let mut best_v = f64::NEG_INFINITY;
                for &rep in p_exp.roll_replies(r) {
                    let v = if rep.is_terminal() {
                        terminal_mover_value(mode, rep.terminal_gr as i32, gc)
                    } else {
                        flip_scalar(mode, p_lf.vals[rep.unique_idx as usize])
                    };
                    if v > best_v {
                        best_v = v;
                    }
                }
                sum += w * best_v;
            }
            sum
        }
    }

    fn eval_money_v_1ply_seq(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        scratch: &mut RolloutScratch,
    ) -> f64 {
        let mode = self.mode();
        let cfg = self.config();
        let fold = mode.is_cubeful()
            && cfg.cube_levels != CubeLevels::None
            && (mode == EngineMode::Cubeful || cfg.cube_fold);
        if fold {
            if let Some(c) = cube {
                if c.can_offer(board.turn) {
                    let (w_nd, w_at) = self.eval_money_w_1ply_pair_seq(board, c, scratch);
                    let force_jacoby_cash =
                        mode == EngineMode::Cubeful && !cfg.parity_internal_fold;
                    return fold_money_cube(
                        w_nd,
                        2.0 * w_at,
                        c.persp_for(board.turn),
                        c.jacoby,
                        force_jacoby_cash,
                    );
                }
            }
        }
        self.eval_money_w_1ply_seq(board, cube, scratch)
    }

    fn pick_best_money_reply_1ply(
        &self,
        rolled_r: usize,
        cube: Option<CubeState>,
        gc: bool,
        scratch: &mut RolloutScratch,
    ) -> ReplyRef {
        let mode = self.mode();
        let start = scratch.expand.roll_offsets[rolled_r];
        let end = scratch.expand.roll_offsets[rolled_r + 1];
        let mut best_v = f64::NEG_INFINITY;
        let mut best_rep = scratch.expand.replies[start];
        for idx in start..end {
            let rep = scratch.expand.replies[idx];
            let v = if rep.is_terminal() {
                terminal_mover_value(mode, rep.terminal_gr as i32, gc)
            } else {
                let child = scratch.expand.unique_boards[rep.unique_idx as usize];
                flip_scalar(mode, self.eval_money_v_1ply_seq(&child, cube, scratch))
            };
            if v > best_v {
                best_v = v;
                best_rep = rep;
            }
        }
        best_rep
    }

    fn pick_best_money_single_roll_1ply(
        &self,
        n: usize,
        cube: Option<CubeState>,
        gc: bool,
        scratch: &mut RolloutScratch,
    ) -> usize {
        let mode = self.mode();
        let mut best_v = f64::NEG_INFINITY;
        let mut best_i = 0usize;
        for i in 0..n {
            let rep = scratch.expand.replies[i];
            let v = if rep.is_terminal() {
                terminal_mover_value(mode, rep.terminal_gr as i32, gc)
            } else {
                let child = scratch.expand.plays[i].resulting_state;
                flip_scalar(mode, self.eval_money_v_1ply_seq(&child, cube, scratch))
            };
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    }

    // ── Match-Play Single-Trial Playout Engine ───────────────────────

    fn play_match_trial(
        &self,
        root_player: i32,
        spec: &MatchBranchSpec,
        trial_idx: u32,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
    ) -> Result<TrialOutcome, SearchError> {
        let mut board = spec.board;
        let mut ctx = spec.ctx;
        let mut stream = TrialDiceStream::new(config.seed, trial_idx, config.stratified);
        let mut luck_sum = 0.0_f64;

        let met: &MatchEquityTable = self.met();
        let x = self.config().janowski_x;
        let board_sanity = self.config().board_sanity;
        let fold_enabled = self.config().cube_levels != CubeLevels::None && self.config().cube_fold;

        let mut t: u16 = 0;
        loop {
            // 1. Sub-5 ms cancellation check every ply.
            if cancel.is_cancelled() {
                return Err(SearchError::Cancelled);
            }

            let root_sign = if board.turn == root_player { 1.0 } else { -1.0 };

            // 2. Terminal check FIRST (before bearoff / NN).
            if board.is_game_over() {
                let winner = board.winner().expect("terminal board has winner");
                let gr = board.game_result();
                let mover_mwc = if winner == board.turn {
                    ctx.terminal_win_mwc(gr, met)
                } else {
                    ctx.terminal_loss_mwc(gr, met)
                };
                let raw_val = if board.turn == root_player {
                    mover_mwc
                } else {
                    1.0 - mover_mwc
                };
                return Ok(TrialOutcome {
                    value: raw_val - luck_sum,
                    raw_value: raw_val,
                    probs5: terminal_probs5_for_root(winner, root_player, gr),
                    plies_played: t,
                });
            }

            let pre_cube_now = t > 0 || spec.pre_cube_at_start;

            // 3. Match-safe bearoff short-circuit (TIER_TS ONLY — NEVER race_equity / TIER_HAZ!).
            if !config.disable_playout_bearoff {
                if let Some(bo) = self.bearoff_ref() {
                    if let Some(p0) = bo.ts_win_prob(&board) {
                        let p = [p0, 0.0, 0.0, 0.0, 0.0];
                        let mover_mwc = if pre_cube_now && fold_enabled {
                            match_janowski_mwc_folded(&p, &ctx, met, x)
                        } else {
                            match_janowski_mwc(&p, &ctx, met, x)
                        };
                        let raw_val = if board.turn == root_player {
                            mover_mwc
                        } else {
                            1.0 - mover_mwc
                        };
                        return Ok(TrialOutcome {
                            value: raw_val - luck_sum,
                            raw_value: raw_val,
                            probs5: probs5_to_root(p, board.turn, root_player),
                            plies_played: t,
                        });
                    }
                }
            }

            // 4. Truncation or safety-ply horizon check.
            if config.truncate_plies.is_some_and(|lim| t >= lim) || t >= MAX_SAFETY_PLIES {
                let (mover_mwc, p_mover) = if config.playout_plies == 1 {
                    let mwc = if pre_cube_now {
                        self.eval_match_v_1ply_seq(&board, &ctx, scratch)
                    } else {
                        self.eval_match_w_1ply_seq(&board, &ctx, scratch)
                    };
                    let p = eval_match_prob5_single_safe(
                        self.model(),
                        &board,
                        self.bearoff_ref(),
                        board_sanity,
                        &mut scratch.eval,
                    );
                    (mwc, p)
                } else {
                    let p = eval_match_prob5_single_safe(
                        self.model(),
                        &board,
                        self.bearoff_ref(),
                        board_sanity,
                        &mut scratch.eval,
                    );
                    let mwc = if pre_cube_now && fold_enabled {
                        match_janowski_mwc_folded(&p, &ctx, met, x)
                    } else {
                        match_janowski_mwc(&p, &ctx, met, x)
                    };
                    (mwc, p)
                };
                let raw_val = if board.turn == root_player {
                    mover_mwc
                } else {
                    1.0 - mover_mwc
                };
                return Ok(TrialOutcome {
                    value: raw_val - luck_sum,
                    raw_value: raw_val,
                    probs5: probs5_to_root(p_mover, board.turn, root_player),
                    plies_played: t,
                });
            }

            // 5. Pre-roll match cube decision.
            if fold_enabled && pre_cube_now && ctx.can_offer() {
                let (v_nd, v_dt) = if config.playout_plies == 1 {
                    self.eval_match_w_1ply_pair_seq(&board, &ctx, scratch)
                } else {
                    let p = eval_match_prob5_single_safe(
                        self.model(),
                        &board,
                        self.bearoff_ref(),
                        board_sanity,
                        &mut scratch.eval,
                    );
                    (
                        match_janowski_mwc(&p, &ctx, met, x),
                        match_janowski_mwc(&p, &ctx.after_take(), met, x),
                    )
                };
                let v_dp = ctx.drop_mwc(met);
                let (offer, take) = match_cube_decision(v_nd, v_dt, v_dp, true);
                if offer {
                    if !take {
                        let raw_val = if board.turn == root_player {
                            v_dp
                        } else {
                            1.0 - v_dp
                        };
                        return Ok(TrialOutcome {
                            value: raw_val - luck_sum,
                            raw_value: raw_val,
                            probs5: drop_probs5_for_root(board.turn, root_player),
                            plies_played: t,
                        });
                    }
                    ctx = ctx.after_take();
                }
            }

            // 6. Dice roll + optional 1-ply Variance Reduction + move selection.
            let (d1, d2) = stream.next_dice();
            let opp_ctx = ctx.flipped();

            if t < config.vr_plies {
                let rolled_r = dice_index(d1, d2);
                expand21_dedup(&board, &mut scratch.expand);
                self.eval_match_expand_batch(&opp_ctx, fold_enabled, scratch);

                let mut v_roll = [0.0_f64; 21];
                let mut rolled_best_rep = ReplyRef::default();
                let mut rolled_is_pass = false;

                for (r, slot) in v_roll.iter_mut().enumerate() {
                    if scratch.expand.roll_is_pass[r] {
                        let pass_u = scratch
                            .expand
                            .forced_pass_unique_idx
                            .expect("forced pass must record unique_idx");
                        let mover_mwc = 1.0 - scratch.match_opp_mwc[pass_u as usize];
                        *slot = mover_mwc;
                        if r == rolled_r {
                            rolled_is_pass = true;
                            rolled_best_rep = ReplyRef::non_terminal(pass_u);
                        }
                    } else {
                        let replies = scratch.expand.roll_replies(r);
                        let mut best_v = f64::NEG_INFINITY;
                        let mut best_rep = replies[0];
                        for &rep in replies {
                            let v = if rep.is_terminal() {
                                ctx.terminal_win_mwc(rep.terminal_gr as i32, met)
                            } else {
                                1.0 - scratch.match_opp_mwc[rep.unique_idx as usize]
                            };
                            if v > best_v {
                                best_v = v;
                                best_rep = rep;
                            }
                        }
                        *slot = best_v;
                        if r == rolled_r {
                            rolled_best_rep = best_rep;
                        }
                    }
                }

                // Fixed 0..21 f64 accumulation order for bit-exact VR expectation.
                let mut v_expected = 0.0_f64;
                for r in 0..21 {
                    v_expected += DICE_WEIGHTS[r] * v_roll[r];
                }
                let v_actual = v_roll[rolled_r];
                luck_sum += root_sign * (v_actual - v_expected);

                let chosen_rep = if config.playout_plies == 1 && !rolled_is_pass {
                    let n_rep = scratch.expand.roll_replies(rolled_r).len();
                    if n_rep > 1 {
                        self.pick_best_match_reply_1ply(rolled_r, &ctx, &opp_ctx, scratch)
                    } else {
                        rolled_best_rep
                    }
                } else {
                    rolled_best_rep
                };

                if chosen_rep.is_terminal() {
                    let gr = chosen_rep.terminal_gr as i32;
                    let winner = board.turn;
                    let mover_mwc = ctx.terminal_win_mwc(gr, met);
                    let raw_val = if winner == root_player {
                        mover_mwc
                    } else {
                        1.0 - mover_mwc
                    };
                    return Ok(TrialOutcome {
                        value: raw_val - luck_sum,
                        raw_value: raw_val,
                        probs5: terminal_probs5_for_root(winner, root_player, gr),
                        plies_played: t + 1,
                    });
                }

                board = scratch.expand.unique_boards[chosen_rep.unique_idx as usize];
                ctx = opp_ctx;
            } else {
                // Non-VR fast playout: expand only rolled (d1, d2).
                match expand_single_roll_fast(&board, d1, d2, &mut scratch.expand) {
                    SingleRollKind::ForcedPass => {
                        board = board.switched_turn();
                        ctx = opp_ctx;
                    }
                    SingleRollKind::SingleMove(next_board) => {
                        board = next_board;
                        ctx = opp_ctx;
                    }
                    SingleRollKind::Multi(n) => {
                        let best_i = if config.playout_plies == 1 {
                            self.pick_best_match_single_roll_1ply(n, &ctx, &opp_ctx, scratch)
                        } else {
                            if !scratch.expand.unique_boards.is_empty() {
                                self.eval_match_expand_batch(&opp_ctx, fold_enabled, scratch);
                            }
                            let mut best_v = f64::NEG_INFINITY;
                            let mut best_i = 0usize;
                            for i in 0..n {
                                let rep = scratch.expand.replies[i];
                                let v = if rep.is_terminal() {
                                    ctx.terminal_win_mwc(rep.terminal_gr as i32, met)
                                } else {
                                    1.0 - scratch.match_opp_mwc[rep.unique_idx as usize]
                                };
                                if v > best_v {
                                    best_v = v;
                                    best_i = i;
                                }
                            }
                            best_i
                        };
                        board = scratch.expand.plays[best_i].resulting_state;
                        ctx = opp_ctx;
                    }
                }
            }

            t = t.saturating_add(1);
        }
    }

    fn eval_match_expand_batch(
        &self,
        opp_ctx: &MatchContext,
        fold_enabled: bool,
        scratch: &mut RolloutScratch,
    ) {
        let n = scratch.expand.unique_boards.len();
        scratch.match_opp_mwc.clear();
        if n == 0 {
            return;
        }
        eval_match_prob5_batch_safe(
            self.model(),
            &scratch.expand.unique_boards,
            &scratch.expand.feats196,
            self.bearoff_ref(),
            self.config().board_sanity,
            &mut scratch.eval,
            &mut scratch.match_raw_out,
            &mut scratch.match_probs5,
            &mut scratch.match_handled_by_bo,
        );
        let met = self.met();
        let x = self.config().janowski_x;
        scratch.match_opp_mwc.reserve(n);
        if fold_enabled {
            for p in &scratch.match_probs5[..n] {
                scratch
                    .match_opp_mwc
                    .push(match_janowski_mwc_folded(p, opp_ctx, met, x));
            }
        } else {
            for p in &scratch.match_probs5[..n] {
                scratch
                    .match_opp_mwc
                    .push(match_janowski_mwc(p, opp_ctx, met, x));
            }
        }
    }

    // ── Optional 1-Ply Sequential Match Playout Helpers ──────────────

    fn eval_match_w_1ply_pair_seq(
        &self,
        board: &BoardState,
        ctx: &MatchContext,
        scratch: &mut RolloutScratch,
    ) -> (f64, f64) {
        let met = self.met();
        let x = self.config().janowski_x;
        let ctxs = [*ctx, ctx.after_take()];
        if let Some(bo) = self.bearoff_ref() {
            if let Some(p0) = bo.ts_win_prob(board) {
                let p = [p0, 0.0, 0.0, 0.0, 0.0];
                return (
                    match_janowski_mwc(&p, &ctxs[0], met, x),
                    match_janowski_mwc(&p, &ctxs[1], met, x),
                );
            }
        }
        let fold = self.config().cube_levels != CubeLevels::None && self.config().cube_fold;
        let opp_ctxs = [ctxs[0].flipped(), ctxs[1].flipped()];
        let p_exp = scratch.ply1_expand.get_or_insert_with(ExpandScratch::new);
        expand21_dedup(board, p_exp);
        eval_match_prob5_batch_safe(
            self.model(),
            &p_exp.unique_boards,
            &p_exp.feats196,
            self.bearoff_ref(),
            self.config().board_sanity,
            &mut scratch.eval,
            &mut scratch.ply1_match_raw,
            &mut scratch.ply1_match_probs5,
            &mut scratch.ply1_match_bo,
        );

        let mut sums = [0.0_f64; 2];
        for (r, &w) in DICE_WEIGHTS.iter().enumerate() {
            let replies = p_exp.roll_replies(r);
            for m in 0..2 {
                let mut best_v = f64::NEG_INFINITY;
                for &rep in replies {
                    let v = if rep.is_terminal() {
                        ctxs[m].terminal_win_mwc(rep.terminal_gr as i32, met)
                    } else {
                        let p = &scratch.ply1_match_probs5[rep.unique_idx as usize];
                        let opp_mwc = if fold {
                            match_janowski_mwc_folded(p, &opp_ctxs[m], met, x)
                        } else {
                            match_janowski_mwc(p, &opp_ctxs[m], met, x)
                        };
                        1.0 - opp_mwc
                    };
                    if v > best_v {
                        best_v = v;
                    }
                }
                sums[m] += w * best_v;
            }
        }
        (sums[0], sums[1])
    }

    fn eval_match_w_1ply_seq(
        &self,
        board: &BoardState,
        ctx: &MatchContext,
        scratch: &mut RolloutScratch,
    ) -> f64 {
        let met = self.met();
        let x = self.config().janowski_x;
        if let Some(bo) = self.bearoff_ref() {
            if let Some(p0) = bo.ts_win_prob(board) {
                return match_janowski_mwc(&[p0, 0.0, 0.0, 0.0, 0.0], ctx, met, x);
            }
        }
        let fold = self.config().cube_levels != CubeLevels::None && self.config().cube_fold;
        let opp_ctx = ctx.flipped();
        let p_exp = scratch.ply1_expand.get_or_insert_with(ExpandScratch::new);
        expand21_dedup(board, p_exp);
        eval_match_prob5_batch_safe(
            self.model(),
            &p_exp.unique_boards,
            &p_exp.feats196,
            self.bearoff_ref(),
            self.config().board_sanity,
            &mut scratch.eval,
            &mut scratch.ply1_match_raw,
            &mut scratch.ply1_match_probs5,
            &mut scratch.ply1_match_bo,
        );

        let mut sum = 0.0_f64;
        for (r, &w) in DICE_WEIGHTS.iter().enumerate() {
            let mut best_v = f64::NEG_INFINITY;
            for &rep in p_exp.roll_replies(r) {
                let v = if rep.is_terminal() {
                    ctx.terminal_win_mwc(rep.terminal_gr as i32, met)
                } else {
                    let p = &scratch.ply1_match_probs5[rep.unique_idx as usize];
                    let opp_mwc = if fold {
                        match_janowski_mwc_folded(p, &opp_ctx, met, x)
                    } else {
                        match_janowski_mwc(p, &opp_ctx, met, x)
                    };
                    1.0 - opp_mwc
                };
                if v > best_v {
                    best_v = v;
                }
            }
            sum += w * best_v;
        }
        sum
    }

    fn eval_match_v_1ply_seq(
        &self,
        board: &BoardState,
        ctx: &MatchContext,
        scratch: &mut RolloutScratch,
    ) -> f64 {
        let fold = self.config().cube_levels != CubeLevels::None && self.config().cube_fold;
        if fold && ctx.can_offer() {
            let (v_nd, v_dt) = self.eval_match_w_1ply_pair_seq(board, ctx, scratch);
            return fold_match_cube(v_nd, v_dt, ctx.drop_mwc(self.met()), true);
        }
        self.eval_match_w_1ply_seq(board, ctx, scratch)
    }

    fn pick_best_match_reply_1ply(
        &self,
        rolled_r: usize,
        ctx: &MatchContext,
        opp_ctx: &MatchContext,
        scratch: &mut RolloutScratch,
    ) -> ReplyRef {
        let met = self.met();
        let start = scratch.expand.roll_offsets[rolled_r];
        let end = scratch.expand.roll_offsets[rolled_r + 1];
        let mut best_v = f64::NEG_INFINITY;
        let mut best_rep = scratch.expand.replies[start];
        for idx in start..end {
            let rep = scratch.expand.replies[idx];
            let v = if rep.is_terminal() {
                ctx.terminal_win_mwc(rep.terminal_gr as i32, met)
            } else {
                let child = scratch.expand.unique_boards[rep.unique_idx as usize];
                1.0 - self.eval_match_v_1ply_seq(&child, opp_ctx, scratch)
            };
            if v > best_v {
                best_v = v;
                best_rep = rep;
            }
        }
        best_rep
    }

    fn pick_best_match_single_roll_1ply(
        &self,
        n: usize,
        ctx: &MatchContext,
        opp_ctx: &MatchContext,
        scratch: &mut RolloutScratch,
    ) -> usize {
        let met = self.met();
        let mut best_v = f64::NEG_INFINITY;
        let mut best_i = 0usize;
        for i in 0..n {
            let rep = scratch.expand.replies[i];
            let v = if rep.is_terminal() {
                ctx.terminal_win_mwc(rep.terminal_gr as i32, met)
            } else {
                let child = scratch.expand.plays[i].resulting_state;
                1.0 - self.eval_match_v_1ply_seq(&child, opp_ctx, scratch)
            };
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        best_i
    }
}
