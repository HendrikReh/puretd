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

use std::cell::UnsafeCell;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use puretd_nn::{
    flip_prob5_f64, neon::chunk_rows_for_dim, CubeContext, CubePerspective, EvalScratch, Model,
    BASE_FEATURES_196,
};
use puretd_sys::{
    bgc_jan_cubeless_equity, bgc_jan_equity, bgc_jan_equity_folded, get_legal_plays, BoardState,
    Play, NUM_FEATURES_196,
};
use rayon::prelude::*;

use crate::bearoff_api::{BearoffJanEval, BearoffLookup, BearoffScratch};
use crate::engine::Engine;
use crate::expand::{
    dice_index, encode_board_196, encode_board_ptr, expand21_dedup, push_encoded_board_196,
    ExpandScratch, ReplyRef, DICE_WEIGHTS,
};
use crate::leaves::{
    clamp_cubeful_leaf_board, eval_prob5_net_single, flip_scalar, jan_pick_better_mover,
    leaf_jan_batch, leaf_scalar_batch, prob5_postprocess_board, terminal_mover_value, JanBranch,
    JanLeaf, LeafScratch,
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

/// Target maximum active lanes in a sequential lockstep rollout micro-batch.
const MICRO_BATCH_MAX_LANES: usize = 16;

/// Reusable scratch buffers for lockstep micro-batched trials (`threads == 1`, `playout_plies == 0`).
#[derive(Default)]
struct MicroBatchScratch {
    /// All legal resulting boards across active lanes in the current non-VR ply.
    all_boards: Vec<BoardState>,
    /// Reply refs parallel to `all_boards` (`unique_idx` indexes into `non_term_boards`).
    replies: Vec<ReplyRef>,
    /// Non-terminal resulting boards across active lanes.
    non_term_boards: Vec<BoardState>,
    /// Contiguous feature rows (`196` or `200` stride) for coalesced NN forward.
    feats: Vec<f32>,
    /// Secondary contiguous feature buffer (used for 2nd perspective group in cubeful cube checks).
    feats_b: Vec<f32>,
    /// Raw NN output buffer for coalesced batches.
    raw_out: Vec<f32>,
    /// Evaluated scalar values parallel to `non_term_boards`.
    vals: Vec<f64>,
    /// Evaluated `Prob5Jan` leaves parallel to `non_term_boards`.
    jan_leaves: Vec<JanLeaf>,
    /// Evaluated `prob5` vectors parallel to `non_term_boards` (match play).
    probs5: Vec<[f64; 5]>,
    /// Per-NN-row original index into `non_term_boards` or lane index.
    nn_indices: Vec<usize>,
    /// Secondary lane index list (e.g. `Mine` perspective cube checks).
    nn_indices_b: Vec<usize>,
    /// Per-NN-row gammons-count flag for cubeful clamping.
    nn_gc: Vec<bool>,
    /// Per-NN-row Janowski branch metadata for `Prob5Jan` coalesced batches.
    nn_jan_branch: Vec<JanBranch>,
    /// Per-lane spans for non-VR move selection: `(lane_idx, rep_start, rep_end, route_bo)`.
    lane_spans: Vec<(usize, usize, usize, bool)>,
    /// Per-lane spans for non-VR match move selection: `(lane_idx, rep_start, rep_end)`.
    match_lane_spans: Vec<(usize, usize, usize)>,
    /// Per-non-terminal-board bearoff-handled flag.
    handled_bo: Vec<bool>,
}

/// Reusable per-worker scratch memory for rollout trials (zero heap allocations after warm-up).
struct RolloutScratch {
    eval: EvalScratch,
    bearoff: BearoffScratch,
    expand: ExpandScratch,
    leaves: LeafScratch,
    match_raw_out: Vec<f32>,
    match_compact_feats: Vec<f32>,
    match_compact_idx: Vec<usize>,
    match_probs5: Vec<[f64; 5]>,
    match_handled_by_bo: Vec<bool>,
    match_opp_mwc: Vec<f64>,
    mb: MicroBatchScratch,
    // Lazy secondary scratch used only when `playout_plies == 1`.
    ply1_expand: Option<ExpandScratch>,
    ply1_leaves: Option<LeafScratch>,
    ply1_match_raw: Vec<f32>,
    ply1_match_probs5: Vec<[f64; 5]>,
    ply1_match_bo: Vec<bool>,
}

/// Heavy per-worker rollout buffers (`EvalScratch` ~1 MB + `BearoffScratch` ~608 KB +
/// `ExpandScratch` ~608 KB + `LeafScratch` ~160 KB) pooled across rollout calls so repeated
/// rollouts do zero large allocs (`EvalScratch::ensure` resizes only if a wider model appears).
struct HeavyRolloutBuffers {
    eval: EvalScratch,
    bearoff: BearoffScratch,
    expand: ExpandScratch,
    leaves: LeafScratch,
    match_raw_out: Vec<f32>,
    match_compact_feats: Vec<f32>,
    match_compact_idx: Vec<usize>,
    match_probs5: Vec<[f64; 5]>,
    match_handled_by_bo: Vec<bool>,
    match_opp_mwc: Vec<f64>,
    mb: MicroBatchScratch,
    ply1_expand: Option<ExpandScratch>,
    ply1_leaves: Option<LeafScratch>,
    ply1_match_raw: Vec<f32>,
    ply1_match_probs5: Vec<[f64; 5]>,
    ply1_match_bo: Vec<bool>,
}

impl HeavyRolloutBuffers {
    fn new(model: &Model, need_ply1: bool) -> Self {
        Self {
            eval: EvalScratch::new(model),
            bearoff: BearoffScratch::new(),
            expand: ExpandScratch::new(),
            leaves: LeafScratch::new(),
            match_raw_out: Vec::with_capacity(1024 * 5),
            match_compact_feats: Vec::new(),
            match_compact_idx: Vec::new(),
            match_probs5: Vec::with_capacity(1024),
            match_handled_by_bo: Vec::with_capacity(1024),
            match_opp_mwc: Vec::with_capacity(1024),
            mb: MicroBatchScratch::default(),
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
        let max_dim = model.max_padded_dim();
        let chunk_rows = chunk_rows_for_dim(max_dim);
        let mut pooled = Vec::with_capacity(count);
        if let Ok(mut guard) = heavy_buffer_pool().lock() {
            while pooled.len() < count {
                if let Some(mut buf) = guard.pop() {
                    buf.eval.ensure(max_dim, chunk_rows);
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
            pooled.push(HeavyRolloutBuffers::new(model, need_ply1));
        }
        let scratches = pooled
            .into_iter()
            .map(|b| RolloutScratch {
                eval: b.eval,
                bearoff: b.bearoff,
                expand: b.expand,
                leaves: b.leaves,
                match_raw_out: b.match_raw_out,
                match_compact_feats: b.match_compact_feats,
                match_compact_idx: b.match_compact_idx,
                match_probs5: b.match_probs5,
                match_handled_by_bo: b.match_handled_by_bo,
                match_opp_mwc: b.match_opp_mwc,
                mb: b.mb,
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
                    eval: s.eval,
                    bearoff: s.bearoff,
                    expand: s.expand,
                    leaves: s.leaves,
                    match_raw_out: s.match_raw_out,
                    match_compact_feats: s.match_compact_feats,
                    match_compact_idx: s.match_compact_idx,
                    match_probs5: s.match_probs5,
                    match_handled_by_bo: s.match_handled_by_bo,
                    match_opp_mwc: s.match_opp_mwc,
                    mb: s.mb,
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

/// Reusable RAII rollout worker scratch checked out from the process-wide pool.
pub struct RolloutWorkerScratch {
    guard: RolloutScratchGuard,
}

impl RolloutWorkerScratch {
    #[inline]
    fn as_mut(&mut self) -> &mut RolloutScratch {
        &mut self.guard.scratches[0]
    }
}

/// Precomputed rollout plan (opening caches + specs) enabling fine-grained trial-level
/// scheduling (e.g. `label_bank.rs` tail trial splitting) with strict 0-ULP parity to
/// `Engine::rollout_position` / `Engine::rollout_cube`.
pub struct MoneyRolloutPlan {
    root_player: i32,
    specs: Vec<MoneyBranchSpec>,
    caches: Vec<BranchOpeningCache>,
    config: RolloutConfig,
}

impl MoneyRolloutPlan {
    /// Number of branches (`1` for position rollout, `1` or `2` for cube rollout).
    #[inline]
    pub fn num_branches(&self) -> usize {
        self.specs.len()
    }

    /// Evaluate trials `trial_start..trial_end` across all branches into `out`
    /// (`out.len() == (trial_end - trial_start) as usize * self.num_branches()`, row-major
    /// `[t_offset * n_branches + branch_idx]`), using lockstep micro-batching when `playout_plies == 0`.
    pub fn eval_trial_range(
        &self,
        engine: &Engine,
        trial_start: u32,
        trial_end: u32,
        cancel: &CancelToken,
        scratch: &mut RolloutWorkerScratch,
        out: &mut [TrialOutcome],
    ) -> Result<(), SearchError> {
        let n_trials = (trial_end - trial_start) as usize;
        let n_cands = self.specs.len();
        debug_assert_eq!(out.len(), n_trials * n_cands);
        if n_trials == 0 || n_cands == 0 {
            return Ok(());
        }
        let sc = scratch.as_mut();
        if self.config.playout_plies == 0 && n_trials * n_cands >= 2 {
            let trials_per_mb = (MICRO_BATCH_MAX_LANES / n_cands).clamp(1, MICRO_BATCH_MAX_LANES);
            let mut off = 0usize;
            while off < n_trials {
                let take = trials_per_mb.min(n_trials - off);
                let t0 = trial_start + off as u32;
                let t1 = t0 + take as u32;
                let dst = &mut out[off * n_cands..(off + take) * n_cands];
                engine.play_money_microbatch(
                    self.root_player,
                    &self.specs,
                    &self.caches,
                    t0,
                    t1,
                    &self.config,
                    cancel,
                    sc,
                    dst,
                )?;
                off += take;
            }
            Ok(())
        } else {
            for off in 0..n_trials {
                let t_idx = trial_start + off as u32;
                for c_idx in 0..n_cands {
                    out[off * n_cands + c_idx] = engine.play_money_trial(
                        self.root_player,
                        &self.specs[c_idx],
                        &self.caches[c_idx],
                        t_idx,
                        &self.config,
                        cancel,
                        sc,
                    )?;
                }
            }
            Ok(())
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
            push_encoded_board_196(&rs, &mut expand.feats196);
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
        if let Some((p, _)) = bo.exact_prob5_with_ts(board) {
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
    compact_feats: &mut Vec<f32>,
    compact_idx: &mut Vec<usize>,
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

    let mut n_nn = n;
    if let Some(bo) = bearoff {
        handled_by_bo.resize(n, false);
        n_nn = 0;
        for (i, b) in boards.iter().enumerate() {
            if let Some((p, _)) = bo.exact_prob5_with_ts(b) {
                probs_out[i] = p;
                handled_by_bo[i] = true;
            } else {
                n_nn += 1;
            }
        }
    }

    if n_nn == 0 {
        return;
    }

    if n_nn == n {
        raw_out.resize(n * 5, 0.0);
        model.forward_batch(feats196, BASE_FEATURES_196, n, raw_out, eval_scratch);

        for i in 0..n {
            let base = i * 5;
            let raw = [
                raw_out[base],
                raw_out[base + 1],
                raw_out[base + 2],
                raw_out[base + 3],
                raw_out[base + 4],
            ];
            let sanity = board_sanity.then_some(&boards[i]);
            let (clamped, _) = prob5_postprocess_board(raw, sanity);
            probs_out[i] = [
                clamped[0] as f64,
                clamped[1] as f64,
                clamped[2] as f64,
                clamped[3] as f64,
                clamped[4] as f64,
            ];
        }
    } else {
        compact_feats.clear();
        compact_idx.clear();
        compact_feats.reserve(n_nn * BASE_FEATURES_196);
        compact_idx.reserve(n_nn);
        for i in 0..n {
            if !handled_by_bo[i] {
                compact_feats
                    .extend_from_slice(&feats196[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196]);
                compact_idx.push(i);
            }
        }
        raw_out.resize(n_nn * 5, 0.0);
        model.forward_batch(compact_feats, BASE_FEATURES_196, n_nn, raw_out, eval_scratch);

        for (ci, &orig_i) in compact_idx.iter().enumerate() {
            let base = ci * 5;
            let raw = [
                raw_out[base],
                raw_out[base + 1],
                raw_out[base + 2],
                raw_out[base + 3],
                raw_out[base + 4],
            ];
            let sanity = board_sanity.then_some(&boards[orig_i]);
            let (clamped, _) = prob5_postprocess_board(raw, sanity);
            probs_out[orig_i] = [
                clamped[0] as f64,
                clamped[1] as f64,
                clamped[2] as f64,
                clamped[3] as f64,
                clamped[4] as f64,
            ];
        }
    }
}

/// Cached pre-roll cube decision for ply 0 or ply 1.
#[derive(Clone, Copy)]
enum PreCubeDecision {
    NoDouble,
    DoubleDrop,
    DoubleTake,
}

/// Cached chosen outcome for one of the 21 unordered rolls at ply 0 or ply 1.
#[derive(Clone, Copy, PartialEq, Eq)]
enum PlyOutcome {
    Terminal { gr: u8 },
    NextBoard(BoardState),
}

/// Precomputed, immutable 21-roll VR table for a fixed `(board, cube/ctx)` state.
///
/// Computed once before the trial loop and shared read-only across all worker threads,
/// guaranteeing 0-ULP bit-identity with per-trial `expand21_dedup` + batch evaluation.
struct PlyVrEntry {
    v_roll: [f64; 21],
    v_expected: f64,
    chosen: [PlyOutcome; 21],
}

/// Precomputed opening tables (ply 0 + up to 21 ply-1 states) for one rollout branch.
#[derive(Clone)]
struct BranchOpeningCache {
    ply0_cube: Option<PreCubeDecision>,
    ply0_vr: Option<Arc<PlyVrEntry>>,
    ply1_cube: [Option<PreCubeDecision>; 21],
    ply1_vr: [Option<Arc<PlyVrEntry>>; 21],
}

impl BranchOpeningCache {
    fn empty() -> Self {
        Self {
            ply0_cube: None,
            ply0_vr: None,
            ply1_cube: [None; 21],
            ply1_vr: std::array::from_fn(|_| None),
        }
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

    /// Check out a pooled reusable [`RolloutWorkerScratch`] for custom trial-level orchestration.
    pub fn checkout_rollout_scratch(&self, need_ply1: bool) -> RolloutWorkerScratch {
        RolloutWorkerScratch {
            guard: RolloutScratchGuard::checkout(self.model(), 1, need_ply1),
        }
    }

    /// Prepare a reusable [`MoneyRolloutPlan`] for a single money/DMP position (precomputing
    /// opening caches once) so callers such as `label_bank.rs` can split trials across workers.
    pub fn prepare_money_position_rollout(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        pre_cube: bool,
        config: &RolloutConfig,
        cancel: &CancelToken,
    ) -> Result<MoneyRolloutPlan, SearchError> {
        config.validate()?;
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }
        let cube = self.validate_money_cube(cube)?;
        let specs = vec![MoneyBranchSpec {
            board: *board,
            cube,
            cube_mult: 1.0,
            pre_cube_at_start: pre_cube,
        }];
        let caches = self.build_money_opening_caches(&specs, config, cancel)?;
        Ok(MoneyRolloutPlan {
            root_player: board.turn,
            specs,
            caches,
            config: *config,
        })
    }

    /// Prepare a reusable [`MoneyRolloutPlan`] for a money-game cube rollout (`NoDouble` vs
    /// `DoubleTake`) so callers such as `label_bank.rs` can split trials across workers.
    pub fn prepare_money_cube_rollout(
        &self,
        board: &BoardState,
        cube: CubeState,
        config: &RolloutConfig,
        cancel: &CancelToken,
    ) -> Result<MoneyRolloutPlan, SearchError> {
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
        let can_offer = cube.can_offer(root_player);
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
        let caches = self.build_money_opening_caches(&specs, config, cancel)?;
        Ok(MoneyRolloutPlan {
            root_player,
            specs,
            caches,
            config: *config,
        })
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
        let caches = self.build_money_opening_caches(specs, config, cancel)?;
        let use_parallel = config.threads.max(1) > 1 && rayon::current_thread_index().is_none();
        if !use_parallel
            && config.playout_plies == 0
            && config.trials > 0
            && !specs.is_empty()
            && (config.trials as usize) * specs.len() >= 2
        {
            return self.run_money_branches_microbatched(
                root_player,
                specs,
                &caches,
                config,
                cancel,
                on_batch,
            );
        }
        self.run_branches_generic(
            specs.len(),
            config,
            cancel,
            on_batch,
            |trial_idx, cand_idx, scratch| {
                self.play_money_trial(
                    root_player,
                    &specs[cand_idx],
                    &caches[cand_idx],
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
        let caches = self.build_match_opening_caches(specs, config, cancel)?;
        let use_parallel = config.threads.max(1) > 1 && rayon::current_thread_index().is_none();
        if !use_parallel
            && config.playout_plies == 0
            && config.trials > 0
            && !specs.is_empty()
            && (config.trials as usize) * specs.len() >= 2
        {
            return self.run_match_branches_microbatched(
                root_player,
                specs,
                &caches,
                config,
                cancel,
                on_batch,
            );
        }
        self.run_branches_generic(
            specs.len(),
            config,
            cancel,
            on_batch,
            |trial_idx, cand_idx, scratch| {
                self.play_match_trial(
                    root_player,
                    &specs[cand_idx],
                    &caches[cand_idx],
                    trial_idx,
                    config,
                    cancel,
                    scratch,
                )
            },
        )
    }

    // ── Precomputed Ply-0 & Ply-1 Opening VR Caches ──────────────────

    fn build_money_ply_vr_entry(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        playout_plies: u8,
        scratch: &mut RolloutScratch,
    ) -> PlyVrEntry {
        let gc = cube.is_none_or(|c| c.gammons_count());
        expand21_dedup(board, &mut scratch.expand);
        self.eval_money_expand_batch(board, cube, scratch);

        let mut v_roll = [0.0_f64; 21];
        let mut chosen = [PlyOutcome::Terminal { gr: 1 }; 21];

        for r in 0..21 {
            let (best_v, best_rep, is_pass) = if scratch.expand.roll_is_pass[r] {
                let pass_u = scratch
                    .expand
                    .forced_pass_unique_idx
                    .expect("forced pass must record unique_idx");
                let mover_v = self.money_reply_value(pass_u as usize, scratch);
                (mover_v, ReplyRef::non_terminal(pass_u), true)
            } else {
                let replies = scratch.expand.roll_replies(r);
                let (bv, br) = self.pick_best_money_reply(replies, gc, scratch);
                (bv, br, false)
            };
            v_roll[r] = best_v;

            let chosen_rep = if playout_plies == 1 && !is_pass {
                let n_rep = scratch.expand.roll_replies(r).len();
                if n_rep > 1 {
                    self.pick_best_money_reply_1ply(r, cube, gc, scratch)
                } else {
                    best_rep
                }
            } else {
                best_rep
            };

            chosen[r] = if chosen_rep.is_terminal() {
                PlyOutcome::Terminal {
                    gr: chosen_rep.terminal_gr,
                }
            } else {
                PlyOutcome::NextBoard(scratch.expand.unique_boards[chosen_rep.unique_idx as usize])
            };
        }

        // Fixed 0..21 f64 accumulation order for bit-exact VR expectation.
        let mut v_expected = 0.0_f64;
        for r in 0..21 {
            v_expected += DICE_WEIGHTS[r] * v_roll[r];
        }

        PlyVrEntry {
            v_roll,
            v_expected,
            chosen,
        }
    }

    /// Share ply-0 `expand21_dedup` + a single 2-context batch evaluation across `NoDouble`
    /// and `DoubleTake` in `rollout_cube` (strictly 0-ULP bit-identical to separate evals).
    fn build_shared_money_cube_ply0_vr(
        &self,
        board: &BoardState,
        c0: CubeState,
        c1: CubeState,
        playout_plies: u8,
        scratch: &mut RolloutScratch,
    ) -> (Arc<PlyVrEntry>, Arc<PlyVrEntry>) {
        let mode = self.mode();
        let cfg = self.config();
        let cubes = [c0, c1];
        expand21_dedup(board, &mut scratch.expand);

        if !scratch.expand.unique_boards.is_empty() {
            match mode {
                EngineMode::Prob5Jan => {
                    let leaf_player = 1 - board.turn;
                    let branches = [
                        JanBranch::from_cube(c0, leaf_player),
                        JanBranch::from_cube(c1, leaf_player),
                    ];
                    leaf_jan_batch(
                        self.model(),
                        &scratch.expand.unique_boards,
                        &scratch.expand.feats196,
                        &branches,
                        cfg.cube_fold,
                        cfg.cube_fold,
                        self.bearoff_ref(),
                        cfg,
                        &mut scratch.eval,
                        &mut scratch.bearoff,
                        &mut scratch.leaves,
                    );
                }
                EngineMode::Cubeful => {
                    let route_bo = self
                        .bearoff_ref()
                        .is_some_and(|bo| bo.may_reach(board, 1, cfg.bearoff_hazard));
                    leaf_scalar_batch(
                        self.model(),
                        mode,
                        &scratch.expand.unique_boards,
                        &scratch.expand.feats196,
                        &cubes,
                        true,
                        self.bearoff_ref(),
                        route_bo,
                        cfg,
                        &mut scratch.eval,
                        &mut scratch.bearoff,
                        &mut scratch.leaves,
                    );
                }
                _ => unreachable!("shared cube ply-0 requires cubeful mode"),
            }
        }

        let mut entries: Vec<Arc<PlyVrEntry>> = Vec::with_capacity(2);
        for (m, &cube_m) in cubes.iter().enumerate() {
            let gc = cube_m.gammons_count();
            let mut v_roll = [0.0_f64; 21];
            let mut chosen = [PlyOutcome::Terminal { gr: 1 }; 21];

            for r in 0..21 {
                let (best_v, best_rep, is_pass) = if scratch.expand.roll_is_pass[r] {
                    let pass_u = scratch
                        .expand
                        .forced_pass_unique_idx
                        .expect("forced pass must record unique_idx");
                    let mover_v = if mode == EngineMode::Prob5Jan {
                        -scratch.leaves.jan_leaves[pass_u as usize].v[m]
                    } else {
                        flip_scalar(mode, scratch.leaves.vals[pass_u as usize * 2 + m])
                    };
                    (mover_v, ReplyRef::non_terminal(pass_u), true)
                } else {
                    let replies = scratch.expand.roll_replies(r);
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
                                (-lf.v[m], -lf.sec)
                            };
                            if jan_pick_better_mover(v, sec, have, &mut bv, &mut bs) {
                                best_v = v;
                                best_rep = rep;
                                have = true;
                            }
                        }
                        (best_v, best_rep, false)
                    } else {
                        let mut best_v = f64::NEG_INFINITY;
                        let mut best_rep = replies[0];
                        for &rep in replies {
                            let v = if rep.is_terminal() {
                                terminal_mover_value(mode, rep.terminal_gr as i32, gc)
                            } else {
                                flip_scalar(
                                    mode,
                                    scratch.leaves.vals[rep.unique_idx as usize * 2 + m],
                                )
                            };
                            if v > best_v {
                                best_v = v;
                                best_rep = rep;
                            }
                        }
                        (best_v, best_rep, false)
                    }
                };
                v_roll[r] = best_v;

                let chosen_rep = if playout_plies == 1 && !is_pass {
                    let n_rep = scratch.expand.roll_replies(r).len();
                    if n_rep > 1 {
                        self.pick_best_money_reply_1ply(r, Some(cube_m), gc, scratch)
                    } else {
                        best_rep
                    }
                } else {
                    best_rep
                };

                chosen[r] = if chosen_rep.is_terminal() {
                    PlyOutcome::Terminal {
                        gr: chosen_rep.terminal_gr,
                    }
                } else {
                    PlyOutcome::NextBoard(
                        scratch.expand.unique_boards[chosen_rep.unique_idx as usize],
                    )
                };
            }

            let mut v_expected = 0.0_f64;
            for r in 0..21 {
                v_expected += DICE_WEIGHTS[r] * v_roll[r];
            }
            entries.push(Arc::new(PlyVrEntry {
                v_roll,
                v_expected,
                chosen,
            }));
        }
        let e1 = entries.pop().unwrap();
        let e0 = entries.pop().unwrap();
        (e0, e1)
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_money_ply1_cache(
        &self,
        entry0: &PlyVrEntry,
        cube0: Option<CubeState>,
        fold_enabled: bool,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
        cache: &mut BranchOpeningCache,
    ) -> Result<(), SearchError> {
        if config.truncate_plies.is_some_and(|lim| lim <= 1) {
            return Ok(());
        }
        let mut seen: Vec<(
            BoardState,
            Option<PreCubeDecision>,
            Option<Arc<PlyVrEntry>>,
        )> = Vec::with_capacity(21);

        for r0 in 0..21 {
            if cancel.is_cancelled() {
                return Err(SearchError::Cancelled);
            }
            let PlyOutcome::NextBoard(board1) = entry0.chosen[r0] else {
                continue;
            };
            if let Some((_, dec1, vr1)) = seen.iter().find(|(b, _, _)| *b == board1) {
                cache.ply1_cube[r0] = *dec1;
                cache.ply1_vr[r0] = vr1.clone();
                continue;
            }

            if !config.disable_playout_bearoff {
                if let Some(bo) = self.bearoff_ref() {
                    if self
                        .try_money_playout_bearoff(
                            &board1,
                            cube0,
                            fold_enabled,
                            bo,
                            &mut scratch.bearoff,
                        )
                        .is_some()
                    {
                        seen.push((board1, None, None));
                        continue;
                    }
                }
            }

            let mut dec1 = None;
            let mut cube1 = cube0;
            let mut dropped = false;
            if fold_enabled {
                if let Some(c) = cube0 {
                    if c.can_offer(board1.turn) && c.value < MAX_ROLLOUT_MONEY_CUBE {
                        let persp = c.persp_for(board1.turn);
                        let (v_nd, v_dt) =
                            self.eval_money_cube_pair(&board1, c, config.playout_plies, scratch);
                        let (offer, take) = money_cube_decision(v_nd, v_dt, persp, c.jacoby);
                        if offer {
                            if !take {
                                dec1 = Some(PreCubeDecision::DoubleDrop);
                                dropped = true;
                            } else {
                                dec1 = Some(PreCubeDecision::DoubleTake);
                                cube1 = Some(c.after_take(board1.turn));
                            }
                        } else {
                            dec1 = Some(PreCubeDecision::NoDouble);
                        }
                    }
                }
            }

            let vr1 = if dropped {
                None
            } else {
                Some(Arc::new(self.build_money_ply_vr_entry(
                    &board1,
                    cube1,
                    config.playout_plies,
                    scratch,
                )))
            };
            cache.ply1_cube[r0] = dec1;
            cache.ply1_vr[r0] = vr1.clone();
            seen.push((board1, dec1, vr1));
        }
        Ok(())
    }

    /// Share ply-1 `expand21_dedup` + 2-context eval across `NoDouble` (`e0`, `cube0`) and
    /// `DoubleTake` (`e1`, `cube1`) in `rollout_cube` whenever `e0.chosen[r0] == e1.chosen[r0]`.
    #[allow(clippy::too_many_arguments)]
    fn populate_shared_money_cube_ply1_caches(
        &self,
        e0: &PlyVrEntry,
        cube0: CubeState,
        e1: &PlyVrEntry,
        cube1: CubeState,
        fold_enabled: bool,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
        cache0: &mut BranchOpeningCache,
        cache1: &mut BranchOpeningCache,
    ) -> Result<(), SearchError> {
        if config.truncate_plies.is_some_and(|lim| lim <= 1) {
            return Ok(());
        }
        let mut seen0: Vec<(
            BoardState,
            Option<PreCubeDecision>,
            Option<Arc<PlyVrEntry>>,
        )> = Vec::with_capacity(21);
        let mut seen1: Vec<(
            BoardState,
            Option<PreCubeDecision>,
            Option<Arc<PlyVrEntry>>,
        )> = Vec::with_capacity(21);

        let resolve_pre_cube =
            |board1: &BoardState,
             c: CubeState,
             scratch: &mut RolloutScratch|
             -> (Option<PreCubeDecision>, CubeState, bool) {
                if fold_enabled && c.can_offer(board1.turn) && c.value < MAX_ROLLOUT_MONEY_CUBE {
                    let persp = c.persp_for(board1.turn);
                    let (v_nd, v_dt) =
                        self.eval_money_cube_pair(board1, c, config.playout_plies, scratch);
                    let (offer, take) = money_cube_decision(v_nd, v_dt, persp, c.jacoby);
                    if offer {
                        if !take {
                            return (Some(PreCubeDecision::DoubleDrop), c, true);
                        }
                        return (
                            Some(PreCubeDecision::DoubleTake),
                            c.after_take(board1.turn),
                            false,
                        );
                    }
                    return (Some(PreCubeDecision::NoDouble), c, false);
                }
                (None, c, false)
            };

        for r0 in 0..21 {
            if cancel.is_cancelled() {
                return Err(SearchError::Cancelled);
            }
            // Fast shared path when both branches chose the exact same ply-0 board.
            if let (PlyOutcome::NextBoard(b0), PlyOutcome::NextBoard(b1)) =
                (e0.chosen[r0], e1.chosen[r0])
            {
                if b0 == b1 {
                    let hit0 = seen0.iter().find(|(b, _, _)| *b == b0).cloned();
                    let hit1 = seen1.iter().find(|(b, _, _)| *b == b1).cloned();
                    if let (Some((_, d0, v0)), Some((_, d1, v1))) = (hit0, hit1) {
                        cache0.ply1_cube[r0] = d0;
                        cache0.ply1_vr[r0] = v0;
                        cache1.ply1_cube[r0] = d1;
                        cache1.ply1_vr[r0] = v1;
                        continue;
                    }
                    if !config.disable_playout_bearoff {
                        if let Some(bo) = self.bearoff_ref() {
                            if self
                                .try_money_playout_bearoff(
                                    &b0,
                                    Some(cube0),
                                    fold_enabled,
                                    bo,
                                    &mut scratch.bearoff,
                                )
                                .is_some()
                            {
                                seen0.push((b0, None, None));
                                seen1.push((b0, None, None));
                                continue;
                            }
                        }
                    }

                    let (dec0, c0_after, drop0) = resolve_pre_cube(&b0, cube0, scratch);
                    let (dec1, c1_after, drop1) = resolve_pre_cube(&b0, cube1, scratch);
                    let (vr0, vr1) = match (drop0, drop1) {
                        (false, false) => {
                            let (v0, v1) = self.build_shared_money_cube_ply0_vr(
                                &b0,
                                c0_after,
                                c1_after,
                                config.playout_plies,
                                scratch,
                            );
                            (Some(v0), Some(v1))
                        }
                        (false, true) => (
                            Some(Arc::new(self.build_money_ply_vr_entry(
                                &b0,
                                Some(c0_after),
                                config.playout_plies,
                                scratch,
                            ))),
                            None,
                        ),
                        (true, false) => (
                            None,
                            Some(Arc::new(self.build_money_ply_vr_entry(
                                &b0,
                                Some(c1_after),
                                config.playout_plies,
                                scratch,
                            ))),
                        ),
                        (true, true) => (None, None),
                    };

                    cache0.ply1_cube[r0] = dec0;
                    cache0.ply1_vr[r0] = vr0.clone();
                    cache1.ply1_cube[r0] = dec1;
                    cache1.ply1_vr[r0] = vr1.clone();
                    seen0.push((b0, dec0, vr0));
                    seen1.push((b0, dec1, vr1));
                    continue;
                }
            }

            // Divergent ply-0 moves (or terminal): evaluate each branch independently.
            if let PlyOutcome::NextBoard(board1) = e0.chosen[r0] {
                if let Some((_, d, v)) = seen0.iter().find(|(b, _, _)| *b == board1) {
                    cache0.ply1_cube[r0] = *d;
                    cache0.ply1_vr[r0] = v.clone();
                } else {
                    let bo_hit = !config.disable_playout_bearoff
                        && self.bearoff_ref().is_some_and(|bo| {
                            self.try_money_playout_bearoff(
                                &board1,
                                Some(cube0),
                                fold_enabled,
                                bo,
                                &mut scratch.bearoff,
                            )
                            .is_some()
                        });
                    if bo_hit {
                        seen0.push((board1, None, None));
                    } else {
                        let (dec, c_after, dropped) = resolve_pre_cube(&board1, cube0, scratch);
                        let vr = if dropped {
                            None
                        } else {
                            Some(Arc::new(self.build_money_ply_vr_entry(
                                &board1,
                                Some(c_after),
                                config.playout_plies,
                                scratch,
                            )))
                        };
                        cache0.ply1_cube[r0] = dec;
                        cache0.ply1_vr[r0] = vr.clone();
                        seen0.push((board1, dec, vr));
                    }
                }
            }

            if let PlyOutcome::NextBoard(board1) = e1.chosen[r0] {
                if let Some((_, d, v)) = seen1.iter().find(|(b, _, _)| *b == board1) {
                    cache1.ply1_cube[r0] = *d;
                    cache1.ply1_vr[r0] = v.clone();
                } else {
                    let bo_hit = !config.disable_playout_bearoff
                        && self.bearoff_ref().is_some_and(|bo| {
                            self.try_money_playout_bearoff(
                                &board1,
                                Some(cube1),
                                fold_enabled,
                                bo,
                                &mut scratch.bearoff,
                            )
                            .is_some()
                        });
                    if bo_hit {
                        seen1.push((board1, None, None));
                    } else {
                        let (dec, c_after, dropped) = resolve_pre_cube(&board1, cube1, scratch);
                        let vr = if dropped {
                            None
                        } else {
                            Some(Arc::new(self.build_money_ply_vr_entry(
                                &board1,
                                Some(c_after),
                                config.playout_plies,
                                scratch,
                            )))
                        };
                        cache1.ply1_cube[r0] = dec;
                        cache1.ply1_vr[r0] = vr.clone();
                        seen1.push((board1, dec, vr));
                    }
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_single_money_opening_cache(
        &self,
        spec: &MoneyBranchSpec,
        precompute_ply0_vr: bool,
        precompute_ply1_vr: bool,
        fold_enabled: bool,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
    ) -> Result<BranchOpeningCache, SearchError> {
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        let mut cache = BranchOpeningCache::empty();
        if spec.board.is_game_over() {
            return Ok(cache);
        }
        if !config.disable_playout_bearoff {
            if let Some(bo) = self.bearoff_ref() {
                if self
                    .try_money_playout_bearoff(
                        &spec.board,
                        spec.cube,
                        spec.pre_cube_at_start && fold_enabled,
                        bo,
                        &mut scratch.bearoff,
                    )
                    .is_some()
                {
                    return Ok(cache);
                }
            }
        }
        if config.truncate_plies == Some(0) {
            return Ok(cache);
        }

        let mut cube0 = spec.cube;
        if fold_enabled && spec.pre_cube_at_start {
            if let Some(c) = spec.cube {
                if c.can_offer(spec.board.turn) && c.value < MAX_ROLLOUT_MONEY_CUBE {
                    let persp = c.persp_for(spec.board.turn);
                    let (v_nd, v_dt) =
                        self.eval_money_cube_pair(&spec.board, c, config.playout_plies, scratch);
                    let (offer, take) = money_cube_decision(v_nd, v_dt, persp, c.jacoby);
                    if offer {
                        if !take {
                            cache.ply0_cube = Some(PreCubeDecision::DoubleDrop);
                            return Ok(cache);
                        }
                        cache.ply0_cube = Some(PreCubeDecision::DoubleTake);
                        cube0 = Some(c.after_take(spec.board.turn));
                    } else {
                        cache.ply0_cube = Some(PreCubeDecision::NoDouble);
                    }
                }
            }
        }

        if precompute_ply0_vr {
            let entry0 = Arc::new(self.build_money_ply_vr_entry(
                &spec.board,
                cube0,
                config.playout_plies,
                scratch,
            ));
            if precompute_ply1_vr {
                self.populate_money_ply1_cache(
                    &entry0,
                    cube0,
                    fold_enabled,
                    config,
                    cancel,
                    scratch,
                    &mut cache,
                )?;
            }
            cache.ply0_vr = Some(entry0);
        }
        Ok(cache)
    }

    fn build_money_opening_caches(
        &self,
        specs: &[MoneyBranchSpec],
        config: &RolloutConfig,
        cancel: &CancelToken,
    ) -> Result<Vec<BranchOpeningCache>, SearchError> {
        let n = specs.len();
        if n == 0 || config.trials < 2 {
            return Ok(vec![BranchOpeningCache::empty(); n]);
        }
        let mode = self.mode();
        let fold_enabled = mode.is_cubeful()
            && self.config().cube_levels != CubeLevels::None
            && (mode == EngineMode::Cubeful || self.config().cube_fold);
        let precompute_ply0_vr =
            config.vr_plies >= 1 && (config.playout_plies == 0 || config.trials >= 21);
        let precompute_ply1_vr = precompute_ply0_vr
            && config.vr_plies >= 2
            && ((config.playout_plies == 0 && config.trials >= 36) || config.trials >= 72);

        let need_any_cube_cache = fold_enabled && specs.iter().any(|s| s.pre_cube_at_start);
        if !precompute_ply0_vr && !need_any_cube_cache {
            return Ok(vec![BranchOpeningCache::empty(); n]);
        }

        let need_ply1_scratch = config.playout_plies == 1;

        // Fast shared path for `rollout_cube`: NoDouble & DoubleTake share the same ply-0 board.
        if precompute_ply0_vr
            && n == 2
            && mode.is_cubeful()
            && specs[0].board == specs[1].board
            && !specs[0].pre_cube_at_start
            && !specs[1].pre_cube_at_start
            && !specs[0].board.is_game_over()
            && config.truncate_plies != Some(0)
        {
            let mut guard = RolloutScratchGuard::checkout(self.model(), 1, need_ply1_scratch);
            let scratch = &mut guard.scratches[0];
            let bo_short = !config.disable_playout_bearoff
                && self.bearoff_ref().is_some_and(|bo| {
                    self.try_money_playout_bearoff(
                        &specs[0].board,
                        specs[0].cube,
                        false,
                        bo,
                        &mut scratch.bearoff,
                    )
                    .is_some()
                });
            if !bo_short {
                let (e0, e1) = self.build_shared_money_cube_ply0_vr(
                    &specs[0].board,
                    specs[0].cube.expect("cubeful cube0"),
                    specs[1].cube.expect("cubeful cube1"),
                    config.playout_plies,
                    scratch,
                );
                let mut c0 = BranchOpeningCache::empty();
                let mut c1 = BranchOpeningCache::empty();
                if precompute_ply1_vr {
                    self.populate_shared_money_cube_ply1_caches(
                        &e0,
                        specs[0].cube.expect("cubeful cube0"),
                        &e1,
                        specs[1].cube.expect("cubeful cube1"),
                        fold_enabled,
                        config,
                        cancel,
                        scratch,
                        &mut c0,
                        &mut c1,
                    )?;
                }
                c0.ply0_vr = Some(e0);
                c1.ply0_vr = Some(e1);
                return Ok(vec![c0, c1]);
            }
            return Ok(vec![BranchOpeningCache::empty(); 2]);
        }

        let requested_threads = config.threads.max(1);
        let use_parallel =
            requested_threads > 1 && n >= 2 && rayon::current_thread_index().is_none();

        if use_parallel {
            let pool = cached_all_core_pool(requested_threads)?;
            let n_workers = requested_threads.min(n);
            let mut guard =
                RolloutScratchGuard::checkout(self.model(), n_workers, need_ply1_scratch);
            let next_idx = AtomicUsize::new(0);
            let per_worker: Vec<Result<Vec<(usize, BranchOpeningCache)>, SearchError>> = pool
                .install(|| {
                    guard
                        .scratches
                        .par_iter_mut()
                        .map(|scratch| {
                            let mut local = Vec::new();
                            loop {
                                if cancel.is_cancelled() {
                                    return Err(SearchError::Cancelled);
                                }
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= n {
                                    break;
                                }
                                let c = self.build_single_money_opening_cache(
                                    &specs[idx],
                                    precompute_ply0_vr,
                                    precompute_ply1_vr,
                                    fold_enabled,
                                    config,
                                    cancel,
                                    scratch,
                                )?;
                                local.push((idx, c));
                            }
                            Ok(local)
                        })
                        .collect()
                });
            let mut out = vec![BranchOpeningCache::empty(); n];
            for res in per_worker {
                for (idx, c) in res? {
                    out[idx] = c;
                }
            }
            Ok(out)
        } else {
            let mut guard = RolloutScratchGuard::checkout(self.model(), 1, need_ply1_scratch);
            let scratch = &mut guard.scratches[0];
            let mut out = Vec::with_capacity(n);
            for spec in specs {
                out.push(self.build_single_money_opening_cache(
                    spec,
                    precompute_ply0_vr,
                    precompute_ply1_vr,
                    fold_enabled,
                    config,
                    cancel,
                    scratch,
                )?);
            }
            Ok(out)
        }
    }

    fn build_match_ply_vr_entry_from_probs(
        &self,
        ctx: &MatchContext,
        opp_ctx: &MatchContext,
        fold_enabled: bool,
        playout_plies: u8,
        scratch: &mut RolloutScratch,
    ) -> PlyVrEntry {
        let met = self.met();
        let x = self.config().janowski_x;
        let n_unique = scratch.expand.unique_boards.len();
        scratch.match_opp_mwc.clear();
        scratch.match_opp_mwc.reserve(n_unique);
        if fold_enabled {
            for p in &scratch.match_probs5[..n_unique] {
                scratch
                    .match_opp_mwc
                    .push(match_janowski_mwc_folded(p, opp_ctx, met, x));
            }
        } else {
            for p in &scratch.match_probs5[..n_unique] {
                scratch
                    .match_opp_mwc
                    .push(match_janowski_mwc(p, opp_ctx, met, x));
            }
        }

        let mut v_roll = [0.0_f64; 21];
        let mut chosen = [PlyOutcome::Terminal { gr: 1 }; 21];

        for r in 0..21 {
            let (best_v, best_rep, is_pass) = if scratch.expand.roll_is_pass[r] {
                let pass_u = scratch
                    .expand
                    .forced_pass_unique_idx
                    .expect("forced pass must record unique_idx");
                let mover_mwc = 1.0 - scratch.match_opp_mwc[pass_u as usize];
                (mover_mwc, ReplyRef::non_terminal(pass_u), true)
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
                (best_v, best_rep, false)
            };
            v_roll[r] = best_v;

            let chosen_rep = if playout_plies == 1 && !is_pass {
                let n_rep = scratch.expand.roll_replies(r).len();
                if n_rep > 1 {
                    self.pick_best_match_reply_1ply(r, ctx, opp_ctx, scratch)
                } else {
                    best_rep
                }
            } else {
                best_rep
            };

            chosen[r] = if chosen_rep.is_terminal() {
                PlyOutcome::Terminal {
                    gr: chosen_rep.terminal_gr,
                }
            } else {
                PlyOutcome::NextBoard(scratch.expand.unique_boards[chosen_rep.unique_idx as usize])
            };
        }

        let mut v_expected = 0.0_f64;
        for r in 0..21 {
            v_expected += DICE_WEIGHTS[r] * v_roll[r];
        }

        PlyVrEntry {
            v_roll,
            v_expected,
            chosen,
        }
    }

    fn build_match_ply_vr_entry(
        &self,
        board: &BoardState,
        ctx: &MatchContext,
        fold_enabled: bool,
        playout_plies: u8,
        scratch: &mut RolloutScratch,
    ) -> PlyVrEntry {
        let opp_ctx = ctx.flipped();
        expand21_dedup(board, &mut scratch.expand);
        if !scratch.expand.unique_boards.is_empty() {
            eval_match_prob5_batch_safe(
                self.model(),
                &scratch.expand.unique_boards,
                &scratch.expand.feats196,
                self.bearoff_ref(),
                self.config().board_sanity,
                &mut scratch.eval,
                &mut scratch.match_raw_out,
                &mut scratch.match_compact_feats,
                &mut scratch.match_compact_idx,
                &mut scratch.match_probs5,
                &mut scratch.match_handled_by_bo,
            );
        }
        self.build_match_ply_vr_entry_from_probs(ctx, &opp_ctx, fold_enabled, playout_plies, scratch)
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_match_ply1_cache(
        &self,
        entry0: &PlyVrEntry,
        ctx0: MatchContext,
        fold_enabled: bool,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
        cache: &mut BranchOpeningCache,
    ) -> Result<(), SearchError> {
        if config.truncate_plies.is_some_and(|lim| lim <= 1) {
            return Ok(());
        }
        let met = self.met();
        let x = self.config().janowski_x;
        let board_sanity = self.config().board_sanity;
        let ctx1_in = ctx0.flipped();
        let mut seen: Vec<(
            BoardState,
            Option<PreCubeDecision>,
            Option<Arc<PlyVrEntry>>,
        )> = Vec::with_capacity(21);

        for r0 in 0..21 {
            if cancel.is_cancelled() {
                return Err(SearchError::Cancelled);
            }
            let PlyOutcome::NextBoard(board1) = entry0.chosen[r0] else {
                continue;
            };
            if let Some((_, dec1, vr1)) = seen.iter().find(|(b, _, _)| *b == board1) {
                cache.ply1_cube[r0] = *dec1;
                cache.ply1_vr[r0] = vr1.clone();
                continue;
            }

            // Strictly match-safe: TIER_TS only, NEVER race_equity / TIER_HAZ.
            if !config.disable_playout_bearoff {
                if let Some(bo) = self.bearoff_ref() {
                    if bo.ts_win_prob(&board1).is_some() {
                        seen.push((board1, None, None));
                        continue;
                    }
                }
            }

            let mut dec1 = None;
            let mut ctx1 = ctx1_in;
            let mut dropped = false;
            if fold_enabled && ctx1_in.can_offer() {
                let (v_nd, v_dt) = if config.playout_plies == 1 {
                    self.eval_match_w_1ply_pair_seq(&board1, &ctx1_in, scratch)
                } else {
                    let p = eval_match_prob5_single_safe(
                        self.model(),
                        &board1,
                        self.bearoff_ref(),
                        board_sanity,
                        &mut scratch.eval,
                    );
                    (
                        match_janowski_mwc(&p, &ctx1_in, met, x),
                        match_janowski_mwc(&p, &ctx1_in.after_take(), met, x),
                    )
                };
                let v_dp = ctx1_in.drop_mwc(met);
                let (offer, take) = match_cube_decision(v_nd, v_dt, v_dp, true);
                if offer {
                    if !take {
                        dec1 = Some(PreCubeDecision::DoubleDrop);
                        dropped = true;
                    } else {
                        dec1 = Some(PreCubeDecision::DoubleTake);
                        ctx1 = ctx1_in.after_take();
                    }
                } else {
                    dec1 = Some(PreCubeDecision::NoDouble);
                }
            }

            let vr1 = if dropped {
                None
            } else {
                Some(Arc::new(self.build_match_ply_vr_entry(
                    &board1,
                    &ctx1,
                    fold_enabled,
                    config.playout_plies,
                    scratch,
                )))
            };
            cache.ply1_cube[r0] = dec1;
            cache.ply1_vr[r0] = vr1.clone();
            seen.push((board1, dec1, vr1));
        }
        Ok(())
    }

    /// Share ply-1 `expand21_dedup` + `eval_match_prob5_batch_safe` across `NoDouble` and
    /// `DoubleTake` in `rollout_match_cube` whenever `e0.chosen[r0] == e1.chosen[r0]`.
    #[allow(clippy::too_many_arguments)]
    fn populate_shared_match_cube_ply1_caches(
        &self,
        e0: &PlyVrEntry,
        ctx0: MatchContext,
        e1: &PlyVrEntry,
        ctx1: MatchContext,
        fold_enabled: bool,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
        cache0: &mut BranchOpeningCache,
        cache1: &mut BranchOpeningCache,
    ) -> Result<(), SearchError> {
        if config.truncate_plies.is_some_and(|lim| lim <= 1) {
            return Ok(());
        }
        let met = self.met();
        let x = self.config().janowski_x;
        let board_sanity = self.config().board_sanity;
        let ctx0_in = ctx0.flipped();
        let ctx1_in = ctx1.flipped();

        let mut seen0: Vec<(
            BoardState,
            Option<PreCubeDecision>,
            Option<Arc<PlyVrEntry>>,
        )> = Vec::with_capacity(21);
        let mut seen1: Vec<(
            BoardState,
            Option<PreCubeDecision>,
            Option<Arc<PlyVrEntry>>,
        )> = Vec::with_capacity(21);

        let resolve_match_cube =
            |board1: &BoardState,
             c_in: MatchContext,
             p_cached: Option<[f64; 5]>,
             scratch: &mut RolloutScratch|
             -> (Option<PreCubeDecision>, MatchContext, bool) {
                if fold_enabled && c_in.can_offer() {
                    let (v_nd, v_dt) = if config.playout_plies == 1 {
                        self.eval_match_w_1ply_pair_seq(board1, &c_in, scratch)
                    } else {
                        let p = p_cached.unwrap_or_else(|| {
                            eval_match_prob5_single_safe(
                                self.model(),
                                board1,
                                self.bearoff_ref(),
                                board_sanity,
                                &mut scratch.eval,
                            )
                        });
                        (
                            match_janowski_mwc(&p, &c_in, met, x),
                            match_janowski_mwc(&p, &c_in.after_take(), met, x),
                        )
                    };
                    let v_dp = c_in.drop_mwc(met);
                    let (offer, take) = match_cube_decision(v_nd, v_dt, v_dp, true);
                    if offer {
                        if !take {
                            return (Some(PreCubeDecision::DoubleDrop), c_in, true);
                        }
                        return (Some(PreCubeDecision::DoubleTake), c_in.after_take(), false);
                    }
                    return (Some(PreCubeDecision::NoDouble), c_in, false);
                }
                (None, c_in, false)
            };

        for r0 in 0..21 {
            if cancel.is_cancelled() {
                return Err(SearchError::Cancelled);
            }
            if let (PlyOutcome::NextBoard(b0), PlyOutcome::NextBoard(b1)) =
                (e0.chosen[r0], e1.chosen[r0])
            {
                if b0 == b1 {
                    let hit0 = seen0.iter().find(|(b, _, _)| *b == b0).cloned();
                    let hit1 = seen1.iter().find(|(b, _, _)| *b == b1).cloned();
                    if let (Some((_, d0, v0)), Some((_, d1, v1))) = (hit0, hit1) {
                        cache0.ply1_cube[r0] = d0;
                        cache0.ply1_vr[r0] = v0;
                        cache1.ply1_cube[r0] = d1;
                        cache1.ply1_vr[r0] = v1;
                        continue;
                    }
                    if !config.disable_playout_bearoff
                        && self
                            .bearoff_ref()
                            .is_some_and(|bo| bo.ts_win_prob(&b0).is_some())
                    {
                        seen0.push((b0, None, None));
                        seen1.push((b0, None, None));
                        continue;
                    }
                    let shared_p = if config.playout_plies == 0
                        && fold_enabled
                        && (ctx0_in.can_offer() || ctx1_in.can_offer())
                    {
                        Some(eval_match_prob5_single_safe(
                            self.model(),
                            &b0,
                            self.bearoff_ref(),
                            board_sanity,
                            &mut scratch.eval,
                        ))
                    } else {
                        None
                    };
                    let (dec0, c0_after, drop0) = resolve_match_cube(&b0, ctx0_in, shared_p, scratch);
                    let (dec1, c1_after, drop1) = resolve_match_cube(&b0, ctx1_in, shared_p, scratch);
                    let (vr0, vr1) = match (drop0, drop1) {
                        (false, false) => {
                            expand21_dedup(&b0, &mut scratch.expand);
                            if !scratch.expand.unique_boards.is_empty() {
                                eval_match_prob5_batch_safe(
                                    self.model(),
                                    &scratch.expand.unique_boards,
                                    &scratch.expand.feats196,
                                    self.bearoff_ref(),
                                    board_sanity,
                                    &mut scratch.eval,
                                    &mut scratch.match_raw_out,
                                    &mut scratch.match_compact_feats,
                                    &mut scratch.match_compact_idx,
                                    &mut scratch.match_probs5,
                                    &mut scratch.match_handled_by_bo,
                                );
                            }
                            let v0 = Arc::new(self.build_match_ply_vr_entry_from_probs(
                                &c0_after,
                                &c0_after.flipped(),
                                fold_enabled,
                                config.playout_plies,
                                scratch,
                            ));
                            let v1 = Arc::new(self.build_match_ply_vr_entry_from_probs(
                                &c1_after,
                                &c1_after.flipped(),
                                fold_enabled,
                                config.playout_plies,
                                scratch,
                            ));
                            (Some(v0), Some(v1))
                        }
                        (false, true) => (
                            Some(Arc::new(self.build_match_ply_vr_entry(
                                &b0,
                                &c0_after,
                                fold_enabled,
                                config.playout_plies,
                                scratch,
                            ))),
                            None,
                        ),
                        (true, false) => (
                            None,
                            Some(Arc::new(self.build_match_ply_vr_entry(
                                &b0,
                                &c1_after,
                                fold_enabled,
                                config.playout_plies,
                                scratch,
                            ))),
                        ),
                        (true, true) => (None, None),
                    };
                    cache0.ply1_cube[r0] = dec0;
                    cache0.ply1_vr[r0] = vr0.clone();
                    cache1.ply1_cube[r0] = dec1;
                    cache1.ply1_vr[r0] = vr1.clone();
                    seen0.push((b0, dec0, vr0));
                    seen1.push((b0, dec1, vr1));
                    continue;
                }
            }

            if let PlyOutcome::NextBoard(board1) = e0.chosen[r0] {
                if let Some((_, d, v)) = seen0.iter().find(|(b, _, _)| *b == board1) {
                    cache0.ply1_cube[r0] = *d;
                    cache0.ply1_vr[r0] = v.clone();
                } else if !config.disable_playout_bearoff
                    && self
                        .bearoff_ref()
                        .is_some_and(|bo| bo.ts_win_prob(&board1).is_some())
                {
                    seen0.push((board1, None, None));
                } else {
                    let (dec, c_after, dropped) = resolve_match_cube(&board1, ctx0_in, None, scratch);
                    let vr = if dropped {
                        None
                    } else {
                        Some(Arc::new(self.build_match_ply_vr_entry(
                            &board1,
                            &c_after,
                            fold_enabled,
                            config.playout_plies,
                            scratch,
                        )))
                    };
                    cache0.ply1_cube[r0] = dec;
                    cache0.ply1_vr[r0] = vr.clone();
                    seen0.push((board1, dec, vr));
                }
            }

            if let PlyOutcome::NextBoard(board1) = e1.chosen[r0] {
                if let Some((_, d, v)) = seen1.iter().find(|(b, _, _)| *b == board1) {
                    cache1.ply1_cube[r0] = *d;
                    cache1.ply1_vr[r0] = v.clone();
                } else if !config.disable_playout_bearoff
                    && self
                        .bearoff_ref()
                        .is_some_and(|bo| bo.ts_win_prob(&board1).is_some())
                {
                    seen1.push((board1, None, None));
                } else {
                    let (dec, c_after, dropped) = resolve_match_cube(&board1, ctx1_in, None, scratch);
                    let vr = if dropped {
                        None
                    } else {
                        Some(Arc::new(self.build_match_ply_vr_entry(
                            &board1,
                            &c_after,
                            fold_enabled,
                            config.playout_plies,
                            scratch,
                        )))
                    };
                    cache1.ply1_cube[r0] = dec;
                    cache1.ply1_vr[r0] = vr.clone();
                    seen1.push((board1, dec, vr));
                }
            }
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_single_match_opening_cache(
        &self,
        spec: &MatchBranchSpec,
        precompute_ply0_vr: bool,
        precompute_ply1_vr: bool,
        fold_enabled: bool,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
    ) -> Result<BranchOpeningCache, SearchError> {
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }
        let mut cache = BranchOpeningCache::empty();
        if spec.board.is_game_over() {
            return Ok(cache);
        }
        if !config.disable_playout_bearoff {
            if let Some(bo) = self.bearoff_ref() {
                if bo.ts_win_prob(&spec.board).is_some() {
                    return Ok(cache);
                }
            }
        }
        if config.truncate_plies == Some(0) {
            return Ok(cache);
        }

        let met = self.met();
        let x = self.config().janowski_x;
        let board_sanity = self.config().board_sanity;
        let mut ctx0 = spec.ctx;
        if fold_enabled && spec.pre_cube_at_start && spec.ctx.can_offer() {
            let (v_nd, v_dt) = if config.playout_plies == 1 {
                self.eval_match_w_1ply_pair_seq(&spec.board, &spec.ctx, scratch)
            } else {
                let p = eval_match_prob5_single_safe(
                    self.model(),
                    &spec.board,
                    self.bearoff_ref(),
                    board_sanity,
                    &mut scratch.eval,
                );
                (
                    match_janowski_mwc(&p, &spec.ctx, met, x),
                    match_janowski_mwc(&p, &spec.ctx.after_take(), met, x),
                )
            };
            let v_dp = spec.ctx.drop_mwc(met);
            let (offer, take) = match_cube_decision(v_nd, v_dt, v_dp, true);
            if offer {
                if !take {
                    cache.ply0_cube = Some(PreCubeDecision::DoubleDrop);
                    return Ok(cache);
                }
                cache.ply0_cube = Some(PreCubeDecision::DoubleTake);
                ctx0 = spec.ctx.after_take();
            } else {
                cache.ply0_cube = Some(PreCubeDecision::NoDouble);
            }
        }

        if precompute_ply0_vr {
            let entry0 = Arc::new(self.build_match_ply_vr_entry(
                &spec.board,
                &ctx0,
                fold_enabled,
                config.playout_plies,
                scratch,
            ));
            if precompute_ply1_vr {
                self.populate_match_ply1_cache(
                    &entry0,
                    ctx0,
                    fold_enabled,
                    config,
                    cancel,
                    scratch,
                    &mut cache,
                )?;
            }
            cache.ply0_vr = Some(entry0);
        }
        Ok(cache)
    }

    fn build_match_opening_caches(
        &self,
        specs: &[MatchBranchSpec],
        config: &RolloutConfig,
        cancel: &CancelToken,
    ) -> Result<Vec<BranchOpeningCache>, SearchError> {
        let n = specs.len();
        if n == 0 || config.trials < 2 {
            return Ok(vec![BranchOpeningCache::empty(); n]);
        }
        let fold_enabled = self.config().cube_levels != CubeLevels::None && self.config().cube_fold;
        let precompute_ply0_vr =
            config.vr_plies >= 1 && (config.playout_plies == 0 || config.trials >= 21);
        let precompute_ply1_vr = precompute_ply0_vr
            && config.vr_plies >= 2
            && ((config.playout_plies == 0 && config.trials >= 36) || config.trials >= 72);

        let need_any_cube_cache = fold_enabled && specs.iter().any(|s| s.pre_cube_at_start);
        if !precompute_ply0_vr && !need_any_cube_cache {
            return Ok(vec![BranchOpeningCache::empty(); n]);
        }

        let need_ply1_scratch = config.playout_plies == 1;

        // Shared ply-0 for `rollout_match_cube`: run expand21 + prob5 NN batch ONCE for both
        // `NoDouble` and `DoubleTake` (then map MWC for each context).
        if precompute_ply0_vr
            && n == 2
            && specs[0].board == specs[1].board
            && !specs[0].pre_cube_at_start
            && !specs[1].pre_cube_at_start
            && !specs[0].board.is_game_over()
            && config.truncate_plies != Some(0)
        {
            let bo_short = !config.disable_playout_bearoff
                && self
                    .bearoff_ref()
                    .is_some_and(|bo| bo.ts_win_prob(&specs[0].board).is_some());
            if !bo_short {
                let mut guard = RolloutScratchGuard::checkout(self.model(), 1, need_ply1_scratch);
                let scratch = &mut guard.scratches[0];
                expand21_dedup(&specs[0].board, &mut scratch.expand);
                if !scratch.expand.unique_boards.is_empty() {
                    eval_match_prob5_batch_safe(
                        self.model(),
                        &scratch.expand.unique_boards,
                        &scratch.expand.feats196,
                        self.bearoff_ref(),
                        self.config().board_sanity,
                        &mut scratch.eval,
                        &mut scratch.match_raw_out,
                        &mut scratch.match_compact_feats,
                        &mut scratch.match_compact_idx,
                        &mut scratch.match_probs5,
                        &mut scratch.match_handled_by_bo,
                    );
                }
                let e0 = Arc::new(self.build_match_ply_vr_entry_from_probs(
                    &specs[0].ctx,
                    &specs[0].ctx.flipped(),
                    fold_enabled,
                    config.playout_plies,
                    scratch,
                ));
                let e1 = Arc::new(self.build_match_ply_vr_entry_from_probs(
                    &specs[1].ctx,
                    &specs[1].ctx.flipped(),
                    fold_enabled,
                    config.playout_plies,
                    scratch,
                ));
                let mut c0 = BranchOpeningCache::empty();
                let mut c1 = BranchOpeningCache::empty();
                if precompute_ply1_vr {
                    self.populate_shared_match_cube_ply1_caches(
                        &e0,
                        specs[0].ctx,
                        &e1,
                        specs[1].ctx,
                        fold_enabled,
                        config,
                        cancel,
                        scratch,
                        &mut c0,
                        &mut c1,
                    )?;
                }
                c0.ply0_vr = Some(e0);
                c1.ply0_vr = Some(e1);
                return Ok(vec![c0, c1]);
            }
            return Ok(vec![BranchOpeningCache::empty(); 2]);
        }

        let requested_threads = config.threads.max(1);
        let use_parallel =
            requested_threads > 1 && n >= 2 && rayon::current_thread_index().is_none();

        if use_parallel {
            let pool = cached_all_core_pool(requested_threads)?;
            let n_workers = requested_threads.min(n);
            let mut guard =
                RolloutScratchGuard::checkout(self.model(), n_workers, need_ply1_scratch);
            let next_idx = AtomicUsize::new(0);
            let per_worker: Vec<Result<Vec<(usize, BranchOpeningCache)>, SearchError>> = pool
                .install(|| {
                    guard
                        .scratches
                        .par_iter_mut()
                        .map(|scratch| {
                            let mut local = Vec::new();
                            loop {
                                if cancel.is_cancelled() {
                                    return Err(SearchError::Cancelled);
                                }
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= n {
                                    break;
                                }
                                let c = self.build_single_match_opening_cache(
                                    &specs[idx],
                                    precompute_ply0_vr,
                                    precompute_ply1_vr,
                                    fold_enabled,
                                    config,
                                    cancel,
                                    scratch,
                                )?;
                                local.push((idx, c));
                            }
                            Ok(local)
                        })
                        .collect()
                });
            let mut out = vec![BranchOpeningCache::empty(); n];
            for res in per_worker {
                for (idx, c) in res? {
                    out[idx] = c;
                }
            }
            Ok(out)
        } else {
            let mut guard = RolloutScratchGuard::checkout(self.model(), 1, need_ply1_scratch);
            let scratch = &mut guard.scratches[0];
            let mut out = Vec::with_capacity(n);
            for spec in specs {
                out.push(self.build_single_match_opening_cache(
                    spec,
                    precompute_ply0_vr,
                    precompute_ply1_vr,
                    fold_enabled,
                    config,
                    cancel,
                    scratch,
                )?);
            }
            Ok(out)
        }
    }

    /// Execute trials continuously across all physical cores (or sequentially when `threads <= 1`)
    /// without inter-batch worker barriers, committing contiguous completed prefixes into
    /// `RolloutAccumulator` in strict ascending `trial_index` order on the calling thread for
    /// 0-ULP 1t == 14t bit-exactness and calling-thread `on_batch` delivery.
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
        struct OutcomeSlots {
            buf: Vec<UnsafeCell<TrialOutcome>>,
        }
        // SAFETY: Each index `0..total_tasks` is written at most once by the unique worker that
        // claims it via `next_item.fetch_add(1, Relaxed)`, and read by the calling thread only
        // after observing `trial_done[t_idx].load(Acquire) == n_cands`.
        unsafe impl Sync for OutcomeSlots {}
        impl OutcomeSlots {
            fn new(len: usize) -> Self {
                let mut buf = Vec::with_capacity(len);
                buf.resize_with(len, || UnsafeCell::new(TrialOutcome::default()));
                Self { buf }
            }
            #[inline]
            unsafe fn write(&self, idx: usize, val: TrialOutcome) {
                *self.buf[idx].get() = val;
            }
            #[inline]
            unsafe fn read(&self, idx: usize) -> TrialOutcome {
                *self.buf[idx].get()
            }
        }

        let mut acc = RolloutAccumulator::new(n_cands);
        let total_trials = config.trials as usize;
        if total_trials == 0 || n_cands == 0 {
            return Ok((0, false, acc.snapshot()));
        }
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }

        let need_ply1 = config.playout_plies == 1;
        let requested_threads = config.threads.max(1);
        let use_parallel = requested_threads > 1 && rayon::current_thread_index().is_none();

        let pool = if use_parallel {
            Some(cached_all_core_pool(requested_threads)?)
        } else {
            None
        };

        let total_tasks = total_trials * n_cands;
        let n_workers = if use_parallel {
            requested_threads.min(total_tasks).max(1)
        } else {
            1
        };

        // Check out pooled reusable per-worker scratches ONCE for the entire rollout.
        let mut scratch_guard = RolloutScratchGuard::checkout(self.model(), n_workers, need_ply1);
        let scratches = &mut scratch_guard.scratches;
        let mut trial_buf: Vec<TrialOutcome> = vec![TrialOutcome::default(); n_cands];
        let mut cancelled = false;

        if let Some(ref pool) = pool {
            let slots = OutcomeSlots::new(total_tasks);
            let trial_done: Vec<AtomicUsize> = (0..total_trials)
                .map(|_| AtomicUsize::new(0))
                .collect();
            let next_item = AtomicUsize::new(0);
            let aborted = AtomicBool::new(false);
            let active_workers = AtomicUsize::new(n_workers);
            let waiting_trial = AtomicUsize::new(0);
            let first_err: Mutex<Option<SearchError>> = Mutex::new(None);
            let caller_thread = std::thread::current();

            pool.in_place_scope(|s| {
                for scratch in scratches.iter_mut() {
                    let slots_ref = &slots;
                    let trial_done_ref = &trial_done;
                    let next_item_ref = &next_item;
                    let aborted_ref = &aborted;
                    let active_workers_ref = &active_workers;
                    let waiting_trial_ref = &waiting_trial;
                    let first_err_ref = &first_err;
                    let eval_ref = &eval_trial;
                    let caller = caller_thread.clone();

                    s.spawn(move |_| {
                        loop {
                            if aborted_ref.load(Ordering::Acquire) || cancel.is_cancelled() {
                                aborted_ref.store(true, Ordering::Release);
                                break;
                            }
                            let item = next_item_ref.fetch_add(1, Ordering::Relaxed);
                            if item >= total_tasks {
                                break;
                            }
                            let t_idx = item / n_cands;
                            let c_idx = item % n_cands;
                            match eval_ref(t_idx as u32, c_idx, scratch) {
                                Ok(out) => {
                                    // SAFETY: `item` is uniquely owned by this worker.
                                    unsafe {
                                        slots_ref.write(item, out);
                                    }
                                    let prev =
                                        trial_done_ref[t_idx].fetch_add(1, Ordering::SeqCst);
                                    if prev + 1 == n_cands
                                        && t_idx <= waiting_trial_ref.load(Ordering::SeqCst)
                                    {
                                        caller.unpark();
                                    }
                                }
                                Err(SearchError::Cancelled) => {
                                    aborted_ref.store(true, Ordering::Release);
                                    caller.unpark();
                                    break;
                                }
                                Err(e) => {
                                    if let Ok(mut g) = first_err_ref.lock() {
                                        if g.is_none() {
                                            *g = Some(e);
                                        }
                                    }
                                    aborted_ref.store(true, Ordering::Release);
                                    caller.unpark();
                                    break;
                                }
                            }
                        }
                        if active_workers_ref.fetch_sub(1, Ordering::AcqRel) == 1 {
                            caller.unpark();
                        }
                    });
                }

                // Calling-thread in-order prefix committer + periodic `on_batch` delivery.
                let mut next_commit = 0usize;
                let mut next_report = (config.batch_size as usize).min(total_trials);

                loop {
                    while next_commit < next_report
                        && trial_done[next_commit].load(Ordering::Acquire) == n_cands
                    {
                        let base = next_commit * n_cands;
                        for (c, dst) in trial_buf.iter_mut().enumerate().take(n_cands) {
                            // SAFETY: `trial_done[next_commit] == n_cands` with Acquire ordering
                            // synchronizes-with all `n_cands` writers for this trial.
                            *dst = unsafe { slots.read(base + c) };
                        }
                        acc.push_trial(&trial_buf);
                        next_commit += 1;
                    }

                    if next_commit == next_report && next_commit > 0 {
                        let snap = acc.snapshot();
                        on_batch(acc.trials(), &snap);
                        if cancel.is_cancelled() {
                            cancelled = true;
                            aborted.store(true, Ordering::Release);
                            break;
                        }
                        if next_commit >= total_trials {
                            break;
                        }
                        next_report =
                            (next_commit + config.batch_size as usize).min(total_trials);
                        continue;
                    }

                    if cancel.is_cancelled() {
                        cancelled = true;
                        aborted.store(true, Ordering::Release);
                        break;
                    }
                    if first_err.lock().is_ok_and(|g| g.is_some()) {
                        break;
                    }
                    if active_workers.load(Ordering::Acquire) == 0 {
                        if next_commit < next_report
                            && trial_done[next_commit].load(Ordering::Acquire) == n_cands
                        {
                            continue;
                        }
                        if aborted.load(Ordering::Acquire) && next_commit < total_trials {
                            cancelled = true;
                        }
                        break;
                    }

                    waiting_trial.store(next_commit, Ordering::SeqCst);
                    if trial_done[next_commit].load(Ordering::Acquire) == n_cands
                        || active_workers.load(Ordering::Acquire) == 0
                        || cancel.is_cancelled()
                        || first_err.lock().is_ok_and(|g| g.is_some())
                    {
                        continue;
                    }
                    std::thread::park_timeout(Duration::from_millis(2));
                }
            });

            if let Ok(Some(err)) = first_err.into_inner() {
                return Err(err);
            }
        } else {
            let scratch = &mut scratches[0];
            let mut next_report = (config.batch_size as usize).min(total_trials);

            'seq: for t_idx in 0..total_trials {
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                for (c_idx, slot) in trial_buf.iter_mut().enumerate().take(n_cands) {
                    if cancel.is_cancelled() {
                        cancelled = true;
                        break 'seq;
                    }
                    match eval_trial(t_idx as u32, c_idx, scratch) {
                        Ok(out) => *slot = out,
                        Err(SearchError::Cancelled) => {
                            cancelled = true;
                            break 'seq;
                        }
                        Err(other) => return Err(other),
                    }
                }
                acc.push_trial(&trial_buf);
                let committed = t_idx + 1;
                if committed == next_report {
                    let snap = acc.snapshot();
                    on_batch(acc.trials(), &snap);
                    if cancel.is_cancelled() {
                        cancelled = true;
                        break;
                    }
                    next_report = (committed + config.batch_size as usize).min(total_trials);
                }
            }
        }

        if cancelled && acc.trials() == 0 {
            return Err(SearchError::Cancelled);
        }

        let final_snap = acc.snapshot();
        Ok((acc.trials(), cancelled, final_snap))
    }

    // ── Lockstep Micro-Batched Sequential Playout (`threads == 1`, `playout_plies == 0`) ──

    #[allow(clippy::too_many_arguments)]
    fn run_money_branches_microbatched<F>(
        &self,
        root_player: i32,
        specs: &[MoneyBranchSpec],
        caches: &[BranchOpeningCache],
        config: &RolloutConfig,
        cancel: &CancelToken,
        mut on_batch: F,
    ) -> Result<(u32, bool, Vec<CandidateRolloutStats>), SearchError>
    where
        F: FnMut(u32, &[CandidateRolloutStats]),
    {
        let n_cands = specs.len();
        let total_trials = config.trials as usize;
        let mut acc = RolloutAccumulator::new(n_cands);
        if total_trials == 0 || n_cands == 0 {
            return Ok((0, false, acc.snapshot()));
        }
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }

        let mut scratch_guard = RolloutScratchGuard::checkout(self.model(), 1, false);
        let scratch = &mut scratch_guard.scratches[0];

        let trials_per_mb = (MICRO_BATCH_MAX_LANES / n_cands).clamp(1, MICRO_BATCH_MAX_LANES);
        let mut mb_out = vec![TrialOutcome::default(); trials_per_mb * n_cands];
        let mut cancelled = false;
        let mut t_idx = 0usize;
        let mut next_report = (config.batch_size as usize).min(total_trials);

        while t_idx < total_trials {
            if cancel.is_cancelled() {
                cancelled = true;
                break;
            }
            let take = trials_per_mb.min(next_report - t_idx);
            let dst = &mut mb_out[..take * n_cands];
            let res = if take * n_cands >= 2 {
                self.play_money_microbatch(
                    root_player,
                    specs,
                    caches,
                    t_idx as u32,
                    (t_idx + take) as u32,
                    config,
                    cancel,
                    scratch,
                    dst,
                )
            } else {
                self.play_money_trial(
                    root_player,
                    &specs[0],
                    &caches[0],
                    t_idx as u32,
                    config,
                    cancel,
                    scratch,
                )
                .map(|o| dst[0] = o)
            };

            match res {
                Ok(()) => {}
                Err(SearchError::Cancelled) => {
                    cancelled = true;
                    break;
                }
                Err(other) => return Err(other),
            }

            for off in 0..take {
                acc.push_trial(&dst[off * n_cands..(off + 1) * n_cands]);
            }
            t_idx += take;

            if t_idx == next_report {
                let snap = acc.snapshot();
                on_batch(acc.trials(), &snap);
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                next_report = (t_idx + config.batch_size as usize).min(total_trials);
            }
        }

        if cancelled && acc.trials() == 0 {
            return Err(SearchError::Cancelled);
        }
        let final_snap = acc.snapshot();
        Ok((acc.trials(), cancelled, final_snap))
    }

    #[allow(clippy::too_many_arguments)]
    fn play_money_microbatch(
        &self,
        root_player: i32,
        specs: &[MoneyBranchSpec],
        caches: &[BranchOpeningCache],
        trial_start: u32,
        trial_end: u32,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
        out: &mut [TrialOutcome],
    ) -> Result<(), SearchError> {
        struct MoneyLane {
            board: BoardState,
            cube: Option<CubeState>,
            cube_mult: f64,
            pre_cube_at_start: bool,
            stream: TrialDiceStream,
            luck_sum: f64,
            ply0_r: Option<usize>,
            cand_idx: usize,
            done: bool,
        }

        let n_trials = (trial_end - trial_start) as usize;
        let n_cands = specs.len();
        let n_lanes = n_trials * n_cands;
        debug_assert_eq!(out.len(), n_lanes);
        debug_assert_eq!(config.playout_plies, 0);

        let mut lanes: Vec<MoneyLane> = Vec::with_capacity(n_lanes);
        for t_off in 0..n_trials {
            let trial_idx = trial_start + t_off as u32;
            for (cand_idx, spec) in specs.iter().enumerate() {
                lanes.push(MoneyLane {
                    board: spec.board,
                    cube: spec.cube,
                    cube_mult: spec.cube_mult,
                    pre_cube_at_start: spec.pre_cube_at_start,
                    stream: TrialDiceStream::new(config.seed, trial_idx, config.stratified),
                    luck_sum: 0.0,
                    ply0_r: None,
                    cand_idx,
                    done: false,
                });
            }
        }

        let mode = self.mode();
        let cfg = self.config();
        let is_cubeful = mode.is_cubeful();
        let is_prob = mode == EngineMode::Prob;
        let fold_enabled = is_cubeful
            && cfg.cube_levels != CubeLevels::None
            && (mode == EngineMode::Cubeful || cfg.cube_fold);
        let bo_opt = self.bearoff_ref();

        let mut remaining = n_lanes;
        let mut t: u16 = 0;

        while remaining > 0 {
            // 1. Cancellation check every ply.
            if cancel.is_cancelled() {
                return Err(SearchError::Cancelled);
            }

            // 2. Terminal check FIRST + 3. Pre-cube bearoff short-circuit.
            for (li, lane) in lanes.iter_mut().enumerate() {
                if lane.done {
                    continue;
                }
                if lane.board.is_game_over() {
                    let winner = lane.board.winner().expect("terminal board has winner");
                    let gr = lane.board.game_result();
                    let gc = lane.cube.is_none_or(|c| c.gammons_count());
                    let raw_val = if is_prob {
                        if winner == root_player {
                            1.0
                        } else {
                            0.0
                        }
                    } else {
                        let sign = if winner == root_player { 1.0 } else { -1.0 };
                        sign * lane.cube_mult * terminal_mover_value(mode, gr, gc)
                    };
                    out[li] = TrialOutcome {
                        value: raw_val - lane.luck_sum,
                        raw_value: raw_val,
                        probs5: terminal_probs5_for_root(winner, root_player, gr),
                        plies_played: t,
                    };
                    lane.done = true;
                    remaining -= 1;
                    continue;
                }

                let pre_cube_now = t > 0 || lane.pre_cube_at_start;
                if !config.disable_playout_bearoff {
                    if let Some(bo) = bo_opt {
                        if let Some((mover_val, p_mover)) = self.try_money_playout_bearoff(
                            &lane.board,
                            lane.cube,
                            pre_cube_now && fold_enabled,
                            bo,
                            &mut scratch.bearoff,
                        ) {
                            let root_sign = if lane.board.turn == root_player {
                                1.0
                            } else {
                                -1.0
                            };
                            let raw_val = if is_prob {
                                if lane.board.turn == root_player {
                                    mover_val
                                } else {
                                    1.0 - mover_val
                                }
                            } else {
                                root_sign * lane.cube_mult * mover_val
                            };
                            out[li] = TrialOutcome {
                                value: raw_val - lane.luck_sum,
                                raw_value: raw_val,
                                probs5: probs5_to_root(p_mover, lane.board.turn, root_player),
                                plies_played: t,
                            };
                            lane.done = true;
                            remaining -= 1;
                        }
                    }
                }
            }

            if remaining == 0 {
                break;
            }

            // 4. Truncation or safety-ply horizon check (coalesced across all active lanes).
            if config.truncate_plies.is_some_and(|lim| t >= lim) || t >= MAX_SAFETY_PLIES {
                let mb = &mut scratch.mb;
                mb.nn_indices.clear();
                mb.feats.clear();

                let finalize_leaf = |lane: &mut MoneyLane,
                                     dst: &mut TrialOutcome,
                                     mover_val: f64,
                                     p_mover: [f64; 5]| {
                    let root_sign = if lane.board.turn == root_player {
                        1.0
                    } else {
                        -1.0
                    };
                    let raw_val = if is_prob {
                        if lane.board.turn == root_player {
                            mover_val
                        } else {
                            1.0 - mover_val
                        }
                    } else {
                        root_sign * lane.cube_mult * mover_val
                    };
                    *dst = TrialOutcome {
                        value: raw_val - lane.luck_sum,
                        raw_value: raw_val,
                        probs5: probs5_to_root(p_mover, lane.board.turn, root_player),
                        plies_played: t,
                    };
                    lane.done = true;
                };

                match mode {
                    EngineMode::Prob | EngineMode::Equity => {
                        for (li, lane) in lanes.iter().enumerate() {
                            if !lane.done {
                                mb.nn_indices.push(li);
                                push_encoded_board_196(&lane.board, &mut mb.feats);
                            }
                        }
                        let m = mb.nn_indices.len();
                        mb.raw_out.resize(m, 0.0);
                        self.model().forward_batch(
                            &mb.feats,
                            BASE_FEATURES_196,
                            m,
                            &mut mb.raw_out,
                            &mut scratch.eval,
                        );
                        for (j, &li) in mb.nn_indices.iter().enumerate() {
                            let v = mb.raw_out[j] as f64;
                            let p = if is_prob {
                                [v.clamp(0.0, 1.0), 0.0, 0.0, 0.0, 0.0]
                            } else {
                                [((v + 1.0) * 0.5).clamp(0.0, 1.0), 0.0, 0.0, 0.0, 0.0]
                            };
                            finalize_leaf(&mut lanes[li], &mut out[li], v, p);
                        }
                    }
                    EngineMode::Prob5 => {
                        for (li, lane) in lanes.iter_mut().enumerate() {
                            if lane.done {
                                continue;
                            }
                            if cfg.prob5_bearoff {
                                if let Some(bo) = bo_opt {
                                    if let Some((p, is_ts)) = bo.exact_prob5_with_ts(&lane.board) {
                                        let v = if is_ts {
                                            2.0 * p[0] - 1.0
                                        } else {
                                            bgc_jan_cubeless_equity(&p)
                                        };
                                        finalize_leaf(lane, &mut out[li], v, p);
                                        continue;
                                    }
                                }
                            }
                            mb.nn_indices.push(li);
                            push_encoded_board_196(&lane.board, &mut mb.feats);
                        }
                        let m = mb.nn_indices.len();
                        if m > 0 {
                            mb.raw_out.resize(m * 5, 0.0);
                            self.model().forward_batch(
                                &mb.feats,
                                BASE_FEATURES_196,
                                m,
                                &mut mb.raw_out,
                                &mut scratch.eval,
                            );
                            for (j, &li) in mb.nn_indices.iter().enumerate() {
                                let raw = [
                                    mb.raw_out[j * 5],
                                    mb.raw_out[j * 5 + 1],
                                    mb.raw_out[j * 5 + 2],
                                    mb.raw_out[j * 5 + 3],
                                    mb.raw_out[j * 5 + 4],
                                ];
                                let sanity = cfg.board_sanity.then_some(&lanes[li].board);
                                let (clamped, eq) = prob5_postprocess_board(raw, sanity);
                                let p = [
                                    clamped[0] as f64,
                                    clamped[1] as f64,
                                    clamped[2] as f64,
                                    clamped[3] as f64,
                                    clamped[4] as f64,
                                ];
                                finalize_leaf(&mut lanes[li], &mut out[li], eq as f64, p);
                            }
                        }
                    }
                    EngineMode::Cubeful => {
                        const STRIDE: usize = BASE_FEATURES_196 + 4;
                        for (li, lane) in lanes.iter_mut().enumerate() {
                            if lane.done {
                                continue;
                            }
                            let c = lane.cube.expect("Cubeful requires cube");
                            let persp = c.persp_for(lane.board.turn);
                            let pre_cube_now = t > 0 || lane.pre_cube_at_start;
                            let allow_fold = pre_cube_now && cfg.cube_levels != CubeLevels::None;
                            if let Some(bo) = bo_opt {
                                if let Some(ev) = bo.playout_eval(
                                    &lane.board,
                                    persp,
                                    allow_fold,
                                    cfg.bearoff_hazard,
                                    &mut scratch.bearoff,
                                ) {
                                    finalize_leaf(
                                        lane,
                                        &mut out[li],
                                        ev.race_equity,
                                        [ev.win_prob, 0.0, 0.0, 0.0, 0.0],
                                    );
                                    continue;
                                }
                            }
                            mb.nn_indices.push(li);
                            mb.feats.reserve(STRIDE);
                            let old_len = mb.feats.len();
                            unsafe {
                                let ptr = mb.feats.as_mut_ptr().add(old_len);
                                encode_board_ptr(&lane.board, ptr);
                                let mut cols = [0.0f32; 4];
                                cols[persp as usize] = 1.0;
                                cols[3] = if allow_fold && c.can_offer(lane.board.turn) {
                                    1.0
                                } else {
                                    0.0
                                };
                                std::ptr::write_unaligned(
                                    ptr.add(BASE_FEATURES_196) as *mut [f32; 4],
                                    cols,
                                );
                                mb.feats.set_len(old_len + STRIDE);
                            }
                        }
                        let m = mb.nn_indices.len();
                        if m > 0 {
                            mb.raw_out.resize(m, 0.0);
                            self.model().forward_batch(
                                &mb.feats,
                                STRIDE,
                                m,
                                &mut mb.raw_out,
                                &mut scratch.eval,
                            );
                            for (j, &li) in mb.nn_indices.iter().enumerate() {
                                let mut val = mb.raw_out[j] as f64;
                                if cfg.clamp_cubeful_leaves {
                                    let c = lanes[li].cube.expect("Cubeful requires cube");
                                    val = clamp_cubeful_leaf_board(
                                        val,
                                        &lanes[li].board,
                                        c.gammons_count(),
                                    );
                                }
                                let p = [((val + 1.0) * 0.5).clamp(0.0, 1.0), 0.0, 0.0, 0.0, 0.0];
                                finalize_leaf(&mut lanes[li], &mut out[li], val, p);
                            }
                        }
                    }
                    EngineMode::Prob5Jan => {
                        for (li, lane) in lanes.iter_mut().enumerate() {
                            if lane.done {
                                continue;
                            }
                            let c = lane.cube.expect("Prob5Jan requires cube");
                            let persp = c.persp_for(lane.board.turn);
                            let pre_cube_now = t > 0 || lane.pre_cube_at_start;
                            let fold = pre_cube_now
                                && cfg.cube_fold
                                && cfg.cube_levels != CubeLevels::None;
                            if let Some(bo) = bo_opt {
                                if let Some(ev) = bo.jan_leaf_eval(
                                    &lane.board,
                                    Some(persp),
                                    fold,
                                    cfg.bearoff_hazard,
                                    &mut scratch.bearoff,
                                ) {
                                    let (v, p) = match ev {
                                        BearoffJanEval::Exact { eqs, win_prob, .. } => {
                                            (eqs[persp as usize], [win_prob, 0.0, 0.0, 0.0, 0.0])
                                        }
                                        BearoffJanEval::Probs5(p) => {
                                            let v = if fold {
                                                bgc_jan_equity_folded(
                                                    &p,
                                                    persp_to_c(persp),
                                                    cfg.janowski_x,
                                                    c.jacoby,
                                                )
                                            } else {
                                                bgc_jan_equity(
                                                    &p,
                                                    persp_to_c(persp),
                                                    cfg.janowski_x,
                                                    c.jacoby,
                                                )
                                            };
                                            (v, p)
                                        }
                                    };
                                    finalize_leaf(lane, &mut out[li], v, p);
                                    continue;
                                }
                            }
                            mb.nn_indices.push(li);
                            push_encoded_board_196(&lane.board, &mut mb.feats);
                        }
                        let m = mb.nn_indices.len();
                        if m > 0 {
                            mb.raw_out.resize(m * 5, 0.0);
                            self.model().forward_batch(
                                &mb.feats,
                                BASE_FEATURES_196,
                                m,
                                &mut mb.raw_out,
                                &mut scratch.eval,
                            );
                            for (j, &li) in mb.nn_indices.iter().enumerate() {
                                let raw = [
                                    mb.raw_out[j * 5],
                                    mb.raw_out[j * 5 + 1],
                                    mb.raw_out[j * 5 + 2],
                                    mb.raw_out[j * 5 + 3],
                                    mb.raw_out[j * 5 + 4],
                                ];
                                let sanity = cfg.board_sanity.then_some(&lanes[li].board);
                                let (clamped, _) = prob5_postprocess_board(raw, sanity);
                                let p = [
                                    clamped[0] as f64,
                                    clamped[1] as f64,
                                    clamped[2] as f64,
                                    clamped[3] as f64,
                                    clamped[4] as f64,
                                ];
                                let c = lanes[li].cube.expect("Prob5Jan requires cube");
                                let persp = c.persp_for(lanes[li].board.turn);
                                let pre_cube_now = t > 0 || lanes[li].pre_cube_at_start;
                                let fold = pre_cube_now
                                    && cfg.cube_fold
                                    && cfg.cube_levels != CubeLevels::None;
                                let v = if fold {
                                    bgc_jan_equity_folded(
                                        &p,
                                        persp_to_c(persp),
                                        cfg.janowski_x,
                                        c.jacoby,
                                    )
                                } else {
                                    bgc_jan_equity(&p, persp_to_c(persp), cfg.janowski_x, c.jacoby)
                                };
                                finalize_leaf(&mut lanes[li], &mut out[li], v, p);
                            }
                        }
                    }
                }
                break;
            }

            // 5. Pre-roll cube decision (coalesced across active uncached lanes).
            if fold_enabled {
                let mb = &mut scratch.mb;
                mb.nn_indices.clear();
                mb.nn_indices_b.clear();
                mb.feats.clear();
                mb.feats_b.clear();

                let apply_cube_dec = |lane: &mut MoneyLane,
                                      dst: &mut TrialOutcome,
                                      remaining: &mut usize,
                                      c: CubeState,
                                      offer: bool,
                                      take: bool| {
                    if offer {
                        if !take {
                            let root_sign = if lane.board.turn == root_player {
                                1.0
                            } else {
                                -1.0
                            };
                            let raw_val = root_sign * lane.cube_mult;
                            *dst = TrialOutcome {
                                value: raw_val - lane.luck_sum,
                                raw_value: raw_val,
                                probs5: drop_probs5_for_root(lane.board.turn, root_player),
                                plies_played: t,
                            };
                            lane.done = true;
                            *remaining -= 1;
                        } else {
                            lane.cube = Some(c.after_take(lane.board.turn));
                            lane.cube_mult *= 2.0;
                        }
                    }
                };

                for (li, lane) in lanes.iter_mut().enumerate() {
                    if lane.done {
                        continue;
                    }
                    let pre_cube_now = t > 0 || lane.pre_cube_at_start;
                    if !pre_cube_now {
                        continue;
                    }
                    let Some(c) = lane.cube else {
                        continue;
                    };
                    if !c.can_offer(lane.board.turn) || c.value >= MAX_ROLLOUT_MONEY_CUBE {
                        continue;
                    }
                    let opening_cache = &caches[lane.cand_idx];
                    let cached_dec = if t == 0 {
                        opening_cache.ply0_cube
                    } else if t == 1 {
                        lane.ply0_r.and_then(|r0| opening_cache.ply1_cube[r0])
                    } else {
                        None
                    };
                    if let Some(dec) = cached_dec {
                        let (offer, take) = match dec {
                            PreCubeDecision::NoDouble => (false, false),
                            PreCubeDecision::DoubleDrop => (true, false),
                            PreCubeDecision::DoubleTake => (true, true),
                        };
                        apply_cube_dec(lane, &mut out[li], &mut remaining, c, offer, take);
                        continue;
                    }

                    let persp = c.persp_for(lane.board.turn);
                    if let Some(bo) = bo_opt {
                        if let Some((nd, dt)) = bo.race_cube_values(
                            &lane.board,
                            persp,
                            cfg.bearoff_hazard,
                            &mut scratch.bearoff,
                        ) {
                            let (offer, take) = money_cube_decision(nd, dt, persp, c.jacoby);
                            apply_cube_dec(lane, &mut out[li], &mut remaining, c, offer, take);
                            continue;
                        }
                        if mode == EngineMode::Prob5Jan {
                            if let Some(p) = bo.exact_probs5(&lane.board) {
                                let nd = bgc_jan_equity(
                                    &p,
                                    persp_to_c(persp),
                                    cfg.janowski_x,
                                    c.jacoby,
                                );
                                let at = bgc_jan_equity(
                                    &p,
                                    persp_to_c(CubePerspective::Theirs),
                                    cfg.janowski_x,
                                    c.jacoby,
                                );
                                let (offer, take) =
                                    money_cube_decision(nd, 2.0 * at, persp, c.jacoby);
                                apply_cube_dec(lane, &mut out[li], &mut remaining, c, offer, take);
                                continue;
                            }
                        }
                    }

                    match mode {
                        EngineMode::Cubeful => {
                            if persp == CubePerspective::Centered {
                                mb.nn_indices.push(li);
                                push_encoded_board_196(&lane.board, &mut mb.feats);
                            } else {
                                mb.nn_indices_b.push(li);
                                push_encoded_board_196(&lane.board, &mut mb.feats_b);
                            }
                        }
                        EngineMode::Prob5Jan => {
                            mb.nn_indices.push(li);
                            push_encoded_board_196(&lane.board, &mut mb.feats);
                        }
                        _ => unreachable!(),
                    }
                }

                match mode {
                    EngineMode::Cubeful => {
                        if !mb.nn_indices.is_empty() {
                            let m = mb.nn_indices.len();
                            let ctxs = [
                                CubeContext::new(CubePerspective::Centered, false),
                                CubeContext::new(CubePerspective::Theirs, false),
                            ];
                            mb.raw_out.resize(m * 2, 0.0);
                            self.model().forward_cubeful_contexts_batch(
                                &mb.feats,
                                BASE_FEATURES_196,
                                m,
                                &ctxs,
                                &mut mb.raw_out,
                                &mut scratch.eval,
                            );
                            for (j, &li) in mb.nn_indices.iter().enumerate() {
                                let c = lanes[li].cube.expect("cube");
                                let mut w_nd = mb.raw_out[j * 2] as f64;
                                let mut w_at = mb.raw_out[j * 2 + 1] as f64;
                                if cfg.clamp_cubeful_leaves {
                                    w_nd = clamp_cubeful_leaf_board(
                                        w_nd,
                                        &lanes[li].board,
                                        c.gammons_count(),
                                    );
                                    w_at = clamp_cubeful_leaf_board(w_at, &lanes[li].board, true);
                                }
                                let (offer, take) = money_cube_decision(
                                    w_nd,
                                    2.0 * w_at,
                                    CubePerspective::Centered,
                                    c.jacoby,
                                );
                                apply_cube_dec(
                                    &mut lanes[li],
                                    &mut out[li],
                                    &mut remaining,
                                    c,
                                    offer,
                                    take,
                                );
                            }
                        }
                        if !mb.nn_indices_b.is_empty() {
                            let m = mb.nn_indices_b.len();
                            let ctxs = [
                                CubeContext::new(CubePerspective::Mine, false),
                                CubeContext::new(CubePerspective::Theirs, false),
                            ];
                            mb.raw_out.resize(m * 2, 0.0);
                            self.model().forward_cubeful_contexts_batch(
                                &mb.feats_b,
                                BASE_FEATURES_196,
                                m,
                                &ctxs,
                                &mut mb.raw_out,
                                &mut scratch.eval,
                            );
                            for (j, &li) in mb.nn_indices_b.iter().enumerate() {
                                let c = lanes[li].cube.expect("cube");
                                let mut w_nd = mb.raw_out[j * 2] as f64;
                                let mut w_at = mb.raw_out[j * 2 + 1] as f64;
                                if cfg.clamp_cubeful_leaves {
                                    w_nd = clamp_cubeful_leaf_board(
                                        w_nd,
                                        &lanes[li].board,
                                        c.gammons_count(),
                                    );
                                    w_at = clamp_cubeful_leaf_board(w_at, &lanes[li].board, true);
                                }
                                let (offer, take) = money_cube_decision(
                                    w_nd,
                                    2.0 * w_at,
                                    CubePerspective::Mine,
                                    c.jacoby,
                                );
                                apply_cube_dec(
                                    &mut lanes[li],
                                    &mut out[li],
                                    &mut remaining,
                                    c,
                                    offer,
                                    take,
                                );
                            }
                        }
                    }
                    EngineMode::Prob5Jan => {
                        let m = mb.nn_indices.len();
                        if m > 0 {
                            mb.raw_out.resize(m * 5, 0.0);
                            self.model().forward_batch(
                                &mb.feats,
                                BASE_FEATURES_196,
                                m,
                                &mut mb.raw_out,
                                &mut scratch.eval,
                            );
                            for (j, &li) in mb.nn_indices.iter().enumerate() {
                                let raw = [
                                    mb.raw_out[j * 5],
                                    mb.raw_out[j * 5 + 1],
                                    mb.raw_out[j * 5 + 2],
                                    mb.raw_out[j * 5 + 3],
                                    mb.raw_out[j * 5 + 4],
                                ];
                                let sanity = cfg.board_sanity.then_some(&lanes[li].board);
                                let (clamped, _) = prob5_postprocess_board(raw, sanity);
                                let p = [
                                    clamped[0] as f64,
                                    clamped[1] as f64,
                                    clamped[2] as f64,
                                    clamped[3] as f64,
                                    clamped[4] as f64,
                                ];
                                let c = lanes[li].cube.expect("cube");
                                let persp = c.persp_for(lanes[li].board.turn);
                                let nd = bgc_jan_equity(
                                    &p,
                                    persp_to_c(persp),
                                    cfg.janowski_x,
                                    c.jacoby,
                                );
                                let at = bgc_jan_equity(
                                    &p,
                                    persp_to_c(CubePerspective::Theirs),
                                    cfg.janowski_x,
                                    c.jacoby,
                                );
                                let (offer, take) =
                                    money_cube_decision(nd, 2.0 * at, persp, c.jacoby);
                                apply_cube_dec(
                                    &mut lanes[li],
                                    &mut out[li],
                                    &mut remaining,
                                    c,
                                    offer,
                                    take,
                                );
                            }
                        }
                    }
                    _ => {}
                }
            }

            if remaining == 0 {
                break;
            }

            // 6. Dice roll + VR (opening cache / full 21-roll batch) or coalesced non-VR playout.
            if t < config.vr_plies {
                for (li, lane) in lanes.iter_mut().enumerate() {
                    if lane.done {
                        continue;
                    }
                    let root_sign = if lane.board.turn == root_player {
                        1.0
                    } else {
                        -1.0
                    };
                    let (d1, d2) = lane.stream.next_dice();
                    let gc = lane.cube.is_none_or(|c| c.gammons_count());
                    let rolled_r = dice_index(d1, d2);
                    let opening_cache = &caches[lane.cand_idx];
                    let cached_vr = if t == 0 {
                        opening_cache.ply0_vr.as_deref()
                    } else if t == 1 {
                        lane.ply0_r
                            .and_then(|r0| opening_cache.ply1_vr[r0].as_deref())
                    } else {
                        None
                    };
                    if t == 0 {
                        lane.ply0_r = Some(rolled_r);
                    }

                    if let Some(entry) = cached_vr {
                        let v_actual = entry.v_roll[rolled_r];
                        let v_expected = entry.v_expected;
                        if is_prob {
                            lane.luck_sum += root_sign * (v_actual - v_expected);
                        } else {
                            lane.luck_sum += root_sign * lane.cube_mult * (v_actual - v_expected);
                        }
                        match entry.chosen[rolled_r] {
                            PlyOutcome::Terminal { gr } => {
                                let gr = gr as i32;
                                let winner = lane.board.turn;
                                let raw_val = if is_prob {
                                    if winner == root_player {
                                        1.0
                                    } else {
                                        0.0
                                    }
                                } else {
                                    let sign = if winner == root_player { 1.0 } else { -1.0 };
                                    sign * lane.cube_mult * terminal_mover_value(mode, gr, gc)
                                };
                                out[li] = TrialOutcome {
                                    value: raw_val - lane.luck_sum,
                                    raw_value: raw_val,
                                    probs5: terminal_probs5_for_root(winner, root_player, gr),
                                    plies_played: t + 1,
                                };
                                lane.done = true;
                                remaining -= 1;
                            }
                            PlyOutcome::NextBoard(next_board) => {
                                lane.board = next_board;
                            }
                        }
                    } else {
                        expand21_dedup(&lane.board, &mut scratch.expand);
                        self.eval_money_expand_batch(&lane.board, lane.cube, scratch);

                        let mut v_roll = [0.0_f64; 21];
                        let mut rolled_best_rep = ReplyRef::default();
                        for (r, slot) in v_roll.iter_mut().enumerate() {
                            if scratch.expand.roll_is_pass[r] {
                                let pass_u = scratch
                                    .expand
                                    .forced_pass_unique_idx
                                    .expect("forced pass must record unique_idx");
                                let mover_v = self.money_reply_value(pass_u as usize, scratch);
                                *slot = mover_v;
                                if r == rolled_r {
                                    rolled_best_rep = ReplyRef::non_terminal(pass_u);
                                }
                            } else {
                                let replies = scratch.expand.roll_replies(r);
                                let (best_v, best_rep) =
                                    self.pick_best_money_reply(replies, gc, scratch);
                                *slot = best_v;
                                if r == rolled_r {
                                    rolled_best_rep = best_rep;
                                }
                            }
                        }
                        let mut v_expected = 0.0_f64;
                        for r in 0..21 {
                            v_expected += DICE_WEIGHTS[r] * v_roll[r];
                        }
                        let v_actual = v_roll[rolled_r];
                        if is_prob {
                            lane.luck_sum += root_sign * (v_actual - v_expected);
                        } else {
                            lane.luck_sum += root_sign * lane.cube_mult * (v_actual - v_expected);
                        }
                        if rolled_best_rep.is_terminal() {
                            let gr = rolled_best_rep.terminal_gr as i32;
                            let winner = lane.board.turn;
                            let raw_val = if is_prob {
                                if winner == root_player {
                                    1.0
                                } else {
                                    0.0
                                }
                            } else {
                                let sign = if winner == root_player { 1.0 } else { -1.0 };
                                sign * lane.cube_mult * terminal_mover_value(mode, gr, gc)
                            };
                            out[li] = TrialOutcome {
                                value: raw_val - lane.luck_sum,
                                raw_value: raw_val,
                                probs5: terminal_probs5_for_root(winner, root_player, gr),
                                plies_played: t + 1,
                            };
                            lane.done = true;
                            remaining -= 1;
                        } else {
                            lane.board =
                                scratch.expand.unique_boards[rolled_best_rep.unique_idx as usize];
                        }
                    }
                }
            } else {
                // Non-VR fast playout: coalesce all active multi-move lanes into ONE NN batch!
                let mb = &mut scratch.mb;
                mb.all_boards.clear();
                mb.replies.clear();
                mb.non_term_boards.clear();
                mb.lane_spans.clear();

                for (li, lane) in lanes.iter_mut().enumerate() {
                    if lane.done {
                        continue;
                    }
                    let (d1, d2) = lane.stream.next_dice();
                    let n = get_legal_plays(&lane.board, d1, d2, &mut scratch.expand.plays);
                    if n == 0 {
                        lane.board = lane.board.switched_turn();
                        continue;
                    }
                    if n == 1 {
                        lane.board = scratch.expand.plays[0].resulting_state;
                        continue;
                    }
                    let rep_start = mb.replies.len();
                    let route_bo = match mode {
                        EngineMode::Cubeful => {
                            bo_opt.is_some_and(|bo| bo.may_reach(&lane.board, 1, cfg.bearoff_hazard))
                        }
                        EngineMode::Prob5 => cfg.prob5_bearoff && bo_opt.is_some(),
                        EngineMode::Prob5Jan => bo_opt.is_some(),
                        _ => false,
                    };
                    mb.all_boards.reserve(n);
                    mb.replies.reserve(n);
                    for i in 0..n {
                        let rs = scratch.expand.plays[i].resulting_state;
                        mb.all_boards.push(rs);
                        if rs.is_game_over() {
                            mb.replies.push(ReplyRef::terminal(rs.game_result()));
                        } else {
                            let u_idx = mb.non_term_boards.len() as u32;
                            mb.non_term_boards.push(rs);
                            mb.replies.push(ReplyRef::non_terminal(u_idx));
                        }
                    }
                    mb.lane_spans.push((li, rep_start, mb.replies.len(), route_bo));
                }

                let n_nt = mb.non_term_boards.len();
                if n_nt > 0 {
                    mb.feats.clear();
                    mb.nn_indices.clear();
                    match mode {
                        EngineMode::Prob | EngineMode::Equity => {
                            mb.feats.reserve(n_nt * BASE_FEATURES_196);
                            for b in &mb.non_term_boards {
                                push_encoded_board_196(b, &mut mb.feats);
                            }
                            mb.raw_out.resize(n_nt, 0.0);
                            self.model().forward_batch(
                                &mb.feats,
                                BASE_FEATURES_196,
                                n_nt,
                                &mut mb.raw_out,
                                &mut scratch.eval,
                            );
                            mb.vals.clear();
                            mb.vals.reserve(n_nt);
                            for &y in &mb.raw_out[..n_nt] {
                                mb.vals.push(y as f64);
                            }
                        }
                        EngineMode::Prob5 => {
                            mb.vals.clear();
                            mb.vals.resize(n_nt, 0.0);
                            let bo = if cfg.prob5_bearoff { bo_opt } else { None };
                            for (u_idx, b) in mb.non_term_boards.iter().enumerate() {
                                if let Some(bo) = bo {
                                    if let Some((p, is_ts)) = bo.exact_prob5_with_ts(b) {
                                        mb.vals[u_idx] = if is_ts {
                                            2.0 * p[0] - 1.0
                                        } else {
                                            bgc_jan_cubeless_equity(&p)
                                        };
                                        continue;
                                    }
                                }
                                mb.nn_indices.push(u_idx);
                                push_encoded_board_196(b, &mut mb.feats);
                            }
                            let m = mb.nn_indices.len();
                            if m > 0 {
                                mb.raw_out.resize(m * 5, 0.0);
                                self.model().forward_batch(
                                    &mb.feats,
                                    BASE_FEATURES_196,
                                    m,
                                    &mut mb.raw_out,
                                    &mut scratch.eval,
                                );
                                for (j, &u_idx) in mb.nn_indices.iter().enumerate() {
                                    let raw = [
                                        mb.raw_out[j * 5],
                                        mb.raw_out[j * 5 + 1],
                                        mb.raw_out[j * 5 + 2],
                                        mb.raw_out[j * 5 + 3],
                                        mb.raw_out[j * 5 + 4],
                                    ];
                                    let sanity =
                                        cfg.board_sanity.then_some(&mb.non_term_boards[u_idx]);
                                    mb.vals[u_idx] = prob5_postprocess_board(raw, sanity).1 as f64;
                                }
                            }
                        }
                        EngineMode::Cubeful => {
                            const STRIDE: usize = BASE_FEATURES_196 + 4;
                            let effective_pre_cube = cfg.cube_levels != CubeLevels::None;
                            mb.vals.clear();
                            mb.vals.resize(n_nt, 0.0);
                            mb.nn_gc.clear();
                            for &(li, rep_start, rep_end, route_bo) in &mb.lane_spans {
                                let c = lanes[li].cube.expect("Cubeful requires cube");
                                let gc = c.gammons_count();
                                for &rep in &mb.replies[rep_start..rep_end] {
                                    if rep.is_terminal() {
                                        continue;
                                    }
                                    let u_idx = rep.unique_idx as usize;
                                    let rs = &mb.non_term_boards[u_idx];
                                    let persp = c.persp_for(rs.turn);
                                    if route_bo {
                                        if let Some(bo) = bo_opt {
                                            if let Some(v) = bo.race_equity(
                                                rs,
                                                persp,
                                                effective_pre_cube,
                                                cfg.bearoff_hazard,
                                                &mut scratch.bearoff,
                                            ) {
                                                mb.vals[u_idx] = v;
                                                continue;
                                            }
                                        }
                                    }
                                    mb.nn_indices.push(u_idx);
                                    mb.nn_gc.push(gc);
                                    mb.feats.reserve(STRIDE);
                                    let old_len = mb.feats.len();
                                    unsafe {
                                        let ptr = mb.feats.as_mut_ptr().add(old_len);
                                        encode_board_ptr(rs, ptr);
                                        let mut cols = [0.0f32; 4];
                                        cols[persp as usize] = 1.0;
                                        cols[3] = if effective_pre_cube && c.can_offer(rs.turn) {
                                            1.0
                                        } else {
                                            0.0
                                        };
                                        std::ptr::write_unaligned(
                                            ptr.add(BASE_FEATURES_196) as *mut [f32; 4],
                                            cols,
                                        );
                                        mb.feats.set_len(old_len + STRIDE);
                                    }
                                }
                            }
                            let m = mb.nn_indices.len();
                            if m > 0 {
                                mb.raw_out.resize(m, 0.0);
                                self.model().forward_batch(
                                    &mb.feats,
                                    STRIDE,
                                    m,
                                    &mut mb.raw_out,
                                    &mut scratch.eval,
                                );
                                for (j, &u_idx) in mb.nn_indices.iter().enumerate() {
                                    let mut val = mb.raw_out[j] as f64;
                                    if cfg.clamp_cubeful_leaves {
                                        val = clamp_cubeful_leaf_board(
                                            val,
                                            &mb.non_term_boards[u_idx],
                                            mb.nn_gc[j],
                                        );
                                    }
                                    mb.vals[u_idx] = val;
                                }
                            }
                        }
                        EngineMode::Prob5Jan => {
                            let fold = cfg.cube_fold && cfg.cube_levels != CubeLevels::None;
                            mb.jan_leaves.clear();
                            mb.jan_leaves.resize(n_nt, JanLeaf::default());
                            mb.nn_jan_branch.clear();
                            for &(li, rep_start, rep_end, _) in &mb.lane_spans {
                                let c = lanes[li].cube.expect("Prob5Jan requires cube");
                                for &rep in &mb.replies[rep_start..rep_end] {
                                    if rep.is_terminal() {
                                        continue;
                                    }
                                    let u_idx = rep.unique_idx as usize;
                                    let rs = &mb.non_term_boards[u_idx];
                                    let br = JanBranch::from_cube(c, rs.turn);
                                    if let Some(bo) = bo_opt {
                                        if let Some(ev) = bo.jan_leaf_eval(
                                            rs,
                                            Some(br.persp),
                                            fold,
                                            cfg.bearoff_hazard,
                                            &mut scratch.bearoff,
                                        ) {
                                            match ev {
                                                BearoffJanEval::Exact { eqs, win_prob, .. } => {
                                                    let p = [win_prob, 0.0, 0.0, 0.0, 0.0];
                                                    let mut v = [0.0; 3];
                                                    v[0] = eqs[br.persp as usize];
                                                    mb.jan_leaves[u_idx] = JanLeaf {
                                                        v,
                                                        sec: bgc_jan_cubeless_equity(&p),
                                                        p,
                                                        exact_tier: true,
                                                    };
                                                }
                                                BearoffJanEval::Probs5(p) => {
                                                    let mut v = [0.0; 3];
                                                    v[0] = if fold {
                                                        bgc_jan_equity_folded(
                                                            &p,
                                                            persp_to_c(br.persp),
                                                            cfg.janowski_x,
                                                            br.jacoby,
                                                        )
                                                    } else {
                                                        bgc_jan_equity(
                                                            &p,
                                                            persp_to_c(br.persp),
                                                            cfg.janowski_x,
                                                            br.jacoby,
                                                        )
                                                    };
                                                    mb.jan_leaves[u_idx] = JanLeaf {
                                                        v,
                                                        sec: bgc_jan_cubeless_equity(&p),
                                                        p,
                                                        exact_tier: false,
                                                    };
                                                }
                                            }
                                            continue;
                                        }
                                    }
                                    mb.nn_indices.push(u_idx);
                                    mb.nn_jan_branch.push(br);
                                    push_encoded_board_196(rs, &mut mb.feats);
                                }
                            }
                            let m = mb.nn_indices.len();
                            if m > 0 {
                                mb.raw_out.resize(m * 5, 0.0);
                                self.model().forward_batch(
                                    &mb.feats,
                                    BASE_FEATURES_196,
                                    m,
                                    &mut mb.raw_out,
                                    &mut scratch.eval,
                                );
                                for (j, &u_idx) in mb.nn_indices.iter().enumerate() {
                                    let raw = [
                                        mb.raw_out[j * 5],
                                        mb.raw_out[j * 5 + 1],
                                        mb.raw_out[j * 5 + 2],
                                        mb.raw_out[j * 5 + 3],
                                        mb.raw_out[j * 5 + 4],
                                    ];
                                    let sanity =
                                        cfg.board_sanity.then_some(&mb.non_term_boards[u_idx]);
                                    let (clamped, _) = prob5_postprocess_board(raw, sanity);
                                    let p = [
                                        clamped[0] as f64,
                                        clamped[1] as f64,
                                        clamped[2] as f64,
                                        clamped[3] as f64,
                                        clamped[4] as f64,
                                    ];
                                    let br = mb.nn_jan_branch[j];
                                    let mut v = [0.0; 3];
                                    v[0] = if fold {
                                        bgc_jan_equity_folded(
                                            &p,
                                            persp_to_c(br.persp),
                                            cfg.janowski_x,
                                            br.jacoby,
                                        )
                                    } else {
                                        bgc_jan_equity(
                                            &p,
                                            persp_to_c(br.persp),
                                            cfg.janowski_x,
                                            br.jacoby,
                                        )
                                    };
                                    mb.jan_leaves[u_idx] = JanLeaf {
                                        v,
                                        sec: bgc_jan_cubeless_equity(&p),
                                        p,
                                        exact_tier: false,
                                    };
                                }
                            }
                        }
                    }
                }

                // Select best reply per lane in exact reply order.
                for &(li, rep_start, rep_end, _) in &mb.lane_spans {
                    let lane = &mut lanes[li];
                    let gc = lane.cube.is_none_or(|c| c.gammons_count());
                    let replies = &mb.replies[rep_start..rep_end];
                    let best_i = if mode == EngineMode::Prob5Jan {
                        let mut best_i = 0usize;
                        let mut bv = 0.0_f32;
                        let mut bs = 0.0_f32;
                        let mut have = false;
                        for (i, &rep) in replies.iter().enumerate() {
                            let (v, sec) = if rep.is_terminal() {
                                let gr = rep.terminal_gr as i32;
                                (terminal_mover_value(mode, gr, gc), gr as f64)
                            } else {
                                let lf = mb.jan_leaves[rep.unique_idx as usize];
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
                                flip_scalar(mode, mb.vals[rep.unique_idx as usize])
                            };
                            if v > best_v {
                                best_v = v;
                                best_i = i;
                            }
                        }
                        best_i
                    };
                    lane.board = mb.all_boards[rep_start + best_i];
                }
            }

            t = t.saturating_add(1);
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn run_match_branches_microbatched<F>(
        &self,
        root_player: i32,
        specs: &[MatchBranchSpec],
        caches: &[BranchOpeningCache],
        config: &RolloutConfig,
        cancel: &CancelToken,
        mut on_batch: F,
    ) -> Result<(u32, bool, Vec<CandidateRolloutStats>), SearchError>
    where
        F: FnMut(u32, &[CandidateRolloutStats]),
    {
        let n_cands = specs.len();
        let total_trials = config.trials as usize;
        let mut acc = RolloutAccumulator::new(n_cands);
        if total_trials == 0 || n_cands == 0 {
            return Ok((0, false, acc.snapshot()));
        }
        if cancel.is_cancelled() {
            return Err(SearchError::Cancelled);
        }

        let mut scratch_guard = RolloutScratchGuard::checkout(self.model(), 1, false);
        let scratch = &mut scratch_guard.scratches[0];

        let trials_per_mb = (MICRO_BATCH_MAX_LANES / n_cands).clamp(1, MICRO_BATCH_MAX_LANES);
        let mut mb_out = vec![TrialOutcome::default(); trials_per_mb * n_cands];
        let mut cancelled = false;
        let mut t_idx = 0usize;
        let mut next_report = (config.batch_size as usize).min(total_trials);

        while t_idx < total_trials {
            if cancel.is_cancelled() {
                cancelled = true;
                break;
            }
            let take = trials_per_mb.min(next_report - t_idx);
            let dst = &mut mb_out[..take * n_cands];
            let res = if take * n_cands >= 2 {
                self.play_match_microbatch(
                    root_player,
                    specs,
                    caches,
                    t_idx as u32,
                    (t_idx + take) as u32,
                    config,
                    cancel,
                    scratch,
                    dst,
                )
            } else {
                self.play_match_trial(
                    root_player,
                    &specs[0],
                    &caches[0],
                    t_idx as u32,
                    config,
                    cancel,
                    scratch,
                )
                .map(|o| dst[0] = o)
            };

            match res {
                Ok(()) => {}
                Err(SearchError::Cancelled) => {
                    cancelled = true;
                    break;
                }
                Err(other) => return Err(other),
            }

            for off in 0..take {
                acc.push_trial(&dst[off * n_cands..(off + 1) * n_cands]);
            }
            t_idx += take;

            if t_idx == next_report {
                let snap = acc.snapshot();
                on_batch(acc.trials(), &snap);
                if cancel.is_cancelled() {
                    cancelled = true;
                    break;
                }
                next_report = (t_idx + config.batch_size as usize).min(total_trials);
            }
        }

        if cancelled && acc.trials() == 0 {
            return Err(SearchError::Cancelled);
        }
        let final_snap = acc.snapshot();
        Ok((acc.trials(), cancelled, final_snap))
    }

    #[allow(clippy::too_many_arguments)]
    fn play_match_microbatch(
        &self,
        root_player: i32,
        specs: &[MatchBranchSpec],
        caches: &[BranchOpeningCache],
        trial_start: u32,
        trial_end: u32,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
        out: &mut [TrialOutcome],
    ) -> Result<(), SearchError> {
        struct MatchLane {
            board: BoardState,
            ctx: MatchContext,
            pre_cube_at_start: bool,
            stream: TrialDiceStream,
            luck_sum: f64,
            ply0_r: Option<usize>,
            cand_idx: usize,
            done: bool,
        }

        let n_trials = (trial_end - trial_start) as usize;
        let n_cands = specs.len();
        let n_lanes = n_trials * n_cands;
        debug_assert_eq!(out.len(), n_lanes);
        debug_assert_eq!(config.playout_plies, 0);

        let mut lanes: Vec<MatchLane> = Vec::with_capacity(n_lanes);
        for t_off in 0..n_trials {
            let trial_idx = trial_start + t_off as u32;
            for (cand_idx, spec) in specs.iter().enumerate() {
                lanes.push(MatchLane {
                    board: spec.board,
                    ctx: spec.ctx,
                    pre_cube_at_start: spec.pre_cube_at_start,
                    stream: TrialDiceStream::new(config.seed, trial_idx, config.stratified),
                    luck_sum: 0.0,
                    ply0_r: None,
                    cand_idx,
                    done: false,
                });
            }
        }

        let met = self.met();
        let x = self.config().janowski_x;
        let board_sanity = self.config().board_sanity;
        let fold_enabled =
            self.config().cube_levels != CubeLevels::None && self.config().cube_fold;
        let bo_opt = self.bearoff_ref();

        let mut remaining = n_lanes;
        let mut t: u16 = 0;

        while remaining > 0 {
            if cancel.is_cancelled() {
                return Err(SearchError::Cancelled);
            }

            // 2. Terminal check FIRST + 3. Match-safe TIER_TS bearoff short-circuit.
            for (li, lane) in lanes.iter_mut().enumerate() {
                if lane.done {
                    continue;
                }
                if lane.board.is_game_over() {
                    let winner = lane.board.winner().expect("terminal board has winner");
                    let gr = lane.board.game_result();
                    let mover_mwc = if winner == lane.board.turn {
                        lane.ctx.terminal_win_mwc(gr, met)
                    } else {
                        lane.ctx.terminal_loss_mwc(gr, met)
                    };
                    let raw_val = if lane.board.turn == root_player {
                        mover_mwc
                    } else {
                        1.0 - mover_mwc
                    };
                    out[li] = TrialOutcome {
                        value: raw_val - lane.luck_sum,
                        raw_value: raw_val,
                        probs5: terminal_probs5_for_root(winner, root_player, gr),
                        plies_played: t,
                    };
                    lane.done = true;
                    remaining -= 1;
                    continue;
                }

                let pre_cube_now = t > 0 || lane.pre_cube_at_start;
                if !config.disable_playout_bearoff {
                    if let Some(bo) = bo_opt {
                        if let Some(p0) = bo.ts_win_prob(&lane.board) {
                            let p = [p0, 0.0, 0.0, 0.0, 0.0];
                            let mover_mwc = if pre_cube_now && fold_enabled {
                                match_janowski_mwc_folded(&p, &lane.ctx, met, x)
                            } else {
                                match_janowski_mwc(&p, &lane.ctx, met, x)
                            };
                            let raw_val = if lane.board.turn == root_player {
                                mover_mwc
                            } else {
                                1.0 - mover_mwc
                            };
                            out[li] = TrialOutcome {
                                value: raw_val - lane.luck_sum,
                                raw_value: raw_val,
                                probs5: probs5_to_root(p, lane.board.turn, root_player),
                                plies_played: t,
                            };
                            lane.done = true;
                            remaining -= 1;
                        }
                    }
                }
            }

            if remaining == 0 {
                break;
            }

            // 4. Truncation or safety-ply horizon check (coalesced).
            if config.truncate_plies.is_some_and(|lim| t >= lim) || t >= MAX_SAFETY_PLIES {
                let mb = &mut scratch.mb;
                mb.nn_indices.clear();
                mb.non_term_boards.clear();
                mb.feats.clear();
                for (li, lane) in lanes.iter().enumerate() {
                    if !lane.done {
                        mb.nn_indices.push(li);
                        mb.non_term_boards.push(lane.board);
                        push_encoded_board_196(&lane.board, &mut mb.feats);
                    }
                }
                eval_match_prob5_batch_safe(
                    self.model(),
                    &mb.non_term_boards,
                    &mb.feats,
                    bo_opt,
                    board_sanity,
                    &mut scratch.eval,
                    &mut mb.raw_out,
                    &mut scratch.match_compact_feats,
                    &mut scratch.match_compact_idx,
                    &mut mb.probs5,
                    &mut mb.handled_bo,
                );
                for (j, &li) in mb.nn_indices.iter().enumerate() {
                    let lane = &mut lanes[li];
                    let p = mb.probs5[j];
                    let pre_cube_now = t > 0 || lane.pre_cube_at_start;
                    let mover_mwc = if pre_cube_now && fold_enabled {
                        match_janowski_mwc_folded(&p, &lane.ctx, met, x)
                    } else {
                        match_janowski_mwc(&p, &lane.ctx, met, x)
                    };
                    let raw_val = if lane.board.turn == root_player {
                        mover_mwc
                    } else {
                        1.0 - mover_mwc
                    };
                    out[li] = TrialOutcome {
                        value: raw_val - lane.luck_sum,
                        raw_value: raw_val,
                        probs5: probs5_to_root(p, lane.board.turn, root_player),
                        plies_played: t,
                    };
                    lane.done = true;
                }
                break;
            }

            // 5. Pre-roll match cube decision (coalesced).
            if fold_enabled {
                let mb = &mut scratch.mb;
                mb.nn_indices.clear();
                mb.non_term_boards.clear();
                mb.feats.clear();

                let apply_match_dec = |lane: &mut MatchLane,
                                       dst: &mut TrialOutcome,
                                       remaining: &mut usize,
                                       v_dp: f64,
                                       offer: bool,
                                       take: bool| {
                    if offer {
                        if !take {
                            let raw_val = if lane.board.turn == root_player {
                                v_dp
                            } else {
                                1.0 - v_dp
                            };
                            *dst = TrialOutcome {
                                value: raw_val - lane.luck_sum,
                                raw_value: raw_val,
                                probs5: drop_probs5_for_root(lane.board.turn, root_player),
                                plies_played: t,
                            };
                            lane.done = true;
                            *remaining -= 1;
                        } else {
                            lane.ctx = lane.ctx.after_take();
                        }
                    }
                };

                for (li, lane) in lanes.iter_mut().enumerate() {
                    if lane.done {
                        continue;
                    }
                    let pre_cube_now = t > 0 || lane.pre_cube_at_start;
                    if !pre_cube_now || !lane.ctx.can_offer() {
                        continue;
                    }
                    let opening_cache = &caches[lane.cand_idx];
                    let cached_dec = if t == 0 {
                        opening_cache.ply0_cube
                    } else if t == 1 {
                        lane.ply0_r.and_then(|r0| opening_cache.ply1_cube[r0])
                    } else {
                        None
                    };
                    if let Some(dec) = cached_dec {
                        let v_dp = lane.ctx.drop_mwc(met);
                        let (offer, take) = match dec {
                            PreCubeDecision::NoDouble => (false, false),
                            PreCubeDecision::DoubleDrop => (true, false),
                            PreCubeDecision::DoubleTake => (true, true),
                        };
                        apply_match_dec(lane, &mut out[li], &mut remaining, v_dp, offer, take);
                        continue;
                    }
                    mb.nn_indices.push(li);
                    mb.non_term_boards.push(lane.board);
                    push_encoded_board_196(&lane.board, &mut mb.feats);
                }

                if !mb.nn_indices.is_empty() {
                    eval_match_prob5_batch_safe(
                        self.model(),
                        &mb.non_term_boards,
                        &mb.feats,
                        bo_opt,
                        board_sanity,
                        &mut scratch.eval,
                        &mut mb.raw_out,
                        &mut scratch.match_compact_feats,
                        &mut scratch.match_compact_idx,
                        &mut mb.probs5,
                        &mut mb.handled_bo,
                    );
                    for (j, &li) in mb.nn_indices.iter().enumerate() {
                        let lane = &mut lanes[li];
                        let p = &mb.probs5[j];
                        let v_nd = match_janowski_mwc(p, &lane.ctx, met, x);
                        let v_dt = match_janowski_mwc(p, &lane.ctx.after_take(), met, x);
                        let v_dp = lane.ctx.drop_mwc(met);
                        let (offer, take) = match_cube_decision(v_nd, v_dt, v_dp, true);
                        apply_match_dec(lane, &mut out[li], &mut remaining, v_dp, offer, take);
                    }
                }
            }

            if remaining == 0 {
                break;
            }

            // 6. Dice roll + VR or coalesced non-VR match playout.
            if t < config.vr_plies {
                for (li, lane) in lanes.iter_mut().enumerate() {
                    if lane.done {
                        continue;
                    }
                    let root_sign = if lane.board.turn == root_player {
                        1.0
                    } else {
                        -1.0
                    };
                    let (d1, d2) = lane.stream.next_dice();
                    let opp_ctx = lane.ctx.flipped();
                    let rolled_r = dice_index(d1, d2);
                    let opening_cache = &caches[lane.cand_idx];
                    let cached_vr = if t == 0 {
                        opening_cache.ply0_vr.as_deref()
                    } else if t == 1 {
                        lane.ply0_r
                            .and_then(|r0| opening_cache.ply1_vr[r0].as_deref())
                    } else {
                        None
                    };
                    if t == 0 {
                        lane.ply0_r = Some(rolled_r);
                    }

                    if let Some(entry) = cached_vr {
                        let v_actual = entry.v_roll[rolled_r];
                        let v_expected = entry.v_expected;
                        lane.luck_sum += root_sign * (v_actual - v_expected);
                        match entry.chosen[rolled_r] {
                            PlyOutcome::Terminal { gr } => {
                                let gr = gr as i32;
                                let winner = lane.board.turn;
                                let mover_mwc = lane.ctx.terminal_win_mwc(gr, met);
                                let raw_val = if winner == root_player {
                                    mover_mwc
                                } else {
                                    1.0 - mover_mwc
                                };
                                out[li] = TrialOutcome {
                                    value: raw_val - lane.luck_sum,
                                    raw_value: raw_val,
                                    probs5: terminal_probs5_for_root(winner, root_player, gr),
                                    plies_played: t + 1,
                                };
                                lane.done = true;
                                remaining -= 1;
                            }
                            PlyOutcome::NextBoard(next_board) => {
                                lane.board = next_board;
                                lane.ctx = opp_ctx;
                            }
                        }
                    } else {
                        expand21_dedup(&lane.board, &mut scratch.expand);
                        self.eval_match_expand_batch(&opp_ctx, fold_enabled, scratch);

                        let mut v_roll = [0.0_f64; 21];
                        let mut rolled_best_rep = ReplyRef::default();
                        for (r, slot) in v_roll.iter_mut().enumerate() {
                            if scratch.expand.roll_is_pass[r] {
                                let pass_u = scratch
                                    .expand
                                    .forced_pass_unique_idx
                                    .expect("forced pass must record unique_idx");
                                let mover_mwc = 1.0 - scratch.match_opp_mwc[pass_u as usize];
                                *slot = mover_mwc;
                                if r == rolled_r {
                                    rolled_best_rep = ReplyRef::non_terminal(pass_u);
                                }
                            } else {
                                let replies = scratch.expand.roll_replies(r);
                                let mut best_v = f64::NEG_INFINITY;
                                let mut best_rep = replies[0];
                                for &rep in replies {
                                    let v = if rep.is_terminal() {
                                        lane.ctx.terminal_win_mwc(rep.terminal_gr as i32, met)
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

                        let mut v_expected = 0.0_f64;
                        for r in 0..21 {
                            v_expected += DICE_WEIGHTS[r] * v_roll[r];
                        }
                        let v_actual = v_roll[rolled_r];
                        lane.luck_sum += root_sign * (v_actual - v_expected);

                        if rolled_best_rep.is_terminal() {
                            let gr = rolled_best_rep.terminal_gr as i32;
                            let winner = lane.board.turn;
                            let mover_mwc = lane.ctx.terminal_win_mwc(gr, met);
                            let raw_val = if winner == root_player {
                                mover_mwc
                            } else {
                                1.0 - mover_mwc
                            };
                            out[li] = TrialOutcome {
                                value: raw_val - lane.luck_sum,
                                raw_value: raw_val,
                                probs5: terminal_probs5_for_root(winner, root_player, gr),
                                plies_played: t + 1,
                            };
                            lane.done = true;
                            remaining -= 1;
                        } else {
                            lane.board =
                                scratch.expand.unique_boards[rolled_best_rep.unique_idx as usize];
                            lane.ctx = opp_ctx;
                        }
                    }
                }
            } else {
                // Non-VR fast match playout: coalesce all active lanes into ONE prob5 batch!
                let mb = &mut scratch.mb;
                mb.all_boards.clear();
                mb.replies.clear();
                mb.non_term_boards.clear();
                mb.feats.clear();
                mb.match_lane_spans.clear();

                for (li, lane) in lanes.iter_mut().enumerate() {
                    if lane.done {
                        continue;
                    }
                    let (d1, d2) = lane.stream.next_dice();
                    let opp_ctx = lane.ctx.flipped();
                    let n = get_legal_plays(&lane.board, d1, d2, &mut scratch.expand.plays);
                    if n == 0 {
                        lane.board = lane.board.switched_turn();
                        lane.ctx = opp_ctx;
                        continue;
                    }
                    if n == 1 {
                        lane.board = scratch.expand.plays[0].resulting_state;
                        lane.ctx = opp_ctx;
                        continue;
                    }
                    let rep_start = mb.replies.len();
                    mb.all_boards.reserve(n);
                    mb.replies.reserve(n);
                    for i in 0..n {
                        let rs = scratch.expand.plays[i].resulting_state;
                        mb.all_boards.push(rs);
                        if rs.is_game_over() {
                            mb.replies.push(ReplyRef::terminal(rs.game_result()));
                        } else {
                            let u_idx = mb.non_term_boards.len() as u32;
                            mb.non_term_boards.push(rs);
                            push_encoded_board_196(&rs, &mut mb.feats);
                            mb.replies.push(ReplyRef::non_terminal(u_idx));
                        }
                    }
                    mb.match_lane_spans.push((li, rep_start, mb.replies.len()));
                }

                if !mb.non_term_boards.is_empty() {
                    eval_match_prob5_batch_safe(
                        self.model(),
                        &mb.non_term_boards,
                        &mb.feats,
                        bo_opt,
                        board_sanity,
                        &mut scratch.eval,
                        &mut mb.raw_out,
                        &mut scratch.match_compact_feats,
                        &mut scratch.match_compact_idx,
                        &mut mb.probs5,
                        &mut mb.handled_bo,
                    );
                }

                for &(li, rep_start, rep_end) in &mb.match_lane_spans {
                    let lane = &mut lanes[li];
                    let opp_ctx = lane.ctx.flipped();
                    let mut best_v = f64::NEG_INFINITY;
                    let mut best_i = 0usize;
                    for (i, &rep) in mb.replies[rep_start..rep_end].iter().enumerate() {
                        let v = if rep.is_terminal() {
                            lane.ctx.terminal_win_mwc(rep.terminal_gr as i32, met)
                        } else {
                            let p = &mb.probs5[rep.unique_idx as usize];
                            let opp_mwc = if fold_enabled {
                                match_janowski_mwc_folded(p, &opp_ctx, met, x)
                            } else {
                                match_janowski_mwc(p, &opp_ctx, met, x)
                            };
                            1.0 - opp_mwc
                        };
                        if v > best_v {
                            best_v = v;
                            best_i = i;
                        }
                    }
                    lane.board = mb.all_boards[rep_start + best_i];
                    lane.ctx = opp_ctx;
                }
            }

            t = t.saturating_add(1);
        }

        Ok(())
    }

    // ── Money & DMP Single-Trial Playout Engine ──────────────────────

    #[allow(clippy::too_many_arguments)]
    fn play_money_trial(
        &self,
        root_player: i32,
        spec: &MoneyBranchSpec,
        opening_cache: &BranchOpeningCache,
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
        let mut ply0_r: Option<usize> = None;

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
                        let cached_dec = if t == 0 {
                            opening_cache.ply0_cube
                        } else if t == 1 {
                            ply0_r.and_then(|r0| opening_cache.ply1_cube[r0])
                        } else {
                            None
                        };
                        let (offer, take) = match cached_dec {
                            Some(PreCubeDecision::NoDouble) => (false, false),
                            Some(PreCubeDecision::DoubleDrop) => (true, false),
                            Some(PreCubeDecision::DoubleTake) => (true, true),
                            None => {
                                let persp = c.persp_for(board.turn);
                                let (v_nd, v_dt) = self.eval_money_cube_pair(
                                    &board,
                                    c,
                                    config.playout_plies,
                                    scratch,
                                );
                                money_cube_decision(v_nd, v_dt, persp, c.jacoby)
                            }
                        };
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
                let cached_vr = if t == 0 {
                    opening_cache.ply0_vr.as_deref()
                } else if t == 1 {
                    ply0_r.and_then(|r0| opening_cache.ply1_vr[r0].as_deref())
                } else {
                    None
                };
                if t == 0 {
                    ply0_r = Some(rolled_r);
                }

                if let Some(entry) = cached_vr {
                    let v_actual = entry.v_roll[rolled_r];
                    let v_expected = entry.v_expected;
                    if is_prob {
                        luck_sum += root_sign * (v_actual - v_expected);
                    } else {
                        luck_sum += root_sign * cube_mult * (v_actual - v_expected);
                    }

                    match entry.chosen[rolled_r] {
                        PlyOutcome::Terminal { gr } => {
                            let gr = gr as i32;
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
                        PlyOutcome::NextBoard(next_board) => {
                            board = next_board;
                        }
                    }
                } else {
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
                            let (best_v, best_rep) =
                                self.pick_best_money_reply(replies, gc, scratch);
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
                }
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

    /// Check bearoff short-circuit during money/DMP playout (`TIER_TS` / `TIER_HAZ`),
    /// using single-call `BearoffLookup::playout_eval` to avoid redundant `view_state`/`bo_rank`.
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
                let persp = c.persp_for(board.turn);
                let ev = bo.playout_eval(
                    board,
                    persp,
                    fold,
                    self.config().bearoff_hazard,
                    bo_scratch,
                )?;
                Some((ev.race_equity, [ev.win_prob, 0.0, 0.0, 0.0, 0.0]))
            }
            EngineMode::Prob5 if self.config().prob5_bearoff => {
                let p0 = bo.ts_win_prob(board)?;
                Some((2.0 * p0 - 1.0, [p0, 0.0, 0.0, 0.0, 0.0]))
            }
            EngineMode::Prob => {
                let p0 = bo.ts_win_prob(board)?;
                Some((p0, [p0, 0.0, 0.0, 0.0, 0.0]))
            }
            EngineMode::Equity => {
                let p0 = bo.ts_win_prob(board)?;
                Some((2.0 * p0 - 1.0, [p0, 0.0, 0.0, 0.0, 0.0]))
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
                encode_board_196(board, &mut feat);
                let mut out = [0.0f32; 1];
                self.model()
                    .forward_single(&feat, &mut out, &mut scratch.eval);
                let v = out[0] as f64;
                (v, [v.clamp(0.0, 1.0), 0.0, 0.0, 0.0, 0.0])
            }
            EngineMode::Equity => {
                let mut feat = [0.0f32; NUM_FEATURES_196];
                encode_board_196(board, &mut feat);
                let mut out = [0.0f32; 1];
                self.model()
                    .forward_single(&feat, &mut out, &mut scratch.eval);
                let v = out[0] as f64;
                (v, [((v + 1.0) * 0.5).clamp(0.0, 1.0), 0.0, 0.0, 0.0, 0.0])
            }
            EngineMode::Prob5 => {
                if cfg.prob5_bearoff {
                    if let Some(bo) = bo {
                        if let Some((p, is_ts)) = bo.exact_prob5_with_ts(board) {
                            return if is_ts {
                                (2.0 * p[0] - 1.0, p)
                            } else {
                                (bgc_jan_cubeless_equity(&p), p)
                            };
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
                    if let Some(ev) = bo.playout_eval(
                        board,
                        persp,
                        allow_fold,
                        cfg.bearoff_hazard,
                        &mut scratch.bearoff,
                    ) {
                        return (ev.race_equity, [ev.win_prob, 0.0, 0.0, 0.0, 0.0]);
                    }
                }
                let mut feat = [0.0f32; NUM_FEATURES_196];
                encode_board_196(board, &mut feat);
                let ctx = [CubeContext::new(
                    persp,
                    allow_fold && c.can_offer(board.turn),
                )];
                let mut out = [0.0f32; 1];
                self.model()
                    .forward_cubeful_contexts(&feat, &ctx, &mut out, &mut scratch.eval);
                let mut val = out[0] as f64;
                if cfg.clamp_cubeful_leaves {
                    val = clamp_cubeful_leaf_board(val, board, c.gammons_count());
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
                    if let Some(ev) = bo.jan_leaf_eval(
                        board,
                        Some(persp),
                        fold,
                        cfg.bearoff_hazard,
                        &mut scratch.bearoff,
                    ) {
                        return match ev {
                            BearoffJanEval::Exact { eqs, win_prob, .. } => {
                                (eqs[persp as usize], [win_prob, 0.0, 0.0, 0.0, 0.0])
                            }
                            BearoffJanEval::Probs5(p) => {
                                let v = if fold {
                                    bgc_jan_equity_folded(
                                        &p,
                                        persp_to_c(persp),
                                        cfg.janowski_x,
                                        c.jacoby,
                                    )
                                } else {
                                    bgc_jan_equity(&p, persp_to_c(persp), cfg.janowski_x, c.jacoby)
                                };
                                (v, p)
                            }
                        };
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
                encode_board_196(board, &mut feat);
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
                    w_nd = clamp_cubeful_leaf_board(w_nd, board, cube.gammons_count());
                    w_at = clamp_cubeful_leaf_board(w_at, board, true);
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

    #[allow(clippy::too_many_arguments)]
    fn play_match_trial(
        &self,
        root_player: i32,
        spec: &MatchBranchSpec,
        opening_cache: &BranchOpeningCache,
        trial_idx: u32,
        config: &RolloutConfig,
        cancel: &CancelToken,
        scratch: &mut RolloutScratch,
    ) -> Result<TrialOutcome, SearchError> {
        let mut board = spec.board;
        let mut ctx = spec.ctx;
        let mut stream = TrialDiceStream::new(config.seed, trial_idx, config.stratified);
        let mut luck_sum = 0.0_f64;
        let mut ply0_r: Option<usize> = None;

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
                let v_dp = ctx.drop_mwc(met);
                let cached_dec = if t == 0 {
                    opening_cache.ply0_cube
                } else if t == 1 {
                    ply0_r.and_then(|r0| opening_cache.ply1_cube[r0])
                } else {
                    None
                };
                let (offer, take) = match cached_dec {
                    Some(PreCubeDecision::NoDouble) => (false, false),
                    Some(PreCubeDecision::DoubleDrop) => (true, false),
                    Some(PreCubeDecision::DoubleTake) => (true, true),
                    None => {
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
                        match_cube_decision(v_nd, v_dt, v_dp, true)
                    }
                };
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
                let cached_vr = if t == 0 {
                    opening_cache.ply0_vr.as_deref()
                } else if t == 1 {
                    ply0_r.and_then(|r0| opening_cache.ply1_vr[r0].as_deref())
                } else {
                    None
                };
                if t == 0 {
                    ply0_r = Some(rolled_r);
                }

                if let Some(entry) = cached_vr {
                    let v_actual = entry.v_roll[rolled_r];
                    let v_expected = entry.v_expected;
                    luck_sum += root_sign * (v_actual - v_expected);

                    match entry.chosen[rolled_r] {
                        PlyOutcome::Terminal { gr } => {
                            let gr = gr as i32;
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
                        PlyOutcome::NextBoard(next_board) => {
                            board = next_board;
                            ctx = opp_ctx;
                        }
                    }
                } else {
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
                }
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
            &mut scratch.match_compact_feats,
            &mut scratch.match_compact_idx,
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
            &mut scratch.match_compact_feats,
            &mut scratch.match_compact_idx,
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
            &mut scratch.match_compact_feats,
            &mut scratch.match_compact_idx,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::met::MatchCubeOwner;
    use puretd_nn::bgnv::{Activation, OutputMode};
    use puretd_sys::board_initial;

    fn make_test_model(
        encoder_name: &str,
        in_dim: usize,
        hidden: &[usize],
        mode: OutputMode,
        seed: u64,
    ) -> Arc<Model> {
        let mut s = seed;
        let mut next_f32 = || {
            s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^= z >> 31;
            (((z >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.2
        };
        let out_dim = mode.output_dim();
        let mut dims = Vec::with_capacity(hidden.len() + 2);
        dims.push(in_dim);
        dims.extend_from_slice(hidden);
        dims.push(out_dim);
        let mut ws = Vec::new();
        let mut bs = Vec::new();
        for pair in dims.windows(2) {
            ws.push((0..pair[0] * pair[1]).map(|_| next_f32()).collect());
            bs.push((0..pair[1]).map(|_| next_f32()).collect());
        }
        Arc::new(
            Model::from_parts(
                encoder_name,
                in_dim,
                Activation::Relu,
                mode,
                hidden.to_vec(),
                &ws,
                &bs,
            )
            .expect("synthetic model"),
        )
    }

    #[test]
    fn opening_vr_cache_is_zero_ulp_bit_exact_money_and_match() {
        let board = board_initial();
        let cancel = CancelToken::new();
        let cfg = RolloutConfig {
            trials: 72,
            batch_size: 36,
            truncate_plies: Some(4),
            vr_plies: 4,
            playout_plies: 0,
            stratified: true,
            seed: DEFAULT_ROLLOUT_SEED,
            threads: 1,
            disable_playout_bearoff: false,
        };

        // 1. Money Cubeful (shared NoDouble / DoubleTake ply-0 + ply-1 cache).
        let cf_model = make_test_model(
            "cubeful_perspective196",
            200,
            &[32, 32],
            OutputMode::Equity,
            101,
        );
        let cf_eng = Engine::from_model(cf_model, EngineMode::Cubeful).unwrap();
        let cube = CubeState::centered(true);
        let specs = [
            MoneyBranchSpec {
                board,
                cube: Some(cube),
                cube_mult: 1.0,
                pre_cube_at_start: false,
            },
            MoneyBranchSpec {
                board,
                cube: Some(cube.after_take(board.turn)),
                cube_mult: 2.0,
                pre_cube_at_start: false,
            },
        ];
        let caches = cf_eng
            .build_money_opening_caches(&specs, &cfg, &cancel)
            .unwrap();
        assert!(caches[0].ply0_vr.is_some());
        assert!(caches[1].ply0_vr.is_some());
        assert!(caches[0].ply1_vr.iter().any(Option::is_some));

        let empty = BranchOpeningCache::empty();
        let mut guard = RolloutScratchGuard::checkout(cf_eng.model(), 1, false);
        let scratch = &mut guard.scratches[0];
        for (bi, spec) in specs.iter().enumerate() {
            for trial in 0..36u32 {
                let got = cf_eng
                    .play_money_trial(board.turn, spec, &caches[bi], trial, &cfg, &cancel, scratch)
                    .unwrap();
                let exp = cf_eng
                    .play_money_trial(board.turn, spec, &empty, trial, &cfg, &cancel, scratch)
                    .unwrap();
                assert_eq!(got.value.to_bits(), exp.value.to_bits());
                assert_eq!(got.raw_value.to_bits(), exp.raw_value.to_bits());
                assert_eq!(got.plies_played, exp.plies_played);
                for j in 0..5 {
                    assert_eq!(got.probs5[j].to_bits(), exp.probs5[j].to_bits());
                }
            }
        }

        // 2. Match Prob5Jan (shared NoDouble / DoubleTake ply-0 + ply-1 cache).
        let p5_model = make_test_model("perspective196", 196, &[32, 32], OutputMode::Prob5, 202);
        let p5_eng = Engine::from_model(p5_model, EngineMode::Prob5Jan).unwrap();
        let ctx = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);
        let mspecs = [
            MatchBranchSpec {
                board,
                ctx,
                pre_cube_at_start: false,
            },
            MatchBranchSpec {
                board,
                ctx: ctx.after_take(),
                pre_cube_at_start: false,
            },
        ];
        let mcaches = p5_eng
            .build_match_opening_caches(&mspecs, &cfg, &cancel)
            .unwrap();
        assert!(mcaches[0].ply0_vr.is_some());
        assert!(mcaches[1].ply0_vr.is_some());
        assert!(mcaches[0].ply1_vr.iter().any(Option::is_some));

        let mut mguard = RolloutScratchGuard::checkout(p5_eng.model(), 1, false);
        let mscratch = &mut mguard.scratches[0];
        for (bi, spec) in mspecs.iter().enumerate() {
            for trial in 0..36u32 {
                let got = p5_eng
                    .play_match_trial(board.turn, spec, &mcaches[bi], trial, &cfg, &cancel, mscratch)
                    .unwrap();
                let exp = p5_eng
                    .play_match_trial(board.turn, spec, &empty, trial, &cfg, &cancel, mscratch)
                    .unwrap();
                assert_eq!(got.value.to_bits(), exp.value.to_bits());
                assert_eq!(got.raw_value.to_bits(), exp.raw_value.to_bits());
                assert_eq!(got.plies_played, exp.plies_played);
                for j in 0..5 {
                    assert_eq!(got.probs5[j].to_bits(), exp.probs5[j].to_bits());
                }
            }
        }
    }

    #[test]
    fn lockstep_microbatch_is_zero_ulp_bit_identical_all_modes_and_match() {
        let board = board_initial();
        let cancel = CancelToken::new();
        let cfg = RolloutConfig {
            trials: 36,
            batch_size: 18,
            truncate_plies: Some(10),
            vr_plies: 4,
            playout_plies: 0,
            stratified: true,
            seed: DEFAULT_ROLLOUT_SEED ^ 0x55AA,
            threads: 1,
            disable_playout_bearoff: false,
        };

        // 1. All 5 money/DMP modes (including Cubeful & Prob5Jan cube rollouts with 2 branches).
        let money_cases = [
            (
                EngineMode::Prob,
                make_test_model("perspective196", 196, &[32, 32], OutputMode::Probability, 11),
                None,
                false,
            ),
            (
                EngineMode::Equity,
                make_test_model("perspective196", 196, &[32, 32], OutputMode::Equity, 22),
                None,
                false,
            ),
            (
                EngineMode::Prob5,
                make_test_model("perspective196", 196, &[32, 32], OutputMode::Prob5, 33),
                None,
                false,
            ),
            (
                EngineMode::Cubeful,
                make_test_model("cubeful_perspective196", 200, &[32, 32], OutputMode::Equity, 44),
                Some(CubeState::centered(true)),
                true,
            ),
            (
                EngineMode::Prob5Jan,
                make_test_model("perspective196", 196, &[32, 32], OutputMode::Prob5, 55),
                Some(CubeState::centered(true)),
                true,
            ),
        ];

        for (mode, model, cube, test_cube_pair) in money_cases {
            let eng = Engine::from_model(model, mode).unwrap();
            let specs = if test_cube_pair {
                let c = cube.unwrap();
                vec![
                    MoneyBranchSpec {
                        board,
                        cube: Some(c),
                        cube_mult: 1.0,
                        pre_cube_at_start: false,
                    },
                    MoneyBranchSpec {
                        board,
                        cube: Some(c.after_take(board.turn)),
                        cube_mult: 2.0,
                        pre_cube_at_start: false,
                    },
                ]
            } else {
                vec![MoneyBranchSpec {
                    board,
                    cube,
                    cube_mult: 1.0,
                    pre_cube_at_start: true,
                }]
            };
            let caches = eng.build_money_opening_caches(&specs, &cfg, &cancel).unwrap();
            let mut guard = RolloutScratchGuard::checkout(eng.model(), 1, false);
            let scratch = &mut guard.scratches[0];

            let n_cands = specs.len();
            let mut mb_out = vec![TrialOutcome::default(); 8 * n_cands];
            eng.play_money_microbatch(
                board.turn,
                &specs,
                &caches,
                0,
                8,
                &cfg,
                &cancel,
                scratch,
                &mut mb_out,
            )
            .unwrap();

            for t in 0..8usize {
                for c_idx in 0..n_cands {
                    let exp = eng
                        .play_money_trial(
                            board.turn,
                            &specs[c_idx],
                            &caches[c_idx],
                            t as u32,
                            &cfg,
                            &cancel,
                            scratch,
                        )
                        .unwrap();
                    let got = mb_out[t * n_cands + c_idx];
                    assert_eq!(got.value.to_bits(), exp.value.to_bits(), "{mode:?} t={t} c={c_idx}");
                    assert_eq!(got.raw_value.to_bits(), exp.raw_value.to_bits());
                    assert_eq!(got.plies_played, exp.plies_played);
                    for j in 0..5 {
                        assert_eq!(got.probs5[j].to_bits(), exp.probs5[j].to_bits());
                    }
                }
            }
        }

        // 2. Match play (2-branch cube rollout).
        let p5_model = make_test_model("perspective196", 196, &[32, 32], OutputMode::Prob5, 77);
        let p5_eng = Engine::from_model(p5_model, EngineMode::Prob5Jan).unwrap();
        let ctx = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);
        let mspecs = [
            MatchBranchSpec {
                board,
                ctx,
                pre_cube_at_start: false,
            },
            MatchBranchSpec {
                board,
                ctx: ctx.after_take(),
                pre_cube_at_start: false,
            },
        ];
        let mcaches = p5_eng
            .build_match_opening_caches(&mspecs, &cfg, &cancel)
            .unwrap();
        let mut mguard = RolloutScratchGuard::checkout(p5_eng.model(), 1, false);
        let mscratch = &mut mguard.scratches[0];
        let mut mmb_out = vec![TrialOutcome::default(); 8 * 2];
        p5_eng
            .play_match_microbatch(
                board.turn,
                &mspecs,
                &mcaches,
                0,
                8,
                &cfg,
                &cancel,
                mscratch,
                &mut mmb_out,
            )
            .unwrap();
        for t in 0..8usize {
            for c_idx in 0..2 {
                let exp = p5_eng
                    .play_match_trial(
                        board.turn,
                        &mspecs[c_idx],
                        &mcaches[c_idx],
                        t as u32,
                        &cfg,
                        &cancel,
                        mscratch,
                    )
                    .unwrap();
                let got = mmb_out[t * 2 + c_idx];
                assert_eq!(got.value.to_bits(), exp.value.to_bits(), "match t={t} c={c_idx}");
                assert_eq!(got.raw_value.to_bits(), exp.raw_value.to_bits());
                assert_eq!(got.plies_played, exp.plies_played);
                for j in 0..5 {
                    assert_eq!(got.probs5[j].to_bits(), exp.probs5[j].to_bits());
                }
            }
        }
    }
}
