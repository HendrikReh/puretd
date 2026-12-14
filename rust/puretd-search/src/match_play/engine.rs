//! Phase 4 Match-Play Expectimax Search (`prob5` + MET + Janowski at `0..=MAX_DEPTH` ply).
//!
//! Shares a single `prob5` neural-network batch forward across all reachable
//! `(cube_value, cube_owner)` match contexts (`MAX_MATCH_CTXS = 8`), integrates with
//! the 32 MB deterministic [`crate::TranspositionCache`] via `MatchContext::ctx_tag()`
//! and `MatchEquityTable::id_hash()`, executes flat `rayon` worklists across
//! `(root_cand, roll, kept_child)` with fixed `0..21` `f64` reduction (0-ULP bit-exact
//! across cache ON/OFF and 1 vs 10 threads), and enforces match-safe bearoff routing
//! (`ts_win_prob` / `exact_probs5` only — never money-only `race_equity` / `TIER_HAZ`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Mutex, OnceLock};

use puretd_nn::{flip_prob5_f64, EvalScratch, Model, BASE_FEATURES_196};
use puretd_sys::{BoardState, Play};
use rayon::prelude::*;

use crate::bearoff::lookup::BearoffLookup;
use crate::expectimax::cache::{CacheKey, CacheValue};
use crate::expectimax::engine::{Engine, MAX_DEPTH};
use crate::expectimax::expand::{
    expand21_dedup, expand_roll_root, pack_board, pack_hash, ExpandScratch, DICE_WEIGHTS,
};
use crate::expectimax::leaves::{eval_prob5_net_single, prob5_postprocess_board};
use crate::expectimax::types::{
    filter_hash, AnalysisPreset, CubeLevels, EngineMode, MoveFilter, SearchError,
};
use crate::match_play::met::{
    fold_match_cube, match_cube_decision, match_janowski_mwc, match_janowski_mwc_folded,
    mwc_to_emg_unit, MatchContext,
};
use crate::parallel::CancelToken;

/// Maximum simultaneous match contexts evaluated in a single `V`/`W` node.
///
/// At `d <= 2`, at most 4 `(cube_value, cube_owner)` contexts are reachable; at `d == 3`,
/// at most 8 contexts are reachable (fits cleanly in a `u8` bitmask).
pub const MAX_MATCH_CTXS: usize = 8;

/// One scored legal checker play in match play (mover's view).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchScoredMove {
    /// Index in `get_legal_plays` order.
    pub index: usize,
    /// Legal play metadata + resulting board state.
    pub play: Play,
    /// Resulting `BoardState` (turn switched to opponent).
    pub state: BoardState,
    /// Match winning chance (`mwc ∈ [0.0, 1.0]`) from the mover's view.
    pub mwc: f64,
    /// Normalized match equity (`2.0 * mwc - 1.0 ∈ [-1.0, +1.0]`).
    pub equity: f64,
    /// 5-outcome probabilities from mover's view when available (0-ply, terminal, or `TIER_TS`).
    pub probs5: Option<[f64; 5]>,
    /// Depth at which this move was evaluated (`0..=MAX_DEPTH`).
    pub depth: u8,
}

/// Match-play cube evaluation and action decision (on-roll player's view).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchCubeDecision {
    pub offer_double: bool,
    pub take: bool,
    /// Post-cube no-double MWC (`W(board, ctx, depth)`).
    pub v_nd_mwc: f64,
    /// Post-cube double/take MWC (`W(board, ctx.after_take(), depth)`), or `f64::NAN` if `!can_offer`.
    pub v_dt_mwc: f64,
    /// Drop MWC (`ctx.drop_mwc(&met)`).
    pub v_dp_mwc: f64,
    pub depth: u8,
}

/// Progressive depth update emitted by streaming match-play analysis APIs.
#[derive(Debug, Clone, PartialEq)]
pub struct MatchDepthUpdate {
    pub depth: u8,
    pub moves: Vec<MatchScoredMove>,
    pub cube: Option<MatchCubeDecision>,
}

/// Per-depth reusable scratch space for recursive match `W`/`V` expansion.
pub(crate) struct MatchDepthScratch {
    expand: ExpandScratch,
    raw_out: Vec<f32>,
    compact_feats: Vec<f32>,
    compact_idx: Vec<usize>,
    probs5: Vec<[f64; 5]>,
    leaf_mover_mwc: Vec<f64>,
    roll_scores: Vec<f64>,
    roll_term: Vec<bool>,
    roll_keep: [Vec<bool>; MAX_MATCH_CTXS],
    filter_order: Vec<usize>,
    kept_children: Vec<(u32, u8)>,
    kept_vals: Vec<[f64; MAX_MATCH_CTXS]>,
}

impl MatchDepthScratch {
    fn new() -> Self {
        Self {
            expand: ExpandScratch::new(),
            raw_out: Vec::with_capacity(1024 * 5),
            compact_feats: Vec::new(),
            compact_idx: Vec::new(),
            probs5: Vec::with_capacity(1024),
            leaf_mover_mwc: Vec::with_capacity(1024 * MAX_MATCH_CTXS),
            roll_scores: Vec::with_capacity(256),
            roll_term: Vec::with_capacity(256),
            roll_keep: std::array::from_fn(|_| Vec::with_capacity(256)),
            filter_order: Vec::with_capacity(256),
            kept_children: Vec::with_capacity(64),
            kept_vals: Vec::with_capacity(64),
        }
    }
}

/// Reusable per-worker scratch memory for match-play search (pooled on [`Engine`]).
pub(crate) struct MatchWorkerScratch {
    eval: EvalScratch,
    depths: Vec<MatchDepthScratch>,
}

impl MatchWorkerScratch {
    fn new(model: &Model) -> Self {
        let mut depths = Vec::with_capacity(MAX_DEPTH + 1);
        depths.push(MatchDepthScratch::new());
        Self {
            eval: EvalScratch::new(model),
            depths,
        }
    }
}

#[inline]
fn ensure_match_depths(depths: &mut Vec<MatchDepthScratch>, needed: usize) {
    while depths.len() < needed {
        depths.push(MatchDepthScratch::new());
    }
}

/// RAII guard returning checked-out [`MatchWorkerScratch`] instances to `Engine::match_scratch_pool`.
struct MatchScratchGuard<'a> {
    pool: &'a Mutex<Vec<MatchWorkerScratch>>,
    scratches: Vec<MatchWorkerScratch>,
}

impl<'a> MatchScratchGuard<'a> {
    fn checkout(pool: &'a Mutex<Vec<MatchWorkerScratch>>, model: &Model, count: usize) -> Self {
        let mut scratches = Vec::with_capacity(count);
        if let Ok(mut guard) = pool.lock() {
            while scratches.len() < count {
                if let Some(s) = guard.pop() {
                    scratches.push(s);
                } else {
                    break;
                }
            }
        }
        while scratches.len() < count {
            scratches.push(MatchWorkerScratch::new(model));
        }
        Self { pool, scratches }
    }
}

impl Drop for MatchScratchGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.pool.lock() {
            guard.append(&mut self.scratches);
        }
    }
}

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn check_cancel(cancel: Option<&CancelToken>) -> Result<(), SearchError> {
    if cancel.is_some_and(CancelToken::is_cancelled) {
        Err(SearchError::Cancelled)
    } else {
        Ok(())
    }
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
fn terminal_probs5_win(gr: i32) -> [f64; 5] {
    [
        1.0,
        if gr >= 2 { 1.0 } else { 0.0 },
        if gr >= 3 { 1.0 } else { 0.0 },
        0.0,
        0.0,
    ]
}

/// Evaluate a single non-terminal board to `prob5` `[p_w, p_wg, p_wbg, p_lg, p_lbg]`
/// using match-safe bearoff routing (`ts_win_prob` -> `[P, 0, 0, 0, 0]`, else `exact_probs5`,
/// else NN + `prob5_postprocess`). NEVER calls `race_equity` or `race_cube_values`.
#[inline]
fn eval_match_prob5_single(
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

/// Shared only for the lifetime of a single wide, 2-ply search. Each slot
/// publishes one immutable board and its five clamped network outputs.
/// Hash collisions and races are misses. No match or cube value is cached.
type LeafTable = [OnceLock<([u64; 4], [f32; 5])>];

// Keep small searches allocation-free. The largest pilot positions have
// 350–635 tasks. Cap temporary storage at 2^18 entries (14 MiB per search).
const LEAF_TABLE_MIN_TASKS: usize = 256;
const LEAF_TABLE_SIZE: usize = 1 << 18;

/// Evaluate all unique non-terminal boards, resolving exact bearoffs first.
fn eval_match_prob5_batch(
    model: &Model,
    bearoff: Option<&dyn BearoffLookup>,
    board_sanity: bool,
    eval_scratch: &mut EvalScratch,
    cur: &mut MatchDepthScratch,
    table: Option<&LeafTable>,
) {
    let boards = &cur.expand.unique_boards;
    let feats = &cur.expand.feats196;
    let n = boards.len();
    cur.probs5.resize(n, [0.0; 5]);
    let slot = |i: usize| {
        let t = table?;
        let key = cur.expand.unique_keys[i];
        Some((key, &t[pack_hash(&key) as usize & (t.len() - 1)]))
    };
    let pending = &mut cur.compact_idx;
    pending.clear();
    for (i, b) in boards.iter().enumerate() {
        if let Some((p, _)) = bearoff.and_then(|bo| bo.exact_prob5_with_ts(b)) {
            cur.probs5[i] = p;
            continue;
        }
        if let Some((key, entry)) = slot(i) {
            if let Some((stored, p)) = entry.get() {
                if key == *stored {
                    cur.probs5[i] = p.map(f64::from);
                    continue;
                }
            }
        }
        pending.push(i);
    }
    if pending.is_empty() {
        return;
    }
    let inputs = if pending.len() == n {
        feats
    } else {
        cur.compact_feats.clear();
        for &i in pending.iter() {
            cur.compact_feats
                .extend_from_slice(&feats[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196]);
        }
        &cur.compact_feats
    };
    cur.raw_out.resize(pending.len() * 5, 0.0);
    model.forward_match_batch(inputs, &mut cur.raw_out, eval_scratch);
    for (&i, &raw) in pending.iter().zip(cur.raw_out.as_chunks::<5>().0) {
        let sanity = board_sanity.then_some(&boards[i]);
        let (p, _) = prob5_postprocess_board(raw, sanity);
        cur.probs5[i] = p.map(f64::from);
        if let Some((key, entry)) = slot(i) {
            let _ = entry.set((key, p));
        }
    }
}

/// Deduplicated closure of `req_ctxs` for `V(board, req_ctxs, d >= 1)`:
/// includes `ctx.after_take()` for every context that can legally offer a double
/// when `fold_cube == true`.
struct MatchClosure {
    w_ctxs: [MatchContext; MAX_MATCH_CTXS],
    w_len: usize,
    nd_slot: [usize; MAX_MATCH_CTXS],
    at_slot: [Option<usize>; MAX_MATCH_CTXS],
}

fn build_match_closure(req_ctxs: &[MatchContext], fold_cube: bool) -> MatchClosure {
    let mut w_ctxs = [MatchContext::dmp(); MAX_MATCH_CTXS];
    let mut w_len = 0usize;
    let mut nd_slot = [0usize; MAX_MATCH_CTXS];
    let mut at_slot = [None; MAX_MATCH_CTXS];

    let mut intern = |c: MatchContext| -> usize {
        for (idx, existing) in w_ctxs.iter().enumerate().take(w_len) {
            if *existing == c {
                return idx;
            }
        }
        let idx = w_len;
        assert!(
            idx < MAX_MATCH_CTXS,
            "match context closure exceeded MAX_MATCH_CTXS ({MAX_MATCH_CTXS})"
        );
        w_ctxs[idx] = c;
        w_len += 1;
        idx
    };

    for (i, &c) in req_ctxs.iter().enumerate() {
        nd_slot[i] = intern(c);
    }
    if fold_cube {
        for (i, &c) in req_ctxs.iter().enumerate() {
            if c.can_offer() {
                at_slot[i] = Some(intern(c.after_take()));
            }
        }
    }

    MatchClosure {
        w_ctxs,
        w_len,
        nd_slot,
        at_slot,
    }
}

/// One entry in a roll's reply list for parallel `d >= 2` reduction (preserving exact reply order).
#[derive(Clone, Copy)]
enum MatchPlanEntry {
    Terminal { gr: u8 },
    Child { task_idx: usize, ctx_mask: u8 },
}

/// One flat parallel child task (`V(child, sub_ctxs, d - 1)`).
#[derive(Clone, Copy)]
struct MatchFlatChildTask {
    board: BoardState,
    sub_ctxs: [MatchContext; MAX_MATCH_CTXS],
    sub_map: [u8; MAX_MATCH_CTXS],
    sub_len: u8,
    depth_child: u8,
}

/// Result of one `MatchFlatChildTask` (flipped to parent mover's view, indexed by `miss_idx`).
#[derive(Clone, Copy, Default)]
struct MatchFlatTaskResult {
    vals: [f64; MAX_MATCH_CTXS],
}

/// Pre-screened level-1 plan for one `W(board, ctxs, d >= 2)` node so all kept children
/// across 21 rolls (and across multiple root candidates) execute in one flat `rayon` worklist.
struct MatchL1Plan {
    board: BoardState,
    depth: u8,
    out_vals: [f64; MAX_MATCH_CTXS],
    n_miss: usize,
    miss_orig: [usize; MAX_MATCH_CTXS],
    miss_ctxs: [MatchContext; MAX_MATCH_CTXS],
    miss_tags: [u64; MAX_MATCH_CTXS],
    fhash: u64,
    chash: u64,
    roll_is_pass: [bool; 21],
    pass_task_idx: Option<usize>,
    roll_offsets: [usize; 22],
    entries: Vec<MatchPlanEntry>,
}

enum MatchCandPlanState {
    Immediate(f64),
    Planned(Box<MatchPlannedCand>),
}

struct MatchPlannedCand {
    plan: MatchL1Plan,
    closure: MatchClosure,
    opp_ctx: MatchContext,
}

impl Engine {
    #[inline]
    fn require_match_mode(&self) -> Result<(), SearchError> {
        if matches!(self.mode(), EngineMode::Prob5 | EngineMode::Prob5Jan) {
            Ok(())
        } else {
            Err(SearchError::UnsupportedMode)
        }
    }

    #[inline]
    fn check_match_depth(plies: u8) -> Result<(), SearchError> {
        if (plies as usize) > MAX_DEPTH {
            Err(SearchError::UnsupportedDepth(plies))
        } else {
            Ok(())
        }
    }

    #[inline]
    fn match_fold_enabled(&self) -> bool {
        self.config().cube_levels != CubeLevels::None && self.config().cube_fold
    }

    #[inline]
    fn match_config_hash(&self) -> u64 {
        let base = self
            .config()
            .config_hash(EngineMode::Prob5, self.bearoff().is_some());
        let h = mix64(base ^ 0x4D41_5443_485F_4346); // "MATCH_CF"
        mix64(h ^ self.met().id_hash())
    }

    #[inline]
    fn match_cache_get(
        &self,
        board: &BoardState,
        depth: u8,
        ctx_tag: u64,
        fhash: u64,
        chash: u64,
    ) -> Option<f64> {
        let cache = self.cache_ref();
        if !cache.is_enabled() || depth == 0 {
            return None;
        }
        let key = CacheKey::new(board, false, depth, ctx_tag, fhash, chash);
        match cache.get(&key)? {
            CacheValue::Scalar(v) => Some(v),
            _ => None,
        }
    }

    #[inline]
    fn match_cache_put(
        &self,
        board: &BoardState,
        depth: u8,
        ctx_tag: u64,
        fhash: u64,
        chash: u64,
        val: f64,
    ) {
        let cache = self.cache_ref();
        if !cache.is_enabled() || depth == 0 {
            return;
        }
        let key = CacheKey::new(board, false, depth, ctx_tag, fhash, chash);
        cache.put(&key, CacheValue::Scalar(val));
    }

    // ── Public Match W / V Evaluation APIs ───────────────────────────

    /// Post-cube match evaluation `W(board, ctx, plies)` returning MWC (`[0, 1]`)
    /// from `board.turn`'s view (`0..=MAX_DEPTH`).
    pub fn eval_match_post_cube(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        plies: u8,
    ) -> Result<f64, SearchError> {
        self.eval_match_post_cube_inner(board, ctx, plies, self.config().level1_filter, None)
    }

    /// Cancellable post-cube match evaluation `W(board, ctx, plies)` returning MWC.
    pub fn eval_match_post_cube_cancellable(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        plies: u8,
        cancel: &CancelToken,
    ) -> Result<f64, SearchError> {
        self.eval_match_post_cube_inner(
            board,
            ctx,
            plies,
            self.config().level1_filter,
            Some(cancel),
        )
    }

    /// Pre-cube match evaluation `V(board, ctx, plies)` returning MWC (`[0, 1]`)
    /// from `board.turn`'s view (`0..=MAX_DEPTH`).
    pub fn eval_match_pre_cube(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        plies: u8,
    ) -> Result<f64, SearchError> {
        self.eval_match_pre_cube_inner(board, ctx, plies, self.config().level1_filter, None)
    }

    /// Cancellable pre-cube match evaluation `V(board, ctx, plies)` returning MWC.
    pub fn eval_match_pre_cube_cancellable(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        plies: u8,
        cancel: &CancelToken,
    ) -> Result<f64, SearchError> {
        self.eval_match_pre_cube_inner(board, ctx, plies, self.config().level1_filter, Some(cancel))
    }

    fn eval_match_post_cube_inner(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        plies: u8,
        level1_filter: MoveFilter,
        cancel: Option<&CancelToken>,
    ) -> Result<f64, SearchError> {
        self.require_match_mode()?;
        Self::check_match_depth(plies)?;
        validate_match_ctx(&ctx)?;
        check_cancel(cancel)?;
        let mut guard = MatchScratchGuard::checkout(self.match_scratch_pool(), self.model(), 1);
        let vals = self.eval_match_post_cube_entry(
            board,
            &[ctx],
            plies,
            level1_filter,
            cancel,
            &mut guard.scratches[0],
        )?;
        Ok(vals[0])
    }

    fn eval_match_pre_cube_inner(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        plies: u8,
        level1_filter: MoveFilter,
        cancel: Option<&CancelToken>,
    ) -> Result<f64, SearchError> {
        self.require_match_mode()?;
        Self::check_match_depth(plies)?;
        validate_match_ctx(&ctx)?;
        check_cancel(cancel)?;
        let mut guard = MatchScratchGuard::checkout(self.match_scratch_pool(), self.model(), 1);
        let vals = self.eval_match_pre_cube_entry(
            board,
            &[ctx],
            plies,
            level1_filter,
            cancel,
            &mut guard.scratches[0],
        )?;
        Ok(vals[0])
    }

    // ── Public Match Move & Cube Analysis APIs ───────────────────────

    /// Analyze all legal checker plays in match play for `(d1, d2)` under `preset`,
    /// returning moves sorted best-first (empty `Vec` on a forced pass).
    pub fn analyze_match_moves(
        &self,
        board: &BoardState,
        dice: (i32, i32),
        ctx: MatchContext,
        preset: AnalysisPreset,
    ) -> Result<Vec<MatchScoredMove>, SearchError> {
        self.require_match_mode()?;
        validate_match_ctx(&ctx)?;
        match preset {
            AnalysisPreset::Analysis1Ply => self.analyze_match_moves_impl(
                board,
                dice,
                ctx,
                1,
                preset.root_filter(),
                MoveFilter::ALL,
                None,
                None,
            ),
            AnalysisPreset::Play2Ply | AnalysisPreset::Exact => self.analyze_match_moves_impl(
                board,
                dice,
                ctx,
                2,
                preset.root_filter(),
                preset.level1_filter(),
                None,
                None,
            ),
            AnalysisPreset::Analysis2Ply | AnalysisPreset::Analysis3PlyCube => {
                // Match streaming Analysis2Ply bit-identically by screening Pass 2 on Pass 1 MWCs
                // (Phase 6 falsification gate dropped 3-ply checker search).
                let cancel = CancelToken::new();
                self.analyze_match_moves_streaming(
                    board,
                    dice,
                    ctx,
                    AnalysisPreset::Analysis2Ply,
                    &cancel,
                    |_| {},
                )
            }
        }
    }

    /// Analyze all legal checker plays in match play at an explicit depth `plies` (`0..=MAX_DEPTH`)
    /// using `self.config().root_filter` and `self.config().level1_filter`.
    pub fn analyze_match_moves_at_depth(
        &self,
        board: &BoardState,
        dice: (i32, i32),
        ctx: MatchContext,
        plies: u8,
    ) -> Result<Vec<MatchScoredMove>, SearchError> {
        self.analyze_match_moves_impl(
            board,
            dice,
            ctx,
            plies,
            self.config().root_filter,
            self.config().level1_filter,
            None,
            None,
        )
    }

    /// Iterative-deepening streaming match checker analysis (`1-ply` then `2-ply` for
    /// `Analysis2Ply` and `Exact`; single pass for `Analysis1Ply` and `Play2Ply`).
    ///
    /// `on_depth` is invoked strictly on the calling thread between passes; respects `cancel`.
    pub fn analyze_match_moves_streaming<F>(
        &self,
        board: &BoardState,
        dice: (i32, i32),
        ctx: MatchContext,
        preset: AnalysisPreset,
        cancel: &CancelToken,
        mut on_depth: F,
    ) -> Result<Vec<MatchScoredMove>, SearchError>
    where
        F: FnMut(MatchDepthUpdate),
    {
        self.require_match_mode()?;
        validate_match_ctx(&ctx)?;
        check_cancel(Some(cancel))?;

        match preset {
            AnalysisPreset::Analysis1Ply => {
                let moves1 = self.analyze_match_moves_impl(
                    board,
                    dice,
                    ctx,
                    1,
                    preset.root_filter(),
                    MoveFilter::ALL,
                    None,
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 1,
                    moves: moves1.clone(),
                    cube: None,
                });
                Ok(moves1)
            }
            AnalysisPreset::Play2Ply => {
                let moves2 = self.analyze_match_moves_impl(
                    board,
                    dice,
                    ctx,
                    2,
                    preset.root_filter(),
                    preset.level1_filter(),
                    None,
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 2,
                    moves: moves2.clone(),
                    cube: None,
                });
                Ok(moves2)
            }
            AnalysisPreset::Analysis2Ply
            | AnalysisPreset::Exact
            | AnalysisPreset::Analysis3PlyCube => {
                // Phase 6 falsification gate dropped 3-ply checker search: Analysis3PlyCube
                // runs Analysis2Ply for match checker play.
                let eff_preset = if preset == AnalysisPreset::Analysis3PlyCube {
                    AnalysisPreset::Analysis2Ply
                } else {
                    preset
                };
                let d1_filter = if eff_preset == AnalysisPreset::Exact {
                    MoveFilter::ALL
                } else {
                    MoveFilter::analysis_1ply()
                };
                let moves1 = self.analyze_match_moves_impl(
                    board,
                    dice,
                    ctx,
                    1,
                    d1_filter,
                    MoveFilter::ALL,
                    None,
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 1,
                    moves: moves1.clone(),
                    cube: None,
                });
                if moves1.is_empty() {
                    return Ok(moves1);
                }
                check_cancel(Some(cancel))?;

                let mut prior_mwc = vec![f64::NEG_INFINITY; moves1.len()];
                let mut prior_probs = vec![None; moves1.len()];
                let mut prior_depth = vec![0u8; moves1.len()];
                for m in &moves1 {
                    prior_mwc[m.index] = m.mwc;
                    prior_probs[m.index] = m.probs5;
                    prior_depth[m.index] = m.depth;
                }
                let moves2 = self.analyze_match_moves_impl(
                    board,
                    dice,
                    ctx,
                    2,
                    eff_preset.root_filter(),
                    eff_preset.level1_filter(),
                    Some((&prior_mwc, &prior_probs, &prior_depth)),
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 2,
                    moves: moves2.clone(),
                    cube: None,
                });
                Ok(moves2)
            }
        }
    }

    /// Analyze a match-play doubling-cube decision under `preset`.
    pub fn analyze_match_cube(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        preset: AnalysisPreset,
    ) -> Result<MatchCubeDecision, SearchError> {
        self.analyze_match_cube_impl(board, ctx, preset.max_depth(), preset.inner_filters(), None)
    }

    /// Analyze a match-play doubling-cube decision at an explicit depth `plies` (`0..=MAX_DEPTH`)
    /// using `self.config().level1_filter` (and `self.config().level2_filter` at `plies == 3`).
    pub fn analyze_match_cube_at_depth(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        plies: u8,
    ) -> Result<MatchCubeDecision, SearchError> {
        let inner = self.match_inner_filters_for(plies, self.config().level1_filter);
        self.analyze_match_cube_impl(board, ctx, plies, inner, None)
    }

    /// Iterative-deepening streaming match cube analysis (`1-ply` then `2-ply` for `Analysis2Ply`
    /// and `Exact`; `1-ply` -> `2-ply` -> `3-ply` for `Analysis3PlyCube`; single pass for
    /// `Analysis1Ply` and `Play2Ply`).
    ///
    /// `on_depth` is invoked strictly on the calling thread between passes; respects `cancel`.
    pub fn analyze_match_cube_streaming<F>(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        preset: AnalysisPreset,
        cancel: &CancelToken,
        mut on_depth: F,
    ) -> Result<MatchCubeDecision, SearchError>
    where
        F: FnMut(MatchDepthUpdate),
    {
        self.require_match_mode()?;
        validate_match_ctx(&ctx)?;
        check_cancel(Some(cancel))?;

        match preset {
            AnalysisPreset::Analysis1Ply => {
                let d1 = self.analyze_match_cube_impl(
                    board,
                    ctx,
                    1,
                    [MoveFilter::ALL; 2],
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 1,
                    moves: Vec::new(),
                    cube: Some(d1),
                });
                Ok(d1)
            }
            AnalysisPreset::Play2Ply => {
                let d2 = self.analyze_match_cube_impl(
                    board,
                    ctx,
                    2,
                    preset.inner_filters(),
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 2,
                    moves: Vec::new(),
                    cube: Some(d2),
                });
                Ok(d2)
            }
            AnalysisPreset::Analysis2Ply | AnalysisPreset::Exact => {
                let d1 = self.analyze_match_cube_impl(
                    board,
                    ctx,
                    1,
                    [MoveFilter::ALL; 2],
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 1,
                    moves: Vec::new(),
                    cube: Some(d1),
                });
                check_cancel(Some(cancel))?;
                let d2 = self.analyze_match_cube_impl(
                    board,
                    ctx,
                    2,
                    preset.inner_filters(),
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 2,
                    moves: Vec::new(),
                    cube: Some(d2),
                });
                Ok(d2)
            }
            AnalysisPreset::Analysis3PlyCube => {
                let d1 = self.analyze_match_cube_impl(
                    board,
                    ctx,
                    1,
                    [MoveFilter::ALL; 2],
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 1,
                    moves: Vec::new(),
                    cube: Some(d1),
                });
                check_cancel(Some(cancel))?;
                let d2 = self.analyze_match_cube_impl(
                    board,
                    ctx,
                    2,
                    AnalysisPreset::Analysis2Ply.inner_filters(),
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 2,
                    moves: Vec::new(),
                    cube: Some(d2),
                });
                check_cancel(Some(cancel))?;
                let d3 = self.analyze_match_cube_impl(
                    board,
                    ctx,
                    3,
                    preset.inner_filters(),
                    Some(cancel),
                )?;
                check_cancel(Some(cancel))?;
                on_depth(MatchDepthUpdate {
                    depth: 3,
                    moves: Vec::new(),
                    cube: Some(d3),
                });
                Ok(d3)
            }
        }
    }

    // ── Core Match W / V Recursion ───────────────────────────────────

    #[inline]
    fn match_inner_filters_for(&self, plies: u8, level1_filter: MoveFilter) -> [MoveFilter; 2] {
        if plies >= 3 {
            [
                self.config().level2_filter.unwrap_or(level1_filter),
                level1_filter,
            ]
        } else {
            [level1_filter, level1_filter]
        }
    }

    fn eval_match_pre_cube_entry(
        &self,
        board: &BoardState,
        req_ctxs: &[MatchContext],
        plies: u8,
        level1_filter: MoveFilter,
        cancel: Option<&CancelToken>,
        scratch: &mut MatchWorkerScratch,
    ) -> Result<[f64; MAX_MATCH_CTXS], SearchError> {
        check_cancel(cancel)?;
        let fold_cube = self.match_fold_enabled();
        let met = self.met();
        let x = self.config().janowski_x;

        if plies == 0 {
            return Ok(self.eval_match_leaf_single(board, req_ctxs, fold_cube, &mut scratch.eval));
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        // Match-safe bearoff short-circuit (TIER_TS only, never race_equity / TIER_HAZ).
        if !self.config().bearoff_leaves_only {
            if let Some(bo) = self.bearoff_ref() {
                if let Some(p0) = bo.ts_win_prob(board) {
                    let p = [p0, 0.0, 0.0, 0.0, 0.0];
                    let mut out = [0.0; MAX_MATCH_CTXS];
                    for (i, ctx) in req_ctxs.iter().enumerate() {
                        out[i] = if fold_cube {
                            match_janowski_mwc_folded(&p, ctx, met, x)
                        } else {
                            match_janowski_mwc(&p, ctx, met, x)
                        };
                    }
                    return Ok(out);
                }
            }
        }

        let closure = build_match_closure(req_ctxs, fold_cube);
        let w_vals = self.eval_match_post_cube_entry(
            board,
            &closure.w_ctxs[..closure.w_len],
            plies,
            level1_filter,
            cancel,
            scratch,
        )?;

        let mut out = [0.0; MAX_MATCH_CTXS];
        for (i, ctx) in req_ctxs.iter().enumerate() {
            let v_nd = w_vals[closure.nd_slot[i]];
            out[i] = if let Some(at_idx) = closure.at_slot[i] {
                fold_match_cube(v_nd, w_vals[at_idx], ctx.drop_mwc(met), true)
            } else {
                v_nd
            };
        }
        Ok(out)
    }

    fn eval_match_post_cube_entry(
        &self,
        board: &BoardState,
        ctxs: &[MatchContext],
        plies: u8,
        level1_filter: MoveFilter,
        cancel: Option<&CancelToken>,
        scratch: &mut MatchWorkerScratch,
    ) -> Result<[f64; MAX_MATCH_CTXS], SearchError> {
        let inner_filters = self.match_inner_filters_for(plies, level1_filter);
        self.eval_match_post_cube_entry_filters(board, ctxs, plies, inner_filters, cancel, scratch)
    }

    fn eval_match_post_cube_entry_filters(
        &self,
        board: &BoardState,
        ctxs: &[MatchContext],
        plies: u8,
        inner_filters: [MoveFilter; 2],
        cancel: Option<&CancelToken>,
        scratch: &mut MatchWorkerScratch,
    ) -> Result<[f64; MAX_MATCH_CTXS], SearchError> {
        check_cancel(cancel)?;
        if plies >= 2 && self.use_parallel_pool() {
            if board.is_game_over() {
                return Err(SearchError::TerminalPosition);
            }
            let mut tasks = Vec::new();
            ensure_match_depths(&mut scratch.depths, 1);
            let mut plan = self.build_match_l1_plan(
                board,
                ctxs,
                plies,
                inner_filters,
                &mut tasks,
                &mut scratch.eval,
                &mut scratch.depths[0],
            )?;
            if !tasks.is_empty() {
                let results = self.execute_match_flat_tasks(&tasks, inner_filters, cancel)?;
                self.finalize_match_l1_plan(&mut plan, &results, true);
            } else if plan.n_miss > 0 {
                // All 21 rolls were purely terminal.
                self.finalize_match_l1_plan(&mut plan, &[], true);
            }
            return Ok(plan.out_vals);
        }

        ensure_match_depths(&mut scratch.depths, plies as usize);
        self.eval_match_post_cube_multi_seq(
            board,
            ctxs,
            plies,
            inner_filters,
            cancel,
            &mut scratch.eval,
            &mut scratch.depths,
            None,
        )
    }

    fn eval_match_leaf_single(
        &self,
        board: &BoardState,
        ctxs: &[MatchContext],
        fold: bool,
        eval: &mut EvalScratch,
    ) -> [f64; MAX_MATCH_CTXS] {
        let mut out = [0.0; MAX_MATCH_CTXS];
        let met = self.met();
        if board.is_game_over() {
            let gr = board.game_result();
            let won = board.winner() == Some(board.turn);
            for (i, ctx) in ctxs.iter().enumerate() {
                out[i] = if won {
                    ctx.terminal_win_mwc(gr, met)
                } else {
                    ctx.terminal_loss_mwc(gr, met)
                };
            }
            return out;
        }

        let p = eval_match_prob5_single(
            self.model(),
            board,
            self.bearoff_ref(),
            self.config().board_sanity,
            eval,
        );
        let x = self.config().janowski_x;
        for (i, ctx) in ctxs.iter().enumerate() {
            out[i] = if fold {
                match_janowski_mwc_folded(&p, ctx, met, x)
            } else {
                match_janowski_mwc(&p, ctx, met, x)
            };
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_match_pre_cube_multi_seq(
        &self,
        board: &BoardState,
        req_ctxs: &[MatchContext],
        plies: u8,
        inner_filters: [MoveFilter; 2],
        cancel: Option<&CancelToken>,
        eval: &mut EvalScratch,
        depths: &mut [MatchDepthScratch],
        table: Option<&LeafTable>,
    ) -> Result<[f64; MAX_MATCH_CTXS], SearchError> {
        check_cancel(cancel)?;
        let fold_cube = self.match_fold_enabled();
        let met = self.met();
        let x = self.config().janowski_x;

        if plies == 0 {
            return Ok(self.eval_match_leaf_single(board, req_ctxs, fold_cube, eval));
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        // Match-safe bearoff short-circuit (TIER_TS only).
        if !self.config().bearoff_leaves_only {
            if let Some(bo) = self.bearoff_ref() {
                if let Some(p0) = bo.ts_win_prob(board) {
                    let p = [p0, 0.0, 0.0, 0.0, 0.0];
                    let mut out = [0.0; MAX_MATCH_CTXS];
                    for (i, ctx) in req_ctxs.iter().enumerate() {
                        out[i] = if fold_cube {
                            match_janowski_mwc_folded(&p, ctx, met, x)
                        } else {
                            match_janowski_mwc(&p, ctx, met, x)
                        };
                    }
                    return Ok(out);
                }
            }
        }

        let closure = build_match_closure(req_ctxs, fold_cube);
        let w_vals = self.eval_match_post_cube_multi_seq(
            board,
            &closure.w_ctxs[..closure.w_len],
            plies,
            inner_filters,
            cancel,
            eval,
            depths,
            table,
        )?;

        let mut out = [0.0; MAX_MATCH_CTXS];
        for (i, ctx) in req_ctxs.iter().enumerate() {
            let v_nd = w_vals[closure.nd_slot[i]];
            out[i] = if let Some(at_idx) = closure.at_slot[i] {
                fold_match_cube(v_nd, w_vals[at_idx], ctx.drop_mwc(met), true)
            } else {
                v_nd
            };
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn eval_match_post_cube_multi_seq(
        &self,
        board: &BoardState,
        ctxs: &[MatchContext],
        plies: u8,
        inner_filters: [MoveFilter; 2],
        cancel: Option<&CancelToken>,
        eval: &mut EvalScratch,
        depths: &mut [MatchDepthScratch],
        table: Option<&LeafTable>,
    ) -> Result<[f64; MAX_MATCH_CTXS], SearchError> {
        check_cancel(cancel)?;
        let met = self.met();
        let x = self.config().janowski_x;

        if plies == 0 {
            return Ok(self.eval_match_leaf_single(board, ctxs, false, eval));
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        // Match-safe bearoff short-circuit (TIER_TS only, never race_equity / TIER_HAZ).
        if !self.config().bearoff_leaves_only {
            if let Some(bo) = self.bearoff_ref() {
                if let Some(p0) = bo.ts_win_prob(board) {
                    let p = [p0, 0.0, 0.0, 0.0, 0.0];
                    let mut out = [0.0; MAX_MATCH_CTXS];
                    for (i, ctx) in ctxs.iter().enumerate() {
                        out[i] = match_janowski_mwc(&p, ctx, met, x);
                    }
                    return Ok(out);
                }
            }
        }

        let chash = self.match_config_hash();
        let fhash = filter_hash(plies, &inner_filters);
        let active_filter = if plies >= 3 {
            inner_filters[1]
        } else {
            inner_filters[0]
        };

        let mut out = [0.0f64; MAX_MATCH_CTXS];
        let mut miss_orig = [0usize; MAX_MATCH_CTXS];
        let mut miss_ctxs = [MatchContext::dmp(); MAX_MATCH_CTXS];
        let mut miss_tags = [0u64; MAX_MATCH_CTXS];
        let mut n_miss = 0usize;

        for (i, &ctx) in ctxs.iter().enumerate() {
            let tag = ctx.ctx_tag();
            if let Some(v) = self.match_cache_get(board, plies, tag, fhash, chash) {
                out[i] = v;
                continue;
            }
            miss_orig[n_miss] = i;
            miss_ctxs[n_miss] = ctx;
            miss_tags[n_miss] = tag;
            n_miss += 1;
        }

        if n_miss == 0 {
            return Ok(out);
        }

        let d_idx = plies as usize - 1;
        let (lower_depths, cur_slice) = depths.split_at_mut(d_idx);
        let cur = &mut cur_slice[0];

        expand21_dedup(board, &mut cur.expand);

        // ONE single `prob5` batch forward over all unique non-terminal children!
        eval_match_prob5_batch(
            self.model(),
            self.bearoff_ref(),
            self.config().board_sanity,
            eval,
            cur,
            table,
        );

        let fold_leaf = self.match_fold_enabled();
        let mut opp_ctxs = [MatchContext::dmp(); MAX_MATCH_CTXS];
        for m in 0..n_miss {
            opp_ctxs[m] = miss_ctxs[m].flipped();
        }

        let n_unique = cur.expand.num_unique();
        cur.leaf_mover_mwc.clear();
        cur.leaf_mover_mwc.resize(n_unique * n_miss, 0.0);
        for u in 0..n_unique {
            let p = &cur.probs5[u];
            let row_base = u * n_miss;
            for m in 0..n_miss {
                let opp_v = if fold_leaf {
                    match_janowski_mwc_folded(p, &opp_ctxs[m], met, x)
                } else {
                    match_janowski_mwc(p, &opp_ctxs[m], met, x)
                };
                cur.leaf_mover_mwc[row_base + m] = 1.0 - opp_v;
            }
        }

        // ── d == 1 reduction ─────────────────────────────────────────
        if plies == 1 {
            for m in 0..n_miss {
                let ctx = &miss_ctxs[m];
                let term_mwc = [
                    0.0,
                    ctx.terminal_win_mwc(1, met),
                    ctx.terminal_win_mwc(2, met),
                    ctx.terminal_win_mwc(3, met),
                ];
                let mut sum = 0.0f64;
                for (r, &weight) in DICE_WEIGHTS.iter().enumerate() {
                    let mut best = f64::NEG_INFINITY;
                    for &rep in cur.expand.roll_replies(r) {
                        let v = if rep.is_terminal() {
                            term_mwc[(rep.terminal_gr as usize).clamp(1, 3)]
                        } else {
                            cur.leaf_mover_mwc[rep.unique_idx as usize * n_miss + m]
                        };
                        if v > best {
                            best = v;
                        }
                    }
                    sum += weight * best;
                }
                let orig = miss_orig[m];
                out[orig] = sum;
                self.match_cache_put(board, 1, miss_tags[m], fhash, chash, sum);
            }
            return Ok(out);
        }

        // ── d >= 2: per-context non-terminal filtering + union_kept recursion ──
        let mut roll_best = [[0.0f64; 21]; MAX_MATCH_CTXS];
        let mut pass_eval: Option<[f64; MAX_MATCH_CTXS]> = None;

        let mut term_mwcs = [[0.0f64; 4]; MAX_MATCH_CTXS];
        for m in 0..n_miss {
            let ctx = &miss_ctxs[m];
            term_mwcs[m] = [
                0.0,
                ctx.terminal_win_mwc(1, met),
                ctx.terminal_win_mwc(2, met),
                ctx.terminal_win_mwc(3, met),
            ];
        }

        for r in 0..21 {
            check_cancel(cancel)?;
            if cur.expand.roll_is_pass[r] {
                let mv = match pass_eval {
                    Some(v) => v,
                    None => {
                        let pass_idx = cur
                            .expand
                            .forced_pass_unique_idx
                            .expect("forced pass roll must record unique_idx");
                        let pass_board = cur.expand.unique_boards[pass_idx as usize];
                        let opp_v = self.eval_match_pre_cube_multi_seq(
                            &pass_board,
                            &opp_ctxs[..n_miss],
                            plies - 1,
                            inner_filters,
                            cancel,
                            eval,
                            lower_depths,
                            None,
                        )?;
                        let mut flipped = [0.0f64; MAX_MATCH_CTXS];
                        for m in 0..n_miss {
                            flipped[m] = 1.0 - opp_v[m];
                        }
                        pass_eval = Some(flipped);
                        flipped
                    }
                };
                for m in 0..n_miss {
                    roll_best[m][r] = mv[m];
                }
                continue;
            }

            let replies = cur.expand.roll_replies(r);
            let nr = replies.len();
            cur.roll_term.clear();
            cur.roll_term.resize(nr, false);
            for (j, &rep) in replies.iter().enumerate() {
                cur.roll_term[j] = rep.is_terminal();
            }

            // Apply filter to non-terminals only per missed context (equity-scaled `2.0 * mwc`).
            for m in 0..n_miss {
                cur.roll_scores.clear();
                cur.roll_scores.resize(nr, 0.0);
                for (j, &rep) in replies.iter().enumerate() {
                    if !rep.is_terminal() {
                        cur.roll_scores[j] =
                            2.0 * cur.leaf_mover_mwc[rep.unique_idx as usize * n_miss + m];
                    }
                }
                cur.roll_keep[m].clear();
                cur.roll_keep[m].resize(nr, false);
                let _ = active_filter.apply(
                    &cur.roll_scores[..nr],
                    &cur.roll_term[..nr],
                    &mut cur.filter_order,
                    &mut cur.roll_keep[m][..nr],
                );
            }

            // Collect union of kept non-terminal children and evaluate each ONCE for its subset.
            cur.kept_children.clear();
            cur.kept_vals.clear();
            for (j, &rep) in replies.iter().enumerate() {
                if rep.is_terminal() {
                    continue;
                }
                let mut mask = 0u8;
                for (m, keep) in cur.roll_keep.iter().enumerate().take(n_miss) {
                    if keep[j] {
                        mask |= 1u8 << m;
                    }
                }
                if mask != 0 {
                    cur.kept_children.push((rep.unique_idx, mask));
                }
            }

            for idx in 0..cur.kept_children.len() {
                let (u_idx, mask) = cur.kept_children[idx];
                let child_board = cur.expand.unique_boards[u_idx as usize];
                let mut sub_ctxs = [MatchContext::dmp(); MAX_MATCH_CTXS];
                let mut sub_map = [0usize; MAX_MATCH_CTXS];
                let mut sub_n = 0usize;
                for (m, &oc) in opp_ctxs.iter().enumerate().take(n_miss) {
                    if (mask & (1u8 << m)) != 0 {
                        sub_ctxs[sub_n] = oc;
                        sub_map[sub_n] = m;
                        sub_n += 1;
                    }
                }
                let opp_v = self.eval_match_pre_cube_multi_seq(
                    &child_board,
                    &sub_ctxs[..sub_n],
                    plies - 1,
                    inner_filters,
                    cancel,
                    eval,
                    lower_depths,
                    None,
                )?;
                let mut mv = [0.0f64; MAX_MATCH_CTXS];
                for s_i in 0..sub_n {
                    mv[sub_map[s_i]] = 1.0 - opp_v[s_i];
                }
                cur.kept_vals.push(mv);
            }

            // Pick best per context over terminals and its own keep[m] in exact reply order.
            for m in 0..n_miss {
                let mut best_v = f64::NEG_INFINITY;
                let mut kc = 0usize;
                for (j, &rep) in replies.iter().enumerate() {
                    if rep.is_terminal() {
                        let tv = term_mwcs[m][(rep.terminal_gr as usize).clamp(1, 3)];
                        if tv > best_v {
                            best_v = tv;
                        }
                    } else {
                        let any_kept = cur.roll_keep.iter().take(n_miss).any(|k| k[j]);
                        if any_kept {
                            if cur.roll_keep[m][j] {
                                let cv = cur.kept_vals[kc][m];
                                if cv > best_v {
                                    best_v = cv;
                                }
                            }
                            kc += 1;
                        }
                    }
                }
                roll_best[m][r] = best_v;
            }
        }

        // Fixed 0..21 f64 accumulation order (bit-exact across cache and threads).
        for m in 0..n_miss {
            let mut sum_v = 0.0f64;
            for r in 0..21 {
                sum_v += DICE_WEIGHTS[r] * roll_best[m][r];
            }
            let orig = miss_orig[m];
            out[orig] = sum_v;
            self.match_cache_put(board, plies, miss_tags[m], fhash, chash, sum_v);
        }
        Ok(out)
    }

    // ── Flat Parallel L1 Plan Builder & Executor (plies >= 2) ────────

    #[allow(clippy::too_many_arguments)]
    fn build_match_l1_plan(
        &self,
        board: &BoardState,
        ctxs: &[MatchContext],
        plies: u8,
        inner_filters: [MoveFilter; 2],
        tasks: &mut Vec<MatchFlatChildTask>,
        eval: &mut EvalScratch,
        cur: &mut MatchDepthScratch,
    ) -> Result<MatchL1Plan, SearchError> {
        let met = self.met();
        let x = self.config().janowski_x;
        let chash = self.match_config_hash();
        let fhash = filter_hash(plies, &inner_filters);
        let active_filter = if plies >= 3 {
            inner_filters[1]
        } else {
            inner_filters[0]
        };

        let mut plan = MatchL1Plan {
            board: *board,
            depth: plies,
            out_vals: [0.0; MAX_MATCH_CTXS],
            n_miss: 0,
            miss_orig: [0; MAX_MATCH_CTXS],
            miss_ctxs: [MatchContext::dmp(); MAX_MATCH_CTXS],
            miss_tags: [0; MAX_MATCH_CTXS],
            fhash,
            chash,
            roll_is_pass: [false; 21],
            pass_task_idx: None,
            roll_offsets: [0; 22],
            entries: Vec::new(),
        };

        // Match-safe bearoff short-circuit (TIER_TS only).
        if !self.config().bearoff_leaves_only {
            if let Some(bo) = self.bearoff_ref() {
                if let Some(p0) = bo.ts_win_prob(board) {
                    let p = [p0, 0.0, 0.0, 0.0, 0.0];
                    for (i, ctx) in ctxs.iter().enumerate() {
                        plan.out_vals[i] = match_janowski_mwc(&p, ctx, met, x);
                    }
                    return Ok(plan);
                }
            }
        }

        for (i, &ctx) in ctxs.iter().enumerate() {
            let tag = ctx.ctx_tag();
            if let Some(v) = self.match_cache_get(board, plies, tag, fhash, chash) {
                plan.out_vals[i] = v;
                continue;
            }
            let m = plan.n_miss;
            plan.miss_orig[m] = i;
            plan.miss_ctxs[m] = ctx;
            plan.miss_tags[m] = tag;
            plan.n_miss += 1;
        }

        if plan.n_miss == 0 {
            return Ok(plan);
        }

        let n_miss = plan.n_miss;
        expand21_dedup(board, &mut cur.expand);
        eval_match_prob5_batch(
            self.model(),
            self.bearoff_ref(),
            self.config().board_sanity,
            eval,
            cur,
            None,
        );

        let fold_leaf = self.match_fold_enabled();
        let mut opp_ctxs = [MatchContext::dmp(); MAX_MATCH_CTXS];
        for m in 0..n_miss {
            opp_ctxs[m] = plan.miss_ctxs[m].flipped();
        }

        let n_unique = cur.expand.num_unique();
        cur.leaf_mover_mwc.clear();
        cur.leaf_mover_mwc.resize(n_unique * n_miss, 0.0);
        for u in 0..n_unique {
            let p = &cur.probs5[u];
            let row_base = u * n_miss;
            for m in 0..n_miss {
                let opp_v = if fold_leaf {
                    match_janowski_mwc_folded(p, &opp_ctxs[m], met, x)
                } else {
                    match_janowski_mwc(p, &opp_ctxs[m], met, x)
                };
                cur.leaf_mover_mwc[row_base + m] = 1.0 - opp_v;
            }
        }

        plan.roll_is_pass = cur.expand.roll_is_pass;
        if let Some(pass_idx) = cur.expand.forced_pass_unique_idx {
            let task_idx = tasks.len();
            let mut sub_map = [0u8; MAX_MATCH_CTXS];
            for (m, slot) in sub_map.iter_mut().enumerate().take(n_miss) {
                *slot = m as u8;
            }
            tasks.push(MatchFlatChildTask {
                board: cur.expand.unique_boards[pass_idx as usize],
                sub_ctxs: opp_ctxs,
                sub_map,
                sub_len: n_miss as u8,
                depth_child: plies - 1,
            });
            plan.pass_task_idx = Some(task_idx);
        }

        plan.entries.reserve(64);
        for r in 0..21 {
            plan.roll_offsets[r] = plan.entries.len();
            if cur.expand.roll_is_pass[r] {
                continue;
            }
            let replies = cur.expand.roll_replies(r);
            let nr = replies.len();
            cur.roll_term.clear();
            cur.roll_term.resize(nr, false);
            for (j, &rep) in replies.iter().enumerate() {
                cur.roll_term[j] = rep.is_terminal();
            }

            for m in 0..n_miss {
                cur.roll_scores.clear();
                cur.roll_scores.resize(nr, 0.0);
                for (j, &rep) in replies.iter().enumerate() {
                    if !rep.is_terminal() {
                        cur.roll_scores[j] =
                            2.0 * cur.leaf_mover_mwc[rep.unique_idx as usize * n_miss + m];
                    }
                }
                cur.roll_keep[m].clear();
                cur.roll_keep[m].resize(nr, false);
                let _ = active_filter.apply(
                    &cur.roll_scores[..nr],
                    &cur.roll_term[..nr],
                    &mut cur.filter_order,
                    &mut cur.roll_keep[m][..nr],
                );
            }

            for (j, &rep) in replies.iter().enumerate() {
                if rep.is_terminal() {
                    plan.entries.push(MatchPlanEntry::Terminal {
                        gr: rep.terminal_gr,
                    });
                    continue;
                }
                let mut mask = 0u8;
                for (m, keep) in cur.roll_keep.iter().enumerate().take(n_miss) {
                    if keep[j] {
                        mask |= 1u8 << m;
                    }
                }
                if mask == 0 {
                    continue;
                }
                let mut sub_ctxs = [MatchContext::dmp(); MAX_MATCH_CTXS];
                let mut sub_map = [0u8; MAX_MATCH_CTXS];
                let mut sub_len = 0u8;
                for (m, &oc) in opp_ctxs.iter().enumerate().take(n_miss) {
                    if (mask & (1u8 << m)) != 0 {
                        sub_ctxs[sub_len as usize] = oc;
                        sub_map[sub_len as usize] = m as u8;
                        sub_len += 1;
                    }
                }
                let task_idx = tasks.len();
                tasks.push(MatchFlatChildTask {
                    board: cur.expand.unique_boards[rep.unique_idx as usize],
                    sub_ctxs,
                    sub_map,
                    sub_len,
                    depth_child: plies - 1,
                });
                plan.entries.push(MatchPlanEntry::Child {
                    task_idx,
                    ctx_mask: mask,
                });
            }
        }
        plan.roll_offsets[21] = plan.entries.len();
        Ok(plan)
    }

    fn execute_match_flat_tasks(
        &self,
        tasks: &[MatchFlatChildTask],
        inner_filters: [MoveFilter; 2],
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<MatchFlatTaskResult>, SearchError> {
        struct DedupMatchTask {
            board: BoardState,
            sub_ctxs: [MatchContext; MAX_MATCH_CTXS],
            sub_len: u8,
            depth_child: u8,
        }

        #[derive(Clone, Copy)]
        struct MatchTaskRemap {
            dedup_idx: usize,
            slot_in_dedup: [u8; MAX_MATCH_CTXS],
        }

        check_cancel(cancel)?;
        let n_tasks = tasks.len();
        if n_tasks == 0 {
            return Ok(Vec::new());
        }

        let fold_cube = self.match_fold_enabled();
        let mut by_key: HashMap<([u64; 4], u8), usize> = HashMap::with_capacity(n_tasks);
        let mut dedup: Vec<DedupMatchTask> = Vec::with_capacity(n_tasks);
        let mut remaps: Vec<MatchTaskRemap> = Vec::with_capacity(n_tasks);

        for task in tasks {
            let key = (pack_board(&task.board), task.depth_child);
            let sub_n = task.sub_len as usize;
            let mut merged_existing = false;

            if let Some(&d_idx) = by_key.get(&key) {
                let d_task = &mut dedup[d_idx];
                let cur_len = d_task.sub_len as usize;
                let mut temp_ctxs = d_task.sub_ctxs;
                let mut temp_len = cur_len;
                let mut slot_in_dedup = [0u8; MAX_MATCH_CTXS];
                let mut fits = true;
                for (s_i, &c) in task.sub_ctxs.iter().enumerate().take(sub_n) {
                    if let Some(pos) = temp_ctxs[..temp_len].iter().position(|x| *x == c) {
                        slot_in_dedup[s_i] = pos as u8;
                    } else if temp_len < MAX_MATCH_CTXS {
                        slot_in_dedup[s_i] = temp_len as u8;
                        temp_ctxs[temp_len] = c;
                        temp_len += 1;
                    } else {
                        fits = false;
                        break;
                    }
                }
                // Also ensure `build_match_closure` at `depth_child >= 1` stays within `MAX_MATCH_CTXS`.
                if fits && fold_cube && task.depth_child >= 1 {
                    let mut closure_buf = temp_ctxs;
                    let mut closure_len = temp_len;
                    for &c in &temp_ctxs[..temp_len] {
                        if c.can_offer() {
                            let at = c.after_take();
                            if !closure_buf[..closure_len].contains(&at) {
                                if closure_len < MAX_MATCH_CTXS {
                                    closure_buf[closure_len] = at;
                                    closure_len += 1;
                                } else {
                                    fits = false;
                                    break;
                                }
                            }
                        }
                    }
                }
                if fits {
                    d_task.sub_ctxs = temp_ctxs;
                    d_task.sub_len = temp_len as u8;
                    remaps.push(MatchTaskRemap {
                        dedup_idx: d_idx,
                        slot_in_dedup,
                    });
                    merged_existing = true;
                }
            }

            if !merged_existing {
                let mut sub_ctxs = [MatchContext::dmp(); MAX_MATCH_CTXS];
                let mut sub_len = 0usize;
                let mut slot_in_dedup = [0u8; MAX_MATCH_CTXS];
                for (s_i, &c) in task.sub_ctxs.iter().enumerate().take(sub_n) {
                    if let Some(pos) = sub_ctxs[..sub_len].iter().position(|x| *x == c) {
                        slot_in_dedup[s_i] = pos as u8;
                    } else {
                        slot_in_dedup[s_i] = sub_len as u8;
                        sub_ctxs[sub_len] = c;
                        sub_len += 1;
                    }
                }
                let d_idx = dedup.len();
                dedup.push(DedupMatchTask {
                    board: task.board,
                    sub_ctxs,
                    sub_len: sub_len as u8,
                    depth_child: task.depth_child,
                });
                by_key.entry(key).or_insert(d_idx);
                remaps.push(MatchTaskRemap {
                    dedup_idx: d_idx,
                    slot_in_dedup,
                });
            }
        }

        let n_dedup = dedup.len();
        let n_workers = self.threads().min(n_dedup);
        let table = (n_dedup >= LEAF_TABLE_MIN_TASKS
            && dedup[0].depth_child == 1
            && self.model().is_wide_match_model()
            && self.cache_ref().is_enabled())
        .then(|| {
            (0..LEAF_TABLE_SIZE)
                .map(|_| OnceLock::new())
                .collect::<Vec<_>>()
        });
        let mut guard =
            MatchScratchGuard::checkout(self.match_scratch_pool(), self.model(), n_workers);
        let next_idx = AtomicUsize::new(0);

        let per_worker: Result<Vec<Vec<(usize, MatchFlatTaskResult)>>, SearchError> =
            self.pool_ref().install(|| {
                guard
                    .scratches
                    .par_iter_mut()
                    .map(|scratch| {
                        let mut local = Vec::with_capacity((n_dedup / n_workers) + 4);
                        loop {
                            check_cancel(cancel)?;
                            let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                            if idx >= n_dedup {
                                break;
                            }
                            let task = &dedup[idx];
                            let sub_n = task.sub_len as usize;
                            ensure_match_depths(&mut scratch.depths, task.depth_child as usize);
                            let opp_v = self.eval_match_pre_cube_multi_seq(
                                &task.board,
                                &task.sub_ctxs[..sub_n],
                                task.depth_child,
                                inner_filters,
                                cancel,
                                &mut scratch.eval,
                                &mut scratch.depths,
                                table.as_deref(),
                            )?;
                            let mut res = MatchFlatTaskResult::default();
                            for s_i in 0..sub_n {
                                res.vals[s_i] = 1.0 - opp_v[s_i];
                            }
                            local.push((idx, res));
                        }
                        Ok(local)
                    })
                    .collect()
            });

        let batches = per_worker?;
        let mut dedup_results = vec![MatchFlatTaskResult::default(); n_dedup];
        for batch in batches {
            for (idx, res) in batch {
                dedup_results[idx] = res;
            }
        }

        let mut out = vec![MatchFlatTaskResult::default(); n_tasks];
        for (orig_idx, task) in tasks.iter().enumerate() {
            let rm = remaps[orig_idx];
            let dres = &dedup_results[rm.dedup_idx];
            let sub_n = task.sub_len as usize;
            let mut res = MatchFlatTaskResult::default();
            for s_i in 0..sub_n {
                let m = task.sub_map[s_i] as usize;
                let d_slot = rm.slot_in_dedup[s_i] as usize;
                res.vals[m] = dres.vals[d_slot];
            }
            out[orig_idx] = res;
        }
        Ok(out)
    }

    fn finalize_match_l1_plan(
        &self,
        plan: &mut MatchL1Plan,
        results: &[MatchFlatTaskResult],
        store_cache: bool,
    ) {
        if plan.n_miss == 0 {
            return;
        }
        let met = self.met();
        let n_miss = plan.n_miss;
        let mut roll_best = [[0.0f64; 21]; MAX_MATCH_CTXS];

        let mut term_mwcs = [[0.0f64; 4]; MAX_MATCH_CTXS];
        for m in 0..n_miss {
            let ctx = &plan.miss_ctxs[m];
            term_mwcs[m] = [
                0.0,
                ctx.terminal_win_mwc(1, met),
                ctx.terminal_win_mwc(2, met),
                ctx.terminal_win_mwc(3, met),
            ];
        }

        for r in 0..21 {
            if plan.roll_is_pass[r] {
                let res = results[plan.pass_task_idx.expect("pass task must exist")];
                for m in 0..n_miss {
                    roll_best[m][r] = res.vals[m];
                }
                continue;
            }
            let entries = &plan.entries[plan.roll_offsets[r]..plan.roll_offsets[r + 1]];
            for m in 0..n_miss {
                let mut best_v = f64::NEG_INFINITY;
                for &entry in entries {
                    match entry {
                        MatchPlanEntry::Terminal { gr } => {
                            let tv = term_mwcs[m][(gr as usize).clamp(1, 3)];
                            if tv > best_v {
                                best_v = tv;
                            }
                        }
                        MatchPlanEntry::Child { task_idx, ctx_mask } => {
                            if (ctx_mask & (1u8 << m)) != 0 {
                                let cv = results[task_idx].vals[m];
                                if cv > best_v {
                                    best_v = cv;
                                }
                            }
                        }
                    }
                }
                roll_best[m][r] = best_v;
            }
        }

        for m in 0..n_miss {
            let mut sum_v = 0.0f64;
            for r in 0..21 {
                sum_v += DICE_WEIGHTS[r] * roll_best[m][r];
            }
            let orig = plan.miss_orig[m];
            plan.out_vals[orig] = sum_v;
            if store_cache {
                self.match_cache_put(
                    &plan.board,
                    plan.depth,
                    plan.miss_tags[m],
                    plan.fhash,
                    plan.chash,
                    sum_v,
                );
            }
        }
    }

    // ── Core Match Move Analysis Implementation ──────────────────────

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn analyze_match_moves_impl(
        &self,
        board: &BoardState,
        dice: (i32, i32),
        ctx: MatchContext,
        plies: u8,
        root_filter: MoveFilter,
        level1_filter: MoveFilter,
        prior_root: Option<(&[f64], &[Option<[f64; 5]>], &[u8])>,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<MatchScoredMove>, SearchError> {
        self.require_match_mode()?;
        let (d1, d2) = dice;
        if !(1..=6).contains(&d1) || !(1..=6).contains(&d2) {
            return Err(SearchError::InvalidArguments(format!(
                "invalid dice ({d1}, {d2}); expected 1..=6"
            )));
        }
        Self::check_match_depth(plies)?;
        validate_match_ctx(&ctx)?;
        check_cancel(cancel)?;

        let mut root_guard =
            MatchScratchGuard::checkout(self.match_scratch_pool(), self.model(), 1);
        let root_ws = &mut root_guard.scratches[0];
        ensure_match_depths(&mut root_ws.depths, (plies as usize) + 1);
        let root_slot = plies as usize;

        let n = expand_roll_root(board, d1, d2, &mut root_ws.depths[root_slot].expand);
        if n == 0 {
            return Ok(Vec::new());
        }

        let met = self.met();
        let x = self.config().janowski_x;
        let opp_ctx = ctx.flipped();
        let fold_leaf = self.match_fold_enabled();
        let fold_0 = fold_leaf && self.config().fold_0ply;

        let mut root_mwc = vec![0.0f64; n];
        let mut root_probs: Vec<Option<[f64; 5]>> = vec![None; n];
        let mut root_depths = vec![0u8; n];
        let mut root_term = vec![false; n];
        let mut root_keep = vec![true; n];

        for (i, slot) in root_term.iter_mut().enumerate() {
            *slot = root_ws.depths[root_slot].expand.replies[i].is_terminal();
        }

        // Step 1: Root screening scores (prior-depth if supplied, else 0-ply).
        if let Some((prior_mwc, prior_probs, prior_d)) = prior_root {
            root_mwc[..n].copy_from_slice(&prior_mwc[..n]);
            root_probs[..n].copy_from_slice(&prior_probs[..n]);
            root_depths[..n].copy_from_slice(&prior_d[..n]);
        } else if plies == 0 || !root_filter.is_all() {
            let root_depth = &mut root_ws.depths[root_slot];
            eval_match_prob5_batch(
                self.model(),
                self.bearoff_ref(),
                self.config().board_sanity,
                &mut root_ws.eval,
                root_depth,
                None,
            );
            for i in 0..n {
                let rep = root_depth.expand.replies[i];
                if rep.is_terminal() {
                    let gr = rep.terminal_gr as i32;
                    root_mwc[i] = ctx.terminal_win_mwc(gr, met);
                    root_probs[i] = Some(terminal_probs5_win(gr));
                } else {
                    let opp_p = root_depth.probs5[rep.unique_idx as usize];
                    let opp_v = if fold_0 {
                        match_janowski_mwc_folded(&opp_p, &opp_ctx, met, x)
                    } else {
                        match_janowski_mwc(&opp_p, &opp_ctx, met, x)
                    };
                    root_mwc[i] = 1.0 - opp_v;
                    root_probs[i] = Some(flip_prob5_f64(opp_p));
                }
                root_depths[i] = 0;
            }
        }

        // Step 2: Deep expansion of kept candidates (plies >= 1).
        if plies >= 1 {
            if !root_filter.is_all() {
                let filter_scores: Vec<f64> = root_mwc.iter().map(|&m| 2.0 * m).collect();
                let mut order_scratch = Vec::with_capacity(n);
                let _ = root_filter.apply(
                    &filter_scores,
                    &root_term,
                    &mut order_scratch,
                    &mut root_keep,
                );
            }

            let allow_bo_sc = !self.config().bearoff_leaves_only;
            let mut eval_cands: Vec<(usize, BoardState)> = Vec::with_capacity(n);

            for i in 0..n {
                if !root_keep[i] {
                    continue;
                }
                let rep = root_ws.depths[root_slot].expand.replies[i];
                if rep.is_terminal() {
                    let gr = rep.terminal_gr as i32;
                    root_mwc[i] = ctx.terminal_win_mwc(gr, met);
                    root_probs[i] = Some(terminal_probs5_win(gr));
                    root_depths[i] = plies;
                    continue;
                }
                let rs = root_ws.depths[root_slot].expand.plays[i].resulting_state;
                if allow_bo_sc {
                    if let Some(bo) = self.bearoff_ref() {
                        if let Some(opp_p0) = bo.ts_win_prob(&rs) {
                            let opp_p = [opp_p0, 0.0, 0.0, 0.0, 0.0];
                            let opp_v = if fold_leaf {
                                match_janowski_mwc_folded(&opp_p, &opp_ctx, met, x)
                            } else {
                                match_janowski_mwc(&opp_p, &opp_ctx, met, x)
                            };
                            root_mwc[i] = 1.0 - opp_v;
                            root_probs[i] = Some([1.0 - opp_p0, 0.0, 0.0, 0.0, 0.0]);
                            root_depths[i] = plies;
                            continue;
                        }
                    }
                }
                eval_cands.push((i, rs));
            }

            if !eval_cands.is_empty() {
                if !self.use_parallel_pool() || (plies == 1 && eval_cands.len() == 1) {
                    let (lower_depths, _) = root_ws.depths.split_at_mut(root_slot);
                    let inner_filters = self.match_inner_filters_for(plies, level1_filter);
                    for &(cand_i, rs) in &eval_cands {
                        check_cancel(cancel)?;
                        let opp_vals = self.eval_match_pre_cube_multi_seq(
                            &rs,
                            &[opp_ctx],
                            plies,
                            inner_filters,
                            cancel,
                            &mut root_ws.eval,
                            lower_depths,
                            None,
                        )?;
                        root_mwc[cand_i] = 1.0 - opp_vals[0];
                        root_probs[cand_i] = None;
                        root_depths[cand_i] = plies;
                    }
                } else if plies == 1 {
                    let results =
                        self.eval_match_cands_1ply_parallel(&eval_cands, opp_ctx, cancel)?;
                    for (&(cand_i, _), &opp_v) in eval_cands.iter().zip(results.iter()) {
                        root_mwc[cand_i] = 1.0 - opp_v;
                        root_probs[cand_i] = None;
                        root_depths[cand_i] = plies;
                    }
                } else {
                    let results = self.eval_match_cands_deep_parallel(
                        &eval_cands,
                        opp_ctx,
                        plies,
                        level1_filter,
                        cancel,
                        root_ws,
                    )?;
                    for (&(cand_i, _), &opp_v) in eval_cands.iter().zip(results.iter()) {
                        root_mwc[cand_i] = 1.0 - opp_v;
                        root_probs[cand_i] = None;
                        root_depths[cand_i] = plies;
                    }
                }
            }
        }

        // Step 3: Build and sort MatchScoredMove list (evaluated depth first, then MWC desc, then index).
        let plays = &root_ws.depths[root_slot].expand.plays[..n];
        let mut moves = Vec::with_capacity(n);
        for (i, &play) in plays.iter().enumerate() {
            let mwc = root_mwc[i];
            moves.push(MatchScoredMove {
                index: i,
                play,
                state: play.resulting_state,
                mwc,
                equity: mwc_to_emg_unit(mwc),
                probs5: root_probs[i],
                depth: root_depths[i],
            });
        }
        moves.sort_by(|a, b| {
            b.depth
                .cmp(&a.depth)
                .then_with(|| b.mwc.total_cmp(&a.mwc))
                .then_with(|| a.index.cmp(&b.index))
        });

        Ok(moves)
    }

    fn eval_match_cands_1ply_parallel(
        &self,
        cands: &[(usize, BoardState)],
        opp_ctx: MatchContext,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<f64>, SearchError> {
        let n = cands.len();
        let n_workers = self.threads().min(n);
        let mut guard =
            MatchScratchGuard::checkout(self.match_scratch_pool(), self.model(), n_workers);
        let next_idx = AtomicUsize::new(0);

        let batches: Result<Vec<Vec<(usize, f64)>>, SearchError> = self.pool_ref().install(|| {
            guard
                .scratches
                .par_iter_mut()
                .map(|scratch| {
                    let mut local = Vec::with_capacity((n / n_workers) + 2);
                    loop {
                        check_cancel(cancel)?;
                        let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                        if idx >= n {
                            break;
                        }
                        let (_, rs) = cands[idx];
                        ensure_match_depths(&mut scratch.depths, 1);
                        let vals = self.eval_match_pre_cube_multi_seq(
                            &rs,
                            &[opp_ctx],
                            1,
                            [MoveFilter::ALL; 2],
                            cancel,
                            &mut scratch.eval,
                            &mut scratch.depths,
                            None,
                        )?;
                        local.push((idx, vals[0]));
                    }
                    Ok(local)
                })
                .collect()
        });

        let mut out = vec![0.0; n];
        for batch in batches? {
            for (idx, val) in batch {
                out[idx] = val;
            }
        }
        Ok(out)
    }

    fn eval_match_cands_deep_parallel(
        &self,
        cands: &[(usize, BoardState)],
        opp_ctx: MatchContext,
        plies: u8,
        level1_filter: MoveFilter,
        cancel: Option<&CancelToken>,
        root_ws: &mut MatchWorkerScratch,
    ) -> Result<Vec<f64>, SearchError> {
        check_cancel(cancel)?;
        let inner_filters = self.match_inner_filters_for(plies, level1_filter);
        let n = cands.len();
        let fold_cube = self.match_fold_enabled();
        let met = self.met();

        type BuiltCand = (MatchCandPlanState, Vec<MatchFlatChildTask>);
        let mut built: Vec<BuiltCand> = if n >= 2 {
            let n_workers = self.threads().min(n);
            let mut guard =
                MatchScratchGuard::checkout(self.match_scratch_pool(), self.model(), n_workers);
            let next_idx = AtomicUsize::new(0);
            let batches: Result<Vec<Vec<(usize, BuiltCand)>>, SearchError> =
                self.pool_ref().install(|| {
                    guard
                        .scratches
                        .par_iter_mut()
                        .map(|wscratch| {
                            let mut local = Vec::with_capacity((n / n_workers) + 2);
                            loop {
                                check_cancel(cancel)?;
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= n {
                                    break;
                                }
                                let (_, rs) = cands[idx];
                                ensure_match_depths(&mut wscratch.depths, 1);
                                let item = self.build_match_cand_plan(
                                    &rs,
                                    opp_ctx,
                                    plies,
                                    fold_cube,
                                    inner_filters,
                                    &mut wscratch.eval,
                                    &mut wscratch.depths[0],
                                )?;
                                local.push((idx, item));
                            }
                            Ok(local)
                        })
                        .collect()
                });
            let mut ordered: Vec<Option<BuiltCand>> = (0..n).map(|_| None).collect();
            for batch in batches? {
                for (idx, item) in batch {
                    ordered[idx] = Some(item);
                }
            }
            ordered.into_iter().map(|o| o.unwrap()).collect()
        } else {
            let mut v = Vec::with_capacity(1);
            let (_, rs) = cands[0];
            ensure_match_depths(&mut root_ws.depths, 1);
            v.push(self.build_match_cand_plan(
                &rs,
                opp_ctx,
                plies,
                fold_cube,
                inner_filters,
                &mut root_ws.eval,
                &mut root_ws.depths[0],
            )?);
            v
        };

        // Flatten all per-candidate child tasks into one flat worklist, rebasing task indices.
        let total_tasks: usize = built.iter().map(|(_, t)| t.len()).sum();
        let mut all_tasks = Vec::with_capacity(total_tasks);
        for (state, local_tasks) in &mut built {
            let base = all_tasks.len();
            if let MatchCandPlanState::Planned(planned) = state {
                if let Some(ref mut p_idx) = planned.plan.pass_task_idx {
                    *p_idx += base;
                }
                for entry in &mut planned.plan.entries {
                    if let MatchPlanEntry::Child { task_idx, .. } = entry {
                        *task_idx += base;
                    }
                }
            }
            all_tasks.append(local_tasks);
        }

        // Execute ALL child tasks across all candidates in ONE flat parallel pass.
        let task_results = self.execute_match_flat_tasks(&all_tasks, inner_filters, cancel)?;

        // Deterministic per-candidate reduction + W -> V fold.
        let mut out = Vec::with_capacity(n);
        for (mut state, _) in built {
            match &mut state {
                MatchCandPlanState::Immediate(v) => out.push(*v),
                MatchCandPlanState::Planned(planned) => {
                    self.finalize_match_l1_plan(&mut planned.plan, &task_results, true);
                    let v_nd = planned.plan.out_vals[planned.closure.nd_slot[0]];
                    let val = if let Some(at_idx) = planned.closure.at_slot[0] {
                        fold_match_cube(
                            v_nd,
                            planned.plan.out_vals[at_idx],
                            planned.opp_ctx.drop_mwc(met),
                            true,
                        )
                    } else {
                        v_nd
                    };
                    out.push(val);
                }
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_match_cand_plan(
        &self,
        rs: &BoardState,
        opp_ctx: MatchContext,
        plies: u8,
        fold_cube: bool,
        inner_filters: [MoveFilter; 2],
        eval: &mut EvalScratch,
        cur: &mut MatchDepthScratch,
    ) -> Result<(MatchCandPlanState, Vec<MatchFlatChildTask>), SearchError> {
        let mut local_tasks = Vec::new();
        if !self.config().bearoff_leaves_only {
            if let Some(bo) = self.bearoff_ref() {
                if let Some(p0) = bo.ts_win_prob(rs) {
                    let p = [p0, 0.0, 0.0, 0.0, 0.0];
                    let v = if fold_cube {
                        match_janowski_mwc_folded(
                            &p,
                            &opp_ctx,
                            self.met(),
                            self.config().janowski_x,
                        )
                    } else {
                        match_janowski_mwc(&p, &opp_ctx, self.met(), self.config().janowski_x)
                    };
                    return Ok((MatchCandPlanState::Immediate(v), local_tasks));
                }
            }
        }
        let closure = build_match_closure(&[opp_ctx], fold_cube);
        let plan = self.build_match_l1_plan(
            rs,
            &closure.w_ctxs[..closure.w_len],
            plies,
            inner_filters,
            &mut local_tasks,
            eval,
            cur,
        )?;
        Ok((
            MatchCandPlanState::Planned(Box::new(MatchPlannedCand {
                plan,
                closure,
                opp_ctx,
            })),
            local_tasks,
        ))
    }

    // ── Core Match Cube Analysis Implementation ──────────────────────

    fn analyze_match_cube_impl(
        &self,
        board: &BoardState,
        ctx: MatchContext,
        plies: u8,
        inner_filters: [MoveFilter; 2],
        cancel: Option<&CancelToken>,
    ) -> Result<MatchCubeDecision, SearchError> {
        self.require_match_mode()?;
        Self::check_match_depth(plies)?;
        validate_match_ctx(&ctx)?;
        check_cancel(cancel)?;
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        let v_dp_mwc = ctx.drop_mwc(self.met());
        let mut guard = MatchScratchGuard::checkout(self.match_scratch_pool(), self.model(), 1);
        let ws = &mut guard.scratches[0];

        if !ctx.can_offer() {
            let w = self.eval_match_post_cube_entry_filters(
                board,
                &[ctx],
                plies,
                inner_filters,
                cancel,
                ws,
            )?;
            return Ok(MatchCubeDecision {
                offer_double: false,
                take: false,
                v_nd_mwc: w[0],
                v_dt_mwc: f64::NAN,
                v_dp_mwc,
                depth: plies,
            });
        }

        let ctxs = [ctx, ctx.after_take()];
        let w = self.eval_match_post_cube_entry_filters(
            board,
            &ctxs,
            plies,
            inner_filters,
            cancel,
            ws,
        )?;
        let v_nd_mwc = w[0];
        let v_dt_mwc = w[1];
        let (offer_double, take) = match_cube_decision(v_nd_mwc, v_dt_mwc, v_dp_mwc, true);

        Ok(MatchCubeDecision {
            offer_double,
            take,
            v_nd_mwc,
            v_dt_mwc,
            v_dp_mwc,
            depth: plies,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use puretd_nn::{Activation, OutputMode};

    #[test]
    fn only_identical_boards_reuse_leaf_probabilities() {
        let model = Model::from_parts(
            "perspective196",
            BASE_FEATURES_196,
            Activation::Relu,
            OutputMode::Prob5,
            vec![1],
            &[vec![0.0; BASE_FEATURES_196], vec![0.0; 5]],
            &[vec![0.0], vec![0.0; 5]],
        )
        .unwrap();
        let mut eval = EvalScratch::new(&model);
        let mut cur = MatchDepthScratch::new();
        expand21_dedup(&BoardState::initial(), &mut cur.expand);
        eval_match_prob5_batch(&model, None, false, &mut eval, &mut cur, None);
        let mut expected = cur.probs5.clone();
        assert!(expected.len() > 2);
        // All boards hash to the same bucket. A distinguishable value at
        // index 1 must survive scattering the network results around it.
        let table = [OnceLock::new()];
        let marker = [0.25, 0.125, 0.0, 0.0, 0.0];
        table[0].set((cur.expand.unique_keys[1], marker)).unwrap();
        expected[1] = marker.map(f64::from);
        cur.probs5.clear();
        eval_match_prob5_batch(&model, None, false, &mut eval, &mut cur, Some(&table));
        assert_eq!(cur.probs5, expected);
    }
}
