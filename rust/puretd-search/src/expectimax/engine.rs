//! Generic `0..=MAX_DEPTH`-ply expectimax search engine (`W` post-cube and `V` pre-cube)
//! across all 5 money/DMP modes (`Prob`, `Equity`, `Cubeful`, `Prob5`, `Prob5Jan`),
//! with bit-exact 32 MB transposition caching, flat `rayon` parallelism, cooperative
//! cancellation (`CancelToken`), and iterative-deepening streaming.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use puretd_nn::{
    flip_prob5_f64, CubeContext, CubePerspective, EngineKind, EvalScratch, Model, BASE_FEATURES_196,
};
use puretd_sys::{bgc_jan_cubeless_equity, bgc_jan_equity, BoardState, NUM_FEATURES_196};
use rayon::prelude::*;

use crate::bearoff::lookup::{BearoffJanEval, BearoffLookup, BearoffScratch, BearoffTier};
use crate::expectimax::cache::{
    CacheKey, CacheStats, CacheValue, LocalTranspositionCache, TranspositionCache,
};
use crate::expectimax::expand::{
    encode_board_196, encode_board_ptr, expand21_with_dedup, expand_roll_root, pack_board,
    push_encoded_board_196, ExpandScratch, ReplyRef, DICE_MULTIPLICITIES, DICE_WEIGHTS,
};
use crate::expectimax::leaves::{
    clamp_cubeful_leaf_board, eval_prob5_net_single, flip_scalar, jan_pick_better_mover,
    jan_pick_better_opp, jan_terminal_leaf, leaf_jan_batch, leaf_jan_batch_cached,
    leaf_post_cube_single, leaf_pre_cube_single, leaf_scalar_batch, prob5_postprocess_board,
    terminal_mover_value, terminal_opp_value, JanBranch, JanLeaf, LeafScratch, Prob5Table,
    MAX_MONEY_CTXS,
};
use crate::expectimax::types::{
    filter_hash, fold_money_cube, persp_to_c, AnalysisPreset, CubeEval, CubeLevels, CubeState,
    DepthUpdate, EngineMode, MoveFilter, ScoredMove, SearchConfig, SearchError,
};
use crate::match_play::engine::MatchWorkerScratch;
use crate::match_play::met::MatchEquityTable;
use crate::parallel::{build_pcore_pool, CancelToken};

/// Maximum supported expectimax depth (`0..=MAX_DEPTH` plies).
pub const MAX_DEPTH: usize = 3;

/// Distinct transposition-cache context tag for `value_1ply_prob5` / `value_2ply_prob5`
/// 5-vector evaluations so they never collide with money/match scalar cache entries.
const PROB5_VEC_CTX_TAG: u64 = 0x5052_4F42_3556_4543;

#[inline]
fn terminal_prob5_for_mover(gr: i32) -> [f64; 5] {
    [
        1.0,
        if gr >= 2 { 1.0 } else { 0.0 },
        if gr >= 3 { 1.0 } else { 0.0 },
        0.0,
        0.0,
    ]
}

#[inline]
fn terminal_prob5_on_roll(board: &BoardState) -> [f64; 5] {
    let gr = board.game_result();
    let winner = board.winner().expect("terminal board has winner");
    if winner == board.turn {
        terminal_prob5_for_mover(gr)
    } else {
        flip_prob5_f64(terminal_prob5_for_mover(gr))
    }
}

#[inline]
fn clamp_prob5_f64(raw: [f64; 5]) -> [f64; 5] {
    let p0 = raw[0].clamp(0.0, 1.0);
    let p1 = raw[1].clamp(0.0, 1.0).min(p0);
    let lose = (1.0 - p0).clamp(0.0, 1.0);
    let p3 = raw[3].clamp(0.0, 1.0).min(lose);
    let p2 = raw[2].clamp(0.0, 1.0).min(p1);
    let p4 = raw[4].clamp(0.0, 1.0).min(p3);
    [p0, p1, p2, p3, p4]
}

#[allow(clippy::too_many_arguments)]
fn eval_prob5_batch_vecs(
    model: &Model,
    boards: &[BoardState],
    feats196: &[f32],
    bearoff: Option<&dyn BearoffLookup>,
    board_sanity: bool,
    eval: &mut EvalScratch,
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
                probs_out[i] = clamp_prob5_f64(p);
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
        model.forward_batch(feats196, BASE_FEATURES_196, n, raw_out, eval);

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
                compact_feats.extend_from_slice(
                    &feats196[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196],
                );
                compact_idx.push(i);
            }
        }
        raw_out.resize(n_nn * 5, 0.0);
        model.forward_batch(compact_feats, BASE_FEATURES_196, n_nn, raw_out, eval);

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

/// Per-depth reusable scratch space for recursive `W`/`V` expansion (zero heap allocations
/// after warm-up).
pub struct DepthScratch {
    pub expand: ExpandScratch,
    pub leaves: LeafScratch,
    roll_scores: Vec<f64>,
    roll_term: Vec<bool>,
    roll_keep: [Vec<bool>; MAX_MONEY_CTXS],
    filter_order: Vec<usize>,
    kept_mask: Vec<u8>,
    reply_keep_mask: Vec<u8>,
    kept_vals: Vec<[f64; MAX_MONEY_CTXS]>,
    kept_secs: Vec<[f64; MAX_MONEY_CTXS]>,
    prob5_vecs: Vec<[f64; 5]>,
    prob5_bo_handled: Vec<bool>,
    prob5_unique_slot: Vec<u32>,
    prob5_kept_unique: Vec<u32>,
    prob5_roll_kept: [Vec<ReplyRef>; 21],
    prob5_child_mover: Vec<[f64; 5]>,
}

impl DepthScratch {
    fn new() -> Self {
        Self {
            expand: ExpandScratch::new(),
            leaves: LeafScratch::new(),
            roll_scores: Vec::with_capacity(256),
            roll_term: Vec::with_capacity(256),
            roll_keep: [
                Vec::with_capacity(256),
                Vec::with_capacity(256),
                Vec::with_capacity(256),
            ],
            filter_order: Vec::with_capacity(256),
            kept_mask: Vec::with_capacity(1024),
            reply_keep_mask: Vec::with_capacity(2048),
            kept_vals: Vec::with_capacity(1024),
            kept_secs: Vec::with_capacity(1024),
            prob5_vecs: Vec::with_capacity(1024),
            prob5_bo_handled: Vec::with_capacity(1024),
            prob5_unique_slot: Vec::new(),
            prob5_kept_unique: Vec::new(),
            prob5_roll_kept: std::array::from_fn(|_| Vec::new()),
            prob5_child_mover: Vec::new(),
        }
    }
}

/// Reusable per-thread scratch memory for [`Engine`] (zero heap allocations after warm-up).
pub struct SearchScratch {
    pub eval: EvalScratch,
    pub bearoff: BearoffScratch,
    pub root_expand: ExpandScratch,
    pub root_leaves: LeafScratch,
    pub depths: Vec<DepthScratch>,
    /// Optional per-thread non-atomic transposition cache (used by sequential callers such as
    /// `label_bank.rs` workers to keep transposition caching strictly L2-resident with zero
    /// cross-core atomic traffic).
    pub local_cache: Option<LocalTranspositionCache>,
    root_scores: Vec<f64>,
    root_sort_key: Vec<f64>,
    root_sec: Vec<f64>,
    root_exact: Vec<bool>,
    root_term: Vec<bool>,
    root_keep: Vec<bool>,
    root_group: Vec<u8>,
    filter_order: Vec<usize>,
    batch_feats: Vec<f32>,
    batch_indices: Vec<usize>,
    batch_raw: Vec<f32>,
}

impl SearchScratch {
    /// Allocate scratch sized for `model`. Depth scratch slots are allocated lazily on demand.
    pub fn new(model: &Model) -> Self {
        Self {
            eval: EvalScratch::new(model),
            bearoff: BearoffScratch::new(),
            root_expand: ExpandScratch::new(),
            root_leaves: LeafScratch::new(),
            depths: Vec::with_capacity(MAX_DEPTH),
            local_cache: None,
            root_scores: Vec::with_capacity(256),
            root_sort_key: Vec::with_capacity(256),
            root_sec: Vec::with_capacity(256),
            root_exact: Vec::with_capacity(256),
            root_term: Vec::with_capacity(256),
            root_keep: Vec::with_capacity(256),
            root_group: Vec::with_capacity(256),
            filter_order: Vec::with_capacity(256),
            batch_feats: Vec::new(),
            batch_indices: Vec::new(),
            batch_raw: Vec::new(),
        }
    }

    /// Attach a compact non-atomic per-thread transposition cache (`kb` KiB, e.g. 512 KiB).
    pub fn with_local_cache_kb(mut self, kb: usize) -> Self {
        self.local_cache = if kb == 0 {
            None
        } else {
            Some(LocalTranspositionCache::new_kb(kb))
        };
        self
    }

    /// O(1) logical clear of the attached thread-local transposition cache (if any).
    #[inline]
    pub fn clear_local_cache(&mut self) {
        if let Some(ref mut lc) = self.local_cache {
            lc.clear();
        }
    }
}

/// Lightweight per-worker scratch for parallel pool tasks (no `root_expand`, lazy `depths`).
struct WorkerScratch {
    eval: EvalScratch,
    bearoff: BearoffScratch,
    depths: Vec<DepthScratch>,
}

impl WorkerScratch {
    fn new(model: &Model) -> Self {
        let mut depths = Vec::with_capacity(MAX_DEPTH);
        depths.push(DepthScratch::new());
        Self {
            eval: EvalScratch::new(model),
            bearoff: BearoffScratch::new(),
            depths,
        }
    }
}

#[inline]
fn ensure_depths(depths: &mut Vec<DepthScratch>, needed: usize) {
    while depths.len() < needed {
        depths.push(DepthScratch::new());
    }
}

/// RAII guard that returns checked-out worker scratches to `Engine::scratch_pool` on drop
/// (including early `?` returns on cancellation or panics).
struct ScratchGuard<'a> {
    pool: &'a Mutex<Vec<WorkerScratch>>,
    scratches: Vec<WorkerScratch>,
}

impl<'a> ScratchGuard<'a> {
    fn checkout(pool: &'a Mutex<Vec<WorkerScratch>>, model: &Model, count: usize) -> Self {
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
            scratches.push(WorkerScratch::new(model));
        }
        Self { pool, scratches }
    }
}

impl Drop for ScratchGuard<'_> {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.pool.lock() {
            guard.append(&mut self.scratches);
        }
    }
}

/// RAII guard returning a checked-out [`SearchScratch`] to `Engine::search_scratch_pool` on drop.
struct SearchScratchGuard<'a> {
    pool: &'a Mutex<Vec<SearchScratch>>,
    scratch: Option<SearchScratch>,
}

impl<'a> SearchScratchGuard<'a> {
    fn checkout(pool: &'a Mutex<Vec<SearchScratch>>, model: &Model) -> Self {
        let scratch = pool
            .lock()
            .ok()
            .and_then(|mut g| g.pop())
            .unwrap_or_else(|| SearchScratch::new(model));
        Self {
            pool,
            scratch: Some(scratch),
        }
    }

    #[inline]
    fn get_mut(&mut self) -> &mut SearchScratch {
        self.scratch.as_mut().expect("scratch checked out")
    }
}

impl Drop for SearchScratchGuard<'_> {
    fn drop(&mut self) {
        if let Some(s) = self.scratch.take() {
            if let Ok(mut guard) = self.pool.lock() {
                guard.push(s);
            }
        }
    }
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
fn money_ctx_tag(mode: EngineMode, board_turn: i32, cube: Option<CubeState>) -> u64 {
    if !mode.is_cubeful() {
        return 0;
    }
    let c = cube.expect("cubeful mode requires CubeState");
    let persp = c.persp_for(board_turn) as u64;
    persp | ((c.jacoby as u64) << 2)
}

/// Deduplicated closure of `req_cubes` for `V(board, req_cubes, d)`:
/// includes `after_take(board.turn)` for every context that can legally offer a double
/// when `fold_cube == true`.
struct CubeClosure {
    w_cubes: [CubeState; MAX_MONEY_CTXS],
    w_len: usize,
    nd_slot: [usize; MAX_MONEY_CTXS],
    at_slot: [Option<usize>; MAX_MONEY_CTXS],
}

fn build_cube_closure(req_cubes: &[CubeState], board_turn: i32, fold_cube: bool) -> CubeClosure {
    let mut w_cubes = [CubeState::default(); MAX_MONEY_CTXS];
    let mut w_tags = [0u64; MAX_MONEY_CTXS];
    let mut w_len = 0usize;
    let mut nd_slot = [0usize; MAX_MONEY_CTXS];
    let mut at_slot = [None; MAX_MONEY_CTXS];

    let mut intern = |c: CubeState| -> usize {
        let tag = (c.persp_for(board_turn) as u64) | ((c.jacoby as u64) << 2);
        for (idx, &t) in w_tags.iter().enumerate().take(w_len) {
            if t == tag {
                return idx;
            }
        }
        let idx = w_len;
        debug_assert!(idx < MAX_MONEY_CTXS);
        w_cubes[idx] = c;
        w_tags[idx] = tag;
        w_len += 1;
        idx
    };

    for (i, &c) in req_cubes.iter().enumerate() {
        nd_slot[i] = intern(c);
    }
    if fold_cube {
        for (i, &c) in req_cubes.iter().enumerate() {
            if c.can_offer(board_turn) {
                at_slot[i] = Some(intern(c.after_take(board_turn)));
            }
        }
    }

    CubeClosure {
        w_cubes,
        w_len,
        nd_slot,
        at_slot,
    }
}

/// One entry in a roll's reply list for parallel `d >= 2` reduction (preserving exact reply order).
#[derive(Clone, Copy)]
enum PlanEntry {
    Terminal { gr: u8 },
    Child { task_idx: usize, ctx_mask: u8 },
}

/// One flat parallel sub-task (`V(child, sub_cubes, d - 1)`).
#[derive(Clone, Copy)]
struct FlatChildTask {
    board: BoardState,
    sub_cubes: [CubeState; MAX_MONEY_CTXS],
    sub_map: [u8; MAX_MONEY_CTXS],
    sub_len: u8,
    depth_child: u8,
}

/// Result of one `FlatChildTask` (flipped to parent mover's view, indexed by `miss_idx`).
#[derive(Clone, Copy, Default)]
struct FlatTaskResult {
    vals: [f64; MAX_MONEY_CTXS],
    secs: [f64; MAX_MONEY_CTXS],
}

/// Pre-screened level-1 plan for one `W(board, cubes, d >= 2)` node so all kept children
/// across 21 rolls (and across multiple root candidates) can execute as one flat `rayon` worklist.
struct L1Plan {
    board: BoardState,
    depth: u8,
    out_vals: [f64; MAX_MONEY_CTXS],
    out_secs: [f64; MAX_MONEY_CTXS],
    n_miss: usize,
    miss_orig: [usize; MAX_MONEY_CTXS],
    miss_cubes: [CubeState; MAX_MONEY_CTXS],
    miss_tags: [u64; MAX_MONEY_CTXS],
    fhash: u64,
    chash: u64,
    roll_is_pass: [bool; 21],
    pass_task_idx: Option<usize>,
    roll_offsets: [usize; 22],
    entries: Vec<PlanEntry>,
}

/// Thread-safe (`Send + Sync`) PureTD expectimax search engine.
///
/// Immutable model and shared `Arc<TranspositionCache>` / `Arc<rayon::ThreadPool>` allow
/// concurrent evaluation from multiple threads with zero inner-loop allocations.
pub struct Engine {
    model: Arc<Model>,
    mode: EngineMode,
    bearoff: Option<Arc<dyn BearoffLookup>>,
    met: Arc<MatchEquityTable>,
    config: SearchConfig,
    cache: Arc<TranspositionCache>,
    pool: Option<Arc<rayon::ThreadPool>>,
    scratch_pool: Arc<Mutex<Vec<WorkerScratch>>>,
    search_scratch_pool: Arc<Mutex<Vec<SearchScratch>>>,
    match_scratch_pool: Arc<Mutex<Vec<MatchWorkerScratch>>>,
}

fn build_opt_pool(threads: usize) -> Result<Option<Arc<rayon::ThreadPool>>, SearchError> {
    let n = threads.max(1);
    if n <= 1 {
        Ok(None)
    } else {
        Ok(Some(Arc::new(build_pcore_pool(n).map_err(|e| {
            SearchError::InvalidArguments(format!("thread pool error: {e}"))
        })?)))
    }
}

impl Engine {
    /// Open a format-2 BGNV model file in its native mode (`Prob`, `Equity`, `Cubeful`, or `Prob5`).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SearchError> {
        let model = Arc::new(Model::load(path)?);
        let mode = EngineMode::from_model_kind(model.kind());
        Self::from_model(model, mode)
    }

    /// Open a `perspective196` `prob5` BGNV model in Janowski cubeful money mode (`Prob5Jan`).
    pub fn open_janowski(path: impl AsRef<Path>) -> Result<Self, SearchError> {
        let model = Arc::new(Model::load(path)?);
        if model.kind() != EngineKind::Prob5 {
            return Err(SearchError::IncompatibleModel(format!(
                "open_janowski requires a Prob5 model, got {:?}",
                model.kind()
            )));
        }
        Self::from_model(model, EngineMode::Prob5Jan)
    }

    /// Construct an engine from a loaded [`Model`] and explicit [`EngineMode`] with mode defaults.
    pub fn from_model(model: Arc<Model>, mode: EngineMode) -> Result<Self, SearchError> {
        let config = SearchConfig::default_for_mode(mode);
        Self::from_model_with_config(model, mode, config)
    }

    /// Construct an engine from a loaded [`Model`], explicit [`EngineMode`], and [`SearchConfig`],
    /// allocating the requested cache and thread pool exactly once.
    pub fn from_model_with_config(
        model: Arc<Model>,
        mode: EngineMode,
        config: SearchConfig,
    ) -> Result<Self, SearchError> {
        if !mode.is_compatible_with(model.kind()) {
            return Err(SearchError::IncompatibleModel(format!(
                "engine mode {mode:?} is incompatible with model kind {:?}",
                model.kind()
            )));
        }
        config.validate(mode)?;
        let cache = Arc::new(TranspositionCache::with_options(
            config.cache_mb,
            config.cache_stats,
        ));
        let pool = build_opt_pool(config.threads)?;
        Ok(Self {
            model,
            mode,
            bearoff: None,
            met: Arc::new(MatchEquityTable::kazaross_xg2()),
            config,
            cache,
            pool,
            scratch_pool: Arc::default(),
            search_scratch_pool: Arc::default(),
            match_scratch_pool: Arc::default(),
        })
    }

    /// Return a shallow handle to this engine configured with a custom [`MatchEquityTable`].
    ///
    /// Shares the immutable neural-net weights, bearoff tables, thread pool, and transposition
    /// cache (match cache keys include `met.id_hash()` so distinct tables never collide).
    pub fn with_met(&self, met: Arc<MatchEquityTable>) -> Self {
        self.shared_handle(met, self.config)
    }

    fn shared_handle(&self, met: Arc<MatchEquityTable>, config: SearchConfig) -> Self {
        Self {
            model: Arc::clone(&self.model),
            mode: self.mode,
            bearoff: self.bearoff.as_ref().map(Arc::clone),
            met,
            config,
            cache: Arc::clone(&self.cache),
            pool: self.pool.as_ref().map(Arc::clone),
            scratch_pool: Arc::clone(&self.scratch_pool),
            search_scratch_pool: Arc::clone(&self.search_scratch_pool),
            match_scratch_pool: Arc::clone(&self.match_scratch_pool),
        }
    }

    /// Replace this engine's [`MatchEquityTable`] in place.
    pub fn set_met(&mut self, met: Arc<MatchEquityTable>) {
        self.met = met;
    }

    /// Active [`MatchEquityTable`] used for match-play search (defaults to Kazaross-XG2).
    #[inline]
    pub fn met(&self) -> &Arc<MatchEquityTable> {
        &self.met
    }

    /// Attach a read-only bearoff table store (builder pattern).
    pub fn with_bearoff(mut self, bearoff: Arc<dyn BearoffLookup>) -> Self {
        self.bearoff = Some(bearoff);
        self
    }

    /// Attach or detach a read-only bearoff table store.
    pub fn set_bearoff(&mut self, bearoff: Option<Arc<dyn BearoffLookup>>) {
        self.bearoff = bearoff;
    }

    /// Configure the transposition cache budget in MiB (`0` disables caching; builder pattern).
    pub fn with_cache_mb(mut self, cache_mb: usize) -> Self {
        self.config.cache_mb = cache_mb;
        self.cache = Arc::new(TranspositionCache::with_options(
            cache_mb,
            self.config.cache_stats,
        ));
        self
    }

    /// Configure the worker thread count (`<= 1` uses the single-thread fast path; builder pattern).
    pub fn with_threads(mut self, threads: usize) -> Self {
        let n = threads.max(1);
        self.config.threads = n;
        self.pool =
            build_opt_pool(n).expect("failed to build rayon thread pool for requested threads");
        self
    }

    /// O(1) logical clear of the transposition cache (generation counter increment).
    #[inline]
    pub fn clear_cache(&self) {
        self.cache.clear();
    }

    /// Read current transposition cache telemetry counters.
    #[inline]
    pub fn cache_stats(&self) -> CacheStats {
        self.cache.stats()
    }

    /// Apply a custom [`SearchConfig`] (builder pattern).
    pub fn with_config(mut self, config: SearchConfig) -> Result<Self, SearchError> {
        self.set_config(config)?;
        Ok(self)
    }

    /// Update the engine's [`SearchConfig`].
    pub fn set_config(&mut self, config: SearchConfig) -> Result<(), SearchError> {
        config.validate(self.mode)?;
        let cache_changed = config.cache_mb != self.config.cache_mb
            || config.cache_stats != self.config.cache_stats;
        let threads_changed = config.threads.max(1) != self.config.threads.max(1);
        self.config = config;
        if cache_changed {
            self.cache = Arc::new(TranspositionCache::with_options(
                config.cache_mb,
                config.cache_stats,
            ));
        }
        if threads_changed {
            self.pool = build_opt_pool(config.threads)?;
        }
        Ok(())
    }

    /// Allocate per-thread [`SearchScratch`] sized for this engine's model.
    #[inline]
    pub fn new_scratch(&self) -> SearchScratch {
        SearchScratch::new(&self.model)
    }

    #[inline]
    pub fn model(&self) -> &Arc<Model> {
        &self.model
    }

    #[inline]
    pub fn mode(&self) -> EngineMode {
        self.mode
    }

    #[inline]
    pub fn config(&self) -> &SearchConfig {
        &self.config
    }

    #[inline]
    pub fn bearoff(&self) -> Option<&Arc<dyn BearoffLookup>> {
        self.bearoff.as_ref()
    }

    #[inline]
    pub fn threads(&self) -> usize {
        self.config.threads.max(1)
    }

    #[inline]
    pub fn cache_mb(&self) -> usize {
        self.config.cache_mb
    }

    /// True when parallel execution on `self.pool` should be used (avoids nested oversubscription
    /// when a caller is already running inside an outer `rayon` parallel iterator).
    #[inline]
    pub(crate) fn use_parallel_pool(&self) -> bool {
        self.threads() > 1 && rayon::current_thread_index().is_none()
    }

    #[inline]
    pub(crate) fn bearoff_ref(&self) -> Option<&dyn BearoffLookup> {
        self.bearoff.as_deref()
    }

    #[inline]
    pub(crate) fn cache_ref(&self) -> &TranspositionCache {
        &self.cache
    }

    #[inline]
    pub(crate) fn pool_ref(&self) -> &rayon::ThreadPool {
        self.pool
            .as_deref()
            .expect("parallel pool accessed when threads <= 1")
    }

    #[inline]
    pub(crate) fn match_scratch_pool(&self) -> &Mutex<Vec<MatchWorkerScratch>> {
        &self.match_scratch_pool
    }

    #[inline]
    fn effective_config_hash(&self, short_circuit_bearoff: bool) -> u64 {
        let mut cfg = self.config;
        if !short_circuit_bearoff {
            cfg.bearoff_leaves_only = true;
        }
        cfg.config_hash(self.mode, self.bearoff.is_some())
    }

    #[inline]
    fn cache_get_opt(
        &self,
        local_cache: Option<&LocalTranspositionCache>,
        board: &BoardState,
        depth: u8,
        ctx_tag: u64,
        fhash: u64,
        chash: u64,
    ) -> Option<(f64, f64)> {
        if depth == 0 {
            return None;
        }
        let val = if let Some(lc) = local_cache {
            if !lc.is_enabled() {
                return None;
            }
            let key = CacheKey::new(board, false, depth, ctx_tag, fhash, chash);
            lc.get(&key)?
        } else {
            if !self.cache.is_enabled() {
                return None;
            }
            let key = CacheKey::new(board, false, depth, ctx_tag, fhash, chash);
            self.cache.get(&key)?
        };
        match val {
            CacheValue::Scalar(v) => Some((v, 0.0)),
            CacheValue::Janowski { val, sec } => Some((val, sec)),
            CacheValue::Prob5(p) => Some((bgc_jan_cubeless_equity(&p), 0.0)),
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn cache_put_opt(
        &self,
        local_cache: Option<&mut LocalTranspositionCache>,
        board: &BoardState,
        depth: u8,
        ctx_tag: u64,
        fhash: u64,
        chash: u64,
        val: f64,
        sec: f64,
    ) {
        if depth == 0 {
            return;
        }
        let cv = if self.mode == EngineMode::Prob5Jan {
            CacheValue::Janowski { val, sec }
        } else {
            CacheValue::Scalar(val)
        };
        if let Some(lc) = local_cache {
            if !lc.is_enabled() {
                return;
            }
            let key = CacheKey::new(board, false, depth, ctx_tag, fhash, chash);
            lc.put(&key, cv);
        } else {
            if !self.cache.is_enabled() {
                return;
            }
            let key = CacheKey::new(board, false, depth, ctx_tag, fhash, chash);
            self.cache.put(&key, cv);
        }
    }

    #[inline]
    fn cache_get(
        &self,
        board: &BoardState,
        depth: u8,
        ctx_tag: u64,
        fhash: u64,
        chash: u64,
    ) -> Option<(f64, f64)> {
        self.cache_get_opt(None, board, depth, ctx_tag, fhash, chash)
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn cache_put(
        &self,
        board: &BoardState,
        depth: u8,
        ctx_tag: u64,
        fhash: u64,
        chash: u64,
        val: f64,
        sec: f64,
    ) {
        self.cache_put_opt(None, board, depth, ctx_tag, fhash, chash, val, sec);
    }

    #[inline]
    fn require_cube(&self, cube: Option<CubeState>) -> Result<Option<CubeState>, SearchError> {
        if self.mode.is_cubeful() {
            let c = cube.ok_or(SearchError::MissingCube)?;
            c.validate()?;
            Ok(Some(c))
        } else {
            Ok(None)
        }
    }

    #[inline]
    fn check_depth(plies: u8) -> Result<(), SearchError> {
        if (plies as usize) > MAX_DEPTH {
            Err(SearchError::UnsupportedDepth(plies))
        } else {
            Ok(())
        }
    }

    // ── Core W (post-cube) and V (pre-cube) recursion ────────────────

    /// Post-cube evaluation `W(board, cube, plies)` from `board.turn`'s view (`0..=MAX_DEPTH`).
    ///
    /// Value AFTER any cube decision at `board` has already been made (the mover rolls immediately).
    pub fn eval_post_cube(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        plies: u8,
        scratch: &mut SearchScratch,
    ) -> Result<f64, SearchError> {
        self.eval_post_cube_with_dedup(board, cube, plies, true, scratch)
    }

    /// Cancellable post-cube evaluation `W(board, cube, plies)` from `board.turn`'s view.
    pub fn eval_post_cube_cancellable(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        plies: u8,
        cancel: &CancelToken,
        scratch: &mut SearchScratch,
    ) -> Result<f64, SearchError> {
        Self::check_depth(plies)?;
        check_cancel(Some(cancel))?;
        let cube = self.require_cube(cube)?;
        let cubes_buf;
        let cubes: &[CubeState] = match cube {
            Some(c) => {
                cubes_buf = [c];
                &cubes_buf
            }
            None => &[],
        };
        let (vals, _) = self.eval_post_cube_entry(
            board,
            cubes,
            plies,
            true,
            true,
            self.config.level1_filter,
            Some(cancel),
            scratch,
        )?;
        Ok(vals[0])
    }

    /// Post-cube evaluation `W(board, cube, plies)` with explicit `expand21` dedup toggle
    /// (for 0-ULP dedup equivalence testing).
    pub fn eval_post_cube_with_dedup(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        plies: u8,
        dedup: bool,
        scratch: &mut SearchScratch,
    ) -> Result<f64, SearchError> {
        Self::check_depth(plies)?;
        let cube = self.require_cube(cube)?;
        let cubes_buf;
        let cubes: &[CubeState] = match cube {
            Some(c) => {
                cubes_buf = [c];
                &cubes_buf
            }
            None => &[],
        };
        let (vals, _) = self.eval_post_cube_entry(
            board,
            cubes,
            plies,
            true,
            dedup,
            self.config.level1_filter,
            None,
            scratch,
        )?;
        Ok(vals[0])
    }

    /// Pre-cube evaluation `V(board, cube, plies)` from `board.turn`'s view (`0..=MAX_DEPTH`).
    ///
    /// Value BEFORE the mover's cube decision at `board` (folds the mover's double/no-double
    /// option with `THEIRS` context closure when `can_offer` holds and `cube_levels != None`).
    pub fn eval_pre_cube(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        plies: u8,
        scratch: &mut SearchScratch,
    ) -> Result<f64, SearchError> {
        Self::check_depth(plies)?;
        let cube = self.require_cube(cube)?;
        let (v, _) = self.eval_pre_cube_entry(
            board,
            cube,
            plies,
            true,
            true,
            self.config.level1_filter,
            None,
            scratch,
        )?;
        Ok(v)
    }

    /// Cancellable pre-cube evaluation `V(board, cube, plies)` from `board.turn`'s view.
    pub fn eval_pre_cube_cancellable(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        plies: u8,
        cancel: &CancelToken,
        scratch: &mut SearchScratch,
    ) -> Result<f64, SearchError> {
        Self::check_depth(plies)?;
        check_cancel(Some(cancel))?;
        let cube = self.require_cube(cube)?;
        let (v, _) = self.eval_pre_cube_entry(
            board,
            cube,
            plies,
            true,
            true,
            self.config.level1_filter,
            Some(cancel),
            scratch,
        )?;
        Ok(v)
    }

    /// Top-level `V(board, cube, plies)` entry that dispatches `plies >= 2` through the
    /// parallel `L1Plan` executor when `self.threads() > 1`.
    #[allow(clippy::too_many_arguments)]
    fn eval_pre_cube_entry(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        plies: u8,
        short_circuit_bearoff: bool,
        dedup: bool,
        level1_filter: MoveFilter,
        cancel: Option<&CancelToken>,
        scratch: &mut SearchScratch,
    ) -> Result<(f64, f64), SearchError> {
        check_cancel(cancel)?;
        if plies == 0 {
            let v = leaf_pre_cube_single(
                &self.model,
                self.mode,
                board,
                cube,
                self.bearoff_ref(),
                &self.config,
                &mut scratch.eval,
                &mut scratch.bearoff,
            );
            return Ok((v, 0.0));
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        let allow_sc = short_circuit_bearoff && !self.config.bearoff_leaves_only;
        if allow_sc {
            let req_buf;
            let req: &[CubeState] = match cube {
                Some(c) => {
                    req_buf = [c];
                    &req_buf
                }
                None => &[],
            };
            if let Some((vals, secs)) = self.try_bearoff_pre_cube(board, req, &mut scratch.bearoff)
            {
                return Ok((vals[0], secs[0]));
            }
        }

        if !self.mode.is_cubeful() {
            let (w, s) = self.eval_post_cube_entry(
                board,
                &[],
                plies,
                short_circuit_bearoff,
                dedup,
                level1_filter,
                cancel,
                scratch,
            )?;
            return Ok((w[0], s[0]));
        }

        let c = cube.expect("cubeful mode requires cube");
        let fold_cube = self.config.cube_levels != CubeLevels::None
            && (self.mode == EngineMode::Cubeful || self.config.cube_fold);
        let closure = build_cube_closure(&[c], board.turn, fold_cube);
        let (w_vals, w_secs) = self.eval_post_cube_entry(
            board,
            &closure.w_cubes[..closure.w_len],
            plies,
            short_circuit_bearoff,
            dedup,
            level1_filter,
            cancel,
            scratch,
        )?;
        let v_nd = w_vals[closure.nd_slot[0]];
        let sec = w_secs[closure.nd_slot[0]];
        let val = if let Some(at_idx) = closure.at_slot[0] {
            let v_dt = 2.0 * w_vals[at_idx];
            let force_jacoby_cash =
                self.mode == EngineMode::Cubeful && !self.config.parity_internal_fold;
            fold_money_cube(
                v_nd,
                v_dt,
                c.persp_for(board.turn),
                c.jacoby,
                force_jacoby_cash,
            )
        } else {
            v_nd
        };
        Ok((val, sec))
    }

    #[inline]
    fn inner_filters_for(&self, plies: u8, level1_filter: MoveFilter) -> [MoveFilter; 2] {
        if plies >= 3 {
            [
                self.config.level2_filter.unwrap_or(level1_filter),
                level1_filter,
            ]
        } else {
            [level1_filter, level1_filter]
        }
    }

    /// Top-level `W(board, cubes, plies)` entry that dispatches `plies >= 2` through the
    /// parallel flat worklist when `self.threads() > 1 && dedup`.
    #[allow(clippy::too_many_arguments)]
    fn eval_post_cube_entry(
        &self,
        board: &BoardState,
        cubes: &[CubeState],
        plies: u8,
        short_circuit_bearoff: bool,
        dedup: bool,
        level1_filter: MoveFilter,
        cancel: Option<&CancelToken>,
        scratch: &mut SearchScratch,
    ) -> Result<([f64; MAX_MONEY_CTXS], [f64; MAX_MONEY_CTXS]), SearchError> {
        let inner_filters = self.inner_filters_for(plies, level1_filter);
        self.eval_post_cube_entry_filters(
            board,
            cubes,
            plies,
            short_circuit_bearoff,
            dedup,
            inner_filters,
            cancel,
            scratch,
        )
    }

    /// Top-level `W(board, cubes, plies)` entry with explicit `[d2_filter, d3_filter]`.
    #[allow(clippy::too_many_arguments)]
    fn eval_post_cube_entry_filters(
        &self,
        board: &BoardState,
        cubes: &[CubeState],
        plies: u8,
        short_circuit_bearoff: bool,
        dedup: bool,
        inner_filters: [MoveFilter; 2],
        cancel: Option<&CancelToken>,
        scratch: &mut SearchScratch,
    ) -> Result<([f64; MAX_MONEY_CTXS], [f64; MAX_MONEY_CTXS]), SearchError> {
        check_cancel(cancel)?;
        if plies >= 2 && self.use_parallel_pool() && dedup {
            if board.is_game_over() {
                return Err(SearchError::TerminalPosition);
            }
            let mut tasks = Vec::new();
            ensure_depths(&mut scratch.depths, 1);
            let mut plan = self.build_l1_plan_raw(
                board,
                cubes,
                plies,
                short_circuit_bearoff,
                inner_filters,
                &mut tasks,
                &mut scratch.eval,
                &mut scratch.bearoff,
                &mut scratch.depths[0],
            )?;
            if !tasks.is_empty() {
                let results =
                    self.execute_flat_tasks(&tasks, short_circuit_bearoff, inner_filters, cancel)?;
                self.finalize_l1_plan(&mut plan, &results, true);
            } else if plan.n_miss > 0 {
                // All 21 rolls were purely terminal (no child tasks to run).
                self.finalize_l1_plan(&mut plan, &[], true);
            }
            return Ok((plan.out_vals, plan.out_secs));
        }

        ensure_depths(&mut scratch.depths, plies as usize);
        self.eval_post_cube_multi_seq(
            board,
            cubes,
            plies,
            short_circuit_bearoff,
            dedup,
            inner_filters,
            cancel,
            &mut scratch.eval,
            &mut scratch.bearoff,
            &mut scratch.depths,
            scratch.local_cache.as_mut(),
            None,
        )
    }

    /// Check exact gammon-free bearoff short-circuit for pre-cube `V(board, req_cubes, d >= 1)`.
    fn try_bearoff_pre_cube(
        &self,
        board: &BoardState,
        req_cubes: &[CubeState],
        bo_scratch: &mut BearoffScratch,
    ) -> Option<([f64; MAX_MONEY_CTXS], [f64; MAX_MONEY_CTXS])> {
        let bo = self.bearoff_ref()?;
        match self.mode {
            EngineMode::Cubeful => {
                let fold = self.config.cube_levels != CubeLevels::None;
                let mut out_v = [0.0; MAX_MONEY_CTXS];
                if req_cubes.len() == 1 {
                    let persp = req_cubes[0].persp_for(board.turn);
                    out_v[0] =
                        bo.race_equity(board, persp, fold, self.config.bearoff_hazard, bo_scratch)?;
                } else {
                    let eqs =
                        bo.race_equities_all(board, fold, self.config.bearoff_hazard, bo_scratch)?;
                    for (i, &c) in req_cubes.iter().enumerate() {
                        out_v[i] = eqs[c.persp_for(board.turn) as usize];
                    }
                }
                Some((out_v, [0.0; MAX_MONEY_CTXS]))
            }
            EngineMode::Prob5Jan => {
                let fold = self.config.cube_fold && self.config.cube_levels != CubeLevels::None;
                let single_persp = if req_cubes.len() == 1 {
                    Some(req_cubes[0].persp_for(board.turn))
                } else {
                    None
                };
                match bo.jan_leaf_eval(
                    board,
                    single_persp,
                    fold,
                    self.config.bearoff_hazard,
                    bo_scratch,
                )? {
                    BearoffJanEval::Exact { eqs, win_prob, .. } => {
                        let sec_val = 2.0 * win_prob - 1.0;
                        let mut out_v = [0.0; MAX_MONEY_CTXS];
                        let mut out_s = [0.0; MAX_MONEY_CTXS];
                        for (i, &c) in req_cubes.iter().enumerate() {
                            out_v[i] = eqs[c.persp_for(board.turn) as usize];
                            out_s[i] = sec_val;
                        }
                        Some((out_v, out_s))
                    }
                    BearoffJanEval::Probs5(_) => None,
                }
            }
            EngineMode::Prob5 if self.config.prob5_bearoff => {
                let p0 = bo.ts_win_prob(board)?;
                let mut out_v = [0.0; MAX_MONEY_CTXS];
                out_v[0] = 2.0 * p0 - 1.0;
                Some((out_v, [0.0; MAX_MONEY_CTXS]))
            }
            _ => None,
        }
    }

    /// Check exact gammon-free bearoff short-circuit for post-cube `W(board, cubes, d >= 1)`.
    fn try_bearoff_post_cube(
        &self,
        board: &BoardState,
        cubes: &[CubeState],
        bo_scratch: &mut BearoffScratch,
    ) -> Option<([f64; MAX_MONEY_CTXS], [f64; MAX_MONEY_CTXS])> {
        let bo = self.bearoff_ref()?;
        match self.mode {
            EngineMode::Cubeful => {
                let mut out_v = [0.0; MAX_MONEY_CTXS];
                if cubes.len() == 2
                    && cubes[0].persp_for(board.turn) != CubePerspective::Theirs
                    && cubes[1].persp_for(board.turn) == CubePerspective::Theirs
                {
                    let persp0 = cubes[0].persp_for(board.turn);
                    let (nd, dt) =
                        bo.race_cube_values(board, persp0, self.config.bearoff_hazard, bo_scratch)?;
                    out_v[0] = nd;
                    out_v[1] = dt * 0.5;
                } else if cubes.len() == 1 {
                    let persp = cubes[0].persp_for(board.turn);
                    out_v[0] = bo.race_equity(
                        board,
                        persp,
                        false,
                        self.config.bearoff_hazard,
                        bo_scratch,
                    )?;
                } else {
                    let eqs =
                        bo.race_equities_all(board, false, self.config.bearoff_hazard, bo_scratch)?;
                    for (i, &c) in cubes.iter().enumerate() {
                        out_v[i] = eqs[c.persp_for(board.turn) as usize];
                    }
                }
                Some((out_v, [0.0; MAX_MONEY_CTXS]))
            }
            EngineMode::Prob5Jan => {
                let is_cube_pair = cubes.len() == 2
                    && cubes[0].persp_for(board.turn) != CubePerspective::Theirs
                    && cubes[1].persp_for(board.turn) == CubePerspective::Theirs;
                if is_cube_pair {
                    let tier = bo.exact_tier(board, self.config.bearoff_hazard);
                    if tier == BearoffTier::None {
                        return None;
                    }
                    let persp0 = cubes[0].persp_for(board.turn);
                    let (nd, dt) = bo
                        .race_cube_values(board, persp0, self.config.bearoff_hazard, bo_scratch)
                        .expect("exact tier must yield race_cube_values");
                    let p0 = match tier {
                        BearoffTier::TwoSided => bo.ts_win_prob(board).unwrap_or(0.5),
                        BearoffTier::Hazard => bo.exact_probs5(board).map_or(0.5, |p| p[0]),
                        BearoffTier::None => unreachable!(),
                    };
                    let sec_val = 2.0 * p0 - 1.0;
                    let mut out_v = [0.0; MAX_MONEY_CTXS];
                    let mut out_s = [0.0; MAX_MONEY_CTXS];
                    out_v[0] = nd;
                    out_v[1] = dt * 0.5;
                    out_s[0] = sec_val;
                    out_s[1] = sec_val;
                    return Some((out_v, out_s));
                }
                let single_persp = if cubes.len() == 1 {
                    Some(cubes[0].persp_for(board.turn))
                } else {
                    None
                };
                match bo.jan_leaf_eval(
                    board,
                    single_persp,
                    false,
                    self.config.bearoff_hazard,
                    bo_scratch,
                )? {
                    BearoffJanEval::Exact { eqs, win_prob, .. } => {
                        let sec_val = 2.0 * win_prob - 1.0;
                        let mut out_v = [0.0; MAX_MONEY_CTXS];
                        let mut out_s = [0.0; MAX_MONEY_CTXS];
                        for (i, &c) in cubes.iter().enumerate() {
                            out_v[i] = eqs[c.persp_for(board.turn) as usize];
                            out_s[i] = sec_val;
                        }
                        Some((out_v, out_s))
                    }
                    BearoffJanEval::Probs5(_) => None,
                }
            }
            EngineMode::Prob5 if self.config.prob5_bearoff => {
                let p0 = bo.ts_win_prob(board)?;
                let mut out_v = [0.0; MAX_MONEY_CTXS];
                out_v[0] = 2.0 * p0 - 1.0;
                Some((out_v, [0.0; MAX_MONEY_CTXS]))
            }
            _ => None,
        }
    }

    /// Sequential recursive `V(board, req_cubes, plies)` using depth-indexed scratch slice.
    #[allow(clippy::too_many_arguments)]
    fn eval_pre_cube_multi_seq(
        &self,
        board: &BoardState,
        req_cubes: &[CubeState],
        plies: u8,
        short_circuit_bearoff: bool,
        dedup: bool,
        inner_filters: [MoveFilter; 2],
        cancel: Option<&CancelToken>,
        eval: &mut EvalScratch,
        bo_scratch: &mut BearoffScratch,
        depths: &mut [DepthScratch],
        local_cache: Option<&mut LocalTranspositionCache>,
        leaf_table: Option<&Prob5Table>,
    ) -> Result<([f64; MAX_MONEY_CTXS], [f64; MAX_MONEY_CTXS]), SearchError> {
        check_cancel(cancel)?;
        if plies == 0 {
            let mut out_v = [0.0; MAX_MONEY_CTXS];
            let n = if self.mode.is_cubeful() {
                req_cubes.len()
            } else {
                1
            };
            for (i, slot) in out_v.iter_mut().enumerate().take(n) {
                *slot = leaf_pre_cube_single(
                    &self.model,
                    self.mode,
                    board,
                    req_cubes.get(i).copied(),
                    self.bearoff_ref(),
                    &self.config,
                    eval,
                    bo_scratch,
                );
            }
            return Ok((out_v, [0.0; MAX_MONEY_CTXS]));
        }

        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        let allow_sc = short_circuit_bearoff && !self.config.bearoff_leaves_only;
        if allow_sc {
            if let Some(res) = self.try_bearoff_pre_cube(board, req_cubes, bo_scratch) {
                return Ok(res);
            }
        }

        if !self.mode.is_cubeful() {
            return self.eval_post_cube_multi_seq(
                board,
                &[],
                plies,
                short_circuit_bearoff,
                dedup,
                inner_filters,
                cancel,
                eval,
                bo_scratch,
                depths,
                local_cache,
                leaf_table,
            );
        }

        let fold_cube = self.config.cube_levels != CubeLevels::None
            && (self.mode == EngineMode::Cubeful || self.config.cube_fold);
        let closure = build_cube_closure(req_cubes, board.turn, fold_cube);
        let (w_vals, w_secs) = self.eval_post_cube_multi_seq(
            board,
            &closure.w_cubes[..closure.w_len],
            plies,
            short_circuit_bearoff,
            dedup,
            inner_filters,
            cancel,
            eval,
            bo_scratch,
            depths,
            local_cache,
            leaf_table,
        )?;

        let mut out_vals = [0.0; MAX_MONEY_CTXS];
        let mut out_secs = [0.0; MAX_MONEY_CTXS];
        let force_jacoby_cash =
            self.mode == EngineMode::Cubeful && !self.config.parity_internal_fold;
        for (i, &c) in req_cubes.iter().enumerate() {
            let v_nd = w_vals[closure.nd_slot[i]];
            out_secs[i] = w_secs[closure.nd_slot[i]];
            if let Some(at_idx) = closure.at_slot[i] {
                let v_dt = 2.0 * w_vals[at_idx];
                out_vals[i] = fold_money_cube(
                    v_nd,
                    v_dt,
                    c.persp_for(board.turn),
                    c.jacoby,
                    force_jacoby_cash,
                );
            } else {
                out_vals[i] = v_nd;
            }
        }
        Ok((out_vals, out_secs))
    }

    /// Sequential recursive `W(board, cubes, plies)` for `0..=MAX_DEPTH` plies, evaluating
    /// 1..=3 cube contexts simultaneously with per-context transposition cache probes/stores
    /// and cross-roll `kept_mask` child deduplication.
    #[allow(clippy::too_many_arguments)]
    fn eval_post_cube_multi_seq(
        &self,
        board: &BoardState,
        cubes: &[CubeState],
        plies: u8,
        short_circuit_bearoff: bool,
        dedup: bool,
        inner_filters: [MoveFilter; 2],
        cancel: Option<&CancelToken>,
        eval: &mut EvalScratch,
        bo_scratch: &mut BearoffScratch,
        depths: &mut [DepthScratch],
        mut local_cache: Option<&mut LocalTranspositionCache>,
        leaf_table: Option<&Prob5Table>,
    ) -> Result<([f64; MAX_MONEY_CTXS], [f64; MAX_MONEY_CTXS]), SearchError> {
        check_cancel(cancel)?;
        if plies == 0 {
            return self.eval_post_cube_0ply_multi(
                board,
                cubes,
                short_circuit_bearoff,
                eval,
                bo_scratch,
            );
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        let allow_sc = short_circuit_bearoff && !self.config.bearoff_leaves_only;
        if allow_sc {
            if let Some(res) = self.try_bearoff_post_cube(board, cubes, bo_scratch) {
                return Ok(res);
            }
        }

        let n_ctx = if self.mode.is_cubeful() {
            cubes.len()
        } else {
            1
        };
        let chash = self.effective_config_hash(short_circuit_bearoff);
        let fhash = filter_hash(plies, &inner_filters);
        let active_filter = if plies >= 3 {
            inner_filters[1]
        } else {
            inner_filters[0]
        };

        let mut out_vals = [0.0f64; MAX_MONEY_CTXS];
        let mut out_secs = [0.0f64; MAX_MONEY_CTXS];
        let mut miss_orig = [0usize; MAX_MONEY_CTXS];
        let mut miss_cubes = [CubeState::default(); MAX_MONEY_CTXS];
        let mut miss_tags = [0u64; MAX_MONEY_CTXS];
        let mut n_miss = 0usize;

        for i in 0..n_ctx {
            let tag = money_ctx_tag(self.mode, board.turn, cubes.get(i).copied());
            if dedup {
                if let Some((v, s)) =
                    self.cache_get_opt(local_cache.as_deref(), board, plies, tag, fhash, chash)
                {
                    out_vals[i] = v;
                    out_secs[i] = s;
                    continue;
                }
            }
            miss_orig[n_miss] = i;
            if self.mode.is_cubeful() {
                miss_cubes[n_miss] = cubes[i];
            }
            miss_tags[n_miss] = tag;
            n_miss += 1;
        }

        if n_miss == 0 {
            return Ok((out_vals, out_secs));
        }

        let d_idx = plies as usize - 1;
        let (lower_depths, cur_slice) = depths.split_at_mut(d_idx);
        let cur = &mut cur_slice[0];

        // Expand all 21 rolls with cross-roll dedup (terminals checked before encoding).
        expand21_with_dedup(board, &mut cur.expand, dedup);

        // ── d == 1 leaf reduction ────────────────────────────────────
        if plies == 1 {
            if self.mode == EngineMode::Prob5Jan {
                let leaf_player = 1 - board.turn;
                let mut branches =
                    [JanBranch::from_cube(miss_cubes[0], leaf_player); MAX_MONEY_CTXS];
                for m in 1..n_miss {
                    branches[m] = JanBranch::from_cube(miss_cubes[m], leaf_player);
                }
                leaf_jan_batch_cached(
                    &self.model,
                    &cur.expand.unique_boards,
                    &cur.expand.feats196,
                    &branches[..n_miss],
                    self.config.cube_fold,
                    self.config.cube_fold,
                    self.bearoff_ref(),
                    &self.config,
                    eval,
                    bo_scratch,
                    &mut cur.leaves,
                    leaf_table.map(|t| (t, cur.expand.unique_keys.as_slice())),
                );

                let mut acc = [0.0f64; MAX_MONEY_CTXS];
                let mut pacc = [[0.0f64; 5]; MAX_MONEY_CTXS];
                for (k, &w) in DICE_MULTIPLICITIES.iter().enumerate() {
                    let replies = cur.expand.roll_replies(k);
                    for m in 0..n_miss {
                        let mut best = JanLeaf::default();
                        let mut bv = 0.0f32;
                        let mut bs = 0.0f32;
                        let mut have = false;
                        for &rep in replies {
                            let lf = if rep.is_terminal() {
                                jan_terminal_leaf(&branches[..n_miss], rep.terminal_gr as i32)
                            } else {
                                cur.leaves.jan_leaves[rep.unique_idx as usize]
                            };
                            if jan_pick_better_opp(lf.v[m], lf.sec, have, &mut bv, &mut bs) {
                                best = lf;
                                have = true;
                            }
                        }
                        acc[m] += w * best.v[m];
                        for c in 0..5 {
                            pacc[m][c] += w * best.p[c];
                        }
                    }
                }

                for m in 0..n_miss {
                    let val = -acc[m] / 36.0;
                    let mut p = [0.0f64; 5];
                    for c in 0..5 {
                        p[c] = pacc[m][c] / 36.0;
                    }
                    let rp = flip_prob5_f64(p);
                    let sec = bgc_jan_cubeless_equity(&rp);
                    let orig = miss_orig[m];
                    out_vals[orig] = val;
                    out_secs[orig] = sec;
                    if dedup {
                        self.cache_put_opt(
                            local_cache.as_deref_mut(),
                            board,
                            1,
                            miss_tags[m],
                            fhash,
                            chash,
                            val,
                            sec,
                        );
                    }
                }
                return Ok((out_vals, out_secs));
            }

            // Prob, Equity, Prob5, Cubeful at d == 1
            let route_bearoff = match self.mode {
                EngineMode::Cubeful => self
                    .bearoff_ref()
                    .is_some_and(|bo| bo.may_reach(board, 1, self.config.bearoff_hazard)),
                EngineMode::Prob5 => self.config.prob5_bearoff && self.bearoff_ref().is_some(),
                _ => false,
            };

            let cubes_arg: &[CubeState] = if self.mode == EngineMode::Cubeful {
                &miss_cubes[..n_miss]
            } else {
                &[]
            };
            leaf_scalar_batch(
                &self.model,
                self.mode,
                &cur.expand.unique_boards,
                &cur.expand.feats196,
                cubes_arg,
                true,
                self.bearoff_ref(),
                route_bearoff,
                &self.config,
                eval,
                bo_scratch,
                &mut cur.leaves,
            );

            let grouped_pass = self.mode == EngineMode::Prob5;
            for m in 0..n_miss {
                let gc = if self.mode == EngineMode::Cubeful {
                    miss_cubes[m].gammons_count()
                } else {
                    true
                };
                let mut mins = [0.0f64; 21];
                for (k, slot) in mins.iter_mut().enumerate() {
                    let mut best = f64::INFINITY;
                    for &rep in cur.expand.roll_replies(k) {
                        let val = if rep.is_terminal() {
                            terminal_opp_value(self.mode, rep.terminal_gr as i32, gc)
                        } else {
                            cur.leaves.vals[rep.unique_idx as usize * n_miss + m]
                        };
                        if val < best {
                            best = val;
                        }
                    }
                    *slot = best;
                }

                let mut sum = 0.0f64;
                if grouped_pass {
                    if let Some(pass_idx) = cur.expand.forced_pass_unique_idx {
                        let pass_val = cur.leaves.vals[pass_idx as usize * n_miss + m];
                        sum += cur.expand.forced_pass_weight * flip_scalar(self.mode, pass_val);
                    }
                    for k in 0..21 {
                        if !cur.expand.roll_is_pass[k] {
                            sum += DICE_WEIGHTS[k] * flip_scalar(self.mode, mins[k]);
                        }
                    }
                } else {
                    for k in 0..21 {
                        sum += DICE_WEIGHTS[k] * flip_scalar(self.mode, mins[k]);
                    }
                }
                let orig = miss_orig[m];
                out_vals[orig] = sum;
                if dedup {
                    self.cache_put_opt(
                        local_cache.as_deref_mut(),
                        board,
                        1,
                        miss_tags[m],
                        fhash,
                        chash,
                        sum,
                        0.0,
                    );
                }
            }
            return Ok((out_vals, out_secs));
        }

        // ── d >= 2: 0-ply screen + per-context filter + cross-roll kept_mask dedup ──
        self.eval_0ply_screen_batch(
            board,
            &miss_cubes[..n_miss],
            &cur.expand.unique_boards,
            &cur.expand.feats196,
            eval,
            bo_scratch,
            &mut cur.leaves,
        );

        let n_unique = cur.expand.unique_boards.len();
        let all_miss_mask = (1u8 << n_miss) - 1;
        cur.kept_mask.clear();
        cur.kept_mask.resize(n_unique, 0);
        cur.reply_keep_mask.clear();
        cur.reply_keep_mask.resize(cur.expand.replies.len(), 0);

        // Pass 1: filter every roll per missed context and accumulate union kept_mask across rolls.
        for r in 0..21 {
            if cur.expand.roll_is_pass[r] {
                let pass_u = cur
                    .expand
                    .forced_pass_unique_idx
                    .expect("forced pass roll must record unique_idx")
                    as usize;
                cur.kept_mask[pass_u] |= all_miss_mask;
                continue;
            }

            let off = cur.expand.roll_offsets[r];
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
                        let u = rep.unique_idx as usize;
                        cur.roll_scores[j] = if self.mode == EngineMode::Prob5Jan {
                            -cur.leaves.jan_leaves[u].v[m]
                        } else {
                            flip_scalar(self.mode, cur.leaves.vals[u * n_miss + m])
                        };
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
                    continue;
                }
                let mut mask = 0u8;
                for (m, keep) in cur.roll_keep.iter().enumerate().take(n_miss) {
                    if keep[j] {
                        mask |= 1u8 << m;
                    }
                }
                cur.reply_keep_mask[off + j] = mask;
                if mask != 0 {
                    cur.kept_mask[rep.unique_idx as usize] |= mask;
                }
            }
        }

        // Pass 2: evaluate each deduplicated kept child ONCE across all 21 rolls for its union mask.
        cur.kept_vals.clear();
        cur.kept_vals.resize(n_unique, [0.0f64; MAX_MONEY_CTXS]);
        cur.kept_secs.clear();
        cur.kept_secs.resize(n_unique, [0.0f64; MAX_MONEY_CTXS]);
        for u_idx in 0..n_unique {
            let mask = cur.kept_mask[u_idx];
            if mask == 0 {
                continue;
            }
            check_cancel(cancel)?;
            let child_board = cur.expand.unique_boards[u_idx];
            let mut sub_cubes = [CubeState::default(); MAX_MONEY_CTXS];
            let mut sub_map = [0usize; MAX_MONEY_CTXS];
            let mut sub_n = 0usize;
            for (m, &mc) in miss_cubes.iter().enumerate().take(n_miss) {
                if (mask & (1u8 << m)) != 0 {
                    sub_cubes[sub_n] = mc;
                    sub_map[sub_n] = m;
                    sub_n += 1;
                }
            }
            let sub_arg: &[CubeState] = if self.mode.is_cubeful() {
                &sub_cubes[..sub_n]
            } else {
                &[]
            };
            let (opp_v, opp_s) = self.eval_pre_cube_multi_seq(
                &child_board,
                sub_arg,
                plies - 1,
                short_circuit_bearoff,
                dedup,
                inner_filters,
                cancel,
                eval,
                bo_scratch,
                lower_depths,
                local_cache.as_deref_mut(),
                leaf_table,
            )?;
            let mut mv = [0.0f64; MAX_MONEY_CTXS];
            let mut ms = [0.0f64; MAX_MONEY_CTXS];
            for s_i in 0..sub_n {
                let m = sub_map[s_i];
                mv[m] = flip_scalar(self.mode, opp_v[s_i]);
                ms[m] = -opp_s[s_i];
            }
            cur.kept_vals[u_idx] = mv;
            cur.kept_secs[u_idx] = ms;
        }

        // Pass 3: pick best per roll/context in exact reply order and accumulate 0..21 in f64.
        let mut roll_best_val = [[0.0f64; 21]; MAX_MONEY_CTXS];
        let mut roll_best_sec = [[0.0f64; 21]; MAX_MONEY_CTXS];
        for r in 0..21 {
            if cur.expand.roll_is_pass[r] {
                let pass_u = cur
                    .expand
                    .forced_pass_unique_idx
                    .expect("forced pass roll must record unique_idx")
                    as usize;
                for m in 0..n_miss {
                    roll_best_val[m][r] = cur.kept_vals[pass_u][m];
                    roll_best_sec[m][r] = cur.kept_secs[pass_u][m];
                }
                continue;
            }

            let off = cur.expand.roll_offsets[r];
            let replies = cur.expand.roll_replies(r);
            for m in 0..n_miss {
                let bit = 1u8 << m;
                let gc = if self.mode.is_cubeful() {
                    miss_cubes[m].gammons_count()
                } else {
                    true
                };
                if self.mode == EngineMode::Prob5Jan {
                    let mut best_v = f64::NEG_INFINITY;
                    let mut best_s = 0.0f64;
                    let mut bv = 0.0f32;
                    let mut bs = 0.0f32;
                    let mut have = false;
                    for (j, &rep) in replies.iter().enumerate() {
                        if rep.is_terminal() {
                            let gr = rep.terminal_gr as i32;
                            let tv = terminal_mover_value(self.mode, gr, gc);
                            let ts = gr as f64;
                            if jan_pick_better_mover(tv, ts, have, &mut bv, &mut bs) {
                                best_v = tv;
                                best_s = ts;
                                have = true;
                            }
                        } else if (cur.reply_keep_mask[off + j] & bit) != 0 {
                            let u = rep.unique_idx as usize;
                            let cv = cur.kept_vals[u][m];
                            let cs = cur.kept_secs[u][m];
                            if jan_pick_better_mover(cv, cs, have, &mut bv, &mut bs) {
                                best_v = cv;
                                best_s = cs;
                                have = true;
                            }
                        }
                    }
                    roll_best_val[m][r] = best_v;
                    roll_best_sec[m][r] = best_s;
                } else {
                    let mut best_v = f64::NEG_INFINITY;
                    for (j, &rep) in replies.iter().enumerate() {
                        if rep.is_terminal() {
                            let tv = terminal_mover_value(self.mode, rep.terminal_gr as i32, gc);
                            if tv > best_v {
                                best_v = tv;
                            }
                        } else if (cur.reply_keep_mask[off + j] & bit) != 0 {
                            let cv = cur.kept_vals[rep.unique_idx as usize][m];
                            if cv > best_v {
                                best_v = cv;
                            }
                        }
                    }
                    roll_best_val[m][r] = best_v;
                }
            }
        }

        // Fixed 0..21 f64 accumulation order (bit-exact across cache and threads).
        for m in 0..n_miss {
            let mut sum_v = 0.0f64;
            let mut sum_s = 0.0f64;
            for r in 0..21 {
                sum_v += DICE_WEIGHTS[r] * roll_best_val[m][r];
                if self.mode == EngineMode::Prob5Jan {
                    sum_s += DICE_WEIGHTS[r] * roll_best_sec[m][r];
                }
            }
            let orig = miss_orig[m];
            out_vals[orig] = sum_v;
            out_secs[orig] = sum_s;
            if dedup {
                self.cache_put_opt(
                    local_cache.as_deref_mut(),
                    board,
                    plies,
                    miss_tags[m],
                    fhash,
                    chash,
                    sum_v,
                    sum_s,
                );
            }
        }
        Ok((out_vals, out_secs))
    }

    /// Run one batched 0-ply pre-cube leaf pass for `d >= 2` level-1 move screening.
    #[allow(clippy::too_many_arguments)]
    fn eval_0ply_screen_batch(
        &self,
        parent_board: &BoardState,
        miss_cubes: &[CubeState],
        unique_boards: &[BoardState],
        feats196: &[f32],
        eval: &mut EvalScratch,
        bo_scratch: &mut BearoffScratch,
        leaves: &mut LeafScratch,
    ) {
        let n_miss = miss_cubes.len().max(1);
        if self.mode == EngineMode::Prob5Jan {
            let leaf_player = 1 - parent_board.turn;
            let mut branches = [JanBranch::from_cube(miss_cubes[0], leaf_player); MAX_MONEY_CTXS];
            for m in 1..n_miss {
                branches[m] = JanBranch::from_cube(miss_cubes[m], leaf_player);
            }
            leaf_jan_batch(
                &self.model,
                unique_boards,
                feats196,
                &branches[..n_miss],
                self.config.cube_fold,
                self.config.cube_fold,
                self.bearoff_ref(),
                &self.config,
                eval,
                bo_scratch,
                leaves,
            );
        } else {
            let route_bearoff = match self.mode {
                EngineMode::Cubeful => self
                    .bearoff_ref()
                    .is_some_and(|bo| bo.may_reach(parent_board, 1, self.config.bearoff_hazard)),
                EngineMode::Prob5 => self.config.prob5_bearoff && self.bearoff_ref().is_some(),
                _ => false,
            };
            let cubes_arg: &[CubeState] = if self.mode == EngineMode::Cubeful {
                miss_cubes
            } else {
                &[]
            };
            leaf_scalar_batch(
                &self.model,
                self.mode,
                unique_boards,
                feats196,
                cubes_arg,
                true,
                self.bearoff_ref(),
                route_bearoff,
                &self.config,
                eval,
                bo_scratch,
                leaves,
            );
        }
    }

    /// Build a flat `L1Plan` for `W(board, cubes, plies >= 2)`, appending child tasks to `tasks`.
    #[allow(clippy::too_many_arguments)]
    fn build_l1_plan_raw(
        &self,
        board: &BoardState,
        cubes: &[CubeState],
        plies: u8,
        short_circuit_bearoff: bool,
        inner_filters: [MoveFilter; 2],
        tasks: &mut Vec<FlatChildTask>,
        eval: &mut EvalScratch,
        bo_scratch: &mut BearoffScratch,
        cur: &mut DepthScratch,
    ) -> Result<L1Plan, SearchError> {
        let n_ctx = if self.mode.is_cubeful() {
            cubes.len()
        } else {
            1
        };
        let chash = self.effective_config_hash(short_circuit_bearoff);
        let fhash = filter_hash(plies, &inner_filters);
        let active_filter = if plies >= 3 {
            inner_filters[1]
        } else {
            inner_filters[0]
        };

        let mut plan = L1Plan {
            board: *board,
            depth: plies,
            out_vals: [0.0; MAX_MONEY_CTXS],
            out_secs: [0.0; MAX_MONEY_CTXS],
            n_miss: 0,
            miss_orig: [0; MAX_MONEY_CTXS],
            miss_cubes: [CubeState::default(); MAX_MONEY_CTXS],
            miss_tags: [0; MAX_MONEY_CTXS],
            fhash,
            chash,
            roll_is_pass: [false; 21],
            pass_task_idx: None,
            roll_offsets: [0; 22],
            entries: Vec::new(),
        };

        let allow_sc = short_circuit_bearoff && !self.config.bearoff_leaves_only;
        if allow_sc {
            if let Some((vals, secs)) = self.try_bearoff_post_cube(board, cubes, bo_scratch) {
                plan.out_vals = vals;
                plan.out_secs = secs;
                return Ok(plan);
            }
        }

        for i in 0..n_ctx {
            let tag = money_ctx_tag(self.mode, board.turn, cubes.get(i).copied());
            if let Some((v, s)) = self.cache_get(board, plies, tag, fhash, chash) {
                plan.out_vals[i] = v;
                plan.out_secs[i] = s;
                continue;
            }
            let m = plan.n_miss;
            plan.miss_orig[m] = i;
            if self.mode.is_cubeful() {
                plan.miss_cubes[m] = cubes[i];
            }
            plan.miss_tags[m] = tag;
            plan.n_miss += 1;
        }

        if plan.n_miss == 0 {
            return Ok(plan);
        }

        let n_miss = plan.n_miss;
        expand21_with_dedup(board, &mut cur.expand, true);
        self.eval_0ply_screen_batch(
            board,
            &plan.miss_cubes[..n_miss],
            &cur.expand.unique_boards,
            &cur.expand.feats196,
            eval,
            bo_scratch,
            &mut cur.leaves,
        );

        plan.roll_is_pass = cur.expand.roll_is_pass;
        if let Some(pass_idx) = cur.expand.forced_pass_unique_idx {
            let task_idx = tasks.len();
            let mut sub_map = [0u8; MAX_MONEY_CTXS];
            for (m, slot) in sub_map.iter_mut().enumerate().take(n_miss) {
                *slot = m as u8;
            }
            tasks.push(FlatChildTask {
                board: cur.expand.unique_boards[pass_idx as usize],
                sub_cubes: plan.miss_cubes,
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
                        let u = rep.unique_idx as usize;
                        cur.roll_scores[j] = if self.mode == EngineMode::Prob5Jan {
                            -cur.leaves.jan_leaves[u].v[m]
                        } else {
                            flip_scalar(self.mode, cur.leaves.vals[u * n_miss + m])
                        };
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
                    plan.entries.push(PlanEntry::Terminal {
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
                let mut sub_cubes = [CubeState::default(); MAX_MONEY_CTXS];
                let mut sub_map = [0u8; MAX_MONEY_CTXS];
                let mut sub_len = 0u8;
                for (m, &mc) in plan.miss_cubes.iter().enumerate().take(n_miss) {
                    if (mask & (1u8 << m)) != 0 {
                        sub_cubes[sub_len as usize] = mc;
                        sub_map[sub_len as usize] = m as u8;
                        sub_len += 1;
                    }
                }
                let task_idx = tasks.len();
                tasks.push(FlatChildTask {
                    board: cur.expand.unique_boards[rep.unique_idx as usize],
                    sub_cubes,
                    sub_map,
                    sub_len,
                    depth_child: plies - 1,
                });
                plan.entries.push(PlanEntry::Child {
                    task_idx,
                    ctx_mask: mask,
                });
            }
        }
        plan.roll_offsets[21] = plan.entries.len();
        Ok(plan)
    }

    /// Execute a flat worklist of `FlatChildTask`s across `self.pool` using pre-allocated
    /// checked-out worker scratches and dynamic `AtomicUsize` work stealing.
    ///
    /// Deduplicates identical `(packed_board, depth_child)` tasks across rolls and across
    /// root candidates (merging their `sub_cubes` sets) before parallel execution, then
    /// fans results back to original task indices for 0-ULP bit-exactness.
    fn execute_flat_tasks(
        &self,
        tasks: &[FlatChildTask],
        short_circuit_bearoff: bool,
        inner_filters: [MoveFilter; 2],
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<FlatTaskResult>, SearchError> {
        struct DedupFlatTask {
            board: BoardState,
            sub_cubes: [CubeState; MAX_MONEY_CTXS],
            sub_len: u8,
            depth_child: u8,
        }

        #[derive(Clone, Copy)]
        struct FlatTaskRemap {
            dedup_idx: usize,
            slot_in_dedup: [u8; MAX_MONEY_CTXS],
        }

        check_cancel(cancel)?;
        let n_tasks = tasks.len();
        if n_tasks == 0 {
            return Ok(Vec::new());
        }

        let is_cubeful = self.mode.is_cubeful();
        let mut by_key: HashMap<([u64; 4], u8), usize> = HashMap::with_capacity(n_tasks);
        let mut dedup: Vec<DedupFlatTask> = Vec::with_capacity(n_tasks);
        let mut remaps: Vec<FlatTaskRemap> = Vec::with_capacity(n_tasks);

        for task in tasks {
            let key = (pack_board(&task.board), task.depth_child);
            if !is_cubeful {
                if let Some(&d_idx) = by_key.get(&key) {
                    remaps.push(FlatTaskRemap {
                        dedup_idx: d_idx,
                        slot_in_dedup: [0; MAX_MONEY_CTXS],
                    });
                } else {
                    let d_idx = dedup.len();
                    dedup.push(DedupFlatTask {
                        board: task.board,
                        sub_cubes: task.sub_cubes,
                        sub_len: 1,
                        depth_child: task.depth_child,
                    });
                    by_key.insert(key, d_idx);
                    remaps.push(FlatTaskRemap {
                        dedup_idx: d_idx,
                        slot_in_dedup: [0; MAX_MONEY_CTXS],
                    });
                }
                continue;
            }

            let sub_n = task.sub_len as usize;
            let mut merged_existing = false;
            if let Some(&d_idx) = by_key.get(&key) {
                let d_task = &mut dedup[d_idx];
                let cur_len = d_task.sub_len as usize;
                let mut temp_cubes = d_task.sub_cubes;
                let mut temp_len = cur_len;
                let mut slot_in_dedup = [0u8; MAX_MONEY_CTXS];
                let mut fits = true;
                for (s_i, &c) in task.sub_cubes.iter().enumerate().take(sub_n) {
                    if let Some(pos) = temp_cubes[..temp_len].iter().position(|x| *x == c) {
                        slot_in_dedup[s_i] = pos as u8;
                    } else if temp_len < MAX_MONEY_CTXS {
                        slot_in_dedup[s_i] = temp_len as u8;
                        temp_cubes[temp_len] = c;
                        temp_len += 1;
                    } else {
                        fits = false;
                        break;
                    }
                }
                if fits {
                    d_task.sub_cubes = temp_cubes;
                    d_task.sub_len = temp_len as u8;
                    remaps.push(FlatTaskRemap {
                        dedup_idx: d_idx,
                        slot_in_dedup,
                    });
                    merged_existing = true;
                }
            }

            if !merged_existing {
                let mut sub_cubes = [CubeState::default(); MAX_MONEY_CTXS];
                let mut sub_len = 0usize;
                let mut slot_in_dedup = [0u8; MAX_MONEY_CTXS];
                for (s_i, &c) in task.sub_cubes.iter().enumerate().take(sub_n) {
                    if let Some(pos) = sub_cubes[..sub_len].iter().position(|x| *x == c) {
                        slot_in_dedup[s_i] = pos as u8;
                    } else {
                        slot_in_dedup[s_i] = sub_len as u8;
                        sub_cubes[sub_len] = c;
                        sub_len += 1;
                    }
                }
                let d_idx = dedup.len();
                dedup.push(DedupFlatTask {
                    board: task.board,
                    sub_cubes,
                    sub_len: sub_len as u8,
                    depth_child: task.depth_child,
                });
                by_key.entry(key).or_insert(d_idx);
                remaps.push(FlatTaskRemap {
                    dedup_idx: d_idx,
                    slot_in_dedup,
                });
            }
        }

        let n_dedup = dedup.len();
        let n_workers = self.threads().min(n_dedup);
        // High-mobility money positions can have over 400k leaves spread
        // over just 117 tasks. Share probabilities only for large 2-ply jobs.
        let table = (self.mode == EngineMode::Prob5Jan
            && n_dedup >= 96
            && dedup[0].depth_child == 1
            && self.model.is_wide_match_model()
            && self.cache_ref().is_enabled())
        .then(|| Prob5Table::new(1 << 18));
        let mut guard = ScratchGuard::checkout(&self.scratch_pool, &self.model, n_workers);
        let next_idx = AtomicUsize::new(0);

        let per_worker: Result<Vec<Vec<(usize, FlatTaskResult)>>, SearchError> =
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
                            let sub_arg: &[CubeState] = if is_cubeful {
                                &task.sub_cubes[..sub_n]
                            } else {
                                &[]
                            };
                            ensure_depths(&mut scratch.depths, task.depth_child as usize);
                            let (opp_v, opp_s) = self.eval_pre_cube_multi_seq(
                                &task.board,
                                sub_arg,
                                task.depth_child,
                                short_circuit_bearoff,
                                true,
                                inner_filters,
                                cancel,
                                &mut scratch.eval,
                                &mut scratch.bearoff,
                                &mut scratch.depths,
                                None,
                                table.as_ref(),
                            )?;
                            let mut res = FlatTaskResult::default();
                            for s_i in 0..sub_n {
                                res.vals[s_i] = flip_scalar(self.mode, opp_v[s_i]);
                                res.secs[s_i] = -opp_s[s_i];
                            }
                            local.push((idx, res));
                        }
                        Ok(local)
                    })
                    .collect()
            });

        let batches = per_worker?;
        let mut dedup_results = vec![FlatTaskResult::default(); n_dedup];
        for batch in batches {
            for (idx, res) in batch {
                dedup_results[idx] = res;
            }
        }

        let mut out = vec![FlatTaskResult::default(); n_tasks];
        for (orig_idx, task) in tasks.iter().enumerate() {
            let rm = remaps[orig_idx];
            let dres = &dedup_results[rm.dedup_idx];
            let sub_n = task.sub_len as usize;
            let mut res = FlatTaskResult::default();
            for s_i in 0..sub_n {
                let m = task.sub_map[s_i] as usize;
                let d_slot = rm.slot_in_dedup[s_i] as usize;
                res.vals[m] = dres.vals[d_slot];
                res.secs[m] = dres.secs[d_slot];
            }
            out[orig_idx] = res;
        }
        Ok(out)
    }

    /// Deterministic post-join reduction of one `L1Plan` in exact reply order and fixed
    /// `0..21` `f64` order, storing missed contexts into `self.cache`.
    fn finalize_l1_plan(&self, plan: &mut L1Plan, results: &[FlatTaskResult], store_cache: bool) {
        if plan.n_miss == 0 {
            return;
        }
        let n_miss = plan.n_miss;
        let mut roll_best_val = [[0.0f64; 21]; MAX_MONEY_CTXS];
        let mut roll_best_sec = [[0.0f64; 21]; MAX_MONEY_CTXS];

        for r in 0..21 {
            if plan.roll_is_pass[r] {
                let res = results[plan.pass_task_idx.expect("pass task must exist")];
                for m in 0..n_miss {
                    roll_best_val[m][r] = res.vals[m];
                    roll_best_sec[m][r] = res.secs[m];
                }
                continue;
            }
            let entries = &plan.entries[plan.roll_offsets[r]..plan.roll_offsets[r + 1]];
            for m in 0..n_miss {
                let gc = if self.mode.is_cubeful() {
                    plan.miss_cubes[m].gammons_count()
                } else {
                    true
                };
                if self.mode == EngineMode::Prob5Jan {
                    let mut best_v = f64::NEG_INFINITY;
                    let mut best_s = 0.0f64;
                    let mut bv = 0.0f32;
                    let mut bs = 0.0f32;
                    let mut have = false;
                    for &entry in entries {
                        match entry {
                            PlanEntry::Terminal { gr } => {
                                let tv = terminal_mover_value(self.mode, gr as i32, gc);
                                let ts = gr as f64;
                                if jan_pick_better_mover(tv, ts, have, &mut bv, &mut bs) {
                                    best_v = tv;
                                    best_s = ts;
                                    have = true;
                                }
                            }
                            PlanEntry::Child { task_idx, ctx_mask } => {
                                if (ctx_mask & (1u8 << m)) != 0 {
                                    let res = results[task_idx];
                                    if jan_pick_better_mover(
                                        res.vals[m],
                                        res.secs[m],
                                        have,
                                        &mut bv,
                                        &mut bs,
                                    ) {
                                        best_v = res.vals[m];
                                        best_s = res.secs[m];
                                        have = true;
                                    }
                                }
                            }
                        }
                    }
                    roll_best_val[m][r] = best_v;
                    roll_best_sec[m][r] = best_s;
                } else {
                    let mut best_v = f64::NEG_INFINITY;
                    for &entry in entries {
                        match entry {
                            PlanEntry::Terminal { gr } => {
                                let tv = terminal_mover_value(self.mode, gr as i32, gc);
                                if tv > best_v {
                                    best_v = tv;
                                }
                            }
                            PlanEntry::Child { task_idx, ctx_mask } => {
                                if (ctx_mask & (1u8 << m)) != 0 {
                                    let cv = results[task_idx].vals[m];
                                    if cv > best_v {
                                        best_v = cv;
                                    }
                                }
                            }
                        }
                    }
                    roll_best_val[m][r] = best_v;
                }
            }
        }

        for m in 0..n_miss {
            let mut sum_v = 0.0f64;
            let mut sum_s = 0.0f64;
            for r in 0..21 {
                sum_v += DICE_WEIGHTS[r] * roll_best_val[m][r];
                if self.mode == EngineMode::Prob5Jan {
                    sum_s += DICE_WEIGHTS[r] * roll_best_sec[m][r];
                }
            }
            let orig = plan.miss_orig[m];
            plan.out_vals[orig] = sum_v;
            plan.out_secs[orig] = sum_s;
            if store_cache {
                self.cache_put(
                    &plan.board,
                    plan.depth,
                    plan.miss_tags[m],
                    plan.fhash,
                    plan.chash,
                    sum_v,
                    sum_s,
                );
            }
        }
    }

    fn eval_post_cube_0ply_multi(
        &self,
        board: &BoardState,
        cubes: &[CubeState],
        short_circuit_bearoff: bool,
        eval: &mut EvalScratch,
        bo_scratch: &mut BearoffScratch,
    ) -> Result<([f64; MAX_MONEY_CTXS], [f64; MAX_MONEY_CTXS]), SearchError> {
        let mut out = [0.0f64; MAX_MONEY_CTXS];
        let mut sec_out = [0.0f64; MAX_MONEY_CTXS];
        let bo_opt = if short_circuit_bearoff {
            self.bearoff_ref()
        } else {
            None
        };

        if !self.mode.is_cubeful() || cubes.len() == 1 {
            let cube = cubes.first().copied();
            out[0] = leaf_post_cube_single(
                &self.model,
                self.mode,
                board,
                cube,
                bo_opt,
                &self.config,
                eval,
                bo_scratch,
            );
            return Ok((out, sec_out));
        }

        let n_ctx = cubes.len();
        if board.is_game_over() {
            for i in 0..n_ctx {
                out[i] = leaf_post_cube_single(
                    &self.model,
                    self.mode,
                    board,
                    Some(cubes[i]),
                    None,
                    &self.config,
                    eval,
                    bo_scratch,
                );
            }
            return Ok((out, sec_out));
        }

        match self.mode {
            EngineMode::Cubeful => {
                if let Some(bo) = bo_opt {
                    if bo.exact_tier(board, self.config.bearoff_hazard) != BearoffTier::None {
                        if n_ctx == 2
                            && cubes[0].persp_for(board.turn) != CubePerspective::Theirs
                            && cubes[1].persp_for(board.turn) == CubePerspective::Theirs
                        {
                            let p0 = cubes[0].persp_for(board.turn);
                            let (nd, dt) = bo
                                .race_cube_values(board, p0, self.config.bearoff_hazard, bo_scratch)
                                .expect("exact tier must yield race_cube_values");
                            out[0] = nd;
                            out[1] = dt * 0.5;
                        } else {
                            for i in 0..n_ctx {
                                let pi = cubes[i].persp_for(board.turn);
                                out[i] = bo
                                    .race_equity(
                                        board,
                                        pi,
                                        false,
                                        self.config.bearoff_hazard,
                                        bo_scratch,
                                    )
                                    .expect("exact tier must yield race_equity");
                            }
                        }
                        return Ok((out, sec_out));
                    }
                }
                let mut feat = [0.0f32; NUM_FEATURES_196];
                encode_board_196(board, &mut feat);
                let mut ctxs = [CubeContext::new(CubePerspective::Centered, false); MAX_MONEY_CTXS];
                for i in 0..n_ctx {
                    ctxs[i] = CubeContext::new(cubes[i].persp_for(board.turn), false);
                }
                let mut raw = [0.0f32; MAX_MONEY_CTXS];
                self.model
                    .forward_cubeful_contexts(&feat, &ctxs[..n_ctx], &mut raw[..n_ctx], eval);
                for i in 0..n_ctx {
                    out[i] = if self.config.clamp_cubeful_leaves {
                        clamp_cubeful_leaf_board(raw[i] as f64, board, cubes[i].gammons_count())
                    } else {
                        raw[i] as f64
                    };
                }
                Ok((out, sec_out))
            }
            EngineMode::Prob5Jan => {
                let mut probs_opt = None;
                if let Some(bo) = bo_opt {
                    if bo.exact_tier(board, self.config.bearoff_hazard) != BearoffTier::None {
                        if n_ctx == 2
                            && cubes[0].persp_for(board.turn) != CubePerspective::Theirs
                            && cubes[1].persp_for(board.turn) == CubePerspective::Theirs
                        {
                            let p0 = cubes[0].persp_for(board.turn);
                            let (nd, dt) = bo
                                .race_cube_values(board, p0, self.config.bearoff_hazard, bo_scratch)
                                .expect("exact tier must yield race_cube_values");
                            out[0] = nd;
                            out[1] = dt * 0.5;
                        } else {
                            for i in 0..n_ctx {
                                let pi = cubes[i].persp_for(board.turn);
                                out[i] = bo
                                    .race_equity(
                                        board,
                                        pi,
                                        false,
                                        self.config.bearoff_hazard,
                                        bo_scratch,
                                    )
                                    .expect("exact tier must yield race_equity");
                            }
                        }
                        return Ok((out, sec_out));
                    }
                    if let Some(ep) = bo.exact_probs5(board) {
                        probs_opt = Some(ep);
                    }
                }
                let p = match probs_opt {
                    Some(ep) => ep,
                    None => {
                        let (clamped, _) = eval_prob5_net_single(
                            &self.model,
                            board,
                            self.config.board_sanity,
                            eval,
                        );
                        [
                            clamped[0] as f64,
                            clamped[1] as f64,
                            clamped[2] as f64,
                            clamped[3] as f64,
                            clamped[4] as f64,
                        ]
                    }
                };
                let sec = bgc_jan_cubeless_equity(&p);
                for i in 0..n_ctx {
                    let pi = cubes[i].persp_for(board.turn);
                    out[i] =
                        bgc_jan_equity(&p, persp_to_c(pi), self.config.janowski_x, cubes[i].jacoby);
                    sec_out[i] = sec;
                }
                Ok((out, sec_out))
            }
            _ => unreachable!(),
        }
    }

    // ── Public evaluation & decision APIs ────────────────────────────

    /// 0-ply static evaluation from `board.turn`'s view (matching `bgc_value`).
    pub fn value(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        is_cube_action: bool,
        scratch: &mut SearchScratch,
    ) -> Result<f64, SearchError> {
        let cube = self.require_cube(cube)?;
        match self.mode {
            EngineMode::Cubeful => {
                let c = cube.expect("Cubeful requires cube");
                let mut feat = [0.0f32; NUM_FEATURES_196];
                encode_board_196(board, &mut feat);
                let ctx = [CubeContext::new(c.persp_for(board.turn), is_cube_action)];
                let mut out = [0.0f32; 1];
                self.model
                    .forward_cubeful_contexts(&feat, &ctx, &mut out, &mut scratch.eval);
                let v = out[0] as f64;
                if self.config.clamp_cubeful_leaves {
                    Ok(clamp_cubeful_leaf_board(v, board, c.gammons_count()))
                } else {
                    Ok(v)
                }
            }
            EngineMode::Prob5Jan => self.eval_post_cube(board, cube, 0, scratch),
            EngineMode::Prob | EngineMode::Equity | EngineMode::Prob5 => Ok(leaf_post_cube_single(
                &self.model,
                self.mode,
                board,
                None,
                self.bearoff_ref(),
                &self.config,
                &mut scratch.eval,
                &mut scratch.bearoff,
            )),
        }
    }

    /// Batched 0-ply static evaluation from each board's `board.turn` view.
    ///
    /// Runs a single batched `Model::forward_batch` across all non-terminal / non-bearoff
    /// boards while matching [`Self::value`] bit-for-bit (0-ULP) for every mode.
    pub fn value_batch(
        &self,
        boards: &[BoardState],
        cube: Option<CubeState>,
        is_cube_action: bool,
        scratch: &mut SearchScratch,
    ) -> Result<Vec<f32>, SearchError> {
        let cube = self.require_cube(cube)?;
        let n = boards.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        let mut out = vec![0.0f32; n];
        match self.mode {
            EngineMode::Cubeful => {
                let c = cube.expect("Cubeful requires cube");
                const STRIDE: usize = BASE_FEATURES_196 + 4;
                let total = n * STRIDE;
                scratch.batch_feats.clear();
                scratch.batch_feats.reserve(total);
                let ica = if is_cube_action { 1.0f32 } else { 0.0f32 };
                // SAFETY: `reserve(total)` guarantees capacity >= `n * STRIDE`, and every
                // float in `0..total` is initialized before `set_len(total)`.
                unsafe {
                    let base_ptr = scratch.batch_feats.as_mut_ptr();
                    for (i, b) in boards.iter().enumerate() {
                        let row_ptr = base_ptr.add(i * STRIDE);
                        encode_board_ptr(b, row_ptr);
                        let mut cube_cols = [0.0f32; 4];
                        cube_cols[c.persp_for(b.turn) as usize] = 1.0;
                        cube_cols[3] = ica;
                        std::ptr::write_unaligned(
                            row_ptr.add(BASE_FEATURES_196) as *mut [f32; 4],
                            cube_cols,
                        );
                    }
                    scratch.batch_feats.set_len(total);
                }
                self.model.forward_batch(
                    &scratch.batch_feats,
                    STRIDE,
                    n,
                    &mut out,
                    &mut scratch.eval,
                );
                if self.config.clamp_cubeful_leaves {
                    let gc = c.gammons_count();
                    for (i, slot) in out.iter_mut().enumerate() {
                        *slot = clamp_cubeful_leaf_board(*slot as f64, &boards[i], gc) as f32;
                    }
                }
                Ok(out)
            }
            EngineMode::Prob | EngineMode::Equity => {
                scratch.batch_indices.clear();
                scratch.batch_feats.clear();
                scratch.batch_indices.reserve(n);
                scratch.batch_feats.reserve(n * BASE_FEATURES_196);
                for (i, b) in boards.iter().enumerate() {
                    if b.is_game_over() {
                        out[i] = leaf_post_cube_single(
                            &self.model,
                            self.mode,
                            b,
                            None,
                            None,
                            &self.config,
                            &mut scratch.eval,
                            &mut scratch.bearoff,
                        ) as f32;
                    } else {
                        scratch.batch_indices.push(i);
                        push_encoded_board_196(b, &mut scratch.batch_feats);
                    }
                }
                let m = scratch.batch_indices.len();
                if m > 0 {
                    scratch.batch_raw.resize(m, 0.0);
                    self.model.forward_batch(
                        &scratch.batch_feats,
                        BASE_FEATURES_196,
                        m,
                        &mut scratch.batch_raw,
                        &mut scratch.eval,
                    );
                    for (j, &idx) in scratch.batch_indices.iter().enumerate() {
                        out[idx] = scratch.batch_raw[j];
                    }
                }
                Ok(out)
            }
            EngineMode::Prob5 => {
                let bo = if self.config.prob5_bearoff {
                    self.bearoff_ref()
                } else {
                    None
                };
                scratch.batch_indices.clear();
                scratch.batch_feats.clear();
                scratch.batch_indices.reserve(n);
                scratch.batch_feats.reserve(n * BASE_FEATURES_196);
                for (i, b) in boards.iter().enumerate() {
                    if b.is_game_over() {
                        out[i] = leaf_post_cube_single(
                            &self.model,
                            self.mode,
                            b,
                            None,
                            bo,
                            &self.config,
                            &mut scratch.eval,
                            &mut scratch.bearoff,
                        ) as f32;
                        continue;
                    }
                    if let Some(bo) = bo {
                        if let Some((p, is_ts)) = bo.exact_prob5_with_ts(b) {
                            out[i] = if is_ts {
                                (2.0 * p[0] - 1.0) as f32
                            } else {
                                bgc_jan_cubeless_equity(&p) as f32
                            };
                            continue;
                        }
                    }
                    scratch.batch_indices.push(i);
                    push_encoded_board_196(b, &mut scratch.batch_feats);
                }
                let m = scratch.batch_indices.len();
                if m > 0 {
                    scratch.batch_raw.resize(m * 5, 0.0);
                    self.model.forward_batch(
                        &scratch.batch_feats,
                        BASE_FEATURES_196,
                        m,
                        &mut scratch.batch_raw,
                        &mut scratch.eval,
                    );
                    for (j, &idx) in scratch.batch_indices.iter().enumerate() {
                        let r5 = [
                            scratch.batch_raw[j * 5],
                            scratch.batch_raw[j * 5 + 1],
                            scratch.batch_raw[j * 5 + 2],
                            scratch.batch_raw[j * 5 + 3],
                            scratch.batch_raw[j * 5 + 4],
                        ];
                        let sanity = self.config.board_sanity.then_some(&boards[idx]);
                        out[idx] = prob5_postprocess_board(r5, sanity).1;
                    }
                }
                Ok(out)
            }
            EngineMode::Prob5Jan => {
                let c = cube.expect("Prob5Jan requires cube");
                let bo = self.bearoff_ref();
                scratch.batch_indices.clear();
                scratch.batch_feats.clear();
                scratch.batch_indices.reserve(n);
                scratch.batch_feats.reserve(n * BASE_FEATURES_196);
                for (i, b) in boards.iter().enumerate() {
                    if b.is_game_over() {
                        out[i] = leaf_post_cube_single(
                            &self.model,
                            self.mode,
                            b,
                            Some(c),
                            bo,
                            &self.config,
                            &mut scratch.eval,
                            &mut scratch.bearoff,
                        ) as f32;
                        continue;
                    }
                    if let Some(bo) = bo {
                        let persp = c.persp_for(b.turn);
                        if let Some(ev) = bo.jan_leaf_eval(
                            b,
                            Some(persp),
                            false,
                            self.config.bearoff_hazard,
                            &mut scratch.bearoff,
                        ) {
                            out[i] = match ev {
                                BearoffJanEval::Exact { eqs, .. } => eqs[persp as usize] as f32,
                                BearoffJanEval::Probs5(p) => bgc_jan_equity(
                                    &p,
                                    persp_to_c(persp),
                                    self.config.janowski_x,
                                    c.jacoby,
                                )
                                    as f32,
                            };
                            continue;
                        }
                    }
                    scratch.batch_indices.push(i);
                    push_encoded_board_196(b, &mut scratch.batch_feats);
                }
                let m = scratch.batch_indices.len();
                if m > 0 {
                    scratch.batch_raw.resize(m * 5, 0.0);
                    self.model.forward_batch(
                        &scratch.batch_feats,
                        BASE_FEATURES_196,
                        m,
                        &mut scratch.batch_raw,
                        &mut scratch.eval,
                    );
                    for (j, &idx) in scratch.batch_indices.iter().enumerate() {
                        let r5 = [
                            scratch.batch_raw[j * 5],
                            scratch.batch_raw[j * 5 + 1],
                            scratch.batch_raw[j * 5 + 2],
                            scratch.batch_raw[j * 5 + 3],
                            scratch.batch_raw[j * 5 + 4],
                        ];
                        let sanity = self.config.board_sanity.then_some(&boards[idx]);
                        let (clamped, _) = prob5_postprocess_board(r5, sanity);
                        let p = [
                            clamped[0] as f64,
                            clamped[1] as f64,
                            clamped[2] as f64,
                            clamped[3] as f64,
                            clamped[4] as f64,
                        ];
                        let persp = c.persp_for(boards[idx].turn);
                        out[idx] =
                            bgc_jan_equity(&p, persp_to_c(persp), self.config.janowski_x, c.jacoby)
                                as f32;
                    }
                }
                Ok(out)
            }
        }
    }

    /// 0-ply `prob5` probabilities and cubeless equity (matching `bgc_value_prob5`).
    pub fn value_prob5(
        &self,
        board: &BoardState,
        scratch: &mut SearchScratch,
    ) -> Result<([f32; 5], f32), SearchError> {
        if !matches!(self.mode, EngineMode::Prob5 | EngineMode::Prob5Jan) {
            return Err(SearchError::IncompatibleModel(format!(
                "value_prob5 requires Prob5 or Prob5Jan mode, got {:?}",
                self.mode
            )));
        }
        Ok(eval_prob5_net_single(
            &self.model,
            board,
            self.config.board_sanity,
            &mut scratch.eval,
        ))
    }

    #[inline]
    fn cache_get_prob5_vec_opt(
        &self,
        local_cache: Option<&LocalTranspositionCache>,
        board: &BoardState,
        depth: u8,
        fhash: u64,
        chash: u64,
    ) -> Option<[f64; 5]> {
        if depth == 0 {
            return None;
        }
        let val = if let Some(lc) = local_cache {
            if !lc.is_enabled() {
                return None;
            }
            let key = CacheKey::new(board, false, depth, PROB5_VEC_CTX_TAG, fhash, chash);
            lc.get(&key)?
        } else {
            if !self.cache.is_enabled() {
                return None;
            }
            let key = CacheKey::new(board, false, depth, PROB5_VEC_CTX_TAG, fhash, chash);
            self.cache.get(&key)?
        };
        match val {
            CacheValue::Prob5(p) => Some(p),
            _ => None,
        }
    }

    #[inline]
    fn cache_put_prob5_vec_opt(
        &self,
        local_cache: Option<&mut LocalTranspositionCache>,
        board: &BoardState,
        depth: u8,
        fhash: u64,
        chash: u64,
        probs: [f64; 5],
    ) {
        if depth == 0 {
            return;
        }
        if let Some(lc) = local_cache {
            if !lc.is_enabled() {
                return;
            }
            let key = CacheKey::new(board, false, depth, PROB5_VEC_CTX_TAG, fhash, chash);
            lc.put(&key, CacheValue::Prob5(probs));
        } else {
            if !self.cache.is_enabled() {
                return;
            }
            let key = CacheKey::new(board, false, depth, PROB5_VEC_CTX_TAG, fhash, chash);
            self.cache.put(&key, CacheValue::Prob5(probs));
        }
    }

    fn eval_prob5_vec_1ply_inner(
        &self,
        board: &BoardState,
        chash: u64,
        eval: &mut EvalScratch,
        depth_scratch: &mut DepthScratch,
        local_cache: Option<&mut LocalTranspositionCache>,
    ) -> [f64; 5] {
        if board.is_game_over() {
            return terminal_prob5_on_roll(board);
        }
        if !self.config.bearoff_leaves_only {
            if let Some(bo) = self.bearoff_ref() {
                if let Some(p0) = bo.ts_win_prob(board) {
                    return clamp_prob5_f64([p0, 0.0, 0.0, 0.0, 0.0]);
                }
            }
        }
        if let Some(cached) =
            self.cache_get_prob5_vec_opt(local_cache.as_deref(), board, 1, 0, chash)
        {
            return cached;
        }

        expand21_with_dedup(board, &mut depth_scratch.expand, true);
        eval_prob5_batch_vecs(
            &self.model,
            &depth_scratch.expand.unique_boards,
            &depth_scratch.expand.feats196,
            self.bearoff_ref(),
            self.config.board_sanity,
            eval,
            &mut depth_scratch.leaves.raw_out,
            &mut depth_scratch.leaves.compact_feats,
            &mut depth_scratch.leaves.compact_idx,
            &mut depth_scratch.prob5_vecs,
            &mut depth_scratch.prob5_bo_handled,
        );

        let mut acc = [0.0f64; 5];
        for (r, &w) in DICE_WEIGHTS.iter().enumerate() {
            let mut best_eq = f64::NEG_INFINITY;
            let mut best_p = [0.0f64; 5];
            for &rep in depth_scratch.expand.roll_replies(r) {
                let p_mover = if rep.is_terminal() {
                    terminal_prob5_for_mover(rep.terminal_gr as i32)
                } else {
                    flip_prob5_f64(depth_scratch.prob5_vecs[rep.unique_idx as usize])
                };
                let eq = bgc_jan_cubeless_equity(&p_mover);
                if eq > best_eq {
                    best_eq = eq;
                    best_p = p_mover;
                }
            }
            for c in 0..5 {
                acc[c] += w * best_p[c];
            }
        }

        let res = clamp_prob5_f64(acc);
        self.cache_put_prob5_vec_opt(local_cache, board, 1, 0, chash, res);
        res
    }

    /// 1-ply expected `[P(win), P(wg), P(wbg), P(lg), P(lbg)]` probability vector for a
    /// post-cube position from `board.turn`'s view, using exact terminal / bearoff routing
    /// and valid nested `[0, 1]` probability clamps.
    pub fn value_1ply_prob5(
        &self,
        board: &BoardState,
        scratch: &mut SearchScratch,
    ) -> Result<[f64; 5], SearchError> {
        if !matches!(self.mode, EngineMode::Prob5 | EngineMode::Prob5Jan) {
            return Err(SearchError::IncompatibleModel(format!(
                "value_1ply_prob5 requires Prob5 or Prob5Jan mode, got {:?}",
                self.mode
            )));
        }
        let chash = self.effective_config_hash(true);
        ensure_depths(&mut scratch.depths, 1);
        Ok(self.eval_prob5_vec_1ply_inner(
            board,
            chash,
            &mut scratch.eval,
            &mut scratch.depths[0],
            scratch.local_cache.as_mut(),
        ))
    }

    /// 2-ply expected `[P(win), P(wg), P(wbg), P(lg), P(lbg)]` probability vector for a
    /// post-cube position from `board.turn`'s view, using exact terminal / bearoff
    /// short-circuits, `self.config.level1_filter` screening, parallel leaf evaluation on
    /// `self.pool`, and clamped nested probability semantics.
    pub fn value_2ply_prob5(
        &self,
        board: &BoardState,
        scratch: &mut SearchScratch,
    ) -> Result<[f64; 5], SearchError> {
        if !matches!(self.mode, EngineMode::Prob5 | EngineMode::Prob5Jan) {
            return Err(SearchError::IncompatibleModel(format!(
                "value_2ply_prob5 requires Prob5 or Prob5Jan mode, got {:?}",
                self.mode
            )));
        }
        if board.is_game_over() {
            return Ok(terminal_prob5_on_roll(board));
        }
        if !self.config.bearoff_leaves_only {
            if let Some(bo) = self.bearoff_ref() {
                if let Some(p0) = bo.ts_win_prob(board) {
                    return Ok(clamp_prob5_f64([p0, 0.0, 0.0, 0.0, 0.0]));
                }
            }
        }

        let chash = self.effective_config_hash(true);
        let filter = self.config.level1_filter;
        let fhash = filter_hash(2, &[filter]);
        if let Some(cached) =
            self.cache_get_prob5_vec_opt(scratch.local_cache.as_ref(), board, 2, fhash, chash)
        {
            return Ok(cached);
        }

        ensure_depths(&mut scratch.depths, 2);
        let (d0_slice, d1_slice) = scratch.depths.split_at_mut(1);
        let d0 = &mut d0_slice[0];
        let d1 = &mut d1_slice[0];

        expand21_with_dedup(board, &mut d1.expand, true);
        eval_prob5_batch_vecs(
            &self.model,
            &d1.expand.unique_boards,
            &d1.expand.feats196,
            self.bearoff_ref(),
            self.config.board_sanity,
            &mut scratch.eval,
            &mut d1.leaves.raw_out,
            &mut d1.leaves.compact_feats,
            &mut d1.leaves.compact_idx,
            &mut d1.prob5_vecs,
            &mut d1.prob5_bo_handled,
        );

        let n_unique = d1.expand.unique_boards.len();
        d1.prob5_unique_slot.clear();
        d1.prob5_unique_slot.resize(n_unique, u32::MAX);
        d1.prob5_kept_unique.clear();

        for r in 0..21 {
            d1.prob5_roll_kept[r].clear();
            if d1.expand.roll_is_pass[r] {
                let pass_u = d1
                    .expand
                    .forced_pass_unique_idx
                    .expect("forced pass roll must record unique_idx");
                if d1.prob5_unique_slot[pass_u as usize] == u32::MAX {
                    d1.prob5_unique_slot[pass_u as usize] = d1.prob5_kept_unique.len() as u32;
                    d1.prob5_kept_unique.push(pass_u);
                }
                d1.prob5_roll_kept[r].push(ReplyRef::non_terminal(pass_u));
                continue;
            }

            let replies = d1.expand.roll_replies(r);
            let nr = replies.len();
            d1.roll_term.clear();
            d1.roll_term.resize(nr, false);
            d1.roll_scores.clear();
            d1.roll_scores.resize(nr, 0.0);
            for (j, &rep) in replies.iter().enumerate() {
                if rep.is_terminal() {
                    d1.roll_term[j] = true;
                } else {
                    let p_mover = flip_prob5_f64(d1.prob5_vecs[rep.unique_idx as usize]);
                    d1.roll_scores[j] = bgc_jan_cubeless_equity(&p_mover);
                }
            }
            d1.roll_keep[0].clear();
            d1.roll_keep[0].resize(nr, false);
            let _ = filter.apply(
                &d1.roll_scores[..nr],
                &d1.roll_term[..nr],
                &mut d1.filter_order,
                &mut d1.roll_keep[0][..nr],
            );

            for (j, &rep) in replies.iter().enumerate() {
                if !d1.roll_keep[0][j] {
                    continue;
                }
                if !rep.is_terminal() {
                    let u = rep.unique_idx;
                    if d1.prob5_unique_slot[u as usize] == u32::MAX {
                        d1.prob5_unique_slot[u as usize] = d1.prob5_kept_unique.len() as u32;
                        d1.prob5_kept_unique.push(u);
                    }
                }
                d1.prob5_roll_kept[r].push(rep);
            }
        }

        // Evaluate all unique kept children at 1-ply (parallel on `self.pool` when available).
        let n_tasks = d1.prob5_kept_unique.len();
        d1.prob5_child_mover.clear();
        d1.prob5_child_mover.resize(n_tasks, [0.0f64; 5]);
        if n_tasks > 0 {
            if self.use_parallel_pool() && n_tasks > 1 {
                let n_workers = self.threads().min(n_tasks).max(1);
                let mut guard = ScratchGuard::checkout(&self.scratch_pool, &self.model, n_workers);
                let next_idx = AtomicUsize::new(0);
                let unique_boards = &d1.expand.unique_boards;
                let kept_unique = &d1.prob5_kept_unique;
                let worker_results: Vec<Vec<(usize, [f64; 5])>> = self.pool_ref().install(|| {
                    guard
                        .scratches
                        .par_iter_mut()
                        .map(|ws| {
                            ensure_depths(&mut ws.depths, 1);
                            let mut local = Vec::with_capacity((n_tasks / n_workers) + 4);
                            loop {
                                let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                                if idx >= n_tasks {
                                    break;
                                }
                                let u = kept_unique[idx] as usize;
                                let opp_p = self.eval_prob5_vec_1ply_inner(
                                    &unique_boards[u],
                                    chash,
                                    &mut ws.eval,
                                    &mut ws.depths[0],
                                    None,
                                );
                                local.push((idx, flip_prob5_f64(opp_p)));
                            }
                            local
                        })
                        .collect()
                });
                for local in worker_results {
                    for (idx, p) in local {
                        d1.prob5_child_mover[idx] = p;
                    }
                }
            } else {
                for (idx, &u) in d1.prob5_kept_unique.iter().enumerate() {
                    let opp_p = self.eval_prob5_vec_1ply_inner(
                        &d1.expand.unique_boards[u as usize],
                        chash,
                        &mut scratch.eval,
                        d0,
                        scratch.local_cache.as_mut(),
                    );
                    d1.prob5_child_mover[idx] = flip_prob5_f64(opp_p);
                }
            }
        }

        // Fixed 0..21 f64 reduction (0-ULP deterministic across thread counts).
        let mut acc = [0.0f64; 5];
        for (r, &w) in DICE_WEIGHTS.iter().enumerate() {
            let mut best_eq = f64::NEG_INFINITY;
            let mut best_p = [0.0f64; 5];
            for &rep in &d1.prob5_roll_kept[r] {
                let p_mover = if rep.is_terminal() {
                    terminal_prob5_for_mover(rep.terminal_gr as i32)
                } else {
                    let slot = d1.prob5_unique_slot[rep.unique_idx as usize] as usize;
                    d1.prob5_child_mover[slot]
                };
                let eq = bgc_jan_cubeless_equity(&p_mover);
                if eq > best_eq {
                    best_eq = eq;
                    best_p = p_mover;
                }
            }
            for c in 0..5 {
                acc[c] += w * best_p[c];
            }
        }

        let res = clamp_prob5_f64(acc);
        self.cache_put_prob5_vec_opt(scratch.local_cache.as_mut(), board, 2, fhash, chash, res);
        Ok(res)
    }

    /// 1-ply position evaluation from `board.turn`'s view (matching `bgc_value_1ply`).
    pub fn value_1ply(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        scratch: &mut SearchScratch,
    ) -> Result<f64, SearchError> {
        if board.is_game_over() {
            if self.mode == EngineMode::Prob5 {
                return Ok(-(board.game_result() as f64));
            }
            return Err(SearchError::TerminalPosition);
        }
        let cube = self.require_cube(cube)?;
        match self.mode {
            EngineMode::Prob | EngineMode::Equity | EngineMode::Prob5 => {
                let (w, _) = self.eval_post_cube_entry(
                    board,
                    &[],
                    1,
                    false,
                    true,
                    self.config.level1_filter,
                    None,
                    scratch,
                )?;
                Ok(w[0])
            }
            EngineMode::Cubeful => {
                let c = cube.expect("Cubeful requires cube");
                let (w, _) = self.eval_post_cube_entry(
                    board,
                    &[c],
                    1,
                    false,
                    true,
                    self.config.level1_filter,
                    None,
                    scratch,
                )?;
                Ok(w[0])
            }
            EngineMode::Prob5Jan => {
                let (v, _) = self.eval_pre_cube_entry(
                    board,
                    cube,
                    1,
                    false,
                    true,
                    self.config.level1_filter,
                    None,
                    scratch,
                )?;
                Ok(v)
            }
        }
    }

    /// The 21 mover-view money reference values (`(1,1), (1,2), ..., (6,6)` in
    /// [`crate::DICE_PAIRS`] order) computed from a single 1-ply expansion (matching
    /// `bgc_dice_values` for `Cubeful`, `Equity`, and `Prob5`, and also supporting
    /// `Prob5Jan` with a valid money cube).
    ///
    /// Forced passes are included in the same expansion so a luck control variate
    /// `values[rolled] - sum_k DICE_WEIGHTS[k] * values[k]` is strictly zero-mean.
    pub fn dice_values(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        scratch: &mut SearchScratch,
    ) -> Result<[f64; 21], SearchError> {
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }
        match self.mode {
            EngineMode::Prob => return Err(SearchError::UnsupportedMode),
            EngineMode::Equity | EngineMode::Prob5 => {
                if cube.is_some() {
                    return Err(SearchError::InvalidArguments(
                        "dice_values expects cube = None for cubeless money models".to_string(),
                    ));
                }
            }
            EngineMode::Cubeful | EngineMode::Prob5Jan => {
                let c = cube.ok_or(SearchError::MissingCube)?;
                c.validate()?;
            }
        }

        ensure_depths(&mut scratch.depths, 1);
        let cur = &mut scratch.depths[0];
        expand21_with_dedup(board, &mut cur.expand, true);

        let mut values = [0.0f64; 21];
        if self.mode == EngineMode::Prob5Jan {
            let c = cube.expect("Prob5Jan requires cube");
            let leaf_player = 1 - board.turn;
            let branches = [JanBranch::from_cube(c, leaf_player)];
            leaf_jan_batch(
                &self.model,
                &cur.expand.unique_boards,
                &cur.expand.feats196,
                &branches,
                self.config.cube_fold,
                self.config.cube_fold,
                self.bearoff_ref(),
                &self.config,
                &mut scratch.eval,
                &mut scratch.bearoff,
                &mut cur.leaves,
            );
            for (k, slot) in values.iter_mut().enumerate() {
                let mut best = JanLeaf::default();
                let mut bv = 0.0f32;
                let mut bs = 0.0f32;
                let mut have = false;
                for &rep in cur.expand.roll_replies(k) {
                    let lf = if rep.is_terminal() {
                        jan_terminal_leaf(&branches, rep.terminal_gr as i32)
                    } else {
                        cur.leaves.jan_leaves[rep.unique_idx as usize]
                    };
                    if jan_pick_better_opp(lf.v[0], lf.sec, have, &mut bv, &mut bs) {
                        best = lf;
                        have = true;
                    }
                }
                let v = -best.v[0];
                if !v.is_finite() {
                    return Err(SearchError::InvalidArguments(
                        "non-finite dice value encountered".to_string(),
                    ));
                }
                *slot = v;
            }
            return Ok(values);
        }

        let route_bearoff = match self.mode {
            EngineMode::Cubeful => self
                .bearoff_ref()
                .is_some_and(|bo| bo.may_reach(board, 1, self.config.bearoff_hazard)),
            EngineMode::Prob5 => self.config.prob5_bearoff && self.bearoff_ref().is_some(),
            _ => false,
        };
        let cube_slice: [CubeState; 1];
        let cubes_arg: &[CubeState] = if self.mode == EngineMode::Cubeful {
            cube_slice = [cube.expect("Cubeful requires cube")];
            &cube_slice
        } else {
            &[]
        };

        leaf_scalar_batch(
            &self.model,
            self.mode,
            &cur.expand.unique_boards,
            &cur.expand.feats196,
            cubes_arg,
            true,
            self.bearoff_ref(),
            route_bearoff,
            &self.config,
            &mut scratch.eval,
            &mut scratch.bearoff,
            &mut cur.leaves,
        );

        let gc = if self.mode == EngineMode::Cubeful {
            cube.expect("Cubeful requires cube").gammons_count()
        } else {
            true
        };
        for (k, slot) in values.iter_mut().enumerate() {
            let mut best = f64::INFINITY;
            for &rep in cur.expand.roll_replies(k) {
                let val = if rep.is_terminal() {
                    terminal_opp_value(self.mode, rep.terminal_gr as i32, gc)
                } else {
                    cur.leaves.vals[rep.unique_idx as usize]
                };
                if val < best {
                    best = val;
                }
            }
            let v = -best;
            if !v.is_finite() {
                return Err(SearchError::InvalidArguments(
                    "non-finite dice value encountered".to_string(),
                ));
            }
            *slot = v;
        }
        Ok(values)
    }

    /// Analyze all legal checker plays for `(d1, d2)` at `plies` (`0..=MAX_DEPTH`), returning
    /// moves sorted best-first (empty `Vec` on a forced pass).
    pub fn analyze_moves(
        &self,
        board: &BoardState,
        dice: (i32, i32),
        cube: Option<CubeState>,
        plies: u8,
        scratch: &mut SearchScratch,
    ) -> Result<Vec<ScoredMove>, SearchError> {
        self.analyze_moves_impl(
            board,
            dice,
            cube,
            plies,
            self.config.root_filter,
            self.config.level1_filter,
            None,
            None,
            scratch,
        )
    }

    /// Cancellable checker-play analysis at `plies` (`0..=MAX_DEPTH`).
    pub fn analyze_moves_cancellable(
        &self,
        board: &BoardState,
        dice: (i32, i32),
        cube: Option<CubeState>,
        plies: u8,
        cancel: &CancelToken,
        scratch: &mut SearchScratch,
    ) -> Result<Vec<ScoredMove>, SearchError> {
        self.analyze_moves_impl(
            board,
            dice,
            cube,
            plies,
            self.config.root_filter,
            self.config.level1_filter,
            None,
            Some(cancel),
            scratch,
        )
    }

    /// Iterative-deepening streaming checker analysis (`1-ply` then `2-ply` for `Analysis2Ply`
    /// and `Exact`; single pass for `Analysis1Ply` and `Play2Ply`).
    ///
    /// `on_depth` is invoked strictly on the calling thread between passes; respects `cancel`.
    pub fn analyze_moves_streaming<F>(
        &self,
        board: &BoardState,
        dice: (i32, i32),
        cube: Option<CubeState>,
        preset: AnalysisPreset,
        cancel: &CancelToken,
        mut on_depth: F,
    ) -> Result<Vec<ScoredMove>, SearchError>
    where
        F: FnMut(DepthUpdate),
    {
        check_cancel(Some(cancel))?;
        let mut scratch_guard =
            SearchScratchGuard::checkout(&self.search_scratch_pool, &self.model);
        let scratch = scratch_guard.get_mut();
        match preset {
            AnalysisPreset::Analysis1Ply => {
                let moves1 = self.analyze_moves_impl(
                    board,
                    dice,
                    cube,
                    1,
                    preset.root_filter(),
                    MoveFilter::ALL,
                    None,
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
                    depth: 1,
                    moves: moves1.clone(),
                    cube: None,
                });
                Ok(moves1)
            }
            AnalysisPreset::Play2Ply => {
                let moves2 = self.analyze_moves_impl(
                    board,
                    dice,
                    cube,
                    2,
                    preset.root_filter(),
                    preset.level1_filter(),
                    None,
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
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
                // runs Analysis2Ply for checker play.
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
                let moves1 = self.analyze_moves_impl(
                    board,
                    dice,
                    cube,
                    1,
                    d1_filter,
                    MoveFilter::ALL,
                    None,
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
                    depth: 1,
                    moves: moves1.clone(),
                    cube: None,
                });
                if moves1.is_empty() {
                    return Ok(moves1);
                }
                check_cancel(Some(cancel))?;

                // Pass 2 re-uses Pass 1's equities for root screening (`PLAN.md`).
                let mut prior_scores = vec![f64::NEG_INFINITY; moves1.len()];
                let mut prior_sec = vec![0.0f64; moves1.len()];
                for m in &moves1 {
                    prior_scores[m.index] = m.score;
                    prior_sec[m.index] = m.secondary;
                }
                let moves2 = self.analyze_moves_impl(
                    board,
                    dice,
                    cube,
                    2,
                    eff_preset.root_filter(),
                    eff_preset.level1_filter(),
                    Some((&prior_scores, &prior_sec)),
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
                    depth: 2,
                    moves: moves2.clone(),
                    cube: None,
                });
                Ok(moves2)
            }
        }
    }

    /// Core checker analysis implementation supporting `0..=MAX_DEPTH` plies, optional
    /// prior-depth root screening scores, cancellation, and flat `rayon` parallelism.
    #[allow(clippy::too_many_arguments)]
    fn analyze_moves_impl(
        &self,
        board: &BoardState,
        dice: (i32, i32),
        cube: Option<CubeState>,
        plies: u8,
        root_filter: MoveFilter,
        level1_filter: MoveFilter,
        prior_root: Option<(&[f64], &[f64])>,
        cancel: Option<&CancelToken>,
        scratch: &mut SearchScratch,
    ) -> Result<Vec<ScoredMove>, SearchError> {
        let (d1, d2) = dice;
        if !(1..=6).contains(&d1) || !(1..=6).contains(&d2) {
            return Err(SearchError::InvalidArguments(format!(
                "invalid dice ({d1}, {d2}); expected 1..=6"
            )));
        }
        Self::check_depth(plies)?;
        check_cancel(cancel)?;
        let cube = self.require_cube(cube)?;

        let n = expand_roll_root(board, d1, d2, &mut scratch.root_expand);
        if n == 0 {
            return Ok(Vec::new());
        }

        scratch.root_scores.clear();
        scratch.root_scores.resize(n, 0.0);
        scratch.root_sort_key.clear();
        scratch.root_sort_key.resize(n, 0.0);
        scratch.root_sec.clear();
        scratch.root_sec.resize(n, 0.0);
        scratch.root_exact.clear();
        scratch.root_exact.resize(n, false);
        scratch.root_term.clear();
        scratch.root_term.resize(n, false);
        scratch.root_keep.clear();
        scratch.root_keep.resize(n, true);
        scratch.root_group.clear();
        scratch.root_group.resize(n, 0);

        for i in 0..n {
            scratch.root_term[i] = scratch.root_expand.replies[i].is_terminal();
        }

        let gc_root = cube.is_none_or(|c| c.gammons_count());

        // ── Step 1: Root screening scores (prior-depth if supplied, else 0-ply) ──
        if let Some((prior_scores, prior_sec)) = prior_root {
            scratch.root_scores[..n].copy_from_slice(&prior_scores[..n]);
            scratch.root_sort_key[..n].copy_from_slice(&prior_scores[..n]);
            scratch.root_sec[..n].copy_from_slice(&prior_sec[..n]);
        } else {
            let need_0ply = plies == 0
                || (self.mode == EngineMode::Prob5Jan && !self.config.bearoff_leaves_only)
                || !root_filter.is_all();
            if need_0ply {
                if self.mode == EngineMode::Prob5Jan {
                    let c = cube.expect("Prob5Jan requires cube");
                    let opp = 1 - board.turn;
                    let br = [JanBranch::from_cube(c, opp)];
                    let fold_0 = self.config.cube_fold && self.config.fold_0ply;
                    leaf_jan_batch(
                        &self.model,
                        &scratch.root_expand.unique_boards,
                        &scratch.root_expand.feats196,
                        &br,
                        fold_0,
                        true,
                        self.bearoff_ref(),
                        &self.config,
                        &mut scratch.eval,
                        &mut scratch.bearoff,
                        &mut scratch.root_leaves,
                    );
                    for i in 0..n {
                        let rep = scratch.root_expand.replies[i];
                        let lf = if rep.is_terminal() {
                            jan_terminal_leaf(&br, rep.terminal_gr as i32)
                        } else {
                            scratch.root_leaves.jan_leaves[rep.unique_idx as usize]
                        };
                        scratch.root_scores[i] = -lf.v[0];
                        scratch.root_sort_key[i] = -lf.v[0];
                        scratch.root_sec[i] = -lf.sec;
                        scratch.root_exact[i] = lf.exact_tier;
                    }
                } else {
                    let cubes_buf;
                    let cubes: &[CubeState] = match cube {
                        Some(c) => {
                            cubes_buf = [c];
                            &cubes_buf
                        }
                        None => &[],
                    };
                    let route_0 = match self.mode {
                        EngineMode::Cubeful => self
                            .bearoff_ref()
                            .is_some_and(|bo| bo.may_reach(board, 1, self.config.bearoff_hazard)),
                        EngineMode::Prob5 => {
                            self.config.prob5_bearoff && self.bearoff_ref().is_some()
                        }
                        _ => false,
                    };
                    leaf_scalar_batch(
                        &self.model,
                        self.mode,
                        &scratch.root_expand.unique_boards,
                        &scratch.root_expand.feats196,
                        cubes,
                        true,
                        self.bearoff_ref(),
                        route_0,
                        &self.config,
                        &mut scratch.eval,
                        &mut scratch.bearoff,
                        &mut scratch.root_leaves,
                    );
                    for i in 0..n {
                        let rep = scratch.root_expand.replies[i];
                        let opp_v = if rep.is_terminal() {
                            scratch.root_exact[i] = true;
                            terminal_opp_value(self.mode, rep.terminal_gr as i32, gc_root)
                        } else {
                            let u = rep.unique_idx as usize;
                            scratch.root_exact[i] = scratch.root_leaves.is_exact[u];
                            scratch.root_leaves.vals[u]
                        };
                        scratch.root_scores[i] = flip_scalar(self.mode, opp_v);
                        scratch.root_sort_key[i] = -opp_v;
                    }
                }
            }
        }

        // ── Step 2: Deep expansion of kept candidates (plies >= 1) ───
        let mut route_groups_active = false;
        if plies >= 1 {
            let mut skip_deep = false;
            if !root_filter.is_all() {
                if self.config.parity_select1_root && prior_root.is_none() && n > 1 {
                    let mut best0 = f64::NEG_INFINITY;
                    for &s in &scratch.root_scores[..n] {
                        if s > best0 {
                            best0 = s;
                        }
                    }
                    let thresh = root_filter.thresh as f64;
                    let mut nkeep = 0usize;
                    for i in 0..n {
                        let keep =
                            scratch.root_term[i] || (best0 - scratch.root_scores[i]) <= thresh;
                        scratch.root_keep[i] = keep;
                        if keep {
                            nkeep += 1;
                        }
                    }
                    if nkeep == 1 {
                        for i in 0..n {
                            if !scratch.root_keep[i] {
                                scratch.root_scores[i] = f64::NAN;
                                scratch.root_sort_key[i] = f64::NAN;
                            }
                        }
                        skip_deep = true;
                    }
                } else {
                    let _ = root_filter.apply(
                        &scratch.root_scores[..n],
                        &scratch.root_term[..n],
                        &mut scratch.filter_order,
                        &mut scratch.root_keep[..n],
                    );
                }
            }

            if self.mode == EngineMode::Prob5Jan
                && self.config.parity_select1_root
                && plies == 1
                && n == 1
            {
                skip_deep = true;
            }

            if !skip_deep {
                let allow_bo_sc = !self.config.bearoff_leaves_only;
                let cubeful_route = allow_bo_sc
                    && self.mode == EngineMode::Cubeful
                    && self
                        .bearoff_ref()
                        .is_some_and(|bo| bo.may_reach(board, 2, self.config.bearoff_hazard));
                route_groups_active = cubeful_route && plies == 1;

                // Resolve terminals, pruned entries, and exact bearoff short-circuits first,
                // collecting non-terminal candidates that genuinely need `V(rs, cube, plies)`.
                let mut eval_cands: Vec<(usize, BoardState)> = Vec::with_capacity(n);
                for i in 0..n {
                    if !scratch.root_keep[i] {
                        if self.config.parity_select1_root && prior_root.is_none() {
                            scratch.root_scores[i] = f64::NAN;
                            scratch.root_sort_key[i] = f64::NAN;
                        }
                        continue;
                    }

                    let rep = scratch.root_expand.replies[i];
                    if rep.is_terminal() {
                        let v = terminal_mover_value(self.mode, rep.terminal_gr as i32, gc_root);
                        scratch.root_scores[i] = v;
                        scratch.root_sort_key[i] = v;
                        if self.mode == EngineMode::Prob5Jan {
                            scratch.root_sec[i] = rep.terminal_gr as f64;
                        }
                        scratch.root_group[i] = 0;
                        continue;
                    }

                    let rs = scratch.root_expand.plays[i].resulting_state;

                    if allow_bo_sc && self.mode == EngineMode::Prob5Jan && scratch.root_exact[i] {
                        continue;
                    }

                    if cubeful_route {
                        let bo = self.bearoff_ref().unwrap();
                        let c = cube.expect("Cubeful requires cube");
                        if bo.exact_tier(&rs, self.config.bearoff_hazard) != BearoffTier::None {
                            let opp_persp = c.persp_for(1 - board.turn);
                            let fold = self.config.cube_levels != CubeLevels::None;
                            let opp_v = bo
                                .race_equity(
                                    &rs,
                                    opp_persp,
                                    fold,
                                    self.config.bearoff_hazard,
                                    &mut scratch.bearoff,
                                )
                                .expect("exact tier must yield race_equity");
                            scratch.root_scores[i] = -opp_v;
                            scratch.root_sort_key[i] = -opp_v;
                            scratch.root_group[i] = 0;
                            continue;
                        }
                        let leaves_may_reach = bo.may_reach(&rs, 1, self.config.bearoff_hazard);
                        scratch.root_group[i] = u8::from(!leaves_may_reach);
                    }

                    eval_cands.push((i, rs));
                }

                // Execute all remaining candidates at depth `plies` (parallel when pool is active).
                if !eval_cands.is_empty() {
                    if !self.use_parallel_pool() || (plies == 1 && eval_cands.len() == 1) {
                        for &(cand_i, rs) in &eval_cands {
                            check_cancel(cancel)?;
                            let (opp_v, opp_sec) = self.eval_pre_cube_entry(
                                &rs,
                                cube,
                                plies,
                                true,
                                true,
                                level1_filter,
                                cancel,
                                scratch,
                            )?;
                            self.record_root_candidate(cand_i, opp_v, opp_sec, scratch);
                        }
                    } else if plies == 1 {
                        // Parallelize across root candidates at 1-ply using lightweight WorkerScratch.
                        let results =
                            self.eval_candidates_1ply_parallel(&eval_cands, cube, cancel)?;
                        for (&(cand_i, _), &(opp_v, opp_sec)) in
                            eval_cands.iter().zip(results.iter())
                        {
                            self.record_root_candidate(cand_i, opp_v, opp_sec, scratch);
                        }
                    } else {
                        // plies >= 2: build L1Plans for all candidates, then execute ONE flat
                        // rayon worklist across all `(cand, roll, child)` tasks!
                        let results = self.eval_candidates_deep_parallel(
                            &eval_cands,
                            cube,
                            plies,
                            level1_filter,
                            cancel,
                            scratch,
                        )?;
                        for (&(cand_i, _), &(opp_v, opp_sec)) in
                            eval_cands.iter().zip(results.iter())
                        {
                            self.record_root_candidate(cand_i, opp_v, opp_sec, scratch);
                        }
                    }
                }
            }
        }

        // ── Step 3: Build & sort ScoredMove list ─────────────────────
        let mut moves = Vec::with_capacity(n);
        for i in 0..n {
            moves.push(ScoredMove {
                index: i,
                play: scratch.root_expand.plays[i],
                score: scratch.root_scores[i],
                secondary: scratch.root_sec[i],
                evaluated: scratch.root_keep[i],
            });
        }

        let mode = self.mode;
        let sort_keys = &scratch.root_sort_key;
        let groups = &scratch.root_group;
        moves.sort_by(|a, b| {
            b.evaluated.cmp(&a.evaluated).then_with(|| {
                if mode == EngineMode::Prob5Jan {
                    let fa = a.score as f32;
                    let fb = b.score as f32;
                    fb.total_cmp(&fa)
                        .then_with(|| (b.secondary as f32).total_cmp(&(a.secondary as f32)))
                        .then_with(|| a.index.cmp(&b.index))
                } else {
                    let ka = sort_keys[a.index];
                    let kb = sort_keys[b.index];
                    kb.total_cmp(&ka)
                        .then_with(|| {
                            if route_groups_active {
                                groups[a.index].cmp(&groups[b.index])
                            } else {
                                std::cmp::Ordering::Equal
                            }
                        })
                        .then_with(|| a.index.cmp(&b.index))
                }
            })
        });

        Ok(moves)
    }

    #[inline]
    fn record_root_candidate(
        &self,
        cand_i: usize,
        opp_v: f64,
        opp_sec: f64,
        scratch: &mut SearchScratch,
    ) {
        let mover_v = flip_scalar(self.mode, opp_v);
        scratch.root_scores[cand_i] = mover_v;
        scratch.root_sort_key[cand_i] = if self.mode == EngineMode::Prob {
            -opp_v
        } else {
            mover_v
        };
        if self.mode == EngineMode::Prob5Jan {
            scratch.root_sec[cand_i] = -opp_sec;
        }
    }

    /// Parallel 1-ply evaluation across multiple root candidates (`threads > 1`).
    fn eval_candidates_1ply_parallel(
        &self,
        cands: &[(usize, BoardState)],
        cube: Option<CubeState>,
        cancel: Option<&CancelToken>,
    ) -> Result<Vec<(f64, f64)>, SearchError> {
        let n = cands.len();
        let n_workers = self.threads().min(n);
        let mut guard = ScratchGuard::checkout(&self.scratch_pool, &self.model, n_workers);
        let next_idx = AtomicUsize::new(0);
        let req_buf;
        let req_cubes: &[CubeState] = match cube {
            Some(c) => {
                req_buf = [c];
                &req_buf
            }
            None => &[],
        };

        type BatchOut = Vec<(usize, (f64, f64))>;
        let batches: Result<Vec<BatchOut>, SearchError> = self.pool_ref().install(|| {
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
                        ensure_depths(&mut scratch.depths, 1);
                        let (vals, secs) = self.eval_pre_cube_multi_seq(
                            &rs,
                            req_cubes,
                            1,
                            true,
                            true,
                            [MoveFilter::ALL; 2],
                            cancel,
                            &mut scratch.eval,
                            &mut scratch.bearoff,
                            &mut scratch.depths,
                            None,
                            None,
                        )?;
                        local.push((idx, (vals[0], secs[0])));
                    }
                    Ok(local)
                })
                .collect()
        });

        let mut out = vec![(0.0, 0.0); n];
        for batch in batches? {
            for (idx, val) in batch {
                out[idx] = val;
            }
        }
        Ok(out)
    }

    /// Evaluate a caller-selected list of non-terminal post-move candidate boards at `plies >= 2`
    /// using the flat parallel worklist (for progressive `2 -> 3` ply root screening prototypes).
    /// Returns `(opp_val, opp_sec)` per candidate (mover's value is `flip_scalar(mode, opp_val)`).
    pub fn eval_candidates_at_depth(
        &self,
        cands: &[(usize, BoardState)],
        cube: Option<CubeState>,
        plies: u8,
        scratch: &mut SearchScratch,
    ) -> Result<Vec<(f64, f64)>, SearchError> {
        Self::check_depth(plies)?;
        let cube = self.require_cube(cube)?;
        if cands.is_empty() {
            return Ok(Vec::new());
        }
        if plies >= 2 && self.use_parallel_pool() {
            self.eval_candidates_deep_parallel(
                cands,
                cube,
                plies,
                self.config.level1_filter,
                None,
                scratch,
            )
        } else {
            let mut out = Vec::with_capacity(cands.len());
            for &(_, rs) in cands {
                out.push(self.eval_pre_cube_entry(
                    &rs,
                    cube,
                    plies,
                    true,
                    true,
                    self.config.level1_filter,
                    None,
                    scratch,
                )?);
            }
            Ok(out)
        }
    }

    /// Flat-parallel `plies >= 2` evaluation across all kept root candidates:
    /// 1. Build an `L1Plan` per candidate (parallel across candidates when `cands.len() >= 2`).
    /// 2. Execute ONE flat `rayon` worklist across all `(cand, roll, child)` tasks.
    /// 3. Deterministically reduce each plan in reply order and fixed `0..21` `f64` order,
    ///    fold `W -> V`, and store into `self.cache`.
    fn eval_candidates_deep_parallel(
        &self,
        cands: &[(usize, BoardState)],
        cube: Option<CubeState>,
        plies: u8,
        level1_filter: MoveFilter,
        cancel: Option<&CancelToken>,
        scratch: &mut SearchScratch,
    ) -> Result<Vec<(f64, f64)>, SearchError> {
        check_cancel(cancel)?;
        let inner_filters = self.inner_filters_for(plies, level1_filter);
        let n = cands.len();
        let fold_cube = self.mode.is_cubeful()
            && self.config.cube_levels != CubeLevels::None
            && (self.mode == EngineMode::Cubeful || self.config.cube_fold);
        let force_jacoby_cash =
            self.mode == EngineMode::Cubeful && !self.config.parity_internal_fold;

        type BuiltCand = (CandPlanState, Vec<FlatChildTask>);
        // Phase A: build per-candidate L1Plans (and their local task slices).
        let mut built: Vec<BuiltCand> = if n >= 2 {
            let n_workers = self.threads().min(n);
            let mut guard = ScratchGuard::checkout(&self.scratch_pool, &self.model, n_workers);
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
                                ensure_depths(&mut wscratch.depths, 1);
                                let item = self.build_cand_plan(
                                    &rs,
                                    cube,
                                    plies,
                                    fold_cube,
                                    inner_filters,
                                    &mut wscratch.eval,
                                    &mut wscratch.bearoff,
                                    &mut wscratch.depths[0],
                                )?;
                                local.push((idx, item));
                            }
                            Ok(local)
                        })
                        .collect()
                });
            let mut ordered: Vec<Option<(CandPlanState, Vec<FlatChildTask>)>> =
                (0..n).map(|_| None).collect();
            for batch in batches? {
                for (idx, item) in batch {
                    ordered[idx] = Some(item);
                }
            }
            ordered.into_iter().map(|o| o.unwrap()).collect()
        } else {
            let mut v = Vec::with_capacity(1);
            let (_, rs) = cands[0];
            ensure_depths(&mut scratch.depths, 1);
            v.push(self.build_cand_plan(
                &rs,
                cube,
                plies,
                fold_cube,
                inner_filters,
                &mut scratch.eval,
                &mut scratch.bearoff,
                &mut scratch.depths[0],
            )?);
            v
        };

        // Flatten all per-candidate child tasks into one flat worklist, rebasing task indices.
        let total_tasks: usize = built.iter().map(|(_, t)| t.len()).sum();
        let mut all_tasks = Vec::with_capacity(total_tasks);
        for (state, local_tasks) in &mut built {
            let base = all_tasks.len();
            if let CandPlanState::Planned { plan, .. } = state {
                if let Some(ref mut p_idx) = plan.pass_task_idx {
                    *p_idx += base;
                }
                for entry in &mut plan.entries {
                    if let PlanEntry::Child { task_idx, .. } = entry {
                        *task_idx += base;
                    }
                }
            }
            all_tasks.append(local_tasks);
        }

        // Phase B: execute ALL child tasks across all candidates in ONE flat parallel pass!
        let task_results = self.execute_flat_tasks(&all_tasks, true, inner_filters, cancel)?;

        // Phase C: deterministic per-candidate reduction + W -> V fold.
        let mut out = Vec::with_capacity(n);
        for (idx, (mut state, _)) in built.into_iter().enumerate() {
            match &mut state {
                CandPlanState::Immediate(v, s) => out.push((*v, *s)),
                CandPlanState::Planned { plan, closure } => {
                    self.finalize_l1_plan(plan, &task_results, true);
                    if let Some(cl) = closure {
                        let c = cube.expect("cubeful mode requires cube");
                        let (_, rs) = cands[idx];
                        let v_nd = plan.out_vals[cl.nd_slot[0]];
                        let sec = plan.out_secs[cl.nd_slot[0]];
                        let val = if let Some(at_idx) = cl.at_slot[0] {
                            let v_dt = 2.0 * plan.out_vals[at_idx];
                            fold_money_cube(
                                v_nd,
                                v_dt,
                                c.persp_for(rs.turn),
                                c.jacoby,
                                force_jacoby_cash,
                            )
                        } else {
                            v_nd
                        };
                        out.push((val, sec));
                    } else {
                        out.push((plan.out_vals[0], plan.out_secs[0]));
                    }
                }
            }
        }
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn build_cand_plan(
        &self,
        rs: &BoardState,
        cube: Option<CubeState>,
        plies: u8,
        fold_cube: bool,
        inner_filters: [MoveFilter; 2],
        eval: &mut EvalScratch,
        bo_scratch: &mut BearoffScratch,
        cur: &mut DepthScratch,
    ) -> Result<(CandPlanState, Vec<FlatChildTask>), SearchError> {
        let mut local_tasks = Vec::new();
        if !self.config.bearoff_leaves_only {
            let req_buf;
            let req: &[CubeState] = match cube {
                Some(c) => {
                    req_buf = [c];
                    &req_buf
                }
                None => &[],
            };
            if let Some((vals, secs)) = self.try_bearoff_pre_cube(rs, req, bo_scratch) {
                return Ok((CandPlanState::Immediate(vals[0], secs[0]), local_tasks));
            }
        }
        if self.mode.is_cubeful() {
            let c = cube.expect("cubeful mode requires cube");
            let cl = build_cube_closure(&[c], rs.turn, fold_cube);
            let plan = self.build_l1_plan_raw(
                rs,
                &cl.w_cubes[..cl.w_len],
                plies,
                true,
                inner_filters,
                &mut local_tasks,
                eval,
                bo_scratch,
                cur,
            )?;
            Ok((
                CandPlanState::Planned {
                    plan: Box::new(plan),
                    closure: Some(cl),
                },
                local_tasks,
            ))
        } else {
            let plan = self.build_l1_plan_raw(
                rs,
                &[],
                plies,
                true,
                inner_filters,
                &mut local_tasks,
                eval,
                bo_scratch,
                cur,
            )?;
            Ok((
                CandPlanState::Planned {
                    plan: Box::new(plan),
                    closure: None,
                },
                local_tasks,
            ))
        }
    }

    /// Best legal checker play for `(d1, d2)` at `plies` (`0..=MAX_DEPTH`), or `Ok(None)` on a
    /// forced pass.
    pub fn best_move(
        &self,
        board: &BoardState,
        dice: (i32, i32),
        cube: Option<CubeState>,
        plies: u8,
        scratch: &mut SearchScratch,
    ) -> Result<Option<ScoredMove>, SearchError> {
        let moves = self.analyze_moves(board, dice, cube, plies, scratch)?;
        Ok(moves.into_iter().next())
    }

    /// Full money-game cube analysis at `plies` (`0..=MAX_DEPTH`): computes
    /// `(v_no_double, v_double_take_raw) = W(board, {cube, after_take(cube)}, plies)` in one pass
    /// and applies [`crate::expectimax::types::money_cube_decision`].
    pub fn analyze_cube(
        &self,
        board: &BoardState,
        cube: CubeState,
        plies: u8,
        scratch: &mut SearchScratch,
    ) -> Result<CubeEval, SearchError> {
        let inner = self.inner_filters_for(plies, self.config.level1_filter);
        self.analyze_cube_impl(board, cube, plies, inner, None, scratch)
    }

    // Select the leaf policy for the whole call, including screening and transposition keys.
    // The shallow handle reuses the weights, cache, workers and scratch held by this engine.
    fn cube_preset_override(&self, preset: AnalysisPreset) -> Option<Self> {
        (preset == AnalysisPreset::Analysis3PlyCube
            && self.mode == EngineMode::Cubeful
            && !self.config.clamp_cubeful_leaves)
            .then(|| {
                self.shared_handle(
                    Arc::clone(&self.met),
                    SearchConfig {
                        clamp_cubeful_leaves: true,
                        ..self.config
                    },
                )
            })
    }

    /// Full money-game cube analysis under a named [`AnalysisPreset`] (including
    /// [`AnalysisPreset::Analysis3PlyCube`], which uses `L1 = 1..3/0.06`, `L2 = 1..2/0.04`,
    /// and legal payoff bounds for cubeful network leaves).
    pub fn analyze_cube_preset(
        &self,
        board: &BoardState,
        cube: CubeState,
        preset: AnalysisPreset,
        scratch: &mut SearchScratch,
    ) -> Result<CubeEval, SearchError> {
        let selected = self.cube_preset_override(preset);
        selected.as_ref().unwrap_or(self).analyze_cube_impl(
            board,
            cube,
            preset.max_depth(),
            preset.inner_filters(),
            None,
            scratch,
        )
    }

    /// Cancellable money-game cube analysis at `plies` (`0..=MAX_DEPTH`).
    pub fn analyze_cube_cancellable(
        &self,
        board: &BoardState,
        cube: CubeState,
        plies: u8,
        cancel: &CancelToken,
        scratch: &mut SearchScratch,
    ) -> Result<CubeEval, SearchError> {
        let inner = self.inner_filters_for(plies, self.config.level1_filter);
        self.analyze_cube_impl(board, cube, plies, inner, Some(cancel), scratch)
    }

    /// Iterative-deepening streaming cube analysis (`1-ply` then `2-ply` for `Analysis2Ply`
    /// and `Exact`; `1-ply` -> `2-ply` -> `3-ply` for `Analysis3PlyCube`; single pass for
    /// `Analysis1Ply` and `Play2Ply`).
    ///
    /// `on_depth` is invoked strictly on the calling thread between passes; respects `cancel`.
    pub fn analyze_cube_streaming<F>(
        &self,
        board: &BoardState,
        cube: CubeState,
        preset: AnalysisPreset,
        cancel: &CancelToken,
        mut on_depth: F,
    ) -> Result<CubeEval, SearchError>
    where
        F: FnMut(DepthUpdate),
    {
        check_cancel(Some(cancel))?;
        let mut scratch_guard =
            SearchScratchGuard::checkout(&self.search_scratch_pool, &self.model);
        let scratch = scratch_guard.get_mut();
        match preset {
            AnalysisPreset::Analysis1Ply => {
                let ev1 = self.analyze_cube_impl(
                    board,
                    cube,
                    1,
                    [MoveFilter::ALL; 2],
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
                    depth: 1,
                    moves: Vec::new(),
                    cube: Some(ev1.decision),
                });
                Ok(ev1)
            }
            AnalysisPreset::Play2Ply => {
                let ev2 = self.analyze_cube_impl(
                    board,
                    cube,
                    2,
                    preset.inner_filters(),
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
                    depth: 2,
                    moves: Vec::new(),
                    cube: Some(ev2.decision),
                });
                Ok(ev2)
            }
            AnalysisPreset::Analysis2Ply | AnalysisPreset::Exact => {
                let ev1 = self.analyze_cube_impl(
                    board,
                    cube,
                    1,
                    [MoveFilter::ALL; 2],
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
                    depth: 1,
                    moves: Vec::new(),
                    cube: Some(ev1.decision),
                });
                check_cancel(Some(cancel))?;
                let ev2 = self.analyze_cube_impl(
                    board,
                    cube,
                    2,
                    preset.inner_filters(),
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
                    depth: 2,
                    moves: Vec::new(),
                    cube: Some(ev2.decision),
                });
                Ok(ev2)
            }
            AnalysisPreset::Analysis3PlyCube => {
                let selected = self.cube_preset_override(preset);
                let engine = selected.as_ref().unwrap_or(self);
                let ev1 = engine.analyze_cube_impl(
                    board,
                    cube,
                    1,
                    [MoveFilter::ALL; 2],
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
                    depth: 1,
                    moves: Vec::new(),
                    cube: Some(ev1.decision),
                });
                check_cancel(Some(cancel))?;
                let ev2 = engine.analyze_cube_impl(
                    board,
                    cube,
                    2,
                    AnalysisPreset::Analysis2Ply.inner_filters(),
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
                    depth: 2,
                    moves: Vec::new(),
                    cube: Some(ev2.decision),
                });
                check_cancel(Some(cancel))?;
                let ev3 = engine.analyze_cube_impl(
                    board,
                    cube,
                    3,
                    preset.inner_filters(),
                    Some(cancel),
                    scratch,
                )?;
                check_cancel(Some(cancel))?;
                on_depth(DepthUpdate {
                    depth: 3,
                    moves: Vec::new(),
                    cube: Some(ev3.decision),
                });
                Ok(ev3)
            }
        }
    }

    fn analyze_cube_impl(
        &self,
        board: &BoardState,
        cube: CubeState,
        plies: u8,
        inner_filters: [MoveFilter; 2],
        cancel: Option<&CancelToken>,
        scratch: &mut SearchScratch,
    ) -> Result<CubeEval, SearchError> {
        if !self.mode.is_cubeful() {
            return Err(SearchError::IncompatibleModel(format!(
                "analyze_cube requires Cubeful or Prob5Jan mode, got {:?}",
                self.mode
            )));
        }
        Self::check_depth(plies)?;
        check_cancel(cancel)?;
        cube.validate()?;
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        let persp = cube.persp_for(board.turn);
        if persp == CubePerspective::Theirs {
            let (w, _) = self.eval_post_cube_entry_filters(
                board,
                &[cube],
                plies,
                true,
                true,
                inner_filters,
                cancel,
                scratch,
            )?;
            return Ok(CubeEval::from_money_values(
                plies,
                w[0],
                f64::NAN,
                persp,
                cube.jacoby,
            ));
        }

        let cubes = [cube, cube.after_take(board.turn)];
        let (w, _) = self.eval_post_cube_entry_filters(
            board,
            &cubes,
            plies,
            true,
            true,
            inner_filters,
            cancel,
            scratch,
        )?;
        let v_nd = w[0];
        let v_dt = 2.0 * w[1];
        Ok(CubeEval::from_money_values(
            plies,
            v_nd,
            v_dt,
            persp,
            cube.jacoby,
        ))
    }

    /// Money-game double offer decision (matching `bgc_offer_double`).
    pub fn offer_double(
        &self,
        board: &BoardState,
        cube: CubeState,
        plies: u8,
        scratch: &mut SearchScratch,
    ) -> Result<(bool, CubeEval), SearchError> {
        if !self.mode.is_cubeful() {
            return Ok((false, CubeEval::cannot_double(plies)));
        }
        Self::check_depth(plies)?;
        cube.validate()?;
        if !cube.can_offer(board.turn) {
            return Ok((false, CubeEval::cannot_double(plies)));
        }
        let eval = self.analyze_cube(board, cube, plies, scratch)?;
        Ok((eval.should_double, eval))
    }

    /// Money-game take/pass response (matching `bgc_respond_to_double`).
    pub fn respond_to_double(
        &self,
        board: &BoardState,
        cube: CubeState,
        plies: u8,
        hint: Option<&CubeEval>,
        scratch: &mut SearchScratch,
    ) -> Result<bool, SearchError> {
        if !self.mode.is_cubeful() {
            return Ok(true);
        }
        Self::check_depth(plies)?;
        cube.validate()?;
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        if self.mode == EngineMode::Cubeful && !self.config.bearoff_leaves_only {
            if let Some(bo) = self.bearoff_ref() {
                let persp = cube.persp_for(board.turn);
                if let Some((_, v_dt)) = bo.race_cube_values(
                    board,
                    persp,
                    self.config.bearoff_hazard,
                    &mut scratch.bearoff,
                ) {
                    return Ok(v_dt <= 1.0);
                }
            }
        }

        if let Some(h) = hint {
            if h.plies == plies && h.v_double_take.is_finite() {
                return Ok(h.should_take);
            }
        }

        let taken = cube.after_take(board.turn);
        let (w, _) = self.eval_post_cube_entry(
            board,
            &[taken],
            plies,
            true,
            true,
            self.config.level1_filter,
            None,
            scratch,
        )?;
        let v_dt = 2.0 * w[0];
        Ok(v_dt <= 1.0)
    }
}

/// Helper enum for `eval_candidates_deep_parallel`.
enum CandPlanState {
    Immediate(f64, f64),
    Planned {
        plan: Box<L1Plan>,
        closure: Option<CubeClosure>,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use puretd_nn::{Activation, OutputMode};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn engine_is_send_and_sync() {
        assert_send_sync::<Engine>();
    }

    fn make_synthetic_prob5_model(seed: u64) -> Arc<Model> {
        let mut s = seed;
        let mut next_f32 = || -> f32 {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 0.2
        };
        let hidden = vec![64usize, 32usize];
        let dims = [196usize, 64, 32, 5];
        let mut weights = Vec::new();
        let mut biases = Vec::new();
        for pair in dims.windows(2) {
            weights.push((0..pair[1] * pair[0]).map(|_| next_f32()).collect());
            biases.push((0..pair[1]).map(|_| next_f32()).collect());
        }
        Arc::new(
            Model::from_parts(
                "perspective196",
                196,
                Activation::Relu,
                OutputMode::Prob5,
                hidden,
                &weights,
                &biases,
            )
            .unwrap(),
        )
    }

    #[test]
    fn jan_leaf_cache_keeps_colliding_boards_and_cube_contexts_separate() {
        use crate::CubeOwner;
        let model = make_synthetic_prob5_model(31);
        let mut expand = ExpandScratch::new();
        expand21_with_dedup(&BoardState::initial(), &mut expand, true);
        let mut eval = EvalScratch::new(&model);
        let mut bo = BearoffScratch::new();
        let mut scratch = LeafScratch::new();
        let branches = [CubeOwner::Centered, CubeOwner::White, CubeOwner::Black].map(|owner| {
            JanBranch::from_cube(
                CubeState {
                    owner,
                    value: if owner == CubeOwner::Centered { 1 } else { 2 },
                    jacoby: true,
                },
                puretd_sys::WHITE,
            )
        });
        let config = SearchConfig::default_for_mode(EngineMode::Prob5Jan);
        let mut run = |cache: Option<&Prob5Table>, fold| {
            leaf_jan_batch_cached(
                &model,
                &expand.unique_boards,
                &expand.feats196,
                &branches,
                fold,
                true,
                None,
                &config,
                &mut eval,
                &mut bo,
                &mut scratch,
                cache.map(|table| (table, expand.unique_keys.as_slice())),
            );
            scratch.jan_leaves.clone()
        };

        // Force every key into one bucket. The marker must be used for
        // exactly one row. Other rows must scatter back in their old order.
        let table = Prob5Table::new(1);
        let marker = [0.75, 0.125, 0.0, 0.25, 0.0];
        let key = expand.unique_keys[1];
        table.insert(key, marker);
        for fold in [false, true] {
            let expected = run(None, fold);
            let actual = run(Some(&table), fold);
            assert_eq!(actual.len(), expected.len());
            for (i, (a, e)) in actual.iter().zip(&expected).enumerate() {
                if i == 1 {
                    assert_eq!(a.p, marker.map(f64::from));
                    assert_ne!(a.p, e.p);
                    assert_ne!(a.v[1], a.v[2]);
                } else {
                    assert_eq!(a.p, e.p);
                    assert_eq!(a.v.map(f64::to_bits), e.v.map(f64::to_bits));
                    assert_eq!(a.sec.to_bits(), e.sec.to_bits());
                }
            }
        }
        assert_eq!(table.get(&key), Some(marker));
    }

    fn assert_valid_prob5(p: [f64; 5]) {
        for (i, &v) in p.iter().enumerate() {
            assert!(
                v.is_finite() && (0.0..=1.0).contains(&v),
                "prob5[{i}]={v} out of [0, 1]"
            );
        }
        assert!(p[1] <= p[0] + 1e-12, "p_wg ({}) > p_w ({})", p[1], p[0]);
        assert!(p[2] <= p[1] + 1e-12, "p_wbg ({}) > p_wg ({})", p[2], p[1]);
        assert!(
            p[3] <= (1.0 - p[0]) + 1e-12,
            "p_lg ({}) > 1 - p_w ({})",
            p[3],
            1.0 - p[0]
        );
        assert!(p[4] <= p[3] + 1e-12, "p_lbg ({}) > p_lg ({})", p[4], p[3]);
    }

    #[test]
    fn value_2ply_prob5_bounds_equity_consistency_and_determinism() {
        let model = make_synthetic_prob5_model(20261206);
        let mut cfg = SearchConfig::default_for_mode(EngineMode::Prob5);
        cfg.board_sanity = true;
        cfg.level1_filter = MoveFilter::analysis_2ply_l1();
        cfg.threads = 1;

        let engine_1t = Engine::from_model(Arc::clone(&model), EngineMode::Prob5)
            .unwrap()
            .with_config(cfg)
            .unwrap();

        let mut cfg_mt = cfg;
        cfg_mt.threads = 4;
        let engine_4t = Engine::from_model(Arc::clone(&model), EngineMode::Prob5)
            .unwrap()
            .with_config(cfg_mt)
            .unwrap();

        let mut scratch_1t = engine_1t.new_scratch();
        let mut scratch_4t = engine_4t.new_scratch();

        // Opening position: check bounds, equity consistency against eval_post_cube(..., 2),
        // and 0-ULP determinism between 1t and 4t.
        let board = BoardState::initial();
        let p2_1t = engine_1t.value_2ply_prob5(&board, &mut scratch_1t).unwrap();
        let p2_4t = engine_4t.value_2ply_prob5(&board, &mut scratch_4t).unwrap();
        assert_valid_prob5(p2_1t);
        for c in 0..5 {
            assert_eq!(
                p2_1t[c].to_bits(),
                p2_4t[c].to_bits(),
                "1t vs 4t 0-ULP mismatch at channel {c}"
            );
        }

        let eq_from_p5 = bgc_jan_cubeless_equity(&p2_1t);
        let eq_scalar = engine_1t
            .eval_post_cube(&board, None, 2, &mut scratch_1t)
            .unwrap();
        assert!(
            (eq_from_p5 - eq_scalar).abs() < 1e-5,
            "prob5 2-ply equity {eq_from_p5} diverged from scalar 2-ply {eq_scalar}"
        );

        // Also verify 1-ply consistency.
        let p1 = engine_1t.value_1ply_prob5(&board, &mut scratch_1t).unwrap();
        assert_valid_prob5(p1);
        let eq1_p5 = bgc_jan_cubeless_equity(&p1);
        let eq1_scalar = engine_1t
            .eval_post_cube(&board, None, 1, &mut scratch_1t)
            .unwrap();
        assert!(
            (eq1_p5 - eq1_scalar).abs() < 1e-5,
            "prob5 1-ply equity {eq1_p5} diverged from scalar 1-ply {eq1_scalar}"
        );

        // Terminal position (WHITE won gammon, BLACK on roll).
        let mut term = BoardState::default();
        term.off[0] = 15;
        term.points[6] = -15;
        term.turn = 1; // BLACK (loser) on roll
        let p_term = engine_1t.value_2ply_prob5(&term, &mut scratch_1t).unwrap();
        assert_eq!(p_term, [0.0, 0.0, 0.0, 1.0, 0.0]);
        assert!((bgc_jan_cubeless_equity(&p_term) - (-2.0)).abs() < 1e-12);
    }
}
