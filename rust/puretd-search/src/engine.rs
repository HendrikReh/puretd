//! 0-ply and 1-ply expectimax search engine (`W` post-cube and `V` pre-cube) across all
//! 5 money/DMP modes (`Prob`, `Equity`, `Cubeful`, `Prob5`, `Prob5Jan`).

use std::path::Path;
use std::sync::Arc;

use puretd_nn::{flip_prob5_f64, CubeContext, CubePerspective, EngineKind, EvalScratch, Model};
use puretd_sys::{
    bgc_jan_cubeless_equity, bgc_jan_equity, encode_state, BoardState, NUM_FEATURES_196,
};

use crate::bearoff_api::{BearoffLookup, BearoffScratch, BearoffTier};
use crate::expand::{
    expand21_with_dedup, expand_roll_root, ExpandScratch, DICE_MULTIPLICITIES, DICE_WEIGHTS,
};
use crate::leaves::{
    clamp_cubeful_leaf, eval_prob5_net_single, flip_scalar, jan_pick_better_opp, jan_terminal_leaf,
    leaf_jan_batch, leaf_post_cube_single, leaf_pre_cube_single, leaf_scalar_batch,
    terminal_mover_value, terminal_opp_value, JanBranch, LeafScratch,
};
use crate::types::{
    fold_money_cube, persp_to_c, CubeEval, CubeState, EngineMode, ScoredMove, SearchConfig,
    SearchError,
};

/// Reusable per-thread scratch memory for [`Engine`] (zero heap allocations after warm-up).
pub struct SearchScratch {
    pub eval: EvalScratch,
    pub expand: ExpandScratch,
    pub root_expand: ExpandScratch,
    pub bearoff: BearoffScratch,
    pub leaves: LeafScratch,
    root_scores: Vec<f64>,
    root_sort_key: Vec<f64>,
    root_sec: Vec<f64>,
    root_exact: Vec<bool>,
    root_term: Vec<bool>,
    root_keep: Vec<bool>,
    root_group: Vec<u8>,
    filter_order: Vec<usize>,
}

impl SearchScratch {
    /// Allocate scratch sized for `model`.
    pub fn new(model: &Model) -> Self {
        Self {
            eval: EvalScratch::new(model),
            expand: ExpandScratch::new(),
            root_expand: ExpandScratch::new(),
            bearoff: BearoffScratch::new(),
            leaves: LeafScratch::new(),
            root_scores: Vec::with_capacity(256),
            root_sort_key: Vec::with_capacity(256),
            root_sec: Vec::with_capacity(256),
            root_exact: Vec::with_capacity(256),
            root_term: Vec::with_capacity(256),
            root_keep: Vec::with_capacity(256),
            root_group: Vec::with_capacity(256),
            filter_order: Vec::with_capacity(256),
        }
    }
}

/// Thread-safe (`Send + Sync`) PureTD search engine.
///
/// Immutable configuration and shared `Arc<Model>` / `Option<Arc<dyn BearoffLookup>>` allow
/// concurrent evaluation from multiple threads, each owning its own [`SearchScratch`].
pub struct Engine {
    model: Arc<Model>,
    mode: EngineMode,
    bearoff: Option<Arc<dyn BearoffLookup>>,
    config: SearchConfig,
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

    /// Construct an engine from a loaded [`Model`] and explicit [`EngineMode`].
    pub fn from_model(model: Arc<Model>, mode: EngineMode) -> Result<Self, SearchError> {
        if !mode.is_compatible_with(model.kind()) {
            return Err(SearchError::IncompatibleModel(format!(
                "engine mode {mode:?} is incompatible with model kind {:?}",
                model.kind()
            )));
        }
        let config = SearchConfig::default_for_mode(mode);
        Ok(Self {
            model,
            mode,
            bearoff: None,
            config,
        })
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

    /// Apply a custom [`SearchConfig`] (builder pattern).
    pub fn with_config(mut self, config: SearchConfig) -> Result<Self, SearchError> {
        config.validate(self.mode)?;
        self.config = config;
        Ok(self)
    }

    /// Update the engine's [`SearchConfig`].
    pub fn set_config(&mut self, config: SearchConfig) -> Result<(), SearchError> {
        config.validate(self.mode)?;
        self.config = config;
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
    fn bearoff_ref(&self) -> Option<&dyn BearoffLookup> {
        self.bearoff.as_deref()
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

    // ── Core W (post-cube) and V (pre-cube) recursion ────────────────

    /// Post-cube evaluation `W(board, cube, plies)` from `board.turn`'s view (at `plies` 0 or 1).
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
        if plies > 1 {
            return Err(SearchError::UnsupportedDepth(plies));
        }
        let cube = self.require_cube(cube)?;
        let cubes_buf;
        let cubes: &[CubeState] = match cube {
            Some(c) => {
                cubes_buf = [c];
                &cubes_buf
            }
            None => &[],
        };
        let (vals, _) = self.eval_post_cube_multi(board, cubes, plies, true, dedup, scratch)?;
        Ok(vals[0])
    }

    /// Pre-cube evaluation `V(board, cube, plies)` from `board.turn`'s view (at `plies` 0 or 1).
    ///
    /// Value BEFORE the mover's cube decision at `board` (folds the mover's double/no-double
    /// option with `THEIRS` context closure when `can_offer` holds).
    pub fn eval_pre_cube(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        plies: u8,
        scratch: &mut SearchScratch,
    ) -> Result<f64, SearchError> {
        if plies > 1 {
            return Err(SearchError::UnsupportedDepth(plies));
        }
        let cube = self.require_cube(cube)?;
        let (v, _) = self.eval_pre_cube_internal(board, cube, plies, true, true, scratch)?;
        Ok(v)
    }

    /// Internal `V(board, cube, plies)` returning `(value, sec)` from `board.turn`'s view.
    fn eval_pre_cube_internal(
        &self,
        board: &BoardState,
        cube: Option<CubeState>,
        plies: u8,
        short_circuit_bearoff: bool,
        dedup: bool,
        scratch: &mut SearchScratch,
    ) -> Result<(f64, f64), SearchError> {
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

        // Bearoff short-circuit for exact gammon-free tiers at d >= 1.
        if short_circuit_bearoff {
            if let Some(bo) = self.bearoff_ref() {
                match self.mode {
                    EngineMode::Cubeful => {
                        let c = cube.expect("Cubeful requires cube");
                        if bo.exact_tier(board, self.config.bearoff_hazard) != BearoffTier::None {
                            let persp = c.persp_for(board.turn);
                            let v = bo
                                .race_equity(
                                    board,
                                    persp,
                                    true,
                                    self.config.bearoff_hazard,
                                    &mut scratch.bearoff,
                                )
                                .expect("exact tier must yield race_equity");
                            return Ok((v, 0.0));
                        }
                    }
                    EngineMode::Prob5Jan => {
                        let c = cube.expect("Prob5Jan requires cube");
                        let tier = bo.exact_tier(board, self.config.bearoff_hazard);
                        if tier != BearoffTier::None {
                            let persp = c.persp_for(board.turn);
                            let v = bo
                                .race_equity(
                                    board,
                                    persp,
                                    self.config.cube_fold,
                                    self.config.bearoff_hazard,
                                    &mut scratch.bearoff,
                                )
                                .expect("exact tier must yield race_equity");
                            let p0 = match tier {
                                BearoffTier::TwoSided => bo.ts_win_prob(board).unwrap_or(0.5),
                                BearoffTier::Hazard => bo.exact_probs5(board).map_or(0.5, |p| p[0]),
                                BearoffTier::None => unreachable!(),
                            };
                            return Ok((v, 2.0 * p0 - 1.0));
                        }
                    }
                    EngineMode::Prob5
                        if self.config.prob5_bearoff
                            && bo.exact_tier(board, false) == BearoffTier::TwoSided =>
                    {
                        if let Some(p0) = bo.ts_win_prob(board) {
                            return Ok((2.0 * p0 - 1.0, 0.0));
                        }
                    }
                    _ => {}
                }
            }
        }

        match self.mode {
            EngineMode::Prob | EngineMode::Equity | EngineMode::Prob5 => {
                let (w, sec) = self.eval_post_cube_multi(
                    board,
                    &[],
                    plies,
                    short_circuit_bearoff,
                    dedup,
                    scratch,
                )?;
                Ok((w[0], sec))
            }
            EngineMode::Cubeful => {
                let c = cube.expect("Cubeful requires cube");
                if c.can_offer(board.turn) {
                    let cubes = [c, c.after_take(board.turn)];
                    let (w, _) = self.eval_post_cube_multi(
                        board,
                        &cubes,
                        plies,
                        short_circuit_bearoff,
                        dedup,
                        scratch,
                    )?;
                    let v_nd = w[0];
                    let v_dt = 2.0 * w[1];
                    let folded =
                        fold_money_cube(v_nd, v_dt, c.persp_for(board.turn), c.jacoby, true);
                    Ok((folded, 0.0))
                } else {
                    let cubes = [c];
                    let (w, _) = self.eval_post_cube_multi(
                        board,
                        &cubes,
                        plies,
                        short_circuit_bearoff,
                        dedup,
                        scratch,
                    )?;
                    Ok((w[0], 0.0))
                }
            }
            EngineMode::Prob5Jan => {
                let c = cube.expect("Prob5Jan requires cube");
                if self.config.cube_fold && c.can_offer(board.turn) {
                    let cubes = [c, c.after_take(board.turn)];
                    let (w, sec) = self.eval_post_cube_multi(
                        board,
                        &cubes,
                        plies,
                        short_circuit_bearoff,
                        dedup,
                        scratch,
                    )?;
                    let v_nd = w[0];
                    let v_dt = 2.0 * w[1];
                    let folded =
                        fold_money_cube(v_nd, v_dt, c.persp_for(board.turn), c.jacoby, false);
                    Ok((folded, sec))
                } else {
                    let cubes = [c];
                    let (w, sec) = self.eval_post_cube_multi(
                        board,
                        &cubes,
                        plies,
                        short_circuit_bearoff,
                        dedup,
                        scratch,
                    )?;
                    Ok((w[0], sec))
                }
            }
        }
    }

    /// Internal post-cube `W(board, cubes, plies)` evaluating 1 or 2 cube contexts simultaneously
    /// from one `expand21` and one batched NN pass.
    ///
    /// Returns `([w_0, w_1], sec_0)` from `board.turn`'s view (`w_1 = 0.0` when `cubes.len() <= 1`).
    fn eval_post_cube_multi(
        &self,
        board: &BoardState,
        cubes: &[CubeState],
        plies: u8,
        short_circuit_bearoff: bool,
        dedup: bool,
        scratch: &mut SearchScratch,
    ) -> Result<([f64; 2], f64), SearchError> {
        if plies == 0 {
            return self.eval_post_cube_0ply_multi(board, cubes, short_circuit_bearoff, scratch);
        }
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        // Bearoff short-circuit at d = 1 (gammon-free exact tiers only; gammon-possible expands).
        if short_circuit_bearoff {
            if let Some(bo) = self.bearoff_ref() {
                match self.mode {
                    EngineMode::Cubeful | EngineMode::Prob5Jan => {
                        let c0 = cubes[0];
                        let tier = bo.exact_tier(board, self.config.bearoff_hazard);
                        if tier != BearoffTier::None {
                            let persp0 = c0.persp_for(board.turn);
                            let mut out = [0.0; 2];
                            if cubes.len() == 2 {
                                let (nd, dt) = bo
                                    .race_cube_values(
                                        board,
                                        persp0,
                                        self.config.bearoff_hazard,
                                        &mut scratch.bearoff,
                                    )
                                    .expect("exact tier must yield race_cube_values");
                                out[0] = nd;
                                out[1] = dt * 0.5;
                            } else {
                                out[0] = bo
                                    .race_equity(
                                        board,
                                        persp0,
                                        false,
                                        self.config.bearoff_hazard,
                                        &mut scratch.bearoff,
                                    )
                                    .expect("exact tier must yield race_equity");
                            }
                            let sec = if self.mode == EngineMode::Prob5Jan {
                                let p0 = match tier {
                                    BearoffTier::TwoSided => bo.ts_win_prob(board).unwrap_or(0.5),
                                    BearoffTier::Hazard => {
                                        bo.exact_probs5(board).map_or(0.5, |p| p[0])
                                    }
                                    BearoffTier::None => unreachable!(),
                                };
                                2.0 * p0 - 1.0
                            } else {
                                0.0
                            };
                            return Ok((out, sec));
                        }
                    }
                    EngineMode::Prob5
                        if self.config.prob5_bearoff
                            && bo.exact_tier(board, false) == BearoffTier::TwoSided =>
                    {
                        if let Some(p0) = bo.ts_win_prob(board) {
                            return Ok(([2.0 * p0 - 1.0, 0.0], 0.0));
                        }
                    }
                    _ => {}
                }
            }
        }

        // Expand all 21 rolls with cross-roll dedup (terminals checked before encoding).
        expand21_with_dedup(board, &mut scratch.expand, dedup);

        if self.mode == EngineMode::Prob5Jan {
            let nb = cubes.len();
            let leaf_player = 1 - board.turn;
            let mut branches = [JanBranch::from_cube(cubes[0], leaf_player); 2];
            if nb == 2 {
                branches[1] = JanBranch::from_cube(cubes[1], leaf_player);
            }
            leaf_jan_batch(
                &self.model,
                &scratch.expand.unique_boards,
                &scratch.expand.feats196,
                &branches[..nb],
                self.config.cube_fold,
                self.config.cube_fold,
                self.bearoff_ref(),
                &self.config,
                &mut scratch.eval,
                &mut scratch.bearoff,
                &mut scratch.leaves,
            );

            let mut acc = [0.0f64; 2];
            let mut pacc = [0.0f64; 5];
            for (k, &w) in DICE_MULTIPLICITIES.iter().enumerate() {
                let replies = scratch.expand.roll_replies(k);
                for b in 0..nb {
                    let mut best = crate::leaves::JanLeaf::default();
                    let mut bv = 0.0f32;
                    let mut bs = 0.0f32;
                    let mut have = false;
                    for &rep in replies {
                        let lf = if rep.is_terminal() {
                            jan_terminal_leaf(&branches[..nb], rep.terminal_gr as i32)
                        } else {
                            scratch.leaves.jan_leaves[rep.unique_idx as usize]
                        };
                        if jan_pick_better_opp(lf.v[b], lf.sec, have, &mut bv, &mut bs) {
                            best = lf;
                            have = true;
                        }
                    }
                    acc[b] += w * best.v[b];
                    if b == 0 {
                        for c in 0..5 {
                            pacc[c] += w * best.p[c];
                        }
                    }
                }
            }

            let mut out = [0.0f64; 2];
            for b in 0..nb {
                out[b] = -acc[b] / 36.0;
            }
            let mut p = [0.0f64; 5];
            for c in 0..5 {
                p[c] = pacc[c] / 36.0;
            }
            let rp = flip_prob5_f64(p);
            let sec = bgc_jan_cubeless_equity(&rp);
            return Ok((out, sec));
        }

        // Prob, Equity, Prob5, Cubeful
        let n_ctx = if self.mode == EngineMode::Cubeful {
            cubes.len()
        } else {
            1
        };
        let route_bearoff = match self.mode {
            EngineMode::Cubeful => self
                .bearoff_ref()
                .is_some_and(|bo| bo.may_reach(board, 1, self.config.bearoff_hazard)),
            EngineMode::Prob5 => self.config.prob5_bearoff && self.bearoff_ref().is_some(),
            _ => false,
        };

        leaf_scalar_batch(
            &self.model,
            self.mode,
            &scratch.expand.unique_boards,
            &scratch.expand.feats196,
            cubes,
            true,
            self.bearoff_ref(),
            route_bearoff,
            &self.config,
            &mut scratch.eval,
            &mut scratch.bearoff,
            &mut scratch.leaves,
        );

        let mut out = [0.0f64; 2];
        let grouped_pass = self.mode == EngineMode::Prob5;
        for c_idx in 0..n_ctx {
            let gc = if self.mode == EngineMode::Cubeful {
                cubes[c_idx].gammons_count()
            } else {
                true
            };
            let mut mins = [0.0f64; 21];
            for (k, slot) in mins.iter_mut().enumerate() {
                let mut m = f64::INFINITY;
                for &rep in scratch.expand.roll_replies(k) {
                    let val = if rep.is_terminal() {
                        terminal_opp_value(self.mode, rep.terminal_gr as i32, gc)
                    } else {
                        scratch.leaves.vals[rep.unique_idx as usize * n_ctx + c_idx]
                    };
                    if val < m {
                        m = val;
                    }
                }
                *slot = m;
            }

            let mut sum = 0.0f64;
            if grouped_pass {
                // ProbAgent / puretd.c:787-795: grouped forced-pass rolls first, then non-pass rolls.
                if let Some(pass_idx) = scratch.expand.forced_pass_unique_idx {
                    let pass_val = scratch.leaves.vals[pass_idx as usize * n_ctx + c_idx];
                    sum += scratch.expand.forced_pass_weight * flip_scalar(self.mode, pass_val);
                }
                for k in 0..21 {
                    if !scratch.expand.roll_is_pass[k] {
                        sum += DICE_WEIGHTS[k] * flip_scalar(self.mode, mins[k]);
                    }
                }
            } else {
                for k in 0..21 {
                    sum += DICE_WEIGHTS[k] * flip_scalar(self.mode, mins[k]);
                }
            }
            out[c_idx] = sum;
        }
        Ok((out, 0.0))
    }

    fn eval_post_cube_0ply_multi(
        &self,
        board: &BoardState,
        cubes: &[CubeState],
        short_circuit_bearoff: bool,
        scratch: &mut SearchScratch,
    ) -> Result<([f64; 2], f64), SearchError> {
        let mut out = [0.0f64; 2];
        if !self.mode.is_cubeful() || cubes.len() == 1 {
            let cube = cubes.first().copied();
            out[0] = leaf_post_cube_single(
                &self.model,
                self.mode,
                board,
                cube,
                if short_circuit_bearoff {
                    self.bearoff_ref()
                } else {
                    None
                },
                &self.config,
                &mut scratch.eval,
                &mut scratch.bearoff,
            );
            return Ok((out, 0.0));
        }

        // 2-context post-cube 0-ply (used by analyze_cube for Cubeful and Prob5Jan).
        let c0 = cubes[0];
        let c1 = cubes[1];
        let p0 = c0.persp_for(board.turn);
        let p1 = c1.persp_for(board.turn);

        if board.is_game_over() {
            out[0] = leaf_post_cube_single(
                &self.model,
                self.mode,
                board,
                Some(c0),
                None,
                &self.config,
                &mut scratch.eval,
                &mut scratch.bearoff,
            );
            out[1] = leaf_post_cube_single(
                &self.model,
                self.mode,
                board,
                Some(c1),
                None,
                &self.config,
                &mut scratch.eval,
                &mut scratch.bearoff,
            );
            return Ok((out, 0.0));
        }

        match self.mode {
            EngineMode::Cubeful => {
                if short_circuit_bearoff {
                    if let Some(bo) = self.bearoff_ref() {
                        if bo.exact_tier(board, self.config.bearoff_hazard) != BearoffTier::None {
                            let (nd, dt) = bo
                                .race_cube_values(
                                    board,
                                    p0,
                                    self.config.bearoff_hazard,
                                    &mut scratch.bearoff,
                                )
                                .expect("exact tier must yield race_cube_values");
                            return Ok(([nd, dt * 0.5], 0.0));
                        }
                    }
                }
                let mut feat = [0.0f32; NUM_FEATURES_196];
                encode_state(board, &mut feat);
                let ctxs = [CubeContext::new(p0, false), CubeContext::new(p1, false)];
                let mut raw = [0.0f32; 2];
                self.model
                    .forward_cubeful_contexts(&feat, &ctxs, &mut raw, &mut scratch.eval);
                out[0] = if self.config.clamp_cubeful_leaves {
                    clamp_cubeful_leaf(raw[0] as f64, &feat, c0.gammons_count())
                } else {
                    raw[0] as f64
                };
                out[1] = if self.config.clamp_cubeful_leaves {
                    clamp_cubeful_leaf(raw[1] as f64, &feat, c1.gammons_count())
                } else {
                    raw[1] as f64
                };
                Ok((out, 0.0))
            }
            EngineMode::Prob5Jan => {
                let mut probs_opt = None;
                if short_circuit_bearoff {
                    if let Some(bo) = self.bearoff_ref() {
                        if bo.exact_tier(board, self.config.bearoff_hazard) != BearoffTier::None {
                            let (nd, dt) = bo
                                .race_cube_values(
                                    board,
                                    p0,
                                    self.config.bearoff_hazard,
                                    &mut scratch.bearoff,
                                )
                                .expect("exact tier must yield race_cube_values");
                            return Ok(([nd, dt * 0.5], 0.0));
                        }
                        if let Some(ep) = bo.exact_probs5(board) {
                            probs_opt = Some(ep);
                        }
                    }
                }
                let p = match probs_opt {
                    Some(ep) => ep,
                    None => {
                        let (clamped, _) = eval_prob5_net_single(
                            &self.model,
                            board,
                            self.config.board_sanity,
                            &mut scratch.eval,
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
                out[0] = bgc_jan_equity(&p, persp_to_c(p0), self.config.janowski_x, c0.jacoby);
                out[1] = bgc_jan_equity(&p, persp_to_c(p1), self.config.janowski_x, c1.jacoby);
                Ok((out, bgc_jan_cubeless_equity(&p)))
            }
            _ => unreachable!(),
        }
    }

    // ── Public evaluation & decision APIs ────────────────────────────

    /// 0-ply static evaluation from `board.turn`'s view (matching `bgc_value`).
    ///
    /// - `Cubeful`: evaluates the net with `(cube.persp_for(board.turn), is_cube_action)`.
    /// - `Prob5Jan`: returns post-cube unfolded `W(board, cube, 0)` (with bearoff routing if attached).
    /// - `Prob`, `Equity`, `Prob5`: evaluates the net (or bearoff if `prob5_bearoff`).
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
                encode_state(board, &mut feat);
                let ctx = [CubeContext::new(c.persp_for(board.turn), is_cube_action)];
                let mut out = [0.0f32; 1];
                self.model
                    .forward_cubeful_contexts(&feat, &ctx, &mut out, &mut scratch.eval);
                let v = out[0] as f64;
                if self.config.clamp_cubeful_leaves {
                    Ok(clamp_cubeful_leaf(v, &feat, c.gammons_count()))
                } else {
                    Ok(v)
                }
            }
            EngineMode::Prob5Jan => {
                // bgc_i_jan_value returns unfolded nd at 0-ply (with bearoff routing).
                self.eval_post_cube(board, cube, 0, scratch)
            }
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

    /// 0-ply `prob5` probabilities and cubeless equity (matching `bgc_value_prob5`).
    ///
    /// Valid for `Prob5` and `Prob5Jan` modes; applies `config.board_sanity` + nested clamps + `equity5`.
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

    /// 1-ply position evaluation from `board.turn`'s view (matching `bgc_value_1ply`).
    ///
    /// - `Prob`, `Equity`, `Prob5`: 1-ply expectimax `W(board, 1)`.
    /// - `Cubeful`: post-cube 1-ply expectimax `W(board, cube, 1)` expanding `board` and routing leaves.
    /// - `Prob5Jan`: pre-cube folded 1-ply expectimax `V(board, cube, 1)` expanding `board` and routing leaves.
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
                let (w, _) = self.eval_post_cube_multi(board, &[], 1, false, true, scratch)?;
                Ok(w[0])
            }
            EngineMode::Cubeful => {
                let c = cube.expect("Cubeful requires cube");
                let (w, _) = self.eval_post_cube_multi(board, &[c], 1, false, true, scratch)?;
                Ok(w[0])
            }
            EngineMode::Prob5Jan => {
                let (v, _) = self.eval_pre_cube_internal(board, cube, 1, false, true, scratch)?;
                Ok(v)
            }
        }
    }

    /// Analyze all legal checker plays for `(d1, d2)` at `plies` (`0` or `1`), returning
    /// moves sorted best-first (empty `Vec` on a forced pass).
    pub fn analyze_moves(
        &self,
        board: &BoardState,
        dice: (i32, i32),
        cube: Option<CubeState>,
        plies: u8,
        scratch: &mut SearchScratch,
    ) -> Result<Vec<ScoredMove>, SearchError> {
        let (d1, d2) = dice;
        if !(1..=6).contains(&d1) || !(1..=6).contains(&d2) {
            return Err(SearchError::InvalidArguments(format!(
                "invalid dice ({d1}, {d2}); expected 1..=6"
            )));
        }
        if plies > 1 {
            return Err(SearchError::UnsupportedDepth(plies));
        }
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

        let need_0ply =
            plies == 0 || self.mode == EngineMode::Prob5Jan || !self.config.root_filter.is_all();

        let gc_root = cube.is_none_or(|c| c.gammons_count());

        // ── Step 1: 0-ply scoring (always for plies==0, Prob5Jan, or when root_filter is active)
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
                    true, // exact_fold is always true at 0-ply root screening (janowski_agent.py:199)
                    self.bearoff_ref(),
                    &self.config,
                    &mut scratch.eval,
                    &mut scratch.bearoff,
                    &mut scratch.leaves,
                );
                for i in 0..n {
                    let rep = scratch.root_expand.replies[i];
                    let lf = if rep.is_terminal() {
                        jan_terminal_leaf(&br, rep.terminal_gr as i32)
                    } else {
                        scratch.leaves.jan_leaves[rep.unique_idx as usize]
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
                    EngineMode::Prob5 => self.config.prob5_bearoff && self.bearoff_ref().is_some(),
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
                    &mut scratch.leaves,
                );
                for i in 0..n {
                    let rep = scratch.root_expand.replies[i];
                    let opp_v = if rep.is_terminal() {
                        scratch.root_exact[i] = true;
                        terminal_opp_value(self.mode, rep.terminal_gr as i32, gc_root)
                    } else {
                        let u = rep.unique_idx as usize;
                        scratch.root_exact[i] = scratch.leaves.is_exact[u];
                        scratch.leaves.vals[u]
                    };
                    scratch.root_scores[i] = flip_scalar(self.mode, opp_v);
                    // Preserve exact opponent-view ordering even when `1.0 - opp_v` rounds near 1.0.
                    scratch.root_sort_key[i] = -opp_v;
                }
            }
        }

        // ── Step 2: 1-ply expansion of kept candidates ───────────────
        let mut route_groups_active = false;
        if plies == 1 {
            // Apply root filter if configured.
            let mut skip_1ply = false;
            if !self.config.root_filter.is_all() {
                if self.config.parity_select1_root && n > 1 {
                    // Exact reproduction of puretd.c:1106-1122 (select1_root).
                    let mut best0 = f64::NEG_INFINITY;
                    for &s in &scratch.root_scores[..n] {
                        if s > best0 {
                            best0 = s;
                        }
                    }
                    let thresh = self.config.root_filter.thresh as f64;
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
                        skip_1ply = true;
                    }
                } else if !self.config.parity_select1_root {
                    let _ = self.config.root_filter.apply(
                        &scratch.root_scores[..n],
                        &scratch.root_term[..n],
                        &mut scratch.filter_order,
                        &mut scratch.root_keep[..n],
                    );
                }
            }

            // Prob5Jan parity shortcut: puretd_janowski.c:834 skips 1-ply expansion when n == 1.
            if self.mode == EngineMode::Prob5Jan && self.config.parity_select1_root && n == 1 {
                skip_1ply = true;
            }

            if !skip_1ply {
                let cubeful_route = self.mode == EngineMode::Cubeful
                    && self
                        .bearoff_ref()
                        .is_some_and(|bo| bo.may_reach(board, 2, self.config.bearoff_hazard));
                route_groups_active = cubeful_route;

                for i in 0..n {
                    if !scratch.root_keep[i] {
                        if self.config.parity_select1_root {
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
                        scratch.root_group[i] = 0;
                        continue;
                    }

                    let rs = scratch.root_expand.plays[i].resulting_state;

                    // Prob5Jan exact-tier candidates keep their 0-ply (score, sec).
                    if self.mode == EngineMode::Prob5Jan && scratch.root_exact[i] {
                        continue;
                    }

                    // Cubeful bearoff group-0 / exact-tier handling (puretd.c:1069-1079).
                    if cubeful_route {
                        let bo = self.bearoff_ref().unwrap();
                        let c = cube.expect("Cubeful requires cube");
                        if bo.exact_tier(&rs, self.config.bearoff_hazard) != BearoffTier::None {
                            let opp_persp = c.persp_for(1 - board.turn);
                            let opp_v = bo
                                .race_equity(
                                    &rs,
                                    opp_persp,
                                    true,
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

                    // Evaluate V(rs, cube, 1) from opponent's view and flip to mover's view.
                    let (opp_v, opp_sec) =
                        self.eval_pre_cube_internal(&rs, cube, 1, true, true, scratch)?;
                    let mover_v = flip_scalar(self.mode, opp_v);
                    scratch.root_scores[i] = mover_v;
                    scratch.root_sort_key[i] = if self.mode == EngineMode::Prob {
                        -opp_v
                    } else {
                        mover_v
                    };
                    if self.mode == EngineMode::Prob5Jan {
                        scratch.root_sec[i] = -opp_sec;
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
            // Evaluated moves always precede pruned moves.
            b.evaluated.cmp(&a.evaluated).then_with(|| {
                if mode == EngineMode::Prob5Jan {
                    // Exact match to puretd_janowski.c:720-726 (`pick_better` in f32).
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

    /// Best legal checker play for `(d1, d2)` at `plies` (`0` or `1`), or `Ok(None)` on a forced pass.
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

    /// Full money-game cube analysis at `plies` (`0` or `1`): computes
    /// `(v_no_double, v_double_take_raw) = W(board, {cube, after_take(cube)}, plies)` in one pass
    /// and applies [`crate::types::money_cube_decision`].
    pub fn analyze_cube(
        &self,
        board: &BoardState,
        cube: CubeState,
        plies: u8,
        scratch: &mut SearchScratch,
    ) -> Result<CubeEval, SearchError> {
        if !self.mode.is_cubeful() {
            return Err(SearchError::IncompatibleModel(format!(
                "analyze_cube requires Cubeful or Prob5Jan mode, got {:?}",
                self.mode
            )));
        }
        if plies > 1 {
            return Err(SearchError::UnsupportedDepth(plies));
        }
        cube.validate()?;
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        let persp = cube.persp_for(board.turn);
        if persp == CubePerspective::Theirs {
            let (w, _) = self.eval_post_cube_multi(board, &[cube], plies, true, true, scratch)?;
            return Ok(CubeEval::from_money_values(
                plies,
                w[0],
                f64::NAN,
                persp,
                cube.jacoby,
            ));
        }

        let cubes = [cube, cube.after_take(board.turn)];
        let (w, _) = self.eval_post_cube_multi(board, &cubes, plies, true, true, scratch)?;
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
    ///
    /// Returns `(should_double, CubeEval)`. For non-cubeful modes or when `!cube.can_offer(board.turn)`,
    /// returns `(false, CubeEval::cannot_double(plies))` without running evaluations.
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
        if plies > 1 {
            return Err(SearchError::UnsupportedDepth(plies));
        }
        cube.validate()?;
        if !cube.can_offer(board.turn) {
            return Ok((false, CubeEval::cannot_double(plies)));
        }
        let eval = self.analyze_cube(board, cube, plies, scratch)?;
        Ok((eval.should_double, eval))
    }

    /// Money-game take/pass response (matching `bgc_respond_to_double`).
    ///
    /// `board.turn` is the doubler (pre-roll). Returns `true` for take (`v_double_take <= 1.0`),
    /// `false` for pass. Uses `hint` when `hint.plies == plies && hint.v_double_take.is_finite()`
    /// (except on `Cubeful` with an exact bearoff table hit, where the table is always authoritative,
    /// matching `puretd.c:1419-1424`).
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
        if plies > 1 {
            return Err(SearchError::UnsupportedDepth(plies));
        }
        cube.validate()?;
        if board.is_game_over() {
            return Err(SearchError::TerminalPosition);
        }

        // BearoffTDAgent (`Cubeful` + bearoff): table is authoritative, hint unread (puretd.c:1419-1424).
        if self.mode == EngineMode::Cubeful {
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
        let (w, _) = self.eval_post_cube_multi(board, &[taken], plies, true, true, scratch)?;
        let v_dt = 2.0 * w[0];
        Ok(v_dt <= 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn engine_is_send_and_sync() {
        assert_send_sync::<Engine>();
    }
}
