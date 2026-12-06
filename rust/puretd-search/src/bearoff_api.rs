//! Shared zero-allocation bearoff lookup contract for `puretd-search`.
//!
//! Implemented by [`crate::bearoff::BearoffStore`] (pure-Rust reader over the
//! flat `"BGBO"` table file written by `bearoff.export_c_tables` /
//! `examples/build_bearoff.rs`) so hot bearoff lookups never allocate.

use puretd_nn::CubePerspective;
use puretd_sys::{BoardState, Play, MAX_PLAYS};

/// Exact bearoff tier of a position (matching `c_api/puretd_janowski.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BearoffTier {
    /// Not in an exact gammon-free tier (includes gammon-possible bearoffs).
    None,
    /// Two-sided exact expectimax table (`<= ts_max` checkers/side, gammon-free).
    TwoSided,
    /// Beyond `ts_max` checkers/side, gammon-free, solved by the conditional-hazard DP.
    Hazard,
}

/// Number of one-sided roll-to-clear distribution entries (`bearoff.R_MAX`).
pub const BO_R_MAX: usize = 24;

/// Size of the per-thread direct-mapped hazard-DP cache (`HC_SLOTS` in `puretd_janowski.c`).
pub const HAZ_CACHE_SLOTS: usize = 1024;

#[derive(Debug, Clone, Copy)]
pub struct HazCacheSlot {
    pub a: i32,
    pub b: i32,
    pub dp: [f64; 3],
}

impl Default for HazCacheSlot {
    fn default() -> Self {
        Self {
            a: -1,
            b: -1,
            dp: [0.0; 3],
        }
    }
}

/// Reusable per-thread scratch space for zero-allocation bearoff queries.
///
/// Heap-allocated once per worker thread (`Play[MAX_PLAYS]` is ~608 KB and must
/// never live on thread stacks).
pub struct BearoffScratch {
    /// Legal-play buffer for `ts_wnd` (post-cube two-sided bearoff evaluation).
    pub plays: Box<[Play]>,
    /// Direct-mapped per-thread cache of `(a, b) -> [dp_centered, dp_mine, dp_theirs]`.
    pub haz_cache: Box<[HazCacheSlot]>,
}

impl Default for BearoffScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl BearoffScratch {
    pub fn new() -> Self {
        Self {
            plays: vec![Play::default(); MAX_PLAYS].into_boxed_slice(),
            haz_cache: vec![HazCacheSlot::default(); HAZ_CACHE_SLOTS].into_boxed_slice(),
        }
    }

    pub fn clear_haz_cache(&mut self) {
        for slot in self.haz_cache.iter_mut() {
            slot.a = -1;
            slot.b = -1;
        }
    }
}

/// Thread-safe, read-only bearoff table lookup interface.
///
/// All implementations must guard terminal states (`board.is_game_over()`) or
/// require callers to check terminals before invoking bearoff lookups.
pub trait BearoffLookup: Send + Sync {
    /// Returns the exact gammon-free bearoff tier of `board`.
    /// When `hazard == false`, positions outside `TwoSided` return `BearoffTier::None`.
    fn exact_tier(&self, board: &BoardState, hazard: bool) -> BearoffTier;

    /// One-sided convolution 5-outcome probabilities `[p_w, p_wg, p_wbg, p_lg, p_lbg]`
    /// for any bearoff-class (contact-free, all checkers in home board) non-terminal position.
    fn exact_probs5(&self, board: &BoardState) -> Option<[f64; 5]>;

    /// Exact two-sided expectimax win probability `P(win)` for `TIER_TS` positions.
    fn ts_win_prob(&self, board: &BoardState) -> Option<f64>;

    /// Exact cubeful money race equity for `TIER_TS` (or `TIER_HAZ` when `hazard == true`).
    /// `fold == true` returns pre-cube `V` (with mover's cube window); `fold == false` returns
    /// post-cube `W` (no cube window at `board`).
    fn race_equity(
        &self,
        board: &BoardState,
        persp: CubePerspective,
        fold: bool,
        hazard: bool,
        scratch: &mut BearoffScratch,
    ) -> Option<f64>;

    /// Exact cubeful money race equity for all 3 cube perspectives
    /// `[Centered, Mine, Theirs]` in a single lookup (computing `ts_wnd` / `haz_cached`
    /// at most once instead of once per perspective).
    fn race_equities_all(
        &self,
        board: &BoardState,
        fold: bool,
        hazard: bool,
        scratch: &mut BearoffScratch,
    ) -> Option<[f64; 3]> {
        let c = self.race_equity(board, CubePerspective::Centered, fold, hazard, scratch)?;
        let m = self.race_equity(board, CubePerspective::Mine, fold, hazard, scratch)?;
        let t = self.race_equity(board, CubePerspective::Theirs, fold, hazard, scratch)?;
        Some([c, m, t])
    }

    /// Exact post-cube money `(v_nd, v_dt)` for `TIER_TS` (or `TIER_HAZ` when `hazard == true`).
    fn race_cube_values(
        &self,
        board: &BoardState,
        persp: CubePerspective,
        hazard: bool,
        scratch: &mut BearoffScratch,
    ) -> Option<(f64, f64)>;

    /// Whether `board` is in or within `plies` of an exact bearoff tier (used for
    /// `BearoffTDAgent` tie-breaking group 0 in `puretd.c:1078`).
    fn may_reach(&self, board: &BoardState, plies: i32, hazard: bool) -> bool;
}
