//! Core configuration, cube, filter, result, and error types for `puretd-search`.

use std::fmt;

use puretd_nn::{BgnvError, CubePerspective, EngineKind};
use puretd_sys::{
    BgcCube, Play, SysError, BLACK, CUBE_OWNER_BLACK, CUBE_OWNER_CENTERED, CUBE_OWNER_WHITE, WHITE,
};

use crate::expectimax::cache::DEFAULT_CACHE_MB;
use crate::parallel::default_pcore_threads;

/// Default Janowski cube-life index (`janowski.DEFAULT_X` / `JAN_DEFAULT_X`).
pub const DEFAULT_JANOWSKI_X: f64 = 0.76;

/// Absolute doubling cube ownership (matching `modes.CubeOwner` and `bgc_cube.owner`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum CubeOwner {
    #[default]
    Centered = 0,
    White = 1,
    Black = 2,
}

impl CubeOwner {
    /// Convert from C `bgc_cube.owner` (`0 = centered, 1 = WHITE, 2 = BLACK`).
    #[inline]
    pub fn from_c(owner: i32) -> Result<Self, SearchError> {
        match owner {
            CUBE_OWNER_CENTERED => Ok(Self::Centered),
            CUBE_OWNER_WHITE => Ok(Self::White),
            CUBE_OWNER_BLACK => Ok(Self::Black),
            other => Err(SearchError::InvalidArguments(format!(
                "invalid cube owner {other} (expected 0..=2)"
            ))),
        }
    }

    /// Convert to C `bgc_cube.owner`.
    #[inline]
    pub const fn to_c(self) -> i32 {
        self as i32
    }

    /// Cube owner representing `player` (`WHITE` -> `White`, `BLACK` -> `Black`).
    #[inline]
    pub const fn for_player(player: i32) -> Self {
        if player == WHITE {
            Self::White
        } else {
            Self::Black
        }
    }
}

/// Flip a relative cube perspective across turns (`Mine <-> Theirs`, `Centered -> Centered`).
#[inline]
pub const fn flip_perspective(persp: CubePerspective) -> CubePerspective {
    match persp {
        CubePerspective::Centered => CubePerspective::Centered,
        CubePerspective::Mine => CubePerspective::Theirs,
        CubePerspective::Theirs => CubePerspective::Mine,
    }
}

/// Convert `CubePerspective` to C `PERSP_*` integer constant.
#[inline]
pub const fn persp_to_c(persp: CubePerspective) -> i32 {
    persp as i32
}

/// Money-game doubling cube state (matching `bgc_cube` / `modes.MatchState`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeState {
    pub owner: CubeOwner,
    pub value: u32,
    pub jacoby: bool,
}

impl Default for CubeState {
    #[inline]
    fn default() -> Self {
        Self {
            owner: CubeOwner::Centered,
            value: 1,
            jacoby: true,
        }
    }
}

impl CubeState {
    /// Construct a money cube state.
    #[inline]
    pub const fn new(owner: CubeOwner, value: u32, jacoby: bool) -> Self {
        Self {
            owner,
            value,
            jacoby,
        }
    }

    /// Centered 1-cube with Jacoby rule enabled.
    #[inline]
    pub const fn centered(jacoby: bool) -> Self {
        Self {
            owner: CubeOwner::Centered,
            value: 1,
            jacoby,
        }
    }

    /// Validate cube value (positive power of two).
    #[inline]
    pub fn validate(&self) -> Result<(), SearchError> {
        if self.value == 0 || !self.value.is_power_of_two() {
            return Err(SearchError::InvalidArguments(format!(
                "invalid cube value {} (must be a positive power of two)",
                self.value
            )));
        }
        Ok(())
    }

    /// Convert from C `BgcCube`.
    #[inline]
    pub fn from_bgc(c: BgcCube) -> Result<Self, SearchError> {
        let owner = CubeOwner::from_c(c.owner)?;
        if c.value <= 0 || (c.value & (c.value - 1)) != 0 {
            return Err(SearchError::InvalidArguments(format!(
                "invalid cube value {} (must be a positive power of two)",
                c.value
            )));
        }
        if c.jacoby != 0 && c.jacoby != 1 {
            return Err(SearchError::InvalidArguments(format!(
                "invalid jacoby flag {} (expected 0 or 1)",
                c.jacoby
            )));
        }
        Ok(Self {
            owner,
            value: c.value as u32,
            jacoby: c.jacoby != 0,
        })
    }

    /// Convert to C `BgcCube`.
    #[inline]
    pub const fn to_bgc(self) -> BgcCube {
        BgcCube {
            owner: self.owner.to_c(),
            value: self.value as i32,
            jacoby: if self.jacoby { 1 } else { 0 },
        }
    }

    /// Relative cube perspective from `player`'s view (`WHITE = 0`, `BLACK = 1`).
    ///
    /// Matches `cube_persp` (`c_api/puretd_internal.h:75-78`).
    #[inline]
    pub const fn persp_for(self, player: i32) -> CubePerspective {
        match self.owner {
            CubeOwner::Centered => CubePerspective::Centered,
            CubeOwner::White => {
                if player == WHITE {
                    CubePerspective::Mine
                } else {
                    CubePerspective::Theirs
                }
            }
            CubeOwner::Black => {
                if player == BLACK {
                    CubePerspective::Mine
                } else {
                    CubePerspective::Theirs
                }
            }
        }
    }

    /// Whether `player` has the right to offer a double (`CENTERED` or `MINE`).
    ///
    /// Matches `can_offer` (`c_api/puretd_internal.h:81-83`).
    #[inline]
    pub const fn can_offer(self, player: i32) -> bool {
        !matches!(self.persp_for(player), CubePerspective::Theirs)
    }

    /// Resulting cube state after `doubler` doubles and the opponent takes.
    ///
    /// Matches `MatchState.after_take` / `puretd_janowski.c:635-640`.
    #[inline]
    pub const fn after_take(self, doubler: i32) -> Self {
        let new_owner = if doubler == WHITE {
            CubeOwner::Black
        } else {
            CubeOwner::White
        };
        Self {
            owner: new_owner,
            value: self.value.saturating_mul(2),
            jacoby: self.jacoby,
        }
    }

    /// Whether gammons and backgammons count under this cube state.
    ///
    /// Under the Jacoby rule, gammons only count once the cube has been turned.
    /// Matches `gammons_count` (`c_api/puretd_internal.h:86-88`).
    #[inline]
    pub const fn gammons_count(self) -> bool {
        !self.jacoby || !matches!(self.owner, CubeOwner::Centered)
    }
}

/// Money cube decision rule matching `TDAgent._money_cube_decision` /
/// `puretd.c:130-136` / `puretd_janowski.c:124-135`.
///
/// Returns `(should_double, should_take)`:
/// - `should_take`: `v_dt <= 1.0`.
/// - `should_double`:
///   - if `v_dt > 1.0`: forced `true` when `jacoby && persp == Centered`, else `1.0 >= v_nd`;
///   - else: `v_dt > v_nd`.
#[inline]
pub fn money_cube_decision(
    v_nd: f64,
    v_dt: f64,
    persp: CubePerspective,
    jacoby: bool,
) -> (bool, bool) {
    let should_double = if v_dt > 1.0 {
        if jacoby && persp == CubePerspective::Centered {
            true
        } else {
            1.0 >= v_nd
        }
    } else {
        v_dt > v_nd
    };
    let should_take = v_dt <= 1.0;
    (should_double, should_take)
}

/// Fold a pre-cube money decision into pre-roll equity (mover's view, per unit cube).
///
/// - When `force_jacoby_cash == true` (matching `puretd.c:1035-1036` /
///   `BearoffTDAgent._candidate_value_oneply`), uses [`money_cube_decision`], which
///   forces a cash (`1.0`) when `jacoby && persp == Centered && v_dt > 1.0` even if an
///   unbounded cubeful MLP outputs `v_nd > 1.0`.
/// - When `force_jacoby_cash == false` (matching `janowski.py:138-145` /
///   `bgc_jan_fold` in `puretd_janowski.c:113-115`), folds via
///   `if v_dt >= v_nd && 1.0 >= v_nd { v_dt.min(1.0) } else { v_nd }`.
#[inline]
pub fn fold_money_cube(
    v_nd: f64,
    v_dt: f64,
    persp: CubePerspective,
    jacoby: bool,
    force_jacoby_cash: bool,
) -> f64 {
    if force_jacoby_cash {
        let (should_double, should_take) = money_cube_decision(v_nd, v_dt, persp, jacoby);
        if should_double {
            if should_take {
                v_dt
            } else {
                1.0
            }
        } else {
            v_nd
        }
    } else if v_dt >= v_nd && 1.0 >= v_nd {
        if v_dt < 1.0 {
            v_dt
        } else {
            1.0
        }
    } else {
        v_nd
    }
}

/// GNUbg-style threshold-gated move filter.
///
/// Terminals are tracked separately and NEVER consume a `min_keep` or `max_keep` slot.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MoveFilter {
    /// Always keep at least this many non-terminal moves (capped by `max_keep`).
    pub min_keep: u8,
    /// Hard cap on kept non-terminal moves (`u8::MAX` = keep all within `thresh`).
    pub max_keep: u8,
    /// Keep non-terminal moves beyond `min_keep` only if within `thresh` of the best 0-ply score.
    pub thresh: f32,
}

impl MoveFilter {
    /// Keep all moves (full width).
    pub const ALL: Self = Self {
        min_keep: u8::MAX,
        max_keep: u8::MAX,
        thresh: f32::INFINITY,
    };

    /// Preset for instant 1-ply interactive analysis (`min 1, max all, thresh 0.16`).
    #[inline]
    pub const fn analysis_1ply() -> Self {
        Self {
            min_keep: 1,
            max_keep: u8::MAX,
            thresh: 0.16,
        }
    }

    /// Preset for 2-ply interactive root screening (`min 2, max 8, thresh 0.16`).
    #[inline]
    pub const fn analysis_2ply_root() -> Self {
        Self {
            min_keep: 2,
            max_keep: 8,
            thresh: 0.16,
        }
    }

    /// Preset for 2-ply level-1 screening (`min 1, max 3, thresh 0.08`).
    #[inline]
    pub const fn analysis_2ply_l1() -> Self {
        Self {
            min_keep: 1,
            max_keep: 3,
            thresh: 0.08,
        }
    }

    /// Preset for 2-ply play root screening (`min 1, max 5, thresh 0.12`).
    #[inline]
    pub const fn play_2ply_root() -> Self {
        Self {
            min_keep: 1,
            max_keep: 5,
            thresh: 0.12,
        }
    }

    /// Preset for 2-ply play level-1 screening (`min 1, max 2, thresh 0.06`).
    #[inline]
    pub const fn play_2ply_l1() -> Self {
        Self {
            min_keep: 1,
            max_keep: 2,
            thresh: 0.06,
        }
    }

    /// Preset for 3-ply cube level-1 (`d = 3`) screening (`min 1, max 3, thresh 0.06`).
    #[inline]
    pub const fn analysis_3ply_cube_l1() -> Self {
        Self {
            min_keep: 1,
            max_keep: 3,
            thresh: 0.06,
        }
    }

    /// Preset for 3-ply cube level-2 (`d = 2` inside `d = 3`) screening
    /// (`min 1, max 2, thresh 0.04`).
    #[inline]
    pub const fn analysis_3ply_cube_l2() -> Self {
        Self {
            min_keep: 1,
            max_keep: 2,
            thresh: 0.04,
        }
    }

    /// Fixed top-`k` non-terminal move filter (matching `bg_nply.c` / `TDAgent` `twoply_k`).
    #[inline]
    pub const fn top_k(k: u8) -> Self {
        Self {
            min_keep: k,
            max_keep: k,
            thresh: f32::INFINITY,
        }
    }

    /// Construct a `MoveFilter` matching `bgc_set_search`'s `root_thresh`
    /// (`<= 0.0` means full width `MoveFilter::ALL`).
    #[inline]
    pub fn from_root_thresh(thresh: f32) -> Result<Self, SearchError> {
        if thresh.is_nan() || thresh < 0.0 || thresh.is_infinite() {
            return Err(SearchError::InvalidArguments(format!(
                "invalid root_thresh {thresh} (must be finite and >= 0.0)"
            )));
        }
        if thresh == 0.0 {
            Ok(Self::ALL)
        } else {
            Ok(Self {
                min_keep: 1,
                max_keep: u8::MAX,
                thresh,
            })
        }
    }

    /// Returns `true` if this filter keeps every move unconditionally.
    #[inline]
    pub fn is_all(&self) -> bool {
        self.max_keep == u8::MAX && (self.thresh.is_infinite() || self.min_keep == u8::MAX)
    }

    /// Select which candidates to keep into `keep_out[..scores.len()]`.
    ///
    /// - Terminal candidates (`is_terminal[i] == true`) are ALWAYS kept and NEVER consume
    ///   a `min_keep` or `max_keep` slot.
    /// - Non-terminal candidates are ranked by descending `scores[i]` (tie-breaking by index):
    ///   at least `min_keep.min(max_keep)` non-terminals are kept, plus any additional
    ///   non-terminals up to `max_keep` with `best_nt - scores[i] <= thresh as f64`.
    ///
    /// Returns the total number of kept candidates (terminals + kept non-terminals).
    pub fn apply(
        &self,
        scores: &[f64],
        is_terminal: &[bool],
        order_scratch: &mut Vec<usize>,
        keep_out: &mut [bool],
    ) -> usize {
        let n = scores.len();
        debug_assert_eq!(is_terminal.len(), n);
        debug_assert!(keep_out.len() >= n);

        if self.is_all() {
            for k in &mut keep_out[..n] {
                *k = true;
            }
            return n;
        }

        order_scratch.clear();
        let mut kept = 0usize;
        for i in 0..n {
            if is_terminal[i] {
                keep_out[i] = true;
                kept += 1;
            } else {
                keep_out[i] = false;
                order_scratch.push(i);
            }
        }

        if order_scratch.is_empty() || self.max_keep == 0 {
            return kept;
        }

        // Sort non-terminals descending by score, preserving move order on exact ties.
        order_scratch
            .sort_unstable_by(|&a, &b| scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b)));

        let best_nt = scores[order_scratch[0]];
        let min_k = (self.min_keep as usize).min(self.max_keep as usize);
        let max_k = if self.max_keep == u8::MAX {
            order_scratch.len()
        } else {
            (self.max_keep as usize).min(order_scratch.len())
        };
        let thresh = self.thresh as f64;

        for (rank, &idx) in order_scratch.iter().take(max_k).enumerate() {
            if rank < min_k || (best_nt - scores[idx]) <= thresh {
                keep_out[idx] = true;
                kept += 1;
            } else {
                break;
            }
        }
        kept
    }
}

impl Default for MoveFilter {
    #[inline]
    fn default() -> Self {
        Self::ALL
    }
}

/// Controls whether internal cube decisions are folded during search (`V` vs dead-cube mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CubeLevels {
    /// Full cubeful recursion (default): fold cube decisions whenever legal.
    #[default]
    Full,
    /// Dead-cube mode: suppress all cube folding in `V` and at 0-ply leaves
    /// (used for money Janowski dead-cube parity against cubeless `prob5`).
    None,
}

/// Standard interactive and match-play analysis presets from `PLAN.md`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnalysisPreset {
    /// Instant 1-ply preview (`root: min 1, max all, thresh 0.16`).
    Analysis1Ply,
    /// Default interactive 2-ply analysis (`root: min 2, max 8, thresh 0.16`;
    /// `L1: min 1, max 3, thresh 0.08`).
    Analysis2Ply,
    /// Faster 2-ply play preset (`root: min 1, max 5, thresh 0.12`;
    /// `L1: min 1, max 2, thresh 0.06`).
    Play2Ply,
    /// Full-width exact 2-ply search (`ALL` at root and L1).
    Exact,
    /// Threshold-gated 3-ply cube analysis (`L1: min 1, max 3, thresh 0.06`;
    /// `L2: min 1, max 2, thresh 0.04`; Phase 6 falsification gate winner for cube play).
    /// Checker analysis caps at `Analysis2Ply` (3-ply checker play failed the Phase 6 gate).
    Analysis3PlyCube,
}

impl AnalysisPreset {
    /// Maximum search depth (`plies`) for this preset (cube analysis; see
    /// [`Self::checker_max_depth`] for checker play).
    #[inline]
    pub const fn max_depth(self) -> u8 {
        match self {
            Self::Analysis1Ply => 1,
            Self::Analysis2Ply | Self::Play2Ply | Self::Exact => 2,
            Self::Analysis3PlyCube => 3,
        }
    }

    /// Maximum checker-play search depth (`plies`) for this preset.
    #[inline]
    pub const fn checker_max_depth(self) -> u8 {
        match self {
            Self::Analysis3PlyCube => 2,
            _ => self.max_depth(),
        }
    }

    /// Root 0-ply (or prior-depth) move filter for this preset.
    #[inline]
    pub const fn root_filter(self) -> MoveFilter {
        match self {
            Self::Analysis1Ply => MoveFilter::analysis_1ply(),
            Self::Analysis2Ply | Self::Analysis3PlyCube => MoveFilter::analysis_2ply_root(),
            Self::Play2Ply => MoveFilter::play_2ply_root(),
            Self::Exact => MoveFilter::ALL,
        }
    }

    /// Level-1 (`d = 2` for 2-ply; `d = 3` for 3-ply) move filter for this preset.
    #[inline]
    pub const fn level1_filter(self) -> MoveFilter {
        match self {
            Self::Analysis1Ply | Self::Exact => MoveFilter::ALL,
            Self::Analysis2Ply => MoveFilter::analysis_2ply_l1(),
            Self::Play2Ply => MoveFilter::play_2ply_l1(),
            Self::Analysis3PlyCube => MoveFilter::analysis_3ply_cube_l1(),
        }
    }

    /// Optional Level-2 (`d = 2` inside `d = 3`) move filter for this preset.
    #[inline]
    pub const fn level2_filter(self) -> Option<MoveFilter> {
        match self {
            Self::Analysis3PlyCube => Some(MoveFilter::analysis_3ply_cube_l2()),
            _ => None,
        }
    }

    /// Inner `[d2_filter, d3_filter]` pair for [`filter_hash`] and multi-ply recursion.
    #[inline]
    pub const fn inner_filters(self) -> [MoveFilter; 2] {
        let l1 = self.level1_filter();
        match self.level2_filter() {
            Some(l2) => [l2, l1],
            None => [l1, l1],
        }
    }
}

/// Progressive depth update emitted by streaming analysis APIs on the calling thread.
#[derive(Debug, Clone, PartialEq)]
pub struct DepthUpdate {
    pub depth: u8,
    pub moves: Vec<ScoredMove>,
    pub cube: Option<CubeDecision>,
}

/// SplitMix64 mixing step for deterministic configuration & filter hashes.
#[inline]
const fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Canonicalize an `f32` to bit pattern (`-0.0` -> `+0.0`).
#[inline]
fn f32_canonical_bits(x: f32) -> u32 {
    if x == 0.0 {
        0.0f32.to_bits()
    } else {
        x.to_bits()
    }
}

/// Canonicalize an `f64` to bit pattern (`-0.0` -> `+0.0`).
#[inline]
fn f64_canonical_bits(x: f64) -> u64 {
    if x == 0.0 {
        0.0f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Compute a deterministic hash of the inner move filters active at and below `depth`.
///
/// - At `depth <= 1`, no inner filter is applied (full-width leaf evaluation), so the hash
///   is always `0` regardless of `filters`.
/// - At `depth >= 2`, hashes `filters[..min(filters.len(), (depth - 1) as usize)]` where
///   `filters[0]` is the `d = 2` (`level1_filter`) filter, `filters[1]` is `d = 3`, etc.
///   Any filter with `is_all() == true` maps to a canonical full-width tag.
pub fn filter_hash(depth: u8, filters: &[MoveFilter]) -> u64 {
    if depth <= 1 {
        return 0;
    }
    let active = ((depth - 1) as usize).min(filters.len());
    let mut h = mix64(0x517C_C1B7_2722_0A95 ^ (depth as u64));
    for f in &filters[..active] {
        let word = if f.is_all() {
            u64::MAX
        } else {
            (f.min_keep as u64)
                | ((f.max_keep as u64) << 8)
                | ((f32_canonical_bits(f.thresh) as u64) << 16)
        };
        h = mix64(h ^ word);
    }
    h
}

/// Evaluation / search mode for [`crate::Engine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineMode {
    /// Cubeless DMP win probability (`BGC_KIND_PROB`).
    Prob,
    /// Cubeless money equity (`BGC_KIND_EQUITY`).
    Equity,
    /// Cubeful money equity MLP (`BGC_KIND_CUBEFUL`).
    Cubeful,
    /// Cubeless 5-outcome probability net (`BGC_KIND_PROB5`).
    Prob5,
    /// Cubeless `prob5` net under the Janowski money cube layer (`BGC_KIND_PROB5JAN`).
    Prob5Jan,
}

impl EngineMode {
    /// Default `EngineMode` for a BGNV `EngineKind` (matching `bgc_open`).
    #[inline]
    pub const fn from_model_kind(kind: EngineKind) -> Self {
        match kind {
            EngineKind::Prob => Self::Prob,
            EngineKind::Equity => Self::Equity,
            EngineKind::Cubeful => Self::Cubeful,
            EngineKind::Prob5 => Self::Prob5,
        }
    }

    /// Whether this mode is compatible with a model of `kind`.
    #[inline]
    pub const fn is_compatible_with(self, kind: EngineKind) -> bool {
        matches!(
            (self, kind),
            (Self::Prob, EngineKind::Prob)
                | (Self::Equity, EngineKind::Equity)
                | (Self::Cubeful, EngineKind::Cubeful)
                | (Self::Prob5, EngineKind::Prob5)
                | (Self::Prob5Jan, EngineKind::Prob5)
        )
    }

    /// Returns `true` if this mode evaluates doubling cube decisions (`Cubeful` or `Prob5Jan`).
    #[inline]
    pub const fn is_cubeful(self) -> bool {
        matches!(self, Self::Cubeful | Self::Prob5Jan)
    }
}

/// Search and evaluator configuration.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SearchConfig {
    /// Root 0-ply move filter applied before 1-ply/deep expansion.
    pub root_filter: MoveFilter,
    /// Level-1 (`d = 2` for 2-ply, `d = 3` for 3-ply) move filter applied to opponent's first reply.
    pub level1_filter: MoveFilter,
    /// Optional Level-2 (`d = 2` inside a 3-ply search) move filter. When `None`, falls back to
    /// `level1_filter`.
    pub level2_filter: Option<MoveFilter>,
    /// Controls whether cube decisions are folded (`Full` default; `None` for dead-cube mode).
    pub cube_levels: CubeLevels,
    /// When `true`, `d >= 2` internal cubeful folds use `max(v_nd, min(2 * v_take, 1.0))`
    /// matching `td_agent.py:1786` / `bg_nply.c:599`. When `false` (default), respects
    /// `_money_cube_decision` Jacoby cash.
    pub parity_internal_fold: bool,
    /// When `true`, disables bearoff short-circuiting above `d = 0` so `d >= 1` search
    /// expands down to `d = 0` bearoff leaves (for two-sided bearoff recurrence verification).
    pub bearoff_leaves_only: bool,
    /// When `true`, reproduces `puretd.c:1106-1122`'s `select1_root` (single survivor keeps
    /// its 0-ply score, threshold measured against max over ALL moves including terminals)
    /// and `puretd_janowski.c:834` (`n == 1` keeps 0-ply score).
    /// When `false` (default for analysis), even a single surviving non-terminal candidate is
    /// evaluated at the requested depth.
    pub parity_select1_root: bool,
    /// Apply GNUbg 1.08 SanityCheck impossible-gammon/bg zeroing on `prob5` outputs.
    /// Defaults to `true` for `Prob5Jan` and `false` for `Prob5`.
    pub board_sanity: bool,
    /// Janowski cube-life index `x` (default `0.76`).
    pub janowski_x: f64,
    /// Fold cube decisions inside Janowski leaves and 1-ply evaluations (default `true`).
    pub cube_fold: bool,
    /// Fold the opponent's cube decision on 0-ply Janowski checker screening (default `true`,
    /// effective only when `cube_fold == true`).
    pub fold_0ply: bool,
    /// Route gammon-free `TIER_HAZ` bearoffs (> `ts_max` checkers/side) via conditional-hazard DP
    /// (default `true`).
    pub bearoff_hazard: bool,
    /// Route cubeless `Prob5` bearoff positions through `ts_win_prob` (`TIER_TS`) /
    /// `exact_probs5` (`TIER_NONE`) (default `false` for C parity).
    pub prob5_bearoff: bool,
    /// Clamp unbounded cubeful MLP leaf outputs to legal payoff bounds via
    /// `prob5_impossible_mask` (default `false` in parity mode).
    pub clamp_cubeful_leaves: bool,
    /// Worker thread count for parallel expectimax search (defaults to P-core count).
    pub threads: usize,
    /// Transposition cache budget in MiB (`0` disables caching; default `DEFAULT_CACHE_MB = 32`).
    pub cache_mb: usize,
    /// Enable per-probe/store atomic telemetry counters on the shared transposition cache
    /// (default `true`; set `false` for zero counter-RMW overhead in bulk batch labeling).
    pub cache_stats: bool,
}

impl Default for SearchConfig {
    #[inline]
    fn default() -> Self {
        Self {
            root_filter: MoveFilter::ALL,
            level1_filter: MoveFilter::ALL,
            level2_filter: None,
            cube_levels: CubeLevels::Full,
            parity_internal_fold: false,
            bearoff_leaves_only: false,
            parity_select1_root: false,
            board_sanity: false,
            janowski_x: DEFAULT_JANOWSKI_X,
            cube_fold: true,
            fold_0ply: true,
            bearoff_hazard: true,
            prob5_bearoff: false,
            clamp_cubeful_leaves: false,
            threads: default_pcore_threads(),
            cache_mb: DEFAULT_CACHE_MB,
            cache_stats: true,
        }
    }
}

impl SearchConfig {
    /// Mode-appropriate defaults (`board_sanity = true` for `Prob5Jan`, `false` otherwise).
    #[inline]
    pub fn default_for_mode(mode: EngineMode) -> Self {
        Self {
            board_sanity: matches!(mode, EngineMode::Prob5Jan),
            ..Self::default()
        }
    }

    /// Mode defaults with the move filters and cubeful leaf policy for a named preset.
    pub fn for_preset(mode: EngineMode, preset: AnalysisPreset) -> Self {
        Self {
            root_filter: preset.root_filter(),
            level1_filter: preset.level1_filter(),
            level2_filter: preset.level2_filter(),
            clamp_cubeful_leaves: preset == AnalysisPreset::Analysis3PlyCube,
            ..Self::default_for_mode(mode)
        }
    }

    /// Preset configuration for Phase 6 cube-only 3-ply analysis (`L1 = 1..3 / 0.06`,
    /// `L2 = 1..2 / 0.04`, `clamp_cubeful_leaves = true`).
    #[inline]
    pub fn analysis_3ply_cube(mode: EngineMode) -> Self {
        Self::for_preset(mode, AnalysisPreset::Analysis3PlyCube)
    }

    /// Deterministic hash of all evaluator/search settings that affect internal `W`/`V` node values
    /// (excludes `root_filter`, `parity_select1_root`, `threads`, and `cache_mb`).
    pub fn config_hash(&self, mode: EngineMode, has_bearoff: bool) -> u64 {
        let mut flags = 0u64;
        flags |= (mode as u64) & 0xFF;
        flags |= (has_bearoff as u64) << 8;
        flags |= (self.board_sanity as u64) << 9;
        flags |= (self.cube_fold as u64) << 10;
        flags |= (self.fold_0ply as u64) << 11;
        flags |= (self.bearoff_hazard as u64) << 12;
        flags |= (self.prob5_bearoff as u64) << 13;
        flags |= (self.clamp_cubeful_leaves as u64) << 14;
        flags |= ((self.cube_levels as u64) & 0x3) << 15;
        flags |= (self.parity_internal_fold as u64) << 17;
        flags |= (self.bearoff_leaves_only as u64) << 18;

        let h = mix64(0x243F_6A88_85A3_08D3 ^ flags);
        mix64(h ^ f64_canonical_bits(self.janowski_x))
    }

    /// Validate configuration invariants.
    pub fn validate(&self, mode: EngineMode) -> Result<(), SearchError> {
        if !self.janowski_x.is_finite() {
            return Err(SearchError::InvalidArguments(format!(
                "janowski_x must be finite, got {}",
                self.janowski_x
            )));
        }
        if self.root_filter.thresh.is_nan() || self.root_filter.thresh < 0.0 {
            return Err(SearchError::InvalidArguments(format!(
                "root_filter.thresh must be >= 0.0, got {}",
                self.root_filter.thresh
            )));
        }
        if self.level1_filter.thresh.is_nan() || self.level1_filter.thresh < 0.0 {
            return Err(SearchError::InvalidArguments(format!(
                "level1_filter.thresh must be >= 0.0, got {}",
                self.level1_filter.thresh
            )));
        }
        if let Some(l2) = self.level2_filter {
            if l2.thresh.is_nan() || l2.thresh < 0.0 {
                return Err(SearchError::InvalidArguments(format!(
                    "level2_filter.thresh must be >= 0.0, got {}",
                    l2.thresh
                )));
            }
        }
        if self.parity_select1_root && mode == EngineMode::Prob5Jan && !self.root_filter.is_all() {
            return Err(SearchError::InvalidArguments(
                "parity_select1_root rejects root_filter on Prob5Jan (matching bgc_set_search)"
                    .to_string(),
            ));
        }
        Ok(())
    }
}

/// One scored legal checker play returned by [`crate::Engine::analyze_moves`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ScoredMove {
    /// Index in `get_legal_plays` order.
    pub index: usize,
    /// The play (moves + resulting `BoardState` with turn switched to opponent).
    pub play: Play,
    /// Equity / win probability from the mover's view (`f64::NAN` if pruned by `root_filter`
    /// in parity mode).
    pub score: f64,
    /// Secondary tie-break score from the mover's view (cubeless equity for `Prob5Jan`, else `0.0`).
    pub secondary: f64,
    /// Whether this candidate was evaluated at the requested depth (or exact terminal/bearoff).
    pub evaluated: bool,
}

/// High-level cube decision classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CubeDecision {
    NoDouble,
    DoubleTake,
    DoublePass,
    TooGoodToDouble,
    CannotDouble,
}

/// Detailed money-game cube evaluation returned by [`crate::Engine::analyze_cube`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CubeEval {
    pub plies: u8,
    /// Post-cube no-double equity, mover's view, per unit cube.
    pub v_no_double: f64,
    /// Post-cube double/take equity (`2 * W(pos, after_take)`), mover's view, per unit cube.
    pub v_double_take: f64,
    /// Drop equity (`1.0` in money play).
    pub v_double_pass: f64,
    pub should_double: bool,
    pub should_take: bool,
    pub decision: CubeDecision,
}

impl CubeEval {
    /// Construct a `CubeEval` when the player cannot legally offer a double.
    #[inline]
    pub const fn cannot_double(plies: u8) -> Self {
        Self {
            plies,
            v_no_double: f64::NAN,
            v_double_take: f64::NAN,
            v_double_pass: 1.0,
            should_double: false,
            should_take: false,
            decision: CubeDecision::CannotDouble,
        }
    }

    /// Construct a `CubeEval` from post-cube `(v_no_double, v_double_take)`.
    #[inline]
    pub fn from_money_values(
        plies: u8,
        v_no_double: f64,
        v_double_take: f64,
        persp: CubePerspective,
        jacoby: bool,
    ) -> Self {
        if persp == CubePerspective::Theirs {
            return Self {
                plies,
                v_no_double,
                v_double_take,
                v_double_pass: 1.0,
                should_double: false,
                should_take: v_double_take <= 1.0,
                decision: CubeDecision::CannotDouble,
            };
        }
        let (should_double, should_take) =
            money_cube_decision(v_no_double, v_double_take, persp, jacoby);
        let decision = match (should_double, should_take) {
            (true, true) => CubeDecision::DoubleTake,
            (true, false) => CubeDecision::DoublePass,
            (false, false) => CubeDecision::TooGoodToDouble,
            (false, true) => CubeDecision::NoDouble,
        };
        Self {
            plies,
            v_no_double,
            v_double_take,
            v_double_pass: 1.0,
            should_double,
            should_take,
            decision,
        }
    }
}

/// Errors returned by `puretd-search`.
#[derive(Debug)]
pub enum SearchError {
    Bgnv(BgnvError),
    Sys(SysError),
    IncompatibleModel(String),
    UnsupportedMode,
    InvalidArguments(String),
    MissingCube,
    UnsupportedDepth(u8),
    TerminalPosition,
    Cancelled,
}

impl fmt::Display for SearchError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Bgnv(e) => write!(f, "model error: {e}"),
            Self::Sys(e) => write!(f, "sys error: {e}"),
            Self::IncompatibleModel(msg) => write!(f, "incompatible model: {msg}"),
            Self::UnsupportedMode => {
                write!(f, "unsupported engine mode for this operation")
            }
            Self::InvalidArguments(msg) => write!(f, "invalid arguments: {msg}"),
            Self::MissingCube => write!(f, "cube state is required for cubeful evaluation"),
            Self::UnsupportedDepth(d) => write!(f, "unsupported search depth: {d}"),
            Self::TerminalPosition => write!(f, "position is already terminal (game over)"),
            Self::Cancelled => write!(f, "search cancelled"),
        }
    }
}

impl std::error::Error for SearchError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Bgnv(e) => Some(e),
            Self::Sys(e) => Some(e),
            _ => None,
        }
    }
}

impl From<BgnvError> for SearchError {
    fn from(e: BgnvError) -> Self {
        Self::Bgnv(e)
    }
}

impl From<SysError> for SearchError {
    fn from(e: SysError) -> Self {
        Self::Sys(e)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cube_state_helpers_match_c() {
        let c = CubeState::centered(true);
        assert_eq!(c.persp_for(WHITE), CubePerspective::Centered);
        assert_eq!(c.persp_for(BLACK), CubePerspective::Centered);
        assert!(c.can_offer(WHITE));
        assert!(c.can_offer(BLACK));
        assert!(!c.gammons_count());

        let c_no_jac = CubeState::centered(false);
        assert!(c_no_jac.gammons_count());

        let taken_w = c.after_take(WHITE);
        assert_eq!(taken_w.owner, CubeOwner::Black);
        assert_eq!(taken_w.value, 2);
        assert!(taken_w.jacoby);
        assert_eq!(taken_w.persp_for(WHITE), CubePerspective::Theirs);
        assert_eq!(taken_w.persp_for(BLACK), CubePerspective::Mine);
        assert!(!taken_w.can_offer(WHITE));
        assert!(taken_w.can_offer(BLACK));
        assert!(taken_w.gammons_count());
    }

    #[test]
    fn money_cube_decision_and_fold_cases() {
        // Too good when not Jacoby centered: v_nd = 1.2, v_dt = 1.4
        assert_eq!(
            money_cube_decision(1.2, 1.4, CubePerspective::Mine, true),
            (false, false)
        );
        assert_eq!(
            fold_money_cube(1.2, 1.4, CubePerspective::Mine, true, true),
            1.2
        );
        assert_eq!(
            fold_money_cube(1.2, 1.4, CubePerspective::Mine, true, false),
            1.2
        );

        // Jacoby centered forces cash even if unbounded MLP outputs v_nd = 1.2
        assert_eq!(
            money_cube_decision(1.2, 1.4, CubePerspective::Centered, true),
            (true, false)
        );
        assert_eq!(
            fold_money_cube(1.2, 1.4, CubePerspective::Centered, true, true),
            1.0
        );
        assert_eq!(
            fold_money_cube(1.2, 1.4, CubePerspective::Centered, true, false),
            1.2
        );

        // Centered with jacoby=false: too good to double (no forced cash)
        assert_eq!(
            money_cube_decision(1.2, 1.4, CubePerspective::Centered, false),
            (false, false)
        );

        // Normal double/take: v_nd = 0.4, v_dt = 0.6
        assert_eq!(
            money_cube_decision(0.4, 0.6, CubePerspective::Centered, true),
            (true, true)
        );
        assert_eq!(
            fold_money_cube(0.4, 0.6, CubePerspective::Centered, true, true),
            0.6
        );
        assert_eq!(
            fold_money_cube(0.4, 0.6, CubePerspective::Centered, true, false),
            0.6
        );

        // Boundary v_dt == 1.0: take is true
        assert_eq!(
            money_cube_decision(0.8, 1.0, CubePerspective::Mine, true),
            (true, true)
        );
    }

    #[test]
    fn move_filter_terminals_never_consume_keep_slots() {
        let filter = MoveFilter {
            min_keep: 2,
            max_keep: 2,
            thresh: 0.05,
        };
        let scores = [2.0, 1.0, 0.50, 0.49, 0.10, 0.48];
        let is_term = [true, true, false, false, false, false];
        let mut scratch = Vec::new();
        let mut keep = [false; 6];
        let kept = filter.apply(&scores, &is_term, &mut scratch, &mut keep);
        assert_eq!(kept, 4);
        // Both terminals kept, plus top 2 non-terminals (indices 2 and 3).
        assert_eq!(keep, [true, true, true, true, false, false]);
    }
}
