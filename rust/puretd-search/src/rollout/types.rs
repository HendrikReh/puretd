//! Configuration, progress, and results shared by money and match rollouts.

use puretd_sys::{BoardState, Play};

use super::rng::{CandidateRolloutStats, STRATUM_TRIALS};
use crate::expectimax::types::SearchError;
use crate::parallel::default_all_core_threads;

/// Default deterministic rollout seed (`"PURETDRO"` in ASCII).
pub const DEFAULT_ROLLOUT_SEED: u64 = 0x5055_5245_5444_524F;

/// Hard safety cap on plies per trial to prevent infinite loops on degenerate boards.
pub const MAX_SAFETY_PLIES: u16 = 512;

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

/// Final result returned by [`crate::Engine::rollout_moves`] / [`crate::Engine::rollout_match_moves`].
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

/// Final result returned by [`crate::Engine::rollout_cube`] / [`crate::Engine::rollout_match_cube`].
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
