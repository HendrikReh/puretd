//! Truncated cubeful rollouts and variance-reduced head-to-head play.

mod analysis;
pub mod rng;
mod types;
pub mod vr_match;

pub use analysis::{MoneyRolloutPlan, RolloutWorkerScratch};
pub use types::{
    CubeRolloutProgress, CubeRolloutResult, RolloutCandidateResult, RolloutConfig, RolloutPreset,
    RolloutProgress, RolloutResult, DEFAULT_ROLLOUT_SEED, MAX_SAFETY_PLIES,
};
