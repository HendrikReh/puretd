//! Pure-Rust backgammon expectimax search, match play (MET + Janowski),
//! and truncated cubeful VR rollouts for PureTD.

pub mod bearoff;
pub mod expectimax;
pub mod match_play;
pub mod parallel;
pub mod rollout;

// Preserve module paths used by downstream crates.
pub use bearoff::lookup as bearoff_api;
pub use expectimax::{cache, engine, expand, leaves, types};
pub use match_play::{engine as match_engine, met};
pub use rollout::{rng as rollout_rng, vr_match};

pub use bearoff::{BearoffError, BearoffStore};
pub use bearoff_api::{
    BearoffLookup, BearoffPlayoutEval, BearoffScratch, BearoffTier,
};
pub use cache::{
    CacheKey, CacheStats, CacheValue, LocalTranspositionCache, TranspositionCache, DEFAULT_CACHE_MB,
};
pub use engine::{Engine, SearchScratch, MAX_DEPTH};
pub use expand::{
    dice_index, encode_board_196, expand21_dedup, expand21_with_dedup, expand_roll_root,
    pack_board, pack_hash, push_encoded_board_196, ExpandScratch, ReplyRef, DD_SLOTS,
    DICE_MULTIPLICITIES, DICE_PAIRS, DICE_WEIGHTS,
};
pub use leaves::{JanBranch, JanLeaf, LeafScratch};
pub use match_engine::{MatchCubeDecision, MatchDepthUpdate, MatchScoredMove, MAX_MATCH_CTXS};
pub use met::{
    fold_match_cube, match_cube_decision, match_dead_mwc, match_janowski_mwc,
    match_janowski_mwc_folded, mwc_to_emg_unit, MatchContext, MatchCubeOwner, MatchEquityTable,
    KAZAROSS_MAX_AWAY,
};
pub use parallel::{
    build_all_core_pool, build_pcore_pool, default_all_core_threads, default_pcore_threads,
    set_current_thread_qos_user_initiated, CancelToken,
};
pub use rollout::{
    CubeRolloutProgress, CubeRolloutResult, MoneyRolloutPlan, RolloutCandidateResult,
    RolloutConfig, RolloutPreset, RolloutProgress, RolloutResult, RolloutWorkerScratch,
    DEFAULT_ROLLOUT_SEED, MAX_SAFETY_PLIES,
};
pub use rollout_rng::{
    ordered_roll_to_dice, CandidateRolloutStats, RolloutAccumulator, TrialDiceStream, TrialOutcome,
    ORDERED_ROLLS, STRATUM_TRIALS,
};
pub use types::{
    filter_hash, flip_perspective, fold_money_cube, money_cube_decision, AnalysisPreset,
    CubeDecision, CubeEval, CubeLevels, CubeOwner, CubeState, DepthUpdate, EngineMode, MoveFilter,
    ScoredMove, SearchConfig, SearchError, DEFAULT_JANOWSKI_X,
};
pub use vr_match::{
    opening_roll, play_batch_vr, play_game_vr, PyMt19937, VrBatchConfig, VrGameResult,
    VrPairResult,
};
