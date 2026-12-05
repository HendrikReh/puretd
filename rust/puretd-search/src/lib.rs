//! Pure-Rust backgammon expectimax search, match play (MET + Janowski),
//! and truncated cubeful VR rollouts for PureTD.

pub mod bearoff;
pub mod bearoff_api;
pub mod cache;
pub mod engine;
pub mod expand;
pub mod leaves;
pub mod parallel;
pub mod types;

pub use bearoff::{BearoffError, BearoffStore};
pub use bearoff_api::{BearoffLookup, BearoffScratch, BearoffTier};
pub use cache::{CacheKey, CacheStats, CacheValue, TranspositionCache, DEFAULT_CACHE_MB};
pub use engine::{Engine, SearchScratch, MAX_DEPTH};
pub use expand::{
    dice_index, expand21_dedup, expand21_with_dedup, expand_roll_root, pack_board, pack_hash,
    ExpandScratch, ReplyRef, DD_SLOTS, DICE_MULTIPLICITIES, DICE_PAIRS, DICE_WEIGHTS,
};
pub use leaves::{JanBranch, JanLeaf, LeafScratch};
pub use parallel::{
    build_pcore_pool, default_all_core_threads, default_pcore_threads,
    set_current_thread_qos_user_initiated, CancelToken,
};
pub use types::{
    filter_hash, flip_perspective, fold_money_cube, money_cube_decision, AnalysisPreset,
    CubeDecision, CubeEval, CubeLevels, CubeOwner, CubeState, DepthUpdate, EngineMode, MoveFilter,
    ScoredMove, SearchConfig, SearchError, DEFAULT_JANOWSKI_X,
};
