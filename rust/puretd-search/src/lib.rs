//! Pure-Rust backgammon expectimax search, match play (MET + Janowski),
//! and truncated cubeful VR rollouts for PureTD.

pub mod bearoff;
pub mod bearoff_api;
pub mod engine;
pub mod expand;
pub mod leaves;
pub mod types;

pub use bearoff::{BearoffError, BearoffStore};
pub use bearoff_api::{BearoffLookup, BearoffScratch, BearoffTier};
pub use engine::{Engine, SearchScratch};
pub use expand::{
    dice_index, expand21_dedup, expand21_with_dedup, expand_roll_root, pack_board, pack_hash,
    ExpandScratch, ReplyRef, DD_SLOTS, DICE_MULTIPLICITIES, DICE_PAIRS, DICE_WEIGHTS,
};
pub use leaves::{JanBranch, JanLeaf, LeafScratch};
pub use types::{
    flip_perspective, fold_money_cube, money_cube_decision, CubeDecision, CubeEval, CubeOwner,
    CubeState, EngineMode, MoveFilter, ScoredMove, SearchConfig, SearchError, DEFAULT_JANOWSKI_X,
};
