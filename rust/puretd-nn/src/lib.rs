//! Row-exact sparse k-list NEON neural-network forward pass for PureTD.
//!
//! - [`bgnv`]: Format-2 `"BGNV"` weight loader, encoder resolution, `EngineKind`
//!   derivation (matching `bgc_open`), and 128-byte aligned panel-packed buffers.
//! - [`neon`]: Strict 0-ULP batch-invariant sparse k-list NEON forward pass,
//!   cube-only layer-0 sharing (`cols 196..199`), and reusable zero-alloc `EvalScratch`.
//! - [`prob5`]: GNUbg SanityCheck impossible-mask zeroing, nested clamps, exact
//!   `equity5` summation order (`puretd.c:146-154`), and turn flip.

pub mod bgnv;
pub mod neon;
pub mod prob5;

pub use bgnv::{
    Activation, AlignedF32Buf, BgnvError, EngineKind, Layer, Model, OutputMode, BASE_FEATURES_196,
    CACHE_LINE_BYTES, CUBE_FEATURES, PANEL_WIDTH, PROB5_OUTPUTS,
};
pub use neon::{
    CubeContext, CubePerspective, EvalScratch, CHUNK_1024, CHUNK_ROWS, WIDE_CHUNK_ROWS,
};
pub use prob5::{
    equity5, flip_prob5, flip_prob5_f64, prob5_clamp, prob5_impossible_mask,
    prob5_impossible_mask_board, prob5_postprocess, prob5_sanity_zero, prob5_sanity_zero_mask,
    PROB5_MASK_LBG, PROB5_MASK_LG, PROB5_MASK_WBG, PROB5_MASK_WG,
};
