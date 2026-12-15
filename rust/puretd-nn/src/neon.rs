//! Row-exact sparse k-list NEON forward pass for Apple Silicon (`aarch64`).
//!
//! # Strict Bit-Exactness (`3A`)
//! Every output for row `i` is **0-ULP bit-identical** regardless of batch size
//! (`forward_batch(xs)[i].to_bits() == forward_single(xs[i]).to_bits()`),
//! regardless of cube-context sharing (`forward_cubeful_contexts_batch`), and
//! regardless of thread count. Every active input `k` is accumulated for each row
//! independently in fixed ascending `k` order using the exact same IEEE-754 RNE
//! FMA sequence (`vfmaq_laneq_f32` / `vfmaq_n_f32`).
//!
//! For union-sparse multi-row tiles (`MR=2`, `MR=3`), skipped rows supply exact
//! `0.0`: since every accumulator starts at `+0.0`, an IEEE-754 round-to-nearest-even
//! FMA chain over finite values never produces `-0.0`, so `fma(w, ±0.0, acc)`
//! preserves `acc` bit-for-bit.
//!
//! # Cache & Pipeline Architecture (M4 Pro: 128 KB L1d, 16 MB shared L2, 32 NEON regs)
//! - Weights are packed into 128-byte aligned panels of `PANEL_WIDTH = 32` outputs
//!   (8 NEON `float32x4_t` vectors = 128 B per `k` = 1 exact cache line).
//! - Hidden layers run in L2-friendly adaptive chunks (`144` rows for `max_dim < 768`,
//!   `72` rows for `max_dim >= 768`, keeping 10 P-cores + weights cleanly inside M4 Pro's
//!   16 MB shared L2 cache even for 5L-wide `[768, 768, 512, 256, 256]` models):
//!   - `c >= 2`: decomposed into zero-spill `MR=3 × NV=8` (24 accs) and `MR=2 × NV=8`
//!     (16 accs) tiles with zero `MR=1` remainder tails.
//!   - `c == 1`: `MR=1 × NV=16` (2 panels at once = 16 accs, hiding FMA latency).
//!   - Branchless 4-lane NEON LUT + `ST2`/`ST4` (`vst2q_f32`/`vst4q_f32`) packs union
//!     `(k_off, xv)` contiguously with pre-scaled `u16` panel offsets (`k * 32`) so
//!     weight addressing compiles to a single `add x, wp, w, uxth #2` instruction.
//!   - Automatic dense fallback when a tile's union `len > 7 * K / 8`.
//!   - `forward_cubeful_contexts_batch` shares `0..196` layer-0 accumulation across
//!     contexts and keeps same-board contexts grouped in the same `MR=2`/`MR=3` tile
//!     through layers `1..L`.

use crate::bgnv::{
    Activation, AlignedF32Buf, EngineKind, Layer, Model, OutputMode, BASE_FEATURES_196, PANEL_WIDTH,
};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Default rows per L2-resident chunk in `forward_batch` (for `max_dim < 768`).
///
/// `144` is divisible by `2`, `3`, `4`, `6`, `8`, `9`, and `16`, keeping per-thread working
/// scratch around ~1.0 MB so 10 P-cores plus a 2.25 MB 4-layer model fit comfortably inside
/// Apple M4 Pro's 16 MB shared L2 cache.
pub const CHUNK_ROWS: usize = 144;

/// L2-resident chunk size for wide networks (`768 <= max_dim < 1024`, e.g. 5L `[768,768,512,256,256]`).
///
/// `72` is divisible by `2`, `3`, `4`, `6`, `8`, and `9`, halving per-thread live scratch
/// so 10 P-cores + wide weights stay inside Apple M4 Pro's 16 MB shared L2 cache
/// (~10.6 MB vs ~15.9 MB) while preserving 0-ULP bit-exactness.
pub const WIDE_CHUNK_ROWS: usize = 72;

/// L2-resident chunk size for ultra-wide networks (`max_dim >= 1024`).
///
/// `48` is divisible by `2`, `3`, `4`, `6`, `8`, `12`, and `16`, keeping 10 P-cores +
/// `1024`-wide weights cleanly inside Apple M4 Pro's 16 MB shared L2 cache.
pub const CHUNK_1024: usize = 48;

/// Hidden-width threshold above which [`chunk_rows_for_dim`] selects [`WIDE_CHUNK_ROWS`].
pub const WIDE_DIM_THRESHOLD: usize = 768;

/// Hidden-width threshold above which [`chunk_rows_for_dim`] selects [`CHUNK_1024`].
pub const ULTRA_WIDE_DIM_THRESHOLD: usize = 1024;

/// Adaptive L2-friendly chunk size for a model's maximum layer width.
#[inline]
pub const fn chunk_rows_for_dim(max_dim: usize) -> usize {
    if max_dim >= ULTRA_WIDE_DIM_THRESHOLD {
        CHUNK_1024
    } else if max_dim >= WIDE_DIM_THRESHOLD {
        WIDE_CHUNK_ROWS
    } else {
        CHUNK_ROWS
    }
}

/// Maximum `in_dim` for pre-scaled `u16` offsets (`k * PANEL_WIDTH <= u16::MAX`).
#[cfg(target_arch = "aarch64")]
const MAX_PRESCALED_IN_DIM: usize = (u16::MAX as usize) / PANEL_WIDTH;

/// Trailing padding entries per packed tile so 4-lane NEON `vst1_u16`/`vst2q_f32`/`vst4q_f32`
/// stores never overwrite the following tile.
const TILE_PACK_PAD: usize = 8;

/// Cube ownership perspective for `cubeful_perspective196` columns `196..199`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CubePerspective {
    Centered = 0,
    Mine = 1,
    Theirs = 2,
}

/// Cubeful evaluation context corresponding to columns `196..200`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct CubeContext {
    pub perspective: CubePerspective,
    pub is_cube_action: bool,
}

impl CubeContext {
    #[inline]
    pub const fn new(perspective: CubePerspective, is_cube_action: bool) -> Self {
        Self {
            perspective,
            is_cube_action,
        }
    }
}

/// Reusable per-thread scratch memory for zero-allocation inference.
///
/// Allocate once per worker thread via `EvalScratch::new(&model)` and pass `&mut scratch`
/// to `forward_single`, `forward_batch`, `forward_cubeful_contexts`, etc.
pub struct EvalScratch {
    max_chunk: usize,
    max_dim: usize,
    dense_stride: usize,
    // Ping-pong dense activation buffers: [row * layer_ld + j]
    buf: [AlignedF32Buf; 2],
    // Contiguously packed per-tile pre-scaled offsets (`k * PANEL_WIDTH`) and interleaved values.
    // Max tiles for `max_chunk` rows is `max_chunk` (MR=1), or `max_chunk/2` (MR>=2).
    k_off: Vec<u16>,
    xv: AlignedF32Buf,
    tile_off: Vec<usize>,
    tile_len: Vec<usize>,
}

impl EvalScratch {
    /// Allocate scratch sized for `model` with its adaptive L2-friendly chunk size.
    pub fn new(model: &Model) -> Self {
        let max_dim = model.max_padded_dim();
        Self::with_capacity(max_dim, chunk_rows_for_dim(max_dim))
    }

    /// Allocate scratch for models up to `max_dim` width and chunks up to `max_chunk` rows.
    pub fn with_capacity(max_dim: usize, max_chunk: usize) -> Self {
        let max_dim = max_dim.max(PANEL_WIDTH);
        let max_chunk = max_chunk.max(1);
        let dense_stride = make_non_pow2_stride(max_dim.div_ceil(PANEL_WIDTH) * PANEL_WIDTH);
        let k_cap = pack_k_capacity(max_dim, max_chunk);
        let xv_cap = pack_xv_capacity(max_dim, max_chunk);

        Self {
            max_chunk,
            max_dim,
            dense_stride,
            buf: [
                AlignedF32Buf::zeroed(max_chunk * dense_stride),
                AlignedF32Buf::zeroed(max_chunk * dense_stride),
            ],
            k_off: vec![0u16; k_cap],
            xv: AlignedF32Buf::zeroed(xv_cap),
            tile_off: vec![0usize; max_chunk],
            tile_len: vec![0usize; max_chunk],
        }
    }

    /// Ensure scratch has enough capacity for `max_dim` and `chunk_rows`.
    /// Never reallocates on hot paths once sized.
    #[inline]
    pub fn ensure(&mut self, max_dim: usize, chunk_rows: usize) {
        let need_dim = max_dim.max(PANEL_WIDTH);
        let need_d = make_non_pow2_stride(need_dim.div_ceil(PANEL_WIDTH) * PANEL_WIDTH);
        if chunk_rows <= self.max_chunk && need_dim <= self.max_dim && need_d <= self.dense_stride {
            return;
        }
        let new_chunk = self.max_chunk.max(chunk_rows);
        let new_dim = self.max_dim.max(need_dim);
        let new_d = self.dense_stride.max(need_d);
        self.max_chunk = new_chunk;
        self.max_dim = new_dim;
        self.dense_stride = new_d;
        for b in &mut self.buf {
            *b = AlignedF32Buf::zeroed(new_chunk * new_d);
        }
        self.k_off.resize(pack_k_capacity(new_dim, new_chunk), 0);
        self.xv = AlignedF32Buf::zeroed(pack_xv_capacity(new_dim, new_chunk));
        self.tile_off.resize(new_chunk, 0);
        self.tile_len.resize(new_chunk, 0);
    }
}

#[inline]
fn pack_k_capacity(max_dim: usize, max_chunk: usize) -> usize {
    // Worst case is `c == 1` (1 tile of `max_dim + TILE_PACK_PAD`) or `c / 2` MR=2 tiles.
    let max_tiles = max_chunk.div_ceil(2).max(1);
    max_tiles * (max_dim + TILE_PACK_PAD) + TILE_PACK_PAD
}

#[inline]
fn pack_xv_capacity(max_dim: usize, max_chunk: usize) -> usize {
    // MR=3 uses 4 floats/entry for up to `ceil(c/3)` tiles (~4/3 floats/row);
    // MR=2 uses 2 floats/entry for up to `ceil(c/2)` tiles (~1 float/row).
    let max_mr3_tiles = max_chunk.div_ceil(3).max(1);
    let max_mr2_tiles = max_chunk.div_ceil(2).max(1);
    let cap3 = max_mr3_tiles * (max_dim + TILE_PACK_PAD) * 4 + TILE_PACK_PAD * 4;
    let cap2 = max_mr2_tiles * (max_dim + TILE_PACK_PAD) * 2 + TILE_PACK_PAD * 4;
    cap3.max(cap2)
}

#[inline]
fn make_non_pow2_stride(min_elems: usize) -> usize {
    let s = min_elems.div_ceil(PANEL_WIDTH) * PANEL_WIDTH;
    if s >= 256 && s.is_power_of_two() {
        s + PANEL_WIDTH
    } else {
        s
    }
}

#[cfg(puretd_sme)]
mod wide;

impl Model {
    /// Shape of the 5L-Wide checker model, including its feature and output layouts.
    pub fn is_wide_match_model(&self) -> bool {
        self.input_size() == BASE_FEATURES_196
            && self.output_mode() == OutputMode::Prob5
            && self.activation() == Activation::Relu
            && self.hidden_sizes() == [768, 768, 512, 256, 256]
    }

    /// Score contiguous Prob5 leaves for match or money play. On SME-capable Macs, complete tiles of
    /// the wide model use ordered outer products with the same per-row FMAs.
    pub fn forward_match_batch(&self, inputs: &[f32], out: &mut [f32], scratch: &mut EvalScratch) {
        let stride = self.input_size();
        let n = inputs.len() / stride;
        assert_eq!(inputs.len(), n * stride);
        assert!(out.len() / self.output_dim() >= n);
        #[cfg(puretd_sme)]
        let start = wide::forward(self, inputs, out, scratch);
        #[cfg(not(puretd_sme))]
        let start = 0;
        self.forward_batch(
            &inputs[start * stride..],
            stride,
            n - start,
            &mut out[start * self.output_dim()..],
            scratch,
        );
    }

    /// Evaluate a single input row `input[..self.input_size()]` into `out[..self.output_dim()]`.
    ///
    /// Output activation is applied:
    /// - `OutputMode::Equity` (`Equity`, `Cubeful`): linear scalar `out[0]`
    /// - `OutputMode::Probability` (`Prob`): sigmoid `out[0]`
    /// - `OutputMode::Prob5` (`Prob5`): 5 raw sigmoid probabilities `out[0..5]`
    #[inline]
    pub fn forward_single(&self, input: &[f32], out: &mut [f32], scratch: &mut EvalScratch) {
        debug_assert!(input.len() >= self.input_size());
        debug_assert!(out.len() >= self.output_dim());
        self.forward_batch(input, self.input_size(), 1, out, scratch);
    }

    /// Evaluate `n` rows stored at stride `stride` floats (`stride >= self.input_size()`),
    /// writing `n * self.output_dim()` floats to `out`.
    ///
    /// Guaranteed 0-ULP bit-identical to calling `forward_single` on each row independently.
    pub fn forward_batch(
        &self,
        inputs: &[f32],
        stride: usize,
        n: usize,
        out: &mut [f32],
        scratch: &mut EvalScratch,
    ) {
        if n == 0 {
            return;
        }
        let in_dim = self.input_size();
        let out_dim = self.output_dim();
        assert!(
            stride >= in_dim,
            "input stride {stride} < input_size {in_dim}"
        );
        assert!(
            inputs.len() >= (n - 1) * stride + in_dim,
            "inputs slice too short for {n} rows"
        );
        assert!(
            out.len() >= n * out_dim,
            "output slice too short for {n} rows"
        );

        let max_dim = self.max_padded_dim();
        let chunk_rows = chunk_rows_for_dim(max_dim);
        let chunk_cap = n.min(chunk_rows);
        scratch.ensure(max_dim, chunk_cap);

        let mut row = 0usize;
        while row < n {
            let c = (n - row).min(chunk_rows);
            let x_chunk = &inputs[row * stride..];
            let y_chunk = &mut out[row * out_dim..(row + c) * out_dim];
            self.forward_chunk(x_chunk, stride, c, y_chunk, scratch);
            row += c;
        }
    }

    /// Evaluate a single 196-feature board across multiple cube contexts using
    /// **cube-only layer-0 sharing**.
    ///
    /// Computes the `0..196` layer-0 contribution once in fixed ascending `k` order,
    /// adds active cube columns (`196 + perspective`, then optional `199`) in strictly
    /// ascending order, and runs layers `1..L` across all contexts.
    ///
    /// Guaranteed **0-ULP bit-identical** to calling `forward_single` on each full
    /// 200-feature row independently.
    pub fn forward_cubeful_contexts(
        &self,
        base_196: &[f32],
        contexts: &[CubeContext],
        out: &mut [f32],
        scratch: &mut EvalScratch,
    ) {
        self.forward_cubeful_contexts_batch(base_196, BASE_FEATURES_196, 1, contexts, out, scratch);
    }

    /// Batched cube-only layer-0 sharing: evaluate `n_boards` unique 196-feature boards
    /// across `contexts`, writing `out[board * contexts.len() + ctx]`.
    ///
    /// Same-board contexts stay adjacent and are grouped into the same `MR=2`/`MR=3`
    /// tiles across layers `1..L` to exploit their high ReLU overlap.
    ///
    /// Guaranteed **0-ULP bit-identical** to calling `forward_single` on each full
    /// 200-feature `(board, context)` row independently.
    pub fn forward_cubeful_contexts_batch(
        &self,
        bases: &[f32],
        base_stride: usize,
        n_boards: usize,
        contexts: &[CubeContext],
        out: &mut [f32],
        scratch: &mut EvalScratch,
    ) {
        assert_eq!(
            self.kind(),
            EngineKind::Cubeful,
            "forward_cubeful_contexts requires a Cubeful model"
        );
        assert_eq!(self.base_input_size(), BASE_FEATURES_196);
        assert_eq!(self.input_size(), BASE_FEATURES_196 + 4);
        let n_ctx = contexts.len();
        if n_boards == 0 || n_ctx == 0 {
            return;
        }
        assert!(base_stride >= BASE_FEATURES_196);
        assert!(bases.len() >= (n_boards - 1) * base_stride + BASE_FEATURES_196);
        assert!(out.len() >= n_boards * n_ctx);

        let max_dim = self.max_padded_dim();
        let chunk_rows = chunk_rows_for_dim(max_dim);
        let boards_per_chunk = (chunk_rows / n_ctx).max(1);
        let max_rows = boards_per_chunk * n_ctx;
        scratch.ensure(max_dim, max_rows.max(boards_per_chunk));

        let mut b0 = 0usize;
        while b0 < n_boards {
            let nb = (n_boards - b0).min(boards_per_chunk);
            let b_slice = &bases[b0 * base_stride..];
            let o_slice = &mut out[b0 * n_ctx..(b0 + nb) * n_ctx];
            self.forward_cubeful_chunk(b_slice, base_stride, nb, contexts, o_slice, scratch);
            b0 += nb;
        }
    }

    /// Convenience helper: evaluate a single input row and return its scalar value
    /// (for `Prob5`, applies nested clamps and `equity5` without board sanity).
    #[inline]
    pub fn eval_scalar(&self, input: &[f32], scratch: &mut EvalScratch) -> f32 {
        let mut out = [0.0f32; 5];
        let out_dim = self.output_dim();
        self.forward_single(input, &mut out[..out_dim], scratch);
        if self.output_mode() == OutputMode::Prob5 {
            crate::prob5::prob5_postprocess(out, None).1
        } else {
            out[0]
        }
    }

    /// Convenience helper for `Prob5` models: runs forward pass, applies optional
    /// GNUbg board-sanity zeroing, nested clamps, and `equity5`.
    #[inline]
    pub fn eval_prob5(
        &self,
        input: &[f32],
        board_sanity: bool,
        scratch: &mut EvalScratch,
    ) -> ([f32; 5], f32) {
        assert_eq!(self.output_mode(), OutputMode::Prob5);
        let mut raw = [0.0f32; 5];
        self.forward_single(input, &mut raw, scratch);
        let sanity_slice = if board_sanity { Some(input) } else { None };
        crate::prob5::prob5_postprocess(raw, sanity_slice)
    }

    /// Execute one chunk of `c <= chunk_rows_for_dim(max_padded_dim)` rows through all layers.
    fn forward_chunk(
        &self,
        inputs: &[f32],
        stride: usize,
        c: usize,
        out: &mut [f32],
        scratch: &mut EvalScratch,
    ) {
        let layers = self.layers();
        let num_hidden = self.num_hidden_layers();
        let act = self.activation();

        let mut cur_buf = 0usize;
        let mut cur_ld = stride;

        for (l, layer) in layers[..num_hidden].iter().enumerate() {
            let dst_buf = l & 1;
            let dst_ld = make_non_pow2_stride(layer.out_dim_padded);
            if l == 0 {
                run_hidden_from_slice(layer, act, inputs, stride, c, dst_buf, dst_ld, 3, scratch);
            } else {
                run_hidden_pingpong(layer, act, cur_buf, cur_ld, c, dst_buf, dst_ld, 3, scratch);
            }
            cur_buf = dst_buf;
            cur_ld = dst_ld;
        }

        run_output_layer(
            &layers[num_hidden],
            self.output_mode(),
            cur_buf,
            cur_ld,
            c,
            out,
            scratch,
        );
    }

    /// Execute `nb` boards × `contexts.len()` rows with cube-only layer-0 sharing.
    fn forward_cubeful_chunk(
        &self,
        bases: &[f32],
        base_stride: usize,
        nb: usize,
        contexts: &[CubeContext],
        out: &mut [f32],
        scratch: &mut EvalScratch,
    ) {
        let n_ctx = contexts.len();
        let total_rows = nb * n_ctx;
        let layers = self.layers();
        let num_hidden = self.num_hidden_layers();
        let act = self.activation();

        let l0_ld = make_non_pow2_stride(layers[0].out_dim_padded);
        run_layer0_cubeful(
            &layers[0],
            act,
            bases,
            base_stride,
            nb,
            contexts,
            0,
            l0_ld,
            scratch,
        );

        // Keep same-board contexts grouped into the same tile across layers 1..L.
        let preferred_mr = if n_ctx.is_multiple_of(3) {
            3
        } else if n_ctx.is_multiple_of(2) {
            2
        } else {
            3
        };

        let mut cur_buf = 0usize;
        let mut cur_ld = l0_ld;
        for (idx, layer) in layers[1..num_hidden].iter().enumerate() {
            let l = idx + 1;
            let dst_buf = l & 1;
            let dst_ld = make_non_pow2_stride(layer.out_dim_padded);
            run_hidden_pingpong(
                layer,
                act,
                cur_buf,
                cur_ld,
                total_rows,
                dst_buf,
                dst_ld,
                preferred_mr,
                scratch,
            );
            cur_buf = dst_buf;
            cur_ld = dst_ld;
        }

        run_output_layer(
            &layers[num_hidden],
            self.output_mode(),
            cur_buf,
            cur_ld,
            total_rows,
            out,
            scratch,
        );
    }
}

// ============================================================================
// Branchless 4-lane NEON compression tables (pre-scaled `lane * PANEL_WIDTH`)
// ============================================================================

#[cfg(target_arch = "aarch64")]
#[repr(align(64))]
struct PackLut {
    val_shuf: [[u8; 16]; 16],
    off_scaled: [[u16; 4]; 16],
    popcnt: [usize; 16],
}

#[cfg(target_arch = "aarch64")]
const PACK_LUT: PackLut = {
    let mut val_shuf = [[0xFFu8; 16]; 16];
    let mut off_scaled = [[0u16; 4]; 16];
    let mut popcnt = [0usize; 16];
    let mut m = 0usize;
    while m < 16 {
        let mut dst = 0usize;
        let mut lane = 0usize;
        while lane < 4 {
            if (m & (1 << lane)) != 0 {
                let s = (lane * 4) as u8;
                val_shuf[m][dst * 4] = s;
                val_shuf[m][dst * 4 + 1] = s + 1;
                val_shuf[m][dst * 4 + 2] = s + 2;
                val_shuf[m][dst * 4 + 3] = s + 3;
                off_scaled[m][dst] = (lane * PANEL_WIDTH) as u16;
                dst += 1;
            }
            lane += 1;
        }
        popcnt[m] = dst;
        m += 1;
    }
    PackLut {
        val_shuf,
        off_scaled,
        popcnt,
    }
};

#[cfg(target_arch = "aarch64")]
const MASK_WEIGHTS: [u32; 4] = [1, 2, 4, 8];

/// Pack 1 row into pre-scaled `(k_off, xv)` using branchless 4-lane NEON LUT.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pack_mr1_neon(x0: *const f32, dim: usize, k_off: *mut u16, xv: *mut f32) -> usize {
    let mw = vld1q_u32(MASK_WEIGHTS.as_ptr());
    let mut len = 0usize;
    let mut k = 0usize;
    while k + 4 <= dim {
        let v0 = vld1q_f32(x0.add(k));
        let nz = vmvnq_u32(vceqzq_f32(v0));
        let m = vaddvq_u32(vandq_u32(nz, mw)) as usize;
        if m != 0 {
            let sh = vld1q_u8(PACK_LUT.val_shuf[m].as_ptr());
            let p0 = vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(v0), sh));
            vst1q_f32(xv.add(len), p0);
            let pk = vadd_u16(
                vdup_n_u16((k * PANEL_WIDTH) as u16),
                vld1_u16(PACK_LUT.off_scaled[m].as_ptr()),
            );
            vst1_u16(k_off.add(len), pk);
            len += PACK_LUT.popcnt[m];
        }
        k += 4;
    }
    while k < dim {
        let a = *x0.add(k);
        if a != 0.0 {
            *k_off.add(len) = (k * PANEL_WIDTH) as u16;
            *xv.add(len) = a;
            len += 1;
        }
        k += 1;
    }
    len
}

/// Pack 2 rows into pre-scaled `(k_off, interleaved xv[2*i..2*i+2])` via `vst2q_f32`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pack_mr2_neon(
    x0: *const f32,
    x1: *const f32,
    dim: usize,
    k_off: *mut u16,
    xv: *mut f32,
) -> usize {
    let mw = vld1q_u32(MASK_WEIGHTS.as_ptr());
    let mut len = 0usize;
    let mut k = 0usize;
    while k + 4 <= dim {
        let v0 = vld1q_f32(x0.add(k));
        let v1 = vld1q_f32(x1.add(k));
        let nz = vmvnq_u32(vandq_u32(vceqzq_f32(v0), vceqzq_f32(v1)));
        let m = vaddvq_u32(vandq_u32(nz, mw)) as usize;
        if m != 0 {
            let sh = vld1q_u8(PACK_LUT.val_shuf[m].as_ptr());
            let p0 = vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(v0), sh));
            let p1 = vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(v1), sh));
            vst2q_f32(xv.add(len * 2), float32x4x2_t(p0, p1));
            let pk = vadd_u16(
                vdup_n_u16((k * PANEL_WIDTH) as u16),
                vld1_u16(PACK_LUT.off_scaled[m].as_ptr()),
            );
            vst1_u16(k_off.add(len), pk);
            len += PACK_LUT.popcnt[m];
        }
        k += 4;
    }
    while k < dim {
        let a = *x0.add(k);
        let b = *x1.add(k);
        if a != 0.0 || b != 0.0 {
            *k_off.add(len) = (k * PANEL_WIDTH) as u16;
            *xv.add(len * 2) = a;
            *xv.add(len * 2 + 1) = b;
            len += 1;
        }
        k += 1;
    }
    len
}

/// Pack 3 rows into pre-scaled `(k_off, interleaved xv4[4*i..4*i+4])` via `vst4q_f32`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn pack_mr3_neon(
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    dim: usize,
    k_off: *mut u16,
    xv4: *mut f32,
) -> usize {
    let mw = vld1q_u32(MASK_WEIGHTS.as_ptr());
    let zero = vdupq_n_f32(0.0);
    let mut len = 0usize;
    let mut k = 0usize;
    while k + 4 <= dim {
        let v0 = vld1q_f32(x0.add(k));
        let v1 = vld1q_f32(x1.add(k));
        let v2 = vld1q_f32(x2.add(k));
        let nz = vmvnq_u32(vandq_u32(
            vandq_u32(vceqzq_f32(v0), vceqzq_f32(v1)),
            vceqzq_f32(v2),
        ));
        let m = vaddvq_u32(vandq_u32(nz, mw)) as usize;
        if m != 0 {
            let sh = vld1q_u8(PACK_LUT.val_shuf[m].as_ptr());
            let p0 = vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(v0), sh));
            let p1 = vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(v1), sh));
            let p2 = vreinterpretq_f32_u8(vqtbl1q_u8(vreinterpretq_u8_f32(v2), sh));
            vst4q_f32(xv4.add(len * 4), float32x4x4_t(p0, p1, p2, zero));
            let pk = vadd_u16(
                vdup_n_u16((k * PANEL_WIDTH) as u16),
                vld1_u16(PACK_LUT.off_scaled[m].as_ptr()),
            );
            vst1_u16(k_off.add(len), pk);
            len += PACK_LUT.popcnt[m];
        }
        k += 4;
    }
    while k < dim {
        let a = *x0.add(k);
        let b = *x1.add(k);
        let c = *x2.add(k);
        if a != 0.0 || b != 0.0 || c != 0.0 {
            *k_off.add(len) = (k * PANEL_WIDTH) as u16;
            *xv4.add(len * 4) = a;
            *xv4.add(len * 4 + 1) = b;
            *xv4.add(len * 4 + 2) = c;
            *xv4.add(len * 4 + 3) = 0.0;
            len += 1;
        }
        k += 1;
    }
    len
}

// ============================================================================
// Zero-Spill NEON Panel Microkernels (PANEL_WIDTH = 32)
// ============================================================================

/// Compile-time fused epilogue activation modes (0-ULP bit-identical to scalar).
#[cfg(target_arch = "aarch64")]
const ACT_NONE: u8 = 0;
#[cfg(target_arch = "aarch64")]
const ACT_RELU: u8 = 1;
#[cfg(target_arch = "aarch64")]
const ACT_LEAKY_RELU: u8 = 2;
#[cfg(target_arch = "aarch64")]
const ACT_HARDSIGMOID: u8 = 3;

#[cfg(target_arch = "aarch64")]
#[inline(always)]
const fn act_to_fused_mode(act: Activation) -> u8 {
    match act {
        Activation::Relu => ACT_RELU,
        Activation::LeakyRelu => ACT_LEAKY_RELU,
        Activation::Hardsigmoid => ACT_HARDSIGMOID,
        Activation::Sigmoid | Activation::Tanh => ACT_NONE,
    }
}

/// Apply fused NEON activation to one `float32x4_t` vector (0-ULP bit-identical
/// to `apply_activation_scalar`).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn apply_act_vec<const ACT: u8>(y: float32x4_t) -> float32x4_t {
    match ACT {
        ACT_RELU => vmaxq_f32(y, vdupq_n_f32(0.0)),
        ACT_LEAKY_RELU => {
            let zero = vdupq_n_f32(0.0);
            let mask = vcgtq_f32(y, zero);
            let neg = vmulq_n_f32(y, 0.01f32);
            vbslq_f32(mask, y, neg)
        }
        ACT_HARDSIGMOID => {
            // Exact IEEE-754 RNE match for `if x <= -3.0 { 0.0 } else if x >= 3.0 { 1.0 } else { x / 6.0 + 0.5 }`.
            let zero = vdupq_n_f32(0.0);
            let one = vdupq_n_f32(1.0);
            let neg_three = vdupq_n_f32(-3.0);
            let pos_three = vdupq_n_f32(3.0);
            let six = vdupq_n_f32(6.0);
            let half = vdupq_n_f32(0.5);
            let mid = vaddq_f32(vdivq_f32(y, six), half);
            let le_m3 = vcleq_f32(y, neg_three);
            let ge_p3 = vcgeq_f32(y, pos_three);
            vbslq_f32(le_m3, zero, vbslq_f32(ge_p3, one, mid))
        }
        _ => y,
    }
}

/// Dispatch helper to invoke a `const ACT: u8`-generic function from a runtime `act_mode`.
#[cfg(target_arch = "aarch64")]
macro_rules! dispatch_act {
    ($act_mode:expr, $f:ident, $($arg:expr),* $(,)?) => {{
        match $act_mode {
            ACT_RELU => $f::<ACT_RELU>($($arg),*),
            ACT_LEAKY_RELU => $f::<ACT_LEAKY_RELU>($($arg),*),
            ACT_HARDSIGMOID => $f::<ACT_HARDSIGMOID>($($arg),*),
            _ => $f::<ACT_NONE>($($arg),*),
        }
    }};
}

/// Epilogue helper: add bias, apply fused activation `ACT`, and store 32 floats.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_panel32_row<const ACT: u8>(acc: [float32x4_t; 8], bp: *const f32, dst: *mut f32) {
    macro_rules! st {
        ($i:expr, $off:expr) => {{
            let y = apply_act_vec::<ACT>(vaddq_f32(acc[$i], vld1q_f32(bp.add($off))));
            vst1q_f32(dst.add($off), y);
        }};
    }
    st!(0, 0);
    st!(1, 4);
    st!(2, 8);
    st!(3, 12);
    st!(4, 16);
    st!(5, 20);
    st!(6, 24);
    st!(7, 28);
}

/// Accumulate `MR = 1 × NV = 8` (32 outputs) from pre-scaled `k_off`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn accum_mr1_nv8_prescaled(
    wp: *const f32,
    k_off: *const u16,
    xv: *const f32,
    len: usize,
) -> [float32x4_t; 8] {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);

    let mut i = 0usize;
    while i + 4 <= len {
        let xq = vld1q_f32(xv.add(i));
        macro_rules! step {
            ($idx:expr, $lane:expr) => {{
                let p = wp.add(*k_off.add(i + $idx) as usize);
                a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(p), xq);
                a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(p.add(4)), xq);
                a2 = vfmaq_laneq_f32::<$lane>(a2, vld1q_f32(p.add(8)), xq);
                a3 = vfmaq_laneq_f32::<$lane>(a3, vld1q_f32(p.add(12)), xq);
                a4 = vfmaq_laneq_f32::<$lane>(a4, vld1q_f32(p.add(16)), xq);
                a5 = vfmaq_laneq_f32::<$lane>(a5, vld1q_f32(p.add(20)), xq);
                a6 = vfmaq_laneq_f32::<$lane>(a6, vld1q_f32(p.add(24)), xq);
                a7 = vfmaq_laneq_f32::<$lane>(a7, vld1q_f32(p.add(28)), xq);
            }};
        }
        step!(0, 0);
        step!(1, 1);
        step!(2, 2);
        step!(3, 3);
        i += 4;
    }
    while i < len {
        let x = *xv.add(i);
        let p = wp.add(*k_off.add(i) as usize);
        a0 = vfmaq_n_f32(a0, vld1q_f32(p), x);
        a1 = vfmaq_n_f32(a1, vld1q_f32(p.add(4)), x);
        a2 = vfmaq_n_f32(a2, vld1q_f32(p.add(8)), x);
        a3 = vfmaq_n_f32(a3, vld1q_f32(p.add(12)), x);
        a4 = vfmaq_n_f32(a4, vld1q_f32(p.add(16)), x);
        a5 = vfmaq_n_f32(a5, vld1q_f32(p.add(20)), x);
        a6 = vfmaq_n_f32(a6, vld1q_f32(p.add(24)), x);
        a7 = vfmaq_n_f32(a7, vld1q_f32(p.add(28)), x);
        i += 1;
    }
    [a0, a1, a2, a3, a4, a5, a6, a7]
}

/// `MR = 1 × NV = 16` (two adjacent PW=32 panels = 64 outputs, 16 accumulators, zero FMA stall).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn kern_mr1_nv16<const ACT: u8>(
    wp0: *const f32,
    wp1: *const f32,
    k_off: *const u16,
    xv: *const f32,
    len: usize,
    bp: *const f32,
    o0: *mut f32,
) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    let mut c0 = vdupq_n_f32(0.0);
    let mut c1 = vdupq_n_f32(0.0);
    let mut c2 = vdupq_n_f32(0.0);
    let mut c3 = vdupq_n_f32(0.0);
    let mut c4 = vdupq_n_f32(0.0);
    let mut c5 = vdupq_n_f32(0.0);
    let mut c6 = vdupq_n_f32(0.0);
    let mut c7 = vdupq_n_f32(0.0);

    let mut i = 0usize;
    while i + 4 <= len {
        let xq = vld1q_f32(xv.add(i));
        macro_rules! step {
            ($idx:expr, $lane:expr) => {{
                let off = *k_off.add(i + $idx) as usize;
                let p0 = wp0.add(off);
                let p1 = wp1.add(off);
                a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(p0), xq);
                a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(p0.add(4)), xq);
                a2 = vfmaq_laneq_f32::<$lane>(a2, vld1q_f32(p0.add(8)), xq);
                a3 = vfmaq_laneq_f32::<$lane>(a3, vld1q_f32(p0.add(12)), xq);
                a4 = vfmaq_laneq_f32::<$lane>(a4, vld1q_f32(p0.add(16)), xq);
                a5 = vfmaq_laneq_f32::<$lane>(a5, vld1q_f32(p0.add(20)), xq);
                a6 = vfmaq_laneq_f32::<$lane>(a6, vld1q_f32(p0.add(24)), xq);
                a7 = vfmaq_laneq_f32::<$lane>(a7, vld1q_f32(p0.add(28)), xq);
                c0 = vfmaq_laneq_f32::<$lane>(c0, vld1q_f32(p1), xq);
                c1 = vfmaq_laneq_f32::<$lane>(c1, vld1q_f32(p1.add(4)), xq);
                c2 = vfmaq_laneq_f32::<$lane>(c2, vld1q_f32(p1.add(8)), xq);
                c3 = vfmaq_laneq_f32::<$lane>(c3, vld1q_f32(p1.add(12)), xq);
                c4 = vfmaq_laneq_f32::<$lane>(c4, vld1q_f32(p1.add(16)), xq);
                c5 = vfmaq_laneq_f32::<$lane>(c5, vld1q_f32(p1.add(20)), xq);
                c6 = vfmaq_laneq_f32::<$lane>(c6, vld1q_f32(p1.add(24)), xq);
                c7 = vfmaq_laneq_f32::<$lane>(c7, vld1q_f32(p1.add(28)), xq);
            }};
        }
        step!(0, 0);
        step!(1, 1);
        step!(2, 2);
        step!(3, 3);
        i += 4;
    }
    while i < len {
        let x = *xv.add(i);
        let off = *k_off.add(i) as usize;
        let p0 = wp0.add(off);
        let p1 = wp1.add(off);
        a0 = vfmaq_n_f32(a0, vld1q_f32(p0), x);
        a1 = vfmaq_n_f32(a1, vld1q_f32(p0.add(4)), x);
        a2 = vfmaq_n_f32(a2, vld1q_f32(p0.add(8)), x);
        a3 = vfmaq_n_f32(a3, vld1q_f32(p0.add(12)), x);
        a4 = vfmaq_n_f32(a4, vld1q_f32(p0.add(16)), x);
        a5 = vfmaq_n_f32(a5, vld1q_f32(p0.add(20)), x);
        a6 = vfmaq_n_f32(a6, vld1q_f32(p0.add(24)), x);
        a7 = vfmaq_n_f32(a7, vld1q_f32(p0.add(28)), x);
        c0 = vfmaq_n_f32(c0, vld1q_f32(p1), x);
        c1 = vfmaq_n_f32(c1, vld1q_f32(p1.add(4)), x);
        c2 = vfmaq_n_f32(c2, vld1q_f32(p1.add(8)), x);
        c3 = vfmaq_n_f32(c3, vld1q_f32(p1.add(12)), x);
        c4 = vfmaq_n_f32(c4, vld1q_f32(p1.add(16)), x);
        c5 = vfmaq_n_f32(c5, vld1q_f32(p1.add(20)), x);
        c6 = vfmaq_n_f32(c6, vld1q_f32(p1.add(24)), x);
        c7 = vfmaq_n_f32(c7, vld1q_f32(p1.add(28)), x);
        i += 1;
    }

    store_panel32_row::<ACT>([a0, a1, a2, a3, a4, a5, a6, a7], bp, o0);
    store_panel32_row::<ACT>(
        [c0, c1, c2, c3, c4, c5, c6, c7],
        bp.add(PANEL_WIDTH),
        o0.add(PANEL_WIDTH),
    );
}

/// Dense `MR = 1 × NV = 8` accumulator (4× `k`-unrolled, zero packing overhead).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn accum_mr1_nv8_dense(wp: *const f32, x0: *const f32, in_dim: usize) -> [float32x4_t; 8] {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);

    let mut k = 0usize;
    let mut p = wp;
    while k + 4 <= in_dim {
        let xq = vld1q_f32(x0.add(k));
        macro_rules! step {
            ($lane:expr) => {{
                a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(p), xq);
                a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(p.add(4)), xq);
                a2 = vfmaq_laneq_f32::<$lane>(a2, vld1q_f32(p.add(8)), xq);
                a3 = vfmaq_laneq_f32::<$lane>(a3, vld1q_f32(p.add(12)), xq);
                a4 = vfmaq_laneq_f32::<$lane>(a4, vld1q_f32(p.add(16)), xq);
                a5 = vfmaq_laneq_f32::<$lane>(a5, vld1q_f32(p.add(20)), xq);
                a6 = vfmaq_laneq_f32::<$lane>(a6, vld1q_f32(p.add(24)), xq);
                a7 = vfmaq_laneq_f32::<$lane>(a7, vld1q_f32(p.add(28)), xq);
                p = p.add(PANEL_WIDTH);
            }};
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        k += 4;
    }
    while k < in_dim {
        let x = *x0.add(k);
        a0 = vfmaq_n_f32(a0, vld1q_f32(p), x);
        a1 = vfmaq_n_f32(a1, vld1q_f32(p.add(4)), x);
        a2 = vfmaq_n_f32(a2, vld1q_f32(p.add(8)), x);
        a3 = vfmaq_n_f32(a3, vld1q_f32(p.add(12)), x);
        a4 = vfmaq_n_f32(a4, vld1q_f32(p.add(16)), x);
        a5 = vfmaq_n_f32(a5, vld1q_f32(p.add(20)), x);
        a6 = vfmaq_n_f32(a6, vld1q_f32(p.add(24)), x);
        a7 = vfmaq_n_f32(a7, vld1q_f32(p.add(28)), x);
        p = p.add(PANEL_WIDTH);
        k += 1;
    }
    [a0, a1, a2, a3, a4, a5, a6, a7]
}

/// Dense `MR = 1 × NV = 16` (two adjacent PW=32 panels, 4× `k`-unrolled, zero packing overhead).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn kern_mr1_nv16_dense<const ACT: u8>(
    wp0: *const f32,
    wp1: *const f32,
    x0: *const f32,
    in_dim: usize,
    bp: *const f32,
    o0: *mut f32,
) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    let mut c0 = vdupq_n_f32(0.0);
    let mut c1 = vdupq_n_f32(0.0);
    let mut c2 = vdupq_n_f32(0.0);
    let mut c3 = vdupq_n_f32(0.0);
    let mut c4 = vdupq_n_f32(0.0);
    let mut c5 = vdupq_n_f32(0.0);
    let mut c6 = vdupq_n_f32(0.0);
    let mut c7 = vdupq_n_f32(0.0);

    let mut k = 0usize;
    let mut p0 = wp0;
    let mut p1 = wp1;
    while k + 4 <= in_dim {
        let xq = vld1q_f32(x0.add(k));
        macro_rules! step {
            ($lane:expr) => {{
                a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(p0), xq);
                a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(p0.add(4)), xq);
                a2 = vfmaq_laneq_f32::<$lane>(a2, vld1q_f32(p0.add(8)), xq);
                a3 = vfmaq_laneq_f32::<$lane>(a3, vld1q_f32(p0.add(12)), xq);
                a4 = vfmaq_laneq_f32::<$lane>(a4, vld1q_f32(p0.add(16)), xq);
                a5 = vfmaq_laneq_f32::<$lane>(a5, vld1q_f32(p0.add(20)), xq);
                a6 = vfmaq_laneq_f32::<$lane>(a6, vld1q_f32(p0.add(24)), xq);
                a7 = vfmaq_laneq_f32::<$lane>(a7, vld1q_f32(p0.add(28)), xq);
                c0 = vfmaq_laneq_f32::<$lane>(c0, vld1q_f32(p1), xq);
                c1 = vfmaq_laneq_f32::<$lane>(c1, vld1q_f32(p1.add(4)), xq);
                c2 = vfmaq_laneq_f32::<$lane>(c2, vld1q_f32(p1.add(8)), xq);
                c3 = vfmaq_laneq_f32::<$lane>(c3, vld1q_f32(p1.add(12)), xq);
                c4 = vfmaq_laneq_f32::<$lane>(c4, vld1q_f32(p1.add(16)), xq);
                c5 = vfmaq_laneq_f32::<$lane>(c5, vld1q_f32(p1.add(20)), xq);
                c6 = vfmaq_laneq_f32::<$lane>(c6, vld1q_f32(p1.add(24)), xq);
                c7 = vfmaq_laneq_f32::<$lane>(c7, vld1q_f32(p1.add(28)), xq);
                p0 = p0.add(PANEL_WIDTH);
                p1 = p1.add(PANEL_WIDTH);
            }};
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        k += 4;
    }
    while k < in_dim {
        let x = *x0.add(k);
        a0 = vfmaq_n_f32(a0, vld1q_f32(p0), x);
        a1 = vfmaq_n_f32(a1, vld1q_f32(p0.add(4)), x);
        a2 = vfmaq_n_f32(a2, vld1q_f32(p0.add(8)), x);
        a3 = vfmaq_n_f32(a3, vld1q_f32(p0.add(12)), x);
        a4 = vfmaq_n_f32(a4, vld1q_f32(p0.add(16)), x);
        a5 = vfmaq_n_f32(a5, vld1q_f32(p0.add(20)), x);
        a6 = vfmaq_n_f32(a6, vld1q_f32(p0.add(24)), x);
        a7 = vfmaq_n_f32(a7, vld1q_f32(p0.add(28)), x);
        c0 = vfmaq_n_f32(c0, vld1q_f32(p1), x);
        c1 = vfmaq_n_f32(c1, vld1q_f32(p1.add(4)), x);
        c2 = vfmaq_n_f32(c2, vld1q_f32(p1.add(8)), x);
        c3 = vfmaq_n_f32(c3, vld1q_f32(p1.add(12)), x);
        c4 = vfmaq_n_f32(c4, vld1q_f32(p1.add(16)), x);
        c5 = vfmaq_n_f32(c5, vld1q_f32(p1.add(20)), x);
        c6 = vfmaq_n_f32(c6, vld1q_f32(p1.add(24)), x);
        c7 = vfmaq_n_f32(c7, vld1q_f32(p1.add(28)), x);
        p0 = p0.add(PANEL_WIDTH);
        p1 = p1.add(PANEL_WIDTH);
        k += 1;
    }

    store_panel32_row::<ACT>([a0, a1, a2, a3, a4, a5, a6, a7], bp, o0);
    store_panel32_row::<ACT>(
        [c0, c1, c2, c3, c4, c5, c6, c7],
        bp.add(PANEL_WIDTH),
        o0.add(PANEL_WIDTH),
    );
}

/// Accumulate `MR = 2 × NV = 8` (16 accumulators, 2× `k`-unrolled, zero spills).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn accum_mr2_nv8_prescaled(
    wp: *const f32,
    k_off: *const u16,
    xv: *const f32,
    len: usize,
) -> ([float32x4_t; 8], [float32x4_t; 8]) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    let mut c0 = vdupq_n_f32(0.0);
    let mut c1 = vdupq_n_f32(0.0);
    let mut c2 = vdupq_n_f32(0.0);
    let mut c3 = vdupq_n_f32(0.0);
    let mut c4 = vdupq_n_f32(0.0);
    let mut c5 = vdupq_n_f32(0.0);
    let mut c6 = vdupq_n_f32(0.0);
    let mut c7 = vdupq_n_f32(0.0);

    let mut i = 0usize;
    while i + 2 <= len {
        let xq = vld1q_f32(xv.add(i * 2));
        let p0 = wp.add(*k_off.add(i) as usize);
        let p1 = wp.add(*k_off.add(i + 1) as usize);

        let w0 = vld1q_f32(p0);
        let w1 = vld1q_f32(p0.add(4));
        a0 = vfmaq_laneq_f32::<0>(a0, w0, xq);
        c0 = vfmaq_laneq_f32::<1>(c0, w0, xq);
        a1 = vfmaq_laneq_f32::<0>(a1, w1, xq);
        c1 = vfmaq_laneq_f32::<1>(c1, w1, xq);
        let w2 = vld1q_f32(p0.add(8));
        let w3 = vld1q_f32(p0.add(12));
        a2 = vfmaq_laneq_f32::<0>(a2, w2, xq);
        c2 = vfmaq_laneq_f32::<1>(c2, w2, xq);
        a3 = vfmaq_laneq_f32::<0>(a3, w3, xq);
        c3 = vfmaq_laneq_f32::<1>(c3, w3, xq);
        let w4 = vld1q_f32(p0.add(16));
        let w5 = vld1q_f32(p0.add(20));
        a4 = vfmaq_laneq_f32::<0>(a4, w4, xq);
        c4 = vfmaq_laneq_f32::<1>(c4, w4, xq);
        a5 = vfmaq_laneq_f32::<0>(a5, w5, xq);
        c5 = vfmaq_laneq_f32::<1>(c5, w5, xq);
        let w6 = vld1q_f32(p0.add(24));
        let w7 = vld1q_f32(p0.add(28));
        a6 = vfmaq_laneq_f32::<0>(a6, w6, xq);
        c6 = vfmaq_laneq_f32::<1>(c6, w6, xq);
        a7 = vfmaq_laneq_f32::<0>(a7, w7, xq);
        c7 = vfmaq_laneq_f32::<1>(c7, w7, xq);

        let w0 = vld1q_f32(p1);
        let w1 = vld1q_f32(p1.add(4));
        a0 = vfmaq_laneq_f32::<2>(a0, w0, xq);
        c0 = vfmaq_laneq_f32::<3>(c0, w0, xq);
        a1 = vfmaq_laneq_f32::<2>(a1, w1, xq);
        c1 = vfmaq_laneq_f32::<3>(c1, w1, xq);
        let w2 = vld1q_f32(p1.add(8));
        let w3 = vld1q_f32(p1.add(12));
        a2 = vfmaq_laneq_f32::<2>(a2, w2, xq);
        c2 = vfmaq_laneq_f32::<3>(c2, w2, xq);
        a3 = vfmaq_laneq_f32::<2>(a3, w3, xq);
        c3 = vfmaq_laneq_f32::<3>(c3, w3, xq);
        let w4 = vld1q_f32(p1.add(16));
        let w5 = vld1q_f32(p1.add(20));
        a4 = vfmaq_laneq_f32::<2>(a4, w4, xq);
        c4 = vfmaq_laneq_f32::<3>(c4, w4, xq);
        a5 = vfmaq_laneq_f32::<2>(a5, w5, xq);
        c5 = vfmaq_laneq_f32::<3>(c5, w5, xq);
        let w6 = vld1q_f32(p1.add(24));
        let w7 = vld1q_f32(p1.add(28));
        a6 = vfmaq_laneq_f32::<2>(a6, w6, xq);
        c6 = vfmaq_laneq_f32::<3>(c6, w6, xq);
        a7 = vfmaq_laneq_f32::<2>(a7, w7, xq);
        c7 = vfmaq_laneq_f32::<3>(c7, w7, xq);
        i += 2;
    }
    if i < len {
        let xd = vld1_f32(xv.add(i * 2));
        let p0 = wp.add(*k_off.add(i) as usize);
        let w0 = vld1q_f32(p0);
        let w1 = vld1q_f32(p0.add(4));
        a0 = vfmaq_lane_f32::<0>(a0, w0, xd);
        c0 = vfmaq_lane_f32::<1>(c0, w0, xd);
        a1 = vfmaq_lane_f32::<0>(a1, w1, xd);
        c1 = vfmaq_lane_f32::<1>(c1, w1, xd);
        let w2 = vld1q_f32(p0.add(8));
        let w3 = vld1q_f32(p0.add(12));
        a2 = vfmaq_lane_f32::<0>(a2, w2, xd);
        c2 = vfmaq_lane_f32::<1>(c2, w2, xd);
        a3 = vfmaq_lane_f32::<0>(a3, w3, xd);
        c3 = vfmaq_lane_f32::<1>(c3, w3, xd);
        let w4 = vld1q_f32(p0.add(16));
        let w5 = vld1q_f32(p0.add(20));
        a4 = vfmaq_lane_f32::<0>(a4, w4, xd);
        c4 = vfmaq_lane_f32::<1>(c4, w4, xd);
        a5 = vfmaq_lane_f32::<0>(a5, w5, xd);
        c5 = vfmaq_lane_f32::<1>(c5, w5, xd);
        let w6 = vld1q_f32(p0.add(24));
        let w7 = vld1q_f32(p0.add(28));
        a6 = vfmaq_lane_f32::<0>(a6, w6, xd);
        c6 = vfmaq_lane_f32::<1>(c6, w6, xd);
        a7 = vfmaq_lane_f32::<0>(a7, w7, xd);
        c7 = vfmaq_lane_f32::<1>(c7, w7, xd);
    }

    (
        [a0, a1, a2, a3, a4, a5, a6, a7],
        [c0, c1, c2, c3, c4, c5, c6, c7],
    )
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn kern_mr2_nv8<const ACT: u8>(
    wp: *const f32,
    k_off: *const u16,
    xv: *const f32,
    len: usize,
    bp: *const f32,
    o0: *mut f32,
    o1: *mut f32,
) {
    let (a, c) = accum_mr2_nv8_prescaled(wp, k_off, xv, len);
    macro_rules! ep {
        ($i:expr, $off:expr) => {{
            let b = vld1q_f32(bp.add($off));
            let y0 = apply_act_vec::<ACT>(vaddq_f32(a[$i], b));
            let y1 = apply_act_vec::<ACT>(vaddq_f32(c[$i], b));
            vst1q_f32(o0.add($off), y0);
            vst1q_f32(o1.add($off), y1);
        }};
    }
    ep!(0, 0);
    ep!(1, 4);
    ep!(2, 8);
    ep!(3, 12);
    ep!(4, 16);
    ep!(5, 20);
    ep!(6, 24);
    ep!(7, 28);
}

/// Dense fallback for `MR = 2 × NV = 8` when dense (no `k_off` indirection).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn kern_mr2_nv8_dense<const ACT: u8>(
    wp: *const f32,
    x0: *const f32,
    x1: *const f32,
    in_dim: usize,
    bp: *const f32,
    o0: *mut f32,
    o1: *mut f32,
) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    let mut c0 = vdupq_n_f32(0.0);
    let mut c1 = vdupq_n_f32(0.0);
    let mut c2 = vdupq_n_f32(0.0);
    let mut c3 = vdupq_n_f32(0.0);
    let mut c4 = vdupq_n_f32(0.0);
    let mut c5 = vdupq_n_f32(0.0);
    let mut c6 = vdupq_n_f32(0.0);
    let mut c7 = vdupq_n_f32(0.0);

    let mut k = 0usize;
    let mut p = wp;
    while k + 4 <= in_dim {
        let v0 = vld1q_f32(x0.add(k));
        let v1 = vld1q_f32(x1.add(k));
        macro_rules! step {
            ($lane:expr) => {{
                let w0 = vld1q_f32(p);
                let w1 = vld1q_f32(p.add(4));
                a0 = vfmaq_laneq_f32::<$lane>(a0, w0, v0);
                c0 = vfmaq_laneq_f32::<$lane>(c0, w0, v1);
                a1 = vfmaq_laneq_f32::<$lane>(a1, w1, v0);
                c1 = vfmaq_laneq_f32::<$lane>(c1, w1, v1);
                let w2 = vld1q_f32(p.add(8));
                let w3 = vld1q_f32(p.add(12));
                a2 = vfmaq_laneq_f32::<$lane>(a2, w2, v0);
                c2 = vfmaq_laneq_f32::<$lane>(c2, w2, v1);
                a3 = vfmaq_laneq_f32::<$lane>(a3, w3, v0);
                c3 = vfmaq_laneq_f32::<$lane>(c3, w3, v1);
                let w4 = vld1q_f32(p.add(16));
                let w5 = vld1q_f32(p.add(20));
                a4 = vfmaq_laneq_f32::<$lane>(a4, w4, v0);
                c4 = vfmaq_laneq_f32::<$lane>(c4, w4, v1);
                a5 = vfmaq_laneq_f32::<$lane>(a5, w5, v0);
                c5 = vfmaq_laneq_f32::<$lane>(c5, w5, v1);
                let w6 = vld1q_f32(p.add(24));
                let w7 = vld1q_f32(p.add(28));
                a6 = vfmaq_laneq_f32::<$lane>(a6, w6, v0);
                c6 = vfmaq_laneq_f32::<$lane>(c6, w6, v1);
                a7 = vfmaq_laneq_f32::<$lane>(a7, w7, v0);
                c7 = vfmaq_laneq_f32::<$lane>(c7, w7, v1);
                p = p.add(PANEL_WIDTH);
            }};
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        k += 4;
    }
    while k < in_dim {
        let s0 = *x0.add(k);
        let s1 = *x1.add(k);
        let w0 = vld1q_f32(p);
        let w1 = vld1q_f32(p.add(4));
        a0 = vfmaq_n_f32(a0, w0, s0);
        c0 = vfmaq_n_f32(c0, w0, s1);
        a1 = vfmaq_n_f32(a1, w1, s0);
        c1 = vfmaq_n_f32(c1, w1, s1);
        let w2 = vld1q_f32(p.add(8));
        let w3 = vld1q_f32(p.add(12));
        a2 = vfmaq_n_f32(a2, w2, s0);
        c2 = vfmaq_n_f32(c2, w2, s1);
        a3 = vfmaq_n_f32(a3, w3, s0);
        c3 = vfmaq_n_f32(c3, w3, s1);
        let w4 = vld1q_f32(p.add(16));
        let w5 = vld1q_f32(p.add(20));
        a4 = vfmaq_n_f32(a4, w4, s0);
        c4 = vfmaq_n_f32(c4, w4, s1);
        a5 = vfmaq_n_f32(a5, w5, s0);
        c5 = vfmaq_n_f32(c5, w5, s1);
        let w6 = vld1q_f32(p.add(24));
        let w7 = vld1q_f32(p.add(28));
        a6 = vfmaq_n_f32(a6, w6, s0);
        c6 = vfmaq_n_f32(c6, w6, s1);
        a7 = vfmaq_n_f32(a7, w7, s0);
        c7 = vfmaq_n_f32(c7, w7, s1);
        p = p.add(PANEL_WIDTH);
        k += 1;
    }

    macro_rules! ep {
        ($off:expr, $a:expr, $c:expr) => {{
            let b = vld1q_f32(bp.add($off));
            let y0 = apply_act_vec::<ACT>(vaddq_f32($a, b));
            let y1 = apply_act_vec::<ACT>(vaddq_f32($c, b));
            vst1q_f32(o0.add($off), y0);
            vst1q_f32(o1.add($off), y1);
        }};
    }
    ep!(0, a0, c0);
    ep!(4, a1, c1);
    ep!(8, a2, c2);
    ep!(12, a3, c3);
    ep!(16, a4, c4);
    ep!(20, a5, c5);
    ep!(24, a6, c6);
    ep!(28, a7, c7);
}

/// Accumulate `MR = 3 × NV = 8` (24 accumulators + 2 weights + 1 xv = 27 regs <= 32,
/// 2× `k`-unrolled with pre-scaled `u16` panel offsets).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn accum_mr3_nv8_prescaled(
    wp: *const f32,
    k_off: *const u16,
    xv4: *const f32,
    len: usize,
) -> ([float32x4_t; 8], [float32x4_t; 8], [float32x4_t; 8]) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    let mut c0 = vdupq_n_f32(0.0);
    let mut c1 = vdupq_n_f32(0.0);
    let mut c2 = vdupq_n_f32(0.0);
    let mut c3 = vdupq_n_f32(0.0);
    let mut c4 = vdupq_n_f32(0.0);
    let mut c5 = vdupq_n_f32(0.0);
    let mut c6 = vdupq_n_f32(0.0);
    let mut c7 = vdupq_n_f32(0.0);
    let mut d0 = vdupq_n_f32(0.0);
    let mut d1 = vdupq_n_f32(0.0);
    let mut d2 = vdupq_n_f32(0.0);
    let mut d3 = vdupq_n_f32(0.0);
    let mut d4 = vdupq_n_f32(0.0);
    let mut d5 = vdupq_n_f32(0.0);
    let mut d6 = vdupq_n_f32(0.0);
    let mut d7 = vdupq_n_f32(0.0);

    macro_rules! body {
        ($idx:expr) => {{
            let xv = vld1q_f32(xv4.add(($idx) * 4));
            let p0 = wp.add(*k_off.add($idx) as usize);
            let w0 = vld1q_f32(p0);
            let w1 = vld1q_f32(p0.add(4));
            a0 = vfmaq_laneq_f32::<0>(a0, w0, xv);
            c0 = vfmaq_laneq_f32::<1>(c0, w0, xv);
            d0 = vfmaq_laneq_f32::<2>(d0, w0, xv);
            a1 = vfmaq_laneq_f32::<0>(a1, w1, xv);
            c1 = vfmaq_laneq_f32::<1>(c1, w1, xv);
            d1 = vfmaq_laneq_f32::<2>(d1, w1, xv);
            let w2 = vld1q_f32(p0.add(8));
            let w3 = vld1q_f32(p0.add(12));
            a2 = vfmaq_laneq_f32::<0>(a2, w2, xv);
            c2 = vfmaq_laneq_f32::<1>(c2, w2, xv);
            d2 = vfmaq_laneq_f32::<2>(d2, w2, xv);
            a3 = vfmaq_laneq_f32::<0>(a3, w3, xv);
            c3 = vfmaq_laneq_f32::<1>(c3, w3, xv);
            d3 = vfmaq_laneq_f32::<2>(d3, w3, xv);
            let w4 = vld1q_f32(p0.add(16));
            let w5 = vld1q_f32(p0.add(20));
            a4 = vfmaq_laneq_f32::<0>(a4, w4, xv);
            c4 = vfmaq_laneq_f32::<1>(c4, w4, xv);
            d4 = vfmaq_laneq_f32::<2>(d4, w4, xv);
            a5 = vfmaq_laneq_f32::<0>(a5, w5, xv);
            c5 = vfmaq_laneq_f32::<1>(c5, w5, xv);
            d5 = vfmaq_laneq_f32::<2>(d5, w5, xv);
            let w6 = vld1q_f32(p0.add(24));
            let w7 = vld1q_f32(p0.add(28));
            a6 = vfmaq_laneq_f32::<0>(a6, w6, xv);
            c6 = vfmaq_laneq_f32::<1>(c6, w6, xv);
            d6 = vfmaq_laneq_f32::<2>(d6, w6, xv);
            a7 = vfmaq_laneq_f32::<0>(a7, w7, xv);
            c7 = vfmaq_laneq_f32::<1>(c7, w7, xv);
            d7 = vfmaq_laneq_f32::<2>(d7, w7, xv);
        }};
    }

    let mut i = 0usize;
    while i + 2 <= len {
        body!(i);
        body!(i + 1);
        i += 2;
    }
    if i < len {
        body!(i);
    }

    (
        [a0, a1, a2, a3, a4, a5, a6, a7],
        [c0, c1, c2, c3, c4, c5, c6, c7],
        [d0, d1, d2, d3, d4, d5, d6, d7],
    )
}

/// Zero-spill `MR = 3 × NV = 8` (24 accumulators + 2 weights + 1 xv = 27 regs <= 32,
/// 2× `k`-unrolled with pre-scaled `u16` panel offsets).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn kern_mr3_nv8<const ACT: u8>(
    wp: *const f32,
    k_off: *const u16,
    xv4: *const f32,
    len: usize,
    bp: *const f32,
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
) {
    let (a, c, d) = accum_mr3_nv8_prescaled(wp, k_off, xv4, len);
    macro_rules! ep {
        ($i:expr, $off:expr) => {{
            let b = vld1q_f32(bp.add($off));
            let y0 = apply_act_vec::<ACT>(vaddq_f32(a[$i], b));
            let y1 = apply_act_vec::<ACT>(vaddq_f32(c[$i], b));
            let y2 = apply_act_vec::<ACT>(vaddq_f32(d[$i], b));
            vst1q_f32(o0.add($off), y0);
            vst1q_f32(o1.add($off), y1);
            vst1q_f32(o2.add($off), y2);
        }};
    }
    ep!(0, 0);
    ep!(1, 4);
    ep!(2, 8);
    ep!(3, 12);
    ep!(4, 16);
    ep!(5, 20);
    ep!(6, 24);
    ep!(7, 28);
}

/// Dense fallback for `MR = 3 × NV = 8` when dense (no `k_off` indirection).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn kern_mr3_nv8_dense<const ACT: u8>(
    wp: *const f32,
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    in_dim: usize,
    bp: *const f32,
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut a4 = vdupq_n_f32(0.0);
    let mut a5 = vdupq_n_f32(0.0);
    let mut a6 = vdupq_n_f32(0.0);
    let mut a7 = vdupq_n_f32(0.0);
    let mut c0 = vdupq_n_f32(0.0);
    let mut c1 = vdupq_n_f32(0.0);
    let mut c2 = vdupq_n_f32(0.0);
    let mut c3 = vdupq_n_f32(0.0);
    let mut c4 = vdupq_n_f32(0.0);
    let mut c5 = vdupq_n_f32(0.0);
    let mut c6 = vdupq_n_f32(0.0);
    let mut c7 = vdupq_n_f32(0.0);
    let mut d0 = vdupq_n_f32(0.0);
    let mut d1 = vdupq_n_f32(0.0);
    let mut d2 = vdupq_n_f32(0.0);
    let mut d3 = vdupq_n_f32(0.0);
    let mut d4 = vdupq_n_f32(0.0);
    let mut d5 = vdupq_n_f32(0.0);
    let mut d6 = vdupq_n_f32(0.0);
    let mut d7 = vdupq_n_f32(0.0);

    let mut k = 0usize;
    let mut p = wp;
    while k + 4 <= in_dim {
        let v0 = vld1q_f32(x0.add(k));
        let v1 = vld1q_f32(x1.add(k));
        let v2 = vld1q_f32(x2.add(k));
        macro_rules! step {
            ($lane:expr) => {{
                let w0 = vld1q_f32(p);
                let w1 = vld1q_f32(p.add(4));
                a0 = vfmaq_laneq_f32::<$lane>(a0, w0, v0);
                c0 = vfmaq_laneq_f32::<$lane>(c0, w0, v1);
                d0 = vfmaq_laneq_f32::<$lane>(d0, w0, v2);
                a1 = vfmaq_laneq_f32::<$lane>(a1, w1, v0);
                c1 = vfmaq_laneq_f32::<$lane>(c1, w1, v1);
                d1 = vfmaq_laneq_f32::<$lane>(d1, w1, v2);
                let w2 = vld1q_f32(p.add(8));
                let w3 = vld1q_f32(p.add(12));
                a2 = vfmaq_laneq_f32::<$lane>(a2, w2, v0);
                c2 = vfmaq_laneq_f32::<$lane>(c2, w2, v1);
                d2 = vfmaq_laneq_f32::<$lane>(d2, w2, v2);
                a3 = vfmaq_laneq_f32::<$lane>(a3, w3, v0);
                c3 = vfmaq_laneq_f32::<$lane>(c3, w3, v1);
                d3 = vfmaq_laneq_f32::<$lane>(d3, w3, v2);
                let w4 = vld1q_f32(p.add(16));
                let w5 = vld1q_f32(p.add(20));
                a4 = vfmaq_laneq_f32::<$lane>(a4, w4, v0);
                c4 = vfmaq_laneq_f32::<$lane>(c4, w4, v1);
                d4 = vfmaq_laneq_f32::<$lane>(d4, w4, v2);
                a5 = vfmaq_laneq_f32::<$lane>(a5, w5, v0);
                c5 = vfmaq_laneq_f32::<$lane>(c5, w5, v1);
                d5 = vfmaq_laneq_f32::<$lane>(d5, w5, v2);
                let w6 = vld1q_f32(p.add(24));
                let w7 = vld1q_f32(p.add(28));
                a6 = vfmaq_laneq_f32::<$lane>(a6, w6, v0);
                c6 = vfmaq_laneq_f32::<$lane>(c6, w6, v1);
                d6 = vfmaq_laneq_f32::<$lane>(d6, w6, v2);
                a7 = vfmaq_laneq_f32::<$lane>(a7, w7, v0);
                c7 = vfmaq_laneq_f32::<$lane>(c7, w7, v1);
                d7 = vfmaq_laneq_f32::<$lane>(d7, w7, v2);
                p = p.add(PANEL_WIDTH);
            }};
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        k += 4;
    }
    while k < in_dim {
        let s0 = *x0.add(k);
        let s1 = *x1.add(k);
        let s2 = *x2.add(k);
        let w0 = vld1q_f32(p);
        let w1 = vld1q_f32(p.add(4));
        a0 = vfmaq_n_f32(a0, w0, s0);
        c0 = vfmaq_n_f32(c0, w0, s1);
        d0 = vfmaq_n_f32(d0, w0, s2);
        a1 = vfmaq_n_f32(a1, w1, s0);
        c1 = vfmaq_n_f32(c1, w1, s1);
        d1 = vfmaq_n_f32(d1, w1, s2);
        let w2 = vld1q_f32(p.add(8));
        let w3 = vld1q_f32(p.add(12));
        a2 = vfmaq_n_f32(a2, w2, s0);
        c2 = vfmaq_n_f32(c2, w2, s1);
        d2 = vfmaq_n_f32(d2, w2, s2);
        a3 = vfmaq_n_f32(a3, w3, s0);
        c3 = vfmaq_n_f32(c3, w3, s1);
        d3 = vfmaq_n_f32(d3, w3, s2);
        let w4 = vld1q_f32(p.add(16));
        let w5 = vld1q_f32(p.add(20));
        a4 = vfmaq_n_f32(a4, w4, s0);
        c4 = vfmaq_n_f32(c4, w4, s1);
        d4 = vfmaq_n_f32(d4, w4, s2);
        a5 = vfmaq_n_f32(a5, w5, s0);
        c5 = vfmaq_n_f32(c5, w5, s1);
        d5 = vfmaq_n_f32(d5, w5, s2);
        let w6 = vld1q_f32(p.add(24));
        let w7 = vld1q_f32(p.add(28));
        a6 = vfmaq_n_f32(a6, w6, s0);
        c6 = vfmaq_n_f32(c6, w6, s1);
        d6 = vfmaq_n_f32(d6, w6, s2);
        a7 = vfmaq_n_f32(a7, w7, s0);
        c7 = vfmaq_n_f32(c7, w7, s1);
        d7 = vfmaq_n_f32(d7, w7, s2);
        p = p.add(PANEL_WIDTH);
        k += 1;
    }

    macro_rules! ep {
        ($off:expr, $a:expr, $c:expr, $d:expr) => {{
            let b = vld1q_f32(bp.add($off));
            let y0 = apply_act_vec::<ACT>(vaddq_f32($a, b));
            let y1 = apply_act_vec::<ACT>(vaddq_f32($c, b));
            let y2 = apply_act_vec::<ACT>(vaddq_f32($d, b));
            vst1q_f32(o0.add($off), y0);
            vst1q_f32(o1.add($off), y1);
            vst1q_f32(o2.add($off), y2);
        }};
    }
    ep!(0, a0, c0, d0);
    ep!(4, a1, c1, d1);
    ep!(8, a2, c2, d2);
    ep!(12, a3, c3, d3);
    ep!(16, a4, c4, d4);
    ep!(20, a5, c5, d5);
    ep!(24, a6, c6, d6);
    ep!(28, a7, c7, d7);
}

/// Helper for `kern_mr6_nv4_dense`: computes 16 outputs (4 NEON vectors, one half-panel)
/// across 6 rows in strictly ascending `k` order (24 accs + 6 input vecs + 1 weight = 31 regs).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
unsafe fn kern_mr6_nv4_half_dense<const ACT: u8>(
    wp_half: *const f32,
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    x3: *const f32,
    x4: *const f32,
    x5: *const f32,
    in_dim: usize,
    bp_half: *const f32,
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
    o3: *mut f32,
    o4: *mut f32,
    o5: *mut f32,
) {
    let mut a0 = vdupq_n_f32(0.0);
    let mut a1 = vdupq_n_f32(0.0);
    let mut a2 = vdupq_n_f32(0.0);
    let mut a3 = vdupq_n_f32(0.0);
    let mut b0 = vdupq_n_f32(0.0);
    let mut b1 = vdupq_n_f32(0.0);
    let mut b2 = vdupq_n_f32(0.0);
    let mut b3 = vdupq_n_f32(0.0);
    let mut c0 = vdupq_n_f32(0.0);
    let mut c1 = vdupq_n_f32(0.0);
    let mut c2 = vdupq_n_f32(0.0);
    let mut c3 = vdupq_n_f32(0.0);
    let mut d0 = vdupq_n_f32(0.0);
    let mut d1 = vdupq_n_f32(0.0);
    let mut d2 = vdupq_n_f32(0.0);
    let mut d3 = vdupq_n_f32(0.0);
    let mut e0 = vdupq_n_f32(0.0);
    let mut e1 = vdupq_n_f32(0.0);
    let mut e2 = vdupq_n_f32(0.0);
    let mut e3 = vdupq_n_f32(0.0);
    let mut f0 = vdupq_n_f32(0.0);
    let mut f1 = vdupq_n_f32(0.0);
    let mut f2 = vdupq_n_f32(0.0);
    let mut f3 = vdupq_n_f32(0.0);

    let mut k = 0usize;
    let mut p = wp_half;
    while k + 4 <= in_dim {
        let v0 = vld1q_f32(x0.add(k));
        let v1 = vld1q_f32(x1.add(k));
        let v2 = vld1q_f32(x2.add(k));
        let v3 = vld1q_f32(x3.add(k));
        let v4 = vld1q_f32(x4.add(k));
        let v5 = vld1q_f32(x5.add(k));
        macro_rules! step {
            ($lane:expr) => {{
                let w = vld1q_f32(p);
                a0 = vfmaq_laneq_f32::<$lane>(a0, w, v0);
                b0 = vfmaq_laneq_f32::<$lane>(b0, w, v1);
                c0 = vfmaq_laneq_f32::<$lane>(c0, w, v2);
                d0 = vfmaq_laneq_f32::<$lane>(d0, w, v3);
                e0 = vfmaq_laneq_f32::<$lane>(e0, w, v4);
                f0 = vfmaq_laneq_f32::<$lane>(f0, w, v5);

                let w = vld1q_f32(p.add(4));
                a1 = vfmaq_laneq_f32::<$lane>(a1, w, v0);
                b1 = vfmaq_laneq_f32::<$lane>(b1, w, v1);
                c1 = vfmaq_laneq_f32::<$lane>(c1, w, v2);
                d1 = vfmaq_laneq_f32::<$lane>(d1, w, v3);
                e1 = vfmaq_laneq_f32::<$lane>(e1, w, v4);
                f1 = vfmaq_laneq_f32::<$lane>(f1, w, v5);

                let w = vld1q_f32(p.add(8));
                a2 = vfmaq_laneq_f32::<$lane>(a2, w, v0);
                b2 = vfmaq_laneq_f32::<$lane>(b2, w, v1);
                c2 = vfmaq_laneq_f32::<$lane>(c2, w, v2);
                d2 = vfmaq_laneq_f32::<$lane>(d2, w, v3);
                e2 = vfmaq_laneq_f32::<$lane>(e2, w, v4);
                f2 = vfmaq_laneq_f32::<$lane>(f2, w, v5);

                let w = vld1q_f32(p.add(12));
                a3 = vfmaq_laneq_f32::<$lane>(a3, w, v0);
                b3 = vfmaq_laneq_f32::<$lane>(b3, w, v1);
                c3 = vfmaq_laneq_f32::<$lane>(c3, w, v2);
                d3 = vfmaq_laneq_f32::<$lane>(d3, w, v3);
                e3 = vfmaq_laneq_f32::<$lane>(e3, w, v4);
                f3 = vfmaq_laneq_f32::<$lane>(f3, w, v5);

                p = p.add(PANEL_WIDTH);
            }};
        }
        step!(0);
        step!(1);
        step!(2);
        step!(3);
        k += 4;
    }
    while k < in_dim {
        let s0 = *x0.add(k);
        let s1 = *x1.add(k);
        let s2 = *x2.add(k);
        let s3 = *x3.add(k);
        let s4 = *x4.add(k);
        let s5 = *x5.add(k);
        let w = vld1q_f32(p);
        a0 = vfmaq_n_f32(a0, w, s0);
        b0 = vfmaq_n_f32(b0, w, s1);
        c0 = vfmaq_n_f32(c0, w, s2);
        d0 = vfmaq_n_f32(d0, w, s3);
        e0 = vfmaq_n_f32(e0, w, s4);
        f0 = vfmaq_n_f32(f0, w, s5);
        let w = vld1q_f32(p.add(4));
        a1 = vfmaq_n_f32(a1, w, s0);
        b1 = vfmaq_n_f32(b1, w, s1);
        c1 = vfmaq_n_f32(c1, w, s2);
        d1 = vfmaq_n_f32(d1, w, s3);
        e1 = vfmaq_n_f32(e1, w, s4);
        f1 = vfmaq_n_f32(f1, w, s5);
        let w = vld1q_f32(p.add(8));
        a2 = vfmaq_n_f32(a2, w, s0);
        b2 = vfmaq_n_f32(b2, w, s1);
        c2 = vfmaq_n_f32(c2, w, s2);
        d2 = vfmaq_n_f32(d2, w, s3);
        e2 = vfmaq_n_f32(e2, w, s4);
        f2 = vfmaq_n_f32(f2, w, s5);
        let w = vld1q_f32(p.add(12));
        a3 = vfmaq_n_f32(a3, w, s0);
        b3 = vfmaq_n_f32(b3, w, s1);
        c3 = vfmaq_n_f32(c3, w, s2);
        d3 = vfmaq_n_f32(d3, w, s3);
        e3 = vfmaq_n_f32(e3, w, s4);
        f3 = vfmaq_n_f32(f3, w, s5);
        p = p.add(PANEL_WIDTH);
        k += 1;
    }

    macro_rules! ep {
        ($off:expr, $a:expr, $b:expr, $c:expr, $d:expr, $e:expr, $f:expr) => {{
            let bv = vld1q_f32(bp_half.add($off));
            vst1q_f32(o0.add($off), apply_act_vec::<ACT>(vaddq_f32($a, bv)));
            vst1q_f32(o1.add($off), apply_act_vec::<ACT>(vaddq_f32($b, bv)));
            vst1q_f32(o2.add($off), apply_act_vec::<ACT>(vaddq_f32($c, bv)));
            vst1q_f32(o3.add($off), apply_act_vec::<ACT>(vaddq_f32($d, bv)));
            vst1q_f32(o4.add($off), apply_act_vec::<ACT>(vaddq_f32($e, bv)));
            vst1q_f32(o5.add($off), apply_act_vec::<ACT>(vaddq_f32($f, bv)));
        }};
    }
    ep!(0, a0, b0, c0, d0, e0, f0);
    ep!(4, a1, b1, c1, d1, e1, f1);
    ep!(8, a2, b2, c2, d2, e2, f2);
    ep!(12, a3, b3, c3, d3, e3, f3);
}

/// Zero-spill dense `MR = 6 × NV = 4` (2-half panel = 32 outputs, 6.0 FMAs per weight load,
/// cutting weight read traffic by 50% vs `MR = 3 × NV = 8` while preserving 0-ULP order).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn kern_mr6_nv4_dense<const ACT: u8>(
    wp: *const f32,
    x0: *const f32,
    x1: *const f32,
    x2: *const f32,
    x3: *const f32,
    x4: *const f32,
    x5: *const f32,
    in_dim: usize,
    bp: *const f32,
    o0: *mut f32,
    o1: *mut f32,
    o2: *mut f32,
    o3: *mut f32,
    o4: *mut f32,
    o5: *mut f32,
) {
    kern_mr6_nv4_half_dense::<ACT>(
        wp, x0, x1, x2, x3, x4, x5, in_dim, bp, o0, o1, o2, o3, o4, o5,
    );
    kern_mr6_nv4_half_dense::<ACT>(
        wp.add(16),
        x0,
        x1,
        x2,
        x3,
        x4,
        x5,
        in_dim,
        bp.add(16),
        o0.add(16),
        o1.add(16),
        o2.add(16),
        o3.add(16),
        o4.add(16),
        o5.add(16),
    );
}

// ============================================================================
// Hidden Layer Drivers
// ============================================================================

/// Compute `(n_mr3, n_mr2, n_mr1)` tile counts covering `c` rows with zero `MR=1` tails
/// whenever `c >= 2`.
#[cfg(target_arch = "aarch64")]
#[inline]
fn decompose_tiles(c: usize, preferred_mr: usize) -> (usize, usize, usize) {
    if c == 1 {
        return (0, 0, 1);
    }
    if preferred_mr == 2 {
        return (0, c / 2, c % 2);
    }
    match c % 3 {
        0 => (c / 3, 0, 0),
        2 => (c / 3, 1, 0),
        _ => ((c - 4) / 3, 2, 0), // c >= 4 and c % 3 == 1
    }
}

#[allow(clippy::too_many_arguments)]
fn run_hidden_from_slice(
    layer: &Layer,
    act: Activation,
    src_slice: &[f32],
    src_ld: usize,
    c: usize,
    dst_buf: usize,
    dst_ld: usize,
    preferred_mr: usize,
    scratch: &mut EvalScratch,
) {
    #[cfg(target_arch = "aarch64")]
    if layer.in_dim <= MAX_PRESCALED_IN_DIM {
        let dst_ptr = scratch.buf[dst_buf].as_mut_ptr();
        unsafe {
            run_hidden_neon_core(
                layer,
                act,
                false,
                false,
                src_slice.as_ptr(),
                src_ld,
                dst_ptr,
                dst_ld,
                c,
                preferred_mr,
                &mut scratch.k_off,
                &mut scratch.xv,
                &mut scratch.tile_off,
                &mut scratch.tile_len,
            );
        }
        return;
    }

    run_hidden_scalar(layer, act, src_slice, src_ld, c, dst_buf, dst_ld, scratch);
}

#[allow(clippy::too_many_arguments)]
fn run_hidden_pingpong(
    layer: &Layer,
    act: Activation,
    src_buf: usize,
    src_ld: usize,
    c: usize,
    dst_buf: usize,
    dst_ld: usize,
    preferred_mr: usize,
    scratch: &mut EvalScratch,
) {
    debug_assert_ne!(src_buf, dst_buf);
    #[cfg(target_arch = "aarch64")]
    if layer.in_dim <= MAX_PRESCALED_IN_DIM {
        let (src_slice, dst_slice) = split_aligned_pair_mut(&mut scratch.buf, src_buf, dst_buf);
        unsafe {
            run_hidden_neon_core(
                layer,
                act,
                act != Activation::Relu,
                true,
                src_slice.as_ptr(),
                src_ld,
                dst_slice.as_mut_ptr(),
                dst_ld,
                c,
                preferred_mr,
                &mut scratch.k_off,
                &mut scratch.xv,
                &mut scratch.tile_off,
                &mut scratch.tile_len,
            );
        }
        return;
    }

    let tmp = scratch.buf[src_buf].as_slice().to_vec();
    run_hidden_scalar(layer, act, &tmp, src_ld, c, dst_buf, dst_ld, scratch);
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_hidden_dense_neon(
    layer: &Layer,
    act_mode: u8,
    src: *const f32,
    src_ld: usize,
    dst: *mut f32,
    dst_ld: usize,
    c: usize,
) {
    let in_dim = layer.in_dim;
    let w_base = layer.w_panels.as_ptr();
    let b_base = layer.bias.as_ptr();
    let p_stride = layer.panel_stride();

    if c == 1 {
        let mut p = 0usize;
        while p + 2 <= layer.num_panels {
            let wp0 = w_base.add(p * p_stride);
            let wp1 = w_base.add((p + 1) * p_stride);
            let bp = b_base.add(p * PANEL_WIDTH);
            let out_p = dst.add(p * PANEL_WIDTH);
            dispatch_act!(
                act_mode,
                kern_mr1_nv16_dense,
                wp0,
                wp1,
                src,
                in_dim,
                bp,
                out_p
            );
            p += 2;
        }
        if p < layer.num_panels {
            let wp = w_base.add(p * p_stride);
            let bp = b_base.add(p * PANEL_WIDTH);
            let acc = accum_mr1_nv8_dense(wp, src, in_dim);
            dispatch_act!(
                act_mode,
                store_panel32_row,
                acc,
                bp,
                dst.add(p * PANEL_WIDTH)
            );
        }
        return;
    }

    // Use zero-spill MR=6 × NV=4 when 1 panel fits comfortably in L1D (`in_dim <= 768`),
    // falling back to MR=3 × NV=8 for the 0..5 remainder rows or wider panels.
    let n6 = if in_dim <= 768 { c / 6 } else { 0 };
    let rem_base = n6 * 6;
    let rem = c - rem_base;
    let (n3, n2, n1) = if rem == 0 {
        (0, 0, 0)
    } else {
        decompose_tiles(rem, 3)
    };
    let base_r2 = rem_base + n3 * 3;

    for p in 0..layer.num_panels {
        let wp = w_base.add(p * p_stride);
        let bp = b_base.add(p * PANEL_WIDTH);
        let p_out = p * PANEL_WIDTH;

        for ti in 0..n6 {
            let r = ti * 6;
            dispatch_act!(
                act_mode,
                kern_mr6_nv4_dense,
                wp,
                src.add(r * src_ld),
                src.add((r + 1) * src_ld),
                src.add((r + 2) * src_ld),
                src.add((r + 3) * src_ld),
                src.add((r + 4) * src_ld),
                src.add((r + 5) * src_ld),
                in_dim,
                bp,
                dst.add(r * dst_ld + p_out),
                dst.add((r + 1) * dst_ld + p_out),
                dst.add((r + 2) * dst_ld + p_out),
                dst.add((r + 3) * dst_ld + p_out),
                dst.add((r + 4) * dst_ld + p_out),
                dst.add((r + 5) * dst_ld + p_out),
            );
        }

        for ti in 0..n3 {
            let r = rem_base + ti * 3;
            let x0 = src.add(r * src_ld);
            let x1 = src.add((r + 1) * src_ld);
            let x2 = src.add((r + 2) * src_ld);
            let o0 = dst.add(r * dst_ld + p_out);
            let o1 = dst.add((r + 1) * dst_ld + p_out);
            let o2 = dst.add((r + 2) * dst_ld + p_out);
            dispatch_act!(
                act_mode,
                kern_mr3_nv8_dense,
                wp,
                x0,
                x1,
                x2,
                in_dim,
                bp,
                o0,
                o1,
                o2
            );
        }

        for ti in 0..n2 {
            let r = base_r2 + ti * 2;
            let x0 = src.add(r * src_ld);
            let x1 = src.add((r + 1) * src_ld);
            let o0 = dst.add(r * dst_ld + p_out);
            let o1 = dst.add((r + 1) * dst_ld + p_out);
            dispatch_act!(act_mode, kern_mr2_nv8_dense, wp, x0, x1, in_dim, bp, o0, o1);
        }

        if n1 == 1 {
            let r = base_r2 + n2 * 2;
            let acc = accum_mr1_nv8_dense(wp, src.add(r * src_ld), in_dim);
            dispatch_act!(
                act_mode,
                store_panel32_row,
                acc,
                bp,
                dst.add(r * dst_ld + p_out)
            );
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_hidden_neon_core(
    layer: &Layer,
    act: Activation,
    src_is_dense: bool,
    allow_dense_probe: bool,
    src: *const f32,
    src_ld: usize,
    dst: *mut f32,
    dst_ld: usize,
    c: usize,
    preferred_mr: usize,
    k_off: &mut [u16],
    xv: &mut AlignedF32Buf,
    tile_off: &mut [usize],
    tile_len: &mut [usize],
) {
    let act_mode = act_to_fused_mode(act);
    let in_dim = layer.in_dim;
    let dense_thresh = (3 * in_dim) / 4;
    let (n3, n2, n1) = decompose_tiles(c, preferred_mr);

    let w_base = layer.w_panels.as_ptr();
    let b_base = layer.bias.as_ptr();
    let p_stride = layer.panel_stride();

    let mut run_dense = src_is_dense;

    if !run_dense {
        // 1. Pack sparse union k-lists for all tiles contiguously.
        //    On hidden layers `l >= 1`, probe the first 2 MR=3 tiles: if both exceed
        //    `dense_thresh`, skip packing the remaining tiles and run the dense path.
        let k_ptr = k_off.as_mut_ptr();
        let xv_ptr = xv.as_mut_ptr();
        let mut off = 0usize;
        let mut row = 0usize;
        let mut t = 0usize;

        if allow_dense_probe && n3 >= 4 {
            for _ in 0..2 {
                tile_off[t] = off;
                let len = pack_mr3_neon(
                    src.add(row * src_ld),
                    src.add((row + 1) * src_ld),
                    src.add((row + 2) * src_ld),
                    in_dim,
                    k_ptr.add(off),
                    xv_ptr.add(off * 4),
                );
                tile_len[t] = len;
                off += len + TILE_PACK_PAD;
                row += 3;
                t += 1;
            }
            if tile_len[0] > dense_thresh && tile_len[1] > dense_thresh {
                run_dense = true;
            }
        }

        if !run_dense {
            while t < n3 {
                tile_off[t] = off;
                let len = pack_mr3_neon(
                    src.add(row * src_ld),
                    src.add((row + 1) * src_ld),
                    src.add((row + 2) * src_ld),
                    in_dim,
                    k_ptr.add(off),
                    xv_ptr.add(off * 4),
                );
                tile_len[t] = len;
                off += len + TILE_PACK_PAD;
                row += 3;
                t += 1;
            }
            let mr2_xv_base = off * 4;
            let mut off2 = 0usize;
            for _ in 0..n2 {
                tile_off[t] = off;
                let len = pack_mr2_neon(
                    src.add(row * src_ld),
                    src.add((row + 1) * src_ld),
                    in_dim,
                    k_ptr.add(off),
                    xv_ptr.add(mr2_xv_base + off2 * 2),
                );
                tile_len[t] = len;
                let adv = (len + TILE_PACK_PAD + 1) & !1;
                off += adv;
                off2 += adv;
                row += 2;
                t += 1;
            }
            let mr1_xv_base = mr2_xv_base + off2 * 2;
            let mut off1 = 0usize;
            for _ in 0..n1 {
                tile_off[t] = off;
                let len = pack_mr1_neon(
                    src.add(row * src_ld),
                    in_dim,
                    k_ptr.add(off),
                    xv_ptr.add(mr1_xv_base + off1),
                );
                tile_len[t] = len;
                let adv = (len + TILE_PACK_PAD + 3) & !3;
                off += adv;
                off1 += adv;
                row += 1;
                t += 1;
            }
            debug_assert_eq!(row, c);

            // 2. Panel-outer, tile-inner GEMM + fused bias + fused activation.
            if n3 == 0 && n2 == 0 && n1 == 1 {
                // Fast single-row path: MR=1 x NV=16 (2 panels simultaneously = 16 accs).
                let to = tile_off[0];
                let len = tile_len[0];
                let mut p = 0usize;
                while p + 2 <= layer.num_panels {
                    let wp0 = w_base.add(p * p_stride);
                    let wp1 = w_base.add((p + 1) * p_stride);
                    let bp = b_base.add(p * PANEL_WIDTH);
                    let out_p = dst.add(p * PANEL_WIDTH);
                    dispatch_act!(
                        act_mode,
                        kern_mr1_nv16,
                        wp0,
                        wp1,
                        k_ptr.add(to),
                        xv_ptr.add(mr1_xv_base),
                        len,
                        bp,
                        out_p,
                    );
                    p += 2;
                }
                if p < layer.num_panels {
                    let wp = w_base.add(p * p_stride);
                    let bp = b_base.add(p * PANEL_WIDTH);
                    let acc =
                        accum_mr1_nv8_prescaled(wp, k_ptr.add(to), xv_ptr.add(mr1_xv_base), len);
                    dispatch_act!(
                        act_mode,
                        store_panel32_row,
                        acc,
                        bp,
                        dst.add(p * PANEL_WIDTH),
                    );
                }
            } else {
                for p in 0..layer.num_panels {
                    let wp = w_base.add(p * p_stride);
                    let bp = b_base.add(p * PANEL_WIDTH);
                    let p_out = p * PANEL_WIDTH;

                    // MR=3 tiles
                    for ti in 0..n3 {
                        let r = ti * 3;
                        let to = tile_off[ti];
                        let len = tile_len[ti];
                        let o0 = dst.add(r * dst_ld + p_out);
                        let o1 = dst.add((r + 1) * dst_ld + p_out);
                        let o2 = dst.add((r + 2) * dst_ld + p_out);
                        if len > dense_thresh {
                            let x0 = src.add(r * src_ld);
                            let x1 = src.add((r + 1) * src_ld);
                            let x2 = src.add((r + 2) * src_ld);
                            dispatch_act!(
                                act_mode,
                                kern_mr3_nv8_dense,
                                wp,
                                x0,
                                x1,
                                x2,
                                in_dim,
                                bp,
                                o0,
                                o1,
                                o2,
                            );
                        } else {
                            dispatch_act!(
                                act_mode,
                                kern_mr3_nv8,
                                wp,
                                k_ptr.add(to),
                                xv_ptr.add(to * 4),
                                len,
                                bp,
                                o0,
                                o1,
                                o2,
                            );
                        }
                    }

                    // MR=2 tiles
                    let base_r2 = n3 * 3;
                    let mut cur_off2 = 0usize;
                    for ti in 0..n2 {
                        let t_idx = n3 + ti;
                        let r = base_r2 + ti * 2;
                        let to = tile_off[t_idx];
                        let len = tile_len[t_idx];
                        let o0 = dst.add(r * dst_ld + p_out);
                        let o1 = dst.add((r + 1) * dst_ld + p_out);
                        if len > dense_thresh {
                            let x0 = src.add(r * src_ld);
                            let x1 = src.add((r + 1) * src_ld);
                            dispatch_act!(
                                act_mode,
                                kern_mr2_nv8_dense,
                                wp,
                                x0,
                                x1,
                                in_dim,
                                bp,
                                o0,
                                o1,
                            );
                        } else {
                            dispatch_act!(
                                act_mode,
                                kern_mr2_nv8,
                                wp,
                                k_ptr.add(to),
                                xv_ptr.add(mr2_xv_base + cur_off2 * 2),
                                len,
                                bp,
                                o0,
                                o1,
                            );
                        }
                        cur_off2 += (len + TILE_PACK_PAD + 1) & !1;
                    }

                    // Optional MR=1 tail (only when `preferred_mr == 2` and `c` is odd)
                    if n1 == 1 {
                        let t_idx = n3 + n2;
                        let r = base_r2 + n2 * 2;
                        let to = tile_off[t_idx];
                        let len = tile_len[t_idx];
                        let acc = accum_mr1_nv8_prescaled(
                            wp,
                            k_ptr.add(to),
                            xv_ptr.add(mr1_xv_base),
                            len,
                        );
                        dispatch_act!(
                            act_mode,
                            store_panel32_row,
                            acc,
                            bp,
                            dst.add(r * dst_ld + p_out),
                        );
                    }
                }
            }
        }
    }

    if run_dense {
        run_hidden_dense_neon(layer, act_mode, src, src_ld, dst, dst_ld, c);
    }

    // 3. Apply transcendental activation (`Sigmoid`/`Tanh`) on `0..out_dim`.
    //    `Relu`, `LeakyRelu`, and `Hardsigmoid` were already fused in NEON above.
    if act_mode == ACT_NONE {
        for r in 0..c {
            let row_slice = std::slice::from_raw_parts_mut(dst.add(r * dst_ld), layer.out_dim);
            apply_activation_slice(row_slice, act);
        }
    }
}

/// Layer-0 cubeful sharing: computes `0..196` once per board (using `MR=3`/`MR=2` across
/// boards via `decompose_tiles(nb, 3)`), then adds active cube columns (`196 + persp`,
/// optional `199`) + bias + fused activation for each context in ascending `k` order.
#[allow(clippy::too_many_arguments)]
fn run_layer0_cubeful(
    layer0: &Layer,
    act: Activation,
    bases: &[f32],
    base_stride: usize,
    nb: usize,
    contexts: &[CubeContext],
    dst_buf: usize,
    dst_ld: usize,
    scratch: &mut EvalScratch,
) {
    let n_ctx = contexts.len();

    #[cfg(target_arch = "aarch64")]
    {
        let act_mode = act_to_fused_mode(act);
        let k_ptr = scratch.k_off.as_mut_ptr();
        let xv_ptr = scratch.xv.as_mut_ptr();
        let dst = scratch.buf[dst_buf].as_mut_ptr();
        let b_ptr = bases.as_ptr();
        let (n3, n2, n1) = decompose_tiles(nb, 3);

        unsafe {
            // Pack `0..196` for MR=3 triples, MR=2 pairs, and optional single board (only when nb == 1).
            let mut off = 0usize;
            let mut row = 0usize;
            let mut t = 0usize;

            for _ in 0..n3 {
                scratch.tile_off[t] = off;
                let len = pack_mr3_neon(
                    b_ptr.add(row * base_stride),
                    b_ptr.add((row + 1) * base_stride),
                    b_ptr.add((row + 2) * base_stride),
                    BASE_FEATURES_196,
                    k_ptr.add(off),
                    xv_ptr.add(off * 4),
                );
                scratch.tile_len[t] = len;
                off += len + TILE_PACK_PAD;
                row += 3;
                t += 1;
            }
            let mr2_xv_base = off * 4;
            let mut off2 = 0usize;
            for _ in 0..n2 {
                scratch.tile_off[t] = off;
                let len = pack_mr2_neon(
                    b_ptr.add(row * base_stride),
                    b_ptr.add((row + 1) * base_stride),
                    BASE_FEATURES_196,
                    k_ptr.add(off),
                    xv_ptr.add(mr2_xv_base + off2 * 2),
                );
                scratch.tile_len[t] = len;
                let adv = (len + TILE_PACK_PAD + 1) & !1;
                off += adv;
                off2 += adv;
                row += 2;
                t += 1;
            }
            let mr1_xv_base = mr2_xv_base + off2 * 2;
            let mr1_off = off;
            let mr1_len = if n1 == 1 {
                pack_mr1_neon(
                    b_ptr.add(row * base_stride),
                    BASE_FEATURES_196,
                    k_ptr.add(mr1_off),
                    xv_ptr.add(mr1_xv_base),
                )
            } else {
                0
            };

            let w_base = layer0.w_panels.as_ptr();
            let bias_base = layer0.bias.as_ptr();
            let p_stride = layer0.panel_stride();
            let base_b2 = n3 * 3;

            for p in 0..layer0.num_panels {
                let panel_ptr = w_base.add(p * p_stride);
                let base_out = p * PANEL_WIDTH;
                let bias_ptr = bias_base.add(base_out);
                let w_ica = panel_ptr.add((BASE_FEATURES_196 + 3) * PANEL_WIDTH);

                // MR=3 board triples
                for ti in 0..n3 {
                    let to = scratch.tile_off[ti];
                    let len = scratch.tile_len[ti];
                    let (acc0, acc1, acc2) =
                        accum_mr3_nv8_prescaled(panel_ptr, k_ptr.add(to), xv_ptr.add(to * 4), len);

                    let b0 = ti * 3;
                    let b1 = b0 + 1;
                    let b2 = b0 + 2;
                    for (ci, ctx) in contexts.iter().enumerate() {
                        let wp = panel_ptr
                            .add((BASE_FEATURES_196 + ctx.perspective as usize) * PANEL_WIDTH);
                        let mut a0 = acc0;
                        let mut a1 = acc1;
                        let mut a2 = acc2;
                        for v in 0..8 {
                            let wv = vld1q_f32(wp.add(v * 4));
                            a0[v] = vfmaq_n_f32(a0[v], wv, 1.0);
                            a1[v] = vfmaq_n_f32(a1[v], wv, 1.0);
                            a2[v] = vfmaq_n_f32(a2[v], wv, 1.0);
                        }
                        if ctx.is_cube_action {
                            for v in 0..8 {
                                let wi = vld1q_f32(w_ica.add(v * 4));
                                a0[v] = vfmaq_n_f32(a0[v], wi, 1.0);
                                a1[v] = vfmaq_n_f32(a1[v], wi, 1.0);
                                a2[v] = vfmaq_n_f32(a2[v], wi, 1.0);
                            }
                        }
                        let o0 = dst.add((b0 * n_ctx + ci) * dst_ld + base_out);
                        let o1 = dst.add((b1 * n_ctx + ci) * dst_ld + base_out);
                        let o2 = dst.add((b2 * n_ctx + ci) * dst_ld + base_out);
                        dispatch_act!(act_mode, store_panel32_row, a0, bias_ptr, o0);
                        dispatch_act!(act_mode, store_panel32_row, a1, bias_ptr, o1);
                        dispatch_act!(act_mode, store_panel32_row, a2, bias_ptr, o2);
                    }
                }

                // MR=2 board pairs (0, 1, or 2 pairs)
                let mut cur_off2 = 0usize;
                for ti in 0..n2 {
                    let t_idx = n3 + ti;
                    let to = scratch.tile_off[t_idx];
                    let len = scratch.tile_len[t_idx];
                    let (acc0, acc1) = accum_mr2_nv8_prescaled(
                        panel_ptr,
                        k_ptr.add(to),
                        xv_ptr.add(mr2_xv_base + cur_off2 * 2),
                        len,
                    );
                    cur_off2 += (len + TILE_PACK_PAD + 1) & !1;

                    let b0 = base_b2 + ti * 2;
                    let b1 = b0 + 1;
                    for (ci, ctx) in contexts.iter().enumerate() {
                        let wp = panel_ptr
                            .add((BASE_FEATURES_196 + ctx.perspective as usize) * PANEL_WIDTH);
                        let mut a0 = acc0;
                        let mut a1 = acc1;
                        for v in 0..8 {
                            let wv = vld1q_f32(wp.add(v * 4));
                            a0[v] = vfmaq_n_f32(a0[v], wv, 1.0);
                            a1[v] = vfmaq_n_f32(a1[v], wv, 1.0);
                        }
                        if ctx.is_cube_action {
                            for v in 0..8 {
                                let wi = vld1q_f32(w_ica.add(v * 4));
                                a0[v] = vfmaq_n_f32(a0[v], wi, 1.0);
                                a1[v] = vfmaq_n_f32(a1[v], wi, 1.0);
                            }
                        }
                        let o0 = dst.add((b0 * n_ctx + ci) * dst_ld + base_out);
                        let o1 = dst.add((b1 * n_ctx + ci) * dst_ld + base_out);
                        dispatch_act!(act_mode, store_panel32_row, a0, bias_ptr, o0);
                        dispatch_act!(act_mode, store_panel32_row, a1, bias_ptr, o1);
                    }
                }

                // Single board (`nb == 1`)
                if n1 == 1 {
                    let b_last = base_b2 + n2 * 2;
                    let base_acc = accum_mr1_nv8_prescaled(
                        panel_ptr,
                        k_ptr.add(mr1_off),
                        xv_ptr.add(mr1_xv_base),
                        mr1_len,
                    );
                    for (ci, ctx) in contexts.iter().enumerate() {
                        let wp = panel_ptr
                            .add((BASE_FEATURES_196 + ctx.perspective as usize) * PANEL_WIDTH);
                        let mut a = base_acc;
                        for (v, slot) in a.iter_mut().enumerate() {
                            *slot = vfmaq_n_f32(*slot, vld1q_f32(wp.add(v * 4)), 1.0);
                        }
                        if ctx.is_cube_action {
                            for (v, slot) in a.iter_mut().enumerate() {
                                *slot = vfmaq_n_f32(*slot, vld1q_f32(w_ica.add(v * 4)), 1.0);
                            }
                        }
                        let o = dst.add((b_last * n_ctx + ci) * dst_ld + base_out);
                        dispatch_act!(act_mode, store_panel32_row, a, bias_ptr, o);
                    }
                }
            }

            if act_mode == ACT_NONE {
                let total_rows = nb * n_ctx;
                for r in 0..total_rows {
                    let row_slice =
                        std::slice::from_raw_parts_mut(dst.add(r * dst_ld), layer0.out_dim);
                    apply_activation_slice(row_slice, act);
                }
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        let out_buf = scratch.buf[dst_buf].as_mut_slice();
        for b in 0..nb {
            let base = &bases[b * base_stride..b * base_stride + BASE_FEATURES_196];
            for (ci, ctx) in contexts.iter().enumerate() {
                let r = b * n_ctx + ci;
                let dst_row = &mut out_buf[r * dst_ld..r * dst_ld + layer0.out_dim];
                for (j, slot) in dst_row.iter_mut().enumerate() {
                    let p = j / PANEL_WIDTH;
                    let lane = j % PANEL_WIDTH;
                    let panel_base = p * layer0.panel_stride();
                    let mut acc = 0.0f32;
                    for (k, &x) in base.iter().enumerate() {
                        if x != 0.0 {
                            acc = layer0.w_panels[panel_base + k * PANEL_WIDTH + lane]
                                .mul_add(x, acc);
                        }
                    }
                    let col_p = BASE_FEATURES_196 + ctx.perspective as usize;
                    acc =
                        layer0.w_panels[panel_base + col_p * PANEL_WIDTH + lane].mul_add(1.0, acc);
                    if ctx.is_cube_action {
                        let col_i = BASE_FEATURES_196 + 3;
                        acc = layer0.w_panels[panel_base + col_i * PANEL_WIDTH + lane]
                            .mul_add(1.0, acc);
                    }
                    *slot = apply_activation_scalar(acc + layer0.bias[j], act);
                }
            }
        }
    }
}

// ============================================================================
// Output Layer (0-ULP ascending `k` order)
// ============================================================================

fn run_output_layer(
    layer: &Layer,
    mode: OutputMode,
    src_buf: usize,
    src_ld: usize,
    c: usize,
    out: &mut [f32],
    scratch: &EvalScratch,
) {
    let src = scratch.buf[src_buf].as_slice();
    let in_dim = layer.in_dim;
    let apply_sig = mode != OutputMode::Equity;

    if layer.out_dim == 1 {
        let w = layer.w_compact.as_ptr();
        let bias = layer.bias[0];
        let src_ptr = src.as_ptr();

        #[cfg(target_arch = "aarch64")]
        unsafe {
            let bias_v = vdupq_n_f32(bias);
            let mut r = 0usize;

            macro_rules! load_trn4x4 {
                ($p0:expr, $p1:expr, $p2:expr, $p3:expr, $k:expr) => {{
                    let v0 = vld1q_f32($p0.add($k));
                    let v1 = vld1q_f32($p1.add($k));
                    let v2 = vld1q_f32($p2.add($k));
                    let v3 = vld1q_f32($p3.add($k));
                    let t0 = vtrn1q_f32(v0, v1);
                    let t1 = vtrn2q_f32(v0, v1);
                    let t2 = vtrn1q_f32(v2, v3);
                    let t3 = vtrn2q_f32(v2, v3);
                    (
                        vreinterpretq_f32_f64(vtrn1q_f64(
                            vreinterpretq_f64_f32(t0),
                            vreinterpretq_f64_f32(t2),
                        )),
                        vreinterpretq_f32_f64(vtrn1q_f64(
                            vreinterpretq_f64_f32(t1),
                            vreinterpretq_f64_f32(t3),
                        )),
                        vreinterpretq_f32_f64(vtrn2q_f64(
                            vreinterpretq_f64_f32(t0),
                            vreinterpretq_f64_f32(t2),
                        )),
                        vreinterpretq_f32_f64(vtrn2q_f64(
                            vreinterpretq_f64_f32(t1),
                            vreinterpretq_f64_f32(t3),
                        )),
                    )
                }};
            }

            // Process 16 rows (4 × MR=4 -> 4 independent FMA chains) per pass to saturate
            // M4's 4 NEON FMA pipes while keeping strictly ascending `k = 0..in_dim` order.
            while r + 16 <= c {
                let r0 = src_ptr.add(r * src_ld);
                let r1 = src_ptr.add((r + 1) * src_ld);
                let r2 = src_ptr.add((r + 2) * src_ld);
                let r3 = src_ptr.add((r + 3) * src_ld);
                let r4 = src_ptr.add((r + 4) * src_ld);
                let r5 = src_ptr.add((r + 5) * src_ld);
                let r6 = src_ptr.add((r + 6) * src_ld);
                let r7 = src_ptr.add((r + 7) * src_ld);
                let r8 = src_ptr.add((r + 8) * src_ld);
                let r9 = src_ptr.add((r + 9) * src_ld);
                let r10 = src_ptr.add((r + 10) * src_ld);
                let r11 = src_ptr.add((r + 11) * src_ld);
                let r12 = src_ptr.add((r + 12) * src_ld);
                let r13 = src_ptr.add((r + 13) * src_ld);
                let r14 = src_ptr.add((r + 14) * src_ld);
                let r15 = src_ptr.add((r + 15) * src_ld);
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                let mut acc2 = vdupq_n_f32(0.0);
                let mut acc3 = vdupq_n_f32(0.0);
                let mut k = 0usize;
                while k + 4 <= in_dim {
                    let wv = vld1q_f32(w.add(k));
                    let (c0, c1, c2, c3) = load_trn4x4!(r0, r1, r2, r3, k);
                    let (d0, d1, d2, d3) = load_trn4x4!(r4, r5, r6, r7, k);
                    let (e0, e1, e2, e3) = load_trn4x4!(r8, r9, r10, r11, k);
                    let (f0, f1, f2, f3) = load_trn4x4!(r12, r13, r14, r15, k);

                    acc0 = vfmaq_laneq_f32::<0>(acc0, c0, wv);
                    acc1 = vfmaq_laneq_f32::<0>(acc1, d0, wv);
                    acc2 = vfmaq_laneq_f32::<0>(acc2, e0, wv);
                    acc3 = vfmaq_laneq_f32::<0>(acc3, f0, wv);

                    acc0 = vfmaq_laneq_f32::<1>(acc0, c1, wv);
                    acc1 = vfmaq_laneq_f32::<1>(acc1, d1, wv);
                    acc2 = vfmaq_laneq_f32::<1>(acc2, e1, wv);
                    acc3 = vfmaq_laneq_f32::<1>(acc3, f1, wv);

                    acc0 = vfmaq_laneq_f32::<2>(acc0, c2, wv);
                    acc1 = vfmaq_laneq_f32::<2>(acc1, d2, wv);
                    acc2 = vfmaq_laneq_f32::<2>(acc2, e2, wv);
                    acc3 = vfmaq_laneq_f32::<2>(acc3, f2, wv);

                    acc0 = vfmaq_laneq_f32::<3>(acc0, c3, wv);
                    acc1 = vfmaq_laneq_f32::<3>(acc1, d3, wv);
                    acc2 = vfmaq_laneq_f32::<3>(acc2, e3, wv);
                    acc3 = vfmaq_laneq_f32::<3>(acc3, f3, wv);
                    k += 4;
                }
                while k < in_dim {
                    let wk = *w.add(k);
                    let x0 = [*r0.add(k), *r1.add(k), *r2.add(k), *r3.add(k)];
                    let x1 = [*r4.add(k), *r5.add(k), *r6.add(k), *r7.add(k)];
                    let x2 = [*r8.add(k), *r9.add(k), *r10.add(k), *r11.add(k)];
                    let x3 = [*r12.add(k), *r13.add(k), *r14.add(k), *r15.add(k)];
                    acc0 = vfmaq_n_f32(acc0, vld1q_f32(x0.as_ptr()), wk);
                    acc1 = vfmaq_n_f32(acc1, vld1q_f32(x1.as_ptr()), wk);
                    acc2 = vfmaq_n_f32(acc2, vld1q_f32(x2.as_ptr()), wk);
                    acc3 = vfmaq_n_f32(acc3, vld1q_f32(x3.as_ptr()), wk);
                    k += 1;
                }
                let mut tmp = [0.0f32; 16];
                vst1q_f32(tmp.as_mut_ptr(), vaddq_f32(acc0, bias_v));
                vst1q_f32(tmp.as_mut_ptr().add(4), vaddq_f32(acc1, bias_v));
                vst1q_f32(tmp.as_mut_ptr().add(8), vaddq_f32(acc2, bias_v));
                vst1q_f32(tmp.as_mut_ptr().add(12), vaddq_f32(acc3, bias_v));
                if apply_sig {
                    for i in 0..16 {
                        out[r + i] = sigmoid(tmp[i]);
                    }
                } else {
                    out[r..r + 16].copy_from_slice(&tmp);
                }
                r += 16;
            }

            // MR=8 tail (2 × MR=4)
            while r + 8 <= c {
                let r0 = src_ptr.add(r * src_ld);
                let r1 = src_ptr.add((r + 1) * src_ld);
                let r2 = src_ptr.add((r + 2) * src_ld);
                let r3 = src_ptr.add((r + 3) * src_ld);
                let r4 = src_ptr.add((r + 4) * src_ld);
                let r5 = src_ptr.add((r + 5) * src_ld);
                let r6 = src_ptr.add((r + 6) * src_ld);
                let r7 = src_ptr.add((r + 7) * src_ld);
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                let mut k = 0usize;
                while k + 4 <= in_dim {
                    let wv = vld1q_f32(w.add(k));
                    let (c0, c1, c2, c3) = load_trn4x4!(r0, r1, r2, r3, k);
                    let (d0, d1, d2, d3) = load_trn4x4!(r4, r5, r6, r7, k);

                    acc0 = vfmaq_laneq_f32::<0>(acc0, c0, wv);
                    acc1 = vfmaq_laneq_f32::<0>(acc1, d0, wv);
                    acc0 = vfmaq_laneq_f32::<1>(acc0, c1, wv);
                    acc1 = vfmaq_laneq_f32::<1>(acc1, d1, wv);
                    acc0 = vfmaq_laneq_f32::<2>(acc0, c2, wv);
                    acc1 = vfmaq_laneq_f32::<2>(acc1, d2, wv);
                    acc0 = vfmaq_laneq_f32::<3>(acc0, c3, wv);
                    acc1 = vfmaq_laneq_f32::<3>(acc1, d3, wv);
                    k += 4;
                }
                while k < in_dim {
                    let wk = *w.add(k);
                    let x0 = [*r0.add(k), *r1.add(k), *r2.add(k), *r3.add(k)];
                    let x1 = [*r4.add(k), *r5.add(k), *r6.add(k), *r7.add(k)];
                    acc0 = vfmaq_n_f32(acc0, vld1q_f32(x0.as_ptr()), wk);
                    acc1 = vfmaq_n_f32(acc1, vld1q_f32(x1.as_ptr()), wk);
                    k += 1;
                }
                let mut tmp = [0.0f32; 8];
                vst1q_f32(tmp.as_mut_ptr(), vaddq_f32(acc0, bias_v));
                vst1q_f32(tmp.as_mut_ptr().add(4), vaddq_f32(acc1, bias_v));
                if apply_sig {
                    for i in 0..8 {
                        out[r + i] = sigmoid(tmp[i]);
                    }
                } else {
                    out[r..r + 8].copy_from_slice(&tmp);
                }
                r += 8;
            }

            // MR=4 tail
            while r + 4 <= c {
                let r0 = src_ptr.add(r * src_ld);
                let r1 = src_ptr.add((r + 1) * src_ld);
                let r2 = src_ptr.add((r + 2) * src_ld);
                let r3 = src_ptr.add((r + 3) * src_ld);
                let mut acc = vdupq_n_f32(0.0);
                let mut k = 0usize;
                while k + 4 <= in_dim {
                    let wv = vld1q_f32(w.add(k));
                    let (c0, c1, c2, c3) = load_trn4x4!(r0, r1, r2, r3, k);
                    acc = vfmaq_laneq_f32::<0>(acc, c0, wv);
                    acc = vfmaq_laneq_f32::<1>(acc, c1, wv);
                    acc = vfmaq_laneq_f32::<2>(acc, c2, wv);
                    acc = vfmaq_laneq_f32::<3>(acc, c3, wv);
                    k += 4;
                }
                while k < in_dim {
                    let wk = *w.add(k);
                    let x0 = [*r0.add(k), *r1.add(k), *r2.add(k), *r3.add(k)];
                    acc = vfmaq_n_f32(acc, vld1q_f32(x0.as_ptr()), wk);
                    k += 1;
                }
                let mut tmp = [0.0f32; 4];
                vst1q_f32(tmp.as_mut_ptr(), vaddq_f32(acc, bias_v));
                if apply_sig {
                    for i in 0..4 {
                        out[r + i] = sigmoid(tmp[i]);
                    }
                } else {
                    out[r..r + 4].copy_from_slice(&tmp);
                }
                r += 4;
            }

            // Remaining 0..3 rows (branchless 4× k-unrolled scalar FMA)
            while r < c {
                let row = src_ptr.add(r * src_ld);
                let mut acc = 0.0f32;
                let mut k = 0usize;
                while k + 4 <= in_dim {
                    acc = (*w.add(k)).mul_add(*row.add(k), acc);
                    acc = (*w.add(k + 1)).mul_add(*row.add(k + 1), acc);
                    acc = (*w.add(k + 2)).mul_add(*row.add(k + 2), acc);
                    acc = (*w.add(k + 3)).mul_add(*row.add(k + 3), acc);
                    k += 4;
                }
                while k < in_dim {
                    acc = (*w.add(k)).mul_add(*row.add(k), acc);
                    k += 1;
                }
                let y = acc + bias;
                out[r] = if apply_sig { sigmoid(y) } else { y };
                r += 1;
            }
        }

        #[cfg(not(target_arch = "aarch64"))]
        for (r, slot) in out.iter_mut().take(c).enumerate() {
            unsafe {
                let row = src_ptr.add(r * src_ld);
                let mut acc = 0.0f32;
                for k in 0..in_dim {
                    acc = (*w.add(k)).mul_add(*row.add(k), acc);
                }
                let y = acc + bias;
                *slot = if apply_sig { sigmoid(y) } else { y };
            }
        }
        return;
    }

    debug_assert!(layer.out_dim <= 8 && layer.compact_stride == 8);
    let out_dim = layer.out_dim;
    let w = layer.w_compact.as_slice();
    let bias = layer.bias.as_slice();

    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            let b0 = vld1q_f32(bias.as_ptr());
            let b1 = vld1q_f32(bias.as_ptr().add(4));
            let w_ptr = w.as_ptr();
            let src_ptr = src.as_ptr();

            let mut r = 0usize;
            // Branchless MR=6 across rows (12 independent accs): saturates M4's 4 FMA pipes
            // × 3-cycle latency while reusing each weight pair `(w0, w1)` 6× in strictly ascending `k`.
            while r + 6 <= c {
                let r0 = src_ptr.add(r * src_ld);
                let r1 = src_ptr.add((r + 1) * src_ld);
                let r2 = src_ptr.add((r + 2) * src_ld);
                let r3 = src_ptr.add((r + 3) * src_ld);
                let r4 = src_ptr.add((r + 4) * src_ld);
                let r5 = src_ptr.add((r + 5) * src_ld);
                let mut a00 = vdupq_n_f32(0.0);
                let mut a01 = vdupq_n_f32(0.0);
                let mut a10 = vdupq_n_f32(0.0);
                let mut a11 = vdupq_n_f32(0.0);
                let mut a20 = vdupq_n_f32(0.0);
                let mut a21 = vdupq_n_f32(0.0);
                let mut a30 = vdupq_n_f32(0.0);
                let mut a31 = vdupq_n_f32(0.0);
                let mut a40 = vdupq_n_f32(0.0);
                let mut a41 = vdupq_n_f32(0.0);
                let mut a50 = vdupq_n_f32(0.0);
                let mut a51 = vdupq_n_f32(0.0);

                let mut k = 0usize;
                let mut wk = w_ptr;
                while k + 4 <= in_dim {
                    let xv0 = vld1q_f32(r0.add(k));
                    let xv1 = vld1q_f32(r1.add(k));
                    let xv2 = vld1q_f32(r2.add(k));
                    let xv3 = vld1q_f32(r3.add(k));
                    let xv4 = vld1q_f32(r4.add(k));
                    let xv5 = vld1q_f32(r5.add(k));
                    macro_rules! step {
                        ($lane:expr) => {{
                            let w0 = vld1q_f32(wk);
                            let w1 = vld1q_f32(wk.add(4));
                            a00 = vfmaq_laneq_f32::<$lane>(a00, w0, xv0);
                            a01 = vfmaq_laneq_f32::<$lane>(a01, w1, xv0);
                            a10 = vfmaq_laneq_f32::<$lane>(a10, w0, xv1);
                            a11 = vfmaq_laneq_f32::<$lane>(a11, w1, xv1);
                            a20 = vfmaq_laneq_f32::<$lane>(a20, w0, xv2);
                            a21 = vfmaq_laneq_f32::<$lane>(a21, w1, xv2);
                            a30 = vfmaq_laneq_f32::<$lane>(a30, w0, xv3);
                            a31 = vfmaq_laneq_f32::<$lane>(a31, w1, xv3);
                            a40 = vfmaq_laneq_f32::<$lane>(a40, w0, xv4);
                            a41 = vfmaq_laneq_f32::<$lane>(a41, w1, xv4);
                            a50 = vfmaq_laneq_f32::<$lane>(a50, w0, xv5);
                            a51 = vfmaq_laneq_f32::<$lane>(a51, w1, xv5);
                            wk = wk.add(8);
                        }};
                    }
                    step!(0);
                    step!(1);
                    step!(2);
                    step!(3);
                    k += 4;
                }
                while k < in_dim {
                    let w0 = vld1q_f32(wk);
                    let w1 = vld1q_f32(wk.add(4));
                    let x0 = *r0.add(k);
                    let x1 = *r1.add(k);
                    let x2 = *r2.add(k);
                    let x3 = *r3.add(k);
                    let x4 = *r4.add(k);
                    let x5 = *r5.add(k);
                    a00 = vfmaq_n_f32(a00, w0, x0);
                    a01 = vfmaq_n_f32(a01, w1, x0);
                    a10 = vfmaq_n_f32(a10, w0, x1);
                    a11 = vfmaq_n_f32(a11, w1, x1);
                    a20 = vfmaq_n_f32(a20, w0, x2);
                    a21 = vfmaq_n_f32(a21, w1, x2);
                    a30 = vfmaq_n_f32(a30, w0, x3);
                    a31 = vfmaq_n_f32(a31, w1, x3);
                    a40 = vfmaq_n_f32(a40, w0, x4);
                    a41 = vfmaq_n_f32(a41, w1, x4);
                    a50 = vfmaq_n_f32(a50, w0, x5);
                    a51 = vfmaq_n_f32(a51, w1, x5);
                    wk = wk.add(8);
                    k += 1;
                }

                let rows = [
                    (a00, a01),
                    (a10, a11),
                    (a20, a21),
                    (a30, a31),
                    (a40, a41),
                    (a50, a51),
                ];
                for (ri, (lo, hi)) in rows.into_iter().enumerate() {
                    let mut tmp = [0.0f32; 8];
                    vst1q_f32(tmp.as_mut_ptr(), vaddq_f32(lo, b0));
                    vst1q_f32(tmp.as_mut_ptr().add(4), vaddq_f32(hi, b1));
                    let dst = &mut out[(r + ri) * out_dim..(r + ri + 1) * out_dim];
                    for j in 0..out_dim {
                        dst[j] = if apply_sig { sigmoid(tmp[j]) } else { tmp[j] };
                    }
                }
                r += 6;
            }

            // MR=2 tail (4 accs, reuses `(w0, w1)` 2×)
            while r + 2 <= c {
                let r0 = src_ptr.add(r * src_ld);
                let r1 = src_ptr.add((r + 1) * src_ld);
                let mut a00 = vdupq_n_f32(0.0);
                let mut a01 = vdupq_n_f32(0.0);
                let mut a10 = vdupq_n_f32(0.0);
                let mut a11 = vdupq_n_f32(0.0);
                let mut k = 0usize;
                let mut wk = w_ptr;
                while k + 4 <= in_dim {
                    let xv0 = vld1q_f32(r0.add(k));
                    let xv1 = vld1q_f32(r1.add(k));
                    macro_rules! step {
                        ($lane:expr) => {{
                            let w0 = vld1q_f32(wk);
                            let w1 = vld1q_f32(wk.add(4));
                            a00 = vfmaq_laneq_f32::<$lane>(a00, w0, xv0);
                            a01 = vfmaq_laneq_f32::<$lane>(a01, w1, xv0);
                            a10 = vfmaq_laneq_f32::<$lane>(a10, w0, xv1);
                            a11 = vfmaq_laneq_f32::<$lane>(a11, w1, xv1);
                            wk = wk.add(8);
                        }};
                    }
                    step!(0);
                    step!(1);
                    step!(2);
                    step!(3);
                    k += 4;
                }
                while k < in_dim {
                    let w0 = vld1q_f32(wk);
                    let w1 = vld1q_f32(wk.add(4));
                    let x0 = *r0.add(k);
                    let x1 = *r1.add(k);
                    a00 = vfmaq_n_f32(a00, w0, x0);
                    a01 = vfmaq_n_f32(a01, w1, x0);
                    a10 = vfmaq_n_f32(a10, w0, x1);
                    a11 = vfmaq_n_f32(a11, w1, x1);
                    wk = wk.add(8);
                    k += 1;
                }
                for (ri, (lo, hi)) in [(a00, a01), (a10, a11)].into_iter().enumerate() {
                    let mut tmp = [0.0f32; 8];
                    vst1q_f32(tmp.as_mut_ptr(), vaddq_f32(lo, b0));
                    vst1q_f32(tmp.as_mut_ptr().add(4), vaddq_f32(hi, b1));
                    let dst = &mut out[(r + ri) * out_dim..(r + ri + 1) * out_dim];
                    for j in 0..out_dim {
                        dst[j] = if apply_sig { sigmoid(tmp[j]) } else { tmp[j] };
                    }
                }
                r += 2;
            }

            // Remaining 0..1 row (branchless 4× k-unrolled NEON)
            while r < c {
                let row = src_ptr.add(r * src_ld);
                let mut a0 = vdupq_n_f32(0.0);
                let mut a1 = vdupq_n_f32(0.0);
                let mut k = 0usize;
                let mut wk = w_ptr;
                while k + 4 <= in_dim {
                    let xv = vld1q_f32(row.add(k));
                    macro_rules! step {
                        ($lane:expr) => {{
                            a0 = vfmaq_laneq_f32::<$lane>(a0, vld1q_f32(wk), xv);
                            a1 = vfmaq_laneq_f32::<$lane>(a1, vld1q_f32(wk.add(4)), xv);
                            wk = wk.add(8);
                        }};
                    }
                    step!(0);
                    step!(1);
                    step!(2);
                    step!(3);
                    k += 4;
                }
                while k < in_dim {
                    let x = *row.add(k);
                    a0 = vfmaq_n_f32(a0, vld1q_f32(wk), x);
                    a1 = vfmaq_n_f32(a1, vld1q_f32(wk.add(4)), x);
                    wk = wk.add(8);
                    k += 1;
                }
                let mut tmp = [0.0f32; 8];
                vst1q_f32(tmp.as_mut_ptr(), vaddq_f32(a0, b0));
                vst1q_f32(tmp.as_mut_ptr().add(4), vaddq_f32(a1, b1));
                let dst = &mut out[r * out_dim..(r + 1) * out_dim];
                for j in 0..out_dim {
                    dst[j] = if apply_sig { sigmoid(tmp[j]) } else { tmp[j] };
                }
                r += 1;
            }
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        for r in 0..c {
            let row = &src[r * src_ld..r * src_ld + in_dim];
            let mut acc = [0.0f32; 8];
            for (k, &x) in row.iter().enumerate() {
                if x != 0.0 {
                    for j in 0..out_dim {
                        acc[j] = w[k * 8 + j].mul_add(x, acc[j]);
                    }
                }
            }
            let dst = &mut out[r * out_dim..(r + 1) * out_dim];
            for j in 0..out_dim {
                let y = acc[j] + bias[j];
                dst[j] = if apply_sig { sigmoid(y) } else { y };
            }
        }
    }
}

// ============================================================================
// Portable Scalar Fallback (non-aarch64 or `in_dim > 2047`)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn run_hidden_scalar(
    layer: &Layer,
    act: Activation,
    src: &[f32],
    src_ld: usize,
    c: usize,
    dst_buf: usize,
    dst_ld: usize,
    scratch: &mut EvalScratch,
) {
    let out_buf = scratch.buf[dst_buf].as_mut_slice();
    for r in 0..c {
        let in_row = &src[r * src_ld..r * src_ld + layer.in_dim];
        let out_row = &mut out_buf[r * dst_ld..r * dst_ld + layer.out_dim];
        for (j, slot) in out_row.iter_mut().enumerate() {
            let p = j / PANEL_WIDTH;
            let lane = j % PANEL_WIDTH;
            let panel_base = p * layer.panel_stride();
            let mut acc = 0.0f32;
            for (k, &x) in in_row.iter().enumerate() {
                if x != 0.0 {
                    acc = layer.w_panels[panel_base + k * PANEL_WIDTH + lane].mul_add(x, acc);
                }
            }
            *slot = apply_activation_scalar(acc + layer.bias[j], act);
        }
    }
}

#[inline(always)]
fn sigmoid(x: f32) -> f32 {
    1.0f32 / (1.0f32 + (-x).exp())
}

#[inline(always)]
fn apply_activation_scalar(x: f32, act: Activation) -> f32 {
    match act {
        Activation::Relu => {
            if x > 0.0 {
                x
            } else {
                0.0
            }
        }
        Activation::Sigmoid => sigmoid(x),
        Activation::Tanh => x.tanh(),
        Activation::LeakyRelu => {
            if x > 0.0 {
                x
            } else {
                0.01f32 * x
            }
        }
        Activation::Hardsigmoid => {
            if x <= -3.0 {
                0.0
            } else if x >= 3.0 {
                1.0
            } else {
                x / 6.0 + 0.5
            }
        }
    }
}

#[inline]
fn apply_activation_slice(slice: &mut [f32], act: Activation) {
    for v in slice.iter_mut() {
        *v = apply_activation_scalar(*v, act);
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn split_aligned_pair_mut(
    pair: &mut [AlignedF32Buf; 2],
    src: usize,
    dst: usize,
) -> (&[f32], &mut [f32]) {
    debug_assert_ne!(src, dst);
    let [a, b] = pair;
    if src == 0 {
        (a.as_slice(), b.as_mut_slice())
    } else {
        (b.as_slice(), a.as_mut_slice())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bgnv::{Activation, OutputMode};

    struct Rng(u64);
    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        }
        fn f32_signed(&mut self) -> f32 {
            let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 0.25
        }
    }

    fn make_synthetic_model(
        encoder_name: &str,
        in_dim: usize,
        hidden: &[usize],
        act: Activation,
        mode: OutputMode,
        seed: u64,
    ) -> Model {
        let mut rng = Rng(seed);
        let out_dim = mode.output_dim();
        let mut dims = Vec::with_capacity(hidden.len() + 2);
        dims.push(in_dim);
        dims.extend_from_slice(hidden);
        dims.push(out_dim);

        let mut weights = Vec::new();
        let mut biases = Vec::new();
        for pair in dims.windows(2) {
            let (id, od) = (pair[0], pair[1]);
            weights.push((0..od * id).map(|_| rng.f32_signed()).collect());
            biases.push((0..od).map(|_| rng.f32_signed() - 0.1).collect());
        }
        Model::from_parts(
            encoder_name,
            in_dim,
            act,
            mode,
            hidden.to_vec(),
            &weights,
            &biases,
        )
        .unwrap()
    }

    fn make_sparse_inputs(n: usize, stride: usize, in_dim: usize, seed: u64) -> Vec<f32> {
        let mut rng = Rng(seed);
        let mut buf = vec![0.0f32; n * stride];
        for r in 0..n {
            for k in 0..in_dim {
                if rng.next_u64().is_multiple_of(7) {
                    buf[r * stride + k] = if rng.next_u64().is_multiple_of(3) {
                        1.0
                    } else {
                        0.5
                    };
                } else if rng.next_u64().is_multiple_of(29) {
                    // Sprinkle negative zeros to verify IEEE-754 +0.0/-0.0 0-ULP safety.
                    buf[r * stride + k] = -0.0f32;
                }
            }
        }
        buf
    }

    #[test]
    fn wide_match_batch_matches_neon_bit_for_bit() {
        let model = make_synthetic_model(
            "perspective196",
            196,
            &[768, 768, 512, 256, 256],
            Activation::Relu,
            OutputMode::Prob5,
            42,
        );
        let mut scratch = EvalScratch::with_capacity(32, 1);
        let mut inputs = make_sparse_inputs(145, 196, 196, 123);
        // A whole zero tile, then dense and sparse tiles, including the last four
        // features in each row. Exercise chunk boundaries and reuse tiny scratch.
        inputs[..32 * 196].fill(0.0);
        inputs[32 * 196..64 * 196].fill(0.5);
        for n in [0, 1, 31, 32, 33, 63, 64, 65, 95, 96, 128, 145] {
            let rows = &inputs[..n * 196];
            let mut reference = vec![0.0; n * 5];
            let mut actual = vec![f32::NAN; n * 5];
            model.forward_match_batch(rows, &mut actual, &mut scratch);
            model.forward_batch(rows, 196, n, &mut reference, &mut scratch);
            for (i, (a, b)) in actual.iter().zip(reference).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "batch {n}, output {i}");
            }
        }
    }

    #[test]
    fn batch_vs_single_is_zero_ulp_bit_exact() {
        let configs = [
            (
                "cubeful_perspective196",
                200,
                vec![64, 48, 33],
                Activation::Relu,
                OutputMode::Equity,
            ),
            (
                "perspective196",
                196,
                vec![96, 64],
                Activation::Relu,
                OutputMode::Prob5,
            ),
            (
                "perspective196",
                196,
                vec![40, 20],
                Activation::LeakyRelu,
                OutputMode::Probability,
            ),
            (
                "perspective196",
                196,
                vec![32, 17],
                Activation::Hardsigmoid,
                OutputMode::Equity,
            ),
            (
                "perspective196",
                196,
                vec![35],
                Activation::Tanh,
                OutputMode::Equity,
            ),
            (
                "perspective196",
                196,
                vec![35],
                Activation::Sigmoid,
                OutputMode::Probability,
            ),
        ];

        for (ci, (enc, in_dim, hidden, act, mode)) in configs.iter().enumerate() {
            let model = make_synthetic_model(enc, *in_dim, hidden, *act, *mode, 100 + ci as u64);
            let mut scratch = EvalScratch::new(&model);
            let out_dim = model.output_dim();

            // Spans multiple chunks & tests MR=1,2,3 and dense fallback (Sigmoid/Tanh/LeakyRelu)
            for &n in &[1usize, 2, 3, 4, 5, 7, 16, 145, 301] {
                let stride = in_dim + 8;
                let xs = make_sparse_inputs(n, stride, *in_dim, 200 + ci as u64 + n as u64);

                let mut batch_out = vec![0.0f32; n * out_dim];
                model.forward_batch(&xs, stride, n, &mut batch_out, &mut scratch);

                for r in 0..n {
                    let mut single_out = vec![0.0f32; out_dim];
                    model.forward_single(
                        &xs[r * stride..r * stride + in_dim],
                        &mut single_out,
                        &mut scratch,
                    );
                    for j in 0..out_dim {
                        assert_eq!(
                            batch_out[r * out_dim + j].to_bits(),
                            single_out[j].to_bits(),
                            "0-ULP mismatch at config {ci} n={n} row {r} out {j}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn cubeful_context_sharing_is_zero_ulp_bit_exact() {
        for act in [Activation::Relu, Activation::LeakyRelu] {
            let model = make_synthetic_model(
                "cubeful_perspective196",
                200,
                &[128, 64, 37],
                act,
                OutputMode::Equity,
                42,
            );
            let mut scratch = EvalScratch::new(&model);

            let all_contexts = [
                CubeContext::new(CubePerspective::Centered, false),
                CubeContext::new(CubePerspective::Centered, true),
                CubeContext::new(CubePerspective::Mine, false),
                CubeContext::new(CubePerspective::Mine, true),
                CubeContext::new(CubePerspective::Theirs, false),
                CubeContext::new(CubePerspective::Theirs, true),
            ];

            let n_boards = 55; // spans multiple chunks & odd tail
            let bases = make_sparse_inputs(n_boards, 196, 196, 777);

            for ctx_len in [1usize, 2, 3, 5, 6] {
                let ctxs = &all_contexts[..ctx_len];
                let mut shared_batch = vec![0.0f32; n_boards * ctx_len];
                model.forward_cubeful_contexts_batch(
                    &bases,
                    196,
                    n_boards,
                    ctxs,
                    &mut shared_batch,
                    &mut scratch,
                );

                for b in 0..n_boards {
                    let base = &bases[b * 196..(b + 1) * 196];
                    let mut shared_single = vec![0.0f32; ctx_len];
                    model.forward_cubeful_contexts(base, ctxs, &mut shared_single, &mut scratch);

                    for (ci, ctx) in ctxs.iter().enumerate() {
                        let mut full = [0.0f32; 200];
                        full[..196].copy_from_slice(base);
                        full[196 + ctx.perspective as usize] = 1.0;
                        full[199] = if ctx.is_cube_action { 1.0 } else { 0.0 };

                        let mut direct = [0.0f32; 1];
                        model.forward_single(&full, &mut direct, &mut scratch);

                        assert_eq!(
                            shared_single[ci].to_bits(),
                            direct[0].to_bits(),
                            "0-ULP mismatch in single-board cube sharing ({act:?}, ctx_len={ctx_len}, board {b}, ctx {ci})"
                        );
                        assert_eq!(
                            shared_batch[b * ctx_len + ci].to_bits(),
                            direct[0].to_bits(),
                            "0-ULP mismatch in batched cube sharing ({act:?}, ctx_len={ctx_len}, board {b}, ctx {ci})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn adaptive_chunk_rows_for_wide_models_is_zero_ulp_bit_exact() {
        assert_eq!(chunk_rows_for_dim(512), CHUNK_ROWS);
        assert_eq!(chunk_rows_for_dim(736), CHUNK_ROWS);
        assert_eq!(chunk_rows_for_dim(768), WIDE_CHUNK_ROWS);
        assert_eq!(chunk_rows_for_dim(992), WIDE_CHUNK_ROWS);
        assert_eq!(chunk_rows_for_dim(1024), CHUNK_1024);
        assert_eq!(chunk_rows_for_dim(1536), CHUNK_1024);

        let narrow = make_synthetic_model(
            "cubeful_perspective196",
            200,
            &[512, 256],
            Activation::Relu,
            OutputMode::Equity,
            901,
        );
        let narrow_scratch = EvalScratch::new(&narrow);
        assert_eq!(narrow_scratch.max_chunk, CHUNK_ROWS);

        let wide = make_synthetic_model(
            "cubeful_perspective196",
            200,
            &[768, 256],
            Activation::Relu,
            OutputMode::Equity,
            902,
        );
        let mut wide_scratch = EvalScratch::new(&wide);
        assert_eq!(wide_scratch.max_chunk, WIDE_CHUNK_ROWS);

        for &n in &[1usize, 71, 72, 73, 145] {
            let xs = make_sparse_inputs(n, 200, 200, 910 + n as u64);
            let mut batch_out = vec![0.0f32; n];
            wide.forward_batch(&xs, 200, n, &mut batch_out, &mut wide_scratch);
            assert_eq!(wide_scratch.max_chunk, WIDE_CHUNK_ROWS);
            for r in 0..n {
                let mut single_out = [0.0f32; 1];
                wide.forward_single(
                    &xs[r * 200..(r + 1) * 200],
                    &mut single_out,
                    &mut wide_scratch,
                );
                assert_eq!(
                    batch_out[r].to_bits(),
                    single_out[0].to_bits(),
                    "wide model 0-ULP mismatch at n={n} row={r}"
                );
            }
        }

        // Also verify cubeful context sharing across multiple chunks at WIDE_CHUNK_ROWS=72.
        let ctxs = [
            CubeContext::new(CubePerspective::Centered, false),
            CubeContext::new(CubePerspective::Mine, false),
            CubeContext::new(CubePerspective::Theirs, true),
        ];
        let n_boards = 31; // 31 * 3 = 93 > 72 -> spans 2 chunks
        let bases = make_sparse_inputs(n_boards, 196, 196, 955);
        let mut shared = vec![0.0f32; n_boards * ctxs.len()];
        wide.forward_cubeful_contexts_batch(
            &bases,
            196,
            n_boards,
            &ctxs,
            &mut shared,
            &mut wide_scratch,
        );
        for b in 0..n_boards {
            for (ci, ctx) in ctxs.iter().enumerate() {
                let mut full = [0.0f32; 200];
                full[..196].copy_from_slice(&bases[b * 196..(b + 1) * 196]);
                full[196 + ctx.perspective as usize] = 1.0;
                full[199] = if ctx.is_cube_action { 1.0 } else { 0.0 };
                let mut direct = [0.0f32; 1];
                wide.forward_single(&full, &mut direct, &mut wide_scratch);
                assert_eq!(
                    shared[b * ctxs.len() + ci].to_bits(),
                    direct[0].to_bits(),
                    "wide model cubeful context 0-ULP mismatch board={b} ctx={ci}"
                );
            }
        }

        // Ultra-wide `max_dim >= 1024` tier (`CHUNK_1024 = 48`).
        let ultra = make_synthetic_model(
            "cubeful_perspective196",
            200,
            &[1024, 256],
            Activation::Relu,
            OutputMode::Equity,
            903,
        );
        let mut ultra_scratch = EvalScratch::new(&ultra);
        assert_eq!(ultra_scratch.max_chunk, CHUNK_1024);
        for &n in &[1usize, 47, 48, 49, 100] {
            let xs = make_sparse_inputs(n, 200, 200, 960 + n as u64);
            let mut batch_out = vec![0.0f32; n];
            ultra.forward_batch(&xs, 200, n, &mut batch_out, &mut ultra_scratch);
            assert_eq!(ultra_scratch.max_chunk, CHUNK_1024);
            for r in 0..n {
                let mut single_out = [0.0f32; 1];
                ultra.forward_single(
                    &xs[r * 200..(r + 1) * 200],
                    &mut single_out,
                    &mut ultra_scratch,
                );
                assert_eq!(
                    batch_out[r].to_bits(),
                    single_out[0].to_bits(),
                    "ultra-wide 1024 0-ULP mismatch at n={n} row={r}"
                );
            }
        }
    }

    #[test]
    fn dense_relu_probe_mr6_output_unrolls_and_fused_activations_are_zero_ulp_exact() {
        // 1. Positive-biased ReLU model forces hidden layer l >= 1 union density > 95%,
        //    exercising the dense probe + `kern_mr6_nv4_dense` + `MR=16/8/4` and `MR=6/2/1` output paths.
        for mode in [
            OutputMode::Equity,
            OutputMode::Probability,
            OutputMode::Prob5,
        ] {
            let mut rng = Rng(1234 + mode as u64);
            let hidden = [64usize, 64, 37];
            let out_dim = mode.output_dim();
            let dims = [196usize, 64, 64, 37, out_dim];
            let mut weights = Vec::new();
            let mut biases = Vec::new();
            for (li, pair) in dims.windows(2).enumerate() {
                let (id, od) = (pair[0], pair[1]);
                weights.push((0..od * id).map(|_| rng.f32_signed() * 0.2).collect());
                // Strong positive bias on hidden layers so ReLU outputs are >95% non-zero.
                let b_shift = if li < hidden.len() { 2.5f32 } else { 0.0f32 };
                biases.push((0..od).map(|_| rng.f32_signed() + b_shift).collect());
            }
            let model = Model::from_parts(
                "perspective196",
                196,
                Activation::Relu,
                mode,
                hidden.to_vec(),
                &weights,
                &biases,
            )
            .unwrap();
            let mut scratch = EvalScratch::new(&model);

            // Cover every MR=16, MR=8, MR=6, MR=4, MR=3, MR=2, MR=1 combination & tail.
            for n in [
                1usize, 2, 3, 5, 6, 7, 11, 12, 13, 15, 16, 17, 23, 24, 25, 31, 37,
            ] {
                let xs = make_sparse_inputs(n, 196, 196, 5000 + n as u64);
                let mut batch_out = vec![0.0f32; n * out_dim];
                model.forward_batch(&xs, 196, n, &mut batch_out, &mut scratch);
                for r in 0..n {
                    let mut single_out = vec![0.0f32; out_dim];
                    model.forward_single(
                        &xs[r * 196..(r + 1) * 196],
                        &mut single_out,
                        &mut scratch,
                    );
                    for j in 0..out_dim {
                        assert_eq!(
                            batch_out[r * out_dim + j].to_bits(),
                            single_out[j].to_bits(),
                            "dense probe / output unroll 0-ULP mismatch mode={mode:?} n={n} r={r} j={j}"
                        );
                    }
                }
            }
        }

        // 2. Verify fused NEON LeakyRelu & Hardsigmoid match `apply_activation_scalar` bit-for-bit
        //    on boundary, signed-zero, and interior values.
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let test_vals: [f32; 20] = [
                -10.0, -3.5, -3.0, -2.9999998, -1.5, -0.5, -1e-7, -0.0, 0.0, 1e-7, 0.5, 1.0,
                1.234567, 2.5, 2.9999998, 3.0, 3.0000002, 4.5, 100.0, -100.0,
            ];
            for chunk in test_vals.as_chunks::<4>().0 {
                let v = vld1q_f32(chunk.as_ptr());
                for (act, mode) in [
                    (Activation::Relu, ACT_RELU),
                    (Activation::LeakyRelu, ACT_LEAKY_RELU),
                    (Activation::Hardsigmoid, ACT_HARDSIGMOID),
                ] {
                    let got_v = dispatch_act!(mode, apply_act_vec, v);
                    let mut got = [0.0f32; 4];
                    vst1q_f32(got.as_mut_ptr(), got_v);
                    for i in 0..4 {
                        let expected = apply_activation_scalar(chunk[i], act);
                        assert_eq!(
                            got[i].to_bits(),
                            expected.to_bits(),
                            "fused NEON {act:?} mismatch on x={:?} (bits {:08x}): got={:?} ({:08x}) expected={:?} ({:08x})",
                            chunk[i],
                            chunk[i].to_bits(),
                            got[i],
                            got[i].to_bits(),
                            expected,
                            expected.to_bits()
                        );
                    }
                }
            }
        }
    }
}
