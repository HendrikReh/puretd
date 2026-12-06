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
/// `144` is divisible by `2`, `3`, `4`, and `6`, keeping per-thread working scratch
/// around ~1.0 MB so 10 P-cores plus a 2.25 MB 4-layer model fit comfortably inside
/// Apple M4 Pro's 16 MB shared L2 cache.
pub const CHUNK_ROWS: usize = 144;

/// L2-resident chunk size for wide networks (`max_dim >= 768`, e.g. 5L `[768,768,512,256,256]`).
///
/// `72` is divisible by `2`, `3`, `4`, `6`, `8`, and `9`, halving per-thread live scratch
/// so 10 P-cores + wide weights stay inside Apple M4 Pro's 16 MB shared L2 cache
/// (~10.6 MB vs ~15.9 MB) while preserving 0-ULP bit-exactness.
pub const WIDE_CHUNK_ROWS: usize = 72;

/// Hidden-width threshold above which [`chunk_rows_for_dim`] selects [`WIDE_CHUNK_ROWS`].
pub const WIDE_DIM_THRESHOLD: usize = 768;

/// Adaptive L2-friendly chunk size for a model's maximum layer width.
#[inline]
pub const fn chunk_rows_for_dim(max_dim: usize) -> usize {
    if max_dim >= WIDE_DIM_THRESHOLD {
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

impl Model {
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

/// Epilogue helper: add bias, apply ReLU if `RELU == true`, and store 32 floats.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn store_panel32_row<const RELU: bool>(
    acc: [float32x4_t; 8],
    bp: *const f32,
    dst: *mut f32,
) {
    let zero = vdupq_n_f32(0.0);
    macro_rules! st {
        ($i:expr, $off:expr) => {{
            let mut y = vaddq_f32(acc[$i], vld1q_f32(bp.add($off)));
            if RELU {
                y = vmaxq_f32(y, zero);
            }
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
unsafe fn kern_mr1_nv16<const RELU: bool>(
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

    store_panel32_row::<RELU>([a0, a1, a2, a3, a4, a5, a6, a7], bp, o0);
    store_panel32_row::<RELU>(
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
unsafe fn kern_mr1_nv16_dense<const RELU: bool>(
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

    store_panel32_row::<RELU>([a0, a1, a2, a3, a4, a5, a6, a7], bp, o0);
    store_panel32_row::<RELU>(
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
unsafe fn kern_mr2_nv8<const RELU: bool>(
    wp: *const f32,
    k_off: *const u16,
    xv: *const f32,
    len: usize,
    bp: *const f32,
    o0: *mut f32,
    o1: *mut f32,
) {
    let (a, c) = accum_mr2_nv8_prescaled(wp, k_off, xv, len);
    let zero = vdupq_n_f32(0.0);
    macro_rules! ep {
        ($i:expr, $off:expr) => {{
            let b = vld1q_f32(bp.add($off));
            let mut y0 = vaddq_f32(a[$i], b);
            let mut y1 = vaddq_f32(c[$i], b);
            if RELU {
                y0 = vmaxq_f32(y0, zero);
                y1 = vmaxq_f32(y1, zero);
            }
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

/// Dense fallback for `MR = 2 × NV = 8` when `union_len > 7 * K / 8` (no `k_off` indirection).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn kern_mr2_nv8_dense<const RELU: bool>(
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

    let zero = vdupq_n_f32(0.0);
    macro_rules! ep {
        ($off:expr, $a:expr, $c:expr) => {{
            let b = vld1q_f32(bp.add($off));
            let mut y0 = vaddq_f32($a, b);
            let mut y1 = vaddq_f32($c, b);
            if RELU {
                y0 = vmaxq_f32(y0, zero);
                y1 = vmaxq_f32(y1, zero);
            }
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

/// Zero-spill `MR = 3 × NV = 8` (24 accumulators + 2 weights + 1 xv = 27 regs <= 32,
/// 2× `k`-unrolled with pre-scaled `u16` panel offsets).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn kern_mr3_nv8<const RELU: bool>(
    wp: *const f32,
    k_off: *const u16,
    xv4: *const f32,
    len: usize,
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

    let zero = vdupq_n_f32(0.0);
    macro_rules! ep {
        ($off:expr, $a:expr, $c:expr, $d:expr) => {{
            let b = vld1q_f32(bp.add($off));
            let mut y0 = vaddq_f32($a, b);
            let mut y1 = vaddq_f32($c, b);
            let mut y2 = vaddq_f32($d, b);
            if RELU {
                y0 = vmaxq_f32(y0, zero);
                y1 = vmaxq_f32(y1, zero);
                y2 = vmaxq_f32(y2, zero);
            }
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

/// Dense fallback for `MR = 3 × NV = 8` when `union_len > 7 * K / 8` (no `k_off` indirection).
#[cfg(target_arch = "aarch64")]
#[inline(never)]
#[allow(clippy::too_many_arguments)]
unsafe fn kern_mr3_nv8_dense<const RELU: bool>(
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

    let zero = vdupq_n_f32(0.0);
    macro_rules! ep {
        ($off:expr, $a:expr, $c:expr, $d:expr) => {{
            let b = vld1q_f32(bp.add($off));
            let mut y0 = vaddq_f32($a, b);
            let mut y1 = vaddq_f32($c, b);
            let mut y2 = vaddq_f32($d, b);
            if RELU {
                y0 = vmaxq_f32(y0, zero);
                y1 = vmaxq_f32(y1, zero);
                y2 = vmaxq_f32(y2, zero);
            }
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
unsafe fn run_hidden_neon_core(
    layer: &Layer,
    act: Activation,
    src_is_dense: bool,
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
    let is_relu = act == Activation::Relu;
    let in_dim = layer.in_dim;
    let dense_thresh = (7 * in_dim) / 8;
    let (n3, n2, n1) = decompose_tiles(c, preferred_mr);

    let w_base = layer.w_panels.as_ptr();
    let b_base = layer.bias.as_ptr();
    let p_stride = layer.panel_stride();

    if src_is_dense {
        // Non-ReLU hidden-to-hidden layers (`Sigmoid`/`Tanh`/`LeakyRelu`/`Hardsigmoid`)
        // have dense inputs: skip sparse k-list packing completely and run dense NEON kernels.
        if n3 == 0 && n2 == 0 && n1 == 1 {
            let mut p = 0usize;
            while p + 2 <= layer.num_panels {
                let wp0 = w_base.add(p * p_stride);
                let wp1 = w_base.add((p + 1) * p_stride);
                let bp = b_base.add(p * PANEL_WIDTH);
                let out_p = dst.add(p * PANEL_WIDTH);
                if is_relu {
                    kern_mr1_nv16_dense::<true>(wp0, wp1, src, in_dim, bp, out_p);
                } else {
                    kern_mr1_nv16_dense::<false>(wp0, wp1, src, in_dim, bp, out_p);
                }
                p += 2;
            }
            if p < layer.num_panels {
                let wp = w_base.add(p * p_stride);
                let bp = b_base.add(p * PANEL_WIDTH);
                let acc = accum_mr1_nv8_dense(wp, src, in_dim);
                if is_relu {
                    store_panel32_row::<true>(acc, bp, dst.add(p * PANEL_WIDTH));
                } else {
                    store_panel32_row::<false>(acc, bp, dst.add(p * PANEL_WIDTH));
                }
            }
        } else {
            let base_r2 = n3 * 3;
            for p in 0..layer.num_panels {
                let wp = w_base.add(p * p_stride);
                let bp = b_base.add(p * PANEL_WIDTH);
                let p_out = p * PANEL_WIDTH;

                for ti in 0..n3 {
                    let r = ti * 3;
                    let x0 = src.add(r * src_ld);
                    let x1 = src.add((r + 1) * src_ld);
                    let x2 = src.add((r + 2) * src_ld);
                    let o0 = dst.add(r * dst_ld + p_out);
                    let o1 = dst.add((r + 1) * dst_ld + p_out);
                    let o2 = dst.add((r + 2) * dst_ld + p_out);
                    if is_relu {
                        kern_mr3_nv8_dense::<true>(wp, x0, x1, x2, in_dim, bp, o0, o1, o2);
                    } else {
                        kern_mr3_nv8_dense::<false>(wp, x0, x1, x2, in_dim, bp, o0, o1, o2);
                    }
                }

                for ti in 0..n2 {
                    let r = base_r2 + ti * 2;
                    let x0 = src.add(r * src_ld);
                    let x1 = src.add((r + 1) * src_ld);
                    let o0 = dst.add(r * dst_ld + p_out);
                    let o1 = dst.add((r + 1) * dst_ld + p_out);
                    if is_relu {
                        kern_mr2_nv8_dense::<true>(wp, x0, x1, in_dim, bp, o0, o1);
                    } else {
                        kern_mr2_nv8_dense::<false>(wp, x0, x1, in_dim, bp, o0, o1);
                    }
                }

                if n1 == 1 {
                    let r = base_r2 + n2 * 2;
                    let acc = accum_mr1_nv8_dense(wp, src.add(r * src_ld), in_dim);
                    if is_relu {
                        store_panel32_row::<true>(acc, bp, dst.add(r * dst_ld + p_out));
                    } else {
                        store_panel32_row::<false>(acc, bp, dst.add(r * dst_ld + p_out));
                    }
                }
            }
        }
    } else {
        // 1. Pack sparse union k-lists for all tiles contiguously.
        let k_ptr = k_off.as_mut_ptr();
        let xv_ptr = xv.as_mut_ptr();
        let mut off = 0usize;
        let mut row = 0usize;
        let mut t = 0usize;

        for _ in 0..n3 {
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

        // 2. Panel-outer, tile-inner GEMM + fused bias (+ ReLU when active).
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
                if is_relu {
                    kern_mr1_nv16::<true>(
                        wp0,
                        wp1,
                        k_ptr.add(to),
                        xv_ptr.add(mr1_xv_base),
                        len,
                        bp,
                        out_p,
                    );
                } else {
                    kern_mr1_nv16::<false>(
                        wp0,
                        wp1,
                        k_ptr.add(to),
                        xv_ptr.add(mr1_xv_base),
                        len,
                        bp,
                        out_p,
                    );
                }
                p += 2;
            }
            if p < layer.num_panels {
                let wp = w_base.add(p * p_stride);
                let bp = b_base.add(p * PANEL_WIDTH);
                let acc = accum_mr1_nv8_prescaled(wp, k_ptr.add(to), xv_ptr.add(mr1_xv_base), len);
                if is_relu {
                    store_panel32_row::<true>(acc, bp, dst.add(p * PANEL_WIDTH));
                } else {
                    store_panel32_row::<false>(acc, bp, dst.add(p * PANEL_WIDTH));
                }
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
                        if is_relu {
                            kern_mr3_nv8_dense::<true>(wp, x0, x1, x2, in_dim, bp, o0, o1, o2);
                        } else {
                            kern_mr3_nv8_dense::<false>(wp, x0, x1, x2, in_dim, bp, o0, o1, o2);
                        }
                    } else if is_relu {
                        kern_mr3_nv8::<true>(
                            wp,
                            k_ptr.add(to),
                            xv_ptr.add(to * 4),
                            len,
                            bp,
                            o0,
                            o1,
                            o2,
                        );
                    } else {
                        kern_mr3_nv8::<false>(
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
                        if is_relu {
                            kern_mr2_nv8_dense::<true>(wp, x0, x1, in_dim, bp, o0, o1);
                        } else {
                            kern_mr2_nv8_dense::<false>(wp, x0, x1, in_dim, bp, o0, o1);
                        }
                    } else if is_relu {
                        kern_mr2_nv8::<true>(
                            wp,
                            k_ptr.add(to),
                            xv_ptr.add(mr2_xv_base + cur_off2 * 2),
                            len,
                            bp,
                            o0,
                            o1,
                        );
                    } else {
                        kern_mr2_nv8::<false>(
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
                    let acc =
                        accum_mr1_nv8_prescaled(wp, k_ptr.add(to), xv_ptr.add(mr1_xv_base), len);
                    if is_relu {
                        store_panel32_row::<true>(acc, bp, dst.add(r * dst_ld + p_out));
                    } else {
                        store_panel32_row::<false>(acc, bp, dst.add(r * dst_ld + p_out));
                    }
                }
            }
        }
    }

    // 3. Apply non-ReLU activation on `0..out_dim` (ReLU was already fused above).
    if !is_relu {
        for r in 0..c {
            let row_slice = std::slice::from_raw_parts_mut(dst.add(r * dst_ld), layer.out_dim);
            apply_activation_slice(row_slice, act);
        }
    }
}

/// Layer-0 cubeful sharing: computes `0..196` once per board (using `MR=2` across board
/// pairs when `nb >= 2`), then adds active cube columns (`196 + persp`, optional `199`) +
/// bias (+ ReLU) for each context in ascending `k` order.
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
        let is_relu = act == Activation::Relu;
        let k_ptr = scratch.k_off.as_mut_ptr();
        let xv_ptr = scratch.xv.as_mut_ptr();
        let dst = scratch.buf[dst_buf].as_mut_ptr();
        let b_ptr = bases.as_ptr();
        let n_pairs = nb / 2;
        let has_odd = (nb & 1) != 0;

        unsafe {
            // Pack `0..196` for pairs of boards (MR=2) + optional single trailing board.
            let mut off = 0usize;
            for t in 0..n_pairs {
                scratch.tile_off[t] = off;
                let len = pack_mr2_neon(
                    b_ptr.add((t * 2) * base_stride),
                    b_ptr.add((t * 2 + 1) * base_stride),
                    BASE_FEATURES_196,
                    k_ptr.add(off),
                    xv_ptr.add(off * 2),
                );
                scratch.tile_len[t] = len;
                off += (len + TILE_PACK_PAD + 1) & !1;
            }
            let odd_off = off;
            let odd_xv_base = off * 2;
            let odd_len = if has_odd {
                pack_mr1_neon(
                    b_ptr.add((n_pairs * 2) * base_stride),
                    BASE_FEATURES_196,
                    k_ptr.add(odd_off),
                    xv_ptr.add(odd_xv_base),
                )
            } else {
                0
            };

            let w_base = layer0.w_panels.as_ptr();
            let bias_base = layer0.bias.as_ptr();
            let p_stride = layer0.panel_stride();

            for p in 0..layer0.num_panels {
                let panel_ptr = w_base.add(p * p_stride);
                let base_out = p * PANEL_WIDTH;
                let bias_ptr = bias_base.add(base_out);
                let w_ica = panel_ptr.add((BASE_FEATURES_196 + 3) * PANEL_WIDTH);

                for t in 0..n_pairs {
                    let to = scratch.tile_off[t];
                    let len = scratch.tile_len[t];
                    let (acc0, acc1) =
                        accum_mr2_nv8_prescaled(panel_ptr, k_ptr.add(to), xv_ptr.add(to * 2), len);

                    let b0 = t * 2;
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
                        if is_relu {
                            store_panel32_row::<true>(a0, bias_ptr, o0);
                            store_panel32_row::<true>(a1, bias_ptr, o1);
                        } else {
                            store_panel32_row::<false>(a0, bias_ptr, o0);
                            store_panel32_row::<false>(a1, bias_ptr, o1);
                        }
                    }
                }

                if has_odd {
                    let b_last = n_pairs * 2;
                    let base_acc = accum_mr1_nv8_prescaled(
                        panel_ptr,
                        k_ptr.add(odd_off),
                        xv_ptr.add(odd_xv_base),
                        odd_len,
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
                        if is_relu {
                            store_panel32_row::<true>(a, bias_ptr, o);
                        } else {
                            store_panel32_row::<false>(a, bias_ptr, o);
                        }
                    }
                }
            }

            if !is_relu {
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

            // Process 8 rows (2 × MR=4) per pass to reuse weight loads and hide FMA latency,
            // strictly preserving ascending `k = 0..in_dim` FMA order per row.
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

                    let v0 = vld1q_f32(r0.add(k));
                    let v1 = vld1q_f32(r1.add(k));
                    let v2 = vld1q_f32(r2.add(k));
                    let v3 = vld1q_f32(r3.add(k));
                    let t0 = vtrn1q_f32(v0, v1);
                    let t1 = vtrn2q_f32(v0, v1);
                    let t2 = vtrn1q_f32(v2, v3);
                    let t3 = vtrn2q_f32(v2, v3);
                    let c0 = vreinterpretq_f32_f64(vtrn1q_f64(
                        vreinterpretq_f64_f32(t0),
                        vreinterpretq_f64_f32(t2),
                    ));
                    let c1 = vreinterpretq_f32_f64(vtrn1q_f64(
                        vreinterpretq_f64_f32(t1),
                        vreinterpretq_f64_f32(t3),
                    ));
                    let c2 = vreinterpretq_f32_f64(vtrn2q_f64(
                        vreinterpretq_f64_f32(t0),
                        vreinterpretq_f64_f32(t2),
                    ));
                    let c3 = vreinterpretq_f32_f64(vtrn2q_f64(
                        vreinterpretq_f64_f32(t1),
                        vreinterpretq_f64_f32(t3),
                    ));

                    let v4 = vld1q_f32(r4.add(k));
                    let v5 = vld1q_f32(r5.add(k));
                    let v6 = vld1q_f32(r6.add(k));
                    let v7 = vld1q_f32(r7.add(k));
                    let u0 = vtrn1q_f32(v4, v5);
                    let u1 = vtrn2q_f32(v4, v5);
                    let u2 = vtrn1q_f32(v6, v7);
                    let u3 = vtrn2q_f32(v6, v7);
                    let d0 = vreinterpretq_f32_f64(vtrn1q_f64(
                        vreinterpretq_f64_f32(u0),
                        vreinterpretq_f64_f32(u2),
                    ));
                    let d1 = vreinterpretq_f32_f64(vtrn1q_f64(
                        vreinterpretq_f64_f32(u1),
                        vreinterpretq_f64_f32(u3),
                    ));
                    let d2 = vreinterpretq_f32_f64(vtrn2q_f64(
                        vreinterpretq_f64_f32(u0),
                        vreinterpretq_f64_f32(u2),
                    ));
                    let d3 = vreinterpretq_f32_f64(vtrn2q_f64(
                        vreinterpretq_f64_f32(u1),
                        vreinterpretq_f64_f32(u3),
                    ));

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
                    let v0 = vld1q_f32(r0.add(k));
                    let v1 = vld1q_f32(r1.add(k));
                    let v2 = vld1q_f32(r2.add(k));
                    let v3 = vld1q_f32(r3.add(k));
                    let t0 = vtrn1q_f32(v0, v1);
                    let t1 = vtrn2q_f32(v0, v1);
                    let t2 = vtrn1q_f32(v2, v3);
                    let t3 = vtrn2q_f32(v2, v3);
                    let c0 = vreinterpretq_f32_f64(vtrn1q_f64(
                        vreinterpretq_f64_f32(t0),
                        vreinterpretq_f64_f32(t2),
                    ));
                    let c1 = vreinterpretq_f32_f64(vtrn1q_f64(
                        vreinterpretq_f64_f32(t1),
                        vreinterpretq_f64_f32(t3),
                    ));
                    let c2 = vreinterpretq_f32_f64(vtrn2q_f64(
                        vreinterpretq_f64_f32(t0),
                        vreinterpretq_f64_f32(t2),
                    ));
                    let c3 = vreinterpretq_f32_f64(vtrn2q_f64(
                        vreinterpretq_f64_f32(t1),
                        vreinterpretq_f64_f32(t3),
                    ));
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
            // Branchless MR=4 across rows: reuses each weight pair `(w0, w1)` 4× and hides FMA latency.
            while r + 4 <= c {
                let r0 = src_ptr.add(r * src_ld);
                let r1 = src_ptr.add((r + 1) * src_ld);
                let r2 = src_ptr.add((r + 2) * src_ld);
                let r3 = src_ptr.add((r + 3) * src_ld);
                let mut a00 = vdupq_n_f32(0.0);
                let mut a01 = vdupq_n_f32(0.0);
                let mut a10 = vdupq_n_f32(0.0);
                let mut a11 = vdupq_n_f32(0.0);
                let mut a20 = vdupq_n_f32(0.0);
                let mut a21 = vdupq_n_f32(0.0);
                let mut a30 = vdupq_n_f32(0.0);
                let mut a31 = vdupq_n_f32(0.0);

                let mut k = 0usize;
                let mut wk = w_ptr;
                while k + 4 <= in_dim {
                    let xv0 = vld1q_f32(r0.add(k));
                    let xv1 = vld1q_f32(r1.add(k));
                    let xv2 = vld1q_f32(r2.add(k));
                    let xv3 = vld1q_f32(r3.add(k));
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
                    a00 = vfmaq_n_f32(a00, w0, x0);
                    a01 = vfmaq_n_f32(a01, w1, x0);
                    a10 = vfmaq_n_f32(a10, w0, x1);
                    a11 = vfmaq_n_f32(a11, w1, x1);
                    a20 = vfmaq_n_f32(a20, w0, x2);
                    a21 = vfmaq_n_f32(a21, w1, x2);
                    a30 = vfmaq_n_f32(a30, w0, x3);
                    a31 = vfmaq_n_f32(a31, w1, x3);
                    wk = wk.add(8);
                    k += 1;
                }

                let rows = [(a00, a01), (a10, a11), (a20, a21), (a30, a31)];
                for (ri, (lo, hi)) in rows.into_iter().enumerate() {
                    let mut tmp = [0.0f32; 8];
                    vst1q_f32(tmp.as_mut_ptr(), vaddq_f32(lo, b0));
                    vst1q_f32(tmp.as_mut_ptr().add(4), vaddq_f32(hi, b1));
                    let dst = &mut out[(r + ri) * out_dim..(r + ri + 1) * out_dim];
                    for j in 0..out_dim {
                        dst[j] = if apply_sig { sigmoid(tmp[j]) } else { tmp[j] };
                    }
                }
                r += 4;
            }

            // Remaining 0..3 rows (branchless 4× k-unrolled NEON)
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
        assert_eq!(chunk_rows_for_dim(1024), WIDE_CHUNK_ROWS);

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
    }
}
