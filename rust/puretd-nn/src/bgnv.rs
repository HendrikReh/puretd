//! Format-2 `"BGNV"` neural network loader, encoder/kind resolution, and
//! 128-byte-aligned paneled weight storage for Apple Silicon NEON.

use std::alloc::{alloc_zeroed, dealloc, handle_alloc_error, Layout};
use std::fmt;
use std::fs;
use std::ops::{Deref, DerefMut};
use std::path::Path;
use std::ptr::NonNull;
use std::slice;

/// Apple Silicon cache-line alignment in bytes (M-series P-cores: 128 B).
pub const CACHE_LINE_BYTES: usize = 128;

/// Panel width in `f32` outputs for hidden layers: 32 floats = 128 bytes = 1 cache line per `k`.
pub const PANEL_WIDTH: usize = 32;

/// Maximum number of hidden layers supported by the BGNV format (`NN_MAX_LAYERS`).
pub const MAX_HIDDEN_LAYERS: usize = 8;

/// Fixed byte length of the `encoder_name` field in BGNV v2 headers.
pub const ENCODER_NAME_MAX: usize = 64;

/// Format-2 magic bytes.
pub const BGNV_MAGIC: &[u8; 4] = b"BGNV";

/// Legacy format-1 magic bytes (rejected with a descriptive message).
pub const LEGACY_BGNN_MAGIC: &[u8; 4] = b"BGNN";

/// Supported BGNV format version.
pub const BGNV_FORMAT_VERSION: i32 = 2;

/// Number of base features for `perspective196`.
pub const BASE_FEATURES_196: usize = 196;

/// Number of cube features appended by `cubeful_`.
pub const CUBE_FEATURES: usize = 4;

/// Number of outputs for `prob5` networks.
pub const PROB5_OUTPUTS: usize = 5;

/// Hidden-layer activation function encoded in BGNV headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum Activation {
    Relu = 0,
    Sigmoid = 1,
    Tanh = 2,
    LeakyRelu = 3,
    Hardsigmoid = 4,
}

impl Activation {
    pub fn from_i32(v: i32) -> Result<Self, BgnvError> {
        match v {
            0 => Ok(Self::Relu),
            1 => Ok(Self::Sigmoid),
            2 => Ok(Self::Tanh),
            3 => Ok(Self::LeakyRelu),
            4 => Ok(Self::Hardsigmoid),
            other => Err(BgnvError::InvalidHeader(format!(
                "unknown activation id {other} (expected 0..=4)"
            ))),
        }
    }
}

/// Output head mode encoded in BGNV headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(i32)]
pub enum OutputMode {
    /// Single sigmoid output `P(win)` in `[0, 1]`.
    Probability = 0,
    /// Single unbounded linear equity output.
    Equity = 1,
    /// Five sigmoid outputs `[P(w), P(wg), P(wbg), P(lg), P(lbg)]`.
    Prob5 = 2,
}

impl OutputMode {
    pub fn from_i32(v: i32) -> Result<Self, BgnvError> {
        match v {
            0 => Ok(Self::Probability),
            1 => Ok(Self::Equity),
            2 => Ok(Self::Prob5),
            other => Err(BgnvError::InvalidHeader(format!(
                "unknown output_mode {other} (expected 0=probability, 1=equity, 2=prob5)"
            ))),
        }
    }

    #[inline]
    pub const fn output_dim(self) -> usize {
        match self {
            Self::Prob5 => 5,
            Self::Probability | Self::Equity => 1,
        }
    }
}

/// Engine kind derived from `(encoder_name, output_mode, output_dim)`, matching
/// `bgc_open` (`c_api/puretd.c`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EngineKind {
    /// Cubeless DMP probability net (`BGC_KIND_PROB = 0`).
    Prob = 0,
    /// Cubeless money equity net (`BGC_KIND_EQUITY = 1`).
    Equity = 1,
    /// Cubeful money equity net (`BGC_KIND_CUBEFUL = 2`).
    Cubeful = 2,
    /// Cubeless 5-outcome probability net (`BGC_KIND_PROB5 = 3`).
    Prob5 = 3,
}

/// Errors returned while loading or validating a BGNV v2 model file.
#[derive(Debug)]
pub enum BgnvError {
    Io(std::io::Error),
    InvalidHeader(String),
    TruncatedData(String),
    UnsupportedModel(String),
}

impl fmt::Display for BgnvError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "BGNV I/O error: {e}"),
            Self::InvalidHeader(msg) => write!(f, "BGNV invalid header: {msg}"),
            Self::TruncatedData(msg) => write!(f, "BGNV truncated data: {msg}"),
            Self::UnsupportedModel(msg) => write!(f, "BGNV unsupported model: {msg}"),
        }
    }
}

impl std::error::Error for BgnvError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for BgnvError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

/// A heap-allocated `f32` buffer guaranteed to be aligned to `CACHE_LINE_BYTES` (128 B).
pub struct AlignedF32Buf {
    ptr: NonNull<f32>,
    len: usize,
    layout: Layout,
}

// Safety: `AlignedF32Buf` exclusively owns its heap allocation of plain `f32` values.
unsafe impl Send for AlignedF32Buf {}
unsafe impl Sync for AlignedF32Buf {}

impl AlignedF32Buf {
    /// Allocates a zero-initialized `f32` buffer of length `len`, 128-byte aligned.
    pub fn zeroed(len: usize) -> Self {
        if len == 0 {
            return Self {
                ptr: NonNull::dangling(),
                len: 0,
                layout: Layout::from_size_align(0, CACHE_LINE_BYTES).unwrap(),
            };
        }
        let bytes = len
            .checked_mul(std::mem::size_of::<f32>())
            .expect("AlignedF32Buf size overflow");
        // Round up allocation size to a multiple of CACHE_LINE_BYTES.
        let aligned_bytes = (bytes + CACHE_LINE_BYTES - 1) & !(CACHE_LINE_BYTES - 1);
        let layout = Layout::from_size_align(aligned_bytes, CACHE_LINE_BYTES)
            .expect("invalid AlignedF32Buf layout");
        // Safety: `aligned_bytes > 0` and alignment is a power of two.
        let raw = unsafe { alloc_zeroed(layout) };
        let Some(ptr) = NonNull::new(raw.cast::<f32>()) else {
            handle_alloc_error(layout);
        };
        Self { ptr, len, layout }
    }

    #[inline]
    pub fn as_ptr(&self) -> *const f32 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        self.ptr.as_ptr()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        self
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [f32] {
        self
    }
}

impl Deref for AlignedF32Buf {
    type Target = [f32];

    #[inline]
    fn deref(&self) -> &[f32] {
        if self.len == 0 {
            &[]
        } else {
            // Safety: valid for `self.len` initialized `f32` elements.
            unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl DerefMut for AlignedF32Buf {
    #[inline]
    fn deref_mut(&mut self) -> &mut [f32] {
        if self.len == 0 {
            &mut []
        } else {
            // Safety: uniquely owned and valid for `self.len` initialized `f32` elements.
            unsafe { slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) }
        }
    }
}

impl Drop for AlignedF32Buf {
    fn drop(&mut self) {
        if self.layout.size() > 0 {
            // Safety: allocated with `alloc_zeroed(self.layout)`.
            unsafe { dealloc(self.ptr.as_ptr().cast::<u8>(), self.layout) };
        }
    }
}

impl fmt::Debug for AlignedF32Buf {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AlignedF32Buf")
            .field("len", &self.len)
            .field("align", &self.layout.align())
            .finish()
    }
}

/// One dense linear layer stored in 128-byte-aligned cache-friendly layouts.
#[derive(Debug)]
pub struct Layer {
    pub in_dim: usize,
    pub out_dim: usize,
    /// `out_dim` rounded up to a multiple of `PANEL_WIDTH` (32).
    pub out_dim_padded: usize,
    /// Number of `PANEL_WIDTH`-wide output panels (`out_dim_padded / PANEL_WIDTH`).
    pub num_panels: usize,
    /// Column-paneled weight matrix `W_panels[p * in_dim * PANEL_WIDTH + k * PANEL_WIDTH + j_in_panel]`
    /// (128-byte aligned). Each `(p, k)` slice is 32 `f32`s = 128 bytes = 1 Apple Silicon cache line.
    pub w_panels: AlignedF32Buf,
    /// Compact transposed weights for narrow output layers (`out_dim <= 8`):
    /// stride 1 when `out_dim == 1`, stride 8 when `out_dim <= 8`, empty otherwise.
    pub w_compact: AlignedF32Buf,
    /// Stride of `w_compact` (`1` for `out_dim == 1`, `8` for `2..=8`, `0` otherwise).
    pub compact_stride: usize,
    /// Output bias padded with zeros to `out_dim_padded` (128-byte aligned).
    pub bias: AlignedF32Buf,
}

impl Layer {
    /// Constructs a `Layer` from row-major weights `W[out_dim][in_dim]` and `bias[out_dim]`.
    pub fn from_row_major(in_dim: usize, out_dim: usize, w_rm: &[f32], bias_in: &[f32]) -> Self {
        Self::from_row_major_with_mode(in_dim, out_dim, w_rm, bias_in, false)
    }

    /// Internal constructor that drops the unused `w_panels` allocation on narrow
    /// output layers (`is_output_layer && out_dim <= 8`), where `run_output_layer`
    /// reads exclusively from `w_compact`.
    pub(crate) fn from_row_major_with_mode(
        in_dim: usize,
        out_dim: usize,
        w_rm: &[f32],
        bias_in: &[f32],
        is_output_layer: bool,
    ) -> Self {
        assert_eq!(w_rm.len(), out_dim * in_dim);
        assert_eq!(bias_in.len(), out_dim);

        let num_panels = out_dim.div_ceil(PANEL_WIDTH);
        let out_dim_padded = num_panels * PANEL_WIDTH;

        let mut bias = AlignedF32Buf::zeroed(out_dim_padded);
        bias[..out_dim].copy_from_slice(bias_in);

        let compact_stride = if out_dim == 1 {
            1
        } else if out_dim <= 8 {
            8
        } else {
            0
        };
        let mut w_compact = AlignedF32Buf::zeroed(in_dim * compact_stride);
        if compact_stride == 1 {
            w_compact[..in_dim].copy_from_slice(w_rm);
        } else if compact_stride > 0 {
            for k in 0..in_dim {
                let dst_k = k * compact_stride;
                for j in 0..out_dim {
                    w_compact[dst_k + j] = w_rm[j * in_dim + k];
                }
            }
        }

        let need_panels = !(is_output_layer && compact_stride > 0);
        let mut w_panels = if need_panels {
            AlignedF32Buf::zeroed(num_panels * in_dim * PANEL_WIDTH)
        } else {
            AlignedF32Buf::zeroed(0)
        };

        if need_panels {
            #[cfg(target_arch = "aarch64")]
            unsafe {
                pack_w_panels_neon(w_rm, in_dim, out_dim, num_panels, &mut w_panels);
            }
            #[cfg(not(target_arch = "aarch64"))]
            pack_w_panels_tiled_scalar(w_rm, in_dim, out_dim, num_panels, &mut w_panels);
        }

        Self {
            in_dim,
            out_dim,
            out_dim_padded,
            num_panels,
            w_panels,
            w_compact,
            compact_stride,
            bias,
        }
    }

    /// Stride in `f32` elements between adjacent output panels (`in_dim * PANEL_WIDTH`).
    #[inline]
    pub fn panel_stride(&self) -> usize {
        self.in_dim * PANEL_WIDTH
    }
}

/// Cache-friendly 4×4 NEON transpose into 128-byte-aligned `PANEL_WIDTH = 32` panels.
///
/// Tiles `k` in blocks of 32 floats (128 B = 1 source cache line per row) and sweeps
/// `jp` sequentially across each output panel so every destination cache line is filled
/// contiguously with 16-byte NEON stores.
#[cfg(target_arch = "aarch64")]
unsafe fn pack_w_panels_neon(
    w_rm: &[f32],
    in_dim: usize,
    out_dim: usize,
    num_panels: usize,
    w_panels: &mut [f32],
) {
    use std::arch::aarch64::*;

    const K_TILE: usize = 32;
    let src_base = w_rm.as_ptr();
    let dst_base = w_panels.as_mut_ptr();

    for p in 0..num_panels {
        let j_base = p * PANEL_WIDTH;
        let j_count = (out_dim - j_base).min(PANEL_WIDTH);
        let panel_dst = dst_base.add(p * in_dim * PANEL_WIDTH);

        let mut k0 = 0usize;
        while k0 < in_dim {
            let k_end = (k0 + K_TILE).min(in_dim);
            let mut k = k0;
            while k + 4 <= k_end {
                let dst_k0 = panel_dst.add(k * PANEL_WIDTH);
                let dst_k1 = panel_dst.add((k + 1) * PANEL_WIDTH);
                let dst_k2 = panel_dst.add((k + 2) * PANEL_WIDTH);
                let dst_k3 = panel_dst.add((k + 3) * PANEL_WIDTH);

                let mut jp = 0usize;
                while jp + 4 <= j_count {
                    let r0 = src_base.add((j_base + jp) * in_dim + k);
                    let r1 = src_base.add((j_base + jp + 1) * in_dim + k);
                    let r2 = src_base.add((j_base + jp + 2) * in_dim + k);
                    let r3 = src_base.add((j_base + jp + 3) * in_dim + k);

                    let v0 = vld1q_f32(r0);
                    let v1 = vld1q_f32(r1);
                    let v2 = vld1q_f32(r2);
                    let v3 = vld1q_f32(r3);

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

                    vst1q_f32(dst_k0.add(jp), c0);
                    vst1q_f32(dst_k1.add(jp), c1);
                    vst1q_f32(dst_k2.add(jp), c2);
                    vst1q_f32(dst_k3.add(jp), c3);
                    jp += 4;
                }
                while jp < j_count {
                    let r = src_base.add((j_base + jp) * in_dim + k);
                    *dst_k0.add(jp) = *r;
                    *dst_k1.add(jp) = *r.add(1);
                    *dst_k2.add(jp) = *r.add(2);
                    *dst_k3.add(jp) = *r.add(3);
                    jp += 1;
                }
                k += 4;
            }
            while k < k_end {
                let dst_k = panel_dst.add(k * PANEL_WIDTH);
                for jp in 0..j_count {
                    *dst_k.add(jp) = *src_base.add((j_base + jp) * in_dim + k);
                }
                k += 1;
            }
            k0 = k_end;
        }
    }
}

/// Cache-friendly tiled scalar panel packing for non-aarch64 targets.
#[cfg(not(target_arch = "aarch64"))]
fn pack_w_panels_tiled_scalar(
    w_rm: &[f32],
    in_dim: usize,
    out_dim: usize,
    num_panels: usize,
    w_panels: &mut [f32],
) {
    const K_TILE: usize = 32;
    for p in 0..num_panels {
        let j_base = p * PANEL_WIDTH;
        let j_count = (out_dim - j_base).min(PANEL_WIDTH);
        let panel_base = p * in_dim * PANEL_WIDTH;
        let mut k0 = 0usize;
        while k0 < in_dim {
            let k_end = (k0 + K_TILE).min(in_dim);
            for k in k0..k_end {
                let dst_k = panel_base + k * PANEL_WIDTH;
                for jp in 0..j_count {
                    w_panels[dst_k + jp] = w_rm[(j_base + jp) * in_dim + k];
                }
            }
            k0 = k_end;
        }
    }
}

/// Loaded BGNV v2 neural network ready for thread-safe immutable sharing (`Send + Sync`).
#[derive(Debug)]
pub struct Model {
    format_version: i32,
    encoder_name: String,
    kind: EngineKind,
    base_input_size: usize,
    cube_cols: usize,
    input_size: usize,
    activation: Activation,
    output_mode: OutputMode,
    hidden_sizes: Vec<usize>,
    layers: Vec<Layer>,
    max_dim: usize,
    max_padded_dim: usize,
}

impl Model {
    /// Load a format-2 BGNV model from a `.bin` file on disk.
    pub fn load<P: AsRef<Path>>(path: P) -> Result<Self, BgnvError> {
        let bytes = fs::read(path)?;
        Self::from_bytes(&bytes)
    }

    /// Parse a format-2 BGNV model from an in-memory byte slice.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, BgnvError> {
        let mut cur = ByteCursor::new(bytes);

        let magic = cur.read_bytes(4).ok_or_else(|| {
            BgnvError::InvalidHeader(format!(
                "file too short ({} bytes, need 4-byte magic)",
                bytes.len()
            ))
        })?;
        if magic == LEGACY_BGNN_MAGIC {
            return Err(BgnvError::InvalidHeader(
                "legacy format-1 'BGNN' file is unsupported; re-export as format-2 'BGNV'"
                    .to_string(),
            ));
        }
        if magic != BGNV_MAGIC {
            let shown: String = magic
                .iter()
                .map(|&b| {
                    if (0x20..=0x7E).contains(&b) {
                        b as char
                    } else {
                        '?'
                    }
                })
                .collect();
            return Err(BgnvError::InvalidHeader(format!(
                "not a BGNV file (got magic '{shown}')"
            )));
        }

        let format_version = cur
            .read_i32_le()
            .ok_or_else(|| BgnvError::InvalidHeader("truncated format version".to_string()))?;
        if format_version != BGNV_FORMAT_VERSION {
            return Err(BgnvError::InvalidHeader(format!(
                "unsupported BGNV format version {format_version} (expected {BGNV_FORMAT_VERSION})"
            )));
        }

        let name_field = cur
            .read_bytes(ENCODER_NAME_MAX)
            .ok_or_else(|| BgnvError::InvalidHeader("truncated encoder_name field".to_string()))?;
        let encoder_name = parse_encoder_name_field(name_field)?;

        let num_hidden_i32 = cur
            .read_i32_le()
            .ok_or_else(|| BgnvError::InvalidHeader("truncated num_hidden".to_string()))?;
        let input_size_i32 = cur
            .read_i32_le()
            .ok_or_else(|| BgnvError::InvalidHeader("truncated input_size".to_string()))?;
        let activation_i32 = cur
            .read_i32_le()
            .ok_or_else(|| BgnvError::InvalidHeader("truncated activation".to_string()))?;
        let output_mode_i32 = cur
            .read_i32_le()
            .ok_or_else(|| BgnvError::InvalidHeader("truncated output_mode".to_string()))?;

        if !(1..=MAX_HIDDEN_LAYERS as i32).contains(&num_hidden_i32) {
            return Err(BgnvError::InvalidHeader(format!(
                "bad num_hidden={num_hidden_i32} (expected 1..={MAX_HIDDEN_LAYERS})"
            )));
        }
        if input_size_i32 <= 0 {
            return Err(BgnvError::InvalidHeader(format!(
                "bad input_size={input_size_i32} (must be > 0)"
            )));
        }
        let num_hidden = num_hidden_i32 as usize;
        let input_size = input_size_i32 as usize;
        let activation = Activation::from_i32(activation_i32)?;
        let output_mode = OutputMode::from_i32(output_mode_i32)?;
        let out_dim = output_mode.output_dim();

        let (base_input_size, cube_cols, kind) =
            resolve_encoder_and_kind(&encoder_name, input_size, output_mode, out_dim)?;

        let mut hidden_sizes = Vec::with_capacity(num_hidden);
        for i in 0..num_hidden {
            let hs = cur.read_i32_le().ok_or_else(|| {
                BgnvError::InvalidHeader(format!("truncated hidden_sizes at index {i}"))
            })?;
            if hs <= 0 {
                return Err(BgnvError::InvalidHeader(format!(
                    "bad hidden_sizes[{i}]={hs} (must be > 0)"
                )));
            }
            hidden_sizes.push(hs as usize);
        }

        let mut layers = Vec::with_capacity(num_hidden + 1);
        let mut prev_dim = input_size;
        let mut max_dim = input_size;
        let mut max_padded_dim = input_size.div_ceil(PANEL_WIDTH) * PANEL_WIDTH;

        for (layer_idx, &layer_out) in hidden_sizes
            .iter()
            .chain(std::iter::once(&out_dim))
            .enumerate()
        {
            let w_count = layer_out.checked_mul(prev_dim).ok_or_else(|| {
                BgnvError::InvalidHeader(format!(
                    "layer {layer_idx} weight size overflow ({layer_out} x {prev_dim})"
                ))
            })?;
            let w_rm = cur.read_f32_vec(w_count).ok_or_else(|| {
                BgnvError::TruncatedData(format!(
                    "truncated weights at layer {layer_idx} (expected {w_count} floats)"
                ))
            })?;
            let bias_in = cur.read_f32_vec(layer_out).ok_or_else(|| {
                BgnvError::TruncatedData(format!(
                    "truncated bias at layer {layer_idx} (expected {layer_out} floats)"
                ))
            })?;

            let is_output = layer_idx == num_hidden;
            let layer =
                Layer::from_row_major_with_mode(prev_dim, layer_out, &w_rm, &bias_in, is_output);
            max_dim = max_dim.max(layer_out);
            max_padded_dim = max_padded_dim.max(layer.out_dim_padded);
            layers.push(layer);
            prev_dim = layer_out;
        }

        Ok(Self {
            format_version,
            encoder_name,
            kind,
            base_input_size,
            cube_cols,
            input_size,
            activation,
            output_mode,
            hidden_sizes,
            layers,
            max_dim,
            max_padded_dim,
        })
    }

    /// Construct a `Model` directly in memory (primarily for unit tests and synthetic benchmarks).
    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        encoder_name: impl Into<String>,
        input_size: usize,
        activation: Activation,
        output_mode: OutputMode,
        hidden_sizes: Vec<usize>,
        weights_rm: &[Vec<f32>],
        biases: &[Vec<f32>],
    ) -> Result<Self, BgnvError> {
        let encoder_name = encoder_name.into();
        let out_dim = output_mode.output_dim();
        let (base_input_size, cube_cols, kind) =
            resolve_encoder_and_kind(&encoder_name, input_size, output_mode, out_dim)?;
        if hidden_sizes.is_empty() || hidden_sizes.len() > MAX_HIDDEN_LAYERS {
            return Err(BgnvError::InvalidHeader(format!(
                "bad num_hidden={} (expected 1..={MAX_HIDDEN_LAYERS})",
                hidden_sizes.len()
            )));
        }
        let total = hidden_sizes.len() + 1;
        if weights_rm.len() != total || biases.len() != total {
            return Err(BgnvError::InvalidHeader(
                "weight/bias layer count mismatch".to_string(),
            ));
        }

        let mut layers = Vec::with_capacity(total);
        let mut prev_dim = input_size;
        let mut max_dim = input_size;
        let mut max_padded_dim = input_size.div_ceil(PANEL_WIDTH) * PANEL_WIDTH;

        for (i, &layer_out) in hidden_sizes
            .iter()
            .chain(std::iter::once(&out_dim))
            .enumerate()
        {
            let is_output = i == hidden_sizes.len();
            let layer = Layer::from_row_major_with_mode(
                prev_dim,
                layer_out,
                &weights_rm[i],
                &biases[i],
                is_output,
            );
            max_dim = max_dim.max(layer_out);
            max_padded_dim = max_padded_dim.max(layer.out_dim_padded);
            layers.push(layer);
            prev_dim = layer_out;
        }

        Ok(Self {
            format_version: BGNV_FORMAT_VERSION,
            encoder_name,
            kind,
            base_input_size,
            cube_cols,
            input_size,
            activation,
            output_mode,
            hidden_sizes,
            layers,
            max_dim,
            max_padded_dim,
        })
    }

    /// Construct a `Model` directly from raw layer weights and biases without
    /// requiring a BGNV v2 encoder name (used by the C API `neon` backend so
    /// legacy format-1 files and arbitrary input widths are supported).
    pub fn from_raw_layers(
        input_size: usize,
        activation: Activation,
        output_mode: OutputMode,
        hidden_sizes: Vec<usize>,
        weights_rm: &[&[f32]],
        biases: &[&[f32]],
    ) -> Result<Self, BgnvError> {
        if input_size == 0 {
            return Err(BgnvError::InvalidHeader(
                "bad input_size=0 (must be > 0)".to_string(),
            ));
        }
        if hidden_sizes.is_empty() || hidden_sizes.len() > MAX_HIDDEN_LAYERS {
            return Err(BgnvError::InvalidHeader(format!(
                "bad num_hidden={} (expected 1..={MAX_HIDDEN_LAYERS})",
                hidden_sizes.len()
            )));
        }
        let out_dim = output_mode.output_dim();
        let total = hidden_sizes.len() + 1;
        if weights_rm.len() != total || biases.len() != total {
            return Err(BgnvError::InvalidHeader(
                "weight/bias layer count mismatch".to_string(),
            ));
        }

        let mut layers = Vec::with_capacity(total);
        let mut prev_dim = input_size;
        let mut max_dim = input_size;
        let mut max_padded_dim = input_size.div_ceil(PANEL_WIDTH) * PANEL_WIDTH;

        for (i, &layer_out) in hidden_sizes
            .iter()
            .chain(std::iter::once(&out_dim))
            .enumerate()
        {
            if layer_out == 0 {
                return Err(BgnvError::InvalidHeader(format!(
                    "bad layer_out=0 at layer {i} (must be > 0)"
                )));
            }
            let expected_w = layer_out.checked_mul(prev_dim).ok_or_else(|| {
                BgnvError::InvalidHeader(format!(
                    "layer {i} weight size overflow ({layer_out} x {prev_dim})"
                ))
            })?;
            if weights_rm[i].len() != expected_w || biases[i].len() != layer_out {
                return Err(BgnvError::InvalidHeader(format!(
                    "layer {i} slice length mismatch (got w={}, b={}, expected w={expected_w}, b={layer_out})",
                    weights_rm[i].len(),
                    biases[i].len()
                )));
            }
            let is_output = i == hidden_sizes.len();
            let layer = Layer::from_row_major_with_mode(
                prev_dim,
                layer_out,
                weights_rm[i],
                biases[i],
                is_output,
            );
            max_dim = max_dim.max(layer_out);
            max_padded_dim = max_padded_dim.max(layer.out_dim_padded);
            layers.push(layer);
            prev_dim = layer_out;
        }

        let kind = match output_mode {
            OutputMode::Probability => EngineKind::Prob,
            OutputMode::Prob5 => EngineKind::Prob5,
            OutputMode::Equity => {
                if input_size == BASE_FEATURES_196 + CUBE_FEATURES {
                    EngineKind::Cubeful
                } else {
                    EngineKind::Equity
                }
            }
        };
        let (base_input_size, cube_cols) = if kind == EngineKind::Cubeful {
            (BASE_FEATURES_196, CUBE_FEATURES)
        } else {
            (input_size, 0)
        };

        Ok(Self {
            format_version: BGNV_FORMAT_VERSION,
            encoder_name: String::new(),
            kind,
            base_input_size,
            cube_cols,
            input_size,
            activation,
            output_mode,
            hidden_sizes,
            layers,
            max_dim,
            max_padded_dim,
        })
    }

    #[inline]
    pub fn format_version(&self) -> i32 {
        self.format_version
    }

    #[inline]
    pub fn encoder_name(&self) -> &str {
        &self.encoder_name
    }

    #[inline]
    pub fn kind(&self) -> EngineKind {
        self.kind
    }

    #[inline]
    pub fn base_input_size(&self) -> usize {
        self.base_input_size
    }

    #[inline]
    pub fn cube_cols(&self) -> usize {
        self.cube_cols
    }

    #[inline]
    pub fn input_size(&self) -> usize {
        self.input_size
    }

    #[inline]
    pub fn activation(&self) -> Activation {
        self.activation
    }

    #[inline]
    pub fn output_mode(&self) -> OutputMode {
        self.output_mode
    }

    #[inline]
    pub fn output_dim(&self) -> usize {
        self.output_mode.output_dim()
    }

    #[inline]
    pub fn hidden_sizes(&self) -> &[usize] {
        &self.hidden_sizes
    }

    #[inline]
    pub fn num_hidden_layers(&self) -> usize {
        self.hidden_sizes.len()
    }

    #[inline]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    #[inline]
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    #[inline]
    pub fn max_dim(&self) -> usize {
        self.max_dim
    }

    #[inline]
    pub fn max_padded_dim(&self) -> usize {
        self.max_padded_dim
    }
}

/// Validates and parses the 64-byte `encoder_name` field identically to `nn_eval.c:100-112`:
/// 1..=63 printable non-space ASCII characters (`0x21..=0x7E`), followed solely by NUL bytes.
fn parse_encoder_name_field(field: &[u8]) -> Result<String, BgnvError> {
    let len = field.iter().position(|&b| b == 0).unwrap_or(field.len());
    if len == 0 || len >= ENCODER_NAME_MAX {
        return Err(BgnvError::InvalidHeader(
            "bad encoder_name field (must be 1..=63 NUL-padded ASCII bytes)".to_string(),
        ));
    }
    if field[..len].iter().any(|&b| !(0x21..=0x7E).contains(&b)) {
        return Err(BgnvError::InvalidHeader(
            "bad encoder_name field (contains non-printable or space character)".to_string(),
        ));
    }
    if field[len..].iter().any(|&b| b != 0) {
        return Err(BgnvError::InvalidHeader(
            "bad encoder_name field (non-NUL trailing padding byte)".to_string(),
        ));
    }
    // Safety: verified ASCII bytes above.
    Ok(String::from_utf8(field[..len].to_vec()).unwrap())
}

/// Resolves `(base_input_size, cube_cols, EngineKind)` using the exact rules in
/// `c_api/puretd.c:415-563` (`BGC_BASES`, `BGC_CUBE_BLOCKS`, `encoder_kind`).
fn resolve_encoder_and_kind(
    name: &str,
    input_size: usize,
    output_mode: OutputMode,
    out_dim: usize,
) -> Result<(usize, usize, EngineKind), BgnvError> {
    let (cube_cols, base_name) = if let Some(rest) = name.strip_prefix("cubeful_") {
        (4usize, rest)
    } else {
        (0usize, name)
    };

    let base_dim = match base_name {
        "perspective196" => 196usize,
        _ => {
            return Err(BgnvError::UnsupportedModel(format!(
                "unknown encoder '{name}' (known base encoders: perspective196, also as cubeful_perspective196)"
            )));
        }
    };

    let expected_in = base_dim + cube_cols;
    if input_size != expected_in {
        return Err(BgnvError::UnsupportedModel(format!(
            "encoder '{name}' expects {expected_in} inputs ({base_name} {base_dim} + {cube_cols} cube columns), but model header has {input_size}"
        )));
    }

    let kind = if cube_cols > 0 {
        if output_mode == OutputMode::Equity && out_dim == 1 {
            EngineKind::Cubeful
        } else {
            return Err(BgnvError::UnsupportedModel(format!(
                "cubeful encoder '{name}' requires equity output mode (got {output_mode:?}, {out_dim} outputs)"
            )));
        }
    } else {
        match (output_mode, out_dim) {
            (OutputMode::Prob5, 5) => EngineKind::Prob5,
            (OutputMode::Equity, 1) => EngineKind::Equity,
            (OutputMode::Probability, 1) => EngineKind::Prob,
            _ => {
                return Err(BgnvError::UnsupportedModel(format!(
                    "cubeless encoder '{name}' unsupported output mode {output_mode:?} with {out_dim} outputs"
                )));
            }
        }
    };

    Ok((base_dim, cube_cols, kind))
}

struct ByteCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> ByteCursor<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(n)?;
        if end > self.bytes.len() {
            return None;
        }
        let slice = &self.bytes[self.pos..end];
        self.pos = end;
        Some(slice)
    }

    fn read_i32_le(&mut self) -> Option<i32> {
        let b = self.read_bytes(4)?;
        Some(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn read_f32_vec(&mut self, count: usize) -> Option<Vec<f32>> {
        let nbytes = count.checked_mul(4)?;
        let raw = self.read_bytes(nbytes)?;
        let mut out = Vec::with_capacity(count);
        for chunk in raw.as_chunks::<4>().0 {
            out.push(f32::from_le_bytes(*chunk));
        }
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_raw_layers_builds_all_kinds_and_validates_shapes() {
        // 200-input Equity -> Cubeful (196 base + 4 cube cols)
        let w0 = vec![0.1f32; 32 * 200];
        let b0 = vec![0.0f32; 32];
        let w1 = vec![0.2f32; 32];
        let b1 = vec![0.0f32; 1];
        let m = Model::from_raw_layers(
            200,
            Activation::Relu,
            OutputMode::Equity,
            vec![32],
            &[&w0, &w1],
            &[&b0, &b1],
        )
        .unwrap();
        assert_eq!(m.kind(), EngineKind::Cubeful);
        assert_eq!(m.base_input_size(), BASE_FEATURES_196);
        assert_eq!(m.cube_cols(), CUBE_FEATURES);

        // Arbitrary width Prob5 -> Prob5 with 0 cube cols
        let pw0 = vec![0.0f32; 16 * 50];
        let pb0 = vec![0.0f32; 16];
        let pw1 = vec![0.0f32; 5 * 16];
        let pb1 = vec![0.0f32; 5];
        let pm = Model::from_raw_layers(
            50,
            Activation::Sigmoid,
            OutputMode::Prob5,
            vec![16],
            &[&pw0, &pw1],
            &[&pb0, &pb1],
        )
        .unwrap();
        assert_eq!(pm.kind(), EngineKind::Prob5);
        assert_eq!(pm.input_size(), 50);
        assert_eq!(pm.output_dim(), 5);
        assert_eq!(pm.cube_cols(), 0);

        // Error cases
        assert!(Model::from_raw_layers(
            0,
            Activation::Relu,
            OutputMode::Equity,
            vec![16],
            &[&w0, &w1],
            &[&b0, &b1]
        )
        .is_err());
        assert!(Model::from_raw_layers(
            200,
            Activation::Relu,
            OutputMode::Equity,
            vec![],
            &[&w1],
            &[&b1]
        )
        .is_err());
        assert!(Model::from_raw_layers(
            200,
            Activation::Relu,
            OutputMode::Equity,
            vec![32],
            &[&w0],
            &[&b0, &b1]
        )
        .is_err());
        assert!(Model::from_raw_layers(
            200,
            Activation::Relu,
            OutputMode::Equity,
            vec![32],
            &[&w0[..10], &w1],
            &[&b0, &b1]
        )
        .is_err());
    }

    #[test]
    fn tiled_neon_panel_pack_matches_reference_and_drops_output_w_panels() {
        for &(in_dim, out_dim) in &[
            (1usize, 1usize),
            (3, 5),
            (7, 33),
            (31, 63),
            (32, 32),
            (35, 37),
            (196, 512),
            (200, 77),
            (257, 65),
        ] {
            let w_rm: Vec<f32> = (0..out_dim * in_dim)
                .map(|i| ((i as f32) * 0.125) - 17.5)
                .collect();
            let bias: Vec<f32> = (0..out_dim).map(|j| j as f32 * 0.5).collect();

            let layer = Layer::from_row_major(in_dim, out_dim, &w_rm, &bias);
            assert_eq!(
                layer.w_panels.len(),
                layer.num_panels * in_dim * PANEL_WIDTH
            );

            // Reference scalar check for every element in w_panels and w_compact.
            for p in 0..layer.num_panels {
                for k in 0..in_dim {
                    for jp in 0..PANEL_WIDTH {
                        let j = p * PANEL_WIDTH + jp;
                        let expected = if j < out_dim {
                            w_rm[j * in_dim + k]
                        } else {
                            0.0f32
                        };
                        let got = layer.w_panels[p * in_dim * PANEL_WIDTH + k * PANEL_WIDTH + jp];
                        assert_eq!(
                            got.to_bits(),
                            expected.to_bits(),
                            "w_panels mismatch ({in_dim}x{out_dim}) p={p} k={k} jp={jp}"
                        );
                    }
                }
            }
            if layer.compact_stride > 0 {
                for k in 0..in_dim {
                    for j in 0..layer.compact_stride {
                        let expected = if j < out_dim {
                            w_rm[j * in_dim + k]
                        } else {
                            0.0f32
                        };
                        assert_eq!(
                            layer.w_compact[k * layer.compact_stride + j].to_bits(),
                            expected.to_bits(),
                            "w_compact mismatch ({in_dim}x{out_dim}) k={k} j={j}"
                        );
                    }
                }
            }
        }

        // Verify Model drops unused w_panels on narrow output layers (out_dim <= 8),
        // while retaining w_panels on hidden layers even when hidden out_dim <= 8.
        let w0 = vec![0.1f32; 6 * 196];
        let b0 = vec![0.0f32; 6];
        let w1 = vec![0.2f32; 5 * 6];
        let b1 = vec![0.0f32; 5];
        let m = Model::from_raw_layers(
            196,
            Activation::Relu,
            OutputMode::Prob5,
            vec![6],
            &[&w0, &w1],
            &[&b0, &b1],
        )
        .unwrap();
        assert!(!m.layers()[0].w_panels.is_empty());
        assert!(m.layers()[1].w_panels.is_empty());
        assert_eq!(m.layers()[1].compact_stride, 8);
        assert_eq!(m.layers()[1].w_compact.len(), 6 * 8);
    }
}
