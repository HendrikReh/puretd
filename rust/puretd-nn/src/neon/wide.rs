//! Apple Silicon SME fast path for the 5L-Wide Prob5 match network.
//! Only the hidden layers use SME. The output head and any partial tile
//! use the same evaluator as a single-board search.
use super::{run_output_layer, EvalScratch, Model, BASE_FEATURES_196};
use crate::PROB5_OUTPUTS;
use std::sync::OnceLock;

const TILE: usize = 32;
const CHUNK: usize = 2 * TILE;
const MAX_DIM: usize = 768;
const LAST_DIM: usize = 256;

#[repr(C)]
struct Layer {
    weights: *const f32,
    bias: *const f32,
    input: usize,
    output: usize,
}

unsafe extern "C" {
    fn puretd_wide(
        layers: *const Layer,
        count: usize,
        src: *const f32,
        stride: usize,
        dst: *mut f32,
        ld: usize,
        rows: usize,
        a: *mut f32,
        b: *mut f32,
        offsets: *mut u16,
    ) -> bool;
}

fn has_sme() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        let mut supported = 0i32;
        let mut size = size_of_val(&supported);
        // SAFETY: the name is NUL terminated, and sysctl gets a writable int
        // and its byte length. No code compiled for M4 runs before this probe.
        let rc = unsafe {
            libc::sysctlbyname(
                c"hw.optional.arm.FEAT_SME".as_ptr(),
                (&raw mut supported).cast(),
                &mut size,
                std::ptr::null_mut(),
                0,
            )
        };
        rc == 0 && supported != 0
    })
}

/// Return the number of complete rows evaluated, zero on older Macs.
pub(super) fn forward(
    model: &Model,
    inputs: &[f32],
    out: &mut [f32],
    scratch: &mut EvalScratch,
) -> usize {
    let n = inputs.len() / BASE_FEATURES_196;
    if n < TILE || !model.is_wide_match_model() || !has_sme() {
        return 0;
    }
    scratch.ensure(MAX_DIM, CHUNK);
    let layers: [_; 5] = std::array::from_fn(|i| {
        let l = &model.layers()[i];
        Layer {
            weights: l.w_panels.as_ptr(),
            bias: l.bias.as_ptr(),
            input: l.in_dim,
            output: l.out_dim,
        }
    });
    let mut row = 0;
    while n - row >= TILE {
        let rows = (n - row).min(CHUNK) / TILE * TILE;
        // SAFETY: the model shape guarantees full 32-wide weight panels, bias
        // vectors, and offsets <= 767*32. Each pack buffer holds TILE*MAX_DIM
        // floats and k_off holds two MAX_DIM lists. The destination holds CHUNK
        // rows of LAST_DIM floats, disjoint from both packing buffers.
        let ok = unsafe {
            puretd_wide(
                layers.as_ptr(),
                layers.len(),
                inputs[row * BASE_FEATURES_196..].as_ptr(),
                BASE_FEATURES_196,
                scratch.buf[0].as_mut_ptr(),
                LAST_DIM,
                rows,
                scratch.buf[1].as_mut_ptr(),
                scratch.xv.as_mut_ptr(),
                scratch.k_off.as_mut_ptr(),
            )
        };
        if !ok {
            break;
        }
        run_output_layer(
            &model.layers()[layers.len()],
            model.output_mode(),
            0,
            LAST_DIM,
            rows,
            &mut out[row * PROB5_OUTPUTS..(row + rows) * PROB5_OUTPUTS],
            scratch,
        );
        row += rows;
    }
    row
}
