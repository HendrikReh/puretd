//! C-ABI static library bridging `puretd-nn`'s Apple Silicon NEON forward pass
//! to `c_api/puretd_backend.h` (`c_api/backend_neon.c`).
//!
//! Identical models opened multiple times in the same process (e.g. threaded
//! self-play workers) share a single immutable `Arc<Model>` so packed weights
//! stay resident in Apple Silicon's shared L2 cache.

use std::ffi::{c_char, c_int, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::{Arc, Mutex, OnceLock, Weak};

use puretd_nn::{Activation, EvalScratch, Model, OutputMode, PANEL_WIDTH};

pub struct NeonBackend {
    model: Arc<Model>,
    scratch: EvalScratch,
    desc: CString,
}

#[derive(Clone, PartialEq, Eq)]
struct ModelKey {
    input_size: usize,
    activation: i32,
    output_mode: i32,
    hidden_sizes: Vec<usize>,
    hash_lo: u64,
    hash_hi: u64,
    total_floats: usize,
}

type ModelCache = Mutex<Vec<(ModelKey, Weak<Model>)>>;

fn hash_model_weights(
    input_size: usize,
    act: Activation,
    om: OutputMode,
    hidden_sizes: &[usize],
    w_slices: &[&[f32]],
    b_slices: &[&[f32]],
) -> ModelKey {
    let activation = act as i32;
    let output_mode = om as i32;
    // Two independent 64-bit hashes (FNV-1a + splitmix-mixed lane) over exact f32 bits.
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x9e3779b97f4a7c15;
    let mut mix = |v: u64| {
        h1 ^= v;
        h1 = h1.wrapping_mul(0x100000001b3);
        let mut z = h2.wrapping_add(v ^ 0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        h2 = z ^ (z >> 31);
    };
    mix(input_size as u64);
    mix(activation as u64);
    mix(output_mode as u64);
    let mut total_floats = 0usize;
    for &hs in hidden_sizes {
        mix(hs as u64);
    }
    for (ws, bs) in w_slices.iter().zip(b_slices.iter()) {
        total_floats += ws.len() + bs.len();
        for &f in *ws {
            mix(f.to_bits() as u64);
        }
        for &f in *bs {
            mix(f.to_bits() as u64);
        }
    }
    ModelKey {
        input_size,
        activation,
        output_mode,
        hidden_sizes: hidden_sizes.to_vec(),
        hash_lo: h1,
        hash_hi: h2,
        total_floats,
    }
}

fn model_cache() -> &'static ModelCache {
    static CACHE: OnceLock<ModelCache> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Vec::new()))
}

fn get_or_build_model(
    input_size: usize,
    act: Activation,
    om: OutputMode,
    hidden_sizes: Vec<usize>,
    w_slices: &[&[f32]],
    b_slices: &[&[f32]],
) -> Result<Arc<Model>, String> {
    let key = hash_model_weights(input_size, act, om, &hidden_sizes, w_slices, b_slices);
    if let Ok(mut guard) = model_cache().lock() {
        guard.retain(|(_, w)| w.strong_count() > 0);
        for (k, weak) in guard.iter() {
            if *k == key {
                if let Some(arc) = weak.upgrade() {
                    return Ok(arc);
                }
            }
        }
    }

    let model = Arc::new(
        Model::from_raw_layers(input_size, act, om, hidden_sizes, w_slices, b_slices)
            .map_err(|e| e.to_string())?,
    );

    if let Ok(mut guard) = model_cache().lock() {
        guard.retain(|(_, w)| w.strong_count() > 0);
        guard.push((key, Arc::downgrade(&model)));
    }
    Ok(model)
}

/// Create a NEON forward backend from unpacked `NNModel` arrays.
/// Returns NULL on invalid arguments or error (message written to stderr).
///
/// # Safety
/// `layer_in`, `layer_out`, `weights`, and `biases` must each point to at least
/// `num_hidden + 1` valid elements, and each `weights[l]` / `biases[l]` must
/// point to at least `layer_out[l] * layer_in[l]` / `layer_out[l]` valid `f32`s.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn puretd_neon_backend_create(
    num_hidden: c_int,
    input_size: c_int,
    activation: c_int,
    output_mode: c_int,
    layer_in: *const c_int,
    layer_out: *const c_int,
    weights: *const *const f32,
    biases: *const *const f32,
) -> *mut NeonBackend {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<Box<NeonBackend>, String> {
        if num_hidden <= 0 || input_size <= 0 {
            return Err(format!(
                "invalid model dims: num_hidden={num_hidden}, input_size={input_size}"
            ));
        }
        if layer_in.is_null() || layer_out.is_null() || weights.is_null() || biases.is_null() {
            return Err("null layer array pointer".to_string());
        }

        let nh = num_hidden as usize;
        let total = nh + 1;
        let lin = slice::from_raw_parts(layer_in, total);
        let lout = slice::from_raw_parts(layer_out, total);
        let w_ptrs = slice::from_raw_parts(weights, total);
        let b_ptrs = slice::from_raw_parts(biases, total);

        let act = Activation::from_i32(activation).map_err(|e| e.to_string())?;
        let om = OutputMode::from_i32(output_mode).map_err(|e| e.to_string())?;

        let mut hidden_sizes = Vec::with_capacity(nh);
        for &h in &lout[..nh] {
            if h <= 0 {
                return Err(format!("invalid hidden size {h}"));
            }
            hidden_sizes.push(h as usize);
        }

        let mut w_slices = Vec::with_capacity(total);
        let mut b_slices = Vec::with_capacity(total);
        for l in 0..total {
            if lin[l] <= 0 || lout[l] <= 0 {
                return Err(format!("invalid layer {l} dims: {}x{}", lout[l], lin[l]));
            }
            if w_ptrs[l].is_null() || b_ptrs[l].is_null() {
                return Err(format!("null weight/bias pointer at layer {l}"));
            }
            let rows = lout[l] as usize;
            let cols = lin[l] as usize;
            let w_len = rows
                .checked_mul(cols)
                .ok_or_else(|| format!("layer {l} weight count overflow"))?;
            w_slices.push(slice::from_raw_parts(w_ptrs[l], w_len));
            b_slices.push(slice::from_raw_parts(b_ptrs[l], rows));
        }

        let model = get_or_build_model(
            input_size as usize,
            act,
            om,
            hidden_sizes,
            &w_slices,
            &b_slices,
        )?;

        let scratch = EvalScratch::new(&model);
        let arch = if cfg!(target_arch = "aarch64") {
            "aarch64"
        } else {
            "scalar"
        };
        let desc_str = format!("neon {arch} puretd-nn panel{PANEL_WIDTH} mr<=3");
        let desc = CString::new(desc_str).unwrap_or_else(|_| CString::new("neon").unwrap());

        Ok(Box::new(NeonBackend {
            model,
            scratch,
            desc,
        }))
    }));

    match res {
        Ok(Ok(boxed)) => Box::into_raw(boxed),
        Ok(Err(msg)) => {
            eprintln!("backend_neon: {msg}");
            ptr::null_mut()
        }
        Err(_) => {
            eprintln!("backend_neon: panic in create");
            ptr::null_mut()
        }
    }
}

/// Destroy a backend instance created by `puretd_neon_backend_create`.
///
/// # Safety
/// `b` must either be NULL or a pointer previously returned by
/// `puretd_neon_backend_create` that has not already been destroyed.
#[no_mangle]
pub unsafe extern "C" fn puretd_neon_backend_destroy(b: *mut NeonBackend) {
    if !b.is_null() {
        let _ = catch_unwind(AssertUnwindSafe(|| {
            drop(Box::from_raw(b));
        }));
    }
}

/// Run the forward pass on `n` rows at row stride `ldx`.
///
/// # Safety
/// `b` must be a valid live `NeonBackend` pointer used exclusively on one thread;
/// `x` must be readable for `(n - 1) * ldx + input_size` floats and `out` writable
/// for `n * output_dim` floats when `n > 0`.
#[no_mangle]
pub unsafe extern "C" fn puretd_neon_backend_forward(
    b: *mut NeonBackend,
    x: *const f32,
    ldx: c_int,
    n: c_int,
    out: *mut f32,
) {
    if b.is_null() || x.is_null() || out.is_null() || n <= 0 || ldx <= 0 {
        return;
    }
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let backend = &mut *b;
        let n_rows = n as usize;
        let stride = ldx as usize;
        let in_dim = backend.model.input_size();
        let out_dim = backend.model.output_dim();
        if stride < in_dim {
            return;
        }
        let Some(x_len) = (n_rows - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(in_dim))
        else {
            return;
        };
        let Some(out_len) = n_rows.checked_mul(out_dim) else {
            return;
        };
        let x_slice = slice::from_raw_parts(x, x_len);
        let out_slice = slice::from_raw_parts_mut(out, out_len);
        backend
            .model
            .forward_batch(x_slice, stride, n_rows, out_slice, &mut backend.scratch);
    }));
}

/// Return a null-terminated description string owned by the backend instance.
///
/// # Safety
/// `b` must either be NULL or a valid live `NeonBackend` pointer.
#[no_mangle]
pub unsafe extern "C" fn puretd_neon_backend_describe(b: *const NeonBackend) -> *const c_char {
    if b.is_null() {
        return c"neon".as_ptr();
    }
    (*b).desc.as_ptr()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CStr;

    struct SyntheticLayers {
        lin: Vec<c_int>,
        lout: Vec<c_int>,
        ws: Vec<Vec<f32>>,
        bs: Vec<Vec<f32>>,
    }

    fn make_synthetic_layers(
        in_dim: usize,
        hidden: &[usize],
        out_dim: usize,
        seed: u32,
    ) -> SyntheticLayers {
        let mut lin = Vec::new();
        let mut lout = Vec::new();
        let mut ws = Vec::new();
        let mut bs = Vec::new();
        let mut state = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let mut next_f32 = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            let u = ((state >> 8) as f32) / ((1u32 << 24) as f32);
            (u - 0.5) * 0.4
        };
        let mut prev = in_dim;
        for &h in hidden.iter().chain(std::iter::once(&out_dim)) {
            lin.push(prev as c_int);
            lout.push(h as c_int);
            ws.push((0..h * prev).map(|_| next_f32()).collect());
            bs.push((0..h).map(|_| next_f32()).collect());
            prev = h;
        }
        SyntheticLayers { lin, lout, ws, bs }
    }

    unsafe fn create_from(
        in_dim: usize,
        act: Activation,
        om: OutputMode,
        hidden: &[usize],
        seed: u32,
    ) -> *mut NeonBackend {
        let layers = make_synthetic_layers(in_dim, hidden, om.output_dim(), seed);
        let w_ptrs: Vec<*const f32> = layers.ws.iter().map(|v| v.as_ptr()).collect();
        let b_ptrs: Vec<*const f32> = layers.bs.iter().map(|v| v.as_ptr()).collect();
        puretd_neon_backend_create(
            hidden.len() as c_int,
            in_dim as c_int,
            act as c_int,
            om as c_int,
            layers.lin.as_ptr(),
            layers.lout.as_ptr(),
            w_ptrs.as_ptr(),
            b_ptrs.as_ptr(),
        )
    }

    #[test]
    fn create_forward_zero_ulp_tight_vs_padded_and_single() {
        let in_dim = 37usize;
        let stride_pad = in_dim + 11;
        let n = 19usize;

        for (om, out_dim) in [
            (OutputMode::Equity, 1usize),
            (OutputMode::Probability, 1usize),
            (OutputMode::Prob5, 5usize),
        ] {
            unsafe {
                let b = create_from(in_dim, Activation::Relu, om, &[48, 32], 17 + out_dim as u32);
                assert!(!b.is_null());
                let desc = CStr::from_ptr(puretd_neon_backend_describe(b))
                    .to_str()
                    .unwrap();
                assert!(desc.starts_with("neon "), "unexpected desc: {desc}");

                let mut x_tight = vec![0.0f32; n * in_dim];
                let mut x_pad = vec![99.0f32; n * stride_pad];
                for r in 0..n {
                    for c in 0..in_dim {
                        let v = if (r * 7 + c * 3) % 5 == 0 {
                            ((r + c) % 11) as f32 * 0.1
                        } else {
                            0.0
                        };
                        x_tight[r * in_dim + c] = v;
                        x_pad[r * stride_pad + c] = v;
                    }
                }

                let mut y_tight = vec![0.0f32; n * out_dim];
                let mut y_pad = vec![0.0f32; n * out_dim];
                let mut y_single = vec![0.0f32; n * out_dim];
                puretd_neon_backend_forward(
                    b,
                    x_tight.as_ptr(),
                    in_dim as c_int,
                    n as c_int,
                    y_tight.as_mut_ptr(),
                );
                puretd_neon_backend_forward(
                    b,
                    x_pad.as_ptr(),
                    stride_pad as c_int,
                    n as c_int,
                    y_pad.as_mut_ptr(),
                );
                for r in 0..n {
                    puretd_neon_backend_forward(
                        b,
                        x_tight[r * in_dim..].as_ptr(),
                        in_dim as c_int,
                        1,
                        y_single[r * out_dim..].as_mut_ptr(),
                    );
                }

                for i in 0..y_tight.len() {
                    assert_eq!(y_tight[i].to_bits(), y_pad[i].to_bits(), "pad drift at {i}");
                    assert_eq!(
                        y_tight[i].to_bits(),
                        y_single[i].to_bits(),
                        "batch drift at {i}"
                    );
                    assert!(y_tight[i].is_finite());
                }

                // n == 0 and ldx < in_dim must be safe no-ops.
                let mut sentinel = vec![42.0f32; out_dim];
                puretd_neon_backend_forward(
                    b,
                    x_tight.as_ptr(),
                    in_dim as c_int,
                    0,
                    sentinel.as_mut_ptr(),
                );
                puretd_neon_backend_forward(
                    b,
                    x_tight.as_ptr(),
                    (in_dim - 1) as c_int,
                    1,
                    sentinel.as_mut_ptr(),
                );
                assert!(sentinel.iter().all(|&v| v == 42.0));

                puretd_neon_backend_destroy(b);
            }
        }
    }

    #[test]
    fn identical_weights_share_arc_and_distinct_weights_do_not() {
        unsafe {
            let b1 = create_from(200, Activation::Relu, OutputMode::Equity, &[32, 16], 99);
            let b2 = create_from(200, Activation::Relu, OutputMode::Equity, &[32, 16], 99);
            let b3 = create_from(200, Activation::Relu, OutputMode::Equity, &[32, 16], 100);
            assert!(!b1.is_null() && !b2.is_null() && !b3.is_null());

            assert!(Arc::ptr_eq(&(*b1).model, &(*b2).model));
            assert!(!Arc::ptr_eq(&(*b1).model, &(*b3).model));

            puretd_neon_backend_destroy(b1);
            puretd_neon_backend_destroy(b2);
            puretd_neon_backend_destroy(b3);
        }
    }

    #[test]
    fn invalid_ffi_arguments_fail_safely() {
        unsafe {
            assert!(puretd_neon_backend_create(
                0,
                196,
                0,
                1,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null()
            )
            .is_null());
            assert!(puretd_neon_backend_create(
                1,
                196,
                99,
                1,
                ptr::null(),
                ptr::null(),
                ptr::null(),
                ptr::null()
            )
            .is_null());
            assert_eq!(
                CStr::from_ptr(puretd_neon_backend_describe(ptr::null()))
                    .to_str()
                    .unwrap(),
                "neon"
            );
            puretd_neon_backend_destroy(ptr::null_mut());
            puretd_neon_backend_forward(ptr::null_mut(), ptr::null(), 1, 1, ptr::null_mut());
        }
    }
}
