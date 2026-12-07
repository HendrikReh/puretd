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
use std::sync::{Arc, Condvar, Mutex, OnceLock, Weak};

use puretd_nn::{
    Activation, CubeContext, CubePerspective, EngineKind, EvalScratch, Model, OutputMode,
    BASE_FEATURES_196, PANEL_WIDTH,
};

pub struct NeonBackend {
    model: Arc<Model>,
    activation: i32,
    output_mode: i32,
    version_id: u64,
    scratch: EvalScratch,
    desc: CString,
}

#[derive(Clone, PartialEq, Eq)]
enum ModelKey {
    Versioned {
        version_id: u64,
        input_size: usize,
        activation: i32,
        output_mode: i32,
        hidden_sizes: Vec<usize>,
    },
    Hashed {
        input_size: usize,
        activation: i32,
        output_mode: i32,
        hidden_sizes: Vec<usize>,
        hash_lo: u64,
        hash_hi: u64,
        total_floats: usize,
    },
}

enum PendingState {
    Building,
    Done(Result<Arc<Model>, String>),
}

struct PendingBuild {
    state: Mutex<PendingState>,
    cv: Condvar,
}

enum CacheEntry {
    Ready(Weak<Model>),
    Pending(Arc<PendingBuild>),
}

type ModelCache = Mutex<Vec<(ModelKey, CacheEntry)>>;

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
    ModelKey::Hashed {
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

struct PrewarmPins {
    slots: [Option<Arc<Model>>; 2],
    next: usize,
}

fn prewarm_pins() -> &'static Mutex<PrewarmPins> {
    static PINS: OnceLock<Mutex<PrewarmPins>> = OnceLock::new();
    PINS.get_or_init(|| {
        Mutex::new(PrewarmPins {
            slots: [None, None],
            next: 0,
        })
    })
}

fn pin_prewarmed_model(model: Arc<Model>) {
    if let Ok(mut guard) = prewarm_pins().lock() {
        if guard
            .slots
            .iter()
            .any(|s| matches!(s, Some(existing) if Arc::ptr_eq(existing, &model)))
        {
            return;
        }
        let idx = guard.next;
        guard.slots[idx] = Some(model);
        guard.next = idx ^ 1;
    }
}

fn lookup_cached_model(key: &ModelKey) -> Result<Option<Arc<Model>>, String> {
    let cache = model_cache();
    let existing_pending = {
        let mut guard = cache
            .lock()
            .map_err(|_| "model cache mutex poisoned".to_string())?;
        guard.retain(|(_, entry)| !matches!(entry, CacheEntry::Ready(w) if w.strong_count() == 0));
        let mut found_pending = None;
        for (k, entry) in guard.iter() {
            if *k == *key {
                match entry {
                    CacheEntry::Ready(weak) => {
                        if let Some(arc) = weak.upgrade() {
                            return Ok(Some(arc));
                        }
                    }
                    CacheEntry::Pending(p) => {
                        found_pending = Some(Arc::clone(p));
                        break;
                    }
                }
            }
        }
        found_pending
    };

    if let Some(p) = existing_pending {
        let mut st = p
            .state
            .lock()
            .map_err(|_| "pending model mutex poisoned".to_string())?;
        loop {
            match &*st {
                PendingState::Building => {
                    st =
                        p.cv.wait(st)
                            .map_err(|_| "pending model condvar poisoned".to_string())?;
                }
                PendingState::Done(res) => return res.clone().map(Some),
            }
        }
    }
    Ok(None)
}

struct PendingCleanupGuard<'a> {
    cache: &'a ModelCache,
    pending: Arc<PendingBuild>,
    completed: bool,
}

impl Drop for PendingCleanupGuard<'_> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        if let Ok(mut guard) = self.cache.lock() {
            guard.retain(|(_, entry)| {
                !matches!(entry, CacheEntry::Pending(p) if Arc::ptr_eq(p, &self.pending))
            });
        }
        if let Ok(mut st) = self.pending.state.lock() {
            *st = PendingState::Done(Err("model build panicked".to_string()));
            self.pending.cv.notify_all();
        }
    }
}

fn get_or_build_with<F>(key: ModelKey, build: F) -> Result<Arc<Model>, String>
where
    F: FnOnce() -> Result<Model, String>,
{
    let cache = model_cache();
    let pending = loop {
        let existing_pending = {
            let mut guard = cache
                .lock()
                .map_err(|_| "model cache mutex poisoned".to_string())?;
            guard.retain(
                |(_, entry)| !matches!(entry, CacheEntry::Ready(w) if w.strong_count() == 0),
            );

            let mut found_ready = None;
            let mut found_pending = None;
            for (k, entry) in guard.iter() {
                if *k == key {
                    match entry {
                        CacheEntry::Ready(weak) => {
                            if let Some(arc) = weak.upgrade() {
                                found_ready = Some(arc);
                                break;
                            }
                        }
                        CacheEntry::Pending(p) => {
                            found_pending = Some(Arc::clone(p));
                            break;
                        }
                    }
                }
            }
            if let Some(arc) = found_ready {
                return Ok(arc);
            }
            if let Some(p) = found_pending {
                Some(p)
            } else {
                let p = Arc::new(PendingBuild {
                    state: Mutex::new(PendingState::Building),
                    cv: Condvar::new(),
                });
                guard.push((key.clone(), CacheEntry::Pending(Arc::clone(&p))));
                break p;
            }
        };

        if let Some(p) = existing_pending {
            let mut st = p
                .state
                .lock()
                .map_err(|_| "pending model mutex poisoned".to_string())?;
            loop {
                match &*st {
                    PendingState::Building => {
                        st =
                            p.cv.wait(st)
                                .map_err(|_| "pending model condvar poisoned".to_string())?;
                    }
                    PendingState::Done(res) => return res.clone(),
                }
            }
        }
    };

    let mut cleanup = PendingCleanupGuard {
        cache,
        pending: Arc::clone(&pending),
        completed: false,
    };

    let result = build().map(Arc::new);

    if let Ok(mut guard) = cache.lock() {
        guard.retain(|(_, entry)| !matches!(entry, CacheEntry::Ready(w) if w.strong_count() == 0));
        if let Some(pos) = guard.iter().position(
            |(_, entry)| matches!(entry, CacheEntry::Pending(p) if Arc::ptr_eq(p, &pending)),
        ) {
            match &result {
                Ok(arc) => {
                    guard[pos].1 = CacheEntry::Ready(Arc::downgrade(arc));
                }
                Err(_) => {
                    guard.swap_remove(pos);
                }
            }
        } else if let Ok(arc) = &result {
            guard.push((key, CacheEntry::Ready(Arc::downgrade(arc))));
        }
    }

    if let Ok(mut st) = pending.state.lock() {
        *st = PendingState::Done(result.clone());
        pending.cv.notify_all();
    }
    cleanup.completed = true;

    result
}

fn get_or_build_model(
    input_size: usize,
    act: Activation,
    om: OutputMode,
    hidden_sizes: Vec<usize>,
    w_slices: &[&[f32]],
    b_slices: &[&[f32]],
    version_id: u64,
) -> Result<Arc<Model>, String> {
    let key = if version_id != 0 {
        ModelKey::Versioned {
            version_id,
            input_size,
            activation: act as i32,
            output_mode: om as i32,
            hidden_sizes: hidden_sizes.clone(),
        }
    } else {
        hash_model_weights(input_size, act, om, &hidden_sizes, w_slices, b_slices)
    };
    get_or_build_with(key, || {
        Model::from_raw_layers(input_size, act, om, hidden_sizes, w_slices, b_slices)
            .map_err(|e| e.to_string())
    })
}

#[allow(clippy::too_many_arguments)]
unsafe fn build_model_from_ffi(
    num_hidden: c_int,
    input_size: c_int,
    activation: c_int,
    output_mode: c_int,
    layer_in: *const c_int,
    layer_out: *const c_int,
    weights: *const *const f32,
    biases: *const *const f32,
    version_id: u64,
) -> Result<Arc<Model>, String> {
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

    get_or_build_model(
        input_size as usize,
        act,
        om,
        hidden_sizes,
        &w_slices,
        &b_slices,
        version_id,
    )
}

/// Create a NEON forward backend from in-memory fp32 weights with an optional
/// monotonic `version_id` cache key (`0` = hash weights, `>0` = O(1) key).
/// Returns NULL on invalid arguments or error (message written to stderr).
///
/// # Safety
/// `layer_in`, `layer_out`, `weights`, and `biases` must each point to at least
/// `num_hidden + 1` valid elements, and each `weights[l]` / `biases[l]` must
/// point to at least `layer_out[l] * layer_in[l]` / `layer_out[l]` valid `f32`s.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn puretd_neon_backend_create_from_memory(
    num_hidden: c_int,
    input_size: c_int,
    activation: c_int,
    output_mode: c_int,
    layer_in: *const c_int,
    layer_out: *const c_int,
    weights: *const *const f32,
    biases: *const *const f32,
    version_id: u64,
) -> *mut NeonBackend {
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<Box<NeonBackend>, String> {
        let model = build_model_from_ffi(
            num_hidden,
            input_size,
            activation,
            output_mode,
            layer_in,
            layer_out,
            weights,
            biases,
            version_id,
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
            activation,
            output_mode,
            version_id,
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

/// Swap the shared `Arc<Model>` inside an existing `NeonBackend`, keeping its
/// `EvalScratch` allocation alive when layer shapes are unchanged.
/// Returns 0 on success, -1 on failure (leaving `b` intact).
///
/// # Safety
/// `b` must be a valid live `NeonBackend` pointer used exclusively on one thread;
/// layer pointer invariants match `puretd_neon_backend_create_from_memory`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn puretd_neon_backend_reload(
    b: *mut NeonBackend,
    num_hidden: c_int,
    input_size: c_int,
    activation: c_int,
    output_mode: c_int,
    layer_in: *const c_int,
    layer_out: *const c_int,
    weights: *const *const f32,
    biases: *const *const f32,
    version_id: u64,
) -> c_int {
    if b.is_null() {
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let model = build_model_from_ffi(
            num_hidden,
            input_size,
            activation,
            output_mode,
            layer_in,
            layer_out,
            weights,
            biases,
            version_id,
        )?;
        let backend = &mut *b;
        let needs_scratch = backend.model.input_size() != model.input_size()
            || backend.model.hidden_sizes() != model.hidden_sizes()
            || backend.model.output_dim() != model.output_dim();
        backend.model = model;
        backend.activation = activation;
        backend.output_mode = output_mode;
        backend.version_id = version_id;
        if needs_scratch {
            backend.scratch = EvalScratch::new(&backend.model);
        }
        Ok(())
    }));

    match res {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            eprintln!("backend_neon: reload failed: {msg}");
            -1
        }
        Err(_) => {
            eprintln!("backend_neon: panic in reload");
            -1
        }
    }
}

/// O(1) swap of `Arc<Model>` inside `b` to a previously cached `version_id` (> 0).
/// Returns 0 on cache hit and swap, -1 on cache miss or invalid args.
///
/// # Safety
/// `b` must be a valid live `NeonBackend` pointer used exclusively on one thread.
#[no_mangle]
pub unsafe extern "C" fn puretd_neon_backend_reload_version(
    b: *mut NeonBackend,
    version_id: u64,
) -> c_int {
    if b.is_null() || version_id == 0 {
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<bool, String> {
        let backend = &mut *b;
        if backend.version_id == version_id {
            return Ok(true);
        }
        let key = ModelKey::Versioned {
            version_id,
            input_size: backend.model.input_size(),
            activation: backend.activation,
            output_mode: backend.output_mode,
            hidden_sizes: backend.model.hidden_sizes().to_vec(),
        };
        if let Some(model) = lookup_cached_model(&key)? {
            backend.model = model;
            backend.version_id = version_id;
            Ok(true)
        } else {
            Ok(false)
        }
    }));

    match res {
        Ok(Ok(true)) => 0,
        _ => -1,
    }
}

/// Pre-pack and pin a versioned `Arc<Model>` into the shared cache without
/// allocating an `EvalScratch`. Returns 0 on success, -1 on error.
///
/// # Safety
/// Same layer pointer invariants as `puretd_neon_backend_create_from_memory`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn puretd_neon_backend_prewarm(
    num_hidden: c_int,
    input_size: c_int,
    activation: c_int,
    output_mode: c_int,
    layer_in: *const c_int,
    layer_out: *const c_int,
    weights: *const *const f32,
    biases: *const *const f32,
    version_id: u64,
) -> c_int {
    if version_id == 0 {
        return -1;
    }
    let res = catch_unwind(AssertUnwindSafe(|| -> Result<(), String> {
        let model = build_model_from_ffi(
            num_hidden,
            input_size,
            activation,
            output_mode,
            layer_in,
            layer_out,
            weights,
            biases,
            version_id,
        )?;
        pin_prewarmed_model(model);
        Ok(())
    }));

    match res {
        Ok(Ok(())) => 0,
        Ok(Err(msg)) => {
            eprintln!("backend_neon: prewarm failed: {msg}");
            -1
        }
        Err(_) => {
            eprintln!("backend_neon: panic in prewarm");
            -1
        }
    }
}

/// Create a NEON forward backend from unpacked `NNModel` arrays (content-hashed).
///
/// # Safety
/// Same as `puretd_neon_backend_create_from_memory`.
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
    puretd_neon_backend_create_from_memory(
        num_hidden,
        input_size,
        activation,
        output_mode,
        layer_in,
        layer_out,
        weights,
        biases,
        0,
    )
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

fn persp_from_c(p: c_int) -> Option<CubePerspective> {
    match p {
        0 => Some(CubePerspective::Centered),
        1 => Some(CubePerspective::Mine),
        2 => Some(CubePerspective::Theirs),
        _ => None,
    }
}

/// Evaluate `n` cubeful boards (196 base features at stride `ldx`) under two
/// cube contexts via `puretd_nn::Model::forward_cubeful_contexts_batch`
/// (0-ULP bit-identical to two independent 200-feature forwards).
/// Returns 1 if handled natively, 0 to fall back.
///
/// # Safety
/// `b` must be a valid live `NeonBackend` pointer used exclusively on one thread;
/// `x_base` must be readable for `(n - 1) * ldx + 196` floats and `out0`/`out1`
/// writable for `n` floats when `n > 0`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub unsafe extern "C" fn puretd_neon_backend_forward_cubeful2(
    b: *mut NeonBackend,
    x_base: *const f32,
    ldx: c_int,
    n: c_int,
    persp0: c_int,
    ica0: c_int,
    persp1: c_int,
    ica1: c_int,
    out0: *mut f32,
    out1: *mut f32,
) -> c_int {
    if b.is_null() || x_base.is_null() || out0.is_null() || out1.is_null() || n < 0 {
        return 0;
    }
    let (Some(p0), Some(p1)) = (persp_from_c(persp0), persp_from_c(persp1)) else {
        return 0;
    };
    let res = catch_unwind(AssertUnwindSafe(|| -> bool {
        let backend = &mut *b;
        if backend.model.kind() != EngineKind::Cubeful
            || backend.model.input_size() != BASE_FEATURES_196 + 4
            || backend.model.output_dim() != 1
        {
            return false;
        }
        let stride = ldx as usize;
        if ldx <= 0 || stride < BASE_FEATURES_196 {
            return false;
        }
        let n_boards = n as usize;
        if n_boards == 0 {
            return true;
        }
        let Some(x_len) = (n_boards - 1)
            .checked_mul(stride)
            .and_then(|v| v.checked_add(BASE_FEATURES_196))
        else {
            return false;
        };
        let x_slice = slice::from_raw_parts(x_base, x_len);
        let out0_slice = slice::from_raw_parts_mut(out0, n_boards);
        let out1_slice = slice::from_raw_parts_mut(out1, n_boards);
        let ctxs = [
            CubeContext::new(p0, ica0 != 0),
            CubeContext::new(p1, ica1 != 0),
        ];
        const CHUNK_BOARDS: usize = 128;
        let mut tmp = [0.0f32; CHUNK_BOARDS * 2];
        let mut off = 0usize;
        while off < n_boards {
            let nb = (n_boards - off).min(CHUNK_BOARDS);
            backend.model.forward_cubeful_contexts_batch(
                &x_slice[off * stride..],
                stride,
                nb,
                &ctxs,
                &mut tmp[..nb * 2],
                &mut backend.scratch,
            );
            for i in 0..nb {
                out0_slice[off + i] = tmp[2 * i];
                out1_slice[off + i] = tmp[2 * i + 1];
            }
            off += nb;
        }
        true
    }));
    match res {
        Ok(true) => 1,
        _ => 0,
    }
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

    #[test]
    fn single_flight_dedup_builds_once_under_14_concurrent_callers() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Barrier;
        use std::thread;
        use std::time::Duration;

        const N_THREADS: usize = 14;
        let in_dim = 64usize;
        let hidden = vec![32usize, 32usize];
        let layers = Arc::new(make_synthetic_layers(in_dim, &hidden, 1, 7777));
        let w_slices: Vec<&[f32]> = layers.ws.iter().map(|v| v.as_slice()).collect();
        let b_slices: Vec<&[f32]> = layers.bs.iter().map(|v| v.as_slice()).collect();
        let key = hash_model_weights(
            in_dim,
            Activation::Relu,
            OutputMode::Equity,
            &hidden,
            &w_slices,
            &b_slices,
        );

        let barrier = Arc::new(Barrier::new(N_THREADS));
        let build_count = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::with_capacity(N_THREADS);

        for _ in 0..N_THREADS {
            let barrier = Arc::clone(&barrier);
            let build_count = Arc::clone(&build_count);
            let layers = Arc::clone(&layers);
            let hidden = hidden.clone();
            let key = key.clone();
            handles.push(thread::spawn(move || {
                let w_slices: Vec<&[f32]> = layers.ws.iter().map(|v| v.as_slice()).collect();
                let b_slices: Vec<&[f32]> = layers.bs.iter().map(|v| v.as_slice()).collect();
                barrier.wait();
                get_or_build_with(key, || {
                    build_count.fetch_add(1, Ordering::SeqCst);
                    // Hold briefly so all 13 peer threads contend on the Pending entry.
                    thread::sleep(Duration::from_millis(20));
                    Model::from_raw_layers(
                        in_dim,
                        Activation::Relu,
                        OutputMode::Equity,
                        hidden,
                        &w_slices,
                        &b_slices,
                    )
                    .map_err(|e| e.to_string())
                })
                .expect("single-flight build must succeed")
            }));
        }

        let models: Vec<Arc<Model>> = handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(
            build_count.load(Ordering::SeqCst),
            1,
            "expected exactly 1 Model build across {N_THREADS} concurrent callers"
        );
        for m in &models[1..] {
            assert!(
                Arc::ptr_eq(&models[0], m),
                "all {N_THREADS} threads must share the same Arc<Model>"
            );
        }

        // Also verify FFI entrypoint shares a single Arc<Model> across 14 concurrent threads.
        let ffi_barrier = Arc::new(Barrier::new(N_THREADS));
        let ffi_layers = Arc::new(make_synthetic_layers(in_dim, &hidden, 5, 8888));
        let mut ffi_handles = Vec::with_capacity(N_THREADS);
        for _ in 0..N_THREADS {
            let b = Arc::clone(&ffi_barrier);
            let l = Arc::clone(&ffi_layers);
            let nh = hidden.len() as c_int;
            ffi_handles.push(thread::spawn(move || unsafe {
                let w_ptrs: Vec<*const f32> = l.ws.iter().map(|v| v.as_ptr()).collect();
                let b_ptrs: Vec<*const f32> = l.bs.iter().map(|v| v.as_ptr()).collect();
                b.wait();
                let ptr = puretd_neon_backend_create(
                    nh,
                    in_dim as c_int,
                    Activation::Relu as c_int,
                    OutputMode::Prob5 as c_int,
                    l.lin.as_ptr(),
                    l.lout.as_ptr(),
                    w_ptrs.as_ptr(),
                    b_ptrs.as_ptr(),
                );
                assert!(!ptr.is_null());
                ptr as usize
            }));
        }
        let ptrs: Vec<*mut NeonBackend> = ffi_handles
            .into_iter()
            .map(|h| h.join().unwrap() as *mut NeonBackend)
            .collect();
        unsafe {
            for &p in &ptrs[1..] {
                assert!(Arc::ptr_eq(&(*ptrs[0]).model, &(*p).model));
            }
            for p in ptrs {
                puretd_neon_backend_destroy(p);
            }
        }
    }

    #[test]
    fn versioned_memory_reload_shares_arc_across_14_threads() {
        use std::sync::Barrier;
        use std::thread;

        const N_THREADS: usize = 14;
        let in_dim = 64usize;
        let hidden = vec![32usize, 32usize];
        let layers_v1 = Arc::new(make_synthetic_layers(in_dim, &hidden, 1, 1001));
        let layers_v2 = Arc::new(make_synthetic_layers(in_dim, &hidden, 1, 2002));
        let barrier = Arc::new(Barrier::new(N_THREADS));

        // 14 threads open version 90001 concurrently, then reload to 90002 concurrently.
        let mut handles = Vec::with_capacity(N_THREADS);
        for _ in 0..N_THREADS {
            let b = Arc::clone(&barrier);
            let l1 = Arc::clone(&layers_v1);
            let l2 = Arc::clone(&layers_v2);
            let nh = hidden.len() as c_int;
            handles.push(thread::spawn(move || unsafe {
                let w1: Vec<*const f32> = l1.ws.iter().map(|v| v.as_ptr()).collect();
                let b1: Vec<*const f32> = l1.bs.iter().map(|v| v.as_ptr()).collect();
                b.wait();
                let ptr = puretd_neon_backend_create_from_memory(
                    nh,
                    in_dim as c_int,
                    Activation::Relu as c_int,
                    OutputMode::Equity as c_int,
                    l1.lin.as_ptr(),
                    l1.lout.as_ptr(),
                    w1.as_ptr(),
                    b1.as_ptr(),
                    90001,
                );
                assert!(!ptr.is_null());
                let arc1 = Arc::clone(&(*ptr).model);

                let w2: Vec<*const f32> = l2.ws.iter().map(|v| v.as_ptr()).collect();
                let b2: Vec<*const f32> = l2.bs.iter().map(|v| v.as_ptr()).collect();
                b.wait();
                let rc = puretd_neon_backend_reload(
                    ptr,
                    nh,
                    in_dim as c_int,
                    Activation::Relu as c_int,
                    OutputMode::Equity as c_int,
                    l2.lin.as_ptr(),
                    l2.lout.as_ptr(),
                    w2.as_ptr(),
                    b2.as_ptr(),
                    90002,
                );
                assert_eq!(rc, 0);
                let arc2 = Arc::clone(&(*ptr).model);
                assert!(!Arc::ptr_eq(&arc1, &arc2));

                puretd_neon_backend_destroy(ptr);
                (arc1, arc2)
            }));
        }

        let pairs: Vec<(Arc<Model>, Arc<Model>)> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        for (a1, a2) in &pairs[1..] {
            assert!(Arc::ptr_eq(&pairs[0].0, a1));
            assert!(Arc::ptr_eq(&pairs[0].1, a2));
        }
    }

    #[test]
    fn prewarm_reload_version_and_forward_cubeful2_zero_ulp() {
        unsafe {
            let in_dim = 200usize;
            let hidden = vec![64usize, 32usize];
            let l1 = make_synthetic_layers(in_dim, &hidden, 1, 3141);
            let l2 = make_synthetic_layers(in_dim, &hidden, 1, 2718);
            let w1: Vec<*const f32> = l1.ws.iter().map(|v| v.as_ptr()).collect();
            let b1: Vec<*const f32> = l1.bs.iter().map(|v| v.as_ptr()).collect();
            let w2: Vec<*const f32> = l2.ws.iter().map(|v| v.as_ptr()).collect();
            let b2: Vec<*const f32> = l2.bs.iter().map(|v| v.as_ptr()).collect();

            let ver1 = 81001u64;
            let ver2 = 81002u64;
            assert_eq!(
                puretd_neon_backend_prewarm(
                    hidden.len() as c_int,
                    in_dim as c_int,
                    Activation::Relu as c_int,
                    OutputMode::Equity as c_int,
                    l1.lin.as_ptr(),
                    l1.lout.as_ptr(),
                    w1.as_ptr(),
                    b1.as_ptr(),
                    ver1,
                ),
                0
            );
            let be = puretd_neon_backend_create_from_memory(
                hidden.len() as c_int,
                in_dim as c_int,
                Activation::Relu as c_int,
                OutputMode::Equity as c_int,
                l1.lin.as_ptr(),
                l1.lout.as_ptr(),
                w1.as_ptr(),
                b1.as_ptr(),
                ver1,
            );
            assert!(!be.is_null());

            // Prewarm v2 and O(1) reload by version_id only.
            assert_eq!(
                puretd_neon_backend_prewarm(
                    hidden.len() as c_int,
                    in_dim as c_int,
                    Activation::Relu as c_int,
                    OutputMode::Equity as c_int,
                    l2.lin.as_ptr(),
                    l2.lout.as_ptr(),
                    w2.as_ptr(),
                    b2.as_ptr(),
                    ver2,
                ),
                0
            );
            assert_eq!(puretd_neon_backend_reload_version(be, 999999), -1);
            assert_eq!(puretd_neon_backend_reload_version(be, ver2), 0);

            // Verify forward_cubeful2 is 0-ULP bit-identical to full 200-col forward.
            let n = 150usize; // > CHUNK_BOARDS (128) to exercise chunk loop
            let stride = 208usize;
            let mut x_base = vec![0.0f32; n * stride];
            for r in 0..n {
                for c in 0..BASE_FEATURES_196 {
                    if (r * 13 + c * 7) % 9 == 0 {
                        x_base[r * stride + c] = ((r + c) % 5 + 1) as f32 * 0.25;
                    }
                }
            }
            let mut x0 = x_base.clone();
            let mut x1 = x_base.clone();
            for r in 0..n {
                x0[r * stride + 196] = 1.0; // Centered, ica=0
                x1[r * stride + 196 + 2] = 1.0; // Theirs, ica=1
                x1[r * stride + 199] = 1.0;
            }
            let mut ref0 = vec![0.0f32; n];
            let mut ref1 = vec![0.0f32; n];
            let mut got0 = vec![0.0f32; n];
            let mut got1 = vec![0.0f32; n];
            puretd_neon_backend_forward(
                be,
                x0.as_ptr(),
                stride as c_int,
                n as c_int,
                ref0.as_mut_ptr(),
            );
            puretd_neon_backend_forward(
                be,
                x1.as_ptr(),
                stride as c_int,
                n as c_int,
                ref1.as_mut_ptr(),
            );
            let handled = puretd_neon_backend_forward_cubeful2(
                be,
                x_base.as_ptr(),
                stride as c_int,
                n as c_int,
                0,
                0,
                2,
                1,
                got0.as_mut_ptr(),
                got1.as_mut_ptr(),
            );
            assert_eq!(handled, 1);
            for i in 0..n {
                assert_eq!(got0[i].to_bits(), ref0[i].to_bits(), "ctx0 drift at {i}");
                assert_eq!(got1[i].to_bits(), ref1[i].to_bits(), "ctx1 drift at {i}");
            }
            puretd_neon_backend_destroy(be);
        }
    }
}
