//! Safe `!Sync` wrappers around PureTD's C reference oracle (`nn_eval.c` and
//! `puretd.c` + `backend_ref.c`), enabled only under `feature = "oracle"`.
//!
//! Intended strictly for parity tests in `puretd-nn` and `puretd-search`.

use std::cell::Cell;
use std::ffi::{CStr, CString};
use std::marker::PhantomData;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::sync::Arc;

use libc::{c_char, c_int};

use crate::ffi::{self, NN_ENCODER_NAME_MAX, NN_PROB5_OUTPUTS};
use crate::{
    path_to_cstring, BearoffTables, BgcCube, BgcCubeEval, BgcEncoderInfo, BoardState, Play,
    SysError, MAX_PLAYS,
};

fn c_err_buf_to_string(buf: &[c_char]) -> String {
    // SAFETY: We always zero-initialize the buffer and ensure the last byte is NUL.
    let cstr = unsafe { CStr::from_ptr(buf.as_ptr()) };
    cstr.to_string_lossy().into_owned()
}

// ── OracleNnModel ──────────────────────────────────────────────────

/// Safe `!Sync` wrapper around `NNModel` (`c_inference/nn_eval.c`).
///
/// `nn_forward` and `nn_forward_prob5` mutate internal scratch buffers
/// (`buf_a`, `buf_b`) despite taking `const NNModel *` in C, so forward calls
/// require `&mut self` and this type is strictly `!Sync`.
pub struct OracleNnModel {
    inner: Box<ffi::NNModel>,
    /// Enforces `!Sync` while allowing `Send` (heap allocations have no thread affinity).
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `NNModel` owns only malloc'd heap allocations and touches no thread-local
// state. It can be moved to another thread exclusively, never shared concurrently (`!Sync`).
unsafe impl Send for OracleNnModel {}

impl OracleNnModel {
    /// Load a format-1 (`BGNN`) or format-2 (`BGNV`) weight file via `nn_load`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, SysError> {
        let cpath = path_to_cstring(path.as_ref())?;
        let mut uninit = Box::<ffi::NNModel>::new_uninit();
        // SAFETY: `nn_load` zero-initializes `*model` before doing anything else,
        // and frees partial allocations on failure.
        let rc = unsafe { ffi::nn_load(uninit.as_mut_ptr(), cpath.as_ptr()) };
        if rc != 0 {
            return Err(SysError::new(format!(
                "nn_load failed for '{}'",
                path.as_ref().display()
            )));
        }
        // SAFETY: `nn_load` returned 0, so the entire `NNModel` is initialized.
        let inner = unsafe { uninit.assume_init() };
        Ok(Self {
            inner,
            _not_sync: PhantomData,
        })
    }

    /// Format version (`NN_FORMAT_LEGACY` = 1, `NN_FORMAT_VERSION` = 2).
    #[inline]
    pub fn format_version(&self) -> i32 {
        self.inner.format_version
    }

    /// Encoder name from the header (`""` for legacy format-1 exports).
    pub fn encoder_name(&self) -> &str {
        // SAFETY: `nn_load` guarantees `encoder_name` is NUL-terminated within 64 bytes.
        let cstr = unsafe { CStr::from_ptr(self.inner.encoder_name.as_ptr()) };
        debug_assert!(cstr.to_bytes().len() < NN_ENCODER_NAME_MAX);
        cstr.to_str().unwrap_or("")
    }

    /// Number of hidden layers (`1..=NN_MAX_LAYERS`).
    #[inline]
    pub fn num_hidden(&self) -> usize {
        self.inner.num_hidden as usize
    }

    /// Input vector width expected by [`Self::forward`] / [`Self::forward_prob5`].
    #[inline]
    pub fn input_size(&self) -> usize {
        self.inner.input_size as usize
    }

    /// Hidden activation code (`NN_ACTIVATION_*`).
    #[inline]
    pub fn activation(&self) -> i32 {
        self.inner.activation
    }

    /// Output mode code (`NN_OUTPUT_*`).
    #[inline]
    pub fn output_mode(&self) -> i32 {
        self.inner.output_mode
    }

    /// Hidden layer widths.
    #[inline]
    pub fn hidden_sizes(&self) -> &[i32] {
        &self.inner.hidden_sizes[..self.num_hidden()]
    }

    /// Whether gnubg SanityCheck zeroing is enabled on `prob5` forwards.
    #[inline]
    pub fn prob5_board_sanity(&self) -> bool {
        self.inner.prob5_board_sanity != 0
    }

    /// Enable or disable gnubg SanityCheck zeroing on `prob5` forwards.
    #[inline]
    pub fn set_prob5_board_sanity(&mut self, on: bool) {
        self.inner.prob5_board_sanity = i32::from(on);
    }

    /// Run `nn_forward` on a single input vector.
    ///
    /// # Panics
    /// Panics if `input.len() < self.input_size()`.
    #[inline]
    pub fn forward(&mut self, input: &[f32]) -> f32 {
        assert!(
            input.len() >= self.input_size(),
            "input slice too short: got {}, expected >= {}",
            input.len(),
            self.input_size()
        );
        // SAFETY: `&mut self` guarantees exclusive access to `buf_a`/`buf_b`;
        // `input` has at least `input_size` elements.
        unsafe { ffi::nn_forward(&*self.inner, input.as_ptr()) }
    }

    /// Run `nn_forward_prob5` on a single input vector, returning `(probs, equity)`.
    ///
    /// For non-`prob5` models, `probs` is zero-filled and `equity` is `nn_forward`.
    ///
    /// # Panics
    /// Panics if `input.len() < self.input_size()`.
    #[inline]
    pub fn forward_prob5(&mut self, input: &[f32]) -> ([f32; NN_PROB5_OUTPUTS], f32) {
        assert!(
            input.len() >= self.input_size(),
            "input slice too short: got {}, expected >= {}",
            input.len(),
            self.input_size()
        );
        let mut probs = [0.0f32; NN_PROB5_OUTPUTS];
        // SAFETY: `&mut self` guarantees exclusive access to `buf_a`/`buf_b`;
        // `input` has at least `input_size` elements and `probs` has 5 elements.
        let eq = unsafe { ffi::nn_forward_prob5(&*self.inner, input.as_ptr(), probs.as_mut_ptr()) };
        (probs, eq)
    }
}

impl Drop for OracleNnModel {
    fn drop(&mut self) {
        // SAFETY: `self.inner` was initialized by `nn_load` and is freed exactly once.
        unsafe { ffi::nn_free(&mut *self.inner) };
    }
}

// ── OracleBgcEngine ────────────────────────────────────────────────

/// Result of [`OracleBgcEngine::best_move`] when at least one legal play exists.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BestMoveResult {
    /// Index into `get_legal_plays` order.
    pub index: usize,
    /// Resulting board state (turn already switched to opponent).
    pub state: BoardState,
    /// Selected play.
    pub play: Play,
    /// Selector score from the mover's view.
    pub value: f32,
}

/// Safe `!Sync` wrapper around `bgc_engine` (`c_api/puretd.c` + `backend_ref.c`).
///
/// Holds an `Option<Arc<BearoffTables>>` when bearoff tables are attached so
/// the mmapped tables are guaranteed to outlive the engine (`puretd.h:229`).
pub struct OracleBgcEngine {
    raw: NonNull<ffi::bgc_engine>,
    /// Keeps any attached bearoff table alive until detached or after `bgc_close`.
    bearoff: Option<Arc<BearoffTables>>,
    /// Enforces `!Sync` while allowing `Send`.
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `bgc_engine` owns only heap buffers and touches no persistent thread-local
// state across calls (`puretd.h:11-12`: "An engine is confined to one thread at a time").
// Moving between threads is safe; concurrent sharing is forbidden (`!Sync`).
unsafe impl Send for OracleBgcEngine {}

impl OracleBgcEngine {
    /// Return `BGC_ABI_VERSION` reported by the linked C library.
    #[inline]
    pub fn abi_version() -> i32 {
        // SAFETY: Pure constant getter.
        unsafe { ffi::bgc_abi_version() }
    }

    /// Look up encoder metadata by name via `bgc_encoder_lookup`.
    pub fn encoder_lookup(name: &str) -> Option<BgcEncoderInfo> {
        let cname = CString::new(name).ok()?;
        let mut info = BgcEncoderInfo::default();
        // SAFETY: Valid NUL-terminated string and writable output struct.
        let rc = unsafe { ffi::bgc_encoder_lookup(cname.as_ptr(), &mut info) };
        if rc == 0 {
            Some(info)
        } else {
            None
        }
    }

    /// Open an exported `BGNN`/`BGNV` net via `bgc_open_ex` (`ref` backend).
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SysError> {
        let cpath = path_to_cstring(path.as_ref())?;
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid NUL-terminated path and writable error buffer.
        let ptr = unsafe { ffi::bgc_open_ex(cpath.as_ptr(), err.as_mut_ptr(), err.len()) };
        match NonNull::new(ptr) {
            Some(raw) => Ok(Self {
                raw,
                bearoff: None,
                _not_sync: PhantomData,
            }),
            None => {
                err[err.len() - 1] = 0;
                let msg = c_err_buf_to_string(&err);
                Err(SysError::new(if msg.is_empty() {
                    format!("bgc_open_ex failed for '{}'", path.as_ref().display())
                } else {
                    msg
                }))
            }
        }
    }

    /// Open a `perspective196` `prob5` net as `BGC_KIND_PROB5JAN` via `bgc_open_janowski`.
    pub fn open_janowski(path: impl AsRef<Path>) -> Result<Self, SysError> {
        let cpath = path_to_cstring(path.as_ref())?;
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid NUL-terminated path and writable error buffer.
        let ptr = unsafe { ffi::bgc_open_janowski(cpath.as_ptr(), err.as_mut_ptr(), err.len()) };
        match NonNull::new(ptr) {
            Some(raw) => Ok(Self {
                raw,
                bearoff: None,
                _not_sync: PhantomData,
            }),
            None => {
                err[err.len() - 1] = 0;
                let msg = c_err_buf_to_string(&err);
                Err(SysError::new(if msg.is_empty() {
                    format!("bgc_open_janowski failed for '{}'", path.as_ref().display())
                } else {
                    msg
                }))
            }
        }
    }

    /// Engine kind (`BGC_KIND_PROB`, `EQUITY`, `CUBEFUL`, `PROB5`, or `PROB5JAN`).
    #[inline]
    pub fn kind(&self) -> i32 {
        // SAFETY: `self.raw` is a live `bgc_engine`.
        unsafe { ffi::bgc_kind(self.raw.as_ptr()) }
    }

    /// Resolved encoder input width.
    #[inline]
    pub fn input_size(&self) -> usize {
        // SAFETY: `self.raw` is a live `bgc_engine`.
        unsafe { ffi::bgc_input_size(self.raw.as_ptr()) as usize }
    }

    /// Export format version (`1` legacy, `2` BGNV).
    #[inline]
    pub fn format_version(&self) -> i32 {
        // SAFETY: `self.raw` is a live `bgc_engine`.
        unsafe { ffi::bgc_format_version(self.raw.as_ptr()) }
    }

    /// Resolved encoder name (`perspective196` or `cubeful_perspective196`).
    pub fn encoder_name(&self) -> &str {
        // SAFETY: Returned pointer borrows from `self.raw` and is NUL-terminated.
        unsafe {
            let p = ffi::bgc_encoder_name(self.raw.as_ptr());
            if p.is_null() {
                ""
            } else {
                CStr::from_ptr(p).to_str().unwrap_or("")
            }
        }
    }

    /// Backend description string (`"ref scalar"`).
    pub fn describe(&self) -> &str {
        // SAFETY: Returned pointer is static/engine-owned and NUL-terminated.
        unsafe {
            let p = ffi::bgc_describe(self.raw.as_ptr());
            if p.is_null() {
                ""
            } else {
                CStr::from_ptr(p).to_str().unwrap_or("")
            }
        }
    }

    /// Configure 1-ply root move filter (`None` or `Some(0.0)` = full width).
    pub fn set_search(&mut self, root_thresh: Option<f32>) -> Result<(), SysError> {
        let rc = match root_thresh {
            Some(thresh) => {
                let s = ffi::BgcSearch {
                    root_thresh: thresh,
                };
                // SAFETY: Valid engine pointer and `BgcSearch` struct.
                unsafe { ffi::bgc_set_search(self.raw.as_ptr(), &s) }
            }
            None => {
                // SAFETY: `NULL` resets to default full width.
                unsafe { ffi::bgc_set_search(self.raw.as_ptr(), ptr::null()) }
            }
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(SysError::new("bgc_set_search rejected arguments"))
        }
    }

    /// Configure Janowski options (`x`, `board_sanity`) on a `PROB5JAN` engine.
    pub fn set_janowski_opts(&mut self, x: f64, board_sanity: bool) -> Result<(), SysError> {
        let opts = ffi::BgcJanOpts {
            x,
            board_sanity: i32::from(board_sanity),
        };
        // SAFETY: Valid engine pointer and `BgcJanOpts` struct.
        let rc = unsafe { ffi::bgc_set_jan(self.raw.as_ptr(), &opts) };
        if rc == 0 {
            Ok(())
        } else {
            Err(SysError::new(
                "bgc_set_jan failed (wrong engine kind or non-finite x)",
            ))
        }
    }

    /// Attach or detach bearoff tables (`PROB5JAN` or `CUBEFUL`).
    ///
    /// Keeps an `Arc` clone inside the engine so the tables outlive `bgc_engine`.
    pub fn set_bearoff(&mut self, tables: Option<Arc<BearoffTables>>) -> Result<(), SysError> {
        let ptr = tables.as_ref().map_or(ptr::null(), |t| t.as_ptr());
        // SAFETY: Any previously attached `self.bearoff` stays alive during the call,
        // and the new `tables` stays alive as long as it is stored in `self.bearoff`.
        let rc = unsafe { ffi::bgc_set_bearoff(self.raw.as_ptr(), ptr) };
        if rc == 0 {
            self.bearoff = tables;
            Ok(())
        } else {
            // puretd.h:235 notes that on CUBEFUL failure, the table is detached.
            if self.kind() == ffi::BGC_KIND_CUBEFUL {
                self.bearoff = None;
            }
            Err(SysError::new("bgc_set_bearoff failed"))
        }
    }

    /// Enable or disable hazard-tier routing on a `CUBEFUL` engine.
    pub fn set_bearoff_hazard(&mut self, on: bool) -> Result<(), SysError> {
        // SAFETY: Valid engine pointer.
        let rc = unsafe { ffi::bgc_set_bearoff_hazard(self.raw.as_ptr(), i32::from(on)) };
        if rc == 0 {
            Ok(())
        } else {
            Err(SysError::new(
                "bgc_set_bearoff_hazard failed (only supported on CUBEFUL)",
            ))
        }
    }

    /// 0-ply evaluation (`bgc_value`) from `state.turn`'s view.
    #[inline]
    pub fn value(
        &mut self,
        state: &BoardState,
        cube: Option<BgcCube>,
        is_cube_action: bool,
    ) -> f32 {
        let cube_ptr = cube.as_ref().map_or(ptr::null(), |c| c as *const BgcCube);
        // SAFETY: Valid engine and state pointers; nullable cube pointer per puretd.h.
        unsafe {
            ffi::bgc_value(
                self.raw.as_ptr(),
                state,
                cube_ptr,
                i32::from(is_cube_action),
            )
        }
    }

    /// 0-ply `prob5` probabilities and equity (`bgc_value_prob5`).
    ///
    /// Valid on `BGC_KIND_PROB5` and `BGC_KIND_PROB5JAN` engines (returns `Err` otherwise).
    pub fn value_prob5(&mut self, state: &BoardState) -> Result<([f32; 5], f32), SysError> {
        let mut probs = [0.0f32; 5];
        let mut eq = 0.0f32;
        // SAFETY: Valid engine, state, and output pointers.
        let rc =
            unsafe { ffi::bgc_value_prob5(self.raw.as_ptr(), state, probs.as_mut_ptr(), &mut eq) };
        if rc == 0 {
            Ok((probs, eq))
        } else {
            Err(SysError::new("bgc_value_prob5 failed (not a prob5 engine)"))
        }
    }

    /// 1-ply checker value (`bgc_value_1ply`) from `state.turn`'s view.
    #[inline]
    pub fn value_1ply(&mut self, state: &BoardState, cube: Option<BgcCube>) -> f32 {
        let cube_ptr = cube.as_ref().map_or(ptr::null(), |c| c as *const BgcCube);
        // SAFETY: Valid engine and state pointers; nullable cube pointer.
        unsafe { ffi::bgc_value_1ply(self.raw.as_ptr(), state, cube_ptr) }
    }

    /// 21-dice money reference values (`bgc_dice_values`) from one expansion.
    pub fn dice_values(
        &mut self,
        state: &BoardState,
        cube: Option<BgcCube>,
    ) -> Result<[f64; 21], SysError> {
        let cube_ptr = cube.as_ref().map_or(ptr::null(), |c| c as *const BgcCube);
        let mut values = [0.0f64; 21];
        // SAFETY: Valid engine, state, and 21-element output array.
        let rc = unsafe {
            ffi::bgc_dice_values(self.raw.as_ptr(), state, cube_ptr, values.as_mut_ptr())
        };
        if rc == 0 {
            Ok(values)
        } else {
            Err(SysError::new("bgc_dice_values failed"))
        }
    }

    /// Best checker play at `plies` (`0` or `1`) via `bgc_best_move`.
    ///
    /// Returns `Ok(None)` on a forced pass (`-1`), `Ok(Some(...))` on a legal play,
    /// or `Err` on invalid arguments / allocation failure (`-2`).
    pub fn best_move(
        &mut self,
        state: &BoardState,
        d1: i32,
        d2: i32,
        cube: Option<BgcCube>,
        plies: i32,
    ) -> Result<Option<BestMoveResult>, SysError> {
        let cube_ptr = cube.as_ref().map_or(ptr::null(), |c| c as *const BgcCube);
        let mut out_state = BoardState::default();
        let mut out_play = Play::default();
        let mut out_value = f32::NAN;
        // SAFETY: Valid engine, state, and output pointers.
        let rc = unsafe {
            ffi::bgc_best_move(
                self.raw.as_ptr(),
                state,
                d1 as c_int,
                d2 as c_int,
                cube_ptr,
                plies as c_int,
                &mut out_state,
                &mut out_play,
                &mut out_value,
            )
        };
        if rc == -1 {
            Ok(None)
        } else if rc >= 0 {
            Ok(Some(BestMoveResult {
                index: rc as usize,
                state: out_state,
                play: out_play,
                value: out_value,
            }))
        } else {
            Err(SysError::new(format!(
                "bgc_best_move failed with code {rc}"
            )))
        }
    }

    /// Score all legal candidates in `get_legal_plays` order via `bgc_score_moves`.
    ///
    /// # Panics
    /// Panics if `scores.len() < MAX_PLAYS` or `states` is `Some(s)` with `s.len() < MAX_PLAYS`.
    #[allow(clippy::too_many_arguments)]
    pub fn score_moves(
        &mut self,
        state: &BoardState,
        d1: i32,
        d2: i32,
        cube: Option<BgcCube>,
        plies: i32,
        scores: &mut [f32],
        states: Option<&mut [BoardState]>,
    ) -> Result<usize, SysError> {
        assert!(
            scores.len() >= MAX_PLAYS,
            "scores buffer too small: got {}, need >= {MAX_PLAYS}",
            scores.len()
        );
        let states_ptr = match states {
            Some(s) => {
                assert!(
                    s.len() >= MAX_PLAYS,
                    "states buffer too small: got {}, need >= {MAX_PLAYS}",
                    s.len()
                );
                s.as_mut_ptr()
            }
            None => ptr::null_mut(),
        };
        let cube_ptr = cube.as_ref().map_or(ptr::null(), |c| c as *const BgcCube);
        // SAFETY: Output buffers have at least `MAX_PLAYS` elements as required by puretd.h.
        let rc = unsafe {
            ffi::bgc_score_moves(
                self.raw.as_ptr(),
                state,
                d1 as c_int,
                d2 as c_int,
                cube_ptr,
                plies as c_int,
                scores.as_mut_ptr(),
                states_ptr,
            )
        };
        if rc >= 0 {
            Ok(rc as usize)
        } else {
            Err(SysError::new(format!(
                "bgc_score_moves failed with code {rc}"
            )))
        }
    }

    /// Evaluate a money double decision (`bgc_offer_double`) at `plies` (`0` or `1`).
    ///
    /// Returns `(should_double, eval)`.
    pub fn offer_double(
        &mut self,
        state: &BoardState,
        cube: BgcCube,
        plies: i32,
    ) -> Result<(bool, BgcCubeEval), SysError> {
        let mut eval = BgcCubeEval::default();
        // SAFETY: Valid engine, state, cube, and output eval pointers.
        let rc = unsafe {
            ffi::bgc_offer_double(self.raw.as_ptr(), state, &cube, plies as c_int, &mut eval)
        };
        if rc < 0 {
            Err(SysError::new(format!(
                "bgc_offer_double failed with code {rc}"
            )))
        } else {
            Ok((rc != 0, eval))
        }
    }

    /// Evaluate the responder's take/pass decision (`bgc_respond_to_double`).
    pub fn respond_to_double(
        &mut self,
        state: &BoardState,
        cube: BgcCube,
        plies: i32,
        hint: Option<&BgcCubeEval>,
    ) -> Result<bool, SysError> {
        let hint_ptr = hint.map_or(ptr::null(), |h| h as *const BgcCubeEval);
        // SAFETY: Valid engine, state, cube, and nullable hint pointers.
        let rc = unsafe {
            ffi::bgc_respond_to_double(self.raw.as_ptr(), state, &cube, plies as c_int, hint_ptr)
        };
        if rc < 0 {
            Err(SysError::new(format!(
                "bgc_respond_to_double failed with code {rc}"
            )))
        } else {
            Ok(rc != 0)
        }
    }
}

impl Drop for OracleBgcEngine {
    fn drop(&mut self) {
        // SAFETY: `Drop::drop` runs BEFORE `self.bearoff` is dropped, so any attached
        // bearoff table remains alive across `bgc_close`, satisfying `puretd.h:229`.
        unsafe { ffi::bgc_close(self.raw.as_ptr()) };
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        board_initial, encode_state, BGC_ABI_VERSION, BGC_KIND_CUBEFUL, BGC_KIND_EQUITY,
        BGC_KIND_PROB, BGC_KIND_PROB5, BGC_KIND_PROB5JAN, NN_ACTIVATION_RELU, NN_FORMAT_VERSION,
        NN_OUTPUT_EQUITY, NN_OUTPUT_PROB5, NUM_FEATURES_196,
    };
    use std::fs::File;
    use std::io::Write;
    use std::mem::size_of;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn bgc_struct_sizes_match_rust() {
        let mut sizes = [0usize; 11];
        // SAFETY: Valid 11-element output array.
        let n = unsafe { ffi::bgc_struct_sizes(sizes.as_mut_ptr(), 11) };
        assert!(n >= 7);
        assert_eq!(sizes[0], size_of::<BoardState>());
        assert_eq!(sizes[1], size_of::<Play>());
        assert_eq!(sizes[2], size_of::<BgcCube>());
        assert_eq!(sizes[3], size_of::<BgcCubeEval>());
        assert_eq!(sizes[4], size_of::<ffi::BgcSearch>());
        assert_eq!(sizes[5], size_of::<BgcEncoderInfo>());
        assert_eq!(sizes[6], size_of::<ffi::BgcJanOpts>());
    }

    fn write_synthetic_bgnv(
        path: &Path,
        encoder_name: &str,
        input_size: i32,
        hidden_size: i32,
        output_mode: i32,
    ) {
        let mut f = File::create(path).expect("create synthetic bgnv");
        f.write_all(b"BGNV").unwrap();
        f.write_all(&2i32.to_le_bytes()).unwrap();
        let mut name_buf = [0u8; 64];
        name_buf[..encoder_name.len()].copy_from_slice(encoder_name.as_bytes());
        f.write_all(&name_buf).unwrap();
        // num_hidden = 1, input_size, activation = RELU (0), output_mode
        f.write_all(&1i32.to_le_bytes()).unwrap();
        f.write_all(&input_size.to_le_bytes()).unwrap();
        f.write_all(&NN_ACTIVATION_RELU.to_le_bytes()).unwrap();
        f.write_all(&output_mode.to_le_bytes()).unwrap();
        f.write_all(&hidden_size.to_le_bytes()).unwrap();

        let out_dim = if output_mode == NN_OUTPUT_PROB5 { 5 } else { 1 };
        // Layer 0 weights [hidden_size x input_size] + bias [hidden_size]
        for i in 0..(hidden_size * input_size) {
            let v = ((i % 7) as f32 - 3.0) * 0.01;
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        for i in 0..hidden_size {
            let v = (i as f32) * 0.05;
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        // Output layer weights [out_dim x hidden_size] + bias [out_dim]
        for i in 0..(out_dim * hidden_size) {
            let v = ((i % 5) as f32 - 2.0) * 0.02;
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        for i in 0..out_dim {
            let v = (i as f32 - 1.0) * 0.1;
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        f.flush().unwrap();
    }

    fn temp_bin_path(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "puretd_sys_{tag}_{}_{nanos}.bin",
            std::process::id()
        ))
    }

    #[test]
    fn oracle_abi_and_encoder_lookup() {
        assert_eq!(OracleBgcEngine::abi_version(), BGC_ABI_VERSION);
        let p196 = OracleBgcEngine::encoder_lookup("perspective196").expect("p196");
        assert_eq!(p196.n_base, 196);
        assert_eq!(p196.ncube, 0);
        assert_eq!(p196.input_size, 196);
        let cf200 = OracleBgcEngine::encoder_lookup("cubeful_perspective196").expect("cf200");
        assert_eq!(cf200.n_base, 196);
        assert_eq!(cf200.ncube, 4);
        assert_eq!(cf200.input_size, 200);
        assert!(OracleBgcEngine::encoder_lookup("unknown_encoder").is_none());
    }

    #[test]
    fn oracle_synthetic_prob5_and_janowski_parity() {
        let path = temp_bin_path("prob5");
        write_synthetic_bgnv(&path, "perspective196", 196, 8, NN_OUTPUT_PROB5);

        let board = board_initial();
        let mut feat = [0.0f32; NUM_FEATURES_196];
        encode_state(&board, &mut feat);

        let mut nn = OracleNnModel::load(&path).expect("load nn");
        assert_eq!(nn.format_version(), NN_FORMAT_VERSION);
        assert_eq!(nn.encoder_name(), "perspective196");
        assert_eq!(nn.input_size(), 196);
        assert_eq!(nn.num_hidden(), 1);
        assert_eq!(nn.hidden_sizes(), &[8]);
        assert!(!nn.prob5_board_sanity());

        let (nn_probs, nn_eq) = nn.forward_prob5(&feat);
        let nn_eq2 = nn.forward(&feat);
        assert!((nn_eq - nn_eq2).abs() < 1e-6);

        let mut eng = OracleBgcEngine::open(&path).expect("bgc_open");
        assert_eq!(eng.kind(), BGC_KIND_PROB5);
        assert_eq!(eng.input_size(), 196);
        assert_eq!(eng.encoder_name(), "perspective196");
        assert_eq!(eng.describe(), "ref scalar");
        let (bgc_probs, bgc_eq) = eng.value_prob5(&board).expect("value_prob5");
        for i in 0..5 {
            assert!((nn_probs[i] - bgc_probs[i]).abs() < 1e-6);
        }
        assert!((nn_eq - bgc_eq).abs() < 1e-5);

        let v1 = eng.value_1ply(&board, None);
        assert!(v1.is_finite());
        let bm = eng
            .best_move(&board, 3, 1, None, 0)
            .expect("best_move")
            .expect("initial board has legal moves");
        assert!(bm.value.is_finite());

        let mut jan = OracleBgcEngine::open_janowski(&path).expect("bgc_open_janowski");
        assert_eq!(jan.kind(), BGC_KIND_PROB5JAN);
        let cube = BgcCube::centered(true);
        let jv = jan.value(&board, Some(cube), false);
        assert!(jv.is_finite());
        let (jp, jeq) = jan.value_prob5(&board).expect("jan value_prob5");
        assert!(jeq.is_finite());
        for i in 0..5 {
            assert!((jp[i] - bgc_probs[i]).abs() < 1e-6);
        }
        let (_dbl, ce) = jan.offer_double(&board, cube, 0).expect("jan offer_double");
        assert!(ce.v_no_double.is_finite());
        assert!(ce.v_double_take.is_finite());

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn oracle_synthetic_cubeful_roundtrip() {
        let path = temp_bin_path("cubeful");
        write_synthetic_bgnv(&path, "cubeful_perspective196", 200, 8, NN_OUTPUT_EQUITY);

        let board = board_initial();
        let cube = BgcCube::centered(true);

        let mut eng = OracleBgcEngine::open(&path).expect("bgc_open cubeful");
        assert_eq!(eng.kind(), BGC_KIND_CUBEFUL);
        assert_eq!(eng.input_size(), 200);
        let v0 = eng.value(&board, Some(cube), false);
        let v1 = eng.value_1ply(&board, Some(cube));
        assert!(v0.is_finite());
        assert!(v1.is_finite());

        let bm = eng
            .best_move(&board, 3, 1, Some(cube), 0)
            .expect("best_move")
            .expect("legal move");
        assert!(bm.value.is_finite());

        let (_dbl, eval) = eng.offer_double(&board, cube, 0).expect("offer_double");
        assert!(eval.v_no_double.is_finite());
        assert!(eval.v_double_take.is_finite());
        let _take = eng
            .respond_to_double(&board, cube, 0, Some(&eval))
            .expect("respond_to_double");

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn oracle_local_exports_smoke_if_present() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .parent()
            .unwrap();
        let exports = repo_root.join("local-exports");
        let cases = [
            (
                "cubeful_money_512_512_256_256.bin",
                BGC_KIND_CUBEFUL,
                200usize,
            ),
            (
                "cubeless_money_512_512_256_256.bin",
                BGC_KIND_EQUITY,
                196usize,
            ),
            (
                "cubeless_prob5_512_512_256_256.bin",
                BGC_KIND_PROB5,
                196usize,
            ),
            ("dmp_512_512_256_256.bin", BGC_KIND_PROB, 196usize),
        ];

        let board = board_initial();
        let cube = BgcCube::centered(true);
        for (name, expected_kind, expected_in) in cases {
            let p = exports.join(name);
            if !p.exists() {
                continue;
            }
            let mut eng = OracleBgcEngine::open(&p).expect("open local export");
            assert_eq!(eng.kind(), expected_kind);
            assert_eq!(eng.input_size(), expected_in);
            let v = eng.value(
                &board,
                (expected_kind == BGC_KIND_CUBEFUL).then_some(cube),
                false,
            );
            assert!(v.is_finite(), "{name} returned non-finite value");
        }
    }
}
