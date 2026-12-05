//! Safe, zero-allocation Rust bindings to PureTD's C move generator, board
//! encoder, Janowski money-cube math, mmapped bearoff tables, and (under
//! `feature = "oracle"`) the C reference neural-net and `libpuretd` oracle.
//!
//! # Thread safety
//! - `get_legal_plays`, `get_legal_plays_encoded`, `encode_state`,
//!   `prob5_impossible_mask`, `bgc_jan_*`, and [`BearoffTables`] are thread-safe.
//! - `get_legal_plays_encoded_21` (`bg_engine.c:675`) is **not** thread-safe and
//!   is intentionally omitted from both [`ffi`] and the safe API.
//! - [`BearoffRouter`] and (under `oracle`) [`oracle::OracleNnModel`] /
//!   [`oracle::OracleBgcEngine`] are strictly `!Sync`.

pub mod ffi;

#[cfg(feature = "oracle")]
pub mod oracle;

use std::cell::Cell;
use std::ffi::{CStr, CString};
use std::fmt;
use std::marker::PhantomData;
use std::path::Path;
use std::ptr::NonNull;

use libc::{c_char, c_double, c_int};

pub use ffi::{
    BgcCube, BgcCubeEval, BgcEncoderInfo, BoardState, MoveStep, Play, BAR_SENTINEL,
    BGC_ABI_VERSION, BGC_KIND_CUBEFUL, BGC_KIND_EQUITY, BGC_KIND_PROB, BGC_KIND_PROB5,
    BGC_KIND_PROB5JAN, BLACK, CUBE_OWNER_BLACK, CUBE_OWNER_CENTERED, CUBE_OWNER_WHITE,
    MAX_MOVES_PER_PLAY, MAX_PLAYS, NN_ACTIVATION_HARDSIGMOID, NN_ACTIVATION_LEAKY_RELU,
    NN_ACTIVATION_RELU, NN_ACTIVATION_SIGMOID, NN_ACTIVATION_TANH, NN_ENCODER_NAME_MAX,
    NN_FORMAT_LEGACY, NN_FORMAT_VERSION, NN_MAX_LAYERS, NN_OUTPUT_EQUITY, NN_OUTPUT_PROB5,
    NN_OUTPUT_PROBABILITY, NN_PROB5_OUTPUTS, NUM_CHECKERS, NUM_FEATURES_196, NUM_POINTS,
    OFF_SENTINEL, PERSP_CENTERED, PERSP_MINE, PERSP_THEIRS, WHITE,
};

/// Error returned by `puretd-sys` fallible C FFI wrappers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SysError {
    message: String,
}

impl SysError {
    pub(crate) fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable error message.
    #[inline]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for SysError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for SysError {}

pub(crate) fn path_to_cstring(path: &Path) -> Result<CString, SysError> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        CString::new(path.as_os_str().as_bytes())
            .map_err(|_| SysError::new(format!("path contains interior NUL: '{}'", path.display())))
    }
    #[cfg(not(unix))]
    {
        let s = path
            .to_str()
            .ok_or_else(|| SysError::new(format!("non-UTF-8 path: '{}'", path.display())))?;
        CString::new(s)
            .map_err(|_| SysError::new(format!("path contains interior NUL: '{}'", path.display())))
    }
}

// ── Board helpers & inherent methods ───────────────────────────────

impl BoardState {
    /// Standard backgammon starting position, `WHITE` to move.
    #[inline]
    pub fn initial() -> Self {
        board_initial()
    }

    /// Returns `true` if either side has borne off all 15 checkers.
    #[inline]
    pub fn is_game_over(&self) -> bool {
        board_is_game_over(self)
    }

    /// Returns `Some(WHITE)` or `Some(BLACK)` if the game is over, else `None`.
    #[inline]
    pub fn winner(&self) -> Option<i32> {
        board_winner(self)
    }

    /// Winner's game result: `1` normal, `2` gammon, `3` backgammon, or `0` if not over.
    #[inline]
    pub fn game_result(&self) -> i32 {
        board_game_result(self)
    }

    /// Flip `turn` in place (`WHITE <-> BLACK`).
    #[inline]
    pub fn switch_turn(&mut self) {
        board_switch_turn(self);
    }

    /// Return a copy of this board with `turn` flipped.
    #[inline]
    pub fn switched_turn(&self) -> Self {
        let mut copy = *self;
        board_switch_turn(&mut copy);
        copy
    }

    /// Encode this board into a 196-float perspective feature vector.
    #[inline]
    pub fn encode(&self, features: &mut [f32; NUM_FEATURES_196]) {
        encode_state(self, features);
    }

    /// Generate all legal plays for `(d1, d2)` into caller-provided `plays`.
    #[inline]
    pub fn legal_plays(&self, d1: i32, d2: i32, plays: &mut [Play]) -> usize {
        get_legal_plays(self, d1, d2, plays)
    }
}

impl Play {
    /// Slice of valid move steps in this play (`0..=MAX_MOVES_PER_PLAY`).
    #[inline]
    pub fn moves_slice(&self) -> &[MoveStep] {
        let n = (self.num_moves.max(0) as usize).min(MAX_MOVES_PER_PLAY);
        &self.moves[..n]
    }
}

/// Standard backgammon starting position, `WHITE` to move (`board_init`).
#[inline]
pub fn board_initial() -> BoardState {
    let mut state = BoardState::default();
    // SAFETY: `state` is a valid writable `BoardState`.
    unsafe { ffi::board_init(&mut state) };
    state
}

/// Returns `true` if either player has borne off all 15 checkers (`board_is_game_over`).
#[inline]
pub fn board_is_game_over(state: &BoardState) -> bool {
    // SAFETY: `state` is a valid `BoardState`.
    unsafe { ffi::board_is_game_over(state) != 0 }
}

/// Returns `Some(WHITE)` or `Some(BLACK)` if the game is over, else `None` (`board_winner`).
#[inline]
pub fn board_winner(state: &BoardState) -> Option<i32> {
    // SAFETY: `state` is a valid `BoardState`.
    let w = unsafe { ffi::board_winner(state) };
    if w < 0 {
        None
    } else {
        Some(w)
    }
}

/// Winner's game result for a terminal board: `1` single, `2` gammon, `3` backgammon,
/// or `0` if the game is not over.
///
/// Mirrors `game_result_c` (`c_engine/bg_engine.c:634-650`) and `game_result`
/// (`c_api/puretd.c:112-125`).
#[inline]
pub fn board_game_result(state: &BoardState) -> i32 {
    let winner = if state.off[WHITE as usize] == NUM_CHECKERS {
        WHITE
    } else if state.off[BLACK as usize] == NUM_CHECKERS {
        BLACK
    } else {
        return 0;
    };
    let loser = 1 - winner;
    if state.off[loser as usize] > 0 {
        return 1;
    }
    let loser_in_opp_home = if loser == WHITE {
        state.points[18..24].iter().any(|&c| c > 0)
    } else {
        state.points[0..6].iter().any(|&c| c < 0)
    };
    if state.bar[loser as usize] > 0 || loser_in_opp_home {
        3
    } else {
        2
    }
}

/// Flip `state.turn` in place (`board_switch_turn`).
#[inline]
pub fn board_switch_turn(state: &mut BoardState) {
    // SAFETY: `state` is a valid writable `BoardState`.
    unsafe { ffi::board_switch_turn(state) };
}

/// Generate all legal plays for `state.turn` with dice `(d1, d2)` into `plays`.
///
/// Zero heap allocations; thread-safe (uses `_Thread_local` dedup table in C).
/// Every returned `plays[i].resulting_state.turn` is already switched to the opponent.
///
/// # Panics
/// Panics in debug builds if `d1` or `d2` is not in `1..=6` or `state.turn` is invalid.
#[inline]
pub fn get_legal_plays(state: &BoardState, d1: i32, d2: i32, plays: &mut [Play]) -> usize {
    debug_assert!((1..=6).contains(&d1) && (1..=6).contains(&d2));
    debug_assert!(state.turn == WHITE || state.turn == BLACK);
    if plays.is_empty() {
        return 0;
    }
    let cap = plays.len().min(c_int::MAX as usize) as c_int;
    // SAFETY: `plays` has `cap` writable `Play` slots; `get_legal_plays` is thread-safe.
    let n =
        unsafe { ffi::get_legal_plays(state, d1 as c_int, d2 as c_int, plays.as_mut_ptr(), cap) };
    debug_assert!(n >= 0 && (n as usize) <= plays.len());
    n.max(0) as usize
}

/// Generate all legal plays and encode each resulting state into `encoded_features`
/// (`NUM_FEATURES_196` floats per play).
///
/// # Panics
/// Panics if `encoded_features.len() < plays.len() * NUM_FEATURES_196`.
#[inline]
pub fn get_legal_plays_encoded(
    state: &BoardState,
    d1: i32,
    d2: i32,
    plays: &mut [Play],
    encoded_features: &mut [f32],
) -> usize {
    debug_assert!((1..=6).contains(&d1) && (1..=6).contains(&d2));
    debug_assert!(state.turn == WHITE || state.turn == BLACK);
    let max_by_feats = encoded_features.len() / NUM_FEATURES_196;
    assert!(
        max_by_feats >= plays.len(),
        "encoded_features too short: {} floats for {} play slots (need {})",
        encoded_features.len(),
        plays.len(),
        plays.len() * NUM_FEATURES_196
    );
    if plays.is_empty() {
        return 0;
    }
    let cap = plays.len().min(c_int::MAX as usize) as c_int;
    // SAFETY: Both `plays` and `encoded_features` have room for `cap` entries.
    let n = unsafe {
        ffi::get_legal_plays_encoded(
            state,
            d1 as c_int,
            d2 as c_int,
            plays.as_mut_ptr(),
            cap,
            encoded_features.as_mut_ptr(),
        )
    };
    debug_assert!(n >= 0 && (n as usize) <= plays.len());
    n.max(0) as usize
}

/// Encode `state` into a 196-float perspective feature vector from `state.turn`'s view.
#[inline]
pub fn encode_state(state: &BoardState, features: &mut [f32; NUM_FEATURES_196]) {
    debug_assert!(state.turn == WHITE || state.turn == BLACK);
    // SAFETY: `features` points to exactly `NUM_FEATURES_196` writable floats.
    unsafe { ffi::encode_state(state, features.as_mut_ptr()) };
}

/// Encode `state` into the first `NUM_FEATURES_196` elements of `features`.
///
/// # Panics
/// Panics if `features.len() < NUM_FEATURES_196`.
#[inline]
pub fn encode_state_slice(state: &BoardState, features: &mut [f32]) {
    assert!(
        features.len() >= NUM_FEATURES_196,
        "features slice too short: got {}, need >= {NUM_FEATURES_196}",
        features.len()
    );
    debug_assert!(state.turn == WHITE || state.turn == BLACK);
    // SAFETY: `features` has at least `NUM_FEATURES_196` writable floats.
    unsafe { ffi::encode_state(state, features.as_mut_ptr()) };
}

/// Compute gnubg 1.08 SanityCheck "impossible" gammon/backgammon mask on `n_rows`
/// packed `perspective196` rows.
///
/// Writes `mask[4 * r + 0..4]` (`1` = impossible: `P(wg)`, `P(wbg)`, `P(lg)`, `P(lbg)`)
/// and returns the number of rows with at least one `1`.
///
/// # Panics
/// Panics if `x.len() < n_rows * NUM_FEATURES_196` or `mask.len() < n_rows * 4`.
#[inline]
pub fn prob5_impossible_mask(x: &[f32], n_rows: usize, mask: &mut [u8]) -> usize {
    assert!(
        x.len() >= n_rows * NUM_FEATURES_196,
        "x too short: {} floats for {n_rows} rows",
        x.len()
    );
    assert!(
        mask.len() >= n_rows * 4,
        "mask too short: {} bytes for {n_rows} rows",
        mask.len()
    );
    if n_rows == 0 {
        return 0;
    }
    let n = i32::try_from(n_rows).expect("n_rows exceeds c_int::MAX");
    // SAFETY: Lengths verified above; C reads `n * 196` floats and writes `n * 4` bytes.
    unsafe { ffi::prob5_impossible_mask(x.as_ptr(), n, mask.as_mut_ptr()) as usize }
}

/// Single-row convenience wrapper for [`prob5_impossible_mask`].
#[inline]
pub fn prob5_impossible_mask_one(x: &[f32; NUM_FEATURES_196]) -> [u8; 4] {
    let mut mask = [0u8; 4];
    // SAFETY: `x` has 196 floats and `mask` has 4 bytes.
    unsafe {
        ffi::prob5_impossible_mask(x.as_ptr(), 1, mask.as_mut_ptr());
    }
    mask
}

// ── Standalone Janowski money-cube math (puretd_janowski.c) ────────

/// Unfolded Janowski cubeful money equity (`bgc_jan_equity`).
///
/// - `p`: `[P(w), P(wg), P(wbg), P(lg), P(lbg)]` of the player on roll.
/// - `persp`: `PERSP_CENTERED` (0), `PERSP_MINE` (1), or `PERSP_THEIRS` (2).
/// - `x`: cube-life index (default `0.76`).
#[inline]
pub fn bgc_jan_equity(p: &[f64; 5], persp: i32, x: f64, jacoby: bool) -> f64 {
    // SAFETY: Pure read-only math over 5 doubles.
    unsafe { ffi::bgc_jan_equity(p.as_ptr(), persp as c_int, x as c_double, i32::from(jacoby)) }
}

/// Folded Janowski cubeful money equity (`bgc_jan_equity_folded`).
#[inline]
pub fn bgc_jan_equity_folded(p: &[f64; 5], persp: i32, x: f64, jacoby: bool) -> f64 {
    // SAFETY: Pure read-only math over 5 doubles.
    unsafe {
        ffi::bgc_jan_equity_folded(p.as_ptr(), persp as c_int, x as c_double, i32::from(jacoby))
    }
}

/// Cubeless money equity (gammons count) from 5 probabilities (`bgc_jan_cubeless_equity`).
#[inline]
pub fn bgc_jan_cubeless_equity(p: &[f64; 5]) -> f64 {
    // SAFETY: Pure read-only math over 5 doubles.
    unsafe { ffi::bgc_jan_cubeless_equity(p.as_ptr()) }
}

/// Fold a cube decision (`bgc_jan_fold`, drop point `1.0`).
#[inline]
pub fn bgc_jan_fold(nd: f64, dt: f64) -> f64 {
    // SAFETY: Pure math.
    unsafe { ffi::bgc_jan_fold(nd as c_double, dt as c_double) }
}

/// Money cube action (`bgc_jan_money_cube_action`), returning `(should_double, should_take)`.
#[inline]
pub fn bgc_jan_money_cube_action(nd: f64, dt: f64, persp: i32, jacoby: bool) -> (bool, bool) {
    let mut take: c_int = 0;
    // SAFETY: Valid `take` out-pointer.
    let dbl = unsafe {
        ffi::bgc_jan_money_cube_action(
            nd as c_double,
            dt as c_double,
            persp as c_int,
            i32::from(jacoby),
            &mut take,
        )
    };
    (dbl != 0, take != 0)
}

// ── Bearoff tables (`Send + Sync` read-only mmap) ──────────────────

/// Thread-safe (`Send + Sync`) handle to a read-only `mmap`'d `BGBO` v1 bearoff file
/// (`bgc_bearoff` in `c_api/puretd_janowski.c`).
pub struct BearoffTables {
    raw: NonNull<ffi::bgc_bearoff>,
}

/// Alias matching the C struct name (`bgc_bearoff`).
pub type BgcBearoff = BearoffTables;

// SAFETY: `bgc_bearoff` is initialized once in `bgc_bearoff_open` (`mmap PROT_READ` +
// immutable rank tables) and never mutated afterward (`puretd.h:229`).
unsafe impl Send for BearoffTables {}
unsafe impl Sync for BearoffTables {}

impl BearoffTables {
    /// Open and `mmap` a `BGBO` v1 bearoff file exported by `bearoff.export_c_tables`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, SysError> {
        let cpath = path_to_cstring(path.as_ref())?;
        let mut err = [0 as c_char; 512];
        // SAFETY: Valid NUL-terminated path and writable error buffer.
        let ptr = unsafe { ffi::bgc_bearoff_open(cpath.as_ptr(), err.as_mut_ptr(), err.len()) };
        match NonNull::new(ptr) {
            Some(raw) => Ok(Self { raw }),
            None => {
                err[err.len() - 1] = 0;
                // SAFETY: Buffer was zero-initialized and NUL-terminated.
                let msg = unsafe { CStr::from_ptr(err.as_ptr()) }
                    .to_string_lossy()
                    .into_owned();
                Err(SysError::new(if msg.is_empty() {
                    format!("bgc_bearoff_open failed for '{}'", path.as_ref().display())
                } else {
                    msg
                }))
            }
        }
    }

    /// Raw pointer to the underlying `bgc_bearoff` (for interop / oracle attachment).
    #[inline]
    pub fn as_ptr(&self) -> *const ffi::bgc_bearoff {
        self.raw.as_ptr()
    }

    /// Exact one-sided bearoff 5-vector probabilities (`bgc_bo_exact_probs5`).
    ///
    /// Note: Callers must check `board_is_game_over` first (`puretd_janowski.c:493-500`
    /// returns zeros on terminal boards).
    pub fn exact_probs5(&self, state: &BoardState) -> Result<Option<[f64; 5]>, SysError> {
        let mut p = [0.0f64; 5];
        // SAFETY: `self.raw` is a live immutable `bgc_bearoff`.
        let rc = unsafe { ffi::bgc_bo_exact_probs5(self.raw.as_ptr(), state, p.as_mut_ptr()) };
        match rc {
            1 => Ok(Some(p)),
            0 => Ok(None),
            _ => Err(SysError::new("bgc_bo_exact_probs5 failed")),
        }
    }

    /// Two-sided gammon-free bearoff win probability (`bgc_bo_ts_win_prob`).
    pub fn ts_win_prob(&self, state: &BoardState) -> Result<Option<f64>, SysError> {
        let mut p = 0.0f64;
        // SAFETY: `self.raw` is a live immutable `bgc_bearoff`.
        let rc = unsafe { ffi::bgc_bo_ts_win_prob(self.raw.as_ptr(), state, &mut p) };
        match rc {
            1 => Ok(Some(p)),
            0 => Ok(None),
            _ => Err(SysError::new("bgc_bo_ts_win_prob failed")),
        }
    }

    /// Exact cubeful money `(v_no_double, v_double_take)` for `TIER_TS` / `TIER_HAZ`
    /// (`bgc_bo_race_cube_values`).
    pub fn race_cube_values(
        &self,
        state: &BoardState,
        persp: i32,
    ) -> Result<Option<(f64, f64)>, SysError> {
        let mut nd = 0.0f64;
        let mut dt = 0.0f64;
        // SAFETY: `self.raw` is a live immutable `bgc_bearoff`.
        let rc = unsafe {
            ffi::bgc_bo_race_cube_values(self.raw.as_ptr(), state, persp as c_int, &mut nd, &mut dt)
        };
        match rc {
            1 => Ok(Some((nd, dt))),
            0 => Ok(None),
            _ => Err(SysError::new("bgc_bo_race_cube_values failed")),
        }
    }

    /// Exact cubeful money equity for `TIER_TS` / `TIER_HAZ` (`bgc_bo_race_equity`).
    pub fn race_equity(
        &self,
        state: &BoardState,
        persp: i32,
        fold: bool,
    ) -> Result<Option<f64>, SysError> {
        let mut v = 0.0f64;
        // SAFETY: `self.raw` is a live immutable `bgc_bearoff`.
        let rc = unsafe {
            ffi::bgc_bo_race_equity(
                self.raw.as_ptr(),
                state,
                persp as c_int,
                i32::from(fold),
                &mut v,
            )
        };
        match rc {
            1 => Ok(Some(v)),
            0 => Ok(None),
            _ => Err(SysError::new("bgc_bo_race_equity failed")),
        }
    }

    /// Create a per-thread cached bearoff router (`bgc_boroute`) borrowing these tables.
    pub fn router(&self, hazard: bool) -> Result<BearoffRouter<'_>, SysError> {
        // SAFETY: `self.raw` lives at least as long as the returned `BearoffRouter<'_>`.
        let ptr = unsafe { ffi::bgc_i_bo_new(self.raw.as_ptr(), i32::from(hazard)) };
        match NonNull::new(ptr) {
            Some(raw) => Ok(BearoffRouter {
                raw,
                _tables: PhantomData,
                _not_sync: PhantomData,
            }),
            None => Err(SysError::new("bgc_i_bo_new allocation failed")),
        }
    }
}

impl Drop for BearoffTables {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was created by `bgc_bearoff_open` and is closed once.
        unsafe { ffi::bgc_bearoff_close(self.raw.as_ptr()) };
    }
}

/// Free-function wrapper for [`BearoffTables::exact_probs5`].
#[inline]
pub fn bgc_bo_exact_probs5(
    tables: &BearoffTables,
    state: &BoardState,
) -> Result<Option<[f64; 5]>, SysError> {
    tables.exact_probs5(state)
}

/// Free-function wrapper for [`BearoffTables::ts_win_prob`].
#[inline]
pub fn bgc_bo_ts_win_prob(
    tables: &BearoffTables,
    state: &BoardState,
) -> Result<Option<f64>, SysError> {
    tables.ts_win_prob(state)
}

/// Free-function wrapper for [`BearoffTables::race_cube_values`].
#[inline]
pub fn bgc_bo_race_cube_values(
    tables: &BearoffTables,
    state: &BoardState,
    persp: i32,
) -> Result<Option<(f64, f64)>, SysError> {
    tables.race_cube_values(state, persp)
}

/// Free-function wrapper for [`BearoffTables::race_equity`].
#[inline]
pub fn bgc_bo_race_equity(
    tables: &BearoffTables,
    state: &BoardState,
    persp: i32,
    fold: bool,
) -> Result<Option<f64>, SysError> {
    tables.race_equity(state, persp, fold)
}

// ── Per-thread cached bearoff router (`!Sync`) ─────────────────────

/// Per-thread cached bearoff router (`bgc_boroute` in `c_api/puretd_janowski.c`).
///
/// Holds a 1,024-slot hazard-DP cache and reusable `ts_wnd` scratch buffer while
/// statically borrowing `&'a BearoffTables`. Strictly `!Sync`.
pub struct BearoffRouter<'a> {
    raw: NonNull<ffi::bgc_boroute>,
    _tables: PhantomData<&'a BearoffTables>,
    _not_sync: PhantomData<Cell<()>>,
}

// SAFETY: `bgc_boroute` owns only heap buffers and a `const bgc_bearoff *` (`Sync`).
unsafe impl Send for BearoffRouter<'_> {}

impl BearoffRouter<'_> {
    /// Enable or disable hazard-tier routing (`TIER_HAZ`).
    #[inline]
    pub fn set_hazard(&mut self, hazard: bool) {
        // SAFETY: Exclusive access to a live `bgc_boroute`.
        unsafe { ffi::bgc_i_bo_set_hazard(self.raw.as_ptr(), i32::from(hazard)) };
    }

    /// Returns `true` if `state` may reach bearoff within `plies` (`bearoff.may_reach_bearoff`).
    #[inline]
    pub fn may_reach(state: &BoardState, plies: i32) -> bool {
        // SAFETY: Pure read-only inspection of `state`.
        unsafe { ffi::bgc_i_bo_may_reach(state, plies as c_int) != 0 }
    }

    /// Folded exact race equity for all 3 cube perspectives `[CENTERED, MINE, THEIRS]`.
    pub fn folded(&mut self, state: &BoardState) -> Result<Option<[f64; 3]>, SysError> {
        let mut out = [0.0f64; 3];
        // SAFETY: Exclusive access to `self.raw` and valid state/output pointers.
        let rc = unsafe { ffi::bgc_i_bo_folded(self.raw.as_ptr(), state, out.as_mut_ptr()) };
        match rc {
            1 => Ok(Some(out)),
            0 => Ok(None),
            _ => Err(SysError::new("bgc_i_bo_folded allocation failure")),
        }
    }

    /// Folded exact race equity for all 3 cube perspectives from a `perspective196` row.
    pub fn folded_row(
        &mut self,
        row: &[f32; NUM_FEATURES_196],
    ) -> Result<Option<[f64; 3]>, SysError> {
        let mut out = [0.0f64; 3];
        // SAFETY: Exclusive access to `self.raw`; `row` has 196 floats.
        let rc =
            unsafe { ffi::bgc_i_bo_folded_row(self.raw.as_ptr(), row.as_ptr(), out.as_mut_ptr()) };
        match rc {
            1 => Ok(Some(out)),
            0 => Ok(None),
            _ => Err(SysError::new("bgc_i_bo_folded_row allocation failure")),
        }
    }

    /// Exact cubeful `(v_no_double, v_double_take)` using cached hazard DP / reusable scratch.
    pub fn cube_values(
        &mut self,
        state: &BoardState,
        persp: i32,
    ) -> Result<Option<(f64, f64)>, SysError> {
        let mut nd = 0.0f64;
        let mut dt = 0.0f64;
        // SAFETY: Exclusive access to `self.raw` and valid state/output pointers.
        let rc = unsafe {
            ffi::bgc_i_bo_cube(self.raw.as_ptr(), state, persp as c_int, &mut nd, &mut dt)
        };
        match rc {
            1 => Ok(Some((nd, dt))),
            0 => Ok(None),
            _ => Err(SysError::new("bgc_i_bo_cube allocation failure")),
        }
    }
}

impl Drop for BearoffRouter<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.raw` was allocated by `bgc_i_bo_new` and is freed once.
        unsafe { ffi::bgc_i_bo_free(self.raw.as_ptr()) };
    }
}

// ── Unit tests (C ABI layout + movegen + encoding + Janowski) ──────

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::{align_of, offset_of, size_of};

    #[repr(C)]
    #[derive(Default)]
    struct PuretdSysLayoutInfo {
        board_state_size: usize,
        board_state_align: usize,
        board_state_off_points: usize,
        board_state_off_bar: usize,
        board_state_off_off: usize,
        board_state_off_turn: usize,

        move_size: usize,
        move_align: usize,
        move_off_src: usize,
        move_off_dst: usize,

        play_size: usize,
        play_align: usize,
        play_off_moves: usize,
        play_off_num_moves: usize,
        play_off_resulting_state: usize,

        nn_model_size: usize,
        nn_model_align: usize,
        nn_model_off_format_version: usize,
        nn_model_off_encoder_name: usize,
        nn_model_off_num_hidden: usize,
        nn_model_off_input_size: usize,
        nn_model_off_activation: usize,
        nn_model_off_output_mode: usize,
        nn_model_off_prob5_board_sanity: usize,
        nn_model_off_hidden_sizes: usize,
        nn_model_off_weight: usize,
        nn_model_off_bias: usize,
        nn_model_off_layer_in: usize,
        nn_model_off_layer_out: usize,
        nn_model_off_buf_a: usize,
        nn_model_off_buf_b: usize,

        bgc_cube_size: usize,
        bgc_cube_align: usize,
        bgc_cube_eval_size: usize,
        bgc_cube_eval_align: usize,
        bgc_search_size: usize,
        bgc_search_align: usize,
        bgc_jan_opts_size: usize,
        bgc_jan_opts_align: usize,
        bgc_encoder_info_size: usize,
        bgc_encoder_info_align: usize,
    }

    extern "C" {
        fn puretd_sys_get_layout_info(out: *mut PuretdSysLayoutInfo);
    }

    #[test]
    fn c_abi_layout_matches_headers() {
        let mut c = PuretdSysLayoutInfo::default();
        // SAFETY: `c` is a valid writable `PuretdSysLayoutInfo` matching `layout_check.c`.
        unsafe { puretd_sys_get_layout_info(&mut c) };

        // BoardState
        assert_eq!(size_of::<BoardState>(), c.board_state_size);
        assert_eq!(align_of::<BoardState>(), c.board_state_align);
        assert_eq!(offset_of!(BoardState, points), c.board_state_off_points);
        assert_eq!(offset_of!(BoardState, bar), c.board_state_off_bar);
        assert_eq!(offset_of!(BoardState, off), c.board_state_off_off);
        assert_eq!(offset_of!(BoardState, turn), c.board_state_off_turn);

        // MoveStep (C Move)
        assert_eq!(size_of::<MoveStep>(), c.move_size);
        assert_eq!(align_of::<MoveStep>(), c.move_align);
        assert_eq!(offset_of!(MoveStep, src), c.move_off_src);
        assert_eq!(offset_of!(MoveStep, dst), c.move_off_dst);

        // Play
        assert_eq!(size_of::<Play>(), c.play_size);
        assert_eq!(align_of::<Play>(), c.play_align);
        assert_eq!(offset_of!(Play, moves), c.play_off_moves);
        assert_eq!(offset_of!(Play, num_moves), c.play_off_num_moves);
        assert_eq!(
            offset_of!(Play, resulting_state),
            c.play_off_resulting_state
        );

        // NNModel
        assert_eq!(size_of::<ffi::NNModel>(), c.nn_model_size);
        assert_eq!(align_of::<ffi::NNModel>(), c.nn_model_align);
        assert_eq!(
            offset_of!(ffi::NNModel, format_version),
            c.nn_model_off_format_version
        );
        assert_eq!(
            offset_of!(ffi::NNModel, encoder_name),
            c.nn_model_off_encoder_name
        );
        assert_eq!(
            offset_of!(ffi::NNModel, num_hidden),
            c.nn_model_off_num_hidden
        );
        assert_eq!(
            offset_of!(ffi::NNModel, input_size),
            c.nn_model_off_input_size
        );
        assert_eq!(
            offset_of!(ffi::NNModel, activation),
            c.nn_model_off_activation
        );
        assert_eq!(
            offset_of!(ffi::NNModel, output_mode),
            c.nn_model_off_output_mode
        );
        assert_eq!(
            offset_of!(ffi::NNModel, prob5_board_sanity),
            c.nn_model_off_prob5_board_sanity
        );
        assert_eq!(
            offset_of!(ffi::NNModel, hidden_sizes),
            c.nn_model_off_hidden_sizes
        );
        assert_eq!(offset_of!(ffi::NNModel, weight), c.nn_model_off_weight);
        assert_eq!(offset_of!(ffi::NNModel, bias), c.nn_model_off_bias);
        assert_eq!(offset_of!(ffi::NNModel, layer_in), c.nn_model_off_layer_in);
        assert_eq!(
            offset_of!(ffi::NNModel, layer_out),
            c.nn_model_off_layer_out
        );
        assert_eq!(offset_of!(ffi::NNModel, buf_a), c.nn_model_off_buf_a);
        assert_eq!(offset_of!(ffi::NNModel, buf_b), c.nn_model_off_buf_b);

        // puretd.h structs
        assert_eq!(size_of::<BgcCube>(), c.bgc_cube_size);
        assert_eq!(align_of::<BgcCube>(), c.bgc_cube_align);
        assert_eq!(size_of::<BgcCubeEval>(), c.bgc_cube_eval_size);
        assert_eq!(align_of::<BgcCubeEval>(), c.bgc_cube_eval_align);
        assert_eq!(size_of::<ffi::BgcSearch>(), c.bgc_search_size);
        assert_eq!(align_of::<ffi::BgcSearch>(), c.bgc_search_align);
        assert_eq!(size_of::<ffi::BgcJanOpts>(), c.bgc_jan_opts_size);
        assert_eq!(align_of::<ffi::BgcJanOpts>(), c.bgc_jan_opts_align);
        assert_eq!(size_of::<BgcEncoderInfo>(), c.bgc_encoder_info_size);
        assert_eq!(align_of::<BgcEncoderInfo>(), c.bgc_encoder_info_align);
    }

    #[test]
    fn initial_board_movegen_31_and_encoding() {
        let mut board = board_initial();
        assert!(!board_is_game_over(&board));
        assert_eq!(board_winner(&board), None);
        assert_eq!(board_game_result(&board), 0);
        assert_eq!(board.turn, WHITE);
        assert_eq!(board.points[23], 2);
        assert_eq!(board.points[12], 5);
        assert_eq!(board.points[7], 3);
        assert_eq!(board.points[5], 5);
        assert_eq!(board.points[0], -2);
        assert_eq!(board.points[18], -5);

        // Opening roll 3-1 has exactly 16 distinct legal plays (tests/test_backgammon_engine.py:30).
        let mut plays = vec![Play::default(); MAX_PLAYS];
        let count = get_legal_plays(&board, 3, 1, &mut plays);
        assert_eq!(count, 16);
        for p in &plays[..count] {
            assert_eq!(p.num_moves, 2);
            assert_eq!(p.resulting_state.turn, BLACK);
            assert!(!board_is_game_over(&p.resulting_state));
        }

        // Combined get_legal_plays_encoded matches individual encode_state bit-for-bit.
        let mut plays2 = vec![Play::default(); 64];
        let mut batch_feats = vec![0.0f32; 64 * NUM_FEATURES_196];
        let count2 = get_legal_plays_encoded(&board, 3, 1, &mut plays2, &mut batch_feats);
        assert_eq!(count2, 16);
        let mut single_feat = [0.0f32; NUM_FEATURES_196];
        for i in 0..count2 {
            encode_state(&plays[i].resulting_state, &mut single_feat);
            let row = &batch_feats[i * NUM_FEATURES_196..(i + 1) * NUM_FEATURES_196];
            assert_eq!(row, &single_feat);
        }

        // Initial board: neither side has borne off, contact position -> all gammons/bgs possible.
        let mut init_feat = [0.0f32; NUM_FEATURES_196];
        encode_state(&board, &mut init_feat);
        let mut mask = [99u8; 4];
        let any = prob5_impossible_mask(&init_feat, 1, &mut mask);
        assert_eq!(any, 0);
        assert_eq!(mask, [0, 0, 0, 0]);
        assert_eq!(prob5_impossible_mask_one(&init_feat), [0, 0, 0, 0]);

        // Switching turn on the symmetric initial board produces the exact same perspective features.
        board_switch_turn(&mut board);
        assert_eq!(board.turn, BLACK);
        let mut black_feat = [0.0f32; NUM_FEATURES_196];
        encode_state(&board, &mut black_feat);
        assert_eq!(init_feat, black_feat);
    }

    #[test]
    fn board_game_result_and_impossible_mask_cases() {
        // Normal win: WHITE off 15, BLACK off 1
        let mut normal = BoardState::default();
        normal.off[WHITE as usize] = 15;
        normal.off[BLACK as usize] = 1;
        normal.points[23] = -14;
        assert!(board_is_game_over(&normal));
        assert_eq!(board_winner(&normal), Some(WHITE));
        assert_eq!(board_game_result(&normal), 1);

        // Gammon: WHITE off 15, BLACK off 0, all BLACK checkers outside WHITE home (0..6) and off bar
        let mut gammon = BoardState::default();
        gammon.off[WHITE as usize] = 15;
        gammon.points[20] = -15;
        assert_eq!(board_game_result(&gammon), 2);

        // Backgammon via bar
        let mut bg_bar = BoardState::default();
        bg_bar.off[WHITE as usize] = 15;
        bg_bar.bar[BLACK as usize] = 1;
        bg_bar.points[20] = -14;
        assert_eq!(board_game_result(&bg_bar), 3);

        // Backgammon via winner's home board
        let mut bg_home = BoardState::default();
        bg_home.off[BLACK as usize] = 15;
        bg_home.points[20] = 1; // WHITE checker in BLACK home (18..24)
        bg_home.points[5] = 14;
        assert_eq!(board_winner(&bg_home), Some(BLACK));
        assert_eq!(board_game_result(&bg_home), 3);

        // Non-terminal bearoff where both sides have borne off >= 1 -> all 4 gammons/bgs impossible.
        let mut bearoff = BoardState::default();
        bearoff.off[WHITE as usize] = 5;
        bearoff.points[0] = 10;
        bearoff.off[BLACK as usize] = 3;
        bearoff.points[23] = -12;
        bearoff.turn = WHITE;
        let mut feat = [0.0f32; NUM_FEATURES_196];
        encode_state(&bearoff, &mut feat);
        assert_eq!(prob5_impossible_mask_one(&feat), [1, 1, 1, 1]);
    }

    #[test]
    fn janowski_math_smoke() {
        // 50/50 gammon-free position: equity = 0, centered/mine/theirs with Jacoby
        let p = [0.5, 0.0, 0.0, 0.0, 0.0];
        assert!((bgc_jan_cubeless_equity(&p) - 0.0).abs() < 1e-12);
        assert!((bgc_jan_equity(&p, PERSP_CENTERED, 0.76, true) - 0.0).abs() < 1e-12);
        let e_mine = bgc_jan_equity(&p, PERSP_MINE, 0.76, false);
        let e_theirs = bgc_jan_equity(&p, PERSP_THEIRS, 0.76, false);
        assert!(e_mine > 0.0);
        assert!(e_theirs < 0.0);
        assert!((e_mine + e_theirs).abs() < 1e-12);

        // Fold & money cube action checks
        assert!((bgc_jan_fold(0.4, 0.8) - 0.8).abs() < 1e-12);
        assert!((bgc_jan_fold(0.4, 1.4) - 1.0).abs() < 1e-12);
        assert_eq!(
            bgc_jan_money_cube_action(0.4, 0.8, PERSP_CENTERED, true),
            (true, true)
        );
        assert_eq!(
            bgc_jan_money_cube_action(0.4, 1.2, PERSP_CENTERED, true),
            (true, false)
        );
        assert_eq!(
            bgc_jan_money_cube_action(0.4, 0.3, PERSP_CENTERED, true),
            (false, true)
        );
    }

    #[test]
    fn bearoff_tables_send_sync_assert() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<BearoffTables>();
    }
}
