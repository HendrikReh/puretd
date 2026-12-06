//! Raw C FFI declarations for `c_engine/bg_engine.h`, `c_api/puretd.h`,
//! `c_api/puretd_internal.h`, and `c_inference/nn_eval.h`.
//!
//! # Thread-safety rules
//! - `get_legal_plays_encoded_21` (`c_engine/bg_engine.c:675`) uses a
//!   non-thread-local `static Play splays[MAX_PLAYS]` and is **intentionally
//!   omitted** from these bindings. Never bind or call it.
//! - `get_legal_plays` uses `_Thread_local BoardHashSet movegen_seen` and
//!   caller-owned `Play` buffers, so it is thread-safe.
//! - `bgc_bearoff` is an immutable read-only `mmap` and is thread-safe (`Send + Sync`).
//! - `NNModel` (mutates `buf_a`/`buf_b` even through `const NNModel *`) and
//!   `bgc_engine` are thread-confined (`!Sync`), available only under `feature = "oracle"`.

#![allow(non_camel_case_types)]

use libc::{c_char, c_double, c_float, c_int, c_uchar};

// ── bg_engine.h constants ──────────────────────────────────────────

pub const WHITE: c_int = 0;
pub const BLACK: c_int = 1;

pub const NUM_POINTS: usize = 24;
pub const NUM_CHECKERS: c_int = 15;
pub const NUM_FEATURES_196: usize = 196;

pub const BAR_SENTINEL: c_int = -1;
pub const OFF_SENTINEL: c_int = -2;

pub const MAX_MOVES_PER_PLAY: usize = 4;
pub const MAX_PLAYS: usize = 4096;

// ── puretd.h / puretd_internal.h constants ─────────────────────────

pub const BGC_ABI_VERSION: c_int = 6;

pub const BGC_KIND_PROB: c_int = 0;
pub const BGC_KIND_EQUITY: c_int = 1;
pub const BGC_KIND_CUBEFUL: c_int = 2;
pub const BGC_KIND_PROB5: c_int = 3;
pub const BGC_KIND_PROB5JAN: c_int = 6;

pub const PERSP_CENTERED: c_int = 0;
pub const PERSP_MINE: c_int = 1;
pub const PERSP_THEIRS: c_int = 2;

pub const CUBE_OWNER_CENTERED: c_int = 0;
pub const CUBE_OWNER_WHITE: c_int = 1;
pub const CUBE_OWNER_BLACK: c_int = 2;

// ── nn_eval.h constants ────────────────────────────────────────────

pub const NN_MAX_LAYERS: usize = 8;
pub const NN_PROB5_OUTPUTS: usize = 5;
pub const NN_ENCODER_NAME_MAX: usize = 64;

pub const NN_ACTIVATION_RELU: c_int = 0;
pub const NN_ACTIVATION_SIGMOID: c_int = 1;
pub const NN_ACTIVATION_TANH: c_int = 2;
pub const NN_ACTIVATION_LEAKY_RELU: c_int = 3;
pub const NN_ACTIVATION_HARDSIGMOID: c_int = 4;

pub const NN_OUTPUT_PROBABILITY: c_int = 0;
pub const NN_OUTPUT_EQUITY: c_int = 1;
pub const NN_OUTPUT_PROB5: c_int = 2;

pub const NN_FORMAT_LEGACY: c_int = 1;
pub const NN_FORMAT_VERSION: c_int = 2;

// ── #[repr(C)] value structs ───────────────────────────────────────

/// Backgammon board state (`BoardState` in `c_engine/bg_engine.h`).
///
/// - `points[i] > 0`: WHITE checkers on point `i` (0..24; WHITE moves 23 -> 0).
/// - `points[i] < 0`: BLACK checkers on point `i` (BLACK moves 0 -> 23).
/// - `bar`: `[WHITE, BLACK]`.
/// - `off`: `[WHITE, BLACK]`.
/// - `turn`: `WHITE` (0) or `BLACK` (1), always the player to act next.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BoardState {
    pub points: [c_int; NUM_POINTS],
    pub bar: [c_int; 2],
    pub off: [c_int; 2],
    pub turn: c_int,
}

impl Default for BoardState {
    fn default() -> Self {
        Self {
            points: [0; NUM_POINTS],
            bar: [0; 2],
            off: [0; 2],
            turn: WHITE,
        }
    }
}

/// Single sub-move (`Move` in `c_engine/bg_engine.h`).
///
/// - `src`: point index `0..=23` or `BAR_SENTINEL` (`-1`).
/// - `dst`: point index `0..=23` or `OFF_SENTINEL` (`-2`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct MoveStep {
    pub src: c_int,
    pub dst: c_int,
}

/// C header alias for [`MoveStep`].
pub type Move = MoveStep;

/// Complete legal turn play (`Play` in `c_engine/bg_engine.h`).
///
/// `resulting_state.turn` is already switched to the opponent by `get_legal_plays`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct Play {
    pub moves: [MoveStep; MAX_MOVES_PER_PLAY],
    pub num_moves: c_int,
    pub resulting_state: BoardState,
}

/// Money cube state (`bgc_cube` in `c_api/puretd.h`).
///
/// - `owner`: `0` centered, `1` WHITE owns, `2` BLACK owns.
/// - `value`: power of two (`1, 2, 4, ...`).
/// - `jacoby`: `0` or `1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct BgcCube {
    pub owner: c_int,
    pub value: c_int,
    pub jacoby: c_int,
}

impl BgcCube {
    /// Create a cube descriptor.
    #[inline]
    pub const fn new(owner: c_int, value: c_int, jacoby: bool) -> Self {
        Self {
            owner,
            value,
            jacoby: if jacoby { 1 } else { 0 },
        }
    }

    /// Standard centered 1-cube.
    #[inline]
    pub const fn centered(jacoby: bool) -> Self {
        Self::new(CUBE_OWNER_CENTERED, 1, jacoby)
    }
}

/// Diagnostic cube evaluation (`bgc_cube_eval` in `c_api/puretd.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BgcCubeEval {
    pub plies: c_int,
    pub v_no_double: c_float,
    pub v_double_take: c_float,
    pub take: c_int,
}

impl Default for BgcCubeEval {
    fn default() -> Self {
        Self {
            plies: 0,
            v_no_double: f32::NAN,
            v_double_take: f32::NAN,
            take: 0,
        }
    }
}

/// 1-ply root move filter (`bgc_search` in `c_api/puretd.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BgcSearch {
    pub root_thresh: c_float,
}

/// Janowski engine options (`bgc_jan_opts` in `c_api/puretd.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BgcJanOpts {
    pub x: c_double,
    pub board_sanity: c_int,
}

/// Encoder metadata (`bgc_encoder_info` in `c_api/puretd.h`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BgcEncoderInfo {
    pub n_base: c_int,
    pub ncube: c_int,
    pub input_size: c_int,
    pub collect: c_int,
}

/// Neural-net model state (`NNModel` in `c_inference/nn_eval.h`).
///
/// Note: `nn_forward` and `nn_forward_prob5` mutate `buf_a` / `buf_b` even
/// though their C parameters are `const NNModel *`. This struct is strictly `!Sync`.
#[repr(C)]
pub struct NNModel {
    pub format_version: c_int,
    pub encoder_name: [c_char; NN_ENCODER_NAME_MAX],
    pub num_hidden: c_int,
    pub input_size: c_int,
    pub activation: c_int,
    pub output_mode: c_int,
    pub prob5_board_sanity: c_int,
    pub hidden_sizes: [c_int; NN_MAX_LAYERS],

    pub weight: [*mut c_float; NN_MAX_LAYERS + 1],
    pub bias: [*mut c_float; NN_MAX_LAYERS + 1],
    pub layer_in: [c_int; NN_MAX_LAYERS + 1],
    pub layer_out: [c_int; NN_MAX_LAYERS + 1],

    pub buf_a: *mut c_float,
    pub buf_b: *mut c_float,
}

// ── Opaque C types ─────────────────────────────────────────────────

/// Opaque read-only mmapped bearoff table (`bgc_bearoff` in `c_api/puretd.h`).
#[repr(C)]
pub struct bgc_bearoff {
    _private: [u8; 0],
}

/// Opaque per-thread bearoff routing cache (`struct bgc_boroute` in `c_api/puretd_internal.h`).
#[repr(C)]
pub struct bgc_boroute {
    _private: [u8; 0],
}

/// Opaque C API engine (`bgc_engine` in `c_api/puretd.h`).
#[cfg(feature = "oracle")]
#[repr(C)]
pub struct bgc_engine {
    _private: [u8; 0],
}

// ── Always-available C symbols (bg_engine.c + puretd_janowski.c) ───

extern "C" {
    // c_engine/bg_engine.h
    pub fn board_init(state: *mut BoardState);
    pub fn board_is_game_over(state: *const BoardState) -> c_int;
    pub fn board_winner(state: *const BoardState) -> c_int;
    pub fn board_switch_turn(state: *mut BoardState);
    pub fn get_legal_plays(
        state: *const BoardState,
        d1: c_int,
        d2: c_int,
        plays: *mut Play,
        max_plays: c_int,
    ) -> c_int;
    pub fn encode_state(state: *const BoardState, features: *mut c_float);
    pub fn get_legal_plays_encoded(
        state: *const BoardState,
        d1: c_int,
        d2: c_int,
        plays: *mut Play,
        max_plays: c_int,
        encoded_features: *mut c_float,
    ) -> c_int;
    pub fn get_play_resulting_state(plays: *const Play, index: c_int, out_state: *mut BoardState);
    pub fn prob5_impossible_mask(x: *const c_float, n: c_int, mask: *mut c_uchar) -> c_int;

    // c_api/puretd_janowski.c -- standalone Janowski math
    pub fn bgc_jan_equity(p: *const c_double, persp: c_int, x: c_double, jacoby: c_int)
        -> c_double;
    pub fn bgc_jan_equity_folded(
        p: *const c_double,
        persp: c_int,
        x: c_double,
        jacoby: c_int,
    ) -> c_double;
    pub fn bgc_jan_cubeless_equity(p: *const c_double) -> c_double;
    pub fn bgc_jan_fold(nd: c_double, dt: c_double) -> c_double;
    pub fn bgc_jan_money_cube_action(
        nd: c_double,
        dt: c_double,
        persp: c_int,
        jacoby: c_int,
        take: *mut c_int,
    ) -> c_int;

    // c_api/puretd_janowski.c -- standalone bearoff tables & lookups
    pub fn bgc_bearoff_open(
        path: *const c_char,
        err: *mut c_char,
        errlen: usize,
    ) -> *mut bgc_bearoff;
    pub fn bgc_bearoff_close(t: *mut bgc_bearoff);
    pub fn bgc_bo_exact_probs5(
        t: *const bgc_bearoff,
        s: *const BoardState,
        p: *mut c_double,
    ) -> c_int;
    pub fn bgc_bo_ts_win_prob(
        t: *const bgc_bearoff,
        s: *const BoardState,
        p: *mut c_double,
    ) -> c_int;
    pub fn bgc_bo_race_cube_values(
        t: *const bgc_bearoff,
        s: *const BoardState,
        persp: c_int,
        nd: *mut c_double,
        dt: *mut c_double,
    ) -> c_int;
    pub fn bgc_bo_race_equity(
        t: *const bgc_bearoff,
        s: *const BoardState,
        persp: c_int,
        fold: c_int,
        v: *mut c_double,
    ) -> c_int;

    // c_api/puretd_janowski.c -- cached bearoff router helpers (zero puretd.c deps)
    pub fn bgc_i_bo_new(t: *const bgc_bearoff, hazard: c_int) -> *mut bgc_boroute;
    pub fn bgc_i_bo_free(r: *mut bgc_boroute);
    pub fn bgc_i_bo_set_hazard(r: *mut bgc_boroute, hazard: c_int);
    pub fn bgc_i_bo_may_reach(s: *const BoardState, plies: c_int) -> c_int;
    pub fn bgc_i_bo_folded(r: *mut bgc_boroute, s: *const BoardState, v: *mut c_double) -> c_int;
    pub fn bgc_i_bo_folded_row(r: *mut bgc_boroute, row: *const c_float, v: *mut c_double)
        -> c_int;
    pub fn bgc_i_bo_cube(
        r: *mut bgc_boroute,
        s: *const BoardState,
        persp: c_int,
        nd: *mut c_double,
        dt: *mut c_double,
    ) -> c_int;
}

// ── Oracle-only C symbols (nn_eval.c + puretd.c + backend_ref.c) ───

#[cfg(feature = "oracle")]
extern "C" {
    // c_inference/nn_eval.h
    pub fn nn_load(model: *mut NNModel, path: *const c_char) -> c_int;
    pub fn nn_free(model: *mut NNModel);
    pub fn nn_forward(model: *const NNModel, input: *const c_float) -> c_float;
    pub fn nn_forward_prob5(
        model: *const NNModel,
        input: *const c_float,
        probs: *mut c_float,
    ) -> c_float;

    // c_api/puretd.h
    pub fn bgc_abi_version() -> c_int;
    pub fn bgc_struct_sizes(out: *mut usize, n: c_int) -> c_int;
    pub fn bgc_open(bgnn_path: *const c_char) -> *mut bgc_engine;
    pub fn bgc_open_ex(
        bgnn_path: *const c_char,
        err: *mut c_char,
        errlen: usize,
    ) -> *mut bgc_engine;
    pub fn bgc_open_janowski(
        bgnn_path: *const c_char,
        err: *mut c_char,
        errlen: usize,
    ) -> *mut bgc_engine;
    pub fn bgc_close(e: *mut bgc_engine);
    pub fn bgc_kind(e: *const bgc_engine) -> c_int;
    pub fn bgc_input_size(e: *const bgc_engine) -> c_int;
    pub fn bgc_encoder_name(e: *const bgc_engine) -> *const c_char;
    pub fn bgc_format_version(e: *const bgc_engine) -> c_int;
    pub fn bgc_describe(e: *const bgc_engine) -> *const c_char;
    pub fn bgc_encoder_lookup(encoder_name: *const c_char, out: *mut BgcEncoderInfo) -> c_int;

    pub fn bgc_value(
        e: *mut bgc_engine,
        s: *const BoardState,
        cube: *const BgcCube,
        is_cube_action: c_int,
    ) -> c_float;
    pub fn bgc_value_prob5(
        e: *mut bgc_engine,
        s: *const BoardState,
        probs: *mut c_float,
        equity: *mut c_float,
    ) -> c_int;
    pub fn bgc_value_1ply(
        e: *mut bgc_engine,
        s: *const BoardState,
        cube: *const BgcCube,
    ) -> c_float;
    pub fn bgc_dice_values(
        e: *mut bgc_engine,
        s: *const BoardState,
        cube: *const BgcCube,
        values: *mut c_double,
    ) -> c_int;
    pub fn bgc_best_move(
        e: *mut bgc_engine,
        s: *const BoardState,
        d1: c_int,
        d2: c_int,
        cube: *const BgcCube,
        plies: c_int,
        out_state: *mut BoardState,
        out_play: *mut Play,
        out_value: *mut c_float,
    ) -> c_int;
    pub fn bgc_score_moves(
        e: *mut bgc_engine,
        s: *const BoardState,
        d1: c_int,
        d2: c_int,
        cube: *const BgcCube,
        plies: c_int,
        scores: *mut c_float,
        states: *mut BoardState,
    ) -> c_int;
    pub fn bgc_set_search(e: *mut bgc_engine, search: *const BgcSearch) -> c_int;
    pub fn bgc_offer_double(
        e: *mut bgc_engine,
        s: *const BoardState,
        cube: *const BgcCube,
        plies: c_int,
        out: *mut BgcCubeEval,
    ) -> c_int;
    pub fn bgc_respond_to_double(
        e: *mut bgc_engine,
        s: *const BoardState,
        cube: *const BgcCube,
        plies: c_int,
        hint: *const BgcCubeEval,
    ) -> c_int;
    pub fn bgc_set_jan(e: *mut bgc_engine, opts: *const BgcJanOpts) -> c_int;
    pub fn bgc_set_bearoff(e: *mut bgc_engine, t: *const bgc_bearoff) -> c_int;
    pub fn bgc_set_bearoff_hazard(e: *mut bgc_engine, on: c_int) -> c_int;
}
