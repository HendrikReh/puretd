//! Native Rust variance-reduced (VR) head-to-head money game & paired-dice batch runner.
//!
//! Matches `c_api/puretd.c` (`bgc_play_game_vr`, `bgc_rng_*`), `gnubg_eval.py`
//! (`play_and_record`, `play_and_record_cubeful`), and `variance_external.py` (`RollObserver`)
//! bit-for-bit:
//! - Exact CPython MT19937 (`random.Random(seed)`) PRNG and `opening_roll` dice stream.
//! - Zero Python per-turn crossings and zero redundant move generation.
//! - Supports 0-, 1-, and 2-ply checker & cube decisions across `Cubeful`, `Prob5Jan`,
//!   `Prob5`, `Equity`, and (when `reference = None`) `Prob` models.
//! - Dynamic work-stealing parallelism across pairs sharing `Arc<Model>` in L2 cache with
//!   strict ascending pair-index output order -> **0-ULP bit-identical** 1t == multi-thread
//!   outcomes and luck totals.

use std::collections::HashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use puretd_sys::{BoardState, BLACK, WHITE};
use rayon::prelude::*;

use crate::expectimax::engine::{Engine, SearchScratch, MAX_DEPTH};
use crate::expectimax::expand::{dice_index, DICE_WEIGHTS};
use crate::expectimax::types::{CubeOwner, CubeState, SearchError};
use crate::parallel::{build_all_core_pool, default_all_core_threads, CancelToken};

/// Maximum pre-double cube value allowed before doubling (`new_value <= 2^30`, matching
/// `variance_external.py:58` and `c_api/puretd.c:1573`).
const MAX_PRE_DOUBLE_CUBE: u32 = 1 << 29;

// ── CPython MT19937 PRNG (bit-exact with `random.Random(seed)` and `bgc_rng`) ──

const MT_N: usize = 624;
const MT_M: usize = 397;

/// Bit-exact port of CPython's `random.Random` Mersenne Twister (`MT19937`,
/// `init_by_array` seeding, `getrandbits`, `randint`), matching `c_api/puretd.c:1437-1512`.
#[derive(Clone, PartialEq, Eq)]
pub struct PyMt19937 {
    mt: [u32; MT_N],
    idx: usize,
}

impl std::fmt::Debug for PyMt19937 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PyMt19937")
            .field("idx", &self.idx)
            .field("mt0", &self.mt[0])
            .finish()
    }
}

impl PyMt19937 {
    /// Construct and seed from a non-negative 64-bit integer seed (matching `random.Random(seed)`).
    pub fn new(seed: u64) -> Self {
        let mut r = Self {
            mt: [0u32; MT_N],
            idx: MT_N,
        };
        r.seed(seed);
        r
    }

    fn init_genrand(&mut self, s: u32) {
        self.mt[0] = s;
        for i in 1..MT_N {
            let prev = self.mt[i - 1];
            self.mt[i] = 1812433253u32
                .wrapping_mul(prev ^ (prev >> 30))
                .wrapping_add(i as u32);
        }
        self.idx = MT_N;
    }

    /// Re-seed using CPython's `init_by_array` for a 64-bit unsigned integer seed.
    pub fn seed(&mut self, seed: u64) {
        let key = [(seed & 0xffff_ffff) as u32, (seed >> 32) as u32];
        let klen = if key[1] != 0 { 2usize } else { 1usize };
        self.init_genrand(19650218u32);
        let mut i = 1usize;
        let mut j = 0usize;
        for _ in 0..MT_N.max(klen) {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1664525u32))
                .wrapping_add(key[j])
                .wrapping_add(j as u32);
            i += 1;
            j += 1;
            if i >= MT_N {
                self.mt[0] = self.mt[MT_N - 1];
                i = 1;
            }
            if j >= klen {
                j = 0;
            }
        }
        for _ in 0..(MT_N - 1) {
            let prev = self.mt[i - 1];
            self.mt[i] = (self.mt[i] ^ (prev ^ (prev >> 30)).wrapping_mul(1566083941u32))
                .wrapping_sub(i as u32);
            i += 1;
            if i >= MT_N {
                self.mt[0] = self.mt[MT_N - 1];
                i = 1;
            }
        }
        self.mt[0] = 0x8000_0000u32;
        self.idx = MT_N;
    }

    /// Generate the next tempered 32-bit unsigned word.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        const MAG01: [u32; 2] = [0x0, 0x9908_b0df];
        if self.idx >= MT_N {
            for kk in 0..(MT_N - MT_M) {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7fff_ffff);
                self.mt[kk] = self.mt[kk + MT_M] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            }
            for kk in (MT_N - MT_M)..(MT_N - 1) {
                let y = (self.mt[kk] & 0x8000_0000) | (self.mt[kk + 1] & 0x7fff_ffff);
                self.mt[kk] = self.mt[kk + MT_M - MT_N] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            }
            let y = (self.mt[MT_N - 1] & 0x8000_0000) | (self.mt[0] & 0x7fff_ffff);
            self.mt[MT_N - 1] = self.mt[MT_M - 1] ^ (y >> 1) ^ MAG01[(y & 1) as usize];
            self.idx = 0;
        }
        let mut y = self.mt[self.idx];
        self.idx += 1;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c_5680;
        y ^= (y << 15) & 0xefc6_0000;
        y ^= y >> 18;
        y
    }

    /// Draw `k` random bits (`1 <= k <= 32`), matching CPython `Random.getrandbits(k)`.
    #[inline]
    pub fn getrandbits(&mut self, k: u32) -> u32 {
        debug_assert!((1..=32).contains(&k));
        self.next_u32() >> (32 - k)
    }

    /// Draw a uniform integer in `a..=b`, matching CPython `Random.randint(a, b)`.
    #[inline]
    pub fn randint(&mut self, a: i32, b: i32) -> i32 {
        debug_assert!(b >= a);
        let n = (b - a + 1) as u32;
        let k = 32 - n.leading_zeros();
        loop {
            let v = self.getrandbits(k);
            if v < n {
                return a + v as i32;
            }
        }
    }
}

/// Opening roll matching `backgammon_engine.opening_roll` and `c_api/puretd.c:1517-1528`.
///
/// Draws `(white_die, black_die)` pairs until they differ; higher die moves first with `(high, low)`.
#[inline]
pub fn opening_roll(rng: &mut PyMt19937) -> (BoardState, (i32, i32)) {
    let (w, b) = loop {
        let w = rng.randint(1, 6);
        let b = rng.randint(1, 6);
        if w != b {
            break (w, b);
        }
    };
    let mut state = BoardState::initial();
    state.turn = if w > b { WHITE } else { BLACK };
    let dice = if w > b { (w, b) } else { (b, w) };
    (state, dice)
}

// ── Thread CPU timing & cached rayon pool ───────────────────────────────────

#[inline]
fn thread_cpu_seconds() -> Option<f64> {
    #[cfg(unix)]
    {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `ts` is a valid writable `libc::timespec`.
        let rc = unsafe { libc::clock_gettime(libc::CLOCK_THREAD_CPUTIME_ID, &mut ts) };
        if rc == 0 {
            Some(ts.tv_sec as f64 + 1e-9 * ts.tv_nsec as f64)
        } else {
            None
        }
    }
    #[cfg(not(unix))]
    {
        None
    }
}

fn vr_pool_cache() -> &'static Mutex<HashMap<usize, Arc<rayon::ThreadPool>>> {
    static CACHE: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn get_or_build_vr_pool(threads: usize) -> Result<Arc<rayon::ThreadPool>, SearchError> {
    let n = threads.max(1);
    let mut map = vr_pool_cache()
        .lock()
        .map_err(|_| SearchError::InvalidArguments("vr thread pool mutex poisoned".to_string()))?;
    if let Some(pool) = map.get(&n) {
        return Ok(Arc::clone(pool));
    }
    let pool = Arc::new(
        build_all_core_pool(n)
            .map_err(|e| SearchError::InvalidArguments(format!("failed to build vr pool: {e}")))?,
    );
    map.insert(n, Arc::clone(&pool));
    Ok(pool)
}

// ── Configuration & result structs ──────────────────────────────────────────

/// Result of a single money-game playout with optional per-roll luck accumulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VrGameResult {
    /// Winning player (`WHITE = 0` or `BLACK = 1`).
    pub winner: i32,
    /// Unscaled game result (`1` single / drop / unactivated Jacoby, `2` gammon, `3` backgammon).
    pub result: i32,
    /// Final doubling cube value (`1` in cubeless; pre-double value on drop).
    pub cube_value: u32,
    /// Whether the game ended by a cube drop.
    pub ended_by_drop: bool,
    /// Total dice rolls played in this game (including opening roll and forced passes).
    pub n_turns: u32,
    /// Number of post-opening turns on which reference luck was accumulated.
    pub n_corrected: u32,
    /// Accumulated centered luck from `WHITE`'s perspective (scaled by `cube_value` if cubeful).
    pub luck_white: f64,
}

impl VrGameResult {
    /// Signed money payoff from `WHITE`'s perspective (`±result * cube_value`).
    #[inline]
    pub fn white_payoff(&self) -> f64 {
        let sign = if self.winner == WHITE { 1.0 } else { -1.0 };
        sign * (self.result as f64) * (self.cube_value as f64)
    }
}

/// Configuration for a paired-dice VR head-to-head batch ([`play_batch_vr`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VrBatchConfig {
    /// Play cubeful money rules (`true`) vs cubeless money rules (`false`).
    pub cubeful: bool,
    /// Enable Jacoby rule when `cubeful == true`.
    pub jacoby: bool,
    /// Search depth (`0..=2`) for `side1`.
    pub plies_side1: u8,
    /// Search depth (`0..=2`) for `side2`.
    pub plies_side2: u8,
    /// Accumulate reference luck on every Nth post-opening turn (`>= 1`).
    pub every: u32,
    /// `true`: single pass with luck correction active (`seconds[0] = cpu_seconds[0] = 0.0`).
    /// `false`: dual-replay verification pass (alternating uncorrected vs corrected order).
    pub single_pass: bool,
    /// Worker thread count across pairs (`1` = calling thread, `0` = all physical cores,
    /// `> 1` = dedicated Rayon pool sharing `Arc<Model>`).
    pub threads: usize,
    /// Optional doubling cube cap (`None` = uncapped up to `2^30`).
    pub cube_cap: Option<u32>,
    /// Starting pair index offset used for dual-pass mode alternation `(pair_start + i + leg) % 2`.
    pub pair_start: usize,
}

impl Default for VrBatchConfig {
    fn default() -> Self {
        Self {
            cubeful: false,
            jacoby: true,
            plies_side1: 0,
            plies_side2: 0,
            every: 1,
            single_pass: true,
            threads: 1,
            cube_cap: None,
            pair_start: 0,
        }
    }
}

/// Result of one paired-dice pair (leg 0: `side1 = WHITE`, leg 1: `side1 = BLACK`).
///
/// Matches the exact per-pair schema expected by `experiments/head_to_head/variance.py`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VrPairResult {
    /// Signed payoff from `side1`'s view for `[leg0, leg1]`.
    pub raw: [f64; 2],
    /// Signed centered luck from `side1`'s view for `[leg0, leg1]`.
    pub luck: [f64; 2],
    /// Total turns (rolls) played for `[leg0, leg1]`.
    pub turns: [i32; 2],
    /// Turns corrected by the reference engine for `[leg0, leg1]`.
    pub corrected: [i32; 2],
    /// Final cube value for `[leg0, leg1]`.
    pub cube_value: [i32; 2],
    /// Whether each leg ended by a cube drop.
    pub ended_by_drop: [bool; 2],
    /// Wall-clock seconds summed over both legs: `[ordinary_mode, corrected_mode]`.
    pub seconds: [f64; 2],
    /// Thread CPU seconds summed over both legs: `[ordinary_mode, corrected_mode]`.
    pub cpu_seconds: [f64; 2],
}

// ── Single-game VR playout ──────────────────────────────────────────────────

/// Play a single cubeless or cubeful money game with optional per-roll reference luck
/// accumulation (`every >= 1`).
///
/// Exact rules parity with `gnubg_eval.play_and_record[_cubeful]`, `variance_external.RollObserver`,
/// and `c_api/puretd.c:play_game_impl`:
/// - Opening roll uses [`opening_roll`] (no doubling on opening turn, no luck correction on turn 1).
/// - Post-opening turns (`n_turns >= 2`): cube offer/response (if `cubeful` and `can_offer`),
///   then dice roll, then luck correction when `(n_turns - 2) % every == 0`, then checker play.
/// - Drops end immediately with `result = 1`, pre-double `cube_value`, and no roll / luck update.
/// - Jacoby rule clamps bearoff gammons/backgammons to `1` while the cube remains centered.
#[allow(clippy::too_many_arguments)]
pub fn play_game_vr(
    white: &Engine,
    black: &Engine,
    reference: Option<&Engine>,
    plies_white: u8,
    plies_black: u8,
    cubeful: bool,
    jacoby: bool,
    every: u32,
    cube_cap: Option<u32>,
    rng: &mut PyMt19937,
    white_scratch: &mut SearchScratch,
    black_scratch: &mut SearchScratch,
    ref_scratch: &mut SearchScratch,
) -> Result<VrGameResult, SearchError> {
    if (plies_white as usize) > MAX_DEPTH {
        return Err(SearchError::UnsupportedDepth(plies_white));
    }
    if (plies_black as usize) > MAX_DEPTH {
        return Err(SearchError::UnsupportedDepth(plies_black));
    }
    if reference.is_some() && every == 0 {
        return Err(SearchError::InvalidArguments(
            "every must be >= 1".to_string(),
        ));
    }
    if let Some(cap) = cube_cap {
        if cap == 0 {
            return Err(SearchError::InvalidArguments(
                "cube_cap must be >= 1".to_string(),
            ));
        }
    }

    let (mut state, opening_dice) = opening_roll(rng);
    let mut cube = CubeState::centered(jacoby);
    let mut first = true;
    let mut n_turns = 0u32;
    let mut n_corrected = 0u32;
    let mut luck_white = 0.0f64;
    let same_engine = std::ptr::eq(white, black);

    while !state.is_game_over() {
        let player = state.turn;
        let (eng, opp, plies, opp_plies) = if player == WHITE {
            (white, black, plies_white, plies_black)
        } else {
            (black, white, plies_black, plies_white)
        };

        // ── Cube decision (not allowed on opening roll) ──────────────
        if cubeful
            && !first
            && cube_cap.is_none_or(|cap| cube.value < cap)
            && cube.can_offer(player)
        {
            let (eng_sc, opp_sc) = if player == WHITE {
                (&mut *white_scratch, &mut *black_scratch)
            } else {
                (&mut *black_scratch, &mut *white_scratch)
            };
            let (should_double, ce) = eng.offer_double(&state, cube, plies, eng_sc)?;
            if should_double {
                let hint = if same_engine { Some(&ce) } else { None };
                let takes = opp.respond_to_double(&state, cube, opp_plies, hint, opp_sc)?;
                if takes {
                    if cube.value > MAX_PRE_DOUBLE_CUBE {
                        return Err(SearchError::InvalidArguments(
                            "cube value exceeds representable money-game limit (2^30)".to_string(),
                        ));
                    }
                    cube = cube.after_take(player);
                } else {
                    return Ok(VrGameResult {
                        winner: player,
                        result: 1,
                        cube_value: cube.value,
                        ended_by_drop: true,
                        n_turns,
                        n_corrected,
                        luck_white,
                    });
                }
            }
        }

        // ── Dice roll ────────────────────────────────────────────────
        let (d1, d2) = if first {
            first = false;
            opening_dice
        } else {
            (rng.randint(1, 6), rng.randint(1, 6))
        };
        n_turns += 1;

        // ── Reference-engine luck accumulation ───────────────────────
        if let Some(ref_eng) = reference {
            if n_turns > 1 && (n_turns - 2).is_multiple_of(every) {
                let ref_cube = if cubeful && ref_eng.mode().is_cubeful() {
                    Some(cube)
                } else {
                    None
                };
                let q = ref_eng.dice_values(&state, ref_cube, ref_scratch)?;
                // Fixed 0..21 f64 summation order for 0-ULP determinism.
                let mut mean = 0.0f64;
                for k in 0..21 {
                    mean += DICE_WEIGHTS[k] * q[k];
                }
                let mut correction = q[dice_index(d1, d2)] - mean;
                if cubeful {
                    correction *= cube.value as f64;
                }
                if player == WHITE {
                    luck_white += correction;
                } else {
                    luck_white -= correction;
                }
                n_corrected += 1;
            }
        }

        // ── Checker play ─────────────────────────────────────────────
        let eng_sc = if player == WHITE {
            &mut *white_scratch
        } else {
            &mut *black_scratch
        };
        let eng_cube = if cubeful && eng.mode().is_cubeful() {
            Some(cube)
        } else {
            None
        };
        if let Some(best) = eng.best_move(&state, (d1, d2), eng_cube, plies, eng_sc)? {
            state = best.play.resulting_state;
        } else {
            state.switch_turn();
        }
    }

    let winner = state.winner().expect("terminal board must have a winner");
    let mut result = state.game_result();
    if cubeful && cube.jacoby && cube.owner == CubeOwner::Centered {
        result = 1;
    }
    let cube_value = if cubeful { cube.value } else { 1 };
    Ok(VrGameResult {
        winner,
        result,
        cube_value,
        ended_by_drop: false,
        n_turns,
        n_corrected,
        luck_white,
    })
}

// ── Paired-dice batch runner ────────────────────────────────────────────────

#[allow(clippy::too_many_arguments)]
fn play_one_pair(
    side1: &Engine,
    side2: &Engine,
    reference: Option<&Engine>,
    pair_idx: usize,
    seed: u64,
    cfg: &VrBatchConfig,
    sc1: &mut SearchScratch,
    sc2: &mut SearchScratch,
    sc_ref: &mut SearchScratch,
) -> Result<VrPairResult, SearchError> {
    let mut out = VrPairResult {
        raw: [0.0; 2],
        luck: [0.0; 2],
        turns: [0; 2],
        corrected: [0; 2],
        cube_value: [1; 2],
        ended_by_drop: [false; 2],
        seconds: [0.0; 2],
        cpu_seconds: [0.0; 2],
    };

    for leg in 0..2usize {
        let sign = if leg == 0 { 1.0 } else { -1.0 };
        let (white, black, pw, pb) = if leg == 0 {
            (side1, side2, cfg.plies_side1, cfg.plies_side2)
        } else {
            (side2, side1, cfg.plies_side2, cfg.plies_side1)
        };
        let (w_sc, b_sc) = if leg == 0 {
            (&mut *sc1, &mut *sc2)
        } else {
            (&mut *sc2, &mut *sc1)
        };

        let g_final = if cfg.single_pass {
            let mut rng = PyMt19937::new(seed);
            let t0 = Instant::now();
            let c0 = thread_cpu_seconds();
            let g = play_game_vr(
                white,
                black,
                reference,
                pw,
                pb,
                cfg.cubeful,
                cfg.jacoby,
                cfg.every,
                cfg.cube_cap,
                &mut rng,
                w_sc,
                b_sc,
                sc_ref,
            )?;
            let dt = t0.elapsed().as_secs_f64().max(1e-9);
            let dc = match (c0, thread_cpu_seconds()) {
                (Some(a), Some(b)) => (b - a).max(1e-9),
                _ => dt,
            };
            out.seconds[1] += dt;
            out.cpu_seconds[1] += dc;
            g
        } else {
            let order = if (cfg.pair_start + pair_idx + leg).is_multiple_of(2) {
                [0usize, 1]
            } else {
                [1usize, 0]
            };
            let mut res_by_mode: [Option<VrGameResult>; 2] = [None, None];
            let mut rng_by_mode: [Option<PyMt19937>; 2] = [None, None];
            for mode in order {
                let mut rng = PyMt19937::new(seed);
                let ref_arg = if mode == 1 { reference } else { None };
                let t0 = Instant::now();
                let c0 = thread_cpu_seconds();
                let g = play_game_vr(
                    white,
                    black,
                    ref_arg,
                    pw,
                    pb,
                    cfg.cubeful,
                    cfg.jacoby,
                    cfg.every,
                    cfg.cube_cap,
                    &mut rng,
                    w_sc,
                    b_sc,
                    sc_ref,
                )?;
                let dt = t0.elapsed().as_secs_f64().max(1e-9);
                let dc = match (c0, thread_cpu_seconds()) {
                    (Some(a), Some(b)) => (b - a).max(1e-9),
                    _ => dt,
                };
                out.seconds[mode] += dt;
                out.cpu_seconds[mode] += dc;
                res_by_mode[mode] = Some(g);
                rng_by_mode[mode] = Some(rng);
            }
            let g0 = res_by_mode[0].unwrap();
            let g1 = res_by_mode[1].unwrap();
            let r0 = rng_by_mode[0].as_ref().unwrap();
            let r1 = rng_by_mode[1].as_ref().unwrap();
            if g0.winner != g1.winner
                || g0.result != g1.result
                || g0.cube_value != g1.cube_value
                || g0.ended_by_drop != g1.ended_by_drop
                || g0.n_turns != g1.n_turns
                || r0 != r1
            {
                return Err(SearchError::InvalidArguments(format!(
                    "correction changed Rust play/dice at pair {}, leg {leg}",
                    cfg.pair_start + pair_idx
                )));
            }
            g1
        };

        out.raw[leg] = sign * g_final.white_payoff();
        out.luck[leg] = sign * g_final.luck_white;
        out.turns[leg] = g_final.n_turns as i32;
        out.corrected[leg] = g_final.n_corrected as i32;
        out.cube_value[leg] = g_final.cube_value as i32;
        out.ended_by_drop[leg] = g_final.ended_by_drop;
    }

    Ok(out)
}

/// Play a batch of paired-dice VR games across `pair_seeds`, returning results in ascending
/// pair index order (`0..pair_seeds.len()`).
///
/// - When `cfg.threads == 1`: executes sequentially on the calling thread (allowing `side1`/`side2`
///   to use their own inner `Engine` thread pools for 2-ply search if configured).
/// - When `cfg.threads == 0` or `cfg.threads > 1`: executes dynamically across a shared Rayon
///   pool (`0` = all physical cores, e.g. 14 on M4 Pro) with per-worker `SearchScratch`es and
///   shared `Arc<Model>` weights. Outcomes (`raw`, `luck`, `turns`, `corrected`, `cube_value`,
///   `ended_by_drop`) are **0-ULP bit-identical** to `cfg.threads == 1`.
pub fn play_batch_vr(
    side1: &Engine,
    side2: &Engine,
    reference: Option<&Engine>,
    pair_seeds: &[u64],
    cfg: &VrBatchConfig,
    cancel: Option<&CancelToken>,
) -> Result<Vec<VrPairResult>, SearchError> {
    if (cfg.plies_side1 as usize) > MAX_DEPTH {
        return Err(SearchError::UnsupportedDepth(cfg.plies_side1));
    }
    if (cfg.plies_side2 as usize) > MAX_DEPTH {
        return Err(SearchError::UnsupportedDepth(cfg.plies_side2));
    }
    if !cfg.single_pass && reference.is_none() {
        return Err(SearchError::InvalidArguments(
            "dual-pass mode (single_pass = false) requires a reference engine".to_string(),
        ));
    }
    if reference.is_some() && cfg.every == 0 {
        return Err(SearchError::InvalidArguments(
            "every must be >= 1".to_string(),
        ));
    }
    if let Some(cap) = cfg.cube_cap {
        if cap == 0 {
            return Err(SearchError::InvalidArguments(
                "cube_cap must be >= 1".to_string(),
            ));
        }
    }
    if cfg.cubeful {
        if !side1.mode().is_cubeful() || !side2.mode().is_cubeful() {
            return Err(SearchError::IncompatibleModel(
                "cubeful play_batch_vr requires cubeful side1 and side2 engines".to_string(),
            ));
        }
        if let Some(ref_eng) = reference {
            if !ref_eng.mode().is_cubeful() {
                return Err(SearchError::IncompatibleModel(
                    "cubeful play_batch_vr requires a cubeful reference engine".to_string(),
                ));
            }
        }
    } else if let Some(ref_eng) = reference {
        if ref_eng.mode().is_cubeful()
            || ref_eng.mode() == crate::expectimax::types::EngineMode::Prob
        {
            return Err(SearchError::IncompatibleModel(
                "cubeless play_batch_vr requires an equity or prob5 reference engine".to_string(),
            ));
        }
    }

    let n_pairs = pair_seeds.len();
    if n_pairs == 0 {
        return Ok(Vec::new());
    }

    let req_threads = if cfg.threads == 0 {
        default_all_core_threads().max(1)
    } else {
        cfg.threads
    };
    let n_workers = req_threads.min(n_pairs).max(1);

    if n_workers == 1 {
        let mut sc1 = side1.new_scratch();
        let mut sc2 = side2.new_scratch();
        let mut sc_ref = reference
            .map(Engine::new_scratch)
            .unwrap_or_else(|| side1.new_scratch());
        let mut out = Vec::with_capacity(n_pairs);
        for (idx, &seed) in pair_seeds.iter().enumerate() {
            if cancel.is_some_and(CancelToken::is_cancelled) {
                return Err(SearchError::Cancelled);
            }
            out.push(play_one_pair(
                side1,
                side2,
                reference,
                idx,
                seed,
                cfg,
                &mut sc1,
                &mut sc2,
                &mut sc_ref,
            )?);
        }
        return Ok(out);
    }

    let pool = get_or_build_vr_pool(n_workers)?;
    let next_idx = AtomicUsize::new(0);

    type WorkerBatch = Vec<(usize, VrPairResult)>;
    let batches: Result<Vec<WorkerBatch>, SearchError> = pool.install(|| {
        (0..n_workers)
            .into_par_iter()
            .map(|_| {
                let mut sc1 = side1.new_scratch();
                let mut sc2 = side2.new_scratch();
                let mut sc_ref = reference
                    .map(Engine::new_scratch)
                    .unwrap_or_else(|| side1.new_scratch());
                let mut local = Vec::with_capacity((n_pairs / n_workers) + 4);
                loop {
                    if cancel.is_some_and(CancelToken::is_cancelled) {
                        return Err(SearchError::Cancelled);
                    }
                    let idx = next_idx.fetch_add(1, Ordering::Relaxed);
                    if idx >= n_pairs {
                        break;
                    }
                    let pair = play_one_pair(
                        side1,
                        side2,
                        reference,
                        idx,
                        pair_seeds[idx],
                        cfg,
                        &mut sc1,
                        &mut sc2,
                        &mut sc_ref,
                    )?;
                    local.push((idx, pair));
                }
                Ok(local)
            })
            .collect()
    });

    // Scatter in ascending pair index order for strict 0-ULP determinism.
    let mut ordered: Vec<Option<VrPairResult>> = vec![None; n_pairs];
    for batch in batches? {
        for (idx, pair) in batch {
            ordered[idx] = Some(pair);
        }
    }
    Ok(ordered.into_iter().map(|p| p.unwrap()).collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::expectimax::types::{EngineMode, SearchConfig};
    use puretd_nn::{Activation, Model, OutputMode};

    fn make_synthetic_model(
        encoder: &str,
        in_dim: usize,
        out_mode: OutputMode,
        out_dim: usize,
        seed: u64,
    ) -> Arc<Model> {
        let mut s = seed;
        let mut next_f32 = || -> f32 {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * 0.25
        };
        let hidden = vec![32usize, 32usize];
        let dims = [in_dim, 32, 32, out_dim];
        let mut weights = Vec::new();
        let mut biases = Vec::new();
        for pair in dims.windows(2) {
            weights.push((0..pair[1] * pair[0]).map(|_| next_f32()).collect());
            biases.push((0..pair[1]).map(|_| next_f32()).collect());
        }
        Arc::new(
            Model::from_parts(
                encoder,
                in_dim,
                Activation::Relu,
                out_mode,
                hidden,
                &weights,
                &biases,
            )
            .unwrap(),
        )
    }

    fn make_engine(model: Arc<Model>, mode: EngineMode) -> Engine {
        let mut cfg = SearchConfig::default_for_mode(mode);
        cfg.threads = 1;
        cfg.cache_mb = 4;
        Engine::from_model_with_config(model, mode, cfg).unwrap()
    }

    #[test]
    fn mt19937_matches_cpython_random_vectors() {
        // Verify exact CPython random.Random(0), random.Random(42), and 64-bit seed streams.
        let mut r0 = PyMt19937::new(0);
        // CPython: [random.Random(0).getrandbits(32) for _ in range(5)]
        let u32s: Vec<u32> = (0..5).map(|_| r0.next_u32()).collect();
        assert_eq!(
            u32s,
            vec![3626764237, 1654615998, 3255389356, 3823568514, 1806341205]
        );

        let mut r42 = PyMt19937::new(42);
        // CPython: [random.Random(42).randint(1, 6) for _ in range(10)]
        let rolls: Vec<i32> = (0..10).map(|_| r42.randint(1, 6)).collect();
        assert_eq!(rolls, vec![6, 1, 1, 6, 3, 2, 2, 2, 6, 1]);

        // 64-bit seed (> 2^32, exercises klen == 2 in init_by_array).
        // CPython: [random.Random(0x123456789abcdef0).randint(1, 6) for _ in range(10)]
        let mut r64 = PyMt19937::new(0x1234_5678_9abc_def0);
        let rolls64: Vec<i32> = (0..10).map(|_| r64.randint(1, 6)).collect();
        assert_eq!(rolls64, vec![5, 4, 4, 3, 3, 4, 1, 2, 2, 6]);
    }

    #[test]
    fn play_batch_vr_cubeless_0ply_and_1ply_determinism() {
        let m1 = make_synthetic_model("perspective196", 196, OutputMode::Prob5, 5, 101);
        let m2 = make_synthetic_model("perspective196", 196, OutputMode::Prob5, 5, 202);
        let e1 = make_engine(m1, EngineMode::Prob5);
        let e2 = make_engine(m2, EngineMode::Prob5);

        let seeds: Vec<u64> = (0..8).map(|i| 10_000 + i * 7919).collect();

        // 0-ply single-pass: 1-thread vs 4-thread must be 0-ULP bit-identical!
        let cfg_1t = VrBatchConfig {
            cubeful: false,
            jacoby: true,
            plies_side1: 0,
            plies_side2: 0,
            every: 1,
            single_pass: true,
            threads: 1,
            cube_cap: None,
            pair_start: 0,
        };
        let cfg_4t = VrBatchConfig {
            threads: 4,
            ..cfg_1t
        };

        let res_1t = play_batch_vr(&e1, &e2, Some(&e1), &seeds, &cfg_1t, None).unwrap();
        let res_4t = play_batch_vr(&e1, &e2, Some(&e1), &seeds, &cfg_4t, None).unwrap();
        assert_eq!(res_1t.len(), seeds.len());
        for (i, (a, b)) in res_1t.iter().zip(res_4t.iter()).enumerate() {
            for leg in 0..2 {
                assert_eq!(
                    a.raw[leg].to_bits(),
                    b.raw[leg].to_bits(),
                    "pair {i} leg {leg} raw"
                );
                assert_eq!(
                    a.luck[leg].to_bits(),
                    b.luck[leg].to_bits(),
                    "pair {i} leg {leg} luck"
                );
                assert_eq!(a.turns[leg], b.turns[leg]);
                assert_eq!(a.corrected[leg], b.corrected[leg]);
                assert_eq!(a.cube_value[leg], 1);
                assert!(!a.ended_by_drop[leg]);
                assert!(a.turns[leg] >= 1);
                assert_eq!(a.corrected[leg], a.turns[leg] - 1);
            }
            assert_eq!(a.seconds[0], 0.0);
            assert_eq!(a.cpu_seconds[0], 0.0);
            assert!(a.seconds[1] > 0.0);
            assert!(a.cpu_seconds[1] > 0.0);
        }

        // Dual-pass must match single-pass bit-for-bit on raw & luck and have positive col-0 timings.
        let cfg_dual = VrBatchConfig {
            single_pass: false,
            threads: 2,
            ..cfg_1t
        };
        let res_dual = play_batch_vr(&e1, &e2, Some(&e1), &seeds[..4], &cfg_dual, None).unwrap();
        for (a, d) in res_1t[..4].iter().zip(res_dual.iter()) {
            for leg in 0..2 {
                assert_eq!(a.raw[leg].to_bits(), d.raw[leg].to_bits());
                assert_eq!(a.luck[leg].to_bits(), d.luck[leg].to_bits());
            }
            assert!(d.seconds[0] > 0.0 && d.seconds[1] > 0.0);
            assert!(d.cpu_seconds[0] > 0.0 && d.cpu_seconds[1] > 0.0);
        }

        // 1-ply vs 0-ply 1t == 2t determinism.
        let cfg_1ply_1t = VrBatchConfig {
            plies_side1: 1,
            plies_side2: 0,
            threads: 1,
            ..cfg_1t
        };
        let cfg_1ply_2t = VrBatchConfig {
            threads: 2,
            ..cfg_1ply_1t
        };
        let p1_a = play_batch_vr(&e1, &e2, Some(&e1), &seeds[..3], &cfg_1ply_1t, None).unwrap();
        let p1_b = play_batch_vr(&e1, &e2, Some(&e1), &seeds[..3], &cfg_1ply_2t, None).unwrap();
        for (a, b) in p1_a.iter().zip(p1_b.iter()) {
            for leg in 0..2 {
                assert_eq!(a.raw[leg].to_bits(), b.raw[leg].to_bits());
                assert_eq!(a.luck[leg].to_bits(), b.luck[leg].to_bits());
            }
        }
    }

    #[test]
    fn play_batch_vr_cubeful_determinism_and_mirror_symmetry() {
        let m1 = make_synthetic_model("cubeful_perspective196", 200, OutputMode::Equity, 1, 303);
        let m2 = make_synthetic_model("cubeful_perspective196", 200, OutputMode::Equity, 1, 404);
        let e1 = make_engine(m1, EngineMode::Cubeful);
        let e2 = make_engine(m2, EngineMode::Cubeful);

        let seeds: Vec<u64> = (0..8).map(|i| 55_555 + i * 104729).collect();
        // Untrained random cubeful weights can redouble repeatedly on every turn, so cap at 64.
        let cfg_1t = VrBatchConfig {
            cubeful: true,
            jacoby: true,
            plies_side1: 0,
            plies_side2: 0,
            every: 1,
            single_pass: true,
            threads: 1,
            cube_cap: Some(64),
            pair_start: 0,
        };
        let cfg_4t = VrBatchConfig {
            threads: 4,
            ..cfg_1t
        };

        let r1 = play_batch_vr(&e1, &e2, Some(&e1), &seeds, &cfg_1t, None).unwrap();
        let r4 = play_batch_vr(&e1, &e2, Some(&e1), &seeds, &cfg_4t, None).unwrap();
        for (a, b) in r1.iter().zip(r4.iter()) {
            for leg in 0..2 {
                assert_eq!(a.raw[leg].to_bits(), b.raw[leg].to_bits());
                assert_eq!(a.luck[leg].to_bits(), b.luck[leg].to_bits());
                assert_eq!(a.cube_value[leg], b.cube_value[leg]);
                assert_eq!(a.ended_by_drop[leg], b.ended_by_drop[leg]);
                assert!(a.cube_value[leg] <= 64);
                assert!(
                    a.cube_value[leg].is_positive() && (a.cube_value[leg] as u32).is_power_of_two()
                );
            }
        }

        // Mirror self-play invariant: when side1 == side2 with identical plies, leg 0 and leg 1
        // play the EXACT same game with opposite signs, so raw[0] + raw[1] == 0 and luck[0] + luck[1] == 0!
        let mirror = play_batch_vr(&e1, &e1, Some(&e1), &seeds[..4], &cfg_1t, None).unwrap();
        for p in &mirror {
            assert_eq!(p.raw[0], -p.raw[1]);
            assert_eq!(p.luck[0], -p.luck[1]);
            assert_eq!(p.turns[0], p.turns[1]);
            assert_eq!(p.corrected[0], p.corrected[1]);
            assert_eq!(p.cube_value[0], p.cube_value[1]);
            assert_eq!(p.ended_by_drop[0], p.ended_by_drop[1]);
        }

        // Prob5Jan cubeful (uncapped) with Cubeful reference also works and stays 0-ULP deterministic.
        let mp1 = make_synthetic_model("perspective196", 196, OutputMode::Prob5, 5, 505);
        let ej1 = make_engine(mp1, EngineMode::Prob5Jan);
        let cfg_jan_1t = VrBatchConfig {
            cube_cap: Some(64),
            threads: 1,
            ..cfg_1t
        };
        let cfg_jan_2t = VrBatchConfig {
            threads: 2,
            ..cfg_jan_1t
        };
        let j1 = play_batch_vr(&ej1, &ej1, Some(&e1), &seeds[..4], &cfg_jan_1t, None).unwrap();
        let j2 = play_batch_vr(&ej1, &ej1, Some(&e1), &seeds[..4], &cfg_jan_2t, None).unwrap();
        for (a, b) in j1.iter().zip(j2.iter()) {
            for leg in 0..2 {
                assert_eq!(a.raw[leg].to_bits(), b.raw[leg].to_bits());
                assert_eq!(a.luck[leg].to_bits(), b.luck[leg].to_bits());
            }
            assert_eq!(a.raw[0], -a.raw[1]);
            assert_eq!(a.luck[0], -a.luck[1]);
        }
    }

    #[test]
    fn luck_correction_exact_zero_expectation_over_21_rolls() {
        // For any fixed position, E_R[q[R] - E[q]] == 0 to floating-point precision (~1e-15).
        let m = make_synthetic_model("perspective196", 196, OutputMode::Prob5, 5, 707);
        let e = make_engine(m, EngineMode::Prob5);
        let mut sc = e.new_scratch();
        let board = BoardState::initial();
        let q = e.dice_values(&board, None, &mut sc).unwrap();
        let mut mean = 0.0f64;
        for k in 0..21 {
            mean += DICE_WEIGHTS[k] * q[k];
        }
        let mut exp_corr = 0.0f64;
        for k in 0..21 {
            exp_corr += DICE_WEIGHTS[k] * (q[k] - mean);
        }
        assert!(exp_corr.abs() < 1e-14, "expected 0, got {exp_corr}");
    }

    #[test]
    fn value_batch_matches_single_value_0ulp_all_modes() {
        let mut boards = vec![BoardState::initial()];
        let mut rng = PyMt19937::new(999);
        let mut cur = BoardState::initial();
        let mut plays = [puretd_sys::Play::default(); puretd_sys::MAX_PLAYS];
        for _ in 0..12 {
            let d1 = rng.randint(1, 6);
            let d2 = rng.randint(1, 6);
            let n = cur.legal_plays(d1, d2, &mut plays);
            if n > 0 {
                cur = plays[0].resulting_state;
                boards.push(cur);
            } else {
                cur.switch_turn();
            }
        }
        // Append a terminal board too.
        let mut term = BoardState::default();
        term.off[0] = 15;
        term.points[6] = -15;
        term.turn = 1;
        boards.push(term);

        // 1. Prob5
        let m_p5 = make_synthetic_model("perspective196", 196, OutputMode::Prob5, 5, 11);
        let e_p5 = make_engine(Arc::clone(&m_p5), EngineMode::Prob5);
        let mut sc = e_p5.new_scratch();
        let batch = e_p5.value_batch(&boards, None, false, &mut sc).unwrap();
        for (i, b) in boards.iter().enumerate() {
            let single = e_p5.value(b, None, false, &mut sc).unwrap() as f32;
            assert_eq!(
                batch[i].to_bits(),
                single.to_bits(),
                "Prob5 mismatch at {i}"
            );
        }

        // 2. Prob5Jan (with non-centered cube so turns alternate Mine/Theirs!)
        let e_jan = make_engine(m_p5, EngineMode::Prob5Jan);
        let mut sc_jan = e_jan.new_scratch();
        let cube = CubeState::new(CubeOwner::White, 2, true);
        let batch_jan = e_jan
            .value_batch(&boards, Some(cube), false, &mut sc_jan)
            .unwrap();
        for (i, b) in boards.iter().enumerate() {
            let single = e_jan.value(b, Some(cube), false, &mut sc_jan).unwrap() as f32;
            assert_eq!(
                batch_jan[i].to_bits(),
                single.to_bits(),
                "Prob5Jan mismatch at {i}"
            );
        }

        // 3. Cubeful (mixed turns with White-owned cube + is_cube_action = true)
        let m_cf = make_synthetic_model("cubeful_perspective196", 200, OutputMode::Equity, 1, 22);
        let e_cf = make_engine(m_cf, EngineMode::Cubeful);
        let mut sc_cf = e_cf.new_scratch();
        let batch_cf = e_cf
            .value_batch(&boards, Some(cube), true, &mut sc_cf)
            .unwrap();
        for (i, b) in boards.iter().enumerate() {
            let single = e_cf.value(b, Some(cube), true, &mut sc_cf).unwrap() as f32;
            assert_eq!(
                batch_cf[i].to_bits(),
                single.to_bits(),
                "Cubeful mismatch at {i}"
            );
        }
    }
}
