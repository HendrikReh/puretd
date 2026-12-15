//! Phase 3 2-Ply Expectimax Parity, Bearoff Recurrence & Bit-Exact Invariant Gate.
//!
//! Validates:
//! 1. Native `c_engine/libbg_nply.so` 2-ply parity (`libc::dlopen` behind a `Mutex`):
//!    - Cubeless money, DMP, and `prob5` vs `bgn_value_2ply_generic` (`k in {1, 3, 8}`, 200+ pos each).
//!    - Cubeful money vs `bgn_value_2ply_cubeful` (`k in {1, 3, 8}`, centered/owned, Jacoby on/off).
//! 2. Full-width (`MoveFilter::ALL`) 2-ply parity against an independent un-cached 2-ply reference
//!    plus 2-ply cube `offer_double` / `respond_to_double` consistency (`W(pos, {c, after_take}, 2)`).
//! 3. Money Janowski dead-cube mode (`x = 0`, folds off, `CubeLevels::None`, `jacoby = false`,
//!    bearoff off, matched `board_sanity`) vs `prob5` equity at `d = 2` (120+ positions, tol <= 1e-5).
//! 4. Two-sided bearoff table recurrence (`exact`, `bearoff_leaves_only = true`, `d = 1, 2`):
//!    reproduces BOTH cubeless `P(win)` (`ts_win_prob`) AND cubeful `V` (`race_equity(..., fold=true)`)
//!    within `1e-5`.
//! 5. Bit-exact & backgammon invariants at `d = 2`:
//!    - 0-ULP cache transparency (`32 MB` ON == `0 MB` OFF across all 5 modes).
//!    - 0-ULP thread transparency (`1` thread == `10` threads across all 5 modes).
//!    - Board + turn + cube_owner symmetry preserves mover's-view equity across all 5 modes.
//!    - Cube monotonicity (`MINE >= CENTERED >= THEIRS`) on `jacoby = false`, `exact`, Janowski & bearoff.
//!    - Streaming iterative deepening (`on_depth` on calling thread) & pre/mid-search cancellation.

use std::ffi::{c_char, c_float, c_int, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use puretd_nn::CubePerspective;
use puretd_search::{
    AnalysisPreset, BearoffLookup, BearoffScratch, BearoffStore, BearoffTier, CancelToken,
    CubeLevels, CubeOwner, CubeState, Engine, EngineMode, MoveFilter, SearchConfig, SearchError,
    DICE_PAIRS, DICE_WEIGHTS,
};
use puretd_sys::{encode_state, get_legal_plays, BoardState, Play, MAX_PLAYS, NUM_FEATURES_196};
use serde::Deserialize;

const TOL_2PLY: f64 = 1e-4;
const TOL_JAN_DEAD: f64 = 1e-5;
const TOL_BEAROFF_REC: f64 = 1e-5;

const FLIP_EQUITY: c_int = 0;
const FLIP_PROB: c_int = 1;
const TERM_GAMMON: c_int = 0;
const TERM_WIN: c_int = 1;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("rust/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn export_path(name: &str) -> PathBuf {
    repo_root().join("local-exports").join(name)
}

fn bench_path(name: &str) -> PathBuf {
    repo_root()
        .join("experiments")
        .join("benchmarks")
        .join(name)
}

// ── Native `libbg_nply.so` dlopen wrapper (global state guarded by Mutex) ──

type FnBgnLoad = unsafe extern "C" fn(*const c_char) -> c_int;
type FnBgnUnload = unsafe extern "C" fn();
type FnBgnValue2PlyGeneric =
    unsafe extern "C" fn(*const BoardState, c_int, c_int, c_int) -> c_float;
type FnBgnValue2PlyCubeful = unsafe extern "C" fn(
    *const BoardState,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
    c_int,
) -> c_float;

struct BgNplyLib {
    _handle: *mut c_void,
    bgn_load: FnBgnLoad,
    _bgn_unload: FnBgnUnload,
    bgn_value_2ply_generic: FnBgnValue2PlyGeneric,
    bgn_value_2ply_cubeful: FnBgnValue2PlyCubeful,
    loaded_model: String,
}

// SAFETY: `BgNplyLib` is only ever accessed while holding the global `Mutex`.
unsafe impl Send for BgNplyLib {}

impl BgNplyLib {
    fn open() -> Self {
        let so_path = repo_root().join("c_engine").join("libbg_nply.so");
        assert!(
            so_path.exists(),
            "native libbg_nply.so not found at {}; build with c_engine/build_nply.sh",
            so_path.display()
        );
        let cpath = CString::new(so_path.to_str().expect("utf-8 path")).expect("CString");
        // SAFETY: dlopen/dlsym on our built shared library with verified C signatures.
        unsafe {
            let handle = libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL);
            assert!(!handle.is_null(), "dlopen({}) failed", so_path.display());
            let sym = |name: &str| -> *mut c_void {
                let cname = CString::new(name).unwrap();
                let ptr = libc::dlsym(handle, cname.as_ptr());
                assert!(!ptr.is_null(), "dlsym({name}) failed");
                ptr
            };
            Self {
                _handle: handle,
                bgn_load: std::mem::transmute::<*mut c_void, FnBgnLoad>(sym("bgn_load")),
                _bgn_unload: std::mem::transmute::<*mut c_void, FnBgnUnload>(sym("bgn_unload")),
                bgn_value_2ply_generic: std::mem::transmute::<*mut c_void, FnBgnValue2PlyGeneric>(
                    sym("bgn_value_2ply_generic"),
                ),
                bgn_value_2ply_cubeful: std::mem::transmute::<*mut c_void, FnBgnValue2PlyCubeful>(
                    sym("bgn_value_2ply_cubeful"),
                ),
                loaded_model: String::new(),
            }
        }
    }

    fn ensure_model(&mut self, bin_path: &Path) {
        let s = bin_path.to_str().expect("utf-8 model path");
        if self.loaded_model == s {
            return;
        }
        let cpath = CString::new(s).expect("CString");
        // SAFETY: C API call serialized by Mutex.
        let rc = unsafe { (self.bgn_load)(cpath.as_ptr()) };
        assert_eq!(rc, 0, "bgn_load({s}) failed with rc={rc}");
        self.loaded_model = s.to_string();
    }

    fn value_2ply_generic(
        &self,
        board: &BoardState,
        k: i32,
        flip_mode: c_int,
        term_mode: c_int,
    ) -> f64 {
        // SAFETY: valid BoardState pointer, serialized by Mutex.
        unsafe {
            (self.bgn_value_2ply_generic)(board as *const BoardState, k, flip_mode, term_mode)
                as f64
        }
    }

    fn value_2ply_cubeful(&self, board: &BoardState, cube: CubeState, k: i32) -> f64 {
        let player = board.turn;
        let opp = 1 - player;
        let gammons = i32::from(cube.gammons_count());
        let succ_persp = cube.persp_for(opp) as c_int;
        let succ_cube_action = i32::from(cube.can_offer(opp));
        let nd_persp = cube.persp_for(player) as c_int;
        let nd_cube_action = i32::from(cube.can_offer(player));
        let at_applicable = i32::from(cube.can_offer(opp));
        let (at_persp, at_cube_action, at_gammons) = if cube.can_offer(opp) {
            let at_ms = cube.after_take(opp);
            (
                at_ms.persp_for(player) as c_int,
                i32::from(at_ms.can_offer(player)),
                i32::from(at_ms.gammons_count()),
            )
        } else {
            (0, 0, 0)
        };
        // SAFETY: valid BoardState pointer, serialized by Mutex.
        unsafe {
            (self.bgn_value_2ply_cubeful)(
                board as *const BoardState,
                k,
                succ_persp,
                succ_cube_action,
                gammons,
                nd_persp,
                nd_cube_action,
                gammons,
                at_applicable,
                at_persp,
                at_cube_action,
                at_gammons,
            ) as f64
        }
    }
}

fn bg_nply() -> &'static Mutex<BgNplyLib> {
    static LIB: OnceLock<Mutex<BgNplyLib>> = OnceLock::new();
    LIB.get_or_init(|| Mutex::new(BgNplyLib::open()))
}

// ── Pool & Bearoff Fixtures ──────────────────────────────────────────

#[derive(Deserialize)]
struct CubelessPoolFile {
    positions: Vec<CubelessPosRaw>,
}

#[derive(Deserialize)]
struct CubelessPosRaw {
    points: [i32; 24],
    bar: [i32; 2],
    off: [i32; 2],
    turn: i32,
    dice: [i32; 2],
}

#[derive(Clone, Copy)]
struct CubelessCase {
    board: BoardState,
    dice: (i32, i32),
}

#[derive(Deserialize)]
struct CubefulPoolFile {
    checker: Vec<CubefulCheckerRaw>,
    cube: Vec<CubefulCubeRaw>,
}

#[derive(Deserialize)]
struct CubefulCheckerRaw {
    points: [i32; 24],
    bar: [i32; 2],
    off: [i32; 2],
    turn: i32,
    cube_value: u32,
    cube_owner: i32,
    dice: [i32; 2],
}

#[derive(Deserialize)]
struct CubefulCubeRaw {
    points: [i32; 24],
    bar: [i32; 2],
    off: [i32; 2],
    turn: i32,
    cube_value: u32,
    cube_owner: i32,
}

#[derive(Clone, Copy)]
struct CubefulCheckerCase {
    board: BoardState,
    cube: CubeState,
    dice: (i32, i32),
}

#[derive(Clone, Copy)]
struct CubefulCubeCase {
    board: BoardState,
    cube: CubeState,
}

fn load_cubeless_pool() -> Vec<CubelessCase> {
    let raw = std::fs::read_to_string(bench_path("fixedpool_positions.json"))
        .expect("read fixedpool_positions.json");
    let parsed: CubelessPoolFile = serde_json::from_str(&raw).expect("parse cubeless pool");
    parsed
        .positions
        .into_iter()
        .map(|p| CubelessCase {
            board: BoardState {
                points: p.points,
                bar: p.bar,
                off: p.off,
                turn: p.turn,
            },
            dice: (p.dice[0], p.dice[1]),
        })
        .collect()
}

fn load_cubeful_pool() -> (Vec<CubefulCheckerCase>, Vec<CubefulCubeCase>) {
    let raw = std::fs::read_to_string(bench_path("fixedpool_cubeful_positions.json"))
        .expect("read fixedpool_cubeful_positions.json");
    let parsed: CubefulPoolFile = serde_json::from_str(&raw).expect("parse cubeful pool");
    let checker = parsed
        .checker
        .into_iter()
        .map(|p| CubefulCheckerCase {
            board: BoardState {
                points: p.points,
                bar: p.bar,
                off: p.off,
                turn: p.turn,
            },
            cube: CubeState::new(
                CubeOwner::from_c(p.cube_owner).unwrap(),
                p.cube_value.max(1),
                true,
            ),
            dice: (p.dice[0], p.dice[1]),
        })
        .collect();
    let cube = parsed
        .cube
        .into_iter()
        .map(|p| CubefulCubeCase {
            board: BoardState {
                points: p.points,
                bar: p.bar,
                off: p.off,
                turn: p.turn,
            },
            cube: CubeState::new(
                CubeOwner::from_c(p.cube_owner).unwrap(),
                p.cube_value.max(1),
                true,
            ),
        })
        .collect();
    (checker, cube)
}

#[derive(Deserialize)]
struct GnubgTsFile {
    cases: Vec<GnubgTsCase>,
}

#[derive(Deserialize)]
struct GnubgTsCase {
    points: [i32; 24],
    off: [i32; 2],
    turn: i32,
    cube_value: u32,
    cube_owner: i32,
}

fn load_ts_bearoff_cases() -> Vec<(BoardState, CubeState)> {
    let raw = std::fs::read_to_string(repo_root().join("tests").join("bearoff_gnubg_ts.json"))
        .expect("read bearoff_gnubg_ts.json");
    let parsed: GnubgTsFile = serde_json::from_str(&raw).expect("parse bearoff_gnubg_ts.json");
    parsed
        .cases
        .into_iter()
        .map(|c| {
            (
                BoardState {
                    points: c.points,
                    bar: [0, 0],
                    off: c.off,
                    turn: c.turn,
                },
                CubeState::new(
                    CubeOwner::from_c(c.cube_owner).unwrap(),
                    c.cube_value.max(1),
                    true,
                ),
            )
        })
        .collect()
}

/// Mirror a board by swapping WHITE <-> BLACK and reversing point indices `0..24`.
fn mirror_board(b: &BoardState) -> BoardState {
    let mut points = [0i32; 24];
    for i in 0..24 {
        points[i] = -b.points[23 - i];
    }
    BoardState {
        points,
        bar: [b.bar[1], b.bar[0]],
        off: [b.off[1], b.off[0]],
        turn: 1 - b.turn,
    }
}

/// Mirror cube ownership (`White <-> Black`, `Centered -> Centered`).
fn mirror_cube(c: CubeState) -> CubeState {
    let owner = match c.owner {
        CubeOwner::Centered => CubeOwner::Centered,
        CubeOwner::White => CubeOwner::Black,
        CubeOwner::Black => CubeOwner::White,
    };
    CubeState::new(owner, c.value, c.jacoby)
}

/// Independent un-cached full-width 2-ply reference `W(board, cube, 2)` built directly
/// from `get_legal_plays` + `engine.eval_pre_cube(child, cube, 1)`.
fn independent_full_width_w2(engine: &Engine, board: &BoardState, cube: Option<CubeState>) -> f64 {
    let mut plays = vec![Play::default(); MAX_PLAYS];
    let mut scratch = engine.new_scratch();
    let gc = cube.is_none_or(|c| c.gammons_count());
    let mode = engine.mode();
    let mut total = 0.0f64;

    for (r, &(d1, d2)) in DICE_PAIRS.iter().enumerate() {
        let n = get_legal_plays(board, d1, d2, &mut plays);
        let roll_val = if n == 0 {
            let pass = board.switched_turn();
            let opp_v = engine.eval_pre_cube(&pass, cube, 1, &mut scratch).unwrap();
            if mode == EngineMode::Prob {
                1.0 - opp_v
            } else {
                -opp_v
            }
        } else {
            let mut best = f64::NEG_INFINITY;
            for play in &plays[..n] {
                let rs = play.resulting_state;
                let v = if rs.is_game_over() {
                    let gr = rs.game_result();
                    match mode {
                        EngineMode::Prob => 1.0,
                        EngineMode::Equity | EngineMode::Prob5 => gr as f64,
                        EngineMode::Cubeful | EngineMode::Prob5Jan => {
                            if gc {
                                gr as f64
                            } else {
                                1.0
                            }
                        }
                    }
                } else {
                    let opp_v = engine.eval_pre_cube(&rs, cube, 1, &mut scratch).unwrap();
                    if mode == EngineMode::Prob {
                        1.0 - opp_v
                    } else {
                        -opp_v
                    }
                };
                if v > best {
                    best = v;
                }
            }
            best
        };
        total += DICE_WEIGHTS[r] * roll_val;
    }
    total
}

// ── Test 1: Native `bg_nply.c` 2-ply parity (Cubeless Money, DMP, Prob5) ──

#[test]
fn bgn_2ply_generic_parity_cubeless_dmp_prob5() {
    let pool = load_cubeless_pool();
    let sample: Vec<&CubelessCase> = pool.iter().take(210).collect();

    let suites = [
        (
            "cubeless_money",
            "cubeless_money_512_512_256_256.bin",
            FLIP_EQUITY,
            TERM_GAMMON,
        ),
        ("dmp", "dmp_512_512_256_256.bin", FLIP_PROB, TERM_WIN),
        (
            "prob5",
            "cubeless_prob5_512_512_256_256.bin",
            FLIP_EQUITY,
            TERM_GAMMON,
        ),
    ];

    for (label, file, flip_mode, term_mode) in suites {
        let model_path = export_path(file);
        let mut base_engine = Engine::open(&model_path).expect("open model");

        for k in [1u8, 3u8, 8u8] {
            let mut cfg = *base_engine.config();
            cfg.level1_filter = MoveFilter::top_k(k);
            base_engine.set_config(cfg).unwrap();
            let mut scratch = base_engine.new_scratch();

            // Compute C reference under Mutex, then Rust in parallel on 10 P-cores.
            let c_vals: Vec<f64> = {
                let mut lib = bg_nply().lock().unwrap();
                lib.ensure_model(&model_path);
                sample
                    .iter()
                    .map(|c| lib.value_2ply_generic(&c.board, k as i32, flip_mode, term_mode))
                    .collect()
            };

            let mut max_diff = 0.0f64;
            let mut max_idx = 0usize;
            for (idx, (case, &c_val)) in sample.iter().zip(c_vals.iter()).enumerate() {
                let rs_val = base_engine
                    .eval_post_cube(&case.board, None, 2, &mut scratch)
                    .expect("rust 2-ply");
                let diff = (rs_val - c_val).abs();
                if diff > max_diff {
                    max_diff = diff;
                    max_idx = idx;
                }
                assert!(
                    diff <= TOL_2PLY,
                    "{label} k={k} pos={idx}: rust={rs_val:.7} c={c_val:.7} diff={diff:.7} > {TOL_2PLY}"
                );
            }
            eprintln!(
                "[parity] {label:14} k={k}: n={} max_diff={max_diff:.2e} (at pos {max_idx}) PASS",
                sample.len()
            );
        }
    }
}

// ── Test 2: Native `bg_nply.c` 2-ply parity (Cubeful Money, Jacoby on & off) ──

#[test]
fn bgn_2ply_cubeful_parity_jacoby_on_and_off() {
    let (_checker_pool, cube_pool) = load_cubeful_pool();
    // Build 220 cases: 160 from cube pool (Jacoby=true, centered+owned) + 60 synthesized Jacoby=false.
    let mut cases: Vec<(BoardState, CubeState)> = cube_pool
        .iter()
        .take(160)
        .map(|c| (c.board, c.cube))
        .collect();
    for c in cube_pool.iter().take(60) {
        cases.push((c.board, CubeState::new(c.cube.owner, c.cube.value, false)));
    }
    // Also ensure all 3 perspectives (Centered, Mine, Theirs) with Jacoby on & off are covered.
    for (i, c) in cube_pool.iter().skip(160).take(12).enumerate() {
        let owner = match i % 3 {
            0 => CubeOwner::Centered,
            1 => CubeOwner::White,
            _ => CubeOwner::Black,
        };
        let jacoby = (i / 3) % 2 == 0;
        cases.push((c.board, CubeState::new(owner, 2, jacoby)));
    }

    let model_path = export_path("cubeful_money_512_512_256_256.bin");
    let mut engine = Engine::open(&model_path).expect("open cubeful model");

    for k in [1u8, 3u8, 8u8] {
        let mut cfg = *engine.config();
        cfg.level1_filter = MoveFilter::top_k(k);
        cfg.parity_internal_fold = true;
        engine.set_config(cfg).unwrap();
        let mut scratch = engine.new_scratch();

        let c_vals: Vec<f64> = {
            let mut lib = bg_nply().lock().unwrap();
            lib.ensure_model(&model_path);
            cases
                .iter()
                .map(|&(b, c)| lib.value_2ply_cubeful(&b, c, k as i32))
                .collect()
        };

        let mut max_diff = 0.0f64;
        let mut max_idx = 0usize;
        for (idx, (&(b, c), &c_val)) in cases.iter().zip(c_vals.iter()).enumerate() {
            let rs_val = engine
                .eval_post_cube(&b, Some(c), 2, &mut scratch)
                .expect("rust cubeful 2-ply");
            let diff = (rs_val - c_val).abs();
            if diff > max_diff {
                max_diff = diff;
                max_idx = idx;
            }
            assert!(
                diff <= TOL_2PLY,
                "cubeful k={k} pos={idx} owner={:?} jacoby={}: rust={rs_val:.7} c={c_val:.7} diff={diff:.7} > {TOL_2PLY}",
                c.owner,
                c.jacoby
            );
        }
        eprintln!(
            "[parity] cubeful_money  k={k}: n={} max_diff={max_diff:.2e} (at pos {max_idx}) PASS",
            cases.len()
        );
    }
}

// ── Test 3: Full-width (`MoveFilter::ALL`) 2-ply reference & 2-ply cube consistency ──

#[test]
fn full_width_2ply_reference_and_cube_consistency() {
    let cl_pool = load_cubeless_pool();
    let (_cf_checker, cf_cube) = load_cubeful_pool();

    // 1) Cubeless, DMP, Prob5 full-width (`MoveFilter::ALL`) vs independent un-cached 2-ply reference.
    for (label, file) in [
        ("cubeless_money", "cubeless_money_512_512_256_256.bin"),
        ("dmp", "dmp_512_512_256_256.bin"),
        ("prob5", "cubeless_prob5_512_512_256_256.bin"),
    ] {
        let engine = Engine::open(export_path(file)).unwrap();
        let ref_engine = Engine::open(export_path(file))
            .unwrap()
            .with_cache_mb(0)
            .with_threads(1);
        let mut scratch = engine.new_scratch();
        let mut max_diff = 0.0f64;
        for (idx, case) in cl_pool.iter().take(24).enumerate() {
            let fast = engine
                .eval_post_cube(&case.board, None, 2, &mut scratch)
                .unwrap();
            let reference = independent_full_width_w2(&ref_engine, &case.board, None);
            let diff = (fast - reference).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1e-12,
                "{label} k=all pos={idx}: fast={fast} ref={reference} diff={diff}"
            );
        }
        eprintln!("[k=all]  {label:14} n=24 max_diff={max_diff:.2e} PASS");
    }

    // 2) Cubeful & Prob5Jan full-width (`MoveFilter::ALL`) + 2-ply cube offer/respond consistency.
    let cf_engine = Engine::open(export_path("cubeful_money_512_512_256_256.bin")).unwrap();
    let cf_ref = Engine::open(export_path("cubeful_money_512_512_256_256.bin"))
        .unwrap()
        .with_cache_mb(0)
        .with_threads(1);
    let jan_engine =
        Engine::open_janowski(export_path("cubeless_prob5_512_512_256_256.bin")).unwrap();
    let jan_ref = Engine::open_janowski(export_path("cubeless_prob5_512_512_256_256.bin"))
        .unwrap()
        .with_cache_mb(0)
        .with_threads(1);

    for (label, eng, ref_eng) in [
        ("cubeful_money", &cf_engine, &cf_ref),
        ("prob5_jan", &jan_engine, &jan_ref),
    ] {
        let mut scratch = eng.new_scratch();
        let mut max_diff = 0.0f64;
        for (idx, case) in cf_cube.iter().take(24).enumerate() {
            let fast = eng
                .eval_post_cube(&case.board, Some(case.cube), 2, &mut scratch)
                .unwrap();
            let reference = independent_full_width_w2(ref_eng, &case.board, Some(case.cube));
            let diff = (fast - reference).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1e-12,
                "{label} k=all pos={idx}: fast={fast} ref={reference} diff={diff}"
            );

            // Verify 2-ply cube offer_double / respond_to_double consistency against
            // separate W(pos, c, 2) and W(pos, after_take(c), 2).
            if case.cube.can_offer(case.board.turn) {
                let (should_dbl, ce) = eng
                    .offer_double(&case.board, case.cube, 2, &mut scratch)
                    .unwrap();
                let w_nd = eng
                    .eval_post_cube(&case.board, Some(case.cube), 2, &mut scratch)
                    .unwrap();
                let taken = case.cube.after_take(case.board.turn);
                let w_at = eng
                    .eval_post_cube(&case.board, Some(taken), 2, &mut scratch)
                    .unwrap();
                assert_eq!(
                    ce.v_no_double.to_bits(),
                    w_nd.to_bits(),
                    "{label} cube pos={idx} v_no_double 0-ULP mismatch"
                );
                assert_eq!(
                    ce.v_double_take.to_bits(),
                    (2.0 * w_at).to_bits(),
                    "{label} cube pos={idx} v_double_take 0-ULP mismatch"
                );
                assert_eq!(should_dbl, ce.should_double);

                let resp_hint = eng
                    .respond_to_double(&case.board, case.cube, 2, Some(&ce), &mut scratch)
                    .unwrap();
                let resp_fresh = eng
                    .respond_to_double(&case.board, case.cube, 2, None, &mut scratch)
                    .unwrap();
                assert_eq!(resp_hint, ce.should_take);
                assert_eq!(resp_fresh, ce.should_take);
            }
        }
        eprintln!("[k=all]  {label:14} n=24 max_diff={max_diff:.2e} + cube consistency PASS");
    }
}

// ── Test 4: Money Janowski dead-cube mode vs `prob5` equity at `d = 2` ──

#[test]
fn janowski_dead_cube_matches_prob5_at_2ply() {
    let pool = load_cubeless_pool();
    let sample = &pool[..120];
    let p5_path = export_path("cubeless_prob5_512_512_256_256.bin");

    for (label, l1) in [
        ("analysis_2ply_l1", MoveFilter::analysis_2ply_l1()),
        ("top_k_3", MoveFilter::top_k(3)),
    ] {
        let mut p5_cfg = SearchConfig::default_for_mode(EngineMode::Prob5);
        p5_cfg.board_sanity = false;
        p5_cfg.level1_filter = l1;
        let p5 = Engine::open(&p5_path).unwrap().with_config(p5_cfg).unwrap();

        let mut jan_cfg = SearchConfig::default_for_mode(EngineMode::Prob5Jan);
        jan_cfg.board_sanity = false;
        jan_cfg.janowski_x = 0.0;
        jan_cfg.cube_fold = false;
        jan_cfg.fold_0ply = false;
        jan_cfg.cube_levels = CubeLevels::None;
        jan_cfg.level1_filter = l1;
        let jan = Engine::open_janowski(&p5_path)
            .unwrap()
            .with_config(jan_cfg)
            .unwrap();

        let mut s_p5 = p5.new_scratch();
        let mut s_jan = jan.new_scratch();
        let dead_cube = CubeState::centered(false);

        let mut max_diff_w = 0.0f64;
        let mut max_diff_v = 0.0f64;
        for (idx, case) in sample.iter().enumerate() {
            let p5_w = p5.eval_post_cube(&case.board, None, 2, &mut s_p5).unwrap();
            let jan_w = jan
                .eval_post_cube(&case.board, Some(dead_cube), 2, &mut s_jan)
                .unwrap();
            let jan_v = jan
                .eval_pre_cube(&case.board, Some(dead_cube), 2, &mut s_jan)
                .unwrap();
            let dw = (jan_w - p5_w).abs();
            let dv = (jan_v - p5_w).abs();
            max_diff_w = max_diff_w.max(dw);
            max_diff_v = max_diff_v.max(dv);
            assert!(
                dw <= TOL_JAN_DEAD && dv <= TOL_JAN_DEAD,
                "janowski dead-cube ({label}) pos={idx}: p5={p5_w:.7} jan_w={jan_w:.7} jan_v={jan_v:.7}"
            );
        }
        eprintln!(
            "[jan-dead] {label:16} n={} max_diff_w={max_diff_w:.2e} max_diff_v={max_diff_v:.2e} PASS",
            sample.len()
        );
    }
}

// ── Test 5: Two-sided bearoff table recurrence (`d = 1, 2`, leaves-only) ──

#[test]
fn two_sided_bearoff_recurrence_p_and_v_at_1ply_and_2ply() {
    let bo_path = export_path("bg_bearoff_c.bin");
    let bo = Arc::new(BearoffStore::open(&bo_path).expect("open bg_bearoff_c.bin"));
    let all_cases = load_ts_bearoff_cases();

    // Filter to gammon-free TIER_TS positions and take 24 diverse boards (covering all 3 perspectives).
    let ts_cases: Vec<(BoardState, CubeState)> = all_cases
        .into_iter()
        .filter(|(b, _)| !b.is_game_over() && bo.exact_tier(b, false) == BearoffTier::TwoSided)
        .take(24)
        .collect();
    assert!(
        ts_cases.len() >= 20,
        "expected >= 20 TIER_TS cases, got {}",
        ts_cases.len()
    );

    // 1) Cubeless P(win) recurrence via Prob5 + prob5_bearoff + bearoff_leaves_only.
    let mut p5_cfg = SearchConfig::default_for_mode(EngineMode::Prob5);
    p5_cfg.prob5_bearoff = true;
    p5_cfg.bearoff_leaves_only = true;
    p5_cfg.bearoff_hazard = false;
    p5_cfg.level1_filter = MoveFilter::ALL;
    let p5 = Engine::open(export_path("cubeless_prob5_512_512_256_256.bin"))
        .unwrap()
        .with_bearoff(bo.clone())
        .with_config(p5_cfg)
        .unwrap();
    let mut s_p5 = p5.new_scratch();

    let mut max_p_d1 = 0.0f64;
    let mut max_p_d2 = 0.0f64;
    for (idx, (board, _)) in ts_cases.iter().enumerate() {
        let p_ref = bo.ts_win_prob(board).expect("TIER_TS ts_win_prob");
        let w1 = p5.eval_post_cube(board, None, 1, &mut s_p5).unwrap();
        let w2 = p5.eval_post_cube(board, None, 2, &mut s_p5).unwrap();
        let p1 = 0.5 * (w1 + 1.0);
        let p2 = 0.5 * (w2 + 1.0);
        let d1 = (p1 - p_ref).abs();
        let d2 = (p2 - p_ref).abs();
        max_p_d1 = max_p_d1.max(d1);
        max_p_d2 = max_p_d2.max(d2);
        assert!(
            d1 <= TOL_BEAROFF_REC && d2 <= TOL_BEAROFF_REC,
            "TS P(win) pos={idx}: ref={p_ref:.7} d1={p1:.7} (err={d1:.2e}) d2={p2:.7} (err={d2:.2e})"
        );
    }

    // 2) Cubeful V recurrence via Cubeful + bearoff_leaves_only across all 3 cube perspectives!
    let mut cf_cfg = SearchConfig::default_for_mode(EngineMode::Cubeful);
    cf_cfg.bearoff_leaves_only = true;
    cf_cfg.bearoff_hazard = false;
    cf_cfg.level1_filter = MoveFilter::ALL;
    let cf = Engine::open(export_path("cubeful_money_512_512_256_256.bin"))
        .unwrap()
        .with_bearoff(bo.clone())
        .with_config(cf_cfg)
        .unwrap();
    let mut s_cf = cf.new_scratch();
    let mut bo_scratch = BearoffScratch::new();

    let mut max_v_d1 = 0.0f64;
    let mut max_v_d2 = 0.0f64;
    let mut max_w_d2 = 0.0f64;
    for (idx, (board, _)) in ts_cases.iter().enumerate() {
        for owner in [CubeOwner::Centered, CubeOwner::White, CubeOwner::Black] {
            let cube = CubeState::new(owner, 1, true);
            let persp = cube.persp_for(board.turn);
            let v_ref = bo
                .race_equity(board, persp, true, false, &mut bo_scratch)
                .expect("TIER_TS V");
            let w_ref = bo
                .race_equity(board, persp, false, false, &mut bo_scratch)
                .expect("TIER_TS W");
            let v1 = cf.eval_pre_cube(board, Some(cube), 1, &mut s_cf).unwrap();
            let v2 = cf.eval_pre_cube(board, Some(cube), 2, &mut s_cf).unwrap();
            let w2 = cf.eval_post_cube(board, Some(cube), 2, &mut s_cf).unwrap();
            let ev1 = (v1 - v_ref).abs();
            let ev2 = (v2 - v_ref).abs();
            let ew2 = (w2 - w_ref).abs();
            max_v_d1 = max_v_d1.max(ev1);
            max_v_d2 = max_v_d2.max(ev2);
            max_w_d2 = max_w_d2.max(ew2);
            assert!(
                ev1 <= TOL_BEAROFF_REC && ev2 <= TOL_BEAROFF_REC && ew2 <= TOL_BEAROFF_REC,
                "TS V/W pos={idx} persp={persp:?}: v_ref={v_ref:.7} v1={v1:.7} v2={v2:.7} w_ref={w_ref:.7} w2={w2:.7}"
            );
        }
    }
    eprintln!(
        "[bearoff-rec] n={} TS boards: max|ΔP|(d1={max_p_d1:.2e}, d2={max_p_d2:.2e}), max|ΔV|(d1={max_v_d1:.2e}, d2={max_v_d2:.2e}), max|ΔW|(d2={max_w_d2:.2e}) PASS",
        ts_cases.len()
    );
}

// ── Test 6: 0-ULP Cache Transparency & 0-ULP Thread Transparency (All 5 Modes) ──

#[test]
fn bit_exact_0ulp_cache_and_thread_transparency_all_5_modes() {
    let cl_pool = load_cubeless_pool();
    let (cf_checker, cf_cube) = load_cubeful_pool();

    let modes = [
        ("Prob", "dmp_512_512_256_256.bin", false, false),
        ("Equity", "cubeless_money_512_512_256_256.bin", false, false),
        ("Prob5", "cubeless_prob5_512_512_256_256.bin", false, false),
        ("Cubeful", "cubeful_money_512_512_256_256.bin", true, false),
        ("Prob5Jan", "cubeless_prob5_512_512_256_256.bin", true, true),
    ];

    for (label, file, is_cubeful, is_jan) in modes {
        let path = export_path(file);
        let open_eng = || {
            let mut e = if is_jan {
                Engine::open_janowski(&path).unwrap()
            } else {
                Engine::open(&path).unwrap()
            };
            let mut cfg = *e.config();
            cfg.root_filter = MoveFilter::analysis_2ply_root();
            cfg.level1_filter = MoveFilter::analysis_2ply_l1();
            e.set_config(cfg).unwrap();
            e
        };

        let eng_1t_nocache = open_eng().with_threads(1).with_cache_mb(0);
        let eng_1t_cache = open_eng().with_threads(1).with_cache_mb(32);
        let eng_10t_nocache = open_eng().with_threads(10).with_cache_mb(0);
        let eng_10t_cache = open_eng().with_threads(10).with_cache_mb(32);

        let mut s_1nc = eng_1t_nocache.new_scratch();
        let mut s_1c = eng_1t_cache.new_scratch();
        let mut s_10nc = eng_10t_nocache.new_scratch();
        let mut s_10c = eng_10t_cache.new_scratch();

        // Check eval_post_cube(2), eval_pre_cube(2), analyze_moves(2), and analyze_cube(2).
        for idx in 0..8 {
            let (board, dice, cube) = if is_cubeful {
                let c = cf_checker[idx];
                (c.board, c.dice, Some(c.cube))
            } else {
                let c = cl_pool[idx];
                (c.board, c.dice, None)
            };

            let w_1nc = eng_1t_nocache
                .eval_post_cube(&board, cube, 2, &mut s_1nc)
                .unwrap();
            let w_1c = eng_1t_cache
                .eval_post_cube(&board, cube, 2, &mut s_1c)
                .unwrap();
            // Repeat once with warm cache!
            let w_1c_warm = eng_1t_cache
                .eval_post_cube(&board, cube, 2, &mut s_1c)
                .unwrap();
            let w_10nc = eng_10t_nocache
                .eval_post_cube(&board, cube, 2, &mut s_10nc)
                .unwrap();
            let w_10c = eng_10t_cache
                .eval_post_cube(&board, cube, 2, &mut s_10c)
                .unwrap();
            assert_eq!(
                w_1nc.to_bits(),
                w_1c.to_bits(),
                "{label} pos={idx} W 1t cache"
            );
            assert_eq!(
                w_1nc.to_bits(),
                w_1c_warm.to_bits(),
                "{label} pos={idx} W 1t warm cache"
            );
            assert_eq!(
                w_1nc.to_bits(),
                w_10nc.to_bits(),
                "{label} pos={idx} W 10t nocache"
            );
            assert_eq!(
                w_1nc.to_bits(),
                w_10c.to_bits(),
                "{label} pos={idx} W 10t cache"
            );

            let v_1nc = eng_1t_nocache
                .eval_pre_cube(&board, cube, 2, &mut s_1nc)
                .unwrap();
            let v_1c = eng_1t_cache
                .eval_pre_cube(&board, cube, 2, &mut s_1c)
                .unwrap();
            let v_10c = eng_10t_cache
                .eval_pre_cube(&board, cube, 2, &mut s_10c)
                .unwrap();
            assert_eq!(
                v_1nc.to_bits(),
                v_1c.to_bits(),
                "{label} pos={idx} V 1t cache"
            );
            assert_eq!(
                v_1nc.to_bits(),
                v_10c.to_bits(),
                "{label} pos={idx} V 10t cache"
            );

            let m_1nc = eng_1t_nocache
                .analyze_moves(&board, dice, cube, 2, &mut s_1nc)
                .unwrap();
            let m_1c = eng_1t_cache
                .analyze_moves(&board, dice, cube, 2, &mut s_1c)
                .unwrap();
            let m_10nc = eng_10t_nocache
                .analyze_moves(&board, dice, cube, 2, &mut s_10nc)
                .unwrap();
            let m_10c = eng_10t_cache
                .analyze_moves(&board, dice, cube, 2, &mut s_10c)
                .unwrap();
            assert_eq!(m_1nc.len(), m_1c.len());
            assert_eq!(m_1nc.len(), m_10nc.len());
            assert_eq!(m_1nc.len(), m_10c.len());
            for j in 0..m_1nc.len() {
                assert_eq!(m_1nc[j].index, m_1c[j].index);
                assert_eq!(m_1nc[j].index, m_10nc[j].index);
                assert_eq!(m_1nc[j].index, m_10c[j].index);
                assert_eq!(
                    m_1nc[j].score.to_bits(),
                    m_1c[j].score.to_bits(),
                    "{label} pos={idx} move={j} 1t cache"
                );
                assert_eq!(
                    m_1nc[j].score.to_bits(),
                    m_10nc[j].score.to_bits(),
                    "{label} pos={idx} move={j} 10t nocache"
                );
                assert_eq!(
                    m_1nc[j].score.to_bits(),
                    m_10c[j].score.to_bits(),
                    "{label} pos={idx} move={j} 10t cache"
                );
                assert_eq!(
                    m_1nc[j].secondary.to_bits(),
                    m_10c[j].secondary.to_bits(),
                    "{label} pos={idx} move={j} secondary"
                );
            }

            if is_cubeful {
                let cc = cf_cube[idx];
                let c_1nc = eng_1t_nocache
                    .analyze_cube(&cc.board, cc.cube, 2, &mut s_1nc)
                    .unwrap();
                let c_10c = eng_10t_cache
                    .analyze_cube(&cc.board, cc.cube, 2, &mut s_10c)
                    .unwrap();
                assert_eq!(c_1nc.v_no_double.to_bits(), c_10c.v_no_double.to_bits());
                assert_eq!(c_1nc.v_double_take.to_bits(), c_10c.v_double_take.to_bits());
                assert_eq!(c_1nc.decision, c_10c.decision);
            }
        }

        let stats_10 = eng_10t_cache.cache_stats();
        assert!(
            stats_10.hits > 0 && stats_10.stores > 0,
            "{label} expected non-zero cache hits/stores, got {stats_10:?}"
        );
        eprintln!(
            "[0-ULP]  {label:10} 1t==10t & cache_on==cache_off: 0 ULP diff (hits={}, misses={}, stores={}) PASS",
            stats_10.hits, stats_10.misses, stats_10.stores
        );
    }
}

// ── Test 7: Symmetry Invariant at `d = 2` (All 5 Modes) ──────────────

#[test]
fn symmetry_preserves_movers_view_equity_at_2ply_all_5_modes() {
    let cl_pool = load_cubeless_pool();
    let (_cf_checker, cf_cube) = load_cubeful_pool();

    // Sanity check: mirror_board produces identical 196-feature perspective encoding!
    for c in cl_pool.iter().take(10) {
        let mut f1 = [0.0f32; NUM_FEATURES_196];
        let mut f2 = [0.0f32; NUM_FEATURES_196];
        encode_state(&c.board, &mut f1);
        encode_state(&mirror_board(&c.board), &mut f2);
        assert_eq!(f1, f2, "mirror_board must preserve perspective196 encoding");
    }

    let modes = [
        ("Prob", "dmp_512_512_256_256.bin", false, false),
        ("Equity", "cubeless_money_512_512_256_256.bin", false, false),
        ("Prob5", "cubeless_prob5_512_512_256_256.bin", false, false),
        ("Cubeful", "cubeful_money_512_512_256_256.bin", true, false),
        ("Prob5Jan", "cubeless_prob5_512_512_256_256.bin", true, true),
    ];

    for (label, file, is_cubeful, is_jan) in modes {
        let path = export_path(file);
        let mut engine = if is_jan {
            Engine::open_janowski(&path).unwrap()
        } else {
            Engine::open(&path).unwrap()
        };
        // Use exact full-width to avoid tie-order sensitivity on filtered ties.
        let mut cfg = *engine.config();
        cfg.level1_filter = MoveFilter::ALL;
        engine.set_config(cfg).unwrap();
        let mut scratch = engine.new_scratch();

        let mut max_diff = 0.0f64;
        for idx in 0..10 {
            let (board, cube) = if is_cubeful {
                let cc = cf_cube[idx];
                (cc.board, Some(cc.cube))
            } else {
                (cl_pool[idx].board, None)
            };
            let m_board = mirror_board(&board);
            let m_cube = cube.map(mirror_cube);

            let v_orig = engine.eval_pre_cube(&board, cube, 2, &mut scratch).unwrap();
            let v_mir = engine
                .eval_pre_cube(&m_board, m_cube, 2, &mut scratch)
                .unwrap();
            let diff = (v_orig - v_mir).abs();
            max_diff = max_diff.max(diff);
            assert!(
                diff <= 1e-12,
                "{label} symmetry pos={idx}: orig={v_orig} mirrored={v_mir} diff={diff}"
            );
        }
        eprintln!("[symm]   {label:10} n=10 max_diff={max_diff:.2e} PASS");
    }
}

// ── Test 8: Cube Monotonicity (`MINE >= CENTERED >= THEIRS`) at `d = 2` ──

#[test]
fn cube_monotonicity_at_2ply_janowski_and_bearoff() {
    let cl_pool = load_cubeless_pool();
    let p5_path = export_path("cubeless_prob5_512_512_256_256.bin");

    // 1) Prob5Jan with exact full-width search and jacoby = false (monotone Janowski leaves).
    let mut jan_cfg = SearchConfig::default_for_mode(EngineMode::Prob5Jan);
    jan_cfg.level1_filter = MoveFilter::ALL;
    let jan = Engine::open_janowski(&p5_path)
        .unwrap()
        .with_config(jan_cfg)
        .unwrap();
    let mut s_jan = jan.new_scratch();

    for (idx, case) in cl_pool.iter().take(20).enumerate() {
        let turn = case.board.turn;
        let c_mine = CubeState::new(CubeOwner::for_player(turn), 2, false);
        let c_cent = CubeState::new(CubeOwner::Centered, 1, false);
        let c_theirs = CubeState::new(CubeOwner::for_player(1 - turn), 2, false);

        let v_mine = jan
            .eval_pre_cube(&case.board, Some(c_mine), 2, &mut s_jan)
            .unwrap();
        let v_cent = jan
            .eval_pre_cube(&case.board, Some(c_cent), 2, &mut s_jan)
            .unwrap();
        let v_theirs = jan
            .eval_pre_cube(&case.board, Some(c_theirs), 2, &mut s_jan)
            .unwrap();
        assert!(
            v_mine + 1e-12 >= v_cent && v_cent + 1e-12 >= v_theirs,
            "Janowski monotonicity pos={idx}: MINE={v_mine} CENTERED={v_cent} THEIRS={v_theirs}"
        );
    }

    // 2) Two-sided bearoff (exact monotone leaves, bearoff_leaves_only = true, exact 2-ply).
    let bo = Arc::new(BearoffStore::open(export_path("bg_bearoff_c.bin")).unwrap());
    let ts_cases: Vec<BoardState> = load_ts_bearoff_cases()
        .into_iter()
        .map(|(b, _)| b)
        .filter(|b| !b.is_game_over() && bo.exact_tier(b, false) == BearoffTier::TwoSided)
        .take(15)
        .collect();
    let mut cf_cfg = SearchConfig::default_for_mode(EngineMode::Cubeful);
    cf_cfg.bearoff_leaves_only = true;
    cf_cfg.bearoff_hazard = false;
    cf_cfg.level1_filter = MoveFilter::ALL;
    let cf = Engine::open(export_path("cubeful_money_512_512_256_256.bin"))
        .unwrap()
        .with_bearoff(bo)
        .with_config(cf_cfg)
        .unwrap();
    let mut s_cf = cf.new_scratch();

    for (idx, board) in ts_cases.iter().enumerate() {
        let turn = board.turn;
        let c_mine = CubeState::new(CubeOwner::for_player(turn), 2, false);
        let c_cent = CubeState::new(CubeOwner::Centered, 1, false);
        let c_theirs = CubeState::new(CubeOwner::for_player(1 - turn), 2, false);
        assert_eq!(c_mine.persp_for(turn), CubePerspective::Mine);
        assert_eq!(c_cent.persp_for(turn), CubePerspective::Centered);
        assert_eq!(c_theirs.persp_for(turn), CubePerspective::Theirs);

        let v_mine = cf.eval_pre_cube(board, Some(c_mine), 2, &mut s_cf).unwrap();
        let v_cent = cf.eval_pre_cube(board, Some(c_cent), 2, &mut s_cf).unwrap();
        let v_theirs = cf
            .eval_pre_cube(board, Some(c_theirs), 2, &mut s_cf)
            .unwrap();
        assert!(
            v_mine + 1e-12 >= v_cent && v_cent + 1e-12 >= v_theirs,
            "Bearoff monotonicity pos={idx}: MINE={v_mine} CENTERED={v_cent} THEIRS={v_theirs}"
        );
    }
    eprintln!(
        "[monot]  Janowski (n=20) & TS Bearoff (n={}) MINE >= CENTERED >= THEIRS PASS",
        ts_cases.len()
    );
}

// ── Test 9: Iterative Deepening Streaming & Cancellation ─────────────

#[test]
fn streaming_iterative_deepening_and_cancellation() {
    let (cf_checker, cf_cube) = load_cubeful_pool();
    let engine = Arc::new(Engine::open(export_path("cubeful_money_512_512_256_256.bin")).unwrap());
    let case = cf_checker[0];
    let cube_case = cf_cube[0];

    // 1) Pre-cancelled token returns Err(SearchError::Cancelled) immediately across all APIs.
    let pre_cancel = CancelToken::new();
    pre_cancel.cancel();
    let mut scratch = engine.new_scratch();
    assert!(matches!(
        engine.eval_post_cube_cancellable(
            &case.board,
            Some(case.cube),
            2,
            &pre_cancel,
            &mut scratch
        ),
        Err(SearchError::Cancelled)
    ));
    assert!(matches!(
        engine.eval_pre_cube_cancellable(
            &case.board,
            Some(case.cube),
            2,
            &pre_cancel,
            &mut scratch
        ),
        Err(SearchError::Cancelled)
    ));
    assert!(matches!(
        engine.analyze_moves_cancellable(
            &case.board,
            case.dice,
            Some(case.cube),
            2,
            &pre_cancel,
            &mut scratch
        ),
        Err(SearchError::Cancelled)
    ));
    assert!(matches!(
        engine.analyze_cube_cancellable(
            &cube_case.board,
            cube_case.cube,
            2,
            &pre_cancel,
            &mut scratch
        ),
        Err(SearchError::Cancelled)
    ));
    assert!(matches!(
        engine.analyze_moves_streaming(
            &case.board,
            case.dice,
            Some(case.cube),
            AnalysisPreset::Analysis2Ply,
            &pre_cancel,
            |_| panic!("on_depth must not run when pre-cancelled"),
        ),
        Err(SearchError::Cancelled)
    ));
    assert!(matches!(
        engine.analyze_cube_streaming(
            &cube_case.board,
            cube_case.cube,
            AnalysisPreset::Analysis2Ply,
            &pre_cancel,
            |_| panic!("on_depth must not run when pre-cancelled"),
        ),
        Err(SearchError::Cancelled)
    ));

    // 2) Streaming Analysis2Ply emits depth 1 then depth 2 strictly on the calling thread.
    let caller_tid = thread::current().id();
    let ok_cancel = CancelToken::new();
    let mut seen_move_depths = Vec::new();
    let final_moves = engine
        .analyze_moves_streaming(
            &case.board,
            case.dice,
            Some(case.cube),
            AnalysisPreset::Analysis2Ply,
            &ok_cancel,
            |upd| {
                assert_eq!(thread::current().id(), caller_tid);
                assert!(upd.cube.is_none());
                assert!(!upd.moves.is_empty());
                seen_move_depths.push(upd.depth);
            },
        )
        .unwrap();
    assert_eq!(seen_move_depths, vec![1, 2]);
    assert!(!final_moves.is_empty());

    let mut seen_cube_depths = Vec::new();
    let final_cube = engine
        .analyze_cube_streaming(
            &cube_case.board,
            cube_case.cube,
            AnalysisPreset::Analysis2Ply,
            &ok_cancel,
            |upd| {
                assert_eq!(thread::current().id(), caller_tid);
                assert!(upd.cube.is_some());
                seen_cube_depths.push(upd.depth);
            },
        )
        .unwrap();
    assert_eq!(seen_cube_depths, vec![1, 2]);
    assert_eq!(final_cube.plies, 2);

    // 3) Cancel inside on_depth(1) aborts before depth 2 runs.
    let mid_cb_cancel = CancelToken::new();
    let mut cb_depths = Vec::new();
    let res = engine.analyze_moves_streaming(
        &case.board,
        case.dice,
        Some(case.cube),
        AnalysisPreset::Analysis2Ply,
        &mid_cb_cancel,
        |upd| {
            cb_depths.push(upd.depth);
            mid_cb_cancel.cancel();
        },
    );
    assert!(matches!(res, Err(SearchError::Cancelled)));
    assert_eq!(cb_depths, vec![1]);

    // 4) Mid-search cancellation from another thread during a heavy full-width 2-ply search.
    let mut heavy_cfg = *engine.config();
    heavy_cfg.root_filter = MoveFilter::ALL;
    heavy_cfg.level1_filter = MoveFilter::ALL;
    let heavy_eng = Arc::new(
        Engine::open(export_path("cubeful_money_512_512_256_256.bin"))
            .unwrap()
            .with_cache_mb(0)
            .with_config(heavy_cfg)
            .unwrap(),
    );
    let mid_cancel = CancelToken::new();
    let mid_cancel_tx = mid_cancel.clone();
    let cancel_thread = thread::spawn(move || {
        thread::sleep(Duration::from_millis(5));
        mid_cancel_tx.cancel();
    });
    let t0 = Instant::now();
    let mut hscratch = heavy_eng.new_scratch();
    let mid_res = heavy_eng.analyze_moves_cancellable(
        &BoardState::initial(),
        (3, 1),
        Some(CubeState::centered(true)),
        2,
        &mid_cancel,
        &mut hscratch,
    );
    cancel_thread.join().unwrap();
    let elapsed = t0.elapsed();
    assert!(
        matches!(mid_res, Err(SearchError::Cancelled)),
        "expected Cancelled during full-width initial 3-1 2-ply search, got {mid_res:?}"
    );
    eprintln!("[cancel] pre-cancel, callback-cancel, and mid-search cancel ({elapsed:?}) PASS");
}

#[test]
#[ignore = "requires an idle M4 Pro and python3 tools/export_bgnv_stdlib.py --all"]
fn m4_pro_10_pcore_wide_money_2ply_latency() {
    // Pre-bearoff cases 6 and 19. Freeze the original NEON winner and
    // both f64 scores. Check the entire ranking against a cache-free run.
    let model = export_path("experimental/cubeless_prob5_768_768_512_256_256.bin");
    let store = Arc::new(BearoffStore::open(export_path("bg_bearoff_c.bin")).unwrap());
    let engine = Engine::open_janowski(model)
        .unwrap()
        .with_bearoff(store)
        .with_threads(10);
    let uncached = Engine::from_model(engine.model().clone(), EngineMode::Prob5Jan)
        .unwrap()
        .with_bearoff(engine.bearoff().unwrap().clone())
        .with_threads(10)
        .with_cache_mb(0);
    for (points, dice, owner, value, winner) in [
        (
            [
                0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 2, 2, 0, 0, 0, 3, 3, 2, 2, 1, -6, -4, -4,
            ],
            (6, 1),
            CubeOwner::White,
            2,
            (24, 13822225406547949657, 13825444070641620713),
        ),
        (
            [
                0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, -1, 1, 0, 0, 0, 2, 3, 2, 2, 1, 2, -6, -8,
            ],
            (5, 2),
            CubeOwner::Centered,
            1,
            (20, 13809926087653982424, 13816832999857683264),
        ),
    ] {
        let board = BoardState {
            points,
            bar: [0; 2],
            off: [0; 2],
            turn: puretd_sys::WHITE,
        };
        let cube = CubeState {
            owner,
            value,
            jacoby: true,
        };
        let analyze = |engine: &Engine| {
            engine
                .analyze_moves_streaming(
                    &board,
                    dice,
                    Some(cube),
                    AnalysisPreset::Analysis2Ply,
                    &CancelToken::new(),
                    |_| {},
                )
                .unwrap()
        };
        let reference = analyze(&uncached);
        engine.clear_cache();
        let start = Instant::now();
        let moves = analyze(&engine);
        let elapsed = start.elapsed();
        let best = &moves[0];
        assert_eq!(
            (best.index, best.score.to_bits(), best.secondary.to_bits()),
            winner
        );
        let rank = |m: &puretd_search::ScoredMove| {
            (
                m.index,
                m.evaluated,
                m.score.to_bits(),
                m.secondary.to_bits(),
            )
        };
        assert!(reference.iter().map(rank).eq(moves.iter().map(rank)));
        println!("money {dice:?} {} moves in {elapsed:?}", moves.len());
        assert!(
            elapsed < Duration::from_millis(200),
            "money {dice:?} took {elapsed:?}"
        );
    }
}
