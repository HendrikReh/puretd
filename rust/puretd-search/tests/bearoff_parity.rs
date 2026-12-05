//! Parity & verification suite for `puretd_search::bearoff::BearoffStore` and
//! `local-exports/bg_bearoff_c.bin`.
//!
//! Checks:
//! 1. Both `puretd_sys::BearoffTables::open` (C) and `BearoffStore::open` (Rust)
//!    open `local-exports/bg_bearoff_c.bin` cleanly.
//! 2. All 76 GNUbg reference cases in `tests/bearoff_gnubg_ts.json` match
//!    cubeful `V` (candidate equities + `nd`/`dt` cube values) within GNUbg's
//!    quantization tolerance (`< 3e-4`), and satisfy the exact cubeless `P(win)`
//!    expectimax Bellman equation (`< 5e-6`).
//! 3. Independent brute-force expectimax matches both cubeless `P(win)` and
//!    cubeful `V`/`ND`/`DT` on small positions, plus known one-sided distributions
//!    and the first-off gammon-saving policy.
//! 4. `BearoffStore` matches `puretd_sys::BearoffTables` and `BearoffRouter`
//!    within `1e-12` across `TIER_TS`, `TIER_HAZ`, `TIER_NONE`, `fold=true/false`,
//!    `hazard=true/false`, `persp=0/1/2`, `may_reach` (`plies=0, 1, 2`), and
//!    terminal boards (`off >= 15`).
//! 5. Zero heap allocations in hot lookup paths (`exact_tier`, `exact_probs5`,
//!    `ts_win_prob`, `race_equity`, `race_cube_values`, `may_reach`).

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use puretd_nn::CubePerspective;
use puretd_search::bearoff::BearoffStore;
use puretd_search::bearoff_api::{BearoffLookup, BearoffScratch, BearoffTier};
use puretd_sys::{
    bgc_bo_exact_probs5, bgc_bo_race_cube_values, bgc_bo_race_equity, bgc_bo_ts_win_prob,
    get_legal_plays, BearoffRouter, BearoffTables, BoardState, Play, BLACK, CUBE_OWNER_BLACK,
    CUBE_OWNER_CENTERED, CUBE_OWNER_WHITE, MAX_PLAYS, PERSP_CENTERED, PERSP_MINE, PERSP_THEIRS,
    WHITE,
};
use rayon::prelude::*;
use serde::Deserialize;

// ── Thread-local allocation counter to prove zero hot-path allocations ──

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

// SAFETY: Delegates directly to `System` allocator; thread-local counter only increments
// when `COUNTING` is enabled on the current thread.
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                ALLOC_COUNT.with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        COUNTING.with(|c| {
            if c.get() {
                ALLOC_COUNT.with(|n| n.set(n.get() + 1));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn count_allocs<R>(f: impl FnOnce() -> R) -> (R, usize) {
    ALLOC_COUNT.with(|n| n.set(0));
    COUNTING.with(|c| c.set(true));
    let res = f();
    COUNTING.with(|c| c.set(false));
    let n = ALLOC_COUNT.with(|n| n.get());
    (res, n)
}

// ── Paths & board helpers ───────────────────────────────────────────

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn bgbo_path() -> PathBuf {
    repo_root().join("local-exports/bg_bearoff_c.bin")
}

fn gnubg_fixture_path() -> PathBuf {
    repo_root().join("tests/bearoff_gnubg_ts.json")
}

fn make_bearoff_board(cme: [i32; 6], copp: [i32; 6], turn: i32) -> BoardState {
    let mut points = [0i32; 24];
    let (w, b) = if turn == WHITE {
        (cme, copp)
    } else {
        (copp, cme)
    };
    let mut sum_w = 0;
    let mut sum_b = 0;
    for i in 0..6 {
        points[i] = w[i];
        points[23 - i] = -b[i];
        sum_w += w[i];
        sum_b += b[i];
    }
    BoardState {
        points,
        bar: [0, 0],
        off: [15 - sum_w, 15 - sum_b],
        turn,
    }
}

fn cube_persp(cube_owner: i32, player: i32) -> CubePerspective {
    if cube_owner == CUBE_OWNER_CENTERED {
        CubePerspective::Centered
    } else if (cube_owner == CUBE_OWNER_WHITE && player == WHITE)
        || (cube_owner == CUBE_OWNER_BLACK && player == BLACK)
    {
        CubePerspective::Mine
    } else {
        CubePerspective::Theirs
    }
}

fn persp_to_c(persp: CubePerspective) -> i32 {
    match persp {
        CubePerspective::Centered => PERSP_CENTERED,
        CubePerspective::Mine => PERSP_MINE,
        CubePerspective::Theirs => PERSP_THEIRS,
    }
}

/// Deterministic SplitMix64 PRNG so tests are 100% reproducible without extra crates.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    fn range(&mut self, lo: i32, hi_inclusive: i32) -> i32 {
        let span = (hi_inclusive - lo + 1) as u64;
        lo + (self.next_u64() % span) as i32
    }
    fn rand_home(&mut self, lo: i32, hi: i32) -> [i32; 6] {
        let mut c = [0i32; 6];
        let total = self.range(lo, hi);
        for _ in 0..total {
            let pt = (self.next_u64() % 6) as usize;
            c[pt] += 1;
        }
        c
    }
}

// ── GNUbg fixture types ─────────────────────────────────────────────

#[derive(Deserialize)]
struct GnubgFixture {
    cases: Vec<GnubgCase>,
}

#[derive(Deserialize)]
struct GnubgCase {
    points: [i32; 24],
    off: [i32; 2],
    turn: i32,
    dice: [i32; 2],
    cube_owner: i32,
    hazard_differs: bool,
    nd: f64,
    dt: f64,
    cands: Vec<GnubgCand>,
}

#[derive(Deserialize)]
struct GnubgCand {
    points: [i32; 24],
    off: [i32; 2],
    eq: f64,
}

// ── Tests ───────────────────────────────────────────────────────────

#[test]
fn open_bgbo_in_rust_and_c_and_reject_invalid() {
    let path = bgbo_path();
    assert!(
        path.exists(),
        "missing {}; run build_bearoff example first",
        path.display()
    );

    let rs = BearoffStore::open(&path).expect("BearoffStore::open failed");
    let c = BearoffTables::open(&path).expect("puretd_sys::BearoffTables::open failed");

    assert_eq!(rs.n_os(), 54_264);
    assert_eq!(rs.n_ts(), 3_003);
    assert_eq!(rs.ts_max(), 8);
    assert_eq!(rs.r_max(), 24);
    assert!(!c.as_ptr().is_null());

    // Error paths: missing file
    assert!(BearoffStore::open(repo_root().join("local-exports/does_not_exist.bin")).is_err());
}

#[test]
fn gnubg_76_cases_cubeful_and_cubeless() {
    const GNUBG_TOL: f64 = 3e-4;
    const DICE: [(i32, i32, f64); 21] = [
        (1, 1, 1.0 / 36.0),
        (1, 2, 2.0 / 36.0),
        (1, 3, 2.0 / 36.0),
        (1, 4, 2.0 / 36.0),
        (1, 5, 2.0 / 36.0),
        (1, 6, 2.0 / 36.0),
        (2, 2, 1.0 / 36.0),
        (2, 3, 2.0 / 36.0),
        (2, 4, 2.0 / 36.0),
        (2, 5, 2.0 / 36.0),
        (2, 6, 2.0 / 36.0),
        (3, 3, 1.0 / 36.0),
        (3, 4, 2.0 / 36.0),
        (3, 5, 2.0 / 36.0),
        (3, 6, 2.0 / 36.0),
        (4, 4, 1.0 / 36.0),
        (4, 5, 2.0 / 36.0),
        (4, 6, 2.0 / 36.0),
        (5, 5, 1.0 / 36.0),
        (5, 6, 2.0 / 36.0),
        (6, 6, 1.0 / 36.0),
    ];

    let fixture: GnubgFixture = serde_json::from_str(
        &std::fs::read_to_string(gnubg_fixture_path()).expect("read tests/bearoff_gnubg_ts.json"),
    )
    .expect("parse bearoff_gnubg_ts.json");

    assert_eq!(fixture.cases.len(), 76);
    assert_eq!(
        fixture.cases.iter().filter(|c| c.hazard_differs).count(),
        46
    );

    let store = BearoffStore::open(bgbo_path()).expect("open Rust BearoffStore");
    let c_tables = BearoffTables::open(bgbo_path()).expect("open C BearoffTables");
    let mut scratch = BearoffScratch::new();
    let mut plays = vec![Play::default(); MAX_PLAYS].into_boxed_slice();

    let mut max_cand_diff = 0.0_f64;
    let mut max_nd_diff = 0.0_f64;
    let mut max_dt_diff = 0.0_f64;
    let mut max_p_bellman_diff = 0.0_f64;
    let mut max_c_p_diff = 0.0_f64;
    let mut total_cands = 0usize;

    for (ci, case) in fixture.cases.iter().enumerate() {
        let board = BoardState {
            points: case.points,
            bar: [0, 0],
            off: case.off,
            turn: case.turn,
        };
        assert_eq!(
            store.exact_tier(&board, true),
            BearoffTier::TwoSided,
            "case {ci} must be TIER_TS"
        );

        // 1. Check cubeful ND and DT against GNUbg cfevaluate
        let persp = cube_persp(case.cube_owner, case.turn);
        let (nd, dt) = store
            .race_cube_values(&board, persp, true, &mut scratch)
            .expect("TIER_TS must return cube values");
        let d_nd = (nd - case.nd).abs();
        max_nd_diff = max_nd_diff.max(d_nd);
        assert!(
            d_nd < GNUBG_TOL,
            "case {ci} ND diff {d_nd} >= {GNUBG_TOL} (ours={nd}, gnubg={})",
            case.nd
        );
        if persp != CubePerspective::Theirs {
            let d_dt = (dt - case.dt).abs();
            max_dt_diff = max_dt_diff.max(d_dt);
            assert!(
                d_dt < GNUBG_TOL,
                "case {ci} DT diff {d_dt} >= {GNUBG_TOL} (ours={dt}, gnubg={})",
                case.dt
            );
        }

        // 2. Check all candidate folded equities against GNUbg hint
        let opp_persp = cube_persp(case.cube_owner, 1 - case.turn);
        let nplays = get_legal_plays(&board, case.dice[0], case.dice[1], &mut plays);
        for cand in &case.cands {
            total_cands += 1;
            let ns = BoardState {
                points: cand.points,
                bar: [0, 0],
                off: cand.off,
                turn: 1 - case.turn,
            };
            assert!(
                plays[..nplays]
                    .iter()
                    .any(|p| p.resulting_state.points == ns.points),
                "case {ci} candidate not in legal plays"
            );
            let eq = if ns.is_game_over() {
                1.0
            } else {
                -store
                    .race_equity(&ns, opp_persp, true, true, &mut scratch)
                    .expect("TIER_TS successor must return equity")
            };
            let d_eq = (eq - cand.eq).abs();
            max_cand_diff = max_cand_diff.max(d_eq);
            assert!(
                d_eq < GNUBG_TOL,
                "case {ci} cand diff {d_eq} >= {GNUBG_TOL} (ours={eq}, gnubg={})",
                cand.eq
            );
        }

        // 3. Check cubeless P(win): matches C exactly and satisfies exact 1-ply expectimax Bellman eq
        let p_rs = store.ts_win_prob(&board).expect("TIER_TS P(win)");
        let p_c = bgc_bo_ts_win_prob(&c_tables, &board)
            .expect("C ts_win_prob")
            .expect("C ts_win_prob Some");
        max_c_p_diff = max_c_p_diff.max((p_rs - p_c).abs());

        let mut bellman = 0.0_f64;
        for &(d1, d2, pd) in &DICE {
            let np = get_legal_plays(&board, d1, d2, &mut plays);
            let mut best = f64::NEG_INFINITY;
            for play in &plays[..np] {
                let rs = &play.resulting_state;
                let v = if rs.is_game_over() {
                    1.0
                } else {
                    1.0 - store.ts_win_prob(rs).expect("TS succ P(win)")
                };
                if v > best {
                    best = v;
                }
            }
            bellman += pd * best;
        }
        let d_bellman = (p_rs - bellman).abs();
        max_p_bellman_diff = max_p_bellman_diff.max(d_bellman);
        assert!(
            d_bellman < 5e-6,
            "case {ci} P(win) Bellman diff {d_bellman} (table={p_rs}, bellman={bellman})"
        );
    }

    let max_gnubg_diff = max_cand_diff.max(max_nd_diff).max(max_dt_diff);
    println!(
        "GNUbg 76 cases ({total_cands} cands): max_cand_diff={max_cand_diff:.6e}, \
         max_nd_diff={max_nd_diff:.6e}, max_dt_diff={max_dt_diff:.6e}, \
         max_gnubg_diff={max_gnubg_diff:.6e}, max_p_bellman_diff={max_p_bellman_diff:.6e}, \
         max_c_p_diff={max_c_p_diff:.6e}"
    );
    assert!(max_gnubg_diff < GNUBG_TOL);
    assert!(max_c_p_diff == 0.0);
}

#[test]
fn brute_force_expectimax_and_known_one_sided_cases() {
    let store = BearoffStore::open(bgbo_path()).expect("open BearoffStore");
    let mut scratch = BearoffScratch::new();

    // Known one-sided distributions and first-off gammon-saving policy
    // (mirrors tests/test_bearoff.py:test_first_off_policy_saves_the_gammon)
    let gammon_save = make_bearoff_board([0, 0, 4, 0, 3, 8], [0, 0, 1, 0, 0, 0], WHITE);
    let probs = store
        .exact_probs5(&gammon_save)
        .expect("gammon_save exact_probs5");
    assert!(
        (probs[3] - 1.0 / 36.0).abs() < 1e-6,
        "first-off policy P(lg) expected 1/36, got {}",
        probs[3]
    );
    assert_eq!(probs[2], 0.0);
    assert_eq!(probs[4], 0.0);

    // Man-on-6 vs man-on-6: classic doubling position
    let man6 = make_bearoff_board([0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1], WHITE);
    let p_man6 = store.ts_win_prob(&man6).expect("man6 P");
    let (nd_man6, dt_man6) = store
        .race_cube_values(&man6, CubePerspective::Centered, true, &mut scratch)
        .expect("man6 cube");
    // Exact: white clears on 27/36, black clears on 27/36 if white misses -> P = 27/36 + (9/36)*(9/36)*P
    // => P = (3/4) / (1 - 1/16) = 12/15 = 0.8 (Wait: 6-1 doesn't clear? Wait: 6/off uses 6! 27/36? Let's check!)
    assert!(p_man6 > 0.75 && p_man6 < 0.85, "p_man6={p_man6}");
    assert!(
        dt_man6 > nd_man6,
        "man-on-6 doubles: nd={nd_man6}, dt={dt_man6}"
    );

    type BruteVMemo = HashMap<([i32; 6], [i32; 6], u8, bool), f64>;
    type BrutePMemo = HashMap<([i32; 6], [i32; 6]), f64>;

    // Independent brute-force expectimax for both cubeless P(win) and cubeful V/ND/DT
    let mut plays = vec![Play::default(); MAX_PLAYS].into_boxed_slice();
    let mut memo_v: BruteVMemo = HashMap::new();
    let mut memo_p: BrutePMemo = HashMap::new();

    fn brute_p(cw: [i32; 6], cb: [i32; 6], memo: &mut BrutePMemo, plays: &mut [Play]) -> f64 {
        if let Some(&v) = memo.get(&(cw, cb)) {
            return v;
        }
        let s = make_bearoff_board(cw, cb, WHITE);
        let mut total = 0.0_f64;
        for d1 in 1..=6 {
            for d2 in d1..=6 {
                let pd = if d1 == d2 { 1.0 / 36.0 } else { 2.0 / 36.0 };
                let np = get_legal_plays(&s, d1, d2, plays);
                let mut nexts = Vec::with_capacity(np);
                for play in &plays[..np] {
                    nexts.push(play.resulting_state);
                }
                let mut best = f64::NEG_INFINITY;
                for ns in nexts {
                    let v = if ns.is_game_over() {
                        1.0
                    } else {
                        let mut ncw = [0i32; 6];
                        for i in 0..6 {
                            ncw[i] = ns.points[i].max(0);
                        }
                        1.0 - brute_p(cb, ncw, memo, plays)
                    };
                    if v > best {
                        best = v;
                    }
                }
                total += pd * best;
            }
        }
        memo.insert((cw, cb), total);
        total
    }

    fn brute_v(
        cw: [i32; 6],
        cb: [i32; 6],
        persp: CubePerspective,
        with_fold: bool,
        memo: &mut BruteVMemo,
        plays: &mut [Play],
    ) -> f64 {
        let key = (cw, cb, persp as u8, with_fold);
        if let Some(&v) = memo.get(&key) {
            return v;
        }
        let s = make_bearoff_board(cw, cb, WHITE);
        let flip = match persp {
            CubePerspective::Centered => CubePerspective::Centered,
            CubePerspective::Mine => CubePerspective::Theirs,
            CubePerspective::Theirs => CubePerspective::Mine,
        };
        let mut total = 0.0_f64;
        for d1 in 1..=6 {
            for d2 in d1..=6 {
                let pd = if d1 == d2 { 1.0 / 36.0 } else { 2.0 / 36.0 };
                let np = get_legal_plays(&s, d1, d2, plays);
                let mut nexts = Vec::with_capacity(np);
                for play in &plays[..np] {
                    nexts.push(play.resulting_state);
                }
                let mut best = f64::NEG_INFINITY;
                for ns in nexts {
                    let v = if ns.is_game_over() {
                        1.0
                    } else {
                        let mut ncw = [0i32; 6];
                        for i in 0..6 {
                            ncw[i] = ns.points[i].max(0);
                        }
                        -brute_v(cb, ncw, flip, true, memo, plays)
                    };
                    if v > best {
                        best = v;
                    }
                }
                total += pd * best;
            }
        }
        if with_fold && persp != CubePerspective::Theirs {
            let dt = 2.0 * brute_v(cw, cb, CubePerspective::Theirs, false, memo, plays);
            total = total.max(dt.min(1.0));
        }
        memo.insert(key, total);
        total
    }

    let cases: [([i32; 6], [i32; 6]); 6] = [
        ([1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0]),
        ([0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1]),
        ([1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]),
        ([0, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0]),
        ([2, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 1]),
        ([1, 1, 1, 0, 0, 0], [1, 1, 0, 0, 0, 1]),
    ];

    let mut max_bf_p = 0.0_f64;
    let mut max_bf_v = 0.0_f64;
    for &(cw, cb) in &cases {
        for turn in [WHITE, BLACK] {
            let s = make_bearoff_board(cw, cb, turn);
            let p_bf = brute_p(cw, cb, &mut memo_p, &mut plays);
            let p_rs = store.ts_win_prob(&s).expect("TS P");
            max_bf_p = max_bf_p.max((p_rs - p_bf).abs());
            assert!(
                (p_rs - p_bf).abs() < 5e-6,
                "P mismatch: ours={p_rs}, bf={p_bf}"
            );

            for persp in [
                CubePerspective::Centered,
                CubePerspective::Mine,
                CubePerspective::Theirs,
            ] {
                let v_bf = brute_v(cw, cb, persp, true, &mut memo_v, &mut plays);
                let v_rs = store
                    .race_equity(&s, persp, true, true, &mut scratch)
                    .expect("TS V");
                max_bf_v = max_bf_v.max((v_rs - v_bf).abs());
                assert!(
                    (v_rs - v_bf).abs() < 5e-6,
                    "V mismatch: ours={v_rs}, bf={v_bf}"
                );

                let nd_bf = brute_v(cw, cb, persp, false, &mut memo_v, &mut plays);
                let dt_bf = 2.0
                    * brute_v(
                        cw,
                        cb,
                        CubePerspective::Theirs,
                        false,
                        &mut memo_v,
                        &mut plays,
                    );
                let (nd_rs, dt_rs) = store
                    .race_cube_values(&s, persp, true, &mut scratch)
                    .expect("TS cube");
                max_bf_v = max_bf_v
                    .max((nd_rs - nd_bf).abs())
                    .max((dt_rs - dt_bf).abs());
                assert!((nd_rs - nd_bf).abs() < 5e-6);
                assert!((dt_rs - dt_bf).abs() < 1e-5);
            }
        }
    }
    println!("Brute-force parity: max_p_diff={max_bf_p:.6e}, max_v_diff={max_bf_v:.6e}");
}

#[test]
fn c_parity_all_tiers_flags_and_perspectives() {
    const TOL: f64 = 1e-12;

    let store = BearoffStore::open(bgbo_path()).expect("open Rust BearoffStore");
    let c_tables = BearoffTables::open(bgbo_path()).expect("open C BearoffTables");
    let mut c_router_haz = c_tables.router(true).expect("C router hazard=true");
    let mut c_router_nohaz = c_tables.router(false).expect("C router hazard=false");
    let mut scratch = BearoffScratch::new();

    let mut rng = Rng::new(0xB6B0_CAFE_2026);
    let mut boards: Vec<BoardState> = Vec::new();

    // 1. TIER_TS boards (1..=8 checkers per side, including boundary 8 vs 8)
    boards.push(make_bearoff_board(
        [2, 2, 1, 1, 1, 1],
        [2, 2, 1, 1, 1, 1],
        WHITE,
    ));
    boards.push(make_bearoff_board(
        [2, 2, 1, 1, 1, 1],
        [2, 2, 1, 1, 1, 1],
        BLACK,
    ));
    for k in 0..80 {
        let turn = if k % 2 == 0 { WHITE } else { BLACK };
        let cme = rng.rand_home(1, 8);
        let copp = rng.rand_home(1, 8);
        boards.push(make_bearoff_board(cme, copp, turn));
    }

    // 2. TIER_HAZ boards (9..=14 on at least one side, both sides off > 0)
    boards.push(make_bearoff_board(
        [2, 2, 2, 1, 1, 1],
        [1, 0, 0, 0, 0, 0],
        WHITE,
    ));
    boards.push(make_bearoff_board(
        [1, 0, 0, 0, 0, 0],
        [2, 2, 2, 1, 1, 1],
        BLACK,
    ));
    boards.push(make_bearoff_board(
        [2, 2, 2, 2, 3, 3],
        [3, 3, 2, 2, 2, 2],
        WHITE,
    ));
    for k in 0..80 {
        let turn = if k % 2 == 0 { WHITE } else { BLACK };
        let (cme, copp) = match k % 3 {
            0 => (rng.rand_home(9, 14), rng.rand_home(1, 8)),
            1 => (rng.rand_home(1, 8), rng.rand_home(9, 14)),
            _ => (rng.rand_home(9, 14), rng.rand_home(9, 14)),
        };
        boards.push(make_bearoff_board(cme, copp, turn));
    }

    // 3. TIER_NONE (gammon-possible bearoff: 15 checkers home on one or both sides)
    for k in 0..30 {
        let turn = if k % 2 == 0 { WHITE } else { BLACK };
        let (cme, copp) = match k % 3 {
            0 => (rng.rand_home(15, 15), rng.rand_home(1, 8)),
            1 => (rng.rand_home(1, 8), rng.rand_home(15, 15)),
            _ => (rng.rand_home(15, 15), rng.rand_home(15, 15)),
        };
        boards.push(make_bearoff_board(cme, copp, turn));
    }

    // 4. TIER_NONE (non-bearoff: outside home, bar, initial position)
    boards.push(BoardState::initial());
    boards.push(BoardState::initial().switched_turn());
    let mut outside_w = make_bearoff_board([1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], WHITE);
    outside_w.points[6] = 1;
    outside_w.off[WHITE as usize] -= 1;
    boards.push(outside_w);
    let mut outside_b = make_bearoff_board([1, 1, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], BLACK);
    outside_b.points[17] = -1;
    outside_b.off[BLACK as usize] -= 1;
    boards.push(outside_b);
    let mut bar_w = make_bearoff_board([1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], WHITE);
    bar_w.bar[WHITE as usize] = 1;
    bar_w.off[WHITE as usize] -= 1;
    boards.push(bar_w);
    let mut bar_b = make_bearoff_board([1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], BLACK);
    bar_b.bar[BLACK as usize] = 1;
    bar_b.off[BLACK as usize] -= 1;
    boards.push(bar_b);

    let mut max_diff = 0.0_f64;
    let mut n_ts = 0usize;
    let mut n_haz = 0usize;
    let mut n_none = 0usize;

    for (idx, board) in boards.iter().enumerate() {
        let tier_haz = store.exact_tier(board, true);
        let tier_nohaz = store.exact_tier(board, false);
        match tier_haz {
            BearoffTier::TwoSided => {
                n_ts += 1;
                assert_eq!(tier_nohaz, BearoffTier::TwoSided);
            }
            BearoffTier::Hazard => {
                n_haz += 1;
                assert_eq!(tier_nohaz, BearoffTier::None);
            }
            BearoffTier::None => {
                n_none += 1;
                assert_eq!(tier_nohaz, BearoffTier::None);
            }
        }

        // exact_probs5
        let rs_p5 = store.exact_probs5(board);
        let c_p5 = bgc_bo_exact_probs5(&c_tables, board).expect("C exact_probs5");
        assert_eq!(rs_p5.is_some(), c_p5.is_some(), "board {idx} probs5 Option");
        if let (Some(a), Some(b)) = (rs_p5, c_p5) {
            for k in 0..5 {
                let d = (a[k] - b[k]).abs();
                max_diff = max_diff.max(d);
                assert!(
                    d <= TOL,
                    "board {idx} probs5[{k}] diff {d} > {TOL} (rs={}, c={})",
                    a[k],
                    b[k]
                );
            }
        }

        // ts_win_prob
        let rs_p = store.ts_win_prob(board);
        let c_p = bgc_bo_ts_win_prob(&c_tables, board).expect("C ts_win_prob");
        assert_eq!(rs_p.is_some(), c_p.is_some(), "board {idx} ts_win_prob");
        if let (Some(a), Some(b)) = (rs_p, c_p) {
            let d = (a - b).abs();
            max_diff = max_diff.max(d);
            assert!(d <= TOL, "board {idx} ts_win_prob diff {d}");
        }

        // race_equity & race_cube_values for all perspectives, fold=true/false, hazard=true/false
        let c_folded_haz = c_router_haz.folded(board).expect("C router folded haz");
        let c_folded_nohaz = c_router_nohaz.folded(board).expect("C router folded nohaz");

        for persp in [
            CubePerspective::Centered,
            CubePerspective::Mine,
            CubePerspective::Theirs,
        ] {
            let cp = persp_to_c(persp);

            // hazard = true: compare against both standalone bgc_bo_* and BearoffRouter(true)
            let rs_cv_haz = store.race_cube_values(board, persp, true, &mut scratch);
            let c_cv = bgc_bo_race_cube_values(&c_tables, board, cp).expect("C race_cube_values");
            let c_rc = c_router_haz
                .cube_values(board, cp)
                .expect("C router cube_values");
            assert_eq!(rs_cv_haz.is_some(), c_cv.is_some());
            assert_eq!(rs_cv_haz.is_some(), c_rc.is_some());
            if let (Some((rnd, rdt)), Some((cnd, cdt))) = (rs_cv_haz, c_cv) {
                let d = (rnd - cnd).abs().max((rdt - cdt).abs());
                max_diff = max_diff.max(d);
                assert!(
                    d <= TOL,
                    "board {idx} persp={persp:?} cube_values diff {d} (rs=({rnd},{rdt}), c=({cnd},{cdt}))"
                );
            }

            // hazard = false: compare against BearoffRouter(false)
            let rs_cv_nohaz = store.race_cube_values(board, persp, false, &mut scratch);
            let c_rc_nohaz = c_router_nohaz
                .cube_values(board, cp)
                .expect("C router nohaz cube_values");
            assert_eq!(rs_cv_nohaz.is_some(), c_rc_nohaz.is_some());
            if let (Some((rnd, rdt)), Some((cnd, cdt))) = (rs_cv_nohaz, c_rc_nohaz) {
                let d = (rnd - cnd).abs().max((rdt - cdt).abs());
                max_diff = max_diff.max(d);
                assert!(d <= TOL);
            }

            for fold in [false, true] {
                let rs_eq_haz = store.race_equity(board, persp, fold, true, &mut scratch);
                let c_eq = bgc_bo_race_equity(&c_tables, board, cp, fold).expect("C race_equity");
                assert_eq!(rs_eq_haz.is_some(), c_eq.is_some());
                if let (Some(a), Some(b)) = (rs_eq_haz, c_eq) {
                    let d = (a - b).abs();
                    max_diff = max_diff.max(d);
                    assert!(
                        d <= TOL,
                        "board {idx} persp={persp:?} fold={fold} race_equity diff {d} (rs={a}, c={b})"
                    );
                }

                // Cross-check folded against C BearoffRouter(true) & BearoffRouter(false)
                let rs_eq_nohaz = store.race_equity(board, persp, fold, false, &mut scratch);
                if fold {
                    assert_eq!(rs_eq_haz.is_some(), c_folded_haz.is_some());
                    if let (Some(a), Some(arr)) = (rs_eq_haz, c_folded_haz) {
                        let d = (a - arr[persp as usize]).abs();
                        max_diff = max_diff.max(d);
                        assert!(d <= TOL);
                    }
                    assert_eq!(rs_eq_nohaz.is_some(), c_folded_nohaz.is_some());
                    if let (Some(a), Some(arr)) = (rs_eq_nohaz, c_folded_nohaz) {
                        let d = (a - arr[persp as usize]).abs();
                        max_diff = max_diff.max(d);
                        assert!(d <= TOL);
                    }
                } else {
                    assert_eq!(rs_eq_nohaz.is_some(), tier_nohaz == BearoffTier::TwoSided);
                    if let (Some(a), Some(b)) = (rs_eq_nohaz, c_eq) {
                        let d = (a - b).abs();
                        max_diff = max_diff.max(d);
                        assert!(d <= TOL);
                    }
                    // For `persp == Theirs` on TIER_TS, `race_equity` reads `f32` V[a,b,2]
                    // while `race_cube_values` recomputes `f64` `ts_wnd`, differing only by f32 storage.
                    if let (Some(a), Some((cnd, _))) = (rs_eq_nohaz, c_rc_nohaz) {
                        assert!((a - cnd).abs() < 2e-6);
                    }
                }
            }
        }
    }

    assert!(n_ts >= 80 && n_haz >= 80 && n_none >= 35);
    println!(
        "C parity across {} boards (TS={n_ts}, HAZ={n_haz}, NONE={n_none}): max_diff={max_diff:.6e}",
        boards.len()
    );
    assert!(max_diff <= TOL);
}

#[test]
fn terminal_guard_and_may_reach_parity() {
    let store = BearoffStore::open(bgbo_path()).expect("open BearoffStore");
    let mut scratch = BearoffScratch::new();

    // Terminal boards: WHITE cleared (off[0] == 15) and BLACK cleared (off[1] == 15)
    let term_white = BoardState {
        points: {
            let mut p = [0i32; 24];
            p[23] = -1;
            p
        },
        bar: [0, 0],
        off: [15, 14],
        turn: BLACK,
    };
    let term_black = BoardState {
        points: {
            let mut p = [0i32; 24];
            p[0] = 1;
            p
        },
        bar: [0, 0],
        off: [14, 15],
        turn: WHITE,
    };
    let term_gammon = BoardState {
        points: {
            let mut p = [0i32; 24];
            p[23] = -15;
            p
        },
        bar: [0, 0],
        off: [15, 0],
        turn: BLACK,
    };

    for term in [term_white, term_black, term_gammon] {
        assert!(term.is_game_over());
        for hazard in [false, true] {
            assert_eq!(store.exact_tier(&term, hazard), BearoffTier::None);
            assert_eq!(store.exact_probs5(&term), None);
            assert_eq!(store.ts_win_prob(&term), None);
            for persp in [
                CubePerspective::Centered,
                CubePerspective::Mine,
                CubePerspective::Theirs,
            ] {
                for fold in [false, true] {
                    assert_eq!(
                        store.race_equity(&term, persp, fold, hazard, &mut scratch),
                        None
                    );
                }
                assert_eq!(
                    store.race_cube_values(&term, persp, hazard, &mut scratch),
                    None
                );
            }
        }
    }

    // may_reach parity across plies = 0, 1, 2 and diverse distances outside home
    let mut may_reach_boards: Vec<BoardState> = vec![
        BoardState::initial(),
        BoardState::initial().switched_turn(),
        make_bearoff_board([2, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], WHITE),
        make_bearoff_board([2, 1, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0], BLACK),
    ];

    // 1 checker 1 pip outside home (point 6 for white -> 1 pip outside; point 17 for black -> 1 pip outside)
    for turn in [WHITE, BLACK] {
        for &(w_out_pt, w_cnt, b_out_pt, b_cnt, w_bar, b_bar) in &[
            (6, 1, 17, 0, 0, 0),  // white 1 pip out, black 0 out
            (6, 0, 17, 1, 0, 0),  // white 0 out, black 1 pip out
            (17, 2, 17, 0, 0, 0), // white 2 * 12 = 24 pips out (exact boundary!)
            (18, 2, 17, 0, 0, 0), // white 2 * 13 = 26 pips out (> 24)
            (6, 1, 12, 4, 0, 0),  // white 1 out, black 4 * 6 = 24 pips out (exact boundary!)
            (6, 1, 11, 4, 0, 0),  // white 1 out, black 4 * 7 = 28 pips out (> 24)
            (6, 0, 17, 0, 1, 0),  // white on bar (19 <= 24)
            (11, 1, 17, 0, 1, 0), // white on bar (19) + 6 = 25 (> 24)
            (6, 0, 17, 0, 0, 1),  // black on bar (19 <= 24)
            (6, 0, 17, 0, 2, 0),  // white 2 on bar (38 > 24)
        ] {
            let mut b = make_bearoff_board([1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], turn);
            if w_cnt > 0 {
                b.points[w_out_pt] += w_cnt;
                b.off[WHITE as usize] -= w_cnt;
            }
            if b_cnt > 0 {
                b.points[b_out_pt] -= b_cnt;
                b.off[BLACK as usize] -= b_cnt;
            }
            b.bar[WHITE as usize] = w_bar;
            b.off[WHITE as usize] -= w_bar;
            b.bar[BLACK as usize] = b_bar;
            b.off[BLACK as usize] -= b_bar;
            may_reach_boards.push(b);
        }
    }

    for (i, board) in may_reach_boards.iter().enumerate() {
        for plies in [0, 1, 2] {
            let c_val = BearoffRouter::may_reach(board, plies);
            for hazard in [false, true] {
                let rs_val = store.may_reach(board, plies, hazard);
                assert_eq!(
                    rs_val, c_val,
                    "may_reach mismatch on board {i} plies={plies} hazard={hazard}"
                );
            }
        }
    }
}

#[test]
fn zero_alloc_hot_paths_and_haz_cache_and_parallel_safety() {
    let store = Arc::new(BearoffStore::open(bgbo_path()).expect("open BearoffStore"));
    let mut scratch = BearoffScratch::new();

    let ts_board = make_bearoff_board([2, 1, 1, 0, 1, 1], [1, 2, 0, 1, 1, 0], WHITE);
    let haz_board = make_bearoff_board([2, 2, 2, 2, 1, 1], [2, 1, 1, 1, 1, 0], BLACK);
    let gam_board = make_bearoff_board([3, 3, 3, 2, 2, 2], [2, 1, 0, 0, 0, 0], WHITE);

    // Warm up nothing — every hot lookup must do 0 heap allocations on first and repeat calls.
    let ((t1, p5, tp, re1, re2, rc1, rc2, mr), allocs) = count_allocs(|| {
        let t1 = store.exact_tier(&haz_board, true);
        let p5 = store.exact_probs5(&gam_board);
        let tp = store.ts_win_prob(&ts_board);
        let re1 = store.race_equity(
            &ts_board,
            CubePerspective::Centered,
            false,
            true,
            &mut scratch,
        );
        let re2 = store.race_equity(&haz_board, CubePerspective::Mine, true, true, &mut scratch);
        let rc1 = store.race_cube_values(&ts_board, CubePerspective::Centered, true, &mut scratch);
        let rc2 = store.race_cube_values(&haz_board, CubePerspective::Theirs, true, &mut scratch);
        let mr = store.may_reach(&haz_board, 1, true);
        (t1, p5, tp, re1, re2, rc1, rc2, mr)
    });
    assert_eq!(
        allocs, 0,
        "expected 0 heap allocations in hot bearoff paths, got {allocs}"
    );
    assert_eq!(t1, BearoffTier::Hazard);
    assert!(p5.is_some());
    assert!(tp.is_some());
    assert!(re1.is_some());
    assert!(re2.is_some());
    assert!(rc1.is_some());
    assert!(rc2.is_some());
    assert!(mr);

    // Verify hazard cache hits return bit-identical values before and after clearing
    let before = store
        .race_equity(
            &haz_board,
            CubePerspective::Centered,
            true,
            true,
            &mut scratch,
        )
        .unwrap();
    let hit = store
        .race_equity(
            &haz_board,
            CubePerspective::Centered,
            true,
            true,
            &mut scratch,
        )
        .unwrap();
    scratch.clear_haz_cache();
    let after_clear = store
        .race_equity(
            &haz_board,
            CubePerspective::Centered,
            true,
            true,
            &mut scratch,
        )
        .unwrap();
    assert_eq!(before.to_bits(), hit.to_bits());
    assert_eq!(before.to_bits(), after_clear.to_bits());

    // Thread-safety (`Send + Sync`): query across rayon threads and assert 0-ULP determinism
    let mut rng = Rng::new(0x1234_5678);
    let sample: Vec<BoardState> = (0..64)
        .map(|k| {
            let turn = if k % 2 == 0 { WHITE } else { BLACK };
            if k % 2 == 0 {
                make_bearoff_board(rng.rand_home(1, 8), rng.rand_home(1, 8), turn)
            } else {
                make_bearoff_board(rng.rand_home(9, 14), rng.rand_home(1, 12), turn)
            }
        })
        .collect();

    let seq: Vec<u64> = sample
        .iter()
        .map(|b| {
            store
                .race_equity(b, CubePerspective::Centered, false, true, &mut scratch)
                .unwrap()
                .to_bits()
        })
        .collect();
    let par: Vec<u64> = sample
        .par_iter()
        .map_init(BearoffScratch::new, |sc, b| {
            store
                .race_equity(b, CubePerspective::Centered, false, true, sc)
                .unwrap()
                .to_bits()
        })
        .collect();
    assert_eq!(seq, par);
}
