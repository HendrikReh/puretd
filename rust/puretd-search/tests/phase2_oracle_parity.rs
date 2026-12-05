//! Phase 2 Oracle Parity Gate for `puretd-search`.
//!
//! Cross-checks all 5 money/DMP engine modes (`Prob`, `Equity`, `Cubeful`, `Prob5`, `Prob5Jan`)
//! against `puretd_sys::oracle::OracleBgcEngine` (`c_api/puretd.c` + `puretd_janowski.c` + `ref`):
//! - 0-ply (`1e-5` tol): 2,000 pool positions + synthesized `jacoby=false` cases (`value`,
//!   `value_prob5`, `best_move(0)`, `offer_double(0)`, `respond_to_double(0)`).
//! - 1-ply (`1e-4` tol, 100% decisions outside near-ties gap `< 1e-4`): 200+ positions per kind
//!   (`value_1ply`, `best_move(1)`, `offer_double(1)`, `respond_to_double(1)`), `root_filter`
//!   (`bgc_set_search`) parity, and `Prob5Jan` `board_sanity = true / false`.
//! - Edge cases: `dance_state`, `closed_board_state`, partial bar entry, single/gammon/backgammon
//!   terminals under centered-Jacoby vs owned cube, and 0-ULP `expand21` dedup equivalence.
//! - Bearoff parity (auto-runs when `local-exports/bg_bearoff_c.bin` exists): `Cubeful` + bearoff
//!   (`BearoffTDAgent`, `hazard = true/false`) and `Prob5Jan` + bearoff across all 76
//!   `tests/bearoff_gnubg_ts.json` cases + hazard tier + gammon-possible bearoffs + transition states.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use puretd_search::{BearoffLookup, BearoffStore, CubeOwner, CubeState, Engine, MoveFilter};
use puretd_sys::oracle::OracleBgcEngine;
use puretd_sys::{BearoffTables, BoardState, BLACK, MAX_PLAYS, WHITE};
use rayon::prelude::*;
use serde::Deserialize;

const TOL0: f64 = 1e-5;
const TOL1: f64 = 1e-4;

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

#[inline]
fn close_val(a: f64, b: f64, tol: f64) -> bool {
    let d = (a - b).abs();
    if b.abs() > 1.0 {
        d <= tol.max(tol * 10.0 * b.abs())
    } else {
        d <= tol
    }
}

#[inline]
fn is_cube_near_tie(v_nd: f64, v_dt: f64, tol: f64) -> bool {
    (v_dt - 1.0).abs() <= tol || (v_nd - 1.0).abs() <= tol || (v_dt - v_nd).abs() <= tol
}

// ── Pool deserializers ───────────────────────────────────────────────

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

#[derive(Deserialize)]
struct BearoffFixtureFile {
    cases: Vec<BearoffFixtureCase>,
}

#[derive(Deserialize)]
struct BearoffFixtureCase {
    points: [i32; 24],
    off: [i32; 2],
    turn: i32,
    dice: [i32; 2],
    cube_value: u32,
    cube_owner: i32,
    #[allow(dead_code)]
    nd: f64,
    #[allow(dead_code)]
    dt: f64,
}

fn spread_indices(total: usize, n: usize) -> Vec<usize> {
    if n >= total {
        return (0..total).collect();
    }
    let step = (total as f64) / (n as f64);
    (0..n).map(|i| ((i as f64) * step) as usize).collect()
}

fn load_cubeless_pool(n: usize) -> Vec<CubelessCase> {
    let data = std::fs::read_to_string(bench_path("fixedpool_positions.json"))
        .expect("read fixedpool_positions.json");
    let file: CubelessPoolFile = serde_json::from_str(&data).expect("parse fixedpool_positions");
    spread_indices(file.positions.len(), n)
        .into_iter()
        .map(|i| {
            let r = &file.positions[i];
            CubelessCase {
                board: BoardState {
                    points: r.points,
                    bar: r.bar,
                    off: r.off,
                    turn: r.turn,
                },
                dice: (r.dice[0], r.dice[1]),
            }
        })
        .collect()
}

fn load_cubeful_pools(
    n_checker: usize,
    n_cube: usize,
) -> (Vec<CubefulCheckerCase>, Vec<CubefulCubeCase>) {
    let data = std::fs::read_to_string(bench_path("fixedpool_cubeful_positions.json"))
        .expect("read fixedpool_cubeful_positions.json");
    let file: CubefulPoolFile =
        serde_json::from_str(&data).expect("parse fixedpool_cubeful_positions");

    let checker = spread_indices(file.checker.len(), n_checker)
        .into_iter()
        .enumerate()
        .map(|(k, i)| {
            let r = &file.checker[i];
            // Synthesize jacoby=false on every 4th position (including centered cubes).
            let jacoby = k % 4 != 0;
            CubefulCheckerCase {
                board: BoardState {
                    points: r.points,
                    bar: r.bar,
                    off: r.off,
                    turn: r.turn,
                },
                cube: CubeState::new(
                    CubeOwner::from_c(r.cube_owner).unwrap(),
                    r.cube_value,
                    jacoby,
                ),
                dice: (r.dice[0], r.dice[1]),
            }
        })
        .collect();

    let cube = spread_indices(file.cube.len(), n_cube)
        .into_iter()
        .enumerate()
        .map(|(k, i)| {
            let r = &file.cube[i];
            let jacoby = k % 4 != 0;
            CubefulCubeCase {
                board: BoardState {
                    points: r.points,
                    bar: r.bar,
                    off: r.off,
                    turn: r.turn,
                },
                cube: CubeState::new(
                    CubeOwner::from_c(r.cube_owner).unwrap(),
                    r.cube_value,
                    jacoby,
                ),
            }
        })
        .collect();

    (checker, cube)
}

// ── Edge-case boards (matching tests/test_c_api.py) ──────────────────

fn dance_state() -> BoardState {
    let mut pts = [0i32; 24];
    for p in &mut pts[18..24] {
        *p = -2;
    }
    pts[11] = -3;
    pts[5] = 5;
    pts[7] = 3;
    pts[12] = 5;
    BoardState {
        points: pts,
        bar: [2, 0],
        off: [0, 0],
        turn: WHITE,
    }
}

fn closed_board_state() -> BoardState {
    let mut s = dance_state();
    s.turn = BLACK;
    s
}

fn partial_bar_entry_state() -> BoardState {
    // WHITE on bar, BLACK owns points 19, 20, 22, 23 (so 1, 2, 4, 5 blocked; 3 and 6 open).
    let mut pts = [0i32; 24];
    pts[18] = -2; // black 6-pt (white enters on 6) -> open? Wait: white enters on 24-d:
                  // White enters at point 24 - d: d=1 -> idx 23, d=2 -> 22, d=3 -> 21, d=4 -> 20, d=5 -> 19, d=6 -> 18.
    pts[19] = -2; // d=5 blocked
    pts[20] = -2; // d=4 blocked
    pts[22] = -2; // d=2 blocked
    pts[23] = -2; // d=1 blocked
    pts[11] = -5;
    pts[5] = 5;
    pts[7] = 4;
    pts[12] = 5;
    BoardState {
        points: pts,
        bar: [1, 0],
        off: [0, 0],
        turn: WHITE,
    }
}

fn bearoff_bg_state() -> BoardState {
    let mut pts = [0i32; 24];
    pts[0] = 1;
    pts[1] = 1;
    pts[4] = -5;
    pts[12] = -10;
    BoardState {
        points: pts,
        bar: [0, 0],
        off: [13, 0],
        turn: WHITE,
    }
}

fn bearoff_gammon_state() -> BoardState {
    let mut pts = [0i32; 24];
    pts[3] = 1;
    pts[4] = 1;
    pts[10] = -15;
    BoardState {
        points: pts,
        bar: [0, 0],
        off: [13, 0],
        turn: WHITE,
    }
}

fn bearoff_race_state() -> BoardState {
    let mut pts = [0i32; 24];
    pts[0] = 2;
    pts[2] = 1;
    pts[22] = -2;
    pts[20] = -2;
    BoardState {
        points: pts,
        bar: [0, 0],
        off: [12, 11],
        turn: WHITE,
    }
}

fn make_home_state(
    cme: [i32; 6],
    copp: [i32; 6],
    turn: i32,
    outside: &[(i32, usize, i32)],
) -> BoardState {
    let mut pts = [0i32; 24];
    let (w, b) = if turn == WHITE {
        (cme, copp)
    } else {
        (copp, cme)
    };
    for i in 0..6 {
        pts[i] += w[i];
        pts[23 - i] -= b[i];
    }
    let mut on_w: i32 = w.iter().sum();
    let mut on_b: i32 = b.iter().sum();
    for &(player, point_1based, cnt) in outside {
        if player == WHITE {
            pts[point_1based - 1] += cnt;
            on_w += cnt;
        } else {
            pts[24 - point_1based] -= cnt;
            on_b += cnt;
        }
    }
    BoardState {
        points: pts,
        bar: [0, 0],
        off: [15 - on_w, 15 - on_b],
        turn,
    }
}

// ── Helper stats aggregator ──────────────────────────────────────────

#[derive(Default, Clone, Copy)]
struct ParityStats {
    n_val: usize,
    max_val_diff: f64,
    n_moves: usize,
    move_exact: usize,
    move_near_ties: usize,
    max_move_val_diff: f64,
    n_cube: usize,
    cube_offer_exact: usize,
    cube_offer_near_ties: usize,
    cube_resp_exact: usize,
    cube_resp_near_ties: usize,
    max_nd_diff: f64,
    max_dt_diff: f64,
}

impl ParityStats {
    fn merge(self, o: Self) -> Self {
        Self {
            n_val: self.n_val + o.n_val,
            max_val_diff: self.max_val_diff.max(o.max_val_diff),
            n_moves: self.n_moves + o.n_moves,
            move_exact: self.move_exact + o.move_exact,
            move_near_ties: self.move_near_ties + o.move_near_ties,
            max_move_val_diff: self.max_move_val_diff.max(o.max_move_val_diff),
            n_cube: self.n_cube + o.n_cube,
            cube_offer_exact: self.cube_offer_exact + o.cube_offer_exact,
            cube_offer_near_ties: self.cube_offer_near_ties + o.cube_offer_near_ties,
            cube_resp_exact: self.cube_resp_exact + o.cube_resp_exact,
            cube_resp_near_ties: self.cube_resp_near_ties + o.cube_resp_near_ties,
            max_nd_diff: self.max_nd_diff.max(o.max_nd_diff),
            max_dt_diff: self.max_dt_diff.max(o.max_dt_diff),
        }
    }
}

fn open_pair(path: &Path, janowski: bool) -> (Engine, impl Fn() -> OracleBgcEngine + Sync) {
    let rs = if janowski {
        Engine::open_janowski(path).expect("open rust janowski engine")
    } else {
        Engine::open(path).expect("open rust engine")
    };
    let p = path.to_path_buf();
    let mk_oracle = move || {
        if janowski {
            OracleBgcEngine::open_janowski(&p).expect("open oracle janowski")
        } else {
            OracleBgcEngine::open(&p).expect("open oracle")
        }
    };
    (rs, mk_oracle)
}

// ── 1. 0-ply parity (2,000 positions across all 5 kinds) ─────────────

fn run_cubeless_0ply_parity(label: &str, bin_name: &str, check_prob5: bool) {
    let path = export_path(bin_name);
    let (rs, mk_oracle) = open_pair(&path, false);
    let pool = load_cubeless_pool(2000);

    let stats = pool
        .par_iter()
        .map_init(
            || (rs.new_scratch(), mk_oracle(), vec![0.0f32; MAX_PLAYS]),
            |(scratch, oracle, c_scores), case| {
                let mut st = ParityStats::default();
                let v_rs = rs.value(&case.board, None, false, scratch).unwrap();
                let v_c = oracle.value(&case.board, None, false) as f64;
                let vd = (v_rs - v_c).abs();
                assert!(
                    close_val(v_rs, v_c, TOL0),
                    "{label} 0-ply value mismatch: rs={v_rs} c={v_c} diff={vd}"
                );
                st.n_val += 1;
                st.max_val_diff = st.max_val_diff.max(vd);

                if check_prob5 {
                    let (p_rs, eq_rs) = rs.value_prob5(&case.board, scratch).unwrap();
                    let (p_c, eq_c) = oracle.value_prob5(&case.board).unwrap();
                    for k in 0..5 {
                        let pd = (p_rs[k] - p_c[k]).abs() as f64;
                        assert!(
                            pd <= TOL0,
                            "{label} 0-ply prob5[{k}] mismatch: rs={} c={} diff={pd}",
                            p_rs[k],
                            p_c[k]
                        );
                        st.max_val_diff = st.max_val_diff.max(pd);
                    }
                    let ed = (eq_rs - eq_c).abs() as f64;
                    assert!(
                        close_val(eq_rs as f64, eq_c as f64, TOL0),
                        "{label} 0-ply prob5 eq mismatch: rs={eq_rs} c={eq_c} diff={ed}"
                    );
                }

                let m_rs = rs
                    .best_move(&case.board, case.dice, None, 0, scratch)
                    .unwrap();
                let m_c = oracle
                    .best_move(&case.board, case.dice.0, case.dice.1, None, 0)
                    .unwrap();
                st.n_moves += 1;
                match (m_rs, m_c) {
                    (None, None) => st.move_exact += 1,
                    (Some(rm), Some(cm)) => {
                        let md = (rm.score - cm.value as f64).abs();
                        assert!(
                            close_val(rm.score, cm.value as f64, TOL0),
                            "{label} 0-ply move val mismatch: rs={} c={} diff={md}",
                            rm.score,
                            cm.value
                        );
                        st.max_move_val_diff = st.max_move_val_diff.max(md);
                        if rm.index == cm.index {
                            st.move_exact += 1;
                        } else {
                            let n = oracle
                                .score_moves(
                                    &case.board,
                                    case.dice.0,
                                    case.dice.1,
                                    None,
                                    0,
                                    c_scores,
                                    None,
                                )
                                .unwrap();
                            assert!(rm.index < n && cm.index < n);
                            let gap = (c_scores[rm.index] as f64 - c_scores[cm.index] as f64).abs();
                            assert!(
                                gap <= TOL0,
                                "{label} 0-ply move decision mismatch outside near-tie: rs_idx={} ({}) vs c_idx={} ({}) gap={gap}",
                                rm.index,
                                c_scores[rm.index],
                                cm.index,
                                c_scores[cm.index]
                            );
                            st.move_near_ties += 1;
                        }
                    }
                    other => panic!("{label} 0-ply pass mismatch: {other:?}"),
                }
                st
            },
        )
        .reduce(ParityStats::default, ParityStats::merge);

    eprintln!(
        "[{label} 0-ply] n_val={} max_val_diff={:.3e} | n_moves={} exact={} near_ties={} ({:.2}%) max_move_diff={:.3e}",
        stats.n_val,
        stats.max_val_diff,
        stats.n_moves,
        stats.move_exact,
        stats.move_near_ties,
        100.0 * (stats.move_near_ties as f64) / (stats.n_moves as f64),
        stats.max_move_val_diff
    );
    assert!(
        stats.move_near_ties * 100 <= stats.n_moves,
        "{label} 0-ply near-tie rate too high: {}/{}",
        stats.move_near_ties,
        stats.n_moves
    );
}

fn run_cubeful_0ply_parity(label: &str, bin_name: &str, janowski: bool, board_sanity: bool) {
    let path = export_path(bin_name);
    let (mut rs, mk_oracle_base) = open_pair(&path, janowski);
    if janowski {
        let mut cfg = *rs.config();
        cfg.board_sanity = board_sanity;
        rs.set_config(cfg).unwrap();
    }
    let mk_oracle = || {
        let mut o = mk_oracle_base();
        if janowski {
            o.set_janowski_opts(0.76, board_sanity).unwrap();
        }
        o
    };

    let (checker_pool, cube_pool) = load_cubeful_pools(2000, 2000);

    let chk_stats = checker_pool
        .par_iter()
        .map_init(
            || (rs.new_scratch(), mk_oracle(), vec![0.0f32; MAX_PLAYS]),
            |(scratch, oracle, c_scores), case| {
                let mut st = ParityStats::default();
                let bgc = case.cube.to_bgc();
                for &ica in &[false, true] {
                    if janowski && ica {
                        continue;
                    }
                    let v_rs = rs.value(&case.board, Some(case.cube), ica, scratch).unwrap();
                    let v_c = oracle.value(&case.board, Some(bgc), ica) as f64;
                    let vd = (v_rs - v_c).abs();
                    assert!(
                        close_val(v_rs, v_c, TOL0),
                        "{label} 0-ply value(ica={ica}) mismatch: rs={v_rs} c={v_c} diff={vd}"
                    );
                    st.n_val += 1;
                    st.max_val_diff = st.max_val_diff.max(vd);
                }

                if janowski {
                    let (p_rs, eq_rs) = rs.value_prob5(&case.board, scratch).unwrap();
                    let (p_c, eq_c) = oracle.value_prob5(&case.board).unwrap();
                    for k in 0..5 {
                        assert!(
                            ((p_rs[k] - p_c[k]).abs() as f64) <= TOL0,
                            "{label} 0-ply prob5[{k}] mismatch"
                        );
                    }
                    assert!(close_val(eq_rs as f64, eq_c as f64, TOL0));
                }

                let m_rs = rs
                    .best_move(&case.board, case.dice, Some(case.cube), 0, scratch)
                    .unwrap();
                let m_c = oracle
                    .best_move(&case.board, case.dice.0, case.dice.1, Some(bgc), 0)
                    .unwrap();
                st.n_moves += 1;
                match (m_rs, m_c) {
                    (None, None) => st.move_exact += 1,
                    (Some(rm), Some(cm)) => {
                        let md = (rm.score - cm.value as f64).abs();
                        assert!(
                            close_val(rm.score, cm.value as f64, TOL0),
                            "{label} 0-ply move val mismatch: rs={} c={} diff={md}",
                            rm.score,
                            cm.value
                        );
                        st.max_move_val_diff = st.max_move_val_diff.max(md);
                        if rm.index == cm.index {
                            st.move_exact += 1;
                        } else {
                            let _ = oracle
                                .score_moves(
                                    &case.board,
                                    case.dice.0,
                                    case.dice.1,
                                    Some(bgc),
                                    0,
                                    c_scores,
                                    None,
                                )
                                .unwrap();
                            let gap = (c_scores[rm.index] as f64 - c_scores[cm.index] as f64).abs();
                            assert!(
                                gap <= TOL0,
                                "{label} 0-ply move decision mismatch outside near-tie: rs={} ({}) c={} ({}) gap={gap}",
                                rm.index,
                                c_scores[rm.index],
                                cm.index,
                                c_scores[cm.index]
                            );
                            st.move_near_ties += 1;
                        }
                    }
                    other => panic!("{label} 0-ply pass mismatch: {other:?}"),
                }
                st
            },
        )
        .reduce(ParityStats::default, ParityStats::merge);

    let cube_stats = cube_pool
        .par_iter()
        .map_init(
            || (rs.new_scratch(), mk_oracle()),
            |(scratch, oracle), case| {
                let mut st = ParityStats::default();
                let bgc = case.cube.to_bgc();
                let (dbl_rs, ce_rs) = rs.offer_double(&case.board, case.cube, 0, scratch).unwrap();
                let (dbl_c, ce_c) = oracle.offer_double(&case.board, bgc, 0).unwrap();
                st.n_cube += 1;

                if case.cube.can_offer(case.board.turn) {
                    let nd_diff = (ce_rs.v_no_double - ce_c.v_no_double as f64).abs();
                    let dt_diff = (ce_rs.v_double_take - ce_c.v_double_take as f64).abs();
                    assert!(
                        close_val(ce_rs.v_no_double, ce_c.v_no_double as f64, TOL0),
                        "{label} 0-ply v_nd mismatch: rs={} c={} diff={nd_diff}",
                        ce_rs.v_no_double,
                        ce_c.v_no_double
                    );
                    assert!(
                        close_val(ce_rs.v_double_take, ce_c.v_double_take as f64, TOL0),
                        "{label} 0-ply v_dt mismatch: rs={} c={} diff={dt_diff}",
                        ce_rs.v_double_take,
                        ce_c.v_double_take
                    );
                    st.max_nd_diff = st.max_nd_diff.max(nd_diff);
                    st.max_dt_diff = st.max_dt_diff.max(dt_diff);
                }

                if dbl_rs == dbl_c {
                    st.cube_offer_exact += 1;
                } else {
                    assert!(
                        is_cube_near_tie(
                            ce_c.v_no_double as f64,
                            ce_c.v_double_take as f64,
                            TOL0
                        ),
                        "{label} 0-ply offer_double mismatch outside near-tie: rs={dbl_rs} c={dbl_c} nd={} dt={}",
                        ce_c.v_no_double,
                        ce_c.v_double_take
                    );
                    st.cube_offer_near_ties += 1;
                }

                // Respond with hint and without hint
                let take_rs_hint = rs
                    .respond_to_double(&case.board, case.cube, 0, Some(&ce_rs), scratch)
                    .unwrap();
                let take_rs_nohint = rs
                    .respond_to_double(&case.board, case.cube, 0, None, scratch)
                    .unwrap();
                let take_c_hint = oracle
                    .respond_to_double(&case.board, bgc, 0, Some(&ce_c))
                    .unwrap();
                let take_c_nohint = oracle.respond_to_double(&case.board, bgc, 0, None).unwrap();
                if case.cube.can_offer(case.board.turn) {
                    assert_eq!(take_rs_hint, take_rs_nohint);
                }
                if take_rs_nohint == take_c_nohint && take_rs_hint == take_c_hint {
                    st.cube_resp_exact += 1;
                } else {
                    assert!(
                        is_cube_near_tie(
                            ce_c.v_no_double as f64,
                            ce_c.v_double_take as f64,
                            TOL0
                        ),
                        "{label} 0-ply respond_to_double mismatch outside near-tie: rs=({take_rs_hint},{take_rs_nohint}) c=({take_c_hint},{take_c_nohint}) dt={}",
                        ce_c.v_double_take
                    );
                    st.cube_resp_near_ties += 1;
                }
                st
            },
        )
        .reduce(ParityStats::default, ParityStats::merge);

    eprintln!(
        "[{label} 0-ply] n_val={} max_val_diff={:.3e} | moves={}: exact={} near_ties={} ({:.2}%) max_m={:.3e} | cube={}: offer_nt={} resp_nt={} max_nd={:.3e} max_dt={:.3e}",
        chk_stats.n_val,
        chk_stats.max_val_diff,
        chk_stats.n_moves,
        chk_stats.move_exact,
        chk_stats.move_near_ties,
        100.0 * (chk_stats.move_near_ties as f64) / (chk_stats.n_moves as f64),
        chk_stats.max_move_val_diff,
        cube_stats.n_cube,
        cube_stats.cube_offer_near_ties,
        cube_stats.cube_resp_near_ties,
        cube_stats.max_nd_diff,
        cube_stats.max_dt_diff
    );
}

#[test]
fn phase2_0ply_all_five_kinds() {
    run_cubeless_0ply_parity("PROB", "dmp_512_512_256_256.bin", false);
    run_cubeless_0ply_parity("EQUITY", "cubeless_money_512_512_256_256.bin", false);
    run_cubeless_0ply_parity("PROB5", "cubeless_prob5_512_512_256_256.bin", true);
    run_cubeful_0ply_parity("CUBEFUL", "cubeful_money_512_512_256_256.bin", false, false);
    run_cubeful_0ply_parity(
        "PROB5JAN(sanity=on)",
        "cubeless_prob5_512_512_256_256.bin",
        true,
        true,
    );
    run_cubeful_0ply_parity(
        "PROB5JAN(sanity=off)",
        "cubeless_prob5_512_512_256_256.bin",
        true,
        false,
    );
}

// ── 2. 1-ply parity (200+ positions across all 5 kinds) ──────────────

fn run_cubeless_1ply_parity(label: &str, bin_name: &str, n_pos: usize) {
    let path = export_path(bin_name);
    let (rs, mk_oracle) = open_pair(&path, false);
    let pool = load_cubeless_pool(n_pos);

    let stats = pool
        .par_iter()
        .map_init(
            || (rs.new_scratch(), mk_oracle(), vec![0.0f32; MAX_PLAYS]),
            |(scratch, oracle, c_scores), case| {
                let mut st = ParityStats::default();
                let v1_rs = rs.value_1ply(&case.board, None, scratch).unwrap();
                let v1_c = oracle.value_1ply(&case.board, None) as f64;
                let vd = (v1_rs - v1_c).abs();
                assert!(
                    close_val(v1_rs, v1_c, TOL1),
                    "{label} 1-ply value_1ply mismatch: rs={v1_rs} c={v1_c} diff={vd}"
                );
                st.n_val += 1;
                st.max_val_diff = st.max_val_diff.max(vd);

                let m_rs = rs
                    .best_move(&case.board, case.dice, None, 1, scratch)
                    .unwrap();
                let m_c = oracle
                    .best_move(&case.board, case.dice.0, case.dice.1, None, 1)
                    .unwrap();
                st.n_moves += 1;
                match (m_rs, m_c) {
                    (None, None) => st.move_exact += 1,
                    (Some(rm), Some(cm)) => {
                        let md = (rm.score - cm.value as f64).abs();
                        assert!(
                            close_val(rm.score, cm.value as f64, TOL1),
                            "{label} 1-ply move val mismatch: rs={} c={} diff={md}",
                            rm.score,
                            cm.value
                        );
                        st.max_move_val_diff = st.max_move_val_diff.max(md);
                        if rm.index == cm.index {
                            st.move_exact += 1;
                        } else {
                            let _ = oracle
                                .score_moves(
                                    &case.board,
                                    case.dice.0,
                                    case.dice.1,
                                    None,
                                    1,
                                    c_scores,
                                    None,
                                )
                                .unwrap();
                            let gap = (c_scores[rm.index] as f64 - c_scores[cm.index] as f64).abs();
                            assert!(
                                gap <= TOL1,
                                "{label} 1-ply move mismatch outside near-tie: rs={} ({}) c={} ({}) gap={gap}",
                                rm.index,
                                c_scores[rm.index],
                                cm.index,
                                c_scores[cm.index]
                            );
                            st.move_near_ties += 1;
                        }
                    }
                    other => panic!("{label} 1-ply pass mismatch: {other:?}"),
                }
                st
            },
        )
        .reduce(ParityStats::default, ParityStats::merge);

    eprintln!(
        "[{label} 1-ply] n_val={} max_v1_diff={:.3e} | moves={}: exact={} near_ties={} ({:.2}%) max_m={:.3e}",
        stats.n_val,
        stats.max_val_diff,
        stats.n_moves,
        stats.move_exact,
        stats.move_near_ties,
        100.0 * (stats.move_near_ties as f64) / (stats.n_moves as f64),
        stats.max_move_val_diff
    );
}

fn run_cubeful_1ply_parity(
    label: &str,
    bin_name: &str,
    janowski: bool,
    board_sanity: bool,
    n_pos: usize,
) {
    let path = export_path(bin_name);
    let (mut rs, mk_oracle_base) = open_pair(&path, janowski);
    {
        let mut cfg = *rs.config();
        if janowski {
            cfg.board_sanity = board_sanity;
            // Match puretd_janowski.c:834 on n==1 single-move positions too.
            cfg.parity_select1_root = true;
        }
        rs.set_config(cfg).unwrap();
    }
    let mk_oracle = || {
        let mut o = mk_oracle_base();
        if janowski {
            o.set_janowski_opts(0.76, board_sanity).unwrap();
        }
        o
    };

    let (checker_pool, cube_pool) = load_cubeful_pools(n_pos, n_pos);

    let chk_stats = checker_pool
        .par_iter()
        .map_init(
            || (rs.new_scratch(), mk_oracle(), vec![0.0f32; MAX_PLAYS]),
            |(scratch, oracle, c_scores), case| {
                let mut st = ParityStats::default();
                let bgc = case.cube.to_bgc();

                let v1_rs = rs.value_1ply(&case.board, Some(case.cube), scratch).unwrap();
                let v1_c = oracle.value_1ply(&case.board, Some(bgc)) as f64;
                let vd = (v1_rs - v1_c).abs();
                assert!(
                    close_val(v1_rs, v1_c, TOL1),
                    "{label} 1-ply value_1ply mismatch: rs={v1_rs} c={v1_c} diff={vd}"
                );
                st.n_val += 1;
                st.max_val_diff = st.max_val_diff.max(vd);

                let m_rs = rs
                    .best_move(&case.board, case.dice, Some(case.cube), 1, scratch)
                    .unwrap();
                let m_c = oracle
                    .best_move(&case.board, case.dice.0, case.dice.1, Some(bgc), 1)
                    .unwrap();
                st.n_moves += 1;
                match (m_rs, m_c) {
                    (None, None) => st.move_exact += 1,
                    (Some(rm), Some(cm)) => {
                        let md = (rm.score - cm.value as f64).abs();
                        assert!(
                            close_val(rm.score, cm.value as f64, TOL1),
                            "{label} 1-ply move val mismatch: rs={} c={} diff={md}",
                            rm.score,
                            cm.value
                        );
                        st.max_move_val_diff = st.max_move_val_diff.max(md);
                        if rm.index == cm.index {
                            st.move_exact += 1;
                        } else {
                            let _ = oracle
                                .score_moves(
                                    &case.board,
                                    case.dice.0,
                                    case.dice.1,
                                    Some(bgc),
                                    1,
                                    c_scores,
                                    None,
                                )
                                .unwrap();
                            let gap = (c_scores[rm.index] as f64 - c_scores[cm.index] as f64).abs();
                            assert!(
                                gap <= TOL1,
                                "{label} 1-ply move mismatch outside near-tie: rs={} ({}) c={} ({}) gap={gap}",
                                rm.index,
                                c_scores[rm.index],
                                cm.index,
                                c_scores[cm.index]
                            );
                            st.move_near_ties += 1;
                        }
                    }
                    other => panic!("{label} 1-ply pass mismatch: {other:?}"),
                }
                st
            },
        )
        .reduce(ParityStats::default, ParityStats::merge);

    let cube_stats = cube_pool
        .par_iter()
        .map_init(
            || (rs.new_scratch(), mk_oracle()),
            |(scratch, oracle), case| {
                let mut st = ParityStats::default();
                let bgc = case.cube.to_bgc();
                let (dbl_rs, ce_rs) = rs.offer_double(&case.board, case.cube, 1, scratch).unwrap();
                let (dbl_c, ce_c) = oracle.offer_double(&case.board, bgc, 1).unwrap();
                st.n_cube += 1;

                if case.cube.can_offer(case.board.turn) {
                    let nd_diff = (ce_rs.v_no_double - ce_c.v_no_double as f64).abs();
                    let dt_diff = (ce_rs.v_double_take - ce_c.v_double_take as f64).abs();
                    assert!(
                        close_val(ce_rs.v_no_double, ce_c.v_no_double as f64, TOL1),
                        "{label} 1-ply v_nd mismatch: rs={} c={} diff={nd_diff}",
                        ce_rs.v_no_double,
                        ce_c.v_no_double
                    );
                    assert!(
                        close_val(ce_rs.v_double_take, ce_c.v_double_take as f64, TOL1),
                        "{label} 1-ply v_dt mismatch: rs={} c={} diff={dt_diff}",
                        ce_rs.v_double_take,
                        ce_c.v_double_take
                    );
                    st.max_nd_diff = st.max_nd_diff.max(nd_diff);
                    st.max_dt_diff = st.max_dt_diff.max(dt_diff);
                }

                if dbl_rs == dbl_c {
                    st.cube_offer_exact += 1;
                } else {
                    assert!(
                        is_cube_near_tie(
                            ce_c.v_no_double as f64,
                            ce_c.v_double_take as f64,
                            TOL1
                        ),
                        "{label} 1-ply offer_double mismatch outside near-tie: rs={dbl_rs} c={dbl_c} nd={} dt={}",
                        ce_c.v_no_double,
                        ce_c.v_double_take
                    );
                    st.cube_offer_near_ties += 1;
                }

                let take_rs = rs
                    .respond_to_double(&case.board, case.cube, 1, None, scratch)
                    .unwrap();
                let take_c = oracle.respond_to_double(&case.board, bgc, 1, None).unwrap();
                if take_rs == take_c {
                    st.cube_resp_exact += 1;
                } else {
                    assert!(
                        is_cube_near_tie(
                            ce_c.v_no_double as f64,
                            ce_c.v_double_take as f64,
                            TOL1
                        ),
                        "{label} 1-ply respond_to_double mismatch outside near-tie: rs={take_rs} c={take_c} dt={}",
                        ce_c.v_double_take
                    );
                    st.cube_resp_near_ties += 1;
                }
                st
            },
        )
        .reduce(ParityStats::default, ParityStats::merge);

    eprintln!(
        "[{label} 1-ply] n_v1={} max_v1={:.3e} | moves={}: exact={} near_ties={} ({:.2}%) max_m={:.3e} | cube={}: offer_nt={} resp_nt={} max_nd={:.3e} max_dt={:.3e}",
        chk_stats.n_val,
        chk_stats.max_val_diff,
        chk_stats.n_moves,
        chk_stats.move_exact,
        chk_stats.move_near_ties,
        100.0 * (chk_stats.move_near_ties as f64) / (chk_stats.n_moves as f64),
        chk_stats.max_move_val_diff,
        cube_stats.n_cube,
        cube_stats.cube_offer_near_ties,
        cube_stats.cube_resp_near_ties,
        cube_stats.max_nd_diff,
        cube_stats.max_dt_diff
    );
}

#[test]
fn phase2_1ply_all_five_kinds() {
    run_cubeless_1ply_parity("PROB", "dmp_512_512_256_256.bin", 200);
    run_cubeless_1ply_parity("EQUITY", "cubeless_money_512_512_256_256.bin", 200);
    run_cubeless_1ply_parity("PROB5", "cubeless_prob5_512_512_256_256.bin", 200);
    run_cubeful_1ply_parity(
        "CUBEFUL",
        "cubeful_money_512_512_256_256.bin",
        false,
        false,
        200,
    );
    run_cubeful_1ply_parity(
        "PROB5JAN(sanity=on)",
        "cubeless_prob5_512_512_256_256.bin",
        true,
        true,
        200,
    );
    run_cubeful_1ply_parity(
        "PROB5JAN(sanity=off)",
        "cubeless_prob5_512_512_256_256.bin",
        true,
        false,
        60,
    );
}

// ── 3. root_filter (bgc_set_search) parity ───────────────────────────

#[test]
fn phase2_root_filter_parity() {
    let cases = load_cubeless_pool(80);
    let (cf_cases, _) = load_cubeful_pools(80, 1);

    for &(label, bin, is_cubeful) in &[
        ("PROB", "dmp_512_512_256_256.bin", false),
        ("EQUITY", "cubeless_money_512_512_256_256.bin", false),
        ("PROB5", "cubeless_prob5_512_512_256_256.bin", false),
        ("CUBEFUL", "cubeful_money_512_512_256_256.bin", true),
    ] {
        let path = export_path(bin);
        for &thresh in &[0.08f32, 0.16f32] {
            let mut rs = Engine::open(&path).unwrap();
            let mut cfg = *rs.config();
            cfg.root_filter = MoveFilter::from_root_thresh(thresh).unwrap();
            cfg.parity_select1_root = true;
            rs.set_config(cfg).unwrap();

            let p_clone = path.clone();
            let mk_oracle = move || {
                let mut o = OracleBgcEngine::open(&p_clone).unwrap();
                o.set_search(Some(thresh)).unwrap();
                o
            };

            let (checked, single_survivors, max_diff) = (0..80usize)
                .into_par_iter()
                .map_init(
                    || (rs.new_scratch(), mk_oracle(), vec![0.0f32; MAX_PLAYS]),
                    |(scratch, oracle, c_scores), idx| {
                        let (board, dice, cube) = if is_cubeful {
                            let c = cf_cases[idx];
                            (c.board, c.dice, Some(c.cube))
                        } else {
                            let c = cases[idx];
                            (c.board, c.dice, None)
                        };
                        let bgc = cube.map(|c| c.to_bgc());
                        let moves = rs.analyze_moves(&board, dice, cube, 1, scratch).unwrap();
                        let n_c = oracle
                            .score_moves(&board, dice.0, dice.1, bgc, 1, c_scores, None)
                            .unwrap();
                        assert_eq!(moves.len(), n_c);
                        if n_c == 0 {
                            return (1usize, 0usize, 0.0f64);
                        }
                        let mut n_eval = 0usize;
                        let mut md = 0.0f64;
                        for m in &moves {
                            let cs = c_scores[m.index] as f64;
                            if m.evaluated {
                                n_eval += 1;
                                if !cs.is_nan() {
                                    let d = (m.score - cs).abs();
                                    assert!(
                                        close_val(m.score, cs, TOL1),
                                        "{label} root_thresh={thresh} idx={idx} cand={} mismatch: rs={} c={} diff={d}",
                                        m.index,
                                        m.score,
                                        cs
                                    );
                                    md = md.max(d);
                                }
                            } else {
                                assert!(m.score.is_nan());
                            }
                        }
                        (1, usize::from(n_eval == 1 && n_c > 1), md)
                    },
                )
                .reduce(
                    || (0, 0, 0.0),
                    |(a1, b1, c1), (a2, b2, c2)| (a1 + a2, b1 + b2, c1.max(c2)),
                );
            eprintln!(
                "[{label} root_filter={thresh}] checked={checked} single_survivors={single_survivors} max_diff={max_diff:.3e}"
            );
        }
    }

    // Verify parity_select1_root rejects root_filter on Prob5Jan (matching bgc_set_search).
    let p5 = export_path("cubeless_prob5_512_512_256_256.bin");
    let mut jan = Engine::open_janowski(&p5).unwrap();
    let mut cfg = *jan.config();
    cfg.root_filter = MoveFilter::from_root_thresh(0.10).unwrap();
    cfg.parity_select1_root = true;
    assert!(jan.set_config(cfg).is_err());
}

// ── 4. Edge cases & 0-ULP expand21 dedup equivalence ─────────────────

#[test]
fn phase2_edge_cases_and_dedup_equivalence() {
    let models: &[(&str, &str, bool)] = &[
        ("PROB", "dmp_512_512_256_256.bin", false),
        ("EQUITY", "cubeless_money_512_512_256_256.bin", false),
        ("PROB5", "cubeless_prob5_512_512_256_256.bin", false),
        ("CUBEFUL", "cubeful_money_512_512_256_256.bin", false),
        ("PROB5JAN", "cubeless_prob5_512_512_256_256.bin", true),
    ];

    let cubes = [
        CubeState::new(CubeOwner::Centered, 1, true),
        CubeState::new(CubeOwner::Centered, 1, false),
        CubeState::new(CubeOwner::White, 2, true),
        CubeState::new(CubeOwner::Black, 2, false),
    ];

    let edge_cases: Vec<(&str, BoardState, (i32, i32))> = vec![
        ("dance", dance_state(), (3, 4)),
        ("dance_double", dance_state(), (6, 6)),
        ("closed_board_42", closed_board_state(), (4, 2)),
        ("closed_board_11", closed_board_state(), (1, 1)),
        ("partial_bar_52", partial_bar_entry_state(), (5, 2)), // dances on 5-2
        ("partial_bar_63", partial_bar_entry_state(), (6, 3)), // enters on 6-3
        ("terminal_bg", bearoff_bg_state(), (2, 1)),
        ("terminal_gammon", bearoff_gammon_state(), (6, 5)),
        ("terminal_single", bearoff_race_state(), (6, 3)),
        ("initial", BoardState::initial(), (3, 1)),
    ];

    let mut total_checks = 0usize;
    let mut dedup_checks = 0usize;

    for &(label, bin, janowski) in models {
        let path = export_path(bin);
        let (mut rs, mk_oracle) = open_pair(&path, janowski);
        if janowski {
            let mut cfg = *rs.config();
            cfg.parity_select1_root = true;
            rs.set_config(cfg).unwrap();
        }
        let mut oracle = mk_oracle();
        let mut scratch = rs.new_scratch();
        let is_cf = rs.mode().is_cubeful();

        for &(name, board, dice) in &edge_cases {
            let cube_list: &[Option<CubeState>] = if is_cf {
                &[
                    Some(cubes[0]),
                    Some(cubes[1]),
                    Some(cubes[2]),
                    Some(cubes[3]),
                ]
            } else {
                &[None]
            };

            for &cube in cube_list {
                let bgc = cube.map(|c| c.to_bgc());

                // 0-ULP expand21 dedup equivalence on W(board, cube, 1).
                let w_dedup = rs
                    .eval_post_cube_with_dedup(&board, cube, 1, true, &mut scratch)
                    .unwrap();
                let w_raw = rs
                    .eval_post_cube_with_dedup(&board, cube, 1, false, &mut scratch)
                    .unwrap();
                assert_eq!(
                    w_dedup.to_bits(),
                    w_raw.to_bits(),
                    "{label} {name} cube={cube:?}: dedup ({w_dedup}) != raw ({w_raw})"
                );
                dedup_checks += 1;

                // 1-ply value parity
                let v1_rs = rs.value_1ply(&board, cube, &mut scratch).unwrap();
                let v1_c = oracle.value_1ply(&board, bgc) as f64;
                assert!(
                    close_val(v1_rs, v1_c, TOL1),
                    "{label} {name} cube={cube:?} value_1ply mismatch: rs={v1_rs} c={v1_c}"
                );
                total_checks += 1;

                // 0-ply and 1-ply best_move parity (including dance forced pass!)
                for plies in [0u8, 1u8] {
                    let tol = if plies == 0 { TOL0 } else { TOL1 };
                    let m_rs = rs
                        .best_move(&board, dice, cube, plies, &mut scratch)
                        .unwrap();
                    let m_c = oracle
                        .best_move(&board, dice.0, dice.1, bgc, plies as i32)
                        .unwrap();
                    match (m_rs, m_c) {
                        (None, None) => {}
                        (Some(rm), Some(cm)) => {
                            assert!(
                                close_val(rm.score, cm.value as f64, tol),
                                "{label} {name} plies={plies} cube={cube:?} move val mismatch: rs={} c={}",
                                rm.score,
                                cm.value
                            );
                            if rm.index != cm.index {
                                let mut c_scores = vec![0.0f32; MAX_PLAYS];
                                oracle
                                    .score_moves(
                                        &board,
                                        dice.0,
                                        dice.1,
                                        bgc,
                                        plies as i32,
                                        &mut c_scores,
                                        None,
                                    )
                                    .unwrap();
                                let gap =
                                    (c_scores[rm.index] as f64 - c_scores[cm.index] as f64).abs();
                                assert!(
                                    gap <= tol,
                                    "{label} {name} plies={plies} move mismatch: rs={} c={} gap={gap}",
                                    rm.index,
                                    cm.index
                                );
                            }
                        }
                        other => panic!("{label} {name} plies={plies} pass mismatch: {other:?}"),
                    }
                    total_checks += 1;
                }

                // Cube offer & response parity on cubeful modes
                if let Some(c) = cube {
                    let bgc_c = c.to_bgc();
                    for plies in [0u8, 1u8] {
                        let tol = if plies == 0 { TOL0 } else { TOL1 };
                        let (dbl_rs, ce_rs) =
                            rs.offer_double(&board, c, plies, &mut scratch).unwrap();
                        let (dbl_c, ce_c) =
                            oracle.offer_double(&board, bgc_c, plies as i32).unwrap();
                        if c.can_offer(board.turn) {
                            assert!(close_val(ce_rs.v_no_double, ce_c.v_no_double as f64, tol));
                            assert!(close_val(
                                ce_rs.v_double_take,
                                ce_c.v_double_take as f64,
                                tol
                            ));
                        }
                        if dbl_rs != dbl_c {
                            assert!(is_cube_near_tie(
                                ce_c.v_no_double as f64,
                                ce_c.v_double_take as f64,
                                tol
                            ));
                        }
                        let take_rs = rs
                            .respond_to_double(&board, c, plies, None, &mut scratch)
                            .unwrap();
                        let take_c = oracle
                            .respond_to_double(&board, bgc_c, plies as i32, None)
                            .unwrap();
                        if take_rs != take_c {
                            assert!(is_cube_near_tie(
                                ce_c.v_no_double as f64,
                                ce_c.v_double_take as f64,
                                tol
                            ));
                        }
                        total_checks += 1;
                    }
                }
            }
        }
    }

    // Explicit terminal check: Jacoby centered collapses gammon & backgammon terminals to 1.0,
    // whereas owned cube or jacoby=false preserves 2.0 / 3.0. Also verify clamp_cubeful_leaves
    // bounds non-terminal MLP outputs to [-1.0, +1.0] under centered-Jacoby.
    let cf_path = export_path("cubeful_money_512_512_256_256.bin");
    let cf = Engine::open(&cf_path).unwrap();
    let mut sc = cf.new_scratch();
    let moves_jac = cf
        .analyze_moves(
            &bearoff_bg_state(),
            (2, 1),
            Some(CubeState::new(CubeOwner::Centered, 1, true)),
            0,
            &mut sc,
        )
        .unwrap();
    let term_jac = moves_jac
        .iter()
        .find(|m| m.play.resulting_state.is_game_over())
        .expect("bearoff_bg_state (2,1) has terminal play");
    assert_eq!(term_jac.score, 1.0);

    let mut cf_clamped = Engine::open(&cf_path).unwrap();
    let mut clamped_cfg = *cf_clamped.config();
    clamped_cfg.clamp_cubeful_leaves = true;
    cf_clamped.set_config(clamped_cfg).unwrap();
    let best_clamped = cf_clamped
        .best_move(
            &bearoff_bg_state(),
            (2, 1),
            Some(CubeState::new(CubeOwner::Centered, 1, true)),
            0,
            &mut sc,
        )
        .unwrap()
        .unwrap();
    assert!(best_clamped.score <= 1.0);

    let moves_nojac = cf
        .analyze_moves(
            &bearoff_bg_state(),
            (2, 1),
            Some(CubeState::new(CubeOwner::Centered, 1, false)),
            0,
            &mut sc,
        )
        .unwrap();
    let term_nojac = moves_nojac
        .iter()
        .find(|m| m.play.resulting_state.is_game_over())
        .expect("bearoff_bg_state (2,1) has terminal play");
    assert_eq!(term_nojac.score, 3.0);

    let moves_owned = cf
        .analyze_moves(
            &bearoff_gammon_state(),
            (6, 5),
            Some(CubeState::new(CubeOwner::White, 2, true)),
            1,
            &mut sc,
        )
        .unwrap();
    let term_owned = moves_owned
        .iter()
        .find(|m| m.play.resulting_state.is_game_over())
        .expect("bearoff_gammon_state (6,5) has terminal play");
    assert_eq!(term_owned.score, 2.0);

    // Explicitly check dance_state returns None on best_move.
    assert!(cf
        .best_move(
            &dance_state(),
            (3, 4),
            Some(CubeState::default()),
            1,
            &mut sc
        )
        .unwrap()
        .is_none());

    eprintln!("[edge_cases + dedup] total_checks={total_checks} dedup_0ulp_checks={dedup_checks}");
}

// ── 5. Bearoff parity (auto-runs when local-exports/bg_bearoff_c.bin exists) ──

#[test]
fn phase2_bearoff_oracle_parity() {
    let bo_path = export_path("bg_bearoff_c.bin");
    if !bo_path.exists() {
        eprintln!(
            "[bearoff parity] skipping: {} not present yet",
            bo_path.display()
        );
        return;
    }

    let tables = Arc::new(BearoffTables::open(&bo_path).expect("open C bg_bearoff_c.bin"));
    let store: Arc<dyn BearoffLookup> =
        Arc::new(BearoffStore::open(&bo_path).expect("open Rust BearoffStore"));

    // Load all 76 gnubg two-sided bearoff fixture cases.
    let fix_path = repo_root().join("tests").join("bearoff_gnubg_ts.json");
    let fix_data = std::fs::read_to_string(&fix_path).expect("read bearoff_gnubg_ts.json");
    let fix: BearoffFixtureFile = serde_json::from_str(&fix_data).expect("parse bearoff fixture");
    assert_eq!(fix.cases.len(), 76);

    let mut positions: Vec<(BoardState, CubeState, (i32, i32))> = fix
        .cases
        .iter()
        .map(|c| {
            (
                BoardState {
                    points: c.points,
                    bar: [0, 0],
                    off: c.off,
                    turn: c.turn,
                },
                CubeState::new(CubeOwner::from_c(c.cube_owner).unwrap(), c.cube_value, true),
                (c.dice[0], c.dice[1]),
            )
        })
        .collect();

    // Add hazard-tier (9..13 checkers), gammon-possible bearoffs (off == 0), and
    // 1-ply / 2-ply transition-to-bearoff positions (exercises group-0 vs group-1 tie-break!).
    let extra: Vec<(BoardState, (i32, i32))> = vec![
        // Hazard tier (9 vs 9, 11 vs 10)
        (
            make_home_state([2, 2, 2, 1, 1, 1], [2, 2, 1, 2, 1, 1], WHITE, &[]),
            (5, 3),
        ),
        (
            make_home_state([3, 2, 2, 2, 1, 1], [2, 2, 2, 2, 1, 1], BLACK, &[]),
            (6, 4),
        ),
        // Gammon-possible bearoffs (one side has 15 checkers home, off == 0)
        (
            make_home_state([3, 3, 3, 2, 2, 2], [1, 1, 1, 0, 0, 0], WHITE, &[]),
            (4, 2),
        ),
        (
            make_home_state([1, 1, 1, 0, 0, 0], [3, 3, 3, 2, 2, 2], BLACK, &[]),
            (6, 5),
        ),
        // 1-ply to bearoff (WHITE has 1 checker on 7-pt)
        (
            make_home_state(
                [0, 0, 0, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
                WHITE,
                &[(WHITE, 7, 1)],
            ),
            (2, 1),
        ),
        // 2-ply to bearoff (BLACK to move, WHITE on 7-pt)
        (
            make_home_state(
                [1, 1, 1, 0, 0, 0],
                [0, 0, 0, 0, 0, 0],
                BLACK,
                &[(WHITE, 7, 1)],
            ),
            (5, 3),
        ),
        // Mixed group-0 and group-1 candidates (WHITE checker on 10-pt: 6-5 brings it home, 2-1 doesn't)
        (
            make_home_state(
                [1, 1, 0, 0, 0, 0],
                [2, 1, 1, 0, 0, 0],
                WHITE,
                &[(WHITE, 10, 1)],
            ),
            (5, 2),
        ),
    ];

    for (b, dice) in extra {
        for &owner in &[CubeOwner::Centered, CubeOwner::White, CubeOwner::Black] {
            for &jacoby in &[true, false] {
                positions.push((b, CubeState::new(owner, 1, jacoby), dice));
            }
        }
    }

    // Test CUBEFUL + bearoff (hazard=true and hazard=false) and PROB5JAN + bearoff
    let configs: &[(&str, &str, bool, bool)] = &[
        (
            "CUBEFUL+bo(haz=on)",
            "cubeful_money_512_512_256_256.bin",
            false,
            true,
        ),
        (
            "CUBEFUL+bo(haz=off)",
            "cubeful_money_512_512_256_256.bin",
            false,
            false,
        ),
        (
            "PROB5JAN+bo",
            "cubeless_prob5_512_512_256_256.bin",
            true,
            true,
        ),
    ];

    for &(label, bin, janowski, hazard) in configs {
        let path = export_path(bin);
        let mut rs = if janowski {
            Engine::open_janowski(&path).unwrap()
        } else {
            Engine::open(&path).unwrap()
        };
        rs.set_bearoff(Some(Arc::clone(&store)));
        let mut cfg = *rs.config();
        cfg.bearoff_hazard = hazard;
        if janowski {
            cfg.parity_select1_root = true;
        }
        rs.set_config(cfg).unwrap();

        let p_clone = path.clone();
        let t_clone = Arc::clone(&tables);
        let mk_oracle = move || {
            let mut o = if janowski {
                OracleBgcEngine::open_janowski(&p_clone).unwrap()
            } else {
                OracleBgcEngine::open(&p_clone).unwrap()
            };
            o.set_bearoff(Some(Arc::clone(&t_clone))).unwrap();
            if !janowski {
                o.set_bearoff_hazard(hazard).unwrap();
            }
            o
        };

        let stats = positions
            .par_iter()
            .map_init(
                || (rs.new_scratch(), mk_oracle(), vec![0.0f32; MAX_PLAYS]),
                |(scratch, oracle, c_scores), &(board, cube, dice)| {
                    let mut st = ParityStats::default();
                    let bgc = cube.to_bgc();

                    // 0-ply value (Prob5Jan uses bearoff in bgc_value)
                    let v0_rs = rs.value(&board, Some(cube), false, scratch).unwrap();
                    let v0_c = oracle.value(&board, Some(bgc), false) as f64;
                    assert!(
                        close_val(v0_rs, v0_c, TOL0),
                        "{label} v0 mismatch: rs={v0_rs} c={v0_c}"
                    );

                    // 1-ply value
                    let v1_rs = rs.value_1ply(&board, Some(cube), scratch).unwrap();
                    let v1_c = oracle.value_1ply(&board, Some(bgc)) as f64;
                    let vd = (v1_rs - v1_c).abs();
                    assert!(
                        close_val(v1_rs, v1_c, TOL1),
                        "{label} v1 mismatch: rs={v1_rs} c={v1_c} diff={vd}"
                    );
                    st.n_val += 1;
                    st.max_val_diff = st.max_val_diff.max(vd);

                    for plies in [0u8, 1u8] {
                        let tol = if plies == 0 { TOL0 } else { TOL1 };

                        // Checker move
                        let m_rs = rs.best_move(&board, dice, Some(cube), plies, scratch).unwrap();
                        let m_c = oracle
                            .best_move(&board, dice.0, dice.1, Some(bgc), plies as i32)
                            .unwrap();
                        st.n_moves += 1;
                        match (m_rs, m_c) {
                            (None, None) => st.move_exact += 1,
                            (Some(rm), Some(cm)) => {
                                let md = (rm.score - cm.value as f64).abs();
                                assert!(
                                    close_val(rm.score, cm.value as f64, tol),
                                    "{label} plies={plies} move val mismatch: rs={} c={} diff={md}",
                                    rm.score,
                                    cm.value
                                );
                                st.max_move_val_diff = st.max_move_val_diff.max(md);
                                if rm.index == cm.index {
                                    st.move_exact += 1;
                                } else {
                                    oracle
                                        .score_moves(
                                            &board,
                                            dice.0,
                                            dice.1,
                                            Some(bgc),
                                            plies as i32,
                                            c_scores,
                                            None,
                                        )
                                        .unwrap();
                                    let gap =
                                        (c_scores[rm.index] as f64 - c_scores[cm.index] as f64)
                                            .abs();
                                    assert!(
                                        gap <= tol,
                                        "{label} plies={plies} move mismatch: rs={} ({}) c={} ({}) gap={gap}",
                                        rm.index,
                                        c_scores[rm.index],
                                        cm.index,
                                        c_scores[cm.index]
                                    );
                                    st.move_near_ties += 1;
                                }
                            }
                            other => panic!("{label} plies={plies} pass mismatch: {other:?}"),
                        }

                        // Cube offer & respond
                        let (dbl_rs, ce_rs) =
                            rs.offer_double(&board, cube, plies, scratch).unwrap();
                        let (dbl_c, ce_c) =
                            oracle.offer_double(&board, bgc, plies as i32).unwrap();
                        st.n_cube += 1;
                        if cube.can_offer(board.turn) {
                            let nd_d = (ce_rs.v_no_double - ce_c.v_no_double as f64).abs();
                            let dt_d = (ce_rs.v_double_take - ce_c.v_double_take as f64).abs();
                            assert!(
                                close_val(ce_rs.v_no_double, ce_c.v_no_double as f64, tol),
                                "{label} plies={plies} nd mismatch: rs={} c={}",
                                ce_rs.v_no_double,
                                ce_c.v_no_double
                            );
                            assert!(
                                close_val(ce_rs.v_double_take, ce_c.v_double_take as f64, tol),
                                "{label} plies={plies} dt mismatch: rs={} c={}",
                                ce_rs.v_double_take,
                                ce_c.v_double_take
                            );
                            st.max_nd_diff = st.max_nd_diff.max(nd_d);
                            st.max_dt_diff = st.max_dt_diff.max(dt_d);
                        }
                        if dbl_rs == dbl_c {
                            st.cube_offer_exact += 1;
                        } else {
                            assert!(is_cube_near_tie(
                                ce_c.v_no_double as f64,
                                ce_c.v_double_take as f64,
                                tol
                            ));
                            st.cube_offer_near_ties += 1;
                        }
                        let take_rs = rs
                            .respond_to_double(&board, cube, plies, None, scratch)
                            .unwrap();
                        let take_c = oracle
                            .respond_to_double(&board, bgc, plies as i32, None)
                            .unwrap();
                        if take_rs == take_c {
                            st.cube_resp_exact += 1;
                        } else {
                            assert!(is_cube_near_tie(
                                ce_c.v_no_double as f64,
                                ce_c.v_double_take as f64,
                                tol
                            ));
                            st.cube_resp_near_ties += 1;
                        }
                    }
                    st
                },
            )
            .reduce(ParityStats::default, ParityStats::merge);

        eprintln!(
            "[{label}] pos={} max_v1={:.3e} | moves={}: exact={} nt={} max_m={:.3e} | cube={}: offer_nt={} resp_nt={} max_nd={:.3e} max_dt={:.3e}",
            positions.len(),
            stats.max_val_diff,
            stats.n_moves,
            stats.move_exact,
            stats.move_near_ties,
            stats.max_move_val_diff,
            stats.n_cube,
            stats.cube_offer_near_ties,
            stats.cube_resp_near_ties,
            stats.max_nd_diff,
            stats.max_dt_diff
        );
    }

    // Also verify Prob5 with prob5_bearoff=true routes TIER_TS to exact ts_win_prob!
    let p5_path = export_path("cubeless_prob5_512_512_256_256.bin");
    let mut p5 = Engine::open(&p5_path).unwrap();
    p5.set_bearoff(Some(Arc::clone(&store)));
    let mut cfg = *p5.config();
    cfg.prob5_bearoff = true;
    p5.set_config(cfg).unwrap();
    let mut sc = p5.new_scratch();
    for c in &fix.cases[..20] {
        let board = BoardState {
            points: c.points,
            bar: [0, 0],
            off: c.off,
            turn: c.turn,
        };
        let p_ts = tables.ts_win_prob(&board).unwrap().unwrap();
        let want = 2.0 * p_ts - 1.0;
        let got0 = p5.eval_post_cube(&board, None, 0, &mut sc).unwrap();
        let got1 = p5.eval_post_cube(&board, None, 1, &mut sc).unwrap();
        assert!((got0 - want).abs() < 1e-12);
        assert!((got1 - want).abs() < 1e-12);
    }
}

#[test]
fn dice_values_oracle_parity() {
    // Verify Engine::dice_values matches bgc_dice_values across cubeful, cubeless equity,
    // and prob5 money models, and verify weighted sum equals value_1ply.
    let cubeless_pool = load_cubeless_pool(100);
    for (label, bin) in [
        ("equity", "cubeless_money_512_512_256_256.bin"),
        ("prob5", "cubeless_prob5_512_512_256_256.bin"),
    ] {
        let path = export_path(bin);
        let (rs, mk_oracle) = open_pair(&path, false);
        let mut sc = rs.new_scratch();
        let mut oracle = mk_oracle();
        let mut max_diff = 0.0f64;
        for case in &cubeless_pool {
            let dv_rs = rs.dice_values(&case.board, None, &mut sc).unwrap();
            let dv_c = oracle.dice_values(&case.board, None).unwrap();
            for k in 0..21 {
                let d = (dv_rs[k] - dv_c[k]).abs();
                max_diff = max_diff.max(d);
                assert!(
                    close_val(dv_rs[k], dv_c[k], TOL0),
                    "{label} dice_values[{k}] mismatch: rs={} c={} diff={d}",
                    dv_rs[k],
                    dv_c[k]
                );
            }
            let weighted: f64 = dv_rs
                .iter()
                .zip(puretd_search::DICE_WEIGHTS.iter())
                .map(|(v, w)| v * w)
                .sum();
            let v1 = rs.value_1ply(&case.board, None, &mut sc).unwrap();
            assert!(
                (weighted - v1).abs() < 1e-12,
                "{label} weighted dice_values ({weighted}) != value_1ply ({v1})"
            );
        }
        eprintln!(
            "[{label} dice_values] n={} max_diff={:.3e}",
            cubeless_pool.len(),
            max_diff
        );
    }

    let (cf_pool, _) = load_cubeful_pools(100, 1);
    let cf_path = export_path("cubeful_money_512_512_256_256.bin");
    let (rs_cf, mk_oracle_cf) = open_pair(&cf_path, false);
    let mut sc_cf = rs_cf.new_scratch();
    let mut oracle_cf = mk_oracle_cf();
    let mut max_cf_diff = 0.0f64;
    for case in &cf_pool {
        let dv_rs = rs_cf
            .dice_values(&case.board, Some(case.cube), &mut sc_cf)
            .unwrap();
        let dv_c = oracle_cf
            .dice_values(&case.board, Some(case.cube.to_bgc()))
            .unwrap();
        for k in 0..21 {
            let d = (dv_rs[k] - dv_c[k]).abs();
            max_cf_diff = max_cf_diff.max(d);
            assert!(
                close_val(dv_rs[k], dv_c[k], TOL0),
                "cubeful dice_values[{k}] mismatch: rs={} c={} diff={d}",
                dv_rs[k],
                dv_c[k]
            );
        }
        let weighted: f64 = dv_rs
            .iter()
            .zip(puretd_search::DICE_WEIGHTS.iter())
            .map(|(v, w)| v * w)
            .sum();
        let v1 = rs_cf
            .value_1ply(&case.board, Some(case.cube), &mut sc_cf)
            .unwrap();
        assert!(
            (weighted - v1).abs() < 1e-12,
            "cubeful weighted dice_values ({weighted}) != value_1ply ({v1})"
        );
    }
    eprintln!(
        "[cubeful dice_values] n={} max_diff={:.3e}",
        cf_pool.len(),
        max_cf_diff
    );
}
