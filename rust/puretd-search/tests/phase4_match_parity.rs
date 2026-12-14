//! Phase 4 Match-Play Search (`prob5` + MET + Janowski at 0–2 ply) Parity & Invariant Gate.
//!
//! Validates:
//! 1. DMP (`1a-1a`) exact identity: match `0, 1, 2`-ply MWC equals cubeless `prob5` `p_w`
//!    expectimax within `1e-12` (both `Exact` and filtered `top_k`).
//! 2. Dead-cube exact identity: with `x = 0.0`, `CubeLevels::None`, and Crawford / dead cube
//!    (`c >= max(a, b)`), match `0, 1, 2`-ply MWC equals exact MET expectation of `prob5`
//!    5-outcome probabilities within `1e-12`.
//! 3. Score matrix & tactical divergence across `1a-1a`, `2a-1a` (Crawford vs post-Crawford
//!    trailer auto-double / free drop), `1a-2a` (post-Crawford leader cannot double), `3a-1a`,
//!    `3a-3a`, `4a-2a` (gammon-go) vs `2a-4a` (gammon-save), `5a-3a`, `7a-5a`, `9a-7a`, `15a-15a`.
//! 4. Match-safe bearoff spy test: panics if `race_equity` or `race_cube_values` is ever called;
//!    verifies `0, 1, 2`-ply succeeds on `TIER_TS`, `TIER_HAZ`, and gammon-possible bearoffs using
//!    only `ts_win_prob` / `exact_probs5`.
//! 5. Two-sided bearoff recurrence (`exact`, `bearoff_leaves_only = true`, `d = 1, 2`) at DMP
//!    (`1a-1a`) and Crawford (`3a-1a`) within `1e-5`.
//! 6. Bit-exact `d = 2` invariants:
//!    - Cache ON (32 MB) == Cache OFF (0 MB): 0 ULP across multiple scores (`5a-3a` c=1/2, etc.).
//!    - 1 thread == 10 threads: 0 ULP across moves, cubes, `W`, and `V`.
//!    - Symmetry (mirror board + swap turn): 0.0 diff for moves and cubes.
//!    - Custom MET cache isolation via `with_met`.
//! 7. Unsupported mode errors, streaming `1 -> 2` ply on calling thread, and `CancelToken`
//!    cancellation (pre-cancelled and mid-search).
//! 8. M4 Pro 10-P-core match latency check: `analysis-2ply` moves (`<= 0.20 s`) and cube
//!    (`<= 0.08 s`) on 20 fixed-pool positions at `5a-3a` centered cube.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant};

use puretd_nn::CubePerspective;
use puretd_search::{
    match_dead_mwc, mwc_to_emg_unit, AnalysisPreset, BearoffLookup, BearoffScratch, BearoffStore,
    BearoffTier, CancelToken, CubeLevels, Engine, MatchContext, MatchCubeOwner, MatchEquityTable,
    MoveFilter, SearchError, DICE_PAIRS, DICE_WEIGHTS,
};
use puretd_sys::{get_legal_plays, BoardState, Play, MAX_PLAYS, WHITE};
use serde::Deserialize;

const TOL_EXACT_ID: f64 = 1e-12;
const TOL_BEAROFF_REC: f64 = 1e-5;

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
struct PoolCase {
    board: BoardState,
    dice: (i32, i32),
}

fn load_fixed_pool() -> Vec<PoolCase> {
    let raw = std::fs::read_to_string(bench_path("fixedpool_positions.json"))
        .expect("read fixedpool_positions.json");
    let parsed: CubelessPoolFile = serde_json::from_str(&raw).expect("parse fixedpool");
    parsed
        .positions
        .into_iter()
        .map(|p| PoolCase {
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

#[derive(Deserialize)]
struct GnubgTsFile {
    cases: Vec<GnubgTsCase>,
}

#[derive(Deserialize)]
struct GnubgTsCase {
    points: [i32; 24],
    off: [i32; 2],
    turn: i32,
}

fn load_ts_bearoff_boards() -> Vec<BoardState> {
    let raw = std::fs::read_to_string(repo_root().join("tests").join("bearoff_gnubg_ts.json"))
        .expect("read bearoff_gnubg_ts.json");
    let parsed: GnubgTsFile = serde_json::from_str(&raw).expect("parse bearoff_gnubg_ts.json");
    parsed
        .cases
        .into_iter()
        .map(|c| BoardState {
            points: c.points,
            bar: [0, 0],
            off: c.off,
            turn: c.turn,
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

/// Construct a `TIER_HAZ` bearoff board (all checkers in home board, both `off > 0`, `> 8` checkers/side).
fn sample_haz_bearoff_board() -> BoardState {
    let mut points = [0i32; 24];
    // WHITE home board: points 0..6 (12 checkers, off=3)
    points[0] = 2;
    points[1] = 2;
    points[2] = 2;
    points[3] = 2;
    points[4] = 2;
    points[5] = 2;
    // BLACK home board: points 18..24 (12 checkers, off=3)
    points[18] = -2;
    points[19] = -2;
    points[20] = -2;
    points[21] = -2;
    points[22] = -2;
    points[23] = -2;
    BoardState {
        points,
        bar: [0, 0],
        off: [3, 3],
        turn: WHITE,
    }
}

/// Construct a gammon-possible bearoff board (all 15 checkers in home board, `off = [0, 0]`).
fn sample_gammon_bearoff_board() -> BoardState {
    let mut points = [0i32; 24];
    // WHITE home board: 15 checkers, 0 off (farther back -> gammon-vulnerable)
    points[2] = 2;
    points[3] = 3;
    points[4] = 5;
    points[5] = 5;
    // BLACK home board: 15 checkers, 0 off (closer to bearing off)
    points[23] = -4;
    points[22] = -4;
    points[21] = -4;
    points[20] = -3;
    BoardState {
        points,
        bar: [0, 0],
        off: [0, 0],
        turn: WHITE,
    }
}

/// Independent dead-cube (or DMP) expectimax reference built directly from `Engine::value_prob5`
/// + `get_legal_plays` + `match_dead_mwc` (zero shared search code with `match_engine.rs`).
fn ref_dead_mwc(
    engine: &Engine,
    board: &BoardState,
    ctx: MatchContext,
    met: &MatchEquityTable,
    plies: u8,
    level1_filter: MoveFilter,
) -> f64 {
    let mut scratch = engine.new_scratch();
    if board.is_game_over() {
        let gr = board.game_result();
        return if board.winner() == Some(board.turn) {
            ctx.terminal_win_mwc(gr, met)
        } else {
            ctx.terminal_loss_mwc(gr, met)
        };
    }
    if plies == 0 {
        let (p32, _) = engine.value_prob5(board, &mut scratch).expect("prob5");
        let p = [
            p32[0] as f64,
            p32[1] as f64,
            p32[2] as f64,
            p32[3] as f64,
            p32[4] as f64,
        ];
        return match_dead_mwc(&p, &ctx, met);
    }

    let mut plays = vec![Play::default(); MAX_PLAYS];
    let opp_ctx = ctx.flipped();
    let mut total = 0.0f64;

    for (r, &(d1, d2)) in DICE_PAIRS.iter().enumerate() {
        let n = get_legal_plays(board, d1, d2, &mut plays);
        let roll_best = if n == 0 {
            let pass = board.switched_turn();
            1.0 - ref_dead_mwc(engine, &pass, opp_ctx, met, plies - 1, level1_filter)
        } else if plies == 1 {
            let mut best = f64::NEG_INFINITY;
            for play in &plays[..n] {
                let rs = play.resulting_state;
                let v = if rs.is_game_over() {
                    ctx.terminal_win_mwc(rs.game_result(), met)
                } else {
                    1.0 - ref_dead_mwc(engine, &rs, opp_ctx, met, 0, level1_filter)
                };
                if v > best {
                    best = v;
                }
            }
            best
        } else {
            // plies >= 2: screen non-terminals at 0-ply, apply level1_filter, recurse on kept.
            let mut scores0 = vec![0.0f64; n];
            let mut is_term = vec![false; n];
            for i in 0..n {
                let rs = plays[i].resulting_state;
                if rs.is_game_over() {
                    is_term[i] = true;
                } else {
                    let v0 = 1.0 - ref_dead_mwc(engine, &rs, opp_ctx, met, 0, level1_filter);
                    scores0[i] = 2.0 * v0;
                }
            }
            let mut order = Vec::with_capacity(n);
            let mut keep = vec![false; n];
            let _ = level1_filter.apply(&scores0, &is_term, &mut order, &mut keep);

            let mut best = f64::NEG_INFINITY;
            for i in 0..n {
                if !keep[i] {
                    continue;
                }
                let rs = plays[i].resulting_state;
                let v = if is_term[i] {
                    ctx.terminal_win_mwc(rs.game_result(), met)
                } else {
                    1.0 - ref_dead_mwc(engine, &rs, opp_ctx, met, plies - 1, level1_filter)
                };
                if v > best {
                    best = v;
                }
            }
            best
        };
        total += DICE_WEIGHTS[r] * roll_best;
    }
    total
}

/// Independent cubeless `prob5` `p_w` expectimax reference (pure win probability, no MET).
fn ref_prob5_pw(engine: &Engine, board: &BoardState, plies: u8, level1_filter: MoveFilter) -> f64 {
    let mut scratch = engine.new_scratch();
    if board.is_game_over() {
        return if board.winner() == Some(board.turn) {
            1.0
        } else {
            0.0
        };
    }
    if plies == 0 {
        let (p32, _) = engine.value_prob5(board, &mut scratch).expect("prob5");
        return p32[0] as f64;
    }

    let mut plays = vec![Play::default(); MAX_PLAYS];
    let mut total = 0.0f64;
    for (r, &(d1, d2)) in DICE_PAIRS.iter().enumerate() {
        let n = get_legal_plays(board, d1, d2, &mut plays);
        let roll_best = if n == 0 {
            let pass = board.switched_turn();
            1.0 - ref_prob5_pw(engine, &pass, plies - 1, level1_filter)
        } else if plies == 1 {
            let mut best = f64::NEG_INFINITY;
            for play in &plays[..n] {
                let rs = play.resulting_state;
                let v = if rs.is_game_over() {
                    1.0
                } else {
                    1.0 - ref_prob5_pw(engine, &rs, 0, level1_filter)
                };
                if v > best {
                    best = v;
                }
            }
            best
        } else {
            let mut scores0 = vec![0.0f64; n];
            let mut is_term = vec![false; n];
            for i in 0..n {
                let rs = plays[i].resulting_state;
                if rs.is_game_over() {
                    is_term[i] = true;
                } else {
                    scores0[i] = 2.0 * (1.0 - ref_prob5_pw(engine, &rs, 0, level1_filter));
                }
            }
            let mut order = Vec::with_capacity(n);
            let mut keep = vec![false; n];
            let _ = level1_filter.apply(&scores0, &is_term, &mut order, &mut keep);

            let mut best = f64::NEG_INFINITY;
            for i in 0..n {
                if !keep[i] {
                    continue;
                }
                let rs = plays[i].resulting_state;
                let v = if is_term[i] {
                    1.0
                } else {
                    1.0 - ref_prob5_pw(engine, &rs, plies - 1, level1_filter)
                };
                if v > best {
                    best = v;
                }
            }
            best
        };
        total += DICE_WEIGHTS[r] * roll_best;
    }
    total
}

// ── Test 1: DMP (1a-1a) Exact Identity (0, 1, 2 ply) ─────────────────

#[test]
fn dmp_1a_1a_exact_identity_0_1_2_ply() {
    let model_path = export_path("cubeless_prob5_512_512_256_256.bin");
    let pool = load_fixed_pool();
    let dmp = MatchContext::dmp();

    // Test both full-width (`MoveFilter::ALL`) and filtered (`MoveFilter::top_k(3)`).
    for (label, filter, count_2ply) in [
        ("exact", MoveFilter::ALL, 3usize),
        ("top_k_3", MoveFilter::top_k(3), 10usize),
    ] {
        let mut engine = Engine::open(&model_path).expect("open prob5");
        let mut cfg = *engine.config();
        cfg.level1_filter = filter;
        engine.set_config(cfg).unwrap();

        let mut max_diff_0 = 0.0f64;
        let mut max_diff_1 = 0.0f64;
        let mut max_diff_2 = 0.0f64;

        for (idx, case) in pool.iter().take(count_2ply).enumerate() {
            for plies in 0..=2u8 {
                let ref_pw = ref_prob5_pw(&engine, &case.board, plies, filter);
                let w_mwc = engine
                    .eval_match_post_cube(&case.board, dmp, plies)
                    .expect("match W at DMP");
                let v_mwc = engine
                    .eval_match_pre_cube(&case.board, dmp, plies)
                    .expect("match V at DMP");
                let diff_w = (w_mwc - ref_pw).abs();
                let diff_v = (v_mwc - ref_pw).abs();
                assert!(
                    diff_w <= TOL_EXACT_ID && diff_v <= TOL_EXACT_ID,
                    "DMP ({label}) pos={idx} d={plies}: ref={ref_pw:.15} W={w_mwc:.15} V={v_mwc:.15} \
                     diff_w={diff_w:.3e} diff_v={diff_v:.3e}"
                );
                let d = diff_w.max(diff_v);
                match plies {
                    0 => max_diff_0 = max_diff_0.max(d),
                    1 => max_diff_1 = max_diff_1.max(d),
                    2 => max_diff_2 = max_diff_2.max(d),
                    _ => unreachable!(),
                }
            }
        }

        // Also check `analyze_match_moves_at_depth` at d = 0, 1, 2 on the first 4 positions.
        let mut plays = vec![Play::default(); MAX_PLAYS];
        for (idx, case) in pool.iter().take(4).enumerate() {
            let n = get_legal_plays(&case.board, case.dice.0, case.dice.1, &mut plays);
            for plies in 0..=2u8 {
                let moves = engine
                    .analyze_match_moves_at_depth(&case.board, case.dice, dmp, plies)
                    .expect("analyze_match_moves_at_depth");
                assert_eq!(moves.len(), n);
                for mv in &moves {
                    let rs = mv.state;
                    let ref_mv = if rs.is_game_over() {
                        1.0
                    } else {
                        1.0 - ref_prob5_pw(&engine, &rs, plies, filter)
                    };
                    let diff = (mv.mwc - ref_mv).abs();
                    assert!(
                        diff <= TOL_EXACT_ID,
                        "DMP moves ({label}) pos={idx} d={plies} mv={}: got={:.15} ref={:.15} diff={diff:.3e}",
                        mv.index,
                        mv.mwc,
                        ref_mv
                    );
                    assert_eq!(mv.equity, mwc_to_emg_unit(mv.mwc));
                    assert_eq!(mv.depth, plies);
                }
            }
        }

        println!(
            "[DMP 1a-1a {label}] n={count_2ply}: max_diff d0={max_diff_0:.3e}, d1={max_diff_1:.3e}, d2={max_diff_2:.3e}"
        );
    }
}

// ── Test 2: Dead-Cube Exact Identity (0, 1, 2 ply) ───────────────────

#[test]
fn dead_cube_exact_identity_0_1_2_ply() {
    let model_path = export_path("cubeless_prob5_512_512_256_256.bin");
    let pool = load_fixed_pool();

    let mut engine = Engine::open(&model_path).expect("open prob5");
    let mut cfg = *engine.config();
    cfg.janowski_x = 0.0;
    cfg.cube_levels = CubeLevels::None;
    cfg.level1_filter = MoveFilter::top_k(3);
    engine.set_config(cfg).unwrap();

    let met = MatchEquityTable::kazaross_xg2();
    let dead_cases = [
        (
            "3a-1a_crawford",
            MatchContext::new(3, 1, 1, MatchCubeOwner::Centered, true),
        ),
        (
            "5a-3a_dead_c8",
            MatchContext::new(5, 3, 8, MatchCubeOwner::Mine, false),
        ),
        (
            "4a-2a_dead_c4",
            MatchContext::new(4, 2, 4, MatchCubeOwner::Theirs, false),
        ),
        (
            "7a-5a_x0_none",
            MatchContext::new(7, 5, 1, MatchCubeOwner::Centered, false),
        ),
    ];

    for (label, ctx) in dead_cases {
        let mut max_diff = 0.0f64;
        for (idx, case) in pool.iter().take(6).enumerate() {
            for plies in 0..=2u8 {
                let ref_mwc =
                    ref_dead_mwc(&engine, &case.board, ctx, &met, plies, MoveFilter::top_k(3));
                let w_mwc = engine
                    .eval_match_post_cube(&case.board, ctx, plies)
                    .expect("dead W");
                let v_mwc = engine
                    .eval_match_pre_cube(&case.board, ctx, plies)
                    .expect("dead V");
                let diff_w = (w_mwc - ref_mwc).abs();
                let diff_v = (v_mwc - ref_mwc).abs();
                assert!(
                    diff_w <= TOL_EXACT_ID && diff_v <= TOL_EXACT_ID,
                    "Dead-cube ({label}) pos={idx} d={plies}: ref={ref_mwc:.15} W={w_mwc:.15} V={v_mwc:.15}"
                );
                max_diff = max_diff.max(diff_w).max(diff_v);
            }
        }
        println!("[Dead-cube {label}] max_diff (0..=2 ply) = {max_diff:.3e}");
    }
}

// ── Test 3: Score Matrix & Tactical Divergence ───────────────────────

#[test]
fn score_matrix_and_tactical_divergence() {
    let model_path = export_path("cubeless_prob5_512_512_256_256.bin");
    let engine = Engine::open_janowski(&model_path).expect("open prob5jan");
    let pool = load_fixed_pool();

    // 1) Full score matrix sanity at 2-ply (`Analysis2Ply`).
    let score_matrix = [
        (
            "1a-1a",
            MatchContext::new(1, 1, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "2a-1a_crawford",
            MatchContext::new(2, 1, 1, MatchCubeOwner::Centered, true),
        ),
        (
            "2a-1a_post",
            MatchContext::new(2, 1, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "1a-2a_post",
            MatchContext::new(1, 2, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "3a-1a_crawford",
            MatchContext::new(3, 1, 1, MatchCubeOwner::Centered, true),
        ),
        (
            "3a-1a_post",
            MatchContext::new(3, 1, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "3a-3a",
            MatchContext::new(3, 3, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "4a-2a_gg",
            MatchContext::new(4, 2, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "2a-4a_gs",
            MatchContext::new(2, 4, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "5a-3a",
            MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "7a-5a",
            MatchContext::new(7, 5, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "9a-7a",
            MatchContext::new(9, 7, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "15a-15a",
            MatchContext::new(15, 15, 1, MatchCubeOwner::Centered, false),
        ),
    ];

    let sample_case = pool[0];
    for (label, ctx) in score_matrix {
        let cube_dec = engine
            .analyze_match_cube(&sample_case.board, ctx, AnalysisPreset::Analysis2Ply)
            .expect("analyze_match_cube");
        assert_eq!(cube_dec.depth, 2);
        assert!(
            (0.0..=1.0).contains(&cube_dec.v_nd_mwc),
            "{label}: v_nd_mwc out of range: {}",
            cube_dec.v_nd_mwc
        );
        assert!(
            (0.0..=1.0).contains(&cube_dec.v_dp_mwc),
            "{label}: v_dp_mwc out of range: {}",
            cube_dec.v_dp_mwc
        );
        if ctx.can_offer() {
            assert!((0.0..=1.0).contains(&cube_dec.v_dt_mwc));
        } else {
            assert!(!cube_dec.offer_double, "{label}: cannot offer double");
        }

        let moves = engine
            .analyze_match_moves(
                &sample_case.board,
                sample_case.dice,
                ctx,
                AnalysisPreset::Analysis2Ply,
            )
            .expect("analyze_match_moves");
        assert!(!moves.is_empty());
        assert!((0.0..=1.0).contains(&moves[0].mwc));
        assert_eq!(moves[0].equity, mwc_to_emg_unit(moves[0].mwc));
    }

    // 2) Crawford ALWAYS has `offer_double == false`, and `1a-2a` post-Crawford leader NEVER offers double.
    let crawford_ctxs = [
        MatchContext::new(2, 1, 1, MatchCubeOwner::Centered, true),
        MatchContext::new(3, 1, 1, MatchCubeOwner::Centered, true),
        MatchContext::new(5, 1, 1, MatchCubeOwner::Centered, true),
        MatchContext::new(1, 2, 1, MatchCubeOwner::Centered, false), // 1a-2a post-Crawford leader
        MatchContext::new(1, 3, 1, MatchCubeOwner::Centered, false), // 1a-3a post-Crawford leader
    ];
    for case in pool.iter().take(10) {
        for &ctx in &crawford_ctxs {
            for plies in 0..=2u8 {
                let dec = engine
                    .analyze_match_cube_at_depth(&case.board, ctx, plies)
                    .expect("cube decision");
                assert!(
                    !dec.offer_double,
                    "expected offer_double == false for {ctx:?} at d={plies}"
                );
            }
        }
    }

    // 3) `2a-1a` post-Crawford trailer auto-double & free drop:
    //    - `v_dp_mwc == 0.5`
    //    - `take == (v_dt_mwc <= 0.5)`
    //    - trailer offers double on all non-too-good positions (and we observe BOTH takes and drops!).
    let ctx_2a_1a_post = MatchContext::new(2, 1, 1, MatchCubeOwner::Centered, false);
    let mut saw_double_take = 0usize;
    let mut saw_double_drop = 0usize;
    for case in pool.iter().take(30) {
        let dec = engine
            .analyze_match_cube(&case.board, ctx_2a_1a_post, AnalysisPreset::Analysis1Ply)
            .expect("2a-1a post-Crawford cube");
        assert!(
            (dec.v_dp_mwc - 0.5).abs() <= 1e-12,
            "2a-1a post-Crawford drop MWC must be 0.5, got {}",
            dec.v_dp_mwc
        );
        assert_eq!(
            dec.take,
            dec.v_dt_mwc <= 0.5,
            "2a-1a post-Crawford take must equal (v_dt <= 0.5): dt={}, take={}",
            dec.v_dt_mwc,
            dec.take
        );
        if dec.offer_double {
            if dec.take {
                saw_double_take += 1;
            } else {
                saw_double_drop += 1;
            }
        }
        // When clearly underdog (v_dt < 0.45, so not too-good for gammon), trailer MUST double!
        if dec.v_dt_mwc > 0.05 && dec.v_dt_mwc < 0.45 {
            assert!(
                dec.offer_double,
                "2a-1a post-Crawford underdog (dt={:.4}, nd={:.4}) must offer double",
                dec.v_dt_mwc, dec.v_nd_mwc
            );
            assert!(dec.take);
        }
    }
    assert!(
        saw_double_take > 0 && saw_double_drop > 0,
        "expected both 2a-1a double/take ({saw_double_take}) and double/drop ({saw_double_drop})"
    );
    println!(
        "[2a-1a post-Crawford] 30 pool pos: double/take={saw_double_take}, double/drop={saw_double_drop}"
    );

    // 4) `4a-2a` (gammon-go) vs `2a-4a` (gammon-save) tactical divergence on gammon-rich positions.
    let mut scratch = engine.new_scratch();
    let mut gammon_rich: Vec<(f64, PoolCase)> = pool
        .iter()
        .take(500)
        .filter_map(|&c| {
            let (p, _) = engine.value_prob5(&c.board, &mut scratch).ok()?;
            let gammon_mass = (p[1] + p[3]) as f64;
            if gammon_mass >= 0.35 && p[0] > 0.25 && p[0] < 0.85 {
                Some((gammon_mass, c))
            } else {
                None
            }
        })
        .collect();
    gammon_rich.sort_by(|a, b| b.0.total_cmp(&a.0));
    assert!(
        gammon_rich.len() >= 10,
        "expected >= 10 gammon-rich pool positions, found {}",
        gammon_rich.len()
    );

    let ctx_gg = MatchContext::new(4, 2, 1, MatchCubeOwner::Centered, false);
    let ctx_gs = MatchContext::new(2, 4, 1, MatchCubeOwner::Centered, false);

    let mut cube_diffs = 0usize;
    let mut move_rank_diffs = 0usize;
    let mut max_mwc_gap = 0.0f64;

    for &(_, case) in gammon_rich.iter().take(15) {
        let c_gg = engine
            .analyze_match_cube(&case.board, ctx_gg, AnalysisPreset::Analysis1Ply)
            .unwrap();
        let c_gs = engine
            .analyze_match_cube(&case.board, ctx_gs, AnalysisPreset::Analysis1Ply)
            .unwrap();
        max_mwc_gap = max_mwc_gap.max((c_gg.v_nd_mwc - c_gs.v_nd_mwc).abs());
        if c_gg.offer_double != c_gs.offer_double || c_gg.take != c_gs.take {
            cube_diffs += 1;
        }

        let m_gg = engine
            .analyze_match_moves(&case.board, case.dice, ctx_gg, AnalysisPreset::Analysis1Ply)
            .unwrap();
        let m_gs = engine
            .analyze_match_moves(&case.board, case.dice, ctx_gs, AnalysisPreset::Analysis1Ply)
            .unwrap();
        if !m_gg.is_empty() && !m_gs.is_empty() && m_gg[0].index != m_gs[0].index {
            move_rank_diffs += 1;
        }
    }
    assert!(
        max_mwc_gap > 0.15,
        "expected large MWC divergence between 4a-2a (gammon-go) and 2a-4a (gammon-save), got {max_mwc_gap:.4}"
    );
    assert!(
        cube_diffs > 0 || move_rank_diffs > 0,
        "expected tactical cube ({cube_diffs}) or move ({move_rank_diffs}) divergence between 4a-2a and 2a-4a"
    );
    println!(
        "[4a-2a vs 2a-4a] 15 gammon-rich pos: max_mwc_gap={max_mwc_gap:.4}, cube_diffs={cube_diffs}, move_rank_diffs={move_rank_diffs}"
    );
}

// ── Test 4: Match-Safe Bearoff Spy Test ──────────────────────────────

struct MatchSafeSpyBearoff {
    inner: Arc<BearoffStore>,
    ts_calls: AtomicUsize,
    probs5_calls: AtomicUsize,
}

impl BearoffLookup for MatchSafeSpyBearoff {
    fn exact_tier(&self, board: &BoardState, hazard: bool) -> BearoffTier {
        assert!(
            !hazard,
            "match play must NEVER query TIER_HAZ via exact_tier(..., hazard=true)"
        );
        self.inner.exact_tier(board, false)
    }

    fn exact_probs5(&self, board: &BoardState) -> Option<[f64; 5]> {
        self.probs5_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.exact_probs5(board)
    }

    fn ts_win_prob(&self, board: &BoardState) -> Option<f64> {
        self.ts_calls.fetch_add(1, Ordering::Relaxed);
        self.inner.ts_win_prob(board)
    }

    fn race_equity(
        &self,
        _board: &BoardState,
        _persp: CubePerspective,
        _fold: bool,
        _hazard: bool,
        _scratch: &mut BearoffScratch,
    ) -> Option<f64> {
        panic!("FORBIDDEN: match play called money-only BearoffLookup::race_equity!");
    }

    fn race_cube_values(
        &self,
        _board: &BoardState,
        _persp: CubePerspective,
        _hazard: bool,
        _scratch: &mut BearoffScratch,
    ) -> Option<(f64, f64)> {
        panic!("FORBIDDEN: match play called money-only BearoffLookup::race_cube_values!");
    }

    fn may_reach(&self, board: &BoardState, plies: i32, hazard: bool) -> bool {
        assert!(
            !hazard,
            "match play must NEVER query TIER_HAZ via may_reach(..., hazard=true)"
        );
        self.inner.may_reach(board, plies, false)
    }
}

#[test]
fn match_safe_bearoff_spy_never_calls_money_race_apis() {
    let model_path = export_path("cubeless_prob5_512_512_256_256.bin");
    let bo_store = Arc::new(
        BearoffStore::open(export_path("bg_bearoff_c.bin")).expect("open bg_bearoff_c.bin"),
    );

    let ts_boards = load_ts_bearoff_boards();
    let ts_board = ts_boards[0];
    let haz_board = sample_haz_bearoff_board();
    let gammon_board = sample_gammon_bearoff_board();

    // Sanity-check tiers of our 3 test boards on the real BearoffStore.
    assert_eq!(bo_store.exact_tier(&ts_board, true), BearoffTier::TwoSided);
    assert_eq!(bo_store.exact_tier(&haz_board, true), BearoffTier::Hazard);
    assert_eq!(bo_store.exact_tier(&gammon_board, true), BearoffTier::None);
    assert!(bo_store.exact_probs5(&gammon_board).is_some());

    let spy = Arc::new(MatchSafeSpyBearoff {
        inner: bo_store,
        ts_calls: AtomicUsize::new(0),
        probs5_calls: AtomicUsize::new(0),
    });

    let engine = Engine::open_janowski(&model_path)
        .expect("open prob5jan")
        .with_bearoff(spy.clone());

    let ctx = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);

    // Run 0, 1, 2-ply on TIER_TS, TIER_HAZ, and gammon-possible bearoffs.
    for (label, board) in [
        ("TIER_TS", ts_board),
        ("TIER_HAZ", haz_board),
        ("GAMMON_BEAROFF", gammon_board),
    ] {
        for plies in 0..=2u8 {
            let w = engine
                .eval_match_post_cube(&board, ctx, plies)
                .expect("match W on bearoff");
            let v = engine
                .eval_match_pre_cube(&board, ctx, plies)
                .expect("match V on bearoff");
            assert!(
                (0.0..=1.0).contains(&w) && (0.0..=1.0).contains(&v),
                "{label} d={plies}: invalid MWC w={w}, v={v}"
            );
        }
        let cube = engine
            .analyze_match_cube(&board, ctx, AnalysisPreset::Analysis2Ply)
            .expect("match cube on bearoff");
        assert!((0.0..=1.0).contains(&cube.v_nd_mwc));
        let moves = engine
            .analyze_match_moves(&board, (6, 4), ctx, AnalysisPreset::Analysis2Ply)
            .expect("match moves on bearoff");
        assert!(!moves.is_empty());
    }

    let ts_hits = spy.ts_calls.load(Ordering::Relaxed);
    let p5_hits = spy.probs5_calls.load(Ordering::Relaxed);
    assert!(ts_hits > 0, "expected ts_win_prob calls > 0");
    assert!(p5_hits > 0, "expected exact_probs5 calls > 0");
    println!(
        "[Match-safe bearoff spy] PASS (0 money race calls): ts_win_prob={ts_hits}, exact_probs5={p5_hits}"
    );
}

// ── Test 5: Two-Sided Bearoff Recurrence (DMP & Crawford, d = 1, 2) ──

#[test]
fn two_sided_bearoff_recurrence_dmp_and_crawford() {
    let model_path = export_path("cubeless_prob5_512_512_256_256.bin");
    let bo_store = Arc::new(
        BearoffStore::open(export_path("bg_bearoff_c.bin")).expect("open bg_bearoff_c.bin"),
    );
    let met = MatchEquityTable::kazaross_xg2();

    let mut engine = Engine::open(&model_path)
        .expect("open prob5")
        .with_bearoff(bo_store.clone());
    let mut cfg = *engine.config();
    cfg.bearoff_leaves_only = true;
    cfg.level1_filter = MoveFilter::ALL;
    engine.set_config(cfg).unwrap();

    let ts_boards = load_ts_bearoff_boards();
    let sample: Vec<BoardState> = ts_boards
        .into_iter()
        .filter(|b| !b.is_game_over() && bo_store.ts_win_prob(b).is_some())
        .take(6)
        .collect();
    assert!(!sample.is_empty());

    let contexts = [
        ("DMP_1a-1a", MatchContext::dmp()),
        (
            "Crawford_3a-1a",
            MatchContext::new(3, 1, 1, MatchCubeOwner::Centered, true),
        ),
    ];

    for (label, ctx) in contexts {
        let mut max_d1 = 0.0f64;
        let mut max_d2 = 0.0f64;
        for (idx, board) in sample.iter().enumerate() {
            let p_exact = bo_store.ts_win_prob(board).unwrap();
            let expected = match_dead_mwc(&[p_exact, 0.0, 0.0, 0.0, 0.0], &ctx, &met);

            let w1 = engine
                .eval_match_post_cube(board, ctx, 1)
                .expect("bearoff rec d=1");
            let w2 = engine
                .eval_match_post_cube(board, ctx, 2)
                .expect("bearoff rec d=2");
            let diff1 = (w1 - expected).abs();
            let diff2 = (w2 - expected).abs();
            assert!(
                diff1 <= TOL_BEAROFF_REC && diff2 <= TOL_BEAROFF_REC,
                "Bearoff recurrence ({label}) pos={idx}: exact={expected:.8} d1={w1:.8} (diff={diff1:.3e}) \
                 d2={w2:.8} (diff={diff2:.3e})"
            );
            max_d1 = max_d1.max(diff1);
            max_d2 = max_d2.max(diff2);
        }
        println!(
            "[Bearoff recurrence {label}] n={}: max_diff d1={max_d1:.3e}, d2={max_d2:.3e}",
            sample.len()
        );
    }
}

// ── Test 6: Bit-Exact Invariants at d = 2 (Cache, Threads, Symmetry, MET) ──

#[test]
fn bit_exact_cache_threads_and_symmetry_invariants_2ply() {
    let model_path = export_path("cubeless_prob5_512_512_256_256.bin");
    let pool = load_fixed_pool();
    let sample = &pool[..5];

    let scores = [
        (
            "5a-3a_c1",
            MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false),
        ),
        (
            "5a-3a_c2",
            MatchContext::new(5, 3, 2, MatchCubeOwner::Centered, false),
        ),
        (
            "4a-2a_mine",
            MatchContext::new(4, 2, 2, MatchCubeOwner::Mine, false),
        ),
        (
            "2a-4a_theirs",
            MatchContext::new(2, 4, 2, MatchCubeOwner::Theirs, false),
        ),
        (
            "2a-1a_post",
            MatchContext::new(2, 1, 1, MatchCubeOwner::Centered, false),
        ),
    ];

    // 1) Cache ON (32 MB) == Cache OFF (0 MB): 0 ULP!
    let mut eng_on = Engine::open_janowski(&model_path)
        .unwrap()
        .with_cache_mb(32)
        .with_threads(10);
    let mut eng_off = Engine::open_janowski(&model_path)
        .unwrap()
        .with_cache_mb(0)
        .with_threads(10);
    let mut cfg = *eng_on.config();
    cfg.level1_filter = MoveFilter::analysis_2ply_l1();
    eng_on.set_config(cfg).unwrap();
    cfg.cache_mb = 0;
    eng_off.set_config(cfg).unwrap();

    for (label, ctx) in scores {
        for (idx, case) in sample.iter().enumerate() {
            let w_on = eng_on.eval_match_post_cube(&case.board, ctx, 2).unwrap();
            let w_off = eng_off.eval_match_post_cube(&case.board, ctx, 2).unwrap();
            assert_eq!(
                w_on.to_bits(),
                w_off.to_bits(),
                "Cache ON != OFF for W ({label}) pos={idx}: on={w_on:.17} off={w_off:.17}"
            );

            let v_on = eng_on.eval_match_pre_cube(&case.board, ctx, 2).unwrap();
            let v_off = eng_off.eval_match_pre_cube(&case.board, ctx, 2).unwrap();
            assert_eq!(
                v_on.to_bits(),
                v_off.to_bits(),
                "Cache ON != OFF for V ({label}) pos={idx}: on={v_on:.17} off={v_off:.17}"
            );

            let c_on = eng_on
                .analyze_match_cube(&case.board, ctx, AnalysisPreset::Analysis2Ply)
                .unwrap();
            let c_off = eng_off
                .analyze_match_cube(&case.board, ctx, AnalysisPreset::Analysis2Ply)
                .unwrap();
            assert_eq!(c_on.offer_double, c_off.offer_double);
            assert_eq!(c_on.take, c_off.take);
            assert_eq!(c_on.v_nd_mwc.to_bits(), c_off.v_nd_mwc.to_bits());
            assert_eq!(c_on.v_dp_mwc.to_bits(), c_off.v_dp_mwc.to_bits());
            if ctx.can_offer() {
                assert_eq!(c_on.v_dt_mwc.to_bits(), c_off.v_dt_mwc.to_bits());
            }

            let m_on = eng_on
                .analyze_match_moves(&case.board, case.dice, ctx, AnalysisPreset::Analysis2Ply)
                .unwrap();
            let m_off = eng_off
                .analyze_match_moves(&case.board, case.dice, ctx, AnalysisPreset::Analysis2Ply)
                .unwrap();
            assert_eq!(m_on.len(), m_off.len());
            for (a, b) in m_on.iter().zip(m_off.iter()) {
                assert_eq!(a.index, b.index);
                assert_eq!(a.depth, b.depth);
                assert_eq!(
                    a.mwc.to_bits(),
                    b.mwc.to_bits(),
                    "Cache ON != OFF for move ({label}) pos={idx} mv={}",
                    a.index
                );
            }
        }
    }
    assert!(
        eng_on.cache_stats().hits > 0,
        "expected non-zero cache hits on repeated 2-ply match queries"
    );

    // 2) 1 thread == 10 threads: 0 ULP!
    let mut eng_1t = Engine::open_janowski(&model_path)
        .unwrap()
        .with_cache_mb(32)
        .with_threads(1);
    let mut eng_10t = Engine::open_janowski(&model_path)
        .unwrap()
        .with_cache_mb(32)
        .with_threads(10);
    let mut cfg1 = *eng_1t.config();
    cfg1.level1_filter = MoveFilter::analysis_2ply_l1();
    eng_1t.set_config(cfg1).unwrap();
    cfg1.threads = 10;
    eng_10t.set_config(cfg1).unwrap();

    for (label, ctx) in scores {
        for (idx, case) in sample.iter().take(3).enumerate() {
            let w1 = eng_1t.eval_match_post_cube(&case.board, ctx, 2).unwrap();
            let w10 = eng_10t.eval_match_post_cube(&case.board, ctx, 2).unwrap();
            assert_eq!(
                w1.to_bits(),
                w10.to_bits(),
                "1T != 10T for W ({label}) pos={idx}: 1t={w1:.17} 10t={w10:.17}"
            );

            let v1 = eng_1t.eval_match_pre_cube(&case.board, ctx, 2).unwrap();
            let v10 = eng_10t.eval_match_pre_cube(&case.board, ctx, 2).unwrap();
            assert_eq!(
                v1.to_bits(),
                v10.to_bits(),
                "1T != 10T for V ({label}) pos={idx}: 1t={v1:.17} 10t={v10:.17}"
            );

            let c1 = eng_1t
                .analyze_match_cube(&case.board, ctx, AnalysisPreset::Analysis2Ply)
                .unwrap();
            let c10 = eng_10t
                .analyze_match_cube(&case.board, ctx, AnalysisPreset::Analysis2Ply)
                .unwrap();
            assert_eq!(c1.offer_double, c10.offer_double);
            assert_eq!(c1.take, c10.take);
            assert_eq!(c1.v_nd_mwc.to_bits(), c10.v_nd_mwc.to_bits());
            if ctx.can_offer() {
                assert_eq!(c1.v_dt_mwc.to_bits(), c10.v_dt_mwc.to_bits());
            }

            let m1 = eng_1t
                .analyze_match_moves(&case.board, case.dice, ctx, AnalysisPreset::Analysis2Ply)
                .unwrap();
            let m10 = eng_10t
                .analyze_match_moves(&case.board, case.dice, ctx, AnalysisPreset::Analysis2Ply)
                .unwrap();
            assert_eq!(m1.len(), m10.len());
            for (a, b) in m1.iter().zip(m10.iter()) {
                assert_eq!(a.index, b.index);
                assert_eq!(a.depth, b.depth);
                assert_eq!(a.mwc.to_bits(), b.mwc.to_bits());
            }
        }
    }

    // 3) Board mirror + turn swap symmetry: 0.0 diff (0 ULP) for moves and cubes!
    //    Use `AnalysisPreset::Exact` (`MoveFilter::ALL`) to avoid tie-order sensitivity on
    //    filtered exact ties (as documented in `PLAN.md`).
    for (label, ctx) in scores {
        for (idx, case) in sample.iter().take(2).enumerate() {
            let mir = mirror_board(&case.board);

            let c_orig = eng_10t
                .analyze_match_cube(&case.board, ctx, AnalysisPreset::Exact)
                .unwrap();
            let c_mir = eng_10t
                .analyze_match_cube(&mir, ctx, AnalysisPreset::Exact)
                .unwrap();
            assert_eq!(c_orig.offer_double, c_mir.offer_double);
            assert_eq!(c_orig.take, c_mir.take);
            assert_eq!(
                (c_orig.v_nd_mwc - c_mir.v_nd_mwc).abs(),
                0.0,
                "Symmetry diff for cube v_nd ({label}) pos={idx}"
            );
            if ctx.can_offer() {
                assert_eq!(
                    (c_orig.v_dt_mwc - c_mir.v_dt_mwc).abs(),
                    0.0,
                    "Symmetry diff for cube v_dt ({label}) pos={idx}"
                );
            }

            let m_orig = eng_10t
                .analyze_match_moves(&case.board, case.dice, ctx, AnalysisPreset::Exact)
                .unwrap();
            let m_mir = eng_10t
                .analyze_match_moves(&mir, case.dice, ctx, AnalysisPreset::Exact)
                .unwrap();
            assert_eq!(m_orig.len(), m_mir.len());
            for (a, b) in m_orig.iter().zip(m_mir.iter()) {
                assert_eq!(
                    (a.mwc - b.mwc).abs(),
                    0.0,
                    "Symmetry diff for move ({label}) pos={idx}: orig={:.17} mir={:.17}",
                    a.mwc,
                    b.mwc
                );
            }
        }
    }

    // 4) Custom MET cache isolation via `with_met` (shared cache, distinct `met.id_hash()`).
    let flat_met = Arc::new(
        MatchEquityTable::custom(
            "SkewedTestMET",
            5,
            vec![
                0.50, 0.72, 0.84, 0.91, 0.95, // 1a vs 1..5a
                0.28, 0.50, 0.65, 0.76, 0.84, // 2a vs 1..5a
                0.16, 0.35, 0.50, 0.62, 0.73, // 3a vs 1..5a
                0.09, 0.24, 0.38, 0.50, 0.61, // 4a vs 1..5a
                0.05, 0.16, 0.27, 0.39, 0.50, // 5a vs 1..5a
            ],
            vec![0.50, 0.45, 0.30, 0.20, 0.12],
        )
        .expect("custom MET"),
    );
    let eng_custom = eng_10t.with_met(flat_met);
    assert_ne!(eng_10t.met().id_hash(), eng_custom.met().id_hash());

    let ctx_5_3 = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);
    let v_kazaross = eng_10t
        .eval_match_post_cube(&sample[0].board, ctx_5_3, 2)
        .unwrap();
    let v_custom = eng_custom
        .eval_match_post_cube(&sample[0].board, ctx_5_3, 2)
        .unwrap();
    assert!(
        (v_kazaross - v_custom).abs() > 1e-3,
        "custom MET on shared cache must not hit Kazaross-XG2 entry: kaz={v_kazaross} custom={v_custom}"
    );
    // Re-querying Kazaross still returns exact same value (cache didn't overwrite it).
    let v_kazaross_again = eng_10t
        .eval_match_post_cube(&sample[0].board, ctx_5_3, 2)
        .unwrap();
    assert_eq!(v_kazaross.to_bits(), v_kazaross_again.to_bits());

    println!("[Bit-exact 2-ply invariants] Cache ON==OFF 0 ULP, 1T==10T 0 ULP, Symmetry 0.0, MET cache isolation PASS");
}

// ── Test 7: Mode Guards, Streaming 1->2 Ply & CancelToken ────────────

#[test]
fn unsupported_modes_and_streaming_cancellation() {
    let pool = load_fixed_pool();
    let case = pool[0];
    let ctx = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);

    // 1) Non-prob5 modes MUST return Err(SearchError::UnsupportedMode).
    for file in [
        "cubeful_money_512_512_256_256.bin",
        "dmp_512_512_256_256.bin",
        "cubeless_money_512_512_256_256.bin",
    ] {
        let eng = Engine::open(export_path(file)).expect("open non-prob5 model");
        assert!(matches!(
            eng.eval_match_post_cube(&case.board, ctx, 0),
            Err(SearchError::UnsupportedMode)
        ));
        assert!(matches!(
            eng.eval_match_pre_cube(&case.board, ctx, 0),
            Err(SearchError::UnsupportedMode)
        ));
        assert!(matches!(
            eng.analyze_match_moves(&case.board, case.dice, ctx, AnalysisPreset::Analysis1Ply),
            Err(SearchError::UnsupportedMode)
        ));
        assert!(matches!(
            eng.analyze_match_cube(&case.board, ctx, AnalysisPreset::Analysis1Ply),
            Err(SearchError::UnsupportedMode)
        ));
    }

    // 2) Streaming 1 -> 2 ply runs callback on calling thread and matches non-streaming bit-exactly.
    let model_path = export_path("cubeless_prob5_512_512_256_256.bin");
    let engine = Engine::open_janowski(&model_path).unwrap();
    let caller_tid = thread::current().id();
    let cancel = CancelToken::new();

    let mut move_depths = Vec::new();
    let streamed_moves = engine
        .analyze_match_moves_streaming(
            &case.board,
            case.dice,
            ctx,
            AnalysisPreset::Analysis2Ply,
            &cancel,
            |upd| {
                assert_eq!(thread::current().id(), caller_tid);
                assert!(upd.cube.is_none());
                assert!(!upd.moves.is_empty());
                move_depths.push(upd.depth);
            },
        )
        .expect("streaming moves");
    assert_eq!(move_depths, vec![1, 2]);
    let direct_moves = engine
        .analyze_match_moves(&case.board, case.dice, ctx, AnalysisPreset::Analysis2Ply)
        .expect("direct moves");
    assert_eq!(streamed_moves.len(), direct_moves.len());
    for (a, b) in streamed_moves.iter().zip(direct_moves.iter()) {
        assert_eq!(a.index, b.index);
        assert_eq!(a.depth, b.depth);
        assert_eq!(a.mwc.to_bits(), b.mwc.to_bits());
    }

    let mut cube_depths = Vec::new();
    let streamed_cube = engine
        .analyze_match_cube_streaming(
            &case.board,
            ctx,
            AnalysisPreset::Analysis2Ply,
            &cancel,
            |upd| {
                assert_eq!(thread::current().id(), caller_tid);
                assert!(upd.moves.is_empty());
                assert!(upd.cube.is_some());
                cube_depths.push(upd.depth);
            },
        )
        .expect("streaming cube");
    assert_eq!(cube_depths, vec![1, 2]);
    let direct_cube = engine
        .analyze_match_cube(&case.board, ctx, AnalysisPreset::Analysis2Ply)
        .expect("direct cube");
    assert_eq!(streamed_cube.offer_double, direct_cube.offer_double);
    assert_eq!(streamed_cube.take, direct_cube.take);
    assert_eq!(
        streamed_cube.v_nd_mwc.to_bits(),
        direct_cube.v_nd_mwc.to_bits()
    );
    assert_eq!(
        streamed_cube.v_dt_mwc.to_bits(),
        direct_cube.v_dt_mwc.to_bits()
    );

    // 3) Forced-pass board returns empty Vec cleanly.
    let mut dance = BoardState::default();
    for p in &mut dance.points[18..24] {
        *p = -2;
    }
    dance.points[11] = -3;
    dance.points[5] = 5;
    dance.points[7] = 3;
    dance.points[12] = 5;
    dance.bar = [2, 0];
    dance.turn = WHITE;
    let pass_moves = engine
        .analyze_match_moves(&dance, (6, 5), ctx, AnalysisPreset::Analysis2Ply)
        .expect("forced pass");
    assert!(pass_moves.is_empty());
    // And evaluating W on a forced-pass board at d = 2 works cleanly too!
    let pass_w = engine
        .eval_match_post_cube(&dance, ctx, 2)
        .expect("dance W d=2");
    assert!((0.0..=1.0).contains(&pass_w));

    // 4) Pre-cancelled token returns Err(SearchError::Cancelled) immediately.
    cancel.cancel();
    assert!(matches!(
        engine.eval_match_post_cube_cancellable(&case.board, ctx, 2, &cancel),
        Err(SearchError::Cancelled)
    ));
    assert!(matches!(
        engine.eval_match_pre_cube_cancellable(&case.board, ctx, 2, &cancel),
        Err(SearchError::Cancelled)
    ));
    assert!(matches!(
        engine.analyze_match_moves_streaming(
            &case.board,
            case.dice,
            ctx,
            AnalysisPreset::Analysis2Ply,
            &cancel,
            |_| panic!("pre-cancelled must not invoke callback"),
        ),
        Err(SearchError::Cancelled)
    ));
    assert!(matches!(
        engine.analyze_match_cube_streaming(
            &case.board,
            ctx,
            AnalysisPreset::Analysis2Ply,
            &cancel,
            |_| panic!("pre-cancelled must not invoke callback"),
        ),
        Err(SearchError::Cancelled)
    ));

    // 5) Mid-search cancellation inside streaming callback stops pass 2 cleanly.
    let cancel_between = CancelToken::new();
    let cancel_cb = cancel_between.clone();
    let mut seen_d1 = false;
    let res_between = engine.analyze_match_moves_streaming(
        &case.board,
        case.dice,
        ctx,
        AnalysisPreset::Analysis2Ply,
        &cancel_between,
        |upd| {
            assert_eq!(upd.depth, 1);
            seen_d1 = true;
            cancel_cb.cancel();
        },
    );
    assert!(seen_d1);
    assert!(matches!(res_between, Err(SearchError::Cancelled)));

    // 6) Async mid-search cancellation on full-width `Exact` 2-ply search.
    let cancel_async = CancelToken::new();
    let cancel_bg = cancel_async.clone();
    let eng_uncached = Engine::open_janowski(&model_path)
        .unwrap()
        .with_cache_mb(0)
        .with_threads(10);
    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(5));
        cancel_bg.cancel();
    });
    let t0 = Instant::now();
    let mid_res = eng_uncached.analyze_match_moves_streaming(
        &case.board,
        case.dice,
        ctx,
        AnalysisPreset::Exact,
        &cancel_async,
        |_| {},
    );
    let elapsed = t0.elapsed();
    handle.join().unwrap();
    assert!(
        matches!(mid_res, Err(SearchError::Cancelled)),
        "expected mid-search cancellation on Exact 2-ply, got {:?} in {:?}",
        mid_res.is_ok(),
        elapsed
    );
    println!("[Streaming & Cancellation] PASS (mid-search cancel stopped in {elapsed:?})");
}

// ── Test 8: M4 Pro 10-P-Core Match 2-Ply Latency Check ───────────────

#[test]
fn m4_pro_10_pcore_match_2ply_latency() {
    check_match_latency("cubeless_prob5_512_512_256_256.bin", &[]);
}

#[test]
#[ignore = "requires an idle M4 Pro and python3 tools/export_bgnv_stdlib.py --all"]
fn m4_pro_10_pcore_wide_match_2ply_latency() {
    // Frozen NEON winners and exact MWC bits for the four slow pilot positions.
    check_match_latency(
        "experimental/cubeless_prob5_768_768_512_256_256.bin",
        &[
            (0, 21, 4601517094381818864),
            (11, 6, 4599819384385313152),
            (12, 20, 4600981130603304906),
            (17, 2, 4598211586467386142),
        ],
    );
}

fn check_match_latency(name: &str, expected: &[(usize, usize, u64)]) {
    let model_path = export_path(name);
    let bo_store = Arc::new(
        BearoffStore::open(export_path("bg_bearoff_c.bin")).expect("open bg_bearoff_c.bin"),
    );
    let engine = Engine::open_janowski(&model_path)
        .expect("open prob5jan")
        .with_bearoff(bo_store)
        .with_cache_mb(32)
        .with_threads(10);

    let pool = load_fixed_pool();
    let ctx = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);

    // Warm up thread pool & scratches.
    let _ = engine
        .analyze_match_moves(
            &pool[0].board,
            pool[0].dice,
            ctx,
            AnalysisPreset::Analysis2Ply,
        )
        .unwrap();
    let _ = engine
        .analyze_match_cube(&pool[0].board, ctx, AnalysisPreset::Analysis2Ply)
        .unwrap();

    let mut move_ms = Vec::with_capacity(20);
    let mut cube_ms = Vec::with_capacity(20);

    for (index, case) in pool.iter().take(20).enumerate() {
        // Cold-cache per position to measure realistic interactive latency.
        engine.clear_cache();
        let t0 = Instant::now();
        let moves = engine
            .analyze_match_moves(&case.board, case.dice, ctx, AnalysisPreset::Analysis2Ply)
            .expect("2-ply match moves");
        move_ms.push(t0.elapsed().as_secs_f64() * 1000.0);
        assert!(!moves.is_empty() || case.board.bar[case.board.turn as usize] > 0);
        if let Some(&(_, best, bits)) = expected.iter().find(|&&(i, _, _)| i == index) {
            assert_eq!(
                (moves[0].index, moves[0].depth, moves[0].mwc.to_bits()),
                (best, 2, bits),
                "position {index}"
            );
        }

        engine.clear_cache();
        let t1 = Instant::now();
        let _cube = engine
            .analyze_match_cube(&case.board, ctx, AnalysisPreset::Analysis2Ply)
            .expect("2-ply match cube");
        cube_ms.push(t1.elapsed().as_secs_f64() * 1000.0);
    }

    let stats = |v: &mut Vec<f64>| -> (f64, f64, f64, f64) {
        v.sort_by(|a, b| a.total_cmp(b));
        let mean = v.iter().sum::<f64>() / v.len() as f64;
        let median = v[v.len() / 2];
        let p95 = v[((v.len() * 95) / 100).min(v.len() - 1)];
        let max = *v.last().unwrap();
        (mean, median, p95, max)
    };

    let (mv_mean, mv_med, mv_p95, mv_max) = stats(&mut move_ms);
    let (cb_mean, cb_med, cb_p95, cb_max) = stats(&mut cube_ms);

    println!(
        "[M4 Pro 10P Match 2-Ply Latency @ 5a-3a centered (n=20, cold cache)]\n  \
         moves: mean={mv_mean:.2} ms, median={mv_med:.2} ms, p95={mv_p95:.2} ms, max={mv_max:.2} ms (target <= 200 ms)\n  \
         cube : mean={cb_mean:.2} ms, median={cb_med:.2} ms, p95={cb_p95:.2} ms, max={cb_max:.2} ms (target <= 80 ms)"
    );

    assert!(
        mv_mean <= 200.0 && mv_max <= 200.0,
        "match 2-ply moves exceeded 200 ms target: mean={mv_mean:.2} ms, max={mv_max:.2} ms"
    );
    assert!(
        cb_mean <= 80.0 && cb_max <= 80.0,
        "match 2-ply cube exceeded 80 ms target: mean={cb_mean:.2} ms, max={cb_max:.2} ms"
    );
}
