//! Phase 5 Truncated Cubeful VR Rollout Engine Gate (Money & Match Play).
//!
//! Validates:
//! 1. **0-ULP 1t == 14t bit-exact determinism** across money `Cubeful`, `Prob5Jan`, `Prob5`,
//!    `Prob`, `Equity`, and match `5a-3a` (moves & cube, `vr_plies = 0` & `vr_plies = 6`,
//!    and `playout_plies = 1`).
//! 2. **Exact unbiasedness on `TIER_TS` bearoff positions** (with `disable_playout_bearoff = true`
//!    so rollouts genuinely play out the bearoff to terminal): both `vr_plies = 0` and
//!    `vr_plies = 6` agree with exact cubeless `ts_win_prob` and exact cubeful `race_equity` /
//!    `race_cube_values` within `2.5 * std_err`.
//! 3. **Variance Reduction `>= 40×` gate** on contact/midgame positions across money `Cubeful`,
//!    money `Prob5Jan`, cubeless `Prob5`, and match `5a-3a`.
//! 4. **Match-safe bearoff spy**: asserts 0 calls to money-only `race_equity` / `race_cube_values`
//!    during match move and cube rollouts across contact, `TIER_TS`, `TIER_HAZ`, and gammon-possible
//!    bearoffs.
//! 5. **Fast cancellation (`< 25 ms`, aiming `< 5 ms`)** and **monotonic streaming `on_progress`**
//!    strictly on the calling thread.

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, RwLock};
use std::thread;
use std::time::{Duration, Instant};

/// Coordinates parallel `cargo test` threads so the `< 5 ms` cancellation-latency check
/// runs on an uncontended 14-core pool while all other tests still execute concurrently.
static TIMING_LOCK: RwLock<()> = RwLock::new(());

use puretd_nn::CubePerspective;
use puretd_search::{
    default_all_core_threads, BearoffLookup, BearoffScratch, BearoffStore, BearoffTier,
    CancelToken, CandidateRolloutStats, CubeOwner, CubeState, Engine, MatchContext, MatchCubeOwner,
    RolloutConfig, RolloutPreset, SearchError,
};
use puretd_sys::{get_legal_plays, BoardState, Play, MAX_PLAYS, WHITE};
use serde::Deserialize;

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

fn load_cubeless_pool() -> Vec<(BoardState, (i32, i32))> {
    let raw = std::fs::read_to_string(bench_path("fixedpool_positions.json"))
        .expect("read fixedpool_positions.json");
    let parsed: CubelessPoolFile = serde_json::from_str(&raw).expect("parse fixedpool");
    parsed
        .positions
        .into_iter()
        .map(|p| {
            (
                BoardState {
                    points: p.points,
                    bar: p.bar,
                    off: p.off,
                    turn: p.turn,
                },
                (p.dice[0], p.dice[1]),
            )
        })
        .collect()
}

type CubefulCheckerCase = (BoardState, CubeState, (i32, i32));
type CubefulCubeCase = (BoardState, CubeState);

fn load_cubeful_pool() -> (Vec<CubefulCheckerCase>, Vec<CubefulCubeCase>) {
    let raw = std::fs::read_to_string(bench_path("fixedpool_cubeful_positions.json"))
        .expect("read fixedpool_cubeful_positions.json");
    let parsed: CubefulPoolFile = serde_json::from_str(&raw).expect("parse cubeful pool");
    let checker = parsed
        .checker
        .into_iter()
        .map(|p| {
            (
                BoardState {
                    points: p.points,
                    bar: p.bar,
                    off: p.off,
                    turn: p.turn,
                },
                CubeState::new(
                    CubeOwner::from_c(p.cube_owner).unwrap(),
                    p.cube_value.max(1),
                    true,
                ),
                (p.dice[0], p.dice[1]),
            )
        })
        .collect();
    let cube = parsed
        .cube
        .into_iter()
        .map(|p| {
            (
                BoardState {
                    points: p.points,
                    bar: p.bar,
                    off: p.off,
                    turn: p.turn,
                },
                CubeState::new(
                    CubeOwner::from_c(p.cube_owner).unwrap(),
                    p.cube_value.max(1),
                    true,
                ),
            )
        })
        .collect();
    (checker, cube)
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

fn legal_candidates(board: &BoardState, dice: (i32, i32), max_k: usize) -> Vec<Play> {
    let mut buf = vec![Play::default(); MAX_PLAYS];
    let n = get_legal_plays(board, dice.0, dice.1, &mut buf);
    buf.truncate(n.min(max_k));
    buf
}

fn assert_stats_bit_identical(label: &str, a: &CandidateRolloutStats, b: &CandidateRolloutStats) {
    assert_eq!(a.trials, b.trials, "{label}: trials mismatch");
    assert_eq!(
        a.mean.to_bits(),
        b.mean.to_bits(),
        "{label}: mean mismatch ({} vs {})",
        a.mean,
        b.mean
    );
    assert_eq!(
        a.std_err.to_bits(),
        b.std_err.to_bits(),
        "{label}: std_err mismatch ({} vs {})",
        a.std_err,
        b.std_err
    );
    assert_eq!(
        a.raw_mean.to_bits(),
        b.raw_mean.to_bits(),
        "{label}: raw_mean mismatch ({} vs {})",
        a.raw_mean,
        b.raw_mean
    );
    assert_eq!(
        a.raw_std_err.to_bits(),
        b.raw_std_err.to_bits(),
        "{label}: raw_std_err mismatch ({} vs {})",
        a.raw_std_err,
        b.raw_std_err
    );
    assert_eq!(
        a.vr_factor.to_bits(),
        b.vr_factor.to_bits(),
        "{label}: vr_factor mismatch ({} vs {})",
        a.vr_factor,
        b.vr_factor
    );
    assert_eq!(
        a.diff_vs_best.to_bits(),
        b.diff_vs_best.to_bits(),
        "{label}: diff_vs_best mismatch ({} vs {})",
        a.diff_vs_best,
        b.diff_vs_best
    );
    assert_eq!(
        a.diff_std_err.to_bits(),
        b.diff_std_err.to_bits(),
        "{label}: diff_std_err mismatch ({} vs {})",
        a.diff_std_err,
        b.diff_std_err
    );
    for k in 0..5 {
        assert_eq!(
            a.probs5_mean[k].to_bits(),
            b.probs5_mean[k].to_bits(),
            "{label}: probs5_mean[{k}] mismatch ({} vs {})",
            a.probs5_mean[k],
            b.probs5_mean[k]
        );
    }
    assert_eq!(
        a.mean_plies.to_bits(),
        b.mean_plies.to_bits(),
        "{label}: mean_plies mismatch ({} vs {})",
        a.mean_plies,
        b.mean_plies
    );
}

fn sample_haz_bearoff_board() -> BoardState {
    let mut points = [0i32; 24];
    for p in &mut points[0..6] {
        *p = 2;
    }
    for p in &mut points[18..24] {
        *p = -2;
    }
    BoardState {
        points,
        bar: [0, 0],
        off: [3, 3],
        turn: WHITE,
    }
}

fn sample_gammon_bearoff_board() -> BoardState {
    let mut points = [0i32; 24];
    points[2] = 2;
    points[3] = 3;
    points[4] = 5;
    points[5] = 5;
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

// ── Test 1: 0-ULP 1t == 14t Determinism ──────────────────────────────

#[test]
fn rollout_bit_exact_1t_vs_14t_all_modes() {
    let _guard = TIMING_LOCK.read().unwrap();
    let bo: Arc<dyn BearoffLookup> =
        Arc::new(BearoffStore::open(export_path("bg_bearoff_c.bin")).expect("open bearoff"));
    let (cf_checker, cf_cube) = load_cubeful_pool();
    let cl_pool = load_cubeless_pool();
    let all_threads = default_all_core_threads().max(2);

    // Pick a checker position with >= 4 legal moves.
    let (cf_board, cf_cube_state, cf_dice) = cf_checker
        .iter()
        .find(|(b, _, d)| legal_candidates(b, *d, 5).len() >= 4)
        .copied()
        .expect("cubeful checker pos");
    let cf_cands = legal_candidates(&cf_board, cf_dice, 4);

    let (cube_board, cube_state) = cf_cube
        .iter()
        .find(|(b, c)| c.can_offer(b.turn))
        .copied()
        .expect("cubeful cube pos");

    let (cl_board, cl_dice) = cl_pool
        .iter()
        .find(|(b, d)| legal_candidates(b, *d, 5).len() >= 4)
        .copied()
        .expect("cubeless pos");
    let cl_cands = legal_candidates(&cl_board, cl_dice, 4);

    let cancel = CancelToken::new();

    // 1a) Money Cubeful (vr=0 and vr=6, moves & cube)
    let eng_cf = Engine::open(export_path("cubeful_money_512_512_256_256.bin"))
        .expect("open cubeful")
        .with_bearoff(Arc::clone(&bo));
    for &vr_plies in &[0u16, 6u16] {
        let mut cfg1 = RolloutConfig::from_preset(RolloutPreset::Fast);
        cfg1.trials = 72;
        cfg1.batch_size = 36;
        cfg1.truncate_plies = Some(10);
        cfg1.vr_plies = vr_plies;
        cfg1.threads = 1;

        let mut cfg_mt = cfg1;
        cfg_mt.threads = all_threads;

        let r1 = eng_cf
            .rollout_moves(
                &cf_board,
                Some(cf_cube_state),
                &cf_cands,
                &cfg1,
                &cancel,
                |_| {},
            )
            .expect("cf 1t");
        let rm = eng_cf
            .rollout_moves(
                &cf_board,
                Some(cf_cube_state),
                &cf_cands,
                &cfg_mt,
                &cancel,
                |_| {},
            )
            .expect("cf mt");
        assert_eq!(r1.completed_trials, 72);
        assert_eq!(rm.completed_trials, 72);
        assert_eq!(r1.candidates.len(), rm.candidates.len());
        for (a, b) in r1.candidates.iter().zip(rm.candidates.iter()) {
            assert_eq!(a.index, b.index);
            assert_stats_bit_identical(
                &format!("Cubeful moves vr={vr_plies} cand={}", a.index),
                &a.stats,
                &b.stats,
            );
        }

        let c1 = eng_cf
            .rollout_cube(&cube_board, cube_state, &cfg1, &cancel, |_| {})
            .expect("cf cube 1t");
        let cm = eng_cf
            .rollout_cube(&cube_board, cube_state, &cfg_mt, &cancel, |_| {})
            .expect("cf cube mt");
        assert_stats_bit_identical(
            &format!("Cubeful cube ND vr={vr_plies}"),
            &c1.no_double,
            &cm.no_double,
        );
        assert_stats_bit_identical(
            &format!("Cubeful cube DT vr={vr_plies}"),
            &c1.double_take,
            &cm.double_take,
        );
        assert_eq!(c1.offer_double, cm.offer_double);
        assert_eq!(c1.take, cm.take);
    }

    // 1b) Money Prob5Jan (vr=0 and vr=6)
    let eng_jan = Engine::open_janowski(export_path("cubeless_prob5_512_512_256_256.bin"))
        .expect("open janowski")
        .with_bearoff(Arc::clone(&bo));
    for &vr_plies in &[0u16, 6u16] {
        let mut cfg1 = RolloutConfig::from_preset(RolloutPreset::Fast);
        cfg1.trials = 72;
        cfg1.batch_size = 36;
        cfg1.truncate_plies = Some(10);
        cfg1.vr_plies = vr_plies;
        cfg1.threads = 1;
        let mut cfg_mt = cfg1;
        cfg_mt.threads = all_threads;

        let r1 = eng_jan
            .rollout_moves(
                &cf_board,
                Some(cf_cube_state),
                &cf_cands,
                &cfg1,
                &cancel,
                |_| {},
            )
            .expect("jan 1t");
        let rm = eng_jan
            .rollout_moves(
                &cf_board,
                Some(cf_cube_state),
                &cf_cands,
                &cfg_mt,
                &cancel,
                |_| {},
            )
            .expect("jan mt");
        for (a, b) in r1.candidates.iter().zip(rm.candidates.iter()) {
            assert_eq!(a.index, b.index);
            assert_stats_bit_identical(
                &format!("Prob5Jan moves vr={vr_plies} cand={}", a.index),
                &a.stats,
                &b.stats,
            );
        }
    }

    // 1c) Cubeless Prob5 (vr=0 and vr=6) + Match 5a-3a (vr=0 and vr=6, moves & cube)
    let eng_p5 = Engine::open(export_path("cubeless_prob5_512_512_256_256.bin"))
        .expect("open prob5")
        .with_bearoff(Arc::clone(&bo));
    let ctx_5_3 = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);

    for &vr_plies in &[0u16, 6u16] {
        let mut cfg1 = RolloutConfig::from_preset(RolloutPreset::Fast);
        cfg1.trials = 72;
        cfg1.batch_size = 36;
        cfg1.truncate_plies = Some(10);
        cfg1.vr_plies = vr_plies;
        cfg1.threads = 1;
        let mut cfg_mt = cfg1;
        cfg_mt.threads = all_threads;

        let p1 = eng_p5
            .rollout_moves(&cl_board, None, &cl_cands, &cfg1, &cancel, |_| {})
            .expect("prob5 1t");
        let pm = eng_p5
            .rollout_moves(&cl_board, None, &cl_cands, &cfg_mt, &cancel, |_| {})
            .expect("prob5 mt");
        for (a, b) in p1.candidates.iter().zip(pm.candidates.iter()) {
            assert_eq!(a.index, b.index);
            assert_stats_bit_identical(
                &format!("Prob5 moves vr={vr_plies} cand={}", a.index),
                &a.stats,
                &b.stats,
            );
        }

        let m1 = eng_p5
            .rollout_match_moves(&cl_board, ctx_5_3, &cl_cands, &cfg1, &cancel, |_| {})
            .expect("match 1t");
        let mm = eng_p5
            .rollout_match_moves(&cl_board, ctx_5_3, &cl_cands, &cfg_mt, &cancel, |_| {})
            .expect("match mt");
        for (a, b) in m1.candidates.iter().zip(mm.candidates.iter()) {
            assert_eq!(a.index, b.index);
            assert_stats_bit_identical(
                &format!("Match 5a-3a moves vr={vr_plies} cand={}", a.index),
                &a.stats,
                &b.stats,
            );
        }

        let mc1 = eng_p5
            .rollout_match_cube(&cube_board, ctx_5_3, &cfg1, &cancel, |_| {})
            .expect("match cube 1t");
        let mcm = eng_p5
            .rollout_match_cube(&cube_board, ctx_5_3, &cfg_mt, &cancel, |_| {})
            .expect("match cube mt");
        assert_stats_bit_identical(
            &format!("Match cube ND vr={vr_plies}"),
            &mc1.no_double,
            &mcm.no_double,
        );
        assert_stats_bit_identical(
            &format!("Match cube DT vr={vr_plies}"),
            &mc1.double_take,
            &mcm.double_take,
        );
        assert_eq!(mc1.drop_value.to_bits(), mcm.drop_value.to_bits());
        assert_eq!(mc1.offer_double, mcm.offer_double);
        assert_eq!(mc1.take, mcm.take);
    }

    // 1d) DMP (Prob) and Equity + playout_plies=1 bit-exactness
    let eng_dmp = Engine::open(export_path("dmp_512_512_256_256.bin")).expect("open dmp");
    let eng_eq =
        Engine::open(export_path("cubeless_money_512_512_256_256.bin")).expect("open equity");
    let mut cfg1 = RolloutConfig::from_preset(RolloutPreset::Fast);
    cfg1.trials = 36;
    cfg1.batch_size = 36;
    cfg1.truncate_plies = Some(8);
    cfg1.vr_plies = 4;
    cfg1.threads = 1;
    let mut cfg_mt = cfg1;
    cfg_mt.threads = all_threads;

    let d1 = eng_dmp
        .rollout_moves(&cl_board, None, &cl_cands[..2], &cfg1, &cancel, |_| {})
        .expect("dmp 1t");
    let dm = eng_dmp
        .rollout_moves(&cl_board, None, &cl_cands[..2], &cfg_mt, &cancel, |_| {})
        .expect("dmp mt");
    for (a, b) in d1.candidates.iter().zip(dm.candidates.iter()) {
        assert_stats_bit_identical("DMP 1t==mt", &a.stats, &b.stats);
    }

    let e1 = eng_eq
        .rollout_moves(&cl_board, None, &cl_cands[..2], &cfg1, &cancel, |_| {})
        .expect("eq 1t");
    let em = eng_eq
        .rollout_moves(&cl_board, None, &cl_cands[..2], &cfg_mt, &cancel, |_| {})
        .expect("eq mt");
    for (a, b) in e1.candidates.iter().zip(em.candidates.iter()) {
        assert_stats_bit_identical("Equity 1t==mt", &a.stats, &b.stats);
    }

    // playout_plies = 1 determinism check (small trial count)
    let mut cfg_p1_1t = cfg1;
    cfg_p1_1t.trials = 18;
    cfg_p1_1t.batch_size = 18;
    cfg_p1_1t.truncate_plies = Some(4);
    cfg_p1_1t.vr_plies = 2;
    cfg_p1_1t.playout_plies = 1;
    cfg_p1_1t.threads = 1;
    let mut cfg_p1_mt = cfg_p1_1t;
    cfg_p1_mt.threads = all_threads;

    let p1_a = eng_p5
        .rollout_match_moves(
            &cl_board,
            ctx_5_3,
            &cl_cands[..2],
            &cfg_p1_1t,
            &cancel,
            |_| {},
        )
        .expect("match p1 1t");
    let p1_b = eng_p5
        .rollout_match_moves(
            &cl_board,
            ctx_5_3,
            &cl_cands[..2],
            &cfg_p1_mt,
            &cancel,
            |_| {},
        )
        .expect("match p1 mt");
    for (a, b) in p1_a.candidates.iter().zip(p1_b.candidates.iter()) {
        assert_stats_bit_identical("Match playout_plies=1", &a.stats, &b.stats);
    }
    println!("[PASS] 0-ULP 1t == {all_threads}t bit-exact determinism verified across all modes.");
}

// ── Test 2: Exact Unbiasedness on TIER_TS Bearoff Positions ──────────

#[test]
fn rollout_unbiased_on_tier_ts_bearoff() {
    let _guard = TIMING_LOCK.read().unwrap();
    let store = BearoffStore::open(export_path("bg_bearoff_c.bin")).expect("open bearoff");
    let bo: Arc<dyn BearoffLookup> = Arc::new(store);
    let ts_boards = load_ts_bearoff_boards();

    // Select 5 diverse TIER_TS positions with >= 5 checkers per side (so bearoff actually takes
    // multiple rolls and non-trivial cube action happens).
    let selected: Vec<BoardState> = ts_boards
        .into_iter()
        .filter(|b| {
            let w_left = 15 - b.off[0];
            let k_left = 15 - b.off[1];
            w_left >= 5
                && k_left >= 5
                && bo.exact_tier(b, false) == BearoffTier::TwoSided
                && bo.ts_win_prob(b).is_some_and(|p| p > 0.15 && p < 0.85)
        })
        .take(5)
        .collect();
    assert!(
        selected.len() >= 4,
        "expected >= 4 nontrivial TIER_TS boards, got {}",
        selected.len()
    );

    // Cubeless Prob5 with prob5_bearoff=true (exact optimal playout policy on TIER_TS)
    let mut eng_p5 = Engine::open(export_path("cubeless_prob5_512_512_256_256.bin"))
        .expect("open prob5")
        .with_bearoff(Arc::clone(&bo));
    let mut p5_cfg = *eng_p5.config();
    p5_cfg.prob5_bearoff = true;
    eng_p5.set_config(p5_cfg).unwrap();

    // Cubeful money with bearoff attached (exact optimal cubeful playout policy on TIER_TS)
    let eng_cf = Engine::open(export_path("cubeful_money_512_512_256_256.bin"))
        .expect("open cubeful")
        .with_bearoff(Arc::clone(&bo));

    let cancel = CancelToken::new();
    let mut bo_scratch = BearoffScratch::new();
    let cube = CubeState::centered(true);

    println!("=== TIER_TS Unbiasedness Check (disable_playout_bearoff = true) ===");
    for (idx, &board) in selected.iter().enumerate() {
        let exact_p = bo.ts_win_prob(&board).expect("ts_win_prob");
        let exact_cl_eq = 2.0 * exact_p - 1.0;
        let persp = cube.persp_for(board.turn);
        let exact_cf_v = bo
            .race_equity(&board, persp, true, true, &mut bo_scratch)
            .expect("race_equity V");
        let (exact_nd, exact_dt) = bo
            .race_cube_values(&board, persp, true, &mut bo_scratch)
            .expect("race_cube_values");

        for &vr_plies in &[0u16, 6u16] {
            let mut rcfg = RolloutConfig::from_preset(RolloutPreset::Fast);
            rcfg.trials = 1_296;
            rcfg.batch_size = 36;
            rcfg.truncate_plies = None;
            rcfg.vr_plies = vr_plies;
            rcfg.disable_playout_bearoff = true;
            rcfg.seed = 0x1000_0000_u64 + (idx as u64) * 100 + (vr_plies as u64);

            // 1) Cubeless Prob5 equity vs exact 2*P - 1
            let (_, _, st_cl) = eng_p5
                .rollout_position(&board, None, false, &rcfg, &cancel, |_, _| {})
                .expect("cubeless ts rollout");
            assert!(
                st_cl.mean_plies >= 2.0,
                "bearoff short-circuit must be disabled (mean_plies={})",
                st_cl.mean_plies
            );
            let err_cl = (st_cl.mean - exact_cl_eq).abs();
            let z_cl = if st_cl.std_err > 1e-9 {
                err_cl / st_cl.std_err
            } else {
                0.0
            };
            println!(
                "TS[{idx}] cubeless vr={vr_plies}: mean={:.5} exact={:.5} SE={:.5} z={:.2} plies={:.1}",
                st_cl.mean, exact_cl_eq, st_cl.std_err, z_cl, st_cl.mean_plies
            );
            if st_cl.std_err > 1e-9 {
                assert!(
                    err_cl <= 2.5 * st_cl.std_err,
                    "TS[{idx}] cubeless vr={vr_plies} biased: mean={} exact={} SE={} z={z_cl:.2}",
                    st_cl.mean,
                    exact_cl_eq,
                    st_cl.std_err
                );
            } else {
                assert!(
                    err_cl <= 1e-5,
                    "TS[{idx}] cubeless vr={vr_plies} zero-SE mismatch: {err_cl}"
                );
            }

            // 2) Match DMP (1a-1a) vs exact ts_win_prob
            let (_, _, st_dmp) = eng_p5
                .rollout_match_position(
                    &board,
                    MatchContext::dmp(),
                    false,
                    &rcfg,
                    &cancel,
                    |_, _| {},
                )
                .expect("match dmp ts rollout");
            let err_dmp = (st_dmp.mean - exact_p).abs();
            let z_dmp = if st_dmp.std_err > 1e-9 {
                err_dmp / st_dmp.std_err
            } else {
                0.0
            };
            println!(
                "TS[{idx}] match1a1a vr={vr_plies}: mean={:.5} exact={:.5} SE={:.5} z={:.2}",
                st_dmp.mean, exact_p, st_dmp.std_err, z_dmp
            );
            if st_dmp.std_err > 1e-9 {
                assert!(
                    err_dmp <= 2.5 * st_dmp.std_err,
                    "TS[{idx}] match1a1a vr={vr_plies} biased: mean={} exact={} SE={} z={z_dmp:.2}",
                    st_dmp.mean,
                    exact_p,
                    st_dmp.std_err
                );
            } else {
                assert!(err_dmp <= 1e-5);
            }

            // 3) Cubeful pre-cube V vs exact race_equity(..., fold=true)
            let (_, _, st_cf) = eng_cf
                .rollout_position(&board, Some(cube), true, &rcfg, &cancel, |_, _| {})
                .expect("cubeful V ts rollout");
            let err_cf = (st_cf.mean - exact_cf_v).abs();
            let z_cf = if st_cf.std_err > 1e-9 {
                err_cf / st_cf.std_err
            } else {
                0.0
            };
            println!(
                "TS[{idx}] cubefulV vr={vr_plies}: mean={:.5} exact={:.5} SE={:.5} z={:.2} plies={:.1}",
                st_cf.mean, exact_cf_v, st_cf.std_err, z_cf, st_cf.mean_plies
            );
            if st_cf.std_err > 1e-9 {
                assert!(
                    err_cf <= 2.5 * st_cf.std_err,
                    "TS[{idx}] cubefulV vr={vr_plies} biased: mean={} exact={} SE={} z={z_cf:.2}",
                    st_cf.mean,
                    exact_cf_v,
                    st_cf.std_err
                );
            } else {
                assert!(
                    err_cf <= 1e-5,
                    "TS[{idx}] cubefulV vr={vr_plies} zero-SE mismatch: {err_cf}"
                );
            }

            // 4) Cubeful cube rollout (NoDouble & DoubleTake) vs exact race_cube_values
            let cr = eng_cf
                .rollout_cube(&board, cube, &rcfg, &cancel, |_| {})
                .expect("cubeful cube ts rollout");
            let err_nd = (cr.no_double.mean - exact_nd).abs();
            let z_nd = if cr.no_double.std_err > 1e-9 {
                err_nd / cr.no_double.std_err
            } else {
                0.0
            };
            let err_dt = (cr.double_take.mean - exact_dt).abs();
            let z_dt = if cr.double_take.std_err > 1e-9 {
                err_dt / cr.double_take.std_err
            } else {
                0.0
            };
            println!(
                "TS[{idx}] cubeRoll vr={vr_plies}: ND={:.5}(ex={:.5},z={:.2}) DT={:.5}(ex={:.5},z={:.2})",
                cr.no_double.mean, exact_nd, z_nd, cr.double_take.mean, exact_dt, z_dt
            );
            if cr.no_double.std_err > 1e-9 {
                assert!(
                    err_nd <= 2.5 * cr.no_double.std_err,
                    "TS[{idx}] cube ND vr={vr_plies} biased: z={z_nd:.2}"
                );
            } else {
                assert!(err_nd <= 1e-5);
            }
            if cr.double_take.std_err > 1e-9 {
                assert!(
                    err_dt <= 2.5 * cr.double_take.std_err,
                    "TS[{idx}] cube DT vr={vr_plies} biased: z={z_dt:.2}"
                );
            } else {
                assert!(err_dt <= 1e-5);
            }
        }
    }
}

// ── Test 3: Variance Reduction >= 40x Gate ───────────────────────────

#[test]
fn rollout_variance_reduction_at_least_40x() {
    let _guard = TIMING_LOCK.read().unwrap();
    let bo: Arc<dyn BearoffLookup> =
        Arc::new(BearoffStore::open(export_path("bg_bearoff_c.bin")).expect("open bearoff"));
    let (cf_checker, _) = load_cubeful_pool();
    let cl_pool = load_cubeless_pool();
    let cancel = CancelToken::new();

    // Pick 3 diverse contact/midgame positions with both sides still in contact.
    let cf_positions: Vec<(BoardState, CubeState, (i32, i32))> = cf_checker
        .iter()
        .filter(|(b, _, d)| b.off == [0, 0] && legal_candidates(b, *d, 5).len() >= 3)
        .copied()
        .take(3)
        .collect();
    let cl_positions: Vec<(BoardState, (i32, i32))> = cl_pool
        .iter()
        .filter(|(b, d)| b.off == [0, 0] && legal_candidates(b, *d, 5).len() >= 3)
        .copied()
        .take(3)
        .collect();

    let eng_cf = Engine::open(export_path("cubeful_money_512_512_256_256.bin"))
        .expect("open cubeful")
        .with_bearoff(Arc::clone(&bo));
    let eng_jan = Engine::open_janowski(export_path("cubeless_prob5_512_512_256_256.bin"))
        .expect("open janowski")
        .with_bearoff(Arc::clone(&bo));
    let mut eng_p5 = Engine::open(export_path("cubeless_prob5_512_512_256_256.bin"))
        .expect("open prob5")
        .with_bearoff(Arc::clone(&bo));
    let mut p5_cfg = *eng_p5.config();
    p5_cfg.board_sanity = true;
    eng_p5.set_config(p5_cfg).unwrap();

    // Truncated 12-ply VR (RolloutPreset::Std horizon, 360 trials = 10 balanced 36-trial blocks).
    let mut cfg_std = RolloutConfig::from_preset(RolloutPreset::Std);
    cfg_std.trials = 360;
    cfg_std.batch_size = 36;

    // 3a) Money Cubeful 12-ply truncated VR across 3 contact positions
    let mut cf_vrs = Vec::new();
    for (b, c, d) in &cf_positions {
        let cands = legal_candidates(b, *d, 3);
        let r = eng_cf
            .rollout_moves(b, Some(*c), &cands, &cfg_std, &cancel, |_| {})
            .expect("cf vr");
        cf_vrs.extend(r.candidates.iter().map(|cand| cand.stats.vr_factor));
    }
    let mean_vr_cf = cf_vrs.iter().sum::<f64>() / cf_vrs.len() as f64;
    let min_vr_cf = cf_vrs.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "VR [Money Cubeful, 12-ply trunc, vr=12]: mean={mean_vr_cf:.1}x min={min_vr_cf:.1}x (n={})",
        cf_vrs.len()
    );
    assert!(
        mean_vr_cf >= 40.0 && min_vr_cf >= 40.0,
        "Money Cubeful VR factor mean={mean_vr_cf:.1}x min={min_vr_cf:.1}x < 40x gate!"
    );

    // 3b) Money Prob5Jan 12-ply truncated VR across 3 contact positions
    let mut jan_vrs = Vec::new();
    for (b, c, d) in &cf_positions {
        let cands = legal_candidates(b, *d, 3);
        let r = eng_jan
            .rollout_moves(b, Some(*c), &cands, &cfg_std, &cancel, |_| {})
            .expect("jan vr");
        jan_vrs.extend(r.candidates.iter().map(|cand| cand.stats.vr_factor));
    }
    let mean_vr_jan = jan_vrs.iter().sum::<f64>() / jan_vrs.len() as f64;
    let min_vr_jan = jan_vrs.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "VR [Money Prob5Jan, 12-ply trunc, vr=12]: mean={mean_vr_jan:.1}x min={min_vr_jan:.1}x"
    );
    assert!(
        mean_vr_jan >= 40.0 && min_vr_jan >= 40.0,
        "Money Prob5Jan VR factor mean={mean_vr_jan:.1}x min={min_vr_jan:.1}x < 40x gate!"
    );

    // 3c) Cubeless Prob5 12-ply truncated VR across 3 contact positions
    let mut p5_vrs = Vec::new();
    for (b, d) in &cl_positions {
        let cands = legal_candidates(b, *d, 3);
        let r = eng_p5
            .rollout_moves(b, None, &cands, &cfg_std, &cancel, |_| {})
            .expect("p5 vr");
        p5_vrs.extend(r.candidates.iter().map(|cand| cand.stats.vr_factor));
    }
    let mean_vr_p5 = p5_vrs.iter().sum::<f64>() / p5_vrs.len() as f64;
    let min_vr_p5 = p5_vrs.iter().copied().fold(f64::INFINITY, f64::min);
    println!("VR [Cubeless Prob5, 12-ply trunc, vr=12]: mean={mean_vr_p5:.1}x min={min_vr_p5:.1}x");
    assert!(
        mean_vr_p5 >= 40.0 && min_vr_p5 >= 40.0,
        "Cubeless Prob5 VR factor mean={mean_vr_p5:.1}x min={min_vr_p5:.1}x < 40x gate!"
    );

    // 3d) Match 5a-3a 12-ply truncated VR across 3 contact positions
    let ctx_5_3 = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);
    let mut match_vrs = Vec::new();
    for (b, d) in &cl_positions {
        let cands = legal_candidates(b, *d, 3);
        let r = eng_p5
            .rollout_match_moves(b, ctx_5_3, &cands, &cfg_std, &cancel, |_| {})
            .expect("match vr");
        match_vrs.extend(r.candidates.iter().map(|cand| cand.stats.vr_factor));
    }
    let mean_vr_match = match_vrs.iter().sum::<f64>() / match_vrs.len() as f64;
    let min_vr_match = match_vrs.iter().copied().fold(f64::INFINITY, f64::min);
    println!(
        "VR [Match 5a-3a, 12-ply trunc, vr=12]: mean={mean_vr_match:.1}x min={min_vr_match:.1}x"
    );
    assert!(
        mean_vr_match >= 40.0,
        "Match 5a-3a mean VR factor {mean_vr_match:.1}x < 40x gate!"
    );

    // 3e) Full-game VR (all plies VR'd, vr_plies = 512) on Money Cubeful & Match 5a-3a (108 trials)
    let mut cfg_full_vr = RolloutConfig::from_preset(RolloutPreset::Std);
    cfg_full_vr.trials = 108;
    cfg_full_vr.batch_size = 36;
    cfg_full_vr.truncate_plies = None;
    cfg_full_vr.vr_plies = 512;

    let (cf_board, cf_cube, _) = cf_positions[0];

    let (_, _, st_full_cf) = eng_cf
        .rollout_position(
            &cf_board,
            Some(cf_cube),
            false,
            &cfg_full_vr,
            &cancel,
            |_, _| {},
        )
        .expect("full vr cf");
    println!(
        "VR [Money Cubeful, full-game VR]: factor={:.1}x (SE={:.5}, raw_SE={:.5}, plies={:.1})",
        st_full_cf.vr_factor, st_full_cf.std_err, st_full_cf.raw_std_err, st_full_cf.mean_plies
    );
    assert!(
        st_full_cf.vr_factor >= 40.0,
        "Full-game Money Cubeful VR factor {:.1}x < 40x!",
        st_full_cf.vr_factor
    );

    let (_, _, st_full_match) = eng_p5
        .rollout_match_position(&cf_board, ctx_5_3, false, &cfg_full_vr, &cancel, |_, _| {})
        .expect("full vr match");
    println!(
        "VR [Match 5a-3a, full-game VR]: factor={:.1}x (SE={:.5}, raw_SE={:.5}, plies={:.1})",
        st_full_match.vr_factor,
        st_full_match.std_err,
        st_full_match.raw_std_err,
        st_full_match.mean_plies
    );
    assert!(
        st_full_match.vr_factor >= 40.0,
        "Full-game Match 5a-3a VR factor {:.1}x < 40x!",
        st_full_match.vr_factor
    );
}

// ── Test 4: Match-Safe Bearoff Spy in Rollouts ───────────────────────

struct MatchSafeSpyBearoff {
    inner: BearoffStore,
    ts_calls: AtomicUsize,
    exact_probs5_calls: AtomicUsize,
}

impl BearoffLookup for MatchSafeSpyBearoff {
    fn exact_tier(&self, board: &BoardState, hazard: bool) -> BearoffTier {
        assert!(
            !hazard,
            "FORBIDDEN: match rollout queried exact_tier with hazard=true!"
        );
        self.inner.exact_tier(board, false)
    }

    fn exact_probs5(&self, board: &BoardState) -> Option<[f64; 5]> {
        self.exact_probs5_calls.fetch_add(1, Ordering::Relaxed);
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
        panic!("FORBIDDEN: match rollout called money-only BearoffLookup::race_equity!");
    }

    fn race_cube_values(
        &self,
        _board: &BoardState,
        _persp: CubePerspective,
        _hazard: bool,
        _scratch: &mut BearoffScratch,
    ) -> Option<(f64, f64)> {
        panic!("FORBIDDEN: match rollout called money-only BearoffLookup::race_cube_values!");
    }

    fn may_reach(&self, board: &BoardState, plies: i32, _hazard: bool) -> bool {
        self.inner.may_reach(board, plies, false)
    }
}

#[test]
fn match_rollout_never_calls_money_bearoff_equity() {
    let _guard = TIMING_LOCK.read().unwrap();
    let store = BearoffStore::open(export_path("bg_bearoff_c.bin")).expect("open bearoff");
    let spy = Arc::new(MatchSafeSpyBearoff {
        inner: store,
        ts_calls: AtomicUsize::new(0),
        exact_probs5_calls: AtomicUsize::new(0),
    });
    let spy_trait: Arc<dyn BearoffLookup> = spy.clone();
    let eng = Engine::open(export_path("cubeless_prob5_512_512_256_256.bin"))
        .expect("open prob5")
        .with_bearoff(spy_trait);

    let ts_board = load_ts_bearoff_boards()
        .into_iter()
        .find(|b| 15 - b.off[0] >= 5 && 15 - b.off[1] >= 5)
        .expect("ts board");
    let haz_board = sample_haz_bearoff_board();
    let gammon_board = sample_gammon_bearoff_board();
    let ctx = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);
    let cancel = CancelToken::new();

    let mut cfg = RolloutConfig::from_preset(RolloutPreset::Fast);
    cfg.trials = 36;
    cfg.batch_size = 36;
    cfg.truncate_plies = None;
    cfg.vr_plies = 4;

    for (name, board) in [
        ("TIER_TS", ts_board),
        ("TIER_HAZ", haz_board),
        ("gammon_bearoff", gammon_board),
    ] {
        let cands = legal_candidates(&board, (6, 4), 3);
        let r = eng
            .rollout_match_moves(&board, ctx, &cands, &cfg, &cancel, |_| {})
            .unwrap_or_else(|e| panic!("match rollout_moves failed on {name}: {e}"));
        assert_eq!(r.completed_trials, 36);
        let cr = eng
            .rollout_match_cube(&board, ctx, &cfg, &cancel, |_| {})
            .unwrap_or_else(|e| panic!("match rollout_cube failed on {name}: {e}"));
        assert_eq!(cr.completed_trials, 36);
    }

    let ts_n = spy.ts_calls.load(Ordering::Relaxed);
    let ep5_n = spy.exact_probs5_calls.load(Ordering::Relaxed);
    println!(
        "[PASS] Match-safe bearoff spy: 0 money calls, ts_win_prob={ts_n}, exact_probs5={ep5_n}"
    );
    assert!(ts_n > 0, "expected ts_win_prob to be called");
    assert!(ep5_n > 0, "expected exact_probs5 to be called");
}

// ── Test 5: Fast Cancellation (< 25 ms, aim < 5 ms) & Streaming ──────

#[test]
fn rollout_fast_cancellation_and_monotonic_streaming() {
    let _exclusive = TIMING_LOCK.write().unwrap();
    let bo: Arc<dyn BearoffLookup> =
        Arc::new(BearoffStore::open(export_path("bg_bearoff_c.bin")).expect("open bearoff"));
    let eng_cf = Engine::open(export_path("cubeful_money_512_512_256_256.bin"))
        .expect("open cubeful")
        .with_bearoff(bo);
    let (cf_checker, _) = load_cubeful_pool();
    let (board, cube, dice) = cf_checker
        .iter()
        .find(|(b, _, d)| b.off == [0, 0] && legal_candidates(b, *d, 5).len() >= 5)
        .copied()
        .expect("contact pos");
    let cands = legal_candidates(&board, dice, 5);

    // 5a) Pre-cancelled token returns Err(SearchError::Cancelled) immediately.
    let pre_cancel = CancelToken::new();
    pre_cancel.cancel();
    let cfg_fast = RolloutConfig::from_preset(RolloutPreset::Fast);
    let t0 = Instant::now();
    let res = eng_cf.rollout_moves(&board, Some(cube), &cands, &cfg_fast, &pre_cancel, |_| {
        panic!("on_progress must not fire on pre-cancelled rollout");
    });
    assert!(matches!(res, Err(SearchError::Cancelled)));
    assert!(t0.elapsed() < Duration::from_millis(5));

    // 5b) Monotonic streaming on calling thread.
    let caller_tid = thread::current().id();
    let cancel_ok = CancelToken::new();
    let mut cfg_stream = RolloutConfig::from_preset(RolloutPreset::Fast);
    cfg_stream.trials = 144;
    cfg_stream.batch_size = 36;
    cfg_stream.truncate_plies = Some(8);
    cfg_stream.vr_plies = 0;

    let mut seen_counts = Vec::new();
    let stream_res = eng_cf
        .rollout_moves(
            &board,
            Some(cube),
            &cands,
            &cfg_stream,
            &cancel_ok,
            |prog| {
                assert_eq!(
                    thread::current().id(),
                    caller_tid,
                    "on_progress must execute strictly on the calling thread"
                );
                assert_eq!(prog.target_trials, 144);
                assert_eq!(prog.candidates.len(), cands.len());
                assert_eq!(prog.candidates[0].stats.diff_vs_best, 0.0);
                assert_eq!(prog.candidates[0].stats.diff_std_err, 0.0);
                seen_counts.push(prog.completed_trials);
            },
        )
        .expect("streaming rollout");
    assert!(!stream_res.cancelled);
    assert_eq!(stream_res.completed_trials, 144);
    assert_eq!(seen_counts, vec![36, 72, 108, 144]);

    // 5c) Mid-rollout cancellation latency (< 25 ms, aiming < 5 ms) on 14-core Std VR rollout.
    let cancel_mid = CancelToken::new();
    let cancel_trigger = cancel_mid.clone();
    let mut cfg_heavy = RolloutConfig::from_preset(RolloutPreset::Std);
    cfg_heavy.trials = 2_592;
    cfg_heavy.batch_size = 36;

    // Warm up the 14-core pool before measuring cancel latency.
    let mut warm_cfg = cfg_stream;
    warm_cfg.trials = 36;
    let _ = eng_cf.rollout_moves(&board, Some(cube), &cands, &warm_cfg, &cancel_ok, |_| {});

    let cancel_time_slot = Arc::new(std::sync::Mutex::new(None::<Instant>));
    let cancel_time_writer = Arc::clone(&cancel_time_slot);

    let handle = thread::spawn(move || {
        thread::sleep(Duration::from_millis(80));
        let now = Instant::now();
        *cancel_time_writer.lock().unwrap() = Some(now);
        cancel_trigger.cancel();
    });

    let mid_res = eng_cf.rollout_moves(&board, Some(cube), &cands, &cfg_heavy, &cancel_mid, |_| {});
    let done_at = Instant::now();
    handle.join().unwrap();

    let cancelled_at = cancel_time_slot
        .lock()
        .unwrap()
        .expect("timer thread must have fired");
    let cancel_latency = done_at.saturating_duration_since(cancelled_at);
    let cancel_ms = cancel_latency.as_secs_f64() * 1_000.0;

    match mid_res {
        Err(SearchError::Cancelled) => {
            println!("[PASS] Mid-rollout cancel returned Err(Cancelled) in {cancel_ms:.2} ms (0 batches completed)");
        }
        Ok(partial) => {
            assert!(partial.cancelled, "partial result must set cancelled=true");
            assert!(
                partial.completed_trials < cfg_heavy.trials,
                "cancelled rollout should stop before target_trials"
            );
            println!(
                "[PASS] Mid-rollout cancel returned partial Ok({} trials) in {cancel_ms:.2} ms",
                partial.completed_trials
            );
        }
        Err(other) => panic!("unexpected error on cancel: {other}"),
    }
    assert!(
        cancel_ms < 25.0,
        "cancellation latency {cancel_ms:.2} ms exceeded 25 ms gate!"
    );

    // 5d) Mid-rollout cancel from inside `on_progress` after batch 1 yields partial Ok(36 trials).
    let cancel_after_b1 = CancelToken::new();
    let cancel_cb = cancel_after_b1.clone();
    let partial = eng_cf
        .rollout_moves(
            &board,
            Some(cube),
            &cands,
            &cfg_stream,
            &cancel_after_b1,
            move |p| {
                if p.completed_trials >= 36 {
                    cancel_cb.cancel();
                }
            },
        )
        .expect("partial rollout after 1 batch");
    assert!(partial.cancelled);
    assert_eq!(partial.completed_trials, 36);
}

// ── Test 6: Validation & Error Handling ──────────────────────────────

#[test]
fn rollout_validation_and_error_cases() {
    let eng_dmp = Engine::open(export_path("dmp_512_512_256_256.bin")).expect("open dmp");
    let eng_cf = Engine::open(export_path("cubeful_money_512_512_256_256.bin")).expect("open cf");
    let board = BoardState::initial();
    let cancel = CancelToken::new();
    let cfg = RolloutConfig::from_preset(RolloutPreset::Fast);

    // Unsupported mode: rollout_cube on DMP, rollout_match_moves on Cubeful
    assert!(matches!(
        eng_dmp.rollout_cube(&board, CubeState::centered(true), &cfg, &cancel, |_| {}),
        Err(SearchError::IncompatibleModel(_))
    ));
    assert!(matches!(
        eng_cf.rollout_match_moves(&board, MatchContext::dmp(), &[], &cfg, &cancel, |_| {}),
        Err(SearchError::UnsupportedMode)
    ));

    // Missing cube on Cubeful
    assert!(matches!(
        eng_cf.rollout_moves(&board, None, &[], &cfg, &cancel, |_| {}),
        Err(SearchError::MissingCube)
    ));

    // Invalid config parameters
    let mut bad = cfg;
    bad.trials = 0;
    assert!(matches!(
        bad.validate(),
        Err(SearchError::InvalidArguments(_))
    ));
    bad.trials = 36;
    bad.batch_size = 0;
    assert!(matches!(
        bad.validate(),
        Err(SearchError::InvalidArguments(_))
    ));
    bad.batch_size = 36;
    bad.playout_plies = 2;
    assert!(matches!(
        bad.validate(),
        Err(SearchError::InvalidArguments(_))
    ));
}
