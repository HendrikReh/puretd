//! Phase 6 optional threshold-gated 3-ply expectimax falsification harness.
//!
//! Measures the exact hard kill gate from `experiments/rust_nply/PLAN.md`:
//! 1. Latency on 10 P-cores: cubeful threshold-gated 3-ply <= 10 s on contact positions.
//! 2. Pruning loss vs wide/exact 3-ply on contact positions: <= 0.02 PR.
//! 3. Strength gain over `analysis-2ply`: >= 0.05 PR (or >= 20% of remaining error)
//!    on rollout-grade contact+cube benchmarks.

use std::collections::HashMap;
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::Instant;

use puretd_nn::Model;
use puretd_search::leaves::flip_scalar;
use puretd_search::{
    BearoffStore, CancelToken, CubeEval, CubeOwner, CubeState, Engine, EngineMode, MoveFilter,
    RolloutConfig, RolloutPreset, SearchConfig, SearchScratch,
};
use puretd_sys::{BoardState, BLACK, WHITE};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct RolloutMove {
    board: [i32; 26],
    equity: f64,
    #[serde(default)]
    cubeless_equity: f64,
    #[serde(default)]
    eval_level: String,
}

#[derive(Debug, Deserialize)]
struct RolloutRecord {
    kind: String,
    board: [i32; 26],
    dice: Option<[i32; 2]>,
    cube_value: i32,
    cube_owner: String,
    #[serde(default)]
    away1: i32,
    #[serde(default)]
    away2: i32,
    #[serde(default)]
    is_beaver: bool,
    #[serde(default)]
    eval_level: String,
    #[serde(default)]
    moves: Vec<RolloutMove>,
    #[serde(default)]
    equity_nd: f64,
    #[serde(default)]
    equity_dt: f64,
    #[serde(default)]
    equity_dp: f64,
    #[serde(default)]
    should_double_ref: bool,
    #[serde(default)]
    should_take_ref: bool,
}

#[derive(Clone)]
struct CheckerCase {
    source: String,
    board: BoardState,
    dice: (i32, i32),
    cube: CubeState,
    /// Map from post-move `bgsage` 26-array to (cubeful_eq, cubeless_eq, is_rollout).
    move_eqs: HashMap<[i32; 26], (f64, f64, bool)>,
    best_cf: f64,
    best_cbl: f64,
}

#[derive(Clone)]
struct CubeCase {
    source: String,
    board: BoardState,
    cube: CubeState,
    eq_nd: f64,
    eq_dt: f64,
    eq_dp: f64,
    ref_double: bool,
    ref_take: bool,
}

fn bgsage_to_board_white(b: &[i32; 26]) -> BoardState {
    let mut points = [0i32; 24];
    let mut w_on = 0i32;
    let mut k_on = 0i32;
    for i in 0..24 {
        let v = b[i + 1];
        points[i] = v;
        if v > 0 {
            w_on += v;
        } else if v < 0 {
            k_on += -v;
        }
    }
    let w_bar = b[25];
    let k_bar = b[0];
    BoardState {
        points,
        bar: [w_bar, k_bar],
        off: [15 - w_on - w_bar, 15 - k_on - k_bar],
        turn: WHITE,
    }
}

fn board_to_bgsage_white(s: &BoardState) -> [i32; 26] {
    let mut out = [0i32; 26];
    out[0] = s.bar[BLACK as usize];
    out[25] = s.bar[WHITE as usize];
    out[1..25].copy_from_slice(&s.points);
    out
}

fn has_contact(b: &[i32; 26]) -> bool {
    if b[0] > 0 || b[25] > 0 {
        return true;
    }
    let mut p_hi = 0usize;
    let mut o_lo = 25usize;
    for (i, &cnt) in b.iter().enumerate().take(25).skip(1) {
        if cnt > 0 {
            p_hi = i;
        }
        if cnt < 0 && o_lo == 25 {
            o_lo = i;
        }
    }
    p_hi > o_lo
}

fn parse_cube(value: i32, owner: &str, jacoby: bool) -> Option<CubeState> {
    let o = match owner {
        "centered" => CubeOwner::Centered,
        "player" => CubeOwner::White,
        "opponent" => CubeOwner::Black,
        _ => return None,
    };
    Some(CubeState {
        owner: o,
        value: value.max(1) as u32,
        jacoby,
    })
}

fn load_jsonl_suite(
    dir: &Path,
    files: &[(&str, usize, usize)], // (filename, max_checker, max_cube)
    stride: usize,
) -> (Vec<CheckerCase>, Vec<CubeCase>) {
    let mut checkers = Vec::new();
    let mut cubes = Vec::new();

    for &(fname, max_chk, max_cb) in files {
        let path = dir.join(fname);
        let Ok(file) = File::open(&path) else {
            eprintln!("WARN: missing {}", path.display());
            continue;
        };
        let reader = BufReader::new(file);
        let mut seen_chk = 0usize;
        let mut seen_cb = 0usize;
        let mut kept_chk = 0usize;
        let mut kept_cb = 0usize;

        for line in reader.lines().map_while(Result::ok) {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(rec) = serde_json::from_str::<RolloutRecord>(trimmed) else {
                continue;
            };
            if rec.away1 != 0 || rec.away2 != 0 {
                continue;
            }
            if !has_contact(&rec.board) {
                continue;
            }
            let Some(cube) = parse_cube(rec.cube_value, &rec.cube_owner, true) else {
                continue;
            };
            let board = bgsage_to_board_white(&rec.board);

            if rec.kind == "checker" && kept_chk < max_chk {
                let Some(dice) = rec.dice else { continue };
                if rec.moves.len() < 2 {
                    continue;
                }
                let n_ro = rec
                    .moves
                    .iter()
                    .filter(|m| m.eval_level == "Rollout")
                    .count();
                if n_ro < 2 {
                    continue;
                }
                let idx = seen_chk;
                seen_chk += 1;
                if !idx.is_multiple_of(stride) {
                    continue;
                }
                let mut move_eqs = HashMap::with_capacity(rec.moves.len());
                let mut best_cf = f64::NEG_INFINITY;
                let mut best_cbl = f64::NEG_INFINITY;
                for m in &rec.moves {
                    let is_ro = m.eval_level == "Rollout";
                    if m.equity > best_cf {
                        best_cf = m.equity;
                    }
                    if m.cubeless_equity > best_cbl {
                        best_cbl = m.cubeless_equity;
                    }
                    move_eqs.insert(m.board, (m.equity, m.cubeless_equity, is_ro));
                }
                checkers.push(CheckerCase {
                    source: fname.to_string(),
                    board,
                    dice: (dice[0], dice[1]),
                    cube,
                    move_eqs,
                    best_cf,
                    best_cbl,
                });
                kept_chk += 1;
            } else if rec.kind == "cube" && kept_cb < max_cb {
                if rec.is_beaver || rec.eval_level != "Rollout" || cube.owner == CubeOwner::Black {
                    continue;
                }
                let idx = seen_cb;
                seen_cb += 1;
                if !idx.is_multiple_of(stride) {
                    continue;
                }
                cubes.push(CubeCase {
                    source: fname.to_string(),
                    board,
                    cube,
                    eq_nd: rec.equity_nd,
                    eq_dt: rec.equity_dt,
                    eq_dp: rec.equity_dp,
                    ref_double: rec.should_double_ref,
                    ref_take: rec.should_take_ref,
                });
                kept_cb += 1;
            }
        }
    }

    (checkers, cubes)
}

#[derive(Default)]
struct LatencyStats {
    secs: Vec<f64>,
}

impl LatencyStats {
    fn push(&mut self, s: f64) {
        self.secs.push(s);
    }
    fn summary(&self) -> (f64, f64, f64, f64, f64) {
        if self.secs.is_empty() {
            return (0.0, 0.0, 0.0, 0.0, 0.0);
        }
        let mut v = self.secs.clone();
        v.sort_by(|a, b| a.total_cmp(b));
        let n = v.len();
        let mean = v.iter().sum::<f64>() / n as f64;
        let pct = |p: f64| v[((n as f64 - 1.0) * p).round() as usize];
        (mean, pct(0.50), pct(0.90), pct(0.95), v[n - 1])
    }
}

fn paired_pr_stats(err_a: &[f64], err_b: &[f64]) -> (f64, f64, f64, f64, usize, usize, usize) {
    // Delta = (err_a - err_b) * 500 -> POSITIVE means B is better than A.
    let n = err_a.len().min(err_b.len());
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0, 0, 0);
    }
    let mut diffs = Vec::with_capacity(n);
    let mut wins = 0usize;
    let mut losses = 0usize;
    let mut ties = 0usize;
    for i in 0..n {
        let d = (err_a[i] - err_b[i]) * 500.0;
        if d > 1e-9 {
            wins += 1;
        } else if d < -1e-9 {
            losses += 1;
        } else {
            ties += 1;
        }
        diffs.push(d);
    }
    let mean = diffs.iter().sum::<f64>() / n as f64;
    let var = if n > 1 {
        diffs.iter().map(|&d| (d - mean) * (d - mean)).sum::<f64>() / (n as f64 - 1.0)
    } else {
        0.0
    };
    let se = (var / n as f64).sqrt();
    let z = if se > 0.0 { mean / se } else { 0.0 };
    (mean, se, z, 1.96 * se, wins, losses, ties)
}

fn checker_error(case: &CheckerCase, picked: &BoardState, cubeful: bool) -> Option<f64> {
    let key = board_to_bgsage_white(picked);
    if let Some(&(cf, cbl, _)) = case.move_eqs.get(&key) {
        let best = if cubeful { case.best_cf } else { case.best_cbl };
        let val = if cubeful { cf } else { cbl };
        Some((best - val).max(0.0))
    } else {
        None
    }
}

fn cube_error(case: &CubeCase, eval: &CubeEval) -> (f64, f64) {
    // Double error (doubler's decision)
    let opt = case.eq_nd.max(case.eq_dt.min(case.eq_dp));
    let chosen_eq = if eval.should_double {
        case.eq_dt.min(case.eq_dp)
    } else {
        case.eq_nd
    };
    let double_err = (opt - chosen_eq).max(0.0);

    // Take/pass error (responder's decision, scored when ref doubles or strat doubles)
    let take_err = if case.ref_double || eval.should_double {
        if eval.should_take != case.ref_take {
            (case.eq_dt - case.eq_dp).abs()
        } else {
            0.0
        }
    } else {
        0.0
    };
    (double_err, take_err)
}

/// Progressive 2-ply -> 3-ply checker play analysis:
/// 1. Run `engine_2ply` at 2-ply to rank legal moves.
/// 2. Apply `root_3ply_filter` to the 2-ply equities.
/// 3. If >= 2 non-terminal moves survive (or `always_eval_single`), evaluate survivors
///    in one flat parallel 3-ply pass using `engine_3ply`.
#[allow(clippy::too_many_arguments)]
fn run_progressive_3ply_checker(
    engine_2ply: &Engine,
    engine_3ply: &Engine,
    board: &BoardState,
    dice: (i32, i32),
    cube: Option<CubeState>,
    root_3ply_filter: MoveFilter,
    skip_if_single: bool,
    scratch: &mut SearchScratch,
) -> (BoardState, usize, f64) {
    let t0 = Instant::now();
    let moves2 = engine_2ply
        .analyze_moves(board, dice, cube, 2, scratch)
        .expect("2-ply checker analysis failed");
    if moves2.len() <= 1 {
        return (
            moves2[0].play.resulting_state,
            moves2.len(),
            t0.elapsed().as_secs_f64(),
        );
    }

    let n = moves2.len();
    let scores: Vec<f64> = moves2.iter().map(|m| m.score).collect();
    let is_term: Vec<bool> = moves2
        .iter()
        .map(|m| m.play.resulting_state.is_game_over())
        .collect();
    let mut order = Vec::with_capacity(n);
    let mut keep = vec![false; n];
    root_3ply_filter.apply(&scores, &is_term, &mut order, &mut keep);

    let mut cands: Vec<(usize, BoardState)> = Vec::new();
    let mut best_term: Option<(usize, f64)> = None;
    for (i, m) in moves2.iter().enumerate() {
        if is_term[i] {
            if best_term.is_none_or(|(_, bv)| m.score > bv) {
                best_term = Some((i, m.score));
            }
        } else if keep[i] {
            cands.push((i, m.play.resulting_state));
        }
    }

    let n_kept = cands.len();
    if n_kept == 0 || (skip_if_single && n_kept == 1 && best_term.is_none()) {
        return (
            moves2[0].play.resulting_state,
            n_kept,
            t0.elapsed().as_secs_f64(),
        );
    }

    let res3 = engine_3ply
        .eval_candidates_at_depth(&cands, cube, 3, scratch)
        .expect("3-ply checker analysis failed");

    let mode = engine_3ply.mode();
    let mut best_idx = 0usize;
    let mut best_val = f64::NEG_INFINITY;
    if let Some((ti, tv)) = best_term {
        best_idx = ti;
        best_val = tv;
    }
    for (&(orig_i, _), &(opp_v, _)) in cands.iter().zip(res3.iter()) {
        let v = flip_scalar(mode, opp_v);
        if v > best_val {
            best_val = v;
            best_idx = orig_i;
        }
    }
    (
        moves2[best_idx].play.resulting_state,
        n_kept,
        t0.elapsed().as_secs_f64(),
    )
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut mode_str = "cubeful".to_string();
    let mut n_checker = 60usize;
    let mut n_cube = 60usize;
    let mut exact_check = 0usize;
    let mut stride = 7usize;
    let mut threads = 10usize;
    let mut root_min_keep = 1usize;
    let mut skip_3ply = false;
    let mut rollout_cube = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--skip-3ply" => {
                skip_3ply = true;
            }
            "--rollout-cube" => {
                rollout_cube = true;
            }
            "--mode" => {
                i += 1;
                mode_str = args[i].clone();
            }
            "--n-checker" => {
                i += 1;
                n_checker = args[i].parse().unwrap();
            }
            "--n-cube" => {
                i += 1;
                n_cube = args[i].parse().unwrap();
            }
            "--exact-check" => {
                i += 1;
                exact_check = args[i].parse().unwrap();
            }
            "--stride" => {
                i += 1;
                stride = args[i].parse().unwrap();
            }
            "--threads" => {
                i += 1;
                threads = args[i].parse().unwrap();
            }
            "--root-min-keep" => {
                i += 1;
                root_min_keep = args[i].parse().unwrap();
            }
            other => {
                eprintln!("Unknown arg: {other}");
                std::process::exit(2);
            }
        }
        i += 1;
    }

    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let puretd_root = manifest.parent().unwrap().parent().unwrap();
    let exports_dir = puretd_root.join("local-exports");
    let bgsage_bench_dir = puretd_root
        .parent()
        .unwrap()
        .join("bgsage/backgame_ref_positions/benchmark");

    let (mode, model_name, is_cubeful_ref) = match mode_str.as_str() {
        "cubeful" => (
            EngineMode::Cubeful,
            "cubeful_money_512_512_256_256.bin",
            true,
        ),
        "prob5jan" => (
            EngineMode::Prob5Jan,
            "cubeless_prob5_512_512_256_256.bin",
            true,
        ),
        "prob5" => (
            EngineMode::Prob5,
            "cubeless_prob5_512_512_256_256.bin",
            false,
        ),
        other => panic!("Unsupported --mode {other} (use cubeful | prob5jan | prob5)"),
    };

    let model_path = exports_dir.join(model_name);
    let bearoff_path = exports_dir.join("bg_bearoff_c.bin");
    println!("=== Phase 6 3-Ply Falsification Gate ({mode_str}, {threads} threads) ===");
    println!("Model:   {}", model_path.display());
    println!("Bearoff: {}", bearoff_path.display());

    let model = std::sync::Arc::new(Model::load(&model_path).expect("load model"));
    let bearoff = std::sync::Arc::new(BearoffStore::open(&bearoff_path).expect("open bearoff"));

    // Split requested counts across all major contact suites.
    let q_chk = n_checker.div_ceil(4);
    let bg_each = q_chk.div_ceil(4);
    let q_cb = n_cube.div_ceil(3);
    let suite_files = [
        ("containment rollout.jsonl", q_chk, q_cb),
        ("snake rollout.jsonl", q_chk, q_cb),
        ("Positions XG gets wrong rollout.jsonl", q_chk, q_cb),
        ("21 backgame rollout.jsonl", bg_each, 8),
        ("31 backgame rollout.jsonl", bg_each, 8),
        ("42 backgame rollout.jsonl", bg_each, 8),
        ("53 backgame rollout.jsonl", bg_each, 8),
    ];
    let (mut checkers, mut cubes) = load_jsonl_suite(&bgsage_bench_dir, &suite_files, stride);
    checkers.truncate(n_checker);
    cubes.truncate(n_cube);
    println!(
        "Loaded {} contact checker cases + {} contact cube cases (5,184-trial cubeful rollouts)",
        checkers.len(),
        cubes.len()
    );

    // ── Engines ──────────────────────────────────────────────────────
    let base_cfg = SearchConfig {
        root_filter: MoveFilter::analysis_2ply_root(),
        level1_filter: MoveFilter::analysis_2ply_l1(),
        level2_filter: None,
        clamp_cubeful_leaves: false,
        threads,
        cache_mb: 32,
        ..SearchConfig::default_for_mode(mode)
    };
    let clamp_2ply_cfg = SearchConfig {
        clamp_cubeful_leaves: true,
        ..base_cfg
    };
    // Exact PLAN.md Phase 6 spec:
    // L1: min 1, max 3, thresh 0.06; L2: min 1, max 2, thresh 0.04; clamped cubeful outputs.
    let proto_3ply_cfg = SearchConfig {
        root_filter: MoveFilter::analysis_2ply_root(),
        level1_filter: MoveFilter {
            min_keep: 1,
            max_keep: 3,
            thresh: 0.06,
        },
        level2_filter: Some(MoveFilter {
            min_keep: 1,
            max_keep: 2,
            thresh: 0.04,
        }),
        clamp_cubeful_leaves: true,
        threads,
        cache_mb: 32,
        ..SearchConfig::default_for_mode(mode)
    };
    // Wide 3-ply reference for pruning-loss measurement (L1: 1..6 / 0.12, L2: 1..4 / 0.08)
    let wide_3ply_cfg = SearchConfig {
        root_filter: MoveFilter::analysis_2ply_root(),
        level1_filter: MoveFilter {
            min_keep: 1,
            max_keep: 6,
            thresh: 0.12,
        },
        level2_filter: Some(MoveFilter {
            min_keep: 1,
            max_keep: 4,
            thresh: 0.08,
        }),
        clamp_cubeful_leaves: true,
        threads,
        cache_mb: 32,
        ..SearchConfig::default_for_mode(mode)
    };

    let root_3ply_filter = MoveFilter {
        min_keep: root_min_keep as u8,
        max_keep: 5,
        thresh: 0.06,
    };
    let wide_root_filter = MoveFilter {
        min_keep: 2,
        max_keep: 8,
        thresh: 0.12,
    };

    let eng_2base = Engine::from_model(model.clone(), mode)
        .unwrap()
        .with_bearoff(bearoff.clone())
        .with_config(base_cfg)
        .unwrap();
    let eng_2clamp = Engine::from_model(model.clone(), mode)
        .unwrap()
        .with_bearoff(bearoff.clone())
        .with_config(clamp_2ply_cfg)
        .unwrap();
    let eng_3proto = Engine::from_model(model.clone(), mode)
        .unwrap()
        .with_bearoff(bearoff.clone())
        .with_config(proto_3ply_cfg)
        .unwrap();
    let eng_3wide = Engine::from_model(model.clone(), mode)
        .unwrap()
        .with_bearoff(bearoff.clone())
        .with_config(wide_3ply_cfg)
        .unwrap();

    let mut scratch = SearchScratch::new(&model);

    // ── Checker Benchmark ────────────────────────────────────────────
    let mut chk_err_0ply = Vec::new();
    let mut chk_err_1ply = Vec::new();
    let mut chk_err_2base = Vec::new();
    let mut chk_err_2clamp = Vec::new();
    let mut chk_err_3proto = Vec::new();
    let mut chk_sources: Vec<String> = Vec::new();
    let mut chk_lat_2base = LatencyStats::default();
    let mut chk_lat_3proto = LatencyStats::default();
    let mut chk_lat_3expanded = LatencyStats::default();
    let mut chk_kept_sum = 0usize;
    let mut chk_expanded_n = 0usize;
    let mut chk_unmapped = 0usize;

    let mut prune_chk_proto = Vec::new();
    let mut prune_chk_wide = Vec::new();
    let mut prune_chk_lat_wide = LatencyStats::default();

    for (idx, case) in checkers.iter().enumerate() {
        let cube_opt = if mode.is_cubeful() {
            Some(case.cube)
        } else {
            None
        };

        let m0 = eng_2base
            .analyze_moves(&case.board, case.dice, cube_opt, 0, &mut scratch)
            .unwrap();
        let m1 = eng_2base
            .analyze_moves(&case.board, case.dice, cube_opt, 1, &mut scratch)
            .unwrap();

        eng_2base.clear_cache();
        let t2 = Instant::now();
        let m2b = eng_2base
            .analyze_moves(&case.board, case.dice, cube_opt, 2, &mut scratch)
            .unwrap();
        chk_lat_2base.push(t2.elapsed().as_secs_f64());

        eng_2clamp.clear_cache();
        let m2c = eng_2clamp
            .analyze_moves(&case.board, case.dice, cube_opt, 2, &mut scratch)
            .unwrap();

        let (p3, n_kept, dt3) = if skip_3ply {
            (m2c[0].play.resulting_state, 0, 0.0)
        } else {
            eng_2clamp.clear_cache();
            eng_3proto.clear_cache();
            run_progressive_3ply_checker(
                &eng_2clamp,
                &eng_3proto,
                &case.board,
                case.dice,
                cube_opt,
                root_3ply_filter,
                root_min_keep == 1,
                &mut scratch,
            )
        };
        chk_lat_3proto.push(dt3);
        chk_kept_sum += n_kept;
        if n_kept >= 2 || root_min_keep >= 2 {
            chk_expanded_n += 1;
            chk_lat_3expanded.push(dt3);
        }

        let e0 = checker_error(case, &m0[0].play.resulting_state, is_cubeful_ref);
        let e1 = checker_error(case, &m1[0].play.resulting_state, is_cubeful_ref);
        let e2b = checker_error(case, &m2b[0].play.resulting_state, is_cubeful_ref);
        let e2c = checker_error(case, &m2c[0].play.resulting_state, is_cubeful_ref);
        let e3p = checker_error(case, &p3, is_cubeful_ref);

        if let (Some(z0), Some(z1), Some(a), Some(b), Some(c)) = (e0, e1, e2b, e2c, e3p) {
            chk_err_0ply.push(z0);
            chk_err_1ply.push(z1);
            chk_err_2base.push(a);
            chk_err_2clamp.push(b);
            chk_err_3proto.push(c);
            chk_sources.push(case.source.clone());

            if idx < exact_check && n_kept >= 2 {
                eng_2clamp.clear_cache();
                eng_3wide.clear_cache();
                let (pw, _, dtw) = run_progressive_3ply_checker(
                    &eng_2clamp,
                    &eng_3wide,
                    &case.board,
                    case.dice,
                    cube_opt,
                    wide_root_filter,
                    false,
                    &mut scratch,
                );
                prune_chk_lat_wide.push(dtw);
                if let Some(ew) = checker_error(case, &pw, is_cubeful_ref) {
                    prune_chk_proto.push(c);
                    prune_chk_wide.push(ew);
                }
            }
        } else {
            chk_unmapped += 1;
        }

        if (idx + 1) % 20 == 0 || idx + 1 == checkers.len() {
            let (m3, p50, _, p95, mx) = chk_lat_3proto.summary();
            eprintln!(
                "[checker {}/{}] scored={} unmapped={} 3ply_lat: mean={:.2}s p50={:.2}s p95={:.2}s max={:.2}s (expanded={}/{})",
                idx + 1,
                checkers.len(),
                chk_err_3proto.len(),
                chk_unmapped,
                m3,
                p50,
                p95,
                mx,
                chk_expanded_n,
                idx + 1,
            );
        }
    }

    // ── Cube Benchmark ───────────────────────────────────────────────
    let mut cb_err_0ply = Vec::new();
    let mut cb_err_1ply = Vec::new();
    let mut cb_err_2base = Vec::new();
    let mut cb_err_2clamp = Vec::new();
    let mut cb_err_3proto = Vec::new();
    let mut cb_sources: Vec<String> = Vec::new();
    let mut cb_dbl_2base = Vec::new();
    let mut cb_dbl_3proto = Vec::new();
    let mut cb_take_2base = Vec::new();
    let mut cb_take_3proto = Vec::new();
    let mut cb_nd_sqerr_2b = 0.0f64;
    let mut cb_nd_sqerr_3p = 0.0f64;
    let mut cb_dt_sqerr_2b = 0.0f64;
    let mut cb_dt_sqerr_3p = 0.0f64;
    let mut cb_lat_2base = LatencyStats::default();
    let mut cb_lat_3proto = LatencyStats::default();
    let mut cb_err_rollout = Vec::new();
    let mut cb_dbl_rollout = Vec::new();
    let mut cb_take_rollout = Vec::new();
    let mut cb_nd_sqerr_ro = 0.0f64;
    let mut cb_dt_sqerr_ro = 0.0f64;
    let mut cb_lat_rollout = LatencyStats::default();
    let ro_cfg = RolloutConfig::from_preset(RolloutPreset::Fast);
    let cancel = CancelToken::new();

    let mut prune_cb_proto = Vec::new();
    let mut prune_cb_wide = Vec::new();
    let mut prune_cb_lat_wide = LatencyStats::default();

    if mode.is_cubeful() {
        for (idx, case) in cubes.iter().enumerate() {
            let c0 = eng_2base
                .analyze_cube(&case.board, case.cube, 0, &mut scratch)
                .unwrap();
            let c1 = eng_2base
                .analyze_cube(&case.board, case.cube, 1, &mut scratch)
                .unwrap();

            eng_2base.clear_cache();
            let t2 = Instant::now();
            let c2b = eng_2base
                .analyze_cube(&case.board, case.cube, 2, &mut scratch)
                .unwrap();
            cb_lat_2base.push(t2.elapsed().as_secs_f64());

            eng_2clamp.clear_cache();
            let c2c = eng_2clamp
                .analyze_cube(&case.board, case.cube, 2, &mut scratch)
                .unwrap();

            let c3p = if skip_3ply {
                c2c
            } else {
                eng_3proto.clear_cache();
                let t3 = Instant::now();
                let res = eng_3proto
                    .analyze_cube(&case.board, case.cube, 3, &mut scratch)
                    .unwrap();
                cb_lat_3proto.push(t3.elapsed().as_secs_f64());
                res
            };

            let (d0, tk0) = cube_error(case, &c0);
            let (d1, tk1) = cube_error(case, &c1);
            let (d2b, tk2b) = cube_error(case, &c2b);
            let (d2c, tk2c) = cube_error(case, &c2c);
            let (d3p, tk3p) = cube_error(case, &c3p);

            cb_err_0ply.push(d0 + tk0);
            cb_err_1ply.push(d1 + tk1);

            cb_dbl_2base.push(d2b);
            cb_dbl_3proto.push(d3p);
            cb_take_2base.push(tk2b);
            cb_take_3proto.push(tk3p);
            cb_err_2base.push(d2b + tk2b);
            cb_err_2clamp.push(d2c + tk2c);
            cb_err_3proto.push(d3p + tk3p);
            cb_sources.push(case.source.clone());
            cb_nd_sqerr_2b += (c2b.v_no_double - case.eq_nd).powi(2);
            cb_nd_sqerr_3p += (c3p.v_no_double - case.eq_nd).powi(2);
            cb_dt_sqerr_2b += (c2b.v_double_take - case.eq_dt).powi(2);
            cb_dt_sqerr_3p += (c3p.v_double_take - case.eq_dt).powi(2);

            if rollout_cube {
                let tro = Instant::now();
                let ro = eng_2clamp
                    .rollout_cube(&case.board, case.cube, &ro_cfg, &cancel, |_| {})
                    .unwrap();
                cb_lat_rollout.push(tro.elapsed().as_secs_f64());
                let opt = case.eq_nd.max(case.eq_dt.min(case.eq_dp));
                let chosen_eq = if ro.offer_double {
                    case.eq_dt.min(case.eq_dp)
                } else {
                    case.eq_nd
                };
                let dro = (opt - chosen_eq).max(0.0);
                let tkro = if case.ref_double || ro.offer_double {
                    if ro.take != case.ref_take {
                        (case.eq_dt - case.eq_dp).abs()
                    } else {
                        0.0
                    }
                } else {
                    0.0
                };
                cb_dbl_rollout.push(dro);
                cb_take_rollout.push(tkro);
                cb_err_rollout.push(dro + tkro);
                cb_nd_sqerr_ro += (ro.no_double.mean - case.eq_nd).powi(2);
                cb_dt_sqerr_ro += (ro.double_take.mean - case.eq_dt).powi(2);
            }

            if idx < exact_check {
                eng_3wide.clear_cache();
                let tw = Instant::now();
                let c3w = eng_3wide
                    .analyze_cube(&case.board, case.cube, 3, &mut scratch)
                    .unwrap();
                prune_cb_lat_wide.push(tw.elapsed().as_secs_f64());
                let (dw, tkw) = cube_error(case, &c3w);
                prune_cb_proto.push(d3p + tk3p);
                prune_cb_wide.push(dw + tkw);
            }

            if (idx + 1) % 20 == 0 || idx + 1 == cubes.len() {
                let (m3, p50, _, p95, mx) = cb_lat_3proto.summary();
                eprintln!(
                    "[cube    {}/{}] 3ply_lat: mean={:.2}s p50={:.2}s p95={:.2}s max={:.2}s",
                    idx + 1,
                    cubes.len(),
                    m3,
                    p50,
                    p95,
                    mx,
                );
            }
        }
    }

    // ── Report ───────────────────────────────────────────────────────
    let pr = |v: &[f64]| {
        if v.is_empty() {
            0.0
        } else {
            v.iter().sum::<f64>() / v.len() as f64 * 500.0
        }
    };

    println!("\n==================== RESULTS ({mode_str}) ====================");
    println!(
        "CHECKER (n={}, unmapped={}, avg_kept={:.2}, expanded_3ply={}/{}):",
        chk_err_3proto.len(),
        chk_unmapped,
        chk_kept_sum as f64 / checkers.len().max(1) as f64,
        chk_expanded_n,
        checkers.len(),
    );
    let pr_chk_0 = pr(&chk_err_0ply);
    let pr_chk_1 = pr(&chk_err_1ply);
    let pr_chk_2b = pr(&chk_err_2base);
    let pr_chk_2c = pr(&chk_err_2clamp);
    let pr_chk_3p = pr(&chk_err_3proto);
    println!("  0-ply       PR: {pr_chk_0:.3}");
    println!("  1-ply       PR: {pr_chk_1:.3}");
    println!("  2-ply base  PR: {pr_chk_2b:.3}");
    println!("  2-ply clamp PR: {pr_chk_2c:.3}");
    println!("  3-ply proto PR: {pr_chk_3p:.3}");
    let (dm, se, z, ci, w, l, t) = paired_pr_stats(&chk_err_2base, &chk_err_3proto);
    println!(
        "  Delta (2base -> 3proto): {dm:+.3} ± {ci:.3} PR (SE={se:.3}, z={z:+.2}, W/L/T={w}/{l}/{t}, rel={:+.1}%)",
        if pr_chk_2b > 0.0 { dm / pr_chk_2b * 100.0 } else { 0.0 }
    );
    let (dmc, sec, zc, cic, wc, lc, tc) = paired_pr_stats(&chk_err_2clamp, &chk_err_3proto);
    println!(
        "  Delta (2clamp-> 3proto): {dmc:+.3} ± {cic:.3} PR (SE={sec:.3}, z={zc:+.2}, W/L/T={wc}/{lc}/{tc})"
    );
    let (m2, p50_2, _, p95_2, mx_2) = chk_lat_2base.summary();
    let (m3, p50_3, p90_3, p95_3, mx_3) = chk_lat_3proto.summary();
    let (m3e, p50_3e, p90_3e, p95_3e, mx_3e) = chk_lat_3expanded.summary();
    println!(
        "  Latency 2-ply:            mean={m2:.3}s p50={p50_2:.3}s p95={p95_2:.3}s max={mx_2:.3}s"
    );
    println!("  Latency 3-ply (all):      mean={m3:.3}s p50={p50_3:.3}s p90={p90_3:.3}s p95={p95_3:.3}s max={mx_3:.3}s");
    println!("  Latency 3-ply (expanded): mean={m3e:.3}s p50={p50_3e:.3}s p90={p90_3e:.3}s p95={p95_3e:.3}s max={mx_3e:.3}s");

    let mut chk_by_src: Vec<String> = chk_sources.clone();
    chk_by_src.sort();
    chk_by_src.dedup();
    println!("  Checker per-suite:");
    for src in &chk_by_src {
        let a: Vec<f64> = chk_err_2base
            .iter()
            .zip(chk_sources.iter())
            .filter(|(_, s)| *s == src)
            .map(|(&v, _)| v)
            .collect();
        let b: Vec<f64> = chk_err_3proto
            .iter()
            .zip(chk_sources.iter())
            .filter(|(_, s)| *s == src)
            .map(|(&v, _)| v)
            .collect();
        let (dm, _, _, ci, w, l, t) = paired_pr_stats(&a, &b);
        println!(
            "    {:40} (n={:3}): 2base={:.3} -> 3proto={:.3} | Delta={:+.3} ± {:.3} PR (W/L/T={}/{}/{})",
            src,
            a.len(),
            pr(&a),
            pr(&b),
            dm,
            ci,
            w,
            l,
            t
        );
    }

    if !cb_err_3proto.is_empty() {
        let nc = cb_err_3proto.len() as f64;
        println!("\nCUBE (n={}):", cb_err_3proto.len());
        let pr_cb_0 = pr(&cb_err_0ply);
        let pr_cb_1 = pr(&cb_err_1ply);
        let pr_cb_2b = pr(&cb_err_2base);
        let pr_cb_2c = pr(&cb_err_2clamp);
        let pr_cb_3p = pr(&cb_err_3proto);
        println!("  0-ply       PR: {pr_cb_0:.3}");
        println!("  1-ply       PR: {pr_cb_1:.3}");
        println!(
            "  2-ply base  PR: {pr_cb_2b:.3} (double={:.3}, take={:.3}) | RMSE ND={:.4} DT={:.4}",
            pr(&cb_dbl_2base),
            pr(&cb_take_2base),
            (cb_nd_sqerr_2b / nc).sqrt(),
            (cb_dt_sqerr_2b / nc).sqrt(),
        );
        println!("  2-ply clamp PR: {pr_cb_2c:.3}");
        println!(
            "  3-ply proto PR: {pr_cb_3p:.3} (double={:.3}, take={:.3}) | RMSE ND={:.4} DT={:.4}",
            pr(&cb_dbl_3proto),
            pr(&cb_take_3proto),
            (cb_nd_sqerr_3p / nc).sqrt(),
            (cb_dt_sqerr_3p / nc).sqrt(),
        );
        let (dm, se, z, ci, w, l, t) = paired_pr_stats(&cb_err_2base, &cb_err_3proto);
        println!(
            "  Delta (2base -> 3proto): {dm:+.3} ± {ci:.3} PR (SE={se:.3}, z={z:+.2}, W/L/T={w}/{l}/{t}, rel={:+.1}%)",
            if pr_cb_2b > 0.0 { dm / pr_cb_2b * 100.0 } else { 0.0 }
        );
        let (dmc, sec, zc, cic, wc, lc, tc) = paired_pr_stats(&cb_err_2clamp, &cb_err_3proto);
        println!(
            "  Delta (2clamp-> 3proto): {dmc:+.3} ± {cic:.3} PR (SE={sec:.3}, z={zc:+.2}, W/L/T={wc}/{lc}/{tc})"
        );
        let (m2, p50_2, _, p95_2, mx_2) = cb_lat_2base.summary();
        let (m3, p50_3, p90_3, p95_3, mx_3) = cb_lat_3proto.summary();
        println!("  Latency 2-ply: mean={m2:.3}s p50={p50_2:.3}s p95={p95_2:.3}s max={mx_2:.3}s");
        println!("  Latency 3-ply: mean={m3:.3}s p50={p50_3:.3}s p90={p90_3:.3}s p95={p95_3:.3}s max={mx_3:.3}s");
        if !cb_err_rollout.is_empty() {
            let pr_ro = pr(&cb_err_rollout);
            let (dm, se, z, ci, w, l, t) = paired_pr_stats(&cb_err_2base, &cb_err_rollout);
            let (mro, p50ro, p90ro, p95ro, mxro) = cb_lat_rollout.summary();
            println!(
                "  rollout-fast PR: {pr_ro:.3} (double={:.3}, take={:.3}) | RMSE ND={:.4} DT={:.4}",
                pr(&cb_dbl_rollout),
                pr(&cb_take_rollout),
                (cb_nd_sqerr_ro / nc).sqrt(),
                (cb_dt_sqerr_ro / nc).sqrt(),
            );
            println!(
                "  Delta (2base -> rollout-fast): {dm:+.3} ± {ci:.3} PR (SE={se:.3}, z={z:+.2}, W/L/T={w}/{l}/{t}, rel={:+.1}%)",
                if pr_cb_2b > 0.0 { dm / pr_cb_2b * 100.0 } else { 0.0 }
            );
            println!("  Latency rollout-fast: mean={mro:.3}s p50={p50ro:.3}s p90={p90ro:.3}s p95={p95ro:.3}s max={mxro:.3}s");
        }

        let mut cb_by_src: Vec<String> = cb_sources.clone();
        cb_by_src.sort();
        cb_by_src.dedup();
        println!("  Cube per-suite:");
        for src in &cb_by_src {
            let a: Vec<f64> = cb_err_2base
                .iter()
                .zip(cb_sources.iter())
                .filter(|(_, s)| *s == src)
                .map(|(&v, _)| v)
                .collect();
            let b: Vec<f64> = cb_err_3proto
                .iter()
                .zip(cb_sources.iter())
                .filter(|(_, s)| *s == src)
                .map(|(&v, _)| v)
                .collect();
            let (dm, _, _, ci, w, l, t) = paired_pr_stats(&a, &b);
            println!(
                "    {:40} (n={:3}): 2base={:.3} -> 3proto={:.3} | Delta={:+.3} ± {:.3} PR (W/L/T={}/{}/{})",
                src,
                a.len(),
                pr(&a),
                pr(&b),
                dm,
                ci,
                w,
                l,
                t
            );
        }

        let mut all_2b = chk_err_2base.clone();
        all_2b.extend_from_slice(&cb_err_2base);
        let mut all_3p = chk_err_3proto.clone();
        all_3p.extend_from_slice(&cb_err_3proto);
        let pr_all_2b = pr(&all_2b);
        let pr_all_3p = pr(&all_3p);
        let (dm, se, z, ci, w, l, t) = paired_pr_stats(&all_2b, &all_3p);
        println!(
            "\nCOMBINED CONTACT+CUBE (n={}): 2base={pr_all_2b:.3} -> 3proto={pr_all_3p:.3} | Delta={dm:+.3} ± {ci:.3} PR (SE={se:.3}, z={z:+.2}, W/L/T={w}/{l}/{t}, rel={:+.1}%)",
            all_3p.len(),
            if pr_all_2b > 0.0 { dm / pr_all_2b * 100.0 } else { 0.0 }
        );
    }

    if !prune_chk_wide.is_empty() || !prune_cb_wide.is_empty() {
        println!("\nPRUNING LOSS (proto-3ply vs wide-3ply L1=1..6/0.12 L2=1..4/0.08):");
        if !prune_chk_wide.is_empty() {
            let (dm, se, z, ci, w, l, t) = paired_pr_stats(&prune_chk_proto, &prune_chk_wide);
            let (mw, p50w, _, p95w, mxw) = prune_chk_lat_wide.summary();
            println!(
                "  Checker (n={}): proto={:.3} wide={:.3} pruning_loss={dm:+.3} ± {ci:.3} PR (SE={se:.3}, z={z:+.2}, W/L/T={w}/{l}/{t}) | wide lat mean={mw:.2}s p50={p50w:.2}s p95={p95w:.2}s max={mxw:.2}s",
                prune_chk_wide.len(),
                pr(&prune_chk_proto),
                pr(&prune_chk_wide),
            );
        }
        if !prune_cb_wide.is_empty() {
            let (dm, se, z, ci, w, l, t) = paired_pr_stats(&prune_cb_proto, &prune_cb_wide);
            let (mw, p50w, _, p95w, mxw) = prune_cb_lat_wide.summary();
            println!(
                "  Cube    (n={}): proto={:.3} wide={:.3} pruning_loss={dm:+.3} ± {ci:.3} PR (SE={se:.3}, z={z:+.2}, W/L/T={w}/{l}/{t}) | wide lat mean={mw:.2}s p50={p50w:.2}s p95={p95w:.2}s max={mxw:.2}s",
                prune_cb_wide.len(),
                pr(&prune_cb_proto),
                pr(&prune_cb_wide),
            );
        }
    }
}
