//! Phase 6 optional threshold-gated 3-ply expectimax falsification harness.
//!
//! Measures the strength, latency and pruning criteria from `experiments/rust_nply/PLAN.md`:
//! 1. Latency on 10 P-cores: cubeful threshold-gated 3-ply <= 10 s on contact positions.
//! 2. Pruning loss vs full-width 3-ply on contact positions: <= 0.02 PR.
//! 3. Strength gain over `analysis-2ply`: >= 0.05 PR (or >= 20% of remaining error)
//!    on rollout-grade contact+cube benchmarks.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::fs::File;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use puretd_nn::Model;
use puretd_search::leaves::flip_scalar;
use puretd_search::{
    AnalysisPreset, BearoffStore, CancelToken, CubeOwner, CubeState, Engine, EngineMode,
    MoveFilter, RolloutConfig, RolloutPreset, ScoredMove, SearchConfig, SearchScratch,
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
}

#[derive(Clone)]
struct CheckerCase {
    source: String,
    board: BoardState,
    dice: (i32, i32),
    cube: CubeState,
    /// Map from post-move `bgsage` 26-array to (cubeful_eq, cubeless_eq); completed rollouts only.
    move_eqs: HashMap<[i32; 26], (f64, f64)>,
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
    grade_double: bool,
    grade_take: bool,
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
    race_only: bool,
) -> Result<(Vec<CheckerCase>, Vec<CubeCase>), String> {
    let mut invalid = 0;
    let mut missing = 0;
    let mut checkers = Vec::new();
    let mut cubes = Vec::new();

    for &(fname, max_chk, max_cb) in files {
        let path = dir.join(fname);
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                missing += 1;
                eprintln!("Missing {}", path.display());
                continue;
            }
            Err(err) => return Err(format!("{}: {err}", path.display())),
        };
        let reader = BufReader::new(file);
        let mut seen_chk = 0usize;
        let mut seen_cb = 0usize;
        let mut kept_chk = 0usize;
        let mut kept_cb = 0usize;

        for (i, line) in reader.lines().enumerate() {
            if kept_chk >= max_chk && kept_cb >= max_cb {
                break;
            }
            let line = line.map_err(|err| format!("{}:{}: {err}", path.display(), i + 1))?;
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let Ok(rec) = serde_json::from_str::<RolloutRecord>(trimmed) else {
                invalid += 1;
                continue;
            };
            if rec.away1 != 0 || rec.away2 != 0 {
                continue;
            }
            if has_contact(&rec.board) == race_only {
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
                for m in rec.moves.iter().filter(|m| m.eval_level == "Rollout") {
                    if m.equity > best_cf {
                        best_cf = m.equity;
                    }
                    if m.cubeless_equity > best_cbl {
                        best_cbl = m.cubeless_equity;
                    }
                    move_eqs.insert(m.board, (m.equity, m.cubeless_equity));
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
                let (grade_double, grade_take) = cube_eligibility(
                    rec.equity_nd,
                    rec.equity_dt,
                    rec.equity_dp,
                    rec.should_double_ref,
                );
                if !grade_double && !grade_take {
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
                    grade_double,
                    grade_take,
                });
                kept_cb += 1;
            }
        }
    }

    eprintln!("Reference input: {missing} missing files, {invalid} malformed records");
    Ok((checkers, cubes))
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
    assert_eq!(
        err_a.len(),
        err_b.len(),
        "paired scores must cover identical decisions"
    );
    let n = err_a.len();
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
    if let Some(&(cf, cbl)) = case.move_eqs.get(&key) {
        let best = if cubeful { case.best_cf } else { case.best_cbl };
        let val = if cubeful { cf } else { cbl };
        Some((best - val).max(0.0))
    } else {
        None
    }
}

// Same eligibility and per-decision normalization as score_backgame_pr.py.
fn cube_eligibility(nd: f64, dt: f64, dp: f64, ref_double: bool) -> (bool, bool) {
    const TRIVIAL_SPREAD: f64 = 0.001;
    let trivial = (nd - dt).abs() < TRIVIAL_SPREAD
        || nd - dt > 0.200
        || nd - dp > 0.200
        || (nd < -0.900 && dt < -0.900);
    (!trivial, ref_double && (dt - dp).abs() >= TRIVIAL_SPREAD)
}

impl CubeCase {
    fn errors(&self, double: bool, take: bool) -> [Option<f64>; 2] {
        let doubled = self.eq_dt.min(self.eq_dp);
        let offer_loss = self.eq_nd.max(doubled) - if double { doubled } else { self.eq_nd };
        let response_loss = (if take { self.eq_dt } else { self.eq_dp }) - doubled;
        [
            self.grade_double.then_some(offer_loss),
            self.grade_take.then_some(response_loss),
        ]
    }
}

fn checker_2ply(engine: &Engine, case: &CheckerCase, cube: Option<CubeState>) -> Vec<ScoredMove> {
    engine
        .analyze_moves_streaming(
            &case.board,
            case.dice,
            cube,
            AnalysisPreset::Analysis2Ply,
            &CancelToken::new(),
            |_| {},
        )
        .expect("2-ply checker analysis failed")
}

/// Cold-cache analysis only. Keep the entire ordering and both score bit
/// patterns so even non-winning moves can be compared across builds.
fn profile_2ply(
    engine: &Engine,
    mode: EngineMode,
    cases: &[CheckerCase],
    mut output: File,
) -> Result<(), String> {
    for case in cases {
        engine.clear_cache();
        let mut first_ms = None;
        let start = Instant::now();
        let moves = engine
            .analyze_moves_streaming(
                &case.board,
                case.dice,
                mode.is_cubeful().then_some(case.cube),
                AnalysisPreset::Analysis2Ply,
                &CancelToken::new(),
                |update| {
                    if update.depth == 1 {
                        first_ms = Some(start.elapsed().as_secs_f64() * 1000.0);
                    }
                },
            )
            .map_err(|e| e.to_string())?;
        let ms = start.elapsed().as_secs_f64() * 1000.0;
        let ranked: Vec<_> = moves
            .iter()
            .map(|m| {
                (
                    m.index,
                    m.evaluated,
                    m.score.to_bits(),
                    m.secondary.to_bits(),
                )
            })
            .collect();
        writeln!(
            output,
            "{}",
            serde_json::json!({
                "board": board_to_bgsage_white(&case.board), "dice":case.dice,
                "value": case.cube.value, "owner": format!("{:?}", case.cube.owner),
                "first_ms": first_ms, "ms": ms, "ranked":ranked,
            })
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn screen_3ply_moves(mut moves: Vec<ScoredMove>, filter: MoveFilter) -> Vec<ScoredMove> {
    moves.retain(|m| m.evaluated || m.play.resulting_state.is_game_over());
    let scores: Vec<_> = moves.iter().map(|m| m.score).collect();
    let terminal: Vec<_> = moves
        .iter()
        .map(|m| m.play.resulting_state.is_game_over())
        .collect();
    let mut keep = vec![false; moves.len()];
    filter.apply(&scores, &terminal, &mut Vec::new(), &mut keep);
    moves
        .into_iter()
        .zip(keep)
        .filter_map(|(m, kept)| kept.then_some(m))
        .collect()
}

/// Re-evaluate the selected 2-ply moves, preserving exact terminal outcomes.
fn run_progressive_3ply_checker(
    engine_2ply: &Engine,
    engine_3ply: &Engine,
    case: &CheckerCase,
    cube: Option<CubeState>,
    root_3ply_filter: MoveFilter,
    skip_if_single: bool,
    scratch: &mut SearchScratch,
) -> (BoardState, usize, f64) {
    let t0 = Instant::now();
    let moves = screen_3ply_moves(checker_2ply(engine_2ply, case, cube), root_3ply_filter);
    let mut candidates = Vec::new();
    let mut best = moves
        .first()
        .expect("checker reference requires legal moves")
        .play
        .resulting_state;
    let mut best_value = f64::NEG_INFINITY;
    for m in &moves {
        let board = m.play.resulting_state;
        if board.is_game_over() {
            if m.score > best_value {
                best = board;
                best_value = m.score;
            }
        } else {
            candidates.push((m.index, board));
        }
    }
    let kept = candidates.len();
    if kept > 0 && !(skip_if_single && moves.len() == 1) {
        let values = engine_3ply
            .eval_candidates_at_depth(&candidates, cube, 3, scratch)
            .expect("3-ply checker analysis failed");
        for ((_, board), (opp_v, _)) in candidates.into_iter().zip(values) {
            let score = flip_scalar(engine_3ply.mode(), opp_v);
            if score > best_value {
                best = board;
                best_value = score;
            }
        }
    }
    (best, kept, t0.elapsed().as_secs_f64())
}

fn parse_x(s: &str) -> Result<f64, String> {
    s.parse::<f64>()
        .ok()
        .filter(|x| (0.0..=1.0).contains(x))
        .ok_or_else(|| "expected cube efficiency in [0, 1]".to_owned())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().collect();
    let mut mode_str = "cubeful".to_string();
    let mut n_checker = 60usize;
    let mut n_cube = 60usize;
    let mut exact_check = 0usize;
    let mut wide_check = 0usize;
    let mut reference_dir = None;
    let mut model_override = None;
    let mut decisions = None;
    let mut trace = None;
    let mut janowski_x = None;
    let mut race_only = false;
    let mut stride = 7usize;
    let mut threads = 10usize;
    let mut root_min_keep = 1usize;
    let mut skip_3ply = false;
    let mut rollout_cube = false;
    let mut profile = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--model" => {
                i += 1;
                model_override = Some(PathBuf::from(args.get(i).ok_or("missing --model path")?));
            }
            "--checker-trace" => {
                i += 1;
                trace = Some(
                    File::create_new(args.get(i).ok_or("missing --checker-trace path")?)
                        .map_err(|e| format!("creating checker trace: {e}"))?,
                );
            }
            "--decisions" => {
                i += 1;
                decisions = Some(PathBuf::from(
                    args.get(i).ok_or("missing --decisions path")?,
                ));
            }
            "--janowski-x" => {
                i += 1;
                janowski_x = Some(parse_x(args.get(i).ok_or("missing --janowski-x")?)?);
            }
            "--profile-2ply" => profile = true,
            "--race-only" => race_only = true,
            "--skip-3ply" => {
                skip_3ply = true;
            }
            "--rollout-cube" => {
                rollout_cube = true;
            }
            "--reference-dir" => {
                i += 1;
                reference_dir = Some(PathBuf::from(
                    args.get(i).ok_or("missing --reference-dir path")?,
                ));
            }
            "--wide-check" => {
                i += 1;
                wide_check = args[i].parse().unwrap();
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
    let bgsage_bench_dir = reference_dir.unwrap_or_else(|| {
        puretd_root
            .parent()
            .unwrap()
            .join("bgsage/backgame_ref_positions/benchmark")
    });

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

    if stride == 0 || !(1..=5).contains(&root_min_keep) {
        return Err("stride must be positive and root-min-keep must be between 1 and 5".into());
    }
    if wide_check > 0 && exact_check > 0 || skip_3ply && (wide_check > 0 || exact_check > 0) {
        return Err("choose one pruning reference and enable 3-ply to compare it".into());
    }
    if !mode.is_cubeful() {
        n_cube = 0;
    }
    if n_cube == 0 && n_checker == 0 {
        return Err("no positions requested for this mode".into());
    }
    if janowski_x.is_some() && mode != EngineMode::Prob5Jan {
        return Err("--janowski-x requires --mode prob5jan".into());
    }
    let model_path = model_override.unwrap_or_else(|| exports_dir.join(model_name));
    let bearoff_path = exports_dir.join("bg_bearoff_c.bin");
    println!("=== Phase 6 3-Ply Falsification Gate ({mode_str}, {threads} threads) ===");
    println!("Model:   {}", model_path.display());
    println!("Bearoff: {}", bearoff_path.display());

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
    let (mut checkers, mut cubes) =
        load_jsonl_suite(&bgsage_bench_dir, &suite_files, stride, race_only)?;
    checkers.truncate(n_checker);
    cubes.truncate(n_cube);
    println!(
        "Loaded {} checker cases + {} cube cases ({})",
        checkers.len(),
        cubes.len(),
        if race_only { "race" } else { "contact" }
    );

    if n_checker > 0 && checkers.is_empty() || n_cube > 0 && cubes.is_empty() {
        return Err(format!(
            "no eligible references for a requested category in {} (checker={}, cube={})",
            bgsage_bench_dir.display(),
            checkers.len(),
            cubes.len()
        ));
    }

    let model = std::sync::Arc::new(
        Model::load(&model_path).map_err(|e| format!("{}: {e}", model_path.display()))?,
    );
    let mut output = decisions
        .map(File::create_new)
        .transpose()
        .map_err(|e| format!("creating decisions file: {e}"))?;
    let bearoff = std::sync::Arc::new(BearoffStore::open(&bearoff_path).expect("open bearoff"));

    // ── Engines ──────────────────────────────────────────────────────
    let base_cfg = SearchConfig {
        janowski_x: janowski_x.unwrap_or(SearchConfig::default_for_mode(mode).janowski_x),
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
        janowski_x: base_cfg.janowski_x,
        threads,
        cache_mb: 32,
        ..SearchConfig::analysis_3ply_cube(mode)
    };
    // Wide 3-ply reference for pruning-loss measurement (L1: 1..6 / 0.12, L2: 1..4 / 0.08)
    let wide_3ply_cfg = SearchConfig {
        janowski_x: base_cfg.janowski_x,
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
    // Change only root screening for the diagnostic. Keep replies and the evaluator fixed.
    let all_roots = if trace.is_some() {
        Some(
            Engine::from_model(model.clone(), mode)
                .unwrap()
                .with_bearoff(bearoff.clone())
                .with_config(SearchConfig {
                    root_filter: MoveFilter::ALL,
                    ..base_cfg
                })
                .unwrap(),
        )
    } else {
        None
    };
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
        .with_config(if exact_check > 0 {
            SearchConfig {
                root_filter: MoveFilter::ALL,
                level1_filter: MoveFilter::ALL,
                level2_filter: None,
                ..clamp_2ply_cfg
            }
        } else {
            wide_3ply_cfg
        })
        .unwrap();

    let mut scratch = SearchScratch::new(&model);

    let cancel = CancelToken::new();
    let mut checker_scores = Scores::default();
    let mut cube_scores = Scores::default();
    let mut pruning_checker = Scores::default();
    let mut pruning_cube = Scores::default();
    let reference_count = exact_check.max(wide_check);
    let reference_name = if exact_check > 0 {
        "exact 3-ply"
    } else {
        "wide 3-ply"
    };
    let mut checker_excluded = 0;
    if profile {
        return profile_2ply(
            &eng_2base,
            mode,
            &checkers,
            output.ok_or("--profile-2ply needs --decisions PATH")?,
        );
    }

    let mut pruning_excluded = 0;
    let mut single_survivors = 0;
    let mut checker_candidates = 0;
    let mut expanded_latency = LatencyStats::default();

    for (idx, case) in checkers.iter().enumerate() {
        let cube = mode.is_cubeful().then_some(case.cube);
        let mut picks = Vec::new();
        for (depth, label) in [(0, "0-ply"), (1, "1-ply")] {
            let moves = eng_2base
                .analyze_moves(&case.board, case.dice, cube, depth, &mut scratch)
                .unwrap();
            picks.push((label, moves[0].play.resulting_state));
        }
        for (engine, label) in [(&eng_2base, BASE), (&eng_2clamp, CLAMP)] {
            engine.clear_cache();
            let start = Instant::now();
            let moves = checker_2ply(engine, case, cube);
            checker_scores.time(label, start.elapsed().as_secs_f64());
            if label == BASE {
                if let (Some(file), Some(full)) = (&mut trace, &all_roots) {
                    full.clear_cache();
                    let all = full
                        .analyze_moves(&case.board, case.dice, cube, 2, &mut scratch)
                        .map_err(|e| format!("all root candidates: {e:?}"))?;
                    let zero = full
                        .analyze_moves(&case.board, case.dice, cube, 0, &mut scratch)
                        .map_err(|e| format!("zero ply: {e:?}"))?;
                    let mut candidates = Vec::new();
                    for m in &all {
                        let after = &m.play.resulting_state;
                        let base = moves
                            .iter()
                            .find(|p| p.index == m.index)
                            .ok_or("missing base candidate")?;
                        let rank = zero
                            .iter()
                            .position(|p| p.index == m.index)
                            .ok_or("missing 0-ply candidate")?;
                        candidates.push(serde_json::json!({
                            "after": board_to_bgsage_white(after),
                            "rank0": rank+1, "score0": zero[rank].score,
                            "kept": base.evaluated, "picked": m.index == moves[0].index,
                            "score2_all_roots": m.score,
                            "loss": checker_error(case, after, is_cubeful_ref),
                        }));
                    }
                    writeln!(
                        file,
                        "{}",
                        serde_json::json!({
                            "board": board_to_bgsage_white(&case.board), "dice":case.dice,
                            "candidates": candidates,
                        })
                    )
                    .map_err(|e| e.to_string())?;
                }
            }
            picks.push((label, moves[0].play.resulting_state));
        }

        if !skip_3ply {
            eng_2clamp.clear_cache();
            eng_3proto.clear_cache();
            let (picked, kept, latency) = run_progressive_3ply_checker(
                &eng_2clamp,
                &eng_3proto,
                case,
                cube,
                root_3ply_filter,
                root_min_keep == 1,
                &mut scratch,
            );
            checker_scores.time(PROTO, latency);
            checker_candidates += kept;
            if kept >= 2 {
                expanded_latency.push(latency);
            }
            picks.push((PROTO, picked));

            if idx < reference_count {
                single_survivors += usize::from(kept == 1);
                eng_3wide.clear_cache();
                let start = Instant::now();
                let reference = if exact_check > 0 {
                    eng_3wide
                        .analyze_moves(&case.board, case.dice, cube, 3, &mut scratch)
                        .unwrap()[0]
                        .play
                        .resulting_state
                } else {
                    eng_2clamp.clear_cache();
                    run_progressive_3ply_checker(
                        &eng_2clamp,
                        &eng_3wide,
                        case,
                        cube,
                        wide_root_filter,
                        false,
                        &mut scratch,
                    )
                    .0
                };
                pruning_checker.time(reference_name, start.elapsed().as_secs_f64());
                if !score_checker_picks(
                    &mut pruning_checker,
                    case,
                    &[(PROTO, picked), (reference_name, reference)],
                    is_cubeful_ref,
                ) {
                    pruning_excluded += 1;
                }
            }
        }
        if let Some(file) = output.as_mut() {
            for (tier, picked) in &picks {
                writeln!(file, "{}", serde_json::json!({
                    "suite": case.source, "board": board_to_bgsage_white(&case.board),
                    "dice": case.dice, "value": case.cube.value, "owner": format!("{:?}", case.cube.owner),
                    "tier": tier, "kind": "checker", "loss": checker_error(case, picked, is_cubeful_ref),
                })).map_err(|e| e.to_string())?;
            }
        }
        if !score_checker_picks(&mut checker_scores, case, &picks, is_cubeful_ref) {
            checker_excluded += 1;
        }
        if (idx + 1) % 20 == 0 {
            eprintln!("Checker {}/{}", idx + 1, checkers.len());
        }
    }

    let ro_cfg = RolloutConfig::from_preset(RolloutPreset::Fast);
    for (idx, case) in cubes.iter().enumerate() {
        let mut tiers = vec![
            ("0-ply", &eng_2base, 0),
            ("1-ply", &eng_2base, 1),
            (BASE, &eng_2base, 2),
            (CLAMP, &eng_2clamp, 2),
        ];
        if !skip_3ply {
            tiers.push((PROTO, &eng_3proto, 3));
        }
        for (label, engine, depth) in tiers {
            engine.clear_cache();
            let start = Instant::now();
            let ev = engine
                .analyze_cube(&case.board, case.cube, depth, &mut scratch)
                .unwrap();
            cube_scores.time(label, start.elapsed().as_secs_f64());
            if let Some(file) = output.as_mut() {
                for (kind, loss) in ["offer", "take"]
                    .into_iter()
                    .zip(case.errors(ev.should_double, ev.should_take))
                {
                    if let Some(loss) = loss {
                        writeln!(file, "{}", serde_json::json!({
                            "suite": case.source, "board": board_to_bgsage_white(&case.board),
                            "value": case.cube.value, "owner": format!("{:?}", case.cube.owner),
                            "tier": label, "kind": kind, "loss": loss,
                            "nd": ev.v_no_double, "dt": ev.v_double_take, "x": base_cfg.janowski_x,
                        })).map_err(|e| e.to_string())?;
                    }
                }
            }
            cube_scores.record_cube(
                label,
                case,
                ev.should_double,
                ev.should_take,
                ev.v_no_double,
                ev.v_double_take,
            );
            if label == PROTO && idx < reference_count {
                eng_3wide.clear_cache();
                let start = Instant::now();
                let reference = eng_3wide
                    .analyze_cube(&case.board, case.cube, 3, &mut scratch)
                    .unwrap();
                pruning_cube.time(reference_name, start.elapsed().as_secs_f64());
                pruning_cube.record_cube(
                    PROTO,
                    case,
                    ev.should_double,
                    ev.should_take,
                    ev.v_no_double,
                    ev.v_double_take,
                );
                pruning_cube.record_cube(
                    reference_name,
                    case,
                    reference.should_double,
                    reference.should_take,
                    reference.v_no_double,
                    reference.v_double_take,
                );
            }
        }
        if rollout_cube {
            let start = Instant::now();
            let ro = eng_2clamp
                .rollout_cube(&case.board, case.cube, &ro_cfg, &cancel, |_| {})
                .unwrap();
            cube_scores.time(ROLLOUT, start.elapsed().as_secs_f64());
            cube_scores.record_cube(
                ROLLOUT,
                case,
                ro.offer_double,
                ro.take,
                ro.no_double.mean,
                ro.double_take.mean,
            );
        }
        if (idx + 1) % 20 == 0 {
            eprintln!("Cube {}/{}", idx + 1, cubes.len());
        }
    }

    if !checkers.is_empty() {
        println!("Checker: {} positions, {checker_excluded} excluded from the paired comparison (missing rollout for a pick)", checkers.len());
        if checker_scores.tiers.is_empty() {
            return Err("no rollout-graded checker comparisons".into());
        }
        checker_scores.report(BASE);
        if !skip_3ply {
            println!(
                "Mean 3-ply checker candidates: {:.2}",
                checker_candidates as f64 / checkers.len() as f64
            );
            show_latency("checker with multiple survivors", &expanded_latency);
        }
    }
    if !cubes.is_empty() {
        println!("Cube: {} positions", cubes.len());
        cube_scores.report(BASE);
    }
    if !skip_3ply && !checkers.is_empty() && !cubes.is_empty() {
        let combined = |label| [checker_scores.errors(label), cube_scores.errors(label)].concat();
        print_pair("Combined checker + cube", &combined(BASE), &combined(PROTO));
    }
    if reference_count > 0 {
        if !checkers.is_empty() {
            println!("Checker pruning sample: {} selected, {single_survivors} single-survivor positions, {pruning_excluded} missing rollout pairs", reference_count.min(checkers.len()));
            if pruning_checker.tiers.is_empty() {
                return Err("no rollout-graded checker pruning comparisons".into());
            }
            pruning_checker.report(PROTO);
        }
        if !cubes.is_empty() {
            println!(
                "Cube pruning sample: {} positions",
                reference_count.min(cubes.len())
            );
            pruning_cube.report(PROTO);
        }
    }
    Ok(())
}

const BASE: &str = "2-ply base";
const CLAMP: &str = "2-ply clamp";
const PROTO: &str = "3-ply prototype";
const ROLLOUT: &str = "rollout-fast";

#[derive(Default)]
struct TierScores {
    errors: Vec<f64>,
    by_suite: BTreeMap<String, Vec<f64>>,
    offer: Vec<f64>,
    take: Vec<f64>,
    squared_error: [f64; 2],
    cube_positions: usize,
}

#[derive(Default)]
struct Scores {
    tiers: BTreeMap<&'static str, TierScores>,
    latency: BTreeMap<&'static str, LatencyStats>,
}

impl Scores {
    fn time(&mut self, label: &'static str, secs: f64) {
        self.latency.entry(label).or_default().push(secs);
    }

    fn record(&mut self, label: &'static str, source: &str, err: f64) {
        let tier = self.tiers.entry(label).or_default();
        tier.errors.push(err);
        tier.by_suite
            .entry(source.to_owned())
            .or_default()
            .push(err);
    }

    fn record_cube(
        &mut self,
        label: &'static str,
        case: &CubeCase,
        double: bool,
        take: bool,
        nd: f64,
        dt: f64,
    ) {
        let errors = case.errors(double, take);
        for err in errors.into_iter().flatten() {
            self.record(label, &case.source, err);
        }
        let tier = self
            .tiers
            .get_mut(label)
            .expect("loader requires an eligible cube subdecision");
        tier.offer.extend(errors[0]);
        tier.take.extend(errors[1]);
        tier.squared_error[0] += (nd - case.eq_nd).powi(2);
        tier.squared_error[1] += (dt - case.eq_dt).powi(2);
        tier.cube_positions += 1;
    }

    fn errors(&self, label: &str) -> &[f64] {
        &self.tiers[label].errors
    }

    fn report(&self, base: &str) {
        for (label, tier) in &self.tiers {
            println!(
                "  {label}: {:.3} PR ({} decisions)",
                pr(&tier.errors),
                tier.errors.len()
            );
            if tier.cube_positions > 0 {
                for (kind, errors) in [("double", &tier.offer), ("take", &tier.take)] {
                    if !errors.is_empty() {
                        println!("    {kind}: {:.3} PR (n={})", pr(errors), errors.len());
                    }
                }
                let [nd, dt] = tier
                    .squared_error
                    .map(|sum| (sum / tier.cube_positions as f64).sqrt());
                println!("    RMSE ND={nd:.4} DT={dt:.4}");
            }
            if let Some(lat) = self.latency.get(label) {
                show_latency(label, lat);
            }
            if *label != base {
                print_pair(
                    &format!("{base} to {label}"),
                    self.errors(base),
                    &tier.errors,
                );
            }
            if *label == PROTO && self.tiers.contains_key(CLAMP) {
                print_pair("2-ply clamp to 3-ply", self.errors(CLAMP), &tier.errors);
            }
            if *label != base && (*label == PROTO || base == PROTO) {
                for (suite, errors) in &tier.by_suite {
                    print_pair(suite, &self.tiers[base].by_suite[suite], errors);
                }
            }
        }
    }
}

fn score_checker_picks(
    scores: &mut Scores,
    case: &CheckerCase,
    picks: &[(&'static str, BoardState)],
    cubeful: bool,
) -> bool {
    let errors: Option<Vec<_>> = picks
        .iter()
        .map(|(_, board)| checker_error(case, board, cubeful))
        .collect();
    let Some(errors) = errors else { return false };
    for ((label, _), err) in picks.iter().zip(errors) {
        scores.record(label, &case.source, err);
    }
    true
}

fn pr(errors: &[f64]) -> f64 {
    assert!(!errors.is_empty());
    errors.iter().sum::<f64>() * 500.0 / errors.len() as f64
}

fn print_pair(label: &str, a: &[f64], b: &[f64]) {
    if a.len() == 1 {
        println!(
            "    {label} (n=1): {:.3} -> {:.3} PR, gain {:+.3}",
            pr(a),
            pr(b),
            pr(a) - pr(b)
        );
        return;
    }
    let (mean, se, z, ci, wins, losses, ties) = paired_pr_stats(a, b);
    println!("    {label} (n={}): {:.3} -> {:.3} PR, gain {mean:+.3} ± {ci:.3} (SE={se:.3}, z={z:+.2}, W/L/T={wins}/{losses}/{ties})", a.len(), pr(a), pr(b));
}

fn show_latency(label: &str, latency: &LatencyStats) {
    if !latency.secs.is_empty() {
        let (mean, p50, p90, p95, max) = latency.summary();
        println!("    {label} latency (n={}): mean={mean:.3}s p50={p50:.3}s p90={p90:.3}s p95={p95:.3}s max={max:.3}s", latency.secs.len());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rollout_only_checker_pairing_excludes_ungraded_picks_for_every_tier() {
        let dir = env::temp_dir();
        let name = format!("puretd-phase6-reference-{}.jsonl", std::process::id());
        let mut board = [0; 26];
        board[24] = 15;
        board[1] = -15;
        let mut next = board;
        next[24] -= 1;
        next[23] = 1;
        let mut shallow = board;
        shallow[24] -= 1;
        shallow[22] = 1;
        let record = json!({
            "kind":"checker", "board":board, "dice":[1,2], "cube_value":1, "cube_owner":"centered",
            "moves":[
                {"board":board,"equity":0.1,"cubeless_equity":0.1,"eval_level":"Rollout"},
                {"board":next,"equity":0.2,"cubeless_equity":0.2,"eval_level":"Rollout"},
                {"board":shallow,"equity":0.9,"cubeless_equity":0.9,"eval_level":"2-ply"}
            ]
        });
        let path = dir.join(&name);
        std::fs::write(&path, format!("{record}\n")).unwrap();
        let (cases, _) = load_jsonl_suite(&dir, &[(&name, 1, 0)], 1, false).unwrap();
        let (races, _) = load_jsonl_suite(&dir, &[(&name, 1, 0)], 1, true).unwrap();
        assert!(races.is_empty());
        std::fs::remove_file(path).unwrap();
        let case = &cases[0];
        let best = bgsage_to_board_white(&next);
        assert_eq!(checker_error(case, &best, true), Some(0.0));
        let mut scores = Scores::default();
        assert!(!score_checker_picks(
            &mut scores,
            case,
            &[(BASE, best), (PROTO, bgsage_to_board_white(&shallow))],
            true
        ));
        assert!(scores.tiers.is_empty());
    }

    #[test]
    fn efficiency_is_finite_and_bounded() {
        for x in ["0", "0.68", "0.76", "1"] {
            assert!(parse_x(x).is_ok());
        }
        for x in ["-0.1", "1.1", "NaN", "inf", ""] {
            assert!(parse_x(x).is_err());
        }
    }

    #[test]
    fn shallow_high_score_cannot_displace_a_completed_move() {
        let scored = |index, score, evaluated| ScoredMove {
            index,
            score,
            secondary: 0.0,
            evaluated,
            play: puretd_sys::Play::default(),
        };
        let mut terminal = scored(31, -1.0, false);
        terminal.play.resulting_state.off[0] = 15;
        let moves = vec![
            scored(25, 0.9, false),
            scored(17, 0.8, true),
            scored(9, 0.7, true),
            terminal,
        ];
        let kept = screen_3ply_moves(moves, MoveFilter::top_k(1));
        assert_eq!(kept.iter().map(|m| m.index).collect::<Vec<_>>(), [17, 31]);
    }

    #[test]
    fn cube_comparisons_pair_reference_subdecisions() {
        assert_eq!(cube_eligibility(0.7, 0.7, 1.0, false), (false, false));
        assert_eq!(cube_eligibility(0.8, 0.7, 1.0, false), (true, false));
        let (grade_double, grade_take) = cube_eligibility(0.25, 0.5, 1.0, true);
        let case = CubeCase {
            source: "fixture".into(),
            board: bgsage_to_board_white(&[0; 26]),
            cube: parse_cube(1, "centered", true).unwrap(),
            eq_nd: 0.25,
            eq_dt: 0.5,
            eq_dp: 1.0,
            grade_double,
            grade_take,
        };
        let mut scores = Scores::default();
        scores.record_cube(BASE, &case, false, false, 0.25, 0.5);
        scores.record_cube(PROTO, &case, true, true, 0.25, 0.5);
        assert_eq!(scores.errors(BASE), &[0.25, 0.5]);
        assert_eq!(scores.errors(PROTO), &[0.0, 0.0]);
        assert_eq!(pr(scores.errors(BASE)), 187.5);
        let no_take = CubeCase {
            grade_take: false,
            ..case
        };
        assert_eq!(no_take.errors(true, false)[1], None);
    }
}
