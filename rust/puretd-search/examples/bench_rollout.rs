//! Phase 5 Truncated Cubeful VR Rollout Benchmark & Mini Position-Accuracy Check
//! on Apple Silicon (M4 Pro 14 cores: 10P + 4E).
//!
//! Measures:
//! 1. 14-core wall-clock latency, VR factor, and pairwise `diff_std_err` on 5 root candidates
//!    for `rollout-fast` (target <= 3.5 s), `rollout-std` (target <= 25 s), and
//!    `rollout-deep` (target <= 35 s) across:
//!    - Money `Cubeful`
//!    - Money `Prob5Jan` (Janowski)
//!    - Match `5a-3a` (`Prob5` + Kazaross-XG2 MET)
//! 2. Mini 20-position contact/midgame accuracy check comparing `0-ply`, `1-ply`,
//!    `analysis-2ply`, and `rollout-std` against deep full-game VR reference equities,
//!    reporting mean equity error (mEq) and mean move-choice loss (mEq).
//!
//! Run with:
//! `cargo run --offline --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_rollout`

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use puretd_search::{
    default_all_core_threads, default_pcore_threads, BearoffLookup, BearoffStore, CancelToken,
    CubeOwner, CubeState, Engine, MatchContext, MatchCubeOwner, MoveFilter, RolloutConfig,
    RolloutPreset,
};
use puretd_sys::{BoardState, Play};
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
struct CubefulPoolFile {
    checker: Vec<CubefulCheckerRaw>,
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

fn load_cubeful_checker_pool() -> Vec<(BoardState, CubeState, (i32, i32))> {
    let raw = std::fs::read_to_string(bench_path("fixedpool_cubeful_positions.json"))
        .expect("read fixedpool_cubeful_positions.json");
    let parsed: CubefulPoolFile = serde_json::from_str(&raw).expect("parse cubeful pool");
    parsed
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
        .collect()
}

fn main() {
    let pcores = default_pcore_threads();
    let all_cores = default_all_core_threads();
    println!("PureTD Phase 5 Rollout Benchmark | P-cores={pcores}, all_cores={all_cores}");
    println!();

    let bo: Arc<dyn BearoffLookup> =
        Arc::new(BearoffStore::open(export_path("bg_bearoff_c.bin")).expect("open bearoff"));

    let mut eng_cf = Engine::open(export_path("cubeful_money_512_512_256_256.bin"))
        .expect("open cubeful")
        .with_bearoff(Arc::clone(&bo));
    let mut cfg_cf = *eng_cf.config();
    cfg_cf.root_filter = MoveFilter::analysis_2ply_root();
    cfg_cf.level1_filter = MoveFilter::analysis_2ply_l1();
    eng_cf.set_config(cfg_cf).unwrap();

    let eng_jan = Engine::open_janowski(export_path("cubeless_prob5_512_512_256_256.bin"))
        .expect("open janowski")
        .with_bearoff(Arc::clone(&bo));

    let eng_p5 = Engine::open(export_path("cubeless_prob5_512_512_256_256.bin"))
        .expect("open prob5")
        .with_bearoff(Arc::clone(&bo));

    let pool = load_cubeful_checker_pool();
    let cancel = CancelToken::new();
    let mut scratch = eng_cf.new_scratch();

    // Pick a rich contact/midgame position with >= 5 close top moves from 1-ply screening.
    let (bench_board, bench_cube, bench_dice, bench_cands) = pool
        .iter()
        .find_map(|&(b, c, d)| {
            if b.off != [0, 0] {
                return None;
            }
            let moves = eng_cf.analyze_moves(&b, d, Some(c), 1, &mut scratch).ok()?;
            if moves.len() >= 5 {
                let top5: Vec<Play> = moves.iter().take(5).map(|m| m.play).collect();
                Some((b, c, d, top5))
            } else {
                None
            }
        })
        .expect("contact position with >= 5 legal moves");

    // Warm up the 14-core thread pool.
    let mut warm_cfg = RolloutConfig::from_preset(RolloutPreset::Fast);
    warm_cfg.trials = 36;
    warm_cfg.truncate_plies = Some(4);
    let _ = eng_cf
        .rollout_moves(
            &bench_board,
            Some(bench_cube),
            &bench_cands,
            &warm_cfg,
            &cancel,
            |_| {},
        )
        .unwrap();

    // ── 1) 14-core Preset Speed & Pairwise SE Benchmark (5 candidates) ──
    println!(
        "=== 1. 14-Core Rollout Speed & Pairwise SE (5 root cands, dice {:?}) ===",
        bench_dice
    );
    println!(
        "{:<16} {:<12} {:>7} {:>9} {:>9} {:>10} {:>10} {:>9}",
        "Mode", "Preset", "Trials", "Time (s)", "VR (x)", "Best SE", "Diff SE*", "Target"
    );

    let presets = [
        ("rollout-fast", RolloutPreset::Fast, "<= 3.5s"),
        ("rollout-std", RolloutPreset::Std, "<= 25.0s"),
        ("rollout-deep", RolloutPreset::Deep, "<= 35.0s"),
    ];

    for &(pname, preset, target) in &presets {
        let cfg = RolloutConfig::from_preset(preset);

        // Money Cubeful
        let t0 = Instant::now();
        let res_cf = eng_cf
            .rollout_moves(
                &bench_board,
                Some(bench_cube),
                &bench_cands,
                &cfg,
                &cancel,
                |_| {},
            )
            .expect("cf rollout");
        let dt_cf = t0.elapsed().as_secs_f64();
        let best_se_cf = res_cf.candidates[0].stats.std_err * 1_000.0;
        let diff_se_cf = res_cf.candidates[1].stats.diff_std_err * 1_000.0;
        let vr_cf = res_cf.candidates[0].stats.vr_factor;
        println!(
            "{:<16} {:<12} {:>7} {:>9.2} {:>8.1}x {:>7.2}mEq {:>7.2}mEq {:>9}",
            "Money Cubeful",
            pname,
            res_cf.completed_trials,
            dt_cf,
            vr_cf,
            best_se_cf,
            diff_se_cf,
            target
        );

        // Money Prob5Jan
        let t0 = Instant::now();
        let res_jan = eng_jan
            .rollout_moves(
                &bench_board,
                Some(bench_cube),
                &bench_cands,
                &cfg,
                &cancel,
                |_| {},
            )
            .expect("jan rollout");
        let dt_jan = t0.elapsed().as_secs_f64();
        let best_se_jan = res_jan.candidates[0].stats.std_err * 1_000.0;
        let diff_se_jan = res_jan.candidates[1].stats.diff_std_err * 1_000.0;
        let vr_jan = res_jan.candidates[0].stats.vr_factor;
        println!(
            "{:<16} {:<12} {:>7} {:>9.2} {:>8.1}x {:>7.2}mEq {:>7.2}mEq {:>9}",
            "Money Prob5Jan",
            pname,
            res_jan.completed_trials,
            dt_jan,
            vr_jan,
            best_se_jan,
            diff_se_jan,
            target
        );

        // Match 5a-3a
        let ctx_5_3 = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);
        let t0 = Instant::now();
        let res_m = eng_p5
            .rollout_match_moves(&bench_board, ctx_5_3, &bench_cands, &cfg, &cancel, |_| {})
            .expect("match rollout");
        let dt_m = t0.elapsed().as_secs_f64();
        let best_se_m = res_m.candidates[0].stats.std_err * 100.0;
        let diff_se_m = res_m.candidates[1].stats.diff_std_err * 100.0;
        let vr_m = res_m.candidates[0].stats.vr_factor;
        println!(
            "{:<16} {:<12} {:>7} {:>9.2} {:>8.1}x {:>6.3}%MWC {:>6.3}%MWC {:>9}",
            "Match 5a-3a", pname, res_m.completed_trials, dt_m, vr_m, best_se_m, diff_se_m, target
        );
    }
    println!("  *Diff SE is runner-up vs leader paired SE exploiting common random dice.");
    println!();

    // ── 2) Mini 20-Position Contact/Midgame Accuracy Check ──────────────
    println!("=== 2. Mini 20-Position Contact/Midgame Accuracy Check (Money Cubeful) ===");
    println!("Reference: full-game ALL-ply VR rollout (vr_plies=512, trials=252, distinct seed) over top-4 cands.");

    let mut positions = Vec::new();
    for &(b, c, d) in &pool {
        if b.off != [0, 0] {
            continue;
        }
        let moves0 = eng_cf
            .analyze_moves(&b, d, Some(c), 0, &mut scratch)
            .unwrap();
        if moves0.len() >= 4 {
            positions.push((b, c, d, moves0));
            if positions.len() == 20 {
                break;
            }
        }
    }

    let mut mae_0 = 0.0_f64;
    let mut mae_1 = 0.0_f64;
    let mut mae_2 = 0.0_f64;
    let mut mae_std = 0.0_f64;
    let mut loss_0 = 0.0_f64;
    let mut loss_1 = 0.0_f64;
    let mut loss_2 = 0.0_f64;
    let mut loss_std = 0.0_f64;
    let mut ref_se_sum = 0.0_f64;
    let mut total_cands = 0usize;

    let mut ref_cfg = RolloutConfig::from_preset(RolloutPreset::Deep);
    ref_cfg.trials = 252;
    ref_cfg.batch_size = 36;
    ref_cfg.truncate_plies = None;
    ref_cfg.vr_plies = 512;
    ref_cfg.seed = 0xDEAD_BEEF_CAFE_0001;

    let mut std_cfg = RolloutConfig::from_preset(RolloutPreset::Std);
    std_cfg.trials = 360;
    std_cfg.batch_size = 36;
    std_cfg.seed = 0x5055_5245_5444_524F;

    // Use unfiltered root search so all 4 candidates are evaluated at each ply.
    let mut eng_eval = Engine::open(export_path("cubeful_money_512_512_256_256.bin"))
        .expect("open cubeful eval")
        .with_bearoff(Arc::clone(&bo));
    let mut cfg_eval = *eng_eval.config();
    cfg_eval.root_filter = MoveFilter::ALL;
    cfg_eval.level1_filter = MoveFilter::analysis_2ply_l1();
    eng_eval.set_config(cfg_eval).unwrap();

    for (pi, (b, c, d, _)) in positions.iter().enumerate() {
        // Screen top-4 candidates via 1-ply so we evaluate non-trivial contenders.
        let m1 = eng_eval
            .analyze_moves(b, *d, Some(*c), 1, &mut scratch)
            .unwrap();
        let top4_indices: Vec<usize> = m1.iter().take(4).map(|m| m.index).collect();
        let top4_plays: Vec<Play> = m1.iter().take(4).map(|m| m.play).collect();

        let m0 = eng_eval
            .analyze_moves(b, *d, Some(*c), 0, &mut scratch)
            .unwrap();
        let m2 = eng_eval
            .analyze_moves(b, *d, Some(*c), 2, &mut scratch)
            .unwrap();

        let lookup = |moves: &[puretd_search::ScoredMove], orig_idx: usize| -> f64 {
            moves
                .iter()
                .find(|m| m.index == orig_idx)
                .expect("move index")
                .score
        };

        let s0: Vec<f64> = top4_indices.iter().map(|&i| lookup(&m0, i)).collect();
        let s1: Vec<f64> = top4_indices.iter().map(|&i| lookup(&m1, i)).collect();
        let s2: Vec<f64> = top4_indices.iter().map(|&i| lookup(&m2, i)).collect();

        let r_std = eng_eval
            .rollout_moves(b, Some(*c), &top4_plays, &std_cfg, &cancel, |_| {})
            .unwrap();
        let mut s_std = vec![0.0; top4_plays.len()];
        for cand in &r_std.candidates {
            s_std[cand.index] = cand.stats.mean;
        }

        let r_ref = eng_eval
            .rollout_moves(b, Some(*c), &top4_plays, &ref_cfg, &cancel, |_| {})
            .unwrap();
        let mut s_ref = vec![0.0; top4_plays.len()];
        for cand in &r_ref.candidates {
            s_ref[cand.index] = cand.stats.mean;
            ref_se_sum += cand.stats.std_err;
        }

        let best_ref = s_ref.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let pick_loss = |scores: &[f64]| -> f64 {
            let best_i = scores
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            (best_ref - s_ref[best_i]).max(0.0)
        };

        for k in 0..top4_plays.len() {
            mae_0 += (s0[k] - s_ref[k]).abs();
            mae_1 += (s1[k] - s_ref[k]).abs();
            mae_2 += (s2[k] - s_ref[k]).abs();
            mae_std += (s_std[k] - s_ref[k]).abs();
            total_cands += 1;
        }
        loss_0 += pick_loss(&s0);
        loss_1 += pick_loss(&s1);
        loss_2 += pick_loss(&s2);
        loss_std += pick_loss(&s_std);

        if (pi + 1) % 5 == 0 {
            println!("  scored {}/20 positions...", pi + 1);
        }
    }

    let nc = total_cands as f64;
    let np = positions.len() as f64;
    println!("  Mean reference SE: {:.2} mEq", 1000.0 * ref_se_sum / nc);
    println!();
    println!(
        "{:<16} {:>14} {:>16}",
        "Evaluator", "Mean |Err| mEq", "Mean Choice Loss"
    );
    println!(
        "{:<16} {:>11.2} mEq {:>12.2} mEq",
        "0-ply",
        1000.0 * mae_0 / nc,
        1000.0 * loss_0 / np
    );
    println!(
        "{:<16} {:>11.2} mEq {:>12.2} mEq",
        "1-ply",
        1000.0 * mae_1 / nc,
        1000.0 * loss_1 / np
    );
    println!(
        "{:<16} {:>11.2} mEq {:>12.2} mEq",
        "analysis-2ply",
        1000.0 * mae_2 / nc,
        1000.0 * loss_2 / np
    );
    println!(
        "{:<16} {:>11.2} mEq {:>12.2} mEq",
        "rollout-std",
        1000.0 * mae_std / nc,
        1000.0 * loss_std / np
    );
}
