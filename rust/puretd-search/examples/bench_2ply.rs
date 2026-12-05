//! Phase 3 2-Ply Expectimax Benchmark on Apple Silicon (M4 Pro 10 P-cores).
//!
//! Measures:
//! 1. `analysis-2ply` move latency (`root: min 2, max 8, thresh 0.16`; `L1: min 1, max 3, thresh 0.08`)
//!    across real fixed-pool positions for `cubeless_money`, `prob5`, `Janowski`, and `cubeful_money`.
//! 2. 2-ply cube / position latency (`W(pos, {c, after_take}, 2)` / `W(pos, 2)`) across fixed-pool positions.
//! 3. 1-thread vs 10-thread parallel speedup (cold cache per position) and transposition cache hit rate.
//!
//! Run with:
//! `cargo run --offline --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_2ply`

use std::path::PathBuf;
use std::time::Instant;

use puretd_search::{
    default_all_core_threads, default_pcore_threads, CubeOwner, CubeState, Engine, MoveFilter,
    DEFAULT_CACHE_MB,
};
use puretd_sys::BoardState;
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

fn summarize_ms(times_ms: &mut [f64]) -> (f64, f64, f64, f64) {
    times_ms.sort_by(|a, b| a.total_cmp(b));
    let n = times_ms.len();
    let mean = times_ms.iter().sum::<f64>() / (n as f64);
    let p50 = times_ms[n / 2];
    let p90 = times_ms[((n * 90) / 100).min(n - 1)];
    let max = times_ms[n - 1];
    (mean, p50, p90, max)
}

fn hit_rate_pct(hits: u64, misses: u64) -> f64 {
    let total = hits + misses;
    if total == 0 {
        0.0
    } else {
        100.0 * (hits as f64) / (total as f64)
    }
}

fn configure_analysis_2ply(engine: &mut Engine, threads: usize, cache_mb: usize) {
    let mut cfg = *engine.config();
    cfg.root_filter = MoveFilter::analysis_2ply_root();
    cfg.level1_filter = MoveFilter::analysis_2ply_l1();
    cfg.threads = threads;
    cfg.cache_mb = cache_mb;
    engine.set_config(cfg).unwrap();
}

fn main() {
    let pcores = default_pcore_threads();
    let all_cores = default_all_core_threads();
    println!(
        "PureTD Phase 3 2-Ply Benchmark | P-cores={pcores}, total_cores={all_cores}, cache={DEFAULT_CACHE_MB} MiB"
    );
    println!(
        "Preset: analysis-2ply (root: min 2, max 8, thresh 0.16; L1: min 1, max 3, thresh 0.08)"
    );
    println!();

    let cl_raw = std::fs::read_to_string(bench_path("fixedpool_positions.json")).unwrap();
    let cl_pool: CubelessPoolFile = serde_json::from_str(&cl_raw).unwrap();
    let cl_cases: Vec<(BoardState, (i32, i32))> = cl_pool
        .positions
        .into_iter()
        .take(32)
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
        .collect();

    let cf_raw = std::fs::read_to_string(bench_path("fixedpool_cubeful_positions.json")).unwrap();
    let cf_pool: CubefulPoolFile = serde_json::from_str(&cf_raw).unwrap();
    let cf_checker: Vec<(BoardState, CubeState, (i32, i32))> = cf_pool
        .checker
        .into_iter()
        .take(32)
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
    let cf_cube: Vec<(BoardState, CubeState)> = cf_pool
        .cube
        .into_iter()
        .filter(|p| {
            let owner = CubeOwner::from_c(p.cube_owner).unwrap();
            CubeState::new(owner, p.cube_value.max(1), true).can_offer(p.turn)
        })
        .take(32)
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

    // ── 1) analysis-2ply move latency (10 P-cores, n = 30) ───────────
    println!("=== 1. analysis-2ply Move Latency ({pcores} P-cores, n=30, cold cache per pos) ===");
    println!(
        "{:<16} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10}",
        "Mode", "Mean ms", "p50 ms", "p90 ms", "Max ms", "Hit rate", "Target"
    );

    let n_bench = 30usize;
    let move_specs = [
        (
            "cubeless_money",
            "cubeless_money_512_512_256_256.bin",
            false,
            false,
            200.0,
        ),
        (
            "prob5",
            "cubeless_prob5_512_512_256_256.bin",
            false,
            false,
            200.0,
        ),
        (
            "Janowski",
            "cubeless_prob5_512_512_256_256.bin",
            true,
            true,
            200.0,
        ),
        (
            "cubeful_money",
            "cubeful_money_512_512_256_256.bin",
            true,
            false,
            450.0,
        ),
    ];

    for (label, file, is_cubeful, is_jan, target_ms) in move_specs {
        let mut eng = if is_jan {
            Engine::open_janowski(export_path(file)).unwrap()
        } else {
            Engine::open(export_path(file)).unwrap()
        };
        configure_analysis_2ply(&mut eng, pcores, DEFAULT_CACHE_MB);
        let mut scratch = eng.new_scratch();

        // Warm up pool & scratches.
        if is_cubeful {
            let (b, c, d) = cf_checker[n_bench];
            let _ = eng.analyze_moves(&b, d, Some(c), 2, &mut scratch).unwrap();
        } else {
            let (b, d) = cl_cases[n_bench];
            let _ = eng.analyze_moves(&b, d, None, 2, &mut scratch).unwrap();
        }

        let stats_before = eng.cache_stats();
        let mut times = Vec::with_capacity(n_bench);
        for i in 0..n_bench {
            eng.clear_cache();
            let t0 = Instant::now();
            if is_cubeful {
                let (b, c, d) = cf_checker[i];
                let _ = eng.analyze_moves(&b, d, Some(c), 2, &mut scratch).unwrap();
            } else {
                let (b, d) = cl_cases[i];
                let _ = eng.analyze_moves(&b, d, None, 2, &mut scratch).unwrap();
            }
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let stats_after = eng.cache_stats();
        let hits = stats_after.hits - stats_before.hits;
        let misses = stats_after.misses - stats_before.misses;
        let (mean, p50, p90, max) = summarize_ms(&mut times);
        let status = if mean <= target_ms { "PASS" } else { "MISS" };
        println!(
            "{:<16} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9.1}% {:>5.0}ms {status}",
            label,
            mean,
            p50,
            p90,
            max,
            hit_rate_pct(hits, misses),
            target_ms
        );
    }

    // ── 2) 2-ply cube / position latency (10 P-cores, n = 30) ────────
    println!();
    println!(
        "=== 2. 2-Ply Cube / Position Latency ({pcores} P-cores, n=30, cold cache per pos) ==="
    );
    println!(
        "{:<16} {:>9} {:>9} {:>9} {:>9} {:>10} {:>10}",
        "Mode", "Mean ms", "p50 ms", "p90 ms", "Max ms", "Hit rate", "Target"
    );

    let cube_specs = [
        (
            "cubeless_money",
            "cubeless_money_512_512_256_256.bin",
            false,
            false,
            80.0,
        ),
        (
            "prob5",
            "cubeless_prob5_512_512_256_256.bin",
            false,
            false,
            80.0,
        ),
        (
            "Janowski cube",
            "cubeless_prob5_512_512_256_256.bin",
            true,
            true,
            80.0,
        ),
        (
            "cubeful cube",
            "cubeful_money_512_512_256_256.bin",
            true,
            false,
            200.0,
        ),
    ];

    for (label, file, is_cubeful, is_jan, target_ms) in cube_specs {
        let mut eng = if is_jan {
            Engine::open_janowski(export_path(file)).unwrap()
        } else {
            Engine::open(export_path(file)).unwrap()
        };
        configure_analysis_2ply(&mut eng, pcores, DEFAULT_CACHE_MB);
        let mut scratch = eng.new_scratch();

        // Warm up.
        if is_cubeful {
            let (b, c) = cf_cube[n_bench];
            let _ = eng.analyze_cube(&b, c, 2, &mut scratch).unwrap();
        } else {
            let (b, _) = cl_cases[n_bench];
            let _ = eng.eval_post_cube(&b, None, 2, &mut scratch).unwrap();
        }

        let stats_before = eng.cache_stats();
        let mut times = Vec::with_capacity(n_bench);
        for i in 0..n_bench {
            eng.clear_cache();
            let t0 = Instant::now();
            if is_cubeful {
                let (b, c) = cf_cube[i];
                let _ = eng.analyze_cube(&b, c, 2, &mut scratch).unwrap();
            } else {
                let (b, _) = cl_cases[i];
                let _ = eng.eval_post_cube(&b, None, 2, &mut scratch).unwrap();
            }
            times.push(t0.elapsed().as_secs_f64() * 1000.0);
        }
        let stats_after = eng.cache_stats();
        let hits = stats_after.hits - stats_before.hits;
        let misses = stats_after.misses - stats_before.misses;
        let (mean, p50, p90, max) = summarize_ms(&mut times);
        let status = if mean <= target_ms { "PASS" } else { "MISS" };
        println!(
            "{:<16} {:>9.2} {:>9.2} {:>9.2} {:>9.2} {:>9.1}% {:>5.0}ms {status}",
            label,
            mean,
            p50,
            p90,
            max,
            hit_rate_pct(hits, misses),
            target_ms
        );
    }

    // ── 3) 1-thread vs 10-thread speedup (n = 12) ────────────────────
    println!();
    println!("=== 3. 1-Thread vs {pcores}-Thread Speedup (n=12, cold cache per pos) ===");
    println!(
        "{:<22} {:>10} {:>10} {:>10}",
        "Workload", "1-thread", "10-thread", "Speedup"
    );

    let n_scale = 12usize;
    for (label, file, is_cubeful, is_jan, is_cube_call) in [
        (
            "cubeless moves",
            "cubeless_money_512_512_256_256.bin",
            false,
            false,
            false,
        ),
        (
            "Janowski moves",
            "cubeless_prob5_512_512_256_256.bin",
            true,
            true,
            false,
        ),
        (
            "cubeful moves",
            "cubeful_money_512_512_256_256.bin",
            true,
            false,
            false,
        ),
        (
            "Janowski cube",
            "cubeless_prob5_512_512_256_256.bin",
            true,
            true,
            true,
        ),
        (
            "cubeful cube",
            "cubeful_money_512_512_256_256.bin",
            true,
            false,
            true,
        ),
    ] {
        let mut e1 = if is_jan {
            Engine::open_janowski(export_path(file)).unwrap()
        } else {
            Engine::open(export_path(file)).unwrap()
        };
        configure_analysis_2ply(&mut e1, 1, DEFAULT_CACHE_MB);
        let mut s1 = e1.new_scratch();

        let mut ep = if is_jan {
            Engine::open_janowski(export_path(file)).unwrap()
        } else {
            Engine::open(export_path(file)).unwrap()
        };
        configure_analysis_2ply(&mut ep, pcores, DEFAULT_CACHE_MB);
        let mut sp = ep.new_scratch();

        // Warm up both engines once.
        if is_cube_call {
            let (b, c) = cf_cube[n_scale];
            let _ = e1.analyze_cube(&b, c, 2, &mut s1).unwrap();
            let _ = ep.analyze_cube(&b, c, 2, &mut sp).unwrap();
        } else if is_cubeful {
            let (b, c, d) = cf_checker[n_scale];
            let _ = e1.analyze_moves(&b, d, Some(c), 2, &mut s1).unwrap();
            let _ = ep.analyze_moves(&b, d, Some(c), 2, &mut sp).unwrap();
        } else {
            let (b, d) = cl_cases[n_scale];
            let _ = e1.analyze_moves(&b, d, None, 2, &mut s1).unwrap();
            let _ = ep.analyze_moves(&b, d, None, 2, &mut sp).unwrap();
        }

        let t1_start = Instant::now();
        for i in 0..n_scale {
            e1.clear_cache();
            if is_cube_call {
                let (b, c) = cf_cube[i];
                let _ = e1.analyze_cube(&b, c, 2, &mut s1).unwrap();
            } else if is_cubeful {
                let (b, c, d) = cf_checker[i];
                let _ = e1.analyze_moves(&b, d, Some(c), 2, &mut s1).unwrap();
            } else {
                let (b, d) = cl_cases[i];
                let _ = e1.analyze_moves(&b, d, None, 2, &mut s1).unwrap();
            }
        }
        let ms_1 = t1_start.elapsed().as_secs_f64() * 1000.0 / (n_scale as f64);

        let tp_start = Instant::now();
        for i in 0..n_scale {
            ep.clear_cache();
            if is_cube_call {
                let (b, c) = cf_cube[i];
                let _ = ep.analyze_cube(&b, c, 2, &mut sp).unwrap();
            } else if is_cubeful {
                let (b, c, d) = cf_checker[i];
                let _ = ep.analyze_moves(&b, d, Some(c), 2, &mut sp).unwrap();
            } else {
                let (b, d) = cl_cases[i];
                let _ = ep.analyze_moves(&b, d, None, 2, &mut sp).unwrap();
            }
        }
        let ms_p = tp_start.elapsed().as_secs_f64() * 1000.0 / (n_scale as f64);

        println!(
            "{:<22} {:>8.2}ms {:>8.2}ms {:>9.2}x",
            label,
            ms_1,
            ms_p,
            ms_1 / ms_p
        );
    }
}
