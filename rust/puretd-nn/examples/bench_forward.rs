//! M4 Pro speed benchmark for `puretd-nn` row-exact sparse NEON forward pass.
//!
//! Benchmarks on real encoded backgammon boards from
//! `experiments/benchmarks/fixedpool_cubeful_positions.json` using
//! `local-exports/cubeful_money_512_512_256_256.bin` by default (or an optional CLI path).
//!
//! Reports BOTH:
//! - `fixedpool`: 400 independent game positions from `fixedpool_cubeful_positions.json`
//! - `expand21`: 400 real 1/2-ply sibling legal-play positions (`get_legal_plays` over 21 rolls)
//!
//! Measures:
//! - Per-layer ReLU densities, MACs/row, and theoretical M4 72 GMAC/s floor
//! - Single P-core bare forward (`QOS_CLASS_USER_INITIATED`) at `n = 1, 16, 64, 400`
//! - 10 P-core aggregate throughput (`QOS_CLASS_USER_INITIATED`, `n = 400`) & scaling
//! - Cubeful multi-context layer-0 sharing (`2` and `3` contexts across `n = 400` boards)

use std::fs;
use std::path::PathBuf;
use std::sync::{Arc, Barrier};
use std::time::Instant;

use puretd_nn::{CubeContext, CubePerspective, EngineKind, EvalScratch, Model, BASE_FEATURES_196};
use puretd_sys::{encode_state, get_legal_plays, BoardState, Play};
use serde::Deserialize;

#[derive(Deserialize)]
struct CubefulPool {
    checker: Vec<CubefulEntry>,
}

#[derive(Deserialize)]
struct CubefulEntry {
    points: [i32; 24],
    bar: [i32; 2],
    off: [i32; 2],
    turn: i32,
    cube_owner: i32,
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

#[cfg(target_os = "macos")]
fn set_pcore_qos() {
    unsafe {
        let rc =
            libc::pthread_set_qos_class_self_np(libc::qos_class_t::QOS_CLASS_USER_INITIATED, 0);
        assert_eq!(rc, 0, "pthread_set_qos_class_self_np failed: {rc}");
    }
}

#[cfg(not(target_os = "macos"))]
fn set_pcore_qos() {}

fn load_fixedpool(n: usize) -> (Vec<f32>, Vec<f32>) {
    let pool_path = repo_root().join("experiments/benchmarks/fixedpool_cubeful_positions.json");
    let raw = fs::read_to_string(&pool_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", pool_path.display()));
    let pool: CubefulPool = serde_json::from_str(&raw).expect("parse fixedpool_cubeful_positions");
    assert!(pool.checker.len() >= n);

    let mut base_196 = vec![0.0f32; n * BASE_FEATURES_196];
    let mut full_200 = vec![0.0f32; n * 200];
    let mut feat = [0.0f32; 196];

    for (i, entry) in pool.checker.iter().take(n).enumerate() {
        let board = BoardState {
            points: entry.points,
            bar: entry.bar,
            off: entry.off,
            turn: entry.turn,
        };
        encode_state(&board, &mut feat);
        base_196[i * 196..(i + 1) * 196].copy_from_slice(&feat);

        let dst = &mut full_200[i * 200..(i + 1) * 200];
        dst[..196].copy_from_slice(&feat);
        let persp = if entry.cube_owner == 0 {
            0
        } else if entry.cube_owner == entry.turn + 1 {
            1
        } else {
            2
        };
        dst[196 + persp] = 1.0;
        dst[199] = (i & 1) as f32;
    }

    (base_196, full_200)
}

fn load_expand21(n: usize) -> (Vec<f32>, Vec<f32>) {
    let pool_path = repo_root().join("experiments/benchmarks/fixedpool_cubeful_positions.json");
    let raw = fs::read_to_string(&pool_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", pool_path.display()));
    let pool: CubefulPool = serde_json::from_str(&raw).expect("parse fixedpool_cubeful_positions");

    let mut base_196 = Vec::with_capacity(n * BASE_FEATURES_196);
    let mut full_200 = Vec::with_capacity(n * 200);
    let mut plays = vec![Play::default(); 4096];
    let mut feat = [0.0f32; 196];

    for entry in &pool.checker {
        let board = BoardState {
            points: entry.points,
            bar: entry.bar,
            off: entry.off,
            turn: entry.turn,
        };
        for d1 in 1..=6 {
            for d2 in d1..=6 {
                let np = get_legal_plays(&board, d1, d2, &mut plays);
                for pl in &plays[..np] {
                    encode_state(&pl.resulting_state, &mut feat);
                    base_196.extend_from_slice(&feat);
                    full_200.extend_from_slice(&feat);
                    full_200.extend_from_slice(&[1.0, 0.0, 0.0, 1.0]);
                    if base_196.len() >= n * BASE_FEATURES_196 {
                        return (base_196, full_200);
                    }
                }
            }
        }
    }

    (base_196, full_200)
}

fn bench_single_core(model: &Model, inputs: &[f32], stride: usize, n: usize, iters: usize) -> f64 {
    set_pcore_qos();
    let mut scratch = EvalScratch::new(model);
    let mut out = vec![0.0f32; n * model.output_dim()];

    for _ in 0..30 {
        model.forward_batch(inputs, stride, n, &mut out, &mut scratch);
    }

    let t0 = Instant::now();
    let mut sink = 0.0f64;
    for _ in 0..iters {
        model.forward_batch(inputs, stride, n, &mut out, &mut scratch);
        sink += out[0] as f64;
    }
    let secs = t0.elapsed().as_secs_f64();
    std::hint::black_box(sink);
    (secs * 1e6) / (iters * n) as f64
}

fn bench_multi_core(
    model: &Arc<Model>,
    inputs: &Arc<Vec<f32>>,
    stride: usize,
    n: usize,
    threads: usize,
    iters_per_thread: usize,
) -> (f64, f64) {
    let barrier = Arc::new(Barrier::new(threads + 1));
    let mut handles = Vec::with_capacity(threads);

    for _ in 0..threads {
        let m = Arc::clone(model);
        let x = Arc::clone(inputs);
        let b = Arc::clone(&barrier);
        handles.push(std::thread::spawn(move || {
            set_pcore_qos();
            let mut scratch = EvalScratch::new(&m);
            let mut out = vec![0.0f32; n * m.output_dim()];
            for _ in 0..20 {
                m.forward_batch(&x, stride, n, &mut out, &mut scratch);
            }
            b.wait();
            let mut sink = 0.0f64;
            for _ in 0..iters_per_thread {
                m.forward_batch(&x, stride, n, &mut out, &mut scratch);
                sink += out[0] as f64;
            }
            std::hint::black_box(sink);
        }));
    }

    barrier.wait();
    let t0 = Instant::now();
    for h in handles {
        h.join().unwrap();
    }
    let secs = t0.elapsed().as_secs_f64();
    let total_rows = (threads * iters_per_thread * n) as f64;
    ((secs * 1e6) / total_rows, total_rows / secs)
}

fn bench_cubeful_shared(
    model: &Model,
    bases: &[f32],
    n_boards: usize,
    contexts: &[CubeContext],
    iters: usize,
) -> (f64, f64) {
    set_pcore_qos();
    let mut scratch = EvalScratch::new(model);
    let mut out = vec![0.0f32; n_boards * contexts.len()];
    for _ in 0..20 {
        model.forward_cubeful_contexts_batch(
            bases,
            196,
            n_boards,
            contexts,
            &mut out,
            &mut scratch,
        );
    }
    let t0 = Instant::now();
    let mut sink = 0.0f64;
    for _ in 0..iters {
        model.forward_cubeful_contexts_batch(
            bases,
            196,
            n_boards,
            contexts,
            &mut out,
            &mut scratch,
        );
        sink += out[0] as f64;
    }
    let secs = t0.elapsed().as_secs_f64();
    std::hint::black_box(sink);
    let us_per_eval = (secs * 1e6) / (iters * n_boards * contexts.len()) as f64;
    let us_per_board = (secs * 1e6) / (iters * n_boards) as f64;
    (us_per_eval, us_per_board)
}

fn profile_densities(label: &str, model: &Model, inputs: &[f32], stride: usize, n: usize) {
    let layers = model.layers();
    let nh = model.num_hidden_layers();
    let mut cur = vec![0.0f32; n * model.max_dim()];
    let mut cur_dim = model.input_size();
    for r in 0..n {
        cur[r * cur_dim..(r + 1) * cur_dim]
            .copy_from_slice(&inputs[r * stride..r * stride + cur_dim]);
    }
    println!("\n=== Activation Densities & MAC Floor: {label} (n = {n}) ===");
    let mrs = [1usize, 2, 3, 4];
    let mut tot_macs = [0.0f64; 4];
    for (l, layer) in layers.iter().enumerate() {
        let mut pct = [0.0f64; 4];
        for (mi, &mr) in mrs.iter().enumerate() {
            let mut nz = 0usize;
            for r0 in (0..n).step_by(mr) {
                let rm = (r0 + mr).min(n);
                for k in 0..cur_dim {
                    if (r0..rm).any(|r| cur[r * cur_dim + k] != 0.0) {
                        nz += rm - r0;
                    }
                }
            }
            pct[mi] = 100.0 * nz as f64 / (n * cur_dim) as f64;
            tot_macs[mi] += (nz as f64 / n as f64) * layer.out_dim as f64;
        }
        println!(
            "  L{l} ({:3}->{:3}): MR1={:5.1}%  MR2={:5.1}%  MR3={:5.1}%  MR4={:5.1}%",
            layer.in_dim, layer.out_dim, pct[0], pct[1], pct[2], pct[3]
        );
        if l < nh {
            let od = layer.out_dim;
            let mut nxt = vec![0.0f32; n * od];
            let ps = layer.panel_stride();
            for r in 0..n {
                for j in 0..od {
                    let p = j / 32;
                    let lane = j % 32;
                    let mut s = 0.0f32;
                    for k in 0..cur_dim {
                        let x = cur[r * cur_dim + k];
                        if x != 0.0 {
                            s = layer.w_panels[p * ps + k * 32 + lane].mul_add(x, s);
                        }
                    }
                    let y = s + layer.bias[j];
                    nxt[r * od + j] = if y > 0.0 { y } else { 0.0 };
                }
            }
            cur = nxt;
            cur_dim = od;
        }
    }
    println!(
        "  TOTAL MACs/row:  MR1={:.0}  MR2={:.0}  MR3={:.0}  MR4={:.0}",
        tot_macs[0], tot_macs[1], tot_macs[2], tot_macs[3]
    );
    println!(
        "  72 GMAC/s floor: MR1={:.3}us  MR2={:.3}us  MR3={:.3}us  MR4={:.3}us",
        tot_macs[0] / 72_000.0,
        tot_macs[1] / 72_000.0,
        tot_macs[2] / 72_000.0,
        tot_macs[3] / 72_000.0
    );
}

fn run_workload(
    label: &str,
    model: &Arc<Model>,
    inputs: &Arc<Vec<f32>>,
    stride: usize,
) -> (f64, f64, f64) {
    println!("\n=== {label}: Single P-core bare forward (QOS_CLASS_USER_INITIATED) ===");
    let mut us_400 = 0.0;
    for &(n, iters) in &[
        (1usize, 40_000usize),
        (16, 10_000),
        (64, 4_000),
        (400, 1_500),
    ] {
        let us = bench_single_core(model, inputs, stride, n, iters);
        println!("  n={n:3}: {us:6.3} us/row  ({:10.0} rows/s)", 1e6 / us);
        if n == 400 {
            us_400 = us;
        }
    }

    println!(
        "\n=== {label}: 10 P-core aggregate throughput (n = 400, QOS_CLASS_USER_INITIATED) ==="
    );
    let (eff_us_10, rows_s_10) = bench_multi_core(model, inputs, stride, 400, 10, 1_500);
    let rows_s_1 = 1e6 / us_400;
    let scaling = rows_s_10 / rows_s_1;
    println!(
        "  10 P-cores: {eff_us_10:6.3} us/row eff | {:.3}M rows/s | scaling = {:.2}x",
        rows_s_10 / 1e6,
        scaling
    );
    (us_400, rows_s_10, scaling)
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let do_profile_only = args.iter().any(|a| a == "--profile");
    let model_path = args
        .iter()
        .skip(1)
        .find(|a| !a.starts_with("--"))
        .map(PathBuf::from)
        .unwrap_or_else(|| repo_root().join("local-exports/cubeful_money_512_512_256_256.bin"));

    let model = Arc::new(
        Model::load(&model_path)
            .unwrap_or_else(|e| panic!("failed to load {}: {e}", model_path.display())),
    );
    println!(
        "Model: {} | kind={:?} | in={} | hidden={:?} | out={} | act={:?}",
        model_path.display(),
        model.kind(),
        model.input_size(),
        model.hidden_sizes(),
        model.output_dim(),
        model.activation()
    );

    let (fp_base, fp_200) = load_fixedpool(400);
    let (exp_base, exp_200) = load_expand21(400);
    let stride = model.input_size();
    let fp_inputs = if model.kind() == EngineKind::Cubeful {
        Arc::new(fp_200)
    } else {
        Arc::new(fp_base.clone())
    };
    let exp_inputs = if model.kind() == EngineKind::Cubeful {
        Arc::new(exp_200)
    } else {
        Arc::new(exp_base.clone())
    };

    profile_densities("fixedpool", &model, &fp_inputs, stride, 400);
    profile_densities("expand21", &model, &exp_inputs, stride, 400);
    if do_profile_only {
        return;
    }

    let (fp_us1, fp_r10, fp_scale) = run_workload("fixedpool", &model, &fp_inputs, stride);
    let (exp_us1, exp_r10, exp_scale) = run_workload("expand21", &model, &exp_inputs, stride);

    if model.kind() == EngineKind::Cubeful {
        println!("\n=== Cubeful multi-context layer-0 sharing (n_boards = 400) ===");
        let ctx2 = [
            CubeContext::new(CubePerspective::Centered, false),
            CubeContext::new(CubePerspective::Mine, false),
        ];
        let ctx3 = [
            CubeContext::new(CubePerspective::Centered, true),
            CubeContext::new(CubePerspective::Mine, true),
            CubeContext::new(CubePerspective::Theirs, false),
        ];
        for (wlabel, bases) in [("fixedpool", &fp_base), ("expand21", &exp_base)] {
            for (clabel, ctxs) in [("2 contexts", &ctx2[..]), ("3 contexts", &ctx3[..])] {
                let (us_eval, us_board) = bench_cubeful_shared(&model, bases, 400, ctxs, 1_000);
                println!(
                    "  {wlabel:9} {clabel}: {us_eval:6.3} us/ctx-row ({us_board:6.3} us/board)"
                );
            }
        }
    }

    println!("\n=== Phase 1 Hard Gates Summary ===");
    println!(
        "  fixedpool 1 P-core (n=400): {fp_us1:.3} us/row | 10 P-cores: {:.3}M rows/s ({fp_scale:.2}x)",
        fp_r10 / 1e6
    );
    println!(
        "  expand21  1 P-core (n=400): {exp_us1:.3} us/row (gate <= 2.500 us/row) | 10 P-cores: {:.3}M rows/s ({exp_scale:.2}x, gate >= 8.00x & >= 3.20M rows/s)",
        exp_r10 / 1e6
    );
}
