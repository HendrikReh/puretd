//! Phase 1 oracle parity & 0-ULP invariance test suite for `puretd-nn`.
//!
//! Tests all 7 exported BGNV v2 models in `local-exports/` against
//! `puretd_sys::oracle::{OracleNnModel, OracleBgcEngine}` on real encoded
//! positions from `experiments/benchmarks/fixedpool_positions.json` and
//! `experiments/benchmarks/fixedpool_cubeful_positions.json`.

use std::fs;
use std::path::PathBuf;
use std::sync::Arc;

use puretd_nn::{
    prob5_impossible_mask, prob5_impossible_mask_board, CubeContext, CubePerspective, EngineKind,
    EvalScratch, Model, OutputMode, BASE_FEATURES_196,
};
use puretd_sys::oracle::{OracleBgcEngine, OracleNnModel};
use puretd_sys::{
    encode_state, prob5_impossible_mask_one, BoardState, BGC_KIND_CUBEFUL, BGC_KIND_EQUITY,
    BGC_KIND_PROB, BGC_KIND_PROB5,
};
use serde::Deserialize;

const ALL_EXPORTS: [&str; 7] = [
    "cubeful_money_512_512_256.bin",
    "cubeful_money_512_512_256_256.bin",
    "cubeless_money_512_512_256.bin",
    "cubeless_money_512_512_256_256.bin",
    "cubeless_prob5_512_512_256_256.bin",
    "dmp_512_512_256.bin",
    "dmp_512_512_256_256.bin",
];

#[derive(Deserialize)]
struct CubelessPool {
    positions: Vec<CubelessEntry>,
}

#[derive(Deserialize)]
struct CubelessEntry {
    points: [i32; 24],
    bar: [i32; 2],
    off: [i32; 2],
    turn: i32,
}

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
        .expect("rust/")
        .parent()
        .expect("repo root")
        .to_path_buf()
}

fn export_path(name: &str) -> PathBuf {
    repo_root().join("local-exports").join(name)
}

fn kind_to_bgc(kind: EngineKind) -> i32 {
    match kind {
        EngineKind::Prob => BGC_KIND_PROB,
        EngineKind::Equity => BGC_KIND_EQUITY,
        EngineKind::Cubeful => BGC_KIND_CUBEFUL,
        EngineKind::Prob5 => BGC_KIND_PROB5,
    }
}

fn load_cubeless_positions(n: usize) -> (Vec<BoardState>, Vec<f32>) {
    let path = repo_root().join("experiments/benchmarks/fixedpool_positions.json");
    let raw = fs::read_to_string(&path).expect("read fixedpool_positions.json");
    let pool: CubelessPool = serde_json::from_str(&raw).expect("parse fixedpool_positions.json");
    assert!(pool.positions.len() >= n);

    let mut boards = Vec::with_capacity(n);
    let mut feats = vec![0.0f32; n * BASE_FEATURES_196];
    let mut f = [0.0f32; BASE_FEATURES_196];
    for (i, e) in pool.positions.iter().take(n).enumerate() {
        let b = BoardState {
            points: e.points,
            bar: e.bar,
            off: e.off,
            turn: e.turn,
        };
        encode_state(&b, &mut f);
        feats[i * BASE_FEATURES_196..(i + 1) * BASE_FEATURES_196].copy_from_slice(&f);
        boards.push(b);
    }
    (boards, feats)
}

fn load_cubeful_positions(n: usize) -> (Vec<BoardState>, Vec<f32>, Vec<f32>) {
    let path = repo_root().join("experiments/benchmarks/fixedpool_cubeful_positions.json");
    let raw = fs::read_to_string(&path).expect("read fixedpool_cubeful_positions.json");
    let pool: CubefulPool =
        serde_json::from_str(&raw).expect("parse fixedpool_cubeful_positions.json");
    assert!(pool.checker.len() >= n);

    let mut boards = Vec::with_capacity(n);
    let mut base196 = vec![0.0f32; n * BASE_FEATURES_196];
    let mut full200 = vec![0.0f32; n * 200];
    let mut f = [0.0f32; BASE_FEATURES_196];
    for (i, e) in pool.checker.iter().take(n).enumerate() {
        let b = BoardState {
            points: e.points,
            bar: e.bar,
            off: e.off,
            turn: e.turn,
        };
        encode_state(&b, &mut f);
        base196[i * 196..(i + 1) * 196].copy_from_slice(&f);
        let row = &mut full200[i * 200..(i + 1) * 200];
        row[..196].copy_from_slice(&f);
        let persp = if e.cube_owner == 0 {
            0
        } else if e.cube_owner == e.turn + 1 {
            1
        } else {
            2
        };
        row[196 + persp] = 1.0;
        row[199] = (i & 1) as f32;
        boards.push(b);
    }
    (boards, base196, full200)
}

fn within_tol(got: f32, expected: f32) -> bool {
    let diff = (got - expected).abs();
    let tol = 1e-5f32.max(1e-4 * expected.abs());
    diff <= tol
}

#[test]
fn all_7_exports_kind_and_metadata_match_oracle() {
    for name in ALL_EXPORTS {
        let path = export_path(name);
        let model = Model::load(&path).unwrap_or_else(|e| panic!("Model::load({name}): {e}"));
        let eng = OracleBgcEngine::open(&path)
            .unwrap_or_else(|e| panic!("OracleBgcEngine::open({name}): {e}"));
        let nn = OracleNnModel::load(&path)
            .unwrap_or_else(|e| panic!("OracleNnModel::load({name}): {e}"));

        assert_eq!(
            kind_to_bgc(model.kind()),
            eng.kind(),
            "EngineKind mismatch for {name}"
        );
        assert_eq!(
            model.input_size(),
            eng.input_size(),
            "input_size mismatch for {name}"
        );
        assert_eq!(
            model.encoder_name(),
            eng.encoder_name(),
            "encoder_name mismatch for {name}"
        );
        assert_eq!(
            model.format_version(),
            eng.format_version(),
            "format_version mismatch for {name}"
        );
        assert_eq!(
            model.num_hidden_layers(),
            nn.num_hidden(),
            "num_hidden mismatch for {name}"
        );
        let expected_hidden: Vec<usize> = nn.hidden_sizes().iter().map(|&h| h as usize).collect();
        assert_eq!(
            model.hidden_sizes(),
            expected_hidden.as_slice(),
            "hidden_sizes mismatch for {name}"
        );
    }
}

#[test]
fn all_7_exports_forward_parity_vs_oracle() {
    let n = 256usize;
    let (_boards_196, feats_196) = load_cubeless_positions(n);
    let (_boards_200, _base_196, feats_200) = load_cubeful_positions(n);

    for name in ALL_EXPORTS {
        let path = export_path(name);
        let model = Model::load(&path).unwrap();
        let mut oracle = OracleNnModel::load(&path).unwrap();
        let mut scratch = EvalScratch::new(&model);

        let stride = model.input_size();
        let inputs = if stride == 200 {
            &feats_200
        } else {
            &feats_196
        };
        let out_dim = model.output_dim();

        let mut batch_out = vec![0.0f32; n * out_dim];
        model.forward_batch(inputs, stride, n, &mut batch_out, &mut scratch);

        let mut max_abs = 0.0f32;
        let mut max_rel = 0.0f32;

        if model.output_mode() == OutputMode::Prob5 {
            oracle.set_prob5_board_sanity(false);
            for i in 0..n {
                let row = &inputs[i * stride..(i + 1) * stride];
                let (ref_p, ref_eq) = oracle.forward_prob5(row);
                let raw: [f32; 5] = batch_out[i * 5..(i + 1) * 5].try_into().unwrap();
                let (got_p, got_eq) = puretd_nn::prob5_postprocess(raw, None);

                for j in 0..5 {
                    let diff = (got_p[j] - ref_p[j]).abs();
                    max_abs = max_abs.max(diff);
                    if ref_p[j].abs() > 1e-6 {
                        max_rel = max_rel.max(diff / ref_p[j].abs());
                    }
                    assert!(
                        within_tol(got_p[j], ref_p[j]),
                        "{name} row {i} p[{j}]: got={} ref={} diff={diff}",
                        got_p[j],
                        ref_p[j]
                    );
                }
                let eq_diff = (got_eq - ref_eq).abs();
                max_abs = max_abs.max(eq_diff);
                if ref_eq.abs() > 1e-6 {
                    max_rel = max_rel.max(eq_diff / ref_eq.abs());
                }
                assert!(
                    within_tol(got_eq, ref_eq),
                    "{name} row {i} equity5: got={got_eq} ref={ref_eq} diff={eq_diff}"
                );
            }
        } else {
            for i in 0..n {
                let row = &inputs[i * stride..(i + 1) * stride];
                let ref_v = oracle.forward(row);
                let got_v = batch_out[i];
                let diff = (got_v - ref_v).abs();
                max_abs = max_abs.max(diff);
                if ref_v.abs() > 1e-6 {
                    max_rel = max_rel.max(diff / ref_v.abs());
                }
                assert!(
                    within_tol(got_v, ref_v),
                    "{name} row {i}: got={got_v} ref={ref_v} diff={diff}"
                );
            }
        }

        eprintln!("[oracle_parity] {name:38}: n={n} max_abs={max_abs:.3e} max_rel={max_rel:.3e}");
    }
}

#[test]
fn prob5_clamps_board_sanity_and_equity5_match_oracle_bgc_and_janowski() {
    let n = 400usize;
    let (boards, feats_196) = load_cubeless_positions(n);
    let path = export_path("cubeless_prob5_512_512_256_256.bin");

    let model = Model::load(&path).unwrap();
    let mut scratch = EvalScratch::new(&model);
    let mut oracle_nn = OracleNnModel::load(&path).unwrap();
    let mut oracle_eng = OracleBgcEngine::open(&path).unwrap();
    let mut oracle_jan = OracleBgcEngine::open_janowski(&path).unwrap();

    let mut sanity_hits = 0usize;
    let mut max_abs_off = 0.0f32;
    let mut max_abs_on = 0.0f32;

    for (i, board) in boards.iter().enumerate() {
        let feat: &[f32; 196] = feats_196[i * 196..(i + 1) * 196].try_into().unwrap();

        // 1. Exact impossible-mask parity against C `prob5_impossible_mask` (both float & integer board paths).
        let rust_mask = prob5_impossible_mask(feat);
        let board_bits =
            prob5_impossible_mask_board(&board.points, board.bar, board.off, board.turn);
        let c_mask = prob5_impossible_mask_one(feat);
        for j in 0..4 {
            assert_eq!(
                u8::from(rust_mask[j]),
                c_mask[j],
                "prob5_impossible_mask mismatch at row {i} slot {j}"
            );
            assert_eq!(
                (board_bits >> j) & 1,
                c_mask[j],
                "prob5_impossible_mask_board mismatch at row {i} slot {j}"
            );
        }
        if rust_mask.iter().any(|&b| b) {
            sanity_hits += 1;
        }

        // 2. board_sanity = false: compare vs OracleNnModel, OracleBgcEngine::open, and OracleBgcEngine::open_janowski(sanity=false)
        let (got_p_off, got_eq_off) = model.eval_prob5(feat, false, &mut scratch);
        oracle_nn.set_prob5_board_sanity(false);
        let (nn_p_off, nn_eq_off) = oracle_nn.forward_prob5(feat);
        let (bgc_p, bgc_eq) = oracle_eng.value_prob5(board).unwrap();
        oracle_jan.set_janowski_opts(0.7, false).unwrap();
        let (jan_p_off, jan_eq_off) = oracle_jan.value_prob5(board).unwrap();

        for j in 0..5 {
            assert!(within_tol(got_p_off[j], nn_p_off[j]));
            assert!(within_tol(got_p_off[j], bgc_p[j]));
            assert!(within_tol(got_p_off[j], jan_p_off[j]));
            max_abs_off = max_abs_off
                .max((got_p_off[j] - bgc_p[j]).abs())
                .max((got_p_off[j] - jan_p_off[j]).abs());
        }
        assert!(within_tol(got_eq_off, nn_eq_off));
        assert!(within_tol(got_eq_off, bgc_eq));
        assert!(within_tol(got_eq_off, jan_eq_off));
        max_abs_off = max_abs_off
            .max((got_eq_off - bgc_eq).abs())
            .max((got_eq_off - jan_eq_off).abs());

        // 3. board_sanity = true: compare vs OracleNnModel(sanity=true) and OracleBgcEngine::open_janowski(sanity=true)
        let (got_p_on, got_eq_on) = model.eval_prob5(feat, true, &mut scratch);
        oracle_nn.set_prob5_board_sanity(true);
        let (nn_p_on, nn_eq_on) = oracle_nn.forward_prob5(feat);
        oracle_jan.set_janowski_opts(0.7, true).unwrap();
        let (jan_p_on, jan_eq_on) = oracle_jan.value_prob5(board).unwrap();

        for j in 0..5 {
            assert!(
                within_tol(got_p_on[j], nn_p_on[j]),
                "sanity=true nn row {i} p[{j}]: got={} ref={}",
                got_p_on[j],
                nn_p_on[j]
            );
            assert!(
                within_tol(got_p_on[j], jan_p_on[j]),
                "sanity=true jan row {i} p[{j}]: got={} ref={}",
                got_p_on[j],
                jan_p_on[j]
            );
            max_abs_on = max_abs_on
                .max((got_p_on[j] - nn_p_on[j]).abs())
                .max((got_p_on[j] - jan_p_on[j]).abs());
        }
        assert!(within_tol(got_eq_on, nn_eq_on));
        assert!(within_tol(got_eq_on, jan_eq_on));
        max_abs_on = max_abs_on
            .max((got_eq_on - nn_eq_on).abs())
            .max((got_eq_on - jan_eq_on).abs());

        // Verify nested-event clamps hold strictly.
        for probs in [got_p_off, got_p_on] {
            assert!(probs[0] >= 0.0 && probs[0] <= 1.0);
            assert!(probs[1] >= 0.0 && probs[1] <= probs[0]);
            assert!(probs[2] >= 0.0 && probs[2] <= probs[1]);
            assert!(probs[3] >= 0.0 && probs[3] <= 1.0 - probs[0]);
            assert!(probs[4] >= 0.0 && probs[4] <= probs[3]);
        }
    }

    assert!(
        sanity_hits > 10,
        "expected real pool to exercise board_sanity zeroing (got {sanity_hits} hits)"
    );
    eprintln!(
        "[prob5_parity] n={n} sanity_hits={sanity_hits} max_abs(off)={max_abs_off:.3e} max_abs(on)={max_abs_on:.3e}"
    );
}

#[test]
fn zero_ulp_batch_cubeful_contexts_and_multithread_invariance() {
    let n = 400usize;
    let (_b196, feats_196) = load_cubeless_positions(n);
    let (_b200, base_196, feats_200) = load_cubeful_positions(n);

    // 1. Batch vs single 0-ULP across ALL 7 exported nets and awkward sizes.
    for name in ALL_EXPORTS {
        let model = Model::load(export_path(name)).unwrap();
        let mut scratch = EvalScratch::new(&model);
        let stride = model.input_size();
        let out_dim = model.output_dim();
        let inputs = if stride == 200 {
            &feats_200
        } else {
            &feats_196
        };

        let mut singles = vec![0.0f32; n * out_dim];
        for r in 0..n {
            model.forward_single(
                &inputs[r * stride..(r + 1) * stride],
                &mut singles[r * out_dim..(r + 1) * out_dim],
                &mut scratch,
            );
        }

        for &bs in &[1usize, 2, 3, 4, 5, 7, 13, 64, 137, 384, 400] {
            let mut batch = vec![0.0f32; bs * out_dim];
            model.forward_batch(inputs, stride, bs, &mut batch, &mut scratch);
            for i in 0..bs * out_dim {
                assert_eq!(
                    batch[i].to_bits(),
                    singles[i].to_bits(),
                    "0-ULP batch!=single for {name} bs={bs} idx={i}"
                );
            }
        }
    }

    // 2. Cubeful context sharing (single & batch) 0-ULP across both cubeful nets.
    let all_contexts = [
        CubeContext::new(CubePerspective::Centered, false),
        CubeContext::new(CubePerspective::Centered, true),
        CubeContext::new(CubePerspective::Mine, false),
        CubeContext::new(CubePerspective::Mine, true),
        CubeContext::new(CubePerspective::Theirs, false),
        CubeContext::new(CubePerspective::Theirs, true),
    ];
    for name in [
        "cubeful_money_512_512_256.bin",
        "cubeful_money_512_512_256_256.bin",
    ] {
        let model = Model::load(export_path(name)).unwrap();
        let mut scratch = EvalScratch::new(&model);
        let nb = 73usize;

        for ctx_len in [1usize, 2, 3, 5, 6] {
            let ctxs = &all_contexts[..ctx_len];
            let mut shared_batch = vec![0.0f32; nb * ctx_len];
            model.forward_cubeful_contexts_batch(
                &base_196,
                BASE_FEATURES_196,
                nb,
                ctxs,
                &mut shared_batch,
                &mut scratch,
            );

            for b in 0..nb {
                let base = &base_196[b * 196..(b + 1) * 196];
                let mut shared_one = vec![0.0f32; ctx_len];
                model.forward_cubeful_contexts(base, ctxs, &mut shared_one, &mut scratch);

                for (ci, ctx) in ctxs.iter().enumerate() {
                    let mut full = [0.0f32; 200];
                    full[..196].copy_from_slice(base);
                    full[196 + ctx.perspective as usize] = 1.0;
                    full[199] = if ctx.is_cube_action { 1.0 } else { 0.0 };
                    let mut ref_one = [0.0f32; 1];
                    model.forward_single(&full, &mut ref_one, &mut scratch);

                    assert_eq!(
                        shared_one[ci].to_bits(),
                        ref_one[0].to_bits(),
                        "0-ULP mismatch cubeful_contexts({name}) b={b} ci={ci}"
                    );
                    assert_eq!(
                        shared_batch[b * ctx_len + ci].to_bits(),
                        ref_one[0].to_bits(),
                        "0-ULP mismatch cubeful_contexts_batch({name}) b={b} ci={ci}"
                    );
                }
            }
        }
    }

    // 3. 1-thread vs 10-thread 0-ULP bit-exact parity.
    let model = Arc::new(Model::load(export_path("cubeful_money_512_512_256_256.bin")).unwrap());
    let inputs = Arc::new(feats_200);
    let mut ref_out = vec![0.0f32; n];
    {
        let mut sc = EvalScratch::new(&model);
        model.forward_batch(&inputs, 200, n, &mut ref_out, &mut sc);
    }

    let handles: Vec<_> = (0..10)
        .map(|_| {
            let m = Arc::clone(&model);
            let x = Arc::clone(&inputs);
            std::thread::spawn(move || {
                let mut sc = EvalScratch::new(&m);
                let mut out = vec![0.0f32; n];
                m.forward_batch(&x, 200, n, &mut out, &mut sc);
                out
            })
        })
        .collect();

    for (tid, h) in handles.into_iter().enumerate() {
        let out = h.join().unwrap();
        for i in 0..n {
            assert_eq!(
                out[i].to_bits(),
                ref_out[i].to_bits(),
                "10-thread 0-ULP mismatch on thread {tid} row {i}"
            );
        }
    }
}
