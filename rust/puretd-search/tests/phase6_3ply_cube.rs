//! Phase 6 cube-only 3-ply verification:
//! - `AnalysisPreset::Analysis3PlyCube` and `SearchConfig::analysis_3ply_cube` invariants
//! - Money cube (`Cubeful` and `Prob5Jan`): 0-ULP bit-exact determinism across
//!   `1t cache=off` == `1t cache=on` == `10t cache=on`, streaming `1 -> 2 -> 3` parity,
//!   and checker preset capped at 2-ply.
//! - Match cube (`Prob5` + Kazaross-XG2 MET + Janowski): 0-ULP bit-exact determinism across
//!   `1t cache=off` == `10t cache=on`, streaming `1 -> 2 -> 3` parity, and checker capped at 2-ply.

use std::path::PathBuf;
use std::sync::Arc;

use puretd_nn::Model;
use puretd_search::{
    filter_hash, AnalysisPreset, BearoffStore, CancelToken, CubeOwner, CubeState, Engine,
    EngineMode, MatchContext, MatchCubeOwner, MoveFilter, SearchConfig, SearchScratch,
};
use puretd_sys::{BoardState, WHITE};

fn exports_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("local-exports")
}

/// Non-trivial contact board with both sides holding points (used for 3-ply cube tests).
fn contact_test_board() -> BoardState {
    // 24 points (>0 WHITE, <0 BLACK), 15 checkers each.
    let mut points = [0i32; 24];
    // WHITE: 2 on 24 (idx 23), 3 on 13 (idx 12), 2 on 8 (idx 7), 4 on 6 (idx 5), 2 on 5 (idx 4), 2 on 4 (idx 3)
    points[23] = 2;
    points[12] = 3;
    points[7] = 2;
    points[5] = 4;
    points[4] = 2;
    points[3] = 2;
    // BLACK: -2 on 1 (idx 0), -3 on 12 (idx 11), -2 on 17 (idx 16), -4 on 19 (idx 18), -2 on 20 (idx 19), -2 on 21 (idx 20)
    points[0] = -2;
    points[11] = -3;
    points[16] = -2;
    points[18] = -4;
    points[19] = -2;
    points[20] = -2;
    BoardState {
        points,
        bar: [0, 0],
        off: [0, 0],
        turn: WHITE,
    }
}

#[test]
fn preset_and_filter_hash_invariants() {
    let p = AnalysisPreset::Analysis3PlyCube;
    assert_eq!(p.max_depth(), 3);
    assert_eq!(p.checker_max_depth(), 2);
    assert_eq!(p.level1_filter(), MoveFilter::analysis_3ply_cube_l1());
    assert_eq!(p.level2_filter(), Some(MoveFilter::analysis_3ply_cube_l2()));

    let l1 = MoveFilter::analysis_3ply_cube_l1();
    let l2 = MoveFilter::analysis_3ply_cube_l2();
    assert_eq!(p.inner_filters(), [l2, l1]);

    // Depth-3 cache tag distinguishes L2 vs L1; depth-2 tag depends only on filters[0].
    assert_ne!(filter_hash(3, &[l2, l1]), filter_hash(3, &[l1, l1]));
    assert_eq!(filter_hash(2, &[l2, l1]), filter_hash(2, &[l2]));
    assert_eq!(filter_hash(1, &[l2, l1]), 0);

    let cfg = SearchConfig::analysis_3ply_cube(EngineMode::Cubeful);
    assert!(cfg.clamp_cubeful_leaves);
    assert_eq!(cfg.level1_filter, l1);
    assert_eq!(cfg.level2_filter, Some(l2));
    assert!(cfg.validate(EngineMode::Cubeful).is_ok());
}

#[test]
fn money_cube_3ply_zero_ulp_determinism_and_streaming() {
    let dir = exports_dir();
    let cf_path = dir.join("cubeful_money_512_512_256_256.bin");
    let bo_path = dir.join("bg_bearoff_c.bin");
    if !cf_path.exists() || !bo_path.exists() {
        eprintln!("skipping money_cube_3ply test (local-exports missing)");
        return;
    }

    let model = Arc::new(Model::load(&cf_path).expect("load cubeful model"));
    let bearoff = Arc::new(BearoffStore::open(&bo_path).expect("open bearoff"));
    let board = contact_test_board();
    let cube = CubeState {
        owner: CubeOwner::Centered,
        value: 1,
        jacoby: true,
    };

    let base_cfg = SearchConfig::analysis_3ply_cube(EngineMode::Cubeful);

    let eng_1t_nocache = Engine::from_model(model.clone(), EngineMode::Cubeful)
        .unwrap()
        .with_bearoff(bearoff.clone())
        .with_config(SearchConfig {
            threads: 1,
            cache_mb: 0,
            ..base_cfg
        })
        .unwrap();
    let eng_1t_cache = Engine::from_model(model.clone(), EngineMode::Cubeful)
        .unwrap()
        .with_bearoff(bearoff.clone())
        .with_config(SearchConfig {
            threads: 1,
            cache_mb: 32,
            ..base_cfg
        })
        .unwrap();
    let eng_par = Engine::from_model(model.clone(), EngineMode::Cubeful)
        .unwrap()
        .with_bearoff(bearoff.clone())
        .with_config(SearchConfig {
            threads: 10,
            cache_mb: 32,
            ..base_cfg
        })
        .unwrap();

    let mut s1 = SearchScratch::new(&model);
    let mut s2 = SearchScratch::new(&model);
    let mut s3 = SearchScratch::new(&model);

    let r_1t_nc = eng_1t_nocache
        .analyze_cube(&board, cube, 3, &mut s1)
        .unwrap();
    let r_1t_c = eng_1t_cache.analyze_cube(&board, cube, 3, &mut s2).unwrap();
    let r_par = eng_par.analyze_cube(&board, cube, 3, &mut s3).unwrap();
    let r_preset = eng_par
        .analyze_cube_preset(&board, cube, AnalysisPreset::Analysis3PlyCube, &mut s3)
        .unwrap();

    assert_eq!(r_1t_nc.v_no_double.to_bits(), r_1t_c.v_no_double.to_bits());
    assert_eq!(
        r_1t_nc.v_double_take.to_bits(),
        r_1t_c.v_double_take.to_bits()
    );
    assert_eq!(r_1t_nc.v_no_double.to_bits(), r_par.v_no_double.to_bits());
    assert_eq!(
        r_1t_nc.v_double_take.to_bits(),
        r_par.v_double_take.to_bits()
    );
    assert_eq!(
        r_1t_nc.v_no_double.to_bits(),
        r_preset.v_no_double.to_bits()
    );
    assert_eq!(
        r_1t_nc.v_double_take.to_bits(),
        r_preset.v_double_take.to_bits()
    );
    assert_eq!(r_preset.decision, r_1t_nc.decision);

    // Streaming emits depths [1, 2, 3] and final depth-3 matches preset bit-identically.
    let cancel = CancelToken::new();
    let mut seen_depths = Vec::new();
    eng_par.clear_cache();
    let r_stream = eng_par
        .analyze_cube_streaming(
            &board,
            cube,
            AnalysisPreset::Analysis3PlyCube,
            &cancel,
            |u| seen_depths.push(u.depth),
        )
        .unwrap();
    assert_eq!(seen_depths, vec![1, 2, 3]);
    assert_eq!(
        r_stream.v_no_double.to_bits(),
        r_preset.v_no_double.to_bits()
    );
    assert_eq!(
        r_stream.v_double_take.to_bits(),
        r_preset.v_double_take.to_bits()
    );

    // Checker streaming under Analysis3PlyCube caps at [1, 2] and matches Analysis2Ply bit-for-bit.
    let mut chk_depths = Vec::new();
    let chk_3c = eng_par
        .analyze_moves_streaming(
            &board,
            (6, 5),
            Some(cube),
            AnalysisPreset::Analysis3PlyCube,
            &cancel,
            |u| chk_depths.push(u.depth),
        )
        .unwrap();
    let chk_2 = eng_par
        .analyze_moves_streaming(
            &board,
            (6, 5),
            Some(cube),
            AnalysisPreset::Analysis2Ply,
            &cancel,
            |_| {},
        )
        .unwrap();
    assert_eq!(chk_depths, vec![1, 2]);
    assert_eq!(chk_3c.len(), chk_2.len());
    for (a, b) in chk_3c.iter().zip(chk_2.iter()) {
        assert_eq!(a.index, b.index);
        assert_eq!(a.score.to_bits(), b.score.to_bits());
    }
}

#[test]
fn match_cube_3ply_zero_ulp_determinism_and_streaming() {
    let dir = exports_dir();
    let p5_path = dir.join("cubeless_prob5_512_512_256_256.bin");
    let bo_path = dir.join("bg_bearoff_c.bin");
    if !p5_path.exists() || !bo_path.exists() {
        eprintln!("skipping match_cube_3ply test (local-exports missing)");
        return;
    }

    let model = Arc::new(Model::load(&p5_path).expect("load prob5 model"));
    let bearoff = Arc::new(BearoffStore::open(&bo_path).expect("open bearoff"));
    let board = contact_test_board();
    let ctx = MatchContext {
        my_away: 5,
        opp_away: 5,
        cube_value: 1,
        cube_owner: MatchCubeOwner::Centered,
        crawford: false,
    };

    let base_cfg = SearchConfig::analysis_3ply_cube(EngineMode::Prob5);
    let eng_1t_nc = Engine::from_model(model.clone(), EngineMode::Prob5)
        .unwrap()
        .with_bearoff(bearoff.clone())
        .with_config(SearchConfig {
            threads: 1,
            cache_mb: 0,
            ..base_cfg
        })
        .unwrap();
    let eng_par = Engine::from_model(model.clone(), EngineMode::Prob5)
        .unwrap()
        .with_bearoff(bearoff.clone())
        .with_config(SearchConfig {
            threads: 10,
            cache_mb: 32,
            ..base_cfg
        })
        .unwrap();

    let r_1t_nc = eng_1t_nc
        .analyze_match_cube(&board, ctx, AnalysisPreset::Analysis3PlyCube)
        .unwrap();
    let r_par = eng_par
        .analyze_match_cube(&board, ctx, AnalysisPreset::Analysis3PlyCube)
        .unwrap();
    let r_depth = eng_par.analyze_match_cube_at_depth(&board, ctx, 3).unwrap();

    assert_eq!(r_1t_nc.depth, 3);
    assert_eq!(r_1t_nc.v_nd_mwc.to_bits(), r_par.v_nd_mwc.to_bits());
    assert_eq!(r_1t_nc.v_dt_mwc.to_bits(), r_par.v_dt_mwc.to_bits());
    assert_eq!(r_1t_nc.v_dp_mwc.to_bits(), r_par.v_dp_mwc.to_bits());
    assert_eq!(r_1t_nc.offer_double, r_par.offer_double);
    assert_eq!(r_1t_nc.take, r_par.take);
    assert_eq!(r_1t_nc.v_nd_mwc.to_bits(), r_depth.v_nd_mwc.to_bits());
    assert_eq!(r_1t_nc.v_dt_mwc.to_bits(), r_depth.v_dt_mwc.to_bits());

    // Streaming emits [1, 2, 3] and final depth-3 matches non-streaming bit-identically.
    let cancel = CancelToken::new();
    let mut seen_depths = Vec::new();
    eng_par.clear_cache();
    let r_stream = eng_par
        .analyze_match_cube_streaming(
            &board,
            ctx,
            AnalysisPreset::Analysis3PlyCube,
            &cancel,
            |u| seen_depths.push(u.depth),
        )
        .unwrap();
    assert_eq!(seen_depths, vec![1, 2, 3]);
    assert_eq!(r_stream.v_nd_mwc.to_bits(), r_par.v_nd_mwc.to_bits());
    assert_eq!(r_stream.v_dt_mwc.to_bits(), r_par.v_dt_mwc.to_bits());

    // Match checker analysis under Analysis3PlyCube caps at 2-ply and matches Analysis2Ply.
    let m_3c = eng_par
        .analyze_match_moves(&board, (6, 5), ctx, AnalysisPreset::Analysis3PlyCube)
        .unwrap();
    let m_2 = eng_par
        .analyze_match_moves(&board, (6, 5), ctx, AnalysisPreset::Analysis2Ply)
        .unwrap();
    assert_eq!(m_3c.len(), m_2.len());
    for (a, b) in m_3c.iter().zip(m_2.iter()) {
        assert_eq!(a.index, b.index);
        assert_eq!(a.depth, b.depth);
        assert!(a.depth <= 2);
        assert_eq!(a.mwc.to_bits(), b.mwc.to_bits());
    }
}
