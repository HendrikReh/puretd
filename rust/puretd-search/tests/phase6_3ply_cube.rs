//! Phase 6 cube-only 3-ply verification:
//! - `AnalysisPreset::Analysis3PlyCube` and `SearchConfig::analysis_3ply_cube` invariants
//! - Money cube (`Cubeful` and `Prob5Jan`): 0-ULP bit-exact determinism across
//!   `1t cache=off` == `1t cache=on` == `10t cache=on`, streaming `1 -> 2 -> 3` parity,
//!   and checker preset capped at 2-ply.
//! - Match cube (`Prob5` + Kazaross-XG2 MET + Janowski): 0-ULP bit-exact determinism across
//!   `1t cache=off` == `10t cache=on`, streaming `1 -> 2 -> 3` parity, and checker capped at 2-ply.

use std::path::PathBuf;
use std::sync::Arc;

use puretd_nn::bgnv::{Activation, OutputMode};
use puretd_nn::Model;
use puretd_search::{
    filter_hash, AnalysisPreset, BearoffStore, CancelToken, CubeOwner, CubeState, Engine,
    EngineMode, MatchContext, MatchCubeOwner, MoveFilter, SearchConfig, SearchError, SearchScratch,
};
use puretd_sys::{BoardState, Play, MAX_PLAYS, WHITE};

fn exports_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .join("local-exports")
}

// Small board-dependent networks keep the parity checks runnable in a clean checkout.
fn fixture_model(mode: EngineMode) -> Arc<Model> {
    let (encoder, inputs, output, bias) = match mode {
        EngineMode::Cubeful => ("cubeful_perspective196", 200, OutputMode::Equity, 1.5),
        EngineMode::Prob5 | EngineMode::Prob5Jan => ("perspective196", 196, OutputMode::Prob5, 0.0),
        _ => unreachable!(),
    };
    let hidden = 8;
    let weights = |n: usize| {
        (0..n)
            .map(|i| ((i * 13 % 47) as f32 - 23.0) / 50.0)
            .collect()
    };
    let outputs = output.output_dim();
    Arc::new(
        Model::from_parts(
            encoder,
            inputs,
            Activation::Relu,
            output,
            vec![hidden],
            &[weights(inputs * hidden), weights(hidden * outputs)],
            &[vec![0.1; hidden], vec![bias; outputs]],
        )
        .unwrap(),
    )
}

fn small_contact_board() -> BoardState {
    let mut points = [0; 24];
    points[13] = 2;
    points[6] = 1;
    points[10] = -2;
    points[17] = -1;
    BoardState {
        points,
        bar: [0; 2],
        off: [12; 2],
        turn: WHITE,
    }
}

fn parity_engine(
    model: &Arc<Model>,
    mode: EngineMode,
    bearoff: Option<&Arc<BearoffStore>>,
    config: SearchConfig,
) -> Engine {
    let engine = Engine::from_model_with_config(Arc::clone(model), mode, config).unwrap();
    match bearoff {
        Some(bo) => engine.with_bearoff(bo.clone()),
        None => engine,
    }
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
fn candidate_evaluation_validates_cube_before_dispatch() {
    let model = fixture_model(EngineMode::Cubeful);
    let mut plays = vec![Play::default(); MAX_PLAYS];
    assert!(BoardState::initial().legal_plays(3, 1, &mut plays) > 0);
    let candidates = [(0, plays[0].resulting_state)];
    for threads in [1, 2] {
        let config = SearchConfig {
            threads,
            cache_mb: 0,
            ..SearchConfig::default()
        };
        let engine = parity_engine(&model, EngineMode::Cubeful, None, config);
        let mut scratch = engine.new_scratch();
        assert!(matches!(
            engine.eval_candidates_at_depth(&candidates, None, 2, &mut scratch),
            Err(SearchError::MissingCube)
        ));
        let invalid = CubeState::new(CubeOwner::Centered, 3, true);
        assert!(matches!(
            engine.eval_candidates_at_depth(&candidates, Some(invalid), 2, &mut scratch),
            Err(SearchError::InvalidArguments(_))
        ));
    }
}

#[test]
fn named_preset_separates_clamped_and_unclamped_cache_entries() {
    let mode = EngineMode::Cubeful;
    let board = small_contact_board();
    let cube = CubeState::centered(true);
    let config = SearchConfig {
        clamp_cubeful_leaves: false,
        threads: 1,
        ..SearchConfig::analysis_3ply_cube(mode)
    };
    let engine = parity_engine(&fixture_model(mode), mode, None, config);
    let mut scratch = engine.new_scratch();
    let raw = engine.analyze_cube(&board, cube, 3, &mut scratch).unwrap();
    let clamped = engine
        .analyze_cube_preset(&board, cube, AnalysisPreset::Analysis3PlyCube, &mut scratch)
        .unwrap();
    // On this fixture the take branch exceeds the legal payoff without the clamp.
    assert_ne!(raw.v_double_take.to_bits(), clamped.v_double_take.to_bits());
    let fixed_depth = engine.analyze_cube(&board, cube, 3, &mut scratch).unwrap();
    assert_eq!(
        raw.v_double_take.to_bits(),
        fixed_depth.v_double_take.to_bits()
    );
}

#[test]
fn cubeful_money_3ply_parity() {
    let mode = EngineMode::Cubeful;
    check_money_parity(fixture_model(mode), mode, None, small_contact_board());
}

#[test]
fn janowski_money_3ply_parity() {
    let mode = EngineMode::Prob5Jan;
    check_money_parity(fixture_model(mode), mode, None, small_contact_board());
}

fn check_money_parity(
    model: Arc<Model>,
    mode: EngineMode,
    bearoff: Option<&Arc<BearoffStore>>,
    board: BoardState,
) {
    let cube = CubeState::centered(true);
    let base_cfg = SearchConfig::analysis_3ply_cube(mode);
    let engine = |threads, cache_mb| {
        parity_engine(
            &model,
            mode,
            bearoff,
            SearchConfig {
                threads,
                cache_mb,
                ..base_cfg
            },
        )
    };
    let eng_1t_nocache = engine(1, 0);
    let eng_1t_cache = engine(1, 32);
    let eng_par = engine(10, 32);
    // Per-call preset selection on an ordinarily configured engine must match fixed depth
    // with the benchmark's explicit configuration.
    let eng_default = parity_engine(&model, mode, bearoff, SearchConfig::default_for_mode(mode));

    let mut s1 = SearchScratch::new(&model);
    let mut s2 = SearchScratch::new(&model);
    let mut s3 = SearchScratch::new(&model);

    let r_1t_nc = eng_1t_nocache
        .analyze_cube(&board, cube, 3, &mut s1)
        .unwrap();
    let r_1t_c = eng_1t_cache.analyze_cube(&board, cube, 3, &mut s2).unwrap();
    let r_par = eng_par.analyze_cube(&board, cube, 3, &mut s3).unwrap();
    let r_preset = eng_default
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
    eng_default.clear_cache();
    let r_stream = eng_default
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
    check_match_parity(
        fixture_model(EngineMode::Prob5),
        None,
        small_contact_board(),
    );
}

#[test]
#[ignore = "requires exported production money and prob5 models and the bearoff table"]
fn production_model_money_and_match_parity() {
    let dir = exports_dir();
    let bearoff = Arc::new(BearoffStore::open(dir.join("bg_bearoff_c.bin")).unwrap());
    let cubeful = Arc::new(Model::load(dir.join("cubeful_money_512_512_256_256.bin")).unwrap());
    let prob5 = Arc::new(Model::load(dir.join("cubeless_prob5_512_512_256_256.bin")).unwrap());
    let board = contact_test_board();
    check_money_parity(cubeful, EngineMode::Cubeful, Some(&bearoff), board);
    check_money_parity(prob5.clone(), EngineMode::Prob5Jan, Some(&bearoff), board);
    check_match_parity(prob5, Some(&bearoff), board);
}

fn check_match_parity(model: Arc<Model>, bearoff: Option<&Arc<BearoffStore>>, board: BoardState) {
    let ctx = MatchContext {
        my_away: 5,
        opp_away: 5,
        cube_value: 1,
        cube_owner: MatchCubeOwner::Centered,
        crawford: false,
    };

    let base_cfg = SearchConfig::analysis_3ply_cube(EngineMode::Prob5);
    let engine = |threads, cache_mb| {
        parity_engine(
            &model,
            EngineMode::Prob5,
            bearoff,
            SearchConfig {
                threads,
                cache_mb,
                ..base_cfg
            },
        )
    };
    let eng_1t_nc = engine(1, 0);
    let eng_par = engine(10, 32);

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
