use super::*;
use crate::match_play::met::MatchCubeOwner;
use crate::rollout::DEFAULT_ROLLOUT_SEED;
use puretd_nn::bgnv::{Activation, OutputMode};
use puretd_sys::board_initial;

fn make_test_model(
    encoder_name: &str,
    in_dim: usize,
    hidden: &[usize],
    mode: OutputMode,
    seed: u64,
) -> Arc<Model> {
    let mut s = seed;
    let mut next_f32 = || {
        s = s.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = s;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        (((z >> 40) as f32) / ((1u32 << 24) as f32) - 0.5) * 0.2
    };
    let out_dim = mode.output_dim();
    let mut dims = Vec::with_capacity(hidden.len() + 2);
    dims.push(in_dim);
    dims.extend_from_slice(hidden);
    dims.push(out_dim);
    let mut ws = Vec::new();
    let mut bs = Vec::new();
    for pair in dims.windows(2) {
        ws.push((0..pair[0] * pair[1]).map(|_| next_f32()).collect());
        bs.push((0..pair[1]).map(|_| next_f32()).collect());
    }
    Arc::new(
        Model::from_parts(
            encoder_name,
            in_dim,
            Activation::Relu,
            mode,
            hidden.to_vec(),
            &ws,
            &bs,
        )
        .expect("synthetic model"),
    )
}

#[test]
fn opening_vr_cache_is_zero_ulp_bit_exact_money_and_match() {
    let board = board_initial();
    let cancel = CancelToken::new();
    let cfg = RolloutConfig {
        trials: 72,
        batch_size: 36,
        truncate_plies: Some(4),
        vr_plies: 4,
        playout_plies: 0,
        stratified: true,
        seed: DEFAULT_ROLLOUT_SEED,
        threads: 1,
        disable_playout_bearoff: false,
    };

    // 1. Money Cubeful (shared NoDouble / DoubleTake ply-0 + ply-1 cache).
    let cf_model = make_test_model(
        "cubeful_perspective196",
        200,
        &[32, 32],
        OutputMode::Equity,
        101,
    );
    let cf_eng = Engine::from_model(cf_model, EngineMode::Cubeful).unwrap();
    let cube = CubeState::centered(true);
    let specs = [
        MoneyBranchSpec {
            board,
            cube: Some(cube),
            cube_mult: 1.0,
            pre_cube_at_start: false,
        },
        MoneyBranchSpec {
            board,
            cube: Some(cube.after_take(board.turn)),
            cube_mult: 2.0,
            pre_cube_at_start: false,
        },
    ];
    let caches = cf_eng
        .build_money_opening_caches(&specs, &cfg, &cancel)
        .unwrap();
    assert!(caches[0].ply0_vr.is_some());
    assert!(caches[1].ply0_vr.is_some());
    assert!(caches[0].ply1_vr.iter().any(Option::is_some));

    let empty = BranchOpeningCache::empty();
    let mut guard = RolloutScratchGuard::checkout(cf_eng.model(), 1, false);
    let scratch = &mut guard.scratches[0];
    for (bi, spec) in specs.iter().enumerate() {
        for trial in 0..36u32 {
            let got = cf_eng
                .play_money_trial(board.turn, spec, &caches[bi], trial, &cfg, &cancel, scratch)
                .unwrap();
            let exp = cf_eng
                .play_money_trial(board.turn, spec, &empty, trial, &cfg, &cancel, scratch)
                .unwrap();
            assert_eq!(got.value.to_bits(), exp.value.to_bits());
            assert_eq!(got.raw_value.to_bits(), exp.raw_value.to_bits());
            assert_eq!(got.plies_played, exp.plies_played);
            for j in 0..5 {
                assert_eq!(got.probs5[j].to_bits(), exp.probs5[j].to_bits());
            }
        }
    }

    // 2. Match Prob5Jan (shared NoDouble / DoubleTake ply-0 + ply-1 cache).
    let p5_model = make_test_model("perspective196", 196, &[32, 32], OutputMode::Prob5, 202);
    let p5_eng = Engine::from_model(p5_model, EngineMode::Prob5Jan).unwrap();
    let ctx = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);
    let mspecs = [
        MatchBranchSpec {
            board,
            ctx,
            pre_cube_at_start: false,
        },
        MatchBranchSpec {
            board,
            ctx: ctx.after_take(),
            pre_cube_at_start: false,
        },
    ];
    let mcaches = p5_eng
        .build_match_opening_caches(&mspecs, &cfg, &cancel)
        .unwrap();
    assert!(mcaches[0].ply0_vr.is_some());
    assert!(mcaches[1].ply0_vr.is_some());
    assert!(mcaches[0].ply1_vr.iter().any(Option::is_some));

    let mut mguard = RolloutScratchGuard::checkout(p5_eng.model(), 1, false);
    let mscratch = &mut mguard.scratches[0];
    for (bi, spec) in mspecs.iter().enumerate() {
        for trial in 0..36u32 {
            let got = p5_eng
                .play_match_trial(
                    board.turn,
                    spec,
                    &mcaches[bi],
                    trial,
                    &cfg,
                    &cancel,
                    mscratch,
                )
                .unwrap();
            let exp = p5_eng
                .play_match_trial(board.turn, spec, &empty, trial, &cfg, &cancel, mscratch)
                .unwrap();
            assert_eq!(got.value.to_bits(), exp.value.to_bits());
            assert_eq!(got.raw_value.to_bits(), exp.raw_value.to_bits());
            assert_eq!(got.plies_played, exp.plies_played);
            for j in 0..5 {
                assert_eq!(got.probs5[j].to_bits(), exp.probs5[j].to_bits());
            }
        }
    }
}

#[test]
fn lockstep_microbatch_is_zero_ulp_bit_identical_all_modes_and_match() {
    let board = board_initial();
    let cancel = CancelToken::new();
    let cfg = RolloutConfig {
        trials: 36,
        batch_size: 18,
        truncate_plies: Some(10),
        vr_plies: 4,
        playout_plies: 0,
        stratified: true,
        seed: DEFAULT_ROLLOUT_SEED ^ 0x55AA,
        threads: 1,
        disable_playout_bearoff: false,
    };

    // 1. All 5 money/DMP modes (including Cubeful & Prob5Jan cube rollouts with 2 branches).
    let money_cases = [
        (
            EngineMode::Prob,
            make_test_model(
                "perspective196",
                196,
                &[32, 32],
                OutputMode::Probability,
                11,
            ),
            None,
            false,
        ),
        (
            EngineMode::Equity,
            make_test_model("perspective196", 196, &[32, 32], OutputMode::Equity, 22),
            None,
            false,
        ),
        (
            EngineMode::Prob5,
            make_test_model("perspective196", 196, &[32, 32], OutputMode::Prob5, 33),
            None,
            false,
        ),
        (
            EngineMode::Cubeful,
            make_test_model(
                "cubeful_perspective196",
                200,
                &[32, 32],
                OutputMode::Equity,
                44,
            ),
            Some(CubeState::centered(true)),
            true,
        ),
        (
            EngineMode::Prob5Jan,
            make_test_model("perspective196", 196, &[32, 32], OutputMode::Prob5, 55),
            Some(CubeState::centered(true)),
            true,
        ),
    ];

    for (mode, model, cube, test_cube_pair) in money_cases {
        let eng = Engine::from_model(model, mode).unwrap();
        let specs = if test_cube_pair {
            let c = cube.unwrap();
            vec![
                MoneyBranchSpec {
                    board,
                    cube: Some(c),
                    cube_mult: 1.0,
                    pre_cube_at_start: false,
                },
                MoneyBranchSpec {
                    board,
                    cube: Some(c.after_take(board.turn)),
                    cube_mult: 2.0,
                    pre_cube_at_start: false,
                },
            ]
        } else {
            vec![MoneyBranchSpec {
                board,
                cube,
                cube_mult: 1.0,
                pre_cube_at_start: true,
            }]
        };
        let caches = eng
            .build_money_opening_caches(&specs, &cfg, &cancel)
            .unwrap();
        let mut guard = RolloutScratchGuard::checkout(eng.model(), 1, false);
        let scratch = &mut guard.scratches[0];

        let n_cands = specs.len();
        let mut mb_out = vec![TrialOutcome::default(); 8 * n_cands];
        eng.play_money_microbatch(
            board.turn,
            &specs,
            &caches,
            0,
            8,
            &cfg,
            &cancel,
            scratch,
            &mut mb_out,
        )
        .unwrap();

        for t in 0..8usize {
            for c_idx in 0..n_cands {
                let exp = eng
                    .play_money_trial(
                        board.turn,
                        &specs[c_idx],
                        &caches[c_idx],
                        t as u32,
                        &cfg,
                        &cancel,
                        scratch,
                    )
                    .unwrap();
                let got = mb_out[t * n_cands + c_idx];
                assert_eq!(
                    got.value.to_bits(),
                    exp.value.to_bits(),
                    "{mode:?} t={t} c={c_idx}"
                );
                assert_eq!(got.raw_value.to_bits(), exp.raw_value.to_bits());
                assert_eq!(got.plies_played, exp.plies_played);
                for j in 0..5 {
                    assert_eq!(got.probs5[j].to_bits(), exp.probs5[j].to_bits());
                }
            }
        }
    }

    // 2. Match play (2-branch cube rollout).
    let p5_model = make_test_model("perspective196", 196, &[32, 32], OutputMode::Prob5, 77);
    let p5_eng = Engine::from_model(p5_model, EngineMode::Prob5Jan).unwrap();
    let ctx = MatchContext::new(5, 3, 1, MatchCubeOwner::Centered, false);
    let mspecs = [
        MatchBranchSpec {
            board,
            ctx,
            pre_cube_at_start: false,
        },
        MatchBranchSpec {
            board,
            ctx: ctx.after_take(),
            pre_cube_at_start: false,
        },
    ];
    let mcaches = p5_eng
        .build_match_opening_caches(&mspecs, &cfg, &cancel)
        .unwrap();
    let mut mguard = RolloutScratchGuard::checkout(p5_eng.model(), 1, false);
    let mscratch = &mut mguard.scratches[0];
    let mut mmb_out = vec![TrialOutcome::default(); 8 * 2];
    p5_eng
        .play_match_microbatch(
            board.turn,
            &mspecs,
            &mcaches,
            0,
            8,
            &cfg,
            &cancel,
            mscratch,
            &mut mmb_out,
        )
        .unwrap();
    for t in 0..8usize {
        for c_idx in 0..2 {
            let exp = p5_eng
                .play_match_trial(
                    board.turn,
                    &mspecs[c_idx],
                    &mcaches[c_idx],
                    t as u32,
                    &cfg,
                    &cancel,
                    mscratch,
                )
                .unwrap();
            let got = mmb_out[t * 2 + c_idx];
            assert_eq!(
                got.value.to_bits(),
                exp.value.to_bits(),
                "match t={t} c={c_idx}"
            );
            assert_eq!(got.raw_value.to_bits(), exp.raw_value.to_bits());
            assert_eq!(got.plies_played, exp.plies_played);
            for j in 0..5 {
                assert_eq!(got.probs5[j].to_bits(), exp.probs5[j].to_bits());
            }
        }
    }
}
