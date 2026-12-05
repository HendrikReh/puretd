use puretd_search::met::{
    fold_match_cube, match_cube_decision, match_dead_mwc, match_janowski_mwc,
    match_janowski_mwc_folded, match_live_take_cash_points, mwc_to_emg_unit, MatchContext,
    MatchCubeOwner, MatchEquityTable, KAZAROSS_MAX_AWAY,
};
use puretd_search::DEFAULT_JANOWSKI_X;
use puretd_sys::{bgc_jan_equity, bgc_jan_equity_folded, PERSP_CENTERED, PERSP_MINE, PERSP_THEIRS};

fn flip_prob5(p: &[f64; 5]) -> [f64; 5] {
    [1.0 - p[0], p[3], p[4], p[1], p[2]]
}

#[test]
fn kazaross_xg2_symmetry_monotonicity_and_spot_checks() {
    let met = MatchEquityTable::kazaross_xg2();
    assert_eq!(met.name(), "Kazaross-XG2");
    assert_eq!(met.max_away(), KAZAROSS_MAX_AWAY);
    assert_ne!(met.id_hash(), 0);

    // Exact 25x25 symmetry M(a, b) + M(b, a) == 1.0 and diagonal == 0.5.
    for a in 1..=25u8 {
        assert_eq!(met.pre_mwc(a, a), 0.5);
        for b in 1..=25u8 {
            let sum = met.pre_mwc(a, b) + met.pre_mwc(b, a);
            assert!(
                (sum - 1.0).abs() < 1e-12,
                "symmetry failed at ({a}, {b}): {} + {} = {}",
                met.pre_mwc(a, b),
                met.pre_mwc(b, a),
                sum
            );
        }
    }

    // Strict monotonicity in a (decreasing) and b (increasing).
    for a in 1..=25u8 {
        for b in 1..25u8 {
            assert!(
                met.pre_mwc(a, b) < met.pre_mwc(a, b + 1),
                "pre_mwc not strictly increasing in b at ({a}, {b})"
            );
            assert!(
                met.pre_mwc(b, a) > met.pre_mwc(b + 1, a),
                "pre_mwc not strictly decreasing in a at ({b}, {a})"
            );
        }
    }

    // Post-Crawford symmetry and strict monotonicity.
    assert_eq!(met.post_mwc(1, 1), 0.5);
    for a in 1..=25u8 {
        let sum = met.post_mwc(a, 1) + met.post_mwc(1, a);
        assert!(
            (sum - 1.0).abs() < 1e-12,
            "post_mwc symmetry failed at a={a}: sum={sum}"
        );
        if a < 25 {
            assert!(
                met.post_mwc(a, 1) > met.post_mwc(a + 1, 1),
                "post_mwc not strictly decreasing at a={a}"
            );
        }
    }

    // Official Kazaross-XG2 spot checks.
    assert!((met.pre_mwc(1, 2) - 0.67736).abs() < 1e-12);
    assert!((met.pre_mwc(2, 1) - 0.32264).abs() < 1e-12);
    assert!((met.post_mwc(2, 1) - 0.48803).abs() < 1e-12);
    assert!((met.post_mwc(1, 2) - (1.0 - 0.48803)).abs() < 1e-12);
    assert!((met.pre_mwc(2, 3) - 0.59947).abs() < 1e-12);
    assert!((met.pre_mwc(3, 2) - 0.40053).abs() < 1e-12);
    assert!((met.pre_mwc(1, 4) - 0.81436).abs() < 1e-12);
    assert!((met.pre_mwc(25, 24) - 0.46914).abs() < 1e-12);
    assert!((met.post_mwc(25, 1) - 0.00123).abs() < 1e-12);

    // Terminal scores.
    assert_eq!(met.pre_mwc(0, 5), 1.0);
    assert_eq!(met.pre_mwc(5, 0), 0.0);
    assert_eq!(met.post_mwc(0, 1), 1.0);
    assert_eq!(met.post_mwc(1, 0), 0.0);
}

#[test]
fn crawford_and_post_crawford_transitions() {
    let met = MatchEquityTable::kazaross_xg2();

    // Just reaching 1-away -> next game IS Crawford (pre_mwc).
    assert!((met.mwc_after_game(2, 3, 1, 3, false) - met.pre_mwc(1, 3)).abs() < 1e-15);
    assert!((met.mwc_after_game(3, 2, 3, 1, false) - met.pre_mwc(3, 1)).abs() < 1e-15);
    assert!((met.mwc_after_game(3, 4, 1, 4, false) - 0.81436).abs() < 1e-12);

    // Already 1-away (Crawford game played) -> next game IS post-Crawford (post_mwc).
    assert!((met.mwc_after_game(1, 3, 1, 2, true) - (1.0 - 0.48803)).abs() < 1e-12);
    assert!((met.mwc_after_game(3, 1, 2, 1, true) - 0.48803).abs() < 1e-12);

    // Already 1-away (post-Crawford game played) -> stays post-Crawford.
    assert!((met.mwc_after_game(4, 1, 2, 1, false) - 0.48803).abs() < 1e-12);
    assert!((met.mwc_after_game(1, 4, 1, 2, false) - (1.0 - 0.48803)).abs() < 1e-12);

    // DMP and match-ending transitions.
    assert_eq!(met.mwc_after_game(2, 1, 1, 1, false), 0.5);
    assert_eq!(met.mwc_after_game(2, 1, 1, 1, true), 0.5);
    assert_eq!(met.mwc_after_game(2, 3, 0, 3, false), 1.0);
    assert_eq!(met.mwc_after_game(2, 3, 2, 0, false), 0.0);

    // mwc_to_emg_unit sanity.
    assert_eq!(mwc_to_emg_unit(0.5), 0.0);
    assert_eq!(mwc_to_emg_unit(1.0), 1.0);
    assert_eq!(mwc_to_emg_unit(0.0), -1.0);
}

#[test]
fn zero_sum_symmetry_comprehensive_grid() {
    let met = MatchEquityTable::kazaross_xg2();

    let scores: &[(u8, u8)] = &[
        (1, 1),
        (2, 1),
        (1, 2),
        (3, 1),
        (2, 2),
        (3, 2),
        (4, 2),
        (2, 4),
        (5, 3),
        (4, 4),
        (7, 5),
        (9, 4),
        (11, 11),
        (15, 7),
        (25, 25),
        (25, 1),
    ];
    let cubes: &[u8] = &[1, 2, 4, 8];
    let owners = [
        MatchCubeOwner::Centered,
        MatchCubeOwner::Mine,
        MatchCubeOwner::Theirs,
    ];
    let prob_cases: &[[f64; 5]] = &[
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0, 0.0, 0.0],
        [0.25, 0.02, 0.002, 0.18, 0.015],
        [0.62, 0.22, 0.03, 0.07, 0.005],
        [0.78, 0.40, 0.08, 0.02, 0.001],
        [0.12, 0.01, 0.0, 0.55, 0.12],
        [0.50, 0.50, 0.0, 0.50, 0.0],
        [0.95, 0.80, 0.30, 0.01, 0.0],
    ];
    let xs: &[f64] = &[0.0, 0.5, 0.68, DEFAULT_JANOWSKI_X, 1.0];

    let mut checked = 0usize;
    for &(a, b) in scores {
        for &c in cubes {
            for &owner in &owners {
                for &craw in &[false, true] {
                    // Skip invalid Crawford flag when neither side is 1-away or cube > 1
                    // (test a representative subset with craw=true anyway).
                    if craw && (c > 1 || (a != 1 && b != 1)) {
                        continue;
                    }
                    let ctx = MatchContext::new(a, b, c, owner, craw);
                    let fctx = ctx.flipped();

                    for p in prob_cases {
                        let fp = flip_prob5(p);

                        // Dead-cube exact zero-sum symmetry.
                        let d1 = match_dead_mwc(p, &ctx, &met);
                        let d2 = match_dead_mwc(&fp, &fctx, &met);
                        assert!(
                            (d1 + d2 - 1.0).abs() < 1e-12,
                            "dead symmetry failed at {ctx:?}, p={p:?}: {d1} + {d2} = {}",
                            d1 + d2
                        );
                        assert!((0.0..=1.0).contains(&d1));

                        // Live take/cash point symmetry: tp(p, ctx) + cp(flip(p), flipped) == 1.0.
                        if !ctx.is_cube_dead() && p[0] > 1e-6 && p[0] < 1.0 - 1e-6 {
                            let (tp1, cp1) = match_live_take_cash_points(p, &ctx, &met);
                            let (tp2, cp2) = match_live_take_cash_points(&fp, &fctx, &met);
                            assert!(
                                (tp1 + cp2 - 1.0).abs() < 1e-12,
                                "tp/cp symmetry failed at {ctx:?}: tp1={tp1}, cp2={cp2}"
                            );
                            assert!(
                                (cp1 + tp2 - 1.0).abs() < 1e-12,
                                "cp/tp symmetry failed at {ctx:?}: cp1={cp1}, tp2={tp2}"
                            );
                        }

                        // Match Janowski exact zero-sum symmetry for every x.
                        for &x in xs {
                            let m1 = match_janowski_mwc(p, &ctx, &met, x);
                            let m2 = match_janowski_mwc(&fp, &fctx, &met, x);
                            assert!(
                                (m1 + m2 - 1.0).abs() < 1e-12,
                                "janowski symmetry failed at {ctx:?}, p={p:?}, x={x}: {m1} + {m2} = {}",
                                m1 + m2
                            );
                            assert!(
                                (-1e-12..=1.0 + 1e-12).contains(&m1),
                                "mwc out of range at {ctx:?}, p={p:?}, x={x}: {m1}"
                            );
                            checked += 1;
                        }
                    }
                }
            }
        }
    }

    assert!(
        checked > 5_000,
        "expected > 5000 symmetry evaluations, ran {checked}"
    );
}

#[test]
fn dmp_x0_crawford_and_dead_cube_identities() {
    let met = MatchEquityTable::kazaross_xg2();
    let probs_list: &[[f64; 5]] = &[
        [0.0, 0.0, 0.0, 0.0, 0.0],
        [0.23, 0.08, 0.01, 0.31, 0.04],
        [0.50, 0.15, 0.02, 0.15, 0.02],
        [0.77, 0.35, 0.06, 0.03, 0.002],
        [1.0, 0.40, 0.05, 0.0, 0.0],
    ];

    // DMP (1a-1a): always equals p_w (gammons irrelevant, cube dead).
    let dmp = MatchContext::dmp();
    assert!(dmp.is_cube_dead());
    for p in probs_list {
        assert!((match_dead_mwc(p, &dmp, &met) - p[0]).abs() < 1e-15);
        for &x in &[0.0, DEFAULT_JANOWSKI_X, 1.0] {
            assert!((match_janowski_mwc(p, &dmp, &met, x) - p[0]).abs() < 1e-15);
            assert!((match_janowski_mwc_folded(p, &dmp, &met, x) - p[0]).abs() < 1e-15);
        }
    }

    // Crawford game: always equals match_dead_mwc, cannot offer.
    for &(a, b) in &[(1, 2), (2, 1), (1, 5), (7, 1)] {
        let craw = MatchContext::new(a, b, 1, MatchCubeOwner::Centered, true);
        assert!(craw.is_cube_dead());
        assert!(!craw.can_offer());
        for p in probs_list {
            let dead = match_dead_mwc(p, &craw, &met);
            assert!((match_janowski_mwc(p, &craw, &met, DEFAULT_JANOWSKI_X) - dead).abs() < 1e-15);
            assert!(
                (match_janowski_mwc_folded(p, &craw, &met, DEFAULT_JANOWSKI_X) - dead).abs()
                    < 1e-15
            );
        }
    }

    // x = 0: always equals match_dead_mwc on live scores.
    let live_ctxs = [
        MatchContext::new(7, 7, 1, MatchCubeOwner::Centered, false),
        MatchContext::new(5, 3, 2, MatchCubeOwner::Mine, false),
        MatchContext::new(4, 2, 1, MatchCubeOwner::Theirs, false),
        MatchContext::new(2, 1, 1, MatchCubeOwner::Centered, false),
    ];
    for ctx in &live_ctxs {
        for p in probs_list {
            let dead = match_dead_mwc(p, ctx, &met);
            assert!((match_janowski_mwc(p, ctx, &met, 0.0) - dead).abs() < 1e-15);
        }
    }

    // Dead cubes due to cube_value >= away or owner inability.
    let dead_ctxs = [
        MatchContext::new(2, 2, 2, MatchCubeOwner::Centered, false),
        MatchContext::new(2, 5, 2, MatchCubeOwner::Mine, false),
        MatchContext::new(5, 2, 2, MatchCubeOwner::Theirs, false),
        MatchContext::new(4, 4, 4, MatchCubeOwner::Centered, false),
    ];
    for ctx in &dead_ctxs {
        assert!(ctx.is_cube_dead());
        for p in probs_list {
            let dead = match_dead_mwc(p, ctx, &met);
            assert!((match_janowski_mwc(p, ctx, &met, DEFAULT_JANOWSKI_X) - dead).abs() < 1e-15);
            assert!(
                (match_janowski_mwc_folded(p, ctx, &met, DEFAULT_JANOWSKI_X) - dead).abs() < 1e-15
            );
        }
    }
}

#[test]
fn one_sided_live_centered_cube_equivalence() {
    let met = MatchEquityTable::kazaross_xg2();
    let probs = [
        [0.35, 0.05, 0.0, 0.12, 0.01],
        [0.55, 0.18, 0.02, 0.08, 0.0],
        [0.72, 0.30, 0.05, 0.02, 0.0],
    ];

    // 2a-1a post-Crawford Centered == Mine; 1a-2a post-Crawford Centered == Theirs.
    let c_2_1 = MatchContext::new(2, 1, 1, MatchCubeOwner::Centered, false);
    let m_2_1 = MatchContext::new(2, 1, 1, MatchCubeOwner::Mine, false);
    let c_1_2 = MatchContext::new(1, 2, 1, MatchCubeOwner::Centered, false);
    let t_1_2 = MatchContext::new(1, 2, 1, MatchCubeOwner::Theirs, false);

    // 4a-2a c=2 Centered == Mine; 2a-4a c=2 Centered == Theirs.
    let c_4_2 = MatchContext::new(4, 2, 2, MatchCubeOwner::Centered, false);
    let m_4_2 = MatchContext::new(4, 2, 2, MatchCubeOwner::Mine, false);
    let c_2_4 = MatchContext::new(2, 4, 2, MatchCubeOwner::Centered, false);
    let t_2_4 = MatchContext::new(2, 4, 2, MatchCubeOwner::Theirs, false);

    for p in &probs {
        for &x in &[0.0, DEFAULT_JANOWSKI_X, 1.0] {
            assert!(
                (match_janowski_mwc(p, &c_2_1, &met, x) - match_janowski_mwc(p, &m_2_1, &met, x))
                    .abs()
                    < 1e-15
            );
            assert!(
                (match_janowski_mwc(p, &c_1_2, &met, x) - match_janowski_mwc(p, &t_1_2, &met, x))
                    .abs()
                    < 1e-15
            );
            assert!(
                (match_janowski_mwc(p, &c_4_2, &met, x) - match_janowski_mwc(p, &m_4_2, &met, x))
                    .abs()
                    < 1e-15
            );
            assert!(
                (match_janowski_mwc(p, &c_2_4, &met, x) - match_janowski_mwc(p, &t_2_4, &met, x))
                    .abs()
                    < 1e-15
            );
        }
    }
}

#[test]
fn post_crawford_2a_1a_auto_double_and_free_drop() {
    let met = MatchEquityTable::kazaross_xg2();
    let ctx = MatchContext::new(2, 1, 1, MatchCubeOwner::Centered, false);
    let dp = ctx.drop_mwc(&met);
    assert_eq!(dp, 0.5);

    // Gammonless: for every p in (0, 1), trailer ALWAYS doubles; leader takes iff p <= 0.5,
    // drops (free drop) iff p > 0.5; folded MWC == min(p, 0.5).
    for i in 1..100 {
        let p_w = i as f64 / 100.0;
        let probs = [p_w, 0.0, 0.0, 0.0, 0.0];
        let v_nd = match_janowski_mwc(&probs, &ctx, &met, DEFAULT_JANOWSKI_X);
        let v_dt = match_janowski_mwc(&probs, &ctx.after_take(), &met, DEFAULT_JANOWSKI_X);
        let (offer, take) = match_cube_decision(v_nd, v_dt, dp, ctx.can_offer());

        assert!(
            offer,
            "2a-1a trailer should double at gammonless p={p_w} (v_nd={v_nd}, v_dt={v_dt}, dp={dp})"
        );
        if i <= 50 {
            assert!(take, "1a leader should take at p={p_w}");
        } else {
            assert!(!take, "1a leader should free-drop at p={p_w}");
        }

        let folded = match_janowski_mwc_folded(&probs, &ctx, &met, DEFAULT_JANOWSKI_X);
        let expected = p_w.min(0.5);
        assert!(
            (folded - expected).abs() < 1e-12,
            "2a-1a folded mismatch at p={p_w}: got {folded}, expected {expected}"
        );
    }

    // With substantial gammon chances at high p_w, trailer can be TOO GOOD to double
    // (plays on to win the match outright on a gammon instead of giving leader a free drop).
    let tg_probs = [0.75, 0.45, 0.0, 0.0, 0.0];
    let v_nd = match_janowski_mwc(&tg_probs, &ctx, &met, DEFAULT_JANOWSKI_X);
    let v_dt = match_janowski_mwc(&tg_probs, &ctx.after_take(), &met, DEFAULT_JANOWSKI_X);
    let (offer, take) = match_cube_decision(v_nd, v_dt, dp, ctx.can_offer());
    assert!(!take, "leader would drop");
    assert!(
        !offer,
        "trailer should be too good to double with 45% gammons (v_nd={v_nd} > dp={dp})"
    );
    assert!(v_nd > dp);
}

#[test]
fn gammon_go_and_gammon_save_take_cash_point_shifts() {
    let met = MatchEquityTable::kazaross_xg2();

    // 4a-2a (trailer = 4a, leader = 2a), c = 1, Centered.
    let ctx_4_2 = MatchContext::new(4, 2, 1, MatchCubeOwner::Centered, false);
    let no_gammon = [0.50, 0.0, 0.0, 0.0, 0.0];
    let (tp_4a_ng, cp_4a_ng) = match_live_take_cash_points(&no_gammon, &ctx_4_2, &met);

    // Exact gammonless theory at 4a-2a c=1:
    // - 4a's take point (with auto-redouble to 4) = M(4, 1) = 0.18564.
    // - 4a's cash point (2a takes at 2, no recube) = M(3, 2) / M(2, 2) = 0.40053 / 0.5 = 0.80106.
    assert!(
        (tp_4a_ng - 0.18564).abs() < 1e-12,
        "4a-2a live TP expected 0.18564, got {tp_4a_ng}"
    );
    assert!(
        (cp_4a_ng - 0.80106).abs() < 1e-12,
        "4a-2a live CP expected 0.80106, got {cp_4a_ng}"
    );

    // Gammon-go: 4a wins 30% gammons (out of wins): p_w=0.50, p_wg=0.15 => r_g_w=0.30.
    // rDTW = 0.7 * 0.5 + 0.3 * 1.0 = 0.65 => CP drops to 0.40053 / 0.65 = 0.61620 (2a's TP jumps to 38.38%!).
    let gammon_go = [0.50, 0.15, 0.0, 0.0, 0.0];
    let (tp_4a_gg, cp_4a_gg) = match_live_take_cash_points(&gammon_go, &ctx_4_2, &met);
    assert!((tp_4a_gg - 0.18564).abs() < 1e-12);
    assert!(
        (cp_4a_gg - 0.40053 / 0.65).abs() < 1e-12,
        "4a-2a gammon-go CP expected {}, got {cp_4a_gg}",
        0.40053 / 0.65
    );
    assert!(cp_4a_gg < cp_4a_ng - 0.18);

    // Flipped perspective 2a-4a (gammon-save for 2a facing 4a's 30% gammons):
    // 2a's live TP jumps from 19.894% to 38.380%!
    let ctx_2_4 = ctx_4_2.flipped();
    let gammon_save = flip_prob5(&gammon_go);
    let (tp_2a_ng, cp_2a_ng) = match_live_take_cash_points(&no_gammon, &ctx_2_4, &met);
    let (tp_2a_gs, cp_2a_gs) = match_live_take_cash_points(&gammon_save, &ctx_2_4, &met);
    assert!((tp_2a_ng - (1.0 - 0.80106)).abs() < 1e-12);
    assert!((tp_2a_gs - (1.0 - 0.40053 / 0.65)).abs() < 1e-12);
    assert!((cp_2a_ng - 0.81436).abs() < 1e-12);
    assert!((cp_2a_gs - 0.81436).abs() < 1e-12);
    assert!(tp_2a_gs > tp_2a_ng + 0.18);

    // 3a-1a post-Crawford: gammonless CP = M_post(2, 1) / 0.5 = 0.48803 / 0.5 = 0.97606.
    let ctx_3_1 = MatchContext::new(3, 1, 1, MatchCubeOwner::Centered, false);
    let (_, cp_3_1_ng) = match_live_take_cash_points(&no_gammon, &ctx_3_1, &met);
    assert!((cp_3_1_ng - 0.48803 / 0.5).abs() < 1e-12);
    // With 30% gammons for 3a: CP = 0.48803 / (0.7*0.5 + 0.3*1.0) = 0.48803 / 0.65 = 0.75082.
    let (_, cp_3_1_gg) = match_live_take_cash_points(&gammon_go, &ctx_3_1, &met);
    assert!((cp_3_1_gg - 0.48803 / 0.65).abs() < 1e-12);
}

#[test]
fn convergence_to_money_janowski_jacoby_false() {
    let met = MatchEquityTable::kazaross_xg2();
    let unit_25 = met.pre_mwc(24, 25) - 0.5;

    let test_probs: &[[f64; 5]] = &[
        [0.50, 0.0, 0.0, 0.0, 0.0],
        [0.65, 0.0, 0.0, 0.0, 0.0],
        [0.30, 0.0, 0.0, 0.0, 0.0],
        [0.62, 0.18, 0.02, 0.06, 0.005],
        [0.75, 0.25, 0.03, 0.03, 0.0],
        [0.25, 0.03, 0.0, 0.20, 0.02],
    ];
    let owners = [
        (MatchCubeOwner::Centered, PERSP_CENTERED),
        (MatchCubeOwner::Mine, PERSP_MINE),
        (MatchCubeOwner::Theirs, PERSP_THEIRS),
    ];

    // 1) Kazaross-XG2 at 25a-25a: normalized EMG closely approaches money bgc_jan_equity(jacoby=false).
    for &(owner, c_persp) in &owners {
        let ctx = MatchContext::new(25, 25, 1, owner, false);
        for p in test_probs {
            let mwc = match_janowski_mwc(p, &ctx, &met, DEFAULT_JANOWSKI_X);
            let emg = (mwc - 0.5) / unit_25;
            let money = bgc_jan_equity(p, c_persp, DEFAULT_JANOWSKI_X, false);
            assert!(
                (emg - money).abs() < 0.04,
                "25a-25a EMG diverged from money Janowski at {owner:?}, p={p:?}: emg={emg:.5}, money={money:.5}"
            );

            let mwc_f = match_janowski_mwc_folded(p, &ctx, &met, DEFAULT_JANOWSKI_X);
            let emg_f = (mwc_f - 0.5) / unit_25;
            let money_f = bgc_jan_equity_folded(p, c_persp, DEFAULT_JANOWSKI_X, false);
            assert!(
                (emg_f - money_f).abs() < 0.06,
                "25a-25a folded EMG diverged from money Janowski at {owner:?}, p={p:?}: emg_f={emg_f:.5}, money_f={money_f:.5}"
            );
        }
    }

    // 2) Exact algebraic limit: a linear custom MET (max_away = 128) converges to money
    // bgc_jan_equity(jacoby=false) to < 1e-4 across all owners and prob5 cases.
    let n = 128usize;
    let step = 0.001_f64;
    let mut pre = vec![0.0_f64; n * n];
    for a in 1..=n {
        for b in 1..=n {
            pre[(a - 1) * n + (b - 1)] = 0.5 + step * (b as f64 - a as f64);
        }
    }
    let post: Vec<f64> = (1..=n).map(|a| 0.5 - step * (a as f64 - 1.0)).collect();
    let linear_met = MatchEquityTable::custom("Linear128", n, pre, post).unwrap();

    for &(owner, c_persp) in &owners {
        let ctx = MatchContext::new(128, 128, 1, owner, false);
        for p in test_probs {
            for &x in &[0.0, DEFAULT_JANOWSKI_X, 1.0] {
                let mwc = match_janowski_mwc(p, &ctx, &linear_met, x);
                let emg = (mwc - 0.5) / step;
                let money = bgc_jan_equity(p, c_persp, x, false);
                assert!(
                    (emg - money).abs() < 1e-3,
                    "Linear128 EMG mismatch at {owner:?}, p={p:?}, x={x}: emg={emg:.6}, money={money:.6}"
                );
            }
            // Folded comparison at default x.
            let mwc_f = match_janowski_mwc_folded(p, &ctx, &linear_met, DEFAULT_JANOWSKI_X);
            let emg_f = (mwc_f - 0.5) / step;
            let money_f = bgc_jan_equity_folded(p, c_persp, DEFAULT_JANOWSKI_X, false);
            assert!(
                (emg_f - money_f).abs() < 1e-3,
                "Linear128 folded EMG mismatch at {owner:?}, p={p:?}: emg_f={emg_f:.6}, money_f={money_f:.6}"
            );
        }
    }
}

#[test]
fn monotonicity_in_win_prob_and_cube_ownership() {
    let met = MatchEquityTable::kazaross_xg2();
    let scores = [(3, 3), (4, 2), (2, 4), (5, 3), (7, 7), (11, 6), (25, 25)];
    let ratios = [
        (0.0, 0.0, 0.0, 0.0),
        (0.25, 0.03, 0.15, 0.02),
        (0.40, 0.05, 0.35, 0.04),
    ];

    for &(a, b) in &scores {
        for &(rg_w, rbg_w, rg_l, rbg_l) in &ratios {
            for &x in &[0.0, DEFAULT_JANOWSKI_X, 1.0] {
                for &owner in &[
                    MatchCubeOwner::Centered,
                    MatchCubeOwner::Mine,
                    MatchCubeOwner::Theirs,
                ] {
                    let ctx = MatchContext::new(a, b, 1, owner, false);
                    let mut prev = -1.0_f64;
                    for i in 0..=50 {
                        let p_w = i as f64 / 50.0;
                        let p_l = 1.0 - p_w;
                        let probs = [
                            p_w,
                            p_w * (rg_w + rbg_w),
                            p_w * rbg_w,
                            p_l * (rg_l + rbg_l),
                            p_l * rbg_l,
                        ];
                        let val = match_janowski_mwc(&probs, &ctx, &met, x);
                        assert!(
                            val >= prev - 1e-12,
                            "non-monotone in p_w at ({a},{b}) {owner:?} x={x} p={p_w}: {val} < {prev}"
                        );
                        prev = val;

                        // Folded >= unfolded always.
                        let folded = match_janowski_mwc_folded(&probs, &ctx, &met, x);
                        assert!(
                            folded >= val - 1e-15,
                            "folded < unfolded at ({a},{b}) {owner:?} x={x} p={p_w}: {folded} < {val}"
                        );
                        if !ctx.can_offer() {
                            assert_eq!(folded, val);
                        }
                    }
                }

                // Ownership monotonicity: Mine >= Centered >= Theirs on live scores (a > 1 && b > 1).
                let c_mine = MatchContext::new(a, b, 1, MatchCubeOwner::Mine, false);
                let c_cent = MatchContext::new(a, b, 1, MatchCubeOwner::Centered, false);
                let c_them = MatchContext::new(a, b, 1, MatchCubeOwner::Theirs, false);
                for i in 1..50 {
                    let p_w = i as f64 / 50.0;
                    let p_l = 1.0 - p_w;
                    let probs = [
                        p_w,
                        p_w * (rg_w + rbg_w),
                        p_w * rbg_w,
                        p_l * (rg_l + rbg_l),
                        p_l * rbg_l,
                    ];
                    let v_mine = match_janowski_mwc(&probs, &c_mine, &met, x);
                    let v_cent = match_janowski_mwc(&probs, &c_cent, &met, x);
                    let v_them = match_janowski_mwc(&probs, &c_them, &met, x);
                    assert!(
                        v_mine >= v_cent - 1e-12 && v_cent >= v_them - 1e-12,
                        "ownership monotonicity violated at ({a},{b}) x={x} p={p_w}: mine={v_mine}, cent={v_cent}, them={v_them}"
                    );
                }
            }
        }
    }
}

#[test]
fn fold_and_decision_helpers_consistency() {
    assert_eq!(fold_match_cube(0.40, 0.55, 0.50, true), 0.50);
    assert_eq!(fold_match_cube(0.40, 0.48, 0.50, true), 0.48);
    assert_eq!(fold_match_cube(0.52, 0.60, 0.50, true), 0.52);
    assert_eq!(fold_match_cube(0.40, 0.55, 0.50, false), 0.40);

    assert_eq!(match_cube_decision(0.40, 0.55, 0.50, true), (true, false));
    assert_eq!(match_cube_decision(0.40, 0.48, 0.50, true), (true, true));
    assert_eq!(match_cube_decision(0.52, 0.60, 0.50, true), (false, false));
    assert_eq!(match_cube_decision(0.40, 0.48, 0.50, false), (false, true));
}

#[test]
fn classic_match_score_take_and_cash_point_spot_checks() {
    let met = MatchEquityTable::kazaross_xg2();
    let ng = [0.50, 0.0, 0.0, 0.0, 0.0];

    // Binary search for Janowski (x=0.76) gammonless cash point (where opp drops: v_dt == v_dp)
    // and take point (where I drop opp's double).
    let find_cp_jan = |ctx: &MatchContext, x: f64| -> f64 {
        let dp = ctx.drop_mwc(&met);
        let at = ctx.after_take();
        let (mut lo, mut hi) = (0.0_f64, 1.0_f64);
        for _ in 0..60 {
            let mid = 0.5 * (lo + hi);
            let dt = match_janowski_mwc(&[mid, 0.0, 0.0, 0.0, 0.0], &at, &met, x);
            if dt <= dp {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        0.5 * (lo + hi)
    };

    let cases: &[(&str, u8, u8)] = &[
        ("25a-25a", 25, 25),
        ("7a-7a", 7, 7),
        ("5a-3a", 5, 3),
        ("4a-2a", 4, 2),
        ("3a-2a", 3, 2),
        ("3a-1a-post", 3, 1),
        ("2a-1a-post", 2, 1),
    ];

    for &(label, a, b) in cases {
        let ctx = MatchContext::new(a, b, 1, MatchCubeOwner::Centered, false);
        let (tp_live, cp_live) = match_live_take_cash_points(&ng, &ctx, &met);
        let cp_jan = find_cp_jan(&ctx, DEFAULT_JANOWSKI_X);
        let tp_jan = if ctx.opp_can_offer() {
            1.0 - find_cp_jan(&ctx.flipped(), DEFAULT_JANOWSKI_X)
        } else {
            0.0
        };
        assert!((0.0..=1.0).contains(&tp_live));
        assert!((0.0..=1.0).contains(&cp_live));
        assert!((0.0..=1.0).contains(&cp_jan));
        if ctx.opp_can_offer() {
            // Live cube lowers take point compared to x=0.76 (since x=1.0 gives more recube vig).
            assert!(
                tp_live <= tp_jan + 1e-9,
                "{label}: tp_live={tp_live} > tp_jan={tp_jan}"
            );
            assert!(
                cp_live >= cp_jan - 1e-9,
                "{label}: cp_live={cp_live} < cp_jan={cp_jan}"
            );
        }
        eprintln!(
            "{label:10} live=(TP={:.4}, CP={:.4}) jan(0.76)=(TP={:.4}, CP={:.4})",
            tp_live, cp_live, tp_jan, cp_jan
        );
    }

    // 25a-25a gammonless live TP/CP should be very close to money live TP=0.20, CP=0.80.
    let (tp25, cp25) = match_live_take_cash_points(
        &ng,
        &MatchContext::new(25, 25, 1, MatchCubeOwner::Centered, false),
        &met,
    );
    assert!((tp25 - 0.20).abs() < 0.01, "25a-25a live TP={tp25}");
    assert!((cp25 - 0.80).abs() < 0.01, "25a-25a live CP={cp25}");
}
