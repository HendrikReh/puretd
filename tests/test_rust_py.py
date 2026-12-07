"""Tests for puretd-py (`puretd_rs`), play_models.py --rust-api, and variance.py --backend rust.

Guarded with `pytest.importorskip("puretd_rs")` so Linux x86_64 / non-Rust test runs
(`pytest -q tests/`) continue passing unchanged when `puretd_rs` is not installed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

puretd_rs = pytest.importorskip("puretd_rs")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backgammon_engine import BoardState, get_legal_plays
from modes import CubeOwner, MatchState
from puretd_rs import RustAgent, RustEngine, play_batch_vr

CUBEFUL_PT = ROOT / "best_models/cubeful_money_512_512_256_256.pt"
CUBEFUL_3L_PT = ROOT / "best_models/cubeful_money_512_512_256.pt"
PROB5_PT = ROOT / "best_models/cubeless_prob5_512_512_256_256.pt"
EQUITY_PT = ROOT / "best_models/cubeless_money_512_512_256_256.pt"
DMP_PT = ROOT / "best_models/dmp_512_512_256_256.pt"
LOCAL_BO = ROOT / "local-exports/bg_bearoff_c.bin"

DICE_WEIGHTS = np.array(
    [1 if a == b else 2 for a in range(1, 7) for b in range(a, 7)],
    dtype=np.float64,
) / 36.0


def _have_bearoff() -> bool:
    return LOCAL_BO.is_file()


def _have_c_ref() -> bool:
    return (ROOT / "c_api/libpuretd_ref.so").is_file()


# ── 1. Lifecycle, .pt auto-export, properties ────────────────────────────────


def test_open_pt_and_close():
    with RustAgent(CUBEFUL_PT, plies=0, threads=1, cache_mb=4) as ag:
        assert ag.kind == "cubeful"
        assert ag.output_mode == "equity"
        assert ag.is_cubeful is True
        assert ag.plies == 0
        assert "puretd-search/" in ag.describe
        st = BoardState.initial()
        ms = MatchState()
        v = ag.evaluate(st, ms)
        assert math.isfinite(v)
    assert ag.engine.is_closed
    with pytest.raises(RuntimeError, match="closed"):
        ag.evaluate(BoardState.initial(), MatchState())


def test_all_model_kinds_basic_eval():
    st = BoardState.initial()
    for path, want_kind, want_out, want_cf in (
        (DMP_PT, "prob", "probability", False),
        (EQUITY_PT, "equity", "equity", False),
        (PROB5_PT, "prob5", "prob5", False),
        (CUBEFUL_PT, "cubeful", "equity", True),
    ):
        with RustAgent(path, plies=0, threads=1, cache_mb=0) as ag:
            assert ag.kind == want_kind
            assert ag.output_mode == want_out
            assert ag.is_cubeful is want_cf
            v = ag.evaluate(st, MatchState() if want_cf else None)
            assert math.isfinite(v)
            plays = get_legal_plays(st, (3, 1))
            chosen = ag.choose_checker_action(st, (3, 1), plays)
            assert chosen is not None
            play, ns = chosen
            assert isinstance(ns, BoardState)
            assert ns == ag.choose_next_state(st, (3, 1))
            assert any(p == play and s == ns for p, s in plays)
            if want_kind == "prob5":
                probs, eq = ag.value_prob5(st)
                assert probs.shape == (5,)
                assert math.isfinite(eq)


def test_forced_pass_returns_none():
    # White has a checker on the bar; Black holds a full 6-prime on points 19..24 (indices 18..23).
    pts = [0] * 24
    for i in range(18, 24):
        pts[i] = -2
    pts[0] = 14
    pts[12] = -3
    st = BoardState(pts, [1, 0], [0, 0], 0)
    with RustAgent(CUBEFUL_PT, plies=0, threads=1, cache_mb=0) as ag:
        assert ag.choose_checker_action(st, (3, 1), []) is None
        assert ag.choose_next_state(st, (3, 1)) is None
        assert ag.choose_checker_action_cubeful(st, (3, 1), MatchState()) is None


# ── 2. C API (ref) parity for 0/1-ply and dice_values ────────────────────────


@pytest.mark.skipif(not _have_c_ref(), reason="c_api/libpuretd_ref.so not built")
@pytest.mark.parametrize("path,is_cf", [(CUBEFUL_PT, True), (PROB5_PT, False), (EQUITY_PT, False)])
def test_parity_with_c_api_ref_and_dice_values(path, is_cf):
    from c_api.puretd_py import CAgent, Engine as CEngine

    bin_path = puretd_rs.export_bgnv_cached(path)
    st = BoardState.initial()
    ms = MatchState() if is_cf else None

    c_eng = CEngine(bin_path, backend="ref")
    c_ag = CAgent(bin_path, plies=1, backend="ref", engine=c_eng)
    try:
        with RustAgent(bin_path, plies=1, threads=1, cache_mb=4) as r_ag:
            # 0-ply value
            v0_r = r_ag.evaluate(st, ms)
            v0_c = c_ag.evaluate(st, ms)
            assert abs(v0_r - v0_c) < 1e-5

            # 1-ply value
            v1_r = r_ag.value_oneply_checker_cubeful(st, ms) if is_cf else r_ag.value_oneply_checker(st)
            v1_c = c_ag.value_oneply_checker_cubeful(st, ms) if is_cf else c_ag.value_oneply_checker(st)
            assert abs(v1_r - v1_c) < 1e-4

            # dice_values parity + exact zero-mean centering identity
            dv_r = r_ag.dice_values(st, ms)
            dv_c = c_eng.dice_values(st, ms)
            assert dv_r.shape == (21,)
            assert np.max(np.abs(dv_r - dv_c)) < 1e-5
            assert abs(float(DICE_WEIGHTS @ dv_r) - v1_r) < 1e-12

            # 1-ply checker choice
            if is_cf:
                ns_r, val_r = r_ag.choose_checker_action_cubeful(st, (3, 1), ms)
                ns_c, val_c = c_ag.choose_checker_action_cubeful(st, (3, 1), ms)
                assert ns_r == ns_c
                assert abs(val_r - val_c) < 1e-4
                offer_r = r_ag.offer_double(st, ms)
                offer_c = c_ag.offer_double(st, ms)
                assert offer_r.should_double == offer_c.should_double
                resp_r = r_ag.respond_to_double(st, ms, hint=offer_r)
                resp_c = c_ag.respond_to_double(st, ms, hint=offer_c)
                assert resp_r == resp_c
            else:
                ns_r = r_ag.choose_next_state(st, (3, 1))
                ns_c = c_ag.choose_next_state(st, (3, 1))
                assert ns_r == ns_c
    finally:
        c_eng.close()


# ── 3. 2-ply streaming analysis, callbacks & cancellation ────────────────────


@pytest.mark.slow
def test_twoply_streaming_and_callback_cancel():
    st = BoardState.initial()
    ms = MatchState()
    seen_depths = []
    with RustAgent(CUBEFUL_PT, plies=2, preset="play-2ply", threads=2, cache_mb=8) as ag:
        moves = ag.analyze_moves(
            st, (3, 1), ms, preset="analysis-2ply",
            on_depth=lambda u: seen_depths.append(u["depth"]),
        )
        assert seen_depths == [1, 2]
        assert len(moves) > 0
        assert isinstance(moves[0]["state"], BoardState)
        assert math.isfinite(moves[0]["score"])

        # Cube streaming
        cube_depths = []
        cev = ag.analyze_cube(
            st, ms, preset="analysis-2ply",
            on_depth=lambda u: cube_depths.append(u["depth"]),
        )
        assert cube_depths == [1, 2]
        assert cev["decision"] in ("no_double", "double_take", "double_pass", "too_good", "cannot_double")

        # Raising in on_depth cancels before depth 2 and propagates the exception.
        class _StopNow(RuntimeError):
            pass

        def _abort(upd):
            raise _StopNow(f"stopped at depth {upd['depth']}")

        with pytest.raises(_StopNow, match="stopped at depth 1"):
            ag.analyze_moves(st, (3, 1), ms, preset="analysis-2ply", on_depth=_abort)


def test_three_ply_money_cube_preset_clamps_leaves():
    # Both sides have borne off checkers. This board produces out-of-bounds network
    # leaves in the production cubeful model, affecting the searched double/take equity.
    points = [0] * 24
    points[13], points[6], points[10], points[17] = 2, 1, -2, -1
    board = BoardState(points, [0, 0], [12, 12], 0)
    cube = MatchState()
    preset = "analysis-3ply-cube"
    with RustAgent(CUBEFUL_PT, threads=2) as default:
        depths = []
        named = default.analyze_cube(board, cube, preset=preset, on_depth=lambda u: depths.append(u["depth"]))
    assert depths == [1, 2, 3]
    assert named["plies"] == 3
    with RustAgent(CUBEFUL_PT, preset=preset, threads=2) as configured:
        assert configured.analyze_cube(board, cube, plies=3) == named
    with RustAgent(CUBEFUL_PT, preset=preset, clamp_cubeful_leaves=False, threads=2) as raw:
        assert raw.analyze_cube(board, cube, plies=3)["v_double_take"] != named["v_double_take"]
        assert raw.analyze_cube(board, cube, preset=preset) == named


# ── 4. Match play (prob5 + MET + Janowski) ───────────────────────────────────


def test_match_play_checker_and_cube():
    st = BoardState.initial()
    ctx = dict(my_away=5, opp_away=3, cube_value=1, cube_owner="centered", crawford=False)
    with RustAgent(PROB5_PT, plies=1, bearoff=_have_bearoff(), threads=2, cache_mb=4) as ag:
        moves = ag.analyze_match_moves(st, (3, 1), ctx, plies=1)
        assert len(moves) > 0
        assert 0.0 <= moves[0]["mwc"] <= 1.0
        assert abs(moves[0]["equity"] - (2.0 * moves[0]["mwc"] - 1.0)) < 1e-12
        cube = ag.analyze_match_cube(st, ctx, plies=1)
        assert 0.0 <= cube["v_nd_mwc"] <= 1.0
        assert cube["offer_double"] is False  # opening position at 5a-3a is never a double

        # Crawford disables doubling.
        craw = dict(my_away=1, opp_away=3, cube_value=1, cube_owner="centered", crawford=True)
        cube_craw = ag.analyze_match_cube(st, craw, plies=0)
        assert cube_craw["offer_double"] is False


# ── 5. Truncated cubeful VR rollouts + determinism + callback cancel ─────────


@pytest.mark.slow
def test_rollout_moves_determinism_and_cancel():
    st = BoardState.initial()
    ms = MatchState()
    with RustAgent(CUBEFUL_PT, plies=0, threads=2, cache_mb=4) as ag:
        prog_trials = []
        r1 = ag.rollout_moves(
            st, (3, 1), ms,
            top_k=2, screen_plies=0, preset="fast",
            trials=36, batch_size=18, seed=12345, threads=1,
            on_progress=lambda p: prog_trials.append(p["completed_trials"]),
        )
        r4 = ag.rollout_moves(
            st, (3, 1), ms,
            top_k=2, screen_plies=0, preset="fast",
            trials=36, batch_size=18, seed=12345, threads=4,
        )
        assert prog_trials == [18, 36]
        assert r1["completed_trials"] == 36
        assert r1["cancelled"] is False
        assert len(r1["candidates"]) == 2
        # Bit-exact 1-thread == 4-thread determinism
        for c1, c4 in zip(r1["candidates"], r4["candidates"]):
            assert c1["index"] == c4["index"]
            assert c1["stats"]["mean"] == c4["stats"]["mean"]
            assert c1["stats"]["std_err"] == c4["stats"]["std_err"]

        # Cube rollout
        rc = ag.rollout_cube(
            st, ms, preset="fast", trials=36, batch_size=36, seed=99, threads=2,
        )
        assert rc["completed_trials"] == 36
        assert math.isfinite(rc["no_double"]["mean"])

        # Callback error stops after first batch
        class _StopRollout(RuntimeError):
            pass

        def _stop(_p):
            raise _StopRollout("stop")

        with pytest.raises(_StopRollout):
            ag.rollout_moves(
                st, (3, 1), ms,
                top_k=2, screen_plies=0, preset="fast",
                trials=72, batch_size=18, seed=12345, threads=2,
                on_progress=_stop,
            )


# ── 6. play_models.py --rust-api & .npz pooling identity ─────────────────────


def test_play_models_rust_api_and_pooling(tmp_path):
    import shutil
    import play_models as PM

    hh_pool = tmp_path / "hh_pool"
    hh_other = tmp_path / "hh_other"
    hh_mixed = tmp_path / "hh_mixed"
    hh_mixed.mkdir()

    PM.run_head_to_head(
        str(CUBEFUL_PT), str(CUBEFUL_3L_PT),
        num_games=4, workers=2, game_mode="cubeful-money",
        paired_dice=True, rust_api=True, plies1=0, plies2=0,
        rust_threads=1, rust_cache_mb=4, save=str(hh_pool), do_print=False,
    )
    PM.run_head_to_head(
        str(CUBEFUL_PT), str(CUBEFUL_3L_PT),
        num_games=4, workers=2, game_mode="cubeful-money",
        paired_dice=True, rust_api=True, plies1=0, plies2=0,
        rust_threads=1, rust_cache_mb=4, save=str(hh_pool), do_print=False,
    )
    PM.run_head_to_head(
        str(CUBEFUL_PT), str(CUBEFUL_3L_PT),
        num_games=4, workers=1, game_mode="cubeful-money",
        paired_dice=True, rust_api=True, plies1=1, plies2=0,
        rust_threads=1, rust_cache_mb=4, save=str(hh_other), do_print=False,
    )

    f_pool = sorted(hh_pool.glob("*.npz"))
    assert len(f_pool) == 2
    f_other = next(hh_other.glob("*.npz"))

    with np.load(f_pool[0]) as d:
        assert str(d["rust_api"]) == "1"
        assert "puretd-search/" in str(d["rust_describe"])

    pooled = PM.combine_head_to_head(str(hh_pool), do_print=False)
    assert pooled["total_games"] == 8

    shutil.copy(f_pool[0], hh_mixed / f_pool[0].name)
    shutil.copy(f_other, hh_mixed / f_other.name)
    with pytest.raises(ValueError):
        PM.combine_head_to_head(str(hh_mixed), do_print=False)

    # Also verify play_models.py CLI --rust-api end-to-end
    hh_cli = tmp_path / "hh_cli"
    r = subprocess.run(
        [
            sys.executable, str(ROOT / "play_models.py"),
            "--rust-api", "--game-mode", "cubeless-money",
            "--model1", str(PROB5_PT), "--plies1", "1",
            "--model2", str(PROB5_PT), "--plies2", "0",
            "--games", "2", "--workers", "1", "--paired-dice",
            "--rust-threads", "1", "--rust-cache-mb", "4",
            "--save-hh", str(hh_cli),
        ],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    assert len(list(hh_cli.glob("*.npz"))) == 1


# ── 7. variance.py --backend rust (dual-pass, single-pass, Janowski+CUBEFUL) ─


def test_variance_rust_dual_pass_and_single_pass(tmp_path):
    var_script = ROOT / "experiments/head_to_head/variance.py"

    # Dual-pass sanity check (verifies correction leaves play/dice/trace bit-identical)
    out_dual = tmp_path / "dual.npz"
    r = subprocess.run(
        [
            sys.executable, str(var_script),
            "--backend", "rust",
            "--game-mode", "cubeful-money",
            "--side1", str(CUBEFUL_PT),
            "--side2", str(CUBEFUL_3L_PT),
            "--reference", str(CUBEFUL_PT),
            "--pairs", "4", "--workers", "2", "--chunk-pairs", "2",
            "--rust-threads", "1", "--rust-cache-mb", "4",
            "--out", str(out_dual),
        ],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    meta_dual = json.loads(out_dual.with_suffix(".json").read_text())
    assert meta_dual["summary"]["single_pass"] is False
    assert meta_dual["summary"]["pairs"] == 4
    assert meta_dual["summary"]["runtime_factor"] > 0

    # Single-pass 2-ply vs 1-ply (plus --summarize pooling)
    out_sp1 = tmp_path / "sp1.npz"
    out_sp2 = tmp_path / "sp2.npz"
    for p_start, out_p in ((0, out_sp1), (2, out_sp2)):
        r = subprocess.run(
            [
                sys.executable, str(var_script),
                "--backend", "rust", "--single-pass",
                "--game-mode", "cubeless-money",
                "--side1", str(PROB5_PT), "--plies1", "1",
                "--side2", str(PROB5_PT), "--plies2", "0",
                "--reference", str(PROB5_PT),
                "--pairs", "2", "--pair-start", str(p_start),
                "--workers", "1", "--chunk-pairs", "2",
                "--rust-threads", "1", "--rust-cache-mb", "4",
                "--out", str(out_p),
            ],
            capture_output=True, text=True, check=False,
        )
        assert r.returncode == 0, r.stderr + r.stdout

    r_sum = subprocess.run(
        [sys.executable, str(var_script), "--summarize", str(out_sp1), str(out_sp2)],
        capture_output=True, text=True, check=False,
    )
    assert r_sum.returncode == 0, r_sum.stderr + r_sum.stdout
    pooled = json.loads(r_sum.stdout)
    assert pooled["pairs"] == 4
    assert pooled["single_pass"] is True
    assert pooled["runtime_factor"] is None


@pytest.mark.skipif(not _have_bearoff(), reason="local-exports/bg_bearoff_c.bin not built")
def test_variance_rust_janowski_with_cubeful_reference(tmp_path):
    """PLAN.md: variance.py permits a CUBEFUL luck reference for Janowski matches."""
    var_script = ROOT / "experiments/head_to_head/variance.py"
    out_jan = tmp_path / "jan.npz"
    r = subprocess.run(
        [
            sys.executable, str(var_script),
            "--backend", "rust", "--single-pass",
            "--game-mode", "cubeful-money",
            "--side1", f"janowski:{PROB5_PT}", "--plies1", "0",
            "--side2", f"janowski:{PROB5_PT}", "--plies2", "0",
            "--reference", str(CUBEFUL_PT),
            "--pairs", "2", "--workers", "1", "--chunk-pairs", "2",
            "--rust-threads", "1", "--rust-cache-mb", "4",
            "--out", str(out_jan),
        ],
        capture_output=True, text=True, check=False,
    )
    assert r.returncode == 0, r.stderr + r.stdout
    info = json.loads(out_jan.with_suffix(".json").read_text())
    assert info["summary"]["pairs"] == 2
    assert info["summary"]["single_pass"] is True
    assert info["metadata"]["janowski_opts"] is not None


# ── 8. Batched 0-ply evaluation (`evaluate_batch`) & native Rust `play_batch_vr` ──


@pytest.mark.parametrize(
    "path,is_cf",
    [(DMP_PT, False), (EQUITY_PT, False), (PROB5_PT, False), (CUBEFUL_PT, True)],
)
def test_evaluate_batch_matches_single_0ulp(path, is_cf):
    # Collect a diverse sequence of boards (both turns + a terminal board).
    boards = [BoardState.initial()]
    cur = BoardState.initial()
    for d in ((3, 1), (6, 5), (4, 2), (5, 3), (6, 1), (2, 2)):
        plays = get_legal_plays(cur, d)
        if plays:
            cur = plays[0][1]
            boards.append(cur)
    term = BoardState([0] * 24, [0, 0], [15, 0], 1)
    term.points[6] = -15
    boards.append(term)

    with RustAgent(path, plies=0, threads=1, cache_mb=0) as ag:
        # Empty batch returns empty float32 array.
        empty = ag.evaluate_batch([])
        assert empty.dtype == np.float32
        assert empty.shape == (0,)

        ms = MatchState(cube_owner=CubeOwner.WHITE, cube_value=2, jacoby=True) if is_cf else None
        batch = ag.evaluate_batch(boards, match_state=ms, is_cube_action=is_cf)
        assert batch.dtype == np.float32
        assert batch.shape == (len(boards),)
        singles = np.asarray(
            [ag.evaluate(b, match_state=ms, is_cube_action=is_cf) for b in boards],
            dtype=np.float32,
        )
        assert np.array_equal(batch, singles)


def test_play_batch_vr_matches_python_observed_game_and_multithread_0ulp():
    import random
    from experiments.head_to_head.variance import pair_seed
    from experiments.head_to_head.variance_external import observed_game

    seeds = [pair_seed(20261024, pid) for pid in range(4)]

    # 1. Cubeless Prob5: 0-ply parity against Python observed_game + 1t == 4t 0-ULP determinism.
    with (
        RustAgent(PROB5_PT, plies=0, threads=1, cache_mb=0) as a1,
        RustAgent(PROB5_PT, plies=0, threads=1, cache_mb=0) as a2,
        RustAgent(PROB5_PT, plies=0, threads=1, cache_mb=0) as ref,
    ):
        d1 = play_batch_vr(a1, a2, ref, seeds, cubeful=False, single_pass=True, threads=1)
        d4 = play_batch_vr(a1, a2, ref, seeds, cubeful=False, single_pass=True, threads=4)
        d_dual = play_batch_vr(a1, a2, ref, seeds, cubeful=False, single_pass=False, threads=2)

        for k in ("raw", "luck", "turns", "corrected", "cube_value", "ended_by_drop"):
            assert d1[k].shape == (len(seeds), 2)
            assert np.array_equal(d1[k], d4[k]), f"1t vs 4t mismatch in {k}"
            assert np.array_equal(d1[k], d_dual[k]), f"single vs dual mismatch in {k}"
        assert np.all(d1["seconds"][:, 0] == 0.0)
        assert np.all(d1["seconds"][:, 1] > 0.0)
        assert np.all(d1["cpu_seconds"][:, 0] == 0.0)
        assert np.all(d1["cpu_seconds"][:, 1] > 0.0)
        assert np.all(d_dual["seconds"] > 0.0)
        assert np.all(d_dual["cpu_seconds"] > 0.0)

        # Mirror symmetry (identical models at same plies -> leg0 == -leg1).
        assert np.all(d1["raw"][:, 0] == -d1["raw"][:, 1])
        assert np.all(d1["luck"][:, 0] == -d1["luck"][:, 1])

        # Exact parity against Python observed_game on pair 0, leg 0.
        rec, obs = observed_game(a1, a2, random.Random(seeds[0]), cubeful=False, jacoby=True, reference=ref, every=1)
        py_raw = (1 if rec.winner == 0 else -1) * rec.result * rec.cube_value
        assert d1["raw"][0, 0] == float(py_raw)
        assert abs(d1["luck"][0, 0] - obs.luck) < 1e-12
        assert d1["turns"][0, 0] == obs.turns
        assert d1["corrected"][0, 0] == obs.corrected

    # 2. Cubeful money: 0-ply parity against Python observed_game + 1t == 4t 0-ULP determinism.
    with (
        RustAgent(CUBEFUL_PT, plies=0, threads=1, cache_mb=4) as c1,
        RustAgent(CUBEFUL_3L_PT, plies=0, threads=1, cache_mb=4) as c2,
        RustAgent(CUBEFUL_PT, plies=0, threads=1, cache_mb=0) as cref,
    ):
        cf1 = play_batch_vr(c1, c2, cref, seeds, cubeful=True, jacoby=True, single_pass=True, threads=1)
        cf4 = play_batch_vr(c1, c2, cref, seeds, cubeful=True, jacoby=True, single_pass=True, threads=4)
        for k in ("raw", "luck", "turns", "corrected", "cube_value", "ended_by_drop"):
            assert np.array_equal(cf1[k], cf4[k]), f"cubeful 1t vs 4t mismatch in {k}"

        rec, obs = observed_game(c1, c2, random.Random(seeds[0]), cubeful=True, jacoby=True, reference=cref, every=1)
        py_raw = (1 if rec.winner == 0 else -1) * rec.result * rec.cube_value
        assert cf1["raw"][0, 0] == float(py_raw)
        assert abs(cf1["luck"][0, 0] - obs.luck) < 1e-12
        assert cf1["turns"][0, 0] == obs.turns
        assert cf1["corrected"][0, 0] == obs.corrected
        assert cf1["cube_value"][0, 0] == rec.cube_value
        assert bool(cf1["ended_by_drop"][0, 0]) == bool(rec.ended_by_drop)

    # 3. 1-ply vs 0-ply native batch (single-threaded == multi-threaded 0-ULP).
    with (
        RustAgent(CUBEFUL_PT, plies=1, threads=1, cache_mb=4) as p1,
        RustAgent(CUBEFUL_3L_PT, plies=0, threads=1, cache_mb=4) as p0,
        RustAgent(CUBEFUL_PT, plies=0, threads=1, cache_mb=0) as pref,
    ):
        b1 = play_batch_vr(p1, p0, pref, seeds[:2], cubeful=True, single_pass=True, threads=1)
        b2 = play_batch_vr(p1, p0, pref, seeds[:2], cubeful=True, single_pass=True, threads=2)
        for k in ("raw", "luck", "turns", "corrected", "cube_value", "ended_by_drop"):
            assert np.array_equal(b1[k], b2[k]), f"1-ply 1t vs 2t mismatch in {k}"
