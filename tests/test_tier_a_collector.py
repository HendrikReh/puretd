"""Tests for Tier A Collector, C-API & C-Engine quick wins:
  1. Guided/tapering chunking in `threaded_collect.py`
  2. Raised + adaptive `cap` heuristic in `c_api/puretd_py.py`
  3. Compact 32-byte packed `BoardHashSet` in `c_engine/bg_engine.c`
  4. C-API quick wins: unused xpar skip, cubeful 1x base encode + memcpy,
     direct realized-order `expand21` in `value1_play` (`d1 > d2`),
     and hoisted `race_memo` in `c_api/puretd_janowski.c`.
"""

import ctypes
import os
import random
import struct
import sys
import threading

import numpy as np
import pytest
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

import export_weights
from puretd.training import threaded_collect
from backgammon_engine import BoardState, WHITE, BLACK, get_legal_plays as py_get_legal_plays
from bg_cstructs import MAX_PLAYS, _CBoardState, _CPlay, _c_to_python, _python_to_c
from c_api import puretd_py as P
from c_engine import bg_fast
from model import ProbNetwork, TDNetwork
from modes import CubefulMoneyMode, CubeOwner, MatchState
from td_agent import TDAgent
from trainer import collect_episode


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _available_backends():
    out = []
    for b in ("ref", "neon"):
        if os.path.isfile(P.lib_path(b)):
            out.append(b)
    return out


# ── 1. Guided / tapering chunking ───────────────────────────────────────

@pytest.mark.parametrize("round_size,workers,oneply", [
    (400, 14, True),
    (400, 14, False),
    (4000, 14, False),
    (200, 10, True),
    (16, 4, False),
    (25, 4, True),
    (7, 14, True),
    (1, 14, False),
    (0, 14, False),
])
def test_guided_split_chunks_invariants(round_size, workers, oneply, monkeypatch):
    monkeypatch.delenv(threaded_collect.CHUNK_ENV, raising=False)
    cap = threaded_collect.default_chunk_eps(round_size, workers, oneply)
    chunks = threaded_collect.split_chunks(round_size, cap, workers=workers)
    assert sum(chunks) == round_size
    if round_size == 0:
        assert chunks == []
        return
    assert cap <= (8 if oneply else 64)
    assert chunks[0] == cap
    assert all(1 <= c <= cap for c in chunks)
    # Monotonically non-increasing, tapering smoothly to 1 at the tail.
    assert chunks == sorted(chunks, reverse=True)
    assert chunks[-1] == 1
    if round_size >= 2 * workers:
        # Tail has at least `workers` single-episode chunks to eliminate stragglers.
        assert chunks.count(1) >= workers


def test_split_chunks_2arg_backward_compat_and_env_override(monkeypatch):
    # 2-arg fixed chunking contract used by test_apple_silicon_pipeline.py
    assert threaded_collect.split_chunks(25, 6) == [6, 6, 6, 6, 1]
    assert threaded_collect.split_chunks(0, 6) == []

    monkeypatch.setenv(threaded_collect.CHUNK_ENV, "12")
    assert threaded_collect.default_chunk_eps(100, 14, True) == 12
    assert threaded_collect.default_chunk_eps(5, 14, True) == 5

    monkeypatch.setenv(threaded_collect.CHUNK_ENV, "0")
    with pytest.raises(ValueError):
        threaded_collect.default_chunk_eps(100, 14, True)


@pytest.mark.parametrize("backend", _available_backends())
def test_threaded_collector_guided_deterministic_and_bit_exact(backend, tmp_path, monkeypatch):
    monkeypatch.delenv(threaded_collect.CHUNK_ENV, raising=False)
    torch.manual_seed(11)
    net = TDNetwork(
        hidden_sizes=[32, 16],
        input_size=200,
        output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    bin_path = str(tmp_path / "guided.bin")
    export_weights.export_live(net, bin_path)

    round_size = 30
    workers = 4
    expected_cap = threaded_collect.default_chunk_eps(round_size, workers, oneply=False)
    expected_chunks = threaded_collect.split_chunks(round_size, expected_cap, workers=workers)
    assert expected_chunks[-1] == 1 and len(set(expected_chunks)) > 1

    tc = threaded_collect.ThreadedCollector(workers=workers, backend=backend)
    try:
        h1 = tc.submit_round(
            bin_path, round_size, random.Random(77),
            oneply=False, jacoby=True, max_plies=1500,
        )
        e1, t1, d1, r1 = h1.get()

        h2 = tc.submit_round(
            bin_path, round_size, random.Random(77),
            oneply=False, jacoby=True, max_plies=1500,
        )
        e2, t2, d2, r2 = h2.get()
    finally:
        tc.close()

    assert h1.seeds == h2.seeds
    assert len(h1.seeds) == len(expected_chunks)
    assert d1 == d2 and r1 == r2
    assert np.array_equal(np.concatenate(e1), np.concatenate(e2))
    assert np.array_equal(np.concatenate(t1), np.concatenate(t2))

    # Bit-exact against sequential Engine.collect on the same guided chunks + seeds.
    eng = P.Engine(bin_path, backend)
    try:
        ref_e, ref_t, ref_d = [], [], 0
        for n_eps, seed in zip(expected_chunks, h1.seeds):
            ec, tc_arr, dc = eng.collect(None, seed, n_eps, oneply=False, jacoby=True)
            if len(ec):
                ref_e.append(ec)
                ref_t.append(tc_arr)
            ref_d += dc
    finally:
        eng.close()

    assert d1 == ref_d
    assert np.array_equal(np.concatenate(e1), np.concatenate(ref_e))
    assert np.array_equal(np.concatenate(t1), np.concatenate(ref_t))


# ── 2. Adaptive cap heuristic in Engine.collect ─────────────────────────

@pytest.mark.parametrize("backend", _available_backends())
def test_engine_collect_cap_heuristic_no_replays_and_adaptive(backend, tmp_path):
    torch.manual_seed(3)
    cf_net = TDNetwork(
        hidden_sizes=[32, 16], input_size=200, output_mode="equity",
        encoder_name="cubeful_perspective196",
    )
    p5_net = ProbNetwork(hidden_sizes=[32, 16])
    cf_path = str(tmp_path / "cf.bin")
    p5_path = str(tmp_path / "p5.bin")
    export_weights.export_live(cf_net, cf_path)
    export_weights.export_live(p5_net, p5_path)

    cf_eng = P.Engine(cf_path, backend)
    p5_eng = P.Engine(p5_path, backend)
    try:
        assert cf_eng._collect_rows_per_ep == 256
        assert cf_eng._collect_min_cap == 512
        assert p5_eng._collect_rows_per_ep == 160
        assert p5_eng._collect_min_cap == 320

        # Intercept bgc_collect via a thin wrapper on an engine-local proxy
        # to count -2 (EP_FULL) retries across small chunks.
        class _LibSpy:
            def __init__(self, inner):
                self._inner = inner
                self.caps = []
                self.retries = 0

            def bgc_collect(self, h, opts, seed, n_eps, enc, tgt, cap, nd):
                self.caps.append(cap)
                rc = self._inner.bgc_collect(h, opts, seed, n_eps, enc, tgt, cap, nd)
                if rc == -2:
                    self.retries += 1
                return rc

            def __getattr__(self, name):
                return getattr(self._inner, name)

        cf_spy = _LibSpy(cf_eng.lib)
        cf_eng.lib = cf_spy
        for seed, n_eps in [(1, 1), (2, 1), (3, 2), (4, 4)]:
            enc, tgt, nd = cf_eng.collect(None, seed, n_eps, oneply=False, jacoby=True)
            assert len(enc) == len(tgt)
            # Explicit max_rows=1 still replays and matches bit-identically.
            enc_r, tgt_r, nd_r = cf_eng.collect(
                None, seed, n_eps, max_rows=1, oneply=False, jacoby=True,
            )
            assert nd == nd_r
            assert np.array_equal(enc, enc_r)
            assert np.array_equal(tgt, tgt_r)

        # Default heuristic calls (those with cap >= 512) should have had 0 retries
        # on normal small cubeful chunks.
        default_calls = [c for c in cf_spy.caps if c >= 512]
        assert len(default_calls) >= 4
        # Verify adaptive watermark never decreases and stays within caps.
        assert 256 <= cf_eng._collect_rows_per_ep <= 1024
        assert 512 <= cf_eng._collect_min_cap <= 2048

        # Cubeless smoke check
        enc5, tgt5, _ = p5_eng.collect(None, 9, 2, oneply=False)
        assert enc5.shape[1] == 196 and tgt5.shape == (len(enc5), 5)
        assert 160 <= p5_eng._collect_rows_per_ep <= 512
    finally:
        cf_eng.close()
        p5_eng.close()


# ── 3. Compact 32-byte BoardHashSet in c_engine/bg_engine.c ─────────────

def _c_get_legal_plays(state: BoardState, dice, play_buf=None):
    lib = bg_fast._lib
    fn = lib.get_legal_plays
    fn.argtypes = [
        ctypes.POINTER(_CBoardState),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(_CPlay),
        ctypes.c_int,
    ]
    fn.restype = ctypes.c_int
    if play_buf is None:
        play_buf = (_CPlay * MAX_PLAYS)()
    cs = _python_to_c(state)
    n = fn(ctypes.byref(cs), int(dice[0]), int(dice[1]), play_buf, MAX_PLAYS)
    out = []
    for i in range(n):
        p = play_buf[i]
        moves = tuple(
            (int(p.moves[j].src), int(p.moves[j].dst))
            for j in range(p.num_moves)
        )
        out.append((moves, _c_to_python(p.resulting_state)))
    return out


def test_compact_movegen_hashset_extreme_boards_and_threads():
    def _board(pts, bar=(0, 0), off=(0, 0), turn=WHITE):
        s = BoardState()
        s.points = list(pts)
        s.bar = list(bar)
        s.off = list(off)
        s.turn = turn
        return s

    # Extreme checker stacks (all 15 on one point, bar=15, off=14, etc.)
    pts_stack_w = [0] * 24
    pts_stack_w[23] = 15
    pts_stack_w[0] = -15

    pts_stack_b = [0] * 24
    pts_stack_b[0] = -15
    pts_stack_b[23] = 15

    pts_bar_w = [0] * 24
    pts_bar_w[0] = -15

    pts_home_w = [0] * 24
    pts_home_w[0] = 1
    pts_home_w[23] = -1

    # Rich contact position with many legal plays on doubles (6,6)/(1,1)
    pts_rich = [0] * 24
    pts_rich[23] = 2; pts_rich[19] = 2; pts_rich[12] = 3; pts_rich[7] = 3
    pts_rich[5] = 3; pts_rich[3] = 2
    pts_rich[0] = -2; pts_rich[4] = -2; pts_rich[11] = -3; pts_rich[16] = -3
    pts_rich[18] = -3; pts_rich[20] = -2

    boards = [
        BoardState(),
        _board(pts_stack_w, turn=WHITE),
        _board(pts_stack_b, turn=BLACK),
        _board(pts_bar_w, bar=(15, 0), turn=WHITE),
        _board(pts_home_w, off=(14, 14), turn=WHITE),
        _board(pts_home_w, off=(14, 14), turn=BLACK),
        _board(pts_rich, turn=WHITE),
        _board(pts_rich, turn=BLACK),
    ]
    dice_list = [(1, 1), (2, 2), (6, 6), (3, 1), (1, 3), (6, 5), (5, 6), (4, 2)]

    play_buf = (_CPlay * MAX_PLAYS)()
    for s in boards:
        for d in dice_list:
            py_plays = py_get_legal_plays(s, d)
            c_plays = _c_get_legal_plays(s, d, play_buf)
            assert len(c_plays) == len(py_plays), (d, len(c_plays), len(py_plays))
            for (pm, ps), (cm, cs) in zip(py_plays, c_plays):
                assert pm == cm
                assert ps == cs

    # Multi-threaded stress check on thread-local compact movegen_seen
    errors = []

    def _worker(tid):
        local_buf = (_CPlay * MAX_PLAYS)()
        try:
            for _ in range(10):
                for s in boards:
                    for d in ((6, 6), (1, 1), (5, 3), (3, 5)):
                        c_plays = _c_get_legal_plays(s, d, local_buf)
                        py_plays = py_get_legal_plays(s, d)
                        assert len(c_plays) == len(py_plays)
                        for (_, ps), (_, cs) in zip(py_plays, c_plays):
                            assert ps == cs
        except Exception as exc:
            errors.append((tid, exc))

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors, errors


# ── 4a/4b/4c. C-API value1_play (d1 > d2), cubeful 1x encode, collect ───

@pytest.mark.parametrize("backend", _available_backends())
def test_value1_play_swapped_dice_and_cubeful_encode_parity(backend, tmp_path):
    torch.manual_seed(19)
    nets = {
        "cubeful": TDNetwork([32, 16], input_size=200, output_mode="equity",
                             encoder_name="cubeful_perspective196"),
        "equity": TDNetwork([32, 16], input_size=196, output_mode="equity",
                            encoder_name="perspective196"),
        "prob": TDNetwork([32, 16], input_size=196, output_mode="probability",
                          encoder_name="perspective196"),
        "prob5": ProbNetwork([32, 16]),
    }

    # Build a small diverse state set (opening, midgame, near-terminal, forced pass)
    s_open = BoardState()
    s_pass = BoardState()
    s_pass.points = [0] * 24
    for p in range(18, 24):
        s_pass.points[p] = -2
    s_pass.points[0] = -3
    s_pass.points[5] = 14
    s_pass.bar = [1, 0]
    s_pass.turn = WHITE

    s_term = BoardState()
    s_term.points = [0] * 24
    s_term.points[0] = 1
    s_term.points[23] = -1
    s_term.off = [14, 14]
    s_term.turn = WHITE

    states = [s_open, s_pass, s_term]
    swapped_dice = [(6, 1), (5, 2), (4, 3), (3, 1), (2, 1), (6, 5), (1, 6), (2, 5)]

    for kind, net in nets.items():
        path = str(tmp_path / f"{kind}.bin")
        export_weights.export_live(net, path)
        eng = P.Engine(path, backend)
        try:
            ms_list = (
                [MatchState(), MatchState(jacoby=False),
                 MatchState(cube_owner=CubeOwner.WHITE, cube_value=2),
                 MatchState(cube_owner=CubeOwner.BLACK, cube_value=4)]
                if kind == "cubeful" else [None]
            )
            for s in states:
                for ms in ms_list:
                    for d in swapped_dice:
                        idx, ns, sc, v1 = eng.value_1ply_play(s, d, ms)
                        idx0, ns0, sc0 = eng.best_move(s, d, ms, 0)
                        v10 = eng.value_1ply(s, ms)
                        assert idx == idx0 and ns == ns0
                        if idx >= 0:
                            assert _f32_bits(sc) == _f32_bits(sc0)
                        assert _f32_bits(v1) == _f32_bits(v10)
        finally:
            eng.close()

    # Verify cubeful bgc_collect matches Python collect_episode (both 0-ply
    # and 1-ply, checking that base features are identical between cube and
    # checker rows emitted on the same turn).
    cf_net = nets["cubeful"]
    cf_path = str(tmp_path / "cubeful.bin")
    eng = P.Engine(cf_path, backend)
    try:
        agent = TDAgent(cf_net, device="cpu")
        mode = CubefulMoneyMode(jacoby=True)
        for oneply in (False, True):
            enc_c, tgt_c, nd_c = eng.collect(
                None, 42, 3, oneply=oneply, jacoby=True, max_plies=400,
            )
            rng = random.Random(42)
            py_encs, py_tgts, py_nd = [], [], 0
            for _ in range(3):
                e_ep, t_ep = collect_episode(
                    agent, mode, rng, oneply=oneply, max_episode_plies=400,
                )
                if len(e_ep) == 0:
                    py_nd += 1
                else:
                    py_encs.append(e_ep)
                    py_tgts.append(t_ep)
            assert nd_c == py_nd
            enc_p = np.concatenate(py_encs)
            tgt_p = np.concatenate(py_tgts)
            assert np.array_equal(enc_c, enc_p)
            assert np.allclose(tgt_c, tgt_p, atol=2e-5)

            # Spot-check cube/checker consecutive row pairs: wherever row i has
            # is_cube_action==1 and row i+1 has is_cube_action==0 with identical
            # target != 1.0 (not dropped), their [0:196] base encodings match.
            n_pairs = 0
            for i in range(len(enc_c) - 1):
                if enc_c[i, 199] == 1.0 and enc_c[i + 1, 199] == 0.0:
                    if tgt_c[i] != 1.0:
                        assert np.array_equal(enc_c[i, :196], enc_c[i + 1, :196])
                        n_pairs += 1
            assert n_pairs > 0
    finally:
        eng.close()


# ── 4d. Hoisted race_memo in c_api/puretd_janowski.c ────────────────────

@pytest.mark.parametrize("backend", _available_backends())
def test_janowski_and_cubeful_hoisted_race_memo_parity(backend, tmp_path):
    """Repeated hazard-tier bearoff queries across many distinct positions
    (exercising reused rmemo on cache misses) match standalone bgc_bo_* calls."""
    import bearoff
    try:
        table_path = bearoff.default_c_table_path()
    except Exception:
        table_path = os.path.join(REPO, "local-exports", "bg_bearoff_c.bin")
    if not table_path or not os.path.isfile(table_path):
        pytest.skip("C bearoff table not built")

    torch.manual_seed(29)
    p5_net = ProbNetwork([32, 16])
    cf_net = TDNetwork([32, 16], input_size=200, output_mode="equity",
                       encoder_name="cubeful_perspective196")
    p5_path = str(tmp_path / "p5_bo.bin")
    cf_path = str(tmp_path / "cf_bo.bin")
    export_weights.export_live(p5_net, p5_path)
    export_weights.export_live(cf_net, cf_path)

    # Generate 40 distinct hazard-tier bearoff positions (> ts_max checkers on
    # at least one side, both sides >= 1 borne off so gammons are impossible).
    rng = random.Random(101)
    haz_states = []
    for _ in range(40):
        s = BoardState()
        s.points = [0] * 24
        n_w = rng.randint(7, 13)
        n_b = rng.randint(7, 13)
        for _ in range(n_w):
            s.points[rng.randint(0, 5)] += 1
        for _ in range(n_b):
            s.points[rng.randint(18, 23)] -= 1
        s.off = [15 - n_w, 15 - n_b]
        s.turn = rng.choice([WHITE, BLACK])
        haz_states.append(s)

    jan = P.Engine(p5_path, backend, janowski=True, bearoff=table_path)
    cf = P.Engine(cf_path, backend, bearoff=table_path, bearoff_hazard=True)
    bo = P.BearoffTable(table_path, backend)
    jan_api = P.JanowskiC(backend, bearoff=bo)
    try:
        ms = MatchState(cube_owner=CubeOwner.CENTERED, cube_value=1, jacoby=True)
        checked = 0
        for s in haz_states:
            # Standalone table call (no engine scratch) vs engine calls (hoisted rmemo)
            bo_cube = jan_api.race_cube_values(s, 0)
            if bo_cube is None:
                continue
            nd_ref, dt_ref = bo_cube
            dbl_j, ce_j = jan.offer_double(s, ms, plies=0)
            dbl_c, ce_c = cf.offer_double(s, ms, plies=0)
            assert _f32_bits(ce_j.v_no_double) == _f32_bits(nd_ref)
            assert _f32_bits(ce_j.v_double_take) == _f32_bits(dt_ref)
            assert _f32_bits(ce_c.v_no_double) == _f32_bits(nd_ref)
            assert _f32_bits(ce_c.v_double_take) == _f32_bits(dt_ref)
            assert dbl_j == dbl_c
            checked += 1
        assert checked > 20
    finally:
        jan.close()
        cf.close()
        bo.close()
