"""Performance & parity regression tests for Track 4 evaluation / H2H optimizations.

Covers:
1. ExternalRunner single_pass parity & single GNU process + RollObserver(record_trace=False).
2. macOS libSystem proc_pidinfo(PROC_PIDTASKINFO) _child_cpu & chunk-level fallback.
3. variance.py NEON ThreadPoolExecutor bit-exact parity vs 1-worker, zero-torch export,
   and default worker counts (variance.py & experiments/head_to_head/run.py).
4. play_models.py dynamic tapering chunking deterministic paired-dice order &
   _c_api_provenance Engine cleanup.
5. stats.py vectorized NumPy bootstrap (discrete multinomial + continuous chunked)
   for mean, capped_mean, win_rate, and pair adapters (_OnPairs, _paired_win_shift).
6. RustRunner.chunk() play_batch_vr dispatch & fallback.
"""
from __future__ import annotations

import ctypes
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backgammon_engine import BoardState
from c_api import puretd_py as P
from experiments.head_to_head import variance as V
from experiments.head_to_head import variance_external as VE
from modes import CubeOwner, MatchState
import play_models as PM
import stats


PROD_PROB5 = str(ROOT / "best_models" / "cubeless_prob5_512_512_256_256.pt")
PROD_CUBEFUL = str(ROOT / "best_models" / "cubeful_money_512_512_256_256.pt")
SMALL_PROB5 = str(ROOT / "best_models" / "experimental" / "small_models" / "cubeless_prob5_512_512_256.pt")
SMALL_CUBEFUL = str(ROOT / "best_models" / "experimental" / "small_models" / "cubeful_money_512_512_256.pt")


def _have_backend(name: str) -> bool:
    return os.path.isfile(P.lib_path(name))


# ── 1. RollObserver & ExternalRunner single_pass ─────────────────────────────

@pytest.mark.parametrize("cubeful", [False, True])
def test_roll_observer_no_trace_matches_traced(cubeful):
    backend = "neon" if _have_backend("neon") else P.default_backend()
    model = PROD_CUBEFUL if cubeful else PROD_PROB5
    bin_path = V._export_bin_fast(model)
    e1 = P.Engine(bin_path, backend)
    e2 = P.Engine(bin_path, backend)
    ref = P.Engine(bin_path, backend)
    try:
        a1, a2 = P.CAgent(None, engine=e1), P.CAgent(None, engine=e2)
        for seed in (11, 29):
            rec_t, obs_t = VE.observed_game(
                a1, a2, P.Rng(seed, backend), cubeful, True, ref, every=1, record_trace=True
            )
            rec_nt, obs_nt = VE.observed_game(
                a1, a2, P.Rng(seed, backend), cubeful, True, ref, every=1, record_trace=False
            )
            assert obs_t.trace is not None
            assert obs_nt.trace is None
            assert rec_t == rec_nt
            assert obs_t.turns == obs_nt.turns
            assert obs_t.corrected == obs_nt.corrected
            assert obs_t.luck == pytest.approx(obs_nt.luck, abs=0.0)
    finally:
        for e in (e1, e2, ref):
            e.close()


def test_roll_observer_cube_overflow_still_raises_without_trace():
    obs = VE.RollObserver(reference=None, every=1, record_trace=False)
    ms = MatchState(CubeOwner.WHITE, 2**31, True)
    with pytest.raises(OverflowError):
        obs(BoardState.initial(), (3, 1), ms)


@pytest.mark.parametrize("cubeful", [False, True])
def test_external_runner_single_pass_parity_and_chunk_cpu_fallback(monkeypatch, cubeful):
    """ExternalRunner(single_pass=True) matches dual-pass bit-for-bit, spawns
    only one external agent per external side, and records single-pass timings.
    Also verifies chunk-level child CPU fallback samples once per chunk (not per game)."""
    backend = "neon" if _have_backend("neon") else P.default_backend()
    model = PROD_CUBEFUL if cubeful else PROD_PROB5
    bin_path = V._export_bin_fast(model)

    created_servers = []

    class _FakeServer:
        def __init__(self, pid):
            self.proc = types.SimpleNamespace(pid=pid)
            self.closed = False

        def close(self):
            self.closed = True

    class _FakeGnubgAgent(P.CAgent):
        def __init__(self, plies=0, cubeless=True, full=False, root_full=False):
            super().__init__(bin_path, plies=0, backend=backend)
            self._server = None
            self.cube_clamps = 0

        def _srv(self):
            if self._server is None:
                self._server = _FakeServer(os.getpid())
                created_servers.append(self._server)
            return self._server

    from third_party_opponents.gnubg import gnubg_external as G
    monkeypatch.setattr(G, "GnubgExternalAgent", _FakeGnubgAgent)

    dual = VE.ExternalRunner(
        [bin_path, "gnubg-ext", bin_path], backend, 1, cubeful, True, 0, single_pass=False
    )
    single = VE.ExternalRunner(
        [bin_path, "gnubg-ext", bin_path], backend, 1, cubeful, True, 0, single_pass=True
    )
    try:
        # Dual builds 2 external servers (mode 0 + mode 1); single builds 1 (mode 1 only).
        assert len(dual.agents[0]) == 2 and len(dual.agents[1]) == 2
        assert len(single.agents[0]) == 0 and len(single.agents[1]) == 2
        assert len(created_servers) == 3

        _, d_dual = dual.chunk((20261206, 0, 3), V.pair_seed)
        _, d_single = single.chunk((20261206, 0, 3), V.pair_seed)

        for k in ("raw", "luck", "turns", "corrected", "cube_value", "ended_by_drop", "gnubg_cube_clamps"):
            np.testing.assert_array_equal(d_single[k], d_dual[k])
        assert np.all(d_single["seconds"][:, 0] == 0.0)
        assert np.all(d_single["cpu_seconds"][:, 0] == 0.0)
        assert np.all(d_single["seconds"][:, 1] > 0.0)
        assert np.all(d_single["cpu_seconds"][:, 1] > 0.0)

        s_dual = V.summarize(d_dual)
        s_single = V.summarize(d_single)
        assert s_dual["single_pass"] is False
        assert s_single["single_pass"] is True
        assert s_single["adjusted"]["mean_mEq"] == pytest.approx(s_dual["adjusted"]["mean_mEq"], abs=1e-12)
        assert s_single["raw"]["mean_mEq"] == pytest.approx(s_dual["raw"]["mean_mEq"], abs=1e-12)

        # Verify fallback samples child CPU once before & once after chunk (2 calls total, not 2*legs).
        child_calls = []
        monkeypatch.setattr(VE, "_fast_child_cpu_available", lambda: False)
        monkeypatch.setattr(VE, "_child_cpu", lambda pid: (child_calls.append(pid), 0.1 * len(child_calls))[1])
        _, d_fb = single.chunk((20261206, 0, 4), V.pair_seed)
        assert len(child_calls) == 2
        assert np.all(d_fb["cpu_seconds"][:, 1] > 0.0)
    finally:
        dual.close()
        single.close()


# ── 2. macOS proc_pidinfo _child_cpu ─────────────────────────────────────────

@pytest.mark.skipif(sys.platform != "darwin", reason="macOS proc_pidinfo test")
def test_darwin_proc_pidinfo_child_cpu_matches_real_child(monkeypatch):
    assert ctypes.sizeof(VE._ProcTaskInfo) == 96
    assert VE._fast_child_cpu_available() is True

    # Spawn a real child process that burns CPU, prints its own process_time, then waits on stdin.
    code = (
        "import sys, time\n"
        "t0 = time.process_time()\n"
        "s = 0\n"
        "while time.process_time() - t0 < 0.08:\n"
        "    s += sum(range(2000))\n"
        "print(f'{time.process_time():.6f}', flush=True)\n"
        "sys.stdin.readline()\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        reported = float(proc.stdout.readline().strip())
        # Ensure _child_cpu does NOT fork /bin/ps on macOS.
        def _forbid_ps(*a, **k):
            raise AssertionError("_child_cpu unexpectedly called subprocess.check_output")

        monkeypatch.setattr(VE.subprocess, "check_output", _forbid_ps)
        measured = VE._child_cpu(proc.pid)
        assert measured >= 0.05
        # proc_pidinfo includes Python startup + burn (similar to child's process_time).
        assert abs(measured - reported) < 0.15
    finally:
        try:
            proc.stdin.write("\n")
            proc.stdin.flush()
            proc.wait(timeout=5)
        except Exception:
            proc.kill()
            proc.wait(timeout=5)


# ── 3. variance.py NEON ThreadPoolExecutor & zero-torch export ───────────────

@pytest.mark.skipif(not _have_backend("neon"), reason="libpuretd_neon.so not built")
@pytest.mark.parametrize("cubeful", [False, True])
@pytest.mark.parametrize("single_pass", [True, False])
def test_variance_neon_threadpool_bit_exact_parity(tmp_path, cubeful, single_pass):
    s1 = PROD_CUBEFUL if cubeful else PROD_PROB5
    s2 = SMALL_CUBEFUL if cubeful else SMALL_PROB5
    mode = "cubeful-money" if cubeful else "cubeless-money"

    out1 = tmp_path / f"w1_{mode}_{single_pass}.npz"
    out4 = tmp_path / f"w4_{mode}_{single_pass}.npz"
    common = [
        "--side1", s1, "--side2", s2, "--reference", s1,
        "--game-mode", mode, "--backend", "neon",
        "--pairs", "12", "--chunk-pairs", "3", "--seed", "777",
    ]
    if single_pass:
        common.append("--single-pass")

    V.main([*common, "--workers", "1", "--out", str(out1)])
    V.main([*common, "--workers", "4", "--out", str(out4)])

    with np.load(out1, allow_pickle=False) as d1, np.load(out4, allow_pickle=False) as d4:
        for key in ("raw", "luck", "turns", "corrected", "cube_value", "ended_by_drop", "pair_id"):
            np.testing.assert_array_equal(d4[key], d1[key])
        assert np.sum(d4["cpu_seconds"][:, 1]) > 0.0
        if single_pass:
            assert np.sum(d4["cpu_seconds"][:, 0]) == 0.0
        else:
            assert np.sum(d4["cpu_seconds"][:, 0]) > 0.0


@pytest.mark.skipif(not _have_backend("neon"), reason="libpuretd_neon.so not built")
def test_variance_neon_avoids_importing_torch(tmp_path):
    """Exporting .pt -> .bin and running variance.py --backend neon must not import torch."""
    out = tmp_path / "no_torch.npz"
    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from experiments.head_to_head import variance as V\n"
        f"V.main(['--side1', {PROD_PROB5!r}, '--side2', {SMALL_PROB5!r}, "
        f"'--reference', {PROD_PROB5!r}, '--backend', 'neon', '--single-pass', "
        f"'--pairs', '4', '--chunk-pairs', '2', '--workers', '2', '--out', {str(out)!r}])\n"
        "assert 'torch' not in sys.modules, 'torch was imported during NEON variance run'\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr


def test_default_workers_cpu_count(monkeypatch):
    # run.py default --workers should match os.cpu_count() or 8 (not hardcoded 32).
    code = (
        "import os, sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from experiments.head_to_head import run as R\n"
        "import argparse\n"
        "orig = argparse.ArgumentParser.parse_args\n"
        "captured = {}\n"
        "def hook(self, args=None, namespace=None):\n"
        "    ns = orig(self, ['--side1', 'random', '--side2', 'random'], namespace)\n"
        "    captured['workers'] = ns.workers\n"
        "    raise SystemExit(0)\n"
        "argparse.ArgumentParser.parse_args = hook\n"
        "try:\n"
        "    R.main()\n"
        "except SystemExit:\n"
        "    pass\n"
        "assert captured['workers'] == (os.cpu_count() or 8), captured\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stdout + r.stderr

    # variance.py --backend neon defaults --workers to os.cpu_count() or 8.
    seen_workers = {}
    orig_exit = V.argparse.ArgumentParser.error

    def stop_on_out(self, msg):
        raise RuntimeError(msg)

    monkeypatch.setattr(V.argparse.ArgumentParser, "error", stop_on_out)
    # Use --out pointing to an existing file to abort right after worker defaulting.
    orig_main = V.main
    # Directly verify via a quick dry-run that stops before running games.
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".npz") as tf:
        orig_exists = Path.exists
        def spy_exists(p):
            return orig_exists(p)
        try:
            orig_main(["--backend", "neon", "--out", tf.name])
        except RuntimeError as exc:
            assert "already exists" in str(exc)
    # Verify exact default logic by checking a 2-pair neon run without --workers.
    if _have_backend("neon"):
        with tempfile.TemporaryDirectory() as td:
            out_p = Path(td) / "dflt.npz"
            V.main([
                "--side1", PROD_PROB5, "--side2", SMALL_PROB5, "--reference", PROD_PROB5,
                "--backend", "neon", "--single-pass", "--pairs", "2", "--chunk-pairs", "1",
                "--out", str(out_p),
            ])
            import json
            with np.load(out_p, allow_pickle=False) as d:
                meta = json.loads(str(d["metadata"]))
            seen_workers["neon"] = meta["workers"]
            assert seen_workers["neon"] == (os.cpu_count() or 8)


def test_play_models_main_skips_parent_model_load_when_workers_gt_1(monkeypatch):
    """When workers > 1 and --save-games is not set, play_models.main() must not
    construct agent1/agent2 in the parent process."""
    monkeypatch.setattr(PM, "resolve_c_api", lambda *a, **k: (True, P.PLAY_BACKEND))

    def _forbid(*a, **k):
        raise AssertionError("parent should not load models when workers > 1")

    monkeypatch.setattr(PM, "_load_c_agent", _forbid)
    monkeypatch.setattr(PM, "_load_agent", _forbid)
    monkeypatch.setattr(PM, "_build_side", _forbid)

    called = {}

    def fake_parallel(*a, **k):
        called["workers"] = a[3]
        return 2, 2, 0.0, [1.0, -1.0, 1.0, -1.0], [], None

    monkeypatch.setattr(PM, "_play_matches_parallel_ex", fake_parallel)
    monkeypatch.setattr(
        sys, "argv",
        ["play_models.py", "--model1", PROD_PROB5, "--model2", SMALL_PROB5,
         "--game-mode", "cubeless-money", "--games", "4", "--workers", "2",
         "--n-bootstrap", "20"],
    )
    PM.main()
    assert called["workers"] == 2


# ── 4. play_models.py dynamic chunking & _c_api_provenance ───────────────────

def test_plan_dynamic_chunks_invariants():
    for total in (0, 1, 2, 7, 20, 100, 1000, 5000):
        for workers in (1, 2, 8, 14):
            chunks = PM._plan_dynamic_chunks(total, workers, max_chunk=250)
            if total == 0:
                assert chunks == []
                continue
            assert all(cnt >= 1 for _, cnt in chunks)
            assert all(cnt <= 250 or workers == 1 for _, cnt in chunks)
            # Exact contiguous coverage of [0, total)
            pos = 0
            for st, cnt in chunks:
                assert st == pos
                pos += cnt
            assert pos == total
            # When workers > 1 and total > 1, chunks taper down to small tail chunks.
            if workers > 1 and total >= 4:
                assert chunks[-1][1] == 1
                assert chunks[0][1] >= chunks[-1][1]


def test_play_matches_parallel_dynamic_chunks_deterministic_order():
    backend = "neon" if _have_backend("neon") else P.default_backend()
    seed_base = "0123456789abcdef0123456789abcdef"
    r1 = PM._play_matches_parallel_ex(
        PROD_PROB5, SMALL_PROB5, 20, 1,
        cubeless_money=True, paired_dice=True,
        c_api=True, c_api_backend=backend, _seed_base=seed_base,
    )
    r4 = PM._play_matches_parallel_ex(
        PROD_PROB5, SMALL_PROB5, 20, 4,
        cubeless_money=True, paired_dice=True,
        c_api=True, c_api_backend=backend, _seed_base=seed_base,
    )
    assert r1[:4] == r4[:4]
    assert r1[5] == r4[5]
    assert r4[5]["pair_id"] == [p for p in range(10) for _ in range(2)]


def test_c_api_provenance_closes_engine(monkeypatch):
    backend = "neon" if _have_backend("neon") else P.default_backend()
    closed = []
    orig_close = P.Engine.close

    def tracked_close(self):
        if getattr(self, "h", None):
            closed.append(True)
        return orig_close(self)

    monkeypatch.setattr(P.Engine, "close", tracked_close)
    prov = PM._c_api_provenance(True, backend, (PROD_PROB5, "model"))
    assert prov["c_api"] == "1"
    assert prov["c_api_backend"] == backend
    assert prov["c_api_describe"]
    assert len(closed) == 1


# ── 5. stats.py vectorized NumPy bootstrap ───────────────────────────────────

def test_stats_vectorized_bootstrap_no_process_pool_and_deterministic(monkeypatch):
    def _forbid_pool(*a, **k):
        raise AssertionError("ProcessPoolExecutor should not be used for vectorized stats")

    monkeypatch.setattr(stats, "ProcessPoolExecutor", _forbid_pool)

    rng = np.random.default_rng(123)
    # Discrete backgammon payoff array (<= 256 unique values -> multinomial fast path)
    disc = rng.choice([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], size=4000,
                      p=[0.01, 0.11, 0.35, 0.39, 0.13, 0.01])
    # Continuous array (> 256 unique values -> chunked vectorized gather fast path)
    cont = rng.normal(0.08, 1.0, size=1000)
    # Paired (n_pairs, 2) array
    pairs_disc = disc.reshape(-1, 2)
    pairs_cont = cont.reshape(-1, 2)

    for values, stat_fn in (
        (disc, np.mean),
        (cont, np.mean),
        (disc, stats.capped_mean),
        (disc, partial(stats.capped_mean, cap=2.0)),
        (cont, partial(stats.capped_mean, cap=1.5)),
        (disc, stats.win_rate),
        (cont, stats.win_rate),
        (pairs_disc, PM._OnPairs(np.mean)),
        (pairs_cont, PM._OnPairs(np.mean)),
        (pairs_disc, PM._OnPairs(partial(stats.capped_mean, cap=2.0))),
        ((pairs_disc > 0).astype(np.float64), PM._paired_win_shift),
    ):
        r1 = stats.bootstrap_ci_statistic(values, stat_fn, n_boot=500, seed=42)
        r2 = stats.bootstrap_ci_statistic(values, stat_fn, n_boot=500, seed=42)
        assert r1 == r2
        lo, hi, pval = r1
        assert lo <= hi
        assert 0.0 <= pval <= 1.0


def test_stats_vectorized_bootstrap_matches_reference_distribution():
    rng = np.random.default_rng(7)
    disc = rng.choice([-4.0, -2.0, -1.0, 1.0, 2.0, 4.0], size=2000,
                      p=[0.04, 0.12, 0.31, 0.35, 0.13, 0.05])
    cont = rng.normal(0.12, 0.8, size=1500)

    for arr, stat_fn, tol in (
        (disc, np.mean, 0.02),
        (disc, partial(stats.capped_mean, cap=2.0), 0.02),
        (disc, stats.win_rate, 0.008),
        (cont, np.mean, 0.02),
        (cont, partial(stats.capped_mean, cap=1.0), 0.02),
        (disc.reshape(-1, 2), PM._OnPairs(np.mean), 0.02),
        ((disc.reshape(-1, 2) > 0).astype(np.float64), PM._paired_win_shift, 0.008),
    ):
        v_lo, v_hi, v_p = stats.bootstrap_ci_statistic(arr, stat_fn, n_boot=4000, seed=99)
        # Reference direct _bootstrap_batch (1 worker, no ProcessPool)
        ref_boot = stats._bootstrap_batch(arr, stat_fn, 4000, 99)
        ref_boot.sort()
        r_lo = float(ref_boot[int(0.025 * 4000)])
        r_hi = float(ref_boot[int(0.975 * 4000)])
        obs = stat_fn(arr)
        r_p = min(1.0, 2 * float(((ref_boot <= 0) if obs >= 0 else (ref_boot >= 0)).sum()) / 4000)

        assert v_lo == pytest.approx(r_lo, abs=tol)
        assert v_hi == pytest.approx(r_hi, abs=tol)
        assert v_p == pytest.approx(r_p, abs=0.05)


def test_stats_edge_cases():
    assert stats.bootstrap_ci([], n_boot=10) == (0.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="n_boot"):
        stats.bootstrap_ci([1.0, 2.0], n_boot=0)
    lo, hi, p = stats.bootstrap_ci([5.0], n_boot=10, seed=1)
    assert lo == 5.0 and hi == 5.0 and p == 0.0
    lo, hi, p = stats.bootstrap_ci([2.0, 2.0, 2.0], n_boot=1, seed=1)
    assert lo == 2.0 and hi == 2.0 and p == 0.0
    assert stats.win_rate([]) == 0.0
    assert stats.win_rate([-1.0, 0.0, 1.0, 2.0]) == 0.5


# ── 6. RustRunner.chunk() play_batch_vr dispatch & fallback ──────────────────

def test_rust_runner_play_batch_vr_dispatch_and_fallback(monkeypatch):
    """RustRunner.chunk() delegates to puretd_rs.play_batch_vr when available,
    and falls back cleanly on NotImplementedError."""
    runner = VE.RustRunner.__new__(VE.RustRunner)
    runner.agents = ([], ["side1_agent", "side2_agent"])
    runner.reference = "ref_agent"
    runner.every = 2
    runner.cubeful = True
    runner.jacoby = False
    runner.native_plies = (1, 0)
    runner.single_pass = True
    runner.has_external = False

    calls = []
    fake_result = {
        "raw": np.zeros((3, 2)),
        "luck": np.zeros((3, 2)),
        "turns": np.ones((3, 2), dtype=np.int32),
        "corrected": np.ones((3, 2), dtype=np.int32),
        "cube_value": np.ones((3, 2), dtype=np.int32),
        "ended_by_drop": np.zeros((3, 2), dtype=bool),
        "seconds": np.tile([0.0, 0.1], (3, 1)),
        "cpu_seconds": np.tile([0.0, 0.1], (3, 1)),
    }

    def fake_play_batch_vr(a, b, ref, pair_seeds, **kw):
        calls.append((a, b, ref, list(pair_seeds), kw))
        return fake_result

    fake_mod = types.SimpleNamespace(play_batch_vr=fake_play_batch_vr)
    monkeypatch.setitem(sys.modules, "puretd_rs", fake_mod)

    start, data = runner.chunk((42, 10, 3), V.pair_seed)
    assert start == 10
    assert data is fake_result
    assert len(calls) == 1
    a, b, ref, seeds, kw = calls[0]
    assert (a, b, ref) == ("side1_agent", "side2_agent", "ref_agent")
    assert seeds == [V.pair_seed(42, 10), V.pair_seed(42, 11), V.pair_seed(42, 12)]
    assert kw == dict(
        cubeful=True, jacoby=False, plies1=1, plies2=0,
        every=2, single_pass=True, threads=1, pair_start=10,
    )

    # NotImplementedError -> falls back cleanly to observed_game Python loop.
    def raising_batch_vr(*a, **k):
        raise NotImplementedError("mode unsupported")

    monkeypatch.setitem(sys.modules, "puretd_rs", types.SimpleNamespace(play_batch_vr=raising_batch_vr))
    obs_calls = []

    def fake_observed_game(w, bl, rng, cubeful, jacoby, ref, every, record_trace=True):
        obs_calls.append(record_trace)
        rec = types.SimpleNamespace(winner=0, result=1, cube_value=1, ended_by_drop=False)
        obs = types.SimpleNamespace(luck=0.25, turns=10, corrected=5, trace=None)
        return rec, obs

    monkeypatch.setattr(VE, "observed_game", fake_observed_game)
    start2, data2 = runner.chunk((42, 10, 2), V.pair_seed)
    assert start2 == 10
    assert obs_calls == [False, False, False, False]
    assert data2["raw"].shape == (2, 2)
    assert data2["luck"][0, 0] == pytest.approx(0.25)
    assert data2["luck"][0, 1] == pytest.approx(-0.25)
