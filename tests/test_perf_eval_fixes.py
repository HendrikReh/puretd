"""Regression and unit tests for P8 (in-process Rust/cblas H2H & VR) and P9
(VECLIB env, dashboard QoS/L2/workers, macOS hardware probes, collect_positions).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.head_to_head import variance as V
from experiments.head_to_head import variance_external as VE
from puretd.training import gpu_context
import play_models as PM
from tools import collect_positions as CP
from tools.dashboard.advisor import build_advisor
from tools.dashboard.registry import build_pipeline, recommended_collect_workers
from tools.dashboard.runner import (
    ALLOWED_ENV_KEYS,
    AUTO_EVAL_CONCURRENT_MAX_WORKERS,
    DEFAULT_CORUN_MLX_CACHE_LIMIT_MB,
    EventBroadcaster,
    JobManager,
    estimate_job,
)

PROD_PROB5 = str(ROOT / "best_models" / "cubeless_prob5_512_512_256_256.pt")
SMALL_PROB5 = str(ROOT / "best_models" / "experimental" / "small_models" / "cubeless_prob5_512_512_256.pt")
PROD_CUBEFUL = str(ROOT / "best_models" / "cubeful_money_512_512_256_256.pt")
SMALL_CUBEFUL = str(ROOT / "best_models" / "experimental" / "small_models" / "cubeful_money_512_512_256.pt")


# ── 1. P8: variance.py in-process Rust & cblas + macOS QoS ───────────────────


def test_variance_eval_qos_resolution_and_apply(monkeypatch):
    monkeypatch.delenv("BG_EVAL_QOS", raising=False)
    assert V._resolve_eval_qos_class() == V._QOS_CLASS_USER_INITIATED

    monkeypatch.setenv("BG_EVAL_QOS", "utility")
    assert V._resolve_eval_qos_class() == V._QOS_CLASS_UTILITY

    monkeypatch.setenv("BG_EVAL_QOS", "UTILITY")
    assert V._resolve_eval_qos_class() == V._QOS_CLASS_UTILITY

    monkeypatch.setenv("BG_EVAL_QOS", "background")
    assert V._resolve_eval_qos_class() == V._QOS_CLASS_BACKGROUND

    monkeypatch.setenv("BG_EVAL_QOS", "default")
    assert V._resolve_eval_qos_class() == V._QOS_CLASS_DEFAULT

    if sys.platform == "darwin":
        monkeypatch.setenv("BG_EVAL_QOS", "utility")
        assert V._apply_eval_thread_qos() is True
        monkeypatch.delenv("BG_EVAL_QOS", raising=False)
        assert V._apply_eval_thread_qos() is True


def test_variance_rust_inproc_avoids_process_pool(monkeypatch, tmp_path):
    """variance.py --backend rust --workers > 1 must run in-process via
    RustRunner(batch_threads=workers) -> play_batch_vr(..., threads=workers)
    instead of spawning a ProcessPoolExecutor."""
    def _forbid_pool(*a, **k):
        raise AssertionError("ProcessPoolExecutor must not be used for in-process Rust VR")

    monkeypatch.setattr(V, "ProcessPoolExecutor", _forbid_pool)

    seen_calls = []

    class _FakeRustAgent:
        def __init__(self, path, **kw):
            self.path = path
            self.kind = "prob5"
            self.describe = "puretd-search/fake"
            self.plies = kw.get("plies", 0)

        def close(self):
            pass

    def _fake_play_batch_vr(a, b, ref, pair_seeds, **kw):
        seen_calls.append((list(pair_seeds), dict(kw)))
        n = len(pair_seeds)
        return {
            "raw": np.tile([1.0, -1.0], (n, 1)),
            "luck": np.tile([0.05, -0.05], (n, 1)),
            "turns": np.full((n, 2), 20, dtype=np.int32),
            "corrected": np.full((n, 2), 19, dtype=np.int32),
            "cube_value": np.ones((n, 2), dtype=np.int32),
            "ended_by_drop": np.zeros((n, 2), dtype=bool),
            "seconds": np.tile([0.0, 0.01], (n, 1)),
            "cpu_seconds": np.tile([0.0, 0.01], (n, 1)),
        }

    fake_so = tmp_path / "fake_puretd_rs.so"
    fake_so.write_bytes(b"fake-so")
    fake_mod = types.SimpleNamespace(
        RustAgent=_FakeRustAgent,
        play_batch_vr=_fake_play_batch_vr,
        export_bgnv_cached=lambda p: p,
        _puretd_rs=types.SimpleNamespace(__file__=str(fake_so)),
    )
    monkeypatch.setitem(sys.modules, "puretd_rs", fake_mod)

    out_npz = tmp_path / "rust_inproc.npz"
    V.main([
        "--backend", "rust", "--single-pass",
        "--side1", PROD_PROB5, "--side2", SMALL_PROB5, "--reference", PROD_PROB5,
        "--pairs", "6", "--chunk-pairs", "2", "--workers", "4",
        "--out", str(out_npz),
    ])
    assert out_npz.is_file()
    assert len(seen_calls) >= 1
    assert all(kw["threads"] == 4 for _, kw in seen_calls)
    total_pairs = sum(len(seeds) for seeds, _ in seen_calls)
    assert total_pairs == 6


def test_variance_cblas_uses_inproc_threadpool_and_qos(monkeypatch, tmp_path):
    """variance.py --backend cblas --workers > 1 must use _ThreadedNeonRunner +
    ThreadPoolExecutor(initializer=_apply_eval_thread_qos), not ProcessPoolExecutor."""
    def _forbid_pool(*a, **k):
        raise AssertionError("ProcessPoolExecutor must not be used for in-process cblas VR")

    monkeypatch.setattr(V, "ProcessPoolExecutor", _forbid_pool)

    seen_init = []
    seen_backends = []
    orig_tpe = V.ThreadPoolExecutor

    def _spy_tpe(*a, **kw):
        seen_init.append(kw.get("initializer"))
        return orig_tpe(*a, **kw)

    monkeypatch.setattr(V, "ThreadPoolExecutor", _spy_tpe)

    class _FakeThreadedRunner:
        def __init__(self, bins, backend, *a, **k):
            seen_backends.append(backend)

        def chunk(self, args):
            _seed, start, count = args
            return start, {
                "raw": np.tile([1.0, -1.0], (count, 1)),
                "luck": np.tile([0.02, -0.02], (count, 1)),
                "turns": np.full((count, 2), 18, dtype=np.int32),
                "corrected": np.full((count, 2), 17, dtype=np.int32),
                "cube_value": np.ones((count, 2), dtype=np.int32),
                "ended_by_drop": np.zeros((count, 2), dtype=bool),
                "seconds": np.tile([0.0, 0.01], (count, 1)),
                "cpu_seconds": np.tile([0.0, 0.01], (count, 1)),
            }

        def close(self):
            pass

    monkeypatch.setattr(V, "_ThreadedNeonRunner", _FakeThreadedRunner)

    fake_lib = tmp_path / "libpuretd_cblas.so"
    fake_lib.write_bytes(b"fake-cblas")

    from c_api import puretd_py as P

    class _FakeEngine:
        kind = P.KIND_PROB5
        describe = "cblas-fake"

        def __init__(self, path, backend):
            pass

        def close(self):
            pass

    monkeypatch.setattr(P, "ensure_lib", lambda b: str(fake_lib))
    monkeypatch.setattr(P, "Engine", _FakeEngine)
    monkeypatch.setattr(V, "_export_bin_fast", lambda p, cache=None: p)

    out_npz = tmp_path / "cblas_inproc.npz"
    V.main([
        "--backend", "cblas", "--single-pass",
        "--side1", PROD_PROB5, "--side2", SMALL_PROB5, "--reference", PROD_PROB5,
        "--pairs", "6", "--chunk-pairs", "2", "--workers", "3",
        "--out", str(out_npz),
    ])
    assert out_npz.is_file()
    assert seen_backends == ["cblas"]
    assert seen_init == [V._apply_eval_thread_qos]


def test_variance_rust_inproc_real_0ulp_parity(tmp_path, monkeypatch):
    """Real puretd_rs test: variance.py --backend rust --workers 1 vs 4 is 0-ULP
    bit-identical and runs in-process without ProcessPoolExecutor."""
    pytest.importorskip("puretd_rs")

    def _forbid_pool(*a, **k):
        raise AssertionError("ProcessPoolExecutor should not be used for rust in-proc")

    monkeypatch.setattr(V, "ProcessPoolExecutor", _forbid_pool)

    out1 = tmp_path / "r_w1.npz"
    out4 = tmp_path / "r_w4.npz"
    common = [
        "--backend", "rust", "--single-pass",
        "--game-mode", "cubeful-money",
        "--side1", PROD_CUBEFUL, "--side2", SMALL_CUBEFUL, "--reference", PROD_CUBEFUL,
        "--pairs", "6", "--chunk-pairs", "3", "--seed", "12345",
        "--rust-threads", "1", "--rust-cache-mb", "4",
    ]
    V.main([*common, "--workers", "1", "--out", str(out1)])
    V.main([*common, "--workers", "4", "--out", str(out4)])

    with np.load(out1, allow_pickle=False) as d1, np.load(out4, allow_pickle=False) as d4:
        for k in ("raw", "luck", "turns", "corrected", "cube_value", "ended_by_drop", "pair_id"):
            np.testing.assert_array_equal(d4[k], d1[k])


# ── 2. P8: play_models.py in-process Rust play_batch_vr & pre-export ─────────


def test_play_models_rust_inproc_paired_and_unpaired_mock(monkeypatch):
    """play_models._play_matches_parallel_ex routes Rust-vs-Rust through
    puretd_rs.play_batch_vr(..., reference=None, threads=workers) in-process."""
    def _forbid_mp(*a, **k):
        raise AssertionError("multiprocessing Pool must not be spawned for native Rust H2H")

    monkeypatch.setattr(PM.mp, "get_context", _forbid_mp)

    closed = []

    class _FakeRustAgent:
        def __init__(self, path, **kw):
            self.path = path
            self.is_cubeful = False
            self.plies = kw.get("plies", 0)

        def close(self):
            closed.append(self.path)

    batch_calls = []

    def _fake_play_batch_vr(a, b, ref, pair_seeds, **kw):
        assert ref is None
        assert all(0 <= s < (1 << 64) for s in pair_seeds)
        batch_calls.append((a, b, list(pair_seeds), dict(kw)))
        n = len(pair_seeds)
        return {
            "raw": np.tile([2.0, -1.0], (n, 1)),
            "luck": np.zeros((n, 2)),
            "turns": np.full((n, 2), 25, dtype=np.int32),
            "corrected": np.zeros((n, 2), dtype=np.int32),
            "cube_value": np.ones((n, 2), dtype=np.int32),
            "ended_by_drop": np.zeros((n, 2), dtype=bool),
            "seconds": np.tile([0.0, 0.01], (n, 1)),
            "cpu_seconds": np.tile([0.0, 0.01], (n, 1)),
        }

    fake_mod = types.SimpleNamespace(
        RustAgent=_FakeRustAgent,
        play_batch_vr=_fake_play_batch_vr,
    )
    monkeypatch.setitem(sys.modules, "puretd_rs", fake_mod)

    seed_base = "0123456789abcdef0123456789abcdef"
    a1_w, a2_w, eq, per_game, extremes, diag = PM._play_matches_parallel_ex(
        PROD_PROB5, SMALL_PROB5, 6, 4,
        cubeless_money=True, paired_dice=True,
        rust_api=True, plies1=1, plies2=0,
        _seed_base=seed_base,
    )
    assert (a1_w, a2_w, eq) == (3, 3, 3)
    assert per_game == [2, -1, 2, -1, 2, -1]
    assert extremes == []
    assert diag["seed_base"] == seed_base
    assert diag["pair_id"] == [0, 0, 1, 1, 2, 2]
    assert diag["a1_is_white"] == [True, False, True, False, True, False]
    assert diag["n_rolls"] == [25] * 6
    assert len(batch_calls) == 1
    assert batch_calls[0][3]["threads"] == 4
    assert batch_calls[0][3]["plies1"] == 1 and batch_calls[0][3]["plies2"] == 0
    assert batch_calls[0][2] == [PM.pair_seed(seed_base, p) & 0xFFFFFFFFFFFFFFFF for p in range(3)]
    assert len(closed) == 2

    # Unpaired independent games also route in-process without Pool.
    a1_u, a2_u, eq_u, pg_u, ext_u, diag_u = PM._play_matches_parallel_ex(
        PROD_PROB5, PROD_PROB5, 5, 3,
        cubeless_money=True, paired_dice=False,
        rust_api=True, plies1=0, plies2=0,
    )
    assert len(pg_u) == 5
    assert a1_u + a2_u == 5
    assert eq_u == sum(pg_u)
    assert ext_u == [] and diag_u is None
    assert len(batch_calls) == 2
    # Identical model+settings reuses a single RustAgent instance!
    assert batch_calls[1][0] is batch_calls[1][1]
    assert batch_calls[1][3]["threads"] == 3


def test_play_models_rust_preexport_when_spawning_mixed_workers(tmp_path):
    """When workers must be spawned (e.g. mixed external opponent), _preexport_rust_side
    exports .pt -> .bin ONCE into bin_dir and caches duplicate paths."""
    cache = {}
    out1 = PM._preexport_rust_side(PROD_PROB5, "model", out_dir=str(tmp_path), cache=cache)
    out2 = PM._preexport_rust_side(f"janowski:{PROD_PROB5}", "janowski", out_dir=str(tmp_path), cache=cache)
    out3 = PM._preexport_rust_side(f"bo:{PROD_CUBEFUL}", "bo", out_dir=str(tmp_path), cache=cache)
    out_ext = PM._preexport_rust_side("gnubg-ext", "gnubg-ext", out_dir=str(tmp_path), cache=cache)

    assert out1.endswith(".bin") and Path(out1).is_file()
    assert out2 == f"janowski:{out1}"  # reused cached export!
    assert out3.startswith("bo:") and out3.endswith(".bin") and Path(out3[3:]).is_file()
    assert out_ext == "gnubg-ext"
    assert len(list(tmp_path.glob("*.bin"))) == 2


def test_play_models_rust_inproc_real_0ulp_parity(monkeypatch):
    """Real puretd_rs test: play_models --rust-api paired_dice workers=1 vs 4 is
    0-ULP bit-exact and never spawns a multiprocessing Pool."""
    pytest.importorskip("puretd_rs")

    def _forbid_mp(*a, **k):
        raise AssertionError("multiprocessing Pool should not be used for native Rust H2H")

    monkeypatch.setattr(PM.mp, "get_context", _forbid_mp)

    seed_base = "fedcba9876543210fedcba9876543210"
    r1 = PM._play_matches_parallel_ex(
        PROD_CUBEFUL, SMALL_CUBEFUL, 8, 1,
        cubeful=True, jacoby=True, paired_dice=True,
        rust_api=True, plies1=0, plies2=0,
        rust_threads=1, rust_cache_mb=4, _seed_base=seed_base,
    )
    r4 = PM._play_matches_parallel_ex(
        PROD_CUBEFUL, SMALL_CUBEFUL, 8, 4,
        cubeful=True, jacoby=True, paired_dice=True,
        rust_api=True, plies1=0, plies2=0,
        rust_threads=1, rust_cache_mb=4, _seed_base=seed_base,
    )
    assert r1 == r4
    assert r4[5]["pair_id"] == [0, 0, 1, 1, 2, 2, 3, 3]


# ── 3. P9: VECLIB_MAXIMUM_THREADS env defaults ───────────────────────────────


def test_veclib_maximum_threads_defaults_in_fresh_subprocesses():
    clean_env = {k: v for k, v in os.environ.items()
                 if k not in ("VECLIB_MAXIMUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}

    # 1. play_models.py import sets VECLIB_MAXIMUM_THREADS=1 via setdefault
    r_pm = subprocess.run(
        [sys.executable, "-c",
         f"import os, sys; sys.path.insert(0, {str(ROOT)!r}); import play_models; "
         "print(os.environ.get('VECLIB_MAXIMUM_THREADS'), os.environ.get('OMP_NUM_THREADS'))"],
        env=clean_env, capture_output=True, text=True, check=True,
    )
    assert r_pm.stdout.strip() == "1 1"

    # Explicit override must be respected (setdefault, not overwrite)
    ov_env = {**clean_env, "VECLIB_MAXIMUM_THREADS": "2"}
    r_pm_ov = subprocess.run(
        [sys.executable, "-c",
         f"import os, sys; sys.path.insert(0, {str(ROOT)!r}); import play_models; "
         "print(os.environ.get('VECLIB_MAXIMUM_THREADS'))"],
        env=ov_env, capture_output=True, text=True, check=True,
    )
    assert r_pm_ov.stdout.strip() == "2"

    # 2. conftest.py sets VECLIB_MAXIMUM_THREADS=4 via setdefault
    r_cf = subprocess.run(
        [sys.executable, "-c",
         f"import os, sys; sys.path.insert(0, {str(ROOT)!r}); import conftest; "
         "print(os.environ.get('VECLIB_MAXIMUM_THREADS'))"],
        env=clean_env, capture_output=True, text=True, check=True,
    )
    assert r_cf.stdout.strip() == "4"


# ── 4. P9: gpu_context.py & bench_common.py macOS probes/QoS ─────────────────


def test_gpu_context_physical_and_p_cores(monkeypatch):
    if sys.platform == "darwin":
        phys = gpu_context.physical_cores()
        pc = gpu_context.p_cores()
        assert phys >= 1
        assert 1 <= pc <= phys
        # Verify sysctl values directly on Apple Silicon
        expected_phys = int(subprocess.check_output(["sysctl", "-n", "hw.physicalcpu"], text=True).strip())
        assert phys == expected_phys

    # Mocked sysctl probe verifies Darwin path and fallback cleanly
    monkeypatch.setattr(gpu_context.sys, "platform", "darwin")
    monkeypatch.setattr(gpu_context, "_SYSCTL_CACHE", {"hw.physicalcpu": 14, "hw.perflevel0.physicalcpu": 10})
    monkeypatch.setattr(gpu_context.os, "cpu_count", lambda: 14)
    monkeypatch.setattr(gpu_context.os, "sched_getaffinity", lambda _pid: set(range(14)), raising=False)
    assert gpu_context.physical_cores() == 14
    assert gpu_context.p_cores() == 10


def test_bench_common_macos_qos_and_veclib():
    pytest.importorskip("torch")
    clean_env = {k: v for k, v in os.environ.items()
                 if k not in ("VECLIB_MAXIMUM_THREADS", "BENCH_NO_PIN", "BENCH_CORE")}
    r = subprocess.run(
        [sys.executable, "-c",
         f"import os, sys; sys.path.insert(0, {str(ROOT / 'experiments' / 'benchmarks')!r}); "
         "import bench_common as bc; "
         "print(os.environ.get('VECLIB_MAXIMUM_THREADS'), bc._set_macos_qos_user_initiated())"],
        env=clean_env, capture_output=True, text=True, check=True,
    )
    out = r.stdout.strip().split()
    assert out[0] == "1"
    if sys.platform == "darwin":
        assert out[1] == "True"
        assert "QOS_CLASS_USER_INITIATED" in r.stderr


# ── 5. P9: Dashboard env allowlist, wide-net workers, auto_eval QoS & cap ────


def test_dashboard_allowed_env_keys_and_veclib_injection():
    expected_new = {
        "VECLIB_MAXIMUM_THREADS",
        "RAYON_NUM_THREADS",
        "BG_ROUND_TIMING",
        "BG_ROUND_PHASES",
        "BG_EVAL_QOS",
        "BG_MLX_CACHE_LIMIT_MB",
        "BG_MLX_SUPERSTEP_K",
    }
    assert expected_new <= ALLOWED_ENV_KEYS

    payload = {
        "tool": "train_batch",
        "game_mode": "cubeful-money",
        "hidden": [512, 512, 256, 256],
        "workers": 8,
        "env_overrides": {
            "BG_ROUND_TIMING": "1",
            "BG_ROUND_PHASES": "1",
            "BG_MLX_SUPERSTEP_K": "8",
            "BG_MLX_CACHE_LIMIT_MB": "2048",
            "RAYON_NUM_THREADS": "10",
            "DISALLOWED_KEY": "evil",
        },
    }
    rejected = estimate_job(ROOT, payload)
    assert not rejected["ok"] and not rejected["argv"] and not rejected["env"]
    del payload["env_overrides"]["DISALLOWED_KEY"]
    est = estimate_job(ROOT, payload)
    assert est["ok"] is True
    assert est["env"]["VECLIB_MAXIMUM_THREADS"] == "1"
    assert est["env"]["BG_ROUND_TIMING"] == "1"
    assert est["env"]["BG_ROUND_PHASES"] == "1"
    assert est["env"]["BG_MLX_SUPERSTEP_K"] == "8"
    assert est["env"]["BG_MLX_CACHE_LIMIT_MB"] == "2048"
    assert est["env"]["RAYON_NUM_THREADS"] == "10"
    assert "DISALLOWED_KEY" not in est["env"]


def test_dashboard_wide_net_and_cblas_worker_defaults(monkeypatch):
    monkeypatch.setattr("tools.dashboard.registry._host_core_counts", lambda: (10, 14))

    # Small 4L neon -> all 14 cores
    assert recommended_collect_workers(200, [512, 512, 256, 256], 1, backend="neon", oneply=False, device="mlx") == 14
    assert recommended_collect_workers(200, [512, 512, 256, 256], 1, backend="neon", oneply=True, device="mlx") == 14

    # Wide 5L-wide (> 3 MB weights) -> P-cores (9 for 0-ply MLX, 10 for 1-ply)
    assert recommended_collect_workers(200, [768, 768, 512, 256, 256], 1, backend="neon", oneply=False, device="mlx") == 9
    assert recommended_collect_workers(200, [768, 768, 512, 256, 256], 1, backend="neon", oneply=True, device="mlx") == 10

    # 1024-wide (> 6 MB weights) -> 9 P-cores
    assert recommended_collect_workers(200, [1024, 1024, 512, 256, 256], 1, backend="neon", oneply=True, device="mlx") == 9

    # cblas backend -> P-cores even for 4L
    assert recommended_collect_workers(200, [512, 512, 256, 256], 1, backend="cblas", oneply=False, device="mlx") == 9
    assert recommended_collect_workers(200, [512, 512, 256, 256], 1, backend="cblas", oneply=True, device="mlx") == 10

    # Verify estimate_job uses topology-aware default when workers omitted
    est_5lw = estimate_job(ROOT, {
        "tool": "train_batch",
        "game_mode": "cubeful-money",
        "hidden": [768, 768, 512, 256, 256],
        "oneply": False,
        "device": "mlx",
    })
    assert "--workers" in est_5lw["argv"]
    assert est_5lw["argv"][est_5lw["argv"].index("--workers") + 1] == "9"

    est_4l = estimate_job(ROOT, {
        "tool": "train_batch",
        "game_mode": "cubeful-money",
        "hidden": [512, 512, 256, 256],
        "oneply": False,
        "device": "mlx",
    })
    assert est_4l["argv"][est_4l["argv"].index("--workers") + 1] == "14"

    # Verify pipeline & advisor reflect P-core recommendations for 5L-wide and 14 for 4L
    sys_checks = {"venv": {"ok": True}, "libpuretd_neon": {"ok": True}, "bearoff_db": {"ok": True}}
    pipe = build_pipeline(ROOT, runs=[], system_checks=sys_checks)
    stages = {s["id"]: s for s in pipe["tracks"]["cubeful-money"]["stages"]}
    assert stages["phase0_polish_4l"]["composer_preset"]["workers"] == 14
    assert stages["phase1_expand_5lw"]["composer_preset"]["workers"] == 9
    assert stages["phase1_1ply_5lw"]["composer_preset"]["workers"] == 10
    assert stages["phase2_exit_polish_r1"]["composer_preset"]["workers"] == 10

    adv = build_advisor(ROOT, models=[], runs_data={"runs": []})
    l2_item = next(it for it in adv["items"] if it["id"] == "l2_headroom")
    assert l2_item["composer_action"]["payload"]["workers"] == 9


def test_dashboard_auto_eval_qos_worker_cap_and_mlx_cache_limit(tmp_path, dashboard_reservation):
    """When training triggers auto_eval while active:
    1. auto_eval receives BG_EVAL_QOS=utility and VECLIB_MAXIMUM_THREADS=1.
    2. auto_eval workers are capped at <= AUTO_EVAL_CONCURRENT_MAX_WORKERS (4) even if 12 requested.
    3. Training job with auto_eval configured receives BG_MLX_CACHE_LIMIT_MB.
    """
    (tmp_path / "working_models").mkdir()
    (tmp_path / "best_models").mkdir()
    (tmp_path / "experiments" / "head_to_head").mkdir(parents=True)
    (tmp_path / "best_models" / "ref.pt").write_bytes(b"ref")

    (tmp_path / "train_batch.py").write_text(
        """
import json, os, pathlib, time
m = pathlib.Path(os.environ["BG_METRICS_LOG"])
pathlib.Path("working_models/train_env.json").write_text(json.dumps({
    "BG_MLX_CACHE_LIMIT_MB": os.environ.get("BG_MLX_CACHE_LIMIT_MB"),
    "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
}), encoding="utf-8")
ckpt = pathlib.Path("working_models/auto_cap_ep1000.pt")
ckpt.write_bytes(b"ckpt-weights")
with m.open("a", encoding="utf-8") as f:
    f.write(json.dumps({"event": "run_start", "tool": "train_batch", "total_episodes": 2000}) + "\\n")
    f.write(json.dumps({"event": "checkpoint", "path": "working_models/auto_cap_ep1000.pt", "episodes": 1000, "round": 1, "kind": "periodic"}) + "\\n")
time.sleep(0.8)
with m.open("a", encoding="utf-8") as f:
    f.write(json.dumps({"event": "run_end", "status": "completed", "episodes_done": 2000}) + "\\n")
""",
        encoding="utf-8",
    )
    (tmp_path / "experiments" / "head_to_head" / "variance.py").write_text(
        """
import json, os, pathlib, sys
pathlib.Path("working_models/eval_probe.json").write_text(json.dumps({
    "argv": sys.argv[1:],
    "BG_EVAL_QOS": os.environ.get("BG_EVAL_QOS"),
    "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
}), encoding="utf-8")
""",
        encoding="utf-8",
    )

    jm = JobManager(tmp_path, EventBroadcaster())
    try:
        st, res = jm.start_job({
            "reservation": dashboard_reservation,
            "tool": "train_batch",
            "game_mode": "cubeful-money",
            "hidden": [512, 512, 256, 256],
            "episodes": 2000,
            "workers": 4,
            "device": "mlx",
            "auto_eval_ref": "best_models/ref.pt",
            "auto_eval_pairs": 500,
            "auto_eval_workers": 12,  # must be capped to 4 while training is active!
            "caffeinate": False,
            "run_id": "train_qos_cap",
        })
        assert st == 201 and res["ok"] is True
        assert res["env"]["BG_MLX_CACHE_LIMIT_MB"] == str(DEFAULT_CORUN_MLX_CACHE_LIMIT_MB)

        probe = tmp_path / "working_models" / "eval_probe.json"
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if probe.is_file():
                snap = jm.snapshot()
                eval_ids = snap["train_qos_cap"].get("auto_eval_jobs") or []
                if eval_ids and snap[eval_ids[0]]["status"] == "completed":
                    break
            time.sleep(0.05)

        assert probe.is_file(), "auto_eval did not execute"
        eval_data = json.loads(probe.read_text(encoding="utf-8"))
        assert eval_data["BG_EVAL_QOS"] == "utility"
        assert eval_data["VECLIB_MAXIMUM_THREADS"] == "1"
        argv = eval_data["argv"]
        w_val = int(argv[argv.index("--workers") + 1])
        assert w_val == AUTO_EVAL_CONCURRENT_MAX_WORKERS

        train_env = json.loads((tmp_path / "working_models" / "train_env.json").read_text(encoding="utf-8"))
        assert train_env["BG_MLX_CACHE_LIMIT_MB"] == str(DEFAULT_CORUN_MLX_CACHE_LIMIT_MB)
        assert train_env["VECLIB_MAXIMUM_THREADS"] == "1"
    finally:
        jm.shutdown()


# ── 6. P9: tools/collect_positions.py single-round & progressive assembly ────


def test_collect_positions_assemble_and_free():
    # Empty
    e = CP._assemble_and_free([], (4,), np.float32)
    assert e.shape == (0, 4) and e.dtype == np.float32

    # Single chunk: zero-copy / contiguous
    a0 = np.arange(12, dtype=np.float32).reshape(3, 4)
    chunks_1 = [a0]
    out1 = CP._assemble_and_free(chunks_1, (4,), np.float32)
    assert chunks_1 == []
    np.testing.assert_array_equal(out1, a0)

    # Multi-chunk: matches concatenate and clears source list
    a1 = np.arange(8, dtype=np.float32).reshape(2, 4)
    a2 = np.arange(8, 20, dtype=np.float32).reshape(3, 4)
    chunks_m = [a1, None, np.empty((0, 4), np.float32), a2]
    outm = CP._assemble_and_free(chunks_m, (4,), np.float32)
    assert chunks_m == []
    np.testing.assert_array_equal(outm, np.concatenate([a1, a2], axis=0))


def test_collect_positions_single_round_no_wave_barrier(monkeypatch, tmp_path):
    """_collect_via_c with workers > 1 submits ONE single dynamic round across
    all games (no per-wave barrier loop) and drops tgt when want_targets=False."""
    pytest.importorskip("torch")
    from concurrent.futures import Future
    import export_weights
    from puretd.training import threaded_collect
    from tools.metrics_log import MetricsLogger

    submit_calls = []

    class _FakeTC:
        def __init__(self, workers, backend, arena_slots=2):
            assert arena_slots == 1

        def submit_round(self, bin_path, batch, rng, **kw):
            submit_calls.append(batch)
            futs = []
            for k in range(3):
                f = Future()
                enc = np.full((5, 200), float(k + 1), dtype=np.float32)
                tgt = np.full((5,), float(k + 10), dtype=np.float32)
                f.set_result((enc, tgt, 0))
                futs.append(f)
            return types.SimpleNamespace(_futures=futs, _cleanup=lambda: None)

        def close(self):
            pass

    monkeypatch.setattr(export_weights, "export_live", lambda net, p: Path(p).write_bytes(b"bin"))
    monkeypatch.setattr(threaded_collect, "ThreadedCollector", _FakeTC)

    net = types.SimpleNamespace(input_size=200)
    mlog = MetricsLogger(str(tmp_path / "m.jsonl"), tool="collect_positions")
    try:
        enc, tgt, n_disc, n_kept = CP._collect_via_c(
            net, "cubeful-money", 10_000, 4, 7, True, "neon", mlog, time.perf_counter(),
            want_targets=False,
        )
    finally:
        mlog.close()

    # Single dynamic round for all 10,000 games (no multi-wave barriers!)
    assert submit_calls == [10_000]
    assert enc.shape == (15, 200)
    assert tgt.shape == (0,)  # targets dropped when want_targets=False
    assert n_disc == 0 and n_kept == 10_000
    # Deterministic chunk submission order preserved
    assert np.all(enc[:5] == 1.0) and np.all(enc[5:10] == 2.0) and np.all(enc[10:15] == 3.0)
    recs = [json.loads(line) for line in (tmp_path / "m.jsonl").read_text().splitlines()]
    assert any(r["event"] == "progress" and r["items"] == 10_000 for r in recs)


def test_collect_positions_python_multiworker_dynamic_chunks(tmp_path):
    """Multi-worker Python collection runs cleanly with --python-collect and
    produces valid arrays both with and without --targets."""
    pytest.importorskip("torch")
    from model import TDNetwork

    net = TDNetwork(hidden_sizes=[8], input_size=200, output_mode="equity",
                    encoder_name="cubeful_perspective196")
    model_p = tmp_path / "m.pt"
    net.save(str(model_p))

    out_no_tgt = tmp_path / "bank_no_tgt.npz"
    CP.main([
        "--model", str(model_p), "--games", "4", "--workers", "2", "--seed", "11",
        "--python-collect", "--out", str(out_no_tgt),
    ])
    with np.load(out_no_tgt) as d:
        assert "enc" in d and "tgt" not in d
        assert d["enc"].shape[1] == 200 and len(d["enc"]) > 0

    out_tgt = tmp_path / "bank_tgt.npz"
    CP.main([
        "--model", str(model_p), "--games", "4", "--workers", "2", "--seed", "11",
        "--python-collect", "--targets", "--out", str(out_tgt),
    ])
    with np.load(out_tgt) as d:
        assert "enc" in d and "tgt" in d
        assert len(d["tgt"]) == len(d["enc"])
