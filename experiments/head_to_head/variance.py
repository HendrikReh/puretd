"""Luck-adjusted money-game head-to-head: paired dice plus a fixed
reference net's per-roll luck correction.

Each game is played twice on identical dice, with and without the
correction, and both paths are timed. The replay checks that the
correction leaves outcome and RNG state unchanged. The luck terms are
verified by tests/test_variance_reduction.py, and each summary reports
their mean and z-score (`luck_centering`). Raw data and metadata are
saved in a format separate from run.py's. No coefficient is fitted:
--beta is fixed before a run.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
import ctypes
from datetime import datetime, timezone
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
from tools.metrics_log import MetricsLogger


def _default_backend() -> str:
    """Default to native Apple Silicon NEON when libpuretd_neon.so is built, else simd."""
    if (
        sys.platform == "darwin"
        and platform.machine().lower() in ("arm64", "aarch64")
        and (ROOT / "c_api" / "libpuretd_neon.so").exists()
    ):
        return "neon"
    return "simd"

DEFAULT_4L = ROOT / "best_models/cubeless_prob5_512_512_256_256.pt"
DEFAULT_3L = ROOT / "best_models/experimental/small_models/cubeless_prob5_512_512_256.pt"
DEFAULT_CF_4L = ROOT / "best_models/cubeful_money_512_512_256_256.pt"
DEFAULT_CF_3L = ROOT / "best_models/experimental/small_models/cubeful_money_512_512_256.pt"
SCHEMA = "puretd-money-vr-v2"
SEED_NAMESPACE = "puretd-cubeless-vr-v1"  # fixed, so saved pair IDs replay
_ENGINES = None
_EXTERNAL_RUNNER = None
_RUST_RUNNER = None
_SINGLE_PASS = False


def pair_seed(seed, pair_id):
    """Versioned seed mapping, independent of workers and chunk boundaries."""
    return int.from_bytes(hashlib.sha256(
        f"{SEED_NAMESPACE}:{seed}:{pair_id}".encode("ascii")).digest()[:8], "little")


def _init_worker(paths, backend, every, cubeful=False, jacoby=True, gnubg_plies=0,
                 native_plies=(0, 0), root_filter=0.0, single_pass=False,
                 rust_preset=None, rust_threads=1, rust_cache_mb=16):
    """`native_plies`: the search depth (0, 1, or 2 under rust) of each native player.
    `root_filter`: their 1-ply root filter (PURETD_ROOT_FILTER), as on
    run.py's C API path. The reference is never filtered."""
    global _ENGINES, _EXTERNAL_RUNNER, _RUST_RUNNER, _SINGLE_PASS
    from experiments.head_to_head.variance_external import GNUBG_SIDES, ExternalRunner, RustRunner
    _EXTERNAL_RUNNER = None
    _RUST_RUNNER = None
    _SINGLE_PASS = bool(single_pass)
    if backend == "rust":
        _RUST_RUNNER = RustRunner(
            paths, every, cubeful, jacoby, gnubg_plies, native_plies, root_filter,
            single_pass=single_pass, rust_preset=rust_preset,
            rust_threads=rust_threads, rust_cache_mb=rust_cache_mb,
        )
        return
    if any(p in GNUBG_SIDES for p in paths[:2]):
        _EXTERNAL_RUNNER = ExternalRunner(paths, backend, every, cubeful, jacoby, gnubg_plies,
                                          native_plies, root_filter, single_pass=single_pass)
        return
    from c_api.puretd_py import Engine
    engines = [Engine(p, backend=backend) for p in paths]
    for e in engines[:2]:
        e.set_root_filter(root_filter)
    _ENGINES = (*engines, every, cubeful, jacoby, tuple(native_plies))


def _chunk_native(args, engines_tuple, single_pass, cpu_clock=time.process_time):
    from c_api.puretd_py import Rng, game_opts, play_game
    a, b, ref, every, cubeful, jacoby, native_plies = engines_tuple
    seed, start, count = args
    raw = np.empty((count, 2))
    luck = np.empty_like(raw)
    turns = np.empty((count, 2), dtype=np.int32)
    corrected = np.empty_like(turns)
    cube_value = np.empty_like(turns)
    ended_by_drop = np.empty((count, 2), dtype=bool)
    seconds = np.zeros((count, 2))  # ordinary, corrected (sum of both legs)
    cpu_seconds = np.zeros_like(seconds)
    # Leg 0 has side1 as White, leg 1 as Black.
    leg_opts = [game_opts(cubeful=cubeful, jacoby=jacoby, plies_white=pw, plies_black=pb)
                for pw, pb in (native_plies, native_plies[::-1])]
    for i, pid in enumerate(range(start, start + count)):
        for leg, (white, black) in enumerate(((a, b), (b, a))):
            opts = leg_opts[leg]
            if single_pass:
                rng = Rng(pair_seed(seed, pid), a.backend)
                t0, c0 = time.perf_counter(), cpu_clock()
                vr, _ = play_game(white, black, opts, rng,
                                  reference=ref, vr_every=every)
                cpu_seconds[i, 1] += cpu_clock() - c0
                seconds[i, 1] += time.perf_counter() - t0
                base = vr
            else:
                outcomes, states = {}, {}
                # Alternate timing order to limit systematic warm-cache effects.
                for mode in ((0, 1) if (pid + leg) % 2 == 0 else (1, 0)):
                    rng = Rng(pair_seed(seed, pid), a.backend)
                    t0, c0 = time.perf_counter(), cpu_clock()
                    res, _ = play_game(white, black, opts, rng,
                                       reference=ref if mode else None, vr_every=every)
                    cpu_seconds[i, mode] += cpu_clock() - c0
                    seconds[i, mode] += time.perf_counter() - t0
                    outcomes[mode], states[mode] = res, rng.getstate()
                base, vr = outcomes[0], outcomes[1]
                if any(vr[k] != v for k, v in base.items()) or states[0] != states[1]:
                    raise RuntimeError(f"correction changed play/dice at pair {pid}, leg {leg}")
            sign = 1 if leg == 0 else -1
            raw[i, leg] = (sign * (1 if base["winner"] == 0 else -1)
                          * base["result"] * base["cube_value"])
            luck[i, leg] = sign * vr["luck_white"]
            turns[i, leg] = base["n_turns"]
            corrected[i, leg] = vr["n_corrected"]
            cube_value[i, leg] = base["cube_value"]
            ended_by_drop[i, leg] = base["ended_by_drop"]
    return start, dict(raw=raw, luck=luck, turns=turns, corrected=corrected,
                       seconds=seconds, cpu_seconds=cpu_seconds,
                       cube_value=cube_value, ended_by_drop=ended_by_drop)


def _chunk(args):
    if _RUST_RUNNER is not None:
        return _RUST_RUNNER.chunk(args, pair_seed)
    if _EXTERNAL_RUNNER is not None:
        return _EXTERNAL_RUNNER.chunk(args, pair_seed)
    return _chunk_native(args, _ENGINES, _SINGLE_PASS, cpu_clock=time.process_time)


# macOS pthread QoS classes (<sys/qos.h>) for in-process evaluation threads.
_QOS_CLASS_USER_INITIATED = 0x19
_QOS_CLASS_DEFAULT = 0x15
_QOS_CLASS_UTILITY = 0x11
_QOS_CLASS_BACKGROUND = 0x09

_QOS_FN_LOCK = threading.Lock()
_QOS_FN = None
_QOS_FN_PROBED = False


def _get_macos_qos_fn():
    global _QOS_FN, _QOS_FN_PROBED
    if _QOS_FN_PROBED:
        return _QOS_FN
    with _QOS_FN_LOCK:
        if _QOS_FN_PROBED:
            return _QOS_FN
        if sys.platform == "darwin":
            for lib_name in ("/usr/lib/libSystem.B.dylib", None):
                try:
                    lib = ctypes.CDLL(lib_name)
                    fn = lib.pthread_set_qos_class_self_np
                    fn.argtypes = [ctypes.c_uint, ctypes.c_int]
                    fn.restype = ctypes.c_int
                    _QOS_FN = fn
                    break
                except (OSError, AttributeError):
                    continue
        _QOS_FN_PROBED = True
        return _QOS_FN


def _resolve_eval_qos_class() -> int:
    raw = os.environ.get("BG_EVAL_QOS", "").strip().lower()
    if raw == "utility":
        return _QOS_CLASS_UTILITY
    if raw == "background":
        return _QOS_CLASS_BACKGROUND
    if raw == "default":
        return _QOS_CLASS_DEFAULT
    return _QOS_CLASS_USER_INITIATED


def _apply_eval_thread_qos() -> bool:
    """Apply macOS QoS class (USER_INITIATED default, UTILITY when BG_EVAL_QOS=utility)."""
    fn = _get_macos_qos_fn()
    if fn is None:
        return False
    try:
        return int(fn(_resolve_eval_qos_class(), 0)) == 0
    except OSError:
        return False


class _ThreadedNeonRunner:
    """In-process ThreadPoolExecutor runner for --backend neon and --backend cblas.

    Each worker thread owns its own thread-confined C ``Engine`` instances
    while sharing one immutable weight cache (``Arc<Model>`` in
    ``rust/puretd-capi-neon`` or refcounted ``cblas_weights`` + single-threaded
    Accelerate in ``c_api/backend_cblas.c``), keeping weights in shared L2.
    """

    def __init__(self, bins, backend, every, cubeful, jacoby, native_plies,
                 root_filter, single_pass):
        from c_api.puretd_py import Engine, load_lib
        self.bins = tuple(bins)
        self.backend = backend
        self.every = every
        self.cubeful = cubeful
        self.jacoby = jacoby
        self.native_plies = tuple(native_plies)
        self.root_filter = root_filter
        self.single_pass = bool(single_pass)
        load_lib(backend)
        self._tls = threading.local()
        self._lock = threading.Lock()
        self._created: list[Engine] = []
        # Pre-populate the process-wide Arc<Model> cache on the main thread
        # before any worker threads open the weight files concurrently.
        self._warm: list[Engine] = [Engine(p, backend) for p in dict.fromkeys(self.bins)]

    def _get_engines(self):
        engs = getattr(self._tls, "engines", None)
        if engs is not None:
            return engs
        from c_api.puretd_py import Engine
        opened = [Engine(p, self.backend) for p in self.bins]
        for e in opened[:2]:
            e.set_root_filter(self.root_filter)
        with self._lock:
            self._created.extend(opened)
        engs = (*opened, self.every, self.cubeful, self.jacoby, self.native_plies)
        self._tls.engines = engs
        return engs

    def chunk(self, args):
        return _chunk_native(
            args, self._get_engines(), self.single_pass, cpu_clock=time.thread_time
        )

    def close(self):
        with self._lock:
            to_close = list(self._created)
            self._created.clear()
        to_close.extend(self._warm)
        self._warm.clear()
        for e in to_close:
            try:
                e.close()
            except Exception:
                pass


def _export_bin_fast(path: str, cache: dict[str, str] | None = None) -> str:
    """Export a .pt checkpoint to BGNV .bin without importing torch when possible."""
    if path.endswith(".bin"):
        return path
    if cache is not None and path in cache:
        return cache[path]
    from c_api.puretd_py import _private_export_path, export_bin
    try:
        from tools.export_bgnv_stdlib import export_pt_to_bgnv
        out_path = _private_export_path(Path(path).stem)
        export_pt_to_bgnv(path, out_path)
    except Exception:
        out_path = export_bin(path)
    if cache is not None:
        cache[path] = out_path
    return out_path


def _estimate(x):
    mean = float(np.mean(x))
    var = float(np.var(x, ddof=1))
    se = math.sqrt(var / len(x))
    return dict(mean_mEq=1000 * mean, se_mEq=1000 * se,
                ci95_mEq=[1000 * (mean - 1.96 * se), 1000 * (mean + 1.96 * se)],
                pair_variance=var)


def luck_estimates(raw, luck, beta=1.0, payoff_cap=None):
    """Fixed-beta raw and adjusted estimates over pairs, without timings.

    `raw` and `luck` have shape (n_pairs, 2) from side1's view. Leg 0 has
    side1 as White and leg 1 as Black. `payoff_cap` clips the payoff Y
    before the centered control is subtracted, never the adjusted
    observation. It changes the estimated target, not the cube rules of
    the played games.
    """
    if not math.isfinite(beta):
        raise ValueError("beta must be finite and fixed before confirmation")
    raw, luck = np.asarray(raw), np.asarray(luck)
    if raw.ndim != 2 or raw.shape[1] != 2 or len(raw) < 2 or luck.shape != raw.shape:
        raise ValueError("raw and luck must have matching (n_pairs >= 2, 2) shapes")
    if not np.isfinite(raw).all() or not np.isfinite(luck).all():
        raise ValueError("nonfinite payoff/correction")
    if payoff_cap is not None and (not math.isfinite(payoff_cap) or payoff_cap <= 0):
        raise ValueError("payoff_cap must be finite and positive")
    target = raw if payoff_cap is None else np.clip(raw, -payoff_cap, payoff_cap)
    y, c = target.mean(axis=1), luck.mean(axis=1)
    adjusted = y - beta * c
    r, z = _estimate(y), _estimate(adjusted)
    factor = r["pair_variance"] / z["pair_variance"] if z["pair_variance"] > 0 else None
    # Centered luck has mean zero, so |z| well above 3 indicates a bug.
    cz = _estimate(c)
    leg_mean, leg_se = luck.mean(axis=0), luck.std(axis=0, ddof=1) / math.sqrt(len(luck))
    centering = dict(pair_z=cz["mean_mEq"] / cz["se_mEq"] if cz["se_mEq"] > 0 else None,
                     leg_mean_mEq=(1000 * leg_mean).tolist(),
                     leg_z=[float(m / s) if s > 0 else None for m, s in zip(leg_mean, leg_se)])
    corr = float(np.corrcoef(y, c)[0, 1]) if np.var(y) > 0 and np.var(c) > 0 else None
    return dict(
        pairs=len(y), games=raw.size, beta=beta, payoff_cap=payoff_cap, raw=r, adjusted=z,
        correction=cz, luck_centering=centering, raw_correction_correlation=corr,
        variance_factor=factor,
        tails=dict(max_abs_payoff=float(np.max(np.abs(raw))),
                   games_over_128=int(np.sum(np.abs(raw) > 128)),
                   max_abs_correction=float(np.max(np.abs(luck))),
                   max_abs_adjusted=float(np.max(np.abs(target - beta * luck)))),
        ci_method="fixed-sample normal approximation over independent pair means",
    )


def summarize(data, beta=1.0, payoff_cap=None):
    """Fixed-beta estimates over pairs (:func:`luck_estimates`) plus the
    ordinary-versus-corrected timing comparison (or single-pass timings)."""
    est = luck_estimates(data["raw"], data["luck"], beta, payoff_cap)
    wall, cpu = np.sum(data["seconds"], axis=0), np.sum(data["cpu_seconds"], axis=0)
    single_pass = bool(wall[0] == 0.0 and cpu[0] == 0.0 and wall[1] > 0.0 and cpu[1] > 0.0)
    if not single_pass and (np.any(wall <= 0) or np.any(cpu <= 0)):
        raise ValueError("timings must be positive")
    factor = est["variance_factor"]
    out = {k: est[k] for k in ("pairs", "games", "beta", "payoff_cap", "raw", "adjusted",
                               "correction", "luck_centering", "raw_correction_correlation",
                               "variance_factor")}
    out.update(
        single_pass=single_pass,
        runtime_factor=(None if single_pass else float(wall[1] / wall[0])),
        time_to_precision_gain=(
            None if (single_pass or factor is None) else factor * float(wall[0] / wall[1])
        ),
        cpu_time_to_precision_gain=(
            None if (single_pass or factor is None) else factor * float(cpu[0] / cpu[1])
        ),
        summed_worker_seconds=dict(raw=float(wall[0]), corrected=float(wall[1])),
        cpu_seconds=dict(raw=float(cpu[0]), corrected=float(cpu[1])),
        corrected_turn_fraction=float(np.sum(data["corrected"]) / np.sum(data["turns"])),
        tails=est["tails"], ci_method=est["ci_method"],
    )
    return out


def load_runs(paths):
    """Pool compatible disjoint pair ranges, refusing accidental seed reuse."""
    arrays, first, seen = [], None, set()
    identity = ("schema", "side1_sha256", "side2_sha256", "reference_sha256",
                "backend", "backend_description", "every", "opening_correction",
                "game_mode", "jacoby", "plies", "engine_sha256", "bf16", "expand_dedup",
                "play_path", "external", "cpu_accounting", "cube_cap", "seed_namespace",
                "root_filter", "single_pass", "rust_preset", "janowski_opts")
    # An absent field reads as this value (runs saved before the field).
    absent = {"root_filter": 0.0, "single_pass": False, "rust_preset": None, "janowski_opts": None}
    for path in paths:
        with np.load(path, allow_pickle=False) as saved:
            meta = json.loads(str(saved["metadata"]))
            if meta.get("schema") not in (SCHEMA, "puretd-cubeless-vr-v1"):
                raise ValueError(f"unsupported variance data schema: {path}")
            if first is not None and any(meta.get(k, absent.get(k)) != first.get(k, absent.get(k))
                                         for k in identity):
                raise ValueError("cannot pool different models, evaluators, rules or implementations")
            first = first or meta
            d = {k: saved[k].copy() for k in
                 ("raw", "luck", "turns", "corrected", "seconds", "cpu_seconds")}
            for k in ("cube_value", "ended_by_drop", "gnubg_cube_clamps"):
                if k in saved:
                    d[k] = saved[k].copy()
            if arrays and d.keys() != arrays[0].keys():
                raise ValueError("cannot pool incompatible diagnostic fields")
            ids = saved["pair_id"].tolist()
            if len(ids) != len(d["raw"]):
                raise ValueError("pair ID count differs from observations")
            for pid in ids:
                key = (meta["seed"], pid)
                if key in seen:
                    raise ValueError(f"duplicate seed/pair: {key}")
                seen.add(key)
            arrays.append(d)
    if not arrays:
        raise ValueError("no runs supplied")
    return {k: np.concatenate([d[k] for d in arrays]) for k in arrays[0]}, first


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _source_commit():
    """A SOURCE_COMMIT marker stands in for Git on hosts that hold a
    source snapshot without history."""
    marker = ROOT / "SOURCE_COMMIT"
    if marker.exists():
        return marker.read_text().strip()
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def _spec_parts(spec):
    """Split optional side prefix ('janowski:' / 'bo:') from filesystem path."""
    for pfx in ("janowski:", "bo:"):
        if spec.startswith(pfx):
            return pfx, spec[len(pfx):]
    return "", spec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--side1", help="native model path, janowski:<path>, bo:<path> (with --backend rust), or gnubg-ext[-full|-rootfull]; default: production 4L")
    ap.add_argument("--side2", help="native model path, janowski:<path>, bo:<path> (with --backend rust), or gnubg-ext[-full|-rootfull]; default: trained 3L")
    ap.add_argument("--plies", type=int, default=0, help="GNU Backgammon depth (0..4)")
    ap.add_argument("--oneply1", action="store_true", help="native side1 plays at 1-ply")
    ap.add_argument("--oneply2", action="store_true", help="native side2 plays at 1-ply")
    ap.add_argument("--plies1", type=int, choices=(0, 1, 2), default=None,
                    help="native side1 depth (0, 1, or 2; 2 requires --backend rust)")
    ap.add_argument("--plies2", type=int, choices=(0, 1, 2), default=None,
                    help="native side2 depth (0, 1, or 2; 2 requires --backend rust)")
    ap.add_argument("--reference", help="default: production 4L for selected mode")
    ap.add_argument("--game-mode", choices=("cubeless-money", "cubeful-money"), default="cubeless-money")
    ap.add_argument("--jacoby", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--pairs", type=int, default=10000)
    ap.add_argument("--pair-start", type=int, default=0)
    ap.add_argument("--seed", type=int, default=20261024)
    ap.add_argument("--workers", type=int, default=None,
                    help="worker threads/processes (default: CPU count for --backend neon, 10 for --backend rust, 8 otherwise)")
    ap.add_argument("--chunk-pairs", type=int, default=50)
    ap.add_argument("--backend", default=_default_backend(),
                    choices=("neon", "simd", "ref", "cblas", "torch", "rust"))
    ap.add_argument("--single-pass", action="store_true",
                    help="play each game once with luck correction active (skip dual-replay timing check)")
    ap.add_argument("--rust-preset", choices=("analysis-1ply", "analysis-2ply", "play-2ply", "exact"),
                    default=None, help="Rust 2-ply MoveFilter preset (default: play-2ply)")
    ap.add_argument("--rust-threads", type=int, default=None,
                    help="per-worker rayon threads for --backend rust (default: 1 when workers > 1)")
    ap.add_argument("--rust-cache-mb", type=int, default=16,
                    help="per-worker transposition cache MiB for --backend rust (default: 16)")
    ap.add_argument("--every", type=int, default=1, help="correct every Nth post-opening turn")
    ap.add_argument("--beta", type=float, default=1.0, help="fixed coefficient, never fitted here")
    ap.add_argument("--out", type=Path, help="new .npz path; JSON summary saved alongside")
    ap.add_argument("--summarize", nargs="+", type=Path, help="summarize compatible saved runs")
    ap.add_argument("--metrics-log", default=None,
                    help="Path to write JSONL telemetry (or set BG_METRICS_LOG)")
    a = ap.parse_args(argv)
    if not math.isfinite(a.beta):
        ap.error("--beta must be finite")
    if a.summarize:
        data, meta = load_runs(a.summarize)
        result = summarize(data, a.beta)
        if meta["game_mode"] == "cubeful-money":
            result["capped128"] = summarize(data, a.beta, payoff_cap=128)
        if "gnubg_cube_clamps" in data:
            result["gnubg_cube_clamps"] = int(data["gnubg_cube_clamps"].sum())
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    use_rust = a.backend == "rust"
    if a.workers is None:
        if use_rust:
            a.workers = min(10, os.cpu_count() or 1)
        elif a.backend == "neon":
            a.workers = os.cpu_count() or 8
        else:
            a.workers = 8
    cubeful = a.game_mode == "cubeful-money"
    default4, default3 = (DEFAULT_CF_4L, DEFAULT_CF_3L) if cubeful else (DEFAULT_4L, DEFAULT_3L)
    a.side1, a.side2, a.reference = a.side1 or str(default4), a.side2 or str(default3), a.reference or str(default4)
    from experiments.head_to_head.variance_external import (
        GNUBG_SIDES, _fast_child_cpu_available, preflight,
    )
    has_external = any(p in GNUBG_SIDES for p in (a.side1, a.side2))
    if a.reference in GNUBG_SIDES:
        ap.error("--reference must be a native money model; GNU Backgammon is supported as a player")
    if not 0 <= a.plies <= 4 or (a.plies and not has_external):
        ap.error("--plies 0..4 sets GNU Backgammon depth and requires a gnubg-ext side when nonzero")
    native_plies = [
        (p if p is not None else int(flag))
        for p, flag in ((a.plies1, a.oneply1), (a.plies2, a.oneply2))
    ]
    if any(n >= 2 for n in native_plies) and not use_rust:
        ap.error("2-ply native sides require --backend rust")
    if any(n and p in GNUBG_SIDES for n, p in zip(native_plies, (a.side1, a.side2))):
        ap.error("--oneply1/--oneply2/--plies1/--plies2 set a native side's depth; use --plies for GNU Backgammon")
    if not use_rust and any(_spec_parts(s)[0] for s in (a.side1, a.side2, a.reference)):
        ap.error("janowski: and bo: sides require --backend rust")
    if not use_rust and (a.rust_preset is not None or a.rust_threads is not None):
        ap.error("--rust-preset / --rust-threads require --backend rust")
    rf_env = os.environ.get("PURETD_ROOT_FILTER", "").strip()
    root_filter = (float(rf_env) if rf_env else 0.0) if any(n == 1 for n in native_plies) else 0.0
    if root_filter < 0.0:
        ap.error("PURETD_ROOT_FILTER must be >= 0")
    if a.pairs < 2 or a.pair_start < 0 or a.seed < 0 or a.workers < 1 or a.chunk_pairs < 1:
        ap.error("need >=2 pairs, nonnegative seed/start and positive workers/chunk size")
    if not 1 <= a.every <= 2**31 - 1:
        ap.error("--every must be a positive C int")
    if a.out is None or a.out.suffix != ".npz":
        ap.error("--out must name a new .npz file")
    if a.out.exists() or a.out.with_suffix(".json").exists():
        ap.error("output already exists; use a fresh path or --summarize")
    external = None
    if has_external:
        try:
            external = preflight(a.plies)
        except (ValueError, RuntimeError, OSError) as exc:
            ap.error(str(exc))
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
    os.environ.setdefault("BGC_BF16", "0")

    torch_version = None
    if a.backend == "torch":
        import torch
        torch.set_num_threads(1)
        torch_version = torch.__version__

    rust_threads = a.rust_threads if a.rust_threads is not None else (1 if a.workers > 1 else None)
    rust_preset = a.rust_preset if a.rust_preset is not None else (
        "play-2ply" if (use_rust and any(n == 2 for n in native_plies)) else None
    )
    janowski_opts = None

    ext_darwin_cpu_acct = (
        "worker+gnubg-proc-pidinfo" if _fast_child_cpu_available() else "worker+gnubg-ps"
    )

    if use_rust:
        import puretd_rs
        from experiments.head_to_head.variance_external import _build_rust_side
        resolved = []
        bins = []
        for s in (a.side1, a.side2, a.reference):
            if s in GNUBG_SIDES:
                resolved.append(s)
                bins.append(s)
            else:
                pfx, raw_p = _spec_parts(s)
                abs_p = str(Path(raw_p).resolve())
                resolved.append(pfx + abs_p)
                bins.append(pfx + puretd_rs.export_bgnv_cached(abs_p))
        paths = resolved
        # Validate every Rust side & luck reference up front (CUBEFUL reference allowed for Janowski!).
        with ExitStack() as stack:
            ref_pfx, ref_bin = _spec_parts(bins[2])
            ref_ag = puretd_rs.RustAgent(
                ref_bin, plies=0, janowski=(ref_pfx == "janowski:"),
                bearoff=True if ref_pfx == "bo:" else None, threads=1, cache_mb=0,
            )
            stack.callback(ref_ag.close)
            valid_ref_kinds = ("cubeful", "prob5jan") if cubeful else ("equity", "prob5")
            if ref_ag.kind not in valid_ref_kinds:
                ap.error(f"luck reference kind {ref_ag.kind!r} does not match --game-mode {a.game_mode}")
            for side_b, nplies in zip(bins[:2], native_plies):
                if side_b in GNUBG_SIDES:
                    continue
                ag = _build_rust_side(
                    side_b, nplies, cubeful=cubeful, root_filter=root_filter,
                    preset=rust_preset, threads=1, cache_mb=1,
                )
                stack.callback(ag.close)
                valid_side_kinds = ("cubeful", "prob5jan") if cubeful else ("equity", "prob5")
                if ag.kind not in valid_side_kinds:
                    ap.error(f"side kind {ag.kind!r} does not match --game-mode {a.game_mode}")
            description = ref_ag.describe
        if any(s.startswith("janowski:") for s in paths):
            janowski_opts = dict(
                x=os.environ.get("JANOWSKI_X", "0.76"),
                no_fold=os.environ.get("JANOWSKI_NO_FOLD", "0"),
                no_fold_0ply=os.environ.get("JANOWSKI_NO_FOLD_0PLY", "0"),
                no_bearoff=os.environ.get("JANOWSKI_NO_BEAROFF", "0"),
                board_sanity=os.environ.get("JANOWSKI_BOARD_SANITY", "1"),
            )
        engine_sha = _sha(puretd_rs._puretd_rs.__file__)
        extra_sources = ("experiments/head_to_head/variance_external.py",) + (
            ("third_party_opponents/gnubg/gnubg_eval.py",
             "third_party_opponents/gnubg/gnubg_external.py") if has_external else ()
        )
        source_files = ("experiments/head_to_head/variance.py",
                        "rust/puretd-py/src/lib.rs",
                        "rust/puretd-py/python/puretd_rs/agent.py") + extra_sources
        play_path = (
            "rust-external-roll-hook" if has_external
            else ("rust-inproc-single-pass" if a.single_pass else "rust-inproc-dual-replay")
        )
        cpu_acct = (
            (ext_darwin_cpu_acct if sys.platform == "darwin" else "worker+per-mode-gnubg-proc-stat")
            if has_external else "worker-process"
        )
    else:
        from c_api.puretd_py import Engine, KIND_EQUITY, KIND_PROB5, KIND_CUBEFUL, ensure_lib
        lib = ensure_lib(a.backend)
        paths = [p if p in GNUBG_SIDES else str(Path(p).resolve())
                 for p in (a.side1, a.side2, a.reference)]
        # Export once in the parent (zero-torch stdlib exporter with export_bin fallback).
        export_cache: dict[str, str] = {}
        bins = [p if p in GNUBG_SIDES else _export_bin_fast(p, export_cache) for p in paths]
        if torch_version is None and "torch" in sys.modules:
            _torch = sys.modules["torch"]
            _torch.set_num_threads(1)
            torch_version = getattr(_torch, "__version__", None)
        with ExitStack() as stack:
            engines = [Engine(p, a.backend) for p in bins if p not in GNUBG_SIDES]
            for e in engines:
                stack.callback(e.close)
            kinds = (KIND_CUBEFUL,) if cubeful else (KIND_EQUITY, KIND_PROB5)
            if any(e.kind not in kinds for e in engines):
                ap.error("all native players and the reference must match the selected money-game mode")
            description = engines[-1].describe
        engine_sha = _sha(lib)
        extra_sources = ("experiments/head_to_head/variance_external.py",
                         "third_party_opponents/gnubg/gnubg_eval.py",
                         "third_party_opponents/gnubg/gnubg_external.py") if has_external else ()
        source_files = ("c_api/puretd.c", "c_api/puretd.h", "c_api/puretd_py.py",
                        "experiments/head_to_head/variance.py") + extra_sources
        play_path = "python-external-roll-hook" if has_external else (
            "native-c-single-pass" if a.single_pass else "native-c"
        )
        cpu_acct = (
            (ext_darwin_cpu_acct if sys.platform == "darwin" else "worker+per-mode-gnubg-proc-stat")
            if has_external else "worker-process"
        )

    if external is not None:
        ext_src = ("experiments/head_to_head/variance_external.py",
                   "third_party_opponents/gnubg/gnubg_eval.py",
                   "third_party_opponents/gnubg/gnubg_external.py")
        external["source_sha256"] = {p: _sha(ROOT / p) for p in ext_src}
    meta = dict(
        schema=SCHEMA, created_utc=datetime.now(timezone.utc).isoformat(),
        game_mode=a.game_mode, jacoby=a.jacoby if cubeful else None,
        cube_cap=None, root_filter=root_filter,
        plies=[a.plies if p in GNUBG_SIDES else n for p, n in zip(paths[:2], native_plies)],
        seed=a.seed, seed_namespace=SEED_NAMESPACE,
        play_path=play_path,
        single_pass=bool(a.single_pass),
        rust_preset=rust_preset,
        rust_threads=rust_threads if use_rust else None,
        rust_cache_mb=a.rust_cache_mb if use_rust else None,
        janowski_opts=janowski_opts,
        external=external,
        cpu_accounting=cpu_acct,
        pair_start=a.pair_start, pairs=a.pairs, every=a.every, opening_correction=False,
        beta=a.beta, workers=a.workers, chunk_pairs=a.chunk_pairs, backend=a.backend,
        backend_description=description, engine_sha256=engine_sha,
        bf16=os.environ["BGC_BF16"], expand_dedup=os.environ.get("BGC_EXPAND_DEDUP", "1"),
        git_commit=_source_commit(),
        source_sha256={p: _sha(ROOT / p) for p in source_files},
        python=sys.version, numpy=np.__version__, torch=torch_version,
        platform=platform.platform(), hostname=platform.node(), argv=sys.argv,
    )
    for name, path in zip(("side1", "side2", "reference"), paths):
        meta[name] = path
        if path in GNUBG_SIDES:
            meta[name + "_sha256"] = hashlib.sha256(json.dumps(
                dict(spec=path, plies=a.plies, external=external), sort_keys=True).encode()).hexdigest()
        else:
            pfx, raw_p = _spec_parts(path)
            digest = _sha(raw_p)
            meta[name + "_sha256"] = f"{pfx}{digest}" if pfx else digest
    tasks = [(a.seed, i, min(a.chunk_pairs, a.pair_start + a.pairs - i))
             for i in range(a.pair_start, a.pair_start + a.pairs, a.chunk_pairs)]
    batches, done = [], 0
    started = time.perf_counter()
    last = started
    mlog = MetricsLogger(a.metrics_log, tool="variance")
    mlog.run_start(
        game_mode=a.game_mode,
        backend=a.backend,
        workers=a.workers,
        total_items=a.pairs,
        pairs=a.pairs,
        games=2 * a.pairs,
        side1=meta["side1"],
        side2=meta["side2"],
        reference=meta["reference"],
        plies=meta["plies"],
        single_pass=bool(a.single_pass),
        seed=a.seed,
        save_path=str(a.out),
        argv=sys.argv if argv is None else ["experiments/head_to_head/variance.py", *argv],
    )
    print(f"{a.pairs} pairs; {a.workers} workers; backend={a.backend}; "
          f"single_pass={a.single_pass}; reference={Path(_spec_parts(a.reference)[1]).name}; "
          f"every={a.every}; plies={meta['plies']}", flush=True)
    use_inproc_c_threads = (a.backend in ("neon", "cblas") and not has_external and a.workers > 1)
    use_rust_inproc = (
        a.backend == "rust"
        and not has_external
        and a.workers > 1
        and getattr(sys.modules.get("puretd_rs"), "play_batch_vr", None) is not None
    )
    try:
        if a.workers == 1:
            if os.environ.get("BG_EVAL_QOS", "").strip():
                _apply_eval_thread_qos()
            _init_worker(bins, a.backend, a.every, cubeful, a.jacoby, a.plies,
                         native_plies, root_filter, a.single_pass, rust_preset,
                         rust_threads or 1, a.rust_cache_mb)
            try:
                for task in tasks:
                    start, data = _chunk(task)
                    batches.append((start, data))
                    done += len(data["raw"])
                    now = time.perf_counter()
                    if now - last >= 15 or done == a.pairs:
                        el = now - started
                        eta = el / max(done, 1) * max(a.pairs - done, 0)
                        print(f"  {done}/{a.pairs} pairs in {el:.1f}s", flush=True)
                        mlog.progress(
                            items=done,
                            total_items=a.pairs,
                            items_per_sec=round(done / max(el, 1e-9), 2),
                            elapsed_s=round(el, 3),
                            eta_s=round(eta, 2),
                        )
                        last = now
            finally:
                global _ENGINES, _EXTERNAL_RUNNER, _RUST_RUNNER
                if _RUST_RUNNER is not None:
                    _RUST_RUNNER.close()
                    _RUST_RUNNER = None
                if _EXTERNAL_RUNNER is not None:
                    _EXTERNAL_RUNNER.close()
                    _EXTERNAL_RUNNER = None
                if _ENGINES is not None:
                    for e in _ENGINES[:3]:
                        try:
                            e.close()
                        except Exception:
                            pass
                    _ENGINES = None
        elif use_rust_inproc:
            from experiments.head_to_head.variance_external import RustRunner
            if os.environ.get("BG_EVAL_QOS", "").strip():
                _apply_eval_thread_qos()
            inproc_chunk = (
                max(a.chunk_pairs, a.workers * 2)
                if any(n >= 1 for n in native_plies)
                else max(a.chunk_pairs, a.workers * 25)
            )
            rust_tasks = [
                (a.seed, i, min(inproc_chunk, a.pair_start + a.pairs - i))
                for i in range(a.pair_start, a.pair_start + a.pairs, inproc_chunk)
            ]
            runner = RustRunner(
                bins, a.every, cubeful, a.jacoby, a.plies,
                native_plies, root_filter, single_pass=a.single_pass,
                rust_preset=rust_preset, rust_threads=rust_threads or 1,
                rust_cache_mb=a.rust_cache_mb, batch_threads=a.workers,
            )
            try:
                for task in rust_tasks:
                    start, data = runner.chunk(task, pair_seed)
                    batches.append((start, data))
                    done += len(data["raw"])
                    now = time.perf_counter()
                    if now - last >= 15 or done == a.pairs:
                        el = now - started
                        eta = el / max(done, 1) * max(a.pairs - done, 0)
                        print(f"  {done}/{a.pairs} pairs in {el:.1f}s", flush=True)
                        mlog.progress(
                            items=done,
                            total_items=a.pairs,
                            items_per_sec=round(done / max(el, 1e-9), 2),
                            elapsed_s=round(el, 3),
                            eta_s=round(eta, 2),
                        )
                        last = now
            finally:
                runner.close()
        elif use_inproc_c_threads:
            runner = _ThreadedNeonRunner(
                bins, a.backend, a.every, cubeful, a.jacoby,
                native_plies, root_filter, a.single_pass,
            )
            try:
                with ThreadPoolExecutor(
                    max_workers=a.workers,
                    thread_name_prefix=f"puretd-vr-{a.backend}",
                    initializer=_apply_eval_thread_qos,
                ) as pool:
                    futures = [pool.submit(runner.chunk, task) for task in tasks]
                    for f in as_completed(futures):
                        start, data = f.result()
                        batches.append((start, data))
                        done += len(data["raw"])
                        now = time.perf_counter()
                        if now - last >= 15 or done == a.pairs:
                            el = now - started
                            eta = el / max(done, 1) * max(a.pairs - done, 0)
                            print(f"  {done}/{a.pairs} pairs in {el:.1f}s", flush=True)
                            mlog.progress(
                                items=done,
                                total_items=a.pairs,
                                items_per_sec=round(done / max(el, 1e-9), 2),
                                elapsed_s=round(el, 3),
                                eta_s=round(eta, 2),
                            )
                            last = now
            finally:
                runner.close()
        else:
            with ProcessPoolExecutor(
                max_workers=a.workers, mp_context=mp.get_context("spawn"),
                initializer=_init_worker,
                initargs=(bins, a.backend, a.every, cubeful, a.jacoby, a.plies,
                          native_plies, root_filter, a.single_pass, rust_preset,
                          rust_threads or 1, a.rust_cache_mb),
            ) as pool:
                futures = [pool.submit(_chunk, task) for task in tasks]
                for f in as_completed(futures):
                    start, data = f.result()
                    batches.append((start, data))
                    done += len(data["raw"])
                    now = time.perf_counter()
                    if now - last >= 15 or done == a.pairs:
                        el = now - started
                        eta = el / max(done, 1) * max(a.pairs - done, 0)
                        print(f"  {done}/{a.pairs} pairs in {el:.1f}s", flush=True)
                        mlog.progress(
                            items=done,
                            total_items=a.pairs,
                            items_per_sec=round(done / max(el, 1e-9), 2),
                            elapsed_s=round(el, 3),
                            eta_s=round(eta, 2),
                        )
                        last = now
        batches.sort(key=lambda item: item[0])
        data = {k: np.concatenate([d[k] for _, d in batches]) for k in batches[0][1]}
        meta["wall_seconds_including_replays"] = time.perf_counter() - started
        result = summarize(data, a.beta)
        if has_external:
            result["gnubg_cube_clamps"] = int(data["gnubg_cube_clamps"].sum())
        if cubeful:
            result["capped128"] = summarize(data, a.beta, payoff_cap=128)
            result["max_cube"] = int(data["cube_value"].max())
            result["drops"] = int(data["ended_by_drop"].sum())
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open("xb") as f:
            np.savez_compressed(f, **data, metadata=json.dumps(meta, sort_keys=True),
                                pair_id=np.arange(a.pair_start, a.pair_start + a.pairs, dtype=np.int64))
        with a.out.with_suffix(".json").open("x") as f:
            json.dump(dict(metadata=meta, summary=result), f, indent=2, allow_nan=False)
            f.write("\n")
        mlog.eval(
            mean_meq=result["adjusted"]["mean_mEq"],
            ci_lo=result["adjusted"]["ci95_mEq"][0],
            ci_hi=result["adjusted"]["ci95_mEq"][1],
            se_meq=result["adjusted"]["se_mEq"],
            raw_mean_meq=result["raw"]["mean_mEq"],
            pair_z=result["luck_centering"]["pair_z"],
            games_over_128=result["tails"]["games_over_128"],
            pairs=result["pairs"],
            games=result["games"],
            variance_factor=result["variance_factor"],
            side1=meta["side1"],
            side2=meta["side2"],
            reference=meta["reference"],
            game_mode=a.game_mode,
            backend=a.backend,
            plies=meta["plies"],
            out=str(a.out),
            elapsed_s=round(meta["wall_seconds_including_replays"], 3),
        )
        mlog.run_end(
            status="ok",
            elapsed_s=round(meta["wall_seconds_including_replays"], 3),
            pairs=result["pairs"],
            games=result["games"],
            final_checkpoint=str(a.out),
        )
        print(json.dumps(result, indent=2, allow_nan=False))
        print(f"Saved {a.out}", flush=True)
    except BaseException as e:
        mlog.run_end(
            status="error",
            elapsed_s=round(time.perf_counter() - started, 3),
            error=str(e),
        )
        raise
    finally:
        mlog.close()


if __name__ == "__main__":
    main()
