"""Model inventory, benchmark parser, run/log reader, lineage, and Grandmaster pipeline state.

Pure Python stdlib — zero extra pip dependencies. Fast ZIP/pickle metadata-only
inspection skips raw tensor payload bytes so `/api/models` responds in < 200 ms.
"""

from __future__ import annotations

from collections import OrderedDict
import copy
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
import math
import os
from pathlib import Path
import pickle
import platform
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from typing import Any
import zipfile

from third_party_opponents.gnubg.binary import resolve_gnubg_command
from . import label_bank, lifecycle
from .paths import confined, job_path, safe_run

# ---------------------------------------------------------------------------
# Hardware & Architecture Math (Apple Silicon M4 Pro: 10P+4E, 16 MB shared L2)
# ---------------------------------------------------------------------------

L2_BUDGET_MB = 16.0
PANEL_WIDTH = 32
TILE_PACK_PAD = 4


def _div_ceil(a: int, b: int) -> int:
    return (a + b - 1) // b


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _make_non_pow2_stride(min_elems: int) -> int:
    s = _div_ceil(min_elems, PANEL_WIDTH) * PANEL_WIDTH
    if s >= 256 and _is_power_of_two(s):
        return s + PANEL_WIDTH
    return s


def compute_params(input_size: int, hidden_sizes: list[int], output_size: int) -> int:
    """Exact linear parameter count for a plain MLP [input -> *hidden -> output]."""
    dims = [int(input_size)] + [int(h) for h in hidden_sizes] + [int(output_size)]
    total = 0
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        total += d_in * d_out + d_out
    return total


def compute_l2_footprint(
    input_size: int,
    hidden_sizes: list[int],
    output_size: int,
    threads: int = 10,
    adaptive_chunk: bool = True,
) -> dict[str, Any]:
    """Compute M4 Pro shared L2 live footprint (MB) matching `puretd-nn/src/neon.rs`.

    With adaptive `CHUNK_ROWS = 72` when `max_dim >= 768` (else `144`), live per-thread
    scratch accounts for the two dense activation ping-pong buffers, `k_off` (`u16`),
    and active sparse `xv` (~35% ReLU sparsity) plus packed fp32 model weights.
    """
    dims = [int(input_size)] + [int(h) for h in hidden_sizes] + [int(output_size)]
    max_dim = max([PANEL_WIDTH] + [int(h) for h in hidden_sizes])
    chunk_rows = 72 if (adaptive_chunk and max_dim >= 768) else 144

    # Packed weights (output dim padded to PANEL_WIDTH=32 floats per panel)
    weight_floats = 0
    for d_in, d_out in zip(dims[:-1], dims[1:]):
        padded_out = _div_ceil(d_out, PANEL_WIDTH) * PANEL_WIDTH
        weight_floats += d_in * padded_out + padded_out
    weights_mb = (weight_floats * 4) / 1_000_000.0

    # Per-thread live EvalScratch (ping-pong dense buffers + k_off + live sparse xv)
    dense_stride = _make_non_pow2_stride(_div_ceil(max_dim, PANEL_WIDTH) * PANEL_WIDTH)
    buf_bytes = 2 * chunk_rows * dense_stride * 4
    k_tiles = max(1, _div_ceil(chunk_rows, 2))
    k_bytes = (k_tiles * (max_dim + TILE_PACK_PAD) + TILE_PACK_PAD) * 2
    mr3_tiles = max(1, _div_ceil(chunk_rows, 3))
    xv_full_bytes = (mr3_tiles * (max_dim + TILE_PACK_PAD) * 4 + TILE_PACK_PAD * 4) * 4
    # Active ReLU sparsity is ~20-35% in hidden layers; use 0.35 conservative upper bound.
    live_scratch_bytes = buf_bytes + k_bytes + int(0.35 * xv_full_bytes)
    scratch_per_thread_mb = live_scratch_bytes / 1_000_000.0

    l2_mb_10t = round(weights_mb + threads * scratch_per_thread_mb, 2)
    l2_pct = round(100.0 * l2_mb_10t / L2_BUDGET_MB, 1)
    if l2_mb_10t <= 12.0:
        verdict = "green"
    elif l2_mb_10t <= 15.5:
        verdict = "amber"
    else:
        verdict = "red"

    return {
        "l2_mb_10t": l2_mb_10t,
        "l2_budget_mb": L2_BUDGET_MB,
        "l2_pct": l2_pct,
        "l2_verdict": verdict,
        "chunk_rows": chunk_rows,
        "weights_mb": round(weights_mb, 2),
        "scratch_per_thread_mb": round(scratch_per_thread_mb, 3),
    }


WIDE_NET_WEIGHT_THRESHOLD_MB = 3.0


def _host_core_counts() -> tuple[int, int]:
    """Return `(p_cores, total_physical_cores)` for Apple Silicon / host CPU."""
    try:
        from puretd.training.gpu_context import p_cores as _p_cores, physical_cores as _phys_cores
        total = max(1, int(_phys_cores()))
        p_cnt = max(1, min(int(_p_cores()), total))
        return p_cnt, total
    except Exception:
        total = max(1, os.cpu_count() or 14)
        p_cnt = min(10, total) if sys.platform == "darwin" else total
        return p_cnt, total


def recommended_collect_workers(
    input_size: int,
    hidden_sizes: list[int],
    output_size: int,
    *,
    backend: str = "neon",
    oneply: bool = False,
    device: str = "mlx",
) -> int:
    """Topology-aware default collector workers on Apple Silicon.

    - Wide models (`weights_mb > 3.0`, e.g. `5L-wide` `[768,768,512,256,256]`
      or `1024`-wide) or `--c-collect-backend cblas` (AMX) use P-cores only
      (`p_cores` = 10 for 1-ply/CPU, `p_cores - 1` = 9 for 0-ply MLX or >6 MB
      nets) to avoid E-core stragglers, L2 eviction, and MLX dispatch starvation.
    - Compact `neon` models (`weights_mb <= 3.0`, e.g. 4L `[512,512,256,256]`)
      use all physical cores (14 on M4 Pro).
    """
    p_cnt, total = _host_core_counts()
    b = str(backend or "neon").strip().lower()
    l2 = compute_l2_footprint(input_size, hidden_sizes, output_size)
    weights_mb = float(l2["weights_mb"])
    if b == "cblas" or weights_mb > WIDE_NET_WEIGHT_THRESHOLD_MB:
        if (not oneply and str(device or "").strip().lower() == "mlx") or weights_mb > 6.0:
            return max(1, p_cnt - 1) if p_cnt > 1 else 1
        return max(1, p_cnt)
    return max(1, total)


def estimate_0ply_rel_cost(
    input_size: int,
    hidden_sizes: list[int],
    output_size: int,
) -> float:
    """Relative 0-ply inference cost anchored to 4L `[512,512,256,256]` = 1.00x."""
    base_params = compute_params(200, [512, 512, 256, 256], 1)  # 562,945
    params = compute_params(input_size, hidden_sizes, output_size)
    # Sparse NEON scales roughly linearly with hidden MACs + mild L2 pressure above 12 MB
    l2 = compute_l2_footprint(input_size, hidden_sizes, output_size)
    l2_penalty = 1.0
    if l2["l2_mb_10t"] > 16.0:
        l2_penalty = 1.0 + 0.08 * (l2["l2_mb_10t"] - 16.0)
    elif l2["l2_mb_10t"] > 12.0:
        l2_penalty = 1.0 + 0.02 * (l2["l2_mb_10t"] - 12.0)
    # Layer-0 is sparse input (~20% non-zero) while deeper layers are ~25% ReLU sparse
    cost = (params / base_params) * l2_penalty
    return round(max(0.15, cost), 2)


def estimate_2ply_ms(
    input_size: int,
    hidden_sizes: list[int],
    output_size: int,
    track: str = "cubeful-money",
) -> float:
    """Estimated M4 Pro 10-P-core 2-ply decision latency (ms).

    Anchored to README.md measured `bench_2ply` on M4 Pro:
      - 4L cubeful `[512,512,256,256]`: ~10.8 ms cube / ~13.5 ms typical checker
      - 4L prob5 `[512,512,256,256]`: ~12.2 ms typical
    """
    rel = estimate_0ply_rel_cost(input_size, hidden_sizes, output_size)
    base_ms = 12.0 if "prob5" in track else 13.5
    return round(base_ms * rel, 1)


# ---------------------------------------------------------------------------
# Fast Pure-Stdlib `.pt` Metadata Reader (skips raw weight payloads!)
# ---------------------------------------------------------------------------


class _StorageStub:
    __slots__ = ("dtype", "key", "numel")

    def __init__(self, dtype: str, key: str, numel: int):
        self.dtype = dtype
        self.key = key
        self.numel = int(numel)


class _TensorStub:
    __slots__ = ("size",)

    def __init__(self, size: tuple[int, ...]):
        self.size = tuple(int(s) for s in size)

    @property
    def numel(self) -> int:
        n = 1
        for s in self.size:
            n *= s
        return n


def _rebuild_tensor_v2_stub(
    storage: Any,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    metadata: Any = None,
) -> _TensorStub:
    return _TensorStub(size)


def _rebuild_tensor_v3_stub(
    storage: Any,
    storage_offset: int,
    size: tuple[int, ...],
    stride: tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    dtype: Any = None,
    metadata: Any = None,
) -> _TensorStub:
    return _TensorStub(size)


def _sanitize_json(obj: Any, depth: int = 0) -> Any:
    if depth > 6:
        return str(obj)
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(x, depth + 1) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v, depth + 1) for k, v in obj.items()}
    return str(obj)


def read_pt_metadata_stdlib(path: Path) -> dict[str, Any]:
    """Read metadata + param count from a PyTorch `.pt` zip archive without loading weights."""
    with zipfile.ZipFile(path, "r") as zf:
        names = zf.namelist()
        pkl_matches = [n for n in names if n.endswith("/data.pkl") or n == "data.pkl"]
        if not pkl_matches:
            raise ValueError(f"{path}: no data.pkl in zip archive")
        pkl_bytes = zf.read(pkl_matches[0])

    class _MetadataUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str):
            if (module, name) == ("collections", "OrderedDict"):
                return OrderedDict
            if module == "torch._utils" and name == "_rebuild_tensor_v2":
                return _rebuild_tensor_v2_stub
            if module == "torch._utils" and name == "_rebuild_tensor_v3":
                return _rebuild_tensor_v3_stub
            if module == "torch" and name.endswith("Storage"):
                return name
            if module == "pathlib" and name in ("PosixPath", "WindowsPath", "Path"):
                return Path
            if module == "builtins" and name in ("set", "frozenset", "slice", "complex"):
                return getattr(__builtins__, name) if isinstance(__builtins__, dict) else getattr(__builtins__, name)
            # Safe fallback placeholder for unknown harmless metadata types
            return lambda *args, **kwargs: None

        def persistent_load(self, pid: Any) -> _StorageStub:
            if isinstance(pid, tuple) and len(pid) >= 5 and pid[0] == "storage":
                _, storage_type, key, _location, numel = pid[:5]
                dtype_name = storage_type if isinstance(storage_type, str) else getattr(storage_type, "__name__", str(storage_type))
                return _StorageStub(dtype_name, str(key), int(numel))
            return _StorageStub("Unknown", "", 0)

    ckpt = _MetadataUnpickler(io.BytesIO(pkl_bytes)).load()
    if not isinstance(ckpt, dict):
        raise ValueError(f"{path}: expected dict checkpoint, got {type(ckpt).__name__}")

    state_dict = ckpt.get("state_dict") or {}
    params = 0
    if isinstance(state_dict, dict):
        for v in state_dict.values():
            if isinstance(v, _TensorStub):
                params += v.numel

    is_prob5 = ckpt.get("model_type") == "prob5"
    hidden = [int(h) for h in (ckpt.get("hidden_sizes") or [])]
    input_size = int(ckpt.get("input_size", 196))
    output_size = 5 if is_prob5 else 1
    if params == 0 and hidden:
        params = compute_params(input_size, hidden, output_size)

    output_mode = "prob5" if is_prob5 else str(ckpt.get("output_mode", "probability"))
    encoder = str(ckpt.get("encoder_name", "perspective196"))
    activation = str(ckpt.get("activation", "relu"))
    train_params = _sanitize_json(ckpt.get("train_params") or {})
    if not isinstance(train_params, dict):
        train_params = {}

    return {
        "model_type": "prob5" if is_prob5 else "td",
        "hidden_sizes": hidden,
        "input_size": input_size,
        "output_size": output_size,
        "output_mode": output_mode,
        "encoder": encoder,
        "activation": activation,
        "params": params,
        "train_params": train_params,
    }


def _file_md5(path: Path) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


# Thread-safe cache keyed by (abs_path, mtime_ns, size)
_PT_CACHE_LOCK = threading.Lock()
_PT_CACHE: dict[tuple[str, int, int], dict[str, Any]] = {}

# Thread-safe cache for repo benchmark files keyed by repo_root -> (fingerprint, by_md5, by_stem)
_BENCHMARKS_CACHE_LOCK = threading.Lock()
_BENCHMARKS_CACHE: dict[
    str,
    tuple[tuple[tuple[str, int, int], ...], dict[str, dict[str, Any]], dict[str, dict[str, Any]]],
] = {}

# Thread-safe cache for parsed metrics.jsonl keyed by abs_path -> (mtime_ns, size, parsed_file_data)
_METRICS_JSONL_CACHE_LOCK = threading.Lock()
_METRICS_JSONL_CACHE: dict[str, tuple[int, int, dict[str, Any]]] = {}

# Short-TTL cache for inspect_system() keyed by repo_root -> (monotonic_ts, data)
_SYSTEM_CACHE_TTL_S = 15.0
_SYSTEM_CACHE_LOCK = threading.Lock()
_SYSTEM_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}


def clear_caches() -> None:
    """Clear all in-memory dashboard caches (intended for tests & forced refreshes)."""
    with _PT_CACHE_LOCK:
        _PT_CACHE.clear()
    with _BENCHMARKS_CACHE_LOCK:
        _BENCHMARKS_CACHE.clear()
    with _METRICS_JSONL_CACHE_LOCK:
        _METRICS_JSONL_CACHE.clear()
    with _SYSTEM_CACHE_LOCK:
        _SYSTEM_CACHE.clear()


def inspect_checkpoint(path: Path) -> dict[str, Any]:
    """Cached metadata + MD5 inspection for a `.pt` checkpoint."""
    st = path.stat()
    cache_key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    with _PT_CACHE_LOCK:
        cached = _PT_CACHE.get(cache_key)
        if cached is not None:
            return dict(cached)

    meta = read_pt_metadata_stdlib(path)
    md5_full = _file_md5(path)
    result = {
        **meta,
        "md5_full": md5_full,
        "md5": md5_full[:8],
        "file_size_mb": round(st.st_size / (1024 * 1024), 2),
        "mtime": st.st_mtime,
        "mtime_iso": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
    }
    with _PT_CACHE_LOCK:
        _PT_CACHE[cache_key] = result
    return dict(result)


# ---------------------------------------------------------------------------
# Benchmark Parsers (Real Repo CSVs, JSONs, READMEs, and Run Eval Events)
# ---------------------------------------------------------------------------


def _parse_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    lines = [
        line for line in path.read_text(encoding="utf-8", errors="replace").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not lines:
        return []
    return list(csv.DictReader(lines))


def _safe_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (ValueError, TypeError):
        return None


def _benchmark_source_fingerprint(repo_root: Path) -> tuple[tuple[str, int, int], ...]:
    """Build a lightweight `(rel_path, mtime_ns, size)` fingerprint of all benchmark input files."""
    res_dir = repo_root / "experiments" / "head_to_head" / "results"
    candidates: list[Path] = [
        res_dir / "h2h_cubeful_summary.csv",
        res_dir / "h2h_cubeless_summary.csv",
        res_dir / "h2h_experimental_vs_prod.csv",
        res_dir / "h2h_wide5L_vs_gnubg0_paired.csv",
        res_dir / "h2h_model_table_rows_20260810.csv",
        repo_root / "best_models" / "experimental" / "README.md",
        repo_root / "best_models" / "experimental" / "small_models" / "README.md",
        repo_root / "README.md",
    ]
    vr_dir = res_dir / "gnubg_vr_20261105"
    if vr_dir.is_dir():
        candidates.extend(sorted(vr_dir.glob("*.json")))
    r2_dir = res_dir / "rust_2v1_20261205"
    if r2_dir.is_dir():
        candidates.extend(sorted(r2_dir.glob("*_1k.json")))

    fp: list[tuple[str, int, int]] = []
    for p in candidates:
        try:
            st = p.stat()
            fp.append((str(p.relative_to(repo_root)), st.st_mtime_ns, st.st_size))
        except OSError:
            continue
    return tuple(fp)


def _load_static_benchmarks(repo_root: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Parse on-disk repo benchmark CSV/JSON/README files with `(mtime_ns, size)` caching."""
    root_key = str(repo_root.resolve())
    fp = _benchmark_source_fingerprint(repo_root)
    with _BENCHMARKS_CACHE_LOCK:
        cached = _BENCHMARKS_CACHE.get(root_key)
        if cached is not None and cached[0] == fp:
            return copy.deepcopy((cached[1], cached[2]))

    by_md5: dict[str, dict[str, Any]] = {}
    by_stem: dict[str, dict[str, Any]] = {}

    def ensure(md5: str | None = None, stem: str | None = None) -> dict[str, Any]:
        if md5:
            key = md5[:8].lower()
            entry = by_md5.setdefault(key, {})
            if stem:
                by_stem[stem] = entry
            return entry
        assert stem is not None
        return by_stem.setdefault(stem, {})

    res_dir = repo_root / "experiments" / "head_to_head" / "results"

    # 1. h2h_cubeful_summary.csv & h2h_cubeless_summary.csv
    for csv_name, edge_col in [
        ("h2h_cubeful_summary.csv", "capped_edge_mEq"),
        ("h2h_cubeless_summary.csv", "edge_mEq"),
    ]:
        for row in _parse_csv_rows(res_dir / csv_name):
            md5 = (row.get("side1_md5") or "").strip().lower()
            if not md5:
                continue
            s1_plies = row.get("side1_plies", "0").strip()
            s2 = (row.get("side2") or "").strip()
            s2_plies = row.get("side2_plies", "0").strip()
            edge = _safe_float(row.get(edge_col))
            ci_lo = _safe_float(row.get("ci_lo"))
            ci_hi = _safe_float(row.get("ci_hi"))
            games = int(row.get("games") or 0)
            games_lbl = f"{games // 1_000_000}M" if games >= 1_000_000 else f"{games:,}"
            if edge is None or s1_plies != "0":
                continue
            b = ensure(md5=md5)
            if s2 == "gnubg-ext" and s2_plies == "0":
                b["vs_gnubg0_meq"] = round(edge, 2)
                b["vs_gnubg0_ci"] = [round(ci_lo, 2), round(ci_hi, 2)] if (ci_lo is not None and ci_hi is not None) else None
                b["vs_gnubg0_source"] = f"{games_lbl} vs gnubg-ext"
            elif s2 in ("gnubg-ext", "gnubg-ext-full") and s2_plies == "1" and "vs_gnubg1_meq" not in b:
                b["vs_gnubg1_meq"] = round(edge, 2)
                b["vs_gnubg1_ci"] = [round(ci_lo, 2), round(ci_hi, 2)] if (ci_lo is not None and ci_hi is not None) else None
            elif s2 == "gnubg-ext" and s2_plies == "2":
                b["vs_gnubg2_meq"] = round(edge, 2)
                b["vs_gnubg2_ci"] = [round(ci_lo, 2), round(ci_hi, 2)] if (ci_lo is not None and ci_hi is not None) else None
            elif s2.startswith(("PureTD_4L_", "PureTD_prob5_")):
                b["vs_former_prod_meq"] = round(edge, 2)
                b["vs_former_prod_ci"] = [round(ci_lo, 2), round(ci_hi, 2)] if (ci_lo is not None and ci_hi is not None) else None

    # 2. h2h_experimental_vs_prod.csv (vs former prod 6afda0f8 / ac95a983)
    for row in _parse_csv_rows(res_dir / "h2h_experimental_vs_prod.csv"):
        md5 = (row.get("side1_md5") or "").strip().lower()
        stem = (row.get("side1") or "").strip()
        edge = _safe_float(row.get("edge_mEq"))
        ci_lo = _safe_float(row.get("ci_lo"))
        ci_hi = _safe_float(row.get("ci_hi"))
        if md5 and edge is not None:
            b = ensure(md5=md5, stem=stem or None)
            b["vs_former_prod_meq"] = round(edge, 2)
            b["vs_former_prod_ci"] = [round(ci_lo, 2), round(ci_hi, 2)] if (ci_lo is not None and ci_hi is not None) else None

    # 3. h2h_wide5L_vs_gnubg0_paired.csv & h2h_model_table_rows_20260810.csv
    for csv_name in ("h2h_wide5L_vs_gnubg0_paired.csv", "h2h_model_table_rows_20260810.csv"):
        for row in _parse_csv_rows(res_dir / csv_name):
            md5 = (row.get("md5") or "").strip().lower()
            edge = _safe_float(row.get("edge"))
            ci_lo = _safe_float(row.get("ci_lo"))
            ci_hi = _safe_float(row.get("ci_hi"))
            games = int(row.get("games") or 0)
            metric = (row.get("metric") or "").strip()
            if not md5 or edge is None:
                continue
            b = ensure(md5=md5)
            games_lbl = f"{games // 1_000_000}M" if games >= 1_000_000 else f"{games:,}"
            if metric == "win_pct":
                b["vs_gnubg0_win_pct"] = round(edge, 3)
                b["vs_gnubg0_source"] = f"{games_lbl} win%"
            else:
                b["vs_gnubg0_meq"] = round(edge, 2)
                b["vs_gnubg0_ci"] = [round(ci_lo, 2), round(ci_hi, 2)] if (ci_lo is not None and ci_hi is not None) else None
                b["vs_gnubg0_source"] = f"{games_lbl} paired"

    # 4. gnubg_vr_20261105/*.json (higher-precision VR results override older 10M raw reads)
    vr_dir = res_dir / "gnubg_vr_20261105"
    if vr_dir.is_dir():
        for jf in sorted(vr_dir.glob("*.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            m = re.search(r"_([0-9a-f]{8})_vs_gnubg0", jf.name)
            if not m:
                continue
            md5 = m.group(1).lower()
            adj = (data.get("capped128") or data).get("adjusted") or {}
            mean_meq = _safe_float(adj.get("mean_mEq"))
            ci = adj.get("ci95_mEq")
            games = int(data.get("games") or 0)
            if mean_meq is not None:
                b = ensure(md5=md5)
                b["vs_gnubg0_meq"] = round(mean_meq, 2)
                if isinstance(ci, list) and len(ci) == 2:
                    b["vs_gnubg0_ci"] = [round(float(ci[0]), 2), round(float(ci[1]), 2)]
                b["vs_gnubg0_source"] = f"{games // 1000}k VR"

    # 5. rust_2v1_20261205/*.json (2-ply vs 1-ply VR self-play gains)
    r2_dir = res_dir / "rust_2v1_20261205"
    if r2_dir.is_dir():
        for jf in sorted(r2_dir.glob("*_1k.json")):
            try:
                data = json.loads(jf.read_text(encoding="utf-8"))
            except Exception:
                continue
            meta = data.get("metadata") or {}
            argv = meta.get("argv") or []
            side1_path = None
            for idx, tok in enumerate(argv):
                if tok == "--side1" and idx + 1 < len(argv):
                    side1_path = argv[idx + 1]
                    break
            adj = data.get("adjusted") or (data.get("summary") or {}).get("adjusted") or {}
            mean_meq = _safe_float(adj.get("mean_mEq"))
            ci = adj.get("ci95_mEq")
            if side1_path and mean_meq is not None and not jf.name.startswith("jan_"):
                stem = Path(side1_path).stem
                b = ensure(stem=stem)
                b["rust_2v1_meq"] = round(mean_meq, 2)
                if isinstance(ci, list) and len(ci) == 2:
                    b["rust_2v1_ci"] = [round(float(ci[0]), 2), round(float(ci[1]), 2)]

    # 6. Parse best_models/experimental/README.md (captures 16039ea7, b8d4306c, 4e25e4f7, 88b03c1c VR reads)
    exp_readme = repo_root / "best_models" / "experimental" / "README.md"
    if exp_readme.is_file():
        txt = exp_readme.read_text(encoding="utf-8", errors="replace")
        # Table rows: | `file.pt` | type | `md5` | +19.8 [+18.9, +20.7] |
        for m in re.finditer(
            r"\|\s*`([^`]+\.pt)`\s*\|\s*[^|]+\|\s*`([0-9a-f]{8})`\s*\|\s*([+\-]?[0-9.]+)\s*\[([+\-]?[0-9.]+),\s*([+\-]?[0-9.]+)\]",
            txt,
        ):
            md5 = m.group(2).lower()
            b = ensure(md5=md5)
            b["vs_former_prod_meq"] = round(float(m.group(3)), 2)
            b["vs_former_prod_ci"] = [round(float(m.group(4)), 2), round(float(m.group(5)), 2)]
        # Mention of current 4L nets vs former prod
        m_cur = re.search(
            r"`([0-9a-f]{8})`\s*\(cubeful\)\s*and\s*`([0-9a-f]{8})`\s*\(prob5\),\s*are\s*([+\-]?[0-9.]+)\s*\[([+\-]?[0-9.]+),\s*([+\-]?[0-9.]+)\]\s*and\s*([+\-]?[0-9.]+)\s*\[([+\-]?[0-9.]+),\s*([+\-]?[0-9.]+)\]",
            txt,
        )
        if m_cur:
            cf_md5, p5_md5 = m_cur.group(1).lower(), m_cur.group(2).lower()
            ensure(md5=cf_md5).update({
                "vs_former_prod_meq": round(float(m_cur.group(3)), 2),
                "vs_former_prod_ci": [round(float(m_cur.group(4)), 2), round(float(m_cur.group(5)), 2)],
                "vs_prod_meq": 0.0,
                "vs_prod_ci": [0.0, 0.0],
            })
            ensure(md5=p5_md5).update({
                "vs_former_prod_meq": round(float(m_cur.group(6)), 2),
                "vs_former_prod_ci": [round(float(m_cur.group(7)), 2), round(float(m_cur.group(8)), 2)],
                "vs_prod_meq": 0.0,
                "vs_prod_ci": [0.0, 0.0],
            })

    # 7. Parse best_models/experimental/small_models/README.md (vs gnubg 0-ply 1M reads)
    sm_readme = repo_root / "best_models" / "experimental" / "small_models" / "README.md"
    if sm_readme.is_file():
        txt = sm_readme.read_text(encoding="utf-8", errors="replace")
        stem_to_md5: dict[str, str] = {}
        for m in re.finditer(r"\|\s*`([^`]+)\.pt`\s*\|[^|]+\|[^|]+\|[^|]+\|\s*`([0-9a-f]{8})`\s*\|", txt):
            stem_to_md5[m.group(1)] = m.group(2).lower()
        for m in re.finditer(
            r"\|\s*`([^`]+)`\s*\|\s*\**([+\-]?[0-9.]+)\**\s*\[([+\-]?[0-9.]+),\s*([+\-]?[0-9.]+)\]",
            txt,
        ):
            stem = m.group(1)
            md5 = stem_to_md5.get(stem)
            b = ensure(md5=md5, stem=stem)
            if "vs_gnubg0_meq" not in b:
                b["vs_gnubg0_meq"] = round(float(m.group(2)), 2)
                b["vs_gnubg0_ci"] = [round(float(m.group(3)), 2), round(float(m.group(4)), 2)]
                b["vs_gnubg0_source"] = "1M vs gnubg0"

    # 8. Parse top-level README.md model table (4L/5L VR vs gnubg 0-ply and XG++ PR)
    root_readme = repo_root / "README.md"
    if root_readme.is_file():
        txt = root_readme.read_text(encoding="utf-8", errors="replace")
        for line in txt.splitlines():
            if not line.startswith("|") or "`" not in line:
                continue
            cols = [c.strip() for c in line.strip("|").split("|")]
            if len(cols) < 9:
                continue
            m_md5 = re.search(r"`([0-9a-f]{8})`", cols[7])
            if not m_md5:
                continue
            md5 = m_md5.group(1).lower()
            b = ensure(md5=md5)
            m_g0 = re.search(r"([+\-]?[0-9.]+)\s*mEq/game\**\s*\[([+\-]?[0-9.]+),\s*([+\-]?[0-9.]+)\]", cols[5])
            if m_g0:
                b.setdefault("vs_gnubg0_meq", round(float(m_g0.group(1)), 2))
                b.setdefault("vs_gnubg0_ci", [round(float(m_g0.group(2)), 2), round(float(m_g0.group(3)), 2)])
                b.setdefault("vs_gnubg0_source", "400k VR" if md5 in ("4e25e4f7", "88b03c1c") else "200k VR")
            m_pr = re.search(r"\**([0-9.]+)\**\s*\[([0-9.]+),\s*([0-9.]+)\]", cols[6])
            if m_pr:
                b.setdefault("xg_pr_0ply", round(float(m_pr.group(1)), 2))
                b.setdefault("xg_pr_0ply_ci", [round(float(m_pr.group(2)), 2), round(float(m_pr.group(3)), 2)])
        # Also parse gnubg 1-ply mention for prod 4L if present
        m_cf1 = re.search(r"gnubg 1-ply[^+\n]*\+([0-9.]+)\s*\[\+([0-9.]+),\s*\+([0-9.]+)\]", txt)
        if m_cf1:
            b = ensure(md5="4e25e4f7")
            b.setdefault("vs_gnubg1_meq", round(float(m_cf1.group(1)), 2))
            b.setdefault("vs_gnubg1_ci", [round(float(m_cf1.group(2)), 2), round(float(m_cf1.group(3)), 2)])

    with _BENCHMARKS_CACHE_LOCK:
        _BENCHMARKS_CACHE[root_key] = (fp, by_md5, by_stem)
    return copy.deepcopy((by_md5, by_stem))


def load_benchmarks(repo_root: Path, run_evals: list[dict[str, Any]] | None = None) -> dict[str, dict[str, Any]]:
    """Parse real repo benchmark results keyed by 8-char MD5 (and fallback filename stem)."""
    by_md5, by_stem = _load_static_benchmarks(repo_root)

    # 9. Merge eval events from runs/*/metrics.jsonl (live / newly evaluated checkpoints!)
    for ev in (run_evals or []):
        side1 = ev.get("side1") or ""
        side2 = ev.get("side2") or ""
        mean_meq = _safe_float(ev.get("mean_meq"))
        ci_lo = _safe_float(ev.get("ci_lo"))
        ci_hi = _safe_float(ev.get("ci_hi"))
        games = int(ev.get("games") or 0)
        if not side1 or mean_meq is None:
            continue
        stem = Path(side1).stem
        b = by_stem.setdefault(stem, {})
        ci = [round(ci_lo, 2), round(ci_hi, 2)] if (ci_lo is not None and ci_hi is not None) else None
        if "gnubg" in side2:
            b["vs_gnubg0_meq"] = round(mean_meq, 2)
            b["vs_gnubg0_ci"] = ci
            b["vs_gnubg0_source"] = f"{games:,} VR (run)"
        elif "512_512_256_256" in side2:
            b["vs_prod_meq"] = round(mean_meq, 2)
            b["vs_prod_ci"] = ci

    return {"by_md5": by_md5, "by_stem": by_stem}


# ---------------------------------------------------------------------------
# Model Inventory & Lineage
# ---------------------------------------------------------------------------


def _classify_category(rel_path: str) -> str:
    parts = Path(rel_path).parts
    if parts[0] == "working_models" or parts[0] == "models":
        return "working"
    if len(parts) == 2 and parts[0] == "best_models":
        return "production"
    if "small_models" in parts:
        return "small"
    if "recipe_runs" in parts:
        return "recipe"
    if "history" in parts:
        return "history"
    if "experimental" in parts:
        return "experimental"
    return "working"


def _classify_track(meta: dict[str, Any], rel_path: str) -> str:
    if meta["model_type"] == "prob5":
        return "cubeless_prob5"
    name = Path(rel_path).name.lower()
    tp_mode = str((meta.get("train_params") or {}).get("game_mode") or "").lower()
    if meta["input_size"] == 200 or "cubeful" in name or "cubeful" in tp_mode:
        return "cubeful-money"
    if meta["output_mode"] == "probability" or "dmp" in name or tp_mode == "dmp":
        return "dmp"
    return "cubeless-money"


def _infer_parent(rel_path: str, meta: dict[str, Any], known_paths: set[str]) -> tuple[str | None, str | None]:
    tp = meta.get("train_params") or {}
    # 1. Explicit provenance fields saved in train_params
    key_map = [
        ("swa_sources", "swa"),
        ("teacher", "distill"),
        ("teacher_path", "distill"),
        ("expand_from", "expand"),
        ("expand", "expand"),
        ("expand_depth_from", "expand_depth"),
        ("resume_from", "resume"),
        ("resume", "resume"),
        ("init_from", "distill"),
        ("warm_start_cubeful", "warm_start"),
        ("warm_start_equity", "warm_start"),
        ("warm_start_equity_trunk", "warm_start"),
        ("base_ckpt", "resume"),
    ]
    for k, rel in key_map:
        v = tp.get(k)
        if not v:
            continue
        if isinstance(v, list) and v:
            v = v[0]
        if isinstance(v, str):
            norm = v.replace("\\", "/")
            # Match by suffix against known paths
            for kp in known_paths:
                if kp != rel_path and (norm == kp or norm.endswith("/" + kp) or Path(norm).name == Path(kp).name):
                    return kp, rel
            return norm, rel

    # 2. Curated repository curriculum lineage (best_models/)
    curated_parents: dict[str, tuple[str, str]] = {
        "best_models/dmp_512_512_256_256.pt": ("best_models/dmp_512_512_256.pt", "expand_depth"),
        "best_models/cubeless_money_512_512_256.pt": ("best_models/dmp_512_512_256.pt", "warm_start"),
        "best_models/cubeless_money_512_512_256_256.pt": ("best_models/dmp_512_512_256_256.pt", "warm_start"),
        "best_models/history/cubeful_money_512_512_256_256_6afda0f8.pt": ("best_models/cubeless_money_512_512_256_256.pt", "warm_start"),
        "best_models/history/cubeful_money_512_512_256_256_cc66e495.pt": ("best_models/history/cubeful_money_512_512_256_256_6afda0f8.pt", "resume"),
        "best_models/cubeful_money_512_512_256_256.pt": ("best_models/history/cubeful_money_512_512_256_256_cc66e495.pt", "resume"),
        "best_models/history/cubeless_prob5_512_512_256_256_ac95a983.pt": ("best_models/cubeless_money_512_512_256_256.pt", "warm_start"),
        "best_models/history/cubeless_prob5_512_512_256_256_6fe4a5aa.pt": ("best_models/history/cubeless_prob5_512_512_256_256_ac95a983.pt", "resume"),
        "best_models/cubeless_prob5_512_512_256_256.pt": ("best_models/history/cubeless_prob5_512_512_256_256_6fe4a5aa.pt", "resume"),
        "best_models/experimental/cubeful_money_512_512_256_256_256.pt": ("best_models/history/cubeful_money_512_512_256_256_6afda0f8.pt", "expand_depth"),
        "best_models/experimental/cubeful_money_768_512_256_256_256.pt": ("best_models/experimental/cubeful_money_512_512_256_256_256.pt", "expand"),
        "best_models/experimental/cubeful_money_768_512_256_256_256_256.pt": ("best_models/experimental/cubeful_money_768_512_256_256_256.pt", "expand_depth"),
        "best_models/experimental/cubeful_money_768_768_256_256_256.pt": ("best_models/experimental/cubeful_money_768_512_256_256_256.pt", "expand"),
        "best_models/experimental/cubeless_prob5_512_512_256_256_256.pt": ("best_models/history/cubeless_prob5_512_512_256_256_ac95a983.pt", "expand_depth"),
        "best_models/experimental/cubeless_prob5_768_512_256_256_256.pt": ("best_models/experimental/cubeless_prob5_512_512_256_256_256.pt", "expand"),
        "best_models/experimental/cubeless_prob5_768_512_256_256_256_256.pt": ("best_models/experimental/cubeless_prob5_768_512_256_256_256.pt", "expand_depth"),
        "best_models/experimental/cubeless_prob5_768_768_256_256_256.pt": ("best_models/experimental/cubeless_prob5_768_512_256_256_256.pt", "expand"),
        "best_models/experimental/small_models/cubeful_money_512_512_256.pt": ("best_models/experimental/cubeful_money_768_512_256_256_256_256.pt", "distill"),
        "best_models/experimental/small_models/cubeful_money_512_512.pt": ("best_models/experimental/cubeful_money_768_512_256_256_256_256.pt", "distill"),
        "best_models/experimental/small_models/cubeful_money_512.pt": ("best_models/experimental/cubeful_money_768_512_256_256_256_256.pt", "distill"),
        "best_models/experimental/small_models/cubeless_prob5_512_512.pt": ("best_models/history/cubeless_prob5_512_512_256_256_ac95a983.pt", "distill"),
        "best_models/experimental/small_models/cubeless_prob5_512.pt": ("best_models/history/cubeless_prob5_512_512_256_256_ac95a983.pt", "distill"),
        "best_models/experimental/small_models/cubeless_prob5_512_512_256.pt": ("best_models/cubeless_money_512_512_256_256.pt", "warm_start"),
    }
    if rel_path in curated_parents:
        parent, rel = curated_parents[rel_path]
        if parent in known_paths:
            return parent, rel
    return None, None


def scan_models(repo_root: Path, run_evals: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    """Scan all `.pt` models across `best_models/`, `working_models/`, `models/`."""
    search_dirs = ["best_models", "working_models", "models"]
    pt_files: list[Path] = []
    for d in search_dirs:
        base = repo_root / d
        if confined(repo_root, base) and base.is_dir():
            pt_files.extend(sorted(p for p in base.rglob("*.pt") if confined(repo_root, p) and p.is_file()))

    benchmarks = load_benchmarks(repo_root, run_evals=run_evals)
    by_md5 = benchmarks["by_md5"]
    by_stem = benchmarks["by_stem"]
    exports_dir = repo_root / "local-exports"

    rel_paths = [str(p.relative_to(repo_root)).replace("\\", "/") for p in pt_files]
    known_paths = set(rel_paths)

    # Current production offsets relative to former prod (used to derive vs_prod_meq)
    cf_prod_delta = (by_md5.get("4e25e4f7") or {}).get("vs_former_prod_meq", 7.2)
    p5_prod_delta = (by_md5.get("88b03c1c") or {}).get("vs_former_prod_meq", 2.9)

    models: list[dict[str, Any]] = []
    for path, rel_path in zip(pt_files, rel_paths):
        try:
            meta = inspect_checkpoint(path)
        except Exception:
            continue

        track = _classify_track(meta, rel_path)
        category = _classify_category(rel_path)
        hidden = meta["hidden_sizes"]
        arch_label = f"{len(hidden)}L [{','.join(str(h) for h in hidden)}]"
        l2 = compute_l2_footprint(meta["input_size"], hidden, meta["output_size"])
        est_2ply = estimate_2ply_ms(meta["input_size"], hidden, meta["output_size"], track)
        est_rel = estimate_0ply_rel_cost(meta["input_size"], hidden, meta["output_size"])

        # Check local-exports/<stem>.bin
        bgnv_candidate = exports_dir / f"{path.stem}.bin"
        bgnv_exported = confined(repo_root, bgnv_candidate) and bgnv_candidate.is_file()
        bgnv_path = str(bgnv_candidate.relative_to(repo_root)) if bgnv_exported else None

        # Merge benchmark info by MD5 first, falling back to stem ONLY for non-duplicate top-level/working names
        bm_src = dict(by_md5.get(meta["md5"], {}))
        if category in ("production", "working") and path.stem in by_stem:
            for k, v in by_stem[path.stem].items():
                bm_src.setdefault(k, v)
        elif not bm_src and path.stem in by_stem and category != "history":
            # Only inherit non-conflicting stem benchmarks if md5 wasn't found
            for k, v in by_stem[path.stem].items():
                bm_src.setdefault(k, v)

        # Derive vs_prod_meq when vs_former_prod_meq is known
        vs_former = bm_src.get("vs_former_prod_meq")
        vs_prod = bm_src.get("vs_prod_meq")
        vs_prod_ci = bm_src.get("vs_prod_ci")
        if vs_prod is None and vs_former is not None:
            offset = cf_prod_delta if track == "cubeful-money" else (p5_prod_delta if track == "cubeless_prob5" else 0.0)
            vs_prod = round(vs_former - offset, 2)
            f_ci = bm_src.get("vs_former_prod_ci")
            if isinstance(f_ci, list) and len(f_ci) == 2:
                vs_prod_ci = [round(f_ci[0] - offset, 2), round(f_ci[1] - offset, 2)]

        # Derive estimated vs_gnubg0_meq for experimental models that only have vs_former_prod_meq
        vs_gnubg0 = bm_src.get("vs_gnubg0_meq")
        vs_gnubg0_ci = bm_src.get("vs_gnubg0_ci")
        vs_gnubg0_src = bm_src.get("vs_gnubg0_source")
        if vs_gnubg0 is None and vs_former is not None and track in ("cubeful-money", "cubeless_prob5"):
            anchor = 85.2 if track == "cubeful-money" else 45.8
            vs_gnubg0 = round(anchor + vs_former, 2)
            f_ci = bm_src.get("vs_former_prod_ci")
            if isinstance(f_ci, list) and len(f_ci) == 2:
                vs_gnubg0_ci = [round(anchor + f_ci[0], 2), round(anchor + f_ci[1], 2)]
            vs_gnubg0_src = "derived via former prod"

        parent, parent_relation = _infer_parent(rel_path, meta, known_paths)

        models.append({
            "id": rel_path,
            "path": rel_path,
            "name": path.stem,
            "category": category,
            "track": track,
            "model_type": meta["model_type"],
            "output_mode": meta["output_mode"],
            "encoder": meta["encoder"],
            "activation": meta["activation"],
            "input_size": meta["input_size"],
            "hidden_sizes": hidden,
            "output_size": meta["output_size"],
            "arch_label": arch_label,
            "num_layers": len(hidden),
            "params": meta["params"],
            "file_size_mb": meta["file_size_mb"],
            "md5": meta["md5"],
            "md5_full": meta["md5_full"],
            "mtime": meta["mtime"],
            "mtime_iso": meta["mtime_iso"],
            "l2_mb_10t": l2["l2_mb_10t"],
            "l2_verdict": l2["l2_verdict"],
            "est_2ply_ms": est_2ply,
            "est_0ply_rel_cost": est_rel,
            "bgnv_exported": bgnv_exported,
            "bgnv_path": bgnv_path,
            "train_params": meta["train_params"],
            "parent": parent,
            "parent_relation": parent_relation,
            "benchmarks": {
                "vs_gnubg0_meq": vs_gnubg0,
                "vs_gnubg0_ci": vs_gnubg0_ci,
                "vs_gnubg0_source": vs_gnubg0_src,
                "vs_gnubg1_meq": bm_src.get("vs_gnubg1_meq"),
                "vs_gnubg1_ci": bm_src.get("vs_gnubg1_ci"),
                "vs_gnubg2_meq": bm_src.get("vs_gnubg2_meq"),
                "vs_gnubg2_ci": bm_src.get("vs_gnubg2_ci"),
                "vs_prod_meq": vs_prod,
                "vs_prod_ci": vs_prod_ci,
                "vs_former_prod_meq": vs_former,
                "vs_former_prod_ci": bm_src.get("vs_former_prod_ci"),
                "xg_pr_0ply": bm_src.get("xg_pr_0ply"),
                "xg_pr_0ply_ci": bm_src.get("xg_pr_0ply_ci"),
                "rust_2v1_meq": bm_src.get("rust_2v1_meq"),
                "rust_2v1_ci": bm_src.get("rust_2v1_ci"),
                "is_pareto": False,
            },
        })

    # Mark Pareto frontier within each track (lower est_2ply_ms, higher vs_gnubg0_meq)
    for tr in ("cubeful-money", "cubeless_prob5", "cubeless-money"):
        rated = [
            m for m in models
            if m["track"] == tr and m["benchmarks"]["vs_gnubg0_meq"] is not None and m["category"] not in ("history", "recipe")
        ]
        rated.sort(key=lambda m: (m["est_2ply_ms"], -m["benchmarks"]["vs_gnubg0_meq"]))
        best_so_far = -1e9
        for m in rated:
            score = m["benchmarks"]["vs_gnubg0_meq"]
            if score > best_so_far:
                m["benchmarks"]["is_pareto"] = True
                best_so_far = score

    # Sort nicely: working first, then production, experimental, small, recipe, history; strongest first
    cat_rank = {"working": 0, "production": 1, "experimental": 2, "small": 3, "recipe": 4, "history": 5}
    models.sort(
        key=lambda m: (
            cat_rank.get(m["category"], 9),
            0 if m["track"] == "cubeful-money" else (1 if m["track"] == "cubeless_prob5" else 2),
            -(m["benchmarks"]["vs_gnubg0_meq"] if m["benchmarks"]["vs_gnubg0_meq"] is not None else -9999.0),
            m["path"],
        )
    )

    tracks_count: dict[str, int] = {}
    for m in models:
        tracks_count[m["track"]] = tracks_count.get(m["track"], 0) + 1

    return {
        "models": models,
        "summary": {
            "total": len(models),
            "production": sum(1 for m in models if m["category"] == "production"),
            "experimental": sum(1 for m in models if m["category"] in ("experimental", "small")),
            "working": sum(1 for m in models if m["category"] == "working"),
            "tracks": tracks_count,
        },
    }


def diff_models(model_a: dict[str, Any], model_b: dict[str, Any]) -> dict[str, Any]:
    """Compare two model entries side-by-side + emit ready-to-run Tier-1/Tier-2 H2H payloads."""
    pa, pb = model_a["params"], model_b["params"]
    delta_params = pa - pb
    delta_params_pct = round(100.0 * delta_params / pb, 1) if pb else 0.0

    ga = model_a["benchmarks"].get("vs_gnubg0_meq")
    gb = model_b["benchmarks"].get("vs_gnubg0_meq")
    va = model_a["benchmarks"].get("vs_prod_meq")
    vb = model_b["benchmarks"].get("vs_prod_meq")

    tp_a = model_a.get("train_params") or {}
    tp_b = model_b.get("train_params") or {}
    all_keys = sorted(set(tp_a.keys()) | set(tp_b.keys()))
    tp_diff = []
    for k in all_keys:
        if tp_a.get(k) != tp_b.get(k):
            tp_diff.append({"key": k, "a": tp_a.get(k), "b": tp_b.get(k)})

    is_prob5 = model_a["track"] == "cubeless_prob5" or model_b["track"] == "cubeless_prob5"
    game_mode = "cubeless-money" if is_prob5 else "cubeful-money"
    ref_ckpt = (
        "best_models/cubeless_prob5_512_512_256_256.pt"
        if is_prob5
        else "best_models/cubeful_money_512_512_256_256.pt"
    )

    neon_workers = max(1, os.cpu_count() or 14)
    t1_payload = {
        "tool": "variance",
        "game_mode": game_mode,
        "side1": model_a["path"],
        "side2": model_b["path"],
        "reference": ref_ckpt,
        "pairs": 5000,
        "backend": "neon",
        "workers": neon_workers,
    }
    t2_payload = {
        **t1_payload,
        "pairs": 25000,
    }

    def _fmt_cmd(p: dict[str, Any]) -> str:
        return (
            f".venv/bin/python experiments/head_to_head/variance.py "
            f"--backend {p['backend']} --single-pass --game-mode {p['game_mode']} "
            f"--side1 {shlex.quote(p['side1'])} --side2 {shlex.quote(p['side2'])} "
            f"--reference {shlex.quote(p['reference'])} --pairs {p['pairs']} --workers {p['workers']}"
        )

    return {
        "a": model_a,
        "b": model_b,
        "delta": {
            "params": delta_params,
            "params_pct": delta_params_pct,
            "l2_mb_10t": round(model_a["l2_mb_10t"] - model_b["l2_mb_10t"], 2),
            "est_2ply_ms": round(model_a["est_2ply_ms"] - model_b["est_2ply_ms"], 1),
            "vs_gnubg0_meq": round(ga - gb, 2) if (ga is not None and gb is not None) else None,
            "vs_prod_meq": round(va - vb, 2) if (va is not None and vb is not None) else None,
        },
        "train_params_diff": tp_diff,
        "suggested_h2h": {
            "tier1_cmd": _fmt_cmd(t1_payload),
            "tier2_cmd": _fmt_cmd(t2_payload),
            "tier1_payload": t1_payload,
            "tier2_payload": t2_payload,
        },
    }


def build_lineage(models: list[dict[str, Any]]) -> dict[str, Any]:
    """Construct DAG nodes & edges for Checkpoint Lineage Tree."""
    nodes = []
    edges = []
    by_id = {m["id"]: m for m in models}
    for m in models:
        nodes.append({
            "id": m["id"],
            "name": m["name"],
            "category": m["category"],
            "track": m["track"],
            "arch_label": m["arch_label"],
            "params": m["params"],
            "vs_gnubg0_meq": m["benchmarks"].get("vs_gnubg0_meq"),
            "vs_prod_meq": m["benchmarks"].get("vs_prod_meq"),
            "md5": m["md5"],
            "l2_verdict": m["l2_verdict"],
        })
        if m.get("parent") and m["parent"] in by_id:
            edges.append({
                "from": m["parent"],
                "to": m["id"],
                "relation": m.get("parent_relation") or "derived",
            })
    return {"nodes": nodes, "edges": edges}


# ---------------------------------------------------------------------------
# Run & Metrics JSONL Scanner
# ---------------------------------------------------------------------------


def _read_tail_lines(path: Path, max_lines: int = 200, *, chunk_size: int = 8192) -> tuple[list[str], int]:
    """Read the last `max_lines` lines using O(1) seek-from-EOF chunked binary I/O.

    Returns `(lines, line_count)` where `line_count` is exact when the file fits
    inside the read tail window and a lower bound (`>= len(lines)`) for larger files.
    """
    if not path.is_file():
        return [], 0
    if max_lines <= 0:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            return [], 0
        lines = text.splitlines()
        return lines, len(lines)

    try:
        with path.open("rb") as f:
            file_size = f.seek(0, os.SEEK_END)
            if file_size == 0:
                return [], 0
            # Collect at least max_lines + 2 newlines so we can safely drop any
            # partial leading line (and any split multi-byte UTF-8 sequence) when pos > 0.
            needed_newlines = max_lines + 2
            pos = file_size
            chunks: list[bytes] = []
            newline_count = 0
            while pos > 0 and newline_count < needed_newlines:
                read_size = min(chunk_size, pos)
                pos -= read_size
                f.seek(pos)
                chunk = f.read(read_size)
                chunks.append(chunk)
                newline_count += chunk.count(b"\n")
    except OSError:
        return [], 0

    chunks.reverse()
    raw = b"".join(chunks)
    if pos > 0:
        first_nl = raw.find(b"\n")
        if first_nl != -1:
            raw = raw[first_nl + 1:]

    lines = raw.decode("utf-8", errors="replace").splitlines()
    tail = lines[-max_lines:]
    return tail, len(lines)


def _format_compact(n: int | float | None) -> str:
    if n is None:
        return "?"
    val = float(n)
    if abs(val) >= 1_000_000:
        return f"{val / 1_000_000:.1f}M"
    if abs(val) >= 1_000:
        return f"{val / 1_000:.0f}k"
    return str(int(round(val)))


def _resolve_existing_rel(raw: str | None, repo_root: Path | None, role="resume") -> str | None:
    if repo_root is None:
        return None
    rel, _ = job_path(raw, repo_root, role)
    return rel if rel and (repo_root / rel).is_file() else None


def _resolve_resume_info(
    repo_root: Path | None,
    tool: str,
    status: str,
    active: bool,
    save_path: str | None,
    checkpoints: list[dict[str, Any]],
    run_start: dict[str, Any],
    run_end: dict[str, Any],
    episodes_done: int | None,
    total_episodes: int | None,
    items_done: int | None,
    total_items: int | None,
    epochs_done: int | None,
    total_epochs: int | None,
    active_info: dict[str, Any] | None,
) -> dict[str, Any]:
    empty = {
        "resumable": False,
        "resume_kind": None,
        "resume_state_path": None,
        "resume_command": None,
        "resume_note": None,
    }
    if active or status in ("held", "queued", "completed") or tool not in ("train_batch", "train_prob5", "distill", "label_bank"):
        return empty

    def _prog_str() -> str:
        if tool == "distill" and epochs_done is not None:
            tot = f" / {total_epochs}" if total_epochs else ""
            return f"epoch {epochs_done}{tot}"
        if tool == "label_bank" and items_done is not None:
            tot = f" / {_format_compact(total_items)}" if total_items else ""
            return f"{_format_compact(items_done)}{tot} pos"
        if episodes_done is not None:
            tot = f" / {_format_compact(total_episodes)}" if total_episodes else ""
            return f"{_format_compact(episodes_done)}{tot} eps"
        return "saved state"

    script_map = {
        "train_batch": "train_batch.py",
        "train_prob5": "train_prob5.py",
        "distill": "tools/distill.py",
    }

    # 1. Exact sidecar `.resume.pt` (preserves Adam + LR + schedule)
    if tool in script_map:
        state_cands: list[str | None] = [run_end.get("resume_state_path")]
        for ck in reversed(checkpoints):
            if ck.get("resume_state_path"):
                state_cands.append(ck.get("resume_state_path"))
        if save_path:
            state_cands.append(f"{save_path}.resume.pt")
        for cand in state_cands:
            rel = _resolve_existing_rel(cand, repo_root)
            if rel:
                script = script_map[tool]
                return {
                    "resumable": True,
                    "resume_kind": "exact_state",
                    "resume_state_path": rel,
                    "resume_command": f"caffeinate -i .venv/bin/python {script} --resume-state {shlex.quote(rel)}",
                    "resume_note": f"Saved at {_prog_str()} · Adam + LR preserved",
                }

    # 2. A graceful pause writes an NPZ. A crash may leave only the shard journal.
    if tool == "label_bank" and status not in ("running", "starting", "queued", "stopping"):
        part_cands: list[str | None] = [run_end.get("resume_state_path")]
        if save_path:
            part_cands.extend(f"{save_path}{suffix}" for suffix in label_bank.PARTIAL_SUFFIXES)
        for ck in reversed(checkpoints):
            part_cands.extend([ck.get("resume_state_path"), ck.get("path")])
        for cand in part_cands:
            rel = _resolve_existing_rel(cand, repo_root)
            if rel and rel.endswith(label_bank.PARTIAL_SUFFIXES):
                settings = label_bank.saved_recipe(run_start, active_info or {})
                settings["save_path"] = rel.rsplit(".partial.", 1)[0]
                return {
                    "resumable": True,
                    "resume_kind": "partial_bank",
                    "resume_state_path": rel,
                    "resume_command": label_bank.resume_command(settings),
                    "label_bank_settings": settings,
                    "resume_note": f"Partial bank at {_prog_str()} · deterministic resume",
                }

    # 3. Fallback checkpoint `.pt` (weights only, fresh Adam)
    if tool in script_map:
        ckpt_cands: list[str | None] = []
        for ck in reversed(checkpoints):
            if ck.get("kind") == "interrupt" and ck.get("path"):
                ckpt_cands.append(ck["path"])
        for ck in reversed(checkpoints):
            if ck.get("path"):
                ckpt_cands.append(ck["path"])
        if save_path and save_path.endswith(".pt"):
            ckpt_cands.append(save_path)
        for cand in ckpt_cands:
            rel = _resolve_existing_rel(cand, repo_root, "model")
            if rel:
                script = script_map[tool]
                rem_flag = ""
                if episodes_done is not None and total_episodes and total_episodes > episodes_done:
                    rem_flag = f" --num-episodes {int(total_episodes - episodes_done)}"
                return {
                    "resumable": True,
                    "resume_kind": "checkpoint_only",
                    "resume_state_path": rel,
                    "resume_command": f"caffeinate -i .venv/bin/python {script} --resume {shlex.quote(rel)}{rem_flag}",
                    "resume_note": f"Saved checkpoint at {_prog_str()} · weights only (fresh Adam)",
                }

    return empty


def _parse_metrics_file_cached(metrics_path: Path) -> tuple[dict[str, Any], os.stat_result | None]:
    """Parse raw JSONL records from `metrics_path` with `(mtime_ns, size)` caching."""
    try:
        st = metrics_path.stat()
    except OSError:
        return {
            "series": [],
            "checkpoints": [],
            "evals": [],
            "run_start": {},
            "run_end": {},
            "last_point": {},
        }, None

    path_key = str(metrics_path.resolve())
    with _METRICS_JSONL_CACHE_LOCK:
        cached = _METRICS_JSONL_CACHE.get(path_key)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            return cached[2], st

    series: list[dict[str, Any]] = []
    checkpoints: list[dict[str, Any]] = []
    evals: list[dict[str, Any]] = []
    run_start: dict[str, Any] = {}
    run_end: dict[str, Any] = {}
    last_point: dict[str, Any] = {}
    prev_episodes = 0

    try:
        raw_lines = metrics_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        raw_lines = []

    for raw in raw_lines:
        raw = raw.strip()
        if not raw:
            continue
        try:
            ev = json.loads(raw)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        kind = ev.get("event")
        if kind == "run_start":
            # A CLI resume can append to the same log. A previous interrupt
            # must not expose another Resume button for the new process.
            if ev.get("tool") == "label_bank":
                run_end = {}
                checkpoints.clear()
                last_point = {}
            run_start = ev
        elif kind == "run_end":
            run_end = ev
        elif kind == "checkpoint":
            checkpoints.append({
                "ts": ev.get("ts"),
                "path": ev.get("path") or ev.get("save_path"),
                "episodes": ev.get("episodes"),
                "round": ev.get("round"),
                "kind": ev.get("kind"),
                "resume_state_path": ev.get("resume_state_path"),
            })
        elif kind == "eval":
            evals.append({
                "ts": ev.get("ts"),
                "mean_meq": _safe_float(ev.get("mean_meq")),
                "ci_lo": _safe_float(ev.get("ci_lo")),
                "ci_hi": _safe_float(ev.get("ci_hi")),
                "se_meq": _safe_float(ev.get("se_meq")),
                "pair_z": _safe_float(ev.get("pair_z")),
                "games_over_128": ev.get("games_over_128"),
                "pairs": ev.get("pairs"),
                "games": ev.get("games"),
                "side1": ev.get("side1") or run_start.get("side1"),
                "side2": ev.get("side2") or run_start.get("side2"),
                "backend": ev.get("backend"),
                "variance_factor": _safe_float(ev.get("variance_factor")),
            })
        elif kind in ("round", "epoch", "progress"):
            ep = ev.get("episodes")
            pool = ev.get("pool_size")
            avg_len = _safe_float(ev.get("avg_game_len"))
            if avg_len is None and pool and ep is not None:
                delta_ep = max(1, int(ep) - prev_episodes) if int(ep) > prev_episodes else max(1, int(ep))
                avg_len = round(float(pool) / delta_ep, 1)
            if ep is not None:
                prev_episodes = int(ep)
            point = {
                "ts": ev.get("ts"),
                "event": kind,
                "phase": ev.get("phase"),
                "round": ev.get("round"),
                "epoch": ev.get("epoch"),
                "total_epochs": ev.get("total_epochs") or run_start.get("total_epochs"),
                "episodes": ev.get("episodes"),
                "total_episodes": ev.get("total_episodes") or run_start.get("total_episodes"),
                "items": ev.get("items"),
                "total_items": ev.get("total_items") or run_start.get("total_items"),
                "loss": _safe_float(ev.get("loss")),
                "loss_raw_missing": ("loss" in ev and ev.get("loss") is None),
                "val_loss": _safe_float(ev.get("val_loss")),
                "val_mae": _safe_float(ev.get("val_mae")),
                "lr": _safe_float(ev.get("lr")),
                "ep_per_sec": _safe_float(ev.get("ep_per_sec") or ev.get("items_per_sec")),
                "collect_s": _safe_float(ev.get("collect_s")),
                "train_s": _safe_float(ev.get("train_s")),
                "pool_size": ev.get("pool_size"),
                "avg_game_len": avg_len,
                "discarded_overlong": ev.get("discarded_overlong"),
                "elapsed_s": _safe_float(ev.get("elapsed_s")),
                "eta_s": _safe_float(ev.get("eta_s")),
                "collector_backend": ev.get("collector_backend") or run_start.get("collector_backend"),
            }
            series.append(point)
            last_point = point

    parsed_file = {
        "series": series,
        "checkpoints": checkpoints,
        "evals": evals,
        "run_start": run_start,
        "run_end": run_end,
        "last_point": last_point,
    }
    with _METRICS_JSONL_CACHE_LOCK:
        _METRICS_JSONL_CACHE[path_key] = (st.st_mtime_ns, st.st_size, parsed_file)
    return parsed_file, st


def _matches_execution(event: dict, run_id: str, info: dict) -> bool:
    return event.get("run_id", run_id) == run_id and (
        "execution_id" not in event or event["execution_id"] == info.get("execution_id")
    )


def worker_reported_pause(path: Path, run_id: str, info: dict) -> bool:
    """Check only the final records while the job manager holds its lock."""
    lines, _ = _read_tail_lines(path, max_lines=10)
    for line in reversed(lines):
        try:
            event = json.loads(line)
        except (ValueError, RecursionError):
            continue
        if not isinstance(event, dict):
            continue
        if event.get("event") == "run_end":
            return _matches_execution(event, run_id, info) and event.get("status") == "interrupted"
        if event.get("event") == "run_start":
            break
    return False


def _matching_metrics(path: Path, run_id: str, info: dict | None):
    parsed, stat = _parse_metrics_file_cached(path)
    if info and any(not _matches_execution(parsed[key], run_id, info) for key in ("run_start", "run_end")):
        # An unrelated execution must not supply a result or resume files.
        return {"run_start": {}, "run_end": {}, "series": [], "checkpoints": [],
                "evals": [], "last_point": {}}, stat
    return parsed, stat


def reconcile_job(repo_root: Path, run_id: str, record: dict, table: dict | None) -> dict:
    def last_event():
        try:
            path = repo_root / "runs" / run_id / "metrics.jsonl"
            return _matching_metrics(path, run_id, record)[0]["run_end"]
        except (OSError, ValueError, TypeError, RecursionError):
            return {}

    return lifecycle.reconcile(record, table, last_event)


def _disk_job(repo_root: Path, run_id: str) -> dict:
    record = lifecycle.read_record(repo_root, run_id)
    if lifecycle.pending(record):
        return reconcile_job(repo_root, run_id, record, lifecycle.processes())
    return record


def parse_metrics_jsonl(
    metrics_path: Path,
    run_id: str,
    log_path: Path | None = None,
    active_info: dict[str, Any] | None = None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Parse a `runs/<run_id>/metrics.jsonl` into structured run summary + chart series."""
    parsed_file, metrics_st = _matching_metrics(metrics_path, run_id, active_info)
    series = list(parsed_file["series"])
    checkpoints = list(parsed_file["checkpoints"])
    evals = list(parsed_file["evals"])
    run_start = parsed_file["run_start"]
    run_end = parsed_file["run_end"]
    last_point = parsed_file["last_point"]

    # Determine status
    active = bool(active_info and active_info.get("active"))
    if active_info and active_info.get("recovered"):
        status = active_info["status"]
    elif active:
        state = active_info.get("status")
        status = state if state in ("starting", "stopping", "unknown") else "running"
    elif active_info and active_info.get("status") == "killed":
        status = "killed"
    elif run_end and str(run_end.get("status") or "").lower() == "interrupted":
        status = "interrupted"
    elif active_info and active_info.get("status"):
        status = active_info["status"]
    elif run_end:
        st_raw = str(run_end.get("status") or "completed").lower()
        if st_raw in ("ok", "success", "completed", "done"):
            status = "completed"
        elif st_raw == "interrupted":
            status = "interrupted"
        elif st_raw in ("stopped", "cancelled", "terminated"):
            status = "stopped"
        else:
            status = "failed"
    elif series or run_start:
        # Check if file was updated within last 60s
        age = (time.time() - metrics_st.st_mtime) if metrics_st is not None else 9999
        status = "running" if age < 60 else "stopped"
    else:
        status = "log_only"

    # Compute progress_pct & remaining episodes
    episodes = run_end.get("episodes_done") if run_end.get("episodes_done") is not None else (last_point.get("episodes") or run_end.get("episodes"))
    total_episodes = last_point.get("total_episodes") or run_start.get("total_episodes")
    episodes_done = int(episodes) if episodes is not None else None
    episodes_remaining = (
        max(0, int(total_episodes) - episodes_done)
        if (episodes_done is not None and total_episodes is not None)
        else None
    )
    items = last_point.get("items") or run_end.get("items")
    total_items = last_point.get("total_items") or run_start.get("total_items")
    current_round = last_point.get("round") or last_point.get("epoch")
    total_rounds = run_start.get("total_rounds") or run_start.get("total_epochs") or run_start.get("epochs") or last_point.get("total_epochs")
    epochs_done = last_point.get("epoch") or run_end.get("epoch_done")
    total_epochs = run_start.get("total_epochs") or run_start.get("epochs") or last_point.get("total_epochs")

    progress_pct = 0.0
    if status == "completed":
        progress_pct = 100.0
    elif episodes is not None and total_episodes:
        progress_pct = min(100.0, round(100.0 * float(episodes) / float(total_episodes), 1))
    elif items is not None and total_items:
        progress_pct = min(100.0, round(100.0 * float(items) / float(total_items), 1))
    elif current_round is not None and total_rounds:
        progress_pct = min(100.0, round(100.0 * float(current_round) / float(total_rounds), 1))

    collect_s = last_point.get("collect_s")
    train_s = last_point.get("train_s")
    collect_pct = None
    if collect_s is not None and train_s is not None and (collect_s + train_s) > 0:
        collect_pct = round(100.0 * collect_s / (collect_s + train_s), 1)

    tool = (
        (active_info or {}).get("tool")
        or run_start.get("tool")
        or run_end.get("tool")
        or "unknown"
    )
    stage_id = (active_info or {}).get("stage_id") or run_start.get("stage_id")
    track = (active_info or {}).get("track") or run_start.get("track") or run_start.get("game_mode")
    if tool == "label_bank" and not track:
        track = run_start.get("mode")
    if track in label_bank.PROB5_MODES:
        track = "cubeless_prob5"
    elif track == "cubeful":
        track = "cubeful-money"

    hidden = run_start.get("hidden_sizes") or run_start.get("hidden")
    if isinstance(hidden, list) and hidden:
        arch_label = f"{len(hidden)}L [{','.join(str(x) for x in hidden)}]"
    elif isinstance(hidden, str) and hidden:
        parts = [p.strip() for p in hidden.split(",") if p.strip()]
        arch_label = f"{len(parts)}L [{','.join(parts)}]"
    else:
        arch_label = (active_info or {}).get("arch_label")

    started_at = run_start.get("ts") or (active_info or {}).get("started_at")
    if not started_at and metrics_st is not None:
        started_at = datetime.fromtimestamp(metrics_st.st_mtime, tz=timezone.utc).isoformat()
    ended_at = run_end.get("ts") or (active_info or {}).get("ended_at")

    elapsed_s = last_point.get("elapsed_s") or _safe_float(run_end.get("elapsed_s"))
    if elapsed_s is None and active_info and active_info.get("started_epoch"):
        # A finished job stopped its clock at `ended_at`; only a live one counts up to now.
        end_epoch = time.time() if active else None
        if not active and ended_at:
            try:
                end_epoch = datetime.fromisoformat(str(ended_at)).timestamp()
            except ValueError:
                pass
        if end_epoch is not None:
            elapsed_s = max(0.0, round(end_epoch - float(active_info["started_epoch"]), 1))

    inferred_root = repo_root
    if inferred_root is None and metrics_path.parent.parent.name == "runs":
        inferred_root = metrics_path.parent.parent.parent

    save_path_resolved = run_end.get("final_checkpoint") or run_start.get("save_path") or run_start.get("out") or (active_info or {}).get("save_path")
    cmd_resolved = (active_info or {}).get("command") or run_start.get("command")
    resume_info = _resolve_resume_info(
        repo_root=inferred_root,
        tool=tool,
        status=status,
        active=active,
        save_path=save_path_resolved,
        checkpoints=checkpoints,
        run_start=run_start,
        run_end=run_end,
        episodes_done=episodes_done,
        total_episodes=int(total_episodes) if total_episodes is not None else None,
        items_done=int(items) if items is not None else None,
        total_items=int(total_items) if total_items is not None else None,
        epochs_done=int(epochs_done) if epochs_done is not None else None,
        total_epochs=int(total_epochs) if total_epochs is not None else None,
        active_info=active_info,
    )

    summary = {
        "run_id": run_id,
        "tool": tool,
        "status": status,
        "stage_id": stage_id,
        "track": track,
        "started_at": started_at,
        "ended_at": ended_at,
        "elapsed_s": elapsed_s,
        "eta_s": last_point.get("eta_s"),
        "progress_pct": progress_pct,
        "current_round": current_round,
        "total_rounds": total_rounds,
        "episodes": episodes_done,
        "episodes_done": episodes_done,
        "episodes_remaining": episodes_remaining,
        "total_episodes": total_episodes,
        "items": items,
        "total_items": total_items,
        "phase": last_point.get("phase"),
        "ep_per_sec": last_point.get("ep_per_sec"),
        "loss": last_point.get("loss"),
        "val_loss": last_point.get("val_loss"),
        "lr": last_point.get("lr"),
        "collect_s": collect_s,
        "train_s": train_s,
        "collect_pct": collect_pct,
        "pool_size": last_point.get("pool_size"),
        "avg_game_len": last_point.get("avg_game_len"),
        "discarded_overlong": last_point.get("discarded_overlong"),
        "collector_backend": last_point.get("collector_backend") or run_start.get("collector_backend"),
        "device": run_start.get("device") or (active_info or {}).get("device"),
        "oneply": bool(run_start.get("oneply") if "oneply" in run_start else (active_info or {}).get("oneply", False)),
        "arch_label": arch_label,
        "base_ckpt": run_start.get("base_ckpt") or run_start.get("resume") or (active_info or {}).get("base_ckpt"),
        "save_path": save_path_resolved,
        "command": cmd_resolved,
        "metrics_path": str(metrics_path) if metrics_st is not None else None,
        "log_path": str(log_path) if (log_path and log_path.is_file()) else None,
        "pid": (active_info or {}).get("pid"),
        "execution_id": (active_info or {}).get("execution_id"),
        "recovered": bool((active_info or {}).get("recovered")),
        "recovery_note": (active_info or {}).get("recovery_note"),
        "persistence_error": (active_info or {}).get("persistence_error"),
        "active": active,
        "resumed_from": (active_info or {}).get("resumed_from") or run_start.get("resumed_from"),
        "graceful_stop_timeout_s": (active_info or {}).get("graceful_stop_timeout_s") if status == "stopping" else None,
        "resources": (active_info or {}).get("resources"),
        "depends_on": list((active_info or {}).get("depends_on") or []),
        "cancel_reason": (active_info or {}).get("cancel_reason"),
        "error": (active_info or {}).get("error"),
        "auto_eval_error": (active_info or {}).get("auto_eval_error"),
        "latest_eval": evals[-1] if evals else None,
        **resume_info,
    }
    return {
        "run": summary,
        "series": series,
        "checkpoints": checkpoints,
        "evals": evals,
    }


def _recent_entries(root, directory):
    entries = (p for p in directory.iterdir() if confined(root, p) and p.exists())
    return sorted(entries, key=lambda p: p.stat().st_mtime, reverse=True)


def _fallback_log(root, directory, default):
    for pattern in ("*.log", "*.txt"):
        for path in directory.glob(pattern):
            if confined(root, path) and path.is_file():
                return path
    return default


def scan_runs(
    repo_root: Path,
    managed_jobs: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Scan `runs/*/metrics.jsonl`, managed in-memory jobs, and plain text logs in `runs/` & `logs/`."""
    managed = managed_jobs or {}
    runs_list: list[dict[str, Any]] = []
    all_evals: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    runs_dir = repo_root / "runs"
    if confined(repo_root, runs_dir) and runs_dir.is_dir():
        for entry in _recent_entries(repo_root, runs_dir):
            if entry.is_dir():
                run_id = entry.name
                if not safe_run(repo_root, run_id):
                    continue
                seen_ids.add(run_id)
                metrics_path = entry / "metrics.jsonl"
                log_path = entry / "stdout.log"
                if not log_path.is_file():
                    # pick first .log/.txt inside subdir if any
                    log_path = _fallback_log(repo_root, entry, log_path)
                meta_info = managed.get(run_id) or _disk_job(repo_root, run_id)
                parsed = parse_metrics_jsonl(metrics_path, run_id, log_path=log_path, active_info=meta_info, repo_root=repo_root)
                runs_list.append(parsed["run"])
                all_evals.extend(parsed["evals"])
            elif entry.is_file() and entry.suffix in (".log", ".txt"):
                run_id = f"log_{entry.stem}"
                if run_id in seen_ids:
                    continue
                seen_ids.add(run_id)
                st = entry.stat()
                runs_list.append({
                    "run_id": run_id,
                    "tool": "log",
                    "status": "log_only",
                    "stage_id": None,
                    "track": None,
                    "started_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                    "ended_at": None,
                    "elapsed_s": None,
                    "eta_s": None,
                    "progress_pct": 100.0,
                    "current_round": None,
                    "total_rounds": None,
                    "episodes": None,
                    "total_episodes": None,
                    "items": None,
                    "total_items": None,
                    "ep_per_sec": None,
                    "loss": None,
                    "val_loss": None,
                    "lr": None,
                    "collect_s": None,
                    "train_s": None,
                    "collect_pct": None,
                    "pool_size": None,
                    "avg_game_len": None,
                    "discarded_overlong": None,
                    "collector_backend": None,
                    "device": None,
                    "arch_label": None,
                    "base_ckpt": None,
                    "save_path": None,
                    "command": None,
                    "metrics_path": None,
                    "log_path": str(entry),
                    "pid": None,
                    "active": False,
                    "episodes_done": None,
                    "episodes_remaining": None,
                    "resumed_from": None,
                    "graceful_stop_timeout_s": None,
                    "resumable": False,
                    "resume_kind": None,
                    "resume_state_path": None,
                    "resume_command": None,
                    "resume_note": None,
                })

    # Include any plain text logs in logs/
    logs_dir = repo_root / "logs"
    if confined(repo_root, logs_dir) and logs_dir.is_dir():
        for entry in _recent_entries(repo_root, logs_dir):
            if entry.is_file() and entry.suffix in (".log", ".txt"):
                run_id = f"logs_{entry.stem}"
                if run_id in seen_ids:
                    continue
                seen_ids.add(run_id)
                st = entry.stat()
                runs_list.append({
                    "run_id": run_id,
                    "tool": "log",
                    "status": "log_only",
                    "stage_id": None,
                    "track": None,
                    "started_at": datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).isoformat(),
                    "ended_at": None,
                    "elapsed_s": None,
                    "eta_s": None,
                    "progress_pct": 100.0,
                    "current_round": None,
                    "total_rounds": None,
                    "episodes": None,
                    "total_episodes": None,
                    "items": None,
                    "total_items": None,
                    "ep_per_sec": None,
                    "loss": None,
                    "val_loss": None,
                    "lr": None,
                    "collect_s": None,
                    "train_s": None,
                    "collect_pct": None,
                    "pool_size": None,
                    "avg_game_len": None,
                    "discarded_overlong": None,
                    "collector_backend": None,
                    "device": None,
                    "arch_label": None,
                    "base_ckpt": None,
                    "save_path": None,
                    "command": None,
                    "metrics_path": None,
                    "log_path": str(entry),
                    "pid": None,
                    "active": False,
                    "episodes_done": None,
                    "episodes_remaining": None,
                    "resumed_from": None,
                    "graceful_stop_timeout_s": None,
                    "resumable": False,
                    "resume_kind": None,
                    "resume_state_path": None,
                    "resume_command": None,
                    "resume_note": None,
                })

    # Include managed jobs whose run dir might not yet exist on disk
    for run_id, info in managed.items():
        if run_id in seen_ids or not safe_run(repo_root, run_id):
            continue
        metrics_path = repo_root / "runs" / run_id / "metrics.jsonl"
        log_path = repo_root / "runs" / run_id / "stdout.log"
        parsed = parse_metrics_jsonl(metrics_path, run_id, log_path=log_path, active_info=info, repo_root=repo_root)
        runs_list.append(parsed["run"])

    # Sort: active first, then newest started_at
    runs_list.sort(key=lambda r: (0 if r["active"] else 1, r.get("started_at") or ""), reverse=False)
    # Keep active first, non-active descending by started_at
    active_runs = [r for r in runs_list if r["active"]]
    inactive_runs = sorted([r for r in runs_list if not r["active"]], key=lambda r: r.get("started_at") or "", reverse=True)
    ordered = active_runs + inactive_runs

    return {
        "active_job": active_runs[0] if active_runs else None,
        "runs": ordered,
        "evals": all_evals,
    }


def read_run_detail(
    repo_root: Path,
    run_id: str,
    managed_jobs: dict[str, dict[str, Any]] | None = None,
    log_tail: int = 200,
) -> dict[str, Any] | None:
    """Return detailed run object (summary + time series + checkpoints + evals + log tail)."""
    # Guard against path traversal
    if not safe_run(repo_root, run_id):
        return None
    managed = (managed_jobs or {}).get(run_id)
    run_dir = repo_root / "runs" / run_id
    if run_dir.is_dir() or managed:
        metrics_path = run_dir / "metrics.jsonl"
        log_path = run_dir / "stdout.log"
        if not log_path.is_file() and run_dir.is_dir():
            log_path = _fallback_log(repo_root, run_dir, log_path)
        meta_info = managed or _disk_job(repo_root, run_id)
        parsed = parse_metrics_jsonl(metrics_path, run_id, log_path=log_path, active_info=meta_info, repo_root=repo_root)
        lines, _total = _read_tail_lines(log_path, max_lines=log_tail)
        return {**parsed, "log_tail": lines}

    # Check log_only entries
    if run_id.startswith("log_"):
        stem = run_id[len("log_"):]
        for ext in (".log", ".txt"):
            p = repo_root / "runs" / f"{stem}{ext}"
            if confined(repo_root, p) and p.is_file():
                lines, _ = _read_tail_lines(p, max_lines=log_tail)
                return {
                    "run": {"run_id": run_id, "tool": "log", "status": "log_only", "log_path": str(p), "active": False},
                    "series": [],
                    "checkpoints": [],
                    "evals": [],
                    "log_tail": lines,
                }
    if run_id.startswith("logs_"):
        stem = run_id[len("logs_"):]
        for ext in (".log", ".txt"):
            p = repo_root / "logs" / f"{stem}{ext}"
            if confined(repo_root, p) and p.is_file():
                lines, _ = _read_tail_lines(p, max_lines=log_tail)
                return {
                    "run": {"run_id": run_id, "tool": "log", "status": "log_only", "log_path": str(p), "active": False},
                    "series": [],
                    "checkpoints": [],
                    "evals": [],
                    "log_tail": lines,
                }
    return None


def read_run_log(
    repo_root: Path,
    run_id: str,
    tail: int = 200,
) -> dict[str, Any] | None:
    if not safe_run(repo_root, run_id):
        return None
    candidates = [
        repo_root / "runs" / run_id / "stdout.log",
    ]
    if run_id.startswith("log_"):
        stem = run_id[len("log_"):]
        candidates.extend([repo_root / "runs" / f"{stem}.log", repo_root / "runs" / f"{stem}.txt"])
    if run_id.startswith("logs_"):
        stem = run_id[len("logs_"):]
        candidates.extend([repo_root / "logs" / f"{stem}.log", repo_root / "logs" / f"{stem}.txt"])

    for p in candidates:
        if confined(repo_root, p) and p.is_file():
            lines, total = _read_tail_lines(p, max_lines=tail)
            return {"run_id": run_id, "lines": lines, "total_lines": total}
    if (repo_root / "runs" / run_id).is_dir():
        return {"run_id": run_id, "lines": [], "total_lines": 0}
    return None


# ---------------------------------------------------------------------------
# System Readiness Inspector & Certification Gates
# ---------------------------------------------------------------------------


def _quick_cmd(cmd: list[str], cwd: Path, timeout: float = 2.0) -> str | None:
    try:
        out = subprocess.check_output(cmd, cwd=str(cwd), stderr=subprocess.STDOUT, timeout=timeout, text=True)
        return out.strip()
    except Exception:
        return None


def _first_match(path: Path, pattern: str) -> str:
    """First group of `pattern` in the file, or "" when either is missing."""
    try:
        found = re.search(pattern, path.read_text(encoding="utf-8"), re.M)
    except (OSError, UnicodeDecodeError):
        return ""
    return found.group(1).strip() if found else ""


def _inspect_about(repo_root: Path) -> dict[str, Any]:
    """Version, commit, copyright and build facts for the About dialog. Unknown values are empty."""
    head = (_quick_cmd(["git", "log", "-1", "--format=%H %cs"], repo_root) or "").split()
    known = len(head) == 2 and re.fullmatch(r"[0-9a-f]{40,64}", head[0]) is not None
    changes = _quick_cmd(["git", "--no-optional-locks", "status", "--porcelain", "--untracked-files=no"], repo_root) if known else None

    def package(name: str) -> str:
        for info in (repo_root / ".venv" / "lib").glob(f"python*/site-packages/{name}-*.dist-info"):
            return info.name.removesuffix(".dist-info").removeprefix(f"{name}-")
        return ""

    return {
        # The Rust workspace carries the release number of all of PureTD.
        "version": _first_match(repo_root / "rust" / "Cargo.toml", r'^version = "([^"]+)"'),
        "commit": head[0] if known else "",
        "commit_date": head[1] if known else "",
        "modified": None if changes is None else bool(changes),
        "copyright": _first_match(repo_root / "LICENSE", r"^Copyright (.+)$"),
        "license": _first_match(repo_root / "LICENSE", r"\A(.+)$"),
        "c_api_abi": _first_match(repo_root / "c_api" / "puretd.h", r"^#define BGC_ABI_VERSION (\d+)"),
        "torch": package("torch"),
        "mlx": package("mlx"),
        "macos": platform.mac_ver()[0],
        "chip": _quick_cmd(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], repo_root) or "",
    }


def inspect_system(repo_root: Path, force: bool = False) -> dict[str, Any]:
    """Inspect M4 Pro environment readiness (cached 15s per repo_root for fast polling)."""
    root_key = str(repo_root.resolve())
    now = time.monotonic()
    with _SYSTEM_CACHE_LOCK:
        cached = _SYSTEM_CACHE.get(root_key)
        if not force and cached is not None and (now - cached[0]) < _SYSTEM_CACHE_TTL_S:
            return cached[1]

    venv_py = repo_root / ".venv" / "bin" / "python"
    venv_ok = venv_py.is_file()
    py_ver = platform.python_version()
    if venv_ok:
        v_out = _quick_cmd([str(venv_py), "-c", "import sys; print(sys.version.split()[0])"], repo_root)
        if v_out:
            py_ver = v_out

    # Check MLX presence quickly via site-packages glob (avoids slow import on every poll)
    mlx_ok = False
    mlx_detail = "Not installed in .venv"
    if venv_ok:
        sp = list((repo_root / ".venv" / "lib").glob("python*/site-packages/mlx"))
        if sp:
            mlx_ok = True
            mlx_detail = "Apple Silicon Metal GPU trainer ready (--device mlx)"

    neon_so = repo_root / "c_api" / "libpuretd_neon.so"
    neon_ok = neon_so.is_file()
    neon_kb = round(neon_so.stat().st_size / 1024.0, 1) if neon_ok else 0.0

    rust_venv_py = repo_root / "rust" / "puretd-py" / ".venv" / "bin" / "python"
    rust_rs_ok = rust_venv_py.is_file()
    if not rust_rs_ok and venv_ok:
        rust_rs_ok = bool(list((repo_root / ".venv" / "lib").glob("python*/site-packages/puretd_rs*")))

    bearoff_bin = repo_root / "local-exports" / "bg_bearoff_c.bin"
    bearoff_ok = bearoff_bin.is_file()
    bearoff_mb = round(bearoff_bin.stat().st_size / (1024 * 1024), 1) if bearoff_ok else 0.0

    gnubg_path = shutil.which(resolve_gnubg_command())
    gnubg_ok = gnubg_path is not None

    label_bank_bin = repo_root / "rust" / "target" / "release" / "examples" / "label_bank"
    label_bank_src = repo_root / "rust" / "puretd-search" / "examples" / "label_bank.rs"
    label_bank_ok = label_bank_bin.is_file() or label_bank_src.is_file()
    label_bank_detail = (
        "Compiled release binary ready"
        if label_bank_bin.is_file()
        else ("Source ready (builds via cargo run --release)" if label_bank_src.is_file() else "Not yet built")
    )

    du = shutil.disk_usage(repo_root)
    disk_free_gb = round(du.free / (1024 ** 3), 1)

    git_branch = _quick_cmd(["git", "branch", "--show-current"], repo_root) or "unknown"
    git_commit = _quick_cmd(["git", "rev-parse", "--short", "HEAD"], repo_root) or "unknown"

    gates = [
        {
            "tier": "Tier 1",
            "name": "Fast Screening Gate",
            "pairs": 5000,
            "games": 10000,
            "ci_target_meq": 4.0,
            "runtime_m4": "~1 min (neon) / ~1.3 min (rust)",
            "criteria": [
                "Cubeful VR H2H vs incumbent: 95% CI half-width ±4.0 mEq (prob5 ±1.7 mEq)",
                "Pass to Tier 2 if point estimate > 0 or CI overlaps positive gain",
                "Check luck_centering |pair_z| < 3.0 and games_over_128 == 0",
            ],
        },
        {
            "tier": "Tier 2",
            "name": "Promotion Gate",
            "pairs": 25000,
            "games": 50000,
            "ci_target_meq": 1.8,
            "runtime_m4": "~4.5 min vs incumbent + ~35 min vs gnubg-ext",
            "criteria": [
                "Cubeful: strictly positive 95% CI vs incumbent (±1.8 mEq) and vs gnubg-ext 0-ply",
                "Prob5: strictly positive 95% CI vs incumbent (±0.75 mEq)",
                "Zero regression at 2-ply (1,000-pair Rust 2-ply H2H check) — prevents rank-loss distortion",
            ],
        },
        {
            "tier": "Tier 3",
            "name": "Grandmaster Certification & Ship",
            "pairs": 100000,
            "games": 200000,
            "ci_target_meq": 0.9,
            "runtime_m4": "~18–30 min VR + BGNV export & Rust parity",
            "criteria": [
                "200k–500k game VR H2H (±0.6–0.9 mEq cubeful / ±0.35 mEq prob5)",
                "0-ply Cubeful 4L target: PR <= 0.60 (>= +105 mEq vs gnubg0); 5L-wide: PR <= 0.50 (>= +115 mEq)",
                "0-ply Prob5 target: 4L >= +55 mEq, 5L-wide >= +60 mEq vs gnubg0",
                "Export BGNV v2 via export_bgnv_stdlib.py + cargo test --release 0-ULP determinism green",
            ],
        },
    ]

    reference_benchmarks = [
        {"name": "4L Prod Cubeful (4e25e4f7)", "track": "cubeful-money", "vs_gnubg0": "+94.1 [+93.3, +94.9]", "vs_gnubg1": "+36.7 [+36.0, +37.5]", "xg_pr": "0.72 [0.68, 0.76]", "notes": "563k params, 400k VR"},
        {"name": "5L Wide Cubeful (16039ea7)", "track": "cubeful-money", "vs_gnubg0": "+106.8 [+105.5, +108.0]", "vs_gnubg1": "~+49 (est.)", "xg_pr": "~0.60 (est.)", "notes": "1.07M params, +12.6 over 4L prod"},
        {"name": "4L Prod Prob5 (88b03c1c)", "track": "cubeless_prob5", "vs_gnubg0": "+48.5 [+48.1, +48.8]", "vs_gnubg1": "+15.0 (est.)", "xg_pr": "1.13 (Janowski)", "notes": "562k params, 400k VR"},
        {"name": "5L Wide Prob5 (b8d4306c)", "track": "cubeless_prob5", "vs_gnubg0": "+55.6 [+55.1, +56.1]", "vs_gnubg1": "~+22 (est.)", "xg_pr": "~0.98 (est.)", "notes": "1.07M params, +7.2 over 4L prod"},
        {"name": "Rust 2-Ply vs 1-Ply (4L cf)", "track": "cubeful-money", "vs_gnubg0": "+18.24 mEq (2v1 VR)", "vs_gnubg1": "—", "xg_pr": "≤ 0.20 (est.)", "notes": "Untapped 1-ply Bellman ceiling"},
        {"name": "Rust 2-Ply vs 1-Ply (Janowski)", "track": "cubeless_prob5", "vs_gnubg0": "+24.86 mEq (2v1 VR)", "vs_gnubg1": "—", "xg_pr": "—", "notes": "3-ply cube cuts contact PR -68.5%"},
    ]

    data = {
        "host": platform.node(),
        "platform": f"{platform.system()} {platform.machine()}",
        "cpu_count": os.cpu_count() or 14,
        "disk_free_gb": disk_free_gb,
        "l2_budget_mb": L2_BUDGET_MB,
        "repo_root": str(repo_root),
        "git_branch": git_branch,
        "git_commit": git_commit,
        "about": {**_inspect_about(repo_root), "python": py_ver if venv_ok else ""},
        "checks": {
            "venv": {
                "ok": venv_ok,
                "label": ".venv Python",
                "detail": f"Python {py_ver}" if venv_ok else "Missing .venv",
                "path": str(venv_py),
            },
            "mlx": {
                "ok": mlx_ok,
                "label": "MLX Metal GPU",
                "detail": mlx_detail,
                "path": str(repo_root / "puretd" / "training" / "mlx_trainer.py"),
            },
            "libpuretd_neon": {
                "ok": neon_ok,
                "label": "NEON C-API",
                "detail": f"libpuretd_neon.so ({neon_kb} KB)" if neon_ok else "Run: bash c_api/build.sh neon",
                "path": str(neon_so),
            },
            "puretd_rs": {
                "ok": rust_rs_ok,
                "label": "Rust puretd_rs",
                "detail": "rust/puretd-py/.venv ready" if rust_venv_py.is_file() else ("Installed in .venv" if rust_rs_ok else "Missing puretd_rs"),
                "path": str(rust_venv_py if rust_venv_py.is_file() else venv_py),
            },
            "bearoff_db": {
                "ok": bearoff_ok,
                "label": "Bearoff DB",
                "detail": f"bg_bearoff_c.bin ({bearoff_mb} MB)" if bearoff_ok else "Run build_bearoff",
                "path": str(bearoff_bin),
            },
            "gnubg": {
                "ok": gnubg_ok,
                "label": "GNUbg 1.08",
                "detail": f"Found at {gnubg_path} (set GNUBG_CMD)" if gnubg_ok else "gnubg binary not found",
                "path": gnubg_path or "",
            },
            "label_bank_bin": {
                "ok": label_bank_ok,
                "label": "Rust ExIt Labeler",
                "detail": label_bank_detail,
                "path": str(label_bank_bin if label_bank_bin.is_file() else label_bank_src),
            },
        },
        "gates": gates,
        "reference_benchmarks": reference_benchmarks,
    }
    with _SYSTEM_CACHE_LOCK:
        _SYSTEM_CACHE[root_key] = (now, data)
    return data


# ---------------------------------------------------------------------------
# Grandmaster 4-Phase Pipeline State Machine
# ---------------------------------------------------------------------------


def _build_track_pipeline(
    repo_root: Path,
    track: str,
    runs: list[dict[str, Any]],
    system_checks: dict[str, Any],
) -> dict[str, Any]:
    is_cf = track == "cubeful-money"
    tag = "cf" if is_cf else "p5"
    train_tool = "train_batch" if is_cf else "train_prob5"
    game_mode = "cubeful-money" if is_cf else "cubeless-money"
    neon_workers = max(1, os.cpu_count() or 14)
    in_dim = 200 if is_cf else 196
    out_dim = 1 if is_cf else 5
    w_4l_1ply = recommended_collect_workers(
        in_dim, [512, 512, 256, 256], out_dim, backend="neon", oneply=True, device="mlx"
    )
    w_5lw_0ply = recommended_collect_workers(
        in_dim, [768, 768, 512, 256, 256], out_dim, backend="neon", oneply=False, device="mlx"
    )
    w_5lw_1ply = recommended_collect_workers(
        in_dim, [768, 768, 512, 256, 256], out_dim, backend="neon", oneply=True, device="mlx"
    )

    incumbent_4l = (
        "best_models/cubeful_money_512_512_256_256.pt"
        if is_cf
        else "best_models/cubeless_prob5_512_512_256_256.pt"
    )
    incumbent_5l = (
        "best_models/experimental/cubeful_money_768_768_256_256_256.pt"
        if is_cf
        else "best_models/experimental/cubeless_prob5_768_768_256_256_256.pt"
    )
    p0_bank = f"working_models/gm_{tag}_p0_bank.npz"
    p0_distill = f"working_models/gm_{tag}_4l_distill.pt"
    p0_polish = f"working_models/gm_{tag}_4l_polish.pt"
    p0_swa = f"working_models/gm_{tag}_4l_swa.pt"
    p1_expand = f"working_models/gm_{tag}_5lw_absorb.pt"
    p1_1ply = f"working_models/gm_{tag}_5lw_1ply.pt"
    p1_bgnv = f"local-exports/gm_{tag}_5lw_1ply.bin"
    p2_bank = f"working_models/gm_{tag}_exit_r1_bank.npz"
    p2_sl = f"working_models/gm_{tag}_5lw_exit_r1.pt"
    p2_polish = f"working_models/gm_{tag}_5lw_exit_r1_polish.pt"
    p3_r2 = f"working_models/gm_{tag}_5lw_exit_r2.pt"
    p3_calib = f"working_models/gm_{tag}_match_calib.json"
    t3_export = f"local-exports/gm_{tag}_certified.bin"

    lr_absorb = (3e-5, 2e-6) if is_cf else (1.5e-4, 1e-5)
    lr_1ply = (1.5e-5, 2e-7) if is_cf else (1.2e-4, 1.5e-6)
    lr_polish = (5e-6, 1.5e-7) if is_cf else (6e-5, 1e-6)
    lr_distill = (3e-4, 3e-6) if is_cf else (5e-4, 5e-6)

    raw_stages: list[dict[str, Any]] = [
        {
            "id": "preflight",
            "phase": "Pre-flight",
            "title": "Environment & BGNV Preflight",
            "short_title": "Pre-flight",
            "description": "Verify Apple Silicon NEON C-API, MLX GPU, bearoff DB, and export 5L teacher BGNV binary.",
            "col": 0,
            "row": 1,
            "depends_on": [],
            "parent_artifact": incumbent_5l,
            "output_artifact": f"local-exports/{Path(incumbent_5l).stem}.bin",
            "est_wall_clock_hours": 0.05,
            "est_label": "~2 min",
            "gate_criteria": [
                "libpuretd_neon.so & bg_bearoff_c.bin present",
                "MLX Metal GPU available in .venv",
                "5L teacher exported to local-exports/*.bin",
            ],
            "command": f"caffeinate -i .venv/bin/python tools/export_bgnv_stdlib.py {incumbent_5l} local-exports/{Path(incumbent_5l).stem}.bin",
            "composer_preset": {
                "tool": "export_bgnv",
                "base_ckpt": incumbent_5l,
                "save_path": f"local-exports/{Path(incumbent_5l).stem}.bin",
                "stage_id": "preflight",
                "game_mode": game_mode,
            },
        },
        {
            "id": "phase0_distill_4l",
            "phase": "Phase 0",
            "title": "5L → 4L DAgger Distillation",
            "short_title": "5L→4L Distill",
            "description": "Transfer 5L [768,768,256,256,256] strength into fast 4L [512,512,256,256] at 0% latency cost using MLX GPU.",
            "col": 1,
            "row": 0,
            "depends_on": ["preflight"],
            "parent_artifact": incumbent_5l,
            "output_artifact": p0_distill,
            "est_wall_clock_hours": 0.25,
            "est_label": "~15 min",
            "gate_criteria": [
                "Collect 40k games (~2.5M positions) via fast NEON collector",
                "Distill 20 epochs on MLX GPU (cosine LR, grad-clip 1.0)",
                "Tier-1 VR H2H: >= +3 mEq over 4L prod",
            ],
            "command": (
                f"caffeinate -i .venv/bin/python tools/distill.py --teacher {incumbent_5l} "
                f"--resume {incumbent_4l} --rows {p0_bank} --epochs 20 --batch 2048 "
                f"--lr {lr_distill[0]} --end-lr {lr_distill[1]} --lr-schedule cosine "
                f"--grad-clip 1.0 --device mlx --out {p0_distill}"
            ),
            "composer_preset": {
                "tool": "distill",
                "game_mode": game_mode,
                "teacher_ckpt": incumbent_5l,
                "base_ckpt": incumbent_4l,
                "bank_path": p0_bank,
                "save_path": p0_distill,
                "hidden": [512, 512, 256, 256],
                "epochs": 20,
                "batch_size": 2048,
                "lr": lr_distill[0],
                "end_lr": lr_distill[1],
                "lr_schedule": "cosine",
                "grad_clip": 1.0,
                "device": "mlx",
                "stage_id": "phase0_distill_4l",
            },
        },
        {
            "id": "phase0_polish_4l",
            "phase": "Phase 0",
            "title": "4L 1-Ply On-Policy Polish",
            "short_title": "4L Polish",
            "description": "Short 10M-episode 1-ply TD self-play polish with periodic checkpoints for SWA tail averaging.",
            "col": 2,
            "row": 0,
            "depends_on": ["phase0_distill_4l"],
            "parent_artifact": p0_distill,
            "output_artifact": p0_polish,
            "est_wall_clock_hours": 13.0,
            "est_label": "~13 h",
            "gate_criteria": [
                "10M 1-ply episodes with --save-every 2000000 (5 tail checkpoints)",
                "Tier-2 VR H2H (50k games): +4 to +8 mEq over 4L prod",
            ],
            "command": (
                f"caffeinate -i .venv/bin/python {train_tool}.py --resume {p0_distill} "
                f"{'--game-mode cubeful-money --jacoby ' if is_cf else ''}"
                f"--oneply --num-episodes 10000000 --episodes-per-round 4000 --batch-size 256 "
                f"--lr {lr_polish[0]} --end-lr {lr_polish[1]} --grad-clip 1.0 "
                f"--save-every 2000000 --auto-resume --save-every-minutes 15 --workers {w_4l_1ply} --device mlx --pipeline-collect --save {p0_polish}"
            ),
            "composer_preset": {
                "tool": train_tool,
                "game_mode": game_mode,
                "base_ckpt": p0_distill,
                "hidden": [512, 512, 256, 256],
                "oneply": True,
                "episodes": 10_000_000,
                "episodes_per_round": 4000,
                "batch_size": 256,
                "lr": lr_polish[0],
                "end_lr": lr_polish[1],
                "grad_clip": 1.0,
                "save_every": 2_000_000,
                "workers": w_4l_1ply,
                "device": "mlx",
                "pipeline_collect": True,
                "save_path": p0_polish,
                "stage_id": "phase0_polish_4l",
            },
        },
        {
            "id": "phase0_swa_4l",
            "phase": "Phase 0",
            "title": "4L Tail-5 SWA Checkpoint Average",
            "short_title": "4L SWA",
            "description": "Average the last 5 polish checkpoints in float64 to reduce terminal SGD variance for free.",
            "col": 3,
            "row": 0,
            "depends_on": ["phase0_polish_4l"],
            "parent_artifact": p0_polish,
            "output_artifact": p0_swa,
            "est_wall_clock_hours": 0.02,
            "est_label": "~10 s",
            "gate_criteria": [
                "Tier-1 VR H2H vs final single checkpoint: >= 0 mEq (typically +0.5 to +2.0 mEq)",
            ],
            "command": f"caffeinate -i .venv/bin/python tools/average_checkpoints.py {p0_polish.replace('.pt', '_ep*.pt')} --save {p0_swa}",
            "composer_preset": {
                "tool": "average_checkpoints",
                "game_mode": game_mode,
                "ckpts": [p0_polish],
                "save_path": p0_swa,
                "stage_id": "phase0_swa_4l",
            },
        },
        {
            "id": "phase1_expand_5lw",
            "phase": "Phase 1",
            "title": "Net2Net Expand → 5L-Wide (1.34M)",
            "short_title": "Expand 5L-W",
            "description": "Function-preserving Net2Net width expansion [768,768,256,256,256] → [768,768,512,256,256] (10.6 MB L2) + 15M 0-ply absorb.",
            "col": 1,
            "row": 2,
            "depends_on": ["preflight"],
            "parent_artifact": incumbent_5l,
            "output_artifact": p1_expand,
            "est_wall_clock_hours": 3.5,
            "est_label": "~3.5 h",
            "gate_criteria": [
                "L2 footprint 10.6 MB <= 16 MB M4 Pro L2 budget (adaptive CHUNK_ROWS=72)",
                "15M 0-ply absorb stabilizes widened L2 neurons with --grad-clip 1.0",
            ],
            "command": (
                f"caffeinate -i .venv/bin/python {train_tool}.py --expand {incumbent_5l} "
                f"--hidden 768,768,512,256,256 "
                f"{'--game-mode cubeful-money --jacoby ' if is_cf else ''}"
                f"--num-episodes 15000000 --episodes-per-round 4000 --batch-size 256 "
                f"--lr {lr_absorb[0]} --end-lr {lr_absorb[1]} --grad-clip 1.0 "
                f"--save-every 5000000 --auto-resume --save-every-minutes 15 --workers {w_5lw_0ply} --device mlx --pipeline-collect --save {p1_expand}"
            ),
            "composer_preset": {
                "tool": train_tool,
                "game_mode": game_mode,
                "base_ckpt": incumbent_5l,
                "expand": True,
                "hidden": [768, 768, 512, 256, 256],
                "oneply": False,
                "episodes": 15_000_000,
                "episodes_per_round": 4000,
                "batch_size": 256,
                "lr": lr_absorb[0],
                "end_lr": lr_absorb[1],
                "grad_clip": 1.0,
                "save_every": 5_000_000,
                "workers": w_5lw_0ply,
                "device": "mlx",
                "pipeline_collect": True,
                "save_path": p1_expand,
                "stage_id": "phase1_expand_5lw",
            },
        },
        {
            "id": "phase1_1ply_5lw",
            "phase": "Phase 1",
            "title": "5L-Wide 1-Ply RL Scaling (35M)",
            "short_title": "5L-W 1-Ply",
            "description": "35M 1-ply TD descent on 5L-Wide with BG_COLLECT_CHUNK_EPS=4 to eliminate E-core tail stragglers.",
            "col": 2,
            "row": 2,
            "depends_on": ["phase1_expand_5lw"],
            "parent_artifact": p1_expand,
            "output_artifact": p1_1ply,
            "est_wall_clock_hours": 105.0,
            "est_label": "~105 h",
            "gate_criteria": [
                "Set BG_COLLECT_CHUNK_EPS=4 on M4 Pro 10P+4E",
                "Tier-2 VR H2H: +5 to +10 mEq over 5L 768×768 (+18–23 mEq over 4L prod)",
                "Export teacher BGNV binary before Phase 2 ExIt",
            ],
            "command": (
                f"BG_COLLECT_CHUNK_EPS=4 caffeinate -i .venv/bin/python {train_tool}.py --resume {p1_expand} "
                f"{'--game-mode cubeful-money --jacoby ' if is_cf else ''}"
                f"--oneply --num-episodes 35000000 --episodes-per-round 4000 --batch-size 256 "
                f"--lr {lr_1ply[0]} --end-lr {lr_1ply[1]} --grad-clip 1.0 "
                f"--save-every 5000000 --auto-resume --save-every-minutes 15 --workers {w_5lw_1ply} --device mlx --pipeline-collect --save {p1_1ply}"
            ),
            "composer_preset": {
                "tool": train_tool,
                "game_mode": game_mode,
                "base_ckpt": p1_expand,
                "hidden": [768, 768, 512, 256, 256],
                "oneply": True,
                "episodes": 35_000_000,
                "episodes_per_round": 4000,
                "batch_size": 256,
                "lr": lr_1ply[0],
                "end_lr": lr_1ply[1],
                "grad_clip": 1.0,
                "save_every": 5_000_000,
                "workers": w_5lw_1ply,
                "device": "mlx",
                "pipeline_collect": True,
                "save_path": p1_1ply,
                "stage_id": "phase1_1ply_5lw",
            },
        },
        {
            "id": "phase2_exit_bank_r1",
            "phase": "Phase 2",
            "title": "Rust 14-Core ExIt Label Bank (R1)",
            "short_title": "ExIt Bank R1",
            "description": "Mine & label 1M broad 2-ply (+3-ply borderline cube) + 50k hard contact/cube 72-trial VR-rollout positions in native Rust.",
            "col": 3,
            "row": 2,
            "depends_on": ["phase1_1ply_5lw"],
            "parent_artifact": p1_bgnv,
            "output_artifact": p2_bank,
            "est_wall_clock_hours": 10.5,
            "est_label": "~10.5 h",
            "gate_criteria": [
                "Breaks both 1-ply Bellman ceiling and cube_plies=0 blindspot",
                "Combined corpus: broad (w=1.0) + hard contact/cube + rival moves (w=3.0)",
                "Verify finite targets, legal bounds, and bearoff DB enabled",
            ],
            "command": (
                f"caffeinate -i cargo run --release --manifest-path rust/Cargo.toml -p puretd-search "
                f"--example label_bank -- --model {p1_bgnv} --bearoff local-exports/bg_bearoff_c.bin "
                f"--mode {'cubeful' if is_cf else 'prob5'} --broad-positions 1000000 --hard-positions 50000 "
                f"--hard-weight 3.0 --rollout-trials 72 --rollout-truncate 12 --rollout-vr-plies 6 "
                f"--threads 14 --resume --out {p2_bank}"
            ),
            "composer_preset": {
                "tool": "label_bank",
                "game_mode": game_mode,
                "base_ckpt": p1_bgnv,
                "broad_positions": 1_000_000,
                "hard_positions": 50_000,
                "hard_weight": 3.0,
                "rollout_trials": 72,
                "rollout_truncate": 12,
                "rollout_vr_plies": 6,
                "workers": 14,
                "save_path": p2_bank,
                "stage_id": "phase2_exit_bank_r1",
            },
        },
        {
            "id": "phase2_exit_sl_r1",
            "phase": "Phase 2",
            "title": "ExIt Round-1 Weighted SL (MLX)",
            "short_title": "ExIt SL R1",
            "description": "Train 5L-Wide on Rust 2-ply/3-ply-cube/VR-rollout targets with sample weights (`--use-bank-targets --device mlx`).",
            "col": 4,
            "row": 2,
            "depends_on": ["phase2_exit_bank_r1"],
            "parent_artifact": p2_bank,
            "output_artifact": p2_sl,
            "est_wall_clock_hours": 0.2,
            "est_label": "~12 min",
            "gate_criteria": [
                "Use calibrated absolute MSE/BCE targets (NO low-anchor rank loss!)",
                "Warm-started from Phase-1 TD weights; cosine LR 2e-4 → 2e-6, grad-clip 1.0",
                "Gate at BOTH 0-ply AND 2-ply H2H",
            ],
            "command": (
                f"caffeinate -i .venv/bin/python tools/distill.py "
                f"--resume {p1_1ply} --rows {p2_bank} --use-bank-targets --epochs 15 "
                f"--batch 2048 --lr 2e-4 --end-lr 2e-6 --lr-schedule cosine --grad-clip 1.0 "
                f"--auto-resume --save-every-minutes 15 --device mlx --out {p2_sl}"
            ),
            "composer_preset": {
                "tool": "distill",
                "game_mode": game_mode,
                "teacher_ckpt": p1_1ply,
                "base_ckpt": p1_1ply,
                "bank_path": p2_bank,
                "use_bank_targets": True,
                "hidden": [768, 768, 512, 256, 256],
                "epochs": 15,
                "batch_size": 2048,
                "lr": 2e-4,
                "end_lr": 2e-6,
                "lr_schedule": "cosine",
                "grad_clip": 1.0,
                "device": "mlx",
                "save_path": p2_sl,
                "stage_id": "phase2_exit_sl_r1",
            },
        },
        {
            "id": "phase2_exit_polish_r1",
            "phase": "Phase 2",
            "title": "ExIt R1 On-Policy TD Polish + SWA",
            "short_title": "ExIt Polish R1",
            "description": "Short 8M 1-ply TD calibration pass to align greedy off-path move picks after SL fine-tuning.",
            "col": 5,
            "row": 2,
            "depends_on": ["phase2_exit_sl_r1"],
            "parent_artifact": p2_sl,
            "output_artifact": p2_polish,
            "est_wall_clock_hours": 24.0,
            "est_label": "~24 h",
            "gate_criteria": [
                "Tier-2 VR H2H (50k games): strictly beats Phase-1 at both 0-ply and 2-ply",
                "Contact 3-ply cube PR & 2-ply checker PR both improve",
            ],
            "command": (
                f"BG_COLLECT_CHUNK_EPS=4 caffeinate -i .venv/bin/python {train_tool}.py --resume {p2_sl} "
                f"{'--game-mode cubeful-money --jacoby ' if is_cf else ''}"
                f"--oneply --num-episodes 8000000 --episodes-per-round 4000 --batch-size 256 "
                f"--lr {lr_polish[0]} --end-lr {lr_polish[1]} --grad-clip 1.0 "
                f"--save-every 2000000 --auto-resume --save-every-minutes 15 --workers {w_5lw_1ply} --device mlx --pipeline-collect --save {p2_polish}"
            ),
            "composer_preset": {
                "tool": train_tool,
                "game_mode": game_mode,
                "base_ckpt": p2_sl,
                "hidden": [768, 768, 512, 256, 256],
                "oneply": True,
                "episodes": 8_000_000,
                "episodes_per_round": 4000,
                "batch_size": 256,
                "lr": lr_polish[0],
                "end_lr": lr_polish[1],
                "grad_clip": 1.0,
                "save_every": 2_000_000,
                "workers": w_5lw_1ply,
                "device": "mlx",
                "pipeline_collect": True,
                "save_path": p2_polish,
                "stage_id": "phase2_exit_polish_r1",
            },
        },
        {
            "id": "phase3_exit_r2",
            "phase": "Phase 3",
            "title": "Iterative ExIt Round 2 (S11R2 Effect)",
            "short_title": "ExIt R2",
            "description": "Re-mine fresh DAgger + hard rollout bank with the stronger ExIt-R1 teacher to break the teacher noise floor.",
            "col": 6,
            "row": 1,
            "depends_on": ["phase2_exit_polish_r1"],
            "parent_artifact": p2_polish,
            "output_artifact": p3_r2,
            "est_wall_clock_hours": 32.0,
            "est_label": "~32 h",
            "gate_criteria": [
                "Re-export R1 student to BGNV, re-label 1M broad + 60k hard (72-trial VR)",
                "Distill into both 5L-Wide flagship and fast 4L production tier",
            ],
            "command": (
                f"caffeinate -i .venv/bin/python tools/distill.py --teacher {p2_polish} "
                f"--resume {p2_polish} --rows working_models/gm_{tag}_exit_r2_bank.npz --use-bank-targets "
                f"--epochs 15 --batch 2048 --lr 1.5e-4 --end-lr 1.5e-6 --lr-schedule cosine "
                f"--grad-clip 1.0 --device mlx --out {p3_r2}"
            ),
            "composer_preset": {
                "tool": "distill",
                "game_mode": game_mode,
                "teacher_ckpt": p2_polish,
                "base_ckpt": p2_polish,
                "bank_path": f"working_models/gm_{tag}_exit_r2_bank.npz",
                "use_bank_targets": True,
                "hidden": [768, 768, 512, 256, 256],
                "epochs": 15,
                "batch_size": 2048,
                "lr": 1.5e-4,
                "end_lr": 1.5e-6,
                "lr_schedule": "cosine",
                "grad_clip": 1.0,
                "device": "mlx",
                "save_path": p3_r2,
                "stage_id": "phase3_exit_r2",
            },
        },
        {
            "id": "phase3_match_calib",
            "phase": "Phase 3",
            "title": "Match-Play & Cube-Life Calibration" if not is_cf else "2-Ply & Cube-Life Verification",
            "short_title": "Match Calib" if not is_cf else "Cube Verify",
            "description": (
                "Calibrate Janowski cube-life x & contact pip-slope against Rust rollout_match_cube across 3a-3a..7a-7a scores."
                if not is_cf
                else "Verify 0-ply & 2-ply cube calibration vs gnubg-ext and Rust 2-ply H2H (1,000 pairs)."
            ),
            "col": 6,
            "row": 2,
            "depends_on": ["phase2_exit_polish_r1"],
            "parent_artifact": p2_polish,
            "output_artifact": p3_calib,
            "est_wall_clock_hours": 1.5,
            "est_label": "~1.5 h",
            "gate_criteria": [
                "Prob5Jan contact cube PR drops toward direct cubeful accuracy",
                "Zero runaway cubes (games_over_128 == 0)",
            ],
            "command": (
                f"caffeinate -i .venv/bin/python experiments/head_to_head/variance.py --backend neon --single-pass "
                f"--game-mode {game_mode} --side1 {p3_r2} --side2 {incumbent_5l} "
                f"--reference {incumbent_4l} --pairs 25000 --workers {neon_workers}"
            ),
            "composer_preset": {
                "tool": "variance",
                "game_mode": game_mode,
                "side1": p3_r2,
                "side2": incumbent_5l,
                "reference": incumbent_4l,
                "pairs": 25000,
                "backend": "neon",
                "workers": neon_workers,
                "stage_id": "phase3_match_calib",
            },
        },
        {
            "id": "tier3_certify",
            "phase": "Certification",
            "title": "Tier-3 Grandmaster Certification & BGNV Ship",
            "short_title": "Tier-3 Cert",
            "description": "200k-game VR H2H (±0.9 mEq), 2-ply H2H check, BGNV v2 export, and 0-ULP Rust parity gate.",
            "col": 7,
            "row": 1,
            "depends_on": ["phase0_swa_4l", "phase3_exit_r2", "phase3_match_calib"],
            "parent_artifact": p3_r2,
            "output_artifact": t3_export,
            "est_wall_clock_hours": 0.6,
            "est_label": "~35 min",
            "gate_criteria": [
                "200k VR H2H beats gnubg 0-ply by >= +115 mEq (5L cf) / >= +60 mEq (5L p5)",
                "0-ply Cubeful PR <= 0.50 (5L) / <= 0.60 (4L); 2-ply PR <= 0.15",
                "BGNV v2 exported & cargo test --release 100% green",
            ],
            "command": (
                f"caffeinate -i .venv/bin/python experiments/head_to_head/variance.py --backend neon --single-pass "
                f"--game-mode {game_mode} --side1 {p3_r2} --side2 {incumbent_4l} "
                f"--reference {incumbent_4l} --pairs 100000 --workers {neon_workers}"
            ),
            "composer_preset": {
                "tool": "variance",
                "game_mode": game_mode,
                "side1": p3_r2,
                "side2": incumbent_4l,
                "reference": incumbent_4l,
                "pairs": 100000,
                "backend": "neon",
                "workers": neon_workers,
                "stage_id": "tier3_certify",
            },
        },
    ]

    # Index runs by stage_id and output artifact
    run_by_stage: dict[str, dict[str, Any]] = {}
    for r in runs:
        sid = r.get("stage_id")
        r_track = r.get("track")
        if sid and (r_track is None or r_track == track or (r_track == "cubeless-money" and track == "cubeless_prob5")):
            if sid not in run_by_stage or r.get("active"):
                run_by_stage[sid] = r

    # Resolve status & progress for each stage
    status_map: dict[str, str] = {}
    stages_out: list[dict[str, Any]] = []
    for st in raw_stages:
        sid = st["id"]
        out_art = st.get("output_artifact")
        out_exists = bool(out_art and (repo_root / out_art).exists())
        matched_run = run_by_stage.get(sid)

        if matched_run and matched_run.get("active"):
            status = "running"
            progress = float(matched_run.get("progress_pct") or 0.0)
        elif sid == "preflight":
            checks_ok = (
                system_checks["venv"]["ok"]
                and system_checks["libpuretd_neon"]["ok"]
                and system_checks["bearoff_db"]["ok"]
                and out_exists
            )
            status = "completed" if checks_ok else ("not_started" if not matched_run else matched_run.get("status", "not_started"))
            if status not in ("not_started", "running", "completed", "gated"):
                status = "not_started"
            progress = 100.0 if status == "completed" else (60.0 if system_checks["libpuretd_neon"]["ok"] else 0.0)
        elif out_exists or (matched_run and matched_run.get("status") == "completed"):
            status = "completed"
            progress = 100.0
        else:
            deps = st["depends_on"]
            if deps and any(status_map.get(d) != "completed" for d in deps):
                status = "gated"
            else:
                status = "not_started"
            progress = float(matched_run.get("progress_pct") or 0.0) if matched_run else 0.0

        status_map[sid] = status
        stages_out.append({
            **st,
            "status": status,
            "progress_pct": round(progress, 1),
            "output_exists": out_exists,
            "matched_run_id": matched_run["run_id"] if matched_run else None,
            "matched_run_status": matched_run.get("status") if matched_run else None,
            "matched_run_resumable": bool(matched_run.get("resumable")) if matched_run else False,
            "resume_kind": matched_run.get("resume_kind") if matched_run else None,
            "resume_note": matched_run.get("resume_note") if matched_run else None,
        })

    edges = []
    for st in stages_out:
        for dep in st["depends_on"]:
            edges.append({"from": dep, "to": st["id"]})

    return {
        "id": track,
        "label": "Cubeful Money (Direct Equity)" if is_cf else "Prob5 Match (5-Head + Janowski)",
        "incumbent_4l": incumbent_4l,
        "incumbent_5l": incumbent_5l,
        "target_gm_pr": "≤ 0.50 (5L) / ≤ 0.60 (4L)" if is_cf else "Prob5Jan PR ≤ 0.90 (≥ +60 mEq)",
        "target_sgm_pr": "≤ 0.42 (0-ply) / ≤ 0.12 (2-ply)" if is_cf else "Prob5Jan PR ≤ 0.75 (≥ +65 mEq)",
        "stages": stages_out,
        "edges": edges,
    }


def build_pipeline(
    repo_root: Path,
    runs: list[dict[str, Any]],
    system_checks: dict[str, Any],
) -> dict[str, Any]:
    return {
        "active_track_default": "cubeful-money",
        "tracks": {
            "cubeful-money": _build_track_pipeline(repo_root, "cubeful-money", runs, system_checks),
            "cubeless_prob5": _build_track_pipeline(repo_root, "cubeless_prob5", runs, system_checks),
        },
    }
