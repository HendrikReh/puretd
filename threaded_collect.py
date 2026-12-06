"""In-process dynamic-chunked threaded C collector (Phase 2A + Tier B).

Runs `c_api/puretd_collect.c` (`bgc_collect` / `bgc_collect_batched`) across
an in-process `ThreadPoolExecutor` (GIL released inside ctypes C calls):
  - Keeps 1 persistent `Engine` per worker thread (preserving ~5.9 MB of
    `bgc_engine` scratch buffers across rounds) and swaps weights in-place
    from memory via `Engine.reload_weights(...)` keyed by monotonic
    `version_id` — zero APFS `.bin` disk I/O and zero per-round scratch churn.
  - Shares one immutable `Arc<Model>` (or refcounted `cblas` weights) across
    all worker threads via the C/Rust weight cache so packed weights fit
    inside Apple Silicon's 16 MB shared L2 cache.
  - Supports double-buffered direct-write `(enc, tgt)` arenas (`ArenaPool`
    with 2 alternating slots) so workers write directly into pre-allocated
    contiguous slice views via `Engine.collect(..., out=(enc, tgt))` and
    in-place left-compaction eliminates ~205 MB `np.concatenate` copies while
    MLX GPU trains from the previous slot concurrently.
  - Dispatches guided decreasing dynamic chunks so fast P-cores naturally
    steal work from slower E-cores (zero E-core stragglers on 10P+4E Apple
    Silicon), and supports optional cross-game lockstep batched 0-ply
    collection (`collect_batch_games` -> `batch_games`).
  - Reassembles chunks in exact submission order (deterministic for a
    given seed and chunk schedule).

Controlled by:
  BG_COLLECT_THREADS:
    - unset: enabled by default on macOS (darwin) when C collection is
      active with workers > 1 and BG_COLLECT_SHM is not explicitly set.
    - "1" / "true" / "yes": force on (any OS).
    - "0" / "false" / "no": force off (use multiprocessing SHM/pipe).
  BG_COLLECT_CHUNK_EPS:
    - optional positive int overriding episodes per dynamic work chunk.
"""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import inspect
import math
import os
import random
import shutil
import sys
import tempfile
import threading
from typing import List, Optional, Tuple, Union

import numpy as np

from c_api.puretd_py import Engine, KIND_PROB5, load_lib

ENV = "BG_COLLECT_THREADS"
CHUNK_ENV = "BG_COLLECT_CHUNK_EPS"

# macOS pthread QoS classes (sys/qos.h)
QOS_CLASS_USER_INTERACTIVE = 0x21
QOS_CLASS_USER_INITIATED = 0x19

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
                    libc = ctypes.CDLL(lib_name)
                    fn = libc.pthread_set_qos_class_self_np
                    fn.argtypes = [ctypes.c_uint, ctypes.c_int]
                    fn.restype = ctypes.c_int
                    _QOS_FN = fn
                    break
                except (OSError, AttributeError):
                    continue
        _QOS_FN_PROBED = True
        return _QOS_FN


def set_macos_qos(qos_class: int) -> bool:
    """Set the calling thread's macOS QoS class via `libSystem.B.dylib`.

    Returns True if applied on Darwin, False otherwise.
    """
    fn = _get_macos_qos_fn()
    if fn is None:
        return False
    try:
        return int(fn(int(qos_class), 0)) == 0
    except OSError:
        return False


def set_macos_qos_user_interactive() -> bool:
    """Elevate the calling thread (main / MLX GPU dispatch) to
    `QOS_CLASS_USER_INTERACTIVE` (0x21) so collector threads never starve
    GPU command submission."""
    return set_macos_qos(QOS_CLASS_USER_INTERACTIVE)


def set_macos_qos_user_initiated() -> bool:
    """Set the calling thread (collector worker) to `QOS_CLASS_USER_INITIATED`
    (0x19) so it runs on P-cores when available without preempting the
    `USER_INTERACTIVE` MLX master thread."""
    return set_macos_qos(QOS_CLASS_USER_INITIATED)


def _set_thread_qos() -> None:
    set_macos_qos_user_initiated()


def _parse_bool_env(name: str) -> Optional[bool]:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return None
    v = raw.strip().lower()
    if v in ("1", "true", "yes", "on"):
        return True
    if v in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name}={raw!r} (expected 0/1/true/false)")


def explicit() -> bool:
    return _parse_bool_env(ENV) is not None


def enabled(shm_explicit: bool = False) -> bool:
    val = _parse_bool_env(ENV)
    if val is not None:
        return val
    # Default on macOS unless the caller explicitly requested SHM/pipe
    # transport (preserving tests that pin BG_COLLECT_SHM=0/1).
    return sys.platform == "darwin" and not shm_explicit


def _chunk_env_override() -> Optional[int]:
    raw = os.environ.get(CHUNK_ENV)
    if raw is None or not raw.strip():
        return None
    val = int(raw.strip())
    if val <= 0:
        raise ValueError(f"{CHUNK_ENV} must be > 0 (got {raw!r})")
    return val


def default_chunk_eps(round_size: int, workers: int, oneply: bool) -> int:
    val = _chunk_env_override()
    if val is not None:
        return min(val, max(round_size, 1))
    # Guided initial chunk cap: ceil(round_size / (2 * workers)), capped at
    # 8 (1-ply) or 64 (0-ply). `split_chunks(..., workers=...)` then tapers
    # chunk sizes smoothly down to 1 episode for the tail.
    cap = 8 if oneply else 64
    denom = max(int(workers) * 2, 1)
    target = (round_size + denom - 1) // denom if round_size > 0 else 1
    return max(1, min(cap, target))


def split_chunks(
    round_size: int,
    chunk_eps: int,
    workers: Optional[int] = None,
) -> List[int]:
    if round_size <= 0:
        return []
    cap = max(1, int(chunk_eps))
    if workers is None:
        # Fixed-size chunks when explicitly requested (or 2-arg callers).
        n_full, rem = divmod(round_size, cap)
        chunks = [cap] * n_full
        if rem:
            chunks.append(rem)
        return chunks
    # Guided decreasing chunks tapering smoothly down to 1 episode at the
    # tail so slower E-cores and long backgames cannot stall the round
    # barrier. Deterministic for a given (round_size, chunk_eps, workers).
    denom = max(int(workers) * 2, 1)
    chunks: List[int] = []
    remaining = round_size
    while remaining > 0:
        sz = (remaining + denom - 1) // denom
        sz = max(1, min(cap, sz))
        if sz > remaining:
            sz = remaining
        chunks.append(sz)
        remaining -= sz
    return chunks


# ── C-API Tier B feature detection & adapters ────────────────────────────────


_COLLECT_FN_CACHE = None
_COLLECT_HAS_BATCH_GAMES = False


def supports_in_memory_weights() -> bool:
    """True when `c_api.puretd_py.Engine` exposes in-memory zero-disk
    `from_weights` and `reload_weights`."""
    return hasattr(Engine, "from_weights") and hasattr(Engine, "reload_weights")


def supports_batched_collect(eng=None) -> bool:
    """True when `c_api.puretd_py.Engine` (or `eng`) supports `batch_games`
    or `collect_batched`."""
    global _COLLECT_FN_CACHE, _COLLECT_HAS_BATCH_GAMES
    target = eng if eng is not None else Engine
    collect_fn = getattr(target, "collect", None)
    if collect_fn is not None:
        if collect_fn is not _COLLECT_FN_CACHE:
            try:
                _COLLECT_HAS_BATCH_GAMES = (
                    "batch_games" in inspect.signature(collect_fn).parameters
                )
            except (TypeError, ValueError):
                _COLLECT_HAS_BATCH_GAMES = False
            _COLLECT_FN_CACHE = collect_fn
        if _COLLECT_HAS_BATCH_GAMES:
            return True
    return hasattr(target, "collect_batched")


def _is_memory_weights(obj) -> bool:
    return (
        not isinstance(obj, str)
        and hasattr(obj, "layers")
        and hasattr(obj, "version_id")
        and hasattr(obj, "input_size")
    )


def _open_engine_from_memory(mw, backend: str) -> Engine:
    """Open a new `Engine` directly from a `MemoryWeights` snapshot."""
    return Engine.from_weights(
        mw.layers,
        encoder=mw.encoder_name,
        output_mode=mw.output_mode,
        activation=mw.activation,
        version=mw.version_id,
        backend=backend,
    )


def _reload_engine_from_memory(eng: Engine, mw) -> None:
    """Swap weights in-place on an existing persistent `Engine`."""
    eng.reload_weights(
        mw.layers,
        version=mw.version_id,
        encoder=mw.encoder_name,
        output_mode=mw.output_mode,
        activation=mw.activation,
    )


def collect_with_engine(
    eng: Engine,
    seed: int,
    n_eps: int,
    *,
    oneply: bool,
    jacoby: bool,
    max_plies: int,
    out: Optional[Tuple[np.ndarray, np.ndarray]] = None,
    batch_games: int = 0,
):
    """Call `eng.collect(...)` (or `collect_batched` when `batch_games > 1`
    and `not oneply` and supported by the loaded `Engine`)."""
    use_batch = int(batch_games or 0) > 1 and not oneply
    if use_batch and supports_batched_collect(eng):
        if _COLLECT_HAS_BATCH_GAMES:
            return eng.collect(
                None,
                seed,
                n_eps,
                out=out,
                oneply=oneply,
                jacoby=jacoby,
                max_plies=max_plies,
                batch_games=int(batch_games),
            )
        if hasattr(eng, "collect_batched"):
            return eng.collect_batched(
                None,
                seed,
                n_eps,
                batch_games=int(batch_games),
                out=out,
                oneply=oneply,
                jacoby=jacoby,
                max_plies=max_plies,
            )
    return eng.collect(
        None,
        seed,
        n_eps,
        out=out,
        oneply=oneply,
        jacoby=jacoby,
        max_plies=max_plies,
    )


# ── Double-buffered direct-write `(enc, tgt)` arenas ─────────────────────────


class ArenaSlot:
    """One pre-allocated contiguous `(enc, tgt)` buffer slot."""

    def __init__(self, cap: int, input_size: int, out_dim: int = 1):
        self.cap = max(int(cap), 1)
        self.input_size = int(input_size)
        self.out_dim = int(out_dim)
        self.enc = np.empty((self.cap, self.input_size), dtype=np.float32)
        tgt_shape = (self.cap,) if self.out_dim == 1 else (self.cap, self.out_dim)
        self.tgt = np.empty(tgt_shape, dtype=np.float32)

    @property
    def nbytes(self) -> int:
        return self.enc.nbytes + self.tgt.nbytes

    def slice_views(self, offset: int, length: int) -> Tuple[np.ndarray, np.ndarray]:
        end = offset + length
        return self.enc[offset:end], self.tgt[offset:end]


class ArenaPool:
    """Double-buffered direct-write `(enc, tgt)` arena pool (2 alternating slots).

    While MLX GPU trains from slot `r % 2`, pipelined collection for round
    `r + 1` writes directly into disjoint slice views of slot `(r + 1) % 2`
    via `Engine.collect(..., out=(enc_slice, tgt_slice))`.

    When all chunks fit in their slices (the steady-state fast path),
    `compact_slot(...)` shifts chunks left in-place using `ctypes.memmove`
    inside the already-faulted arena — zero `np.concatenate` allocation,
    zero OS page faults, and exact deterministic chunk/episode ordering.
    If any chunk overflows its slice, `Engine.collect` transparently replays
    that chunk into its own buffer and `compact_slot` falls back cleanly to
    `np.concatenate` while growing the adaptive capacity watermark.
    """

    def __init__(
        self,
        input_size: int,
        out_dim: int = 1,
        *,
        num_slots: int = 2,
        pad_per_chunk: int = 256,
        margin: float = 1.35,
    ):
        self.input_size = int(input_size)
        self.out_dim = int(out_dim)
        self.num_slots = max(1, int(num_slots))
        self.pad_per_chunk = max(64, int(pad_per_chunk))
        self.margin = float(margin)
        self._min_margin = float(margin)
        self.rows_per_episode = 192.0 if self.input_size >= 200 else 112.0
        self._slots: List[Optional[ArenaSlot]] = [None] * self.num_slots
        self._measured = False
        self.allocations = 0
        self.overflows = 0
        self.compactions = 0

    def chunk_cap(self, n_eps: int) -> int:
        return max(1, math.ceil(int(n_eps) * self.rows_per_episode * self.margin) + self.pad_per_chunk)

    def allocate_round(
        self, slot_idx: int, chunk_eps: List[int],
    ) -> Tuple[ArenaSlot, List[Tuple[int, int]]]:
        caps = [self.chunk_cap(e) for e in chunk_eps]
        need = max(sum(caps), 1)
        k = int(slot_idx) % self.num_slots
        slot = self._slots[k]
        if slot is None or slot.cap < need or (slot.cap > 131072 and need < slot.cap // 4):
            alloc_cap = max(need, int(math.ceil(need * 1.15)))
            slot = ArenaSlot(alloc_cap, self.input_size, self.out_dim)
            self._slots[k] = slot
            self.allocations += 1
        slices: List[Tuple[int, int]] = []
        off = 0
        for cap in caps:
            slices.append((off, cap))
            off += cap
        return slot, slices

    def compact_slot(
        self,
        slot: ArenaSlot,
        results: List[Tuple[np.ndarray, np.ndarray, int]],
        slices: List[Tuple[int, int]],
        total_eps: int,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, List[int], int]:
        worker_rows: List[int] = []
        n_discarded = 0
        round_overflows = 0
        enc_base = slot.enc.ctypes.data
        enc_row_bytes = slot.input_size * 4
        tgt_base = slot.tgt.ctypes.data
        tgt_row_bytes = slot.out_dim * 4

        for (w_enc, _w_tgt, w_disc), (off_i, _cap_i) in zip(results, slices):
            n_i = len(w_enc)
            worker_rows.append(n_i)
            n_discarded += int(w_disc)
            if n_i > 0:
                expected_ptr = enc_base + off_i * enc_row_bytes
                if w_enc.ctypes.data != expected_ptr:
                    round_overflows += 1

        total_n = sum(worker_rows)
        kept_eps = max(int(total_eps) - n_discarded, 0)
        self.observe(total_n, kept_eps, round_overflows)

        if total_n == 0:
            return None, None, n_discarded, worker_rows, round_overflows

        if round_overflows == 0 and total_n <= slot.cap:
            # Fast path: every chunk wrote directly into its disjoint slice
            # [off_i, off_i + cap_i) with n_i <= cap_i, so cursor <= off_i
            # holds inductively for every i — in-place left memmove is 100%
            # race-free and requires zero extra allocation.
            cursor = 0
            for n_i, (off_i, _cap_i) in zip(worker_rows, slices):
                if n_i == 0:
                    continue
                if cursor != off_i:
                    ctypes.memmove(
                        enc_base + cursor * enc_row_bytes,
                        enc_base + off_i * enc_row_bytes,
                        n_i * enc_row_bytes,
                    )
                    ctypes.memmove(
                        tgt_base + cursor * tgt_row_bytes,
                        tgt_base + off_i * tgt_row_bytes,
                        n_i * tgt_row_bytes,
                    )
                cursor += n_i
            self.compactions += 1
            return (
                slot.enc[:total_n],
                slot.tgt[:total_n],
                n_discarded,
                worker_rows,
                0,
            )

        # Overflow fallback: assemble safely without risking overlapping overwrites.
        self.overflows += round_overflows
        enc_chunks = [r[0] for r in results if len(r[0]) > 0]
        tgt_chunks = [r[1] for r in results if len(r[1]) > 0]
        return (
            np.concatenate(enc_chunks, axis=0),
            np.concatenate(tgt_chunks, axis=0),
            n_discarded,
            worker_rows,
            round_overflows,
        )

    def observe(self, total_rows: int, kept_eps: int, round_overflows: int) -> None:
        if kept_eps > 0 and total_rows > 0:
            obs = total_rows / kept_eps
            if not self._measured:
                self.rows_per_episode = max(obs, 16.0)
                self._measured = True
            else:
                # Track upward jumps quickly, decay slowly to keep overflows near 0.
                alpha = 0.5 if obs > self.rows_per_episode else 0.15
                self.rows_per_episode = (1.0 - alpha) * self.rows_per_episode + alpha * obs
        if round_overflows > 0:
            self.margin = min(self.margin * 1.15, 2.25)
            self.pad_per_chunk = min(self.pad_per_chunk + 128, 1024)
        elif self._measured and self.margin > self._min_margin:
            self.margin = max(self._min_margin, self.margin * 0.98)


# ── Round handle & persistent threaded collector ─────────────────────────────


class ThreadedRoundHandle:
    """In-flight round submitted to `ThreadedCollector`."""

    def __init__(
        self,
        futures,
        seeds: List[int],
        *,
        arena_pool: Optional[ArenaPool] = None,
        arena_slot: Optional[ArenaSlot] = None,
        arena_slices: Optional[List[Tuple[int, int]]] = None,
        total_eps: int = 0,
        slot_idx: int = 0,
        cleanup_path: Optional[str] = None,
    ):
        self._futures = futures
        self.seeds = seeds
        self._arena_pool = arena_pool
        self._arena_slot = arena_slot
        self._arena_slices = arena_slices
        self._total_eps = int(total_eps)
        self.slot_idx = int(slot_idx)
        self._cleanup_path = cleanup_path
        self.round_overflows = 0

    def _cleanup(self) -> None:
        if self._cleanup_path is not None:
            path, self._cleanup_path = self._cleanup_path, None
            try:
                os.remove(path)
            except FileNotFoundError:
                pass

    def get(self) -> Tuple[List[np.ndarray], List[np.ndarray], int, List[int]]:
        """Collect chunk results as `(enc_chunks, tgt_chunks, n_discarded, worker_rows)`.

        Preserves exact backward compatibility with Phase 2A callers/tests.
        """
        enc_chunks: List[np.ndarray] = []
        tgt_chunks: List[np.ndarray] = []
        worker_rows: List[int] = []
        n_discarded = 0
        try:
            for fut in self._futures:
                w_enc, w_tgt, w_disc = fut.result()
                worker_rows.append(len(w_enc))
                if len(w_enc) > 0:
                    enc_chunks.append(w_enc)
                    tgt_chunks.append(w_tgt)
                n_discarded += int(w_disc)
        finally:
            self._cleanup()
        return enc_chunks, tgt_chunks, n_discarded, worker_rows

    def get_assembled(
        self,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], int, List[int]]:
        """Collect and return contiguous `(pool_enc, pool_tgt, n_discarded, worker_rows)`.

        When submitted with `use_arena=True`, compacts chunk slices in-place
        inside this round's double-buffered `ArenaSlot` — eliminating the
        ~205 MB `np.concatenate` copy on the steady-state fast path.
        Returns `(None, None, n_discarded, worker_rows)` when zero rows were
        collected.
        """
        try:
            results = [fut.result() for fut in self._futures]
        finally:
            self._cleanup()

        if (
            self._arena_pool is not None
            and self._arena_slot is not None
            and self._arena_slices is not None
        ):
            pool_enc, pool_tgt, n_disc, worker_rows, overflows = (
                self._arena_pool.compact_slot(
                    self._arena_slot, results, self._arena_slices, self._total_eps,
                )
            )
            self.round_overflows = overflows
            return pool_enc, pool_tgt, n_disc, worker_rows

        enc_chunks: List[np.ndarray] = []
        tgt_chunks: List[np.ndarray] = []
        worker_rows: List[int] = []
        n_discarded = 0
        for w_enc, w_tgt, w_disc in results:
            worker_rows.append(len(w_enc))
            if len(w_enc) > 0:
                enc_chunks.append(w_enc)
                tgt_chunks.append(w_tgt)
            n_discarded += int(w_disc)
        if not enc_chunks:
            return None, None, n_discarded, worker_rows
        if len(enc_chunks) == 1:
            return enc_chunks[0], tgt_chunks[0], n_discarded, worker_rows
        return (
            np.concatenate(enc_chunks, axis=0),
            np.concatenate(tgt_chunks, axis=0),
            n_discarded,
            worker_rows,
        )


class ThreadedCollector:
    """Persistent thread pool executing `bgc_collect` with persistent per-thread
    `Engine`s, zero-disk in-memory weight swaps, and double-buffered arenas."""

    def __init__(
        self,
        workers: int,
        backend: str,
        *,
        arena_slots: int = 2,
    ):
        self.workers = max(1, int(workers))
        self.backend = backend
        self.arena_slots = max(1, int(arena_slots))
        # Load the shared library once on the calling thread before spawning.
        load_lib(backend)
        self._tls = threading.local()
        self._engines_lock = threading.Lock()
        self._all_engines: List[Engine] = []
        # Persistent main-thread pre-warm engine (avoids per-round alloc/free)
        self._warm_mem_engine: Optional[Engine] = None
        self._warm_mem_key = None
        self._warm_mem_version: Optional[int] = None
        self._warm_path_engine: Optional[Engine] = None
        self._warm_path: Optional[str] = None
        # Lazy double-buffered arena pool keyed by (input_size, out_dim)
        self.arena_pool: Optional[ArenaPool] = None
        self._round_seq = 0
        # Fallback temp dir only created if MemoryWeights is used with an older c_api
        self._fallback_tmpdir: Optional[str] = None
        self._fallback_seq = 0
        self._pool = ThreadPoolExecutor(
            max_workers=self.workers,
            thread_name_prefix="puretd-collect",
            initializer=_set_thread_qos,
        )

    def _register_engine(self, eng: Engine) -> None:
        with self._engines_lock:
            self._all_engines.append(eng)

    def _unregister_and_close_engine(self, eng: Optional[Engine]) -> None:
        if eng is None:
            return
        with self._engines_lock:
            try:
                self._all_engines.remove(eng)
            except ValueError:
                pass
        try:
            eng.close()
        except Exception:
            pass

    def _ensure_arena_pool(self, input_size: int, out_dim: int) -> ArenaPool:
        if (
            self.arena_pool is None
            or self.arena_pool.input_size != input_size
            or self.arena_pool.out_dim != out_dim
        ):
            self.arena_pool = ArenaPool(
                input_size, out_dim, num_slots=self.arena_slots,
            )
        return self.arena_pool

    def _prewarm_memory(self, mw) -> Tuple[int, int]:
        """Pre-warm the shared C/Rust `Arc<Model>` cache on the calling thread
        using a single persistent Engine (zero scratch churn)."""
        key = (self.backend, mw.shape_key)
        if self._warm_mem_engine is None or self._warm_mem_key != key:
            self._unregister_and_close_engine(self._warm_mem_engine)
            self._warm_mem_engine = _open_engine_from_memory(mw, self.backend)
            self._register_engine(self._warm_mem_engine)
            self._warm_mem_key = key
            self._warm_mem_version = mw.version_id
        elif self._warm_mem_version != mw.version_id:
            _reload_engine_from_memory(self._warm_mem_engine, mw)
            self._warm_mem_version = mw.version_id
        return mw.input_size, mw.output_size

    def _prewarm_path(self, bin_path: str) -> Tuple[int, int]:
        """Pre-warm a legacy `.bin` file on the calling thread."""
        if self._warm_path_engine is None or self._warm_path != bin_path:
            self._unregister_and_close_engine(self._warm_path_engine)
            self._warm_path_engine = Engine(bin_path, self.backend)
            self._register_engine(self._warm_path_engine)
            self._warm_path = bin_path
        eng = self._warm_path_engine
        out_dim = 5 if eng.kind == KIND_PROB5 else 1
        return eng.input_size, out_dim

    def _get_thread_engine_memory(self, mw) -> Engine:
        """Return this worker thread's 1 persistent `Engine`, reloading
        weights in-place only when `mw.version_id` changes."""
        key = (self.backend, mw.shape_key)
        cur = getattr(self._tls, "mem_engine", None)
        if cur is not None:
            cur_key, eng, cur_ver = cur
            if cur_key == key:
                if cur_ver != mw.version_id:
                    _reload_engine_from_memory(eng, mw)
                    self._tls.mem_engine = (cur_key, eng, mw.version_id)
                return eng
            self._unregister_and_close_engine(eng)
            self._tls.mem_engine = None

        eng = _open_engine_from_memory(mw, self.backend)
        self._register_engine(eng)
        self._tls.mem_engine = (key, eng, mw.version_id)
        return eng

    def _get_thread_engine_path(self, bin_path: str) -> Engine:
        """Legacy `.bin` path per-thread engine cache (max 2 for pipelining)."""
        cache: Optional[OrderedDict] = getattr(self._tls, "engines", None)
        if cache is None:
            cache = OrderedDict()
            self._tls.engines = cache
        eng = cache.get(bin_path)
        if eng is not None:
            cache.move_to_end(bin_path)
            return eng
        while len(cache) >= 2:
            _, old_eng = cache.popitem(last=False)
            self._unregister_and_close_engine(old_eng)
        eng = Engine(bin_path, self.backend)
        cache[bin_path] = eng
        self._register_engine(eng)
        return eng

    def _run_chunk(
        self,
        weights_or_path,
        use_mem: bool,
        n_eps: int,
        seed: int,
        oneply: bool,
        jacoby: bool,
        max_plies: int,
        out_views: Optional[Tuple[np.ndarray, np.ndarray]],
        batch_games: int,
    ):
        if use_mem:
            eng = self._get_thread_engine_memory(weights_or_path)
        else:
            eng = self._get_thread_engine_path(weights_or_path)
        return collect_with_engine(
            eng,
            seed,
            n_eps,
            oneply=oneply,
            jacoby=jacoby,
            max_plies=max_plies,
            out=out_views,
            batch_games=batch_games,
        )

    def submit_round(
        self,
        weights_or_path: Union[str, object],
        round_size: int,
        rng: random.Random,
        *,
        oneply: bool,
        jacoby: bool,
        max_plies: int,
        chunk_eps: Optional[int] = None,
        use_arena: bool = False,
        slot_idx: Optional[int] = None,
        collect_batch_games: int = 0,
    ) -> ThreadedRoundHandle:
        batch_games = int(collect_batch_games or 0)
        if chunk_eps is None:
            override = _chunk_env_override()
            if override is not None:
                chunks = split_chunks(round_size, min(override, max(round_size, 1)))
            else:
                cap = default_chunk_eps(round_size, self.workers, oneply)
                if batch_games > cap and not oneply:
                    cap = min(batch_games, max(round_size, 1))
                chunks = split_chunks(round_size, cap, workers=self.workers)
        else:
            chunks = split_chunks(round_size, chunk_eps)
        seeds = [rng.randint(0, 2**31 - 1) for _ in chunks]

        if slot_idx is None:
            slot_idx = self._round_seq % self.arena_slots
        self._round_seq += 1

        if not chunks:
            return ThreadedRoundHandle([], seeds, total_eps=0, slot_idx=slot_idx)

        use_mem = _is_memory_weights(weights_or_path) and supports_in_memory_weights()
        cleanup_path: Optional[str] = None
        if _is_memory_weights(weights_or_path) and not use_mem:
            # Graceful fallback when running against an older c_api without from_weights.
            from mlx_trainer import write_memory_weights_bgnn
            if self._fallback_tmpdir is None:
                self._fallback_tmpdir = tempfile.mkdtemp(prefix="bg_tc_fallback_")
            self._fallback_seq += 1
            path = os.path.join(
                self._fallback_tmpdir,
                f"w_v{weights_or_path.version_id}_{self._fallback_seq}.bin",
            )
            write_memory_weights_bgnn(weights_or_path, path)
            weights_or_path = path
            cleanup_path = path

        if use_mem:
            in_size, out_dim = self._prewarm_memory(weights_or_path)
        else:
            in_size, out_dim = self._prewarm_path(weights_or_path)

        arena_pool = None
        arena_slot = None
        arena_slices = None
        chunk_views: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * len(chunks)
        if use_arena:
            arena_pool = self._ensure_arena_pool(in_size, out_dim)
            arena_slot, arena_slices = arena_pool.allocate_round(slot_idx, chunks)
            chunk_views = [
                arena_slot.slice_views(off, cap) for off, cap in arena_slices
            ]

        futures = [
            self._pool.submit(
                self._run_chunk,
                weights_or_path,
                use_mem,
                n_eps,
                seed,
                oneply,
                jacoby,
                max_plies,
                views,
                batch_games,
            )
            for n_eps, seed, views in zip(chunks, seeds, chunk_views)
        ]
        return ThreadedRoundHandle(
            futures,
            seeds,
            arena_pool=arena_pool,
            arena_slot=arena_slot,
            arena_slices=arena_slices,
            total_eps=round_size,
            slot_idx=slot_idx,
            cleanup_path=cleanup_path,
        )

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        self._warm_mem_engine = None
        self._warm_mem_key = None
        self._warm_mem_version = None
        self._warm_path_engine = None
        self._warm_path = None
        with self._engines_lock:
            engines = list(self._all_engines)
            self._all_engines.clear()
        for eng in engines:
            try:
                eng.close()
            except Exception:
                pass
        if self._fallback_tmpdir is not None:
            shutil.rmtree(self._fallback_tmpdir, ignore_errors=True)
            self._fallback_tmpdir = None
