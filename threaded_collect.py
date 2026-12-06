"""In-process dynamic-chunked threaded C collector (Phase 2A).

Runs `c_api/puretd_collect.c` (`bgc_collect`) across an in-process
`ThreadPoolExecutor` (GIL released inside ctypes C calls):
  - Shares one immutable `Arc<Model>` across all worker threads via
    `rust/puretd-capi-neon`'s weight cache so packed weights fit inside
    Apple Silicon's 16 MB shared L2 cache.
  - Dispatches small dynamic chunks so fast P-cores naturally steal work
    from slower E-cores (zero E-core stragglers on 10P+4E Apple Silicon).
  - Eliminates multiprocessing `spawn`, per-round pickle/pipe or SHM
    copies, and duplicate weight packing.
  - Reassembles chunks in exact submission order (deterministic for a
    given seed and chunk size).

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
import os
import random
import sys
import threading
from typing import List, Optional, Tuple

import numpy as np

from c_api.puretd_py import Engine, load_lib

ENV = "BG_COLLECT_THREADS"
CHUNK_ENV = "BG_COLLECT_CHUNK_EPS"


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


def default_chunk_eps(round_size: int, workers: int, oneply: bool) -> int:
    raw = os.environ.get(CHUNK_ENV)
    if raw is not None and raw.strip():
        val = int(raw.strip())
        if val <= 0:
            raise ValueError(f"{CHUNK_ENV} must be > 0 (got {raw!r})")
        return min(val, max(round_size, 1))
    # Target ~4 chunks per worker so fast P-cores absorb the tail while
    # keeping per-chunk Engine overhead negligible.
    cap = 8 if oneply else 64
    target = round_size // max(workers * 4, 1)
    return max(1, min(cap, target if target > 0 else 1))


def split_chunks(round_size: int, chunk_eps: int) -> List[int]:
    if round_size <= 0:
        return []
    chunk_eps = max(1, int(chunk_eps))
    n_full, rem = divmod(round_size, chunk_eps)
    chunks = [chunk_eps] * n_full
    if rem:
        chunks.append(rem)
    return chunks


def _set_thread_qos() -> None:
    if sys.platform != "darwin":
        return
    try:
        libc = ctypes.CDLL(None)
        libc.pthread_set_qos_class_self_np.argtypes = [ctypes.c_uint, ctypes.c_int]
        libc.pthread_set_qos_class_self_np.restype = ctypes.c_int
        libc.pthread_set_qos_class_self_np(0x19, 0)
    except (OSError, AttributeError):
        pass


class ThreadedRoundHandle:
    """In-flight round submitted to `ThreadedCollector`."""

    def __init__(self, futures, seeds: List[int], warm_engine: Optional[Engine]):
        self._futures = futures
        self.seeds = seeds
        self._warm_engine = warm_engine

    def get(self) -> Tuple[List[np.ndarray], List[np.ndarray], int, List[int]]:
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
                n_discarded += w_disc
        finally:
            if self._warm_engine is not None:
                self._warm_engine.close()
                self._warm_engine = None
        return enc_chunks, tgt_chunks, n_discarded, worker_rows


class ThreadedCollector:
    """Persistent thread pool executing `bgc_collect` with shared `Arc<Model>`."""

    def __init__(self, workers: int, backend: str):
        self.workers = max(1, int(workers))
        self.backend = backend
        # Load the shared library once on the calling thread before spawning.
        load_lib(backend)
        self._tls = threading.local()
        self._engines_lock = threading.Lock()
        self._all_engines: List[Engine] = []
        self._pool = ThreadPoolExecutor(
            max_workers=self.workers,
            thread_name_prefix="puretd-collect",
            initializer=_set_thread_qos,
        )

    def _get_thread_engine(self, bin_path: str) -> Engine:
        cache: Optional[OrderedDict] = getattr(self._tls, "engines", None)
        if cache is None:
            cache = OrderedDict()
            self._tls.engines = cache
        eng = cache.get(bin_path)
        if eng is not None:
            cache.move_to_end(bin_path)
            return eng
        # Keep at most 2 engines per thread (current + pipelined next round).
        while len(cache) >= 2:
            _, old_eng = cache.popitem(last=False)
            with self._engines_lock:
                try:
                    self._all_engines.remove(old_eng)
                except ValueError:
                    pass
            old_eng.close()
        eng = Engine(bin_path, self.backend)
        cache[bin_path] = eng
        with self._engines_lock:
            self._all_engines.append(eng)
        return eng

    def _run_chunk(
        self,
        bin_path: str,
        n_eps: int,
        seed: int,
        oneply: bool,
        jacoby: bool,
        max_plies: int,
    ):
        eng = self._get_thread_engine(bin_path)
        return eng.collect(
            None,
            seed,
            n_eps,
            oneply=oneply,
            jacoby=jacoby,
            max_plies=max_plies,
        )

    def submit_round(
        self,
        bin_path: str,
        round_size: int,
        rng: random.Random,
        *,
        oneply: bool,
        jacoby: bool,
        max_plies: int,
        chunk_eps: Optional[int] = None,
    ) -> ThreadedRoundHandle:
        if chunk_eps is None:
            chunk_eps = default_chunk_eps(round_size, self.workers, oneply)
        chunks = split_chunks(round_size, chunk_eps)
        seeds = [rng.randint(0, 2**31 - 1) for _ in chunks]
        # Pre-open once on the calling thread so `puretd-capi-neon`'s
        # Arc<Model> cache is populated before worker threads open `bin_path`.
        warm_engine = Engine(bin_path, self.backend) if chunks else None
        futures = [
            self._pool.submit(
                self._run_chunk,
                bin_path,
                n_eps,
                seed,
                oneply,
                jacoby,
                max_plies,
            )
            for n_eps, seed in zip(chunks, seeds)
        ]
        return ThreadedRoundHandle(futures, seeds, warm_engine)

    def close(self) -> None:
        self._pool.shutdown(wait=True)
        with self._engines_lock:
            engines = list(self._all_engines)
            self._all_engines.clear()
        for eng in engines:
            try:
                eng.close()
            except Exception:
                pass
