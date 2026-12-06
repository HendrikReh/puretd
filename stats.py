"""
stats.py -- Statistical utilities for backgammon evaluation.

Bootstrap confidence intervals and p-values, reusable across
play_models.py and the experiment scripts.

Linear statistics (``np.mean``, ``capped_mean``, ``win_rate``, and
cluster/pair adapters wrapping them) use a fast vectorized in-process
NumPy bootstrap (exact multinomial over discrete support when unique
values <= 256, else chunked vectorized resampling to bound memory),
avoiding multi-process pickling of multi-MB arrays. General statistics
(e.g. ``np.median``, ``trimmed_mean``) run on a ProcessPoolExecutor.
For several back-to-back calls pass
``executor=ProcessPoolExecutor(max_workers=N)`` to reuse one pool; it
is not closed.
"""

import functools
import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np


# ── Robust location estimators ───────────────────────────────────────────────

def trimmed_mean(values, trim=0.01):
    """Mean with the top and bottom `trim` fraction removed."""
    arr = np.sort(np.asarray(values, dtype=np.float64))
    n = len(arr)
    k = int(trim * n)
    if k == 0 or n - 2 * k <= 0:
        return float(arr.mean()) if n else 0.0
    return float(arr[k:n - k].mean())


def capped_mean(values, cap=128.0):
    """Mean with per-value magnitude capped at `cap` (Winsorizing).

    The equity assuming no single game is worth more than ``cap``
    points. Retains all samples and keeps the sign of tail values.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float(np.clip(arr, -cap, cap).mean())


def win_rate(values):
    """Fraction of strictly positive values (win rate for signed per-game equities)."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return 0.0
    return float((arr > 0).mean())


# ── Vectorized fast path for linear bootstrap statistics ─────────────────────

_MAX_DISCRETE_SUPPORT = 256
# Cap temporary resample buffers to ~32 MiB (4M int64 / float64 elements).
_VECTOR_ELEM_BUDGET = 4_000_000


def _reduce_rows(arr: np.ndarray) -> np.ndarray:
    """Reduce a 1D or N-D cluster array to 1D per-unit means."""
    if arr.ndim == 1:
        return np.ascontiguousarray(arr, dtype=np.float64)
    return np.ascontiguousarray(arr.mean(axis=tuple(range(1, arr.ndim))), dtype=np.float64)


def _vectorized_linear_spec(arr: np.ndarray, statistic):
    """Return ``(vec_1d, shift)`` if ``statistic(resample_of_arr)`` equals
    ``resample_of_vec_1d.mean() + shift``, else ``None``."""
    if statistic is np.mean:
        return _reduce_rows(arr), 0.0
    if statistic is capped_mean:
        return _reduce_rows(np.clip(arr, -128.0, 128.0)), 0.0
    if isinstance(statistic, functools.partial) and statistic.func is capped_mean:
        cap = statistic.keywords.get("cap", statistic.args[0] if statistic.args else 128.0)
        return _reduce_rows(np.clip(arr, -cap, cap)), 0.0
    if statistic is win_rate:
        return _reduce_rows((arr > 0).astype(np.float64)), 0.0
    spec_fn = getattr(statistic, "_bootstrap_linear_vec", None)
    if callable(spec_fn):
        return spec_fn(arr)
    return None


def _bootstrap_vectorized_mean(vec: np.ndarray, shift: float, n_boot: int, seed) -> np.ndarray:
    """Chunked vectorized non-parametric bootstrap of ``mean(vec) + shift``.

    When ``vec`` has small discrete support (<= 256 unique finite values, as
    for all backgammon money/win-rate payoff vectors), draws exact
    ``Multinomial(n, empirical_probs)`` counts — mathematically identical to
    sampling ``n`` items with replacement, in O(n_boot * K) time instead of
    O(n_boot * n). Otherwise uses memory-bounded chunked vectorized gathers.
    """
    n = len(vec)
    rng = np.random.default_rng(seed)
    boot_stats = np.empty(n_boot, dtype=np.float64)

    use_discrete = False
    uniq = counts = None
    if not np.isnan(vec).any():
        # Quick probe on large arrays to avoid sorting continuous data.
        probe_ok = (n <= 4096) or (len(np.unique(vec[:512])) <= _MAX_DISCRETE_SUPPORT)
        if probe_ok:
            uniq, counts = np.unique(vec, return_counts=True)
            if len(uniq) <= _MAX_DISCRETE_SUPPORT:
                use_discrete = True

    if use_discrete:
        probs = counts.astype(np.float64) / float(n)
        k = len(uniq)
        chunk = max(1, min(n_boot, _VECTOR_ELEM_BUDGET // max(k, 1)))
        idx = 0
        inv_n = 1.0 / float(n)
        while idx < n_boot:
            bs = min(chunk, n_boot - idx)
            draws = rng.multinomial(n, probs, size=bs)
            boot_stats[idx:idx + bs] = (draws @ uniq) * inv_n + shift
            idx += bs
        return boot_stats

    # General continuous case: chunked vectorized index gather, bounded memory.
    chunk = max(1, min(n_boot, _VECTOR_ELEM_BUDGET // max(n, 1)))
    idx = 0
    while idx < n_boot:
        bs = min(chunk, n_boot - idx)
        sample_idx = rng.integers(0, n, size=(bs, n))
        boot_stats[idx:idx + bs] = vec[sample_idx].mean(axis=1) + shift
        idx += bs
    return boot_stats


# ── Parallel bootstrap ───────────────────────────────────────────────────────

def _bootstrap_batch(arr, statistic, n_iters, seed):
    """Worker: run `n_iters` bootstrap resamples, return array of stats.
    Must stay top-level so that it pickles for ProcessPoolExecutor.
    """
    rng = np.random.default_rng(seed)
    n = len(arr)
    out = np.empty(n_iters)
    for i in range(n_iters):
        out[i] = statistic(rng.choice(arr, size=n, replace=True))
    return out


def _bootstrap_batch_pickled(args):
    """Tuple-unpacking wrapper for ProcessPoolExecutor.map."""
    return _bootstrap_batch(*args)


def bootstrap_ci_statistic(
    values, statistic, n_boot=10000, ci=0.95, seed=42, n_jobs=None,
    executor=None,
):
    """Non-parametric bootstrap CI + p-value for an arbitrary statistic.

    Args:
        values: array-like of per-game values.
        statistic: picklable callable taking a numpy array and returning
            a scalar (e.g. ``np.mean``, ``np.median``, ``trimmed_mean``,
            ``capped_mean``, ``win_rate``).
            Lambdas are not picklable. Use ``functools.partial`` if the
            statistic needs bound parameters.
        n_boot: bootstrap resamples (must be >= 1).
        ci: confidence level.
        seed: RNG seed.
        n_jobs: worker count; defaults to min(cpu_count, 32). Ignored
            when ``executor`` is provided or the vectorized fast path applies.
        executor: optional ProcessPoolExecutor reused across calls. The
            function will NOT close it. When ``None`` (default), a fresh
            pool is created and closed for this call (only for non-vectorized
            statistics).

    Returns:
        (lo, hi, pval). ``pval`` is the **two-sided percentile-bootstrap
        p-value** relative to 0 (not BCa or basic-bootstrap).
    """
    arr = np.asarray(values, dtype=np.float64)
    n = len(arr)
    if n == 0:
        return 0.0, 0.0, 1.0
    if n_boot <= 0:
        raise ValueError(f"n_boot must be >= 1 (got {n_boot})")

    linear = _vectorized_linear_spec(arr, statistic)
    if linear is not None:
        vec, shift = linear
        boot_stats = _bootstrap_vectorized_mean(vec, shift, n_boot, seed)
        obs = float(vec.mean()) + shift
    else:
        if executor is not None:
            n_jobs = (executor._max_workers
                      if hasattr(executor, "_max_workers") else
                      (os.cpu_count() or 1))
        elif n_jobs is None:
            n_jobs = min(os.cpu_count() or 1, 32)
        n_jobs = max(1, min(n_jobs, n_boot))

        ss = np.random.SeedSequence(seed)
        child_seeds = ss.spawn(n_jobs)
        per_job = n_boot // n_jobs
        remainder = n_boot - per_job * n_jobs
        jobs = []
        for i in range(n_jobs):
            iters = per_job + (1 if i < remainder else 0)
            jobs.append((arr, statistic, iters, child_seeds[i]))

        boot_stats = np.empty(n_boot)
        idx = 0
        if n_jobs == 1:
            arrs = [_bootstrap_batch(*j) for j in jobs]
        elif executor is not None:
            arrs = list(executor.map(_bootstrap_batch_pickled, jobs))
        else:
            with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                arrs = list(ex.map(_bootstrap_batch_pickled, jobs))
        for out in arrs:
            boot_stats[idx:idx + len(out)] = out
            idx += len(out)
        obs = statistic(arr)

    boot_stats.sort()

    alpha = (1 - ci) / 2
    lo = float(boot_stats[int(alpha * n_boot)])
    hi = float(boot_stats[int((1 - alpha) * n_boot)])

    if obs >= 0:
        pval = min(1.0, 2 * float((boot_stats <= 0).sum()) / n_boot)
    else:
        pval = min(1.0, 2 * float((boot_stats >= 0).sum()) / n_boot)
    return lo, hi, pval


def bootstrap_ci(values, n_boot=10000, ci=0.95, seed=42, n_jobs=None,
                 executor=None):
    """Non-parametric bootstrap confidence interval for the mean.
    Thin wrapper over ``bootstrap_ci_statistic(values, np.mean, ...)``.
    """
    return bootstrap_ci_statistic(
        values, np.mean, n_boot=n_boot, ci=ci, seed=seed, n_jobs=n_jobs,
        executor=executor,
    )
