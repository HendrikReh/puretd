"""agents.Agent adapter and stdlib .pt -> BGNV helper for puretd_rs."""

from __future__ import annotations

import atexit
import itertools
import os
from pathlib import Path
import shutil
import sys
import tempfile
import threading
from typing import Any, Callable, List, Optional, Sequence, Tuple

import numpy as np

from puretd_rs._puretd_rs import RustEngine, play_batch_vr as _play_batch_vr_raw


def _find_repo_root() -> Optional[Path]:
    env = os.environ.get("PURETD_REPO", "").strip()
    if env:
        p = Path(env).resolve()
        if (p / "backgammon_engine.py").is_file():
            return p
    # Check cwd and parents, then relative to this file (editable install).
    candidates = [Path.cwd().resolve(), Path(__file__).resolve()]
    for start in candidates:
        for d in (start, *start.parents):
            if (d / "backgammon_engine.py").is_file() and (d / "agents.py").is_file():
                return d
    return None


def _ensure_repo_on_path() -> Optional[Path]:
    root = _find_repo_root()
    if root is not None:
        s = str(root)
        if s not in sys.path:
            sys.path.insert(0, s)
    return root


_REPO_ROOT = _ensure_repo_on_path()

try:
    from agents import Agent, CubeOffer
    from backgammon_engine import BoardState, Play
except ImportError as exc:  # pragma: no cover - only when imported outside PureTD repo
    raise ImportError(
        "puretd_rs.agent requires the PureTD repository on sys.path "
        "(run from the PureTD repo root or set PURETD_REPO)"
    ) from exc


# ── Zero-torch .pt -> BGNV export cache ─────────────────────────────────────

_EXPORT_LOCK = threading.Lock()
_EXPORT_DIR: Optional[str] = None
_EXPORT_SEQ = itertools.count()
_EXPORT_CACHE: dict[Tuple[str, int, int], str] = {}


def _private_export_path(stem: str) -> str:
    global _EXPORT_DIR
    if _EXPORT_DIR is None:
        _EXPORT_DIR = tempfile.mkdtemp(prefix="puretd_rs_bgnv_")
        atexit.register(shutil.rmtree, _EXPORT_DIR, ignore_errors=True)
    return os.path.join(_EXPORT_DIR, f"{stem}_{next(_EXPORT_SEQ)}.bin")


def export_bgnv_cached(model_path: str | os.PathLike[str]) -> str:
    """Return a format-2 BGNV ``.bin`` path for ``model_path``.

    If ``model_path`` already ends with ``.bin``, returns its resolved path as-is.
    If ``model_path`` is a ``.pt`` checkpoint, exports it once per process into a
    private ``0700`` temp directory using the zero-torch ``tools/export_bgnv_stdlib.py``
    exporter (falling back to ``export_weights.py`` only if needed).
    """
    p = Path(model_path).resolve()
    if not p.is_file():
        raise FileNotFoundError(f"model file not found: {p}")
    if p.suffix.lower() == ".bin":
        return str(p)

    st = p.stat()
    key = (str(p), st.st_mtime_ns, st.st_size)
    with _EXPORT_LOCK:
        cached = _EXPORT_CACHE.get(key)
        if cached is not None and os.path.isfile(cached):
            return cached
        out_path = _private_export_path(p.stem)
        try:
            from tools.export_bgnv_stdlib import export_pt_to_bgnv

            export_pt_to_bgnv(p, Path(out_path))
        except Exception:
            # Fallback for non-standard checkpoints requiring torch.load.
            import export_weights
            from model import load_model

            net = load_model(str(p))
            export_weights.export_live(net, out_path)
        _EXPORT_CACHE[key] = out_path
        return out_path


def resolve_bearoff_path(bearoff: bool | str | os.PathLike[str] | None) -> Optional[str]:
    """Resolve ``bearoff`` argument to an existing ``bg_bearoff_c.bin`` path or ``None``."""
    if bearoff is None or bearoff is False:
        return None
    if isinstance(bearoff, (str, os.PathLike)):
        p = Path(bearoff).resolve()
        if not p.is_file():
            raise FileNotFoundError(f"bearoff table not found: {p}")
        return str(p)

    # bearoff is True: prefer local-exports/bg_bearoff_c.bin, then bearoff.c_table_path().
    if _REPO_ROOT is not None:
        local_bo = _REPO_ROOT / "local-exports" / "bg_bearoff_c.bin"
        if local_bo.is_file():
            return str(local_bo)
    try:
        import bearoff as _bo

        c_path = Path(_bo.c_table_path())
        if c_path.is_file():
            return str(c_path)
    except Exception:
        pass
    raise FileNotFoundError(
        "bearoff=True requested, but bg_bearoff_c.bin was not found in "
        "local-exports/bg_bearoff_c.bin or bearoff.c_table_path(). "
        "Build it with `cd rust && cargo run --release -p puretd-search --example build_bearoff`."
    )


def _board_from_tuple(tup: Tuple[Tuple[int, ...], Tuple[int, int], Tuple[int, int], int]) -> BoardState:
    pts, bar, off, turn = tup
    return BoardState(list(pts), list(bar), list(off), int(turn))


def _hydrate_move_dict(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    if "state" in out and isinstance(out["state"], tuple):
        out["state"] = _board_from_tuple(out["state"])
    return out


def _hydrate_rollout_dict(d: dict[str, Any]) -> dict[str, Any]:
    out = dict(d)
    if "candidates" in out:
        out["candidates"] = [_hydrate_move_dict(c) for c in out["candidates"]]
    return out


class RustAgent(Agent):
    """``agents.Agent`` adapter over ``puretd_rs.RustEngine``.

    Supports 0-, 1-, and 2-ply expectimax across DMP, cubeless money, cubeful money,
    ``prob5``, and money Janowski (``janowski=True``), plus match-play analysis and
    14-core truncated cubeful VR rollouts.
    """

    def __init__(
        self,
        model: str | os.PathLike[str],
        *,
        plies: int = 0,
        preset: Optional[str] = None,
        twoply_k: Optional[int] = None,
        root_filter: Any = None,
        level1_filter: Any = None,
        janowski: bool = False,
        bearoff: bool | str | os.PathLike[str] | None = None,
        bearoff_hazard: bool = True,
        prob5_bearoff: bool = False,
        board_sanity: Optional[bool] = None,
        janowski_x: float = 0.76,
        cube_fold: bool = True,
        fold_0ply: bool = True,
        cube_levels_none: bool = False,
        clamp_cubeful_leaves: Optional[bool] = None,
        parity_internal_fold: bool = False,
        parity_select1_root: bool = False,
        threads: Optional[int] = None,
        cache_mb: int = 32,
        engine: Optional[RustEngine] = None,
    ) -> None:
        if preset is not None and plies == 0:
            p_low = preset.lower()
            if p_low in ("analysis-1ply", "analysis_1ply", "1ply"):
                plies = 1
            elif p_low in ("analysis-2ply", "analysis_2ply", "2ply", "play-2ply", "play_2ply", "exact"):
                plies = 2
        if twoply_k is not None and twoply_k > 0 and plies < 2:
            plies = 2
        if plies not in (0, 1, 2):
            raise ValueError(f"RustAgent supports plies 0, 1, or 2 (got {plies})")

        if engine is not None:
            self.engine = engine
        else:
            bin_path = export_bgnv_cached(model)
            # For Janowski, default bearoff=True unless caller explicitly passed False.
            bo_arg = True if (janowski and bearoff is None) else bearoff
            bo_path = resolve_bearoff_path(bo_arg)
            self.engine = RustEngine(
                bin_path,
                janowski=janowski,
                bearoff_path=bo_path,
                bearoff_hazard=bearoff_hazard,
                prob5_bearoff=prob5_bearoff,
                board_sanity=board_sanity,
                janowski_x=janowski_x,
                cube_fold=cube_fold,
                fold_0ply=fold_0ply,
                cube_levels_none=cube_levels_none,
                clamp_cubeful_leaves=clamp_cubeful_leaves,
                parity_internal_fold=parity_internal_fold,
                parity_select1_root=parity_select1_root,
                root_filter=root_filter,
                level1_filter=level1_filter,
                twoply_k=twoply_k if (twoply_k and twoply_k > 0) else None,
                preset=preset,
                threads=threads,
                cache_mb=cache_mb,
            )

        self.model_path = str(model)
        self.plies = int(plies)
        self.oneply = self.plies == 1
        self.twoply_k = int(twoply_k or 0)
        self.preset = preset
        self.kind: str = self.engine.kind
        self.is_cubeful: bool = self.engine.is_cubeful
        self.output_mode: str = self.engine.output_mode
        self.describe: str = self.engine.describe

    def close(self) -> None:
        self.engine.close()

    def __enter__(self) -> "RustAgent":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    # ── checker decisions ───────────────────────────────────────────────

    def _default_cube(self):
        if not self.is_cubeful:
            return None
        from modes import MatchState

        return MatchState()

    def choose_checker_action(
        self,
        state: BoardState,
        dice: Tuple[int, int],
        actions: Optional[List[Tuple[Play, BoardState]]] = None,
    ) -> Optional[Tuple[Play, BoardState]]:
        """Pick ``(play, next_state)`` or ``None`` on a forced pass.

        When ``actions`` is supplied, matches the returned successor state against
        ``actions`` (matching ``CAgent.choose_checker_action``).
        """
        cube = self._default_cube()
        res = self.engine.best_move(state, int(dice[0]), int(dice[1]), cube, self.plies)
        if res is None:
            return None
        _idx, moves, next_tup, _score = res
        ns = _board_from_tuple(next_tup)
        if actions is None:
            return moves, ns
        for p, s in actions:
            if s == ns:
                return p, s
        raise RuntimeError("RustAgent choice is not among the given legal actions")

    def choose_next_state(
        self, state: BoardState, dice: Tuple[int, int]
    ) -> Optional[BoardState]:
        cube = self._default_cube()
        res = self.engine.best_move(state, int(dice[0]), int(dice[1]), cube, self.plies)
        if res is None:
            return None
        return _board_from_tuple(res[2])

    def choose_checker_action_cubeful(
        self, state: BoardState, dice: Tuple[int, int], match_state
    ) -> Optional[Tuple[BoardState, float]]:
        """Cubeful move selection: ``(next_state, mover_view_value)``, or ``None`` on pass."""
        cube = match_state if self.is_cubeful else None
        res = self.engine.best_move(state, int(dice[0]), int(dice[1]), cube, self.plies)
        if res is None:
            return None
        return _board_from_tuple(res[2]), float(res[3])

    # ── cube decisions ──────────────────────────────────────────────────

    def offer_double(self, state: BoardState, match_state) -> CubeOffer:
        if not self.is_cubeful:
            return CubeOffer(should_double=False, _cache=None)
        should_double, ce = self.engine.offer_double(state, match_state, self.plies)
        return CubeOffer(should_double=bool(should_double), _cache=ce)

    def respond_to_double(
        self,
        state: BoardState,
        match_state,
        hint: Optional[CubeOffer] = None,
    ) -> bool:
        if not self.is_cubeful:
            return True
        ce = getattr(hint, "_cache", None)
        if not isinstance(ce, dict) or "v_double_take" not in ce:
            ce = None
        return bool(self.engine.respond_to_double(state, match_state, self.plies, ce))

    # ── scalar / vector / 21-dice value queries ─────────────────────────

    def evaluate(
        self, state: BoardState, match_state=None, is_cube_action: bool = False
    ) -> float:
        cube = match_state if match_state is not None else self._default_cube()
        return float(self.engine.value(state, cube if self.is_cubeful else None, is_cube_action))

    def evaluate_batch(
        self,
        states: Sequence[BoardState],
        match_state=None,
        is_cube_action: bool = False,
    ) -> np.ndarray:
        if not states:
            return np.empty(0, dtype=np.float32)
        cube = match_state if match_state is not None else self._default_cube()
        vals = self.engine.evaluate_batch(
            states,
            cube if self.is_cubeful else None,
            is_cube_action,
        )
        return np.asarray(vals, dtype=np.float32)

    def value_prob5(self, state: BoardState) -> Tuple[np.ndarray, float]:
        probs, eq = self.engine.value_prob5(state)
        return np.asarray(probs, dtype=np.float32), float(eq)

    def value_oneply_checker(self, state: BoardState) -> float:
        cube = self._default_cube()
        return float(self.engine.value_1ply(state, cube if self.is_cubeful else None))

    def value_oneply_checker_cubeful(self, state: BoardState, match_state) -> float:
        return float(self.engine.value_1ply(state, match_state if self.is_cubeful else None))

    def dice_values(self, state: BoardState, ms=None) -> np.ndarray:
        """21 mover-view money reference values in ``DICE_PAIRS`` order (for ``variance.py``)."""
        cube = ms if self.is_cubeful else None
        return np.asarray(self.engine.dice_values(state, cube), dtype=np.float64)

    # ── full analysis & rollout convenience methods ─────────────────────

    def analyze_moves(
        self,
        state: BoardState,
        dice: Tuple[int, int],
        match_state=None,
        *,
        plies: Optional[int] = None,
        preset: Optional[str] = None,
        on_depth: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> List[dict[str, Any]]:
        cube = match_state if match_state is not None else self._default_cube()
        cb = None
        if on_depth is not None:
            def cb(upd):
                u = dict(upd)
                u["moves"] = [_hydrate_move_dict(m) for m in u.get("moves", ())]
                on_depth(u)
        rows = self.engine.analyze_moves(
            state,
            int(dice[0]),
            int(dice[1]),
            cube if self.is_cubeful else None,
            self.plies if plies is None else int(plies),
            preset,
            cb,
        )
        return [_hydrate_move_dict(m) for m in rows]

    def analyze_cube(
        self,
        state: BoardState,
        match_state,
        *,
        plies: Optional[int] = None,
        preset: Optional[str] = None,
        on_depth: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        return self.engine.analyze_cube(
            state,
            match_state,
            self.plies if plies is None else int(plies),
            preset,
            on_depth,
        )

    def analyze_match_moves(
        self,
        state: BoardState,
        dice: Tuple[int, int],
        match_ctx,
        *,
        plies: Optional[int] = None,
        preset: Optional[str] = None,
        on_depth: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> List[dict[str, Any]]:
        cb = None
        if on_depth is not None:
            def cb(upd):
                u = dict(upd)
                u["moves"] = [_hydrate_move_dict(m) for m in u.get("moves", ())]
                on_depth(u)
        rows = self.engine.analyze_match_moves(
            state,
            int(dice[0]),
            int(dice[1]),
            match_ctx,
            self.plies if plies is None else int(plies),
            preset,
            cb,
        )
        return [_hydrate_move_dict(m) for m in rows]

    def analyze_match_cube(
        self,
        state: BoardState,
        match_ctx,
        *,
        plies: Optional[int] = None,
        preset: Optional[str] = None,
        on_depth: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> dict[str, Any]:
        return self.engine.analyze_match_cube(
            state,
            match_ctx,
            self.plies if plies is None else int(plies),
            preset,
            on_depth,
        )

    def rollout_moves(
        self,
        state: BoardState,
        dice: Tuple[int, int],
        match_state=None,
        *,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        **kwargs,
    ) -> dict[str, Any]:
        cube = match_state if match_state is not None else self._default_cube()
        cb = (lambda p: on_progress(_hydrate_rollout_dict(p))) if on_progress else None
        res = self.engine.rollout_moves(
            state,
            int(dice[0]),
            int(dice[1]),
            cube if self.is_cubeful else None,
            on_progress=cb,
            **kwargs,
        )
        return _hydrate_rollout_dict(res)

    def rollout_cube(
        self,
        state: BoardState,
        match_state,
        *,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        **kwargs,
    ) -> dict[str, Any]:
        return self.engine.rollout_cube(
            state, match_state, on_progress=on_progress, **kwargs
        )

    def rollout_match_moves(
        self,
        state: BoardState,
        dice: Tuple[int, int],
        match_ctx,
        *,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        **kwargs,
    ) -> dict[str, Any]:
        cb = (lambda p: on_progress(_hydrate_rollout_dict(p))) if on_progress else None
        res = self.engine.rollout_match_moves(
            state,
            int(dice[0]),
            int(dice[1]),
            match_ctx,
            on_progress=cb,
            **kwargs,
        )
        return _hydrate_rollout_dict(res)

    def rollout_match_cube(
        self,
        state: BoardState,
        match_ctx,
        *,
        on_progress: Optional[Callable[[dict[str, Any]], None]] = None,
        **kwargs,
    ) -> dict[str, Any]:
        return self.engine.rollout_match_cube(
            state, match_ctx, on_progress=on_progress, **kwargs
        )


def _unwrap_engine(obj: RustAgent | RustEngine) -> RustEngine:
    if isinstance(obj, RustAgent):
        return obj.engine
    if isinstance(obj, RustEngine):
        return obj
    raise TypeError(f"expected RustAgent or RustEngine, got {type(obj).__name__}")


def play_batch_vr(
    side1: RustAgent | RustEngine,
    side2: RustAgent | RustEngine,
    reference: Optional[RustAgent | RustEngine],
    pair_seeds: Sequence[int],
    *,
    cubeful: bool = False,
    jacoby: bool = True,
    plies1: Optional[int] = None,
    plies2: Optional[int] = None,
    every: int = 1,
    single_pass: bool = True,
    threads: int = 1,
    cube_cap: Optional[int] = None,
    pair_start: int = 0,
) -> dict[str, np.ndarray]:
    """Play a batch of paired-dice VR money games natively in Rust.

    Accepts either :class:`RustAgent` or :class:`RustEngine` instances for
    ``side1``, ``side2``, and ``reference`` (``None`` disables luck correction).
    Releases the Python GIL for the entire batch and shares ``Arc<Model>``
    weights across Rust worker threads when ``threads == 0`` (all cores) or
    ``threads > 1``.

    Returns a ``dict[str, np.ndarray]`` with ``(len(pair_seeds), 2)`` arrays
    matching ``experiments/head_to_head/variance_external.py:RustRunner.chunk()``.
    """
    e1 = _unwrap_engine(side1)
    e2 = _unwrap_engine(side2)
    e_ref = _unwrap_engine(reference) if reference is not None else None
    p1 = (side1.plies if isinstance(side1, RustAgent) else 0) if plies1 is None else int(plies1)
    p2 = (side2.plies if isinstance(side2, RustAgent) else 0) if plies2 is None else int(plies2)
    seeds_list = [int(s) for s in pair_seeds]
    n = len(seeds_list)

    raw_dict = _play_batch_vr_raw(
        e1,
        e2,
        e_ref,
        seeds_list,
        cubeful=bool(cubeful),
        jacoby=bool(jacoby),
        plies1=p1,
        plies2=p2,
        every=int(every),
        single_pass=bool(single_pass),
        threads=int(threads),
        cube_cap=None if cube_cap is None else int(cube_cap),
        pair_start=int(pair_start),
    )

    return {
        "raw": np.asarray(raw_dict["raw"], dtype=np.float64).reshape(n, 2),
        "luck": np.asarray(raw_dict["luck"], dtype=np.float64).reshape(n, 2),
        "turns": np.asarray(raw_dict["turns"], dtype=np.int32).reshape(n, 2),
        "corrected": np.asarray(raw_dict["corrected"], dtype=np.int32).reshape(n, 2),
        "cube_value": np.asarray(raw_dict["cube_value"], dtype=np.int32).reshape(n, 2),
        "ended_by_drop": np.asarray(raw_dict["ended_by_drop"], dtype=bool).reshape(n, 2),
        "seconds": np.asarray(raw_dict["seconds"], dtype=np.float64).reshape(n, 2),
        "cpu_seconds": np.asarray(raw_dict["cpu_seconds"], dtype=np.float64).reshape(n, 2),
    }
