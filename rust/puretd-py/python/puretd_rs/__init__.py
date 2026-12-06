"""puretd_rs -- Thin localized PyO3 harness over PureTD's Rust analysis engine.

Exposes:
- ``RustEngine``: direct PyO3 binding to ``puretd_search::Engine`` (GIL-released,
  bit-exact sparse NEON 0- to 2-ply expectimax, match play, and 14-core VR rollouts).
- ``RustAgent``: ``agents.Agent`` adapter for ``play_models.py``, ``variance.py``,
  and ``pytest`` parity suites (accepts ``.bin`` or ``.pt`` checkpoints with zero
  PyTorch dependency via ``tools/export_bgnv_stdlib.py``).
"""

from puretd_rs._puretd_rs import (
    RustEngine,
    __version__,
    default_all_core_threads,
    default_pcore_threads,
)
from puretd_rs.agent import (
    RustAgent,
    export_bgnv_cached,
    play_batch_vr,
    resolve_bearoff_path,
)

__all__ = [
    "RustEngine",
    "RustAgent",
    "play_batch_vr",
    "export_bgnv_cached",
    "resolve_bearoff_path",
    "default_pcore_threads",
    "default_all_core_threads",
    "__version__",
]
