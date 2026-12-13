"""Reconstruct the Rust labeler's allowlisted options from dashboard or CLI runs."""

from __future__ import annotations

import math
import shlex
from typing import Any


PARTIAL_SUFFIXES = (".partial.npz", ".partial.shards")
PROB5_MODES = ("prob5", "cubeless-money", "cubeless_prob5", "cubeless-prob5")

# Payload / run_start key -> Rust flag. Never launch a logged command verbatim.
_FLAGS = {
    "base_ckpt": "--model", "bearoff": "--bearoff", "mode": "--mode",
    "broad_positions": "--broad-positions", "hard_positions": "--hard-positions",
    "hard_weight": "--hard-weight", "rollout_trials": "--rollout-trials",
    "rollout_truncate": "--rollout-truncate", "rollout_vr_plies": "--rollout-vr-plies",
    "explore_prob": "--explore-prob", "seed": "--seed", "sibling_top_k": "--sibling-top-k",
    "checkpoint_every": "--checkpoint-every", "workers": "--threads", "save_path": "--out",
}
RECIPE_KEYS = (*_FLAGS, "include_siblings")


def saved_recipe(start: dict, job: dict) -> dict[str, Any]:
    """Prefer what actually ran, including older logs with sibling flags only in argv."""
    original = job.get("original_payload")
    if not isinstance(original, dict):
        original = {}
    argv = start.get("argv") or job.get("argv")
    if not argv:
        try:
            argv = shlex.split(start.get("command") or job.get("command") or "")
        except ValueError:
            argv = []
    # Older launchers ignored some payload fields. With an argument list,
    # recover the actual CLI defaults and never inherit those ignored fields.
    has_args = isinstance(argv, list) and "--model" in argv
    settings = (
        {"broad_positions": 1000, "hard_positions": 200}
        if has_args else {key: original[key] for key in RECIPE_KEYS if key in original}
    )
    if job.get("base_ckpt"):
        settings.setdefault("base_ckpt", job["base_ckpt"])
    settings.update({key: start[key] for key in RECIPE_KEYS if key in start})
    if (start.get("checkpoint_every_broad") is not None
            and start["checkpoint_every_broad"] == start.get("checkpoint_every_hard")):
        settings["checkpoint_every"] = start["checkpoint_every_broad"]
    if has_args:
        settings["include_siblings"] = "--include-siblings" in argv
        by_flag = {flag: key for key, flag in _FLAGS.items()}
        for flag, value in zip(argv, argv[1:]):
            if isinstance(flag, str) and flag in by_flag:
                settings[by_flag[flag]] = value
    if "bearoff" in settings and not settings["bearoff"]:
        settings["bearoff"] = "none"
    mode = settings.get("mode") or start.get("game_mode") or original.get("game_mode") or job.get("track")
    if mode:
        settings["game_mode"] = "cubeless-money" if mode in PROB5_MODES else "cubeful-money"
        settings["mode"] = "prob5" if settings["game_mode"] == "cubeless-money" else "cubeful"
    return settings


def flags(settings: dict) -> list[str]:
    args = []
    for key, flag in _FLAGS.items():
        value = settings.get(key)
        if value not in (None, ""):
            args.extend([flag, str(value)])
    if settings.get("include_siblings"):
        args.append("--include-siblings")
    return args


def resume_command(settings: dict) -> str:
    return shlex.join([
        "caffeinate", "-i", "cargo", "run", "--release", "--manifest-path", "rust/Cargo.toml",
        "-p", "puretd-search", "--example", "label_bank", "--", *flags(settings), "--resume",
    ])


def numeric_options(payload: dict) -> dict:
    """Use Rust's ranges, keeping zero values and all 64 bits of a seed."""
    def integer(key, default, minimum=0, maximum=2**64 - 1):
        value = payload.get(key)
        if value in ("", None):
            return default
        n = int(str(value))
        if not minimum <= n <= maximum:
            raise ValueError(f"{key} must be in [{minimum}, {maximum}]")
        return n

    broad = integer("broad_positions", 100_000)
    hard = integer("hard_positions", 10_000)
    if not (broad or hard):
        raise ValueError("At least one position is required")
    weight = float(payload.get("hard_weight", 3.0))
    explore = float(payload.get("explore_prob", 0.12))
    if not math.isfinite(weight) or weight <= 0 or not 0 <= explore <= 1:
        raise ValueError("hard_weight must be positive and explore_prob must be in [0, 1]")
    if not isinstance(payload.get("include_siblings", False), bool):
        raise ValueError("include_siblings must be a boolean")
    return {
        "broad_positions": broad, "hard_positions": hard,
        "hard_weight": weight, "explore_prob": 0 if explore == 0 else explore,
        "rollout_trials": integer("rollout_trials", 72, 1, 2**32 - 1),
        "rollout_truncate": integer("rollout_truncate", 12, 0, 65535),
        "rollout_vr_plies": integer("rollout_vr_plies", 6, 0, 65535),
        "seed": integer("seed", 20261206),
        "include_siblings": payload.get("include_siblings", False),
        "sibling_top_k": integer("sibling_top_k", 3, 1),
        "checkpoint_every": integer("checkpoint_every", None),
    }
