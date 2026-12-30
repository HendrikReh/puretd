"""Path policy shared by dashboard discovery, job estimates and launch."""

from pathlib import Path
import re


OUTPUTS = {
    "train_batch": "checkpoint", "train_prob5": "checkpoint",
    "distill": "checkpoint", "average_checkpoints": "checkpoint",
    "collect_positions": "bank", "label_bank": "bank",
    "export_bgnv": "export", "variance": "comparison",
}

_SCOPES = {
    "model": (("best_models", "models", "working_models"), (".pt",)),
    "checkpoint": (("working_models",), (".pt",)),
    "bank": (("working_models",), (".npz",)),
    "resume": (("working_models",), (".resume.pt", ".partial.npz", ".partial.shards")),
    "binary": (("local-exports",), (".bin",)),
    "export": (("local-exports",), (".bin",)),
    "comparison": (("logs",), (".npz",)),
}


def valid_id(value):
    return isinstance(value, str) and ".." not in value and bool(
        re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.-]{0,127}", value)
    )


def confined(root: Path, path: Path) -> bool:
    """Check each component, including dangling links and not-yet-created outputs."""
    try:
        parts = path.relative_to(root).parts
        current = root
        for part in parts:
            if part == ".." or "\\" in part or not part.isprintable():
                return False
            current = current / part
            if current.is_symlink():
                return False
        return bool(parts)
    except (OSError, ValueError):
        return False


def safe_run(root: Path, run_id: str) -> bool:
    directory = root / "runs" / run_id
    return valid_id(run_id) and all(
        confined(root, directory / name)
        for name in ("job_meta.json", "stdout.log", "metrics.jsonl", "variance_results.npz")
    )


def job_path(raw, root: Path, role="model") -> tuple[str | None, str | None]:
    if raw is None or raw == "":
        return None, None
    if not isinstance(raw, str) or not raw.isprintable() or not raw.strip():
        return None, "Expected a printable file path"
    raw = raw.strip()
    if role == "opponent":
        if raw in ("gnubg-ext", "gnubg-ext-full", "gnubg-nn"):
            return raw, None
        role = "model"
    if role == "bearoff" and raw == "none":
        return raw, None
    if role == "bearoff":
        role = "binary"
    path = root / raw
    if not confined(root, path):
        return None, "Path must stay inside the checkout without symbolic links"
    rel = path.relative_to(root)
    dirs, suffixes = _SCOPES[role]
    if len(rel.parts) < 2 or rel.parts[0] not in dirs or not rel.suffix or not rel.name.endswith(suffixes):
        return None, f"Expected {' or '.join(suffixes)} under {' or '.join(dirs)}"
    if role == "export" and rel.name.lower() == "bg_bearoff_c.bin":
        return None, "The bearoff database is reserved"
    if role in ("checkpoint", "bank", "export", "comparison"):
        for suffix in (".resume.pt", ".partial.npz", ".partial.shards", ".tmp"):
            if not confined(root, path.with_name(path.name + suffix)):
                return None, "Invalid output sidecar path"
    return rel.as_posix(), None
