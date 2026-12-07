"""Locate the GNUbg executable used for play and preflight checks."""
import os
import shutil
import sys
from pathlib import Path


def resolve_gnubg_command() -> str:
    """Return the override, the first executable on PATH, or a platform default."""
    override = os.environ.get("GNUBG_CMD")
    if override is not None:
        found = shutil.which(override)
        return os.path.abspath(found) if found else override

    name = "gnubg-cli.exe" if sys.platform == "win32" else "gnubg"
    found = shutil.which(name)
    if found:
        return os.path.abspath(found)

    if sys.platform == "win32":
        for folder in ("gnubg", "GNU Backgammon"):
            for prefix in (r"C:\Program Files (x86)", r"C:\Program Files"):
                candidate = Path(prefix, folder, name)
                if candidate.is_file():
                    return str(candidate)
        return name

    if sys.platform == "darwin":
        for bindir in (Path.home() / ".local/bin", Path("/opt/homebrew/bin"), Path("/usr/local/bin")):
            found = shutil.which(str(bindir / name))
            if found:
                return found
    return "/usr/games/gnubg"
