#!/usr/bin/env python3
"""PureTD Grandmaster Training Control Room — local web dashboard launcher.

Usage:
    .venv/bin/python tools/training_dashboard.py --host 127.0.0.1 --port 8765 [--open]
"""

from __future__ import annotations

import argparse
from pathlib import Path
import signal
import sys
import webbrowser

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.dashboard.server import create_server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Launch the PureTD Grandmaster Training Control Room local web app."
    )
    ap.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    ap.add_argument("--port", type=int, default=8765, help="Bind port (default: 8765)")
    ap.add_argument("--open", action="store_true", help="Open the dashboard URL in the default browser")
    ap.add_argument("--quiet", action="store_true", help="Suppress per-request HTTP access logs")
    args = ap.parse_args(argv)

    srv = create_server(host=args.host, port=args.port, repo_root=_REPO_ROOT, quiet=args.quiet)
    bound_host, bound_port = srv.server_address[:2]
    url = f"http://{bound_host}:{bound_port}"
    print(f"PureTD Grandmaster Control Room running at {url}")
    print(f"Repository root: {_REPO_ROOT}")
    print("Press Ctrl+C to stop.")

    def _handle_sig(_signum: int, _frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_sig)

    if args.open:
        try:
            webbrowser.open(url)
        except Exception:
            pass

    try:
        srv.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nShutting down PureTD Control Room...")
    finally:
        srv.shutdown()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
