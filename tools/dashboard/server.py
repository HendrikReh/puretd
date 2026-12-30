"""Zero-dependency stdlib ThreadingHTTPServer for PureTD Grandmaster Control Room.

Serves REST API (`/api/*`), live Server-Sent Events (`/api/events`), and static
frontend assets from `tools/dashboard/static/`.
"""

from __future__ import annotations

from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
from pathlib import Path
import queue
import sqlite3
import socket
import threading
from typing import Any
from urllib.parse import parse_qs, urlsplit

from .. import suite_queue
from . import __version__
from .advisor import build_advisor, calculate_power
from .registry import (
    build_lineage,
    build_pipeline,
    diff_models,
    inspect_system,
    read_run_detail,
    read_run_log,
    scan_models,
    scan_runs,
)
from .paths import job_path
from .session import RequestError, Session, loopback, read_body
from .runner import EventBroadcaster, JobManager, estimate_job


STATIC_DIR = Path(__file__).resolve().parent / "static"

_MIME_OVERRIDES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
}


def read_reservation() -> dict[str, Any]:
    """Return the shared-Mac reservation from `tools/suite_queue.py` without changing the queue.

    A queue that does not exist yet has no reservation. `ok` is false only when it cannot be read.
    """
    try:
        active = suite_queue.status()["active"]
        if active is not None:
            active = {key: active[key] for key in (*suite_queue.RESERVATION_KEYS, "started_utc")}
    except (OSError, sqlite3.Error, LookupError) as exc:
        return {"ok": False, "active": None, "error": str(exc)}
    return {"ok": True, "active": active}


class DashboardServer(ThreadingHTTPServer):
    """Multi-threaded HTTP server owning shared repository state, JobManager, and SSE bus."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(
        self,
        server_address: tuple[str, int],
        repo_root: Path,
        static_dir: Path | None = None,
        quiet: bool = False,
    ) -> None:
        host, port = server_address
        host = loopback(host)
        if host == "::1":
            self.address_family = socket.AF_INET6
        self.repo_root = Path(repo_root).resolve()
        self.static_dir = Path(static_dir).resolve() if static_dir else STATIC_DIR
        self.quiet = quiet
        self.broadcaster = EventBroadcaster()
        self.job_manager = JobManager(self.repo_root, self.broadcaster)
        self.stop_event = threading.Event()
        super().__init__((host, port), DashboardRequestHandler)
        self.session = Session(*self.server_address[:2])

    def shutdown(self) -> None:
        self.stop_event.set()
        self.job_manager.shutdown()
        super().shutdown()


class DashboardRequestHandler(BaseHTTPRequestHandler):
    timeout = 15
    protocol_version = "HTTP/1.1"
    server: DashboardServer  # type: ignore[assignment]

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError):
            # Browsers may close an idle connection or event stream on navigation.
            pass

    def log_message(self, fmt: str, *args: Any) -> None:
        if not self.server.quiet:
            try:
                super().log_message("%s %s", self.command, getattr(self, "_status", "-"))
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Response helpers
    # ------------------------------------------------------------------

    def send_response(self, code, message=None):
        self._status = code
        super().send_response(code, message)
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")

    def _send_json(self, status: int, payload: Any, *, cookie=None) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        if self.close_connection:
            self.send_header("Connection", "close")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def _dispatch(self):
        try:
            path = self.server.session.authorize(self.command, self.path, self.headers)
            qs = parse_qs(urlsplit(self.path).query, max_num_fields=16)
            if any(len(values) != 1 for values in qs.values()):
                raise RequestError(400, "Duplicate query field")
            if self.command == "POST":
                self._post(path, qs, read_body(self.headers, self.rfile))
            else:
                self._get(path, qs)
        except RequestError as exc:
            self.close_connection = True
            self._send_json(exc.status, {"ok": False, "error": str(exc)})
        except (ValueError, TypeError, OverflowError, RecursionError):
            self.close_connection = True
            self._send_json(400, {"ok": False, "error": "Invalid request parameters"})

    do_GET = do_POST = _dispatch

    # ------------------------------------------------------------------
    # Static file serving
    # ------------------------------------------------------------------

    def _serve_static(self, rel_name: str) -> None:
        clean = rel_name.lstrip("/")
        if clean.startswith("static/"):
            clean = clean[len("static/"):]
        if not clean or clean == "/":
            clean = "index.html"
        if ".." in clean or "\x00" in clean:
            self._send_json(400, {"error": "Invalid static path"})
            return
        target = (self.server.static_dir / clean).resolve()
        try:
            target.relative_to(self.server.static_dir.resolve())
        except ValueError:
            self._send_json(403, {"error": "Forbidden"})
            return
        if not target.is_file():
            if clean == "favicon.ico":
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            self._send_json(404, {"error": f"Static asset not found: {clean}"})
            return
        ctype = _MIME_OVERRIDES.get(target.suffix.lower())
        if not ctype:
            guessed, _ = mimetypes.guess_type(str(target))
            ctype = guessed or "application/octet-stream"
        self._send_bytes(200, ctype, target.read_bytes())

    # ------------------------------------------------------------------
    # SSE stream (`/api/events`)
    # ------------------------------------------------------------------

    def _handle_sse(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def write_event(name: str, data: dict[str, Any]) -> bool:
            msg = f"event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode("utf-8")
            try:
                self.wfile.write(msg)
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        sub = self.server.broadcaster.subscribe()
        try:
            hello = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "active_job": self.server.job_manager.active_job(),
                "server_version": __version__,
            }
            if not write_event("hello", hello):
                return

            last_hb = threading.Event()
            hb_counter = 0
            while not self.server.stop_event.is_set():
                try:
                    ev_name, ev_data = sub.get(timeout=1.0)
                    if not write_event(ev_name, ev_data):
                        break
                    hb_counter = 0
                except queue.Empty:
                    hb_counter += 1
                    if hb_counter >= 10:
                        hb_counter = 0
                        if not write_event("heartbeat", {"ts": datetime.now(timezone.utc).isoformat()}):
                            break
        finally:
            self.server.broadcaster.unsubscribe(sub)

    # ------------------------------------------------------------------
    # GET Router
    # ------------------------------------------------------------------

    def _get(self, path, qs):
        if path == "/api/session":
            self._send_json(200, {"ok": True})
            return

        if path == "/api/events":
            self._handle_sse()
            return

        if path == "/api/health":
            self._send_json(200, {"ok": True, "version": __version__,
                                  "busy": bool(self.server.job_manager.active_jobs())})
            return

        if path == "/api/system":
            force = (qs.get("refresh", ["0"])[0] in ("1", "true"))
            self._send_json(200, inspect_system(self.server.repo_root, force=force))
            return

        if path == "/api/reservation":
            self._send_json(200, read_reservation())
            return

        if path == "/api/models":
            runs_data = scan_runs(self.server.repo_root, self.server.job_manager.snapshot())
            self._send_json(200, scan_models(self.server.repo_root, run_evals=runs_data["evals"]))
            return

        if path == "/api/models/diff":
            a_id = (qs.get("a") or [""])[0]
            b_id = (qs.get("b") or [""])[0]
            runs_data = scan_runs(self.server.repo_root, self.server.job_manager.snapshot())
            inv = scan_models(self.server.repo_root, run_evals=runs_data["evals"])
            by_id = {m["id"]: m for m in inv["models"]}
            if a_id not in by_id or b_id not in by_id:
                self._send_json(404, {"error": "One or both models not found", "a": a_id, "b": b_id})
                return
            self._send_json(200, diff_models(by_id[a_id], by_id[b_id]))
            return

        if path == "/api/lineage":
            runs_data = scan_runs(self.server.repo_root, self.server.job_manager.snapshot())
            inv = scan_models(self.server.repo_root, run_evals=runs_data["evals"])
            self._send_json(200, build_lineage(inv["models"]))
            return

        if path == "/api/pipeline":
            sys_info = inspect_system(self.server.repo_root)
            runs_data = scan_runs(self.server.repo_root, self.server.job_manager.snapshot())
            self._send_json(200, build_pipeline(self.server.repo_root, runs_data["runs"], sys_info["checks"]))
            return

        if path == "/api/runs":
            runs_data = scan_runs(self.server.repo_root, self.server.job_manager.snapshot())
            self._send_json(200, {"active_job": runs_data["active_job"], "runs": runs_data["runs"]})
            return

        if path.startswith("/api/runs/"):
            rest = path[len("/api/runs/"):]
            if rest.endswith("/log"):
                run_id = rest[:-len("/log")].strip("/")
                tail = int((qs.get("tail") or ["200"])[0])
                res = read_run_log(self.server.repo_root, run_id, tail=max(1, min(5000, tail)))
                if res is None:
                    self._send_json(404, {"error": f"Run log not found: {run_id}"})
                    return
                self._send_json(200, res)
                return
            run_id = rest.strip("/")
            detail = read_run_detail(self.server.repo_root, run_id, self.server.job_manager.snapshot())
            if detail is None:
                self._send_json(404, {"error": f"Run not found: {run_id}"})
                return
            self._send_json(200, detail)
            return

        if path == "/api/advisor":
            track = (qs.get("track") or ["cubeful-money"])[0]
            run_id = (qs.get("run_id") or [""])[0]
            sys_info = inspect_system(self.server.repo_root)
            managed = self.server.job_manager.snapshot()
            runs_data = scan_runs(self.server.repo_root, managed)
            inv = scan_models(self.server.repo_root, run_evals=runs_data["evals"])
            target_id = run_id or (runs_data["active_job"]["run_id"] if runs_data["active_job"] else (runs_data["runs"][0]["run_id"] if runs_data["runs"] else ""))
            detail = read_run_detail(self.server.repo_root, target_id, managed) if target_id else None
            adv = build_advisor(
                self.server.repo_root,
                inv["models"],
                runs_data,
                run_detail=detail,
                system_info=sys_info,
                track=track,
            )
            self._send_json(200, adv)
            return

        if path == "/api/jobs":
            snap = self.server.job_manager.snapshot()
            self._send_json(200, {
                "active_job": self.server.job_manager.active_job(),
                "active_jobs": self.server.job_manager.active_jobs(),
                "queued_jobs": self.server.job_manager.queued_jobs(),
                "jobs": list(snap.values()),
            })
            return

        if path.startswith("/api/"):
            self._send_json(404, {"error": f"Unknown API endpoint: {path}"})
            return

        # Static assets & SPA entry
        self._serve_static(path)

    # ------------------------------------------------------------------
    # POST Router
    # ------------------------------------------------------------------

    def _post(self, path, qs, body):
        if path == "/api/session":
            self._send_json(200, {"ok": True}, cookie=self.server.session.cookie())
            return

        if path == "/api/estimate":
            # `check_inputs` applies the file checks that `/api/jobs/start` makes.
            strict = body.get("check_inputs") is True
            self._send_json(200, estimate_job(self.server.repo_root, body, strict_inputs=strict))
            return

        if path == "/api/power":
            for key, role in (("side1", "opponent"), ("side2", "opponent"), ("reference", "model")):
                if body.get(key) not in (None, ""):
                    body[key], error = job_path(body[key], self.server.repo_root, role)
                    if error:
                        raise RequestError(400, error)
            self._send_json(200, calculate_power(body))
            return

        if path == "/api/jobs/start":
            status, res = self.server.job_manager.start_job(body)
            self._send_json(status, res)
            return

        if path == "/api/jobs/chain":
            steps = body.get("steps") if "steps" in body else body.get("chain")
            if (set(body) - {"reservation"}) not in ({"steps"}, {"chain"}) or not isinstance(steps, list):
                self._send_json(400, {"ok": False, "error": "Expected 'steps' (or 'chain') list of job payloads"})
                return
            status, res = self.server.job_manager.start_chain(steps, reservation=body.get("reservation"))
            self._send_json(status, res)
            return

        if path.startswith("/api/jobs/") and path.endswith("/stop"):
            run_id = path[len("/api/jobs/"):-len("/stop")].strip("/")
            force_value = qs.get("force", ["0"])[0]
            if set(qs) - {"force"} or force_value not in ("0", "1", "false", "true", "no", "yes"):
                raise RequestError(400, "Invalid stop option")
            force_qs = force_value in ("1", "true", "yes")
            if set(body) - {"force"} or type(body.get("force", False)) is not bool:
                raise RequestError(400, "Expected a boolean force option")
            force = force_qs or body.get("force", False)
            status, res = self.server.job_manager.stop_job(run_id, force=force)
            self._send_json(status, res)
            return

        if path.startswith("/api/jobs/") and path.endswith("/resume"):
            run_id = path[len("/api/jobs/"):-len("/resume")].strip("/")
            if set(body) - {"caffeinate", "save_every_minutes", "workers", "device", "allow_concurrent", "reservation"}:
                raise RequestError(400, "Unknown resume option")
            status, res = self.server.job_manager.resume_job(run_id, overrides=body)
            self._send_json(status, res)
            return

        self._send_json(404, {"ok": False, "error": f"Unknown POST endpoint: {path}"})


def create_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    repo_root: Path | None = None,
    static_dir: Path | None = None,
    quiet: bool = False,
) -> DashboardServer:
    root = repo_root or Path(__file__).resolve().parents[2]
    return DashboardServer((host, port), repo_root=root, static_dir=static_dir, quiet=quiet)
