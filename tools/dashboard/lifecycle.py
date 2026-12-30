"""Atomic run records and read-only reconciliation of earlier Control Room jobs."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import uuid
from pathlib import Path

from .paths import confined, safe_run, valid_id


def new_execution() -> dict:
    return {"execution_id": uuid.uuid4().hex, "controller_pid": os.getpid()}


def write_record(root: Path, run_id: str, info: dict) -> None:
    """Replace a complete record in one rename. Never truncate a prior good state."""
    if not safe_run(root, run_id):
        raise OSError("Invalid run directory")
    directory = root / "runs" / run_id
    directory.mkdir(parents=True, exist_ok=True)
    data = json.dumps(info, indent=2, allow_nan=False)
    with tempfile.NamedTemporaryFile(dir=directory, delete=False, mode="w", encoding="utf-8") as file:
        temporary = Path(file.name)
        try:
            file.write(data)
            file.flush()
            os.fsync(file.fileno())
            os.replace(temporary, directory / "job_meta.json")
        finally:
            temporary.unlink(missing_ok=True)


def read_record(root: Path, run_id: str) -> dict:
    if not safe_run(root, run_id):
        return {}
    path = root / "runs" / run_id / "job_meta.json"
    try:
        info = json.loads(path.read_text(encoding="utf-8"))
        # Older dashboards wrote just this link when resuming an imported CLI run.
        if isinstance(info, dict) and set(info) == {"resumed_as"} and valid_id(info["resumed_as"]):
            return info
        if (isinstance(info, dict) and info.get("run_id", run_id) == run_id
                and isinstance(info.get("status"), str)):
            return info
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError):
        pass
    return {"run_id": run_id, "status": "unknown", "active": True,
            "error": "Job record is unreadable. Verify the worker before recovering this run."}


def processes(pid: int | None = None) -> dict[int, tuple[int, str]] | None:
    """Get macOS process group and birth time without collecting command arguments."""
    selection = ["-p", str(pid)] if pid is not None else ["-ax"]
    try:
        result = subprocess.run(
            ["/bin/ps", *selection, "-o", "pid=,pgid=,lstart="],
            env={**os.environ, "LC_ALL": "C", "TZ": "UTC"},
            check=True, capture_output=True, text=True, timeout=3,
        )
        table = {}
        for line in result.stdout.splitlines():
            number, group, *started = line.split()
            if len(started) != 5:
                return None
            table[int(number)] = int(group), " ".join(started)
        if pid is None and os.getpid() not in table:
            return None
        return table
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def worker_identity(pid: int) -> dict:
    # Popen(start_new_session=True) makes the child's PID its process group ID.
    row = (processes(pid) or {}).get(pid)
    return {"pid": pid, "pgid": pid, "process_started": row[1] if row and row[0] == pid else None}


def pending(record: dict) -> bool:
    return bool(record.get("active")) or record.get("status") in ("queued", "starting", "running", "stopping", "unknown")


def observed_records(root: Path, owned: set[str], previous: set[str]) -> dict[str, dict]:
    """Include new launches and late results for jobs already under observation."""
    directory = root / "runs"
    if not confined(root, directory) or not directory.is_dir():
        return {}
    found = {}
    for entry in directory.iterdir():
        if entry.name in owned or not entry.is_dir():
            continue
        record = read_record(root, entry.name)
        if pending(record) or (entry.name in previous and record.get("status")):
            found[entry.name] = record
    return found


def reconcile(record: dict, table: dict | None, last_event) -> dict:
    """A process snapshot is evidence for display, never authority to send signals."""
    info = {**record, "recovered": True}
    if record.get("status") == "queued":
        return {**info, "status": "held", "active": False,
                "recovery_note": "Queued by another session. Check the original queue before resubmitting."}
    pid = record.get("pid")
    if type(pid) is int and pid > 1 and table is not None:
        row = table.get(pid)
        if (isinstance(record.get("execution_id"), str) and record["execution_id"]
                and record.get("pgid") == pid
                and row == (pid, record.get("process_started"))):
            return {**info, "status": "detached", "active": True,
                    "recovery_note": "Worker still present. Only the original dashboard can control it."}
        # A session leader can exit before the last member of its group.
        # A live controller can be between reaping its child and saving the final record.
        controller = record.get("controller_pid")
        owner_present = type(controller) is int and controller in table
        if row is None and not owner_present and not any(group == pid for group, _ in table.values()):
            event = last_event()
            outcome = str(event.get("status", "")).lower()
            if outcome in ("completed", "success", "done", "ok"):
                status = "completed"
            elif outcome in ("failed", "error"):
                status = "failed"
            elif outcome in ("cancelled", "stopped", "terminated"):
                status = "stopped"
            else:
                status = "interrupted"
            return {**info, "status": status, "active": False, "ended_at": event.get("ts"),
                    "recovery_note": "Worker group has exited. Status recovered from the last run record."}
    return {**info, "status": "unknown", "active": True,
            "recovery_note": "Cannot verify worker identity. Check the original session and processes before continuing."}
