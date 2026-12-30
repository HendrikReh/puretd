#!/usr/bin/env python3
"""Coordinate one heavy NeonGammonSuite job across worktrees on the shared Mac."""

import argparse
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3


DATABASE = Path.home() / "Library/Application Support/NeonGammonSuite/training.sqlite3"


def reference(path):
    path = path.expanduser().resolve(strict=True)
    if not path.is_file():
        raise ValueError(f"Expected a plan or report file: {path}")
    data = path.read_bytes()
    if not data.strip():
        raise ValueError(f"Empty plan or report: {path}")
    return str(path), hashlib.sha256(data).hexdigest()


def status():
    if not DATABASE.exists():
        return {"active": None, "history": []}
    with closing(sqlite3.connect(DATABASE.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        rows = [dict(r) for r in db.execute("SELECT * FROM runs ORDER BY rowid DESC")]
    active = rows.pop(0) if rows and rows[0]["finished_utc"] is None else None
    return {"active": active, "history": rows}


class ReservationError(Exception):
    """The submitted reservation is missing, stale or unverifiable."""

    def __init__(self, message, *, unavailable=False):
        super().__init__(message)
        self.unavailable = unavailable


RESERVATION_KEYS = ("run_id", "owner", "plan_sha256")


@contextmanager
def launch_guard(expected):
    """Keep finish/reserve from changing the slot between the check and process creation.

    Use the same writer lock as update(), without creating or changing any records.
    Closing the connection releases the lock even if starting the worker fails.
    """
    if not isinstance(expected, dict) or set(expected) != set(RESERVATION_KEYS) or not all(
        isinstance(value, str) and value.strip() for value in expected.values()
    ):
        raise ReservationError("Supply the reservation run ID, owner and plan SHA-256.")
    try:
        # mode=rw never creates a missing database. Do not initialize a queue from a launch.
        if not DATABASE.exists():
            raise ReservationError("Reserve the Mac with tools/suite_queue.py before starting this job.")
        db = sqlite3.connect(DATABASE.as_uri() + "?mode=rw", uri=True, timeout=1)
    except (OSError, sqlite3.Error) as exc:
        raise ReservationError("Cannot open the shared Mac queue.", unavailable=True) from exc
    with closing(db):
        try:
            db.row_factory = sqlite3.Row
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT * FROM runs WHERE finished_utc IS NULL LIMIT 2").fetchall()
            if not rows:
                raise ReservationError("No active reservation. Reserve the Mac before starting this job.")
            if len(rows) != 1:
                raise ReservationError("Ambiguous shared Mac reservation.", unavailable=True)
            active = rows[0]
            if any(expected[key] != active[key] for key in RESERVATION_KEYS):
                raise ReservationError("Reservation changed or does not match the run ID, owner and plan.")
            path, digest = reference(Path(active["plan"]))
            if (path, digest) != (active["plan"], active["plan_sha256"]):
                raise ReservationError("The reserved plan changed. Restore it or reserve a new run.")
        except (OSError, sqlite3.Error, LookupError, TypeError, ValueError, RuntimeError) as exc:
            raise ReservationError("Cannot verify the shared Mac queue or plan.", unavailable=True) from exc
        yield


def update(args):
    reserve = args.command == "reserve"
    path, digest = reference(args.plan if reserve else args.report)
    DATABASE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with closing(sqlite3.connect(DATABASE)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, owner TEXT NOT NULL, started_utc TEXT NOT NULL,
                plan TEXT NOT NULL, plan_sha256 TEXT NOT NULL,
                finished_utc TEXT, decision TEXT, report TEXT, report_sha256 TEXT
            )
        """)
        # Keep initialization even if the first operation fails. Serialize check and claim.
        db.execute("BEGIN IMMEDIATE")
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        if reserve:
            active = db.execute("SELECT * FROM runs WHERE finished_utc IS NULL").fetchone()
            if active:
                raise ValueError(f"Mac reserved by {active['owner']} for {active['run_id']}")
            if db.execute("SELECT 1 FROM runs WHERE run_id = ?", (args.run_id,)).fetchone():
                raise ValueError(f"Run ID already used: {args.run_id}")
            db.execute(
                "INSERT INTO runs (run_id, owner, started_utc, plan, plan_sha256) VALUES (?, ?, ?, ?, ?)",
                (args.run_id, args.owner, now, path, digest),
            )
        else:
            result = db.execute(
                """UPDATE runs SET finished_utc = ?, decision = ?, report = ?, report_sha256 = ?
                   WHERE run_id = ? AND owner = ? AND finished_utc IS NULL""",
                (now, args.decision, path, digest, args.run_id, args.owner),
            )
            if result.rowcount != 1:
                raise ValueError("No matching active reservation. Check status and owner.")
        return dict(db.execute("SELECT * FROM runs WHERE run_id = ?", (args.run_id,)).fetchone())


def label(value):
    if not value.strip():
        raise argparse.ArgumentTypeError("A nonempty identifier is required")
    return value.strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="Show the active reservation and completed runs")
    reserve = commands.add_parser("reserve", help="Claim the Mac before launching a job")
    finish = commands.add_parser("finish", help="Record a decision and release the Mac")
    for command in (reserve, finish):
        command.add_argument("run_id", type=label)
        command.add_argument("--owner", required=True, type=label)
    reserve.add_argument("--plan", type=Path, required=True)
    finish.add_argument("--decision", choices=("stop", "continue", "propose"), required=True)
    finish.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = status() if args.command == "status" else update(args)
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
