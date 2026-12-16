#!/usr/bin/env python3
"""Coordinate one heavy NeonGammonSuite job across worktrees on the shared Mac."""

import argparse
from contextlib import closing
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
