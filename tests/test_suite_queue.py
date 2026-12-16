"""Exercise the shared Mac reservation from independent command-line sessions."""

import json
from pathlib import Path
import subprocess
import sys

import pytest


SCRIPT = Path(__file__).resolve().parents[1] / "tools" / "suite_queue.py"


@pytest.fixture
def session(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    for repo in ("puretd", "neondojo"):
        folder = tmp_path / repo
        folder.mkdir()
        (folder / "plan.md").write_text("Compare contact choices on fresh games.")

    def invoke(repo, *args, wait=True, ok=True):
        proc = subprocess.Popen(
            [sys.executable, str(SCRIPT), *args], cwd=tmp_path / repo,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        if not wait:
            return proc
        out, err = proc.communicate(timeout=10)
        assert (proc.returncode == 0) == ok, (out, err)
        return json.loads(out) if ok else err

    return invoke


def reserve(session, repo, run, **kwargs):
    return session(repo, "reserve", run, "--owner", repo, "--plan", "plan.md", **kwargs)


def test_one_slot_across_concurrent_sessions(session):
    repos = ("puretd", "neondojo")
    procs = [reserve(session, r, r + "-01", wait=False) for r in repos]
    results = [p.communicate(timeout=10) for p in procs]
    assert sorted(p.returncode for p in procs) == [0, 1], results
    winner = next(r for r, p in zip(repos, procs) if p.returncode == 0)
    loser = next(err for (_, err), p in zip(results, procs) if p.returncode)
    assert winner + "-01" in loser
    assert session("neondojo", "status")["active"]["owner"] == winner


def test_handoff_preserves_history_and_rejects_stale_release(session, tmp_path):
    assert session("puretd", "status")["active"] is None
    run = reserve(session, "puretd", "contact-01")
    assert run["plan"] == str(tmp_path / "puretd" / "plan.md")
    assert len(run["plan_sha256"]) == 64
    args = ("--decision", "stop", "--report", "result.md")
    assert session("puretd", "finish", "contact-01", "--owner", "puretd", *args, ok=False)
    (tmp_path / "puretd" / "result.md").write_text("Stopped after screening.")
    for run_id, owner in (("contact-01", "other"), ("contact-02", "puretd")):
        assert session("puretd", "finish", run_id, "--owner", owner, *args, ok=False)
    assert session("neondojo", "status")["active"] == run
    closed = session("puretd", "finish", "contact-01", "--owner", "puretd", *args)
    assert closed["decision"] == "stop" and closed["finished_utc"]
    assert len(closed["report_sha256"]) == 64
    assert session("neondojo", "status")["history"] == [closed]
    assert reserve(session, "neondojo", "contact-01", ok=False)
    current = reserve(session, "neondojo", "contact-02")
    assert session("puretd", "finish", "contact-01", "--owner", "puretd", *args, ok=False)
    assert session("puretd", "status")["active"] == current


def test_require_plan_before_reservation(session, tmp_path):
    (tmp_path / "puretd" / "plan.md").write_text(" ")
    assert reserve(session, "puretd", "empty", ok=False)
    assert session("neondojo", "status")["active"] is None


def test_unmatched_finish_on_new_mac_leaves_queue_readable(session, tmp_path):
    (tmp_path / "neondojo" / "report.md").write_text("No matching run.")
    error = session(
        "neondojo", "finish", "absent", "--owner", "neondojo",
        "--decision", "stop", "--report", "report.md", ok=False,
    )
    assert "No matching active reservation" in error
    assert session("puretd", "status") == {"active": None, "history": []}
