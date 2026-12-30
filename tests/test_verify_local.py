"""Exercise verification boundaries without running builds or touching the Mac queue."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import verify_local as verify


def test_default_is_synthetic_and_offline(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CARGO_TARGET_DIR", "/another/checkout")
    monkeypatch.setenv("PYTEST_ADDOPTS", "-k nonexistent")
    monkeypatch.setenv("BG_TESTS_SLOW", "1")
    overrides = ("OUT", "PURETD_LIBDIR", "BG_COLLECT_DUMP", "BG_METRICS_LOG", "BG_RUN_ID", "BG_SERVER_FAULTLOG")
    for key in overrides:
        monkeypatch.setenv(key, "external")
    monkeypatch.setattr(verify.suite_queue, "status", lambda: pytest.fail("live queue access"))
    monkeypatch.setattr(verify.subprocess, "run", lambda *a, **k: pytest.fail("unexpected process"))
    assert verify.main(["--dry-run", "--report", "unused"]) == 0
    assert not list(tmp_path.iterdir())
    assert "test_bank_split.py" in capsys.readouterr().out
    for profile in ("quick", "standard"):
        steps = verify.plan(profile)
        assert len(steps) == 1
        assert steps[0][0] == "pytest"
        assert "--slow" not in steps[0][1]
        verify.check_reservation(SimpleNamespace(profile=profile))
    env = verify.environment()
    assert env["CARGO_TARGET_DIR"] == str(verify.ROOT / "rust/target")
    assert env["CARGO_NET_OFFLINE"] == "true"
    assert not set(overrides).intersection(env)
    assert "PYTEST_ADDOPTS" not in env and "BG_TESTS_SLOW" not in env


def test_profiles_have_separate_workloads():
    for profile in verify.PROFILES:
        steps = dict(verify.plan(profile))
        if profile == "performance":
            assert "bench_2ply" in steps["fixed-pool 2-ply benchmark"]
            assert "_2ply_latency" in steps["2-ply latency"]
            assert "--test-threads=1" in steps["2-ply latency"]
            continue
        assert all("bench_2ply" not in command for command in steps.values())
        assert all((verify.ROOT / path).is_file() for path in steps["pytest"] if path.endswith(".py"))
        if profile in ("integration", "release"):
            assert "tests/test_gm_tooling.py" in steps["pytest"]
            assert "tests/test_training_dashboard.py" in steps["pytest"]
            assert "tests/test_tier_b_pipeline.py" in steps["pytest"]
            assert list(steps).index("native backends") < list(steps).index("pytest")
    release = dict(verify.plan("release"))
    assert "--frozen" in release["Rust parity"]
    assert release["Rust parity"][-2:] == ["--skip", "_2ply_latency"]
    assert release["strict handbook"][-2:] == ["--clean", "--strict"]


@pytest.mark.parametrize("profile", sorted(verify.RESERVED))
def test_reservation_required_and_rechecked(profile, tmp_path, monkeypatch):
    plan = tmp_path / "plan"
    plan.write_text("synthetic run")
    active = dict(run_id="r", owner="a", plan=str(plan), plan_sha256=verify.suite_queue.reference(plan)[1])
    monkeypatch.setattr(verify.suite_queue, "status", lambda: {"active": active})
    with pytest.raises(SystemExit) as exc:
        verify.main([profile])
    assert exc.value.code == 2
    args = SimpleNamespace(profile=profile, run_id="r", owner="a")
    verify.check_reservation(args)
    for field in ("owner", "run_id"):
        with monkeypatch.context() as m:
            m.setitem(active, field, "other")
            with pytest.raises(ValueError, match="reservation"):
                verify.check_reservation(args)
    plan.write_text("changed")
    with pytest.raises(ValueError, match="plan changed"):
        verify.check_reservation(args)
    monkeypatch.setattr(verify.suite_queue, "status", lambda: {"active": None})
    with pytest.raises(ValueError, match="reservation"):
        verify.check_reservation(args)


def test_release_requires_bearoff_in_worktree(tmp_path, monkeypatch):
    monkeypatch.setattr(verify, "ROOT", tmp_path)
    for name in verify.PERFORMANCE_ASSETS:
        path = tmp_path / "local-exports" / name
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(b"fixture")
    verify.check_assets("performance")
    (tmp_path / "local-exports/bg_bearoff_c.bin").write_bytes(b"")
    with pytest.raises(ValueError, match="bg_bearoff"):
        verify.check_assets("release")


@pytest.mark.parametrize("outcome", ["passed", "skipped", "empty", "no_xml", "failed", "interrupted"])
def test_profile_reports_and_stops_on_failure(outcome, tmp_path, monkeypatch):
    report = tmp_path / "new result.json"
    calls = []

    def execute(command, *, cwd, env):
        assert cwd == verify.ROOT
        calls.append(command[0])
        if command[0] == "next":
            return SimpleNamespace(returncode=0)
        if outcome == "interrupted":
            raise KeyboardInterrupt
        xml = Path(command[-1].split("=", 1)[1])
        if outcome != "no_xml":
            body = "<skipped/>" if outcome == "skipped" else ""
            case = "" if outcome == "empty" else f"<testcase>{body}</testcase>"
            xml.write_text(f"<testsuite>{case}</testsuite>")
        return SimpleNamespace(returncode=7 if outcome == "failed" else 0)

    monkeypatch.setattr(verify.subprocess, "run", execute)
    monkeypatch.setattr(verify, "plan", lambda profile: [("pytest", ["test"]), ("later", ["next"])])
    status = verify.main(["--report", str(report)])
    assert status == {"passed": 0, "interrupted": 130}.get(outcome, 1)
    assert calls == (["test", "next"] if status == 0 else ["test"])
    original = report.read_bytes()
    result = json.loads(original)
    assert result["status"] == (outcome if outcome in ("passed", "interrupted") else "failed")
    if outcome == "skipped":
        assert result["steps"][0]["skipped"] == 1
    assert verify.main(["--report", str(report)]) == 1
    assert report.read_bytes() == original


def test_only_one_reserved_verifier_can_run(tmp_path, monkeypatch):
    monkeypatch.setattr(verify.suite_queue, "DATABASE", tmp_path / "training.sqlite3")
    monkeypatch.setattr(verify, "check_reservation", lambda args: None)
    args = SimpleNamespace(profile="integration")
    with verify.reservation(args):
        with pytest.raises(ValueError, match="already running"), verify.reservation(args):
            pytest.fail("second verifier entered")
    with verify.reservation(args):
        pass
