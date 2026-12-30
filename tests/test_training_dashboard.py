"""Comprehensive tests for the PureTD Grandmaster Training Control Room backend."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest

from tools import suite_queue
from tools.dashboard import lifecycle, registry
from tools.dashboard.advisor import build_advisor, calculate_power
from tools.dashboard.registry import (
    _read_tail_lines,
    build_pipeline,
    clear_caches,
    compute_l2_footprint,
    diff_models,
    inspect_system,
    load_benchmarks,
    parse_metrics_jsonl,
    scan_models,
    scan_runs,
)
from tools.dashboard.runner import (
    ALLOWED_TOOLS,
    CPU_HEAVY_TOOLS,
    GPU_HEAVY_TOOLS,
    HEAVY_TOOLS,
    EventBroadcaster,
    JobManager,
    _job_resource_classes,
    estimate_job,
)
from tools.dashboard.server import create_server
from tools.metrics_log import MetricsLogger

REPO_ROOT = Path(__file__).resolve().parent.parent

EXPECTED_PIPELINE_STAGES = [
    "preflight",
    "phase0_distill_4l",
    "phase0_polish_4l",
    "phase0_swa_4l",
    "phase1_expand_5lw",
    "phase1_1ply_5lw",
    "phase2_exit_bank_r1",
    "phase2_exit_sl_r1",
    "phase2_exit_polish_r1",
    "phase3_exit_r2",
    "phase3_match_calib",
    "tier3_certify",
]


_AUTH = {}


def _base_url(srv):
    origin = srv.session.origin
    _AUTH[origin] = f"Bearer {srv.session.secret}"
    return origin


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    headers["Authorization"] = _AUTH[url.split("/api/")[0]]
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


@pytest.fixture(scope="module")
def live_server():
    srv = create_server(host="127.0.0.1", port=0, repo_root=REPO_ROOT, quiet=True)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    yield _base_url(srv), srv
    srv.shutdown()
    srv.server_close()
    t.join(timeout=3)


# ---------------------------------------------------------------------------
# 1. Live Ephemeral-Port API Integration Tests (Real Repo Data)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["0.0.0.0", "::", "example.invalid", "127.0.0.1.example"])
def test_dashboard_only_binds_explicit_loopback(host, tmp_path):
    with pytest.raises(ValueError, match="local dashboard"):
        create_server(host=host, port=0, repo_root=tmp_path)


def test_session_exchange_and_restart(tmp_path, capsys, monkeypatch):
    from http.client import HTTPConnection

    srv = create_server(host="localhost", port=0, repo_root=tmp_path)
    origin = srv.session.origin
    port = srv.server_address[1]
    auth = {"Authorization": f"Bearer {srv.session.secret}"}

    def request(path, headers=None, data=None):
        conn = HTTPConnection("127.0.0.1", port, timeout=4)
        try:
            headers = dict(headers or {})
            if data is not None:
                headers.setdefault("Content-Type", "application/json")
            conn.request("GET" if data is None else "POST", path, data, headers)
            r = conn.getresponse()
            result = r.read() if r.getheader("Content-Type", "").startswith("application/json") else b""
            return r.status, r.headers, result
        finally:
            conn.close()

    thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.05})
    thread.start()
    try:
        assert srv.session.launch_url.startswith(f"{origin}/#session=")
        assert srv.server_address[0] == "127.0.0.1"
        assert "frame-ancestors 'none'" in request("/")[1]["Content-Security-Policy"]
        health = json.loads(request("/api/health")[2])
        assert set(health) == {"ok", "version", "busy"} and health["busy"] is False
        monkeypatch.setattr(srv.job_manager, "active_jobs", lambda: [{"run_id": "private"}])
        assert json.loads(request("/api/health")[2])["busy"] is True
        for path in ("/api/jobs", "/api/events", "/api/models", "/api/reservation", "/api/session"):
            assert request(path)[0] == 401
        assert request("/api/jobs/start", data=b"{}")[0] == 401
        assert request("/api/session", {"Authorization": "Bearer stale"}, b"{}")[0] == 401
        for extra in ({"Host": "example.invalid"}, {"Origin": "null"},
                      {"Origin": "http://localhost:1234"}, {"Sec-Fetch-Site": "cross-site"}):
            assert request("/api/jobs", {**auth, **extra})[0] == 403
        status, headers, body = request("/api/session", {**auth, "Origin": origin}, b"{}")
        assert status == 200 and json.loads(body) == {"ok": True}
        cookie = headers["Set-Cookie"]
        assert "HttpOnly" in cookie and "SameSite=Strict" in cookie and "Path=/api/" in cookie
        assert srv.session.secret not in cookie
        session = {"Cookie": cookie.split(";")[0]}
        assert request("/api/jobs", session)[0] == 200
        assert request("/api/events", session)[0] == 200
        data = b'{"tool":"train_batch"}'
        assert request("/api/estimate", session, data)[0] == 403
        same = {**session, "Origin": origin}
        assert request("/api/estimate", same, data)[0] == 200
        assert request("/api/session", same, b"{}")[0] == 401
        assert request("/api/jobs", {**session, "Origin": "http://example.invalid"})[0] == 403
        # Rotate on the same origin, as when restarting on the default port.
        srv.session = type(srv.session)(*srv.server_address[:2])
        assert request("/api/jobs", session)[0] == 401
        assert request("/api/jobs", auth)[0] == 401
        assert not srv.job_manager.snapshot() and not (tmp_path / "runs").exists()
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3)
    log = capsys.readouterr().err
    assert auth["Authorization"].split()[1] not in log and session["Cookie"] not in log


def test_invalid_request_bodies(live_server):
    from http.client import HTTPConnection

    _, srv = live_server
    for data, headers, status in (
        (b"{}", {"Content-Type": "text/plain"}, 415),
        (b"{}", {"Content-Length": str(2 * 1024 * 1024 + 1)}, 413),
        (b"{}", {"Content-Length": "-1"}, 400),
        (b"{}", {"Transfer-Encoding": "chunked"}, 400),
        (b"[]", {}, 400), (b"{", {}, 400), (b"\xff", {}, 400),
        (b'{"workers":NaN}', {}, 400), (b'{"lr":1e400}', {}, 400),
        (b'{"tool":"variance","tool":"train_batch"}', {}, 400),
    ):
        conn = HTTPConnection(*srv.server_address[:2], timeout=3)
        try:
            conn.request("POST", "/api/estimate", data, {
                "Authorization": f"Bearer {srv.session.secret}", "Content-Type": "application/json", **headers,
            })
            assert conn.getresponse().status == status
        finally:
            conn.close()


def test_job_options_and_paths_fail_before_launch(tmp_path, monkeypatch):
    manager = JobManager(tmp_path, EventBroadcaster())
    monkeypatch.setattr(manager, "_spawn_job_process", lambda **kw: pytest.fail("unexpected launch"))
    valid = {"tool": "train_batch", "save_path": "working_models/round 1.pt"}
    for backend in ("simd", "torch", "neon", "cblas", "ref"):
        estimate = estimate_job(tmp_path, {**valid, "c_collect_backend": backend})
        assert estimate["ok"], estimate["errors"]
    for invalid in (
        {"run_id": "."}, {"run_id": "nested/name"}, {"save_path": "best_models/release.pt"},
        {"save_path": "working_models/wrong.bin"}, {"save_path": "tools/train.py"},
        {"base_ckpt": "working_models/../models/a.pt"}, {"base_ckpt": "gnubg-ext"},
        {"base_ckpt": "working_models\\a.pt"}, {"resume_state_path": "models/old.pt"},
        {"tool": "export_bgnv", "save_path": "local-exports/bg_bearoff_c.bin"},
        {"tool": "variance", "save_path": "runs/old/variance_results.npz"},
        {"tool": "label_bank", "base_ckpt": "models/teacher.bin"},
        {"device": "unknown"}, {"allow_concurrent": "false"}, {"lr": "NaN"},
        {"post_checkpoint_eval": {"reference": "other/checkpoint.pt"}},
        {"env_overrides": {"GNUBG_CMD": "untrusted"}}, {"env_overrides": {"OMP_NUM_THREADS": "-3"}},
        {"argv": ["unsupported"]}, {"command": "unsupported"},
    ):
        payload = {**valid, **invalid}
        assert not estimate_job(tmp_path, payload)["ok"], invalid
        assert manager.start_job(payload)[0] == 400
    for invalid in ({"depends_on": [1]}, {"depends_on": [False]}, {"device": "unknown"}):
        assert manager.start_chain([valid, {**valid, **invalid}])[0] == 400
    assert not manager.snapshot() and not (tmp_path / "runs").exists()


def test_confined_dashboard_files(tmp_path):
    from tools.dashboard.registry import read_run_detail, read_run_log

    root = tmp_path / "checkout"
    run = root / "runs/example"
    run.mkdir(parents=True)
    (root / "working_models").mkdir()
    external = tmp_path / "outside"
    external.write_text("external")
    (run / "stdout.log").symlink_to(external)
    (root / "logs").symlink_to(tmp_path, target_is_directory=True)
    (root / "models").symlink_to(tmp_path, target_is_directory=True)
    (root / "working_models/out.pt.resume.pt").symlink_to(external)
    (root / "working_models/distilled.pt").symlink_to(tmp_path / "missing")
    assert not scan_runs(root)["runs"]
    assert read_run_detail(root, "example") is None
    assert read_run_log(root, "example") is None
    assert read_run_log(root, "logs_outside") is None
    assert not estimate_job(root, {"tool": "distill"})["ok"]
    assert not estimate_job(root, {"tool": "train_batch", "save_path": "working_models/out.pt"})["ok"]
    assert not estimate_job(root, {"tool": "train_batch", "base_ckpt": "models/input.pt"})["ok"]
    (root / "local-exports").mkdir()
    missing = estimate_job(root, {"tool": "label_bank"})
    assert missing["ok"] and "--bearoff" not in missing["argv"]
    (root / "local-exports/bg_bearoff_c.bin").symlink_to(external)
    assert not estimate_job(root, {"tool": "label_bank"})["ok"]
    assert estimate_job(root, {"tool": "label_bank", "bearoff": "none"})["ok"]
    assert external.read_text() == "external"


def test_health_and_system_endpoints(live_server):
    base, _ = live_server
    code, health = _http_json(f"{base}/api/health")
    assert code == 200 and health["ok"] is True

    code, sys_info = _http_json(f"{base}/api/system")
    assert code == 200
    assert sys_info["l2_budget_mb"] == 16.0
    assert sys_info["disk_free_gb"] > 0
    for key in ("venv", "mlx", "libpuretd_neon", "puretd_rs", "bearoff_db", "gnubg", "label_bank_bin"):
        assert key in sys_info["checks"]
        assert "ok" in sys_info["checks"][key]
    assert len(sys_info["gates"]) == 3
    assert len(sys_info["reference_benchmarks"]) >= 4


def test_system_reports_the_about_facts(live_server):
    base, _ = live_server
    _, sys_info = _http_json(f"{base}/api/system")
    about = sys_info["about"]
    assert f'version = "{about["version"]}"' in (REPO_ROOT / "rust" / "Cargo.toml").read_text(encoding="utf-8")
    assert re.fullmatch(r"[0-9a-f]{40}", about["commit"])
    assert about["commit"].startswith(sys_info["git_commit"])
    assert re.fullmatch(r"\d{4}-\d\d-\d\d", about["commit_date"])
    license_text = (REPO_ROOT / "LICENSE").read_text(encoding="utf-8")
    assert about["license"] == license_text.splitlines()[0]
    assert about["copyright"] and f"Copyright {about['copyright']}\n" in license_text
    assert f"#define BGC_ABI_VERSION {about['c_api_abi']}\n" in (REPO_ROOT / "c_api" / "puretd.h").read_text(encoding="utf-8")


def test_about_facts_of_a_checkout_with_changes_and_of_a_bare_folder(tmp_path: Path, monkeypatch):
    clear_caches()
    empty = inspect_system(tmp_path)["about"]
    assert not any(empty[k] for k in ("version", "commit", "commit_date", "modified", "copyright", "license", "torch", "python"))

    def git(*args: str) -> None:
        identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com", "-c", "commit.gpgsign=false"]
        subprocess.run(["git", *identity, *args], cwd=tmp_path, check=True, capture_output=True)

    (tmp_path / "LICENSE").write_text("MIT License\n\nCopyright (c) 2026 Someone\n", encoding="utf-8")
    git("init")
    git("add", "LICENSE")
    git("commit", "-m", "first")
    clean = inspect_system(tmp_path, force=True)["about"]
    assert (clean["copyright"], clean["license"], clean["modified"]) == ("(c) 2026 Someone", "MIT License", False)
    (tmp_path / "LICENSE").write_text("changed", encoding="utf-8")
    assert inspect_system(tmp_path, force=True)["about"]["modified"] is True

    # A git status that fails or times out must not read as "no changes".
    quick_cmd = registry._quick_cmd
    monkeypatch.setattr(registry, "_quick_cmd", lambda cmd, cwd: None if "status" in cmd else quick_cmd(cmd, cwd))
    assert inspect_system(tmp_path, force=True)["about"]["modified"] is None


def test_models_inventory_benchmarks_and_speed(live_server):
    base, _ = live_server
    # Warm call first (primes MD5 cache), then verify fast response < 200 ms
    code, data = _http_json(f"{base}/api/models")
    assert code == 200
    assert data["summary"]["total"] >= 20
    assert data["summary"]["production"] >= 7

    t0 = time.perf_counter()
    code2, data2 = _http_json(f"{base}/api/models")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert code2 == 200
    assert elapsed_ms < 200.0, f"/api/models took {elapsed_ms:.1f} ms (> 200 ms budget)"

    by_path = {m["path"]: m for m in data2["models"]}
    cf4 = by_path["best_models/cubeful_money_512_512_256_256.pt"]
    cf5 = by_path["best_models/experimental/cubeful_money_768_768_256_256_256.pt"]
    p54 = by_path["best_models/cubeless_prob5_512_512_256_256.pt"]
    p55 = by_path["best_models/experimental/cubeless_prob5_768_768_256_256_256.pt"]

    assert cf4["md5"] == "4e25e4f7"
    assert cf4["params"] == 562_945
    assert cf4["benchmarks"]["vs_gnubg0_meq"] == pytest.approx(94.1, abs=0.2)
    assert cf4["benchmarks"]["xg_pr_0ply"] == pytest.approx(0.72, abs=0.05)

    assert cf5["md5"] == "16039ea7"
    assert cf5["params"] == 1_073_665
    assert cf5["benchmarks"]["vs_gnubg0_meq"] == pytest.approx(106.75, abs=0.1)
    assert cf5["benchmarks"]["is_pareto"] is True

    assert p54["md5"] == "88b03c1c"
    assert p54["benchmarks"]["vs_gnubg0_meq"] == pytest.approx(48.5, abs=0.2)
    assert p55["md5"] == "b8d4306c"
    assert p55["benchmarks"]["vs_gnubg0_meq"] == pytest.approx(55.6, abs=0.1)


def test_models_diff_and_lineage(live_server):
    base, _ = live_server
    q = urllib.parse.urlencode({
        "a": "best_models/experimental/cubeful_money_768_768_256_256_256.pt",
        "b": "best_models/cubeful_money_512_512_256_256.pt",
    })
    code, diff = _http_json(f"{base}/api/models/diff?{q}")
    assert code == 200
    assert diff["delta"]["params"] == 1_073_665 - 562_945
    assert diff["delta"]["vs_gnubg0_meq"] > 10.0
    assert "variance.py" in diff["suggested_h2h"]["tier1_cmd"]

    code404, _ = _http_json(f"{base}/api/models/diff?a=nope.pt&b=nope2.pt")
    assert code404 == 404

    code_lin, lin = _http_json(f"{base}/api/lineage")
    assert code_lin == 200
    assert len(lin["nodes"]) >= 20
    assert len(lin["edges"]) >= 10


def test_pipeline_both_tracks_and_stages(live_server):
    base, _ = live_server
    code, pipe = _http_json(f"{base}/api/pipeline")
    assert code == 200
    assert set(pipe["tracks"].keys()) == {"cubeful-money", "cubeless_prob5"}
    for track_id in ("cubeful-money", "cubeless_prob5"):
        stages = pipe["tracks"][track_id]["stages"]
        assert [s["id"] for s in stages] == EXPECTED_PIPELINE_STAGES
        for s in stages:
            assert s["status"] in ("not_started", "running", "completed", "gated")
            assert s["command"]
            assert s["composer_preset"]["tool"] in ALLOWED_TOOLS
            assert len(s["gate_criteria"]) >= 1


def test_advisor_endpoint_real_repo_opportunities(live_server):
    base, _ = live_server
    code, adv = _http_json(f"{base}/api/advisor?track=cubeful-money")
    assert code == 200
    ids = {i["id"] for i in adv["items"]}
    assert "untapped_5l_to_4l_distill" in ids
    assert "cube_plies_blindspot" in ids
    assert "l2_headroom" in ids
    assert len(adv["guardrails"]) >= 3


def test_power_calculator_endpoint(live_server):
    base, _ = live_server
    import shlex

    endpoint = f"{base}/api/power"
    assert _http_json(endpoint, "POST", {"side1": "elsewhere/model.pt"})[0] == 400
    model = "working_models/round 1.pt"
    _, comparison = _http_json(endpoint, "POST", {"side1": model})
    assert model in shlex.split(comparison["command_neon"])

    # Given pairs -> CI and MDE
    code, p1 = _http_json(f"{base}/api/power", method="POST", body={"matchup": "cubeful_0p", "pairs": 5000})
    assert code == 200
    assert p1["games"] == 10_000
    assert p1["sigma_pair_meq"] == 145.0
    assert p1["ci_half_width_meq"] == pytest.approx(1.96 * 145.0 / math.sqrt(5000), abs=0.05)
    assert p1["mde_80_meq"] > p1["ci_half_width_meq"]
    assert p1["est_minutes_m4_neon"] > 0 and p1["est_minutes_m4_rust"] > p1["est_minutes_m4_neon"]
    assert "--backend neon" in p1["command_neon"]
    assert "--backend rust" in p1["command_rust"]

    # Given target_ci_meq -> computes exact required pairs
    code, p2 = _http_json(f"{base}/api/power", method="POST", body={"matchup": "prob5_0p", "target_ci_meq": 1.0})
    assert code == 200
    assert p2["ci_half_width_meq"] <= 1.0
    assert p2["pairs"] >= 13_800


def test_estimate_endpoint_l2_and_safety_linter(live_server):
    base, _ = live_server
    # 1. 5L-Wide fits cleanly in 16 MB L2 with adaptive CHUNK_ROWS=72 and auto-sets BG_COLLECT_CHUNK_EPS=4 on 1-ply
    code, est = _http_json(
        f"{base}/api/estimate",
        method="POST",
        body={
            "tool": "train_batch",
            "game_mode": "cubeful-money",
            "hidden": [768, 768, 512, 256, 256],
            "base_ckpt": "best_models/experimental/cubeful_money_768_768_256_256_256.pt",
            "expand": True,
            "oneply": True,
            "episodes": 10_000_000,
            "device": "mlx",
            "workers": 14,
            "grad_clip": 1.0,
        },
    )
    assert code == 200 and est["ok"] is True
    assert est["chunk_rows"] == 72
    assert est["l2_mb_10t"] < 12.0
    assert est["l2_verdict"] == "green"
    assert est["env"].get("BG_COLLECT_CHUNK_EPS") == "4"
    assert est["est_ep_per_sec"] > 0 and est["wall_clock_hours"] > 0

    # 2. Traps: --boltzmann-temp, non-multiple-of-32 width, and >16 MB L2 spill
    code, trap = _http_json(
        f"{base}/api/estimate",
        method="POST",
        body={
            "tool": "train_batch",
            "game_mode": "cubeful-money",
            "hidden": [1024, 1024, 512, 300, 256],
            "boltzmann_temp": 0.1,
            "oneply_acting": True,
            "grad_clip": 0.0,
            "device": "cpu",
        },
    )
    assert code == 200
    w_codes = {w["code"] for w in trap["warnings"]}
    assert "boltzmann_temp_trap" in w_codes
    assert "oneply_acting_trap" in w_codes
    assert "non_multiple_of_32" in w_codes
    assert "l2_spill" in w_codes
    assert "no_grad_clip" in w_codes
    assert "cpu_training_slow" in w_codes
    assert trap["l2_verdict"] == "red"

    # 3. Passing 200-input cubeful checkpoint to train_prob5 returns error
    code, bad_p5 = _http_json(
        f"{base}/api/estimate",
        method="POST",
        body={
            "tool": "train_prob5",
            "base_ckpt": "best_models/cubeful_money_512_512_256_256.pt",
        },
    )
    assert code == 200 and bad_p5["ok"] is False
    assert any(e["code"] == "prob5_input_mismatch" for e in bad_p5["errors"])


def test_job_start_allowlist_and_path_traversal_rejection(live_server):
    base, _ = live_server
    # Disallowed arbitrary command
    code, res = _http_json(f"{base}/api/jobs/start", method="POST", body={"tool": "bash"})
    assert code == 400 and res["ok"] is False

    code, res = _http_json(f"{base}/api/jobs/start", method="POST", body={"tool": "rm -rf /"})
    assert code == 400 and res["ok"] is False

    # Path traversal rejected
    code, res = _http_json(
        f"{base}/api/jobs/start",
        method="POST",
        body={"tool": "export_bgnv", "base_ckpt": "../../etc/passwd"},
    )
    assert code == 400 and res["ok"] is False

    # Stopping nonexistent job returns 404
    code, res = _http_json(f"{base}/api/jobs/nonexistent_run/stop", method="POST", body={})
    assert code == 404 and res["ok"] is False


def test_sse_events_hello_and_broadcast(live_server):
    base, srv = live_server
    received: list[str] = []

    req = urllib.request.Request(f"{base}/api/events", headers={"Authorization": _AUTH[base]})
    with urllib.request.urlopen(req, timeout=5) as resp:
        for _ in range(10):
            line = resp.readline().decode("utf-8")
            if not line:
                break
            received.append(line.strip())
            # The hello event proves the subscriber is attached before publishing.
            if line.startswith("event: hello"):
                srv.broadcaster.publish("metric", {"run_id": "test_ping", "data": {"event": "round", "round": 1}})
            if "test_ping" in line:
                break

    joined = "\n".join(received)
    assert "event: hello" in joined
    assert "event: metric" in joined
    assert "test_ping" in joined


# ---------------------------------------------------------------------------
# 2. Isolated Temp-Repo Tests (Mock JSONL Runs, Advisor Anomalies, Job Launch)
# ---------------------------------------------------------------------------


def test_jsonl_run_parsing_and_log_discovery(tmp_path: Path):
    run_dir = tmp_path / "runs" / "20261206_cf_test"
    run_dir.mkdir(parents=True)
    events = [
        {
            "ts": "2026-12-06T12:00:00Z",
            "run_id": "20261206_cf_test",
            "tool": "train_batch",
            "event": "run_start",
            "game_mode": "cubeful-money",
            "hidden_sizes": [512, 512, 256, 256],
            "total_episodes": 100000,
            "total_rounds": 10,
            "oneply": False,
            "device": "mlx",
            "collector_backend": "neon",
            "stage_id": "phase0_polish_4l",
        },
        {
            "ts": "2026-12-06T12:00:05Z",
            "run_id": "20261206_cf_test",
            "tool": "train_batch",
            "event": "round",
            "round": 1,
            "total_rounds": 10,
            "episodes": 10000,
            "total_episodes": 100000,
            "pool_size": 520000,
            "loss": 0.0082,
            "lr": 1e-5,
            "collect_s": 1.2,
            "train_s": 0.8,
            "ep_per_sec": 4200.0,
            "discarded_overlong": 2,
            "collector_backend": "neon",
            "elapsed_s": 5.0,
            "eta_s": 45.0,
        },
        {
            "ts": "2026-12-06T12:00:10Z",
            "run_id": "20261206_cf_test",
            "tool": "train_batch",
            "event": "checkpoint",
            "path": "working_models/test_ep10000.pt",
            "episodes": 10000,
            "round": 1,
        },
        {
            "ts": "2026-12-06T12:00:15Z",
            "run_id": "20261206_cf_test",
            "tool": "variance",
            "event": "eval",
            "mean_meq": 2.1,
            "ci_lo": -1.5,
            "ci_hi": 5.7,
            "pair_z": 0.4,
            "games_over_128": 0,
            "pairs": 5000,
            "games": 10000,
            "side1": "working_models/test_ep10000.pt",
            "side2": "best_models/cubeful_money_512_512_256_256.pt",
        },
        {
            "ts": "2026-12-06T12:00:20Z",
            "run_id": "20261206_cf_test",
            "tool": "train_batch",
            "event": "run_end",
            "status": "completed",
            "elapsed_s": 20.0,
            "final_checkpoint": "working_models/test_final.pt",
        },
    ]
    metrics_p = run_dir / "metrics.jsonl"
    metrics_p.write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    (run_dir / "stdout.log").write_text("round 1 ok\nfinished\n", encoding="utf-8")

    # Plain text logs in runs/ and logs/
    (tmp_path / "runs" / "legacy.log").write_text("legacy line\n", encoding="utf-8")
    (tmp_path / "logs").mkdir()
    (tmp_path / "logs" / "bench.txt").write_text("bench output\n", encoding="utf-8")

    parsed = parse_metrics_jsonl(metrics_p, "20261206_cf_test", log_path=run_dir / "stdout.log")
    assert parsed["run"]["status"] == "completed"
    assert parsed["run"]["progress_pct"] == 100.0
    assert parsed["run"]["collect_pct"] == 60.0
    assert parsed["run"]["avg_game_len"] == 52.0
    assert len(parsed["series"]) == 1
    assert len(parsed["checkpoints"]) == 1
    assert len(parsed["evals"]) == 1
    assert parsed["run"]["latest_eval"]["mean_meq"] == 2.1

    scanned = scan_runs(tmp_path)
    rids = {r["run_id"] for r in scanned["runs"]}
    assert "20261206_cf_test" in rids
    assert "log_legacy" in rids
    assert "logs_bench" in rids


def test_advisor_anomaly_and_strategy_rules(tmp_path: Path):
    # Create periodic checkpoints to trigger SWA eligibility
    wm = tmp_path / "working_models"
    wm.mkdir()
    for ep in (2000000, 4000000, 6000000):
        (wm / f"gm_cf_4l_polish_ep{ep}.pt").write_bytes(b"stub")

    # 1. NaN + Python collector fallback + 0-ply loss floor + underpowered eval
    run_detail = {
        "run": {
            "run_id": "bad_run",
            "tool": "train_batch",
            "status": "running",
            "oneply": False,
            "lr": 1e-4,
            "collector_backend": "python",
            "ep_per_sec": 120.0,
            "collect_s": 19.0,
            "train_s": 0.5,
            "collect_pct": 97.4,
            "discarded_overlong": 45,
            "arch_label": "4L [512,512,256,256]",
            "base_ckpt": "best_models/cubeful_money_512_512_256_256.pt",
        },
        "series": [
            {"round": i, "loss": 0.0040, "loss_raw_missing": False}
            for i in range(1, 7)
        ] + [{"round": 7, "loss": None, "loss_raw_missing": True}],
        "checkpoints": [{"path": "working_models/gm_cf_4l_polish_ep6000000.pt", "episodes": 6000000, "round": 6}],
        "evals": [{"mean_meq": 2.0, "ci_lo": -2.0, "ci_hi": 6.0, "pairs": 5000, "games": 10000}],
    }
    adv = build_advisor(
        tmp_path,
        models=[],
        runs_data={"active_job": run_detail["run"], "runs": [run_detail["run"]], "evals": run_detail["evals"]},
        run_detail=run_detail,
        system_info={"checks": {"label_bank_bin": {"ok": True}}},
        track="cubeful-money",
    )
    by_id = {i["id"]: i for i in adv["items"]}
    assert by_id["nan_loss_spike"]["severity"] == "critical"
    assert by_id["python_collector_fallback"]["severity"] == "critical"
    assert by_id["zero_ply_loss_floor"]["severity"] == "warning"
    assert by_id["bottleneck_ratio"]["severity"] == "warning"
    assert by_id["overlong_discards"]["severity"] == "warning"
    assert by_id["swa_eligible"]["severity"] == "opportunity"
    assert by_id["h2h_power_check"]["severity"] == "warning"
    assert by_id["h2h_power_check"]["power_action"]["pairs"] > 5000

    # 2. E-core chunk straggler on 5L 1-ply
    run_5l = {
        "run": {
            "run_id": "run_5l_1ply",
            "tool": "train_batch",
            "status": "running",
            "oneply": True,
            "collector_backend": "neon",
            "arch_label": "5L [768,768,512,256,256]",
            "command": ".venv/bin/python train_batch.py --oneply",
            "ep_per_sec": 78.0,
        },
        "series": [{"round": 1, "loss": 0.012, "loss_raw_missing": False}],
        "checkpoints": [],
        "evals": [],
    }
    adv2 = build_advisor(tmp_path, [], {"active_job": run_5l["run"], "runs": [run_5l["run"]], "evals": []}, run_detail=run_5l)
    assert any(i["id"] == "ecore_chunk_straggler" for i in adv2["items"])


def test_real_safe_job_execution_in_isolated_repo(tmp_path: Path, monkeypatch):
    """Run an actual allowlisted `export_bgnv` job via HTTP POST in an isolated temp repo."""
    # Lightweight jobs remain available even if reservation status is unreadable.
    monkeypatch.setattr(suite_queue, "DATABASE", tmp_path / "broken.sqlite3")
    suite_queue.DATABASE.write_bytes(b"not a database" * 100)
    # Copy minimal needed files: tools/export_bgnv_stdlib.py + one small .pt checkpoint
    (tmp_path / "tools").mkdir()
    shutil.copy2(REPO_ROOT / "tools" / "export_bgnv_stdlib.py", tmp_path / "tools" / "export_bgnv_stdlib.py")
    (tmp_path / "best_models").mkdir()
    src_pt = REPO_ROOT / "best_models" / "experimental" / "small_models" / "cubeful_money_512.pt"
    shutil.copy2(src_pt, tmp_path / "best_models" / "cubeful_money_512.pt")
    (tmp_path / "local-exports").mkdir()

    srv = create_server(host="127.0.0.1", port=0, repo_root=tmp_path, quiet=True)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    try:
        base = _base_url(srv)
        code, res = _http_json(
            f"{base}/api/jobs/start",
            method="POST",
            body={
                "tool": "export_bgnv",
                "base_ckpt": "best_models/cubeful_money_512.pt",
                "save_path": "local-exports/test_out.bin",
                "caffeinate": False,
            },
        )
        assert code == 201 and res["ok"] is True
        run_id = res["run_id"]

        # Wait for fast export to finish
        deadline = time.time() + 10.0
        final_status = "running"
        while time.time() < deadline:
            c2, detail = _http_json(f"{base}/api/runs/{run_id}")
            assert c2 == 200
            final_status = detail["run"]["status"]
            if final_status in ("completed", "failed", "stopped"):
                break
            time.sleep(0.1)

        assert final_status == "completed"
        assert (tmp_path / "local-exports" / "test_out.bin").is_file()

        c3, log_res = _http_json(f"{base}/api/runs/{run_id}/log?tail=50")
        assert c3 == 200
        assert log_res["run_id"] == run_id
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3)


def test_l2_footprint_adaptive_chunk_math():
    l2_4l = compute_l2_footprint(200, [512, 512, 256, 256], 1)
    l2_5lw = compute_l2_footprint(200, [768, 768, 512, 256, 256], 1)
    l2_1024 = compute_l2_footprint(200, [1024, 1024, 512, 256, 256], 1)
    assert l2_4l["chunk_rows"] == 144 and l2_4l["l2_verdict"] == "green"
    assert l2_5lw["chunk_rows"] == 72 and 9.5 <= l2_5lw["l2_mb_10t"] <= 12.0 and l2_5lw["l2_verdict"] == "green"
    assert l2_1024["chunk_rows"] == 72 and l2_1024["l2_mb_10t"] > 16.0 and l2_1024["l2_verdict"] == "red"


def test_static_frontend_assets_served(live_server):
    base, _ = live_server
    for path, expected_ctype in [
        ("/", "text/html"),
        ("/styles.css", "text/css"),
        ("/charts.js", "application/javascript"),
        ("/app.js", "application/javascript"),
    ]:
        with urllib.request.urlopen(f"{base}{path}", timeout=5) as resp:
            assert resp.status == 200
            assert expected_ctype in resp.headers.get("Content-Type", "")
            assert len(resp.read()) > 100


def test_static_frontend_script_matches_page():
    """Every element id the script looks up exists in the page or in markup the script writes."""
    static = REPO_ROOT / "tools" / "dashboard" / "static"
    page = (static / "index.html").read_text(encoding="utf-8")
    script = (static / "app.js").read_text(encoding="utf-8")
    defined = set(re.findall(r'\bid="([\w-]+)"', page + script))
    looked_up = set(re.findall(r'\$\("([\w-]+)"\)', script))
    # Form fields (`f-<field>`) and run charts (`chart-<name>`) get their ids from templates.
    missing = {i for i in looked_up - defined if not i.startswith(("f-", "chart-"))}
    assert not missing
    actions = set(re.findall(r'data-action="([\w-]+)"', page + script))
    handlers = script[script.index("const ACTIONS = {"):]
    assert not {a for a in actions if not re.search(rf'^    "?{a}"?: ', handlers, re.M)}


def test_estimate_checks_inputs_only_on_request(live_server):
    base, _ = live_server
    body = {"tool": "export_bgnv", "base_ckpt": "working_models/does_not_exist.pt"}
    body_distill = {"tool": "distill", "base_ckpt": "working_models/does_not_exist.pt", "bank_path": "working_models/no.npz"}
    for payload in (body, body_distill):
        _, soft = _http_json(f"{base}/api/estimate", method="POST", body=payload)
        _, strict = _http_json(f"{base}/api/estimate", method="POST", body={**payload, "check_inputs": True})
        assert not [e for e in soft["errors"] if e["code"] == "missing_input"]
        assert [e for e in strict["errors"] if e["code"] == "missing_input"]


def test_elapsed_time_stops_when_a_run_without_metrics_ends(tmp_path: Path):
    info = {
        "tool": "train_batch",
        "status": "failed",
        "active": False,
        "started_at": "2026-12-07T20:29:03+00:00",
        "started_epoch": 1796675343.0,
        "ended_at": "2026-12-07T20:29:08+00:00",
    }
    metrics = tmp_path / "runs" / "crashed" / "metrics.jsonl"
    metrics.parent.mkdir(parents=True)
    ended = parse_metrics_jsonl(metrics, "crashed", active_info=info)["run"]
    assert ended["elapsed_s"] == 5.0
    unknown = parse_metrics_jsonl(metrics, "crashed", active_info={**info, "ended_at": None})["run"]
    assert unknown["elapsed_s"] is None


# ---------------------------------------------------------------------------
# 3. Wave 2: Bulletproof Interruption, Graceful Pause & One-Click Resume Tests
# ---------------------------------------------------------------------------


def test_estimate_auto_resume_and_save_every_minutes(live_server):
    base, _ = live_server
    code, est = _http_json(
        f"{base}/api/estimate",
        method="POST",
        body={
            "tool": "train_batch",
            "game_mode": "cubeful-money",
            "base_ckpt": "best_models/cubeful_money_512_512_256_256.pt",
            "episodes": 1_000_000,
        },
    )
    assert code == 200 and est["ok"] is True
    assert est["auto_resume"] is True
    assert est["save_every_minutes"] == 15.0
    assert "--auto-resume" in est["argv"]
    assert "--save-every-minutes" in est["argv"]

    code2, est2 = _http_json(
        f"{base}/api/estimate",
        method="POST",
        body={
            "tool": "train_prob5",
            "base_ckpt": "best_models/cubeless_prob5_512_512_256_256.pt",
            "auto_resume": False,
            "save_every_minutes": 30,
        },
    )
    assert code2 == 200 and est2["ok"] is True
    assert est2["auto_resume"] is False
    assert "--auto-resume" not in est2["argv"]
    assert "--save-every-minutes" in est2["argv"] and "30" in est2["argv"]

    code3, est_lb = _http_json(
        f"{base}/api/estimate",
        method="POST",
        body={"tool": "label_bank", "auto_resume": True, "broad_positions": 1000, "hard_positions": 100},
    )
    assert code3 == 200
    assert "--resume" in est_lb["argv"]


def test_label_bank_builder_preserves_explicit_options(tmp_path: Path):
    estimate = estimate_job(tmp_path, {
        "tool": "label_bank", "game_mode": "cubeless-money",
        "base_ckpt": "local-exports/wide.bin", "bearoff": "none",
        "include_siblings": True, "sibling_top_k": 5, "seed": 0,
        "explore_prob": 0, "hard_positions": 0, "checkpoint_every": 0,
        "rollout_truncate": 0, "rollout_trials": 3,
    })
    assert estimate["ok"], estimate["errors"]
    argv = estimate["argv"]
    assert "--include-siblings" in argv
    for flag, value in {
        "--mode": "prob5", "--seed": "0", "--sibling-top-k": "5",
        "--explore-prob": "0", "--checkpoint-every": "0", "--bearoff": "none",
        "--hard-positions": "0", "--rollout-truncate": "0", "--rollout-trials": "3",
    }.items():
        assert argv[argv.index(flag) + 1] == value
    for bad in ({"seed": -1}, {"sibling_top_k": 0}, {"explore_prob": 1.1},
                {"bearoff": "../outside.bin"}):
        assert not estimate_job(tmp_path, {"tool": "label_bank", **bad})["ok"]


@pytest.mark.parametrize("suffix", [".partial.npz", ".partial.shards"])
def test_resume_external_label_bank_keeps_mining_recipe(tmp_path: Path, suffix, dashboard_reservation):
    import shlex

    # CLI run with only JSONL, including the pre-upgrade argv-only sibling options.
    run_dir = tmp_path / "runs" / "manual"
    run_dir.mkdir(parents=True)
    output = "working_models/round 1.npz"
    checkpoint = output + suffix
    (tmp_path / "working_models").mkdir()
    (tmp_path / checkpoint).write_bytes(b"checkpoint")
    (tmp_path / "local-exports").mkdir()
    (tmp_path / "local-exports/wide.bin").touch()
    flags = [
        "--model", "local-exports/wide.bin", "--mode", "prob5", "--bearoff", "none",
        "--seed", "18446744073709551615", "--include-siblings", "--sibling-top-k", "5",
        "--broad-positions", "500000", "--hard-positions", "0", "--explore-prob", "0.097654321",
        "--checkpoint-every", "10000", "--threads", "14", "--out", output,
    ]
    events = [
        {"tool": "label_bank", "event": "run_start", "mode": "prob5",
         "game_mode": "cubeless-prob5", "base_ckpt": "local-exports/wide.bin",
         "save_path": output, "argv": ["./label_bank", *flags, "--metrics-log", "old.jsonl"]},
        {"tool": "label_bank", "event": "checkpoint", "path": checkpoint,
         "resume_state_path": checkpoint},
    ]
    if suffix == ".partial.npz":
        events.append({"tool": "label_bank", "event": "run_end", "status": "interrupted"})
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    # A fresh metrics file without a run_end can belong to a live, unmanaged process.
    if suffix == ".partial.shards":
        import os
        assert not scan_runs(tmp_path)["runs"][0]["resumable"]
        os.utime(run_dir / "metrics.jsonl", (100, 100))
    run = scan_runs(tmp_path)["runs"][0]
    assert run["resumable"] and run["resume_kind"] == "partial_bank"
    assert run["resume_state_path"] == checkpoint
    assert run["track"] == "cubeless_prob5"

    # A real, harmless stand-in records what one-click resume actually launches.
    binary = tmp_path / "rust/target/release/examples/label_bank"
    binary.parent.mkdir(parents=True)
    binary.write_text('#!/bin/sh\nprintf "%s\\n" "$@" > resumed-args.txt\n')
    binary.chmod(0o755)
    manager = JobManager(tmp_path, EventBroadcaster())
    code, response = manager.resume_job("manual", {"caffeinate": False, "workers": 2, "reservation": dashboard_reservation})
    assert code == 201, response
    deadline = time.monotonic() + 10
    while manager.active_jobs() and time.monotonic() < deadline:
        time.sleep(0.02)
    launched = (tmp_path / "resumed-args.txt").read_text().splitlines()
    for argv, threads in [(shlex.split(run["resume_command"]), "14"), (launched, "2")]:
        assert argv.count("--resume") == 1
        assert "--include-siblings" in argv
        for flag in flags:
            if flag.startswith("--") and flag != "--include-siblings":
                expected = threads if flag == "--threads" else flags[flags.index(flag) + 1]
                assert argv[argv.index(flag) + 1] == expected
    assert "old.jsonl" not in launched
    assert (tmp_path / checkpoint).read_bytes() == b"checkpoint"


def test_label_bank_shard_from_checkpoint_event_without_save_path(tmp_path: Path):
    run_dir = tmp_path / "runs" / "crashed"
    run_dir.mkdir(parents=True)
    shard = "working_models/work.npz.partial.shards"
    (tmp_path / "working_models").mkdir()
    (tmp_path / shard).touch()
    events = [
        {"tool": "label_bank", "event": "run_start", "mode": "prob5"},
        {"event": "checkpoint", "kind": "shard", "path": shard},
        {"event": "run_end", "status": "failed"},
    ]
    (run_dir / "metrics.jsonl").write_text("".join(json.dumps(e) + "\n" for e in events))
    run = scan_runs(tmp_path)["runs"][0]
    assert run["resume_state_path"] == shard
    assert "--out working_models/work.npz" in run["resume_command"]


def test_label_bank_restarted_in_same_metrics_log_is_not_resumable(tmp_path: Path):
    log = tmp_path / "runs/manual/metrics.jsonl"
    log.parent.mkdir(parents=True)
    (tmp_path / "working_models").mkdir()
    (tmp_path / "working_models/bank.npz.partial.shards").touch()
    start = {"tool": "label_bank", "event": "run_start", "save_path": "working_models/bank.npz"}
    events = [start, {"event": "run_end", "status": "interrupted"}, start]
    log.write_text("".join(json.dumps(e) + "\n" for e in events))
    run = scan_runs(tmp_path)["runs"][0]
    assert run["status"] == "running"
    assert not run["resumable"]


def test_label_bank_saved_command_preserves_only_known_options(tmp_path: Path):
    import shlex

    log = tmp_path / "runs/old/metrics.jsonl"
    log.parent.mkdir(parents=True)
    (tmp_path / "working_models").mkdir()
    (tmp_path / "working_models/bank.npz.partial.shards").touch()
    start = {"tool": "label_bank", "event": "run_start", "save_path": "working_models/bank.npz"}
    log.write_text(json.dumps(start) + "\n")
    old = {
        "status": "failed", "tool": "label_bank",
        "original_payload": {"base_ckpt": "old.bin", "seed": 1, "include_siblings": False},
        "command": ("some-old-labeler --model 'my teacher.bin' --mode prob5 --seed 44 "
                    "--include-siblings --sibling-top-k 4 --hard-positions 0 "
                    "--out working_models/bank.npz --metrics-log old.jsonl --resume"),
    }
    run = scan_runs(tmp_path, {"old": old})["runs"][0]
    argv = shlex.split(run["resume_command"])
    assert argv.count("--resume") == 1
    assert argv[argv.index("--model") + 1] == "my teacher.bin"
    assert "--include-siblings" in argv and "--sibling-top-k" in argv
    assert argv[argv.index("--seed") + 1] == "44"
    assert "some-old-labeler" not in argv and "old.jsonl" not in argv


def test_label_bank_cli_defaults_override_stale_dashboard_payload(tmp_path: Path):
    log = tmp_path / "runs/manual/metrics.jsonl"
    log.parent.mkdir(parents=True)
    (tmp_path / "working_models").mkdir()
    (tmp_path / "working_models/bank.npz.partial.shards").touch()
    start = {
        "tool": "label_bank", "event": "run_start", "save_path": "working_models/bank.npz",
        "bearoff": None, "mode": "prob5",
        "argv": ["label_bank", "--model", "wide.bin", "--mode", "prob5", "--out", "working_models/bank.npz"],
    }
    log.write_text(json.dumps(start) + "\n")
    job = {
        "tool": "label_bank", "status": "stopped",
        "original_payload": {"broad_positions": 99, "include_siblings": True, "seed": 123},
    }
    run = scan_runs(tmp_path, {"manual": job})["runs"][0]
    saved = run["label_bank_settings"]
    assert saved["bearoff"] == "none"
    assert not saved["include_siblings"]
    assert saved["broad_positions"] == 1000 and saved["hard_positions"] == 200
    assert saved.get("seed", 20261206) == 20261206


def test_resume_detection_all_three_kinds_and_advisor_card(tmp_path: Path):
    wm = tmp_path / "working_models"
    wm.mkdir()

    # 1. Exact state (.resume.pt) for interrupted train_batch run
    (wm / "cf_run.pt.resume.pt").write_bytes(b"resume-sidecar")
    r1 = tmp_path / "runs" / "20261206_cf_interrupted"
    r1.mkdir(parents=True)
    (r1 / "metrics.jsonl").write_text(
        "\n".join(json.dumps(e) for e in [
            {"ts": "2026-12-06T12:00:00Z", "run_id": "20261206_cf_interrupted", "tool": "train_batch", "event": "run_start", "total_episodes": 10_000_000, "save_path": "working_models/cf_run.pt"},
            {"ts": "2026-12-06T12:15:00Z", "run_id": "20261206_cf_interrupted", "tool": "train_batch", "event": "round", "round": 10, "episodes": 4_200_000, "total_episodes": 10_000_000, "loss": 0.008},
            {"ts": "2026-12-06T12:15:01Z", "run_id": "20261206_cf_interrupted", "tool": "train_batch", "event": "run_end", "status": "interrupted", "episodes_done": 4_200_000, "resume_state_path": "working_models/cf_run.pt.resume.pt"},
        ]) + "\n",
        encoding="utf-8",
    )

    # 2. Partial bank (.partial.npz) for label_bank
    (wm / "exit_r1.npz.partial.npz").write_bytes(b"partial-npz")
    r2 = tmp_path / "runs" / "20261206_lb_interrupted"
    r2.mkdir(parents=True)
    (r2 / "metrics.jsonl").write_text(
        "\n".join(json.dumps(e) for e in [
            {"ts": "2026-12-06T11:00:00Z", "run_id": "20261206_lb_interrupted", "tool": "label_bank", "event": "run_start", "total_items": 100_000, "save_path": "working_models/exit_r1.npz"},
            {"ts": "2026-12-06T11:10:00Z", "run_id": "20261206_lb_interrupted", "tool": "label_bank", "event": "progress", "items": 25_000, "total_items": 100_000},
            {"ts": "2026-12-06T11:10:05Z", "run_id": "20261206_lb_interrupted", "tool": "label_bank", "event": "run_end", "status": "interrupted", "resume_state_path": "working_models/exit_r1.npz.partial.npz"},
        ]) + "\n",
        encoding="utf-8",
    )

    # 3. Fallback checkpoint_only (.pt without .resume.pt)
    (wm / "p5_fallback_ep2000000.pt").write_bytes(b"weights")
    r3 = tmp_path / "runs" / "20261206_p5_stopped"
    r3.mkdir(parents=True)
    (r3 / "metrics.jsonl").write_text(
        "\n".join(json.dumps(e) for e in [
            {"ts": "2026-12-06T10:00:00Z", "run_id": "20261206_p5_stopped", "tool": "train_prob5", "event": "run_start", "total_episodes": 8_000_000, "save_path": "working_models/p5_fallback.pt"},
            {"ts": "2026-12-06T10:05:00Z", "run_id": "20261206_p5_stopped", "tool": "train_prob5", "event": "checkpoint", "path": "working_models/p5_fallback_ep2000000.pt", "episodes": 2_000_000, "round": 5},
            {"ts": "2026-12-06T10:06:00Z", "run_id": "20261206_p5_stopped", "tool": "train_prob5", "event": "run_end", "status": "stopped", "episodes_done": 2_000_000},
        ]) + "\n",
        encoding="utf-8",
    )

    scanned = scan_runs(tmp_path)
    by_id = {r["run_id"]: r for r in scanned["runs"]}

    run1 = by_id["20261206_cf_interrupted"]
    assert run1["status"] == "interrupted"
    assert run1["resumable"] is True
    assert run1["resume_kind"] == "exact_state"
    assert run1["resume_state_path"] == "working_models/cf_run.pt.resume.pt"
    assert "Adam + LR preserved" in run1["resume_note"]
    assert run1["episodes_done"] == 4_200_000
    assert run1["episodes_remaining"] == 5_800_000
    assert "--resume-state working_models/cf_run.pt.resume.pt" in run1["resume_command"]

    run2 = by_id["20261206_lb_interrupted"]
    assert run2["resumable"] is True
    assert run2["resume_kind"] == "partial_bank"
    assert "--resume" in run2["resume_command"]

    run3 = by_id["20261206_p5_stopped"]
    assert run3["resumable"] is True
    assert run3["resume_kind"] == "checkpoint_only"
    assert "--resume working_models/p5_fallback_ep2000000.pt" in run3["resume_command"]

    # Advisor surfaces high-priority resumable card with resume_action
    adv = build_advisor(tmp_path, [], scanned)
    assert adv["items"][0]["id"] == "resumable_run_available"
    assert adv["items"][0]["resume_action"]["run_id"] == "20261206_cf_interrupted"
    assert adv["items"][0]["resume_action"]["resume_kind"] == "exact_state"


def test_graceful_pause_and_one_click_resume_live(tmp_path: Path, dashboard_reservation):
    """End-to-end test of POST /api/jobs/<id>/stop (SIGTERM graceful save) and POST /api/jobs/<id>/resume."""
    # Create a tiny stand-in train_batch.py that traps SIGTERM, writes .resume.pt + interrupted run_end,
    # and on --resume-state completes cleanly!
    stub_trainer = """
import json, os, pathlib, signal, sys, time

argv = sys.argv[1:]
metrics_path = pathlib.Path(os.environ["BG_METRICS_LOG"])
save_path = "working_models/live_pause.pt"
if "--save" in argv:
    save_path = argv[argv.index("--save") + 1]
resumed = "--resume-state" in argv

def emit(ev):
    with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ev) + "\\n")

emit({"ts": "2026-12-06T12:00:00Z", "tool": "train_batch", "event": "run_start", "total_episodes": 1000, "save_path": save_path})

if resumed:
    emit({"ts": "2026-12-06T12:00:01Z", "tool": "train_batch", "event": "round", "round": 2, "episodes": 1000, "total_episodes": 1000, "loss": 0.01})
    pathlib.Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(save_path).write_bytes(b"final-pt")
    sidecar = pathlib.Path(save_path + ".resume.pt")
    if sidecar.exists():
        sidecar.unlink()
    emit({"ts": "2026-12-06T12:00:02Z", "tool": "train_batch", "event": "run_end", "status": "completed", "episodes_done": 1000, "final_checkpoint": save_path})
    sys.exit(0)

stop_flag = False
def on_term(_s, _f):
    global stop_flag
    stop_flag = True

signal.signal(signal.SIGTERM, on_term)
emit({"ts": "2026-12-06T12:00:01Z", "tool": "train_batch", "event": "round", "round": 1, "episodes": 400, "total_episodes": 1000, "loss": 0.02})
print("READY", flush=True)
for _ in range(200):
    if stop_flag:
        sidecar = pathlib.Path(save_path + ".resume.pt")
        sidecar.parent.mkdir(parents=True, exist_ok=True)
        sidecar.write_bytes(b"saved-adam-state")
        emit({"ts": "2026-12-06T12:00:02Z", "tool": "train_batch", "event": "run_end", "status": "interrupted", "episodes_done": 400, "resume_state_path": save_path + ".resume.pt"})
        sys.exit(0)
    time.sleep(0.05)
"""
    (tmp_path / "train_batch.py").write_text(stub_trainer, encoding="utf-8")
    (tmp_path / "working_models").mkdir()

    srv = create_server(host="127.0.0.1", port=0, repo_root=tmp_path, quiet=True)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    try:
        base = _base_url(srv)
        # 1. Start job
        code, start_res = _http_json(
            f"{base}/api/jobs/start",
            method="POST",
            body={
                "reservation": dashboard_reservation,
                "tool": "train_batch",
                "hidden": [512, 512, 256, 256],
                "episodes": 1000,
                "save_path": "working_models/live_pause.pt",
                "caffeinate": False,
            },
        )
        assert code == 201 and start_res["ok"] is True
        run1_id = start_res["run_id"]

        # Wait until stub prints READY
        deadline = time.time() + 5.0
        while time.time() < deadline:
            _, lg = _http_json(f"{base}/api/runs/{run1_id}/log")
            if any("READY" in ln for ln in lg.get("lines", [])):
                break
            time.sleep(0.05)

        record = lifecycle.read_record(tmp_path, run1_id)
        assert record["pid"] == record["pgid"] == start_res["pid"]
        assert record["process_started"] and record["execution_id"]
        observer = JobManager(tmp_path, EventBroadcaster())
        assert observer.active_job()["status"] == "detached"
        observer.shutdown()

        # 2. Graceful Save & Pause via POST /api/jobs/<id>/stop
        code_stop, stop_res = _http_json(f"{base}/api/jobs/{run1_id}/stop", method="POST", body={})
        assert code_stop == 200 and stop_res["ok"] is True
        assert stop_res["status"] == "stopping"
        assert stop_res["forced"] is False
        assert stop_res["timeout_s"] == 20.0

        # Wait for clean interrupted state
        deadline = time.time() + 5.0
        run1_detail = None
        while time.time() < deadline:
            _, run1_detail = _http_json(f"{base}/api/runs/{run1_id}")
            if not run1_detail["run"]["active"]:
                break
            time.sleep(0.05)

        assert run1_detail is not None
        assert run1_detail["run"]["status"] == "interrupted"
        assert run1_detail["run"]["resumable"] is True
        assert run1_detail["run"]["resume_kind"] == "exact_state"
        assert run1_detail["run"]["episodes_done"] == 400
        assert run1_detail["run"]["episodes_remaining"] == 600

        # 3. One-click seamless Resume via POST /api/jobs/<id>/resume
        resume_url = f"{base}/api/jobs/{run1_id}/resume"
        assert _http_json(resume_url, "POST", {"caffeinate": False})[0] == 409
        code_res, res_out = _http_json(resume_url, "POST", {
            "caffeinate": False, "reservation": dashboard_reservation,
        })
        assert code_res == 201 and res_out["ok"] is True
        assert res_out["resumed_from"] == run1_id
        assert res_out["resume_kind"] == "exact_state"
        assert "--resume-state" in res_out["argv"]
        run2_id = res_out["run_id"]
        assert lifecycle.read_record(tmp_path, run1_id)["resumed_as"] == run2_id
        assert lifecycle.read_record(tmp_path, run2_id)["execution_id"] != record["execution_id"]
        observer._refresh_recovery(force=True)
        assert observer.snapshot()[run1_id]["status"] == "interrupted"

        # Wait for resumed job to finish cleanly
        deadline = time.time() + 5.0
        run2_detail = None
        while time.time() < deadline:
            _, run2_detail = _http_json(f"{base}/api/runs/{run2_id}")
            if run2_detail["run"]["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert run2_detail is not None
        assert run2_detail["run"]["status"] == "completed"
        assert run2_detail["run"]["resumed_from"] == run1_id
        assert (tmp_path / "working_models" / "live_pause.pt").is_file()

        # Non-resumable completed run returns 400 on resume; unknown returns 404
        c400, _ = _http_json(f"{base}/api/jobs/{run2_id}/resume", method="POST", body={})
        assert c400 == 400
        c404, _ = _http_json(f"{base}/api/jobs/does_not_exist/resume", method="POST", body={})
        assert c404 == 404
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3)


# ---------------------------------------------------------------------------
# 4. Track 4: Resource-Aware Concurrency, DAG Chaining, Post-Checkpoint Eval & I/O Hygiene
# ---------------------------------------------------------------------------


def test_resource_class_classification_and_backward_compat():
    assert {"train_batch", "train_prob5", "collect_positions", "label_bank", "variance"} <= CPU_HEAVY_TOOLS
    assert {"train_batch", "train_prob5", "distill"} <= GPU_HEAVY_TOOLS
    assert HEAVY_TOOLS == (CPU_HEAVY_TOOLS | GPU_HEAVY_TOOLS)

    # Disjoint GPU vs CPU classification
    assert _job_resource_classes("distill", ["python", "tools/distill.py", "--device", "mlx"]) == frozenset({"gpu"})
    assert _job_resource_classes("distill", ["python", "tools/distill.py", "--device=cpu"]) == frozenset({"cpu"})
    assert _job_resource_classes("label_bank", ["label_bank", "--threads", "14"]) == frozenset({"cpu"})
    assert _job_resource_classes("variance", ["python", "variance.py", "--backend", "neon"]) == frozenset({"cpu"})
    assert _job_resource_classes("collect_positions", ["python", "tools/collect_positions.py"]) == frozenset({"cpu"})
    assert _job_resource_classes("play_models", ["python", "play_models.py"]) == frozenset({"cpu"})

    # 0-ply MLX training claims cpu+gpu; 1-ply training (~96% CPU NEON) claims cpu only
    assert _job_resource_classes("train_batch", ["python", "train_batch.py", "--device", "mlx"]) == frozenset({"cpu", "gpu"})
    assert _job_resource_classes("train_batch", ["python", "train_batch.py", "--device", "mlx", "--plies", "0"]) == frozenset({"cpu", "gpu"})
    assert _job_resource_classes("train_batch", ["python", "train_batch.py", "--device", "mlx", "--oneply"]) == frozenset({"cpu"})
    assert _job_resource_classes("train_prob5", ["python", "train_prob5.py", "--device", "mlx", "--plies", "1"]) == frozenset({"cpu"})
    assert _job_resource_classes("train_batch", ["python", "train_batch.py", "--device", "cpu"]) == frozenset({"cpu"})

    # Lightweight utilities claim no locks
    assert _job_resource_classes("export_bgnv", ["python", "tools/export_bgnv_stdlib.py"]) == frozenset()
    assert _job_resource_classes("average_checkpoints", ["python", "tools/average_checkpoints.py"]) == frozenset()


def test_resource_aware_concurrent_gpu_and_cpu_jobs(tmp_path: Path, dashboard_reservation):
    """GPU-only `distill --device mlx` runs concurrently with CPU-bound `variance`/`label_bank`,
    while CPU+CPU and GPU+GPU still return HTTP 409 conflict."""
    (tmp_path / "tools").mkdir()
    (tmp_path / "experiments" / "head_to_head").mkdir(parents=True)
    (tmp_path / "working_models").mkdir()
    (tmp_path / "best_models").mkdir()

    # Stub scripts that sleep until terminated
    sleeper = "import time; print('STARTED', flush=True); time.sleep(30)\n"
    (tmp_path / "tools" / "distill.py").write_text(sleeper, encoding="utf-8")
    (tmp_path / "tools" / "collect_positions.py").write_text(sleeper, encoding="utf-8")
    (tmp_path / "experiments" / "head_to_head" / "variance.py").write_text(sleeper, encoding="utf-8")
    (tmp_path / "working_models" / "bank.npz").write_bytes(b"stub")
    (tmp_path / "best_models" / "m.pt").write_bytes(b"stub")

    jm = JobManager(tmp_path, EventBroadcaster())
    try:
        # 1. Start CPU-bound variance job
        st1, r1 = jm.start_job({
            "reservation": dashboard_reservation,
            "tool": "variance",
            "side1": "best_models/m.pt",
            "side2": "best_models/m.pt",
            "reference": "best_models/m.pt",
            "pairs": 100,
            "backend": "neon",
            "caffeinate": False,
            "run_id": "cpu_var_1",
        })
        assert st1 == 201 and r1["ok"] is True
        assert r1["resources"] == ["cpu"]

        # 2. Second CPU-bound job (`collect_positions`) must return 409 conflict on `cpu`
        st_cpu2, r_cpu2 = jm.start_job({
            "reservation": dashboard_reservation,
            "tool": "collect_positions",
            "base_ckpt": "best_models/m.pt",
            "games": 100,
            "caffeinate": False,
            "run_id": "cpu_collect_2",
        })
        assert st_cpu2 == 409 and r_cpu2["ok"] is False
        assert r_cpu2["active_run_id"] == "cpu_var_1"
        assert r_cpu2["conflicting_resources"] == ["cpu"]

        # 3. `distill --device cpu` also conflicts on `cpu`
        st_dcpu, r_dcpu = jm.start_job({
            "reservation": dashboard_reservation,
            "tool": "distill",
            "teacher_ckpt": "best_models/m.pt",
            "bank_path": "working_models/bank.npz",
            "device": "cpu",
            "caffeinate": False,
            "run_id": "distill_cpu",
        })
        assert st_dcpu == 409 and r_dcpu["conflicting_resources"] == ["cpu"]

        # 4. `distill --device mlx` claims `gpu` only -> ALLOWED concurrently with CPU `variance`!
        st_gpu, r_gpu = jm.start_job({
            "reservation": dashboard_reservation,
            "tool": "distill",
            "teacher_ckpt": "best_models/m.pt",
            "bank_path": "working_models/bank.npz",
            "device": "mlx",
            "caffeinate": False,
            "run_id": "gpu_distill_1",
        })
        assert st_gpu == 201 and r_gpu["ok"] is True
        assert r_gpu["resources"] == ["gpu"]
        assert len(jm.active_jobs()) == 2

        # 5. A second `distill --device mlx` conflicts on `gpu`!
        st_gpu2, r_gpu2 = jm.start_job({
            "reservation": dashboard_reservation,
            "tool": "distill",
            "teacher_ckpt": "best_models/m.pt",
            "bank_path": "working_models/bank.npz",
            "device": "mlx",
            "caffeinate": False,
            "run_id": "gpu_distill_2",
        })
        assert st_gpu2 == 409 and r_gpu2["ok"] is False
        assert r_gpu2["active_run_id"] == "gpu_distill_1"
        assert r_gpu2["conflicting_resources"] == ["gpu"]
    finally:
        jm.shutdown()


def test_job_chaining_auto_launch_on_success_and_cancel_on_failure(tmp_path: Path, dashboard_reservation):
    """Queued child jobs auto-launch when parent exits 0 and auto-cancel (cascading) on parent failure."""
    (tmp_path / "tools").mkdir()
    (tmp_path / "working_models").mkdir()
    (tmp_path / "best_models").mkdir()
    (tmp_path / "best_models" / "seed.pt").write_bytes(b"seed")

    # Step 1 stub (collect_positions): writes --out file and exits 0 (or exits 2 if --seed 999)
    (tmp_path / "tools" / "collect_positions.py").write_text(
        """
import pathlib, sys, time
argv = sys.argv[1:]
seed = argv[argv.index("--seed") + 1] if "--seed" in argv else "1"
out_p = argv[argv.index("--out") + 1]
time.sleep(0.15)
if seed == "999":
    print("SIMULATED FAILURE", flush=True)
    sys.exit(2)
pathlib.Path(out_p).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(out_p).write_bytes(b"bank-data")
print("COLLECT DONE", flush=True)
""",
        encoding="utf-8",
    )
    # Step 2 stub (distill): verifies --rows exists, writes --out file, exits 0
    (tmp_path / "tools" / "distill.py").write_text(
        """
import pathlib, sys
argv = sys.argv[1:]
rows_p = argv[argv.index("--rows") + 1]
out_p = argv[argv.index("--out") + 1]
assert pathlib.Path(rows_p).is_file(), f"missing rows: {rows_p}"
pathlib.Path(out_p).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(out_p).write_bytes(b"distilled-pt")
print("DISTILL DONE", flush=True)
""",
        encoding="utf-8",
    )
    # Step 3 stub (export_bgnv): verifies input .pt exists, writes output .bin
    (tmp_path / "tools" / "export_bgnv_stdlib.py").write_text(
        """
import pathlib, sys
in_p, out_p = sys.argv[1], sys.argv[2]
assert pathlib.Path(in_p).is_file(), f"missing input: {in_p}"
pathlib.Path(out_p).parent.mkdir(parents=True, exist_ok=True)
pathlib.Path(out_p).write_bytes(b"bgnv-bin")
print("EXPORT DONE", flush=True)
""",
        encoding="utf-8",
    )

    jm = JobManager(tmp_path, EventBroadcaster())
    try:
        # --- Scenario A: 3-stage overnight chain succeeds end-to-end ---
        # Notice bank_ok.npz and dist_ok.pt do NOT exist yet when the chain is submitted!
        st, chain_res = jm.start_chain([
            {
                "tool": "collect_positions",
                "base_ckpt": "best_models/seed.pt",
                "save_path": "working_models/bank_ok.npz",
                "seed": 1,
                "games": 100,
                "caffeinate": False,
                "run_id": "ok_step1",
            },
            {
                "tool": "distill",
                "teacher_ckpt": "best_models/seed.pt",
                "bank_path": "working_models/bank_ok.npz",
                "save_path": "working_models/dist_ok.pt",
                "device": "mlx",
                "caffeinate": False,
                "run_id": "ok_step2",
            },
            {
                "tool": "export_bgnv",
                "base_ckpt": "working_models/dist_ok.pt",
                "save_path": "local-exports/dist_ok.bin",
                "caffeinate": False,
                "run_id": "ok_step3",
            },
        ], reservation=dashboard_reservation)
        assert st == 201 and chain_res["ok"] is True
        assert chain_res["run_ids"] == ["ok_step1", "ok_step2", "ok_step3"]
        assert chain_res["jobs"][1]["depends_on"] == ["ok_step1"]
        assert chain_res["jobs"][2]["depends_on"] == ["ok_step2"]

        deadline = time.time() + 10.0
        while time.time() < deadline:
            snap = jm.snapshot()
            if snap["ok_step3"]["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.05)

        snap = jm.snapshot()
        assert snap["ok_step1"]["status"] == "completed" and snap["ok_step1"]["exit_code"] == 0
        assert snap["ok_step2"]["status"] == "completed" and snap["ok_step2"]["exit_code"] == 0
        assert snap["ok_step3"]["status"] == "completed" and snap["ok_step3"]["exit_code"] == 0
        assert (tmp_path / "local-exports" / "dist_ok.bin").is_file()

        # --- Scenario B: Parent fails -> child & grandchild auto-cancel cleanly ---
        st_f, fail_res = jm.start_chain([
            {
                "tool": "collect_positions",
                "base_ckpt": "best_models/seed.pt",
                "save_path": "working_models/bank_fail.npz",
                "seed": 999,
                "games": 100,
                "caffeinate": False,
                "run_id": "fail_step1",
            },
            {
                "tool": "distill",
                "teacher_ckpt": "best_models/seed.pt",
                "bank_path": "working_models/bank_fail.npz",
                "save_path": "working_models/dist_fail.pt",
                "device": "mlx",
                "caffeinate": False,
                "run_id": "fail_step2",
            },
            {
                "tool": "export_bgnv",
                "base_ckpt": "working_models/dist_fail.pt",
                "save_path": "local-exports/dist_fail.bin",
                "caffeinate": False,
                "run_id": "fail_step3",
            },
        ], reservation=dashboard_reservation)
        assert st_f == 201 and fail_res["ok"] is True

        deadline = time.time() + 10.0
        while time.time() < deadline:
            snap = jm.snapshot()
            if snap["fail_step3"]["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.05)

        snap = jm.snapshot()
        assert snap["fail_step1"]["status"] == "failed" and snap["fail_step1"]["exit_code"] == 2
        assert snap["fail_step2"]["status"] == "cancelled"
        assert "fail_step1" in (snap["fail_step2"].get("cancel_reason") or "")
        assert snap["fail_step3"]["status"] == "cancelled"
        assert "fail_step2" in (snap["fail_step3"].get("cancel_reason") or "")
        assert not (tmp_path / "working_models" / "dist_fail.pt").exists()
    finally:
        jm.shutdown()


def test_post_checkpoint_eval_hook_triggers_single_pass_neon_vr(tmp_path: Path, dashboard_reservation):
    """Opt-in `auto_eval_ref` / `auto_eval_pairs` launches a non-blocking Tier-1 NEON VR eval
    when a `checkpoint` event appears in `metrics.jsonl`."""
    (tmp_path / "working_models").mkdir()
    (tmp_path / "best_models").mkdir()
    (tmp_path / "experiments" / "head_to_head").mkdir(parents=True)
    (tmp_path / "best_models" / "ref.pt").write_bytes(b"ref")

    # Stub train_batch writes a periodic checkpoint + metrics event, then waits briefly
    (tmp_path / "train_batch.py").write_text(
        """
import json, os, pathlib, time
m = pathlib.Path(os.environ["BG_METRICS_LOG"])
ckpt = pathlib.Path("working_models/auto_ep1000.pt")
ckpt.write_bytes(b"ckpt-weights")
with m.open("a", encoding="utf-8") as f:
    f.write(json.dumps({"event": "run_start", "tool": "train_batch", "total_episodes": 2000}) + "\\n")
    f.write(json.dumps({"event": "checkpoint", "path": "working_models/auto_ep1000.pt", "episodes": 1000, "round": 1, "kind": "periodic"}) + "\\n")
time.sleep(0.6)
with m.open("a", encoding="utf-8") as f:
    f.write(json.dumps({"event": "run_end", "status": "completed", "episodes_done": 2000}) + "\\n")
""",
        encoding="utf-8",
    )
    # Stub variance.py records its argv to a marker file
    (tmp_path / "experiments" / "head_to_head" / "variance.py").write_text(
        """
import json, pathlib, sys
pathlib.Path("working_models/eval_argv.json").write_text(json.dumps(sys.argv[1:]), encoding="utf-8")
print("EVAL OK", flush=True)
""",
        encoding="utf-8",
    )

    jm = JobManager(tmp_path, EventBroadcaster())
    try:
        st, res = jm.start_job({
            "reservation": dashboard_reservation,
            "tool": "train_batch",
            "game_mode": "cubeful-money",
            "hidden": [512, 512, 256, 256],
            "episodes": 2000,
            "auto_eval_ref": "best_models/ref.pt",
            "auto_eval_pairs": 1200,
            "auto_eval_workers": 4,
            "caffeinate": False,
            "run_id": "train_auto_eval",
        })
        assert st == 201 and res["ok"] is True

        marker = tmp_path / "working_models" / "eval_argv.json"
        deadline = time.time() + 10.0
        while time.time() < deadline:
            if marker.is_file():
                snap = jm.snapshot()
                eval_ids = snap["train_auto_eval"].get("auto_eval_jobs") or []
                if eval_ids and snap[eval_ids[0]]["status"] == "completed":
                    break
            time.sleep(0.05)

        assert marker.is_file(), "post_checkpoint_eval did not trigger variance.py"
        argv = json.loads(marker.read_text(encoding="utf-8"))
        assert "--backend" in argv and "neon" in argv
        assert "--single-pass" in argv
        assert "--side1" in argv and "working_models/auto_ep1000.pt" in argv
        assert "--reference" in argv and "best_models/ref.pt" in argv
        assert "--pairs" in argv and "1200" in argv
    finally:
        jm.shutdown()


def test_read_tail_lines_eof_seek_small_large_and_utf8(tmp_path: Path):
    # 1. Missing and empty files
    assert _read_tail_lines(tmp_path / "missing.log", max_lines=10) == ([], 0)
    empty = tmp_path / "empty.log"
    empty.write_bytes(b"")
    assert _read_tail_lines(empty, max_lines=10) == ([], 0)

    # 2. Small file without trailing newline
    small = tmp_path / "small.log"
    small.write_text("line1\nline2\nline3", encoding="utf-8")
    lines, total = _read_tail_lines(small, max_lines=2)
    assert lines == ["line2", "line3"]
    assert total == 3
    lines_all, total_all = _read_tail_lines(small, max_lines=10)
    assert lines_all == ["line1", "line2", "line3"]
    assert total_all == 3

    # 3. Large multi-chunk file (~120 KB) with multi-byte UTF-8 across chunk boundaries
    utf8_lines = [f"row {i:05d} — äöüß → Δ={i * 0.01:.2f} 🎯" for i in range(2500)]
    large = tmp_path / "large_utf8.log"
    large.write_text("\n".join(utf8_lines) + "\n", encoding="utf-8")
    assert large.stat().st_size > 40_000

    # Test with small chunk_size=257 (prime, forces UTF-8 multi-byte splits across chunk boundaries!)
    tail, count = _read_tail_lines(large, max_lines=50, chunk_size=257)
    assert tail == utf8_lines[-50:]
    assert count >= 50

    tail_default, _ = _read_tail_lines(large, max_lines=200)
    assert tail_default == utf8_lines[-200:]


def test_registry_caches_hit_and_invalidation(tmp_path: Path, monkeypatch):
    clear_caches()

    # 1. parse_metrics_jsonl() (mtime_ns, size) cache hit & invalidation on growth
    run_dir = tmp_path / "runs" / "cache_run"
    run_dir.mkdir(parents=True)
    mp = run_dir / "metrics.jsonl"
    ev1 = {"ts": "2026-12-06T12:00:00Z", "tool": "label_bank", "event": "progress", "phase": "broad", "items": 100, "total_items": 1000}
    mp.write_text(json.dumps(ev1) + "\n", encoding="utf-8")

    read_calls = 0
    orig_read_text = Path.read_text

    def counting_read_text(self: Path, *args, **kwargs):
        nonlocal read_calls
        if self == mp:
            read_calls += 1
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_read_text)

    p1 = parse_metrics_jsonl(mp, "cache_run")
    assert p1["run"]["phase"] == "broad"
    assert p1["run"]["items"] == 100
    assert read_calls == 1

    # Second call with identical mtime_ns & size must hit cache (zero extra read_text!)
    p2 = parse_metrics_jsonl(mp, "cache_run")
    assert p2["run"]["phase"] == "broad"
    assert p2["run"]["items"] == 100
    assert read_calls == 1

    # Appending a new line grows size -> automatic cache invalidation
    ev2 = {"ts": "2026-12-06T12:00:05Z", "tool": "label_bank", "event": "progress", "phase": "hard", "items": 250, "total_items": 1000}
    with mp.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ev2) + "\n")

    p3 = parse_metrics_jsonl(mp, "cache_run")
    assert p3["run"]["phase"] == "hard"
    assert p3["run"]["items"] == 250
    assert read_calls == 2

    # 2. load_benchmarks() cache hit & invalidation
    res_dir = tmp_path / "experiments" / "head_to_head" / "results"
    res_dir.mkdir(parents=True)
    csv_p = res_dir / "h2h_experimental_vs_prod.csv"
    csv_p.write_text("side1,side1_md5,edge_mEq,ci_lo,ci_hi\nmodel_a,aabbccdd,10.5,9.0,12.0\n", encoding="utf-8")

    bm_reads = 0

    def counting_bm_read_text(self: Path, *args, **kwargs):
        nonlocal bm_reads
        if self == csv_p:
            bm_reads += 1
        return orig_read_text(self, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", counting_bm_read_text)

    b1 = load_benchmarks(tmp_path)
    assert b1["by_md5"]["aabbccdd"]["vs_former_prod_meq"] == 10.5
    assert bm_reads == 1

    b2 = load_benchmarks(tmp_path)
    assert b2["by_md5"]["aabbccdd"]["vs_former_prod_meq"] == 10.5
    assert bm_reads == 1

    # Modify CSV -> invalidates cache automatically
    csv_p.write_text("side1,side1_md5,edge_mEq,ci_lo,ci_hi\nmodel_a,aabbccdd,14.25,13.0,15.5\n", encoding="utf-8")
    b3 = load_benchmarks(tmp_path)
    assert b3["by_md5"]["aabbccdd"]["vs_former_prod_meq"] == 14.25
    assert bm_reads == 2

    # 3. inspect_system() per-repo TTL cache hit & clear_caches() invalidation
    cmd_calls = 0
    import tools.dashboard.registry as reg_mod

    def fake_quick_cmd(cmd, cwd, timeout=2.0):
        nonlocal cmd_calls
        cmd_calls += 1
        return "main"

    monkeypatch.setattr(reg_mod, "_quick_cmd", fake_quick_cmd)
    s1 = inspect_system(tmp_path)
    assert s1["repo_root"] == str(tmp_path)
    first_calls = cmd_calls
    assert first_calls >= 1

    s2 = inspect_system(tmp_path)
    assert s2 is s1
    assert cmd_calls == first_calls

    clear_caches()
    inspect_system(tmp_path)
    assert cmd_calls > first_calls


def test_metrics_logger_disabled_fast_path(monkeypatch):
    import tools.metrics_log as ml_mod

    monkeypatch.delenv(ml_mod.ENV_METRICS_LOG, raising=False)
    sanitize_calls = 0
    ts_calls = 0

    def spy_sanitize(val):
        nonlocal sanitize_calls
        sanitize_calls += 1
        return val

    def spy_utc_iso():
        nonlocal ts_calls
        ts_calls += 1
        return "2026-12-06T00:00:00Z"

    monkeypatch.setattr(ml_mod, "_sanitize", spy_sanitize)
    monkeypatch.setattr(ml_mod, "utc_iso", spy_utc_iso)

    mlog = MetricsLogger(None, tool="fast_noop")
    assert not mlog.enabled
    rec = mlog.round(round=1, big_payload={"a": [1, 2, 3]}, loss=float("nan"))
    assert rec == {"event": "round"}
    assert sanitize_calls == 0
    assert ts_calls == 0


def test_generated_neon_vr_commands_include_single_pass_and_workers():
    # 1. advisor.calculate_power()
    p_cf = calculate_power({"matchup": "cubeful_0p", "pairs": 5000})
    assert "--backend neon" in p_cf["command_neon"]
    assert "--single-pass" in p_cf["command_neon"]
    assert "--workers" in p_cf["command_neon"]

    # 2. registry.diff_models()
    m_stub_a = {
        "path": "working_models/a.pt",
        "track": "cubeful-money",
        "params": 1_000_000,
        "l2_mb_10t": 10.0,
        "est_2ply_ms": 15.0,
        "benchmarks": {"vs_gnubg0_meq": 105.0, "vs_prod_meq": 11.0},
        "train_params": {},
    }
    m_stub_b = {
        "path": "best_models/cubeful_money_512_512_256_256.pt",
        "track": "cubeful-money",
        "params": 562_945,
        "l2_mb_10t": 7.5,
        "est_2ply_ms": 12.0,
        "benchmarks": {"vs_gnubg0_meq": 94.1, "vs_prod_meq": 0.0},
        "train_params": {},
    }
    diff = diff_models(m_stub_a, m_stub_b)
    assert "--backend neon --single-pass" in diff["suggested_h2h"]["tier1_cmd"]
    assert "--backend neon --single-pass" in diff["suggested_h2h"]["tier2_cmd"]

    # 3. registry.build_pipeline() NEON variance stages
    sys_checks = {
        "venv": {"ok": True},
        "libpuretd_neon": {"ok": True},
        "bearoff_db": {"ok": True},
    }
    pipe = build_pipeline(REPO_ROOT, runs=[], system_checks=sys_checks)
    for track_id in ("cubeful-money", "cubeless_prob5"):
        stages = {s["id"]: s for s in pipe["tracks"][track_id]["stages"]}
        for sid in ("phase3_match_calib", "tier3_certify"):
            cmd = stages[sid]["command"]
            assert "--backend neon --single-pass" in cmd
            assert "--workers" in cmd


def test_http_jobs_chain_and_jobs_listing(tmp_path: Path, dashboard_reservation):
    """End-to-end HTTP test for POST /api/jobs/chain and GET /api/jobs queued/active fields."""
    (tmp_path / "tools").mkdir()
    (tmp_path / "working_models").mkdir()
    (tmp_path / "best_models").mkdir()
    (tmp_path / "best_models" / "seed.pt").write_bytes(b"seed")

    (tmp_path / "tools" / "collect_positions.py").write_text(
        "import pathlib, sys, time; argv=sys.argv[1:]; out=argv[argv.index('--out')+1]; "
        "time.sleep(0.15); pathlib.Path(out).parent.mkdir(parents=True, exist_ok=True); "
        "pathlib.Path(out).write_bytes(b'ok')\n",
        encoding="utf-8",
    )
    (tmp_path / "tools" / "export_bgnv_stdlib.py").write_text(
        "import pathlib, sys; pathlib.Path(sys.argv[2]).parent.mkdir(parents=True, exist_ok=True); "
        "pathlib.Path(sys.argv[2]).write_bytes(b'bin')\n",
        encoding="utf-8",
    )

    srv = create_server(host="127.0.0.1", port=0, repo_root=tmp_path, quiet=True)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    try:
        base = _base_url(srv)
        code, res = _http_json(
            f"{base}/api/jobs/chain",
            method="POST",
            body={
                "reservation": dashboard_reservation,
                "steps": [
                    {
                        "tool": "collect_positions",
                        "base_ckpt": "best_models/seed.pt",
                        "save_path": "working_models/http_bank.npz",
                        "games": 100,
                        "caffeinate": False,
                        "run_id": "http_s1",
                    },
                    {
                        "tool": "export_bgnv",
                        "base_ckpt": "best_models/seed.pt",
                        "save_path": "local-exports/http_out.bin",
                        "caffeinate": False,
                        "run_id": "http_s2",
                    },
                ]
            },
        )
        assert code == 201 and res["ok"] is True
        assert res["run_ids"] == ["http_s1", "http_s2"]

        code_j, jobs_payload = _http_json(f"{base}/api/jobs")
        assert code_j == 200
        assert "active_jobs" in jobs_payload and "queued_jobs" in jobs_payload

        deadline = time.time() + 10.0
        while time.time() < deadline:
            _, detail = _http_json(f"{base}/api/runs/http_s2")
            if detail["run"]["status"] in ("completed", "failed", "cancelled"):
                break
            time.sleep(0.05)

        _, detail = _http_json(f"{base}/api/runs/http_s2")
        assert detail["run"]["status"] == "completed"
        assert (tmp_path / "local-exports" / "http_out.bin").is_file()
    finally:
        srv.shutdown()
        srv.server_close()
        t.join(timeout=3)


@pytest.fixture
def reservation_server(tmp_path: Path, monkeypatch):
    """A dashboard on an empty repo root, with its own reservation queue."""
    monkeypatch.setattr(suite_queue, "DATABASE", tmp_path / "queue" / "training.sqlite3")
    (tmp_path / "note.md").write_text("Plan and report", encoding="utf-8")
    root = tmp_path / "repo"
    (root / "tools").mkdir(parents=True)
    srv = create_server(host="127.0.0.1", port=0, repo_root=root, quiet=True)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
    t.start()
    yield _base_url(srv), root
    srv.shutdown()
    srv.server_close()
    t.join(timeout=3)


def _queue(command: str, note: Path) -> None:
    suite_queue.update(argparse.Namespace(
        command=command, run_id="neondojo-07", owner="codex/contact", plan=note, report=note, decision="stop",
    ))


def test_reservation_appears_while_active_and_clears_when_finished(reservation_server, tmp_path: Path):
    base, _ = reservation_server
    _queue("reserve", tmp_path / "note.md")
    code, res = _http_json(f"{base}/api/reservation")
    assert code == 200 and res["ok"] is True
    assert set(res["active"]) == {"run_id", "owner", "started_utc", "plan_sha256"}
    assert res["active"]["plan_sha256"] == suite_queue.reference(tmp_path / "note.md")[1]
    assert (res["active"]["run_id"], res["active"]["owner"]) == ("neondojo-07", "codex/contact")

    # Read on every request, so a finished reservation disappears at once.
    _queue("finish", tmp_path / "note.md")
    assert _http_json(f"{base}/api/reservation") == (200, {"ok": True, "active": None})


def test_reservation_missing_queue_is_not_created(reservation_server):
    base, _ = reservation_server
    assert _http_json(f"{base}/api/reservation") == (200, {"ok": True, "active": None})
    assert not suite_queue.DATABASE.parent.exists()


def test_reservation_unreadable_queue_is_reported(reservation_server):
    base, _ = reservation_server
    suite_queue.DATABASE.parent.mkdir()
    suite_queue.DATABASE.write_bytes(b"not a database" * 100)
    code, res = _http_json(f"{base}/api/reservation")
    assert code == 200
    assert res["ok"] is False and res["active"] is None and res["error"]
    assert _http_json(f"{base}/api/system")[0] == 200


def test_matching_reservation_permits_a_heavy_start_without_changing_queue(reservation_server, tmp_path: Path):
    base, root = reservation_server
    _queue("reserve", tmp_path / "note.md")
    before = suite_queue.status()
    (root / "tools" / "collect_positions.py").write_text("print('stub')\n", encoding="utf-8")
    (root / "best_models").mkdir()
    (root / "best_models" / "seed.pt").write_bytes(b"seed")
    body = {
        "tool": "collect_positions", "base_ckpt": "best_models/seed.pt",
        "save_path": "working_models/bank.npz", "games": 100, "caffeinate": False,
    }
    # Estimates are available before the operator confirms the reservation.
    assert _http_json(f"{base}/api/jobs/start", "POST", body)[0] == 409
    active = _http_json(f"{base}/api/reservation")[1]["active"]
    body["reservation"] = {key: active[key] for key in suite_queue.RESERVATION_KEYS}
    assert _http_json(f"{base}/api/estimate", method="POST", body=body)[1]["resources"] == ["cpu"]
    code, res = _http_json(f"{base}/api/jobs/start", method="POST", body=body)
    assert code == 201 and res["ok"] is True
    assert suite_queue.status() == before


def test_heavy_http_launch_rejects_stale_unavailable_and_changed_reservations(reservation_server, tmp_path):
    base, root = reservation_server
    (root / "train_batch.py").write_text("raise AssertionError('unexpected launch')")
    plan = tmp_path / "note.md"
    _queue("reserve", plan)
    active = suite_queue.status()["active"]
    reservation = {key: active[key] for key in suite_queue.RESERVATION_KEYS}
    payload = {"tool": "train_batch", "allow_concurrent": True, "reservation": reservation}
    endpoint = f"{base}/api/jobs/start"

    for key in reservation:
        wrong = {**reservation, key: "wrong"}
        code, result = _http_json(endpoint, "POST", {**payload, "reservation": wrong})
        assert code == 409 and result["code"] == "reservation_required"
    plan.write_text("changed")
    assert _http_json(endpoint, "POST", payload)[0] == 409
    plan.unlink()
    assert _http_json(endpoint, "POST", payload)[0] == 503
    plan.write_text("Plan and report")
    _queue("finish", plan)
    assert _http_json(endpoint, "POST", payload)[0] == 409
    suite_queue.DATABASE.write_bytes(b"not a database" * 100)
    code, result = _http_json(endpoint, "POST", payload)
    assert code == 503 and result["code"] == "reservation_unavailable"
    assert not _http_json(f"{base}/api/jobs")[1]["jobs"]
    assert not (root / "runs").exists()
    assert _http_json(f"{base}/api/estimate", "POST", {"tool": "train_batch"})[1]["ok"]


def test_all_heavy_tools_require_a_reservation_even_with_concurrency_override(tmp_path, monkeypatch):
    monkeypatch.setattr(suite_queue, "DATABASE", tmp_path / "empty.sqlite3")
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    manager = JobManager(tmp_path, EventBroadcaster())
    model = "best_models/ref.pt"
    teacher = "local-exports/teacher.bin"
    bank = "working_models/rows.npz"
    for path in (model, teacher, bank):
        (tmp_path / path).parent.mkdir()
        (tmp_path / path).touch()
    cases = {
        "train_batch": {}, "train_prob5": {}, "collect_positions": {"base_ckpt": model},
        "label_bank": {"base_ckpt": teacher}, "distill": {"teacher_ckpt": model, "bank_path": bank},
        "variance": {"side1": model, "side2": model, "reference": model},
    }
    assert set(cases) == ALLOWED_TOOLS - {"average_checkpoints", "export_bgnv"}
    for tool, options in cases.items():
        code, result = manager.start_job({"tool": tool, "allow_concurrent": True, **options})
        assert code == 409 and result["code"] == "reservation_required", (tool, result)
    assert not manager.snapshot() and not (tmp_path / "runs").exists()


def test_chain_checks_reservation_before_light_first_step(tmp_path, monkeypatch):
    monkeypatch.setattr(suite_queue, "DATABASE", tmp_path / "missing.sqlite3")
    manager = JobManager(tmp_path, EventBroadcaster())
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    first = {"tool": "export_bgnv", "base_ckpt": "best_models/m.pt"}
    model = tmp_path / first["base_ckpt"]
    model.parent.mkdir()
    model.touch()
    code, _ = manager.start_chain([first, {"tool": "train_prob5"}])
    assert code == 409
    claim = {"owner": "operator", "run_id": "suite-run", "plan_sha256": "0" * 64}
    assert manager.start_job({"tool": "train_batch", "reservation": claim})[0] == 409
    assert not suite_queue.DATABASE.exists()
    assert not manager.snapshot()


def test_queue_handoff_blocks_waiting_jobs_and_checkpoint_evaluations(tmp_path, dashboard_reservation, monkeypatch):
    manager = JobManager(tmp_path, EventBroadcaster())
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    ref = "best_models/ref.pt"
    (tmp_path / "best_models").mkdir()
    (tmp_path / ref).touch()
    parent = {
        "run_id": "parent", "status": "running", "active": True, "tool": "train_batch",
        "original_payload": {"reservation": dashboard_reservation},
        "post_checkpoint_eval": {"pairs": 10, "workers": 1, "side2": ref, "reference": ref, "backend": "neon"},
    }
    manager._jobs["parent"] = parent
    payload = {"tool": "train_prob5", "run_id": "child", "depends_on": ["parent"]}
    assert manager.start_job(payload)[0] == 409
    assert manager.start_job({**payload, "reservation": dashboard_reservation})[0] == 202
    assert manager.start_job({
        "tool": "export_bgnv", "run_id": "last", "depends_on": ["child"], "base_ckpt": ref,
    })[0] == 202

    # Even the same owner with identical plan bytes must use a new run ID.
    plan = tmp_path / "plan.txt"
    suite_queue.update(argparse.Namespace(command="finish", run_id="suite-test", owner="tester",
                                          decision="stop", report=plan))
    suite_queue.update(argparse.Namespace(command="reserve", run_id="next", owner="tester", plan=plan))
    parent.update(active=False, status="completed", exit_code=0)
    manager._process_queue()
    jobs = manager.snapshot()
    assert jobs["child"]["status"] == "failed" and not jobs["child"]["active"]
    assert "reservation" in jobs["child"]["error"].lower()
    assert jobs["last"]["status"] == "cancelled"
    assert not (tmp_path / "runs/child/stdout.log").exists()

    manager._maybe_trigger_post_checkpoint_eval("parent", {"kind": "final", "path": ref}, set())
    assert "reservation" in parent["auto_eval_error"].lower()
    assert not manager.active_jobs()
    assert set(manager.snapshot()) == {"parent", "child", "last"}
    assert suite_queue.status()["active"]["run_id"] == "next"


def test_failed_provisional_launch_releases_slot_without_stranding_children(tmp_path, dashboard_reservation, monkeypatch):
    from contextlib import contextmanager

    manager = JobManager(tmp_path, EventBroadcaster())
    parent = {"run_id": "parent", "active": True, "status": "running"}
    manager._jobs["parent"] = parent
    code, _ = manager.start_job({
        "tool": "train_batch", "run_id": "waiting", "depends_on": ["parent"],
        "reservation": dashboard_reservation, "caffeinate": False,
    })
    assert code == 202
    real_guard = suite_queue.launch_guard
    (tmp_path / "train_batch.py").write_text("print('done')")

    @contextmanager
    def interleave(expected):
        if not expected:
            # Simulate another request while the first one waits on the queue lock.
            status, _ = manager.start_job({
                "tool": "export_bgnv", "run_id": "orphan", "depends_on": ["unverified"],
            })
            assert status == 400
            parent.update(active=False, status="completed", exit_code=0)
            manager._process_queue()
            assert manager.snapshot()["waiting"]["status"] == "queued"
        with real_guard(expected):
            yield

    monkeypatch.setattr(suite_queue, "launch_guard", interleave)
    try:
        assert manager.start_job({"tool": "train_batch", "run_id": "unverified"})[0] == 409
        jobs = manager.snapshot()
        assert set(jobs) == {"parent", "waiting"}
        assert jobs["waiting"]["status"] in ("running", "completed")
    finally:
        manager.shutdown()


def test_averaging_chain_passes_reservation_to_automatic_evaluation(reservation_server, tmp_path):
    base, root = reservation_server
    _queue("reserve", tmp_path / "note.md")
    active = suite_queue.status()["active"]
    claim = {key: active[key] for key in suite_queue.RESERVATION_KEYS}
    models = ["best_models/a.pt", "best_models/b.pt"]
    (root / "best_models").mkdir()
    for model in models:
        (root / model).touch()
    (root / "tools/average_checkpoints.py").write_text(
        "import json, os, pathlib\n"
        "path = 'working_models/average.pt'\n"
        "pathlib.Path(path).touch()\n"
        "event = dict(event='checkpoint', kind='final', path=path)\n"
        "pathlib.Path(os.environ['BG_METRICS_LOG']).write_text(json.dumps(event) + '\\n')\n"
    )
    evaluation = root / "experiments/head_to_head/variance.py"
    evaluation.parent.mkdir(parents=True)
    evaluation.write_text("from pathlib import Path\nPath('evaluated').touch()")
    step = {
        "tool": "average_checkpoints", "ckpts": models, "save_path": "working_models/average.pt",
        "auto_eval_ref": models[0], "caffeinate": False,
    }
    estimate = _http_json(f"{base}/api/estimate", "POST", step)[1]
    assert estimate["resources"] == [] and estimate["requires_reservation"]
    url = f"{base}/api/jobs/chain"
    assert _http_json(url, "POST", {"steps": [step]})[0] == 409
    assert _http_json(url, "POST", {"steps": [step], "reservation": claim})[0] == 201
    deadline = time.monotonic() + 10
    while not (root / "evaluated").exists() and time.monotonic() < deadline:
        time.sleep(0.05)
    assert (root / "evaluated").exists()
    jobs = _http_json(f"{base}/api/jobs")[1]["jobs"]
    assert {job["tool"] for job in jobs} == {"average_checkpoints", "variance"}
    assert all(job["original_payload"]["reservation"] == claim for job in jobs)


def test_launch_holds_queue_lock_until_spawn_and_releases_on_error(tmp_path, dashboard_reservation, monkeypatch):
    from contextlib import closing
    import sqlite3

    def failing_worker(*args, **kwargs):
        with closing(sqlite3.connect(suite_queue.DATABASE, timeout=0)) as competitor:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                competitor.execute("BEGIN IMMEDIATE")
        raise OSError("worker unavailable")

    monkeypatch.setattr(subprocess, "Popen", failing_worker)
    manager = JobManager(tmp_path, EventBroadcaster())
    code, result = manager.start_job({"tool": "train_batch", "reservation": dashboard_reservation})
    assert code == 500 and "worker unavailable" in result["error"]
    assert not manager.snapshot()
    with closing(sqlite3.connect(suite_queue.DATABASE, timeout=0)) as competitor:
        competitor.execute("BEGIN IMMEDIATE")


def test_variance_command_includes_out_pair_start_and_seed(tmp_path: Path):
    """Regression: Control Room `variance` jobs must pass `--out` (plus optional `--pair-start`/`--seed`)."""
    (tmp_path / "best_models").mkdir()
    (tmp_path / "best_models" / "a.pt").write_bytes(b"a")
    (tmp_path / "best_models" / "b.pt").write_bytes(b"b")

    est_default = estimate_job(
        tmp_path,
        {
            "tool": "variance",
            "game_mode": "cubeful-money",
            "backend": "neon",
            "side1": "best_models/a.pt",
            "side2": "best_models/b.pt",
            "reference": "best_models/b.pt",
            "pairs": 5000,
            "caffeinate": False,
        },
        metrics_log_path="runs/vr_test_1/metrics.jsonl",
        strict_inputs=True,
    )
    assert est_default["ok"] is True
    assert "--out" in est_default["argv"]
    out_idx = est_default["argv"].index("--out")
    assert est_default["argv"][out_idx + 1] == "runs/vr_test_1/variance_results.npz"

    est_custom = estimate_job(
        tmp_path,
        {
            "tool": "variance",
            "game_mode": "cubeful-money",
            "backend": "neon",
            "side1": "best_models/a.pt",
            "side2": "best_models/b.pt",
            "reference": "best_models/b.pt",
            "pairs": 25000,
            "pair_start": 5000,
            "seed": 20261207,
            "save_path": "logs/vr_custom.npz",
            "caffeinate": False,
        },
        strict_inputs=True,
    )
    assert est_custom["ok"] is True
    argv = est_custom["argv"]
    assert argv[argv.index("--out") + 1] == "logs/vr_custom.npz"
    assert argv[argv.index("--pair-start") + 1] == "5000"
    assert argv[argv.index("--seed") + 1] == "20261207"


@pytest.mark.parametrize("scenario", ["paused", "no-checkpoint", "late-child", "concurrent-child"])
def test_pause_resume_dag_dependencies(tmp_path: Path, monkeypatch, scenario, dashboard_reservation):
    """Only resumable parents hold children, and children follow a replacement run."""
    from concurrent.futures import ThreadPoolExecutor

    if scenario != "no-checkpoint":
        (tmp_path / "write_resume_state").touch()
    (tmp_path / "working_models").mkdir()
    (tmp_path / "best_models").mkdir()
    (tmp_path / "tools").mkdir()
    (tmp_path / "local-exports").mkdir()
    (tmp_path / "best_models" / "seed.pt").write_bytes(b"seed")

    (tmp_path / "train_batch.py").write_text(
        """
import json, os, pathlib, signal, sys, time
argv = sys.argv[1:]
m_path = pathlib.Path(argv[argv.index("--metrics-log") + 1])
save_path = pathlib.Path(argv[argv.index("--save") + 1])
sidecar = pathlib.Path(str(save_path) + ".resume.pt")
m_path.parent.mkdir(parents=True, exist_ok=True)
save_path.parent.mkdir(parents=True, exist_ok=True)

def emit(ev):
    with m_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(ev) + "\\n")

if "--resume-state" in argv:
    emit({"event": "run_start", "tool": "train_batch", "total_episodes": 1000, "resumed_episodes": 400, "save_path": str(save_path)})
    save_path.write_bytes(b"final-weights")
    if sidecar.exists():
        sidecar.unlink()
    emit({"event": "run_end", "tool": "train_batch", "status": "ok", "episodes_done": 1000})
    print("RESUMED DONE", flush=True)
    sys.exit(0)

stop = False
def _h(_s, _f):
    global stop
    stop = True
signal.signal(signal.SIGTERM, _h)
emit({"event": "run_start", "tool": "train_batch", "total_episodes": 1000, "save_path": str(save_path)})
print("READY", flush=True)
t0 = time.time()
while not stop and time.time() - t0 < 10.0:
    time.sleep(0.05)
if pathlib.Path("write_resume_state").is_file():
    sidecar.write_bytes(b"resume-sidecar")
emit({"event": "run_end", "tool": "train_batch", "status": "interrupted", "episodes_done": 400, "resume_state_path": str(sidecar)})
print("INTERRUPTED CLEAN", flush=True)
""",
        encoding="utf-8",
    )
    (tmp_path / "tools" / "export_bgnv_stdlib.py").write_text(
        """
import pathlib, sys
in_p, out_p = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
assert in_p.is_file(), f"missing parent output: {in_p}"
out_p.parent.mkdir(parents=True, exist_ok=True)
out_p.write_bytes(b"exported-bin")
print("CHILD EXPORT DONE", flush=True)
""",
        encoding="utf-8",
    )

    jm = JobManager(tmp_path, EventBroadcaster())
    try:
        st1, r1 = jm.start_job({
            "reservation": dashboard_reservation,
            "run_id": "p_oneply",
            "tool": "train_batch",
            "game_mode": "cubeful-money",
            "base_ckpt": "best_models/seed.pt",
            "hidden": [512, 512, 256, 256],
            "oneply": True,
            "episodes": 1000,
            "save_path": "working_models/p_oneply.pt",
            "caffeinate": False,
        })
        assert st1 == 201 and r1["status"] == "running"

        st2, r2 = jm.start_job({
            "run_id": "c_export",
            "tool": "export_bgnv",
            "base_ckpt": "working_models/p_oneply.pt",
            "save_path": "local-exports/p_oneply.bin",
            "depends_on": ["p_oneply"],
            "caffeinate": False,
        })
        assert st2 == 202 and r2["status"] == "queued"

        # Wait until parent prints READY
        from tools.dashboard.registry import read_run_log
        deadline = time.time() + 5.0
        while time.time() < deadline:
            lg = read_run_log(tmp_path, "p_oneply", tail=20)
            if lg and any("READY" in ln for ln in lg.get("lines", [])):
                break
            time.sleep(0.05)

        # Save & Pause parent -> 1-ply gets 60s timeout; child stays queued (NOT cancelled!)
        st_stop, stop_res = jm.stop_job("p_oneply")
        assert st_stop == 200 and stop_res["timeout_s"] == 60.0

        deadline = time.time() + 5.0
        while time.time() < deadline:
            if jm.snapshot()["p_oneply"]["status"] == "interrupted":
                break
            time.sleep(0.05)

        snap = jm.snapshot()
        assert snap["p_oneply"]["status"] == "interrupted"
        if scenario == "no-checkpoint":
            assert jm.resume_job("p_oneply")[0] == 400
            deadline = time.monotonic() + 2.0
            while jm.snapshot()["c_export"]["status"] == "queued" and time.monotonic() < deadline:
                time.sleep(0.02)
            assert jm.snapshot()["c_export"]["status"] == "cancelled"
            assert "p_oneply" in jm.snapshot()["c_export"]["cancel_reason"]
            return

        assert snap["c_export"]["status"] == "queued"
        late_child = {
            "run_id": "c_late",
            "tool": "export_bgnv",
            "base_ckpt": "working_models/p_oneply.pt",
            "save_path": "local-exports/late.bin",
            "depends_on": ["p_oneply"],
            "caffeinate": False,
        }
        if scenario == "concurrent-child":
            # Block the child between dependency validation and queue registration.
            estimating = threading.Event()
            register = threading.Event()

            def estimate_between_resume(*args, **kwargs):
                if kwargs.get("metrics_log_path") == "runs/c_late/metrics.jsonl" and not kwargs.get("strict_inputs"):
                    estimating.set()
                    assert register.wait(timeout=5.0)
                return estimate_job(*args, **kwargs)

            monkeypatch.setattr("tools.dashboard.runner.estimate_job", estimate_between_resume)
            with ThreadPoolExecutor(max_workers=1) as pool:
                pending_child = pool.submit(jm.start_job, late_child)
                try:
                    assert estimating.wait(timeout=5.0)
                    st_res, res_out = jm.resume_job("p_oneply", overrides={"caffeinate": False, "reservation": dashboard_reservation})
                finally:
                    register.set()
                st_late, r_late = pending_child.result(timeout=5.0)
        else:
            st_res, res_out = jm.resume_job("p_oneply", overrides={"caffeinate": False, "reservation": dashboard_reservation})
            if scenario == "late-child":
                st_late, r_late = jm.start_job(late_child)

        assert st_res == 201 and res_out["ok"] is True
        assert res_out["rebound_children"] == ["c_export"]
        new_run_id = res_out["run_id"]
        children = ["c_export"]
        if scenario in ("late-child", "concurrent-child"):
            assert st_late in (201, 202)
            assert r_late["depends_on"] == [new_run_id]
            children.append("c_late")

        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            snap = jm.snapshot()
            if all(snap[run_id]["status"] in ("completed", "failed", "cancelled") for run_id in children):
                break
            time.sleep(0.05)

        snap = jm.snapshot()
        assert snap[new_run_id]["status"] == "completed"
        for run_id in children:
            assert snap[run_id]["depends_on"] == [new_run_id]
            assert snap[run_id]["status"] == "completed"
        assert (tmp_path / "local-exports" / "p_oneply.bin").is_file()

        if scenario == "late-child":
            # A fresh manager must also resolve submissions using a historical run ID.
            restarted = JobManager(tmp_path, EventBroadcaster())
            try:
                status, result = restarted.start_job({
                    **late_child, "run_id": "c_after_restart",
                    "save_path": "local-exports/after-restart.bin",
                })
                assert status == 201
                assert result["depends_on"] == [new_run_id]
                deadline = time.monotonic() + 5.0
                while restarted.active_jobs() and time.monotonic() < deadline:
                    time.sleep(0.05)
                assert restarted.snapshot()["c_after_restart"]["status"] == "completed"
            finally:
                restarted.shutdown()
    finally:
        jm.shutdown()


def _write_resume_state(tmp_path, tool):
    import torch
    from model import ProbNetwork, TDNetwork
    from tools.metrics_log import build_resume_payload, extract_torch_optimizer_state, save_resume_state

    if tool == "train_batch":
        net = TDNetwork(
            hidden_sizes=[32, 16], input_size=200,
            output_mode="equity", encoder_name="cubeful_perspective196",
        )
    else:
        net = ProbNetwork(hidden_sizes=[32, 16], raw_logits=True)
    optimizer = torch.optim.Adam(net.parameters(), lr=1e-4)
    sidecar = tmp_path / "working_models" / "m.pt.resume.pt"
    sidecar.parent.mkdir()
    payload = build_resume_payload(
        tool=tool,
        net=net,
        optimizer_state=extract_torch_optimizer_state(optimizer, net),
        schedule={"episodes_done": 2, "round_idx": 1, "total_episodes": 4,
                  "lr": 1e-4, "end_lr": 1e-5, "elapsed_s": 1.0},
        paths={"save_path": "working_models/m.pt"},
    )
    save_resume_state(sidecar, payload)
    return sidecar


@pytest.mark.parametrize("tool", ["train_batch", "train_prob5"])
def test_dashboard_exact_resume_uses_saved_architecture(tmp_path, tool):
    import subprocess
    import sys
    import torch

    sidecar = _write_resume_state(tmp_path, tool)
    estimate = estimate_job(tmp_path, {
        "tool": tool,
        "resume_state_path": str(sidecar.relative_to(tmp_path)),
        "save_path": "working_models/m.pt",
        "episodes": 4,
        "end_lr": 0.0009,
        "warmup_cycles": 10,
        "epochs_per_round": 3,
        "device": "cpu",
        "workers": 1,
        "pipeline_collect": False,
        "caffeinate": False,
    }, strict_inputs=True)
    assert estimate["ok"], estimate["errors"]
    recipe_flags = {"--num-episodes", "--episodes-per-round", "--epochs-per-round",
                    "--batch-size", "--lr", "--end-lr", "--grad-clip", "--warmup-cycles"}
    assert recipe_flags.isdisjoint(estimate["argv"])

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / f"{tool}.py"), *estimate["argv"][2:], "--no-c-collect"],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    checkpoint = torch.load(tmp_path / "working_models" / "m.pt", weights_only=True)
    assert checkpoint["hidden_sizes"] == [32, 16]
    if tool == "train_prob5":
        assert checkpoint["raw_logits"] is True


@pytest.mark.parametrize("hidden_option", [None, "--hidden", "--hid"])
def test_train_batch_resume_state_validates_explicit_hidden(tmp_path, hidden_option):
    import subprocess
    import sys

    sidecar = _write_resume_state(tmp_path, "train_batch")
    hidden_args = [hidden_option, "64"] if hidden_option else []
    proc = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "train_batch.py"),
            "--game-mode", "cubeful-money",
            "--resume-state", str(sidecar),
            "--num-episodes", "4",
            "--episodes-per-round", "2",
            "--batch-size", "8",
            "--lr", "1e-4",
            "--workers", "1",
            "--device", "cpu",
            "--no-c-collect",
            "--save", "working_models/m.pt",
            *hidden_args,
        ],
        cwd=tmp_path, capture_output=True, text=True, timeout=60,
    )
    if hidden_option:
        assert proc.returncode != 0
        assert "mismatches model hidden_sizes" in proc.stderr
    else:
        assert proc.returncode == 0, proc.stdout + proc.stderr
        assert "hidden=[32, 16]" in proc.stdout
        assert (tmp_path / "working_models" / "m.pt").is_file()


def test_dashboard_resume_preserves_saved_dmp_mode(tmp_path, monkeypatch):
    import sys
    import torch
    import train_batch
    from model import TDNetwork
    from tools.metrics_log import build_resume_payload, extract_torch_optimizer_state, save_resume_state

    net = TDNetwork(hidden_sizes=[8], input_size=196, output_mode="probability")
    (tmp_path / "working_models").mkdir()
    side = tmp_path / "working_models/dmp.pt.resume.pt"
    save_resume_state(side, build_resume_payload(
        tool="train_batch", net=net,
        optimizer_state=extract_torch_optimizer_state(torch.optim.Adam(net.parameters()), net),
        schedule=dict(episodes_done=2, total_episodes=3, round_idx=1, episodes_per_round=2, lr=1e-4),
        train_params=dict(game_mode="dmp"), paths=dict(save_path="working_models/dmp.pt"),
    ))
    estimate = estimate_job(tmp_path, {
        "tool": "train_batch", "resume_state_path": str(side.relative_to(tmp_path)), "save_path": "working_models/dmp.pt",
        "device": "cpu", "workers": 1, "pipeline_collect": False, "caffeinate": False,
    }, strict_inputs=True)
    assert estimate["ok"], estimate["errors"]
    assert "--game-mode" not in estimate["argv"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", [*estimate["argv"][1:], "--no-c-collect"])
    train_batch.main()
    checkpoint = torch.load(tmp_path / "working_models/dmp.pt", weights_only=True)
    assert checkpoint["train_params"]["game_mode"] == "dmp"


def _previous_job(tmp_path, run_id="previous", **changes):
    record = {
        "run_id": run_id, "tool": "train_batch", "active": True, "status": "running",
        "execution_id": "original", "pid": 42, "pgid": 42, "process_started": "first",
        "save_path": "working_models/previous.pt", **changes,
    }
    lifecycle.write_record(tmp_path, run_id, record)
    return record


@pytest.mark.parametrize("table,changes,status", [
    ({42: (42, "first")}, {}, "detached"),
    ({42: (42, "later")}, {}, "unknown"),
    ({42: (11, "first")}, {}, "unknown"),
    ({42: (42, "first")}, {"process_started": None}, "unknown"),
    ({43: (42, "later")}, {}, "unknown"),
    ({}, {"status": "starting", "pid": None}, "unknown"),
    (None, {}, "unknown"),
    ({}, {"status": "queued", "active": False, "pid": None}, "held"),
])
def test_restart_is_read_only(tmp_path, monkeypatch, dashboard_reservation, table, changes, status):
    original = _previous_job(tmp_path, **changes)
    monkeypatch.setattr(lifecycle, "processes", lambda: table)
    monkeypatch.setattr(lifecycle.os, "killpg", lambda *_: pytest.fail("signalled an unowned group"))
    manager = JobManager(tmp_path, EventBroadcaster())
    job = manager.snapshot()["previous"]
    assert job["recovered"] and job["status"] == status and job["recovery_note"]
    assert bool(manager.active_jobs()) == (status != "held")
    assert not manager.queued_jobs()
    assert manager.stop_job("previous", force=True)[0] == 409
    assert manager.resume_job("previous")[0] == 409
    if status != "held":
        code, result = manager.start_job({"tool": "train_batch", "reservation": dashboard_reservation,
                                          "allow_concurrent": True})
        assert code == 409 and result["active_run_id"] == "previous"
    assert scan_runs(tmp_path)["runs"][0]["status"] == status
    manager.shutdown()
    assert lifecycle.read_record(tmp_path, "previous") == original


@pytest.mark.parametrize("outcome,execution,status", [
    ("completed", "original", "completed"),
    ("failed", "original", "failed"),
    ("completed", "different", "interrupted"),
    (None, "original", "interrupted"),
])
def test_restart_observes_group_exit(tmp_path, monkeypatch, outcome, execution, status):
    _previous_job(tmp_path)
    table = {42: (42, "first")}
    monkeypatch.setattr(lifecycle, "processes", lambda: table)
    manager = JobManager(tmp_path, EventBroadcaster())
    assert manager.active_job()["status"] == "detached"
    monkeypatch.setenv("BG_EXECUTION_ID", execution)
    with MetricsLogger(tmp_path / "runs/previous/metrics.jsonl", run_id="previous") as logger:
        assert logger.log("run_start")["execution_id"] == execution
        if outcome:
            result = logger.log("run_end", status=outcome, resume_state_path="working_models/other.pt.resume.pt")
            assert result["execution_id"] == execution
    (tmp_path / "working_models").mkdir()
    (tmp_path / "working_models/previous.pt.resume.pt").write_bytes(b"fixture")
    (tmp_path / "working_models/other.pt.resume.pt").write_bytes(b"unrelated")
    table.clear()
    manager._refresh_recovery(force=True)
    assert not manager.active_jobs()
    run = registry.read_run_detail(tmp_path, "previous", manager.snapshot())["run"]
    assert run["status"] == status
    if status == "interrupted":
        assert run["resumable"] and run["resume_kind"] == "exact_state"
        assert run["resume_state_path"] == "working_models/previous.pt.resume.pt"


def test_recovery_reads_record_before_process_snapshot(tmp_path, monkeypatch):
    _previous_job(tmp_path, status="queued", active=False, pid=None)
    def probe():
        _previous_job(tmp_path)
        return {}

    monkeypatch.setattr(lifecycle, "processes", probe)
    manager = JobManager(tmp_path, EventBroadcaster())
    assert manager.snapshot()["previous"]["status"] == "held"
    monkeypatch.setattr(lifecycle, "processes", lambda: {42: (42, "first")})
    manager._refresh_recovery(force=True)
    assert manager.active_job()["status"] == "detached"


def test_unreadable_record_blocks_heavy_work_and_is_visible(tmp_path, monkeypatch):
    directory = tmp_path / "runs" / "lost"
    directory.mkdir(parents=True)
    (directory / "job_meta.json").write_text("{")
    monkeypatch.setattr(lifecycle, "processes", lambda: {})
    srv = create_server(port=0, repo_root=tmp_path, quiet=True)
    thread = threading.Thread(target=srv.serve_forever, daemon=True)
    thread.start()
    base = _base_url(srv)
    try:
        assert _http_json(f"{base}/api/health")[1]["busy"]
        assert _http_json(f"{base}/api/jobs")[1]["active_job"]["status"] == "unknown"
        assert _http_json(f"{base}/api/runs/lost")[1]["run"]["recovered"]
        assert _http_json(f"{base}/api/jobs/lost/stop", "POST", {"force": True})[0] == 409
    finally:
        srv.shutdown()
        srv.server_close()
        thread.join(timeout=3)


def test_failed_record_replace_preserves_state_and_prevents_spawn(tmp_path, monkeypatch, dashboard_reservation):
    record = _previous_job(tmp_path, status="completed", active=False)

    def fail(*args):
        raise OSError("no space")

    monkeypatch.setattr(lifecycle.os, "replace", fail)
    with pytest.raises(OSError, match="no space"):
        lifecycle.write_record(tmp_path, "previous", {**record, "status": "queued"})
    assert lifecycle.read_record(tmp_path, "previous") == record
    assert [p.name for p in (tmp_path / "runs/previous").iterdir()] == ["job_meta.json"]
    manager = JobManager(tmp_path, EventBroadcaster())
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("unrecorded launch"))
    code, result = manager.start_job({"tool": "train_batch", "reservation": dashboard_reservation})
    assert code == 500 and "no space" in result["error"]
    assert not manager.snapshot()


def test_stop_refuses_changed_process_group(tmp_path, monkeypatch):
    from types import SimpleNamespace

    manager = JobManager(tmp_path, EventBroadcaster())
    manager._jobs["previous"] = _previous_job(tmp_path)
    manager._procs["previous"] = SimpleNamespace(pid=42, poll=lambda: None)
    monkeypatch.setattr(lifecycle.os, "getpgid", lambda _: 11)
    monkeypatch.setattr(lifecycle.os, "killpg", lambda *_: pytest.fail("wrong process group"))
    assert manager.stop_job("previous", force=True)[0] == 409
    manager.shutdown()

def test_restart_discovers_later_worker_and_owner_result(tmp_path, dashboard_reservation, monkeypatch):
    lifecycle.write_record(tmp_path, "legacy", {"resumed_as": "previous"})
    manager = JobManager(tmp_path, EventBroadcaster())
    assert not manager.active_jobs()
    assert manager._replacement_run_id_locked("legacy") == "previous"

    table = {42: (42, "first")}
    monkeypatch.setattr(lifecycle, "processes", lambda: table)
    _previous_job(tmp_path)
    code, result = manager.start_job({"tool": "train_batch", "reservation": dashboard_reservation})
    assert code == 409 and result["active_run_id"] == "previous"
    table.clear()
    manager._refresh_recovery(force=True)
    assert manager.snapshot()["previous"]["status"] == "interrupted"
    _previous_job(tmp_path, status="failed", active=False, resumed_as="retry")
    manager._refresh_recovery(force=True)
    assert manager.snapshot()["previous"]["status"] == "failed"
    assert manager._replacement_run_id_locked("legacy") == "retry"


def test_shutdown_waits_for_child_registration(tmp_path, dashboard_reservation, monkeypatch):
    manager = JobManager(tmp_path, EventBroadcaster())
    (tmp_path / "train_batch.py").write_text("import time; time.sleep(30)")
    probing = threading.Event()
    release = threading.Event()
    real_identity = lifecycle.worker_identity

    def blocking_probe(pid):
        probing.set()
        release.wait(timeout=10)
        return real_identity(pid)

    monkeypatch.setattr(lifecycle, "worker_identity", blocking_probe)
    start = threading.Thread(target=manager.start_job, args=({
        "run_id": "starting", "tool": "train_batch", "reservation": dashboard_reservation, "caffeinate": False,
    },))
    start.start()
    try:
        assert probing.wait(timeout=10)
        assert lifecycle.read_record(tmp_path, "starting")["status"] == "starting"
        shutdown = threading.Thread(target=manager.shutdown)
        shutdown.start()
        shutdown.join(timeout=0.1)
        assert shutdown.is_alive()
    finally:
        release.set()
        start.join(timeout=10)
        manager.shutdown()
    shutdown.join(timeout=10)
    assert not shutdown.is_alive()
    assert lifecycle.read_record(tmp_path, "starting")["status"] == "stopped"
    assert not manager.active_jobs()

def test_restart_checks_legacy_run_id_before_using_resume_paths(tmp_path, monkeypatch):
    legacy = _previous_job(tmp_path)
    del legacy["execution_id"]
    lifecycle.write_record(tmp_path, "previous", legacy)
    monkeypatch.setattr(lifecycle, "processes", lambda: {})
    (tmp_path / "working_models").mkdir()
    (tmp_path / "working_models/other.pt.resume.pt").touch()
    with MetricsLogger(tmp_path / "runs/previous/metrics.jsonl", run_id="other") as logger:
        logger.log("run_end", status="completed", resume_state_path="working_models/other.pt.resume.pt")
    run = registry.read_run_detail(tmp_path, "previous")["run"]
    assert run["status"] == "interrupted" and not run["resumable"]


def test_restart_new_worker_at_final_launch_check(tmp_path, dashboard_reservation, monkeypatch):
    from contextlib import contextmanager

    manager = JobManager(tmp_path, EventBroadcaster())
    guard = suite_queue.launch_guard
    monkeypatch.setattr(lifecycle, "processes", lambda: {42: (42, "first")})

    @contextmanager
    def interleave(expected):
        _previous_job(tmp_path)
        with guard(expected):
            yield

    monkeypatch.setattr(suite_queue, "launch_guard", interleave)
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: pytest.fail("conflicting launch"))
    code, result = manager.start_job({"tool": "train_batch", "reservation": dashboard_reservation})
    assert code == 409 and result["active_run_id"] == "previous"
    assert set(manager.snapshot()) == {"previous"}


def test_restart_resume_preserves_final_owner_result(tmp_path, monkeypatch):
    _previous_job(tmp_path)
    (tmp_path / "working_models").mkdir()
    (tmp_path / "working_models/previous.pt.resume.pt").touch()
    monkeypatch.setattr(lifecycle, "processes", lambda: {})
    manager = JobManager(tmp_path, EventBroadcaster())

    def launch(payload):
        _previous_job(tmp_path, active=False, status="failed", exit_code=17)
        manager._refresh_recovery(force=True)
        return 201, {"run_id": "retry"}

    monkeypatch.setattr(manager, "start_job", launch)
    assert manager.resume_job("previous")[0] == 201
    saved = lifecycle.read_record(tmp_path, "previous")
    assert saved["resumed_as"] == "retry"
    assert saved["status"] == "failed" and saved["exit_code"] == 17
    assert "recovered" not in saved


def test_worker_pause_uses_latest_matching_execution(tmp_path):
    path = tmp_path / "metrics.jsonl"
    record = {"execution_id": "original"}
    with MetricsLogger(path, run_id="previous") as logger:
        logger.log("run_end", status="interrupted", **record)
        assert registry.worker_reported_pause(path, "previous", record)
        logger.log("run_end", status="interrupted", execution_id="other")
        assert not registry.worker_reported_pause(path, "previous", record)
        logger.log("run_end", status="completed", **record)
        assert not registry.worker_reported_pause(path, "previous", record)
