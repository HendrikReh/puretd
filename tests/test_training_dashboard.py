"""Comprehensive tests for the PureTD Grandmaster Training Control Room backend."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import pytest

from tools.dashboard.advisor import build_advisor, calculate_power
from tools.dashboard.registry import (
    build_pipeline,
    compute_l2_footprint,
    parse_metrics_jsonl,
    scan_models,
    scan_runs,
)
from tools.dashboard.runner import ALLOWED_TOOLS, estimate_job
from tools.dashboard.server import create_server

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


def _http_json(url: str, method: str = "GET", body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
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
    yield f"http://127.0.0.1:{port}", srv
    srv.shutdown()
    srv.server_close()
    t.join(timeout=3)


# ---------------------------------------------------------------------------
# 1. Live Ephemeral-Port API Integration Tests (Real Repo Data)
# ---------------------------------------------------------------------------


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

    def _reader():
        req = urllib.request.Request(f"{base}/api/events")
        with urllib.request.urlopen(req, timeout=5) as resp:
            for _ in range(10):
                line = resp.readline().decode("utf-8")
                if not line:
                    break
                received.append(line.strip())
                if "test_ping" in line:
                    break

    t = threading.Thread(target=_reader, daemon=True)
    t.start()
    time.sleep(0.25)
    srv.broadcaster.publish("metric", {"run_id": "test_ping", "data": {"event": "round", "round": 1}})
    t.join(timeout=3)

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


def test_real_safe_job_execution_in_isolated_repo(tmp_path: Path):
    """Run an actual allowlisted `export_bgnv` job via HTTP POST in an isolated temp repo."""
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
        base = f"http://127.0.0.1:{port}"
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


def test_graceful_pause_and_one_click_resume_live(tmp_path: Path):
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
        base = f"http://127.0.0.1:{port}"
        # 1. Start job
        code, start_res = _http_json(
            f"{base}/api/jobs/start",
            method="POST",
            body={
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
        code_res, res_out = _http_json(f"{base}/api/jobs/{run1_id}/resume", method="POST", body={"caffeinate": False})
        assert code_res == 201 and res_out["ok"] is True
        assert res_out["resumed_from"] == run1_id
        assert res_out["resume_kind"] == "exact_state"
        assert "--resume-state" in res_out["argv"]
        run2_id = res_out["run_id"]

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


