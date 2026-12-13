/* ==========================================================================
   PureTD Grandmaster Control Room — SPA Controller & SSE Live Engine
   Zero dependencies, 100% offline local web application.
   ========================================================================== */

(function () {
  "use strict";

  const C = window.Charts;
  const esc = C.escapeHtml;

  // --------------------------------------------------------------------------
  // Application State
  // --------------------------------------------------------------------------

  const state = {
    activeTab: "command",
    track: "cubeful-money",
    system: null,
    models: [],
    modelsSummary: null,
    pipeline: null,
    selectedStageId: null,
    runs: [],
    activeJob: null,
    selectedRunId: null,
    runDetail: null,
    runCache: new Map(), // run_id -> detail payload
    logLines: [],
    advisor: null,
    lineage: null,

    // Models & Pareto view state
    paretoXMode: "est_2ply_ms",
    modelSortKey: "vs_gnubg0_meq",
    modelSortDir: -1,
    diffModelA: "",
    diffModelB: "",
    diffData: null,

    // History view state
    overlayRunIds: new Set(),

    // Composer & Power Calculator state
    lastEstimate: null,
    lastPower: null,
    estimateTimer: null,
    powerTimer: null,
    composerStageId: null,

    // SSE & live render throttling
    sse: null,
    sseReconnectMs: 1500,
    chartRenderScheduled: false,
    logRenderScheduled: false,
    pendingConfirmFn: null,
    stoppingRunId: null,
  };

  // --------------------------------------------------------------------------
  // DOM & Utility Helpers
  // --------------------------------------------------------------------------

  const $ = (id) => document.getElementById(id);

  function toast(msg, kind = "info") {
    const stack = $("toast-stack");
    if (!stack) return;
    const el = document.createElement("div");
    el.className = `toast ${kind}`;
    el.textContent = msg;
    stack.appendChild(el);
    setTimeout(() => {
      el.style.opacity = "0";
      el.style.transition = "opacity 220ms ease";
      setTimeout(() => el.remove(), 240);
    }, 3400);
  }

  async function apiGet(url) {
    const res = await fetch(url, { headers: { Accept: "application/json" } });
    if (!res.ok) {
      const txt = await res.text().catch(() => res.statusText);
      throw new Error(`GET ${url} failed (${res.status}): ${txt}`);
    }
    return res.json();
  }

  async function apiPost(url, body) {
    const res = await fetch(url, {
      method: "POST",
      headers: { "Content-Type": "application/json", Accept: "application/json" },
      body: JSON.stringify(body || {}),
    });
    const data = await res.json().catch(() => ({ ok: false, error: res.statusText }));
    if (!res.ok && data.ok !== false) {
      data.ok = false;
      data.error = data.error || `HTTP ${res.status}`;
    }
    return { status: res.status, data };
  }

  function copyText(text, label = "Copied to clipboard") {
    if (!text) return;
    if (navigator.clipboard && navigator.clipboard.writeText) {
      navigator.clipboard.writeText(text).then(
        () => toast(label, "ok"),
        () => fallbackCopy(text, label)
      );
    } else {
      fallbackCopy(text, label);
    }
  }

  function fallbackCopy(text, label) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.style.position = "fixed";
    ta.style.opacity = "0";
    document.body.appendChild(ta);
    ta.select();
    try {
      document.execCommand("copy");
      toast(label, "ok");
    } catch {
      toast("Copy failed — select and copy manually", "warn");
    }
    ta.remove();
  }

  function fmtDuration(seconds) {
    if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) return "—";
    const s = Math.round(seconds);
    if (s < 60) return `${s}s`;
    const m = Math.floor(s / 60);
    const remS = s % 60;
    if (m < 60) return `${m}m ${String(remS).padStart(2, "0")}s`;
    const h = Math.floor(m / 60);
    const remM = m % 60;
    return `${h}h ${String(remM).padStart(2, "0")}m`;
  }

  function fmtMeq(val, ci = null) {
    if (val === null || val === undefined || !Number.isFinite(val)) return "—";
    const sign = val >= 0 ? "+" : "";
    const base = `${sign}${val.toFixed(1)}`;
    if (Array.isArray(ci) && ci.length === 2 && Number.isFinite(ci[0]) && Number.isFinite(ci[1])) {
      const half = ((ci[1] - ci[0]) / 2).toFixed(1);
      return `${base} ±${half}`;
    }
    return base;
  }

  function fmtL2Class(verdict) {
    const v = String(verdict || "").toLowerCase();
    if (v === "green" || v === "fit" || v === "ok") return { cls: "emerald", bar: "fit", label: "L2 Fit" };
    if (v === "amber" || v === "tight" || v === "warn") return { cls: "amber", bar: "tight", label: "Tight" };
    if (v === "red" || v === "spill" || v === "overflow") return { cls: "rose", bar: "spill", label: "L2 Spill" };
    return { cls: "", bar: "fit", label: verdict || "—" };
  }

  function statusBadgeClass(status) {
    switch (String(status || "").toLowerCase()) {
      case "running":
        return "cyan";
      case "completed":
        return "emerald";
      case "stopping":
      case "interrupted":
      case "gated":
      case "stopped":
        return "amber";
      case "failed":
      case "killed":
        return "rose";
      default:
        return "";
    }
  }

  function resumeKindBadge(kind) {
    switch (String(kind || "").toLowerCase()) {
      case "exact_state":
        return { cls: "emerald", text: "Adam + LR preserved", short: "Adam+LR" };
      case "partial_bank":
        return { cls: "cyan", text: "Partial ExIt bank preserved", short: "Partial Bank" };
      case "checkpoint_only":
        return { cls: "amber", text: "Weights checkpoint", short: "Weights" };
      default:
        return { cls: "emerald", text: "Resumable", short: "Resumable" };
    }
  }

  function openConfirmModal({ title, message, cli, confirmLabel = "Confirm", confirmClass = "btn-emerald", onConfirm }) {
    $("modal-title").textContent = title;
    $("modal-message").textContent = message;
    const cliEl = $("modal-cli");
    if (cli) {
      cliEl.textContent = cli;
      cliEl.style.display = "block";
    } else {
      cliEl.style.display = "none";
    }
    const btn = $("modal-confirm-btn");
    btn.textContent = confirmLabel;
    btn.className = `btn ${confirmClass}`;
    state.pendingConfirmFn = onConfirm;
    $("confirm-modal").classList.add("open");
  }

  function closeConfirmModal() {
    $("confirm-modal").classList.remove("open");
    state.pendingConfirmFn = null;
  }

  // --------------------------------------------------------------------------
  // Initial Data Loading & Refresh
  // --------------------------------------------------------------------------

  async function loadAllData() {
    try {
      const [sys, mods, pipe, runsRes, lineage] = await Promise.all([
        apiGet("/api/system"),
        apiGet("/api/models"),
        apiGet("/api/pipeline"),
        apiGet("/api/runs"),
        apiGet("/api/lineage"),
      ]);

      state.system = sys;
      state.models = (mods && mods.models) || [];
      state.modelsSummary = (mods && mods.summary) || null;
      state.pipeline = pipe;
      state.runs = (runsRes && runsRes.runs) || [];
      state.activeJob = (runsRes && runsRes.active_job) || null;
      state.lineage = lineage;

      // Update badges
      $("badge-models").textContent = String(state.models.length);
      $("badge-runs").textContent = String(state.runs.length);

      // Select focused run for Command Center
      if (state.activeJob && state.activeJob.run_id) {
        state.selectedRunId = state.activeJob.run_id;
      } else if (!state.selectedRunId || !state.runs.some((r) => r.run_id === state.selectedRunId)) {
        state.selectedRunId = state.runs.length ? state.runs[0].run_id : null;
      }

      // Auto-seed overlay selection with up to 3 runs
      if (state.overlayRunIds.size === 0 && state.runs.length) {
        state.runs
          .filter((r) => r.status !== "log_only")
          .slice(0, 3)
          .forEach((r) => state.overlayRunIds.add(r.run_id));
      }

      // Populate checkpoint dropdowns once models arrive
      populateModelSelects();

      // Default Diff Model A & B (prefer 5L experimental vs 4L prod)
      if (!state.diffModelA && state.models.length >= 2) {
        const exp5l = state.models.find((m) => m.name.includes("cubeful_money_768_768"));
        const prod4l = state.models.find((m) => m.category === "production" && m.name.includes("cubeful_money_512_512_256_256"));
        state.diffModelA = (exp5l || state.models[0]).path;
        state.diffModelB = (prod4l || state.models[1]).path;
        $("diff-select-a").value = state.diffModelA;
        $("diff-select-b").value = state.diffModelB;
      }

      renderTopRibbon();
      renderSystemTab();
      renderPipelineTab();
      renderModelsTab();
      renderHistoryTable();

      // Load focused run detail, advisor, diff, estimate & power in parallel
      await Promise.all([
        loadSelectedRunDetail(),
        loadAdvisor(),
        state.diffModelA && state.diffModelB ? loadModelDiff() : Promise.resolve(),
      ]);

      scheduleEstimate(0);
      schedulePower(0);
      renderOverlayChart();
      renderLineage();
    } catch (err) {
      console.error(err);
      toast(`Failed to load dashboard state: ${err.message}`, "err");
    }
  }

  async function loadSelectedRunDetail() {
    populateRunSelector();
    if (!state.selectedRunId) {
      state.runDetail = null;
      state.logLines = [];
      renderCommandCenter();
      return;
    }
    try {
      const detail = await apiGet(`/api/runs/${encodeURIComponent(state.selectedRunId)}`);
      state.runDetail = detail;
      state.runCache.set(state.selectedRunId, detail);
      state.logLines = Array.isArray(detail.log_tail) ? [...detail.log_tail] : [];
      renderCommandCenter();
    } catch (err) {
      console.warn("Failed to load run detail:", err);
      state.runDetail = null;
      renderCommandCenter();
    }
  }

  async function loadAdvisor() {
    try {
      const q = new URLSearchParams({ track: state.track });
      if (state.selectedRunId) q.set("run_id", state.selectedRunId);
      state.advisor = await apiGet(`/api/advisor?${q.toString()}`);
      renderAdvisorViews();
    } catch (err) {
      console.warn("Failed to load advisor:", err);
    }
  }

  // --------------------------------------------------------------------------
  // Top Ribbon & Hardware Readiness
  // --------------------------------------------------------------------------

  function renderTopRibbon() {
    const sys = state.system;
    if (sys) {
      const branch = sys.git_branch || "main";
      const commit = sys.git_commit ? ` @ ${sys.git_commit.slice(0, 7)}` : "";
      $("repo-branch-pill").textContent = `${branch}${commit}`;

      const checks = sys.checks || {};
      const setPill = (id, ok, txt) => {
        const el = $(id);
        if (!el) return;
        el.textContent = txt;
        el.className = `hw-pill ${ok ? "ok" : "missing"}`;
      };
      const l2Bud = sys.l2_budget_mb || 16.0;
      setPill("pill-l2", true, `L2 ${l2Bud.toFixed(0)}MB`);
      setPill("pill-neon", Boolean(checks.libpuretd_neon && checks.libpuretd_neon.ok), checks.libpuretd_neon && checks.libpuretd_neon.ok ? "NEON OK" : "NEON ✕");
      setPill("pill-mlx", Boolean(checks.mlx && checks.mlx.ok), checks.mlx && checks.mlx.ok ? "MLX GPU" : "MLX ✕");
    }

    const job = state.activeJob;
    const pill = $("active-job-pill");
    const dot = $("job-pill-dot");
    const stageEl = $("job-pill-stage");
    const statEl = $("job-pill-stat");
    const stopBtn = $("ribbon-stop-btn");
    const forceBtn = $("ribbon-force-btn");

    if (job && job.active) {
      const isStopping = job.status === "stopping" || state.stoppingRunId === job.run_id;
      pill.classList.add("running");
      dot.className = `status-dot ${isStopping ? "warn" : "live"}`;
      stageEl.textContent = job.stage_id || job.tool || job.run_id;
      if (isStopping) {
        statEl.textContent = "Flushing interrupt checkpoint…";
        stopBtn.innerHTML = `<span class="spinner"></span> Saving checkpoint…`;
        stopBtn.disabled = true;
        stopBtn.style.display = "inline-flex";
        forceBtn.style.display = "inline-flex";
      } else {
        const parts = [];
        if (Number.isFinite(job.ep_per_sec) && job.ep_per_sec > 0) parts.push(`${C.fmtCompact(job.ep_per_sec)} ep/s`);
        if (Number.isFinite(job.progress_pct)) parts.push(`${job.progress_pct.toFixed(1)}%`);
        if (Number.isFinite(job.elapsed_s)) parts.push(fmtDuration(job.elapsed_s));
        if (Number.isFinite(job.eta_s) && job.eta_s > 0) parts.push(`ETA ${fmtDuration(job.eta_s)}`);
        statEl.textContent = parts.join(" · ") || "Running…";
        stopBtn.textContent = "Save & Pause";
        stopBtn.disabled = false;
        stopBtn.style.display = "inline-flex";
        forceBtn.style.display = "none";
      }
    } else {
      state.stoppingRunId = null;
      pill.classList.remove("running");
      dot.className = "status-dot";
      stageEl.textContent = "Idle — No Active Job";
      statEl.textContent = state.runs.length ? `Latest: ${state.runs[0].run_id}` : "Ready on M4 Pro";
      stopBtn.textContent = "Save & Pause";
      stopBtn.disabled = false;
      stopBtn.style.display = "none";
      forceBtn.style.display = "none";
    }
  }

  // --------------------------------------------------------------------------
  // Tab 1 — Command Center (Live Status & Progress)
  // --------------------------------------------------------------------------

  function populateRunSelector() {
    const sel = $("command-run-select");
    if (!sel) return;
    if (!state.runs.length) {
      sel.innerHTML = `<option value="">No recorded runs yet</option>`;
      return;
    }
    sel.innerHTML = state.runs
      .map((r) => {
        const tag = r.active ? "● LIVE " : "";
        const label = `${tag}${r.run_id} (${r.tool}${r.arch_label ? " · " + r.arch_label : ""}) [${r.status}]`;
        return `<option value="${esc(r.run_id)}" ${r.run_id === state.selectedRunId ? "selected" : ""}>${esc(label)}</option>`;
      })
      .join("");
  }

  function renderCommandCenter() {
    const hasActive = Boolean(state.activeJob && state.activeJob.active);
    const hero = $("idle-hero");
    const heroResumeBtn = $("hero-resume-btn");
    if (hero) {
      hero.style.display = hasActive ? "none" : "flex";
      if (!hasActive) {
        const resumableRun = state.runs.find((r) => r.resumable && !r.active);
        const latest = state.runs[0];
        if (resumableRun && heroResumeBtn) {
          heroResumeBtn.style.display = "inline-flex";
          heroResumeBtn.textContent = `Resume ${resumableRun.run_id}`;
          heroResumeBtn.dataset.resumeId = resumableRun.run_id;
        } else if (heroResumeBtn) {
          heroResumeBtn.style.display = "none";
        }
        if (latest) {
          $("idle-hero-title").textContent = `Idle — Latest Run: ${latest.run_id} (${latest.status})`;
          $("idle-hero-desc").textContent = resumableRun && resumableRun.resume_note
            ? `${resumableRun.resume_note}. One-click resume restores exact progress without losing work.`
            : `Showing telemetry for ${latest.tool}${latest.arch_label ? " " + latest.arch_label : ""}. Launch the next Grandmaster phase or open the Run Composer to steer training.`;
        } else {
          $("idle-hero-title").textContent = "Control Room Ready — Apple Silicon M4 Pro";
          $("idle-hero-desc").textContent = "No training runs recorded in runs/ yet. Start Phase 0 (5L→4L DAgger + Polish), run the Rust ExIt 2-ply/VR labeler, or craft a custom run in the Composer.";
        }
      }
    }

    const run = (state.runDetail && state.runDetail.run) || state.runs.find((r) => r.run_id === state.selectedRunId) || null;
    const series = (state.runDetail && state.runDetail.series) || [];

    // Status header badges
    const statusBadge = $("cmd-run-status-badge");
    const archBadge = $("cmd-run-arch-badge");
    const resumedBadge = $("cmd-resumed-from-badge");
    const cmdStop = $("cmd-stop-btn");
    const cmdForce = $("cmd-force-btn");
    const metaEl = $("cmd-run-meta");
    const resumeBanner = $("cmd-resume-banner");

    if (run) {
      const isStopping = run.active && (run.status === "stopping" || state.stoppingRunId === run.run_id);
      statusBadge.textContent = isStopping ? "stopping" : run.status || "—";
      statusBadge.className = `badge ${statusBadgeClass(isStopping ? "stopping" : run.status)}`;
      if (run.arch_label) {
        archBadge.textContent = run.arch_label;
        archBadge.style.display = "inline-flex";
      } else {
        archBadge.style.display = "none";
      }
      if (run.resumed_from) {
        resumedBadge.textContent = `resumed ← ${run.resumed_from}`;
        resumedBadge.style.display = "inline-flex";
      } else {
        resumedBadge.style.display = "none";
      }
      metaEl.textContent = [run.started_at ? `started ${run.started_at.replace("T", " ").slice(0, 19)}` : "", run.save_path ? `→ ${run.save_path}` : ""]
        .filter(Boolean)
        .join(" · ");

      if (run.active) {
        if (isStopping) {
          cmdStop.innerHTML = `<span class="spinner"></span> Saving checkpoint…`;
          cmdStop.disabled = true;
          cmdStop.style.display = "inline-flex";
          cmdForce.style.display = "inline-flex";
        } else {
          cmdStop.textContent = "Save & Pause";
          cmdStop.disabled = false;
          cmdStop.style.display = "inline-flex";
          cmdForce.style.display = "none";
        }
      } else {
        cmdStop.textContent = "Save & Pause";
        cmdStop.disabled = false;
        cmdStop.style.display = "none";
        cmdForce.style.display = "none";
      }

      if (run.resumable && !run.active && resumeBanner) {
        const rk = resumeKindBadge(run.resume_kind);
        $("cmd-resume-title").textContent = `${run.run_id} (${run.status}) — Ready for Seamless Resume`;
        const rb = $("cmd-resume-badge");
        rb.textContent = rk.text;
        rb.className = `badge ${rk.cls}`;
        const fallbackNote = Number.isFinite(run.episodes_done)
          ? `Saved at ${C.fmtCompact(run.episodes_done)} eps${Number.isFinite(run.episodes_remaining) ? ` (${C.fmtCompact(run.episodes_remaining)} remaining)` : ""}`
          : run.resume_state_path || "Saved state ready";
        $("cmd-resume-note").textContent = run.resume_note || fallbackNote;
        $("cmd-resume-btn").dataset.resumeId = run.run_id;
        $("cmd-resume-copy-btn").dataset.resumeCmd = run.resume_command || "";
        $("cmd-resume-copy-btn").style.display = run.resume_command ? "inline-flex" : "none";
        resumeBanner.style.display = "flex";
      } else if (resumeBanner) {
        resumeBanner.style.display = "none";
      }
    } else {
      statusBadge.textContent = "idle";
      statusBadge.className = "badge";
      archBadge.style.display = "none";
      if (resumedBadge) resumedBadge.style.display = "none";
      metaEl.textContent = "";
      cmdStop.style.display = "none";
      cmdForce.style.display = "none";
      if (resumeBanner) resumeBanner.style.display = "none";
    }

    // KPI Cards
    $("kpi-tool-badge").textContent = run ? run.tool || "—" : "—";
    $("kpi-stage").textContent = run ? run.stage_id || run.tool || run.run_id : "No Active Run";
    $("kpi-device").textContent = run ? `device: ${run.device || "auto"}` : "device: M4 Pro";
    $("kpi-elapsed").textContent = run ? fmtDuration(run.elapsed_s) : "00:00";

    const pct = run && Number.isFinite(run.progress_pct) ? Math.max(0, Math.min(100, run.progress_pct)) : 0;
    $("kpi-pct").textContent = run ? `${pct.toFixed(1)}%` : "0%";
    const pb = $("kpi-progress-bar");
    pb.style.width = `${pct}%`;
    pb.className = `progress-fill ${run && run.status === "completed" ? "emerald" : run && run.status === "failed" ? "rose" : ""}`;

    if (run && Number.isFinite(run.episodes) && run.episodes > 0) {
      $("kpi-episodes").textContent = `${C.fmtCompact(run.episodes)} / ${run.total_episodes ? C.fmtCompact(run.total_episodes) : "?"}`;
    } else if (run && Number.isFinite(run.items) && run.items > 0) {
      $("kpi-episodes").textContent = `${C.fmtCompact(run.items)} / ${run.total_items ? C.fmtCompact(run.total_items) : "?"}`;
    } else {
      $("kpi-episodes").textContent = "—";
    }

    $("kpi-round").textContent =
      run && run.current_round != null
        ? `Round ${run.current_round}${run.total_rounds ? "/" + run.total_rounds : ""}`
        : run && run.phase
          ? `Phase: ${run.phase}`
          : "Round —";
    $("kpi-eta").textContent = run && Number.isFinite(run.eta_s) && run.eta_s > 0 ? `ETA ${fmtDuration(run.eta_s)}` : run && run.status === "completed" ? "Completed" : "ETA —";

    // Throughput
    $("kpi-backend").textContent = run && run.collector_backend ? run.collector_backend : "neon";
    $("kpi-backend").className = `badge ${run && run.collector_backend === "python" ? "rose" : "cyan"}`;
    const rateUnit = run && run.tool === "label_bank" ? "pos/s" : "ep/s";
    $("kpi-eps").textContent = run && Number.isFinite(run.ep_per_sec) && run.ep_per_sec > 0 ? `${C.fmtCompact(run.ep_per_sec)} ${rateUnit}` : "—";
    $("kpi-pool").textContent = run && Number.isFinite(run.pool_size) ? `Pool ${C.fmtCompact(run.pool_size)}` : "Pool —";
    $("kpi-gamelen").textContent = run && Number.isFinite(run.avg_game_len) ? `Len ${run.avg_game_len.toFixed(1)}` : "Len —";

    // Loss & LR
    $("kpi-loss").textContent = run && Number.isFinite(run.loss) ? C.fmtSci(run.loss) : "—";
    $("kpi-val-loss").textContent = run && Number.isFinite(run.val_loss) ? `val ${C.fmtSci(run.val_loss)}` : "";
    $("kpi-lr").textContent = run && Number.isFinite(run.lr) ? C.fmtSci(run.lr) : "—";
    $("kpi-overlong").textContent =
      run && Number.isFinite(run.discarded_overlong) && run.discarded_overlong > 0 ? `overlong: ${run.discarded_overlong}` : "";

    // Bottleneck Split
    const cs = run && Number.isFinite(run.collect_s) ? run.collect_s : null;
    const ts = run && Number.isFinite(run.train_s) ? run.train_s : null;
    let cPct = run && Number.isFinite(run.collect_pct) ? run.collect_pct : null;
    if (cPct === null && cs !== null && ts !== null && cs + ts > 0) {
      cPct = (cs / (cs + ts)) * 100;
    }
    if (cPct !== null) {
      const clamped = Math.max(0, Math.min(100, cPct));
      const tPct = 100 - clamped;
      $("kpi-collect-pct").textContent = `${clamped.toFixed(0)}% / ${tPct.toFixed(0)}%`;
      $("bn-bar-collect").style.width = `${clamped}%`;
      $("bn-bar-train").style.width = `${tPct}%`;
      $("kpi-bottleneck-label").textContent = clamped >= 65 ? "CPU Collect Bound" : clamped <= 35 ? "GPU Train Bound" : "Balanced";
      $("kpi-collect-s").textContent = cs !== null ? `NEON ${cs.toFixed(2)}s` : `NEON ${clamped.toFixed(0)}%`;
      $("kpi-train-s").textContent = ts !== null ? `MLX ${ts.toFixed(2)}s` : `MLX ${tPct.toFixed(0)}%`;
    } else {
      $("kpi-collect-pct").textContent = "—";
      $("bn-bar-collect").style.width = "50%";
      $("bn-bar-train").style.width = "50%";
      $("kpi-bottleneck-label").textContent = "—";
      $("kpi-collect-s").textContent = "NEON —";
      $("kpi-train-s").textContent = "MLX —";
    }

    // Charts (only draw SVG if Command tab is visible)
    if (state.activeTab === "command") {
      renderCommandCharts(series);
    }

    // Checkpoints & Evals sidebar
    renderRunArtifacts();

    // Terminal log viewer
    renderLogTerminal();
  }

  function renderCommandCharts(series) {
    const useLog = Boolean($("chk-loss-log") && $("chk-loss-log").checked);
    const secMode = ($("throughput-secondary-mode") && $("throughput-secondary-mode").value) || "pool_size";

    const xAcc = (d, i) => (Number.isFinite(d.episodes) && d.episodes > 0 ? d.episodes : Number.isFinite(d.round) ? d.round : Number.isFinite(d.epoch) ? d.epoch : i + 1);
    const xLabelFn = (d, i) => {
      if (Number.isFinite(d.round)) return `Round ${d.round}${d.episodes ? " · " + C.fmtCompact(d.episodes) + " eps" : ""}`;
      if (Number.isFinite(d.epoch)) return `Epoch ${d.epoch}`;
      return `Step ${i + 1}`;
    };

    C.renderDualLineChart($("chart-loss-lr"), {
      data: series,
      height: 240,
      xAccessor: xAcc,
      tooltipTitle: xLabelFn,
      leftSeries: { label: "Train Loss", accessor: (d) => d.loss, color: C.PALETTE.cyan, format: C.fmtSci, logScale: useLog },
      leftSecondary: { label: "Val Loss", accessor: (d) => d.val_loss, color: C.PALETTE.emerald, format: C.fmtSci },
      rightSeries: { label: "Learning Rate", accessor: (d) => d.lr, color: C.PALETTE.amber, format: C.fmtSci, dashed: true, logScale: true },
      extraTooltipRows: (d) => (Number.isFinite(d.ep_per_sec) ? [{ label: "Throughput", value: `${C.fmtCompact(d.ep_per_sec)} ep/s` }] : []),
    });

    C.renderDualLineChart($("chart-throughput"), {
      data: series,
      height: 215,
      xAccessor: xAcc,
      tooltipTitle: xLabelFn,
      leftSeries: { label: "Throughput (ep/s)", accessor: (d) => d.ep_per_sec, color: C.PALETTE.emerald, format: (v) => `${C.fmtCompact(v)} ep/s`, zeroFloor: true },
      rightSeries:
        secMode === "avg_game_len"
          ? { label: "Avg Game Len", accessor: (d) => d.avg_game_len, color: C.PALETTE.violet, format: (v) => `${Number(v).toFixed(1)} ply` }
          : { label: "Pool Size", accessor: (d) => d.pool_size, color: C.PALETTE.violet, format: C.fmtCompact },
    });

    C.renderStackedBarChart($("chart-collect-train"), {
      data: series,
      height: 215,
    });
  }

  function renderRunArtifacts() {
    const el = $("command-artifacts-list");
    const ckpts = (state.runDetail && state.runDetail.checkpoints) || [];
    const evals = (state.runDetail && state.runDetail.evals) || [];
    $("cmd-ckpt-count").textContent = String(ckpts.length + evals.length);

    if (!ckpts.length && !evals.length) {
      el.innerHTML = `<div class="card-subtitle">No checkpoints or eval events recorded for this run yet.</div>`;
      return;
    }

    const parts = [];
    evals.slice(-4).reverse().forEach((ev) => {
      const ci = Number.isFinite(ev.ci_lo) && Number.isFinite(ev.ci_hi) ? `[${ev.ci_lo >= 0 ? "+" : ""}${ev.ci_lo.toFixed(1)}, ${ev.ci_hi >= 0 ? "+" : ""}${ev.ci_hi.toFixed(1)}]` : "";
      parts.push(`
        <div class="env-tile">
          <div class="env-tile-head">
            <span class="badge emerald">VR EVAL</span>
            <span class="mono" style="color:var(--emerald);font-weight:650">${ev.mean_meq >= 0 ? "+" : ""}${Number(ev.mean_meq).toFixed(2)} mEq</span>
          </div>
          <div class="env-tile-detail">${esc(ci)} · ${C.fmtCompact(ev.games || (ev.pairs ? ev.pairs * 2 : 0))} games</div>
        </div>
      `);
    });
    ckpts.slice(-6).reverse().forEach((ck) => {
      parts.push(`
        <div class="env-tile">
          <div class="env-tile-head">
            <span class="badge cyan">CKPT</span>
            <span class="mono card-subtitle">${ck.episodes ? C.fmtCompact(ck.episodes) + " eps" : ck.round != null ? "R" + ck.round : ""}</span>
          </div>
          <div class="env-tile-detail">${esc(ck.path || "")}</div>
        </div>
      `);
    });
    el.innerHTML = parts.join("");
  }

  function classifyLogLine(line) {
    const l = String(line || "");
    if (/error|traceback|exception|nan|fatal/i.test(l)) return "err";
    if (/warn|spill|fallback|slow/i.test(l)) return "warn";
    if (/saved|checkpoint|eval|promoted|mean=/i.test(l)) return "ckpt";
    if (/round|epoch|starting|mlx|neon/i.test(l)) return "info";
    return "";
  }

  function scheduleLogTerminalRender() {
    if (state.logRenderScheduled) return;
    state.logRenderScheduled = true;
    const flush = () => {
      state.logRenderScheduled = false;
      renderLogTerminal();
    };
    if (typeof window.requestAnimationFrame === "function") {
      window.requestAnimationFrame(flush);
    } else {
      setTimeout(flush, 32);
    }
  }

  function renderLogTerminal() {
    const term = $("log-terminal");
    if (!term) return;
    const filter = ($("log-filter-input") && $("log-filter-input").value.trim().toLowerCase()) || "";
    const filtered = filter ? state.logLines.filter((l) => l.toLowerCase().includes(filter)) : state.logLines;
    $("log-line-count").textContent = `${filtered.length} lines`;

    if (!filtered.length) {
      term.innerHTML = `<div class="log-line muted">${filter ? "No log lines match filter." : "No log output captured yet for this run."}</div>`;
      return;
    }

    const slice = filtered.slice(-600);
    term.innerHTML = slice.map((line) => `<div class="log-line ${classifyLogLine(line)}">${esc(line)}</div>`).join("");
    if ($("log-autoscroll") && $("log-autoscroll").checked) {
      term.scrollTop = term.scrollHeight;
    }
  }

  // --------------------------------------------------------------------------
  // Tab 2 — Grandmaster Pipeline (Interactive DAG)
  // --------------------------------------------------------------------------

  function getActivePipelineTrack() {
    if (!state.pipeline || !state.pipeline.tracks) return null;
    return state.pipeline.tracks[state.track] || Object.values(state.pipeline.tracks)[0] || null;
  }

  function renderPipelineTab() {
    const trackObj = getActivePipelineTrack();
    if (!trackObj) return;

    const badge = $("pipe-track-badge");
    badge.textContent = trackObj.label || state.track;
    badge.className = `badge ${state.track.includes("prob5") ? "violet" : "cyan"}`;
    $("pipe-inc-4l").textContent = trackObj.incumbent_4l || "—";
    $("pipe-inc-5l").textContent = trackObj.incumbent_5l || "—";
    $("pipe-gm-target").textContent = trackObj.target_gm_pr || "—";
    $("pipe-sgm-target").textContent = trackObj.target_sgm_pr || "—";

    const stages = trackObj.stages || [];
    if (!state.selectedStageId || !stages.some((s) => s.id === state.selectedStageId)) {
      const preferred = stages.find((s) => s.status === "running") || stages.find((s) => s.status === "not_started") || stages[0];
      state.selectedStageId = preferred ? preferred.id : null;
    }

    if (state.activeTab === "pipeline") {
      C.renderPipelineDag($("pipeline-dag-canvas"), {
        stages,
        edges: trackObj.edges || [],
        selectedId: state.selectedStageId,
        onSelectStage: (stage) => {
          state.selectedStageId = stage.id;
          renderPipelineTab();
        },
      });
    }

    const selected = stages.find((s) => s.id === state.selectedStageId);
    renderStageInspector(selected);
  }

  function renderStageInspector(stage) {
    if (!stage) return;
    $("insp-title").textContent = stage.title || stage.id;
    $("insp-phase").textContent = `${stage.phase || ""} · Stage ID: ${stage.id}`;
    const stBadge = $("insp-status");
    stBadge.textContent = stage.status || "not_started";
    stBadge.className = `badge ${statusBadgeClass(stage.status)}`;

    const gatesHtml = (stage.gate_criteria || [])
      .map((g) => `<li><span class="gate-bullet">›</span><span>${esc(g)}</span></li>`)
      .join("");

    const matchedRun = stage.matched_run_id ? state.runs.find((r) => r.run_id === stage.matched_run_id) : null;
    const isStageResumable = Boolean(stage.matched_run_resumable || (matchedRun && matchedRun.resumable && !matchedRun.active));
    const stageResumeKind = stage.resume_kind || (matchedRun && matchedRun.resume_kind);
    const stageResumeNote = stage.resume_note || (matchedRun && matchedRun.resume_note);
    const rk = resumeKindBadge(stageResumeKind);

    $("insp-body").innerHTML = `
      <p style="margin:0;color:var(--text-secondary);font-size:12.5px">${esc(stage.description || "")}</p>

      ${
        isStageResumable && stage.matched_run_id
          ? `<div class="resume-banner" style="padding:10px 12px">
               <div class="resume-banner-meta">
                 <div class="resume-banner-title">
                   <span>Paused Run Available</span>
                   <span class="badge ${rk.cls}">${esc(rk.text)}</span>
                 </div>
                 <div class="resume-banner-sub">${esc(stageResumeNote || stage.matched_run_id)}</div>
               </div>
               <button type="button" class="btn btn-sm btn-emerald" id="insp-resume-btn">Resume Stage</button>
             </div>`
          : ""
      }

      <dl class="inspector-kv">
        <dt>M4 Pro Estimate</dt>
        <dd class="mono" style="color:var(--cyan)">${esc(stage.est_label || (Number.isFinite(stage.est_wall_clock_hours) ? `~${stage.est_wall_clock_hours}h` : "—"))}</dd>
        <dt>Parent Artifact</dt>
        <dd class="mono">${esc(stage.parent_artifact || "None (root / pre-flight)")}</dd>
        <dt>Target Output</dt>
        <dd class="mono">
          ${esc(stage.output_artifact || "—")}
          ${stage.output_exists ? '<span class="badge emerald" style="margin-left:6px">EXISTS</span>' : ""}
        </dd>
        <dt>Depends On</dt>
        <dd class="mono">${stage.depends_on && stage.depends_on.length ? esc(stage.depends_on.join(", ")) : "None"}</dd>
        ${
          stage.matched_run_id
            ? `<dt>Matched Run</dt><dd><button type="button" class="btn btn-xs btn-ghost mono" id="insp-open-run">${esc(stage.matched_run_id)} →</button></dd>`
            : ""
        }
      </dl>

      ${
        gatesHtml
          ? `<div>
              <div class="section-label">Promotion Gate Thresholds</div>
              <ul class="gate-list">${gatesHtml}</ul>
            </div>`
          : ""
      }

      <div>
        <div class="section-label">Exact CLI Command</div>
        <div class="cli-box">${esc(stage.command || "# Configured via Composer")}</div>
      </div>

      <div class="row-between">
        <div class="row-gap">
          <button type="button" class="btn btn-sm" id="insp-copy-cmd">Copy CLI</button>
          <button type="button" class="btn btn-sm btn-primary" id="insp-prefill-btn">Prefill in Composer</button>
        </div>
        <button type="button" class="btn btn-sm btn-emerald" id="insp-run-now-btn" ${stage.composer_preset ? "" : "disabled"}>Run Stage Now</button>
      </div>
    `;

    const openRunBtn = $("insp-open-run");
    if (openRunBtn && stage.matched_run_id) {
      openRunBtn.addEventListener("click", () => {
        state.selectedRunId = stage.matched_run_id;
        switchTab("command");
        loadSelectedRunDetail();
      });
    }
    const inspResumeBtn = $("insp-resume-btn");
    if (inspResumeBtn && stage.matched_run_id) {
      inspResumeBtn.addEventListener("click", () => resumeRun(stage.matched_run_id));
    }

    $("insp-copy-cmd").addEventListener("click", () => copyText(stage.command || "", "Stage CLI copied"));
    $("insp-prefill-btn").addEventListener("click", () => {
      if (stage.composer_preset) {
        applyPayloadToComposer({ ...stage.composer_preset, stage_id: stage.id });
      }
      switchTab("composer");
    });
    $("insp-run-now-btn").addEventListener("click", () => {
      if (!stage.composer_preset) return;
      const payload = { ...stage.composer_preset, stage_id: stage.id, caffeinate: true };
      openConfirmModal({
        title: `Run Stage: ${stage.title}`,
        message: `Launch this Grandmaster pipeline stage immediately on M4 Pro? Estimated wall-clock: ${stage.est_label || "—"}.`,
        cli: stage.command,
        confirmLabel: "Start Job Now",
        onConfirm: () => startJobPayload(payload),
      });
    });
  }

  // --------------------------------------------------------------------------
  // Tab 3 — Steering Advisor, Composer & Power Calculator
  // --------------------------------------------------------------------------

  function fmtInlineCode(str) {
    return esc(str).replace(/`([^`]+)`/g, '<code style="background:rgba(56,189,248,0.1);padding:1px 4px;border-radius:3px;color:#bae6fd">$1</code>');
  }

  function renderInsightCardHtml(item, idx, compact = false) {
    const sev = String(item.severity || "opportunity").toLowerCase();
    const badgeCls = sev === "critical" ? "rose" : sev === "warning" ? "amber" : sev === "healthy" ? "emerald" : "cyan";
    let evHtml = "";
    if (Array.isArray(item.evidence)) {
      evHtml = `<div class="insight-evidence">${item.evidence.map((e) => `<span class="badge">${esc(e)}</span>`).join("")}</div>`;
    } else if (item.evidence && typeof item.evidence === "object") {
      evHtml = `<div class="insight-evidence">${Object.entries(item.evidence)
        .map(([k, v]) => `<span class="badge">${esc(k)}: ${esc(v)}</span>`)
        .join("")}</div>`;
    } else if (item.evidence) {
      evHtml = `<p class="insight-why">${fmtInlineCode(item.evidence)}</p>`;
    }

    const ra = item.resume_action;
    const raBadge = ra ? resumeKindBadge(ra.resume_kind) : null;

    return `
      <div class="insight-card ${esc(sev)}">
        <div class="insight-head">
          <div class="insight-title">${fmtInlineCode(item.title)}</div>
          <div class="row-gap" style="gap:5px">
            ${raBadge ? `<span class="badge ${raBadge.cls}">${esc(raBadge.text)}</span>` : ""}
            <span class="badge ${badgeCls}">${esc(sev.toUpperCase())}</span>
          </div>
        </div>
        ${evHtml}
        ${item.recommendation ? `<div class="insight-action">${fmtInlineCode(item.recommendation)}</div>` : ""}
        ${
          ra || item.composer_action || item.power_action
            ? `<div class="row-gap" style="justify-content:flex-end;margin-top:2px">
                ${
                  ra
                    ? `<button type="button" class="btn btn-xs btn-emerald" data-adv-resume="${idx}">${esc(
                        ra.label || "Resume Run"
                      )}</button>`
                    : ""
                }
                ${
                  item.power_action
                    ? `<button type="button" class="btn btn-xs" data-adv-power="${idx}">Open Power Calc</button>`
                    : ""
                }
                ${
                  item.composer_action
                    ? `<button type="button" class="btn btn-xs btn-primary" data-adv-apply="${idx}">${esc(
                        item.composer_action.label || "Apply to Composer"
                      )}</button>`
                    : ""
                }
              </div>`
            : ""
        }
      </div>
    `;
  }

  function wireAdvisorButtons(container, items) {
    container.querySelectorAll("[data-adv-resume]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-adv-resume"));
        const item = items[idx];
        if (item && item.resume_action && item.resume_action.run_id) {
          resumeRun(item.resume_action.run_id);
        }
      });
    });
    container.querySelectorAll("[data-adv-apply]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-adv-apply"));
        const item = items[idx];
        if (item && item.composer_action && item.composer_action.payload) {
          applyPayloadToComposer(item.composer_action.payload);
          switchTab("composer");
          toast(`Applied "${item.title}" to Composer`, "ok");
        }
      });
    });
    container.querySelectorAll("[data-adv-power]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-adv-power"));
        const item = items[idx];
        if (item && item.power_action) {
          const pa = item.power_action;
          if (pa.matchup) $("pwr-matchup").value = pa.matchup;
          if (pa.target_ci_meq) {
            $("pwr-target-ci").value = pa.target_ci_meq;
            $("pwr-ci-readout").textContent = `±${Number(pa.target_ci_meq).toFixed(2)}`;
            $("pwr-pairs").value = "";
          }
          if (pa.pairs) $("pwr-pairs").value = pa.pairs;
          switchTab("composer");
          schedulePower(0);
          $("power-card").scrollIntoView({ behavior: "smooth", block: "center" });
        }
      });
    });
  }

  function renderAdvisorViews() {
    const adv = state.advisor;
    const items = (adv && adv.items) || [];
    const sum = (adv && adv.summary) || { critical: 0, warning: 0, opportunity: 0, healthy: 0 };

    // Update nav tab badge
    const navBadge = $("badge-advisor");
    const alertCount = (sum.critical || 0) + (sum.warning || 0);
    navBadge.textContent = String(alertCount > 0 ? alertCount : items.length);
    navBadge.className = `tab-badge ${sum.critical > 0 ? "crit" : sum.warning > 0 ? "warn" : ""}`;

    // Summary pills in Composer tab
    const pillsEl = $("advisor-summary-pills");
    if (pillsEl) {
      pillsEl.innerHTML = [
        sum.critical ? `<span class="badge rose">${sum.critical} Critical</span>` : "",
        sum.warning ? `<span class="badge amber">${sum.warning} Warning</span>` : "",
        sum.opportunity ? `<span class="badge cyan">${sum.opportunity} Opportunity</span>` : "",
        sum.healthy ? `<span class="badge emerald">${sum.healthy} Healthy</span>` : "",
      ]
        .filter(Boolean)
        .join("");
    }

    // Full advisor feed (Tab 3)
    const feedEl = $("advisor-feed");
    if (feedEl) {
      if (!items.length) {
        feedEl.innerHTML = `<div class="alert-strip ok">All systems nominal — no steering issues detected.</div>`;
      } else {
        feedEl.innerHTML = items.map((it, idx) => renderInsightCardHtml(it, idx, false)).join("");
        wireAdvisorButtons(feedEl, items);
      }
    }

    // Guardrails footer
    const grEl = $("advisor-guardrails");
    if (grEl) {
      const gr = (adv && adv.guardrails) || [];
      grEl.innerHTML = gr.length
        ? `<div class="section-label">PureTD Steering Guardrails</div><ul class="gate-list">${gr
            .map((g) => `<li><span class="gate-bullet">!</span><span>${fmtInlineCode(g)}</span></li>`)
            .join("")}</ul>`
        : "";
    }

    // Top Steering Insights sidebar (Tab 1 Command Center)
    const cmdList = $("command-insights-list");
    if (cmdList) {
      const top = items.slice(0, 4);
      if (!top.length) {
        cmdList.innerHTML = `<div class="card-subtitle">No active steering alerts.</div>`;
      } else {
        cmdList.innerHTML = top.map((it, idx) => renderInsightCardHtml(it, idx, true)).join("");
        wireAdvisorButtons(cmdList, top);
      }
    }
  }

  // Composer dropdown population & section visibility
  function populateModelSelects() {
    const models = state.models || [];
    const optHtml = (includeNone = true) => {
      const rows = includeNone ? [`<option value="">(None / Fresh Init)</option>`] : [];
      models.forEach((m) => {
        const eq = m.benchmarks && Number.isFinite(m.benchmarks.vs_gnubg0_meq) ? ` [${m.benchmarks.vs_gnubg0_meq >= 0 ? "+" : ""}${m.benchmarks.vs_gnubg0_meq.toFixed(1)} mEq]` : "";
        rows.push(`<option value="${esc(m.path)}">${esc(m.name)} (${esc(m.arch_label)})${esc(eq)}</option>`);
      });
      return rows.join("");
    };

    const setPreserving = (id, html, fallbackVal = null) => {
      const el = $(id);
      if (!el) return;
      const prev = el.value;
      el.innerHTML = html;
      if (prev && Array.from(el.options).some((o) => o.value === prev)) {
        el.value = prev;
      } else if (fallbackVal && Array.from(el.options).some((o) => o.value === fallbackVal)) {
        el.value = fallbackVal;
      }
    };

    const prodCubeful = (models.find((m) => m.category === "production" && m.name.includes("cubeful_money_512_512_256_256")) || models[0] || {}).path || "";
    const exp5l = (models.find((m) => m.name.includes("cubeful_money_768_768")) || models[0] || {}).path || "";

    setPreserving("comp-base-ckpt", optHtml(true), prodCubeful);
    setPreserving("comp-teacher-ckpt", optHtml(true), exp5l);
    setPreserving("comp-var-side1", optHtml(false), exp5l);
    setPreserving("comp-var-side2", optHtml(false), prodCubeful);
    setPreserving("pwr-side1", optHtml(false), exp5l);
    setPreserving("pwr-side2", optHtml(false), prodCubeful);
    setPreserving("diff-select-a", optHtml(false), state.diffModelA || exp5l);
    setPreserving("diff-select-b", optHtml(false), state.diffModelB || prodCubeful);
  }

  function syncComposerToolVisibility() {
    const tool = $("comp-tool").value;
    $("comp-sec-train").style.display = tool === "train_batch" || tool === "train_prob5" || tool === "collect_positions" ? "grid" : "none";
    $("comp-sec-distill").style.display = tool === "distill" ? "grid" : "none";
    $("comp-sec-label").style.display = tool === "label_bank" ? "grid" : "none";
    $("comp-sec-swa").style.display = tool === "average_checkpoints" ? "grid" : "none";
    $("comp-sec-variance").style.display = tool === "variance" ? "grid" : "none";
  }

  function buildComposerPayload() {
    const tool = $("comp-tool").value;
    const hiddenRaw = $("comp-hidden").value.trim();
    const hidden = hiddenRaw
      .split(/[,\s]+/)
      .map((x) => parseInt(x, 10))
      .filter((n) => Number.isFinite(n) && n > 0);

    const saveMinRaw = $("comp-save-every-min") ? parseFloat($("comp-save-every-min").value) : 15;
    const payload = {
      tool,
      game_mode: $("comp-game-mode").value,
      hidden: hidden.length ? hidden : [512, 512, 256, 256],
      base_ckpt: $("comp-base-ckpt").value || null,
      save_path: $("comp-save-path").value.trim() || "working_models/gm_run.pt",
      auto_resume: $("comp-auto-resume") ? Boolean($("comp-auto-resume").checked) : true,
      save_every_minutes: Number.isFinite(saveMinRaw) && saveMinRaw >= 0 ? saveMinRaw : 15,
      caffeinate: Boolean($("comp-caffeinate").checked),
      device: $("comp-device").value,
      workers: parseInt($("comp-workers").value, 10) || 10,
      stage_id: state.composerStageId || null,
    };

    if (tool === "train_batch" || tool === "train_prob5" || tool === "collect_positions") {
      payload.oneply = Boolean($("comp-oneply").checked);
      payload.pipeline_collect = Boolean($("comp-pipeline-collect").checked);
      payload.expand = Boolean($("comp-expand") && $("comp-expand").checked);
      payload.episodes = parseInt($("comp-episodes").value, 10) || 1000000;
      payload.episodes_per_round = parseInt($("comp-ep-round").value, 10) || 20000;
      payload.batch_size = parseInt($("comp-batch-size").value, 10) || 2048;
      payload.lr = parseFloat($("comp-lr").value) || 1e-5;
      payload.end_lr = parseFloat($("comp-end-lr").value) || 3e-7;
      payload.grad_clip = parseFloat($("comp-grad-clip").value) || 0;
      payload.save_every = parseInt($("comp-save-every").value, 10) || 0;
      payload.warmup_cycles = parseInt($("comp-warmup").value, 10) || 0;
      payload.boltzmann_temp = parseFloat($("comp-boltzmann").value) || 0;
    } else if (tool === "distill") {
      payload.teacher_ckpt = $("comp-teacher-ckpt").value || null;
      payload.bank_path = $("comp-bank-path").value.trim() || null;
      payload.epochs = parseInt($("comp-epochs").value, 10) || 20;
      payload.batch_size = parseInt($("comp-batch-size").value, 10) || 2048;
      payload.lr = parseFloat($("comp-lr").value) || 3e-4;
      payload.end_lr = parseFloat($("comp-end-lr").value) || 1e-6;
      payload.grad_clip = parseFloat($("comp-grad-clip").value) || 1.0;
      payload.lr_schedule = $("comp-lr-schedule").value;
      payload.use_bank_targets = Boolean($("comp-use-bank-targets").checked);
    } else if (tool === "label_bank") {
      const number = (id) => Number($(id).value === "" ? $(id).defaultValue : $(id).value);
      payload.hard_positions = number("comp-hard-pos");
      payload.broad_positions = number("comp-broad-pos");
      payload.hard_weight = number("comp-hard-weight");
      payload.rollout_trials = number("comp-rollout-trials");
      payload.rollout_truncate = number("comp-rollout-trunc");
      payload.rollout_vr_plies = number("comp-rollout-vr-plies");
      // Rust accepts all u64 seeds, including integers too large for a JS Number.
      payload.seed = $("comp-label-seed").value.trim();
      payload.explore_prob = number("comp-explore-prob");
      payload.include_siblings = $("comp-include-siblings").checked;
      payload.sibling_top_k = number("comp-sibling-top-k");
    } else if (tool === "average_checkpoints") {
      payload.ckpts = $("comp-swa-ckpts")
        .value.split(/\n+/)
        .map((s) => s.trim())
        .filter(Boolean);
    } else if (tool === "variance") {
      payload.side1 = $("comp-var-side1").value;
      payload.side2 = $("comp-var-side2").value;
      payload.pairs = parseInt($("comp-var-pairs").value, 10) || 5000;
      payload.backend = $("comp-var-backend").value;
      payload.plies1 = parseInt($("comp-var-plies1").value, 10) || 0;
      payload.plies2 = parseInt($("comp-var-plies2").value, 10) || 0;
    }
    return payload;
  }

  function applyPayloadToComposer(p) {
    if (!p || typeof p !== "object") return;
    state.composerStageId = p.stage_id || null;
    if (p.tool) $("comp-tool").value = p.tool;
    if (p.game_mode) $("comp-game-mode").value = p.game_mode;
    if (p.hidden) {
      const csv = Array.isArray(p.hidden) ? p.hidden.join(",") : String(p.hidden);
      $("comp-hidden").value = csv;
      const presetSel = $("comp-arch-preset");
      presetSel.value = Array.from(presetSel.options).some((o) => o.value === csv) ? csv : "custom";
    }
    const setSelectIf = (id, val) => {
      if (!val) return;
      const el = $(id);
      if (!el) return;
      if (!Array.from(el.options).some((o) => o.value === val)) {
        const opt = document.createElement("option");
        opt.value = val;
        opt.textContent = val;
        el.appendChild(opt);
      }
      el.value = val;
    };
    setSelectIf("comp-base-ckpt", p.base_ckpt);
    setSelectIf("comp-teacher-ckpt", p.teacher_ckpt);
    setSelectIf("comp-var-side1", p.side1);
    setSelectIf("comp-var-side2", p.side2);

    if (p.save_path !== undefined) $("comp-save-path").value = p.save_path;
    if (p.bank_path !== undefined) $("comp-bank-path").value = p.bank_path;
    if (p.episodes !== undefined) $("comp-episodes").value = p.episodes;
    if (p.episodes_per_round !== undefined) $("comp-ep-round").value = p.episodes_per_round;
    if (p.batch_size !== undefined) $("comp-batch-size").value = p.batch_size;
    if (p.lr !== undefined) $("comp-lr").value = p.lr;
    if (p.end_lr !== undefined) $("comp-end-lr").value = p.end_lr;
    if (p.grad_clip !== undefined) $("comp-grad-clip").value = p.grad_clip;
    if (p.save_every !== undefined) $("comp-save-every").value = p.save_every;
    if (p.warmup_cycles !== undefined) $("comp-warmup").value = p.warmup_cycles;
    if (p.workers !== undefined) $("comp-workers").value = p.workers;
    if (p.device !== undefined) $("comp-device").value = p.device;
    if (p.boltzmann_temp !== undefined) $("comp-boltzmann").value = p.boltzmann_temp;
    if (p.oneply !== undefined) $("comp-oneply").checked = Boolean(p.oneply);
    if (p.pipeline_collect !== undefined) $("comp-pipeline-collect").checked = Boolean(p.pipeline_collect);
    if ($("comp-expand")) $("comp-expand").checked = Boolean(p.expand);
    if (p.epochs !== undefined) $("comp-epochs").value = p.epochs;
    if (p.lr_schedule !== undefined) $("comp-lr-schedule").value = p.lr_schedule;
    if (p.use_bank_targets !== undefined) $("comp-use-bank-targets").checked = Boolean(p.use_bank_targets);
    if (p.hard_positions !== undefined) $("comp-hard-pos").value = p.hard_positions;
    if (p.broad_positions !== undefined) $("comp-broad-pos").value = p.broad_positions;
    if (p.hard_weight !== undefined) $("comp-hard-weight").value = p.hard_weight;
    if (p.rollout_trials !== undefined) $("comp-rollout-trials").value = p.rollout_trials;
    if (p.rollout_truncate !== undefined) $("comp-rollout-trunc").value = p.rollout_truncate;
    if (p.rollout_vr_plies !== undefined) $("comp-rollout-vr-plies").value = p.rollout_vr_plies;
    if (p.tool === "label_bank") {
      $("comp-label-seed").value = String(p.seed ?? $("comp-label-seed").defaultValue);
      $("comp-explore-prob").value = p.explore_prob ?? $("comp-explore-prob").defaultValue;
      $("comp-include-siblings").checked = Boolean(p.include_siblings);
      $("comp-sibling-top-k").value = p.sibling_top_k ?? $("comp-sibling-top-k").defaultValue;
    }
    if (Array.isArray(p.ckpts)) $("comp-swa-ckpts").value = p.ckpts.join("\n");
    if (p.pairs !== undefined) $("comp-var-pairs").value = p.pairs;
    if (p.backend !== undefined) $("comp-var-backend").value = p.backend;
    if (p.plies1 !== undefined) $("comp-var-plies1").value = p.plies1;
    if (p.plies2 !== undefined) $("comp-var-plies2").value = p.plies2;
    if (p.auto_resume !== undefined && $("comp-auto-resume")) $("comp-auto-resume").checked = Boolean(p.auto_resume);
    if (p.save_every_minutes !== undefined && $("comp-save-every-min")) $("comp-save-every-min").value = p.save_every_minutes;
    if (p.caffeinate !== undefined) $("comp-caffeinate").checked = Boolean(p.caffeinate);

    syncComposerToolVisibility();
    scheduleEstimate(0);
  }

  function scheduleEstimate(delay = 160) {
    clearTimeout(state.estimateTimer);
    state.estimateTimer = setTimeout(runEstimate, delay);
  }

  async function runEstimate() {
    const payload = buildComposerPayload();
    try {
      const { data } = await apiPost("/api/estimate", payload);
      state.lastEstimate = data;
      renderEstimate(data);
    } catch (err) {
      console.warn("Estimate failed:", err);
    }
  }

  function renderEstimate(est) {
    if (!est) return;
    $("est-params-text").textContent = Number.isFinite(est.params) ? `${C.fmtCompact(est.params)} params (${(est.hidden_sizes || []).join("→")})` : "—";

    const l2Mb = Number(est.l2_mb_10t);
    const l2Bud = Number(est.l2_budget_mb) || 16.0;
    const verdict = fmtL2Class(est.l2_verdict);

    const badge = $("est-l2-badge");
    badge.textContent = Number.isFinite(l2Mb) ? `${l2Mb.toFixed(2)} MB / ${l2Bud.toFixed(1)} MB (${verdict.label})` : "—";
    badge.className = `badge ${verdict.cls}`;

    // Scale bar to 20 MB max so 16 MB knee line sits at 80%
    const barPct = Number.isFinite(l2Mb) ? Math.max(3, Math.min(100, (l2Mb / 20.0) * 100)) : 0;
    const fill = $("est-l2-fill");
    fill.style.width = `${barPct}%`;
    fill.className = `l2-bar-fill ${verdict.bar}`;

    $("est-chunk-info").textContent = est.chunk_rows ? `CHUNK_ROWS=${est.chunk_rows} adaptive` : "Adaptive NEON chunking";
    $("est-wallclock-info").textContent = est.wall_clock_label ? `Est. ${est.wall_clock_label}` : "—";

    if (Number.isFinite(est.est_ep_per_sec) && est.est_ep_per_sec > 0) {
      $("est-eps-val").textContent = `${C.fmtCompact(est.est_ep_per_sec)} ep/s`;
    } else if (Number.isFinite(est.est_items_per_sec) && est.est_items_per_sec > 0) {
      $("est-eps-val").textContent = `${C.fmtCompact(est.est_items_per_sec)} pos/s`;
    } else {
      $("est-eps-val").textContent = "—";
    }
    $("est-wall-val").textContent = est.wall_clock_label || (Number.isFinite(est.wall_clock_hours) ? `${est.wall_clock_hours.toFixed(2)} h` : "—");
    $("est-bottleneck-val").textContent = est.bottleneck || "Balanced";

    // Linter warnings & errors
    const lintBox = $("est-linter-box");
    const alerts = [];
    (est.errors || []).forEach((e) => {
      alerts.push(`<div class="alert-strip err"><strong>BLOCKER [${esc(e.code || "ERR")}]:</strong> <span>${esc(e.message)}</span></div>`);
    });
    (est.warnings || []).forEach((w) => {
      const cls = w.severity === "critical" || w.severity === "error" ? "err" : "warn";
      alerts.push(
        `<div class="alert-strip ${cls}"><strong>${esc((w.severity || "WARN").toUpperCase())}:</strong> <span>${esc(w.message)}${
          w.fix ? ` <em>→ ${esc(w.fix)}</em>` : ""
        }</span></div>`
      );
    });
    if (!alerts.length) {
      alerts.push(`<div class="alert-strip ok"><strong>Safety Linter:</strong> Clean M4 Pro configuration — no L2 spills or collector fallback traps detected.</div>`);
    }
    lintBox.innerHTML = alerts.join("");

    // CLI preview
    const envPrefix =
      est.env && Object.keys(est.env).length
        ? Object.entries(est.env)
            .map(([k, v]) => `${k}=${v}`)
            .join(" ") + " "
        : "";
    $("est-cli-preview").textContent = `${envPrefix}${est.command || ""}`;
    $("comp-launch-btn").disabled = Boolean((est.errors || []).length > 0);
  }

  // Statistical Power Calculator
  function schedulePower(delay = 140) {
    clearTimeout(state.powerTimer);
    state.powerTimer = setTimeout(runPowerCalc, delay);
  }

  async function runPowerCalc() {
    const pairsVal = parseInt($("pwr-pairs").value, 10);
    const body = {
      matchup: $("pwr-matchup").value,
      target_ci_meq: Number.isFinite(pairsVal) && pairsVal > 0 ? null : parseFloat($("pwr-target-ci").value),
      pairs: Number.isFinite(pairsVal) && pairsVal > 0 ? pairsVal : null,
      side1: $("pwr-side1").value || null,
      side2: $("pwr-side2").value || null,
    };
    try {
      const { data } = await apiPost("/api/power", body);
      state.lastPower = data;
      $("pwr-tier-badge").textContent = data.tier_label || "Custom";
      $("pwr-out-games").textContent = `${C.fmtCompact(data.games)} (${C.fmtCompact(data.pairs)}p)`;
      $("pwr-out-ci").textContent = `±${Number(data.ci_half_width_meq).toFixed(2)} / ${Number(data.mde_80_meq).toFixed(2)} mEq`;
      $("pwr-out-neon").textContent = Number.isFinite(data.est_minutes_m4_neon) ? fmtDuration(data.est_minutes_m4_neon * 60) : "—";
      $("pwr-out-rust").textContent = Number.isFinite(data.est_minutes_m4_rust) ? fmtDuration(data.est_minutes_m4_rust * 60) : "—";
      $("pwr-cmd-box").textContent = data.command_neon || data.command_rust || "—";
    } catch (err) {
      console.warn("Power calc failed:", err);
    }
  }

  // Launch & Stop Jobs
  async function startJobPayload(payload) {
    try {
      const { data } = await apiPost("/api/jobs/start", payload);
      if (!data.ok) {
        toast(data.error || "Failed to start job", "err");
        return;
      }
      toast(`Started job ${data.run_id} (PID ${data.pid})`, "ok");
      state.selectedRunId = data.run_id;
      switchTab("command");
      await loadAllData();
    } catch (err) {
      toast(`Start failed: ${err.message}`, "err");
    }
  }

  async function stopActiveJob(runId, force = false) {
    const target = runId || (state.activeJob && state.activeJob.run_id);
    if (!target) return;
    try {
      const url = `/api/jobs/${encodeURIComponent(target)}/stop${force ? "?force=1" : ""}`;
      const { data } = await apiPost(url, force ? { force: true } : {});
      if (!data.ok) {
        toast(data.error || "Stop failed", "err");
        return;
      }
      if (force) {
        state.stoppingRunId = null;
        toast(`Force-killed ${target} (SIGKILL)`, "err");
        await loadAllData();
      } else {
        state.stoppingRunId = target;
        if (state.activeJob && state.activeJob.run_id === target) {
          state.activeJob.status = "stopping";
        }
        toast(`Saving interrupt checkpoint for ${target} (up to ${data.timeout_s || 20}s)…`, "warn");
        renderTopRibbon();
        renderCommandCenter();
        renderHistoryTable();
      }
    } catch (err) {
      toast(`Stop failed: ${err.message}`, "err");
    }
  }

  async function resumeRun(runId) {
    if (!runId) return;
    try {
      const { data } = await apiPost(`/api/jobs/${encodeURIComponent(runId)}/resume`, {});
      if (!data.ok) {
        toast(data.error || "Failed to resume run", "err");
        return;
      }
      const rk = resumeKindBadge(data.resume_kind);
      toast(`Resumed ${data.resumed_from || runId} → ${data.run_id} (${rk.text})`, "ok");
      state.selectedRunId = data.run_id;
      switchTab("command");
      await loadAllData();
    } catch (err) {
      toast(`Resume failed: ${err.message}`, "err");
    }
  }

  // --------------------------------------------------------------------------
  // Tab 4 — Model Comparison & Pareto Frontier
  // --------------------------------------------------------------------------

  function getFilteredModels() {
    const q = ($("models-search") && $("models-search").value.trim().toLowerCase()) || "";
    const trk = ($("models-track-filter") && $("models-track-filter").value) || "all";
    const cat = ($("models-cat-filter") && $("models-cat-filter").value) || "all";

    let arr = state.models.filter((m) => {
      if (cat !== "all" && m.category !== cat) return false;
      if (trk === "cubeful-money" && !(m.track || "").includes("cubeful")) return false;
      if (trk === "cubeless_prob5" && !(m.track || "").includes("prob5")) return false;
      if (trk === "other" && ((m.track || "").includes("cubeful") || (m.track || "").includes("prob5"))) return false;
      if (q) {
        const hay = `${m.name} ${m.path} ${m.arch_label} ${m.md5} ${m.track} ${m.category}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    });

    const key = state.modelSortKey;
    const dir = state.modelSortDir;
    const getter = (m) => {
      if (key === "vs_gnubg0_meq") return m.benchmarks && Number.isFinite(m.benchmarks.vs_gnubg0_meq) ? m.benchmarks.vs_gnubg0_meq : -1e9;
      if (key === "vs_prod_meq") return m.benchmarks && Number.isFinite(m.benchmarks.vs_prod_meq) ? m.benchmarks.vs_prod_meq : -1e9;
      if (key === "xg_pr_0ply") return m.benchmarks && Number.isFinite(m.benchmarks.xg_pr_0ply) ? m.benchmarks.xg_pr_0ply : 1e9;
      return m[key] ?? "";
    };
    arr.sort((a, b) => {
      const va = getter(a);
      const vb = getter(b);
      if (typeof va === "number" && typeof vb === "number") return (va - vb) * dir;
      return String(va).localeCompare(String(vb)) * dir;
    });
    return arr;
  }

  function renderModelsTab() {
    const filtered = getFilteredModels();
    $("models-shown-badge").textContent = `${filtered.length} / ${state.models.length} models`;

    if (state.activeTab === "models") {
      const plotted = filtered.filter((m) => m.benchmarks && Number.isFinite(m.benchmarks.vs_gnubg0_meq));
      $("pareto-count-label").textContent = `${plotted.length} benchmarked checkpoints`;
      C.renderParetoScatter($("pareto-chart"), {
        models: filtered,
        xMode: state.paretoXMode,
        height: 345,
        selectedA: state.diffModelA,
        selectedB: state.diffModelB,
        onSelect: (model) => {
          if (state.diffModelA !== model.path) {
            state.diffModelB = state.diffModelA || state.diffModelB;
            state.diffModelA = model.path;
            $("diff-select-a").value = state.diffModelA;
            $("diff-select-b").value = state.diffModelB;
            loadModelDiff();
            renderModelsTab();
          }
        },
      });
    }

    const tbody = $("models-tbody");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="10" style="text-align:center;color:var(--text-muted);padding:20px">No models match current filter.</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((m) => {
        const bm = m.benchmarks || {};
        const l2 = fmtL2Class(m.l2_verdict);
        const catCls = m.category === "production" ? "emerald" : m.category === "experimental" ? "cyan" : "amber";
        const rowCls = m.path === state.diffModelA ? "selected-a" : m.path === state.diffModelB ? "selected-b" : "";
        return `
          <tr class="${rowCls}">
            <td>
              <div class="model-name-cell">
                <div class="model-name-main" title="${esc(m.path)}">
                  <span class="badge ${catCls}" style="margin-right:5px;padding:1px 5px;font-size:9.5px">${esc(m.category.slice(0, 4).toUpperCase())}</span>${esc(m.name)}
                </div>
                <div class="model-name-path">${esc(m.path)}</div>
              </div>
            </td>
            <td class="mono">${esc(m.arch_label || "—")}</td>
            <td class="mono right">${C.fmtCompact(m.params)}</td>
            <td class="right"><span class="badge ${l2.cls}">${Number.isFinite(m.l2_mb_10t) ? m.l2_mb_10t.toFixed(1) + " MB" : "—"}</span></td>
            <td class="mono right">${Number.isFinite(m.est_2ply_ms) ? m.est_2ply_ms.toFixed(1) + "ms" : "—"}</td>
            <td class="mono right" style="color:${Number.isFinite(bm.vs_gnubg0_meq) ? "var(--emerald)" : "var(--text-muted)"};font-weight:600">${fmtMeq(bm.vs_gnubg0_meq, bm.vs_gnubg0_ci)}</td>
            <td class="mono right">${fmtMeq(bm.vs_prod_meq, bm.vs_prod_ci)}</td>
            <td class="mono right">${Number.isFinite(bm.xg_pr_0ply) ? bm.xg_pr_0ply.toFixed(2) : "—"}</td>
            <td class="mono" style="color:var(--text-muted)">${esc(m.md5 || "—")}</td>
            <td class="right">
              <button type="button" class="btn btn-xs ${m.path === state.diffModelA ? "btn-primary" : ""}" data-assign-a="${esc(m.path)}">A</button>
              <button type="button" class="btn btn-xs" data-assign-b="${esc(m.path)}">B</button>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("[data-assign-a]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.diffModelA = btn.getAttribute("data-assign-a");
        $("diff-select-a").value = state.diffModelA;
        loadModelDiff();
        renderModelsTab();
      });
    });
    tbody.querySelectorAll("[data-assign-b]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.diffModelB = btn.getAttribute("data-assign-b");
        $("diff-select-b").value = state.diffModelB;
        loadModelDiff();
        renderModelsTab();
      });
    });
  }

  async function loadModelDiff() {
    if (!state.diffModelA || !state.diffModelB) return;
    try {
      const q = new URLSearchParams({ a: state.diffModelA, b: state.diffModelB });
      const data = await apiGet(`/api/models/diff?${q.toString()}`);
      state.diffData = data;
      renderModelDiff(data);
    } catch (err) {
      $("diff-results-area").innerHTML = `<div class="alert-strip warn">${esc(err.message)}</div>`;
    }
  }

  function renderModelDiff(d) {
    if (!d || !d.a || !d.b) return;
    const a = d.a;
    const b = d.b;
    const dl = d.delta || {};

    const fmtDelta = (val, unit = "", invertGood = false) => {
      if (!Number.isFinite(val)) return `<span class="delta-neu">—</span>`;
      const sign = val > 0 ? "+" : "";
      const good = invertGood ? val < 0 : val > 0;
      const cls = Math.abs(val) < 1e-6 ? "delta-neu" : good ? "delta-pos" : "delta-neg";
      return `<span class="${cls} mono">${sign}${Math.abs(val) >= 1000 ? C.fmtCompact(val) : val.toFixed(1)}${unit}</span>`;
    };

    const fmtParamVal = (v) => {
      if (v === null || v === undefined) return "—";
      if (Array.isArray(v)) return JSON.stringify(v);
      if (typeof v === "object") {
        const pairs = Object.entries(v).map(([k, val]) => `${k}=${typeof val === "object" && val !== null ? JSON.stringify(val) : val}`);
        return pairs.join(", ") || "{}";
      }
      return String(v);
    };

    const tpRows = (d.train_params_diff || [])
      .slice(0, 6)
      .map(
        (row) => `
        <div class="diff-cell label mono">${esc(row.key)}</div>
        <div class="diff-cell mono" style="font-size:11px">${esc(fmtParamVal(row.a))}</div>
        <div class="diff-cell mono" style="font-size:11px">${esc(fmtParamVal(row.b))}</div>
        <div class="diff-cell delta-neu">diff</div>
      `
      )
      .join("");

    const shortArchA = String(a.arch_label || a.name || "A").replace(/^\[|\]$/g, "");
    const shortArchB = String(b.arch_label || b.name || "B").replace(/^\[|\]$/g, "");

    $("diff-results-area").innerHTML = `
      <div class="diff-grid">
        <div class="diff-cell head">Metric</div>
        <div class="diff-cell head" style="color:var(--cyan)" title="${esc(a.name || a.path)}">A: ${esc(shortArchA)}</div>
        <div class="diff-cell head" style="color:var(--violet)" title="${esc(b.name || b.path)}">B: ${esc(shortArchB)}</div>
        <div class="diff-cell head">Delta (A−B)</div>

        <div class="diff-cell label">Params</div>
        <div class="diff-cell mono">${C.fmtCompact(a.params)}</div>
        <div class="diff-cell mono">${C.fmtCompact(b.params)}</div>
        <div class="diff-cell">${fmtDelta(dl.params, Number.isFinite(dl.params_pct) ? ` (${dl.params_pct >= 0 ? "+" : ""}${dl.params_pct.toFixed(0)}%)` : "", true)}</div>

        <div class="diff-cell label">L2 (10-thread)</div>
        <div class="diff-cell mono">${Number.isFinite(a.l2_mb_10t) ? a.l2_mb_10t.toFixed(1) + " MB" : "—"}</div>
        <div class="diff-cell mono">${Number.isFinite(b.l2_mb_10t) ? b.l2_mb_10t.toFixed(1) + " MB" : "—"}</div>
        <div class="diff-cell">${fmtDelta(dl.l2_mb_10t, " MB", true)}</div>

        <div class="diff-cell label">Est. 2-Ply ms</div>
        <div class="diff-cell mono">${Number.isFinite(a.est_2ply_ms) ? a.est_2ply_ms.toFixed(1) + "ms" : "—"}</div>
        <div class="diff-cell mono">${Number.isFinite(b.est_2ply_ms) ? b.est_2ply_ms.toFixed(1) + "ms" : "—"}</div>
        <div class="diff-cell">${fmtDelta(dl.est_2ply_ms, "ms", true)}</div>

        <div class="diff-cell label">vs gnubg 0-ply</div>
        <div class="diff-cell mono">${fmtMeq(a.benchmarks && a.benchmarks.vs_gnubg0_meq)}</div>
        <div class="diff-cell mono">${fmtMeq(b.benchmarks && b.benchmarks.vs_gnubg0_meq)}</div>
        <div class="diff-cell">${fmtDelta(dl.vs_gnubg0_meq, " mEq", false)}</div>

        ${tpRows}
      </div>
    `;
  }

  // --------------------------------------------------------------------------
  // Tab 5 — Run History & Lineage
  // --------------------------------------------------------------------------

  function renderHistoryTable() {
    const toolF = ($("history-tool-filter") && $("history-tool-filter").value) || "all";
    const statusF = ($("history-status-filter") && $("history-status-filter").value) || "all";

    const filtered = state.runs.filter((r) => {
      if (toolF !== "all" && r.tool !== toolF) return false;
      if (statusF !== "all" && r.status !== statusF) return false;
      return true;
    });

    $("history-count-badge").textContent = `${filtered.length} runs`;
    const tbody = $("runs-tbody");
    if (!filtered.length) {
      tbody.innerHTML = `<tr><td colspan="10" style="text-align:center;color:var(--text-muted);padding:20px">No runs match current filters.</td></tr>`;
      return;
    }

    tbody.innerHTML = filtered
      .map((r) => {
        const checked = state.overlayRunIds.has(r.run_id);
        const pct = Number.isFinite(r.progress_pct) ? `${r.progress_pct.toFixed(0)}%` : "—";
        const isStopping = r.active && (r.status === "stopping" || state.stoppingRunId === r.run_id);
        const rk = r.resumable ? resumeKindBadge(r.resume_kind) : null;
        return `
          <tr>
            <td><input type="checkbox" data-overlay-id="${esc(r.run_id)}" ${checked ? "checked" : ""} /></td>
            <td class="mono" style="font-weight:600">
              ${esc(r.run_id)}
              ${r.resumed_from ? `<div class="card-subtitle">← ${esc(r.resumed_from)}</div>` : ""}
            </td>
            <td class="mono">${esc(r.tool)}${r.stage_id ? ` <span class="card-subtitle">(${esc(r.stage_id)})</span>` : ""}</td>
            <td>
              <div class="row-gap" style="gap:5px">
                <span class="badge ${statusBadgeClass(isStopping ? "stopping" : r.status)}">${esc(isStopping ? "stopping" : r.status)}</span>
                ${rk && !r.active ? `<span class="badge ${rk.cls}" title="${esc(r.resume_note || rk.text)}">${esc(rk.short)}</span>` : ""}
              </div>
            </td>
            <td class="mono">${esc(r.arch_label || "—")}</td>
            <td class="mono right">${pct}</td>
            <td class="mono right">${Number.isFinite(r.ep_per_sec) && r.ep_per_sec > 0 ? C.fmtCompact(r.ep_per_sec) + " ep/s" : "—"}</td>
            <td class="mono right">${Number.isFinite(r.loss) ? C.fmtSci(r.loss) : "—"}</td>
            <td class="mono right">${fmtDuration(r.elapsed_s)}</td>
            <td class="right">
              <div class="row-gap" style="justify-content:flex-end;gap:5px">
                <button type="button" class="btn btn-xs btn-primary" data-inspect-run="${esc(r.run_id)}">Inspect</button>
                ${
                  r.resumable && !r.active
                    ? `<button type="button" class="btn btn-xs btn-emerald" data-resume-run="${esc(r.run_id)}" title="${esc(r.resume_note || "Resume run")}">Resume</button>`
                    : ""
                }
                ${
                  r.active
                    ? isStopping
                      ? `<button type="button" class="btn btn-xs btn-amber" disabled><span class="spinner"></span> Saving…</button><button type="button" class="btn btn-xs btn-danger" data-force-run="${esc(r.run_id)}">Kill</button>`
                      : `<button type="button" class="btn btn-xs btn-amber" data-stop-run="${esc(r.run_id)}">Save &amp; Pause</button>`
                    : ""
                }
              </div>
            </td>
          </tr>
        `;
      })
      .join("");

    tbody.querySelectorAll("[data-overlay-id]").forEach((cb) => {
      cb.addEventListener("change", () => {
        const id = cb.getAttribute("data-overlay-id");
        if (cb.checked) {
          if (state.overlayRunIds.size >= 4) {
            cb.checked = false;
            toast("Select at most 4 runs to overlay cleanly", "warn");
            return;
          }
          state.overlayRunIds.add(id);
        } else {
          state.overlayRunIds.delete(id);
        }
        renderOverlayChart();
      });
    });

    tbody.querySelectorAll("[data-inspect-run]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.selectedRunId = btn.getAttribute("data-inspect-run");
        switchTab("command");
        loadSelectedRunDetail();
      });
    });

    tbody.querySelectorAll("[data-resume-run]").forEach((btn) => {
      btn.addEventListener("click", () => resumeRun(btn.getAttribute("data-resume-run")));
    });

    tbody.querySelectorAll("[data-stop-run]").forEach((btn) => {
      btn.addEventListener("click", () => stopActiveJob(btn.getAttribute("data-stop-run"), false));
    });

    tbody.querySelectorAll("[data-force-run]").forEach((btn) => {
      btn.addEventListener("click", () => stopActiveJob(btn.getAttribute("data-force-run"), true));
    });
  }

  async function renderOverlayChart() {
    if (state.activeTab !== "history") return;
    const ids = Array.from(state.overlayRunIds);
    const metric = ($("overlay-metric-select") && $("overlay-metric-select").value) || "loss";
    const normX = Boolean($("overlay-norm-x") && $("overlay-norm-x").checked);

    const details = await Promise.all(
      ids.map(async (id) => {
        if (!state.runCache.has(id)) {
          try {
            const d = await apiGet(`/api/runs/${encodeURIComponent(id)}`);
            state.runCache.set(id, d);
          } catch {
            return null;
          }
        }
        return state.runCache.get(id);
      })
    );

    const series = [];
    const legendParts = [];
    details.forEach((d, idx) => {
      if (!d || !Array.isArray(d.series) || !d.series.length) return;
      const color = C.OVERLAY_COLORS[idx % C.OVERLAY_COLORS.length];
      const maxIdx = Math.max(1, d.series.length - 1);
      const pts = [];
      d.series.forEach((pt, i) => {
        const y = pt[metric];
        if (!Number.isFinite(y)) return;
        const x = normX ? (i / maxIdx) * 100 : Number.isFinite(pt.episodes) && pt.episodes > 0 ? pt.episodes : i + 1;
        pts.push({ x, y });
      });
      if (pts.length) {
        const label = (d.run && d.run.run_id) || ids[idx];
        series.push({ label, color, points: pts });
        legendParts.push(`<span class="legend-item"><span class="legend-swatch round" style="background:${color}"></span><span class="mono">${esc(label)}</span></span>`);
      }
    });

    $("overlay-legend").innerHTML = legendParts.join("");
    C.renderMultiLineChart($("overlay-chart"), {
      series,
      height: 265,
      normalizedX: normX,
      logScale: metric === "lr",
      yFormat: metric === "ep_per_sec" ? (v) => `${C.fmtCompact(v)} ep/s` : C.fmtSci,
      xLabel: normX ? "Progress %" : "Episodes / Step",
    });
  }

  function renderLineage() {
    if (state.activeTab !== "history" || !state.lineage) return;
    const trk = ($("lineage-track-filter") && $("lineage-track-filter").value) || "all";
    const allNodes = state.lineage.nodes || [];
    const allEdges = state.lineage.edges || [];

    const nodes =
      trk === "all"
        ? allNodes
        : allNodes.filter((n) => (trk.includes("prob5") ? String(n.track || "").includes("prob5") : String(n.track || "").includes("cubeful") || String(n.track || "").includes("cubeless") || String(n.track || "").includes("dmp")));
    const ids = new Set(nodes.map((n) => n.id));
    const edges = allEdges.filter((e) => ids.has(e.from) && ids.has(e.to));

    C.renderLineageTree($("lineage-chart"), { nodes, edges });
  }

  // --------------------------------------------------------------------------
  // Tab 6 — System & Gates
  // --------------------------------------------------------------------------

  function renderSystemTab() {
    const sys = state.system;
    if (!sys) return;

    $("sys-host-meta").textContent = `${sys.host || "localhost"} · ${sys.platform || "macOS arm64"} · ${sys.repo_root || ""}`;
    $("sys-cpu-badge").textContent = `${sys.cpu_count || "—"} cores`;
    $("sys-disk-badge").textContent = Number.isFinite(sys.disk_free_gb) ? `${sys.disk_free_gb.toFixed(1)} GB free` : "— GB free";
    $("sys-l2-badge").textContent = `L2 Budget ${(sys.l2_budget_mb || 16.0).toFixed(1)} MB`;

    const checks = sys.checks || {};
    $("sys-checks-grid").innerHTML = Object.entries(checks)
      .map(([key, c]) => {
        const ok = Boolean(c && c.ok);
        return `
          <div class="env-tile">
            <div class="env-tile-head">
              <span class="env-tile-name">${esc((c && c.label) || key)}</span>
              <span class="badge ${ok ? "emerald" : "rose"}">${ok ? "READY" : "MISSING"}</span>
            </div>
            <div class="env-tile-detail">${esc((c && c.detail) || "—")}</div>
            ${c && c.path ? `<div class="env-tile-detail" style="color:var(--text-muted)">${esc(c.path)}</div>` : ""}
          </div>
        `;
      })
      .join("");

    const gates = sys.gates || [];
    $("sys-gates-grid").innerHTML = gates
      .map(
        (g) => `
        <div class="gate-card">
          <div class="row-between">
            <span class="badge cyan">${esc(g.tier || "TIER")}</span>
            <span class="mono card-subtitle">${esc(g.runtime_m4 || "")}</span>
          </div>
          <div style="font-size:13.5px;font-weight:650;color:var(--text-primary)">${esc(g.name || "")}</div>
          <div class="row-gap">
            ${g.games ? `<span class="badge">${C.fmtCompact(g.games)} games</span>` : ""}
            ${g.ci_target_meq ? `<span class="badge emerald">95% CI ±${esc(g.ci_target_meq)} mEq</span>` : ""}
          </div>
          <ul class="gate-list">
            ${(g.criteria || []).map((cr) => `<li><span class="gate-bullet">✓</span><span>${esc(cr)}</span></li>`).join("")}
          </ul>
        </div>
      `
      )
      .join("");

    const bms = sys.reference_benchmarks || [];
    $("sys-benchmarks-tbody").innerHTML = bms.length
      ? bms
          .map((b) => {
            const name = b.name || b.model || b.label || "—";
            const scope = b.track || b.scope || b.arch || "—";
            const meq0 = b.vs_gnubg0_meq ?? b.vs_gnubg0 ?? b.meq;
            const meq1 = b.vs_gnubg1_meq ?? b.vs_gnubg1;
            const pr = b.xg_pr_0ply ?? b.xg_pr ?? b.pr;
            const notes = b.notes || b.detail || b.description || "";
            return `
              <tr>
                <td class="mono" style="font-weight:600">${esc(name)}</td>
                <td class="mono">${esc(scope)}</td>
                <td class="mono right" style="color:var(--emerald)">${typeof meq0 === "number" ? fmtMeq(meq0, b.ci) : esc(meq0 ?? "—")}</td>
                <td class="mono right">${typeof meq1 === "number" ? fmtMeq(meq1) : esc(meq1 ?? "—")}</td>
                <td class="mono right">${typeof pr === "number" ? pr.toFixed(2) : esc(pr ?? "—")}</td>
                <td style="color:var(--text-secondary)">${esc(notes)}</td>
              </tr>
            `;
          })
          .join("")
      : `<tr><td colspan="6" style="text-align:center;color:var(--text-muted)">No reference benchmarks loaded.</td></tr>`;
  }

  // --------------------------------------------------------------------------
  // SSE Live Streaming Engine (/api/events)
  // --------------------------------------------------------------------------

  function setSseState(status, label) {
    const dot = $("sse-dot");
    const txt = $("sse-text");
    if (!dot || !txt) return;
    dot.className = `status-dot ${status}`;
    txt.textContent = label;
  }

  function connectSSE() {
    if (state.sse) {
      try {
        state.sse.close();
      } catch {}
    }
    setSseState("warn", "Connecting");

    const es = new EventSource("/api/events");
    state.sse = es;

    es.onopen = () => {
      state.sseReconnectMs = 1500;
      setSseState("live", "Live SSE");
    };

    es.addEventListener("hello", () => {
      setSseState("live", "Live SSE");
    });

    es.addEventListener("heartbeat", () => {
      setSseState("live", "Live SSE");
    });

    es.addEventListener("job_status", (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (msg && msg.run_id) {
          if (msg.status === "stopping") {
            state.stoppingRunId = msg.run_id;
            if (state.activeJob && state.activeJob.run_id === msg.run_id) {
              state.activeJob.status = "stopping";
            }
            renderTopRibbon();
            renderCommandCenter();
            return;
          }
          if (msg.status === "running") {
            state.stoppingRunId = null;
            state.selectedRunId = msg.run_id;
          } else {
            if (state.stoppingRunId === msg.run_id) state.stoppingRunId = null;
            if (msg.status === "interrupted") {
              toast(`Run ${msg.run_id} saved cleanly & ready to resume`, "ok");
            }
          }
        }
        loadAllData();
      } catch {}
    });

    es.addEventListener("metric", (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (!msg || !msg.run_id || !msg.data) return;
        const d = msg.data;

        if (state.activeJob && state.activeJob.run_id === msg.run_id) {
          Object.assign(state.activeJob, {
            episodes: d.episodes ?? state.activeJob.episodes,
            total_episodes: d.total_episodes ?? state.activeJob.total_episodes,
            ep_per_sec: d.ep_per_sec ?? state.activeJob.ep_per_sec,
            loss: d.loss ?? state.activeJob.loss,
            val_loss: d.val_loss ?? state.activeJob.val_loss,
            lr: d.lr ?? state.activeJob.lr,
            elapsed_s: d.elapsed_s ?? state.activeJob.elapsed_s,
            eta_s: d.eta_s ?? state.activeJob.eta_s,
            current_round: d.round ?? state.activeJob.current_round,
            total_rounds: d.total_rounds ?? state.activeJob.total_rounds,
            collect_s: d.collect_s ?? state.activeJob.collect_s,
            train_s: d.train_s ?? state.activeJob.train_s,
            pool_size: d.pool_size ?? state.activeJob.pool_size,
            avg_game_len: d.avg_game_len ?? state.activeJob.avg_game_len,
            collector_backend: d.collector_backend ?? state.activeJob.collector_backend,
          });
          if (state.activeJob.total_episodes > 0 && Number.isFinite(state.activeJob.episodes)) {
            state.activeJob.progress_pct = Math.min(100, (state.activeJob.episodes / state.activeJob.total_episodes) * 100);
          }
          renderTopRibbon();
        }

        if (state.selectedRunId === msg.run_id && state.runDetail) {
          if (d.event === "checkpoint") {
            state.runDetail.checkpoints = state.runDetail.checkpoints || [];
            state.runDetail.checkpoints.push(d);
          } else if (d.event === "eval") {
            state.runDetail.evals = state.runDetail.evals || [];
            state.runDetail.evals.push(d);
          } else {
            state.runDetail.series = state.runDetail.series || [];
            state.runDetail.series.push(d);
            if (state.runDetail.run) {
              Object.assign(state.runDetail.run, {
                episodes: d.episodes ?? state.runDetail.run.episodes,
                total_episodes: d.total_episodes ?? state.runDetail.run.total_episodes,
                ep_per_sec: d.ep_per_sec ?? state.runDetail.run.ep_per_sec,
                loss: d.loss ?? state.runDetail.run.loss,
                val_loss: d.val_loss ?? state.runDetail.run.val_loss,
                lr: d.lr ?? state.runDetail.run.lr,
                elapsed_s: d.elapsed_s ?? state.runDetail.run.elapsed_s,
                eta_s: d.eta_s ?? state.runDetail.run.eta_s,
                current_round: d.round ?? state.runDetail.run.current_round,
                total_rounds: d.total_rounds ?? state.runDetail.run.total_rounds,
                collect_s: d.collect_s ?? state.runDetail.run.collect_s,
                train_s: d.train_s ?? state.runDetail.run.train_s,
                pool_size: d.pool_size ?? state.runDetail.run.pool_size,
                avg_game_len: d.avg_game_len ?? state.runDetail.run.avg_game_len,
                discarded_overlong: d.discarded_overlong ?? state.runDetail.run.discarded_overlong,
                collector_backend: d.collector_backend ?? state.runDetail.run.collector_backend,
              });
              if (state.runDetail.run.total_episodes > 0 && Number.isFinite(state.runDetail.run.episodes)) {
                state.runDetail.run.progress_pct = Math.min(100, (state.runDetail.run.episodes / state.runDetail.run.total_episodes) * 100);
              }
            }
          }

          if (!state.chartRenderScheduled) {
            state.chartRenderScheduled = true;
            setTimeout(() => {
              state.chartRenderScheduled = false;
              renderCommandCenter();
            }, 140);
          }
        }
      } catch {}
    });

    es.addEventListener("log", (evt) => {
      try {
        const msg = JSON.parse(evt.data);
        if (!msg || msg.run_id !== state.selectedRunId || typeof msg.line !== "string") return;
        state.logLines.push(msg.line);
        if (state.logLines.length > 1500) state.logLines.splice(0, state.logLines.length - 1200);
        scheduleLogTerminalRender();
      } catch {}
    });

    es.onerror = () => {
      setSseState("err", "Reconnecting");
      es.close();
      setTimeout(connectSSE, state.sseReconnectMs);
      state.sseReconnectMs = Math.min(10000, state.sseReconnectMs * 1.5);
    };
  }

  // --------------------------------------------------------------------------
  // Navigation & Event Wiring
  // --------------------------------------------------------------------------

  function switchTab(tabName) {
    state.activeTab = tabName;
    document.querySelectorAll("#main-tabs .tab-btn").forEach((btn) => {
      btn.classList.toggle("active", btn.getAttribute("data-tab") === tabName);
    });
    document.querySelectorAll(".view-panel").forEach((panel) => {
      panel.classList.toggle("active", panel.id === `view-${tabName}`);
    });

    // Re-render SVG visualizations now that container has real pixel dimensions
    requestAnimationFrame(() => {
      if (tabName === "command") {
        renderCommandCharts((state.runDetail && state.runDetail.series) || []);
      } else if (tabName === "pipeline") {
        renderPipelineTab();
      } else if (tabName === "models") {
        renderModelsTab();
      } else if (tabName === "history") {
        renderOverlayChart();
        renderLineage();
      }
    });
  }

  function wireEvents() {
    // Tabs
    document.querySelectorAll("#main-tabs .tab-btn").forEach((btn) => {
      btn.addEventListener("click", () => switchTab(btn.getAttribute("data-tab")));
    });

    // Track Selector
    document.querySelectorAll("#track-selector .segmented-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.track = btn.getAttribute("data-track");
        document.querySelectorAll("#track-selector .segmented-btn").forEach((b) => b.classList.toggle("active", b === btn));
        // Sync sensible composer & power defaults for selected track
        if (state.track === "cubeless_prob5") {
          $("comp-tool").value = "train_prob5";
          $("comp-game-mode").value = "cubeless-money";
          $("pwr-matchup").value = "prob5_0p";
        } else {
          $("comp-tool").value = "train_batch";
          $("comp-game-mode").value = "cubeful-money";
          $("pwr-matchup").value = "cubeful_0p";
        }
        syncComposerToolVisibility();
        renderPipelineTab();
        loadAdvisor();
        scheduleEstimate(0);
        schedulePower(0);
      });
    });

    // Refresh, Save & Pause, Force Kill, and Resume buttons
    $("btn-refresh-all").addEventListener("click", () => {
      loadAllData();
      toast("Refreshed dashboard state", "info");
    });
    $("ribbon-stop-btn").addEventListener("click", () => {
      const id = state.activeJob && state.activeJob.run_id;
      if (!id) return;
      openConfirmModal({
        title: `Save & Pause Job (${id})`,
        message: "Send SIGTERM so the trainer finishes its current step and atomically saves its .resume.pt / .partial.npz checkpoint (preserving Adam moments & exact LR schedule). Waits up to 20s before force-kill fallback.",
        confirmLabel: "Save & Pause",
        confirmClass: "btn-amber",
        onConfirm: () => stopActiveJob(id, false),
      });
    });
    $("cmd-stop-btn").addEventListener("click", () => $("ribbon-stop-btn").click());
    const handleForceKill = () => {
      const id = state.activeJob && state.activeJob.run_id;
      if (!id) return;
      openConfirmModal({
        title: `Force Kill Job (${id})`,
        message: "Send immediate SIGKILL? Only use this if graceful checkpoint flush is hung; in-flight step progress since the last autosave will be lost.",
        confirmLabel: "Force Kill (SIGKILL)",
        confirmClass: "btn-danger",
        onConfirm: () => stopActiveJob(id, true),
      });
    };
    $("ribbon-force-btn").addEventListener("click", handleForceKill);
    $("cmd-force-btn").addEventListener("click", handleForceKill);

    $("hero-resume-btn").addEventListener("click", () => {
      const id = $("hero-resume-btn").dataset.resumeId;
      if (id) resumeRun(id);
    });
    $("cmd-resume-btn").addEventListener("click", () => {
      const id = $("cmd-resume-btn").dataset.resumeId;
      if (id) resumeRun(id);
    });
    $("cmd-resume-copy-btn").addEventListener("click", () => {
      const cmd = $("cmd-resume-copy-btn").dataset.resumeCmd;
      if (cmd) copyText(cmd, "Resume CLI copied");
    });

    // Hero Quick-Start Actions
    $("hero-launch-phase0").addEventListener("click", () => {
      const trackObj = getActivePipelineTrack();
      const stage = trackObj && (trackObj.stages || []).find((s) => s.id === "phase0_distill_4l");
      if (stage && stage.composer_preset) {
        applyPayloadToComposer({ ...stage.composer_preset, stage_id: stage.id });
        switchTab("composer");
        toast("Prefilled Phase 0 (5L→4L DAgger) in Composer", "ok");
      } else {
        switchTab("pipeline");
      }
    });
    $("hero-launch-exit").addEventListener("click", () => {
      const trackObj = getActivePipelineTrack();
      const stage = trackObj && (trackObj.stages || []).find((s) => s.id === "phase2_exit_bank_r1");
      if (stage && stage.composer_preset) {
        applyPayloadToComposer({ ...stage.composer_preset, stage_id: stage.id });
      } else {
        $("comp-tool").value = "label_bank";
        syncComposerToolVisibility();
        scheduleEstimate(0);
      }
      switchTab("composer");
      toast("Prefilled Rust ExIt Labeler in Composer", "ok");
    });
    $("hero-open-composer").addEventListener("click", () => switchTab("composer"));
    $("btn-goto-advisor").addEventListener("click", () => switchTab("composer"));

    // Command Center controls
    $("command-run-select").addEventListener("change", (e) => {
      state.selectedRunId = e.target.value || null;
      loadSelectedRunDetail();
      loadAdvisor();
    });
    $("chk-loss-log").addEventListener("change", () => renderCommandCharts((state.runDetail && state.runDetail.series) || []));
    $("throughput-secondary-mode").addEventListener("change", () => renderCommandCharts((state.runDetail && state.runDetail.series) || []));
    $("log-filter-input").addEventListener("input", scheduleLogTerminalRender);
    $("btn-copy-log").addEventListener("click", () => copyText(state.logLines.slice(-200).join("\n"), "Copied log tail"));

    // Composer controls
    $("comp-tool").addEventListener("change", () => {
      state.composerStageId = null;
      syncComposerToolVisibility();
      scheduleEstimate(0);
    });
    $("comp-arch-preset").addEventListener("change", (e) => {
      if (e.target.value !== "custom") {
        $("comp-hidden").value = e.target.value;
        scheduleEstimate(0);
      }
    });
    $("comp-hidden").addEventListener("input", () => {
      const v = $("comp-hidden").value.trim();
      const sel = $("comp-arch-preset");
      sel.value = Array.from(sel.options).some((o) => o.value === v) ? v : "custom";
      scheduleEstimate(180);
    });

    [
      "comp-game-mode",
      "comp-base-ckpt",
      "comp-teacher-ckpt",
      "comp-bank-path",
      "comp-save-path",
      "comp-episodes",
      "comp-ep-round",
      "comp-batch-size",
      "comp-lr",
      "comp-end-lr",
      "comp-grad-clip",
      "comp-save-every",
      "comp-workers",
      "comp-device",
      "comp-boltzmann",
      "comp-warmup",
      "comp-oneply",
      "comp-pipeline-collect",
      "comp-expand",
      "comp-epochs",
      "comp-lr-schedule",
      "comp-use-bank-targets",
      "comp-hard-pos",
      "comp-broad-pos",
      "comp-hard-weight",
      "comp-rollout-trials",
      "comp-rollout-trunc",
      "comp-rollout-vr-plies",
      "comp-label-seed",
      "comp-explore-prob",
      "comp-include-siblings",
      "comp-sibling-top-k",
      "comp-swa-ckpts",
      "comp-var-side1",
      "comp-var-side2",
      "comp-var-pairs",
      "comp-var-backend",
      "comp-var-plies1",
      "comp-var-plies2",
      "comp-save-every-min",
      "comp-auto-resume",
      "comp-caffeinate",
    ].forEach((id) => {
      const el = $(id);
      if (!el) return;
      el.addEventListener("input", () => scheduleEstimate(160));
      el.addEventListener("change", () => scheduleEstimate(0));
    });

    $("comp-reset-btn").addEventListener("click", () => {
      applyPayloadToComposer({
        tool: state.track === "cubeless_prob5" ? "train_prob5" : "train_batch",
        game_mode: state.track === "cubeless_prob5" ? "cubeless-money" : "cubeful-money",
        hidden: [512, 512, 256, 256],
        episodes: 10000000,
        episodes_per_round: 20000,
        batch_size: 2048,
        lr: 1e-5,
        end_lr: 3e-7,
        grad_clip: 1.0,
        save_every: 1000000,
        oneply: true,
        pipeline_collect: true,
        boltzmann_temp: 0,
        device: "mlx",
        workers: 10,
        auto_resume: true,
        save_every_minutes: 15,
        caffeinate: true,
      });
      toast("Reset composer to safe M4 Pro defaults", "info");
    });

    $("comp-copy-cmd").addEventListener("click", () => copyText($("est-cli-preview").textContent, "CLI command copied"));
    $("comp-launch-btn").addEventListener("click", () => {
      const payload = buildComposerPayload();
      const cli = $("est-cli-preview").textContent;
      openConfirmModal({
        title: `Launch ${payload.tool}`,
        message: `Start this job on M4 Pro? Live telemetry and stdout will stream directly to the Command Center.`,
        cli,
        confirmLabel: "Launch Job",
        onConfirm: () => startJobPayload(payload),
      });
    });

    // Power Calculator controls
    $("pwr-target-ci").addEventListener("input", (e) => {
      $("pwr-ci-readout").textContent = `±${Number(e.target.value).toFixed(2)}`;
      $("pwr-pairs").value = "";
      schedulePower(100);
    });
    ["pwr-matchup", "pwr-pairs", "pwr-side1", "pwr-side2"].forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("input", () => schedulePower(140));
        el.addEventListener("change", () => schedulePower(0));
      }
    });
    $("pwr-copy-btn").addEventListener("click", () => copyText($("pwr-cmd-box").textContent, "VR H2H command copied"));
    $("pwr-launch-neon").addEventListener("click", () => {
      if (!state.lastPower || !state.lastPower.composer_payload_neon) return;
      openConfirmModal({
        title: "Launch NEON VR H2H Evaluation",
        message: `Run ${C.fmtCompact(state.lastPower.games)} games (${C.fmtCompact(state.lastPower.pairs)} pairs) on 14-worker NEON C-API?`,
        cli: state.lastPower.command_neon,
        confirmLabel: "Launch NEON Eval",
        onConfirm: () => startJobPayload(state.lastPower.composer_payload_neon),
      });
    });
    $("pwr-launch-rust").addEventListener("click", () => {
      if (!state.lastPower || !state.lastPower.composer_payload_rust) return;
      openConfirmModal({
        title: "Launch Rust VR H2H Evaluation",
        message: `Run ${C.fmtCompact(state.lastPower.games)} games (${C.fmtCompact(state.lastPower.pairs)} pairs) on Rust puretd_rs (10w × 1t)?`,
        cli: state.lastPower.command_rust,
        confirmLabel: "Launch Rust Eval",
        onConfirm: () => startJobPayload(state.lastPower.composer_payload_rust),
      });
    });

    // Models & Pareto controls
    document.querySelectorAll("#pareto-x-toggle .segmented-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.paretoXMode = btn.getAttribute("data-x");
        document.querySelectorAll("#pareto-x-toggle .segmented-btn").forEach((b) => b.classList.toggle("active", b === btn));
        renderModelsTab();
      });
    });
    ["models-search", "models-track-filter", "models-cat-filter"].forEach((id) => {
      const el = $(id);
      if (el) {
        el.addEventListener("input", renderModelsTab);
        el.addEventListener("change", renderModelsTab);
      }
    });
    document.querySelectorAll("#models-table th.sortable").forEach((th) => {
      th.addEventListener("click", () => {
        const key = th.getAttribute("data-sort");
        if (state.modelSortKey === key) state.modelSortDir *= -1;
        else {
          state.modelSortKey = key;
          state.modelSortDir = key === "name" || key === "arch_label" || key === "xg_pr_0ply" ? 1 : -1;
        }
        renderModelsTab();
      });
    });

    $("diff-select-a").addEventListener("change", (e) => {
      state.diffModelA = e.target.value;
      loadModelDiff();
      renderModelsTab();
    });
    $("diff-select-b").addEventListener("change", (e) => {
      state.diffModelB = e.target.value;
      loadModelDiff();
      renderModelsTab();
    });
    $("btn-diff-tier1").addEventListener("click", () => {
      const h2h = state.diffData && state.diffData.suggested_h2h;
      if (!h2h || !h2h.tier1_payload) return;
      openConfirmModal({
        title: "Launch Tier-1 VR H2H (10k games, ~1 min)",
        message: "Fast luck-adjusted screening between Model A and Model B.",
        cli: h2h.tier1_cmd,
        confirmLabel: "Launch Tier-1 H2H",
        onConfirm: () => startJobPayload(h2h.tier1_payload),
      });
    });
    $("btn-diff-tier2").addEventListener("click", () => {
      const h2h = state.diffData && state.diffData.suggested_h2h;
      if (!h2h || !h2h.tier2_payload) return;
      openConfirmModal({
        title: "Launch Tier-2 VR H2H (50k games)",
        message: "High-precision promotion gate H2H between Model A and Model B.",
        cli: h2h.tier2_cmd,
        confirmLabel: "Launch Tier-2 H2H",
        onConfirm: () => startJobPayload(h2h.tier2_payload),
      });
    });

    // Run History & Lineage controls
    ["history-tool-filter", "history-status-filter"].forEach((id) => {
      $(id).addEventListener("change", renderHistoryTable);
    });
    ["overlay-metric-select", "overlay-norm-x"].forEach((id) => {
      $(id).addEventListener("change", renderOverlayChart);
    });
    $("lineage-track-filter").addEventListener("change", renderLineage);

    // Modal wiring
    $("modal-close-btn").addEventListener("click", closeConfirmModal);
    $("modal-cancel-btn").addEventListener("click", closeConfirmModal);
    $("confirm-modal").addEventListener("click", (e) => {
      if (e.target === $("confirm-modal")) closeConfirmModal();
    });
    $("modal-confirm-btn").addEventListener("click", () => {
      const fn = state.pendingConfirmFn;
      closeConfirmModal();
      if (fn) fn();
    });

    // Responsive chart redraw on window resize
    let resizeTimer = null;
    window.addEventListener("resize", () => {
      clearTimeout(resizeTimer);
      resizeTimer = setTimeout(() => {
        if (state.activeTab === "command") renderCommandCharts((state.runDetail && state.runDetail.series) || []);
        else if (state.activeTab === "pipeline") renderPipelineTab();
        else if (state.activeTab === "models") renderModelsTab();
        else if (state.activeTab === "history") {
          renderOverlayChart();
          renderLineage();
        }
      }, 150);
    });
  }

  // --------------------------------------------------------------------------
  // Bootstrap
  // --------------------------------------------------------------------------

  document.addEventListener("DOMContentLoaded", () => {
    wireEvents();
    syncComposerToolVisibility();
    loadAllData();
    connectSSE();
  });
})();
