/* PureTD Control Room: routing, state, views and live updates. No dependencies. */

(function () {
  "use strict";

  const C = window.Charts;
  const esc = C.escapeHtml;
  const $ = (id) => document.getElementById(id);

  // ==========================================================================
  // State
  // ==========================================================================

  const state = {
    view: "overview",
    track: load("puretd-track") === "cubeless_prob5" ? "cubeless_prob5" : "cubeful-money",
    system: null,
    reservation: null, // Active suite reservation, separate from the dashboard job ID
    models: [],
    pipeline: null,
    runs: [],
    lineage: { nodes: [], edges: [] },
    advisor: null,
    loaded: false,

    runId: null,
    run: null, // { run, series, checkpoints, evals }
    log: [],
    runCache: new Map(),

    runsShown: 50,
    compare: new Set(),
    compareMetric: "loss",

    modelsTab: "compare",
    paretoX: "est_2ply_ms",
    sort: { key: "vs_gnubg0", dir: -1 },
    diffA: "",
    diffB: "",

    stageId: null,

    tool: "train_batch",
    forms: {}, // tool -> field values
    extras: {}, // settings carried by a prefill that have no field
    stage: null, // roadmap step this form was filled from
    estimate: null,
    power: null,

    stopping: new Set(),
    sse: null,
    retryMs: 1500,
  };

  function load(key) {
    try {
      return localStorage.getItem(key);
    } catch {
      return null;
    }
  }

  function save(key, value) {
    try {
      localStorage.setItem(key, value);
    } catch {}
  }

  // ==========================================================================
  // Vocabulary: one name per thing, used everywhere
  // ==========================================================================

  const KINDS = {
    train_batch: "Training",
    train_prob5: "Training",
    distill: "Distillation",
    variance: "Evaluation",
    label_bank: "Labelling",
    collect_positions: "Collecting",
    average_checkpoints: "Averaging",
    export_bgnv: "Export",
  };
  const kindOf = (tool) => KINDS[tool] || "Log only";

  const STATUSES = {
    running: { label: "Running", tone: "live" },
    starting: { label: "Starting", tone: "live" },
    stopping: { label: "Saving", tone: "warn" },
    queued: { label: "Queued", tone: "idle" },
    held: { label: "On hold", tone: "warn" },
    detached: { label: "Running elsewhere", tone: "warn" },
    unknown: { label: "Ownership unknown", tone: "warn" },
    completed: { label: "Done", tone: "good" },
    interrupted: { label: "Paused", tone: "warn" },
    stopped: { label: "Stopped", tone: "warn" },
    cancelled: { label: "Cancelled", tone: "idle" },
    failed: { label: "Failed", tone: "bad" },
    killed: { label: "Force-stopped", tone: "bad" },
    log_only: { label: "Log only", tone: "idle" },
  };

  const COLLECTIONS = {
    production: "Production",
    experimental: "Experimental",
    working: "Working",
    small: "Small",
    recipe: "Recipe",
    history: "History",
  };

  const RELATIONS = { warm_start: "Trained further", resume: "Continued", expand: "Widened", expand_width: "Widened", expand_depth: "Deepened", swa: "Averaged", distill: "Distilled" };

  const TRACKS = {
    "cubeful-money": { name: "Money", long: "money game with cube" },
    cubeless_prob5: { name: "Match (Prob5)", long: "match play (Prob5)" },
  };

  const RESUME_NOTES = {
    exact_state: "Continues exactly where it stopped, with optimizer state and learning rate.",
    partial_bank: "Continues from the positions labelled so far.",
    checkpoint_only: "Continues from the saved weights. Optimizer state starts fresh.",
  };

  // ==========================================================================
  // Formatting
  // ==========================================================================

  const capitalize = (s) => (s ? s[0].toUpperCase() + s.slice(1) : "");
  const count = (n, one, many = `${one}s`) => `${Number(n).toLocaleString("en-US")} ${n === 1 ? one : many}`;
  const signed = (v, digits = 1) => {
    const text = Math.abs(v).toFixed(digits);
    return Number(text) === 0 ? text : `${v > 0 ? "+" : "−"}${text}`;
  };

  function fmtDuration(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) return "—";
    if (seconds < 1) return "under 1 s";
    const s = Math.round(seconds);
    if (s < 60) return `${s} s`;
    const m = Math.floor(s / 60);
    if (m < 60) return s % 60 && m < 10 ? `${m} min ${s % 60} s` : `${m} min`;
    const h = Math.floor(m / 60);
    if (h < 48) return m % 60 ? `${h} h ${m % 60} min` : `${h} h`;
    return `${Math.floor(h / 24)} d ${h % 24} h`;
  }

  function fmtDay(date) {
    const today = new Date();
    const days = Math.round((new Date(today.toDateString()) - new Date(date.toDateString())) / 864e5);
    if (days === 0) return "Today";
    if (days === 1) return "Yesterday";
    return date.toLocaleDateString("en-GB", { weekday: "short", day: "numeric", month: "short", ...(date.getFullYear() === today.getFullYear() ? {} : { year: "numeric" }) });
  }

  const fmtTime = (date) => date.toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit" });
  const fmtWhen = (iso) => {
    if (!iso) return "";
    const d = new Date(iso);
    return `${fmtDay(d)}, ${fmtTime(d)}`;
  };

  const estimateText = (value) => String(value || "").replace(/^~/, "about ");

  /** Turn `code` in server text into <code>. */
  const rich = (text) => esc(text).replace(/`([^`]+)`/g, "<code>$1</code>");

  function statusHtml(status) {
    const s = STATUSES[status] || { label: capitalize(String(status || "unknown").replace(/_/g, " ")), tone: "idle" };
    return `<span class="status status-${s.tone}">${esc(s.label)}</span>`;
  }

  const statusOf = (run) => {
    if (run.active && state.stopping.has(run.run_id)) return "stopping";
    return run.status === "interrupted" && !run.resumable ? "stopped" : run.status;
  };

  function sideNames(ev) {
    const parts = (path) => String(path || "unknown").replace(/\.(pt|bin)$/, "").split("/");
    const name = (p) => (p[p.length - 1].startsWith("gnubg") ? "GNU Backgammon" : p[p.length - 1]);
    const a = parts(ev.side1);
    const b = parts(ev.side2);
    // Two files can share a name in different folders.
    return name(a) === name(b) ? [a.slice(-2).join("/"), b.slice(-2).join("/")] : [name(a), name(b)];
  }

  /** What an evaluation showed. The mean is from side 1's point of view. */
  function verdict(ev) {
    const [a, b] = sideNames(ev);
    if (!Number.isFinite(ev.ci_lo) || !Number.isFinite(ev.ci_hi)) return { tone: "idle", text: "No interval recorded", a, b };
    if (ev.ci_lo > 0) return { tone: "good", text: `${a} is stronger`, a, b };
    if (ev.ci_hi < 0) return { tone: "good", text: `${b} is stronger`, a, b };
    return { tone: "idle", text: "No clear difference", a, b };
  }

  const halfWidth = (ev) => (ev.ci_hi - ev.ci_lo) / 2;

  function resultHtml(run) {
    const ev = run.latest_eval;
    if (ev && Number.isFinite(ev.mean_meq)) {
      const v = verdict(ev);
      return `<span class="result-value">${signed(ev.mean_meq)}${Number.isFinite(halfWidth(ev)) ? ` ± ${halfWidth(ev).toFixed(1)}` : ""} mEq</span> <span class="muted">${esc(v.text)}</span>`;
    }
    if (run.active) return Number.isFinite(run.progress_pct) ? `${run.progress_pct.toFixed(0)}% done` : "—";
    if (run.resumable) return `<span class="muted">Can resume${Number.isFinite(run.progress_pct) ? ` from ${run.progress_pct.toFixed(0)}%` : ""}</span>`;
    if (run.cancel_reason) return `<span class="muted">${esc(run.cancel_reason)}</span>`;
    if (Number.isFinite(run.val_loss)) return `Validation loss ${C.fmtSci(run.val_loss)}`;
    if (Number.isFinite(run.loss)) return `Loss ${C.fmtSci(run.loss)}`;
    if (run.tool === "label_bank" && Number.isFinite(run.items)) return count(run.items, "position");
    if (run.tool === "collect_positions" && Number.isFinite(run.items)) return count(run.items, "game");
    if (run.tool === "average_checkpoints" && run.total_items) return count(run.total_items, "checkpoint");
    return "—";
  }

  const layersOf = (m) => m.hidden_sizes || (String(m.arch_label || "").match(/\d+(?=[,\]])/g) || []).map(Number);
  const shapeOf = (sizes) => `${sizes.length}L ${sizes.join("·")}`;
  const nameOfModel = (m) => shapeOf(layersOf(m));
  const modelAt = (path) => state.models.find((m) => m.path === path);
  const collectionOf = (m) => COLLECTIONS[m.category] || capitalize(m.category);

  // ==========================================================================
  // Feedback: toasts, confirmation, clipboard
  // ==========================================================================

  function toast(message, tone = "info") {
    const el = document.createElement("div");
    el.className = `toast toast-${tone}`;
    el.innerHTML = `<span>${esc(message)}</span><button type="button" aria-label="Dismiss">×</button>`;
    el.querySelector("button").addEventListener("click", () => el.remove());
    $("toasts").appendChild(el);
    // Errors stay until dismissed, so nobody misses why a job did not start.
    if (tone !== "bad") setTimeout(() => el.remove(), 5000);
  }

  function confirmAction({ title, message, reservation, command, action, danger = false }) {
    const dlg = $("confirm");
    if (dlg.open) return Promise.resolve(false); // a second click must not confirm twice
    $("confirm-title").textContent = title;
    $("confirm-message").textContent = message;
    $("confirm-notice").textContent = reservation ? reservationText() : "";
    $("confirm-notice").hidden = !reservation;
    const owner = $("confirm-owner");
    $("confirm-owner-field").hidden = !reservation;
    owner.value = "";
    owner.oninput = () => {
      $("confirm-ok").disabled = Boolean(reservation && owner.value.trim() !== reservation.owner);
    };
    owner.oninput();
    $("confirm-command").textContent = command || "";
    $("confirm-command").hidden = !command;
    $("confirm-ok").textContent = action;
    $("confirm-ok").className = `btn ${danger ? "btn-danger" : "btn-primary"}`;
    dlg.returnValue = "cancel";
    dlg.showModal();
    (reservation ? owner : danger ? $("confirm-cancel") : $("confirm-ok")).focus();
    return new Promise((resolve) => dlg.addEventListener("close", () => resolve(dlg.returnValue === "ok"), { once: true }));
  }

  async function copy(text, what) {
    try {
      await navigator.clipboard.writeText(text);
      toast(`${what} copied`);
      return true;
    } catch {
      toast("Could not copy. Select the text and press ⌘C.", "bad");
    }
  }

  // ==========================================================================
  // API
  // ==========================================================================

  function lockDashboard() {
    state.sse?.close();
    const message = document.createElement("p");
    message.className = "notice notice-bad";
    message.textContent = "Session unavailable. Open the private link from the current Control Room terminal or restart with --open.";
    document.body.replaceChildren(message);
  }

  async function get(url) {
    const res = await fetch(url, { headers: { Accept: "application/json" } });
    if (res.status === 401) location.reload();
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      throw new Error(body.error || `The server answered ${res.status} for ${url}`);
    }
    return res.json();
  }

  async function post(url, body = {}) {
    const res = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (res.status === 401) location.reload();
    const data = await res.json().catch(() => ({ ok: false, error: `The server answered ${res.status}` }));
    if (!res.ok && data.ok !== false) return { ...data, ok: false, error: data.error || `The server answered ${res.status}` };
    return data;
  }

  let loadToken = 0;

  async function refresh({ recheck = false } = {}) {
    const token = ++loadToken;
    try {
      const [system, models, pipeline, runs, lineage] = await Promise.all([
        get(`/api/system${recheck ? "?refresh=1" : ""}`),
        get("/api/models"),
        get("/api/pipeline"),
        get("/api/runs"),
        get("/api/lineage"),
      ]);
      if (token !== loadToken) return; // a newer refresh is on its way
      state.system = system;
      state.models = models.models || [];
      state.pipeline = pipeline;
      state.runs = (runs.runs || []).slice().sort((a, b) => String(b.started_at || "").localeCompare(String(a.started_at || "")));
      state.lineage = lineage;
      state.loaded = true;
      state.runCache.clear();
      for (const id of state.stopping) if (!state.runs.some((r) => r.run_id === id && r.active)) state.stopping.delete(id);
      if (!modelAt(state.diffA) || !modelAt(state.diffB)) pickDefaultModels();
      $("load-error").hidden = true;
      renderShell();
      renderView();
      loadAdvisor();
      loadReservation();
    } catch (err) {
      if (token !== loadToken) return;
      $("load-error").innerHTML = `<strong>Could not load the dashboard data.</strong> ${esc(err.message)}. Check that <code>tools/training_dashboard.py</code> is still running. <button type="button" class="btn btn-small" data-action="refresh">Try again</button>`;
      $("load-error").hidden = false;
    }
  }

  async function loadAdvisor() {
    try {
      state.advisor = await get(`/api/advisor?${new URLSearchParams({ track: state.track })}`);
    } catch {
      state.advisor = { items: [], failed: true };
    }
    if (state.view === "overview") renderSuggestions();
  }

  /** Other repositories reserve this Mac too, so read the queue again whenever it matters. */
  async function loadReservation() {
    const before = reservationText();
    try {
      const result = await get("/api/reservation");
      const active = result.active;
      if (active && (typeof active.owner !== "string" || typeof active.run_id !== "string" ||
          typeof active.plan_sha256 !== "string" || !/^[0-9a-f]{64}$/.test(active.plan_sha256))) {
        throw new Error("Incomplete reservation");
      }
      state.reservation = result;
    } catch {
      state.reservation = { ok: false, active: null };
    }
    if (!state.loaded || reservationText() === before) return;
    if (state.view === "overview") renderReservation();
    if (state.view === "new") renderSummary();
  }

  function reservationText() {
    const r = state.reservation;
    if (!r) return "";
    if (!r.ok) return "Cannot read the shared Mac queue. Heavy jobs are blocked until the queue is available.";
    if (!r.active) return "Reserve the Mac with tools/suite_queue.py before starting a heavy job.";
    const since = r.active.started_utc ? ` since ${fmtWhen(r.active.started_utc).replace(/^(Today|Yesterday)/, (d) => d.toLowerCase())}` : "";
    return `Reserved by ${r.active.owner} for ${r.active.run_id}${since}. Plan SHA-256 ${r.active.plan_sha256.slice(0, 12)}…`;
  }

  function currentReservation() {
    const active = state.reservation?.ok && state.reservation.active;
    if (!active) return null;
    const { run_id, owner, plan_sha256 } = active;
    return { run_id, owner, plan_sha256 };
  }

  const reservationHtml = () => {
    const text = reservationText();
    return text ? `<p class="notice">${esc(text)}</p>` : "";
  };

  function renderReservation() {
    $("overview-reservation").innerHTML = reservationHtml();
  }

  async function runDetail(id) {
    if (!state.runCache.has(id)) state.runCache.set(id, await get(`/api/runs/${encodeURIComponent(id)}`));
    return state.runCache.get(id);
  }

  function pickDefaultModels() {
    const rated = (cat) =>
      state.models
        .filter((m) => m.category === cat && String(m.track).includes("cubeful") && Number.isFinite(m.benchmarks.vs_gnubg0_meq))
        .sort((a, b) => b.benchmarks.vs_gnubg0_meq - a.benchmarks.vs_gnubg0_meq)[0];
    const a = rated("experimental") || state.models[0];
    const b = rated("production") || state.models[1];
    state.diffA = a ? a.path : "";
    state.diffB = b ? b.path : "";
  }

  // ==========================================================================
  // Job actions: every one that starts or stops work asks first
  // ==========================================================================

  async function startJob(payload) {
    const res = await post("/api/jobs/start", payload).catch((err) => ({ ok: false, error: err.message }));
    if (!res.ok) {
      toast(res.error || "The job did not start.", "bad");
      return;
    }
    toast(res.status === "queued" ? `${res.run_id} is queued` : `${res.run_id} started`, "good");
    await refresh();
    location.hash = `#runs/${encodeURIComponent(res.run_id)}`;
  }

  async function pauseRun(id) {
    const ok = await confirmAction({
      title: "Save and pause this run?",
      message: `${id} finishes its current step, saves a checkpoint and stops. You can resume it later.`,
      action: "Save and pause",
    });
    if (!ok) return;
    const res = await post(`/api/jobs/${encodeURIComponent(id)}/stop`).catch((err) => ({ ok: false, error: err.message }));
    if (!res.ok) {
      toast(res.error || "The run could not be paused.", "bad");
      return;
    }
    state.stopping.add(id);
    toast(`Saving ${id}. This can take up to ${res.timeout_s || 20} seconds.`);
    renderShell();
    renderView();
  }

  async function forceStop(id) {
    const ok = await confirmAction({
      title: "Force this run to stop?",
      message: `${id} stops at once without saving. Everything since its last autosave is lost.`,
      action: "Force stop",
      danger: true,
    });
    if (!ok) return;
    const res = await post(`/api/jobs/${encodeURIComponent(id)}/stop?force=1`, { force: true }).catch((err) => ({ ok: false, error: err.message }));
    if (res.ok) toast(`${id} was force-stopped`);
    else toast(res.error || "The run could not be stopped.", "bad");
    refresh();
  }

  async function cancelQueued(id) {
    const ok = await confirmAction({ title: "Cancel this queued run?", message: `${id} is removed from the queue, along with any job that waits for it.`, action: "Cancel run", danger: true });
    if (!ok) return;
    const res = await post(`/api/jobs/${encodeURIComponent(id)}/stop`).catch((err) => ({ ok: false, error: err.message }));
    if (res.ok) toast(`${id} was cancelled`);
    else toast(res.error || "The run could not be cancelled.", "bad");
    refresh();
  }

  async function resumeRun(id) {
    await loadReservation();
    const reservation = currentReservation();
    if (!reservation) return toast(reservationText(), "bad");
    const run = state.runs.find((r) => r.run_id === id) || {};
    const ok = await confirmAction({
      title: "Resume this run?",
      message: `${id}: ${RESUME_NOTES[run.resume_kind] || "Continues from its saved state."}`,
      reservation,
      command: run.resume_command,
      action: "Resume run",
    });
    if (!ok) return;
    const res = await post(`/api/jobs/${encodeURIComponent(id)}/resume`, { reservation }).catch((err) => ({ ok: false, error: err.message }));
    if (!res.ok) {
      toast(res.error || "The run could not be resumed.", "bad");
      return;
    }
    toast(`Resumed as ${res.run_id}`, "good");
    await refresh();
    location.hash = `#runs/${encodeURIComponent(res.run_id)}`;
  }

  // ==========================================================================
  // Routing
  // ==========================================================================

  const VIEWS = ["overview", "runs", "models", "roadmap", "new", "system"];

  function route() {
    const [name, ...rest] = location.hash.slice(1).split("/");
    const id = decodeURIComponent(rest.join("/"));
    const view = name === "runs" && id ? "run" : VIEWS.includes(name) ? name : "overview";
    const changed = view !== state.view || (view === "run" && id !== state.runId);
    state.view = view;
    if (view === "run" && id !== state.runId) {
      state.runId = id;
      state.run = null;
      state.log = [];
      $("log-filter").value = "";
    }
    if (view === "models" && ["compare", "lineage", "reference"].includes(id)) state.modelsTab = id;

    document.querySelectorAll(".view").forEach((el) => el.classList.toggle("active", el.id === `view-${view}`));
    document.querySelectorAll(".sidebar [data-view]").forEach((a) => {
      if (a.dataset.view === (view === "run" ? "runs" : view)) a.setAttribute("aria-current", "page");
      else a.removeAttribute("aria-current");
    });
    const heading = { overview: "Overview", runs: "Runs", run: state.runId, models: "Models", roadmap: "Roadmap", new: "New run", system: "System" }[view];
    document.title = `${heading} · PureTD Control Room`;
    C.hideTooltip();
    if (changed) window.scrollTo(0, 0);
    if (view === "run") loadRun();
    if (state.loaded) renderView();
    if (state.loaded && (view === "overview" || view === "new")) loadReservation();
  }

  function renderView() {
    ({
      overview: renderOverview,
      runs: renderRuns,
      run: loadRun,
      models: renderModels,
      roadmap: renderRoadmapView,
      new: renderNew,
      system: renderSystem,
    })[state.view]();
  }

  // ==========================================================================
  // Sidebar
  // ==========================================================================

  const activeRuns = () => state.runs.filter((r) => r.active);

  function renderShell() {
    const active = activeRuns();
    $("nav-runs").textContent = active.length ? `${active.length} running` : "";
    const checks = Object.values((state.system && state.system.checks) || {});
    const missing = checks.filter((c) => !c.ok).length;
    $("nav-system").textContent = missing ? `${missing} missing` : "";

    const job = active[0];
    const side = $("side-job");
    side.hidden = !job;
    if (job) {
      side.href = `#runs/${encodeURIComponent(job.run_id)}`;
      const pct = Number.isFinite(job.progress_pct) ? job.progress_pct : 0;
      side.innerHTML = `<b>${esc(kindOf(job.tool))} · ${pct.toFixed(0)}%</b><span>${esc(job.run_id)}</span><i style="width:${pct}%"></i>`;
    }
    const sys = state.system;
    $("repo-label").textContent = sys && sys.git_commit !== "unknown" ? `${sys.git_branch || "main"}${sys.git_commit ? ` at ${sys.git_commit.slice(0, 7)}` : ""}` : "";

    document.querySelectorAll("[data-track-switch]").forEach((slot) => {
      slot.innerHTML = `<div class="segmented" role="group" aria-label="Game">${Object.entries(TRACKS)
        .map(([id, t]) => `<button type="button" data-track="${id}" aria-pressed="${id === state.track}">${t.name}</button>`)
        .join("")}</div>`;
    });
  }

  function setConnection(tone, text) {
    $("connection").className = `side-status is-${tone}`;
    $("connection-text").textContent = text;
  }

  // ==========================================================================
  // Overview
  // ==========================================================================

  const trackPlan = () => state.pipeline && state.pipeline.tracks && state.pipeline.tracks[state.track];

  function nextStage() {
    const { stages = [], edges = [] } = trackPlan() || {};
    const done = new Set(stages.filter((s) => s.status === "completed").map((s) => s.id));
    const ready = stages.filter((s) => s.status === "not_started");
    // A step whose follow-up is already done was skipped on purpose; it is not next.
    const open = ready.filter((s) => !edges.some((e) => e.from === s.id && done.has(e.to)));
    return stages.find((s) => s.status === "running") || open[0] || ready[0] || null;
  }

  /** Progress drawn as the 24 points of a backgammon board. */
  function pointsBar(pct) {
    const filled = (Math.max(0, Math.min(100, pct || 0)) / 100) * 24;
    const points = Array.from({ length: 24 }, (_, i) => {
      const part = Math.max(0, Math.min(1, filled - i));
      return `<i style="--fill:${(part * 100).toFixed(0)}%"></i>`;
    }).join("");
    return `<div class="points" role="progressbar" aria-valuemin="0" aria-valuemax="100" aria-valuenow="${Math.round(pct || 0)}" aria-label="Progress">${points}</div>`;
  }

  function runButtons(run, { open = false } = {}) {
    const id = esc(run.run_id);
    const out = [];
    if (open) out.push(`<a class="btn btn-primary" href="#runs/${encodeURIComponent(run.run_id)}">Open run</a>`);
    if (run.recovered && run.active) return out.join("");
    if (run.active && statusOf(run) === "stopping") {
      out.push(`<button type="button" class="btn" disabled>Saving…</button><button type="button" class="btn btn-danger" data-action="force" data-id="${id}">Force stop</button>`);
    } else if (run.active) {
      out.push(`<button type="button" class="btn" data-action="pause" data-id="${id}">Save and pause</button>`);
    } else if (run.status === "queued") {
      out.push(`<button type="button" class="btn" data-action="cancel" data-id="${id}">Cancel run</button>`);
    } else if (run.resumable) {
      out.push(`<button type="button" class="btn btn-primary" data-action="resume" data-id="${id}">Resume run</button>`);
    }
    return out.join("");
  }

  const rateUnit = (run) => ({ label_bank: "positions/s", variance: "pairs/s" })[run.tool] || "games/s";

  function amountDone(run) {
    if (Number.isFinite(run.episodes) && run.total_episodes) return `${C.fmtCompact(run.episodes)} of ${C.fmtCompact(run.total_episodes)} games`;
    if (Number.isFinite(run.items) && run.total_items) {
      const unit = { label_bank: "positions", collect_positions: "games", variance: "pairs" }[run.tool] || "items";
      return `${C.fmtCompact(run.items)} of ${C.fmtCompact(run.total_items)} ${unit}`;
    }
    if (Number.isFinite(run.current_round) && run.total_rounds) return `${run.tool === "distill" ? "Epoch" : "Round"} ${run.current_round} of ${run.total_rounds}`;
    return "";
  }

  function liveCard(run) {
    const pct = Number.isFinite(run.progress_pct) ? run.progress_pct : 0;
    const facts = [
      amountDone(run),
      run.eta_s > 0 ? `${fmtDuration(run.eta_s)} left` : "",
      run.ep_per_sec > 0 ? `${C.fmtCompact(run.ep_per_sec)} ${rateUnit(run)}` : "",
      Number.isFinite(run.loss) ? `loss ${C.fmtSci(run.loss)}` : "",
    ].filter(Boolean);
    return `<section class="panel live" data-live="${esc(run.run_id)}">
      <div class="live-head">
        <div><p class="live-kind">${statusHtml(statusOf(run))} ${esc(kindOf(run.tool))}</p><h2>${esc(run.run_id)}</h2></div>
        <div class="page-actions">${runButtons(run, { open: true })}</div>
      </div>
      ${run.recovery_note ? `<p class="notice">${esc(run.recovery_note)}</p>` : ""}
      <div class="live-progress"><strong>${pct.toFixed(pct < 10 ? 1 : 0)}%</strong>${pointsBar(pct)}</div>
      <p class="live-facts">${facts.map((f) => `<span>${esc(f)}</span>`).join("")}</p>
    </section>`;
  }

  function renderOverview() {
    const active = activeRuns();
    const queued = state.runs.filter((r) => r.status === "queued");
    const last = state.runs.find((r) => !r.active && r.ended_at);
    $("overview-title").textContent = active.length ? (active.length === 1 ? "One run in progress" : `${active.length} runs in progress`) : "No run in progress";
    $("overview-lede").textContent = active.length
      ? queued.length
        ? `${count(queued.length, "run")} waiting in the queue.`
        : "Live figures update as the run reports them."
      : last
        ? `The last run, ${last.run_id}, ended ${fmtWhen(last.ended_at).replace(/^(Today|Yesterday)/, (d) => d.toLowerCase())}.`
        : "Nothing has been recorded yet. Start with the first step below.";
    renderReservation();
    $("overview-live").innerHTML = active.map(liveCard).join("") + (queued.length ? `<section class="panel"><div class="panel-head"><h2>Up next</h2></div>${runList(queued)}</section>` : "");
    $("overview-live").hidden = !active.length && !queued.length;
    renderNextStep();
    const recent = state.runs.filter((r) => !r.active && r.status !== "queued" && r.status !== "log_only").slice(0, 7);
    $("overview-recent").innerHTML = recent.length ? runList(recent) : `<p class="empty">Finished runs appear here with their results.</p>`;
    renderSuggestions();
  }

  function runList(runs) {
    return `<ul class="run-list">${runs
      .map(
        (r) => `<li>
          <div class="run-list-main"><a href="#runs/${encodeURIComponent(r.run_id)}">${esc(r.run_id)}</a><span class="muted">${esc(kindOf(r.tool))}${r.started_at ? ` · ${fmtWhen(r.started_at)}` : ""}</span></div>
          <div class="run-list-result">${r.status === "completed" ? resultHtml(r) : statusHtml(statusOf(r))}</div>
          ${r.status === "queued" ? runButtons(r) : ""}
        </li>`
      )
      .join("")}</ul>`;
  }

  function renderNextStep() {
    const el = $("overview-next");
    const plan = trackPlan();
    const paused = state.runs.find((r) => r.resumable && !r.active);
    const blocks = [];
    if (paused) {
      blocks.push(`<div class="next">
        <p class="eyebrow">Paused run</p>
        <h2>${esc(paused.run_id)}</h2>
        <p>${esc(RESUME_NOTES[paused.resume_kind] || paused.resume_note || "Its saved state is ready.")}</p>
        <div class="inline">${runButtons(paused)}<a class="btn" href="#runs/${encodeURIComponent(paused.run_id)}">Open run</a></div>
      </div>`);
    }
    if (plan) {
      const done = plan.stages.filter((s) => s.status === "completed").length;
      const stage = nextStage();
      blocks.push(
        stage
          ? `<div class="next">
              <p class="eyebrow">${stage.status === "running" ? "Current" : "Next"} step on the ${esc(TRACKS[state.track].long)} roadmap · ${done} of ${plan.stages.length} done</p>
              <h2>${esc(stage.title)}</h2>
              <p>${rich(stage.description || "")}</p>
              <div class="inline">
                ${stage.status === "running" ? "" : `<button type="button" class="btn btn-primary" data-action="prepare-stage" data-id="${esc(stage.id)}">Review settings</button>`}
                <button type="button" class="btn" data-action="show-stage" data-id="${esc(stage.id)}">See it on the roadmap</button>
                ${stage.est_label ? `<span class="muted">Takes ${esc(estimateText(stage.est_label))}</span>` : ""}
              </div>
            </div>`
          : `<div class="next"><p class="eyebrow">${esc(capitalize(TRACKS[state.track].long))} roadmap</p><h2>${done === plan.stages.length ? "Every step is done" : "Every open step is waiting for another"}</h2><div class="inline"><a class="btn" href="#roadmap">Open the roadmap</a></div></div>`
      );
    }
    el.innerHTML = blocks.join("");
  }

  function renderSuggestions() {
    const el = $("overview-suggestions");
    if (!state.advisor) {
      el.innerHTML = `<p class="empty">Checking runs and models…</p>`;
      return;
    }
    if (state.advisor.failed) {
      el.innerHTML = `<p class="empty">Suggestions could not be loaded. Reload the page to try again.</p>`;
      return;
    }
    const items = state.advisor.items || [];
    const card = (it, i) => {
      const label = { critical: ["Fix now", "bad"], warning: ["Check", "warn"], opportunity: ["Idea", "idle"], healthy: ["Good", "good"] }[it.severity] || ["Idea", "idle"];
      const buttons = [
        it.resume_action && it.resume_action.run_id ? `<button type="button" class="btn btn-small" data-action="resume" data-id="${esc(it.resume_action.run_id)}">Resume run</button>` : "",
        it.power_action ? `<button type="button" class="btn btn-small" data-action="advice-eval" data-id="${i}">Set up evaluation</button>` : "",
        it.composer_action && it.composer_action.payload ? `<button type="button" class="btn btn-small" data-action="advice-run" data-id="${i}">Review settings</button>` : "",
      ].join("");
      const evidence = Array.isArray(it.evidence) ? it.evidence.join(" · ") : it.evidence && typeof it.evidence === "object" ? Object.entries(it.evidence).map(([k, v]) => `${k}: ${v}`).join(" · ") : it.evidence;
      return `<li class="advice">
        <p class="advice-head"><span class="status status-${label[1]}">${label[0]}</span></p>
        <h3>${rich(it.title)}</h3>
        ${it.recommendation ? `<p>${rich(it.recommendation)}</p>` : ""}
        ${evidence ? `<details><summary>Why</summary><p>${rich(evidence)}</p></details>` : ""}
        ${buttons ? `<div class="inline">${buttons}</div>` : ""}
      </li>`;
    };
    const withIndex = items.map((it, i) => [it, i]);
    const todo = withIndex.filter(([it]) => it.severity !== "healthy");
    const fine = withIndex.filter(([it]) => it.severity === "healthy");
    const rules = state.advisor.guardrails || [];
    el.innerHTML = `
      ${todo.length ? `<ul class="advice-list">${todo.map(([it, i]) => card(it, i)).join("")}</ul>` : `<p class="empty">Nothing needs attention.</p>`}
      ${fine.length ? `<details class="advice-more"><summary>${count(fine.length, "check")} passed</summary><ul class="advice-list">${fine.map(([it, i]) => card(it, i)).join("")}</ul></details>` : ""}
      ${rules.length ? `<details class="advice-more"><summary>Ground rules for training</summary><ul class="rules">${rules.map((r) => `<li>${rich(r)}</li>`).join("")}</ul></details>` : ""}`;
  }

  // ==========================================================================
  // Runs
  // ==========================================================================

  const fillOptions = (el, options) => {
    const keep = el.value;
    el.innerHTML = options.map(([v, t]) => `<option value="${esc(v)}">${esc(t)}</option>`).join("");
    if (options.some(([v]) => v === keep)) el.value = keep;
  };

  function renderRuns() {
    fillOptions($("runs-kind"), [["all", "All types"], ...[...new Set(state.runs.map((r) => kindOf(r.tool)))].sort().map((k) => [k, k])]);
    fillOptions($("runs-status"), [["all", "Any status"], ...[...new Set(state.runs.map(statusOf))].map((s) => [s, (STATUSES[s] || {}).label || s])]);
    renderRunRows();
    renderCompare();
  }

  function renderRunRows() {
    const q = $("runs-search").value.trim().toLowerCase();
    const kind = $("runs-kind").value;
    const status = $("runs-status").value;
    const rows = state.runs.filter((r) => {
      if (kind !== "all" && kindOf(r.tool) !== kind) return false;
      if (status !== "all" && statusOf(r) !== status) return false;
      const ev = r.latest_eval || {};
      return !q || [r.run_id, r.tool, r.stage_id, r.arch_label, r.save_path, ev.side1, ev.side2].join(" ").toLowerCase().includes(q);
    });
    const filtered = q || kind !== "all" || status !== "all";
    $("runs-count").textContent = filtered ? `${rows.length} of ${count(state.runs.length, "run")}` : count(rows.length, "run");
    const shown = rows.slice(0, state.runsShown);
    let day = null;
    $("runs-body").innerHTML = shown.length
      ? shown
          .map((r) => {
            const date = r.started_at ? new Date(r.started_at) : null;
            const label = date ? fmtDay(date) : "No date recorded";
            const head = label !== day ? `<tr class="day"><th colspan="6" scope="rowgroup">${label}</th></tr>` : "";
            day = label;
            const versus = r.latest_eval ? sideNames(r.latest_eval).join(" against ") : "";
            const shape = r.tool !== "variance" && r.arch_label ? shapeOf(layersOf(r)) : "";
            return `${head}<tr>
              <td class="col-check"><input type="checkbox" data-compare="${esc(r.run_id)}" aria-label="Compare ${esc(r.run_id)}" ${state.compare.has(r.run_id) ? "checked" : ""} /></td>
              <td><a class="run-link" href="#runs/${encodeURIComponent(r.run_id)}">${esc(r.run_id)}</a><span class="sub">${esc(versus || shape || (date ? "" : "Text log without metrics"))}</span></td>
              <td>${esc(kindOf(r.tool))}</td>
              <td>${statusHtml(statusOf(r))}</td>
              <td>${resultHtml(r)}</td>
              <td class="num">${fmtDuration(r.elapsed_s)}${date ? `<span class="sub">${fmtTime(date)}</span>` : ""}</td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="6" class="empty">${state.runs.length ? `No run matches. <button type="button" class="link" data-action="clear-runs">Clear the filters</button>` : `No runs yet. <a href="#new">Set up the first one</a>`}</td></tr>`;
    const more = $("runs-more");
    more.hidden = rows.length <= shown.length;
    more.textContent = `Show ${Math.min(50, rows.length - shown.length)} more`;
  }

  /** Average neighbouring points, so that overlaid noisy curves stay readable. */
  function averaged(points, limit = 60) {
    const size = Math.ceil(points.length / limit);
    if (size < 2) return points;
    const mean = (rows, key) => rows.reduce((sum, p) => sum + p[key], 0) / rows.length;
    return Array.from({ length: Math.ceil(points.length / size) }, (_, i) => points.slice(i * size, (i + 1) * size)).map((rows) => ({ x: mean(rows, "x"), y: mean(rows, "y") }));
  }

  async function renderCompare() {
    const el = $("runs-compare");
    const ids = [...state.compare];
    el.hidden = !ids.length;
    if (!ids.length) return;
    if (ids.length === 1) {
      el.innerHTML = `<div class="panel-head"><h2>Compare runs</h2><button type="button" class="btn btn-small" data-action="clear-compare">Clear</button></div><p class="empty">Tick at least one more run to compare it with ${esc(ids[0])}.</p>`;
      return;
    }
    const details = (await Promise.all(ids.map((id) => runDetail(id).catch(() => null)))).map((d, i) => ({ id: ids[i], d }));
    if (ids.join() !== [...state.compare].join() || state.view !== "runs") return;

    const metrics = { loss: ["Loss", C.fmtSci], ep_per_sec: ["Speed", (v) => `${C.fmtCompact(v)}/s`], lr: ["Learning rate", C.fmtSci] };
    const curves = (metric) =>
      details
        .map(({ id, d }, i) => ({
          label: id,
          color: C.SERIES[i],
          points: averaged(((d && d.series) || []).map((p, k, all) => ({ x: all.length > 1 ? (k / (all.length - 1)) * 100 : 100, y: p[metric] })).filter((p) => Number.isFinite(p.y))),
        }))
        .filter((s) => s.points.length);
    const evals = details.map(({ id, d }, i) => ({ id, i, ev: d && d.evals && d.evals[d.evals.length - 1] })).filter((e) => e.ev && Number.isFinite(e.ev.mean_meq));
    const trained = curves("loss").length > 0;
    const metric = state.compareMetric;
    const series = trained ? curves(metric) : [];
    const absent = details.filter(({ id }) => !evals.some((e) => e.id === id) && !series.some((s) => s.label === id)).map(({ id }) => id);
    const limit = Math.max(1, ...evals.flatMap(({ ev }) => [Math.abs(ev.ci_lo), Math.abs(ev.ci_hi)]).filter(Number.isFinite)) * 1.15;

    el.innerHTML = `
      <div class="panel-head">
        <h2>Comparing ${count(ids.length, "run")}</h2>
        <div class="inline">
          ${trained ? `<label class="field-inline">Show <select id="compare-metric">${Object.entries(metrics).map(([k, [label]]) => `<option value="${k}" ${k === metric ? "selected" : ""}>${label}</option>`).join("")}</select></label>` : ""}
          <button type="button" class="btn btn-small" data-action="clear-compare">Clear</button>
        </div>
      </div>
      ${
        evals.length
          ? `<div class="forest">
              ${evals
                .map(({ id, ev }) => {
                  const v = verdict(ev);
                  return `<div class="forest-row"><div><a href="#runs/${encodeURIComponent(id)}">${esc(id)}</a><span class="sub">${esc(v.a)} against ${esc(v.b)}</span></div>
                    ${Number.isFinite(ev.ci_lo) ? C.intervalStrip({ mean: ev.mean_meq, lo: ev.ci_lo, hi: ev.ci_hi, limit }) : "<span></span>"}
                    <div class="num">${signed(ev.mean_meq)}${Number.isFinite(halfWidth(ev)) ? ` ± ${halfWidth(ev).toFixed(1)}` : ""}<span class="sub">${esc(v.text)}</span></div></div>`;
                })
                .join("")}
              <p class="hint">mEq per game with 95% interval. Left of centre favours the second model, right favours the first.</p>
            </div>`
          : ""
      }
      ${trained ? `<div class="legend">${series.map((s) => `<span><i class="key" style="background:${s.color}"></i>${esc(s.label)}</span>`).join("")}</div><div class="chart" id="compare-chart"></div><p class="hint pad">Horizontal axis: share of each run's recorded data. Long runs are averaged to about 60 points; open a run for every point.</p>` : ""}
      ${absent.length ? `<p class="hint pad">Nothing to plot for ${esc(absent.join(", "))}.</p>` : ""}`;
    if (trained) {
      C.renderLineChart($("compare-chart"), {
        label: metrics[metric][0],
        series,
        height: 260,
        log: metric === "lr",
        xDomain: [0, 100],
        xFormat: (v) => `${Math.round(v)}%`,
        yFormat: metrics[metric][1],
        empty: "These runs did not record this measure.",
      });
    }
  }

  // ==========================================================================
  // One run
  // ==========================================================================

  async function loadRun() {
    const id = state.runId;
    $("run-title").textContent = id;
    if (!state.run) {
      $("run-lede").textContent = "Loading…";
      ["run-actions", "run-notice", "run-stats", "run-charts", "run-facts"].forEach((x) => ($(x).innerHTML = ""));
      ["run-eval", "run-checkpoints", "run-table"].forEach((x) => ($(x).hidden = true));
      $("log").textContent = "";
    }
    try {
      const detail = await get(`/api/runs/${encodeURIComponent(id)}`);
      if (state.runId !== id) return;
      state.run = detail;
      state.log = [...(detail.log_tail || [])];
      renderRun();
    } catch (err) {
      if (state.runId !== id) return;
      $("run-lede").textContent = "";
      $("run-notice").innerHTML = `<p class="notice notice-bad">This run could not be loaded. ${esc(err.message)}</p>`;
    }
  }

  function renderRun() {
    if (!state.run) return;
    renderRunHead();
    renderRunCharts();
    renderLog();
  }

  function renderRunHead() {
    const { run, evals = [], checkpoints = [] } = state.run;
    const status = statusOf(run);
    $("run-lede").innerHTML = `${statusHtml(status)} · ${[run.status === "log_only" ? "no metrics recorded" : kindOf(run.tool), run.started_at ? `started ${fmtWhen(run.started_at).replace(/^(Today|Yesterday)/, (d) => d.toLowerCase())}` : "", Number.isFinite(run.elapsed_s) ? `${run.active ? "running for" : "took"} ${fmtDuration(run.elapsed_s)}` : ""].filter(Boolean).map(esc).join(" · ")}`;
    $("run-actions").innerHTML = runButtons(run);

    const notices = [];
    if (status === "stopping") notices.push(`<p class="notice">Saving a checkpoint before stopping. Use Force stop only if this does not finish.</p>`);
    if (!run.active && run.resumable) notices.push(`<div class="notice"><p>${esc(RESUME_NOTES[run.resume_kind] || "This run can continue.")} ${esc(run.resume_note || "")}</p>${run.resume_command ? `<button type="button" class="btn btn-small" data-action="copy-resume">Copy resume command</button>` : ""}</div>`);
    if (run.status === "failed" && !run.error) notices.push(`<p class="notice notice-bad">This run failed. The last lines of the log usually say why.</p>`);
    if (run.recovery_note) notices.push(`<p class="notice">${esc(run.recovery_note)}</p>`);
    if (run.persistence_error) notices.push(`<p class="notice notice-bad">${esc(run.persistence_error)}</p>`);
    if (run.error) notices.push(`<p class="notice notice-bad">${esc(run.error)}</p>`);
    if (run.auto_eval_error) notices.push(`<p class="notice notice-bad">Checkpoint evaluation blocked. ${esc(run.auto_eval_error)}</p>`);
    if (run.cancel_reason) notices.push(`<p class="notice">${esc(run.cancel_reason)}</p>`);
    if (run.active && run.collector_backend === "python") notices.push(`<p class="notice notice-bad">Games are being collected with the slow Python path instead of NEON.</p>`);
    $("run-notice").innerHTML = notices.join("");

    renderEval(evals[evals.length - 1]);

    // Only figures this kind of run reports.
    const pct = run.progress_pct;
    const stats = [];
    const add = (label, value, note = "") => stats.push(`<div><dt>${label}</dt><dd>${value}${note ? `<small>${note}</small>` : ""}</dd></div>`);
    if (run.active || (Number.isFinite(pct) && pct < 100 && run.status !== "log_only")) add("Progress", `${(pct || 0).toFixed(0)}%`, esc(amountDone(run)));
    else if (amountDone(run) && !evals.length) add("Completed", esc(amountDone(run).replace(/^(.+) of \1 /, "$1 ")));
    if (run.active && run.eta_s > 0) add("Time left", fmtDuration(run.eta_s));
    if (Number.isFinite(run.loss)) add("Loss", C.fmtSci(run.loss), Number.isFinite(run.val_loss) ? `validation ${C.fmtSci(run.val_loss)}` : "");
    if (Number.isFinite(run.lr)) add("Learning rate", C.fmtSci(run.lr));
    if (run.ep_per_sec > 0) add("Speed", `${C.fmtCompact(run.ep_per_sec)}`, rateUnit(run));
    if (Number.isFinite(run.collect_pct)) add("Time collecting games", `${run.collect_pct.toFixed(0)}%`, `training ${(100 - run.collect_pct).toFixed(0)}%`);
    if (Number.isFinite(run.avg_game_len)) add("Average game", run.avg_game_len.toFixed(0), "moves");
    if (run.discarded_overlong > 0) add("Overlong games dropped", run.discarded_overlong);
    $("run-stats").innerHTML = (run.active ? `<div class="stats-wide">${pointsBar(pct)}</div>` : "") + stats.join("");
    $("run-stats").hidden = !stats.length;

    const fact = (label, value, code = true) => (value ? `<div><dt>${label}</dt><dd>${code ? `<code>${esc(value)}</code>` : value}</dd></div>` : "");
    const stage = run.stage_id && ((trackPlan() || {}).stages || []).find((s) => s.id === run.stage_id);
    $("run-facts").innerHTML =
      [
        fact("Tool", run.tool === "unknown" ? "" : run.tool),
        fact("Model A", evals.length ? evals[evals.length - 1].side1 : ""),
        fact("Model B", evals.length ? evals[evals.length - 1].side2 : ""),
        fact("Network", run.arch_label && run.tool !== "variance" ? esc(shapeOf(layersOf(run))) : "", false),
        fact("Roadmap step", run.stage_id ? `<a href="#roadmap" data-action="show-stage" data-id="${esc(run.stage_id)}">${esc(stage ? stage.title : run.stage_id)}</a>` : "", false),
        fact("Started from", run.base_ckpt),
        fact("Resumed from", run.resumed_from ? `<a href="#runs/${encodeURIComponent(run.resumed_from)}">${esc(run.resumed_from)}</a>` : "", false),
        fact("Saves to", run.save_path),
        fact("Collector", run.collector_backend),
        fact("Device", run.device),
      ].join("") + (run.command ? `<div class="fact-wide"><dt>Command <button type="button" class="btn btn-small" data-action="copy-run-command">Copy</button></dt><dd><pre class="command">${esc(run.command)}</pre></dd></div>` : "");

    const box = $("run-checkpoints");
    box.hidden = !checkpoints.length;
    box.innerHTML = checkpoints.length
      ? `<div class="panel-head"><h2>Checkpoints</h2><span class="muted">${checkpoints.length}</span></div><ul class="ckpts">${checkpoints
          .slice(-8)
          .reverse()
          .map((c) => `<li><code>${esc(c.path || "")}</code><span class="muted">${[c.kind ? capitalize(c.kind) : "", c.episodes ? `${C.fmtCompact(c.episodes)} games` : c.round != null ? `round ${c.round}` : ""].filter(Boolean).join(" · ")}</span></li>`)
          .join("")}</ul>${checkpoints.length > 8 ? `<p class="hint pad">Showing the latest 8.</p>` : ""}`
      : "";
  }

  function renderEval(ev) {
    const el = $("run-eval");
    el.hidden = !(ev && Number.isFinite(ev.mean_meq));
    if (el.hidden) return;
    const v = verdict(ev);
    const hasInterval = Number.isFinite(ev.ci_lo) && Number.isFinite(ev.ci_hi);
    const lucky = Number.isFinite(ev.pair_z) && Math.abs(ev.pair_z) >= 3;
    const long = Number(ev.games_over_128) > 0;
    const checks = [
      Number.isFinite(ev.pair_z) ? `<span class="status status-${lucky ? "bad" : "good"}">Dice luck ${lucky ? "is not balanced" : "is balanced"} (z ${ev.pair_z.toFixed(2)}, limit 3)</span>` : "",
      ev.games_over_128 != null ? `<span class="status status-${long ? "bad" : "good"}">${long ? count(ev.games_over_128, "game") : "No game"} over the length limit</span>` : "",
    ].join("");
    el.innerHTML = `
      <div class="eval-main">
        <h2>${esc(v.text)}</h2>
        <p class="eval-number">${signed(ev.mean_meq, 2)} mEq per game for ${esc(v.a)}${hasInterval ? ` <span class="muted">· 95% interval ${signed(ev.ci_lo, 2)} to ${signed(ev.ci_hi, 2)}</span>` : ""}</p>
        ${hasInterval ? `${C.intervalStrip({ mean: ev.mean_meq, lo: ev.ci_lo, hi: ev.ci_hi })}<div class="eval-ends"><span>← ${esc(v.b)} stronger</span><span>${esc(v.a)} stronger →</span></div>` : ""}
      </div>
      <div class="eval-side">
        <p>${count(ev.games || ev.pairs * 2, "game")} in ${count(ev.pairs || ev.games / 2, "mirrored pair")}${ev.backend ? `, played with <code>${esc(ev.backend)}</code>` : ""}.</p>
        <p class="eval-checks">${checks}</p>
      </div>`;
  }

  function renderRunCharts() {
    const { run, series = [] } = state.run;
    const has = (key) => series.filter((d) => Number.isFinite(d[key])).length > 1;
    const xKey = has("episodes") ? "episodes" : has("epoch") ? "epoch" : has("round") ? "round" : has("items") ? "items" : null;
    const xName = { episodes: "games", epoch: "epoch", round: "round", items: { label_bank: "positions", variance: "pairs" }[run.tool] || "games" }[xKey] || "step";
    const points = (key) => series.map((d, i) => ({ x: xKey ? d[xKey] : i + 1, y: d[key] }));
    const titleFor = (x) => (xName === "epoch" || xName === "round" ? `${capitalize(xName)} ${x}` : `${C.fmtCompact(x)} ${xName}`);

    const charts = [];
    if (has("loss")) charts.push({ id: "loss", title: has("val_loss") ? "Loss, training and validation" : "Loss", wide: true, toggle: true });
    if (has("lr")) charts.push({ id: "lr", title: "Learning rate" });
    if (has("ep_per_sec") && run.tool !== "variance") charts.push({ id: "speed", title: `Speed, ${rateUnit(run)}` });
    if (has("collect_s") || has("train_s")) charts.push({ id: "time", title: "Time per round", legend: [["Collecting games", C.SERIES[0]], ["Training", C.SERIES[1]]] });
    if (has("avg_game_len")) charts.push({ id: "length", title: "Average game length, moves" });

    const el = $("run-charts");
    const ids = charts.map((c) => c.id).join();
    // Keep the chart cards while a run streams, so focus and the log switch survive.
    if (el.dataset.ids !== ids || el.dataset.run !== run.run_id || !el.children.length) {
      el.dataset.ids = ids;
      el.dataset.run = run.run_id;
      el.innerHTML = charts
        .map(
          (c) => `<section class="panel ${c.wide ? "chart-wide" : ""}"><div class="panel-head"><h2>${c.title}</h2>
          ${c.toggle ? `<div class="inline"><span class="legend">${has("val_loss") ? `<span><i class="key" style="background:${C.SERIES[0]}"></i>Training</span><span><i class="key" style="background:${C.SERIES[1]}"></i>Validation</span>` : ""}</span><label class="check"><input type="checkbox" id="loss-log" /> Log scale</label></div>` : ""}
          ${c.legend ? `<span class="legend">${c.legend.map(([t, col]) => `<span><i class="key" style="background:${col}"></i>${t}</span>`).join("")}</span>` : ""}</div>
          <div class="chart" id="chart-${c.id}"></div></section>`
        )
        .join("");
    }
    el.hidden = !charts.length;

    const line = (id, lines, extra = {}) => {
      if ($(`chart-${id}`)) C.renderLineChart($(`chart-${id}`), { series: lines, titleFor, wholeX: xKey !== "episodes" && xKey !== "items", ...extra });
    };
    line("loss", [{ label: "Training", color: C.SERIES[0], points: points("loss") }, ...(has("val_loss") ? [{ label: "Validation", color: C.SERIES[1], points: points("val_loss") }] : [])], {
      label: "Loss",
      height: 260,
      yFormat: C.fmtSci,
      log: Boolean($("loss-log") && $("loss-log").checked),
    });
    line("lr", [{ label: "Learning rate", color: C.SERIES[0], points: points("lr") }], { label: "Learning rate", yFormat: C.fmtSci });
    line("speed", [{ label: "Speed", color: C.SERIES[0], points: points("ep_per_sec") }], { label: "Speed", zero: true });
    line("length", [{ label: "Moves", color: C.SERIES[0], points: points("avg_game_len") }], { label: "Average game length" });
    if ($("chart-time")) C.renderTimeSplit($("chart-time"), { data: series });

    const cols = [
      ["episodes", "Games", C.fmtCompact],
      ["epoch", "Epoch", String],
      ["round", "Round", String],
      ["items", "Done", C.fmtCompact],
      ["loss", "Loss", C.fmtSci],
      ["val_loss", "Validation loss", C.fmtSci],
      ["lr", "Learning rate", C.fmtSci],
      ["ep_per_sec", "Speed per second", C.fmtCompact],
      ["collect_s", "Collecting, s", C.fmtCompact],
      ["train_s", "Training, s", C.fmtCompact],
      ["avg_game_len", "Game length", C.fmtCompact],
    ].filter(([k]) => has(k));
    $("run-table").hidden = !charts.length;
    if (charts.length && $("run-table").open) {
      const rows = series.slice(-500).reverse();
      $("run-table-body").innerHTML = `<table class="table"><thead><tr>${cols.map(([, t]) => `<th class="num">${t}</th>`).join("")}</tr></thead><tbody>${rows
        .map((d) => `<tr>${cols.map(([k, , f]) => `<td class="num">${Number.isFinite(d[k]) ? f(d[k]) : "—"}</td>`).join("")}</tr>`)
        .join("")}</tbody></table>${series.length > 500 ? `<p class="hint pad">Showing the latest 500 of ${series.length} rows.</p>` : ""}`;
    }
  }

  function renderLog() {
    const el = $("log");
    const q = $("log-filter").value.trim().toLowerCase();
    const lines = (q ? state.log.filter((l) => l.toLowerCase().includes(q)) : state.log).slice(-600);
    const tone = (l) => (/\b(error|traceback|exception|fatal)\b|\bnan\b/i.test(l) ? "log-bad" : /\bwarn/i.test(l) ? "log-warn" : "");
    el.innerHTML = lines.length ? lines.map((l) => `<div class="${tone(l)}">${esc(l) || " "}</div>`).join("") : `<p class="empty">${q ? "No line matches the filter." : "This run has no log file."}</p>`;
    if ($("log-follow").checked) el.scrollTop = el.scrollHeight;
  }

  // ==========================================================================
  // Models
  // ==========================================================================

  const bench = (m, key) => (m.benchmarks && Number.isFinite(m.benchmarks[key]) ? m.benchmarks[key] : null);
  const withCi = (value, ci) => (value === null ? `<span class="muted">Not rated</span>` : `${signed(value)}${Array.isArray(ci) && Number.isFinite(ci[0]) ? `<span class="muted"> ± ${((ci[1] - ci[0]) / 2).toFixed(1)}</span>` : ""}`);

  const MODEL_COLUMNS = [
    { key: "shape", label: "Model", value: (m) => nameOfModel(m) },
    { key: "track", label: "Game", value: (m) => gameName(m.track) },
    { key: "vs_gnubg0", label: "vs GNU 0-ply, mEq", num: true, desc: true, value: (m) => bench(m, "vs_gnubg0_meq") },
    { key: "vs_prod", label: "vs production, mEq", num: true, desc: true, value: (m) => bench(m, "vs_prod_meq") },
    { key: "pr", label: "Error rate (PR)", num: true, value: (m) => bench(m, "xg_pr_0ply") },
    { key: "ms", label: "Time per move", num: true, value: (m) => m.est_2ply_ms },
    { key: "params", label: "Parameters", num: true, value: (m) => m.params },
  ];

  function gameName(track) {
    return { "cubeful-money": "Money with cube", cubeless_prob5: "Match (Prob5)", "cubeless-money": "Money, no cube", dmp: "Single game (DMP)" }[track] || capitalize(String(track || "unknown"));
  }

  function renderModels() {
    for (const tab of ["compare", "lineage", "reference"]) {
      const on = tab === state.modelsTab;
      $(`models-${tab}`).hidden = !on;
      $(`tab-${tab}`).setAttribute("aria-selected", String(on));
      $(`tab-${tab}`).tabIndex = on ? 0 : -1;
    }
    if (state.modelsTab === "lineage") return renderLineageTab();
    if (state.modelsTab === "reference") return renderReference();
    const cats = [...new Set(state.models.map((m) => m.category))];
    fillOptions($("models-category"), [["all", "All collections"], ...cats.map((c) => [c, COLLECTIONS[c] || capitalize(c)])]);
    fillOptions($("diff-a"), modelOptionsFlat());
    fillOptions($("diff-b"), modelOptionsFlat());
    renderModelResults();
    renderDiff();
  }

  function modelOptionsFlat() {
    const label = (m) => `${nameOfModel(m)}, ${gameName(m.track)}`;
    const uses = new Map();
    for (const m of state.models) uses.set(label(m), (uses.get(label(m)) || 0) + 1);
    return state.models.map((m) => [m.path, uses.get(label(m)) > 1 ? `${label(m)} (${m.name})` : label(m)]);
  }

  const gameLegend = (present) => ["Money with cube", "Match (Prob5)", "Cubeless and DMP"].map((t, i) => (present.has(i) ? `<span><i class="key" style="background:${C.SERIES[i]}"></i>${t}</span>` : "")).join("");

  function renderModelResults() {
    const q = $("models-search").value.trim().toLowerCase();
    const track = $("models-track").value;
    const cat = $("models-category").value;
    const slot = { cubeful: 0, prob5: 1, other: 2 }[track];
    const { key, dir } = state.sort;
    const col = MODEL_COLUMNS.find((c) => c.key === key);
    const rows = state.models
      .filter((m) => (slot === undefined || C.trackSlot(m.track) === slot) && (cat === "all" || m.category === cat) && (!q || `${m.path} ${nameOfModel(m)} ${m.arch_label} ${m.md5}`.toLowerCase().includes(q)))
      .sort((a, b) => {
        const va = col.value(a);
        const vb = col.value(b);
        if (va === null || vb === null) return (va === null) - (vb === null); // unrated models always last
        return (typeof va === "number" ? va - vb : String(va).localeCompare(String(vb))) * dir;
      });
    $("models-count").textContent = rows.length === state.models.length ? count(rows.length, "model") : `${rows.length} of ${count(state.models.length, "model")}`;

    const present = new Set(rows.map((m) => C.trackSlot(m.track)));
    $("pareto-legend").innerHTML = gameLegend(present);
    C.renderParetoScatter($("pareto-chart"), {
      models: rows,
      xMode: state.paretoX,
      selectedA: state.diffA,
      selectedB: state.diffB,
      nameOf: nameOfModel,
      shortNameOf: (m) => {
        const s = layersOf(m);
        return `${s.length}L ${s.slice(0, 3).join("·")}${s.length > 3 ? "…" : ""}`;
      },
      onSelect: (m) => chooseModel("A", m.path),
    });

    $("models-head").innerHTML =
      `<th>Compare</th>` +
      MODEL_COLUMNS.map((c) => {
        const on = c.key === key;
        return `<th class="${c.num ? "num" : ""}" ${on ? `aria-sort="${dir > 0 ? "ascending" : "descending"}"` : ""}><button type="button" data-sort="${c.key}">${c.label}<span aria-hidden="true">${on ? (dir > 0 ? " ↑" : " ↓") : ""}</span></button></th>`;
      }).join("");
    $("models-body").innerHTML = rows.length
      ? rows
          .map((m) => {
            const b = m.benchmarks || {};
            const spill = Number(m.l2_mb_10t) > 16;
            return `<tr>
              <td><span class="ab"><button type="button" data-pick="A" data-id="${esc(m.path)}" aria-pressed="${m.path === state.diffA}" aria-label="Compare ${esc(m.name)} as model A">A</button><button type="button" data-pick="B" data-id="${esc(m.path)}" aria-pressed="${m.path === state.diffB}" aria-label="Compare ${esc(m.name)} as model B">B</button></span></td>
              <td><b class="model-name">${esc(nameOfModel(m))}</b><span class="sub" title="${esc(m.path)}, MD5 ${esc(m.md5 || "unknown")}">${esc(m.name)}</span></td>
              <td class="nowrap">${esc(gameName(m.track))}<span class="sub">${esc(collectionOf(m))}</span></td>
              <td class="num">${withCi(bench(m, "vs_gnubg0_meq"), b.vs_gnubg0_ci)}</td>
              <td class="num">${bench(m, "vs_prod_meq") === null ? "—" : withCi(b.vs_prod_meq, b.vs_prod_ci)}</td>
              <td class="num">${bench(m, "xg_pr_0ply") === null ? "—" : b.xg_pr_0ply.toFixed(2)}</td>
              <td class="num">${m.est_2ply_ms.toFixed(1)} ms${spill ? `<span class="sub">Exceeds L2 cache</span>` : ""}</td>
              <td class="num">${C.fmtCompact(m.params)}</td>
            </tr>`;
          })
          .join("")
      : `<tr><td colspan="8" class="empty">No model matches. <button type="button" class="link" data-action="clear-models">Clear the filters</button></td></tr>`;
  }

  function chooseModel(side, path) {
    const other = side === "A" ? "diffB" : "diffA";
    const mine = side === "A" ? "diffA" : "diffB";
    if (state[other] === path) state[other] = state[mine]; // choosing the other model swaps the two
    state[mine] = path;
    renderModelResults();
    renderDiff();
  }

  let diffToken = 0;

  async function renderDiff() {
    $("diff-a").value = state.diffA;
    $("diff-b").value = state.diffB;
    const a = modelAt(state.diffA);
    const b = modelAt(state.diffB);
    const el = $("diff-body");
    if (!a || !b) {
      el.innerHTML = `<p class="empty">Choose two models.</p>`;
      return;
    }
    const row = (label, va, vb, delta, better) =>
      `<tr><th scope="row">${label}</th><td class="num">${va}</td><td class="num">${vb}</td><td class="num">${delta === null ? "—" : `${delta}${better ? `<span class="sub">${better} better</span>` : ""}`}</td></tr>`;
    const compare = (va, vb, { fmt, higher, digits = 1 }) => {
      const missing = va === null || vb === null;
      const d = missing ? null : va - vb;
      const better = missing || Math.abs(d) < 1e-9 ? "" : d > 0 === higher ? "A" : "B";
      return [va === null ? "—" : fmt(va), vb === null ? "—" : fmt(vb), d === null ? null : Math.abs(d) >= 1000 ? `${d > 0 ? "+" : "−"}${C.fmtCompact(Math.abs(d))}` : signed(d, digits), better];
    };
    const same = C.trackSlot(a.track) === C.trackSlot(b.track);
    el.innerHTML = `
      <table class="table diff">
        <thead><tr><td></td><th class="num">A</th><th class="num">B</th><th class="num">A minus B</th></tr></thead>
        <tbody>
          ${row("Against GNU 0-ply, mEq", ...compare(bench(a, "vs_gnubg0_meq"), bench(b, "vs_gnubg0_meq"), { fmt: (v) => signed(v), higher: true }))}
          ${row("Error rate (PR)", ...compare(bench(a, "xg_pr_0ply"), bench(b, "xg_pr_0ply"), { fmt: (v) => v.toFixed(2), higher: false, digits: 2 }))}
          ${row("Time per move, ms", ...compare(a.est_2ply_ms, b.est_2ply_ms, { fmt: (v) => v.toFixed(1), higher: false }))}
          ${row("L2 cache, MB of 16", ...compare(a.l2_mb_10t, b.l2_mb_10t, { fmt: (v) => v.toFixed(1), higher: false }))}
          ${row("Parameters", ...compare(a.params, b.params, { fmt: C.fmtCompact, higher: false }).slice(0, 3), "")}
        </tbody>
      </table>
      <div class="pad stack-small">
        ${same ? "" : `<p class="notice">These models play different games, so their mEq figures are not directly comparable.</p>`}
        <button type="button" class="btn btn-primary" data-action="evaluate-pair">Set up a match between A and B</button>
        <details id="diff-training"><summary>Training settings that differ</summary><div id="diff-params"><p class="muted">Loading…</p></div></details>
      </div>`;
    const token = ++diffToken;
    let rows;
    try {
      rows = (await get(`/api/models/diff?${new URLSearchParams({ a: a.path, b: b.path })}`)).train_params_diff || [];
    } catch (err) {
      if (token === diffToken && $("diff-params")) $("diff-params").innerHTML = `<p>${esc(err.message)}</p>`;
      return;
    }
    if (token !== diffToken || !$("diff-params")) return;
    const show = (v) => (v === null || v === undefined ? "Not recorded" : typeof v === "object" ? JSON.stringify(v) : String(v));
    $("diff-params").innerHTML = rows.length
      ? `<dl class="param-diff">${rows.map((r) => `<dt><code>${esc(r.key)}</code></dt><dd><b>A</b><span>${esc(show(r.a))}</span></dd><dd><b>B</b><span>${esc(show(r.b))}</span></dd>`).join("")}</dl>`
      : `<p class="muted">The recorded settings are the same.</p>`;
  }

  function renderLineageTab() {
    C.renderLineage($("lineage-chart"), {
      nodes: state.lineage.nodes || [],
      edges: state.lineage.edges || [],
      nameOf: nameOfModel,
      collectionOf: (n) => `${collectionOf(n)}, ${gameName(n.track)}`,
      relationLabel: (r) => RELATIONS[r] || capitalize(String(r).replace(/_/g, " ")),
    });
    $("lineage-legend").innerHTML = gameLegend(new Set((state.lineage.nodes || []).map((n) => C.trackSlot(n.track))));
    const linked = new Set((state.lineage.edges || []).flatMap((e) => [e.from, e.to]));
    const rest = (state.lineage.nodes || []).filter((n) => !linked.has(n.id));
    $("lineage-rest").textContent = rest.length ? `No recorded parent or child: ${rest.map((n) => n.name).join(", ")}.` : "";
  }

  function renderReference() {
    const rows = (state.system && state.system.reference_benchmarks) || [];
    $("reference-body").innerHTML = rows.length
      ? rows.map((b) => `<tr><td>${esc(b.name)}</td><td>${esc(gameName(b.track))}</td><td class="num">${esc(b.vs_gnubg0 ?? "—")}</td><td class="num">${esc(b.vs_gnubg1 ?? "—")}</td><td class="num">${esc(b.xg_pr ?? "—")}</td><td>${esc(b.notes || "")}</td></tr>`).join("")
      : `<tr><td colspan="6" class="empty">No reference results are recorded.</td></tr>`;
  }

  // ==========================================================================
  // Roadmap
  // ==========================================================================

  function stageStatus(s) {
    if (s.matched_run_resumable && s.status !== "completed" && s.status !== "running") return { key: "paused", label: "Paused", tone: "warn" };
    return {
      completed: { key: "done", label: "Done", tone: "good" },
      running: { key: "running", label: "Running", tone: "live" },
      gated: { key: "blocked", label: "Waiting", tone: "idle" },
      not_started: { key: "ready", label: "Ready", tone: "ready" },
    }[s.status] || { key: "ready", label: capitalize(s.status), tone: "idle" };
  }

  function renderRoadmapView() {
    const plan = trackPlan();
    if (!plan) return;
    const done = plan.stages.filter((s) => s.status === "completed").length;
    $("roadmap-lede").textContent = `The steps from today's models to a grandmaster-strength engine for ${TRACKS[state.track].long}. ${done} of ${plan.stages.length} are done. Target error rate (PR): ${plan.target_gm_pr}, then ${plan.target_sgm_pr}.`.replace(/PR\): Prob5Jan PR /, "PR): ").replace(/then Prob5Jan PR /, "then ");
    $("roadmap-legend").innerHTML = [["good", "Done"], ["ready", "Ready to start"], ["live", "Running"], ["idle", "Waiting for an earlier step"]].map(([t, l]) => `<span class="status status-${t}">${l}</span>`).join("");
    if (!plan.stages.some((s) => s.id === state.stageId)) state.stageId = (nextStage() || plan.stages[0]).id;
    C.renderRoadmap($("roadmap-chart"), { stages: plan.stages, edges: plan.edges, selectedId: state.stageId, statusOf: stageStatus });
    renderStage();
    const gates = (state.system && state.system.gates) || [];
    $("gates").innerHTML = gates
      .map(
        (g) => `<div><h3>${esc(g.tier)}: ${esc(g.name.replace(/ Gate$/, "").toLowerCase().replace(/^./, (c) => c.toUpperCase()))}</h3>
        <p class="muted">${count(g.games, "game")} · ± ${g.ci_target_meq} mEq · ${esc(estimateText(g.runtime_m4))}</p>
        <ul>${g.criteria.map((c) => `<li>${rich(c)}</li>`).join("")}</ul></div>`
      )
      .join("");
  }

  function renderStage() {
    const plan = trackPlan();
    const s = plan.stages.find((x) => x.id === state.stageId);
    if (!s) return;
    const st = stageStatus(s);
    const names = new Map(plan.stages.map((x) => [x.id, x]));
    const waiting = (s.depends_on || []).filter((d) => names.get(d) && names.get(d).status !== "completed");
    const fact = (label, value) => (value ? `<div><dt>${label}</dt><dd>${value}</dd></div>` : "");
    $("stage-detail").innerHTML = `
      <div class="panel-head">
        <div><p class="eyebrow">${esc(s.phase)}</p><h2>${esc(s.title)}</h2></div>
        <span class="status status-${st.tone}">${st.label}</span>
      </div>
      <div class="stage-body">
        <div class="stack-small">
          <p>${rich(s.description || "")}</p>
          ${waiting.length ? `<p class="notice">Waiting for ${waiting.map((d) => `<button type="button" class="link" data-stage="${esc(d)}">${esc(names.get(d).title)}</button>`).join(" and ")}. You can prepare the settings now.</p>` : ""}
          <div class="inline">
            ${s.matched_run_resumable && s.matched_run_id && s.status !== "running" ? `<button type="button" class="btn btn-primary" data-action="resume" data-id="${esc(s.matched_run_id)}">Resume run</button>` : ""}
            ${s.composer_preset ? `<button type="button" class="btn ${s.status === "not_started" && !s.matched_run_resumable ? "btn-primary" : ""}" data-action="prepare-stage" data-id="${esc(s.id)}">${s.status === "completed" ? "Set up again" : "Review settings"}</button>` : ""}
            ${s.matched_run_id ? `<a class="btn" href="#runs/${encodeURIComponent(s.matched_run_id)}">Open its latest run</a>` : ""}
          </div>
          ${s.command ? `<details><summary>Command</summary><pre class="command">${esc(s.command)}</pre><button type="button" class="btn btn-small" data-action="copy-stage">Copy command</button></details>` : ""}
        </div>
        <div class="stack-small">
          ${(s.gate_criteria || []).length ? `<div><h3>Done when</h3><ul class="rules">${s.gate_criteria.map((g) => `<li>${rich(g)}</li>`).join("")}</ul></div>` : ""}
          <dl class="facts">
            ${fact("Takes", esc(estimateText(s.est_label)))}
            ${fact("Starts from", s.parent_artifact ? `<code>${esc(s.parent_artifact)}</code>` : "")}
            ${fact("Produces", s.output_artifact ? `<code>${esc(s.output_artifact)}</code>${s.output_exists ? " (exists)" : ""}` : "")}
          </dl>
        </div>
      </div>`;
  }

  // ==========================================================================
  // New run: one table of fields, one list of fields per job
  // ==========================================================================

  const FIELDS = {
    game_mode: { label: "Game", type: "select", options: [["cubeful-money", "Money with cube"], ["cubeless-money", "Money, no cube"], ["dmp", "Single game (DMP)"]] },
    base_ckpt: { label: "Start from", type: "model", none: "New network, random weights" },
    teacher_ckpt: { label: "Teacher model", type: "model" },
    hidden: { label: "Network shape", type: "shape", help: "Hidden layer widths. Multiples of 64 run fastest." },
    episodes: { label: "Games to play", type: "int", min: 1000, big: true },
    episodes_per_round: { label: "Games per round", type: "int", min: 100, big: true },
    batch_size: { label: "Batch size", type: "int", min: 64 },
    lr: { label: "Learning rate at start", type: "float" },
    end_lr: { label: "Learning rate at end", type: "float" },
    lr_schedule: { label: "Learning rate curve", type: "select", options: [["cosine", "Cosine"], ["linear", "Linear"]] },
    grad_clip: { label: "Gradient clipping", type: "float", help: "0 turns it off." },
    warmup_cycles: { label: "Warm-up cycles", type: "int", min: 0 },
    save_every: { label: "Checkpoint every", type: "int", min: 0, unit: "games", big: true, help: "0 turns it off." },
    save_every_minutes: { label: "Autosave every", type: "float", unit: "minutes", help: "0 turns it off." },
    workers: { label: "Worker threads", type: "int", min: 1, max: 14 },
    device: { label: "Train on", type: "select", options: [["mlx", "GPU (MLX)"], ["cpu", "CPU"]] },
    boltzmann_temp: { label: "Move randomness", type: "float", help: "Above 0 collects games about 15 times slower." },
    epochs: { label: "Passes over the data", type: "int", min: 1 },
    bank_path: { label: "Position file", type: "text", help: "Path to an .npz file made by Collect positions or Label positions." },
    hard_positions: { label: "Hard positions", type: "int", min: 0, big: true, help: "Contact and cube decisions, labelled by rollout." },
    broad_positions: { label: "Broad positions", type: "int", min: 0, big: true, help: "Ordinary self-play, labelled by 2-ply search." },
    hard_weight: { label: "Weight of hard positions", type: "float" },
    rollout_trials: { label: "Rollout trials", type: "int", min: 1 },
    rollout_truncate: { label: "Rollout length", type: "int", min: 0, unit: "plies" },
    rollout_vr_plies: { label: "Variance reduction depth", type: "int", min: 0, unit: "plies" },
    seed: { label: "Random seed", type: "text" },
    explore_prob: { label: "Exploration probability", type: "float" },
    sibling_top_k: { label: "2-ply moves per turn", type: "int", min: 1 },
    ckpts: { label: "Checkpoints to average", type: "lines", help: "One path per line, at least two. Wildcards such as *.pt are not expanded." },
    save_path: { label: "Save as", type: "text", wide: true },
    oneply: { label: "Look one roll ahead for training targets", type: "bool", help: "Stronger targets, far slower (--oneply)." },
    cube_plies: { label: "Look one roll ahead for cube targets too", type: "bool", help: "Money with cube only (--cube-plies 1)." },
    expand: { label: "Widen the starting model to a new shape", type: "bool", help: "Keeps what it learned (--expand)." },
    pipeline_collect: { label: "Collect games while training", type: "bool", help: "--pipeline-collect" },
    use_bank_targets: { label: "Learn from the labels stored in the position file", type: "bool", help: "No teacher model needed (--use-bank-targets)." },
    include_siblings: { label: "Also label the alternative moves", type: "bool" },
    auto_resume: { label: "Continue automatically if a saved state exists", type: "bool", help: "--auto-resume" },
    caffeinate: { label: "Keep the Mac awake", type: "bool", help: "caffeinate -i" },
  };

  const stamp = () => {
    const d = new Date();
    const two = (n) => String(n).padStart(2, "0");
    return `${d.getFullYear()}${two(d.getMonth() + 1)}${two(d.getDate())}_${two(d.getHours())}${two(d.getMinutes())}`;
  };
  const isMatchTrack = () => state.track === "cubeless_prob5";
  const production = (match) => (isProdName(match) || {}).path || "";
  const isProdName = (match) => state.models.find((m) => m.category === "production" && m.track === (match ? "cubeless_prob5" : "cubeful-money") && layersOf(m).length === 4);
  const strongest = (match) => {
    const list = state.models.filter((m) => m.track === (match ? "cubeless_prob5" : "cubeful-money") && m.category === "experimental" && bench(m, "vs_gnubg0_meq") !== null);
    return (list.sort((a, b) => bench(b, "vs_gnubg0_meq") - bench(a, "vs_gnubg0_meq"))[0] || {}).path || "";
  };

  const trainFields = {
    more: ["episodes_per_round", "batch_size", "save_every", "save_every_minutes", "grad_clip", "warmup_cycles", "workers", "device", "pipeline_collect", "auto_resume", "caffeinate"],
    defaults: { hidden: [512, 512, 256, 256], episodes: 1e7, episodes_per_round: 20000, batch_size: 2048, lr: 1e-5, end_lr: 3e-7, save_every: 1e6, save_every_minutes: 15, grad_clip: 1, warmup_cycles: 0, workers: 10, device: "mlx", oneply: true, expand: false, pipeline_collect: true, auto_resume: true, caffeinate: true },
  };

  const JOBS = {
    train_batch: {
      name: "Train a money model",
      about: "Improve a model through self-play",
      main: ["game_mode", "episodes", "base_ckpt", "expand", "hidden", "lr", "end_lr", "oneply", "save_path"],
      more: ["cube_plies", ...trainFields.more.slice(0, 6), "boltzmann_temp", ...trainFields.more.slice(6)],
      defaults: () => ({ ...trainFields.defaults, game_mode: "cubeful-money", base_ckpt: production(false), boltzmann_temp: 0, cube_plies: false, save_path: `working_models/money_${stamp()}.pt` }),
    },
    train_prob5: {
      name: "Train a match model",
      about: "Self-play for the five-output model",
      main: ["base_ckpt", "expand", "hidden", "episodes", "lr", "end_lr", "oneply", "save_path"],
      wide: ["episodes"],
      more: trainFields.more,
      fixed: { game_mode: "cubeless-money" },
      models: (m) => m.input_size === 196,
      defaults: () => ({ ...trainFields.defaults, base_ckpt: production(true), save_path: `working_models/match_${stamp()}.pt` }),
    },
    distill: {
      name: "Distill a model",
      about: "Teach a model from a stronger one or from labels",
      gameFromModel: true,
      main: ["base_ckpt", "hidden", "use_bank_targets", "teacher_ckpt", "bank_path", "epochs", "lr", "end_lr", "save_path"],
      more: ["batch_size", "lr_schedule", "grad_clip", "device", "save_every_minutes", "auto_resume", "caffeinate"],
      labels: { base_ckpt: "Model to improve" },
      defaults: () => ({ game_mode: isMatchTrack() ? "cubeless-money" : "cubeful-money", base_ckpt: production(isMatchTrack()), hidden: [512, 512, 256, 256], use_bank_targets: false, teacher_ckpt: strongest(isMatchTrack()), bank_path: "", epochs: 20, lr: 3e-4, end_lr: 3e-6, batch_size: 2048, lr_schedule: "cosine", grad_clip: 1, device: "mlx", save_every_minutes: 15, auto_resume: true, caffeinate: true, save_path: `working_models/distilled_${stamp()}.pt` }),
    },
    variance: { name: "Compare two models", about: "Play a match with dice luck removed", custom: true, defaults: () => ({ side1: state.diffA || strongest(false), side2: state.diffB || production(false), plies1: 0, plies2: 0, pairs: 5000, backend: "auto", caffeinate: true, save_path: `logs/vr_eval_${stamp()}.npz` }) },
    collect_positions: {
      name: "Collect positions",
      about: "Record positions from self-play",
      gameFromModel: true,
      main: ["base_ckpt", "episodes", "oneply", "save_path"],
      more: ["workers", "seed", "caffeinate"],
      labels: { base_ckpt: "Model that plays", oneply: "Play at 1-ply" },
      required: ["base_ckpt"],
      defaults: () => ({ game_mode: isMatchTrack() ? "cubeless-money" : "cubeful-money", base_ckpt: strongest(isMatchTrack()), episodes: 40000, oneply: false, workers: 14, seed: "20261206", caffeinate: true, save_path: `working_models/positions_${stamp()}.npz` }),
    },
    label_bank: {
      name: "Label positions",
      about: "Score positions with search and rollouts",
      gameFromModel: true,
      main: ["base_ckpt", "broad_positions", "hard_positions", "save_path"],
      more: ["hard_weight", "rollout_trials", "rollout_truncate", "rollout_vr_plies", "explore_prob", "include_siblings", "sibling_top_k", "seed", "workers", "auto_resume", "caffeinate"],
      labels: { base_ckpt: "Model that labels" },
      exported: true,
      required: ["base_ckpt"],
      defaults: () => {
        const teacher = state.models.find((m) => m.path === production(isMatchTrack()) && m.bgnv_path) || {};
        return { game_mode: isMatchTrack() ? "cubeless-money" : "cubeful-money", base_ckpt: teacher.bgnv_path || "", broad_positions: 400000, hard_positions: 30000, hard_weight: 4, rollout_trials: 144, rollout_truncate: 8, rollout_vr_plies: 6, explore_prob: 0.12, include_siblings: false, sibling_top_k: 3, seed: "20261206", workers: 14, auto_resume: true, caffeinate: true, save_path: `working_models/labels_${stamp()}.npz` };
      },
    },
    average_checkpoints: {
      name: "Average checkpoints",
      about: "Blend late checkpoints into a steadier one",
      main: ["ckpts", "save_path"],
      more: ["caffeinate"],
      defaults: () => ({ ckpts: [], caffeinate: true, save_path: `working_models/average_${stamp()}.pt` }),
    },
    export_bgnv: {
      name: "Export for Rust",
      about: "Convert a checkpoint for the analysis engine",
      main: ["base_ckpt", "save_path"],
      more: [],
      labels: { base_ckpt: "Model to export" },
      required: ["base_ckpt"],
      defaults: () => {
        const base = strongest(isMatchTrack());
        return { base_ckpt: base, save_path: exportPath(base) };
      },
    },
  };

  const exportPath = (pt) => `local-exports/${String(pt || "model").split("/").pop().replace(/\.pt$/, "")}.bin`;
  const SHAPES = [[512, 512, 256, 256], [768, 768, 256, 256, 256], [768, 768, 512, 256, 256], [768, 512, 256, 256, 256, 256], [1024, 1024, 512, 256, 256]];
  const formValues = () => (state.forms[state.tool] ??= JOBS[state.tool].defaults());

  /** Open the form filled with a payload from the roadmap, a suggestion or a comparison. */
  function prepare(payload, stage = null) {
    const tool = JOBS[payload.tool] ? payload.tool : "train_batch";
    state.tool = tool;
    const values = JOBS[tool].defaults();
    const known = JOBS[tool].custom ? ["side1", "side2", "plies1", "plies2", "pairs", "backend"] : [...JOBS[tool].main, ...JOBS[tool].more, ...(JOBS[tool].gameFromModel ? ["game_mode"] : [])];
    state.extras = {};
    for (const [k, v] of Object.entries(payload)) {
      if (k === "tool" || k === "stage_id" || v === undefined || v === null) continue;
      if (known.includes(k)) values[k] = FIELDS[k] && FIELDS[k].type === "bool" ? Boolean(v) : v;
      else if (!(JOBS[tool].fixed && k in JOBS[tool].fixed) && !(JOBS[tool].custom && ["game_mode", "workers"].includes(k))) state.extras[k] = v;
    }
    state.forms[tool] = values;
    state.stage = payload.stage_id ? { id: payload.stage_id, title: stage ? stage.title : payload.stage_id } : null;
    state.estimate = null;
    state.power = null;
    if (location.hash === "#new") renderNew();
    else location.hash = "#new";
  }

  function fieldVisible(id, v) {
    if (id === "hidden") return !v.base_ckpt || Boolean(v.expand);
    if (id === "expand") return Boolean(v.base_ckpt);
    if (id === "teacher_ckpt") return !v.use_bank_targets;
    if (id === "cube_plies") return Boolean(v.oneply) && v.game_mode === "cubeful-money";
    if (id === "sibling_top_k") return Boolean(v.include_siblings);
    return true;
  }

  function modelSelect(id, value, { none, filter = () => true, exported = false, extra = [] } = {}) {
    const groups = new Map();
    const pathOf = (m) => (exported ? m.bgnv_path : m.path);
    for (const m of state.models.filter((x) => filter(x) && pathOf(x))) {
      const key = `${collectionOf(m)}`;
      if (!groups.has(key)) groups.set(key, []);
      const meq = bench(m, "vs_gnubg0_meq");
      groups.get(key).push(`<option value="${esc(pathOf(m))}" ${pathOf(m) === value ? "selected" : ""}>${esc(m.name)}${meq === null ? "" : ` (${signed(meq)} mEq)`}</option>`);
    }
    const listed = !value || extra.some(([v]) => v === value) || state.models.some((m) => filter(m) && pathOf(m) === value);
    return `<select id="f-${id}" data-field="${id}">
      ${none ? `<option value="">${none}</option>` : value ? "" : `<option value="">Choose a model</option>`}
      ${listed ? "" : `<option value="${esc(value)}" selected>${esc(value)} (not created yet)</option>`}
      ${extra.map(([v, t]) => `<option value="${esc(v)}" ${v === value ? "selected" : ""}>${esc(t)}</option>`).join("")}
      ${[...groups].map(([k, opts]) => `<optgroup label="${esc(k)}">${opts.join("")}</optgroup>`).join("")}
    </select>`;
  }

  function fieldHtml(id, v) {
    const job = JOBS[state.tool];
    const f = FIELDS[id];
    const label = (job.labels && job.labels[id]) || f.label;
    const value = v[id];
    if (f.type === "bool") {
      return `<label class="field-bool ${["expand", "use_bank_targets"].includes(id) ? "field-wide" : ""}"><input type="checkbox" data-field="${id}" ${value ? "checked" : ""} /><span>${label}${f.help ? `<small>${esc(f.help)}</small>` : ""}</span></label>`;
    }
    let control;
    let help = f.help || "";
    if (f.type === "select") control = `<select id="f-${id}" data-field="${id}">${f.options.map(([o, t]) => `<option value="${o}" ${o === value ? "selected" : ""}>${t}</option>`).join("")}</select>`;
    else if (f.type === "model") {
      control = modelSelect(id, value, { none: job.required && job.required.includes(id) ? null : f.none, filter: job.models, exported: job.exported });
      if (job.exported) help = "Only models already exported for Rust are listed.";
    } else if (f.type === "shape") {
      const csv = [].concat(value).join(", ");
      control = `<input id="f-${id}" data-field="${id}" list="shapes" value="${esc(csv)}" autocomplete="off" /><datalist id="shapes">${SHAPES.map((s) => `<option value="${s.join(", ")}">`).join("")}</datalist>`;
    } else if (f.type === "lines") control = `<textarea id="f-${id}" data-field="${id}" rows="5" spellcheck="false">${esc([].concat(value).join("\n"))}</textarea>`;
    else if (f.type === "int") control = `<input id="f-${id}" data-field="${id}" inputmode="numeric" value="${esc(value)}" autocomplete="off" />`;
    else control = `<input id="f-${id}" data-field="${id}" ${f.type === "float" ? 'inputmode="decimal"' : 'spellcheck="false"'} value="${esc(value)}" autocomplete="off" />`;
    const wide = f.wide || (job.wide || []).includes(id) || ["model", "lines", "shape"].includes(f.type);
    return `<div class="field ${wide ? "field-wide" : ""}"><label for="f-${id}">${label}${f.unit ? ` <span class="muted">(${f.unit})</span>` : ""}</label>${control}<small id="h-${id}" data-help="${esc(help)}">${esc(help)}</small></div>`;
  }

  function renderNew() {
    $("job-picker").innerHTML =
      `<legend class="sr-only">Job</legend>` +
      Object.entries(JOBS)
        .map(([id, j]) => `<label class="job"><input type="radio" name="job" value="${id}" ${id === state.tool ? "checked" : ""} /><b>${j.name}</b><span>${j.about}</span></label>`)
        .join("");
    renderForm();
    renderSummary();
    scheduleEstimate(0);
  }

  function renderForm() {
    const job = JOBS[state.tool];
    const v = formValues();
    const wasOpen = Boolean($("run-form").querySelector("details[open]"));
    const extras = Object.entries(state.extras);
    const origin = state.stage ? `<div class="notice"><p>Filled in from the roadmap step <b>${esc(state.stage.title)}</b>. The run will count toward it.</p><button type="button" class="btn btn-small" data-action="detach-stage">Detach</button></div>` : "";
    const carried = extras.length ? `<p class="hint">Also sent: ${extras.map(([k, val]) => `<code>${esc(k)}=${esc(typeof val === "object" ? JSON.stringify(val) : val)}</code>`).join(", ")}</p>` : "";
    if (job.custom) {
      $("run-form").innerHTML = `${origin}${matchForm(v)}${carried}`;
      renderPrecision();
      return;
    }
    const list = (ids) => {
      const seen = ids.filter((id) => fieldVisible(id, v));
      // Keep the "widen" switch next to the model it changes; other switches follow the inputs.
      const inputs = seen.filter((id) => FIELDS[id].type !== "bool" || ["expand", "use_bank_targets"].includes(id));
      const bools = seen.filter((id) => !inputs.includes(id));
      return `<div class="fields">${inputs.map((id) => fieldHtml(id, v)).join("")}${bools.map((id) => fieldHtml(id, v)).join("")}</div>`;
    };
    $("run-form").innerHTML = `${origin}
      <div class="form-head"><h2>${job.name}</h2><button type="button" class="btn btn-small" data-action="reset-form">Reset to defaults</button></div>
      ${list(job.main)}
      ${job.more.length ? `<details ${wasOpen ? "open" : ""}><summary>More settings</summary>${list(job.more)}</details>` : ""}
      ${carried}`;
    updateHints();
  }

  function updateHints() {
    const v = formValues();
    for (const id of Object.keys(v)) {
      const small = $(`h-${id}`);
      if (!small || !FIELDS[id] || !FIELDS[id].big) continue;
      const n = Number(v[id]);
      small.textContent = [n >= 10000 ? C.fmtCompact(n) : "", small.dataset.help].filter(Boolean).join(". ");
    }
  }

  // --- Match between two models: one question, "how sure do you need to be?"

  const isMatchModel = (path) => {
    const m = modelAt(path);
    return m ? m.output_mode === "prob5" || String(m.track).includes("prob5") : /prob5|_p5_/.test(String(path));
  };
  const matchBackend = (v) => (v.plies1 > 0 || v.plies2 > 0 ? "rust" : v.backend === "auto" ? "neon" : v.backend);
  const isGnu = (path) => String(path || "").startsWith("gnubg");

  function matchForm(v) {
    const tiers = ((state.system && state.system.gates) || []).map((g) => [g.pairs, g.tier, g.name.replace(/ (Gate|& Ship)$/, "")]);
    const depth = (id) => `<select id="f-${id}" data-field="${id}">${[0, 1, 2].map((p) => `<option value="${p}" ${Number(v[id]) === p ? "selected" : ""}>${p}-ply${p === 0 ? ", fastest" : p === 2 ? ", slowest" : ""}</option>`).join("")}</select>`;
    return `
      <div class="form-head"><h2>Compare two models</h2><button type="button" class="btn btn-small" data-action="reset-form">Reset to defaults</button></div>
      <div class="fields">
        <div class="field field-wide"><label for="f-side1">Model A</label>${modelSelect("side1", v.side1)}</div>
        <div class="field field-wide"><label for="f-side2">Model B</label>${modelSelect("side2", v.side2, { extra: [["gnubg-ext", "GNU Backgammon, 0-ply"]] })}</div>
        <div class="field"><label for="f-plies1">Search depth of A</label>${depth("plies1")}</div>
        <div class="field"><label for="f-plies2">Search depth of B</label>${isGnu(v.side2) ? `<input id="f-plies2" value="GNU 0-ply" disabled />` : depth("plies2")}</div>
      </div>
      <h3 class="form-sub">How precise should the result be?</h3>
      <div class="tiers" role="group" aria-label="Precision">${tiers.map(([pairs, tier, name]) => `<button type="button" data-pairs="${pairs}" aria-pressed="${Number(v.pairs) === pairs}"><b>${esc(tier)}</b><span>${esc(name)}</span><span>${count(pairs * 2, "game")}</span></button>`).join("")}</div>
      <div class="fields">
        <div class="field"><label for="f-pairs">Mirrored pairs</label><input id="f-pairs" data-field="pairs" inputmode="numeric" value="${esc(v.pairs)}" autocomplete="off" /><small>Each pair is the same dice played from both sides.</small></div>
        <div class="field"><label for="f-margin">Margin of error <span class="muted">(± mEq)</span></label><input id="f-margin" inputmode="decimal" autocomplete="off" /><small>Enter a margin to work out the number of pairs.</small></div>
      </div>
      <p class="precision" id="precision" role="status"></p>
      <details><summary>More settings</summary><div class="fields">
        <div class="field"><label for="f-backend">Engine</label><select id="f-backend" data-field="backend">${[["auto", "Choose automatically"], ["neon", "C engine (NEON)"], ["rust", "Rust engine"]].map(([o, t]) => `<option value="${o}" ${o === v.backend ? "selected" : ""}>${t}</option>`).join("")}</select><small>Searching deeper than 0-ply always uses Rust.</small></div>
        ${fieldHtml("caffeinate", v)}
      </div></details>`;
  }

  function renderPrecision() {
    const p = state.power;
    if (!$("precision")) return;
    if (!p) {
      $("precision").textContent = "Working out the margin of error…";
      return;
    }
    $("precision").innerHTML = `${count(p.games, "game")} give a margin of <b>± ${p.ci_half_width_meq.toFixed(2)} mEq</b>, enough to reliably detect a difference of <b>${p.mde_80_meq.toFixed(1)} mEq</b> or more.`;
    if (document.activeElement !== $("f-margin")) $("f-margin").value = p.ci_half_width_meq.toFixed(2);
    document.querySelectorAll("[data-pairs]").forEach((b) => b.setAttribute("aria-pressed", String(Number(b.dataset.pairs) === p.pairs)));
  }

  function matchup(v) {
    const kind = isMatchModel(v.side1) ? "prob5" : "cubeful";
    if (v.plies1 >= 2 || v.plies2 >= 2) return `${kind}_2v1`;
    return isGnu(v.side2) ? `${kind}_vs_gnubg0` : `${kind}_0p`;
  }

  // --- Payload, estimate, summary

  function toNumber(value, integer) {
    const n = Number(String(value).trim().replace(/,(?=\d{3}\b)/g, "").replace(",", "."));
    return Number.isFinite(n) && String(value).trim() !== "" ? (integer ? Math.round(n) : n) : null;
  }

  /** Build exactly what the visible form describes, plus any problems found on the way. */
  function buildPayload() {
    const v = formValues();
    const job = JOBS[state.tool];
    const problems = [];
    const payload = { tool: state.tool, ...state.extras, ...(job.fixed || {}) };
    if (state.stage) payload.stage_id = state.stage.id;

    if (job.custom) {
      const match = isMatchModel(v.side1);
      const backend = matchBackend(v);
      if (!v.side1 || !v.side2) problems.push("Choose both models.");
      if (!(toNumber(v.pairs, true) >= 10)) problems.push("Mirrored pairs must be a number of at least 10.");
      return {
        problems,
        payload: {
          ...payload,
          game_mode: match ? "cubeless-money" : "cubeful-money",
          side1: v.side1,
          side2: v.side2,
          reference: state.extras.reference || production(match),
          pairs: toNumber(v.pairs, true),
          backend,
          workers: backend === "rust" ? 10 : 14,
          plies1: Number(v.plies1) || 0,
          plies2: isGnu(v.side2) ? 0 : Number(v.plies2) || 0,
          caffeinate: Boolean(v.caffeinate),
          // Without a name of its own, each evaluation would overwrite the last one's data.
          save_path: state.extras.save_path || v.save_path,
        },
      };
    }

    for (const id of [...job.main, ...job.more]) {
      const f = FIELDS[id];
      const label = (job.labels && job.labels[id]) || f.label;
      if (!fieldVisible(id, v)) continue;
      const raw = v[id];
      if (f.type === "bool") payload[id] = id === "cube_plies" ? Number(Boolean(raw)) : Boolean(raw);
      else if (f.type === "int" || f.type === "float") {
        const n = toNumber(raw, f.type === "int");
        if (n === null) problems.push(`${label} must be a number.`);
        else if (n < (f.min ?? 0)) problems.push(`${label} must be at least ${(f.min ?? 0).toLocaleString("en-US")}.`);
        else if (f.max !== undefined && n > f.max) problems.push(`${label} must be at most ${f.max}.`);
        else payload[id] = n;
      } else if (f.type === "shape") {
        const sizes = [].concat(raw).join(",").split(/[\s,]+/).filter(Boolean).map(Number);
        if (!sizes.length || sizes.some((n) => !Number.isInteger(n) || n <= 0)) problems.push("Network shape must be whole numbers separated by commas.");
        else payload.hidden = sizes;
      } else if (f.type === "lines") {
        payload[id] = [].concat(raw).join("\n").split("\n").map((s) => s.trim()).filter(Boolean);
        if (payload[id].length < 2) problems.push("List at least two checkpoints, one per line.");
        else if (payload[id].some((p) => p.includes("*"))) problems.push("Replace the wildcard with the full checkpoint paths.");
      } else {
        payload[id] = String(raw ?? "").trim() || null;
        if (!payload[id] && ((job.required || []).includes(id) || id === "save_path" || id === "bank_path")) problems.push(`${label} is empty.`);
      }
    }
    if (job.gameFromModel) {
      const path = payload.base_ckpt || payload.teacher_ckpt;
      const m = state.models.find((x) => x.path === path || x.bgnv_path === path);
      payload.game_mode = m ? ({ "cubeful-money": "cubeful-money", dmp: "dmp" }[m.track] || "cubeless-money") : v.game_mode;
    }
    // The estimate needs the shape of the starting model, which the form does not show.
    if (!payload.hidden && payload.base_ckpt) {
      const base = state.models.find((m) => m.path === payload.base_ckpt || m.bgnv_path === payload.base_ckpt);
      if (base) payload.hidden = layersOf(base);
      else if (v.hidden && [].concat(v.hidden).length) payload.hidden = [].concat(v.hidden).join(",").split(",").map(Number);
    }
    return { payload, problems };
  }

  let estimateTimer = null;
  let estimateToken = 0;

  function scheduleEstimate(delay = 200) {
    clearTimeout(estimateTimer);
    estimateTimer = setTimeout(runEstimate, delay);
  }

  async function runEstimate(margin = null) {
    const token = ++estimateToken;
    const { payload, problems } = buildPayload();
    if (problems.length && margin === null) {
      state.estimate = null;
      renderSummary();
      return;
    }
    try {
      if (state.tool === "variance") {
        const v = formValues();
        const power = await post("/api/power", { matchup: matchup(v), side1: v.side1, side2: v.side2, ...(margin ? { target_ci_meq: margin } : { pairs: payload.pairs }) });
        if (token !== estimateToken) return;
        state.power = power;
        if (margin) {
          v.pairs = power.pairs;
          payload.pairs = power.pairs;
          $("f-pairs").value = power.pairs;
        }
        renderPrecision();
      }
      const est = await post("/api/estimate", { ...payload, check_inputs: true });
      if (token !== estimateToken) return;
      state.estimate = est;
    } catch (err) {
      if (token !== estimateToken) return;
      state.estimate = { failed: err.message };
    }
    renderSummary();
  }

  function renderSummary() {
    const el = $("run-summary");
    const { problems } = buildPayload();
    const est = state.estimate;
    if (problems.length) {
      el.innerHTML = `<h2>Not ready to start</h2><ul class="lint">${problems.map((p) => `<li class="status status-bad">${esc(p)}</li>`).join("")}</ul>${reservationHtml()}<button type="button" class="btn btn-primary btn-block" disabled>Start run</button>`;
      return;
    }
    if (!est) {
      el.innerHTML = `<h2>Summary</h2><p class="muted">Estimating…</p>${reservationHtml()}`;
      return;
    }
    if (est.failed) {
      el.innerHTML = `<h2>Summary</h2><p class="status status-bad">The estimate failed: ${esc(est.failed)}</p>${reservationHtml()}<button type="button" class="btn" data-action="re-estimate">Try again</button>`;
      return;
    }
    let time = est.wall_clock_label;
    if (state.tool === "variance" && state.power) {
      const minutes = matchBackend(formValues()) === "rust" ? state.power.est_minutes_m4_rust : state.power.est_minutes_m4_neon;
      if (Number.isFinite(minutes)) time = `~${fmtDuration(minutes * 60)}`;
    }
    const rate = est.est_ep_per_sec > 0 ? `${C.fmtCompact(est.est_ep_per_sec)} games/s` : est.est_items_per_sec > 0 ? `${C.fmtCompact(est.est_items_per_sec)} ${state.tool === "variance" ? "pairs/s" : "positions/s"}` : "";
    const network = ["train_batch", "train_prob5", "distill", "collect_positions", "label_bank"].includes(state.tool);
    const pct = Math.min(100, (est.l2_mb_10t / 20) * 100);
    const tone = est.l2_mb_10t > 16 ? "bad" : est.l2_mb_10t > 15 ? "warn" : "good";
    const lint = [
      ...(est.errors || []).map((e) => `<li><span class="status status-bad">Blocks the start</span><p>${rich(e.message)}</p></li>`),
      ...(est.warnings || []).map((w) => `<li><span class="status status-${w.severity === "critical" ? "bad" : "warn"}">${w.severity === "critical" ? "Serious" : "Check"}</span><p>${rich(w.message)}${w.fix ? ` ${rich(w.fix)}` : ""}</p></li>`),
    ];
    const heavy = est.requires_reservation ?? (est.resources?.length > 0);
    const blocked = (est.errors || []).length > 0 || (heavy && !currentReservation());
    const live = activeRuns();
    el.innerHTML = `
      <h2>Summary</h2>
      <p class="big-number">${esc(estimateText(time)) || "—"}</p>
      <p class="muted">estimated on this Mac${rate ? ` at ${esc(rate)}` : ""}</p>
      ${
        network && est.l2_mb_10t
          ? `<div class="cache"><div class="cache-label"><span>L2 cache</span><b>${est.l2_mb_10t.toFixed(1)} of 16 MB</b></div>
             <div class="cache-bar"><i class="fill-${tone}" style="width:${pct}%"></i><span style="left:80%"></span></div>
             ${est.l2_mb_10t > 16 ? `<p class="hint">Too large for the shared cache, so it runs slower.</p>` : ""}</div>`
          : ""
      }
      ${lint.length ? `<ul class="lint">${lint.join("")}</ul>` : `<p class="status status-good">No problems found in these settings</p>`}
      ${live.length ? `<p class="notice">${esc(live[0].run_id)} is running. Two heavy jobs slow each other down, and the server may refuse the second.</p>` : ""}
      ${heavy ? reservationHtml() : ""}
      <button type="button" class="btn btn-primary btn-block" data-action="start" ${blocked ? "disabled" : ""}>Start run</button>
      <div><div class="cache-label"><span>Command</span><button type="button" class="btn btn-small" data-action="copy-command">Copy</button></div><pre class="command">${esc(est.command || "")}</pre></div>`;
  }

  async function startFromForm() {
    const estimate = state.estimate;
    if (!estimate) return;
    const heavy = estimate.requires_reservation ?? (estimate.resources?.length > 0);
    if (heavy) await loadReservation();
    if (estimate !== state.estimate) return;
    const { payload, problems } = buildPayload();
    if (problems.length || !state.estimate) return;
    // Keep the reservation the operator confirms even if polling updates the overview.
    const reservation = heavy ? currentReservation() : null;
    if (heavy && !reservation) return toast(reservationText(), "bad");
    const ok = await confirmAction({
      title: `${JOBS[state.tool].name}?`,
      message: `This starts now${state.tool === "variance" || !payload.save_path ? "" : ` and saves to ${payload.save_path}`}. Estimated time: ${($("run-summary").querySelector(".big-number") || {}).textContent || "unknown"}.`,
      reservation,
      command: state.estimate.command,
      action: "Start run",
    });
    if (ok) startJob(reservation ? { ...payload, reservation } : payload);
  }

  // ==========================================================================
  // System
  // ==========================================================================

  function renderSystem() {
    const sys = state.system;
    const checks = Object.values(sys.checks || {});
    const missing = checks.filter((c) => !c.ok);
    $("system-lede").textContent = missing.length ? `${count(missing.length, "component")} missing: ${missing.map((c) => c.label).join(", ")}. Jobs that need them will not start.` : `All ${checks.length} components are ready.`;
    $("checks").innerHTML = checks
      .slice()
      .sort((a, b) => a.ok - b.ok)
      .map((c) => `<li><span class="status status-${c.ok ? "good" : "bad"}">${c.ok ? "Ready" : "Missing"}</span><div><b>${esc(c.label)}</b><p>${esc(c.detail || "")}</p>${c.path ? `<code>${esc(c.path.replace(`${sys.repo_root}/`, ""))}</code>` : ""}</div></li>`)
      .join("");
    const fact = (label, value) => `<div><dt>${label}</dt><dd>${esc(value)}</dd></div>`;
    $("host-facts").innerHTML = [
      fact("Name", sys.host || "Unknown"),
      fact("Processor", `${sys.cpu_count || "?"} cores, ${sys.l2_budget_mb} MB shared L2 cache`),
      fact("Free disk space", Number.isFinite(sys.disk_free_gb) ? `${Math.round(sys.disk_free_gb).toLocaleString("en-US")} GB` : "Unknown"),
      fact("Repository", sys.repo_root || ""),
      fact("Version", `${sys.about && sys.about.version ? `${sys.about.version}, ` : ""}${sys.git_branch || ""} at ${sys.git_commit || "unknown commit"}`),
    ].join("");
  }

  // ==========================================================================
  // About
  // ==========================================================================

  /** The dialog's rows, also used for the copied text. The Mac's name and folders stay out of it. */
  function aboutFacts() {
    const sys = state.system || {};
    const a = sys.about || {};
    const known = (rows) => rows.filter(([, value]) => value);
    const branch = sys.git_branch && sys.git_branch !== "unknown" ? sys.git_branch : "";
    return {
      version: known([
        ["Version", a.version || "Unknown"],
        ["Git commit", a.commit || "Unknown"],
        ["Committed", a.commit_date && `${a.commit_date}${branch ? ` on ${branch}` : ""}`],
        ["Local changes", { true: "Yes, tracked files differ from this commit", false: "None" }[a.modified]],
      ]),
      tech: known([
        ["C API", a.c_api_abi && `ABI version ${a.c_api_abi}`],
        ["Python", a.python || "No .venv found"],
        ["PyTorch", a.torch || "Not installed"],
        ["MLX", a.mlx || "Not installed"],
        ["macOS", a.macos],
        ["Processor", [a.chip, sys.cpu_count && `${sys.cpu_count} cores`].filter(Boolean).join(", ")],
      ]),
      copyright: [a.copyright && `Copyright ${a.copyright.replace(/^\(c\)/i, "©")}`, a.license].filter(Boolean).join(". "),
    };
  }

  function openAbout() {
    const dlg = $("about");
    if (dlg.open) return;
    if (!state.system) {
      toast("Version details are still loading. Try again in a moment.");
      return;
    }
    const { version, tech, copyright } = aboutFacts();
    const rows = (facts) => facts.map(([label, value]) => `<div><dt>${esc(label)}</dt><dd>${esc(value)}</dd></div>`).join("");
    $("about-version").innerHTML = rows(version);
    $("about-tech").innerHTML = rows(tech);
    $("about-copyright").textContent = copyright;
    $("about-copy").textContent = "Copy details";
    dlg.showModal();
  }

  async function copyAbout() {
    const { version, tech, copyright } = aboutFacts();
    const text = ["PureTD", ...[...version, ...tech].map(([label, value]) => `${label}: ${value}`), copyright].join("\n");
    // The page behind an open dialog is dimmed, so the button itself confirms.
    if (await copy(text, "Details")) $("about-copy").textContent = "Copied";
  }

  // ==========================================================================
  // Live updates (server-sent events)
  // ==========================================================================

  let paintTimer = null;
  const paintSoon = () => {
    paintTimer ??= setTimeout(() => {
      paintTimer = null;
      renderShell();
      if (state.view === "run") {
        renderRunHead();
        renderRunCharts();
      } else if (state.view === "overview") {
        // Replace only the live cards; keep keyboard focus elsewhere on the page.
        for (const run of activeRuns()) {
          const card = document.querySelector(`[data-live="${CSS.escape(run.run_id)}"]`);
          if (card && !card.contains(document.activeElement)) card.outerHTML = liveCard(run);
        }
      }
    }, 200);
  };

  let logTimer = null;

  const LIVE_KEYS = ["episodes", "total_episodes", "items", "total_items", "ep_per_sec", "loss", "val_loss", "lr", "elapsed_s", "eta_s", "total_rounds", "collect_s", "train_s", "pool_size", "avg_game_len", "discarded_overlong", "collector_backend"];

  function mergeMetric(run, d) {
    for (const k of LIVE_KEYS) if (d[k] !== undefined && d[k] !== null) run[k] = d[k];
    if (d.items_per_sec && !d.ep_per_sec) run.ep_per_sec = d.items_per_sec;
    if (d.round ?? d.epoch) run.current_round = d.round ?? d.epoch;
    if (run.collect_s + run.train_s > 0) run.collect_pct = (run.collect_s / (run.collect_s + run.train_s)) * 100;
    const done = run.total_episodes > 0 ? run.episodes / run.total_episodes : run.total_items > 0 ? run.items / run.total_items : null;
    if (Number.isFinite(done)) run.progress_pct = Math.min(100, done * 100);
  }

  function connect() {
    const es = new EventSource("/api/events");
    state.sse = es;
    const live = () => setConnection("good", "Live");
    es.onopen = () => {
      if (state.retryMs > 1500) refresh(); // catch up on anything missed while offline
      state.retryMs = 1500;
      live();
    };
    es.onerror = async () => {
      setConnection("bad", "Disconnected, retrying");
      es.close();
      // EventSource hides HTTP status codes. Check for a restart before retrying.
      const session = await fetch("/api/session").catch(() => null);
      if (session?.status === 401) return location.reload();
      setTimeout(connect, state.retryMs);
      state.retryMs = Math.min(10000, state.retryMs * 1.5);
    };
    const on = (name, fn) =>
      es.addEventListener(name, (evt) => {
        let msg;
        try {
          msg = JSON.parse(evt.data);
        } catch {
          return;
        }
        fn(msg);
      });

    on("auto_eval", (msg) => {
      if (msg.error) toast(`Checkpoint evaluation blocked. ${msg.error}`, "bad");
    });
    on("job_status", (msg) => {
      if (!msg.run_id) return;
      if (msg.status === "stopping") state.stopping.add(msg.run_id);
      else state.stopping.delete(msg.run_id);
      if (msg.status === "interrupted") toast(`${msg.run_id} is saved and can resume`, "good");
      if (msg.status === "failed") toast(msg.error || `${msg.run_id} failed. Open it to read the log.`, "bad");
      if (msg.status === "completed") toast(`${msg.run_id} is done`, "good");
      refresh();
    });
    on("metric", (msg) => {
      const d = msg.data;
      if (!msg.run_id || !d) return;
      const listed = state.runs.find((r) => r.run_id === msg.run_id);
      const step = d.event !== "checkpoint" && d.event !== "eval";
      if (listed && step) mergeMetric(listed, d);
      if (listed && d.event === "eval") listed.latest_eval = d;
      if (state.runId === msg.run_id && state.run) {
        const bucket = d.event === "checkpoint" ? "checkpoints" : d.event === "eval" ? "evals" : "series";
        (state.run[bucket] ??= []).push(d);
        if (step) mergeMetric(state.run.run, d);
      }
      paintSoon();
    });
    on("log", (msg) => {
      if (msg.run_id !== state.runId || typeof msg.line !== "string") return;
      state.log.push(msg.line);
      if (state.log.length > 1500) state.log.splice(0, 300);
      if (state.view === "run") logTimer ??= setTimeout(() => ((logTimer = null), renderLog()), 100);
    });
  }

  // ==========================================================================
  // Events
  // ==========================================================================

  const adviceItem = (el) => ((state.advisor && state.advisor.items) || [])[Number(el.dataset.id)];

  const ACTIONS = {
    skip: (el, evt) => {
      evt.preventDefault();
      $("main").focus();
    },
    about: openAbout,
    "copy-about": copyAbout,
    refresh: () => refresh(),
    recheck: async () => {
      await refresh({ recheck: true });
      toast("Checked this Mac again");
    },
    pause: (el) => pauseRun(el.dataset.id),
    force: (el) => forceStop(el.dataset.id),
    cancel: (el) => cancelQueued(el.dataset.id),
    resume: (el) => resumeRun(el.dataset.id),
    "show-stage": (el, evt) => {
      evt.preventDefault();
      state.stageId = el.dataset.id;
      for (const [id, t] of Object.entries((state.pipeline && state.pipeline.tracks) || {})) if (id === (state.run && state.view === "run" && state.run.run.track) && t.stages.some((s) => s.id === state.stageId)) state.track = id;
      renderShell();
      location.hash = "#roadmap";
    },
    "prepare-stage": (el) => {
      const s = trackPlan().stages.find((x) => x.id === el.dataset.id);
      if (s && s.composer_preset) prepare({ ...s.composer_preset, stage_id: s.id }, s);
    },
    "advice-run": (el) => {
      const { payload } = adviceItem(el).composer_action;
      prepare(payload, ((trackPlan() || {}).stages || []).find((s) => s.id === payload.stage_id));
    },
    "advice-eval": async (el) => {
      const p = adviceItem(el).power_action;
      let pairs = p.pairs;
      if (!pairs) pairs = (await post("/api/power", { matchup: p.matchup, target_ci_meq: p.target_ci_meq }).catch(() => ({}))).pairs;
      const values = { tool: "variance", pairs: pairs || 5000 };
      for (const side of ["side1", "side2"]) if (p[side]) values[side] = p[side];
      prepare(values);
    },
    "evaluate-pair": () => prepare({ tool: "variance", side1: state.diffA, side2: state.diffB }),
    "swap-models": () => {
      [state.diffA, state.diffB] = [state.diffB, state.diffA];
      renderModelResults();
      renderDiff();
    },
    "runs-more": () => {
      state.runsShown += 50;
      renderRunRows();
    },
    "clear-runs": () => {
      $("runs-search").value = "";
      $("runs-kind").value = "all";
      $("runs-status").value = "all";
      renderRunRows();
    },
    "clear-compare": () => {
      state.compare.clear();
      renderRunRows();
      renderCompare();
    },
    "clear-models": () => {
      $("models-search").value = "";
      $("models-track").value = "all";
      $("models-category").value = "all";
      renderModelResults();
    },
    "detach-stage": () => {
      state.stage = null;
      renderForm();
    },
    "reset-form": () => {
      delete state.forms[state.tool];
      state.stage = null;
      state.extras = {};
      renderNew();
    },
    "re-estimate": () => scheduleEstimate(0),
    start: () => startFromForm(),
    "copy-command": () => copy(state.estimate.command, "Command"),
    "copy-run-command": () => copy(state.run.run.command, "Command"),
    "copy-resume": () => copy(state.run.run.resume_command, "Resume command"),
    "copy-stage": () => copy(trackPlan().stages.find((s) => s.id === state.stageId).command, "Command"),
    "copy-log": () => copy(state.log.join("\n"), "Log"),
  };

  function onClick(evt) {
    const el = evt.target.closest("[data-action],[data-stage],[data-lineage],[data-track],[data-sort],[data-pick],[data-pareto-x],[data-models-tab],[data-pairs]");
    if (!el || el.disabled) return;
    const d = el.dataset;
    if (d.action) ACTIONS[d.action](el, evt);
    else if (d.stage) {
      state.stageId = d.stage;
      document.querySelectorAll("#roadmap-chart [data-stage]").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.stage === d.stage)));
      renderStage();
    } else if (d.lineage) {
      if (state.diffA !== d.lineage) chooseModel("A", d.lineage);
      location.hash = "#models/compare";
    } else if (d.track) {
      state.track = d.track;
      state.forms = {}; // defaults depend on the game
      save("puretd-track", d.track);
      renderShell();
      renderView();
      loadAdvisor();
    } else if (d.sort) {
      const col = MODEL_COLUMNS.find((c) => c.key === d.sort);
      state.sort = { key: d.sort, dir: state.sort.key === d.sort ? -state.sort.dir : col.desc ? -1 : 1 };
      renderModelResults();
      const again = document.querySelector(`[data-sort="${d.sort}"]`);
      if (again) again.focus();
    } else if (d.pick) {
      chooseModel(d.pick, d.id);
      const again = document.querySelector(`[data-pick="${d.pick}"][data-id="${CSS.escape(d.id)}"]`);
      if (again) again.focus();
    } else if (d.paretoX) {
      state.paretoX = d.paretoX;
      document.querySelectorAll("[data-pareto-x]").forEach((b) => b.setAttribute("aria-pressed", String(b === el)));
      renderModelResults();
    } else if (d.modelsTab) location.hash = `#models/${d.modelsTab}`;
    else if (d.pairs) {
      formValues().pairs = Number(d.pairs);
      $("f-pairs").value = d.pairs;
      scheduleEstimate(0);
    }
  }

  function onFormInput(evt) {
    const el = evt.target;
    if (el.id === "f-margin") {
      const margin = toNumber(el.value, false);
      if (margin > 0) {
        clearTimeout(estimateTimer);
        estimateTimer = setTimeout(() => runEstimate(margin), 350);
      }
      return;
    }
    const id = el.dataset.field;
    if (!id) return;
    const v = formValues();
    v[id] = el.type === "checkbox" ? el.checked : ["plies1", "plies2"].includes(id) ? Number(el.value) : el.value;
    if (state.tool === "export_bgnv" && id === "base_ckpt") v.save_path = $("f-save_path").value = exportPath(v.base_ckpt);
    // These fields decide which other fields apply.
    if (evt.type === "change" && ["base_ckpt", "expand", "use_bank_targets", "oneply", "game_mode", "include_siblings", "side2"].includes(id)) {
      renderForm();
      const again = $("run-form").querySelector(`[data-field="${id}"]`);
      if (again) again.focus();
    }
    updateHints();
    scheduleEstimate();
  }

  function wire() {
    document.addEventListener("click", onClick);
    window.addEventListener("hashchange", route);
    $("run-form").addEventListener("input", onFormInput);
    $("run-form").addEventListener("change", onFormInput);
    $("run-form").addEventListener("submit", (evt) => evt.preventDefault());
    $("job-picker").addEventListener("change", (evt) => {
      state.tool = evt.target.value;
      state.stage = null;
      state.extras = {};
      state.estimate = null;
      state.power = null;
      renderForm();
      renderSummary();
      scheduleEstimate(0);
    });

    const resetRuns = () => {
      state.runsShown = 50;
      renderRunRows();
    };
    ["runs-search", "runs-kind", "runs-status"].forEach((id) => $(id).addEventListener("input", resetRuns));
    $("runs-body").addEventListener("change", (evt) => {
      const id = evt.target.dataset.compare;
      if (!id) return;
      if (evt.target.checked && state.compare.size >= 4) {
        evt.target.checked = false;
        toast("You can compare up to four runs. Untick one first.");
        return;
      }
      state.compare[evt.target.checked ? "add" : "delete"](id);
      renderCompare();
    });
    $("runs-compare").addEventListener("change", (evt) => {
      if (evt.target.id !== "compare-metric") return;
      state.compareMetric = evt.target.value;
      renderCompare();
    });

    ["models-search", "models-track", "models-category"].forEach((id) => $(id).addEventListener("input", renderModelResults));
    $("diff-a").addEventListener("change", (evt) => chooseModel("A", evt.target.value));
    $("diff-b").addEventListener("change", (evt) => chooseModel("B", evt.target.value));
    $("models-tabs").addEventListener("keydown", (evt) => {
      const tabs = ["compare", "lineage", "reference"];
      const step = { ArrowRight: 1, ArrowLeft: -1 }[evt.key];
      if (!step) return;
      const next = tabs[(tabs.indexOf(state.modelsTab) + step + tabs.length) % tabs.length];
      location.hash = `#models/${next}`;
      $(`tab-${next}`).focus();
    });

    $("log-filter").addEventListener("input", renderLog);
    $("log-follow").addEventListener("change", renderLog);
    $("run-charts").addEventListener("change", (evt) => evt.target.id === "loss-log" && renderRunCharts());
    $("run-table").addEventListener("toggle", () => state.run && renderRunCharts());

    const theme = $("theme-select");
    theme.value = document.documentElement.dataset.theme || "auto";
    theme.addEventListener("change", () => {
      if (theme.value === "auto") delete document.documentElement.dataset.theme;
      else document.documentElement.dataset.theme = theme.value;
      save("puretd-theme", theme.value);
    });

    let width = window.innerWidth;
    let timer = null;
    window.addEventListener("resize", () => {
      if (window.innerWidth === width) return;
      width = window.innerWidth;
      clearTimeout(timer);
      timer = setTimeout(() => {
        if (!state.loaded) return;
        if (state.view === "run") state.run && renderRunCharts();
        else if (["runs", "models", "roadmap"].includes(state.view)) renderView();
      }, 150);
    });
  }

  async function start() {
    const key = location.hash.match(/^#session=([A-Za-z0-9_-]+)$/);
    if (key) history.replaceState(null, "", location.pathname);
    try {
      const res = await fetch("/api/session", key ? {
        method: "POST",
        headers: { Authorization: `Bearer ${key[1]}`, "Content-Type": "application/json" },
        body: "{}",
      } : {});
      if (!res.ok) return lockDashboard();
    } catch {
      return lockDashboard();
    }
    wire();
    route();
    refresh();
    connect();
    const recheckReservation = () => !document.hidden && ["overview", "new"].includes(state.view) && loadReservation();
    document.addEventListener("visibilitychange", recheckReservation);
    setInterval(recheckReservation, 30000);
    setInterval(() => {
      if (!document.hidden && ["overview", "runs", "run"].includes(state.view)
          && state.runs.some((run) => run.recovered && (run.active || run.status === "held"))) refresh();
    }, 10000);
  }

  // Opening a fresh link in this tab may change only the fragment.
  window.addEventListener("hashchange", (event) => {
    if (location.hash.startsWith("#session=")) {
      event.stopImmediatePropagation();
      location.reload();
    }
  }, true);
  start();
})();
