# PureTD Grandmaster Control Room (Web App)

The **PureTD Grandmaster Control Room** (`tools/training_dashboard.py`) is a zero-dependency local web application that visualizes your entire training pipeline, streams real-time telemetry, compares real checkpoints on a strength-vs-latency Pareto frontier, diagnoses bottlenecks, and lets you safely launch, pause, and resume runs with one click.

> **New to PureTD?** Complete the 5-minute build in [Getting Started](getting-started.md) first, or browse the [Documentation Hub](README.md).

## Table of Contents

1. [Launching the Web App](#1-launching-the-web-app)
2. [View 1 — Command Center (Live Status & Progress)](#2-view-1--command-center-live-status--progress)
3. [View 2 — Grandmaster Pipeline (Interactive DAG)](#3-view-2--grandmaster-pipeline-interactive-dag)
4. [View 3 — Steering & Run Composer](#4-view-3--steering--run-composer)
5. [View 4 — Models & Pareto Frontier](#5-view-4--models--pareto-frontier)
6. [View 5 — Run History & Lineage](#6-view-5--run-history--lineage)
7. [View 6 — System & Certification Gates](#7-view-6--system--certification-gates)
8. [How Interruption, Save & Pause, and One-Click Resume Work](#8-how-interruption-save--pause-and-one-click-resume-work)

---

## 1. Launching the Web App

Start the local server from the `puretd` root (no Node.js, npm, or extra Python packages required):

```bash
.venv/bin/python tools/training_dashboard.py --host 127.0.0.1 --port 8765 --open
```

> **Apple Silicon Metal Tip:** Start the dashboard from a normal macOS Terminal window so child jobs launched with `--device mlx` have full Metal GPU access.

The top status ribbon remains visible across every tab, displaying the active track (`Cubeful Money` / `Prob5 Match`), live active-job indicator, M4 Pro hardware readiness pills (`L2 16MB`, `NEON OK`, `MLX GPU`), and live **SSE** connection status.

---

## 2. View 1 — Command Center (Live Status & Progress)

The **Command Center** gives you real-time visibility into an active training, distillation, labeling, or evaluation job (or quick-start actions when idle):

![PureTD Command Center](assets/dashboard-command-center.png)

- **KPI Strip:** Active stage, progress (`episodes / total` + ETA), live throughput (`ep/s`), current loss & learning rate, and a **Collect vs. Train Bottleneck Bar** showing exact CPU NEON vs. MLX GPU split.
- **Interactive SVG Charts:** Dual-axis Loss & LR (with log-Y toggle), Throughput & Pool Size / Avg Game Length, and per-round Collect vs. Train stacked bars.
- **Live Terminal Log & Steering Insights:** Auto-scrolling stdout/stderr viewer beside real-time diagnostic alerts and run checkpoints/evals.

---

## 3. View 2 — Grandmaster Pipeline (Interactive DAG)

Switch between **`Cubeful Money`** and **`Prob5 Match`** tracks to inspect all 12 stages across **Pre-flight → Phase 0 → Phase 1 → Phase 2 (ExIt R1) → Phase 3 (ExIt R2 & Match) → Tier-3 Certification**:

![Grandmaster Pipeline DAG](assets/dashboard-pipeline.png)

- Each stage node automatically detects its status (`not_started`, `running`, `completed`, or `resumable`) from your real checkpoints and `runs/*/metrics.jsonl` history.
- Click any node (such as **`ExIt Bank R1`**) to open the **Stage Inspector** showing exact parent/target artifacts, M4 Pro wall-clock estimate, promotion gate criteria, copyable CLI command, **Prefill in Composer**, **Run Stage Now**, or **Resume Stage**.

---

## 4. View 3 — Steering & Run Composer

This view turns PureTD's measured training physics into concrete steering guidance and safe run generation:

![Steering Advisor and Run Composer](assets/dashboard-steering-composer.png)

- **Steering Advisor Feed:** Automatically detects NaN/loss spikes, accidental Python-collector fallbacks, 0-ply loss floors, M4 Pro E-core stragglers (`BG_COLLECT_CHUNK_EPS=4`), untapped `5L → 4L` distillation, the `cube_plies=0` blindspot, SWA eligibility, and interrupted resumable runs — each with a one-click **Apply to Composer** or **Resume Run** button.
- **Interactive Command & LR Composer:** Pick any allowlisted tool (`train_batch`, `train_prob5`, `distill`, `collect_positions`, `label_bank`, `average_checkpoints`, `variance`, `export_bgnv`), tune architecture/LR/episodes/1-ply options (including `--cube-plies 1` for cubeful `--oneply`), and watch:
  - the **M4 Pro 16 MB L2 Cache Bar** update live (`CHUNK_ROWS=72` vs `144`),
  - estimated M4 Pro wall-clock time & `ep/s`,
  - real-time safety warnings (e.g., `--boltzmann-temp` trap or L2 cache spill), and
  - the exact copyable `caffeinate -i ... --auto-resume --save-every-minutes 15` command ready to launch.
- **VR H2H Statistical Power Calculator:** Drag the target 95% CI slider (or enter paired games) to compute exact 80%-power MDE and M4 Pro runtime (`neon` vs `rust`) with one-click evaluation launch.

---

## 5. View 4 — Models & Pareto Frontier

Compare every real checkpoint across `best_models/`, `best_models/experimental/`, `working_models/`, and `models/`:

![Models and Pareto Frontier](assets/dashboard-models-pareto.png)

- **Pareto Scatter Plot:** Plots `mEq vs gnubg 0-ply` against `Est. 2-Ply Latency (ms)` or `Params` with the **M4 Pro 16 MB L2 Knee** marker and interactive hover tooltips.
- **Side-by-Side 2-Model Diff:** Select any two checkpoints to inspect exact parameter/L2/latency/strength deltas, formatted `train_params` differences, and launch **Tier-1 (10k games, ~1 min)** or **Tier-2 (50k games)** VR H2H directly.
- **Sortable Model Leaderboard:** Filter by track or search by architecture/MD5.

---

## 6. View 5 — Run History & Lineage

- Filter all historical and active runs (`running`, `interrupted`, `completed`, `failed`, `stopped`).
- Select **2 to 4 runs** to overlay their Loss or Throughput curves on one normalized SVG chart.
- Inspect the **Checkpoint Lineage Tree** visualizing `parent → expanded / distilled / polished / SWA → child` ancestry.

---

## 7. View 6 — System & Certification Gates

Verify local Apple Silicon environment health and track the exact Tier 1 / Tier 2 / Tier 3 statistical gates required before promoting weights to production or NeonDojo:

![System Health and Certification Gates](assets/dashboard-system-gates.png)

---

## 8. How Interruption, Save & Pause, and One-Click Resume Work

1. **Save & Pause (Graceful Stop):** Clicking **Save & Pause** sends `SIGTERM` and waits up to 20 seconds (60 seconds for 1-ply trainers) for the trainer or `label_bank` to finish its current step and atomically flush an interrupt checkpoint + `.resume.pt` / `.partial.npz` sidecar (revealing an optional **Force Kill** fallback only if a process hangs).
2. **Automatic Resume Detection** looks for a `.resume.pt` sidecar, a saved `.pt` checkpoint or a partial ExIt bank. The labeler can restore a clean pause from `.partial.npz` and replay complete batches from `.partial.shards` after a crash. Keep both files next to the original output if both exist.
3. **One-Click Resume** relaunches the job with `--resume-state` or `label_bank --resume` and records its parent run. For label banks the dashboard recovers the teacher, seed, position counts, sibling settings and rollout options from the launch record. This also works for command-line runs that log to `runs/<run_id>/metrics.jsonl`. The new run writes its own log.
4. **Queued Dependents Survive Pause & Resume:** Jobs queued behind a paused or interrupted run keep waiting while it can be resumed, and follow the resumed run's new run ID once you click **Resume Run** (including jobs you queue during or after the resume). If the interrupted run has nothing to resume from, its queued dependents and their own dependents are cancelled.
