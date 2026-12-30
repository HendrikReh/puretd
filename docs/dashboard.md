# PureTD Grandmaster Control Room (Web App)

The Control Room runs locally on your Mac. Use it to follow training, compare
models, and start, pause or resume a run.

> **First visit?** [Set up PureTD](getting-started.md) before launching the dashboard.

## Table of Contents

1. [Launching the Web App](#1-launching-the-web-app)
2. [Overview](#2-overview)
3. [Runs](#3-runs)
4. [Models](#4-models)
5. [Roadmap](#5-roadmap)
6. [New Run](#6-new-run)
7. [System](#7-system)
8. [Pausing and Resuming](#8-pausing-and-resuming)

---

## 1. Launching the Web App

Start the local server from the `puretd` root (no Node.js, npm, or extra Python packages required):

```bash
.venv/bin/python tools/training_dashboard.py --host 127.0.0.1 --port 8765 --open
```

**Use the link for this launch.** `--open` signs this browser in automatically. Without it, an interactive terminal prints a private link. Keep it out of tickets, screenshots and shared logs. Redirected output contains only the public address and startup information. Opening the plain address in a fresh browser shows a locked page. After a restart, open the new link once before using bookmarks.

The server accepts `127.0.0.1`, `localhost` (mapped to `127.0.0.1`) and `::1`. Use the exact address and port from the launcher. Keep the service on a trusted local machine with a trusted checkout, tools, checkpoints and user account. Other local programs can access loopback traffic or cookies shared across ports. Avoid forwarding the port.

### Local API clients

The browser removes the launch secret from the URL fragment and exchanges it for an HTTP-only session cookie scoped to `/api/`. Browser writes require the dashboard origin. The cookie covers live events and expires on the server when the process exits.

Local scripts can send the current launch secret in the `Authorization` header using the `Bearer` scheme. Keep it out of query strings and command history. Only static files and `GET /api/health` are public. Health reports `ok`, `version` and `busy` so the suite can check for active jobs without seeing their details. Send POST bodies as UTF-8 JSON objects with `Content-Type: application/json` and a content length of at most 2 MiB. Duplicate fields and non-finite numbers are rejected.

### Job files and settings

| Purpose | Location |
| --- | --- |
| Read model checkpoints | `.pt` files in `best_models/`, `models/` or `working_models/` |
| Train, distill or average | `working_models/*.pt` with resume state beside the checkpoint |
| Collect, label or read position banks | `working_models/*.npz` with partial files beside the bank |
| Export or read BGNV models | `local-exports/*.bin`. The bearoff database is reserved for input. |
| Save comparisons | `logs/*.npz` or the server-managed result under `runs/<run_id>/` |

Use ordinary files and directories within the checkout. The dashboard skips symbolic links. For an older run stored elsewhere, resume from the command line or move the complete set of files into the supported locations and update the recipe. A chain can contain up to 64 jobs. The launcher accepts known job options and a limited set of numeric environment settings plus evaluation priority. Configure an alternate GNUbg executable with `GNUBG_CMD` in the trusted terminal before starting the server.

> **Apple Silicon Metal Tip:** Start the dashboard from a normal macOS Terminal window so child jobs launched with `--device mlx` have full Metal GPU access.

The sidebar stays visible on every page. It shows the running job, the connection to the server and the current Git commit. **About PureTD** opens a dialog with the version, the full commit, the copyright and technical details such as the PyTorch, MLX and macOS versions. **Copy details** copies them for a bug report, without the name of your Mac or any folders. The theme follows macOS unless you choose light or dark. Every page and every run has its own address, so you can bookmark it or use the browser's Back button.

---

## 2. Overview

**Overview** answers three questions: what is running, what finished, and what to do next.

![Overview with the next roadmap step, recent results and suggestions](assets/dashboard-overview.png)

- **Running jobs** show progress, time left, speed and loss, with **Open run** and **Save and pause**. Queued jobs are listed under **Up next**.
- **Next step** offers a paused run first, then the next open step on the roadmap. Switch between **Money** and **Match (Prob5)** at the top right.
- **Recent runs** show their results. For an evaluation that means the difference in mEq, its 95% margin and which model is stronger.
- **Suggestions** come from the steering advisor. It looks for loss spikes, a slow Python collector, untapped distillation, checkpoints ready for averaging and runs that can resume. **Why** shows the evidence.

---

## 3. Runs

Search all recorded runs, or filter them by type and status. Tick two to four runs to compare them: training runs share one chart, and evaluations line up by their 95% intervals.

Open a run for its charts, log, settings and checkpoints. The page shows only what that job recorded.

![A training run with its loss, learning rate and speed](assets/dashboard-run.png)

- **Training and distillation** show loss, learning rate, speed and time per round. Each measure has its own chart. Hover over a chart, or select it and use the arrow keys, to read values. The same numbers are available as a table.
- **Evaluations** open with the verdict, the 95% interval and two quality checks: dice luck (`|pair_z| < 3`) and overlong games. The sign is from model A's point of view, so a positive result means that A is stronger.
- **The log** can be filtered, copied and followed live.

---

## 4. Models

Compare the checkpoints in `best_models/`, `best_models/experimental/`, `working_models/` and `models/`.

![Strength against speed, with two models compared side by side](assets/dashboard-models.png)

- **Compare** plots strength against GNU Backgammon 0-ply by move time or size. Choose models A and B in the chart, the table or the menus to see their differences. **Set up a match between A and B** opens an evaluation with both models filled in.
- **Lineage** lists each checkpoint under the one it was trained from.
- **Reference results** lists the published benchmark figures.

---

## 5. Roadmap

The roadmap shows all 12 steps for money play or match play, from the pre-flight check to Tier-3 certification.

![The money roadmap with one step selected](assets/dashboard-roadmap.png)

- The status of each step comes from your checkpoints and `runs/*/metrics.jsonl`: **Done**, **Running**, **Paused**, **Ready** or **Waiting** for an earlier step.
- Select a step to see its goal, expected duration, input and output files, command and pass criteria. **Review settings** fills in the New run form. Nothing starts until you confirm it there.
- The three evaluation tiers that a model must pass are listed below the roadmap. See [Evaluation and Gates](evaluation-and-gates.md) for the statistics behind them.

---

## 6. New Run

Choose one of eight jobs. The form shows the settings that job uses, with the less common ones under **More settings**.

![Settings and summary for a new training run](assets/dashboard-new-run.png)

- The **Summary** estimates the duration, checks the settings and shows the exact command. For training and labelling it also shows how much of the 16 MB L2 cache the network needs.
- Missing input files and unsafe settings appear before you start. **Start run** stays disabled until every blocking problem is fixed, and asks for confirmation.
- **Compare two models** asks how precise the result should be. Choose a tier, a number of mirrored pairs or a margin of error, and the form works out the others.

### Reserve the shared Mac

Training, distillation, collecting positions, bank labelling and model comparisons require a [Mac reservation](https://github.com/HendrikReh/puretd/blob/main/experiments/suite/README.md#reserve-the-mac). This includes resumed runs and any job that requests an automatic checkpoint evaluation. You can still estimate settings, average checkpoints, export BGNV files, pause or stop a worker when the queue is unavailable.

1. Prepare the run plan and check `python3 tools/suite_queue.py status`. Choose a unique suite run ID and an owner identifying your session or branch. Use `reserve` as described in the register.
2. Check the owner, suite run ID and first 12 characters of the plan digest in **Overview** or **Summary**. Refresh after reserving the Mac. Start or resume only work covered by your plan. Type the owner into the confirmation dialog.
3. Keep the reservation and its original plan file in place through all steps and evaluations. Use `finish` with a report after all workers have stopped. The dashboard leaves both reservation operations to you.

The dashboard checks the active reservation and hashes the recorded plan file immediately before each launch. A stale confirmation, a changed plan or an unreadable queue blocks the launch. Existing workers continue. A queued job keeps its original reservation even when its parent resumes under a new one. If validation fails at launch, the job fails and dependent steps are cancelled. Submit those steps again under the correct reservation.

#### API requests

Send a top-level `reservation` object with exactly `run_id`, `owner` and `plan_sha256` for heavy starts and resumes. Use the values from the original `reserve` result, including the full digest. The suite run ID identifies the reserved workflow. The job's own `run_id` identifies an individual dashboard process. Send one reservation alongside `steps` for a chain containing any heavy step. The server checks it before starting the first step. Automatic evaluations inherit the parent's reservation. Local concurrency options cannot bypass the check.

A missing or mismatched reservation returns HTTP 409. An unreadable queue or plan returns HTTP 503. Check the reservation and original plan before resubmitting. The owner is a coordination label. The dashboard session controls access to the API.


---

## 7. System

**System** checks the Python environment, MLX, the NEON library, the Rust engine, the bearoff database, GNU Backgammon and the labeler. Missing components come first. **Check again** repeats the checks.

---

## 8. Pausing and Resuming

1. **Save and pause** asks for confirmation, then sends `SIGTERM`. The trainer or `label_bank` finishes its current step and saves a checkpoint with its `.resume.pt` or `.partial.npz` file. This can take up to 20 seconds, or 60 seconds for 1-ply trainers. **Force stop** appears while the run is saving. Use it only if the run hangs, because it loses everything since the last autosave.
2. **Finding a resumable run:** The dashboard looks for a `.resume.pt` file, a saved `.pt` checkpoint or a partial ExIt bank. The labeler can restore a clean pause from `.partial.npz` and replay complete batches from `.partial.shards` after a crash. Keep both files next to the original output if both exist.
3. **Resume run** relaunches the job with `--resume-state` or `label_bank --resume` and records its parent run. For label banks the dashboard recovers the teacher, seed, position counts, sibling settings and rollout options from the launch record. This also works for command-line runs that log to `runs/<run_id>/metrics.jsonl`. The new run writes its own log.
4. **Queued jobs:** Jobs queued behind a paused or interrupted run keep waiting while it can be resumed, and follow the resumed run's new run ID (including jobs you queue during or after the resume). If the interrupted run has nothing to resume from, its queued dependents and their own dependents are cancelled.

### After a restart

Each dashboard job has a unique execution ID in `runs/<run_id>/job_meta.json`. The dashboard replaces this file atomically as the job changes state. A launch requires a saved starting record. Python workers include the execution ID in their start and end events. Resuming creates a new run and a new execution ID.

When you reopen the dashboard, check **Runs** before starting work.

| Status | What to do |
| --- | --- |
| Running elsewhere | The worker’s process ID, group and start time match. Watch its progress here. Use the original dashboard for controls if that session is still available. |
| Ownership unknown | The dashboard cannot confirm who owns the worker or whether its group has exited. Check the original session, Activity Monitor and the run log. A reused process ID alone cannot identify a worker. |
| On hold | An earlier session queued this job. Check that session and its dependencies before resubmitting. The new session never replays the old queue. |

The first two states keep `/api/health` busy and block heavy launches, even with `allow_concurrent`. The dashboard checks again as you view the runs. It sends signals only to workers it launched in the current session. Closing the dashboard normally cancels its own queue and requests a graceful stop for its own workers. A crash can leave a worker running or interrupt it before its final save.

Once the worker and its group have exited, the dashboard uses the final job record or an explicit end event to determine the outcome. Without a confirmed outcome it treats the run as interrupted. Check the saved files and the current [Mac reservation](#reserve-the-shared-mac) before choosing **Resume run**. If an unreadable or incomplete record stays unresolved, first verify all workers for that run have stopped. Close the dashboard, archive the entire run directory outside `runs/` and reopen the dashboard. Keep the archive and checkpoints for recovery.
