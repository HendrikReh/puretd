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

> **Shared Mac:** While a job from any of the three repositories holds the [Mac reservation](https://github.com/HendrikReh/puretd/blob/main/experiments/suite/README.md#reserve-the-mac), **Overview** and the **Summary** show its owner and run ID. The confirmation repeats them when you start a heavy job or resume a run. The dashboard only reads the queue. It does not block the start, and it does not reserve or release the Mac, so use `python3 tools/suite_queue.py reserve` before a heavy job and `finish` after it.

---

## 7. System

**System** checks the Python environment, MLX, the NEON library, the Rust engine, the bearoff database, GNU Backgammon and the labeler. Missing components come first. **Check again** repeats the checks.

---

## 8. Pausing and Resuming

1. **Save and pause** asks for confirmation, then sends `SIGTERM`. The trainer or `label_bank` finishes its current step and saves a checkpoint with its `.resume.pt` or `.partial.npz` file. This can take up to 20 seconds, or 60 seconds for 1-ply trainers. **Force stop** appears while the run is saving. Use it only if the run hangs, because it loses everything since the last autosave.
2. **Finding a resumable run:** The dashboard looks for a `.resume.pt` file, a saved `.pt` checkpoint or a partial ExIt bank. The labeler can restore a clean pause from `.partial.npz` and replay complete batches from `.partial.shards` after a crash. Keep both files next to the original output if both exist.
3. **Resume run** relaunches the job with `--resume-state` or `label_bank --resume` and records its parent run. For label banks the dashboard recovers the teacher, seed, position counts, sibling settings and rollout options from the launch record. This also works for command-line runs that log to `runs/<run_id>/metrics.jsonl`. The new run writes its own log.
4. **Queued jobs:** Jobs queued behind a paused or interrupted run keep waiting while it can be resumed, and follow the resumed run's new run ID (including jobs you queue during or after the resume). If the interrupted run has nothing to resume from, its queued dependents and their own dependents are cancelled.
