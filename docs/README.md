# PureTD Documentation Hub

Welcome to the PureTD documentation hub. Guides are organized by **role (persona)** so you can jump straight to the workflows, commands, and invariants that matter for your task.

---

## Choose Your Path (By Role)

### New User / First-Time Setup
Get PureTD installed, compiled, and running on Apple Silicon (or Linux/CUDA) in under 5 minutes.
1. **[Getting Started](getting-started.md)** — prerequisites, `.venv` + NEON/Accelerate build, first play check, 2-minute DMP training run, and troubleshooting
2. **[Grandmaster Control Room (Web App)](dashboard.md)** — launch the local browser UI for live metrics, DAG tracking, and one-click run management

### Data Scientist / ML Researcher
Train self-play RL models (`DMP → cubeless → cubeful / prob5`), run MLX GPU distillation and Rust Expert Iteration (ExIt), and reproduce paper tables.
1. **[Training Guide](training-guide.md)** — TD(0) vs 1-ply Bellman backups, fused `--cube-plies 1`, model families, CLI flags, safe LR table, exact `--auto-resume`, SWA, and MLX distillation
2. **[Grandmaster Roadmap](grandmaster-roadmap.md)** — pushing beyond 0.72 XG++ PR via M4 Pro 16 MiB L2 width scaling (`5L-wide`), 14-core Rust ExIt (`label_bank`), and 4-phase recipes
3. **[Grandmaster Control Room (Web App)](dashboard.md)** — live SSE telemetry, Steering Advisor diagnostics, Pareto frontier, and Run Composer
4. **[Evaluation & Promotion Gates](evaluation-and-gates.md)** — luck-adjusted VR H2H, statistical power tables, and Tier 1/2/3 promotion gates
5. **Research & Recipes:** [From-Scratch 4L Retraining Recipe](https://github.com/HendrikReh/puretd/blob/main/experiments/retraining/README.md) · [Paper Tables & Reproductions](https://github.com/HendrikReh/puretd/blob/main/EXPERIMENTS.md) · [Model Capacity Study](https://github.com/HendrikReh/puretd/blob/main/experiments/capacity/README.md) · [Janowski Experiments](https://github.com/HendrikReh/puretd/blob/main/experiments/janowski/README.md)

### Tester / QA & Benchmark Engineer
Run fast/slow test tiers, verify 0-ULP determinism and cross-backend parity, preflight third-party opponents, and certify candidate checkpoints.
1. **[Testing, Parity & QA Guide](testing-guide.md)** — verification matrix, regression suites by subsystem, Rust oracle/match/rollout/3-ply-cube tests, parity bounds, micro-benchmarks, and troubleshooting
2. **[Evaluation & Promotion Gates](evaluation-and-gates.md)** — statistical power sizing, Tier 1/2/3 gates, GNUbg `1.08.003` anchor, and `.mat` XG++ PR scoring
3. **Benchmark & Opponent Specs:** [Head-to-Head & VR Methodology](https://github.com/HendrikReh/puretd/blob/main/experiments/head_to_head/README.md) · [Single-Core Compute Benchmarks](https://github.com/HendrikReh/puretd/blob/main/experiments/benchmarks/README.md) · [Third-Party Opponents](https://github.com/HendrikReh/puretd/blob/main/third_party_opponents/README.md)

### Developer / Engine Contributor
Understand the architecture across Python, C (`ABI v7`), and Rust (`rust/`), build every target, and follow PureTD's invariants and guardrails.
1. **[Developer & Architecture Guide](developer-guide.md)** — architecture diagram, complete repository map, build commands, core domain invariants, ABI v7 3-file lockstep, L2/threading guardrails, and extension guide
2. **[Testing, Parity & QA Guide](testing-guide.md)** — targeted regression suites and parity bounds
3. **Low-Level Specs:** [C API Reference (`libpuretd`)](https://github.com/HendrikReh/puretd/blob/main/c_api/README.md) · [Rust Analysis Engine Plan](https://github.com/HendrikReh/puretd/blob/main/experiments/rust_nply/PLAN.md) · [Changelog](https://github.com/HendrikReh/puretd/blob/main/CHANGELOG.md) · [Agent Repo Rules (`AGENTS.md`)](https://github.com/HendrikReh/puretd/blob/main/AGENTS.md)

### App Integrator / Embedder
Embed PureTD into a native desktop study app (such as NeonDojo), a Python analysis tool, or a C/C++ program.
1. **[Integration & Embedding Guide](integration-guide.md)** — choosing Rust crates vs `puretd_rs` vs `libpuretd`, zero-torch `BGNV v2` & bearoff packaging, Rust/Python/C code snippets, presets, `CancelToken`, M4 Pro latency budgets, and NeonDojo deployment checklist
2. **Binding References:** [PyO3 Harness (`rust/puretd-py`)](https://github.com/HendrikReh/puretd/blob/main/rust/puretd-py/README.md) · [C API Reference (`c_api`)](https://github.com/HendrikReh/puretd/blob/main/c_api/README.md) · [Rust Analysis Engine Plan](https://github.com/HendrikReh/puretd/blob/main/experiments/rust_nply/PLAN.md)

---

## Complete Guide Index

| Guide | Primary Persona(s) | What It Covers |
|---|---|---|
| **[Getting Started](getting-started.md)** | New User | Environment setup, C-API & Rust builds, first evaluation & 2-minute training smoke test, troubleshooting |
| **[Training Guide](training-guide.md)** | Data Scientist | Self-play RL fundamentals, model families, 0/1-ply & `--cube-plies 1`, CLI & LR reference, `--auto-resume`, SWA, MLX distillation |
| **[Grandmaster Roadmap](grandmaster-roadmap.md)** | Data Scientist | Breaking structural ceilings past 0.72 PR, M4 Pro 16 MiB L2 `5L-wide` scaling, 4-phase Rust ExIt pipeline, proven dead ends |
| **[Grandmaster Control Room](dashboard.md)** | Data Scientist, New User | Local web dashboard walkthrough (6 views), Steering Advisor, Statistical Power Calculator, Save & Pause / Resume |
| **[Testing, Parity & QA Guide](testing-guide.md)** | Tester / QA, Developer | Verification matrix, targeted pytest & Cargo suites, 0-ULP & parity tolerances, micro-benchmarks, failure fixes |
| **[Evaluation & Promotion Gates](evaluation-and-gates.md)** | Tester / QA, Data Scientist | Luck-adjusted VR H2H (`variance.py`), statistical power table, Tier 1/2/3 gates, GNUbg anchor, XG++ PR |
| **[Developer & Architecture Guide](developer-guide.md)** | Developer | Multi-layer architecture diagram, full repository layout, build matrix, domain invariants, ABI v7 & Apple Silicon guardrails |
| **[Integration & Embedding Guide](integration-guide.md)** | App Integrator | Rust crate embedding, `puretd_rs` & `libpuretd` usage, `BGNV v2` & bearoff packaging, presets, M4 Pro latency & NeonDojo checklist |

---

## Subsystem & Research References

- **[Repository README](https://github.com/HendrikReh/puretd/blob/main/README.md)** — project overview, model leaderboard, and role-based quick navigation
- **[Changelog](https://github.com/HendrikReh/puretd/blob/main/CHANGELOG.md)** — release history, ABI updates, and Apple Silicon performance milestones
- **[C API Reference](https://github.com/HendrikReh/puretd/blob/main/c_api/README.md)** — `libpuretd` backends (`neon`, `cblas`, `simd`, `torch`, `ref`), ABI v7, Prob5Jan, VR dice luck, and encoders
- **[PyO3 Harness (`puretd_rs`)](https://github.com/HendrikReh/puretd/blob/main/rust/puretd-py/README.md)** — localized Python bindings to the Rust engine for `play_models.py` and `variance.py`
- **[Rust Analysis Engine Spec](https://github.com/HendrikReh/puretd/blob/main/experiments/rust_nply/PLAN.md)** — `W`/`V` expectimax recursion, match play, VR rollouts, and Phase 6 3-ply cube design
- **[From-Scratch Retraining Recipe](https://github.com/HendrikReh/puretd/blob/main/experiments/retraining/README.md)** — full `DMP → cubeless → cubeful / prob5` 4L training curriculum
- **[Paper Experiments (`EXPERIMENTS.md`)](https://github.com/HendrikReh/puretd/blob/main/EXPERIMENTS.md)** — mapping from paper tables to scripts, commands, and committed results
- **[Third-Party Opponents](https://github.com/HendrikReh/puretd/blob/main/third_party_opponents/README.md)** — GNUbg 1.08.003, HedgeHog, and Open Sage adapter setup
