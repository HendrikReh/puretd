# PureTD Documentation

Welcome to the PureTD documentation hub for Apple Silicon (`macOS arm64`) training, Super-Grandmaster Expert Iteration, live dashboard steering, and statistical evaluation.

## Guide Map

| Guide | Best For | Key Topics |
|---|---|---|
| **[Getting Started](getting-started.md)** | First-time setup & quick smoke runs | Apple Silicon prerequisites, `.venv` + NEON build, 2-minute toy DMP run, reading round output, troubleshooting |
| **[Training Guide](training-guide.md)** | Self-play RL fundamentals & daily runs | Core RL concepts, model families (DMP / Cubeless / Cubeful / `prob5`), CLI flag reference, safe LR table, **interrupt & exact `--auto-resume`**, SWA checkpoint averaging |
| **[Grandmaster Roadmap](grandmaster-roadmap.md)** | Pushing beyond 0.72 PR to Super-Grandmaster | Why 1-ply TD & `cube_plies=0` saturate, M4 Pro 16 MB L2 architecture scaling (`5L-wide`), 4-phase plan (`Phase 0 → 1 → 2 Rust ExIt → 3 ExIt R2 & Match`), exact wall-clock budgets & copy-paste recipes |
| **[Grandmaster Control Room (Web App)](dashboard.md)** | Visualizing & steering training live | Launching the local web dashboard, walkthrough with screenshots of all 6 views, Steering Advisor, Statistical Power Calculator, Run Composer, Save & Pause + One-Click Resume |
| **[Evaluation & Promotion Gates](evaluation-and-gates.md)** | Proving a model actually improved | Luck-adjusted VR H2H (`variance.py --backend neon` / `rust`), statistical power table, Tier 1/2/3 promotion gates, GNUbg `1.08.003` anchor, rollout PR & match-play validation, `BGNV v2` export & NeonDojo deployment |

## Choose Your Starting Path

- **New to PureTD on Apple Silicon?** Start with [Getting Started](getting-started.md) → [Grandmaster Control Room](dashboard.md) → [Training Guide](training-guide.md).
- **Ready to push the current nets into Super-Grandmaster territory?** Jump to [Grandmaster Roadmap](grandmaster-roadmap.md) → launch the [Control Room Web App](dashboard.md) → gate every milestone with [Evaluation & Promotion Gates](evaluation-and-gates.md).
- **Looking for upstream paper reproductions, C API internals, or Rust engine specs?** See the subsystem references in the repo:
  - [Repository README](../README.md) — overview, model leaderboard, and quick start
  - [Retraining Recipe](../experiments/retraining/README.md) — full from-scratch 4L curriculum
  - [C API Reference](../c_api/README.md) — `libpuretd` backends, ABI versioning, and encoders
  - [Rust Analysis Engine Plan](../experiments/rust_nply/PLAN.md) — `puretd-sys`, `puretd-nn`, `puretd-search`, match play, VR rollouts, and Phase 6 3-ply cube
  - [Head-to-Head & VR Benchmarks](../experiments/head_to_head/README.md) — variance-reduced evaluation methodology
  - [Paper Experiments](../EXPERIMENTS.md) — paper tables and reproduction commands
