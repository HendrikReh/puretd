---
hide:
  - navigation
  - toc
---

<div class="handbook-hero" id="puretd-documentation-hub" markdown="1">

Training handbook

# PureTD

Train a backgammon network through self-play, test its strength and use the Rust engine in your own app on Apple Silicon.

[Set up PureTD](getting-started.md) [Dashboard guide](dashboard.md)

</div>

<div class="paths" id="choose-your-path-by-role" markdown="1">

## Choose your path

- [Train a network](training-guide.md) Choose a model, follow a self-play run and resume from a saved checkpoint.
- [Evaluate a checkpoint](evaluation-and-gates.md) Plan a head-to-head test and decide whether to adopt a new baseline.
- [Embed the engine](integration-guide.md) Choose a Rust, Python or C interface and package the weights and bearoff tables.

</div>

<div class="directory" markdown="1">
<div markdown="1">

## Complete guide index

### First run

<a id="new-user--first-time-setup"></a>[Build PureTD on your Mac](getting-started.md), then
[play two models against each other](getting-started.md#3-smoke-test-play--your-first-2-minute-training-run).
The same guide walks through a small training run and shows you
[how to read its output](getting-started.md#4-reading-the-training-output).

### Training and evaluation

- <a id="data-scientist--ml-researcher"></a>[Training guide](training-guide.md) covers model families, learning rates and MLX.
- [Grandmaster Control Room](dashboard.md) shows live metrics, run history and saved checkpoints.
- [Grandmaster roadmap](grandmaster-roadmap.md) describes the research plan.
- The [evaluation guide](evaluation-and-gates.md) covers playing strength and promotion gates.

### Development and integration

- <a id="developer--engine-contributor"></a>[Architecture](developer-guide.md) maps the Python, C and Rust components.
- <a id="tester--qa--benchmark-engineer"></a>[Testing and parity](testing-guide.md) lists regression suites and numerical tolerances.
- <a id="app-integrator--embedder"></a>[Integration guide](integration-guide.md) includes examples for [Rust](integration-guide.md#3-embedding-in-rust-puretd-search--puretd-nn), [Python](integration-guide.md#4-embedding-in-python-puretd_rs-vs-c_apipuretd_py) and [C](integration-guide.md#5-embedding-in-c-libpuretd-abi-v7).

</div>
<div markdown="1">

## Subsystem & research references

### Engine conventions

PureTD calls a direct network evaluation **0-ply**. NeonDojo and NeonGammon display the same depth as **1-ply**.
Check the [depth conventions](training-guide.md#2-model-families--ply-numbering) before comparing results.

[C API](https://github.com/HendrikReh/puretd/blob/main/c_api/README.md) ·
[Python bindings](https://github.com/HendrikReh/puretd/blob/main/rust/puretd-py/README.md) ·
[Rust search design](https://github.com/HendrikReh/puretd/blob/main/experiments/rust_nply/PLAN.md)

### Research and benchmarks

- [Reproduce the paper tables](https://github.com/HendrikReh/puretd/blob/main/EXPERIMENTS.md)
- [Retrain a four-layer model](https://github.com/HendrikReh/puretd/blob/main/experiments/retraining/README.md)
- [Study model capacity](https://github.com/HendrikReh/puretd/blob/main/experiments/capacity/README.md) and [Janowski cube experiments](https://github.com/HendrikReh/puretd/blob/main/experiments/janowski/README.md)
- [Compare opponents head to head](https://github.com/HendrikReh/puretd/blob/main/experiments/head_to_head/README.md)
- [Set up third-party opponents](https://github.com/HendrikReh/puretd/blob/main/third_party_opponents/README.md)
- [Check single-core benchmarks](https://github.com/HendrikReh/puretd/blob/main/experiments/benchmarks/README.md)

### Project

[Overview](https://github.com/HendrikReh/puretd/blob/main/README.md) ·
[Changelog](https://github.com/HendrikReh/puretd/blob/main/CHANGELOG.md) ·
[Contributor instructions](https://github.com/HendrikReh/puretd/blob/main/AGENTS.md)

</div>
</div>
