<a id="puretd-self-play-reinforcement-learning-for-backgammon"></a>

# ![PureTD — Self-play reinforcement learning for backgammon](docs/assets/puretd-banner.svg)

[Project website](https://hendrikreh.github.io/puretd/) ·
**[Getting started](https://hendrikreh.github.io/puretd/getting-started/)** ·
[Training handbook](https://hendrikreh.github.io/puretd/#handbook) ·
[Models and results](#current-models-and-results) ·
[Paper](https://arxiv.org/abs/2608.15146) ·
[Changelog](CHANGELOG.md) ·
[License](#license)

**PureTD learns backgammon by playing against itself.** Its cubeful networks
learn when to double, take or pass from the outcomes of money games. The
training process needs neither human game records nor a formula for when to take.

This fork of [Alexander Strehl’s PureTD](https://github.com/alexstrehl/puretd)
adds a Rust analysis engine, native C and MLX training tools, and a local
dashboard for **macOS on Apple Silicon**.
You can inspect a trained network before setting up the training environment.

<a id="start-here--documentation-by-role"></a>

| I want to… | Start here |
| --- | --- |
| Run a model locally | [Export a checkpoint](#quick-start) or [play two models](docs/getting-started.md#3-smoke-test-play--your-first-2-minute-training-run) |
| Train a network | [Self-play guide](docs/training-guide.md) · [Retraining recipes](experiments/retraining/README.md) · [Control Room](docs/dashboard.md) |
| Reproduce a result | [Paper experiments](EXPERIMENTS.md) · [Head-to-head tests](experiments/head_to_head/README.md) · [Evaluation criteria](docs/evaluation-and-gates.md) |
| Embed the engine | [Integration guide](docs/integration-guide.md) · [Python bindings](rust/puretd-py/README.md) · [C API](c_api/README.md) |

## Quick start

### Export a checkpoint

From the repository root, use Python 3.12 to convert the four-layer money model
to the binary format used by the Rust engine. This step uses only the Python
standard library.

```sh
python3 tools/export_bgnv_stdlib.py best_models/cubeful_money_512_512_256_256.pt
```

Look for `mode=equity params=562,945`. The exporter writes
`local-exports/cubeful_money_512_512_256_256.bin`. The network takes 196
board features and four cube inputs and returns a single equity estimate.

### Set up training and play

On an Apple Silicon Mac, install Xcode Command Line Tools, Rust and `uv`.
Use a native arm64 Python such as 3.12. These commands create an isolated
environment and build the NEON, Accelerate and reference backends.

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python numpy pytest torch mlx
bash c_api/build.sh neon cblas ref
```

Run `.venv/bin/python tools/verify_local.py` for a quick synthetic check.
The [verification guide](docs/testing-guide.md#1-quick-verification-matrix) covers
standard, integration, performance and release checks.

[Play 500 paired-dice games](docs/getting-started.md#3-smoke-test-play--your-first-2-minute-training-run)
to check the setup, or follow the same guide to train a small network at
double match point, where winning the game wins the match.
[Read the training output](docs/getting-started.md#4-reading-the-training-output)

### Grandmaster Control Room

```sh
.venv/bin/python tools/training_dashboard.py --host 127.0.0.1 --port 8765 --open
```

The [local dashboard](docs/dashboard.md) opens a private session in your browser.
Use the new launch link after each restart. The dashboard shows what
is running, what finished and what to do next. You can also compare saved
checkpoints and set up new runs. Press **Ctrl+C** in the terminal to stop the
server.

[![PureTD Control Room with a training run's loss, learning rate and speed](docs/assets/dashboard-run.png)](docs/dashboard.md)

## Current models and results

**Which model should I use?** For money games with doubling, the cubeful
network estimates equity directly. For match play, the Rust engine uses
**Prob5** to estimate win, gammon and backgammon probabilities, then applies
the score and cube rules. The two families play under different rules.

**Depth convention.** PureTD and GNU Backgammon (GNUbg) call a direct network
evaluation **0-ply**. NeonDojo, NeonGammon and eXtreme Gammon (XG) call it
**1-ply**. The results here use PureTD’s numbering.

### Four-layer baseline

The four-layer (4L) cubeful model (`4e25e4f7`) played at 0-ply in two separate
studies. Brackets show 95% confidence intervals.

- **Money games against gnubg 1-ply** · +36.7 [+36.0, +37.5] mEq/game across 400,000 luck-adjusted games with Jacoby and the opponent’s normal move filter.
- **Self-play scored by XG++** · 0.72 performance rating (PR) [0.68, 0.76] across 1,000 games. Lower PR means less equity lost per decision.

The [older move-filter study](experiments/head_to_head/README.md#opponent-move-filter)
used the previous cubeful network, `6afda0f8`. Its results belong to that checkpoint.

### Checkpoints against GNUbg 0-ply

Each row reports the advantage over GNUbg 1.08.003 in thousandths of an
equity unit per game (**mEq/game**). Positive values favor PureTD. The game count
refers to the GNUbg test. Each `.pt` link opens the corresponding checkpoint.

<!-- tools/dashboard/registry.py reads the GNUbg result, XG++ PR and MD5 prefix from columns 6–8. -->
| Net | Output | Params | Games | Luck ref. | vs GNUbg 0-ply | XG++ PR | MD5 | File |
| --- | --- | ---: | ---: | --- | --- | --- | --- | --- |
| 4L | Equity | 563k | 400k | `6afda0f8` | **+94.1 mEq/game** [+93.3, +94.9] | **0.72** [0.68, 0.76] | `4e25e4f7` | [.pt](best_models/cubeful_money_512_512_256_256.pt) |
| Wide 5L | Equity | 1,074k | 200k | `6afda0f8` | **+106.8 mEq/game** [+105.5, +108.0] | — | `16039ea7` | [.pt](best_models/experimental/cubeful_money_768_768_256_256_256.pt) |
| 5L-Wide | Equity | 1,336k | 50k | `16039ea7` | **+107.5 mEq/game** [+105.4, +109.6] | — | `20510cbd` | [.pt](best_models/experimental/cubeful_money_768_768_512_256_256.pt) |
| 3L | Equity | 497k | 200k | `6afda0f8` | **+54.1 mEq/game** [+53.0, +55.3] | — | `799f8c75` | [.pt](best_models/cubeful_money_512_512_256.pt) |
| 4L | Prob5 | 562k | 400k | `ac95a983` | **+48.5 mEq/game** [+48.1, +48.8] | — | `88b03c1c` | [.pt](best_models/cubeless_prob5_512_512_256_256.pt) |
| Wide 5L | Prob5 | 1,072k | 200k | `ac95a983` | **+55.6 mEq/game** [+55.1, +56.1] | — | `b8d4306c` | [.pt](best_models/experimental/cubeless_prob5_768_768_256_256_256.pt) |
| 5L-Wide | Prob5 | 1,334k | 50k | `88b03c1c` | **+54.9 mEq/game** [+53.9, +55.8] | — | `3084f468` | [.pt](best_models/experimental/cubeless_prob5_768_768_512_256_256.pt) |

**Wide 5L** uses hidden layers of 768, 768, 256, 256 and 256 units.
**5L-Wide** expands the middle layer to 512. The 4L model uses
512, 512, 256 and 256 units. The 3L model omits the last layer.

<details>
<summary>How the games were scored and what changed at 2-ply</summary>

The GNUbg tests use the external-player socket and paired dice, with confidence
intervals over pairs. Cubeful games use Jacoby and a ±128 cap. Prob5 games are
cubeless. **Luck ref.** identifies the network used to estimate dice luck.
The MD5 column gives the first eight characters of each checkpoint’s digest.
A dash indicates no reported XG++ result.

The 200k and 400k rows use the [luck-adjusted estimator](experiments/head_to_head/variance.py)
with beta 1. The 50k rows use Rust variance reduction. See the
[pooled runs](experiments/head_to_head/results/gnubg_vr_20261105/) and
[experimental model notes](best_models/experimental/README.md).

The direct tests below compare **5L-Wide against Wide 5L** in mEq/game.
Both 0-ply estimates pool 250,000 games across two seeds. At 2-ply both
intervals include zero.

| Family | 0-ply | 2-ply | 2-ply games |
| --- | --- | --- | ---: |
| Cubeful money | +0.49 [+0.08, +0.90] | +0.63 [−2.24, +3.49] | 2,000 |
| Cubeless Prob5 | +0.36 [+0.17, +0.56] | −0.04 [−0.75, +0.66] | 6,000 |

</details>

<a id="how-it-works--key-findings"></a>

## How PureTD learns

1. **Play both sides.** A network evaluates positions from the player’s perspective. A sampled TD(0) update uses the next position to improve the current estimate.
2. **Average over the dice.** A one-ply update considers the best play for each of the 21 distinct rolls. Doubles count once and other rolls twice, covering 36 equally likely outcomes.
3. **Learn cube actions.** In cubeful money play, doubling, taking and passing are actions whose value the network learns from self-play.
4. **Train a larger model.** Expand a smaller network or use deeper search and rollout targets to train a fast evaluator. [Training recipes](docs/training-guide.md) and [paper experiments](EXPERIMENTS.md) describe the alternatives.

## Project map

| Area | Code and guides |
| --- | --- |
| Self-play and training | [Batch trainer](train_batch.py) · [Prob5 trainer](train_prob5.py) · [Threaded collection and MLX](puretd/training/) |
| Play and evaluation | [Game runner](play_models.py) · [Variance reduction](experiments/head_to_head/variance.py) · [Third-party opponents](third_party_opponents/README.md) |
| Native engine | [Rust workspace](rust/) · [C API](c_api/README.md) · [PyO3 bindings](rust/puretd-py/README.md) |
| Development | [Architecture](docs/developer-guide.md) · [Parity tests](docs/testing-guide.md) · [Contributor guidance](AGENTS.md) |

<a id="capabilities-at-a-glance"></a>

### Rust analysis engine

[`puretd-search`](rust/puretd-search/) supports 0–2 ply checker search,
a 3-ply cube preset and truncated rollouts with variance reduction.
Match analysis uses the Kazaross-XG2 match equity table through 25-away,
including Crawford and post-Crawford play.
[Integration guide](docs/integration-guide.md) · [Engine measurements](experiments/rust_nply/PLAN.md)

<details>
<summary>Reference timings for analysis and training on a Mac mini M4 Pro</summary>

Analysis used a four-layer model and ten performance cores for search.
Rollouts used all 14 cores and five candidates.

| Workload | Recorded time |
| --- | ---: |
| 2-ply checker play, cubeful money | 94.4 ms |
| 2-ply cube, cubeful money | 25.0 ms |
| 2-ply match play, checker / cube | 53.3 / 9.5 ms |
| Fast / standard / deep rollouts | 1.61–1.89 / 12.78–14.01 / 16.50–17.36 s |

Training used pipelined collection, batches of 256 and an MLX trainer.

| Training run | Episodes per round | Episodes per second |
| --- | ---: | ---: |
| 4L cubeful, 0-ply | 4,000 | ~4,545 |
| 4L Prob5, 0-ply | 4,000 | ~2,300–3,000 |
| 4L cubeful, 1-ply | 400–4,000 | ~183–240 |

</details>

## PureTD in NeonDojo and NeonGammon Stage 12

[NeonDojo](https://hendrikreh.github.io/neondojo/) offers two distinct ways
to use PureTD. Selecting **PureTD** runs its Rust search and rollouts.
Selecting **NeonGammon** uses Stage 11R by default. Its optional
[Stage 12 evaluator](https://github.com/HendrikReh/neondojo/blob/main/docs/neongammon-native.md#experimental-stage-12)
uses the two 5L-Wide networks and two-sided bearoff table while retaining
NeonGammon’s Snake specialist, search, cube rules and difficulty presets.

To reproduce the app bundle, use the [revision pinned by NeonDojo](https://github.com/HendrikReh/neondojo/blob/main/tools/puretd/revision).
Run these commands from that PureTD checkout.

```sh
out=local-exports/stage12
models=best_models/experimental
python3 tools/export_bgnv_stdlib.py \
  "$models/cubeless_prob5_768_768_512_256_256.pt" --out-dir "$out"
python3 tools/export_bgnv_stdlib.py \
  "$models/cubeful_money_768_768_512_256_256.pt" --out-dir "$out"
cargo run --locked --release --manifest-path rust/Cargo.toml \
  -p puretd-search --example build_bearoff -- "$out/bg_bearoff_c.bin"
cp LICENSE "$out/"
```

Check the four files against [NeonDojo’s SHA-256 manifest](https://github.com/HendrikReh/neondojo/blob/main/tools/puretd/assets.sha256).
Set `NEONDOJO_PURETD_HOME` to the absolute path of `local-exports/stage12`
when building NeonDojo. Stage 12 also needs the NeonGammon 5.0.0 assets.

The [Stage 12 target](https://github.com/HendrikReh/neondojo/blob/main/docs/neongammon-native.md#reproduce-the-stage-12-comparison)
of 0.6–0.8 PR applies to independent raw checker decisions.
The 4L XG++ result above uses a different model and protocol.

<a id="roadmap-highlights"></a>

## NeonGammonSuite training

PureTD maintains the [shared roadmap and experiment register](experiments/suite/README.md)
and trains the Prob5 and cubeful money networks. [NeonGammon](https://hendrikreh.github.io/neongammon/)
provides the reference engine and specialists. NeonDojo validates search,
scoring and play.

On the shared Mac, check `python3 tools/suite_queue.py status` and
[reserve a slot](experiments/suite/README.md#reserve-the-mac) before starting
a heavy job. The [dashboard](docs/dashboard.md#reserve-the-shared-mac) checks
the owner, suite run ID and plan before each heavy launch. Record the decision
and report. Follow the [evaluation criteria](docs/evaluation-and-gates.md)
before promoting a candidate.

[Research roadmap](docs/grandmaster-roadmap.md) ·
[Contact experiments](experiments/grandmaster/STAGE122.md) ·
[Distillation](experiments/grandmaster/STAGE124.md) ·
[Targeted retraining](experiments/grandmaster/STAGE125.md) ·
[Shared contact results](experiments/suite/suite-contact-evaluation-01.md)

## Attribution

**Alexander Strehl** wrote [PureTD](https://github.com/alexstrehl/puretd),
its training pipeline, models and paper, with coding assistance from Claude
(Anthropic). **Hendrik Reh** maintains this fork’s Apple Silicon training
stack, Rust analysis engine, BGNV exporter and Grandmaster Control Room.

- **Øystein Schønning-Johansen** contributed discussions, engine bug reports and the idea of treating cube actions as state transitions.
- [Jacob Hilton’s backgammon project](https://github.com/jacobhilton/backgammon) informed one-ply value iteration and experience replay.
- [Wildbg](https://github.com/carsten-wenderdel/wildbg) informed supervised training settings and network design.
- Other influences include Gerry Tesauro’s TD-Gammon, Andrew Lin’s [self-play cube formulation](https://ieeexplore.ieee.org/document/9382451/), GNU Backgammon, [BGBlitz](https://bgblitz.com/) and its [technical presentation](https://bgblitz.com/download/blog/Aachen_BGBlitz.pdf), and R. Janowski’s *Take-Points in Money Games* (1993).

## License

MIT ([LICENSE](LICENSE)), except [third_party_opponents/gnubg/gnubg_bench/benchpool.patch](third_party_opponents/gnubg/gnubg_bench/benchpool.patch), which modifies GNU Backgammon and is GPL-3.0-or-later (see its header).
