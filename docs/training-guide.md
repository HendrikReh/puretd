# PureTD User Guide: Training Backgammon AI Models from Scratch

> **Who is this guide for?** Anyone who wants to train, fine-tune, or experiment with backgammon AI models in PureTD — **even if you have never trained a machine learning model before**. Every technical term is explained in plain English before it is used.

---

## Table of Contents

1. [The Big Picture: How Does an AI Learn Backgammon?](#1-the-big-picture-how-does-an-ai-learn-backgammon)
2. [Core Concepts Explained Without Jargon](#2-core-concepts-explained-without-jargon)
3. [The Three Model Types in PureTD](#3-the-three-model-types-in-puretd)
4. [One-Time Setup on Apple Silicon (macOS)](#4-one-time-setup-on-apple-silicon-macos)
5. [Your First 2-Minute Training Run (Hands-On)](#5-your-first-2-minute-training-run-hands-on)
6. [How to Read the Training Output](#6-how-to-read-the-training-output)
7. [Inside the Recommended Local Run Commands](#7-inside-the-recommended-local-run-commands)
8. [The Full Curriculum: Growing a Beginner Net into a Grandmaster](#8-the-full-curriculum-growing-a-beginner-net-into-a-grandmaster)
9. [How to Test Whether Your Model Actually Improved](#9-how-to-test-whether-your-model-actually-improved)
10. [Stopping, Resuming, and Troubleshooting](#10-stopping-resuming-and-troubleshooting)
11. [Plain-English Glossary](#11-plain-english-glossary)

---

## 1. The Big Picture: How Does an AI Learn Backgammon?

Most people assume teaching a computer a game requires feeding it thousands of grandmaster matches or programming hundreds of strategy rules ("make the 5-point", "don't leave blots in the home board").

**PureTD uses none of those.** It learns solely by **playing millions of games against itself**, starting from completely random play — a method called **self-play reinforcement learning (RL)**.

Think of the AI model as a giant **board-rating calculator** with hundreds of thousands of tiny adjustable dials (called **weights**):

1. You show the calculator a backgammon board (converted into 196 or 200 numbers describing where every checker and the doubling cube are).
2. The calculator turns those numbers through several layers of math and outputs a single prediction — for example, *"I have a 63% chance to win from here"* or *"My expected payoff is +0.42 points."*
3. On its turn, the AI tries every legal move for the dice it rolled, asks the calculator to rate each resulting board, and picks the move that leaves the opponent with the worst position.
4. **How does it learn?** Imagine the AI predicted on turn 10 that it had a 60% chance to win, made a move, and on turn 11 the board suddenly looked terrible — only a 45% chance to win. That gap (`45%` vs `60%`) is a **prediction surprise**. After the game, PureTD nudges the calculator's dials slightly so that next time it sees a board like turn 10, it predicts closer to 45%. And when a game actually ends (a real win or loss), the outcome is 100% factual — `1.0` for a win, `0.0` for a loss — anchoring all earlier predictions to reality.

This turn-to-next-turn correction loop is called **Temporal-Difference Learning — TD(0)**. Repeat it across millions of games, and the calculator discovers priming, blitzes, backgames, bearoff efficiency, and even doubling-cube strategy completely on its own.

```mermaid
flowchart LR
    A["Current Model\n(.pt weights)"] --> B["Self-Play Collector\n(14 CPU threads play\n4,000 games in C/NEON)"]
    B --> C["Training Pool\n~256,000 (board, target) pairs"]
    C --> D["Training Step\n(Apple Silicon GPU via MLX\nnudges weights to fix errors)"]
    D -->|"Updated Weights"| A
    D -. "Periodically saved" .-> E["Checkpoint File\n(working_models/my_model.pt)"]
```

---

## 2. Core Concepts Explained Without Jargon

Before running commands, here are the 8 concepts you will see in every training command:

### 1. Network Architecture (`--hidden`)
A neural network processes the board in sequential layers of artificial "neurons."
- `--hidden 80` means **1 hidden layer** with 80 neurons (~16,000 dials) — tiny, trains in minutes, plays like a decent club player.
- `--hidden 512,512,256,256` means **4 hidden layers** (512 → 512 → 256 → 256 neurons, ~563,000 dials) — PureTD's production size (0.72 XG++ PR!).
- `--hidden 768,768,256,256,256` means **5 wider layers** (~1,074,000 dials) — even stronger, slower to evaluate and train.

**Rule of thumb:** Bigger networks can represent subtler backgammon tactics, but take longer to train and need to be "grown" from smaller networks rather than started from scratch.

### 2. Episode, Round, and Batch Size
- **Episode (`--num-episodes`):** One complete game of backgammon from opening roll to final bearoff (or cube drop). A typical game lasts ~60 turns, producing ~60 training examples.
- **Round (`--episodes-per-round`):** PureTD does not update the weights after every single move. Instead, it plays a **round** of games (e.g., `4000` episodes ≈ `256,000` board positions), shuffles all those positions together so consecutive moves from the same game aren't grouped, and trains on them.
- **Batch size (`--batch-size`):** The shuffled positions are sliced into small mini-batches of `256` boards at a time. The GPU computes the average prediction error on 256 boards and makes one weight update ("step"). One round of 256,000 positions = ~1,000 training steps.

### 3. Learning Rate (`--lr` and `--end-lr`)
The **learning rate** controls *how far* PureTD turns the dials on each step.
- **Too high** (e.g. `0.05` on a money equity net): the dials overshoot wildly and the math explodes to `NaN` ("Not a Number" — the model is ruined).
- **Too low** (e.g. `1e-7` from the start): the model learns at a glacial pace.
- **Annealing (`--lr` → `--end-lr`):** Just like sanding wood (coarse grit first, fine grit last), PureTD starts with a larger step size (`--lr`) to make big progress quickly, then linearly shrinks it down to `--end-lr` by the end of the run so the weights settle into a razor-sharp optimum.

### 4. Warmup (`--warmup-cycles`)
When you take a trained network and bolt on a brand-new output head or extra input columns (for example, adding doubling-cube inputs to a cubeless model), those new dials start out random. `--warmup-cycles 20` gently ramps the learning rate from `10%` up to `100%` over the first 20 rounds so the random new parts settle down before making full-strength updates to the already-smart trunk.

### 5. Loss & Optimizer (`--optimizer adam`)
- **Loss** is the average prediction error across a batch (smaller means the model's turn-`t` prediction agreed more closely with its turn-`t+1` target).
- **Adam** is the automatic dial-turning algorithm. Unlike basic SGD, Adam tracks a smoothed average of recent gradient direction and scale for every single dial individually — making it much more forgiving and faster to converge.

### 6. 0-Ply vs. 1-Ply Training (`--oneply`) — The Biggest Concept in PureTD!
This single flag changes **how clean the teaching signal is**:

- **0-ply (default, fast):** During self-play, the AI rolls one dice pair (say `6-6`), plays the best move, and uses the resulting board's score as the training target. Because backgammon dice are lucky/unlucky, a great position can look terrible after an opponent's joker `6-6`, adding **dice noise** to the training target.
  - *Speed on M4 Pro:* **~4,500 games/second** (4L cubeful).
  - *Best for:* Learning the fundamentals quickly, growing network size, and transferring between game modes.
- **1-ply (`--oneply`, slow & surgical):** The AI still plays moves quickly at 0-ply, **but** to compute the training target for each board, PureTD checks **all 21 possible next dice rolls**, finds the opponent's best reply to each roll, and takes the exact probability-weighted average (doubles weighted `1/36`, non-doubles `2/36`).
  - This mathematically **eliminates dice luck from the training target**! The loss floor drops ~40× (from `~0.004` down to `~0.0001`), unlocking grandmaster-level precision.
  - *Speed on M4 Pro:* **~180–240 games/second** (about 20× slower per game because it evaluates ~20× more boards per turn).
  - *Best for:* Refining an already-strong 0-ply model to top playing strength.

> **Important Ply Numbering Note for Backgammon Players:**
> PureTD uses **GNUbg / Tesauro numbering**, where **0-ply** = direct neural network evaluation and **1-ply** = one opponent dice expansion. In eXtreme Gammon (XG) and NeonGammon, those same depths are called **1-ply** and **2-ply** (shifted by +1).

### 7. Checkpoints (`.pt` files)
A `.pt` file is a saved snapshot of your model (its architecture + all trained weights + metadata). You can stop training at any time and resume later with `--resume path/to/checkpoint.pt`. PureTD **never overwrites** an existing `.pt` file — if a filename already exists, it saves under a unique suffixed name instead.

### 8. Pipelining (`--pipeline-collect`)
Without pipelining, your CPU plays 4,000 games while the GPU sits idle, then the GPU trains while all 14 CPU cores sit idle. With `--pipeline-collect`, **the 14 CPU cores immediately start collecting round `N+1` at the exact same time your GPU trains on round `N`**. Collection and training happen in parallel, using your M4 Pro to the fullest.

---

## 3. The Three Model Types in PureTD

PureTD trains three related kinds of backgammon models, handled by two scripts:

| Script | Mode / Model | Inputs | What the Network Predicts | Used For |
|---|---|---|---|---|
| `train_batch.py` | **DMP** (`--game-mode dmp`) | 196 board features | 1 number: `P(win)` from `0.0` to `1.0` | 1-point matches (gammons & cube don't matter). Also the **foundation** for all other models. |
| `train_batch.py` | **Cubeless Money** (`--game-mode cubeless-money`) | 196 board features | 1 number: expected money equity (`-3` to `+3`, including gammons & backgammons) | Money play without doubling cube; stepping stone to Cubeful Money & Prob5. |
| `train_batch.py` | **Cubeful Money** (`--game-mode cubeful-money`) | 200 features (196 board + 4 cube features) | 1 number: cubeful money equity (normalized to cube = 1) | Full money backgammon where the **neural network itself** decides when to double, take, or drop. |
| `train_prob5.py` | **Prob5** (cubeless money) | 196 board features | 5 probabilities: `P(win)`, `P(win gammon)`, `P(win bg)`, `P(lose gammon)`, `P(lose bg)` | Cubeless money, **match play** (combined with a Match Equity Table + Janowski formula), and detailed win/gammon breakdowns. |

---

## 4. One-Time Setup on Apple Silicon (macOS)

You need:
1. **Apple Silicon Mac** (M1/M2/M3/M4; examples below assume an M4 Pro with 14 cores = 10P + 4E, 64 GB RAM).
2. **Xcode Command Line Tools** (`xcode-select --install`) for the C compiler.
3. **Rust toolchain** (`cargo` — install from [rustup.rs](https://rustup.rs/) if not installed).
4. **`uv`** (`brew install uv`) or Python 3.12–3.14.

From the `puretd` repository folder, run these commands once:

```bash
# 1. Create a local Python virtual environment with PyTorch, NumPy, MLX, and pytest
uv venv --python python3 .venv
uv pip install --python .venv/bin/python numpy pytest torch mlx

# 2. Build the fast Apple Silicon NEON C-API backend (~15s first time, <1s incremental)
bash c_api/build.sh neon

# 3. Verify everything works (threaded C collector + MLX GPU training + checkpoints)
.venv/bin/pytest -v tests/test_apple_silicon_pipeline.py
```

If all 10 tests print `PASSED`, your Mac is fully configured with:
- **`neon` backend** (41×–74× faster self-play collection than scalar C, auto-selected on Apple Silicon),
- **In-process 14-core dynamic-chunked thread pool** (auto-selected on macOS), and
- **MLX Metal GPU training** (`--device mlx`).

---

## 5. Your First 2-Minute Training Run (Hands-On)

Before touching large production models, run a small, fast experiment from scratch so you can watch a neural network go from **completely random play (50% vs Random)** to **crushing a random player (>95% win rate)** in under 2 minutes!

```bash
mkdir -p working_models

BG_ROUND_TIMING=1 .venv/bin/python train_batch.py \
  --game-mode dmp \
  --hidden 80 \
  --num-episodes 100000 \
  --episodes-per-round 4000 \
  --batch-size 256 \
  --lr 1e-3 \
  --workers 14 \
  --device cpu \
  --pipeline-collect \
  --eval-vs-random 200 \
  --save working_models/my_first_dmp.pt
```

*(Note: For a tiny `[80]` network, `--device cpu` takes only ~0.18 s/round and is even faster than launching GPU kernels. For larger 4-layer and 5-layer models, switch to `--device mlx`.)*

When it finishes, inspect your brand-new model:

```bash
.venv/bin/python tools/describe_model.py working_models/my_first_dmp.pt
```

---

## 6. How to Read the Training Output

Here is what you will see in the terminal (annotated):

```text
Batch TD(0) | game=dmp | output=probability | hidden=[80] | opt=adam lr=0.001
Training for 100000 episodes (batch=256, ep/round=4000, epochs/round=1)...
C collection: ON (the default, --no-c-collect for the Python collector; bgc_collect on neon aarch64 puretd-nn panel32 mr<=3, 14 process(es), 0-ply targets, 0-ply play, max_episode_plies=1500; weights exported once per round to /var/folders/.../bg_ccollect_...)
  pipelined collection: ON (round N+1 collects during round N's training step)
  C collection rows: in-process thread pool (14 threads, dynamic chunks of 64 eps; the default on macOS, BG_COLLECT_THREADS=0 for multiprocessing)
  MLX GPU master: ON (mx.compile, eval_every=16)   <-- shown when using --device mlx
Round    1/25 | episodes 4000/100000 | pool 298412 | recent batch loss 0.0184 | collect 1.42s train 0.21s
Round    2/25 | episodes 8000/100000 | pool 261040 | recent batch loss 0.0112 | collect 0.85s train 0.19s
...
Round   25/25 | episodes 100000/100000 | pool 241880 | recent batch loss 0.0044 | collect 0.72s train 0.18s
```

### What Every Field Means

- **`C collection: ON ... neon aarch64 puretd-nn`** — Confirms the fast Apple Silicon NEON engine is active. *(If you ever see `falling back to the Python collector`, stop and check why!)*
- **`in-process thread pool (14 threads, dynamic chunks of 64 eps)`** — Confirms all 14 cores are sharing one copy of the model weights in L2 cache with zero subprocess overhead.
- **`Round 2/25 | episodes 8000/100000`** — Progress counter. Each round processes `--episodes-per-round` games.
- **`pool 261040`** — Total board positions generated by those 4,000 games (~65 turns/game). Notice early random games are longer (`~298k` rows) and shrink as the AI learns to bear off efficiently!
- **`recent batch loss 0.0044`** — Average TD prediction error.
  - On **0-ply**, loss drops quickly at first and then hovers near `~0.004` (DMP) or `~0.01–0.05` (money equity) — **this is normal!** That floor is caused by dice luck, not broken learning.
  - On **1-ply**, loss drops much lower (toward `~0.0001`–`0.002`).
  - If loss ever prints **`nan`** or shoots up rapidly, your `--lr` is too high!
- **`collect 0.72s train 0.18s`** (printed when `BG_ROUND_TIMING=1` is set):
  - Because `--pipeline-collect` overlaps collection and training, `collect` shows **only the extra time the master had to wait** after training finished.
  - `collect 0.00s` means collection finished *before* training did (you are **GPU/train-bound**, typical for 0-ply).
  - `collect 18.0s train 0.74s` means collection is the bottleneck (typical for **1-ply**).
- **`discarded N overlong episodes (>1500 plies)`** — Occasionally a brand-new untrained network plays a stalling game that lasts >1,500 turns; PureTD safely throws away that game instead of letting it corrupt training. On healthy models this is `0`.

---

## 7. Inside the Recommended Local Run Commands

These three commands are the standard starting templates for serious training on your M4 Pro. Every single flag is chosen for a specific reason.

### Command 1: Cubeful Money — 0-Ply (Fast Training / Architecture Experiments)

```bash
BG_ROUND_TIMING=1 .venv/bin/python train_batch.py --game-mode cubeful-money \
  --resume best_models/cubeful_money_512_512_256_256.pt \
  --num-episodes 40000 --episodes-per-round 4000 --batch-size 256 \
  --workers 14 --device mlx --pipeline-collect --lr 6e-5 --save working_models/cf.pt
```

### Command 2: Cubeful Money — 1-Ply (High-Accuracy Refinement)

```bash
BG_ROUND_TIMING=1 .venv/bin/python train_batch.py --game-mode cubeful-money \
  --resume best_models/cubeful_money_512_512_256_256.pt --oneply \
  --num-episodes 40000 --episodes-per-round 4000 --batch-size 256 \
  --workers 14 --device mlx --pipeline-collect --lr 3e-5 --save working_models/cf_1ply.pt
```

### Command 3: 5-Output Prob5 (`train_prob5.py`)

```bash
BG_ROUND_TIMING=1 .venv/bin/python train_prob5.py \
  --resume best_models/cubeless_prob5_512_512_256_256.pt \
  --num-episodes 40000 --episodes-per-round 4000 --batch-size 256 \
  --workers 14 --device mlx --pipeline-collect --lr 6e-5 --save working_models/prob5.pt
```

*(Add `--oneply` to Command 3 for 1-ply prob5 refinement.)*

### What Every Flag Does & When to Change It

| Flag | Value in Template | What It Does | When You Should Change It |
|---|---|---|---|
| `BG_ROUND_TIMING=1` | env var | Prints `collect Xs train Ys` on every round | Keep on so you can monitor speed & bottlenecks. |
| `.venv/bin/python` | venv Python | Runs the environment containing `torch`, `numpy`, and `mlx` | Always use this (or run `source .venv/bin/activate` once per terminal). |
| `--game-mode cubeful-money` | cubeful money | Selects rules, 200-feature cube encoder, and equity output (`train_batch.py` only) | Use `dmp` for 1-point matches, `cubeless-money` for no-cube money play. (`train_prob5.py` is always cubeless money.) |
| `--resume best_models/...pt` | existing checkpoint | Starts from an already-trained model instead of random weights | Replace with `--hidden 512,512,256,256` to train from scratch, or `--expand` / `--expand-depth` / `--warm-start-*` to grow or transfer a model. |
| `--oneply` | on in Cmd 2 | Switches targets from fast 0-ply sampled backups to exact 21-roll 1-ply backups | Omit for fast seeding/exploration (~4,500 ep/s); include for final strength refinement (~180–240 ep/s). |
| `--num-episodes 40000` | 40k (demo size) | Total self-play games in this run | For real training legs, use `1000000` to `25000000+` (see Section 8). |
| `--episodes-per-round 4000` | 4,000 games/round | Games collected before each training pass | Best setting for long runs on M4 Pro. For short tests (<20,000 eps), lower to `1000` or `400` so you see more rounds. |
| `--batch-size 256` | 256 boards/step | Mini-batch size for Adam updates | Keep at `256` to match PureTD's published recipe. |
| `--workers 14` | 14 CPU threads | Uses all 10 Performance + 4 Efficiency cores on M4 Pro | Match your Mac's total CPU core count (`sysctl -n hw.physicalcpu`: e.g. `10` on base M4, `14` on M4 Pro, `16` on M4 Max). |
| `--device mlx` | Apple Silicon GPU | Runs training via compiled MLX Metal graphs | Best choice for all 4L/5L runs and `prob5`. Use `--device cpu` only for tiny nets (`[80]`–`[256,256,256]`) or if Metal is unavailable. |
| `--pipeline-collect` | on | Overlaps round `N+1` collection with round `N` training | Always keep on whenever `--workers > 1`. |
| `--lr 6e-5` (or `3e-5`) | starting learning rate | Step size for Adam weight updates | For real multi-million-episode runs, **also add `--end-lr`** (e.g. `--lr 6e-5 --end-lr 5e-7`) so LR cools down smoothly. |
| `--save working_models/...pt` | output path | Where to save the final trained `.pt` model | For any run longer than ~15 minutes, **also add `--save-every 1000000`** (or `2000000`) so checkpoints are saved periodically in case your Mac sleeps or reboots. |

### Safe Rule of Thumb for Learning Rates (`--lr` / `--end-lr`)

| Situation | Suggested `--lr` | Suggested `--end-lr` | `--warmup-cycles` |
|---|---|---|---|
| Fresh tiny DMP net `[80]` from scratch | `1e-3` | *(none)* | `0` |
| Growing a net (`--expand` or `--expand-depth`) | `5e-5` | `5e-6` *(on final 0-ply leg)* | `0` |
| Transferring DMP → Cubeless Money (`--warm-start-equity`) | `5e-5` | `5e-6` | `20` |
| Transferring Cubeless → Cubeful (`--warm-start-cubeful`) | `1e-4` (2M adapt), then `6e-5` (0-ply) | `5e-7` | `20` *(on adapt leg only)* |
| Cubeful 1-ply fine-tuning (`--oneply`) | `1.8e-5` | `3e-7` | `0` |
| Prob5 0-ply transfer (`--warm-start-equity-trunk`) | `1e-4` | `1e-5` | `20` |
| Prob5 1-ply fine-tuning (`--oneply`) | `1.8e-4` | `2e-6` | `0` |

---

## 8. The Full Curriculum: Growing a Beginner Net into a Grandmaster

Why doesn't PureTD just train `[512, 512, 256, 256]` cubeful backgammon directly from random weights? Because large networks learn much faster and reach higher final strength when trained in **stages** (see [experiments/retraining/README.md](../experiments/retraining/README.md) for the exact published chain):

1. **Stage 1 — DMP Ladder (`17.3M` episodes, ~1.5–2 hours on M4 Pro):**
   Start tiny (`[80]`), alternate widening (`--expand`) and deepening (`--expand-depth --expand-depth-eps 1e-4`) up to `[512, 512, 256, 256]`, then run 1M episodes of 1-ply DMP refinement.
2. **Stage 2 — Cubeless Money (`30.5M` episodes, ~1 hour 0-ply + ~16–20 hours 1-ply):**
   Use `--warm-start-equity` (with `--warmup-cycles 20`) to teach the DMP brain about gammons and backgammons.
3. **Stage 3 — Cubeful Money (`198M` total for full from-scratch reproduction; or overnight 5M–15M fine-tuning):**
   Use `--warm-start-cubeful` (widens 196 → 200 inputs, `--warmup-cycles 20`) to teach doubling-cube decisions (`cf_adapt` → `cf_seed` 0-ply → `cf_const` / `cf_descent` / `cf_restart` 1-ply).
4. **Stage 4 — Prob5 Fork (`71M` total from scratch; runs independently from Stage 2):**
   Use `train_prob5.py --warm-start-equity-trunk` (with `--warmup-cycles 20`) to train the 5-output probability model used for match play and Janowski analysis.

### What Is Practical to Run Locally on Your M4 Pro?

| Goal | Typical Episodes | Approx. Time on M4 Pro (idle) |
|---|---:|---:|
| First toy DMP net (`[80]`) | `100k` | **~30 seconds** |
| Full DMP ladder (`s1–s8`, `[80]` → 4L 1-ply) | `17.3M` | **~1.5–2 hours** |
| Full Cubeful 0-ply seed (`cf_seed`) | `25M` | **~1.5–1.8 hours** |
| Full Prob5 0-ply seed (`p5_seed`) | `6M` | **~35–45 minutes** |
| Overnight 1-ply experiment / fine-tune (from `best_models/`) | `10M` | **~12–15 hours** |
| Full from-scratch Prob5 1-ply (`65M`) | `65M` | **~3.5–4 days** |
| Full from-scratch Cubeful 1-ply (`171M`) | `171M` | **~8–11 days** |

> **Tip for beginners:** You almost never need to train from scratch! Starting from the pre-trained checkpoints in `best_models/` (via `--resume`, `--expand`, or `--expand-depth`) lets you run meaningful experiments in minutes or overnight.

---

## 9. How to Test Whether Your Model Actually Improved

**Never judge playing strength from the training loss alone.** Because your model plays *against itself*, as it gets stronger its opponent also gets stronger, so the training loss stays nearly flat even while the AI is getting dramatically smarter!

Instead, pit your new checkpoint against a fixed baseline (such as `best_models/cubeful_money_512_512_256_256.pt` or GNU Backgammon):

### Quick Match via `play_models.py`

```bash
.venv/bin/python play_models.py \
  --model1 working_models/cf_1ply.pt \
  --model2 best_models/cubeful_money_512_512_256_256.pt \
  --game-mode cubeful-money --jacoby \
  --games 10000 --workers 14 --paired-dice
```

### Large Variance-Reduced Head-to-Head (`experiments/head_to_head/run.py`)

```bash
.venv/bin/python experiments/head_to_head/run.py \
  --side1 working_models/cf_1ply.pt \
  --side2 best_models/cubeful_money_512_512_256_256.pt \
  --game-mode cubeful-money --jacoby \
  --games 50000 --workers 14 --save working_models/h2h_test
```

### How to Read the Result

- **`--paired-dice`** plays every dice sequence **twice** — once with Model 1 as White, once with Model 2 as White — canceling out lucky rolls.
- Results are reported in **mEq/game** (milli-equity per game = thousandths of a point per game) with a **95% confidence interval (CI)**:
  - **`+10.0 mEq/game [+4.0, +16.0]`**: Your new model is statistically stronger (the entire interval is above `0`).
  - **`+1.2 mEq/game [-3.5, +5.9]`**: Too close to call — either the models are roughly equal or you need more games (`--games 50000` or `200000`).
  - For perspective, `+10 mEq/game` is a meaningful skill jump in backgammon (roughly `~1.0` Performance Rating point).

---

## 10. Stopping, Resuming, and Troubleshooting

### Stopping & Resuming Safely
- Always pass `--save-every 1000000` (or `2000000`) on long runs. Checkpoints appear as `working_models/cf_ep1000000.pt`, `cf_ep2000000.pt`, etc.
- Press `Ctrl+C` anytime to stop cleanly.
- To resume later, pass `--resume working_models/cf_ep2000000.pt` and adjust `--num-episodes` to the remaining episodes you want to run.
- To prevent your Mac from sleeping during an overnight run, prefix the command with `caffeinate -i`:
  ```bash
  caffeinate -i env BG_ROUND_TIMING=1 .venv/bin/python train_batch.py ...
  ```

### Common Issues & Fixes

| Symptom | Likely Cause | Fix |
|---|---|---|
| `recent batch loss nan` | Learning rate `--lr` too high (especially on linear `equity` models) | Restart from last good checkpoint with a lower `--lr` (e.g. `5e-5` for 0-ply, `1.8e-5` for 1-ply) and optionally `--grad-clip 1.0`. |
| `NOTE: --c-collect ... falling back to the Python collector` | `libpuretd_neon.so` wasn't built, or you used a flag unsupported by the C collector (`--boltzmann-temp`, `--oneply-acting`) | Run `bash c_api/build.sh neon`, and avoid `--boltzmann-temp` / `--oneply-acting` when you want fast C collection. |
| `--device mlx` raises a Metal error | Running inside a headless SSH session or restricted sandbox without GPU access | Run from a normal macOS Terminal session, or fall back to `--device cpu` (still very fast for 1-ply!). |
| Throughput is much lower than expected | Other heavy apps/builds running on the Mac, or forgot `--pipeline-collect` | Check `uptime` (load average should be low when idle) and make sure `--pipeline-collect` and `--workers 14` are set. |
| `ERROR: --resume and --hidden ...` or `WARN: --hidden ignored` | `--resume` inherits the checkpoint's exact architecture | Remove `--hidden` when resuming; use `--expand` or `--expand-depth` if you want to make the network bigger. |

### Optional Environment Overrides (Advanced)

- `BG_COLLECT_THREADS=0` — Switches off the in-process thread pool and falls back to `multiprocessing` subprocesses (use `--workers 10` on M4 Pro if you do this).
- `BG_COLLECT_CHUNK_EPS=4` — Smaller dynamic work chunks (useful for very wide 5L 1-ply runs to eliminate tail latency on E-cores).
- `BG_MLX_EVAL_EVERY=16` — Number of MLX batches queued before syncing GPU to host (default `16`).
- `BG_ROUND_PHASES=1` — Detailed per-phase breakdown (`collect`, `submit`, `assemble`, `perm`, `steps`) for performance debugging.

---

## 11. Plain-English Glossary

- **Activation (`relu`)**: A simple mathematical switch inside each neuron (`max(0, x)`) that lets the network learn non-linear patterns like "having a 6-prime is way better than six separate points."
- **Adam**: The default optimizer that automatically scales each weight's update step based on its recent gradient history.
- **Batch Size (`--batch-size`)**: How many board positions are averaged together before making one weight update (standard: `256`).
- **Bellman Backup**: Computing a board's training target from the network's evaluation of the next board(s) after a move (0-ply = one sampled roll, 1-ply = exact average over all 21 rolls).
- **BGNV / `.bin`**: Compact binary weight format exported once per round so the fast C/Rust NEON self-play engine can evaluate positions without Python or PyTorch overhead.
- **Checkpoint (`.pt`)**: Saved PyTorch model file containing architecture info and trained weights.
- **DMP (Double Match Point)**: A 1-point match ("Crawford/post-Crawford 1-away, 1-away") where gammons, backgammons, and the doubling cube do not exist — only winning matters.
- **Episode**: One complete self-play game of backgammon.
- **Equity / mEq**: Expected points won per game (`+1.0` = winning a single game, `+2.0` = gammon, `+3.0` = backgammon). `1 mEq` = `0.001` equity points.
- **Learning Rate (`--lr` / `--end-lr`)**: Step size used when adjusting weights; annealed downward over a run for fine precision.
- **Loss**: Numerical measure of how far off the network's predictions were from the TD targets on a batch.
- **MLX (`--device mlx`)**: Apple's native machine-learning framework that compiles PureTD's training steps directly onto the Apple Silicon Metal GPU over unified memory.
- **NEON (`--c-collect-backend neon`)**: Apple Silicon's CPU vector instructions used by `rust/puretd-nn` to evaluate hundreds of thousands of sparse backgammon boards per second.
- **Pipelining (`--pipeline-collect`)**: Collecting round `N+1` on the CPU while simultaneously training round `N` on the GPU.
- **Prob5**: A 5-output model predicting `P(win)`, `P(win gammon)`, `P(win bg)`, `P(lose gammon)`, `P(lose bg)` separately.
- **TD(0)**: Temporal-Difference learning — adjusting each position's evaluation toward the evaluation of the next position in the game.
- **Warm Start (`--warm-start-*`)**: Reusing the learned hidden layers from a simpler task (e.g. DMP) to kick-start a harder task (e.g. Cubeful Money).
