# Grandmaster pilot on Apple Silicon

This experiment asks whether deeper labels, a cube policy change or a sixth hidden layer improve PureTD's current 5L-Wide Prob5 model. The reference models stay fixed throughout. See the [promotion criteria](../../docs/evaluation-and-gates.md) for what it takes to ship a new model.

The [14 December 2026 pilot results](RESULTS.md) cover the paired screens, held-out calibration and timing checks. The [contact follow-up](CONTACT.md) evaluates targeted rollout training on new samples.

## Reproducing the experiment

Run from the root of a PureTD worktree with the [Apple Silicon training environment](../../docs/training-guide.md). Keep a separate output directory for each experiment. The examples below use a fresh `runs/gm`. The external rollout files stay in the local benchmark directory.

```bash
mkdir -p runs/gm logs
.venv/bin/python tools/export_bgnv_stdlib.py --all
cargo build --offline --release --manifest-path rust/Cargo.toml -p puretd-search \
  --example bench_phase6_3ply --example bench_match_scores --example label_bank
bin=rust/target/release/examples
p5=local-exports/experimental/cubeless_prob5_768_768_512_256_256.bin
cf=local-exports/experimental/cubeful_money_768_768_512_256_256.bin
ref=local-exports/cubeless_prob5_512_512_256_256.bin
suite="/Volumes/OWC Envoy Ultra/Development/bgsage/backgame_ref_positions/benchmark"
```

The examples need `local-exports/bg_bearoff_c.bin`. Build it with the Rust `build_bearoff` example if absent. Training uses the NEON C collector and MLX. Run `bash c_api/build.sh neon` before training in a new worktree.

## A. Locate decision errors

```bash
"$bin/bench_phase6_3ply" --reference-dir "$suite" --model "$p5" --mode prob5jan \
  --n-checker 240 --n-cube 94 --stride 7 --skip-3ply --decisions runs/gm/p5.jsonl
"$bin/bench_phase6_3ply" --reference-dir "$suite" --model "$cf" --mode cubeful \
  --n-checker 240 --n-cube 94 --stride 7 --skip-3ply --decisions runs/gm/cf.jsonl
.venv/bin/python tools/grandmaster_scores.py compare runs/gm/p5.jsonl runs/gm/cf.jsonl
"$bin/bench_match_scores" "$p5" "$ref" 3 >runs/gm/match-a.jsonl
```

The money comparison pairs by board, cube, dice and decision. A checker position enters the comparison only when every requested model has a rollout for each of its 0-, 1- and 2-ply choices, including the clamped 2-ply variant. The sample consists of difficult contact positions. Its PR is 500 times mean equity lost per decision. It does not estimate whole-game XG++ PR.

The match probe samples contact and race positions separately from the fixed GNUbg self-play pool. It tests six scores, with the on-roll player's points to go listed first. Each sampled checker position gets 1,296 common-dice trials per distinct candidate, using a fixed 4L evaluator for playouts. Candidates include all tested picks and the referee's best two. Forced moves are skipped. Cube offers are graded where allowed. Responses count only when the rollout recommends doubling. The reported loss is a fraction of match-winning chance. This small, noisy sample measures agreement with an internal rollout policy.

## B. Refresh expert targets between TD rounds

```bash
caffeinate -i .venv/bin/python tools/grandmaster_prob5.py control runs/gm/control
caffeinate -i .venv/bin/python tools/grandmaster_prob5.py expert runs/gm/expert
```

Each arm starts from `3084f468`, plays 100 games per round and trains on 4,000 rows for five rounds. The ten workers use the same per-round seeds and chunk sizes in all arms. The trajectories can diverge once the policies change. Each arm uses 16 Adam updates per round, BCE, a batch size of 256, learning rate 4e-6 and gradient clipping at 1.0.

Each expert round samples 3,200 TD rows, 600 fresh 2-ply rows and 200 hard contact or rival rows without replacement. Hard targets use 72 trials truncated at 12 plies with six variance-reduction plies. Rust generates those labels from the latest pre-update model. This is a small screening experiment. Reusing the held-out benchmark for labels would invalidate its scores.

Rerun the same training command with `--resume` after an interrupted round. The last completed round's weights, optimizer state and metrics are in `progress.pt`. The interrupted round regenerates its self-play and labels. Resume requires the original run settings, parent weights and expert binary. A fresh run refuses an existing output directory.

## C. Check cube efficiency and selective search

```bash
for x in 0.76 0.68 0.84
do
  "$bin/bench_phase6_3ply" --reference-dir "$suite" --model "$p5" --mode prob5jan \
    --n-checker 0 --n-cube 450 --stride 1 --skip-3ply --janowski-x "$x" \
    --decisions "runs/gm/cube-$x.jsonl"
done
.venv/bin/python tools/grandmaster_scores.py cube runs/gm/cube-0.*.jsonl --exclude runs/gm/p5.jsonl
"$bin/bench_match_scores" "$p5" "$ref" 8 0.84 32 >runs/gm/match-c.jsonl
"$bin/bench_phase6_3ply" --reference-dir "$suite" --model "$p5" --mode prob5jan \
  --n-checker 0 --n-cube 94 --stride 7 --decisions runs/gm/deep.jsonl
.venv/bin/python tools/grandmaster_scores.py deep runs/gm/deep.jsonl
```

After excluding A's boards, split the remaining money boards by a stable hash. Minimize 2-ply PR on the training half for each of two groups, based on whether either player has a checker on the bar. Compare with the fixed 0.76 default on the held-out half. Use paired bootstrap intervals over whole boards, keeping offers and takes together. The match probe compares a fixed 0.84 with 0.76 on fresh positions. The experimental search rule switches to 3-ply when the 2-ply offer or response margin is below 0.06 equity. It uses A's cube sample and is exploratory.

## D. Isolate the effect of depth

```bash
caffeinate -i .venv/bin/python tools/grandmaster_prob5.py depth runs/gm/depth
cargo test --offline --release --manifest-path rust/Cargo.toml -p puretd-search \
  --test phase4_match_parity m4_pro_10_pcore_match_2ply_latency -- --exact --nocapture
"$bin/bench_match_scores" "$p5" --latency >runs/gm/parent-latency.jsonl
"$bin/bench_match_scores" runs/gm/depth/candidate.bin --latency >runs/gm/depth-latency.jsonl
"$bin/bench_match_scores" runs/gm/depth/candidate.bin --latency >runs/gm/depth-reverse-latency.jsonl
"$bin/bench_match_scores" "$p5" --latency >runs/gm/parent-reverse-latency.jsonl
```

Append a near-identity 256-unit ReLU layer with 1e-5 noise. Stop before updating if the mean absolute equity change exceeds 1 mEq on the first self-play pool. The depth arm uses the control arm's TD-only schedule. On an idle M4 Pro, measure 20 cold-cache 5-away/3-away decisions after warm-up with ten threads. The local phase 4 latency test requires both mean and maximum times within 200 ms for moves and 80 ms for the cube.

### Checking 5L-Wide latency and move parity

Use the exported 5L-Wide parent and bearoff file from the setup above. Run the timing check on an idle M4 Pro, separately from the training and profiling commands.

```bash
cargo test --offline --release --manifest-path rust/Cargo.toml -p puretd-search \
  --test phase4_match_parity m4_pro_10_pcore_wide_match_2ply_latency \
  -- --ignored --exact --nocapture
"$bin/bench_match_scores" "$p5" --profile 100 >runs/gm/wide-profile.jsonl
```

The test uses the same 20 cold-cache positions and budgets as the production check. It also checks the winning legal-play index and exact match-winning chance on positions 0, 11, 12 and 17. The optional profile separates the 1-ply screen from the 2-ply search. To compare two builds, save a profile from each and compare each position’s `ranked` array. Every entry records the legal-play index, search depth and raw 64-bit score. Use an integer-preserving JSON reader such as Python’s `json` module.

See the [money search measurements](MONEY_LATENCY.md) for the 21 pre-bearoff positions, the exact-score comparison and the independent 5L-Wide money latency test.

## Playing-strength screen

For each candidate, use the same fixed 4L luck reference. Compare each new treatment directly with the matched TD control as well. The candidate must gain at least 1.5 mEq/game against the frozen incumbent to advance. Reserve independent seeds for confirmation. A short training pilot cannot rule out gains from a longer run.

```bash
screen_prob5_pair() {
  caffeinate -i env VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 \
    .venv/bin/python experiments/head_to_head/variance.py --backend neon --single-pass \
    --game-mode cubeless-money --side1 "$1" --side2 "$2" \
    --reference best_models/cubeless_prob5_512_512_256_256.pt \
    --pairs 5000 --workers 10 --chunk-pairs 50 --seed "$3" --out "logs/$4.npz"
}
parent=best_models/experimental/cubeless_prob5_768_768_512_256_256.pt
for arm in control expert depth
do
  screen_prob5_pair "runs/gm/$arm/candidate.pt" "$parent" 2026121417 "$arm-vs-p5"
done
for arm in expert depth
do
  screen_prob5_pair "runs/gm/$arm/candidate.pt" runs/gm/control/candidate.pt 2026121418 "$arm-vs-control"
done
```
