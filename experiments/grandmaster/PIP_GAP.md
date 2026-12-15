# Extreme pip differences in 5L-Wide contact training

**Keep the current weights and stop before scaling up.** Neither 5L-Wide Prob5 expert reached the screening target of +1.5 mEq per game over the frozen parent with a positive lower 95% bound. Neither improved 2-ply decisions with a deficit of 140 pips or more. This experiment builds on [the contact study](CONTACT.md) at `ff68b2e`.

## Playing strength on 14 December 2026

Each comparison used 5,000 independent dice pairs in cubeless money play at 0-ply with the fixed 4L luck reference. Entries give the first model's adjusted mEq per game and 95% interval. Higher is better. The six comparisons used separate dice seeds. Across 60,000 games, the maximum absolute luck-centering z-score was 2.45 and no game exceeded the payoff cap.

| Matchup | Seed 731021 | Seed 731022 |
|---|---:|---:|
| Expert vs parent | −0.054 [−0.620, +0.513] | −0.233 [−0.780, +0.315] |
| Control vs parent | −0.029 [−0.476, +0.417] | −0.008 [−0.546, +0.530] |
| Expert vs control | +0.462 [−0.007, +0.931] | −0.153 [−0.630, +0.325] |

The interval for each expert against its parent includes zero and excludes the target gain. The two seeds share the same rollout bank. The intervals describe game variation for fixed checkpoints.

## Held-out decisions

PR is 500 times mean rollout equity lost per decision. Lower is better. We used the common graded choices across all five models separately at each depth. Of 631 checker positions, 604 qualified at 0-ply and 614 at 2-ply. The 2-ply extreme sample covers 149 of 161 positions, including 108 of 120 where the player on roll trailed. The Snake subset overlaps the extreme sample.

| Model | Checker 0-ply | Checker 2-ply | Gap ≥ 140 | Trailing ≥ 140 | Snake | Double | Take |
|---|---:|---:|---:|---:|---:|---:|---:|
| Parent | 6.230 | 4.771 | 15.381 | 17.883 | 18.237 | 0.608 | 0.000 |
| Control 731021 | 6.234 | 4.790 | 15.480 | 18.019 | 18.262 | 0.608 | 0.442 |
| Expert 731021 | 6.251 | 4.771 | 15.408 | 17.919 | 18.265 | 0.608 | 0.795 |
| Control 731022 | 6.204 | 4.765 | 15.381 | 17.883 | 18.237 | 0.608 | 0.000 |
| Expert 731022 | 6.247 | 4.784 | 15.408 | 17.919 | 18.265 | 0.608 | 0.000 |

All columns after the first checker column use 2-ply. Snake includes 138 of 151 checker positions. The cube columns cover 63 offers and 38 responses. Both experts' paired 2-ply PR gains over the parent were −0.026 [−0.079, 0.000] on extreme positions and −0.036 [−0.109, 0.000] when trailing by at least 140. Across all graded checker positions the respective gains were +0.001 [−0.042, +0.046] and −0.013 [−0.033, 0.000]. Intervals use 4,000 paired bootstrap resamples of whole boards. On 148 of 149 extreme boards both experts had the same loss as the parent. On the remaining Snake board (254 vs 29 pips, roll 3-2, centered cube), both incurred 0.00782 more equity loss. These grades measure regret and cannot identify moves with identical grades.

## What the sample captured

The previous miner produced a median absolute gap of 22 pips. The new `--extreme-contact` option retains the blockade and close-choice filters, requires an absolute difference of at least 140 pips and fills four quotas in game order. Out of 212,173 self-play games, 1,088 unique roots survived selection. With clear bars, 654 were trailing and 272 leading. With either bar occupied, 108 were trailing and 54 leading. Python independently checked the quotas from the encoded features. All 1,088 triples survived deduplication and holdout filtering.

| Sample before grading | Roots | Median gap | Trailing | Bar occupied | Any checker borne off |
|---|---:|---:|---:|---:|---:|
| Training bank | 1,088 | 146 | 762 | 162 | 614 |
| Seed 731021 | 1,024 | 146 | 727 | 150 | 581 |
| Seed 731022 | 1,024 | 146 | 717 | 154 | 578 |
| Held-out Snake | 151 | 174 | 110 | 19 | 8 |

The new median gap is closer to the Snake median. However, 56% of training roots already have at least one checker off compared with 5% of Snake boards. This post-hoc observation suggests testing the yield of large deficits **before either side bears off** in a small self-play sample. A new experiment would need a fresh evaluation set. The current data cannot establish why transfer failed.

The [pre-bearoff study](PRE_BEAROFF.md) traces the largest misses and tests two deficit bands using the reserved boards.

## Protocol and reproduction

- **A** excluded all 2,628 unique starting boards from the pilot and previous contact study. We froze disjoint sets of 700 boards each, kept A in reserve and scored the frozen parent on D. The exclusion list protected 105,320 encoded inputs across both sets, including legal checker successors in both perspectives.
- **B** used seed 731020 to label each root and its two best 0-ply successors with 324 stratified variance-reduced trials per board. The 1,057,536 trials used a 16-ply truncation and eight plies of variance reduction.
- **C** used the [matched training protocol](CONTACT.md#protocol) with two new seeds. The 3,000 fresh 1-ply TD games per seed produced 168,462 and 171,562 rows respectively. After excluding 4 and 9 collisions, each pair shared 118,784 TD rows and four copies of 3,072 sampled inputs in the same order. Only the targets on those inputs differed. The control used the parent's probabilities and the expert used rollouts. Each arm took 512 MLX Adam updates. All 1,334,021 float32 parameters matched between each PyTorch checkpoint and its BGNV export.
- **D** used the game and held-out comparisons above, followed by the [idle M4 Pro latency protocol](CONTACT.md#protocol). All 240 cold-cache measurements on the 20 fixed match positions passed the 200 ms move and 80 ms cube budgets. The slowest move took 177.09 ms (expert 731022) and the slowest cube decision took 34.01 ms (parent). Each model repeated its checker choices in the reverse pass. One attempt overlapped a busy renderer and was logged separately and repeated. These maxima apply to this pool on an idle Mac.

Prepare the same Apple Silicon build and reference files as in [the previous study](CONTACT.md#reproduce-the-run). Use its original run directory as `prior` and choose a new output directory. Phase A reads `a/pilot.jsonl`, `a/cubes.jsonl` and both `{a,d}/refs` directories from the prior run. No trained checkpoints from the prior study are needed.

```bash
set -e
suite="/Volumes/OWC Envoy Ultra/Development/bgsage/backgame_ref_positions/benchmark"
prior=runs/contact
out=runs/pip-gap
for phase in a b c d
do
    caffeinate -i bash experiments/grandmaster/contact.sh --extreme "$phase" "$out" "$suite" "$prior"
done
.venv/bin/python tools/grandmaster_contact.py describe "$out"
```

For the separate latency check, use seeds 731021 and 731022 in the previous study's timing loop. Keep the 4L and 5L-Wide baselines and repeat in reverse order. Raw decisions, games, labels, sampling plans and checkpoints stay in the ignored run directory.
