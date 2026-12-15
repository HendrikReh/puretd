# Pairwise ranking before bearing off

15 December 2026 · PureTD `2fcc404` · 5L-Wide Prob5 · M4 Pro

**Keep the parent model.** Balanced ranking corrected more training mistakes, tied the BCE control on clear held-out pairs and lost both direct game comparisons against the parent. The unweighted loss also missed the screening threshold. No production model or search setting changed during this pilot.

## Does ranking improve the order of the moves?

The [pre-bearoff study](PRE_BEAROFF.md) reduced value errors but left the order of the sampled alternatives unchanged. This pilot isolates the additional effect of pairwise ranking within a new training protocol. Only comparisons within this pilot isolate the loss function.

Each of two seeds starts from the same frozen parent. We use both successors from each of the 160 previously sampled synthetic roots. The original move is the parent's cubeless 0-ply favorite and its rival was sampled from the other legal moves. Both boards are encoded for the opponent on roll. A lower opponent equity is better. The two bands cover deficits of 170–199 and at least 200 pips with all 30 checkers in play.

- **BCE** fits the five probabilities of the rollout targets with binary cross entropy on the logits. Each batch also includes ordinary 0-ply self-play positions with the parent's raw sigmoid predictions as anchors.
- **Rank** adds `0.002 × softplus(−sign(target gap) × predicted gap / 0.06)` averaged over clear pairs. Each gap is the original successor's equity minus the rival's equity, with Prob5 nesting enforced for the prediction. We call an absolute rollout gap of at least 0.05 clear. This cutoff is a training heuristic and carries no statistical significance guarantee.
- **Balanced** weights the 14 clear rival wins by 111/14 before taking the same mean. This gives both classes equal total weight and increases the overall ranking weight. We added this variant after inspecting the training errors and before scoring the holdout. The first two arms reproduced byte-identical BGNV exports.

We used 400 CPU PyTorch Adam updates per arm at 1e-5 with gradient norm clipping at 1. Each batch had 16 pairs and 224 anchors. Every pair appeared 40 times. The three arms shared a shuffled plan within each seed. The anchor pools from 800 games had 45,288 and 45,745 rows after exclusions. We verified all seven Rust model exports against the Python checkpoints. The two seeds share training and validation pairs.

## Ordering and loss on held-out pairs

We generated 80 new synthetic roots with seed 840200, 40 per band, and evaluated both successors using 324 stratified trials per row truncated at 32 plies with variance reduction on the first eight. None of the 240 encoded rows overlapped the training bank, either anchor pool or the 105,320 protected evaluation states. We checked the source hashes and rejected duplicate rows before scoring.

Loss is the mean rollout equity sacrificed by choosing the worse of two moves, in mEq per decision over **all** pairs. Clear errors count only the pairs above the gap threshold. Both seeds produced the same clear error counts.

| Model | Training errors / 125 | Training loss | Held-out errors / 53 | Held-out loss, 840201 | Held-out loss, 840202 |
|---|---:|---:|---:|---:|---:|
| Parent | 14 | 13.311 | 9 | 17.073 | 17.073 |
| BCE | 13 | 12.348 | 6 | 12.560 | 12.560 |
| Rank | 12 | 11.896 | 7 | 14.009 | 14.009 |
| Balanced | 8 | 9.409 | 6 | 11.349 | 11.019 |

Balanced corrected eight clear training errors and created two. On the 53 clear held-out pairs both BCE and Balanced corrected three and introduced none. They corrected two of the same errors. Relative to BCE, Balanced improved two pairs and worsened one in seed 840201, then improved three and worsened one in seed 840202. Across the 80 pairs the gain was +1.212 [−6.130, +9.565] and +1.542 [−5.672, +9.894] mEq per decision using 10,000 paired bootstrap resamples. These intervals describe variation across the selected pairs. Rollout error and the unknown frequency of these unusual positions in real games limit the interpretation.

## Paired games against the parent

Each matchup used 5,000 new dice pairs for that matchup, swapping seats, with a fixed 4L luck reference at cubeless 0-ply. Positive luck-adjusted mEq per game favors the candidate. We recomputed all six estimates and 95% intervals from the raw paired records and verified the three checkpoint hashes for every comparison. The largest absolute luck-centering z-score was 1.54 and no game exceeded 128 turns.

| Loss | Seed 840201 | Seed 840202 |
|---|---:|---:|
| BCE | −0.596 [−1.812, +0.620] | −0.287 [−1.495, +0.921] |
| Rank | −0.831 [−2.040, +0.377] | −0.589 [−1.811, +0.633] |
| Balanced | −1.704 [−3.111, −0.297] | −2.151 [−3.517, −0.785] |

Dice seeds add 100, 200 or 300 to the training seed respectively. The intervals reflect sampling variation for these fixed networks. They do not measure variation across training runs. Neither seed reached the +1.5 mEq screening requirement with a positive lower bound. Balanced lost to the parent in both comparisons with the entire interval below zero.

## Direct comparison with the BCE control

We ran an additional 40,000 games after the parent comparisons. The control in each matchup used the same training seed, anchor rows, successor pairs and batch order. Dice seeds add 400 for Rank and 500 for Balanced. We verified these four pairs of checkpoints and the common 4L reference, then recomputed the estimates from the raw records.

| Candidate against BCE | Seed 840201 | Seed 840202 |
|---|---:|---:|
| Rank | +0.257 [−0.665, +1.179] | −0.807 [−1.708, +0.094] |
| Balanced | −1.343 [−2.558, −0.127] | −1.670 [−2.912, −0.429] |

The sign of the unweighted effect varied across the two runs. Balanced lost to its matched control with both intervals below zero. This reinforces the decision to stop at the pilot. The 100,000 games across both sets of comparisons test these fixed models only.

## Exploratory money search

We reused the previous reserve's 68 Snake checker positions in the two deficit bands. These positions were already inspected in the earlier study and are useful only as a diagnostic. The parent's grades matched the previous run. PR is 500 times mean rollout equity loss per decision, with lower values better.

| Model, same aggregate PR for both seeds | 0-ply, 36 common grades | 2-ply, 11 common grades |
|---|---:|---:|
| Parent | 39.4113 | 11.7258 |
| BCE | 36.4828 | 17.2760 |
| Rank | 40.5617 | 17.2760 |
| Balanced | 37.2252 | 18.2059 |

**Incomplete coverage changes the conclusion.** At 2-ply, 40 of the parent's picks and only 25 or 23 of the Balanced picks had grades. Just seven lower-band and four higher-band boards had grades for every model. The Balanced gain across these 11 boards was −6.480 PR [−29.360, +11.651]. Restricting the comparison to parent and Balanced alone changes the sample to 17 boards per seed and yields +8.865 [−13.200, +31.035] and +8.414 [−13.785, +31.783]. Intervals use 4,000 paired board resamples. These sign changes and missing grades prevent a reliable conclusion about search strength.

A stronger follow-up would freeze a new, broader set of natural contact decisions and roll out the union of moves actually selected by the models. The ranking pilot gives no reason to expand this synthetic training recipe.

## Reproduce

Start from the [completed pre-bearoff experiment](PRE_BEAROFF.md#reproduction) with its audited bank, exclusion list, reserve, compiled examples and Python environment. Use a fresh output directory.

```bash
caffeinate -i bash experiments/grandmaster/ranking.sh runs/pre runs/ranking
```

The run writes training plans, checkpoints, exports and per-seed metrics under `fit/`, the fresh pair bank and report under `validation/`, paired game records under `games/` and `controls/`, reference subsets and scores under `search/` and raw logs under `log/`. These outputs stay local and ignored by Git.
