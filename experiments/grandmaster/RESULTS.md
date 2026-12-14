# PureTD Grandmaster pilot, 14 December 2026

These are local M4 Pro measurements using the [pilot protocol](README.md) with PureTD main `8f6d3ce` as the starting point. The reference networks were Prob5-Wide `3084f468`, cubeful Wide `20510cbd` and the 4L Prob5 rollout and luck reference `88b03c1c`.

**Decision.** Keep the current production models and Janowski setting. Neither training treatment cleared the 0-ply screening gate. The production 4L passed the idle latency test. Both larger Prob5 models exceeded the maximum move time. This pilot does not establish a new XG++ rating or a limit on what longer training could achieve.

## A. Decision quality

Seven existing money rollout suites supplied 231 eligible contact checker positions and 66 cube positions. Both networks had complete rollout grades at all tested depths for 217 checker positions. The table uses this intersection. PR is lower for stronger decisions.

| Decision | Count | Prob5Jan 0-ply | Prob5Jan 2-ply | Cubeful 0-ply | Cubeful 2-ply |
|---|---:|---:|---:|---:|---:|
| Checker | 217 | 6.761 | 4.342 | 7.149 | 4.157 |
| Checker, snake subset | 52 | 17.268 | 12.768 | 17.272 | 13.228 |
| Offer | 66 | 7.152 | 4.206 | 5.405 | 5.657 |
| Take | 24 | 3.264 | 3.423 | 3.264 | 3.423 |

The snake subset contributed 70% of the Prob5Jan checker loss at 2-ply. The four backgame suites contributed 60 shared checker decisions, each suite averaging under 1 PR at 2-ply. These concentrations depend on the suite composition. The cubeful 2-ply column uses the base setting. Clamping leaves reduced cubeful offer PR to 4.396 on these same offers.

The separate match probe sampled 36 positions, six per score. Thirty had multiple checker candidates. On 15 contact decisions, mean match-winning chance lost dropped from 0.380 percentage points at 0-ply to 0.088 at 2-ply. On 15 races the tested choices had zero measured loss at both depths. These small samples cannot establish match strength. The reference was the 4L rollout engine using 1,296 trials, and the checker comparisons considered a limited candidate set.

## B. Online expert guidance

The control collected 28,198 self-play rows and the expert arm collected 28,434. Both used 20,000 training rows in 80 optimizer steps. The expert arm used 16,000 TD rows, 3,000 two-ply labels and 1,000 rollout labels. Each round exported a different teacher. Both arms trained for 500 games. The larger 500,000-game plan would require about one million rollout rows at the same sampling rate.

| Candidate vs opponent | Adjusted mEq/game | 95% interval |
|---|---:|---:|
| TD control vs frozen parent | +0.064 | [−0.420, +0.549] |
| Expert vs frozen parent | +0.128 | [−0.307, +0.563] |
| Expert vs TD control | +0.051 | [−0.426, +0.527] |

All three tests used 5,000 paired dice pairs at 0-ply in cubeless money play. The direct expert-versus-control comparison used a separate seed. No candidate reached the +1.5 mEq/game threshold. The intervals describe game sampling for these specific checkpoints. They do not measure variation across training seeds or predict the return from a longer run.

## C. Cube efficiency

The full money sample had 367 boards and 485 offer or response decisions. After removing the boards already used in A, 189 decisions trained the rule and 204 decisions on 154 distinct boards tested it. The procedure selected 0.68 in both bar groups from 0.68, 0.76 and 0.84. There was no useful separation by bar occupancy.

| Held-out group | Decisions | Default 0.76 PR | Selected 0.68 PR |
|---|---:|---:|---:|
| Empty bars | 131 | 9.828 | 12.610 |
| Occupied bar | 73 | 2.350 | 2.350 |
| Combined | 204 | 7.152 | 8.939 |

The paired gain was −1.787 PR with a 95% board bootstrap interval of [−6.335, +0.798]. Keep the default. Choosing a different setting after seeing this holdout would require another independent sample.

The separate match check compared 0.76 and 0.84 at six scores on 96 fresh positions. The measured regret was identical across settings at both depths for 81 graded checker choices, 32 offers and nine responses. At 2-ply the mean losses were 0.075, 0.002 and 0.000 percentage points of match-winning chance respectively. The small number of graded cube responses limits what this tells us about calibration.

The selective 3-ply rule expanded 29 of A's 66 cube positions and matched the full 3-ply PR on the 90 decisions. PR fell from 3.997 to 3.659. Two decisions improved and one worsened. The gain of 0.338 PR had a 95% board bootstrap interval of [−0.528, +1.393]. These are retrospective decision scores. The test did not measure the runtime of a deployed selective search policy.

## D. Additional depth

The sixth ReLU layer expanded the Prob5 network from 1,334,021 to 1,399,813 parameters. Before training, mean absolute equity displacement was 0.0604 mEq on 5,598 positions. The depth candidate completed the same 500-game, 20,000-row TD schedule as the control. Across all three candidates on the first 1,000 fixed-pool boards, the largest absolute difference between PyTorch and exported NEON outputs was below 1.9e-6 for probabilities and 3.5e-6 for equity.

| Six-layer model vs opponent | Adjusted mEq/game | 95% interval |
|---|---:|---:|
| Frozen 5L-Wide parent | −0.004 | [−0.520, +0.512] |
| Matched TD control | +0.051 | [−0.295, +0.397] |

Across all five screens, each with 5,000 pairs, the largest absolute luck-centering z-score was 1.03. No game exceeded the payoff cap. All three candidate checkpoints remain experimental.

### Idle match latency

The production `m4_pro_10_pcore_match_2ply_latency` test passed. The larger models used the same first 20 fixed-pool positions, warm-up, cache clearing, match score and thread count. Each larger model ran twice, reversing the order for the second pass. Background work was sampled every second. Two earlier attempts overlapped other builds and were excluded.

| Model and pass | Mean move, ms | Maximum move, ms | Moves over 200 ms | Maximum cube, ms |
|---|---:|---:|---:|---:|
| 4L production | 43.64 | 154.74 | 0/20 | 24.88 |
| 5L-Wide, first | 97.03 | 358.79 | 3/20 | 56.02 |
| 6L, first | 101.13 | 375.68 | 4/20 | 58.72 |
| 6L, second | 103.16 | 385.06 | 4/20 | 59.03 |
| 5L-Wide, second | 102.65 | 382.01 | 4/20 | 58.50 |

Both wider models passed the cube budget of 80 ms. Both exceeded the 200 ms move limit on pool indices 0, 12 and 17 in both passes. Index 11 also exceeded the limit in three of the four passes. This issue is present in the parent and cannot be attributed solely to the extra layer. A single historical latency number does not establish compliance with the maximum-time requirement.

### 5L-Wide latency follow-up

The [follow-up benchmark](README.md#checking-5l-wide-latency-and-move-parity) used the same frozen 5L-Wide weights, score, search filters, ten threads and 20 cold-cache positions. The baseline was `8ef7b45`. The table shows the maximum per position across two baseline runs and three optimized runs on the M4 Pro. We sampled CPU use during each run and repeated runs that overlapped heavy background work.

| Pool index | Dice | Boards in 2-ply pass | Distinct boards | Original max (ms) | Optimized max (ms) | Winning move index |
|---:|:---:|---:|---:|---:|---:|---:|
| 0 | 5–4 | 422,314 | 348,802 | 330.60 | 175.68 | 21 |
| 11 | 6–1 | 220,058 | 190,819 | 184.56 | 100.01 | 6 |
| 12 | 4–1 | 256,653 | 146,780 | 200.86 | 86.50 | 20 |
| 17 | 2–4 | 268,914 | 178,703 | 225.32 | 101.51 | 2 |

Separate instrumentation counted boards before bearoff routing. macOS CPU sampling put the sparse hidden-layer multiply loop first. The optimized path computes 32 boards at once with Apple Silicon SME, keeping the input order for each neuron. Large 2-ply searches reuse identical boards’ network probabilities in a temporary 14 MiB table when caching is enabled. Match scores and cube decisions are still computed for each context. Macs without SME use the existing NEON kernel.

All 1,362 ranked moves in the first 100 positions retained their legal-play index, depth and exact match-winning chance. An earlier kernel layout recorded a 220.30 ms outlier on position 0. The final layout averaged 46.43 ms per move across the 60 measurements above, with a 175.68 ms maximum and a 28.57 ms maximum cube time.

Three additional runs of the 5L-Wide regression test peaked at 174.63, 175.73 and 175.89 ms for moves. The slowest cube decision took 29.06 ms. The production 4L test peaked at 151.40 ms for moves. These measurements cover an idle Mac and this fixed pool. We did not retest the 6L candidate.

## Next experiment

For training, use fresh self-play to mine difficult contact positions and reserve a separate rollout set that includes snake-like positions. A larger run needs evidence that the short training schedule can distinguish promising candidates. The current 80-step screens leave that question open.
