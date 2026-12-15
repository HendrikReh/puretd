# Training for large pip deficits before bearing off

**Keep the parent model and do not scale this recipe.** In this follow-up to the [pip-gap study](PIP_GAP.md) at `2fcc404`, both 5L-Wide Prob5 experts missed the screening threshold of +1.5 mEq per game with a positive lower 95% bound. We also required better targeted 2-ply decisions, no general regression and moves below 200 ms. Production weights and search defaults remain unchanged.

## A. Did screening discard the best move?

The [previous study](PIP_GAP.md) had 21 commonly graded decisions with the player on roll at least 200 pips behind and all 30 checkers still in play. These are exploratory cases. We reproduced the parent's 2-ply loss on all 21 and traced 1,338 legal moves. The reference winner means the best move with a completed rollout grade.

- On six boards the parent matched the winner's grade. On 14 of the 15 misses, the winner ranked below the top two at cubeful 0-ply.
- On eight misses the regular search screened out the winner. On the other seven it evaluated the winner at 2-ply but preferred a different move.
- With all legal first moves expanded, the same evaluator and the usual reply filter, 18 decisions had grades for both picks. One got better, one worse and 16 had unchanged loss. PR went from 56.032 to 49.975 on this subset. Three new picks lacked rollout grades. The gain is too concentrated to justify changing the default filter.

## B. A balanced rollout bank

The previous bank contained only nine training roots trailing by 170–199 pips before either side bore off and none trailing by 200 or more. We constructed positions with one runner behind a blockade and fourteen opposing checkers concentrated in the home board. The generator samples synthetic starts independently of the references. The frequency and reachability of these positions in ordinary self-play are unknown.

Of 248 generated starts, 160 qualified, 80 per band. The median deficit was 199.5 pips. The bank includes the root, the parent's best cubeless 0-ply successor and a legal alternative sampled from ranks 3–8 or 9–24 when available. It uses no close-score cutoff. We used 324 stratified trials per row, truncated at 32 plies with variance reduction on the first eight. The 155,520 trials took about 24 minutes on the M4 Pro.

The previous study's unscored A set of 700 boards was reserved for D. We checked the original hashes and excluded the prior 105,320 encoded states from both TD and targeted samples, including legal checker successors and both perspectives. All 160 triples survived. No previously scored D board enters the new D set.

## C. What the networks learned

Each seed starts from the frozen parent. We sampled 64 distinct triples per band and shared the same inputs and minibatch order within each pair. The control used the parent's postprocessed probabilities and the expert used rollout targets on those inputs. Each arm saw 59,392 TD rows plus 16 copies of the 384 selected inputs. The 256 MLX Adam updates used batches of 256, learning rate 4e-6, binary cross entropy and clipping at 1.0. All four exports matched their checkpoints across 1,334,021 float32 parameters each.

| Seed | 1-ply TD games | Rows collected | Excluded | Rollout prefers alternative | Expert prefers alternative |
|---|---:|---:|---:|---:|---:|
| 840101 | 1,500 | 85,920 | 2 | 29 / 128 | 0 / 128 |
| 840102 | 1,500 | 84,568 | 4 | 26 / 128 | 0 / 128 |

The following post-hoc check uses the training rows. Values are mean absolute errors in mEq against the cubeless rollout estimates. Pair gaps compare two successors from the opponent's perspective, so the lower successor equity is the better play. A strict preference counts even if the estimated difference is small.

| Seed | Value error, parent → expert | Pair gap error, parent → expert |
|---|---:|---:|
| 840101 | 326.3 → 97.9 | 136.2 → 118.6 |
| 840102 | 323.6 → 94.8 | 125.9 → 109.9 |

The absolute values moved toward the targets. Neither expert reversed any sampled pair at cubeless 0-ply. These observations concern the fitted pairs only. The independent test uses cubeful Prob5Jan search.

## D. Generalization and speed on 15 December 2026

Each matchup used its own 5,000 dice pairs at cubeless 0-ply with a fixed 4L luck reference, for 60,000 games total. Positive adjusted mEq per game favors the first model. The 95% intervals cover game variation for fixed networks. The training seeds share the bank. All absolute luck-centering z-scores were below 1 and no games exceeded the cap.

| Matchup | Seed 840101 | Seed 840102 |
|---|---:|---:|
| Expert vs parent | −2.058 [−3.331, −0.784] | −1.005 [−2.322, +0.312] |
| Control vs parent | +0.026 [−0.457, +0.509] | +0.084 [−0.386, +0.555] |
| Expert vs control | −1.193 [−2.462, +0.075] | −2.088 [−3.342, −0.834] |

On the independent reserve, 631 checker and 63 cube positions qualified. For each depth we used only choices with completed rollout grades for every model. PR is 500 times mean rollout equity loss per decision, so lower is better. The 0-ply column covers 587 checker decisions. The remaining columns use 2-ply.

| Model | Checker 0-ply | Checker 2-ply | Trailing 170–199 | Trailing ≥ 200 | Both bands | Snake | Offer | Take |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Parent | 6.0498 | 4.6039 | 8.8023 | 60.4545 | 38.5023 | 17.9468 | 1.0587 | 1.4330 |
| Control 840101 | 6.0419 | 4.6319 | 8.8023 | 60.4545 | 38.5023 | 18.0960 | 1.0587 | 1.4330 |
| Expert 840101 | 6.0867 | 4.5895 | 10.8010 | 59.1882 | 38.6236 | 18.9410 | 1.4001 | 5.6542 |
| Control 840102 | 6.0364 | 4.6067 | 8.8023 | 60.4545 | 38.5023 | 18.0081 | 1.0587 | 1.4330 |
| Expert 840102 | 6.0640 | 4.5829 | 10.8010 | 59.1882 | 38.6236 | 18.9410 | 1.1545 | 5.6542 |

- **Targeted decisions.** Common 2-ply grades covered 17 of 32 boards in the lower band and 23 of 36 in the higher band. Each expert had lower loss than the parent on one higher-band board, higher loss on two lower-band boards and unchanged loss on 37. The combined PR gain was −0.1213 [−2.0737, +1.9470] for both. The 28 uncovered boards limit the conclusion.
- **General decisions.** Over 593 of 631 checker boards, 2-ply PR gains were +0.0144 [−0.4395, +0.6394] and +0.0210 [−0.4328, +0.6444]. Each expert improved 13 grades and worsened 17. The Snake subset covers 120 of 151 boards. Intervals use 4,000 paired bootstrap resamples of whole boards.
- **Cube decisions.** Each expert had higher PR than the parent on the 63 offers and 28 responses. The small response sample warrants caution.

The [pairwise ranking pilot](RANKING.md) tests whether adding an explicit ranking objective changes the ordering of alternatives. It treats this reserve as exploratory and collects fresh synthetic pairs for evaluation.

### Timing on the M4 Pro

The standard 20 match positions passed on every idle measurement. With six models, ten threads and two passes in opposite order, the slowest of 240 cold-cache moves took 176.15 ms and the slowest cube decision took 29.73 ms. Each model repeated its picks across passes. The budgets were 200 ms and 80 ms respectively.

The 21 difficult money positions from A exceeded the move budget even with the regular root filter and tracing disabled. These measurements use a different harness and workload from the match test. They show a pre-existing latency problem on this sample. A single pass per model cannot establish how much the new weights affect runtime.

| Model | Median 2-ply move | 95th percentile | Maximum |
|---|---:|---:|---:|
| Parent | 204 ms | 377 ms | 403 ms |
| Expert 840101 | 278 ms | 424 ms | 425 ms |
| Expert 840102 | 263 ms | 410 ms | 422 ms |

We sampled competing CPU load before and during each run. One match attempt and three diagnostic attempts overlapped other workloads and were logged separately and repeated. All idle measurements, including those over budget, are reported.

## Reproduction

Follow the [Apple Silicon build instructions](CONTACT.md#reproduce-the-run). Use the prior pip-gap run directory with its original split, exclusion file, references and five decision files. Use a fresh output directory. Phase B can resume a compatible interrupted label bank with the same command.

```bash
set -e
out=runs/pre
for phase in a b c d
do
    caffeinate -i bash experiments/grandmaster/contact.sh --pre-bearoff "$phase" "$out" runs/pip-gap
done
.venv/bin/python tools/grandmaster_contact.py describe "$out"
.venv/bin/python tools/grandmaster_pre_bearoff.py pairs "$out"
```

For the separate idle timing checks, repeat the [match timing protocol](CONTACT.md#protocol) with seeds 840101 and 840102. For the 21-board diagnostic use the same release build, the parent and both expert exports. Run this command for each model, without tracing.

```bash
rust/target/release/examples/bench_phase6_3ply --reference-dir "$out/a/refs" \
    --model "$model" --mode prob5jan --n-checker 120 --n-cube 0 --stride 1 \
    --threads 10 --skip-3ply
```

All raw traces, labels, checkpoints, games and timing logs stay under the ignored run directory.
