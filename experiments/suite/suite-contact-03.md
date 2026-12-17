# Contact 03 · Can confirmed moves improve whole-game strength?

**Contact 03 stopped in development on December 17, 2026.** The [review](suite-contact-run-03.md) confirmed 1,141 changes from 5,931 decisions. Both [fourth-epoch candidates](suite-contact-fit-03.md) fell short in the [paired games](suite-contact-games-03.md). The independent games and checker bank remain sealed. The original proposal follows.

PureTD will compare uniform contact training with assigning 15% of the ranking weight to moves confirmed by paired parent play. [Contact 02 stopped before fitting](suite-contact-run-02.md#development-results). Its 797 confirmations could support only 11.67% at the 9.6 limit. Keep the 15% objective and the limit. Increase the number of fresh training choices reviewed.

**Decision.** Review every eligible training choice up to **6,144**, with **64 paired trials per choice**. Plan for at least 5,760 choices. Only the actual number confirmed decides whether the weighting is feasible. **Stop before both fits below 1,024 confirmations.** Keep the original Prob5 model, Stage 11R default and current routing throughout.

The [proposed settings](suite-contact-03.json) start from [PureTD PR #87](https://github.com/HendrikReh/puretd/pull/87). The [Contact 02 protocol](suite-contact-02.md) supplies the matched training and evaluation design. Its run is closed. No old training rows, scores or games enter the new comparison.

## How many choices to review

There are 65,536 equal ranking units in each arm. The confirmed subset must receive 9,830.4 units. At most 9.6 units can go to one choice, so the minimum is exactly 1,024. The [previous review](suite-contact-results-02.json) confirmed 797 of 4,096 choices from 3,051 source games, or 19.46% with a game-clustered standard error of 0.62 percentage points. At that rate **5,263** reviews just reach the goal in expectation.

We reapplied the same confirmation test to the first 32, 48, 56 and 64 scores of each original training comparison. Each row uses the same 4,096 moves. The shorter runs are nested estimates, with no additional play. The last column requires the lower end of an approximate 95% prediction interval for a fresh review to reach 1,024.

| Pairs per choice | Confirmed | Rate | Reviews for mean of 1,024 | Reviews with margin |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 546 | 13.33% | 7,682 | 8,486 |
| 48 | 687 | 16.77% | 6,106 | 6,678 |
| 56 | 756 | 18.46% | 5,549 | 6,053 |
| 64 | 797 | 19.46% | 5,263 | 5,730 |

**Supply matters.** Only 5,979 of the 65,536 training choices qualified for review. At the same eligibility rate, the approximate 95% prediction for a new bank is 5,766–6,192 eligible choices. Of the four options, only 64 pairs reaches the target with margin at the previous supply. We round 5,730 up to the next block of 64. The ceiling of 6,144 allows some extra coverage when available and limits the increase in review work to 50%. The 5,760 target is for budgeting. A smaller pool can still pass by producing 1,024 confirmations.

| Review scenario | Choices | Paired trials | Individual continuations | Expected confirmations (95% prediction) | Review time |
| --- | ---: | ---: | ---: | ---: | ---: |
| Planning target | 5,760 | 368,640 | 737,280 | 1,121 (1,030–1,212) | 62 min |
| Previous supply | 5,979 | 382,656 | 765,312 | 1,163 (1,069–1,257) | 64 min |
| Hard ceiling | 6,144 | 393,216 | 786,432 | 1,196 (1,100–1,291) | 66 min |

Times scale the measured 2,641 seconds for 262,144 pairs on the shared M4 Pro with nine workers. They cover review only. At the ceiling, 4,096 choices with 96 pairs each would cost the same. That design needs a 25% confirmation rate. Contact 02 has only 64 pairs per choice, so it cannot establish that yield at 96. More trials could change the classification in either direction.

**Sensitivity.** At the previous supply the break-even rate is 17.13%. If the rate drops to 17%, expect only 1,016 confirmations. Extra exclusions can shift both the pool size and the mix of moves. The ranges describe each scenario separately and assume similar games, eligibility, and variation within games. They do not guarantee a joint success rate or predict playing strength. Never relax the test or extend a completed sample.

### Reproduce the estimate

The [calculator](../../tools/suite_contact_budget.py) uses [aggregate game totals](suite-contact-sizing-03.json). For each of the 8,192 training games, including those with zero choices, count opportunities `x` and successes `y`. For supply these are training and eligible counts. For confirmation these are reviewed and confirmed counts. With `G` games, `X = sum(x)`, and `p = sum(y) / X`, estimate the rate variance as `V = G / (G − 1) × sum((y − p × x)²) / X²`. For a new independent sample of size `m`, use `m × p ± 1.96 × sqrt(V × m × (X + m))`. The two variance terms allow for uncertainty in the pilot rate and fresh sampling at the same per-choice variance. The minimum with margin is the first integer that clears the lower bound.

Run the first command from the PureTD root using only the repository. The second requires the original training labels and review scores, checked against their pinned hashes. Neither command opens a validation or test file.

```sh
python3 -B tools/suite_contact_budget.py | diff -u experiments/suite/suite-contact-sizing-03.json -
python3 -B tools/suite_contact_budget.py --rebuild | diff -u experiments/suite/suite-contact-sizing-03.json -
```

## Execution plan

### Before launch

Keep the Contact 02 drivers bound to their receipts. Implement and test a separate Contact 03 entry point before launch. Verify the [pinned inputs](suite-contact-evaluation-01.json), settings hash, assets, revisions and seeds on the actual checkout. Check XG, the dashboard and the [shared queue](README.md#reserve-the-mac). Record one immutable plan per phase under owner `codex/suite-contact-03`. Use `suite-contact-{phase}-03` for splits, labels, review and fit, then separate IDs for each game stage, arm and checker referee. Run one reserved job at a time. Close each after workers exit, with hashes, outcomes and a decision even on interruption.

**Rebuild exclusions before labels.** Repeat the [whole-game split audit](suite-contact-run-02.md#whole-game-split-audit) against the full [protected catalogue](README.md#data-catalogue), including all Contact 01 histories. Add the 10,372,948 raw Contact 02 identities in `logs/suite-contact-splits-02-retry2/queries.bin`. Expand all 15,949,937 board-roll records in `logs/suite-contact-review-02/roots.bin` to every legal successor. Verify both hashes and record sizes in the proposed settings. Protect roots and successors in both orientations, all 21 rolls for pre-roll positions, and discarded turns of higher-priority games. An old intersection cannot protect new queries. Preserve the [last-checker checks](suite-contact-run-02.md#last-checker-discrepancy) and historical coverage caveats. Use identity files for exclusions and keep the Contact 02 test sealed.

**Generate fresh whole games.** Use the [same dice and partition rules](suite-contact-02.md#build-the-exclusion-index-first) with seed 13300000000 plus the game index. In priority order reserve 3,072 Stage 11R test games, 1,024 parent validation games and 8,192 parent training games. Retain all eligible test decisions (minimum 32,768), 8,192 validation decisions and 65,536 training decisions. Replace the old hash prefix with `suite-contact-03/` for partition sampling, review selection, trial seeds and referee sampling. Require an independently verified manifest with matching routes, full legal sets and zero retained protected or cross-partition overlaps. Only the split and exclusion tools can access ungraded test trajectories before qualification.

### Development

**Grade and review.** Grade all training and validation alternatives with the [same frozen GNUbg teacher](suite-contact-01.json) at native 2-ply. Verify mover equities, next-roller probabilities and raw parent choices. Sample only training slots 1–16 where the teacher winner leads the parent move by at least 5 mEq. With `E` eligible, freeze the first `min(E, 6144)` in ascending SHA-256 order of ASCII `suite-contact-03/review/{game}/{turn}`. No quotas, replacement, early success decisions or extra draws. If fewer than 1,024 are eligible the gate is impossible. Stop before continuations in that case.

**Confirm changes.** Apply the [paired continuation rule](suite-contact-02.md#confirm-changes-on-training-games) for trials 0–63 with the new prefix. Use the same dice for both alternatives, raw original 5L-Wide Prob5 at native 0-ply on both sides, cubeless without bearoff lookup, and mover-signed 4L luck correction through convergence or terminal. Require the mean gain to be **at least 5 mEq and strictly greater than twice its paired sample standard error**. Verify the full sample, rerun the arithmetic independently, report counts by slot, and save private rollout identities for future exclusions. Log incidental recurrences separately.

**Apply the weight limit before fitting.** For `C` confirmed choices verify `1024 ≤ C ≤ min(E, 6144)`. Broad uses weight 1. Targeted uses `9830.4 / C` for confirmed and `55705.6 / (65536 − C)` elsewhere. Check every weight against 9.6, both sums against 65,536 and report effective sample size. At 1,163 confirmations the confirmed weight is 8.45. No clipping, extra sampling or per-batch normalization. Failure closes both arms and leaves the checker test sealed.

**Match compute and freeze.** Use the [fixed recipe](suite-contact-02.md#fixed-compute-and-selection), identical features, shortlists and loss terms except the ranking weights. Verify PCG64 seed 1336709 and the permutation digest in the proposal. Each arm gets four epochs, 1,024 updates and 262,144 decision visits. Use epoch four for both. Reproduce native validation picks and freeze both exports, settings, referees, policies and seed schedules before games. Validation PR cannot select an epoch or promote an arm.

### Evaluation

**Decide with independent play.** Follow the [paired game and checker gates](suite-contact-02.md#decide-with-games). Start with 5,000 common swapped-seat pairs per arm against the parent at raw 0-ply using seed 13387903. Require complete, healthy games, absolute luck z below 3, at least +1.5 adjusted mEq/game and a positive upper 95% bound for a passer. If neither passes, stop. Otherwise freeze a second receipt, then run both unchanged arms on 5,000 fresh Tier 1 pairs each with seed 13387904. Report raw and adjusted mEq/game and 95% intervals over pair IDs for each stage separately. Claim an advantage for targeting only if targeted passes both screens and the fresh paired targeted-minus-broad lower 95% bound is positive.

**Check the independent referees.** After a development pass and the second freeze, use GNUbg native 2-ply on the complete sealed checker bank and TachiAI at BGBlitz 2-ply on 8,192 hash-selected rows. Include agreements, report each referee separately and GNUbg on matched rows, and resample whole games 10,000 times with PCG64 seed 1339101. Investigate independent regressions before escalation. A passing result permits a separate [Tier 2 review](../../docs/evaluation-and-gates.md#3-three-tier-promotion-gate-protocol). No automatic model or app changes.

### Limits

Allow 180 minutes each for splits and labels, at most 2,000,000 development plays, 120 minutes for review, 30 minutes per fit or game screen per arm, and 180 minutes per final referee. At most six single-threaded label workers or nine single-threaded game workers. Fit serially with one host thread. Stop on incomplete evidence, failed integrity checks, nonfinite results, worker failure or any work or time overrun. Keep all private artifacts outside Git.
