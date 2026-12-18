# Contact 04 · Development games

**December 18, 2026. Stop all three candidates.** None of the [fourth-epoch candidates](suite-contact-fit-04.md) reached the [development threshold](suite-contact-04.md#decide-by-playing-strength) of +1.5 luck-adjusted mEq/game against the original 5L-Wide Prob5 parent. All three upper 95% limits were below +1.0. No second qualification receipt was issued. Tier 1 seed 13487904 and all 58,571 checker test decisions remain sealed. Keep the parent, Stage 11R default and current routing.

## Results

Broad, Softened and Guarded each played the same parent on the same 5,000 dice streams, once in each seat. All 30,000 games completed. Play used cubeless money scoring and raw NEON at native 0-ply (NeonGammon 1-ply) throughout, without search, bearoff lookup or a specialist. Positive mEq/game favors the first named model. Comparisons between candidates subtract their results against the common parent on each pair ID.

| Comparison | Raw mEq/game [95% CI] | Adjusted mEq/game [95% CI] | Luck z |
| --- | ---: | ---: | ---: |
| Broad minus parent | −2.10 [−12.61, +8.41] | +0.150 [−0.693, +0.993] | −0.421 |
| Softened minus parent | −1.50 [−11.90, +8.90] | +0.106 [−0.728, +0.940] | −0.304 |
| Guarded minus parent | +0.90 [−9.38, +11.18] | +0.156 [−0.662, +0.975] | +0.142 |
| Guarded minus Softened | +2.40 [−1.65, +6.45] | +0.050 [−0.246, +0.346] | — |
| Guarded minus Broad | +3.00 [−1.43, +7.43] | +0.006 [−0.339, +0.351] | — |
| Softened minus Broad | +0.60 [−1.91, +3.11] | −0.044 [−0.247, +0.159] | — |

The primary comparison, **Guarded minus Softened**, was +0.050 adjusted mEq/game [−0.246, +0.346]. The negative continuation signal improved [conditional target prediction](suite-contact-run-04.md#pre-training-checks) before training. That result did not establish a playing-strength gain. All six adjusted intervals include zero. The data still allow small benefits or losses, and the estimates cover one training seed and one opponent.

## Scoring and verification

The [runner](../../experiments/head_to_head/variance.py) used seed 13487903, namespace `puretd-cubeless-vr-v1` and pair IDs 0–4,999. It subtracted the frozen 4L reference's luck estimate from each candidate's signed payoff with coefficient 1. The correction covered all 557,155 Broad, 556,912 Softened and 557,124 Guarded post-opening turns. All three absolute luck z values were below 3. Every game reached a single, gammon or backgammon outcome with the cube at 1. No games were discarded.

For each pair we averaged its two seats before calculating the mean and ±1.96 sample standard errors over 5,000 pair means. For each contrast we computed the difference within each pair before estimating its uncertainty. The [read-only audit](../../tools/suite_audit_games_04.py) verified the frozen models, run receipts, settings, complete pair order and score archives. It independently reconstructed raw and adjusted scores, luck z values, contrasts and intervals with Python's standard-library statistics. They agreed with the runner within 1e-10.

## Reservations and exclusions

The [comparison driver](../../tools/suite04_play.py) ran at [PR #95's merge](https://github.com/HendrikReh/puretd/commit/b5712b0dc7e44b5afb9142f131a7ff5294eb67d6) under `codex/suite-contact-04`. Each reservation used nine single-threaded workers with a 30-minute cap. The first two decisions allowed the schedule to finish. Only the final decision applied the qualification rule.

| Reservation | Seconds | Decision | Report SHA-256 |
| --- | ---: | --- | --- |
| `suite-contact-development-broad-04` | 103.86 | continue | `84de7678758e358c93f716535f2948a58c7137e3b28dde1a0c31f26e3756cdb4` |
| `suite-contact-development-softened-04` | 94.31 | continue | `50c9301514c0251d17cbfda2102edc6f19ee9b798cf635ba3cf9e22f626f81ee` |
| `suite-contact-development-guarded-04` | 95.63 | stop | `597f53874710aa4f91697743f03131954549956fb7faf060c738e3aa38c49501` |

The [aggregate receipt](suite-contact-games-04.json) records the model freeze, dice schedule, run plans, reports and pair archive digests. Preserve the private `logs/<run ID>/pairs.npz` and `pairs.json` files with the frozen models. Exclude these streams from future evaluations. Before building another training bank, replay both seats of every arm to protect the visited boards and all legal successors in both orientations. Reserve the raw trajectories for audit and exclusions only.

## Verify the archived results

From the originating PureTD worktree with its private logs, activate the original Python 3.14 environment. This check reads the receipts and game archives without opening the sealed checker bank, reserving the Mac or replaying games.

```sh
export SUITE_PURETD="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"${VIRTUAL_ENV:?Activate the experiment environment}/bin/python" -B tools/suite_audit_games_04.py development | diff -u experiments/suite/suite-contact-games-04.json -
```
