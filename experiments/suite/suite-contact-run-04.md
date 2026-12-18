# Contact 04 paired review

**December 17, 2026. Both pre-training checks passed.** On fresh training decisions, Guarded predicted the second set of continuations more accurately than either control. The difference from Softened shows that negative first-block results added information beyond reducing the teacher's confidence. The [three matched fits](suite-contact-fit-04.md) completed on December 18. [None passed the development games](suite-contact-games-04.md). Keep the original Prob5 model, Stage 11R default and current routing.

## Reservations

PureTD ran the [protocol](suite-contact-04.json) from [PR #93](https://github.com/HendrikReh/puretd/pull/93) under `codex/suite-contact-04`. The base revision was `a9115ba09af6918447adff1185d37acc416e4394`. The per-phase plans also pin the local driver files by SHA-256. The [aggregate receipts](suite-contact-results-04.json) record the plan and report digests, counts, timing and decision for each reservation.

| Run | Seconds | Limit in minutes | Decision |
| --- | ---: | ---: | --- |
| `suite-contact-splits-04` | 2,547.18 | 180 | Continue to labels |
| `suite-contact-labels-04` | 3,216.19 | 180 | Continue to review |
| `suite-contact-review-04` | 3,839.56 | 120 | Eligible for matched fits |

All three reservations closed after their workers exited. The phases used 2 h 40 min 3 s in total. No fit, candidate game or sealed evaluation ran.

## Whole-game splits

The [split builder](../../tools/suite02_split.py) generated 12,288 games with seed 13400000000 plus game index and checked 694,038 turns. Games were cubeless with no bearoff lookup. The parent played both sides of the development games. The split manifest SHA-256 is `df917e34e62d644cebea587baa6a615e9eb4b09dc827282fe1bc0552554e78c3`.

| Partition | Generator | Games | Eligible choices | Retained choices | Retained legal plays |
| --- | --- | ---: | ---: | ---: | ---: |
| Sealed test | Stage 11R | 3,072 | 58,571 | 58,571 | 1,242,803 |
| Validation | 5L-Wide Prob5 | 1,024 | 19,146 | 8,192 | 170,378 |
| Training | 5L-Wide Prob5 | 8,192 | 152,728 | 65,536 | 1,395,826 |

The [history check](../../tools/suite02_history.py) flagged 1,785,432 of 10,358,717 distinct board identities. It included the inherited catalogue and all six additional Contact 02 and 03 archives. It protected raw roots and all legal successors in both orientations, including discarded decisions. Older games without archived boards still limit historical coverage. The independent reconstruction found **zero protected or cross-partition overlaps** in the retained sets.

The [last-checker check](suite-contact-run-02.md#last-checker-discrepancy) removed two redundant direct bearoffs from the lab's legal lists among 4,552 last-checker turns in parent games. Python and native C required the two-die hit. The 1,185 Stage 11R last-checker turns needed no adjustment. Legal moves and routes agreed after this audit. No engine changed.

## Labels and paired continuations

Six workers graded all 1,566,204 training and validation plays with GNUbg native 2-ply, including agreements. The [label driver](../../tools/suite02_labels.py) checked mover equities, next-roller probabilities, raw parent picks, coverage and file hashes. All plays received neural grades. The training shortlist contains 253,231 plays, retaining the parent even when it fell outside the teacher's top four.

The [review driver](../../tools/suite04_review.py) froze every training decision where the teacher preferred its move by at least 5 mEq over the parent. All 5,929 eligible decisions from 3,983 games fit under the 6,144 ceiling. Slot 16 supplied 11 training rows, none eligible, and no validation rows. The review therefore covers slots 1–15. No quota or replacement was used.

Nine workers played 64 common-dice pairs per decision, totaling **379,456 pairs and 758,912 continuations**. The parent played both sides at native 0-ply (NeonGammon 1-ply) without cube, search or table. Play began with the opponent and ended at convergence or terminal. The pinned 4L reference corrected mover-signed luck on every remaining roll, including passes.

## Pre-training checks

Let g be the teacher's margin in mover mEq, A the mean adjusted teacher-minus-parent gain on trials 0–31 and B the same quantity on trials 32–63. Only A can change a training target. The [three target rules](../../tools/suite04_targets.py) predict the teacher's share of the pair as `sigmoid(margin / 20)`. Score that share by binary cross-entropy against `sigmoid(B / 20)`. Lower loss is better.

| Target or paired difference | Margin in mEq | Mean loss in nats | 95% interval |
| --- | --- | ---: | ---: |
| Broad | g | 0.734529 | 0.726998 to 0.742061 |
| Softened | g / 2 | 0.685147 | 0.681339 to 0.688955 |
| Guarded | (g + min(0, A)) / 2 | 0.665512 | 0.662140 to 0.668885 |
| Guarded minus Softened | | −0.019634 | −0.022666 to −0.016603 |
| Guarded minus Broad | | −0.069017 | −0.075279 to −0.062755 |

Each estimate averages 5,929 decisions. Intervals use ±1.96 standard errors clustered over all 8,192 training games, including games without a reviewed decision. Both paired upper limits are strictly negative as [required before fitting](suite-contact-04.md#fresh-data-and-first-stopping-rule). A favored the parent on 2,440 decisions. Guarded reversed the teacher's preference on 1,113 of them.

The [independent audit](../../tools/suite04_audit.py) reconstructed the sample from full legal lists, checked both blocks and reproduced the loss estimates and intervals within 1e-12. These comparisons concern training targets. Whole-game gains require the [separate development and qualification tests](suite-contact-04.md#decide-by-playing-strength).

## Frozen inputs and exclusions

The read-only files in `logs/suite-contact-review-04/training/` are `manifest.json` (SHA-256 `f5c0dcde48a1ef91f86af5f96bbf5c09e69e0f1edeb312ed83b055b7f7ec7bca`) and `targets.npz` (SHA-256 `a477fe0bba0e81bc26eee778db33676311166f716c518b30b4f9fb8e65b31fe4`). The manifest binds the training labels, sample, block A and fixed shuffle. Keep block B outside the optimizer. The audit rebuilt all 65,536 rows, identities, parent indices, move masks and three target distributions. Only the teacher and parent shares can change, their combined probability stays fixed, padding is zero and every row has unit ranking weight. Use the original five probability labels.

Reserve every raw identity in `logs/suite-contact-splits-04/queries.bin` and all 23,264,227 board-roll records in `logs/suite-contact-review-04/roots.bin` against later studies. Expand each roll through every legal successor and protect both orientations. During simulated continuations, 475,191 race and 43,597 contact visits matched the combined identity index of raw validation and test games. These were incidental repeats after the selected moves. No held-out grades entered the review. Keep all 58,571 test choices sealed.

## Reproduction

The [driver](../../tools/suite04.py) uses the originating PureTD worktree on the shared M4 Pro, the local archives and the pinned Python 3.14 environment with NumPy. Set `SUITE_PURETD` to that worktree and `SUITE_DOJO` to the clean pinned helper for archive verification. The `verify` command checks settings and historical inputs. The single-use phases `splits`, `labels` and `review` each require a free Mac and reserve it through the [suite queue](README.md#reserve-the-mac). Preserve the private plans, receipts, hashes and data under `logs/<run-id>/`.

For the completed run, use the read-only audit from the originating worktree. It checks receipts, development files, paired losses and frozen targets without reopening the sealed checker file or replaying any games.

```sh
export SUITE_PURETD="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"${VIRTUAL_ENV:?Activate the experiment environment}/bin/python" -B tools/suite04.py audit | diff -u experiments/suite/suite-contact-results-04.json -
```
