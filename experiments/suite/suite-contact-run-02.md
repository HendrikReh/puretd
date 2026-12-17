# Contact 02 experiment log

PureTD owns this run under `codex/suite-contact-02`. Follow the [fixed proposal](suite-contact-02.md) and its [settings](suite-contact-02.json), SHA-256 `10621dbcf852533c1adb49409872ad9284ab5d1ec2b55ddcfa195be320cc7e0c`. Keep Stage 11R as default and the original 5L-Wide Prob5 parent. No result from this pilot changes an app profile.

**Stopped before fitting on December 17, 2026.** The [paired review](#development-results) confirmed 797 of 4,096 changes, 227 short of the required 1,024. Neither arm trained. No development or independent strength games ran, and all 60,436 checker test decisions remain sealed. The effect of targeted weighting on playing strength remains unknown.

## Whole-game split audit

On December 17, 2026 the [split builder](../../tools/suite02_split.py) verified 695,040 turns across 12,288 games. [The receipt](suite-contact-splits-02.json) records the manifest, original game file, sources, terminal checks, counts and exclusions. These are census counts. No test grades or performance estimates entered the split.

| Partition | Generator | Games | Eligible | Retained | Legal alternatives |
| --- | --- | ---: | ---: | ---: | ---: |
| Sealed checker test | Stage 11R | 3,072 | 60,436 | 60,436 | 1,289,926 |
| Validation | Parent | 1,024 | 20,093 | 8,192 | 172,955 |
| Training | Parent | 8,192 | 158,382 | 65,536 | 1,392,788 |

The [two generators](../../tools/suite02_games.py) use identical per-game dice conventions and separate seeds. The parent plays via native NEON. Hash selection was applied only to the two development partitions. An independent pass rebuilt the earlier partitions' full identity sets, then reproduced the retained rows and ordering. The audit found **zero protected or cross-partition overlaps**.

The [exclusion builder](../../tools/suite02_history.py) intersected 10,372,948 new identities with the full history, covering both orientations, all legal alternatives and all 21 rolls for pre-roll positions. It found 1,689,840 protected identities. It checked the inherited archive, replayed the 500,000-game screen, expanded 14,607,880 distinct pre-roll boards, included all 6,556,674 Contact 01 raw identities and expanded 363,852 direct and 1,592,673 continuation board-roll records. The old intersection alone cannot protect a new bank. Legacy games without retained positions remain unauditable.

### Last-checker discrepancy

The first audit stopped because PureTD and the pinned NeonGammon legal generator gave different move counts on one training turn. With a single checker on point 2, a blot on point 1 and a 3–1 roll, playing both dice requires 2/1* followed by 1/off. Directly bearing off with the three uses only one die and misses the hit. The [NeonDojo rules regression](https://github.com/HendrikReh/neondojo/blob/04169f978a5d8328ccda9276b9f7044ff637ef44/crates/neondojo-rules/src/backgammon/rules.rs#L424) covers this rule.

A first retry stopped when the same extra endpoint appeared in the Stage 11R source. Its generator and the lab share move-generation code. The final audit checked every last-checker turn with the independent Python implementation and required the native C generator to confirm each compulsory hit. It removed a redundant one-die endpoint from three lab comparisons among 4,831 last-checker turns, including two corresponding Stage 11R endings. All three are forced. No seed, subsequent turn or game result changed. The raw input digest stayed fixed. The correction is confined to this audit. Other consumers of the pinned move generator can still encounter this discrepancy.

| Reservation | Decision | Report SHA-256 |
| --- | --- | --- |
| `suite-contact-splits-02` | Stop on a legal-list mismatch | `1ca96623b656dcbf7f5f10c214c2081be620681dfaba4cc3d750090843b7c2bf` |
| `suite-contact-legality-02` | Stop after counting discrepancies | `45839e7c127577491ab69e5baa258c9001c241f8103e41c1f5ff0c0eb89e5825` |
| `suite-contact-splits-02-retry1` | Stop on the shared generator result | `7c1902ee52c6312a7519618d63734345f3b0dcf429857f69c6cb827516644c1d` |
| `suite-contact-splits-02-retry2` | Continue to development labels | `0489eb7231a541090b0f44984b14a808783130b06acfc47d4adecd729b3dace5` |

## Development results

GNUbg at native 2-ply graded all 1,565,743 legal alternatives across 65,536 training and 8,192 validation decisions. The driver checked the probabilities, mover equities, parent choices, row identities, counts and file digests. The common training shortlist contained 252,849 plays. The [aggregate receipts](suite-contact-results-02.json) retain the plan and output digests and the per-slot counts.

On 5,979 training decisions the teacher preferred a move by at least 5 mEq over the raw parent choice. The fixed hash order selected 4,096 comparisons across all 16 ordinary contact slots. Each received 64 independent paired trials using common dice, with the original 5L-Wide parent playing both sides at native 0-ply (NeonGammon 1-ply). Play was cubeless without bearoff lookup. We subtracted mover-signed 4L luck on every remaining roll until the game ended or the two paths met. This used the full budget of 262,144 pairs, counting both sides of each pair as 524,288 continuations in total.

| Teacher gain over the parent move | Decisions |
| --- | ---: |
| Mean below 5 mEq | 2,234 |
| Mean at least 5 mEq but no greater than twice its standard error | 1,065 |
| Passed both requirements | 797 |
| Total reviewed | 4,096 |

The median sample standard error of the paired mean was 10.63 mEq per decision. The table counts the entire selected sample. A missed threshold does not establish that the parent move was better. More precise continuations might change the classification of some moves in either direction.

**Weight limit.** The 797 confirmations represent 19.46% of the reviewed choices. The minimum was 25%. Allocating 15% of 65,536 ranking units to 797 choices would require 12.33 units each, above the 9.6 limit. With that allocation the remaining choices would get 0.8605 each. The two arms would each total 65,536 units, with effective sample sizes of 65,536 for broad and about 25,386 for targeted, calculated as the squared sum of weights divided by the sum of squared weights. These are hypothetical values only. No weights were applied.

**Exclusions.** The review rechecked the training roots and every legal alternative against the protected identities before play. Of 15,949,937 subsequent board-roll records, 318,017 pure race and 32,813 contact occurrences matched the combined raw validation and test identity index. This counts repeated visits during play. No held-out grades were used. Preserve `logs/suite-contact-review-02/roots.bin` for future exclusions. Each record contains 26 signed board bytes from the roller's perspective and two dice bytes. Expand every legal successor and protect both orientations before sampling future games.

| Reservation | Seconds | Decision | Report SHA-256 |
| --- | ---: | --- | --- |
| `suite-contact-labels-02` | 3,254.96 | Continue to review | `2378879a8e1e7bd652c9eea6234b7b8d90aec900cb016f3cb646da36ba6f6485` |
| `suite-contact-review-02` | 2,641.13 | Stop before fitting | `d56775c1dde22963c40b6bce543aded1aa37cbd1969ad8423ff560f218592f3f` |

Both reservations closed. To reproduce the [audit](../../tools/suite_audit_review_02.py) in the originating environment, run the following from the PureTD root. It reconstructs the fixed sample, checks the file digests, independently calculates all means and sample standard errors, and verifies the counts and decision. It does not open the checker test or replay games.

```sh
python3 -B tools/suite_audit_review_02.py | diff -u experiments/suite/suite-contact-results-02.json -
```

The original drivers are archived in `logs/suite-contact-sources-02/` with the hashes from the successful split, labels and review plans. After the run, imports switched to the identical checked-in [Contact 01 settings](suite-contact-evaluation-01.json). Runs still check the private copy.

**Next decision.** Keep this run closed. A new design should estimate how many independent training choices and how many paired trials per choice it needs to keep the weight limit. Freeze that budget and the decision rule on new games before launching. Do not extend the sample or relax thresholds on these results.

## Development workflow

Only steps 1 and 2 ran after the split audit. Every phase takes an exclusive [reservation](README.md#reserve-the-mac) and verifies predecessor receipts. Each private directory is under `logs/<run-id>/` in the originating PureTD worktree. Keep the queue records, original game files and outputs together. Use Python 3.14 on the shared Apple Silicon Mac with the pinned development environment. The initial split setup needs `SUITE_DOJO` pointing to the clean pinned checkout, the frozen engine assets and the original private history. Keep `SUITE_PURETD` set to the current PureTD worktree. The job IDs are single use.

1. [Grade the development bank](../../tools/suite02_labels.py) with six single-threaded GNUbg workers. Validate every mover equity and probability vector against the raw development files, then recheck the coverage and digests.
2. [Review the training moves](../../tools/suite02_review.py) using 64 paired parent continuations per comparison. Protect all earlier identities through the split's identity-only index. Retain the rollout records privately for later exclusions. Apply the 1,024-confirmation minimum before fitting.
3. [Train both arms](../../tools/suite02_fit.py) only on a successful review. Use one fixed permutation sequence and one shared feature cache. Verify the fourth-epoch exports with the native validator. Freeze both arms before games.
4. [Screen each arm](../../tools/suite02_play.py) on the same development dice pairs. Keep the checker test sealed unless the prespecified development gate is met. Verify the next independent receipt before opening the test.

The [queue status](../../tools/suite_queue.py) gives the current phase and plan hash. During grading and review, `progress.json` contains the last completed batch. Use `report.json` only after that reservation closes.
