# Contact 03 run log

PureTD owns this run under `codex/suite-contact-03`. The [proposal](suite-contact-03.md) merged in [PR #88](https://github.com/HendrikReh/puretd/pull/88) at `135fa130a155e9061592db3f5ffa0477c79b988b`. The [settings](suite-contact-03.json) have SHA-256 `a7d35fc3661b8f6651f927190299f0a4e9909c30ab1c601875f644f46f2a76f3`. The queue records the plan and source hashes for each phase. Keep the original Prob5 model, Stage 11R default and current routing.

**The review passed on December 17, 2026.** Paired continuations confirmed 1,141 of 5,931 choices. The targeted arm can allocate 15% of the ranking weight without exceeding 9.6 on any decision. Neither arm has trained. The result establishes feasibility only. The next comparison needs two matched fits and independent games.

See the [aggregate receipts](suite-contact-results-03.json) for the frozen split, seed settings hash, label counts, per-slot coverage, checksums and review decision. The three reservations used 2 h 16 min 27 s of shared Mac time.

| Reservation | Seconds | Decision | Report SHA-256 |
| --- | ---: | --- | --- |
| `suite-contact-splits-03` | 1,162.02 | Continue to labels | `35d9183d487ceea869214cf981f26df0958c6c96fc1ca506f215684439d0cca9` |
| `suite-contact-labels-03` | 3,412.75 | Continue to review | `0ab9a6663b309cac9e043b665db0ee7e6aca3cb564a962459af53fc164ec0bfe` |
| `suite-contact-review-03` | 3,611.82 | Eligible for paired fitting | `1eca8dc0dc8d8314c90cb2a0eb8c41eec8a94fcc2bbf4984a143e8e2d7b85d09` |

## Whole-game splits

On December 17, 2026 the [split builder](../../tools/suite02_split.py) generated 12,288 fresh games and checked 696,321 turns. Both generators used seed 13300000000 plus the game index, raw cubeless play and no bearoff lookup. The parent played both sides of the development games. The source bank SHA-256 is `69ddc646220b57699dc12be29676129add778d6f4e12a34a8105b9f43f1bbb96`.

| Partition | Generator | Games | Eligible | Retained | Legal alternatives retained |
| --- | --- | ---: | ---: | ---: | ---: |
| Sealed test | Stage 11R | 3,072 | 58,528 | 58,528 | 1,238,792 |
| Validation | 5L-Wide Prob5 | 1,024 | 20,361 | 8,192 | 174,431 |
| Training | 5L-Wide Prob5 | 8,192 | 157,824 | 65,536 | 1,399,572 |

The [exclusion pass](../../tools/suite02_history.py) checked 10,395,626 distinct identities, including both orientations of roots and legal successors. It flagged 1,738,758 protected identities. After the older catalogue, the 10,372,948 Contact 02 raw identities excluded another 1,965. Expanding the 15,949,937 Contact 02 board-roll records excluded a further 35,703. The earlier limitation for historical games without archived positions still applies.

An independent reconstruction found **zero protected or cross-partition overlaps** in the retained bank. All routes and legal sets agreed after the [forced last-checker check](suite-contact-run-02.md#last-checker-discrepancy). The pinned lab offered one redundant direct bearoff among 4,873 last-checker turns. Both Python and native C required the two-die hit. This adjustment was confined to the audit. No source game or production engine changed.

The split manifest SHA-256 is `db8170748ee5b6337c5bd712245014d36756f739cea7ca8aea2bd36c609042f7`. Reserve all raw games for future exclusions, including discarded decisions. The new checker population remains ungraded and sealed.

## Development labels and paired review

GNUbg native 2-ply graded 1,574,003 development plays. Six single-threaded workers covered all alternatives, including agreements. The label driver verified the source rows, routes, raw parent choice indices, mover equities, next-roller probabilities and file hashes. The shared training shortlist contains 253,392 plays. The development files contain no exact terminal plays.

Among the 65,536 training rows, the teacher preferred a move by at least 5 mEq over the raw parent choice on 5,931 decisions in 3,987 games. The driver froze **all 5,931** before play, below the 6,144 ceiling. Across all 16 ordinary contact slots each choice received 64 independent common-dice pairs with the original 5L-Wide Prob5 parent playing both sides at native 0-ply (NeonGammon 1-ply). Play continued to terminal or path convergence without cube, search or bearoff lookup. We subtracted mover-signed 4L luck on every remaining roll, including passes. Nine workers completed 379,584 pairs, counting 759,168 continuations.

| Gain of teacher choice over parent choice | Decisions |
| --- | ---: |
| Mean below 5 mEq | 3,197 |
| Mean at least 5 mEq but no greater than twice its sample standard error | 1,593 |
| Passed both requirements | 1,141 |
| Total | 5,931 |

The median paired standard error was 11.05 mEq per decision. The observed confirmation rate was 19.24%. The approximate 95% interval across similar games was 18.21% to 20.27%, using the [game-clustered rate variance](suite-contact-03.md#reproduce-the-estimate) across all 8,192 training games. The actual count controls the decision. Estimates from these selected training moves provide no evidence of a candidate's strength.

## Weight check and next step

The minimum of 1,024 was exceeded by 117. The independent audit rebuilt the sample order, checked every saved comparison against its source and recalculated the paired means, sample standard errors and pass flags. A separate pass reconstructed all ranking weights. The confirmed subset receives 9,830.4 units. The other 64,395 rows receive 55,705.6 units.

| Arm | Weight per confirmed choice | Weight per other choice | Sum | Effective sample size |
| --- | ---: | ---: | ---: | ---: |
| Broad | 1 | 1 | 65,536 | 65,536 |
| Targeted | 8.615600 | 0.865061 | 65,536 | 32,321.29 |

For fitting, derive the full-precision weights from the recorded counts. The weights shown here are rounded. Keep the 9.6 limit and the matched order and budgets in the [proposal](suite-contact-03.md#development). Verify the three closed receipts and all development digests before a separate fit reservation. Keep the Contact 03 test sealed until a development arm passes its screen and the second receipt is frozen. Keep the Contact 02 test closed throughout. A lower validation PR alone cannot advance an arm.

**Incidental recurrences.** After the comparison moves, 478,432 pure-race and 45,960 contact visits matched the combined identity index of the raw validation and test games. These are repeated occurrences during simulated play. No held-out grades entered the review. Protect all 23,214,064 board-roll records in `logs/suite-contact-review-03/roots.bin` in later studies. Expand each 26-byte roller-relative board and two dice through every legal successor, and protect both orientations. Reserve the complete raw identity set in `logs/suite-contact-splits-03/queries.bin` as well.

## Reproduction

The [Contact 03 driver](../../tools/suite03.py) uses the originating PureTD worktree on the shared M4 Pro, the pinned Python 3.14 environment, local assets and archived history. Set `SUITE_PURETD` to that worktree and `SUITE_DOJO` to the clean pinned helper checkout. The driver accepts `splits`, `labels` or `review` as single-use commands. It checks the Mac and [reserves](README.md#reserve-the-mac) one phase at a time, closes after workers exit and verifies predecessor receipts. Each private directory is under `logs/<run-id>/`. Preserve the source hashes, inputs, manifests, labels, trajectories and reports together. Never substitute checkout-wide test data or include raw files in Git.

To verify the completed run, activate the Python 3.14 virtual environment used for the experiment, including NumPy. From the originating PureTD worktree run the following command. It reads private development files and receipts, verifies the reported result and emits only the aggregate record. It does not open the sealed checker data, reserve the Mac or start a new phase.

```sh
"${VIRTUAL_ENV:?Activate the experiment environment}/bin/python" -B tools/suite03.py audit | diff -u experiments/suite/suite-contact-results-03.json -
```
