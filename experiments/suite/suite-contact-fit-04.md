# Contact 04 · Fourth-epoch exports and comparison plan

**December 18, 2026. All three fourth-epoch candidates are frozen.** Softened had the lowest validation checker PR. Every paired 95% interval includes zero. Guarded and Softened differed on just 15 of 8,192 choices. All three subsequently [stopped in development](suite-contact-games-04.md) under the [frozen protocol](suite-contact-04.md#decide-by-playing-strength). No sealed checker evaluation ran.

## Training and verification

After [PR #94](https://github.com/HendrikReh/puretd/pull/94), PureTD reserved the shared M4 Pro for `suite-contact-fit-04` under `codex/suite-contact-04`. The [fit driver](../../tools/suite04_fit.py) reproduced the [review](suite-contact-run-04.md#pre-training-checks) and verified the input hashes before and after the fits. The reservation closed with `continue` after 40.95 seconds. The [aggregate record](suite-contact-fit-04.json) includes the complete validation curve, gross changes per slot, model identities, comparison settings and receipt digests.

- All three arms started from the same 5L-Wide Prob5 parent with the first three hidden layers frozen and fresh MLX Adam state. They shared 65,536 decisions, 253,231 shortlisted plays, cached features, masks, calibration labels and drift penalty. Every decision had ranking weight one.
- Only the conditional probability split between the teacher and parent moves could change. Softened reduced the teacher's margin on 5,929 reviewed decisions. Guarded additionally used negative block A results on 2,440 of them. The optimizer read the verified target archive and training labels. Block B stayed outside training.
- Each arm used one host thread and Metal, the identical PCG64 order from seed 1346709, four epochs of 256 batches of 256 decisions, **1,024 optimizer updates and 262,144 decision visits**. The active limit was 30 minutes per arm. Broad used 6.32 seconds, Softened 7.46 and Guarded 7.57.
- Reloading each fourth-epoch checkpoint reproduced the frozen layers and its BGNV export byte for byte. The native validator reproduced all 8,192 picks per model including the parent. The nine files under `logs/suite-contact-fit-04/models/`, the selected exports, validation picks, curve and `freeze.json` are read-only.

| Candidate | Checkpoint SHA-256 | BGNV SHA-256 |
| --- | --- | --- |
| Broad | `bd95f09dd792629ac11d0daca99bd0c715b19eb43629e43286119883b2878e7c` | `79a276f58c805f44b1b0c4fd94c36ad9d742a7983593ace849791ce5bdc4f5fa` |
| Softened | `ea0d37bc7f046524a80e2ce8cc0535ef9a5d82b5f7da940ecfb6b68445d8ccae` | `2eb2200e1a4d6f2f91e192d211c4105bd5900746a1ad77c8397247f8da356d2f` |
| Guarded | `7d44ee768a64a9ca76b78edef1b25dd7b1985f368a2afa824a8def0ff0e20b94` | `cae675abae0f384d448111a0b194dceadb923a1fa999f06fae63ff92c8386d8b` |

The base revision is `bd671491ac1f523a37fe382b68950778d7c9ae57`. The private plan pins the local driver and environment digests separately. Its SHA-256 is `ba5da2cda18dec4f752cfd54fd9466092bc7157aada8199ab902081aef48d6fe`. The freeze SHA-256 is `eafd140c412d877558fa1b6e9e0dfb8a75d069b08c60448384135169e4948394`.

## Validation against the training teacher

GNUbg native 2-ply graded 170,378 legal alternatives. PureTD chose moves at raw native 0-ply (NeonGammon 1-ply). Lower checker PR is better. PR is 500 times the unweighted mean mover equity loss over all 8,192 decisions, including agreements. The 95% intervals use 10,000 paired whole-game bootstrap draws with PCG64 seed 1309101 across all 1,024 validation games, including 23 with no retained decisions. The [earlier paired estimator](../../tools/suite_eval_stats.py) independently reproduced all six contrasts.

| Model | Checker PR | 95% interval | Picks changed from parent | Probability RMSE from parent |
| --- | ---: | ---: | ---: | ---: |
| Parent | 0.80622 | 0.73856 to 0.87401 | 0 | 0 |
| Broad | 0.79193 | 0.72620 to 0.85942 | 128 | 0.000934 |
| Softened | 0.78900 | 0.72280 to 0.85584 | 123 | 0.000907 |
| Guarded | 0.79117 | 0.72508 to 0.85706 | 126 | 0.000873 |

| Paired difference | PR change | 95% interval | Different picks |
| --- | ---: | ---: | ---: |
| Broad minus parent | −0.01429 | −0.03587 to +0.00723 | 128 |
| Softened minus parent | −0.01723 | −0.03850 to +0.00406 | 123 |
| Guarded minus parent | −0.01505 | −0.03676 to +0.00628 | 126 |
| Guarded minus Softened | +0.00217 | −0.00469 to +0.01022 | 15 |
| Guarded minus Broad | −0.00076 | −0.00858 to +0.00806 | 28 |
| Softened minus Broad | −0.00293 | −0.00715 to +0.00049 | 13 |

| Candidate | Gross PR gain | PR given back | Epoch 1 PR | Epoch 2 PR | Epoch 3 PR | Epoch 4 PR |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Broad | 0.05493 | 0.04064 | 0.80586 | 0.79311 | 0.79468 | 0.79193 |
| Softened | 0.05506 | 0.03783 | 0.80693 | 0.79299 | 0.79696 | 0.78900 |
| Guarded | 0.05527 | 0.04022 | 0.80945 | 0.79917 | 0.80124 | 0.79117 |

The three candidates gained similar amounts on improved moves. Softened gave back slightly less on regressions. These results use one fit seed and the training teacher. The earlier conditional loss check measured how well targets predicted paired continuations. Neither measure establishes whole-game strength. Slot 16 had no validation decisions.

## Prepared comparison

The [comparison driver](../../tools/suite04_play.py) checked all checkpoint exports through the actual [variance runner](../../experiments/head_to_head/variance.py), loaded them in NEON and reproduced the two disjoint pair schedules. A separate preflight validated the parsed settings, engine and model digests and all 5,000 pair IDs for each of the six commands. It stopped before starting any game worker.

| Stage | Seed | Work per candidate | Condition |
| --- | ---: | --- | --- |
| Development | 13487903 | 5,000 swapped-seat pairs, 10,000 games | [Completed, none qualified](suite-contact-games-04.md) |
| Independent Tier 1 | 13487904 | 5,000 fresh pairs, 10,000 games | Sealed after the development stop |

Run Broad, Softened and Guarded in order for each stage. The driver accepts `development` or `tier1` followed by the lowercase arm name. Each command reserves the shared Mac for one arm. All arms face the original parent on identical dice within a stage. Use raw cubeless-money NEON at native 0-ply, no table lookup, nine workers and the pinned 4L reference for luck correction on every post-opening roll. Report raw and adjusted mEq/game and paired 95% intervals over the 5,000 pair means for each arm and each contrast. Keep stages separate.

Finish all three healthy development comparisons. A passer needs absolute luck z below 3, adjusted mean of at least +1.5 mEq/game against the parent and a positive upper 95% bound. If nobody passes, stop. Otherwise freeze a second receipt with all three pair digests and run all three arms on the independent schedule. Only two-stage passers may advance. Claim a guard benefit only if Guarded passes both stages and the fresh paired Guarded-minus-Softened lower 95% bound exceeds zero. Report Guarded minus Broad and Softened minus Broad as secondary contrasts. Keep the 58,571 checker decisions sealed until the development gate and second receipt. Keep production defaults unchanged.

## Reproduce the freeze

Use the originating PureTD worktree with its private logs and the experiment's Python 3.14 environment. The two commands below read audited development inputs and verify the plans without playing games, opening sealed checker data or reserving the Mac.

```sh
export SUITE_PURETD="$PWD" OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
"${VIRTUAL_ENV:?Activate the experiment environment}/bin/python" -B tools/suite04_fit.py audit | diff -u experiments/suite/suite-contact-fit-04.json -
"$VIRTUAL_ENV/bin/python" -B tools/suite04_play.py prepare
```
