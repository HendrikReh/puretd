# Contact 03 · Fourth-epoch exports and comparison plan

**December 17, 2026. Both candidates are frozen.** The broad arm scored slightly better than the parent on teacher validation, with an interval spanning zero. The targeted arm scored worse than both. The [approved design](suite-contact-03.md#development) fixes epoch four for each arm. Keep both exports for the matched comparison. No development or independent strength games have run, and all 58,528 checker test choices remain sealed.

## Training and verification

PureTD reserved the shared M4 Pro under `suite-contact-fit-03`, owner `codex/suite-contact-03`, after [PR #90](https://github.com/HendrikReh/puretd/pull/90). The [fit driver](../../tools/suite03_fit.py) reproduced the [review](suite-contact-run-03.md#weight-check-and-next-step) against its published digests before training. The reservation closed with `continue` after verification. [The aggregate fit record](suite-contact-fit-03.json) includes the complete validation curve, per-slot changes, settings, tools, engine digests and candidate identities.

- Both fits started from the same pinned 5L-Wide Prob5 parent, with the first three hidden layers frozen and fresh MLX Adam state per arm. The same 65,536 choices, 253,392 shortlisted moves, feature cache, targets and masks went through both fits.
- The broad arm used uniform ranking weights. The targeted arm assigned 15% to the 1,141 confirmed choices, with a maximum weight of 8.615600. Calibration and parent drift used identical coefficients. No resampling or batch renormalization occurred.
- Seed 1336709 produced the same verified order in both arms. Four epochs of 256 batches of 256 choices gave each arm 1,024 optimizer updates and 262,144 decision visits. Both used one host thread and Metal.
- Each restored checkpoint reproduced its BGNV binary byte for byte. The first three hidden layers matched the parent. The native validator reproduced every parent and candidate pick on all 8,192 validation decisions. The driver marked `freeze.json` and the seven model files under `logs/suite-contact-fit-03/models/` read-only.

| Candidate | Checkpoint SHA-256 | BGNV SHA-256 |
| --- | --- | --- |
| Broad | `fe7175a5e6b73533bcb8ce9551cb31dd1c66f89f8cc75440a2b685ff61f00b5b` | `0f4963766cb6f696e0c871c2c2bce51c3d6ae11cddeb5695e4debe525ac3593b` |
| Targeted | `8203256bf259efe4f5bfe329a7158c46faf1e5394e91f89e154db38d4f226e81` | `9bb08e26e6c5c0d430f44d4b05939cf8ac2c3ec4da2c188ebfba8f3f5fbc2b36` |

## Validation against the training teacher

GNUbg native 2-ply graded 174,431 alternatives. PureTD chose moves at raw native 0-ply (NeonGammon 1-ply). PR is 500 times the unweighted mean mover equity loss across all 8,192 choices, including agreements. Lower is better. The 95% intervals resample all 1,024 source games together across models, including the 16 games with no retained decisions. There were 10,000 draws with PCG64 seed 1309101 for this validation diagnostic. The separate checker test keeps its own sampling and bootstrap seeds.

| Model | Checker PR | 95% interval | Picks changed from parent | Raw probability RMSE from parent |
| --- | ---: | ---: | ---: | ---: |
| Parent | 0.83903 | 0.76782 to 0.91464 | 0 | 0 |
| Broad | 0.83579 | 0.76544 to 0.91082 | 123 | 0.001007 |
| Targeted | 0.86264 | 0.78812 to 0.94186 | 101 | 0.001156 |

| Paired difference | PR change | 95% interval |
| --- | ---: | ---: |
| Broad minus parent | −0.00324 | −0.02712 to +0.01986 |
| Targeted minus parent | +0.02362 | +0.00023 to +0.04568 |
| Targeted minus broad | +0.02686 | +0.00650 to +0.04839 |

The two candidates disagreed on 78 decisions. Across the full validation denominator the broad arm gained 0.05001 PR from improvements and gave back 0.04677 in regressions relative to the parent. Targeted gained 0.02588 and gave back 0.04949. The smaller gains account for most of the gap. These are development results against the same teacher used for training, with one fit seed. Whole-game strength remains unknown.

## Prepared comparison

The [comparison driver](../../tools/suite03_play.py) verified the frozen models and both schedules against the actual variance runner. An additional preflight loaded each model in the native engine, checked the exported bytes and all 5,000 pair IDs per arm per stage, and stopped before worker launch.

| Stage | Seed | Work per arm | Condition |
| --- | ---: | --- | --- |
| Development | 13387903 | 5,000 pairs, 10,000 games | Ready for separate reservations |
| Independent Tier 1 | 13387904 | 5,000 fresh pairs, 10,000 games | Requires a development pass and a separate verified qualification receipt |

Both candidates play the same parent on common dice, once in each seat per pair. Use raw cubeless-money NEON at native 0-ply on both sides, no table lookup, and the frozen 4L reference for luck correction on every post-opening roll. Report raw and adjusted mEq/game and paired 95% intervals over the 5,000 pair means, separately by stage. The primary contrast is adjusted targeted minus broad against the parent. Positive favors targeting.

Require complete games, absolute luck z below 3, adjusted mean of at least +1.5 mEq/game against the parent and a positive upper 95% bound. Finish both development arms before deciding. If neither passes, stop and preserve the checker seal. Otherwise the targeted development command freezes a second receipt with both pair digests, the eligible arms and the unchanged candidate identities. Only development passers may advance after Tier 1. Claim a targeting advantage only if targeted passes both screens and the fresh paired targeted-minus-broad lower bound is positive. Keep stages separate. Follow the [independent referee checks](suite-contact-03.md#evaluation) before any later promotion review.

## Reproduce the freeze

Use the originating PureTD worktree with its original private logs and the experiment's Python 3.14 environment. From the repository root these two commands only audit inputs and prepare commands. They do not reserve the Mac, grade checker tests or start games.

```sh
export SUITE_PURETD="$PWD"
py="${VIRTUAL_ENV:?Activate the experiment environment}/bin/python"
"$py" -B tools/suite03_fit.py audit | diff -u experiments/suite/suite-contact-fit-03.json -
"$py" -B tools/suite03_play.py prepare
```

For a subsequent game run, check the [queue and dashboard](README.md#reserve-the-mac) first. Each command below launches **one** job with its own reservation, nine single-threaded workers and a 30-minute cap. Require the previous command to finish successfully and check its decision before proceeding.

1. Run `"$py" -B tools/suite03_play.py development broad`.
2. Run `"$py" -B tools/suite03_play.py development targeted` against the same streams.
3. Only after a passing development receipt, run `"$py" -B tools/suite03_play.py tier1 broad`, then `"$py" -B tools/suite03_play.py tier1 targeted`.

Keep the originating `logs/suite-contact-fit-03/` directory and queue records together. Preserve game streams for future exclusions. Never put checkpoints, raw predictions or game files in Git.

| Private file | SHA-256 |
| --- | --- |
| `plan.json` | `4d33744cadb77c69298430cf0afe3827aa5195bcd5ba87aa0a3027cbc3c79720` |
| `report.json` | `e09dac9cecf8c86669ba31a887746bfeda009e2d3c9fd194532e202169117544` |
| `freeze.json` | `c0c26e1ce73b322e39f15a86e5d629770ab0a0261bd8fecef3a55201960d335b` |
