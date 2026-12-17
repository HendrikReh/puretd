# Broad and targeted contact training

**Outcome.** The [sealed comparison and direct games](suite-contact-evaluation-01.md) are complete. Both candidates stopped at Tier 1. The plan and development record below preserve the pre-test decisions.

**Frozen on December 17, 2026.** PureTD owns `suite-contact-01`. The question is whether emphasizing confirmed parent mistakes improves the raw Prob5 checker over ordinary training with the same examples. The [settings](suite-contact-01.json) have SHA-256 `bb1244cd5971bdf665c1ebcfee8f1489f4046ed7152b2d0f26e8707fd024e12c`. The [input checks and weighting functions](../../tools/suite_contact.py) bind these settings to the [audited split](suite-contact-splits-01.json). This is a plan. It contains no teacher outputs or new checkpoint.

[Stage 12.4](../grandmaster/STAGE124.md) improved GNUbg checker PR but gained only +0.13 adjusted mEq/game against the parent in 5,000 pairs. [Stage 12.5](../grandmaster/STAGE125.md) improved on its training lists and lost ground on validation. Start both arms from the original 5L-Wide Prob5 checkpoint. Keep the untrained parent as the third comparison. Freeze the routing, Snake, money network and Stage 11R default.

## One teacher and one development bank

Use GNU Backgammon 1.08.003 (20261117) at **GNUbg native 2-ply** for every nonterminal legal afterstate. This is the deterministic, internally pruned cubeless money evaluation used in [Stage 12.4](https://github.com/HendrikReh/neondojo/blob/04169f978a5d8328ccda9276b9f7044ff637ef44/tools/neongammon/stage124_expert.py). Use `cubeinfo(1, -1, 0, 0, (0, 0), 0, 0)` and `evalcontext(0, 2, 1, 1, 0.0)`. Disable Jacoby, root filters and noise. Evaluate the full list once before shortlisting. Preserve frozen legal order. XG and TachiAI are independent checks and supply no training or selection signal.

| File | Decisions | Legal plays | Exact plays | GNUbg evaluations |
| --- | ---: | ---: | ---: | ---: |
| `train.jsonl` | 79,505 | 1,689,097 | 4 | 1,689,093 |
| `valid.jsonl` | 12,888 | 275,832 | 2 | 275,830 |

- Flip each mover afterstate once for GNUbg. Preserve the next roller's five nested probabilities. Compute mover equity as `1 − 2w − wg − wb + lg + lb`. Require finite probabilities and matching native cubeless equity with the sign reversed within 10⁻⁶. Allow only the [existing roundoff correction](https://github.com/HendrikReh/neondojo/blob/04169f978a5d8328ccda9276b9f7044ff637ef44/tools/neongammon/stage124_expert.py#L43-L65) and retain original values. Exact terminal payouts take precedence.
- Choose the parent move with the pinned BGNV export at PureTD 0-ply (NeonGammon 1-ply), no cube, search or bearoff lookup. Break ties by first play in frozen order. Two training decisions and one validation decision have only terminal alternatives. Keep their exact results in the audit and validation denominator. Exclude the two from optimization. Abort on unexpected coverage or a mixed terminal list.
- Keep the top four teacher moves per training decision, or all if fewer. Replace the fourth with the parent pick when necessary. Use the same 307,108 real training plays in both arms. Grade every validation move. Keep all trajectories and the 3,072 sealed test games outside development.
- Write one immutable label manifest with the split, source and binary hashes, commands, versions, context, legal counts, terminal handling, parent picks, labels, review IDs, block results and final weights. Both fits must consume the same manifest. Keep per-position artifacts local.

## Which errors receive extra weight

The target slots, mover first, are **8** attacking vs anchoring, **13** anchoring vs racing and **1** racing vs racing with contact. There are 22,920 training and 3,808 validation decisions in these categories. Only training data can determine weights.

1. Compute the unrounded loss in mEq as 1,000 times the difference between the teacher's best and the parent's chosen equity. Within each target slot consider losses from 5 inclusive to 80 exclusive. Take at most 512 decisions in ascending SHA-256 order of ASCII `suite-contact-01/review/{slot}/{game}/{turn}`. Use all if fewer and never fill one slot from another.
2. Compare the teacher winner and parent pick using NeonDojo's pinned Stage 11R `rollout_post_move` with no cube or bearoff lookup. Play 1-ply for ten half-moves, truncate at 1-ply and use variance reduction. Use 18 independently seeded blocks of 36 stratified trials per move. Restart the same dice for both plays of each block. For zero-based slot index `i` in [8, 13, 1], selected rank `j` and block `b`, the seed is `130800000 + 18 × (512 × i + j) + b`.
3. For each block compute the teacher play's **mover** equity minus the parent's, in mEq. Let `d` be the mean of the 18 differences and `s` their sample standard deviation divided by √18. Confirm only if `d ≥ 5` and `d > 2s`. This screens noisy training labels. It does not establish a strength gain. Stop before fitting if a slot has no confirmed example. Record eligible, reviewed and confirmed counts by slot.
4. **Broad** gives each decision unit ranking weight. **Targeted** assigns two units to confirmed decisions and one to every other decision. Multiply all targeted weights by `79,503 / (79,503 + confirmed count)` once. The ranking weights sum to 79,503 in each arm. Do not resample or normalize inside a batch.

Use the [Stage 12.4 objective](../../tools/stage124_distill.py#L88-L100) with these weights and unchanged teacher scores. Bypass its legacy gap weights and rollout blending. The only difference is the ranking multiplier. Use masked listwise cross-entropy scaled by temperature 0.020, plus the same per-decision mean of 0.5 times probability BCE and 40 times squared sigmoid drift from the parent. Mask padding in both terms. Rollouts neither change probabilities nor shift the ranking targets.

## Matched compute and stopping rules

| Budget | Shared or per arm | Limit |
| --- | --- | --- |
| Development labels and review | Once for both | 1,964,923 neural teacher evaluations, six exact plays, at most 1,536 review pairs and 1,990,656 trial plays |
| Fitting | Per arm | 79,503 decisions × four epochs × three seeds = 954,036 decision visits |
| Batches | Per arm | 310 batches of 256 plus 143 decisions per epoch, 3,732 updates total |
| Validation | Per arm | 12 full passes, 3,309,984 legal play scores including exact plays |

Freeze and cache the first three hidden layers. Fit the last two and the output with MLX Adam on the M4 Pro, bias correction enabled, learning rate 0.000004, global gradient norm limit 1. Use NumPy 2.5.5, MLX 0.32.5 and PyTorch 2.15.0. Use the same hardware and settings throughout. Reset the model and optimizer for each arm and seed. Use seeds 1306709, 1306719 and 1306729. Run both arms for one seed before moving to the next, alternating which arm starts, broad first. Shuffle the same original-order trainable rows with one NumPy PCG64 stream per run, continuing across epochs. Verify the SHA-256 of the concatenated four little-endian uint32 permutations against the settings. Keep the final partial batch.

Use [separate reservations](README.md#reserve-the-mac) for `suite-contact-labels-01` and `suite-contact-fit-01`. Allow 180 active minutes for the shared phase with up to six single-threaded workers and 30 active minutes per arm for fitting and validation. Run one fit at a time with OMP and Accelerate limited to one host thread each. The time caps are stop limits. Match work by inputs and updates. No extra epochs, replacements, tuning runs or early selection. Preserve partial evidence and stop both arms on a failed check, missing grade, changed hash, nonfinite value, mismatched order or budget overrun. Close the reservation with a report even on failure.

## Selection and independent evaluation

Choose one checkpoint per arm by lowest unweighted GNUbg validation PR over all 12,888 decisions. Break ties by lower probability RMSE from the parent across all nonterminal validation plays, then lower seed and earlier epoch. Use the same native scoring path for all choices. Report all seed curves, the parent and both selections. Reject export mismatches before opening the test. Freeze both checkpoints, BGNV hashes, routing and evaluation settings together.

The primary contrast is targeted minus broad raw checker PR on the 59,105 sealed decisions. Also report each arm minus parent, the three slots individually and pooled, and the remaining contact population. PR is 500 times mean mover-equity loss over complete legal lists. Count agreements as zero. Use 10,000 paired whole-game bootstrap resamples (seed 1309101) for 95% percentile intervals. A negative difference favors the first model. A confidence interval crossing zero leaves that comparison unresolved. Treat the repeated GNUbg teacher as a same-family measure.

Separately check all moves on 8,192 test decisions selected without replacement by ascending SHA-256 of ASCII `suite-contact-01/referee/{game}/{turn}` with TachiAI at BGBlitz 2-ply. Keep XG grades separate. Screen both raw networks against the same parent using 5,000 independent dice pairs per arm with common streams across arms (seed 13087903), cubeless single-pass NEON and the same frozen luck reference from [Stage 12.4](../grandmaster/STAGE124.md#direct-paired-games). Use `best_models/cubeless_prob5_512_512_256_256.pt` (SHA-256 `fbb8a9b89efc83b4cd0eb6381d9c57141a5b0334890ecce917774ebe35dcce7f`). Apply [PureTD's promotion gates](../../docs/evaluation-and-gates.md#3-three-tier-promotion-gate-protocol), including the +1.5 adjusted mEq/game Prob5 threshold. Neither validation nor teacher agreement authorizes adoption. Reserve these evaluation runs separately after the exports are frozen.

## Read-only check

From PureTD, use Python with NumPy and set `DOJO_DATA` to the NeonDojo archive root and `GNUBG_DATA` to the directory containing the pinned GNUbg weights and databases.

```sh
python3 -B tools/suite_contact.py --dojo-data "$DOJO_DATA" \
  --gnubg "$(command -v gnubg)" --gnubg-data "$GNUBG_DATA"
```

This checks the two development files, audit receipt, model and teacher assets, data counts, shuffles and compute limits. It opens no test games, starts no engine and makes no reservation.

## Development label run

The [driver](../../tools/suite_labels.py) runs a single pass for both arms. Check the [Mac queue](README.md#reserve-the-mac) first. The commands below document the original launch. The run ID is single-use. To inspect an existing run, locate the plan with `status` and read the files beside it. Leave the source files, private bank, binaries and worktree intact until the workers stop.

Use the PureTD Python environment with Python 3.14 and the pinned NumPy. Set `DOJO_REPO` to a NeonDojo checkout containing the pinned revision and use the same local asset directories as above. The [build script](../../tools/build_suite_labels.sh) extracts the two recorded engine revisions into an ignored directory. It builds the legal-list and raw parent evaluator and a [paired reviewer](../../tools/suite_contact_review.rs) with a private Cargo target. The plan command verifies the development inputs, evaluates opening 3–1 and checks that swapping the review boards swaps every seeded result.

```sh
set -e
tools=logs/suite-contact-tools-01
out=logs/suite-contact-labels-01
owner=codex/suite-contact-labels
bash tools/build_suite_labels.sh "$DOJO_REPO" "$tools"
python3 -B tools/suite_labels.py plan --owner "$owner" --tools "$tools" \
  --dojo-data "$DOJO_DATA" --gnubg "$(command -v gnubg)" \
  --gnubg-data "$GNUBG_DATA" --out "$out"
python3 -B tools/suite_queue.py reserve suite-contact-labels-01 \
  --owner "$owner" --plan "$out/plan.json"
caffeinate -i python3 -Bu tools/suite_labels.py run --out "$out" > "$out/driver.log" 2>&1
```

The driver checks the reservation against the owner's plan and takes an exclusive claim by creating `shards/`. It verifies candidate order and routing, writes full scored lists in batches of 128 decisions and updates `progress.json`. The [GNUbg worker](../../tools/suite_teacher.py) runs inside the pinned executable. The [engine bindings](../../tools/suite_label_engines.py) apply the original Stage 12.4 probability checks. Each audit row preserves the parent index, next-roller probabilities, mover equities, exact status and any original values changed by rounding.

After both splits pass coverage checks, `reviews.jsonl` records the selected **training** decisions, original move indices, matched seeds, paired equities and confirmations. The final `train.jsonl` includes the shared shortlist, original indices, remapped parent and both ranking weights. The final `valid.jsonl` retains every alternative and has no ranking weights.

Before fitting, verify the queue's `continue` decision and report digest, the report's `manifest.json` digest, the manifest's plan and file digests, and all three confirmation counts. The driver joins workers, writes the report and closes its own reservation on success or handled failure. A stopped or interrupted run supplies no fit input. For an abrupt shutdown follow the [interruption procedure](README.md#reserve-the-mac). Reserve fitting separately.

## Paired training

The [fit driver](../../tools/suite_fit.py) owns the second reservation. It can wait for the registered label job without claiming the Mac. The [input verifier](../../tools/suite_fit_data.py) checks the queue and report, recomputes the original split and source digests and compares every scored row with its frozen development input. It reconstructs the review sample, paired confirmations, shortlists and ranking weights. An incomplete report, a different plan or a changed grade stops the handoff.

These commands document the single-use launch from the owning PureTD worktree with the pinned Python environment. Check the [register](README.md#experiments-to-run) and queue before acting. The existing run needs no second invocation.

```sh
set -e
tools=logs/suite-contact-fit-tools-01
bash tools/build_suite_fit.sh "$DOJO_REPO" "$tools"
caffeinate -i python3 -Bu tools/suite_fit.py --owner codex/suite-contact-fit \
  --validator "$tools/suite_contact_validate" \
  --label-plan-sha256 7111ea08dbddc083fb8ac7152211e5c514ac42e353aa7c972d2608cd7adf66c5
```

The driver checks the Control Room and engine processes, writes the verified input digests to `plan.json` and reserves the Mac. The [trainer](../../tools/suite_fit_train.py) re-exports the parent, verifies its binary digest and reproduces every validation pick with the [native scorer](../../tools/suite_contact_validate.rs). Each epoch uses that same executable and frozen legal order. Exact outcomes enter checker PR. Probability RMSE uses all five raw sigmoid outputs on nonterminal plays.

Read `logs/suite-contact-fit-01/progress.json` for the current stage and `curve.json` for completed epochs. Each seed starts with fresh model and optimizer state for both arms. A failure stops both. After all 24 epochs and both export checks, verify the queue's report digest and its `fit.json` digest. The summary records the baseline, curves, selected checkpoints, BGNV digests and active seconds for each arm. Checkpoints and exports remain in the private `broad/` and `targeted/` directories. This driver never opens the test partition or changes an engine profile.

## Development results

**December 17, 2026. Keep both candidates for separate evaluation.** The parent scored **0.869271** validation checker PR. The table shows unweighted PR by epoch in execution order. Lower is better. Each pass scored 275,832 legal plays over 12,888 decisions with the raw PureTD 0-ply evaluator against the same GNUbg native 2-ply teacher.

| Arm | Seed | Epoch 1 | Epoch 2 | Epoch 3 | Epoch 4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Broad | 1306709 | 0.846622 | 0.844473 | 0.839424 | **0.830347** |
| Targeted | 1306709 | 0.846421 | 0.837308 | 0.835473 | **0.826978** |
| Targeted | 1306719 | 0.846974 | 0.837943 | 0.833134 | 0.828722 |
| Broad | 1306719 | 0.847683 | 0.837901 | 0.836870 | 0.831270 |
| Broad | 1306729 | 0.846995 | 0.842131 | 0.836571 | 0.838363 |
| Targeted | 1306729 | 0.846317 | 0.842280 | 0.835019 | 0.835969 |

Both experiments completed 954,036 decision visits, 3,732 updates and 3,309,984 validation play scores each. Active fitting and validation took 23.04 seconds for broad and 22.88 seconds for targeted on the M4 Pro. Broad changed 230 parent picks with probability RMSE 0.0010671. Targeted changed 235 with RMSE 0.0010639. The selected PR differences were −0.038924 and −0.042293 against the parent and −0.003368 for targeted minus broad. These are selection scores on the same development games. The uncertainty of the difference and playing strength remain open until the [independent evaluation](#selection-and-independent-evaluation).

Both selected checkpoints reloaded exactly. Only the last two hidden layers and output changed. The re-exported BGNV binaries matched the scored digests. The private run folder is `logs/suite-contact-fit-01/`. Its `report.json` SHA-256 is `fa6415e0ae3ea912c90eb69d39c65f1b619fa43ec72ef3dcb968bfb3d6b2f6db` and its `fit.json` SHA-256 is `56554d5d64f72f9d8337f815d8ee494adceedff3faa3f59f8974d15973ad3f21`.

| File in run folder | SHA-256 |
| --- | --- |
| `broad/selected.pt` | `513d5515e94da350216f12104206cab0a5b190caf16378a567e15661aa89c46a` |
| `broad/selected.bin` | `84e5dfc63e92bb23db11c39d31a4f80269aa65d1da3da5641e6091e83245064c` |
| `targeted/selected.pt` | `cbe01887d4a8cb24e5d64ec2a562e90921dc79d81ccb697b48428117fdf4e25e` |
| `targeted/selected.bin` | `be187016a9e4098ddf9af35ef2f280e774fdd0940560e919eb305651e9b24ff4` |
