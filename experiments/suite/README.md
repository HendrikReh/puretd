# NeonGammonSuite training roadmap and experiment register

PureTD, [NeonGammon](https://github.com/HendrikReh/neongammon) and [NeonDojo](https://github.com/HendrikReh/neondojo) share this register. Use it to choose work, then check the [Mac reservation](#reserve-the-mac) for runs in progress and recent decisions. Update priorities and reviewed outcomes here once. The [Grandmaster roadmap](../../docs/grandmaster-roadmap.md) supplies training recipes. This register sets the order for suite work.

**Baseline.** Keep Stage 11R as the production reference and default. Compare against the original opt-in Stage 12 with the [pinned 5L-Wide exports](https://github.com/HendrikReh/neondojo/blob/main/tools/puretd/assets.sha256) and original Snake specialist. Standalone PureTD, the NeonGammon wheel and NeonDojo have separate release decisions. Keep experimental checkpoints outside packaged assets.

## Work in priority order

| ID | Lead | Decision and next step |
| --- | --- | --- |
| P0 scoring | NeonDojo | Check move eligibility, played and best move depth, PR convention and aggregation before comparing engines. Keep standalone play and analysis working without GNUbg. |
| P0 centered-cube | NeonDojo with PureTD | Hold Stage 12 promotion. Verify centered Jacoby offers without beavers through both engines, independent cubeful rollouts and games with actual cube histories. |
| P1 data | PureTD with both consumers | Register split manifests and exclusions before generating labels. Keep independent games sealed until the policy and exports are frozen. |
| P1 contact | PureTD | Next checker training slot. Test targeted weighting against a matched broad-contact control and the pinned parent. |
| P2 snake | NeonGammon with NeonDojo | Next specialist diagnostic. Compare existing checkpoints and routing on common positions before training another specialist. |
| P2 money | PureTD | Open a separate cubeful pilot only for a confirmed residual model error after the P0 checks. |
| P3 transfer | NeonDojo with both engines | Test search, rollouts, difficulty and idle latency. Record a separate adoption decision for each consumer. |

### Decisions already made

- [12.4](../grandmaster/STAGE124.md) and [12.5](../grandmaster/STAGE125.md) stopped after screening. Luck-adjusted gains were +0.13 mEq/game against the original parent and −0.118 against 12.4 respectively. Keep the parent. Reuse the completed 12.5 XG comparison for the 19,125 decisions. It grades the difference between policies.
- The 12.6 bar rule is an offline checker experiment. The separate Stage 11R screen found six non-forced Snake choices in 500,000 games, all with empty bars. The first 50,000 games are included. Keep targeted results separate from estimates for ordinary games.
- The 12.6 centered-offer diagnostic used hypothetical cube states. A frozen correction improved 46 offers and tied on 28 of 74 changes in 512 additional games at both GNUbg depths. These checks share a referee family. Keep the correction experimental pending independent validation.

### Experiments to run

**Centered cube.** At equal effective depth and with identical exports, compare no-double, double/take and double/pass equities before the final choice. Check perspective, ownership, cube units, uncapped Jacoby rules and beavers. Separate centered offers, owned redoubles and responses. Investigate disagreements between the engine paths before fitting weights. Compare the original choices and the frozen correction with paired independent rollouts. Verify match play and special rules separately.

**Contact.** Use new development games. The three target categories are attacking vs anchoring, anchoring vs racing, and racing vs racing with contact, mover first. Together they contributed about 27% of the parent's measured loss under each referee on the 12,288 matched 12.4 and 12.5 decisions. This is a prioritization signal. Keep those games out of the trainer. Compare a broad contact mix with the same mix upweighting mistakes confirmed by paired internal rollouts. Match starting weights, teacher, seeds, updates and compute budget. Report the three categories, remaining decisions and overall results. Check both trained arms against the parent and each other.

**Snake.** On fresh roots compare original Snake, v5 and pinned Prob5 as move selectors, with v4 as an optional control. Run raw checker play first, then 2-ply with the same money rules and cube treatment. Identify the route from the board at the root. Separate positions with only the opponent on the bar, including prime holders, from empty-bar primes and other controls. Report generated stress cases and natural games separately. Preserve the selected network during contact search and check transitions to races and bearoffs.

## Reserve the Mac

Use a current PureTD checkout for coordination. In that checkout set `SUITE_PURETD="$PWD"`, or set it to the absolute path of that checkout from another repository. The PureTD sibling pinned for a NeonDojo build can predate these tools. Leave the build pin alone. The following commands use Python's standard library.

1. Read the register and run `status`. Check the completed reports for the same question, inputs and seeds. Check the [Control Room](../../docs/dashboard.md), XG and running processes for work started outside the register. One heavy training, labeling, head-to-head, rollout or XG job runs at a time on the shared M4 Pro. Reserve latency separately and measure only on an idle Mac, including no competing builds.
2. Write a [run plan](#run-record) in the owning checkout's ignored output directory. Choose a unique run ID based on the work item and an owner identifying the session or branch. Use the same ID in all participating repositories. Reserve once for the job. Launch only after `reserve` succeeds. If busy, continue planning, reviewing or analyzing completed results.
3. After the workers stop, save a report, including failures and interruptions. Use `finish` to record the decision and release the slot. Check `status` for the completed record. Add the reviewed outcome and report reference to [Decisions already made](#decisions-already-made) through the normal repository workflow.

Run these examples from the directory containing the prepared plan and, later, the report. Substitute your run ID and owner.

```sh
queue="$SUITE_PURETD/tools/suite_queue.py"
python3 "$queue" status
python3 "$queue" reserve contact-01 --owner puretd-contact --plan plan.md
```

After the run, use `stop` to retain the baseline, `continue` for more evidence or `propose` for an adoption review.

```sh
python3 "$queue" finish contact-01 --owner puretd-contact --decision stop --report report.md
python3 "$queue" status
```

[The reservation tool](../../tools/suite_queue.py) records UTC times, absolute paths and SHA-256 digests in `~/Library/Application Support/NeonGammonSuite/training.sqlite3`. All worktrees under the same Mac account share one slot. The tool coordinates participating sessions. It does not start, monitor or stop jobs. Dashboard and manual jobs use the same reservation procedure. A reservation persists across interruptions. Check the recorded owner and verify the workers have stopped before closing an abandoned run with an interruption report. Reuse a run ID only to finish its own reservation. Preserve plans and reports when retiring a worktree and record their archive location.

## Run record

Copy this outline into the local plan. Attach existing manifests by path and digest when they already contain the details. Keep the plan immutable after reservation. Record actual settings and deviations in the report.

| When | Record |
| --- | --- |
| Before launch | Work item, unique run ID, owner, hypothesis, decision that could change, compute budget, stopping rule and intended comparisons |
| Inputs | Repository revisions, baseline, checkpoint and export hashes, separate policy and app profile IDs, rules, seeds, teacher and data partitions with manifest and exclusion hashes |
| Evaluation | Referee and version, effective checker and cube depths, perspective, units, sampling, denominators, coverage and uncertainty method |
| Handoff | Actual inputs, results and intervals, regressions, missing evidence, report and artifact locations, decision, reason and next owner |

## Data catalogue

Reserve entire games for training, validation or final testing. Keep all rolls of one source position together. Check roots and every legal successor in both orientations against prior banks and protected sets across all three projects. Record gaps in historical self-play coverage. Preserve score, cube, dice and rule context separately from board identity. Choose weights and routing on development and validation data, then lock the exports and policy before opening the test.

| Protected collection | Local reference | Allowed use |
| --- | --- | --- |
| Earlier games and specialists through 12.3 | [12.4 exclusion archive](https://github.com/HendrikReh/neondojo/blob/main/tools/neongammon/stage124_prepare.py) with `reserved/history.json` and `reserved/blocked.bin` | Verify inherited exclusions before adding new games |
| [12.4 games](https://github.com/HendrikReh/neondojo/blob/main/docs/development/stage124.md) | `splits/test.jsonl`, digest in `evaluation/results.json` | Historical comparisons and exclusions |
| [12.5 games and XG](https://github.com/HendrikReh/neondojo/blob/main/docs/development/stage125.md) | `test/manifest.json`, `xg/results.json` | Historical paired differences and exclusions |
| 12.6 checks | `games-test/results.json`, `screen/results.json`, `money-holdout/results.json` | Separate game, frequency and cube checks |
| 12.6 Snake review | NeonDojo's `long-rollouts/` cache, then `special/rollout.jsonl` and `special/results.json` on completion | Check the existing 278 bar and prime-holder disagreements before scheduling more rollouts. Reuse matching comparisons for checker regression only. These cubeless trials cannot validate cube offers. |
| Snake studies | Frozen 6,000 primary roots and 1,200 additional roots, `freeze.json` | Specialist regression and exclusions |
| Private matches and disputed cube cases | Local NeonDojo regression library | Scoring and integration checks only |

For each new bank add its ID, purpose, source, split manifest digest, exclusions and location to the local record. Add a safe reference here for reusable collections. Keep private games, per-position scores, XG files, credentials, weights and raw banks out of Git. GNUbg can supply offline labels. Keep TachiAI and XG grades outside training and identify any teacher used again as a referee.

## Evaluation and release

- Compare Stage 11R, pinned Prob5, original Stage 12 and the candidate on identical legal choices. Raw NeonGammon 1-ply is PureTD 0-ply without search, cube or bearoff lookup. Name the referee for the 0.6–0.8 checker PR target. Convert next-roller probabilities to the mover's perspective once.
- Absolute raw checker PR is half the mean loss in mEq over decisions with all legal alternatives graded. For paired differences grade the union of selected moves with common dice. Count agreements as zero and disclose missing pairs. Report 95% intervals paired by game or independent specialist root. Keep referees, player PR conventions and cube results separate.
- For cube play, separate offer and response losses. Report money equity per unit of the current cube and match-winning chance in percentage points. Preserve the score, Crawford status, cube value and ownership. Distinguish direct money evaluation from probability conversion.
- Apply [PureTD's promotion gates](../../docs/evaluation-and-gates.md#3-three-tier-promotion-gate-protocol) to shared networks. The first 5,000 dice pairs screen for luck-adjusted gains of at least +1.5 mEq/game for Prob5 or +3.0 for cubeful money. Passing advances evaluation only. Require independent within-group evidence and search transfer for a specialist or routing change.
- Before a default change, run the [NeonDojo checks](https://github.com/HendrikReh/neondojo/blob/main/docs/neongammon-native.md#reproduce-the-stage-12-comparison) on held-out games, backgames, containment, direct money play, matches, rollouts, presets and idle 4-ply latency. Verify packaged assets and profile fingerprints. Keep Stage 11R wheel parity and standalone PureTD certification separate.
