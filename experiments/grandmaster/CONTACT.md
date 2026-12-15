# Targeted contact training for 5L-Wide Prob5

This follow-up to the [Grandmaster pilot](RESULTS.md) tests whether rollout supervision for close decisions behind blockades improves checker play. All models and raw evaluation logs from this run stay under a new gitignored directory. The experiment leaves production weights and search defaults unchanged.

## Results on 14 December 2026

**Keep the current production models.** Neither trained pair provides evidence for scaling up this recipe. The experiment used the v0.1.6 tree at `06f56f4`, the frozen 5L-Wide Prob5 parent and the production 4L Prob5 model. Both training seeds used the same parent and rollout bank. All estimates below refer to this run.

### A. Independent baseline

Replaying the pilot identified 579 distinct starting boards for exclusion. The new splits contained 1,025 and 1,024 unique starting boards. They shared no roots with one another or the reconstructed pilot. We protected 125,378 encoded input states including legal checker successors and both perspectives.

| A, 2-ply | Paired decisions | 4L PR | 5L-Wide PR | PR gain for Wide, 95% interval |
|---|---:|---:|---:|---:|
| Checker | 788 of 842 | 6.480 | 6.387 | +0.093 [−0.821, +0.946] |
| Snake checker subset | 200 of 240 | 19.909 | 19.157 | +0.751 [−2.679, +4.087] |
| Double | 167 | 1.170 | 0.802 | +0.368 [−0.167, +1.062] |
| Take | 58 | 5.896 | 4.006 | +1.889 [−0.626, +5.581] |

The interval for overall 2-ply checker gain includes zero. The Snake group accounted for 76% of the parent's measured checker loss. Rollout coverage was lower in this group, so the numbers apply to the shared graded choices only.

### B and C. Training material and checkpoints

The miner played 1,194 games. All 1,088 roots and 2,176 successors survived the overlap check. Labeling took 51 minutes for 1,057,536 truncated trials. Each seed used the same inputs for both training arms. Parent, control and expert weights remained separate. Each exported network matched all 1,334,021 float32 parameters of its PyTorch checkpoint.

| Seed | TD rows collected | Excluded from TD pool | TD rows used | Unique targeted rows | Updates per arm |
|---|---:|---:|---:|---:|---:|
| 20261217 | 169,694 | 8 | 118,784 | 3,072 | 512 |
| 20261218 | 169,781 | 1 | 118,784 | 3,072 | 512 |

### D. Generalization and speed

Each cell gives the first model's adjusted mEq per game and 95% interval over 5,000 pairs. Positive is better for the first model. Six independent dice seeds gave 60,000 games in total. The largest absolute luck-centering z-score was 1.43. No payoff exceeded the cap.

| 0-ply matchup | Seed 20261217 | Seed 20261218 |
|---|---:|---:|
| Expert vs parent | +0.054 [−0.570, +0.678] | −0.099 [−0.680, +0.482] |
| Control vs parent | −0.085 [−0.598, +0.429] | −0.041 [−0.559, +0.478] |
| Expert vs control | +0.284 [−0.315, +0.882] | +0.281 [−0.328, +0.891] |

The held-out D pool contained 842 checker and 169 cube positions. All five models had graded checker choices on 801 positions at 0-ply and 816 at 2-ply. Each 2-ply cube column uses 168 offers or 55 responses. The two samples in A and D differ, so compare models within each table.

| Model | Checker PR, 0-ply | Checker PR, 2-ply | Snake PR, 2-ply | Double PR, 2-ply | Take PR, 2-ply | Max move / cube, ms |
|---|---:|---:|---:|---:|---:|---:|
| Parent | 10.046 | 7.237 | 21.408 | 0.723 | 2.189 | 174.94 / 32.46 |
| Control 20261217 | 10.023 | 7.299 | 21.758 | 0.710 | 2.723 | 174.45 / 28.55 |
| Expert 20261217 | 10.023 | 7.364 | 21.997 | 0.763 | 2.723 | 175.57 / 28.65 |
| Control 20261218 | 10.223 | 7.299 | 21.635 | 0.750 | 2.189 | 175.50 / 28.53 |
| Expert 20261218 | 9.998 | 7.233 | 21.376 | 0.763 | 2.189 | 180.55 / 34.08 |

Against the parent, 2-ply checker PR gain was −0.127 [−0.491, +0.088] and +0.004 [−0.035, +0.043] respectively. Of 222 commonly graded Snake positions, only one per expert had a different loss from the parent. One was worse and the other better. The data do not establish an improvement on the targeted decisions.

All 240 idle timing samples across six models met both limits. The production 4L reference peaked at 145.96 ms for moves and 23.60 ms for cube decisions. Two attempts competing with a renderer or a Cargo process were recorded separately and repeated.

### What the miner missed

A post-hoc check, `.venv/bin/python tools/grandmaster_contact.py describe runs/contact`, compared the absolute pip difference at self-play roots and the entire reserved Snake checker sample, including ungraded positions.

| Sample | Positions | Median absolute pip difference | Difference ≥ 60 pips | At least one checker on the bar |
|---|---:|---:|---:|---:|
| All mined roots | 1,088 | 22 | 73 | 535 |
| Seed 20261217 | 1,024 | 22 | 68 | 499 |
| Seed 20261218 | 1,024 | 22 | 72 | 512 |
| Held-out Snake | 240 | 168.5 | 240 | 34 |

The blockade filter found few extreme racing deficits. This mismatch may help explain the weak transfer. A follow-up should first measure how often self-play produces large deficits behind a blockade and stratify sampling by pip difference and bar occupancy. Reserve fresh evaluation boards before fitting any new selection rule. The observed 60-pip split is descriptive and needs independent validation.

The [extreme pip difference study](PIP_GAP.md) tests this sampling change on a fresh set of boards.

## Reproduce the run

Use the [Apple Silicon training environment](../../docs/training-guide.md). The reference directory must contain the seven rollout JSONL files used in the pilot plus `snake broad rollout.jsonl`. No rollout reference files are used as training targets.

```bash
set -e
bash c_api/build.sh neon
.venv/bin/python tools/export_bgnv_stdlib.py --all
cargo build --release --locked --manifest-path rust/Cargo.toml -p puretd-search \
    --example build_bearoff --example bench_phase6_3ply --example label_bank --example bench_match_scores
rust/target/release/examples/build_bearoff
suite="/Volumes/OWC Envoy Ultra/Development/bgsage/backgame_ref_positions/benchmark"
out=runs/contact
for phase in a b c d
do
    caffeinate -i bash experiments/grandmaster/contact.sh "$phase" "$out" "$suite"
done
```

Use a new run directory. If labeling stops early, repeat phase B with the original inputs to resume a compatible journal. The other phases refuse existing decision files or training directories. The split manifest lists input hashes and the exact subsets. Logs, the complete bank, sampling indices, both pairs of checkpoints, their BGNV exports and raw paired games stay inside the run directory.

## Protocol

1. **A, establish a baseline.** Reconstruct the pilot checker and cube samples and remove all their starting boards. Deduplicate by board across suites, colors, dice and cube states. Within each suite and decision type, sort records by SHA-256 and alternate them between A and D. The Snake group combines the original and broad suites. Score 4L and the frozen 5L-Wide parent using Prob5Jan with the default cube setting. Compare only choices with completed rollout grades for every model at the same depth. Record missing grades separately. PR here is 500 times mean equity lost per decision in the selected money-play sample. Lower is better. These scores depend on suite composition and rollout coverage.
2. **B, gather difficult examples.** Mine fresh cubeless self-play with the frozen 5L-Wide parent and seed 20261216. The optional `label_bank --trapped-contact` filter waits for at least 12 plies. It requires a checker behind at least four opposing made points within a six-point window, including a checker on the bar. The top two legal choices at 0-ply must be less than 0.06 equity apart. Keep at most one decision per game. Label the root and both successors using 324 stratified variance-reduced trials per board, truncated after 16 plies, with variance reduction on the first eight. This structural filter approximates one tactical theme of Snake positions. It does not reproduce the reference suite distribution.
3. **C, isolate the training change.** Exclude both test sets' starting boards and all legal checker successors in both perspectives. Drop a complete triple if any member collides. For each of two seeds, select 1,024 triples without replacement and generate one shared sample of 1-ply TD targets from 3,000 fresh games with the frozen parent. Remove bank and evaluation inputs from the TD sample. Each model sees 118,784 TD rows and four copies of the 3,072 selected inputs, in identical order within a seed. Control targets for these inputs are the frozen parent's postprocessed probabilities. Expert targets come from the rollouts. Both start from the parent and take 512 MLX Adam updates with batch size 256, learning rate 4e-6, binary cross entropy and gradient clipping at 1.0. The seeds vary the TD games, sampling and order. They share the same rollout bank.
4. **D, check transfer.** Run each expert and control against the parent and each expert against its matched control. Each comparison uses its own 5,000 dice pairs at 0-ply in cubeless money games with the fixed 4L luck reference. Check for absolute luck-centering z below 3 and zero games beyond the payoff cap. Evaluate all four trained models and the parent on the held-out D decisions at 0-ply and 2-ply. Positive paired gain means that the second model reduced PR. Intervals use 4,000 bootstrap resamples of whole boards. Game intervals describe variability for fixed checkpoints. Neither interval accounts for training-seed or referee variability.

The screening target is at least +1.5 mEq per game over the parent with a positive lower 95% confidence bound, better contact choices, no general regression and moves within 200 ms. Passing a small screen would justify further [promotion checks](../../docs/evaluation-and-gates.md). Production promotion requires separate evidence.

For the latency part of D, wait for an idle M4 Pro after training, tests and compilation finish. Run the following sequence and then repeat in reverse order. Sample competing CPU work during each run. Keep every idle measurement, including any over budget.

```bash
for model in local-exports/cubeless_prob5_512_512_256_256.bin \
    local-exports/experimental/cubeless_prob5_768_768_512_256_256.bin \
    "$out"/c/{20261217,20261218}/{control,expert}.bin
do
    rust/target/release/examples/bench_match_scores "$model" --latency
done
```

Each pass warms up once, then clears the cache separately for each move and cube decision on the 20 fixed match positions at 5-away/3-away with ten threads. The budgets are 200 ms for a move and 80 ms for the cube. This test covers a fixed pool on an idle Mac.
