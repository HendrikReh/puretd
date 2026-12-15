# 5L-Wide money search on high-mobility contact boards

On 15 December 2026 the optimized Prob5Jan search kept **126 of 126** timed decisions below 200 ms on an idle M4 Pro. All ranked moves kept their exact scores. The test spans 21 difficult money positions, three fixed 5L-Wide networks and two passes. These are sample maxima on this Mac. The smallest measured margin was 5.67 ms.

## Cost of the second pass

The positions are the previously graded pre-bearoff decisions with the player on roll at least 200 pips behind. A separate diagnostic build counted the boards after within-task deduplication at the last ply of the second pass. Its instrumentation was removed for timing. The parent visited 5,347,941 boards across the 21 searches. Counting each board once per search gives 4,177,098. The 1,170,843 repeats are an upper bound on the evaluations that could be saved.

| Parent case (zero-based) | Dice | Parallel tasks | Boards | Distinct boards | Original ms | Worst optimized ms |
|---:|:---:|---:|---:|---:|---:|---:|
| 6 | 6–1 | 192 | 466,055 | 358,834 | 415.98 | 177.69 |
| 19 | 5–2 | 135 | 461,907 | 333,006 | 429.47 | 170.47 |

The previous [match optimization](RESULTS.md#5l-wide-latency-follow-up) left Prob5Jan money batches on the ordinary NEON path. Money play now uses the same ordered 32-row SME kernel for eligible wide batches. The output head, remaining rows and non-SME Macs retain the NEON path. The search keeps its filters, tie-breaks and roll reduction order.

The temporary table shared by match and money search code stores only the five clamped network outputs for a complete packed board, including the turn. Each search has its own table. Exact bearoffs take precedence and cube values are computed separately for each branch. Hash collisions can cause extra work. They cannot supply another board's probabilities.

For 5L-Wide Prob5Jan with caching enabled, the flat 2-ply search allocates 2¹⁸ entries (14 MiB) starting at 96 distinct child tasks. Even 117 tasks produced 414,766 leaf visits on one board. Match play retains the previous 256-task threshold. A one-slot collision test exercises hits surrounded by misses across three cube contexts.

## Timing and parity

The baseline used the search at `2fcc404` with the same profiling harness. We measured one baseline pass per model and two optimized passes in opposite model order. Each measurement clears the search cache and times the full streaming `Analysis2Ply` call including the first pass, on ten threads. The optimized columns pool 42 samples per model. The 95th percentile uses nearest rank.

| Model | Baseline mean ms | Baseline max ms | Baseline ≥ 200 ms | Optimized mean ms | Optimized p95 ms | Optimized max ms |
|---|---:|---:|---:|---:|---:|---:|
| Frozen 5L-Wide parent | 232.07 | 429.47 | 11 / 21 | 100.96 | 170.47 | 177.69 |
| Pre-bearoff 840101 | 268.26 | 430.92 | 15 / 21 | 117.39 | 186.03 | 187.07 |
| Pre-bearoff 840102 | 258.47 | 432.18 | 15 / 21 | 117.64 | 187.70 | 194.33 |

We waited for five quiet seconds and sampled competing CPU load every half second during each run. One attempt for 840101 crossed the preselected background-load cutoff of 160% aggregate CPU outside the benchmark. We retained its log separately and repeated the pass. Validation runs during training or compilation were used only to compare decisions.

- Both optimized passes matched the original ordering, legal-play indices, evaluation flags and raw 64-bit patterns of both scores for all 4,014 moves across the three models.
- The wider check covered 631 separate checker positions with the parent (27,654 moves) and 78 with the 4L model (3,405 moves). Every entry matched.
- The new money test passed in 179.32 and 170.50 ms for cases 6 and 19. It pins the original winners and both scores and compares every candidate against a cache-disabled search.
- The standard 20-position match tests peaked at 146.71 ms for moves and 23.71 ms for cubes with 4L, and 175.16 ms and 28.47 ms with 5L-Wide.

## Reproduce

Use the [local build and export steps](README.md) with the experimental 5L-Wide export and bearoff database. The regression test includes two boards, so it runs without the local rollout files. Run it separately on an idle M4 Pro.

```bash
cargo test --release --offline --locked --manifest-path rust/Cargo.toml -p puretd-search \
  --test phase3_2ply_parity m4_pro_10_pcore_wide_money_2ply_latency \
  -- --ignored --exact --nocapture
```

With the local pre-bearoff study available, use its 21-case `a/refs` directory and the same model for both builds. Set `profile` to a new file each time. To measure the baseline, apply only the example's profiling changes to the baseline search. Use the same command for the two expert exports.

```bash
refs=runs/pre/a/refs
profile=runs/parent-money.jsonl
model=local-exports/experimental/cubeless_prob5_768_768_512_256_256.bin
rust/target/release/examples/bench_phase6_3ply --profile-2ply --decisions "$profile" \
  --reference-dir "$refs" --model "$model" --mode prob5jan --n-checker 960 \
  --n-cube 0 --stride 1 --threads 10
```

Each JSON line records the position and cube, first-pass time in `first_ms`, total time in `ms` and the complete `ranked` array. Use an integer-preserving JSON reader. Exclude only the two timing fields when checking parity.
