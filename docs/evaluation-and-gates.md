# Evaluation, Statistical Power & Promotion Gates

**Never judge backgammon playing strength from self-play TD loss alone.** Because the network plays against itself, a stronger opponent keeps TD loss nearly flat even as playing strength jumps dramatically. Always gate checkpoints against fixed baselines, external engines, and rollout ground truth.

> **Looking for unit/parity regression suites?** See the **[Testing, Parity & QA Guide](testing-guide.md)**. Deploying a certified model into a host app? See the **[Integration & Embedding Guide](integration-guide.md)**.

## Table of Contents

1. [Local Environment Preflight](#1-local-environment-preflight)
2. [Statistical Power & M4 Pro Evaluation Speed](#2-statistical-power--m4-pro-evaluation-speed)
3. [Three-Tier Promotion Gate Protocol](#3-three-tier-promotion-gate-protocol)
4. [Ready-to-Run Apple Silicon Commands](#4-ready-to-run-apple-silicon-commands)
5. [Match-Play Validation & NeonDojo Deployment](#5-match-play-validation--neondojo-deployment)

---

## 1. Local Environment Preflight

Before running external benchmarks against GNU Backgammon `1.08.003` or Rust multi-ply H2H, verify your local setup once:

```bash
# If needed, override PATH discovery: export GNUBG_CMD=/path/to/gnubg

# 1. Verify GNUbg 1.08 weights & bearoff tables
.venv/bin/python -c "import third_party_opponents.gnubg.gnubg_eval as g; g.assert_gnubg_bearoff(); print('gnubg OK')"

# 2. 20-pair dual-replay sanity check (run once whenever a binary/evaluator changes, <20 s)
.venv/bin/python experiments/head_to_head/variance.py \
  --backend neon --game-mode cubeful-money \
  --side1 best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --side2 best_models/cubeful_money_512_512_256_256.pt \
  --reference best_models/cubeful_money_512_512_256_256.pt \
  --pairs 20 --workers 14 --chunk-pairs 2 --out logs/vr_sanity_20p.npz
```

> **Apple Silicon Threading Rule:**
> - **0-ply VR (`--backend neon` or `--backend cblas`, model-vs-model):** Runs in-process via `_ThreadedNeonRunner` sharing one `Arc<Model>` / `cblas_weights` in L2. Use `.venv/bin/python` with `--workers 14` (`4L` `neon`) or `--workers 10` (`5L+` / `cblas`).
> - **Multi-ply VR (`--backend rust`, Rust-vs-Rust):** Runs in-process via `puretd_rs.play_batch_vr(..., threads=workers)` sharing one `Arc<Model>` in L2. For mixed/external opponents (`gnubg-ext`), `variance.py` spawns worker processes, so keep `--workers 10 --rust-threads 1 --rust-cache-mb 16` to prevent process × thread oversubscription.

---

## 2. Statistical Power & M4 Pro Evaluation Speed

With luck-adjusted paired dice (`variance.py`, $\beta = 1$, fixed 4L reference net), 95% confidence interval half-widths scale as $1.96 \cdot \sigma_{\text{pair}} / \sqrt{N_{\text{pairs}}}$:

| Matchup | Measured $\sigma_{\text{pair}}$ | `5k pairs` (10k g) | `25k pairs` (50k g) | `100k pairs` (200k g) | `250k pairs` (500k g) |
|---|---:|---:|---:|---:|---:|
| **Cubeful 0p vs Baseline 0p** | `~145 mEq` | `±4.0 mEq` (~55 s `neon`) | `±1.8 mEq` (~4.5 m) | `±0.90 mEq` (~18 m) | `±0.57 mEq` (~45 m) |
| **Prob5 0p vs Baseline 0p** | `~60 mEq` | `±1.7 mEq` (~1.0 m `neon`) | `±0.74 mEq` (~5.0 m) | `±0.37 mEq` (~20 m) | `±0.24 mEq` (~50 m) |
| **Cubeful 0p vs `gnubg-ext 0p`** | `~205 mEq` | `±5.7 mEq` (~8 m) | `±2.5 mEq` (~40 m) | `±1.27 mEq` (~2.6 h) | `±0.80 mEq` (~6.5 h) |
| **Prob5 0p vs `gnubg-ext 0p`** | `~83 mEq` | `±2.3 mEq` (~8 m) | `±1.0 mEq` (~40 m) | `±0.51 mEq` (~2.6 h) | `±0.32 mEq` (~6.5 h) |
| **Cubeful 2p vs 1p/2p (`rust`)** | `~114 mEq` | `1k pairs`: **`±7.1 mEq` (~35 m)** | `3k pairs`: **`±4.1 mEq` (~1.75 h)** | — | — |
| **Prob5 2p vs 1p/2p (`rust`)** | `~57 mEq` | `1k pairs`: **`±3.5 mEq` (~23 m)** | `3k pairs`: **`±2.0 mEq` (~68 m)** | — | — |

On every VR run, check two health invariants:
- `|luck_centering.pair_z| < 3.0` (unbiased luck control variate), and
- `games_over_128 == 0` (no runaway cube explosions).

---

## 3. Three-Tier Promotion Gate Protocol

| Tier | Runtime (M4 Pro) | Tests Included | Pass Gate |
|---|---:|---|---|
| **Tier 1: Fast Screening** | **~1 min** | `5,000 pairs` (`10k` games) VR H2H vs incumbent (`--backend neon --single-pass`) | `CI_hi > 0`; advance to Tier 2 when `mean >= +3.0 mEq` (cf) or `>= +1.5 mEq` (`prob5`) |
| **Tier 2: Promotion Gate** | **~50 min** | 1. `25k pairs` VR vs incumbent (`~4.5 m`)<br>2. `25k pairs` VR vs `gnubg-ext 0-ply` (`~40 m`)<br>3. Contact + cube rollout-referee PR check at 0-ply & 2-ply (`~1 m`) | `CI_lo > 0` vs incumbent **AND** beats incumbent vs `gnubg-ext` **AND** 0-ply & 2-ply contact/cube PR hold or improve |
| **Tier 3: Grandmaster Certification** | **~4–6 h** | 1. `100k–250k pairs` pooled VR vs incumbent & `100k pairs` vs `gnubg-ext 0p`<br>2. `1k–2k pairs` **2-ply vs 2-ply** Rust VR H2H (`play-2ply`)<br>3. `prob5` match-play matrix vs `rollout_match_*`<br>4. Optional XG++ `.mat` PR (`1,000` 0-ply / `200` 2-ply games)<br>5. `BGNV v2` export + `cargo test --release` + `bench_2ply` / `bench_rollout` | 2-ply H2H `CI_lo >= 0`; `cargo test` 100% green (0-ULP determinism); `analysis-2ply <= 200 ms` (`prob5`) / `<= 450 ms` (cf); `rollout-fast <= 3.5 s` |

---

## 4. Ready-to-Run Apple Silicon Commands

```bash
# If needed, override PATH discovery: export GNUBG_CMD=/path/to/gnubg
PY_CAPI=".venv/bin/python"
PY_RUST="rust/puretd-py/.venv/bin/python"

# Tier 1 Screening — 10,000 games via 14-core NEON (~55 s cubeful)
$PY_CAPI experiments/head_to_head/variance.py \
  --backend neon --single-pass --game-mode cubeful-money \
  --side1 working_models/cand_cf.pt \
  --side2 best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --reference best_models/cubeful_money_512_512_256_256.pt \
  --pairs 5000 --workers 14 --chunk-pairs 50 --seed 20261206 \
  --metrics-log runs/eval_t1_cf/metrics.jsonl --out logs/t1_cand_vs_5l_cf.npz

# Tier 2 Promotion — 50,000 games vs incumbent (~4.5 min)
$PY_CAPI experiments/head_to_head/variance.py \
  --backend neon --single-pass --game-mode cubeful-money \
  --side1 working_models/cand_cf.pt \
  --side2 best_models/experimental/cubeful_money_768_768_256_256_256.pt \
  --reference best_models/cubeful_money_512_512_256_256.pt \
  --pairs 25000 --pair-start 5000 --workers 14 --chunk-pairs 100 --seed 20261206 \
  --metrics-log runs/eval_t2_cf/metrics.jsonl --out logs/t2_cand_vs_5l_cf.npz

# Tier 2 External Anchor — 50,000 games vs GNUbg 1.08 0-ply (~40 min)
$PY_RUST experiments/head_to_head/variance.py \
  --backend rust --single-pass --game-mode cubeful-money \
  --side1 working_models/cand_cf.pt --side2 gnubg-ext --plies 0 \
  --reference best_models/cubeful_money_512_512_256_256.pt \
  --pairs 25000 --workers 10 --rust-threads 1 --rust-cache-mb 16 --chunk-pairs 50 \
  --seed 20261206 --metrics-log runs/eval_t2_gnubg/metrics.jsonl --out logs/t2_cand_vs_gnubg0.npz

# Tier 3 — 2-Ply Search Transfer Check (1,000 pairs, ~35–40 min)
$PY_RUST experiments/head_to_head/variance.py \
  --backend rust --single-pass --game-mode cubeful-money \
  --side1 working_models/cand_cf.pt --plies1 2 --rust-preset play-2ply \
  --side2 best_models/experimental/cubeful_money_768_768_256_256_256.pt --plies2 2 --rust-preset play-2ply \
  --reference best_models/cubeful_money_512_512_256_256.pt \
  --pairs 1000 --workers 10 --rust-threads 1 --rust-cache-mb 16 --chunk-pairs 10 \
  --seed 20261206 --metrics-log runs/eval_t3_2ply/metrics.jsonl --out logs/t3_cand_vs_5l_2ply.npz

# Pool disjoint Tier 2 + Tier 3 chunks into a single CI
$PY_CAPI experiments/head_to_head/variance.py --summarize logs/t2_cand_vs_5l_cf.npz logs/t3_cand_vs_5l_cf_p2.npz
```

### Optional XG++ Performance Rating Export

```bash
# 1,000 self-play .mat games at 0-ply (use 200 games at analysis-2ply)
.venv/bin/python play_models.py --game-mode cubeful-money --jacoby --c-api-backend neon \
  --model1 working_models/cand_cf.pt --model2 working_models/cand_cf.pt \
  --games 1000 --save-games logs/xg_mat_0ply

# After Batch Analyze in XG2 (XG++), score the exported tab-separated .txt file
.venv/bin/python tools/analyze_xg_results.py logs/xg_export.txt --rows-per-game 2
```

---

## 5. Match-Play Validation & NeonDojo Deployment

1. **Export `BGNV v2` weights & verify Rust parity + M4 Pro latency:**
   ```bash
   python3 tools/export_bgnv_stdlib.py working_models/cand_cf.pt local-exports/cand_cf.bin
   cargo test --release --manifest-path rust/Cargo.toml
   cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_2ply
   cargo run --release --manifest-path rust/Cargo.toml -p puretd-search --example bench_rollout
   ```
2. **Validate `prob5` match play:** Run `cargo test --release --manifest-path rust/Cargo.toml --test phase4_match_parity --test match_math_tests` to verify DMP (`1a-1a`), Crawford, post-Crawford (`2a-1a`), gammon-go/save, and dead-cube behavior.
3. **Ship to NeonDojo:** Copy the certified `.bin` files + `local-exports/bg_bearoff_c.bin` into NeonDojo's `local-data/puretd/` directory. Upgraded `4L [512,512,256,256]` weights drop directly into `cubeful_money_512_512_256_256.bin` and `cubeless_prob5_512_512_256_256.bin`; shipping a `5L` / `5L-wide` flagship only requires updating the two filename constants in NeonDojo's PureTD engine adapter.
