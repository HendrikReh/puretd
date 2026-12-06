//! Deterministic per-trial RNG, `36 × 36` quasi-random opening stratification,
//! and exact fixed-order rollout statistics (`mean`, `±SE`, paired diff `±SE`, VR factor).

use std::cell::Cell;

/// Number of ordered dice outcomes `(d1, d2) ∈ {1..6}²`.
pub const ORDERED_ROLLS: usize = 36;

/// Full 2-ply quasi-random stratum size (`36 × 36 = 1,296` trials).
pub const STRATUM_TRIALS: u32 = 1_296;

/// Largest multiple of 36 strictly below `2^64` for zero-modulo-bias rejection sampling.
/// Every residue in `0..36` occurs identically `512_409_557_603_043_100` times in `0..ROLL36_LIMIT`.
const ROLL36_LIMIT: u64 = u64::MAX - (u64::MAX % (ORDERED_ROLLS as u64));

/// Convert an ordered roll index `0..36` into `(d1, d2)` in `1..=6`.
#[inline]
pub fn ordered_roll_to_dice(idx: u8) -> (i32, i32) {
    let i = (idx as i32) % 36;
    ((i / 6) + 1, (i % 6) + 1)
}

/// Bijective SplitMix64 finalizer.
#[inline]
fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Advance a SplitMix64 state and return the mixed `u64`.
#[inline]
fn splitmix64_step(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    splitmix64_mix(*state)
}

/// Unbiased uniform integer in `0..bound` from SplitMix64 using rejection sampling.
#[inline]
fn splitmix64_bounded(state: &mut u64, bound: u64) -> usize {
    debug_assert!(bound > 0);
    let limit = u64::MAX - (u64::MAX % bound);
    loop {
        let x = splitmix64_step(state);
        if x < limit {
            return (x % bound) as usize;
        }
    }
}

/// Generate a uniform deterministic permutation of `0..36` via Fisher-Yates.
fn fisher_yates_36(state: &mut u64) -> [u8; ORDERED_ROLLS] {
    let mut perm = [0u8; ORDERED_ROLLS];
    for (i, slot) in perm.iter_mut().enumerate() {
        *slot = i as u8;
    }
    for i in (1..ORDERED_ROLLS).rev() {
        let j = splitmix64_bounded(state, (i + 1) as u64);
        perm.swap(i, j);
    }
    perm
}

#[derive(Clone, Copy)]
struct CachedStratum {
    valid: bool,
    seed: u64,
    stratum: u32,
    perm0: [u8; ORDERED_ROLLS],
    perm1: [u8; ORDERED_ROLLS],
    perm_shift: [u8; ORDERED_ROLLS],
}

impl CachedStratum {
    const EMPTY: Self = Self {
        valid: false,
        seed: 0,
        stratum: 0,
        perm0: [0; ORDERED_ROLLS],
        perm1: [0; ORDERED_ROLLS],
        perm_shift: [0; ORDERED_ROLLS],
    };

    #[inline]
    fn build(seed: u64, stratum: u32) -> Self {
        // Domain-separated SplitMix64 seed for (seed, stratum).
        let mut sm = splitmix64_mix(seed ^ 0x94D0_49BB_1331_11EB)
            ^ splitmix64_mix((stratum as u64).wrapping_add(0xBF58_476D_1CE4_E5B9));
        let perm0 = fisher_yates_36(&mut sm);
        let perm1 = fisher_yates_36(&mut sm);
        let perm_shift = fisher_yates_36(&mut sm);
        Self {
            valid: true,
            seed,
            stratum,
            perm0,
            perm1,
            perm_shift,
        }
    }
}

/// Compute balanced `(ply0_roll, ply1_roll)` for `(seed, trial_index)`.
///
/// Within each 1,296-trial stratum `stratum = trial_index / 1296`:
/// - `block = (trial_index % 1296) / 36` in `0..36`
/// - `offset = (trial_index % 1296) % 36` in `0..36`
/// - `ply0_roll = perm0[offset]` covers all 36 ply-0 rolls once per 36-trial sub-block.
/// - `ply1_roll = perm1[(offset + perm_shift[block]) % 36]` covers all 36 ply-1 rolls
///   once per 36-trial sub-block AND covers all `36 × 36 = 1,296` ordered pairs once per stratum.
///
/// Caches the 3 Fisher-Yates permutations per `(seed, stratum)` in thread-local storage
/// so repeated trials in the same stratum avoid recomputing 105 SplitMix64 steps per trial.
#[inline]
fn stratified_opening_rolls(seed: u64, trial_index: u32) -> (u8, u8) {
    thread_local! {
        static LAST_STRATUM: Cell<CachedStratum> = const { Cell::new(CachedStratum::EMPTY) };
    }

    let stratum = trial_index / STRATUM_TRIALS;
    let pos = (trial_index % STRATUM_TRIALS) as usize;
    let block = pos / ORDERED_ROLLS;
    let offset = pos % ORDERED_ROLLS;

    LAST_STRATUM.with(|cell| {
        let mut cached = cell.get();
        if !cached.valid || cached.seed != seed || cached.stratum != stratum {
            cached = CachedStratum::build(seed, stratum);
            cell.set(cached);
        }
        let ply0_roll = cached.perm0[offset];
        let ply1_idx = (offset + cached.perm_shift[block] as usize) % ORDERED_ROLLS;
        let ply1_roll = cached.perm1[ply1_idx];
        (ply0_roll, ply1_roll)
    })
}

/// Deterministic per-trial dice stream seeded strictly by `(seed, trial_index)`.
///
/// Guarantees bit-identical trial outcomes across 1 vs 14 threads regardless of
/// worker scheduling. Uses SplitMix64-seeded Xoshiro256** with rejection sampling
/// (`x < u64::MAX - u64::MAX % 36`) for zero modulo bias on random plies.
///
/// When `stratified == true`:
/// - Every complete 36-trial sub-block covers all 36 ordered ply-0 rolls AND all
///   36 ordered ply-1 rolls exactly once.
/// - Every complete 1,296-trial stratum covers all `36 × 36` ordered `(ply0, ply1)` pairs
///   exactly once in a balanced, seed-permuted order.
#[derive(Debug, Clone)]
pub struct TrialDiceStream {
    s: [u64; 4],
    ply: u32,
    stratified: bool,
    ply0_roll: u8,
    ply1_roll: u8,
}

impl TrialDiceStream {
    /// Create a deterministic dice stream for `(seed, trial_index)`.
    pub fn new(seed: u64, trial_index: u32, stratified: bool) -> Self {
        // Domain-separated SplitMix64 mixing of (seed, trial_index) to seed Xoshiro256**.
        // Four consecutive bijective SplitMix64 outputs are guaranteed non-all-zero.
        let mut sm = splitmix64_mix(seed ^ 0xA076_1D64_78BD_642F)
            ^ splitmix64_mix((trial_index as u64).wrapping_add(0xE703_7ED1_A0B4_28DB));
        let s = [
            splitmix64_step(&mut sm),
            splitmix64_step(&mut sm),
            splitmix64_step(&mut sm),
            splitmix64_step(&mut sm),
        ];
        let (ply0_roll, ply1_roll) = if stratified {
            stratified_opening_rolls(seed, trial_index)
        } else {
            (0, 0)
        };
        Self {
            s,
            ply: 0,
            stratified,
            ply0_roll,
            ply1_roll,
        }
    }

    /// Draw the next ordered roll index in `0..36` with zero modulo bias.
    #[inline]
    pub fn next_roll_index(&mut self) -> u8 {
        let p = self.ply;
        self.ply = self.ply.saturating_add(1);
        if self.stratified && p == 0 {
            return self.ply0_roll;
        }
        if self.stratified && p == 1 {
            return self.ply1_roll;
        }
        loop {
            let x = self.next_u64();
            if x < ROLL36_LIMIT {
                return (x % (ORDERED_ROLLS as u64)) as u8;
            }
        }
    }

    /// Draw the next ordered dice roll `(d1, d2)` in `1..=6`.
    #[inline]
    pub fn next_dice(&mut self) -> (i32, i32) {
        ordered_roll_to_dice(self.next_roll_index())
    }

    /// Raw deterministic `u64` step (Xoshiro256**).
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;

        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];

        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);

        result
    }
}

/// Outcome of a single rollout trial for one candidate (root player's view).
#[derive(Debug, Clone, Copy, Default)]
pub struct TrialOutcome {
    /// Variance-reduced payoff (equity in money play, MWC in match play).
    pub value: f64,
    /// Unadjusted raw payoff (for measuring empirical VR factor).
    pub raw_value: f64,
    /// 5-outcome breakdown `[p_w, p_wg, p_wbg, p_lg, p_lbg]` (exact 0/1 at terminal or
    /// leaf/bearoff probabilities at truncation/short-circuit).
    pub probs5: [f64; 5],
    /// Number of plies actually rolled in this trial.
    pub plies_played: u16,
}

/// Summary statistics for a single candidate across `trials` completed trials.
#[derive(Debug, Clone, Copy, Default)]
pub struct CandidateRolloutStats {
    pub trials: u32,
    pub mean: f64,
    pub std_err: f64,
    pub raw_mean: f64,
    pub raw_std_err: f64,
    /// Empirical variance reduction ratio `raw_var / vr_var` (`1.0` when `vr_plies == 0`).
    pub vr_factor: f64,
    /// Mean difference `self.mean - best.mean` (`0.0` for the leading candidate).
    pub diff_vs_best: f64,
    /// Paired standard error of `self - best` exploiting common random dice (`0.0` for leader).
    pub diff_std_err: f64,
    /// Mean 5-outcome probabilities across trials.
    pub probs5_mean: [f64; 5],
    /// Mean plies played per trial.
    pub mean_plies: f64,
}

/// Fixed-order exact `f64` accumulator across `n_candidates` sharing common random dice.
///
/// Uses numerically stable online Welford updates for means, variances, and the full
/// co-moment matrix `cross_m2[i * n + j]` so paired difference standard errors remain
/// accurate to machine precision even under `100×` variance reduction.
#[derive(Debug, Clone)]
pub struct RolloutAccumulator {
    n_candidates: usize,
    trials: u32,
    mean: Vec<f64>,
    m2: Vec<f64>,
    raw_mean: Vec<f64>,
    raw_m2: Vec<f64>,
    probs5_sum: Vec<[f64; 5]>,
    plies_sum: Vec<u64>,
    /// Co-moment matrix `cross_m2[i * n + j] = sum_t (val[t][i] - mean[i]) * (val[t][j] - mean[j])`.
    cross_m2: Vec<f64>,
    /// Pre-allocated scratch buffers so `push_trial` performs zero heap allocations.
    delta_scratch: Vec<f64>,
    delta2_scratch: Vec<f64>,
}

impl RolloutAccumulator {
    pub fn new(n_candidates: usize) -> Self {
        Self {
            n_candidates,
            trials: 0,
            mean: vec![0.0; n_candidates],
            m2: vec![0.0; n_candidates],
            raw_mean: vec![0.0; n_candidates],
            raw_m2: vec![0.0; n_candidates],
            probs5_sum: vec![[0.0; 5]; n_candidates],
            plies_sum: vec![0; n_candidates],
            cross_m2: vec![0.0; n_candidates * n_candidates],
            delta_scratch: vec![0.0; n_candidates],
            delta2_scratch: vec![0.0; n_candidates],
        }
    }

    pub fn n_candidates(&self) -> usize {
        self.n_candidates
    }

    pub fn trials(&self) -> u32 {
        self.trials
    }

    /// Push one common-dice trial (`outcomes.len() == self.n_candidates`) in strict trial order.
    pub fn push_trial(&mut self, outcomes: &[TrialOutcome]) {
        assert_eq!(outcomes.len(), self.n_candidates);
        self.trials += 1;
        let n = self.trials as f64;

        for (i, o) in outcomes.iter().enumerate() {
            let x = o.value;
            let delta = x - self.mean[i];
            let new_mean = self.mean[i] + delta / n;
            let delta2 = x - new_mean;
            self.mean[i] = new_mean;
            self.m2[i] += delta * delta2;
            self.delta_scratch[i] = delta;
            self.delta2_scratch[i] = delta2;

            let rx = o.raw_value;
            let r_delta = rx - self.raw_mean[i];
            let new_raw_mean = self.raw_mean[i] + r_delta / n;
            let r_delta2 = rx - new_raw_mean;
            self.raw_mean[i] = new_raw_mean;
            self.raw_m2[i] += r_delta * r_delta2;

            for k in 0..5 {
                self.probs5_sum[i][k] += o.probs5[k];
            }
            self.plies_sum[i] += o.plies_played as u64;
        }

        let n_cands = self.n_candidates;
        for i in 0..n_cands {
            let di = self.delta_scratch[i];
            let row = i * n_cands;
            for j in 0..n_cands {
                self.cross_m2[row + j] += di * self.delta2_scratch[j];
            }
        }
    }

    /// Compute per-candidate statistics and paired SE vs the current leader.
    pub fn snapshot(&self) -> Vec<CandidateRolloutStats> {
        if self.n_candidates == 0 {
            return Vec::new();
        }

        if self.trials == 0 {
            return vec![
                CandidateRolloutStats {
                    vr_factor: 1.0,
                    ..CandidateRolloutStats::default()
                };
                self.n_candidates
            ];
        }

        // Leader is the candidate with highest mean; deterministic tie-break: lowest index.
        let mut best_idx = 0usize;
        let mut best_mean = self.mean[0];
        for (i, &m) in self.mean.iter().enumerate().skip(1) {
            if m > best_mean {
                best_mean = m;
                best_idx = i;
            }
        }

        let n = self.trials as f64;
        let mut out = Vec::with_capacity(self.n_candidates);

        for i in 0..self.n_candidates {
            let mut probs5_mean = [0.0; 5];
            for (dst, &sum) in probs5_mean.iter_mut().zip(self.probs5_sum[i].iter()) {
                *dst = sum / n;
            }
            let mean_plies = (self.plies_sum[i] as f64) / n;
            let diff_vs_best = if i == best_idx {
                0.0
            } else {
                self.mean[i] - best_mean
            };

            let (std_err, raw_std_err, vr_factor, diff_std_err) = if self.trials <= 1 {
                (0.0, 0.0, 1.0, 0.0)
            } else {
                let nm1 = (self.trials - 1) as f64;
                let var = (self.m2[i] / nm1).max(0.0);
                let std_err = (var / n).sqrt();
                let raw_var = (self.raw_m2[i] / nm1).max(0.0);
                let raw_std_err = (raw_var / n).sqrt();
                let vr_factor = if var > 1e-18 && raw_var > 0.0 {
                    raw_var / var
                } else {
                    1.0
                };
                let diff_var = if i == best_idx {
                    0.0
                } else {
                    let cov = self.cross_m2[i * self.n_candidates + best_idx];
                    ((self.m2[i] + self.m2[best_idx] - 2.0 * cov) / nm1).max(0.0)
                };
                let diff_std_err = (diff_var / n).sqrt();
                (std_err, raw_std_err, vr_factor, diff_std_err)
            };

            out.push(CandidateRolloutStats {
                trials: self.trials,
                mean: self.mean[i],
                std_err,
                raw_mean: self.raw_mean[i],
                raw_std_err,
                vr_factor,
                diff_vs_best,
                diff_std_err,
                probs5_mean,
                mean_plies,
            });
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dice_to_ordered_roll(d: (i32, i32)) -> usize {
        assert!((1..=6).contains(&d.0), "d1 out of range: {}", d.0);
        assert!((1..=6).contains(&d.1), "d2 out of range: {}", d.1);
        ((d.0 - 1) * 6 + (d.1 - 1)) as usize
    }

    #[test]
    fn ordered_roll_to_dice_is_bijection() {
        let mut seen = [false; ORDERED_ROLLS];
        for idx in 0..ORDERED_ROLLS {
            let d = ordered_roll_to_dice(idx as u8);
            let back = dice_to_ordered_roll(d);
            assert_eq!(back, idx);
            assert!(!seen[back]);
            seen[back] = true;
        }
        assert!(seen.iter().all(|&s| s));
    }

    #[test]
    fn roll36_limit_eliminates_modulo_bias() {
        assert_eq!(ROLL36_LIMIT % (ORDERED_ROLLS as u64), 0);
        assert_eq!(ROLL36_LIMIT, u64::MAX - (u64::MAX % 36));
        assert_eq!(u64::MAX - ROLL36_LIMIT, 15);
    }

    #[test]
    fn stratified_36_subblocks_cover_all_ply0_and_ply1_rolls() {
        let seeds = [0u64, 1, 42, 0xDEAD_BEEF_CAFE_BABE, u64::MAX];
        for &seed in &seeds {
            for stratum in 0..3u32 {
                for block in 0..36u32 {
                    let mut seen_ply0 = [0u32; ORDERED_ROLLS];
                    let mut seen_ply1 = [0u32; ORDERED_ROLLS];
                    let base = stratum * STRATUM_TRIALS + block * (ORDERED_ROLLS as u32);
                    for offset in 0..(ORDERED_ROLLS as u32) {
                        let mut rng = TrialDiceStream::new(seed, base + offset, true);
                        let r0 = dice_to_ordered_roll(rng.next_dice());
                        let r1 = dice_to_ordered_roll(rng.next_dice());
                        seen_ply0[r0] += 1;
                        seen_ply1[r1] += 1;
                    }
                    assert!(
                        seen_ply0.iter().all(|&c| c == 1),
                        "seed={seed} stratum={stratum} block={block} ply0 counts={seen_ply0:?}"
                    );
                    assert!(
                        seen_ply1.iter().all(|&c| c == 1),
                        "seed={seed} stratum={stratum} block={block} ply1 counts={seen_ply1:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn stratified_1296_strata_cover_all_ordered_pairs_once() {
        let seeds = [0u64, 7, 123_456_789, 0xFEDC_BA98_7654_3210];
        for &seed in &seeds {
            let mut stratum_signatures = Vec::new();
            for stratum in 0..3u32 {
                let mut seen_pairs = [0u32; STRATUM_TRIALS as usize];
                let mut sig = Vec::with_capacity(36);
                let base = stratum * STRATUM_TRIALS;
                for pos in 0..STRATUM_TRIALS {
                    let mut rng = TrialDiceStream::new(seed, base + pos, true);
                    let r0 = dice_to_ordered_roll(rng.next_dice());
                    let r1 = dice_to_ordered_roll(rng.next_dice());
                    seen_pairs[r0 * ORDERED_ROLLS + r1] += 1;
                    if pos < 36 {
                        sig.push((r0 as u8, r1 as u8));
                    }
                }
                assert!(
                    seen_pairs.iter().all(|&c| c == 1),
                    "seed={seed} stratum={stratum} did not cover all 1,296 pairs exactly once"
                );
                stratum_signatures.push(sig);
            }
            assert_ne!(stratum_signatures[0], stratum_signatures[1]);
            assert_ne!(stratum_signatures[1], stratum_signatures[2]);
            assert_ne!(stratum_signatures[0], stratum_signatures[2]);
        }

        // Different seeds produce distinct stratum-0 orderings.
        let s0: Vec<_> = (0..36)
            .map(|i| {
                let mut r = TrialDiceStream::new(11, i, true);
                (r.next_dice(), r.next_dice())
            })
            .collect();
        let s1: Vec<_> = (0..36)
            .map(|i| {
                let mut r = TrialDiceStream::new(12, i, true);
                (r.next_dice(), r.next_dice())
            })
            .collect();
        assert_ne!(s0, s1);
    }

    #[test]
    fn stream_is_bit_deterministic_and_independent_across_trials() {
        for &stratified in &[false, true] {
            let mut a = TrialDiceStream::new(0x1234_5678_9ABC_DEF0, 777, stratified);
            let mut b = TrialDiceStream::new(0x1234_5678_9ABC_DEF0, 777, stratified);
            for _ in 0..128 {
                assert_eq!(a.next_dice(), b.next_dice());
            }
            for _ in 0..64 {
                assert_eq!(a.next_u64(), b.next_u64());
            }
        }

        // Independent streams across trial indices on plies >= 2.
        let mut traces = Vec::with_capacity(256);
        for i in 0..256u32 {
            let mut rng = TrialDiceStream::new(999, i, true);
            let _ = rng.next_dice(); // ply 0
            let _ = rng.next_dice(); // ply 1
            let mut trace = [(0i32, 0i32); 8];
            for slot in &mut trace {
                *slot = rng.next_dice();
            }
            traces.push(trace);
        }
        traces.sort_unstable();
        traces.dedup();
        assert_eq!(
            traces.len(),
            256,
            "expected distinct ply>=2 streams per trial"
        );

        // Unstratified streams also vary by seed and trial index.
        let mut r_a = TrialDiceStream::new(1, 0, false);
        let mut r_b = TrialDiceStream::new(2, 0, false);
        let seq_a: Vec<_> = (0..16).map(|_| r_a.next_u64()).collect();
        let seq_b: Vec<_> = (0..16).map(|_| r_b.next_u64()).collect();
        assert_ne!(seq_a, seq_b);
    }

    #[test]
    fn ply2_plus_uniformity_and_pair_independence_chi_square() {
        // 360,000 draws => expected 10,000 per ordered roll.
        let mut counts = [0u64; ORDERED_ROLLS];
        let mut pair_counts = [0u64; STRATUM_TRIALS as usize];
        let n_trials = 36_000u32;
        let plies_per_trial = 10usize; // 360,000 draws total

        for i in 0..n_trials {
            let mut rng = TrialDiceStream::new(0x5EED_C0DE_1234_5678, i, true);
            let _ = rng.next_dice(); // ply 0 (stratified)
            let _ = rng.next_dice(); // ply 1 (stratified)
            let p2 = dice_to_ordered_roll(rng.next_dice());
            let p3 = dice_to_ordered_roll(rng.next_dice());
            counts[p2] += 1;
            counts[p3] += 1;
            pair_counts[p2 * ORDERED_ROLLS + p3] += 1;
            for _ in 2..plies_per_trial {
                let r = dice_to_ordered_roll(rng.next_dice());
                counts[r] += 1;
            }
        }

        let expected = ((n_trials as usize) * plies_per_trial) as f64 / (ORDERED_ROLLS as f64);
        let chi2: f64 = counts
            .iter()
            .map(|&c| {
                let diff = (c as f64) - expected;
                diff * diff / expected
            })
            .sum();
        // df = 35: mean = 35, p < 1e-4 threshold is ~70.8.
        assert!(
            chi2 < 75.0,
            "ply>=2 marginal chi2={chi2:.2} too large (counts={counts:?})"
        );

        let pair_expected = (n_trials as f64) / (STRATUM_TRIALS as f64);
        let pair_chi2: f64 = pair_counts
            .iter()
            .map(|&c| {
                let diff = (c as f64) - pair_expected;
                diff * diff / pair_expected
            })
            .sum();
        // df = 1295: mean = 1295, std ~ 50.9, 5-sigma upper bound ~ 1550.
        assert!(
            pair_chi2 < 1550.0,
            "ply2-ply3 pair chi2={pair_chi2:.2} too large"
        );
    }

    fn brute_force_snapshot(trials: &[Vec<TrialOutcome>]) -> Vec<CandidateRolloutStats> {
        let n_trials = trials.len();
        let n_cands = trials[0].len();
        let nf = n_trials as f64;
        let nm1 = (n_trials - 1) as f64;

        let mut means = vec![0.0; n_cands];
        let mut raw_means = vec![0.0; n_cands];
        let mut probs5_means = vec![[0.0; 5]; n_cands];
        let mut mean_plies = vec![0.0; n_cands];

        for row in trials {
            for (i, o) in row.iter().enumerate() {
                means[i] += o.value;
                raw_means[i] += o.raw_value;
                for k in 0..5 {
                    probs5_means[i][k] += o.probs5[k];
                }
                mean_plies[i] += o.plies_played as f64;
            }
        }
        for i in 0..n_cands {
            means[i] /= nf;
            raw_means[i] /= nf;
            for p in &mut probs5_means[i] {
                *p /= nf;
            }
            mean_plies[i] /= nf;
        }

        let mut best_idx = 0usize;
        for i in 1..n_cands {
            if means[i] > means[best_idx] {
                best_idx = i;
            }
        }

        let mut out = Vec::with_capacity(n_cands);
        for i in 0..n_cands {
            let var = trials
                .iter()
                .map(|r| {
                    let d = r[i].value - means[i];
                    d * d
                })
                .sum::<f64>()
                / nm1;
            let raw_var = trials
                .iter()
                .map(|r| {
                    let d = r[i].raw_value - raw_means[i];
                    d * d
                })
                .sum::<f64>()
                / nm1;
            let std_err = (var / nf).sqrt();
            let raw_std_err = (raw_var / nf).sqrt();
            let vr_factor = if var > 1e-18 && raw_var > 0.0 {
                raw_var / var
            } else {
                1.0
            };
            let diff_vs_best = if i == best_idx {
                0.0
            } else {
                means[i] - means[best_idx]
            };
            let diff_var = if i == best_idx {
                0.0
            } else {
                let d_mean = means[i] - means[best_idx];
                trials
                    .iter()
                    .map(|r| {
                        let d = (r[i].value - r[best_idx].value) - d_mean;
                        d * d
                    })
                    .sum::<f64>()
                    / nm1
            };
            let diff_std_err = (diff_var / nf).sqrt();

            out.push(CandidateRolloutStats {
                trials: n_trials as u32,
                mean: means[i],
                std_err,
                raw_mean: raw_means[i],
                raw_std_err,
                vr_factor,
                diff_vs_best,
                diff_std_err,
                probs5_mean: probs5_means[i],
                mean_plies: mean_plies[i],
            });
        }
        out
    }

    fn u64_to_unit_f64(x: u64) -> f64 {
        // Uniform in [-1.0, 1.0)
        let u = ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        2.0 * u - 1.0
    }

    #[test]
    fn accumulator_matches_two_pass_bruteforce_within_1e12() {
        let n_cands = 5usize;
        let n_trials = 2_000usize;
        let mut rng = TrialDiceStream::new(0xCAFE_BABE, 0, false);
        let mut acc = RolloutAccumulator::new(n_cands);
        let mut history = Vec::with_capacity(n_trials);

        let true_means = [0.12, 0.35, -0.08, 0.34, 0.01];
        for t in 0..n_trials {
            let shared_luck = u64_to_unit_f64(rng.next_u64());
            let mut row = Vec::with_capacity(n_cands);
            for (i, &mu) in true_means.iter().enumerate() {
                let eps = 0.08 * u64_to_unit_f64(rng.next_u64());
                let vr_val = mu + 0.05 * shared_luck + eps;
                let raw_val = vr_val + 0.95 * shared_luck + 0.3 * u64_to_unit_f64(rng.next_u64());
                let pw = (0.5 + 0.25 * vr_val).clamp(0.0, 1.0);
                row.push(TrialOutcome {
                    value: vr_val,
                    raw_value: raw_val,
                    probs5: [
                        pw,
                        0.15 * pw,
                        0.01 * pw,
                        0.1 * (1.0 - pw),
                        0.005 * (1.0 - pw),
                    ],
                    plies_played: ((t + i * 3) % 40 + 1) as u16,
                });
            }
            acc.push_trial(&row);
            history.push(row);
        }

        assert_eq!(acc.n_candidates(), n_cands);
        assert_eq!(acc.trials(), n_trials as u32);

        let got = acc.snapshot();
        let expected = brute_force_snapshot(&history);
        assert_eq!(got.len(), expected.len());

        for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            assert_eq!(g.trials, e.trials);
            assert!(
                (g.mean - e.mean).abs() < 1e-12,
                "cand {i}: mean {} vs {}",
                g.mean,
                e.mean
            );
            assert!(
                (g.std_err - e.std_err).abs() < 1e-12,
                "cand {i}: std_err {} vs {}",
                g.std_err,
                e.std_err
            );
            assert!(
                (g.raw_mean - e.raw_mean).abs() < 1e-12,
                "cand {i}: raw_mean {} vs {}",
                g.raw_mean,
                e.raw_mean
            );
            assert!(
                (g.raw_std_err - e.raw_std_err).abs() < 1e-12,
                "cand {i}: raw_std_err {} vs {}",
                g.raw_std_err,
                e.raw_std_err
            );
            assert!(
                (g.vr_factor - e.vr_factor).abs() < 1e-10,
                "cand {i}: vr_factor {} vs {}",
                g.vr_factor,
                e.vr_factor
            );
            assert!(
                (g.diff_vs_best - e.diff_vs_best).abs() < 1e-12,
                "cand {i}: diff_vs_best {} vs {}",
                g.diff_vs_best,
                e.diff_vs_best
            );
            assert!(
                (g.diff_std_err - e.diff_std_err).abs() < 1e-12,
                "cand {i}: diff_std_err {} vs {}",
                g.diff_std_err,
                e.diff_std_err
            );
            for k in 0..5 {
                assert!(
                    (g.probs5_mean[k] - e.probs5_mean[k]).abs() < 1e-12,
                    "cand {i} k={k}: probs5_mean {} vs {}",
                    g.probs5_mean[k],
                    e.probs5_mean[k]
                );
            }
            assert!(
                (g.mean_plies - e.mean_plies).abs() < 1e-12,
                "cand {i}: mean_plies {} vs {}",
                g.mean_plies,
                e.mean_plies
            );
        }
    }

    #[test]
    fn accumulator_high_correlation_common_dice_and_100x_vr() {
        let n_trials = 1_296usize;
        let mut rng = TrialDiceStream::new(0x1357_2468, 3, false);
        let mut acc = RolloutAccumulator::new(3);
        let mut history = Vec::with_capacity(n_trials);

        // Large mean shift + 100x VR + very strong common-dice correlation.
        for _ in 0..n_trials {
            let shared = u64_to_unit_f64(rng.next_u64());
            let raw_noise = 10.0 * u64_to_unit_f64(rng.next_u64());
            let v0 = 1_000.0 + shared;
            let v1 = 1_000.0 + shared - 0.02 + 1e-3 * u64_to_unit_f64(rng.next_u64());
            let v2 = 1_000.0 + shared - 0.05 + 2e-3 * u64_to_unit_f64(rng.next_u64());
            let row = vec![
                TrialOutcome {
                    value: v0,
                    raw_value: v0 + raw_noise,
                    probs5: [0.6, 0.2, 0.01, 0.1, 0.005],
                    plies_played: 12,
                },
                TrialOutcome {
                    value: v1,
                    raw_value: v1 + raw_noise,
                    probs5: [0.59, 0.19, 0.01, 0.1, 0.005],
                    plies_played: 12,
                },
                TrialOutcome {
                    value: v2,
                    raw_value: v2 + raw_noise,
                    probs5: [0.57, 0.18, 0.01, 0.11, 0.005],
                    plies_played: 12,
                },
            ];
            acc.push_trial(&row);
            history.push(row);
        }

        let got = acc.snapshot();
        let expected = brute_force_snapshot(&history);

        // Candidate 0 leads; candidates 1 and 2 have diff_std_err << std_err.
        assert_eq!(got[0].diff_vs_best, 0.0);
        assert_eq!(got[0].diff_std_err, 0.0);
        assert!(
            got[1].diff_std_err < got[1].std_err * 0.01,
            "expected diff_std_err ({}) << std_err ({})",
            got[1].diff_std_err,
            got[1].std_err
        );
        assert!(
            got[0].vr_factor > 90.0,
            "expected >90x VR, got {}",
            got[0].vr_factor
        );

        for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            assert!((g.mean - e.mean).abs() < 1e-11, "cand {i} mean mismatch");
            assert!(
                (g.std_err - e.std_err).abs() < 1e-12,
                "cand {i} std_err mismatch: {} vs {}",
                g.std_err,
                e.std_err
            );
            assert!(
                (g.diff_std_err - e.diff_std_err).abs() < 1e-11,
                "cand {i} diff_std_err mismatch: {} vs {}",
                g.diff_std_err,
                e.diff_std_err
            );
            assert!(
                (g.vr_factor - e.vr_factor).abs() < 1e-9,
                "cand {i} vr_factor mismatch: {} vs {}",
                g.vr_factor,
                e.vr_factor
            );
        }
    }

    #[test]
    fn accumulator_edge_cases() {
        // 0 candidates.
        let mut empty = RolloutAccumulator::new(0);
        assert!(empty.snapshot().is_empty());
        empty.push_trial(&[]);
        assert_eq!(empty.trials(), 1);
        assert!(empty.snapshot().is_empty());

        // 0 trials.
        let acc0 = RolloutAccumulator::new(2);
        let s0 = acc0.snapshot();
        assert_eq!(s0.len(), 2);
        for st in &s0 {
            assert_eq!(st.trials, 0);
            assert_eq!(st.mean, 0.0);
            assert_eq!(st.std_err, 0.0);
            assert_eq!(st.raw_std_err, 0.0);
            assert_eq!(st.diff_std_err, 0.0);
            assert_eq!(st.vr_factor, 1.0);
        }

        // 1 trial: SEs are 0.0, vr_factor is 1.0, diff_vs_best populated.
        let mut acc1 = RolloutAccumulator::new(2);
        acc1.push_trial(&[
            TrialOutcome {
                value: 0.25,
                raw_value: 1.0,
                probs5: [0.6, 0.2, 0.0, 0.1, 0.0],
                plies_played: 10,
            },
            TrialOutcome {
                value: 0.5,
                raw_value: 1.0,
                probs5: [0.7, 0.3, 0.0, 0.05, 0.0],
                plies_played: 8,
            },
        ]);
        let s1 = acc1.snapshot();
        assert_eq!(s1[0].trials, 1);
        assert_eq!(s1[0].std_err, 0.0);
        assert_eq!(s1[0].raw_std_err, 0.0);
        assert_eq!(s1[0].diff_std_err, 0.0);
        assert_eq!(s1[0].vr_factor, 1.0);
        assert!((s1[0].diff_vs_best - (-0.25)).abs() < 1e-15);
        assert_eq!(s1[1].diff_vs_best, 0.0);
        assert_eq!(s1[1].mean_plies, 8.0);

        // Constant values (var == 0) + exact tie-break picks lowest index.
        let mut acc_const = RolloutAccumulator::new(3);
        for _ in 0..100 {
            acc_const.push_trial(&[
                TrialOutcome {
                    value: 0.42,
                    raw_value: 0.42,
                    probs5: [0.5, 0.0, 0.0, 0.0, 0.0],
                    plies_played: 6,
                },
                TrialOutcome {
                    value: 0.42,
                    raw_value: 0.42,
                    probs5: [0.5, 0.0, 0.0, 0.0, 0.0],
                    plies_played: 6,
                },
                TrialOutcome {
                    value: 0.12,
                    raw_value: 0.12,
                    probs5: [0.4, 0.0, 0.0, 0.0, 0.0],
                    plies_played: 6,
                },
            ]);
        }
        let sc = acc_const.snapshot();
        for st in &sc {
            assert_eq!(st.std_err, 0.0);
            assert_eq!(st.raw_std_err, 0.0);
            assert_eq!(st.diff_std_err, 0.0);
            assert_eq!(st.vr_factor, 1.0);
            assert!(st.mean.is_finite());
        }
        assert_eq!(sc[0].diff_vs_best, 0.0);
        assert_eq!(sc[1].diff_vs_best, 0.0);
        assert!((sc[2].diff_vs_best - (-0.30)).abs() < 1e-12);

        // Exact constant offset between two varying candidates => diff_std_err == 0.0.
        let mut acc_off = RolloutAccumulator::new(2);
        for t in 0..64 {
            let v = ((t % 7) as f64) - 3.0;
            acc_off.push_trial(&[
                TrialOutcome {
                    value: v,
                    raw_value: v,
                    probs5: [0.5; 5],
                    plies_played: 5,
                },
                TrialOutcome {
                    value: v - 0.25,
                    raw_value: v - 0.25,
                    probs5: [0.5; 5],
                    plies_played: 5,
                },
            ]);
        }
        let so = acc_off.snapshot();
        assert!(so[0].std_err > 0.1);
        assert!(so[1].std_err > 0.1);
        assert_eq!(so[0].diff_vs_best, 0.0);
        assert!((so[1].diff_vs_best - (-0.25)).abs() < 1e-12);
        assert!(
            so[1].diff_std_err < 1e-14,
            "constant offset should have zero paired SE, got {}",
            so[1].diff_std_err
        );
        assert!((so[0].vr_factor - 1.0).abs() < 1e-12);

        // Zero VR variance with positive raw variance => vr_factor falls back to 1.0 (no Inf/NaN),
        // and non-zero tie-break picks lowest tied leader index (index 1 over index 2).
        let mut acc_tie = RolloutAccumulator::new(3);
        for t in 0..16 {
            let raw = if t % 2 == 0 { 1.0 } else { -1.0 };
            acc_tie.push_trial(&[
                TrialOutcome {
                    value: 0.1,
                    raw_value: raw,
                    probs5: [0.5; 5],
                    plies_played: 4,
                },
                TrialOutcome {
                    value: 0.5,
                    raw_value: raw,
                    probs5: [0.6; 5],
                    plies_played: 4,
                },
                TrialOutcome {
                    value: 0.5 + if t % 2 == 0 { 0.05 } else { -0.05 },
                    raw_value: raw,
                    probs5: [0.6; 5],
                    plies_played: 4,
                },
            ]);
        }
        let st = acc_tie.snapshot();
        assert_eq!(st[1].vr_factor, 1.0);
        assert_eq!(st[1].diff_vs_best, 0.0);
        assert_eq!(st[1].diff_std_err, 0.0);
        assert!(st[2].diff_vs_best.abs() < 1e-12);
        // Because candidate 1 (constant) won the tie-break over candidate 2 (varying),
        // candidate 2 has strictly positive paired SE vs candidate 1.
        assert!(st[2].diff_std_err > 0.01);
    }
}
