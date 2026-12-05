//! `prob5` post-processing: nested-event clamps, GNUbg 1.08 board-sanity
//! impossible-outcome zeroing, `equity5` reduction (`puretd.c:146-154` order),
//! and perspective flipping.

/// Computes the 4-bit GNUbg 1.08 SanityCheck impossible-outcome mask on a
/// `perspective196` feature row (`x.len() >= 196`), matching `nn_eval.c:269-296`
/// and `bg_engine.c:716-748` (`prob5_impossible_mask`).
///
/// Returns `[wg_impossible, wbg_impossible, lg_impossible, lbg_impossible]`,
/// corresponding to probability indices `p[1]`, `p[2]`, `p[3]`, `p[4]`.
#[inline]
pub fn prob5_impossible_mask(x: &[f32]) -> [bool; 4] {
    debug_assert!(
        x.len() >= 196,
        "prob5_impossible_mask requires at least 196 perspective196 features"
    );

    // s = 0: my side (gnubg side 1), s = 1: opponent (gnubg side 0)
    let mut ac = [0i32; 2];
    let mut back = [0i32; 2];
    let mut cross = [0i32; 2];
    let mut gcross = [1i32; 2];

    for s in 0..2 {
        let b = &x[98 * s..98 * s + 98];
        for k in 0..24 {
            let f = &b[4 * k..4 * k + 4];
            if f[0] == 0.0f32 {
                continue;
            }
            let c = (f[0] + f[1] + f[2] + 2.0f32 * f[3] + 0.5f32) as i32;
            let i = if s != 0 { (23 - k) as i32 } else { k as i32 };
            if i > back[s] {
                back[s] = i;
            }
            ac[s] += c;
            cross[s] += (1 + i / 6) * c;
            gcross[s] += (i / 6) * c;
        }
        let bar = (2.0f32 * b[96] + 0.5f32) as i32;
        if bar != 0 {
            back[s] = 24;
            ac[s] += bar;
            cross[s] += 5 * bar;
            gcross[s] += 4 * bar;
        }
    }

    let race = back[0] + back[1] < 24;
    [
        ac[1] < 15 || (race && cross[0] > 8 * gcross[1]),
        ac[1] < 15 || (race && back[1] < 18),
        ac[0] < 15 || (race && cross[1] > 8 * gcross[0] - 4),
        ac[0] < 15 || (race && back[0] < 18),
    ]
}

/// Zeroes impossible gammon / backgammon entries in `probs[1..5]` according to
/// `prob5_impossible_mask(x)` (`nn_eval.c:269-296`).
#[inline]
pub fn prob5_sanity_zero(x: &[f32], probs: &mut [f32; 5]) {
    let mask = prob5_impossible_mask(x);
    if mask[0] {
        probs[1] = 0.0;
    }
    if mask[1] {
        probs[2] = 0.0;
    }
    if mask[2] {
        probs[3] = 0.0;
    }
    if mask[3] {
        probs[4] = 0.0;
    }
}

/// Clamps raw 5-outcome probabilities into `[0, 1]` and enforces nested-event
/// monotonicity:
/// - `0 <= p_w <= 1`
/// - `0 <= p_wg <= p_w`
/// - `0 <= p_wbg <= p_wg`
/// - `0 <= p_lg <= 1 - p_w`
/// - `0 <= p_lbg <= p_lg`
///
/// Matches `puretd.c:157-167` and `nn_eval.c:306-312` (with explicit `[0, 1]` bounds).
#[inline]
pub fn prob5_clamp(raw: [f32; 5]) -> [f32; 5] {
    let p0 = raw[0].clamp(0.0, 1.0);
    let p1 = raw[1].clamp(0.0, 1.0).min(p0);
    let lose = 1.0f32 - p0;
    let p3 = raw[3].clamp(0.0, 1.0).min(lose);
    let p2 = raw[2].clamp(0.0, 1.0).min(p1);
    let p4 = raw[4].clamp(0.0, 1.0).min(p3);
    [p0, p1, p2, p3, p4]
}

/// Reduces a 5-outcome probability vector `[p_w, p_wg, p_wbg, p_lg, p_lbg]` to
/// cubeless money equity using `puretd.c:146-154`'s exact fp32 summation order:
/// `(((2 * p0 - p4) + p1) + p2) - p3 - 1`.
#[inline]
pub fn equity5(p: [f32; 5]) -> f32 {
    let mut e = p[0] * 2.0f32;
    e -= p[4];
    e += p[1];
    e += p[2];
    e -= p[3];
    e -= 1.0f32;
    e
}

/// Applies optional board-sanity zeroing, nested-event clamps, and `equity5`
/// reduction, returning `(clamped_probs, equity)`.
#[inline]
pub fn prob5_postprocess(raw: [f32; 5], board_features: Option<&[f32]>) -> ([f32; 5], f32) {
    let mut q = raw;
    if let Some(x) = board_features {
        prob5_sanity_zero(x, &mut q);
    }
    let clamped = prob5_clamp(q);
    let eq = equity5(clamped);
    (clamped, eq)
}

/// Flips a `prob5` vector from the opponent's view to the mover's view
/// (`puretd.c:930-934`): `[1 - p0, p3, p4, p1, p2]`.
#[inline]
pub fn flip_prob5(p: [f32; 5]) -> [f32; 5] {
    [1.0f32 - p[0], p[3], p[4], p[1], p[2]]
}

/// Double-precision perspective flip for `prob5` vectors: `[1 - p0, p3, p4, p1, p2]`.
#[inline]
pub fn flip_prob5_f64(p: [f64; 5]) -> [f64; 5] {
    [1.0f64 - p[0], p[3], p[4], p[1], p[2]]
}
