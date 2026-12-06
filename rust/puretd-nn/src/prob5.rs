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

/// Bitmask bit constants returned by [`prob5_impossible_mask_board`].
///
/// - Bit 0 (`0x01`): win-gammon impossible (`p[1]`, matches `prob5_impossible_mask()[0]`)
/// - Bit 1 (`0x02`): win-backgammon impossible (`p[2]`, matches `prob5_impossible_mask()[1]`)
/// - Bit 2 (`0x04`): lose-gammon impossible (`p[3]`, matches `prob5_impossible_mask()[2]`)
/// - Bit 3 (`0x08`): lose-backgammon impossible (`p[4]`, matches `prob5_impossible_mask()[3]`)
pub const PROB5_MASK_WG: u8 = 1 << 0;
pub const PROB5_MASK_WBG: u8 = 1 << 1;
pub const PROB5_MASK_LG: u8 = 1 << 2;
pub const PROB5_MASK_LBG: u8 = 1 << 3;

/// Computes the 4-bit GNUbg 1.08 SanityCheck impossible-outcome mask directly from
/// integer board arrays (`points[0..24]` with `>0` WHITE and `<0` BLACK, `bar[2]`,
/// `off[2]`, `turn` where `0 = WHITE` and `1 = BLACK`), avoiding float32 feature
/// decoding.
///
/// Bit layout of the returned `u8` matches [`prob5_impossible_mask`]:
/// - bit 0 (`0x01`): `wg_impossible` (`p[1]`)
/// - bit 1 (`0x02`): `wbg_impossible` (`p[2]`)
/// - bit 2 (`0x04`): `lg_impossible` (`p[3]`)
/// - bit 3 (`0x08`): `lbg_impossible` (`p[4]`)
#[inline]
pub fn prob5_impossible_mask_board(
    points: &[i32; 24],
    bar: [i32; 2],
    _off: [i32; 2],
    turn: i32,
) -> u8 {
    // Accumulate WHITE (index 0, gnubg point i = idx) and BLACK (index 1, gnubg point i = 23 - idx)
    // in a single integer pass over the 24 points.
    let mut w_ac = 0i32;
    let mut w_back = 0i32;
    let mut w_cross = 0i32;
    let mut w_gcross = 1i32;

    let mut b_ac = 0i32;
    let mut b_back = 0i32;
    let mut b_cross = 0i32;
    let mut b_gcross = 1i32;

    let mut idx = 0usize;
    while idx < 24 {
        let v = points[idx];
        if v > 0 {
            let i = idx as i32;
            let q = i / 6;
            w_back = i; // idx increases monotonically, so latest positive point is the max
            w_ac += v;
            w_cross += (1 + q) * v;
            w_gcross += q * v;
        } else if v < 0 {
            let c = -v;
            let i = (23 - idx) as i32;
            let q = i / 6;
            if i > b_back {
                b_back = i;
            }
            b_ac += c;
            b_cross += (1 + q) * c;
            b_gcross += q * c;
        }
        idx += 1;
    }

    if bar[0] > 0 {
        let b = bar[0];
        w_back = 24;
        w_ac += b;
        w_cross += 5 * b;
        w_gcross += 4 * b;
    }
    if bar[1] > 0 {
        let b = bar[1];
        b_back = 24;
        b_ac += b;
        b_cross += 5 * b;
        b_gcross += 4 * b;
    }

    // Map (WHITE, BLACK) to (my = s0, opp = s1) according to `turn` (0 = WHITE, else BLACK).
    let (my_ac, my_back, my_cross, my_gcross, opp_ac, opp_back, opp_cross, opp_gcross) =
        if turn == 0 {
            (
                w_ac, w_back, w_cross, w_gcross, b_ac, b_back, b_cross, b_gcross,
            )
        } else {
            (
                b_ac, b_back, b_cross, b_gcross, w_ac, w_back, w_cross, w_gcross,
            )
        };

    let race = my_back + opp_back < 24;
    let wg = opp_ac < 15 || (race && my_cross > 8 * opp_gcross);
    let wbg = opp_ac < 15 || (race && opp_back < 18);
    let lg = my_ac < 15 || (race && opp_cross > 8 * my_gcross - 4);
    let lbg = my_ac < 15 || (race && my_back < 18);

    u8::from(wg) | (u8::from(wbg) << 1) | (u8::from(lg) << 2) | (u8::from(lbg) << 3)
}

/// Zeroes impossible gammon / backgammon entries in `probs[1..5]` according to a
/// 4-bit mask returned by [`prob5_impossible_mask_board`].
#[inline]
pub fn prob5_sanity_zero_mask(mask: u8, probs: &mut [f32; 5]) {
    if (mask & PROB5_MASK_WG) != 0 {
        probs[1] = 0.0;
    }
    if (mask & PROB5_MASK_WBG) != 0 {
        probs[2] = 0.0;
    }
    if (mask & PROB5_MASK_LG) != 0 {
        probs[3] = 0.0;
    }
    if (mask & PROB5_MASK_LBG) != 0 {
        probs[4] = 0.0;
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    /// Pure-Rust reference copy of `c_engine/bg_engine.c::encode_state` for unit tests.
    fn encode_board_196(points: &[i32; 24], bar: [i32; 2], off: [i32; 2], turn: i32) -> [f32; 196] {
        let mut x = [0.0f32; 196];
        if turn == 0 {
            for (idx, &v) in points.iter().enumerate() {
                if v > 0 {
                    let o = idx * 4;
                    x[o] = 1.0;
                    if v >= 2 {
                        x[o + 1] = 1.0;
                    }
                    if v >= 3 {
                        x[o + 2] = 1.0;
                    }
                    if v >= 4 {
                        x[o + 3] = (v - 3) as f32 * 0.5;
                    }
                } else if v < 0 {
                    let n = -v;
                    let o = 98 + idx * 4;
                    x[o] = 1.0;
                    if n >= 2 {
                        x[o + 1] = 1.0;
                    }
                    if n >= 3 {
                        x[o + 2] = 1.0;
                    }
                    if n >= 4 {
                        x[o + 3] = (n - 3) as f32 * 0.5;
                    }
                }
            }
            x[96] = bar[0] as f32 * 0.5;
            x[97] = off[0] as f32 / 15.0;
            x[194] = bar[1] as f32 * 0.5;
            x[195] = off[1] as f32 / 15.0;
        } else {
            for (idx, &v) in points.iter().enumerate() {
                if v < 0 {
                    let n = -v;
                    let o = (23 - idx) * 4;
                    x[o] = 1.0;
                    if n >= 2 {
                        x[o + 1] = 1.0;
                    }
                    if n >= 3 {
                        x[o + 2] = 1.0;
                    }
                    if n >= 4 {
                        x[o + 3] = (n - 3) as f32 * 0.5;
                    }
                } else if v > 0 {
                    let o = 98 + (23 - idx) * 4;
                    x[o] = 1.0;
                    if v >= 2 {
                        x[o + 1] = 1.0;
                    }
                    if v >= 3 {
                        x[o + 2] = 1.0;
                    }
                    if v >= 4 {
                        x[o + 3] = (v - 3) as f32 * 0.5;
                    }
                }
            }
            x[96] = bar[1] as f32 * 0.5;
            x[97] = off[1] as f32 / 15.0;
            x[194] = bar[0] as f32 * 0.5;
            x[195] = off[0] as f32 / 15.0;
        }
        x
    }

    fn assert_mask_matches(points: &[i32; 24], bar: [i32; 2], off: [i32; 2], turn: i32) {
        let feats = encode_board_196(points, bar, off, turn);
        let ref_mask = prob5_impossible_mask(&feats);
        let expected_bits = u8::from(ref_mask[0])
            | (u8::from(ref_mask[1]) << 1)
            | (u8::from(ref_mask[2]) << 2)
            | (u8::from(ref_mask[3]) << 3);
        let got_bits = prob5_impossible_mask_board(points, bar, off, turn);
        assert_eq!(
            got_bits, expected_bits,
            "mismatch for turn={turn} bar={bar:?} off={off:?} points={points:?}"
        );

        // Also verify `prob5_sanity_zero_mask` matches `prob5_sanity_zero`.
        let mut p_ref = [0.6f32, 0.25, 0.08, 0.15, 0.04];
        let mut p_got = p_ref;
        prob5_sanity_zero(&feats, &mut p_ref);
        prob5_sanity_zero_mask(got_bits, &mut p_got);
        for j in 0..5 {
            assert_eq!(p_got[j].to_bits(), p_ref[j].to_bits());
        }
    }

    #[test]
    fn prob5_impossible_mask_board_matches_float_mask_on_edge_and_random_boards() {
        // 1. Initial backgammon position (both turns)
        let mut init = [0i32; 24];
        init[23] = 2;
        init[12] = 5;
        init[7] = 3;
        init[5] = 5;
        init[0] = -2;
        init[11] = -5;
        init[16] = -3;
        init[18] = -5;
        assert_mask_matches(&init, [0, 0], [0, 0], 0);
        assert_mask_matches(&init, [0, 0], [0, 0], 1);

        // 2. Pure bearoff / borne-off edge cases
        let mut bo = [0i32; 24];
        bo[0] = 5;
        bo[23] = -5;
        assert_mask_matches(&bo, [0, 0], [10, 10], 0);
        assert_mask_matches(&bo, [0, 0], [10, 10], 1);

        // One side has all 15 on home board, other has 14 on board + 1 off
        let mut asym = [0i32; 24];
        asym[0] = 15;
        asym[23] = -14;
        assert_mask_matches(&asym, [0, 0], [0, 1], 0);
        assert_mask_matches(&asym, [0, 0], [0, 1], 1);

        // Bar checkers + deep backgammon checkers (idx 0..=23 boundaries)
        let mut with_bar = [0i32; 24];
        with_bar[0] = 13;
        with_bar[18] = -1;
        with_bar[23] = -13;
        assert_mask_matches(&with_bar, [2, 1], [0, 0], 0);
        assert_mask_matches(&with_bar, [2, 1], [0, 0], 1);

        // Empty board (all borne off)
        assert_mask_matches(&[0i32; 24], [0, 0], [15, 15], 0);
        assert_mask_matches(&[0i32; 24], [0, 0], [15, 15], 1);

        // Race right at quadrant and back==18 / back0+back1==23..24 boundaries
        for w_pt in [0usize, 5, 6, 11, 12, 17, 18, 23] {
            for b_pt in [0usize, 5, 6, 11, 12, 17, 18, 23] {
                if w_pt == b_pt {
                    continue;
                }
                let mut pts = [0i32; 24];
                pts[w_pt] = 15;
                pts[b_pt] = -15;
                assert_mask_matches(&pts, [0, 0], [0, 0], 0);
                assert_mask_matches(&pts, [0, 0], [0, 0], 1);
            }
        }

        // 3. 2,000 pseudo-random valid boards covering contact, race, bar, and bearoff
        let mut state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        let mut seen_masks = 0u32;
        for case in 0..2000 {
            let mut pts = [0i32; 24];
            let mut bar = [0i32; 2];
            let mut off = [0i32; 2];

            // Choose regime: 0=general, 1=race, 2=bearoff, 3=bar-heavy
            let regime = case % 4;
            for side in 0..2 {
                let mut rem = 15i32;
                if regime == 2 || (next_u64() & 3) == 0 {
                    let o = (next_u64() % 15) as i32;
                    off[side] = o;
                    rem -= o;
                }
                if regime == 3 && rem > 0 {
                    let b = (next_u64() % (rem.min(4) as u64 + 1)) as i32;
                    bar[side] = b;
                    rem -= b;
                }
                while rem > 0 {
                    let pt = match regime {
                        1 => {
                            // Pure race: WHITE in 0..12, BLACK in 12..24
                            let r = (next_u64() % 12) as usize;
                            if side == 0 {
                                r
                            } else {
                                12 + r
                            }
                        }
                        2 => {
                            // Home board only: WHITE in 0..6, BLACK in 18..24
                            let r = (next_u64() % 6) as usize;
                            if side == 0 {
                                r
                            } else {
                                18 + r
                            }
                        }
                        _ => (next_u64() % 24) as usize,
                    };
                    if (side == 0 && pts[pt] < 0) || (side == 1 && pts[pt] > 0) {
                        continue;
                    }
                    let add = 1 + (next_u64() % (rem as u64)) as i32;
                    if side == 0 {
                        pts[pt] += add;
                    } else {
                        pts[pt] -= add;
                    }
                    rem -= add;
                }
            }
            for turn in [0, 1] {
                assert_mask_matches(&pts, bar, off, turn);
                let m = prob5_impossible_mask_board(&pts, bar, off, turn);
                seen_masks |= 1u32 << m;
            }
        }
        // Note: in valid backgammon `wg` implies `wbg` and `lg` implies `lbg`, so at most
        // 3 × 3 = 9 of the 16 4-bit masks are reachable; verify broad coverage.
        assert!(
            seen_masks.count_ones() >= 7,
            "expected >=7 distinct 4-bit masks, saw {:016b}",
            seen_masks
        );
    }
}
