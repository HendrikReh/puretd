//! Match Equity Tables (Kazaross-XG2 default + pluggable) and match-play
//! Janowski cube conversion (`prob5` + MET + Janowski).
//!
//! # Built-in Match Equity Table Notice
//!
//! Kazaross XG2 25 point MET. Copyright (C) 2011 Neil Kazaross. Table rolled
//! up to 9 point match by eXtreme Gammon. Then uses R/K MET which was rolled
//! up to 15 and extrapolated to 25 points. Transcribed for use by GNUbg by
//! Michael Petch <mpetch@capp-sysware.com>. This file is distributed as a part
//! of the GNU Backgammon program. Copying and distribution of this file, with
//! or without modification, are permitted in any medium without royalty
//! provided the copyright notice and this notice are preserved. This file is
//! offered as-is, without any warranty.
//!
//! Source: GNU Backgammon `met/Kazaross-XG2.xml,v 1.3 2011/08/25`.

use crate::expectimax::types::CubeOwner;

/// Maximum match length supported by the built-in Kazaross-XG2 table.
pub const KAZAROSS_MAX_AWAY: usize = 25;

/// Guard threshold for extreme win probabilities (`p_w <= JAN_EPS` or `p_w >= 1 - JAN_EPS`),
/// matching money-play `janowski._EPS` (`1e-7`).
const JAN_EPS: f64 = 1e-7;

/// Official 25×25 Kazaross-XG2 pre-Crawford (and Crawford) match equity table.
///
/// Entry `KAZAROSS_PRE_CRAWFORD[my_away - 1][opp_away - 1]` is the match winning
/// chance (MWC) for a player needing `my_away` points against an opponent needing
/// `opp_away` points. One-away entries represent the Crawford game.
#[rustfmt::skip]
const KAZAROSS_PRE_CRAWFORD: [[f64; KAZAROSS_MAX_AWAY]; KAZAROSS_MAX_AWAY] = [
    [0.5, 0.67736, 0.75076, 0.81436, 0.84179, 0.88731, 0.90724, 0.9325, 0.94402, 0.959275, 0.966442, 0.975534, 0.979845, 0.985273, 0.987893, 0.99114, 0.99273, 0.99467, 0.99563, 0.99679, 0.99737, 0.99807, 0.99842, 0.99884, 0.99905],
    [0.32264, 0.5, 0.59947, 0.6687, 0.74359, 0.7994, 0.84225, 0.87539, 0.90197, 0.923034, 0.939311, 0.95247, 0.962495, 0.970701, 0.976887, 0.98196, 0.9858, 0.98893, 0.99129, 0.99322, 0.99466, 0.99585, 0.99675, 0.99746, 0.99802],
    [0.24924, 0.40053, 0.5, 0.5715, 0.64795, 0.71123, 0.76209, 0.80468, 0.84017, 0.870638, 0.894417, 0.914831, 0.930702, 0.944426, 0.954931, 0.96399, 0.97093, 0.97687, 0.98139, 0.98522, 0.98814, 0.99062, 0.99248, 0.99407, 0.99527],
    [0.18564, 0.3313, 0.4285, 0.5, 0.57732, 0.64285, 0.69924, 0.74577, 0.78799, 0.824059, 0.853955, 0.879141, 0.900233, 0.91804, 0.932657, 0.94495, 0.95499, 0.96341, 0.97021, 0.97589, 0.98044, 0.98422, 0.98726, 0.98975, 0.99174],
    [0.15821, 0.25641, 0.35205, 0.42268, 0.5, 0.56635, 0.62638, 0.67786, 0.7254, 0.767055, 0.802732, 0.833654, 0.859934, 0.882866, 0.902013, 0.91847, 0.93223, 0.94397, 0.95367, 0.96189, 0.96864, 0.97432, 0.97896, 0.98283, 0.986],
    [0.11269, 0.2006, 0.28877, 0.35715, 0.43365, 0.5, 0.56261, 0.61636, 0.66787, 0.713057, 0.753427, 0.788634, 0.819569, 0.846648, 0.869999, 0.89021, 0.90756, 0.92246, 0.93508, 0.94583, 0.95488, 0.96254, 0.96894, 0.97432, 0.97879],
    [0.09276, 0.15775, 0.23791, 0.30076, 0.37362, 0.43739, 0.5, 0.5548, 0.60854, 0.656283, 0.700209, 0.739054, 0.774121, 0.805203, 0.832566, 0.85659, 0.87761, 0.89591, 0.91171, 0.92535, 0.93702, 0.94703, 0.95553, 0.96276, 0.96887],
    [0.0675, 0.12461, 0.19532, 0.25423, 0.32214, 0.38364, 0.4452, 0.5, 0.55442, 0.603718, 0.649899, 0.691356, 0.729447, 0.763593, 0.794397, 0.82158, 0.84578, 0.86714, 0.88589, 0.9023, 0.91658, 0.92898, 0.93968, 0.94891, 0.95682],
    [0.05598, 0.09803, 0.15983, 0.21201, 0.2746, 0.33213, 0.39146, 0.44558, 0.5, 0.550196, 0.597926, 0.641481, 0.682119, 0.718927, 0.752814, 0.78301, 0.81037, 0.83483, 0.85662, 0.87591, 0.89294, 0.90791, 0.92098, 0.9324, 0.9423],
    [0.040725, 0.076966, 0.129362, 0.175941, 0.232945, 0.286943, 0.343717, 0.396282, 0.449804, 0.5, 0.548547, 0.593459, 0.63588, 0.67483, 0.711113, 0.74371, 0.77375, 0.80093, 0.82543, 0.84741, 0.86703, 0.88448, 0.89991, 0.91353, 0.9255],
    [0.033558, 0.060689, 0.105583, 0.146045, 0.197268, 0.246573, 0.299791, 0.350101, 0.402074, 0.451453, 0.5, 0.545552, 0.589242, 0.629736, 0.667927, 0.70303, 0.7353, 0.76494, 0.79198, 0.81648, 0.83862, 0.85849, 0.87629, 0.89214, 0.90622],
    [0.024466, 0.04753, 0.085169, 0.120859, 0.166346, 0.211366, 0.260946, 0.308644, 0.358519, 0.406541, 0.454448, 0.5, 0.544068, 0.585701, 0.625259, 0.66178, 0.6961, 0.72778, 0.75703, 0.78381, 0.80826, 0.83044, 0.85051, 0.86856, 0.88476],
    [0.020155, 0.037505, 0.069298, 0.099767, 0.140066, 0.180431, 0.225879, 0.270553, 0.317881, 0.36412, 0.410758, 0.455932, 0.5, 0.541943, 0.582545, 0.62036, 0.65619, 0.68966, 0.72081, 0.74963, 0.77619, 0.80054, 0.82276, 0.84295, 0.86123],
    [0.014727, 0.029299, 0.055574, 0.08196, 0.117134, 0.153352, 0.194797, 0.236407, 0.281073, 0.32517, 0.370264, 0.414299, 0.458057, 0.5, 0.54075, 0.57942, 0.61634, 0.65117, 0.68391, 0.71448, 0.7429, 0.76917, 0.79339, 0.81559, 0.83586],
    [0.012107, 0.023113, 0.045069, 0.067343, 0.097987, 0.130001, 0.167434, 0.205603, 0.247186, 0.288887, 0.332073, 0.374741, 0.417455, 0.45925, 0.5, 0.53916, 0.57679, 0.61261, 0.64659, 0.67859, 0.70862, 0.73664, 0.76265, 0.78669, 0.80883],
    [0.00886, 0.01804, 0.03601, 0.05505, 0.08153, 0.10979, 0.14341, 0.17842, 0.21699, 0.25629, 0.29697, 0.33822, 0.37964, 0.42058, 0.46084, 0.5, 0.53796, 0.57441, 0.60929, 0.64241, 0.67376, 0.70323, 0.73084, 0.75657, 0.78046],
    [0.00727, 0.0142, 0.02907, 0.04501, 0.06777, 0.09244, 0.12239, 0.15422, 0.18963, 0.22625, 0.2647, 0.3039, 0.34381, 0.38366, 0.42321, 0.46204, 0.5, 0.53676, 0.57222, 0.60618, 0.63856, 0.66925, 0.69822, 0.72542, 0.75087],
    [0.00533, 0.01107, 0.02313, 0.03659, 0.05603, 0.07754, 0.10409, 0.13286, 0.16517, 0.19907, 0.23506, 0.27222, 0.31034, 0.34883, 0.38739, 0.42559, 0.46324, 0.5, 0.53574, 0.57023, 0.60336, 0.63501, 0.6651, 0.69356, 0.72038],
    [0.00437, 0.00871, 0.01861, 0.02979, 0.04633, 0.06492, 0.08829, 0.11411, 0.14338, 0.17457, 0.20802, 0.24297, 0.27919, 0.31609, 0.35341, 0.39071, 0.42778, 0.46426, 0.5, 0.53475, 0.56838, 0.60073, 0.63171, 0.66122, 0.68921],
    [0.00321, 0.00678, 0.01478, 0.02411, 0.03811, 0.05417, 0.07465, 0.0977, 0.12409, 0.15259, 0.18352, 0.21619, 0.25037, 0.28552, 0.32141, 0.35759, 0.39382, 0.42977, 0.46525, 0.5, 0.53387, 0.56667, 0.5983, 0.62864, 0.6576],
    [0.00263, 0.00534, 0.01186, 0.01956, 0.03136, 0.04512, 0.06298, 0.08342, 0.10706, 0.13297, 0.16138, 0.19174, 0.22381, 0.2571, 0.29138, 0.32624, 0.36144, 0.39664, 0.43162, 0.46613, 0.5, 0.53303, 0.56508, 0.59603, 0.62576],
    [0.00193, 0.00415, 0.00938, 0.01578, 0.02568, 0.03746, 0.05297, 0.07102, 0.09209, 0.11552, 0.14151, 0.16956, 0.19946, 0.23083, 0.26336, 0.29677, 0.33075, 0.36499, 0.39927, 0.43333, 0.46697, 0.5, 0.53226, 0.5636, 0.59391],
    [0.00158, 0.00325, 0.00752, 0.01274, 0.02104, 0.03106, 0.04447, 0.06032, 0.07902, 0.10009, 0.12371, 0.14949, 0.17724, 0.20661, 0.23735, 0.26916, 0.30178, 0.3349, 0.36829, 0.4017, 0.43492, 0.46774, 0.5, 0.53153, 0.56221],
    [0.00116, 0.00254, 0.00593, 0.01025, 0.01717, 0.02568, 0.03724, 0.05109, 0.0676, 0.08647, 0.10786, 0.13144, 0.15705, 0.18441, 0.21331, 0.24343, 0.27458, 0.30644, 0.33878, 0.37136, 0.40397, 0.4364, 0.46847, 0.5, 0.53086],
    [0.00095, 0.00198, 0.00473, 0.00826, 0.014, 0.02121, 0.03113, 0.04318, 0.0577, 0.0745, 0.09378, 0.11524, 0.13877, 0.16414, 0.19117, 0.21954, 0.24913, 0.27962, 0.31079, 0.3424, 0.37424, 0.40609, 0.43779, 0.46914, 0.5],
];

/// Official 25-entry Kazaross-XG2 post-Crawford match equity table.
///
/// Entry `KAZAROSS_POST_CRAWFORD[trailer_away - 1]` is the trailer's MWC when
/// needing `trailer_away` points against a 1-away leader after the Crawford game.
#[rustfmt::skip]
const KAZAROSS_POST_CRAWFORD: [f64; KAZAROSS_MAX_AWAY] = [
    0.5, 0.48803, 0.32264, 0.31002, 0.19012, 0.18072, 0.11559, 0.10906, 0.06953, 0.065161,
    0.042069, 0.03906, 0.025371, 0.023428, 0.015304, 0.01405, 0.00924, 0.00842, 0.00556,
    0.00505, 0.00336, 0.00303, 0.00203, 0.00182, 0.00123,
];

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

fn compute_met_id_hash(max_away: usize, pre_crawford: &[f64], post_crawford: &[f64]) -> u64 {
    let mut h = splitmix64((max_away as u64) ^ 0x4D45_5431_5F58_4732);
    for &v in pre_crawford {
        let bits = if v == 0.0 { 0u64 } else { v.to_bits() };
        h = splitmix64(h ^ bits);
    }
    h = splitmix64(h ^ 0xA5A5_5A5A_F0F0_0F0F);
    for &v in post_crawford {
        let bits = if v == 0.0 { 0u64 } else { v.to_bits() };
        h = splitmix64(h ^ bits);
    }
    h
}

/// Match equity table storing pre-Crawford `pre[a-1][b-1]` and post-Crawford
/// `post[a-1]` (trailer `a`-away vs leader 1-away) match winning chances.
///
/// Away values exceeding `max_away` are clamped to `max_away` without panicking,
/// preserving exact zero-sum symmetry (`pre_mwc(a, b) + pre_mwc(b, a) == 1.0`).
#[derive(Debug, Clone)]
pub struct MatchEquityTable {
    name: String,
    max_away: usize,
    /// Row-major `max_away * max_away`: `pre[(my_away - 1) * max_away + (opp_away - 1)]`.
    pre_crawford: Vec<f64>,
    /// Length `max_away`: `post[trailer_away - 1]` = MWC for trailer vs 1-away leader post-Crawford.
    post_crawford: Vec<f64>,
    id_hash: u64,
}

impl MatchEquityTable {
    /// Built-in official 25-point Kazaross-XG2 Match Equity Table.
    ///
    /// Copyright (C) 2011 Neil Kazaross; transcribed for GNU Backgammon by
    /// Michael Petch (`met/Kazaross-XG2.xml,v 1.3 2011/08/25`). See module docs
    /// for full copyright and redistribution notice.
    pub fn kazaross_xg2() -> Self {
        let mut pre = Vec::with_capacity(KAZAROSS_MAX_AWAY * KAZAROSS_MAX_AWAY);
        for row in &KAZAROSS_PRE_CRAWFORD {
            pre.extend_from_slice(row);
        }
        let post = KAZAROSS_POST_CRAWFORD.to_vec();
        Self::custom("Kazaross-XG2", KAZAROSS_MAX_AWAY, pre, post)
            .expect("built-in Kazaross-XG2 table is valid")
    }

    /// Construct a custom pluggable MET (validates dimensions and finite `[0, 1]` range).
    pub fn custom(
        name: impl Into<String>,
        max_away: usize,
        pre_crawford: Vec<f64>,
        post_crawford: Vec<f64>,
    ) -> Result<Self, String> {
        let expected_pre = max_away
            .checked_mul(max_away)
            .ok_or_else(|| "MET max_away overflow".to_string())?;
        if max_away == 0 || pre_crawford.len() != expected_pre || post_crawford.len() != max_away {
            return Err("invalid MET dimensions".to_string());
        }
        if pre_crawford
            .iter()
            .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
        {
            return Err("pre_crawford entries must be finite and in [0.0, 1.0]".to_string());
        }
        if post_crawford
            .iter()
            .any(|&v| !v.is_finite() || !(0.0..=1.0).contains(&v))
        {
            return Err("post_crawford entries must be finite and in [0.0, 1.0]".to_string());
        }
        let id_hash = compute_met_id_hash(max_away, &pre_crawford, &post_crawford);
        Ok(Self {
            name: name.into(),
            max_away,
            pre_crawford,
            post_crawford,
            id_hash,
        })
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn max_away(&self) -> usize {
        self.max_away
    }

    /// Stable 64-bit hash of the table contents for transposition-cache `config_hash`.
    pub fn id_hash(&self) -> u64 {
        self.id_hash
    }

    /// Pre-Crawford (including Crawford game) MWC for `(my_away, opp_away)`.
    ///
    /// Away values `> max_away` are clamped to `max_away`.
    #[inline]
    pub fn pre_mwc(&self, my_away: u8, opp_away: u8) -> f64 {
        if my_away == 0 {
            return 1.0;
        }
        if opp_away == 0 {
            return 0.0;
        }
        if my_away == opp_away {
            return 0.5;
        }
        let a = (my_away as usize).min(self.max_away);
        let b = (opp_away as usize).min(self.max_away);
        self.pre_crawford[(a - 1) * self.max_away + (b - 1)]
    }

    /// Post-Crawford MWC for `(my_away, opp_away)` where at least one side is 1-away.
    ///
    /// If neither side is 1-away, falls back to [`Self::pre_mwc`]. Away values
    /// `> max_away` are clamped to `max_away`.
    #[inline]
    pub fn post_mwc(&self, my_away: u8, opp_away: u8) -> f64 {
        if my_away == 0 {
            return 1.0;
        }
        if opp_away == 0 {
            return 0.0;
        }
        if my_away == 1 && opp_away == 1 {
            return 0.5;
        }
        if opp_away == 1 {
            let a = (my_away as usize).min(self.max_away);
            return self.post_crawford[a - 1];
        }
        if my_away == 1 {
            let b = (opp_away as usize).min(self.max_away);
            return 1.0 - self.post_crawford[b - 1];
        }
        self.pre_mwc(my_away, opp_away)
    }

    /// MWC of the resulting score `(my_next, opp_next)` after a game played from
    /// `(my_away, opp_away)` with Crawford flag `cur_crawford`.
    #[inline]
    pub fn mwc_after_game(
        &self,
        my_away: u8,
        opp_away: u8,
        my_next: u8,
        opp_next: u8,
        _cur_crawford: bool,
    ) -> f64 {
        if my_next == 0 {
            return 1.0;
        }
        if opp_next == 0 {
            return 0.0;
        }
        if my_next == 1 && opp_next == 1 {
            return 0.5;
        }
        if my_next == 1 {
            // opp_next > 1. If I was > 1-away, I just reached 1-away -> next game IS Crawford.
            // If I was already 1-away, Crawford is over -> next game IS post-Crawford.
            if my_away > 1 {
                return self.pre_mwc(1, opp_next);
            }
            return self.post_mwc(1, opp_next);
        }
        if opp_next == 1 {
            // my_next > 1. If opp was > 1-away, opp just reached 1-away -> next game IS Crawford.
            // If opp was already 1-away, Crawford is over -> next game IS post-Crawford.
            if opp_away > 1 {
                return self.pre_mwc(my_next, 1);
            }
            return self.post_mwc(my_next, 1);
        }
        self.pre_mwc(my_next, opp_next)
    }
}

/// Match score and cube state from the **on-roll player's** perspective.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MatchContext {
    /// Points the on-roll player still needs to win the match (`>= 1`).
    pub my_away: u8,
    /// Points the opponent still needs to win the match (`>= 1`).
    pub opp_away: u8,
    /// Current doubling-cube value (`1, 2, 4, 8, ...`).
    pub cube_value: u8,
    /// Cube ownership relative to the on-roll player (`Centered`, `Mine`, `Theirs`).
    pub cube_owner: MatchCubeOwner,
    /// `true` iff this game is the Crawford game (cube disabled for the entire game).
    pub crawford: bool,
}

/// Relative cube ownership in a `MatchContext` (on-roll player's perspective).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MatchCubeOwner {
    Centered = 0,
    Mine = 1,
    Theirs = 2,
}

impl MatchCubeOwner {
    #[inline]
    pub fn flip(self) -> Self {
        match self {
            Self::Centered => Self::Centered,
            Self::Mine => Self::Theirs,
            Self::Theirs => Self::Mine,
        }
    }

    #[inline]
    pub fn from_absolute(owner: CubeOwner, turn: i32) -> Self {
        match owner {
            CubeOwner::Centered => Self::Centered,
            CubeOwner::White => {
                if turn == puretd_sys::WHITE {
                    Self::Mine
                } else {
                    Self::Theirs
                }
            }
            CubeOwner::Black => {
                if turn == puretd_sys::BLACK {
                    Self::Mine
                } else {
                    Self::Theirs
                }
            }
        }
    }
}

impl MatchContext {
    pub fn new(
        my_away: u8,
        opp_away: u8,
        cube_value: u8,
        cube_owner: MatchCubeOwner,
        crawford: bool,
    ) -> Self {
        Self {
            my_away,
            opp_away,
            cube_value,
            cube_owner,
            crawford,
        }
    }

    pub fn dmp() -> Self {
        Self::new(1, 1, 1, MatchCubeOwner::Centered, false)
    }

    /// Whether the on-roll player can legally and meaningfully offer a double.
    #[inline]
    pub fn can_offer(&self) -> bool {
        !self.crawford
            && matches!(
                self.cube_owner,
                MatchCubeOwner::Centered | MatchCubeOwner::Mine
            )
            && self.my_away > self.cube_value
    }

    /// Whether the opponent can legally and meaningfully offer a double on their turn.
    #[inline]
    pub fn opp_can_offer(&self) -> bool {
        !self.crawford
            && matches!(
                self.cube_owner,
                MatchCubeOwner::Centered | MatchCubeOwner::Theirs
            )
            && self.opp_away > self.cube_value
    }

    /// Whether neither player can meaningfully turn the cube in this game.
    #[inline]
    pub fn is_cube_dead(&self) -> bool {
        !self.can_offer() && !self.opp_can_offer()
    }

    /// Resulting `MatchContext` (still on-roll player's view) after on-roll doubles and opponent takes.
    #[inline]
    pub fn after_take(&self) -> Self {
        Self {
            my_away: self.my_away,
            opp_away: self.opp_away,
            cube_value: self.cube_value.saturating_mul(2),
            cube_owner: MatchCubeOwner::Theirs,
            crawford: self.crawford,
        }
    }

    /// Switch perspective to the opponent (on-roll swaps).
    #[inline]
    pub fn flipped(&self) -> Self {
        Self {
            my_away: self.opp_away,
            opp_away: self.my_away,
            cube_value: self.cube_value,
            cube_owner: self.cube_owner.flip(),
            crawford: self.crawford,
        }
    }

    /// On-roll player's MWC if they double and opponent drops.
    #[inline]
    pub fn drop_mwc(&self, met: &MatchEquityTable) -> f64 {
        let my_next = self.my_away.saturating_sub(self.cube_value);
        met.mwc_after_game(
            self.my_away,
            self.opp_away,
            my_next,
            self.opp_away,
            self.crawford,
        )
    }

    /// On-roll player's MWC if opponent doubles and on-roll drops.
    #[inline]
    pub fn opp_drop_mwc(&self, met: &MatchEquityTable) -> f64 {
        let opp_next = self.opp_away.saturating_sub(self.cube_value);
        met.mwc_after_game(
            self.my_away,
            self.opp_away,
            self.my_away,
            opp_next,
            self.crawford,
        )
    }

    /// On-roll player's MWC when the on-roll player has just WON the game by `game_result` (1/2/3).
    #[inline]
    pub fn terminal_win_mwc(&self, game_result: i32, met: &MatchEquityTable) -> f64 {
        let pts = self
            .cube_value
            .saturating_mul(game_result.clamp(1, 3) as u8);
        let my_next = self.my_away.saturating_sub(pts);
        met.mwc_after_game(
            self.my_away,
            self.opp_away,
            my_next,
            self.opp_away,
            self.crawford,
        )
    }

    /// On-roll player's MWC when the opponent has just WON the game by `game_result` (1/2/3).
    #[inline]
    pub fn terminal_loss_mwc(&self, game_result: i32, met: &MatchEquityTable) -> f64 {
        let pts = self
            .cube_value
            .saturating_mul(game_result.clamp(1, 3) as u8);
        let opp_next = self.opp_away.saturating_sub(pts);
        met.mwc_after_game(
            self.my_away,
            self.opp_away,
            self.my_away,
            opp_next,
            self.crawford,
        )
    }

    /// Deterministic 64-bit tag for `CacheKey::ctx_tag` (disjoint from money-play tags via bit 63).
    #[inline]
    pub fn ctx_tag(&self) -> u64 {
        (1u64 << 63)
            | ((self.my_away as u64) << 24)
            | ((self.opp_away as u64) << 16)
            | ((self.cube_value as u64) << 8)
            | ((self.cube_owner as u64) << 1)
            | (self.crawford as u64)
    }
}

/// Convert cubeful match winning chance `mwc ∈ [0, 1]` to normalized match equity `[-1, +1]`.
#[inline]
pub fn mwc_to_emg_unit(mwc: f64) -> f64 {
    2.0 * mwc - 1.0
}

/// Dead-cube match winning chance from nested `prob5` `[p_w, p_wg, p_wbg, p_lg, p_lbg]`.
///
/// Match play has no Jacoby rule: gammons and backgammons always count at `2c` and `3c`.
#[inline]
pub fn match_dead_mwc(probs: &[f64; 5], ctx: &MatchContext, met: &MatchEquityTable) -> f64 {
    let p_w = probs[0];
    let p_wg = probs[1];
    let p_wbg = probs[2];
    let p_lg = probs[3];
    let p_lbg = probs[4];

    let p_ws = p_w - p_wg;
    let p_wg_only = p_wg - p_wbg;
    let p_ls = (1.0 - p_w) - p_lg;
    let p_lg_only = p_lg - p_lbg;

    let mw1 = ctx.terminal_win_mwc(1, met);
    let mw2 = ctx.terminal_win_mwc(2, met);
    let mw3 = ctx.terminal_win_mwc(3, met);
    let ml1 = ctx.terminal_loss_mwc(1, met);
    let ml2 = ctx.terminal_loss_mwc(2, met);
    let ml3 = ctx.terminal_loss_mwc(3, met);

    p_ws * mw1 + p_wg_only * mw2 + p_wbg * mw3 + p_ls * ml1 + p_lg_only * ml2 + p_lbg * ml3
}

/// Helper: MWC from `away_d`'s perspective after either `away_d` (`doubler_wins == true`)
/// or `away_t` (`doubler_wins == false`) wins `pts` points (overflow-safe in `usize`).
#[inline]
fn mwc_after_points(
    met: &MatchEquityTable,
    away_d: u8,
    away_t: u8,
    pts: usize,
    doubler_wins: bool,
    cur_crawford: bool,
) -> f64 {
    if doubler_wins {
        let d_next = (away_d as usize).saturating_sub(pts) as u8;
        met.mwc_after_game(away_d, away_t, d_next, away_t, cur_crawford)
    } else {
        let t_next = (away_t as usize).saturating_sub(pts) as u8;
        met.mwc_after_game(away_d, away_t, away_d, t_next, cur_crawford)
    }
}

/// Recursive GNUbg `Cl2CfMatch` / `GetPoints` live-cube cash points `(player_cp, opp_cp)`.
///
/// - `player_cp`: on-roll player's winning probability at which opponent is indifferent
///   between taking and dropping a double from `cv -> 2*cv` under a fully live cube (`x = 1`).
/// - `opp_cp`: opponent's winning probability at which on-roll player is indifferent
///   between taking and dropping opponent's double from `cv -> 2*cv` (`tp = 1 - opp_cp`).
///
/// Handles automatic redoubles (`prime[k] = 2 * n_cube` when the doubler cannot survive
/// `2 * n_cube` while the taker can) and recurses backward from the highest live cube
/// level down to `cv`.
fn get_match_cash_points(
    ctx: &MatchContext,
    ar_g: [f64; 2],
    ar_bg: [f64; 2],
    met: &MatchEquityTable,
) -> (f64, f64) {
    let away1 = ctx.my_away;
    let away2 = ctx.opp_away;
    let cv_u = ctx.cube_value as usize;
    let craw = ctx.crawford;
    let idx0 = (away1 as usize).saturating_sub(1);
    let idx1 = (away2 as usize).saturating_sub(1);

    // Highest cube level where both players can survive a recube (idx >= 2 * n_dead).
    let mut n_dead = cv_u;
    let mut n_max: usize = 0;
    while idx0 >= 2 * n_dead && idx1 >= 2 * n_dead && n_max + 1 < 16 {
        n_max += 1;
        n_dead *= 2;
    }

    let mut ar_cp_live = [[0.0_f64; 16]; 2];
    let mut n_cube = n_dead;
    for n in (0..=n_max).rev() {
        // Automatic redouble prime: when doubler cannot survive 2*n_cube (id < 2*n_cube)
        // but taker can (it >= 2*n_cube), taker automatically redoubles to 4*n_cube.
        let prime = [
            if idx0 < 2 * n_cube && idx1 >= 2 * n_cube {
                2 * n_cube
            } else {
                n_cube
            },
            if idx1 < 2 * n_cube && idx0 >= 2 * n_cube {
                2 * n_cube
            } else {
                n_cube
            },
        ];

        for k in 0..2 {
            let (away_d, away_t, id, it) = if k == 0 {
                (away1, away2, idx0, idx1)
            } else {
                (away2, away1, idx1, idx0)
            };
            let g_w = ar_g[k];
            let bg_w = ar_bg[k];
            let s_w = 1.0 - g_w - bg_w;
            let g_l = ar_g[1 - k];
            let bg_l = ar_bg[1 - k];
            let s_l = 1.0 - g_l - bg_l;

            if id < 2 * n_cube || it < 2 * n_cube {
                // Dead cube (or auto-redouble to dead cube) after double/take.
                let dp = 2 * prime[k];
                let r_dp = mwc_after_points(met, away_d, away_t, n_cube, true, craw);
                let r_dtw = s_w * mwc_after_points(met, away_d, away_t, dp, true, craw)
                    + g_w * mwc_after_points(met, away_d, away_t, 2 * dp, true, craw)
                    + bg_w * mwc_after_points(met, away_d, away_t, 3 * dp, true, craw);
                let r_dtl = s_l * mwc_after_points(met, away_d, away_t, dp, false, craw)
                    + g_l * mwc_after_points(met, away_d, away_t, 2 * dp, false, craw)
                    + bg_l * mwc_after_points(met, away_d, away_t, 3 * dp, false, craw);

                let denom = r_dtl - r_dtw;
                if denom.abs() < 1e-12 {
                    ar_cp_live[k][n] = 0.5;
                } else {
                    ar_cp_live[k][n] = ((r_dtl - r_dp) / denom).clamp(0.0, 1.0);
                }
            } else {
                // Live cube: both players survive a recube at dcv = 2 * n_cube.
                let dcv = 2 * n_cube;
                let r_dp = mwc_after_points(met, away_d, away_t, n_cube, true, craw);
                let r_rdp = mwc_after_points(met, away_d, away_t, dcv, false, craw);
                let r_dtw = s_w * mwc_after_points(met, away_d, away_t, dcv, true, craw)
                    + g_w * mwc_after_points(met, away_d, away_t, 2 * dcv, true, craw)
                    + bg_w * mwc_after_points(met, away_d, away_t, 3 * dcv, true, craw);

                let denom = r_rdp - r_dtw;
                if denom.abs() < 1e-12 {
                    ar_cp_live[k][n] = 0.5;
                } else {
                    ar_cp_live[k][n] =
                        (1.0 - ar_cp_live[1 - k][n + 1] * (r_dp - r_dtw) / denom).clamp(0.0, 1.0);
                }
            }
        }

        n_cube >>= 1;
    }

    (ar_cp_live[0][0], ar_cp_live[1][0])
}

/// Live-cube (`x = 1`) take point `tp` and cash point `cp` in on-roll player's
/// winning-probability units `(tp, cp)` for a given `prob5` and `MatchContext`.
///
/// - `tp = 1 - opp_cp` (on-roll player's live take point against opponent's double).
/// - `cp = player_cp` (on-roll player's live cash point when doubling opponent).
pub fn match_live_take_cash_points(
    probs: &[f64; 5],
    ctx: &MatchContext,
    met: &MatchEquityTable,
) -> (f64, f64) {
    let p_w = probs[0];
    let (r_g_w, r_bg_w) = if p_w > JAN_EPS {
        ((probs[1] - probs[2]) / p_w, probs[2] / p_w)
    } else {
        (0.0, 0.0)
    };
    let p_l = 1.0 - p_w;
    let (r_g_l, r_bg_l) = if p_l > JAN_EPS {
        ((probs[3] - probs[4]) / p_l, probs[4] / p_l)
    } else {
        (0.0, 0.0)
    };
    let (player_cp, opp_cp) = get_match_cash_points(ctx, [r_g_w, r_g_l], [r_bg_w, r_bg_l], met);
    (1.0 - opp_cp, player_cp)
}

/// Post-cube (`W`) cubeful match winning chance via Janowski generalized to match play
/// (GNUbg's canonical `Cl2CfMatch` piecewise-linear model).
///
/// Blends `(1 - x) * E_dead + x * E_live`, handling dead cubes, Crawford, post-Crawford,
/// one-sided live centered cubes (e.g. `2a-1a` post-Crawford), and recursive recubes
/// with automatic redoubles. Satisfies exact zero-sum symmetry:
/// `match_janowski_mwc(probs, ctx, met, x) + match_janowski_mwc(flip(probs), ctx.flipped(), met, x) == 1.0`.
pub fn match_janowski_mwc(
    probs: &[f64; 5],
    ctx: &MatchContext,
    met: &MatchEquityTable,
    x: f64,
) -> f64 {
    let mwc_dead = match_dead_mwc(probs, ctx, met);
    if ctx.is_cube_dead()
        || ctx.my_away == 0
        || ctx.opp_away == 0
        || ctx.cube_value == 0
        || x == 0.0
    {
        return mwc_dead;
    }

    let p_w = probs[0];
    if p_w <= JAN_EPS || p_w >= 1.0 - JAN_EPS {
        return mwc_dead;
    }

    // Resolve effective cube ownership: a centered cube where only one player has
    // away > cube_value (e.g. 2a-1a post-Crawford) behaves identically to Mine/Theirs.
    let eff_owner = match (ctx.can_offer(), ctx.opp_can_offer()) {
        (true, true) => MatchCubeOwner::Centered,
        (true, false) => MatchCubeOwner::Mine,
        (false, true) => MatchCubeOwner::Theirs,
        (false, false) => return mwc_dead,
    };

    let p_l = 1.0 - p_w;
    let r_g_w = (probs[1] - probs[2]) / p_w;
    let r_bg_w = probs[2] / p_w;
    let r_s_w = (p_w - probs[1]) / p_w;

    let r_g_l = (probs[3] - probs[4]) / p_l;
    let r_bg_l = probs[4] / p_l;
    let r_s_l = (p_l - probs[3]) / p_l;

    let mw1 = ctx.terminal_win_mwc(1, met);
    let mw2 = ctx.terminal_win_mwc(2, met);
    let mw3 = ctx.terminal_win_mwc(3, met);
    let ml1 = ctx.terminal_loss_mwc(1, met);
    let ml2 = ctx.terminal_loss_mwc(2, met);
    let ml3 = ctx.terminal_loss_mwc(3, met);

    let m_cash = mw1;
    let m_opp_cash = ml1;
    let m_win = r_s_w * mw1 + r_g_w * mw2 + r_bg_w * mw3;
    let m_lose = r_s_l * ml1 + r_g_l * ml2 + r_bg_l * ml3;

    let (player_cp, opp_cp) = get_match_cash_points(ctx, [r_g_w, r_g_l], [r_bg_w, r_bg_l], met);
    let tp = 1.0 - opp_cp;
    let cp = player_cp;

    let mwc_live = match eff_owner {
        MatchCubeOwner::Centered => {
            if tp >= cp {
                mwc_dead
            } else if p_w <= tp {
                if tp > 1e-12 {
                    m_lose + (m_opp_cash - m_lose) * (p_w / tp)
                } else {
                    m_lose
                }
            } else if p_w < cp {
                let range = cp - tp;
                if range > 1e-12 {
                    m_opp_cash + (m_cash - m_opp_cash) * ((p_w - tp) / range)
                } else {
                    0.5 * (m_opp_cash + m_cash)
                }
            } else {
                let range = 1.0 - cp;
                if range > 1e-12 {
                    m_cash + (m_win - m_cash) * ((p_w - cp) / range)
                } else {
                    m_win
                }
            }
        }
        MatchCubeOwner::Mine => {
            if p_w <= cp {
                if cp > 1e-12 {
                    m_lose + (m_cash - m_lose) * (p_w / cp)
                } else {
                    m_lose
                }
            } else {
                let range = 1.0 - cp;
                if range > 1e-12 {
                    m_cash + (m_win - m_cash) * ((p_w - cp) / range)
                } else {
                    m_win
                }
            }
        }
        MatchCubeOwner::Theirs => {
            if p_w <= tp {
                if tp > 1e-12 {
                    m_lose + (m_opp_cash - m_lose) * (p_w / tp)
                } else {
                    m_lose
                }
            } else {
                let range = 1.0 - tp;
                if range > 1e-12 {
                    m_opp_cash + (m_win - m_opp_cash) * ((p_w - tp) / range)
                } else {
                    m_win
                }
            }
        }
    };

    (1.0 - x) * mwc_dead + x * mwc_live
}

/// Pre-cube (`V`) cubeful match winning chance (folds mover's cube decision when `ctx.can_offer()`).
#[inline]
pub fn match_janowski_mwc_folded(
    probs: &[f64; 5],
    ctx: &MatchContext,
    met: &MatchEquityTable,
    x: f64,
) -> f64 {
    let nd = match_janowski_mwc(probs, ctx, met, x);
    if !ctx.can_offer() {
        return nd;
    }
    let dt = match_janowski_mwc(probs, &ctx.after_take(), met, x);
    let dp = ctx.drop_mwc(met);
    fold_match_cube(nd, dt, dp, true)
}

/// Pre-cube fold in MWC: `max(v_nd, min(v_dt, v_dp))` when `can_offer`, else `v_nd`.
#[inline]
pub fn fold_match_cube(v_nd: f64, v_dt: f64, v_dp: f64, can_offer: bool) -> f64 {
    if !can_offer {
        return v_nd;
    }
    let after_double = v_dt.min(v_dp);
    if after_double > v_nd {
        after_double
    } else {
        v_nd
    }
}

/// Match cube action `(offer_double, opp_takes)` from on-roll player's MWC values.
#[inline]
pub fn match_cube_decision(v_nd: f64, v_dt: f64, v_dp: f64, can_offer: bool) -> (bool, bool) {
    let take = v_dt <= v_dp;
    if !can_offer {
        return (false, take);
    }
    let after_double = v_dt.min(v_dp);
    let offer = after_double > v_nd;
    (offer, take)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn custom_met_validation_and_hash() {
        assert!(MatchEquityTable::custom("empty", 0, vec![], vec![]).is_err());
        assert!(MatchEquityTable::custom("bad_pre", 2, vec![0.5; 3], vec![0.5; 2]).is_err());
        assert!(MatchEquityTable::custom("bad_post", 2, vec![0.5; 4], vec![0.5; 1]).is_err());
        assert!(MatchEquityTable::custom("nan", 1, vec![f64::NAN], vec![0.5]).is_err());
        assert!(MatchEquityTable::custom("inf", 1, vec![0.5], vec![f64::INFINITY]).is_err());
        assert!(MatchEquityTable::custom("neg", 1, vec![-0.01], vec![0.5]).is_err());
        assert!(MatchEquityTable::custom("gt1", 1, vec![0.5], vec![1.01]).is_err());

        let m1 = MatchEquityTable::kazaross_xg2();
        let m2 = MatchEquityTable::kazaross_xg2();
        assert_eq!(m1.id_hash(), m2.id_hash());
        assert_ne!(m1.id_hash(), 0);

        let mut pre = m1.pre_crawford.clone();
        pre[1] += 1e-6;
        let m3 =
            MatchEquityTable::custom("modified", KAZAROSS_MAX_AWAY, pre, m1.post_crawford.clone())
                .unwrap();
        assert_ne!(m1.id_hash(), m3.id_hash());
    }

    #[test]
    fn away_clamping_is_safe_and_symmetric() {
        let met = MatchEquityTable::kazaross_xg2();
        assert_eq!(met.pre_mwc(30, 30), 0.5);
        assert_eq!(met.pre_mwc(30, 5), met.pre_mwc(25, 5));
        assert!((met.pre_mwc(30, 5) + met.pre_mwc(5, 30) - 1.0).abs() < 1e-15);
        assert_eq!(met.post_mwc(30, 1), met.post_mwc(25, 1));
        assert!((met.post_mwc(30, 1) + met.post_mwc(1, 30) - 1.0).abs() < 1e-15);
    }
}
