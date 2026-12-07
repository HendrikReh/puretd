//! Zero-allocation 21-roll expansion with cross-roll board deduplication and
//! root roll expansion (`expand21_dedup`, `expand_roll_root`).
//!
//! Matches `c_api/puretd.c:214-272` (`board_pack`, `pack_hash`, `reply_row`) and
//! `c_api/puretd.c:697-740` (`expand21`), with two key properties:
//! 1. Terminal replies (`board.is_game_over()`) are detected BEFORE encoding or
//!    bearoff lookup and carry their `game_result()` (`1`/`2`/`3`) without a NN row.
//! 2. Forced-pass rolls (`0` legal plays) share a single `switch_turn(board)` row
//!    and record their summed probability weight in `forced_pass_weight`.

use puretd_sys::{
    get_legal_plays, BoardState, Play, BLACK, MAX_PLAYS, NUM_FEATURES_196, NUM_POINTS, WHITE,
};

/// 4-float thermometer LUT for `0..=15` checkers on a point (0-ULP identical to `bg_engine.c:encode_state`).
const THERM_LUT: [[f32; 4]; 16] = [
    [0.0, 0.0, 0.0, 0.0],
    [1.0, 0.0, 0.0, 0.0],
    [1.0, 1.0, 0.0, 0.0],
    [1.0, 1.0, 1.0, 0.0],
    [1.0, 1.0, 1.0, 0.5],
    [1.0, 1.0, 1.0, 1.0],
    [1.0, 1.0, 1.0, 1.5],
    [1.0, 1.0, 1.0, 2.0],
    [1.0, 1.0, 1.0, 2.5],
    [1.0, 1.0, 1.0, 3.0],
    [1.0, 1.0, 1.0, 3.5],
    [1.0, 1.0, 1.0, 4.0],
    [1.0, 1.0, 1.0, 4.5],
    [1.0, 1.0, 1.0, 5.0],
    [1.0, 1.0, 1.0, 5.5],
    [1.0, 1.0, 1.0, 6.0],
];

/// Borne-off count LUT (`k / 15.0f32`) for `0..=15` checkers.
const OFF_LUT: [f32; 16] = [
    0.0 / 15.0,
    1.0 / 15.0,
    2.0 / 15.0,
    3.0 / 15.0,
    4.0 / 15.0,
    5.0 / 15.0,
    6.0 / 15.0,
    7.0 / 15.0,
    8.0 / 15.0,
    9.0 / 15.0,
    10.0 / 15.0,
    11.0 / 15.0,
    12.0 / 15.0,
    13.0 / 15.0,
    14.0 / 15.0,
    1.0,
];

#[inline(always)]
fn therm_quad(n: i32) -> [f32; 4] {
    if (n as u32) <= 15 {
        THERM_LUT[n as usize]
    } else if n > 15 {
        [1.0, 1.0, 1.0, (n - 3) as f32 * 0.5]
    } else {
        [0.0; 4]
    }
}

#[inline(always)]
fn off_f32(n: i32) -> f32 {
    if (n as u32) <= 15 {
        OFF_LUT[n as usize]
    } else {
        (n as f32) / 15.0
    }
}

/// Write `perspective196` features for `board` directly into 196 contiguous uninitialized
/// `f32` slots starting at `dst` without a preceding zero-fill pass.
///
/// Strictly 0-ULP bit-identical to `c_engine::encode_state`.
///
/// # Safety
/// `dst` must be valid for writes of `NUM_FEATURES_196` (`196`) contiguous `f32` values.
#[inline]
pub unsafe fn encode_board_ptr(board: &BoardState, dst: *mut f32) {
    const ZERO4: [f32; 4] = [0.0; 4];
    if board.turn == WHITE {
        for (idx, &v) in board.points.iter().enumerate() {
            let (my, opp) = if v > 0 {
                (therm_quad(v), ZERO4)
            } else if v < 0 {
                (ZERO4, therm_quad(-v))
            } else {
                (ZERO4, ZERO4)
            };
            std::ptr::write_unaligned(dst.add(idx * 4) as *mut [f32; 4], my);
            std::ptr::write_unaligned(dst.add(98 + idx * 4) as *mut [f32; 4], opp);
        }
        *dst.add(96) = (board.bar[WHITE as usize] as f32) * 0.5;
        *dst.add(97) = off_f32(board.off[WHITE as usize]);
        *dst.add(194) = (board.bar[BLACK as usize] as f32) * 0.5;
        *dst.add(195) = off_f32(board.off[BLACK as usize]);
    } else {
        for idx in 0..24 {
            let v = board.points[23 - idx];
            let (my, opp) = if v < 0 {
                (therm_quad(-v), ZERO4)
            } else if v > 0 {
                (ZERO4, therm_quad(v))
            } else {
                (ZERO4, ZERO4)
            };
            std::ptr::write_unaligned(dst.add(idx * 4) as *mut [f32; 4], my);
            std::ptr::write_unaligned(dst.add(98 + idx * 4) as *mut [f32; 4], opp);
        }
        *dst.add(96) = (board.bar[BLACK as usize] as f32) * 0.5;
        *dst.add(97) = off_f32(board.off[BLACK as usize]);
        *dst.add(194) = (board.bar[WHITE as usize] as f32) * 0.5;
        *dst.add(195) = off_f32(board.off[WHITE as usize]);
    }
}

/// Pure-Rust inlined LUT `perspective196` encoder (0-ULP bit-identical to `c_engine::encode_state`).
#[inline]
pub fn encode_board_196(board: &BoardState, out: &mut [f32; NUM_FEATURES_196]) {
    // SAFETY: `out` has length `NUM_FEATURES_196`.
    unsafe {
        encode_board_ptr(board, out.as_mut_ptr());
    }
}

/// Append a `perspective196` feature row directly into `dst`'s spare capacity without double-zeroing.
#[inline]
pub fn push_encoded_board_196(board: &BoardState, dst: &mut Vec<f32>) {
    dst.reserve(NUM_FEATURES_196);
    let old_len = dst.len();
    // SAFETY: `reserve(NUM_FEATURES_196)` guarantees at least 196 spare `f32` elements,
    // and `encode_board_ptr` initializes all 196 slots before `set_len`.
    unsafe {
        let ptr = dst.spare_capacity_mut().as_mut_ptr() as *mut f32;
        encode_board_ptr(board, ptr);
        dst.set_len(old_len + NUM_FEATURES_196);
    }
}

/// The 21 unordered dice rolls `(d1, d2)` (`1 <= d1 <= d2 <= 6`) in fixed order.
pub const DICE_PAIRS: [(i32, i32); 21] = [
    (1, 1),
    (1, 2),
    (1, 3),
    (1, 4),
    (1, 5),
    (1, 6),
    (2, 2),
    (2, 3),
    (2, 4),
    (2, 5),
    (2, 6),
    (3, 3),
    (3, 4),
    (3, 5),
    (3, 6),
    (4, 4),
    (4, 5),
    (4, 6),
    (5, 5),
    (5, 6),
    (6, 6),
];

/// Exact probability weights for the 21 unordered dice rolls (`1/36` doubles, `2/36` non-doubles).
pub const DICE_WEIGHTS: [f64; 21] = [
    1.0 / 36.0,
    2.0 / 36.0,
    2.0 / 36.0,
    2.0 / 36.0,
    2.0 / 36.0,
    2.0 / 36.0,
    1.0 / 36.0,
    2.0 / 36.0,
    2.0 / 36.0,
    2.0 / 36.0,
    2.0 / 36.0,
    1.0 / 36.0,
    2.0 / 36.0,
    2.0 / 36.0,
    2.0 / 36.0,
    1.0 / 36.0,
    2.0 / 36.0,
    2.0 / 36.0,
    1.0 / 36.0,
    2.0 / 36.0,
    1.0 / 36.0,
];

/// Integer dice multiplicities (`1.0` for doubles, `2.0` for non-doubles, sum `36.0`).
pub const DICE_MULTIPLICITIES: [f64; 21] = [
    1.0, 2.0, 2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 2.0, 1.0, 2.0, 2.0, 1.0,
    2.0, 1.0,
];

/// Open-addressed dedup table size (`DD_SLOTS` in `puretd.c:108`: 4096 slots = 32 KB, L1d-resident).
pub const DD_SLOTS: usize = 4096;
const DD_MASK: usize = DD_SLOTS - 1;
const DD_MAX_INSERT: usize = DD_SLOTS / 2;

/// Pack a `BoardState` into 4 `u64` words (points, bar, off, turn), matching `puretd.c:214-224`.
#[inline]
pub fn pack_board(s: &BoardState) -> [u64; 4] {
    let mut b = [0u8; 32];
    for i in 0..NUM_POINTS {
        b[i] = s.points[i] as u8;
    }
    b[24] = s.bar[0] as u8;
    b[25] = s.bar[1] as u8;
    b[26] = s.off[0] as u8;
    b[27] = s.off[1] as u8;
    b[28] = s.turn as u8;
    [
        u64::from_ne_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
        u64::from_ne_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        u64::from_ne_bytes([b[16], b[17], b[18], b[19], b[20], b[21], b[22], b[23]]),
        u64::from_ne_bytes([b[24], b[25], b[26], b[27], b[28], b[29], b[30], b[31]]),
    ]
}

/// Fast 32-bit hash over a packed board key, matching `puretd.c:226-233`.
#[inline]
pub fn pack_hash(k: &[u64; 4]) -> u32 {
    let mut h = k[0].wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= k[1].wrapping_mul(0xC2B2_AE3D_27D4_EB4F) >> 7;
    h ^= k[2].wrapping_mul(0x1656_67B1_9E37_79F9) >> 13;
    h ^= k[3].wrapping_mul(0x27D4_EB2F_1656_67C5) >> 19;
    h ^= h >> 32;
    h as u32
}

/// Index into the 21-roll arrays for unordered dice `{a, b}` (`1..=6`).
#[inline]
pub const fn dice_index(a: i32, b: i32) -> usize {
    let (lo, hi) = if a < b { (a, b) } else { (b, a) };
    ((lo - 1) * (14 - lo) / 2 + (hi - lo)) as usize
}

/// One reply entry produced by [`expand21_dedup`] or [`expand_roll_root`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ReplyRef {
    /// Index into `ExpandScratch::unique_boards` / `feats196`, or [`Self::TERMINAL_IDX`] if terminal.
    pub unique_idx: u32,
    /// Terminal `game_result()` (`1` single, `2` gammon, `3` backgammon), or `0` if non-terminal.
    pub terminal_gr: u8,
}

impl ReplyRef {
    pub const TERMINAL_IDX: u32 = u32::MAX;

    #[inline]
    pub const fn terminal(gr: i32) -> Self {
        Self {
            unique_idx: Self::TERMINAL_IDX,
            terminal_gr: gr as u8,
        }
    }

    #[inline]
    pub const fn non_terminal(unique_idx: u32) -> Self {
        Self {
            unique_idx,
            terminal_gr: 0,
        }
    }

    #[inline]
    pub const fn is_terminal(self) -> bool {
        self.unique_idx == Self::TERMINAL_IDX
    }
}

/// Reusable heap-allocated scratch space for 21-roll and root expansions.
///
/// Zero heap allocations after warm-up. `plays` is heap-allocated (`MAX_PLAYS * sizeof(Play)`
/// ≈ 608 KB) and must never be placed on thread stacks.
pub struct ExpandScratch {
    /// Heap-allocated legal-play buffer (`MAX_PLAYS` slots).
    pub plays: Box<[Play]>,
    /// Reply slice boundaries for the 21 rolls: roll `k` is `roll_offsets[k]..roll_offsets[k + 1]`.
    pub roll_offsets: [usize; 22],
    /// Whether roll `k` (`0..21`) had 0 legal plays (forced pass).
    pub roll_is_pass: [bool; 21],
    /// Total probability weight of forced-pass rolls (`sum of DICE_WEIGHTS[k]` where `roll_is_pass[k]`).
    pub forced_pass_weight: f64,
    /// Unique index of `board.switched_turn()` if at least one roll forced a pass.
    pub forced_pass_unique_idx: Option<u32>,
    /// Flat reply references across all 21 rolls (or root plays).
    pub replies: Vec<ReplyRef>,
    /// Deduplicated non-terminal successor boards, in insertion order.
    pub unique_boards: Vec<BoardState>,
    /// Packed keys parallel to `unique_boards`.
    pub unique_keys: Vec<[u64; 4]>,
    /// Contiguous `perspective196` feature rows parallel to `unique_boards`
    /// (`unique_boards.len() * NUM_FEATURES_196` floats).
    pub feats196: Vec<f32>,
    // Generation-stamped open-addressed dedup table (L1d-resident).
    dd_row: Box<[u32]>,
    dd_gen: Box<[u32]>,
    dd_cur: u32,
    dd_count: usize,
}

impl Default for ExpandScratch {
    fn default() -> Self {
        Self::new()
    }
}

impl ExpandScratch {
    /// Allocate reusable expansion scratch with generous initial capacities.
    pub fn new() -> Self {
        Self {
            plays: vec![Play::default(); MAX_PLAYS].into_boxed_slice(),
            roll_offsets: [0; 22],
            roll_is_pass: [false; 21],
            forced_pass_weight: 0.0,
            forced_pass_unique_idx: None,
            replies: Vec::with_capacity(2048),
            unique_boards: Vec::with_capacity(1024),
            unique_keys: Vec::with_capacity(1024),
            feats196: Vec::with_capacity(1024 * NUM_FEATURES_196),
            dd_row: vec![0u32; DD_SLOTS].into_boxed_slice(),
            dd_gen: vec![0u32; DD_SLOTS].into_boxed_slice(),
            dd_cur: 0,
            dd_count: 0,
        }
    }

    /// Number of unique non-terminal boards encoded in `unique_boards` / `feats196`.
    #[inline]
    pub fn num_unique(&self) -> usize {
        self.unique_boards.len()
    }

    /// Slice of `ReplyRef`s belonging to roll `k` (`0..21`).
    #[inline]
    pub fn roll_replies(&self, k: usize) -> &[ReplyRef] {
        &self.replies[self.roll_offsets[k]..self.roll_offsets[k + 1]]
    }

    /// 196-feature slice for unique board `idx`.
    #[inline]
    pub fn feat_row(&self, idx: usize) -> &[f32] {
        let start = idx * NUM_FEATURES_196;
        &self.feats196[start..start + NUM_FEATURES_196]
    }

    #[inline]
    fn dedup_begin(&mut self) {
        self.dd_cur = self.dd_cur.wrapping_add(1);
        if self.dd_cur == 0 {
            self.dd_gen.fill(0);
            self.dd_cur = 1;
        }
        self.dd_count = 0;
    }

    #[inline]
    fn clear_outputs(&mut self) {
        self.replies.clear();
        self.unique_boards.clear();
        self.unique_keys.clear();
        self.feats196.clear();
        self.roll_offsets = [0; 22];
        self.roll_is_pass = [false; 21];
        self.forced_pass_weight = 0.0;
        self.forced_pass_unique_idx = None;
    }

    #[inline]
    fn push_encoded(&mut self, board: &BoardState, key: [u64; 4]) -> u32 {
        let idx = self.unique_boards.len() as u32;
        self.unique_boards.push(*board);
        self.unique_keys.push(key);
        push_encoded_board_196(board, &mut self.feats196);
        idx
    }

    #[inline]
    fn insert_reply_board(&mut self, board: &BoardState, dedup: bool) -> u32 {
        let key = pack_board(board);
        if dedup {
            let mut p = (pack_hash(&key) as usize) & DD_MASK;
            loop {
                if self.dd_gen[p] != self.dd_cur {
                    let row = self.push_encoded(board, key);
                    if self.dd_count < DD_MAX_INSERT {
                        self.dd_gen[p] = self.dd_cur;
                        self.dd_row[p] = row;
                        self.dd_count += 1;
                    }
                    return row;
                }
                let existing = self.dd_row[p];
                if self.unique_keys[existing as usize] == key {
                    return existing;
                }
                p = (p + 1) & DD_MASK;
            }
        }
        self.push_encoded(board, key)
    }
}

/// Expand all 21 unordered dice rolls from `board` with cross-roll board deduplication.
///
/// - Terminals (`rs.is_game_over()`) are detected BEFORE encoding and stored as
///   `ReplyRef::terminal(rs.game_result())`.
/// - Forced-pass rolls (`0` legal plays) share a single `board.switched_turn()` row
///   and accumulate `scratch.forced_pass_weight`.
/// - Non-terminal successor boards are deduplicated across all 21 rolls and encoded
///   contiguously into `scratch.feats196`.
pub fn expand21_dedup(board: &BoardState, scratch: &mut ExpandScratch) {
    expand21_with_dedup(board, scratch, true);
}

/// Expand all 21 unordered dice rolls from `board`, with configurable cross-roll dedup.
///
/// Passing `dedup = false` is useful for testing 0-ULP dedup equivalence.
pub fn expand21_with_dedup(board: &BoardState, scratch: &mut ExpandScratch, dedup: bool) {
    scratch.clear_outputs();
    if dedup {
        scratch.dedup_begin();
    }

    let mut pass_board: Option<BoardState> = None;

    for (k, &(d1, d2)) in DICE_PAIRS.iter().enumerate() {
        scratch.roll_offsets[k] = scratch.replies.len();
        let n = get_legal_plays(board, d1, d2, &mut scratch.plays);
        if n == 0 {
            scratch.roll_is_pass[k] = true;
            scratch.forced_pass_weight += DICE_WEIGHTS[k];
            let idx = if dedup {
                if let Some(existing) = scratch.forced_pass_unique_idx {
                    existing
                } else {
                    let back = *pass_board.get_or_insert_with(|| board.switched_turn());
                    let idx = scratch.insert_reply_board(&back, true);
                    scratch.forced_pass_unique_idx = Some(idx);
                    idx
                }
            } else {
                let back = *pass_board.get_or_insert_with(|| board.switched_turn());
                let idx = scratch.insert_reply_board(&back, false);
                if scratch.forced_pass_unique_idx.is_none() {
                    scratch.forced_pass_unique_idx = Some(idx);
                }
                idx
            };
            scratch.replies.push(ReplyRef::non_terminal(idx));
            continue;
        }

        scratch.replies.reserve(n);
        for i in 0..n {
            let rs = scratch.plays[i].resulting_state;
            if rs.is_game_over() {
                scratch.replies.push(ReplyRef::terminal(rs.game_result()));
            } else {
                let idx = scratch.insert_reply_board(&rs, dedup);
                scratch.replies.push(ReplyRef::non_terminal(idx));
            }
        }
    }
    scratch.roll_offsets[21] = scratch.replies.len();
}

/// Expand all legal root plays for `(d1, d2)` into `scratch.plays[..n]` and encode
/// every non-terminal resulting board into `scratch.unique_boards` / `scratch.feats196`.
///
/// Terminal root plays are detected BEFORE encoding and recorded as `ReplyRef::terminal(gr)`
/// in `scratch.replies[i]`. Returns `n` (`0` on a forced pass).
pub fn expand_roll_root(
    board: &BoardState,
    d1: i32,
    d2: i32,
    scratch: &mut ExpandScratch,
) -> usize {
    scratch.clear_outputs();
    let n = get_legal_plays(board, d1, d2, &mut scratch.plays);
    if n == 0 {
        return 0;
    }
    scratch.replies.reserve(n);
    for i in 0..n {
        let rs = scratch.plays[i].resulting_state;
        if rs.is_game_over() {
            scratch.replies.push(ReplyRef::terminal(rs.game_result()));
        } else {
            let key = pack_board(&rs);
            let idx = scratch.push_encoded(&rs, key);
            scratch.replies.push(ReplyRef::non_terminal(idx));
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use puretd_sys::WHITE;

    #[test]
    fn dice_index_matches_dice_pairs() {
        for (idx, &(d1, d2)) in DICE_PAIRS.iter().enumerate() {
            assert_eq!(dice_index(d1, d2), idx);
            assert_eq!(dice_index(d2, d1), idx);
        }
        let sum_w: f64 = DICE_WEIGHTS.iter().sum();
        assert!((sum_w - 1.0).abs() < 1e-15);
    }

    #[test]
    fn expand21_dedup_reduces_rows_on_initial_board() {
        let board = BoardState::initial();
        let mut s_dedup = ExpandScratch::new();
        let mut s_raw = ExpandScratch::new();
        expand21_dedup(&board, &mut s_dedup);
        expand21_with_dedup(&board, &mut s_raw, false);

        assert_eq!(s_dedup.replies.len(), s_raw.replies.len());
        assert_eq!(s_dedup.roll_offsets, s_raw.roll_offsets);
        assert_eq!(s_dedup.forced_pass_weight, 0.0);
        assert!(s_dedup.num_unique() < s_raw.num_unique());

        // Every reply maps to the exact same BoardState.
        for (a, b) in s_dedup.replies.iter().zip(s_raw.replies.iter()) {
            assert_eq!(a.is_terminal(), b.is_terminal());
            if !a.is_terminal() {
                assert_eq!(
                    s_dedup.unique_boards[a.unique_idx as usize],
                    s_raw.unique_boards[b.unique_idx as usize]
                );
            }
        }
    }

    #[test]
    fn expand21_dance_state_groups_all_21_rolls() {
        let mut s = BoardState::default();
        for p in &mut s.points[18..24] {
            *p = -2;
        }
        s.points[11] = -3;
        s.points[5] = 5;
        s.points[7] = 3;
        s.points[12] = 5;
        s.bar = [2, 0];
        s.off = [0, 0];
        s.turn = WHITE;

        let mut scratch = ExpandScratch::new();
        expand21_dedup(&s, &mut scratch);

        assert!((scratch.forced_pass_weight - 1.0).abs() < 1e-15);
        assert_eq!(scratch.num_unique(), 1);
        assert_eq!(scratch.forced_pass_unique_idx, Some(0));
        assert_eq!(scratch.unique_boards[0], s.switched_turn());
        for k in 0..21 {
            assert!(scratch.roll_is_pass[k]);
            assert_eq!(scratch.roll_replies(k).len(), 1);
            assert_eq!(scratch.roll_replies(k)[0].unique_idx, 0);
        }
    }

    #[test]
    fn encode_board_196_lut_is_zero_ulp_bit_identical_to_c_encode_state() {
        use puretd_sys::encode_state;

        let check_board = |b: &BoardState| {
            let mut c_out = [0.0f32; NUM_FEATURES_196];
            encode_state(b, &mut c_out);

            let mut rs_out = [f32::NAN; NUM_FEATURES_196];
            encode_board_196(b, &mut rs_out);

            let mut vec_out: Vec<f32> = Vec::with_capacity(NUM_FEATURES_196 * 2);
            push_encoded_board_196(b, &mut vec_out);
            push_encoded_board_196(b, &mut vec_out);

            for i in 0..NUM_FEATURES_196 {
                assert_eq!(
                    rs_out[i].to_bits(),
                    c_out[i].to_bits(),
                    "encode_board_196 mismatch at col {i} turn={}",
                    b.turn
                );
                assert_eq!(
                    vec_out[i].to_bits(),
                    c_out[i].to_bits(),
                    "push_encoded_board_196 row 0 mismatch at col {i}"
                );
                assert_eq!(
                    vec_out[NUM_FEATURES_196 + i].to_bits(),
                    c_out[i].to_bits(),
                    "push_encoded_board_196 row 1 mismatch at col {i}"
                );
            }
        };

        // Initial board in both turns.
        let mut init = BoardState::initial();
        check_board(&init);
        init.turn = BLACK;
        check_board(&init);

        // Edge boards: 15 checkers stacked on a single point, on bar, borne off, all counts 0..=15.
        for turn in [WHITE, BLACK] {
            for k in 0..=15i32 {
                let mut b = BoardState {
                    points: [0; 24],
                    bar: [k, 15 - k],
                    off: [15 - k, k],
                    turn,
                };
                check_board(&b);
                for pt in [0usize, 5, 11, 12, 18, 23] {
                    b = BoardState {
                        points: [0; 24],
                        bar: [0, 0],
                        off: [15 - k, 15 - k],
                        turn,
                    };
                    b.points[pt] = k;
                    if pt != 23 - pt {
                        b.points[23 - pt] = -k;
                    }
                    check_board(&b);
                }
            }
        }

        // 1,000 random valid boards across both turns.
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        let mut next_u64 = || {
            seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = seed;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for _ in 0..1000 {
            let mut b = BoardState {
                points: [0; 24],
                bar: [0; 2],
                off: [0; 2],
                turn: (next_u64() & 1) as i32,
            };
            // Place 15 white checkers randomly (points 0..24, bar, off) avoiding overlap.
            let mut w_pts = [false; 24];
            for _ in 0..15 {
                let r = (next_u64() % 26) as usize;
                if r < 24 {
                    b.points[r] += 1;
                    w_pts[r] = true;
                } else if r == 24 {
                    b.bar[0] += 1;
                } else {
                    b.off[0] += 1;
                }
            }
            for _ in 0..15 {
                let r = (next_u64() % 26) as usize;
                if r < 24 && !w_pts[r] {
                    b.points[r] -= 1;
                } else if r == 24 {
                    b.bar[1] += 1;
                } else {
                    b.off[1] += 1;
                }
            }
            check_board(&b);
        }
    }
}
