//! Zero-allocation pure-Rust bearoff table reader & evaluator over `"BGBO"` v1 files.
//!
//! Mirrors `c_api/puretd_janowski.c` (`bgc_bearoff_open`, `exact_probs5`,
//! `exact_tier`, `race_dp3`, `ts_wnd`, `ts_P`, `ts_V`, `haz_equity`,
//! `bgc_bo_*`, and `bgc_i_bo_may_reach`) with zero heap allocations on all hot
//! lookup paths and strict terminal guards (`board.is_game_over()`).

use std::fmt;
use std::fs::File;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::ptr::{self, NonNull};
use std::slice;

use puretd_nn::CubePerspective;
use puretd_sys::{get_legal_plays, BoardState, Play, BLACK, MAX_PLAYS, WHITE};

use crate::bearoff::lookup::{
    is_bearoff_candidate, BearoffJanEval, BearoffLookup, BearoffPlayoutEval, BearoffScratch,
    BearoffTier, BO_R_MAX, HAZ_CACHE_SLOTS,
};

const BO_N: usize = 15;
const N_POINTS: usize = 6;
const HEADER_BYTES: usize = 24;

const PERSP_CENTERED: usize = 0;
const PERSP_MINE: usize = 1;
const PERSP_THEIRS: usize = 2;

const FLIP: [usize; 3] = [PERSP_CENTERED, PERSP_THEIRS, PERSP_MINE];

/// Dice probabilities for `d1 = 1..=6, d2 = d1..=6` (matches `DP21` in `puretd_janowski.c`).
const DP21: [f64; 21] = [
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

/// Error returned when opening or validating a `"BGBO"` bearoff table file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BearoffError {
    message: String,
}

impl BearoffError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }

    /// Human-readable error message.
    #[inline]
    pub fn message(&self) -> &str {
        &self.message
    }
}

impl fmt::Display for BearoffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BearoffError {}

/// RAII guard for a read-only POSIX `mmap` region.
struct MmapRegion {
    ptr: NonNull<u8>,
    len: usize,
}

impl MmapRegion {
    fn map_readonly(file: &File, len: usize, path: &Path) -> Result<Self, BearoffError> {
        // SAFETY: `file` is an open read-only descriptor of length `len > 0`.
        let raw = unsafe {
            libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if raw == libc::MAP_FAILED || raw.is_null() {
            return Err(BearoffError::new(format!(
                "BearoffStore::open: {}: mmap failed ({})",
                path.display(),
                std::io::Error::last_os_error()
            )));
        }
        // SAFETY: Checked non-null and not `MAP_FAILED`.
        let ptr = unsafe { NonNull::new_unchecked(raw.cast::<u8>()) };
        Ok(Self { ptr, len })
    }

    #[inline]
    fn as_bytes(&self) -> &[u8] {
        // SAFETY: `self.ptr` points to `self.len` immutable mapped bytes for the lifetime of `self`.
        unsafe { slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` and `self.len` came from a successful `libc::mmap` call.
        unsafe {
            libc::munmap(self.ptr.as_ptr().cast(), self.len);
        }
    }
}

// SAFETY: `MmapRegion` is a `PROT_READ` mapping whose bytes are immutable after creation.
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

/// Read-only, `Send + Sync` bearoff table store backed by an `mmap`'d `"BGBO"` v1 file.
pub struct BearoffStore {
    map: MmapRegion,
    n_os: usize,
    n_ts: usize,
    ts_max: usize,
    off_f: usize,
    off_g: usize,
    off_ts_counts: usize,
    off_p: usize,
    off_v: usize,
    os_idx: Box<[i32]>,
    ts_idx: Box<[i32]>,
    zero_ts: usize,
    nc: [[usize; BO_N + 1]; N_POINTS + 1],
}

#[derive(Debug, Clone, Copy)]
struct BoView {
    me: [usize; N_POINTS],
    opp: [usize; N_POINTS],
    off_me: i32,
    off_opp: i32,
}

#[derive(Debug, Clone, Copy)]
enum TierRef {
    None,
    TwoSided(usize, usize),
    Hazard(usize, usize),
}

impl BearoffStore {
    /// Open and memory-map a `"BGBO"` version-1 bearoff file written by
    /// `bearoff.export_c_tables` or `examples/build_bearoff.rs`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, BearoffError> {
        let path = path.as_ref();
        if !cfg!(target_endian = "little") {
            return Err(BearoffError::new("BearoffStore::open: big-endian host"));
        }
        let file = File::open(path).map_err(|e| {
            BearoffError::new(format!(
                "BearoffStore::open: cannot open {}: {e}",
                path.display()
            ))
        })?;
        let meta = file.metadata().map_err(|e| {
            BearoffError::new(format!(
                "BearoffStore::open: cannot stat {}: {e}",
                path.display()
            ))
        })?;
        let file_len = usize::try_from(meta.len()).map_err(|_| {
            BearoffError::new(format!(
                "BearoffStore::open: {}: file too large",
                path.display()
            ))
        })?;
        if file_len < HEADER_BYTES {
            return Err(BearoffError::new(format!(
                "BearoffStore::open: {}: too short ({file_len} bytes)",
                path.display()
            )));
        }

        let map = MmapRegion::map_readonly(&file, file_len, path)?;
        drop(file);

        let b = map.as_bytes();
        if &b[0..4] != b"BGBO" || read_u32_le(b, 4) != 1 {
            return Err(BearoffError::new(format!(
                "BearoffStore::open: {}: not a BGBO version 1 file",
                path.display()
            )));
        }

        let nc = build_nc();
        let n_os = read_u32_le(b, 8) as usize;
        let r_max = read_u32_le(b, 12) as usize;
        let n_ts = read_u32_le(b, 16) as usize;
        let ts_max = read_u32_le(b, 20) as usize;

        if n_os != nc[N_POINTS][BO_N]
            || r_max != BO_R_MAX
            || !(1..=BO_N).contains(&ts_max)
            || n_ts != nc[N_POINTS][ts_max]
        {
            return Err(BearoffError::new(format!(
                "BearoffStore::open: {}: unexpected sizes (n_os={n_os}, R={r_max}, n_ts={n_ts}, ts_max={ts_max})",
                path.display()
            )));
        }

        let os_counts_bytes = n_os.checked_mul(N_POINTS);
        let f_bytes = n_os.checked_mul(BO_R_MAX).and_then(|v| v.checked_mul(4));
        let g_bytes = f_bytes;
        let ts_counts_bytes = n_ts.checked_mul(N_POINTS);
        let ts_pairs = n_ts.checked_mul(n_ts);
        let p_bytes = ts_pairs.and_then(|v| v.checked_mul(4));
        let v_bytes = ts_pairs.and_then(|v| v.checked_mul(12));

        let need = (|| {
            let mut o = HEADER_BYTES;
            o = o.checked_add(os_counts_bytes?)?;
            o = o.checked_add(f_bytes?)?;
            o = o.checked_add(g_bytes?)?;
            o = o.checked_add(ts_counts_bytes?)?;
            o = o.checked_add(p_bytes?)?;
            o = o.checked_add(v_bytes?)?;
            Some(o)
        })()
        .ok_or_else(|| {
            BearoffError::new(format!(
                "BearoffStore::open: {}: table size overflow",
                path.display()
            ))
        })?;

        if file_len != need {
            return Err(BearoffError::new(format!(
                "BearoffStore::open: {}: {file_len} bytes, expected {need}",
                path.display()
            )));
        }

        let mut o = HEADER_BYTES;
        let off_os_counts = o;
        o += n_os * N_POINTS;
        let off_f = o;
        o += n_os * BO_R_MAX * 4;
        let off_g = o;
        o += n_os * BO_R_MAX * 4;
        let off_ts_counts = o;
        o += n_ts * N_POINTS;
        let off_p = o;
        o += n_ts * n_ts * 4;
        let off_v = o;

        let os_idx = rank_table(
            &nc,
            &b[off_os_counts..off_os_counts + n_os * N_POINTS],
            n_os,
            BO_N,
        )
        .ok_or_else(|| {
            BearoffError::new(format!(
                "BearoffStore::open: {}: one-sided position list is incomplete",
                path.display()
            ))
        })?;
        let ts_idx = rank_table(
            &nc,
            &b[off_ts_counts..off_ts_counts + n_ts * N_POINTS],
            n_ts,
            ts_max,
        )
        .ok_or_else(|| {
            BearoffError::new(format!(
                "BearoffStore::open: {}: two-sided position list is incomplete",
                path.display()
            ))
        })?;

        let zero_ts = ts_idx[0] as usize;

        Ok(Self {
            map,
            n_os,
            n_ts,
            ts_max,
            off_f,
            off_g,
            off_ts_counts,
            off_p,
            off_v,
            os_idx,
            ts_idx,
            zero_ts,
            nc,
        })
    }

    /// Number of one-sided positions (`C(21, 6) = 54,264`).
    #[inline]
    pub fn n_os(&self) -> usize {
        self.n_os
    }

    /// Number of two-sided positions (`C(ts_max + 6, 6) = 3,003` for `ts_max = 8`).
    #[inline]
    pub fn n_ts(&self) -> usize {
        self.n_ts
    }

    /// Maximum checkers per side in the two-sided table (typically `8`).
    #[inline]
    pub fn ts_max(&self) -> usize {
        self.ts_max
    }

    /// Length of one-sided roll-to-clear distributions (`24`).
    #[inline]
    pub fn r_max(&self) -> usize {
        BO_R_MAX
    }

    /// Unaligned little-endian `f32` read widened to `f64` (matches `ldf` in `puretd_janowski.c`).
    ///
    /// Note that `P` and `V` sit at 2-byte-aligned offsets because `n_ts * 6 = 18,018` is not
    /// divisible by 4, so unaligned byte reads are required for soundness.
    #[inline]
    fn ldf(&self, base_off: usize, elem_idx: usize) -> f64 {
        let bytes = self.map.as_bytes();
        let off = base_off + 4 * elem_idx;
        let raw = [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        f32::from_le_bytes(raw) as f64
    }

    #[inline]
    fn bo_rank(&self, c: &[usize; N_POINTS], nmax: usize) -> usize {
        bo_rank_nc(&self.nc, c, nmax)
    }

    #[inline]
    fn os_row(&self, c: &[usize; N_POINTS]) -> usize {
        self.os_idx[self.bo_rank(c, BO_N)] as usize
    }

    #[inline]
    fn ts_row(&self, c: &[usize; N_POINTS]) -> usize {
        self.ts_idx[self.bo_rank(c, self.ts_max)] as usize
    }

    #[inline]
    fn os_dist(&self, base_off: usize, row: usize) -> [f64; BO_R_MAX] {
        let mut d = [0.0_f64; BO_R_MAX];
        let start = row * BO_R_MAX;
        for (r, slot) in d.iter_mut().enumerate() {
            *slot = self.ldf(base_off, start + r);
        }
        d
    }

    #[inline]
    fn ts_v(&self, a: usize, b: usize, persp: usize) -> f64 {
        self.ldf(self.off_v, (a * self.n_ts + b) * 3 + persp)
    }

    #[inline]
    fn ts_p(&self, a: usize, b: usize) -> f64 {
        self.ldf(self.off_p, a * self.n_ts + b)
    }

    #[inline]
    fn os_win_prob(&self, im: usize, io: usize) -> f64 {
        let fm = self.os_dist(self.off_f, im);
        let fo = self.os_dist(self.off_f, io);
        let fo_cdf = cumsum(&fo);
        let mut s = 0.0_f64;
        for r in 0..BO_R_MAX {
            let surv = if r > 0 { 1.0 - fo_cdf[r - 1] } else { 1.0 };
            s += fm[r] * surv;
        }
        s
    }

    #[inline]
    fn exact_probs5_from_view(&self, v: &BoView) -> [f64; 5] {
        let im = self.os_row(&v.me);
        let io = self.os_row(&v.opp);
        let fm = self.os_dist(self.off_f, im);
        let fo = self.os_dist(self.off_f, io);
        let fo_cdf = cumsum(&fo);

        let mut p = [0.0_f64; 5];
        let mut s = 0.0_f64;
        for r in 0..BO_R_MAX {
            let surv = if r > 0 { 1.0 - fo_cdf[r - 1] } else { 1.0 };
            s += fm[r] * surv;
        }
        p[0] = s;

        if v.off_opp == 0 {
            let go = self.os_dist(self.off_g, io);
            let go_cdf = cumsum(&go);
            let mut sg = 0.0_f64;
            for r in 0..BO_R_MAX {
                let surv = if r > 0 { 1.0 - go_cdf[r - 1] } else { 1.0 };
                sg += fm[r] * surv;
            }
            p[1] = sg;
        }

        if v.off_me == 0 {
            let gm = self.os_dist(self.off_g, im);
            let gm_cdf = cumsum(&gm);
            let mut sl = 0.0_f64;
            for r in 0..BO_R_MAX {
                sl += fo[r] * (1.0 - gm_cdf[r]);
            }
            p[3] = sl;
        }

        p
    }

    #[inline]
    fn exact_tier_from_view(&self, v: &BoView, hazard: bool) -> TierRef {
        if v.off_me >= BO_N as i32 || v.off_opp >= BO_N as i32 {
            return TierRef::None;
        }
        if sum6(&v.me) <= self.ts_max && sum6(&v.opp) <= self.ts_max {
            let a = self.ts_row(&v.me);
            let b = self.ts_row(&v.opp);
            return TierRef::TwoSided(a, b);
        }
        if !hazard || v.off_me == 0 || v.off_opp == 0 {
            return TierRef::None;
        }
        let a = self.os_row(&v.me);
        let b = self.os_row(&v.opp);
        let mut s = 0.0_f64;
        let start = a * BO_R_MAX;
        for r in 0..BO_R_MAX {
            s += self.ldf(self.off_f, start + r);
        }
        if s < 0.5 {
            TierRef::None
        } else {
            TierRef::Hazard(a, b)
        }
    }

    #[inline]
    fn exact_tier_ref(&self, board: &BoardState, hazard: bool) -> TierRef {
        if is_terminal(board) {
            return TierRef::None;
        }
        let Some(v) = view_state_fast(board) else {
            return TierRef::None;
        };
        self.exact_tier_from_view(&v, hazard)
    }

    /// Zero-allocation conditional-hazard DP (`race_dp3` in `puretd_janowski.c`).
    ///
    /// Notice that in `race_W`/`race_V` starting from `(x=0, k=0, j=0)`, every reachable
    /// state has `j == k` when `x == 0` (side A) and `j == k + 1` when `x == 1` (side B),
    /// forming a 1D chain of length `BO_R_MAX` that evaluates bottom-up in O(`BO_R_MAX`)
    /// with identical IEEE-754 operations and zero heap or memo-clear overhead.
    fn race_dp3(&self, im: usize, io: usize) -> [f64; 3] {
        let fm = self.os_dist(self.off_f, im);
        let fo = self.os_dist(self.off_f, io);
        let hm = hazards(&fm);
        let ho = hazards(&fo);

        // V_a(BO_R_MAX, BO_R_MAX, c) == 1.0 for all c (since h = 1.0 at k >= BO_R_MAX).
        let mut v_a = [1.0_f64; 3];

        for k in (0..BO_R_MAX).rev() {
            let hb = ho[k];
            let w_b = if hb >= 1.0 {
                [1.0_f64; 3]
            } else {
                let one_minus = 1.0 - hb;
                [
                    hb - one_minus * v_a[FLIP[0]],
                    hb - one_minus * v_a[FLIP[1]],
                    hb - one_minus * v_a[FLIP[2]],
                ]
            };
            let v_b = fold_dp_v(w_b);

            let ha = hm[k];
            let w_a = if ha >= 1.0 {
                [1.0_f64; 3]
            } else {
                let one_minus = 1.0 - ha;
                [
                    ha - one_minus * v_b[FLIP[0]],
                    ha - one_minus * v_b[FLIP[1]],
                    ha - one_minus * v_b[FLIP[2]],
                ]
            };

            if k == 0 {
                return w_a;
            }
            v_a = fold_dp_v(w_a);
        }

        unreachable!("BO_R_MAX > 0")
    }

    /// Direct-mapped 1024-slot cached `race_dp3` lookup (`haz_cached` in `puretd_janowski.c`).
    fn haz_cached(&self, a: usize, b: usize, scratch: &mut BearoffScratch) -> [f64; 3] {
        let ai = a as i32;
        let bi = b as i32;
        let idx = ((a as u32).wrapping_mul(40503).wrapping_add(b as u32)) as usize
            & (HAZ_CACHE_SLOTS - 1);
        if idx < scratch.haz_cache.len() {
            let slot = scratch.haz_cache[idx];
            if slot.a == ai && slot.b == bi {
                return slot.dp;
            }
        }
        let dp = self.race_dp3(a, b);
        if !dp[0].is_nan() && idx < scratch.haz_cache.len() {
            scratch.haz_cache[idx].a = ai;
            scratch.haz_cache[idx].b = bi;
            scratch.haz_cache[idx].dp = dp;
        }
        dp
    }

    /// Window-free two-sided values (`ts_wnd` in `puretd_janowski.c`) using caller `plays`.
    fn ts_wnd(&self, ia: usize, ib: usize, plays: &mut [Play]) -> [f64; 3] {
        debug_assert!(plays.len() >= MAX_PLAYS);
        let bytes = self.map.as_bytes();
        let mut st = BoardState {
            points: [0; 24],
            bar: [0; 2],
            off: [0; 2],
            turn: WHITE,
        };
        let counts_off = self.off_ts_counts + N_POINTS * ia;
        for j in 0..N_POINTS {
            st.points[j] = i32::from(bytes[counts_off + j]);
        }
        st.points[23] = -15;

        let vb = ib * self.n_ts * 3;
        let mut wnd = [0.0_f64; 3];
        let mut k = 0usize;
        for d1 in 1..=6 {
            for d2 in d1..=6 {
                let pd = DP21[k];
                k += 1;
                let n = get_legal_plays(&st, d1, d2, plays);
                let mut m = [f64::INFINITY; 3];
                let mut clears = false;
                for play in &plays[..n] {
                    let mut c = [0usize; N_POINTS];
                    for j in 0..N_POINTS {
                        let q = play.resulting_state.points[j];
                        c[j] = if q > 0 { q as usize } else { 0 };
                    }
                    let s = self.ts_row(&c);
                    if s == self.zero_ts {
                        clears = true;
                        break;
                    }
                    for (q, slot) in m.iter_mut().enumerate() {
                        let val = self.ldf(self.off_v, vb + s * 3 + q);
                        if val < *slot {
                            *slot = val;
                        }
                    }
                }
                if clears {
                    wnd[0] += pd;
                    wnd[1] += pd;
                    wnd[2] += pd;
                    continue;
                }
                wnd[PERSP_CENTERED] += pd * (-m[PERSP_CENTERED]);
                wnd[PERSP_MINE] += pd * (-m[PERSP_THEIRS]);
                wnd[PERSP_THEIRS] += pd * (-m[PERSP_MINE]);
            }
        }
        wnd
    }
}

impl BearoffLookup for BearoffStore {
    fn exact_tier(&self, board: &BoardState, hazard: bool) -> BearoffTier {
        match self.exact_tier_ref(board, hazard) {
            TierRef::None => BearoffTier::None,
            TierRef::TwoSided(_, _) => BearoffTier::TwoSided,
            TierRef::Hazard(_, _) => BearoffTier::Hazard,
        }
    }

    fn exact_probs5(&self, board: &BoardState) -> Option<[f64; 5]> {
        if is_terminal(board) {
            return None;
        }
        let v = view_state_fast(board)?;
        Some(self.exact_probs5_from_view(&v))
    }

    fn ts_win_prob(&self, board: &BoardState) -> Option<f64> {
        if is_terminal(board) {
            return None;
        }
        let v = view_state_fast(board)?;
        if sum6(&v.me) > self.ts_max || sum6(&v.opp) > self.ts_max {
            return None;
        }
        let a = self.ts_row(&v.me);
        let b = self.ts_row(&v.opp);
        Some(self.ts_p(a, b))
    }

    fn exact_prob5_with_ts(&self, board: &BoardState) -> Option<([f64; 5], bool)> {
        if is_terminal(board) {
            return None;
        }
        let v = view_state_fast(board)?;
        if sum6(&v.me) <= self.ts_max && sum6(&v.opp) <= self.ts_max {
            let a = self.ts_row(&v.me);
            let b = self.ts_row(&v.opp);
            return Some(([self.ts_p(a, b), 0.0, 0.0, 0.0, 0.0], true));
        }
        Some((self.exact_probs5_from_view(&v), false))
    }

    fn playout_eval(
        &self,
        board: &BoardState,
        persp: CubePerspective,
        fold: bool,
        hazard: bool,
        scratch: &mut BearoffScratch,
    ) -> Option<BearoffPlayoutEval> {
        let p = persp as usize;
        match self.exact_tier_ref(board, hazard) {
            TierRef::None => None,
            TierRef::TwoSided(a, b) => {
                let do_fold = fold && persp != CubePerspective::Theirs;
                let race_equity = if do_fold || persp == CubePerspective::Theirs {
                    self.ts_v(a, b, p)
                } else {
                    let w = self.ts_wnd(a, b, &mut scratch.plays);
                    w[p]
                };
                let win_prob = self.ts_p(a, b);
                Some(BearoffPlayoutEval {
                    tier: BearoffTier::TwoSided,
                    race_equity,
                    win_prob,
                })
            }
            TierRef::Hazard(a, b) => {
                let dp = self.haz_cached(a, b, scratch);
                let race_equity = haz_equity(&dp, p, fold);
                let win_prob = self.os_win_prob(a, b);
                Some(BearoffPlayoutEval {
                    tier: BearoffTier::Hazard,
                    race_equity,
                    win_prob,
                })
            }
        }
    }

    fn jan_leaf_eval(
        &self,
        board: &BoardState,
        single_persp: Option<CubePerspective>,
        exact_fold: bool,
        hazard: bool,
        scratch: &mut BearoffScratch,
    ) -> Option<BearoffJanEval> {
        if is_terminal(board) {
            return None;
        }
        let v = view_state_fast(board)?;
        match self.exact_tier_from_view(&v, hazard) {
            TierRef::TwoSided(a, b) => {
                let mut eqs = [0.0; 3];
                if let Some(persp) = single_persp {
                    let p = persp as usize;
                    let do_fold = exact_fold && persp != CubePerspective::Theirs;
                    eqs[p] = if do_fold || persp == CubePerspective::Theirs {
                        self.ts_v(a, b, p)
                    } else {
                        let w = self.ts_wnd(a, b, &mut scratch.plays);
                        w[p]
                    };
                } else if exact_fold {
                    eqs = [self.ts_v(a, b, 0), self.ts_v(a, b, 1), self.ts_v(a, b, 2)];
                } else {
                    let w = self.ts_wnd(a, b, &mut scratch.plays);
                    eqs = [w[0], w[1], self.ts_v(a, b, 2)];
                }
                let win_prob = self.ts_p(a, b);
                Some(BearoffJanEval::Exact {
                    tier: BearoffTier::TwoSided,
                    eqs,
                    win_prob,
                })
            }
            TierRef::Hazard(a, b) => {
                let dp = self.haz_cached(a, b, scratch);
                let eqs = if let Some(persp) = single_persp {
                    let mut e = [0.0; 3];
                    e[persp as usize] = haz_equity(&dp, persp as usize, exact_fold);
                    e
                } else {
                    [
                        haz_equity(&dp, 0, exact_fold),
                        haz_equity(&dp, 1, exact_fold),
                        haz_equity(&dp, 2, exact_fold),
                    ]
                };
                let win_prob = self.os_win_prob(a, b);
                Some(BearoffJanEval::Exact {
                    tier: BearoffTier::Hazard,
                    eqs,
                    win_prob,
                })
            }
            TierRef::None => Some(BearoffJanEval::Probs5(self.exact_probs5_from_view(&v))),
        }
    }

    fn race_equity(
        &self,
        board: &BoardState,
        persp: CubePerspective,
        fold: bool,
        hazard: bool,
        scratch: &mut BearoffScratch,
    ) -> Option<f64> {
        let p = persp as usize;
        match self.exact_tier_ref(board, hazard) {
            TierRef::None => None,
            TierRef::TwoSided(a, b) => {
                let do_fold = fold && persp != CubePerspective::Theirs;
                if do_fold || persp == CubePerspective::Theirs {
                    Some(self.ts_v(a, b, p))
                } else {
                    let w = self.ts_wnd(a, b, &mut scratch.plays);
                    Some(w[p])
                }
            }
            TierRef::Hazard(a, b) => {
                let dp = self.haz_cached(a, b, scratch);
                Some(haz_equity(&dp, p, fold))
            }
        }
    }

    fn race_equities_all(
        &self,
        board: &BoardState,
        fold: bool,
        hazard: bool,
        scratch: &mut BearoffScratch,
    ) -> Option<[f64; 3]> {
        match self.exact_tier_ref(board, hazard) {
            TierRef::None => None,
            TierRef::TwoSided(a, b) => {
                if fold {
                    Some([self.ts_v(a, b, 0), self.ts_v(a, b, 1), self.ts_v(a, b, 2)])
                } else {
                    let w = self.ts_wnd(a, b, &mut scratch.plays);
                    Some([w[0], w[1], self.ts_v(a, b, 2)])
                }
            }
            TierRef::Hazard(a, b) => {
                let dp = self.haz_cached(a, b, scratch);
                Some([
                    haz_equity(&dp, 0, fold),
                    haz_equity(&dp, 1, fold),
                    haz_equity(&dp, 2, fold),
                ])
            }
        }
    }

    fn race_cube_values(
        &self,
        board: &BoardState,
        persp: CubePerspective,
        hazard: bool,
        scratch: &mut BearoffScratch,
    ) -> Option<(f64, f64)> {
        let p = persp as usize;
        match self.exact_tier_ref(board, hazard) {
            TierRef::None => None,
            TierRef::TwoSided(a, b) => {
                let w = self.ts_wnd(a, b, &mut scratch.plays);
                Some((w[p], 2.0 * w[PERSP_THEIRS]))
            }
            TierRef::Hazard(a, b) => {
                let dp = self.haz_cached(a, b, scratch);
                Some((dp[p], 2.0 * dp[PERSP_THEIRS]))
            }
        }
    }

    fn may_reach(&self, board: &BoardState, plies: i32, _hazard: bool) -> bool {
        if board.turn != WHITE && board.turn != BLACK {
            return false;
        }
        // Matches `bgc_i_bo_may_reach` (`c_api/puretd_janowski.c:976-988`) and
        // `bearoff.may_reach_bearoff` (`bearoff.py:385-399`).
        // Note: `puretd.c` uses `bgc_i_bo_may_reach` identically regardless of
        // `bo_hazard` (e.g. for `BearoffTDAgent` group-0 tie-breaking at `puretd.c:1077`),
        // and a side with > `ts_max` checkers can still enter `TIER_TS` in 1 roll by bearing off.
        let mut out = [0i32; 2];
        for (p, slot) in out.iter_mut().enumerate() {
            let mut n = 19 * board.bar[p];
            for (i, &v) in board.points.iter().enumerate() {
                if p == WHITE as usize && v > 0 && i >= N_POINTS {
                    n += v * (i as i32 - N_POINTS as i32 + 1);
                } else if p == BLACK as usize && v < 0 && i < 24 - N_POINTS {
                    n += -v * (24 - N_POINTS as i32 - i as i32);
                }
            }
            *slot = n;
        }
        let me = board.turn as usize;
        let opp = 1 - me;
        out[me] <= 24 && out[opp] <= if plies >= 2 { 24 } else { 0 }
    }
}

// ── pure helpers ────────────────────────────────────────────────────

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

fn build_nc() -> [[usize; BO_N + 1]; N_POINTS + 1] {
    let mut nc = [[0usize; BO_N + 1]; N_POINTS + 1];
    for k in 0..=N_POINTS {
        for s in 0..=BO_N {
            nc[k][s] = if k == 0 {
                1
            } else {
                nc[k - 1][s] + if s > 0 { nc[k][s - 1] } else { 0 }
            };
        }
    }
    nc
}

#[inline]
fn bo_rank_nc(nc: &[[usize; BO_N + 1]; N_POINTS + 1], c: &[usize; N_POINTS], nmax: usize) -> usize {
    let mut rank = 0usize;
    let mut rem = nmax;
    for i in 0..N_POINTS {
        rank += nc[N_POINTS - i][rem] - nc[N_POINTS - i][rem - c[i]];
        rem -= c[i];
    }
    rank
}

fn rank_table(
    nc: &[[usize; BO_N + 1]; N_POINTS + 1],
    counts: &[u8],
    n: usize,
    nmax: usize,
) -> Option<Box<[i32]>> {
    let mut idx = vec![-1i32; n].into_boxed_slice();
    for i in 0..n {
        let mut c = [0usize; N_POINTS];
        let mut s = 0usize;
        for j in 0..N_POINTS {
            let v = counts[N_POINTS * i + j] as usize;
            c[j] = v;
            s += v;
        }
        if s > nmax {
            return None;
        }
        let r = bo_rank_nc(nc, &c, nmax);
        if r >= n || idx[r] >= 0 {
            return None;
        }
        idx[r] = i as i32;
    }
    Some(idx)
}

#[inline]
fn is_terminal(board: &BoardState) -> bool {
    board.is_game_over()
        || board.off[WHITE as usize] >= BO_N as i32
        || board.off[BLACK as usize] >= BO_N as i32
}

#[inline]
fn sum6(c: &[usize; N_POINTS]) -> usize {
    c[0] + c[1] + c[2] + c[3] + c[4] + c[5]
}

#[inline]
fn view_state_fast(s: &BoardState) -> Option<BoView> {
    if s.turn != WHITE && s.turn != BLACK {
        return None;
    }
    if !is_bearoff_candidate(s) {
        return None;
    }
    let me = s.turn;
    let op = 1 - me;
    let mut v_me = [0usize; N_POINTS];
    let mut v_opp = [0usize; N_POINTS];
    if me == WHITE {
        for i in 0..N_POINTS {
            v_me[i] = s.points[i] as usize;
            v_opp[i] = (-s.points[23 - i]) as usize;
        }
    } else {
        for i in 0..N_POINTS {
            v_me[i] = (-s.points[23 - i]) as usize;
            v_opp[i] = s.points[i] as usize;
        }
    }
    if sum6(&v_me) > BO_N || sum6(&v_opp) > BO_N {
        return None;
    }
    Some(BoView {
        me: v_me,
        opp: v_opp,
        off_me: s.off[me as usize],
        off_opp: s.off[op as usize],
    })
}

#[inline]
fn cumsum(a: &[f64; BO_R_MAX]) -> [f64; BO_R_MAX] {
    let mut c = [0.0_f64; BO_R_MAX];
    c[0] = a[0];
    for r in 1..BO_R_MAX {
        c[r] = c[r - 1] + a[r];
    }
    c
}

/// Conditional clear hazards rounded to 12 decimals (`rint(x * 1e12) / 1e12`),
/// matching `hazards` in `c_api/puretd_janowski.c:331-343`.
#[inline]
fn hazards(f: &[f64; BO_R_MAX]) -> [f64; BO_R_MAX] {
    let cdf = cumsum(f);
    let mut h = [0.0_f64; BO_R_MAX];
    for k in 0..BO_R_MAX {
        let surv = 1.0 - if k > 0 { cdf[k - 1] } else { 0.0 };
        let mut x = 1.0_f64;
        if surv > 1e-12 || surv.is_nan() {
            let q = f[k] / surv;
            x = if q < 1.0 { q } else { 1.0 };
        }
        h[k] = (x * 1e12).round_ties_even() / 1e12;
    }
    h
}

#[inline]
fn fold_dp_v(w: [f64; 3]) -> [f64; 3] {
    let dt = 2.0 * w[PERSP_THEIRS];
    let cap = if 1.0 < dt { 1.0 } else { dt };
    [
        if cap > w[PERSP_CENTERED] {
            cap
        } else {
            w[PERSP_CENTERED]
        },
        if cap > w[PERSP_MINE] {
            cap
        } else {
            w[PERSP_MINE]
        },
        w[PERSP_THEIRS],
    ]
}

#[inline]
fn haz_equity(dp: &[f64; 3], persp: usize, fold: bool) -> f64 {
    let nd = dp[persp];
    if !(fold && persp != PERSP_THEIRS) {
        return nd;
    }
    let dt = 2.0 * dp[PERSP_THEIRS];
    let cap = if 1.0 < dt { 1.0 } else { dt };
    if cap > nd {
        cap
    } else {
        nd
    }
}
