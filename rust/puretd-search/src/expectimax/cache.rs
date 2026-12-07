//! 32 MB L2/SLC-resident bit-exact deterministic transposition cache.
//!
//! - 128-byte aligned sharded 2-way buckets (Apple Silicon M4 cache-line size).
//! - Complete collision-free key: 128-bit Zobrist hash + 29-byte packed board
//!   verification + `folded` (`W`/`V`), `depth`, `filter_hash` (at and below `d`),
//!   `config_hash`, and `ctx_tag` (money or match cube context).
//! - Full-precision `f64` stored values (`Scalar`, `Janowski`, `Prob5`).
//! - O(1) session invalidation via generation counter (no `memset` clear stalls).

use std::fmt;
use std::hint::spin_loop;
use std::mem::{align_of, size_of};
use std::sync::atomic::{fence, AtomicU32, AtomicU64, AtomicUsize, Ordering};

use puretd_sys::BoardState;

/// Default analysis cache size in MiB (fits in M4 Pro L2/SLC).
pub const DEFAULT_CACHE_MB: usize = 32;

const TAG_SCALAR: u8 = 0;
const TAG_JANOWSKI: u8 = 1;
const TAG_PROB5: u8 = 2;

/// Complete transposition cache key (collision-free with packed-board verification).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheKey {
    /// 128-bit Zobrist hash of `(board, folded, depth, ctx_tag, filter_hash, config_hash)`.
    pub hash_lo: u64,
    pub hash_hi: u64,
    /// Exact packed board representation stored directly as 4 little-endian `u64` words
    /// (24 points + 2 bars + 2 offs + turn = 29 bytes; upper 3 bytes of word 3 are 0).
    pub packed_words: [u64; 4],
    /// `false` = post-cube `W`, `true` = pre-cube `V`.
    pub folded: bool,
    /// Search depth `d` of this cached node (`d >= 1`).
    pub depth: u8,
    /// Cube/match context tag (money: `(persp, gammons_count)`; match: away/cube/owner/crawford).
    pub ctx_tag: u64,
    /// Hash of `filter[d..=2]` (filter settings at and below `d`).
    pub filter_hash: u64,
    /// Hash of engine/mode/evaluator configuration.
    pub config_hash: u64,
}

impl CacheKey {
    /// Pack a `BoardState` into 29 exact bytes (24 points + 2 bars + 2 offs + turn).
    #[inline]
    pub fn pack_board(board: &BoardState) -> [u8; 29] {
        let mut out = [0u8; 29];
        for i in 0..24 {
            out[i] = board.points[i] as i8 as u8;
        }
        out[24] = board.bar[0] as u8;
        out[25] = board.bar[1] as u8;
        out[26] = board.off[0] as u8;
        out[27] = board.off[1] as u8;
        out[28] = board.turn as u8;
        out
    }

    /// Pack a `BoardState` directly into 4 little-endian `u64` words (upper 3 bytes of word 3 are 0).
    #[inline(always)]
    pub fn pack_board_words(board: &BoardState) -> [u64; 4] {
        let p = &board.points;
        let w0 = u64::from_le_bytes([
            p[0] as i8 as u8,
            p[1] as i8 as u8,
            p[2] as i8 as u8,
            p[3] as i8 as u8,
            p[4] as i8 as u8,
            p[5] as i8 as u8,
            p[6] as i8 as u8,
            p[7] as i8 as u8,
        ]);
        let w1 = u64::from_le_bytes([
            p[8] as i8 as u8,
            p[9] as i8 as u8,
            p[10] as i8 as u8,
            p[11] as i8 as u8,
            p[12] as i8 as u8,
            p[13] as i8 as u8,
            p[14] as i8 as u8,
            p[15] as i8 as u8,
        ]);
        let w2 = u64::from_le_bytes([
            p[16] as i8 as u8,
            p[17] as i8 as u8,
            p[18] as i8 as u8,
            p[19] as i8 as u8,
            p[20] as i8 as u8,
            p[21] as i8 as u8,
            p[22] as i8 as u8,
            p[23] as i8 as u8,
        ]);
        let w3 = u64::from_le_bytes([
            board.bar[0] as u8,
            board.bar[1] as u8,
            board.off[0] as u8,
            board.off[1] as u8,
            board.turn as u8,
            0,
            0,
            0,
        ]);
        [w0, w1, w2, w3]
    }

    /// Construct a `CacheKey` with a deterministic 128-bit Zobrist hash.
    #[inline]
    pub fn new(
        board: &BoardState,
        folded: bool,
        depth: u8,
        ctx_tag: u64,
        filter_hash: u64,
        config_hash: u64,
    ) -> Self {
        let packed_words = Self::pack_board_words(board);
        let (hash_lo, hash_hi) = zobrist_128_words(
            &packed_words,
            folded,
            depth,
            ctx_tag,
            filter_hash,
            config_hash,
        );
        Self {
            hash_lo,
            hash_hi,
            packed_words,
            folded,
            depth,
            ctx_tag,
            filter_hash,
            config_hash,
        }
    }
}

/// Full-precision cached value (zero `f64 -> f32` truncation loss).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CacheValue {
    /// Single `f64` scalar (cubeful money, cubeless money, DMP, or match MWC).
    Scalar(f64),
    /// Janowski cubeful equity + cubeless tie-break `sec`.
    Janowski { val: f64, sec: f64 },
    /// Cubeless `prob5` 5-outcome probability vector.
    Prob5([f64; 5]),
}

/// Lightweight cache telemetry snapshot.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: u64,
    pub misses: u64,
    pub stores: u64,
    pub capacity_entries: usize,
    pub bytes: usize,
}

#[inline]
const fn splitmix64_mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[cfg(test)]
#[inline]
const fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    splitmix64_mix(*state)
}

#[inline(always)]
const fn wymix(a: u64, b: u64) -> u64 {
    let p = (a as u128).wrapping_mul(b as u128);
    (p as u64) ^ ((p >> 64) as u64)
}

/// Compute a deterministic, table-free 128-bit hash directly from packed board words.
#[inline(always)]
pub fn zobrist_128_words(
    words: &[u64; 4],
    folded: bool,
    depth: u8,
    ctx_tag: u64,
    filter_hash: u64,
    config_hash: u64,
) -> (u64, u64) {
    const S0: u64 = 0xa076_1d64_78bd_642f;
    const S1: u64 = 0xe703_7ed1_a0b4_28db;
    const S2: u64 = 0x8ebc_6af0_9c88_c6e3;
    const S3: u64 = 0x5899_65cc_7537_4cc3;
    const S4: u64 = 0x1d8e_4e27_c47d_124f;
    const S5: u64 = 0x9e37_79b9_7f4a_7c15;
    const S6: u64 = 0xbf58_476d_1ce4_e5b9;
    const S7: u64 = 0x94d0_49bb_1331_11eb;

    let w0 = words[0];
    let w1 = words[1];
    let w2 = words[2];
    let w3 = words[3] | ((u64::from(u8::from(folded))) << 40) | ((u64::from(depth)) << 48);

    let mut lo = wymix(w0 ^ S0, S1) ^ wymix(w1 ^ S2, S3);
    let mut hi = wymix(w0.wrapping_add(S4), S5) ^ wymix(w1.wrapping_add(S6), S7);

    lo = wymix(lo ^ w2, S2) ^ wymix(w3 ^ S3, S0);
    hi = wymix(hi ^ w3, S4) ^ wymix(w2.wrapping_add(S1), S6);

    lo = wymix(lo ^ ctx_tag, S5) ^ wymix(filter_hash ^ S6, S7);
    hi = wymix(hi ^ filter_hash, S3) ^ wymix(ctx_tag.wrapping_add(S0), S1);

    lo = wymix(lo ^ config_hash, S7) ^ hi.rotate_left(29);
    hi = wymix(hi ^ config_hash.wrapping_add(S2), S0) ^ lo.rotate_left(37);

    let final_lo = splitmix64_mix(lo ^ hi.rotate_left(17));
    let final_hi = splitmix64_mix(hi ^ final_lo.rotate_left(31));
    (final_lo, final_hi)
}

/// Compute a deterministic, table-free 128-bit hash for a cache key.
///
/// Packs the 29-byte board + `(folded, depth)` into four `u64` words and mixes
/// them with `(ctx_tag, filter_hash, config_hash)` via 128-bit WyHash/SplitMix64
/// avalanche — zero L1d table footprint and full sensitivity to every bit.
#[inline]
pub fn zobrist_128(
    packed_board: &[u8; 29],
    folded: bool,
    depth: u8,
    ctx_tag: u64,
    filter_hash: u64,
    config_hash: u64,
) -> (u64, u64) {
    let words = pack_board_words(packed_board);
    zobrist_128_words(&words, folded, depth, ctx_tag, filter_hash, config_hash)
}

/// Pack a 29-byte board key into 4 little-endian `u64` words (upper 3 bytes of word 3 are 0).
#[inline(always)]
fn pack_board_words(p: &[u8; 29]) -> [u64; 4] {
    [
        u64::from_le_bytes([p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]]),
        u64::from_le_bytes([p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]]),
        u64::from_le_bytes([p[16], p[17], p[18], p[19], p[20], p[21], p[22], p[23]]),
        u64::from_le_bytes([p[24], p[25], p[26], p[27], p[28], 0, 0, 0]),
    ]
}

/// Pack `(generation, folded, depth)` into the lower 48 bits of metadata word 10.
#[inline(always)]
const fn pack_meta_lo(generation: u32, folded: bool, depth: u8) -> u64 {
    (generation as u64) | ((folded as u64) << 32) | ((depth as u64) << 40)
}

const META_KEY_MASK: u64 = 0x0000_FFFF_FFFF_FFFF;

/// One way in a 2-way transposition bucket stored as 15 atomic 64-bit words (120 bytes).
///
/// Word layout:
/// - `0..5`: `hash_lo`, `hash_hi`, `ctx_tag`, `filter_hash`, `config_hash`
/// - `5..10`: `val[0..5]` (as `f64::to_bits()`)
/// - `10`: `generation (u32) | (folded << 32) | (depth << 40) | (val_tag << 48)`
/// - `11..15`: 29-byte `packed_board` (4 little-endian `u64` words)
///
/// Storing payload words as `AtomicU64` makes concurrent seqlock reads and writes
/// strictly data-race-free under the Rust/C++20 memory model while compiling to plain
/// `ldr`/`str` instructions with zero memory writes on read hits on `aarch64`.
#[repr(C)]
struct WaySlots {
    words: [AtomicU64; 15],
}

impl WaySlots {
    #[inline]
    const fn empty() -> Self {
        Self {
            words: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
        }
    }

    #[inline(always)]
    fn generation(&self) -> u32 {
        self.words[10].load(Ordering::Relaxed) as u32
    }

    #[inline(always)]
    fn depth(&self) -> u8 {
        ((self.words[10].load(Ordering::Relaxed) >> 40) & 0xFF) as u8
    }

    #[inline(always)]
    fn clear_generation(&self) {
        self.words[10].store(0, Ordering::Relaxed);
    }

    /// Speculatively check for an exact key match and decode its value using relaxed loads.
    ///
    /// Callers MUST validate the surrounding seqlock sequence counter with an `Acquire` fence
    /// before trusting either `Some(val)` or `None`.
    #[inline]
    fn try_read_match(
        &self,
        key: &CacheKey,
        key_board: &[u64; 4],
        expected_meta_lo: u64,
    ) -> Option<CacheValue> {
        if self.words[0].load(Ordering::Relaxed) != key.hash_lo {
            return None;
        }
        let meta = self.words[10].load(Ordering::Relaxed);
        if (meta & META_KEY_MASK) != expected_meta_lo {
            return None;
        }
        if self.words[1].load(Ordering::Relaxed) != key.hash_hi
            || self.words[2].load(Ordering::Relaxed) != key.ctx_tag
            || self.words[3].load(Ordering::Relaxed) != key.filter_hash
            || self.words[4].load(Ordering::Relaxed) != key.config_hash
            || self.words[11].load(Ordering::Relaxed) != key_board[0]
            || self.words[12].load(Ordering::Relaxed) != key_board[1]
            || self.words[13].load(Ordering::Relaxed) != key_board[2]
            || self.words[14].load(Ordering::Relaxed) != key_board[3]
        {
            return None;
        }
        let val_tag = ((meta >> 48) & 0xFF) as u8;
        let val = match val_tag {
            TAG_SCALAR => CacheValue::Scalar(f64::from_bits(self.words[5].load(Ordering::Relaxed))),
            TAG_JANOWSKI => CacheValue::Janowski {
                val: f64::from_bits(self.words[5].load(Ordering::Relaxed)),
                sec: f64::from_bits(self.words[6].load(Ordering::Relaxed)),
            },
            _ => CacheValue::Prob5([
                f64::from_bits(self.words[5].load(Ordering::Relaxed)),
                f64::from_bits(self.words[6].load(Ordering::Relaxed)),
                f64::from_bits(self.words[7].load(Ordering::Relaxed)),
                f64::from_bits(self.words[8].load(Ordering::Relaxed)),
                f64::from_bits(self.words[9].load(Ordering::Relaxed)),
            ]),
        };
        Some(val)
    }

    #[inline]
    fn matches_under_write_lock(
        &self,
        key: &CacheKey,
        key_board: &[u64; 4],
        expected_meta_lo: u64,
    ) -> bool {
        self.words[0].load(Ordering::Relaxed) == key.hash_lo
            && (self.words[10].load(Ordering::Relaxed) & META_KEY_MASK) == expected_meta_lo
            && self.words[1].load(Ordering::Relaxed) == key.hash_hi
            && self.words[2].load(Ordering::Relaxed) == key.ctx_tag
            && self.words[3].load(Ordering::Relaxed) == key.filter_hash
            && self.words[4].load(Ordering::Relaxed) == key.config_hash
            && self.words[11].load(Ordering::Relaxed) == key_board[0]
            && self.words[12].load(Ordering::Relaxed) == key_board[1]
            && self.words[13].load(Ordering::Relaxed) == key_board[2]
            && self.words[14].load(Ordering::Relaxed) == key_board[3]
    }

    #[inline]
    fn write_under_lock(
        &self,
        key: &CacheKey,
        key_board: &[u64; 4],
        value: CacheValue,
        generation: u32,
    ) {
        let val_tag = match value {
            CacheValue::Scalar(v) => {
                self.words[5].store(v.to_bits(), Ordering::Relaxed);
                TAG_SCALAR
            }
            CacheValue::Janowski { val, sec } => {
                self.words[5].store(val.to_bits(), Ordering::Relaxed);
                self.words[6].store(sec.to_bits(), Ordering::Relaxed);
                TAG_JANOWSKI
            }
            CacheValue::Prob5(p) => {
                self.words[5].store(p[0].to_bits(), Ordering::Relaxed);
                self.words[6].store(p[1].to_bits(), Ordering::Relaxed);
                self.words[7].store(p[2].to_bits(), Ordering::Relaxed);
                self.words[8].store(p[3].to_bits(), Ordering::Relaxed);
                self.words[9].store(p[4].to_bits(), Ordering::Relaxed);
                TAG_PROB5
            }
        };
        self.words[0].store(key.hash_lo, Ordering::Relaxed);
        self.words[1].store(key.hash_hi, Ordering::Relaxed);
        self.words[2].store(key.ctx_tag, Ordering::Relaxed);
        self.words[3].store(key.filter_hash, Ordering::Relaxed);
        self.words[4].store(key.config_hash, Ordering::Relaxed);
        self.words[11].store(key_board[0], Ordering::Relaxed);
        self.words[12].store(key_board[1], Ordering::Relaxed);
        self.words[13].store(key_board[2], Ordering::Relaxed);
        self.words[14].store(key_board[3], Ordering::Relaxed);
        let meta = pack_meta_lo(generation, key.folded, key.depth) | ((val_tag as u64) << 48);
        self.words[10].store(meta, Ordering::Relaxed);
    }
}

/// 128-byte aligned 2-way bucket (exactly 256 bytes = 2 Apple Silicon cache lines).
///
/// Uses a lock-free seqlock (`seq: AtomicU64`, even = stable, odd = writer active):
/// - Readers perform ZERO writes to the bucket cache line (shared `S`-state hits scale
///   linearly across all 10-14 cores without MESI invalidation traffic).
/// - Writers serialize via CAS `even -> odd`, emit `fence(Release)` before relaxed payload
///   stores (establishing fence-to-fence sync with readers' `fence(Acquire)`), and publish
///   `even + 2` with `Ordering::Release`.
#[repr(C, align(128))]
struct Bucket {
    seq: AtomicU64,
    ways: [WaySlots; 2],
}

const _: () = {
    assert!(align_of::<Bucket>() == 128);
    assert!(size_of::<Bucket>() == 256);
};

struct BucketWriteGuard<'a> {
    bucket: &'a Bucket,
    even_seq: u64,
}

impl Drop for BucketWriteGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.bucket
            .seq
            .store(self.even_seq.wrapping_add(2), Ordering::Release);
    }
}

impl Bucket {
    #[inline]
    const fn empty() -> Self {
        Self {
            seq: AtomicU64::new(0),
            ways: [WaySlots::empty(), WaySlots::empty()],
        }
    }

    #[inline]
    fn lock_write(&self) -> BucketWriteGuard<'_> {
        let s = self.seq.load(Ordering::Relaxed);
        if (s & 1) == 0
            && self
                .seq
                .compare_exchange_weak(s, s.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            fence(Ordering::Release);
            return BucketWriteGuard {
                bucket: self,
                even_seq: s,
            };
        }
        self.lock_write_contended()
    }

    #[cold]
    fn lock_write_contended(&self) -> BucketWriteGuard<'_> {
        let mut spins: u32 = 0;
        loop {
            let s = self.seq.load(Ordering::Relaxed);
            if (s & 1) != 0 {
                if spins < 64 {
                    spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
                continue;
            }
            if self
                .seq
                .compare_exchange_weak(s, s.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                fence(Ordering::Release);
                return BucketWriteGuard {
                    bucket: self,
                    even_seq: s,
                };
            }
        }
    }
}

/// Number of 128-byte aligned telemetry counter shards (eliminates cross-core atomic contention).
const COUNTER_SHARDS: usize = 32;

/// 128-byte aligned per-shard telemetry counters (one Apple Silicon cache line per shard).
#[repr(C, align(128))]
struct CounterShard {
    hits: AtomicU64,
    misses: AtomicU64,
    stores: AtomicU64,
}

impl CounterShard {
    #[inline]
    const fn zero() -> Self {
        Self {
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            stores: AtomicU64::new(0),
        }
    }
}

#[inline]
fn counter_shard_idx() -> usize {
    static NEXT_SHARD: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static SHARD: usize = NEXT_SHARD.fetch_add(1, Ordering::Relaxed) & (COUNTER_SHARDS - 1);
    }
    SHARD.with(|&s| s)
}

/// Thread-safe sharded transposition table (`Send + Sync`).
pub struct TranspositionCache {
    buckets: Box<[Bucket]>,
    mask: usize,
    generation: AtomicU32,
    counters: Box<[CounterShard]>,
    track_stats: bool,
}

impl fmt::Debug for TranspositionCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranspositionCache")
            .field("enabled", &self.is_enabled())
            .field("track_stats", &self.track_stats)
            .field("stats", &self.stats())
            .finish()
    }
}

impl TranspositionCache {
    /// Create a cache sized to approximately `cache_mb` MiB (`0` disables caching),
    /// with telemetry counters enabled.
    pub fn new(cache_mb: usize) -> Self {
        Self::with_options(cache_mb, true)
    }

    /// Create a cache sized to approximately `cache_mb` MiB (`0` disables caching)
    /// with configurable runtime stats tracking (`track_stats = false` skips all
    /// per-probe / per-store atomic RMW counter increments).
    pub fn with_options(cache_mb: usize, track_stats: bool) -> Self {
        if cache_mb == 0 {
            return Self::with_bucket_count_opts(0, track_stats);
        }
        let target_bytes = cache_mb.saturating_mul(1024 * 1024);
        let raw_buckets = (target_bytes / size_of::<Bucket>()).max(1);
        let num_buckets = 1usize << raw_buckets.ilog2();
        Self::with_bucket_count_opts(num_buckets, track_stats)
    }

    #[cfg(test)]
    fn with_bucket_count(num_buckets: usize) -> Self {
        Self::with_bucket_count_opts(num_buckets, true)
    }

    fn with_bucket_count_opts(num_buckets: usize, track_stats: bool) -> Self {
        debug_assert!(num_buckets == 0 || num_buckets.is_power_of_two());
        let buckets = if num_buckets == 0 {
            Box::default()
        } else {
            let mut vec = Vec::with_capacity(num_buckets);
            vec.resize_with(num_buckets, Bucket::empty);
            vec.into_boxed_slice()
        };
        let counters = if num_buckets == 0 || !track_stats {
            Box::default()
        } else {
            let mut cvec = Vec::with_capacity(COUNTER_SHARDS);
            cvec.resize_with(COUNTER_SHARDS, CounterShard::zero);
            cvec.into_boxed_slice()
        };
        let mask = num_buckets.saturating_sub(1);
        Self {
            buckets,
            mask,
            generation: AtomicU32::new(1),
            counters,
            track_stats,
        }
    }

    /// Whether per-probe/store telemetry counters are tracked.
    #[inline]
    pub fn tracks_stats(&self) -> bool {
        self.track_stats
    }

    /// Create a disabled (zero-allocation) cache.
    pub fn disabled() -> Self {
        Self::new(0)
    }

    /// Whether caching is enabled (`capacity_entries > 0`).
    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.buckets.is_empty()
    }

    /// O(1) logical clear by incrementing the generation counter (no `memset`).
    ///
    /// On the rare `u32::MAX` wrap-around (`next == 0`), transitions generation
    /// through `0` while resetting every slot's stored generation under its bucket
    /// lock, then restores generation to `1`.
    pub fn clear(&self) {
        if self.buckets.is_empty() {
            return;
        }
        let mut cur = self.generation.load(Ordering::Acquire);
        loop {
            if cur == 0 {
                // Another thread is completing wrap-around reset; wait briefly.
                std::thread::yield_now();
                cur = self.generation.load(Ordering::Acquire);
                continue;
            }
            if cur == u32::MAX {
                match self.generation.compare_exchange_weak(
                    u32::MAX,
                    0,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        for bucket in self.buckets.iter() {
                            let _guard = bucket.lock_write();
                            bucket.ways[0].clear_generation();
                            bucket.ways[1].clear_generation();
                        }
                        self.generation.store(1, Ordering::Release);
                        return;
                    }
                    Err(actual) => cur = actual,
                }
            } else {
                match self.generation.compare_exchange_weak(
                    cur,
                    cur + 1,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return,
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    /// Probe the cache for an exact match on `key` via lock-free seqlock read (zero writes to
    /// the bucket cache line).
    #[inline]
    pub fn get(&self, key: &CacheKey) -> Option<CacheValue> {
        if self.buckets.is_empty() {
            return None;
        }
        let idx = (key.hash_lo as usize) & self.mask;
        let bucket = &self.buckets[idx];
        let key_board = &key.packed_words;
        let mut spins: u32 = 0;

        loop {
            let s1 = bucket.seq.load(Ordering::Acquire);
            if (s1 & 1) != 0 {
                if spins < 64 {
                    spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
                continue;
            }

            let cur_gen = self.generation.load(Ordering::Relaxed);
            let found = if cur_gen != 0 {
                let expected_meta_lo = pack_meta_lo(cur_gen, key.folded, key.depth);
                bucket.ways[0]
                    .try_read_match(key, key_board, expected_meta_lo)
                    .or_else(|| bucket.ways[1].try_read_match(key, key_board, expected_meta_lo))
            } else {
                None
            };

            fence(Ordering::Acquire);
            let s2 = bucket.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                if self.track_stats {
                    let shard = &self.counters[counter_shard_idx()];
                    if found.is_some() {
                        shard.hits.fetch_add(1, Ordering::Relaxed);
                    } else {
                        shard.misses.fetch_add(1, Ordering::Relaxed);
                    }
                }
                return found;
            }

            if spins < 64 {
                spin_loop();
                spins += 1;
            } else {
                std::thread::yield_now();
            }
        }
    }

    /// Insert `val` for `key` into its 2-way bucket (replacing the shallower or stale way).
    #[inline]
    pub fn put(&self, key: &CacheKey, val: CacheValue) {
        if self.buckets.is_empty() {
            return;
        }
        let idx = (key.hash_lo as usize) & self.mask;
        let bucket = &self.buckets[idx];
        let key_board = &key.packed_words;
        let _guard = bucket.lock_write();
        let cur_gen = self.generation.load(Ordering::Acquire);
        if cur_gen == 0 {
            return;
        }

        let expected_meta_lo = pack_meta_lo(cur_gen, key.folded, key.depth);
        let slot = if bucket.ways[0].matches_under_write_lock(key, key_board, expected_meta_lo) {
            0
        } else if bucket.ways[1].matches_under_write_lock(key, key_board, expected_meta_lo) {
            1
        } else if bucket.ways[0].generation() != cur_gen {
            0
        } else if bucket.ways[1].generation() != cur_gen {
            1
        } else if bucket.ways[0].depth() < bucket.ways[1].depth() {
            0
        } else if bucket.ways[1].depth() < bucket.ways[0].depth() {
            1
        } else {
            (key.hash_hi & 1) as usize
        };

        bucket.ways[slot].write_under_lock(key, key_board, val, cur_gen);
        drop(_guard);
        if self.track_stats {
            self.counters[counter_shard_idx()]
                .stores
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Read current cache telemetry counters.
    pub fn stats(&self) -> CacheStats {
        let num_buckets = self.buckets.len();
        let mut hits = 0u64;
        let mut misses = 0u64;
        let mut stores = 0u64;
        for shard in self.counters.iter() {
            hits += shard.hits.load(Ordering::Relaxed);
            misses += shard.misses.load(Ordering::Relaxed);
            stores += shard.stores.load(Ordering::Relaxed);
        }
        CacheStats {
            hits,
            misses,
            stores,
            capacity_entries: num_buckets * 2,
            bytes: num_buckets * size_of::<Bucket>(),
        }
    }
}

/// One way in a compact non-atomic single-thread 2-way bucket (120 bytes).
#[derive(Clone, Copy)]
#[repr(C)]
struct LocalWay {
    words: [u64; 15],
}

impl LocalWay {
    #[inline]
    const fn empty() -> Self {
        Self { words: [0u64; 15] }
    }

    #[inline(always)]
    fn generation(&self) -> u32 {
        self.words[10] as u32
    }

    #[inline(always)]
    fn depth(&self) -> u8 {
        ((self.words[10] >> 40) & 0xFF) as u8
    }

    #[inline(always)]
    fn matches(&self, key: &CacheKey, expected_meta_lo: u64) -> bool {
        self.words[0] == key.hash_lo
            && (self.words[10] & META_KEY_MASK) == expected_meta_lo
            && self.words[1] == key.hash_hi
            && self.words[2] == key.ctx_tag
            && self.words[3] == key.filter_hash
            && self.words[4] == key.config_hash
            && self.words[11] == key.packed_words[0]
            && self.words[12] == key.packed_words[1]
            && self.words[13] == key.packed_words[2]
            && self.words[14] == key.packed_words[3]
    }

    #[inline(always)]
    fn decode_value(&self) -> CacheValue {
        let val_tag = ((self.words[10] >> 48) & 0xFF) as u8;
        match val_tag {
            TAG_SCALAR => CacheValue::Scalar(f64::from_bits(self.words[5])),
            TAG_JANOWSKI => CacheValue::Janowski {
                val: f64::from_bits(self.words[5]),
                sec: f64::from_bits(self.words[6]),
            },
            _ => CacheValue::Prob5([
                f64::from_bits(self.words[5]),
                f64::from_bits(self.words[6]),
                f64::from_bits(self.words[7]),
                f64::from_bits(self.words[8]),
                f64::from_bits(self.words[9]),
            ]),
        }
    }

    #[inline(always)]
    fn write(&mut self, key: &CacheKey, value: CacheValue, generation: u32) {
        let val_tag = match value {
            CacheValue::Scalar(v) => {
                self.words[5] = v.to_bits();
                TAG_SCALAR
            }
            CacheValue::Janowski { val, sec } => {
                self.words[5] = val.to_bits();
                self.words[6] = sec.to_bits();
                TAG_JANOWSKI
            }
            CacheValue::Prob5(p) => {
                self.words[5] = p[0].to_bits();
                self.words[6] = p[1].to_bits();
                self.words[7] = p[2].to_bits();
                self.words[8] = p[3].to_bits();
                self.words[9] = p[4].to_bits();
                TAG_PROB5
            }
        };
        self.words[0] = key.hash_lo;
        self.words[1] = key.hash_hi;
        self.words[2] = key.ctx_tag;
        self.words[3] = key.filter_hash;
        self.words[4] = key.config_hash;
        self.words[11] = key.packed_words[0];
        self.words[12] = key.packed_words[1];
        self.words[13] = key.packed_words[2];
        self.words[14] = key.packed_words[3];
        self.words[10] = pack_meta_lo(generation, key.folded, key.depth) | ((val_tag as u64) << 48);
    }
}

/// 2-way non-atomic bucket (256 bytes, 64-byte aligned).
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct LocalBucket {
    ways: [LocalWay; 2],
}

impl LocalBucket {
    #[inline]
    const fn empty() -> Self {
        Self {
            ways: [LocalWay::empty(), LocalWay::empty()],
        }
    }
}

/// Compact single-thread / thread-local non-atomic transposition cache (512 KiB–1 MiB L2-resident).
///
/// Zero atomics, zero seqlock fences, zero counter contention, O(1) generation-counter clear
/// between independent positions (ideal for multi-worker `label_bank.rs` broad labeling).
pub struct LocalTranspositionCache {
    buckets: Box<[LocalBucket]>,
    mask: usize,
    generation: u32,
}

impl fmt::Debug for LocalTranspositionCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LocalTranspositionCache")
            .field("buckets", &self.buckets.len())
            .field("bytes", &(self.buckets.len() * size_of::<LocalBucket>()))
            .field("generation", &self.generation)
            .finish()
    }
}

impl LocalTranspositionCache {
    /// Default per-worker L2-resident cache size in KiB (512 KiB = 2,048 2-way buckets).
    pub const DEFAULT_KB: usize = 512;

    /// Allocate a non-atomic local cache sized to approximately `cache_kb` KiB (`0` disables).
    pub fn new_kb(cache_kb: usize) -> Self {
        Self::new_bytes(cache_kb.saturating_mul(1024))
    }

    /// Allocate a non-atomic local cache sized to approximately `target_bytes` bytes (`0` disables).
    pub fn new_bytes(target_bytes: usize) -> Self {
        if target_bytes < size_of::<LocalBucket>() {
            return Self {
                buckets: Box::default(),
                mask: 0,
                generation: 1,
            };
        }
        let raw_buckets = (target_bytes / size_of::<LocalBucket>()).max(1);
        let num_buckets = 1usize << raw_buckets.ilog2();
        let buckets = vec![LocalBucket::empty(); num_buckets].into_boxed_slice();
        Self {
            buckets,
            mask: num_buckets - 1,
            generation: 1,
        }
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        !self.buckets.is_empty()
    }

    #[inline]
    pub fn bytes(&self) -> usize {
        self.buckets.len() * size_of::<LocalBucket>()
    }

    /// O(1) generation-counter clear between positions.
    #[inline]
    pub fn clear(&mut self) {
        if self.buckets.is_empty() {
            return;
        }
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            for b in self.buckets.iter_mut() {
                b.ways[0].words[10] = 0;
                b.ways[1].words[10] = 0;
            }
            self.generation = 1;
        }
    }

    /// Probe the local cache for an exact match on `key` (zero atomics, zero fences).
    #[inline]
    pub fn get(&self, key: &CacheKey) -> Option<CacheValue> {
        if self.buckets.is_empty() {
            return None;
        }
        let idx = (key.hash_lo as usize) & self.mask;
        let bucket = &self.buckets[idx];
        let expected_meta_lo = pack_meta_lo(self.generation, key.folded, key.depth);
        if bucket.ways[0].matches(key, expected_meta_lo) {
            return Some(bucket.ways[0].decode_value());
        }
        if bucket.ways[1].matches(key, expected_meta_lo) {
            return Some(bucket.ways[1].decode_value());
        }
        None
    }

    /// Insert `val` for `key` into its 2-way bucket (zero atomics, zero locks).
    #[inline]
    pub fn put(&mut self, key: &CacheKey, val: CacheValue) {
        if self.buckets.is_empty() {
            return;
        }
        let idx = (key.hash_lo as usize) & self.mask;
        let bucket = &mut self.buckets[idx];
        let cur_gen = self.generation;
        let expected_meta_lo = pack_meta_lo(cur_gen, key.folded, key.depth);
        let slot = if bucket.ways[0].matches(key, expected_meta_lo) {
            0
        } else if bucket.ways[1].matches(key, expected_meta_lo) {
            1
        } else if bucket.ways[0].generation() != cur_gen {
            0
        } else if bucket.ways[1].generation() != cur_gen {
            1
        } else if bucket.ways[0].depth() < bucket.ways[1].depth() {
            0
        } else if bucket.ways[1].depth() < bucket.ways[0].depth() {
            1
        } else {
            (key.hash_hi & 1) as usize
        };
        bucket.ways[slot].write(key, val, cur_gen);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;
    use std::thread;

    fn sample_board(seed: u8) -> BoardState {
        let mut b = BoardState {
            points: [0; 24],
            bar: [i32::from(seed % 3), i32::from((seed.wrapping_add(1)) % 2)],
            off: [
                i32::from((seed.wrapping_mul(3)) % 15),
                i32::from((seed.wrapping_mul(5)) % 15),
            ],
            turn: i32::from(seed & 1),
        };
        for (i, pt) in b.points.iter_mut().enumerate() {
            let v = ((i as i32 * 7 + i32::from(seed)) % 11) - 5;
            *pt = v;
        }
        b
    }

    #[test]
    fn bucket_alignment_and_send_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<TranspositionCache>();
        assert_send_sync::<Bucket>();

        assert_eq!(align_of::<Bucket>(), 128);
        assert_eq!(align_of::<Bucket>() % 128, 0);
        assert_eq!(size_of::<Bucket>(), 256);
        assert_eq!(size_of::<Bucket>() % 128, 0);

        let cache = TranspositionCache::new(1);
        assert!(!cache.buckets.is_empty());
        assert_eq!((cache.buckets.as_ptr() as usize) % 128, 0);
    }

    #[test]
    fn default_sizing_and_disabled_cache() {
        assert_eq!(DEFAULT_CACHE_MB, 32);

        let cache = TranspositionCache::new(DEFAULT_CACHE_MB);
        assert!(cache.is_enabled());
        let st = cache.stats();
        assert!(cache.buckets.len().is_power_of_two());
        assert_eq!(st.capacity_entries, cache.buckets.len() * 2);
        assert_eq!(st.bytes, 32 * 1024 * 1024);
        assert!(st.bytes <= 34 * 1024 * 1024);
        assert_eq!(st.hits, 0);
        assert_eq!(st.misses, 0);
        assert_eq!(st.stores, 0);

        // Non-power-of-two MB rounds down cleanly to a power-of-two bucket count.
        let c48 = TranspositionCache::new(48);
        assert!(c48.buckets.len().is_power_of_two());
        assert_eq!(c48.stats().bytes, 32 * 1024 * 1024);

        // Disabled cache performs zero allocation and ignores get/put/clear.
        let disabled = TranspositionCache::disabled();
        assert!(!disabled.is_enabled());
        assert_eq!(disabled.stats(), CacheStats::default());
        let key = CacheKey::new(&sample_board(1), false, 2, 11, 22, 33);
        disabled.put(&key, CacheValue::Scalar(0.5));
        assert_eq!(disabled.get(&key), None);
        disabled.clear();
        assert_eq!(disabled.stats(), CacheStats::default());
    }

    #[test]
    fn zobrist_is_deterministic_and_sensitive_to_every_field() {
        let board = sample_board(7);
        let packed = CacheKey::pack_board(&board);
        let base = zobrist_128(&packed, false, 2, 0x1111, 0x2222, 0x3333);
        assert_eq!(base, zobrist_128(&packed, false, 2, 0x1111, 0x2222, 0x3333));
        assert_ne!(base, (0, 0));

        // Flipping every single packed board byte changes the 128-bit hash.
        for i in 0..29 {
            let mut p = packed;
            p[i] ^= 1;
            assert_ne!(
                zobrist_128(&p, false, 2, 0x1111, 0x2222, 0x3333),
                base,
                "board byte {i} did not affect zobrist_128"
            );
        }
        assert_ne!(zobrist_128(&packed, true, 2, 0x1111, 0x2222, 0x3333), base);
        assert_ne!(zobrist_128(&packed, false, 1, 0x1111, 0x2222, 0x3333), base);
        assert_ne!(zobrist_128(&packed, false, 2, 0x1112, 0x2222, 0x3333), base);
        assert_ne!(zobrist_128(&packed, false, 2, 0x1111, 0x2223, 0x3333), base);
        assert_ne!(zobrist_128(&packed, false, 2, 0x1111, 0x2222, 0x3334), base);

        // Equal ctx/filter/config values must not cancel each other out.
        let same_a = zobrist_128(&packed, false, 2, 0xabcd, 0xabcd, 0xabcd);
        let same_b = zobrist_128(&packed, false, 2, 0x0000, 0x0000, 0x0000);
        assert_ne!(same_a, same_b);

        // Uniform distribution & zero 128-bit collisions over 4,096 distinct keys.
        let mut seen = std::collections::HashSet::with_capacity(4096);
        let mut bucket_counts = [0usize; 64];
        for k in 0u64..4096 {
            let b = sample_board((k & 0xff) as u8);
            let p = CacheKey::pack_board(&b);
            let h = zobrist_128(&p, (k & 1) != 0, (k % 4) as u8, k, k ^ 0x5555, k * 3);
            assert!(seen.insert(h), "128-bit hash collision at key {k}");
            bucket_counts[(h.0 as usize) & 63] += 1;
        }
        // Expected mean = 64/bucket, std = ~8; every bucket should be well within [30, 110].
        for (idx, &cnt) in bucket_counts.iter().enumerate() {
            assert!(
                (30..=110).contains(&cnt),
                "skewed hash bucket {idx}: count={cnt} (expected ~64)"
            );
        }
    }

    #[test]
    fn exact_match_checks_every_key_field_even_under_forced_hash_collision() {
        let cache = TranspositionCache::new(1);
        let board = sample_board(42);
        let base_key = CacheKey::new(&board, false, 2, 100, 200, 300);

        // Verify all three CacheValue variants round-trip bit-exactly.
        let v_scalar = CacheValue::Scalar(-0.123_456_789_012_345);
        cache.put(&base_key, v_scalar);
        assert_eq!(cache.get(&base_key), Some(v_scalar));

        let v_jan = CacheValue::Janowski {
            val: 0.432_109_876_543_21,
            sec: -0.987_654_321_098_76,
        };
        cache.put(&base_key, v_jan);
        assert_eq!(cache.get(&base_key), Some(v_jan));

        let v_p5 = CacheValue::Prob5([0.6123, 0.2145, 0.0123, 0.0891, 0.0042]);
        cache.put(&base_key, v_p5);
        assert_eq!(cache.get(&base_key), Some(v_p5));

        // Perturb every single key field while deliberately forcing identical
        // `hash_lo` and `hash_hi` to verify full field-level collision rejection.
        for i in 0..29 {
            let mut k = base_key;
            let word = i / 8;
            let shift = (i % 8) * 8;
            k.packed_words[word] ^= 1u64 << shift;
            assert_eq!(
                cache.get(&k),
                None,
                "forced collision matched with mutated packed_board byte {i}"
            );
        }

        let mut k_folded = base_key;
        k_folded.folded = !k_folded.folded;
        assert_eq!(cache.get(&k_folded), None);

        let mut k_depth = base_key;
        k_depth.depth = 1;
        assert_eq!(cache.get(&k_depth), None);

        let mut k_ctx = base_key;
        k_ctx.ctx_tag ^= 1;
        assert_eq!(cache.get(&k_ctx), None);

        let mut k_filter = base_key;
        k_filter.filter_hash ^= 1;
        assert_eq!(cache.get(&k_filter), None);

        let mut k_cfg = base_key;
        k_cfg.config_hash ^= 1;
        assert_eq!(cache.get(&k_cfg), None);

        // Original key must still hit cleanly.
        assert_eq!(cache.get(&base_key), Some(v_p5));
    }

    #[test]
    fn two_way_replacement_policy_and_in_place_update() {
        let cache = TranspositionCache::with_bucket_count(4);
        let board = sample_board(3);

        // Force all keys into bucket 0 by using identical `hash_lo`.
        let make_key = |ctx_tag: u64, depth: u8, hash_hi: u64| {
            let mut k = CacheKey::new(&board, false, depth, ctx_tag, 1, 1);
            k.hash_lo = 0;
            k.hash_hi = hash_hi;
            k
        };

        let ka = make_key(1, 2, 0);
        let kb = make_key(2, 1, 1);
        cache.put(&ka, CacheValue::Scalar(1.0));
        cache.put(&kb, CacheValue::Scalar(2.0));
        assert_eq!(cache.get(&ka), Some(CacheValue::Scalar(1.0)));
        assert_eq!(cache.get(&kb), Some(CacheValue::Scalar(2.0)));

        // Updating an existing key updates in place without evicting the other way.
        cache.put(&ka, CacheValue::Scalar(1.5));
        assert_eq!(cache.get(&ka), Some(CacheValue::Scalar(1.5)));
        assert_eq!(cache.get(&kb), Some(CacheValue::Scalar(2.0)));

        // Inserting a 3rd key evicts the shallower way (`kb` at depth 1), preserving `ka` (depth 2).
        let kc = make_key(3, 2, 2);
        cache.put(&kc, CacheValue::Scalar(3.0));
        assert_eq!(cache.get(&ka), Some(CacheValue::Scalar(1.5)));
        assert_eq!(cache.get(&kb), None);
        assert_eq!(cache.get(&kc), Some(CacheValue::Scalar(3.0)));

        // Equal depth (both 2): deterministic tie-break via `hash_hi & 1`.
        // `ka` is in way 0, `kc` is in way 1. `hash_hi & 1 == 0` replaces way 0 (`ka`).
        let kd = make_key(4, 2, 10); // even -> way 0
        cache.put(&kd, CacheValue::Scalar(4.0));
        assert_eq!(cache.get(&ka), None);
        assert_eq!(cache.get(&kd), Some(CacheValue::Scalar(4.0)));
        assert_eq!(cache.get(&kc), Some(CacheValue::Scalar(3.0)));

        // `hash_hi & 1 == 1` replaces way 1 (`kc`).
        let ke = make_key(5, 2, 11); // odd -> way 1
        cache.put(&ke, CacheValue::Scalar(5.0));
        assert_eq!(cache.get(&kd), Some(CacheValue::Scalar(4.0)));
        assert_eq!(cache.get(&kc), None);
        assert_eq!(cache.get(&ke), Some(CacheValue::Scalar(5.0)));
    }

    #[test]
    fn clear_invalidates_in_o1_and_handles_generation_wraparound() {
        // Use enough buckets so 32 independent keys don't suffer 3-way birthday evictions.
        let cache = TranspositionCache::with_bucket_count(512);
        let keys: Vec<CacheKey> = (0u8..32)
            .map(|i| CacheKey::new(&sample_board(i), i & 1 != 0, 2, u64::from(i), 7, 9))
            .collect();

        for (i, k) in keys.iter().enumerate() {
            cache.put(k, CacheValue::Scalar(i as f64));
        }
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(cache.get(k), Some(CacheValue::Scalar(i as f64)));
        }

        let st_before = cache.stats();
        assert_eq!(st_before.stores, 32);
        assert_eq!(st_before.hits, 32);
        assert_eq!(st_before.misses, 0);

        // O(1) clear invalidates every entry without memset.
        cache.clear();
        for k in &keys {
            assert_eq!(cache.get(k), None);
        }
        assert_eq!(cache.stats().misses, 32);

        // Fresh inserts after clear succeed cleanly.
        for (i, k) in keys.iter().enumerate() {
            cache.put(k, CacheValue::Scalar(100.0 + i as f64));
        }
        for (i, k) in keys.iter().enumerate() {
            assert_eq!(cache.get(k), Some(CacheValue::Scalar(100.0 + i as f64)));
        }

        // Simulate generation wrap-around from `u32::MAX` -> `0` -> `1`.
        cache.generation.store(u32::MAX, Ordering::Release);
        cache.put(&keys[0], CacheValue::Scalar(999.0));
        assert_eq!(cache.get(&keys[0]), Some(CacheValue::Scalar(999.0)));

        cache.clear();
        assert_eq!(cache.generation.load(Ordering::Acquire), 1);
        assert_eq!(cache.get(&keys[0]), None);
        cache.put(&keys[0], CacheValue::Scalar(1234.0));
        assert_eq!(cache.get(&keys[0]), Some(CacheValue::Scalar(1234.0)));
    }

    #[test]
    fn concurrent_10_thread_stress_zero_torn_reads() {
        // Use only 64 buckets across 10 threads to maximize bucket contention,
        // exercising spinlocks, evictions, in-place updates, and concurrent clears.
        let cache = Arc::new(TranspositionCache::with_bucket_count(64));
        let num_keys = 128usize;
        let keys: Arc<Vec<CacheKey>> = Arc::new(
            (0..num_keys)
                .map(|k| {
                    let b = sample_board((k % 251) as u8);
                    CacheKey::new(
                        &b,
                        k & 1 != 0,
                        1 + (k % 2) as u8,
                        k as u64,
                        0xfeed_face,
                        0xcafe_babe,
                    )
                })
                .collect(),
        );

        // Deterministic value encoder/validator that detects any torn read across
        // tag, scalar, Janowski pair, or 5-element Prob5 array.
        let encode_value = |k: usize, ver: u32| -> CacheValue {
            let base = (k as u64) * 100_000 + u64::from(ver);
            match k % 3 {
                0 => CacheValue::Scalar(base as f64),
                1 => {
                    let val = (base as f64) * 0.25;
                    let sec = -2.0 * val + 7.5;
                    CacheValue::Janowski { val, sec }
                }
                _ => {
                    let p0 = (base as f64) * 0.125;
                    CacheValue::Prob5([p0, p0 + 1.0, p0 + 2.0, p0 + 3.0, p0 + 4.0])
                }
            }
        };

        let validate_value = |k: usize, v: CacheValue| match (k % 3, v) {
            (0, CacheValue::Scalar(x)) => {
                assert_eq!(x.fract(), 0.0, "torn scalar fraction for key {k}: {x}");
                let base = x as u64;
                assert_eq!(
                    (base / 100_000) as usize,
                    k,
                    "torn scalar key mismatch for key {k}: {x}"
                );
            }
            (1, CacheValue::Janowski { val, sec }) => {
                let expected_sec = -2.0 * val + 7.5;
                assert_eq!(
                    sec.to_bits(),
                    expected_sec.to_bits(),
                    "torn Janowski pair for key {k}: val={val}, sec={sec}"
                );
                let base = (val * 4.0) as u64;
                assert_eq!(
                    (base / 100_000) as usize,
                    k,
                    "torn Janowski key mismatch for key {k}: val={val}"
                );
            }
            (2, CacheValue::Prob5(p)) => {
                for (j, &pj) in p.iter().enumerate() {
                    let expected = p[0] + j as f64;
                    assert_eq!(
                        pj.to_bits(),
                        expected.to_bits(),
                        "torn Prob5 lane {j} for key {k}: {p:?}"
                    );
                }
                let base = (p[0] * 8.0) as u64;
                assert_eq!(
                    (base / 100_000) as usize,
                    k,
                    "torn Prob5 key mismatch for key {k}: {p:?}"
                );
            }
            (_, other) => panic!("torn CacheValue variant for key {k}: {other:?}"),
        };

        let threads = 10usize;
        let ops_per_thread = 50_000usize;
        let mut handles = Vec::with_capacity(threads);

        for tid in 0..threads {
            let cache = Arc::clone(&cache);
            let keys = Arc::clone(&keys);
            handles.push(thread::spawn(move || {
                let mut rng = 0x1234_5678_9abc_def0u64 ^ ((tid as u64 + 1) * 0x9e37_79b9_7f4a_7c15);
                let mut local_hits = 0u64;
                for step in 0..ops_per_thread {
                    let r = splitmix64_next(&mut rng);
                    let k = (r as usize) % num_keys;
                    if (r >> 62) == 0 {
                        let ver = ((step + tid * 17) % 50_000) as u32;
                        cache.put(&keys[k], encode_value(k, ver));
                    } else if let Some(val) = cache.get(&keys[k]) {
                        validate_value(k, val);
                        local_hits += 1;
                    }
                    // Thread 0 periodically exercises O(1) clear concurrently.
                    if tid == 0 && step > 0 && step % 12_500 == 0 {
                        cache.clear();
                    }
                }
                local_hits
            }));
        }

        let mut total_hits = 0u64;
        for h in handles {
            total_hits += h.join().expect("worker thread panicked");
        }

        let st = cache.stats();
        assert_eq!(st.hits, total_hits);
        assert!(st.hits > 0, "expected non-zero concurrent hits");
        assert!(st.misses > 0, "expected non-zero concurrent misses");
        assert!(st.stores > 0, "expected non-zero concurrent stores");
    }

    #[test]
    fn seqlock_extreme_contention_zero_torn_reads_and_readonly_hit_scaling() {
        // 1) Extreme writer/reader contention on a tiny 4-bucket table (8 ways total)
        //    with 2 dedicated writers constantly overwriting keys + 10 concurrent readers
        //    verifying every single hit is 100% tear-free.
        let cache = Arc::new(TranspositionCache::with_bucket_count(4));
        let num_keys = 8usize;
        let keys: Arc<Vec<CacheKey>> = Arc::new(
            (0..num_keys)
                .map(|k| {
                    let b = sample_board((k * 13 + 5) as u8);
                    CacheKey::new(&b, (k & 1) != 0, 2, k as u64, 0xaaaa_bbbb, 0xcccc_dddd)
                })
                .collect(),
        );

        let encode_val = |k: usize, ver: u64| -> CacheValue {
            let base = (k as u64) * 1_000_000 + ver;
            match k % 3 {
                0 => CacheValue::Scalar(base as f64),
                1 => CacheValue::Janowski {
                    val: base as f64,
                    sec: -3.0 * (base as f64) + 1.25,
                },
                _ => {
                    let p0 = (base as f64) * 0.25;
                    CacheValue::Prob5([p0, p0 + 0.5, p0 + 1.0, p0 + 1.5, p0 + 2.0])
                }
            }
        };

        let verify_val = |k: usize, v: CacheValue| match (k % 3, v) {
            (0, CacheValue::Scalar(x)) => {
                let base = x as u64;
                assert_eq!(
                    (base / 1_000_000) as usize,
                    k,
                    "torn scalar on key {k}: {x}"
                );
            }
            (1, CacheValue::Janowski { val, sec }) => {
                assert_eq!(
                    sec.to_bits(),
                    (-3.0 * val + 1.25).to_bits(),
                    "torn Janowski on key {k}: val={val}, sec={sec}"
                );
                assert_eq!(((val as u64) / 1_000_000) as usize, k);
            }
            (2, CacheValue::Prob5(p)) => {
                for (j, &pj) in p.iter().enumerate() {
                    let exp = p[0] + 0.5 * (j as f64);
                    assert_eq!(
                        pj.to_bits(),
                        exp.to_bits(),
                        "torn Prob5[{j}] on key {k}: {p:?}"
                    );
                }
                assert_eq!((((p[0] * 4.0) as u64) / 1_000_000) as usize, k);
            }
            (_, other) => panic!("torn CacheValue variant on key {k}: {other:?}"),
        };

        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let mut writers = Vec::new();
        for wid in 0..2usize {
            let cache = Arc::clone(&cache);
            let keys = Arc::clone(&keys);
            writers.push(thread::spawn(move || {
                for step in 0..40_000u64 {
                    let k = ((step as usize) + wid * 3) % num_keys;
                    cache.put(&keys[k], encode_val(k, step % 500_000));
                }
            }));
        }

        let mut readers = Vec::new();
        for rid in 0..10usize {
            let cache = Arc::clone(&cache);
            let keys = Arc::clone(&keys);
            let stop = Arc::clone(&stop);
            readers.push(thread::spawn(move || {
                let mut rng = 0xdead_beef_cafe_0000u64 ^ ((rid as u64 + 1) * 0x9e37_79b9_7f4a_7c15);
                let mut hits = 0u64;
                while !stop.load(Ordering::Relaxed) {
                    let k = (splitmix64_next(&mut rng) as usize) % num_keys;
                    if let Some(v) = cache.get(&keys[k]) {
                        verify_val(k, v);
                        hits += 1;
                    }
                }
                hits
            }));
        }

        for w in writers {
            w.join().expect("writer panicked");
        }
        stop.store(true, Ordering::Relaxed);
        let mut read_hits = 0u64;
        for r in readers {
            read_hits += r.join().expect("reader panicked");
        }
        assert!(read_hits > 0, "expected concurrent seqlock read hits");

        // 2) Pure read-only hot-bucket check: all 8 threads hit the exact same bucket
        //    with zero sequence mutations (proving reads never modify bucket state).
        let hot_cache = Arc::new(TranspositionCache::with_bucket_count(4));
        let hot_key = keys[0];
        let hot_val = CacheValue::Prob5([0.62, 0.21, 0.01, 0.09, 0.005]);
        hot_cache.put(&hot_key, hot_val);
        let hot_idx = (hot_key.hash_lo as usize) & hot_cache.mask;
        let seq_before = hot_cache.buckets[hot_idx].seq.load(Ordering::Acquire);
        assert_eq!(seq_before & 1, 0);

        let n_threads = 8usize;
        let reads_per_thread = 100_000usize;
        let mut rhandles = Vec::with_capacity(n_threads);
        for _ in 0..n_threads {
            let c = Arc::clone(&hot_cache);
            rhandles.push(thread::spawn(move || {
                for _ in 0..reads_per_thread {
                    assert_eq!(c.get(&hot_key), Some(hot_val));
                }
            }));
        }
        for h in rhandles {
            h.join().expect("hot reader panicked");
        }
        assert_eq!(
            hot_cache.buckets[hot_idx].seq.load(Ordering::Acquire),
            seq_before,
            "read-only hits must never mutate the bucket seqlock sequence"
        );
        assert_eq!(
            hot_cache.stats().hits,
            (n_threads * reads_per_thread) as u64
        );
    }

    #[test]
    fn track_stats_false_skips_counters_and_local_cache_roundtrips() {
        let cache = TranspositionCache::with_options(1, false);
        assert!(cache.is_enabled());
        assert!(!cache.tracks_stats());
        let k1 = CacheKey::new(&sample_board(5), false, 2, 10, 20, 30);
        assert_eq!(cache.get(&k1), None);
        cache.put(&k1, CacheValue::Scalar(0.75));
        assert_eq!(cache.get(&k1), Some(CacheValue::Scalar(0.75)));
        let st = cache.stats();
        assert_eq!(st.hits, 0);
        assert_eq!(st.misses, 0);
        assert_eq!(st.stores, 0);

        let mut local = LocalTranspositionCache::new_kb(512);
        assert!(local.is_enabled());
        assert_eq!(local.bytes(), 512 * 1024);
        let k2 = CacheKey::new(&sample_board(9), true, 1, 99, 88, 77);
        let v_p5 = CacheValue::Prob5([0.6, 0.2, 0.01, 0.1, 0.005]);
        assert_eq!(local.get(&k1), None);
        local.put(&k1, CacheValue::Scalar(-0.25));
        local.put(&k2, v_p5);
        assert_eq!(local.get(&k1), Some(CacheValue::Scalar(-0.25)));
        assert_eq!(local.get(&k2), Some(v_p5));
        local.clear();
        assert_eq!(local.get(&k1), None);
        assert_eq!(local.get(&k2), None);

        // Generation wrap-around in local cache.
        local.generation = u32::MAX;
        local.put(&k1, CacheValue::Scalar(1.25));
        assert_eq!(local.get(&k1), Some(CacheValue::Scalar(1.25)));
        local.clear();
        assert_eq!(local.generation, 1);
        assert_eq!(local.get(&k1), None);
    }
}
