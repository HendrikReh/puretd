//! 32 MB L2/SLC-resident bit-exact deterministic transposition cache.
//!
//! - 128-byte aligned sharded 2-way buckets (Apple Silicon M4 cache-line size).
//! - Complete collision-free key: 128-bit Zobrist hash + 29-byte packed board
//!   verification + `folded` (`W`/`V`), `depth`, `filter_hash` (at and below `d`),
//!   `config_hash`, and `ctx_tag` (money or match cube context).
//! - Full-precision `f64` stored values (`Scalar`, `Janowski`, `Prob5`).
//! - O(1) session invalidation via generation counter (no `memset` clear stalls).

use std::cell::UnsafeCell;
use std::fmt;
use std::hint::spin_loop;
use std::mem::{align_of, size_of};
use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::OnceLock;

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
    /// Exact packed board representation (24 points + 2 bars + 2 offs + turn = 29 bytes).
    pub packed_board: [u8; 29],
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

    /// Construct a `CacheKey` with a deterministic 128-bit Zobrist hash.
    pub fn new(
        board: &BoardState,
        folded: bool,
        depth: u8,
        ctx_tag: u64,
        filter_hash: u64,
        config_hash: u64,
    ) -> Self {
        let packed_board = Self::pack_board(board);
        let (hash_lo, hash_hi) = zobrist_128(
            &packed_board,
            folded,
            depth,
            ctx_tag,
            filter_hash,
            config_hash,
        );
        Self {
            hash_lo,
            hash_hi,
            packed_board,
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

#[inline]
const fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    splitmix64_mix(*state)
}

struct ZobristTables {
    board: [[[u64; 2]; 256]; 29],
    folded: [[u64; 2]; 2],
    depth: [[u64; 2]; 256],
}

impl ZobristTables {
    fn build() -> Box<Self> {
        let mut state: u64 = 0x5055_5245_5444_5454; // "PURETDTT"
        let mut tables = Box::new(Self {
            board: [[[0u64; 2]; 256]; 29],
            folded: [[0u64; 2]; 2],
            depth: [[0u64; 2]; 256],
        });
        for byte_table in &mut tables.board {
            for pair in byte_table.iter_mut() {
                pair[0] = splitmix64_next(&mut state);
                pair[1] = splitmix64_next(&mut state);
            }
        }
        for pair in &mut tables.folded {
            pair[0] = splitmix64_next(&mut state);
            pair[1] = splitmix64_next(&mut state);
        }
        for pair in &mut tables.depth {
            pair[0] = splitmix64_next(&mut state);
            pair[1] = splitmix64_next(&mut state);
        }
        tables
    }
}

#[inline]
fn zobrist_tables() -> &'static ZobristTables {
    static TABLES: OnceLock<Box<ZobristTables>> = OnceLock::new();
    TABLES.get_or_init(ZobristTables::build)
}

/// Compute a deterministic 128-bit Zobrist hash for a cache key.
pub fn zobrist_128(
    packed_board: &[u8; 29],
    folded: bool,
    depth: u8,
    ctx_tag: u64,
    filter_hash: u64,
    config_hash: u64,
) -> (u64, u64) {
    let tables = zobrist_tables();

    let f = usize::from(folded);
    let d = usize::from(depth);
    let mut lo = tables.folded[f][0] ^ tables.depth[d][0];
    let mut hi = tables.folded[f][1] ^ tables.depth[d][1];

    for (i, &b) in packed_board.iter().enumerate() {
        let pair = tables.board[i][usize::from(b)];
        lo ^= pair[0];
        hi ^= pair[1];
    }

    // Mix context, filter, and config hashes with distinct domain salts so
    // equal inputs never cancel and single-bit flips avalanche across all 128 bits.
    lo ^= splitmix64_mix(ctx_tag.wrapping_add(0x9e37_79b9_7f4a_7c15));
    hi ^= splitmix64_mix(
        ctx_tag
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(0x517c_c1b7_2722_0a95),
    );

    lo ^= splitmix64_mix(filter_hash.wrapping_add(0xd1b5_4a32_d192_ed03));
    hi ^= splitmix64_mix(
        filter_hash
            .wrapping_mul(0xbf58_476d_1ce4_e5b9)
            .wrapping_add(0x2545_f491_4f6c_dd1d),
    );

    lo ^= splitmix64_mix(config_hash.wrapping_add(0x94d0_49bb_1331_11eb));
    hi ^= splitmix64_mix(
        config_hash
            .wrapping_mul(0x94d0_49bb_1331_11eb)
            .wrapping_add(0x369d_ea0f_31a5_3f85),
    );

    let final_lo = splitmix64_mix(lo ^ hi.rotate_left(29));
    let final_hi = splitmix64_mix(hi ^ final_lo.rotate_left(37));
    (final_lo, final_hi)
}

/// One way in a 2-way transposition bucket (120 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
struct Way {
    hash_lo: u64,
    hash_hi: u64,
    ctx_tag: u64,
    filter_hash: u64,
    config_hash: u64,
    val: [f64; 5],
    generation: u32,
    packed_board: [u8; 29],
    folded: bool,
    depth: u8,
    val_tag: u8,
}

impl Way {
    #[inline]
    const fn empty() -> Self {
        Self {
            hash_lo: 0,
            hash_hi: 0,
            ctx_tag: 0,
            filter_hash: 0,
            config_hash: 0,
            val: [0.0; 5],
            generation: 0,
            packed_board: [0u8; 29],
            folded: false,
            depth: 0,
            val_tag: TAG_SCALAR,
        }
    }

    #[inline]
    fn matches(&self, key: &CacheKey, cur_gen: u32) -> bool {
        self.generation == cur_gen
            && self.hash_lo == key.hash_lo
            && self.hash_hi == key.hash_hi
            && self.depth == key.depth
            && self.folded == key.folded
            && self.ctx_tag == key.ctx_tag
            && self.filter_hash == key.filter_hash
            && self.config_hash == key.config_hash
            && self.packed_board == key.packed_board
    }

    #[inline]
    fn write(&mut self, key: &CacheKey, value: CacheValue, generation: u32) {
        self.hash_lo = key.hash_lo;
        self.hash_hi = key.hash_hi;
        self.ctx_tag = key.ctx_tag;
        self.filter_hash = key.filter_hash;
        self.config_hash = key.config_hash;
        self.packed_board = key.packed_board;
        self.folded = key.folded;
        self.depth = key.depth;
        self.generation = generation;
        match value {
            CacheValue::Scalar(v) => {
                self.val_tag = TAG_SCALAR;
                self.val[0] = v;
            }
            CacheValue::Janowski { val, sec } => {
                self.val_tag = TAG_JANOWSKI;
                self.val[0] = val;
                self.val[1] = sec;
            }
            CacheValue::Prob5(p) => {
                self.val_tag = TAG_PROB5;
                self.val = p;
            }
        }
    }

    #[inline]
    fn read_value(&self) -> CacheValue {
        match self.val_tag {
            TAG_SCALAR => CacheValue::Scalar(self.val[0]),
            TAG_JANOWSKI => CacheValue::Janowski {
                val: self.val[0],
                sec: self.val[1],
            },
            _ => CacheValue::Prob5(self.val),
        }
    }
}

/// 128-byte aligned 2-way bucket (exactly 256 bytes = 2 Apple Silicon cache lines).
///
/// The per-bucket TTAS spinlock guards `ways` with `Acquire`/`Release` memory
/// ordering, preventing torn reads across `aarch64` P-cores with zero false sharing
/// between adjacent buckets.
#[repr(C, align(128))]
struct Bucket {
    lock: AtomicBool,
    ways: UnsafeCell<[Way; 2]>,
}

// SAFETY: Every read or write to `ways` occurs exclusively while holding `self.lock`
// (acquired with `Ordering::Acquire` and released with `Ordering::Release`), and
// `Way` consists solely of `Copy + Send` primitive types.
unsafe impl Sync for Bucket {}
unsafe impl Send for Bucket {}

const _: () = {
    assert!(align_of::<Bucket>() == 128);
    assert!(size_of::<Bucket>() == 256);
};

struct BucketGuard<'a> {
    bucket: &'a Bucket,
}

impl Deref for BucketGuard<'_> {
    type Target = [Way; 2];

    #[inline]
    fn deref(&self) -> &Self::Target {
        // SAFETY: `self` holds exclusive ownership of `self.bucket.lock`.
        unsafe { &*self.bucket.ways.get() }
    }
}

impl DerefMut for BucketGuard<'_> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        // SAFETY: `self` holds exclusive ownership of `self.bucket.lock`.
        unsafe { &mut *self.bucket.ways.get() }
    }
}

impl Drop for BucketGuard<'_> {
    #[inline]
    fn drop(&mut self) {
        self.bucket.lock.store(false, Ordering::Release);
    }
}

impl Bucket {
    #[inline]
    const fn empty() -> Self {
        Self {
            lock: AtomicBool::new(false),
            ways: UnsafeCell::new([Way::empty(), Way::empty()]),
        }
    }

    #[inline]
    fn lock(&self) -> BucketGuard<'_> {
        // Fast uncontended path.
        if self
            .lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_ok()
        {
            return BucketGuard { bucket: self };
        }
        self.lock_contended()
    }

    #[cold]
    fn lock_contended(&self) -> BucketGuard<'_> {
        let mut spins: u32 = 0;
        loop {
            while self.lock.load(Ordering::Relaxed) {
                if spins < 64 {
                    spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
            if self
                .lock
                .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                return BucketGuard { bucket: self };
            }
        }
    }
}

/// 128-byte padded wrapper to keep hot atomic telemetry counters off read-mostly cache lines.
#[repr(C, align(128))]
struct CachePadded<T>(T);

/// Thread-safe sharded transposition table (`Send + Sync`).
pub struct TranspositionCache {
    buckets: Box<[Bucket]>,
    mask: usize,
    generation: AtomicU32,
    hits: CachePadded<AtomicU64>,
    misses: CachePadded<AtomicU64>,
    stores: CachePadded<AtomicU64>,
}

impl fmt::Debug for TranspositionCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("TranspositionCache")
            .field("enabled", &self.is_enabled())
            .field("stats", &self.stats())
            .finish()
    }
}

impl TranspositionCache {
    /// Create a cache sized to approximately `cache_mb` MiB (`0` disables caching).
    pub fn new(cache_mb: usize) -> Self {
        if cache_mb == 0 {
            return Self::with_bucket_count(0);
        }
        let target_bytes = cache_mb.saturating_mul(1024 * 1024);
        let raw_buckets = (target_bytes / size_of::<Bucket>()).max(1);
        let num_buckets = 1usize << raw_buckets.ilog2();
        Self::with_bucket_count(num_buckets)
    }

    fn with_bucket_count(num_buckets: usize) -> Self {
        debug_assert!(num_buckets == 0 || num_buckets.is_power_of_two());
        let buckets = if num_buckets == 0 {
            Box::default()
        } else {
            let mut vec = Vec::with_capacity(num_buckets);
            vec.resize_with(num_buckets, Bucket::empty);
            vec.into_boxed_slice()
        };
        let mask = num_buckets.saturating_sub(1);
        Self {
            buckets,
            mask,
            generation: AtomicU32::new(1),
            hits: CachePadded(AtomicU64::new(0)),
            misses: CachePadded(AtomicU64::new(0)),
            stores: CachePadded(AtomicU64::new(0)),
        }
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
                            let mut ways = bucket.lock();
                            ways[0].generation = 0;
                            ways[1].generation = 0;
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

    /// Probe the cache for an exact match on `key`.
    #[inline]
    pub fn get(&self, key: &CacheKey) -> Option<CacheValue> {
        if self.buckets.is_empty() {
            return None;
        }
        let idx = (key.hash_lo as usize) & self.mask;
        let ways = self.buckets[idx].lock();
        let cur_gen = self.generation.load(Ordering::Acquire);
        if cur_gen != 0 {
            if ways[0].matches(key, cur_gen) {
                let val = ways[0].read_value();
                drop(ways);
                self.hits.0.fetch_add(1, Ordering::Relaxed);
                return Some(val);
            }
            if ways[1].matches(key, cur_gen) {
                let val = ways[1].read_value();
                drop(ways);
                self.hits.0.fetch_add(1, Ordering::Relaxed);
                return Some(val);
            }
        }
        drop(ways);
        self.misses.0.fetch_add(1, Ordering::Relaxed);
        None
    }

    /// Insert `val` for `key` into its 2-way bucket (replacing the shallower or stale way).
    #[inline]
    pub fn put(&self, key: &CacheKey, val: CacheValue) {
        if self.buckets.is_empty() {
            return;
        }
        let idx = (key.hash_lo as usize) & self.mask;
        let mut ways = self.buckets[idx].lock();
        let cur_gen = self.generation.load(Ordering::Acquire);
        if cur_gen == 0 {
            return;
        }

        let slot = if ways[0].matches(key, cur_gen) {
            0
        } else if ways[1].matches(key, cur_gen) {
            1
        } else if ways[0].generation != cur_gen {
            0
        } else if ways[1].generation != cur_gen {
            1
        } else if ways[0].depth < ways[1].depth {
            0
        } else if ways[1].depth < ways[0].depth {
            1
        } else {
            (key.hash_hi & 1) as usize
        };

        ways[slot].write(key, val, cur_gen);
        drop(ways);
        self.stores.0.fetch_add(1, Ordering::Relaxed);
    }

    /// Read current cache telemetry counters.
    pub fn stats(&self) -> CacheStats {
        let num_buckets = self.buckets.len();
        CacheStats {
            hits: self.hits.0.load(Ordering::Relaxed),
            misses: self.misses.0.load(Ordering::Relaxed),
            stores: self.stores.0.load(Ordering::Relaxed),
            capacity_entries: num_buckets * 2,
            bytes: num_buckets * size_of::<Bucket>(),
        }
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
            k.packed_board[i] = k.packed_board[i].wrapping_add(1);
            assert_eq!(
                cache.get(&k),
                None,
                "forced collision matched with mutated packed_board[{i}]"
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
        let cache = TranspositionCache::with_bucket_count(64);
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
}
