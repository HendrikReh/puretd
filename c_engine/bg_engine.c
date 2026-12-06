/*
 * bg_engine.c -- Backgammon engine: board state, move generation, encoding.
 *
 * C port of backgammon_engine.py and encoding.py. Compiled as a shared
 * library and called via ctypes (bg_fast.py).
 */

#include "bg_engine.h"
#include <stdint.h>
#include <assert.h>
#include <string.h>  /* memcpy, memset */
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

/* ── Board state ───────────────────────────────────────────────── */

void board_init(BoardState *s) {
    memset(s, 0, sizeof(BoardState));
    /* WHITE checkers (positive) */
    s->points[23] = 2;    /* point 24 */
    s->points[12] = 5;    /* point 13 */
    s->points[7]  = 3;    /* point 8  */
    s->points[5]  = 5;    /* point 6  */
    /* BLACK checkers (negative) */
    s->points[0]  = -2;   /* point 1  */
    s->points[11] = -5;   /* point 12 */
    s->points[16] = -3;   /* point 17 */
    s->points[18] = -5;   /* point 19 */
    s->turn = WHITE;
}

int board_is_game_over(const BoardState *s) {
    return s->off[WHITE] == NUM_CHECKERS || s->off[BLACK] == NUM_CHECKERS;
}

int board_winner(const BoardState *s) {
    if (s->off[WHITE] == NUM_CHECKERS) return WHITE;
    if (s->off[BLACK] == NUM_CHECKERS) return BLACK;
    return -1;
}

void board_switch_turn(BoardState *s) {
    s->turn = 1 - s->turn;
}

/* ── Encoding ──────────────────────────────────────────────────── */

/* Thermometer LUT for checker counts 0..15: 0-ULP identical to the scalar
 * formula {1, n>=2, n>=3, (n-3)*0.5f}. Aligned for single-instruction NEON
 * load/store without a preceding memset. */
static const float THERM[16][4] __attribute__((aligned(16))) = {
    {0.0f, 0.0f, 0.0f, 0.0f},
    {1.0f, 0.0f, 0.0f, 0.0f},
    {1.0f, 1.0f, 0.0f, 0.0f},
    {1.0f, 1.0f, 1.0f, 0.0f},
    {1.0f, 1.0f, 1.0f, 0.5f},
    {1.0f, 1.0f, 1.0f, 1.0f},
    {1.0f, 1.0f, 1.0f, 1.5f},
    {1.0f, 1.0f, 1.0f, 2.0f},
    {1.0f, 1.0f, 1.0f, 2.5f},
    {1.0f, 1.0f, 1.0f, 3.0f},
    {1.0f, 1.0f, 1.0f, 3.5f},
    {1.0f, 1.0f, 1.0f, 4.0f},
    {1.0f, 1.0f, 1.0f, 4.5f},
    {1.0f, 1.0f, 1.0f, 5.0f},
    {1.0f, 1.0f, 1.0f, 5.5f},
    {1.0f, 1.0f, 1.0f, 6.0f},
};

static const float BAR_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 2.5f, 3.0f, 3.5f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
};

/* Exact IEEE-754 float32 (float)k / 15.0f for k = 0..15 (0-ULP identical). */
static const float OFF_LUT[16] = {
    0.0f / 15.0f,  1.0f / 15.0f,  2.0f / 15.0f,  3.0f / 15.0f,
    4.0f / 15.0f,  5.0f / 15.0f,  6.0f / 15.0f,  7.0f / 15.0f,
    8.0f / 15.0f,  9.0f / 15.0f, 10.0f / 15.0f, 11.0f / 15.0f,
   12.0f / 15.0f, 13.0f / 15.0f, 14.0f / 15.0f, 15.0f / 15.0f,
};

static inline void store_therm4(float *dst, int n) {
    if (__builtin_expect((unsigned)n <= 15u, 1)) {
#ifdef __ARM_NEON
        vst1q_f32(dst, vld1q_f32(THERM[n]));
#else
        memcpy(dst, THERM[n], 4 * sizeof(float));
#endif
    } else {
        dst[0] = 1.0f;
        dst[1] = 1.0f;
        dst[2] = 1.0f;
        dst[3] = (float)(n - 3) * 0.5f;
    }
}

void encode_state(const BoardState *s, float *x) {
    /* Perspective encoding, from the on-roll player's view:
     *   [0..95]   MY checkers: 24 points * 4 units
     *   [96]      MY bar / 2
     *   [97]      MY off / 15
     *   [98..193] OPPONENT checkers: 24 points * 4 units
     *   [194]     OPPONENT bar / 2
     *   [195]     OPPONENT off / 15
     * Writes every one of the 196 floats directly via THERM/BAR/OFF LUTs
     * (no preceding memset, branchless point sign split).
     */
    if (s->turn == WHITE) {
        for (int idx = 0; idx < 24; idx++) {
            const int v = s->points[idx];
            const int my  = v > 0 ? v : 0;
            const int opp = v < 0 ? -v : 0;
            store_therm4(x + idx * 4, my);
            store_therm4(x + 98 + idx * 4, opp);
        }
        const int bw = s->bar[WHITE], ow = s->off[WHITE];
        const int bb = s->bar[BLACK], ob = s->off[BLACK];
        x[96]  = (unsigned)bw <= 15u ? BAR_LUT[bw] : bw * 0.5f;
        x[97]  = (unsigned)ow <= 15u ? OFF_LUT[ow] : ow / 15.0f;
        x[194] = (unsigned)bb <= 15u ? BAR_LUT[bb] : bb * 0.5f;
        x[195] = (unsigned)ob <= 15u ? OFF_LUT[ob] : ob / 15.0f;
    } else {
        for (int idx = 0; idx < 24; idx++) {
            const int v = s->points[idx];
            const int my  = v < 0 ? -v : 0;
            const int opp = v > 0 ? v : 0;
            const int dst = (23 - idx) * 4;
            store_therm4(x + dst, my);
            store_therm4(x + 98 + dst, opp);
        }
        const int bw = s->bar[WHITE], ow = s->off[WHITE];
        const int bb = s->bar[BLACK], ob = s->off[BLACK];
        x[96]  = (unsigned)bb <= 15u ? BAR_LUT[bb] : bb * 0.5f;
        x[97]  = (unsigned)ob <= 15u ? OFF_LUT[ob] : ob / 15.0f;
        x[194] = (unsigned)bw <= 15u ? BAR_LUT[bw] : bw * 0.5f;
        x[195] = (unsigned)ow <= 15u ? OFF_LUT[ow] : ow / 15.0f;
    }
}


/* ── Internal: 32-byte CompactBoard + 24-bit bitmasks ──────────── */

/* Lossless 32-byte board representation (doubles directly as 4 x uint64_t
 * hash key with zero repacking at DFS leaves). */
typedef union {
    struct {
        int8_t  points[24];
        uint8_t bar[2];
        uint8_t off[2];
        uint8_t turn;
        uint8_t pad[3];
    } f;
    uint64_t k[4];
} CompactBoard;

_Static_assert(sizeof(CompactBoard) == 32, "CompactBoard must be 32 bytes");

static inline void compact_from_board(const BoardState *s, CompactBoard *cb,
                                      uint32_t *my_mask, uint32_t *opp_block,
                                      uint32_t *opp_blot) {
    cb->k[3] = 0;
    const int is_white = (s->turn == WHITE);
    uint32_t my_m = 0, blk_m = 0, blt_m = 0;
    for (int i = 0; i < NUM_POINTS; i++) {
        const int v = s->points[i];
        cb->f.points[i] = (int8_t)v;
        if (is_white) {
            if (v > 0) my_m |= 1u << i;
            else if (v == -1) blt_m |= 1u << i;
            else if (v <= -2) blk_m |= 1u << i;
        } else {
            if (v < 0) my_m |= 1u << i;
            else if (v == 1) blt_m |= 1u << i;
            else if (v >= 2) blk_m |= 1u << i;
        }
    }
    cb->f.bar[0] = (uint8_t)s->bar[0];
    cb->f.bar[1] = (uint8_t)s->bar[1];
    cb->f.off[0] = (uint8_t)s->off[0];
    cb->f.off[1] = (uint8_t)s->off[1];
    cb->f.turn   = (uint8_t)s->turn;
    *my_mask   = my_m;
    *opp_block = blk_m;
    *opp_blot  = blt_m;
}

static inline void compact_to_board_flipped(const CompactBoard *cb, BoardState *s) {
    for (int i = 0; i < NUM_POINTS; i++) s->points[i] = (int)cb->f.points[i];
    s->bar[0] = (int)cb->f.bar[0];
    s->bar[1] = (int)cb->f.bar[1];
    s->off[0] = (int)cb->f.off[0];
    s->off[1] = (int)cb->f.off[1];
    s->turn   = 1 - (int)cb->f.turn;
}

/* ── Internal: single-move generation (bitmask-accelerated) ────── */

typedef struct {
    Move moves[32];  /* upper bound on single moves for one die */
    int count;
} MoveList;

static inline void single_moves_compact(const CompactBoard *cb, uint32_t my_mask,
                                        uint32_t opp_block, int die, MoveList *ml) {
    const int player = (int)cb->f.turn;
    const int is_white = (player == WHITE);
    int cnt = 0;

    /* Must enter from bar first */
    if (cb->f.bar[player] > 0) {
        const int target = is_white ? (24 - die) : (die - 1);
        if (!((opp_block >> target) & 1u)) {
            ml->moves[0].src = BAR_SENTINEL;
            ml->moves[0].dst = target;
            cnt = 1;
        }
        ml->count = cnt;
        return;
    }

    /* Bear-off allowed only with every checker in the home board */
    const int can_bear_off = is_white
        ? ((my_mask & 0xFFFFC0u) == 0u)
        : ((my_mask & 0x03FFFFu) == 0u);

    /* Farthest checker from off (over-bear is allowed only from it) */
    int farthest = -1;
    if (can_bear_off && my_mask != 0u) {
        farthest = is_white ? (31 - __builtin_clz(my_mask)) : __builtin_ctz(my_mask);
    }

    /* Iterate set bits of my_mask in strictly ascending src order (0..23),
     * preserving exact first-discovery order of get_legal_plays. */
    uint32_t m = my_mask;
    if (is_white) {
        while (m) {
            const int src = __builtin_ctz(m);
            m &= m - 1u;
            const int target = src - die;
            if (target >= 0) {
                if (!((opp_block >> target) & 1u)) {
                    ml->moves[cnt].src = src;
                    ml->moves[cnt].dst = target;
                    cnt++;
                }
            } else if (can_bear_off) {
                const int d = src + 1;
                if (die == d || (die > d && src == farthest)) {
                    ml->moves[cnt].src = src;
                    ml->moves[cnt].dst = OFF_SENTINEL;
                    cnt++;
                }
            }
        }
    } else {
        while (m) {
            const int src = __builtin_ctz(m);
            m &= m - 1u;
            const int target = src + die;
            if (target <= 23) {
                if (!((opp_block >> target) & 1u)) {
                    ml->moves[cnt].src = src;
                    ml->moves[cnt].dst = target;
                    cnt++;
                }
            } else if (can_bear_off) {
                const int d = 24 - src;
                if (die == d || (die > d && src == farthest)) {
                    ml->moves[cnt].src = src;
                    ml->moves[cnt].dst = OFF_SENTINEL;
                    cnt++;
                }
            }
        }
    }
    ml->count = cnt;
}

/* ── Internal: apply a single move on CompactBoard ─────────────── */

static inline void apply_move_compact(const CompactBoard *cb, uint32_t my_mask,
                                      uint32_t opp_blot, const Move *m,
                                      CompactBoard *out, uint32_t *out_my,
                                      uint32_t *out_blot) {
    *out = *cb;
    const int player = (int)out->f.turn;
    const int8_t sign = (player == WHITE) ? 1 : -1;
    uint32_t n_my = my_mask;
    uint32_t n_blt = opp_blot;

    if (m->src == BAR_SENTINEL) {
        out->f.bar[player]--;
    } else {
        const int8_t nv = (int8_t)(out->f.points[m->src] - sign);
        out->f.points[m->src] = nv;
        if (nv == 0) n_my &= ~(1u << m->src);
    }

    if (m->dst == OFF_SENTINEL) {
        out->f.off[player]++;
    } else {
        const uint32_t dbit = 1u << m->dst;
        if (n_blt & dbit) {
            out->f.points[m->dst] = sign;
            out->f.bar[1 - player]++;
            n_blt &= ~dbit;
        } else {
            out->f.points[m->dst] = (int8_t)(out->f.points[m->dst] + sign);
        }
        n_my |= dbit;
    }
    *out_my = n_my;
    *out_blot = n_blt;
}

/* ── Internal: L1-resident AoS hash tables for deduplication ───── */

#define HASH_SIZE_ND   512
#define HASH_MASK_ND   (HASH_SIZE_ND - 1)
#define HASH_SIZE_DBL  4096
#define HASH_MASK_DBL  (HASH_SIZE_DBL - 1)

static inline unsigned int board_hash_key(const uint64_t k[4]) {
    uint64_t h = k[0] * 0x9E3779B97F4A7C15ULL ^ k[1] * 0xC2B2AE3D27D4EB4FULL
               ^ k[2] * 0x165667B19E3779F9ULL ^ k[3] * 0x27D4EB2F165667C5ULL;
    h ^= h >> 32;   /* the low half now depends on every input byte */
    return (unsigned int)((h * 0x9E3779B97F4A7C15ULL) >> 32);
}

static inline int key_equal(const uint64_t a[4], const uint64_t b[4]) {
    return a[0] == b[0] && a[1] == b[1] && a[2] == b[2] && a[3] == b[3];
}

/* 40-byte AoS slot: gen, play_idx, and 32-byte CompactBoard key share a
 * single cache line on every probe.
 * Non-doubles use a 512-slot table (20 KB, L1D-resident); doubles use a
 * 4096-slot table (160 KB) only when needed. */
typedef struct {
    uint32_t     gen;
    int32_t      play_idx;
    CompactBoard key;
} HashSlot;

_Static_assert(sizeof(HashSlot) == 40, "HashSlot must be 40 bytes");

typedef struct {
    HashSlot    *slots;
    unsigned int size;
    unsigned int mask;
    uint32_t     gen;
    int          count;
} BoardHashSet;

static _Thread_local HashSlot movegen_slots_nd[HASH_SIZE_ND];
static _Thread_local HashSlot movegen_slots_dbl[HASH_SIZE_DBL];
static _Thread_local uint32_t movegen_gen_nd = 0;
static _Thread_local uint32_t movegen_gen_dbl = 0;
static _Thread_local uint16_t movegen_leaf_slot[MAX_PLAYS];

#ifdef BG_TEST_HOOKS
/* Test builds only: set both generations (to exercise wraparound on both tables). */
void bg_test_set_dedup_gen(unsigned int gen) {
    movegen_gen_nd = (uint32_t)gen;
    movegen_gen_dbl = (uint32_t)gen;
}
#endif

static inline void hashset_init(BoardHashSet *hs, HashSlot *slots,
                                unsigned int size, uint32_t *pgen) {
    uint32_t g = *pgen + 1u;
    if (g == 0u) {
        for (unsigned int i = 0; i < size; i++) slots[i].gen = 0u;
        g = 1u;
    }
    *pgen = g;
    hs->slots = slots;
    hs->size = size;
    hs->mask = size - 1u;
    hs->gen = g;
    hs->count = 0;
}

/* Insert or find a CompactBoard; *existed = 1 if already present. Returns the
 * slot, or -1 if the table is full (treat as new). */
static inline int hashset_insert_compact(BoardHashSet *hs, const CompactBoard *cb,
                                         int *existed) {
    const unsigned int idx = board_hash_key(cb->k) & hs->mask;
    const uint32_t gen = hs->gen;
    HashSlot *const slots = hs->slots;

    *existed = 0;
    for (unsigned int i = 0; i < hs->size; i++) {
        const unsigned int probe = (idx + i) & hs->mask;
        HashSlot *sl = &slots[probe];
        if (sl->gen != gen) {
            sl->gen = gen;
            sl->play_idx = -1;
            sl->key = *cb;
            hs->count++;
            return (int)probe;
        }
        if (key_equal(sl->key.k, cb->k)) {
            *existed = 1;
            return (int)probe;
        }
    }
    return -1;  /* table full */
}

/* ── Internal: recursive play generation ───────────────────────── *
 *
 * The walk is a DFS over move sequences: at each node the dice are
 * tried in remaining_dice order, and for each die the moves in
 * single_moves order (ascending src; a bar entry is the only move while
 * on the bar). Plays are emitted at the leaves, deduplicated by board,
 * in order of FIRST DISCOVERY. That order is part of the contract
 * (callers break exact ties by the first candidate), so the walk below
 * must not change it.
 *
 * Doubles: the orderings of the same four moves reach the same board,
 * so the full walk visits ~10x more leaves than unique plays (fixed
 * pool: 2477 leaves for 241 plays per position over the 6 doubles).
 * Pruning keeps one ordering of each move multiset: the one the full
 * walk visits FIRST (lexicographically smallest src sequence among the
 * legal orderings). A sequence is pruned at move m_j when, for some
 * earlier level L, src(m_j) < src(m_L) and m_j was already legal at
 * level L's state. The mask (below) forbids src(m_j) for the WHOLE
 * subtree under level L, so by construction the pruned m_j is the FIRST
 * departure from its src below L: none of m_L..m_{j-1} departs src(m_j)
 * (src(m_L) is larger; any later one would itself have been pruned).
 * Playing m_j at position L instead is then legal: m_j was legal at L's
 * state, and each of m_L..m_{j-1} stays legal with m_j played before it,
 * since nothing it needs is taken away (m_j departs a src none of them
 * departs; arrivals only add checkers, bringing a checker home only
 * enables bear-off, the farthest checker only gets nearer, opponent
 * points only lose blots; with one die, a src names one move). That
 * sequence reaches the same board and is lexicographically smaller. So
 * no pruned sequence is the first discovery of its board, and the
 * pruned walk visits a subset of the full walk's leaves, in the same
 * order, that contains every board's first discovery: the play list
 * (boards, order, num_moves, the stored moves) is identical to the full
 * walk's (tests/test_movegen_order_stable.py).
 *
 * Non-doubles (d1, d2 in the order passed; the full walk tries d1 at
 * the root first): the sequence d2:y, d1:x is pruned when d1:x was
 * already legal at the root. Then d1:x, d2:y is legal: if x and y
 * leave different points, by the stays-legal reasoning above; if both
 * leave the same point b, then since x is still legal after y and
 * nothing lands on b in between, b held >= 2 checkers at the root, so
 * one is left for y after x. It reaches the same board and comes
 * first. So the d2-first subtree only keeps the x that were not legal
 * at the root (y made them possible), and the same identity argument
 * holds.
 *
 * `forbid` carries the pruned set as a mask of srcs (bit src+1, bar =
 * bit 0; with one die, a src names one move): doubles, every src legal
 * at an ancestor node and smaller than the src the ancestor moved;
 * non-doubles, below the root's d2 moves, every src with a legal d1 move
 * at the root. A node whose legal moves are all forbidden is NOT a
 * leaf (it has legal moves; its plays are generated elsewhere), so
 * max_dice_used and the dedup see exactly the full walk's leaves.
 */

typedef struct {
    Play *plays;           /* output buffer */
    int count;             /* number of plays found */
    int max_plays;         /* buffer capacity */
    int max_dice_used;     /* best dice count seen */
    BoardHashSet *seen;    /* deduplication */
    uint32_t opp_block;    /* immutable opponent blocked-point bitmask */
    int doubles;           /* d1 == d2: selects the pruning rule (above) */
} GenContext;

static void generate_plays(
    const CompactBoard *cb,
    uint32_t my_mask,
    uint32_t opp_blot,
    const int *remaining_dice,
    int num_remaining,
    Move *current_moves,
    int num_current_moves,
    int dice_used,
    GenContext *ctx,
    unsigned int forbid    /* srcs (bit src+1) not to move here; see above */
) {
    /* num_current_moves + num_remaining <= the initial dice count, so
     * neither exceeds MAX_MOVES_PER_PLAY. Assert, never return silently. */
    assert(num_current_moves >= 0);
    assert(num_remaining >= 0);
    assert(num_current_moves <= MAX_MOVES_PER_PLAY);
    assert(num_current_moves + num_remaining <= MAX_MOVES_PER_PLAY);

    int found = 0;
    int seen_die[7] = {0};  /* die values already tried at this level */
    unsigned int first_die_srcs = 0;  /* srcs with a legal remaining_dice[0] move */
    MoveList ml;

    for (int i = 0; i < num_remaining; i++) {
        int die = remaining_dice[i];
        if (seen_die[die]) continue;
        seen_die[die] = 1;

        /* remaining_dice without this die */
        int new_remaining[4];
        int new_num = 0;
        for (int j = 0; j < num_remaining; j++) {
            if (j != i) new_remaining[new_num++] = remaining_dice[j];
        }

        single_moves_compact(cb, my_mask, ctx->opp_block, die, &ml);
        if (ml.count > 0) found = 1;   /* legal moves: never a leaf */

        unsigned int listed = 0;   /* srcs listed before move m (ascending) */
        for (int m = 0; m < ml.count; m++) {
            unsigned int bit = 1u << (ml.moves[m].src + 1);
            unsigned int below = listed;
            listed |= bit;
            if (forbid & bit) continue;   /* a smaller sequence plays it earlier */
            /* doubles: srcs legal here below this one; non-doubles: the
             * second die's subtree forbids the first die's root moves */
            unsigned int child_forbid = ctx->doubles ? (forbid | below)
                                      : (i == 0 ? 0u : first_die_srcs);

            CompactBoard new_cb;
            uint32_t new_my, new_blot;
            apply_move_compact(cb, my_mask, opp_blot, &ml.moves[m],
                               &new_cb, &new_my, &new_blot);

            assert(num_current_moves < MAX_MOVES_PER_PLAY);
            current_moves[num_current_moves] = ml.moves[m];

            generate_plays(
                &new_cb, new_my, new_blot, new_remaining, new_num,
                current_moves, num_current_moves + 1,
                dice_used + 1, ctx, child_forbid
            );
        }
        if (i == 0) first_die_srcs = listed;
    }

    if (!found) {
        /* Leaf: no die can be played from here */
        if (dice_used > ctx->max_dice_used) {
            ctx->max_dice_used = dice_used;
        }

        /* Dedup by resulting board. On a duplicate keep the play using
         * MORE dice. See backgammon_engine._generate_plays (false forced
         * pass). */
        int existed = 0;
        int slot = hashset_insert_compact(ctx->seen, cb, &existed);
        if (!existed) {
            if (ctx->count < ctx->max_plays) {
                Play *p = &ctx->plays[ctx->count];
                p->num_moves = num_current_moves;
                for (int i = 0; i < num_current_moves; i++) {
                    p->moves[i] = current_moves[i];
                }
                if (slot >= 0) {
                    ctx->seen->slots[slot].play_idx = ctx->count;
                }
                if (slot >= 0 && ctx->count < MAX_PLAYS) {
                    movegen_leaf_slot[ctx->count] = (uint16_t)slot;
                } else {
                    /* Fallback for callers with max_plays > MAX_PLAYS or full table */
                    compact_to_board_flipped(cb, &p->resulting_state);
                }
                ctx->count++;
            }
        } else if (slot >= 0) {
            int pi = ctx->seen->slots[slot].play_idx;
            /* pi is -1 if max_plays was hit: state seen, play not stored */
            if (pi >= 0 && pi < ctx->count
                && num_current_moves > ctx->plays[pi].num_moves) {
                Play *p = &ctx->plays[pi];
                p->num_moves = num_current_moves;
                for (int i = 0; i < num_current_moves; i++) {
                    p->moves[i] = current_moves[i];
                }
                /* resulting_state is the same board */
            }
        }
    }
}

/* ── Internal: does a single-move play use this die value? ─────── */

static int play_uses_die(const Play *play, const BoardState *original, int die) {
    int src, dst, player, direction, d;
    if (play->num_moves != 1) return 0;

    src = play->moves[0].src;
    dst = play->moves[0].dst;
    player = original->turn;
    direction = (player == WHITE) ? -1 : 1;

    if (src == BAR_SENTINEL) {
        int expected = (player == WHITE) ? (24 - die) : (die - 1);
        return dst == expected;
    }
    if (dst == OFF_SENTINEL) {
        d = (player == WHITE) ? (src + 1) : (24 - src);
        if (die == d) return 1;  /* exact bear-off */
        if (die > d) {
            /* Over-bear: only from the farthest occupied point */
            int i, farthest = -1;
            if (player == WHITE) {
                for (i = 5; i >= 0; i--)
                    if (original->points[i] > 0) { farthest = i; break; }
            } else {
                for (i = 18; i < 24; i++)
                    if (original->points[i] < 0) { farthest = i; break; }
            }
            return src == farthest;
        }
        return 0;
    }
    return dst == src + direction * die;
}

/* ── Public: get_legal_plays ───────────────────────────────────── *
 *
 * Turn convention: every resulting_state has its turn switched, so
 * plays[i].resulting_state.turn is the OPPONENT of state.turn (the
 * next player to act).
 */

int get_legal_plays(const BoardState *state, int d1, int d2,
                    Play *plays, int max_plays) {
    int remaining_dice[4];
    int num_remaining;
    Move current_moves[MAX_MOVES_PER_PLAY];
    GenContext ctx;
    BoardHashSet hs;
    CompactBoard root_cb;
    uint32_t my_mask, opp_block, opp_blot;
    int i, j, out_count;

    if (d1 == d2) {
        remaining_dice[0] = remaining_dice[1] = remaining_dice[2] = remaining_dice[3] = d1;
        num_remaining = 4;
    } else {
        remaining_dice[0] = d1;
        remaining_dice[1] = d2;
        num_remaining = 2;
    }

    compact_from_board(state, &root_cb, &my_mask, &opp_block, &opp_blot);

    /* Use the 512-slot L1-resident table (20 KB) for legal non-doubles
     * (at most 15*15+15 = 240 unique leaves); use the 4096-slot table for
     * doubles or synthetic boards with >15 occupied points. */
    const int use_small = (d1 != d2) && (__builtin_popcount(my_mask) <= 15);
    if (use_small) {
        hashset_init(&hs, movegen_slots_nd, HASH_SIZE_ND, &movegen_gen_nd);
    } else {
        hashset_init(&hs, movegen_slots_dbl, HASH_SIZE_DBL, &movegen_gen_dbl);
    }

    /* Collect every maximal play */
    ctx.plays = plays;
    ctx.count = 0;
    ctx.max_plays = max_plays;
    ctx.max_dice_used = 0;
    ctx.seen = &hs;
    ctx.opp_block = opp_block;
    ctx.doubles = (d1 == d2);

    generate_plays(&root_cb, my_mask, opp_blot, remaining_dice, num_remaining,
                   current_moves, 0, 0, &ctx, 0u);
    assert(hs.count < (int)hs.size);

    if (ctx.max_dice_used == 0) {
        return 0;
    }

    /* Keep only plays using the max number of dice (already deduped) */
    out_count = 0;
    for (i = 0; i < ctx.count; i++) {
        if (plays[i].num_moves == ctx.max_dice_used) {
            if (out_count != i) {
                plays[out_count].num_moves = plays[i].num_moves;
                for (int m = 0; m < plays[i].num_moves; m++) {
                    plays[out_count].moves[m] = plays[i].moves[m];
                }
                if (i < MAX_PLAYS && out_count < MAX_PLAYS) {
                    movegen_leaf_slot[out_count] = movegen_leaf_slot[i];
                } else {
                    plays[out_count].resulting_state = plays[i].resulting_state;
                }
            }
            out_count++;
        }
    }

    /* Non-doubles with only one die playable: must use the larger */
    if (d1 != d2 && ctx.max_dice_used == 1) {
        int big = (d1 > d2) ? d1 : d2;
        int big_count = 0;

        for (i = 0; i < out_count; i++) {
            if (play_uses_die(&plays[i], state, big)) {
                big_count++;
            }
        }

        if (big_count > 0) {
            j = 0;
            for (i = 0; i < out_count; i++) {
                if (play_uses_die(&plays[i], state, big)) {
                    if (j != i) {
                        plays[j].num_moves = plays[i].num_moves;
                        plays[j].moves[0] = plays[i].moves[0];
                        if (i < MAX_PLAYS && j < MAX_PLAYS) {
                            movegen_leaf_slot[j] = movegen_leaf_slot[i];
                        } else {
                            plays[j].resulting_state = plays[i].resulting_state;
                        }
                    }
                    j++;
                }
            }
            out_count = j;
        }
    }

    /* Unpack CompactBoard -> BoardState (turn already switched) ONLY for kept leaves */
    const int unpack_n = out_count < MAX_PLAYS ? out_count : MAX_PLAYS;
    for (i = 0; i < unpack_n; i++) {
        compact_to_board_flipped(&hs.slots[movegen_leaf_slot[i]].key,
                                 &plays[i].resulting_state);
    }

    return out_count;
}

/* ── Combined get-plays + encode ───────────────────────────────── */

int get_legal_plays_encoded(const BoardState *state, int d1, int d2,
                            Play *plays, int max_plays,
                            float *encoded_features) {
    int count = get_legal_plays(state, d1, d2, plays, max_plays);

    /* resulting_state.turn is already switched: encode directly */
    for (int i = 0; i < count; i++) {
        encode_state(&plays[i].resulting_state,
                     encoded_features + i * NUM_FEATURES);
    }

    return count;
}

void get_play_resulting_state(const Play *plays, int index,
                              BoardState *out_state) {
    memcpy(out_state, &plays[index].resulting_state, sizeof(BoardState));
}

/* ── Game result (1/2/3) of a terminal state, winner's view ─────────
 * Mirrors BoardState.game_result in backgammon_engine.py. */
static int game_result_c(const BoardState *s) {
    int w = (s->off[WHITE] == NUM_CHECKERS) ? WHITE
          : (s->off[BLACK] == NUM_CHECKERS) ? BLACK : -1;
    if (w < 0) return 0;
    int loser = 1 - w;
    if (s->off[loser] > 0) return 1;               /* normal */
    int loser_in_opp_home = 0;
    if (loser == WHITE) {
        for (int i = 18; i < 24; i++)
            if (s->points[i] > 0) { loser_in_opp_home = 1; break; }
    } else {
        for (int i = 0; i < 6; i++)
            if (s->points[i] < 0) { loser_in_opp_home = 1; break; }
    }
    if (s->bar[loser] > 0 || loser_in_opp_home) return 3;  /* backgammon */
    return 2;                                              /* gammon */
}

/*
 * 1-ply inner expansion of a candidate resulting state (opponent on
 * roll). For each of the 21 opponent dice (d1=1..6, d2=d1..6, the order
 * of _DICE_OUTCOMES in td_agent.py) generate the opponent's replies and
 * write:
 *   - out_feats:        196-float encoding of every NON-TERMINAL reply
 *                       (a forced pass = the back-to-us state), packed
 *                       row-major in reply order.
 *   - out_dice_counts:  [21] replies per dice (>=1: a forced pass is 1).
 *   - out_reply_gr:     per reply, 0 if non-terminal, else the winner's
 *                       game_result 1/2/3; a terminal reply has NO row.
 *
 * Replies are dice-major, then play order. Non-terminal replies take
 * rows of out_feats in sequence: the k-th non-terminal reply is row k.
 *
 * Returns the total reply count, or -1 on buffer overflow.
 */
int get_legal_plays_encoded_21(const BoardState *next_state,
                               float *out_feats,
                               int *out_dice_counts,
                               int *out_reply_gr,
                               int max_rows,
                               int max_replies) {
    static Play splays[MAX_PLAYS];
    int row = 0, rep = 0, di = 0;
    for (int d1 = 1; d1 <= 6; d1++) {
        for (int d2 = d1; d2 <= 6; d2++) {
            int cnt = get_legal_plays(next_state, d1, d2, splays, MAX_PLAYS);
            if (cnt == 0) {
                /* Forced pass: play returns to us */
                if (row >= max_rows || rep >= max_replies) return -1;
                BoardState back = *next_state;
                board_switch_turn(&back);
                encode_state(&back, out_feats + (size_t)row * NUM_FEATURES_196);
                out_reply_gr[rep] = 0;
                row++; rep++;
                out_dice_counts[di] = 1;
            } else {
                for (int i = 0; i < cnt; i++) {
                    if (rep >= max_replies) return -1;
                    const BoardState *rs = &splays[i].resulting_state;
                    if (board_is_game_over(rs)) {
                        out_reply_gr[rep] = game_result_c(rs);
                    } else {
                        if (row >= max_rows) return -1;
                        encode_state(rs,
                            out_feats + (size_t)row * NUM_FEATURES_196);
                        out_reply_gr[rep] = 0;
                        row++;
                    }
                    rep++;
                }
                out_dice_counts[di] = cnt;
            }
            di++;
        }
    }
    return rep;
}


/* Rules from GNU Backgammon 1.08 SanityCheck (eval.c); independent
   reimplementation. Same code as nn_eval.c prob5_sanity_zero; parity:
   tests/test_prob5_sanity.py TestCCopiesParity. */
int prob5_impossible_mask(const float *x, int n, unsigned char *mask) {
    int any = 0;
    for (int r = 0; r < n; r++, x += NUM_FEATURES, mask += 4) {
        /* s = 0: my side (gnubg side 1), 1: the opponent (gnubg side 0) */
        int ac[2], back[2], cross[2], gcross[2];
        for (int s = 0; s < 2; s++) {
            const float *b = x + 98 * s;
            ac[s] = cross[s] = back[s] = 0;
            gcross[s] = 1;
            for (int k = 0; k < 24; k++) {
                const float *f = b + 4 * k;
                if (f[0] == 0.0f) continue;
                int c = (int)(f[0] + f[1] + f[2] + 2.0f * f[3] + 0.5f);
                int i = s ? 23 - k : k;          /* gnubg point index */
                if (i > back[s]) back[s] = i;
                ac[s] += c;
                cross[s] += (1 + i / 6) * c;
                gcross[s] += (i / 6) * c;
            }
            int bar = (int)(2.0f * b[96] + 0.5f);
            if (bar) {
                back[s] = 24; ac[s] += bar; cross[s] += 5 * bar; gcross[s] += 4 * bar;
            }
        }
        int race = back[0] + back[1] < 24;
        mask[0] = ac[1] < 15 || (race && cross[0] > 8 * gcross[1]);
        mask[1] = ac[1] < 15 || (race && back[1] < 18);
        mask[2] = ac[0] < 15 || (race && cross[1] > 8 * gcross[0] - 4);
        mask[3] = ac[0] < 15 || (race && back[0] < 18);
        any += mask[0] | mask[1] | mask[2] | mask[3];
    }
    return any;
}
