/*
 * puretd_collect.c -- batch-training self-play collector (bgc_collect).
 *
 * Port of trainer.collect_episode (cubeless) and
 * trainer._collect_episode_cubeful_money with a TDAgent at
 * boltzmann_temp 0 (argmin play), oneply_acting off, and the
 * perspective196 / cubeful_perspective196 encoders, and of
 * train_prob5._collect_one_episode (prob5 nets, perspective196): per
 * sample the row the Python collector stacks and the target it appends,
 * in its order, episode after episode on one random.Random(seed) stream
 * (the _collect_worker loops). The Python functions are the reference.
 *
 * Every value comes from the core (puretd.c): bgc_best_move (0-ply play,
 * its out_value = the Python bootstrap), bgc_value, value1 (1-ply
 * targets), bgc_offer_double / bgc_respond_to_double (cube phase);
 * prob5: bgc_i_best_move_prob5 / bgc_value_prob5 (0-ply) and vec1_prob5
 * through bgc_i_value1_play (1-ply). No heap allocation here: rows go
 * straight into the caller's buffers, the engine's own scratch does the
 * rest (it grows to its high-water mark in the first episodes, then is
 * reused).
 *
 * The game mode is the kind's: PROB = DMPMode, EQUITY =
 * CubelessMoneyMode, CUBEFUL = CubefulMoneyMode, PROB5 = train_prob5
 * (cubeless money, 5-vector targets). DMPMode with an equity net
 * (terminal target 1, not 1/2/3) has no kind here. Rows are written
 * with the engine's encoder (bgc_i_encoder: its base encoder, then its
 * cube block). Only encoders whose base encoder's table entry says
 * collect (puretd.c BGC_BASES: perspective196, and so
 * cubeful_perspective196) are collected; another one returns
 * BGC_COLLECT_UNSUPPORTED, and the trainers route it to the Python
 * collector (trainer.C_COLLECT_ENCODERS, the same list).
 */

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#include "puretd.h"
#include "puretd_internal.h"

#include <math.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Episode outcomes. */
#define EP_KEPT 0
#define EP_DISCARDED 1          /* max_plies exceeded */
#define EP_ERROR (-1)
#define EP_FULL (-2)            /* caller's buffer exhausted */

/* The caller's buffers and the next free row. A row's target is
   tgt[n * out_dim ..]: out_dim 1, or 5 for PROB5. */
typedef struct {
    float *enc, *tgt;
    long cap, n;
    int in_size, out_dim;
    const bgc_encoder *en;  /* the engine's encoder: the row layout */
} sink;

/* Appends the sample row of s (base encoding; cubeful: the cube columns
   persp / is_cube_action) and returns its index, -1 when full. */
static long put_row(sink *k, const BoardState *s, int persp, int ica) {
    if (k->n >= k->cap) return -1;
    PROF_T0(t0);
    float *row = k->enc + (size_t)k->n * k->in_size;
    k->en->base->encode(s, row);
    if (k->en->cube->ncube) cube_cols(row + k->en->base->n, persp, ica);
    for (int j = 0; j < k->out_dim; j++) k->tgt[(size_t)k->n * k->out_dim + j] = NAN;
    PROF_ADD(t0, BGC_PT_ENCODE, 1);
    return k->n++;
}

/* Appends a sample row reusing an already-encoded base feature vector
   (e.g., from bgc_offer_double's row 0) and patching only the cube columns. */
static long put_row_base(sink *k, const float *base, int persp, int ica) {
    if (k->n >= k->cap) return -1;
    PROF_T0(t0);
    float *row = k->enc + (size_t)k->n * k->in_size;
    memcpy(row, base, (size_t)k->en->base->n * sizeof(float));
    if (k->en->cube->ncube) cube_cols(row + k->en->base->n, persp, ica);
    for (int j = 0; j < k->out_dim; j++) k->tgt[(size_t)k->n * k->out_dim + j] = NAN;
    PROF_ADD(t0, BGC_PT_ENCODE, 1);
    return k->n++;
}

static void roll(bgc_rng *rng, int *d1, int *d2) {
    *d1 = bgc_rng_randint(rng, 1, 6);              /* dice = (rng.randint(1, 6), */
    *d2 = bgc_rng_randint(rng, 1, 6);              /*         rng.randint(1, 6)) */
}

/* collect_episode, cubeless branch. dmp (PROB) or cubeless money (EQUITY):
   the mode is the kind's. */
static int episode_cubeless(bgc_engine *e, const bgc_collect_opts *o, bgc_rng *rng, sink *k) {
    int prob = bgc_kind(e) == BGC_KIND_PROB;
    BoardState s, next;
    int d1, d2, n_dice = 0, plies = 0;
    bgc_i_opening_roll(rng, &s, &d1, &d2, &n_dice);
    while (!board_is_game_over(&s)) {
        if (o->max_plies > 0 && plies >= o->max_plies) return EP_DISCARDED;
        plies++;
        long r = put_row(k, &s, 0, 0);
        if (r < 0) return EP_FULL;
        if (o->oneply) {
            /* value_oneply_checker(state): the 21-roll average, terminal
               replies folded in. Play at 0-ply: bgc_best_move's choice, from
               the same expansion (its 0-ply score, out_value, not read). */
            double v1;
            int idx = bgc_i_value1_play(e, &s, NULL, d1, d2, &v1, NULL, &next, NULL);
            if (idx == -2) return EP_ERROR;
            k->tgt[r] = (float)v1;
            if (idx >= 0) s = next;
            else board_switch_turn(&s);
            /* No break on a game-ending play: Python draws the next dice
               first, then leaves the loop on is_episode_over. */
        } else {
            float val;
            int idx;
            {
                PROF_ENTER(BGC_PC_SEL);
                idx = bgc_best_move(e, &s, d1, d2, NULL, 0, &next, NULL, &val);
                PROF_LEAVE(1);
            }
            if (idx == -2) return EP_ERROR;
            if (idx >= 0) {
                if (board_is_game_over(&next)) {
                    /* terminal_target(make_terminal_outcome): dmp 1.0,
                       cubeless money game_result. Episode ends, no dice. */
                    k->tgt[r] = prob ? 1.0f : (float)bgc_i_game_result(&next);
                    return EP_KEPT;
                }
                k->tgt[r] = val;   /* bootstrap = _flip_value(V_opp(chosen)) */
                s = next;
            } else {
                /* Forced pass: bootstrap_target(switch_turn(state)). */
                board_switch_turn(&s);
                double v;
                {
                    PROF_ENTER(BGC_PC_VAL);
                    v = (double)bgc_value(e, &s, NULL, 0);
                    PROF_LEAVE(1);
                }
                k->tgt[r] = (float)(prob ? 1.0 - v : -v);
            }
        }
        roll(rng, &d1, &d2);
    }
    return EP_KEPT;
}

/* Opponent's 5-vector -> the mover's target (train_prob5._flip_vec). */
static void flip5(const float *v, float *t) {
    t[0] = 1.0f - v[0];
    t[1] = v[3];
    t[2] = v[4];
    t[3] = v[1];
    t[4] = v[2];
}

/* train_prob5._collect_one_episode: one sample per turn (forced passes
   included), target = the mover's 5-vector. train_prob5 has no episode
   bound; max_plies (<= 0 there) discards as in the other kinds. */
static int episode_prob5(bgc_engine *e, const bgc_collect_opts *o, bgc_rng *rng, sink *k) {
    BoardState s, next;
    int d1, d2, n_dice = 0, plies = 0;
    bgc_i_opening_roll(rng, &s, &d1, &d2, &n_dice);
    while (!board_is_game_over(&s)) {
        if (o->max_plies > 0 && plies >= o->max_plies) return EP_DISCARDED;
        plies++;
        long r = put_row(k, &s, 0, 0);
        if (r < 0) return EP_FULL;
        float *t = k->tgt + (size_t)r * 5;
        if (o->oneply) {
            /* _oneply_target_vec (expand_21 path): the 21-roll average of
               the per-roll best reply's flipped vector, terminals folded
               (vec1_prob5). Play at 0-ply by the opponent-view equity,
               from the same expansion. */
            double v1;
            int idx = bgc_i_value1_play(e, &s, NULL, d1, d2, &v1, t, &next, NULL);
            if (idx == -2) return EP_ERROR;
            if (idx >= 0) s = next;
            else board_switch_turn(&s);
            /* No break on a game-ending play: dice first, then the loop
               ends on is_game_over (as the cubeless 1-ply path). */
        } else {
            /* argmin of the opponent-view clamped equity, a game-ending
               successor masked to -game_result (ProbAgent._choose_0ply). */
            float p[5];
            int idx;
            {
                PROF_ENTER(BGC_PC_SEL);
                idx = bgc_i_best_move_prob5(e, &s, d1, d2, &next, p);
                PROF_LEAVE(1);
            }
            if (idx == -2) return EP_ERROR;
            if (idx >= 0) {
                if (board_is_game_over(&next)) {
                    /* _terminal_target: [1, gammon, backgammon, 0, 0].
                       Episode ends, no dice. */
                    const int gr = bgc_i_game_result(&next);
                    t[0] = 1.0f;
                    t[1] = gr >= 2 ? 1.0f : 0.0f;
                    t[2] = gr >= 3 ? 1.0f : 0.0f;
                    t[3] = t[4] = 0.0f;
                    return EP_KEPT;
                }
                flip5(p, t);           /* _flip_vec(opp_probs[best]) */
                s = next;
            } else {
                /* Forced pass: _flip_vec of the opponent's view. */
                board_switch_turn(&s);
                int rc;
                {
                    PROF_ENTER(BGC_PC_VAL);
                    rc = bgc_value_prob5(e, &s, p, NULL);
                    PROF_LEAVE(1);
                }
                if (rc < 0) return EP_ERROR;
                flip5(p, t);
            }
        }
        roll(rng, &d1, &d2);
    }
    return EP_KEPT;
}

/* _collect_episode_cubeful_money. Targets are per-unit equity. */
static int episode_cubeful(bgc_engine *e, const bgc_collect_opts *o, bgc_rng *rng, sink *k) {
    BoardState s, next;
    int d1, d2, n_dice = 0, plies = 0, opening = 1;
    bgc_cube cube = {0, 1, o->jacoby ? 1 : 0};     /* mode.initial_match_state() */
    bgc_i_opening_roll(rng, &s, &d1, &d2, &n_dice);
    while (!board_is_game_over(&s)) {
        if (o->max_plies > 0 && plies >= o->max_plies) return EP_DISCARDED;
        plies++;
        int player = s.turn;

        /* Cube phase (_resolve_cube_decision), never on the opening roll.
           0-ply at both target plies: the 1-ply collector's
           _cube_phase_oneply_gen evaluates the same two rows as
           offer_double at 0-ply (encode(state, pre_persp, ica 0) and
           encode(state, THEIRS, ica 0) in one forward, v_no_double =
           V[0], v_double_take = 2 * V[1], the same _money_cube_decision,
           take iff v_double_take <= 1), so one bgc_offer_double(plies 0)
           serves both. */
        const float *base_row = NULL;
        if (!opening && can_offer(cube.owner, player) && o->oneply && o->cube_plies > 0) {
            /* Fused 1-ply cube + 1-ply checker target + 0-ply checker play
               from a single 21-dice expansion and cubeful2 Layer-0 share. */
            int pre = cube_persp(cube.owner, player);
            long r_cube = put_row(k, &s, pre, 1);
            if (r_cube < 0) return EP_FULL;
            bgc_cube_eval ce;
            int dbl = 0;
            double v1_chk = 0.0;
            int idx = bgc_i_cube1_and_play(e, &s, &cube, d1, d2, &ce, &dbl,
                                           &v1_chk, &next);
            if (idx == -2) return EP_ERROR;
            int take = dbl ? ce.take : 0;
            k->tgt[r_cube] = !dbl ? ce.v_no_double : take ? ce.v_double_take : 1.0f;
            if (dbl && !take) return EP_KEPT;
            if (dbl) cube.owner = (1 - player) + 1;

            long r_chk = put_row_base(k, k->enc + (size_t)r_cube * k->in_size,
                                      cube_persp(cube.owner, player), 0);
            if (r_chk < 0) return EP_FULL;
            k->tgt[r_chk] = (float)v1_chk;
            if (idx >= 0) {
                if (board_is_game_over(&next)) return EP_KEPT;
                s = next;
            } else {
                board_switch_turn(&s);
            }
            roll(rng, &d1, &d2);
            opening = 0;
            continue;
        }
        if (!opening && can_offer(cube.owner, player)) {
            int pre = cube_persp(cube.owner, player);
            bgc_cube_eval ce;
            int dbl;
            {
                PROF_ENTER(BGC_PC_CUBE);
                dbl = bgc_offer_double(e, &s, &cube, 0, &ce);
                PROF_LEAVE(1);
            }
            if (dbl < 0) return EP_ERROR;
            int take = 0;
            if (dbl) {
                take = bgc_respond_to_double(e, &s, &cube, 0, &ce);   /* v_dt <= 1 */
                if (take < 0) return EP_ERROR;
            }
            /* bgc_offer_double(plies=0) already base-encoded `s` into batch
               row 0; reuse those base features for both the cube and checker
               sample rows instead of re-encoding `s` three more times. */
            bgc_batch bt;
            bgc_i_batch(e, &bt);
            base_row = bt.x;
            {
                long r = put_row_base(k, base_row, pre, 1);
                if (r < 0) return EP_FULL;
                /* no double: v_no_double; double/take: v_double_take;
                   double/pass: +1 */
                k->tgt[r] = !dbl ? ce.v_no_double : take ? ce.v_double_take : 1.0f;
            }
            if (dbl && !take) return EP_KEPT;                /* dropped: episode ends */
            if (dbl) {                                       /* after_take(player) */
                cube.owner = (1 - player) + 1;
                /* value stays 1: features and targets are per unit of
                 * cube, and doubling it would overflow after many
                 * redoubles. Ownership still records the turned cube
                 * (Jacoby reads it). No doubling cap is imposed. */
            }
        }

        /* Checker phase: encode(state, post_persp, ica 0). */
        long r = base_row
            ? put_row_base(k, base_row, cube_persp(cube.owner, player), 0)
            : put_row(k, &s, cube_persp(cube.owner, player), 0);
        if (r < 0) return EP_FULL;
        if (o->oneply) {
            /* value_oneply_checker_cubeful(state, match_state); 0-ply play. */
            double v1;
            int idx = bgc_i_value1_play(e, &s, &cube, d1, d2, &v1, NULL, &next, NULL);
            if (idx == -2) return EP_ERROR;
            k->tgt[r] = (float)v1;
            if (idx >= 0) {
                if (board_is_game_over(&next)) return EP_KEPT;   /* break, no dice */
                s = next;
            } else {
                board_switch_turn(&s);
            }
        } else {
            /* choose_checker_action_cubeful: -V_opp(chosen) with the
               opponent's cube perspective and is_cube_action =
               can_offer(opponent), terminal-masked (select0). */
            float val;
            int idx;
            {
                PROF_ENTER(BGC_PC_SEL);
                idx = bgc_best_move(e, &s, d1, d2, &cube, 0, &next, NULL, &val);
                PROF_LEAVE(1);
            }
            if (idx == -2) return EP_ERROR;
            if (idx >= 0) {
                if (board_is_game_over(&next)) {
                    /* CubefulMoneyMode.make_terminal_outcome: game_result,
                       1 under Jacoby with a centered cube. */
                    k->tgt[r] = (float)(gammons_count(&cube) ? bgc_i_game_result(&next) : 1);
                    return EP_KEPT;
                }
                k->tgt[r] = val;
                s = next;
            } else {
                /* Forced pass: -V(opp view, opp_persp, can_offer(opp)). */
                board_switch_turn(&s);
                PROF_ENTER(BGC_PC_VAL);
                k->tgt[r] = -bgc_value(e, &s, &cube, can_offer(cube.owner, s.turn));
                PROF_LEAVE(1);
            }
        }
        roll(rng, &d1, &d2);
        opening = 0;
    }
    return EP_KEPT;
}

long bgc_collect(bgc_engine *e, const bgc_collect_opts *o, unsigned long long seed,
                 int n_episodes, float *enc, float *tgt, long cap, int *n_discarded) {
    if (n_discarded) *n_discarded = 0;
    if (!e || !o || n_episodes < 0 || cap < 0 || (cap > 0 && (!enc || !tgt))) return -1;
    int kind = bgc_kind(e);
    if (kind != BGC_KIND_PROB && kind != BGC_KIND_EQUITY && kind != BGC_KIND_CUBEFUL
        && kind != BGC_KIND_PROB5)
        return -1;
    if (kind == BGC_KIND_CUBEFUL && bgc_i_cubeful_bearoff(e)) return -1;  /* TDAgent's samples only */
    const bgc_encoder *en = bgc_i_encoder(e);
    if (!en->collect) {
        fprintf(stderr, "bgc_collect: encoder %s: no C collector (encoder table: "
                "collect 0); collect it in Python\n", en->name);
        return BGC_COLLECT_UNSUPPORTED;
    }
    PROF_ENTER(BGC_PC_COLLECT);
    bgc_reuse_state saved_reuse = bgc_i_collect_reuse_enter(e, o->nonexact_reuse);
    bgc_rng rng;
    bgc_rng_seed(&rng, seed);                         /* random.Random(seed) */
    sink k = {enc, tgt, cap, 0, bgc_input_size(e), kind == BGC_KIND_PROB5 ? 5 : 1, en};
    int nd = 0;
    for (int ep = 0; ep < n_episodes; ep++) {
        long r0 = k.n;
        int rc = kind == BGC_KIND_CUBEFUL ? episode_cubeful(e, o, &rng, &k)
               : kind == BGC_KIND_PROB5   ? episode_prob5(e, o, &rng, &k)
                                          : episode_cubeless(e, o, &rng, &k);
        if (rc < 0) {
            bgc_i_collect_reuse_leave(e, saved_reuse);
            PROF_LEAVE(0);
            return rc;
        }
        if (rc == EP_DISCARDED) {                     /* the whole episode goes */
            k.n = r0;
            nd++;
        }
    }
    bgc_i_collect_reuse_leave(e, saved_reuse);
    if (n_discarded) *n_discarded = nd;
    PROF_LEAVE(k.n);
    return k.n;
}

/* ── Cross-game lockstep batched 0-ply collector ─────────────────── */

#define BGC_BATCH_MAX_SLOTS 256

/* Compact move representation stored per candidate instead of a 116-byte
 * BoardState (10 bytes -> >11x smaller, stays L1-resident across K games).
 * Applied only to the single chosen candidate per game. */
typedef struct {
    int8_t  src[MAX_MOVES_PER_PLAY];
    int8_t  dst[MAX_MOVES_PER_PLAY];
    uint8_t num_moves;
    uint8_t pad;
} compact_play;

static inline void pack_play(const Play *p, compact_play *cp) {
    cp->num_moves = (uint8_t)p->num_moves;
    cp->pad = 0;
    for (int m = 0; m < p->num_moves; m++) {
        cp->src[m] = (int8_t)p->moves[m].src;
        cp->dst[m] = (int8_t)p->moves[m].dst;
    }
}

static inline void apply_compact_play(BoardState *s, const compact_play *cp) {
    const int player = s->turn;
    const int sign = (player == WHITE) ? 1 : -1;
    for (int m = 0; m < (int)cp->num_moves; m++) {
        const int src = (int)cp->src[m];
        const int dst = (int)cp->dst[m];
        if (src == BAR_SENTINEL) {
            s->bar[player]--;
        } else {
            s->points[src] -= sign;
        }
        if (dst == OFF_SENTINEL) {
            s->off[player]++;
        } else {
            const int tv = s->points[dst];
            const int opp_count = (player == WHITE) ? (-tv) : tv;
            if (opp_count == 1) {
                s->points[dst] += sign;
                s->bar[1 - player]++;
            }
            s->points[dst] += sign;
        }
    }
    s->turn = 1 - player;
}

typedef struct {
    float *enc;
    float *tgt;
    long n;
    long cap;
    int status; /* 0=unused, 1=kept, 2=discarded */
} ep_buf;

typedef struct {
    int active;
    int ep_idx;
    bgc_rng rng;
    BoardState s;
    bgc_cube cube;
    int d1, d2;
    int plies;
    int opening;
    int cube_row;        /* Phase A row in e->x (-1 if no cube phase) */
    int pre_persp;       /* Phase A pre-decision cube perspective */
    long checker_sample; /* index in buf where Phase B writes target */
    int n_cands;         /* Phase B legal play count (0 = forced pass) */
    int cand_off;        /* offset in cand_plays/cand_row/cand_gr (or row index for pass) */
    ep_buf *buf;
} game_slot;

struct bgc_bcollect {
    int in_size;
    int out_dim;
    game_slot *slots;
    int cap_slots;
    ep_buf **ring;
    int ring_cap;
    ep_buf **pool;
    int pool_n;
    int pool_cap;
    ep_buf **free_list;
    int free_n;
    int free_cap;
    compact_play *cand_plays;
    int *cand_row;
    uint8_t *cand_gr;
    int cand_cap;
};

void bgc_i_bcollect_free(struct bgc_bcollect *bc) {
    if (!bc) return;
    for (int i = 0; i < bc->pool_n; i++) {
        if (bc->pool[i]) {
            free(bc->pool[i]->enc);
            free(bc->pool[i]->tgt);
            free(bc->pool[i]);
        }
    }
    free(bc->pool);
    free(bc->free_list);
    free(bc->ring);
    free(bc->slots);
    free(bc->cand_plays);
    free(bc->cand_row);
    free(bc->cand_gr);
    free(bc);
}

static int bc_ensure_setup(struct bgc_bcollect *bc, int K, int W) {
    if (K > bc->cap_slots) {
        game_slot *s = realloc(bc->slots, (size_t)K * sizeof(game_slot));
        if (!s) return -1;
        bc->slots = s;
        bc->cap_slots = K;
    }
    if (W > bc->ring_cap) {
        ep_buf **r = realloc(bc->ring, (size_t)W * sizeof(ep_buf *));
        if (!r) return -1;
        bc->ring = r;
        bc->ring_cap = W;
    }
    return 0;
}

static int bc_ensure_cands(struct bgc_bcollect *bc, int need) {
    if (need <= bc->cand_cap) return 0;
    int cap = bc->cand_cap ? bc->cand_cap : 4096;
    while (cap < need) cap *= 2;
    compact_play *cp = realloc(bc->cand_plays, (size_t)cap * sizeof(compact_play));
    if (!cp) return -1;
    bc->cand_plays = cp;
    int *row = realloc(bc->cand_row, (size_t)cap * sizeof(int));
    if (!row) return -1;
    bc->cand_row = row;
    uint8_t *gr = realloc(bc->cand_gr, (size_t)cap * sizeof(uint8_t));
    if (!gr) return -1;
    bc->cand_gr = gr;
    bc->cand_cap = cap;
    return 0;
}

static ep_buf *bc_acquire_buf(struct bgc_bcollect *bc) {
    if (bc->free_n > 0) {
        ep_buf *b = bc->free_list[--bc->free_n];
        b->n = 0;
        b->status = 0;
        return b;
    }
    ep_buf *b = calloc(1, sizeof(*b));
    if (!b) return NULL;
    const long init_cap = 256;
    b->enc = malloc((size_t)init_cap * (size_t)bc->in_size * sizeof(float));
    b->tgt = malloc((size_t)init_cap * (size_t)bc->out_dim * sizeof(float));
    if (!b->enc || !b->tgt) {
        free(b->enc);
        free(b->tgt);
        free(b);
        return NULL;
    }
    b->cap = init_cap;
    if (bc->pool_n >= bc->pool_cap) {
        int ncap = bc->pool_cap ? bc->pool_cap * 2 : 64;
        ep_buf **np = realloc(bc->pool, (size_t)ncap * sizeof(ep_buf *));
        if (!np) {
            free(b->enc);
            free(b->tgt);
            free(b);
            return NULL;
        }
        bc->pool = np;
        bc->pool_cap = ncap;
    }
    if (bc->pool_n + 1 > bc->free_cap) {
        int ncap = bc->free_cap ? bc->free_cap * 2 : 64;
        ep_buf **nf = realloc(bc->free_list, (size_t)ncap * sizeof(ep_buf *));
        if (!nf) {
            free(b->enc);
            free(b->tgt);
            free(b);
            return NULL;
        }
        bc->free_list = nf;
        bc->free_cap = ncap;
    }
    bc->pool[bc->pool_n++] = b;
    return b;
}

static void bc_release_buf(struct bgc_bcollect *bc, ep_buf *b) {
    if (!b) return;
    b->n = 0;
    b->status = 0;
    bc->free_list[bc->free_n++] = b;
}

static int ep_buf_grow(ep_buf *b, int in_size, int out_dim) {
    long ncap = b->cap ? b->cap * 2 : 256;
    float *ne = realloc(b->enc, (size_t)ncap * (size_t)in_size * sizeof(float));
    if (!ne) return -1;
    b->enc = ne;
    float *nt = realloc(b->tgt, (size_t)ncap * (size_t)out_dim * sizeof(float));
    if (!nt) return -1;
    b->tgt = nt;
    b->cap = ncap;
    return 0;
}

static long ep_buf_put_row(ep_buf *b, int in_size, int out_dim, const bgc_encoder *en,
                           const BoardState *s, int persp, int ica) {
    if (b->n >= b->cap && ep_buf_grow(b, in_size, out_dim) != 0) return -1;
    PROF_T0(t0);
    float *row = b->enc + (size_t)b->n * (size_t)in_size;
    en->base->encode(s, row);
    if (en->cube->ncube) cube_cols(row + en->base->n, persp, ica);
    for (int j = 0; j < out_dim; j++) b->tgt[(size_t)b->n * (size_t)out_dim + j] = NAN;
    PROF_ADD(t0, BGC_PT_ENCODE, 1);
    return b->n++;
}

static long ep_buf_put_row_base(ep_buf *b, int in_size, int out_dim, const bgc_encoder *en,
                                const float *base, int persp, int ica) {
    if (b->n >= b->cap && ep_buf_grow(b, in_size, out_dim) != 0) return -1;
    PROF_T0(t0);
    float *row = b->enc + (size_t)b->n * (size_t)in_size;
    memcpy(row, base, (size_t)en->base->n * sizeof(float));
    if (en->cube->ncube) cube_cols(row + en->base->n, persp, ica);
    for (int j = 0; j < out_dim; j++) b->tgt[(size_t)b->n * (size_t)out_dim + j] = NAN;
    PROF_ADD(t0, BGC_PT_ENCODE, 1);
    return b->n++;
}

static int flush_ready(struct bgc_bcollect *bc, int *flush_ep, int W,
                       sink *k, int *n_discarded) {
    while (1) {
        int ridx = (*flush_ep) % W;
        ep_buf *b = bc->ring[ridx];
        if (!b) return 0;
        bc->ring[ridx] = NULL;
        if (b->status == 1) {
            if (k->n + b->n > k->cap) {
                bc_release_buf(bc, b);
                return EP_FULL;
            }
            if (b->n > 0) {
                memcpy(k->enc + (size_t)k->n * (size_t)k->in_size, b->enc,
                       (size_t)b->n * (size_t)k->in_size * sizeof(float));
                memcpy(k->tgt + (size_t)k->n * (size_t)k->out_dim, b->tgt,
                       (size_t)b->n * (size_t)k->out_dim * sizeof(float));
                k->n += b->n;
            }
        } else {
            (*n_discarded)++;
        }
        bc_release_buf(bc, b);
        (*flush_ep)++;
    }
}

static int flush_buf_direct(ep_buf *b, sink *k, long *shared_out_n,
                            long *local_written, int *n_discarded) {
    if (b->status != 1) {
        (*n_discarded)++;
        return 0;
    }
    if (b->n <= 0) return 0;
    if (shared_out_n) {
        long dst;
        do {
            dst = __atomic_load_n(shared_out_n, __ATOMIC_RELAXED);
            if (dst + b->n > k->cap) return EP_FULL;
        } while (!__atomic_compare_exchange_n(shared_out_n, &dst, dst + b->n,
                                              1, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
        memcpy(k->enc + (size_t)dst * (size_t)k->in_size, b->enc,
               (size_t)b->n * (size_t)k->in_size * sizeof(float));
        memcpy(k->tgt + (size_t)dst * (size_t)k->out_dim, b->tgt,
               (size_t)b->n * (size_t)k->out_dim * sizeof(float));
        *local_written += b->n;
        return 0;
    }
    if (k->n + b->n > k->cap) return EP_FULL;
    memcpy(k->enc + (size_t)k->n * (size_t)k->in_size, b->enc,
           (size_t)b->n * (size_t)k->in_size * sizeof(float));
    memcpy(k->tgt + (size_t)k->n * (size_t)k->out_dim, b->tgt,
           (size_t)b->n * (size_t)k->out_dim * sizeof(float));
    k->n += b->n;
    *local_written += b->n;
    return 0;
}

static int finish_slot(struct bgc_bcollect *bc, game_slot *slot, int ep_rc,
                       int *n_active, int *flush_ep, int W, sink *k,
                       int *shared_next_ep, long *shared_out_n,
                       long *local_written, int *n_done, int *n_discarded) {
    ep_buf *b = slot->buf;
    b->status = (ep_rc == EP_KEPT) ? 1 : 2;
    slot->buf = NULL;
    slot->active = 0;
    (*n_active)--;
    (*n_done)++;
    if (shared_next_ep) {
        int rc = flush_buf_direct(b, k, shared_out_n, local_written, n_discarded);
        bc_release_buf(bc, b);
        return rc;
    }
    bc->ring[slot->ep_idx % W] = b;
    int rc = flush_ready(bc, flush_ep, W, k, n_discarded);
    *local_written = k->n;
    return rc;
}

static long collect_lockstep_impl(bgc_engine *e, const bgc_collect_opts *o,
                                  unsigned long long seed, int n_episodes,
                                  int batch_games, int *shared_next_ep,
                                  float *enc, float *tgt, long cap,
                                  long *shared_out_n, int *n_episodes_done,
                                  int *n_discarded) {
    const int kind = bgc_kind(e);
    const bgc_encoder *en = bgc_i_encoder(e);
    const int in_size = bgc_input_size(e);
    const int out_dim = kind == BGC_KIND_PROB5 ? 5 : 1;
    const int nb = en->base->n;

    int K = batch_games;
    if (K > BGC_BATCH_MAX_SLOTS) K = BGC_BATCH_MAX_SLOTS;
    if (K > n_episodes) K = n_episodes;
    if (K < 1) K = 1;
    int W = shared_next_ep ? 0 : 2 * K;
    if (!shared_next_ep) {
        if (W > n_episodes) W = n_episodes;
        if (W < K) W = K;
    }

    struct bgc_bcollect **bc_slot = bgc_i_bcollect_slot(e);
    struct bgc_bcollect *bc = *bc_slot;
    if (!bc) {
        bc = calloc(1, sizeof(*bc));
        if (!bc) return -1;
        bc->in_size = in_size;
        bc->out_dim = out_dim;
        *bc_slot = bc;
    }
    if (bc_ensure_setup(bc, K, W) != 0) return -1;

    /* Reset workspace cleanly (handles replay after prior EP_FULL / error). */
    bc->free_n = 0;
    for (int i = 0; i < bc->pool_n; i++) {
        bc->pool[i]->n = 0;
        bc->pool[i]->status = 0;
        bc->free_list[bc->free_n++] = bc->pool[i];
    }
    if (W > 0) memset(bc->ring, 0, (size_t)W * sizeof(ep_buf *));
    for (int g = 0; g < K; g++) {
        bc->slots[g].active = 0;
        bc->slots[g].buf = NULL;
    }

    PROF_ENTER(BGC_PC_COLLECT);
    sink k = {enc, tgt, cap, 0, in_size, out_dim, en};
    int next_ep = 0, flush_ep = 0, n_active = 0, nd = 0, n_done = 0;
    int exhausted = 0;
    long local_written = 0;
    const int jacoby = o->jacoby ? 1 : 0;

    while (shared_next_ep ? (!exhausted || n_active > 0) : (flush_ep < n_episodes)) {
        /* 1. Launch new episodes into idle slots. */
        if (shared_next_ep) {
            if (!exhausted && n_active < K) {
                for (int g = 0; g < K; g++) {
                    game_slot *slot = &bc->slots[g];
                    if (slot->active) continue;
                    int ep = __atomic_fetch_add(shared_next_ep, 1, __ATOMIC_RELAXED);
                    if (ep >= n_episodes) {
                        exhausted = 1;
                        break;
                    }
                    ep_buf *b = bc_acquire_buf(bc);
                    if (!b) { PROF_LEAVE(0); return -1; }
                    slot->active = 1;
                    slot->ep_idx = ep;
                    slot->buf = b;
                    slot->plies = 0;
                    slot->opening = 1;
                    slot->cube.owner = 0;
                    slot->cube.value = 1;
                    slot->cube.jacoby = jacoby;
                    bgc_rng_seed(&slot->rng, seed + (unsigned long long)ep);
                    int ndice = 0;
                    bgc_i_opening_roll(&slot->rng, &slot->s, &slot->d1, &slot->d2, &ndice);
                    n_active++;
                }
            }
        } else if (next_ep < n_episodes && n_active < K && (next_ep - flush_ep) < W) {
            for (int g = 0; g < K && next_ep < n_episodes && (next_ep - flush_ep) < W; g++) {
                game_slot *slot = &bc->slots[g];
                if (slot->active) continue;
                ep_buf *b = bc_acquire_buf(bc);
                if (!b) { PROF_LEAVE(0); return -1; }
                slot->active = 1;
                slot->ep_idx = next_ep;
                slot->buf = b;
                slot->plies = 0;
                slot->opening = 1;
                slot->cube.owner = 0;
                slot->cube.value = 1;
                slot->cube.jacoby = jacoby;
                bgc_rng_seed(&slot->rng, seed + (unsigned long long)next_ep);
                int ndice = 0;
                bgc_i_opening_roll(&slot->rng, &slot->s, &slot->d1, &slot->d2, &ndice);
                next_ep++;
                n_active++;
            }
        }

        if (n_active == 0) break;

        /* 2. Check max_plies at start of turn for every active slot. */
        for (int g = 0; g < K; g++) {
            game_slot *slot = &bc->slots[g];
            if (!slot->active) continue;
            if (o->max_plies > 0 && slot->plies >= o->max_plies) {
                int frc = finish_slot(bc, slot, EP_DISCARDED, &n_active, &flush_ep, W, &k,
                                      shared_next_ep, shared_out_n, &local_written,
                                      &n_done, &nd);
                if (frc < 0) { PROF_LEAVE(0); return frc; }
                continue;
            }
            slot->plies++;
        }

        if (n_active == 0) continue;

        /* 3. Phase A: batched cube evaluation (BGC_KIND_CUBEFUL only), then
              emit checker sample rows for every remaining active slot. */
        if (kind == BGC_KIND_CUBEFUL) {
            int n_centered = 0, n_mine = 0;
            for (int g = 0; g < K; g++) {
                game_slot *slot = &bc->slots[g];
                if (!slot->active) continue;
                if (!slot->opening && can_offer(slot->cube.owner, slot->s.turn)) {
                    int pre = cube_persp(slot->cube.owner, slot->s.turn);
                    slot->pre_persp = pre;
                    slot->cube_row = 0; /* eligible sentinel */
                    if (pre == PERSP_CENTERED) n_centered++;
                    else n_mine++;
                } else {
                    slot->cube_row = -1;
                }
            }
            const int n_cube = n_centered + n_mine;
            bgc_batch bt;
            if (n_cube > 0) {
                if (bgc_i_ensure_rows(e, 2 * n_cube) != 0) { PROF_LEAVE(0); return -1; }
                bgc_i_batch(e, &bt);
                int idx0 = 0, idx1 = n_centered;
                for (int g = 0; g < K; g++) {
                    game_slot *slot = &bc->slots[g];
                    if (!slot->active || slot->cube_row < 0) continue;
                    int r = (slot->pre_persp == PERSP_CENTERED) ? idx0++ : idx1++;
                    bgc_i_encode_base(e, r, &slot->s);
                    slot->cube_row = r;
                }
                PROF_ENTER(BGC_PC_CUBE);
                int used_fast = 1;
                if (n_centered > 0) {
                    used_fast = bgc_i_forward_cubeful2(
                        e, 0, n_centered, PERSP_CENTERED, 0, PERSP_THEIRS, 0,
                        bt.v, bt.v + n_cube);
                }
                if (used_fast && n_mine > 0) {
                    used_fast = bgc_i_forward_cubeful2(
                        e, n_centered, n_mine, PERSP_MINE, 0, PERSP_THEIRS, 0,
                        bt.v + n_centered, bt.v + n_cube + n_centered);
                }
                if (!used_fast) {
                    memcpy(bt.x + (size_t)n_cube * (size_t)bt.ldx, bt.x,
                           (size_t)n_cube * (size_t)bt.ldx * sizeof(float));
                    for (int r = 0; r < n_centered; r++)
                        cube_cols(bt.x + (size_t)r * (size_t)bt.ldx + nb, PERSP_CENTERED, 0);
                    for (int r = n_centered; r < n_cube; r++)
                        cube_cols(bt.x + (size_t)r * (size_t)bt.ldx + nb, PERSP_MINE, 0);
                    for (int r = n_cube; r < 2 * n_cube; r++)
                        cube_cols(bt.x + (size_t)r * (size_t)bt.ldx + nb, PERSP_THEIRS, 0);
                    bgc_i_forward(e, 0, 2 * n_cube);
                }
                PROF_LEAVE(n_cube);
                bgc_i_batch(e, &bt);
            }
            for (int g = 0; g < K; g++) {
                game_slot *slot = &bc->slots[g];
                if (!slot->active) continue;
                const float *base_row = NULL;
                if (slot->cube_row >= 0) {
                    const int r_nd = slot->cube_row;
                    double v_nd = (double)bt.v[r_nd];
                    double v_dt = 2.0 * (double)bt.v[n_cube + r_nd];
                    int dbl = bgc_i_money_decision(v_nd, v_dt, slot->pre_persp, slot->cube.jacoby);
                    int take = dbl ? (v_dt <= 1.0) : 0;
                    base_row = bt.x + (size_t)r_nd * (size_t)bt.ldx;
                    long cr = ep_buf_put_row_base(slot->buf, in_size, 1, en,
                                                  base_row, slot->pre_persp, 1);
                    if (cr < 0) { PROF_LEAVE(0); return -1; }
                    slot->buf->tgt[cr] = !dbl ? (float)v_nd : take ? (float)v_dt : 1.0f;
                    if (dbl && !take) {
                        int frc = finish_slot(bc, slot, EP_KEPT, &n_active, &flush_ep, W, &k,
                                              shared_next_ep, shared_out_n, &local_written,
                                              &n_done, &nd);
                        if (frc < 0) { PROF_LEAVE(0); return frc; }
                        continue;
                    }
                    if (dbl) {
                        slot->cube.owner = (1 - slot->s.turn) + 1;
                    }
                }
                int post_persp = cube_persp(slot->cube.owner, slot->s.turn);
                long sr = base_row
                    ? ep_buf_put_row_base(slot->buf, in_size, 1, en, base_row, post_persp, 0)
                    : ep_buf_put_row(slot->buf, in_size, 1, en, &slot->s, post_persp, 0);
                if (sr < 0) { PROF_LEAVE(0); return -1; }
                slot->checker_sample = sr;
            }
        } else {
            for (int g = 0; g < K; g++) {
                game_slot *slot = &bc->slots[g];
                if (!slot->active) continue;
                long sr = ep_buf_put_row(slot->buf, in_size, out_dim, en, &slot->s, 0, 0);
                if (sr < 0) { PROF_LEAVE(0); return -1; }
                slot->checker_sample = sr;
            }
        }

        if (n_active == 0) continue;

        /* 4. Phase B: generate legal plays & encode all non-terminal candidates
              (plus forced-pass rows) into one large contiguous batch. */
        int nrow = 0;
        int cand_off = 0;
        bgc_batch bt;
        bgc_i_batch(e, &bt);

        for (int g = 0; g < K; g++) {
            game_slot *slot = &bc->slots[g];
            if (!slot->active) continue;
            PROF_T0(tmg);
            int n = get_legal_plays(&slot->s, slot->d1, slot->d2, bt.plays, MAX_PLAYS);
            PROF_ADD(tmg, BGC_PT_MOVEGEN, n);
            if (n == 0) {
                if (bgc_i_ensure_rows(e, nrow + 1) != 0) { PROF_LEAVE(0); return -1; }
                bgc_i_batch(e, &bt);
                BoardState back = slot->s;
                board_switch_turn(&back);
                PROF_T0(te);
                bgc_i_encode_base(e, nrow, &back);
                PROF_ADD(te, BGC_PT_ENCODE, 1);
                if (kind == BGC_KIND_CUBEFUL) {
                    int op = cube_persp(slot->cube.owner, back.turn);
                    int oica = can_offer(slot->cube.owner, back.turn);
                    cube_cols(bt.x + (size_t)nrow * (size_t)bt.ldx + nb, op, oica);
                }
                slot->n_cands = 0;
                slot->cand_off = nrow;
                nrow++;
                continue;
            }
            if (bc_ensure_cands(bc, cand_off + n) != 0
                || bgc_i_ensure_rows(e, nrow + n) != 0) {
                PROF_LEAVE(0);
                return -1;
            }
            bgc_i_batch(e, &bt);
            const int opp = 1 - slot->s.turn;
            const int op = kind == BGC_KIND_CUBEFUL ? cube_persp(slot->cube.owner, opp) : 0;
            const int oica = kind == BGC_KIND_CUBEFUL ? can_offer(slot->cube.owner, opp) : 0;
            slot->n_cands = n;
            slot->cand_off = cand_off;
            PROF_T0(te);
            for (int i = 0; i < n; i++) {
                const BoardState *rs = &bt.plays[i].resulting_state;
                pack_play(&bt.plays[i], &bc->cand_plays[cand_off + i]);
                if (board_is_game_over(rs)) {
                    bc->cand_row[cand_off + i] = -1;
                    bc->cand_gr[cand_off + i] = (uint8_t)bgc_i_game_result(rs);
                } else {
                    bc->cand_row[cand_off + i] = nrow;
                    bc->cand_gr[cand_off + i] = 0;
                    bgc_i_encode_base(e, nrow, rs);
                    if (kind == BGC_KIND_CUBEFUL) {
                        cube_cols(bt.x + (size_t)nrow * (size_t)bt.ldx + nb, op, oica);
                    }
                    nrow++;
                }
            }
            PROF_ADD(te, BGC_PT_ENCODE, n);
            cand_off += n;
        }

        if (nrow > 0) {
            PROF_ENTER(BGC_PC_SEL);
            bgc_i_forward(e, 0, nrow);
            PROF_LEAVE(n_active);
            bgc_i_batch(e, &bt);
        }

        /* 5. Resolve checker choices & targets for every active slot. */
        for (int g = 0; g < K; g++) {
            game_slot *slot = &bc->slots[g];
            if (!slot->active) continue;
            float *t = slot->buf->tgt + (size_t)slot->checker_sample * (size_t)out_dim;

            if (slot->n_cands == 0) {
                /* Forced pass */
                int r = slot->cand_off;
                board_switch_turn(&slot->s);
                if (kind == BGC_KIND_PROB) {
                    *t = (float)(1.0 - (double)bt.v[r]);
                } else if (kind == BGC_KIND_EQUITY) {
                    *t = (float)(-(double)bt.v[r]);
                } else if (kind == BGC_KIND_CUBEFUL) {
                    *t = -bt.v[r];
                } else { /* PROB5 */
                    float p[5];
                    bgc_i_prob5_clamp(bt.y + (size_t)r * 5, p);
                    flip5(p, t);
                }
                roll(&slot->rng, &slot->d1, &slot->d2);
                slot->opening = 0;
                continue;
            }

            const int gc = (kind == BGC_KIND_CUBEFUL) ? gammons_count(&slot->cube) : 1;
            const int base_off = slot->cand_off;
            int best = 0;
            double best_v = 0.0;
            for (int i = 0; i < slot->n_cands; i++) {
                const int row = bc->cand_row[base_off + i];
                double v;
                if (row >= 0) {
                    v = (double)bt.v[row];
                } else {
                    const int gr = (int)bc->cand_gr[base_off + i];
                    if (kind == BGC_KIND_PROB) v = 0.0;
                    else if (kind == BGC_KIND_CUBEFUL && !gc) v = -1.0;
                    else v = -(double)gr;
                }
                if (i == 0 || v < best_v) {
                    best = i;
                    best_v = v;
                }
            }

            const int best_row = bc->cand_row[base_off + best];
            if (best_row < 0) {
                /* Terminal play: episode ends without drawing next dice. */
                const int gr = (int)bc->cand_gr[base_off + best];
                if (kind == BGC_KIND_PROB) {
                    *t = 1.0f;
                } else if (kind == BGC_KIND_EQUITY) {
                    *t = (float)gr;
                } else if (kind == BGC_KIND_CUBEFUL) {
                    *t = (float)(gc ? gr : 1);
                } else { /* PROB5 */
                    t[0] = 1.0f;
                    t[1] = gr >= 2 ? 1.0f : 0.0f;
                    t[2] = gr >= 3 ? 1.0f : 0.0f;
                    t[3] = t[4] = 0.0f;
                }
                int frc = finish_slot(bc, slot, EP_KEPT, &n_active, &flush_ep, W, &k,
                                      shared_next_ep, shared_out_n, &local_written,
                                      &n_done, &nd);
                if (frc < 0) { PROF_LEAVE(0); return frc; }
            } else {
                if (kind == BGC_KIND_PROB) {
                    *t = (float)(1.0 - best_v);
                } else if (kind == BGC_KIND_EQUITY || kind == BGC_KIND_CUBEFUL) {
                    *t = (float)(-best_v);
                } else { /* PROB5 */
                    float p[5];
                    bgc_i_prob5_clamp(bt.y + (size_t)best_row * 5, p);
                    flip5(p, t);
                }
                apply_compact_play(&slot->s, &bc->cand_plays[base_off + best]);
                roll(&slot->rng, &slot->d1, &slot->d2);
                slot->opening = 0;
            }
        }
    }

    if (n_episodes_done) *n_episodes_done = n_done;
    if (n_discarded) *n_discarded = nd;
    PROF_LEAVE(local_written);
    return local_written;
}

long bgc_collect_batched(bgc_engine *e, const bgc_collect_opts *o, unsigned long long seed,
                         int n_episodes, int batch_games,
                         float *enc, float *tgt, long cap, int *n_discarded) {
    if (n_discarded) *n_discarded = 0;
    if (!e || !o || n_episodes < 0 || cap < 0 || (cap > 0 && (!enc || !tgt))) return -1;
    if (o->oneply || batch_games <= 0) {
        return bgc_collect(e, o, seed, n_episodes, enc, tgt, cap, n_discarded);
    }
    int kind = bgc_kind(e);
    if (kind != BGC_KIND_PROB && kind != BGC_KIND_EQUITY && kind != BGC_KIND_CUBEFUL
        && kind != BGC_KIND_PROB5)
        return -1;
    if (kind == BGC_KIND_CUBEFUL && bgc_i_cubeful_bearoff(e)) return -1;
    const bgc_encoder *en = bgc_i_encoder(e);
    if (!en->collect) {
        fprintf(stderr, "bgc_collect_batched: encoder %s: no C collector (encoder table: "
                "collect 0); collect it in Python\n", en->name);
        return BGC_COLLECT_UNSUPPORTED;
    }
    if (n_episodes == 0) return 0;
    return collect_lockstep_impl(e, o, seed, n_episodes, batch_games, NULL,
                                 enc, tgt, cap, NULL, NULL, n_discarded);
}

long bgc_collect_shared_counter(bgc_engine *e, const bgc_collect_opts *o,
                                unsigned long long seed, int total_episodes,
                                int batch_games, int *shared_next_ep,
                                float *enc, float *tgt, long cap,
                                long *shared_out_n, int *n_episodes_done,
                                int *n_discarded) {
    if (n_episodes_done) *n_episodes_done = 0;
    if (n_discarded) *n_discarded = 0;
    if (!e || !o || !shared_next_ep || total_episodes < 0 || cap < 0
        || (cap > 0 && (!enc || !tgt)))
        return -1;
    int kind = bgc_kind(e);
    if (kind != BGC_KIND_PROB && kind != BGC_KIND_EQUITY && kind != BGC_KIND_CUBEFUL
        && kind != BGC_KIND_PROB5)
        return -1;
    if (kind == BGC_KIND_CUBEFUL && bgc_i_cubeful_bearoff(e)) return -1;
    const bgc_encoder *en = bgc_i_encoder(e);
    if (!en->collect) {
        fprintf(stderr, "bgc_collect_shared_counter: encoder %s: no C collector "
                "(encoder table: collect 0); collect it in Python\n", en->name);
        return BGC_COLLECT_UNSUPPORTED;
    }
    if (total_episodes == 0) return 0;

    if (!o->oneply && batch_games > 1) {
        return collect_lockstep_impl(e, o, seed, total_episodes, batch_games,
                                     shared_next_ep, enc, tgt, cap,
                                     shared_out_n, n_episodes_done, n_discarded);
    }

    /* Single-episode work-stealing path (1-ply or batch_games <= 1). */
    PROF_ENTER(BGC_PC_COLLECT);
    bgc_reuse_state saved_reuse = bgc_i_collect_reuse_enter(e, o->nonexact_reuse);
    const int in_size = bgc_input_size(e);
    const int out_dim = kind == BGC_KIND_PROB5 ? 5 : 1;
    sink k = {enc, tgt, cap, 0, in_size, out_dim, en};
    int nd = 0, n_done = 0;
    long local_written = 0;

    ep_buf local_ep = {NULL, NULL, 0, 0, 0};
    if (shared_out_n) {
        local_ep.cap = 512;
        local_ep.enc = malloc((size_t)local_ep.cap * (size_t)in_size * sizeof(float));
        local_ep.tgt = malloc((size_t)local_ep.cap * (size_t)out_dim * sizeof(float));
        if (!local_ep.enc || !local_ep.tgt) {
            free(local_ep.enc);
            free(local_ep.tgt);
            bgc_i_collect_reuse_leave(e, saved_reuse);
            PROF_LEAVE(0);
            return -1;
        }
    }

    long ret = 0;
    while (1) {
        int ep = __atomic_fetch_add(shared_next_ep, 1, __ATOMIC_RELAXED);
        if (ep >= total_episodes) break;
        bgc_rng rng;
        if (!shared_out_n) {
            bgc_rng_seed(&rng, seed + (unsigned long long)ep);
            long r0 = k.n;
            int rc = kind == BGC_KIND_CUBEFUL ? episode_cubeful(e, o, &rng, &k)
                   : kind == BGC_KIND_PROB5   ? episode_prob5(e, o, &rng, &k)
                                              : episode_cubeless(e, o, &rng, &k);
            if (rc < 0) { ret = rc; break; }
            n_done++;
            if (rc == EP_DISCARDED) {
                k.n = r0;
                nd++;
            } else {
                local_written = k.n;
            }
        } else {
            int rc;
            while (1) {
                bgc_rng_seed(&rng, seed + (unsigned long long)ep);
                sink ek = {local_ep.enc, local_ep.tgt, local_ep.cap, 0, in_size, out_dim, en};
                rc = kind == BGC_KIND_CUBEFUL ? episode_cubeful(e, o, &rng, &ek)
                   : kind == BGC_KIND_PROB5   ? episode_prob5(e, o, &rng, &ek)
                                              : episode_cubeless(e, o, &rng, &ek);
                if (rc == EP_FULL) {
                    if (ep_buf_grow(&local_ep, in_size, out_dim) != 0) { rc = -1; break; }
                    continue;
                }
                local_ep.n = ek.n;
                break;
            }
            if (rc < 0) { ret = rc; break; }
            n_done++;
            local_ep.status = (rc == EP_KEPT) ? 1 : 2;
            int frc = flush_buf_direct(&local_ep, &k, shared_out_n, &local_written, &nd);
            if (frc < 0) { ret = frc; break; }
        }
    }

    free(local_ep.enc);
    free(local_ep.tgt);
    bgc_i_collect_reuse_leave(e, saved_reuse);
    if (n_episodes_done) *n_episodes_done = n_done;
    if (n_discarded) *n_discarded = nd;
    if (ret < 0) {
        PROF_LEAVE(0);
        return ret;
    }
    PROF_LEAVE(local_written);
    return local_written;
}
