/*
 * puretd_janowski.c -- Prob5Jan: a cubeless prob5 net under the Janowski
 * money cube layer (BGC_KIND_PROB5JAN), and the bearoff tables it reads
 * (also routed for the cubeful engine: the bgc_i_bo_* helpers at the end,
 * bearoff_td.BearoffTDAgent's exact values, driven by puretd.c).
 *
 * The Python modules are the reference, ported function for function:
 *   janowski.py         bgc_jan_equity, _folded, _cubeless_equity, _fold,
 *                       _money_cube_action
 *   bearoff.py          bgc_bearoff (the flat file of export_c_tables),
 *                       exact_probs5, _hazards, _race_dp, _ts_wnd,
 *                       _exact_tier, race_equity, race_cube_values,
 *                       ts_win_prob
 *   janowski_agent.py   JanowskiAgent at its defaults (cube_fold,
 *                       fold_0ply, bearoff_exact iff a table is attached,
 *                       board_sanity per bgc_set_jan): _succ_values
 *                       (row_leaf), _pick, _screen_0ply, _oneply,
 *                       _value_oneply, _static_cube, _cube_values,
 *                       offer_double, respond_to_double,
 *                       choose_checker_action_cubeful.
 *
 * Numerics: double throughout, every expression in Python's evaluation
 * order (left to right; a * b / c is (a * b) / c), no FMA contraction.
 * Sums are sequential; bearoff.exact_probs5's np.dot (BLAS order) is the
 * one place the order may differ. Net probabilities are fp32 (sanity
 * mask, then the prob5 clamps) widened to double.
 */

#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif

#define _POSIX_C_SOURCE 200809L

#include "puretd.h"
#include "puretd_internal.h"

#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#define JAN_EPS 1e-7            /* janowski._EPS */
#define JAN_DEFAULT_X 0.76      /* janowski.DEFAULT_X */
#define BO_R 24                 /* bearoff.R_MAX */
#define BO_N 15                 /* checkers a side */
#define HC_SLOTS 1024           /* hazard-DP cache per engine */

/* _DICE_P: d1 = 1..6, d2 = d1..6. */
static const double DP21[21] = {
    1.0 / 36.0, 2.0 / 36.0, 2.0 / 36.0, 2.0 / 36.0, 2.0 / 36.0, 2.0 / 36.0,
    1.0 / 36.0, 2.0 / 36.0, 2.0 / 36.0, 2.0 / 36.0, 2.0 / 36.0,
    1.0 / 36.0, 2.0 / 36.0, 2.0 / 36.0, 2.0 / 36.0,
    1.0 / 36.0, 2.0 / 36.0, 2.0 / 36.0,
    1.0 / 36.0, 2.0 / 36.0,
    1.0 / 36.0,
};

static const int FLIP[3] = {PERSP_CENTERED, PERSP_THEIRS, PERSP_MINE};

/* ── conversion (janowski.py) ──────────────────────────────────── */

double bgc_jan_cubeless_equity(const double p[5]) {
    return (2.0 * p[0] + p[1] + p[2] - p[3] - p[4]) - 1.0;
}

/* Segment of _piecewise_linear: y0 + (y1 - y0) * (p - x0) / (x1 - x0). */
static double seg(double p, double x0, double y0, double x1, double y1) {
    return y0 + (y1 - y0) * (p - x0) / (x1 - x0);
}

/* The first segment with p < its right knot, else the last. */
static double pwl(double p, const double *kx, const double *ky, int nk) {
    for (int i = 0; i < nk - 2; i++)
        if (p < kx[i + 1]) return seg(p, kx[i], ky[i], kx[i + 1], ky[i + 1]);
    return seg(p, kx[nk - 2], ky[nk - 2], kx[nk - 1], ky[nk - 1]);
}

double bgc_jan_equity(const double p[5], int persp, double x, int jacoby) {
    if (persp < PERSP_CENTERED || persp > PERSP_THEIRS) return NAN;
    const double p0 = p[0];
    const double win = p0 > JAN_EPS ? p0 : JAN_EPS;
    const double lose = 1.0 - p0 > JAN_EPS ? 1.0 - p0 : JAN_EPS;
    const double W = 1.0 + (p[1] + p[2]) / win;
    const double L = 1.0 + (p[3] + p[4]) / lose;
    const double dead = jacoby && persp == PERSP_CENTERED ? 2.0 * p0 - 1.0
                                                          : bgc_jan_cubeless_equity(p);
    if (p0 <= JAN_EPS || p0 >= 1.0 - JAN_EPS) return dead;
    const double denom = W + L + 0.5;
    const double tp = (L - 0.5) / denom;
    const double cp = (L + 1.0) / denom;
    double live;
    if (persp == PERSP_CENTERED) {
        const double kx[4] = {0.0, tp, cp, 1.0};
        const double ky[4] = {jacoby ? -1.0 : -L, -1.0, 1.0, jacoby ? 1.0 : W};
        live = pwl(p0, kx, ky, 4);
    } else if (persp == PERSP_MINE) {
        const double kx[3] = {0.0, cp, 1.0}, ky[3] = {-L, 1.0, W};
        live = pwl(p0, kx, ky, 3);
    } else {
        const double kx[3] = {0.0, tp, 1.0}, ky[3] = {-L, -1.0, W};
        live = pwl(p0, kx, ky, 3);
    }
    return (1.0 - x) * dead + x * live;
}

/* Fused (nd, theirs) evaluation: computes W, L, denom, tp, cp once in exact
 * left-to-right Python operation order (0-ULP bit-identical to two calls to
 * bgc_jan_equity). */
static void jan_equity_pair(const double p[5], int persp, double x, int jacoby,
                            double *out_nd, double *out_theirs) {
    const double p0 = p[0];
    const double win = p0 > JAN_EPS ? p0 : JAN_EPS;
    const double lose = 1.0 - p0 > JAN_EPS ? 1.0 - p0 : JAN_EPS;
    const double W = 1.0 + (p[1] + p[2]) / win;
    const double L = 1.0 + (p[3] + p[4]) / lose;
    const double dead_theirs = bgc_jan_cubeless_equity(p);
    const double dead_nd = jacoby && persp == PERSP_CENTERED ? 2.0 * p0 - 1.0 : dead_theirs;
    if (p0 <= JAN_EPS || p0 >= 1.0 - JAN_EPS) {
        *out_nd = dead_nd;
        *out_theirs = dead_theirs;
        return;
    }
    const double denom = W + L + 0.5;
    const double tp = (L - 0.5) / denom;
    const double cp = (L + 1.0) / denom;
    double live_nd;
    if (persp == PERSP_CENTERED) {
        const double kx[4] = {0.0, tp, cp, 1.0};
        const double ky[4] = {jacoby ? -1.0 : -L, -1.0, 1.0, jacoby ? 1.0 : W};
        live_nd = pwl(p0, kx, ky, 4);
    } else {
        const double kx[3] = {0.0, cp, 1.0}, ky[3] = {-L, 1.0, W};
        live_nd = pwl(p0, kx, ky, 3);
    }
    const double kxt[3] = {0.0, tp, 1.0}, kyt[3] = {-L, -1.0, W};
    const double live_theirs = pwl(p0, kxt, kyt, 3);
    *out_nd = (1.0 - x) * dead_nd + x * live_nd;
    *out_theirs = (1.0 - x) * dead_theirs + x * live_theirs;
}

double bgc_jan_fold(double nd, double dt) {
    return (dt >= nd && 1.0 >= nd) ? (dt < 1.0 ? dt : 1.0) : nd;
}

double bgc_jan_equity_folded(const double p[5], int persp, double x, int jacoby) {
    if (persp != PERSP_CENTERED && persp != PERSP_MINE)
        return bgc_jan_equity(p, persp, x, jacoby);
    double nd, theirs;
    jan_equity_pair(p, persp, x, jacoby, &nd, &theirs);
    return bgc_jan_fold(nd, 2.0 * theirs);
}

/* TDAgent._money_cube_decision */
static int money_double(double nd, double dt, int persp, int jacoby) {
    if (dt > 1.0) {
        if (jacoby && persp == PERSP_CENTERED) return 1;
        return 1.0 >= nd;
    }
    return dt > nd;
}

int bgc_jan_money_cube_action(double nd, double dt, int persp, int jacoby, int *take) {
    if (take) *take = dt <= 1.0;
    return money_double(nd, dt, persp, jacoby);
}

/* ── bearoff tables (bearoff.py) ───────────────────────────────── */

struct bgc_bearoff {
    void *map;
    size_t len;
    int n_os, n_ts, ts_max;
    const unsigned char *os_counts, *f, *g, *ts_counts, *P, *V;
    int *os_idx, *ts_idx;           /* combinatorial rank -> file row */
    int nc[7][BO_N + 1];            /* nc[k][s]: k-tuples with sum <= s = C(s + k, k) */
};

static inline double ldf(const unsigned char *b, size_t i) {
    float v;
    memcpy(&v, b + 4 * i, sizeof v);
    return (double)v;
}

/* Lexicographic rank of c[0..5] among the 6-tuples with sum <= nmax. */
static int bo_rank(const bgc_bearoff *t, const int c[6], int nmax) {
    int rank = 0, rem = nmax;
    for (int i = 0; i < 6; i++) {
        rank += t->nc[6 - i][rem] - t->nc[6 - i][rem - c[i]];
        rem -= c[i];
    }
    return rank;
}

static int rank_table(const bgc_bearoff *t, const unsigned char *counts, int n, int nmax,
                      int *idx) {
    for (int i = 0; i < n; i++) idx[i] = -1;
    for (int i = 0; i < n; i++) {
        int c[6], s = 0;
        for (int j = 0; j < 6; j++) { c[j] = counts[6 * i + j]; s += c[j]; }
        if (s > nmax) return -1;
        int r = bo_rank(t, c, nmax);
        if (r < 0 || r >= n || idx[r] >= 0) return -1;
        idx[r] = i;
    }
    return 0;
}

bgc_bearoff *bgc_bearoff_open(const char *path, char *err, size_t errlen) {
    if (err && errlen) err[0] = 0;
#define BO_FAIL(...) do { if (err && errlen) snprintf(err, errlen, __VA_ARGS__); goto fail; } while (0)
    bgc_bearoff *t = calloc(1, sizeof(*t));
    int fd = -1;
    if (!t) { if (err && errlen) snprintf(err, errlen, "bgc_bearoff_open: out of memory"); return NULL; }
    const uint32_t one = 1;
    if (*(const unsigned char *)&one != 1) BO_FAIL("bgc_bearoff_open: big-endian host");
    fd = path ? open(path, O_RDONLY) : -1;
    if (fd < 0) BO_FAIL("bgc_bearoff_open: cannot open %s", path ? path : "(null)");
    struct stat st;
    if (fstat(fd, &st) || st.st_size < 24) BO_FAIL("bgc_bearoff_open: %s: too short", path);
    t->len = (size_t)st.st_size;
    t->map = mmap(NULL, t->len, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    fd = -1;
    if (t->map == MAP_FAILED) { t->map = NULL; BO_FAIL("bgc_bearoff_open: %s: mmap failed", path); }
    const unsigned char *b = t->map;
    uint32_t h[6];
    memcpy(h, b, sizeof h);
    if (memcmp(b, "BGBO", 4) || h[1] != 1)
        BO_FAIL("bgc_bearoff_open: %s: not a BGBO version 1 file (bearoff.export_c_tables)", path);
    for (int k = 0; k <= 6; k++)
        for (int s = 0; s <= BO_N; s++)
            t->nc[k][s] = k == 0 ? 1 : t->nc[k - 1][s] + (s ? t->nc[k][s - 1] : 0);
    t->n_os = (int)h[2];
    t->ts_max = (int)h[5];
    t->n_ts = (int)h[4];
    if (t->n_os != t->nc[6][BO_N] || h[3] != BO_R || t->ts_max < 1 || t->ts_max > BO_N
        || t->n_ts != t->nc[6][t->ts_max])
        BO_FAIL("bgc_bearoff_open: %s: unexpected sizes (n_os %u, R %u, n_ts %u, ts_max %u)",
                path, h[2], h[3], h[4], h[5]);
    const size_t nos = (size_t)t->n_os, nts = (size_t)t->n_ts;
    const size_t need = 24 + nos * 6 + 2 * nos * BO_R * 4 + nts * 6 + nts * nts * 4
                        + nts * nts * 12;
    if (t->len != need) BO_FAIL("bgc_bearoff_open: %s: %zu bytes, expected %zu", path, t->len, need);
    size_t o = 24;
    t->os_counts = b + o; o += nos * 6;
    t->f = b + o;         o += nos * BO_R * 4;
    t->g = b + o;         o += nos * BO_R * 4;
    t->ts_counts = b + o; o += nts * 6;
    t->P = b + o;         o += nts * nts * 4;
    t->V = b + o;
    t->os_idx = malloc(nos * sizeof(int));
    t->ts_idx = malloc(nts * sizeof(int));
    if (!t->os_idx || !t->ts_idx) BO_FAIL("bgc_bearoff_open: out of memory");
    if (rank_table(t, t->os_counts, t->n_os, BO_N, t->os_idx)
        || rank_table(t, t->ts_counts, t->n_ts, t->ts_max, t->ts_idx))
        BO_FAIL("bgc_bearoff_open: %s: position lists are not the complete sets", path);
    return t;
fail:
    if (fd >= 0) close(fd);
    bgc_bearoff_close(t);
    return NULL;
#undef BO_FAIL
}

void bgc_bearoff_close(bgc_bearoff *t) {
    if (!t) return;
    if (t->map) munmap(t->map, t->len);
    free(t->os_idx);
    free(t->ts_idx);
    free(t);
}

/* A position's bearoff view: home counts by distance 1..6 of the player
   on roll (me) and the opponent, their off counts, bearoff class. */
typedef struct { int me[6], opp[6], off_me, off_opp, cls; } bo_view;

static int sum6(const int c[6]) { return c[0] + c[1] + c[2] + c[3] + c[4] + c[5]; }

/* bearoff.is_bearoff_class + home_counts of a BoardState. */
static void view_state(const BoardState *s, bo_view *v) {
    const int me = s->turn, op = 1 - s->turn;
    v->cls = !s->bar[WHITE] && !s->bar[BLACK];
    for (int i = 6; i < 24 && v->cls; i++) if (s->points[i] > 0) v->cls = 0;
    for (int i = 0; i < 18 && v->cls; i++) if (s->points[i] < 0) v->cls = 0;
    for (int i = 0; i < 6; i++) {
        const int w = s->points[i] > 0 ? s->points[i] : 0;
        const int bl = s->points[23 - i] < 0 ? -s->points[23 - i] : 0;
        v->me[i] = me == WHITE ? w : bl;
        v->opp[i] = op == WHITE ? w : bl;
    }
    v->off_me = s->off[me];
    v->off_opp = s->off[op];
    if (sum6(v->me) > BO_N || sum6(v->opp) > BO_N) v->cls = 0;
}

/* Fast thermometer recovery without libm rint(): exact for all integer counts
 * 0..15 produced by encode_state. */
static inline int therm_count(const float *f) {
    if (f[0] == 0.0f) return 0;
    return (int)(f[0] + f[1] + f[2] + 2.0f * f[3] + 0.5f);
}

/* The same from a perspective196 row (_bearoff_class_features): the me
   block [0, 98), the opponent's [98, 196) in the same frame. Fast early-out
   via direct float zero checks on bar and outer-board anchor features. */
static void view_row(const float *f, bo_view *v) {
    if (f[96] != 0.0f || f[194] != 0.0f) { v->cls = 0; return; }
    for (int k = 6; k < 24; k++) if (f[4 * k] != 0.0f) { v->cls = 0; return; }
    for (int k = 0; k < 18; k++) if (f[98 + 4 * k] != 0.0f) { v->cls = 0; return; }
    v->cls = 1;
    for (int i = 0; i < 6; i++) {
        v->me[i] = therm_count(f + 4 * i);
        v->opp[i] = therm_count(f + 98 + 4 * (23 - i));
    }
    v->off_me = (int)(f[97] * 15.0f + 0.5f);
    v->off_opp = (int)(f[195] * 15.0f + 0.5f);
    if (sum6(v->me) > BO_N || sum6(v->opp) > BO_N) v->cls = 0;
}

/* Integer BoardState equivalent of prob5_impossible_mask (avoids float
 * encoding/recovery whenever the integer BoardState is directly available). */
static int prob5_impossible_state(const BoardState *st, unsigned char mask[4]) {
    const int is_white = (st->turn == WHITE);
    int ac[2] = {0, 0}, back[2] = {0, 0}, cross[2] = {0, 0}, gcross[2] = {1, 1};
    for (int idx = 0; idx < 24; idx++) {
        const int v = st->points[idx];
        if (v == 0) continue;
        int s, c, i;
        if (is_white) {
            if (v > 0) { s = 0; c = v;  i = idx; }
            else       { s = 1; c = -v; i = 23 - idx; }
        } else {
            if (v < 0) { s = 0; c = -v; i = 23 - idx; }
            else       { s = 1; c = v;  i = idx; }
        }
        if (i > back[s]) back[s] = i;
        ac[s] += c;
        cross[s] += (1 + i / 6) * c;
        gcross[s] += (i / 6) * c;
    }
    const int bar_s[2] = { st->bar[st->turn], st->bar[1 - st->turn] };
    for (int s = 0; s < 2; s++) {
        if (bar_s[s] > 0) {
            back[s] = 24;
            ac[s] += bar_s[s];
            cross[s] += 5 * bar_s[s];
            gcross[s] += 4 * bar_s[s];
        }
    }
    const int race = back[0] + back[1] < 24;
    mask[0] = (unsigned char)(ac[1] < 15 || (race && cross[0] > 8 * gcross[1]));
    mask[1] = (unsigned char)(ac[1] < 15 || (race && back[1] < 18));
    mask[2] = (unsigned char)(ac[0] < 15 || (race && cross[1] > 8 * gcross[0] - 4));
    mask[3] = (unsigned char)(ac[0] < 15 || (race && back[0] < 18));
    return (int)(mask[0] | mask[1] | mask[2] | mask[3]);
}

static inline int os_row(const bgc_bearoff *t, const int c[6]) {
    return t->os_idx[bo_rank(t, c, BO_N)];
}

static void os_dist(const bgc_bearoff *t, const unsigned char *tab, int row, double d[BO_R]) {
    for (int r = 0; r < BO_R; r++) d[r] = ldf(tab, (size_t)row * BO_R + r);
}

static void cumsum(const double *a, double *c) {
    c[0] = a[0];
    for (int r = 1; r < BO_R; r++) c[r] = c[r - 1] + a[r];
}

/* bearoff.exact_probs5 (np.dot as a sequential sum). */
static void exact_probs5(const bgc_bearoff *t, const bo_view *v, double p[5]) {
    double fm[BO_R], gm[BO_R], fo[BO_R], go[BO_R], Fo[BO_R], Go[BO_R], Gm[BO_R];
    const int im = os_row(t, v->me), io = os_row(t, v->opp);
    os_dist(t, t->f, im, fm);
    os_dist(t, t->g, im, gm);
    os_dist(t, t->f, io, fo);
    os_dist(t, t->g, io, go);
    cumsum(fo, Fo);
    cumsum(go, Go);
    cumsum(gm, Gm);
    double s = 0.0;
    for (int r = 0; r < BO_R; r++) s += fm[r] * (r ? 1.0 - Fo[r - 1] : 1.0);
    p[0] = s;
    p[1] = 0.0;
    if (v->off_opp == 0) {
        s = 0.0;
        for (int r = 0; r < BO_R; r++) s += fm[r] * (r ? 1.0 - Go[r - 1] : 1.0);
        p[1] = s;
    }
    p[2] = 0.0;
    p[3] = 0.0;
    if (v->off_me == 0) {
        s = 0.0;
        for (int r = 0; r < BO_R; r++) s += fo[r] * (1.0 - Gm[r]);
        p[3] = s;
    }
    p[4] = 0.0;
}

/* bearoff._hazards, then np.round(h, 12) = rint(h * 1e12) / 1e12. */
static void hazards(const double f[BO_R], double h[BO_R]) {
    double F[BO_R];
    cumsum(f, F);
    for (int k = 0; k < BO_R; k++) {
        const double surv = 1.0 - (k > 0 ? F[k - 1] : 0.0);
        double x = 1.0;
        if (!(surv <= 1e-12)) {
            const double q = f[k] / surv;
            x = q < 1.0 ? q : 1.0;
        }
        h[k] = rint(x * 1e12) / 1e12;
    }
}

/* bearoff._race_dp's memo: side x = 0 (A, on roll at the root) or 1. */
typedef struct {
    double h[2][BO_R];
    double v[2][BO_R + 1][BO_R + 1][3];
    unsigned char set[2][BO_R + 1][BO_R + 1][3];
} race_memo;

static double race_V(race_memo *m, int x, int k, int j, int c);

static double race_W(race_memo *m, int x, int k, int j, int c) {
    const double h = k < BO_R ? m->h[x][k] : 1.0;
    if (h >= 1.0) return 1.0;
    return h - (1.0 - h) * race_V(m, 1 - x, j, k + 1, FLIP[c]);
}

static double race_V(race_memo *m, int x, int k, int j, int c) {
    if (m->set[x][k][j][c]) return m->v[x][k][j][c];
    const double nd = race_W(m, x, k, j, c);
    double v = nd;
    if (c != PERSP_THEIRS) {
        const double dt = 2.0 * race_W(m, x, k, j, PERSP_THEIRS);
        const double cap = 1.0 < dt ? 1.0 : dt;
        v = cap > nd ? cap : nd;
    }
    m->set[x][k][j][c] = 1;
    m->v[x][k][j][c] = v;
    return v;
}

/* _race_dp(hm, ho, c) for c = 0, 1, 2 (one memo: the same values).
 * scratch: reusable ~34 KB memo owned by the engine, or NULL to allocate locally. */
static void race_dp3(const bgc_bearoff *t, int im, int io, race_memo *scratch, double out[3]) {
    race_memo *own = scratch ? NULL : malloc(sizeof(*own));
    race_memo *m = scratch ? scratch : own;
    double f[BO_R];
    if (!m) { out[0] = out[1] = out[2] = NAN; return; }
    memset(m->set, 0, sizeof(m->set));
    os_dist(t, t->f, im, f);
    hazards(f, m->h[0]);
    os_dist(t, t->f, io, f);
    hazards(f, m->h[1]);
    for (int c = 0; c < 3; c++) out[c] = race_W(m, 0, 0, 0, c);
    free(own);
}

/* bearoff._ts_wnd(ia, ib): window-free values, one dice pass over V with
   the legal plays of the parked one-sided board. plays: MAX_PLAYS. */
static void ts_wnd(const bgc_bearoff *t, int ia, int ib, Play *plays, double wnd[3]) {
    BoardState st;
    memset(&st, 0, sizeof st);
    for (int j = 0; j < 6; j++) st.points[j] = t->ts_counts[6 * ia + j];
    st.points[23] = -15;
    st.turn = WHITE;
    const int zero = t->ts_idx[0];
    const size_t vb = (size_t)ib * t->n_ts * 3;
    wnd[0] = wnd[1] = wnd[2] = 0.0;
    int k = 0;
    for (int d1 = 1; d1 <= 6; d1++) {
        for (int d2 = d1; d2 <= 6; d2++, k++) {
            const double pd = DP21[k];
            const int n = get_legal_plays(&st, d1, d2, plays, MAX_PLAYS);
            double m[3] = {INFINITY, INFINITY, INFINITY};
            int clears = 0;
            for (int i = 0; i < n; i++) {
                int c[6];
                for (int j = 0; j < 6; j++) {
                    const int q = plays[i].resulting_state.points[j];
                    c[j] = q > 0 ? q : 0;
                }
                const int s = t->ts_idx[bo_rank(t, c, t->ts_max)];
                if (s == zero) { clears = 1; break; }
                for (int q = 0; q < 3; q++) {
                    const double val = ldf(t->V, vb + (size_t)s * 3 + q);
                    if (val < m[q]) m[q] = val;
                }
            }
            if (clears) {
                wnd[0] += pd; wnd[1] += pd; wnd[2] += pd;
                continue;
            }
            wnd[PERSP_CENTERED] += pd * (-m[PERSP_CENTERED]);
            wnd[PERSP_MINE] += pd * (-m[PERSP_THEIRS]);
            wnd[PERSP_THEIRS] += pd * (-m[PERSP_MINE]);
        }
    }
}

enum { TIER_NONE = 0, TIER_TS = 1, TIER_HAZ = 2 };

/* bearoff._exact_tier: TS with (a, b) = TS rows of (me, opp); HAZ with
   (a, b) = one-sided rows; NONE. */
static int exact_tier(const bgc_bearoff *t, const bo_view *v, int *a, int *b) {
    if (!v->cls || v->off_me >= BO_N || v->off_opp >= BO_N) return TIER_NONE;
    if (sum6(v->me) <= t->ts_max && sum6(v->opp) <= t->ts_max) {
        *a = t->ts_idx[bo_rank(t, v->me, t->ts_max)];
        *b = t->ts_idx[bo_rank(t, v->opp, t->ts_max)];
        return TIER_TS;
    }
    if (v->off_me == 0 || v->off_opp == 0) return TIER_NONE;    /* gammons possible */
    *a = os_row(t, v->me);
    *b = os_row(t, v->opp);
    double s = 0.0;
    for (int r = 0; r < BO_R; r++) s += ldf(t->f, (size_t)*a * BO_R + r);
    return s < 0.5 ? TIER_NONE : TIER_HAZ;
}

static inline double ts_V(const bgc_bearoff *t, int a, int b, int c) {
    return ldf(t->V, ((size_t)a * t->n_ts + b) * 3 + c);
}

/* bearoff.ts_win_prob: 1 and *p, or 0 (None). */
static int ts_P(const bgc_bearoff *t, const bo_view *v, double *p) {
    if (!v->cls || sum6(v->me) > t->ts_max || sum6(v->opp) > t->ts_max) return 0;
    *p = ldf(t->P, (size_t)t->ts_idx[bo_rank(t, v->me, t->ts_max)] * t->n_ts
                   + t->ts_idx[bo_rank(t, v->opp, t->ts_max)]);
    return 1;
}

/* race_equity of a HAZ tier from its _race_dp values. */
static double haz_equity(const double dp[3], int persp, int fold) {
    const double nd = dp[persp];
    if (!(fold && persp != PERSP_THEIRS)) return nd;
    const double dt = 2.0 * dp[PERSP_THEIRS];
    const double cap = 1.0 < dt ? 1.0 : dt;
    return cap > nd ? cap : nd;
}

typedef struct { int a, b; double dp[3]; } haz_slot;

/* _race_dp values of one-sided rows (a, b) through a cache of HC_SLOTS
   (NaN in dp[0] on allocation failure, not cached). pmemo holds a lazily
   allocated reusable race_memo scratch buffer to avoid malloc/free per miss. */
static void haz_cached(haz_slot *hc, race_memo **pmemo, const bgc_bearoff *t,
                       int a, int b, double dp[3]) {
    haz_slot *h = &hc[((unsigned)a * 40503u + (unsigned)b) & (HC_SLOTS - 1)];
    if (h->a == a && h->b == b) {
        memcpy(dp, h->dp, sizeof h->dp);
        return;
    }
    if (pmemo && !*pmemo) {
        *pmemo = malloc(sizeof(**pmemo));
        if (!*pmemo) { dp[0] = dp[1] = dp[2] = NAN; return; }
    }
    race_dp3(t, a, b, pmemo ? *pmemo : NULL, dp);
    if (isnan(dp[0])) return;
    h->a = a;
    h->b = b;
    memcpy(h->dp, dp, sizeof h->dp);
}

/* ── the tables alone ──────────────────────────────────────────── */

static int bo_args_ok(const bgc_bearoff *t, const BoardState *s) {
    return t && s && (s->turn == WHITE || s->turn == BLACK);
}

int bgc_bo_exact_probs5(const bgc_bearoff *t, const BoardState *s, double p[5]) {
    if (!bo_args_ok(t, s) || !p) return -1;
    bo_view v;
    view_state(s, &v);
    if (!v.cls) return 0;
    exact_probs5(t, &v, p);
    return 1;
}

int bgc_bo_ts_win_prob(const bgc_bearoff *t, const BoardState *s, double *p) {
    if (!bo_args_ok(t, s) || !p) return -1;
    bo_view v;
    view_state(s, &v);
    return ts_P(t, &v, p);
}

/* (nd, dt) of a tier (_tier_cube_values). plays: ts_wnd scratch or NULL
   (allocated here). 0, -1 on allocation failure. */
static int tier_cube_values(const bgc_bearoff *t, int tier, int a, int b, int persp,
                            Play *plays, double *nd, double *dt) {
    double w[3];
    if (tier == TIER_TS) {
        Play *own = plays ? NULL : malloc(MAX_PLAYS * sizeof(Play));
        if (!plays && !own) return -1;
        ts_wnd(t, a, b, plays ? plays : own, w);
        free(own);
    } else {
        race_dp3(t, a, b, NULL, w);
        if (isnan(w[0])) return -1;
    }
    *nd = w[persp];
    *dt = 2.0 * w[PERSP_THEIRS];
    return 0;
}

int bgc_bo_race_cube_values(const bgc_bearoff *t, const BoardState *s, int persp,
                            double *nd, double *dt) {
    if (!bo_args_ok(t, s) || !nd || !dt || persp < 0 || persp > 2) return -1;
    bo_view v;
    view_state(s, &v);
    int a, b;
    const int tier = exact_tier(t, &v, &a, &b);
    if (tier == TIER_NONE) return 0;
    return tier_cube_values(t, tier, a, b, persp, NULL, nd, dt) ? -1 : 1;
}

int bgc_bo_race_equity(const bgc_bearoff *t, const BoardState *s, int persp, int fold,
                       double *out) {
    if (!bo_args_ok(t, s) || !out || persp < 0 || persp > 2) return -1;
    bo_view v;
    view_state(s, &v);
    int a, b;
    const int tier = exact_tier(t, &v, &a, &b);
    if (tier == TIER_NONE) return 0;
    const int f = fold && persp != PERSP_THEIRS;
    if (tier == TIER_TS && (f || persp == PERSP_THEIRS)) {
        *out = ts_V(t, a, b, persp);
        return 1;
    }
    double nd, dt;
    if (tier_cube_values(t, tier, a, b, persp, NULL, &nd, &dt)) return -1;
    if (f) {
        const double cap = 1.0 < dt ? 1.0 : dt;
        *out = cap > nd ? cap : nd;
    } else {
        *out = nd;
    }
    return 1;
}

/* ── the engine's state ────────────────────────────────────────── */

/* A leaf (successor row or terminal reply), the leaf player's view:
   value per branch, cubeless equity, the probabilities used. */
typedef struct { double v[2], sec, p[5]; } leaf;

struct bgc_jan {
    double x;
    int board_sanity;
    const bgc_bearoff *bo;          /* NULL: bearoff_exact off */
    leaf *lf;                       /* per batch row */
    int cap_lf;
    int *nn_map;                    /* compacted NN row -> original row/candidate index */
    int cap_nn;
    int *slot_cand;                 /* 1-ply batch slot -> candidate index, MAX_PLAYS */
    leaf *c0;                       /* 0-ply leaves of the candidates, MAX_PLAYS */
    unsigned char *ex0;             /* candidate is exact (terminal, table tier) */
    double *sc, *ss;                /* 1-ply (score, sec) per candidate */
    Play *tsplays;                  /* ts_wnd scratch, MAX_PLAYS, lazily */
    race_memo *rmemo;               /* race_dp3 scratch (~34 KB), lazily */
    haz_slot hc[HC_SLOTS];          /* _race_dp cache by one-sided rows */
};

struct bgc_jan *bgc_i_jan_new(void) {
    struct bgc_jan *j = calloc(1, sizeof(*j));
    if (!j) return NULL;
    j->x = JAN_DEFAULT_X;
    j->board_sanity = 1;
    j->c0 = malloc(MAX_PLAYS * sizeof(leaf));
    j->ex0 = malloc(MAX_PLAYS);
    j->sc = malloc(MAX_PLAYS * sizeof(double));
    j->ss = malloc(MAX_PLAYS * sizeof(double));
    j->slot_cand = malloc(MAX_PLAYS * sizeof(int));
    for (int i = 0; i < HC_SLOTS; i++) j->hc[i].a = -1;
    if (!j->c0 || !j->ex0 || !j->sc || !j->ss || !j->slot_cand) {
        bgc_i_jan_free(j);
        return NULL;
    }
    return j;
}

void bgc_i_jan_free(struct bgc_jan *j) {
    if (!j) return;
    free(j->lf); free(j->nn_map); free(j->slot_cand);
    free(j->c0); free(j->ex0); free(j->sc); free(j->ss);
    free(j->tsplays); free(j->rmemo);
    free(j);
}

int bgc_set_jan(bgc_engine *e, const bgc_jan_opts *o) {
    if (!e || bgc_kind(e) != BGC_KIND_PROB5JAN) return -1;
    struct bgc_jan *j = bgc_i_jan(e);
    const double x = o ? o->x : JAN_DEFAULT_X;
    if (!isfinite(x)) return -1;
    j->x = x;
    j->board_sanity = o ? o->board_sanity != 0 : 1;
    return 0;
}

int bgc_set_bearoff(bgc_engine *e, const bgc_bearoff *t) {
    if (e && bgc_kind(e) == BGC_KIND_CUBEFUL) return bgc_i_cubeful_set_bearoff(e, t);
    if (!e || bgc_kind(e) != BGC_KIND_PROB5JAN) return -1;
    bgc_i_jan(e)->bo = t;
    return 0;
}

/* _race_dp values of one-sided rows (a, b), cached. */
static void haz_dp(struct bgc_jan *j, int a, int b, double dp[3]) {
    haz_cached(j->hc, &j->rmemo, j->bo, a, b, dp);
}

/* Branch cubes: the leaf player's cube perspective, jacoby and whether
   gammons count, per root cube state. */
typedef struct { int n, persp[2], jac[2], gc[2]; } branches;

static void branch_set(branches *br, int b, const bgc_cube *c, int leaf_player) {
    br->persp[b] = cube_persp(c->owner, leaf_player);
    br->jac[b] = c->jacoby != 0;
    br->gc[b] = gammons_count(c);
}

/* MatchState.after_take(doubler). */
static bgc_cube after_take(const bgc_cube *c, int doubler) {
    bgc_cube t = *c;
    t.owner = (1 - doubler) + 1;
    t.value = c->value * 2;
    return t;
}

/* The terminal leaf: the player on roll there lost result r. */
static void leaf_terminal(const branches *br, int r, leaf *L) {
    L->p[0] = L->p[1] = L->p[2] = 0.0;
    L->p[3] = r >= 2 ? 1.0 : 0.0;
    L->p[4] = r >= 3 ? 1.0 : 0.0;
    for (int b = 0; b < br->n; b++) L->v[b] = -(br->gc[b] ? (double)r : 1.0);
    L->sec = bgc_jan_cubeless_equity(L->p);
}

/* The net's probabilities of a row: prob5_impossible_mask zeroing (when
   board_sanity), the prob5 clamps, widened to double. */
static void row_probs(const struct bgc_jan *j, const float *x, const float *y, double p[5]) {
    float q[5], c[5];
    memcpy(q, y, sizeof q);
    if (j->board_sanity) {
        unsigned char m[4];
        if (prob5_impossible_mask(x, 1, m))
            for (int k = 0; k < 4; k++) if (m[k]) q[1 + k] = 0.0f;
    }
    bgc_i_prob5_clamp(q, c);
    for (int k = 0; k < 5; k++) p[k] = (double)c[k];
}

static void row_probs_state(const struct bgc_jan *j, const BoardState *s,
                            const float *y, double p[5]) {
    float q[5], c[5];
    memcpy(q, y, sizeof q);
    if (j->board_sanity) {
        unsigned char m[4];
        if (prob5_impossible_state(s, m))
            for (int k = 0; k < 4; k++) if (m[k]) q[1 + k] = 0.0f;
    }
    bgc_i_prob5_clamp(q, c);
    for (int k = 0; k < 5; k++) p[k] = (double)c[k];
}

/* Fill leaf L for a bearoff-class view v (no NN forward needed). Returns 1
   for an exact table tier (unexpanded at 1-ply), 0 for gammonish bearoff. */
static int bearoff_view_leaf(struct bgc_jan *j, const branches *br, const bo_view *v, leaf *L) {
    const bgc_bearoff *t = j->bo;
    int a, b, exact = 0;
    const int tier = exact_tier(t, v, &a, &b);
    if (tier == TIER_TS) {
        for (int k = 0; k < br->n; k++) L->v[k] = ts_V(t, a, b, br->persp[k]);
        L->p[0] = ldf(t->P, (size_t)a * t->n_ts + b);
        exact = 1;
    } else if (tier == TIER_HAZ) {
        double dp[3], ep[5];
        haz_dp(j, a, b, dp);
        for (int k = 0; k < br->n; k++) L->v[k] = haz_equity(dp, br->persp[k], 1);
        exact_probs5(t, v, ep);
        L->p[0] = ep[0];
        exact = 1;
    } else {
        exact_probs5(t, v, L->p);
    }
    if (exact) {
        L->p[1] = L->p[2] = L->p[3] = L->p[4] = 0.0;
    } else {
        for (int k = 0; k < br->n; k++)
            L->v[k] = bgc_jan_equity_folded(L->p, br->persp[k], j->x, br->jac[k]);
    }
    L->sec = bgc_jan_cubeless_equity(L->p);
    return exact;
}

static void nn_leaf_from_probs(const struct bgc_jan *j, const branches *br, leaf *L) {
    for (int k = 0; k < br->n; k++)
        L->v[k] = bgc_jan_equity_folded(L->p, br->persp[k], j->x, br->jac[k]);
    L->sec = bgc_jan_cubeless_equity(L->p);
}

static int ensure_lf(struct bgc_jan *j, int n) {
    if (n <= j->cap_lf) return 0;
    int cap = j->cap_lf ? j->cap_lf : 4096;
    while (cap < n) cap *= 2;
    leaf *l = realloc(j->lf, (size_t)cap * sizeof(leaf));
    if (!l) return -1;
    j->lf = l;
    j->cap_lf = cap;
    return 0;
}

static int ensure_nn_map(struct bgc_jan *j, int n) {
    if (n <= j->cap_nn) return 0;
    int cap = j->cap_nn ? j->cap_nn : 4096;
    while (cap < n) cap *= 2;
    int *m = realloc(j->nn_map, (size_t)cap * sizeof(int));
    if (!m) return -1;
    j->nn_map = m;
    j->cap_nn = cap;
    return 0;
}

/* Evaluate rows [0, nrow) into j->lf[0..nrow), skipping NN forward on all
   bearoff-class rows when j->bo is attached. succ_parent (nullable) enables
   forward_succ for single-position expansions. */
static int eval_jan_rows(bgc_engine *e, struct bgc_jan *j, const branches *br,
                         int nrow, const BoardState *succ_parent) {
    if (ensure_lf(j, nrow)) return -1;
    if (nrow <= 0) return 0;
    bgc_batch bt;
    bgc_i_batch(e, &bt);
    if (!j->bo) {
        if (succ_parent) bgc_i_forward_succ(e, 0, nrow, succ_parent, 0, 0);
        else bgc_i_forward(e, 0, nrow);
        bgc_i_batch(e, &bt);
        for (int r = 0; r < nrow; r++) {
            row_probs(j, bt.x + (size_t)r * bt.ldx, bt.y + (size_t)r * bt.out_dim, j->lf[r].p);
            nn_leaf_from_probs(j, br, &j->lf[r]);
        }
        return 0;
    }
    if (ensure_nn_map(j, nrow)) return -1;
    int nn_n = 0;
    for (int r = 0; r < nrow; r++) {
        const float *xr = bt.x + (size_t)r * bt.ldx;
        bo_view v;
        view_row(xr, &v);
        if (v.cls) {
            bearoff_view_leaf(j, br, &v, &j->lf[r]);
        } else {
            j->nn_map[nn_n] = r;
            if (nn_n != r) {
                memcpy(bt.x + (size_t)nn_n * bt.ldx, xr, BGC_NB * sizeof(float));
            }
            nn_n++;
        }
    }
    if (nn_n > 0) {
        if (succ_parent) bgc_i_forward_succ(e, 0, nn_n, succ_parent, 0, 0);
        else bgc_i_forward(e, 0, nn_n);
        bgc_i_batch(e, &bt);
        for (int k = 0; k < nn_n; k++) {
            leaf *L = &j->lf[j->nn_map[k]];
            row_probs(j, bt.x + (size_t)k * bt.ldx, bt.y + (size_t)k * bt.out_dim, L->p);
            nn_leaf_from_probs(j, br, L);
        }
    }
    return 0;
}

/* _pick's order: (value, sec) compared in float32, lexicographic; the
   first of equals. Returns 1 when (v, s) beats the best so far. */
static inline int pick_better(double v, double s, int have, float *bv, float *bs) {
    const float fv = (float)v, fs = (float)s;
    if (have && !(fv < *bv || (fv == *bv && fs < *bs))) return 0;
    *bv = fv;
    *bs = fs;
    return 1;
}

/* Reduce one expanded slot over all 21 dice outcomes. */
static void reduce_jan_slot(const struct bgc_jan *j, const bgc_batch *bt, int slot,
                            const branches *br, double v[2], double *sec) {
    const int *doff = bt->cdoff + (size_t)slot * 22;
    const int nb = br->n;
    double acc[2] = {0.0, 0.0}, pacc[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
    int k = 0;
    for (int d1 = 1; d1 <= 6; d1++) {
        for (int d2 = d1; d2 <= 6; d2++, k++) {
            const double w = d1 == d2 ? 1.0 : 2.0;
            for (int b = 0; b < nb; b++) {
                leaf best = {{0.0, 0.0}, 0.0, {0.0}}, t;
                float bv = 0.0f, bs = 0.0f;
                int have = 0;
                for (int r = doff[k]; r < doff[k + 1]; r++) {
                    const leaf *L;
                    if (bt->rep_row[r] >= 0) {
                        L = &j->lf[bt->rep_row[r]];
                    } else {
                        leaf_terminal(br, bt->rep_gr[r], &t);
                        L = &t;
                    }
                    if (pick_better(L->v[b], L->sec, have, &bv, &bs)) { best = *L; have = 1; }
                }
                acc[b] += w * best.v[b];
                if (b == 0)
                    for (int c = 0; c < 5; c++) pacc[c] += w * best.p[c];
            }
        }
    }
    for (int b = 0; b < nb; b++) v[b] = -acc[b] / 36.0;
    double p[5], rp[5];
    for (int c = 0; c < 5; c++) p[c] = pacc[c] / 36.0;
    rp[0] = 1.0 - p[0];
    rp[1] = p[3];
    rp[2] = p[4];
    rp[3] = p[1];
    rp[4] = p[2];
    *sec = bgc_jan_cubeless_equity(rp);
}

/* _oneply(S, branch cubes) with S non-terminal: v[b] (roller's view, per
   unit cube) and the roller's cubeless equity of branch 0's averaged
   probabilities. 0, -1 on allocation failure. */
static int jan_oneply(bgc_engine *e, const BoardState *S, const bgc_cube *cube, int nb,
                      double v[2], double *sec) {
    struct bgc_jan *j = bgc_i_jan(e);
    const int roller = S->turn, leaf_player = 1 - roller;
    const bgc_cube taken = after_take(cube, roller);
    branches br;
    br.n = nb;
    branch_set(&br, 0, cube, leaf_player);
    if (nb > 1) branch_set(&br, 1, &taken, leaf_player);
    int nrow = 0, nrep = 0;
    if (bgc_i_expand21(e, S, 0, -1, &nrow, &nrep)) return -1;
    if (eval_jan_rows(e, j, &br, nrow, S)) return -1;
    bgc_batch bt;
    bgc_i_batch(e, &bt);
    reduce_jan_slot(j, &bt, 0, &br, v, sec);
    return 0;
}

/* _value_oneply(S, cube, fold=True): (value, sec), S->turn's view. */
static int jan_value_oneply(bgc_engine *e, const BoardState *S, const bgc_cube *cube,
                            double *val, double *sec) {
    double v[2];
    if (can_offer(cube->owner, S->turn)) {
        if (jan_oneply(e, S, cube, 2, v, sec)) return -1;
        *val = bgc_jan_fold(v[0], 2.0 * v[1]);
    } else {
        if (jan_oneply(e, S, cube, 1, v, sec)) return -1;
        *val = v[0];
    }
    return 0;
}

double bgc_i_jan_value1(bgc_engine *e, const BoardState *s, const bgc_cube *cube, int *err) {
    *err = 0;
    if (!cube || board_is_game_over(s)) return NAN;
    double v, sec;
    if (jan_value_oneply(e, s, cube, &v, &sec)) { *err = 1; return NAN; }
    return v;
}

/* Flush nslot batched 1-ply candidates in bgc_i_jan_choose. */
static int flush_jan_slots(bgc_engine *e, struct bgc_jan *j, int nslot, int nrow,
                           const branches *br, const BoardState *single_parent) {
    if (nslot == 0) return 0;
    if (eval_jan_rows(e, j, br, nrow, nslot == 1 ? single_parent : NULL)) return -1;
    bgc_batch bt;
    bgc_i_batch(e, &bt);
    for (int sl = 0; sl < nslot; sl++) {
        double v[2], sec;
        reduce_jan_slot(j, &bt, sl, br, v, &sec);
        const int cand = j->slot_cand[sl];
        j->sc[cand] = br->n == 2 ? bgc_jan_fold(v[0], 2.0 * v[1]) : v[0];
        j->ss[cand] = sec;
    }
    return 0;
}

/* choose_checker_action_cubeful over the n candidates in the batch's
   plays: 0-ply screen (opponent's view, folded; skips NN forward on terminal
   and bearoff-class candidates and uses integer BoardState directly), then
   at 1-ply batches non-exact candidates up to BGC_CHUNK. cscore = mover view
   = -value. Returns the pick, -2 on error. */
int bgc_i_jan_choose(bgc_engine *e, const BoardState *s, int n, const bgc_cube *cube,
                     int plies) {
    if (!cube) return -2;
    struct bgc_jan *j = bgc_i_jan(e);
    if (ensure_nn_map(j, n)) return -2;
    bgc_batch bt;
    bgc_i_batch(e, &bt);
    branches br;
    br.n = 1;
    branch_set(&br, 0, cube, 1 - s->turn);

    int nn_n = 0;
    for (int i = 0; i < n; i++) {
        const BoardState *rs = &bt.plays[i].resulting_state;
        if (board_is_game_over(rs)) {
            leaf_terminal(&br, bgc_i_game_result(rs), &j->c0[i]);
            j->ex0[i] = 1;
            continue;
        }
        if (j->bo) {
            bo_view v;
            view_state(rs, &v);
            if (v.cls) {
                j->ex0[i] = (unsigned char)bearoff_view_leaf(j, &br, &v, &j->c0[i]);
                continue;
            }
        }
        j->ex0[i] = 0;
        j->nn_map[nn_n] = i;
        bgc_i_encode_base(e, nn_n, rs);
        nn_n++;
    }
    if (nn_n > 0) {
        bgc_i_forward_succ(e, 0, nn_n, s, 0, 0);
        bgc_i_batch(e, &bt);
        for (int k = 0; k < nn_n; k++) {
            const int ci = j->nn_map[k];
            const BoardState *rs = &bt.plays[ci].resulting_state;
            row_probs_state(j, rs, bt.y + (size_t)k * bt.out_dim, j->c0[ci].p);
            nn_leaf_from_probs(j, &br, &j->c0[ci]);
        }
    }
    for (int i = 0; i < n; i++) {
        j->sc[i] = j->c0[i].v[0];
        j->ss[i] = j->c0[i].sec;
    }

    if (plies == 1 && n > 1) {
        const int roller = 1 - s->turn;
        const int nb = can_offer(cube->owner, roller) ? 2 : 1;
        const bgc_cube taken = after_take(cube, roller);
        branches br1;
        br1.n = nb;
        branch_set(&br1, 0, cube, s->turn);
        if (nb > 1) branch_set(&br1, 1, &taken, s->turn);

        int nslot = 0, nrow = 0, nrep = 0;
        BoardState single_parent;
        for (int i = 0; i < n; i++) {
            if (j->ex0[i]) continue;
            const BoardState S = bt.plays[i].resulting_state;
            if (nslot == 0) single_parent = S;
            j->slot_cand[nslot] = i;
            if (bgc_i_expand21(e, &S, nslot, -1, &nrow, &nrep)) return -2;
            nslot++;
            if (nrow >= BGC_CHUNK) {
                if (flush_jan_slots(e, j, nslot, nrow, &br1, &single_parent)) return -2;
                nslot = nrow = nrep = 0;
            }
        }
        if (flush_jan_slots(e, j, nslot, nrow, &br1, &single_parent)) return -2;
        bgc_i_batch(e, &bt);
    }

    int best = 0;
    float bv = 0.0f, bs = 0.0f;
    for (int i = 0; i < n; i++) {
        if (pick_better(j->sc[i], j->ss[i], i > 0, &bv, &bs)) best = i;
        bt.cscore[i] = -j->sc[i];
    }
    return best;
}

/* The root's net probabilities (plain forward of row 0, integer sanity check). */
static void root_probs(bgc_engine *e, const BoardState *s, double p[5]) {
    bgc_i_encode_base(e, 0, s);
    bgc_i_forward(e, 0, 1);
    bgc_batch bt;
    bgc_i_batch(e, &bt);
    row_probs_state(bgc_i_jan(e), s, bt.y, p);
}

/* _cube_values at plies (0: _static_cube): (nd, dt) of s->turn. 0, -1
   on allocation failure. */
static int jan_cube_values(bgc_engine *e, const BoardState *s, const bgc_cube *cube,
                           int plies, double *nd, double *dt) {
    struct bgc_jan *j = bgc_i_jan(e);
    const int persp = cube_persp(cube->owner, s->turn);
    double p[5];
    int have_p = 0;
    if (j->bo) {
        bo_view v;
        view_state(s, &v);
        if (v.cls) {
            int a, b;
            const int tier = exact_tier(j->bo, &v, &a, &b);
            if (tier == TIER_TS) {
                if (!j->tsplays && !(j->tsplays = malloc(MAX_PLAYS * sizeof(Play)))) return -1;
                return tier_cube_values(j->bo, tier, a, b, persp, j->tsplays, nd, dt);
            }
            if (tier == TIER_HAZ) {
                double dp[3];
                haz_dp(j, a, b, dp);
                if (isnan(dp[0])) return -1;
                *nd = dp[persp];
                *dt = 2.0 * dp[PERSP_THEIRS];
                return 0;
            }
            if (plies == 0) { exact_probs5(j->bo, &v, p); have_p = 1; }
        }
    }
    if (plies == 1) {
        double v[2], sec;
        if (jan_oneply(e, s, cube, 2, v, &sec)) return -1;
        *nd = v[0];
        *dt = 2.0 * v[1];
        return 0;
    }
    if (!have_p) root_probs(e, s, p);
    if (persp == PERSP_CENTERED || persp == PERSP_MINE) {
        double theirs;
        jan_equity_pair(p, persp, j->x, cube->jacoby, nd, &theirs);
        *dt = 2.0 * theirs;
    } else {
        *nd = bgc_jan_equity(p, persp, j->x, cube->jacoby);
        *dt = 2.0 * (*nd);
    }
    return 0;
}

float bgc_i_jan_value(bgc_engine *e, const BoardState *s, const bgc_cube *cube) {
    double nd, dt;
    if (!cube || jan_cube_values(e, s, cube, 0, &nd, &dt)) return NAN;
    return (float)nd;
}

int bgc_i_jan_value_prob5(bgc_engine *e, const BoardState *s, float probs[5], float *eq) {
    bgc_i_encode_base(e, 0, s);
    bgc_i_forward(e, 0, 1);
    bgc_batch bt;
    bgc_i_batch(e, &bt);
    float q[5], c[5];
    memcpy(q, bt.y, sizeof q);
    if (bgc_i_jan(e)->board_sanity) {
        unsigned char m[4];
        if (prob5_impossible_state(s, m))
            for (int k = 0; k < 4; k++) if (m[k]) q[1 + k] = 0.0f;
    }
    const float v = bgc_i_prob5_clamp(q, c);
    if (probs) memcpy(probs, c, sizeof c);
    if (eq) *eq = v;
    return 0;
}

int bgc_i_jan_offer(bgc_engine *e, const BoardState *s, const bgc_cube *cube, int plies,
                    bgc_cube_eval *out) {
    if (!cube || (plies != 0 && plies != 1)) return -1;
    const int persp = cube_persp(cube->owner, s->turn);
    if (persp == PERSP_THEIRS) return 0;
    double nd, dt;
    if (jan_cube_values(e, s, cube, plies, &nd, &dt)) return -1;
    int take;
    const int dbl = bgc_jan_money_cube_action(nd, dt, persp, cube->jacoby, &take);
    if (out) { out->v_no_double = (float)nd; out->v_double_take = (float)dt; out->take = take; }
    return dbl;
}

int bgc_i_jan_respond(bgc_engine *e, const BoardState *s, const bgc_cube *cube, int plies,
                      const bgc_cube_eval *hint) {
    if (!cube || (plies != 0 && plies != 1)) return -1;
    if (hint && hint->plies == plies && !isnan(hint->v_double_take)) return hint->take != 0;
    double nd, dt;
    if (jan_cube_values(e, s, cube, plies, &nd, &dt)) return -1;
    return dt <= 1.0;
}

/* ── CUBEFUL bearoff routing (puretd.c; bearoff_td.BearoffTDAgent) ── */

struct bgc_boroute {
    const bgc_bearoff *t;
    int hazard;                     /* route the hazard tier too (_exact_tier) */
    Play *tsplays;                  /* ts_wnd scratch, MAX_PLAYS, lazily */
    race_memo *rmemo;               /* race_dp3 scratch (~34 KB), lazily */
    haz_slot hc[HC_SLOTS];          /* _race_dp cache by one-sided rows */
};

struct bgc_boroute *bgc_i_bo_new(const bgc_bearoff *t, int hazard) {
    struct bgc_boroute *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    r->t = t;
    r->hazard = hazard != 0;
    for (int i = 0; i < HC_SLOTS; i++) r->hc[i].a = -1;
    return r;
}

void bgc_i_bo_free(struct bgc_boroute *r) {
    if (!r) return;
    free(r->tsplays);
    free(r->rmemo);
    free(r);
}

void bgc_i_bo_set_hazard(struct bgc_boroute *r, int hazard) { r->hazard = hazard != 0; }

/* bearoff.may_reach_bearoff: pips outside home (19 a bar checker) within
   one move for the player on roll, and within one more (plies >= 2) or
   none for the other. */
int bgc_i_bo_may_reach(const BoardState *s, int plies) {
    int out[2];
    for (int p = 0; p < 2; p++) {
        int n = 19 * s->bar[p];
        for (int i = 0; i < 24; i++) {
            const int v = s->points[i];
            if (p == WHITE && v > 0 && i >= 6) n += v * (i - 6 + 1);
            else if (p == BLACK && v < 0 && i < 18) n += -v * (18 - i);
        }
        out[p] = n;
    }
    return out[s->turn] <= 24 && out[1 - s->turn] <= (plies >= 2 ? 24 : 0);
}

/* _exact_tier of a view under r's tiers. */
static int route_tier(const struct bgc_boroute *r, const bo_view *v, int *a, int *b) {
    const int tier = exact_tier(r->t, v, a, b);
    return tier == TIER_HAZ && !r->hazard ? TIER_NONE : tier;
}

/* race_equity(., c, with_own_fold=True) for c = 0..2 of a view. */
static int folded_view(struct bgc_boroute *r, const bo_view *v, double out[3]) {
    if (!v->cls) return 0;
    int a, b;
    const int tier = route_tier(r, v, &a, &b);
    if (tier == TIER_NONE) return 0;
    if (tier == TIER_TS) {                  /* V is the fold (build_ts_table) */
        for (int c = 0; c < 3; c++) out[c] = ts_V(r->t, a, b, c);
        return 1;
    }
    double dp[3];
    haz_cached(r->hc, &r->rmemo, r->t, a, b, dp);
    if (isnan(dp[0])) return -1;
    for (int c = 0; c < 3; c++) out[c] = haz_equity(dp, c, 1);
    return 1;
}

int bgc_i_bo_folded(struct bgc_boroute *r, const BoardState *s, double v[3]) {
    bo_view w;
    view_state(s, &w);
    return folded_view(r, &w, v);
}

int bgc_i_bo_folded_row(struct bgc_boroute *r, const float *row, double v[3]) {
    bo_view w;
    view_row(row, &w);
    return folded_view(r, &w, v);
}

int bgc_i_bo_cube(struct bgc_boroute *r, const BoardState *s, int persp, double *nd,
                  double *dt) {
    bo_view v;
    view_state(s, &v);
    if (!v.cls) return 0;
    int a, b;
    const int tier = route_tier(r, &v, &a, &b);
    if (tier == TIER_NONE) return 0;
    if (tier == TIER_TS) {
        if (!r->tsplays && !(r->tsplays = malloc(MAX_PLAYS * sizeof(Play)))) return -1;
        return tier_cube_values(r->t, tier, a, b, persp, r->tsplays, nd, dt) ? -1 : 1;
    }
    double dp[3];
    haz_cached(r->hc, &r->rmemo, r->t, a, b, dp);
    if (isnan(dp[0])) return -1;
    *nd = dp[persp];
    *dt = 2.0 * dp[PERSP_THEIRS];
    return 1;
}
