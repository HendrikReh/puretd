/*
 * janowski_no_oracle_stubs.c -- Unreachable link stubs for default builds.
 *
 * c_api/puretd_janowski.c combines two halves in one translation unit:
 *   1. Standalone Janowski equity math + bearoff table/routing functions
 *      (bgc_jan_*, bgc_bearoff_*, bgc_bo_*, bgc_i_bo_*), which depend ONLY
 *      on c_engine/bg_engine.c and libc/libm.
 *   2. PROB5JAN engine integration (bgc_i_jan_*, bgc_set_jan, bgc_set_bearoff),
 *      which calls internal hooks in c_api/puretd.c.
 *
 * When puretd-sys is built WITHOUT the `oracle` feature, we compile only
 * bg_engine.c and puretd_janowski.c (no puretd.c, puretd_collect.c,
 * backend_ref.c, or nn_eval.c), and none of the engine-hook functions are
 * bound or reachable from Rust. These aborting stubs satisfy the linker for
 * the unreferenced engine-hook half of puretd_janowski.o.
 *
 * When `oracle` IS enabled, this file is NOT compiled; puretd.c provides
 * the real definitions.
 */

#include <stdlib.h>

#include "puretd.h"
#include "puretd_internal.h"

int bgc_kind(const bgc_engine *e) {
    (void)e;
    abort();
}

int bgc_i_game_result(const BoardState *s) {
    (void)s;
    abort();
}

void bgc_i_batch(bgc_engine *e, bgc_batch *b) {
    (void)e;
    (void)b;
    abort();
}

int bgc_i_expand21(bgc_engine *e, const BoardState *X, int slot, int keep,
                   int *nrow, int *nrep) {
    (void)e;
    (void)X;
    (void)slot;
    (void)keep;
    (void)nrow;
    (void)nrep;
    abort();
}

void bgc_i_encode_base(bgc_engine *e, int r, const BoardState *s) {
    (void)e;
    (void)r;
    (void)s;
    abort();
}

void bgc_i_forward(bgc_engine *e, int r0, int n) {
    (void)e;
    (void)r0;
    (void)n;
    abort();
}

void bgc_i_forward_succ(bgc_engine *e, int r0, int n, const BoardState *X,
                        int persp, int ica) {
    (void)e;
    (void)r0;
    (void)n;
    (void)X;
    (void)persp;
    (void)ica;
    abort();
}

float bgc_i_prob5_clamp(const float in[5], float out[5]) {
    (void)in;
    (void)out;
    abort();
}

struct bgc_jan *bgc_i_jan(bgc_engine *e) {
    (void)e;
    abort();
}

int bgc_i_cubeful_set_bearoff(bgc_engine *e, const bgc_bearoff *t) {
    (void)e;
    (void)t;
    abort();
}
