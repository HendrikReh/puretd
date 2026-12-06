/*
 * backend_neon.c -- Apple Silicon / AArch64 NEON sparse k-list backend,
 * backed by rust/puretd-nn via rust/puretd-capi-neon staticlib.
 *
 * Strictly row-exact (0-ULP batch-invariant) so cross-roll dedup in
 * puretd.c stays enabled.
 */

#include "puretd_backend.h"

#include <stddef.h>

extern struct bgc_backend *puretd_neon_backend_create(
    int num_hidden,
    int input_size,
    int activation,
    int output_mode,
    const int *layer_in,
    const int *layer_out,
    const float *const *weights,
    const float *const *biases);

extern void puretd_neon_backend_destroy(struct bgc_backend *b);

extern void puretd_neon_backend_forward(
    struct bgc_backend *b,
    const float *x,
    int ldx,
    int n,
    float *out);

extern const char *puretd_neon_backend_describe(const struct bgc_backend *b);

bgc_backend *bgc_backend_create(const NNModel *m) {
    if (!m) return NULL;
    return puretd_neon_backend_create(
        m->num_hidden,
        m->input_size,
        m->activation,
        m->output_mode,
        m->layer_in,
        m->layer_out,
        (const float *const *)m->weight,
        (const float *const *)m->bias);
}

void bgc_backend_destroy(bgc_backend *b) {
    puretd_neon_backend_destroy(b);
}

void bgc_backend_forward(bgc_backend *b, const float *x, int ldx, int n,
                         float *out) {
    puretd_neon_backend_forward(b, x, ldx, n, out);
}

void bgc_backend_forward_delta(bgc_backend *b, const float *parent,
                               const float *x, int ldx, int n, float *out) {
    (void)parent;
    puretd_neon_backend_forward(b, x, ldx, n, out);
}

int bgc_backend_row_exact(void) {
    return 1;
}

const char *bgc_backend_name(void) {
    return "neon";
}

const char *bgc_backend_describe(const bgc_backend *b) {
    return puretd_neon_backend_describe(b);
}
