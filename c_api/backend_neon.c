/*
 * backend_neon.c -- Apple Silicon / AArch64 NEON sparse k-list backend,
 * backed by rust/puretd-nn via rust/puretd-capi-neon staticlib.
 *
 * Strictly row-exact (0-ULP batch-invariant) so cross-roll dedup in
 * puretd.c stays enabled.
 */

#include "puretd_backend.h"

#include <stddef.h>

extern struct bgc_backend *puretd_neon_backend_create_from_memory(
    int num_hidden,
    int input_size,
    int activation,
    int output_mode,
    const int *layer_in,
    const int *layer_out,
    const float *const *weights,
    const float *const *biases,
    uint64_t version_id);

extern int puretd_neon_backend_reload(
    struct bgc_backend *b,
    int num_hidden,
    int input_size,
    int activation,
    int output_mode,
    const int *layer_in,
    const int *layer_out,
    const float *const *weights,
    const float *const *biases,
    uint64_t version_id);

extern int puretd_neon_backend_reload_version(
    struct bgc_backend *b,
    uint64_t version_id);

extern int puretd_neon_backend_prewarm(
    int num_hidden,
    int input_size,
    int activation,
    int output_mode,
    const int *layer_in,
    const int *layer_out,
    const float *const *weights,
    const float *const *biases,
    uint64_t version_id);

extern void puretd_neon_backend_destroy(struct bgc_backend *b);

extern void puretd_neon_backend_forward(
    struct bgc_backend *b,
    const float *x,
    int ldx,
    int n,
    float *out);

extern int puretd_neon_backend_forward_cubeful2(
    struct bgc_backend *b,
    const float *x_base,
    int ldx,
    int n,
    int persp0,
    int ica0,
    int persp1,
    int ica1,
    float *out0,
    float *out1);

extern const char *puretd_neon_backend_describe(const struct bgc_backend *b);

bgc_backend *bgc_backend_create_versioned(const NNModel *m, uint64_t version_id) {
    if (!m) return NULL;
    return puretd_neon_backend_create_from_memory(
        m->num_hidden,
        m->input_size,
        m->activation,
        m->output_mode,
        m->layer_in,
        m->layer_out,
        (const float *const *)m->weight,
        (const float *const *)m->bias,
        version_id);
}

bgc_backend *bgc_backend_create(const NNModel *m) {
    return bgc_backend_create_versioned(m, 0);
}

int bgc_backend_reload(bgc_backend **bp, const NNModel *m, uint64_t version_id) {
    if (!bp || !*bp || !m) return -1;
    return puretd_neon_backend_reload(
        *bp,
        m->num_hidden,
        m->input_size,
        m->activation,
        m->output_mode,
        m->layer_in,
        m->layer_out,
        (const float *const *)m->weight,
        (const float *const *)m->bias,
        version_id);
}

int bgc_backend_reload_version(bgc_backend *b, uint64_t version_id) {
    if (!b || version_id == 0) return -1;
    return puretd_neon_backend_reload_version(b, version_id);
}

int bgc_backend_prewarm(const NNModel *m, uint64_t version_id) {
    if (!m || version_id == 0) return -1;
    return puretd_neon_backend_prewarm(
        m->num_hidden,
        m->input_size,
        m->activation,
        m->output_mode,
        m->layer_in,
        m->layer_out,
        (const float *const *)m->weight,
        (const float *const *)m->bias,
        version_id);
}

void bgc_backend_destroy(bgc_backend *b) {
    puretd_neon_backend_destroy(b);
}

void bgc_backend_forward(bgc_backend *b, const float *x, int ldx, int n,
                         float *out) {
    puretd_neon_backend_forward(b, x, ldx, n, out);
}

int bgc_backend_forward_cubeful2(bgc_backend *b, const float *x_base, int ldx, int n,
                                 int persp0, int ica0, int persp1, int ica1,
                                 float *out0, float *out1) {
    return puretd_neon_backend_forward_cubeful2(
        b, x_base, ldx, n, persp0, ica0, persp1, ica1, out0, out1);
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
