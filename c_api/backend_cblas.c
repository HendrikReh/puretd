/*
 * backend_cblas.c -- CBLAS forward backend (Apple Accelerate AMX on macOS,
 * OpenBLAS on Linux).
 *
 * Per layer: out[n x R] = x[n x C] . W^T via cblas_sgemm (W is [R x C]
 * row-major, so B = W with Trans), then a fused bias + activation pass.
 * Batches of at most GEMV_MAX rows go row by row through cblas_sgemv.
 *
 * Multi-threading & L2 sharing:
 *   - On macOS Accelerate, BLASSetThreading(BLAS_THREADING_SINGLE_THREADED)
 *     is called once on init so multi-threaded workers never oversubscribe
 *     AMX/BLAS threads. On OpenBLAS, openblas_set_num_threads(1) is called.
 *   - Layer weights and biases are stored in a mutex-protected, refcounted
 *     immutable cache keyed by version_id (when > 0) or 128-bit exact fp32
 *     content hash (when == 0), so N worker threads share ONE read-only
 *     copy of weights in Apple Silicon's shared L2 cache.
 *   - bgc_backend_reload swaps the shared weight reference in-place and
 *     reuses per-instance scratch buffers whenever layer widths fit.
 */

#include "puretd_backend.h"

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef BGBOT_APPLE_ACCELERATE
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#define CBLAS_ROW_MAJOR CblasRowMajor
#define CBLAS_NO_TRANS  CblasNoTrans
#define CBLAS_TRANS     CblasTrans
#define GEMV_MAX 4              /* Accelerate AMX sgemm is fast even at small n */
#define CHUNK    2048           /* large chunks let lockstep batched 0-ply run in 1 sgemm */
#define ROW_PAD  1              /* Accelerate handles arbitrary M without row padding */
#else
/* CBLAS prototypes declared here so no cblas.h is needed (any LP64
 * CBLAS with standard symbol names links). */
#define CBLAS_ROW_MAJOR 101
#define CBLAS_NO_TRANS  111
#define CBLAS_TRANS     112
extern void cblas_sgemm(int order, int ta, int tb, int m, int n, int k,
                        float alpha, const float *a, int lda,
                        const float *b, int ldb, float beta, float *c, int ldc);
extern void cblas_sgemv(int order, int ta, int m, int n, float alpha,
                        const float *a, int lda, const float *x, int incx,
                        float beta, float *y, int incy);

/* OpenBLAS extensions: weak, absent in other CBLAS libraries. */
extern void openblas_set_num_threads(int n) __attribute__((weak));
extern int openblas_get_num_threads(void) __attribute__((weak));
extern char *openblas_get_config(void) __attribute__((weak));
extern char *openblas_get_corename(void) __attribute__((weak));

#define GEMV_MAX 6              /* n <= this: per-row sgemv */
#define CHUNK    512            /* rows per sgemm pass, a multiple of ROW_PAD */
#define ROW_PAD  4
#endif

/* ── Shared immutable refcounted weight cache ──────────────────────── */

typedef struct cblas_weights {
    int refcount;
    uint64_t version_id;        /* >0: fast key; 0: content-hashed */
    uint64_t hash_lo;
    uint64_t hash_hi;
    int num_hidden;
    int input_size;
    int activation;
    int output_mode;
    int out_dim;
    int max_dim;
    int layer_in[NN_MAX_LAYERS + 1];
    int layer_out[NN_MAX_LAYERS + 1];
    float *weight[NN_MAX_LAYERS + 1];   /* [out x in] row-major, 64-byte aligned */
    float *bias[NN_MAX_LAYERS + 1];
    struct cblas_weights *next;
} cblas_weights;

static pthread_mutex_t g_wcache_mu = PTHREAD_MUTEX_INITIALIZER;
static cblas_weights *g_wcache_head = NULL;
static pthread_once_t g_blas_init_once = PTHREAD_ONCE_INIT;

static void init_blas_threading_once(void) {
#ifdef BGBOT_APPLE_ACCELERATE
    BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
#else
    if (openblas_set_num_threads &&
        !(openblas_get_num_threads && openblas_get_num_threads() == 1))
        openblas_set_num_threads(1);
#endif
}

static float *alloc_f(size_t n) {
    size_t bytes = (n * sizeof(float) + 63) & ~(size_t)63;
    return aligned_alloc(64, bytes ? bytes : 64);
}

static inline void mix_u64(uint64_t *h1, uint64_t *h2, uint64_t v) {
    *h1 ^= v;
    *h1 *= 0x100000001b3ULL;
    uint64_t z = *h2 + (v ^ 0xbf58476d1ce4e5b9ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    *h2 = z ^ (z >> 31);
}

static void hash_model(const NNModel *m, uint64_t *out_lo, uint64_t *out_hi) {
    uint64_t h1 = 0xcbf29ce484222325ULL;
    uint64_t h2 = 0x9e3779b97f4a7c15ULL;
    mix_u64(&h1, &h2, (uint64_t)m->input_size);
    mix_u64(&h1, &h2, (uint64_t)m->activation);
    mix_u64(&h1, &h2, (uint64_t)m->output_mode);
    const int total = m->num_hidden + 1;
    for (int L = 0; L < total; L++) {
        mix_u64(&h1, &h2, (uint64_t)m->layer_in[L]);
        mix_u64(&h1, &h2, (uint64_t)m->layer_out[L]);
        const size_t nw = (size_t)m->layer_out[L] * (size_t)m->layer_in[L];
        const size_t nb = (size_t)m->layer_out[L];
        for (size_t i = 0; i < nw; i++) {
            uint32_t bits;
            memcpy(&bits, &m->weight[L][i], sizeof bits);
            mix_u64(&h1, &h2, (uint64_t)bits);
        }
        for (size_t i = 0; i < nb; i++) {
            uint32_t bits;
            memcpy(&bits, &m->bias[L][i], sizeof bits);
            mix_u64(&h1, &h2, (uint64_t)bits);
        }
    }
    *out_lo = h1;
    *out_hi = h2;
}

static int weights_match_meta(const cblas_weights *w, const NNModel *m) {
    if (w->num_hidden != m->num_hidden || w->input_size != m->input_size
        || w->activation != m->activation || w->output_mode != m->output_mode)
        return 0;
    const int total = m->num_hidden + 1;
    for (int L = 0; L < total; L++) {
        if (w->layer_in[L] != m->layer_in[L] || w->layer_out[L] != m->layer_out[L])
            return 0;
    }
    return 1;
}

static void weights_free_raw(cblas_weights *w) {
    if (!w) return;
    for (int L = 0; L <= w->num_hidden; L++) {
        free(w->weight[L]);
        free(w->bias[L]);
    }
    free(w);
}

static cblas_weights *weights_acquire(const NNModel *m, uint64_t version_id) {
    uint64_t hlo = 0, hhi = 0;
    if (version_id == 0) hash_model(m, &hlo, &hhi);

    pthread_mutex_lock(&g_wcache_mu);
    for (cblas_weights *cur = g_wcache_head; cur != NULL; cur = cur->next) {
        if (version_id != 0) {
            if (cur->version_id == version_id && weights_match_meta(cur, m)) {
                cur->refcount++;
                pthread_mutex_unlock(&g_wcache_mu);
                return cur;
            }
        } else {
            if (cur->version_id == 0 && cur->hash_lo == hlo && cur->hash_hi == hhi
                && weights_match_meta(cur, m)) {
                cur->refcount++;
                pthread_mutex_unlock(&g_wcache_mu);
                return cur;
            }
        }
    }

    cblas_weights *w = calloc(1, sizeof(*w));
    if (!w) {
        pthread_mutex_unlock(&g_wcache_mu);
        return NULL;
    }
    w->refcount = 1;
    w->version_id = version_id;
    w->hash_lo = hlo;
    w->hash_hi = hhi;
    w->num_hidden = m->num_hidden;
    w->input_size = m->input_size;
    w->activation = m->activation;
    w->output_mode = m->output_mode;
    const int total = m->num_hidden + 1;
    int max_dim = 1;
    for (int L = 0; L < total; L++) {
        const int rows = m->layer_out[L], cols = m->layer_in[L];
        w->layer_in[L] = cols;
        w->layer_out[L] = rows;
        if (rows > max_dim) max_dim = rows;
        w->weight[L] = alloc_f((size_t)rows * (size_t)cols);
        w->bias[L] = alloc_f((size_t)rows);
        if (!w->weight[L] || !w->bias[L]) {
            pthread_mutex_unlock(&g_wcache_mu);
            weights_free_raw(w);
            return NULL;
        }
        memcpy(w->weight[L], m->weight[L], (size_t)rows * (size_t)cols * sizeof(float));
        memcpy(w->bias[L], m->bias[L], (size_t)rows * sizeof(float));
    }
    w->out_dim = w->layer_out[total - 1];
    w->max_dim = max_dim;
    w->next = g_wcache_head;
    g_wcache_head = w;
    pthread_mutex_unlock(&g_wcache_mu);
    return w;
}

static void weights_release(cblas_weights *w) {
    if (!w) return;
    int do_free = 0;
    pthread_mutex_lock(&g_wcache_mu);
    if (--w->refcount == 0) {
        cblas_weights **pp = &g_wcache_head;
        while (*pp && *pp != w) pp = &(*pp)->next;
        if (*pp == w) *pp = w->next;
        do_free = 1;
    }
    pthread_mutex_unlock(&g_wcache_mu);
    if (do_free) weights_free_raw(w);
}

/* ── Backend instance ──────────────────────────────────────────────── */

struct bgc_backend {
    cblas_weights *w;
    int scratch_in_size;
    int scratch_max_dim;
    float *xpad;                        /* CHUNK x scratch_in_size (when ROW_PAD > 1) */
    float *buf_a, *buf_b;               /* CHUNK rows of the widest layer */
    char desc[160];
};

static int ensure_scratch(bgc_backend *b, int in_size, int max_dim) {
    if (b->buf_a && b->buf_b
        && (ROW_PAD == 1 || b->xpad)
        && b->scratch_in_size >= in_size
        && b->scratch_max_dim >= max_dim)
        return 0;
    float *xpad = (ROW_PAD > 1) ? alloc_f((size_t)CHUNK * (size_t)in_size) : NULL;
    float *buf_a = alloc_f((size_t)CHUNK * (size_t)max_dim);
    float *buf_b = alloc_f((size_t)CHUNK * (size_t)max_dim);
    if ((ROW_PAD > 1 && !xpad) || !buf_a || !buf_b) {
        free(xpad);
        free(buf_a);
        free(buf_b);
        return -1;
    }
    free(b->xpad);
    free(b->buf_a);
    free(b->buf_b);
    b->xpad = xpad;
    b->buf_a = buf_a;
    b->buf_b = buf_b;
    b->scratch_in_size = in_size;
    b->scratch_max_dim = max_dim;
    return 0;
}

/* Each of nrows rows of y (rows floats): y = act(y + bias). kind -1 linear,
 * -2 output sigmoid, else the hidden activation. */
static void epilogue(int kind, int rows, int nrows, const float *restrict bias,
                     float *restrict y) {
    for (int s = 0; s < nrows; s++, y += rows) {
        switch (kind) {
        case -1:
            for (int i = 0; i < rows; i++) y[i] += bias[i];
            break;
        case -2:
        case NN_ACTIVATION_SIGMOID:
            for (int i = 0; i < rows; i++) y[i] = 1.0f / (1.0f + expf(-(y[i] + bias[i])));
            break;
        case NN_ACTIVATION_TANH:
            for (int i = 0; i < rows; i++) y[i] = tanhf(y[i] + bias[i]);
            break;
        case NN_ACTIVATION_LEAKY_RELU:
            for (int i = 0; i < rows; i++) {
                float v = y[i] + bias[i];
                y[i] = v > 0.0f ? v : 0.01f * v;
            }
            break;
        case NN_ACTIVATION_HARDSIGMOID:
            for (int i = 0; i < rows; i++) {
                float v = y[i] + bias[i];
                y[i] = v <= -3.0f ? 0.0f : v >= 3.0f ? 1.0f : v / 6.0f + 0.5f;
            }
            break;
        default:   /* relu */
            for (int i = 0; i < rows; i++) {
                float v = y[i] + bias[i];
                y[i] = v > 0.0f ? v : 0.0f;
            }
            break;
        }
    }
}

bgc_backend *bgc_backend_create_versioned(const NNModel *m, uint64_t version_id) {
    if (!m) return NULL;
    pthread_once(&g_blas_init_once, init_blas_threading_once);

    bgc_backend *b = calloc(1, sizeof(*b));
    if (!b) return NULL;
    b->w = weights_acquire(m, version_id);
    if (!b->w) goto fail;
    if (ensure_scratch(b, b->w->input_size, b->w->max_dim) != 0) goto fail;

#ifdef BGBOT_APPLE_ACCELERATE
    snprintf(b->desc, sizeof b->desc,
             "cblas Apple Accelerate AMX, 1 thread (shared-weights)");
#else
    const char *cfg = openblas_get_config ? openblas_get_config() : "CBLAS";
    const char *core = openblas_get_corename ? openblas_get_corename() : NULL;
    int threads = openblas_get_num_threads ? openblas_get_num_threads() : 1;
    snprintf(b->desc, sizeof b->desc, "cblas %s%s%s, %d thread%s", cfg,
             core ? " core=" : "", core ? core : "", threads, threads == 1 ? "" : "s");
#endif
    return b;
fail:
    fprintf(stderr, "backend_cblas: out of memory\n");
    bgc_backend_destroy(b);
    return NULL;
}

bgc_backend *bgc_backend_create(const NNModel *m) {
    return bgc_backend_create_versioned(m, 0);
}

int bgc_backend_reload(bgc_backend **bp, const NNModel *m, uint64_t version_id) {
    if (!bp || !*bp || !m) return -1;
    bgc_backend *b = *bp;
    cblas_weights *nw = weights_acquire(m, version_id);
    if (!nw) {
        fprintf(stderr, "backend_cblas: reload out of memory\n");
        return -1;
    }
    if (ensure_scratch(b, nw->input_size, nw->max_dim) != 0) {
        weights_release(nw);
        fprintf(stderr, "backend_cblas: reload scratch out of memory\n");
        return -1;
    }
    weights_release(b->w);
    b->w = nw;
    return 0;
}

void bgc_backend_destroy(bgc_backend *b) {
    if (!b) return;
    weights_release(b->w);
    free(b->xpad);
    free(b->buf_a);
    free(b->buf_b);
    free(b);
}

static inline int layer_kind(const cblas_weights *w, int L) {
    if (L < w->num_hidden) return w->activation;
    return w->output_mode == NN_OUTPUT_EQUITY ? -1 : -2;
}

/* n rows (n <= CHUNK) through all layers into out[n x out_dim]. */
static void forward_gemm(bgc_backend *b, const float *x, int ldx, int n, float *out) {
    const cblas_weights *w = b->w;
    const int total = w->num_hidden + 1;
    const int np = (ROW_PAD > 1) ? ((n + ROW_PAD - 1) / ROW_PAD * ROW_PAD) : n;
    const float *in = x;
    int ld_in = ldx;
    if (np != n) {
        const int C = w->input_size;
        for (int s = 0; s < n; s++)
            memcpy(b->xpad + (size_t)s * (size_t)C, x + (size_t)s * (size_t)ldx,
                   (size_t)C * sizeof(float));
        memset(b->xpad + (size_t)n * (size_t)C, 0, (size_t)(np - n) * (size_t)C * sizeof(float));
        in = b->xpad;
        ld_in = C;
    }
    float *o = b->buf_a;
    for (int L = 0; L < total; L++) {
        const int R = w->layer_out[L], C = w->layer_in[L];
        float *dst = (L == total - 1 && np == n) ? out : o;
        cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, np, R, C, 1.0f,
                    in, ld_in, w->weight[L], C, 0.0f, dst, R);
        epilogue(layer_kind(w, L), R, L == total - 1 ? n : np, w->bias[L], dst);
        in = dst;
        ld_in = R;
        o = (o == b->buf_a) ? b->buf_b : b->buf_a;
    }
    if (np != n) memcpy(out, in, (size_t)n * (size_t)w->out_dim * sizeof(float));
}

/* One row through all layers via sgemv. */
static void forward_gemv(bgc_backend *b, const float *x, float *out) {
    const cblas_weights *w = b->w;
    const int total = w->num_hidden + 1;
    const float *in = x;
    float *o = b->buf_a;
    for (int L = 0; L < total; L++) {
        const int R = w->layer_out[L], C = w->layer_in[L];
        float *dst = (L == total - 1) ? out : o;
        cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, R, C, 1.0f, w->weight[L], C,
                    in, 1, 0.0f, dst, 1);
        epilogue(layer_kind(w, L), R, 1, w->bias[L], dst);
        in = dst;
        o = (o == b->buf_a) ? b->buf_b : b->buf_a;
    }
}

void bgc_backend_forward(bgc_backend *b, const float *x, int ldx, int n,
                         float *out) {
    if (n <= 0) return;
    if (n <= GEMV_MAX) {
        for (int s = 0; s < n; s++)
            forward_gemv(b, x + (size_t)s * (size_t)ldx, out + (size_t)s * (size_t)b->w->out_dim);
        return;
    }
    for (int s = 0; s < n; s += CHUNK) {
        const int k = n - s < CHUNK ? n - s : CHUNK;
        forward_gemm(b, x + (size_t)s * (size_t)ldx, ldx, k,
                     out + (size_t)s * (size_t)b->w->out_dim);
    }
}

const char *bgc_backend_name(void) { return "cblas"; }

int bgc_backend_row_exact(void) { return 0; }

void bgc_backend_forward_delta(bgc_backend *b, const float *parent, const float *x, int ldx,
                               int n, float *out) {
    (void)parent;
    bgc_backend_forward(b, x, ldx, n, out);
}

const char *bgc_backend_describe(const bgc_backend *b) { return b->desc; }
