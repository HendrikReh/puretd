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
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

#ifdef BGBOT_APPLE_ACCELERATE
#ifndef ACCELERATE_NEW_LAPACK
#define ACCELERATE_NEW_LAPACK
#endif
#include <Accelerate/Accelerate.h>
#define CBLAS_ROW_MAJOR CblasRowMajor
#define CBLAS_NO_TRANS  CblasNoTrans
#define CBLAS_TRANS     CblasTrans
#define GEMV_MAX 4              /* Accelerate AMX sgemm is fast even at small n */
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
#define ROW_PAD  4
#endif

/* Adaptive L2-resident chunk size: on Apple Accelerate, keep per-thread
 * activation scratch ~1 MB so 10 P-cores + weights stay in 16 MB shared L2. */
static inline int chunk_for_dim(int max_dim) {
#ifdef BGBOT_APPLE_ACCELERATE
    return max_dim >= 768 ? 128 : 256;
#else
    (void)max_dim;
    return 512;
#endif
}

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
static cblas_weights *g_prewarm_pins[2] = {NULL, NULL};
static int g_prewarm_slot = 0;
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

static int weights_match_shape(const cblas_weights *a, const cblas_weights *b) {
    if (a->num_hidden != b->num_hidden || a->input_size != b->input_size
        || a->activation != b->activation || a->output_mode != b->output_mode)
        return 0;
    const int total = a->num_hidden + 1;
    for (int L = 0; L < total; L++) {
        if (a->layer_in[L] != b->layer_in[L] || a->layer_out[L] != b->layer_out[L])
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

static cblas_weights *weights_find_locked(const NNModel *m, uint64_t version_id,
                                          uint64_t hlo, uint64_t hhi) {
    for (cblas_weights *cur = g_wcache_head; cur != NULL; cur = cur->next) {
        if (version_id != 0) {
            if (cur->version_id == version_id && weights_match_meta(cur, m))
                return cur;
        } else {
            if (cur->version_id == 0 && cur->hash_lo == hlo && cur->hash_hi == hhi
                && weights_match_meta(cur, m))
                return cur;
        }
    }
    return NULL;
}

/* Build cblas_weights outside g_wcache_mu so concurrent workers never block
 * on multi-MB allocations/memcpy; double-check under the mutex before linking. */
static cblas_weights *weights_acquire(const NNModel *m, uint64_t version_id) {
    uint64_t hlo = 0, hhi = 0;
    if (version_id == 0) hash_model(m, &hlo, &hhi);

    pthread_mutex_lock(&g_wcache_mu);
    cblas_weights *hit = weights_find_locked(m, version_id, hlo, hhi);
    if (hit) {
        hit->refcount++;
        pthread_mutex_unlock(&g_wcache_mu);
        return hit;
    }
    pthread_mutex_unlock(&g_wcache_mu);

    cblas_weights *w = calloc(1, sizeof(*w));
    if (!w) return NULL;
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
            weights_free_raw(w);
            return NULL;
        }
        memcpy(w->weight[L], m->weight[L], (size_t)rows * (size_t)cols * sizeof(float));
        memcpy(w->bias[L], m->bias[L], (size_t)rows * sizeof(float));
    }
    w->out_dim = w->layer_out[total - 1];
    w->max_dim = max_dim;

    pthread_mutex_lock(&g_wcache_mu);
    hit = weights_find_locked(m, version_id, hlo, hhi);
    if (hit) {
        hit->refcount++;
        pthread_mutex_unlock(&g_wcache_mu);
        weights_free_raw(w);
        return hit;
    }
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
    int chunk;                          /* adaptive rows per sgemm pass */
    size_t xpad_cap;                    /* floats allocated in xpad (ROW_PAD > 1) */
    size_t buf_cap;                     /* floats allocated in buf_a and buf_b */
    float *xpad;                        /* chunk x in_size (when ROW_PAD > 1) */
    float *buf_a, *buf_b;               /* chunk rows of the widest layer */
    char desc[160];
};

static int ensure_scratch(bgc_backend *b, int in_size, int max_dim) {
    const int chunk = chunk_for_dim(max_dim);
    const size_t need_buf = (size_t)chunk * (size_t)max_dim;
    const size_t need_xpad = (ROW_PAD > 1) ? (size_t)chunk * (size_t)in_size : 0;
    b->chunk = chunk;
    if (b->buf_a && b->buf_b && b->buf_cap >= need_buf
        && (ROW_PAD == 1 || (b->xpad && b->xpad_cap >= need_xpad)))
        return 0;
    float *xpad = (ROW_PAD > 1) ? alloc_f(need_xpad) : NULL;
    float *buf_a = alloc_f(need_buf);
    float *buf_b = alloc_f(need_buf);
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
    b->xpad_cap = need_xpad;
    b->buf_cap = need_buf;
    return 0;
}

#ifdef __ARM_NEON
static inline float32x4_t relu_neon4(float32x4_t v, float32x4_t zero) {
#ifdef __aarch64__
    return vmaxnmq_f32(v, zero);
#else
    return vbslq_f32(vcgtq_f32(v, zero), v, zero);
#endif
}
#endif

/* Each of nrows rows of y (rows floats): y = act(y + bias). kind -1 linear,
 * -2 output sigmoid, else the hidden activation. */
static void epilogue(int kind, int rows, int nrows, const float *restrict bias,
                     float *restrict y) {
    for (int s = 0; s < nrows; s++, y += rows) {
        switch (kind) {
        case -1: {
            int i = 0;
#ifdef __ARM_NEON
            for (; i + 16 <= rows; i += 16) {
                vst1q_f32(y + i,      vaddq_f32(vld1q_f32(y + i),      vld1q_f32(bias + i)));
                vst1q_f32(y + i + 4,  vaddq_f32(vld1q_f32(y + i + 4),  vld1q_f32(bias + i + 4)));
                vst1q_f32(y + i + 8,  vaddq_f32(vld1q_f32(y + i + 8),  vld1q_f32(bias + i + 8)));
                vst1q_f32(y + i + 12, vaddq_f32(vld1q_f32(y + i + 12), vld1q_f32(bias + i + 12)));
            }
            for (; i + 4 <= rows; i += 4)
                vst1q_f32(y + i, vaddq_f32(vld1q_f32(y + i), vld1q_f32(bias + i)));
#endif
            for (; i < rows; i++) y[i] += bias[i];
            break;
        }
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
        default: {   /* relu */
            int i = 0;
#ifdef __ARM_NEON
            const float32x4_t zero = vdupq_n_f32(0.0f);
            for (; i + 16 <= rows; i += 16) {
                float32x4_t v0 = vaddq_f32(vld1q_f32(y + i),      vld1q_f32(bias + i));
                float32x4_t v1 = vaddq_f32(vld1q_f32(y + i + 4),  vld1q_f32(bias + i + 4));
                float32x4_t v2 = vaddq_f32(vld1q_f32(y + i + 8),  vld1q_f32(bias + i + 8));
                float32x4_t v3 = vaddq_f32(vld1q_f32(y + i + 12), vld1q_f32(bias + i + 12));
                vst1q_f32(y + i,      relu_neon4(v0, zero));
                vst1q_f32(y + i + 4,  relu_neon4(v1, zero));
                vst1q_f32(y + i + 8,  relu_neon4(v2, zero));
                vst1q_f32(y + i + 12, relu_neon4(v3, zero));
            }
            for (; i + 4 <= rows; i += 4) {
                float32x4_t v = vaddq_f32(vld1q_f32(y + i), vld1q_f32(bias + i));
                vst1q_f32(y + i, relu_neon4(v, zero));
            }
#endif
            for (; i < rows; i++) {
                float v = y[i] + bias[i];
                y[i] = v > 0.0f ? v : 0.0f;
            }
            break;
        }
        }
    }
}

/* Fused layer-0 epilogue for cubeful 2-context sharing: reads each base
 * pre-activation row once from dst0, writes act(base + b1) to dst1 and
 * act(base + b0) in-place to dst0. */
static void epilogue_cubeful2(int kind, int R, int nb,
                              const float *restrict b0, const float *restrict b1,
                              float *restrict dst0, float *restrict dst1) {
    if (kind == NN_ACTIVATION_RELU) {
        for (int s = 0; s < nb; s++) {
            float *r0 = dst0 + (size_t)s * (size_t)R;
            float *r1 = dst1 + (size_t)s * (size_t)R;
            int i = 0;
#ifdef __ARM_NEON
            const float32x4_t zero = vdupq_n_f32(0.0f);
            for (; i + 16 <= R; i += 16) {
                float32x4_t x0 = vld1q_f32(r0 + i);
                float32x4_t x1 = vld1q_f32(r0 + i + 4);
                float32x4_t x2 = vld1q_f32(r0 + i + 8);
                float32x4_t x3 = vld1q_f32(r0 + i + 12);
                vst1q_f32(r1 + i,      relu_neon4(vaddq_f32(x0, vld1q_f32(b1 + i)),      zero));
                vst1q_f32(r1 + i + 4,  relu_neon4(vaddq_f32(x1, vld1q_f32(b1 + i + 4)),  zero));
                vst1q_f32(r1 + i + 8,  relu_neon4(vaddq_f32(x2, vld1q_f32(b1 + i + 8)),  zero));
                vst1q_f32(r1 + i + 12, relu_neon4(vaddq_f32(x3, vld1q_f32(b1 + i + 12)), zero));
                vst1q_f32(r0 + i,      relu_neon4(vaddq_f32(x0, vld1q_f32(b0 + i)),      zero));
                vst1q_f32(r0 + i + 4,  relu_neon4(vaddq_f32(x1, vld1q_f32(b0 + i + 4)),  zero));
                vst1q_f32(r0 + i + 8,  relu_neon4(vaddq_f32(x2, vld1q_f32(b0 + i + 8)),  zero));
                vst1q_f32(r0 + i + 12, relu_neon4(vaddq_f32(x3, vld1q_f32(b0 + i + 12)), zero));
            }
            for (; i + 4 <= R; i += 4) {
                float32x4_t x = vld1q_f32(r0 + i);
                vst1q_f32(r1 + i, relu_neon4(vaddq_f32(x, vld1q_f32(b1 + i)), zero));
                vst1q_f32(r0 + i, relu_neon4(vaddq_f32(x, vld1q_f32(b0 + i)), zero));
            }
#endif
            for (; i < R; i++) {
                const float x = r0[i];
                const float v1 = x + b1[i];
                const float v0 = x + b0[i];
                r1[i] = v1 > 0.0f ? v1 : 0.0f;
                r0[i] = v0 > 0.0f ? v0 : 0.0f;
            }
        }
        return;
    }
    memcpy(dst1, dst0, (size_t)nb * (size_t)R * sizeof(float));
    epilogue(kind, R, nb, b0, dst0);
    epilogue(kind, R, nb, b1, dst1);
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

int bgc_backend_reload_version(bgc_backend *b, uint64_t version_id) {
    if (!b || !b->w || version_id == 0) return -1;
    if (b->w->version_id == version_id) return 0;
    pthread_mutex_lock(&g_wcache_mu);
    cblas_weights *hit = NULL;
    for (cblas_weights *cur = g_wcache_head; cur != NULL; cur = cur->next) {
        if (cur->version_id == version_id && weights_match_shape(cur, b->w)) {
            cur->refcount++;
            hit = cur;
            break;
        }
    }
    pthread_mutex_unlock(&g_wcache_mu);
    if (!hit) return -1;
    weights_release(b->w);
    b->w = hit;
    return 0;
}

int bgc_backend_prewarm(const NNModel *m, uint64_t version_id) {
    if (!m || version_id == 0) return -1;
    pthread_once(&g_blas_init_once, init_blas_threading_once);
    cblas_weights *w = weights_acquire(m, version_id);
    if (!w) return -1;
    cblas_weights *old = NULL;
    pthread_mutex_lock(&g_wcache_mu);
    if (g_prewarm_pins[0] == w || g_prewarm_pins[1] == w) {
        old = w;
    } else {
        old = g_prewarm_pins[g_prewarm_slot];
        g_prewarm_pins[g_prewarm_slot] = w;
        g_prewarm_slot ^= 1;
    }
    pthread_mutex_unlock(&g_wcache_mu);
    if (old) weights_release(old);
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
    const int chunk = b->chunk;
    for (int s = 0; s < n; s += chunk) {
        const int k = n - s < chunk ? n - s : chunk;
        forward_gemm(b, x + (size_t)s * (size_t)ldx, ldx, k,
                     out + (size_t)s * (size_t)b->w->out_dim);
    }
}

/* Single Layer-0 sgemm on 0..196 + fused cube-column add for both contexts,
 * then layers 1..L on all 2*nb rows together in one sgemm per layer. */
int bgc_backend_forward_cubeful2(bgc_backend *b, const float *x_base, int ldx, int n,
                                 int persp0, int ica0, int persp1, int ica1,
                                 float *out0, float *out1) {
    if (!b || !b->w || !x_base || !out0 || !out1 || n < 0 || ldx < 196) return 0;
    const cblas_weights *w = b->w;
    if (w->input_size != 200 || w->out_dim != 1 || w->num_hidden < 1) return 0;
    if (persp0 < 0 || persp0 > 2 || persp1 < 0 || persp1 > 2) return 0;
    if (n == 0) return 1;
    const int R0 = w->layer_out[0];
    if (R0 > 2048) return 0;

    float eff_b0[2048], eff_b1[2048];
    const float *w0 = w->weight[0];
    const float *b0_raw = w->bias[0];
    const int c0 = 196 + persp0;
    const int c1 = 196 + persp1;
    for (int i = 0; i < R0; i++) {
        const float *wr = w0 + (size_t)i * 200;
        const float bi = b0_raw[i];
        float v0 = bi + wr[c0];
        if (ica0) v0 += wr[199];
        float v1 = bi + wr[c1];
        if (ica1) v1 += wr[199];
        eff_b0[i] = v0;
        eff_b1[i] = v1;
    }

    const int total = w->num_hidden + 1;
    const int max_nb = b->chunk >= 2 ? b->chunk / 2 : 1;
    for (int s = 0; s < n; s += max_nb) {
        const int nb = (n - s < max_nb) ? (n - s) : max_nb;
        const float *xb = x_base + (size_t)s * (size_t)ldx;
        float *dst0 = b->buf_a;
        float *dst1 = dst0 + (size_t)nb * (size_t)R0;

        /* Layer 0 base GEMM / GEMV over columns 0..195 (W0 row stride 200). */
        if (nb <= GEMV_MAX) {
            for (int r = 0; r < nb; r++) {
                cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, R0, 196, 1.0f,
                            w0, 200, xb + (size_t)r * (size_t)ldx, 1,
                            0.0f, dst0 + (size_t)r * (size_t)R0, 1);
            }
        } else {
            const float *in0 = xb;
            int ld_in0 = ldx;
            int np0 = nb;
#if ROW_PAD > 1
            np0 = (nb + ROW_PAD - 1) / ROW_PAD * ROW_PAD;
            if (np0 != nb) {
                for (int r = 0; r < nb; r++)
                    memcpy(b->xpad + (size_t)r * 196, xb + (size_t)r * (size_t)ldx,
                           196 * sizeof(float));
                memset(b->xpad + (size_t)nb * 196, 0, (size_t)(np0 - nb) * 196 * sizeof(float));
                in0 = b->xpad;
                ld_in0 = 196;
            }
#endif
            cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, np0, R0, 196, 1.0f,
                        in0, ld_in0, w0, 200, 0.0f, dst0, R0);
        }

        epilogue_cubeful2(layer_kind(w, 0), R0, nb, eff_b0, eff_b1, dst0, dst1);

        /* Layers 1..total-1 on all 2*nb rows together. */
        const int m = 2 * nb;
        const int np = (ROW_PAD > 1) ? ((m + ROW_PAD - 1) / ROW_PAD * ROW_PAD) : m;
        if (np > m) {
            memset(dst0 + (size_t)m * (size_t)R0, 0,
                   (size_t)(np - m) * (size_t)R0 * sizeof(float));
        }
        const float *in = dst0;
        float *o = b->buf_b;
        if (m <= GEMV_MAX) {
            for (int L = 1; L < total; L++) {
                const int R = w->layer_out[L], C = w->layer_in[L];
                for (int r = 0; r < m; r++) {
                    cblas_sgemv(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, R, C, 1.0f,
                                w->weight[L], C, in + (size_t)r * (size_t)C, 1,
                                0.0f, o + (size_t)r * (size_t)R, 1);
                }
                epilogue(layer_kind(w, L), R, m, w->bias[L], o);
                in = o;
                o = (o == b->buf_a) ? b->buf_b : b->buf_a;
            }
        } else {
            for (int L = 1; L < total; L++) {
                const int R = w->layer_out[L], C = w->layer_in[L];
                cblas_sgemm(CBLAS_ROW_MAJOR, CBLAS_NO_TRANS, CBLAS_TRANS, np, R, C, 1.0f,
                            in, C, w->weight[L], C, 0.0f, o, R);
                epilogue(layer_kind(w, L), R, L == total - 1 ? m : np, w->bias[L], o);
                in = o;
                o = (o == b->buf_a) ? b->buf_b : b->buf_a;
            }
        }
        memcpy(out0 + s, in, (size_t)nb * sizeof(float));
        memcpy(out1 + s, in + nb, (size_t)nb * sizeof(float));
    }
    return 1;
}

const char *bgc_backend_name(void) { return "cblas"; }

int bgc_backend_row_exact(void) { return 0; }

void bgc_backend_forward_delta(bgc_backend *b, const float *parent, const float *x, int ldx,
                               int n, float *out) {
    (void)parent;
    bgc_backend_forward(b, x, ldx, n, out);
}

const char *bgc_backend_describe(const bgc_backend *b) { return b->desc; }
