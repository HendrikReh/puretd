// Ordered FP32 outer products for the 5L-Wide hidden layers. A 32-board
// tile spans two vectors. A packed weight panel spans two more, so all
// four 16x16 ZA tiles can accumulate independent dot products. Map
// neurons to rows to read across boards when packing the next layer.
#include <arm_sme.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct Layer {
    const float *weights, *bias;
    size_t input, output;
};

// Store speculatively to avoid branching on a vector comparison for every
// neuron. If all 32 lanes are zero, the next column reuses this slot.
// Each input column can add at most one entry, always in ascending order.
static inline __attribute__((always_inline))
void pack(svfloat32_t x, svfloat32_t y, unsigned k, float *values,
          uint16_t *offsets, unsigned *n) __arm_streaming {
    svbool_t all = svptrue_b32();
    size_t i = *n;
    offsets[i] = k * 32;
    svst1_f32(all, values + i * 32, x);
    svst1_f32(all, values + i * 32 + 16, y);
    svuint32_t bits = svorr_u32_x(all, svreinterpret_u32(x), svreinterpret_u32(y));
    *n += svptest_any(all, svcmpne_n_u32(all, bits, 0));
}

static inline __attribute__((always_inline))
svfloat32_t activate(svfloat32_t sum, svfloat32_t bias) __arm_streaming {
    svbool_t all = svptrue_b32();
    return svmax_n_f32_x(all, svadd_f32_x(all, sum, bias), 0.0f);
}

// Rust checks CPU support and supplies full tiles, contiguous weight panels
// and two scratch buffers for alternating packed activations. No ZA state
// crosses the FFI boundary.
__arm_new("za") __arm_locally_streaming
bool puretd_wide(const struct Layer *layers, size_t count, const float *src, size_t stride,
                 float *dst, size_t ld, size_t rows, float *a, float *b, uint16_t *offsets) {
    if (svcntw() != 16) return false;
    svbool_t all = svptrue_b32();
    svfloat32_t zero = svdup_n_f32(0);
    for (size_t r = 0; r < rows; r += 32) {
        float *x = a, *y = b;
        uint16_t *ix = offsets, *iy = offsets + layers[0].output;
        unsigned active = 0;
        // Transpose the input into columns. Predicate the last four features.
        for (size_t k = 0; k < layers->input; k += 16) {
            svbool_t pg = svwhilelt_b32_u64(k, layers->input);
            for (unsigned i = 0; i < 16; ++i) {
                svld1_hor_za32(0, i, pg, src + (r + i) * stride + k);
                svld1_hor_za32(1, i, pg, src + (r + i + 16) * stride + k);
            }
            for (unsigned j = 0; j < 16 && k + j < layers->input; ++j) {
                pack(svread_ver_za32_f32_m(zero, all, 0, j),
                     svread_ver_za32_f32_m(zero, all, 1, j), k + j, x, ix, &active);
            }
        }

        for (size_t l = 0; l < count; ++l) {
            const struct Layer *layer = &layers[l];
            unsigned next = 0;
            for (size_t j = 0; j < layer->output; j += 32) {
                const float *panel = layer->weights + j * layer->input;
                const float *bias = layer->bias + j;
                svzero_za();
                #pragma clang loop unroll_count(8)
                for (size_t i = 0; i < active; ++i) {
                    const float *w = panel + ix[i];
                    svfloat32_t x0 = svld1_f32(all, x + i * 32);
                    svfloat32_t x1 = svld1_f32(all, x + i * 32 + 16);
                    svfloat32_t w0 = svld1_f32(all, w);
                    svfloat32_t w1 = svld1_f32(all, w + 16);
                    svmopa_za32_f32_m(0, all, all, w0, x0);
                    svmopa_za32_f32_m(1, all, all, w1, x0);
                    svmopa_za32_f32_m(2, all, all, w0, x1);
                    svmopa_za32_f32_m(3, all, all, w1, x1);
                }

                if (l + 1 == count) {
                    // The existing output head consumes row-major activations.
                    svfloat32_t b0 = svld1_f32(all, bias), b1 = svld1_f32(all, bias + 16);
                    #pragma clang loop unroll(full)
                    for (unsigned i = 0; i < 16; ++i) {
                        float *out = dst + (r + i) * ld + j;
                        svst1_f32(all, out, activate(svread_ver_za32_f32_m(zero, all, 0, i), b0));
                        svst1_f32(all, out + 16, activate(svread_ver_za32_f32_m(zero, all, 1, i), b1));
                        out += 16 * ld;
                        svst1_f32(all, out, activate(svread_ver_za32_f32_m(zero, all, 2, i), b0));
                        svst1_f32(all, out + 16, activate(svread_ver_za32_f32_m(zero, all, 3, i), b1));
                    }
                } else {
                    // Fuse bias, ReLU and packing for the next layer. Read rows
                    // in ascending neuron order to preserve the next layer’s FMAs.
                    #pragma clang loop unroll(full)
                    for (unsigned i = 0; i < 16; ++i) {
                        svfloat32_t b0 = svdup_n_f32(bias[i]);
                        pack(activate(svread_hor_za32_f32_m(zero, all, 0, i), b0),
                             activate(svread_hor_za32_f32_m(zero, all, 2, i), b0),
                             j + i, y, iy, &next);
                    }
                    #pragma clang loop unroll(full)
                    for (unsigned i = 0; i < 16; ++i) {
                        svfloat32_t b1 = svdup_n_f32(bias[i + 16]);
                        pack(activate(svread_hor_za32_f32_m(zero, all, 1, i), b1),
                             activate(svread_hor_za32_f32_m(zero, all, 3, i), b1),
                             j + i + 16, y, iy, &next);
                    }
                }
            }
            active = next;
            float *tmp = x;
            x = y;
            y = tmp;
            uint16_t *itmp = ix;
            ix = iy;
            iy = itmp;
        }
    }
    return true;
}
