/* GemDenetim v5 — C99 + ARM NEON hızlandırmalı ön işleme, CIE-Lab ve son işleme çekirdeği.
 *
 * Hedefler:
 *   1) ARM Cortex-A53'te NumPy tabanlı CIE-Lab Mahalanobis (~11,2 ms) ve HWC→NCHW+pad (~3,8 ms)
 *      maliyetini tek geçişli, L1 önbellek dostu C/NEON çekirdekleriyle ~5-10x düşürmek.
 *   2) NV12 (ISP / CSI kamera) → ortadan kare 256×256 RGB dönüşümünü OpenCV olmadan yapmak.
 *   3) Üç kollu harita birleştirme + PatchCore k×k havuzlama + kusur kutusu/alan özetini tek
 *      L1 geçişinde üretmek.
 *   4) Doğrudan TIDL-RT (C7x_2) AE subgraph_0 çıktısından 56×56 MSE haritasını <0,1 ms'de üretmek.
 *
 * Sayısal eşlik: `src/model.py` içindeki NumPy fonksiyonlarıyla <1e-4 mutlak hata eşliği korunur.
 */

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#define GEM_HAS_NEON 1
#else
#define GEM_HAS_NEON 0
#endif

#define GEM_IN_SIZE 256
#define GEM_GRID64 64
#define GEM_MAP56 56
#define GEM_MARGIN 4
#define GEM_LUT_LEN 4081

/* D65 beyaz noktasına bölünmüş sRGB → normalize XYZ katsayıları (model.py ile birebir aynı). */
static const float SRGB_XYZ_D65[3][3] = {
    {0.4124564f / 0.95047f, 0.3575761f / 0.95047f, 0.1804375f / 0.95047f},
    {0.2126729f,            0.7151522f,            0.0721750f},
    {0.0193339f / 1.08883f, 0.1191920f / 1.08883f, 0.9503041f / 1.08883f},
};

static float g_srgb16_lut[GEM_LUT_LEN];
static int g_lut_hazir = 0;

static void init_srgb16_lut(void) {
    if (g_lut_hazir) {
        return;
    }
    const float inv_norm = 1.0f / (16.0f * 255.0f);
    for (int i = 0; i < GEM_LUT_LEN; ++i) {
        float x = (float)i * inv_norm;
        if (x <= 0.04045f) {
            g_srgb16_lut[i] = x * (1.0f / 12.92f);
        } else {
            g_srgb16_lut[i] = powf((x + 0.055f) * (1.0f / 1.055f), 2.4f);
        }
    }
    g_lut_hazir = 1;
}

const char *gem_hizli_mimari(void) {
#if GEM_HAS_NEON
    return "aarch64-neon";
#elif defined(__AVX2__)
    return "x86_64-avx2";
#elif defined(__SSE2__)
    return "x86_64-sse2";
#else
    return "c99-scalar";
#endif
}

static inline float lab_f(float t) {
    const float eps = 216.0f / 24389.0f;
    const float kap = 24389.0f / 27.0f;
    if (t > eps) {
        return cbrtf(t > 0.0f ? t : 0.0f);
    }
    return (kap * t + 16.0f) * (1.0f / 116.0f);
}

/* 256×256×3 uint8 RGB → görüntüye göreli CIE-Lab 56×56×3 float32 (model.renk_ozellik_56 eşdeğeri). */
int gem_renk_ozellik_56(const uint8_t *rgb256, int ksize_64, float *out_lab56) {
    if (!rgb256 || !out_lab56 || ksize_64 < 1 || ksize_64 > 15 || (ksize_64 & 1) == 0) {
        return -1;
    }
    init_srgb16_lut();

    float lab64[GEM_GRID64][GEM_GRID64][3];
    double sum_l = 0.0, sum_a = 0.0, sum_b = 0.0;

    for (int by = 0; by < GEM_GRID64; ++by) {
        const uint8_t *row0 = rgb256 + ((size_t)(by * 4 + 0) * GEM_IN_SIZE) * 3;
        const uint8_t *row1 = rgb256 + ((size_t)(by * 4 + 1) * GEM_IN_SIZE) * 3;
        const uint8_t *row2 = rgb256 + ((size_t)(by * 4 + 2) * GEM_IN_SIZE) * 3;
        const uint8_t *row3 = rgb256 + ((size_t)(by * 4 + 3) * GEM_IN_SIZE) * 3;

        for (int bx = 0; bx < GEM_GRID64; ++bx) {
            int off = bx * 12;
            uint32_t rs = 0, gs = 0, bs = 0;
            for (int dx = 0; dx < 12; dx += 3) {
                rs += (uint32_t)row0[off + dx]     + row1[off + dx]     + row2[off + dx]     + row3[off + dx];
                gs += (uint32_t)row0[off + dx + 1] + row1[off + dx + 1] + row2[off + dx + 1] + row3[off + dx + 1];
                bs += (uint32_t)row0[off + dx + 2] + row1[off + dx + 2] + row2[off + dx + 2] + row3[off + dx + 2];
            }
            float rl = g_srgb16_lut[rs];
            float gl = g_srgb16_lut[gs];
            float bl = g_srgb16_lut[bs];

            float xn = SRGB_XYZ_D65[0][0] * rl + SRGB_XYZ_D65[0][1] * gl + SRGB_XYZ_D65[0][2] * bl;
            float yn = SRGB_XYZ_D65[1][0] * rl + SRGB_XYZ_D65[1][1] * gl + SRGB_XYZ_D65[1][2] * bl;
            float zn = SRGB_XYZ_D65[2][0] * rl + SRGB_XYZ_D65[2][1] * gl + SRGB_XYZ_D65[2][2] * bl;

            float fx = lab_f(xn);
            float fy = lab_f(yn);
            float fz = lab_f(zn);

            float L = 116.0f * fy - 16.0f;
            float A = 500.0f * (fx - fy);
            float B = 200.0f * (fy - fz);

            lab64[by][bx][0] = L;
            lab64[by][bx][1] = A;
            lab64[by][bx][2] = B;
            sum_l += L;
            sum_a += A;
            sum_b += B;
        }
    }

    const float mean_l = (float)(sum_l / (GEM_GRID64 * GEM_GRID64));
    const float mean_a = (float)(sum_a / (GEM_GRID64 * GEM_GRID64));
    const float mean_b = (float)(sum_b / (GEM_GRID64 * GEM_GRID64));

    const int r = ksize_64 / 2;
    const int pdim = GEM_GRID64 + 2 * r;
    const int idim = pdim + 1; /* maks 64+14+1 = 79 */
    float integ[80][80][3];
    memset(integ[0], 0, (size_t)idim * 3 * sizeof(float));

    for (int py = 0; py < pdim; ++py) {
        int sy = py - r;
        if (sy < 0) sy = 0;
        if (sy >= GEM_GRID64) sy = GEM_GRID64 - 1;
        integ[py + 1][0][0] = 0.0f;
        integ[py + 1][0][1] = 0.0f;
        integ[py + 1][0][2] = 0.0f;
        float row_l = 0.0f, row_a = 0.0f, row_b = 0.0f;
        for (int px = 0; px < pdim; ++px) {
            int sx = px - r;
            if (sx < 0) sx = 0;
            if (sx >= GEM_GRID64) sx = GEM_GRID64 - 1;
            row_l += lab64[sy][sx][0] - mean_l;
            row_a += lab64[sy][sx][1] - mean_a;
            row_b += lab64[sy][sx][2] - mean_b;
            integ[py + 1][px + 1][0] = integ[py][px + 1][0] + row_l;
            integ[py + 1][px + 1][1] = integ[py][px + 1][1] + row_a;
            integ[py + 1][px + 1][2] = integ[py][px + 1][2] + row_b;
        }
    }

    const float inv_area = 1.0f / (float)(ksize_64 * ksize_64);
    for (int y = 0; y < GEM_MAP56; ++y) {
        int y0 = y + GEM_MARGIN;
        int y1 = y0 + ksize_64;
        for (int x = 0; x < GEM_MAP56; ++x) {
            int x0 = x + GEM_MARGIN;
            int x1 = x0 + ksize_64;
            float *dst = out_lab56 + ((size_t)y * GEM_MAP56 + x) * 3;
            for (int c = 0; c < 3; ++c) {
                float s = integ[y1][x1][c] - integ[y0][x1][c] - integ[y1][x0][c] + integ[y0][x0][c];
                dst[c] = s * inv_area;
            }
        }
    }
    return 0;
}

/* Tek çağrıda 256×256 RGB → normalize 56×56 CIE-Lab Mahalanobis haritası. */
int gem_renk_mahalanobis_56(
    const uint8_t *rgb256,
    const float *inv_cov9,
    float q_bas,
    float q_son,
    int ksize_64,
    float *out_map56
) {
    if (!rgb256 || !inv_cov9 || !out_map56) {
        return -1;
    }
    float oz[GEM_MAP56 * GEM_MAP56 * 3];
    if (gem_renk_ozellik_56(rgb256, ksize_64, oz) != 0) {
        return -1;
    }
    const float c00 = inv_cov9[0], c01 = inv_cov9[1], c02 = inv_cov9[2];
    const float c10 = inv_cov9[3], c11 = inv_cov9[4], c12 = inv_cov9[5];
    const float c20 = inv_cov9[6], c21 = inv_cov9[7], c22 = inv_cov9[8];
    float payda = q_son - q_bas;
    if (payda < 1e-12f) payda = 1e-12f;
    const float olcek = 0.1f / payda;

    for (int i = 0; i < GEM_MAP56 * GEM_MAP56; ++i) {
        const float L = oz[3 * i + 0];
        const float A = oz[3 * i + 1];
        const float B = oz[3 * i + 2];
        float v0 = L * c00 + A * c10 + B * c20;
        float v1 = L * c01 + A * c11 + B * c21;
        float v2 = L * c02 + A * c12 + B * c22;
        float m2 = v0 * L + v1 * A + v2 * B;
        out_map56[i] = (m2 - q_bas) * olcek;
    }
    return 0;
}

/* HWC (256,256,3) uint8 → NCHW (3, 256+pad_ek, 256+pad_ek) uint8 (sağ/alt sıfır dolgulu). */
int gem_rgb256_to_nchw_pad_u8(const uint8_t *rgb256, int pad_ek, uint8_t *out_nchw) {
    if (!rgb256 || !out_nchw || pad_ek < 0 || pad_ek > 64) {
        return -1;
    }
    const int dst_s = GEM_IN_SIZE + pad_ek;
    const size_t plane = (size_t)dst_s * (size_t)dst_s;
    uint8_t *dst_r = out_nchw;
    uint8_t *dst_g = out_nchw + plane;
    uint8_t *dst_b = out_nchw + 2 * plane;

    for (int y = 0; y < GEM_IN_SIZE; ++y) {
        const uint8_t *src = rgb256 + (size_t)y * GEM_IN_SIZE * 3;
        uint8_t *pr = dst_r + (size_t)y * dst_s;
        uint8_t *pg = dst_g + (size_t)y * dst_s;
        uint8_t *pb = dst_b + (size_t)y * dst_s;
        int x = 0;
#if GEM_HAS_NEON
        for (; x <= GEM_IN_SIZE - 16; x += 16) {
            uint8x16x3_t px = vld3q_u8(src + x * 3);
            vst1q_u8(pr + x, px.val[0]);
            vst1q_u8(pg + x, px.val[1]);
            vst1q_u8(pb + x, px.val[2]);
        }
#endif
        for (; x < GEM_IN_SIZE; ++x) {
            pr[x] = src[3 * x + 0];
            pg[x] = src[3 * x + 1];
            pb[x] = src[3 * x + 2];
        }
        if (pad_ek > 0) {
            memset(pr + GEM_IN_SIZE, 0, (size_t)pad_ek);
            memset(pg + GEM_IN_SIZE, 0, (size_t)pad_ek);
            memset(pb + GEM_IN_SIZE, 0, (size_t)pad_ek);
        }
    }
    if (pad_ek > 0) {
        size_t tail = (size_t)pad_ek * (size_t)dst_s;
        memset(dst_r + (size_t)GEM_IN_SIZE * dst_s, 0, tail);
        memset(dst_g + (size_t)GEM_IN_SIZE * dst_s, 0, tail);
        memset(dst_b + (size_t)GEM_IN_SIZE * dst_s, 0, tail);
    }
    return 0;
}

/* HWC (256,256,3) uint8 → NCHW (3, 256+pad_ek, 256+pad_ek) float32 (sağ/alt sıfır dolgulu). */
int gem_rgb256_to_nchw_pad_f32(const uint8_t *rgb256, int pad_ek, float *out_nchw) {
    if (!rgb256 || !out_nchw || pad_ek < 0 || pad_ek > 64) {
        return -1;
    }
    const int dst_s = GEM_IN_SIZE + pad_ek;
    const size_t plane = (size_t)dst_s * (size_t)dst_s;
    float *dst_r = out_nchw;
    float *dst_g = out_nchw + plane;
    float *dst_b = out_nchw + 2 * plane;

    for (int y = 0; y < GEM_IN_SIZE; ++y) {
        const uint8_t *src = rgb256 + (size_t)y * GEM_IN_SIZE * 3;
        float *pr = dst_r + (size_t)y * dst_s;
        float *pg = dst_g + (size_t)y * dst_s;
        float *pb = dst_b + (size_t)y * dst_s;
        int x = 0;
#if GEM_HAS_NEON
        for (; x <= GEM_IN_SIZE - 8; x += 8) {
            uint8x8x3_t px = vld3_u8(src + x * 3);
            uint16x8_t r16 = vmovl_u8(px.val[0]);
            uint16x8_t g16 = vmovl_u8(px.val[1]);
            uint16x8_t b16 = vmovl_u8(px.val[2]);
            vst1q_f32(pr + x + 0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(r16))));
            vst1q_f32(pr + x + 4, vcvtq_f32_u32(vmovl_u16(vget_high_u16(r16))));
            vst1q_f32(pg + x + 0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(g16))));
            vst1q_f32(pg + x + 4, vcvtq_f32_u32(vmovl_u16(vget_high_u16(g16))));
            vst1q_f32(pb + x + 0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(b16))));
            vst1q_f32(pb + x + 4, vcvtq_f32_u32(vmovl_u16(vget_high_u16(b16))));
        }
#endif
        for (; x < GEM_IN_SIZE; ++x) {
            pr[x] = (float)src[3 * x + 0];
            pg[x] = (float)src[3 * x + 1];
            pb[x] = (float)src[3 * x + 2];
        }
        for (int k = 0; k < pad_ek; ++k) {
            pr[GEM_IN_SIZE + k] = 0.0f;
            pg[GEM_IN_SIZE + k] = 0.0f;
            pb[GEM_IN_SIZE + k] = 0.0f;
        }
    }
    if (pad_ek > 0) {
        size_t tail = (size_t)pad_ek * (size_t)dst_s * sizeof(float);
        memset(dst_r + (size_t)GEM_IN_SIZE * dst_s, 0, tail);
        memset(dst_g + (size_t)GEM_IN_SIZE * dst_s, 0, tail);
        memset(dst_b + (size_t)GEM_IN_SIZE * dst_s, 0, tail);
    }
    return 0;
}

static inline uint8_t clamp_u8(int v) {
    if (v < 0) return 0;
    if (v > 255) return 255;
    return (uint8_t)v;
}

/* OpenCV olmadan NV12 (YUV420SP) → ortadan kare kırpma + 256×256 RGB uint8 (BT.601 tam aralık). */
int gem_nv12_kare_rgb256(
    const uint8_t *y_plane,
    const uint8_t *uv_plane,
    int src_w,
    int src_h,
    uint8_t *out_rgb256
) {
    if (!y_plane || !uv_plane || !out_rgb256 || src_w < 2 || src_h < 2 || (src_w & 1) || (src_h & 1)) {
        return -1;
    }
    const int side = src_w < src_h ? src_w : src_h;
    const int x0 = (src_w - side) / 2;
    const int y0 = (src_h - side) / 2;

    for (int dy = 0; dy < GEM_IN_SIZE; ++dy) {
        int sy = y0 + (int)(((int64_t)dy * side + (side / 2)) / GEM_IN_SIZE);
        if (sy >= src_h) sy = src_h - 1;
        const uint8_t *y_row = y_plane + (size_t)sy * (size_t)src_w;
        const uint8_t *uv_row = uv_plane + (size_t)(sy >> 1) * (size_t)src_w;
        uint8_t *dst = out_rgb256 + (size_t)dy * GEM_IN_SIZE * 3;
        for (int dx = 0; dx < GEM_IN_SIZE; ++dx) {
            int sx = x0 + (int)(((int64_t)dx * side + (side / 2)) / GEM_IN_SIZE);
            if (sx >= src_w) sx = src_w - 1;
            int Y = (int)y_row[sx];
            int uv_idx = (sx & ~1);
            int U = (int)uv_row[uv_idx] - 128;
            int V = (int)uv_row[uv_idx + 1] - 128;
            int r = Y + ((359 * V) >> 8);
            int g = Y - ((88 * U + 183 * V) >> 8);
            int b = Y + ((454 * U) >> 8);
            dst[3 * dx + 0] = clamp_u8(r);
            dst[3 * dx + 1] = clamp_u8(g);
            dst[3 * dx + 2] = clamp_u8(b);
        }
    }
    return 0;
}

/* Doğrudan TIDL-RT (C7x_2) AE subgraph_0 çıktısından (1,3,64,64) [0..1] → 56×56 normalize MSE haritası. */
int gem_ae_mse_56(
    const uint8_t *rgb256,
    const float *rec_nchw64,
    float q_bas,
    float q_son,
    float *out_ae56
) {
    if (!rgb256 || !rec_nchw64 || !out_ae56) {
        return -1;
    }
    const float inv_ref = 1.0f / (16.0f * 255.0f);
    float payda = q_son - q_bas;
    if (payda < 1e-12f) payda = 1e-12f;
    const float olcek = 0.1f / payda;
    const size_t plane = GEM_GRID64 * GEM_GRID64;

    for (int y = 0; y < GEM_MAP56; ++y) {
        int by = y + GEM_MARGIN;
        const uint8_t *row0 = rgb256 + ((size_t)(by * 4 + 0) * GEM_IN_SIZE) * 3;
        const uint8_t *row1 = rgb256 + ((size_t)(by * 4 + 1) * GEM_IN_SIZE) * 3;
        const uint8_t *row2 = rgb256 + ((size_t)(by * 4 + 2) * GEM_IN_SIZE) * 3;
        const uint8_t *row3 = rgb256 + ((size_t)(by * 4 + 3) * GEM_IN_SIZE) * 3;
        for (int x = 0; x < GEM_MAP56; ++x) {
            int bx = x + GEM_MARGIN;
            int off = bx * 12;
            uint32_t rs = 0, gs = 0, bs = 0;
            for (int dx = 0; dx < 12; dx += 3) {
                rs += (uint32_t)row0[off + dx]     + row1[off + dx]     + row2[off + dx]     + row3[off + dx];
                gs += (uint32_t)row0[off + dx + 1] + row1[off + dx + 1] + row2[off + dx + 1] + row3[off + dx + 1];
                bs += (uint32_t)row0[off + dx + 2] + row1[off + dx + 2] + row2[off + dx + 2] + row3[off + dx + 2];
            }
            size_t idx64 = (size_t)by * GEM_GRID64 + (size_t)bx;
            float dr = rec_nchw64[0 * plane + idx64] - (float)rs * inv_ref;
            float dg = rec_nchw64[1 * plane + idx64] - (float)gs * inv_ref;
            float db = rec_nchw64[2 * plane + idx64] - (float)bs * inv_ref;
            float mse = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
            out_ae56[y * GEM_MAP56 + x] = (mse - q_bas) * olcek;
        }
    }
    return 0;
}

/* Tek L1 geçişinde: PDN normalizasyonu + Renk/AE füzyonu + PatchCore k×k skor + kusur özeti.
 * out_ozet[9]: [skor, kusur_pikseli, tepe_x, tepe_y, min_x, min_y, max_x, max_y, has_bbox]
 */
int gem_birlestir_ve_skorla(
    const float *pdn_ham,
    float q_bas,
    float q_son,
    const float *renk_norm,
    float w_renk,
    const float *ae_norm,
    float w_ae,
    int havuz,
    float esik,
    float *out_harita56,
    float *out_ozet
) {
    if (!pdn_ham || !out_harita56 || !out_ozet || havuz < 1 || havuz > 9) {
        return -1;
    }
    float payda = q_son - q_bas;
    if (payda < 1e-12f) payda = 1e-12f;
    const float olcek = 0.1f / payda;

    float max_val = -1e30f;
    int tepe_x = 0, tepe_y = 0;
    int kusur_px = 0;
    int min_x = GEM_MAP56, min_y = GEM_MAP56, max_x = -1, max_y = -1;

    for (int y = 0; y < GEM_MAP56; ++y) {
        for (int x = 0; x < GEM_MAP56; ++x) {
            int idx = y * GEM_MAP56 + x;
            float v = (pdn_ham[idx] - q_bas) * olcek;
            if (renk_norm && w_renk != 0.0f) {
                v += w_renk * renk_norm[idx];
            }
            if (ae_norm && w_ae != 0.0f) {
                v += w_ae * ae_norm[idx];
            }
            out_harita56[idx] = v;
            if (v > max_val) {
                max_val = v;
                tepe_x = x;
                tepe_y = y;
            }
            if (v > esik) {
                kusur_px++;
                if (x < min_x) min_x = x;
                if (y < min_y) min_y = y;
                if (x > max_x) max_x = x;
                if (y > max_y) max_y = y;
            }
        }
    }

    float skor = max_val;
    if (havuz > 1) {
        float integ[GEM_MAP56 + 1][GEM_MAP56 + 1];
        memset(integ[0], 0, (GEM_MAP56 + 1) * sizeof(float));
        for (int y = 0; y < GEM_MAP56; ++y) {
            integ[y + 1][0] = 0.0f;
            float rs = 0.0f;
            for (int x = 0; x < GEM_MAP56; ++x) {
                rs += out_harita56[y * GEM_MAP56 + x];
                integ[y + 1][x + 1] = integ[y][x + 1] + rs;
            }
        }
        float inv_area = 1.0f / (float)(havuz * havuz);
        float best = -1e30f;
        int lim = GEM_MAP56 - havuz + 1;
        for (int y = 0; y < lim; ++y) {
            for (int x = 0; x < lim; ++x) {
                float avg = (integ[y + havuz][x + havuz] - integ[y][x + havuz]
                             - integ[y + havuz][x] + integ[y][x]) * inv_area;
                if (avg > best) best = avg;
            }
        }
        skor = best;
    }

    out_ozet[0] = skor;
    out_ozet[1] = (float)kusur_px;
    out_ozet[2] = (float)tepe_x;
    out_ozet[3] = (float)tepe_y;
    out_ozet[4] = (float)min_x;
    out_ozet[5] = (float)min_y;
    out_ozet[6] = (float)max_x;
    out_ozet[7] = (float)max_y;
    out_ozet[8] = (kusur_px > 0) ? 1.0f : 0.0f;
    return 0;
}

/* ---------------------------------------------------------------------------
 * Few-Shot "Göster-Öğret" PatchCore int8/int16 L1-Önbellek Bloklu Eşleştirici
 * (sahin int16 NEON önbellek bloklama + ktu-uzay-turkuaz Few-Shot PatchCore sentezi)
 * --------------------------------------------------------------------------- */

/* (N, D) float32 yama vektörlerini L2-normalize edip int8 [-127..127] aralığına nicemler. */
int gem_l2_nicemle_i8(const float *src, int n, int d, int8_t *dst) {
    if (!src || !dst || n <= 0 || d <= 0) {
        return -1;
    }
    for (int i = 0; i < n; ++i) {
        const float *row = src + (size_t)i * (size_t)d;
        int8_t *out = dst + (size_t)i * (size_t)d;
        float s2 = 0.0f;
        for (int k = 0; k < d; ++k) {
            s2 += row[k] * row[k];
        }
        float inv = 127.0f / sqrtf(s2 > 1e-12f ? s2 : 1e-12f);
        for (int k = 0; k < d; ++k) {
            float v = row[k] * inv;
            int iv = (int)lrintf(v);
            if (iv < -127) iv = -127;
            if (iv > 127) iv = 127;
            out[k] = (int8_t)iv;
        }
    }
    return 0;
}

static inline int32_t dot_i8_vec(const int8_t *a, const int8_t *b, int d) {
    int32_t acc = 0;
    int k = 0;
#if GEM_HAS_NEON
    int32x4_t vsum = vdupq_n_s32(0);
    for (; k <= d - 16; k += 16) {
        int8x16_t va = vld1q_s8(a + k);
        int8x16_t vb = vld1q_s8(b + k);
        int16x8_t p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
        int16x8_t p_hi = vmull_s8(vget_high_s8(va), vget_high_s8(vb));
        vsum = vpadalq_s16(vsum, p_lo);
        vsum = vpadalq_s16(vsum, p_hi);
    }
    acc = vgetq_lane_s32(vsum, 0) + vgetq_lane_s32(vsum, 1)
        + vgetq_lane_s32(vsum, 2) + vgetq_lane_s32(vsum, 3);
#endif
    for (; k < d; ++k) {
        acc += (int32_t)a[k] * (int32_t)b[k];
    }
    return acc;
}

static void patchcore_dilim_calistir(
    const int8_t *sorgu, int q_bas, int q_son,
    const int8_t *banka, int n_banka, int d,
    float *out_uzaklik
) {
    const float inv_scale = 1.0f / (127.0f * 127.0f);
    const int BQ = 32;
    const int BM = 64;
    int32_t best_buf[32];

    for (int qi0 = q_bas; qi0 < q_son; qi0 += BQ) {
        int qlen = (qi0 + BQ <= q_son) ? BQ : (q_son - qi0);
        for (int i = 0; i < qlen; ++i) {
            best_buf[i] = -2147483647;
        }
        for (int bi0 = 0; bi0 < n_banka; bi0 += BM) {
            int blen = (bi0 + BM <= n_banka) ? BM : (n_banka - bi0);
            for (int i = 0; i < qlen; ++i) {
                const int8_t *qv = sorgu + (size_t)(qi0 + i) * (size_t)d;
                int32_t best = best_buf[i];
                for (int j = 0; j < blen; ++j) {
                    const int8_t *bv = banka + (size_t)(bi0 + j) * (size_t)d;
                    int32_t s = dot_i8_vec(qv, bv, d);
                    if (s > best) best = s;
                }
                best_buf[i] = best;
            }
        }
        for (int i = 0; i < qlen; ++i) {
            float cos_sim = (float)best_buf[i] * inv_scale;
            if (cos_sim > 1.0f) cos_sim = 1.0f;
            if (cos_sim < -1.0f) cos_sim = -1.0f;
            out_uzaklik[qi0 + i] = 1.0f - cos_sim;
        }
    }
}

typedef struct {
    const int8_t *sorgu;
    int q_bas;
    int q_son;
    const int8_t *banka;
    int n_banka;
    int d;
    float *out_uzaklik;
} PatchCoreDilim;

static void *patchcore_isci(void *arg) {
    PatchCoreDilim *p = (PatchCoreDilim *)arg;
    patchcore_dilim_calistir(p->sorgu, p->q_bas, p->q_son, p->banka, p->n_banka, p->d, p->out_uzaklik);
    return NULL;
}

/* 4-çekirdek paralel (4×Cortex-A53 + NEON) L1-önbellek bloklu PatchCore en yakın komşu eşleştirici. */
int gem_patchcore_esle_i8(
    const int8_t *sorgu, int n_sorgu,
    const int8_t *banka, int n_banka,
    int d,
    float *out_uzaklik
) {
    if (!sorgu || !banka || !out_uzaklik || n_sorgu <= 0 || n_banka <= 0 || d <= 0) {
        return -1;
    }
    if ((int64_t)n_sorgu * (int64_t)n_banka < 65536 || n_sorgu < 64) {
        patchcore_dilim_calistir(sorgu, 0, n_sorgu, banka, n_banka, d, out_uzaklik);
        return 0;
    }
    const int N_TH = 4;
    pthread_t th[4];
    PatchCoreDilim args[4];
    int parca = (n_sorgu + N_TH - 1) / N_TH;
    int aktif = 0;
    for (int t = 0; t < N_TH; ++t) {
        int bas = t * parca;
        if (bas >= n_sorgu) break;
        int son = bas + parca;
        if (son > n_sorgu) son = n_sorgu;
        args[aktif].sorgu = sorgu;
        args[aktif].q_bas = bas;
        args[aktif].q_son = son;
        args[aktif].banka = banka;
        args[aktif].n_banka = n_banka;
        args[aktif].d = d;
        args[aktif].out_uzaklik = out_uzaklik;
        aktif++;
    }
    for (int t = 1; t < aktif; ++t) {
        pthread_create(&th[t], NULL, patchcore_isci, &args[t]);
    }
    patchcore_isci(&args[0]);
    for (int t = 1; t < aktif; ++t) {
        pthread_join(th[t], NULL);
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * Sıfır-Kopya NV12 Doğrudan HUD Çizici (baykus --nv12-hud esinli)
 * Tam RGB dönüşümü olmadan doğrudan NV12 Y/UV tamponuna kutu, nişangâh ve yazı çizer.
 * --------------------------------------------------------------------------- */

static void nv12_piksel(uint8_t *y_p, uint8_t *uv_p, int w, int h, int x, int y,
                        uint8_t Y, uint8_t U, uint8_t V) {
    if (x < 0 || y < 0 || x >= w || y >= h) return;
    y_p[(size_t)y * (size_t)w + (size_t)x] = Y;
    size_t uv_off = (size_t)(y >> 1) * (size_t)w + (size_t)(x & ~1);
    uv_p[uv_off] = U;
    uv_p[uv_off + 1] = V;
}

static void nv12_kutu(uint8_t *y_p, uint8_t *uv_p, int w, int h,
                      int x0, int y0, int x1, int y1, int kalinlik,
                      uint8_t Y, uint8_t U, uint8_t V) {
    for (int t = 0; t < kalinlik; ++t) {
        for (int x = x0; x <= x1; ++x) {
            nv12_piksel(y_p, uv_p, w, h, x, y0 + t, Y, U, V);
            nv12_piksel(y_p, uv_p, w, h, x, y1 - t, Y, U, V);
        }
        for (int y = y0; y <= y1; ++y) {
            nv12_piksel(y_p, uv_p, w, h, x0 + t, y, Y, U, V);
            nv12_piksel(y_p, uv_p, w, h, x1 - t, y, Y, U, V);
        }
    }
}

/* Sıkıştırılmış 5×7 ASCII bitmap fontu (rakamlar, büyük harfler ve temel noktalama). */
static void font5x7_satirlar(char ch, uint8_t out[7]) {
    memset(out, 0, 7);
    if (ch >= 'a' && ch <= 'z') ch = (char)(ch - 'a' + 'A');
    static const uint8_t rakam[10][7] = {
        {0x0E,0x11,0x13,0x15,0x19,0x11,0x0E}, {0x04,0x0C,0x04,0x04,0x04,0x04,0x0E},
        {0x0E,0x11,0x01,0x02,0x04,0x08,0x1F}, {0x1F,0x02,0x04,0x02,0x01,0x11,0x0E},
        {0x02,0x06,0x0A,0x12,0x1F,0x02,0x02}, {0x1F,0x10,0x1E,0x01,0x01,0x11,0x0E},
        {0x06,0x08,0x10,0x1E,0x11,0x11,0x0E}, {0x1F,0x01,0x02,0x04,0x08,0x08,0x08},
        {0x0E,0x11,0x11,0x0E,0x11,0x11,0x0E}, {0x0E,0x11,0x11,0x0F,0x01,0x02,0x0C},
    };
    static const uint8_t harf[26][7] = {
        {0x0E,0x11,0x11,0x1F,0x11,0x11,0x11}, {0x1E,0x11,0x11,0x1E,0x11,0x11,0x1E}, /* A B */
        {0x0E,0x11,0x10,0x10,0x10,0x11,0x0E}, {0x1C,0x12,0x11,0x11,0x11,0x12,0x1C}, /* C D */
        {0x1F,0x10,0x10,0x1E,0x10,0x10,0x1F}, {0x1F,0x10,0x10,0x1E,0x10,0x10,0x10}, /* E F */
        {0x0E,0x11,0x10,0x17,0x11,0x11,0x0F}, {0x11,0x11,0x11,0x1F,0x11,0x11,0x11}, /* G H */
        {0x0E,0x04,0x04,0x04,0x04,0x04,0x0E}, {0x07,0x02,0x02,0x02,0x02,0x12,0x0C}, /* I J */
        {0x11,0x12,0x14,0x18,0x14,0x12,0x11}, {0x10,0x10,0x10,0x10,0x10,0x10,0x1F}, /* K L */
        {0x11,0x1B,0x15,0x15,0x11,0x11,0x11}, {0x11,0x19,0x15,0x13,0x11,0x11,0x11}, /* M N */
        {0x0E,0x11,0x11,0x11,0x11,0x11,0x0E}, {0x1E,0x11,0x11,0x1E,0x10,0x10,0x10}, /* O P */
        {0x0E,0x11,0x11,0x11,0x15,0x12,0x0D}, {0x1E,0x11,0x11,0x1E,0x14,0x12,0x11}, /* Q R */
        {0x0F,0x10,0x10,0x0E,0x01,0x01,0x1E}, {0x1F,0x04,0x04,0x04,0x04,0x04,0x04}, /* S T */
        {0x11,0x11,0x11,0x11,0x11,0x11,0x0E}, {0x11,0x11,0x11,0x11,0x11,0x0A,0x04}, /* U V */
        {0x11,0x11,0x11,0x15,0x15,0x1B,0x11}, {0x11,0x11,0x0A,0x04,0x0A,0x11,0x11}, /* W X */
        {0x11,0x11,0x0A,0x04,0x04,0x04,0x04}, {0x1F,0x01,0x02,0x04,0x08,0x10,0x1F}, /* Y Z */
    };
    if (ch >= '0' && ch <= '9') { memcpy(out, rakam[ch - '0'], 7); return; }
    if (ch >= 'A' && ch <= 'Z') { memcpy(out, harf[ch - 'A'], 7); return; }
    if (ch == '.') { out[6] = 0x04; }
    else if (ch == ':') { out[2] = 0x04; out[5] = 0x04; }
    else if (ch == '-') { out[3] = 0x1F; }
    else if (ch == '/') { out[1]=0x01; out[2]=0x02; out[3]=0x04; out[4]=0x08; out[5]=0x10; }
    else if (ch == '%') { out[1]=0x19; out[2]=0x1A; out[3]=0x04; out[4]=0x0B; out[5]=0x13; }
    else if (ch == '|') { for (int i = 0; i < 7; ++i) out[i] = 0x04; }
}

int gem_nv12_hud_ciz(
    uint8_t *y_plane,
    uint8_t *uv_plane,
    int w,
    int h,
    int anormal,
    float kutu_x0, float kutu_y0, float kutu_x1, float kutu_y1,
    float tepe_x, float tepe_y,
    const char *metin
) {
    if (!y_plane || !uv_plane || w < 64 || h < 64 || (w & 1) || (h & 1)) {
        return -1;
    }
    /* Üst yarı-saydam koyu durum şeridi (32 px) */
    const int serit_h = (h >= 240) ? 32 : 20;
    for (int y = 0; y < serit_h; ++y) {
        uint8_t *yr = y_plane + (size_t)y * (size_t)w;
        for (int x = 0; x < w; ++x) {
            yr[x] = (uint8_t)(yr[x] >> 2);
        }
    }
    /* Durum rengi: Anormal → Kırmızı (Y=76,U=84,V=255), Sağlam → Yeşil (Y=149,U=43,V=21) */
    const uint8_t sY = anormal ? 76 : 149;
    const uint8_t sU = anormal ? 84 : 43;
    const uint8_t sV = anormal ? 255 : 21;

    /* Sol durum rozeti (10 px) */
    for (int y = 0; y < serit_h; ++y) {
        for (int x = 0; x < 10; ++x) {
            nv12_piksel(y_plane, uv_plane, w, h, x, y, sY, sU, sV);
        }
    }

    /* Ortadaki kare muayene alanına göre kusur kutusu ve tepe nişangâhı */
    const int side = (w < h) ? w : h;
    const int ox = (w - side) / 2;
    const int oy = (h - side) / 2;
    if (anormal && kutu_x1 > kutu_x0 && kutu_y1 > kutu_y0) {
        int bx0 = ox + (int)(kutu_x0 * (float)side);
        int by0 = oy + (int)(kutu_y0 * (float)side);
        int bx1 = ox + (int)(kutu_x1 * (float)side);
        int by1 = oy + (int)(kutu_y1 * (float)side);
        nv12_kutu(y_plane, uv_plane, w, h, bx0, by0, bx1, by1, 3, sY, sU, sV);
    }
    if (tepe_x >= 0.0f && tepe_x <= 1.0f && tepe_y >= 0.0f && tepe_y <= 1.0f) {
        int cx = ox + (int)(tepe_x * (float)side);
        int cy = oy + (int)(tepe_y * (float)side);
        for (int d = -8; d <= 8; ++d) {
            nv12_piksel(y_plane, uv_plane, w, h, cx + d, cy, sY, sU, sV);
            nv12_piksel(y_plane, uv_plane, w, h, cx, cy + d, sY, sU, sV);
        }
    }

    /* 2x ölçekli 5x7 beyaz metin çizimi */
    if (metin) {
        int scale = (serit_h >= 30) ? 2 : 1;
        int cur_x = 18;
        int base_y = (serit_h - 7 * scale) / 2;
        for (const char *p = metin; *p && cur_x + 6 * scale < w; ++p) {
            uint8_t rows[7];
            font5x7_satirlar(*p, rows);
            for (int r = 0; r < 7; ++r) {
                for (int c = 0; c < 5; ++c) {
                    if (rows[r] & (1u << (4 - c))) {
                        for (int sy = 0; sy < scale; ++sy) {
                            for (int sx = 0; sx < scale; ++sx) {
                                nv12_piksel(y_plane, uv_plane, w, h,
                                            cur_x + c * scale + sx, base_y + r * scale + sy,
                                            240, 128, 128);
                            }
                        }
                    }
                }
            }
            cur_x += 6 * scale;
        }
    }
    return 0;
}

/* ---------------------------------------------------------------------------
 * v6: Sıfır-Kopya NV12 Anomali Isı Bindirmesi + Saf-C Göster-Öğret Coreset
 * --------------------------------------------------------------------------- */

/* Anomali haritasındaki (grid×grid) eşik üstü sıcak yamaları doğrudan NV12 UV düzlemine kırmızı
 * ton olarak bindirir (RGB dönüşümü yok, <0,05 ms). */
int gem_nv12_isi_bindirme(
    uint8_t *uv_plane,
    int w, int h,
    const float *harita,
    int grid,
    float esik
) {
    if (!uv_plane || !harita || w < 64 || h < 64 || grid < 4) return -1;
    const int side = (w < h) ? w : h;
    const int ox = (w - side) / 2;
    const int oy = (h - side) / 2;
    const int uv_h = h >> 1;
    const float payda = (esik > 0.05f ? esik : 0.05f) * 1.5f;

    for (int gy = 0; gy < grid; ++gy) {
        for (int gx = 0; gx < grid; ++gx) {
            float v = harita[gy * grid + gx];
            if (v <= esik) continue;
            float siddet = (v - esik) / payda;
            if (siddet > 1.0f) siddet = 1.0f;
            int px0 = ox + (gx * side) / grid;
            int py0 = oy + (gy * side) / grid;
            int px1 = ox + ((gx + 1) * side) / grid;
            int py1 = oy + ((gy + 1) * side) / grid;
            const int serit_h = (h >= 240) ? 32 : 20;
            if (py0 < serit_h) py0 = serit_h;
            if (py1 <= py0) continue;
            int uy0 = py0 >> 1, uy1 = (py1 + 1) >> 1;
            int ux0 = px0 & ~1, ux1 = px1 & ~1;
            if (uy1 > uv_h) uy1 = uv_h;
            if (ux1 > w) ux1 = w;
            for (int uy = uy0; uy < uy1; ++uy) {
                uint8_t *row = uv_plane + (size_t)uy * (size_t)w;
                for (int ux = ux0; ux < ux1; ux += 2) {
                    /* Kırmızıya doğru harmanla: hedef U=84, V=250 */
                    float u_val = (float)row[ux] * (1.0f - 0.65f * siddet) + 84.0f * (0.65f * siddet);
                    float v_val = (float)row[ux + 1] * (1.0f - 0.75f * siddet) + 250.0f * (0.75f * siddet);
                    row[ux] = clamp_u8((int)u_val);
                    row[ux + 1] = clamp_u8((int)v_val);
                }
            }
        }
    }
    return 0;
}

/* 56×56×64 C7x Few-Shot gömmesini 2×2 ortalamayla 28×28×64 L2-normalize int8'e indirger. */
int gem_fewshot_havuz_28_i8(const float *f56_nchw64, int8_t *out_28x64_i8) {
    if (!f56_nchw64 || !out_28x64_i8) return -1;
    const size_t plane = GEM_MAP56 * GEM_MAP56;
    float vec[64];
    for (int y = 0; y < 28; ++y) {
        int y0 = y * 2, y1 = y0 + 1;
        for (int x = 0; x < 28; ++x) {
            int x0 = x * 2, x1 = x0 + 1;
            size_t i00 = (size_t)y0 * GEM_MAP56 + (size_t)x0;
            size_t i01 = (size_t)y0 * GEM_MAP56 + (size_t)x1;
            size_t i10 = (size_t)y1 * GEM_MAP56 + (size_t)x0;
            size_t i11 = (size_t)y1 * GEM_MAP56 + (size_t)x1;
            float s2 = 0.0f;
            for (int c = 0; c < 64; ++c) {
                const float *ch = f56_nchw64 + (size_t)c * plane;
                float m = 0.25f * (ch[i00] + ch[i01] + ch[i10] + ch[i11]);
                vec[c] = m;
                s2 += m * m;
            }
            float inv = 127.0f / sqrtf(s2 > 1e-12f ? s2 : 1e-12f);
            int8_t *dst = out_28x64_i8 + ((size_t)y * 28 + (size_t)x) * 64;
            for (int c = 0; c < 64; ++c) {
                int iv = (int)lrintf(vec[c] * inv);
                if (iv < -127) iv = -127;
                if (iv > 127) iv = 127;
                dst[c] = (int8_t)iv;
            }
        }
    }
    return 0;
}

/* Ağırlıksız C/NEON yerel 28×28×16 yama gömmesi (x86/kartsız yerel Göster-Öğret testi için). */
int gem_yerel_gomme_28_i8(const uint8_t *rgb256, int8_t *out_28x16_i8) {
    if (!rgb256 || !out_28x16_i8) return -1;
    float oz3[GEM_MAP56 * GEM_MAP56 * 3];
    float oz7[GEM_MAP56 * GEM_MAP56 * 3];
    if (gem_renk_ozellik_56(rgb256, 3, oz3) != 0) return -1;
    if (gem_renk_ozellik_56(rgb256, 7, oz7) != 0) return -1;

    float fvec[28 * 28 * 16];
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            float m3[3] = {0}, s3[3] = {0}, m7[3] = {0}, s7[3] = {0};
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    int idx = ((y * 2 + dy) * GEM_MAP56 + (x * 2 + dx)) * 3;
                    for (int c = 0; c < 3; ++c) {
                        m3[c] += 0.25f * oz3[idx + c];
                        m7[c] += 0.25f * oz7[idx + c];
                    }
                }
            }
            for (int dy = 0; dy < 2; ++dy) {
                for (int dx = 0; dx < 2; ++dx) {
                    int idx = ((y * 2 + dy) * GEM_MAP56 + (x * 2 + dx)) * 3;
                    for (int c = 0; c < 3; ++c) {
                        float d3 = oz3[idx + c] - m3[c];
                        float d7 = oz7[idx + c] - m7[c];
                        s3[c] += 0.25f * d3 * d3;
                        s7[c] += 0.25f * d7 * d7;
                    }
                }
            }
            /* Renk farkı (R-G, G-B) 8×8 blok ortalaması */
            int py0 = (y * 2 + GEM_MARGIN) * 4, px0 = (x * 2 + GEM_MARGIN) * 4;
            float rs = 0, gs = 0, bs = 0;
            for (int r = 0; r < 8; ++r) {
                const uint8_t *row = rgb256 + ((size_t)(py0 + r) * GEM_IN_SIZE + (size_t)px0) * 3;
                for (int c = 0; c < 8; ++c) {
                    rs += row[3 * c]; gs += row[3 * c + 1]; bs += row[3 * c + 2];
                }
            }
            float inv64 = 1.0f / (64.0f * 255.0f);
            float *dst = fvec + ((size_t)y * 28 + (size_t)x) * 16;
            for (int c = 0; c < 3; ++c) {
                dst[c]     = m3[c];
                dst[3 + c] = sqrtf(s3[c]);
                dst[6 + c] = m7[c];
                dst[9 + c] = sqrtf(s7[c]);
            }
            dst[12] = fabsf(m3[0] - m7[0]);
            dst[13] = fabsf(m3[1] - m7[1]);
            dst[14] = (rs - gs) * inv64 * 10.0f;
            dst[15] = (gs - bs) * inv64 * 10.0f;
        }
    }
    return gem_l2_nicemle_i8(fvec, 28 * 28, 16, out_28x16_i8);
}

/* Saf-C açgözlü K-Center Coreset seçimi: n_havuz×d içinden en temsili m_hedef×d yamayı seçer. */
int gem_coreset_sec_i8(
    const int8_t *havuz, int n_havuz, int d,
    int m_hedef, int8_t *out_banka
) {
    if (!havuz || !out_banka || n_havuz <= 0 || m_hedef <= 0 || d <= 0) return -1;
    if (n_havuz <= m_hedef) {
        memcpy(out_banka, havuz, (size_t)n_havuz * (size_t)d);
        return n_havuz;
    }
    float *min_uz = (float *)malloc((size_t)n_havuz * sizeof(float));
    float *yeni_uz = (float *)malloc((size_t)n_havuz * sizeof(float));
    if (!min_uz || !yeni_uz) { free(min_uz); free(yeni_uz); return -1; }

    /* İlk merkezi seç */
    memcpy(out_banka, havuz, (size_t)d);
    gem_patchcore_esle_i8(havuz, n_havuz, out_banka, 1, d, min_uz);
    int secilen = 1;

    /* 8'li bloklar hâlinde en uzak yamaları ekleyerek A53'te <0,4 sn'de coreset kur */
    while (secilen < m_hedef) {
        int blok = m_hedef - secilen;
        if (blok > 8) blok = 8;
        for (int b = 0; b < blok; ++b) {
            int best_i = 0;
            float best_v = -1.0f;
            for (int i = 0; i < n_havuz; ++i) {
                if (min_uz[i] > best_v) { best_v = min_uz[i]; best_i = i; }
            }
            min_uz[best_i] = -2.0f;
            memcpy(out_banka + (size_t)(secilen + b) * (size_t)d,
                   havuz + (size_t)best_i * (size_t)d, (size_t)d);
        }
        gem_patchcore_esle_i8(havuz, n_havuz, out_banka + (size_t)secilen * (size_t)d, blok, d, yeni_uz);
        for (int i = 0; i < n_havuz; ++i) {
            if (yeni_uz[i] < min_uz[i]) min_uz[i] = yeni_uz[i];
        }
        secilen += blok;
    }
    free(min_uz);
    free(yeni_uz);
    return secilen;
}
