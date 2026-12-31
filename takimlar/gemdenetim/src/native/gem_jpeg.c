/* GemDenetim v6 — Sıfır-Bağımlılıklı Saf-C NV12 (4:2:0) → Baseline JPEG Kodlayıcı.
 *
 * NV12 zaten JPEG'in doğal YCbCr 4:2:0 renk uzayında olduğundan RGB dönüşümü yapılmaz!
 * Doğrudan Y ve UV düzlemlerinden 16×16 MCU (4×Y + 1×Cb + 1×Cr) 8×8 ayrılabilir DCT +
 * standart ITU-T T.81 (Annex K) Huffman ile tarayıcı uyumlu JPEG bayt akışı üretir.
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    uint8_t *veri;
    size_t uzunluk;
    size_t kapasite;
    uint32_t bit_buf;
    int bit_say;
} JpegYazici;

static void jy_bayt(JpegYazici *j, uint8_t b) {
    if (j->uzunluk >= j->kapasite) {
        size_t yeni = j->kapasite ? j->kapasite * 2 : 65536;
        uint8_t *p = (uint8_t *)realloc(j->veri, yeni);
        if (!p) return;
        j->veri = p;
        j->kapasite = yeni;
    }
    j->veri[j->uzunluk++] = b;
}

static void jy_veri_bayt(JpegYazici *j, uint8_t b) {
    jy_bayt(j, b);
    if (b == 0xFF) jy_bayt(j, 0x00);
}

static void jy_bitler(JpegYazici *j, uint32_t kod, int nbit) {
    j->bit_buf = (j->bit_buf << nbit) | (kod & ((1u << nbit) - 1u));
    j->bit_say += nbit;
    while (j->bit_say >= 8) {
        j->bit_say -= 8;
        jy_veri_bayt(j, (uint8_t)((j->bit_buf >> j->bit_say) & 0xFFu));
    }
}

static void jy_bitir(JpegYazici *j) {
    if (j->bit_say > 0) {
        jy_bitler(j, (1u << (8 - j->bit_say)) - 1u, 8 - j->bit_say);
    }
}

static const uint8_t ZIGZAG[64] = {
     0,  1,  8, 16,  9,  2,  3, 10, 17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34, 27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63
};

static const uint8_t QY_STD[64] = {
    16,11,10,16,24,40,51,61, 12,12,14,19,26,58,60,55,
    14,13,16,24,40,57,69,56, 14,17,22,29,51,87,80,62,
    18,22,37,56,68,109,103,77, 24,35,55,64,81,104,113,92,
    49,64,78,87,103,121,120,101, 72,92,95,98,112,100,103,99
};

static const uint8_t QC_STD[64] = {
    17,18,24,47,99,99,99,99, 18,21,26,66,99,99,99,99,
    24,26,56,99,99,99,99,99, 47,66,99,99,99,99,99,99,
    99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99,
    99,99,99,99,99,99,99,99, 99,99,99,99,99,99,99,99
};

/* Standart ITU-T T.81 Annex K Huffman tabloları */
static const uint8_t BITS_YDC[16]  = {0,1,5,1,1,1,1,1,1,0,0,0,0,0,0,0};
static const uint8_t VALS_YDC[12]  = {0,1,2,3,4,5,6,7,8,9,10,11};
static const uint8_t BITS_CDC[16]  = {0,3,1,1,1,1,1,1,1,1,1,0,0,0,0,0};
static const uint8_t VALS_CDC[12]  = {0,1,2,3,4,5,6,7,8,9,10,11};
static const uint8_t BITS_YAC[16]  = {0,2,1,3,3,2,4,3,5,5,4,4,0,0,1,125};
static const uint8_t VALS_YAC[162] = {
    0x01,0x02,0x03,0x00,0x04,0x11,0x05,0x12,0x21,0x31,0x41,0x06,0x13,0x51,0x61,0x07,
    0x22,0x71,0x14,0x32,0x81,0x91,0xa1,0x08,0x23,0x42,0xb1,0xc1,0x15,0x52,0xd1,0xf0,
    0x24,0x33,0x62,0x72,0x82,0x09,0x0a,0x16,0x17,0x18,0x19,0x1a,0x25,0x26,0x27,0x28,
    0x29,0x2a,0x34,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,0x49,
    0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,0x69,
    0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x83,0x84,0x85,0x86,0x87,0x88,0x89,
    0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,0xa6,0xa7,
    0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,0xc4,0xc5,
    0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,0xe1,0xe2,
    0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf1,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
    0xf9,0xfa
};
static const uint8_t BITS_CAC[16]  = {0,2,1,2,4,4,3,4,7,5,4,4,0,1,2,119};
static const uint8_t VALS_CAC[162] = {
    0x00,0x01,0x02,0x03,0x11,0x04,0x05,0x21,0x31,0x06,0x12,0x41,0x51,0x07,0x61,0x71,
    0x13,0x22,0x32,0x81,0x08,0x14,0x42,0x91,0xa1,0xb1,0xc1,0x09,0x23,0x33,0x52,0xf0,
    0x15,0x62,0x72,0xd1,0x0a,0x16,0x24,0x34,0xe1,0x25,0xf1,0x17,0x18,0x19,0x1a,0x26,
    0x27,0x28,0x29,0x2a,0x35,0x36,0x37,0x38,0x39,0x3a,0x43,0x44,0x45,0x46,0x47,0x48,
    0x49,0x4a,0x53,0x54,0x55,0x56,0x57,0x58,0x59,0x5a,0x63,0x64,0x65,0x66,0x67,0x68,
    0x69,0x6a,0x73,0x74,0x75,0x76,0x77,0x78,0x79,0x7a,0x82,0x83,0x84,0x85,0x86,0x87,
    0x88,0x89,0x8a,0x92,0x93,0x94,0x95,0x96,0x97,0x98,0x99,0x9a,0xa2,0xa3,0xa4,0xa5,
    0xa6,0xa7,0xa8,0xa9,0xaa,0xb2,0xb3,0xb4,0xb5,0xb6,0xb7,0xb8,0xb9,0xba,0xc2,0xc3,
    0xc4,0xc5,0xc6,0xc7,0xc8,0xc9,0xca,0xd2,0xd3,0xd4,0xd5,0xd6,0xd7,0xd8,0xd9,0xda,
    0xe2,0xe3,0xe4,0xe5,0xe6,0xe7,0xe8,0xe9,0xea,0xf2,0xf3,0xf4,0xf5,0xf6,0xf7,0xf8,
    0xf9,0xfa
};

typedef struct { uint16_t kod[256]; uint8_t boy[256]; } HufTablo;
static HufTablo g_ydc, g_cdc, g_yac, g_cac;
static float g_cos[8][8];
static int g_jpeg_hazir = 0;

static void huf_kur(HufTablo *t, const uint8_t bits[16], const uint8_t *vals) {
    memset(t, 0, sizeof(*t));
    uint32_t kod = 0;
    int idx = 0;
    for (int b = 1; b <= 16; ++b) {
        for (int i = 0; i < bits[b - 1]; ++i) {
            uint8_t s = vals[idx++];
            t->kod[s] = (uint16_t)kod;
            t->boy[s] = (uint8_t)b;
            kod++;
        }
        kod <<= 1;
    }
}

static void jpeg_tablo_hazirla(void) {
    if (g_jpeg_hazir) return;
    huf_kur(&g_ydc, BITS_YDC, VALS_YDC);
    huf_kur(&g_cdc, BITS_CDC, VALS_CDC);
    huf_kur(&g_yac, BITS_YAC, VALS_YAC);
    huf_kur(&g_cac, BITS_CAC, VALS_CAC);
    const double pi = 3.14159265358979323846;
    for (int u = 0; u < 8; ++u) {
        double cu = (u == 0) ? 0.35355339059327373 : 0.5;
        for (int x = 0; x < 8; ++x) {
            g_cos[u][x] = (float)(cu * cos((2 * x + 1) * u * pi / 16.0));
        }
    }
    g_jpeg_hazir = 1;
}

static void blok_kodla(JpegYazici *j, const float blk[64], const float inv_q[64],
                       const HufTablo *dc_t, const HufTablo *ac_t, int *prev_dc) {
    float tmp[64];
    for (int r = 0; r < 8; ++r) {
        const float *row = blk + r * 8;
        for (int u = 0; u < 8; ++u) {
            float s = 0.0f;
            for (int x = 0; x < 8; ++x) s += row[x] * g_cos[u][x];
            tmp[r * 8 + u] = s;
        }
    }
    int qcoef[64];
    for (int v = 0; v < 8; ++v) {
        for (int u = 0; u < 8; ++u) {
            float s = 0.0f;
            for (int y = 0; y < 8; ++y) s += tmp[y * 8 + u] * g_cos[v][y];
            int idx = v * 8 + u;
            qcoef[idx] = (int)lrintf(s * inv_q[idx]);
        }
    }
    int dc = qcoef[0] - *prev_dc;
    *prev_dc = qcoef[0];
    int abs_dc = dc < 0 ? -dc : dc;
    int kat = 0;
    while (abs_dc >= (1 << kat)) kat++;
    jy_bitler(j, dc_t->kod[kat], dc_t->boy[kat]);
    if (kat > 0) {
        uint32_t bits = (uint32_t)(dc < 0 ? dc + (1 << kat) - 1 : dc);
        jy_bitler(j, bits, kat);
    }
    int sifir = 0;
    for (int k = 1; k < 64; ++k) {
        int v = qcoef[ZIGZAG[k]];
        if (v == 0) {
            sifir++;
        } else {
            while (sifir >= 16) {
                jy_bitler(j, ac_t->kod[0xF0], ac_t->boy[0xF0]);
                sifir -= 16;
            }
            int av = v < 0 ? -v : v;
            int nb = 0;
            while (av >= (1 << nb)) nb++;
            uint8_t sym = (uint8_t)((sifir << 4) | nb);
            jy_bitler(j, ac_t->kod[sym], ac_t->boy[sym]);
            uint32_t bits = (uint32_t)(v < 0 ? v + (1 << nb) - 1 : v);
            jy_bitler(j, bits, nb);
            sifir = 0;
        }
    }
    if (sifir > 0) {
        jy_bitler(j, ac_t->kod[0x00], ac_t->boy[0x00]);
    }
}

static void dht_yaz(JpegYazici *j, uint8_t sinif_id, const uint8_t bits[16], const uint8_t *vals, int nval) {
    uint16_t len = (uint16_t)(2 + 1 + 16 + nval);
    jy_bayt(j, 0xFF); jy_bayt(j, 0xC4);
    jy_bayt(j, (uint8_t)(len >> 8)); jy_bayt(j, (uint8_t)(len & 0xFF));
    jy_bayt(j, sinif_id);
    for (int i = 0; i < 16; ++i) jy_bayt(j, bits[i]);
    for (int i = 0; i < nval; ++i) jy_bayt(j, vals[i]);
}

/* NV12 (w×h) → doğrudan 4:2:0 Baseline JPEG (malloc'lu tampon döndürür; free ile bırakılır). */
uint8_t *gem_nv12_to_jpeg(
    const uint8_t *y_plane, const uint8_t *uv_plane,
    int w, int h, int kalite, size_t *out_len
) {
    if (!y_plane || !uv_plane || !out_len || w < 16 || h < 16) return NULL;
    jpeg_tablo_hazirla();
    if (kalite < 10) kalite = 10;
    if (kalite > 95) kalite = 95;
    int olcek = (kalite < 50) ? (5000 / kalite) : (200 - 2 * kalite);

    uint8_t qy[64], qc[64];
    float inv_qy[64], inv_qc[64];
    for (int i = 0; i < 64; ++i) {
        int vy = (QY_STD[i] * olcek + 50) / 100;
        int vc = (QC_STD[i] * olcek + 50) / 100;
        if (vy < 1) vy = 1;
        if (vy > 255) vy = 255;
        if (vc < 1) vc = 1;
        if (vc > 255) vc = 255;
        qy[i] = (uint8_t)vy;
        qc[i] = (uint8_t)vc;
        inv_qy[i] = 1.0f / (float)vy;
        inv_qc[i] = 1.0f / (float)vc;
    }

    JpegYazici j = {NULL, 0, 0, 0, 0};
    /* SOI + APP0 */
    static const uint8_t BAS[] = {
        0xFF,0xD8, 0xFF,0xE0,0x00,0x10,'J','F','I','F',0x00,0x01,0x01,0x00,0x00,0x01,0x00,0x01,0x00,0x00
    };
    for (size_t i = 0; i < sizeof(BAS); ++i) jy_bayt(&j, BAS[i]);

    /* DQT (0=Y, 1=C) */
    for (int t = 0; t < 2; ++t) {
        const uint8_t *qt = (t == 0) ? qy : qc;
        jy_bayt(&j, 0xFF); jy_bayt(&j, 0xDB); jy_bayt(&j, 0x00); jy_bayt(&j, 0x43);
        jy_bayt(&j, (uint8_t)t);
        for (int i = 0; i < 64; ++i) jy_bayt(&j, qt[ZIGZAG[i]]);
    }

    /* SOF0 (4:2:0) */
    jy_bayt(&j, 0xFF); jy_bayt(&j, 0xC0); jy_bayt(&j, 0x00); jy_bayt(&j, 0x11);
    jy_bayt(&j, 8);
    jy_bayt(&j, (uint8_t)(h >> 8)); jy_bayt(&j, (uint8_t)(h & 0xFF));
    jy_bayt(&j, (uint8_t)(w >> 8)); jy_bayt(&j, (uint8_t)(w & 0xFF));
    jy_bayt(&j, 3);
    jy_bayt(&j, 1); jy_bayt(&j, 0x22); jy_bayt(&j, 0); /* Y: 2×2 */
    jy_bayt(&j, 2); jy_bayt(&j, 0x11); jy_bayt(&j, 1); /* Cb: 1×1 */
    jy_bayt(&j, 3); jy_bayt(&j, 0x11); jy_bayt(&j, 1); /* Cr: 1×1 */

    /* DHT */
    dht_yaz(&j, 0x00, BITS_YDC, VALS_YDC, 12);
    dht_yaz(&j, 0x10, BITS_YAC, VALS_YAC, 162);
    dht_yaz(&j, 0x01, BITS_CDC, VALS_CDC, 12);
    dht_yaz(&j, 0x11, BITS_CAC, VALS_CAC, 162);

    /* SOS */
    static const uint8_t SOS[] = {
        0xFF,0xDA,0x00,0x0C,0x03, 0x01,0x00, 0x02,0x11, 0x03,0x11, 0x00,0x3F,0x00
    };
    for (size_t i = 0; i < sizeof(SOS); ++i) jy_bayt(&j, SOS[i]);

    int prev_y = 0, prev_cb = 0, prev_cr = 0;
    float yb[64], cbb[64], crb[64];
    const int uv_h = h >> 1;

    for (int my = 0; my < h; my += 16) {
        for (int mx = 0; mx < w; mx += 16) {
            /* 4 Y bloğu (sol-üst, sağ-üst, sol-alt, sağ-alt) */
            for (int by = 0; by < 2; ++by) {
                for (int bx = 0; bx < 2; ++bx) {
                    int oy = my + by * 8, ox = mx + bx * 8;
                    for (int r = 0; r < 8; ++r) {
                        int sy = (oy + r < h) ? (oy + r) : (h - 1);
                        const uint8_t *yr = y_plane + (size_t)sy * (size_t)w;
                        for (int c = 0; c < 8; ++c) {
                            int sx = (ox + c < w) ? (ox + c) : (w - 1);
                            yb[r * 8 + c] = (float)yr[sx] - 128.0f;
                        }
                    }
                    blok_kodla(&j, yb, inv_qy, &g_ydc, &g_yac, &prev_y);
                }
            }
            /* 1 Cb + 1 Cr bloğu (NV12 UV düzleminden doğrudan) */
            int uoy = my >> 1, uox = mx >> 1;
            for (int r = 0; r < 8; ++r) {
                int sy = (uoy + r < uv_h) ? (uoy + r) : (uv_h - 1);
                const uint8_t *uvr = uv_plane + (size_t)sy * (size_t)w;
                for (int c = 0; c < 8; ++c) {
                    int sx = (uox + c < (w >> 1)) ? (uox + c) : ((w >> 1) - 1);
                    cbb[r * 8 + c] = (float)uvr[sx * 2 + 0] - 128.0f;
                    crb[r * 8 + c] = (float)uvr[sx * 2 + 1] - 128.0f;
                }
            }
            blok_kodla(&j, cbb, inv_qc, &g_cdc, &g_cac, &prev_cb);
            blok_kodla(&j, crb, inv_qc, &g_cdc, &g_cac, &prev_cr);
        }
    }

    jy_bitir(&j);
    jy_bayt(&j, 0xFF); jy_bayt(&j, 0xD9); /* EOI */
    *out_len = j.uzunluk;
    return j.veri;
}
