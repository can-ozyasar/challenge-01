/* GemDenetim v5 — Sıfır-Python, Sıfır-ORT, Salt-C/NEON Doğrudan C7x+MMA Üretim İkili Dosyası.
 *
 * Her taze T3 Gemstone O1 (Ubuntu 22.04 aarch64) kartında yalnızca `gcc` ile 0,2 saniyede derlenir.
 * `libvx_tidl_rt.so` üzerinden doğrudan C7x_1 / C7x_2 çalıştırır; Python/ONNX Runtime olmadan
 * ~5 MB RSS bellek ayak izi, SIGTERM/SIGINT TIOVX semafor koruması ve mikrosaniye donanım
 * telemetrisi (cp_in, c7x_proc, cp_out) sunar.
 *
 * Kullanım:
 *   ./gemdenetim_c_rt abi-kontrol [model_dizini]
 *   ./gemdenetim_c_rt hiz-testi [tekrar]
 *   ./gemdenetim_c_rt kart-olcum <model_dizini> [--tek | --cift | --uc-kol] [--uint8] [--artifacts alt] [--tekrar N]
 */

#define _GNU_SOURCE
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* gem_hizli.c sembolleri */
extern const char *gem_hizli_mimari(void);
extern int gem_renk_mahalanobis_56(const uint8_t *rgb256, const float *inv_cov9,
                                   float q_bas, float q_son, int ksize_64, float *out_map56);
extern int gem_rgb256_to_nchw_pad_u8(const uint8_t *rgb256, int pad_ek, uint8_t *out_nchw);
extern int gem_rgb256_to_nchw_pad_f32(const uint8_t *rgb256, int pad_ek, float *out_nchw);
extern int gem_ae_mse_56(const uint8_t *rgb256, const float *rec_nchw64,
                         float q_bas, float q_son, float *out_ae56);
extern int gem_birlestir_ve_skorla(const float *pdn_ham, float q_bas, float q_son,
                                   const float *renk_norm, float w_renk,
                                   const float *ae_norm, float w_ae,
                                   int havuz, float esik, float *out_harita56, float *out_ozet);

/* gem_tidl_rt.c sembolleri */
extern const char *gem_tidl_son_hata(void);
extern void gem_tidl_abi_bilgi(int32_t *tensor_sz, int32_t *params_sz, int32_t *ptr_off, int32_t *stats_off);
extern uint32_t gem_tidl_net_surum(const char *net_bin_yolu);
extern void *gem_tidl_ac(const char *net_bin, const char *io_bin, const char *giris_adi,
                         const char *cikis_adi, int32_t giris_el, int32_t cikis_el,
                         int32_t giris_u8, uint32_t core_num, int32_t prio, const char *sg_ad);
extern int gem_tidl_shared_mem_aktif(const void *oturum);
extern int gem_tidl_calistir(void *oturum, const void *giris, float *cikis, double *out_perf_ms);
extern void gem_tidl_kapat(void *oturum);

static volatile sig_atomic_t g_dur = 0;
static void sinyal_isleyici(int sig) { (void)sig; g_dur = 1; }

static const float VARSAYILAN_INV_COV[9] = {
    2.5258739f,  7.3116927f, -8.768584f,
    7.3116927f, 31.658445f, -22.383556f,
    -8.768584f, -22.383556f, 46.429153f
};

static double simdi_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static double rss_mb_oku(void) {
    FILE *f = fopen("/proc/self/status", "r");
    if (!f) return 0.0;
    char satir[256];
    double mb = 0.0;
    while (fgets(satir, sizeof(satir), f)) {
        if (strncmp(satir, "VmRSS:", 6) == 0) {
            long kb = 0;
            if (sscanf(satir + 6, "%ld", &kb) == 1) mb = (double)kb / 1024.0;
            break;
        }
    }
    fclose(f);
    return mb;
}

static int cmp_dbl(const void *a, const void *b) {
    double da = *(const double *)a, db = *(const double *)b;
    return (da > db) - (da < db);
}

typedef struct {
    const uint8_t *rgb;
    float *renk_out;
} RenkGorev;

static void *renk_isci(void *arg) {
    RenkGorev *r = (RenkGorev *)arg;
    gem_renk_mahalanobis_56(r->rgb, VARSAYILAN_INV_COV, 5.93541f, 13.42622f, 7, r->renk_out);
    return NULL;
}

typedef struct {
    void *oturum;
    const uint8_t *rgb;
    int uint8_mod;
    int adet;
    double *toplam_ms;
    double *c7x_ms;
    int islenen;
} IsciGorev;

static void *cift_isci(void *arg) {
    IsciGorev *g = (IsciGorev *)arg;
    uint8_t *u8_buf = g->uint8_mod ? (uint8_t *)malloc(3 * 260 * 260) : NULL;
    float *f32_buf = !g->uint8_mod ? (float *)malloc(3 * 260 * 260 * sizeof(float)) : NULL;
    float pdn_ham[56 * 56], renk[56 * 56], harita[56 * 56], ozet[9];

    for (int i = 0; i < g->adet && !g_dur; ++i) {
        double t0 = simdi_ms();
        /* C7x çıkarımı çalışırken A53 NEON CIE-Lab renk kolunu eşzamanlı koştur (sıfır seri bekleme!) */
        pthread_t th_renk;
        RenkGorev rg = {g->rgb, renk};
        pthread_create(&th_renk, NULL, renk_isci, &rg);
        double perf[3] = {0, 0, 0};
        int rc;
        if (g->uint8_mod) {
            gem_rgb256_to_nchw_pad_u8(g->rgb, 4, u8_buf);
            rc = gem_tidl_calistir(g->oturum, u8_buf, pdn_ham, perf);
        } else {
            gem_rgb256_to_nchw_pad_f32(g->rgb, 4, f32_buf);
            rc = gem_tidl_calistir(g->oturum, f32_buf, pdn_ham, perf);
        }
        pthread_join(th_renk, NULL);
        if (rc != 0) break;
        gem_birlestir_ve_skorla(pdn_ham, 0.15298f, 0.20654f, renk, 0.5f, NULL, 0.0f, 1, 0.7096f, harita, ozet);
        g->toplam_ms[g->islenen] = simdi_ms() - t0;
        g->c7x_ms[g->islenen] = perf[1];
        g->islenen++;
    }
    free(u8_buf);
    free(f32_buf);
    return NULL;
}

typedef struct {
    void *ae_oturum;
    const uint8_t *rgb;
    float *ae_out;
    int basarili;
} AeGorev;

static void *ae_isci(void *arg) {
    AeGorev *a = (AeGorev *)arg;
    float *x_ae = (float *)malloc(3 * 256 * 256 * sizeof(float));
    float rec64[3 * 64 * 64];
    double perf[3] = {0, 0, 0};
    gem_rgb256_to_nchw_pad_f32(a->rgb, 0, x_ae);
    if (gem_tidl_calistir(a->ae_oturum, x_ae, rec64, perf) == 0) {
        gem_ae_mse_56(a->rgb, rec64, 0.0008f, 0.015f, a->ae_out);
        a->basarili = 1;
    } else {
        a->basarili = 0;
    }
    free(x_ae);
    return NULL;
}

int main(int argc, char **argv) {
    const char *komut = (argc > 1) ? argv[1] : "abi-kontrol";
    if (strcmp(komut, "abi-kontrol") == 0) {
        const char *md = (argc > 2) ? argv[2] : "model";
        int32_t t_sz = 0, p_sz = 0, ptr_off = 0, st_off = 0;
        gem_tidl_abi_bilgi(&t_sz, &p_sz, &ptr_off, &st_off);
        char p_net[512], a_net[512];
        snprintf(p_net, sizeof(p_net), "%s/artifacts/int8/subgraph_0_tidl_net.bin", md);
        snprintf(a_net, sizeof(a_net), "%s/ae/artifacts/ae_int8/subgraph_0_tidl_net.bin", md);
        printf("{\n");
        printf("  \"motor\": \"gemdenetim-c-rt-v5\",\n");
        printf("  \"mimari\": \"%s\",\n", gem_hizli_mimari());
        printf("  \"sifir_python\": true,\n  \"sifir_ort\": true,\n");
        printf("  \"tensor_boyut\": %d, \"params_boyut\": %d, \"ptr_ofset\": %d, \"stats_ofset\": %d,\n",
               t_sz, p_sz, ptr_off, st_off);
        printf("  \"pdn_net_surum\": \"0x%08x\", \"ae_net_surum\": \"0x%08x\",\n",
               gem_tidl_net_surum(p_net), gem_tidl_net_surum(a_net));
        printf("  \"rss_mb\": %.2f\n}\n", rss_mb_oku());
        return (t_sz == 616 && p_sz == 1648) ? 0 : 1;
    }

    if (strcmp(komut, "hiz-testi") == 0) {
        int tekrar = (argc > 2) ? atoi(argv[2]) : 50;
        if (tekrar < 1) tekrar = 50;
        uint8_t *rgb = (uint8_t *)malloc(256 * 256 * 3);
        for (int i = 0; i < 256 * 256 * 3; ++i) rgb[i] = (uint8_t)((i * 37 + 19) % 220 + 18);
        float renk[56 * 56];
        float *f32 = (float *)malloc(3 * 260 * 260 * sizeof(float));
        uint8_t *u8 = (uint8_t *)malloc(3 * 260 * 260);
        double t0 = simdi_ms();
        for (int i = 0; i < tekrar; ++i)
            gem_renk_mahalanobis_56(rgb, VARSAYILAN_INV_COV, 5.93541f, 13.42622f, 7, renk);
        double lab_ms = (simdi_ms() - t0) / tekrar;
        double t1 = simdi_ms();
        for (int i = 0; i < tekrar; ++i) gem_rgb256_to_nchw_pad_f32(rgb, 4, f32);
        double f32_ms = (simdi_ms() - t1) / tekrar;
        double t2 = simdi_ms();
        for (int i = 0; i < tekrar; ++i) gem_rgb256_to_nchw_pad_u8(rgb, 4, u8);
        double u8_ms = (simdi_ms() - t2) / tekrar;
        printf("{\"motor\":\"gemdenetim-c-rt-v5\",\"mimari\":\"%s\",\"cielab_ms\":%.3f,\"pad_f32_ms\":%.3f,\"pad_u8_ms\":%.3f,\"rss_mb\":%.2f}\n",
               gem_hizli_mimari(), lab_ms, f32_ms, u8_ms, rss_mb_oku());
        free(rgb); free(f32); free(u8);
        return 0;
    }

    if (strcmp(komut, "kart-olcum") == 0) {
        signal(SIGINT, sinyal_isleyici);
        signal(SIGTERM, sinyal_isleyici);
        const char *md = (argc > 2) ? argv[2] : "model";
        const char *mod_ad = "tek";
        const char *art_alt = "artifacts/int8";
        const char *ae_alt = "ae/artifacts/ae_int8";
        int u8_mod = 0, tekrar = 50;
        for (int i = 3; i < argc; ++i) {
            if (strcmp(argv[i], "--tek") == 0) mod_ad = "tek";
            else if (strcmp(argv[i], "--cift") == 0) mod_ad = "cift";
            else if (strcmp(argv[i], "--uc-kol") == 0) mod_ad = "uc-kol";
            else if (strcmp(argv[i], "--uint8") == 0) u8_mod = 1;
            else if (strcmp(argv[i], "--tekrar") == 0 && i + 1 < argc) tekrar = atoi(argv[++i]);
            else if (strcmp(argv[i], "--artifacts") == 0 && i + 1 < argc) art_alt = argv[++i];
            else if (strcmp(argv[i], "--ae-artifacts") == 0 && i + 1 < argc) ae_alt = argv[++i];
        }
        char net_p[512], io_p[512];
        snprintf(net_p, sizeof(net_p), "%s/%s/subgraph_0_tidl_net.bin", md, art_alt);
        snprintf(io_p, sizeof(io_p), "%s/%s/subgraph_0_tidl_io_1.bin", md, art_alt);

        uint8_t *rgb = (uint8_t *)malloc(256 * 256 * 3);
        for (int i = 0; i < 256 * 256 * 3; ++i) rgb[i] = (uint8_t)((i * 31 + 17) % 200 + 25);

        if (strcmp(mod_ad, "cift") == 0) {
            void *o1 = gem_tidl_ac(net_p, io_p, "giris", "harita", 3 * 260 * 260, 56 * 56, u8_mod, 1, 0, "subgraph_0");
            void *o2 = gem_tidl_ac(net_p, io_p, "giris", "harita", 3 * 260 * 260, 56 * 56, u8_mod, 2, 0, "subgraph_0");
            if (!o1 || !o2) {
                fprintf(stderr, "HATA (cift C7x): %s\n", gem_tidl_son_hata());
                gem_tidl_kapat(o1); gem_tidl_kapat(o2); free(rgb);
                return 1;
            }
            int n1 = (tekrar + 1) / 2, n2 = tekrar / 2;
            IsciGorev g1 = {o1, rgb, u8_mod, n1, (double *)calloc((size_t)n1, sizeof(double)), (double *)calloc((size_t)n1, sizeof(double)), 0};
            IsciGorev g2 = {o2, rgb, u8_mod, n2, (double *)calloc((size_t)n2, sizeof(double)), (double *)calloc((size_t)n2, sizeof(double)), 0};
            double t_bas = simdi_ms();
            pthread_t th1, th2;
            pthread_create(&th1, NULL, cift_isci, &g1);
            pthread_create(&th2, NULL, cift_isci, &g2);
            pthread_join(th1, NULL);
            pthread_join(th2, NULL);
            double gecen_sn = (simdi_ms() - t_bas) / 1000.0;
            int tot = g1.islenen + g2.islenen;
            double *all_t = (double *)malloc((size_t)(tot > 0 ? tot : 1) * sizeof(double));
            double c7x_sum = 0.0;
            for (int i = 0; i < g1.islenen; ++i) { all_t[i] = g1.toplam_ms[i]; c7x_sum += g1.c7x_ms[i]; }
            for (int i = 0; i < g2.islenen; ++i) { all_t[g1.islenen + i] = g2.toplam_ms[i]; c7x_sum += g2.c7x_ms[i]; }
            qsort(all_t, (size_t)tot, sizeof(double), cmp_dbl);
            printf("{\"motor\":\"gemdenetim-c-rt-cift-c7x\",\"mimari\":\"%s\",\"giris\":\"%s\",\"shared_mem\":%s,"
                   "\"islenen\":%d,\"fps\":%.2f,\"p50_ms\":%.2f,\"p95_ms\":%.2f,\"ort_c7x_ms\":%.2f,\"rss_mb\":%.2f}\n",
                   gem_hizli_mimari(), u8_mod ? "uint8" : "float32", gem_tidl_shared_mem_aktif(o1) ? "true" : "false",
                   tot, tot / (gecen_sn > 1e-6 ? gecen_sn : 1e-6),
                   tot > 0 ? all_t[tot / 2] : 0.0, tot > 0 ? all_t[(tot * 95) / 100] : 0.0,
                   tot > 0 ? c7x_sum / tot : 0.0, rss_mb_oku());
            free(all_t); free(g1.toplam_ms); free(g1.c7x_ms); free(g2.toplam_ms); free(g2.c7x_ms);
            gem_tidl_kapat(o1); gem_tidl_kapat(o2); free(rgb);
            return 0;
        }

        void *pdn = gem_tidl_ac(net_p, io_p, "giris", "harita", 3 * 260 * 260, 56 * 56, u8_mod, 1, 0, "subgraph_0");
        if (!pdn) {
            fprintf(stderr, "HATA (C7x_1): %s\n", gem_tidl_son_hata());
            free(rgb);
            return 1;
        }
        void *ae = NULL;
        if (strcmp(mod_ad, "uc-kol") == 0) {
            char ae_net[512], ae_io[512];
            snprintf(ae_net, sizeof(ae_net), "%s/%s/subgraph_0_tidl_net.bin", md, ae_alt);
            snprintf(ae_io, sizeof(ae_io), "%s/%s/subgraph_0_tidl_io_1.bin", md, ae_alt);
            ae = gem_tidl_ac(ae_net, ae_io, "goruntu", "/ae/dec4/dec4.2/Conv_output_0",
                             3 * 256 * 256, 3 * 64 * 64, 0, 2, 0, "subgraph_0");
        }
        uint8_t *u8_b = u8_mod ? (uint8_t *)malloc(3 * 260 * 260) : NULL;
        float *f32_b = !u8_mod ? (float *)malloc(3 * 260 * 260 * sizeof(float)) : NULL;
        float pdn_ham[56 * 56], renk[56 * 56], ae_h[56 * 56], harita[56 * 56], ozet[9];
        double *sureler = (double *)calloc((size_t)tekrar, sizeof(double));
        double c7x_sum = 0.0, in_sum = 0.0, out_sum = 0.0;

        /* Isınma */
        double perf0[3];
        if (u8_mod) { gem_rgb256_to_nchw_pad_u8(rgb, 4, u8_b); gem_tidl_calistir(pdn, u8_b, pdn_ham, perf0); }
        else { gem_rgb256_to_nchw_pad_f32(rgb, 4, f32_b); gem_tidl_calistir(pdn, f32_b, pdn_ham, perf0); }

        double t_bas = simdi_ms();
        int tot = 0;
        for (int i = 0; i < tekrar && !g_dur; ++i) {
            double t0 = simdi_ms();
            pthread_t th_renk, th_ae;
            RenkGorev rg = {rgb, renk};
            AeGorev ag = {ae, rgb, ae_h, 0};
            pthread_create(&th_renk, NULL, renk_isci, &rg);
            if (ae) pthread_create(&th_ae, NULL, ae_isci, &ag);
            double perf[3] = {0, 0, 0};
            int rc;
            if (u8_mod) { gem_rgb256_to_nchw_pad_u8(rgb, 4, u8_b); rc = gem_tidl_calistir(pdn, u8_b, pdn_ham, perf); }
            else { gem_rgb256_to_nchw_pad_f32(rgb, 4, f32_b); rc = gem_tidl_calistir(pdn, f32_b, pdn_ham, perf); }
            pthread_join(th_renk, NULL);
            if (ae) pthread_join(th_ae, NULL);
            if (rc != 0) break;
            gem_birlestir_ve_skorla(pdn_ham, 0.15298f, 0.20654f, renk, 0.5f,
                                    (ae && ag.basarili) ? ae_h : NULL, (ae && ag.basarili) ? 0.25f : 0.0f,
                                    1, 0.7096f, harita, ozet);
            sureler[tot++] = simdi_ms() - t0;
            in_sum += perf[0]; c7x_sum += perf[1]; out_sum += perf[2];
        }
        double gecen_sn = (simdi_ms() - t_bas) / 1000.0;
        qsort(sureler, (size_t)tot, sizeof(double), cmp_dbl);
        printf("{\"motor\":\"gemdenetim-c-rt-%s\",\"mimari\":\"%s\",\"giris\":\"%s\",\"shared_mem\":%s,"
               "\"ae_c7x2\":%s,\"islenen\":%d,\"fps\":%.2f,\"p50_ms\":%.2f,\"p95_ms\":%.2f,"
               "\"ort_c7x_ms\":%.2f,\"ort_cp_in_ms\":%.3f,\"ort_cp_out_ms\":%.3f,\"rss_mb\":%.2f}\n",
               mod_ad, gem_hizli_mimari(), u8_mod ? "uint8" : "float32",
               gem_tidl_shared_mem_aktif(pdn) ? "true" : "false", ae ? "true" : "false",
               tot, tot / (gecen_sn > 1e-6 ? gecen_sn : 1e-6),
               tot > 0 ? sureler[tot / 2] : 0.0, tot > 0 ? sureler[(tot * 95) / 100] : 0.0,
               tot > 0 ? c7x_sum / tot : 0.0, tot > 0 ? in_sum / tot : 0.0, tot > 0 ? out_sum / tot : 0.0,
               rss_mb_oku());
        free(sureler); free(u8_b); free(f32_b); free(rgb);
        gem_tidl_kapat(ae); gem_tidl_kapat(pdn);
        return 0;
    }

    fprintf(stderr, "Kullanım: %s <abi-kontrol|hiz-testi|kart-olcum> [argümanlar]\n", argv[0]);
    return 2;
}
