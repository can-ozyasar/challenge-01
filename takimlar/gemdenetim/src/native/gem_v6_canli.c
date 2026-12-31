/* GemDenetim v6 — Sıfır-Python, Sıfır-ORT, Sıfır-OpenCV Tek-İkili Canlı Video +
 * Kart Üstü "Göster-Öğret" Few-Shot + Wave5 H.264 + Gömülü C HTTP/MJPEG SCADA Motoru.
 *
 * Tek bir C99/NEON ikili dosyası (`gemdenetim_v6_canli`, yalnızca `-ldl -lpthread -lm`) ile:
 *   1) Canlı video dosyasını (MP4/MOV/MKV) veya V4L2 kamerayı NV12 akışı olarak okur
 *      (T3 Gemstone O1'de Wave5 v4l2h264dec donanım çözücüsü, x86_64'te ffmpeg).
 *   2) İki canlı yapay zekâ modunu çalıştırır:
 *        - `--mod goster-ogret`: İlk K sağlam video karesinden (varsayılan 10) kart üzerinde
 *          ~1,25 saniyede `fewshot_64d_u8` (11/11 C7x uint8) + 4-çekirdek NEON int16 PatchCore
 *          + Saf-C açgözlü K-Center Coreset ile HİÇ GÖRÜLMEMİŞ ürünü öğrenir; hemen ardından
 *          canlı kusur tespiti, NV12 kırmızı ısı haritası ve kusur kutusu çizimine geçer.
 *        - `--mod uretim`: `v5_odd_u8` (23/23 C7x uint8) || paralel A53 NEON CIE-Lab hattını
 *          canlı video karelerinde koşturur.
 *   3) Sıfır RGB dönüşümüyle doğrudan NV12 Y/UV düzlemine ısı bindirmesi + HUD çizer,
 *      eşzamanlı olarak:
 *        a) Wave5 donanım H.264 (`v4l2h264enc`) veya x264 ile çıktı MP4 kaydeder,
 *        b) Gömülü çok-iş-parçacıklı C HTTP sunucusuyla (`/`, `/mjpeg`, `/durum`,
 *           `POST /yeniden-ogren`) saf-C NV12→JPEG canlı SCADA yayını yapar.
 *
 * Kullanım:
 *   ./gemdenetim_v6_canli --mod goster-ogret --kaynak video.mp4 --web-port 8765 --cikti-video out.mp4
 *   ./gemdenetim_v6_canli --mod uretim --kaynak video.mp4 --model-dizini model/v5 --web-port 8765
 */

#define _GNU_SOURCE
#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <math.h>
#include <netinet/in.h>
#include <pthread.h>
#include <signal.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

/* ---- gem_hizli.c sembolleri ---- */
extern const char *gem_hizli_mimari(void);
extern int gem_nv12_kare_rgb256(const uint8_t *y_p, const uint8_t *uv_p, int src_w, int src_h, uint8_t *out_rgb256);
extern int gem_rgb256_to_nchw_pad_u8(const uint8_t *rgb256, int pad_ek, uint8_t *out_nchw);
extern int gem_renk_mahalanobis_56(const uint8_t *rgb256, const float *inv_cov9,
                                   float q_bas, float q_son, int ksize_64, float *out_map56);
extern int gem_birlestir_ve_skorla(const float *pdn_ham, float q_bas, float q_son,
                                   const float *renk_norm, float w_renk,
                                   const float *ae_norm, float w_ae,
                                   int havuz, float esik, float *out_harita56, float *out_ozet);
extern int gem_patchcore_esle_i8(const int8_t *sorgu, int n_sorgu,
                                 const int8_t *banka, int n_banka,
                                 int d, float *out_uzaklik);
extern int gem_nv12_hud_ciz(uint8_t *y_p, uint8_t *uv_p, int w, int h, int anormal,
                            float kx0, float ky0, float kx1, float ky1,
                            float tx, float ty, const char *metin);
extern int gem_nv12_isi_bindirme(uint8_t *uv_p, int w, int h, const float *harita, int grid, float esik);
extern int gem_fewshot_havuz_28_i8(const float *f56_nchw64, int8_t *out_28x64_i8);
extern int gem_yerel_gomme_28_i8(const uint8_t *rgb256, int8_t *out_28x16_i8);
extern int gem_coreset_sec_i8(const int8_t *havuz, int n_havuz, int d, int m_hedef, int8_t *out_banka);

/* ---- gem_tidl_rt.c sembolleri ---- */
extern const char *gem_tidl_son_hata(void);
extern void *gem_tidl_ac(const char *net_bin, const char *io_bin, const char *giris_adi,
                         const char *cikis_adi, int32_t giris_el, int32_t cikis_el,
                         int32_t giris_u8, uint32_t core_num, int32_t prio, const char *sg_ad);
extern int gem_tidl_calistir(void *oturum, const void *giris, float *cikis, double *out_perf_ms);
extern void gem_tidl_kapat(void *oturum);

/* ---- gem_jpeg.c sembolü ---- */
extern uint8_t *gem_nv12_to_jpeg(const uint8_t *y_p, const uint8_t *uv_p,
                                 int w, int h, int kalite, size_t *out_len);

/* ---- Sabitler & Sinyaller ---- */
#define FAZ_OGRENIYOR 0
#define FAZ_CANLI     1

static volatile sig_atomic_t g_dur = 0;
static volatile sig_atomic_t g_yeniden_ogren = 0;

static void sinyal_isleyici(int sig) {
    (void)sig;
    g_dur = 1;
}

static const float VARSAYILAN_INV_COV[9] = {
    2.5258739f,  7.3116927f, -8.768584f,
    7.3116927f, 31.658445f, -22.383556f,
    -8.768584f, -22.383556f, 46.429153f
};

/* ---- Zamanlama ve Donanım Telemetri Yardımcıları ---- */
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

static double soc_sicaklik_oku(void) {
    double en_yuksek = -1.0;
    for (int i = 0; i < 8; ++i) {
        char yol[128];
        snprintf(yol, sizeof(yol), "/sys/class/thermal/thermal_zone%d/temp", i);
        FILE *f = fopen(yol, "r");
        if (!f) continue;
        long mdeg = 0;
        if (fscanf(f, "%ld", &mdeg) == 1) {
            double c = (mdeg > 1000) ? ((double)mdeg / 1000.0) : (double)mdeg;
            if (c > en_yuksek && c < 130.0) en_yuksek = c;
        }
        fclose(f);
    }
    return en_yuksek;
}

static void hdc2010_oku(double *out_c, double *out_nem) {
    *out_c = -1.0;
    *out_nem = -1.0;
    DIR *d = opendir("/sys/bus/iio/devices");
    if (!d) return;
    struct dirent *ent;
    while ((ent = readdir(d)) != NULL) {
        if (strncmp(ent->d_name, "iio:device", 10) != 0) continue;
        char yol[384], ad[64] = "";
        snprintf(yol, sizeof(yol), "/sys/bus/iio/devices/%s/name", ent->d_name);
        FILE *f = fopen(yol, "r");
        if (!f) continue;
        if (fgets(ad, sizeof(ad), f)) {
            if (strstr(ad, "hdc2010") || strstr(ad, "hdc20")) {
                fclose(f);
                double raw_t = 0, off_t = 0, sc_t = 0;
                double raw_h = 0, sc_h = 0;
                char p[384];
                snprintf(p, sizeof(p), "/sys/bus/iio/devices/%s/in_temp_raw", ent->d_name);
                FILE *ft = fopen(p, "r"); if (ft) { if (fscanf(ft, "%lf", &raw_t) != 1) raw_t = 0; fclose(ft); }
                snprintf(p, sizeof(p), "/sys/bus/iio/devices/%s/in_temp_offset", ent->d_name);
                ft = fopen(p, "r"); if (ft) { if (fscanf(ft, "%lf", &off_t) != 1) off_t = 0; fclose(ft); }
                snprintf(p, sizeof(p), "/sys/bus/iio/devices/%s/in_temp_scale", ent->d_name);
                ft = fopen(p, "r"); if (ft) { if (fscanf(ft, "%lf", &sc_t) != 1) sc_t = 0; fclose(ft); }
                if (sc_t > 0.0) *out_c = (raw_t + off_t) * sc_t / 1000.0;

                snprintf(p, sizeof(p), "/sys/bus/iio/devices/%s/in_humidityrelative_raw", ent->d_name);
                ft = fopen(p, "r"); if (ft) { if (fscanf(ft, "%lf", &raw_h) != 1) raw_h = 0; fclose(ft); }
                snprintf(p, sizeof(p), "/sys/bus/iio/devices/%s/in_humidityrelative_scale", ent->d_name);
                ft = fopen(p, "r"); if (ft) { if (fscanf(ft, "%lf", &sc_h) != 1) sc_h = 0; fclose(ft); }
                if (sc_h > 0.0) *out_nem = raw_h * sc_h / 1000.0;
                closedir(d);
                return;
            }
        }
        fclose(f);
    }
    closedir(d);
}

static int yol_guvenli_mi(const char *s) {
    if (!s || !s[0]) return 0;
    for (const char *p = s; *p; ++p) {
        if (*p == '\'' || *p == ';' || *p == '$' || *p == '`' || *p == '\n' || *p == '\r' || *p == '|') {
            return 0;
        }
    }
    return 1;
}

#if defined(__aarch64__)
static int komut_var_mi(const char *ad) {
    char cmd[256];
    snprintf(cmd, sizeof(cmd), "command -v %s >/dev/null 2>&1", ad);
    return system(cmd) == 0;
}
#endif

/* ---- Paylaşılan Canlı Durum + JPEG Akış Tamponu ---- */
typedef struct {
    pthread_mutex_t kilit;
    pthread_cond_t yeni_kare_kosul;

    uint8_t *son_jpeg;
    size_t son_jpeg_len;
    uint64_t kare_sira;

    char motor[64];
    char mod[32];
    char faz[32];
    int egit_ilerleme;
    int egit_hedef;
    int kare_no;
    int kusurlu_kare;
    int anormal;
    double skor;
    double esik;
    double fps;
    double c7x_ms;
    double esleme_ms;
    double toplam_ms;
    double ogrenme_ms;
    double rss_mb;
    double sicaklik_c;
    double hdc2010_c;
    double hdc2010_nem;
    int genislik;
    int yukseklik;
} CanliDurum;

static CanliDurum g_durum;

static void durum_baslat(void) {
    memset(&g_durum, 0, sizeof(g_durum));
    pthread_mutex_init(&g_durum.kilit, NULL);
    pthread_cond_init(&g_durum.yeni_kare_kosul, NULL);
    g_durum.sicaklik_c = -1.0;
    g_durum.hdc2010_c = -1.0;
    g_durum.hdc2010_nem = -1.0;
}

static void durum_jpeg_guncelle(uint8_t *jpeg_buf, size_t jpeg_len) {
    if (!jpeg_buf || jpeg_len == 0) return;
    pthread_mutex_lock(&g_durum.kilit);
    free(g_durum.son_jpeg);
    g_durum.son_jpeg = jpeg_buf;
    g_durum.son_jpeg_len = jpeg_len;
    g_durum.kare_sira++;
    pthread_cond_broadcast(&g_durum.yeni_kare_kosul);
    pthread_mutex_unlock(&g_durum.kilit);
}

/* ---- Gömülü Saf-C Endüstriyel SCADA Web Arayüzü ---- */
static const char SCADA_HTML[] =
"<!doctype html><html lang=\"tr\"><head><meta charset=\"utf-8\">"
"<meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">"
"<title>GemDenetim v6 | Sıfır-Python C/NEON + C7x Canlı SCADA</title>"
"<style>"
":root{--bg:#0b0f17;--card:#131a26;--bd:#223047;--txt:#e8eef7;--mut:#8fa3bf;--ok:#16c47f;--err:#ff4757;--warn:#f5a623;--acc:#38bdf8;}"
"*{box-sizing:border-box;margin:0;padding:0}body{background:var(--bg);color:var(--txt);font-family:system-ui,-apple-system,sans-serif;padding:16px;}"
".ust{display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px;padding:12px 16px;background:var(--card);border:1px solid var(--bd);border-radius:12px;}"
".baslik{font-size:18px;font-weight:700;letter-spacing:.3px}.alt{font-size:12px;color:var(--mut);margin-top:2px}"
".rozet{padding:8px 16px;border-radius:999px;font-weight:800;font-size:14px;letter-spacing:.6px;}"
".ok{background:rgba(22,196,127,.18);color:var(--ok);border:1px solid var(--ok)}"
".err{background:rgba(255,71,87,.2);color:var(--err);border:1px solid var(--err)}"
".warn{background:rgba(245,166,35,.2);color:var(--warn);border:1px solid var(--warn)}"
".izgara{display:grid;grid-template-columns:minmax(320px,2fr) minmax(280px,1fr);gap:14px}"
"@media(max-width:900px){.izgara{grid-template-columns:1fr}}"
".kart{background:var(--card);border:1px solid var(--bd);border-radius:12px;padding:14px}"
".video-kutu{position:relative;border-radius:8px;overflow:hidden;background:#05070b;min-height:240px;display:flex;align-items:center;justify-content:center}"
".video-kutu img{width:100%;height:auto;display:block}"
".metrikler{display:grid;grid-template-columns:repeat(2,1fr);gap:10px;margin-bottom:12px}"
".m{background:#0e141f;border:1px solid var(--bd);border-radius:10px;padding:10px}"
".m .k{font-size:11px;color:var(--mut);text-transform:uppercase;letter-spacing:.4px}"
".m .v{font-size:20px;font-weight:700;margin-top:4px;font-variant-numeric:tabular-nums}"
".grafik{background:#0e141f;border:1px solid var(--bd);border-radius:10px;padding:10px;margin-bottom:12px}"
"svg{width:100%;height:110px;display:block}"
"button{width:100%;padding:11px 14px;border:none;border-radius:10px;background:linear-gradient(135deg,#0284c7,#2563eb);color:#fff;font-weight:700;font-size:14px;cursor:pointer}"
"button:hover{filter:brightness(1.1)}button:active{transform:scale(.99)}"
".bilgi{margin-top:10px;font-size:12px;color:var(--mut);line-height:1.5}"
"</style></head><body>"
"<div class=\"ust\"><div><div class=\"baslik\">GemDenetim v6 — Sıfır-Python C/NEON + C7x Canlı Denetim</div>"
"<div class=\"alt\" id=\"motorAlt\">Motor yükleniyor...</div></div>"
"<div id=\"rozet\" class=\"rozet warn\">BAĞLANIYOR</div></div>"
"<div class=\"izgara\">"
"<div class=\"kart\"><div class=\"video-kutu\"><img src=\"/mjpeg\" alt=\"Canli NV12 MJPEG Akisi\"></div></div>"
"<div class=\"kart\">"
"<div class=\"metrikler\">"
"<div class=\"m\"><div class=\"k\">Anomali Skoru</div><div class=\"v\" id=\"vSkor\">0.000</div></div>"
"<div class=\"m\"><div class=\"k\">Karar Eşiği</div><div class=\"v\" id=\"vEsik\">0.000</div></div>"
"<div class=\"m\"><div class=\"k\">Akış Hızı</div><div class=\"v\" id=\"vFps\">0.0 FPS</div></div>"
"<div class=\"m\"><div class=\"k\">C7x / Eşleme</div><div class=\"v\" id=\"vMs\">0.0 ms</div></div>"
"<div class=\"m\"><div class=\"k\">Süreç RAM (RSS)</div><div class=\"v\" id=\"vRss\">0.0 MB</div></div>"
"<div class=\"m\"><div class=\"k\">SoC Sıcaklık</div><div class=\"v\" id=\"vTemp\">--</div></div>"
"<div class=\"m\"><div class=\"k\">Kusurlu / Toplam</div><div class=\"v\" id=\"vSay\">0 / 0</div></div>"
"<div class=\"m\"><div class=\"k\">Öğrenme Süresi</div><div class=\"v\" id=\"vOgr\">--</div></div>"
"</div>"
"<div class=\"grafik\"><div style=\"font-size:11px;color:var(--mut);margin-bottom:4px\">CANLI ANOMALİ SKORU (KESİKLİ ÇİZGİ = EŞİK)</div>"
"<svg id=\"svg\" viewBox=\"0 0 300 100\" preserveAspectRatio=\"none\">"
"<line id=\"esikCizgi\" x1=\"0\" y1=\"50\" x2=\"300\" y2=\"50\" stroke=\"#ff4757\" stroke-dasharray=\"4,4\" stroke-width=\"1.2\"/>"
"<polyline id=\"skorCizgi\" fill=\"none\" stroke=\"#38bdf8\" stroke-width=\"2\" points=\"\"/>"
"</svg></div>"
"<button onclick=\"yenidenOgren()\">Yeni Ürün Öğret (Canlı Göster-Öğret)</button>"
"<div class=\"bilgi\" id=\"bilgi\">Saf-C NV12→JPEG MJPEG akışı + Zero-Copy NV12 HUD aktif.</div>"
"</div></div>"
"<script>"
"const gecmis=[];"
"async function yenidenOgren(){"
"  const r=await fetch('/yeniden-ogren',{method:'POST'});"
"  const j=await r.json();document.getElementById('bilgi').textContent=j.mesaj||'Tetiklendi';"
"}"
"function grafikCiz(esik){"
"  if(!gecmis.length)return;"
"  const maxV=Math.max(esik*1.8,...gecmis,0.05);"
"  const pts=gecmis.map((v,i)=>`${(i/Math.max(1,gecmis.length-1))*300},${100-Math.min(98,(v/maxV)*95)}`).join(' ');"
"  document.getElementById('skorCizgi').setAttribute('points',pts);"
"  const ey=100-Math.min(98,(esik/maxV)*95);"
"  const ec=document.getElementById('esikCizgi');ec.setAttribute('y1',ey);ec.setAttribute('y2',ey);"
"}"
"async function guncelle(){"
"  try{"
"    const r=await fetch('/durum');const d=await r.json();"
"    document.getElementById('motorAlt').textContent=`Motor: ${d.motor} | Mod: ${d.mod} | ${d.genislik}x${d.yukseklik} NV12`;"
"    const rz=document.getElementById('rozet');"
"    if(d.faz==='OGRENIYOR'){rz.className='rozet warn';rz.textContent=`ÖĞRENİLİYOR ${d.egit_ilerleme}/${d.egit_hedef}`;}"
"    else if(d.anormal){rz.className='rozet err';rz.textContent='KUSUR TESPİT EDİLDİ';}"
"    else{rz.className='rozet ok';rz.textContent='SAĞLAM ÜRÜN';}"
"    document.getElementById('vSkor').textContent=d.skor.toFixed(4);"
"    document.getElementById('vEsik').textContent=d.esik.toFixed(4);"
"    document.getElementById('vFps').textContent=d.fps.toFixed(1)+' FPS';"
"    document.getElementById('vMs').textContent=`${d.c7x_ms.toFixed(1)} / ${d.esleme_ms.toFixed(1)} ms`;"
"    document.getElementById('vRss').textContent=d.rss_mb.toFixed(1)+' MB';"
"    document.getElementById('vTemp').textContent=d.sicaklik_c>0?d.sicaklik_c.toFixed(1)+' °C':'--';"
"    document.getElementById('vSay').textContent=`${d.kusurlu_kare} / ${d.kare_no}`;"
"    document.getElementById('vOgr').textContent=d.ogrenme_ms>0?(d.ogrenme_ms/1000).toFixed(2)+' sn':'--';"
"    if(d.faz==='CANLI'){gecmis.push(d.skor);if(gecmis.length>80)gecmis.shift();grafikCiz(d.esik);}"
"  }catch(e){}"
"}"
"setInterval(guncelle,250);guncelle();"
"</script></body></html>";

static int tam_yaz(int fd, const void *buf, size_t len) {
    const uint8_t *p = (const uint8_t *)buf;
    size_t kalan = len;
    while (kalan > 0) {
        ssize_t n = send(fd, p, kalan, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return -1;
        }
        p += n;
        kalan -= (size_t)n;
    }
    return 0;
}

static void *http_istemci_isci(void *arg) {
    int fd = *(int *)arg;
    free(arg);

    struct timeval tv = {3, 0};
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    char req[2048];
    ssize_t n = recv(fd, req, sizeof(req) - 1, 0);
    if (n <= 0) { close(fd); return NULL; }
    req[n] = '\0';

    if (strncmp(req, "GET /mjpeg", 10) == 0) {
        const char *hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=gemframe\r\n"
            "Cache-Control: no-cache, no-store, must-revalidate\r\n"
            "Connection: close\r\n\r\n";
        if (tam_yaz(fd, hdr, strlen(hdr)) != 0) { close(fd); return NULL; }

        uint64_t son_sira = 0;
        while (!g_dur) {
            uint8_t *kopya = NULL;
            size_t klen = 0;
            pthread_mutex_lock(&g_durum.kilit);
            if (g_durum.kare_sira == son_sira && !g_dur) {
                struct timespec ts;
                clock_gettime(CLOCK_REALTIME, &ts);
                ts.tv_nsec += 250000000L;
                if (ts.tv_nsec >= 1000000000L) { ts.tv_sec++; ts.tv_nsec -= 1000000000L; }
                pthread_cond_timedwait(&g_durum.yeni_kare_kosul, &g_durum.kilit, &ts);
            }
            if (g_durum.son_jpeg && g_durum.son_jpeg_len > 0 && g_durum.kare_sira != son_sira) {
                klen = g_durum.son_jpeg_len;
                kopya = (uint8_t *)malloc(klen);
                if (kopya) memcpy(kopya, g_durum.son_jpeg, klen);
                son_sira = g_durum.kare_sira;
            }
            pthread_mutex_unlock(&g_durum.kilit);

            if (kopya) {
                char parca[160];
                int plen = snprintf(parca, sizeof(parca),
                    "--gemframe\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n", klen);
                int hata = tam_yaz(fd, parca, (size_t)plen) != 0
                        || tam_yaz(fd, kopya, klen) != 0
                        || tam_yaz(fd, "\r\n", 2) != 0;
                free(kopya);
                if (hata) break;
            }
        }
    } else if (strncmp(req, "GET /durum", 10) == 0) {
        char govde[1024];
        pthread_mutex_lock(&g_durum.kilit);
        int glen = snprintf(govde, sizeof(govde),
            "{\"motor\":\"%s\",\"mod\":\"%s\",\"faz\":\"%s\","
            "\"egit_ilerleme\":%d,\"egit_hedef\":%d,"
            "\"kare_no\":%d,\"kusurlu_kare\":%d,\"anormal\":%s,"
            "\"skor\":%.5f,\"esik\":%.5f,\"fps\":%.2f,"
            "\"c7x_ms\":%.2f,\"esleme_ms\":%.2f,\"toplam_ms\":%.2f,"
            "\"ogrenme_ms\":%.2f,\"rss_mb\":%.2f,\"sicaklik_c\":%.2f,"
            "\"hdc2010_c\":%.2f,\"hdc2010_nem\":%.2f,"
            "\"genislik\":%d,\"yukseklik\":%d}",
            g_durum.motor, g_durum.mod, g_durum.faz,
            g_durum.egit_ilerleme, g_durum.egit_hedef,
            g_durum.kare_no, g_durum.kusurlu_kare, g_durum.anormal ? "true" : "false",
            g_durum.skor, g_durum.esik, g_durum.fps,
            g_durum.c7x_ms, g_durum.esleme_ms, g_durum.toplam_ms,
            g_durum.ogrenme_ms, g_durum.rss_mb, g_durum.sicaklik_c,
            g_durum.hdc2010_c, g_durum.hdc2010_nem,
            g_durum.genislik, g_durum.yukseklik);
        pthread_mutex_unlock(&g_durum.kilit);

        char yanit[1400];
        int ylen = snprintf(yanit, sizeof(yanit),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            "Cache-Control: no-cache\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s",
            glen, govde);
        tam_yaz(fd, yanit, (size_t)ylen);
    } else if (strncmp(req, "POST /yeniden-ogren", 19) == 0) {
        g_yeniden_ogren = 1;
        const char *govde = "{\"ok\":true,\"mesaj\":\"Canli yeniden ogrenme tetiklendi (sonraki K saglam kare)\"}";
        char yanit[512];
        int ylen = snprintf(yanit, sizeof(yanit),
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
            "Content-Length: %zu\r\nConnection: close\r\n\r\n%s",
            strlen(govde), govde);
        tam_yaz(fd, yanit, (size_t)ylen);
    } else if (strncmp(req, "GET / ", 6) == 0 || strncmp(req, "GET /index.html", 15) == 0) {
        char hdr[256];
        size_t hlen = sizeof(SCADA_HTML) - 1;
        int nlen = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
            "Content-Length: %zu\r\nConnection: close\r\n\r\n", hlen);
        tam_yaz(fd, hdr, (size_t)nlen);
        tam_yaz(fd, SCADA_HTML, hlen);
    } else {
        const char *nf = "HTTP/1.1 404 Not Found\r\nContent-Length: 9\r\nConnection: close\r\n\r\nBulunamadi";
        tam_yaz(fd, nf, strlen(nf));
    }
    close(fd);
    return NULL;
}

typedef struct {
    int port;
    int srv_fd;
} HttpArg;

static void *http_sunucu_isci(void *arg) {
    HttpArg *ha = (HttpArg *)arg;
    while (!g_dur) {
        fd_set rfds;
        FD_ZERO(&rfds);
        FD_SET(ha->srv_fd, &rfds);
        struct timeval tv = {0, 200000}; /* 200 ms */
        int r = select(ha->srv_fd + 1, &rfds, NULL, NULL, &tv);
        if (r <= 0) continue;
        struct sockaddr_in cli;
        socklen_t clen = sizeof(cli);
        int cfd = accept(ha->srv_fd, (struct sockaddr *)&cli, &clen);
        if (cfd < 0) continue;
        int *pfd = (int *)malloc(sizeof(int));
        if (!pfd) { close(cfd); continue; }
        *pfd = cfd;
        pthread_t th;
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
        if (pthread_create(&th, &attr, http_istemci_isci, pfd) != 0) {
            close(cfd);
            free(pfd);
        }
        pthread_attr_destroy(&attr);
    }
    return NULL;
}

static int http_sunucu_ac(int port) {
    int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int bir = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &bir, sizeof(bir));
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons((uint16_t)port);
    if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(fd, 16) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

/* ---- Video Kaynağı (NV12) ve Çıktı (Wave5 H.264 / libx264) Boruları ---- */
static FILE *kaynak_borusu_ac(const char *kaynak, int w, int h, int *gst_kullanildi) {
    *gst_kullanildi = 0;
    if (strcmp(kaynak, "-") == 0) return stdin;
    if (!yol_guvenli_mi(kaynak)) {
        fprintf(stderr, "[gemdenetim-v6] Guvensiz dosya yolu reddedildi: %s\n", kaynak);
        return NULL;
    }
    char cmd[1024];
#if defined(__aarch64__)
    if (komut_var_mi("gst-launch-1.0")) {
        if (strncmp(kaynak, "v4l2:", 5) == 0) {
            snprintf(cmd, sizeof(cmd),
                "gst-launch-1.0 -q v4l2src device='%s' ! videoconvert ! videoscale ! "
                "video/x-raw,format=NV12,width=%d,height=%d ! fdsink fd=1 2>/dev/null",
                kaynak + 5, w, h);
        } else {
            snprintf(cmd, sizeof(cmd),
                "gst-launch-1.0 -q filesrc location='%s' ! decodebin ! videoconvert ! videoscale ! "
                "video/x-raw,format=NV12,width=%d,height=%d ! fdsink fd=1 2>/dev/null",
                kaynak, w, h);
        }
        *gst_kullanildi = 1;
        return popen(cmd, "r");
    }
#endif
    if (strncmp(kaynak, "v4l2:", 5) == 0) {
        snprintf(cmd, sizeof(cmd),
            "ffmpeg -v error -f v4l2 -i '%s' -f rawvideo -pix_fmt nv12 -s %dx%d pipe:1",
            kaynak + 5, w, h);
    } else {
        snprintf(cmd, sizeof(cmd),
            "ffmpeg -v error -i '%s' -f rawvideo -pix_fmt nv12 -s %dx%d pipe:1",
            kaynak, w, h);
    }
    return popen(cmd, "r");
}

static FILE *cikti_borusu_ac(const char *cikti_yol, int w, int h, int fps, int *wave5_kullanildi) {
    *wave5_kullanildi = 0;
    if (!cikti_yol || !cikti_yol[0]) return NULL;
    if (!yol_guvenli_mi(cikti_yol)) {
        fprintf(stderr, "[gemdenetim-v6] Guvensiz cikti yolu reddedildi: %s\n", cikti_yol);
        return NULL;
    }
    char cmd[1024];
#if defined(__aarch64__)
    if (komut_var_mi("gst-launch-1.0") && system("gst-inspect-1.0 v4l2h264enc >/dev/null 2>&1") == 0) {
        /* o1-03 silikonunda dogrulanan Wave5 caps-negotiation zinciri: rawvideoparse ! videoconvert ! v4l2h264enc */
        snprintf(cmd, sizeof(cmd),
            "gst-launch-1.0 -q fdsrc ! rawvideoparse format=nv12 width=%d height=%d framerate=%d/1 ! "
            "videoconvert ! video/x-raw,format=NV12,width=%d,height=%d,framerate=%d/1 ! "
            "v4l2h264enc ! h264parse ! mp4mux ! filesink location='%s' 2>/dev/null",
            w, h, fps, w, h, fps, cikti_yol);
        *wave5_kullanildi = 1;
        return popen(cmd, "w");
    }
#endif
    snprintf(cmd, sizeof(cmd),
        "ffmpeg -y -v error -f rawvideo -pix_fmt nv12 -s %dx%d -r %d -i pipe:0 "
        "-c:v libx264 -preset fast -crf 22 -pix_fmt yuv420p -movflags +faststart '%s'",
        w, h, fps, cikti_yol);
    return popen(cmd, "w");
}

static int tam_oku(FILE *f, uint8_t *buf, size_t n) {
    size_t okunan = 0;
    while (okunan < n && !g_dur) {
        size_t r = fread(buf + okunan, 1, n - okunan, f);
        if (r == 0) return 0;
        okunan += r;
    }
    return okunan == n;
}

/* ---- 28×28 Harita için 3×3 PatchCore Skorlama, Yumuşatılmış Isı Haritası ve Sıkı Kusur Kutusu ---- */
static float harita_28_ozetle(
    const float *h28, float esik,
    float *out_yumusak28, float *out_kutu_esik,
    float *bx0, float *by0, float *bx1, float *by1,
    float *tx, float *ty
) {
    float yum[28 * 28];
    float best3 = -1e30f;
    int px = 14, py = 14;
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            float s = 0.0f;
            int cnt = 0;
            for (int dy = -1; dy <= 1; ++dy) {
                int yy = y + dy;
                if (yy < 0 || yy >= 28) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    int xx = x + dx;
                    if (xx < 0 || xx >= 28) continue;
                    s += h28[yy * 28 + xx];
                    cnt++;
                }
            }
            float avg = s / (float)cnt;
            yum[y * 28 + x] = avg;
            if (y >= 1 && y <= 26 && x >= 1 && x <= 26 && avg > best3) {
                best3 = avg;
                px = x;
                py = y;
            }
        }
    }
    if (out_yumusak28) memcpy(out_yumusak28, yum, sizeof(yum));

    /* Sıkı yerelleştirme eşiği: kusur çekirdeğini arka plan tabanından ayırır */
    float kutu_esik = esik;
    if (best3 > esik) {
        float uyar = esik + 0.35f * (best3 - esik);
        if (uyar > kutu_esik) kutu_esik = uyar;
    }
    if (out_kutu_esik) *out_kutu_esik = kutu_esik;

    int min_x = 28, min_y = 28, max_x = -1, max_y = -1;
    for (int y = 0; y < 28; ++y) {
        for (int x = 0; x < 28; ++x) {
            if (yum[y * 28 + x] > kutu_esik) {
                if (x < min_x) min_x = x;
                if (y < min_y) min_y = y;
                if (x > max_x) max_x = x;
                if (y > max_y) max_y = y;
            }
        }
    }
    *tx = ((float)px + 0.5f) / 28.0f;
    *ty = ((float)py + 0.5f) / 28.0f;
    if (max_x >= min_x && max_y >= min_y) {
        *bx0 = (float)min_x / 28.0f;
        *by0 = (float)min_y / 28.0f;
        *bx1 = (float)(max_x + 1) / 28.0f;
        *by1 = (float)(max_y + 1) / 28.0f;
    } else {
        *bx0 = *by0 = *bx1 = *by1 = 0.0f;
    }
    return best3;
}

/* ---- Paralel A53 NEON CIE-Lab İşçisi (Üretim Modu için) ---- */
typedef struct {
    const uint8_t *rgb256;
    float *renk_out;
} RenkGorev;

static void *renk_isci(void *arg) {
    RenkGorev *r = (RenkGorev *)arg;
    gem_renk_mahalanobis_56(r->rgb256, VARSAYILAN_INV_COV, 5.93541f, 13.42622f, 7, r->renk_out);
    return NULL;
}

static void kullanim_yaz(const char *prog) {
    fprintf(stderr,
        "GemDenetim v6 — Sıfır-Python C/NEON + C7x Canlı Video & Göster-Öğret Motoru\n"
        "Kullanım:\n"
        "  %s --kaynak <video.mp4|v4l2:/dev/video0> [seçenekler]\n"
        "Seçenekler:\n"
        "  --mod <goster-ogret|uretim>   Çalışma modu (varsayılan: goster-ogret)\n"
        "  --model-dizini <yol>          Model dizini (varsayılan: model/v5)\n"
        "  --genislik <px>               NV12 genişlik (çift sayı, varsayılan: 640)\n"
        "  --yukseklik <px>              NV12 yükseklik (çift sayı, varsayılan: 360)\n"
        "  --egit-kare <K>               Göster-Öğret ilk K sağlam kare (varsayılan: 10)\n"
        "  --banka <M>                   PatchCore coreset yama sayısı (varsayılan: 1024)\n"
        "  --esik-carpan <c>             Sağlam tavan eşik çarpanı (varsayılan: 1.18)\n"
        "  --yerel-gomme                 C7x yerine saf C/NEON 16B yerel yama gömmesi kullan\n"
        "  --web-port <port>             Gömülü C HTTP/MJPEG SCADA portu (0=kapalı, varsayılan: 0)\n"
        "  --cikti-video <dosya.mp4>     NV12 HUD + Wave5 H.264 / x264 çıktı kaydı\n"
        "  --kalite <10-95>              MJPEG JPEG kalitesi (varsayılan: 78)\n"
        "  --kare-hizi <fps>             İsteğe bağlı hız sınırlama (0=maks hız, varsayılan: 0)\n"
        "  --dongu                       Video bitince başa sar (HTTP canlı demo için)\n"
        "  --maks-kare <N>               En fazla N kare işle ve çık (0=sınırsız)\n",
        prog);
}

int main(int argc, char **argv) {
    signal(SIGINT, sinyal_isleyici);
    signal(SIGTERM, sinyal_isleyici);
    signal(SIGPIPE, SIG_IGN);

    const char *mod = "goster-ogret";
    const char *kaynak = NULL;
    const char *model_dizini = "model/v5";
    const char *cikti_video = NULL;
    int w = 640, h = 360;
    int egit_kare = 10;
    int banka_hedef = 1024;
    float esik_carpan = 1.18f;
    int yerel_gomme = 0;
    int web_port = 0;
    int jpeg_kalite = 78;
    double hedef_fps = 0.0;
    int dongu = 0;
    int maks_kare = 0;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--mod") == 0 && i + 1 < argc) mod = argv[++i];
        else if (strcmp(argv[i], "--kaynak") == 0 && i + 1 < argc) kaynak = argv[++i];
        else if (strcmp(argv[i], "--model-dizini") == 0 && i + 1 < argc) model_dizini = argv[++i];
        else if (strcmp(argv[i], "--cikti-video") == 0 && i + 1 < argc) cikti_video = argv[++i];
        else if (strcmp(argv[i], "--genislik") == 0 && i + 1 < argc) w = atoi(argv[++i]);
        else if (strcmp(argv[i], "--yukseklik") == 0 && i + 1 < argc) h = atoi(argv[++i]);
        else if (strcmp(argv[i], "--egit-kare") == 0 && i + 1 < argc) egit_kare = atoi(argv[++i]);
        else if (strcmp(argv[i], "--banka") == 0 && i + 1 < argc) banka_hedef = atoi(argv[++i]);
        else if (strcmp(argv[i], "--esik-carpan") == 0 && i + 1 < argc) esik_carpan = (float)atof(argv[++i]);
        else if (strcmp(argv[i], "--yerel-gomme") == 0) yerel_gomme = 1;
        else if (strcmp(argv[i], "--web-port") == 0 && i + 1 < argc) web_port = atoi(argv[++i]);
        else if (strcmp(argv[i], "--kalite") == 0 && i + 1 < argc) jpeg_kalite = atoi(argv[++i]);
        else if (strcmp(argv[i], "--kare-hizi") == 0 && i + 1 < argc) hedef_fps = atof(argv[++i]);
        else if (strcmp(argv[i], "--dongu") == 0) dongu = 1;
        else if (strcmp(argv[i], "--maks-kare") == 0 && i + 1 < argc) maks_kare = atoi(argv[++i]);
        else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            kullanim_yaz(argv[0]);
            return 0;
        }
    }

    if (!kaynak) {
        kullanim_yaz(argv[0]);
        return 2;
    }
    if (w < 64 || h < 64 || (w & 1) || (h & 1)) {
        fprintf(stderr, "[gemdenetim-v6] Genislik ve yukseklik >= 64 ve cift sayi olmalidir.\n");
        return 2;
    }
    if (egit_kare < 2) egit_kare = 2;
    if (egit_kare > 60) egit_kare = 60;
    if (banka_hedef < 64) banka_hedef = 64;
    if (banka_hedef > 4096) banka_hedef = 4096;

    durum_baslat();
    snprintf(g_durum.mod, sizeof(g_durum.mod), "%s", mod);
    g_durum.genislik = w;
    g_durum.yukseklik = h;
    g_durum.egit_hedef = egit_kare;

    /* ---- C7x TIDL-RT Oturum Açılışı ---- */
    void *tidl_oturum = NULL;
    int uretim_modu = (strcmp(mod, "uretim") == 0);
    int emb_dim = 16;

    if (uretim_modu) {
        char net_yol[512], io_yol[512];
        snprintf(net_yol, sizeof(net_yol), "%s/artifacts/v5_odd_u8/subgraph_0_tidl_net.bin", model_dizini);
        snprintf(io_yol, sizeof(io_yol), "%s/artifacts/v5_odd_u8/subgraph_0_tidl_io_1.bin", model_dizini);
        tidl_oturum = gem_tidl_ac(net_yol, io_yol, "giris", "harita", 3 * 260 * 260, 56 * 56, 1, 1, 0, "subgraph_0");
        if (!tidl_oturum) {
            fprintf(stderr, "[gemdenetim-v6] Uretim modu C7x TIDL-RT acilamadi: %s\n", gem_tidl_son_hata());
            return 1;
        }
        snprintf(g_durum.motor, sizeof(g_durum.motor), "c7x-v5-odd-u8+%s", gem_hizli_mimari());
    } else {
        if (!yerel_gomme) {
            char net_yol[512], io_yol[512];
            snprintf(net_yol, sizeof(net_yol), "%s/artifacts/fewshot_64d_u8/subgraph_0_tidl_net.bin", model_dizini);
            snprintf(io_yol, sizeof(io_yol), "%s/artifacts/fewshot_64d_u8/subgraph_0_tidl_io_1.bin", model_dizini);
            tidl_oturum = gem_tidl_ac(net_yol, io_yol, "giris", "yamalar", 3 * 260 * 260, 64 * 56 * 56, 1, 1, 0, "subgraph_0");
            if (tidl_oturum) {
                emb_dim = 64;
                snprintf(g_durum.motor, sizeof(g_durum.motor), "c7x-fewshot-64d-u8+%s", gem_hizli_mimari());
            } else {
                fprintf(stderr, "[gemdenetim-v6] Bilgi: C7x TIDL-RT yok (%s) -> saf C/NEON yerel-gomme (16B) ile devam ediliyor.\n",
                        gem_tidl_son_hata());
                yerel_gomme = 1;
            }
        }
        if (yerel_gomme) {
            emb_dim = 16;
            snprintf(g_durum.motor, sizeof(g_durum.motor), "saf-c-yerel-16d+%s", gem_hizli_mimari());
        }
    }

    /* ---- Gömülü C HTTP/MJPEG Sunucusu Başlatma ---- */
    int srv_fd = -1;
    pthread_t th_http;
    HttpArg http_arg = {0, -1};
    if (web_port > 0) {
        srv_fd = http_sunucu_ac(web_port);
        if (srv_fd < 0) {
            fprintf(stderr, "[gemdenetim-v6] HTTP sunucu portu acilamadi: %d\n", web_port);
            if (tidl_oturum) gem_tidl_kapat(tidl_oturum);
            return 1;
        }
        http_arg.port = web_port;
        http_arg.srv_fd = srv_fd;
        pthread_create(&th_http, NULL, http_sunucu_isci, &http_arg);
        fprintf(stderr, "[gemdenetim-v6] Canli SCADA Web/MJPEG sunucusu hazir: http://0.0.0.0:%d/\n", web_port);
    }

    /* ---- Tamponlar ---- */
    const size_t y_bayt = (size_t)w * (size_t)h;
    const size_t uv_bayt = y_bayt / 2;
    const size_t nv12_bayt = y_bayt + uv_bayt;
    uint8_t *nv12_buf = (uint8_t *)malloc(nv12_bayt);
    uint8_t *rgb256 = (uint8_t *)malloc(256 * 256 * 3);
    uint8_t *u8_nchw = (uint8_t *)malloc(3 * 260 * 260);
    float *c7x_cikis = (float *)malloc((size_t)(uretim_modu ? (56 * 56) : (64 * 56 * 56)) * sizeof(float));

    const int n_yama = 28 * 28;
    int8_t *egit_havuz = !uretim_modu ? (int8_t *)malloc((size_t)egit_kare * (size_t)n_yama * (size_t)emb_dim) : NULL;
    int8_t *banka_i8 = !uretim_modu ? (int8_t *)malloc((size_t)banka_hedef * (size_t)emb_dim) : NULL;
    int8_t *sorgu_i8 = !uretim_modu ? (int8_t *)malloc((size_t)n_yama * (size_t)emb_dim) : NULL;

    if (!nv12_buf || !rgb256 || !u8_nchw || !c7x_cikis || (!uretim_modu && (!egit_havuz || !banka_i8 || !sorgu_i8))) {
        fprintf(stderr, "[gemdenetim-v6] Bellek ayrilamadi.\n");
        return 1;
    }

    int wave5_aktif = 0;
    int cikti_fps = (hedef_fps >= 1.0 && hedef_fps <= 60.0) ? (int)lrint(hedef_fps) : 25;
    FILE *cikti_pipe = cikti_borusu_ac(cikti_video, w, h, cikti_fps, &wave5_aktif);
    if (cikti_video && !cikti_pipe) {
        fprintf(stderr, "[gemdenetim-v6] Cikti video borusu acilamadi: %s\n", cikti_video);
    }

    int faz = uretim_modu ? FAZ_CANLI : FAZ_OGRENIYOR;
    int egit_say = 0;
    int banka_n = 0;
    float esik = uretim_modu ? 0.346706f : 0.25f;
    double ogrenme_ms = 0.0;
    double ogrenme_t0 = 0.0;
    int kare_no = 0;
    int kusurlu_say = 0;
    double fps_ema = 0.0;
    double son_telemetri_ms = 0.0;
    double soc_c = soc_sicaklik_oku();
    double hdc_c = -1.0, hdc_nem = -1.0;
    hdc2010_oku(&hdc_c, &hdc_nem);

    int gst_kaynak = 0;
    FILE *kaynak_pipe = kaynak_borusu_ac(kaynak, w, h, &gst_kaynak);
    if (!kaynak_pipe) {
        fprintf(stderr, "[gemdenetim-v6] Video kaynagi acilamadi: %s\n", kaynak);
        g_dur = 1;
    } else {
        fprintf(stderr, "[gemdenetim-v6] Basladi | motor=%s | mod=%s | %dx%d NV12 | kaynak=%s | wave5=%d\n",
                g_durum.motor, mod, w, h, gst_kaynak ? "gstreamer" : "ffmpeg", wave5_aktif);
    }

    /* ---- Ana Canlı Akış Döngüsü ---- */
    while (!g_dur && kaynak_pipe) {
        if (!tam_oku(kaynak_pipe, nv12_buf, nv12_bayt)) {
            if (dongu && !g_dur && strcmp(kaynak, "-") != 0) {
                pclose(kaynak_pipe);
                kaynak_pipe = kaynak_borusu_ac(kaynak, w, h, &gst_kaynak);
                if (!kaynak_pipe) break;
                continue;
            }
            break;
        }

        double t_bas = simdi_ms();
        uint8_t *y_p = nv12_buf;
        uint8_t *uv_p = nv12_buf + y_bayt;

        if (!uretim_modu && g_yeniden_ogren) {
            g_yeniden_ogren = 0;
            faz = FAZ_OGRENIYOR;
            egit_say = 0;
            banka_n = 0;
            ogrenme_ms = 0.0;
            ogrenme_t0 = 0.0;
            fprintf(stderr, "[gemdenetim-v6] Canli yeniden ogrenme baslatildi (%d saglam kare bekleniyor)...\n", egit_kare);
        }

        gem_nv12_kare_rgb256(y_p, uv_p, w, h, rgb256);

        double c7x_ms = 0.0, esleme_ms = 0.0;
        float skor = 0.0f;
        int anormal = 0;
        float bx0 = 0, by0 = 0, bx1 = 0, by1 = 0, tx = -1.0f, ty = -1.0f;
        char hud_metin[128];

        if (uretim_modu) {
            float renk56[56 * 56], harita56[56 * 56], ozet[9];
            pthread_t th_renk;
            RenkGorev rg = {rgb256, renk56};
            pthread_create(&th_renk, NULL, renk_isci, &rg);
            gem_rgb256_to_nchw_pad_u8(rgb256, 4, u8_nchw);
            double perf[3] = {0, 0, 0};
            int rc = gem_tidl_calistir(tidl_oturum, u8_nchw, c7x_cikis, perf);
            pthread_join(th_renk, NULL);
            if (rc != 0) {
                fprintf(stderr, "[gemdenetim-v6] TIDL cikarim hatasi: %s\n", gem_tidl_son_hata());
                break;
            }
            c7x_ms = perf[1];
            double t_bir = simdi_ms();
            gem_birlestir_ve_skorla(c7x_cikis, 1.299412f, 1.913875f, renk56, 0.5f, NULL, 0.0f, 3, esik, harita56, ozet);
            esleme_ms = simdi_ms() - t_bir;
            skor = ozet[0];
            anormal = (skor > esik) ? 1 : 0;
            tx = (ozet[2] + 0.5f) / 56.0f;
            ty = (ozet[3] + 0.5f) / 56.0f;
            if (anormal && ozet[6] >= ozet[4] && ozet[7] >= ozet[5]) {
                bx0 = ozet[4] / 56.0f;
                by0 = ozet[5] / 56.0f;
                bx1 = (ozet[6] + 1.0f) / 56.0f;
                by1 = (ozet[7] + 1.0f) / 56.0f;
                gem_nv12_isi_bindirme(uv_p, w, h, harita56, 56, esik);
            }
            snprintf(hud_metin, sizeof(hud_metin), "%s | SKOR %.3f/%.3f | %.1f FPS",
                     anormal ? "KUSUR" : "SAGLAM", skor, esik, fps_ema > 0.1 ? fps_ema : 20.0);
            gem_nv12_hud_ciz(y_p, uv_p, w, h, anormal, bx0, by0, bx1, by1, tx, ty, hud_metin);
        } else {
            /* Göster-Öğret Few-Shot modu */
            double t_gom0 = simdi_ms();
            if (tidl_oturum) {
                gem_rgb256_to_nchw_pad_u8(rgb256, 4, u8_nchw);
                double perf[3] = {0, 0, 0};
                if (gem_tidl_calistir(tidl_oturum, u8_nchw, c7x_cikis, perf) != 0) {
                    fprintf(stderr, "[gemdenetim-v6] Few-Shot TIDL hatasi: %s\n", gem_tidl_son_hata());
                    break;
                }
                c7x_ms = perf[1];
                gem_fewshot_havuz_28_i8(c7x_cikis, sorgu_i8);
            } else {
                gem_yerel_gomme_28_i8(rgb256, sorgu_i8);
                c7x_ms = simdi_ms() - t_gom0;
            }

            if (faz == FAZ_OGRENIYOR) {
                if (egit_say == 0) ogrenme_t0 = t_bas;
                memcpy(egit_havuz + (size_t)egit_say * (size_t)n_yama * (size_t)emb_dim,
                       sorgu_i8, (size_t)n_yama * (size_t)emb_dim);
                egit_say++;
                snprintf(hud_metin, sizeof(hud_metin), "OGRENILIYOR %d/%d | GOSTER-OGRET", egit_say, egit_kare);
                gem_nv12_hud_ciz(y_p, uv_p, w, h, 0, 0, 0, 0, 0, -1.0f, -1.0f, hud_metin);

                if (egit_say >= egit_kare) {
                    double t_cs0 = simdi_ms();
                    banka_n = gem_coreset_sec_i8(egit_havuz, egit_kare * n_yama, emb_dim, banka_hedef, banka_i8);
                    float max_saglam = 0.0f;
                    float h28[28 * 28];
                    for (int k = 0; k < egit_kare; ++k) {
                        const int8_t *qk = egit_havuz + (size_t)k * (size_t)n_yama * (size_t)emb_dim;
                        gem_patchcore_esle_i8(qk, n_yama, banka_i8, banka_n, emb_dim, h28);
                        float dbx0, dby0, dbx1, dby1, dtx, dty;
                        float s = harita_28_ozetle(h28, 1.0f, NULL, NULL, &dbx0, &dby0, &dbx1, &dby1, &dtx, &dty);
                        if (s > max_saglam) max_saglam = s;
                    }
                    esik = max_saglam * esik_carpan + 0.004f;
                    ogrenme_ms = simdi_ms() - ogrenme_t0;
                    esleme_ms = simdi_ms() - t_cs0;
                    faz = FAZ_CANLI;
                    fprintf(stderr,
                            "[gemdenetim-v6] OGRENME TAMAM | K=%d | banka=%dx%d | max_saglam=%.4f | esik=%.4f | sure=%.1f ms\n",
                            egit_kare, banka_n, emb_dim, max_saglam, esik, ogrenme_ms);
                }
            } else {
                float h28[28 * 28], yum28[28 * 28];
                float kutu_esik = esik;
                double t_es0 = simdi_ms();
                gem_patchcore_esle_i8(sorgu_i8, n_yama, banka_i8, banka_n, emb_dim, h28);
                skor = harita_28_ozetle(h28, esik, yum28, &kutu_esik, &bx0, &by0, &bx1, &by1, &tx, &ty);
                esleme_ms = simdi_ms() - t_es0;
                anormal = (skor > esik) ? 1 : 0;
                if (anormal) {
                    gem_nv12_isi_bindirme(uv_p, w, h, yum28, 28, kutu_esik);
                }
                snprintf(hud_metin, sizeof(hud_metin), "%s | SKOR %.3f/%.3f | %.1f FPS",
                         anormal ? "KUSUR" : "SAGLAM", skor, esik, fps_ema > 0.1 ? fps_ema : 25.0);
                gem_nv12_hud_ciz(y_p, uv_p, w, h, anormal, bx0, by0, bx1, by1, tx, ty, hud_metin);
            }
        }

        kare_no++;
        if (faz == FAZ_CANLI && anormal) kusurlu_say++;

        /* Çıktı A: Wave5 H.264 / x264 MP4 kaydı (sıfır kopya doğrudan NV12 borusu) */
        if (cikti_pipe) {
            if (fwrite(nv12_buf, 1, nv12_bayt, cikti_pipe) != nv12_bayt) {
                pclose(cikti_pipe);
                cikti_pipe = NULL;
            }
        }

        /* Çıktı B: Gömülü C HTTP/MJPEG SCADA akışı (yalnızca web_port > 0 ise JPEG kodla) */
        if (web_port > 0) {
            size_t jlen = 0;
            uint8_t *jbuf = gem_nv12_to_jpeg(y_p, uv_p, w, h, jpeg_kalite, &jlen);
            if (jbuf) durum_jpeg_guncelle(jbuf, jlen);
        }

        double toplam_ms = simdi_ms() - t_bas;
        double anlik_fps = (toplam_ms > 0.01) ? (1000.0 / toplam_ms) : 0.0;
        fps_ema = (fps_ema <= 0.01) ? anlik_fps : (0.85 * fps_ema + 0.15 * anlik_fps);

        if (t_bas - son_telemetri_ms > 1000.0) {
            soc_c = soc_sicaklik_oku();
            hdc2010_oku(&hdc_c, &hdc_nem);
            son_telemetri_ms = t_bas;
        }
        double rss = rss_mb_oku();

        pthread_mutex_lock(&g_durum.kilit);
        snprintf(g_durum.faz, sizeof(g_durum.faz), "%s", (faz == FAZ_OGRENIYOR) ? "OGRENIYOR" : "CANLI");
        g_durum.egit_ilerleme = egit_say;
        g_durum.kare_no = kare_no;
        g_durum.kusurlu_kare = kusurlu_say;
        g_durum.anormal = anormal;
        g_durum.skor = skor;
        g_durum.esik = esik;
        g_durum.fps = fps_ema;
        g_durum.c7x_ms = c7x_ms;
        g_durum.esleme_ms = esleme_ms;
        g_durum.toplam_ms = toplam_ms;
        g_durum.ogrenme_ms = ogrenme_ms;
        g_durum.rss_mb = rss;
        g_durum.sicaklik_c = soc_c;
        g_durum.hdc2010_c = hdc_c;
        g_durum.hdc2010_nem = hdc_nem;
        pthread_mutex_unlock(&g_durum.kilit);

        if (hedef_fps > 0.1) {
            double hedef_ms = 1000.0 / hedef_fps;
            double bekle_ms = hedef_ms - (simdi_ms() - t_bas);
            if (bekle_ms > 1.0 && !g_dur) {
                usleep((useconds_t)(bekle_ms * 1000.0));
            }
        }
        if (maks_kare > 0 && kare_no >= maks_kare) break;
    }

    /* ---- Temiz Kapanış (GuvenliKapatma: MP4 moov + HTTP + DMA SharedMem + TIDLRT_delete) ---- */
    g_dur = 1;
    pthread_mutex_lock(&g_durum.kilit);
    pthread_cond_broadcast(&g_durum.yeni_kare_kosul);
    pthread_mutex_unlock(&g_durum.kilit);

    if (kaynak_pipe && kaynak_pipe != stdin) pclose(kaynak_pipe);
    if (cikti_pipe) pclose(cikti_pipe);
    if (srv_fd >= 0) {
        pthread_join(th_http, NULL);
        close(srv_fd);
    }
    if (tidl_oturum) gem_tidl_kapat(tidl_oturum);

    /* Özet JSON raporu stdout'a bas */
    printf("{\"motor\":\"%s\",\"mod\":\"%s\",\"kare_no\":%d,\"kusurlu_kare\":%d,"
           "\"esik\":%.5f,\"ogrenme_ms\":%.2f,\"fps\":%.2f,\"rss_mb\":%.2f,"
           "\"sicaklik_c\":%.2f,\"wave5\":%s}\n",
           g_durum.motor, mod, kare_no, kusurlu_say,
           esik, ogrenme_ms, fps_ema, rss_mb_oku(),
           soc_sicaklik_oku(), wave5_aktif ? "true" : "false");

    free(g_durum.son_jpeg);
    free(nv12_buf);
    free(rgb256);
    free(u8_nchw);
    free(c7x_cikis);
    free(egit_havuz);
    free(banka_i8);
    free(sorgu_i8);
    return 0;
}
