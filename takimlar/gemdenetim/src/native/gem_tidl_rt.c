/* GemDenetim v5 — Doğrudan libvx_tidl_rt.so (ONNX Runtime'sız) C7x+MMA Çıkarım Motoru.
 *
 * Motivasyon (baykus & beat mimarilerinden esinlenen sıfır-ORT C/ABI köprüsü):
 *   - ONNX Runtime oturumu ve Python/ORT bellek kopyalama katmanını atlayarak derlenmiş
 *     `subgraph_N_tidl_net.bin` + `subgraph_N_tidl_io_1.bin` dosyalarını doğrudan TI'nin
 *     `libvx_tidl_rt.so` kütüphanesi üzerinden AM67A C7x_1 veya C7x_2 çekirdeğinde çalıştırır.
 *   - TI'nin tescilli `itidl_rt.h` başlık dosyası kopyalanmadan, arm-tidl 11.00.00.06 LP64 ABI
 *     yapı yerleşimi birebir tanımlanır ve derleme anında `_Static_assert` ile doğrulanır.
 *   - `TIDLRT_allocSharedMem` mevcutsa DMA ortak bellek tamponlarını önden ayırıp kareler arası
 *     yeniden kullanır; `sTIDLRT_PerfStats_t` üzerinden mikrosaniye hassasiyetinde donanım
 *     (cp_in, c7x_proc, cp_out) süresi döndürür.
 */

#define _GNU_SOURCE
#include <dlfcn.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define GEM_TIDL_STR_LEN 512
#define GEM_TIDL_DIM_MAX 6
#define GEM_TIDL_PAD_MAX 4

#define GEM_TIDLRT_UINT8 0
#define GEM_TIDLRT_FLOAT32 6
#define GEM_TIDLRT_LT_NCHW 0
#define GEM_TIDL_ABI_11_0 0x20250429u

typedef struct {
    char name[GEM_TIDL_STR_LEN];
    int32_t element_type;
    int32_t num_dim;
    int32_t dim_values[GEM_TIDL_DIM_MAX];
    int32_t pitch[GEM_TIDL_DIM_MAX - 1];
    int32_t pad_values[GEM_TIDL_PAD_MAX];
    void *ptr;
    int32_t data_offset;
    uint32_t layout;
    int32_t zero_point;
    float scale;
    uint32_t mem_type;
    int32_t buffer_size;
} GemTidlTensor;

typedef struct {
    uint64_t cp_in_time_start;
    uint64_t cp_in_time_end;
    uint64_t proc_time_start;
    uint64_t proc_time_end;
    uint64_t cp_out_time_start;
    uint64_t cp_out_time_end;
} GemTidlPerfStats;

typedef int32_t (*GemReadBinFn)(const char *, void *, int32_t, int32_t);

typedef struct {
    void *net_ptr;
    void *io_buf_desc_ptr;
    int32_t net_capacity;
    int32_t io_capacity;
    uint32_t flow_ctrl;
    int32_t trace_log_level;
    int32_t trace_write_level;
    int32_t dump_net_init_backup_data;
    char trace_base_name[GEM_TIDL_STR_LEN];
    float quant_range_expansion_factor;
    float quant_range_update_factor;
    float max_pre_empt_delay;
    void *tidl_vprintf;
    void *tidl_write_bin_to_file;
    GemReadBinFn tidl_read_bin_from_file;
    GemTidlPerfStats *stats;
    int32_t target_priority;
    uint32_t core_num;
    int32_t core_start_idx;
    int32_t release_io_tensors_at_create;
    char trace_subgraph_name[GEM_TIDL_STR_LEN];
    uint32_t force_negative_test;
    char temp_buffer_dir[GEM_TIDL_STR_LEN];
} GemTidlParams;

/* LP64 (aarch64 ve x86_64 Linux) itidl_rt.h ABI yerleşim doğrulaması. */
#if defined(__LP64__)
_Static_assert(sizeof(GemTidlTensor) == 616, "GemTidlTensor boyutu 616 bayt olmali");
_Static_assert(offsetof(GemTidlTensor, ptr) == 584, "GemTidlTensor.ptr ofseti 584 olmali");
_Static_assert(offsetof(GemTidlTensor, data_offset) == 592, "GemTidlTensor.data_offset ofseti 592 olmali");
_Static_assert(offsetof(GemTidlTensor, buffer_size) == 612, "GemTidlTensor.buffer_size ofseti 612 olmali");
_Static_assert(sizeof(GemTidlParams) == 1648, "GemTidlParams boyutu 1648 bayt olmali");
_Static_assert(offsetof(GemTidlParams, trace_base_name) == 40, "trace_base_name ofseti 40 olmali");
_Static_assert(offsetof(GemTidlParams, quant_range_expansion_factor) == 552, "quant ofseti 552 olmali");
_Static_assert(offsetof(GemTidlParams, tidl_vprintf) == 568, "tidl_vprintf ofseti 568 olmali");
_Static_assert(offsetof(GemTidlParams, stats) == 592, "stats ofseti 592 olmali");
_Static_assert(offsetof(GemTidlParams, target_priority) == 600, "target_priority ofseti 600 olmali");
_Static_assert(offsetof(GemTidlParams, release_io_tensors_at_create) == 612, "release_io ofseti 612 olmali");
_Static_assert(offsetof(GemTidlParams, trace_subgraph_name) == 616, "trace_subgraph_name ofseti 616 olmali");
_Static_assert(offsetof(GemTidlParams, force_negative_test) == 1128, "force_negative_test ofseti 1128 olmali");
_Static_assert(offsetof(GemTidlParams, temp_buffer_dir) == 1132, "temp_buffer_dir ofseti 1132 olmali");
#endif

typedef int32_t (*FnSetParamsDefault)(GemTidlParams *);
typedef int32_t (*FnCreate)(GemTidlParams *, void **);
typedef int32_t (*FnInvoke)(void *, GemTidlTensor **, GemTidlTensor **);
typedef int32_t (*FnSetTensorDefault)(GemTidlTensor *);
typedef int32_t (*FnDelete)(void *);
typedef void *(*FnAllocShared)(uint32_t, uint32_t);
typedef void (*FnFreeShared)(void *);

typedef struct {
    void *dl_handle;
    void *rt_handle;
    FnInvoke fn_invoke;
    FnSetTensorDefault fn_tensor_default;
    FnDelete fn_delete;
    FnAllocShared fn_alloc_shared;
    FnFreeShared fn_free_shared;

    void *io_desc;
    size_t io_desc_len;
    GemTidlPerfStats stats;

    char giris_adi[GEM_TIDL_STR_LEN];
    char cikis_adi[GEM_TIDL_STR_LEN];
    int32_t giris_tip;
    int32_t giris_eleman;
    int32_t cikis_eleman;
    size_t giris_bayt;
    size_t cikis_bayt;

    void *giris_buf;
    void *cikis_buf;
    int shared_mem_aktif;
    uint32_t core_num;
} GemTidlOturum;

static __thread char g_son_hata[512] = "";

static void hata_yaz(const char *msg) {
    snprintf(g_son_hata, sizeof(g_son_hata), "%s", msg ? msg : "bilinmeyen hata");
}

const char *gem_tidl_son_hata(void) {
    return g_son_hata;
}

void gem_tidl_abi_bilgi(int32_t *tensor_sz, int32_t *params_sz, int32_t *ptr_off, int32_t *stats_off) {
    if (tensor_sz) *tensor_sz = (int32_t)sizeof(GemTidlTensor);
    if (params_sz) *params_sz = (int32_t)sizeof(GemTidlParams);
    if (ptr_off)   *ptr_off   = (int32_t)offsetof(GemTidlTensor, ptr);
    if (stats_off) *stats_off = (int32_t)offsetof(GemTidlParams, stats);
}

uint32_t gem_tidl_net_surum(const char *net_bin_yolu) {
    if (!net_bin_yolu) return 0;
    FILE *f = fopen(net_bin_yolu, "rb");
    if (!f) return 0;
    uint32_t v = 0;
    size_t ok = fread(&v, sizeof(uint32_t), 1, f);
    fclose(f);
    return ok == 1 ? v : 0;
}

static int32_t tidl_dosya_oku_cb(const char *ad, void *hedef, int32_t boyut, int32_t adet) {
    if (!ad || !hedef || boyut <= 0 || adet <= 0) return -1;
    FILE *f = fopen(ad, "rb");
    if (!f) return -1;
    size_t n = (size_t)boyut * (size_t)adet;
    size_t ok = fread(hedef, 1, n, f);
    fclose(f);
    return ok > 0 ? 0 : -1;
}

static void *dosya_oku_tum(const char *yol, size_t *out_len) {
    FILE *f = fopen(yol, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
    long len = ftell(f);
    if (len <= 0) { fclose(f); return NULL; }
    rewind(f);
    void *buf = malloc((size_t)len);
    if (!buf) { fclose(f); return NULL; }
    if (fread(buf, 1, (size_t)len, f) != (size_t)len) {
        free(buf);
        fclose(f);
        return NULL;
    }
    fclose(f);
    *out_len = (size_t)len;
    return buf;
}

static void *g_dl_tidl = NULL;

static void *kutuphane_yukle(void) {
    if (g_dl_tidl) return g_dl_tidl;
    const char *env_lib = getenv("GEM_TIDL_LIB");
    const char *adaylar[5] = {
        env_lib,
        "libvx_tidl_rt.so",
        "/usr/lib/libvx_tidl_rt.so",
        "/usr/lib/libvx_tidl_rt.so.1.0",
        NULL
    };
    for (int i = 0; adaylar[i] != NULL || i == 0; ++i) {
        if (!adaylar[i] || adaylar[i][0] == '\0') continue;
        void *h = dlopen(adaylar[i], RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE);
        if (h) {
            g_dl_tidl = h;
            return h;
        }
    }
    const char *err = dlerror();
    snprintf(g_son_hata, sizeof(g_son_hata),
             "libvx_tidl_rt.so acilamadi (t3-gem-o1-edgeai veya GEM_TIDL_LIB gerekli): %s",
             err ? err : "yok");
    return NULL;
}

static void *tampon_ayir(GemTidlOturum *o, size_t bayt) {
    if (o->fn_alloc_shared && o->fn_free_shared) {
        void *p = o->fn_alloc_shared(64u, (uint32_t)bayt);
        if (p) {
            o->shared_mem_aktif = 1;
            return p;
        }
    }
    void *p = NULL;
    if (posix_memalign(&p, 64, bayt) != 0) return NULL;
    return p;
}

static void tampon_serbest(GemTidlOturum *o, void *p) {
    if (!p) return;
    if (o->shared_mem_aktif && o->fn_free_shared) {
        o->fn_free_shared(p);
    } else {
        free(p);
    }
}

void gem_tidl_kapat(void *oturum_ptr) {
    GemTidlOturum *o = (GemTidlOturum *)oturum_ptr;
    if (!o) return;
    /* KRITIK: TIDLRT_freeSharedMem, TIDLRT_delete'ten ONCE cagrilmalidir!
     * Son TIDLRT_delete() cagrildiginda TIOVX appDeInit() ile DMA havuzunu kapatir;
     * sonrasinda TIDLRT_freeSharedMem cagirmak SIGSEGV uretir. */
    tampon_serbest(o, o->giris_buf);
    tampon_serbest(o, o->cikis_buf);
    o->giris_buf = NULL;
    o->cikis_buf = NULL;
    if (o->rt_handle && o->fn_delete) {
        o->fn_delete(o->rt_handle);
        o->rt_handle = NULL;
    }
    free(o->io_desc);
    /* libvx_tidl_rt.so surec omru boyunca RTLD_NODELETE ile acik kalir (TIOVX kapanis guvenligi) */
    free(o);
}

void *gem_tidl_ac(
    const char *net_bin_yolu,
    const char *io_bin_yolu,
    const char *giris_adi,
    const char *cikis_adi,
    int32_t giris_eleman,
    int32_t cikis_eleman,
    int32_t giris_uint8,
    uint32_t core_num,
    int32_t target_priority,
    const char *subgraph_adi
) {
    g_son_hata[0] = '\0';
    if (!net_bin_yolu || !io_bin_yolu || !giris_adi || !cikis_adi || giris_eleman <= 0 || cikis_eleman <= 0) {
        hata_yaz("Gecersiz gem_tidl_ac argumani");
        return NULL;
    }

    uint32_t surum = gem_tidl_net_surum(net_bin_yolu);
    if (surum != GEM_TIDL_ABI_11_0) {
        snprintf(g_son_hata, sizeof(g_son_hata),
                 "TIDL netVersion uyusmazligi: 0x%08x (beklenen 0x%08x)", surum, GEM_TIDL_ABI_11_0);
        return NULL;
    }

    void *dl = kutuphane_yukle();
    if (!dl) return NULL;

    FnSetParamsDefault fn_set_params = (FnSetParamsDefault)dlsym(dl, "TIDLRT_setParamsDefault");
    FnCreate fn_create = (FnCreate)dlsym(dl, "TIDLRT_create");
    FnInvoke fn_invoke = (FnInvoke)dlsym(dl, "TIDLRT_invoke");
    FnSetTensorDefault fn_tensor_default = (FnSetTensorDefault)dlsym(dl, "TIDLRT_setTensorDefault");
    FnDelete fn_delete = (FnDelete)dlsym(dl, "TIDLRT_delete");
    FnAllocShared fn_alloc_shared = (FnAllocShared)dlsym(dl, "TIDLRT_allocSharedMem");
    FnFreeShared fn_free_shared = (FnFreeShared)dlsym(dl, "TIDLRT_freeSharedMem");

    if (!fn_set_params || !fn_create || !fn_invoke || !fn_tensor_default || !fn_delete) {
        hata_yaz("libvx_tidl_rt.so zorunlu TIDLRT_* sembolleri bulunamadi");
        return NULL;
    }

    size_t net_len = 0, io_len = 0;
    void *net_buf = dosya_oku_tum(net_bin_yolu, &net_len);
    void *io_buf = dosya_oku_tum(io_bin_yolu, &io_len);
    if (!net_buf || !io_buf) {
        hata_yaz("TIDL net/io .bin dosyalari okunamadi");
        free(net_buf);
        free(io_buf);
        return NULL;
    }

    GemTidlOturum *o = (GemTidlOturum *)calloc(1, sizeof(GemTidlOturum));
    if (!o) {
        hata_yaz("Bellek ayrilamadi");
        free(net_buf);
        free(io_buf);
        return NULL;
    }

    o->dl_handle = dl;
    o->fn_invoke = fn_invoke;
    o->fn_tensor_default = fn_tensor_default;
    o->fn_delete = fn_delete;
    o->fn_alloc_shared = fn_alloc_shared;
    o->fn_free_shared = fn_free_shared;
    o->io_desc = io_buf;
    o->io_desc_len = io_len;
    snprintf(o->giris_adi, sizeof(o->giris_adi), "%s", giris_adi);
    snprintf(o->cikis_adi, sizeof(o->cikis_adi), "%s", cikis_adi);
    o->giris_tip = giris_uint8 ? GEM_TIDLRT_UINT8 : GEM_TIDLRT_FLOAT32;
    o->giris_eleman = giris_eleman;
    o->cikis_eleman = cikis_eleman;
    o->giris_bayt = (size_t)giris_eleman * (giris_uint8 ? 1u : sizeof(float));
    o->cikis_bayt = (size_t)cikis_eleman * sizeof(float);
    o->core_num = (core_num >= 1 && core_num <= 2) ? core_num : 1u;

    GemTidlParams prms;
    memset(&prms, 0, sizeof(prms));
    if (fn_set_params(&prms) != 0) {
        hata_yaz("TIDLRT_setParamsDefault basarisiz");
        free(net_buf);
        gem_tidl_kapat(o);
        return NULL;
    }

    prms.net_ptr = net_buf;
    prms.net_capacity = (int32_t)net_len;
    prms.io_buf_desc_ptr = io_buf;
    prms.io_capacity = (int32_t)io_len;
    prms.tidl_read_bin_from_file = tidl_dosya_oku_cb;
    prms.stats = &o->stats;
    prms.core_num = o->core_num;
    prms.target_priority = target_priority;
    prms.trace_log_level = getenv("GEM_TIDL_IZ") ? atoi(getenv("GEM_TIDL_IZ")) : 0;
    prms.trace_write_level = 0;
    snprintf(prms.trace_subgraph_name, sizeof(prms.trace_subgraph_name), "%s",
             (subgraph_adi && subgraph_adi[0]) ? subgraph_adi : "subgraph_0");

    void *rt_handle = NULL;
    int32_t durum = fn_create(&prms, &rt_handle);
    free(net_buf); /* TI create sonrasi ag arabellegini kopyalar; io_desc omur boyu yasamali */
    if (durum != 0 || !rt_handle) {
        snprintf(g_son_hata, sizeof(g_son_hata),
                 "TIDLRT_create basarisiz (kod=%d, core=%u). RPMSG/C7x durumunu ve yetkiyi denetleyin.",
                 durum, o->core_num);
        gem_tidl_kapat(o);
        return NULL;
    }
    o->rt_handle = rt_handle;

    o->giris_buf = tampon_ayir(o, o->giris_bayt);
    o->cikis_buf = tampon_ayir(o, o->cikis_bayt);
    if (!o->giris_buf || !o->cikis_buf) {
        hata_yaz("Giris/cikis tamponu ayrilamadi");
        gem_tidl_kapat(o);
        return NULL;
    }
    return o;
}

int gem_tidl_shared_mem_aktif(const void *oturum_ptr) {
    const GemTidlOturum *o = (const GemTidlOturum *)oturum_ptr;
    return o ? o->shared_mem_aktif : 0;
}

int gem_tidl_calistir(
    void *oturum_ptr,
    const void *giris_veri,
    float *cikis_f32,
    double *out_perf_ms /* [3]: cp_in_ms, proc_ms, cp_out_ms (istege bagli) */
) {
    GemTidlOturum *o = (GemTidlOturum *)oturum_ptr;
    if (!o || !o->rt_handle || !giris_veri || !cikis_f32) {
        hata_yaz("Gecersiz gem_tidl_calistir argumani");
        return -1;
    }

    memcpy(o->giris_buf, giris_veri, o->giris_bayt);

    GemTidlTensor in_t, out_t;
    memset(&in_t, 0, sizeof(in_t));
    memset(&out_t, 0, sizeof(out_t));
    if (o->fn_tensor_default(&in_t) != 0 || o->fn_tensor_default(&out_t) != 0) {
        hata_yaz("TIDLRT_setTensorDefault basarisiz");
        return -2;
    }

    in_t.layout = GEM_TIDLRT_LT_NCHW;
    in_t.element_type = o->giris_tip;
    in_t.buffer_size = o->giris_eleman;
    in_t.ptr = o->giris_buf;
    snprintf(in_t.name, sizeof(in_t.name), "%s", o->giris_adi);

    out_t.layout = GEM_TIDLRT_LT_NCHW;
    out_t.element_type = GEM_TIDLRT_FLOAT32;
    out_t.buffer_size = -1;
    out_t.ptr = o->cikis_buf;
    snprintf(out_t.name, sizeof(out_t.name), "%s", o->cikis_adi);

    GemTidlTensor *in_arr[1] = {&in_t};
    GemTidlTensor *out_arr[1] = {&out_t};

    int32_t durum = o->fn_invoke(o->rt_handle, in_arr, out_arr);
    if (durum != 0) {
        snprintf(g_son_hata, sizeof(g_son_hata), "TIDLRT_invoke basarisiz (kod=%d)", durum);
        return durum;
    }

    memcpy(cikis_f32, o->cikis_buf, o->cikis_bayt);

    if (out_perf_ms) {
        /* sTIDLRT_PerfStats_t GTC zaman damgaları nanosaniye birimindedir */
        out_perf_ms[0] = (o->stats.cp_in_time_end >= o->stats.cp_in_time_start)
                             ? (double)(o->stats.cp_in_time_end - o->stats.cp_in_time_start) / 1e6
                             : 0.0;
        out_perf_ms[1] = (o->stats.proc_time_end >= o->stats.proc_time_start)
                             ? (double)(o->stats.proc_time_end - o->stats.proc_time_start) / 1e6
                             : 0.0;
        out_perf_ms[2] = (o->stats.cp_out_time_end >= o->stats.cp_out_time_start)
                             ? (double)(o->stats.cp_out_time_end - o->stats.cp_out_time_start) / 1e6
                             : 0.0;
    }
    return 0;
}
