# GemDenetim — T3-GEM-O1 (TI AM67A) Üzerinde Gerçek Zamanlı Endüstriyel Yüzey Kusur Tespiti

[![T3 Gemstone Challenge](https://img.shields.io/badge/T3_Gemstone_Challenge-Edge_AI-0b7285?style=flat)](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/overview)
[![SoC](https://img.shields.io/badge/SoC-TI_AM67A_%C2%B7_2xC7x_+_4xA53-d9480f?style=flat&logo=texasinstruments&logoColor=white)](https://www.ti.com/product/AM67A)
[![AUROC](https://img.shields.io/badge/MVTec_AUROC-1.0000-2f9e44?style=flat)](takimlar/gemdenetim/README.md)
[![Throughput](https://img.shields.io/badge/2xC7x_Saf--C-35.67_FPS_%28196x_CPU%29-1971c2?style=flat)](takimlar/gemdenetim/docs/v5_mimari_tasarim.md)
[![RAM](https://img.shields.io/badge/RAM-10.73_MB_RSS-5f3dc4?style=flat)](takimlar/gemdenetim/docs/v5_mimari_tasarim.md)
[![v6 Binary](https://img.shields.io/badge/v6_Tek_%C4%B0kili-118_KB_C99%2FNEON-e8590c?style=flat)](takimlar/gemdenetim/docs/v6_mimari_tasarim.md)
[![Demo](https://img.shields.io/badge/Demo_Videosu-YouTube-c92a2a?style=flat&logo=youtube&logoColor=white)](https://youtu.be/PThbBr_jhlQ)
[![Medium](https://img.shields.io/badge/Medium-Teknik_Yaz%C4%B1-000000?style=flat&logo=medium&logoColor=white)](https://medium.com/@canozyasar35/3-31-fpsten-35-67-fps-e-i%CC%87lk-g%C3%B6m%C3%BCl%C3%BC-npu-projemde-ti-am67a-t3-gemstone-o1-%C3%BCzerinde-%C3%B6%C4%9Frendiklerim-78d3c0573c01)
[![GitHub](https://img.shields.io/badge/GitHub-%40can--ozyasar-181717?style=flat&logo=github&logoColor=white)](https://github.com/can-ozyasar)
[![Lisans](https://img.shields.io/badge/Lisans-MIT-blue.svg)](takimlar/gemdenetim/LICENSE)

> **Proje Konumu:** Bu depo T3 Gemstone Challenge · Edge AI yarışma şablonunu (`takimlar/<takim-adi>/`) izler. **GemDenetim'e ait tüm kaynak kodu, C/Rust motorları, TIDL derleme çıktıları ve donanım doğrulama kayıtları doğrudan [`takimlar/gemdenetim/`](takimlar/gemdenetim/) dizinindedir.**

**Hızlı Erişim:**
[**Tam Teknik README**](takimlar/gemdenetim/README.md) ·
[**`v6` Canlı Video & SCADA Raporu**](takimlar/gemdenetim/docs/v6_mimari_tasarim.md) ·
[**`v5` Gerçek `o1-03` Silikon Raporu**](takimlar/gemdenetim/docs/v5_mimari_tasarim.md) ·
[**Saf-C / NEON Motorları**](takimlar/gemdenetim/src/native/) ·
[**Sıfır-Crate Rust Motoru**](takimlar/gemdenetim/src/rust/gemdenetim_rt/) ·
[**Canlı Donanım Demosu (YouTube)**](https://youtu.be/PThbBr_jhlQ) ·
[**Medium Teknik Yazısı**](https://medium.com/@canozyasar35/3-31-fpsten-35-67-fps-e-i%CC%87lk-g%C3%B6m%C3%BCl%C3%BC-npu-projemde-ti-am67a-t3-gemstone-o1-%C3%BCzerinde-%C3%B6%C4%9Frendiklerim-78d3c0573c01)

---

## Nedir ve Nasıl Çalışır?

Endüstriyel üretim hatlarında yüzey kusurları seyrektir ve türleri önceden bilinemez; her kusur için etiketli veri toplamak pratik değildir. **GemDenetim**, yalnızca **kusursuz** yüzey görüntüleriyle öğrenen, buluta bağlanmadan tamamen **T3 Gemstone O1 (TI AM67A: 2× C7x DSP + MMA, 4× ARM Cortex-A53)** üzerinde çalışan heterojen bir uç (edge) anomali tespit sistemidir.

```mermaid
flowchart LR
    IN["Kamera / Video (NV12 · RGB)"] --> PRE["ARM A53 NEON (0.089 ms dolgu)"]
    PRE --> C7X1["C7x_1 DSP+MMA (TIDL INT8)"]
    PRE --> C7X2["C7x_2 DSP+MMA (Paralel / AE)"]
    PRE --> LAB["ARM A53 NEON (CIE-Lab · 2.62 ms)"]
    C7X1 --> FUSE["Füzyon + 11B Weber OOD + IMU"]
    C7X2 --> FUSE
    LAB --> FUSE
    FUSE --> HUD["Zero-Copy NV12 HUD (0.169 ms)"]
    HUD --> OUT["Wave5 H.264 + C HTTP/MJPEG SCADA"]
```

### Sürüm Evrimi
1. **`v3` — Resmî Yarışma Teslimi ([`main`](https://github.com/can-ozyasar/challenge-01/tree/main) dalı):** EfficientAD-S (PDN-S) doku ağı **C7x+MMA (TIDL INT8, 22/22 düğüm)** üzerinde çalışırken boşta kalan **ARM Cortex-A53**'te paralel çalışan küresel ışıktan bağımsız **CIE-Lab renk sapması** kolu eklendi. Yarışma jürisinin fiziksel kart ölçümünde **`1,0000` AUROC** ve **`13,1 FPS`** ile doğrulandı.
2. **`v5` — Çıplak-Metal Silikon Optimizasyonu ([`v5`](https://github.com/can-ozyasar/challenge-01/tree/v5) dalı, gerçek `o1-03`):** Python ve ONNX Runtime tamamen kaldırılarak doğrudan **`libvx_tidl_rt.so`** üzerinden çalışan **saf-C99 + ARM NEON** ve **sıfır-crate Rust** motorları yazıldı; tek-çekirdekli öğrenci (`v5_odd_u8`) + 3-yönlü Model Soup ile çift-C7x'te **`35,67 FPS`** (`196,4×` CPU) ve **`10,73 MB` RSS** (tek çekirdek) elde edildi. Ayrıca 0 GPU eğitimiyle **10-shot "Göster-Öğret"** (`1,25 sn` adaptasyon, `0,9969` AUROC) kart üzerinde doğrulandı.
3. **`v6` — Tek-İkili Canlı Video & Gömülü SCADA (`v6` varsayılan dal):** Yalnızca `libc` + `libm` kullanan **`118 KB`** boyutunda tek bir C99/NEON ikilisine (`gemdenetim_v6_canli`) canlı video içi "Göster-Öğret", saf-C NV12→JPEG kodlayıcı, gömülü çok-iş-parçacıklı HTTP/MJPEG SCADA sunucusu ve Wave5 H.264 kaydı eklendi.

---

## Gerçek T3-GEM-O1 Silikon Sonuçları

> **Ölçüm Metodolojisi:** Tüm donanım ölçümleri fiziksel **T3 Gemstone O1 Obsidian** kartlarında (`o1-03`, `o1-05`, `o1-10`, `o1-11`; `Ubuntu 22.04.5 LTS`, `t3-gem-o1-edgeai 11.0`, `netVersion 0x20250429`) ve MVTec AD *carpet* resmî test setinde (**117 görüntü:** 28 sağlam, 89 kusurlu) alınmıştır. `256-bit dHash` veri sızıntısı denetiminde eğitim/doğrulama (`280`) ile test (`117`) arasındaki en yakın Hamming mesafesi **`73 / 256` (`0` yakın kopya)** olup tüm eşikler test setine bakılmadan belirlenmiştir. Ham kayıtlar: [`v3_donanim_sonuc.json`](takimlar/gemdenetim/docs/v3_donanim_sonuc.json), [`v5_o1_silikon_sonuc.json`](takimlar/gemdenetim/docs/v5_o1_silikon_sonuc.json), [`v5_o1_ileri_sonuc.json`](takimlar/gemdenetim/docs/v5_o1_ileri_sonuc.json).

### 1. Hız, Bellek ve Doğruluk Kıyaslaması (`117` Resmî Test Görüntüsü)

| Sürüm & Motor | Model & Giriş | Donanım Dağılımı | Görüntü AUROC | F1 (`FP / FN`) | Gerçek FPS | Gecikme (`p50 / p95`) | RAM (RSS) |
|---|---|---|---:|---:|---:|---:|---:|
| ARM A53 CPU baz (`v5_odd_u8`) | `Odd-Kernel` (`u8`) | `4×Cortex-A53` (CPU) | `0,9829` *(doku)* | — | `0,182` | `5.506,5 ms` ort. | — |
| ARM A53 CPU baz (`v3` FP32) | `PDN-S` (`f32`) | `4×Cortex-A53` (CPU) | `0,9916` | `0,977` (`0 / 4`) | `0,17` | `5.886,4 ms` ort. | `460 MB` |
| `v3` Python + ORT *(Jüri Teslimi)* | `PDN-S int8` (`f32`) | `1×C7x` + A53 CIE-Lab | **`1,0000`** | **`0,9944`** (`0 / 1`) | **`13,09`** *(Jüri: `13,1`)* | `76,3 ms` ort. | `287–449 MB` |
| `v3` Python + ORT *(Çift-C7x)* | `PDN-S int8` (`f32`) | `2×C7x` + A53 CIE-Lab | **`1,0000`** | **`0,9944`** (`0 / 1`) | **`22,62`** | `44,2 ms` etkin | `739,8 MB` |
| **`v5` Salt-C `gemdenetim_c_rt`** | `PDN-S int8` (`f32`) | `1×C7x_1` + A53 NEON | **`1,0000`** `[1,0–1,0]` | **`0,9944`** (`0 / 1`) | **`14,21`** | `70,30 / 70,94 ms` | **`11,48 MB`** |
| **`v5` Salt-C `gemdenetim_c_rt`** | **`v5_odd_u8` (`u8`)** | **`1×C7x_1` + A53 NEON** | **`1,0000`** `[1,0–1,0]` | `0,9889` *(Colab eşiği)* | **`20,74`** (`114,2×` CPU) | **`48,20 / 48,33 ms`** | **`10,73 MB`** |
| **`v5` Salt-C `gemdenetim_c_rt`** *(3-Kol)* | **`v5_odd_u8` + AE + Lab** | **`C7x_1 \|\| C7x_2 AE \|\| A53`** | **`1,0000`** `[1,0–1,0]` | `0,9889` | **`20,60`** | **`48,52 / 48,70 ms`** | **`13,29 MB`** |
| **`v5` Salt-C `gemdenetim_c_rt`** *(Çift-C7x)* | **`v5_odd_u8` (`u8`)** | **`2×C7x` örtüşmeli + NEON** | **`1,0000`** `[1,0–1,0]` | `0,9889` | **`35,67`** (**`196,4×` CPU**) | **`55,84 / 57,85 ms`** | **`19,47 MB`** |
| **`v5` Sıfır-Crate Rust `gemdenetim-rt`** | **`v5_odd_u8` (`u8`)** | `1×C7x` / `2×C7x` paralel | **`1,0000`** | `0,9889` | **`20,69` / `33,90`** | `48,33` / `58,16 ms` | `26,41 / 38,98 MB` |
| **`v5` 10-Shot "Göster-Öğret"** | `fewshot_64d_u8` (`11/11`) | `1×` / `2×C7x` + 4-Çek. NEON | **`0,9969`** (`107` test) | *(0 GPU eğitimi)* | **`15,98` / `26,12`** | `62,6 ms` ort. (`1,25 sn` öğr.) | `~176 MB` *(Py)* |

### 2. Silikon Kararlılığı, NEON Çekirdekleri ve Çevre Birimleri (`o1-03`)
- **2.000-Kare Çift-C7x Sürekli Stres Testi (`v5_odd_u8`):** Sabit **`34,42 FPS`**, **`19,56 MB` RSS**, SoC sıcaklığı `43,4 °C → 49,0 °C` (sıfır termal kısılma), **`DDR_SHARED_MEM: 18 alloc / 18 free / 0 open` (`0 B` DMA sızıntısı)**.
- **Cortex-A53 NEON Çekirdekleri (`libgem_hizli.so`, `21 KB`):**
  - CIE-Lab Mahalanobis (`56×56`): `8,915 ms →` **`2,620 ms`** (`3,40×`, NumPy ile maks. fark `8,4e-6`)
  - HWC→NCHW + `260×260` dolgu (`uint8` `vld3q_u8`): **`0,089 ms`** (bit-birebir) · (`float32`): `3,227 → 0,913 ms` (`3,53×`, fark `0,0`)
  - OpenCV'siz NV12 `1280×720 → 256×256` RGB: **`2,041 ms`** · Sıfır-Kopya `720p` NV12 HUD çizimi: **`0,169 ms`**
- **Canlı Donanım Sensörleri & TI Wave5 H.264:**
  - **`ICM-20948` IMU (`/dev/spidev0.3`):** Harici kütüphanesiz Linux `ioctl` ile doğrudan `chip_id 0xEA` doğrulandı (`119,9 Hz` kalibrasyon, durgun ivme gürültüsü `0,00182 g`, `98,7 Hz` canlı titreşim kapısı).
  - **`TI HDC2010` (`iio:device0`):** Canlı ortam okuması `36,83–39,13 °C` ve `%15,35–16,03 RH`.
  - **`TI Wave5` (`v4l2h264enc`) & 11B Weber OOD Kapısı:** `60` adet `720p` NV12 HUD karesi RGB kopyası olmadan donanım H.264 olarak kodlandı (`16,88 FPS` uçtan uca akış, `94,9 FPS` saf kodlayıcı); OOD kapısı `28/28` sağlam kareyi güvenli geçirip kapalı lensi `SAHNE_OOD` olarak yakaladı.

---

## Çoklu Sektör Genelleme ve 10-Shot "Göster-Öğret"

### 3 Endüstriyel Sektörde Gerçek `o1-11` Doğrulaması (`1.238` Test Görüntüsü)
Aynı kod ve aynı birleşim ağırlığı (`w = 0,50`) ile sıfır hiperparametre değişikliğiyle ölçülmüştür ([`docs/ablasyon_ve_genelleme.md`](takimlar/gemdenetim/docs/ablasyon_ve_genelleme.md)):

| Sektör & Veri Seti | Test Görüntüsü | Görüntü AUROC | AP | F1 | Yanlış Alarm (FPR) | `2×C7x` Hızı |
|---|---:|---:|---:|---:|---:|---:|
| **Tekstil** (*MVTec AD carpet*) | `117` | **`1,0000`** | **`1,0000`** | **`0,994`** | **`0 / 28` (`%0,0`)** | **`22,62 FPS`** |
| **Seramik Karo** (*MVTec AD tile*) | `117` | **`0,9968`** | **`0,9988`** | **`0,969`** | **`0 / 33` (`%0,0`)** | **`22,34 FPS`** |
| **Fabrika Metal Komütatör** (*KolektorSDD2*) | `1.004` | `0,9397` *(gri metalik sınır)* | **`0,8136`** | **`0,724`** | — | **`23,93 FPS`** (`41,95 sn`) |

### Sıfır-Eğitimli 10-Shot "Göster-Öğret" (`fewshot_64d_u8`, 0 GPU Eğitimi)
- **5 Görülmemiş MVTec Kategorisi (`520` test görüntüsü, Colab doğrulaması):** `carpet` **`0,9872`** · `tile` **`0,9957`** · `bottle` **`0,9944`** · `leather` `0,8922` · `wood` `0,8575` → **Ortalama `0,9454` AUROC** (~`1,2 sn` adaptasyon).
- **Fiziksel `o1-03` Kartında (`carpet`, `10` sağlam → `107` test):** **`1,25 sn`** kart üstü öğrenme, **`0,9969` AUROC**, 4-çekirdek NEON `int16` eşleme `13,79 ms`, Tek-C7x **`15,98 FPS`** / Çift-C7x **`26,12 FPS`**.

![T3-GEM-O1 Donanım ve Kusur Analizi](takimlar/gemdenetim/docs/grafikler.svg)

---

## `v6` Tek-İkili Canlı Video & Gömülü C SCADA Motoru (`gemdenetim_v6_canli`)

> **Doğrulama Durumu:** `v6` canlı video/SCADA ikilisi yerel `x86_64` ortamında uçtan uca doğrulanmıştır ([`docs/v6_mimari_tasarim.md`](takimlar/gemdenetim/docs/v6_mimari_tasarim.md)); fiziksel T3-GEM-O1 kartı üzerinde `fewshot_64d_u8` + Wave5 canlı akış ölçümleri bir sonraki kart oturumunda eklenecektir.

- **Sıfır Dış Bağımlılık (`118 KB`):** Yalnızca `libc` + `libm` (`-O3 -Wall -Wextra -Werror`, `0` uyarı); Python, ONNX Runtime, OpenCV ve `libjpeg` gerektirmez.
- **İki Canlı Mod:** `--mod goster-ogret` (canlı videonun ilk `K` sağlam karesinden anında öğrenip denetime geçer) ve `--mod uretim` (`v5_odd_u8` + paralel NEON CIE-Lab).
- **Saf-C NV12→JPEG + Gömülü SCADA:** [`gem_jpeg.c`](takimlar/gemdenetim/src/native/gem_jpeg.c) RGB ara dönüşümü olmadan doğrudan 4:2:0 Baseline JPEG üretir; POSIX soket HTTP sunucusu `/`, `/mjpeg`, `/durum` ve `POST /yeniden-ogren` uçlarını sunar.
- **Yerel `x86_64` Sentetik Konveyör Testi (`640×360`, `60` kare):** `59,68 ms` 10-kare öğrenme, **`35 / 35` kusur tespiti**, **`0 / 15` yanlış alarm**, **`3,86 MB` RSS** (canlı HTTP/MJPEG açıkken), `SIGTERM` temiz kapanış.

---

## Öne Çıkan TI TIDL 11.0 & AM67A Mühendislik Bulguları

1. **`1.286×` Katman / `4,18×` Ağ Hızlanması (`training/tidl_uyumlu.py`):** TIDL `11_00_06_00` içe aktarıcısındaki `Mul(x, x)` çökmesini aşmak için ilk sürümde kullanılan `AveragePool(1×1)` katmanının C7x donanım döngü profilinde (`debug_level=1`) tek başına **`227,2 ms`** (%77,2) tükettiği tespit edildi; eşdeğer vektörize `Add(b, a)` (`0,177 ms`) ile toplam model süresi `298,3 ms → 71,3 ms` seviyesine indirildi (CPU ile göreli fark `3,88·10⁻⁷`).
2. **C7x-Yerli Tek-Çekirdekli Öğrenci (`v5_odd_u8`) + Model Soup:** `4×4` konvolüsyonların `5×5` sıfır dolgusu yerine doğuştan tek çekirdekli (`5×5 / 3×3 / 1×1`) öğrenciyle MAC yükü **`%63`** azaltıldı (`23/23` düğüm `%100` C7x); 3 farklı tohumun ağırlık ortalaması (Model Soup) yalnız doku AUROC'unu `0,9623–0,9687 → 0,9807`'ye (`o1-03` INT8'de `0,9829`, CIE-Lab ile `1,0000`) taşıdı.
3. **Gerçek Silikonda Keşfedilen `libvx_tidl_rt.so` Kuralları:** Kapanış `SIGSEGV`'sini önlemek için `TIDLRT_freeSharedMem()` çağrısının `TIDLRT_delete()`'ten **önce** yapılması, `libvx_tidl_rt.so`'nun `RTLD_NODELETE` ile tutulması ve `sTIDLRT_PerfStats_t` GTC (`200 MHz`) sayaçlarının nanosaniye cinsinden yorumlanması gerçek kartta doğrulanarak C ve Rust motorlarına işlendi.
4. **SAHI-Edge Karo Ölçek Kayması Düzeltmesi:** `512×512 → 256×256` rastgele karo eğitimi (`--karo-egitim`) ile `2×2` karolama başarımı `0,9005 → 0,9611` AUROC (`+6,06` puan) seviyesine çıkarıldı.

---

## Repo Haritası ve Dallar

| Yol | İçerik |
|---|---|
| **[`takimlar/gemdenetim/`](takimlar/gemdenetim/)** | **Ana proje dizini** — tam teknik README, modeller, test seti ve tüm çıktılar |
| [`takimlar/gemdenetim/src/native/`](takimlar/gemdenetim/src/native/) | `v5` / `v6` saf-C99 + ARM NEON çekirdekleri, `libvx_tidl_rt.so` sarmalayıcı, NV12→JPEG, HTTP/MJPEG SCADA |
| [`takimlar/gemdenetim/src/rust/gemdenetim_rt/`](takimlar/gemdenetim/src/rust/gemdenetim_rt/) | Sıfır-crate çevrimdışı Rust çıkarım motoru (`cargo build --release --offline`) |
| [`takimlar/gemdenetim/src/`](takimlar/gemdenetim/src/) | `v3`–`v5` Python çıkarım, 3 panelli web konsolu, `ICM-20948` / `HDC2010` / GPIO ve OOD kapıları |
| [`takimlar/gemdenetim/training/`](takimlar/gemdenetim/training/) | Eğitim, TIDL 11.0 derleyici uyarlamaları (`tidl_uyumlu.py`), ablasyon ve donanım test betikleri |
| [`takimlar/gemdenetim/docs/`](takimlar/gemdenetim/docs/) | Tüm ham silikon JSON/CSV logları, `v4`/`v5`/`v6` mimari raporları, kusur ve dayanım analizleri |
| [`olcum/`](olcum/) · [`sablon/`](sablon/) | T3 Gemstone Challenge resmî şablon ve ölçüm araçları |

### Dallar

| Dal | Kapsam |
|---|---|
| **`v6`** *(varsayılan)* | En güncel sürüm: `v5` gerçek `o1-03` silikon motorları + `118 KB` tek-ikili saf-C99/NEON canlı video & SCADA motoru |
| [`v5`](https://github.com/can-ozyasar/challenge-01/tree/v5) | Gerçek `o1-03` silikonunda doğrulanmış 0-Python C/Rust motorları (`35,67 FPS`, `10,73 MB` RSS) |
| [`main`](https://github.com/can-ozyasar/challenge-01/tree/main) | T3 Gemstone Challenge · Edge AI **resmî `v3` jüri teslimi** (`1,0000` AUROC, `13,1 FPS`) |

---

## Hızlı Başlangıç

```bash
cd takimlar/gemdenetim

# 1) v5 / v6 saf-C + ARM NEON ikililerini derle (<1 sn, harici kütüphane yok)
bash src/native/derle.sh

# 2) v6 tek-ikili canlı video + 10-shot Göster-Öğret + gömülü HTTP/MJPEG SCADA
./src/native/gemdenetim_v6_canli \
  --mod goster-ogret --kaynak video.mp4 --model-dizini model/v5 \
  --egit-kare 10 --banka 1024 --web-port 8765 --cikti-video cikti.mp4

# 3) v5 gerçek T3-GEM-O1 çift-C7x ölçümü (0 Python, 0 ONNX Runtime)
./src/native/gemdenetim_c_rt kart-olcum model/v5 --cift --uint8 --artifacts v5_odd_u8 --tekrar 200

# 4) v5 sıfır-crate çevrimdışı Rust derleme ve ölçüm
(cd src/rust/gemdenetim_rt && cargo build --release --offline)
./src/rust/gemdenetim_rt/target/release/gemdenetim-rt kart-olcum model/v5 --cift --uint8 --artifacts v5_odd_u8 --tekrar 200

# 5) Yarışma şablonu uyumluluk kontrolü (repo kökünden)
cd ../.. && python3 olcum/kontrol.py --takim gemdenetim
```

---

## Takım, Bağlantılar ve Lisans

- **Takım:** SAÜ Synapse — Proje: **GemDenetim**
- **Takım Kaptanı:** [@can-ozyasar](https://github.com/can-ozyasar) ([GitHub Profili](https://github.com/can-ozyasar))
- **Üyeler:** [@can-ozyasar](https://github.com/can-ozyasar), [@ahmettarikturkmen](https://github.com/ahmettarikturkmen)
- **Medium Yazısı:** [3,31 FPS'ten 35,67 FPS'e: İlk Gömülü NPU Projemde TI AM67A (T3 Gemstone O1) Üzerinde Öğrendiklerim](https://medium.com/@canozyasar35/3-31-fpsten-35-67-fps-e-i%CC%87lk-g%C3%B6m%C3%BCl%C3%BC-npu-projemde-ti-am67a-t3-gemstone-o1-%C3%BCzerinde-%C3%B6%C4%9Frendiklerim-78d3c0573c01)
- **Demo Videosu:** [YouTube (Gerçek T3-GEM-O1 Canlı Çıkarım)](https://youtu.be/PThbBr_jhlQ)
- **Lisans:** MIT ([`takimlar/gemdenetim/LICENSE`](takimlar/gemdenetim/LICENSE)). Test ve demo görüntülerindeki [MVTec AD](https://www.mvtec.com/company/research/datasets/mvtec-ad) örnekleri yalnızca ticari olmayan amaçla kullanılan **CC BY-NC-SA 4.0** lisansına tabidir.

---

<details>
<summary><strong>Orijinal T3 Gemstone Challenge · Edge AI Referans Repo Bilgisi</strong></summary>

<br/>

<p align="center">
    <picture>
        <source media="(prefers-color-scheme: dark)" srcset=".meta/logo-dark.png" width="35%" />
        <source media="(prefers-color-scheme: light)" srcset=".meta/logo-light.png" width="35%" />
        <img alt="T3 Foundation" src=".meta/logo-light.png" width="35%" />
    </picture>
</p>

Bu fork, [t3gemstone/challenge-01](https://github.com/t3gemstone/challenge-01) referans deposundan oluşturulmuştur. T3 Gemstone Challenge, T3 Vakfı'nın **T3 Gemstone O1** (TI AM67A · J722S, Edge AI SDK 11.0) kartı etrafında düzenlediği Edge AI yarışmasıdır.

- **Dokümantasyon:** [docs.t3gemstone.org](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/overview)
- **Değerlendirme Aracı:** `sudo python3 olcum/calistir.py --takim gemdenetim` ([`olcum/README.md`](olcum/README.md))
- **Şablon Denetimi:** `python3 olcum/kontrol.py --takim gemdenetim` ([`.github/workflows/takim-kontrolu.yml`](.github/workflows/takim-kontrolu.yml))

</details>
