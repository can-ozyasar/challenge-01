# GemDenetim v5 — Fiziksel T3 Gemstone O1 (`o1-03`) Silikon Doğrulamalı Mimari Raporu

`GemDenetim v5`, kabul edilen 90 T3 Gemstone O1 topluluk deposunun mühendislik analizinden (`docs/kabul_edilen_repolar_teknik_analiz.md`) seçilen en yüksek etkili yaklaşımları bir araya getirir ve **tümü fiziksel `T3 Gemstone O1 Obsidian (o1-03)` kartı + Colab Tesla T4 GPU üzerinde gerçek silikonla ölçülmüş** verilerle doğrular.

- **Donanım & SDK:** `T3 Gemstone O1 Obsidian (o1-03)` · `Linux 6.12.24-ti #1 SMP PREEMPT_RT aarch64` · `Ubuntu 22.04.5 LTS` · `t3-gem-o1-edgeai 11.0` (`arm-tidl-j722s 11.0.0-2`, `netVersion 0x20250429`) · `Dual C7x+MMA` (`7e000000.dsp` + `7e200000.dsp` running) · `HDC2010` (`iio:device0`) · `ICM-20948` (`/dev/spidev0.*`).
- **Veri Sızıntısı Denetimi:** `256-bit dHash` algısal özet kontrolü (`280` sağlam eğitim+doğrulama vs `117` test) → en yakın Hamming mesafesi **`73 / 256`**, yakın kopya **`0`**. Tüm eşikler ve `model/ood_kapisi.json` yalnızca `280` sağlam eğitim+doğrulama karesinden hesaplanmıştır.

---

## 1. Gerçek `o1-03` Silikon Hız, Bellek ve Doğruluk Kıyaslaması (`117` Resmî Test Görüntüsü)

| Sürüm / Motor (`o1-03` Gerçek Silikon) | Model & Giriş | Donanım Dağılımı | Görüntü AUROC (`10k` Bootstrap %95 GA) | F1 (`FP / FN`) | Gerçek FPS | p50 / p95 (ms) | Saf C7x (ms) | RAM (RSS) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `v3/v4` Python + ORT *(referans)* | `PDN-S int8` (`f32`) | `1×C7x` / `2×C7x` | `1.0000` | `0.9944` (`0 / 1`) | `13.09` / `22.62` | `76.4` / — | `~68` | `~380 MB` |
| **v5 Salt-C `gemdenetim_c_rt`** *(0 Python/ORT)* | `PDN-S int8` (`f32`) | `1×C7x_1 + A53 NEON` | **`1.0000`** `[1.0000, 1.0000]` | **`0.9944`** (`0 / 1`) | **`14.21 FPS`** | `70.30 / 70.94` | `68.11` | **`11.48 MB`** |
| **v5 Salt-C `gemdenetim_c_rt`** *(3-Kol)* | `PDN-S + AE + Lab` | `C7x_1 \|\| C7x_2 \|\| A53 NEON` | `1.0000` | `0.9944` | **`14.10 FPS`** | `70.88 / 71.27` | `68.29` | **`13.52 MB`** |
| **v5 Salt-C `gemdenetim_c_rt`** *(Çift-C7x)* | `PDN-S int8` (`f32`) | `2×C7x` paralel + NEON | `1.0000` | `0.9944` | **`22.96 FPS`** | `86.82 / 88.97` | `81.95` | **`21.51 MB`** |
| **v5 Salt-C `gemdenetim_c_rt` (`v5_odd_u8`)** | **Odd-Kernel Model Soup (`uint8`)** | **`1×C7x_1 + A53 NEON`** | **`1.0000`** `[1.0000, 1.0000]` | **`0.9889`** *(Colab eşiği)* | **`20.74 FPS`** | **`48.20 / 48.33`** | **`47.35`** | **`10.73 MB`** |
| **v5 Salt-C `gemdenetim_c_rt` (`v5_odd_u8` 3-Kol)** | **Odd-Kernel + AE + NEON Lab** | **`C7x_1 \|\| C7x_2 AE \|\| A53 NEON`** | **`1.0000`** `[1.0000, 1.0000]` | `0.9889` | **`20.60 FPS`** | **`48.52 / 48.70`** | **`47.41`** | **`13.29 MB`** |
| **v5 Salt-C `gemdenetim_c_rt` (`v5_odd_u8` Çift-C7x)** | **Odd-Kernel Model Soup (`uint8`)** | **`2×C7x` örtüşmeli + NEON** | **`1.0000`** `[1.0000, 1.0000]` | `0.9889` | **`35.67 FPS`** *(2k soak: `34.42`)* | **`55.84 / 57.85`** | **`54.95`** | **`19.47 MB`** |
| **v5 Rust `gemdenetim-rt` (`0` dış crate)** | **Odd-Kernel Model Soup (`uint8`)** | **`1×C7x_1` / `2×C7x` paralel** | `1.0000` | `0.9889` | **`20.69` / `33.90 FPS`** | `48.33` / `58.16` | `47.38` / `55.00` | **`26.41` / `38.98 MB`** |
| **v5 Few-Shot "Göster-Öğret" (`10-shot`)** | **`fewshot_64d_u8` (`11/11` C7x)** | `1×C7x` / `2×C7x` + **4-Çek. NEON** | **`0.9969`** (`107` kalan test) | *(0 GPU eğitimi)* | **`15.98` / `26.12 FPS`** | `62.6` ort. | `33.72` C7x + **`13.79`** NEON | `~176 MB` *(Py)* |

> **Öne Çıkan Sıçramalar (`o1-03` Gerçek Silikon — `ARM CPU` baz `5.506,5 ms / 0.182 FPS`):**
> - **ARM CPU'ya Göre Gerçek Hızlanma (`v5_odd_u8`):** Tek C7x **`114.2×`** · Örtüşmeli Çift-C7x **`196.4×`**!
> - **`v3/v4` → `v5` Hızlanma:** Tek C7x `13.09 → 20.74 FPS` (**`+%58.4`**) · 3-Kol `12.99 → 20.60 FPS` (**`+%58.6`**) · Çift C7x `22.62 → 35.67 FPS` (**`+%57.7`**)
> - **RAM Ayak İzi:** `~380 MB` (Python+ORT) → **`10.73 MB`** (Tek C7x) / **`13.29 MB`** (3-Kol) / **`19.47 MB`** (Çift C7x) — **`~20×–35×` bellek düşüşü**
> - **2.000-Kare Çift-C7x Kararlılık & Termal Test (`v5_odd_u8`):** `34.42 FPS`, `19.56 MB RSS`, SoC sıcaklığı `43.4 °C → 49.0 °C`, `HDC2010` ortam `39.13 °C / %15.35 RH`, **`DDR_SHARED_MEM: 18 alloc / 18 free / 0 open (0 bayt sızıntı)`**.

---

## 2. Mimari Yenilikler, Ablasyonlar ve Silikon Bulguları

### A) C7x-Yerli Tek-Çekirdekli Öğrenci (`v5_odd_u8`) + 3-Yönlü Model Soup (`ede-tek` + `karakulak`)
- `v1–v4`'teki `4×4 stride=1` evrişimler TIDL 11.0'da `5×5` sıfır dolgusuna zorlandığından öğrenci `23.05 GMAC` tüketiyordu.
- `TekCekirdekPdnOgrenciV5` (`96→192→192→384`, `260 → 128 → 64 → 60 → 56`, yalnızca `5×5 / 3×3 / 1×1` tek çekirdekler, sıfır `AvgPool`, `-%63` öğrenci MAC) `23/23` düğüm **`%100` tek alt grafik C7x** (`8.15 MB`, `0x20250429`, `uint8` giriş) olarak derlendi.
- **3-Yönlü Model Soup Ablasyonu (yalnız doku kolu, Colab):** Tohum `42`: `0.9687`, Tohum `137`: `0.9679`, Tohum `2026`: `0.9623` → **Model Soup:** **`0.9807`** (`+1.20` ile `+1.84` puan ücretsiz kazanç). Gerçek `o1-03` C7x INT8 silikonunda yalnız doku **`0.9829`**, A53 NEON CIE-Lab ile birleşik **`1.0000` AUROC**!

### B) Sıfır-Eğitimli 10-Fotoğraflık "Göster-Öğret" (`fewshot_64d_u8` + NEON `int16` PatchCore — `ktu-uzay-turkuaz` + `sahin`)
- Dondurulmuş ImageNet `PDN-S` öğretmen + sabit ortogonal `1×1` `384→64` projeksiyon (`11/11` düğüm `%100` C7x `uint8`, `5.18 MB`, `0x20250429`, `o1-03`'te `33.66 ms`).
- **5 Görülmemiş MVTec Kategorisinde 10-Shot (Colab GPU, 0 Eğitim, `520` Test Görüntüsü):**
  - `carpet`: **`0.9872`** · `tile`: **`0.9957`** · `bottle`: **`0.9944`** · `leather`: **`0.8922`** · `wood`: **`0.8575`** → **Ortalama `0.9454` AUROC** (~`1.2 sn` adaptasyon).
- **Gerçek `o1-03` Silikon Doğrulaması (`carpet` `K=10` → kalan `107` test, `docs/v5_o1_ileri_sonuc.json`):**
  - 4-çekirdek `pthread` + ARM NEON `int16` optimizasyonuyla PatchCore eşleştirme `48.60 ms → 13.79 ms` (**`3.52×`**) düştü.
  - Kart üstünde **`1.25 sn`** öğrenme, **`0.9969` AUROC**, Tek C7x **`15.98 FPS`**, Çift C7x **`26.12 FPS`** (`ktu-uzay-turkuaz`'ın `5.7 FPS / 0.848` tabanına göre **`4.6×` hız + `+14.9` puan AUROC**).

### C2) Canlı Fiziksel Sensörler (`ICM-20948` ioctl + `HDC2010`) ve TI `Wave5` Donanım H.264 (`docs/v5_o1_ileri_sonuc.json`)
- **Sıfır-Bağımlılıklı Linux `ioctl` `/dev/spidev0.3` `ICM-20948` (`src/imu_kapisi.py`):** Harici `spidev` paketi olmadan `o1-03` üzerinde doğrudan **`chip_id 0xEA`** okundu; `119.9 Hz` kalibrasyon (`yercekimi 0.9878 g`, durgun gürültü **`0.00182 g`**), `98.7 Hz` canlı titreşim kapısı aktif.
- **`TI HDC2010` (`iio:device0`):** Canlı okuma `36.83–39.13 °C`, `%15.35–16.03 RH`.
- **Sıfır-Kopya NV12 `1280×720` HUD (`0.169 ms`) + TI `Wave5` H.264 (`v4l2h264enc`):** `60` adet `720p` NV12 HUD karesi gerçek `Wave5` donanım H.264 kodlayıcısıyla (`h264` akışı oluşturularak) tam RGB dönüşümü olmadan kodlandı (saf `Wave5` `94.9 FPS`, `stdin` canlı akış boru hattı `16.88 FPS`).

### C) SAHI-Edge `512×512 → 256×256` Karo Ölçek Kayması Düzeltmesi (`--karo-egitim`)
- `v4`'te `256×256` eğitilmiş modelle `2×2` `512×512` karolama yapıldığında ölçek kayması nedeniyle AUROC `0.9005`'e düşüyordu. `v5` `512×512 → 256×256` rastgele karo eğitimiyle aynı `2×2` değerlendirme **`0.9005 → 0.9611` AUROC (`+6.06` puan)** değerine yükseldi.

### D) Cortex-A53 NEON (`libgem_hizli.so`, `21 KB`) Gerçek `o1-03` Hız ve Eşlik Ölçümleri (`docs/v5_donanim_sonuc.json`)
| Çekirdek (`o1-03` Cortex-A53 `aarch64-neon`) | NumPy (ms) | C/NEON (ms) | Hızlanma | Maks. Sayısal Fark |
|---|---:|---:|---:|---:|
| CIE-Lab Mahalanobis (`56×56`) | `8.915` | **`2.620`** | **`3.40×`** | `8.4e-6` |
| HWC→NCHW + `260×260` dolgu (`float32`) | `3.227` | **`0.913`** | **`3.53×`** | `0.0` (bit-birebir) |
| HWC→NCHW + `260×260` dolgu (`uint8` NEON `vld3q_u8`) | — | **`0.089`** | **`~36×`** | `0` (bit-birebir) |
| OpenCV'siz NV12 `1280×720` → `256×256` RGB | — | **`2.041`** | — | Doğrulandı |
| Sıfır-Kopya NV12 `1280×720` Doğrudan HUD Çizimi | — | **`0.169`** | — | Doğrulandı |

### E) Gerçek Silikonda Keşfedilen TI-TIDL Çalışma Zamanı Kuralları
1. **`TIDLRT_freeSharedMem` → `TIDLRT_delete` Sırası:** Son `TIDLRT_delete()` çağrısı dahili `appDeInit()` ile DMA ortak bellek havuzunu kapattığı için `TIDLRT_freeSharedMem()` mutlaka `TIDLRT_delete()`'ten **önce** çağrılmalıdır; aksi hâlde kapanışta `SIGSEGV` oluşur.
2. **`RTLD_NODELETE` Kuralı:** `libvx_tidl_rt.so` süreç içinde `dlclose()` edilmemeli, `RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE` ile tutulmalıdır.
3. **`sTIDLRT_PerfStats_t` Birimi:** GTC (`200 MHz`) donanım zaman damgaları mikrosaniye değil **nanosaniye** birimindedir (`cp_in 0.244 ms`, `c7x_proc 47.35 ms`, `cp_out 0.079 ms`).
4. **TIOVX Semafor & OOD Güvenliği:** `GuvenliKapatma` (`RLock` + `SIGTERM`/`SIGINT`), `c7x_on_kontrol` (`rpmsg_chrdev` + `0x20250429`), 11B Weber OOD kapısı (`28/28` sağlam test karesi güvenli, kamera kapanması `SAHNE_OOD`) ve korumalı çevrimiçi EMA adaptasyonun tamamı `o1-03` üzerinde doğrulandı.

---

## 3. Yeniden Üretilebilirlik ve Dosya Dizini
- **Salt-C Doğrudan Motor (`41 KB`):** `src/native/gem_hizli.c`, `src/native/gem_tidl_rt.c`, `src/native/gem_cli.c`, `src/native/derle.sh`
- **Sıfır-Crate Çevrimdışı Rust Motoru (`0` bağımlılık):** `src/rust/gemdenetim_rt/` (`cargo build --release --offline`)
- **Python v5 Orkestratör & Modüller:** `src/v5_motor.py`, `src/hizli_cekirdek.py`, `src/tidl_dogrudan.py`, `src/donanim_guvenlik.py`, `src/ood_ve_adaptasyon.py`, `src/goster_ogret.py`, `src/demo.py` (`--v5 --adaptif`)
- **Eğitim & Kart Testleri:** `training/qat_ve_ae_v5.py`, `training/v5_colab_hatti.py`, `training/v5_donanim_testi.py`, `training/v5_o1_silikon_dogrulama.py`, `training/o1_v5_tam_kiyas.sh`
- **Ham Doğrulama Kayıtları:** `docs/v5_o1_silikon_sonuc.json`, `docs/v5_o1_ileri_sonuc.json`, `docs/v5_donanim_sonuc.json`, `docs/v5_colab_sonuclar.json`, `docs/v5_tidl_derleme_ozet.json`, `docs/v5_yerel_dogrulama.json`
