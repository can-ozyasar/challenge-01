# GemDenetim — T3-GEM-O1 (TI AM67A) Üzerinde Gerçek Zamanlı Yüzey Kusur Tespiti

[![T3 Gemstone Challenge](https://img.shields.io/badge/T3_Gemstone_Challenge-Edge_AI_Finalist-0b7285?style=flat)](https://docs.t3gemstone.org/tr/competitions/t3-gemstone-challenge/edge-ai/overview)
[![SoC](https://img.shields.io/badge/SoC-TI_AM67A_%C2%B7_2xC7x_+_4xA53-d9480f?style=flat&logo=texasinstruments&logoColor=white)](https://www.ti.com/product/AM67A)
[![AUROC](https://img.shields.io/badge/MVTec_AUROC-1.0000-2f9e44?style=flat)](takimlar/gemdenetim/README.md)
[![Throughput](https://img.shields.io/badge/2xC7x_Saf--C-35.67_FPS_%28196x_CPU%29-1971c2?style=flat)](takimlar/gemdenetim/docs/v5_mimari_tasarim.md)
[![RAM](https://img.shields.io/badge/RAM-10.73_MB_RSS-5f3dc4?style=flat)](takimlar/gemdenetim/docs/v5_mimari_tasarim.md)
[![v6 Binary](https://img.shields.io/badge/v6_Tek_%C4%B0kili-118_KB_C99%2FNEON-e8590c?style=flat)](takimlar/gemdenetim/docs/v6_mimari_tasarim.md)
[![Demo](https://img.shields.io/badge/Demo_Videosu-YouTube-c92a2a?style=flat&logo=youtube&logoColor=white)](https://youtu.be/PThbBr_jhlQ)
[![Lisans](https://img.shields.io/badge/Lisans-MIT-blue.svg)](takimlar/gemdenetim/LICENSE)

> **Proje Konumu:** Bu repo, T3 Gemstone Challenge · Edge AI yarışma şablonu (`takimlar/<takim-adi>/`) üzerine kuruludur. **GemDenetim projesinin tüm kaynak kodu, C/Rust motorları, TIDL derleme çıktıları ve donanım raporları doğrudan [`takimlar/gemdenetim/`](takimlar/gemdenetim/) klasöründedir.**

**Hızlı Bağlantılar:**
[**Proje README (Tam Teknik Belge)**](takimlar/gemdenetim/README.md) ·
[**`v6` 118 KB Canlı Video & SCADA Raporu**](takimlar/gemdenetim/docs/v6_mimari_tasarim.md) ·
[**`v5` Gerçek `o1-03` Silikon C/Rust Raporu**](takimlar/gemdenetim/docs/v5_mimari_tasarim.md) ·
[**Saf-C / NEON Kaynak Kodu**](takimlar/gemdenetim/src/native/) ·
[**Sıfır-Crate Rust Motoru**](takimlar/gemdenetim/src/rust/gemdenetim_rt/) ·
[**Canlı Donanım Demosu (YouTube)**](https://youtu.be/PThbBr_jhlQ)

---

## Özet

**GemDenetim**, yalnızca **kusursuz** yüzey örnekleriyle eğitilen ve çıkarımı tamamen **T3 Gemstone O1 (TI AM67A)** geliştirme kartı üzerinde, internetsiz olarak yapan heterojen bir endüstriyel anomali tespit sistemidir.

- **Yarışma Tabanı (`v3` — Resmî Jüri Teslimi, `main` dalı):** EfficientAD-S (PDN-S) doku ağı **C7x DSP + MMA (TIDL INT8, 22/22 düğüm)** üzerinde çalışırken, boşta kalan **ARM Cortex-A53** çekirdeğinde eşzamanlı koşan küresel ışıktan bağımsız **CIE-Lab Mahalanobis renk sapması** kolu düşük kontrastlı lekeleri yakalar. Jüri kartında **`1,0000` AUROC** ve **`13,1 FPS`** ile doğrulanarak **T3 Gemstone Challenge · Edge AI Finalisti** oldu.
- **Yarışma Sonrası Silikon Optimizasyonu (`v5` — Gerçek `o1-03` Silikonu):** Python ve ONNX Runtime tamamen kaldırılarak doğrudan **`libvx_tidl_rt.so`** üzerinden çalışan **saf-C99 + ARM NEON** ve **sıfır-crate Rust** motorları yazıldı; çift C7x çekirdeğinde **`35,67 FPS`** (ARM CPU'ya göre **`196×`** hızlanma), **`10,73 MB` RSS** (tek çekirdek) / **`19,47 MB` RSS** (çift çekirdek), **2.000-kare stres testinde `0 B` bellek sızıntısı** ve **10-shot "Göster-Öğret"** (`1,25 sn` kart üstü öğrenmeyle `0,9969` AUROC) elde edildi.
- **Tek-İkili Canlı Video & Gömülü SCADA (`v6` — Aktif Varsayılan Dal):** Yalnızca `libc` + `libm` kullanan **`118 KB`** boyutunda tek bir C99/NEON ikilisi (`gemdenetim_v6_canli`) ile sıfır-kopya NV12 → **TI Wave5 H.264** kaydı, saf-C NV12→JPEG kodlayıcı ve gömülü çok-iş-parçacıklı HTTP/MJPEG SCADA sunucusu eklendi.

---

## Gerçek Donanım Sonuçları (`T3-GEM-O1` · TI AM67A)

Tüm kart ölçümleri fiziksel T3 Gemstone O1 (`o1-03`, `o1-05`, `o1-10`, `o1-11`) donanımında, MVTec AD *carpet* resmî test seti (**117 görüntü**: 28 sağlam, 89 kusurlu) üzerinde alınmıştır.

| Sürüm & Motor | Donanım Dağılımı | Görüntü AUROC | Gerçek FPS | RAM (RSS) | Not |
|---|---|---:|---:|---:|---|
| ARM A53 CPU (FP32 referans) | `4×Cortex-A53` | `0,9916` | `0,18` | `460 MB` | Temel CPU karşılaştırması |
| `v3` Python + ORT *(Resmî Teslim)* | `1×C7x` + A53 CIE-Lab | **`1,0000`** | `13,09` *(Jüri: `13,1`)* | `287 MB` | `0/28` FPR, F1 `0,9944`, `2×C7x`: `22,62 FPS` |
| **`v5` Salt-C `gemdenetim_c_rt`** | `1×C7x_1` + A53 NEON | **`1,0000`** | **`20,74`** (`48,2 ms`) | **`10,73 MB`** | 0 Python / 0 ONNX Runtime |
| **`v5` Salt-C `gemdenetim_c_rt` (3-Kol)** | `C7x_1 \|\| C7x_2 AE \|\| A53 NEON` | **`1,0000`** | **`20,60`** (`48,5 ms`) | **`13,29 MB`** | Doku + Otokodlayıcı + Renk paralel |
| **`v5` Salt-C `gemdenetim_c_rt` (Çift-C7x)** | `2×C7x` örtüşmeli + NEON | **`1,0000`** | **`35,67`** (`196×` CPU) | **`19,47 MB`** | 2.000 karede `0 B` DDR sızıntısı (`49,0 °C`) |
| **`v5` Sıfır-Crate Rust `gemdenetim-rt`** | `1×C7x` / `2×C7x` paralel | **`1,0000`** | **`20,69` / `33,90`** | `26,4 / 39,0 MB` | Çevrimdışı `--offline` derleme |
| **`v5` 10-Shot "Göster-Öğret"** | `11/11` C7x + 4-Çek. NEON `int16` | **`0,9969`** | **`15,98` / `26,12`** | — | `1,25 sn` öğrenme · 5 MVTec kat. ort. `0,9454` |
| **`v6` `gemdenetim_v6_canli` (`118 KB`)** | C99/NEON + Wave5 + HTTP/MJPEG | `35/35` yakalama *(x86 doğrulama)* | — | **`3,86 MB`** | 0 dış bağımlılık, `0/15` yanlış alarm *(O1 kart ölçümü sırada)* |

**Çoklu Sektör Genelleme (Gerçek `o1-11`, sıfır kod/hiperparametre değişikliği, toplam 1.238 test görüntüsü):**
- **Tekstil (*MVTec carpet*, 117 test):** AUROC **`1,0000`**, F1 **`0,994`**, `0/28` FPR
- **Seramik karo (*MVTec tile*, 117 test):** AUROC **`0,9968`** (`0,9921 → 0,9968`), `0/33` FPR
- **Fabrika metal komütatör (*KolektorSDD2*, 1.004 test):** AP **`0,8136`**, `2×C7x` **`23,93 FPS`** (`41,95 sn` toplam)

![T3-GEM-O1 Donanım ve Kusur Analizi](takimlar/gemdenetim/docs/grafikler.svg)

---

## Repo Haritası ve Dallar

Yarışma değerlendirme betikleri (`olcum/calistir.py` ve `olcum/kontrol.py`) takım dosyalarının `takimlar/<takim-adi>/` altında olmasını beklediği için klasör yapısı şablona uygun korunmuştur:

| Yol | İçerik |
|---|---|
| **[`takimlar/gemdenetim/`](takimlar/gemdenetim/)** | **Ana proje klasörü** — tam README, mimari raporlar, modeller, test seti |
| [`takimlar/gemdenetim/src/native/`](takimlar/gemdenetim/src/native/) | `v5` / `v6` saf-C99 + ARM NEON motorları, `libvx_tidl_rt.so` sarmalayıcı, NV12→JPEG, HTTP/MJPEG SCADA |
| [`takimlar/gemdenetim/src/rust/gemdenetim_rt/`](takimlar/gemdenetim/src/rust/gemdenetim_rt/) | Sıfır-crate çevrimdışı Rust çıkarım motoru |
| [`takimlar/gemdenetim/src/`](takimlar/gemdenetim/src/) | `v3`–`v5` Python çıkarım, demo web konsolu, donanım sensör kapıları (ICM-20948, HDC2010, GPIO) |
| [`takimlar/gemdenetim/training/`](takimlar/gemdenetim/training/) | Eğitim, TIDL 11.0 derleyici uyarlamaları (`tidl_uyumlu.py`), ablasyon ve stres test betikleri |
| [`takimlar/gemdenetim/docs/`](takimlar/gemdenetim/docs/) | Gerçek silikon ölçüm JSON/CSV logları, `v4`/`v5`/`v6` mimari raporları, kusur ve dayanım analizleri |
| [`olcum/`](olcum/) · [`sablon/`](sablon/) | T3 Gemstone Challenge resmî doğrulama ve şablon araçları |

### Dallar

| Dal | Açıklama |
|---|---|
| **`v6`** *(varsayılan)* | En güncel sürüm: `v5` gerçek `o1-03` silikon motorları + `118 KB` tek-ikili saf-C99/NEON canlı video & SCADA motoru |
| [`v5`](https://github.com/can-ozyasar/challenge-01/tree/v5) | Gerçek `o1-03` silikonu üzerinde doğrulanmış 0-Python C/Rust motorları (`35,67 FPS`, `10,73 MB RSS`) |
| [`main`](https://github.com/can-ozyasar/challenge-01/tree/main) | T3 Gemstone Challenge · Edge AI **resmî `v3` jüri teslimi** (`1,0000` AUROC, `13,1 FPS`, Finalist) |

---

## Hızlı Başlangıç

```bash
cd takimlar/gemdenetim

# v6 / v5 saf-C + ARM NEON tek-ikili derleme (<1 sn, dış kütüphane yok)
bash src/native/derle.sh

# v6 canlı video + 10-shot Göster-Öğret + gömülü HTTP/MJPEG SCADA sunucusu
./src/native/gemdenetim_v6_canli \
  --mod goster-ogret --kaynak video.mp4 --model-dizini model/v5 \
  --egit-kare 10 --banka 1024 --web-port 8765 --cikti-video cikti.mp4

# v5 gerçek T3-GEM-O1 çift-C7x ölçümü (0 Python, 0 ONNX Runtime)
./src/native/gemdenetim_c_rt kart-olcum model/v5 --cift --uint8 --artifacts v5_odd_u8 --tekrar 200

# Yarışma şablonu uyumluluk kontrolü (repo kökünden)
cd ../.. && python3 olcum/kontrol.py --takim gemdenetim
```

---

## Takım ve Lisans

- **Takım:** SAÜ Synapse — Proje: **GemDenetim**
- **Takım Kaptanı:** [@can-ozyasar](https://github.com/can-ozyasar)
- **Üyeler:** [@can-ozyasar](https://github.com/can-ozyasar), [@ahmettarikturkmen](https://github.com/ahmettarikturkmen)
- **Lisans:** MIT ([`takimlar/gemdenetim/LICENSE`](takimlar/gemdenetim/LICENSE)). Test ve demo görüntülerindeki MVTec AD *carpet* örnekleri ticari olmayan [CC BY-NC-SA 4.0](https://www.mvtec.com/company/research/datasets/mvtec-ad) lisansına tabidir.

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
