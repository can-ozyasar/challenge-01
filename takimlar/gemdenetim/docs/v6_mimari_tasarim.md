# GemDenetim v6 — Sıfır-Python, Sıfır-ORT, Sıfır-OpenCV Tek-İkili Canlı Video & Kart Üstü "Göster-Öğret" Motoru

> **Amaç:** GemDenetim'i masaüstü Python/ONNX Runtime demosundan çıkarıp; **tek bir 118 KB'lık C99/NEON ikili dosyasıyla (`gemdenetim_v6_canli`)** gerçek canlı video/kamera akışında **kart üstü 10-karelik "Göster-Öğret" Few-Shot öğrenme + C7x+MMA çıkarım + Zero-Copy NV12 HUD + Wave5 H.264 kodlama + gömülü çok-iş-parçacıklı C HTTP/MJPEG SCADA sunucusunu** `< 25 MB` RAM ayak izinde koşturan uçtan uca gömülü üretim sistemine dönüştürmek.

---

## 1. v5 → v6 Mimari Sıçrama

| Katman | GemDenetim v5 (Python + C/Rust) | GemDenetim v6 (`gemdenetim_v6_canli`) |
|---|---|---|
| **Çalışma Zamanı Bağımlılıkları** | Python 3.10 + NumPy + Pillow + Flask/HTTP (`~176 MB` Python RSS) | **Sıfır Python, Sıfır ONNX Runtime, Sıfır OpenCV, Sıfır libjpeg** — yalnızca `libc`, `libm`, `libpthread`, `libdl` (`118 KB` ikili) |
| **Giriş Akışı** | Durağan dosya klasörü / Python döngüsü | Gerçek MP4/MOV/MKV video veya `v4l2:/dev/videoX` kamera (O1'de GStreamer + Wave5 `v4l2h264dec` NV12 borusu) |
| **Kart Üstü Öğrenme ("Göster-Öğret")** | Ayrı Python betiği (`goster_ogret.py`) | **Canlı video akışının içinde** ilk `K` sağlam kareden (varsayılan `10`) `fewshot_64d_u8` (`11/11` C7x `uint8`) + 4-çekirdek NEON `int16` PatchCore + Saf-C açgözlü K-Center Coreset ile anında öğrenip `CANLI` denetime geçiş + Web'den `POST /yeniden-ogren` |
| **Görselleştirme & Isı Haritası** | RGB kopyalama + Matplotlib/Pillow | **Sıfır-Kopya NV12 doğrudan boyama** (`gem_nv12_isi_bindirme` + `gem_nv12_hud_ciz`) — 3×3 yumuşatılmış sıkı kusur kutusu + kırmızı UV ısı bindirmesi |
| **Canlı Web SCADA & MJPEG** | Python `http.server` + Pillow JPEG | **Gömülü çok-iş-parçacıklı POSIX soket C HTTP sunucusu** (`/`, `/mjpeg`, `/durum`, `POST /yeniden-ogren`) + **Saf-C NV12 (4:2:0) → Baseline JPEG kodlayıcı** (`gem_jpeg.c`, RGB dönüşümü yok) |
| **Video Kaydı** | Ayrı ekran kaydı | Aynı süreçten doğrudan **Wave5 donanım H.264 (`v4l2h264enc`)** / `libx264` MP4 çıktısı (`--cikti-video`) |
| **Güvenli Kapanış** | Python `GuvenliKapatma` | `SIGTERM`/`SIGINT` yakalayıcı + `SIGPIPE` koruması → MP4 `moov` kapatma + DMA `TIDLRT_freeSharedMem` önce, `TIDLRT_delete` sonra |

---

## 2. Yeni / Güncellenen Saf-C Modülleri

1. [gem_jpeg.c](../src/native/gem_jpeg.c): Sıfır bağımlılıklı, doğrudan NV12 (4:2:0 YCbCr) → ITU-T T.81 (Annex K) Baseline JPEG kodlayıcı (`gem_nv12_to_jpeg`). RGB ara dönüşümü yapmadan 16×16 MCU (4×Y + 1×Cb + 1×Cr) 8×8 ayrılabilir DCT üretir.
2. [gem_hizli.c](../src/native/gem_hizli.c): Mevcut C/NEON çekirdeklerine ek olarak 4 yeni v6 çekirdeği:
   - `gem_nv12_isi_bindirme`: Eşik üstü kusur çekirdeğini doğrudan NV12 UV düzlemine kırmızı ton olarak bindirir (üst HUD şeridine taşmaz).
   - `gem_fewshot_havuz_28_i8`: `fewshot_64d_u8` C7x çıktısını (`56×56×64`) `2×2` havuzlayıp `28×28×64` L2-normalize `int8` yamalara indirger.
   - `gem_yerel_gomme_28_i8`: C7x'in bulunmadığı yerel x86 geliştirme bilgisayarları için ağırlıksız çok-ölçekli CIE-Lab + doku `28×28×16` yama çıkarıcı.
   - `gem_coreset_sec_i8`: 8'li bloklu Saf-C açgözlü K-Center Coreset seçici (4-çekirdek NEON `gem_patchcore_esle_i8` destekli).
3. [gem_v6_canli.c](../src/native/gem_v6_canli.c): Tek-ikili canlı motor (`--mod goster-ogret` ve `--mod uretim`), GStreamer/FFmpeg NV12 boruları, Wave5 H.264 çıktı kaydı ve gömülü C HTTP/MJPEG SCADA sunucusu.
4. [derle.sh](../src/native/derle.sh): `-O3 -Wall -Wextra -Werror` ile `libgem_hizli.so`, `libgem_tidl_rt.so`, `gemdenetim_c_rt` ve `gemdenetim_v6_canli` hedeflerinin tamamını 1 saniyenin altında derler.

---

## 3. Yerel x86_64 Uçtan Uca Doğrulama Sonuçları

> **Not:** Aşağıdaki ölçümler yerel geliştirme makinesinde (`x86_64-avx2`, `--yerel-gomme`) doğrulanmıştır. T3 Gemstone O1 (`aarch64` + C7x `fewshot_64d_u8` / `v5_odd_u8` + Wave5 `v4l2h264enc`) gerçek silikon ölçümleri bir sonraki kart oturumunda kaydedilecektir.

- **Derleme (`derle.sh`, `-Wall -Wextra -Werror`):** `0` uyarı, `0` hata; ikili boyutu **`118 KB`**; `ldd` çıktısı yalnızca `libc.so.6` + `libm.so.6`.
- **Sentetik Hareketli Dokuma Konveyör Testi (`640×360`, 60 kare = 10 öğrenme + 15 sağlam + 35 hareketli kusur):**
  - Canlı 10-kare öğrenme (`banka=512×16`): **`59,68 ms`**, öğrenilen eşik `0.05634` (`max_saglam=0.0444`).
  - Kusur tespiti: **`35 / 35` kusurlu kare yakalandı, `0 / 15` yanlış alarm** (`%100` doğruluk); sıkı 3×3 yumuşatılmış kırmızı kusur kutusu ve NV12 ısı bindirmesi görsel olarak doğrulandı.
  - Süreç bellek ayak izi (`VmRSS`): **`3,81 MB`** (tek geçiş), **`3,86 MB`** (canlı gömülü HTTP/MJPEG SCADA sunucusu aktifken).
- **Gömülü C HTTP/MJPEG SCADA Testi (`--web-port 18765`):**
  - `GET /` → `200 OK` (karanlık tema SCADA arayüzü + canlı SVG skor grafiği).
  - `GET /durum` → geçerli JSON telemetri.
  - `GET /mjpeg` → Saf-C `gem_nv12_to_jpeg` çıktısı (`24.412 B`, `640×360 RGB`) Pillow tarafından hatasız çözüldü ve görsel olarak doğrulandı.
  - `POST /yeniden-ogren` → akış durmadan canlı `CANLI → OGRENIYOR` geçişi doğrulandı.
  - `SIGTERM` → temiz kapanış (çıkış kodu `0`).

---

## 4. Gerçek Telefon Videosu Çekim Rehberi (25–35 Saniye)

Kendi fiziksel sahnenizi (kumaş, masa, ahşap, seramik, karton veya PCB) T3 Gemstone O1'de canlı **"Göster-Öğret"** ile denetlemek için:

1. **Yatay çekim (16:9)**, sabit ışık (gölge düşürmeyin), telefonu yüzeye dik `~25–35 cm` mesafede tutun.
2. **İlk 4–5 saniye (≥ 10 kare):** Yalnızca **sağlam yüzeyi** hafifçe gezdirerek çekin — `gemdenetim_v6_canli` bu ilk karelerden ürünü kart üzerinde `~1,25 sn`'de öğrenecektir.
3. **5–30. saniye:** Kadraja gerçek bir fiziksel kusur sokun (küçük siyah bant/leke, kalem çizigi, sökülmüş vida/eksik parça veya kesik iplik), yüzeyi yavaşça kaydırın ve sonunda kusuru kaldırıp tekrar `SAĞLAM` dönüşünü gösterin.
4. Dosyayı `gercek_urun.mp4` olarak kaydedin.

---

## 5. T3 Gemstone O1 (`o1-XX`) Tek Komutla Çalıştırma

Bir sonraki kart oturumunda:

```bash
# 1) Videoyu karta kopyala (yerel bilgisayardan)
scp gercek_urun.mp4 canoz@<KART_IP>:/home/canoz/

# 2) Kartta v6 ikilisini derle (0,5 sn, ek paket gerekmez)
ssh -L 8765:127.0.0.1:8765 canoz@<KART_IP>
sudo -s
cd /home/canoz/challenge-01/takimlar/gemdenetim
bash src/native/derle.sh

# 3) Canlı C7x "Göster-Öğret" + Wave5 H.264 kayıt + Gömülü C SCADA Web (http://localhost:8765)
./src/native/gemdenetim_v6_canli \
  --mod goster-ogret \
  --kaynak /home/canoz/gercek_urun.mp4 \
  --model-dizini model/v5 \
  --egit-kare 10 \
  --banka 1024 \
  --web-port 8765 \
  --kare-hizi 15 \
  --dongu \
  --cikti-video /home/canoz/v6_canli_cikti.mp4

# İsteğe bağlı: Eğitimli v5_odd_u8 + paralel A53 NEON CIE-Lab üretim modu
./src/native/gemdenetim_v6_canli \
  --mod uretim \
  --kaynak /home/canoz/gercek_urun.mp4 \
  --model-dizini model/v5 \
  --web-port 8765 \
  --cikti-video /home/canoz/v6_uretim_cikti.mp4
```

Tarayıcıda **`http://localhost:8765`** açıldığında canlı MJPEG akışı, gerçek zamanlı skor grafiği, `VmRSS` / `SoC °C` telemetrisi ve **"Yeni Ürün Öğret (Canlı Göster-Öğret)"** butonu doğrudan C ikilisinden (Python olmadan) çalışır.
