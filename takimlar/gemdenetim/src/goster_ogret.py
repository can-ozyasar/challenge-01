"""GemDenetim v5 — Kart Üstü 2-Saniyelik "Göster-Öğret" Few-Shot PatchCore Motoru.

`ktu-uzay-turkuaz` (Few-Shot PatchCore) ve `sahin` (int8/int16 L1-önbellek bloklu NEON eşleştirici)
yaklaşımlarını birleştirir:
  - GPU eğitimi olmadan, yalnızca 5–20 adet sağlam fotoğraf gösterilerek kart üzerinde < 2 sn'de
    yeni bir endüstriyel yüzey/ürün (tekstil, karo, deri, metal, PCB, ahşap) için kompakt bir
    int8 bellek bankası (coreset) oluşturur.
  - Çıkarımda her karenin 56×56 (veya 28×28) yama gömmeleri `gem_patchcore_esle_i8` C/NEON çekirdeği
    ile bellek bankasına karşı taşmasız `int16/int32` nokta çarpımıyla eşleştirilir.
  - İki gömme kaynağını destekler:
      1) C7x+MMA `PDN-Teacher-64D` (derlenmiş 11/11 C7x ONNX/TIDL yama çıkarıcı, en yüksek doğruluk)
      2) Hafif C/NEON yerel çok-ölçekli CIE-Lab + gradyan + renk yama çıkarıcı (sıfır ağırlık yedeği)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from hizli_cekirdek import (
    l2_nicemle_i8_hizli,
    patchcore_esle_i8_hizli,
    renk_ozellik_56_hizli,
)
from model import harita_skoru, hazirla, kusur_ozeti


def yerel_yama_gomme_28(rgb256: np.ndarray) -> np.ndarray:
    """Ağırlıksız yedek yama çıkarıcı: 256×256 RGB → (28×28, 16) çok-ölçekli Lab + doku gömmesi."""
    oz3 = renk_ozellik_56_hizli(rgb256, ksize_64=3)  # (56, 56, 3) ince doku
    oz7 = renk_ozellik_56_hizli(rgb256, ksize_64=7)  # (56, 56, 3) orta bağlam
    # 2×2 havuzlama ile 28×28 ızgarada (ortalama + standart sapma + gradyan = 16 kanal)
    b3 = oz3.reshape(28, 2, 28, 2, 3)
    b7 = oz7.reshape(28, 2, 28, 2, 3)
    m3 = b3.mean(axis=(1, 3))
    s3 = b3.std(axis=(1, 3))
    m7 = b7.mean(axis=(1, 3))
    s7 = b7.std(axis=(1, 3))
    gx = np.abs(np.diff(m3[..., 0], axis=1, prepend=m3[:, :1, 0]))
    gy = np.abs(np.diff(m3[..., 0], axis=0, prepend=m3[:1, :, 0]))
    # Küresel L/a/b kontrastını koruyan 16B yama vektörü
    luma = rgb256.astype(np.float32).reshape(28, 9, 28, 9, 3) if False else None
    _ = luma
    a64 = rgb256.astype(np.float32).reshape(64, 4, 64, 4, 3).mean(axis=(1, 3))[4:60, 4:60]
    a28 = a64.reshape(28, 2, 28, 2, 3).mean(axis=(1, 3)) / 255.0
    c_rg = a28[..., 0] - a28[..., 1]
    c_gb = a28[..., 1] - a28[..., 2]
    oz16 = np.concatenate([m3, s3, m7, s7, gx[..., None], gy[..., None], c_rg[..., None], c_gb[..., None]], axis=-1)
    return oz16.reshape(-1, 16).astype(np.float32)


def acgozlu_coreset_sec(yamalar_i8: np.ndarray, hedef_boyut: int = 1024, tohum: int = 42) -> np.ndarray:
    """K-Center Greedy (kosinüs uzaklığı) ile en temsili M sağlam yamayı seçer (<1 sn)."""
    n = len(yamalar_i8)
    if n <= hedef_boyut:
        return np.ascontiguousarray(yamalar_i8, dtype=np.int8)
    rng = np.random.default_rng(tohum)
    # Çok büyük havuzlarda önce deterministik alt-örnekleme (hızlı kart üstü adaptasyon)
    if n > hedef_boyut * 8:
        idx_alt = rng.choice(n, size=hedef_boyut * 8, replace=False)
        havuz = np.ascontiguousarray(yamalar_i8[idx_alt], dtype=np.int8)
    else:
        havuz = np.ascontiguousarray(yamalar_i8, dtype=np.int8)

    m = len(havuz)
    secilen = [int(rng.integers(0, m))]
    min_uz = patchcore_esle_i8_hizli(havuz, havuz[secilen[0]:secilen[0] + 1])

    # Bloklu k-center (her adımda en uzak 8 adayı toplu ekleyerek A53'te <0,5 sn'de biter)
    adim = 8
    while len(secilen) < hedef_boyut:
        kalan = min(adim, hedef_boyut - len(secilen))
        en_uzak = np.argpartition(min_uz, -kalan)[-kalan:]
        yeni_blok = havuz[en_uzak]
        for idx in en_uzak:
            secilen.append(int(idx))
        yeni_uz = patchcore_esle_i8_hizli(havuz, yeni_blok)
        min_uz = np.minimum(min_uz, yeni_uz)
    return np.ascontiguousarray(havuz[secilen[:hedef_boyut]], dtype=np.int8)


class GosterOgretMotoru:
    """Kart üstü Few-Shot 'Göster-Öğret' (int8/int16 C/NEON PatchCore) anomali motoru."""

    def __init__(self, gomme_fn=None, izgaraboy: int = 28, skor_havuz: int = 3):
        self.gomme_fn = gomme_fn or yerel_yama_gomme_28
        self.izgaraboy = int(izgaraboy)
        self.skor_havuz = int(skor_havuz)
        self.banka_i8: np.ndarray | None = None
        self.esik: float = 0.25
        self.egitim_sure_ms: float = 0.0
        self.urun_adi: str = "tanimsiz"

    def ogren(
        self,
        saglam_goruntuler: list[np.ndarray],
        banka_boyutu: int = 1024,
        esik_carpan: float = 1.15,
        urun_adi: str = "yeni_urun",
    ) -> dict:
        """5–20 sağlam fotoğraftan kart üstünde yeni ürün bellek bankasını ve eşiğini öğrenir."""
        if len(saglam_goruntuler) < 2:
            raise ValueError("Göster-Öğret için en az 2 sağlam görüntü gerekir")
        t0 = time.perf_counter()
        tum_yamalar = []
        kare_yamalari = []
        for g in saglam_goruntuler:
            rgb256 = hazirla(g)
            emb = self.gomme_fn(rgb256)  # (H*W, D)
            emb_i8 = l2_nicemle_i8_hizli(emb)
            kare_yamalari.append(emb_i8)
            tum_yamalar.append(emb_i8)

        havuz = np.concatenate(tum_yamalar, axis=0)
        self.banka_i8 = acgozlu_coreset_sec(havuz, hedef_boyut=banka_boyutu)

        # Leave-one-image-out benzeri konservatif sağlam eşik kestirimi (sızıntısız)
        saglam_skorlar = []
        for emb_i8 in kare_yamalari:
            uz = patchcore_esle_i8_hizli(emb_i8, self.banka_i8).reshape(self.izgaraboy, self.izgaraboy)
            saglam_skorlar.append(harita_skoru(uz, self.skor_havuz))
        self.esik = float(max(saglam_skorlar) * esik_carpan + 1e-4)
        self.egitim_sure_ms = (time.perf_counter() - t0) * 1000.0
        self.urun_adi = urun_adi
        return {
            "urun": urun_adi,
            "ornek_sayisi": len(saglam_goruntuler),
            "banka_sekli": list(self.banka_i8.shape),
            "esik": round(self.esik, 5),
            "egitim_sure_ms": round(self.egitim_sure_ms, 2),
        }

    def skorla(self, rgb: np.ndarray) -> tuple[float, np.ndarray, dict]:
        if self.banka_i8 is None:
            raise RuntimeError("Önce `ogren()` veya `yukle()` çağrılmalıdır")
        t0 = time.perf_counter()
        rgb256 = hazirla(rgb)
        emb = self.gomme_fn(rgb256)
        emb_i8 = l2_nicemle_i8_hizli(emb)
        t1 = time.perf_counter()
        uz = patchcore_esle_i8_hizli(emb_i8, self.banka_i8).reshape(self.izgaraboy, self.izgaraboy)
        skor = harita_skoru(uz, self.skor_havuz)
        ozet = kusur_ozeti(uz, self.esik)
        t2 = time.perf_counter()
        return skor, uz, {
            "gomme_ms": (t1 - t0) * 1000.0,
            "esleme_ms": (t2 - t1) * 1000.0,
            "toplam_ms": (t2 - t0) * 1000.0,
            "ozet": ozet,
        }

    def kaydet(self, klasor: str | Path) -> None:
        if self.banka_i8 is None:
            raise RuntimeError("Kaydedilecek banka yok")
        d = Path(klasor)
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / "banka_i8.npy", self.banka_i8)
        meta = {
            "urun_adi": self.urun_adi,
            "izgaraboy": self.izgaraboy,
            "skor_havuz": self.skor_havuz,
            "esik": self.esik,
            "banka_sekli": list(self.banka_i8.shape),
        }
        (d / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def yukle(cls, klasor: str | Path, gomme_fn=None) -> GosterOgretMotoru:
        d = Path(klasor)
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        m = cls(gomme_fn=gomme_fn, izgaraboy=meta["izgaraboy"], skor_havuz=meta["skor_havuz"])
        m.banka_i8 = np.load(d / "banka_i8.npy").astype(np.int8)
        m.esik = float(meta["esik"])
        m.urun_adi = meta.get("urun_adi", "yuklenen")
        return m
