"""GemDenetim v5 — Dağılım Dışı (OOD) Sahne Güvenilirlik Kapısı + Çevrimiçi Güvenli Adaptasyon.

Topluluk mimarilerinden esinlenen (game-of-stones, heaven, wolves) iki endüstriyel güvenilirlik katmanı:
  1) `SahneOodKapisi`: Yalnızca sağlam eğitim/kalibrasyon karelerinden 11 boyutlu sahne imzası
     (küresel CIE-Lab ort/std, doku gradyan enerjisi, kromatik kontrast ve dinamik aralık) öğrenir.
     Çalışma anında lens kapanması, kamera kayması, aşırı odak kaybı veya yanlış malzeme girişini
     `SAHNE_OOD` ("YENIDEN_KALIBRE_GEREKLI") olarak yakalar; yavaş aydınlatma kaymasını ise
     `ISIK_KAYMASI` olarak ayırır.
  2) `CevrimiciAdaptasyon`: Yalnızca yüksek güvenli sağlam karelerde (OOD-güvenli, titreşimsiz ve
     `skor < guven_marji * esik`) CIE-Lab kovaryans matrisini ve skor tabanını sınırlı EMA ile
     günceller; fabrika temel kalibrasyonuna sabit çapalama (`maks_kayma <= 0.35`) ve anında geri
     alma (`sifirla`) garantisiyle modelin kusurlu ürünlere kaymasını engeller.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from hizli_cekirdek import renk_ozellik_56_hizli

_SRGB_TO_XYZ_D65_T = np.array([
    [0.4124564 / 0.95047, 0.2126729, 0.0193339 / 1.08883],
    [0.3575761 / 0.95047, 0.7151522, 0.1191920 / 1.08883],
    [0.1804375 / 0.95047, 0.0721750, 0.9503041 / 1.08883],
], dtype=np.float32)


def sahne_imzasi(rgb256: np.ndarray) -> np.ndarray:
    """256×256 RGB kareden 11 boyutlu hızlı sahne/aydınlatma/doku imzası çıkarır (<0,3 ms).

    Bileşenler:
      [0..2]  : 64×64 küresel CIE-Lab ortalaması (L, a, b)       — aydınlatma ve renk sıcaklığı
      [3..5]  : 64×64 küresel CIE-Lab standart sapması (L, a, b) — sahne kontrastı / malzeme
      [6..7]  : 64×64 parlaklık gradyan enerjisi (ort, std)      — odak ve yüzey dokusu
      [8..9]  : kromatik kanal fark ortalamaları (R-G, G-B)      — beyaz dengesi / yüzey tonu
      [10]    : dinamik aralık (P95 - P05 parlaklık)             — lens kapanması / aşırı pozlama
    """
    a = rgb256.astype(np.float32)
    b64 = a.reshape(64, 4, 64, 4, 3).mean(axis=(1, 3))  # (64, 64, 3), [0..255]
    srgb = b64 * np.float32(1.0 / 255.0)
    lin = np.where(srgb <= 0.04045, srgb / 12.92, np.power(np.maximum((srgb + 0.055) / 1.055, 0.0), 2.4))
    xyz = lin @ _SRGB_TO_XYZ_D65_T
    eps = np.float32(216.0 / 24389.0)
    kap = np.float32(24389.0 / 27.0)
    f = np.where(xyz > eps, np.cbrt(np.maximum(xyz, 0.0)), (kap * xyz + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    A = 500.0 * (f[..., 0] - f[..., 1])
    B = 200.0 * (f[..., 1] - f[..., 2])

    gx = np.abs(L[:, 1:] - L[:, :-1])
    gy = np.abs(L[1:, :] - L[:-1, :])
    grad = 0.5 * (gx[:-1, :] + gy[:, :-1])
    # Weber kontrast normalizasyonu: küresel parlaklık değişiminde doku imzasını kararlı tutar
    l_ort = float(L.mean())
    l_olcek = max(l_ort, 10.0)
    grad_rel = grad / l_olcek

    rg = float(np.mean(b64[..., 0] - b64[..., 1]))
    gb = float(np.mean(b64[..., 1] - b64[..., 2]))
    dyn = float(np.percentile(L, 95) - np.percentile(L, 5))

    return np.array([
        l_ort, float(A.mean()), float(B.mean()),
        float(L.std()) / l_olcek, float(A.std()), float(B.std()),
        float(grad_rel.mean()), float(grad_rel.std()),
        rg, gb, dyn,
    ], dtype=np.float32)


class SahneOodKapisi:
    """Yalnızca sağlam örneklerle eğitilen 11B sahne dağılım-dışı (OOD) güvenilirlik kapısı."""

    def __init__(self, veri: dict | None = None):
        self.hazir = False
        self.ort = np.zeros(11, dtype=np.float32)
        self.std = np.ones(11, dtype=np.float32)
        self.inv_cov = np.eye(11, dtype=np.float32)
        self.doku_ort = np.zeros(5, dtype=np.float32)   # [std_L, std_a, std_b, grad_m, grad_s]
        self.doku_std = np.ones(5, dtype=np.float32)
        self.esik_uyari = 4.5
        self.esik_ood = 7.5
        self.doku_esik_ood = 5.0
        self.ornek_sayisi = 0
        if veri is not None:
            self._yukle_dict(veri)

    def fit(self, saglam_rgb256: list[np.ndarray], duzenleme: float = 0.15) -> dict:
        """Yalnızca sağlam eğitim/kalibrasyon karelerinden referans dağılımı kurar (sıfır test sızıntısı)."""
        if len(saglam_rgb256) < 4:
            raise ValueError("OOD kapısı kalibrasyonu için en az 4 sağlam kare gerekir")
        oz = np.stack([sahne_imzasi(img) for img in saglam_rgb256], axis=0)  # (N, 11)
        self.ort = oz.mean(axis=0).astype(np.float32)
        # Sensör kuantizasyonu için alt taban (sıfır varyans patlamasını önler)
        taban_std = np.array([1.5, 0.8, 0.8, 0.03, 0.5, 0.5, 0.02, 0.02, 1.5, 1.5, 2.0], dtype=np.float32)
        self.std = np.maximum(oz.std(axis=0).astype(np.float32), taban_std)

        z = (oz - self.ort) / self.std
        cov = np.cov(z, rowvar=False).astype(np.float64)
        # Ledoit-Wolf benzeri çapraz çekme (küçük kalibrasyon setlerinde kararlı ters matris)
        cov_reg = (1.0 - duzenleme) * cov + duzenleme * np.eye(11, dtype=np.float64)
        self.inv_cov = np.linalg.inv(cov_reg).astype(np.float32)

        d_saglam = np.sqrt(np.maximum(np.sum((z @ self.inv_cov) * z, axis=1), 0.0))
        q99 = float(np.quantile(d_saglam, 0.99))
        self.esik_uyari = max(3.5, q99 * 1.45)
        self.esik_ood = max(5.5, q99 * 2.25)

        doku = oz[:, 3:8]
        self.doku_ort = doku.mean(axis=0).astype(np.float32)
        self.doku_std = np.maximum(doku.std(axis=0).astype(np.float32), taban_std[3:8])
        d_doku = np.linalg.norm((doku - self.doku_ort) / self.doku_std, axis=1)
        self.doku_esik_ood = max(4.2, float(np.quantile(d_doku, 0.99)) * 2.0)

        self.ornek_sayisi = len(saglam_rgb256)
        self.hazir = True
        return self.ozet_dict()

    def degerlendir(self, rgb256: np.ndarray) -> dict:
        """Kareyi OOD açısından inceler: NORMAL / ISIK_KAYMASI / SAHNE_OOD."""
        if not self.hazir:
            return {"durum": "NORMAL", "mesafe": 0.0, "doku_mesafe": 0.0, "kosinus": 1.0,
                    "guvenli": True, "neden": "kalibre_degil"}
        imza = sahne_imzasi(rgb256)
        z = (imza - self.ort) / self.std
        mesafe = float(np.sqrt(max(float(z @ self.inv_cov @ z), 0.0)))
        doku_mesafe = float(np.linalg.norm((imza[3:8] - self.doku_ort) / self.doku_std))

        # Kosinüs benzerliği (sahne vektör doğrultusu)
        payda = float(np.linalg.norm(imza) * np.linalg.norm(self.ort)) + 1e-8
        kosinus = float(np.dot(imza, self.ort) / payda)

        # Sert sahne arızaları: kamera kapanması / aşırı karanlık / aşırı doygunluk / doku kaybı
        if imza[0] < 3.0 or imza[10] < 1.0:
            return {"durum": "SAHNE_OOD", "mesafe": round(mesafe, 3), "doku_mesafe": round(doku_mesafe, 3),
                    "kosinus": round(kosinus, 4), "guvenli": False, "neden": "kamera_kapali_veya_duz_kare"}
        if imza[0] > 97.5:
            return {"durum": "SAHNE_OOD", "mesafe": round(mesafe, 3), "doku_mesafe": round(doku_mesafe, 3),
                    "kosinus": round(kosinus, 4), "guvenli": False, "neden": "asiri_pozlama"}
        if doku_mesafe > self.doku_esik_ood or kosinus < 0.85:
            return {"durum": "SAHNE_OOD", "mesafe": round(mesafe, 3), "doku_mesafe": round(doku_mesafe, 3),
                    "kosinus": round(kosinus, 4), "guvenli": False, "neden": "yuzey_veya_odak_uyusmazligi"}
        if mesafe > self.esik_ood:
            # Yalnızca L parlaklığı kaydıysa, doku normalse şiddetli ışık kayması; yine uyar
            if abs(float(z[0])) > 3.5 and doku_mesafe < self.doku_esik_ood * 0.7:
                return {"durum": "ISIK_KAYMASI", "mesafe": round(mesafe, 3), "doku_mesafe": round(doku_mesafe, 3),
                        "kosinus": round(kosinus, 4), "guvenli": True, "neden": "kuvvetli_aydinlatma_kaymasi"}
            return {"durum": "SAHNE_OOD", "mesafe": round(mesafe, 3), "doku_mesafe": round(doku_mesafe, 3),
                    "kosinus": round(kosinus, 4), "guvenli": False, "neden": "dagilim_disi_sahne"}
        if mesafe > self.esik_uyari:
            return {"durum": "ISIK_KAYMASI", "mesafe": round(mesafe, 3), "doku_mesafe": round(doku_mesafe, 3),
                    "kosinus": round(kosinus, 4), "guvenli": True, "neden": "hafif_aydinlatma_kaymasi"}
        return {"durum": "NORMAL", "mesafe": round(mesafe, 3), "doku_mesafe": round(doku_mesafe, 3),
                "kosinus": round(kosinus, 4), "guvenli": True, "neden": "normal"}

    def ozet_dict(self) -> dict:
        return {
            "hazir": self.hazir,
            "ornek_sayisi": self.ornek_sayisi,
            "ort": self.ort.tolist(),
            "std": self.std.tolist(),
            "inv_cov": self.inv_cov.tolist(),
            "doku_ort": self.doku_ort.tolist(),
            "doku_std": self.doku_std.tolist(),
            "esik_uyari": round(self.esik_uyari, 4),
            "esik_ood": round(self.esik_ood, 4),
            "doku_esik_ood": round(self.doku_esik_ood, 4),
        }

    def _yukle_dict(self, d: dict) -> None:
        self.hazir = bool(d.get("hazir", True))
        self.ornek_sayisi = int(d.get("ornek_sayisi", 0))
        self.ort = np.asarray(d["ort"], dtype=np.float32)
        self.std = np.asarray(d["std"], dtype=np.float32)
        self.inv_cov = np.asarray(d["inv_cov"], dtype=np.float32)
        self.doku_ort = np.asarray(d["doku_ort"], dtype=np.float32)
        self.doku_std = np.asarray(d["doku_std"], dtype=np.float32)
        self.esik_uyari = float(d["esik_uyari"])
        self.esik_ood = float(d["esik_ood"])
        self.doku_esik_ood = float(d["doku_esik_ood"])

    def kaydet(self, yol: str | Path) -> None:
        Path(yol).write_text(json.dumps(self.ozet_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def yukle(cls, yol: str | Path) -> SahneOodKapisi:
        return cls(json.loads(Path(yol).read_text(encoding="utf-8")))


class CevrimiciAdaptasyon:
    """Korumalı ve sınırlı çevrimiçi CIE-Lab kovaryans + skor tabanı adaptasyonu (wolves esinli).

    Güvenlik garantileri:
      - Yalnızca OOD-güvenli, titreşimsiz ve yüksek güvenli sağlam karelerde (`skor < guven_marji * esik`)
        güncelleme yapılır; kusurlu kareler modeli asla zehirleyemez.
      - Çevrimiçi kovaryans, fabrika temel kovaryansından en fazla `maks_kayma` (varsayılan %35)
        kadar uzaklaşabilir; üst üste OOD gelirse fabrika tabanına geri dönülebilir.
    """

    def __init__(
        self,
        baz_inv_cov: np.ndarray,
        baz_q_bas: float,
        baz_q_son: float,
        esik: float,
        ksize_64: int = 7,
        ema_alfa: float = 0.03,
        guven_marji: float = 0.65,
        maks_kayma: float = 0.35,
    ):
        self.baz_inv_cov = np.asarray(baz_inv_cov, dtype=np.float32).reshape(3, 3).copy()
        self.baz_cov = np.linalg.inv(self.baz_inv_cov.astype(np.float64))
        self.baz_q_bas = float(baz_q_bas)
        self.baz_q_son = float(baz_q_son)
        self.esik = float(esik)
        self.ksize_64 = int(ksize_64)
        self.ema_alfa = float(np.clip(ema_alfa, 0.005, 0.2))
        self.guven_marji = float(np.clip(guven_marji, 0.2, 0.9))
        self.maks_kayma = float(np.clip(maks_kayma, 0.05, 0.5))

        self.sifirla()

    def sifirla(self) -> None:
        self._cov_ema = self.baz_cov.copy()
        self.aktif_inv_cov = self.baz_inv_cov.copy()
        self.aktif_q_bas = self.baz_q_bas
        self.aktif_q_son = self.baz_q_son
        self.guncelleme_sayisi = 0
        self.red_sayisi = 0
        self._ardisik_ood = 0

    def guncelle(
        self,
        rgb256: np.ndarray,
        skor: float,
        ood_sonuc: dict | None = None,
        titresim_var: bool = False,
    ) -> dict:
        """Kare güvenlik kapısından geçerse CIE-Lab kovaryansını ve kantil tabanını yavaşça günceller."""
        if titresim_var:
            self.red_sayisi += 1
            return {"guncellendi": False, "neden": "titresim"}
        if ood_sonuc is not None and not ood_sonuc.get("guvenli", True):
            self.red_sayisi += 1
            self._ardisik_ood += 1
            if self._ardisik_ood >= 5:
                self.sifirla()
                return {"guncellendi": False, "neden": "ardisik_ood_geri_alindi"}
            return {"guncellendi": False, "neden": "sahne_ood"}

        self._ardisik_ood = 0
        if skor >= self.guven_marji * self.esik:
            self.red_sayisi += 1
            return {"guncellendi": False, "neden": "yuksek_skor_koruma"}

        oz = renk_ozellik_56_hizli(rgb256, self.ksize_64).reshape(-1, 3).astype(np.float64)
        kare_cov = (oz.T @ oz) / max(len(oz), 1) + 1e-3 * np.eye(3)
        self._cov_ema = (1.0 - self.ema_alfa) * self._cov_ema + self.ema_alfa * kare_cov

        # Fabrika temel kovaryansına çapalı harman (maks_kayma sınırı)
        etkin_w = min(self.maks_kayma, self.maks_kayma * (1.0 - (1.0 - self.ema_alfa) ** (self.guncelleme_sayisi + 1)))
        harman_cov = (1.0 - etkin_w) * self.baz_cov + etkin_w * self._cov_ema + 1e-4 * np.eye(3)
        self.aktif_inv_cov = np.linalg.inv(harman_cov).astype(np.float32)

        # Kantil tabanını da sınırlı aralıkta (±%25) kaydır
        m2 = np.sum((oz @ self.aktif_inv_cov.astype(np.float64)) * oz, axis=1)
        q90 = float(np.quantile(m2, 0.90))
        q995 = float(np.quantile(m2, 0.995))
        yeni_bas = (1.0 - self.ema_alfa) * self.aktif_q_bas + self.ema_alfa * q90
        yeni_son = (1.0 - self.ema_alfa) * self.aktif_q_son + self.ema_alfa * max(q995, yeni_bas + 1e-3)
        self.aktif_q_bas = float(np.clip(yeni_bas, self.baz_q_bas * 0.75, self.baz_q_bas * 1.25))
        self.aktif_q_son = float(np.clip(yeni_son, max(self.aktif_q_bas + 1e-3, self.baz_q_son * 0.75),
                                         self.baz_q_son * 1.25))
        self.guncelleme_sayisi += 1
        return {
            "guncellendi": True,
            "guncelleme_sayisi": self.guncelleme_sayisi,
            "etkin_kayma": round(etkin_w, 4),
            "q_bas": round(self.aktif_q_bas, 4),
            "q_son": round(self.aktif_q_son, 4),
        }
