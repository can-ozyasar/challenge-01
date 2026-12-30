"""GemDenetim v5 — Birleşik Uç (Edge) Çıkarım Motoru.

Topluluk analizinden seçilen en yüksek etkili mühendislik iyileştirmelerini tek bir geriye uyumlu
arayüzde birleştirir:
  1) Ön kontrol ve TIOVX güvenliği (`c7x_on_kontrol` + `GuvenliKapatma`)
  2) Doğrudan `libvx_tidl_rt.so` (ONNX Runtime'sız C7x_1 + C7x_2) + otomatik ORT/CPU yedekleme
  3) C99 / ARM NEON tek geçişli ön işleme, CIE-Lab Mahalanobis, NV12 kamera ve son işleme
  4) 11B Dağılım Dışı (OOD) Sahne Güvenilirlik Kapısı (`NORMAL` / `ISIK_KAYMASI` / `SAHNE_OOD`)
  5) Korumalı ve fabrika tabanına çapalı çevrimiçi aydınlatma adaptasyonu (`CevrimiciAdaptasyon`)
"""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from donanim_guvenlik import GuvenliKapatma, c7x_on_kontrol
from hizli_cekirdek import (
    ae_mse_56_hizli,
    birlestir_ve_skorla_hizli,
    hizli_aktif,
    hizli_mimari,
    nv12_kare_rgb256_hizli,
    renk_sapma_haritasi_hizli,
    rgb256_to_nchw_pad_hizli,
)
from model import MODEL_DIZINI, GemDenetim, hazirla
from ood_ve_adaptasyon import CevrimiciAdaptasyon, SahneOodKapisi
from tidl_dogrudan import DogrudanTidlOturumu, dogrudan_tidl_derli_mi


class GemDenetimV5:
    """GemDenetim v5 birleşik çıkarım motoru (Direct TIDL-RT + C/NEON + 3-Kol + OOD + Adaptasyon)."""

    def __init__(
        self,
        model_dizini: str | Path = MODEL_DIZINI,
        mod: str = "otomatik",  # "otomatik" | "dogrudan" | "tidl" | "cpu"
        artifacts: str | Path | None = None,
        ae_aktif: bool = True,
        renk_kolu: bool = True,
        ood_yolu: str | Path | None = None,
        adaptif: bool = False,
        guvenli_kapatma: GuvenliKapatma | None = None,
        ayrinti: bool = True,
    ):
        self.model_dizini = Path(model_dizini)
        ayarlar = json.loads((self.model_dizini / "normalizasyon.json").read_text(encoding="utf-8"))
        self.q_bas = float(ayarlar["q_bas"])
        self.q_son = float(ayarlar["q_son"])
        self.esik = float(ayarlar["esik"])
        self.skor_havuz = int(ayarlar.get("skor_havuz", 1))
        self.artifacts = Path(artifacts) if artifacts else self.model_dizini / ayarlar.get("artifacts", "artifacts/int8")

        self.renk_ayari = ayarlar.get("renk_kolu") if renk_kolu else None
        self._renk_inv_cov = (
            np.asarray(self.renk_ayari["inv_cov"], dtype=np.float32) if self.renk_ayari else None
        )
        self._renk_q_bas = float(self.renk_ayari["q_bas"]) if self.renk_ayari else 0.0
        self._renk_q_son = float(self.renk_ayari["q_son"]) if self.renk_ayari else 1.0
        self._renk_w = float(self.renk_ayari.get("w", 0.5)) if self.renk_ayari else 0.0
        self._renk_k = int(self.renk_ayari.get("ksize_64", 7)) if self.renk_ayari else 7

        self._kapatma = guvenli_kapatma
        self._havuz = ThreadPoolExecutor(max_workers=2)
        self._dogrudan_pdn: DogrudanTidlOturumu | None = None
        self._dogrudan_ae: DogrudanTidlOturumu | None = None
        self._ae_bilgi: dict | None = None
        self._yedek_model: GemDenetim | None = None
        self._giris_pad_ek = 4  # 256 → 260 (TIDL PDN-S)
        self._uint8_giris = False
        self.uyari = ""

        # Donanım ön kontrolü
        self.on_kontrol = c7x_on_kontrol(self.artifacts)
        self.arka_uc = "cpu"
        self.saglayici = "CPU"

        if mod in ("otomatik", "dogrudan") and self.on_kontrol["hazir"] and dogrudan_tidl_derli_mi():
            try:
                u8 = (self.artifacts / "giris_uint8").is_file() or "u8" in self.artifacts.name.lower()
                self._dogrudan_pdn = DogrudanTidlOturumu(
                    self.artifacts,
                    giris_sekil=(1, 3, 260, 260),
                    cikis_sekil=(1, 1, 56, 56),
                    uint8_giris=u8,
                    core_number=1,
                    subgraph_idx=0,
                )
                self._uint8_giris = u8
                self.arka_uc = "dogrudan_tidl"
                self.saglayici = f"Doğrudan TIDL-RT (C7x_1, {'u8' if u8 else 'f32'})"
                if ae_aktif:
                    self._ae_dogrudan_ac()
            except Exception as exc:
                self.uyari = f"Doğrudan TIDL-RT açılamadı ({exc}); ORT/CPU yedeğine geçiliyor."
                self._dogrudan_pdn = None

        if self._dogrudan_pdn is None:
            ort_mod = "cpu" if mod == "cpu" else "tidl"
            try:
                self._yedek_model = GemDenetim(
                    self.model_dizini, mod=ort_mod, artifacts=self.artifacts,
                    ayrinti=ayrinti, renk_kolu=False,
                )
                self.arka_uc = "ort_tidl" if self._yedek_model.tidl_kullaniliyor else "ort_cpu"
                self.saglayici = f"v5/{self._yedek_model.saglayici}"
            except Exception as exc:
                self.arka_uc = "yok"
                self.saglayici = "Yedek oturum yok (yalnızca C/NEON + OOD)"
                self.uyari = f"ONNX Runtime oturumu başlatılamadı: {exc}"

        if hizli_aktif():
            self.saglayici = f"{self.saglayici} + C/{hizli_mimari()}"

        # OOD Kapısı
        self.ood = SahneOodKapisi()
        ood_aday = Path(ood_yolu) if ood_yolu else (self.model_dizini / "ood_kapisi.json")
        if ood_aday.is_file():
            self.ood = SahneOodKapisi.yukle(ood_aday)

        # Çevrimiçi Adaptasyon
        self.adaptasyon: CevrimiciAdaptasyon | None = None
        if adaptif and self._renk_inv_cov is not None:
            self.adaptasyon = CevrimiciAdaptasyon(
                baz_inv_cov=self._renk_inv_cov,
                baz_q_bas=self._renk_q_bas,
                baz_q_son=self._renk_q_son,
                esik=self.esik,
                ksize_64=self._renk_k,
            )

        if self._kapatma is not None:
            self._kapatma.kaydet(self.kapat)

    def _ae_dogrudan_ac(self) -> None:
        ae_dizin = self.model_dizini / "ae"
        bilgi_yolu = ae_dizin / "ae_bilgi.json"
        ae_art = ae_dizin / "artifacts" / "ae_int8"
        if not bilgi_yolu.is_file() or not (ae_art / "subgraph_0_tidl_net.bin").is_file():
            return
        try:
            bilgi = json.loads(bilgi_yolu.read_text(encoding="utf-8"))
            self._dogrudan_ae = DogrudanTidlOturumu(
                ae_art,
                giris_sekil=(1, 3, 256, 256),
                cikis_sekil=(1, 3, 64, 64),
                uint8_giris=False,
                core_number=2,
                subgraph_idx=0,
            )
            self._ae_bilgi = bilgi
            self.saglayici += " || C7x_2 AE"
        except Exception:
            self._dogrudan_ae = None
            self._ae_bilgi = None

    def ood_kalibre_et(self, saglam_goruntuler: list[np.ndarray], kaydet_yol: str | Path | None = None) -> dict:
        """Yalnızca sağlam kalibrasyon karelerinden OOD sahne kapısını eğitir (sıfır test sızıntısı)."""
        rgb256_liste = [hazirla(g) for g in saglam_goruntuler]
        ozet = self.ood.fit(rgb256_liste)
        if kaydet_yol is not None:
            self.ood.kaydet(kaydet_yol)
        return ozet

    def karar(self, skor: float) -> bool:
        return skor > self.esik

    def _aktif_renk_param(self) -> tuple[np.ndarray | None, float, float]:
        if self.adaptasyon is not None:
            return self.adaptasyon.aktif_inv_cov, self.adaptasyon.aktif_q_bas, self.adaptasyon.aktif_q_son
        return self._renk_inv_cov, self._renk_q_bas, self._renk_q_son

    def _pdn_ham_hesapla(self, rgb256: np.ndarray) -> tuple[np.ndarray, dict]:
        """PDN-S ham 56×56 haritasını etkin arka uçta (Doğrudan TIDL-RT veya ORT) çalıştırır."""
        if self._dogrudan_pdn is not None:
            tensor = rgb256_to_nchw_pad_hizli(rgb256, pad_ek=self._giris_pad_ek, uint8_mod=self._uint8_giris)
            if self._kapatma is not None:
                with self._kapatma.cikarim_bolgesi():
                    cikis, perf = self._dogrudan_pdn.calistir(tensor)
            else:
                cikis, perf = self._dogrudan_pdn.calistir(tensor)
            return cikis[0, 0], perf

        if self._yedek_model is not None:
            t0 = time.perf_counter()
            if self._kapatma is not None:
                with self._kapatma.cikarim_bolgesi():
                    _, norm_h, sure = self._yedek_model.skorla(rgb256)
            else:
                _, norm_h, sure = self._yedek_model.skorla(rgb256)
            # Yedek model zaten normalize döndürür; ham uzaya geri çevirmek yerine bayraklı döndür
            return norm_h, {"toplam_ms": sure["model"], "zaten_normalize": True, "gecikme_ms": (time.perf_counter() - t0) * 1000.0}

        raise RuntimeError("Aktif bir PDN çıkarım arka ucu yok (Doğrudan TIDL-RT veya ONNX Runtime gerekli).")

    def skorla(self, rgb: np.ndarray, titresim_var: bool = False) -> tuple[float, np.ndarray, dict]:
        """RGB görüntü için uçtan uca v5 çıkarımı (3-Kol + C/NEON + OOD + Adaptasyon)."""
        t0 = time.perf_counter()
        rgb256 = hazirla(rgb)
        t1 = time.perf_counter()

        # 1) OOD sahne kapısı (<0,3 ms)
        ood_sonuc = self.ood.degerlendir(rgb256) if self.ood.hazir else {"durum": "NORMAL", "guvenli": True}

        # 2) Paralel kolları tetikle: A53 C/NEON CIE-Lab + (varsa) C7x_2 Doğrudan AE
        inv_cov, rq_bas, rq_son = self._aktif_renk_param()
        renk_is = (
            self._havuz.submit(renk_sapma_haritasi_hizli, rgb256, inv_cov, rq_bas, rq_son, self._renk_k)
            if inv_cov is not None else None
        )
        ae_is = None
        if self._dogrudan_ae is not None and self._ae_bilgi is not None:
            ae_tensor = rgb256_to_nchw_pad_hizli(rgb256, pad_ek=0, uint8_mod=False)
            ae_is = self._havuz.submit(self._dogrudan_ae.calistir, ae_tensor)

        # 3) Ana kol: C7x_1 PDN-S
        pdn_cikis, pdn_perf = self._pdn_ham_hesapla(rgb256)
        t2 = time.perf_counter()

        # 4) Paralel kolları topla + C/NEON tek geçişli füzyon & skorlama
        renk_h = renk_is.result() if renk_is is not None else None
        ae_h = None
        w_ae = 0.0
        if ae_is is not None and self._ae_bilgi is not None:
            rec64, _ = ae_is.result()
            ae_h = ae_mse_56_hizli(rgb256, rec64, float(self._ae_bilgi["q_bas"]), float(self._ae_bilgi["q_son"]))
            w_ae = float(self._ae_bilgi.get("w", 0.25))

        if pdn_perf.get("zaten_normalize"):
            # Yedek ORT çıktısı zaten normalize: q_bas=0, q_son=0.1 → 1.0x kimlik ölçeği
            skor, harita, ozet = birlestir_ve_skorla_hizli(
                pdn_cikis, 0.0, 0.1,
                renk_norm=renk_h, w_renk=self._renk_w,
                ae_norm=ae_h, w_ae=w_ae,
                havuz=self.skor_havuz, esik=self.esik,
            )
        else:
            skor, harita, ozet = birlestir_ve_skorla_hizli(
                pdn_cikis, self.q_bas, self.q_son,
                renk_norm=renk_h, w_renk=self._renk_w,
                ae_norm=ae_h, w_ae=w_ae,
                havuz=self.skor_havuz, esik=self.esik,
            )

        # 5) Çevrimiçi korumalı adaptasyon (yalnızca güvenli, düşük skorlu sağlam karelerde)
        adap_sonuc = None
        if self.adaptasyon is not None:
            adap_sonuc = self.adaptasyon.guncelle(rgb256, skor, ood_sonuc=ood_sonuc, titresim_var=titresim_var)

        t3 = time.perf_counter()
        sure = {
            "onisleme": (t1 - t0) * 1000.0,
            "model": (t2 - t1) * 1000.0,
            "sonisleme": (t3 - t2) * 1000.0,
            "toplam": (t3 - t0) * 1000.0,
            "c7x_perf": pdn_perf,
            "ood": ood_sonuc,
            "adaptasyon": adap_sonuc,
            "ozet": ozet,
        }
        return skor, harita, sure

    def skorla_nv12(self, y_plane: np.ndarray, uv_plane: np.ndarray, src_w: int, src_h: int,
                    titresim_var: bool = False) -> tuple[float, np.ndarray, dict]:
        """ISP / CSI kameradan gelen ham NV12 kareyi OpenCV olmadan doğrudan skorlar."""
        rgb256 = nv12_kare_rgb256_hizli(y_plane, uv_plane, src_w, src_h)
        return self.skorla(rgb256, titresim_var=titresim_var)

    def kapat(self) -> None:
        if self._dogrudan_pdn is not None:
            self._dogrudan_pdn.kapat()
            self._dogrudan_pdn = None
        if self._dogrudan_ae is not None:
            self._dogrudan_ae.kapat()
            self._dogrudan_ae = None
        if self._yedek_model is not None:
            self._yedek_model.kapat()
            self._yedek_model = None
        if self._havuz is not None:
            self._havuz.shutdown(wait=False)
            self._havuz = None
