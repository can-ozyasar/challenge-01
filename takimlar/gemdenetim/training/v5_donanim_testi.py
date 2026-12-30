"""GemDenetim v5 — Tek Komutluk Yerel & T3 Gemstone O1 Donanım Doğrulama Paketi.

Kullanım:
    python3 training/v5_donanim_testi.py --yerel          # x86_64/yerel C eşliği, hız, OOD, adaptasyon
    python3 training/v5_donanim_testi.py --kart           # T3 Gemstone O1 üzerinde canlı C7x Direct TIDL-RT + ORT
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import signal
import sys
import time
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

from donanim_guvenlik import GuvenliKapatma, c7x_on_kontrol  # noqa: E402
from hizli_cekirdek import (  # noqa: E402
    ae_mse_56_hizli,
    birlestir_ve_skorla_hizli,
    hizli_aktif,
    hizli_mimari,
    nv12_kare_rgb256_hizli,
    renk_ozellik_56_hizli,
    renk_sapma_haritasi_hizli,
    rgb256_to_nchw_pad_hizli,
)
from model import (  # noqa: E402
    MODEL_DIZINI,
    goruntu_oku,
    harita_skoru,
    haritayi_normalle,
    hazirla,
    kusur_ozeti,
    renk_ozellik_56,
    renk_sapma_haritasi,
    tensore_cevir,
)
from ood_ve_adaptasyon import CevrimiciAdaptasyon, SahneOodKapisi  # noqa: E402
from tidl_dogrudan import TIDL_ABI_11_0, abi_dogrula, net_surumu_oku  # noqa: E402


def _saglam_ornekler(adet: int = 12) -> list[np.ndarray]:
    kok = TAKIM_DIZINI / "test-seti" / "goruntuler" / "saglam"
    yollar = sorted(kok.glob("*"))[:adet]
    if not yollar:
        rng = np.random.default_rng(42)
        return [rng.integers(80, 180, size=(256, 256, 3), dtype=np.uint8) for _ in range(adet)]
    return [hazirla(goruntu_oku(y)) for y in yollar]


def test_c_eslik_ve_hiz(ornekler: list[np.ndarray], tekrar: int = 30) -> dict:
    ayar = json.loads((MODEL_DIZINI / "normalizasyon.json").read_text(encoding="utf-8"))
    rk = ayar["renk_kolu"]
    inv_cov = np.asarray(rk["inv_cov"], dtype=np.float32)
    q_bas, q_son, k = float(rk["q_bas"]), float(rk["q_son"]), int(rk["ksize_64"])

    # 1) Sayısal eşlik kontrolü
    max_oz_fark = 0.0
    max_mah_fark = 0.0
    max_pad_f32_fark = 0.0
    max_pad_u8_fark = 0
    for img in ornekler[:5]:
        oz_np = renk_ozellik_56(img, k)
        oz_c = renk_ozellik_56_hizli(img, k)
        max_oz_fark = max(max_oz_fark, float(np.max(np.abs(oz_np - oz_c))))

        m_np = renk_sapma_haritasi(img, inv_cov, q_bas, q_son, k)
        m_c = renk_sapma_haritasi_hizli(img, inv_cov, q_bas, q_son, k)
        max_mah_fark = max(max_mah_fark, float(np.max(np.abs(m_np - m_c))))

        p_np = np.pad(tensore_cevir(img, False), ((0, 0), (0, 0), (0, 4), (0, 4)), mode="constant")
        p_c = rgb256_to_nchw_pad_hizli(img, pad_ek=4, uint8_mod=False)
        max_pad_f32_fark = max(max_pad_f32_fark, float(np.max(np.abs(p_np - p_c))))

        u_np = np.pad(tensore_cevir(img, True), ((0, 0), (0, 0), (0, 4), (0, 4)), mode="constant")
        u_c = rgb256_to_nchw_pad_hizli(img, pad_ek=4, uint8_mod=True)
        max_pad_u8_fark = max(max_pad_u8_fark, int(np.max(np.abs(u_np.astype(np.int16) - u_c.astype(np.int16)))))

    # AE MSE ve Füzyon eşliği
    rng = np.random.default_rng(7)
    rec64 = rng.uniform(0.0, 1.0, size=(1, 3, 64, 64)).astype(np.float32)
    ref_a = ornekler[0].astype(np.float32) * np.float32(1.0 / (16.0 * 255.0))
    ref64 = ref_a.reshape(64, 4, 64, 4, 3).sum(axis=(1, 3)).transpose(2, 0, 1)
    ae_np = haritayi_normalle(np.mean((rec64[0] - ref64) ** 2, axis=0)[4:60, 4:60], 0.001, 0.02)
    ae_c = ae_mse_56_hizli(ornekler[0], rec64, 0.001, 0.02)
    max_ae_fark = float(np.max(np.abs(ae_np - ae_c)))

    pdn_ham = rng.uniform(0.1, 0.5, size=(56, 56)).astype(np.float32)
    renk_n = renk_sapma_haritasi_hizli(ornekler[0], inv_cov, q_bas, q_son, k)
    h_np = haritayi_normalle(pdn_ham, 0.15, 0.21) + 0.5 * renk_n + 0.25 * ae_c
    s_np_1, s_np_3 = harita_skoru(h_np, 1), harita_skoru(h_np, 3)
    oz_np_k = kusur_ozeti(h_np, 0.7)
    s_c_1, h_c_1, oz_c_1 = birlestir_ve_skorla_hizli(pdn_ham, 0.15, 0.21, renk_n, 0.5, ae_c, 0.25, 1, 0.7)
    s_c_3, _, _ = birlestir_ve_skorla_hizli(pdn_ham, 0.15, 0.21, renk_n, 0.5, ae_c, 0.25, 3, 0.7)
    max_fuz_fark = max(
        float(np.max(np.abs(h_np - h_c_1))),
        abs(s_np_1 - s_c_1),
        abs(s_np_3 - s_c_3),
    )
    assert oz_np_k["kusur_pikseli"] == oz_c_1["kusur_pikseli"] and oz_np_k["kutu"] == oz_c_1["kutu"], (oz_np_k, oz_c_1)

    # 2) Hız karşılaştırması (NumPy vs C/NEON)
    img0 = ornekler[0]
    t0 = time.perf_counter()
    for _ in range(tekrar):
        renk_sapma_haritasi(img0, inv_cov, q_bas, q_son, k)
    lab_np_ms = (time.perf_counter() - t0) * 1000.0 / tekrar

    t0 = time.perf_counter()
    for _ in range(tekrar):
        renk_sapma_haritasi_hizli(img0, inv_cov, q_bas, q_son, k)
    lab_c_ms = (time.perf_counter() - t0) * 1000.0 / tekrar

    t0 = time.perf_counter()
    for _ in range(tekrar):
        np.pad(tensore_cevir(img0, False), ((0, 0), (0, 0), (0, 4), (0, 4)), mode="constant")
    pad_np_ms = (time.perf_counter() - t0) * 1000.0 / tekrar

    t0 = time.perf_counter()
    for _ in range(tekrar):
        rgb256_to_nchw_pad_hizli(img0, pad_ek=4, uint8_mod=False)
    pad_c_ms = (time.perf_counter() - t0) * 1000.0 / tekrar

    # NV12 640×480 → 256×256 RGB
    y_pl = rng.integers(30, 220, size=(480, 640), dtype=np.uint8)
    uv_pl = rng.integers(100, 156, size=(240, 640), dtype=np.uint8)
    t0 = time.perf_counter()
    for _ in range(tekrar):
        nv_rgb = nv12_kare_rgb256_hizli(y_pl, uv_pl, 640, 480)
    nv12_ms = (time.perf_counter() - t0) * 1000.0 / tekrar
    assert nv_rgb.shape == (256, 256, 3)

    return {
        "hizli_aktif": hizli_aktif(),
        "mimari": hizli_mimari(),
        "eslik": {
            "renk_ozellik_max_fark": round(max_oz_fark, 7),
            "mahalanobis_max_fark": round(max_mah_fark, 7),
            "pad_f32_max_fark": round(max_pad_f32_fark, 7),
            "pad_u8_max_fark": max_pad_u8_fark,
            "ae_mse_max_fark": round(max_ae_fark, 7),
            "fuzyon_max_fark": round(max_fuz_fark, 7),
            "eslik_gecti": max(max_oz_fark, max_mah_fark, max_pad_f32_fark, max_ae_fark, max_fuz_fark) < 1e-4,
        },
        "hiz_ms": {
            "cielab_numpy_ms": round(lab_np_ms, 3),
            "cielab_c_ms": round(lab_c_ms, 3),
            "cielab_hizlanma_x": round(lab_np_ms / max(lab_c_ms, 1e-6), 2),
            "nchw_pad_numpy_ms": round(pad_np_ms, 3),
            "nchw_pad_c_ms": round(pad_c_ms, 3),
            "nchw_pad_hizlanma_x": round(pad_np_ms / max(pad_c_ms, 1e-6), 2),
            "nv12_640x480_to_256_c_ms": round(nv12_ms, 3),
        },
    }


def test_ood_ve_adaptasyon(ornekler: list[np.ndarray]) -> dict:
    # Sızıntısız kalibrasyon/test ayrımı (ilk yarı kalibrasyon, ikinci yarı sağlam kontrol)
    yari = max(4, len(ornekler) // 2)
    kal = ornekler[:yari]
    kontrol = ornekler[yari:] or ornekler[:4]

    ood = SahneOodKapisi()
    ood.fit(kal)

    saglam_durumlar = [ood.degerlendir(img)["durum"] for img in kontrol]
    kapali = ood.degerlendir(np.zeros((256, 256, 3), dtype=np.uint8))
    asiri_parlak = ood.degerlendir(np.full((256, 256, 3), 255, dtype=np.uint8))
    yanlis_yuzey = ood.degerlendir(np.full((256, 256, 3), (20, 210, 40), dtype=np.uint8))
    hafif_isik = ood.degerlendir(np.clip(kontrol[0].astype(np.float32) * 1.15, 0, 255).astype(np.uint8))

    ayar = json.loads((MODEL_DIZINI / "normalizasyon.json").read_text(encoding="utf-8"))
    rk = ayar["renk_kolu"]
    adap = CevrimiciAdaptasyon(
        baz_inv_cov=np.asarray(rk["inv_cov"], dtype=np.float32),
        baz_q_bas=float(rk["q_bas"]),
        baz_q_son=float(rk["q_son"]),
        esik=float(ayar["esik"]),
    )
    # 1) Yüksek güvenli sağlam kare → güncellenmeli
    r_saglam = adap.guncelle(kontrol[0], skor=0.20, ood_sonuc={"durum": "NORMAL", "guvenli": True})
    # 2) Kusurlu yüksek skorlu kare → reddedilmeli
    r_kusur = adap.guncelle(kontrol[0], skor=1.10, ood_sonuc={"durum": "NORMAL", "guvenli": True})
    # 3) 5 ardışık OOD → fabrika tabanına geri alınmalı
    r_ood = None
    for _ in range(5):
        r_ood = adap.guncelle(np.zeros((256, 256, 3), dtype=np.uint8), skor=0.10, ood_sonuc=kapali)

    gecti = (
        all(d != "SAHNE_OOD" for d in saglam_durumlar)
        and kapali["durum"] == "SAHNE_OOD"
        and asiri_parlak["durum"] == "SAHNE_OOD"
        and yanlis_yuzey["durum"] == "SAHNE_OOD"
        and r_saglam["guncellendi"] is True
        and r_kusur["guncellendi"] is False
        and r_ood is not None and r_ood["neden"] == "ardisik_ood_geri_alindi"
        and adap.guncelleme_sayisi == 0
    )
    return {
        "gecti": gecti,
        "saglam_kontrol_durumlari": saglam_durumlar,
        "kamera_kapali": kapali["durum"],
        "asiri_parlak": asiri_parlak["durum"],
        "yanlis_yuzey": yanlis_yuzey["durum"],
        "hafif_isik_115": hafif_isik["durum"],
        "adaptasyon_saglam_guncelledi": r_saglam["guncellendi"],
        "adaptasyon_kusur_reddetti": not r_kusur["guncellendi"],
        "adaptasyon_ood_geri_aldi": (r_ood is not None and r_ood["neden"] == "ardisik_ood_geri_alindi"),
    }


def test_guvenli_kapatma() -> dict:
    temizlendi = []
    with GuvenliKapatma(kur_sinyal=True) as gk:
        gk.kaydet(lambda: temizlendi.append("oturum_kapandi"))
        with gk.cikarim_bolgesi():
            os.kill(os.getpid(), signal.SIGTERM)
            sinyal_aninda_dur = gk.dur_istendi
            bolge_icinde_kapandi = len(temizlendi) > 0
    return {
        "gecti": sinyal_aninda_dur and (not bolge_icinde_kapandi) and temizlendi == ["oturum_kapandi"],
        "sinyal_yakalandi": sinyal_aninda_dur,
        "cikarim_yarida_kesilmedi": not bolge_icinde_kapandi,
        "cikista_temizlendi": temizlendi == ["oturum_kapandi"],
    }


def test_kart_canli(ornekler: list[np.ndarray]) -> dict:
    """Yalnızca T3 Gemstone O1 üzerinde çalıştırıldığında Doğrudan TIDL-RT vs ORT TIDL ölçer."""
    from v5_motor import GemDenetimV5

    motor = GemDenetimV5(MODEL_DIZINI, mod="dogrudan", ae_aktif=True, renk_kolu=True, adaptif=True)
    # Isınma
    motor.skorla(ornekler[0])
    sureler = []
    for img in ornekler:
        _, _, s = motor.skorla(img)
        sureler.append(s)
    motor.kapat()
    toplam = [s["toplam"] for s in sureler]
    model_ms = [s["model"] for s in sureler]
    c7x_proc = [s["c7x_perf"].get("c7x_proc_ms", 0.0) for s in sureler if isinstance(s.get("c7x_perf"), dict)]
    return {
        "arka_uc": motor.arka_uc,
        "saglayici": motor.saglayici,
        "ornek_sayisi": len(sureler),
        "ort_toplam_ms": round(float(np.mean(toplam)), 2),
        "p95_toplam_ms": round(float(np.percentile(toplam, 95)), 2),
        "ort_model_ms": round(float(np.mean(model_ms)), 2),
        "ort_c7x_proc_ms": round(float(np.mean(c7x_proc)), 2) if c7x_proc else None,
        "fps": round(1000.0 / max(float(np.mean(toplam)), 1e-3), 2),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--yerel", action="store_true", help="Yerel x86/ARM C/NEON, ABI, OOD, adaptasyon ve sinyal testleri")
    p.add_argument("--kart", action="store_true", help="T3 Gemstone O1 canlı Doğrudan TIDL-RT donanım ölçümü")
    p.add_argument("--tekrar", type=int, default=30)
    p.add_argument("--cikti", type=Path, default=None)
    a = p.parse_args()
    if not a.yerel and not a.kart:
        a.yerel = True

    ornekler = _saglam_ornekler(12)
    pdn_net = MODEL_DIZINI / "artifacts" / "int8" / "subgraph_0_tidl_net.bin"
    ae_net = MODEL_DIZINI / "ae" / "artifacts" / "ae_int8" / "subgraph_0_tidl_net.bin"

    rapor = {
        "mimari": platform.machine(),
        "abi": abi_dogrula(),
        "pdn_net_surum": f"0x{net_surumu_oku(pdn_net):08x}",
        "ae_net_surum": f"0x{net_surumu_oku(ae_net):08x}",
        "abi_11_0_uyumlu": (net_surumu_oku(pdn_net) == TIDL_ABI_11_0 and net_surumu_oku(ae_net) == TIDL_ABI_11_0),
        "c7x_on_kontrol": c7x_on_kontrol(MODEL_DIZINI / "artifacts" / "int8"),
        "c_cekirdek": test_c_eslik_ve_hiz(ornekler, tekrar=a.tekrar),
        "ood_ve_adaptasyon": test_ood_ve_adaptasyon(ornekler),
        "guvenli_kapatma": test_guvenli_kapatma(),
    }
    if a.kart:
        rapor["kart_canli"] = test_kart_canli(ornekler)

    cikti = a.cikti or (TAKIM_DIZINI / "docs" / ("v5_donanim_sonuc.json" if a.kart else "v5_yerel_dogrulama.json"))
    cikti.write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    c = rapor["c_cekirdek"]
    print(f"[v5] Mimari: {rapor['mimari']} | C çekirdek: {c['mimari']} (aktif={c['hizli_aktif']})")
    print(f"[v5] ABI LP64: {rapor['abi']} | PDN={rapor['pdn_net_surum']} | AE={rapor['ae_net_surum']}")
    print(f"[v5] Sayısal eşlik: {c['eslik']}")
    print(f"[v5] Hız: CIE-Lab {c['hiz_ms']['cielab_numpy_ms']} ms → {c['hiz_ms']['cielab_c_ms']} ms "
          f"({c['hiz_ms']['cielab_hizlanma_x']}x) | NCHW+pad {c['hiz_ms']['nchw_pad_numpy_ms']} ms → "
          f"{c['hiz_ms']['nchw_pad_c_ms']} ms ({c['hiz_ms']['nchw_pad_hizlanma_x']}x) | "
          f"NV12 640×480→256: {c['hiz_ms']['nv12_640x480_to_256_c_ms']} ms")
    print(f"[v5] OOD + Adaptasyon: geçti={rapor['ood_ve_adaptasyon']['gecti']} | "
          f"GüvenliKapatma: geçti={rapor['guvenli_kapatma']['gecti']}")
    if a.kart:
        print(f"[v5] Kart canlı: {rapor['kart_canli']}")
    print(f"Rapor kaydedildi: {cikti}")

    tum_gecti = (
        rapor["abi"]["gecerli"]
        and rapor["abi_11_0_uyumlu"]
        and c["eslik"]["eslik_gecti"]
        and rapor["ood_ve_adaptasyon"]["gecti"]
        and rapor["guvenli_kapatma"]["gecti"]
    )
    return 0 if tum_gecti else 1


if __name__ == "__main__":
    raise SystemExit(main())
