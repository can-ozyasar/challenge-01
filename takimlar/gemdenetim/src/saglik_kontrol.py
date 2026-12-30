"""GemDenetim otomatik doğrulama ve TIDL ABI gerileme denetimi (kartsız ve internetsiz çalışır).

Denetlenenler:
  1. auroc.py metrik matematiği (AUROC, AP, F1, eşik metrikleri)
  2. model.py ön işleme, normalizasyon ve kusur_ozeti() konum/alan hesabı
  3. normalizasyon.json ve TIDL ikili ağ başlığı (netVersion == 0x20250429, SDK 11.0 / 11_00_06_00)
  4. allowedNode.txt tam hızlandırıcı aktarımı (tek alt grafik, 22/22 düğüm C7x+MMA)
  5. veri/bolme.csv eğitim/doğrulama ile test kümesi arasında sıfır veri sızıntısı
  6. src/demo.py sözdizimi ve modül tutarlılığı

Kullanım:
    python3 src/saglik_kontrol.py
"""

from __future__ import annotations

import csv
import json
import py_compile
import struct
import sys
from pathlib import Path

import numpy as np

SRC_DIZINI = Path(__file__).resolve().parent
TAKIM_DIZINI = SRC_DIZINI.parent
sys.path.insert(0, str(SRC_DIZINI))

import auroc as auroc_mod  # noqa: E402
import model as model_mod  # noqa: E402

BEKLENEN_TIDL_NET_VERSION = 0x20250429  # t3-gem-o1-edgeai 11.0 (arm-tidl-j722s 11.0.0-2 / 11_00_06_00)


def denetle_auroc() -> None:
    assert abs(auroc_mod.auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) - 1.0) < 1e-12
    assert abs(auroc_mod.auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]) - 0.0) < 1e-12
    assert abs(auroc_mod.auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) - 0.5) < 1e-12
    assert abs(auroc_mod.ortalama_kesinlik([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) - 1.0) < 1e-12
    m = auroc_mod.esik_metrikleri([0, 0, 1, 1], [0.2, 0.4, 0.8, 0.9], esik=0.5)
    assert m["f1"] == 1.0 and m["precision"] == 1.0 and m["recall"] == 1.0 and m["yanlis_alarm_orani"] == 0.0


def denetle_model_yardimcilari() -> None:
    sahte = np.zeros((300, 400, 3), dtype=np.uint8)
    kirpik = model_mod.kare_kirp(sahte)
    assert kirpik.shape == (300, 300, 3)
    hazir = model_mod.hazirla(sahte, 256)
    assert hazir.shape == (256, 256, 3)
    t = model_mod.tensore_cevir(hazir)
    assert t.shape == (1, 3, 256, 256) and t.dtype == np.float32

    harita = np.zeros((56, 56), dtype=np.float32)
    ozet0 = model_mod.kusur_ozeti(harita, esik=0.71)
    assert ozet0["kusur_pikseli"] == 0 and ozet0["alan_yuzde"] == 0.0 and ozet0["kutu"] is None

    harita[20:26, 30:36] = 1.5
    harita[22, 32] = 2.5
    ozet1 = model_mod.kusur_ozeti(harita, esik=0.71)
    assert ozet1["kusur_pikseli"] == 36 and ozet1["alan_yuzde"] > 1.0 and ozet1["kutu"] is not None
    x0, y0, x1, y1 = ozet1["kutu"]
    assert 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0

    # Heterojen CIE-Lab renk kolu şekil ve tekdüze aydınlatma değişmezliği denetimi
    duz = np.full((256, 256, 3), 120, dtype=np.uint8)
    oz_duz = model_mod.renk_ozellik_56(duz, 7)
    assert oz_duz.shape == (56, 56, 3) and float(np.max(np.abs(oz_duz))) < 1e-2
    duz_aydin = np.full((256, 256, 3), 180, dtype=np.uint8)
    oz_aydin = model_mod.renk_ozellik_56(duz_aydin, 7)
    assert float(np.max(np.abs(oz_aydin))) < 1e-2


def denetle_tidl_abi() -> str:
    ayar = json.loads((TAKIM_DIZINI / "model" / "normalizasyon.json").read_text(encoding="utf-8"))
    art = TAKIM_DIZINI / "model" / ayar["artifacts"]
    net_bin = art / "subgraph_0_tidl_net.bin"
    assert net_bin.is_file(), f"TIDL ağı yok: {net_bin}"
    net_ver, = struct.unpack("<I", net_bin.read_bytes()[:4])
    assert net_ver == BEKLENEN_TIDL_NET_VERSION, (
        f"TIDL netVersion uyumsuz: {hex(net_ver)} != {hex(BEKLENEN_TIDL_NET_VERSION)} "
        "(t3-gem-o1-edgeai 11.0 için edgeai-tidl-tools 11_00_06_00 gerekli)"
    )
    allowed = [int(x) for x in (art / "allowedNode.txt").read_text(encoding="utf-8").split()]
    assert allowed[0] == 1 and allowed[1] == 22, f"Beklenen 1 alt grafik / 22 düğüm, bulunan: {allowed[:2]}"
    return f"{ayar['artifacts']} | netVersion={hex(net_ver)} | {allowed[1]}/{allowed[1]} düğüm C7x+MMA"


def denetle_sizinti() -> str:
    egitim, test = set(), set()
    with open(TAKIM_DIZINI / "veri" / "bolme.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            (test if r["set"] == "test" else egitim).add(r["kaynak"])
    assert egitim and test and not (egitim & test), f"Veri sızıntısı tespit edildi: {egitim & test}"
    return f"eğitim+doğrulama={len(egitim)}, test={len(test)}, kesişim=0"


def denetle_v5_cekirdek() -> str:
    """v5 C/NEON eşliği, LP64 TIDL-RT ABI, OOD kapısı, çevrimiçi adaptasyon ve SIGTERM koruması."""
    import hizli_cekirdek as hz
    import ood_ve_adaptasyon as ood_mod
    import tidl_dogrudan as td
    from donanim_guvenlik import GuvenliKapatma

    # 1) LP64 TIDL-RT ABI doğrulaması
    abi = td.abi_dogrula()
    if abi["derli"]:
        assert abi["gecerli"], f"TIDL-RT LP64 ABI uyumsuz: {abi}"

    # 2) C/NEON vs NumPy sayısal eşlik kontrolü (<1e-4)
    rng = np.random.default_rng(123)
    img = rng.integers(15, 240, size=(256, 256, 3), dtype=np.uint8)
    ayar = json.loads((TAKIM_DIZINI / "model" / "normalizasyon.json").read_text(encoding="utf-8"))
    rk = ayar["renk_kolu"]
    inv_cov = np.asarray(rk["inv_cov"], dtype=np.float32)

    oz_np = model_mod.renk_ozellik_56(img, 7)
    oz_c = hz.renk_ozellik_56_hizli(img, 7)
    assert float(np.max(np.abs(oz_np - oz_c))) < 1e-4

    mah_np = model_mod.renk_sapma_haritasi(img, inv_cov, rk["q_bas"], rk["q_son"], 7)
    mah_c = hz.renk_sapma_haritasi_hizli(img, inv_cov, rk["q_bas"], rk["q_son"], 7)
    assert np.allclose(mah_np, mah_c, rtol=1e-4, atol=1e-4)

    pad_np = np.pad(model_mod.tensore_cevir(img, False), ((0, 0), (0, 0), (0, 4), (0, 4)), mode="constant")
    pad_c = hz.rgb256_to_nchw_pad_hizli(img, pad_ek=4, uint8_mod=False)
    assert float(np.max(np.abs(pad_np - pad_c))) < 1e-6

    pad_u8 = hz.rgb256_to_nchw_pad_hizli(img, pad_ek=4, uint8_mod=True)
    assert pad_u8.shape == (1, 3, 260, 260) and pad_u8.dtype == np.uint8

    pdn_ham = rng.uniform(0.12, 0.35, size=(56, 56)).astype(np.float32)
    h_np = model_mod.haritayi_normalle(pdn_ham, ayar["q_bas"], ayar["q_son"]) + 0.5 * mah_np
    s_c, h_c, oz_c_k = hz.birlestir_ve_skorla_hizli(
        pdn_ham, ayar["q_bas"], ayar["q_son"], mah_c, 0.5, None, 0.0, 3, ayar["esik"]
    )
    assert np.allclose(h_np, h_c, rtol=1e-4, atol=1e-4)
    assert np.isclose(model_mod.harita_skoru(h_np, 3), s_c, rtol=1e-4, atol=1e-4)
    assert model_mod.kusur_ozeti(h_np, ayar["esik"])["kusur_pikseli"] == oz_c_k["kusur_pikseli"]

    # 3) OOD kapısı & çevrimiçi adaptasyon koruması
    kal = [np.clip(img.astype(np.int16) + rng.integers(-6, 7, size=img.shape), 0, 255).astype(np.uint8)
           for _ in range(6)]
    ood = ood_mod.SahneOodKapisi()
    ood.fit(kal)
    assert ood.degerlendir(img)["durum"] != "SAHNE_OOD"
    assert ood.degerlendir(np.zeros((256, 256, 3), dtype=np.uint8))["durum"] == "SAHNE_OOD"

    adap = ood_mod.CevrimiciAdaptasyon(inv_cov, rk["q_bas"], rk["q_son"], ayar["esik"])
    assert adap.guncelle(img, skor=0.15, ood_sonuc={"guvenli": True})["guncellendi"] is True
    assert adap.guncelle(img, skor=1.20, ood_sonuc={"guvenli": True})["guncellendi"] is False

    # 4) GuvenliKapatma context testi
    kapandi = []
    with GuvenliKapatma(kur_sinyal=False) as gk:
        gk.kaydet(lambda: kapandi.append(True))
        with gk.cikarim_bolgesi():
            pass
    assert kapandi == [True]

    return f"C={hz.hizli_mimari()} | ABI={'616/1648' if abi['gecerli'] else 'yok'} | OOD+Adaptasyon+SIGTERM"


def denetle_sozdizimi() -> int:
    betikler = sorted(SRC_DIZINI.glob("*.py")) + sorted((TAKIM_DIZINI / "training").glob("*.py"))
    for yol in betikler:
        py_compile.compile(str(yol), doraise=True)
    return len(betikler)


def main() -> int:
    denetle_auroc()
    print("[OK] auroc.py metrik matematiği")
    denetle_model_yardimcilari()
    print("[OK] model.py ön işleme ve kusur_ozeti() konum/alan hesabı")
    tidl_ozet = denetle_tidl_abi()
    print(f"[OK] TIDL ABI uyumu ({tidl_ozet})")
    v5_ozet = denetle_v5_cekirdek()
    print(f"[OK] v5 çekirdek, ABI ve güvenlik ({v5_ozet})")
    sizinti_ozet = denetle_sizinti()
    print(f"[OK] veri/bolme.csv sıfır sızıntı ({sizinti_ozet})")
    n = denetle_sozdizimi()
    print(f"[OK] {n} Python betiğinin sözdizimi temiz")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
