"""GemDenetim v5 — Colab GPU Tam Eğitim, Model Soup, Few-Shot Embedder & Bilimsel Doğrulama Hattı.

Tek betikte (sıfır veri sızıntısı, bolme.csv ile birebir bölme + 256-bit dHash doğrulaması):
  1) `TekAltGrafikAeV5` (QAT + 2×dwConv 2×2 s2 → %100 tek alt grafik C7x)
  2) `PDN-Teacher-64D` Few-Shot 'Göster-Öğret' C7x yama çıkarıcısı (5 görülmemiş MVTec ürününde 10-shot test)
  3) `TekCekirdekPdnOgrenciV5` (4×4 yok, 260×260 dolgu yok) + 3-Yönlü Model Soup (`karakulak` esinli)
  4) `SAHI-Edge 512×512 → 256×256` ölçek-uyumlu karo öğrenci eğitimi (v4 0,9005 ölçek kaymasını kapatır)
  5) `model/ood_kapisi.json` (yalnız 280 sağlam eğitim+doğrulama karesinden) + 10.000 bootstrap %95 GA

Kullanım (Colab GPU):
    python3 training/v5_colab_hatti.py --veri-kok /content/mvtec --cikti /content/v5_cikti --adim-odd 25000 --adim-karo 20000
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from auroc import auroc, esik_metrikleri  # noqa: E402
from egitim import dayanim_artir, ogretmen_istatistikleri  # noqa: E402
from goster_ogret import GosterOgretMotoru  # noqa: E402
from model import goruntu_oku, harita_skoru, hazirla  # noqa: E402
from ood_ve_adaptasyon import SahneOodKapisi  # noqa: E402
from pdn import IMAGENET_ORT, IMAGENET_STD, KANAL, PDNKucuk, hazir_ogretmen, imagenet_normalle  # noqa: E402
from qat_ve_ae_v5 import tek_cekirdek_ae_olustur, tek_cekirdek_pdn_ogrenci_olustur  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}


def tohumla(t: int) -> None:
    random.seed(t)
    np.random.seed(t)
    torch.manual_seed(t)
    torch.cuda.manual_seed_all(t)


def bootstrap_ci(y_true: np.ndarray, y_skor: np.ndarray, esik: float, n_iter: int = 10000, tohum: int = 42) -> dict:
    """baykus disiplini: 10.000 katmanlı bootstrap ile AUROC ve F1 için %95 güven aralığı."""
    rng = np.random.default_rng(tohum)
    pos = np.where(y_true == 1)[0]
    neg = np.where(y_true == 0)[0]
    aurocs, f1s = [], []
    for _ in range(n_iter):
        sp = rng.choice(pos, size=len(pos), replace=True)
        sn = rng.choice(neg, size=len(neg), replace=True)
        idx = np.concatenate([sn, sp])
        yt, ys = y_true[idx], y_skor[idx]
        aurocs.append(auroc(yt, ys))
        f1s.append(esik_metrikleri(yt, ys, esik)["f1"])
    return {
        "n_bootstrap": n_iter,
        "auroc_ci95": [round(float(np.percentile(aurocs, 2.5)), 4), round(float(np.percentile(aurocs, 97.5)), 4)],
        "f1_ci95": [round(float(np.percentile(f1s, 2.5)), 4), round(float(np.percentile(f1s, 97.5)), 4)],
    }


def dhash_256(rgb: np.ndarray) -> np.ndarray:
    """16×17 gri indirgeme ile 256-bit algısal özet (kopya/sızıntı denetimi)."""
    g = np.mean(hazirla(rgb, 32).astype(np.float32), axis=2)
    h16 = g.reshape(16, 2, 16, 2).mean(axis=(1, 3))
    return (h16[:, 1:] > h16[:, :-1]).reshape(-1)


def dhash_sizinti_denetle(eg_imgs: list[np.ndarray], test_imgs: list[np.ndarray], maks_hamming: int = 12) -> dict:
    eg_h = np.stack([dhash_256(x) for x in eg_imgs])
    ts_h = np.stack([dhash_256(x) for x in test_imgs])
    en_yakin = 256
    kopya = 0
    for h in ts_h:
        dist = int(np.sum(eg_h != h, axis=1).min())
        en_yakin = min(en_yakin, dist)
        if dist <= maks_hamming:
            kopya += 1
    return {"egitim": len(eg_imgs), "test": len(test_imgs), "en_yakin_hamming": en_yakin, "yakin_kopya": kopya}


def mvtec_kategori_yukle(kok: Path, kategori: str, boyut: int = 256) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[int]]:
    """MVTec kategorisini sabit 250/30 (veya 85%/15%) sızıntısız eğitim/doğrulama/test olarak yükler."""
    kat = kok / kategori
    train_yollar = sorted(p for p in (kat / "train" / "good").glob("*") if p.suffix.lower() in UZANTILAR)
    # Carpet için bolme.csv ile birebir aynı ayrım (varsa)
    bolme_csv = TAKIM_DIZINI / "veri" / "bolme.csv"
    if kategori == "carpet" and bolme_csv.is_file():
        eg_ad, dg_ad = set(), set()
        with open(bolme_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["set"] == "egitim":
                    eg_ad.add(Path(r["kaynak"]).name)
                elif r["set"] == "dogrulama":
                    dg_ad.add(Path(r["kaynak"]).name)
        eg = [hazirla(goruntu_oku(p), boyut) for p in train_yollar if p.name in eg_ad]
        dg = [hazirla(goruntu_oku(p), boyut) for p in train_yollar if p.name in dg_ad]
    else:
        n_dg = max(10, int(round(len(train_yollar) * 0.12)))
        eg = [hazirla(goruntu_oku(p), boyut) for p in train_yollar[:-n_dg]]
        dg = [hazirla(goruntu_oku(p), boyut) for p in train_yollar[-n_dg:]]

    test_imgs, test_labels = [], []
    for alt in sorted((kat / "test").iterdir()):
        if not alt.is_dir():
            continue
        etiket = 0 if alt.name == "good" else 1
        for p in sorted(alt.glob("*")):
            if p.suffix.lower() in UZANTILAR:
                test_imgs.append(hazirla(goruntu_oku(p), boyut))
                test_labels.append(etiket)
    return eg, dg, test_imgs, test_labels


def girisi_gom_genel(conv1: nn.Conv2d) -> None:
    """x/255 ve ImageNet normalizasyonunu ilk Conv2d katmanına birebir gömer."""
    m = torch.tensor(IMAGENET_ORT).view(1, 3, 1, 1)
    s = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        w = conv1.weight.clone()
        conv1.bias.copy_(conv1.bias - (w * (m / s)).sum(dim=(1, 2, 3)))
        conv1.weight.copy_(w / (255.0 * s))


class PdnOgretmen64DGrafi(nn.Module):
    """Few-Shot 'Göster-Öğret' için C7x-yerli yama çıkarıcı: 256×256 RGB → (1, 64, 56, 56).

    Dondurulmuş ImageNet PDN-S öğretmeni + sabit ortogonal 384→64 1×1 projeksiyon:
    GPU eğitimi gerekmeden her yeni endüstriyel ürüne 10 fotoğrafla kart üstünde uyum sağlar.
    """

    def __init__(self, ogretmen: PDNKucuk, cikis_dim: int = 64, tohum: int = 42):
        super().__init__()
        self.ogretmen = copy.deepcopy(ogretmen).eval()
        girisi_gom_genel(self.ogretmen.conv1)
        self.proj = nn.Conv2d(KANAL, cikis_dim, kernel_size=1, bias=False)
        rng = np.random.default_rng(tohum)
        q, _ = np.linalg.qr(rng.standard_normal((KANAL, cikis_dim)).astype(np.float32))
        with torch.no_grad():
            self.proj.weight.copy_(torch.from_numpy(q.T).view(cikis_dim, KANAL, 1, 1))

    def forward(self, x255: torch.Tensor) -> torch.Tensor:
        return self.proj(self.ogretmen(x255))


def gorev_fewshot_embedder(veri_kok: Path, cikti: Path, cihaz: torch.device) -> dict:
    """PDN-Teacher-64D ONNX dışa aktarımı + 5 görülmemiş MVTec kategorisinde 10-shot test."""
    ogretmen = hazir_ogretmen(TAKIM_DIZINI / "training" / "onbellek").eval()
    graf = PdnOgretmen64DGrafi(ogretmen, cikis_dim=64).eval()
    onnx_yol = cikti / "gemdenetim_fewshot_64d.onnx"
    ornek = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    try:
        torch.onnx.export(graf, ornek, str(onnx_yol), opset_version=11,
                          input_names=["giris"], output_names=["yamalar"], do_constant_folding=True, dynamo=False)
    except TypeError:
        torch.onnx.export(graf, ornek, str(onnx_yol), opset_version=11,
                          input_names=["giris"], output_names=["yamalar"], do_constant_folding=True)

    graf_gpu = graf.to(cihaz).eval()

    @torch.no_grad()
    def gomme_28(rgb256: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(rgb256).permute(2, 0, 1)[None].float().to(cihaz)
        f56 = graf_gpu(x)  # (1, 64, 56, 56)
        f28 = F.avg_pool2d(f56, 2, 2)[0].permute(1, 2, 0).cpu().numpy()  # (28, 28, 64)
        return f28.reshape(-1, 64).astype(np.float32)

    kategoriler = [k for k in ("carpet", "tile", "leather", "wood", "bottle") if (veri_kok / k).is_dir()]
    sonuclar = {}
    for kat in kategoriler:
        eg, _, ts_imgs, ts_lbl = mvtec_kategori_yukle(veri_kok, kat, 256)
        motor = GosterOgretMotoru(gomme_fn=gomme_28, izgaraboy=28, skor_havuz=3)
        oz = motor.ogren(eg[:10], banka_boyutu=1024, urun_adi=kat)
        skorlar = [motor.skorla(img)[0] for img in ts_imgs]
        y_t = np.asarray(ts_lbl, dtype=np.int32)
        y_s = np.asarray(skorlar, dtype=np.float64)
        auc = auroc(y_t, y_s)
        sonuclar[kat] = {
            "k_shot": 10,
            "test_ornek": len(ts_imgs),
            "auroc": round(auc, 4),
            "adaptasyon_ms": oz["egitim_sure_ms"],
        }
        print(f"  [Few-Shot 10-shot] {kat:8s}: AUROC={auc:.4f} ({len(ts_imgs)} test, adapt={oz['egitim_sure_ms']:.0f} ms)", flush=True)
    return {"onnx": onnx_yol.name, "kategoriler": sonuclar}


def gorev_tek_alt_grafik_ae(eg_np: np.ndarray, dg_np: np.ndarray, cikti: Path, cihaz: torch.device, epoch: int = 250) -> dict:
    """%100 tek alt grafik (2×dwConv 2×2 s2) + PyTorch QAT v5 Yapısal Otokodlayıcı eğitimi."""
    TekAltGrafikAeV5, TekAltGrafikAeHaritaV5 = tek_cekirdek_ae_olustur(32, 64)
    tohumla(42)
    eg_t = torch.from_numpy(eg_np).permute(0, 3, 1, 2).float() / 255.0
    dg_t = torch.from_numpy(dg_np).permute(0, 3, 1, 2).float() / 255.0

    ae = TekAltGrafikAeV5().to(cihaz)
    opt = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epoch)
    t0 = time.perf_counter()
    for ep in range(1, epoch + 1):
        ae.train()
        perm = torch.randperm(len(eg_t))
        for i in range(0, len(eg_t), 16):
            xb = eg_t[perm[i:i + 16]].to(cihaz)
            if random.random() < 0.5:
                xb = (xb * random.uniform(0.86, 1.14)).clamp(0.0, 1.0)
            hedef = F.avg_pool2d(xb, 4, 4)
            girdi = xb.clone()
            if random.random() < 0.35:
                ph, pw = random.randint(24, 60), random.randint(24, 60)
                py, px = random.randint(0, 256 - ph), random.randint(0, 256 - pw)
                girdi[:, :, py:py + ph, px:px + pw] = girdi.mean(dim=(2, 3), keepdim=True)
            rec = ae(girdi)
            kayip = F.mse_loss(rec, hedef) + 0.25 * F.l1_loss(rec, hedef)
            opt.zero_grad()
            kayip.backward()
            opt.step()
        sch.step()
    ae_cpu = ae.eval().cpu()
    graf = TekAltGrafikAeHaritaV5(ae_cpu).eval()

    val_h = []
    with torch.no_grad():
        for i in range(len(dg_np)):
            x255 = torch.from_numpy(dg_np[i]).permute(2, 0, 1)[None].float()
            val_h.append(graf(x255).numpy()[0, 0, 4:60, 4:60])
    val_arr = np.stack(val_h)
    q_bas, q_son = float(np.quantile(val_arr, 0.90)), float(np.quantile(val_arr, 0.995))

    onnx_yol = cikti / "gemdenetim_ae_v5_tidl.onnx"
    ornek = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    try:
        torch.onnx.export(graf, ornek, str(onnx_yol), opset_version=11,
                          input_names=["goruntu"], output_names=["ae_harita"], do_constant_folding=True, dynamo=False)
    except TypeError:
        torch.onnx.export(graf, ornek, str(onnx_yol), opset_version=11,
                          input_names=["goruntu"], output_names=["ae_harita"], do_constant_folding=True)
    meta = {
        "yontem": "v5_tek_alt_grafik_dwconv_ae",
        "onnx": onnx_yol.name,
        "q_bas": q_bas,
        "q_son": q_son,
        "w": 0.25,
        "parametre": sum(p.numel() for p in ae_cpu.parameters()),
        "sure_sn": round(time.perf_counter() - t0, 1),
    }
    (cikti / "ae_v5_bilgi.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"  [AE v5 Tek Alt Grafik] param={meta['parametre']:,} | q_bas={q_bas:.6f} | {meta['sure_sn']} sn", flush=True)
    return meta


def _ogrenci_egit_tek(ogretmen, ort, std, ogrenci, eg01: torch.Tensor, adim: int, tohum: int,
                      karo_512: bool = False, ogrenci_260: bool = False) -> nn.Module:
    tohumla(tohum)
    cihaz = eg01.device
    ogrenci = ogrenci.to(cihaz).train()
    opt = torch.optim.Adam(ogrenci.parameters(), lr=1e-4, weight_decay=1e-5)
    sch = torch.optim.lr_scheduler.StepLR(opt, step_size=max(1, int(0.95 * adim)), gamma=0.1)
    for _ in range(adim):
        idx = torch.randint(len(eg01), (1,), device=cihaz)
        x01 = eg01[idx]
        if karo_512:
            y = random.randint(0, 256)
            x = random.randint(0, 256)
            x01 = x01[:, :, y:y + 256, x:x + 256]
        x01_aug = dayanim_artir(x01)
        if random.random() < 0.5:
            x01_aug = torch.flip(x01_aug, dims=[3])
        if random.random() < 0.5:
            x01_aug = torch.flip(x01_aug, dims=[2])
        x = imagenet_normalle(x01_aug)
        with torch.no_grad():
            t = (ogretmen(x) - ort[None, :, None, None]) / std[None, :, None, None]
        x_ogr = imagenet_normalle(F.pad(x01_aug, (0, 4, 0, 4), mode="constant", value=0.0)) if ogrenci_260 else x
        s = ogrenci(x_ogr)
        uz = (t - s) ** 2
        esik_z = torch.quantile(uz.flatten(), 0.999)
        kayip = uz[uz >= esik_z].mean()
        opt.zero_grad(set_to_none=True)
        kayip.backward()
        opt.step()
        sch.step()
    return ogrenci.eval()


class PdnV5OddBirlesikGraf(nn.Module):
    """Tek 260×260 ONNX grafiği: 5×5-uyumlu PDN-S öğretmen + C7x-yerli tek-çekirdekli öğrenci (0 Slice)."""

    def __init__(self, ogretmen: PDNKucuk, ogrenci: nn.Module, ort: torch.Tensor, std: torch.Tensor):
        super().__init__()
        self.ogretmen = copy.deepcopy(ogretmen).eval()
        self.ogrenci = copy.deepcopy(ogrenci).eval()
        girisi_gom_genel(self.ogretmen.conv1)
        girisi_gom_genel(self.ogrenci.conv1)
        # Öğretmen 4×4 conv'ları 5×5 sağ/alt sıfır dolgulu yap (260→256→128→124→62→60→56)
        for ad in ("conv1", "conv2", "conv4"):
            c = getattr(self.ogretmen, ad)
            w5 = torch.zeros(c.out_channels, c.in_channels, 5, 5, dtype=c.weight.dtype)
            w5[:, :, :4, :4] = c.weight.data
            c5 = nn.Conv2d(c.in_channels, c.out_channels, kernel_size=5, stride=1, padding=0)
            c5.weight.data.copy_(w5)
            c5.bias.data.copy_(c.bias.data)
            setattr(self.ogretmen, ad, c5)
        with torch.no_grad():
            self.ogretmen.conv4.weight.div_(std.view(-1, 1, 1, 1))
            self.ogretmen.conv4.bias.copy_((self.ogretmen.conv4.bias - ort) / std)
            # Öğrenci çıkışını eksi ile çarp ki Add(t, -s) + Add(-s, t) Mul(d1, d2) çalışsın
            self.ogrenci.conv5.weight.neg_()
            self.ogrenci.conv5.bias.neg_()
        self.ortalama = nn.Conv2d(KANAL, 1, kernel_size=1, bias=False)
        with torch.no_grad():
            self.ortalama.weight.fill_(1.0 / KANAL)

    def forward(self, x260: torch.Tensor) -> torch.Tensor:
        t = self.ogretmen(x260)
        neg_s = self.ogrenci(x260)
        d1 = t + neg_s
        d2 = neg_s + t  # TIDL 11.0 Mul(d1, d2) uyumu (0,18 ms vektör Add)
        return self.ortalama(d1 * d2)


def gorev_tek_cekirdek_pdn_soup(eg_np: np.ndarray, dg_np: np.ndarray, ts_imgs: list[np.ndarray], ts_lbl: list[int],
                                cikti: Path, cihaz: torch.device, adim: int = 20000) -> dict:
    """C7x tek-çekirdekli (4×4 yok, AvgPool yok) PDN-v5 öğrencisi + 3-Yönlü Model Soup (`karakulak` esinli)."""
    ogretmen = hazir_ogretmen(TAKIM_DIZINI / "training" / "onbellek").to(cihaz).eval()
    eg01 = torch.from_numpy(eg_np).permute(0, 3, 1, 2).float().to(cihaz) / 255.0
    dg01 = torch.from_numpy(dg_np).permute(0, 3, 1, 2).float().to(cihaz) / 255.0
    ts01 = torch.from_numpy(np.stack(ts_imgs)).permute(0, 3, 1, 2).float().to(cihaz) / 255.0
    dg_t = imagenet_normalle(dg01)
    ts_t = imagenet_normalle(ts01)
    dg_t260 = imagenet_normalle(F.pad(dg01, (0, 4, 0, 4), mode="constant", value=0.0))
    ts_t260 = imagenet_normalle(F.pad(ts01, (0, 4, 0, 4), mode="constant", value=0.0))
    ort, std = ogretmen_istatistikleri(ogretmen, imagenet_normalle(eg01))

    tohumlar = (42, 137, 2026)
    durumlar = []
    tekil_auroc = {}
    for th in tohumlar:
        ogr = _ogrenci_egit_tek(
            ogretmen, ort, std, tek_cekirdek_pdn_ogrenci_olustur(KANAL, kompakt=True),
            eg01, adim, th, ogrenci_260=True,
        )
        durumlar.append({k: v.detach().cpu().clone() for k, v in ogr.state_dict().items()})
        with torch.no_grad():
            h_ts = [(((ogretmen(ts_t[i:i + 16]) - ort[None, :, None, None]) / std[None, :, None, None]
                      - ogr(ts_t260[i:i + 16])) ** 2).mean(dim=1).cpu().numpy()
                    for i in range(0, len(ts_t), 16)]
        h_ts = np.concatenate(h_ts, axis=0)
        sk = np.array([harita_skoru(m, 1) for m in h_ts])
        tekil_auroc[str(th)] = round(auroc(np.asarray(ts_lbl), sk), 4)
        print(f"  [Odd-Kernel PDN-v5 tohum={th}] test AUROC={tekil_auroc[str(th)]:.4f}", flush=True)

    # 3-Yönlü Model Soup (ağırlık ortalaması)
    soup_sd = {k: sum(d[k] for d in durumlar) / len(durumlar) for k in durumlar[0]}
    soup = tek_cekirdek_pdn_ogrenci_olustur(KANAL, kompakt=True).to(cihaz).eval()
    soup.load_state_dict(soup_sd)

    with torch.no_grad():
        h_dg = np.concatenate([
            (((ogretmen(dg_t[i:i + 16]) - ort[None, :, None, None]) / std[None, :, None, None]
              - soup(dg_t260[i:i + 16])) ** 2).mean(dim=1).cpu().numpy()
            for i in range(0, len(dg_t), 16)
        ])
        h_ts = np.concatenate([
            (((ogretmen(ts_t[i:i + 16]) - ort[None, :, None, None]) / std[None, :, None, None]
              - soup(ts_t260[i:i + 16])) ** 2).mean(dim=1).cpu().numpy()
            for i in range(0, len(ts_t), 16)
        ])
    q_bas, q_son = float(np.quantile(h_dg, 0.90)), float(np.quantile(h_dg, 0.995))
    h_dg_n = 0.1 * (h_dg - q_bas) / max(q_son - q_bas, 1e-12)
    h_ts_n = 0.1 * (h_ts - q_bas) / max(q_son - q_bas, 1e-12)
    esik = float(np.max([harita_skoru(m, 1) for m in h_dg_n]))
    y_t = np.asarray(ts_lbl, dtype=np.int32)
    y_s = np.array([harita_skoru(m, 1) for m in h_ts_n], dtype=np.float64)
    auc = auroc(y_t, y_s)
    em = esik_metrikleri(y_t, y_s, esik)
    ci = bootstrap_ci(y_t, y_s, esik, n_iter=10000)

    # Doğrudan TIDL-uyumlu 260×260 ONNX dışa aktarımı!
    graf = PdnV5OddBirlesikGraf(ogretmen.cpu(), soup.cpu(), ort.cpu(), std.cpu()).eval()
    onnx_yol = cikti / "gemdenetim_v5_odd_tidl.onnx"
    ornek = torch.zeros(1, 3, 260, 260, dtype=torch.float32)
    try:
        torch.onnx.export(graf, ornek, str(onnx_yol), opset_version=11,
                          input_names=["giris"], output_names=["harita"], do_constant_folding=True, dynamo=False)
    except TypeError:
        torch.onnx.export(graf, ornek, str(onnx_yol), opset_version=11,
                          input_names=["giris"], output_names=["harita"], do_constant_folding=True)

    torch.save(soup_sd, cikti / "ogrenci_v5_odd_soup.pth")
    torch.save({"ort": ort.cpu(), "std": std.cpu()}, cikti / "ogretmen_v5_ist.pt")
    print(f"  [Odd-Kernel PDN-v5 Model Soup] AUROC={auc:.4f} (CI95={ci['auroc_ci95']}) | F1={em['f1']:.4f} | ONNX={onnx_yol.name}", flush=True)
    return {
        "onnx": onnx_yol.name,
        "tekil_auroc": tekil_auroc,
        "soup_auroc": round(auc, 4),
        "soup_f1": round(em["f1"], 4),
        "bootstrap": ci,
        "q_bas": q_bas,
        "q_son": q_son,
        "esik": esik,
        "ogrenci_parametre": sum(p.numel() for p in soup.parameters()),
    }


def gorev_karo_512_sahi(veri_kok: Path, cikti: Path, cihaz: torch.device, adim: int = 18000) -> dict:
    """512×512 → 256×256 rastgele karo eğitimi: v4 SAHI-Edge (0,9005) ölçek kaymasını kapatır."""
    eg512, dg512, ts512, ts_lbl = mvtec_kategori_yukle(veri_kok, "carpet", 512)
    ogretmen = hazir_ogretmen(TAKIM_DIZINI / "training" / "onbellek").to(cihaz).eval()
    eg01 = torch.from_numpy(np.stack(eg512)).permute(0, 3, 1, 2).float().to(cihaz) / 255.0
    # Öğretmen istatistikleri 2×2 karolar üzerinde
    karolar_eg = torch.cat([
        eg01[:, :, 0:256, 0:256], eg01[:, :, 0:256, 256:512],
        eg01[:, :, 256:512, 0:256], eg01[:, :, 256:512, 256:512],
    ], dim=0)
    ort, std = ogretmen_istatistikleri(ogretmen, imagenet_normalle(karolar_eg), parca=32)

    ogr = _ogrenci_egit_tek(ogretmen, ort, std, PDNKucuk(), eg01, adim, tohum=42, karo_512=True)

    @torch.no_grad()
    def skorla_512_liste(imgs512: list[np.ndarray]) -> list[float]:
        skorlar = []
        for g in imgs512:
            t512 = imagenet_normalle(torch.from_numpy(g).permute(2, 0, 1)[None].float().to(cihaz) / 255.0)
            k4 = torch.cat([
                t512[:, :, 0:256, 0:256], t512[:, :, 0:256, 256:512],
                t512[:, :, 256:512, 0:256], t512[:, :, 256:512, 256:512],
            ], dim=0)
            t = (ogretmen(k4) - ort[None, :, None, None]) / std[None, :, None, None]
            h4 = ((t - ogr(k4)) ** 2).mean(dim=1).cpu().numpy()
            skorlar.append(float(h4.max()))
        return skorlar

    dg_sk = skorla_512_liste(dg512)
    ts_sk = skorla_512_liste(ts512)
    esik = float(max(dg_sk))
    y_t = np.asarray(ts_lbl, dtype=np.int32)
    y_s = np.asarray(ts_sk, dtype=np.float64)
    auc = auroc(y_t, y_s)
    em = esik_metrikleri(y_t, y_s, esik)
    torch.save(ogr.state_dict(), cikti / "ogrenci_v5_karo512.pth")
    torch.save({"ort": ort.cpu(), "std": std.cpu()}, cikti / "ogretmen_v5_karo512_ist.pt")
    print(f"  [SAHI-Edge 512×512 Karo] AUROC={auc:.4f} (v4 önce: 0.9005) | F1={em['f1']:.4f}", flush=True)
    return {"auroc": round(auc, 4), "f1": round(em["f1"], 4), "v4_onceki_auroc": 0.9005, "esik": esik}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--veri-kok", type=Path, required=True, help="MVTec kategorilerini içeren klasör (carpet/, tile/, ...)")
    p.add_argument("--cikti", type=Path, required=True)
    p.add_argument("--epoch-ae", type=int, default=250)
    p.add_argument("--adim-odd", type=int, default=20000)
    p.add_argument("--adim-karo", type=int, default=18000)
    a = p.parse_args()

    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.cikti.mkdir(parents=True, exist_ok=True)
    print(f"[v5 Colab Hattı] cihaz={cihaz} ({torch.cuda.get_device_name(0) if cihaz.type == 'cuda' else 'cpu'})", flush=True)

    eg, dg, ts_imgs, ts_lbl = mvtec_kategori_yukle(a.veri_kok, "carpet", 256)
    eg_np, dg_np = np.stack(eg), np.stack(dg)

    # 0) 256-bit dHash sızıntı denetimi + OOD kapısı kalibrasyonu (yalnız sağlam 280 kare!)
    dhash_rapor = dhash_sizinti_denetle(eg + dg, ts_imgs)
    ood = SahneOodKapisi()
    ood_ozet = ood.fit(eg + dg)
    ood.kaydet(a.cikti / "ood_kapisi.json")
    print(f"  [dHash & OOD] {dhash_rapor} | OOD kalibrasyon={ood_ozet['ornek_sayisi']} kare", flush=True)

    rapor = {
        "cihaz": str(cihaz),
        "dhash_carpet": dhash_rapor,
        "ood_kalibrasyon": {"ornek": ood_ozet["ornek_sayisi"], "esik_uyari": ood_ozet["esik_uyari"], "esik_ood": ood_ozet["esik_ood"]},
        "fewshot_64d": gorev_fewshot_embedder(a.veri_kok, a.cikti, cihaz),
        "ae_v5": gorev_tek_alt_grafik_ae(eg_np, dg_np, a.cikti, cihaz, epoch=a.epoch_ae),
        "odd_kernel_soup": gorev_tek_cekirdek_pdn_soup(eg_np, dg_np, ts_imgs, ts_lbl, a.cikti, cihaz, adim=a.adim_odd),
        "sahi_karo_512": gorev_karo_512_sahi(a.veri_kok, a.cikti, cihaz, adim=a.adim_karo),
    }
    (a.cikti / "v5_colab_sonuclar.json").write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(rapor, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
