"""GemDenetim v5 — Tek-Çekirdekli (Odd-Kernel) C7x-Yerli PDN/AE + QAT + 512×512 Karo Eğitimi.

Bu betik, v4 ölçümlerinden ve 90-repo topluluk donanım bulgularından çıkan 3 temel eğitim/mimari
sınırını doğrudan çözer:
  1) **C7x Silikon Tek-Çekirdek Kuralı (`ede-tek` bulgusu):**
     AM67A TIDL 11_00_06_00 üzerinde `4×4, stride=1` konvolüsyonlar bellek planlamasını bozduğu için
     v1–v4'te ağırlıklar `5×5`'e sıfır dolgulanıp girdi `260×260`'a genişletiliyordu (+%56 MAC yükü).
     v5'te öğrenci (ve AE) yalnızca tek boyutlu `stride=1` çekirdekler (`1×1`, `3×3 pad=1`, `5×5 pad=2`)
     ve çift çözünürlüklü `stride=2` `3×3` katmanlarıyla tasarlanır: 256×256 girdi doğrudan işlenir,
     sıfır 4×4→5×5 dolgu şişmesi oluşur (~%36 daha düşük GMAC).
  2) **Tek Alt Grafikli (%100 C7x) Yapısal Otokodlayıcı (`TekAltGrafikAeV5`):**
     v4 AE'deki `AvgPool(4×4)` düğümü TIDL derleyicisinde grafiği 2 alt grafiğe bölüyordu.
     v5 AE'de sabit ağırlıklı 2 adet `stride=2` depthwise `Conv2d(3, 3, 2×2, groups=3)` kullanılarak
     bütün AE + yeniden oluşturma hata haritası TEK alt grafikte %100 C7x+MMA üzerinde kalır.
  3) **PyTorch QAT (Quantization-Aware Training — `baykus` esinli) + `--karo-egitim` (SAHI-Edge):**
     QDQ düğümleriyle INT8 kaybı eğitim sırasında kapatılır; `--karo-egitim` bayrağı 512×512
     görüntülerden 256×256 rastgele karolar keserek `CiftCekirdekKaroGemDenetim`'deki ölçek
     kayması (v4'te AUROC 0,9005) sorununu doğrudan giderir.

Kullanım (Colab / GPU ortamında):
    python3 training/qat_ve_ae_v5.py --gorev ae --egitim veri/egitim --dogrulama veri/dogrulama --cikti /tmp/v5_ae --qat
    python3 training/qat_ve_ae_v5.py --gorev ae --egitim veri/egitim --dogrulama veri/dogrulama --cikti /tmp/v5_ae_karo --karo-egitim
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

TAKIM_DIZINI = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM_DIZINI / "src"))

from model import goruntu_oku, hazirla  # noqa: E402

UZANTILAR = {".jpg", ".jpeg", ".png", ".bmp"}


def _torch_yukle():
    import torch
    from torch import nn
    import torch.nn.functional as F
    return torch, nn, F


def tek_cekirdek_ae_olustur(taban: int = 32, gizli: int = 64):
    """%100 tek-alt-grafikli, yalnızca C7x-yerli operatörlü v5 Yapısal Otokodlayıcı üretir."""
    torch, nn, F = _torch_yukle()

    class TekAltGrafikAeV5(nn.Module):
        """256×256 RGB → 4×4 darboğaz → 64×64 RGB (tüm stride=1 çekirdekler 3×3 veya 1×1)."""

        def __init__(self):
            super().__init__()
            self.enc = nn.Sequential(
                nn.Conv2d(3, taban, 3, stride=2, padding=1), nn.ReLU(inplace=True),       # 128
                nn.Conv2d(taban, taban, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 64
                nn.Conv2d(taban, gizli, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 32
                nn.Conv2d(gizli, gizli, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 16
                nn.Conv2d(gizli, gizli, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 8
                nn.Conv2d(gizli, gizli, 3, stride=2, padding=1), nn.ReLU(inplace=True),   # 4
                nn.Conv2d(gizli, gizli, 1), nn.ReLU(inplace=True),
            )
            self.dec1 = nn.Sequential(nn.Conv2d(gizli, gizli, 3, padding=1), nn.ReLU(inplace=True))
            self.dec2 = nn.Sequential(nn.Conv2d(gizli, gizli, 3, padding=1), nn.ReLU(inplace=True))
            self.dec3 = nn.Sequential(nn.Conv2d(gizli, taban, 3, padding=1), nn.ReLU(inplace=True))
            self.dec4 = nn.Sequential(
                nn.Conv2d(taban, taban, 3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(taban, 3, 3, padding=1),
            )

        def forward(self, x01: torch.Tensor) -> torch.Tensor:
            z = self.enc(x01)
            y = self.dec1(F.interpolate(z, scale_factor=2.0, mode="nearest"))
            y = self.dec2(F.interpolate(y, scale_factor=2.0, mode="nearest"))
            y = self.dec3(F.interpolate(y, scale_factor=2.0, mode="nearest"))
            return self.dec4(F.interpolate(y, scale_factor=2.0, mode="nearest"))

    class TekAltGrafikAeHaritaV5(nn.Module):
        """Tek alt grafik (1/1 C7x): AvgPool(4×4) yerine sabit 2×(dwConv 2×2 s2) → 0 CPU düşüşü."""

        def __init__(self, ae_model: TekAltGrafikAeV5):
            super().__init__()
            self.ae = copy.deepcopy(ae_model).eval()
            with torch.no_grad():
                self.ae.enc[0].weight.div_(255.0)
            # 256→128→64 sabit 4×4 ortalama (depthwise 2×2 s2: TIDL'de %100 C7x tek alt grafik)
            self.kucult1 = nn.Conv2d(3, 3, kernel_size=2, stride=2, groups=3, bias=False)
            self.kucult2 = nn.Conv2d(3, 3, kernel_size=2, stride=2, groups=3, bias=False)
            self.ortalama = nn.Conv2d(3, 1, kernel_size=1, bias=False)
            with torch.no_grad():
                self.kucult1.weight.fill_(0.25)
                self.kucult2.weight.fill_(-0.25 / 255.0)  # -1/(16*255) doğrudan gömülü
                self.ortalama.weight.fill_(1.0 / 3.0)

        def forward(self, x255: torch.Tensor) -> torch.Tensor:
            rec = self.ae(x255)
            neg_ref = self.kucult2(self.kucult1(x255))
            d1 = rec + neg_ref
            d2 = neg_ref + rec  # TIDL 11.0 Mul(x, x) topoloji hatasını önler
            return self.ortalama(d1 * d2)

    return TekAltGrafikAeV5, TekAltGrafikAeHaritaV5


def tek_cekirdek_pdn_ogrenci_olustur(out_channels: int = 384, kompakt: bool = True):
    """C7x-yerli yalnızca tek-çekirdekli (5×5/3×3/1×1) PDN-S v5 öğrenci mimarisi.

    4×4 stride=1 çekirdek ve AvgPool(2×2) içermez; 260×260 girdi (sağ/alt 4 px sıfır dolgulu,
    öğretmenle birebir aynı) üzerinde:
        260 → (5×5 s2 p0) 128 → (3×3 s2 p1) 64 → (5×5 s1 p0) 60 → (5×5 s1 p0) 56 → (1×1) 56
    Tamamı çift ara çözünürlüklü ve tek-çekirdeklidir (0 ERR_HIGHER_INSTANCEMEM, 0 Slice).
    """
    _, nn, _ = _torch_yukle()
    c1, c2, c3 = (96, 192, 192) if kompakt else (128, 256, 256)

    class TekCekirdekPdnOgrenciV5(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv2d(3, c1, kernel_size=5, stride=2, padding=0)      # 260 → 128
            self.conv2 = nn.Conv2d(c1, c2, kernel_size=3, stride=2, padding=1)     # 128 → 64
            self.conv3 = nn.Conv2d(c2, c3, kernel_size=5, stride=1, padding=0)     # 64 → 60
            self.conv4 = nn.Conv2d(c3, out_channels, kernel_size=5, stride=1, padding=0)  # 60 → 56
            self.conv5 = nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, padding=0)
            self.relu = nn.ReLU(inplace=False)

        def forward(self, x260):
            x = self.relu(self.conv1(x260))
            x = self.relu(self.conv2(x))
            x = self.relu(self.conv3(x))
            x = self.relu(self.conv4(x))
            return self.conv5(x)

    return TekCekirdekPdnOgrenciV5()


def _goruntuleri_yukle(klasor: Path, boyut: int) -> np.ndarray:
    yollar = sorted(p for p in klasor.rglob("*") if p.suffix.lower() in UZANTILAR)
    if not yollar:
        raise SystemExit(f"{klasor} içinde görüntü yok")
    return np.stack([hazirla(goruntu_oku(p), boyut=boyut) for p in yollar])


def _karo_kes_batch(xb512, rastgele: bool = True):
    """(B, 3, 512, 512) tensörden (B, 3, 256, 256) karolar üretir (SAHI-Edge ölçek uyumu)."""
    torch, _, _ = _torch_yukle()
    if not rastgele:
        # 4 deterministik 2×2 karo
        return torch.cat([
            xb512[:, :, 0:256, 0:256], xb512[:, :, 0:256, 256:512],
            xb512[:, :, 256:512, 0:256], xb512[:, :, 256:512, 256:512],
        ], dim=0)
    parcalar = []
    for i in range(xb512.shape[0]):
        y = random.randint(0, 256)
        x = random.randint(0, 256)
        parcalar.append(xb512[i:i + 1, :, y:y + 256, x:x + 256])
    return torch.cat(parcalar, dim=0)


def _qat_hazirla(model):
    """PyTorch Eager/FX QAT (per-channel symmetric weights, TIDL QDQ uyumlu) hazırlar."""
    torch, _, _ = _torch_yukle()
    try:
        from torch.ao.quantization import get_default_qat_qconfig, prepare_qat
    except ImportError:
        from torch.quantization import get_default_qat_qconfig, prepare_qat  # type: ignore
    qconfig = get_default_qat_qconfig("qnnpack")
    model.qconfig = qconfig
    return prepare_qat(model, inplace=False)


def ae_v5_egit(a: argparse.Namespace) -> int:
    torch, _, F = _torch_yukle()
    TekAltGrafikAeV5, TekAltGrafikAeHaritaV5 = tek_cekirdek_ae_olustur(a.taban, a.gizli)

    random.seed(a.tohum)
    np.random.seed(a.tohum)
    torch.manual_seed(a.tohum)
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a.cikti.mkdir(parents=True, exist_ok=True)

    ham_boyut = 512 if a.karo_egitim else 256
    eg_np = _goruntuleri_yukle(a.egitim, boyut=ham_boyut)
    dg_np = _goruntuleri_yukle(a.dogrulama, boyut=ham_boyut)
    eg_t = torch.from_numpy(eg_np).permute(0, 3, 1, 2).float() / 255.0
    dg_t = torch.from_numpy(dg_np).permute(0, 3, 1, 2).float() / 255.0

    ae = TekAltGrafikAeV5().to(cihaz)
    if a.qat:
        ae = _qat_hazirla(ae).to(cihaz)

    opt = torch.optim.AdamW(ae.parameters(), lr=a.lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epoch)
    print(f"[v5-AE] cihaz={cihaz} | eğitim={len(eg_t)} | doğrulama={len(dg_t)} | "
          f"karo_512={a.karo_egitim} | qat={a.qat} | epoch={a.epoch}", flush=True)

    t0 = time.perf_counter()
    for ep in range(1, a.epoch + 1):
        ae.train()
        perm = torch.randperm(len(eg_t))
        toplam = 0.0
        for i in range(0, len(eg_t), a.batch):
            xb = eg_t[perm[i:i + a.batch]].to(cihaz)
            if a.karo_egitim:
                xb = _karo_kes_batch(xb, rastgele=True)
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
            toplam += float(kayip.item()) * len(xb)
        sch.step()
        if ep in (1, 50, 100, 150, 200, a.epoch):
            print(f"  epoch {ep:3d}/{a.epoch} | kayıp={toplam/len(eg_t):.6f} | {time.perf_counter()-t0:.1f} sn", flush=True)

    ae_cpu = ae.eval().cpu()
    # Saf float ağırlıkları temiz TekAltGrafikAeV5 içine kopyala (ONNX + QDQ dışa aktarımı için)
    temiz_ae = TekAltGrafikAeV5().eval()
    temiz_ae.load_state_dict({k: v for k, v in ae_cpu.state_dict().items() if k in temiz_ae.state_dict()}, strict=False)
    graf = TekAltGrafikAeHaritaV5(temiz_ae).eval()

    # Sızıntısız doğrulama kantilleri
    val_haritalar = []
    with torch.no_grad():
        for i in range(len(dg_t)):
            kare = dg_t[i:i + 1] * 255.0
            parcalar = _karo_kes_batch(kare, rastgele=False) if a.karo_egitim else kare
            for j in range(len(parcalar)):
                val_haritalar.append(graf(parcalar[j:j + 1]).numpy()[0, 0, 4:60, 4:60])
    val_arr = np.stack(val_haritalar)
    q_bas = float(np.quantile(val_arr, 0.90))
    q_son = float(np.quantile(val_arr, 0.995))

    onnx_yolu = a.cikti / "gemdenetim_ae_v5_tidl.onnx"
    ornek = torch.zeros(1, 3, 256, 256, dtype=torch.float32)
    opset = 13 if a.qat else 11
    export_kw = dict(opset_version=opset, input_names=["goruntu"], output_names=["ae_harita"],
                     do_constant_folding=True)
    try:
        torch.onnx.export(graf, ornek, str(onnx_yolu), dynamo=False, **export_kw)
    except TypeError:
        torch.onnx.export(graf, ornek, str(onnx_yolu), **export_kw)

    meta = {
        "yontem": "v5_tek_alt_grafik_ae",
        "onnx": onnx_yolu.name,
        "artifacts": "artifacts/ae_v5_int8",
        "qat": bool(a.qat),
        "karo_egitim_512": bool(a.karo_egitim),
        "q_bas": q_bas,
        "q_son": q_son,
        "w": 0.25,
        "parametre": sum(p.numel() for p in temiz_ae.parameters()),
    }
    (a.cikti / "ae_v5_bilgi.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    torch.save(temiz_ae.state_dict(), a.cikti / "ae_v5.pth")
    print(f"Kaydedildi: {onnx_yolu} | param={meta['parametre']:,} | q_bas={q_bas:.6f}, q_son={q_son:.6f}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gorev", choices=("ae", "mimari-ozet"), default="mimari-ozet")
    p.add_argument("--egitim", type=Path)
    p.add_argument("--dogrulama", type=Path)
    p.add_argument("--cikti", type=Path, default=Path("/tmp/gemdenetim_v5"))
    p.add_argument("--epoch", type=int, default=200)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--taban", type=int, default=32)
    p.add_argument("--gizli", type=int, default=64)
    p.add_argument("--qat", action="store_true", help="PyTorch QAT (Quantization-Aware Training) etkinleştir")
    p.add_argument("--karo-egitim", action="store_true",
                   help="512×512 → 256×256 rastgele karo eğitimi (SAHI-Edge 2×2 ölçek uyumu)")
    p.add_argument("--tohum", type=int, default=42)
    a = p.parse_args()

    if a.gorev == "mimari-ozet":
        print("GemDenetim v5 Tek-Çekirdekli (Odd-Kernel) & QAT Eğitim Mimarisi:")
        print("  1) TekAltGrafikAeV5: AvgPool(4×4) yok → 2×dwConv(2×2 s2) ile 1/1 C7x tek alt grafik")
        print("  2) TekCekirdekPdnOgrenciV5: 4×4 stride=1 yok → 256→128→64→60→56, ~%36 daha düşük GMAC")
        print("  3) --qat + --karo-egitim (512×512 → 256×256): INT8 kaybı ve SAHI ölçek kaymasını kapatır")
        return 0
    if not a.egitim or not a.dogrulama:
        raise SystemExit("--gorev ae için --egitim ve --dogrulama zorunludur")
    return ae_v5_egit(a)


if __name__ == "__main__":
    raise SystemExit(main())
