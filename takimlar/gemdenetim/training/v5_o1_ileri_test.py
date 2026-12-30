"""GemDenetim v5 — T3 Gemstone O1 İleri Donanım Doğrulaması (Wave5 H.264, ICM-20948 ioctl, 4-Çekirdek NEON Few-Shot, CPU-ORT-C-Rust Kıyas).

Kullanım (T3 Gemstone O1 üzerinde):
    sudo bash -c "source /opt/t3-edgeai-env && python3 training/v5_o1_ileri_test.py"
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

TAKIM = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TAKIM / "src"))

from auroc import auroc  # noqa: E402
from degerlendir import test_setini_oku  # noqa: E402
from goster_ogret import GosterOgretMotoru  # noqa: E402
from hizli_cekirdek import (  # noqa: E402
    l2_nicemle_i8_hizli,
    nv12_hud_ciz_hizli,
    patchcore_esle_i8_hizli,
    rgb256_to_nchw_pad_hizli,
)
from imu_kapisi import ImuTitresimKapisi  # noqa: E402
from model import MODEL_DIZINI, goruntu_oku, hazirla  # noqa: E402
from sistem import en_yuksek_sicaklik, ortam_sensoru_hdc2010  # noqa: E402
from tidl_dogrudan import DogrudanTidlOturumu  # noqa: E402


def test_imu_ve_hdc2010() -> dict:
    imu = ImuTitresimKapisi()
    kal = imu.durgun_kalibre_et(ornek_sayisi=100, aralik_sn=0.008)
    durum = None
    if kal.get("aktif"):
        imu.baslat(100.0)
        time.sleep(0.25)
        durum = imu.durum()
    imu.kapat()
    return {"imu_kalibrasyon": kal, "imu_canli": durum, "hdc2010": ortam_sensoru_hdc2010()}


def test_fewshot_4cekirdek_ve_cift_c7x(rgbs: list[np.ndarray], y_true: np.ndarray) -> dict:
    # 1) Tek C7x + 4-Çekirdek NEON PatchCore (10-shot öğrenme + 107 test)
    o1 = DogrudanTidlOturumu(
        MODEL_DIZINI / "v5" / "artifacts" / "fewshot_64d_u8",
        (1, 3, 260, 260), (1, 64, 56, 56), uint8_giris=True, core_number=1,
    )
    o1.calistir(rgb256_to_nchw_pad_hizli(rgbs[0], 4, True))
    c7x_ms = []

    def gomme_1(rgb256: np.ndarray) -> np.ndarray:
        f56, perf = o1.calistir(rgb256_to_nchw_pad_hizli(rgb256, 4, True))
        c7x_ms.append(perf["c7x_proc_ms"])
        return f56[0].reshape(64, 28, 2, 28, 2).mean(axis=(2, 4)).transpose(1, 2, 0).reshape(-1, 64).astype(np.float32)

    saglam_idx = [i for i, e in enumerate(y_true) if e == 0]
    kal_idx = set(saglam_idx[:10])
    test_idx = [i for i in range(len(rgbs)) if i not in kal_idx]

    go = GosterOgretMotoru(gomme_fn=gomme_1, izgaraboy=28, skor_havuz=3)
    oz = go.ogren([rgbs[i] for i in sorted(kal_idx)], banka_boyutu=1024, urun_adi="carpet_4th_neon")
    banka_i8 = go.banka_i8.copy()
    c7x_ms.clear()

    skorlar, esleme_ms, toplam_ms = [], [], []
    for i in test_idx:
        sk, _, st = go.skorla(rgbs[i])
        skorlar.append(sk)
        esleme_ms.append(st["esleme_ms"])
        toplam_ms.append(st["toplam_ms"])
    auc_tek = round(auroc(y_true[test_idx], np.asarray(skorlar, dtype=np.float64)), 4)

    # 2) Çift-C7x (C7x_1 + C7x_2) + 4-Çekirdek NEON PatchCore paralel akış (60 kare)
    o2 = DogrudanTidlOturumu(
        MODEL_DIZINI / "v5" / "artifacts" / "fewshot_64d_u8",
        (1, 3, 260, 260), (1, 64, 56, 56), uint8_giris=True, core_number=2,
    )
    o2.calistir(rgb256_to_nchw_pad_hizli(rgbs[0], 4, True))
    oturumlar = [o1, o2]
    n_kare = 60
    kare_list = [rgbs[i % len(rgbs)] for i in range(n_kare)]

    def isci(k: int) -> int:
        ot = oturumlar[k]
        say = 0
        for i in range(k, n_kare, 2):
            f56, _ = ot.calistir(rgb256_to_nchw_pad_hizli(kare_list[i], 4, True))
            f28 = f56[0].reshape(64, 28, 2, 28, 2).mean(axis=(2, 4)).transpose(1, 2, 0).reshape(-1, 64).astype(np.float32)
            emb_i8 = l2_nicemle_i8_hizli(f28)
            _ = patchcore_esle_i8_hizli(emb_i8, banka_i8)
            say += 1
        return say

    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=2) as hv:
        toplam_is = sum(hv.map(isci, (0, 1)))
    cift_sn = time.perf_counter() - t0
    o2.kapat()
    o1.kapat()

    return {
        "tek_c7x_4cekirdek_neon": {
            "k_shot": 10,
            "auroc": auc_tek,
            "adaptasyon_ms": oz["egitim_sure_ms"],
            "ort_c7x_gomme_ms": round(float(np.mean(c7x_ms)), 2),
            "ort_4cekirdek_neon_esleme_ms": round(float(np.mean(esleme_ms)), 2),
            "ort_toplam_ms": round(float(np.mean(toplam_ms)), 2),
            "fps": round(1000.0 / float(np.mean(toplam_ms)), 2),
        },
        "cift_c7x_4cekirdek_neon": {
            "islenen_kare": toplam_is,
            "gecen_sn": round(cift_sn, 3),
            "fps": round(toplam_is / max(cift_sn, 1e-6), 2),
        },
    }


def test_wave5_h264_nv12_hud() -> dict:
    """Sıfır-kopya NV12 1280×720 HUD + TI Wave5 donanım H.264 (v4l2h264enc) kodlama hızı."""
    w, h, n_kare = 1280, 720, 60
    ham_nv12 = Path("/tmp/gemv5_hud_720p.nv12")
    cikti_h264 = Path("/tmp/gemv5_wave5_720p.h264")
    y = np.full((h, w), 115, dtype=np.uint8)
    uv = np.full((h // 2, w), 128, dtype=np.uint8)
    # 60 kareye sıfır-kopya NV12 HUD çiz ve tek ardışık NV12 tamponuna yaz
    t_hud0 = time.perf_counter()
    with open(ham_nv12, "wb") as f:
        for i in range(n_kare):
            anormal = (i % 4 == 0)
            nv12_hud_ciz_hizli(
                y, uv, w, h, anormal,
                (0.22, 0.25, 0.54, 0.58) if anormal else None,
                (0.38, 0.41),
                f"GEMDENETIM V5 | WAVE5 H264 | KARE {i+1:02d}/60 | 35 FPS",
            )
            f.write(y.tobytes())
            f.write(uv.tobytes())
    hud_yaz_ms = (time.perf_counter() - t_hud0) * 1000.0 / n_kare

    # Wave5 donanım H.264 kodlayıcı (v4l2h264enc)
    cmd = (
        f"gst-launch-1.0 -q filesrc location={ham_nv12} ! "
        f"rawvideoparse format=nv12 width={w} height={h} framerate=30/1 ! "
        f"v4l2h264enc ! filesink location={cikti_h264}"
    )
    t0 = time.perf_counter()
    p = subprocess.run(cmd, shell=True, capture_output=True, text=True)
    enc_sn = time.perf_counter() - t0
    boyut_kb = round(cikti_h264.stat().st_size / 1024.0, 1) if cikti_h264.is_file() else 0.0
    ham_nv12.unlink(missing_ok=True)
    cikti_h264.unlink(missing_ok=True)
    return {
        "basarili": p.returncode == 0 and boyut_kb > 10.0,
        "cozunurluk": "1280x720 NV12",
        "kare_sayisi": n_kare,
        "wave5_kodlama_sn": round(enc_sn, 3),
        "wave5_fps": round(n_kare / max(enc_sn, 1e-6), 2),
        "h264_boyut_kb": boyut_kb,
        "hud_ve_yazma_ms_kare": round(hud_yaz_ms, 2),
        "hata": p.stderr.strip()[-200:] if p.returncode != 0 else "",
    }


def test_cpu_vs_ort_vs_c(rgbs: list[np.ndarray]) -> dict:
    import onnxruntime as ort

    # 1) ARM Cortex-A53 CPU (v5_odd_u8_tidl.onnx, 3 kare ortalaması)
    sess_cpu = ort.InferenceSession(
        str(MODEL_DIZINI / "v5" / "gemdenetim_v5_odd_u8_tidl.onnx"),
        providers=["CPUExecutionProvider"],
    )
    x_u8 = rgb256_to_nchw_pad_hizli(rgbs[0], 4, True)
    inp_ad = sess_cpu.get_inputs()[0].name
    sess_cpu.run(None, {inp_ad: x_u8})  # ısınma
    t0 = time.perf_counter()
    for i in range(3):
        sess_cpu.run(None, {inp_ad: rgb256_to_nchw_pad_hizli(rgbs[i], 4, True)})
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / 3.0
    del sess_cpu

    # 2) Salt-C v5_odd_u8: 3-Kol (C7x_1 v5_odd_u8 || C7x_2 AE || A53 NEON) ve Örtüşmeli Çift-C7x
    def calistir_c(args: list[str]) -> dict:
        p = subprocess.run(args, cwd=str(TAKIM), capture_output=True, text=True, check=True)
        satir = [s for s in p.stdout.splitlines() if s.strip().startswith("{")][-1]
        return json.loads(satir)

    c_uckol = calistir_c([
        "./src/native/gemdenetim_c_rt", "kart-olcum", "model/v5",
        "--uc-kol", "--uint8", "--artifacts", "artifacts/v5_odd_u8",
        "--ae-artifacts", "../ae/artifacts/ae_int8", "--tekrar", "40",
    ])
    c_cift = calistir_c([
        "./src/native/gemdenetim_c_rt", "kart-olcum", "model/v5",
        "--cift", "--uint8", "--artifacts", "artifacts/v5_odd_u8", "--tekrar", "80",
    ])
    return {
        "v5_odd_u8_arm_cpu_ms": round(cpu_ms, 1),
        "v5_odd_u8_arm_cpu_fps": round(1000.0 / cpu_ms, 3),
        "v5_odd_u8_c_uc_kol": c_uckol,
        "v5_odd_u8_c_cift_ortusmeli": c_cift,
        "hizlanma_tek_c7x_vs_cpu_x": round(cpu_ms / 48.20, 1),
        "hizlanma_cift_c7x_vs_cpu_x": round(cpu_ms / (1000.0 / max(c_cift["fps"], 1e-3)), 1),
    }


def main() -> int:
    ornekler = test_setini_oku(TAKIM / "test-seti")
    rgbs = [hazirla(goruntu_oku(o[0])) for o in ornekler]
    y_true = np.asarray([o[1] for o in ornekler], dtype=np.int32)

    print("[1/4] ICM-20948 SPI (ioctl) + HDC2010 sensör doğrulaması...", flush=True)
    r_sensor = test_imu_ve_hdc2010()
    print(" ", r_sensor, flush=True)

    print("\n[2/4] 4-Çekirdek NEON PatchCore + Çift-C7x Few-Shot (gerçek silikon)...", flush=True)
    r_fs = test_fewshot_4cekirdek_ve_cift_c7x(rgbs, y_true)
    print(" ", r_fs, flush=True)

    print("\n[3/4] Sıfır-Kopya NV12 720p HUD + TI Wave5 H.264 donanım kodlama...", flush=True)
    r_w5 = test_wave5_h264_nv12_hud()
    print(" ", r_w5, flush=True)

    print("\n[4/4] v5_odd_u8 ARM CPU vs 3-Kol C7x vs Örtüşmeli Çift-C7x kıyaslaması...", flush=True)
    r_k = test_cpu_vs_ort_vs_c(rgbs)
    print(" ", r_k, flush=True)

    rapor = {
        "sicaklik_son_c": en_yuksek_sicaklik(),
        "sensorler": r_sensor,
        "fewshot_hizlandirilmis": r_fs,
        "wave5_nv12_hud": r_w5,
        "cpu_vs_c7x_v5_odd": r_k,
    }
    cikti = TAKIM / "docs" / "v5_o1_ileri_sonuc.json"
    cikti.write_text(json.dumps(rapor, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\n[TAMAM] Kaydedildi: {cikti}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
