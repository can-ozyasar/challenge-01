"""GemDenetim v5 — C99 / ARM NEON yerel hızlandırıcı çekirdek (ctypes köprüsü + NumPy yedekli).

`src/native/libgem_hizli.so` derlenmişse CIE-Lab renk kolu, HWC→NCHW+pad dönüşümü, NV12→RGB256
kamera dönüşümü, AE MSE haritası ve tek geçişli harita birleştirme/skorlama doğrudan C/NEON
katmanında yürütülür; aksi hâlde sıfır hata ile `src/model.py` içindeki saf NumPy yoluna düşülür.
"""

from __future__ import annotations

import ctypes
from pathlib import Path

import numpy as np

from model import (
    HARITA_BOYUTU,
    HARITA_KENAR,
    harita_skoru,
    haritayi_normalle,
    kusur_ozeti,
    renk_ozellik_56,
    renk_sapma_haritasi,
    tensore_cevir,
)

_LIB_YOLU = Path(__file__).resolve().parent / "native" / "libgem_hizli.so"
_U8_PTR = ctypes.POINTER(ctypes.c_uint8)
_I8_PTR = ctypes.POINTER(ctypes.c_int8)
_F32_PTR = ctypes.POINTER(ctypes.c_float)


def _kutuphaneyi_yukle() -> ctypes.CDLL | None:
    if not _LIB_YOLU.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_YOLU))
    except OSError:
        return None

    lib.gem_hizli_mimari.argtypes = []
    lib.gem_hizli_mimari.restype = ctypes.c_char_p

    lib.gem_renk_ozellik_56.argtypes = [_U8_PTR, ctypes.c_int, _F32_PTR]
    lib.gem_renk_ozellik_56.restype = ctypes.c_int

    lib.gem_renk_mahalanobis_56.argtypes = [
        _U8_PTR, _F32_PTR, ctypes.c_float, ctypes.c_float, ctypes.c_int, _F32_PTR
    ]
    lib.gem_renk_mahalanobis_56.restype = ctypes.c_int

    lib.gem_rgb256_to_nchw_pad_u8.argtypes = [_U8_PTR, ctypes.c_int, _U8_PTR]
    lib.gem_rgb256_to_nchw_pad_u8.restype = ctypes.c_int

    lib.gem_rgb256_to_nchw_pad_f32.argtypes = [_U8_PTR, ctypes.c_int, _F32_PTR]
    lib.gem_rgb256_to_nchw_pad_f32.restype = ctypes.c_int

    lib.gem_nv12_kare_rgb256.argtypes = [_U8_PTR, _U8_PTR, ctypes.c_int, ctypes.c_int, _U8_PTR]
    lib.gem_nv12_kare_rgb256.restype = ctypes.c_int

    lib.gem_ae_mse_56.argtypes = [_U8_PTR, _F32_PTR, ctypes.c_float, ctypes.c_float, _F32_PTR]
    lib.gem_ae_mse_56.restype = ctypes.c_int

    lib.gem_birlestir_ve_skorla.argtypes = [
        _F32_PTR, ctypes.c_float, ctypes.c_float,
        _F32_PTR, ctypes.c_float,
        _F32_PTR, ctypes.c_float,
        ctypes.c_int, ctypes.c_float,
        _F32_PTR, _F32_PTR,
    ]
    lib.gem_birlestir_ve_skorla.restype = ctypes.c_int

    lib.gem_l2_nicemle_i8.argtypes = [_F32_PTR, ctypes.c_int, ctypes.c_int, _I8_PTR]
    lib.gem_l2_nicemle_i8.restype = ctypes.c_int

    lib.gem_patchcore_esle_i8.argtypes = [
        _I8_PTR, ctypes.c_int, _I8_PTR, ctypes.c_int, ctypes.c_int, _F32_PTR
    ]
    lib.gem_patchcore_esle_i8.restype = ctypes.c_int

    lib.gem_nv12_hud_ciz.argtypes = [
        _U8_PTR, _U8_PTR, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        ctypes.c_float, ctypes.c_float, ctypes.c_char_p,
    ]
    lib.gem_nv12_hud_ciz.restype = ctypes.c_int
    return lib


_LIB = _kutuphaneyi_yukle()


def hizli_aktif() -> bool:
    return _LIB is not None


def hizli_mimari() -> str:
    if _LIB is None:
        return "numpy-yedek"
    return _LIB.gem_hizli_mimari().decode("ascii", errors="replace")


def renk_ozellik_56_hizli(rgb256: np.ndarray, ksize_64: int = 7) -> np.ndarray:
    """256×256 RGB → (56, 56, 3) float32 görüntüye göreli CIE-Lab özellik haritası."""
    if _LIB is None:
        return renk_ozellik_56(rgb256, ksize_64)
    girdi = np.ascontiguousarray(rgb256, dtype=np.uint8)
    assert girdi.shape == (256, 256, 3), girdi.shape
    cikti = np.empty((HARITA_BOYUTU, HARITA_BOYUTU, 3), dtype=np.float32)
    rc = _LIB.gem_renk_ozellik_56(
        girdi.ctypes.data_as(_U8_PTR),
        int(ksize_64),
        cikti.ctypes.data_as(_F32_PTR),
    )
    if rc != 0:
        return renk_ozellik_56(girdi, ksize_64)
    return cikti


def renk_sapma_haritasi_hizli(
    rgb256: np.ndarray,
    inv_cov: np.ndarray,
    q_bas: float,
    q_son: float,
    ksize_64: int = 7,
) -> np.ndarray:
    """256×256 RGB → (56, 56) float32 normalize CIE-Lab Mahalanobis haritası."""
    if _LIB is None:
        return renk_sapma_haritasi(rgb256, inv_cov, q_bas, q_son, ksize_64)
    girdi = np.ascontiguousarray(rgb256, dtype=np.uint8)
    cov = np.ascontiguousarray(inv_cov, dtype=np.float32).reshape(9)
    cikti = np.empty((HARITA_BOYUTU, HARITA_BOYUTU), dtype=np.float32)
    rc = _LIB.gem_renk_mahalanobis_56(
        girdi.ctypes.data_as(_U8_PTR),
        cov.ctypes.data_as(_F32_PTR),
        ctypes.c_float(q_bas),
        ctypes.c_float(q_son),
        int(ksize_64),
        cikti.ctypes.data_as(_F32_PTR),
    )
    if rc != 0:
        return renk_sapma_haritasi(girdi, inv_cov, q_bas, q_son, ksize_64)
    return cikti


def rgb256_to_nchw_pad_hizli(rgb256: np.ndarray, pad_ek: int = 0, uint8_mod: bool = False) -> np.ndarray:
    """(256,256,3) uint8 → (1, 3, 256+pad_ek, 256+pad_ek) tek geçişte NCHW + sağ/alt sıfır dolgu."""
    girdi = np.ascontiguousarray(rgb256, dtype=np.uint8)
    assert girdi.shape == (256, 256, 3), girdi.shape
    hedef = 256 + int(pad_ek)
    if _LIB is None:
        t = tensore_cevir(girdi, uint8_mod=uint8_mod)
        if pad_ek > 0:
            t = np.ascontiguousarray(np.pad(t, ((0, 0), (0, 0), (0, pad_ek), (0, pad_ek)), mode="constant"))
        return t
    if uint8_mod:
        cikti = np.empty((1, 3, hedef, hedef), dtype=np.uint8)
        rc = _LIB.gem_rgb256_to_nchw_pad_u8(
            girdi.ctypes.data_as(_U8_PTR), int(pad_ek), cikti.ctypes.data_as(_U8_PTR)
        )
    else:
        cikti = np.empty((1, 3, hedef, hedef), dtype=np.float32)
        rc = _LIB.gem_rgb256_to_nchw_pad_f32(
            girdi.ctypes.data_as(_U8_PTR), int(pad_ek), cikti.ctypes.data_as(_F32_PTR)
        )
    if rc != 0:
        raise RuntimeError(f"gem_rgb256_to_nchw_pad hata kodu: {rc}")
    return cikti


def nv12_kare_rgb256_hizli(y_plane: np.ndarray, uv_plane: np.ndarray, src_w: int, src_h: int) -> np.ndarray:
    """OpenCV olmadan NV12 (ISP / CSI kamera) karesini ortadan kare kırpıp 256×256 RGB'ye çevirir."""
    y_c = np.ascontiguousarray(y_plane, dtype=np.uint8)
    uv_c = np.ascontiguousarray(uv_plane, dtype=np.uint8)
    if _LIB is not None:
        cikti = np.empty((256, 256, 3), dtype=np.uint8)
        rc = _LIB.gem_nv12_kare_rgb256(
            y_c.ctypes.data_as(_U8_PTR),
            uv_c.ctypes.data_as(_U8_PTR),
            int(src_w),
            int(src_h),
            cikti.ctypes.data_as(_U8_PTR),
        )
        if rc == 0:
            return cikti
    # Saf NumPy yedek (BT.601)
    side = min(src_w, src_h)
    x0, y0 = (src_w - side) // 2, (src_h - side) // 2
    ys = np.clip(y0 + ((np.arange(256, dtype=np.int64) * side + side // 2) // 256), 0, src_h - 1)
    xs = np.clip(x0 + ((np.arange(256, dtype=np.int64) * side + side // 2) // 256), 0, src_w - 1)
    y2d = y_c.reshape(src_h, src_w)[np.ix_(ys, xs)].astype(np.int32)
    uv2d = uv_c.reshape(src_h // 2, src_w)
    u = uv2d[np.ix_(ys >> 1, xs & ~1)].astype(np.int32) - 128
    v = uv2d[np.ix_(ys >> 1, (xs & ~1) + 1)].astype(np.int32) - 128
    r = np.clip(y2d + ((359 * v) >> 8), 0, 255)
    g = np.clip(y2d - ((88 * u + 183 * v) >> 8), 0, 255)
    b = np.clip(y2d + ((454 * u) >> 8), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def ae_mse_56_hizli(rgb256: np.ndarray, rec_nchw64: np.ndarray, q_bas: float, q_son: float) -> np.ndarray:
    """Doğrudan C7x_2 AE subgraph_0 çıktısından (1,3,64,64) → (56,56) normalize MSE haritası."""
    girdi = np.ascontiguousarray(rgb256, dtype=np.uint8)
    rec = np.ascontiguousarray(rec_nchw64, dtype=np.float32).reshape(3, 64, 64)
    if _LIB is not None:
        cikti = np.empty((HARITA_BOYUTU, HARITA_BOYUTU), dtype=np.float32)
        rc = _LIB.gem_ae_mse_56(
            girdi.ctypes.data_as(_U8_PTR),
            rec.ctypes.data_as(_F32_PTR),
            ctypes.c_float(q_bas),
            ctypes.c_float(q_son),
            cikti.ctypes.data_as(_F32_PTR),
        )
        if rc == 0:
            return cikti
    a = girdi.astype(np.float32) * np.float32(1.0 / (16.0 * 255.0))
    ref = a.reshape(64, 4, 64, 4, 3).sum(axis=(1, 3)).transpose(2, 0, 1)
    mse = np.mean((rec - ref) ** 2, axis=0)[4:60, 4:60]
    return haritayi_normalle(mse, q_bas, q_son)


def birlestir_ve_skorla_hizli(
    pdn_ham: np.ndarray,
    q_bas: float,
    q_son: float,
    renk_norm: np.ndarray | None = None,
    w_renk: float = 0.0,
    ae_norm: np.ndarray | None = None,
    w_ae: float = 0.0,
    havuz: int = 1,
    esik: float = 0.7,
) -> tuple[float, np.ndarray, dict]:
    """Tek geçişli PDN normalizasyonu + 3-kol füzyon + PatchCore k×k skor + kusur özeti."""
    pdn_c = np.ascontiguousarray(pdn_ham, dtype=np.float32).reshape(HARITA_BOYUTU, HARITA_BOYUTU)
    if _LIB is None:
        harita = haritayi_normalle(pdn_c, q_bas, q_son)
        if renk_norm is not None and w_renk != 0.0:
            harita = harita + np.float32(w_renk) * renk_norm
        if ae_norm is not None and w_ae != 0.0:
            harita = harita + np.float32(w_ae) * ae_norm
        return harita_skoru(harita, havuz), harita, kusur_ozeti(harita, esik)

    renk_c = np.ascontiguousarray(renk_norm, dtype=np.float32) if renk_norm is not None else None
    ae_c = np.ascontiguousarray(ae_norm, dtype=np.float32) if ae_norm is not None else None
    harita = np.empty((HARITA_BOYUTU, HARITA_BOYUTU), dtype=np.float32)
    ozet_buf = np.empty((9,), dtype=np.float32)
    rc = _LIB.gem_birlestir_ve_skorla(
        pdn_c.ctypes.data_as(_F32_PTR),
        ctypes.c_float(q_bas),
        ctypes.c_float(q_son),
        renk_c.ctypes.data_as(_F32_PTR) if renk_c is not None else _F32_PTR(),
        ctypes.c_float(w_renk),
        ae_c.ctypes.data_as(_F32_PTR) if ae_c is not None else _F32_PTR(),
        ctypes.c_float(w_ae),
        int(havuz),
        ctypes.c_float(esik),
        harita.ctypes.data_as(_F32_PTR),
        ozet_buf.ctypes.data_as(_F32_PTR),
    )
    if rc != 0:
        raise RuntimeError(f"gem_birlestir_ve_skorla hata kodu: {rc}")

    skor = float(ozet_buf[0])
    kusur_px = int(round(float(ozet_buf[1])))
    tepe_x, tepe_y = int(round(float(ozet_buf[2]))), int(round(float(ozet_buf[3])))
    tam = HARITA_BOYUTU + 2 * HARITA_KENAR
    tepe_xy = (round((tepe_x + HARITA_KENAR + 0.5) / tam, 4),
               round((tepe_y + HARITA_KENAR + 0.5) / tam, 4))
    alan_yuzde = round(100.0 * kusur_px / float(HARITA_BOYUTU * HARITA_BOYUTU), 2)
    kutu = None
    if ozet_buf[8] > 0.5:
        min_x, min_y = int(round(float(ozet_buf[4]))), int(round(float(ozet_buf[5])))
        max_x, max_y = int(round(float(ozet_buf[6]))), int(round(float(ozet_buf[7])))
        kutu = (
            round((min_x + HARITA_KENAR) / tam, 4),
            round((min_y + HARITA_KENAR) / tam, 4),
            round((max_x + 1 + HARITA_KENAR) / tam, 4),
            round((max_y + 1 + HARITA_KENAR) / tam, 4),
        )
    ozet = {
        "kusur_pikseli": kusur_px,
        "alan_yuzde": alan_yuzde,
        "tepe_xy": tepe_xy,
        "kutu": kutu,
    }
    return skor, harita, ozet


def l2_nicemle_i8_hizli(vektorler: np.ndarray) -> np.ndarray:
    """(N, D) float32 gömmeleri L2-normalize edip int8 [-127..127] aralığına nicemler."""
    x = np.ascontiguousarray(vektorler, dtype=np.float32)
    n, d = x.shape
    if _LIB is not None:
        cikti = np.empty((n, d), dtype=np.int8)
        rc = _LIB.gem_l2_nicemle_i8(x.ctypes.data_as(_F32_PTR), int(n), int(d), cikti.ctypes.data_as(_I8_PTR))
        if rc == 0:
            return cikti
    norm = np.sqrt(np.maximum(np.sum(x * x, axis=1, keepdims=True), 1e-12))
    return np.clip(np.rint((x / norm) * 127.0), -127, 127).astype(np.int8)


def patchcore_esle_i8_hizli(sorgu_i8: np.ndarray, banka_i8: np.ndarray) -> np.ndarray:
    """L1-önbellek bloklu int8/int16 NEON PatchCore en yakın komşu kosinüs uzaklığı (N,)."""
    q = np.ascontiguousarray(sorgu_i8, dtype=np.int8)
    b = np.ascontiguousarray(banka_i8, dtype=np.int8)
    n_q, d = q.shape
    n_b, d2 = b.shape
    assert d == d2, (d, d2)
    if _LIB is not None:
        cikti = np.empty((n_q,), dtype=np.float32)
        rc = _LIB.gem_patchcore_esle_i8(
            q.ctypes.data_as(_I8_PTR), int(n_q),
            b.ctypes.data_as(_I8_PTR), int(n_b),
            int(d),
            cikti.ctypes.data_as(_F32_PTR),
        )
        if rc == 0:
            return cikti
    # Saf NumPy yedek
    dots = q.astype(np.int32) @ b.astype(np.int32).T
    cos_sim = np.clip(dots.max(axis=1).astype(np.float32) / (127.0 * 127.0), -1.0, 1.0)
    return 1.0 - cos_sim


def nv12_hud_ciz_hizli(
    y_plane: np.ndarray,
    uv_plane: np.ndarray,
    w: int,
    h: int,
    anormal: bool,
    kutu: tuple[float, float, float, float] | None,
    tepe_xy: tuple[float, float] | None,
    metin: str,
) -> bool:
    """Tam RGB dönüşümü yapmadan doğrudan NV12 Y/UV tamponu üzerine HUD + kutu + metin çizer."""
    if _LIB is None:
        return False
    y_c = np.ascontiguousarray(y_plane, dtype=np.uint8)
    uv_c = np.ascontiguousarray(uv_plane, dtype=np.uint8)
    x0, y0, x1, y1 = kutu if kutu is not None else (0.0, 0.0, 0.0, 0.0)
    tx, ty = tepe_xy if tepe_xy is not None else (-1.0, -1.0)
    rc = _LIB.gem_nv12_hud_ciz(
        y_c.ctypes.data_as(_U8_PTR),
        uv_c.ctypes.data_as(_U8_PTR),
        int(w), int(h), int(1 if anormal else 0),
        ctypes.c_float(x0), ctypes.c_float(y0), ctypes.c_float(x1), ctypes.c_float(y1),
        ctypes.c_float(tx), ctypes.c_float(ty),
        metin.encode("ascii", errors="replace"),
    )
    return rc == 0
