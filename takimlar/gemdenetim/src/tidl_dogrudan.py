"""GemDenetim v5 — Doğrudan `libvx_tidl_rt.so` (ONNX Runtime'sız) C7x+MMA Oturumu.

`src/native/libgem_tidl_rt.so` üzerinden TI'nin `TIDLRT_create / TIDLRT_invoke / TIDLRT_delete`
API'sini çağırır. ONNX Runtime oturum kurulumu ve ara bellek kopyalarını ortadan kaldırarak
hem RAM kullanımını hem gecikmeyi düşürür; donanım performans sayaçlarını (`cp_in`, `c7x_proc`,
`cp_out`) mikrosaniye hassasiyetinde raporlar.
"""

from __future__ import annotations

import ctypes
import time
import weakref
from pathlib import Path

import numpy as np

_LIB_YOLU = Path(__file__).resolve().parent / "native" / "libgem_tidl_rt.so"
TIDL_ABI_11_0 = 0x20250429


def _kutuphaneyi_yukle() -> ctypes.CDLL | None:
    if not _LIB_YOLU.is_file():
        return None
    try:
        lib = ctypes.CDLL(str(_LIB_YOLU))
    except OSError:
        return None

    lib.gem_tidl_son_hata.argtypes = []
    lib.gem_tidl_son_hata.restype = ctypes.c_char_p

    lib.gem_tidl_abi_bilgi.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.gem_tidl_abi_bilgi.restype = None

    lib.gem_tidl_net_surum.argtypes = [ctypes.c_char_p]
    lib.gem_tidl_net_surum.restype = ctypes.c_uint32

    lib.gem_tidl_ac.argtypes = [
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_char_p, ctypes.c_char_p,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_uint32, ctypes.c_int32, ctypes.c_char_p,
    ]
    lib.gem_tidl_ac.restype = ctypes.c_void_p

    lib.gem_tidl_shared_mem_aktif.argtypes = [ctypes.c_void_p]
    lib.gem_tidl_shared_mem_aktif.restype = ctypes.c_int

    lib.gem_tidl_calistir.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.gem_tidl_calistir.restype = ctypes.c_int

    lib.gem_tidl_kapat.argtypes = [ctypes.c_void_p]
    lib.gem_tidl_kapat.restype = None
    return lib


_LIB = _kutuphaneyi_yukle()


def dogrudan_tidl_derli_mi() -> bool:
    return _LIB is not None


def abi_dogrula() -> dict:
    """LP64 `itidl_rt.h` yapı yerleşimini (616 B Tensor, 1648 B Params) doğrular."""
    if _LIB is None:
        return {"derli": False, "gecerli": False}
    t_sz, p_sz, ptr_off, st_off = ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32(), ctypes.c_int32()
    _LIB.gem_tidl_abi_bilgi(ctypes.byref(t_sz), ctypes.byref(p_sz), ctypes.byref(ptr_off), ctypes.byref(st_off))
    gecerli = (t_sz.value == 616 and p_sz.value == 1648 and ptr_off.value == 584 and st_off.value == 592)
    return {
        "derli": True,
        "gecerli": gecerli,
        "tensor_boyut": t_sz.value,
        "params_boyut": p_sz.value,
        "ptr_ofset": ptr_off.value,
        "stats_ofset": st_off.value,
    }


def net_surumu_oku(net_bin_yolu: str | Path) -> int:
    """Derlenmiş `subgraph_*_tidl_net.bin` başlığındaki `netVersion` (0x20250429) değerini okur."""
    yol = Path(net_bin_yolu)
    if _LIB is not None:
        return int(_LIB.gem_tidl_net_surum(str(yol).encode("utf-8")))
    if not yol.is_file():
        return 0
    return int.from_bytes(yol.read_bytes()[:4], "little")


def metadata_oku(artifacts_dizini: str | Path, subgraph_idx: int = 0) -> dict:
    """`onnxrtMetaData.txt` içinden alt grafik giriş/çıkış tensör adlarını okur."""
    yol = Path(artifacts_dizini) / "onnxrtMetaData.txt"
    sonuc = {
        "subgraph_adi": f"subgraph_{subgraph_idx}",
        "giris_adlari": [],
        "cikis_adlari": [],
        "dugum_sayisi": 0,
    }
    if not yol.is_file():
        return sonuc
    onek = f"{subgraph_idx}:"
    for satir in yol.read_text(encoding="utf-8", errors="replace").splitlines():
        satir = satir.strip()
        if satir.startswith("numGraphNodes="):
            sonuc["dugum_sayisi"] = int(satir.split("=", 1)[1])
        elif satir.startswith(onek):
            anahtar, deger = satir[len(onek):].split("=", 1)
            if anahtar == "subGraphName":
                sonuc["subgraph_adi"] = deger
            elif anahtar == "inDataNames":
                sonuc["giris_adlari"] = [x.strip() for x in deger.split(",") if x.strip()]
            elif anahtar == "outDataNames":
                sonuc["cikis_adlari"] = [x.strip() for x in deger.split(",") if x.strip()]
    return sonuc


class DogrudanTidlOturumu:
    """ONNX Runtime olmadan doğrudan `libvx_tidl_rt.so` çalıştıran C7x+MMA oturumu."""

    def __init__(
        self,
        artifacts_dizini: str | Path,
        giris_sekil: tuple[int, ...],
        cikis_sekil: tuple[int, ...],
        giris_adi: str | None = None,
        cikis_adi: str | None = None,
        uint8_giris: bool = False,
        core_number: int = 1,
        target_priority: int = 0,
        subgraph_idx: int = 0,
    ):
        if _LIB is None:
            raise RuntimeError("libgem_tidl_rt.so bulunamadı; önce `bash src/native/derle.sh` çalıştırın.")
        self.artifacts = Path(artifacts_dizini)
        meta = metadata_oku(self.artifacts, subgraph_idx=subgraph_idx)
        sg_ad = meta["subgraph_adi"]
        self.giris_adi = giris_adi or (meta["giris_adlari"][0] if meta["giris_adlari"] else "giris")
        self.cikis_adi = cikis_adi or (meta["cikis_adlari"][0] if meta["cikis_adlari"] else "harita")
        self.giris_sekil = tuple(int(x) for x in giris_sekil)
        self.cikis_sekil = tuple(int(x) for x in cikis_sekil)
        self.uint8_giris = bool(uint8_giris)
        self.core_number = int(core_number)
        self.giris_eleman = int(np.prod(self.giris_sekil))
        self.cikis_eleman = int(np.prod(self.cikis_sekil))

        net_yol = self.artifacts / f"{sg_ad}_tidl_net.bin"
        io_yol = self.artifacts / f"{sg_ad}_tidl_io_1.bin"
        if not net_yol.is_file() or not io_yol.is_file():
            raise FileNotFoundError(f"TIDL derleme dosyaları eksik: {net_yol} / {io_yol}")

        self._handle = _LIB.gem_tidl_ac(
            str(net_yol).encode("utf-8"),
            str(io_yol).encode("utf-8"),
            self.giris_adi.encode("utf-8"),
            self.cikis_adi.encode("utf-8"),
            ctypes.c_int32(self.giris_eleman),
            ctypes.c_int32(self.cikis_eleman),
            ctypes.c_int32(1 if self.uint8_giris else 0),
            ctypes.c_uint32(self.core_number),
            ctypes.c_int32(target_priority),
            sg_ad.encode("utf-8"),
        )
        if not self._handle:
            hata = _LIB.gem_tidl_son_hata().decode("utf-8", errors="replace")
            raise RuntimeError(f"Doğrudan TIDL-RT oturumu açılamadı: {hata}")

        self.shared_mem_aktif = bool(_LIB.gem_tidl_shared_mem_aktif(self._handle))
        self._cikis_buf = np.empty(self.cikis_sekil, dtype=np.float32)
        self._perf_buf = (ctypes.c_double * 3)()
        self._finalizer = weakref.finalize(self, _kapat_handle, self._handle)

    def calistir(self, tensor: np.ndarray) -> tuple[np.ndarray, dict]:
        """Giriş tensörünü doğrudan C7x+MMA üzerinde yürütür; (çıktı, donanım_süreleri) döndürür."""
        if not self._handle:
            raise RuntimeError("DogrudanTidlOturumu kapatılmış")
        beklenen_tip = np.uint8 if self.uint8_giris else np.float32
        x = np.ascontiguousarray(tensor, dtype=beklenen_tip)
        if x.size != self.giris_eleman:
            raise ValueError(f"Giriş boyutu uyuşmuyor: {x.size} != {self.giris_eleman}")
        t0 = time.perf_counter()
        rc = _LIB.gem_tidl_calistir(
            self._handle,
            x.ctypes.data_as(ctypes.c_void_p),
            self._cikis_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            self._perf_buf,
        )
        toplam_ms = (time.perf_counter() - t0) * 1000.0
        if rc != 0:
            hata = _LIB.gem_tidl_son_hata().decode("utf-8", errors="replace")
            raise RuntimeError(f"Doğrudan TIDL-RT invoke hatası ({rc}): {hata}")
        sure = {
            "cp_in_ms": float(self._perf_buf[0]),
            "c7x_proc_ms": float(self._perf_buf[1]),
            "cp_out_ms": float(self._perf_buf[2]),
            "toplam_ms": toplam_ms,
        }
        return self._cikis_buf.copy(), sure

    def kapat(self) -> None:
        if self._handle:
            h = self._handle
            self._handle = None
            if self._finalizer.alive:
                self._finalizer.detach()
            _kapat_handle(h)


def _kapat_handle(handle: int) -> None:
    if _LIB is not None and handle:
        _LIB.gem_tidl_kapat(ctypes.c_void_p(handle))
