"""GemDenetim v5 — T3 Gemstone O1 (TIOVX / C7x+MMA) Çalışma Zamanı Güvenlik ve Ön Kontrol Katmanı.

Topluluk saha bulgularına (sumer-teknoloji, altai, celebi-ai, yerli-yerinde, afla) dayanan
iki temel donanım koruması sağlar:
  1) `GuvenliKapatma`: `SIGTERM` / `SIGINT` sinyali aktif bir C7x `TIDL` çağrısının ortasında
     geldiğinde çıkışı erteleyip çağrının tamamlanmasını bekler ve oturumları düzenli kapatır.
     Böylece `/dev/shm/sem.tiovxsem*` POSIX semafor kilitlenmesi (futex deadlock) önlenir.
  2) `c7x_on_kontrol`: TIDL oturumu açmadan önce `rpmsg_chrdev` C7x kanallarını, `/dev/mem`
     yetkisini, `libvx_tidl_rt.so` varlığını ve `0x20250429` ABI sürümünü denetler.
"""

from __future__ import annotations

import contextlib
import os
import platform
import signal
import subprocess
import threading
from pathlib import Path
from typing import Callable

from tidl_dogrudan import TIDL_ABI_11_0, abi_dogrula, metadata_oku, net_surumu_oku


class GuvenliKapatma:
    """Aktif C7x çıkarımı sırasında `SIGTERM`/`SIGINT` kaynaklı TIOVX semafor kilitlenmesini önler."""

    def __init__(self, kur_sinyal: bool = True):
        self._dur_olayi = threading.Event()
        self._cikarim_kilidi = threading.RLock()
        self._kapatma_islemleri: list[Callable[[], None]] = []
        self._eski_sigterm = None
        self._eski_sigint = None
        self._sinyal_kurulu = False
        self._kur_sinyal = kur_sinyal
        self.son_sinyal: int | None = None

    @property
    def dur_istendi(self) -> bool:
        return self._dur_olayi.is_set()

    def kaydet(self, kapat_fn: Callable[[], None]) -> None:
        """Çıkışta LIFO sırasıyla çalıştırılacak temiz kapatma işlevi kaydeder."""
        self._kapatma_islemleri.append(kapat_fn)

    def _sinyal_isleyici(self, signum: int, _frame) -> None:
        self.son_sinyal = signum
        self._dur_olayi.set()

    def __enter__(self) -> GuvenliKapatma:
        if self._kur_sinyal and threading.current_thread() is threading.main_thread():
            self._eski_sigterm = signal.getsignal(signal.SIGTERM)
            self._eski_sigint = signal.getsignal(signal.SIGINT)
            signal.signal(signal.SIGTERM, self._sinyal_isleyici)
            signal.signal(signal.SIGINT, self._sinyal_isleyici)
            self._sinyal_kurulu = True
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> bool:
        self.temizle()
        if self._sinyal_kurulu:
            if self._eski_sigterm is not None:
                signal.signal(signal.SIGTERM, self._eski_sigterm)
            if self._eski_sigint is not None:
                signal.signal(signal.SIGINT, self._eski_sigint)
            self._sinyal_kurulu = False
        return False

    @contextlib.contextmanager
    def cikarim_bolgesi(self):
        """Kritik C7x/TIDL çağrısını sarar; sinyal gelse bile çağrı yarıda kesilmez."""
        with self._cikarim_kilidi:
            yield

    def temizle(self) -> None:
        """Kayıtlı oturumları aktif C7x çağrısı bittikten sonra ters sırada kapatır."""
        with self._cikarim_kilidi:
            islemler = list(reversed(self._kapatma_islemleri))
            self._kapatma_islemleri.clear()
        for fn in islemler:
            try:
                fn()
            except Exception:
                pass


def _rpmsg_c7x_kanallari() -> list[str]:
    kok = Path("/sys/bus/rpmsg/devices")
    if not kok.is_dir():
        return []
    kanallar = []
    for p in sorted(kok.iterdir()):
        ad = p.name.lower()
        if "rpmsg_chrdev" in ad or "tiovx" in ad or "c7x" in ad:
            kanallar.append(p.name)
    return kanallar


def _remoteproc_durumlari() -> dict[str, str]:
    kok = Path("/sys/class/remoteproc")
    if not kok.is_dir():
        return {}
    sonuc = {}
    for p in sorted(kok.glob("remoteproc*")):
        try:
            ad = (p / "name").read_text(encoding="utf-8", errors="replace").strip()
            durum = (p / "state").read_text(encoding="utf-8", errors="replace").strip()
            sonuc[ad or p.name] = durum
        except OSError:
            continue
    return sonuc


def _tiovx_semaforlari() -> list[str]:
    shm = Path("/dev/shm")
    if not shm.is_dir():
        return []
    return sorted(p.name for p in shm.glob("sem.tiovxsem*"))


def _libvx_tidl_yolu() -> str | None:
    adaylar = [
        os.environ.get("GEM_TIDL_LIB", ""),
        "/usr/lib/libvx_tidl_rt.so",
        "/usr/lib/libvx_tidl_rt.so.1.0",
        "/usr/lib/aarch64-linux-gnu/libvx_tidl_rt.so",
    ]
    for a in adaylar:
        if a and Path(a).is_file():
            return a
    return None


def c7x_on_kontrol(artifacts_dizini: str | Path | None = None) -> dict:
    """TIDL oturumu açmadan önce T3 Gemstone O1 C7x+MMA sağlık ve ABI ön kontrolünü yapar."""
    mimari = platform.machine()
    euid = os.geteuid() if hasattr(os, "geteuid") else -1
    dev_mem_ok = os.access("/dev/mem", os.R_OK | os.W_OK) if Path("/dev/mem").exists() else False
    rpmsg = _rpmsg_c7x_kanallari()
    rproc = _remoteproc_durumlari()
    semaforlar = _tiovx_semaforlari()
    libvx = _libvx_tidl_yolu()
    abi_c = abi_dogrula()

    uyarilar: list[str] = []
    hatalar: list[str] = []

    if mimari != "aarch64":
        uyarilar.append(f"Hedef kart dışı mimari ({mimari}); C7x donanım çağrıları yerine CPU/yerel yol beklenir.")
    else:
        if euid != 0 and not dev_mem_ok:
            uyarilar.append("Root yetkisi veya /dev/mem erişimi yok; TIDL/DMA çağrıları için `sudo` gerekebilir.")
        if not rpmsg:
            hatalar.append("/sys/bus/rpmsg/devices altında aktif rpmsg_chrdev/tiovx kanalı bulunamadı.")
        if libvx is None:
            hatalar.append("libvx_tidl_rt.so bulunamadı (t3-gem-o1-edgeai paketi eksik olabilir).")
        if semaforlar:
            uyarilar.append(
                f"/dev/shm altında {len(semaforlar)} TIOVX semafor dosyası mevcut ({semaforlar[0]}). "
                "Önceki süreç zorla sonlandırıldıysa `GuvenliKapatma` ile temiz açılış gerekir."
            )

    net_surum = None
    meta = None
    if artifacts_dizini is not None:
        art = Path(artifacts_dizini)
        net_yol = art / "subgraph_0_tidl_net.bin"
        if net_yol.is_file():
            net_surum = net_surumu_oku(net_yol)
            if net_surum != TIDL_ABI_11_0:
                hatalar.append(
                    f"TIDL netVersion uyuşmuyor: 0x{net_surum:08x} (beklenen 0x{TIDL_ABI_11_0:08x})"
                )
        else:
            hatalar.append(f"Derlenmiş ağ bulunamadı: {net_yol}")
        meta = metadata_oku(art, subgraph_idx=0)

    hazir = (mimari == "aarch64") and (not hatalar)
    return {
        "hazir": hazir,
        "mimari": mimari,
        "euid": euid,
        "dev_mem_ok": dev_mem_ok,
        "libvx_tidl_rt": libvx,
        "rpmsg_kanallari": rpmsg,
        "remoteproc": rproc,
        "tiovx_semaforlari": semaforlar,
        "native_abi": abi_c,
        "net_surum_hex": f"0x{net_surum:08x}" if net_surum is not None else None,
        "metadata": meta,
        "uyarilar": uyarilar,
        "hatalar": hatalar,
    }


def sinirli_sure_yoklama(komut: list[str], zaman_asimi_sn: float = 10.0) -> dict:
    """Alt süreçte zaman aşımı korumalı donanım/oturum yoklaması yapar (asılı kalmayı önler)."""
    try:
        p = subprocess.run(komut, capture_output=True, text=True, timeout=zaman_asimi_sn)
        return {
            "basarili": p.returncode == 0,
            "kod": p.returncode,
            "zaman_asimi": False,
            "stdout": p.stdout.strip()[-400:],
            "stderr": p.stderr.strip()[-400:],
        }
    except subprocess.TimeoutExpired:
        return {
            "basarili": False,
            "kod": -1,
            "zaman_asimi": True,
            "stdout": "",
            "stderr": f"Yoklama {zaman_asimi_sn:.1f} sn içinde yanıt vermedi (C7x/TIOVX askıda olabilir).",
        }
