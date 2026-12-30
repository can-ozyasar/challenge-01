//! Doğrudan `libvx_tidl_rt.so` (ONNX Runtime'sız) C7x+MMA FFI sürücüsü.
//!
//! `itidl_rt.h` (TI arm-tidl 11.00.00.06, LP64 Linux) yapı yerleşimi sıfır harici bağımlılıkla
//! `#[repr(C)]` olarak tanımlanmış ve derleme-zamanı `const _: () = assert!(...)` ile kilitlenmiştir.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::mem::{size_of, MaybeUninit};
use std::path::Path;
use std::ptr;
use std::time::Instant;

pub const STRING_SIZE: usize = 512;
pub const DIM_MAX: usize = 6;
pub const PAD_DIM_MAX: usize = 4;
pub const TIDLRT_UINT8: i32 = 0;
pub const TIDLRT_FLOAT32: i32 = 6;
pub const TIDLRT_LT_NCHW: u32 = 0;
pub const TIDL_ABI_11_0: u32 = 0x2025_0429;

const RTLD_NOW: c_int = 0x0002;
const RTLD_GLOBAL: c_int = 0x0100;
const RTLD_NODELETE: c_int = 0x1000;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    fn dlerror() -> *const c_char;
}

#[repr(C)]
pub struct Tensor {
    pub name: [c_char; STRING_SIZE],
    pub element_type: i32,
    pub num_dim: i32,
    pub dim_values: [i32; DIM_MAX],
    pub pitch: [i32; DIM_MAX - 1],
    pub pad_values: [i32; PAD_DIM_MAX],
    pub ptr: *mut c_void,
    pub data_offset: i32,
    pub layout: u32,
    pub zero_point: i32,
    pub scale: f32,
    pub mem_type: u32,
    pub buffer_size: i32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct PerfStats {
    pub cp_in_time_start: u64,
    pub cp_in_time_end: u64,
    pub proc_time_start: u64,
    pub proc_time_end: u64,
    pub cp_out_time_start: u64,
    pub cp_out_time_end: u64,
}

type ReadBinFn = unsafe extern "C" fn(*const c_char, *mut c_void, i32, i32) -> i32;

#[repr(C)]
pub struct Params {
    pub net_ptr: *mut c_void,
    pub io_buf_desc_ptr: *mut c_void,
    pub net_capacity: i32,
    pub io_capacity: i32,
    pub flow_ctrl: u32,
    pub trace_log_level: i32,
    pub trace_write_level: i32,
    pub dump_net_init_backup_data: i32,
    pub trace_base_name: [c_char; STRING_SIZE],
    pub quant_range_expansion_factor: f32,
    pub quant_range_update_factor: f32,
    pub max_pre_empt_delay: f32,
    pub tidl_vprintf: *mut c_void,
    pub tidl_write_bin_to_file: *mut c_void,
    pub tidl_read_bin_from_file: Option<ReadBinFn>,
    pub stats: *mut PerfStats,
    pub target_priority: c_int,
    pub core_num: u32,
    pub core_start_idx: i32,
    pub release_io_tensors_at_create: i32,
    pub trace_subgraph_name: [c_char; STRING_SIZE],
    pub force_negative_test: u32,
    pub temp_buffer_dir: [c_char; STRING_SIZE],
}

// LP64 (aarch64 & x86_64 Linux) derleme-zamanı boyut kilitleri (rustc 1.75+ uyumlu).
#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<Tensor>() == 616);
    assert!(size_of::<Params>() == 1648);
};

pub fn abi_ozet() -> (usize, usize, usize, usize) {
    let t = MaybeUninit::<Tensor>::uninit();
    let p = MaybeUninit::<Params>::uninit();
    let ptr_off = unsafe {
        let base = t.as_ptr() as usize;
        std::ptr::addr_of!((*t.as_ptr()).ptr) as usize - base
    };
    let stats_off = unsafe {
        let base = p.as_ptr() as usize;
        std::ptr::addr_of!((*p.as_ptr()).stats) as usize - base
    };
    (size_of::<Tensor>(), size_of::<Params>(), ptr_off, stats_off)
}

pub fn net_surum_oku(yol: &Path) -> Result<u32, String> {
    let veri = std::fs::read(yol).map_err(|e| format!("{} okunamadı: {e}", yol.display()))?;
    if veri.len() < 4 {
        return Err(format!("{} çok kısa", yol.display()));
    }
    Ok(u32::from_le_bytes([veri[0], veri[1], veri[2], veri[3]]))
}

unsafe extern "C" fn dosya_oku_cb(
    ad: *const c_char,
    hedef: *mut c_void,
    boyut: i32,
    adet: i32,
) -> i32 {
    if ad.is_null() || hedef.is_null() || boyut <= 0 || adet <= 0 {
        return -1;
    }
    let ad_str = CStr::from_ptr(ad).to_string_lossy();
    match std::fs::read(ad_str.as_ref()) {
        Ok(v) => {
            let n = (boyut as usize * adet as usize).min(v.len());
            ptr::copy_nonoverlapping(v.as_ptr(), hedef as *mut u8, n);
            0
        }
        Err(_) => -1,
    }
}

fn ad_yaz(hedef: &mut [c_char; STRING_SIZE], ad: &str) {
    hedef.fill(0);
    for (h, b) in hedef.iter_mut().zip(ad.bytes().take(STRING_SIZE - 1)) {
        *h = b as c_char;
    }
}

type FnSetParamsDefault = unsafe extern "C" fn(*mut Params) -> i32;
type FnCreate = unsafe extern "C" fn(*mut Params, *mut *mut c_void) -> i32;
type FnInvoke = unsafe extern "C" fn(*mut c_void, *mut *mut Tensor, *mut *mut Tensor) -> i32;
type FnSetTensorDefault = unsafe extern "C" fn(*mut Tensor) -> i32;
type FnDelete = unsafe extern "C" fn(*mut c_void) -> i32;
type FnAllocShared = unsafe extern "C" fn(u32, u32) -> *mut c_void;
type FnFreeShared = unsafe extern "C" fn(*mut c_void);

#[derive(Debug, Clone, Copy)]
#[allow(dead_code)]
pub struct C7xSure {
    pub cp_in_ms: f64,
    pub c7x_proc_ms: f64,
    pub cp_out_ms: f64,
    pub toplam_ms: f64,
}

pub struct TidlOturum {
    dl_handle: *mut c_void,
    rt_handle: *mut c_void,
    fn_invoke: FnInvoke,
    fn_tensor_default: FnSetTensorDefault,
    fn_delete: FnDelete,
    fn_free_shared: Option<FnFreeShared>,
    _io_desc: Vec<u8>,
    stats: Box<PerfStats>,
    giris_adi: String,
    cikis_adi: String,
    giris_uint8: bool,
    giris_eleman: usize,
    cikis_eleman: usize,
    giris_buf: *mut c_void,
    cikis_buf: *mut c_void,
    shared_mem_aktif: bool,
    pub core_num: u32,
}

// Oturum tek bir özel iş parçacığına (core_num=1 veya 2) atanır; Drop güvenli.
unsafe impl Send for TidlOturum {}

unsafe fn sembol_al<T>(dl: *mut c_void, ad: &str) -> Result<T, String> {
    let c_ad = CString::new(ad).map_err(|_| format!("geçersiz sembol: {ad}"))?;
    let p = dlsym(dl, c_ad.as_ptr());
    if p.is_null() {
        return Err(format!("libvx_tidl_rt.so sembolü bulunamadı: {ad}"));
    }
    Ok(std::mem::transmute_copy(&p))
}

unsafe fn kutuphane_ac() -> Result<*mut c_void, String> {
    let mut adaylar = Vec::new();
    if let Ok(y) = std::env::var("GEM_TIDL_LIB") {
        if !y.is_empty() {
            adaylar.push(y);
        }
    }
    for s in [
        "libvx_tidl_rt.so",
        "/usr/lib/libvx_tidl_rt.so",
        "/usr/lib/libvx_tidl_rt.so.1.0",
    ] {
        adaylar.push(s.to_string());
    }
    for a in &adaylar {
        if let Ok(c) = CString::new(a.as_str()) {
            let h = dlopen(c.as_ptr(), RTLD_NOW | RTLD_GLOBAL | RTLD_NODELETE);
            if !h.is_null() {
                return Ok(h);
            }
        }
    }
    let err = dlerror();
    let msg = if err.is_null() {
        "bilinmeyen dlopen hatası".to_string()
    } else {
        CStr::from_ptr(err).to_string_lossy().into_owned()
    };
    Err(format!("libvx_tidl_rt.so açılamadı: {msg}"))
}

impl TidlOturum {
    #[allow(clippy::too_many_arguments)]
    pub fn ac(
        artifacts: &Path,
        subgraph_adi: &str,
        giris_adi: &str,
        cikis_adi: &str,
        giris_eleman: usize,
        cikis_eleman: usize,
        giris_uint8: bool,
        core_num: u32,
    ) -> Result<Self, String> {
        let net_yol = artifacts.join(format!("{subgraph_adi}_tidl_net.bin"));
        let io_yol = artifacts.join(format!("{subgraph_adi}_tidl_io_1.bin"));
        let surum = net_surum_oku(&net_yol)?;
        if surum != TIDL_ABI_11_0 {
            return Err(format!(
                "TIDL netVersion uyuşmuyor: 0x{surum:08x} != 0x{TIDL_ABI_11_0:08x}"
            ));
        }

        let mut net_buf =
            std::fs::read(&net_yol).map_err(|e| format!("{} okunamadı: {e}", net_yol.display()))?;
        let mut io_buf =
            std::fs::read(&io_yol).map_err(|e| format!("{} okunamadı: {e}", io_yol.display()))?;

        unsafe {
            let dl = kutuphane_ac()?;
            let fn_set_params: FnSetParamsDefault = sembol_al(dl, "TIDLRT_setParamsDefault")?;
            let fn_create: FnCreate = sembol_al(dl, "TIDLRT_create")?;
            let fn_invoke: FnInvoke = sembol_al(dl, "TIDLRT_invoke")?;
            let fn_tensor_default: FnSetTensorDefault =
                sembol_al(dl, "TIDLRT_setTensorDefault")?;
            let fn_delete: FnDelete = sembol_al(dl, "TIDLRT_delete")?;
            let fn_alloc_shared: Option<FnAllocShared> =
                sembol_al(dl, "TIDLRT_allocSharedMem").ok();
            let fn_free_shared: Option<FnFreeShared> = sembol_al(dl, "TIDLRT_freeSharedMem").ok();

            let mut prms: Params = MaybeUninit::zeroed().assume_init();
            if fn_set_params(&mut prms) != 0 {
                return Err("TIDLRT_setParamsDefault başarısız".to_string());
            }
            let mut stats = Box::new(PerfStats::default());
            prms.net_ptr = net_buf.as_mut_ptr() as *mut c_void;
            prms.net_capacity = net_buf.len() as i32;
            prms.io_buf_desc_ptr = io_buf.as_mut_ptr() as *mut c_void;
            prms.io_capacity = io_buf.len() as i32;
            prms.tidl_read_bin_from_file = Some(dosya_oku_cb);
            prms.stats = &mut *stats;
            prms.core_num = if core_num == 2 { 2 } else { 1 };
            prms.trace_log_level = std::env::var("GEM_TIDL_IZ")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0);
            prms.trace_write_level = 0;
            ad_yaz(&mut prms.trace_subgraph_name, subgraph_adi);

            let mut rt_handle: *mut c_void = ptr::null_mut();
            let durum = fn_create(&mut prms, &mut rt_handle);
            drop(net_buf); // TI create sonrası ağ tamponunu kopyalar
            if durum != 0 || rt_handle.is_null() {
                return Err(format!(
                    "TIDLRT_create başarısız (kod={durum}, core={core_num})"
                ));
            }

            let giris_bayt = giris_eleman * if giris_uint8 { 1 } else { 4 };
            let cikis_bayt = cikis_eleman * 4;
            let (giris_buf, cikis_buf, shared) = match (fn_alloc_shared, fn_free_shared) {
                (Some(alloc), Some(_)) => {
                    let g = alloc(64, giris_bayt as u32);
                    let c = alloc(64, cikis_bayt as u32);
                    if !g.is_null() && !c.is_null() {
                        (g, c, true)
                    } else {
                        let gv = vec![0u8; giris_bayt].into_boxed_slice();
                        let cv = vec![0u8; cikis_bayt].into_boxed_slice();
                        (
                            Box::into_raw(gv) as *mut c_void,
                            Box::into_raw(cv) as *mut c_void,
                            false,
                        )
                    }
                }
                _ => {
                    let gv = vec![0u8; giris_bayt].into_boxed_slice();
                    let cv = vec![0u8; cikis_bayt].into_boxed_slice();
                    (
                        Box::into_raw(gv) as *mut c_void,
                        Box::into_raw(cv) as *mut c_void,
                        false,
                    )
                }
            };

            Ok(Self {
                dl_handle: dl,
                rt_handle,
                fn_invoke,
                fn_tensor_default,
                fn_delete,
                fn_free_shared,
                _io_desc: io_buf,
                stats,
                giris_adi: giris_adi.to_string(),
                cikis_adi: cikis_adi.to_string(),
                giris_uint8,
                giris_eleman,
                cikis_eleman,
                giris_buf,
                cikis_buf,
                shared_mem_aktif: shared,
                core_num: prms.core_num,
            })
        }
    }

    pub fn shared_mem_aktif(&self) -> bool {
        self.shared_mem_aktif
    }

    pub fn calistir_f32(&mut self, giris: &[f32]) -> Result<(Vec<f32>, C7xSure), String> {
        if self.giris_uint8 {
            return Err("Bu oturum uint8 giriş bekliyor".to_string());
        }
        if giris.len() != self.giris_eleman {
            return Err(format!(
                "Giriş boyutu uyuşmuyor: {} != {}",
                giris.len(),
                self.giris_eleman
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(giris.as_ptr(), self.giris_buf as *mut f32, giris.len());
            self.invoke_ic()
        }
    }

    pub fn calistir_u8(&mut self, giris: &[u8]) -> Result<(Vec<f32>, C7xSure), String> {
        if !self.giris_uint8 {
            return Err("Bu oturum float32 giriş bekliyor".to_string());
        }
        if giris.len() != self.giris_eleman {
            return Err(format!(
                "Giriş boyutu uyuşmuyor: {} != {}",
                giris.len(),
                self.giris_eleman
            ));
        }
        unsafe {
            ptr::copy_nonoverlapping(giris.as_ptr(), self.giris_buf as *mut u8, giris.len());
            self.invoke_ic()
        }
    }

    unsafe fn invoke_ic(&mut self) -> Result<(Vec<f32>, C7xSure), String> {
        let mut in_t: Tensor = MaybeUninit::zeroed().assume_init();
        let mut out_t: Tensor = MaybeUninit::zeroed().assume_init();
        if (self.fn_tensor_default)(&mut in_t) != 0 || (self.fn_tensor_default)(&mut out_t) != 0 {
            return Err("TIDLRT_setTensorDefault başarısız".to_string());
        }
        in_t.layout = TIDLRT_LT_NCHW;
        in_t.element_type = if self.giris_uint8 {
            TIDLRT_UINT8
        } else {
            TIDLRT_FLOAT32
        };
        in_t.buffer_size = self.giris_eleman as i32;
        in_t.ptr = self.giris_buf;
        ad_yaz(&mut in_t.name, &self.giris_adi);

        out_t.layout = TIDLRT_LT_NCHW;
        out_t.element_type = TIDLRT_FLOAT32;
        out_t.buffer_size = -1;
        out_t.ptr = self.cikis_buf;
        ad_yaz(&mut out_t.name, &self.cikis_adi);

        let mut gir: [*mut Tensor; 1] = [&mut in_t];
        let mut cik: [*mut Tensor; 1] = [&mut out_t];

        let t0 = Instant::now();
        let durum = (self.fn_invoke)(self.rt_handle, gir.as_mut_ptr(), cik.as_mut_ptr());
        let toplam_ms = t0.elapsed().as_secs_f64() * 1000.0;
        if durum != 0 {
            return Err(format!("TIDLRT_invoke başarısız (kod={durum})"));
        }

        let mut sonuc = vec![0f32; self.cikis_eleman];
        ptr::copy_nonoverlapping(
            self.cikis_buf as *const f32,
            sonuc.as_mut_ptr(),
            self.cikis_eleman,
        );

        let sure = C7xSure {
            cp_in_ms: self
                .stats
                .cp_in_time_end
                .saturating_sub(self.stats.cp_in_time_start) as f64
                / 1e6,
            c7x_proc_ms: self
                .stats
                .proc_time_end
                .saturating_sub(self.stats.proc_time_start) as f64
                / 1e6,
            cp_out_ms: self
                .stats
                .cp_out_time_end
                .saturating_sub(self.stats.cp_out_time_start) as f64
                / 1e6,
            toplam_ms,
        };
        Ok((sonuc, sure))
    }
}

impl Drop for TidlOturum {
    fn drop(&mut self) {
        unsafe {
            // KRİTİK: TIDLRT_freeSharedMem, TIDLRT_delete'ten ÖNCE çağrılmalıdır (son delete DMA havuzunu kapatır).
            if self.shared_mem_aktif {
                if let Some(free_s) = self.fn_free_shared {
                    if !self.giris_buf.is_null() {
                        free_s(self.giris_buf);
                        self.giris_buf = ptr::null_mut();
                    }
                    if !self.cikis_buf.is_null() {
                        free_s(self.cikis_buf);
                        self.cikis_buf = ptr::null_mut();
                    }
                }
            } else {
                let g_bayt = self.giris_eleman * if self.giris_uint8 { 1 } else { 4 };
                let c_bayt = self.cikis_eleman * 4;
                if !self.giris_buf.is_null() {
                    let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(
                        self.giris_buf as *mut u8,
                        g_bayt,
                    ));
                    self.giris_buf = ptr::null_mut();
                }
                if !self.cikis_buf.is_null() {
                    let _ = Box::from_raw(ptr::slice_from_raw_parts_mut(
                        self.cikis_buf as *mut u8,
                        c_bayt,
                    ));
                    self.cikis_buf = ptr::null_mut();
                }
            }
            if !self.rt_handle.is_null() {
                (self.fn_delete)(self.rt_handle);
                self.rt_handle = ptr::null_mut();
            }
            let _ = self.dl_handle;
        }
    }
}
