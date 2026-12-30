//! Donanım güvenliği (`SIGTERM`/`SIGINT` ertelenmiş kapatma), RPMSG/C7x ön kontrolü ve
//! `HDC2010` / `VmRSS` / SoC sıcaklık telemetrisi (sıfır dış bağımlılık).

use std::ffi::c_int;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

const SIGINT: c_int = 2;
const SIGTERM: c_int = 15;

extern "C" {
    fn signal(sig: c_int, handler: extern "C" fn(c_int)) -> usize;
}

static DUR_ISTENDI: AtomicBool = AtomicBool::new(false);

extern "C" fn sinyal_yakala(_sig: c_int) {
    DUR_ISTENDI.store(true, Ordering::SeqCst);
}

pub fn sinyal_korumasi_kur() {
    DUR_ISTENDI.store(false, Ordering::SeqCst);
    unsafe {
        signal(SIGINT, sinyal_yakala);
        signal(SIGTERM, sinyal_yakala);
    }
}

pub fn dur_istendi() -> bool {
    DUR_ISTENDI.load(Ordering::SeqCst)
}

pub fn rpmsg_kanallari() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/sys/bus/rpmsg/devices") {
        for e in rd.flatten() {
            let ad = e.file_name().to_string_lossy().into_owned();
            let kucuk = ad.to_lowercase();
            if kucuk.contains("rpmsg_chrdev") || kucuk.contains("tiovx") || kucuk.contains("c7x") {
                out.push(ad);
            }
        }
    }
    out.sort();
    out
}

pub fn tiovx_semaforlari() -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir("/dev/shm") {
        for e in rd.flatten() {
            let ad = e.file_name().to_string_lossy().into_owned();
            if ad.starts_with("sem.tiovxsem") {
                out.push(ad);
            }
        }
    }
    out.sort();
    out
}

pub fn rss_mb() -> Option<f64> {
    let metin = std::fs::read_to_string("/proc/self/status").ok()?;
    for satir in metin.lines() {
        if let Some(rest) = satir.strip_prefix("VmRSS:") {
            let kb: f64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some((kb / 1024.0 * 100.0).round() / 100.0);
        }
    }
    None
}

pub fn maks_sicaklik_c() -> Option<f64> {
    let mut en_yuksek: Option<f64> = None;
    let rd = std::fs::read_dir("/sys/class/thermal").ok()?;
    for e in rd.flatten() {
        let p = e.path().join("temp");
        if let Ok(s) = std::fs::read_to_string(p) {
            if let Ok(mc) = s.trim().parse::<f64>() {
                let c = mc / 1000.0;
                if c > 0.0 && c < 150.0 {
                    en_yuksek = Some(en_yuksek.map_or(c, |prev| prev.max(c)));
                }
            }
        }
    }
    en_yuksek.map(|v| (v * 10.0).round() / 10.0)
}

pub fn hdc2010_oku() -> Option<(f64, f64)> {
    let rd = std::fs::read_dir("/sys/bus/iio/devices").ok()?;
    for e in rd.flatten() {
        let p = e.path();
        let ad = std::fs::read_to_string(p.join("name")).ok()?;
        if !ad.to_lowercase().contains("hdc2010") {
            continue;
        }
        let oku = |f: &str| -> Option<f64> {
            std::fs::read_to_string(p.join(f))
                .ok()?
                .trim()
                .parse::<f64>()
                .ok()
        };
        let t_raw = oku("in_temp_raw")?;
        let t_off = oku("in_temp_offset").unwrap_or(0.0);
        let t_scl = oku("in_temp_scale").unwrap_or(1.0);
        let h_raw = oku("in_humidityrelative_raw")?;
        let h_scl = oku("in_humidityrelative_scale").unwrap_or(1.0);
        return Some((
            ((t_raw + t_off) * t_scl / 1000.0 * 100.0).round() / 100.0,
            (h_raw * h_scl / 1000.0 * 100.0).round() / 100.0,
        ));
    }
    None
}

pub fn libvx_var_mi() -> bool {
    if let Ok(y) = std::env::var("GEM_TIDL_LIB") {
        if Path::new(&y).is_file() {
            return true;
        }
    }
    Path::new("/usr/lib/libvx_tidl_rt.so").is_file()
        || Path::new("/usr/lib/libvx_tidl_rt.so.1.0").is_file()
}
