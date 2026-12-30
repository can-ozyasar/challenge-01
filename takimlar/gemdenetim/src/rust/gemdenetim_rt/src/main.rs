//! GemDenetim v5 — Sıfır-Python, Sıfır-ORT Doğrudan C7x+MMA Rust Üretim Motoru CLI.
//!
//! Komutlar:
//!   gemdenetim-rt abi-kontrol [model_dizini]
//!   gemdenetim-rt hiz-testi [tekrar]
//!   gemdenetim-rt kart-olcum <model_dizini> [--tek | --cift | --uc-kol] [--uint8] [--tekrar N] [--ppm-klasor DIR]

mod guvenlik;
mod hizli;
mod tidl;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Instant;

const VARSAYILAN_INV_COV: [f32; 9] = [
    2.5258739, 7.3116927, -8.768584,
    7.3116927, 31.658445, -22.383556,
    -8.768584, -22.383556, 46.429153,
];

fn komut_abi_kontrol(model_dizini: &Path) -> i32 {
    let (t_sz, p_sz, ptr_off, st_off) = tidl::abi_ozet();
    let pdn_net = model_dizini.join("artifacts/int8/subgraph_0_tidl_net.bin");
    let ae_net = model_dizini.join("ae/artifacts/ae_int8/subgraph_0_tidl_net.bin");
    let pdn_v = tidl::net_surum_oku(&pdn_net).unwrap_or(0);
    let ae_v = tidl::net_surum_oku(&ae_net).unwrap_or(0);
    let rpmsg = guvenlik::rpmsg_kanallari();
    let sem = guvenlik::tiovx_semaforlari();
    let rss = guvenlik::rss_mb().unwrap_or(0.0);
    let sic = guvenlik::maks_sicaklik_c();
    let hdc = guvenlik::hdc2010_oku();

    println!("{{");
    println!("  \"motor\": \"gemdenetim-rt-rust-v5\",");
    println!("  \"sifir_python\": true,");
    println!("  \"sifir_ort\": true,");
    println!("  \"tensor_boyut\": {t_sz},");
    println!("  \"params_boyut\": {p_sz},");
    println!("  \"ptr_ofset\": {ptr_off},");
    println!("  \"stats_ofset\": {st_off},");
    println!("  \"abi_gecerli\": {},", t_sz == 616 && p_sz == 1648 && ptr_off == 584 && st_off == 592);
    println!("  \"pdn_net_surum\": \"0x{pdn_v:08x}\",");
    println!("  \"ae_net_surum\": \"0x{ae_v:08x}\",");
    println!("  \"libvx_tidl_rt_mevcut\": {},", guvenlik::libvx_var_mi());
    println!("  \"rpmsg_kanal_sayisi\": {},", rpmsg.len());
    println!("  \"tiovx_semafor_sayisi\": {},", sem.len());
    println!("  \"rss_mb\": {rss:.2},");
    match sic {
        Some(v) => println!("  \"soc_sicaklik_c\": {v:.1},"),
        None => println!("  \"soc_sicaklik_c\": null,"),
    }
    match hdc {
        Some((t, h)) => println!("  \"hdc2010\": {{\"sicaklik_c\": {t:.2}, \"nem_yuzde\": {h:.2}}}"),
        None => println!("  \"hdc2010\": null"),
    }
    println!("}}");
    if t_sz == 616 && p_sz == 1648 { 0 } else { 1 }
}

fn komut_hiz_testi(tekrar: usize) -> i32 {
    let mut rgb = vec![0u8; 256 * 256 * 3];
    for (i, b) in rgb.iter_mut().enumerate() {
        *b = ((i.wrapping_mul(37).wrapping_add(19)) % 220 + 18) as u8;
    }
    let t0 = Instant::now();
    let mut acc = 0f32;
    for _ in 0..tekrar {
        let m = hizli::renk_mahalanobis_56(&rgb, &VARSAYILAN_INV_COV, 5.93541, 13.42622, 7);
        acc += m[0];
    }
    let lab_ms = t0.elapsed().as_secs_f64() * 1000.0 / tekrar as f64;

    let t1 = Instant::now();
    for _ in 0..tekrar {
        let t = hizli::rgb256_to_nchw_pad_f32(&rgb, 4);
        acc += t[0];
    }
    let pad_f32_ms = t1.elapsed().as_secs_f64() * 1000.0 / tekrar as f64;

    let t2 = Instant::now();
    for _ in 0..tekrar {
        let t = hizli::rgb256_to_nchw_pad_u8(&rgb, 4);
        acc += t[0] as f32;
    }
    let pad_u8_ms = t2.elapsed().as_secs_f64() * 1000.0 / tekrar as f64;

    let sorgu: Vec<i8> = (0..3136 * 64).map(|i| ((i * 13) % 127) as i8 - 63).collect();
    let banka: Vec<i8> = (0..1024 * 64).map(|i| ((i * 17) % 127) as i8 - 63).collect();
    let pc_tekrar = tekrar.min(10).max(1);
    let t3 = Instant::now();
    for _ in 0..pc_tekrar {
        let d = hizli::patchcore_esle_i8(&sorgu, &banka, 64);
        acc += d[0];
    }
    let pc_ms = t3.elapsed().as_secs_f64() * 1000.0 / pc_tekrar as f64;

    let t4 = Instant::now();
    for _ in 0..tekrar {
        let sig = hizli::sahne_imzasi_weber(&rgb);
        acc += sig[0];
    }
    let ood_ms = t4.elapsed().as_secs_f64() * 1000.0 / tekrar as f64;

    let rss = guvenlik::rss_mb().unwrap_or(0.0);
    println!("{{");
    println!("  \"motor\": \"gemdenetim-rt-rust-v5\",");
    println!("  \"tekrar\": {tekrar},");
    println!("  \"cielab_rust_ms\": {lab_ms:.3},");
    println!("  \"nchw_pad_f32_rust_ms\": {pad_f32_ms:.3},");
    println!("  \"nchw_pad_u8_rust_ms\": {pad_u8_ms:.3},");
    println!("  \"patchcore_3136x64_1024_rust_ms\": {pc_ms:.3},");
    println!("  \"weber_ood_11d_rust_ms\": {ood_ms:.3},");
    println!("  \"rss_mb\": {rss:.2},");
    println!("  \"checksum\": {acc:.3}");
    println!("}}");
    0
}

fn kareleri_hazirla(ppm_klasor: Option<&Path>, adet: usize) -> Vec<Vec<u8>> {
    let mut kareler = Vec::new();
    if let Some(d) = ppm_klasor {
        if let Ok(rd) = std::fs::read_dir(d) {
            let mut yollar: Vec<PathBuf> = rd
                .flatten()
                .map(|e| e.path())
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("ppm"))
                .collect();
            yollar.sort();
            for p in yollar {
                if let Ok(rgb) = hizli::ppm_oku_rgb256(&p) {
                    kareler.push(rgb);
                }
            }
        }
    }
    if kareler.is_empty() {
        for k in 0..adet {
            let mut rgb = vec![0u8; 256 * 256 * 3];
            for (i, b) in rgb.iter_mut().enumerate() {
                *b = ((i.wrapping_mul(31 + k).wrapping_add(17)) % 200 + 25) as u8;
            }
            kareler.push(rgb);
        }
    }
    kareler
}

fn komut_kart_olcum(
    model_dizini: &Path,
    mod_ad: &str,
    uint8_mod: bool,
    tekrar: usize,
    artifacts_alt: &str,
    ppm_klasor: Option<&Path>,
) -> i32 {
    guvenlik::sinyal_korumasi_kur();
    let art = model_dizini.join(artifacts_alt);
    let giris_n = 3 * 260 * 260;
    let cikis_n = 56 * 56;
    let kareler = kareleri_hazirla(ppm_klasor, tekrar.max(4));
    let n_kare = tekrar.max(1);

    if mod_ad == "cift" {
        let mut o1 = match tidl::TidlOturum::ac(&art, "subgraph_0", "giris", "harita", giris_n, cikis_n, uint8_mod, 1) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("HATA (C7x_1): {e}");
                return 1;
            }
        };
        let mut o2 = match tidl::TidlOturum::ac(&art, "subgraph_0", "giris", "harita", giris_n, cikis_n, uint8_mod, 2) {
            Ok(o) => o,
            Err(e) => {
                eprintln!("HATA (C7x_2): {e}");
                return 1;
            }
        };
        // Isınma
        if uint8_mod {
            let x = hizli::rgb256_to_nchw_pad_u8(&kareler[0], 4);
            let _ = o1.calistir_u8(&x);
            let _ = o2.calistir_u8(&x);
        } else {
            let x = hizli::rgb256_to_nchw_pad_f32(&kareler[0], 4);
            let _ = o1.calistir_f32(&x);
            let _ = o2.calistir_f32(&x);
        }

        let kareler_arc = Arc::new(kareler);
        let sureler = Arc::new(Mutex::new(Vec::<f64>::with_capacity(n_kare)));
        let c7x_sureler = Arc::new(Mutex::new(Vec::<f64>::with_capacity(n_kare)));
        let t_bas = Instant::now();

        let k1 = Arc::clone(&kareler_arc);
        let s1 = Arc::clone(&sureler);
        let c1 = Arc::clone(&c7x_sureler);
        let h1 = thread::spawn(move || {
            for i in (0..n_kare).step_by(2) {
                if guvenlik::dur_istendi() { break; }
                let rgb = &k1[i % k1.len()];
                let t0 = Instant::now();
                let res = if uint8_mod {
                    o1.calistir_u8(&hizli::rgb256_to_nchw_pad_u8(rgb, 4))
                } else {
                    o1.calistir_f32(&hizli::rgb256_to_nchw_pad_f32(rgb, 4))
                };
                if let Ok((ham, perf)) = res {
                    let renk = hizli::renk_mahalanobis_56(rgb, &VARSAYILAN_INV_COV, 5.93541, 13.42622, 7);
                    let _ = hizli::birlestir_ve_skorla(&ham, 0.15298, 0.20654, Some(&renk), 0.5, None, 0.0, 1);
                    s1.lock().unwrap().push(t0.elapsed().as_secs_f64() * 1000.0);
                    c1.lock().unwrap().push(perf.c7x_proc_ms);
                }
            }
        });

        let k2 = Arc::clone(&kareler_arc);
        let s2 = Arc::clone(&sureler);
        let c2 = Arc::clone(&c7x_sureler);
        let h2 = thread::spawn(move || {
            for i in (1..n_kare).step_by(2) {
                if guvenlik::dur_istendi() { break; }
                let rgb = &k2[i % k2.len()];
                let t0 = Instant::now();
                let res = if uint8_mod {
                    o2.calistir_u8(&hizli::rgb256_to_nchw_pad_u8(rgb, 4))
                } else {
                    o2.calistir_f32(&hizli::rgb256_to_nchw_pad_f32(rgb, 4))
                };
                if let Ok((ham, perf)) = res {
                    let renk = hizli::renk_mahalanobis_56(rgb, &VARSAYILAN_INV_COV, 5.93541, 13.42622, 7);
                    let _ = hizli::birlestir_ve_skorla(&ham, 0.15298, 0.20654, Some(&renk), 0.5, None, 0.0, 1);
                    s2.lock().unwrap().push(t0.elapsed().as_secs_f64() * 1000.0);
                    c2.lock().unwrap().push(perf.c7x_proc_ms);
                }
            }
        });

        let _ = h1.join();
        let _ = h2.join();
        let gecen_sn = t_bas.elapsed().as_secs_f64();
        let mut s_v = sureler.lock().unwrap().clone();
        let c_v = c7x_sureler.lock().unwrap().clone();
        s_v.sort_by(|a, b| a.total_cmp(b));
        let islenen = s_v.len().max(1);
        let fps = islenen as f64 / gecen_sn.max(1e-6);
        let ort_c7x = c_v.iter().sum::<f64>() / c_v.len().max(1) as f64;
        let p50 = s_v[islenen / 2];
        let p95 = s_v[(islenen * 95 / 100).min(islenen - 1)];
        let rss = guvenlik::rss_mb().unwrap_or(0.0);

        println!("{{");
        println!("  \"motor\": \"gemdenetim-rt-rust-cift-c7x\",");
        println!("  \"giris_tip\": \"{}\",", if uint8_mod { "uint8" } else { "float32" });
        println!("  \"islenen_kare\": {islenen},");
        println!("  \"fps\": {fps:.2},");
        println!("  \"kare_p50_ms\": {p50:.2},");
        println!("  \"kare_p95_ms\": {p95:.2},");
        println!("  \"ort_c7x_proc_ms\": {ort_c7x:.2},");
        println!("  \"rss_mb\": {rss:.2}");
        println!("}}");
        return 0;
    }

    // Tek C7x_1 veya 3-Kollu (C7x_1 PDN-S || C7x_2 AE || A53 CIE-Lab)
    let mut pdn = match tidl::TidlOturum::ac(&art, "subgraph_0", "giris", "harita", giris_n, cikis_n, uint8_mod, 1) {
        Ok(o) => o,
        Err(e) => {
            eprintln!("HATA (C7x_1 PDN): {e}");
            return 1;
        }
    };
    let mut ae_opt = if mod_ad == "uc-kol" {
        let ae_art = model_dizini.join("ae/artifacts/ae_int8");
        tidl::TidlOturum::ac(
            &ae_art,
            "subgraph_0",
            "goruntu",
            "/ae/dec4/dec4.2/Conv_output_0",
            3 * 256 * 256,
            3 * 64 * 64,
            false,
            2,
        )
        .ok()
    } else {
        None
    };

    // Isınma
    if uint8_mod {
        let _ = pdn.calistir_u8(&hizli::rgb256_to_nchw_pad_u8(&kareler[0], 4));
    } else {
        let _ = pdn.calistir_f32(&hizli::rgb256_to_nchw_pad_f32(&kareler[0], 4));
    }

    let mut toplamlar = Vec::with_capacity(n_kare);
    let mut c7x_ler = Vec::with_capacity(n_kare);
    let mut cp_in_ler = Vec::with_capacity(n_kare);
    let mut cp_out_ler = Vec::with_capacity(n_kare);
    let t_bas = Instant::now();
    for i in 0..n_kare {
        if guvenlik::dur_istendi() { break; }
        let rgb = &kareler[i % kareler.len()];
        let t0 = Instant::now();
        let (ham, perf, renk, ae_h) = thread::scope(|s| {
            let renk_is = s.spawn(|| hizli::renk_mahalanobis_56(rgb, &VARSAYILAN_INV_COV, 5.93541, 13.42622, 7));
            let ae_is = ae_opt.as_mut().map(|ae| {
                s.spawn(move || {
                    let x_ae = hizli::rgb256_to_nchw_pad_f32(rgb, 0);
                    ae.calistir_f32(&x_ae)
                        .ok()
                        .map(|(rec, _)| hizli::ae_mse_56(rgb, &rec, 0.0008, 0.015))
                })
            });
            let pdn_res = if uint8_mod {
                pdn.calistir_u8(&hizli::rgb256_to_nchw_pad_u8(rgb, 4))
            } else {
                pdn.calistir_f32(&hizli::rgb256_to_nchw_pad_f32(rgb, 4))
            }
            .expect("PDN TIDLRT_invoke hatası");
            let renk = renk_is.join().unwrap();
            let ae_h = ae_is.and_then(|j| j.join().unwrap());
            (pdn_res.0, pdn_res.1, renk, ae_h)
        });
        let _ = hizli::birlestir_ve_skorla(
            &ham,
            0.15298,
            0.20654,
            Some(&renk),
            0.5,
            ae_h.as_deref(),
            if ae_h.is_some() { 0.25 } else { 0.0 },
            1,
        );
        toplamlar.push(t0.elapsed().as_secs_f64() * 1000.0);
        c7x_ler.push(perf.c7x_proc_ms);
        cp_in_ler.push(perf.cp_in_ms);
        cp_out_ler.push(perf.cp_out_ms);
    }
    let gecen_sn = t_bas.elapsed().as_secs_f64();
    toplamlar.sort_by(|a, b| a.total_cmp(b));
    let n = toplamlar.len().max(1);
    let ort_ms = toplamlar.iter().sum::<f64>() / n as f64;
    let p50 = toplamlar[n / 2];
    let p95 = toplamlar[(n * 95 / 100).min(n - 1)];
    let ort_c7x = c7x_ler.iter().sum::<f64>() / n as f64;
    let ort_cp_in = cp_in_ler.iter().sum::<f64>() / n as f64;
    let ort_cp_out = cp_out_ler.iter().sum::<f64>() / n as f64;
    let fps = n as f64 / gecen_sn.max(1e-6);
    let rss = guvenlik::rss_mb().unwrap_or(0.0);

    println!("{{");
    println!("  \"motor\": \"gemdenetim-rt-rust-{mod_ad}\",");
    println!("  \"core_num\": {},", pdn.core_num);
    println!("  \"shared_mem_aktif\": {},", pdn.shared_mem_aktif());
    println!("  \"ae_c7x2_aktif\": {},", ae_opt.is_some());
    println!("  \"giris_tip\": \"{}\",", if uint8_mod { "uint8" } else { "float32" });
    println!("  \"islenen_kare\": {n},");
    println!("  \"fps\": {fps:.2},");
    println!("  \"ort_toplam_ms\": {ort_ms:.2},");
    println!("  \"p50_ms\": {p50:.2},");
    println!("  \"p95_ms\": {p95:.2},");
    println!("  \"ort_c7x_proc_ms\": {ort_c7x:.2},");
    println!("  \"ort_cp_in_ms\": {ort_cp_in:.3},");
    println!("  \"ort_cp_out_ms\": {ort_cp_out:.3},");
    println!("  \"rss_mb\": {rss:.2}");
    println!("}}");
    0
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let komut = args.get(1).map(|s| s.as_str()).unwrap_or("abi-kontrol");
    let kod = match komut {
        "abi-kontrol" => {
            let d = args.get(2).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("model"));
            komut_abi_kontrol(&d)
        }
        "hiz-testi" => {
            let n = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(50);
            komut_hiz_testi(n)
        }
        "kart-olcum" => {
            let d = args.get(2).map(PathBuf::from).unwrap_or_else(|| PathBuf::from("model"));
            let mut mod_ad = "tek";
            let mut u8_mod = false;
            let mut tekrar = 50usize;
            let mut art_alt = "artifacts/int8".to_string();
            let mut ppm_k: Option<PathBuf> = None;
            let mut i = 3;
            while i < args.len() {
                match args[i].as_str() {
                    "--tek" => mod_ad = "tek",
                    "--cift" => mod_ad = "cift",
                    "--uc-kol" => mod_ad = "uc-kol",
                    "--uint8" => u8_mod = true,
                    "--tekrar" if i + 1 < args.len() => {
                        tekrar = args[i + 1].parse().unwrap_or(50);
                        i += 1;
                    }
                    "--artifacts" if i + 1 < args.len() => {
                        art_alt = args[i + 1].clone();
                        i += 1;
                    }
                    "--ppm-klasor" if i + 1 < args.len() => {
                        ppm_k = Some(PathBuf::from(&args[i + 1]));
                        i += 1;
                    }
                    _ => {}
                }
                i += 1;
            }
            komut_kart_olcum(&d, mod_ad, u8_mod, tekrar, &art_alt, ppm_k.as_deref())
        }
        _ => {
            eprintln!("Kullanım: gemdenetim-rt <abi-kontrol|hiz-testi|kart-olcum> [argümanlar]");
            2
        }
    };
    std::process::exit(kod);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lp64_tidl_abi_yerlesimi() {
        let (t_sz, p_sz, ptr_off, st_off) = tidl::abi_ozet();
        assert_eq!(t_sz, 616);
        assert_eq!(p_sz, 1648);
        assert_eq!(ptr_off, 584);
        assert_eq!(st_off, 592);
    }

    #[test]
    fn test_cielab_aydinlatma_degismezligi() {
        let duz1 = vec![110u8; 256 * 256 * 3];
        let duz2 = vec![190u8; 256 * 256 * 3];
        let m1 = hizli::renk_mahalanobis_56(&duz1, &VARSAYILAN_INV_COV, 5.93541, 13.42622, 7);
        let m2 = hizli::renk_mahalanobis_56(&duz2, &VARSAYILAN_INV_COV, 5.93541, 13.42622, 7);
        let fark = m1.iter().zip(m2.iter()).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(fark < 1e-4, "fark={fark}");
    }

    #[test]
    fn test_patchcore_i8_oz_eslesme() {
        let v = vec![127i8; 64];
        let mut banka = vec![0i8; 2 * 64];
        banka[0..64].fill(-127);
        banka[64..128].fill(127);
        // Normalize edilmiş birim vektör yerine yön testi: (127,0,0...) vs (127,0,0...)
        let mut q = vec![0i8; 64];
        q[0] = 127;
        let mut b = vec![0i8; 2 * 64];
        b[0] = -127;
        b[64] = 127;
        let d = hizli::patchcore_esle_i8(&q, &b, 64);
        assert!(d[0].abs() < 1e-5, "d={}", d[0]);
        let _ = (v, banka);
    }

    #[test]
    fn test_weber_ood_kapali_ve_normal() {
        let siyah = vec![0u8; 256 * 256 * 3];
        let sig = hizli::sahne_imzasi_weber(&siyah);
        assert!(sig[0] < 1.0 && sig[10] < 0.5);
    }
}
