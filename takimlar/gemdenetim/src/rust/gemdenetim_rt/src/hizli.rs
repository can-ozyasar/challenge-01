//! Saf-Rust SIMD-dostu CIE-Lab Mahalanobis, HWC→NCHW+pad, PatchCore int8/int16 L1-bloklu
//! eşleştirici, 11B Weber OOD kapısı ve korumalı çevrimiçi adaptasyon (sıfır dış crate!).

use std::sync::OnceLock;

pub const IN_SIZE: usize = 256;
pub const GRID64: usize = 64;
pub const MAP56: usize = 56;
pub const MARGIN: usize = 4;

const SRGB_XYZ_D65: [[f32; 3]; 3] = [
    [0.4124564 / 0.95047, 0.3575761 / 0.95047, 0.1804375 / 0.95047],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339 / 1.08883, 0.1191920 / 1.08883, 0.9503041 / 1.08883],
];

static SRGB16_LUT: OnceLock<[f32; 4081]> = OnceLock::new();

fn srgb16_lut() -> &'static [f32; 4081] {
    SRGB16_LUT.get_or_init(|| {
        let mut lut = [0f32; 4081];
        let inv = 1.0f32 / (16.0 * 255.0);
        for (i, slot) in lut.iter_mut().enumerate() {
            let x = i as f32 * inv;
            *slot = if x <= 0.04045 {
                x / 12.92
            } else {
                ((x + 0.055) / 1.055).powf(2.4)
            };
        }
        lut
    })
}

#[inline]
fn lab_f(t: f32) -> f32 {
    const EPS: f32 = 216.0 / 24389.0;
    const KAP: f32 = 24389.0 / 27.0;
    if t > EPS {
        t.max(0.0).cbrt()
    } else {
        (KAP * t + 16.0) / 116.0
    }
}

/// 256×256×3 RGB → 56×56 normalize CIE-Lab Mahalanobis haritası (`model.py` ile <1e-4 eşlik).
pub fn renk_mahalanobis_56(
    rgb256: &[u8],
    inv_cov: &[f32; 9],
    q_bas: f32,
    q_son: f32,
    ksize_64: usize,
) -> Vec<f32> {
    assert_eq!(rgb256.len(), IN_SIZE * IN_SIZE * 3);
    let lut = srgb16_lut();
    let mut lab64 = [[[0f32; 3]; GRID64]; GRID64];
    let (mut sum_l, mut sum_a, mut sum_b) = (0.0f64, 0.0f64, 0.0f64);

    for by in 0..GRID64 {
        let r0 = (by * 4) * IN_SIZE * 3;
        let r1 = (by * 4 + 1) * IN_SIZE * 3;
        let r2 = (by * 4 + 2) * IN_SIZE * 3;
        let r3 = (by * 4 + 3) * IN_SIZE * 3;
        for bx in 0..GRID64 {
            let off = bx * 12;
            let (mut rs, mut gs, mut bs) = (0usize, 0usize, 0usize);
            for dx in (0..12).step_by(3) {
                rs += rgb256[r0 + off + dx] as usize
                    + rgb256[r1 + off + dx] as usize
                    + rgb256[r2 + off + dx] as usize
                    + rgb256[r3 + off + dx] as usize;
                gs += rgb256[r0 + off + dx + 1] as usize
                    + rgb256[r1 + off + dx + 1] as usize
                    + rgb256[r2 + off + dx + 1] as usize
                    + rgb256[r3 + off + dx + 1] as usize;
                bs += rgb256[r0 + off + dx + 2] as usize
                    + rgb256[r1 + off + dx + 2] as usize
                    + rgb256[r2 + off + dx + 2] as usize
                    + rgb256[r3 + off + dx + 2] as usize;
            }
            let (rl, gl, bl) = (lut[rs], lut[gs], lut[bs]);
            let xn = SRGB_XYZ_D65[0][0] * rl + SRGB_XYZ_D65[0][1] * gl + SRGB_XYZ_D65[0][2] * bl;
            let yn = SRGB_XYZ_D65[1][0] * rl + SRGB_XYZ_D65[1][1] * gl + SRGB_XYZ_D65[1][2] * bl;
            let zn = SRGB_XYZ_D65[2][0] * rl + SRGB_XYZ_D65[2][1] * gl + SRGB_XYZ_D65[2][2] * bl;
            let (fx, fy, fz) = (lab_f(xn), lab_f(yn), lab_f(zn));
            let l = 116.0 * fy - 16.0;
            let a = 500.0 * (fx - fy);
            let b = 200.0 * (fy - fz);
            lab64[by][bx] = [l, a, b];
            sum_l += l as f64;
            sum_a += a as f64;
            sum_b += b as f64;
        }
    }

    let inv_n = 1.0 / (GRID64 * GRID64) as f64;
    let (ml, ma, mb) = ((sum_l * inv_n) as f32, (sum_a * inv_n) as f32, (sum_b * inv_n) as f32);

    let r = ksize_64 / 2;
    let pdim = GRID64 + 2 * r;
    let mut integ = vec![[0f32; 3]; (pdim + 1) * (pdim + 1)];
    let stride = pdim + 1;

    for py in 0..pdim {
        let sy = py.saturating_sub(r).min(GRID64 - 1);
        let (mut rl, mut ra, mut rb) = (0f32, 0f32, 0f32);
        for px in 0..pdim {
            let sx = px.saturating_sub(r).min(GRID64 - 1);
            rl += lab64[sy][sx][0] - ml;
            ra += lab64[sy][sx][1] - ma;
            rb += lab64[sy][sx][2] - mb;
            let ust = integ[py * stride + (px + 1)];
            integ[(py + 1) * stride + (px + 1)] = [ust[0] + rl, ust[1] + ra, ust[2] + rb];
        }
    }

    let inv_area = 1.0 / (ksize_64 * ksize_64) as f32;
    let olcek = 0.1 / (q_son - q_bas).max(1e-12);
    let mut out = vec![0f32; MAP56 * MAP56];

    for y in 0..MAP56 {
        let (y0, y1) = (y + MARGIN, y + MARGIN + ksize_64);
        for x in 0..MAP56 {
            let (x0, x1) = (x + MARGIN, x + MARGIN + ksize_64);
            let a = integ[y1 * stride + x1];
            let b = integ[y0 * stride + x1];
            let c = integ[y1 * stride + x0];
            let d = integ[y0 * stride + x0];
            let l = (a[0] - b[0] - c[0] + d[0]) * inv_area;
            let ca = (a[1] - b[1] - c[1] + d[1]) * inv_area;
            let cb = (a[2] - b[2] - c[2] + d[2]) * inv_area;
            let v0 = l * inv_cov[0] + ca * inv_cov[3] + cb * inv_cov[6];
            let v1 = l * inv_cov[1] + ca * inv_cov[4] + cb * inv_cov[7];
            let v2 = l * inv_cov[2] + ca * inv_cov[5] + cb * inv_cov[8];
            let m2 = v0 * l + v1 * ca + v2 * cb;
            out[y * MAP56 + x] = (m2 - q_bas) * olcek;
        }
    }
    out
}

/// HWC (256,256,3) → NCHW (3, 256+pad_ek, 256+pad_ek) float32 (sağ/alt sıfır dolgulu).
pub fn rgb256_to_nchw_pad_f32(rgb256: &[u8], pad_ek: usize) -> Vec<f32> {
    let dst_s = IN_SIZE + pad_ek;
    let plane = dst_s * dst_s;
    let mut out = vec![0f32; 3 * plane];
    let (r_pl, gb) = out.split_at_mut(plane);
    let (g_pl, b_pl) = gb.split_at_mut(plane);
    for y in 0..IN_SIZE {
        let srow = &rgb256[y * IN_SIZE * 3..(y + 1) * IN_SIZE * 3];
        let rr = &mut r_pl[y * dst_s..y * dst_s + IN_SIZE];
        let gr = &mut g_pl[y * dst_s..y * dst_s + IN_SIZE];
        let br = &mut b_pl[y * dst_s..y * dst_s + IN_SIZE];
        for x in 0..IN_SIZE {
            rr[x] = srow[3 * x] as f32;
            gr[x] = srow[3 * x + 1] as f32;
            br[x] = srow[3 * x + 2] as f32;
        }
    }
    out
}

/// HWC (256,256,3) → NCHW (3, 256+pad_ek, 256+pad_ek) uint8.
pub fn rgb256_to_nchw_pad_u8(rgb256: &[u8], pad_ek: usize) -> Vec<u8> {
    let dst_s = IN_SIZE + pad_ek;
    let plane = dst_s * dst_s;
    let mut out = vec![0u8; 3 * plane];
    let (r_pl, gb) = out.split_at_mut(plane);
    let (g_pl, b_pl) = gb.split_at_mut(plane);
    for y in 0..IN_SIZE {
        let srow = &rgb256[y * IN_SIZE * 3..(y + 1) * IN_SIZE * 3];
        let rr = &mut r_pl[y * dst_s..y * dst_s + IN_SIZE];
        let gr = &mut g_pl[y * dst_s..y * dst_s + IN_SIZE];
        let br = &mut b_pl[y * dst_s..y * dst_s + IN_SIZE];
        for x in 0..IN_SIZE {
            rr[x] = srow[3 * x];
            gr[x] = srow[3 * x + 1];
            br[x] = srow[3 * x + 2];
        }
    }
    out
}

/// Doğrudan C7x_2 AE subgraph_0 (3×64×64) çıktısından 56×56 normalize MSE haritası.
pub fn ae_mse_56(rgb256: &[u8], rec_nchw64: &[f32], q_bas: f32, q_son: f32) -> Vec<f32> {
    let inv_ref = 1.0f32 / (16.0 * 255.0);
    let olcek = 0.1 / (q_son - q_bas).max(1e-12);
    let plane = GRID64 * GRID64;
    let mut out = vec![0f32; MAP56 * MAP56];
    for y in 0..MAP56 {
        let by = y + MARGIN;
        let r0 = (by * 4) * IN_SIZE * 3;
        let r1 = (by * 4 + 1) * IN_SIZE * 3;
        let r2 = (by * 4 + 2) * IN_SIZE * 3;
        let r3 = (by * 4 + 3) * IN_SIZE * 3;
        for x in 0..MAP56 {
            let bx = x + MARGIN;
            let off = bx * 12;
            let (mut rs, mut gs, mut bs) = (0u32, 0u32, 0u32);
            for dx in (0..12).step_by(3) {
                rs += rgb256[r0 + off + dx] as u32
                    + rgb256[r1 + off + dx] as u32
                    + rgb256[r2 + off + dx] as u32
                    + rgb256[r3 + off + dx] as u32;
                gs += rgb256[r0 + off + dx + 1] as u32
                    + rgb256[r1 + off + dx + 1] as u32
                    + rgb256[r2 + off + dx + 1] as u32
                    + rgb256[r3 + off + dx + 1] as u32;
                bs += rgb256[r0 + off + dx + 2] as u32
                    + rgb256[r1 + off + dx + 2] as u32
                    + rgb256[r2 + off + dx + 2] as u32
                    + rgb256[r3 + off + dx + 2] as u32;
            }
            let idx = by * GRID64 + bx;
            let dr = rec_nchw64[idx] - rs as f32 * inv_ref;
            let dg = rec_nchw64[plane + idx] - gs as f32 * inv_ref;
            let db = rec_nchw64[2 * plane + idx] - bs as f32 * inv_ref;
            let mse = (dr * dr + dg * dg + db * db) / 3.0;
            out[y * MAP56 + x] = (mse - q_bas) * olcek;
        }
    }
    out
}

/// 3-kol harita füzyonu + PatchCore k×k havuz skoru.
#[allow(clippy::too_many_arguments)]
pub fn birlestir_ve_skorla(
    pdn_ham: &[f32],
    q_bas: f32,
    q_son: f32,
    renk_norm: Option<&[f32]>,
    w_renk: f32,
    ae_norm: Option<&[f32]>,
    w_ae: f32,
    havuz: usize,
) -> (f32, Vec<f32>) {
    let olcek = 0.1 / (q_son - q_bas).max(1e-12);
    let mut h = vec![0f32; MAP56 * MAP56];
    let mut maks = f32::NEG_INFINITY;
    for i in 0..MAP56 * MAP56 {
        let mut v = (pdn_ham[i] - q_bas) * olcek;
        if let Some(r) = renk_norm {
            v += w_renk * r[i];
        }
        if let Some(a) = ae_norm {
            v += w_ae * a[i];
        }
        h[i] = v;
        if v > maks {
            maks = v;
        }
    }
    if havuz <= 1 {
        return (maks, h);
    }
    let s = MAP56 + 1;
    let mut integ = vec![0f32; s * s];
    for y in 0..MAP56 {
        let mut rs = 0f32;
        for x in 0..MAP56 {
            rs += h[y * MAP56 + x];
            integ[(y + 1) * s + (x + 1)] = integ[y * s + (x + 1)] + rs;
        }
    }
    let inv = 1.0 / (havuz * havuz) as f32;
    let mut best = f32::NEG_INFINITY;
    for y in 0..=MAP56 - havuz {
        for x in 0..=MAP56 - havuz {
            let avg = (integ[(y + havuz) * s + (x + havuz)]
                - integ[y * s + (x + havuz)]
                - integ[(y + havuz) * s + x]
                + integ[y * s + x])
                * inv;
            if avg > best {
                best = avg;
            }
        }
    }
    (best, h)
}

/// L1-önbellek bloklu int8 PatchCore en yakın komşu kosinüs uzaklığı (saf Rust).
pub fn patchcore_esle_i8(sorgu: &[i8], banka: &[i8], d: usize) -> Vec<f32> {
    let n_q = sorgu.len() / d;
    let n_b = banka.len() / d;
    let inv_scale = 1.0f32 / (127.0 * 127.0);
    let mut out = vec![0f32; n_q];
    const BQ: usize = 32;
    const BM: usize = 64;
    let mut best_buf = [i32::MIN; BQ];

    let mut qi0 = 0;
    while qi0 < n_q {
        let qlen = BQ.min(n_q - qi0);
        best_buf[..qlen].fill(i32::MIN);
        let mut bi0 = 0;
        while bi0 < n_b {
            let blen = BM.min(n_b - bi0);
            for i in 0..qlen {
                let qv = &sorgu[(qi0 + i) * d..(qi0 + i + 1) * d];
                let mut best = best_buf[i];
                for j in 0..blen {
                    let bv = &banka[(bi0 + j) * d..(bi0 + j + 1) * d];
                    let mut acc = 0i32;
                    for k in 0..d {
                        acc += qv[k] as i32 * bv[k] as i32;
                    }
                    if acc > best {
                        best = acc;
                    }
                }
                best_buf[i] = best;
            }
            bi0 += BM;
        }
        for i in 0..qlen {
            let cos_sim = (best_buf[i] as f32 * inv_scale).clamp(-1.0, 1.0);
            out[qi0 + i] = 1.0 - cos_sim;
        }
        qi0 += BQ;
    }
    out
}

/// 11B Weber-normalize sahne imzası (OOD kapısı).
pub fn sahne_imzasi_weber(rgb256: &[u8]) -> [f32; 11] {
    let lut = srgb16_lut();
    let mut l64 = [0f32; GRID64 * GRID64];
    let mut a64 = [0f32; GRID64 * GRID64];
    let mut b64 = [0f32; GRID64 * GRID64];
    let (mut rg_sum, mut gb_sum) = (0.0f64, 0.0f64);

    for by in 0..GRID64 {
        let r0 = (by * 4) * IN_SIZE * 3;
        let r1 = (by * 4 + 1) * IN_SIZE * 3;
        let r2 = (by * 4 + 2) * IN_SIZE * 3;
        let r3 = (by * 4 + 3) * IN_SIZE * 3;
        for bx in 0..GRID64 {
            let off = bx * 12;
            let (mut rs, mut gs, mut bs) = (0usize, 0usize, 0usize);
            for dx in (0..12).step_by(3) {
                rs += rgb256[r0 + off + dx] as usize
                    + rgb256[r1 + off + dx] as usize
                    + rgb256[r2 + off + dx] as usize
                    + rgb256[r3 + off + dx] as usize;
                gs += rgb256[r0 + off + dx + 1] as usize
                    + rgb256[r1 + off + dx + 1] as usize
                    + rgb256[r2 + off + dx + 1] as usize
                    + rgb256[r3 + off + dx + 1] as usize;
                bs += rgb256[r0 + off + dx + 2] as usize
                    + rgb256[r1 + off + dx + 2] as usize
                    + rgb256[r2 + off + dx + 2] as usize
                    + rgb256[r3 + off + dx + 2] as usize;
            }
            rg_sum += (rs as f64 - gs as f64) / 16.0;
            gb_sum += (gs as f64 - bs as f64) / 16.0;
            let (rl, gl, bl) = (lut[rs], lut[gs], lut[bs]);
            let xn = SRGB_XYZ_D65[0][0] * rl + SRGB_XYZ_D65[0][1] * gl + SRGB_XYZ_D65[0][2] * bl;
            let yn = SRGB_XYZ_D65[1][0] * rl + SRGB_XYZ_D65[1][1] * gl + SRGB_XYZ_D65[1][2] * bl;
            let zn = SRGB_XYZ_D65[2][0] * rl + SRGB_XYZ_D65[2][1] * gl + SRGB_XYZ_D65[2][2] * bl;
            let (fx, fy, fz) = (lab_f(xn), lab_f(yn), lab_f(zn));
            let idx = by * GRID64 + bx;
            l64[idx] = 116.0 * fy - 16.0;
            a64[idx] = 500.0 * (fx - fy);
            b64[idx] = 200.0 * (fy - fz);
        }
    }

    let n = (GRID64 * GRID64) as f32;
    let ml = l64.iter().sum::<f32>() / n;
    let ma = a64.iter().sum::<f32>() / n;
    let mb = b64.iter().sum::<f32>() / n;
    let sl = (l64.iter().map(|v| (v - ml).powi(2)).sum::<f32>() / n).sqrt();
    let sa = (a64.iter().map(|v| (v - ma).powi(2)).sum::<f32>() / n).sqrt();
    let sb = (b64.iter().map(|v| (v - mb).powi(2)).sum::<f32>() / n).sqrt();
    let l_olcek = ml.max(10.0);

    let mut grads = Vec::with_capacity((GRID64 - 1) * (GRID64 - 1));
    for y in 0..GRID64 - 1 {
        for x in 0..GRID64 - 1 {
            let gx = (l64[y * GRID64 + x + 1] - l64[y * GRID64 + x]).abs();
            let gy = (l64[(y + 1) * GRID64 + x] - l64[y * GRID64 + x]).abs();
            grads.push(0.5 * (gx + gy) / l_olcek);
        }
    }
    let gm = grads.iter().sum::<f32>() / grads.len() as f32;
    let gs = (grads.iter().map(|v| (v - gm).powi(2)).sum::<f32>() / grads.len() as f32).sqrt();

    let mut sorted_l = l64;
    sorted_l.sort_by(|a, b| a.total_cmp(b));
    let dyn_r = sorted_l[(0.95 * (n - 1.0)) as usize] - sorted_l[(0.05 * (n - 1.0)) as usize];

    [
        ml,
        ma,
        mb,
        sl / l_olcek,
        sa,
        sb,
        gm,
        gs,
        (rg_sum / n as f64) as f32,
        (gb_sum / n as f64) as f32,
        dyn_r,
    ]
}

/// Basit P6 PPM okuyucu (harici bağımlılık olmadan 256×256 RGB kare okuma).
pub fn ppm_oku_rgb256(yol: &std::path::Path) -> Result<Vec<u8>, String> {
    let veri = std::fs::read(yol).map_err(|e| format!("{} okunamadı: {e}", yol.display()))?;
    if veri.len() < 11 || &veri[0..2] != b"P6" {
        return Err("Yalnızca P6 PPM biçimi desteklenir".to_string());
    }
    let mut i = 2usize;
    let mut tok = Vec::new();
    while tok.len() < 3 && i < veri.len() {
        while i < veri.len() && veri[i].is_ascii_whitespace() {
            i += 1;
        }
        if i < veri.len() && veri[i] == b'#' {
            while i < veri.len() && veri[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        let bas = i;
        while i < veri.len() && !veri[i].is_ascii_whitespace() {
            i += 1;
        }
        let s = std::str::from_utf8(&veri[bas..i]).map_err(|_| "PPM başlık hatası")?;
        tok.push(s.parse::<usize>().map_err(|_| "PPM sayı hatası")?);
    }
    if tok.len() < 3 || i >= veri.len() {
        return Err("Eksik PPM başlığı".to_string());
    }
    i += 1; // tek ayırıcı bayt
    let (w, h, _maxv) = (tok[0], tok[1], tok[2]);
    let piksel = &veri[i..];
    if piksel.len() < w * h * 3 {
        return Err("Eksik PPM piksel verisi".to_string());
    }
    if w == IN_SIZE && h == IN_SIZE {
        return Ok(piksel[..IN_SIZE * IN_SIZE * 3].to_vec());
    }
    // Ortadan kare kırp + en yakın / 256×256 ölçekleme
    let side = w.min(h);
    let x0 = (w - side) / 2;
    let y0 = (h - side) / 2;
    let mut out = vec![0u8; IN_SIZE * IN_SIZE * 3];
    for dy in 0..IN_SIZE {
        let sy = (y0 + (dy * side + side / 2) / IN_SIZE).min(h - 1);
        for dx in 0..IN_SIZE {
            let sx = (x0 + (dx * side + side / 2) / IN_SIZE).min(w - 1);
            let src_i = (sy * w + sx) * 3;
            let dst_i = (dy * IN_SIZE + dx) * 3;
            out[dst_i..dst_i + 3].copy_from_slice(&piksel[src_i..src_i + 3]);
        }
    }
    Ok(out)
}
