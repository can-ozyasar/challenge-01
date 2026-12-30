#!/usr/bin/env bash
# GemDenetim v5 — T3 Gemstone O1 (aarch64) Tek Komutluk Kapsamlı Donanım Kıyaslama Betiği.
#
# Kullanım (T3 Gemstone O1 üzerinde):
#   sudo -s
#   source /opt/t3-edgeai-env
#   cd ~/challenge-01/takimlar/gemdenetim
#   bash training/o1_v5_tam_kiyas.sh
set -euo pipefail

TAKIM="$(cd "$(dirname "$0")/.." && pwd)"
cd "$TAKIM"
OUT="docs/v5_o1_canli_kiyas.txt"

echo "=== GemDenetim v5 — T3 Gemstone O1 Canlı Donanım Kıyaslaması ($(date -Iseconds)) ===" | tee "$OUT"
uname -a | tee -a "$OUT"

echo -e "\n[1/5] Yerel C/NEON + Doğrudan TIDL-RT derleme (Cortex-A53)..." | tee -a "$OUT"
bash src/native/derle.sh | tee -a "$OUT"

echo -e "\n[2/5] Salt-C Doğrudan TIDL-RT ABI, Tek-C7x, 3-Kol ve Çift-C7x ölçümleri..." | tee -a "$OUT"
./src/native/gemdenetim_c_rt abi-kontrol model | tee -a "$OUT"
./src/native/gemdenetim_c_rt hiz-testi 50 | tee -a "$OUT"
./src/native/gemdenetim_c_rt kart-olcum model --tek --tekrar 50 | tee -a "$OUT"
./src/native/gemdenetim_c_rt kart-olcum model --uc-kol --tekrar 50 | tee -a "$OUT"
./src/native/gemdenetim_c_rt kart-olcum model --cift --tekrar 80 | tee -a "$OUT"

if [ -d "model/artifacts/int8_u8" ]; then
    echo -e "\n[2b] uint8 doğrudan girişli C7x ölçümleri..." | tee -a "$OUT"
    ./src/native/gemdenetim_c_rt kart-olcum model --tek --uint8 --artifacts artifacts/int8_u8 --tekrar 50 | tee -a "$OUT"
    ./src/native/gemdenetim_c_rt kart-olcum model --cift --uint8 --artifacts artifacts/int8_u8 --tekrar 80 | tee -a "$OUT"
fi

if command -v cargo >/dev/null 2>&1; then
    echo -e "\n[3/5] Sıfır-Python/ORT Rust (gemdenetim-rt) çevrimdışı derleme ve canlı ölçüm..." | tee -a "$OUT"
    ( cd src/rust/gemdenetim_rt && cargo build --release --offline ) | tee -a "$OUT"
    ./src/rust/gemdenetim_rt/target/release/gemdenetim-rt abi-kontrol model | tee -a "$OUT"
    ./src/rust/gemdenetim_rt/target/release/gemdenetim-rt hiz-testi 50 | tee -a "$OUT"
    ./src/rust/gemdenetim_rt/target/release/gemdenetim-rt kart-olcum model --tek --tekrar 50 | tee -a "$OUT"
    ./src/rust/gemdenetim_rt/target/release/gemdenetim-rt kart-olcum model --uc-kol --tekrar 50 | tee -a "$OUT"
    ./src/rust/gemdenetim_rt/target/release/gemdenetim-rt kart-olcum model --cift --tekrar 80 | tee -a "$OUT"
else
    echo -e "\n[3/5] Rust (cargo) bu imajda kurulu değil; salt-C (gemdenetim_c_rt) kullanıldı." | tee -a "$OUT"
fi

echo -e "\n[4/5] Python v5 Doğrulama (C/NEON eşlik, OOD, Adaptasyon, Canlı Direct TIDL-RT)..." | tee -a "$OUT"
python3 training/v5_donanim_testi.py --kart --tekrar 50 | tee -a "$OUT"

echo -e "\n[5/5] Sağlık & Şablon Denetimi..." | tee -a "$OUT"
python3 src/saglik_kontrol.py | tee -a "$OUT"
echo "Tamamlandı! Çıktı: $OUT ve docs/v5_donanim_sonuc.json" | tee -a "$OUT"
