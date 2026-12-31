#!/usr/bin/env bash
# GemDenetim v5 yerel C/NEON ve doğrudan TIDL-RT ortak kütüphanelerini derler.
# Hem T3 Gemstone O1 (aarch64 Cortex-A53 + NEON) hem x86_64 geliştirme bilgisayarında çalışır.
set -euo pipefail

DIZIN="$(cd "$(dirname "$0")" && pwd)"
ARCH="$(uname -m)"

if [ "$ARCH" = "aarch64" ]; then
    ARCH_FLAGS="-mcpu=cortex-a53"
elif [ "$ARCH" = "x86_64" ]; then
    ARCH_FLAGS="-march=native"
else
    ARCH_FLAGS=""
fi

CFLAGS="-O3 ${ARCH_FLAGS} -fno-math-errno -fno-trapping-math -Wall -Wextra -Werror"

echo "[gemdenetim-v6] Derleniyor (${ARCH}): libgem_hizli.so + libgem_tidl_rt.so + gemdenetim_c_rt + gemdenetim_v6_canli"
gcc ${CFLAGS} -fPIC -shared -o "${DIZIN}/libgem_hizli.so" "${DIZIN}/gem_hizli.c" -lpthread -lm
gcc ${CFLAGS} -fPIC -shared -o "${DIZIN}/libgem_tidl_rt.so" "${DIZIN}/gem_tidl_rt.c" -ldl
gcc ${CFLAGS} -o "${DIZIN}/gemdenetim_c_rt" "${DIZIN}/gem_cli.c" "${DIZIN}/gem_hizli.c" "${DIZIN}/gem_tidl_rt.c" -ldl -lpthread -lm
gcc ${CFLAGS} -o "${DIZIN}/gemdenetim_v6_canli" "${DIZIN}/gem_v6_canli.c" "${DIZIN}/gem_hizli.c" "${DIZIN}/gem_tidl_rt.c" "${DIZIN}/gem_jpeg.c" -ldl -lpthread -lm

ls -lh "${DIZIN}/libgem_hizli.so" "${DIZIN}/libgem_tidl_rt.so" "${DIZIN}/gemdenetim_c_rt" "${DIZIN}/gemdenetim_v6_canli"
