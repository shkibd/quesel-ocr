#!/bin/bash
# Android arm64-v8a build: ncnn-android (CPU+Vulkan) + opencv-mobile static libs,
# static OpenMP, one self-contained executable.
# QUESEL_OCR_TESS=ON adds the Tesseract readers (run scripts/fetch_deps.sh --tess first).
set -euo pipefail

D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$D/.." && pwd)
NDK=${ANDROID_NDK_HOME:-${ANDROID_NDK:-$HOME/Android/Sdk/ndk/android-ndk-r30}}
BUILD=${BUILD_DIR:-$D/build-android}

cmake -S "$D" -B "$BUILD" -G Ninja \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM=android-28 \
    -DCMAKE_BUILD_TYPE=Release \
    -DQUESEL_OCR_ANDROID=ON \
    -Dncnn_DIR="$ROOT/third_party/ncnn-android/lib/cmake/ncnn" \
    -DQUESEL_OCR_OCV_ROOT="$ROOT/third_party/opencv-mobile/sdk/native" \
    -DQUESEL_OCR_MNN=OFF -DQUESEL_OCR_TESS="${QUESEL_OCR_TESS:-OFF}" \
    -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH
cmake --build "$BUILD" -j "$(nproc)"
echo "built $BUILD/quesel_ocr_cli"
file "$BUILD/quesel_ocr_cli"
