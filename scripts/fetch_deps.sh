#!/bin/bash
# Fetch and build the third-party dependencies into third_party/, pinned to the exact
# versions the engine was tuned and measured with.
#
#   scripts/fetch_deps.sh            ncnn (host + Android), opencv-mobile (Android)
#   scripts/fetch_deps.sh --tess     also Leptonica + Tesseract (host + Android) for the
#                                    17 Tesseract scripts (QUESEL_OCR_TESS=ON)
#
# Results (what engine/build_host.sh and engine/build_android.sh expect):
#   third_party/ncnn-host/        ncnn static lib, CMake package (lib/cmake/ncnn)
#   third_party/ncnn-android/     same for arm64-v8a (CPU + Vulkan build, as measured)
#   third_party/opencv-mobile/    opencv-mobile 4.14.0 Android SDK (sdk/native/...)
#   third_party/tess-{host,android}/   with --tess
#
# Needs: curl, unzip, tar, cmake >= 3.20, ninja, a C++17 compiler, and the Android NDK
# (ANDROID_NDK_HOME, default ~/Android/Sdk/ndk/android-ndk-r30). The host engine build
# also needs a system OpenCV (core, imgproc, imgcodecs) for the test CLI.
# Set NCNN_VULKAN=OFF for a smaller CPU-only Android ncnn (the profiles do not use Vulkan).
set -euo pipefail

D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$D/.." && pwd)
TP=$ROOT/third_party
DL=$TP/dl
NDK=${ANDROID_NDK_HOME:-${ANDROID_NDK:-$HOME/Android/Sdk/ndk/android-ndk-r30}}
JOBS=${JOBS:-$(nproc)}
NCNN_VULKAN=${NCNN_VULKAN:-ON}
WITH_TESS=0
[ "${1:-}" = "--tess" ] && WITH_TESS=1

NCNN_TAG=20261020
NCNN_ZIP=ncnn-$NCNN_TAG-full-source.zip
NCNN_SHA=699d9acc67489eee0993a551ca1ebc247bbf0f4e33babe1dec810e6a9a52b988
OCV_TAG=v38
OCV_ZIP=opencv-mobile-4.14.0-android.zip
OCV_SHA=2169b7cf49dcd8c314ea99efaa8106ce5de282ab01835cf34df08ed133cbbc9f
LEPT_TAG=1.85.0
TESS_TAG=5.5.1

mkdir -p "$DL"

fetch() {  # url file sha256
    local url=$1 out=$DL/$2 sha=$3
    if [ ! -f "$out" ]; then
        echo "download $url"
        curl -fL --retry 3 -o "$out.part" "$url"
        mv "$out.part" "$out"
    fi
    local got
    got=$(sha256sum "$out" | cut -d' ' -f1)
    if [ -n "$sha" ] && [ "$got" != "$sha" ]; then
        echo "sha256 mismatch for $out: $got (expected $sha)" >&2
        exit 1
    fi
    echo "ok $2 $got"
}

[ -d "$NDK" ] || { echo "Android NDK not found at $NDK (set ANDROID_NDK_HOME)" >&2; exit 1; }

# ncnn: official full-source release, built like the measured binaries.
fetch https://github.com/Tencent/ncnn/releases/download/$NCNN_TAG/$NCNN_ZIP $NCNN_ZIP $NCNN_SHA
if [ ! -d "$TP/ncnn-src" ]; then
    rm -rf "$TP/ncnn-src.tmp"; mkdir -p "$TP/ncnn-src.tmp"
    unzip -q "$DL/$NCNN_ZIP" -d "$TP/ncnn-src.tmp"
    mv "$TP/ncnn-src.tmp" "$TP/ncnn-src"
fi
if [ ! -f "$TP/ncnn-android/lib/cmake/ncnn/ncnnConfig.cmake" ]; then
    cmake -S "$TP/ncnn-src" -B "$TP/build-ncnn-android" -G Ninja \
        -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-28 -DCMAKE_BUILD_TYPE=Release \
        -DNCNN_VULKAN="$NCNN_VULKAN" -DNCNN_SHARED_LIB=OFF -DNCNN_BUILD_TOOLS=OFF \
        -DNCNN_BUILD_EXAMPLES=OFF -DNCNN_BUILD_TESTS=OFF -DNCNN_BUILD_BENCHMARK=OFF \
        -DCMAKE_INSTALL_PREFIX="$TP/ncnn-android"
    cmake --build "$TP/build-ncnn-android" -j "$JOBS"
    cmake --install "$TP/build-ncnn-android"
fi
if [ ! -f "$TP/ncnn-host/lib/cmake/ncnn/ncnnConfig.cmake" ]; then
    cmake -S "$TP/ncnn-src" -B "$TP/build-ncnn-host" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DNCNN_VULKAN=OFF -DNCNN_BUILD_TOOLS=OFF -DNCNN_BUILD_EXAMPLES=OFF \
        -DNCNN_BUILD_TESTS=OFF -DNCNN_BUILD_BENCHMARK=OFF \
        -DCMAKE_INSTALL_PREFIX="$TP/ncnn-host"
    cmake --build "$TP/build-ncnn-host" -j "$JOBS"
    cmake --install "$TP/build-ncnn-host"
fi

# opencv-mobile: prebuilt Android SDK (core, imgproc, ...; BSD/Apache-2.0).
fetch https://github.com/nihui/opencv-mobile/releases/download/$OCV_TAG/$OCV_ZIP $OCV_ZIP $OCV_SHA
if [ ! -d "$TP/opencv-mobile/sdk/native" ]; then
    rm -rf "$TP/opencv-mobile.tmp"; mkdir -p "$TP/opencv-mobile.tmp"
    unzip -q "$DL/$OCV_ZIP" -d "$TP/opencv-mobile.tmp"
    mv "$TP/opencv-mobile.tmp/opencv-mobile-4.14.0-android" "$TP/opencv-mobile"
    rm -rf "$TP/opencv-mobile.tmp"
fi

# Leptonica + Tesseract (optional): source tarballs of the release tags.
if [ $WITH_TESS = 1 ]; then
    fetch https://github.com/DanBloomberg/leptonica/archive/refs/tags/$LEPT_TAG.tar.gz \
        leptonica-$LEPT_TAG.tar.gz c01376bce0379d4ea4bc2ec5d5cbddaa49e2f06f88242619ab8c059e21adf233
    fetch https://github.com/tesseract-ocr/tesseract/archive/refs/tags/$TESS_TAG.tar.gz \
        tesseract-$TESS_TAG.tar.gz a7a3f2a7420cb6a6a94d80c24163e183cf1d2f1bed2df3bbc397c81808a57237
    mkdir -p "$TP/src"
    [ -d "$TP/src/leptonica" ] || { tar -xzf "$DL/leptonica-$LEPT_TAG.tar.gz" -C "$TP/src" &&
        mv "$TP/src/leptonica-$LEPT_TAG" "$TP/src/leptonica"; }
    [ -d "$TP/src/tesseract" ] || { tar -xzf "$DL/tesseract-$TESS_TAG.tar.gz" -C "$TP/src" &&
        mv "$TP/src/tesseract-$TESS_TAG" "$TP/src/tesseract"; }
    ANDROID_NDK_HOME=$NDK JOBS=$JOBS NICE= "$D/build_tess.sh" all
fi
echo "dependencies ready in $TP"
