#!/bin/bash
# Host (x86_64 Linux) build: ncnn-host static libs + the system OpenCV shared
# libraries. Builds the test CLI and the unit tests (ctest).
# QUESEL_OCR_TESS=ON adds the Tesseract readers (run scripts/fetch_deps.sh --tess first).
set -euo pipefail

D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$D/.." && pwd)
BUILD=${BUILD_DIR:-$D/build-host}

cmake -S "$D" -B "$BUILD" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release \
    -DQUESEL_OCR_ANDROID=OFF \
    -Dncnn_DIR="$ROOT/third_party/ncnn-host/lib/cmake/ncnn" \
    -DQUESEL_OCR_MNN=OFF -DQUESEL_OCR_TESS="${QUESEL_OCR_TESS:-OFF}"
cmake --build "$BUILD" -j "$(nproc)"
echo "built $BUILD/quesel_ocr_cli"
