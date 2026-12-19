#!/bin/bash
# Build Leptonica + Tesseract as static libraries with no optional dependencies,
# for the host and for Android arm64-v8a (same NDK/API as engine/build_android.sh).
#
#   tools/build_tess.sh host
#   tools/build_tess.sh android
#   tools/build_tess.sh all
#
# Installs:
#   third_party/tess-host/    include/, lib/libtesseract.a, lib/libleptonica.a
#   third_party/tess-android/ same for arm64-v8a
# Build trees:
#   third_party/build-tess-host/{leptonica,tesseract}
#   third_party/build-tess-android/{leptonica,tesseract}
set -euo pipefail

D=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$D/.." && pwd)
NDK=${ANDROID_NDK_HOME:-${ANDROID_NDK:-$HOME/Android/Sdk/ndk/android-ndk-r30}}
JOBS=${JOBS:-4}
NICE=${NICE:-nice -n 10}

what=${1:-all}
case "$what" in
    host|android|all) ;;
    *) echo "usage: $0 [host|android|all]" >&2; exit 2 ;;
esac

lept_cmake_common=(
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_SHARED_LIBS=OFF
    -DBUILD_PROG=OFF
    -DSW_BUILD=OFF
    -DENABLE_ZLIB=OFF
    -DENABLE_PNG=OFF
    -DENABLE_GIF=OFF
    -DENABLE_JPEG=OFF
    -DENABLE_TIFF=OFF
    -DENABLE_WEBP=OFF
    -DENABLE_OPENJPEG=OFF
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
)
tess_cmake_common=(
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_SHARED_LIBS=OFF
    -DBUILD_TRAINING_TOOLS=OFF
    -DBUILD_TESTS=OFF
    -DGRAPHICS_DISABLED=ON
    -DDISABLED_LEGACY_ENGINE=ON
    -DOPENMP_BUILD=OFF
    -DDISABLE_TIFF=ON
    -DDISABLE_ARCHIVE=ON
    -DDISABLE_CURL=ON
    -DINSTALL_CONFIGS=OFF
    -DENABLE_LTO=OFF
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON
    # Tesseract's DebugPixa constructor loads an embedded TIFF font through
    # Leptonica on every Init; we build Leptonica without TIFF, so disable it
    # (otherwise every worker prints pixReadMemTiff/bmfCreate errors).
    # Keeping ImageData as Pix avoids a PNG/PNM encode+decode per recognised
    # line (Leptonica has no PNG support in this build).
    "-DCMAKE_CXX_FLAGS=-DTESSERACT_DISABLE_DEBUG_FONTS -DTESSERACT_IMAGEDATA_AS_PIX"
)

# Tesseract 5.5's Android branch wants a CpuFeaturesNdkCompat CMake package
# (the NDK ships sources/android/cpufeatures but no package config).  Build the
# tiny static library and a package config in the build tree.
prepare_ndk_compat() {  # $1 = build tree
    local build=$1
    local compat="$build/cmake/CpuFeaturesNdkCompat"
    local src="$NDK/sources/android/cpufeatures"
    local cc
    cc=$(echo "$NDK"/toolchains/llvm/prebuilt/*/bin/aarch64-linux-android28-clang)
    local ar
    ar=$(echo "$NDK"/toolchains/llvm/prebuilt/*/bin/llvm-ar)
    mkdir -p "$compat/lib/cmake/CpuFeaturesNdkCompat" "$compat/include/ndk_compat"
    cp "$src/cpu-features.h" "$compat/include/ndk_compat/"
    "$cc" -O2 -fPIC -c "$src/cpu-features.c" -I"$src" -o "$compat/cpu-features.o"
    "$ar" rcs "$compat/lib/libcpufeatures.a" "$compat/cpu-features.o"
    cat > "$compat/lib/cmake/CpuFeaturesNdkCompat/CpuFeaturesNdkCompatConfig.cmake" <<'EOF'
if(NOT TARGET CpuFeatures::ndk_compat)
  add_library(CpuFeatures::ndk_compat STATIC IMPORTED)
  set_target_properties(CpuFeatures::ndk_compat PROPERTIES
    IMPORTED_LOCATION "${CMAKE_CURRENT_LIST_DIR}/../../libcpufeatures.a"
    INTERFACE_INCLUDE_DIRECTORIES "${CMAKE_CURRENT_LIST_DIR}/../../../include/ndk_compat")
endif()
EOF
}

build_one() {  # $1 = host|android
    local plat=$1
    local prefix="$ROOT/third_party/tess-$plat"
    local build="$ROOT/third_party/build-tess-$plat"
    local toolchain=()
    if [ "$plat" = android ]; then
        toolchain=(
            -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake"
            -DANDROID_ABI=arm64-v8a
            -DANDROID_PLATFORM=android-28
            -DCMAKE_FIND_ROOT_PATH_MODE_PACKAGE=BOTH
            # tesseract's CMakeLists still runs a try_run() leptonica-TIFF
            # probe in cross builds even with DISABLE_TIFF=ON; give it the
            # cache answer (1 = no TIFF support, which is what we build).
            -DLEPT_TIFF_RESULT=1
            -DCpuFeaturesNdkCompat_DIR="$build/cmake/CpuFeaturesNdkCompat/lib/cmake/CpuFeaturesNdkCompat"
        )
        prepare_ndk_compat "$build"
    fi

    echo "== leptonica ($plat)"
    $NICE cmake -S "$ROOT/third_party/src/leptonica" -B "$build/leptonica" \
        "${lept_cmake_common[@]}" "${toolchain[@]}" \
        -DCMAKE_INSTALL_PREFIX="$prefix"
    $NICE cmake --build "$build/leptonica" -j "$JOBS"
    cmake --install "$build/leptonica"

    echo "== tesseract ($plat)"
    $NICE cmake -S "$ROOT/third_party/src/tesseract" -B "$build/tesseract" \
        "${tess_cmake_common[@]}" "${toolchain[@]}" \
        -DCMAKE_INSTALL_PREFIX="$prefix" \
        -DLeptonica_DIR="$prefix/lib/cmake/leptonica"
    $NICE cmake --build "$build/tesseract" -j "$JOBS"
    cmake --install "$build/tesseract"

    ls -l "$prefix/lib/libtesseract.a" "$prefix/lib/libleptonica.a"
}

[ "$what" = android ] || build_one host
[ "$what" = host ] || build_one android
echo "done: $what"
