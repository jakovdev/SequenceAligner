#!/usr/bin/env bash
set -euo pipefail

BASE_ARCHS=("native")
BUILD_DIR="${PWD}/build"
CMAKE="cmake"
COMPILER_ARGS=()
mkdir -p "${BUILD_DIR}"

for arg in "$@"; do
    if [[ "$arg" == "all" ]]; then
        BASE_ARCHS=("x86-64" "x86-64-v2" "x86-64-v3" "x86-64-v4")
        break
    fi
done

if [[ "$OSTYPE" == "linux-gnu"* ]]; then
    for arg in "$@"; do
        if [[ "$arg" == "cross" || "$arg" == "mingw" ]]; then
            COMPILER_ARGS=(--toolchain "${PWD}/script/BuildMingwClang.cmake")
            break
        fi
    done
elif [ "$MSYSTEM" == "UCRT64" ]; then
    if ! command -v clang &> /dev/null; then
        echo ""
        echo "Clang not detected. Will not build anything."
        echo "Please install the following packages:"
        echo ""
        echo "pacman -Syu"
        echo "pacman -S --needed mingw-w64-ucrt-x86_64-clang mingw-w64-ucrt-x86_64-lld mingw-w64-ucrt-x86_64-cmake mingw-w64-ucrt-x86_64-ninja mingw-w64-ucrt-x86_64-hdf5 mingw-w64-ucrt-x86_64-zlib"
        exit 1
    fi
    COMPILER_ARGS=(-DCMAKE_C_COMPILER=clang)
else
    echo "Unknown platform: $OSTYPE"
    exit 1
fi

for arch in "${BASE_ARCHS[@]}"; do
    echo ""

    build_subdir="${BUILD_DIR}/${arch}"
    rm -rf "${build_subdir}"
    mkdir -p "${build_subdir}"

    cmake -S . -B "${build_subdir}" -G Ninja -DARCH_LEVEL="${arch}" \
        ${COMPILER_ARGS[@]+"${COMPILER_ARGS[@]}"}
    cmake --build "${build_subdir}" -- -j $(nproc)
    (cd "${build_subdir}" && cpack)
done

echo ""
echo "Done."
