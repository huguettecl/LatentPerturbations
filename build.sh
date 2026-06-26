#!/usr/bin/env bash
# =============================================================================
# build.sh — Configure, build, and install Latent Perturbations
# -----------------------------------------------------------------------------
# Usage:
#   ./build.sh [options]
#
#   -d          Debug build
#   -l <path>   Override the LibTorch root directory (default: ~/Downloads/libtorch)
#   -j <path>   Override the JUCE root directory     (default: ~/JUCE)
#   -h          Print this help and exit
#
# On success the artefacts are:
#   macOS  → ~/Library/Audio/Plug-Ins/VST3/LatentPerturbations.vst3
#            Builds/<cfg>/LatentPerturbations_artefacts/<Config>/Standalone/LatentPerturbations.app
# =============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LIBTORCH_DIR="${HOME}/Downloads/libtorch"
JUCE_DIR="${HOME}/JUCE"
BUILD_CONFIG="Release"
BUILD_DIR_NAME="cmake-release"

print_usage() {
    cat <<EOF
Usage: $(basename "$0") [-d] [-l <libtorch_path>] [-j <juce_path>] [-h]

  -d            Debug build
  -l <path>     Path to the LibTorch root (default: ${LIBTORCH_DIR})
  -j <path>     Path to the JUCE root     (default: ${JUCE_DIR})
  -h            Print this help and exit
EOF
}

while getopts ":dl:j:h" opt; do
    case "${opt}" in
        d) BUILD_CONFIG="Debug"; BUILD_DIR_NAME="cmake-debug" ;;
        l) LIBTORCH_DIR="${OPTARG}" ;;
        j) JUCE_DIR="${OPTARG}" ;;
        h) print_usage; exit 0 ;;
        :) echo "Option -${OPTARG} requires an argument."; print_usage; exit 1 ;;
        *) echo "Unknown option: -${OPTARG}"; print_usage; exit 1 ;;
    esac
done

validate_paths() {
    local ok=true
    if [[ ! -f "${LIBTORCH_DIR}/share/cmake/Torch/TorchConfig.cmake" ]]; then
        echo "✖ LibTorch CMake config not found under: ${LIBTORCH_DIR}"
        echo "  Download a pre-built LibTorch from https://pytorch.org/get-started/locally/"
        ok=false
    fi
    if [[ ! -f "${JUCE_DIR}/CMakeLists.txt" ]]; then
        echo "✖ JUCE CMakeLists.txt not found under: ${JUCE_DIR}"
        ok=false
    fi
    [[ "${ok}" == true ]]
}

run_cmake_build() {
    local build_dir="${SCRIPT_DIR}/Builds/${BUILD_DIR_NAME}"
    echo ""
    echo "=== Configuring LatentPerturbations (${BUILD_CONFIG}) ==="

    local cmake_args=(
        -S "${SCRIPT_DIR}"
        -B "${build_dir}"
        -DCMAKE_BUILD_TYPE="${BUILD_CONFIG}"
        -DLIBTORCH_DIR="${LIBTORCH_DIR}"
        -DJUCE_DIR="${JUCE_DIR}"
    )

    if [[ "$(uname -s)" == "Darwin" ]]; then
        local sdk_path
        if sdk_path=$(xcrun --show-sdk-path 2>/dev/null); then
            cmake_args+=(-DCMAKE_OSX_SYSROOT="${sdk_path}")
        fi
    fi

    cmake "${cmake_args[@]}"
    echo ""
    echo "=== Building (${BUILD_CONFIG}) ==="
    cmake --build "${build_dir}" --config "${BUILD_CONFIG}" --parallel
}

install_vst3() {
    local artefact_root="${SCRIPT_DIR}/Builds/${BUILD_DIR_NAME}/LatentPerturbations_artefacts/${BUILD_CONFIG}"
    local src="${artefact_root}/VST3/LatentPerturbations.vst3"
    [[ -e "${src}" ]] || { echo "⚠ VST3 artefact not found: ${src}"; return 0; }

    local dest_dir
    case "$(uname -s)" in
        Darwin) dest_dir="${HOME}/Library/Audio/Plug-Ins/VST3" ;;
        Linux)  dest_dir="${HOME}/.vst3" ;;
        *)      echo "⚠ Skipping VST3 install on this OS."; return 0 ;;
    esac

    mkdir -p "${dest_dir}"
    echo "=== Installing LatentPerturbations.vst3 → ${dest_dir} ==="
    rm -rf "${dest_dir}/LatentPerturbations.vst3"
    cp -R "${src}" "${dest_dir}/"
    echo "✔ Installed."
}

resign_libtorch_dylibs() {
    [[ "$(uname -s)" == "Darwin" ]] || return 0
    command -v codesign >/dev/null 2>&1 || return 0
    echo "=== Re-signing LibTorch dylibs ==="
    while IFS= read -r dylib; do
        codesign --force --sign - "${dylib}" 2>/dev/null || \
            echo "  ⚠ Could not sign: $(basename "${dylib}")"
    done < <(find "${LIBTORCH_DIR}/lib" -maxdepth 1 -name "*.dylib" 2>/dev/null)
}

echo "LatentPerturbations build script"
echo "  LibTorch : ${LIBTORCH_DIR}"
echo "  JUCE     : ${JUCE_DIR}"
echo "  Config   : ${BUILD_CONFIG}"
echo ""

validate_paths || exit 1
run_cmake_build
install_vst3
resign_libtorch_dylibs

echo ""
echo "✔ Build complete."
