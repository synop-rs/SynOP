#!/usr/bin/env bash
set -euo pipefail

# Build and stage C/C++20 headers, generated ABI header, and native `synop-ffi`
# binaries into the Unreal Engine 5 plugin at unreal/Plugins/SynOP/.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PLUGIN_DIR="${ROOT_DIR}/unreal/Plugins/SynOP"
UPLUGIN_FILE="${PLUGIN_DIR}/SynOP.uplugin"
THIRD_PARTY_DIR="${PLUGIN_DIR}/Source/ThirdParty/SynOPFFI"
INCLUDE_DST_DIR="${THIRD_PARTY_DIR}/Include/synop"
GEN_INCLUDE_DST_DIR="${THIRD_PARTY_DIR}/GeneratedInclude"
LIB_DST_ROOT="${THIRD_PARTY_DIR}/Lib"

SKIP_RUST=0
CARGO_PROFILE="release"

usage() {
    cat <<'EOF'
Usage: scripts/pack_unreal_plugin.sh [OPTIONS]

Build `synop-ffi` and stage SynOP C/C++20 headers, `synop_abi.h`, and native
libraries into unreal/Plugins/SynOP/Source/ThirdParty/SynOPFFI/.

Options:
  --skip-rust   Skip `cargo build -p synop-ffi` and stage existing native libs
  --debug       Stage debug builds (`target/debug`) instead of release builds
  -h, --help    Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-rust)
            SKIP_RUST=1
            shift
            ;;
        --debug)
            CARGO_PROFILE="debug"
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "ERROR: unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

# ---------------------------------------------------------------------------
# 1. Validate SynOP.uplugin JSON descriptor
# ---------------------------------------------------------------------------
echo "[pack_unreal_plugin] Validating ${UPLUGIN_FILE}..."
if [[ ! -f "${UPLUGIN_FILE}" ]]; then
    echo "ERROR: Plugin descriptor not found: ${UPLUGIN_FILE}" >&2
    exit 1
fi
python3 -m json.tool "${UPLUGIN_FILE}" > /dev/null
echo "[pack_unreal_plugin] OK: SynOP.uplugin is valid JSON."

# ---------------------------------------------------------------------------
# 2. Build native Rust FFI library (`synop-ffi`)
# ---------------------------------------------------------------------------
if [[ "${SKIP_RUST}" -eq 0 ]]; then
    echo "[pack_unreal_plugin] Building synop-ffi (${CARGO_PROFILE})..."
    if [[ "${CARGO_PROFILE}" == "release" ]]; then
        cargo build -p synop-ffi --release --manifest-path "${ROOT_DIR}/Cargo.toml"
    else
        cargo build -p synop-ffi --manifest-path "${ROOT_DIR}/Cargo.toml"
    fi
else
    echo "[pack_unreal_plugin] Skipping cargo build (--skip-rust)."
fi

# ---------------------------------------------------------------------------
# 3. Stage C99 & C++20 headers + generated `synop_abi.h`
# ---------------------------------------------------------------------------
CPP_INCLUDE_SRC="${ROOT_DIR}/cpp/include/synop"
GEN_ABI_SRC="${ROOT_DIR}/generated/include/synop_abi.h"

if [[ ! -d "${CPP_INCLUDE_SRC}" ]]; then
    echo "ERROR: C++ include directory not found: ${CPP_INCLUDE_SRC}" >&2
    exit 1
fi
if [[ ! -f "${GEN_ABI_SRC}" ]]; then
    echo "ERROR: Generated ABI header not found: ${GEN_ABI_SRC}" >&2
    exit 1
fi

mkdir -p "${INCLUDE_DST_DIR}" "${GEN_INCLUDE_DST_DIR}"

STAGED_HEADERS=0
shopt -s nullglob
for hdr in "${CPP_INCLUDE_SRC}"/*.h "${CPP_INCLUDE_SRC}"/*.hpp; do
    cp -f "${hdr}" "${INCLUDE_DST_DIR}/$(basename "${hdr}")"
    STAGED_HEADERS=$((STAGED_HEADERS + 1))
done
shopt -u nullglob

if [[ "${STAGED_HEADERS}" -eq 0 ]]; then
    echo "ERROR: No headers found in ${CPP_INCLUDE_SRC}" >&2
    exit 1
fi

cp -f "${GEN_ABI_SRC}" "${GEN_INCLUDE_DST_DIR}/synop_abi.h"
echo "[pack_unreal_plugin] Staged ${STAGED_HEADERS} C/C++20 headers + synop_abi.h."

# ---------------------------------------------------------------------------
# 4. Stage native `libsynop_ffi` binaries for the host UE5 platform
# ---------------------------------------------------------------------------
RAW_OS="$(uname -s)"
case "${RAW_OS}" in
    Linux)                 UE_PLATFORM="Linux" ;;
    Darwin)                UE_PLATFORM="Mac" ;;
    MINGW*|MSYS*|CYGWIN*)  UE_PLATFORM="Win64" ;;
    *)                     UE_PLATFORM="${RAW_OS}" ;;
esac

NATIVE_SRC_DIR="${ROOT_DIR}/target/${CARGO_PROFILE}"
NATIVE_DST_DIR="${LIB_DST_ROOT}/${UE_PLATFORM}"
mkdir -p "${NATIVE_DST_DIR}"

STAGED_NATIVE=0
for artifact in libsynop_ffi.so libsynop_ffi.a libsynop_ffi.dylib synop_ffi.dll synop_ffi.dll.lib synop_ffi.lib; do
    if [[ -f "${NATIVE_SRC_DIR}/${artifact}" ]]; then
        cp -f "${NATIVE_SRC_DIR}/${artifact}" "${NATIVE_DST_DIR}/${artifact}"
        echo "[pack_unreal_plugin] Staged ${NATIVE_DST_DIR}/${artifact}"
        STAGED_NATIVE=$((STAGED_NATIVE + 1))
    fi
done

if [[ "${STAGED_NATIVE}" -eq 0 ]]; then
    echo "ERROR: No native synop_ffi binaries found in ${NATIVE_SRC_DIR}" >&2
    exit 1
fi

echo "[pack_unreal_plugin] Done! UE5 plugin staged at ${PLUGIN_DIR}"
