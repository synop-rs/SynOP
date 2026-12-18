#!/usr/bin/env bash
set -euo pipefail

# Stage managed (netstandard2.1) and native (synop-ffi) binaries into the
# Unity UPM package at unity/Packages/com.synop.runtime/.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
UPM_DIR="${ROOT_DIR}/unity/Packages/com.synop.runtime"
RUNTIME_DIR="${UPM_DIR}/Runtime"
CSHARP_PROJ="${ROOT_DIR}/csharp/src/SynOP/SynOP.csproj"

SKIP_RUST=0
SKIP_DOTNET=0
CARGO_PROFILE="release"
DOTNET_CONFIG="Release"

usage() {
    cat <<'EOF'
Usage: scripts/pack_unity_upm.sh [OPTIONS]

Build and stage SynOP managed (netstandard2.1) and native (synop-ffi) artifacts
into unity/Packages/com.synop.runtime/Plugins/.

Options:
  --skip-rust     Skip `cargo build -p synop-ffi` and stage existing native libs
  --skip-dotnet   Skip `dotnet build` and stage existing SynOP.dll
  --debug         Stage debug builds instead of release builds
  -h, --help      Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-rust)
            SKIP_RUST=1
            shift
            ;;
        --skip-dotnet)
            SKIP_DOTNET=1
            shift
            ;;
        --debug)
            CARGO_PROFILE="debug"
            DOTNET_CONFIG="Debug"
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
# 1. Verify zero .asmdef same-directory collisions inside Runtime/
# ---------------------------------------------------------------------------
echo "[pack_unity_upm] Checking .asmdef layout under ${RUNTIME_DIR}..."
if [[ ! -d "${RUNTIME_DIR}" ]]; then
    echo "ERROR: Runtime directory not found: ${RUNTIME_DIR}" >&2
    exit 1
fi

COLLISIONS="$(
    find "${RUNTIME_DIR}" -type f -name '*.asmdef' -exec dirname {} \; \
        | sort \
        | uniq -d
)"
if [[ -n "${COLLISIONS}" ]]; then
    echo "ERROR: Unity forbids multiple .asmdef files in the same directory:" >&2
    echo "${COLLISIONS}" >&2
    exit 1
fi

ASMDEF_COUNT="$(find "${RUNTIME_DIR}" -type f -name '*.asmdef' | wc -l | tr -d ' ')"
if [[ "${ASMDEF_COUNT}" -eq 0 ]]; then
    echo "ERROR: No .asmdef files found under ${RUNTIME_DIR}" >&2
    exit 1
fi
while IFS= read -r asmdef_file; do
    asmdef_dir="$(dirname "${asmdef_file}")"
    cs_count="$(find "${asmdef_dir}" -maxdepth 1 -type f -name '*.cs' | wc -l | tr -d ' ')"
    if [[ "${cs_count}" -eq 0 ]]; then
        echo "ERROR: Empty .asmdef directory (0 .cs files): ${asmdef_file}" >&2
        exit 1
    fi
done < <(find "${RUNTIME_DIR}" -type f -name '*.asmdef')
echo "[pack_unity_upm] OK: ${ASMDEF_COUNT} .asmdef file(s), zero collisions, zero empty directories."

# ---------------------------------------------------------------------------
# 2. Build managed netstandard2.1 assembly & native Rust FFI library
# ---------------------------------------------------------------------------
export DOTNET_CLI_TELEMETRY_OPTOUT=1

if [[ "${SKIP_DOTNET}" -eq 0 ]]; then
    echo "[pack_unity_upm] Building SynOP (${DOTNET_CONFIG}, netstandard2.1)..."
    dotnet build "${CSHARP_PROJ}" -c "${DOTNET_CONFIG}" -f netstandard2.1
else
    echo "[pack_unity_upm] Skipping dotnet build (--skip-dotnet)."
fi

if [[ "${SKIP_RUST}" -eq 0 ]]; then
    echo "[pack_unity_upm] Building synop-ffi (${CARGO_PROFILE})..."
    if [[ "${CARGO_PROFILE}" == "release" ]]; then
        cargo build -p synop-ffi --release --manifest-path "${ROOT_DIR}/Cargo.toml"
    else
        cargo build -p synop-ffi --manifest-path "${ROOT_DIR}/Cargo.toml"
    fi
else
    echo "[pack_unity_upm] Skipping cargo build (--skip-rust)."
fi

# ---------------------------------------------------------------------------
# 3. Stage managed SynOP.dll (and SynOP.xml if present)
# ---------------------------------------------------------------------------
MANAGED_SRC_DIR="${ROOT_DIR}/csharp/src/SynOP/bin/${DOTNET_CONFIG}/netstandard2.1"
MANAGED_DST_DIR="${UPM_DIR}/Plugins/Managed"
mkdir -p "${MANAGED_DST_DIR}"

if [[ ! -f "${MANAGED_SRC_DIR}/SynOP.dll" ]]; then
    echo "ERROR: Built managed assembly not found: ${MANAGED_SRC_DIR}/SynOP.dll" >&2
    exit 1
fi

cp -f "${MANAGED_SRC_DIR}/SynOP.dll" "${MANAGED_DST_DIR}/SynOP.dll"
echo "[pack_unity_upm] Staged ${MANAGED_DST_DIR}/SynOP.dll"

if [[ -f "${MANAGED_SRC_DIR}/SynOP.xml" ]]; then
    cp -f "${MANAGED_SRC_DIR}/SynOP.xml" "${MANAGED_DST_DIR}/SynOP.xml"
    echo "[pack_unity_upm] Staged ${MANAGED_DST_DIR}/SynOP.xml"
fi

# ---------------------------------------------------------------------------
# 4. Stage native synop_ffi libraries into Plugins/<OS>/<Arch>/
# ---------------------------------------------------------------------------
RAW_OS="$(uname -s)"
case "${RAW_OS}" in
    Linux)                 TARGET_OS="Linux" ;;
    Darwin)                TARGET_OS="macOS" ;;
    MINGW*|MSYS*|CYGWIN*)  TARGET_OS="Windows" ;;
    *)                     TARGET_OS="${RAW_OS}" ;;
esac

RAW_ARCH="$(uname -m)"
case "${RAW_ARCH}" in
    x86_64|amd64)          TARGET_ARCH="x86_64" ;;
    aarch64|arm64)         TARGET_ARCH="arm64" ;;
    *)                     TARGET_ARCH="${RAW_ARCH}" ;;
esac

NATIVE_SRC_DIR="${ROOT_DIR}/target/${CARGO_PROFILE}"
NATIVE_DST_DIR="${UPM_DIR}/Plugins/${TARGET_OS}/${TARGET_ARCH}"
mkdir -p "${NATIVE_DST_DIR}"

STAGED_NATIVE=0
for artifact in libsynop_ffi.so libsynop_ffi.a libsynop_ffi.dylib synop_ffi.dll synop_ffi.lib; do
    if [[ -f "${NATIVE_SRC_DIR}/${artifact}" ]]; then
        cp -f "${NATIVE_SRC_DIR}/${artifact}" "${NATIVE_DST_DIR}/${artifact}"
        echo "[pack_unity_upm] Staged ${NATIVE_DST_DIR}/${artifact}"
        STAGED_NATIVE=$((STAGED_NATIVE + 1))
    fi
done

if [[ "${STAGED_NATIVE}" -eq 0 ]]; then
    echo "ERROR: No native synop_ffi binaries found in ${NATIVE_SRC_DIR}" >&2
    exit 1
fi

echo "[pack_unity_upm] Done! UPM package ready at ${UPM_DIR}"
