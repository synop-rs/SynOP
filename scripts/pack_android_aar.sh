#!/usr/bin/env bash
set -euo pipefail

# Cross-compile libsynop_ffi.so for Android ABIs (arm64-v8a, x86_64)
# and stage into jvm/synop-android/src/main/jniLibs/<abi>/.
#
# Prerequisites:
#   - Android NDK installed (ANDROID_NDK_HOME or ANDROID_NDK_ROOT set)
#   - rustup targets: aarch64-linux-android, x86_64-linux-android
#   - cargo-ndk (`cargo install cargo-ndk`)

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_JNILIBS="${ROOT_DIR}/jvm/synop-android/src/main/jniLibs"
API_LEVEL="${ANDROID_API_LEVEL:-26}"
PROFILE="release"
ABIS=("arm64-v8a" "x86_64")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --debug) PROFILE="debug"; shift ;;
    --api) API_LEVEL="$2"; shift 2 ;;
    --arm64-only) ABIS=("arm64-v8a"); shift ;;
    *) echo "Unknown option: $1" >&2; exit 1 ;;
  esac
done

NDK_DIR="${ANDROID_NDK_HOME:-${ANDROID_NDK_ROOT:-}}"
if [[ -z "${NDK_DIR}" || ! -d "${NDK_DIR}" ]]; then
  echo "[pack_android_aar] ERROR: ANDROID_NDK_HOME (or ANDROID_NDK_ROOT) is not set or missing." >&2
  exit 1
fi

if ! command -v cargo-ndk >/dev/null 2>&1; then
  echo "[pack_android_aar] ERROR: cargo-ndk is required (install via: cargo install cargo-ndk)." >&2
  exit 1
fi

mkdir -p "${OUT_JNILIBS}"
CARGO_FLAGS=()
if [[ "${PROFILE}" == "release" ]]; then
  CARGO_FLAGS+=(--release)
fi

for abi in "${ABIS[@]}"; do
  echo "[pack_android_aar] Building synop-ffi for Android ${abi} (API ${API_LEVEL}, ${PROFILE})..."
  (
    cd "${ROOT_DIR}"
    ANDROID_NDK_HOME="${NDK_DIR}" cargo ndk \
      -t "${abi}" \
      -p "${API_LEVEL}" \
      -o "${OUT_JNILIBS}" \
      build -p synop-ffi "${CARGO_FLAGS[@]}"
  )
done

echo "[pack_android_aar] Staged Android jniLibs:"
find "${OUT_JNILIBS}" -maxdepth 2 -name "libsynop_ffi.so" -ls
