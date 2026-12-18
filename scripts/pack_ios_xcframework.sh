#!/usr/bin/env bash
set -euo pipefail

# Build SynOPFFI.xcframework for iOS (device arm64 + simulator arm64) from
# Pure C99 staticlib (`libsynop_ffi.a`) + 18 ISO C99 headers (`cpp/include/synop/*.h`).
#
# Prerequisites (macOS + Xcode):
#   - Xcode Command Line Tools (`xcodebuild`)
#   - rustup targets: aarch64-apple-ios, aarch64-apple-ios-sim

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "[pack_ios_xcframework] ERROR: Building iOS XCFramework requires macOS + Xcode." >&2
  exit 1
fi

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IOS_BUILD="${ROOT_DIR}/ios/build"
HEADERS_STAGE="${IOS_BUILD}/headers"
XCFRAMEWORK_OUT="${IOS_BUILD}/SynOPFFI.xcframework"
PROFILE="release"
CARGO_FLAGS=(--release)

if [[ "${1:-}" == "--debug" ]]; then
  PROFILE="debug"
  CARGO_FLAGS=()
fi

echo "[pack_ios_xcframework] Building synop-ffi staticlib for aarch64-apple-ios (${PROFILE})..."
(cd "${ROOT_DIR}" && cargo build -p synop-ffi --target aarch64-apple-ios "${CARGO_FLAGS[@]}")

echo "[pack_ios_xcframework] Building synop-ffi staticlib for aarch64-apple-ios-sim (${PROFILE})..."
(cd "${ROOT_DIR}" && cargo build -p synop-ffi --target aarch64-apple-ios-sim "${CARGO_FLAGS[@]}")

rm -rf "${HEADERS_STAGE}" "${XCFRAMEWORK_OUT}"
mkdir -p "${HEADERS_STAGE}/synop"
cp "${ROOT_DIR}/cpp/include/synop/"synop_c*.h "${HEADERS_STAGE}/synop/"
cp "${ROOT_DIR}/ios/module.modulemap" "${HEADERS_STAGE}/module.modulemap"

DEVICE_LIB="${ROOT_DIR}/target/aarch64-apple-ios/${PROFILE}/libsynop_ffi.a"
SIM_LIB="${ROOT_DIR}/target/aarch64-apple-ios-sim/${PROFILE}/libsynop_ffi.a"

echo "[pack_ios_xcframework] Creating ${XCFRAMEWORK_OUT}..."
xcodebuild -create-xcframework \
  -library "${DEVICE_LIB}" -headers "${HEADERS_STAGE}" \
  -library "${SIM_LIB}" -headers "${HEADERS_STAGE}" \
  -output "${XCFRAMEWORK_OUT}"

echo "[pack_ios_xcframework] Done: ${XCFRAMEWORK_OUT}"
