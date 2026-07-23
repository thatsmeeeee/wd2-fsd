#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="${ROOT}/.build"
BIN="${BUILD_DIR}/wd2_recorder"
SRC="${ROOT}/swift/WD2KeyboardRecorder.swift"

mkdir -p "$BUILD_DIR"

xcrun swiftc \
  -O \
  -parse-as-library \
  -framework Foundation \
  -framework AppKit \
  -framework CoreGraphics \
  -framework CoreMedia \
  -framework CoreVideo \
  -framework CoreImage \
  -framework ImageIO \
  -framework ScreenCaptureKit \
  -framework UniformTypeIdentifiers \
  "$SRC" \
  -o "$BIN"

"$BIN" "$@"
