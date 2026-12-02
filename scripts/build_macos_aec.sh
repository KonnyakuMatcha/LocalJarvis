#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
OUT_DIR="$ROOT_DIR/client/bin"
mkdir -p "$OUT_DIR"

echo "Compiling macOS native AVAudioEngine hardware AEC bridge..."
swiftc -O \
  -framework AVFoundation \
  -framework Foundation \
  "$ROOT_DIR/client/macos_aec_bridge.swift" \
  -o "$OUT_DIR/macos_aec_bridge"

chmod +x "$OUT_DIR/macos_aec_bridge"
echo "Built successfully: $OUT_DIR/macos_aec_bridge"
