#!/usr/bin/env bash
# Download official YOLOPv2 TorchScript weights (yolopv2.pt) for GPU inference
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WEIGHTS_DIR="${SCRIPT_DIR}/../weights"
TARGET_FILE="${WEIGHTS_DIR}/yolopv2.pt"
WEIGHTS_URL="https://github.com/CAIC-AD/YOLOPv2/releases/download/V0.0.1/yolopv2.pt"

mkdir -p "${WEIGHTS_DIR}"

if [ -f "${TARGET_FILE}" ]; then
  echo "[YOLOPv2] Weights already exist at: ${TARGET_FILE}"
  exit 0
fi

echo "[YOLOPv2] Downloading yolopv2.pt from ${WEIGHTS_URL} ..."
if command -v curl >/dev/null 2>&1; then
  curl -L --fail --progress-bar -o "${TARGET_FILE}" "${WEIGHTS_URL}"
elif command -v wget >/dev/null 2>&1; then
  wget -O "${TARGET_FILE}" "${WEIGHTS_URL}"
else
  echo "Error: neither curl nor wget is installed." >&2
  exit 1
fi

echo "[YOLOPv2] Download complete: ${TARGET_FILE}"
