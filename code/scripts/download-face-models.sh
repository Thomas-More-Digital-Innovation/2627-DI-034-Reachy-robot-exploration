#!/usr/bin/env bash
# Download OpenCV Zoo YuNet (face detection) and SFace (face recognition) ONNX models
# into code/.models/.
# Usage: download-face-models.sh [output-dir]
set -euo pipefail

OUT="${1:-$(cd "$(dirname "$0")/.." && pwd)/.models}"
mkdir -p "$OUT"

MODELS=(
  "face_detection_yunet_2023mar.onnx|https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
  "face_recognition_sface_2021dec.onnx|https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"
)

for ENTRY in "${MODELS[@]}"; do
  NAME="${ENTRY%%|*}"
  URL="${ENTRY#*|}"
  TARGET="$OUT/$NAME"
  if [[ -f "$TARGET" && -s "$TARGET" ]]; then
    echo "already present: $TARGET"
    continue
  fi
  TMP="${TARGET}.tmp.$$"
  trap 'rm -f "$TMP"' EXIT
  echo "downloading: $URL"
  curl -fL --progress-bar -o "$TMP" "$URL"
  mv "$TMP" "$TARGET"
  trap - EXIT
  echo "saved: $TARGET"
done
