#!/usr/bin/env bash
# Download a Piper voice (.onnx + .onnx.json) from Hugging Face into code/.voices/.
# Usage: download-piper-voice.sh [voice-name] [output-dir]
# Default voice: nl_BE-nathalie-medium
set -euo pipefail

NAME="${1:-nl_BE-nathalie-medium}"
OUT="${2:-$(cd "$(dirname "$0")/.." && pwd)/.voices}"

LANG_REGION="${NAME%%-*}"
REST="${NAME#*-}"
if [[ "$REST" == "$NAME" || "$REST" != *-* ]]; then
  echo "Invalid Piper voice name: $NAME (expected <lang_REGION>-<voice>-<quality>)" >&2
  exit 1
fi
VOICE="${REST%-*}"
QUALITY="${REST##*-}"
LANG="${LANG_REGION%%_*}"

BASE_URL="https://huggingface.co/rhasspy/piper-voices/resolve/main/${LANG}/${LANG_REGION}/${VOICE}/${QUALITY}"
mkdir -p "$OUT"

for EXT in onnx onnx.json; do
  TARGET="$OUT/${NAME}.${EXT}"
  if [[ -f "$TARGET" ]]; then
    echo "already present: $TARGET"
    continue
  fi
  TMP="${TARGET}.tmp.$$"
  trap 'rm -f "$TMP"' EXIT
  echo "downloading: ${BASE_URL}/${NAME}.${EXT}"
  curl -fL --progress-bar -o "$TMP" "${BASE_URL}/${NAME}.${EXT}"
  mv "$TMP" "$TARGET"
  trap - EXIT
  echo "saved: $TARGET"
done
