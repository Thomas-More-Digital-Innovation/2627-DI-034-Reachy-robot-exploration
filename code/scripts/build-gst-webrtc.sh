#!/usr/bin/env bash
# Build the GStreamer Rust WebRTC plugin (webrtcsrc/webrtcsink), needed by the
# reachy_mini SDK's "webrtc" media backend. Debian 13 does not package it.
# Builds inside a Debian trixie container so it links against the same
# GStreamer 1.26 as the host. Output: code/.gst-plugins/libgstrswebrtc.so
# Use it with: export GST_PLUGIN_PATH=<repo>/code/.gst-plugins
set -euo pipefail
GST_RS_TAG="${GST_RS_TAG:-0.14.5}"
OUT="$(cd "$(dirname "$0")/.." && pwd)/.gst-plugins"
mkdir -p "$OUT"
docker run --rm -v "$OUT:/out" -e GST_RS_TAG="$GST_RS_TAG" rust:1-trixie bash -euxc '
  apt-get update -qq
  apt-get install -y -qq --no-install-recommends libgstreamer1.0-dev \
    libgstreamer-plugins-base1.0-dev libgstreamer-plugins-bad1.0-dev \
    libssl-dev pkg-config git ca-certificates >/dev/null
  git clone -q --depth 1 --branch "$GST_RS_TAG" https://gitlab.freedesktop.org/gstreamer/gst-plugins-rs.git /src
  cd /src
  cargo build -q --release -p gst-plugin-webrtc --no-default-features
  cp target/release/libgstrswebrtc.so /out/
  chown "$(stat -c %u:%g /out)" /out/libgstrswebrtc.so
'
echo "built: $OUT/libgstrswebrtc.so"
