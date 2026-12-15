#!/usr/bin/env bash
# Build the official DeepFilterNet native Rust C API library (libdf.so) and
# download the DeepFilterNet3 ONNX model tarball.
#
# Outputs:
#   code/.models/deepfilter/libdf.so
#   code/.models/deepfilter/DeepFilterNet3_onnx.tar.gz
set -euo pipefail

REPO_URL="https://github.com/Rikorose/DeepFilterNet.git"
# Pinned DeepFilterNet main commit (0.5.7-pre) with cdylib capi support and tract 0.21.
DF_REF="${DF_REF:-7b14b895fe7fc42cab72b4a4c1e49c982bd6404b}"
MODEL_NAME="DeepFilterNet3_onnx.tar.gz"
MODEL_URL="https://raw.githubusercontent.com/Rikorose/DeepFilterNet/${DF_REF}/models/${MODEL_NAME}"

CODE_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SRC_DIR="${CODE_DIR}/.build/DeepFilterNet"
OUT_DIR="${CODE_DIR}/.models/deepfilter"
LIB_OUT="${OUT_DIR}/libdf.so"
MODEL_OUT="${OUT_DIR}/${MODEL_NAME}"

mkdir -p "${OUT_DIR}"

if [[ -f "${LIB_OUT}" ]]; then
  echo "already present: ${LIB_OUT}"
else
  if ! command -v cargo >/dev/null 2>&1; then
    echo "error: cargo not found on PATH; install Rust toolchain to build libdf.so" >&2
    exit 1
  fi

  mkdir -p "${SRC_DIR}"
  if [[ ! -d "${SRC_DIR}/.git" ]]; then
    git init -q "${SRC_DIR}"
    git -C "${SRC_DIR}" remote add origin "${REPO_URL}"
  fi

  CURRENT_REF="$(git -C "${SRC_DIR}" rev-parse HEAD 2>/dev/null || true)"
  if [[ "${CURRENT_REF}" != "${DF_REF}" ]]; then
    echo "fetching DeepFilterNet @ ${DF_REF}"
    git -C "${SRC_DIR}" fetch --depth 1 origin "${DF_REF}"
    git -C "${SRC_DIR}" checkout -q --detach FETCH_HEAD
  fi

  echo "building deep_filter (capi) in ${SRC_DIR}"
  (
    cd "${SRC_DIR}"
    cargo build --release -p deep_filter --features capi
  )

  BUILT_LIB="${SRC_DIR}/target/release/libdf.so"
  if [[ ! -f "${BUILT_LIB}" ]]; then
    echo "error: expected built library at ${BUILT_LIB}" >&2
    exit 1
  fi

  TMP_LIB="${LIB_OUT}.tmp.$$"
  trap 'rm -f "${TMP_LIB}"' EXIT
  cp "${BUILT_LIB}" "${TMP_LIB}"
  mv "${TMP_LIB}" "${LIB_OUT}"
  trap - EXIT
  echo "built: ${LIB_OUT}"
fi

if [[ -f "${MODEL_OUT}" ]]; then
  echo "already present: ${MODEL_OUT}"
else
  TMP_MODEL="${MODEL_OUT}.tmp.$$"
  trap 'rm -f "${TMP_MODEL}"' EXIT
  echo "downloading: ${MODEL_URL}"
  curl -fL --progress-bar -o "${TMP_MODEL}" "${MODEL_URL}"
  mv "${TMP_MODEL}" "${MODEL_OUT}"
  trap - EXIT
  echo "saved: ${MODEL_OUT}"
fi
