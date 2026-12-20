#!/usr/bin/env bash
# One-time setup: Python deps, Auto-AVSR model code + weights, MediaPipe web assets.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$PWD"

AVSR_COMMIT="182b62837773ab01052d4ac21ef1d2203ea7d267"
MEDIAPIPE_VERSION="1.5.0"
# Auto-AVSR model zoo (Google Drive file ids). Default: best VSR model, 20.3% WER on LRS3.
MODEL_NAME="${LIPREAD_MODEL:-vsr_trlrs2lrs3vox2avsp_base}"
# (a case statement, not an associative array: macOS ships bash 3.2)
drive_id() {
  case "$1" in
    vsr_trlrs2lrs3vox2avsp_base) echo "1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_" ;;
    vsr_trlrs3vox2_base)         echo "1shcWXUK2iauRhW9NbwCc25FjU1CoMm8i" ;;
    vsr_trlrs3_base)             echo "12PNM5szUsk_CuaV1yB9dL_YWvSM1zvAd" ;;
  esac
}

step() { printf '\n\033[1;36m==> %s\033[0m\n' "$*"; }

step "Checking tools"
for tool in git curl npm; do
  command -v "$tool" >/dev/null || { echo "Missing '$tool'. Install it and run this again."; exit 1; }
done
PY="${PYTHON:-python3}"
if ! "$PY" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
  echo "Python 3.10 or newer is needed (found: $("$PY" --version 2>&1 || echo none))."
  echo "Install it from https://www.python.org/downloads/ and run this again,"
  echo "or point to it, e.g.:  PYTHON=python3.12 ./scripts/setup.sh"
  exit 1
fi

step "Python environment (.venv)"
# Unpack downloads on disk, not in /tmp (a small in-memory tmpfs on newer Ubuntu/WSL).
mkdir -p .tmp
export TMPDIR="$ROOT/.tmp"
trap 'rm -rf "$ROOT/.tmp"' EXIT
if [ ! -d .venv ]; then "$PY" -m venv .venv; fi
.venv/bin/pip install -q --no-cache-dir --upgrade pip
# On Linux (incl. WSL) without an NVIDIA GPU, use the CPU-only PyTorch build:
# ~200 MB instead of ~5 GB of CUDA libraries.
if [ "$(uname -s)" = "Linux" ] && ! command -v nvidia-smi >/dev/null 2>&1; then
  .venv/bin/pip install -q --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
.venv/bin/pip install -q --no-cache-dir -r requirements.txt

step "Auto-AVSR model code (third_party/auto_avsr)"
if [ ! -d third_party/auto_avsr/.git ]; then
  mkdir -p third_party
  git clone -q https://github.com/mpc001/auto_avsr.git third_party/auto_avsr
fi
git -C third_party/auto_avsr fetch -q origin "$AVSR_COMMIT" 2>/dev/null || true
git -C third_party/auto_avsr checkout -q "$AVSR_COMMIT"

step "Lip-reading model weights ($MODEL_NAME, about 1 GB)"
mkdir -p models
WEIGHTS="models/$MODEL_NAME.pth"
big_enough() { [ -f "$1" ] && [ "$(wc -c < "$1")" -gt 500000000 ]; }
if ! big_enough "$WEIGHTS"; then
  rm -f "$WEIGHTS" "$WEIGHTS.part"
  id="$(drive_id "$MODEL_NAME")"
  if [ -z "$id" ]; then echo "Unknown LIPREAD_MODEL=$MODEL_NAME"; exit 1; fi
  echo "Downloading from Google Drive (several minutes)..."
  if ! { .venv/bin/gdown "$id" -O "$WEIGHTS.part" && big_enough "$WEIGHTS.part"; }; then
    echo "Google Drive refused or failed; trying the authors' university server..."
    rm -f "$WEIGHTS.part"
    curl -fL --progress-bar -o "$WEIGHTS.part" "https://www.doc.ic.ac.uk/~pm4115/autoAVSR/$MODEL_NAME.pth" || true
  fi
  if ! big_enough "$WEIGHTS.part"; then
    rm -f "$WEIGHTS.part"
    echo
    echo "Couldn't download the model. Google Drive often limits big downloads for a few hours:"
    echo "try ./scripts/setup.sh again later, or download $MODEL_NAME.pth in a browser from"
    echo "  https://drive.google.com/file/d/$id/view"
    echo "and save it as $ROOT/$WEIGHTS"
    exit 1
  fi
  mv "$WEIGHTS.part" "$WEIGHTS"
fi

step "MediaPipe face tracking for the browser (web/vendor)"
mkdir -p web/vendor/wasm
if [ ! -f web/vendor/vision_bundle.mjs ]; then
  tmp="$(mktemp -d)"
  (cd "$tmp" && npm pack -q "@mediapipe/tasks-vision@$MEDIAPIPE_VERSION" >/dev/null && tar xzf ./*.tgz)
  cp "$tmp/package/vision_bundle.mjs" web/vendor/
  cp "$tmp"/package/wasm/vision_wasm_internal.{js,wasm} web/vendor/wasm/
  rm -rf "$tmp"
fi
if [ ! -f web/vendor/face_landmarker.task ]; then
  curl -fsSL -o web/vendor/face_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
fi

if command -v nvidia-smi >/dev/null 2>&1 && ! .venv/bin/python -c 'import torch,sys; sys.exit(not torch.cuda.is_available())' 2>/dev/null; then
  step "Note: NVIDIA graphics card found but not usable"
  echo "Lip reading will use the processor (a few seconds per sentence). For near-instant results,"
  echo "update the NVIDIA driver in Windows from https://www.nvidia.com/Download/index.aspx"
fi

step "Done. Start the app:  ./scripts/run.sh  (this computer)  or  ./scripts/run.sh --lan  (phones on your Wi-Fi)"
