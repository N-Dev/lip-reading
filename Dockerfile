# Container image for hosting Lip Reader in the cloud (Hugging Face Spaces,
# Google Cloud Run, Fly.io, ...). The platform provides https, which phones
# need for camera access.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends git curl ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as uid 1000. Files under /app are
# created as that user (a chown afterwards would copy the 1 GB weights again).
RUN useradd -m -u 1000 user
WORKDIR /app
RUN chown user /app

# CPU build of PyTorch by default (much smaller). For a GPU host build with
#   --build-arg TORCH_INDEX=https://download.pytorch.org/whl/cu124
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir torch torchvision --index-url "$TORCH_INDEX"
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
USER user

# Auto-AVSR model code (pinned) and weights.
ARG AVSR_COMMIT=182b62837773ab01052d4ac21ef1d2203ea7d267
RUN git clone -q https://github.com/mpc001/auto_avsr.git third_party/auto_avsr \
 && git -C third_party/auto_avsr checkout -q "$AVSR_COMMIT" \
 && rm -rf third_party/auto_avsr/.git
# Weights: use weights/*.pth from the build context if present (the Hugging
# Face deploy puts them there), else download from Google Drive.
COPY --chown=1000:1000 weights/ models/
ARG WEIGHTS_DRIVE_ID=1r1kx7l9sWnDOCnaFHIGvOtzuhFyFA88_
RUN if [ ! -s models/vsr_trlrs2lrs3vox2avsp_base.pth ]; then \
      gdown -q "$WEIGHTS_DRIVE_ID" -O models/vsr_trlrs2lrs3vox2avsp_base.pth; fi \
 && test "$(stat -c %s models/vsr_trlrs2lrs3vox2avsp_base.pth)" -gt 400000000

# MediaPipe face tracking for the browser.
ARG MEDIAPIPE_VERSION=1.5.0
RUN mkdir -p web/vendor/wasm /tmp/mp \
 && curl -fsSL "https://registry.npmjs.org/@mediapipe/tasks-vision/-/tasks-vision-${MEDIAPIPE_VERSION}.tgz" | tar xz -C /tmp/mp \
 && cp /tmp/mp/package/vision_bundle.mjs web/vendor/ \
 && cp /tmp/mp/package/wasm/vision_wasm_internal.js /tmp/mp/package/wasm/vision_wasm_internal.wasm web/vendor/wasm/ \
 && curl -fsSL -o web/vendor/face_landmarker.task \
    https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task \
 && rm -rf /tmp/mp

COPY --chown=1000:1000 server server
COPY --chown=1000:1000 web/*.html web/*.js web/*.css web/*.svg web/*.png web/*.webmanifest web/

ENV PORT=7860 PYTHONUNBUFFERED=1
EXPOSE 7860
CMD ["sh", "-c", "exec uvicorn server.app:app --host 0.0.0.0 --port ${PORT} --proxy-headers --forwarded-allow-ips='*'"]
