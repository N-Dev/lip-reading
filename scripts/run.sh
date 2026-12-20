#!/usr/bin/env bash
# ./scripts/run.sh         this computer only:          http://127.0.0.1:8000
# ./scripts/run.sh --lan   also phones on your Wi-Fi:   https://<this computer's IP>:8000
set -euo pipefail
cd "$(dirname "$0")/.."
PORT="${PORT:-8000}"

if [ "${1:-}" = "--lan" ]; then
  shift
  .venv/bin/python -m server.lan certs "$PORT"
  exec .venv/bin/uvicorn server.app:app --host "${HOST:-0.0.0.0}" --port "$PORT" \
    --ssl-keyfile certs/key.pem --ssl-certfile certs/cert.pem "$@"
fi

exec .venv/bin/uvicorn server.app:app --host "${HOST:-127.0.0.1}" --port "$PORT" "$@"
