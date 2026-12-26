#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")"

if lsof -nP -iTCP:8000 -sTCP:LISTEN >/dev/null 2>&1; then
  echo "Dashboard port 8000 is already in use. Stop the existing server before starting Code3 Ingest." >&2
  exit 1
fi

mkdir -p logs

if [[ ! -x ".venv/bin/python" || ! -f ".venv/bin/activate" ]]; then
  echo "Python environment not found. Run ./setup.sh first." >&2
  exit 1
fi

source .venv/bin/activate

if ! command -v ffmpeg >/dev/null 2>&1 || ! command -v ffprobe >/dev/null 2>&1; then
  if command -v brew >/dev/null 2>&1; then
    brew install ffmpeg
  else
    echo "FFmpeg and ffprobe are required. Install them with: brew install ffmpeg"
    exit 1
  fi
fi

if [[ ! -f ".env" ]]; then
  cp .env.example .env
  echo "Created .env from .env.example. Configure OPENAI_API_KEY before uploading."
fi

rotate_log() {
  local log="$1"
  rm -f "$log.6"
  if [[ -f "$log.5" ]]; then
    rm -f "$log.5"
  fi
  for i in 4 3 2 1; do
    if [[ -f "$log.$i" ]]; then
      mv "$log.$i" "$log.$((i + 1))"
    fi
  done
  if [[ -f "$log.1" ]]; then
    mv "$log.1" "$log.2"
  fi
  if [[ -f "$log" ]]; then
    mv "$log" "$log.1"
  fi
}

rotate_log "logs/upload.log"
rotate_log "logs/dashboard.log"

caffeinate -i bash -c '
  set -euo pipefail
  trap "kill 0" EXIT INT TERM
  .venv/bin/python upload_worker.py >> logs/upload.log 2>&1 &
  .venv/bin/python -m uvicorn dashboard:app --host 127.0.0.1 --port 8000 >> logs/dashboard.log 2>&1 &
  wait
'
