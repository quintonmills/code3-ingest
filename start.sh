#!/bin/bash

set -euo pipefail

cd "$(dirname "$0")"
mkdir -p logs

if [[ ! -d ".venv" ]]; then
  python3 -m venv .venv
fi

source .venv/bin/activate
python -m pip install -r requirements.txt
python -m playwright install chromium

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

rotate_log "logs/ingest.log"
rotate_log "logs/upload.log"
rotate_log "logs/dashboard.log"

caffeinate -i bash -c '
  set -euo pipefail
  trap "kill 0" EXIT INT TERM
  python ingest_worker.py >> logs/ingest.log 2>&1 &
  python upload_worker.py >> logs/upload.log 2>&1 &
  uvicorn dashboard:app --host 127.0.0.1 --port 8000 >> logs/dashboard.log 2>&1 &
  wait
'
