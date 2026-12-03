#!/usr/bin/env bash
# Convenience launcher for the BraTS ProtoSeg demo.
# Usage: ./run.sh            (build frontend if needed, then serve on :8000)
#        ./run.sh dev        (backend + vite dev server, hot reload)
set -e
cd "$(dirname "$0")"

if [ "$1" = "dev" ]; then
  echo "▶ dev mode: backend :8000 (reload) + vite :5173"
  ( cd backend && uvicorn main:app --reload --port 8000 ) &
  ( cd frontend && npm install && npm run dev )
  exit 0
fi

# ensure there is a bundle to serve
if [ ! -f backend/bundle/specialist.pt ] && [ -z "$(ls -A backend/bundle/cases 2>/dev/null)" ]; then
  echo "▶ no bundle found — generating placeholder (synthetic cases + random model)"
  ( cd backend && python make_placeholder.py )
fi

# build frontend if not built
if [ ! -d frontend/dist ]; then
  echo "▶ building frontend"
  ( cd frontend && npm install && npm run build )
fi

echo "▶ serving on http://localhost:8000"
cd backend && python main.py
