#!/bin/bash
# ProtoLung — double-click to launch the lung segmentation demo.
# Runs the copy of the app sitting next to this script, so the folder can be
# moved or handed to someone else and still work.

cd "$(dirname "$0")/backend" || {
  echo "❌ Can't find backend/ next to this script."
  read -r -p "Press Return to close."
  exit 1
}

# Free port 8000 if a previous run is still holding it
lsof -ti:8000 | xargs kill -9 2>/dev/null

python3 main.py &
SERVER_PID=$!

# Stop the server when this window closes or Ctrl+C is pressed
trap 'kill $SERVER_PID 2>/dev/null' INT TERM EXIT

# Loading the model takes a few seconds — wait for it to answer before opening the
# browser, otherwise the first page load fails.
echo "🫁 starting ProtoLung…"
for _ in $(seq 1 60); do
  if curl -fsS http://localhost:8000/api/health >/dev/null 2>&1; then
    open http://localhost:8000
    echo "✅ ProtoLung running at http://localhost:8000"
    echo "   Press Ctrl+C (or close this window) to stop."
    wait $SERVER_PID
    exit 0
  fi
  kill -0 $SERVER_PID 2>/dev/null || break
  sleep 0.5
done

echo "❌ Server did not start. Scroll up for the error."
read -r -p "Press Return to close."
