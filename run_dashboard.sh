#!/bin/bash
# Start TinyFrog Dashboard Server

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

echo "🦗 TinyFrog Dashboard Server"
echo "==========================="

# Check if Python dependencies are installed
if ! python3 -c "import fastapi" 2>/dev/null; then
    echo "Installing Python dependencies..."
    uv pip install -r requirements.txt
fi

# Start the FastAPI server with WebSocket support
echo "Starting API server on http://localhost:8000"
echo "WebSocket endpoint: ws://localhost:8000/ws"

cd dashboard/server
export PYTHONPATH="$(cd ../.. && pwd):$PYTHONPATH"
uv run uvicorn app:app --host 0.0.0.0 --port 8000 &
API_PID=$!

echo ""
echo "Dashboard server started!"
echo "API: http://localhost:8000"
echo "WebSocket: ws://localhost:8000/ws"
echo ""
echo "To start the frontend, run in another terminal:"
echo "  cd dashboard/client && npm install && npm run dev"
echo ""
echo "Press Ctrl+C to stop the server"

trap "kill $API_PID 2>/dev/null; exit" INT TERM

wait $API_PID
