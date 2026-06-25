#!/bin/bash
# Stop the OpenModel fix-up proxy
DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$DIR/.proxy.pid"

if [ -f "$PID_FILE" ]; then
    PID=$(cat "$PID_FILE")
    kill "$PID" 2>/dev/null && echo "Proxy stopped (PID: $PID)"
    rm -f "$PID_FILE"
else
    echo "No PID file found"
fi
