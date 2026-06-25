#!/bin/bash
# Start the OpenModel fix-up proxy
DIR="$(cd "$(dirname "$0")" && pwd)"
PID_FILE="$DIR/.proxy.pid"
LOG_FILE="$DIR/proxy.log"

if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE")
    if kill -0 "$OLD_PID" 2>/dev/null; then
        echo "Proxy already running (PID: $OLD_PID)"
        exit 0
    fi
fi

PYTHON="/Users/ljli/.workbuddy/binaries/python/envs/default/bin/python"
$PYTHON "$DIR/proxy-server.py" 3000 > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
echo "Proxy started (PID: $(cat $PID_FILE))"
echo "Log: $LOG_FILE"
