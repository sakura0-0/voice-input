#!/bin/bash
export HOME="${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}"
STATE="$HOME/.local/state/voice-input"
mkdir -p "$STATE"
LOG="$STATE/daemon.log"
if [ -f "$LOG" ] && [ "$(stat -c%s "$LOG" 2>/dev/null || echo 0)" -gt 2097152 ]; then
    mv -f "$LOG" "$LOG.1"
fi
exec "$HOME/.local/bin/voice-input" daemon >> "$LOG" 2>&1
