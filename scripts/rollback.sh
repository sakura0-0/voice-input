#!/bin/bash
# 回滚到旧 Python SenseVoice + xbindkeys 方案。
set -euo pipefail
HOME="${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}"

pkill -f "$HOME/.local/bin/voice-input daemon" 2>/dev/null || true
pkill -f 'llama-server.*models/llm' 2>/dev/null || true
sleep 0.5

if [ -f "$HOME/.config/autostart/voice-input.desktop" ]; then
    mv "$HOME/.config/autostart/voice-input.desktop" "$HOME/.config/autostart/voice-input.desktop.disabled"
fi
if [ -f "$HOME/.config/autostart/sensevoice.desktop.disabled" ]; then
    mv "$HOME/.config/autostart/sensevoice.desktop.disabled" "$HOME/.config/autostart/sensevoice.desktop"
fi
if [ -f "$HOME/.xbindkeysrc.disabled-by-voice-input" ]; then
    mv "$HOME/.xbindkeysrc.disabled-by-voice-input" "$HOME/.xbindkeysrc"
fi

setsid nohup "$HOME/.local/bin/start_sensevoice.sh" >/dev/null 2>&1 &
echo "已回滚到旧方案（sensevoice_server + xbindkeys, Ctrl+Shift+M）。"
