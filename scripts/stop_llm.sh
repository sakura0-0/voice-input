#!/bin/bash
# 停止本地 llama-server（若开启了 voice-input daemon 的 llm_autostart，重启 daemon 会再次拉起）
pkill -f 'llama-server.*models/llm' 2>/dev/null || pkill -x llama-server 2>/dev/null || true
echo "llama-server stopped (if running)"
