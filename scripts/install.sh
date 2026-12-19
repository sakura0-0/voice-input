#!/usr/bin/env bash
# Fresh install for voice-input on a machine WITHOUT the legacy Python SenseVoice setup.
# For migration from the old Python + xbindkeys setup, use scripts/takeover.sh instead.
set -euo pipefail

HOME="${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}"
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
BIN="$PROJ/target/release/voice-input"

if [ ! -x "$BIN" ]; then
    echo "找不到 $BIN，请先在项目目录执行: cargo build --release" >&2
    exit 1
fi

mkdir -p "$HOME/.local/bin" "$HOME/.local/state/voice-input" \
         "$HOME/.config/voice-input" "$HOME/.config/autostart"

install -m 755 "$BIN" "$HOME/.local/bin/voice-input"
install -m 755 "$PROJ/deploy/voice-input-daemon.sh" "$HOME/.local/bin/voice-input-daemon.sh"
install -m 644 "$PROJ/deploy/voice-input.desktop" "$HOME/.config/autostart/voice-input.desktop"

if [ ! -f "$HOME/.config/voice-input/config.toml" ]; then
    cp "$PROJ/config.example.toml" "$HOME/.config/voice-input/config.toml"
    echo "已创建默认配置: $HOME/.config/voice-input/config.toml"
fi
if [ ! -f "$HOME/.config/voice-input/hotwords.txt" ]; then
    cp "$PROJ/hotwords.example.txt" "$HOME/.config/voice-input/hotwords.txt"
    echo "已创建示例热词: $HOME/.config/voice-input/hotwords.txt（请按需修改）"
fi

for cmd in parecord xclip xdotool notify-send; do
    if ! command -v "$cmd" >/dev/null 2>&1; then
        echo "⚠ 缺少命令: $cmd（请参考 DEPLOYMENT.md 安装系统依赖）" >&2
    fi
done

if [ "${XDG_SESSION_TYPE:-}" != "x11" ]; then
    echo "⚠ 当前会话类型为 '${XDG_SESSION_TYPE:-unknown}'；全局热键仅支持 X11，请确认在 X11 会话中使用。" >&2
fi

if ! pgrep -f "$HOME/.local/bin/voice-input daemon" >/dev/null; then
    setsid nohup "$HOME/.local/bin/voice-input-daemon.sh" >/dev/null 2>&1 &
    sleep 2
fi

echo "===== 最近日志 ====="
tail -n 8 "$HOME/.local/state/voice-input/daemon.log" 2>/dev/null || true
echo
echo "安装完成。下一步:"
echo "  1) voice-input enroll --seconds 15   # 用实际麦克风/耳机注册声纹"
echo "  2) 按 Ctrl+Shift+M 测试语音输入"
echo "日志: ~/.local/state/voice-input/daemon.log 与 llm.log"
