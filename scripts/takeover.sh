#!/bin/bash
# 切换：停用旧 Python SenseVoice + xbindkeys，启用 Rust voice-input 开机自启。
set -euo pipefail
HOME="${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}"
PROJ="$(cd "$(dirname "$0")/.." && pwd)"
BACKUP="$HOME/.local/share/voice-input/legacy-backup"
mkdir -p "$BACKUP" "$HOME/.config/autostart" "$HOME/.local/state/voice-input" "$HOME/.local/bin"

# 1. 备份旧配置
cp -a "$HOME/.xbindkeysrc" "$BACKUP/" 2>/dev/null || true
cp -a "$HOME/.config/autostart/sensevoice.desktop" "$BACKUP/" 2>/dev/null || true

# 2. 停止旧服务与旧热键
pkill -f "$HOME/.local/bin/sensevoice_server.py" 2>/dev/null || true
pkill -x xbindkeys 2>/dev/null || true
sleep 0.5

# 3. 禁用旧开机自启与旧热键配置
if [ -f "$HOME/.config/autostart/sensevoice.desktop" ]; then
    mv "$HOME/.config/autostart/sensevoice.desktop" "$HOME/.config/autostart/sensevoice.desktop.disabled"
fi
if [ -f "$HOME/.xbindkeysrc" ]; then
    mv "$HOME/.xbindkeysrc" "$HOME/.xbindkeysrc.disabled-by-voice-input"
fi

# 4. 安装二进制、包装脚本和新的开机自启
install -m 755 "$PROJ/target/release/voice-input" "$HOME/.local/bin/voice-input"
install -m 755 "$PROJ/deploy/voice-input-daemon.sh" "$HOME/.local/bin/voice-input-daemon.sh"
install -m 644 "$PROJ/deploy/voice-input.desktop" "$HOME/.config/autostart/voice-input.desktop"

# 5. 启动守护进程（常驻，模型已预加载）
if ! pgrep -f "$HOME/.local/bin/voice-input daemon" >/dev/null; then
    setsid nohup "$HOME/.local/bin/voice-input-daemon.sh" >/dev/null 2>&1 &
    sleep 1.5
fi
echo "===== 新守护进程日志 ====="
tail -n 5 "$HOME/.local/state/voice-input/daemon.log" 2>/dev/null || true
echo "切换完成。热键: Ctrl+Shift+M；日志: ~/.local/state/voice-input/daemon.log"
echo "如果尚未用新命令行做正式声纹注册，请运行: voice-input enroll --seconds 15"
