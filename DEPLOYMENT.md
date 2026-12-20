# 部署与移植文档（Deployment & Portability Guide）

本文档说明如何在**其他 Linux 机器**上从零部署本项目，或把当前机器上的运行环境迁移过去。

- 项目仓库：`https://github.com/sakura0-0/voice-input`
- 目标平台：Linux x86_64，**X11 桌面会话**（Ubuntu 22.04/24.04 实测；其他发行版原理相同）
- 全离线推理：SenseVoice ONNX + Silero VAD + CAM++ 声纹 + 可选 Whisper + 可选 VoxLock 目标人提取 + 本地 Qwen3-4B LLM 纠错

> 前提说明：本项目**不包含**模型权重、llama.cpp 二进制、任何音频/声纹数据；这些由 `scripts/download_models.sh` 按 `models.sha256` 下载校验，不进入 Git。

---

## 1. 硬件与系统要求

### 1.1 推荐配置

| 项目 | 最低 | 推荐 | 说明 |
|---|---|---|---|
| 架构 | x86_64 | x86_64 | 预编译 llama.cpp 为 linux-x64；ARM64 需自行编译 llama.cpp 并修改模型/二进制下载地址 |
| CPU | 4 核支持 AVX2 | 8 核以上（如 i7-13700 24 线程） | 纯 CPU 推理；启用本地 LLM 需要较强 CPU |
| 内存 | 8GB（关闭 LLM 时约 1GB 可用） | **16GB+** | 关闭 LLM：常驻约 0.3–0.5GB；开启 Qwen3-4B LLM：llama-server RSS 约 4.7GB，整机建议 ≥16GB |
| 磁盘 | 6GB 可用 | 10GB+ 可用 | 模型约 4GB（含可选 Whisper/Qwen）+ 下载临时约 2GB + 编译产物约 1GB |
| 操作系统 | Linux x86_64 | Ubuntu 24.04（X11） | glibc 较新的发行版；llama.cpp 预编译包在 Ubuntu 22.04/24.04 可直接运行 |
| 桌面 | X11（Xorg） | X11 | **全局热键依赖 X11（global-hotkey 的 X11 后端）**；Wayland 原生会话不支持，XWayland 也不保证可用 |
| 音频 | PipeWire 或 PulseAudio + 可用麦克风 | 内置麦/有线耳麦/蓝牙耳机麦 | 依赖 `parecord`（pulseaudio-utils）采集 16k 单声道 |
| 蓝牙遥控器麦克风（可选） | 支持 BLE 的 USB 蓝牙适配器 + Google TV/Chromecast 遥控器 | 同左 | 语音经 BLE ATVV（`ab5e0001` 服务）传输，非标准 HFP；需要 `python3-dbus`、`python3-gi` 和 `scripts/atvv_bridge.py`，见 README 第十三节 |
| 输入工具 | `xclip`、`xdotool`、`notify-send` | 同左 | 剪贴板、Ctrl+V 粘贴、桌面通知 |
| 网络 | 首次下载模型/依赖需要 | — | 运行时**零联网**（仅访问 127.0.0.1 本地 LLM） |

### 1.2 不支持的场景

- **Wayland 原生会话**：`global-hotkey` 仅支持 X11；请在登录界面选择 “Ubuntu on Xorg” 或使用 X11 会话。
- **无桌面/纯 SSH**：热键、粘贴、通知都依赖桌面 X11 + D-Bus；无头服务器不适用。
- **容器内直接跑**：采集、热键、剪贴板需要宿主机 X11/音频/PipeWire，不建议直接容器部署。
- **ARM/非 Debian 系**：代码可编译，但需要自行准备 llama.cpp 二进制、对应系统依赖和模型下载脚本。

---

## 2. 从零部署步骤（新机器）

以下假设普通用户 `$USER`、家目录 `$HOME`、登录后为 **X11 会话**。

### 2.1 安装系统依赖

以 Ubuntu/Debian 为例：

```bash
sudo apt update
sudo apt install -y \
  build-essential pkg-config ca-certificates curl wget aria2 bzip2 tar \
  xclip xdotool libnotify-bin pulseaudio-utils \
  python3-dbus python3-gi
```

说明：
- `parecord` 来自 `pulseaudio-utils`（PipeWire 的 pulse 兼容层也可用）。
- `xclip`：写剪贴板；`xdotool`：发送 Ctrl+V；`notify-send`：桌面通知。
- `bzip2`：解压模型 `.tar.bz2`；`aria2`（可选）：多线程下载 Qwen GGUF，没有则自动退回 `curl`。
- `python3-dbus` / `python3-gi`：仅在启用蓝牙遥控器 ATVV 麦克风（`remote_atvv=true`）时需要；不启用可省略。
- 本项目的 ONNX Runtime 已静态打进 `sherpa-onnx` 预编译库，**不需要** `cmake`/`clang`/`libasound2-dev`/系统 onnxruntime。

### 2.2 安装 Rust 工具链

Ubuntu 24.04 自带的 `apt install rustc cargo` 版本过旧（1.75），不要用；使用 rustup 安装最新 stable：

```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
source "$HOME/.cargo/env"
rustc --version && cargo --version
```

国内网络可用镜像安装：

```bash
export RUSTUP_DIST_SERVER=https://rsproxy.cn
export RUSTUP_UPDATE_ROOT=https://rsproxy.cn/rustup
curl -sSf https://rsproxy.cn/rustup/dist/x86_64-unknown-linux-gnu/rustup-init -o /tmp/rustup-init
chmod +x /tmp/rustup-init && /tmp/rustup-init -y --profile minimal
source "$HOME/.cargo/env"
```

如果 crates.io 访问不稳定，可配置 cargo 镜像 `~/.cargo/config.toml`：

```toml
[source.crates-io]
replace-with = "rsproxy-sparse"

[source.rsproxy-sparse]
registry = "sparse+https://rsproxy.cn/index/"

[net]
git-fetch-with-cli = true
```

> 构建时 `sherpa-onnx-sys` 会从 GitHub Release 下载约 25MB 预编译静态库（`sherpa-onnx-v2.0.4-linux-x64-static-lib.tar.bz2`）。若目标机器无法访问 GitHub：可提前在可联网机器下载该包，设置 `SHERPA_ONNX_ARCHIVE_DIR=/path/to/archive`（或解压后设置 `SHERPA_ONNX_LIB_DIR=/path/to/lib`）再 `cargo build`。

### 2.3 获取代码

```bash
git clone https://github.com/sakura0-0/voice-input.git
cd voice-input
```

（已配置 SSH 的话也可用 `git@github.com:sakura0-0/voice-input.git`。）

### 2.4 下载并校验模型（约 4GB）

```bash
bash scripts/download_models.sh
```

脚本会：
- 下载并解压 SenseVoiceSmall int8、Silero VAD、CAM++、VoxLock int8、Whisper large-v3-turbo int8；
- 下载 llama.cpp 预编译包（`b13506`，linux x64）并创建 `~/.local/bin/llama-server`、`llama-cli` 软链；
- 下载 Qwen3-4B-Instruct-2507 Q4_K_M GGUF（约 2.5GB，默认走 hf-mirror）；
- 下载模型自带公开测试 WAV 到 `~/.local/share/voice-input/test_wavs/`；
- 最后执行 `sha256sum -c models.sha256` 校验全部模型。

可用环境变量：
- `HF_ENDPOINT=https://huggingface.co`：Qwen 改用 HuggingFace 官方源（默认 `https://hf-mirror.com`）
- `VOICE_INPUT_DATA=/path`：自定义数据目录（默认 `~/.local/share/voice-input`）

目录结果：

```
~/.local/share/voice-input/models/
├── sense-voice/{model.int8.onnx,tokens.txt}
├── silero_vad.onnx
├── campplus.onnx
├── voxlock/{enroll.onnx,chunk_int8.onnx}
├── whisper-large-v3-turbo/{turbo-encoder.int8.onnx,turbo-decoder.int8.onnx,turbo-tokens.txt}
└── llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf
~/.local/share/voice-input/llm/llama-b13506/
~/.local/bin/llama-server -> ...
```

下载慢或中断可重复执行脚本（支持续传/跳过已完成项）。

### 2.5 编译并安装

```bash
cargo build --release
bash scripts/install.sh
```

`scripts/install.sh` 会：
- 安装 `voice-input` 到 `~/.local/bin/voice-input`；
- 安装包装脚本 `~/.local/bin/voice-input-daemon.sh`；
- 安装开机自启 `~/.config/autostart/voice-input.desktop`；
- 如果不存在配置/热词，复制 `config.example.toml` → `~/.config/voice-input/config.toml`、`hotwords.example.txt` → `~/.config/voice-input/hotwords.txt`；
- 安装 ATVV 桥接脚本 `scripts/atvv_bridge.py` → `~/.local/bin/voice-input-atvv-bridge.py`；
- 启动守护进程（并提示缺少的系统命令、X11 检查结果、python3-dbus/gi 与 udev 规则提示）。

> 如果目标机器之前跑过旧的 Python SenseVoice + xbindkeys 方案，改用 `bash scripts/takeover.sh`：它会备份并停用旧方案后再安装启动新 daemon。

### 2.6 注册声纹（必须）

```bash
voice-input enroll --seconds 15
```

- 用你日常输入的**同一个麦克风/耳机**，在相对安静环境正常语速朗读 15 秒（建议包含中英混合、数字、人名/术语）。
- 生成 `~/.local/share/voice-input/voiceprint.json`（192 维声纹，0600）与 `enroll.wav`（用于 VoxLock 提取，0600）。
- 更换耳机/麦克风后需要重新 enroll（不同设备声纹分布不同）。
- **蓝牙语音遥控器（ATVV）**：需要先用 `bluetoothctl` 配对 `Chromecast Remote`，配置 `remote_atvv=true` / `remote_atvv_mac`，再用遥控器麦克风录制的 WAV 执行 `voice-input enroll --from-file <wav>`；同时保留旧内置麦声纹时备份为 `voiceprint.builtin.json` / `enroll.builtin.wav`，daemon 会按触发来源自动选择（遥控器语音键 → 遥控器声纹；键盘快捷键 → 内置麦声纹）。详细协议与步骤见 README 第十三节。
- 查看当前输入设备：

```bash
pactl info | grep 'Default Source'
pactl list sources short
```

若默认输入不对，可在 `~/.config/voice-input/config.toml` 设置 `source = "<源名>"`，或 `pactl set-default-source <源名>`。

### 2.7 验证

```bash
voice-input info                              # 查看配置、模型、LLM health/声纹状态
voice-input transcribe /path/to/test.wav --no-gate   # 仅 ASR（无需声纹）
voice-input test-file /path/to/test.wav       # 完整门控 + ASR（不粘贴）
voice-input test-file /path/to/test.wav --llm # 再叠加 LLM 纠错
```

然后按 **Ctrl+Shift+M** 说话：再按一次结束（或说完停顿 2.5s 自动结束），文本会粘贴到当前窗口。查看日志：

```bash
tail -f ~/.local/state/voice-input/daemon.log
tail -f ~/.local/state/voice-input/llm.log
```

首次启动时：
- SenseVoice/VAD/CAM++ 加载约 0.8–1.5s；
- VoxLock 预加载约 0.9s（若 `enhance = "auto"` 且 `enroll.wav` 存在）；
- llama-server 后台加载 Qwen 约 2.5–5s（加载完成前请求会自动回退原始 ASR 文本，不会卡住上屏）。

---

## 3. 配置迁移与调优

### 3.1 配置位置

| 路径 | 内容 |
|---|---|
| `~/.config/voice-input/config.toml` | 运行时配置（见 `config.example.toml`） |
| `~/.config/voice-input/hotwords.txt` | 热词表（每行一个术语，`#` 注释） |
| `~/.local/share/voice-input/voiceprint.json` | 声纹 profile（**生物特征，勿上传/勿分享**，0600） |
| `~/.local/share/voice-input/enroll.wav` | VoxLock 用的注册语音样本（勿分享，0600） |
| `~/.local/share/voice-input/models/` | 全部模型 |
| `~/.local/share/voice-input/llm/` | llama.cpp 运行时 |
| `~/.local/state/voice-input/daemon.log` | daemon 日志（默认不记录明文文本） |
| `~/.local/state/voice-input/llm.log` | llama-server 日志 |
| `~/.config/autostart/voice-input.desktop` | XDG 开机自启入口 |

迁移旧机器到新机器时：
- **可直接复制**：`config.toml`、`hotwords.txt`、整个 `models/` 与 `llm/`（省去重新下载）。
- **不要直接跨设备复用** `voiceprint.json`/`enroll.wav`：换机器/换麦克风后请在新机器上重新 `voice-input enroll --seconds 15`；如确实要迁移（麦克风完全相同），至少确保权限 0600 且仅本地保存。
- 换机器后按 `scripts/install.sh` 安装自启并重启 daemon。

### 3.2 低配置机器（内存/CPU 较弱）

| 目标 | 修改 |
|---|---|
| 关闭本地 LLM 纠错（省 ~4.7GB 内存） | 配置 `llm_enabled = false`；可 `bash scripts/stop_llm.sh` 停掉已运行的服务 |
| 换更小 LLM（更快） | 下载 Qwen3-1.7B / Qwen2.5-3B 的 Q4_K_M GGUF，配置 `llm_model_path = "..."`（llama-server 由 daemon 自动拉起，参数用 `llm_threads`/`llm_ctx_size`） |
| 关闭 VoxLock 按需提取 | `enhance = "off"`（省 ~80MB 常驻、混合段不再多花 1.5–3s） |
| 不需要 Whisper 引擎 | 可删除 `models/whisper-large-v3-turbo/`（约 1GB），并保持 `engine = "sensevoice"` |
| 需要更高语境准确性（长句） | 运行 `bash scripts/download_models.sh --extra-asr` 后设置 `engine = "qwen3_asr"`（可选 `"funasr_nano"`）；Qwen3-ASR 内存约 1.5GB，长句比 SenseVoice 慢但更准，短中文可能有繁体/数字格式差异 |
| 调整门控严格度 | `threshold`（默认 0.55）：调低提高召回、调高更严格；`gate_mode = "legacy"` 仅用于对比旧规则 |

### 3.3 切换引擎 / 开启全量 VoxLock

```toml
engine = "whisper"   # 可选 sensevoice（默认、推荐）或 whisper（Linux CPU 上明显更慢，中文实测更差）
enhance = "voxlock"  # off | auto（默认按需） | voxlock（整段全量提取，延迟明显增加）
```

> 当前网络/模型均为本地推理；只有 Qwen 纠错调用 `llm_endpoint`（默认 `http://127.0.0.1:8080`）。

---

## 4. 开机自启与手动启动

- 自启文件：`~/.config/autostart/voice-input.desktop`，`Exec=sh -c 'exec "$HOME/.local/bin/voice-input-daemon.sh"'`。
- 大多数 X11 桌面环境（GNOME/XFCE/KDE 等，只要支持 XDG autostart）都会在登录后启动它。
- 手动启动：

```bash
setsid nohup "$HOME/.local/bin/voice-input-daemon.sh" >/dev/null 2>&1 &
```

或前台调试：

```bash
voice-input daemon
```

停止：

```bash
pkill -f "$HOME/.local/bin/voice-input daemon"
bash scripts/stop_llm.sh   # 可选，停止本地 llama-server
```

> 本机是单实例（`/tmp/voice-input-daemon.lock`）；重复启动会报错退出。

---

## 5. 故障排查（Troubleshooting）

| 现象 | 排查/处理 |
|---|---|
| 按热键没反应 | 1) 确认是 **X11 会话**：`echo $XDG_SESSION_TYPE` 应为 `x11`；2) 检查旧 `xbindkeys` 是否占用同一热键：`pgrep -af xbindkeys`；3) 看 `daemon.log` 是否有“全局热键已注册”；4) 改配置 `hotkey`（如 `ctrl+alt+m`）并重启 daemon |
| 启动报“另一个 daemon 已在运行” | 已有实例；`pkill -f "$HOME/.local/bin/voice-input daemon"` 后重试 |
| 麦克风无声音 / 录音打开慢 | `pactl get-default-source` 确认默认源；`voice-input record --seconds 3 --out /tmp/t.wav` 测试；蓝牙耳机需要先连接并触发 HFP 切换（可能 0.5–2.5s），且 8k 窄带会降低声纹分数 |
| 提示“未检测到你的语音” | 多半是声纹未通过：确认声纹是用当前同一麦克风注册；调低 `threshold`（如 0.50）；看日志里的 `whole/median/pass/maxw/ambig/vox` 字段；在办公室嘈杂/多人说话时 `enhance="auto"` 会尝试 VoxLock |
| 声纹识别老不通过 | 重新 `voice-input enroll --seconds 15`（同一麦克风、安静环境、正常语速）；使用近场耳麦；必要时把常用词加入 `hotwords.txt` |
| 识别结果不连贯/同音字多 | 确认 `llm_enabled=true` 且 `voice-input info` 中 LLM health=true；看 `llm.log`；把专有名词加入 `hotwords.txt`；长句 LLM 会较慢（纯 CPU ~15 tok/s） |
| 上屏慢（>5s） | 看 `daemon.log` 的 `VAD/门控/ASR/增强/LLM` 分段耗时：① LLM 占大头时可换更小模型（3B/1.7B）或调低 `llm_timeout_ms`；② VoxLock 只在 `trim=false vox=true` 或 `voxlock_*` 时触发；③ 长句（100+字）LLM 会更慢 |
| LLM health=false / 连接失败 | 看 `~/.local/state/voice-input/llm.log`；确认 `~/.local/bin/llama-server` 存在且模型路径正确；端口 8080 是否被占；可 `bash scripts/stop_llm.sh` 后重启 daemon 自动拉起；daemon 会自动回退原始 ASR 文本 |
| 托盘/粘贴失败 | 确认 `xclip`、`xdotool` 已安装且 `DISPLAY` 正常；日志会提示“已复制到剪贴板，请手动按 Ctrl+V” |
| 桌面通知不显示 | 安装 `libnotify-bin`，确认 `DBUS_SESSION_BUS_ADDRESS` 正常；可临时设 `notify = false` |
| 模型下载失败/校验失败 | 网络是否可访问 GitHub/`hf-mirror.com`；删除损坏文件后重跑 `scripts/download_models.sh`（支持续传）；`HF_ENDPOINT=https://huggingface.co` 换源；校验必须匹配 `models.sha256` |
| `cargo build` 卡在下载预编译库 | 见 2.2 的 `SHERPA_ONNX_ARCHIVE_DIR` / `SHERPA_ONNX_LIB_DIR` 离线方式；或切换 cargo 镜像 |
| 内存不足/OOM | 关闭 LLM：`llm_enabled=false`；关闭 Whisper 模型；少开会话；查看 `free -h`、`ps -o rss -p $(pgrep -f llama-server)` |
| 蓝牙遥控器语音键没反应/没有输入音频 | 1) `bluetoothctl info <MAC>` 确认 `Connected: yes`；2) 确认 config 中 `remote_atvv=true`、`remote_atvv_mac` 正确；3) 看 daemon.log 是否有 `ATVV listening` / `CAPS` / `STREAM_START`；4) 只能有一个 ATVV 桥接进程（`pgrep -af voice-input-atvv-bridge.py`），多余的 kill 掉；5) 确认已安装 `python3-dbus python3-gi`；6) 遥控器语音键需**按住不放**直到说完 |
| 遥控器语音键有提示但识别结果为空/声纹拒绝 | 当前声纹需与该遥控器麦克风匹配：用遥控器按住朗读 15–25 秒保存 WAV 后 `voice-input enroll --from-file <wav>`；旧快捷键内置麦声纹备份为 `voiceprint.builtin.json`/`enroll.builtin.wav` |
| 遥控器其他按键无法触发录音 | 需要 `remote_evdev="auto"`、`remote_key_codes=[...]`，并安装 `deploy/99-voice-input-remote.rules` 到 `/etc/udev/rules.d/` 后 `udevadm control --reload-rules && udevadm trigger --subsystem-match=input --action=change`（或临时 `setfacl -m u:$USER:rw /dev/input/eventXX`） |
| 不想要个人数据 | 删除 `~/.local/share/voice-input/voiceprint*.json`、`enroll*.wav`、`~/.config/voice-input/`、`~/.local/state/voice-input/`；它们都不在 Git 仓库中 |

---

## 6. 卸载与回滚

### 6.1 从旧 Python SenseVoice 迁移后的回滚

```bash
bash scripts/rollback.sh
```

会停止 voice-input + llama-server，恢复 `~/.xbindkeysrc` 与旧的 `sensevoice.desktop`，并重新启动旧 `start_sensevoice.sh`。

### 6.2 全新部署的卸载

```bash
pkill -f "$HOME/.local/bin/voice-input daemon" 2>/dev/null || true
bash scripts/stop_llm.sh
rm -f "$HOME/.config/autostart/voice-input.desktop"
rm -f "$HOME/.local/bin/voice-input" "$HOME/.local/bin/voice-input-daemon.sh" "$HOME/.local/bin/voice-input-atvv-bridge.py"
rm -f "$HOME/.local/bin/llama-server" "$HOME/.local/bin/llama-cli"
rm -rf "$HOME/.local/state/voice-input" "$HOME/.local/share/voice-input" "$HOME/.config/voice-input"
# 可选：如不再需要 Rust 工具链
# rm -rf "$HOME/.cargo" "$HOME/.rustup"
```

> 卸载前请确认 `~/.local/share/voice-input/` 内没有还需要保留的声纹/模型；模型可重新下载，但声纹需重新注册。

---

## 7. 隐私与安全

- 声纹 `voiceprint.json` 与 `enroll.wav` 属于生物特征数据：存放于本地 0600 权限、目录 0700；**不要提交到 Git、不要上传网盘/聊天工具**。
- 识别默认只在内存中处理音频；被拒绝/未通过声纹的音频不落盘；daemon 日志默认只记录分数、耗时与文本长度（`debug_log_text=true` 才会记录识别文本）。
- LLM 只连接本机 `127.0.0.1:8080`；运行时无需外网。
- 本项目未附带许可证文件；第三方模型（SenseVoice/FunASR、Silero VAD、3D-Speaker/CAM++、VoxLock、Whisper、Qwen3、llama.cpp、sherpa-onnx）各有自己的许可证与使用条款，再分发/商用前请自行核对。
- ATVV 桥接脚本通过 BlueZ D-Bus 读取遥控器 BLE GATT 音频；它需要系统 Python 的 `dbus`/`gi` 模块，不访问网络、不落盘长期保存音频（仅 `/dev/shm/voice-input-atvv` 临时 WAV，Rust daemon 读取后立即删除）。

---

## 8. 部署检查清单（逐项打勾）

- [ ] 目标机是 Linux x86_64 + **X11** 桌面会话
- [ ] 已安装 `parecord xclip xdotool notify-send`、`bzip2/curl/aria2`、C 编译工具链
- [ ] `rustc/cargo` 为较新 stable（≥1.88；Ubuntu apt 的 1.75 不行）
- [ ] `bash scripts/download_models.sh` 全部校验通过（`models.sha256`）
- [ ] `cargo build --release` 成功
- [ ] `bash scripts/install.sh` 完成并 daemon 启动
- [ ] `voice-input info` 显示 `gate_mode=adaptive`、`LLM health=true`（或按需关闭 LLM）
- [ ] 已用目标麦克风运行 `voice-input enroll --seconds 15`
- [ ] 按快捷键能录音、上屏；`daemon.log` 显示对应段 reason 与 LLM 结果
- [ ] （可选）遥控器：`bluetoothctl` 配对 Chromecast Remote、配置 `remote_atvv=true`、安装 `python3-dbus python3-gi`；按语音键能看到 `ATVV STREAM_START` 与“录音中（遥控器）”通知并用遥控器声纹通过门控
- [ ] 把办公常用人名/项目名/术语加入 `~/.config/voice-input/hotwords.txt`
- [ ] （可选）用 `bash scripts/record_bench.sh` 录本机真实办公语音做一次 `voice-input compare`
