# voice-input（SenseVoice + 声纹门控，Rust 重写版）

把原来的 Python FunASR SenseVoice 语音输入重写成单进程 Rust 守护进程，加入声纹门控（只识别本人），并大幅降低延迟。

> **部署到其他 Linux 机器**请阅读 [DEPLOYMENT.md](DEPLOYMENT.md)（系统依赖、模型下载、编译安装、配置迁移、故障排查与卸载清单）。

> 更新：已完成 Step 1 流程优化（整段合并识别、VAD 边界回补、关闭强制补逗号、短段上下文继承、自动停止延长到 2.5s），并加入可切换引擎 `sensevoice` / `whisper`（Whisper large-v3-turbo int8 已下载）。13 段真实人声 + 真人注册录音对比见 `bench/README.md` 与下文第九节。

## 一、原实现逆向分析与慢的原因

旧方案链路：

```
xbindkeys (Ctrl+Shift+M) → sv_type.py
  → arecord 写 /tmp/sv_recording_raw.wav → 再按一次 kill arecord → sleep 0.3s → 复制为 /tmp/sv_recording.wav
  → Unix socket /tmp/sv_server.sock → sensevoice_server.py (FunASR SenseVoiceSmall, PyTorch CPU)
  → 返回文本 → xclip 写剪贴板 → sleep 0.15s → xdotool ctrl+v
```

实测日志（`/tmp/sv_server.log`）和源码分析出的瓶颈：

| 瓶颈 | 实测 | 说明 |
|---|---|---|
| 懒加载模型 + 联网检查 | 首次按键 **9.28s** 才加载完成 | `AutoModel` 首次请求才加载 936MB `model.pt`，还会访问 pypi 检查更新、访问 ModelScope 拉取/校验 20 个文件（每次启动都联网） |
| 并发重复加载 | 第二个请求又加载 3.82s | `get_model()` 无锁，两个请求同时看到 `_model is None`；并且共用的 `/tmp/sv_recording.wav` 被覆盖，两轮识别出同一段文本 |
| `sleep(0.3)` | 每次停止固定浪费 ~300ms | `arecord` 被 SIGTERM 后 11–34ms 就退出，300ms 纯浪费 |
| `sleep(0.15)` | 剪贴板后固定 150ms | 无同步依据 |
| arecord 子进程 + 临时文件 | 启动 ~25–35ms，无预录 | 每次 fork 进程、写 `/tmp` 临时 WAV |
| 每次按键 fork Python 客户端 | ~10–30ms | xbindkeys 每次重新起 `sv_type.py` |
| 识别引擎本身 | 0.08–0.20s | FunASR PyTorch 4 线程，RSS 1.86GB / 52 线程 |
| 共 2 个 xbindkeys 进程 | — | 有双触发风险 |
| 隐私/竞态 | — | `/tmp/sv_recording.wav` 0644、socket 0666、日志记录明文转写结果 |

实际感知的“慢”主要来自**首次使用 10s 冷启动**、**每次 stop 后的固定 sleep**、**子进程/临时文件链路**，以及手动按两次的交互；模型推理本身占比并不大。本轮重写把上述全部消除。

另注：当前系统默认录音源是内置模拟麦 `alsa_input.pci-0000_00_1f.3.analog-stereo`（ALC897）；两个蓝牙耳机（Redmi Buds 6、CIYINSO Mars2）处于已配对未连接状态；BT66 是 USB 数字播放设备，没有采集通道。因此旧链路目前实际抓的是内置麦。接入蓝牙耳机作为输入时会触发 A2DP→HFP 切换（典型 0.5–2.5s，且 8k 窄带会降低识别与声纹效果），这是硬件/协议层延迟，软件无法消除。

## 二、新方案架构

Rust 主程序 `voice-input`（`~/voice-input`，已安装到 `~/.local/bin/voice-input`），ONNX Runtime 静态嵌入，无 torch、运行时零联网。

> 可选蓝牙遥控器语音输入：代号为 `scripts/atvv_bridge.py` 的 Python 3 辅助脚本通过 BlueZ D-Bus 接收 Google TV/Chromecast 遥控器语音键的 BLE ATVV 音频并交给 Rust daemon（仅 `remote_atvv=true` 时启用，见第十三节）。核心识别/声控/LLM 调度仍为 Rust 二进制。

```
Ctrl+Shift+M (global-hotkey, XGrabKey)
   ↓
parecord --raw --format=s16le --rate=16000 --channels=1 --latency-msec=20
   ↓ 直读 stdout 管道到内存（无临时文件、无 sleep）
RMS 静音检测自动停止（默认尾部静音 1.2s，或再按一次热键手动停止）
   ↓
[可选] VoxLock 目标说话人隔离（enhance="voxlock"，需注册音频，较慢，默认关闭）
   ↓
Silero VAD 分段（512 样本窗口）
   ↓
CAM++ 声纹校验：每段提 192 维 embedding，与注册 centroid 算 cosine
   ≥1.8s 的段追加 1.5s/0.75s hop 滑窗投票；阈值 0.55（可调）
   未通过段直接丢弃，不送 ASR、不写剪贴板
   ↓
SenseVoiceSmall int8 ONNX 逐段识别（4 线程）
   ↓
xclip 写剪贴板 → 30ms → xdotool --clearmodifiers ctrl+v
```

关键设计：

- 模型在守护进程启动时全部加载（约 0.8–0.9s），之后常驻；不联网、不产生临时 WAV。
- **声纹门控 fail-closed**：未注册声纹、声纹文件损坏、门控出错时都不识别、不上屏。
- 短于 `min_segment_secs`（0.35s）的段拒收；0.35–1.8s 用整段 embedding；混合语音用长段滑窗投票（≥60% 窗口过阈值且中位数过阈值才放行）。
- 本人声纹可随时重录：守护进程每次停止时重新读取 `voiceprint.json` 和 `enroll.wav`，无需重启。
- 隐私：`voiceprint.json` / `enroll.wav` 权限 0600、目录 0700；默认日志不记录识别文本和声纹嵌入；被拒音频不落盘。
- 实测资源占用：daemon RSS 约 349MB、5 线程（旧 Python 约 1.86GB / 52 线程）。

## 三、实测效果

样本：`/tmp/sv_recording.wav`（用户本人约 1.79s 真实录音，早期用于快速冒烟注册）；其他说话人取 sherpa-onnx 自带测试音频（`zh-voice-sample-f/m`, `zh.wav`, `en*.wav`）。用户后续已用真实麦克风注册 8 样本 / 23.5s 声纹，最新对比见第九节与 `bench/README.md`。

| 场景 | 结果 |
|---|---|
| 本人短句（直接 16k 文件） | 声纹相似度 **0.97–0.985**，全部通过；ASR 正确 |
| 本人声音经 PipeWire 虚拟麦 48k→16k 回环 | 声纹相似度 **0.73**，通过；`stop→上屏 145–156ms` |
| 其他女声/男声/中英文测试音频 | 相似度 **-0.12 ~ +0.08**，全部拒绝；`stop→上屏 121ms`，剪贴板保持不变 |
| 冷启动 | 守护进程加载全部模型 **0.71–0.94s**（旧版首次 9.28s） |
| 热路径延迟（虚拟麦 5s 录音，2 段） | 停止 1ms → VAD 20–39ms → 门控 20–30ms → ASR 56–74ms → 剪贴板/粘贴 2–59ms；`stop→上屏 ≈145–156ms` |
| 32.5s 混合语音 6 段的离线识别 | VAD 17–90ms，ASR 0.59s |
| VoxLock 目标说话人隔离（可选） | 32.5s 音频增强耗时 **5.21s**（RTF≈0.16）；3.66s 语音 **1.56s**；会明显增加延迟并可能让 ASR 出现少量偏差，所以默认 `enhance="off"` |

阈值说明：默认 0.55。本人同麦克风分数通常 0.7–0.98，他人通常在 0.1 以下，余量很大；换设备/耳机（尤其蓝牙 HFP 8k）会拉低相似度，务必**用日常输入所用的同一个麦克风/耳机注册**。可用 `voice-input threshold 0.60` 或配置 `threshold = 0.6` 调整。

局限（请知悉）：

- 门控是“识别前按段过滤”，不是真正的语音分离：同一段里本人和同事同时说话时，CAM++ 拿到的是混合声纹，可能整段误拒，或本人占主导时带出少量同事的词。需要更强的重叠语音隔离可打开 `enhance = "voxlock"`，但它较慢且非完美。
- 极短语气词（“嗯/对/好”，<0.35s 或声纹方差大）可能被过滤。
- 声纹不防录音回放/合成语音；同性别同音色同事的极端情况仍可能误接受。
- 蓝牙耳机作为麦克风有 HFP 切换延迟与带宽损失；VoxLock 需要 `enroll.wav` 至少 3 秒（不足已自动补静音，建议正式注册时 ≥10 秒有效语音）。

## 四、文件与模型

- 项目源码：`~/voice-input`（`src/config.rs`, `audio.rs`, `profile.rs`, `speech.rs`, `enroll.rs`, `daemon.rs`, `main.rs`）
- 对比测试集与结果：`~/voice-input/bench/`（音频文件不随仓库分发；见 `bench/README.md`）
- 示例配置：`~/voice-input/config.example.toml`；示例热词：`~/voice-input/hotwords.example.txt`
- 部署与移植文档：`~/voice-input/DEPLOYMENT.md`；新机安装脚本：`scripts/install.sh`
- 蓝牙遥控器 ATVV 桥接：`scripts/atvv_bridge.py`（安装到 `~/.local/bin/voice-input-atvv-bridge.py`）；遥控器按键触发 udev 规则：`deploy/99-voice-input-remote.rules`
- 模型/运行时下载脚本：`scripts/download_models.sh`（按 `models.sha256` 校验；模型权重与 llama.cpp 不提交到 Git）
- 二进制：`~/.local/bin/voice-input`
- 模型目录：`~/.local/share/voice-input/models/`（共约 332MB，SHA256 见 `~/voice-input/models.sha256`）
  - `sense-voice/model.int8.onnx` + `tokens.txt` —— SenseVoiceSmall ONNX int8（来自 sherpa-onnx `asr-models` release）
  - `silero_vad.onnx` —— Silero VAD
  - `campplus.onnx` —— 3D-Speaker CAM++ 声纹（192 维）
  - `voxlock/enroll.onnx` + `chunk_int8.onnx` —— VoxLock 目标说话人隔离（可选）
  - `whisper-large-v3-turbo/turbo-{encoder,decoder}.int8.onnx` + `turbo-tokens.txt` —— Whisper large-v3-turbo int8（约 989MB，可选引擎）
- 声纹数据：`~/.local/share/voice-input/voiceprint.json` 与 `enroll.wav`（0600）
- 配置：`~/.config/voice-input/config.toml`（首次 `daemon` 自动生成）
- 日志：`~/.local/state/voice-input/daemon.log`（不记录文本，除非 `debug_log_text=true`）
- 旧实现备份：`~/.local/share/voice-input/legacy-backup/`

## 五、常用命令

```bash
# 用当前麦克风正式注册声纹（推荐 15s，安静环境，正常语速，中英数字混合）
voice-input enroll --seconds 15
# 指定录音源（可选，默认跟随系统默认输入）
voice-input enroll --seconds 15 --source <pactl source name>
# 从已有 wav 注册（测试）
voice-input enroll --from-file /path/to/my.wav

# 用 wav 文件测试门控（不粘贴）
voice-input test-file /path/to/test.wav
voice-input test-file /path/to/test.wav --no-gate          # 关闭门控
voice-input test-file /path/to/mixed.wav --enhance voxlock # 试 VoxLock 隔离
# 仅识别文件
voice-input transcribe /path/to/test.wav --no-gate

# 从麦克风录 wav 做排查
voice-input record --seconds 5 --out /tmp/rec.wav

# 查看配置、声纹状态
voice-input info
# 修改阈值
voice-input threshold 0.60

# 守护进程（前台，调试用）
voice-input daemon
```

## 六、配置项（`~/.config/voice-input/config.toml`）

| 字段 | 默认 | 说明 |
|---|---|---|
| `hotkey` | `"ctrl+shift+m"` | 全局热键（global-hotkey 语法） |
| `engine` | `"sensevoice"` | ASR 引擎：`sensevoice`（快、中文推荐）或 `whisper`（large-v3-turbo int8，慢、本机中文实测更差） |
| `whisper_language` | `""` | Whisper 语言：空/`auto` 自动检测，或 `zh`/`en`；目前自动整体优于强制 zh |
| `whisper_num_threads` | `8` | Whisper 编码器/解码器线程数 |
| `source` | `null` | `parecord -d` 的源名；空/null 跟随系统默认输入 |
| `language` | `"auto"` | SenseVoice 语言：auto/zh/en/ja/ko/yue |
| `use_itn` | `true` | 数字/标点逆文本正则化 |
| `num_threads` | `4` | ASR 线程数 |
| `auto_stop_ms` | `2500` | 说完后静音多久自动结束；`0` 关闭（仅手动再按热键） |
| `auto_stop_rms` | `0.012` | 自动停止的语音能量阈值 |
| `max_record_secs` | `120.0` | 最长录音保护 |
| `min_record_secs` | `0.35` | 过短录音忽略 |
| `gate_enabled` | `true` | 声纹门控开关（不建议关） |
| `gate_mode` | `"adaptive"` | 门控模式：`adaptive`（滑窗分层 + 本人窗口拼接 + VoxLock 兜底）或 `legacy`（旧规则，仅用于 A/B 对比） |
| `threshold` | `null` | 覆盖声纹文件里的阈值；`null` 用 profile 自带值 |
| `min_segment_secs` | `0.25` | 短于此的语音段直接拒绝（<1.0s 且紧邻本人段可走上下文继承） |
| `enhance` | `"auto"` | `"off"`（关闭）/ `"auto"`（混合/门控失败段按需 VoxLock 提取）/ `"voxlock"`（整段全量提取，慢） |
| `paste` | `true` | 自动 Ctrl+V；`false` 仅写剪贴板 |
| `notify` | `true` | 桌面通知 |
| `debug_log_text` | `false` | 日志是否记录识别文本（办公室环境建议保持 false） |
| `llm_enabled` | `true` | 是否调用本地 LLM 做纠错顺滑 |
| `llm_autostart` | `true` | daemon 启动时若 llama-server 未就绪则自动拉起 |
| `llm_endpoint` | `"http://127.0.0.1:8080"` | llama-server 本地 OpenAI 兼容地址 |
| `llm_bin` | `null` | llama-server 路径（默认 `~/.local/bin/llama-server`） |
| `llm_model_path` | `null` | GGUF 路径（默认 `<data_dir>/models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf`） |
| `llm_threads` | `16` | llama-server 线程数 |
| `llm_ctx_size` | `4096` | 上下文窗口 |
| `llm_timeout_ms` | `4000` | LLM 请求超时，超时自动回退原始 ASR 文本 |
| `llm_hotwords_file` | `null` | 热词表路径（默认 `~/.config/voice-input/hotwords.txt`） |
| `llm_context_sentences` | `2` | 传入上文句数（仅内存保存，不落盘） |
| `remote_evdev` | `null` | 可选：`"auto"` 或 `/dev/input/eventXX`，监听遥控器其他按键触发录音（需要 udev 权限规则） |
| `remote_device_name` | `"Chromecast Remote Keyboard"` | `remote_evdev="auto"` 时匹配的 evdev 设备名 |
| `remote_key_codes` | `[]` | 触发录音切换的 Linux KEY_* 键码列表（如 `[588, 589]`） |
| `remote_atvv` | `false` | 是否启用蓝牙遥控器 ATVV 麦克风（Google TV/Chromecast 遥控器语音键） |
| `remote_atvv_mac` | `null` | 遥控器蓝牙 MAC，如 `"4A:70:6D:2C:D1:1E"` |
| `remote_atvv_script` | `null` | ATVV 桥接脚本路径（默认 `~/.local/bin/voice-input-atvv-bridge.py`） |
| `models_dir` / `data_dir` | `null` | 自定义模型/数据目录 |

## 七、切换与回滚

当前旧方案（Python + xbindkeys）仍在运行未被改动。切换需执行（会停旧进程、停用旧自启、安装新自启并启动守护进程）：

```bash
bash ~/voice-input/scripts/takeover.sh
```

回滚到旧方案：

```bash
bash ~/voice-input/scripts/rollback.sh
```

切换后：
- 热键为 **Ctrl+Shift+M**（与旧方案一致）；按一次开始，说话，再按一次结束；或说完停顿 1.2s 自动结束并上屏。
- 开机自启文件：`~/.config/autostart/voice-input.desktop` → `~/.local/bin/voice-input-daemon.sh`。
- 首次使用需用真实麦克风运行 `voice-input enroll --seconds 15` 注册声纹（`voiceprint.json`）；更换耳机/麦克风后需重新注册。

## 八、已知说明

- 实测同一注册声纹下：短样本相似度约 0.59，完整句子约 0.71–0.85，其他说话人约 -0.1~0.1（仅供参考，以实际麦克风注册为准）。
- 蓝牙耳机接入：先连接耳机（`bluetoothctl connect <MAC>`），确认 `pactl list sources short` 出现耳机 HFP 输入源，然后要么把它设为默认源，要么在配置里 `source = "<源名>"`；用这只耳机重新 `voice-input enroll`。A2DP 播放与 HFP 采集互斥，打开录音会有 0.5–2.5s 硬件切换延迟。
- 旧模型缓存（`~/.cache/modelscope`、`~/.sensevoice-venv`）未删除；确认新方案稳定且不需要回滚后，可自行清理约 2.6GB 空间。


## 九、Step 1 流程优化与 Whisper 引擎对比（2026-12-19）

### 流程修正（已上线）

1. `auto_stop_ms` 1200 → **2500**：避免思考停顿把一句话切断（配置可改 0 关闭自动停止）。
2. **整段合并解码**：通过声纹的 VAD 段用 0.25s 静音合并为 ≤25s 的块，一次送 ASR；不再逐段独立识别，保留句内上下文；长音频按 25s 切块。
3. **VAD 边界回补**：实测 Silero 会把弱起音/句尾截掉（如 `zh-voice-sample-f.wav` 晚 0.5s 才检测到），现在从原始音频按邻近间隙安全回补前后 0.8s/0.5s（段间按间隙对半拆分避免重复），显著改善开头/结尾丢字。
4. 拼接文本不再强制补“，”，只保留模型标点。
5. 门控最小值 0.35 → **0.25s**；<1.0s 的短段若分数 ≥ 阈值-0.12 且紧邻已通过的本人段（间隔≤1s），走“上下文继承”放行，避免句子中间被挖空（日志里可见 `reason=context_inherit`）。

### Whisper large-v3-turbo int8（可切换）

- 模型位置：`~/.local/share/voice-input/models/whisper-large-v3-turbo/`（约 989MB）
- 配置切换：`engine = "whisper"`（或 `voice-input test-file xxx.wav --engine whisper` 临时试）
- 下载源：`https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-turbo.tar.bz2`
- 注意：sherpa-onnx 的 Whisper 实现不支持 `initial_prompt`/热词；语言默认自动检测，`whisper_language = "zh"` 在混合语种/英文上会严重退化，不建议。

### 实测结论

完整数据见 `bench/README.md`、`bench/results_final.tsv`、`bench/results_user_enroll_*.txt`：

- **SenseVoice（保留为默认）**：流程修正后 13 段测试语料中中文/英文/日/韩/粤短句 CER 多数 0.000（此前 zh.wav 0.077、zh-voice-sample-f 0.286、旧测试样本 0.500，全部归零）；1–7s 音频处理总耗时约 60–380ms。
- **Whisper**：英文长句/8k 电话音质略优于 SenseVoice（0/1/8k.wav CER 0.000/0.005/0.000），但中文短句明显更差（CER 0.077–1.167，常输出繁体、缺标点、短音频截断/误判语言），速度慢 4–14 倍（4–16s 音频 ASR 1.2–3.8s，32.5s 音频 7.0s）。
- **真人测试录音（25.5s《心经》，带门控本人全部通过）**：SenseVoice 门控 779ms + ASR 496ms，CER 22.6%（“观自在→观子在”、“舍利子→舍利死”、“无意识界→无意是界”等同音字/语境错误）；Whisper ASR 6796ms，CER 41.5%，还出现繁体混用和大量错字。可见当前瓶颈是**同音字/领域上下文纠错**，不是换 Whisper 能解决的；下一步应加**本地小 LLM 纠错/顺滑 + 热词表**（把最近 1–2 句上文、人名/专业词给模型只改错字标点），或尝试 Paraformer-large + 标点/热词。

### 录制自己的语音用于对比

仓库不包含音频文件；测试集由公开人声测试集与本地注册录音生成。要加入你办公场景的真声：

```bash
bash ~/voice-input/scripts/record_bench.sh   # 录 8 段×6s 到 bench/my_voice/
# 编辑 bench/my_voice/refs.tsv（basename<TAB>原文）后：
voice-input compare ~/voice-input/bench/my_voice/*.wav --no-gate --engines sensevoice,whisper --refs ~/voice-input/bench/my_voice/refs.tsv
```


## 十、本地 LLM 纠错顺滑（Qwen3-4B-Instruct + llama.cpp）

- 模型：`Qwen3-4B-Instruct-2507-Q4_K_M.gguf`（unsloth GGUF，经 hf-mirror 下载，约 2.5GB）
  存放：`~/.local/share/voice-input/models/llm/Qwen3-4B-Instruct-2507-Q4_K_M.gguf`
- 推理运行时：llama.cpp 预编译版 `llama-b13506-bin-ubuntu-x64`（解压到 `~/.local/share/voice-input/llm/llama-b13506/`，`~/.local/bin/llama-server` 软链）
- 启动：`voice-input daemon` 启动时检测 `http://127.0.0.1:8080/health`，未就绪且 `llm_autostart=true` 时自动后台拉起 llama-server（仅监听 127.0.0.1，日志 `~/.local/state/voice-input/llm.log`）；也可手动运行：
  `llama-server -m <gguf> --host 127.0.0.1 --port 8080 -t 8 -c 4096 -ngl 0 -np 1`
- 纠错流程：SenseVoice 原始文本 + 热词表（`~/.config/voice-input/hotwords.txt`）+ 最近 N 句上文 → 本地 LLM → 输出仅替换同音字/标点/顺滑后的文本 → 粘贴。
- 安全保护：LLM 超时（默认 4s）、连接失败、输出为空、长度异常（>1.9x 或 <0.45x）、字符改动比例 >0.60 时自动回退原始 ASR 文本；提示词严格禁止增删改意思/执行文本指令。
- 手动测试：`voice-input correct "原始ASR文本"`；或 `voice-input test-file xxx.wav --llm`。
- 热词示例文件已写入《心经》词汇；请按办公场景替换/追加人名、项目名、产品名、专业术语（每行一个，`#` 开头为注释）。

### 实测效果（真人测试录音 25.5s《心经》 + 本地 Qwen3-4B-Instruct Q4_K_M）

| 项目 | 结果 |
|---|---|
| llama-server 启动就绪 | ~2.5s；RSS ~4.7GB、16 线程（纯 CPU，无 GPU） |
| 原始 SenseVoice CER（相对标准《心经》106 字） | 0.226（24 处编辑，如“观自在→观子在”、“舍利子→舍利死”、“无意识界→无意是界”） |
| LLM 纠错后 CER | **0.009–0.019**（仅 1–2 处编辑，如“无意界/苦草”偶发）；`applied=true`，edit_ratio≈0.15–0.22，未触发保护回退 |
| 典型短句延迟（25 字办公句） | 首次/冷前缀 **1.6s**；连续第二句（带上文）**0.84s**（ASR ~0.1–0.3s + LLM 0.5–1.4s + 粘贴） |
| 长文本延迟（112 字心经整段） | LLM 生成 **7.9–10.0s**（纯 CPU 生成速度约 13–15 tok/s；首次 prompt prefill 约 0.5–2.4s，之后 LCP 缓存复用前缀很快） |
| 完整 test-file（门控+ASR+LLM） | 11.3s：VAD 89ms + 门控 871ms + ASR 578ms + LLM 8774ms |
| 超时保护 | 动态超时 = max(`llm_timeout_ms`, 字数×120ms+2s)，上限 30s；超时/异常回退原始 ASR 文本 |

结论：**纠错效果非常明显（CER 22.6% → ~1%）**；短句 1–2s 可接受，长句 100+ 字会到 8–10s。如果嫌长句慢，可选：换更小的 Qwen3-1.7B/2.5-3B Q4（速度约 2–3 倍、纠错略弱），或仅对长句/含热词候选时触发 LLM。


## 十一、自适应门控 + VoxLock 按需提取（2026-12-19 晚）

针对“多人声同时说话导致声纹整段被拒”的问题，已上线：

### 1. 配置变更

```toml
gate_mode = "adaptive"   # 分层滑窗门控 + 高分窗口拼接 + 按需 VoxLock
enhance = "auto"         # off | auto | voxlock
```

### 2. 新门控流程

1. **长段（≥1.8s）**：CAM++ 整段分数 + 1.5s 滑窗/0.75s hop 分数；统计 `pass`(≥阈值) / `maxw` 最大窗 / `ambig` 模糊窗比例（阈值−0.15 ~ 阈值）。
2. **干净本人段**：维持原规则 `whole≥θ && median≥θ && pass≥0.60` → `ok_windowed`，不跑 VoxLock，延迟不变。
3. **临界/本人主导混合段**（如日志 20:23 `whole=0.706, pass=0.55`）：
   - 满足 `near_miss` 且无明显重叠嫌疑：直接用**本人高分窗口拼接**音频送 ASR（`trim_target`），零额外模型延迟；
   - 若疑似重叠（`ambig>0.30` 且 `pass<0.75`）或 `near_miss` 不满足但存在弱本人证据（`whole≥θ-0.30` 或 `maxw≥θ-0.25`）：自动对该段运行 **VoxLock 目标人提取**（调用已注册 `enroll.wav`），提取后重新滑窗校验：
     - `whole≥θ && median≥θ && pass≥0.60` → `voxlock_ok`；
     - 或强窗/整段仍可判本人 → 提取高分窗口 `voxlock_trim`（至少 0.5s）；
     - 证据不足 → `voxlock_failed` 拒绝，不输出乱码。
4. **短段**：<1.0s 同时比较原音频与补零到 1.0s 的 embedding 取高分者（避免补零导致分数下降误拒，实测旧样本从 0.533 恢复 0.590）；1.0–1.8s 被拒但 `whole≥θ-0.30` 时也可走 VoxLock 兜底；仍保留相邻已接受段的“上下文继承”。
5. VoxLock 单段上限 15s，超过（如 25s 长录音）只用窗口裁剪，不做全段 VoxLock，避免 5s 级额外延迟。
6. 日志新增字段：`maxw=`（最大窗口分）、`ambig=`（模糊窗比例）、`trim=`、`vox=`，reason 可能为 `ok_windowed / trim_target / voxlock_ok / voxlock_trim / voxlock_failed / context_inherit / voice_mismatch`。

### 3. 合成混合语料验证（`bench/make_mixed.py`、`bench/mixed_adaptive_auto_final.tsv`）

用 25.5s 真人注册语音 + 测试集同事女声/男声，按能量比例（0.4×/0.8×/1.2× 本人 RMS）叠加生成连续重叠混合音频（10s/25.5s/1.5s），并加入纯同事、纯本人、短段对照。最终结果（`gate_mode=adaptive, enhance=auto`）：

| 场景 | 结果 |
|---|---|
| 纯同事控制段（f/m 男女声 10s、25.5s、1.5s） | **全部拒绝，0 误接受**；不触发 VoxLock（~0.02–0.9s） |
| 干净本人控制段（2s/10s/25.5s/1.5s） | 全部接受；门控 10–829ms，延迟与旧版基本一致；`user_full` / 25.5s 真人录音走 `ok_windowed`，不触发 VoxLock |
| 混合 0.4× 同事（f/m 10s） | **两段均通过 VoxLock 救回**：`voxlock_ok`，门控 ≈0.6s + VoxLock ≈2.0–2.3s + ASR ≈0.2s |
| 混合 0.4× 同事（f 25.5s，>15s 上限且 ambig=0.33） | 拒绝（fail-closed；超 15s 不做全段 VoxLock，歧义重叠段不直接裁剪） |
| 混合 0.8×/1.2×（同事持续覆盖更响） | 全部快速拒绝（~0.3s），不触发 VoxLock，避免伪造/提取残留导致的误接受 |
| 混合短段 1.5s（f/m 0.4×） | 拒绝；f 短段会尝试 VoxLock（~0.2s）后因证据不足拒绝 |
| 25.5s 真人《心经》录音 + LLM | `ok_windowed`，门控 800ms、ASR 491ms、LLM 8453ms，CER **0.0094** |

### 4. 代码审查后的加固（已应用）

独立 review 后补了这些保护：
- **VoxLock 入口收紧**：必须同时满足 `原音频 max窗口 ≥ θ−0.08` 且 `整段 ≥ θ−0.20` 才进入提取（不再用宽松 OR，纯同事不触发）；提取后要求长度比 0.5–1.6、并重新满足整段/窗口+通过率条件才接受；拒绝时不出乱码。
- **歧义重叠保护生效**：`ambig>0.30 且 pass<0.75` 的近临界段不再走裁剪兜底，只有 VoxLock 成功才能接受（`enhance=off` 或 >15s 时直接拒绝）。
- **长段安全**：单段音频若超过 25s 会均衡切分（避免 Whisper 30s 窗口截断，也避免小尾块导致 ASR 幻觉）；VAD 30s 段+前后回补不再越界。
- **短段判定**：<1.0s 先用原音频 embedding，只有 CAM++ 返回不可用才补零到 1.0s（不再取两者最高分，避免双重机会抬高误接受）；legacy 模式保持原逻辑仅供对比。
- **上下文继承**：阈值收紧到 `θ−0.10`，禁止连续链式继承，跳过被裁剪/VoxLock 覆盖的邻居。
- **边界不重复/不浪费**：只有相邻 VAD 段也被接受时才平分间隙 padding；相邻被拒绝时用足剩余间隙回补起音/尾音；被拒绝段不会导致前后本人段丢字。
- **延迟归因准确**：`门控` 计时不含 VoxLock 时间，`增强` 独立计时，两者相加等于处理总时间；`stop->上屏` 现在从停止热键时刻起算（含收尾与声纹读取）。
- **VoxLock 模型在 daemon 启动时预加载**（实测约 0.9s），首次混合段兜底不再在请求路径里加载模型；修复 `mtime=0` 时重复加载问题。
- **配置校验**：`engine / gate_mode / enhance / threshold` 非法值启动时报错，不再静默降级。
- 其他：删除无用的 per-segment 文本字段、`max_score` 同时统计最大窗口分、通知文案区分“拒绝 N 段”不再一律说成他人语音。

### 5. 已知局限

- 0.8×/1.2× 这种同事持续覆盖更响的场景仍无法可靠提取（fail-closed 拒绝）；>15s 的歧义重叠长录音目前也不做 VoxLock（不会误上屏，但可能漏掉本人语音）。真实办公室偶发插话后再用本机实测；如需覆盖长录音可把上限做成配置或分段提取。
- VoxLock 提取后仍用同一 CAM++ profile 校验，虽已收紧入口与阈值，但极端“同事与本人音色接近且重叠”仍有残余风险；合成纯同事控制集为 0 误接受，但不等同于真实环境的安全保证。
- 合成语料以本人注册音频为基准（存在同源乐观偏差），且同事连续覆盖比真实偶发插话更苛刻；请用 `scripts/record_bench.sh` 录 8 段办公真声并在 `bench/my_voice` 跑一次真实对比。
- 日志 reason 速查：`ok / ok_windowed / trim_target / voxlock_ok / voxlock_trim / voxlock_failed / context_inherit / voice_mismatch / too_short`。


## 十二、2026-12-20 小参数量专用 ASR 模型对比（Qwen3-ASR-0.6B / Fun-ASR-Nano）

为评估是否有比 SenseVoiceSmall 更适合本地 CPU 的小参数 ASR，新增了可选引擎（代码在 `src/speech.rs`，模型下载：`scripts/download_models.sh --extra-asr`）：

- **Qwen3-ASR-0.6B**（阿里，Apache-2.0，30 语言 + 22 中文方言，int8 ONNX，模型约 1GB）
- **Fun-ASR-Nano-2512**（FunAudioLLM，800M，Apache-2.0，中英日 + 7 方言 + 26 口音，int8 ONNX，模型约 1GB）
- 现有：SenseVoiceSmall（234M）、Whisper large-v3-turbo（809M，已实测较差）

切换方式：配置 `engine = "qwen3_asr"` 或 `"funasr_nano"`；或用 `voice-input test-file xxx.wav --engine qwen3_asr` 临时对比。

### 实测结果（本机 i7-13700 纯 CPU；详见 `bench/compare_new_engines_core.tsv`、`compare_new_engines_extra.tsv`、`heart_sutra_*.txt`、`compare_sensevoice_llm_core.tsv`）

**1) 25.5s 真人《心经》录音（门控开启）**

| 引擎 | 原始 CER | ASR 耗时 | 备注 |
|---|---|---|---|
| SenseVoiceSmall | 0.132 | 0.46s | 加 Qwen3-4B LLM 纠错后 CER **0.0094**（+8.5s） |
| Fun-ASR-Nano | 0.0849 | 4.37s | 比 SenseVoice 强，但有重复字与标点问题 |
| **Qwen3-ASR-0.6B** | **0.0094** | **4.58s** | **无需 LLM 即达到纠错后水平**；比 SenseVoice+LLM 快约 4s 且省 4.7GB LLM 内存 |

**2) 13 段核心真实语料（短句为主，无门控原始 CER）**

| 文件 | SenseVoice | Fun-ASR-Nano | Qwen3-ASR-0.6B |
|---|---|---|---|
| 0.wav / 1.wav（英文长句） | 0.000 / 0.000 | 0.000 / 0.040 | 0.000 / 0.005 |
| 8k.wav（8k 电话音质） | 0.062 | 0.000 | 0.000 |
| en.wav | 0.000 | 0.045 | 0.152 |
| ja.wav / ko.wav | 0.000 / 0.000 | 0.147 / 1.588（韩语幻觉） | 0.029 / 0.000 |
| yue.wav | 0.000 | 0.000 | 0.267（繁体差异） |
| zh.wav | 0.000 | 0.154 | 0.615（“開放時間”+繁体+中文数字） |
| zh-voice-sample-f / -m | 0.000 / 0.071 | 0.286 / 0.143 | 0.214 / 0.179（数字格式/繁体） |
| 1.79s 旧本人样本 | 0.000 | 0.333 | 0.333（“一加一”数字写法差异，语义正确） |

**3) 额外长/噪声/粤语/代码混合样本**

| 文件 | SenseVoice | Fun-ASR-Nano | Qwen3-ASR-0.6B |
|---|---|---|---|
| cantonese.wav (16s) | 0.064 | 0.723 | 0.074 |
| codeswitch.wav (6s) | 0.320 | 1.000 | 0.320 |
| fast1.wav (11s) | 0.138 | 0.446 | 0.123 |
| qiqiu1.wav (51s 歌词) | 0.761 | 0.194 | **0.156** |

**延迟与内存（峰值 RSS）**：SenseVoice ~351MB；Qwen3-ASR-0.6B ~1.47GB（4–7s 短句 ASR 0.6–1.1s，25s 音频 4.6s）；Fun-ASR-Nano ~1.78GB（短句 0.5–2.7s、25s 4.4s，模型加载较慢）；当前 Qwen3-4B LLM llama-server 约 4.7GB。

### 结论

- **Qwen3-ASR-0.6B 是本次最大发现**：长句/上下文/抗噪/歌词类明显最强，25.5s《心经》原始输出 CER 0.9%（与 SenseVoice+LLM 持平），但 ASR 只要 4.6s（比 SenseVoice+LLM 8.9s 更快），且不依赖 4B LLM 的 4.7GB 内存；短中文偶发繁体/数字格式/个别词错误，可加轻量简繁转换/规则或仅在短句时配合 LLM。
- **Fun-ASR-Nano 不推荐作为默认**：中文短句和粤语/代码混合弱于 SenseVoice，慢且加载重；仅长歌词类有亮点。
- **SenseVoiceSmall 仍是低延迟默认引擎**（短句 0.05–0.15s、中文简体标点稳定），Qwen3-ASR 作为可选高精度引擎（尤其适合长句办公听写）。
- 同时修复了 LLM 纠错的两个保护问题：纯英文/无 CJK 文本直接跳过 LLM（避免模型输出中文解释）；输出含“原句/原样输出/无法”等解释性标记或新 prompt 违规时自动回退原文。


## 十三、蓝牙语音遥控器（Google TV / Chromecast）ATVV 麦克风接入（2026-12-20）

许多 9.9 元级“Google TV / Chromecast 语音蓝牙遥控器（G9 / N9N / GA01919/20/23 兼容款）”在 Linux 下只表现为 BLE HID 按键设备：`evtest` 能看到方向键/Home/Back/音量等，但**语音键没有任何 HID 事件、也没有标准蓝牙 HFP 麦克风输入源**。逆向/公开资料表明它的语音走 **BLE ATVV（Audio Transfer over BLE）** 私有 GATT 服务，需要主机主动订阅特征并下发开麦命令才能拿到 ADPCM 音频流。

### 13.1 协议要点（本项目已实现）

- 设备：`Chromecast Remote`（BLE HID + ATVV）
- ATVV 服务 UUID：`ab5e0001-5a21-4f05-bc7d-af01f617b664`
  - `ab5e0002-...` transmit（write）：主机发送控制命令
  - `ab5e0003-...` audio（notify）：音频通知（ADPCM 字节流）
  - `ab5e0004-...` control（notify）：控制/能力通知
- 握手：
  1. `StartNotify` 订阅 audio + control；
  2. 向 transmit 写 `0a 01 00 00 03 03` 查询能力；
  3. 收到 `0b ...` 能力包（实测：`0b 01 00 02 03 00 f7 01 00` → version 0x0100，codec 0x02 = 16kHz IMA ADPCM，frameSize=247）；
  4. 按住遥控器语音键，收到 `STREAM_START (04 ...)` / `MIC_OPEN_REQUEST (08)` → 向 transmit 写 `0c 00` 开麦；
  5. audio notify 到达：按 247 字节分帧 → 高半字节优先 IMA ADPCM 解码（2 samples/byte）→ 16kHz PCM；
  6. `SYNC (0a ...)` 携带 predictor/stepIndex 时重置解码器；松开语音键收到 `STREAM_STOP (00 ...)` → 写 `0d <session>` 关麦。

### 13.2 部署与启用

1. 安装依赖（Ubuntu）：
   ```bash
   sudo apt install -y python3-dbus python3-gi
   ```
2. 将 `scripts/atvv_bridge.py` 安装到 `~/.local/bin/voice-input-atvv-bridge.py`（`scripts/install.sh` 会自动做）。
3. 先用 `bluetoothctl` 配对并信任遥控器（按住遥控器 Back+Home 至 LED 闪烁，Ubuntu 上 `scan on` 找到 `Chromecast Remote` 后 `pair/trust/connect`）。
4. 在 `~/.config/voice-input/config.toml` 中启用（MAC 换成你的遥控器）：
   ```toml
   remote_atvv = true
   remote_atvv_mac = "4A:70:6D:2C:D1:1E"
   ```
   重启 daemon 后日志应出现：
   ```
   ATVV 遥控器麦克风桥接已启动: mac=...
   ATVV listening ... (ATVV 16k ADPCM)
   ATVV CAPS version=0x0100 frame=247 codec=2 sr=16000
   ```
5. **用遥控器麦克风注册声纹**：先手动运行桥接并按住语音键连续朗读 12–25 秒，保存成 WAV 后注册（不同麦克风音色差异大，必须重新注册）：
   ```bash
   # 先停掉 daemon 避免桥接抢占；或临时把 config 的 remote_atvv 设为 false
   python3 ~/.local/bin/voice-input-atvv-bridge.py --mac <MAC> --out-dir /dev/shm/voice-input-atvv &
   # 按住遥控器语音键朗读 ~15-25 秒后松开，脚本会保存 /dev/shm/voice-input-atvv/atvv-*.wav
   # 如需保留内置麦声纹用于旧快捷键模式，先备份：
   cp ~/.local/share/voice-input/voiceprint.json ~/.local/share/voice-input/voiceprint.builtin.json
   cp ~/.local/share/voice-input/enroll.wav ~/.local/share/voice-input/enroll.builtin.wav
   voice-input enroll --from-file /dev/shm/voice-input-atvv/atvv-*.wav --threshold 0.55
   ```
6. 之后**按住遥控器语音键说话，松开自动识别上屏**（ATVV 是硬件 push-to-talk）；按下时弹出通知 `🎙 录音中（遥控器）… 松开语音键结束`。

### 13.3 双触发模式兼容（键盘快捷键 / 遥控器语音键）

| 触发方式 | 麦克风 | 声纹 |
|---|---|---|
| 遥控器语音键（按住说、松开结束） | 遥控器内置麦（ATVV 16k ADPCM） | `voiceprint.json` / `enroll.wav` |
| 键盘 `Ctrl+Shift+M`（按一次开始/再按结束） | 系统默认麦克风（`parecord` 默认源，通常是内置麦） | 若存在 `voiceprint.builtin.json` / `enroll.builtin.wav` 则使用它们，否则主声纹 |

- 日志会打印 `声纹配置: ... (内置麦/默认麦克风)` 或 `(遥控器 ATVV 麦克风)`。
- 旧快捷键通知改为 `🎙 录音中（内置麦）… 说完再按一次结束`，遥控器通知为 `🎙 录音中（遥控器）… 松开语音键结束`。
- 默认 `remote_key_codes = []` 关闭遥控器其他 HID 键触发（避免误触内置麦录音）；如需把遥控器其他键当快捷键，可设 `remote_evdev = "auto"`、`remote_key_codes = [588, 589]` 并安装 `deploy/99-voice-input-remote.rules`。
- 实测：25.13s 遥控器朗读捕获成功，SenseVoice 正确转写，遥控器声纹 8 样本/23.09s、一致性 0.901，门控分数 0.785–0.991；按住语音键的多段实测均通过门控并上屏。

### 13.4 限制

- 仅支持已连接且支持 ATVV 服务的 Google TV/Chromecast 类遥控器；不同固件可能需要调整 codec/帧参数（`scripts/atvv_bridge.py` 中已按能力包自适应 frameSize/codec）。
- BLE 音频流仅在按住语音键期间存在；松开后没有额外尾部音频。
- 桥接需要系统 `python3-dbus`、`python3-gi` 与 BlueZ；若目标机器没有这些 Python 绑定，需安装或后续把桥接用 Rust/zbus 重写。
- 若同时运行两个 ATVV 客户端会抢订阅/命令；daemon 通过父进程死亡信号自动清理自己的桥接进程。
