# 语音对比测试集（bench）

## 语料（13 段真实人声，位于 `audio/`）

| 文件 | 来源 | 时长 | 备注 |
|---|---|---|---|
| `0.wav` `1.wav` `8k.wav` | sherpa-onnx-whisper-turbo 自带真实人声测试集 | 6.6s / 16.7s / 4.8s | 有官方参考文本（`whisper/test_wavs/trans.txt`），8k.wav 为 8kHz 电话音质 |
| `zh.wav` `en.wav` `ja.wav` `ko.wav` `yue.wav` | sherpa-onnx SenseVoice 模型测试集 | 4.6–7.2s | 中文/英文/日文/韩文/粤语真实人声 |
| `zh-voice-sample-f.wav` `zh-voice-sample-m.wav` | VoxLock 自带测试集 | 4.0–4.3s | 中文男女声 |
| `zh-combined.wav` `en-combined.wav` | VoxLock 自带多人混合音频 | 32.5s / 14s | 无单参考，用于流畅度/长音频延迟观察 |
| `user_self_sample.wav` | 早期真人测试录音 | 1.79s | 参考文本：1加1等于几？ |

参考文本在 `refs.tsv`（部分参考为人工整理/AI 辅助校对，用于相对比较；`0/1/8k.wav` 为官方原文）。

另外用用户真实注册音频 `~/.local/share/voice-input/enroll.wav`（25.5s，朗读《心经》）做了单独对比（`results_user_enroll_sensevoice.txt` / `results_user_enroll_whisper.txt`），参考文本为标准《心经》开头。

## 为什么没有用“Claude 录制的语音”

仓库不提交任何 WAV/MP3 音频。可先运行 `scripts/download_models.sh` 下载模型自带公开测试音频并复制到 `bench/audio/`；如需办公场景真声，请运行：

```bash
bash ~/voice-input/scripts/record_bench.sh
# 按提示录 N 段，然后在 bench/my_voice/refs.tsv 填每段原文，再执行：
voice-input compare ~/voice-input/bench/my_voice/*.wav --no-gate --engines sensevoice,whisper --refs ~/voice-input/bench/my_voice/refs.tsv
```

## 复现命令

```bash
cd ~/voice-input
FILES=$(ls bench/audio/*.wav | tr '\n' ' ')
./target/release/voice-input compare $FILES --engines sensevoice,whisper --no-gate --refs bench/refs.tsv
```

## 结果摘要（`results_final.tsv`，Step 1 流程优化后）

- SenseVoice（默认引擎）：
  - 短句 CER：zh.wav / en.wav / ja / ko / yue / zh-voice-sample-f / user_self_sample / 0.wav / 1.wav 均为 **0.000**；8k.wav 0.062；zh-voice-sample-m 0.071。
  - 延迟：加载 0.8–1.0s；处理耗时（VAD+门控+ASR）1–7s 音频约 **60–380ms**，25.5s 真人《心经》ASR 496ms。
  - 心经真实录音 CER **22.6%**（错误主要是“观自在→观子在/王子在”、“舍利子→舍利死”、“无意识界→无意是界”等同音/语境问题）。
- Whisper large-v3-turbo int8（可选引擎）：
  - 短句：英文长句 0/1.wav CER 0.000/0.005、8k.wav **0.000** 优于 SenseVoice；但中文/短句明显变差：日文 0.029，yue 0.467，zh-voice-sample-f 0.143，zh-voice-sample-m 0.393，zh.wav 0.077，user_self_sample 误判韩文 CER 1.167；常输出繁体、缺标点，安静/短音频易截断或幻觉。
  - 延迟：加载 1.6s + warmup 0.7s；4–16s 音频 ASR **1.2–3.8s**，32.5s 音频 7.0s；25.5s 真人《心经》ASR **6796ms**（SenseVoice 496ms，约慢 13.7 倍），CER **41.5%**。
- 结论：本机纯 CPU 办公中文听写场景，**SenseVoice 仍作为默认引擎**；Whisper 通过 `engine = "whisper"` 可切换，但不建议作为默认。

## Step 1 流程修正前后对比（SenseVoice）

| 测试文件 | 修正前 CER | 修正后 CER |
|---|---|---|
| zh.wav | 0.077（“派饭时间…”，开头被 VAD 截掉） | **0.000**（“开饭时间早上9点至下午5点。”） |
| zh-voice-sample-f.wav | 0.286（丢了“来，我们带…”） | **0.000** |
| user_self_sample.wav | 0.500（“一加一等于一几？”） | **0.000**（“1加1等于几？”） |
| ja.wav | 0.088 | **0.000** |
| 1.wav | 0.020 | **0.000** |

修正内容：
1. 自动停止静音阈值 `auto_stop_ms` 1200 → **2500ms**（不轻易切断句子；可在配置改 0 关闭）。
2. VAD 分段不再逐段独立送 ASR：通过声纹的段用 0.25s 静音合并为 ≤25s 的整块，一次解码，保留句内上下文。
3. VAD 边界补齐：Silero 会漏掉弱起音/句尾（实测 `zh-voice-sample-f` 晚了 0.5s 才开始），现在按邻近间隙安全回补前后音频（音频首尾最多 0.8s / 0.5s，段间按间隙对半拆分避免重复）。
4. 拼接文本不再强制补“，”，只保留模型标点。
5. 门控最小值降到 0.25s；<1.0s 的短段若分数 ≥ 阈值-0.12 且紧邻已通过的本人段（间隔≤1s），走“上下文继承”放行，避免句子中间被挖空。


## 本地 LLM 纠错对比（Qwen3-4B-Instruct-2507 Q4_K_M + llama.cpp b13506）

输入：真人注册录音 `enroll.wav`（不进仓库）（25.5s《心经》，SenseVoice 原始输出见 `heart_sutra_raw.txt`，参考见 `heart_sutra_ref.txt`，LLM 输出见 `heart_sutra_llm_out.txt`）。

| 指标 | 原始 SenseVoice | LLM 纠错后 |
|---|---|---|
| 相对标准《心经》106 字 CER | **0.226**（24 处编辑） | **0.0094–0.0189**（1–2 处编辑） |
| 例子 | 观子在菩萨行生般若波罗密多时…舍利死…无眼界乃至无意是界 | 观自在菩萨行深般若波罗蜜多时…舍利子…无眼界乃至无意界 |
| 延迟 | ASR 0.58s | 短句冷启动 ~1.6s / 连续第二句 ~0.84s；112 字长段 7.9–10.0s（CPU 13–15 tok/s） |
| 完整链路 | — | `test-file --llm`：VAD 89ms + 门控 871ms + ASR 578ms + LLM 8774ms = 11.3s |

手动复现：`voice-input correct "$(cat bench/heart_sutra_raw.txt)"` 或 `voice-input test-file ~/.local/share/voice-input/enroll.wav --llm`。


## 自适应门控 + VoxLock 按需提取验证（2026-12-19）

脚本 `make_mixed.py` 用 `enroll.wav`（本人真实 25.5s）与 `zh-voice-sample-f/m.wav` 按 RMS 比例 0.4×/0.8×/1.2× 叠加，生成 `mixed/` 下 20+ 段（含纯同事、纯本人、10s/25.5s/2s/1.5s 对照）。历史与最终结果文件：
- `mixed_legacy_off.tsv`（旧规则）
- `mixed_adaptive_off.tsv`（早期滑窗+裁剪，不提取）
- `mixed_adaptive_auto_v3.tsv`（初版 auto，调整前）
- `mixed_vox_always.tsv`（全量 VoxLock 对照）
- `mixed_adaptive_auto_final.tsv`（**当前默认代码最终结果**）

最终要点（`gate_mode=adaptive, enhance=auto`）：
- 纯同事控制段（f/m 男女声 10s/25.5s/1.5s）：**全部拒绝，0 误接受**，不触发 VoxLock（~0.02–0.9s）。
- 干净本人控制段（2s/10s/25.5s/1.5s）：全部接受；`ok`/`ok_windowed`，门控 10–829ms，延迟与旧版基本一致。
- 混合 0.4× 男女声 10s：两段都通过 VoxLock 接受（`voxlock_ok`）：门控 ≈0.6s + 增强 ≈2.0–2.3s + ASR ≈0.2s；legacy 此前全部拒绝。
- 混合 0.4× 女声 25.5s：超过 15s VoxLock 上限且 ambig=0.33（歧义重叠保护）→ 拒绝（fail-closed）。
- 混合 0.8×/1.2×：入口证据不满足（要求 `maxw≥θ−0.08` 且 `whole≥θ−0.20`）→ 快速拒绝，不触发 VoxLock。
- 短段混合 1.5s：拒绝；f 短段尝试 VoxLock 后证据不足拒绝；纯同事短段快速拒绝。
- 注意：合成语料以本人注册音频为基准（存在同源乐观偏差），同事连续覆盖比真实办公室偶发插话更苛刻；真实场景请用 `record_bench.sh` 录办公真声复测。


## 小参数量 ASR 对比（2026-12-20）

- 模型：Qwen3-ASR-0.6B int8（`sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25`，约 1GB）、Fun-ASR-Nano int8（`sherpa-onnx-funasr-nano-int8-2025-12-30`，约 1GB）。模型不随仓库分发，用 `scripts/download_models.sh --extra-asr` 下载并校验 `models-extra.sha256`。
- 结果文件：
  - `compare_new_engines_core.tsv`：SenseVoice / Fun-ASR-Nano / Qwen3-ASR 在 13 段核心语料
  - `compare_new_engines_extra.tsv`：4 段长/粤语/代码混合/歌词
  - `compare_sensevoice_llm_core.tsv`：SenseVoice + Qwen3-4B LLM 对比
  - `heart_sutra_{sensevoice,funasr_nano,qwen3_asr}.txt`：25.5s 真人《心经》结果
  - `extra_refs.tsv` + `extra/qwen_transcript.txt`：额外测试参考文本
- 结论摘要：Qwen3-ASR-0.6B 在《心经》原始 CER **0.0094**（SenseVoice raw 0.132，SenseVoice+LLM 0.0094），ASR 4.58s；对长歌词/噪声明显更好，短中文有繁体/数字格式/偶发词错误；Fun-ASR-Nano 在短中文/粤语/代码混合较弱且加载慢；SenseVoice 仍是短句最快最稳。
