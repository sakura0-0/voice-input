#!/bin/bash
# 录制一批真实语音用于 SenseVoice / Whisper 对比。
# 用法: record_bench.sh [输出目录] [段数=8] [每段秒数=6]
set -euo pipefail
OUT="${1:-$HOME/voice-input/bench/my_voice}"
N="${2:-8}"
SECS="${3:-6}"
mkdir -p "$OUT"
echo "将录制 $N 段，每段 ${SECS} 秒，保存到 $OUT"
echo "建议每段说不同内容：日常办公句子、人名/项目名、中英混说、数字、长句等。"
for i in $(seq 1 "$N"); do
    read -r -p "第 $i 段：准备好后按回车开始..." _
    VOICE_INPUT_BIN="${VOICE_INPUT_BIN:-$HOME/.local/bin/voice-input}"
    "$VOICE_INPUT_BIN" record --seconds "$SECS" --out "$OUT/my_${i}.wav"
done
echo
echo "录制完成。请把每段原文写入 $OUT/refs.tsv（格式：文件名<TAB>原文，一行一条，例如："
echo "my_1.wav	明天上午十点和张三开评审会，顺便确认一下 Q3 的预算。"
echo "）然后运行："
echo
echo "voice-input compare $OUT/*.wav --no-gate --engines sensevoice,whisper --refs $OUT/refs.tsv"
