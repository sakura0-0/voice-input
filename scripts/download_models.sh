#!/usr/bin/env bash
# Download runtime models/binaries for voice-input (Linux x86_64, CPU only).
# Models are NOT stored in Git; checksums are in models.sha256.
# Usage: scripts/download_models.sh [--extra-asr]
#   --extra-asr   also download optional Qwen3-ASR-0.6B and Fun-ASR-Nano ONNX models
set -euo pipefail

EXTRA_ASR=0
if [ "${1:-}" = "--extra-asr" ] || [ "${INSTALL_EXTRA_ASR:-0}" = "1" ]; then
    EXTRA_ASR=1
fi

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
HOME_DIR="${HOME:-$(getent passwd "$(id -un)" | cut -d: -f6)}"
DATA="${VOICE_INPUT_DATA:-$HOME_DIR/.local/share/voice-input}"
MODELS="$DATA/models"
BIN_DIR="$HOME_DIR/.local/bin"
TMP="$(mktemp -d "${TMPDIR:-/tmp}/voice-input-models.XXXXXX")"
trap 'rm -rf "$TMP"' EXIT

mkdir -p "$MODELS/sense-voice" "$MODELS/voxlock" "$MODELS/whisper-large-v3-turbo" "$MODELS/llm" \
         "$DATA/test_wavs/whisper" "$BIN_DIR" "$DATA/llm"

BASE_GH="https://github.com/k2-fsa/sherpa-onnx/releases/download"
LLAMA_BUILD="b13506"
LLAMA_URL="https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_BUILD}/llama-${LLAMA_BUILD}-bin-ubuntu-x64.tar.gz"
HF="${HF_ENDPOINT:-https://hf-mirror.com}"
QWEN_FILE="Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
QWEN_URL="${HF}/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/main/${QWEN_FILE}"
QWEN_SIZE=2497281120

fetch() { # url out
    local url="$1" out="$2"
    if [ -s "$out" ]; then
        echo "[skip] $(basename "$out")"
        return 0
    fi
    mkdir -p "$(dirname "$out")"
    echo "[download] $url"
    curl -fL --retry 3 --retry-delay 2 -C - -o "$out" "$url"
}

fetch_big() { # url out size
    local url="$1" out="$2" size="$3"
    if [ -f "$out" ] && [ "$(stat -c%s "$out" 2>/dev/null || echo 0)" = "$size" ]; then
        echo "[skip] $(basename "$out") (size ok)"
        return 0
    fi
    mkdir -p "$(dirname "$out")"
    echo "[download] $url"
    if command -v aria2c >/dev/null 2>&1; then
        aria2c -x 8 -s 8 -k 1M -c -d "$(dirname "$out")" -o "$(basename "$out")" "$url"
    else
        curl -fL --retry 3 --retry-delay 2 -C - -o "$out" "$url"
    fi
}

# --- SenseVoiceSmall ONNX int8 + tokens + test wavs ---
if [ ! -f "$MODELS/sense-voice/model.int8.onnx" ] || [ ! -f "$MODELS/sense-voice/tokens.txt" ]; then
    fetch "$BASE_GH/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17.tar.bz2" "$TMP/sensevoice.tar.bz2"
    tar xjf "$TMP/sensevoice.tar.bz2" -C "$TMP"
    SV="$TMP/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17"
    cp "$SV/model.int8.onnx" "$SV/tokens.txt" "$MODELS/sense-voice/"
    cp "$SV"/test_wavs/*.wav "$DATA/test_wavs/" 2>/dev/null || true
fi

# --- Silero VAD + CAM++ speaker embedding ---
fetch "$BASE_GH/asr-models/silero_vad.onnx" "$MODELS/silero_vad.onnx"
fetch "$BASE_GH/speaker-recongition-models/3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx" "$MODELS/campplus.onnx"

# --- VoxLock target-speaker isolation (optional enhance=auto/voxlock) ---
if [ ! -f "$MODELS/voxlock/enroll.onnx" ] || [ ! -f "$MODELS/voxlock/chunk_int8.onnx" ]; then
    fetch "$BASE_GH/speech-enhancement-models/sherpa-onnx-voxlock-int8.tar.bz2" "$TMP/voxlock.tar.bz2"
    tar xjf "$TMP/voxlock.tar.bz2" -C "$TMP"
    VX="$TMP/sherpa-onnx-voxlock-int8"
    cp "$VX/enroll.onnx" "$VX/chunk_int8.onnx" "$MODELS/voxlock/"
    cp "$VX"/test_wavs/*.wav "$DATA/test_wavs/" 2>/dev/null || true
fi

# --- Whisper large-v3-turbo int8 (optional engine) ---
if [ ! -f "$MODELS/whisper-large-v3-turbo/turbo-encoder.int8.onnx" ] || [ ! -f "$MODELS/whisper-large-v3-turbo/turbo-decoder.int8.onnx" ]; then
    fetch "$BASE_GH/asr-models/sherpa-onnx-whisper-turbo.tar.bz2" "$TMP/whisper.tar.bz2"
    tar xjf "$TMP/whisper.tar.bz2" -C "$TMP"
    WH="$TMP/sherpa-onnx-whisper-turbo"
    cp "$WH/turbo-encoder.int8.onnx" "$WH/turbo-decoder.int8.onnx" "$WH/turbo-tokens.txt" "$MODELS/whisper-large-v3-turbo/"
    cp "$WH"/test_wavs/* "$DATA/test_wavs/whisper/" 2>/dev/null || true
fi

# --- llama.cpp prebuilt Linux x64 CPU binaries ---
LLAMA_DIR="$DATA/llm/llama-${LLAMA_BUILD}"
if [ ! -x "$LLAMA_DIR/llama-server" ]; then
    fetch "$LLAMA_URL" "$TMP/llama.tar.gz"
    tar xzf "$TMP/llama.tar.gz" -C "$DATA/llm"
fi
ln -sfn "$LLAMA_DIR/llama-server" "$BIN_DIR/llama-server"
ln -sfn "$LLAMA_DIR/llama-cli" "$BIN_DIR/llama-cli"

# --- Qwen3-4B-Instruct-2507 Q4_K_M GGUF ---
fetch_big "$QWEN_URL" "$MODELS/llm/$QWEN_FILE" "$QWEN_SIZE"

# --- Optional extra ASR engines: Qwen3-ASR-0.6B, Fun-ASR-Nano ---
if [ "$EXTRA_ASR" = "1" ]; then
    mkdir -p "$MODELS/qwen3-asr-0.6b" "$MODELS/funasr-nano"
    if [ ! -f "$MODELS/qwen3-asr-0.6b/encoder.int8.onnx" ] || [ ! -f "$MODELS/qwen3-asr-0.6b/decoder.int8.onnx" ]; then
        fetch "$BASE_GH/asr-models/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2" "$TMP/qwen3-asr.tar.bz2"
        tar xjf "$TMP/qwen3-asr.tar.bz2" -C "$TMP"
        cp -r "$TMP/sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25/." "$MODELS/qwen3-asr-0.6b/"
    fi
    if [ ! -f "$MODELS/funasr-nano/encoder_adaptor.int8.onnx" ] || [ ! -f "$MODELS/funasr-nano/llm.int8.onnx" ]; then
        fetch "$BASE_GH/asr-models/sherpa-onnx-funasr-nano-int8-2025-12-30.tar.bz2" "$TMP/funasr-nano.tar.bz2"
        tar xjf "$TMP/funasr-nano.tar.bz2" -C "$TMP"
        cp -r "$TMP/sherpa-onnx-funasr-nano-int8-2025-12-30/." "$MODELS/funasr-nano/"
    fi
fi

# --- Verify checksums ---
echo "[verify] sha256sum -c models.sha256"
(cd "$MODELS" && sha256sum -c "$ROOT/models.sha256")
if [ "$EXTRA_ASR" = "1" ]; then
    echo "[verify] sha256sum -c models-extra.sha256"
    (cd "$MODELS" && sha256sum -c "$ROOT/models-extra.sha256")
fi

echo
echo "Done. Models in: $MODELS"
echo "Next: build/install binary (cargo build --release), copy config.example.toml to ~/.config/voice-input/config.toml,"
echo "then run: voice-input enroll --seconds 15"
