#!/bin/bash
# Run emulator metadata trace capture (synthetic mode)
# Usage: ./run_emulator_metadata_trace.sh --model-path /share_data/public_models/Qwen3-0.6B --tp 1
# Legacy: ./run_emulator_metadata_trace.sh --model qwen3-0.6b --tp 1

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRACE_DIR="/share_data/zhuyu/ns-3.47/src/gpu-cluster/configs/traces"

MODEL=""
MODEL_PATH=""
TP=1

while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift 2;;
        --model-path) MODEL_PATH="$2"; shift 2;;
        --tp) TP="$2"; shift 2;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

# Derive model name from path if not provided
if [ -z "$MODEL" ] && [ -n "$MODEL_PATH" ]; then
    MODEL=$(basename "$MODEL_PATH")
elif [ -z "$MODEL" ]; then
    MODEL="unknown"
fi

OUTPUT="$TRACE_DIR/${MODEL}_tp${TP}_bs1_decode_sglang_emulator_trace.json"

echo "[EMU] Generating synthetic trace: model=$MODEL, model-path=$MODEL_PATH, tp=$TP"
echo "[EMU] Output: $OUTPUT"

WORKER_ARGS="--model $MODEL --tp $TP --output $OUTPUT"
if [ -n "$MODEL_PATH" ]; then
    WORKER_ARGS="$WORKER_ARGS --model-path $MODEL_PATH"
fi

python3 "$SCRIPT_DIR/sglang_emulator_worker.py" $WORKER_ARGS

echo "[EMU] Done"
