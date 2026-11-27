#!/bin/bash
# Run nsys metadata trace capture on real GPU
# Usage: ./run_nsys_metadata_trace.sh --model qwen3-0.6b --tp 1

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
TRACE_DIR="/share_data/zhuyu/ns-3.47/src/gpu-cluster/configs/traces"

MODEL="qwen3-0.6b"
TP=1

while [[ $# -gt 0 ]]; do
    case $1 in
        --model) MODEL="$2"; shift 2;;
        --tp) TP="$2"; shift 2;;
        *) echo "Unknown option: $1"; exit 1;;
    esac
done

NSYS_OUTPUT="/tmp/nsys_${MODEL}_tp${TP}"
FINAL_OUTPUT="$TRACE_DIR/${MODEL}_tp${TP}_bs1_decode_nsys_trace.json"

echo "[NSYS] Running nsys trace capture: model=$MODEL, tp=$TP"

# Step 1: Profile under nsys
if [ "$TP" -eq 1 ]; then
    nsys profile -c cudaProfilerApi -t cuda,nccl --gpu-metrics-device=all \
        -o "$NSYS_OUTPUT" \
        python3 "$SCRIPT_DIR/collect_nsys_metadata.py" --do-run --model "$MODEL" --tp "$TP"
else
    nsys profile -c cudaProfilerApi -t cuda,nccl --gpu-metrics-device=all \
        -o "$NSYS_OUTPUT" \
        torchrun --nproc_per_node="$TP" \
        "$SCRIPT_DIR/collect_nsys_metadata.py" --do-run --model "$MODEL" --tp "$TP"
fi

# Step 2: Parse nsys output
echo "[NSYS] Parsing nsys output..."
python3 "$SCRIPT_DIR/collect_nsys_metadata.py" \
    --parse --nsys-file "$NSYS_OUTPUT.nsys-rep" \
    --model "$MODEL" --tp "$TP" --output "$FINAL_OUTPUT"

echo "[NSYS] Done. Output: $FINAL_OUTPUT"