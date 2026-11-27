#!/usr/bin/env bash
# Launch SGLang under the LD_PRELOAD CUDA driver mock, drive one request, and
# merge the per-rank untimed traces into a single ns-3-consumable JSON.
#
# Usage:
#   run_sglang_emulator_trace.sh --tp 8 --model Llama-3.1-8B-Instruct \
#       --prompt "Hello" --max-new-tokens 16 --phase decode \
#       -o configs/traces/llama31-8b_tp8_decode_emulator_untimed.json
#
# Produces an UNTIMED multi-GPU trace: op_type + data_size_bytes + rank only.
# The simulator predicts latency; the trace never carries wall-clock time.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EMU_BUILD="$REPO/src/gpu-cluster/cuda_emulator/build"
EMU_PY="$REPO/src/gpu-cluster/cuda_emulator/python"
TRACE_TOOLS="$REPO/src/gpu-cluster/trace_tools"

# Defaults
TP=8
MODEL_PATH="${MODEL_PATH:-$REPO/models/Llama-3.1-8B-Instruct}"
MODEL_NAME="llama31-8b"
PROMPT="Explain quantum entanglement in one sentence."
MAX_NEW_TOKENS=16
PHASE="decode"
BATCH_SIZE=1
SEQ_LEN=512
PORT=30000
OUTPUT=""
EXTRA_ARGS=""
# CUDA device count to expose (defaults to --tp). PP/DP raise this to tp*pp
# or tp*dp since their world size exceeds tp; EP keeps tp (ep_size <= tp_size).
DEVICES=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tp) TP="$2"; shift 2 ;;
        --model) MODEL_PATH="$2"; shift 2 ;;
        --model-name) MODEL_NAME="$2"; shift 2 ;;
        --prompt) PROMPT="$2"; shift 2 ;;
        --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
        --phase) PHASE="$2"; shift 2 ;;
        --batch-size) BATCH_SIZE="$2"; shift 2 ;;
        --seq-len) SEQ_LEN="$2"; shift 2 ;;
        --port) PORT="$2"; shift 2 ;;
        --devices) DEVICES="$2"; shift 2 ;;
        -o|--output) OUTPUT="$2"; shift 2 ;;
        --extra) EXTRA_ARGS="$2"; shift 2 ;;
        -h|--help)
            grep '^#' "$0" | sed 's/^# \{0,1\}//'
            exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "$OUTPUT" ]]; then
    OUTPUT="$REPO/configs/traces/${MODEL_NAME}_tp${TP}_${PHASE}_emulator_untimed.json"
fi

echo "[run] repo=$REPO"
echo "[run] model=$MODEL_PATH tp=$TP phase=$PHASE"
echo "[run] output=$OUTPUT"

# ---- 1. Environment ----
export CUDA_EMULATOR=1
export SGLANG_EMULATOR_GPU_TRACE=1
export CUDA_EMULATOR_DEVICE_COUNT="${DEVICES:-$TP}"
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((${CUDA_EMULATOR_DEVICE_COUNT}-1)))
export LD_PRELOAD="$EMU_BUILD/libcuda_emulator.so"
export LD_LIBRARY_PATH="$EMU_BUILD:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$EMU_PY:$TRACE_TOOLS:${PYTHONPATH:-}"
# Single-node torch.distributed: env:// init, loopback
export SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE="env://"
export MASTER_ADDR=127.0.0.1
export MASTER_PORT=$((PORT + 100))
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME="^docker0,lo"
export FLASH_ATTENTION_FORCE_BUILD=FALSE
export CUDA_EMULATOR_ACCESSIBLE_ALLOC=1
# SGLang's pynccl does ctypes.CDLL("libnccl.so.2") by basename. torch's
# libtorch_cuda.so has NEEDED libnccl.so.2 with RPATH to the real 429MB
# nvidia/nccl pip package, so the real NCCL loads first and ctypes reuses
# that handle — its ncclCommInitRank fails (no real driver). Pointing
# SGLANG_NCCL_SO_PATH at our emulator makes pynccl dlopen ours by full path.
export SGLANG_NCCL_SO_PATH="$EMU_BUILD/libcuda_emulator.so"
# flashinfer's CuTe-DSL (tvm_ffi) norm path calls cuda_dialect_init_library_once
# which hits a runtime stub returning cudaErrorInvalidValue. Force the CUDA JIT
# path (NVRTC compile + cuModuleLoadData) instead — both stubs succeed.
export FLASHINFER_USE_CUDA_NORM=1
# Keep SGLang from using cuda graphs (emulator can't capture real graphs)
# and from spinning up custom allreduce kernels.

echo "[run] LD_PRELOAD=$LD_PRELOAD"
echo "[run] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# ---- 2. Clear old traces ----
rm -f /tmp/emulator_trace_*.jsonl
echo "[run] cleared /tmp/emulator_trace_*.jsonl"

# ---- 3. Launch SGLang server in background ----
LOG=/tmp/sglang_emu_${MODEL_NAME}_tp${TP}.log
echo "[run] launching sglang, log=$LOG"

python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --tp "$TP" \
    --trust-remote-code \
    --disable-cuda-graph \
    --disable-piecewise-cuda-graph \
    --disable-radix-cache \
    --mem-fraction-static 0.8 \
    --load-format dummy \
    --host 127.0.0.1 --port "$PORT" \
    $EXTRA_ARGS \
    > "$LOG" 2>&1 &
SERVER_PID=$!
echo "[run] server pid=$SERVER_PID"

cleanup() {
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        echo "[run] shutting down server (kill -TERM pgid)"
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        sleep 3
        kill -KILL "$SERVER_PID" 2>/dev/null || true
        # Kill any orphaned worker processes that inherited our env
        pkill -f "sglang.launch_server" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# ---- 4. Wait for server ready (poll /health, up to 10 min) ----
echo "[run] waiting for /health (up to 600s)..."
READY=0
for i in $(seq 1 120); do
    if ! kill -0 "$SERVER_PID" 2>/dev/null; then
        # Warmup forward already executed and was traced before the scheduler
        # exception (e.g. MLA decode_wrapper under the emulator's no-op
        # init_forward_metadata) killed the worker. Fall through to merge the
        # warmup traces instead of aborting -- the prefill op sequence is
        # complete; only the decode phase (irrelevant for a prefill trace) is
        # missing.
        echo "[run] server process died early (warmup traces may exist). Tail of log:" >&2
        tail -20 "$LOG" >&2 || true
        break
    fi
    if curl -sf "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
        READY=1
        echo "[run] server ready after ~$((i*5))s"
        break
    fi
    sleep 5
done
if [[ "$READY" != "1" ]]; then
    # Server never became ready, but warmup forward may have been traced.
    # Fall through to merge (section 7) -- the request (section 5) is skipped
    # because READY != 1.
    echo "[run] server did not become ready in 600s (warmup traces may exist). Tail of log:" >&2
    tail -20 "$LOG" >&2 || true
fi

# ---- 5. Drive one request (only if server became ready) ----
if [[ "$READY" == "1" ]]; then
echo "[run] sending request: prompt=[$PROMPT] max_new_tokens=$MAX_NEW_TOKENS"
python3 - "$PORT" "$PROMPT" "$MAX_NEW_TOKENS" <<'PY'
import json, sys, urllib.request
port, prompt, max_new = sys.argv[1], sys.argv[2], int(sys.argv[3])
body = json.dumps({
    "model": "default",
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": max_new,
    "temperature": 0,
}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             data=body,
                             headers={"Content-Type": "application/json"})
try:
    resp = urllib.request.urlopen(req, timeout=120)
    out = json.loads(resp.read())
    print("[run] response:", out["choices"][0]["message"]["content"][:200])
except Exception as e:
    # Non-fatal: the prefill/decode forward has already executed and been
    # traced by the emulator before the chat-API/detokenizer layer rejects
    # the request (e.g. chat-template or sampler 400s on some MoE models).
    # Proceed to merge — if no trace files exist, merge will error out.
    print(f"[run] WARNING: request failed ({e}); proceeding to merge if traces exist", file=sys.stderr)
PY
fi

# Give workers a moment to flush trace files
sleep 2

# ---- 6. Shutdown ----
cleanup
trap - EXIT
sleep 1

# ---- 7. Merge per-rank traces ----
NFILES=$(ls /tmp/emulator_trace_*.jsonl 2>/dev/null | wc -l)
echo "[run] found $NFILES per-rank trace files"
if [[ "$NFILES" -eq 0 ]]; then
    echo "[run] ERROR: no trace files produced" >&2
    exit 1
fi

python3 "$TRACE_TOOLS/merge_emulator_traces.py" /tmp \
    --infer-rank \
    --model "$MODEL_NAME" \
    --tp-size "$TP" \
    --batch-size "$BATCH_SIZE" \
    --seq-len "$SEQ_LEN" \
    --phase "$PHASE" \
    -o "$OUTPUT"

# ---- 8. Untimed assertion ----
if grep -Eq '"timestamp|"time_ns|"elapsed|"duration_ns|"start_ns' "$OUTPUT"; then
    echo "[run] ERROR: time fields found in merged trace (must be untimed)" >&2
    grep -E '"timestamp|"time_ns|"elapsed|"duration_ns|"start_ns' "$OUTPUT" | head >&2
    exit 1
fi
echo "[run] OK: merged trace is untimed → $OUTPUT"
