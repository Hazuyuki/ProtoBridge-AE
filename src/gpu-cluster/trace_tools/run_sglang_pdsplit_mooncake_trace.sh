#!/usr/bin/env bash
# Launch SGLang PD-disaggregation under the LD_PRELOAD CUDA driver mock, using
# the mooncake transfer backend with the fake mooncake.engine.TransferEngine
# interceptor. Produces an untimed multi-GPU trace spanning both the prefill
# (P) and decode (D) pools, with KV cache transfer captured as traced SEND ops.
#
# Usage:
#   run_sglang_pdsplit_mooncake_trace.sh --tp-p 2 --tp-d 2 \
#       --model-path /share_data/public_models/Llama-3.1-8B-Instruct \
#       --prompt "Hello" --max-new-tokens 8 \
#       -o configs/traces/llama31-8b_pdsplit_mooncake_tp2p2d_untimed.json
#
# Output: untimed multi-pool trace. KV transfer appears as SEND ops with byte
# counts from transfer_sync_write / batch_transfer_sync_write.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EMU_BUILD="$REPO/src/gpu-cluster/cuda_emulator/build"
EMU_PY="$REPO/src/gpu-cluster/cuda_emulator/python"
TRACE_TOOLS="$REPO/src/gpu-cluster/trace_tools"

# Defaults
TP_P=1
TP_D=1
MODEL_PATH="/share_data/public_models/Llama-3.1-8B-Instruct"
MODEL_NAME="llama31-8b"
PROMPT="Hello"
MAX_NEW_TOKENS=8
PORT_P=30000
PORT_D=30001
BOOTSTRAP_PORT=5555
OUTPUT=""
EXTRA_ARGS=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --tp-p) TP_P="$2"; shift 2 ;;
        --tp-d) TP_D="$2"; shift 2 ;;
        --model-path) MODEL_PATH="$2"; shift 2 ;;
        --model-name) MODEL_NAME="$2"; shift 2 ;;
        --prompt) PROMPT="$2"; shift 2 ;;
        --max-new-tokens) MAX_NEW_TOKENS="$2"; shift 2 ;;
        --port-p) PORT_P="$2"; shift 2 ;;
        --port-d) PORT_D="$2"; shift 2 ;;
        --bootstrap-port) BOOTSTRAP_PORT="$2"; shift 2 ;;
        -o|--output) OUTPUT="$2"; shift 2 ;;
        --extra) EXTRA_ARGS="$2"; shift 2 ;;
        -h|--help)
            grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "unknown arg: $1" >&2; exit 1 ;;
    esac
done

if [[ -z "$OUTPUT" ]]; then
    OUTPUT="$REPO/configs/traces/${MODEL_NAME}_pdsplit_mooncake_tp${TP_P}p${TP_D}d_untimed.json"
fi

TOTAL_GPUS=$((TP_P + TP_D))

echo "[pd-mooncake] repo=$REPO"
echo "[pd-mooncake] model=$MODEL_PATH tp_p=$TP_P tp_d=$TP_D total=$TOTAL_GPUS"
echo "[pd-mooncake] output=$OUTPUT"

# ---- 1. Environment (shared by P and D) ----
export CUDA_EMULATOR=1
export SGLANG_EMULATOR_GPU_TRACE=1
export CUDA_EMULATOR_DEVICE_COUNT="$TOTAL_GPUS"
export CUDA_VISIBLE_DEVICES=$(seq -s, 0 $((TOTAL_GPUS-1)))
export LD_PRELOAD="$EMU_BUILD/libcuda_emulator.so"
export LD_LIBRARY_PATH="$EMU_BUILD:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$EMU_PY:$TRACE_TOOLS:${PYTHONPATH:-}"
export SGLANG_NCCL_SO_PATH="$EMU_BUILD/libcuda_emulator.so"
export FLASHINFER_USE_CUDA_NORM=1
export FLASH_ATTENTION_FORCE_BUILD=FALSE
export NCCL_DEBUG=INFO
export NCCL_SOCKET_IFNAME="^docker0,lo"
export SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE="env://"
export MASTER_ADDR=127.0.0.1
export EMU_MOONCAKE_PATCH=1

echo "[pd-mooncake] LD_PRELOAD=$LD_PRELOAD"
echo "[pd-mooncake] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# ---- 2. Clear old traces ----
rm -f /tmp/emulator_trace_*.jsonl
echo "[pd-mooncake] cleared /tmp/emulator_trace_*.jsonl"

# ---- 3. Launch P (prefill) server ----
LOG_P=/tmp/sglang_pdsplit_mooncake_p_${MODEL_NAME}.log
echo "[pd-mooncake] launching P server (prefill, tp=$TP_P), log=$LOG_P"

EMU_POOL_OFFSET=0 EMU_POOL_SIZE="$TP_P" \
MASTER_PORT=$((PORT_P + 100)) \
python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --tp-size "$TP_P" \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --trust-remote-code \
    --disable-cuda-graph \
    --disable-piecewise-cuda-graph \
    --disable-radix-cache \
    --skip-server-warmup \
    --mem-fraction-static 0.8 \
    --host 127.0.0.1 --port "$PORT_P" \
    $EXTRA_ARGS \
    > "$LOG_P" 2>&1 &
P_PID=$!
echo "[pd-mooncake] P server pid=$P_PID"

# ---- 4. Launch D (decode) server ----
LOG_D=/tmp/sglang_pdsplit_mooncake_d_${MODEL_NAME}.log
echo "[pd-mooncake] launching D server (decode, tp=$TP_D), log=$LOG_D"

EMU_POOL_OFFSET="$TP_P" EMU_POOL_SIZE="$TP_D" \
MASTER_PORT=$((PORT_D + 100)) \
python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --tp-size "$TP_D" \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend mooncake \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --trust-remote-code \
    --disable-cuda-graph \
    --disable-piecewise-cuda-graph \
    --disable-radix-cache \
    --skip-server-warmup \
    --mem-fraction-static 0.8 \
    --host 127.0.0.1 --port "$PORT_D" \
    $EXTRA_ARGS \
    > "$LOG_D" 2>&1 &
D_PID=$!
echo "[pd-mooncake] D server pid=$D_PID"

cleanup() {
    for pid in "$D_PID" "$P_PID"; do
        if kill -0 "$pid" 2>/dev/null; then
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    sleep 3
    pkill -f "sglang.launch_server" 2>/dev/null || true
}
trap cleanup EXIT

# ---- 5. Wait for both servers ready ----
wait_health() {
    local port="$1" label="$2" log="$3" max="$4"
    for i in $(seq 1 "$max"); do
        if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            echo "[pd-mooncake] $label ready after ~$((i*5))s"
            return 0
        fi
        if ! pgrep -f "sglang.launch_server.*--port $port" >/dev/null 2>&1; then
            echo "[pd-mooncake] $label process died. Tail of $log:" >&2
            tail -40 "$log" >&2 || true
            return 1
        fi
        sleep 5
    done
    echo "[pd-mooncake] $label not ready in $((max*5))s. Tail of $log:" >&2
    tail -60 "$log" >&2 || true
    return 1
}

echo "[pd-mooncake] waiting for P and D servers..."
wait_health "$PORT_P" "P" "$LOG_P" 120 || exit 1
wait_health "$PORT_D" "D" "$LOG_D" 120 || exit 1

# ---- 6. Drive one request (dual-dispatch to P and D with shared room) ----
# SGLang PD-split requires a router (or client) to send the request to BOTH P
# and D with the same bootstrap_room. The sglang_router does this via
# generate_room_id(); we replicate it here using /generate (native API, which
# accepts bootstrap_room/host/port fields — /v1/chat/completions does not).
# P does prefill + KV transfer; D waits for KV then decodes and returns output.
echo "[pd-mooncake] dual-dispatching request: prompt=[$PROMPT] max_new_tokens=$MAX_NEW_TOKENS"
python3 - "$PORT_P" "$PORT_D" "$PROMPT" "$MAX_NEW_TOKENS" "$BOOTSTRAP_PORT" <<'PY'
import json, sys, time, random, urllib.request, threading

port_p, port_d, prompt, max_new, bs_port = sys.argv[1:6]
max_new = int(max_new)
bs_port = int(bs_port)

# Shared bootstrap_room — both P and D must use the same value so D's
# MooncakeKVReceiver can find P's MooncakeKVSender via the bootstrap server.
room = random.randint(10_000_000, 99_999_999)

def make_body():
    return json.dumps({
        "text": prompt,
        "sampling_params": {"max_new_tokens": max_new, "temperature": 0},
        "bootstrap_host": "127.0.0.1",
        "bootstrap_port": bs_port,
        "bootstrap_room": room,
    }).encode()

# Send to P first (fire-and-forget): triggers prefill + KV transfer.
# P's /generate returns after prefill completes (max_new_tokens=1 in PD mode).
def send_to_p():
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port_p}/generate",
            data=make_body(),
            headers={"Content-Type": "application/json"})
        urllib.request.urlopen(req, timeout=180).read()
        print(f"[pd-mooncake] P prefill completed (room={room})")
    except Exception as e:
        print(f"[pd-mooncake] P request failed: {e}", file=sys.stderr)

p_thread = threading.Thread(target=send_to_p)
p_thread.start()
# Give P a head start so its bootstrap registration is ready when D connects.
time.sleep(2)

# Send to D: D creates MooncakeKVReceiver with the same room, connects to P's
# sender via the bootstrap server, receives KV, then decodes.
try:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port_d}/generate",
        data=make_body(),
        headers={"Content-Type": "application/json"})
    resp = urllib.request.urlopen(req, timeout=180)
    out = json.loads(resp.read())
    text = out.get("text", out)
    print(f"[pd-mooncake] D decode response (room={room}):", str(text)[:200])
except Exception as e:
    print(f"[pd-mooncake] D request failed: {e}", file=sys.stderr)
    sys.exit(1)

p_thread.join(timeout=30)
PY

sleep 2

# ---- 7. Shutdown ----
cleanup
trap - EXIT
sleep 1

# ---- 8. Build pid→(pool,rank) map ----
POOL_MAP_FILE=/tmp/pdsplit_mooncake_pool_map.json
python3 - "$P_PID" "$D_PID" "$TP_P" "$TP_D" "$POOL_MAP_FILE" <<'PY'
import json, os, sys, subprocess
p_pid, d_pid, tp_p, tp_d, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]

def children(parent_pid):
    try:
        out = subprocess.check_output(["pgrep", "-P", parent_pid], text=True)
        return [l.strip() for l in out.splitlines() if l.strip()]
    except subprocess.CalledProcessError:
        return []

def scan_descendants(root_pid):
    seen = set()
    queue = [root_pid]
    while queue:
        cur = queue.pop()
        if cur in seen: continue
        seen.add(cur)
        queue.extend(children(cur))
    seen.discard(root_pid)
    return seen

def env_of(pid):
    try:
        with open(f"/proc/{pid}/environ", "rb") as f:
            raw = f.read().decode("utf-8", errors="replace")
        env = {}
        for kv in raw.split("\0"):
            if "=" in kv:
                k, v = kv.split("=", 1)
                env[k] = v
        return env
    except Exception:
        return {}

pool_map = {}
for root_pid, pool, tp_size in [(p_pid, "P", tp_p), (d_pid, "D", tp_d)]:
    descendants = scan_descendants(root_pid) | {root_pid}
    for pid in descendants:
        env = env_of(pid)
        rank = env.get("RANK") or env.get("SGLANG_TP_RANK") or "0"
        try: rank = int(rank)
        except: rank = 0
        if rank < tp_size:
            pool_map[str(pid)] = {"pool": pool, "rank": rank}

with open(out, "w") as f:
    json.dump(pool_map, f, indent=2)
print(f"[pd-mooncake] pool_map ({len(pool_map)} entries):", json.dumps(pool_map)[:300])
PY

# ---- 9. Merge per-rank traces with pool tagging ----
NFILES=$(ls /tmp/emulator_trace_*.jsonl 2>/dev/null | wc -l)
echo "[pd-mooncake] found $NFILES per-rank trace files"
if [[ "$NFILES" -eq 0 ]]; then
    echo "[pd-mooncake] ERROR: no trace files produced" >&2
    exit 1
fi

python3 "$TRACE_TOOLS/merge_emulator_traces.py" /tmp \
    --pool-map "$POOL_MAP_FILE" \
    --infer-rank \
    --model "${MODEL_NAME}_pdsplit_mooncake" \
    --tp-size "$TOTAL_GPUS" \
    --batch-size 1 \
    --seq-len 1 \
    --phase "pdsplit_mooncake" \
    -o "$OUTPUT"

# ---- 10. Untimed assertion ----
if grep -Eq '"timestamp|"time_ns|"elapsed|"duration_ns|"start_ns' "$OUTPUT"; then
    echo "[pd-mooncake] ERROR: time fields found in merged trace (must be untimed)" >&2
    exit 1
fi
echo "[pd-mooncake] OK: merged trace is untimed → $OUTPUT"

# Summary of SEND ops (KV transfers)
python3 - "$OUTPUT" <<'PY'
import json, sys
from collections import Counter
with open(sys.argv[1]) as f:
    d = json.load(f)
ops = d["operations"]
by_type = Counter(o["op_type"] for o in ops)
by_pool = Counter(o.get("pool","?") for o in ops)
sends = [o for o in ops if o["op_type"] == "SEND"]
print(f"[pd-mooncake] total ops: {len(ops)}")
print(f"[pd-mooncake] by type: {dict(by_type)}")
print(f"[pd-mooncake] by pool: {dict(by_pool)}")
print(f"[pd-mooncake] SEND ops (KV transfers): {len(sends)}")
for o in sends[:5]:
    print(f"  SEND pool={o.get('pool')} rank={o.get('rank')} size={o.get('data_size_bytes')}B")
if sends:
    total_kv = sum(o["data_size_bytes"] for o in sends)
    print(f"[pd-mooncake] total KV transfer: {total_kv} bytes ({total_kv/1024:.0f} KB)")
PY
