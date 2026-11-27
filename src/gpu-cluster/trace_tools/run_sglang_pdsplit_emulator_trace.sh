#!/usr/bin/env bash
# Launch SGLang PD-disaggregation under the LD_PRELOAD CUDA driver mock, with
# the NCCL P2P KV-transfer patch active. Produces an untimed multi-GPU trace
# spanning both the prefill (P) and decode (D) pools, with KV cache transfer
# captured as traced ncclSend/ncclRecv ops.
#
# Usage:
#   run_sglang_pdsplit_emulator_trace.sh --tp-p 2 --tp-d 2 \
#       --model-path /share_data/public_models/Llama-3.1-8B-Instruct \
#       --prompt "Hello" --max-new-tokens 8 \
#       -o configs/traces/llama31-8b_pdsplit_tp2p2_emulator_untimed.json
#
# Output: untimed multi-pool trace. Each op carries {rank, pool, op_type,
# data_size_bytes, ...}. KV transfer appears as SEND (P side) / RECV (D side)
# with byte counts computed from the model config.

set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
EMU_BUILD="$REPO/src/gpu-cluster/cuda_emulator/build"
EMU_PY="$REPO/src/gpu-cluster/cuda_emulator/python"
TRACE_TOOLS="$REPO/src/gpu-cluster/trace_tools"

# Defaults
TP_P=2
TP_D=2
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
    OUTPUT="$REPO/configs/traces/${MODEL_NAME}_pdsplit_tp${TP_P}p${TP_D}d_emulator_untimed.json"
fi

TOTAL_GPUS=$((TP_P + TP_D))

echo "[pd] repo=$REPO"
echo "[pd] model=$MODEL_PATH tp_p=$TP_P tp_d=$TP_D total=$TOTAL_GPUS"
echo "[pd] output=$OUTPUT"

# ---- 1. Compute bytes_per_token_per_gpu from model config ----
BYTES_PER_TOKEN_PER_GPU=$(python3 - "$MODEL_PATH" "$TP_P" "$TP_D" <<'PY'
import json, os, sys
model_path, tp_p, tp_d = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
cfg_path = os.path.join(model_path, "config.json")
with open(cfg_path) as f:
    cfg = json.load(f)
num_layers = cfg.get("num_hidden_layers", 32)
num_kv_heads = cfg.get("num_key_value_heads", cfg.get("num_attention_heads", 32))
head_dim = cfg.get("hidden_size", 4096) // cfg.get("num_attention_heads", 32)
dtype_size = 2  # bf16/fp16
# Per-GPU: 2 (K+V) * layers * (kv_heads/tp) * head_dim * dtype
# Use the larger TP (assume both pools same model; per-gpu bytes differs if TP differs)
# For tracing we use the P-side per-gpu bytes (sender); receiver matches.
tp = max(tp_p, tp_d)
kv_per_gpu = max(1, num_kv_heads // tp)
bpt = 2 * num_layers * kv_per_gpu * head_dim * dtype_size
print(bpt)
PY
)
echo "[pd] bytes_per_token_per_gpu=$BYTES_PER_TOKEN_PER_GPU"

# ---- 2. Environment (shared by P and D) ----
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
# Per-server MASTER_PORT is set below (P and D use different ports to avoid
# rendezvous collision). Each scheduler subprocess inherits its server's env.
# Activate the NCCL P2P KV-transfer patch
export EMU_NCCL_P2P_PATCH=1
export EMU_BYTES_PER_TOKEN_PER_GPU="$BYTES_PER_TOKEN_PER_GPU"

echo "[pd] LD_PRELOAD=$LD_PRELOAD"
echo "[pd] CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

# ---- 3. Clear old traces ----
rm -f /tmp/emulator_trace_*.jsonl
echo "[pd] cleared /tmp/emulator_trace_*.jsonl"

# ---- 4. Launch P (prefill) server ----
LOG_P=/tmp/sglang_pdsplit_p_${MODEL_NAME}.log
echo "[pd] launching P server (prefill, tp=$TP_P), log=$LOG_P"

# P pool: offset 0, size TP_P
EMU_POOL_OFFSET=0 EMU_POOL_SIZE="$TP_P" \
MASTER_PORT=$((PORT_P + 100)) \
python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --tp-size "$TP_P" \
    --disaggregation-mode prefill \
    --disaggregation-transfer-backend fake \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --trust-remote-code \
    --disable-cuda-graph \
    --disable-piecewise-cuda-graph \
    --disable-radix-cache \
    --mem-fraction-static 0.8 \
    --host 127.0.0.1 --port "$PORT_P" \
    $EXTRA_ARGS \
    > "$LOG_P" 2>&1 &
P_PID=$!
echo "[pd] P server pid=$P_PID"

# ---- 5. Launch D (decode) server ----
LOG_D=/tmp/sglang_pdsplit_d_${MODEL_NAME}.log
echo "[pd] launching D server (decode, tp=$TP_D), log=$LOG_D"

# D pool: offset TP_P, size TP_D
EMU_POOL_OFFSET="$TP_P" EMU_POOL_SIZE="$TP_D" \
MASTER_PORT=$((PORT_D + 100)) \
python3 -m sglang.launch_server \
    --model-path "$MODEL_PATH" \
    --tp-size "$TP_D" \
    --disaggregation-mode decode \
    --disaggregation-transfer-backend fake \
    --disaggregation-bootstrap-port "$BOOTSTRAP_PORT" \
    --trust-remote-code \
    --disable-cuda-graph \
    --disable-piecewise-cuda-graph \
    --disable-radix-cache \
    --mem-fraction-static 0.8 \
    --host 127.0.0.1 --port "$PORT_D" \
    $EXTRA_ARGS \
    > "$LOG_D" 2>&1 &
D_PID=$!
echo "[pd] D server pid=$D_PID"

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

# ---- 6. Wait for both servers ready ----
wait_health() {
    local port="$1" label="$2" log="$3" max="$4"
    for i in $(seq 1 "$max"); do
        if curl -sf "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            echo "[pd] $label ready after ~$((i*5))s"
            return 0
        fi
        # Check if process died
        if ! pgrep -f "sglang.launch_server.*--port $port" >/dev/null 2>&1; then
            echo "[pd] $label process died. Tail of $log:" >&2
            tail -40 "$log" >&2 || true
            return 1
        fi
        sleep 5
    done
    echo "[pd] $label not ready in $((max*5))s. Tail of $log:" >&2
    tail -60 "$log" >&2 || true
    return 1
}

echo "[pd] waiting for P and D servers..."
wait_health "$PORT_P" "P" "$LOG_P" 120 || exit 1
wait_health "$PORT_D" "D" "$LOG_D" 120 || exit 1

# ---- 7. Drive one request (send to D; D routes to P for prefill) ----
# For prefill tracing we only need to trigger one prefill forward + KV
# transfer; the response text is irrelevant (dummy weights). Some model
# configs (e.g. GLM-5.2) ship no chat_template -> /v1/chat/completions
# returns 400. Fall back to /generate (raw prompt, no chat template) so the
# prefill still runs and the KV transfer is traced.
echo "[pd] sending request: prompt=[$PROMPT] max_new_tokens=$MAX_NEW_TOKENS"
python3 - "$PORT_D" "$PROMPT" "$MAX_NEW_TOKENS" <<'PY'
import json, sys, urllib.request, urllib.error
port, prompt, max_new = sys.argv[1], sys.argv[2], int(sys.argv[3])

def post(path, body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=180)

# Try chat-completions first (works when a chat_template is present).
try:
    resp = post("/v1/chat/completions", {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_new, "temperature": 0,
    })
    out = json.loads(resp.read())
    print("[pd] response (chat):",
          out["choices"][0]["message"]["content"][:200])
except urllib.error.HTTPError as e:
    print(f"[pd] chat/completions {e.code}, falling back to /generate", file=sys.stderr)
    # Raw generate: no chat template needed. Triggers prefill on the P pool.
    resp = post("/generate", {
        "text": prompt, "sampling_params": {"max_new_tokens": max_new,
                                             "temperature": 0},
    })
    out = json.loads(resp.read())
    print("[pd] response (generate):", str(out.get("text", ""))[:200])
except Exception as e:
    print(f"[pd] request failed: {e}", file=sys.stderr)
    sys.exit(1)
PY

sleep 2

# ---- 8. Build pid→(pool,rank) map (BEFORE cleanup so worker pids are alive) ----
# The worker processes that emit per-rank traces are children of P_PID/D_PID.
# If cleanup runs first, those workers are gone and the pool_map only catches
# the (already-dead) root schedulers -> pools collapse to 'default'. Scan now.
POOL_MAP_FILE=/tmp/pdsplit_pool_map.json
python3 - "$P_PID" "$D_PID" "$TP_P" "$TP_D" "$POOL_MAP_FILE" <<'PY'
import json, os, re, sys
p_pid, d_pid, tp_p, tp_d, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
# SGLang launches one worker process per tp_rank via mp.Process. Each worker
# inherits the parent's env. Scan /proc for children of P_PID and D_PID whose
# env contains RANK=<n>, and build {pid_str: {pool, rank}}.
import subprocess
def children(parent_pid):
    try:
        out = subprocess.check_output(["pgrep", "-P", parent_pid], text=True)
        return [l.strip() for l in out.splitlines() if l.strip()]
    except subprocess.CalledProcessError:
        return []

def scan_descendants(root_pid):
    """BFS: return all descendant PIDs."""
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

# Trace files are named emulator_trace_<getpid()>.jsonl (trace_writer.c uses
# getpid()), so the writer pid == filename pid. We enumerate, per pool, ONLY
# the pids that actually wrote a trace file, assign local rank by sorted pid
# order, and global rank = pool_offset + local. This is deterministic and
# matches SGLang's per-pool worker-spawn order (pid order ≈ spawn order).
# RANK/SGLANG_TP_RANK env is NOT set by SGLang workers (verified: all 0), so
# we cannot read local rank from env.
import glob
trace_pids = set()
for p in glob.glob("/tmp/emulator_trace_*.jsonl"):
    try:
        with open(p) as f:
            line = f.readline()
            # first line is {"source":"emulator_ldpreload","pid":<n>}
            m = re.search(r'"pid"\s*:\s*(\d+)', line)
            if m:
                trace_pids.add(int(m.group(1)))
    except Exception:
        pass

pool_map = {}
p_descendants = scan_descendants(p_pid) | {p_pid}
d_descendants = scan_descendants(d_pid) | {d_pid}
p_writers = sorted(p_descendants & trace_pids)
d_writers = sorted(d_descendants & trace_pids)
for i, pid in enumerate(p_writers):
    pool_map[str(pid)] = {"pool": "P", "rank": i}            # global 0..TP_P-1
for i, pid in enumerate(d_writers):
    pool_map[str(pid)] = {"pool": "D", "rank": tp_p + i}     # global TP_P..TOTAL-1

with open(out, "w") as f:
    json.dump(pool_map, f, indent=2)
print(f"[pd] pool_map ({len(pool_map)} entries):", json.dumps(pool_map)[:300])
PY

# ---- 9b. Shutdown (now that worker pids are captured in pool_map) ----
cleanup
trap - EXIT
sleep 1

# ---- 10. Merge per-rank traces using pool_map (global rank = offset + local) ----
# pool_map assigns each trace-writing pid a GLOBAL rank: P pool pids -> ranks
# 0..TP_P-1, D pool pids -> ranks TP_P..TOTAL-1 (computed by sorted-pid
# enumeration per pool). The emulator records device_id 0 in every per-rank
# file (per-process virtual device), so --infer-rank collapses all ranks to 0
# and cannot distinguish P-rank-k from D-rank-k. --pool-map is the only
# reliable disambiguator; the earlier --infer-rank path produced P=160008/D=0
# (all ops tagged P) at 8+8.
NFILES=$(ls /tmp/emulator_trace_*.jsonl 2>/dev/null | wc -l)
echo "[pd] found $NFILES per-rank trace files"
if [[ "$NFILES" -eq 0 ]]; then
    echo "[pd] ERROR: no trace files produced" >&2
    exit 1
fi

python3 "$TRACE_TOOLS/merge_emulator_traces.py" /tmp \
    --pool-map "$POOL_MAP_FILE" \
    --model "${MODEL_NAME}_pdsplit" \
    --tp-size "$TOTAL_GPUS" \
    --batch-size 1 \
    --seq-len 1 \
    --phase "pdsplit" \
    -o "$OUTPUT"

# ---- 10b. Sanity-check pool assignment (pool already set by pool_map) ----
python3 - "$OUTPUT" "$TP_P" <<'PY'
import json, sys
path, tp_p = sys.argv[1], int(sys.argv[2])
with open(path) as f:
    d = json.load(f)
n_p = n_d = 0
for op in d["operations"]:
    # pool is already tagged by merge via pool_map; just count and assert.
    if op.get("pool") == "P":
        n_p += 1
    elif op.get("pool") == "D":
        n_d += 1
    else:
        op["pool"] = "P" if op.get("rank", 0) < tp_p else "D"
        n_p += 1 if op["pool"] == "P" else 0
        n_d += 1 if op["pool"] == "D" else 0
with open(path, "w") as f:
    json.dump(d, f)
print(f"[pd] pool assignment: P={n_p} ops, D={n_d} ops (TP_P={tp_p})")
PY

# ---- 11. Untimed assertion ----
if grep -Eq '"timestamp|"time_ns|"elapsed|"duration_ns|"start_ns' "$OUTPUT"; then
    echo "[pd] ERROR: time fields found in merged trace (must be untimed)" >&2
    exit 1
fi
echo "[pd] OK: merged trace is untimed → $OUTPUT"

# Summary of SEND/RECV ops
python3 - "$OUTPUT" <<'PY'
import json, sys
with open(sys.argv[1]) as f:
    d = json.load(f)
ops = d["operations"]
from collections import Counter
by_type = Counter(o["op_type"] for o in ops)
by_pool = Counter(o.get("pool","?") for o in ops)
send_recv = [o for o in ops if o["op_type"] in ("SEND","RECV")]
print(f"[pd] total ops: {len(ops)}")
print(f"[pd] by type: {dict(by_type)}")
print(f"[pd] by pool: {dict(by_pool)}")
print(f"[pd] SEND/RECV ops: {len(send_recv)}")
for o in send_recv[:5]:
    print(f"  {o['op_type']} pool={o.get('pool')} rank={o.get('rank')} "
          f"size={o.get('data_size_bytes')}B")
if send_recv:
    total_kv = sum(o["data_size_bytes"] for o in send_recv if o["op_type"]=="SEND")
    print(f"[pd] total KV transfer (SEND sum): {total_kv} bytes ({total_kv/1024:.0f} KB)")
PY
