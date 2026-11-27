#!/usr/bin/env python3
"""Phase G2: pdsplit (PD-disaggregation) e2e at 128-GPU = 64(P)+64(D), H200+NVLink.

The ns-3 trace config is SPMD (one program, all ranks, no per-phase rank
field) so a single sim cannot run the P (prefill) and D (decode) pools'
different programs (R-F6). Workaround: split the 8+8 SGLang emulator trace
into P-only and D-only homogeneous traces, rescale each pool 8->64, run
TWO ns-3 sims, and combine:

  pdsplit_e2e = P_prefill_sim(tp64) + KV_transfer_us + n_steps_scale * D_decode_sim(tp64)

KV_transfer is the P->D KV-cache migration, P2P over NVLink (bandwidth-bound):
  KV_transfer_us = KV_bytes_per_rank / (NVLink_per_link_BW * parallel_kv_streams)
n_steps_scale = TOKENS_PER_ITER / decode_steps_in_trace (trace has 8 decode
steps for max_new_tokens=8; decode is repetitive -> linear scale valid).

For a FAIR, symmetric Pareto axis, the tp baseline is also extended to a full
prefill+decode iteration (the G1 points were prefill-only):
  tp_full = prefill_sim(tp128) + n_steps_scale * D_decode_sim(tp128)
Both strategies use the SAME D-pool decode trace (rescaled to tp64 for pdsplit,
tp128 for tp), so the comparison is apples-to-apples on the "serve BATCH
requests, TOKENS decode tokens" workload unit (option C methodology, R-F6).

Traces: SGLang under the LD_PRELOAD fake-driver emulator (config-only, no
real weights). H200 hardware, NVLink fabric, bufferless scale-up (no LLR).
"""
from pathlib import Path
import argparse, csv, json, os, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, f"{REPO}/scripts")
from dse_config_to_ns3 import TOPO_MAP

NS3_BIN = f"{REPO}/ns3"
TRACE_DIR = f"{REPO}/configs/traces"
CFG_DIR = f"{REPO}/configs/ns3_configs/pdsplit_e2e128"
OUT_DIR = f"{REPO}/configs/results/pdsplit_e2e128"
CONVERTER = f"{REPO}/src/gpu-cluster/trace_tools/trace_to_ns3.py"
RESCALE = f"{REPO}/scripts/rescale_trace_to_n.py"
TIMEOUT_S = 3600
MAX_WORKERS = 6

# 8+8 pdsplit source trace (dsv3; qwen3/glm added as their 8+8 captures land).
PDSPLIT_8P8D = {
    "deepseek-v3": f"{TRACE_DIR}/deepseek-v3_pdsplit_8p8d_emulator_untimed.json",
}
TOPOLOGIES = ["hypercube", "hier_2level", "hier_3level", "fat_tree_k8",
              "dragonfly_plus", "leaf_spine"]

# P:D disaggregation ratios to sweep (P pool, D pool), all summing to 128
# GPUs so every point shares the SAME 128-GPU H200 fabric cost. The 64+64
# point is the symmetric baseline; 96+32 / 32+96 probe prefill-heavy vs
# decode-heavy disaggregation. Decode is latency-bound (ring step count =
# 2(N-1)), so a smaller D pool cuts decode latency ~linearly while a smaller
# P pool cuts prefill comm. The optimal ratio is the Pareto question.
RATIOS = [(64, 64), (96, 32), (32, 96)]

# Data-parallel (DP) replicas: N independent replicas of tp=(128/N), no
# cross-replica comms. Each replica runs the SAME prefill+decode program as
# a standalone tp(128/N) server, so e2e_per_replica = p(128/N) + 16*d(128/N)
# (NO kv_us -- DP is self-contained, no P->D migration). All N replicas run
# in parallel on the SAME 128-GPU fabric -> AGGREGATE goodput = N * per-replica
# (cost-goodput Pareto semantics: 128 GPUs serve N concurrent batched streams).
# This reuses the existing p{N}/d{N} subsims (no new capture). Small-TP DP
# maximizes aggregate goodput for decode-latency-bound serving (small ring).
DP_RATIOS = [(2, 64), (4, 32), (8, 16), (16, 8)]  # (dp_n, tp_per_replica)

# pdsplit+DP: N replicas of a (P+D) pdsplit pod, N*(P+D)=128. Each replica is
# a self-contained disaggregated pod (own KV transfer within the replica).
# AGGREGATE goodput = N * per-replica. Reuses p{P}/d{D} subsims + kv_us.
PDSPLIT_DP_RATIOS = [(2, 32, 32), (4, 16, 16)]  # (n_replicas, P, D)

# H200 NVLink: 18 links x 50 GB/s = 900 GB/s aggregate, 50 GB/s per link.
# A pdsplit KV migration moves each P-rank's KV shard over one NVLink pair
# at 50 GB/s, all P ranks in parallel. The D side has 18 links/GPU, so it
# absorbs up to 18:1 fan-in without serializing -> for any 128-GPU P:D split
# (max fan-in = 96/32 = 3), kv_us is RATIO-INDEPENDENT (= kv_per_rank /
# per_link_BW). The goodput difference across ratios comes from P-pool
# prefill latency (scales with P) and D-pool decode ring-step count (scales
# with D, latency-bound), NOT the KV transfer.
H200_NVLINK_PER_LINK_BW = 50_000  # bytes/us (50 GB/s)

# Phase D workload constants (consistent with dse_e2e_pareto.py / surrogate).
BATCH = 16
TOKENS_PER_ITER = 128
DECODE_STEPS_IN_TRACE = 8  # max_new_tokens=8 in the 8+8 capture
N_STEPS_SCALE = TOKENS_PER_ITER // DECODE_STEPS_IN_TRACE  # 16

# H200 NVLink scale-up link tech per topology family (matches run_parallelism_e2e128).
LINK_TECH = {
    "hypercube": "direct_electrical",
    "hier_2level": "xccl_optical", "hier_3level": "xccl_optical",
    "fat_tree_k8": "xccl_optical", "dragonfly_plus": "xccl_optical",
    "leaf_spine": "xccl_optical",
}
LINK_TECH_PARAMS = {
    "direct_electrical": {"fabric": "NVLink", "bw": 100, "ldr": 100},
    "xccl_optical":      {"fabric": "NVLink", "bw": 600, "ldr": 600},
}


def split_pool_trace(src, pool, tp_p, out_path):
    """Extract one pool's ops (by rank threshold) into a homogeneous trace.

    P pool = ranks 0..tp_p-1, D pool = ranks tp_p.. . Drops SEND/RECV ops
    (the KV transfer is modeled analytically as the KV_transfer_us term, not
    run through the comm sim). Each resulting trace is a valid SPMD program
    for the pool (all ranks in a pool run the same layer sequence).
    """
    d = json.load(open(src))
    ops = d.get("operations", [])
    sub = [o for o in ops
           if (o.get("pool") == pool)
           and (o.get("op_type") not in ("SEND", "RECV"))]
    meta = dict(d.get("metadata", {}))
    # Disambiguate the model tag by pool so trace_to_ns3 emits distinct
    # output filenames for P-only vs D-only (both could have the same tp_size;
    # without this the D64 config overwrites the P64 config).
    meta["model"] = f"{meta.get('model', 'model')}_{pool}"
    meta["pool"] = pool
    meta["tp_size"] = tp_p if pool == "P" else (meta.get("tp_size", 16) - tp_p)
    meta["num_ranks"] = tp_p if pool == "P" else (meta.get("num_ranks", 16) - tp_p)
    meta["source_op_count"] = len(ops)
    json.dump({"metadata": meta, "operations": sub}, open(out_path, "w"), indent=2)
    n_coll = sum(1 for o in sub if o.get("op_type", "").startswith("ALL_"))
    return len(sub), n_coll


def kv_bytes_per_rank(src, tp_p):
    """Total KV bytes one P-rank sends to its D peer (sum of SEND sizes)."""
    d = json.load(open(src))
    # SEND ops are on P ranks; sum distinct (rank, size) per P rank, take max
    # (each P rank sends the same KV). Use rank 0's SEND sizes.
    sends = [o.get("data_size_bytes", 0) for o in d.get("operations", [])
             if o.get("op_type") == "SEND" and o.get("rank", 0) == 0]
    return sum(sends)


def rescale_to(src, n, out):
    r = subprocess.run(["python3", RESCALE, src, "--target-n", str(n), "-o", out],
                       capture_output=True, text=True, timeout=120)
    if r.returncode != 0:
        raise RuntimeError(f"rescale failed: {r.stderr[-300:]}")


def convert(src_trace, hardware, topology, out_dir, phase):
    r = subprocess.run(["python3", CONVERTER, "--trace", src_trace,
                        "--hardware", hardware, "--topology", topology,
                        "--phase", phase, "--output-dir", out_dir],
                       capture_output=True, text=True, timeout=300)
    if r.returncode != 0:
        raise RuntimeError(f"convert failed: {r.stderr[-400:]}")


def converted_path(out_dir, src_trace):
    """trace_to_ns3 names outputs {model_tag}_tp{N}_{phase}_{hw}_{algo}_emulator_ns3.json."""
    import re
    d = json.load(open(src_trace))
    meta = d.get("metadata", {})
    model = meta.get("model", "model").replace("/", "_").lower()
    tp = meta.get("tp_size", 1)
    # phase 'all' for emulator traces (pdsplit traces aren't prefill/decode-tagged)
    return f"{out_dir}/{model}_tp{tp}_all_h200_auto_emulator_ns3.json"


def build_cli(cfg, ns3_topo, n_gpus, topo):
    lt = LINK_TECH_PARAMS[LINK_TECH[topo]]
    extra = TOPO_MAP[topo][3](topo, n_gpus)
    a = [
        f"--traceFile={cfg}",
        "--traceIterations=1",
        f"--numGpus={n_gpus}",
        f"--topology={ns3_topo}",
        # Adaptive: C++ resolves `auto` per-phase (tree for small decode ARs,
        # ring for large, nvls on NVSwitch allgather).
        "--algorithm=auto", "--RngRun=1",
        f"--fabricType={lt['fabric']}", f"--bandwidth={lt['bw']}",
        f"--linkDataRate={lt['ldr']}",
        "--latency=400",
        "--startupLL=15000", "--startupLL128=15000", "--startupSIMPLE=15000",
        "--startupNVLS=23000",
        "--llThreshold=8192", "--ll128Threshold=2097152",
        "--numLanes=18", "--sprayChunkSize=131072",
        "--forceProtocol=1", "--switchVoqDepth=10000", "--switchArbInterval=100",
        "--vcBufferSizeBytes=104857600",
        "--llrEnabled=0", "--fecEnabled=true",
        "--berIntraNodeElectrical=1e-15", "--berIntraRackElectrical=1e-13",
        "--berInterRackOptical=1e-9",
        "--fecN=544", "--fecK=514", "--fecT=15",
    ]
    for k, v in extra.items():
        a.append(f"--{k}={v}")
    return a


def run_one(args):
    label, cli = args
    cmd = [NS3_BIN, "run", "gpu-cluster-sim " + " ".join(cli)]
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True, text=True)
        try:
            stdout, _ = proc.communicate(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL); proc.wait()
            return label, -1.0, "timeout"
        sim = -1.0
        for line in stdout.splitlines():
            if line.startswith("simTimeUs="):
                sim = float(line.split("=")[1]); break
        return label, sim, ("ok" if sim > 0 else "no-result")
    except Exception as e:
        return label, -1.0, f"exc:{e}"


def prepare(model):
    """Split, rescale, convert. Returns (kv, cfgs) where cfgs maps a sub-sim
    suffix ("p64", "d32", "d128", ...) to its ns-3 config path.

    Rescales the 8+8 P-only/D-only traces to every distinct pool size in
    RATIOS (P sizes for the P pool, D sizes for the D pool) plus D->128 for
    the tp-full decode baseline.
    """
    src = PDSPLIT_8P8D[model]
    if not os.path.exists(src):
        return None, f"source trace missing: {src}"
    work = f"{CFG_DIR}/{model}"
    os.makedirs(work, exist_ok=True)
    TP_P = 8  # 8+8 capture
    # Split into P-only (ranks 0-7) and D-only (ranks 8-15), drop SEND/RECV.
    p_only = f"{work}/{model}_p_only_8.json"
    d_only = f"{work}/{model}_d_only_8.json"
    p_ops, p_coll = split_pool_trace(src, "P", TP_P, p_only)
    d_ops, d_coll = split_pool_trace(src, "D", TP_P, d_only)
    kv = kv_bytes_per_rank(src, TP_P)
    print(f"[prep] {model}: P-only {p_ops} ops ({p_coll} coll), "
          f"D-only {d_ops} ops ({d_coll} coll), KV/rank={kv} B")

    p_sizes = sorted({P for P, _ in RATIOS} | {8, 16})  # +8,16 for dp16_tp8/dp8_tp16, pdsplit_dp4_16p16d
    d_sizes = sorted({D for _, D in RATIOS} | {128, 8, 16})  # +8,16 same; 128 for tp-full decode
    cfgs = {}
    for n in p_sizes:
        out = f"{work}/{model}_p_only_{n}.json"
        rescale_to(p_only, n, out)
        convert(out, "h200", "leaf_spine", work, "all")
        cfgs[f"p{n}"] = converted_path(work, out)
    for n in d_sizes:
        out = f"{work}/{model}_d_only_{n}.json"
        rescale_to(d_only, n, out)
        convert(out, "h200", "leaf_spine", work, "all")
        cfgs[f"d{n}"] = converted_path(work, out)
    for k, c in cfgs.items():
        if not os.path.exists(c):
            return None, f"convert missing {k}: {c}"
    return (kv, cfgs), "ok"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(PDSPLIT_8P8D.keys()))
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    # 1. Prepare (split + rescale + convert) per model.
    prepped = {}
    for model in a.models:
        res, msg = prepare(model)
        if res is None:
            print(f"[skip] {model}: {msg}"); continue
        prepped[model] = res
    if not prepped:
        return

    # 2. Build the sim task list: for each (model, topo, ratio) run the P-pool
    #    sim at n=P and the D-pool sim at n=D; plus d128 (n=128) once per topo
    #    for the tp-full decode baseline. tp-full prefill reuses the existing
    #    tp128 prefill sim from e2e_summary.csv (no new prefill sim needed).
    tasks = []  # (label, cli)
    for model, (kv, cfgs) in prepped.items():
        for topo in TOPOLOGIES:
            if not TOPO_MAP[topo][2]:
                continue
            ns3_topo = TOPO_MAP[topo][0]
            for (P, D) in RATIOS:
                tasks.append((f"{model}|{topo}|p{P}|{P}",
                              build_cli(cfgs[f"p{P}"], ns3_topo, P, topo)))
                tasks.append((f"{model}|{topo}|d{D}|{D}",
                              build_cli(cfgs[f"d{D}"], ns3_topo, D, topo)))
            # tp-full decode baseline (D pool at 128), once per topo.
            tasks.append((f"{model}|{topo}|d128|128",
                          build_cli(cfgs["d128"], ns3_topo, 128, topo)))
            # small-TP subsims for dp8_tp16/dp16_tp8 + pdsplit_dp4_16p16d.
            for n in (8, 16):
                tasks.append((f"{model}|{topo}|p{n}|{n}",
                              build_cli(cfgs[f"p{n}"], ns3_topo, n, topo)))
                tasks.append((f"{model}|{topo}|d{n}|{n}",
                              build_cli(cfgs[f"d{n}"], ns3_topo, n, topo)))
    n_sub = 2 * len(RATIOS) + 1
    print(f"[G2] {len(tasks)} sims ({len(prepped)} models x 6 topos x "
          f"{n_sub} sub-sims [{2*len(RATIOS)} ratio + 1 tp-decode])")

    # 3. Run sims in parallel, stream results.
    raw_csv = f"{OUT_DIR}/subsim_raw.csv"
    done = set()
    if os.path.exists(raw_csv):
        for r in csv.DictReader(open(raw_csv)):
            if r["status"] == "ok":
                done.add(r["label"])
    tasks = [t for t in tasks if t[0] not in done]
    print(f"[G2] remaining: {len(tasks)}")

    write_header = not os.path.exists(raw_csv)
    out_f = open(raw_csv, "a", newline="")
    w = csv.DictWriter(out_f, fieldnames=["label", "sim_time_us", "status"])
    if write_header:
        w.writeheader()
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            label, sim, status = fut.result()
            w.writerow({"label": label, "sim_time_us": sim, "status": status})
            out_f.flush()
            print(f"  {label:40s} sim={sim:.1f}us [{status}] ({time.time()-t0:.0f}s)")
    out_f.close()

    # 4. Assemble pdsplit + tp-full e2e per (model, topo).
    assemble()
    print(f"[G2] done -> {OUT_DIR}")


def assemble():
    """Combine sub-sims into pdsplit + tp-full + DP + pdsplit+DP e2e rows.

    e2e_us is PER-REPLICA latency (honest). A `replicas` column gives the
    replication factor; the pareto assembler computes AGGREGATE goodput =
    replicas * BATCH * TOKENS_PER_ITER / (e2e_us/1e6). Single-pod strategies
    (tp_full, pdsplit) have replicas=1; DP/pdsplit+DP have replicas=N.

    pdsplit_e2e_per_replica = P_prefill(tp=P) + kv_us + 16*D_decode(tp=D).
    dp_e2e_per_replica = p(tp) + 16*d(tp) (no KV transfer).
    """
    raw = {}
    if os.path.exists(f"{OUT_DIR}/subsim_raw.csv"):
        for r in csv.DictReader(open(f"{OUT_DIR}/subsim_raw.csv")):
            if r["status"] == "ok":
                raw[r["label"]] = float(r["sim_time_us"])
    # tp prefill sim (existing) from e2e_summary.csv
    tp_prefill = {}
    tp_csv = f"{REPO}/configs/results/parallelism_e2e128/e2e_summary.csv"
    if os.path.exists(tp_csv):
        for r in csv.DictReader(open(tp_csv)):
            if r["status"] == "ok":
                tp_prefill[(r["model"], r["topology"])] = float(r["sim_time_us"])

    fields = ["model","topology","strategy","ratio","replicas",
              "p_sim_us","kv_transfer_us","d_sim_us","pdsplit_e2e_us","goodput"]
    rows = []
    for model in PDSPLIT_8P8D:
        src = PDSPLIT_8P8D[model]
        if not os.path.exists(src):
            continue
        kv = kv_bytes_per_rank(src, 8)
        kv_us = kv / H200_NVLINK_PER_LINK_BW  # ratio-independent (see comment)
        for topo in TOPOLOGIES:
            d128 = raw.get(f"{model}|{topo}|d128|128")
            tp_pre = tp_prefill.get((model, topo))
            # tp_full row (single-pod, replicas=1).
            if d128 and tp_pre:
                tp_full_us = tp_pre + N_STEPS_SCALE * d128
                rows.append({
                    "model": model, "topology": topo, "strategy": "tp_full",
                    "ratio": "128p0d", "replicas": 1,
                    "p_sim_us": round(tp_pre, 1),
                    "kv_transfer_us": 0.0, "d_sim_us": round(d128, 1),
                    "pdsplit_e2e_us": round(tp_full_us, 1),
                    "goodput": round(BATCH*TOKENS_PER_ITER/(tp_full_us/1e6), 1),
                })
            # pdsplit rows (single-pod, replicas=1), one per ratio.
            for (P, D) in RATIOS:
                p = raw.get(f"{model}|{topo}|p{P}|{P}")
                d = raw.get(f"{model}|{topo}|d{D}|{D}")
                if p and d:
                    pdsplit_us = p + kv_us + N_STEPS_SCALE * d
                    rows.append({
                        "model": model, "topology": topo,
                        "strategy": "pdsplit", "ratio": f"{P}p{D}d", "replicas": 1,
                        "p_sim_us": round(p, 1),
                        "kv_transfer_us": round(kv_us, 1),
                        "d_sim_us": round(d, 1),
                        "pdsplit_e2e_us": round(pdsplit_us, 1),
                        "goodput": round(BATCH*TOKENS_PER_ITER/(pdsplit_us/1e6), 1),
                    })
            # DP rows: N replicas of tp(128/N), self-contained (no KV transfer).
            # AGGREGATE goodput = N * per-replica.
            for (dp_n, tp) in DP_RATIOS:
                p = raw.get(f"{model}|{topo}|p{tp}|{tp}")
                d = raw.get(f"{model}|{topo}|d{tp}|{tp}")
                if p and d:
                    dp_us = p + N_STEPS_SCALE * d
                    rows.append({
                        "model": model, "topology": topo,
                        "strategy": "dp", "ratio": f"dp{dp_n}_tp{tp}",
                        "replicas": dp_n,
                        "p_sim_us": round(p, 1),
                        "kv_transfer_us": 0.0,
                        "d_sim_us": round(d, 1),
                        "pdsplit_e2e_us": round(dp_us, 1),
                        "goodput": round(dp_n*BATCH*TOKENS_PER_ITER/(dp_us/1e6), 1),
                    })
            # pdsplit+DP rows: N replicas of a (P+D) pdsplit pod.
            # AGGREGATE goodput = N * per-replica (per-replica includes kv_us).
            for (n_rep, P, D) in PDSPLIT_DP_RATIOS:
                p = raw.get(f"{model}|{topo}|p{P}|{P}")
                d = raw.get(f"{model}|{topo}|d{D}|{D}")
                if p and d:
                    pd_us = p + kv_us + N_STEPS_SCALE * d
                    rows.append({
                        "model": model, "topology": topo,
                        "strategy": "pdsplit_dp",
                        "ratio": f"dp{n_rep}_{P}p{D}d", "replicas": n_rep,
                        "p_sim_us": round(p, 1),
                        "kv_transfer_us": round(kv_us, 1),
                        "d_sim_us": round(d, 1),
                        "pdsplit_e2e_us": round(pd_us, 1),
                        "goodput": round(n_rep*BATCH*TOKENS_PER_ITER/(pd_us/1e6), 1),
                    })
    out_csv = f"{OUT_DIR}/pdsplit_e2e.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    from collections import Counter
    sc = Counter(r["strategy"] for r in rows)
    print(f"[G2] wrote {out_csv} ({len(rows)} points = "
          + " + ".join(f"{c} {s}" for s, c in sc.most_common()) + ")")
    print(f"{'model':14s} {'topology':16s} {'strategy':11s} {'ratio':12s} "
          f"{'repl':>4s} {'e2e_us':>11s} {'gp_tok/s':>9s}")
    for r in rows:
        print(f"{r['model']:14s} {r['topology']:16s} {r['strategy']:11s} "
              f"{r['ratio']:12s} {r['replicas']:4d} {r['pdsplit_e2e_us']:11.0f} "
              f"{r['goodput']:9.0f}")


if __name__ == "__main__":
    main()
