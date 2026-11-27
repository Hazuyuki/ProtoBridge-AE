#!/usr/bin/env python3
"""Phase G2-EP: expert-parallel (EP) e2e at 128-GPU, H200+NVLink.

SGLang DeepSeek-V3 EP is implemented via fused all-reduce + all-gather
(ncclAllToAll is NOT emitted -- the MoE all-to-all is lowered to AR+AG
inside SGLang's EP backend). So the captured EP prefill trace is structurally
a tp64 prefill with a denser AR/AG sync pattern. We capture it once at the
max feasible TP (64, R-F2 caps true 128-rank capture), rescale to 128, and
run a single prefill sim. EP decode reuses the existing d128 decode sub-sim
(EP's expert dispatch is a prefill-step concern; decode steps share the D-pool
decode program). One row per topology:

  ep_e2e = ep_prefill_sim(tp128) + N_STEPS_SCALE * D_decode_sim(tp128)

Both terms at 128 GPUs -> shares the SAME 128-GPU fabric cost as pdsplit/tp/dp.
"""
import argparse, csv, json, os, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = "/share_data/zhuyu/ns-3.47"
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

EP_TRACE = f"{TRACE_DIR}/deepseek-v3_ep64_tp64_prefill_emulator_untimed.json"
TOPOLOGIES = ["hypercube", "hier_2level", "hier_3level", "fat_tree_k8",
              "dragonfly_plus", "leaf_spine"]

# EP+DP: N replicas of an ep(T) pod, N*T=128. EP capture is tp=64, so ep(T)
# for T in {64,32} come from the ep64 trace (T=64 direct, T=32 rescale 64->32).
# AGGREGATE goodput = N * per-replica. ep_e2e_per_replica = ep_prefill(T)+16*d(T).
EP_DP_RATIOS = [(2, 64), (4, 32)]  # (n_replicas, tp_per_replica)

BATCH = 16
TOKENS_PER_ITER = 128
DECODE_STEPS_IN_TRACE = 8
N_STEPS_SCALE = TOKENS_PER_ITER // DECODE_STEPS_IN_TRACE  # 16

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
    d = json.load(open(src_trace))
    meta = d.get("metadata", {})
    model = meta.get("model", "model").replace("/", "_").lower()
    tp = meta.get("tp_size", 1)
    return f"{out_dir}/{model}_tp{tp}_all_h200_auto_emulator_ns3.json"


def build_cli(cfg, ns3_topo, n_gpus, topo):
    lt = LINK_TECH_PARAMS[LINK_TECH[topo]]
    extra = TOPO_MAP[topo][3](topo, n_gpus)
    a = [
        f"--traceFile={cfg}",
        "--traceIterations=1",
        f"--numGpus={n_gpus}",
        f"--topology={ns3_topo}",
        # Adaptive: C++ resolves `auto` per-phase (tree/ring/nvls by size+topo).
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


def prepare():
    """Rescale+convert the ep64 trace to tp=128 (single EP), 64 (ep_dp2), 32 (ep_dp4).

    Returns a dict: {"ep128": <cfg>, "ep64": <cfg>, "ep32": <cfg>}.
    """
    if not os.path.exists(EP_TRACE):
        return None, f"source trace missing: {EP_TRACE}"
    work = f"{CFG_DIR}/deepseek-v3"
    os.makedirs(work, exist_ok=True)
    cfgs = {}
    # ep128: rescale 64 -> 128 (single EP pod on 128 GPUs).
    ep128 = f"{work}/deepseek-v3_ep_only_128.json"
    rescale_to(EP_TRACE, 128, ep128)
    convert(ep128, "h200", "leaf_spine", work, "all")
    cfgs["ep128"] = converted_path(work, ep128)
    # ep64: the original 64-rank trace, converted directly (no rescale) for ep_dp2.
    ep64 = f"{work}/deepseek-v3_ep_only_64.json"
    # rescale 64->64 is an identity copy (rescale script handles n0==n).
    rescale_to(EP_TRACE, 64, ep64)
    convert(ep64, "h200", "leaf_spine", work, "all")
    cfgs["ep64"] = converted_path(work, ep64)
    # ep32: rescale 64 -> 32 for ep_dp4.
    ep32 = f"{work}/deepseek-v3_ep_only_32.json"
    rescale_to(EP_TRACE, 32, ep32)
    convert(ep32, "h200", "leaf_spine", work, "all")
    cfgs["ep32"] = converted_path(work, ep32)
    for k, c in cfgs.items():
        if not os.path.exists(c):
            return None, f"convert missing {k}: {c}"
    return cfgs, "ok"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    cfgs, msg = prepare()
    if cfgs is None:
        print(f"[skip] {msg}"); return

    tasks = []
    for topo in TOPOLOGIES:
        if not TOPO_MAP[topo][2]:
            continue
        ns3_topo = TOPO_MAP[topo][0]
        # single EP at 128.
        tasks.append((f"deepseek-v3|{topo}|ep128|128",
                      build_cli(cfgs["ep128"], ns3_topo, 128, topo)))
        # EP+DP replicas: ep64 (n=64) for ep_dp2, ep32 (n=32) for ep_dp4.
        tasks.append((f"deepseek-v3|{topo}|ep64|64",
                      build_cli(cfgs["ep64"], ns3_topo, 64, topo)))
        tasks.append((f"deepseek-v3|{topo}|ep32|32",
                      build_cli(cfgs["ep32"], ns3_topo, 32, topo)))
    print(f"[G2-EP] {len(tasks)} prefill sims (ep128/ep64/ep32 across 6 topos)")

    raw_csv = f"{OUT_DIR}/subsim_raw.csv"
    done = set()
    if os.path.exists(raw_csv):
        for r in csv.DictReader(open(raw_csv)):
            if r["status"] == "ok":
                done.add(r["label"])
    tasks = [t for t in tasks if t[0] not in done]
    print(f"[G2-EP] remaining: {len(tasks)}")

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
    assemble()
    print(f"[G2-EP] done -> {OUT_DIR}")


def assemble():
    """EP e2e rows. e2e_us is PER-REPLICA; `replicas` column for aggregate goodput.

    ep (single, 128): replicas=1, e2e = ep_prefill(128) + 16*d128.
    ep_dp2_ep64: replicas=2, e2e_per_replica = ep_prefill(64) + 16*d64.
    ep_dp4_ep32: replicas=4, e2e_per_replica = ep_prefill(32) + 16*d32.
    """
    raw = {}
    if os.path.exists(f"{OUT_DIR}/subsim_raw.csv"):
        for r in csv.DictReader(open(f"{OUT_DIR}/subsim_raw.csv")):
            if r["status"] == "ok":
                raw[r["label"]] = float(r["sim_time_us"])
    fields = ["model","topology","strategy","ratio","replicas",
              "p_sim_us","kv_transfer_us","d_sim_us","pdsplit_e2e_us","goodput"]
    rows = []
    for topo in TOPOLOGIES:
        # single EP at 128 (replicas=1).
        ep_pre = raw.get(f"deepseek-v3|{topo}|ep128|128")
        d128 = raw.get(f"deepseek-v3|{topo}|d128|128")
        if ep_pre and d128:
            ep_us = ep_pre + N_STEPS_SCALE * d128
            rows.append({
                "model": "deepseek-v3", "topology": topo, "strategy": "ep",
                "ratio": "ep128", "replicas": 1,
                "p_sim_us": round(ep_pre, 1), "kv_transfer_us": 0.0,
                "d_sim_us": round(d128, 1),
                "pdsplit_e2e_us": round(ep_us, 1),
                "goodput": round(BATCH*TOKENS_PER_ITER/(ep_us/1e6), 1),
            })
        # EP+DP rows (aggregate goodput = N * per-replica).
        for (n_rep, tp) in EP_DP_RATIOS:
            ep_pre = raw.get(f"deepseek-v3|{topo}|ep{tp}|{tp}")
            d = raw.get(f"deepseek-v3|{topo}|d{tp}|{tp}")
            if ep_pre and d:
                ep_us = ep_pre + N_STEPS_SCALE * d
                rows.append({
                    "model": "deepseek-v3", "topology": topo,
                    "strategy": "ep_dp", "ratio": f"ep_dp{n_rep}_ep{tp}",
                    "replicas": n_rep,
                    "p_sim_us": round(ep_pre, 1), "kv_transfer_us": 0.0,
                    "d_sim_us": round(d, 1),
                    "pdsplit_e2e_us": round(ep_us, 1),
                    "goodput": round(n_rep*BATCH*TOKENS_PER_ITER/(ep_us/1e6), 1),
                })
    out_csv = f"{OUT_DIR}/ep_e2e.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader(); w.writerows(rows)
    from collections import Counter
    sc = Counter(r["strategy"] for r in rows)
    print(f"[G2-EP] wrote {out_csv} ({len(rows)} points = "
          + " + ".join(f"{c} {s}" for s, c in sc.most_common()) + ")")
    for r in rows:
        print(f"  {r['topology']:16s} {r['strategy']:6s} {r['ratio']:14s} "
              f"repl={r['replicas']} e2e={r['pdsplit_e2e_us']:.0f} gp={r['goodput']:.0f}")


if __name__ == "__main__":
    main()
