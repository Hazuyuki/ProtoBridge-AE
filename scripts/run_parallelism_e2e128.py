#!/usr/bin/env python3
"""Phase F5: End-to-end ns-3 evaluation of rescaled 128-GPU SGLang traces.

For each (model, topology): run the trace-driven ns-3 sim on H200 with the
bufferless scale-up network (no LLR) and collect simTimeUs + per-phase
breakdown. Reuses the D1 config->CLI topology/link-tech maps
(dse_config_to_ns3.py) so the 128-GPU topology flags match the DSE scan.

Strategies captured: tp (config-rescaled 64->128, R-F2 torch cap).
Link tech: NVLink scale-up representative (xccl_optical for switched,
direct_electrical for direct-connect) -- both NVLink fabric.
Reliability: fec_only (FEC at switch port, no in-network LLR = bufferless).
"""
from pathlib import Path
import csv, json, os, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO = str(Path(__file__).resolve().parents[1])
sys.path.insert(0, f"{REPO}/scripts")
from dse_config_to_ns3 import TOPO_MAP  # topology -> (ns3_topo, algo, feasible, extra_fn)

NS3_BIN = f"{REPO}/ns3"
TRACE_DIR = f"{REPO}/configs/traces"
CFG_DIR = f"{REPO}/configs/ns3_configs/parallelism_e2e128"
OUT_DIR = f"{REPO}/configs/results/parallelism_e2e128"
CONVERTER = f"{REPO}/src/gpu-cluster/trace_tools/trace_to_ns3.py"
TIMEOUT_S = 2400  # qwen3 3801 comm phases ~23min at 128-GPU leafspine
MAX_WORKERS = 6

# 6 feasible topologies at 128-GPU. Dropped: 3d_torus + fullmesh_clos (stall),
# multi_plane (SIGSEGV mid-sim at 128-GPU bufferless, see doc/RISKS.md).
TOPOLOGIES = ["hypercube", "hier_2level", "hier_3level", "fat_tree_k8",
              "dragonfly_plus", "leaf_spine"]
DROPPED_TOPOS = ["multi_plane", "3d_torus", "fullmesh_clos"]  # documented in doc/RISKS.md

# H200 NVLink scale-up representative link tech per topology family
LINK_TECH = {
    "hypercube": "direct_electrical",   # NVLink direct
    # switched topologies: xccl_optical = NVLink fabric, 600 GB/s
    "hier_2level": "xccl_optical", "hier_3level": "xccl_optical",
    "fat_tree_k8": "xccl_optical", "dragonfly_plus": "xccl_optical",
    "leaf_spine": "xccl_optical", "multi_plane": "xccl_optical",
}
LINK_TECH_PARAMS = {
    "direct_electrical": {"fabric": "NVLink", "bw": 100, "ldr": 100},
    "xccl_optical":      {"fabric": "NVLink", "bw": 600, "ldr": 600},
}

MODELS = ["qwen3-235b", "deepseek-v3", "glm-5.2"]


def trace_for(model):
    """Converted ns-3 config (with workload_phases) for the rescaled 128 trace."""
    return f"{CFG_DIR}/{model}_tp128_prefill_h200_auto_emulator_ns3.json"


def convert_trace(model):
    """Convert rescaled 128-rank emulator trace -> ns-3 config (workload_phases)."""
    src = f"{TRACE_DIR}/{model}_tp128_rescaled_prefill_untimed.json"
    if not os.path.exists(src):
        return False, f"rescaled trace missing: {src}"
    os.makedirs(CFG_DIR, exist_ok=True)
    try:
        subprocess.run(
            ["python3", CONVERTER, "--trace", src, "--hardware", "h200",
             "--topology", "leaf_spine", "--phase", "prefill",
             "--output-dir", CFG_DIR],
            check=True, capture_output=True, text=True, timeout=300)
    except subprocess.CalledProcessError as e:
        return False, f"convert failed: {e.stderr[-400:]}"
    # Converter names it {model}_tp128_prefill_h200_auto_emulator_ns3.json
    # (model_tag from trace metadata, tp_size=128). trace_for() matches.
    target = trace_for(model)
    return os.path.exists(target), (target if os.path.exists(target) else "convert produced nothing")


def build_cli(model, topo):
    ns3_topo, _algorithm, feasible, extra_fn = TOPO_MAP[topo]
    lt = LINK_TECH_PARAMS[LINK_TECH[topo]]
    extra = extra_fn(topo, 128)
    a = [
        f"--traceFile={trace_for(model)}",
        "--traceIterations=1",
        "--numGpus=128",
        f"--topology={ns3_topo}",
        # Adaptive: the C++ trace factory resolves `auto` per-phase (tree for
        # small latency-bound ARs, ring for large, nvls on NVSwitch fabrics).
        "--algorithm=auto",
        "--RngRun=1",
        f"--fabricType={lt['fabric']}",
        f"--bandwidth={lt['bw']}",
        f"--linkDataRate={lt['ldr']}",
        "--latency=400",
        "--startupLL=15000", "--startupLL128=15000", "--startupSIMPLE=15000",
        "--startupNVLS=23000",
        "--llThreshold=8192", "--ll128Threshold=2097152",
        "--numLanes=18", "--sprayChunkSize=131072",
        "--forceProtocol=1", "--switchVoqDepth=10000", "--switchArbInterval=100",
        "--vcBufferSizeBytes=104857600",
        # Bufferless scale-up: no in-network LLR; FEC-only at switch port.
        "--llrEnabled=0", "--fecEnabled=true",
        "--berIntraNodeElectrical=1e-15", "--berIntraRackElectrical=1e-13",
        "--berInterRackOptical=1e-9",
        "--fecN=544", "--fecK=514", "--fecT=15",
    ]
    for k, v in extra.items():
        a.append(f"--{k}={v}")
    return a


def run_one(args_tuple):
    model, topo, cli = args_tuple
    cmd = [NS3_BIN, "run", "gpu-cluster-sim " + " ".join(cli)]
    t0 = time.time()
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                start_new_session=True, text=True)
        try:
            stdout, _ = proc.communicate(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL); proc.wait()
            return model, topo, -1.0, 0.0, "timeout"
        sim = -1.0
        for line in stdout.splitlines():
            if line.startswith("simTimeUs="):
                sim = float(line.split("=")[1]); break
        return model, topo, sim, time.time() - t0, ("ok" if sim > 0 else "no-result")
    except Exception as e:
        return model, topo, -1.0, time.time() - t0, f"exc:{e}"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    tasks = []
    for model in MODELS:
        cfg = trace_for(model)
        if not os.path.exists(cfg):
            ok, msg = convert_trace(model)
            if not ok:
                print(f"[skip] {model}: {msg}"); continue
            print(f"[convert] {model} -> {msg}")
        for topo in TOPOLOGIES:
            if not TOPO_MAP[topo][2]:
                continue
            tasks.append((model, topo, build_cli(model, topo)))
    print(f"[F5] {len(tasks)} runs ({len(MODELS)} models x 6 topos), workers={MAX_WORKERS}")

    out_csv = f"{OUT_DIR}/e2e_summary.csv"
    done = set()
    if os.path.exists(out_csv):
        for r in csv.DictReader(open(out_csv)):
            if r["status"] == "ok":
                done.add((r["model"], r["topology"]))
    tasks = [t for t in tasks if (t[0], t[1]) not in done]
    print(f"[F5] remaining: {len(tasks)}")

    write_header = not os.path.exists(out_csv)
    out_f = open(out_csv, "a", newline="")
    w = csv.DictWriter(out_f, fieldnames=["model", "topology", "sim_time_us",
                                          "wall_s", "status"])
    if write_header:
        w.writeheader()

    t0 = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(run_one, t): t for t in tasks}
        for fut in as_completed(futs):
            model, topo, sim, wall, status = fut.result()
            w.writerow({"model": model, "topology": topo, "sim_time_us": sim,
                        "wall_s": round(wall, 1), "status": status})
            out_f.flush()
            print(f"  {model:14s} {topo:16s} sim={sim:.1f}us  [{status}] "
                  f"({time.time()-t0:.0f}s elapsed)")
    out_f.close()
    print(f"[F5] done -> {out_csv}")


if __name__ == "__main__":
    main()
