#!/usr/bin/env python3
"""DSE Phase D1: Translate a DSE config row to ns-3 CLI args.

Input:  sampled_500_configs.csv (or any config row with the same schema)
Output: per-config ns-3 CLI argument string + feasibility flag

Topology mapping (DSE → ns-3):
  3d_torus        → topology=torus, algorithm=ring  (INFEASIBLE at N>8: forwarding deadlock)
  hypercube       → topology=hypercube, algorithm=ring
  hier_2level     → topology=leafspine, algorithm=tree
  hier_3level     → topology=3levelhierarchical, algorithm=tree
  fat_tree_k8     → topology=fattree, algorithm=tree, fattreeRadix=8
  dragonfly_plus  → topology=dragonflyplus, algorithm=tree
  leaf_spine      → topology=leafspine, algorithm=tree
  multi_plane     → topology=multiplane, algorithm=ring
  fullmesh_clos   → topology=2dfullmeshclos, algorithm=tree (INFEASIBLE: stalls)

Link tech mapping (DSE → ns-3 fabricType + bandwidth):
  direct_electrical → NVLink, 100 Gbps per link
  direct_optical    → NVLink, 200 Gbps per link (treat as NVLink optical)
  roce_optical      → RoCE, 400 Gbps
  ici_electrical    → ICI, 100 Gbps
  xccl_optical      → NVLink (XCCL over NVLink optical), 600 Gbps

Reliability policy mapping (DSE → ns-3 FEC/LLR/BER):
  no_fec_no_retry   → fecEnabled=false, llrEnabled=false, ber=<ber_vec>
  fec_only          → fecEnabled=true (RS 544/514/15), llrEnabled=false
  fec_llr_retry     → fecEnabled=true, llrEnabled=true, llrBufferSize=<llr_buf_mb>
  retry_only        → fecEnabled=false, llrEnabled=true (GBN), llrBufferSize=<llr_buf_mb>

VC buffer mapping: --vcBufferSizeBytes=<vc_buf_kb*1024>
LLR buffer mapping: --llrBufferSizeBytes=<llr_buf_mb*1024*1024>
"""
from pathlib import Path
import csv, json, math, os, sys

NUM_GPUS = 128

# DSE topology → (ns-3 topology, algorithm, feasible_at_128, extra_params_fn)
def torus_params(topo, N):
    # 3d_torus: pick dimensions that multiply to N
    # For N=128: 4x4x8
    if N == 128: return {"torusDimX": 4, "torusDimY": 4, "torusDimZ": 8}
    if N == 64:  return {"torusDimX": 4, "torusDimY": 4, "torusDimZ": 4}
    if N == 32:  return {"torusDimX": 4, "torusDimY": 4, "torusDimZ": 2}
    if N == 16:  return {"torusDimX": 4, "torusDimY": 2, "torusDimZ": 2}
    if N == 8:   return {"torusDimX": 2, "torusDimY": 2, "torusDimZ": 2}
    return {"torusDimX": 4, "torusDimY": 4, "torusDimZ": N//16}

def hypercube_params(topo, N):
    dims = int(math.log2(N))
    return {"hypercubeDims": dims}

def leafspine_params(topo, N):
    # hier_2level and leaf_spine both use leafspine topology
    # For N=128: 8 leaf, 8 spine, linksPerGpu=8
    if N == 128: return {"leafSwitches": 8, "spineSwitches": 8, "linksPerGpu": 8}
    if N == 64:  return {"leafSwitches": 8, "spineSwitches": 4, "linksPerGpu": 8}
    if N == 32:  return {"leafSwitches": 4, "spineSwitches": 4, "linksPerGpu": 4}
    if N == 16:  return {"leafSwitches": 4, "spineSwitches": 2, "linksPerGpu": 4}
    if N == 8:   return {"leafSwitches": 2, "spineSwitches": 2, "linksPerGpu": 2}
    return {"leafSwitches": 8, "spineSwitches": 8, "linksPerGpu": 8}

def hier3_params(topo, N):
    base = leafspine_params(topo, N)
    if N == 128: base.update({"hier3MidSwitches": 4})
    elif N == 64: base.update({"hier3MidSwitches": 4})
    else: base.update({"hier3MidSwitches": 2})
    return base

def fattree_params(topo, N):
    # fat_tree_k8: radix=8 means k=8, supports k^3/8 = 64... actually k-ary fat tree supports k^3/4 ports
    # For N=128 with radix=8: 8-ary fat tree supports 8^3/4 = 128 endpoints ✓
    return {"fattreeRadix": 8}

def dragonfly_params(topo, N):
    # dragonfly_plus: 8 groups × 1 router = 8 leaf switches for N=128 (16 GPU/group)
    if N == 128: return {"dflyGroups": 8, "dflyRoutersPerGroup": 1, "linksPerGpu": 8}
    if N == 64:  return {"dflyGroups": 4, "dflyRoutersPerGroup": 1, "linksPerGpu": 4}
    if N == 32:  return {"dflyGroups": 4, "dflyRoutersPerGroup": 1, "linksPerGpu": 2}
    if N == 16:  return {"dflyGroups": 2, "dflyRoutersPerGroup": 1, "linksPerGpu": 2}
    if N == 8:   return {"dflyGroups": 2, "dflyRoutersPerGroup": 1, "linksPerGpu": 1}
    return {"dflyGroups": 8, "dflyRoutersPerGroup": 1, "linksPerGpu": 8}

def multiplane_params(topo, N):
    if N == 128: return {"multiPlaneCount": 4, "linksPerGpu": 8}
    if N == 64:  return {"multiPlaneCount": 4, "linksPerGpu": 4}
    return {"multiPlaneCount": 4, "linksPerGpu": 2}

def fullmesh_clos_params(topo, N):
    if N == 128: return {"numRacks": 8, "rackRows": 4, "rackCols": 4}
    return {"numRacks": 4, "rackRows": 2, "rackCols": 2}

TOPO_MAP = {
    "3d_torus":       ("torus",              "ring", False, torus_params),        # INFEASIBLE at 128
    "hypercube":      ("hypercube",          "ring", True,  hypercube_params),
    "hier_2level":    ("leafspine",          "tree", True,  leafspine_params),
    "hier_3level":    ("3levelhierarchical", "tree", True,  hier3_params),
    "fat_tree_k8":    ("fattree",            "tree", True,  fattree_params),
    "dragonfly_plus": ("dragonflyplus",      "tree", True,  dragonfly_params),
    "leaf_spine":     ("leafspine",          "tree", True,  leafspine_params),
    "multi_plane":    ("multiplane",         "ring", True,  multiplane_params),
    "fullmesh_clos":  ("2dfullmeshclos",     "tree", False, fullmesh_clos_params), # INFEASIBLE: stalls
}

LINK_TECH_MAP = {
    "direct_electrical": {"fabric": "NVLink", "bw_gbps": 100, "link_data_rate": 100},
    "direct_optical":    {"fabric": "NVLink", "bw_gbps": 200, "link_data_rate": 200},
    "roce_optical":      {"fabric": "RoCE",   "bw_gbps": 400, "link_data_rate": 400},
    "ici_electrical":    {"fabric": "ICI",    "bw_gbps": 100, "link_data_rate": 100},
    "xccl_optical":      {"fabric": "NVLink", "bw_gbps": 600, "link_data_rate": 600},
}

# RS(544,514,15) FEC parameters
FEC_N, FEC_K, FEC_T = 544, 514, 15

REL_POLICY_MAP = {
    "no_fec_no_retry": {"fec_enabled": False, "llr_enabled": False},
    "fec_only":        {"fec_enabled": True,  "llr_enabled": False},
    "fec_llr_retry":   {"fec_enabled": True,  "llr_enabled": True},
    "retry_only":      {"fec_enabled": False, "llr_enabled": True},
}


def config_to_cli(row, num_gpus=NUM_GPUS, data_size=256*1024*1024, rng_run=1, collective="allreduce", algorithm=None):
    """Translate a DSE config row to (feasible, cli_args_string, base_key).

    For pd_pct>0 configs, the CLI args correspond to the pd_pct=0 BASE config.
    The PD-split overhead is added analytically in post-processing (see
    dse_pd_split_overhead.py). The base_key identifies the unique ns-3 run
    that serves all 5 pd_pct variants of the same (topo, link_tech, vc, llr, rel, ber).

    algorithm: override the per-topology default from TOPO_MAP. Pass "auto" to
    let the C++ resolver pick per (topology, size, N), or a concrete algo
    ("ring"/"tree"/"nvls"/...) resolved by scripts/algo_selector.py for the
    topo×algo search. None keeps the TOPO_MAP default (preserves the 137,760
    config space's original algorithm assignment).
    """
    topo = row["topology"]
    link_tech = row["link_tech"]
    vc_buf_kb = int(row["vc_buf_kb"])
    llr_buf_mb = int(row["llr_buf_mb"])
    rel_policy = row["rel_policy"]
    pd_pct = int(row["pd_pct"])
    ber_intra_node = float(row["ber_intra_node"])
    ber_intra_rack = float(row["ber_intra_rack"])
    ber_inter_rack = float(row["ber_inter_rack"])

    if topo not in TOPO_MAP:
        return False, f"# unknown topology: {topo}", None
    if link_tech not in LINK_TECH_MAP:
        return False, f"# unknown link_tech: {link_tech}", None
    if rel_policy not in REL_POLICY_MAP:
        return False, f"# unknown rel_policy: {rel_policy}", None

    ns3_topo, topo_algorithm, feasible, extra_fn = TOPO_MAP[topo]
    lt = LINK_TECH_MAP[link_tech]
    rel = REL_POLICY_MAP[rel_policy]
    algorithm = topo_algorithm if algorithm is None else algorithm

    # Infeasibility checks
    if not feasible:
        return False, f"# infeasible: {topo} stalls at {num_gpus}-GPU", None

    # Base key: unique ns-3 run for this (topo, link_tech, vc, llr, rel, ber) — strips pd_pct
    base_key = f"{topo}_{link_tech}_vc{vc_buf_kb}_llr{llr_buf_mb}_{rel_policy}_ber{ber_intra_node}_{ber_intra_rack}_{ber_inter_rack}"

    # Build CLI args (for the pd_pct=0 base; PD-split overhead added in post-processing)
    args = []
    args.append(f"--numGpus={num_gpus}")
    args.append(f"--topology={ns3_topo}")
    args.append(f"--collective={collective}")
    args.append(f"--algorithm={algorithm}")
    args.append(f"--dataSize={data_size}")
    args.append(f"--RngRun={rng_run}")

    # Fabric type and bandwidth
    args.append(f"--fabricType={lt['fabric']}")
    args.append(f"--bandwidth={lt['bw_gbps']}")
    args.append(f"--linkDataRate={lt['link_data_rate']}")

    # Topology-specific params
    extra = extra_fn(topo, num_gpus)
    for k, v in extra.items():
        args.append(f"--{k}={v}")

    # Common calibration (H200-like)
    args.append("--latency=400")
    args.append("--startupLL=15000")
    args.append("--startupLL128=15000")
    args.append("--startupSIMPLE=15000")
    args.append("--llThreshold=8192")
    args.append("--ll128Threshold=2097152")
    args.append("--numLanes=18")
    args.append("--sprayChunkSize=131072")
    args.append("--forceProtocol=1")
    args.append("--switchVoqDepth=10000")
    args.append("--switchArbInterval=100")

    # VC buffer
    vc_buf_bytes = vc_buf_kb * 1024
    args.append(f"--vcBufferSizeBytes={vc_buf_bytes}")

    # BER vector
    args.append(f"--berIntraNodeElectrical={ber_intra_node}")
    args.append(f"--berIntraRackElectrical={ber_intra_rack}")
    # Determine if inter-rack is optical or electrical based on link_tech
    if "optical" in link_tech:
        args.append(f"--berInterRackOptical={ber_inter_rack}")
    else:
        args.append(f"--berInterRackElectrical={ber_inter_rack}")

    # FEC
    if rel["fec_enabled"]:
        args.append(f"--fecEnabled=true")
        args.append(f"--fecN={FEC_N}")
        args.append(f"--fecK={FEC_K}")
        args.append(f"--fecT={FEC_T}")
    else:
        args.append("--fecEnabled=false")

    # LLR
    if rel["llr_enabled"]:
        args.append("--llrEnabled=true")
        args.append("--llrMode=gobackn")
        llr_buf_bytes = llr_buf_mb * 1024 * 1024
        args.append(f"--llrBufferSizeBytes={llr_buf_bytes}")
    else:
        args.append("--llrEnabled=false")

    return True, " ".join(args), base_key


REPO_ROOT = Path(__file__).resolve().parents[1]

def main():
    in_csv = sys.argv[1] if len(sys.argv) > 1 else \
        str(REPO_ROOT / 'doc/paper/experiments/exp4_dse/sampled_500_configs.csv')
    out_csv = sys.argv[2] if len(sys.argv) > 2 else \
        str(REPO_ROOT / 'doc/paper/experiments/exp4_dse/ns3_cli_args.csv')
    out_base_csv = sys.argv[3] if len(sys.argv) > 3 else \
        str(REPO_ROOT / 'doc/paper/experiments/exp4_dse/ns3_base_runs.csv')

    rows = list(csv.DictReader(open(in_csv)))
    print(f"Loaded {len(rows)} configs from {in_csv}")

    feasible_count = 0
    infeasible_count = 0
    infeasible_reasons = {}
    base_runs = {}  # base_key → cli_args

    fields = ["config_id", "feasible", "base_key", "pd_pct", "cli_args", "reason"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            feasible, cli, base_key = config_to_cli(row)
            reason = ""
            if not feasible:
                reason = cli.lstrip("# ").strip()
                infeasible_count += 1
                if "stalls" in reason:
                    infeasible_reasons["stalls"] = infeasible_reasons.get("stalls", 0) + 1
                elif "unknown" in reason:
                    infeasible_reasons["unknown"] = infeasible_reasons.get("unknown", 0) + 1
            else:
                feasible_count += 1
                if base_key not in base_runs:
                    base_runs[base_key] = cli
            w.writerow({
                "config_id": row["config_id"],
                "feasible": feasible,
                "base_key": base_key or "",
                "pd_pct": row["pd_pct"],
                "cli_args": cli if feasible else "",
                "reason": reason,
            })

    # Write unique base runs
    base_fields = ["base_key", "cli_args"]
    with open(out_base_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=base_fields)
        w.writeheader()
        for bk, cli in base_runs.items():
            w.writerow({"base_key": bk, "cli_args": cli})

    print(f"\nFeasible configs:   {feasible_count}")
    print(f"Infeasible configs: {infeasible_count}")
    print(f"Unique ns-3 base runs (pd_pct stripped): {len(base_runs)}")
    print(f"\nInfeasibility breakdown:")
    for reason, count in sorted(infeasible_reasons.items()):
        print(f"  {reason}: {count}")

    # Topology breakdown of feasible
    feasible_topos = {}
    for row in rows:
        feasible, _, _ = config_to_cli(row)
        if feasible:
            t = row["topology"]
            feasible_topos[t] = feasible_topos.get(t, 0) + 1
    print(f"\nFeasible by topology:")
    for t, n in sorted(feasible_topos.items()):
        print(f"  {t:18s}: {n}")

    print(f"\nSaved per-config CLI mapping to {out_csv}")
    print(f"Saved {len(base_runs)} unique base runs to {out_base_csv}")


if __name__ == "__main__":
    main()
