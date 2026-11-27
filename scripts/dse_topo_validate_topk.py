#!/usr/bin/env python3
"""G3.5: validate the top-K topo×algo Pareto points in ns-3.

Picks K=20 cost-spread points from the cost×latency Pareto
(topo_retained_configs.csv), runs each as a SINGLE-SHOT allreduce in ns-3
(spec.to_ns3_cli() + --collective=allreduce --algorithm=<resolved_algo>
--dataSize=<msg_bytes>), 3 seeds, 5-min timeout, and compares the actual
sim latency to the G3.4 surrogate prediction.

Batch pattern reuses dse_run_stage3: Popen + start_new_session + os.killpg
(subprocess.run(shell=True,timeout) leaks orphan ns-3 procs).

Output: doc/paper/experiments/exp4_dse/topo_validated_topk.csv
"""
import csv, os, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
from topo_grammar import enumerate_128gpu_specs
import dse_topo_surrogate as sur
import dse_topo_pareto as tpp

REPO = "/share_data/zhuyu/ns-3.47"
RETAINED_CSV = f"{REPO}/doc/paper/experiments/exp4_dse/topo_retained_configs.csv"
OUT_CSV = f"{REPO}/doc/paper/experiments/exp4_dse/topo_validated_topk.csv"
NS3_BIN = f"{REPO}/ns3"
SEEDS = [1, 2, 3]
TIMEOUT_S = 300
MAX_WORKERS = 8
K = 20

# Common calibration (H200-like) + best-case reliability defaults, matching
# dse_config_to_ns3.config_to_cli.
COMMON_FLAGS = " ".join([
    "--latency=400",
    "--startupLL=15000", "--startupLL128=15000", "--startupSIMPLE=15000",
    "--llThreshold=8192", "--ll128Threshold=2097152",
    "--numLanes=18", "--sprayChunkSize=131072", "--forceProtocol=1",
    "--switchVoqDepth=10000", "--switchArbInterval=100",
    "--vcBufferSizeBytes=1048576",
    "--fecEnabled=true", "--fecN=544", "--fecK=514", "--fecT=15",
    "--llrEnabled=true", "--llrMode=gobackn", "--llrBufferSizeBytes=268435456",
    "--berIntraNodeElectrical=1e-15", "--berIntraRackElectrical=1e-15",
    "--berInterRackOptical=1e-15", "--berInterRackElectrical=1e-15",
])


def pick_topk(rows, k):
    """K evenly-index-spread points across the cost-sorted Pareto, so the
    expensive (switched-class) end is represented, not just the cheap end."""
    n = len(rows)
    if n <= k:
        return list(rows)
    idx = [round(i * (n - 1) / (k - 1)) for i in range(k)]
    return [rows[i] for i in idx]


def pick_switched_refs(all_rows):
    """Switched/NVSwitch reference points — OFF the cost×latency Pareto (direct-
    connect dominates them on cost at equal startup-bound latency) but needed to
    validate the surrogate on the NVSwitch/nvls/sharp regime the G3.4 fit was
    calibrated on. Looked up by (family, resolved_algo, msg_size)."""
    want = [
        ("switched", "tree", "4KB"), ("switched", "nvls", "1MB"),
        ("switched", "nvls", "256MB"), ("switched", "sharp", "256MB"),
        ("switched", "ring", "256MB"), ("nvl72", "tree", "4KB"),
        ("multiplane", "tree", "4KB"),
    ]
    by_key = {(r["family"], r["resolved_algo"], r["msg_size"]): r for r in all_rows}
    return [by_key[k] for k in want if k in by_key]


def build_cli(spec, algo, msg_bytes, seed):
    args = spec.to_ns3_cli() + [
        f"--collective=allreduce", f"--algorithm={algo}",
        f"--dataSize={msg_bytes}", f"--RngRun={seed}",
    ]
    return " ".join(args) + " " + COMMON_FLAGS


def run_one(task):
    config_id, cli, seed = task
    t0 = time.time()
    try:
        proc = subprocess.Popen(
            [NS3_BIN, "run", f"gpu-cluster-sim {cli}"],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=True, text=True)
        try:
            stdout, _ = proc.communicate(timeout=TIMEOUT_S)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait()
            return config_id, seed, -1.0, time.time() - t0, "timeout"
        sim = -1.0
        for line in stdout.splitlines():
            if line.startswith("simTimeUs="):
                sim = float(line.split("=")[1])
                break
        status = "ok" if sim > 0 else "noparse"
        return config_id, seed, sim, time.time() - t0, status
    except Exception as e:
        return config_id, seed, -1.0, time.time() - t0, f"err:{type(e).__name__}"


def main():
    retained = list(csv.DictReader(open(RETAINED_CSV)))
    top = pick_topk(retained, K)
    # Also validate switched/NVSwitch reference points (off the cost-Pareto but
    # central to the NVSwitch/SHARP story). Pulled from the full enumeration.
    enum_csv = RETAINED_CSV.replace("topo_retained_configs.csv",
                                    "topo_search_enumeration.csv")
    refs = pick_switched_refs(list(csv.DictReader(open(enum_csv))))
    top += refs
    print(f"Validating {len(top)} configs: {len(retained)} Pareto-spread "
          f"+ {len(refs)} switched refs")

    # Map spec_id -> TopoSpec (re-enumerate to get the to_ns3_cli builder).
    spec_map = {s.spec_id: s for s in enumerate_128gpu_specs(128)}

    tasks = []
    skipped = 0
    done = set()
    if os.path.exists(OUT_CSV):
        for r in csv.DictReader(open(OUT_CSV)):
            done.add((r["config_id"], int(r["seed"])))
    for r in top:
        spec = spec_map.get(r["spec_id"])
        if spec is None:
            print(f"  SKIP {r['config_id']}: spec_id not in grammar")
            continue
        algo = r["resolved_algo"]
        msg_bytes = int(r["msg_bytes"])
        for seed in SEEDS:
            if (r["config_id"], seed) in done:
                skipped += 1
                continue
            cli = build_cli(spec, algo, msg_bytes, seed)
            tasks.append((r["config_id"], cli, seed))
    print(f"Total ns-3 runs: {len(tasks)}  (skipped {skipped} already-done)")
    if not tasks:
        print("All runs complete — reporting only.")
    print(f"Max workers: {MAX_WORKERS}  Timeout: {TIMEOUT_S}s/run")

    fields = ["config_id", "spec_id", "family", "topology", "link_tech",
              "resolved_algo", "msg_size", "seed", "predicted_us", "actual_us",
              "wall_time_s", "status"]
    cfg_lookup = {r["config_id"]: r for r in top}
    out_f = open(OUT_CSV, "a" if os.path.exists(OUT_CSV) else "w", newline="")
    w = csv.DictWriter(out_f, fieldnames=fields)
    if not os.path.exists(OUT_CSV) or out_f.tell() == 0:
        w.writeheader()

    t0 = time.time()
    completed = failed = 0
    if tasks:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futures = {ex.submit(run_one, t): t for t in tasks}
            for fut in as_completed(futures):
                config_id, seed, sim, wall, status = fut.result()
                r = cfg_lookup.get(config_id, {})
                w.writerow({
                    "config_id": config_id, "spec_id": r.get("spec_id", ""),
                    "family": r.get("family", ""), "topology": r.get("topology", ""),
                    "link_tech": r.get("link_tech", ""),
                    "resolved_algo": r.get("resolved_algo", ""),
                    "msg_size": r.get("msg_size", ""), "seed": seed,
                    "predicted_us": r.get("latency_us", ""),
                    "actual_us": round(sim, 2) if sim > 0 else -1,
                    "wall_time_s": round(wall, 2), "status": status,
                })
                out_f.flush()
                completed += 1
                if status != "ok":
                    failed += 1
                if completed % 10 == 0 or completed == len(tasks):
                    el = time.time() - t0
                    rate = completed / el if el else 1
                    eta = (len(tasks) - completed) / rate
                    print(f"  [{completed}/{len(tasks)}] {el:.0f}s, ETA {eta:.0f}s, "
                          f"{failed} non-ok")
    out_f.close()
    if tasks:
        print(f"\nDone: {completed} runs, {failed} non-ok in {time.time()-t0:.0f}s")
    print(f"Results: {OUT_CSV}")

    # MAPE on ok runs, stratified by message-size regime. The G3.4 surrogate
    # was calibrated on TRACE e2e (small decode messages: 4KB-1MB ARs). 4KB is
    # the in-domain startup-bound regime; 256MB is a bandwidth-bound EXTRAPOLATION
    # (no calibration point there), and single-shot large-message injectors
    # short-circuit (tree returns startup-only; sparse-ring under-serializes),
    # so 256MB MAPE is reported separately as out-of-domain, not as a pass/fail.
    by_cfg = {}
    for r in csv.DictReader(open(OUT_CSV)):
        if r["status"] != "ok":
            continue
        by_cfg.setdefault(r["config_id"], []).append(
            (float(r["predicted_us"]), float(r["actual_us"]),
             r.get("msg_size", "")))
    print(f"\n{'config_id':28s} {'size':6s} {'pred_us':>9s} {'act_us':>9s} "
          f"{'ape%':>8s}")
    by_size = {}
    for cid, pts in sorted(by_cfg.items()):
        size = pts[0][2]
        pred = sorted(p[0] for p in pts)[len(pts) // 2]
        act = sorted(p[1] for p in pts)[len(pts) // 2]
        ape = abs(pred - act) / act * 100
        by_size.setdefault(size, []).append(ape)
        print(f"{cid:28s} {size:6s} {pred:9.1f} {act:9.1f} {ape:8.2f}")
    print()
    overall = []
    for size, apes in sorted(by_size.items()):
        m = sum(apes) / len(apes)
        overall += apes
        tag = ("PASS" if (size in ("4KB",) and m < 30) else
               "out-of-domain" if size == "256MB" else
               ("PASS" if m < 30 else "FAIL"))
        print(f"MAPE({size}) = {m:.2f}%  [{tag}]  over {len(apes)} configs")
    if overall:
        print(f"\nMAPE(overall) = {sum(overall)/len(overall):.2f}% "
              f"over {len(overall)} configs")


if __name__ == "__main__":
    main()
