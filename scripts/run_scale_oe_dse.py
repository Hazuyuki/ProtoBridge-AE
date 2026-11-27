#!/usr/bin/env python3
"""Phase S-v2: scale-aware topology x VC-buffer-size DSE (mixed O/E).

User-revised axes (vs Phase S):
  - Scale N in {128, 256, 512, 1024}: 4 scales. 1024 builds verified feasible
    for switched/fattree/hypercube/nvl72/multiplane + the generalized Clos
    families (leafspine/3levelhier/dragonflyplus, real A2A 357-1390us @1024);
    fullmesh (523k links @1024) is build-infeasible -> skipped at N>=512;
    mesh2d/ring A2A time out at 1024 (ring is genuinely O(N)-non-scalable).
  - Topology: 13 families (ring/fullmesh/hypercube/mesh2d/2dfullmesh/switched/
    nvl72/multiplane/fattree/leafspine/3levelhier/dragonflyplus/2dfullmeshclos).
    Phase S had 7; the 4 generalized Clos families (leafspine/3levelhier/
    dragonflyplus/2dfullmeshclos) now build at any N via parametric rebuild_at.
  - O/E: SINGLE mixed model = reach_gated (short reach -> copper/AEC
    electrical, long reach -> optical, by physical cable reach). NOT swept.
    O/E is a derived property of topology+placement; BER flags + transceiver
    cost + latency follow the per-link mix. (Phase S swept reach_gated vs
    all_optical; user asked for the physically-correct mixed model only.)
  - VC buffer size (vcBufferSizeBytes): swept directly across a geometric
    series. Credits are a DERIVED consequence, NOT a separate knob:
      credits = vcBufferSizeBytes / sprayChunkSize   (gpu-cluster-sim.cc:1195)
    This honors "vc credits totally decided by buffersize." Phase S swept 3
    discrete credit LABELS; now the physical buffer is the swept knob and the
    derived credit count is exposed in the CSV.

Decode e2e (the TGS denominator) = (AllReduce_one + 2 x AllToAll_one) x layers
x 128  (attention AR + MoE expert dispatch+combine per token; x128 tokens).
Per-rank sizes (glm-5.2 arch, seq=1 decode):
  AllReduce per-rank  = 2 x batch x hidden x dtype        (TP partial, full-size)
  AllToAll per-pair   = 2 x batch x hidden x dtype / N    (each rank -> N peers)

AllReduce is BANDWIDTH-bound -> use the G3.4 surrogate (0.17% MAPE, topology-
aware via spec.bisection_bw + select_algorithm; large AR deadlocks/times-out
ns-3 at scale, validated in G4). AllToAll is buffer+topology-dependent AND
small per-pair (real ns-3 fast at scale for the Clos/switched families) -> run
REAL ns-3 (the buffer/credit axis bites here: tight buffer throttles flow
control 2x; NVLS multicast bypasses credits -> nvl72 buffer-invariant).

Stuck-sim guard: 2dfullmeshclos (and occasionally 2dfullmesh at large N) build
but their A2A never terminates (sim hits the 1-hour sim-time cap, returns
simTimeUs=3.6e9). A real single-A2A is <10ms; any simTimeUs >= STUCK_CAP is a
non-terminating sim -> status="stuck", filtered out of the Pareto (NOT trusted
as a real latency).

Metrics (3-metric e-Pareto):
  interactivity_us = P_prefill (surrogate @ N) + KV (bisection @ N) + distance
  tgs_tok_s        = replicas x batch x 128 / (D_decode_e2e_us/1e6)
  cost_usd         = scale_cost(spec_at_N, physics, voq, vc_buf)

Real ns-3 per (N, topo, buffer, batch): 1 AllToAll only (buffer-swept). Ring
A2A @ large N times out (ring is genuinely non-scalable -> surrogate fallback,
documented). The G4 base latency=400 is kept (switch serdes dominates physical
propagation; O/E distance enters analytically + via BER flags + cost).
"""
import csv, json, os, signal, subprocess, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, f"{REPO}/scripts")
from topo_grammar import parametric_specs, LINK_TECH_MAP
import run_pdsplit_longctx_sweep as G4
from scale_placement import compute_physics, scale_cost

NS3_BIN = f"{REPO}/ns3"
# Call the BUILT native binary directly instead of going through the `./ns3 run`
# wrapper. The wrapper runs `cmake --build -j127` on EVERY run invocation to
# check staleness; with MAX_WORKERS=48 concurrent subsims that spawned 48
# concurrent cmake builds thrashing the box (load ~180, only ~2 actual sims
# progressing) -- R-S17. The binary is built once per source change; once it is
# current (mtime > every source) direct invocation is equivalent (the wrapper
# passes the CLI through unchanged) and skips the rebuild entirely. Falls back
# to the wrapper if the binary is missing (build not done yet).
NS3_NATIVE = f"{REPO}/build/scratch/ns3.47-gpu-cluster-sim"
_NS3_CMD_BASE = ([NS3_NATIVE] if os.path.exists(NS3_NATIVE) else
                 [NS3_BIN, "run", "gpu-cluster-sim"])


def _ns3_cmd(cli):
    """Wrap the cli for the chosen backend: native binary takes separate argv;
    the wrapper takes `gpu-cluster-sim <args>` as one token (original form)."""
    if _NS3_CMD_BASE[0] == NS3_NATIVE:
        return _NS3_CMD_BASE + cli
    return [NS3_BIN, "run", "gpu-cluster-sim " + " ".join(cli)]


def _pdeath_preexec():
    """Ask the kernel to SIGKILL this child if its parent (the pool worker)
    dies. Prevents the cross-session ns-3 orphan leak (R-S17): subsims run in
    their own session (start_new_session=True) so a SIGKILL of the runner/pool
    worker would otherwise reparent them to init and leave them pegging CPU
    indefinitely (563 such procs accumulated across prior sessions, starving
    the box and stalling the qwen3 sweep). PR_SET_PDEATHSIG survives across
    exec, so it covers both the `ns3` wrapper and the native binary it execs."""
    try:
        import ctypes
        libc = ctypes.CDLL("libc.so.6")
        libc.prctl(1, signal.SIGKILL, 0, 0, 0)   # PR_SET_PDEATHSIG = 1
    except Exception:
        pass


def _watchdog(proc, timeout):
    """Hard-kill the ns3 process group after `timeout` wall-clock seconds,
    INDEPENDENT of communicate()'s internal select-timer. The qwen3 @1m sweep
    hung at [3904/7920] for 15+ min with workers in S state: ns3 at large N
    fills the 64KiB stderr PIPE buffer and blocks on write, and
    communicate(timeout=)'s select-loop does not fire TimeoutExpired while the
    child is alive-but-blocked-on-write (the deadline check only runs on pipe
    read-readiness). This daemon-thread timer guarantees termination at TIMEOUT_S
    wall-clock no matter what state the child is in. Cancel it if communicate
    returns first."""
    import threading
    def _fire():
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except (ProcessLookupError, OSError):
            pass
    t = threading.Timer(timeout, _fire)
    t.daemon = True
    t.start()
    return t


OUT_DIR = f"{REPO}/configs/results/scale_oe_dse"
TIMEOUT_S = 150  # A2A at 1024 (Clos/switched) completes in <25s; ring/mesh timeout
STUCK_CAP = 1e7   # >=10s sim-time = non-terminating sim (real A2A <10ms)
SPRAY_CHUNK = 131072   # credits = vcBufferSizeBytes / this
MAX_WORKERS = 48   # 128 cores available; ns-3 subsims are single-threaded
SMOKE_TIMEOUT_S = 90   # build-feasibility probe: @1024 node build alone >30s;
                       # tiny A2A completes in <25s once built (prior S-v2)
SMOKE_SIZE = 8192   # 8KiB A2A for the build-feasibility probe
DECODE_TOKENS = 128
DTYPE = 2
AR_PER_LAYER = 2
LAYERS_GLM52 = 78      # glm-5.2 num_hidden_layers (fallback if config differs)

SCALES = [128, 256, 512, 1024]
OE_POLICY = "reach_gated"   # single mixed O/E model (short->E, long->O)
# VC buffer size sweep (bytes). credits = buf / SPRAY_CHUNK, exposed in CSV.
#   4MB->32, 32MB->256, 64MB->512, 128MB->1024, 256MB->2048, 1GB->8192 credits.
# Mid-range 64M/128M complete fine @1024 (credits 512/1024 << the 8192-credit
# timeout threshold) -> denser cost-axis tiers, especially at scale.
VC_BUFFER_BYTES = {
    "buf4M":   4 * 1024 * 1024,
    "buf32M":  32 * 1024 * 1024,
    "buf64M":  64 * 1024 * 1024,
    "buf128M": 128 * 1024 * 1024,
    "buf256M": 256 * 1024 * 1024,
    "buf1G":   1024 * 1024 * 1024,
}
# fullmesh link count = N*(N-1)/2; at N>=512 this exceeds practical ns-3 build
# capacity (523k+ links -> build OOM/hang). Skip with a documented guard.
FULLMESH_SKIP_AT = 512
BATCHES = [1, 8, 32, 128, 256, 512, 1024]   # TGS batch axis (interactivity fixed at b1)


def arch_of(model):
    a = G4.load_arch(model)
    a.setdefault("layers", LAYERS_GLM52)
    return a


def build_collective_cli(spec_at_N, N, collective, data_size, vc_label,
                         algorithm="ring"):
    """ns-3 CLI for an in-fabric collective at numGpus=N (internal generation,
    no trace). O/E is the fixed reach_gated mixed model -> BER flags; vc ->
    vcBufferSizeBytes (credits derived in-sim as buf/sprayChunkSize)."""
    from scale_placement import compute_physics
    phys = compute_physics(spec_at_N, OE_POLICY)
    berf = phys.ns3_ber_flags()
    cli = list(spec_at_N.to_ns3_cli(N)) + [
        f"--collective={collective}", f"--dataSize={int(data_size)}",
        f"--algorithm={algorithm}", "--RngRun=1", "--latency=400",
        "--startupLL=15000", "--startupLL128=15000", "--startupSIMPLE=15000",
        "--startupNVLS=23000", "--llThreshold=8192", "--ll128Threshold=2097152",
        "--numLanes=18", f"--sprayChunkSize={SPRAY_CHUNK}", "--forceProtocol=1",
        "--switchVoqDepth=10000", "--switchArbInterval=100",
        f"--vcBufferSizeBytes={VC_BUFFER_BYTES[vc_label]}",
        "--llrEnabled=0", "--fecEnabled=true",
        f"--berIntraNodeElectrical={berf['berIntraNodeElectrical']}",
        f"--berIntraRackElectrical={berf['berIntraRackElectrical']}",
        f"--berInterRackOptical={berf['berInterRackOptical']}",
        "--fecN=544", "--fecK=514", "--fecT=15",
    ]
    return cli


def run_one(task):
    label, cli = task
    cmd = _ns3_cmd(cli)
    try:
        # stderr=DEVNULL: ns3 logs to stderr voluminously at large N; a 64KiB
        # PIPE fills and the child blocks on write, which deadlocks
        # communicate(timeout=). We only need the `simTimeUs=` line from stdout.
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                start_new_session=True, preexec_fn=_pdeath_preexec,
                                text=True)
        wd = _watchdog(proc, TIMEOUT_S)   # hard-kill at TIMEOUT_S wall-clock
        stdout = proc.communicate()[0]    # no timeout arg: watchdog guarantees exit
        wd.cancel()
        proc.wait()
        sim = -1.0
        for line in stdout.splitlines():
            if line.startswith("simTimeUs="):
                sim = float(line.split("=")[1]); break
        if sim > 0:
            # Stuck-sim guard: a real single-A2A is <10ms; >=STUCK_CAP means the
            # sim never terminated (hit the 1-hour sim-time cap, returns 3.6e9).
            if sim >= STUCK_CAP:
                return label, -1.0, "stuck"
            return label, sim, "ok"
        rc = proc.returncode
        if rc == -9:           # SIGKILL from the watchdog -> genuine hang/timeout
            return label, -1.0, "timeout"
        return label, -1.0, (f"sig{-rc}" if rc < 0 else f"rc{rc}")
    except Exception as e:
        return label, -1.0, f"exc:{e}"


def smoke_one(task):
    """Build-feasibility + non-terminating probe: tiny A2A, short timeout.
    Returns True if the spec BUILDS and a tiny A2A terminates (status ok).
    Stuck/build-fail specs (e.g. 2dfullmeshclos A2A never terminates) are
    rejected here cheaply so the real buffer x batch sweep only runs on
    viable specs."""
    label, cli = task
    cmd = _ns3_cmd(cli)
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                start_new_session=True, preexec_fn=_pdeath_preexec,
                                text=True)
        wd = _watchdog(proc, SMOKE_TIMEOUT_S)
        stdout = proc.communicate()[0]
        wd.cancel()
        proc.wait()
        for line in stdout.splitlines():
            if line.startswith("simTimeUs="):
                sim = float(line.split("=")[1])
                return label, 0 < sim < STUCK_CAP
        return label, False
    except Exception:
        return label, False


def surrogate_prefill_us(spec_at_N, arch, ctx, batch):
    """Prefill AllReduce latency at scale N via the G3.4 surrogate (large AR
    deadlocks ns-3; G4 established this). Per-rank AR scales with batch x seq."""
    seq = G4.CONTEXTS[ctx]
    hidden = arch["hidden"]
    phases = [{"collective": "allreduce",
               "data_size": AR_PER_LAYER * batch * seq * hidden * DTYPE}]
    return G4.surrogate_pool_us(spec_at_N, phases, spec_at_N.N)


def surrogate_ar_us(spec_at_N, arch, batch):
    """Decode AllReduce (seq=1) latency at scale N via the G3.4 surrogate.
    Topology-aware (spec.bisection_bw + select_algorithm); bandwidth-bound."""
    hidden = arch["hidden"]
    phases = [{"collective": "allreduce",
               "data_size": AR_PER_LAYER * batch * hidden * DTYPE}]
    return G4.surrogate_pool_us(spec_at_N, phases, spec_at_N.N)


def compute_point(model, arch, ctx, N, family, spec_at_N, phys, vc_label,
                  batch, a2a_one, a2a_st):
    """Assemble the 3 metrics for one (N, family, buffer, batch) point.
    AR via surrogate (bandwidth-bound); A2A via real ns-3 (buffer-dependent).
    Credits are derived from the swept buffer size: credits = buf/sprayChunk."""
    layers = arch["layers"]
    vc_bytes = VC_BUFFER_BYTES[vc_label]
    vc_credits = vc_bytes // SPRAY_CHUNK
    # AR via surrogate (topology-dependent, bandwidth-bound)
    ar_one = surrogate_ar_us(spec_at_N, arch, batch)
    ar_status = "surrogate"
    # A2A: real ns-3 if it converged, else surrogate fallback (bisection-bound)
    if a2a_st == "ok" and a2a_one > 0:
        a2a_us, a2a_status = a2a_one, "real"
    else:
        bis = max(spec_at_N.bisection_bw_gbps,
                  LINK_TECH_MAP[spec_at_N.link_tech]["bw_gbps"])
        a2a_bytes = (AR_PER_LAYER * batch * arch["hidden"] * DTYPE // N) * spec_at_N.N
        a2a_us = a2a_bytes / (bis * 1e9 / 8) * 1e6
        a2a_status = f"surrogate-fallback({a2a_st})"
    D_decode_e2e = (ar_one + 2 * a2a_us) * layers * DECODE_TOKENS
    # distance term on decode: hop x mean_latency, per step, x layers x tokens
    D_decode_e2e += spec_at_N.hop_count * phys.mean_latency_ns / 1e3 * layers * DECODE_TOKENS

    replicas = max(1, N // 128)
    tgs = replicas * batch * DECODE_TOKENS / (D_decode_e2e / 1e6)

    # interactivity (TTFT @ batch=1, latency-visible): prefill + KV + distance
    P_prefill = surrogate_prefill_us(spec_at_N, arch, ctx, 1) * layers
    kv_total = arch["kv_per_token"] * G4.CONTEXTS[ctx]
    bis = max(spec_at_N.bisection_bw_gbps,
              LINK_TECH_MAP[spec_at_N.link_tech]["bw_gbps"])
    KV_us = kv_total / (bis * 1e9 / 8) * 1e6
    P_prefill += spec_at_N.hop_count * phys.mean_latency_ns / 1e3
    KV_us += spec_at_N.hop_count * phys.mean_latency_ns / 1e3
    interactivity = P_prefill + KV_us

    cost = scale_cost(spec_at_N, phys, voq_depth=10000, vc_buf_bytes=vc_bytes)
    return {
        "model": model, "N": N, "family": family, "spec_id": spec_at_N.spec_id,
        "oe": phys.policy, "vc_buffer": vc_label, "vc_buf_bytes": vc_bytes,
        "vc_credits": vc_credits, "context": ctx, "batch": batch,
        "replicas": replicas, "latency_ns": phys.ns3_latency_ns(),
        "opt_fraction": round(phys.optical_fraction, 3),
        "num_racks": phys.num_racks, "num_rows": phys.num_rows,
        "ar_one_us": round(ar_one, 2), "ar_status": ar_status,
        "a2a_one_us": round(a2a_us, 2), "a2a_status": a2a_status,
        "d_decode_us": round(D_decode_e2e, 1),
        "interactivity_us": round(interactivity, 1),
        "tgs_tok_s": round(tgs, 1), "cost_usd": round(cost["total"], 0),
        "switch_cost": round(cost["switch_cost"], 0),
        "link_cost": round(cost["link_cost"], 0),
        "voq_buf_cost": round(cost["voq_buf_cost"], 0),
        "status": "ok",
    }


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--model", default="glm-5.2")
    ap.add_argument("--ctx", default="1m")
    args = ap.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    arch = arch_of(args.model)
    hidden = arch["hidden"]

    if args.smoke:
        scales = [128, 1024]; vcs = ["buf4M", "buf1G"]; batches = [512]
    else:
        scales = SCALES
        vcs = list(VC_BUFFER_BYTES); batches = BATCHES

    # ---- Phase 1: build-feasibility smoke probe (tiny A2A) per (N, spec) ----
    # Parametric enumeration yields ~47-51 variants/scale; many are buildable,
    # some (2dfullmeshclos, fattree-wrong-radix, dragonfly lpg mismatch) are not.
    # Probe cheaply so the real buffer x batch sweep only runs on viable specs.
    # Skip re-smoking specs already known-viable from a prior CSV (real-A2A row
    # exists -> it built and terminated). @1024 node build alone >30s, so the
    # smoke timeout must be generous (SMOKE_TIMEOUT_S=90) for large N.
    out_csv = f"{OUT_DIR}/scale_oe_dse_sweep.csv"
    prior_viable = set()
    if os.path.exists(out_csv) and not args.smoke:
        for r in csv.DictReader(open(out_csv)):
            if r.get("a2a_status") == "real":
                prior_viable.add((int(r["N"]), r["spec_id"]))
    smoke_tasks = {}
    skipped_smoke = 0
    viable = set(prior_viable)   # start from already-known-viable (CSV real rows)
    for N in scales:
        for spec in parametric_specs(N):
            if spec.family == "fullmesh" and N >= FULLMESH_SKIP_AT:
                continue   # O(N^2) links -> build OOM/hang
            key = (N, spec.spec_id)
            if key in prior_viable:
                skipped_smoke += 1; continue
            smoke_tasks[key] = ("smoke", build_collective_cli(
                spec, N, "alltoall", SMOKE_SIZE, "buf4M", "auto"))
    print(f"[S-v2] smoke-probing {len(smoke_tasks)} (N,spec) variants for buildability "
          f"({skipped_smoke} already-viable skipped)")
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(smoke_one, t): k for k, t in smoke_tasks.items()}
        for fut in as_completed(futs):
            k = futs[fut]
            label, ok = fut.result()
            if ok:
                viable.add(k)
            n = len([f for f in futs if f.done()])
            if n % 16 == 0 or n == len(futs):
                print(f"  smoke {n}/{len(futs)} viable={len(viable)} "
                      f"({time.time()-t0:.0f}s)")
    print(f"[S-v2] {len(viable)}/{len(smoke_tasks)} variants build+terminate; "
          f"{time.time()-t0:.0f}s")

    # ---- Phase 2: real A2A subsims (buffer x batch) on viable specs only ----
    subsim_tasks = {}
    points = []
    for N in scales:
        for spec in parametric_specs(N):
            if (N, spec.spec_id) not in viable:
                continue
            if spec.family == "fullmesh" and N >= FULLMESH_SKIP_AT:
                continue
            phys = compute_physics(spec, OE_POLICY)
            for vc in vcs:
                for batch in batches:
                    a2a_lbl = f"A2A|{spec.spec_id}|N{N}|{OE_POLICY}|{vc}|b{batch}"
                    sz = AR_PER_LAYER * batch * hidden * DTYPE // N
                    subsim_tasks[a2a_lbl] = build_collective_cli(
                        spec, N, "alltoall", sz, vc, "auto")
                    points.append((N, spec, OE_POLICY, vc, batch))

    print(f"[S-v2] {len(points)} points; {len(subsim_tasks)} ns-3 A2A subsims "
          f"(AR via surrogate; O/E fixed reach_gated)")

    # resume
    done = {}
    if os.path.exists(out_csv) and not args.smoke:
        for r in csv.DictReader(open(out_csv)):
            if r.get("a2a_status") == "real" and r.get("a2a_one_us"):
                lbl = f"A2A|{r['spec_id']}|N{r['N']}|{r['oe']}|{r['vc_buffer']}|b{r['batch']}"
                done[lbl] = (float(r["a2a_one_us"]), "ok")
    if args.smoke and os.path.exists(out_csv):
        os.remove(out_csv)
    todo = {l: c for l, c in subsim_tasks.items() if l not in done}
    print(f"[S-v2] {len(todo)} A2A subsims remaining ({len(done)} restored)")
    results = dict(done)
    t0 = time.time()
    rl = [(l, c) for l, c in todo.items()]
    if rl:
        with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
            futs = {ex.submit(run_one, t): t for t in rl}
            for fut in as_completed(futs):
                lbl, sim, status = fut.result()
                results[lbl] = (sim, status)
                tag = f"{sim:.1f}us" if status == "ok" else status
                print(f"  [{lbl}] {tag} ({time.time()-t0:.0f}s, "
                      f"{len([f for f in futs if f.done()])}/{len(futs)})")

    # assemble points
    rows = []
    for (N, spec, oe, vc, batch) in points:
        a2a_sim, a2a_st = results.get(
            f"A2A|{spec.spec_id}|N{N}|{oe}|{vc}|b{batch}", (-1.0, "missing"))
        row = compute_point(args.model, arch, args.ctx, N, spec.family, spec,
                            compute_physics(spec, OE_POLICY), vc,
                            batch, a2a_sim, a2a_st)
        rows.append(row)
    fields = ["model", "N", "family", "spec_id", "oe", "vc_buffer",
              "vc_buf_bytes", "vc_credits", "context", "batch",
              "replicas", "latency_ns", "opt_fraction", "num_racks", "num_rows",
              "ar_one_us", "ar_status", "a2a_one_us", "a2a_status", "d_decode_us",
              "interactivity_us", "tgs_tok_s", "cost_usd", "switch_cost",
              "link_cost", "voq_buf_cost", "status"]
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print(f"[S-v2] wrote {len(rows)} points -> {out_csv}")

    # headline (REAL-A2A only — surrogate-fallback A2A≈0 gives bogus-high TGS)
    print("\n=== headline (real-A2A only; per-scale best TGS / best interactivity) ===")
    print(f"{'N':>5} {'best_TGS':>10} {'fam':13} {'buf':7} {'b':>4} {'cost$':>11} {'inter':>10}")
    for N in scales:
        nr = [r for r in rows if r["N"] == N and r["a2a_status"] == "real"]
        if not nr: continue
        bt = max(nr, key=lambda r: r["tgs_tok_s"])
        bi = min(nr, key=lambda r: r["interactivity_us"])
        print(f"{N:>5} {bt['tgs_tok_s']:>10.0f} {bt['family']:13} {bt['vc_buffer']:7} {bt['batch']:>4} {bt['cost_usd']:>11.0f} {bt['interactivity_us']:>10.0f}")
        print(f"{'':>5} {'inter-best':>10} {bi['family']:13} {bi['vc_buffer']:7} {bi['batch']:>4} {bi['cost_usd']:>11.0f} {bi['interactivity_us']:>10.0f}")
    nreal = sum(1 for r in rows if r["a2a_status"] == "real")
    print(f"\nreal-A2A: {nreal}/{len(rows)} (rest: timeout/stuck/surrogate-fallback)")


if __name__ == "__main__":
    main()
