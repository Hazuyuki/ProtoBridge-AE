#!/usr/bin/env python3
"""Phase-1b: smoke-test that ns-3 BUILDS the scalable families at N=256/576.

Confirms the C++ Build* functions don't abort on the larger N (no hardcoded
128 assumptions that crash). Runs one small AllReduce per (N, family) and
checks simTimeUs= is emitted. NOT a performance run — just build survival.
"""
import os, signal, subprocess, sys, time
sys.path.insert(0, f"{os.getcwd()}/scripts")
from topo_grammar import enumerate_128gpu_specs
from scale_placement import compute_physics

REPO = os.getcwd()
NS3 = f"{REPO}/ns3"
TIMEOUT = 120
COMMON = ["--algorithm=auto", "--RngRun=1", "--latency=400",
          "--startupLL=15000", "--startupLL128=15000", "--startupSIMPLE=15000",
          "--startupNVLS=23000", "--numLanes=18", "--sprayChunkSize=131072",
          "--forceProtocol=1", "--switchVoqDepth=10000", "--switchArbInterval=100",
          "--vcBufferSizeBytes=104857600", "--fecEnabled=true",
          "--berIntraNodeElectrical=1e-15", "--berIntraRackElectrical=1e-13",
          "--berInterRackOptical=1e-9", "--fecN=544", "--fecK=514", "--fecT=15"]
SMOKE_FAMS = ["ring", "switched", "nvl72", "multiplane", "fattree",
              "mesh2d", "2dfullmesh", "fullmesh"]


def run_one(label, cli):
    cmd = [NS3, "run", "gpu-cluster-sim " + " ".join(cli)]
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               start_new_session=True, text=True)
        try:
            out, err = proc.communicate(timeout=TIMEOUT)
        except subprocess.TimeoutExpired:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL); proc.wait()
            return label, "TIMEOUT", ""
        for line in out.splitlines():
            if line.startswith("simTimeUs=") or line.startswith("simTime="):
                return label, "OK", line
        tail = (err or out)[-300:].replace("\n", " ")
        return label, f"rc{proc.returncode}", tail
    except Exception as e:
        return label, "EXC", str(e)


def main():
    base = {s.family: s for s in enumerate_128gpu_specs(128)}
    rows = []
    for N in (256, 576):
        for fam in SMOKE_FAMS:
            b = base.get(fam)
            if b is None:
                rows.append((N, fam, "NO-BASE")); continue
            s = b.rebuild_at(N)
            if s is None:
                rows.append((N, fam, "REBUILD-NONE")); continue
            cli = s.to_ns3_cli(N) + ["--collective=allreduce", "--dataSize=1048576",
                                     "--llThreshold=8192", "--ll128Threshold=2097152"] + COMMON
            label = f"N{N}/{fam}"
            _lbl, status, detail = run_one(label, cli)
            rows.append((N, fam, status, detail))

    print(f"{'N':>4} {'family':12} {'status':14} {'detail'}")
    ok = 0
    for r in rows:
        if len(r) == 3:
            print(f"{r[0]:>4} {r[1]:12} {r[2]:14}")
            continue
        N, fam, status, detail = r
        ok += status == "OK"
        print(f"{N:>4} {fam:12} {status:14} {detail[:80]}")
    n = len(rows)
    print(f"\n{ok}/{n} families built + emitted simTimeUs at scale")
    return 0 if ok == n else 1


if __name__ == "__main__":
    raise SystemExit(main())
