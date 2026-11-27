#!/usr/bin/env python3
"""Packet regressions for the interfaces needed by the paper AE."""
from __future__ import annotations

import argparse
import ast
import csv
import json
from pathlib import Path

import reproduce as ae


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binaries", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.workers, args.timeout, args.resume = 4, 60, False
    exe = ae.binary(args)
    jobs = []
    # Commands are configuration fixtures only. No archived observations enter
    # these checks: require actual delivery and valid recovery counters.
    fixtures = [
        ("configs/results/case2_cpo_operation_validation/raw_runs.csv", "run_id",
         ["004f5153b2f9828a8b49", "02a3e1542db450f33330"]),
        ("configs/results/case1_frontier_ns3_validation/task_manifest.csv", "task_id",
         ["cdca857d033a9f968381"]),
    ]
    for source, key, identifiers in fixtures:
        rows = {r[key]: r for r in csv.DictReader((ae.ROOT / source).open())}
        for identifier in identifiers:
            command = ast.literal_eval(rows[identifier]["command"])
            jobs.append(dict(config_id=identifier, command=[exe, *command[1:]]))
    extra = json.loads((Path(__file__).parent / "packet-regression-fixtures.json").read_text())
    jobs.extend(dict(config_id=j["config_id"],command=[exe,*j["command"]]) for j in extra["jobs"])
    for efficiency in (1.0, 0.5):
        jobs.append(dict(config_id=f"nvls-eff{efficiency}", command=[exe,
            "--topology=switched", "--collective=allreduce", "--algorithm=nvls",
            "--numGpus=8", "--dataSize=67108864", "--linksPerGpu=4", "--numLanes=4",
            "--bandwidth=800", "--linkDataRate=200", "--latency=100",
            "--startupLL=0", "--startupLL128=0", "--startupSIMPLE=0", "--startupNVLS=0",
            "--forceProtocol=3", f"--protocolWireEfficiency={efficiency}",
            "--useTransactionModel=1", "--switchVoqDepth=10000", "--RngRun=1"]))
    jobs.append(dict(config_id="fec-switch", command=[exe,
        "--topology=switched", "--collective=allreduce", "--algorithm=tree",
        "--numGpus=4", "--dataSize=1048576", "--linksPerGpu=4", "--numLanes=4",
        "--bandwidth=800", "--linkDataRate=200", "--latency=100", "--ber=0.0001",
        "--fecEnabled=1", "--fecN=544", "--fecK=514", "--fecT=15", "--fecScope=all",
        "--llrEnabled=1", "--llrMode=sack", "--llrRetryLimit=16", "--bulkChunkSize=131072",
        "--useTransactionModel=1", "--RngRun=1"]))
    jobs.append(dict(config_id="ub-small-message", command=[exe,
        "--topology=2dfullmesh", "--collective=alltoall", "--algorithm=ring", "--numGpus=64",
        "--rackRows=8", "--rackCols=8", "--dataSize=1024", "--bandwidth=448", "--latency=100",
        "--protocolModel=ns3::UbProtocolModel", "--fabricType=UB", "--deviceType=UB_NPU",
        "--startupSIMPLE=350", "--forceProtocol=2", "--vcCredits=104857600"]))
    for size, ber, seed in ((4096, 1e-6, 2), (1048576, 1e-10, 2)):
        jobs.append(dict(config_id=f"nvls-lossy-{size}", command=[exe,
            "--topology=switched", "--collective=allreduce", "--algorithm=nvls",
            "--numGpus=16", f"--dataSize={size}", "--bandwidth=850", "--latency=400",
            "--linksPerGpu=18", "--numLanes=18", "--linkDataRate=200",
            "--startupNVLS=23000", "--forceProtocol=1", "--vcCredits=128",
            "--sprayChunkSize=131072", "--switchVoqDepth=10000", "--llrEnabled=1",
            f"--ber={ber}", f"--RngRun={seed}"]))
    rows = ae.run_jobs(args, "packet-regressions", jobs)
    by_id = {r["config_id"]: r for r in rows}
    checks = {"all_complete": all(r.get("status") == "complete" for r in rows),
        "no_permanent_loss": all(int(r.get("permanentLosses", -1)) == 0 for r in rows),
        "wire_efficiency_affects_nvls":
            float(by_id["nvls-eff0.5"].get("simTimeNs", 0)) >
            1.75 * float(by_id["nvls-eff1.0"].get("simTimeNs", 1e99)),
        "middle_hop_loss_retried":
            int(by_id["004f5153b2f9828a8b49"].get("retransmittedPackets", 0)) > 0,
        "fec_corrects_errors": int(by_id["fec-switch"].get("fecCorrectable", 0)) > 0,
        "ub_collective_launch_is_charged": int(by_id["ub-small-message"].get("simTimeNs",0)) >= 550}
    checks["nvls_loss_recovers_with_retry"] = all(
        int(by_id[f"nvls-lossy-{size}"].get("retransmittedPackets", 0)) > 0
        for size in (4096, 1048576))
    ae.save_json(args.output / "packet-regressions/verification.json", checks)
    print(json.dumps(checks, indent=2))
    return 0 if all(checks.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
