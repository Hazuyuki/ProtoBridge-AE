# Huawei UB Collective Calibration

This workflow calibrates Huawei UB collective communication workloads through
the `gpu-cluster-sim` ns-3 path with `ns3::UbProtocolModel`.

## Hardware profile

The collective profile is:

```bash
src/gpu-cluster/configs/hardware/huawei-ub.json
```

It uses:

- `fabricType=UB`
- `deviceType=UB_NPU`
- `protocolModel=ns3::UbProtocolModel`
- `topology=2dfullmesh`
- `algorithm=ring`
- `forceProtocolId=2`

`forceProtocolId=2` selects the UB `MESSAGE` transaction for collective
traffic. Without this override, very small transfers use the UB memory
transaction path and do not include the collective message startup.

## Run a collective size sweep

```bash
python3 src/gpu-cluster/tools/huawei_ub_collective_calibration.py \
  --collectives allreduce,allgather,reducescatter \
  --out-dir src/gpu-cluster/configs/results/huawei-ub-calibration
```

The default sweep uses 17 message sizes from 1 KB to 1 GB, matching the union
of the H200 and C550 calibration grids.

The default profile is an 8 by 8 Huawei UB 2D full-mesh supernode. For a
small smoke test:

```bash
python3 src/gpu-cluster/tools/huawei_ub_collective_calibration.py \
  --sizes 1KB,1MB \
  --collectives allreduce,allgather,reducescatter \
  --rack-rows 2 --rack-cols 2 \
  --skip-build \
  --out-dir src/gpu-cluster/configs/results/huawei-ub-calibration-smoke
```

The script writes:

- `huawei_ub_collective_latency.csv`
- `huawei_ub_collective_summary.json`

## Calibrate against measured latency

Provide a CSV with these columns:

```csv
collective,data_size_bytes,latency_us
allreduce,1048576,80.0
allgather,1048576,65.0
reducescatter,1048576,65.0
```

Then run:

```bash
python3 src/gpu-cluster/tools/huawei_ub_collective_calibration.py \
  --reference-csv /path/to/huawei_ub_reference.csv \
  --fit \
  --startup-grid 0,5000,10000,20000,50000,80000,100000 \
  --bandwidth-scale-grid 0.5,0.75,1.0,1.25,1.5 \
  --out-dir src/gpu-cluster/configs/results/huawei-ub-calibration-fit
```

Fit mode searches UB message startup and per-link bandwidth scale, reports
MAPE when reference data is available, and stores the best sweep in the same
CSV/JSON format.

## Known simulator boundary

The current 2D full-mesh path completes AllReduce, AllGather, and
ReduceScatter with ring-style collective embedding. AllToAll currently
completes on the `fullmesh` topology, but not on `2dfullmesh`; the calibration
script therefore does not include AllToAll in the default Huawei UB 2D
full-mesh workload.
