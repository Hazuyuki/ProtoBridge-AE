# UB collective reference

Figure 9 compares ProtoBridge with an independent ns-3-UB simulation on an 8-by-8 grid. The case generator writes the node, topology, routing and traffic tables. Links connect devices that share a row or column. For ring collectives, the wavefront dependencies let a rank send once its preceding transfer completes. [Case generator](../tools/ns3_ub_collective_reference.py)

## Run the paper comparison

Build ns-3-UB and the other Figure 9 dependencies at the revisions in the [AE guide](../../../doc/AE_REPRODUCE.md#external-baselines). From the ProtoBridge repository root, run:

```bash
python scripts/ae/figures/fig09.py
```

The UB reference measurements are in `runs/paper/ub/reference/details.csv`. The paired comparison is in `runs/paper/ub/paired-latencies.csv`.

## Inspect a case

To generate the input tables for a single 1 KiB AllReduce, run this command from the repository root:

```bash
python src/gpu-cluster/tools/ns3_ub_collective_reference.py \
  --generate-only --rows 8 --cols 8 --collectives allreduce --sizes 1KB \
  --out-dir runs/ub-example
```

Inspect `runs/ub-example/cases/` for the generated tables. The same generator supports AllGather, ReduceScatter and AllToAll.
