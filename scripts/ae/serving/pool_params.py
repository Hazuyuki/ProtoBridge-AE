"""Per-node memory-pool bandwidth (GB/s), access latency (ns) and capacity (GB)."""

STORAGE_TIERS = {
    "lpddr5x": {"read_bw_gbps": 335.0, "read_latency_ns": 1_000, "capacity_gb": 480.0},
    "nvme_ssd": {"read_bw_gbps": 14.0, "read_latency_ns": 60_000, "capacity_gb": 30_720.0},
    "hbf": {"read_bw_gbps": 3_200.0, "read_latency_ns": 20_000, "capacity_gb": 1_024.0},
    "none": {"read_bw_gbps": 0.0, "read_latency_ns": 0, "capacity_gb": 0.0},
}
