"""Per-node memory-pool bandwidth (GB/s), access latency (ns) and capacity (GB)."""

TABLE_IV = {
    "source": "Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration",
    "table": "IV",
    "sha256": "899e9816854976a268caf8648f28bfeb6745625698240a26637d445ce68f1cb9",
    "confidence": "paper evaluation input",
}

STORAGE_TIERS = {
    "lpddr5x": {"read_bw_gbps": 335.0, "read_latency_ns": 1_000, "capacity_gb": 480.0},
    "nvme_ssd": {"read_bw_gbps": 14.0, "read_latency_ns": 60_000, "capacity_gb": 30_720.0},
    "hbf": {"read_bw_gbps": 3_200.0, "read_latency_ns": 20_000, "capacity_gb": 1_024.0},
    "none": {"read_bw_gbps": 0.0, "read_latency_ns": 0, "capacity_gb": 0.0},
}
