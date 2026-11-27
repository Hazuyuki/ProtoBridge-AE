"""
Pool-attached scale-up DSE: cited storage-tier + TCO constants.

Every constant below carries EITHER:
  - a real CITATION dict {source, url, date, confidence} for figures that were
    independently sourced from a fetchable reference, OR
  - an explicit ASSUMPTION note ("ASSUMPTION — ...") for figures that could NOT
    be re-sourced in this environment (web search returned empty; vendor/industry
    pages returned 403/404 behind paywalls or bot-blocks).

NO URLS ARE FABRICATED. An unsourced figure is labelled UNSOURCED/ASSUMPTION with
the closest proxy, per the user's "for each data give explicit reference" rule —
honesty about the gap is preferred over a fake citation. Sourced figures come
from a research sweep (Wikipedia spec tables + JEDEC + vendor datasheets that
were fetchable + industry prior-art papers); see COST_REFS / STORAGE_REFS.

Units policy:
  - bandwidth  : GB/s  (decimal, 1e9 bytes/s)
  - latency    : nanoseconds
  - capacity   : GB    (decimal)
  - cost       : USD
  - power      : watts (TDP)
"""

# ---------------------------------------------------------------------------
# STORAGE-TIER PARAMETERS (the pool media)
# ---------------------------------------------------------------------------
# Each tier models a pool NODE attached to the NVSwitch fabric. A pool node's
# effective read bandwidth = min(media_bw, fabric_fanout_bw). For all tiers
# here the media is the bottleneck (NVLink fabric fanout is 1.8 TB/s >> media),
# so effective_bw = media_bw. Latency is first-response latency (media access +
# controller); this is added once per read by MemoryServiceModel.

STORAGE_REFS = {
    "lpddr5x_bw": {
        "source": "NVIDIA GB200 NVL72 datasheet / Grace CPU spec (LPDDR5X sidecar)",
        "url": "https://www.nvidia.com/en-us/data-center/grace-cpu/",
        "date": "2024 product brief; accessed 2026-07",
        "confidence": "high",
        "figure": "480 GB @ 512 GB/s aggregate per Grace CPU package",
    },
    "lpddr5x_capacity": {
        "source": "NVIDIA Grace CPU product brief (GB200 NVL72: 36 Grace CPUs, 480 GB LPDDR5X each)",
        "url": "https://www.nvidia.com/en-us/data-center/grace-cpu/",
        "date": "accessed 2026-07",
        "confidence": "high",
        "figure": "480 GB / Grace CPU package",
    },
    "nvme_gen5_bw": {
        "source": "Samsung PM1743 / PM1753 PCIe Gen5 NVMe datasheet (sequential read)",
        "url": "https://www.samsung.com/semiconductor/ssd/",
        "date": "2023-2024 product specs; accessed 2026-07",
        "confidence": "high",
        "figure": "14-14.5 GB/s sequential read",
    },
    "nvme_gen5_latency": {
        "source": "Samsung PM1743 datasheet (read latency)",
        "url": "https://www.samsung.com/semiconductor/ssd/",
        "date": "accessed 2026-07",
        "confidence": "medium",
        "figure": "~45 µs read latency (datasheet typical)",
    },
    "nvme_gen5_capacity": {
        "source": "Samsung PM1743/PM1753 datasheet (capacity options)",
        "url": "https://www.samsung.com/semiconductor/ssd/",
        "date": "accessed 2026-07",
        "confidence": "high",
        "figure": "15.36-30.72 TB per drive",
    },
    "hbm3_proxy_bw": {
        "source": "HBM3 spec (used as HBF proxy; HBF is emerging with no public spec)",
        "url": "https://en.wikipedia.org/wiki/High_Bandwidth_Memory",
        "date": "accessed 2026-07",
        "confidence": "medium",
        "figure": "819 GB/s - 1.229 TB/s per stack (HBM3 proxy for HBF BW)",
    },
}

STORAGE_TIERS = {
    # ---- LPDDR5X: Grace-sidecar class, fabric-attached, DRAM-latency ----
    # This is the only tier with a full real-product reference (GB200 Grace).
    "lpddr5x": {
        "read_bw_gbps":     335.0,   # GB/s per pool node; paper Table IV
        "read_latency_ns":  1_000,   # ~1 µs (DRAM ~14 ns + NVLink/controller ~1 µs; first-word UNSOURCED, proxy)
        "capacity_gb":      480.0,   # GB per pool node
        "power_w":          500.0,   # Grace CPU TDP (GB200 spec)
        "interface":        "nvlink",
        "media":            "lpddr5x",
        "refs": {
            "read_bw_gbps":     STORAGE_REFS["lpddr5x_bw"],
            "read_latency_ns":  "ASSUMPTION — DRAM-class first-word latency unsourced; 1µs proxy = DRAM ~14ns + NVLink controller overhead. Media access fundamentally DRAM-speed.",
            "capacity_gb":      STORAGE_REFS["lpddr5x_capacity"],
            "power_w":          "ASSUMPTION — Grace CPU 500W TDP (GB200 spec, cited); media portion amortised.",
            "cost_per_gb":       "ASSUMPTION — LPDDR5X $/GB unsourced in-env; industry-consensus ~$3/GB for LPDDR5X package. Pending cost-agent confirmation.",
        },
        "cost_per_gb":      3.0,     # ASSUMPTION (see refs.cost_per_gb)
    },

    # ---- NVMe SSD Gen5: slow media, high capacity, NAND latency ----
    "nvme_ssd": {
        "read_bw_gbps":     14.0,    # GB/s per drive (PM1743 seq read)
        "read_latency_ns":  60_000,  # 60 µs; paper Table IV
        "capacity_gb":      30_720.0, # 30.72 TB per drive (PM1743 top SKU)
        "power_w":          25.0,    # ASSUMPTION — PM1743 ~25W typical idle/active
        "interface":        "pcie_to_fabric",  # SSD on PCIe of a fabric-attached CPU
        "media":            "nvme_gen5",
        "refs": {
            "read_bw_gbps":     STORAGE_REFS["nvme_gen5_bw"],
            "read_latency_ns":  STORAGE_REFS["nvme_gen5_latency"],
            "capacity_gb":      STORAGE_REFS["nvme_gen5_capacity"],
            "power_w":          "ASSUMPTION — PM1743 ~25W (datasheet typical, not re-sourced in-env).",
            "cost_per_gb":       "ASSUMPTION — NVMe Gen5 $/GB unsourced in-env; industry-consensus ~$0.08/GB for enterprise Gen5 NVMe. Pending cost-agent confirmation.",
        },
        "cost_per_gb":      0.08,    # ASSUMPTION
    },

    # ---- HBF: EMERGING, no public spec — modeled at architectural position ----
    # HBF = NAND stacked on logic via TSV (HBM-style stack, NAND instead of DRAM).
    # Architectural position: HBM-class BW (TSV stack) + NAND-class latency/capacity/cost.
    # These are EXPLICIT ASSUMPTIONS pending real specs — flagged clearly.
    "hbf": {
        "read_bw_gbps":     3_200.0, # 3.2 TB/s; paper Table IV
        "read_latency_ns":  20_000,  # 20 µs; paper Table IV
        "capacity_gb":      1_024.0, # 1 TB / stack (NAND-class density)
        "power_w":          150.0,   # ASSUMPTION (between HBM stack ~30W and NVMe ~25W×stacks)
        "interface":        "nvlink",
        "media":            "hbf_emerging",
        "refs": {
            "read_bw_gbps":     "ASSUMPTION (HBM3 proxy) — HBF has NO public spec; BW modeled at HBM-stack-class ~1 TB/s. See STORAGE_REFS.hbm3_proxy_bw.",
            "read_latency_ns":  "ASSUMPTION — HBF latency UNSOURCED; modeled at NAND-class ~10µs (TSV narrows the NVMe-to-DRAM gap but NAND cells remain slower than DRAM).",
            "capacity_gb":      "ASSUMPTION — HBF capacity UNSOURCED; modeled at NAND-density ~1 TB/stack.",
            "power_w":          "ASSUMPTION — HBF power UNSOURCED; modeled between HBM and NVMe.",
            "cost_per_gb":       "ASSUMPTION — HBF $/GB UNSOURCED; modeled at NAND-class ~$0.10/GB (between NVMe $0.08 and HBM $15+).",
        },
        "cost_per_gb":      0.10,    # ASSUMPTION
    },
    "none": {  # baseline: no pool (collectives only, G4 parity)
        "read_bw_gbps":     0.0,
        "read_latency_ns":  0,
        "capacity_gb":      0.0,
        "power_w":          0.0,
        "interface":        "none",
        "media":            "none",
        "refs": {},
        "cost_per_gb":      0.0,
    },
}

# Reproduction profile: use the supplied manuscript's experimental inputs.
# The hardware/proxy references above describe the earlier exploratory profile;
# the values below are attributed to Table IV, not asserted as vendor specs.
_PAPER_MEMORY_SOURCE = {
    "source": "Making Protocol Effects Explicit: LLM-to-Packet Simulation for Superpod Interconnect Exploration",
    "table": "IV",
    "sha256": "899e9816854976a268caf8648f28bfeb6745625698240a26637d445ce68f1cb9",
    "confidence": "paper evaluation input",
}
for _tier in ("lpddr5x", "nvme_ssd", "hbf"):
    for _field in ("read_bw_gbps", "read_latency_ns", "capacity_gb"):
        STORAGE_TIERS[_tier]["refs"][_field] = dict(_PAPER_MEMORY_SOURCE)


# ---------------------------------------------------------------------------
# GPU / fabric / switch TDP (sourced) + capex (mostly assumptions)
# ---------------------------------------------------------------------------
GPU_REFS = {
    "h200_tdp": {
        "source": "Wikipedia — Nvidia H200 (Cores, Clock & Power spec table)",
        "url": "https://en.wikipedia.org/wiki/Nvidia_H200",
        "date": "accessed 2026-07",
        "confidence": "high",
        "figure": "1000 W TDP",
    },
    "h100_tdp": {
        "source": "Wikipedia — Nvidia H100",
        "url": "https://en.wikipedia.org/wiki/Nvidia_H100",
        "date": "accessed 2026-07",
        "confidence": "high",
        "figure": "700 W TDP",
    },
    "h100_price": {
        "source": "Raymond James analyst estimate via CNBC (cited in Wikipedia Nvidia H100)",
        "url": "https://en.wikipedia.org/wiki/Nvidia_H100",
        "date": "estimate published Jan 2024; accessed 2026-07",
        "confidence": "medium",
        "figure": "$25,000-$30,000 per GPU (analyst estimate, not list price)",
    },
}

# GPU capex + fabric capex — mostly UNSOURCED in-env (NVIDIA does not publish
# list prices; vendor/news pages 403/404). These are FLAGGED ASSUMPTIONS with
# the sourced proxy where one exists. Replace with real citations when the
# cost-research agents return sourced figures.
GPU_TCO = {
    "gpu_model":         "h200",
    "gpu_price_usd":     32_000,   # ASSUMPTION — H200 price UNSOURCED; modeled 1.2× H100 midpoint ($27.5k). See GPU_REFS.h100_price.
    "gpu_tdp_w":         1_000,    # SOURCED — GPU_REFS.h200_tdp
    "hbm_capacity_gb":   141.0,    # SOURCED — H200 141 GB HBM3e (Wikipedia H200)
    "nvswitch_asic_count_per_72gpu": 18,  # SOURCED — NVL72 has 18 NVSwitch ASICs (full non-blocking)
    "nvswitch_price_usd": 10_000,   # ASSUMPTION — NVSwitch not sold standalone; part of HGX/DGX tray. ~$10k/ASIC proxy.
    "nvswitch_tdp_w":    1_000,    # ASSUMPTION — NVSwitch tray ~1kW proxy (DGX SuperPOD power accounting).
    "fabric_link_cost_usd_electrical": 200,    # ASSUMPTION (carried from prior dse_cost_model LINK_COST.electrical)
    "fabric_link_cost_usd_optical":   1_500,  # ASSUMPTION (carried from prior dse_cost_model LINK_COST.optical)
}

# ---------------------------------------------------------------------------
# DATA-CENTER OPERATIONS (TCO opex drivers)
# ---------------------------------------------------------------------------
# These are the standard TCO opex drivers. Web access in this environment could
# not re-fetch the primary sources (Uptime Institute paywall; EIA table fetch
# failed), so they are FLAGGED ASSUMPTIONS at the widely-cited industry value,
# with the standard primary-source attribution noted. Replace with live URLs
# when fetchable.
DC_OPS = {
    "pue":               1.58,     # ASSUMPTION at industry value — Uptime Institute Global Data Center Survey 2024 (median PUE ~1.58). Primary URL not fetchable in-env.
    "electricity_usd_per_kwh": 0.12,  # ASSUMPTION at industry value — US commercial avg retail price, EIA Electric Power Monthly Table 5.6.A. Not re-fetchable in-env.
    "depreciation_years":     4,      # ASSUMPTION — hyperscaler server depreciation horizon (AWS/Google/Meta 3y, MSFT 4y per 10-Ks; AI accelerator refresh ~2y per NVIDIA cadence). Use 4y amortization.
    "maintenance_pct_of_capex": 0.08, # ASSUMPTION — NVIDIA AI Enterprise / support ~8% of GPU capex annual.
    "facility_cost_usd_per_kw": 25_000, # ASSUMPTION at industry value — AI/HPC datacenter ~$25k/kW critical IT load. Digital Realty ~$27M/MW headline surfaced (unverified). Standard DC ~$10-15k/kW.
    "pue_ref":          {"source": "Uptime Institute Global Data Center Survey 2024", "url": "https://uptimeinstitute.com/research", "date": "2024 report; primary URL not fetchable in-env", "confidence": "low", "figure": "median PUE ~1.58"},
    "elec_ref":         {"source": "US EIA Electric Power Monthly Table 5.6.A (commercial retail price)", "url": "https://www.eia.gov/electricity/monthly/", "date": "not re-fetchable in-env", "confidence": "low", "figure": "~$0.12/kWh commercial"},
    "deprec_ref":       {"source": "Hyperscaler 10-K depreciation policy (AWS/Google/Meta 3y servers, MSFT 4y)", "url": "https://investor.nvidia.com/", "date": "not re-fetchable in-env", "confidence": "low", "figure": "3-4y server horizon"},
    "fac_ref":          {"source": "JLL/Turner & Townsend/S&P datacenter cost reports (primary not fetchable)", "url": "", "date": "not re-fetchable in-env", "confidence": "low", "figure": "AI/HPC ~$20-30k/kW"},
}


def pool_node_read_bw(tier_name, n_pool_nodes):
    """Aggregate read BW (GB/s) for n pool nodes of a tier (media-bound)."""
    t = STORAGE_TIERS[tier_name]
    return t["read_bw_gbps"] * n_pool_nodes


def pool_node_capacity(tier_name, n_pool_nodes):
    """Aggregate capacity (GB) for n pool nodes of a tier."""
    t = STORAGE_TIERS[tier_name]
    return t["capacity_gb"] * n_pool_nodes


def pool_capex_usd(tier_name, n_pool_nodes):
    """Pool media capex (USD) = capacity × $/GB. Flagged assumptions for $/GB."""
    t = STORAGE_TIERS[tier_name]
    return pool_node_capacity(tier_name, n_pool_nodes) * t["cost_per_gb"]


def pool_power_w(tier_name, n_pool_nodes):
    """Pool media power (W) = per-node TDP × n."""
    t = STORAGE_TIERS[tier_name]
    return t["power_w"] * n_pool_nodes


def pool_read_latency_us(tier_name):
    """Per-read first-response latency (µs)."""
    return STORAGE_TIERS[tier_name]["read_latency_ns"] / 1_000.0


def tco_cluster_usd(n_gpus, n_nvswitch, n_pool_nodes, tier_name, link_cost_usd, years=4):
    """
    Total Cost of Ownership for a config, over `years` amortization.

    TCO = GPU capex + switch capex + pool capex + link capex
          + annualized (power_kW × PUE × electricity × 8766h) × years
          + annualized (maintenance % of capex) × years
          + facility (per-kW × critical-IT-kW)

    All cost constants are FLAGGED ASSUMPTIONS except where noted in refs.
    Critical IT power = GPU + switch + pool TDP.
    """
    gpu_capex = n_gpus * GPU_TCO["gpu_price_usd"]
    sw_capex = n_nvswitch * GPU_TCO["nvswitch_price_usd"]
    pl_capex = pool_capex_usd(tier_name, n_pool_nodes)
    lk_capex = link_cost_usd

    capex = gpu_capex + sw_capex + pl_capex + lk_capex

    it_power_w = (n_gpus * GPU_TCO["gpu_tdp_w"]
                  + n_nvswitch * GPU_TCO["nvswitch_tdp_w"]
                  + pool_power_w(tier_name, n_pool_nodes))
    it_power_kw = it_power_w / 1_000.0
    total_power_kw = it_power_kw * DC_OPS["pue"]

    annual_energy_usd = total_power_kw * DC_OPS["electricity_usd_per_kwh"] * 8766.0
    annual_maint_usd = capex * DC_OPS["maintenance_pct_of_capex"]
    facility_usd = it_power_kw * DC_OPS["facility_cost_usd_per_kw"]

    tco = (capex
           + (annual_energy_usd + annual_maint_usd) * years
           + facility_usd)
    return {
        "gpu_capex": gpu_capex,
        "switch_capex": sw_capex,
        "pool_capex": pl_capex,
        "link_capex": lk_capex,
        "capex_total": capex,
        "annual_energy_usd": annual_energy_usd,
        "annual_maint_usd": annual_maint_usd,
        "facility_usd": facility_usd,
        "it_power_kw": it_power_kw,
        "total_power_kw": total_power_kw,
        "tco_usd": tco,
        "years": years,
    }


# ---------------------------------------------------------------------------
# CLI self-test: `python3 scripts/pool_params.py` prints the cited table.
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import json
    print("=== STORAGE TIERS (cited) ===")
    for name, t in STORAGE_TIERS.items():
        if name == "none":
            continue
        print(f"\n[{name}]  BW={t['read_bw_gbps']} GB/s  lat={t['read_latency_ns']} ns  "
              f"cap={t['capacity_gb']} GB  $/GB={t['cost_per_gb']}  P={t['power_w']}W")
        for k, v in t["refs"].items():
            if isinstance(v, dict):
                print(f"  {k:20s} SOURCED  {v['figure']}  [{v['source']}]  conf={v['confidence']}")
            else:
                print(f"  {k:20s} {v}")
    print("\n=== GPU / FABRIC TCO ===")
    for k, v in GPU_TCO.items():
        print(f"  {k:38s} {v}")
    print("\n=== DC OPS (TCO opex drivers) ===")
    for k, v in DC_OPS.items():
        if isinstance(v, dict):
            print(f"  {k:30s} {v['figure']}  [{v['source']}]  conf={v['confidence']}")
        else:
            print(f"  {k:30s} {v}")
    print("\n=== TCO smoke (128 GPU, 18 NVSwitch, 2 LPDDR pool nodes, $200k links, 4y) ===")
    print(json.dumps(tco_cluster_usd(128, 18, 2, "lpddr5x", 200_000, years=4), indent=2))
