/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 *
 * GPU HBM capacity model: per-GPU HBM residency accounting + overflow policy.
 *
 * Models whether a GPU's working set (static model weights + per-token KV cache
 * scaled by active-sequence length and batch) fits in on-package HBM, and what
 * happens when it does not:
 *
 *   - OFFLOAD_LRU: the overflow spills to a host-DRAM/SSD pool over PCIe. The
 *     offload path is a SEPARATE PCIe model (host-DRAM/SSD bandwidth + latency);
 *     it does NOT traverse the scale-up fabric. The added latency is returned
 *     so the caller can fold it into the owning phase.
 *   - REJECT: admission control fails. The allocation is refused and the caller
 *     is expected to record an SLO violation (e.g. via ServingMetrics).
 *
 * A scale-up disaggregated LPDDR pool (reachable over the fabric via the
 * existing MemoryServiceModel / DeviceType::MEMORY endpoints) is defined as a
 * tier but is GATED OFF by default (EnableScaleupLpddr=false): the current DSE
 * does not use scale-up LPDDR storage. When disabled, an offload tier of
 * SCALEUP_LPDDR falls back to HOST_DRAM.
 */

#ifndef GPU_MEMORY_MODEL_H
#define GPU_MEMORY_MODEL_H

#include "ns3/object.h"
#include "ns3/traced-callback.h"

#include <cstdint>
#include <string>

namespace ns3
{

/**
 * @ingroup gpu-cluster
 * @brief Memory tier for spilled KV residency
 */
enum class MemoryTier : uint8_t
{
    HBM = 0,            ///< On-package HBM (always resident when it fits)
    HOST_DRAM = 1,      ///< Host DRAM via PCIe (not the scale-up fabric)
    SSD = 2,            ///< Host SSD via PCIe (not the scale-up fabric)
    SCALEUP_LPDDR = 3   ///< Scale-up disaggregated LPDDR pool (over fabric; gated off)
};

/**
 * @ingroup gpu-cluster
 * @brief Overflow policy when KV exceeds free HBM
 */
enum class OverflowPolicy : uint8_t
{
    OFFLOAD_LRU = 0,    ///< Spill overflow to host-DRAM/SSD over PCIe
    REJECT = 1          ///< Refuse allocation (admission control / SLO violation)
};

/**
 * @ingroup gpu-cluster
 * @brief GPU HBM capacity + KV overflow model
 */
class GpuMemoryModel : public Object
{
  public:
    static TypeId GetTypeId();

    GpuMemoryModel();
    ~GpuMemoryModel() override;

    /**
     * @brief Allocate KV bytes on this GPU.
     *
     * Accumulates KV residency against free HBM (capacity - weights). If the
     * allocation fits, returns 0. If it overflows:
     *   - OFFLOAD_LRU: spills the overflow to the configured offload tier over
     *     PCIe and returns the added latency (ns).
     *   - REJECT: refuses the allocation, returns UINT64_MAX, and fires the
     *     KvRejected trace.
     *
     * @param bytes KV bytes to allocate
     * @return added offload latency in ns (0 if no overflow; UINT64_MAX if rejected)
     */
    uint64_t AllocKV(uint64_t bytes);

    /**
     * @brief Clear all KV residency (e.g. between iterations or on pool switch)
     */
    void ResetKV();

    uint64_t GetHbmCapacityBytes() const;
    void SetHbmCapacityBytes(uint64_t bytes);

    uint64_t GetModelWeightsBytes() const;
    void SetModelWeightsBytes(uint64_t bytes);

    uint64_t GetUsedHbmBytes() const;       ///< weights + resident KV
    uint64_t GetFreeHbmBytes() const;

    void SetOverflowPolicy(OverflowPolicy policy);
    OverflowPolicy GetOverflowPolicy() const;
    void SetOverflowPolicyStr(const std::string& s);
    std::string GetOverflowPolicyStr() const;

    void SetOffloadTier(MemoryTier tier);
    MemoryTier GetOffloadTier() const;
    void SetOffloadTierStr(const std::string& s);
    std::string GetOffloadTierStr() const;

    void SetHostDramBandwidthBytesPerSec(uint64_t bps);
    void SetHostDramLatencyNs(uint64_t ns);
    void SetSsdBandwidthBytesPerSec(uint64_t bps);
    void SetSsdLatencyNs(uint64_t ns);

    void SetEnableScaleupLpddr(bool enable);
    bool GetEnableScaleupLpddr() const;

    uint64_t LastOffloadLatencyNs() const;

    // Traced callbacks
    typedef TracedCallback<uint64_t> OverflowTracedCallback;        ///< overflow bytes
    typedef TracedCallback<uint64_t, uint8_t> KvOffloadedTracedCallback; ///< bytes, tier
    typedef TracedCallback<uint64_t> KvRejectedTracedCallback;      ///< rejected bytes
    typedef TracedCallback<uint64_t> OffloadLatencyTracedCallback;   ///< latency ns

  private:
    uint64_t m_hbmCapacity;        ///< HBM capacity in bytes
    uint64_t m_weights;             ///< Static model weights residency (bytes)
    uint64_t m_usedKv;              ///< Resident KV in HBM (bytes)
    uint64_t m_lastOffloadLatencyNs;

    OverflowPolicy m_policy;
    MemoryTier m_offloadTier;

    uint64_t m_hostDramBps;         ///< Host-DRAM PCIe bandwidth (bytes/sec)
    uint64_t m_hostDramLatencyNs;
    uint64_t m_ssdBps;              ///< SSD PCIe bandwidth (bytes/sec)
    uint64_t m_ssdLatencyNs;

    bool m_enableScaleupLpddr;

    TracedCallback<uint64_t> m_hbmOverflowTrace;
    TracedCallback<uint64_t, uint8_t> m_kvOffloadedTrace;
    TracedCallback<uint64_t> m_kvRejectedTrace;
    TracedCallback<uint64_t> m_offloadLatencyTrace;
};

std::string MemoryTierToString(MemoryTier tier);
MemoryTier MemoryTierFromString(const std::string& str);
std::string OverflowPolicyToString(OverflowPolicy p);
OverflowPolicy OverflowPolicyFromString(const std::string& str);

} // namespace ns3

#endif /* GPU_MEMORY_MODEL_H */
