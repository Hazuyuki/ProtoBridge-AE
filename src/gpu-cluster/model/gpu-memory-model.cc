/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 */

#include "gpu-memory-model.h"

#include "ns3/log.h"
#include "ns3/uinteger.h"
#include "ns3/boolean.h"
#include "ns3/string.h"

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("GpuMemoryModel");

NS_OBJECT_ENSURE_REGISTERED(GpuMemoryModel);

TypeId
GpuMemoryModel::GetTypeId()
{
    static TypeId tid = TypeId("ns3::GpuMemoryModel")
        .SetParent<Object>()
        .SetGroupName("GpuCluster")
        .AddConstructor<GpuMemoryModel>()
        .AddAttribute("HbmCapacityBytes",
                      "Per-GPU HBM capacity in bytes (H200 = 141 GB)",
                      UintegerValue(141ULL * 1024 * 1024 * 1024),
                      MakeUintegerAccessor(&GpuMemoryModel::m_hbmCapacity),
                      MakeUintegerChecker<uint64_t>())
        .AddAttribute("ModelWeightsBytes",
                      "Static model weights residency in bytes (subtracted from HBM capacity)",
                      UintegerValue(0),
                      MakeUintegerAccessor(&GpuMemoryModel::m_weights),
                      MakeUintegerChecker<uint64_t>())
        .AddAttribute("OverflowPolicy",
                      "Overflow policy: offload_lru | reject",
                      StringValue("offload_lru"),
                      MakeStringAccessor(&GpuMemoryModel::SetOverflowPolicyStr,
                                         &GpuMemoryModel::GetOverflowPolicyStr),
                      MakeStringChecker())
        .AddAttribute("OffloadTier",
                      "Offload tier for spilled KV: host_dram | ssd | scaleup_lpddr",
                      StringValue("host_dram"),
                      MakeStringAccessor(&GpuMemoryModel::SetOffloadTierStr,
                                         &GpuMemoryModel::GetOffloadTierStr),
                      MakeStringChecker())
        .AddAttribute("HostDramBandwidth",
                      "Host-DRAM PCIe bandwidth in bytes/sec (0 = unlimited)",
                      UintegerValue(0),
                      MakeUintegerAccessor(&GpuMemoryModel::m_hostDramBps),
                      MakeUintegerChecker<uint64_t>())
        .AddAttribute("HostDramLatencyNs",
                      "Host-DRAM PCIe access latency in ns",
                      UintegerValue(2000),
                      MakeUintegerAccessor(&GpuMemoryModel::m_hostDramLatencyNs),
                      MakeUintegerChecker<uint64_t>())
        .AddAttribute("SsdBandwidth",
                      "SSD PCIe bandwidth in bytes/sec (0 = unlimited)",
                      UintegerValue(0),
                      MakeUintegerAccessor(&GpuMemoryModel::m_ssdBps),
                      MakeUintegerChecker<uint64_t>())
        .AddAttribute("SsdLatencyNs",
                      "SSD PCIe access latency in ns",
                      UintegerValue(100000),
                      MakeUintegerAccessor(&GpuMemoryModel::m_ssdLatencyNs),
                      MakeUintegerChecker<uint64_t>())
        .AddAttribute("EnableScaleupLpddr",
                      "Enable scale-up LPDDR pool as an offload tier (gated off in current DSE)",
                      BooleanValue(false),
                      MakeBooleanAccessor(&GpuMemoryModel::m_enableScaleupLpddr),
                      MakeBooleanChecker())
        .AddTraceSource("HbmOverflow",
                        "KV overflowed HBM; payload is the overflow bytes",
                        MakeTraceSourceAccessor(&GpuMemoryModel::m_hbmOverflowTrace),
                        "ns3::GpuMemoryModel::OverflowTracedCallback")
        .AddTraceSource("KvOffloaded",
                        "KV offloaded to host-DRAM/SSD; payload is bytes and tier",
                        MakeTraceSourceAccessor(&GpuMemoryModel::m_kvOffloadedTrace),
                        "ns3::GpuMemoryModel::KvOffloadedTracedCallback")
        .AddTraceSource("KvRejected",
                        "KV allocation rejected by admission control; payload is the rejected bytes",
                        MakeTraceSourceAccessor(&GpuMemoryModel::m_kvRejectedTrace),
                        "ns3::GpuMemoryModel::KvRejectedTracedCallback")
        .AddTraceSource("OffloadLatency",
                        "PCIe offload latency incurred by an overflow; payload is ns",
                        MakeTraceSourceAccessor(&GpuMemoryModel::m_offloadLatencyTrace),
                        "ns3::GpuMemoryModel::OffloadLatencyTracedCallback");
    return tid;
}

GpuMemoryModel::GpuMemoryModel()
    : m_hbmCapacity(141ULL * 1024 * 1024 * 1024),
      m_weights(0),
      m_usedKv(0),
      m_lastOffloadLatencyNs(0),
      m_policy(OverflowPolicy::OFFLOAD_LRU),
      m_offloadTier(MemoryTier::HOST_DRAM),
      m_hostDramBps(0),
      m_hostDramLatencyNs(2000),
      m_ssdBps(0),
      m_ssdLatencyNs(100000),
      m_enableScaleupLpddr(false)
{
    NS_LOG_FUNCTION(this);
}

GpuMemoryModel::~GpuMemoryModel()
{
    NS_LOG_FUNCTION(this);
}

uint64_t
GpuMemoryModel::AllocKV(uint64_t bytes)
{
    NS_LOG_FUNCTION(this << bytes);

    uint64_t capacity = m_hbmCapacity;
    // Weights are resident; KV uses whatever is left.
    uint64_t kvCapacity = (capacity > m_weights) ? (capacity - m_weights) : 0;
    uint64_t freeHbm = (kvCapacity > m_usedKv) ? (kvCapacity - m_usedKv) : 0;

    if (bytes <= freeHbm)
    {
        m_usedKv += bytes;
        m_lastOffloadLatencyNs = 0;
        return 0;
    }

    // Overflow
    uint64_t fits = freeHbm;        // bytes that stay in HBM
    uint64_t overflow = bytes - fits;
    m_usedKv = kvCapacity;          // HBM is now saturated with KV
    m_hbmOverflowTrace(overflow);

    if (m_policy == OverflowPolicy::REJECT)
    {
        m_lastOffloadLatencyNs = UINT64_MAX;
        m_kvRejectedTrace(bytes);
        return UINT64_MAX;
    }

    // OFFLOAD_LRU: spill overflow to the configured tier over PCIe.
    // Scale-up LPDDR is gated off in the current DSE; fall back to HOST_DRAM.
    MemoryTier tier = m_offloadTier;
    if (tier == MemoryTier::SCALEUP_LPDDR && !m_enableScaleupLpddr)
    {
        tier = MemoryTier::HOST_DRAM;
    }

    uint64_t bps = 0;
    uint64_t latencyNs = 0;
    if (tier == MemoryTier::SSD)
    {
        bps = m_ssdBps;
        latencyNs = m_ssdLatencyNs;
    }
    else // HOST_DRAM (and SCALEUP_LPDDR when enabled but no fabric path here)
    {
        bps = m_hostDramBps;
        latencyNs = m_hostDramLatencyNs;
    }

    uint64_t offloadNs = 0;
    if (bps > 0 && overflow > 0)
    {
        double sec = static_cast<double>(overflow) / static_cast<double>(bps);
        offloadNs = static_cast<uint64_t>(sec * 1e9);
    }
    offloadNs += latencyNs;
    if (offloadNs == 0) offloadNs = 1;

    m_lastOffloadLatencyNs = offloadNs;
    m_kvOffloadedTrace(overflow, static_cast<uint8_t>(tier));
    m_offloadLatencyTrace(offloadNs);
    return offloadNs;
}

void
GpuMemoryModel::ResetKV()
{
    NS_LOG_FUNCTION(this);
    m_usedKv = 0;
    m_lastOffloadLatencyNs = 0;
}

uint64_t GpuMemoryModel::GetHbmCapacityBytes() const { return m_hbmCapacity; }
void GpuMemoryModel::SetHbmCapacityBytes(uint64_t bytes) { m_hbmCapacity = bytes; }

uint64_t GpuMemoryModel::GetModelWeightsBytes() const { return m_weights; }
void GpuMemoryModel::SetModelWeightsBytes(uint64_t bytes) { m_weights = bytes; }

uint64_t GpuMemoryModel::GetUsedHbmBytes() const { return m_weights + m_usedKv; }

uint64_t
GpuMemoryModel::GetFreeHbmBytes() const
{
    uint64_t used = GetUsedHbmBytes();
    return (m_hbmCapacity > used) ? (m_hbmCapacity - used) : 0;
}

void GpuMemoryModel::SetOverflowPolicy(OverflowPolicy policy) { m_policy = policy; }
OverflowPolicy GpuMemoryModel::GetOverflowPolicy() const { return m_policy; }
void GpuMemoryModel::SetOverflowPolicyStr(const std::string& s) { m_policy = OverflowPolicyFromString(s); }
std::string GpuMemoryModel::GetOverflowPolicyStr() const { return OverflowPolicyToString(m_policy); }

void GpuMemoryModel::SetOffloadTier(MemoryTier tier) { m_offloadTier = tier; }
MemoryTier GpuMemoryModel::GetOffloadTier() const { return m_offloadTier; }
void GpuMemoryModel::SetOffloadTierStr(const std::string& s) { m_offloadTier = MemoryTierFromString(s); }
std::string GpuMemoryModel::GetOffloadTierStr() const { return MemoryTierToString(m_offloadTier); }

void GpuMemoryModel::SetHostDramBandwidthBytesPerSec(uint64_t bps) { m_hostDramBps = bps; }
void GpuMemoryModel::SetHostDramLatencyNs(uint64_t ns) { m_hostDramLatencyNs = ns; }
void GpuMemoryModel::SetSsdBandwidthBytesPerSec(uint64_t bps) { m_ssdBps = bps; }
void GpuMemoryModel::SetSsdLatencyNs(uint64_t ns) { m_ssdLatencyNs = ns; }

void GpuMemoryModel::SetEnableScaleupLpddr(bool enable) { m_enableScaleupLpddr = enable; }
bool GpuMemoryModel::GetEnableScaleupLpddr() const { return m_enableScaleupLpddr; }

uint64_t GpuMemoryModel::LastOffloadLatencyNs() const { return m_lastOffloadLatencyNs; }

std::string MemoryTierToString(MemoryTier tier)
{
    switch (tier)
    {
        case MemoryTier::HBM: return "hbm";
        case MemoryTier::HOST_DRAM: return "host_dram";
        case MemoryTier::SSD: return "ssd";
        case MemoryTier::SCALEUP_LPDDR: return "scaleup_lpddr";
    }
    return "unknown";
}

MemoryTier MemoryTierFromString(const std::string& str)
{
    if (str == "hbm" || str == "HBM") return MemoryTier::HBM;
    if (str == "host_dram" || str == "host-dram" || str == "dram") return MemoryTier::HOST_DRAM;
    if (str == "ssd" || str == "SSD") return MemoryTier::SSD;
    if (str == "scaleup_lpddr" || str == "lpddr") return MemoryTier::SCALEUP_LPDDR;
    return MemoryTier::HOST_DRAM;
}

std::string OverflowPolicyToString(OverflowPolicy p)
{
    return (p == OverflowPolicy::REJECT) ? "reject" : "offload_lru";
}

OverflowPolicy OverflowPolicyFromString(const std::string& str)
{
    if (str == "reject" || str == "REJECT") return OverflowPolicy::REJECT;
    return OverflowPolicy::OFFLOAD_LRU;
}

} // namespace ns3
