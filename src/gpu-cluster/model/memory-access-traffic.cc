/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 */

#include "memory-access-traffic.h"
#include "fabric-endpoint.h"

#include "ns3/log.h"
#include "ns3/simulator.h"
#include "ns3/uinteger.h"
#include "ns3/double.h"
#include "ns3/random-variable-stream.h"

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("MemoryAccessTraffic");

NS_OBJECT_ENSURE_REGISTERED(MemoryAccessTraffic);

TypeId
MemoryAccessTraffic::GetTypeId()
{
    static TypeId tid = TypeId("ns3::MemoryAccessTraffic")
                            .SetParent<TrafficPattern>()
                            .SetGroupName("GpuCluster")
                            .AddConstructor<MemoryAccessTraffic>()
                            .AddAttribute("MemoryRank",
                                          "Rank of the Memory endpoint",
                                          UintegerValue(0),
                                          MakeUintegerAccessor(&MemoryAccessTraffic::m_memoryRank),
                                          MakeUintegerChecker<uint16_t>())
                            .AddAttribute("ReadRatio",
                                          "Ratio of reads to total accesses (0.0-1.0)",
                                          DoubleValue(0.8),
                                          MakeDoubleAccessor(&MemoryAccessTraffic::m_readRatio),
                                          MakeDoubleChecker<double>(0.0, 1.0))
                            .AddAttribute("AccessSize",
                                          "Size of each memory access in bytes",
                                          UintegerValue(64),
                                          MakeUintegerAccessor(&MemoryAccessTraffic::m_accessSize),
                                          MakeUintegerChecker<uint32_t>())
                            .AddAttribute("MaxAccesses",
                                          "Maximum number of accesses (0 = unlimited)",
                                          UintegerValue(0),
                                          MakeUintegerAccessor(&MemoryAccessTraffic::m_maxAccesses),
                                          MakeUintegerChecker<uint32_t>())
                            .AddAttribute("Interval",
                                          "Time between memory accesses",
                                          TimeValue(NanoSeconds(100)),
                                          MakeTimeAccessor(&MemoryAccessTraffic::m_interval),
                                          MakeTimeChecker())
                            .AddAttribute("BaseAddress",
                                          "Base address for memory accesses",
                                          UintegerValue(0),
                                          MakeUintegerAccessor(&MemoryAccessTraffic::m_baseAddress),
                                          MakeUintegerChecker<uint64_t>())
                            .AddAttribute("Stride",
                                          "Stride for strided access pattern",
                                          UintegerValue(64),
                                          MakeUintegerAccessor(&MemoryAccessTraffic::m_stride),
                                          MakeUintegerChecker<uint64_t>());
    return tid;
}

MemoryAccessTraffic::MemoryAccessTraffic()
    : m_memoryRank(0),
      m_accessPattern(static_cast<uint8_t>(MemoryAccessPattern::SEQUENTIAL)),
      m_readRatio(0.8),
      m_accessSize(64),
      m_maxAccesses(0),
      m_interval(NanoSeconds(100)),
      m_baseAddress(0),
      m_stride(64),
      m_readsIssued(0),
      m_writesIssued(0),
      m_accessCount(0),
      m_nextAddress(0),
      m_outstandingReads(0),
      m_readsCompleted(0)
{
}

MemoryAccessTraffic::~MemoryAccessTraffic()
{
}

void
MemoryAccessTraffic::SetMemoryRank(uint16_t rank)
{
    m_memoryRank = rank;
}

uint16_t
MemoryAccessTraffic::GetMemoryRank() const
{
    return m_memoryRank;
}

void
MemoryAccessTraffic::SetAccessPattern(MemoryAccessPattern pattern)
{
    m_accessPattern = static_cast<uint8_t>(pattern);
}

MemoryAccessPattern
MemoryAccessTraffic::GetAccessPattern() const
{
    return static_cast<MemoryAccessPattern>(m_accessPattern);
}

void
MemoryAccessTraffic::SetReadRatio(double ratio)
{
    m_readRatio = ratio;
}

double
MemoryAccessTraffic::GetReadRatio() const
{
    return m_readRatio;
}

void
MemoryAccessTraffic::SetAccessSize(uint32_t size)
{
    m_accessSize = size;
}

uint32_t
MemoryAccessTraffic::GetAccessSize() const
{
    return m_accessSize;
}

void
MemoryAccessTraffic::SetMaxAccesses(uint32_t count)
{
    m_maxAccesses = count;
}

uint32_t
MemoryAccessTraffic::GetMaxAccesses() const
{
    return m_maxAccesses;
}

void
MemoryAccessTraffic::SetInterval(Time interval)
{
    m_interval = interval;
}

Time
MemoryAccessTraffic::GetInterval() const
{
    return m_interval;
}

void
MemoryAccessTraffic::SetBaseAddress(uint64_t addr)
{
    m_baseAddress = addr;
}

uint64_t
MemoryAccessTraffic::GetBaseAddress() const
{
    return m_baseAddress;
}

void
MemoryAccessTraffic::SetStride(uint64_t stride)
{
    m_stride = stride;
}

uint64_t
MemoryAccessTraffic::GetStride() const
{
    return m_stride;
}

uint32_t
MemoryAccessTraffic::GetReadsIssued() const
{
    return m_readsIssued;
}

uint32_t
MemoryAccessTraffic::GetWritesIssued() const
{
    return m_writesIssued;
}

uint32_t
MemoryAccessTraffic::GetOutstandingReads() const
{
    return m_outstandingReads;
}

void
MemoryAccessTraffic::DoStart()
{
    NS_LOG_FUNCTION(this);
    m_readsIssued = 0;
    m_writesIssued = 0;
    m_accessCount = 0;
    m_nextAddress = m_baseAddress;
    m_outstandingReads = 0;
    m_readsCompleted = 0;

    // Register receive callback to track memory responses
    if (m_endpoint)
    {
        m_endpoint->SetReceiveCallback(
            MakeCallback(&MemoryAccessTraffic::OnMemoryResponse, this));
    }

    DoAccess();
}

void
MemoryAccessTraffic::DoStop()
{
    NS_LOG_FUNCTION(this);
    if (m_accessEvent.IsPending())
    {
        Simulator::Cancel(m_accessEvent);
    }
}

void
MemoryAccessTraffic::DoAccess()
{
    if (!m_running || !m_endpoint)
    {
        return;
    }

    if (m_maxAccesses > 0 && m_accessCount >= m_maxAccesses)
    {
        NotifyComplete();
        return;
    }

    // Determine address based on access pattern
    uint64_t addr = m_nextAddress;
    switch (GetAccessPattern())
    {
        case MemoryAccessPattern::SEQUENTIAL:
            m_nextAddress += m_accessSize;
            break;
        case MemoryAccessPattern::STRIDED:
            m_nextAddress += m_stride;
            break;
        case MemoryAccessPattern::RANDOM:
            // Simple pseudo-random using access count as seed offset
            m_nextAddress = m_baseAddress +
                            ((m_accessCount * 2654435761ULL) % (1ULL << 20)) * m_accessSize;
            addr = m_nextAddress;
            break;
    }

    // Determine read vs write based on ratio
    // Use access count for deterministic but varied pattern
    bool isRead = ((m_accessCount * 7 + 3) % 100) < static_cast<uint32_t>(m_readRatio * 100);

    if (isRead)
    {
        m_endpoint->SendMemoryRead(m_memoryRank, addr, m_accessSize);
        m_readsIssued++;
        m_outstandingReads++;
    }
    else
    {
        std::vector<uint8_t> data(m_accessSize, 0xCD);
        m_endpoint->SendMemoryWrite(m_memoryRank, addr, data.data(), m_accessSize);
        m_writesIssued++;
    }

    m_accessCount++;
    ScheduleNext();
}

void
MemoryAccessTraffic::ScheduleNext()
{
    if (!m_running)
    {
        return;
    }

    if (m_maxAccesses > 0 && m_accessCount >= m_maxAccesses)
    {
        NotifyComplete();
        return;
    }

    m_accessEvent = Simulator::Schedule(m_interval, &MemoryAccessTraffic::DoAccess, this);
}

uint32_t
MemoryAccessTraffic::GetReadsCompleted() const
{
    return m_readsCompleted;
}

void
MemoryAccessTraffic::OnMemoryResponse(uint16_t rank, Ptr<Packet> packet, FabricHeader header)
{
    if (header.GetPacketType() == FabricPacketType::MEMORY_RESP)
    {
        if (m_outstandingReads > 0)
        {
            m_outstandingReads--;
        }
        m_readsCompleted++;
    }
}

} // namespace ns3
