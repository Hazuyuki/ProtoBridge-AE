/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 *
 * Memory Access Traffic Generator
 */

#ifndef MEMORY_ACCESS_TRAFFIC_H
#define MEMORY_ACCESS_TRAFFIC_H

#include "traffic-pattern.h"
#include "fabric-header.h"

#include "ns3/packet.h"
#include "ns3/event-id.h"
#include "ns3/nstime.h"

#include <cstdint>
#include <queue>

namespace ns3
{

/**
 * @ingroup gpu-cluster
 * @brief Memory access pattern type
 */
enum class MemoryAccessPattern : uint8_t
{
    SEQUENTIAL = 0,  ///< Sequential address access
    RANDOM = 1,      ///< Random address access
    STRIDED = 2      ///< Strided address access
};

/**
 * @ingroup gpu-cluster
 * @brief Memory access traffic generator
 *
 * Generates MEMORY_READ/WRITE traffic to a Memory endpoint.
 * Tracks outstanding reads for response matching.
 */
class MemoryAccessTraffic : public TrafficPattern
{
  public:
    static TypeId GetTypeId();

    MemoryAccessTraffic();
    ~MemoryAccessTraffic() override;

    void SetMemoryRank(uint16_t rank);
    uint16_t GetMemoryRank() const;

    void SetAccessPattern(MemoryAccessPattern pattern);
    MemoryAccessPattern GetAccessPattern() const;

    void SetReadRatio(double ratio);
    double GetReadRatio() const;

    void SetAccessSize(uint32_t size);
    uint32_t GetAccessSize() const;

    void SetMaxAccesses(uint32_t count);
    uint32_t GetMaxAccesses() const;

    void SetInterval(Time interval);
    Time GetInterval() const;

    void SetBaseAddress(uint64_t addr);
    uint64_t GetBaseAddress() const;

    void SetStride(uint64_t stride);
    uint64_t GetStride() const;

    uint32_t GetReadsIssued() const;
    uint32_t GetWritesIssued() const;
    uint32_t GetOutstandingReads() const;
    uint32_t GetReadsCompleted() const;

  protected:
    void DoStart() override;
    void DoStop() override;

  private:
    void DoAccess();
    void ScheduleNext();
    void OnMemoryResponse(uint16_t rank, Ptr<Packet> packet, FabricHeader header);

    uint16_t m_memoryRank;
    uint8_t m_accessPattern;    ///< MemoryAccessPattern as uint8_t
    double m_readRatio;
    uint32_t m_accessSize;
    uint32_t m_maxAccesses;
    Time m_interval;
    uint64_t m_baseAddress;
    uint64_t m_stride;

    uint32_t m_readsIssued;
    uint32_t m_writesIssued;
    uint32_t m_accessCount;
    uint64_t m_nextAddress;
    uint32_t m_outstandingReads;
    uint32_t m_readsCompleted;

    EventId m_accessEvent;
};

} // namespace ns3

#endif /* MEMORY_ACCESS_TRAFFIC_H */
