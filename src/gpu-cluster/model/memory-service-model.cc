/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 */

#include "memory-service-model.h"

#include "ns3/log.h"
#include "ns3/simulator.h"
#include "ns3/uinteger.h"
#include "ns3/double.h"

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("MemoryServiceModel");

NS_OBJECT_ENSURE_REGISTERED(MemoryServiceModel);

TypeId
MemoryServiceModel::GetTypeId()
{
    static TypeId tid = TypeId("ns3::MemoryServiceModel")
        .SetParent<Object>()
        .SetGroupName("GpuCluster")
        .AddConstructor<MemoryServiceModel>()
        .AddAttribute("ServiceLatency",
                      "Per-request service latency overhead",
                      TimeValue(NanoSeconds(100)),
                      MakeTimeAccessor(&MemoryServiceModel::m_serviceLatency),
                      MakeTimeChecker())
        .AddAttribute("Bandwidth",
                      "Memory bandwidth in bytes per second (0 = unlimited)",
                      UintegerValue(0),
                      MakeUintegerAccessor(&MemoryServiceModel::m_bandwidth),
                      MakeUintegerChecker<uint64_t>())
        .AddAttribute("MaxQueueDepth",
                      "Maximum request queue depth (0 = unlimited)",
                      UintegerValue(0),
                      MakeUintegerAccessor(&MemoryServiceModel::m_maxQueueDepth),
                      MakeUintegerChecker<uint32_t>())
        .AddTraceSource("RequestServiced",
                        "A memory request was serviced",
                        MakeTraceSourceAccessor(&MemoryServiceModel::m_requestServicedTrace),
                        "ns3::MemoryServiceModel::RequestServicedTracedCallback")
        .AddTraceSource("RequestDropped",
                        "A memory request was dropped (queue full)",
                        MakeTraceSourceAccessor(&MemoryServiceModel::m_requestDroppedTrace),
                        "ns3::MemoryServiceModel::RequestDroppedTracedCallback");
    return tid;
}

MemoryServiceModel::MemoryServiceModel()
    : m_serviceLatency(NanoSeconds(100)),
      m_bandwidth(0),
      m_maxQueueDepth(0),
      m_busy(false),
      m_totalServiced(0),
      m_totalDropped(0)
{
    NS_LOG_FUNCTION(this);
}

MemoryServiceModel::~MemoryServiceModel()
{
    NS_LOG_FUNCTION(this);
}

void
MemoryServiceModel::DoDispose()
{
    NS_LOG_FUNCTION(this);
    if (m_currentServiceEvent.IsPending())
    {
        Simulator::Cancel(m_currentServiceEvent);
    }
    while (!m_requestQueue.empty())
    {
        m_requestQueue.pop();
    }
    Object::DoDispose();
}

bool
MemoryServiceModel::SubmitRequest(uint16_t sourceRank, uint64_t address, uint32_t size,
                                   MemoryRequestType type)
{
    NS_LOG_FUNCTION(this << sourceRank << address << size << static_cast<int>(type));

    // Check queue depth limit
    if (m_maxQueueDepth > 0 && m_requestQueue.size() >= m_maxQueueDepth)
    {
        NS_LOG_DEBUG("Memory request dropped: queue full (depth=" << m_requestQueue.size() << ")");
        m_totalDropped++;
        m_requestDroppedTrace(sourceRank, address, size);
        return false;
    }

    MemoryRequest req;
    req.sourceRank = sourceRank;
    req.address = address;
    req.size = size;
    req.type = type;

    m_requestQueue.push(req);

    if (!m_busy)
    {
        ServiceNextRequest();
    }
    return true;
}

void
MemoryServiceModel::SetCompletionCallback(CompletionCallback cb)
{
    m_completionCallback = cb;
}

void
MemoryServiceModel::SetServiceLatency(Time latency)
{
    m_serviceLatency = latency;
}

Time
MemoryServiceModel::GetServiceLatency() const
{
    return m_serviceLatency;
}

void
MemoryServiceModel::SetBandwidth(uint64_t bytesPerSecond)
{
    m_bandwidth = bytesPerSecond;
}

uint64_t
MemoryServiceModel::GetBandwidth() const
{
    return m_bandwidth;
}

void
MemoryServiceModel::SetMaxQueueDepth(uint32_t depth)
{
    m_maxQueueDepth = depth;
}

uint32_t
MemoryServiceModel::GetMaxQueueDepth() const
{
    return m_maxQueueDepth;
}

uint32_t
MemoryServiceModel::GetQueueDepth() const
{
    return m_requestQueue.size();
}

bool
MemoryServiceModel::IsQueueFull() const
{
    if (m_maxQueueDepth == 0) return false;
    return m_requestQueue.size() >= m_maxQueueDepth;
}

uint64_t
MemoryServiceModel::GetTotalRequestsServiced() const
{
    return m_totalServiced;
}

uint64_t
MemoryServiceModel::GetTotalRequestsDropped() const
{
    return m_totalDropped;
}

void
MemoryServiceModel::ServiceNextRequest()
{
    if (m_requestQueue.empty())
    {
        m_busy = false;
        return;
    }

    m_busy = true;
    MemoryRequest req = m_requestQueue.front();
    m_requestQueue.pop();

    // Compute service time: fixed latency + transfer time
    Time transferTime = Time(0);
    if (m_bandwidth > 0 && req.size > 0)
    {
        transferTime = Seconds(static_cast<double>(req.size) / static_cast<double>(m_bandwidth));
    }
    Time totalTime = m_serviceLatency + transferTime;

    NS_LOG_DEBUG("Servicing memory request: srcRank=" << req.sourceRank
                 << " addr=0x" << std::hex << req.address << std::dec
                 << " size=" << req.size << " type=" << static_cast<int>(req.type)
                 << " serviceTime=" << totalTime.GetNanoSeconds() << "ns");

    m_currentServiceEvent = Simulator::Schedule(totalTime,
                                                  &MemoryServiceModel::OnRequestComplete,
                                                  this, req);
}

void
MemoryServiceModel::OnRequestComplete(MemoryRequest req)
{
    NS_LOG_FUNCTION(this << req.sourceRank << req.address << req.size);

    m_totalServiced++;
    m_requestServicedTrace(req.sourceRank, req.address, req.size);

    if (!m_completionCallback.IsNull())
    {
        m_completionCallback(req.sourceRank, req.address, req.size, req.type);
    }

    // Service next request if any
    ServiceNextRequest();
}

} // namespace ns3
