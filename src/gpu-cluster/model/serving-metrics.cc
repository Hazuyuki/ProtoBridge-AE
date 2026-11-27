/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 */

#include "serving-metrics.h"

#include "ns3/log.h"
#include "ns3/simulator.h"
#include "ns3/uinteger.h"

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("ServingMetrics");

NS_OBJECT_ENSURE_REGISTERED(ServingMetrics);

TypeId
ServingMetrics::GetTypeId()
{
    static TypeId tid = TypeId("ns3::ServingMetrics")
        .SetParent<Object>()
        .SetGroupName("GpuCluster")
        .AddConstructor<ServingMetrics>()
        .AddAttribute("SloThreshold",
                      "SLO latency threshold for violation detection",
                      TimeValue(MilliSeconds(100)),
                      MakeTimeAccessor(&ServingMetrics::m_sloThreshold),
                      MakeTimeChecker())
        .AddTraceSource("Ttft",
                        "Time to first token",
                        MakeTraceSourceAccessor(&ServingMetrics::m_ttftTrace),
                        "ns3::ServingMetrics::TtftTracedCallback")
        .AddTraceSource("Tpot",
                        "Time per output token",
                        MakeTraceSourceAccessor(&ServingMetrics::m_tpotTrace),
                        "ns3::ServingMetrics::TpotTracedCallback")
        .AddTraceSource("SloViolation",
                        "SLO violation event",
                        MakeTraceSourceAccessor(&ServingMetrics::m_sloViolationTrace),
                        "ns3::ServingMetrics::SloViolationTracedCallback");
    return tid;
}

ServingMetrics::ServingMetrics()
    : m_sloThreshold(MilliSeconds(100)),
      m_totalCompleted(0),
      m_totalViolations(0),
      m_totalTpot(Seconds(0)),
      m_totalTokens(0),
      m_totalNetworkDelay(Seconds(0)),
      m_totalMemoryDelay(Seconds(0)),
      m_totalComputeDelay(Seconds(0)),
      m_delaySamples(0)
{
}

ServingMetrics::~ServingMetrics()
{
}

void
ServingMetrics::DoDispose()
{
    Clear();
    Object::DoDispose();
}

void
ServingMetrics::RecordRequestArrival(uint32_t requestId)
{
    NS_LOG_FUNCTION(this << requestId);
    RequestRecord& rec = m_requests[requestId];
    rec.arrivalTime = Simulator::Now();
    rec.firstTokenRecorded = false;
    rec.completed = false;
    rec.tokenCount = 0;
    rec.delaysRecorded = false;
}

void
ServingMetrics::RecordFirstToken(uint32_t requestId)
{
    NS_LOG_FUNCTION(this << requestId);
    auto it = m_requests.find(requestId);
    if (it == m_requests.end()) return;

    RequestRecord& rec = it->second;
    if (!rec.firstTokenRecorded)
    {
        rec.firstTokenTime = Simulator::Now();
        rec.lastTokenTime = Simulator::Now();
        rec.firstTokenRecorded = true;
        rec.tokenCount = 1;

        Time ttft = rec.firstTokenTime - rec.arrivalTime;
        m_ttftTrace(requestId, ttft);
    }
}

void
ServingMetrics::RecordToken(uint32_t requestId)
{
    NS_LOG_FUNCTION(this << requestId);
    auto it = m_requests.find(requestId);
    if (it == m_requests.end()) return;

    RequestRecord& rec = it->second;
    if (!rec.firstTokenRecorded)
    {
        RecordFirstToken(requestId);
        return;
    }

    rec.tokenCount++;
    Time now = Simulator::Now();
    Time interToken = now - rec.lastTokenTime;
    rec.lastTokenTime = now;

    m_tpotTrace(requestId, interToken);
}

void
ServingMetrics::RecordRequestComplete(uint32_t requestId)
{
    NS_LOG_FUNCTION(this << requestId);
    auto it = m_requests.find(requestId);
    if (it == m_requests.end()) return;

    RequestRecord& rec = it->second;
    if (rec.completed) return;

    rec.completionTime = Simulator::Now();
    rec.completed = true;
    m_totalCompleted++;

    // Compute TPOT for this request
    if (rec.tokenCount > 1 && rec.firstTokenRecorded)
    {
        Time decodeDuration = rec.completionTime - rec.firstTokenTime;
        int64_t tpotNs = decodeDuration.GetNanoSeconds() / (rec.tokenCount - 1);
        m_totalTpot += NanoSeconds(tpotNs);
        m_totalTokens += (rec.tokenCount - 1);
    }

    // Check SLO violation (based on TTFT)
    if (rec.firstTokenRecorded)
    {
        Time ttft = rec.firstTokenTime - rec.arrivalTime;
        bool violated = ttft > m_sloThreshold;
        if (violated)
        {
            m_totalViolations++;
        }
        m_sloViolationTrace(requestId, violated);
    }

    // Add delay decomposition to totals
    if (rec.delaysRecorded)
    {
        m_totalNetworkDelay += rec.delays.networkDelay;
        m_totalMemoryDelay += rec.delays.memoryDelay;
        m_totalComputeDelay += rec.delays.computeDelay;
        m_delaySamples++;
    }
}

void
ServingMetrics::RecordDelayDecomposition(uint32_t requestId, Time networkDelay,
                                           Time memoryDelay, Time computeDelay)
{
    NS_LOG_FUNCTION(this << requestId << networkDelay << memoryDelay << computeDelay);
    auto it = m_requests.find(requestId);
    if (it == m_requests.end()) return;

    RequestRecord& rec = it->second;
    rec.delays.networkDelay = networkDelay;
    rec.delays.memoryDelay = memoryDelay;
    rec.delays.computeDelay = computeDelay;
    rec.delaysRecorded = true;
}

void
ServingMetrics::SetSloThreshold(Time threshold)
{
    m_sloThreshold = threshold;
}

Time
ServingMetrics::GetSloThreshold() const
{
    return m_sloThreshold;
}

Time
ServingMetrics::GetTtft(uint32_t requestId) const
{
    auto it = m_requests.find(requestId);
    if (it != m_requests.end() && it->second.firstTokenRecorded)
    {
        return it->second.firstTokenTime - it->second.arrivalTime;
    }
    return Time(0);
}

Time
ServingMetrics::GetAverageTpot() const
{
    if (m_totalTokens == 0) return Time(0);
    return NanoSeconds(m_totalTpot.GetNanoSeconds() / static_cast<double>(m_totalTokens));
}

double
ServingMetrics::GetSloViolationRate() const
{
    if (m_totalCompleted == 0) return 0.0;
    return static_cast<double>(m_totalViolations) / static_cast<double>(m_totalCompleted);
}

ServingMetrics::DelayDecomposition
ServingMetrics::GetAverageDelays() const
{
    DelayDecomposition result;
    if (m_delaySamples == 0)
    {
        result.networkDelay = Time(0);
        result.memoryDelay = Time(0);
        result.computeDelay = Time(0);
        return result;
    }

    result.networkDelay = NanoSeconds(m_totalNetworkDelay.GetNanoSeconds() / m_delaySamples);
    result.memoryDelay = NanoSeconds(m_totalMemoryDelay.GetNanoSeconds() / m_delaySamples);
    result.computeDelay = NanoSeconds(m_totalComputeDelay.GetNanoSeconds() / m_delaySamples);
    return result;
}

Time
ServingMetrics::GetTpot(uint32_t requestId) const
{
    auto it = m_requests.find(requestId);
    if (it != m_requests.end() && it->second.firstTokenRecorded && it->second.tokenCount > 1)
    {
        Time decodeDuration = it->second.completionTime - it->second.firstTokenTime;
        return NanoSeconds(decodeDuration.GetNanoSeconds() / (it->second.tokenCount - 1));
    }
    return Time(0);
}

uint32_t
ServingMetrics::GetTotalCompleted() const
{
    return m_totalCompleted;
}

uint32_t
ServingMetrics::GetTotalViolations() const
{
    return m_totalViolations;
}

void
ServingMetrics::Clear()
{
    m_requests.clear();
    m_totalCompleted = 0;
    m_totalViolations = 0;
    m_totalTpot = Time(0);
    m_totalTokens = 0;
    m_totalNetworkDelay = Time(0);
    m_totalMemoryDelay = Time(0);
    m_totalComputeDelay = Time(0);
    m_delaySamples = 0;
}

} // namespace ns3
