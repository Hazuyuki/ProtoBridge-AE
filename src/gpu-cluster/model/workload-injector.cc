/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 */

#include "workload-injector.h"
#include "fabric-endpoint.h"

#include "ns3/log.h"
#include "ns3/simulator.h"
#include "ns3/random-variable-stream.h"
#include "ns3/uinteger.h"

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("WorkloadInjector");

NS_OBJECT_ENSURE_REGISTERED(WorkloadInjector);

TypeId
WorkloadInjector::GetTypeId()
{
    static TypeId tid = TypeId("ns3::WorkloadInjector")
                            .SetParent<Object>()
                            .SetGroupName("GpuCluster")
                            .AddConstructor<WorkloadInjector>()
                            .AddAttribute("LaunchDelay",
                                          "NCCL launch delay (includes kernel launch + synchronization)",
                                          TimeValue(MicroSeconds(50)),  // Default 50µs based on A800 benchmarks
                                          MakeTimeAccessor(&WorkloadInjector::m_launchDelay),
                                          MakeTimeChecker())
                            .AddAttribute("BarrierDelay",
                                          "Barrier synchronization delay per step",
                                          TimeValue(MicroSeconds(5)),  // Default 5µs per step
                                          MakeTimeAccessor(&WorkloadInjector::m_barrierDelay),
                                          MakeTimeChecker())
                            .AddAttribute("MaxIterations",
                                          "Maximum number of iterations (0 = infinite)",
                                          UintegerValue(1),
                                          MakeUintegerAccessor(&WorkloadInjector::m_maxIterations),
                                          MakeUintegerChecker<uint32_t>())
                            .AddAttribute("NumGpus",
                                          "Number of GPUs in the collective",
                                          UintegerValue(4),
                                          MakeUintegerAccessor(&WorkloadInjector::m_numGpus),
                                          MakeUintegerChecker<uint32_t>())
                            .AddAttribute("EffectiveBandwidth",
                                          "Effective NVLink bandwidth for All-Reduce (GB/s)",
                                          UintegerValue(147),  // 147 GB/s calibrated for 4-GPU A800 Ring All-Reduce
                                          MakeUintegerAccessor(&WorkloadInjector::m_effectiveBandwidthGBps),
                                          MakeUintegerChecker<uint64_t>())
                            .AddTraceSource("PhaseChange",
                                            "Phase change notification",
                                            MakeTraceSourceAccessor(&WorkloadInjector::m_phaseTrace),
                                            "ns3::WorkloadInjector::PhaseTraceCallback")
                            .AddTraceSource("LaunchDelay",
                                            "Launch delay for each phase",
                                            MakeTraceSourceAccessor(&WorkloadInjector::m_launchDelayTrace),
                                            "ns3::WorkloadInjector::LaunchDelayTraceCallback");
    return tid;
}

WorkloadInjector::WorkloadInjector()
    : m_launchMode(NcclLaunchMode::PERSISTENT_KERNEL),
      m_launchDelay(MicroSeconds(50)),  // Based on A800 benchmarks
      m_barrierDelay(MicroSeconds(5)),   // Per-step barrier
      m_currentPhase(0),
      m_currentIteration(0),
      m_maxIterations(1),
      m_numGpus(4),
      m_effectiveBandwidthGBps(147),  // 147 GB/s calibrated for 4-GPU A800 Ring All-Reduce
      m_running(false)
{
    NS_LOG_FUNCTION(this);
}

WorkloadInjector::~WorkloadInjector()
{
    NS_LOG_FUNCTION(this);
}

void
WorkloadInjector::DoDispose()
{
    NS_LOG_FUNCTION(this);
    Stop();
    m_endpoint = nullptr;
    m_phases.clear();
    Object::DoDispose();
}

void
WorkloadInjector::SetEndpoint(Ptr<FabricEndpoint> endpoint)
{
    NS_LOG_FUNCTION(this << endpoint);
    m_endpoint = endpoint;
}

Ptr<FabricEndpoint>
WorkloadInjector::GetEndpoint() const
{
    return m_endpoint;
}

void
WorkloadInjector::SetLaunchMode(NcclLaunchMode mode)
{
    NS_LOG_FUNCTION(this << static_cast<int>(mode));
    m_launchMode = mode;
    // Update launch delay to default for this mode
    m_launchDelay = GetDefaultLaunchDelay(mode);
}

NcclLaunchMode
WorkloadInjector::GetLaunchMode() const
{
    return m_launchMode;
}

void
WorkloadInjector::SetLaunchDelay(Time delay)
{
    NS_LOG_FUNCTION(this << delay);
    m_launchDelay = delay;
}

Time
WorkloadInjector::GetLaunchDelay() const
{
    return m_launchDelay;
}

void
WorkloadInjector::SetBarrierDelay(Time delay)
{
    NS_LOG_FUNCTION(this << delay);
    m_barrierDelay = delay;
}

Time
WorkloadInjector::GetBarrierDelay() const
{
    return m_barrierDelay;
}

void
WorkloadInjector::AddPhase(const WorkloadPhase& phase)
{
    NS_LOG_FUNCTION(this);
    m_phases.push_back(phase);
}

void
WorkloadInjector::ClearPhases()
{
    NS_LOG_FUNCTION(this);
    m_phases.clear();
    m_currentPhase = 0;
}

uint32_t
WorkloadInjector::GetNPhases() const
{
    return static_cast<uint32_t>(m_phases.size());
}

void
WorkloadInjector::Start()
{
    NS_LOG_FUNCTION(this);

    if (m_phases.empty())
    {
        NS_LOG_WARN("No phases defined, nothing to execute");
        return;
    }

    if (!m_endpoint)
    {
        NS_LOG_ERROR("No GPU endpoint set");
        return;
    }

    m_running = true;
    m_currentPhase = 0;
    m_currentIteration = 0;

    NS_LOG_INFO("Starting workload execution with " << m_phases.size() << " phases");

    ExecutePhase();
}

void
WorkloadInjector::Stop()
{
    NS_LOG_FUNCTION(this);

    if (m_currentEvent.IsPending())
    {
        m_currentEvent.Cancel();
    }
    m_running = false;
}

bool
WorkloadInjector::IsRunning() const
{
    return m_running;
}

void
WorkloadInjector::SetPhaseCompleteCallback(PhaseCompleteCallback cb)
{
    m_phaseCompleteCallback = cb;
}

void
WorkloadInjector::SetWorkloadCompleteCallback(WorkloadCompleteCallback cb)
{
    m_workloadCompleteCallback = cb;
}

void
WorkloadInjector::SetIterations(uint32_t iterations)
{
    NS_LOG_FUNCTION(this << iterations);
    m_maxIterations = iterations;
}

uint32_t
WorkloadInjector::GetCurrentPhase() const
{
    return m_currentPhase;
}

uint32_t
WorkloadInjector::GetCurrentIteration() const
{
    return m_currentIteration;
}

void
WorkloadInjector::SetNumGpus(uint32_t numGpus)
{
    NS_LOG_FUNCTION(this << numGpus);
    m_numGpus = numGpus;
}

uint32_t
WorkloadInjector::GetNumGpus() const
{
    return m_numGpus;
}

void
WorkloadInjector::SetEffectiveBandwidth(uint64_t bandwidthGBps)
{
    NS_LOG_FUNCTION(this << bandwidthGBps);
    m_effectiveBandwidthGBps = bandwidthGBps;
}

uint64_t
WorkloadInjector::GetEffectiveBandwidth() const
{
    return m_effectiveBandwidthGBps;
}

void
WorkloadInjector::ExecutePhase()
{
    NS_LOG_FUNCTION(this << m_currentPhase);

    if (!m_running || m_currentPhase >= m_phases.size())
    {
        return;
    }

    const WorkloadPhase& phase = m_phases[m_currentPhase];
    m_phaseTrace(m_currentPhase, m_currentIteration);

    if (phase.isCompute)
    {
        NS_LOG_INFO("Phase " << m_currentPhase << ": Compute for " << phase.duration);

        // Add launch delay before compute
        Time totalDelay = m_launchDelay + phase.duration;
        m_launchDelayTrace(m_currentPhase, m_launchDelay);

        m_currentEvent = Simulator::Schedule(totalDelay,
                                             &WorkloadInjector::OnComputeComplete,
                                             this);
    }
    else
    {
        NS_LOG_INFO("Phase " << m_currentPhase << ": Communication (" << phase.dataSize << " bytes)");

        // Add launch delay before communication
        Time totalDelay = m_launchDelay + m_barrierDelay;
        m_launchDelayTrace(m_currentPhase, m_launchDelay);

        m_currentEvent = Simulator::Schedule(totalDelay,
                                             &WorkloadInjector::OnCommComplete,
                                             this);
    }
}

void
WorkloadInjector::OnComputeComplete()
{
    NS_LOG_FUNCTION(this);

    if (!m_running)
    {
        return;
    }

    if (!m_phaseCompleteCallback.IsNull())
    {
        m_phaseCompleteCallback(m_currentPhase);
    }

    ScheduleNextPhase();
}

void
WorkloadInjector::OnCommComplete()
{
    NS_LOG_FUNCTION(this);

    if (!m_running)
    {
        return;
    }

    const WorkloadPhase& phase = m_phases[m_currentPhase];

    // Send collective operation through the endpoint
    if (m_endpoint)
    {
        FabricPacketType pktType = ToFabricPacketType(phase.collective);

        // For now, send to all ranks (broadcast)
        // In a real implementation, this would coordinate with other endpoints
        std::vector<uint8_t> dummyData(phase.dataSize, 0);
        m_endpoint->SendCollective(pktType, 0xFFFF, dummyData.data(), phase.dataSize);
    }

    // Calculate transfer time based on collective type
    if (m_numGpus > 1 && phase.dataSize > 0 && m_effectiveBandwidthGBps > 0)
    {
        double transferTimeSec = 0;
        uint32_t numSteps = 0;

        switch (phase.collective)
        {
            case CollectiveType::ALLREDUCE:
                // Ring All-Reduce: T = 2*(N-1)/N * Size / BW + 2*(N-1) steps
                {
                    double ringFactor = 2.0 * (m_numGpus - 1) / m_numGpus;
                    transferTimeSec = ringFactor * phase.dataSize / (m_effectiveBandwidthGBps * 1e9);
                    numSteps = 2 * (m_numGpus - 1);
                }
                break;

            case CollectiveType::ALLGATHER:
                // Ring All-Gather: T = (N-1)/N * Size / BW + (N-1) steps
                {
                    double ringFactor = static_cast<double>(m_numGpus - 1) / m_numGpus;
                    transferTimeSec = ringFactor * phase.dataSize / (m_effectiveBandwidthGBps * 1e9);
                    numSteps = m_numGpus - 1;
                }
                break;

            case CollectiveType::REDUCESCATTER:
                // Ring Reduce-Scatter: T = (N-1)/N * Size / BW + (N-1) steps
                {
                    double ringFactor = static_cast<double>(m_numGpus - 1) / m_numGpus;
                    transferTimeSec = ringFactor * phase.dataSize / (m_effectiveBandwidthGBps * 1e9);
                    numSteps = m_numGpus - 1;
                }
                break;

            case CollectiveType::ALLTOALL:
                // All-to-All: T = (N-1)/N * Size / BW + (N-1) steps
                {
                    double ringFactor = static_cast<double>(m_numGpus - 1) / m_numGpus;
                    transferTimeSec = ringFactor * phase.dataSize / (m_effectiveBandwidthGBps * 1e9);
                    numSteps = m_numGpus - 1;
                }
                break;

            case CollectiveType::BROADCAST:
                // Broadcast: T = Size / BW + 1 step
                transferTimeSec = static_cast<double>(phase.dataSize) / (m_effectiveBandwidthGBps * 1e9);
                numSteps = 1;
                break;

            case CollectiveType::P2P:
                // Point-to-point (PD-split KV transfer): single-hop send,
                // T = Size / BW, 1 step. rootRank is the peer rank.
                transferTimeSec = static_cast<double>(phase.dataSize) / (m_effectiveBandwidthGBps * 1e9);
                numSteps = 1;
                break;

            default:
                // Default: Ring All-Reduce formula
                {
                    double ringFactor = 2.0 * (m_numGpus - 1) / m_numGpus;
                    transferTimeSec = ringFactor * phase.dataSize / (m_effectiveBandwidthGBps * 1e9);
                    numSteps = 2 * (m_numGpus - 1);
                }
                break;
        }

        Time stepOverhead = m_barrierDelay * numSteps;
        Time transferTime = Seconds(transferTimeSec) + stepOverhead;

        NS_LOG_INFO("Collective " << static_cast<int>(phase.collective)
                     << ": size=" << phase.dataSize
                     << " bytes, transfer_time=" << transferTime.GetMicroSeconds()
                     << " µs (data=" << transferTimeSec * 1e6 << " µs + steps="
                     << stepOverhead.GetMicroSeconds() << " µs)");

        // Schedule next phase after transfer completes
        m_currentEvent = Simulator::Schedule(transferTime,
                                             &WorkloadInjector::OnTransferComplete,
                                             this);
        return;
    }

    if (!m_phaseCompleteCallback.IsNull())
    {
        m_phaseCompleteCallback(m_currentPhase);
    }

    ScheduleNextPhase();
}

void
WorkloadInjector::OnTransferComplete()
{
    NS_LOG_FUNCTION(this);

    if (!m_running)
    {
        return;
    }

    if (!m_phaseCompleteCallback.IsNull())
    {
        m_phaseCompleteCallback(m_currentPhase);
    }

    ScheduleNextPhase();
}

void
WorkloadInjector::ScheduleNextPhase()
{
    NS_LOG_FUNCTION(this);

    m_currentPhase++;

    if (m_currentPhase >= m_phases.size())
    {
        // Completed one iteration
        m_currentIteration++;
        NS_LOG_INFO("Completed iteration " << m_currentIteration);

        // Check if we should continue
        if (m_maxIterations == 0 || m_currentIteration < m_maxIterations)
        {
            m_currentPhase = 0;
            Simulator::Schedule(m_barrierDelay, &WorkloadInjector::ExecutePhase, this);
        }
        else
        {
            // Workload complete
            NS_LOG_INFO("Workload complete after " << m_currentIteration << " iterations");
            m_running = false;
            if (!m_workloadCompleteCallback.IsNull())
            {
                m_workloadCompleteCallback();
            }
        }
    }
    else
    {
        ExecutePhase();
    }
}

Time
WorkloadInjector::GetDefaultLaunchDelay(NcclLaunchMode mode) const
{
    switch (mode)
    {
        case NcclLaunchMode::PERSISTENT_KERNEL:
            // ~50µs for A800 NVLink (includes kernel launch + sync + protocol setup)
            return MicroSeconds(50);
        case NcclLaunchMode::TRADITIONAL:
            // ~60µs for traditional launch (higher overhead)
            return MicroSeconds(60);
        default:
            return MicroSeconds(50);
    }
}

FabricPacketType
WorkloadInjector::ToFabricPacketType(CollectiveType type) const
{
    switch (type)
    {
        case CollectiveType::ALLREDUCE:
            return FabricPacketType::ALLREDUCE;
        case CollectiveType::ALLGATHER:
            return FabricPacketType::ALLGATHER;
        case CollectiveType::ALLTOALL:
            return FabricPacketType::ALLTOALL;
        case CollectiveType::REDUCESCATTER:
            return FabricPacketType::REDUCESCATTER;
        case CollectiveType::BROADCAST:
            return FabricPacketType::BROADCAST;
        case CollectiveType::P2P:
            return FabricPacketType::P2P;
        default:
            return FabricPacketType::DATA;
    }
}

} // namespace ns3
