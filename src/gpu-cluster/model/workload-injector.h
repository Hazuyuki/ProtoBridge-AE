/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 *
 * Execution-driven Workload Injector for NCCL simulation
 */

#ifndef WORKLOAD_INJECTOR_H
#define WORKLOAD_INJECTOR_H

#include "fabric-header.h"

#include "ns3/object.h"
#include "ns3/ptr.h"
#include "ns3/callback.h"
#include "ns3/event-id.h"
#include "ns3/traced-callback.h"
#include "ns3/nstime.h"

#include <vector>
#include <functional>

namespace ns3
{

class FabricEndpoint;

/**
 * @ingroup gpu-cluster
 * @brief NCCL launch mode
 */
enum class NcclLaunchMode : uint8_t
{
    PERSISTENT_KERNEL = 0,  ///< Persistent kernel (~50µs for A800 NVLink)
    TRADITIONAL = 1         ///< Traditional launch (~60µs overhead)
};

/**
 * @ingroup gpu-cluster
 * @brief Collective operation type for workload
 */
enum class CollectiveType : uint8_t
{
    ALLREDUCE = 0,
    ALLGATHER = 1,
    ALLTOALL = 2,
    REDUCESCATTER = 3,
    BROADCAST = 4,
    REDUCE = 5,
    P2P = 6
};

/**
 * @ingroup gpu-cluster
 * @brief Workload phase definition
 */
struct WorkloadPhase
{
    bool isCompute;             ///< True if compute phase, false if communication or memory
    bool isMemory;              ///< True if memory access phase (KV cache read/write)
    Time duration;              ///< Duration of compute phase (ignored for comm)
    CollectiveType collective;  ///< Collective type (for comm phase)
    uint32_t dataSize;          ///< Data size in bytes
    uint16_t rootRank;          ///< Root rank for broadcast/reduce
    std::string memoryType;     ///< Memory type: "memory_read" or "memory_write"
};

/**
 * @ingroup gpu-cluster
 * @brief Execution-driven Workload Injector
 *
 * This class models:
 * - NCCL launch delays (persistent kernel vs traditional)
 * - Barrier synchronization overhead
 * - Computation-communication overlap patterns
 * - Collective operation scheduling
 *
 * The injector follows a phase-based execution model:
 * 1. Compute phase (simulated by delay)
 * 2. Communication phase (collective operation)
 * 3. Repeat
 */
class WorkloadInjector : public Object
{
  public:
    /**
     * @brief Get the type ID.
     * @return the object TypeId
     */
    static TypeId GetTypeId();

    WorkloadInjector();
    ~WorkloadInjector() override;

    // Delete copy constructor and assignment operator
    WorkloadInjector(const WorkloadInjector&) = delete;
    WorkloadInjector& operator=(const WorkloadInjector&) = delete;

    /**
     * @brief Set the GPU endpoint for this injector
     * @param endpoint The GPU endpoint
     */
    void SetEndpoint(Ptr<FabricEndpoint> endpoint);

    /**
     * @brief Get the GPU endpoint
     * @return The GPU endpoint
     */
    Ptr<FabricEndpoint> GetEndpoint() const;

    /**
     * @brief Set NCCL launch mode
     * @param mode Launch mode (persistent or traditional)
     */
    void SetLaunchMode(NcclLaunchMode mode);

    /**
     * @brief Get NCCL launch mode
     * @return Current launch mode
     */
    NcclLaunchMode GetLaunchMode() const;

    /**
     * @brief Set launch delay (overrides default based on mode)
     * @param delay Launch delay
     */
    void SetLaunchDelay(Time delay);

    /**
     * @brief Get launch delay
     * @return Launch delay
     */
    Time GetLaunchDelay() const;

    /**
     * @brief Set barrier synchronization delay
     * @param delay Barrier delay
     */
    void SetBarrierDelay(Time delay);

    /**
     * @brief Get barrier delay
     * @return Barrier delay
     */
    Time GetBarrierDelay() const;

    /**
     * @brief Add a workload phase
     * @param phase The phase to add
     */
    void AddPhase(const WorkloadPhase& phase);

    /**
     * @brief Clear all phases
     */
    void ClearPhases();

    /**
     * @brief Get number of phases
     * @return Number of phases
     */
    uint32_t GetNPhases() const;

    /**
     * @brief Start execution from phase 0
     */
    void Start();

    /**
     * @brief Stop execution
     */
    void Stop();

    /**
     * @brief Check if execution is running
     * @return True if running
     */
    bool IsRunning() const;

    /**
     * @brief Callback type for phase completion
     */
    typedef Callback<void, uint32_t> PhaseCompleteCallback;

    /**
     * @brief Set callback for phase completion
     * @param cb Callback function
     */
    void SetPhaseCompleteCallback(PhaseCompleteCallback cb);

    /**
     * @brief Callback type for workload completion
     */
    typedef Callback<void> WorkloadCompleteCallback;

    /**
     * @brief Set callback for workload completion
     * @param cb Callback function
     */
    void SetWorkloadCompleteCallback(WorkloadCompleteCallback cb);

    /**
     * @brief Set the number of iterations to run
     * @param iterations Number of iterations (0 = infinite)
     */
    void SetIterations(uint32_t iterations);

    /**
     * @brief Get current phase index
     * @return Current phase index
     */
    uint32_t GetCurrentPhase() const;

    /**
     * @brief Get current iteration
     * @return Current iteration
     */
    uint32_t GetCurrentIteration() const;

    /**
     * @brief Set number of GPUs for collective operations
     * @param numGpus Number of GPUs
     */
    void SetNumGpus(uint32_t numGpus);

    /**
     * @brief Get number of GPUs
     * @return Number of GPUs
     */
    uint32_t GetNumGpus() const;

    /**
     * @brief Set effective bandwidth for All-Reduce (GB/s)
     * @param bandwidthGBps Effective bandwidth in GB/s
     */
    void SetEffectiveBandwidth(uint64_t bandwidthGBps);

    /**
     * @brief Get effective bandwidth
     * @return Effective bandwidth in GB/s
     */
    uint64_t GetEffectiveBandwidth() const;

    // Traced callbacks
    typedef TracedCallback<uint32_t, uint32_t> PhaseTraceCallback;      ///< Phase index, iteration
    typedef TracedCallback<uint32_t, Time> LaunchDelayTraceCallback;    ///< Phase index, delay

  private:
    void DoDispose() override;

    /**
     * @brief Execute the current phase
     */
    void ExecutePhase();

    /**
     * @brief Handle compute phase completion
     */
    void OnComputeComplete();

    /**
     * @brief Handle communication phase completion
     */
    void OnCommComplete();

    /**
     * @brief Handle transfer completion (after Ring All-Reduce delay)
     */
    void OnTransferComplete();

    /**
     * @brief Schedule next phase
     */
    void ScheduleNextPhase();

    /**
     * @brief Get default launch delay for mode
     * @param mode Launch mode
     * @return Default delay
     */
    Time GetDefaultLaunchDelay(NcclLaunchMode mode) const;

    /**
     * @brief Map collective type to fabric packet type
     */
    FabricPacketType ToFabricPacketType(CollectiveType type) const;

    // Member variables
    Ptr<FabricEndpoint> m_endpoint;                  ///< Fabric endpoint
    NcclLaunchMode m_launchMode;                    ///< NCCL launch mode
    Time m_launchDelay;                             ///< Launch delay
    Time m_barrierDelay;                            ///< Barrier synchronization delay (per step)

    std::vector<WorkloadPhase> m_phases;            ///< Workload phases
    uint32_t m_currentPhase;                        ///< Current phase index
    uint32_t m_currentIteration;                    ///< Current iteration
    uint32_t m_maxIterations;                       ///< Maximum iterations (0 = infinite)
    uint32_t m_numGpus;                             ///< Number of GPUs in collective
    uint64_t m_effectiveBandwidthGBps;              ///< Effective bandwidth for All-Reduce (GB/s)

    bool m_running;                                 ///< Execution running flag
    EventId m_currentEvent;                         ///< Current scheduled event

    PhaseCompleteCallback m_phaseCompleteCallback;      ///< Phase complete callback
    WorkloadCompleteCallback m_workloadCompleteCallback; ///< Workload complete callback

    // Traced sources
    TracedCallback<uint32_t, uint32_t> m_phaseTrace;    ///< Phase index, iteration
    TracedCallback<uint32_t, Time> m_launchDelayTrace;  ///< Phase index, delay
};

} // namespace ns3

#endif /* WORKLOAD_INJECTOR_H */
