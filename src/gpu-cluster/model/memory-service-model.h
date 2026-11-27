/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 *
 * Memory Service Model: FIFO-queued memory access with bandwidth and latency
 */

#ifndef MEMORY_SERVICE_MODEL_H
#define MEMORY_SERVICE_MODEL_H

#include "ns3/object.h"
#include "ns3/nstime.h"
#include "ns3/traced-callback.h"
#include "ns3/event-id.h"
#include "ns3/callback.h"

#include <queue>
#include <cstdint>

namespace ns3
{

class Packet;

/**
 * @ingroup gpu-cluster
 * @brief Memory request type
 */
enum class MemoryRequestType : uint8_t
{
    READ = 0,
    WRITE = 1
};

/**
 * @ingroup gpu-cluster
 * @brief Memory Service Model
 *
 * Models memory endpoint behavior with:
 * - FIFO request queue
 * - Configurable service latency (per-request overhead)
 * - Configurable bandwidth limit (transfer time = size / bandwidth)
 * - Total service time = serviceLatency + size / bandwidth
 *
 * Attached to FabricEndpoint with DeviceType::MEMORY.
 */
class MemoryServiceModel : public Object
{
  public:
    static TypeId GetTypeId();

    MemoryServiceModel();
    ~MemoryServiceModel() override;

    /**
     * @brief Callback type for request completion
     * Arguments: sourceRank, address, size, requestType
     */
    typedef Callback<void, uint16_t, uint64_t, uint32_t, MemoryRequestType> CompletionCallback;

    /**
     * @brief Submit a memory request
     * @param sourceRank Source rank of the request
     * @param address Memory address
     * @param size Transfer size in bytes
     * @param type Read or write
     */
    bool SubmitRequest(uint16_t sourceRank, uint64_t address, uint32_t size,
                       MemoryRequestType type);

    /**
     * @brief Set the completion callback
     */
    void SetCompletionCallback(CompletionCallback cb);

    /**
     * @brief Set service latency (per-request overhead)
     */
    void SetServiceLatency(Time latency);
    Time GetServiceLatency() const;

    /**
     * @brief Set bandwidth in bytes per second (0 = unlimited)
     */
    void SetBandwidth(uint64_t bytesPerSecond);
    uint64_t GetBandwidth() const;

    /**
     * @brief Set maximum queue depth (0 = unlimited)
     */
    void SetMaxQueueDepth(uint32_t depth);
    uint32_t GetMaxQueueDepth() const;

    /**
     * @brief Get current queue depth
     */
    uint32_t GetQueueDepth() const;

    /**
     * @brief Check if queue is full
     */
    bool IsQueueFull() const;

    /**
     * @brief Get total number of requests serviced
     */
    uint64_t GetTotalRequestsServiced() const;

    /**
     * @brief Get total number of requests dropped (queue full)
     */
    uint64_t GetTotalRequestsDropped() const;

    // Traced callbacks
    typedef TracedCallback<uint16_t, uint64_t, uint32_t> RequestServicedTracedCallback;
    typedef TracedCallback<uint16_t, uint64_t, uint32_t> RequestDroppedTracedCallback;

  private:
    void DoDispose() override;

    struct MemoryRequest
    {
        uint16_t sourceRank;
        uint64_t address;
        uint32_t size;
        MemoryRequestType type;
    };

    /**
     * @brief Service the next request in the queue
     */
    void ServiceNextRequest();

    /**
     * @brief Handle completion of a request
     */
    void OnRequestComplete(MemoryRequest req);

    std::queue<MemoryRequest> m_requestQueue;
    Time m_serviceLatency;
    uint64_t m_bandwidth;         ///< Bytes per second (0 = unlimited)
    uint32_t m_maxQueueDepth;     ///< 0 = unlimited
    bool m_busy;                  ///< Currently servicing a request
    EventId m_currentServiceEvent;

    CompletionCallback m_completionCallback;

    uint64_t m_totalServiced;
    uint64_t m_totalDropped;

    TracedCallback<uint16_t, uint64_t, uint32_t> m_requestServicedTrace;
    TracedCallback<uint16_t, uint64_t, uint32_t> m_requestDroppedTrace;
};

} // namespace ns3

#endif /* MEMORY_SERVICE_MODEL_H */
