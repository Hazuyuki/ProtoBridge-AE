/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 *
 * Serving-Level Metrics: TTFT, TPOT, SLO violation rate, delay decomposition
 */

#ifndef SERVING_METRICS_H
#define SERVING_METRICS_H

#include "ns3/object.h"
#include "ns3/nstime.h"
#include "ns3/traced-callback.h"

#include <vector>
#include <unordered_map>
#include <cstdint>

namespace ns3
{

/**
 * @ingroup gpu-cluster
 * @brief Serving-Level Metrics for LLM inference
 *
 * Tracks per-request metrics for LLM serving:
 * - TTFT (Time To First Token): from request arrival to first decode token
 * - TPOT (Time Per Output Token): average inter-token interval during decode
 * - SLO violation rate: fraction of requests exceeding configured latency threshold
 * - Delay decomposition: network, memory, and compute delay components
 */
class ServingMetrics : public Object
{
  public:
    static TypeId GetTypeId();

    ServingMetrics();
    ~ServingMetrics() override;

    /**
     * @brief Record a request arrival
     * @param requestId Request identifier
     */
    void RecordRequestArrival(uint32_t requestId);

    /**
     * @brief Record the first token generation (completes TTFT measurement)
     * @param requestId Request identifier
     */
    void RecordFirstToken(uint32_t requestId);

    /**
     * @brief Record a token generation
     * @param requestId Request identifier
     */
    void RecordToken(uint32_t requestId);

    /**
     * @brief Record request completion
     * @param requestId Request identifier
     */
    void RecordRequestComplete(uint32_t requestId);

    /**
     * @brief Record delay components for a request
     * @param requestId Request identifier
     * @param networkDelay Network transit delay
     * @param memoryDelay Memory access delay
     * @param computeDelay Compute delay
     */
    void RecordDelayDecomposition(uint32_t requestId, Time networkDelay,
                                   Time memoryDelay, Time computeDelay);

    /**
     * @brief Set SLO latency threshold
     */
    void SetSloThreshold(Time threshold);
    Time GetSloThreshold() const;

    /**
     * @brief Get TTFT for a specific request
     */
    Time GetTtft(uint32_t requestId) const;

    /**
     * @brief Get average TPOT across all completed requests
     */
    Time GetAverageTpot() const;

    /**
     * @brief Get SLO violation rate (fraction of requests exceeding threshold)
     */
    double GetSloViolationRate() const;

    /**
     * @brief Get average delay decomposition across all completed requests
     */
    struct DelayDecomposition
    {
        Time networkDelay;
        Time memoryDelay;
        Time computeDelay;
    };
    DelayDecomposition GetAverageDelays() const;

    /**
     * @brief Get per-request TPOT (average inter-token interval)
     */
    Time GetTpot(uint32_t requestId) const;

    /**
     * @brief Get total completed requests
     */
    uint32_t GetTotalCompleted() const;

    /**
     * @brief Get total SLO violations
     */
    uint32_t GetTotalViolations() const;

    /**
     * @brief Clear all recorded data
     */
    void Clear();

    typedef TracedCallback<uint32_t, Time> TtftTracedCallback;      ///< requestId, TTFT
    typedef TracedCallback<uint32_t, Time> TpotTracedCallback;      ///< requestId, TPOT
    typedef TracedCallback<uint32_t, bool> SloViolationTracedCallback; ///< requestId, violated

  private:
    void DoDispose() override;

    struct RequestRecord
    {
        Time arrivalTime;
        Time firstTokenTime;
        Time lastTokenTime;
        Time completionTime;
        uint32_t tokenCount;
        bool firstTokenRecorded;
        bool completed;
        DelayDecomposition delays;
        bool delaysRecorded;
    };

    std::unordered_map<uint32_t, RequestRecord> m_requests;
    Time m_sloThreshold;

    // Aggregate stats
    uint32_t m_totalCompleted;
    uint32_t m_totalViolations;
    Time m_totalTpot;         ///< Sum of all per-request TPOT * tokenCount
    uint32_t m_totalTokens;   ///< Total tokens across all requests

    Time m_totalNetworkDelay;
    Time m_totalMemoryDelay;
    Time m_totalComputeDelay;
    uint32_t m_delaySamples;

    TracedCallback<uint32_t, Time> m_ttftTrace;
    TracedCallback<uint32_t, Time> m_tpotTrace;
    TracedCallback<uint32_t, bool> m_sloViolationTrace;
};

} // namespace ns3

#endif /* SERVING_METRICS_H */
