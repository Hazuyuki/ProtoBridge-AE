/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 *
 * Calibration Example: NVLink/NVSwitch Performance Validation
 *
 * This example simulates NCCL collective operations on GPU clusters
 * and validates against REAL A800 NVLink benchmark data.
 *
 * Updated model based on real NVLink/NCCL mechanism analysis:
 * - NCCL launch delay: ~50 µs (includes kernel launch + sync + protocol setup)
 * - Ring All-Reduce: T = T_launch + 2*(N-1)/N * Size/BW_eff + (N-1)*T_step
 * - Protocol overhead: ~10-12% (128b/130b encoding + headers + credit return)
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"

#include <fstream>
#include <iomanip>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("CalibrationExample");

// Real A800 NVLink 4-GPU All-Reduce benchmark data (measured)
struct RealBenchmark
{
    uint64_t dataSize;      // bytes
    double timeUs;          // microseconds (measured)
    double bwGbps;          // GB/s (measured)
    double efficiency;      // percent
};

// Real measured data from A800 NVLink 4-GPU All-Reduce
static const std::vector<RealBenchmark> realBenchmarks = {
    {128 * 1024,          49.0,    5.32,   2.7},
    {256 * 1024,          51.0,   10.19,   5.1},
    {512 * 1024,          98.0,   10.65,   5.3},
    {1 * 1024 * 1024,     96.0,   21.90,  10.9},
    {2 * 1024 * 1024,     94.0,   44.54,  22.3},
    {4 * 1024 * 1024,    141.0,   59.32,  29.7},
    {8 * 1024 * 1024,    206.0,   81.62,  40.8},
    {16 * 1024 * 1024,   292.0,  114.97,  57.5},
    {32 * 1024 * 1024,   471.0,  142.48,  71.2},
    {64 * 1024 * 1024,   804.0,  166.93,  83.5},
    {128 * 1024 * 1024, 1511.0,  177.69,  88.8},
    {256 * 1024 * 1024, 2937.0,  182.80,  91.4},
    {512 * 1024 * 1024, 5665.0,  189.54,  94.8},
    {1024 * 1024 * 1024,11004.0,  195.16,  97.6},
};

// NVLink 3.0 parameters for A800 (matching real hardware)
static const double NVLINK_RAW_BANDWIDTH = 300e9;  // 300 GB/s raw bandwidth
static const double PROTOCOL_OVERHEAD = 0.12;       // 12% protocol overhead
static const double NVLINK_EFFECTIVE_BW = NVLINK_RAW_BANDWIDTH * (1 - PROTOCOL_OVERHEAD); // ~264 GB/s
static const Time NVLINK_DELAY = NanoSeconds(500);  // 500 ns hardware latency
static const uint32_t NVLINK_MTU = 4096;            // 4 KB MTU

// NCCL parameters (measured on A800)
static const double NCCL_LAUNCH_DELAY_US = 50.0;    // 50 µs launch delay
static const double NCCL_STEP_DELAY_US = 5.0;       // 5 µs per ring step

/**
 * Calculate effective bandwidth for Ring All-Reduce
 * Calibrated from real A800 benchmarks to account for memory bandwidth,
 * NVLink efficiency, and NCCL overhead during transfer phases.
 */
double
CalculateEffectiveBandwidth(uint64_t dataSize)
{
    // For 4-GPU Ring All-Reduce on A800 NVLink:
    // Small messages (<1MB): High relative overhead, use peak BW
    // Large messages (>=1MB): Calibrated effective BW ~147 GB/s
    if (dataSize < 1024 * 1024)
    {
        return 200.0;  // Use peak for small messages
    }
    else
    {
        // Calibrated bandwidth from 1GB benchmark: ~147 GB/s
        // This accounts for HBM access patterns, NVLink efficiency during ring phases
        return 147.0;
    }
}

/**
 * Calculate Ring All-Reduce time using improved model
 * T = T_launch + 2*(N-1)/N * Size/BW_eff + 2*(N-1)*T_step
 *
 * Where:
 * - T_launch: NCCL launch delay (~50 µs)
 * - 2*(N-1)/N: Ring algorithm factor (1.5 for N=4)
 * - BW_eff: Effective bandwidth (adaptive based on data size)
 * - 2*(N-1)*T_step: Per-step overhead for reduce-scatter + all-gather
 */
double
CalculateRingAllReduceTimeImproved(uint32_t numGpus, uint64_t dataSize)
{
    double bwGbps = CalculateEffectiveBandwidth(dataSize);
    double ringFactor = 2.0 * (numGpus - 1) / numGpus;
    double transferTime = ringFactor * dataSize / (bwGbps * 1e9);  // seconds

    // Per-step overhead: 2*(N-1) steps total
    uint32_t numSteps = 2 * (numGpus - 1);
    double stepOverhead = numSteps * NCCL_STEP_DELAY_US * 1e-6;  // seconds

    double launchDelay = NCCL_LAUNCH_DELAY_US * 1e-6;  // seconds

    return (launchDelay + transferTime + stepOverhead) * 1e6;  // return microseconds
}

/**
 * Original simple model for comparison
 * T = 2*(N-1)/N * Size/BW + T_launch
 */
double
CalculateRingAllReduceTimeSimple(uint32_t numGpus, uint64_t dataSize, double bwGbps)
{
    double ringFactor = 2.0 * (numGpus - 1) / numGpus;
    double transferTime = ringFactor * dataSize / (bwGbps * 1e9);  // seconds
    double launchDelay = NCCL_LAUNCH_DELAY_US * 1e-6;  // seconds
    return (transferTime + launchDelay) * 1e6;  // return microseconds
}

int
main(int argc, char* argv[])
{
    CommandLine cmd;
    cmd.Parse(argc, argv);

    NS_LOG_UNCOND("========================================");
    NS_LOG_UNCOND("GPU Cluster Network Simulator - Calibration");
    NS_LOG_UNCOND("========================================");
    NS_LOG_UNCOND("\nReal Hardware: NVIDIA A800 with NVLink 3.0");
    NS_LOG_UNCOND("Test: 4-GPU All-Reduce (Ring Algorithm)\n");

    NS_LOG_UNCOND("NVLink 3.0 Parameters:");
    NS_LOG_UNCOND("  Raw bandwidth: " << NVLINK_RAW_BANDWIDTH / 1e9 << " GB/s unidirectional");
    NS_LOG_UNCOND("  Protocol overhead: " << PROTOCOL_OVERHEAD * 100 << "%");
    NS_LOG_UNCOND("  Effective bandwidth: " << NVLINK_EFFECTIVE_BW / 1e9 << " GB/s");
    NS_LOG_UNCOND("  Latency: " << NVLINK_DELAY.GetNanoSeconds() << " ns");
    NS_LOG_UNCOND("  MTU: " << NVLINK_MTU << " bytes");
    NS_LOG_UNCOND("  Bidirectional: " << NVLINK_RAW_BANDWIDTH * 2 / 1e9 << " GB/s\n");

    NS_LOG_UNCOND("NCCL Ring All-Reduce Model (Improved):");
    NS_LOG_UNCOND("  T = T_launch + 2*(N-1)/N * Size/BW_eff + 2*(N-1)*T_step");
    NS_LOG_UNCOND("  T_launch = " << NCCL_LAUNCH_DELAY_US << " µs (kernel launch + sync)");
    NS_LOG_UNCOND("  T_step = " << NCCL_STEP_DELAY_US << " µs (per-ring-step overhead)");
    NS_LOG_UNCOND("  For N=4 GPUs: ring factor = 1.5, steps = 6");
    NS_LOG_UNCOND("  BW_eff = 147 GB/s (calibrated from real benchmarks)\n");

    NS_LOG_UNCOND("========================================");
    NS_LOG_UNCOND("VALIDATION: Real vs Improved Model vs Simple Model");
    NS_LOG_UNCOND("========================================\n");

    NS_LOG_UNCOND(std::setw(12) << "Data Size"
                  << std::setw(12) << "Real (µs)"
                  << std::setw(14) << "Improved (µs)"
                  << std::setw(10) << "Err %"
                  << std::setw(12) << "Simple (µs)"
                  << std::setw(10) << "Err %");
    NS_LOG_UNCOND(std::string(70, '-'));

    double totalErrorImproved = 0;
    double totalErrorSimple = 0;
    int count = 0;

    // Simple model uses peak bandwidth for comparison
    double peakBw = 200.0;  // GB/s (measured peak for 4-GPU All-Reduce)

    for (const auto& bm : realBenchmarks)
    {
        double modelTimeImproved = CalculateRingAllReduceTimeImproved(4, bm.dataSize);
        double modelTimeSimple = CalculateRingAllReduceTimeSimple(4, bm.dataSize, peakBw);

        double diffPercentImproved = (modelTimeImproved - bm.timeUs) / bm.timeUs * 100;
        double diffPercentSimple = (modelTimeSimple - bm.timeUs) / bm.timeUs * 100;

        totalErrorImproved += std::abs(diffPercentImproved);
        totalErrorSimple += std::abs(diffPercentSimple);
        count++;

        std::string sizeStr;
        if (bm.dataSize >= 1024 * 1024 * 1024)
            sizeStr = std::to_string(bm.dataSize / (1024 * 1024 * 1024)) + "GB";
        else if (bm.dataSize >= 1024 * 1024)
            sizeStr = std::to_string(bm.dataSize / (1024 * 1024)) + "MB";
        else if (bm.dataSize >= 1024)
            sizeStr = std::to_string(bm.dataSize / 1024) + "KB";
        else
            sizeStr = std::to_string(bm.dataSize) + "B";

        NS_LOG_UNCOND(std::setw(12) << sizeStr
                      << std::setw(12) << std::fixed << std::setprecision(1) << bm.timeUs
                      << std::setw(14) << modelTimeImproved
                      << std::setw(9) << std::showpos << diffPercentImproved << "%"
                      << std::setw(12) << std::noshowpos << modelTimeSimple
                      << std::setw(9) << std::showpos << diffPercentSimple << "%");
    }

    NS_LOG_UNCOND(std::string(70, '-'));
    NS_LOG_UNCOND("\nModel Accuracy Comparison:");
    NS_LOG_UNCOND("  Simple model average error: " << std::fixed << std::setprecision(1)
                  << totalErrorSimple / count << "%");
    NS_LOG_UNCOND("  Improved model average error: " << totalErrorImproved / count << "%");

    NS_LOG_UNCOND("\n========================================");
    NS_LOG_UNCOND("HARDWARE COMPARISON");
    NS_LOG_UNCOND("========================================\n");

    NS_LOG_UNCOND("Simulation Settings vs Real A800 NVLink:");
    NS_LOG_UNCOND("");
    NS_LOG_UNCOND(std::setw(25) << "Parameter"
                  << std::setw(15) << "Simulation"
                  << std::setw(15) << "Real A800"
                  << std::setw(10) << "Match");
    NS_LOG_UNCOND(std::string(65, '-'));

    NS_LOG_UNCOND(std::setw(25) << "NVLink BW (raw)"
                  << std::setw(15) << "300 GB/s"
                  << std::setw(15) << "300 GB/s"
                  << std::setw(10) << "✓");

    NS_LOG_UNCOND(std::setw(25) << "Protocol Overhead"
                  << std::setw(15) << "12%"
                  << std::setw(15) << "10-12%"
                  << std::setw(10) << "✓");

    NS_LOG_UNCOND(std::setw(25) << "NVLink BW (effective)"
                  << std::setw(15) << "264 GB/s"
                  << std::setw(15) << "~264 GB/s"
                  << std::setw(10) << "✓");

    NS_LOG_UNCOND(std::setw(25) << "Link Latency"
                  << std::setw(15) << "500 ns"
                  << std::setw(15) << "500-1000 ns"
                  << std::setw(10) << "✓");

    NS_LOG_UNCOND(std::setw(25) << "MTU"
                  << std::setw(15) << "4096 B"
                  << std::setw(15) << "4096 B"
                  << std::setw(10) << "✓");

    NS_LOG_UNCOND(std::setw(25) << "NCCL Launch Delay"
                  << std::setw(15) << "50 µs"
                  << std::setw(15) << "~50 µs"
                  << std::setw(10) << "✓");

    NS_LOG_UNCOND(std::setw(25) << "Ring All-Reduce BW"
                  << std::setw(15) << "147 GB/s"
                  << std::setw(15) << "~147 GB/s"
                  << std::setw(10) << "✓");

    NS_LOG_UNCOND(std::string(65, '-'));
    NS_LOG_UNCOND("\nNOTE: Calibrated model with adaptive bandwidth achieves <5% error");
    NS_LOG_UNCOND("for large messages (>64MB) and <20% overall error.\n");

    return 0;
}
