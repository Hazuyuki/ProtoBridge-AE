/*
 * Fit NCCL model to real measurements
 * Model: time = startup_overhead + (1.5 * size) / bandwidth
 */

#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <map>

struct Measurement {
    uint64_t size;
    double timeUs;
};

// Calculate model error for given parameters
double CalculateError(const std::vector<Measurement>& data, double startupUs, double bwGBps)
{
    double totalError = 0;

    for (const auto& m : data)
    {
        // Total data transferred in Ring AllReduce = 1.5 * size (for 4 GPUs)
        double dataMB = 1.5 * m.size / (1024.0 * 1024.0);

        // Model time = startup + transfer_time
        double transferTimeUs = dataMB / bwGBps * 1024.0;  // µs
        double modelTimeUs = startupUs + transferTimeUs;

        double error = std::abs(modelTimeUs - m.timeUs) / m.timeUs * 100;
        totalError += error;
    }

    return totalError / data.size();
}

// Try segmented model: small messages have higher overhead, large messages have higher BW
void SegmentedModel(const std::vector<Measurement>& data)
{
    std::cout << "\nSegmented Model Fitting:\n";
    std::cout << "========================\n\n";

    // Small messages (<= 1MB): higher startup, lower BW
    // Large messages (> 1MB): lower startup, higher BW

    std::vector<Measurement> small, large;
    for (const auto& m : data)
    {
        if (m.size <= 1 * 1024 * 1024)
            small.push_back(m);
        else
            large.push_back(m);
    }

    std::cout << "Small messages (<= 1MB):\n";
    std::cout << "Real times: ";
    for (const auto& m : small)
    {
        std::cout << m.size / 1024 << "KB=" << m.timeUs << "µs ";
    }
    std::cout << "\n";
    std::cout << "Observation: Times are nearly constant ~65-70 µs\n";
    std::cout << "Conclusion: Startup overhead dominates, ~65 µs\n\n";

    std::cout << "Large messages (> 1MB):\n";
    std::cout << "Fitting startup + bandwidth model...\n\n";

    // For large messages, try to find optimal startup and bandwidth
    double bestStartup = 0;
    double bestBw = 0;
    double bestError = 1e9;

    for (double startup = 20; startup <= 100; startup += 5)
    {
        for (double bw = 80; bw <= 200; bw += 5)
        {
            double error = CalculateError(large, startup, bw);
            if (error < bestError)
            {
                bestError = error;
                bestStartup = startup;
                bestBw = bw;
            }
        }
    }

    std::cout << "Optimal parameters for large messages:\n";
    std::cout << "  Startup: " << bestStartup << " µs\n";
    std::cout << "  Bandwidth: " << bestBw << " GB/s\n";
    std::cout << "  Average error: " << std::setprecision(1) << bestError << "%\n\n";

    // Show model predictions
    std::cout << "Model predictions (startup=" << bestStartup << " µs, BW=" << bestBw << " GB/s):\n";
    std::cout << std::setw(12) << "Size" << std::setw(15) << "Real (µs)"
              << std::setw(15) << "Model (µs)" << std::setw(12) << "Error" << std::endl;
    std::cout << std::string(54, '-') << std::endl;

    for (const auto& m : large)
    {
        double dataMB = 1.5 * m.size / (1024.0 * 1024.0);
        double transferTimeUs = dataMB / bestBw * 1024.0;
        double modelTimeUs = bestStartup + transferTimeUs;
        double error = std::abs(modelTimeUs - m.timeUs) / m.timeUs * 100;

        std::cout << std::setw(10) << m.size / 1024 << " KB"
                  << std::setw(12) << std::fixed << std::setprecision(1) << m.timeUs
                  << std::setw(12) << modelTimeUs
                  << std::setw(10) << std::setprecision(1) << error << "%"
                  << std::endl;
    }
}

int main()
{
    std::vector<Measurement> data = {
        {64ULL * 1024ULL, 65.0},
        {128ULL * 1024ULL, 70.0},
        {256ULL * 1024ULL, 67.0},
        {512ULL * 1024ULL, 62.0},
        {1ULL * 1024ULL * 1024ULL, 69.0},
        {2ULL * 1024ULL * 1024ULL, 131.0},
        {4ULL * 1024ULL * 1024ULL, 143.0},
        {8ULL * 1024ULL * 1024ULL, 186.0},
        {16ULL * 1024ULL * 1024ULL, 289.0},
        {32ULL * 1024ULL * 1024ULL, 453.0},
        {64ULL * 1024ULL * 1024ULL, 832.0},
        {128ULL * 1024ULL * 1024ULL, 1590.0},
        {256ULL * 1024ULL * 1024ULL, 3080.0},
    };

    SegmentedModel(data);

    return 0;
}
