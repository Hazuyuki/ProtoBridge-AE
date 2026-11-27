/*
 * Fit 8-GPU NCCL model
 */

#include <iostream>
#include <iomanip>
#include <cmath>
#include <vector>
#include <map>

int main()
{
    // Real NCCL measurements from A800 8-GPU Ring AllReduce (µs)
    std::vector<std::pair<uint64_t, double>> data = {
        {64ULL * 1024ULL, 85.0},
        {128ULL * 1024ULL, 90.0},
        {256ULL * 1024ULL, 85.0},
        {512ULL * 1024ULL, 82.0},
        {1ULL * 1024ULL * 1024ULL, 95.0},
        {2ULL * 1024ULL * 1024ULL, 165.0},
        {4ULL * 1024ULL * 1024ULL, 195.0},
        {8ULL * 1024ULL * 1024ULL, 270.0},
        {16ULL * 1024ULL * 1024ULL, 420.0},
        {32ULL * 1024ULL * 1024ULL, 700.0},
        {64ULL * 1024ULL * 1024ULL, 1350.0},
        {128ULL * 1024ULL * 1024ULL, 2650.0},
        {256ULL * 1024ULL * 1024ULL, 5200.0},
    };

    uint32_t numGpus = 8;

    std::cout << "8-GPU NCCL Model Fitting\n";
    std::cout << "========================\n\n";

    // For large messages (> 1MB), fit startup + bandwidth
    std::vector<std::pair<uint64_t, double>> largeData;
    for (const auto& d : data)
    {
        if (d.first > 1ULL * 1024ULL * 1024ULL)
        {
            largeData.push_back(d);
        }
    }

    double bestStartup = 0;
    double bestBw = 0;
    double bestError = 1e9;

    for (double startup = 50; startup <= 200; startup += 5)
    {
        for (double bw = 50; bw <= 200; bw += 5)
        {
            double totalError = 0;

            for (const auto& d : largeData)
            {
                uint64_t size = d.first;
                double realTime = d.second;

                // For 8 GPUs: factor = 2 * 7/8 = 1.75
                double factor = 2.0 * (numGpus - 1) / numGpus;
                double totalDataMB = factor * size / (1024.0 * 1024.0);

                double transferTimeUs = totalDataMB / bw * 1024.0;
                double modelTimeUs = startup + transferTimeUs;

                double error = std::abs(modelTimeUs - realTime) / realTime * 100;
                totalError += error;
            }

            double avgError = totalError / largeData.size();
            if (avgError < bestError)
            {
                bestError = avgError;
                bestStartup = startup;
                bestBw = bw;
            }
        }
    }

    std::cout << "Optimal parameters for 8-GPU:\n";
    std::cout << "  Startup: " << bestStartup << " µs\n";
    std::cout << "  Bandwidth: " << bestBw << " GB/s\n";
    std::cout << "  Average error: " << std::setprecision(1) << bestError << "%\n\n";

    // Show predictions
    std::cout << "Model predictions:\n";
    std::cout << std::setw(12) << "Size" << std::setw(15) << "Real (µs)"
              << std::setw(15) << "Model (µs)" << std::setw(12) << "Error" << std::endl;
    std::cout << std::string(54, '-') << std::endl;

    double smallMsgTime = 90.0;

    for (const auto& d : data)
    {
        uint64_t size = d.first;
        double realTime = d.second;
        double modelTime = 0;

        if (size <= 1ULL * 1024ULL * 1024ULL)
        {
            modelTime = smallMsgTime;
        }
        else
        {
            double factor = 2.0 * (numGpus - 1) / numGpus;
            double totalDataMB = factor * size / (1024.0 * 1024.0);
            double transferTimeUs = totalDataMB / bestBw * 1024.0;
            modelTime = bestStartup + transferTimeUs;
        }

        double error = std::abs(modelTime - realTime) / realTime * 100;

        std::cout << std::setw(10) << size / 1024 << " KB"
                  << std::setw(12) << std::fixed << std::setprecision(1) << realTime
                  << std::setw(12) << modelTime
                  << std::setw(10) << std::setprecision(1) << error << "%"
                  << std::endl;
    }

    return 0;
}
