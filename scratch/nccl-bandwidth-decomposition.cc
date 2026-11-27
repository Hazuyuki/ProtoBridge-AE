/*
 * Decompose NCCL time into startup overhead + transfer time
 */

#include <iostream>
#include <iomanip>
#include <cmath>
#include <map>

int main()
{
    // Real NCCL measurements from A800 4-GPU Ring AllReduce (µs)
    std::map<uint64_t, double> realNccl = {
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

    // Assumed startup overhead
    double startupUs = 55.0;

    std::cout << "NCCL Time Decomposition (startup = " << startupUs << " µs)\n";
    std::cout << "=====================================================\n\n";

    std::cout << std::setw(12) << "Size"
              << std::setw(12) << "Total (µs)"
              << std::setw(12) << "Transfer"
              << std::setw(12) << "Data (MB)"
              << std::setw(15) << "BW (GB/s)"
              << std::endl;
    std::cout << std::string(63, '-') << std::endl;

    double totalBw = 0;
    int bwCount = 0;

    for (const auto& pair : realNccl)
    {
        uint64_t size = pair.first;
        double timeUs = pair.second;

        // Decompose into startup + transfer
        double transferUs = std::max(0.0, timeUs - startupUs);

        // For Ring AllReduce, total data transferred = 1.5 * size (for 4 GPUs)
        double totalDataMB = 1.5 * size / (1024.0 * 1024.0);

        double bwGBps = 0;
        if (transferUs > 0)
        {
            double transferS = transferUs / 1e6;
            bwGBps = totalDataMB / transferS / 1024.0;  // GB/s
            totalBw += bwGBps;
            bwCount++;
        }

        std::cout << std::setw(10) << size / 1024 << " KB"
                  << std::setw(10) << std::fixed << std::setprecision(1) << timeUs
                  << std::setw(10) << transferUs
                  << std::setw(12) << std::setprecision(2) << totalDataMB
                  << std::setw(12) << std::setprecision(1) << bwGBps
                  << std::endl;
    }

    std::cout << "\nAverage transfer bandwidth (excluding startup): "
              << std::fixed << std::setprecision(1) << totalBw / bwCount << " GB/s\n";

    // Now try to find optimal startup
    std::cout << "\n\nFinding optimal startup overhead:\n";
    std::cout << "=================================\n";

    for (double testStartup = 40.0; testStartup <= 70.0; testStartup += 5.0)
    {
        double sumBw = 0;
        int count = 0;

        for (const auto& pair : realNccl)
        {
            uint64_t size = pair.first;
            double timeUs = pair.second;

            double transferUs = std::max(0.0, timeUs - testStartup);
            if (transferUs > 0)
            {
                double totalDataMB = 1.5 * size / (1024.0 * 1024.0);
                double transferS = transferUs / 1e6;
                double bwGBps = totalDataMB / transferS / 1024.0;
                sumBw += bwGBps;
                count++;
            }
        }

        std::cout << "Startup = " << std::setw(5) << testStartup << " µs: "
                  << "avg BW = " << std::setprecision(1) << sumBw / count << " GB/s\n";
    }

    return 0;
}
