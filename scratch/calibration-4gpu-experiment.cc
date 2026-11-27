/*
 * Calibration Experiment: 4-GPU Simulation vs Real NCCL Measurements
 *
 * Real measurements from A800 NVLink 4-GPU server:
 * - AllReduce: /share_data/zhuyu/chiplet-network-sim/gpu_profiling/results/batch_4gpu_20260413_080447/
 * - AllGather: batch_4gpu_allgather.log
 * - AllToAll: batch_4gpu_alltoall.log
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <fstream>
#include <sstream>
#include <map>
#include <cmath>
#include <iomanip>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("Calibration4GpuExperiment");

// Real NCCL measurements (extracted from profiling data)
struct RealMeasurement {
    uint64_t dataSize;
    double timeUs;  // microseconds
    double bandwidthGbps;
};

// Collectives measured
std::map<uint64_t, RealMeasurement> g_realAllReduce;
std::map<uint64_t, RealMeasurement> g_realAllGather;
std::map<uint64_t, RealMeasurement> g_realAllToAll;

// Simulation tracking
static std::map<uint16_t, uint64_t> g_bytesReceived;
static uint64_t g_endTime = 0;
static uint64_t g_expectedBytes = 0;
static uint32_t g_packetCount = 0;

void
PacketReceived(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    g_bytesReceived[destRank] += header.GetPayloadSize();
    g_packetCount++;
    g_endTime = Simulator::Now().GetNanoSeconds();

    uint64_t totalReceived = 0;
    for (const auto& pair : g_bytesReceived)
    {
        totalReceived += pair.second;
    }

    if (totalReceived >= g_expectedBytes)
    {
        Simulator::Stop();
    }
}

void
LoadRealMeasurements()
{
    // AllReduce measurements from batch_4gpu_20260413_080447 (time in microseconds)
    g_realAllReduce[128ULL*1024ULL] = {128ULL*1024ULL, 70.0, 3.75};
    g_realAllReduce[256ULL*1024ULL] = {256ULL*1024ULL, 67.0, 7.87};
    g_realAllReduce[512ULL*1024ULL] = {512ULL*1024ULL, 62.0, 16.95};
    g_realAllReduce[1ULL*1024ULL*1024ULL] = {1ULL*1024ULL*1024ULL, 69.0, 30.26};
    g_realAllReduce[2ULL*1024ULL*1024ULL] = {2ULL*1024ULL*1024ULL, 131.0, 32.02};
    g_realAllReduce[4ULL*1024ULL*1024ULL] = {4ULL*1024ULL*1024ULL, 143.0, 58.57};
    g_realAllReduce[8ULL*1024ULL*1024ULL] = {8ULL*1024ULL*1024ULL, 186.0, 90.31};
    g_realAllReduce[16ULL*1024ULL*1024ULL] = {16ULL*1024ULL*1024ULL, 289.0, 115.91};
    g_realAllReduce[32ULL*1024ULL*1024ULL] = {32ULL*1024ULL*1024ULL, 453.0, 148.12};
    g_realAllReduce[64ULL*1024ULL*1024ULL] = {64ULL*1024ULL*1024ULL, 832.0, 161.33};
    g_realAllReduce[128ULL*1024ULL*1024ULL] = {128ULL*1024ULL*1024ULL, 1519.0, 176.68};
    g_realAllReduce[256ULL*1024ULL*1024ULL] = {256ULL*1024ULL*1024ULL, 2896.0, 185.38};
    g_realAllReduce[512ULL*1024ULL*1024ULL] = {512ULL*1024ULL*1024ULL, 5611.0, 191.37};
    g_realAllReduce[1024ULL*1024ULL*1024ULL] = {1024ULL*1024ULL*1024ULL, 11109.0, 193.30};

    // AllGather measurements (time in microseconds)
    g_realAllGather[128ULL*1024ULL] = {128ULL*1024ULL, 105.0, 0.94};
    g_realAllGather[256ULL*1024ULL] = {256ULL*1024ULL, 179.0, 1.10};
    g_realAllGather[512ULL*1024ULL] = {512ULL*1024ULL, 186.0, 2.12};
    g_realAllGather[1ULL*1024ULL*1024ULL] = {1ULL*1024ULL*1024ULL, 180.0, 4.36};
    g_realAllGather[2ULL*1024ULL*1024ULL] = {2ULL*1024ULL*1024ULL, 190.0, 8.28};
    g_realAllGather[4ULL*1024ULL*1024ULL] = {4ULL*1024ULL*1024ULL, 147.0, 21.40};
    g_realAllGather[8ULL*1024ULL*1024ULL] = {8ULL*1024ULL*1024ULL, 203.0, 31.01};
    g_realAllGather[16ULL*1024ULL*1024ULL] = {16ULL*1024ULL*1024ULL, 241.0, 52.30};
    g_realAllGather[32ULL*1024ULL*1024ULL] = {32ULL*1024ULL*1024ULL, 367.0, 68.52};
    g_realAllGather[64ULL*1024ULL*1024ULL] = {64ULL*1024ULL*1024ULL, 615.0, 81.78};
    g_realAllGather[128ULL*1024ULL*1024ULL] = {128ULL*1024ULL*1024ULL, 1103.0, 91.24};
    g_realAllGather[256ULL*1024ULL*1024ULL] = {256ULL*1024ULL*1024ULL, 2105.0, 95.66};
    g_realAllGather[512ULL*1024ULL*1024ULL] = {512ULL*1024ULL*1024ULL, 4020.0, 100.17};
    g_realAllGather[1024ULL*1024ULL*1024ULL] = {1024ULL*1024ULL*1024ULL, 7817.0, 103.01};

    // AllToAll measurements (time in microseconds)
    g_realAllToAll[128ULL*1024ULL] = {128ULL*1024ULL, 60.0, 2.19};
    g_realAllToAll[256ULL*1024ULL] = {256ULL*1024ULL, 101.0, 2.60};
    g_realAllToAll[512ULL*1024ULL] = {512ULL*1024ULL, 67.0, 7.83};
    g_realAllToAll[1ULL*1024ULL*1024ULL] = {1ULL*1024ULL*1024ULL, 90.0, 11.68};
    g_realAllToAll[2ULL*1024ULL*1024ULL] = {2ULL*1024ULL*1024ULL, 88.0, 23.96};
    g_realAllToAll[4ULL*1024ULL*1024ULL] = {4ULL*1024ULL*1024ULL, 119.0, 35.15};
    g_realAllToAll[8ULL*1024ULL*1024ULL] = {8ULL*1024ULL*1024ULL, 185.0, 45.41};
    g_realAllToAll[16ULL*1024ULL*1024ULL] = {16ULL*1024ULL*1024ULL, 229.0, 73.16};
    g_realAllToAll[32ULL*1024ULL*1024ULL] = {32ULL*1024ULL*1024ULL, 434.0, 77.33};
    g_realAllToAll[64ULL*1024ULL*1024ULL] = {64ULL*1024ULL*1024ULL, 639.0, 105.06};
    g_realAllToAll[128ULL*1024ULL*1024ULL] = {128ULL*1024ULL*1024ULL, 1199.0, 111.92};
    g_realAllToAll[256ULL*1024ULL*1024ULL] = {256ULL*1024ULL*1024ULL, 2207.0, 121.65};
    g_realAllToAll[512ULL*1024ULL*1024ULL] = {512ULL*1024ULL*1024ULL, 4071.0, 131.88};
    g_realAllToAll[1024ULL*1024ULL*1024ULL] = {1024ULL*1024ULL*1024ULL, 7876.0, 136.33};
}

class CalibrationTopology
{
public:
    NodeContainer nodes;
    std::vector<Ptr<FabricEndpoint>> endpoints;
    uint32_t numGpus = 4;
    uint64_t totalBandwidthPerGpu;
    std::string topologyType;

    void BuildRing4Gpu(uint64_t totalBwPerGpu, const std::string& latency)
    {
        topologyType = "Ring";
        totalBandwidthPerGpu = totalBwPerGpu;
        numGpus = 4;

        uint64_t linkBw = totalBwPerGpu / 2;
        std::string bandwidth = std::to_string(linkBw / 1000000000ULL) + "Gbps";

        nodes.Create(numGpus);

        PointToPointHelper p2p;
        p2p.SetDeviceAttribute("DataRate", StringValue(bandwidth));
        p2p.SetChannelAttribute("Delay", TimeValue(Time(latency)));

        // Create ring links
        for (uint32_t i = 0; i < numGpus; i++)
        {
            p2p.Install(nodes.Get(i), nodes.Get((i+1) % numGpus));
        }

        // Install endpoints
        for (uint32_t i = 0; i < numGpus; i++)
        {
            Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
            ep->SetRank(i);
            ep->SetNumVirtualChannels(1);
            ep->SetVcCredits(0, 100*1024*1024);  // 100 MB credits
            ep->SetBypassReorderBuffer(true);

            // Add all devices
            for (uint32_t d = 0; d < nodes.Get(i)->GetNDevices(); d++)
            {
                Ptr<PointToPointNetDevice> dev = DynamicCast<PointToPointNetDevice>(nodes.Get(i)->GetDevice(d));
                if (dev)
                {
                    ep->AddNetDevice(dev);

                    // Find neighbor MAC
                    Ptr<Channel> channel = dev->GetChannel();
                    for (uint32_t c = 0; c < channel->GetNDevices(); c++)
                    {
                        Ptr<NetDevice> peerDev = channel->GetDevice(c);
                        if (peerDev != dev)
                        {
                            for (uint32_t j = 0; j < numGpus; j++)
                            {
                                if (j == i) continue;
                                for (uint32_t pd = 0; pd < nodes.Get(j)->GetNDevices(); pd++)
                                {
                                    if (nodes.Get(j)->GetDevice(pd) == peerDev)
                                    {
                                        ep->SetNeighborMac(j, Mac48Address::ConvertFrom(peerDev->GetAddress()));
                                    }
                                }
                            }
                        }
                    }
                }
            }

            nodes.Get(i)->AggregateObject(ep);
            endpoints.push_back(ep);
        }

        // Setup ring routing: each GPU sends clockwise to next
        for (uint32_t i = 0; i < numGpus; i++)
        {
            for (uint32_t j = 0; j < numGpus; j++)
            {
                if (i == j) continue;
                // For ring: route through intermediate nodes
                // Simplified: use first available device
                endpoints[i]->SetRoutingEntry(j, 0);
            }
        }
    }
};

double
RunCollective(CalibrationTopology& topo, const std::string& collective, uint64_t dataSize)
{
    // Reset counters
    g_bytesReceived.clear();
    g_packetCount = 0;
    g_endTime = 0;

    // Set callbacks and initialize
    for (auto& ep : topo.endpoints)
    {
        ep->SetReceiveCallback(MakeCallback(&PacketReceived));
        ep->Initialize();  // Important: initialize the endpoint
    }

    std::vector<uint8_t> data(dataSize, 0xAB);

    if (collective == "Reduce")
    {
        // Ring Reduce: N-1 GPUs send to GPU 0
        g_expectedBytes = dataSize * (topo.numGpus - 1);
        for (uint32_t src = 1; src < topo.numGpus; src++)
        {
            topo.endpoints[src]->SendData(0, data.data(), dataSize, src, 0);
        }
    }
    else if (collective == "AllGather")
    {
        // AllGather: each GPU gets data from all others (total = size * N)
        g_expectedBytes = dataSize * topo.numGpus;
        for (uint32_t src = 0; src < topo.numGpus; src++)
        {
            for (uint32_t dest = 0; dest < topo.numGpus; dest++)
            {
                if (src != dest)
                {
                    topo.endpoints[src]->SendData(dest, data.data(), dataSize, src, 0);
                }
            }
        }
    }
    else if (collective == "AllToAll")
    {
        // AllToAll: each GPU sends to all others
        // Total received = size * N * (N-1)
        g_expectedBytes = dataSize * topo.numGpus * (topo.numGpus - 1);
        for (uint32_t src = 0; src < topo.numGpus; src++)
        {
            for (uint32_t dest = 0; dest < topo.numGpus; dest++)
            {
                if (src != dest)
                {
                    topo.endpoints[src]->SendData(dest, data.data(), dataSize, src, 0);
                }
            }
        }
    }

    Simulator::Stop(Seconds(100.0));
    Simulator::Run();
    Simulator::Destroy();

    return g_endTime / 1000.0;  // Convert ns to microseconds
}

int main(int argc, char* argv[])
{
    CommandLine cmd;
    cmd.Parse(argc, argv);

    LoadRealMeasurements();

    std::cout << "=== 4-GPU Calibration Experiment ===" << std::endl;
    std::cout << "Comparing simulation vs real A800 NVLink measurements\n" << std::endl;

    // Test sizes
    std::vector<uint64_t> sizes = {
        128ULL*1024ULL, 256ULL*1024ULL, 512ULL*1024ULL, 1ULL*1024ULL*1024ULL,
        2ULL*1024ULL*1024ULL, 4ULL*1024ULL*1024ULL, 8ULL*1024ULL*1024ULL,
        16ULL*1024ULL*1024ULL, 32ULL*1024ULL*1024ULL, 64ULL*1024ULL*1024ULL,
        128ULL*1024ULL*1024ULL, 256ULL*1024ULL*1024ULL
    };

    // Configuration: Ring topology with 200 Gbps total (100 Gbps per link)
    // Based on A800: NVLink 3.0 with 12 lanes per GPU, ~200 GB/s bidirectional
    uint64_t totalBwPerGpu = 200ULL * 1000000000ULL;  // 200 Gbps total
    std::string latency = "500ns";  // NVLink latency

    std::cout << "Configuration:" << std::endl;
    std::cout << "  Topology: Ring (4 GPUs)" << std::endl;
    std::cout << "  Bandwidth: " << totalBwPerGpu/1000000000 << " Gbps per GPU (" << totalBwPerGpu/2/1000000000 << " Gbps per link)" << std::endl;
    std::cout << "  Latency: " << latency << std::endl;
    std::cout << "  Credits: 100 MB per VC" << std::endl;
    std::cout << std::endl;

    // CSV output
    std::ofstream csvOut("src/gpu-cluster/experiments/calibration-4gpu-results.csv");
    csvOut << "collective,data_size_bytes,data_size_str,sim_time_us,real_time_us,error_percent,sim_bw_gbps,real_bw_gbps\n";

    std::cout << "Running AllReduce calibration..." << std::endl;
    for (auto size : sizes)
    {
        CalibrationTopology topo;
        topo.BuildRing4Gpu(totalBwPerGpu, latency);

        double simTime = RunCollective(topo, "Reduce", size);

        double realTime = g_realAllReduce[size].timeUs;
        double error = (simTime > 0) ? std::abs(simTime - realTime) / realTime * 100 : 100.0;

        double simBw = (simTime > 0) ? (size / 1024.0 / 1024.0) / (simTime / 1000.0) : 0;
        double realBw = g_realAllReduce[size].bandwidthGbps;

        std::cout << "  " << std::setw(8) << size/1024 << " KB: "
                  << "Sim=" << std::setw(8) << std::fixed << std::setprecision(1) << simTime << " µs, "
                  << "Real=" << std::setw(8) << realTime << " µs, "
                  << "Error=" << std::setw(6) << std::setprecision(1) << error << "%"
                  << std::endl;

        csvOut << "AllReduce," << size << "," << size/1024 << " KB,"
               << simTime << "," << realTime << "," << error << ","
               << simBw << "," << realBw << "\n";
    }

    std::cout << "\nRunning AllGather calibration..." << std::endl;
    for (auto size : sizes)
    {
        CalibrationTopology topo;
        topo.BuildRing4Gpu(totalBwPerGpu, latency);

        double simTime = RunCollective(topo, "AllGather", size);

        double realTime = g_realAllGather[size].timeUs;
        double error = (simTime > 0) ? std::abs(simTime - realTime) / realTime * 100 : 100.0;

        double simBw = (simTime > 0) ? (size * 4 / 1024.0 / 1024.0) / (simTime / 1000.0) : 0;  // AllGather: 4x data
        double realBw = g_realAllGather[size].bandwidthGbps;

        std::cout << "  " << std::setw(8) << size/1024 << " KB: "
                  << "Sim=" << std::setw(8) << std::fixed << std::setprecision(1) << simTime << " µs, "
                  << "Real=" << std::setw(8) << realTime << " µs, "
                  << "Error=" << std::setw(6) << std::setprecision(1) << error << "%"
                  << std::endl;

        csvOut << "AllGather," << size << "," << size/1024 << " KB,"
               << simTime << "," << realTime << "," << error << ","
               << simBw << "," << realBw << "\n";
    }

    std::cout << "\nRunning AllToAll calibration..." << std::endl;
    for (auto size : sizes)
    {
        CalibrationTopology topo;
        topo.BuildRing4Gpu(totalBwPerGpu, latency);

        double simTime = RunCollective(topo, "AllToAll", size);

        double realTime = g_realAllToAll[size].timeUs;
        double error = (simTime > 0) ? std::abs(simTime - realTime) / realTime * 100 : 100.0;

        // AllToAll: each GPU sends size to 3 others, total = size * 4 * 3
        double simBw = (simTime > 0) ? (size * 4 * 3 / 1024.0 / 1024.0) / (simTime / 1000.0) : 0;
        double realBw = g_realAllToAll[size].bandwidthGbps;

        std::cout << "  " << std::setw(8) << size/1024 << " KB: "
                  << "Sim=" << std::setw(8) << std::fixed << std::setprecision(1) << simTime << " µs, "
                  << "Real=" << std::setw(8) << realTime << " µs, "
                  << "Error=" << std::setw(6) << std::setprecision(1) << error << "%"
                  << std::endl;

        csvOut << "AllToAll," << size << "," << size/1024 << " KB,"
               << simTime << "," << realTime << "," << error << ","
               << simBw << "," << realBw << "\n";
    }

    csvOut.close();

    std::cout << "\n=== Results saved to src/gpu-cluster/experiments/calibration-4gpu-results.csv ===" << std::endl;

    return 0;
}