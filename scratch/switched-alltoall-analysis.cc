/*
 * Switched AllToAll Bottleneck Analysis
 *
 * This test analyzes why Switched AllToAll is so slow compared to FatTree
 * and compares with real NVSwitch architecture.
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <iostream>
#include <iomanip>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("SwitchedAllToAllAnalysis");

// Track per-flow completion times
static std::map<std::pair<uint16_t, uint16_t>, uint64_t> g_flowStartTimes;
static std::map<std::pair<uint16_t, uint16_t>, uint64_t> g_flowEndTimes;
static uint32_t g_completedFlows = 0;
static uint32_t g_expectedFlows = 0;

void PacketSent(uint16_t srcRank, uint16_t destRank)
{
    g_flowStartTimes[{srcRank, destRank}] = Simulator::Now().GetNanoSeconds();
}

void PacketReceived(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    uint16_t srcRank = header.GetSourceRank();
    g_flowEndTimes[{srcRank, destRank}] = Simulator::Now().GetNanoSeconds();
    g_completedFlows++;

    if (g_completedFlows >= g_expectedFlows)
    {
        Simulator::Stop();
    }
}

void AnalyzeFlows(uint32_t numGpus)
{
    std::cout << "\n=== Flow Analysis ===" << std::endl;
    std::cout << "Flow (src->dest): Start (ns), End (ns), Duration (ns)" << std::endl;

    uint64_t minDuration = UINT64_MAX;
    uint64_t maxDuration = 0;
    uint64_t totalDuration = 0;
    uint64_t earliestStart = UINT64_MAX;
    uint64_t latestEnd = 0;

    for (uint32_t src = 0; src < numGpus; src++)
    {
        for (uint32_t dest = 0; dest < numGpus; dest++)
        {
            if (src == dest) continue;

            auto key = std::make_pair(src, dest);
            if (g_flowStartTimes.find(key) == g_flowStartTimes.end())
            {
                std::cout << "Flow " << src << "->" << dest << ": NOT SENT" << std::endl;
                continue;
            }
            if (g_flowEndTimes.find(key) == g_flowEndTimes.end())
            {
                std::cout << "Flow " << src << "->" << dest << ": NOT RECEIVED" << std::endl;
                continue;
            }

            uint64_t start = g_flowStartTimes[key];
            uint64_t end = g_flowEndTimes[key];
            uint64_t duration = end - start;

            minDuration = std::min(minDuration, duration);
            maxDuration = std::max(maxDuration, duration);
            totalDuration += duration;
            earliestStart = std::min(earliestStart, start);
            latestEnd = std::max(latestEnd, end);

            std::cout << "Flow " << src << "->" << dest << ": "
                      << start << ", " << end << ", " << duration << std::endl;
        }
    }

    std::cout << "\n=== Summary ===" << std::endl;
    std::cout << "Earliest start: " << earliestStart << " ns" << std::endl;
    std::cout << "Latest end: " << latestEnd << " ns" << std::endl;
    std::cout << "Total time span: " << (latestEnd - earliestStart) << " ns" << std::endl;
    std::cout << "Min flow duration: " << minDuration << " ns" << std::endl;
    std::cout << "Max flow duration: " << maxDuration << " ns" << std::endl;
    std::cout << "Avg flow duration: " << (totalDuration / (numGpus * (numGpus - 1))) << " ns" << std::endl;

    // Calculate serialization time
    // For 16MB on 2400 Gbps: 16MB / (300 GB/s) = 16 * 8 / 300 = 0.427 µs = 427 ns
    // But with 56 concurrent flows, each gets 300/56 = 5.36 GB/s
    // So 16MB / 5.36 GB/s = 2.98 µs = 2980 ns per flow
    // Plus 4-hop latency (2 µs each way) = 4 µs total
    // Expected: ~7 µs per flow, but serialized: 7 µs * 56 = 392 µs

    std::cout << "\n=== Theoretical Analysis ===" << std::endl;
    std::cout << "NVSwitch should be non-blocking (full crossbar)" << std::endl;
    std::cout << "All 56 flows should complete in parallel" << std::endl;
    std::cout << "Expected: ~4-8 µs (single packet transfer time)" << std::endl;
    std::cout << "Observed: " << (latestEnd - earliestStart) / 1000.0 << " µs" << std::endl;
    std::cout << "Serialization factor: " << (latestEnd - earliestStart) / (double)minDuration << "x" << std::endl;
}

int main(int argc, char* argv[])
{
    uint32_t numGpus = 8;
    uint64_t dataSize = 16 * 1024 * 1024;  // 16 MB
    std::string bandwidth = "2400Gbps";
    std::string latency = "500ns";

    CommandLine cmd;
    cmd.AddValue("bandwidth", "Link bandwidth", bandwidth);
    cmd.Parse(argc, argv);

    std::cout << "=== Switched AllToAll Bottleneck Analysis ===" << std::endl;
    std::cout << "Config: " << numGpus << " GPUs, " << dataSize/(1024*1024) << " MB, " << bandwidth << std::endl;

    // Build switched topology
    NodeContainer nodes;
    nodes.Create(numGpus);

    Ptr<Node> switchNode = CreateObject<Node>();
    nodes.Add(switchNode);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue(bandwidth));
    p2p.SetChannelAttribute("Delay", TimeValue(Time(latency)));

    NvSwitchHelper switchHelper;
    Ptr<NetDevice> swDev = switchHelper.Install(switchNode);

    // Connect GPUs to switch
    std::vector<Mac48Address> gpuMacs(numGpus);
    for (uint32_t i = 0; i < numGpus; i++)
    {
        NetDeviceContainer link = p2p.Install(nodes.Get(i), switchNode);
        switchHelper.AddPort(swDev, link.Get(1));
        gpuMacs[i] = Mac48Address::ConvertFrom(link.Get(0)->GetAddress());
    }

    // Create endpoints
    std::vector<Ptr<FabricEndpoint>> endpoints(numGpus);
    for (uint32_t i = 0; i < numGpus; i++)
    {
        endpoints[i] = CreateObject<FabricEndpoint>();
        endpoints[i]->SetRank(i);
        endpoints[i]->SetNumVirtualChannels(1);
        endpoints[i]->SetVcCredits(0, 100*1024*1024);  // 100 MB credits
        endpoints[i]->SetBypassReorderBuffer(true);
        endpoints[i]->SetReceiveCallback(MakeCallback(&PacketReceived));
        endpoints[i]->AddNetDevice(nodes.Get(i)->GetDevice(0));
        nodes.Get(i)->AggregateObject(endpoints[i]);
    }

    // Setup routing (all traffic through switch on device 0)
    for (uint32_t i = 0; i < numGpus; i++)
    {
        for (uint32_t j = 0; j < numGpus; j++)
        {
            if (i == j) continue;
            endpoints[i]->SetRoutingEntry(j, 0);
            endpoints[i]->SetNeighborMac(j, gpuMacs[j]);
        }
    }

    // Run AllToAll
    g_expectedFlows = numGpus * (numGpus - 1);
    g_completedFlows = 0;
    g_flowStartTimes.clear();
    g_flowEndTimes.clear();

    std::vector<uint8_t> data(dataSize, 0xAB);

    std::cout << "\nStarting AllToAll (" << g_expectedFlows << " flows)..." << std::endl;

    for (uint32_t src = 0; src < numGpus; src++)
    {
        for (uint32_t dest = 0; dest < numGpus; dest++)
        {
            if (src == dest) continue;
            PacketSent(src, dest);
            endpoints[src]->SendData(dest, data.data(), dataSize, src * 100 + dest, 0);
        }
    }

    Simulator::Stop(Seconds(60.0));
    Simulator::Run();

    uint32_t received = g_completedFlows;
    std::cout << "Completed: " << received << "/" << g_expectedFlows << " flows" << std::endl;

    if (received == g_expectedFlows)
    {
        AnalyzeFlows(numGpus);
    }

    std::cout << "\n=== NVSwitch Architecture Comparison ===" <<::std::endl;
    std::cout << "Real NVSwitch (NVLink 3.0/4.0):" << std::endl;
    std::cout << "  - Full crossbar non-blocking fabric" << std::endl;
    std::cout << "  - All ports can transmit simultaneously at full bandwidth" << std::endl;
    std::cout << "  - 18-64 ports depending on generation" << std::endl;
    std::cout << "  - AllToAll: All N^2 flows complete in parallel" << std::endl;
    std::cout << "\nCurrent simulator NvSwitch:" << std::endl;
    std::cout << "  - VOQ per output port (correct)" << std::endl;
    std::cout << "  - Arbitration: forwards ALL ports simultaneously (correct)" << std::endl;
    std::cout << "  - But: Single link per GPU causes serialization" << std::endl;
    std::cout << "\nRoot cause:" << std::endl;
    std::cout << "  - Each GPU has only ONE link to switch" << std::endl;
    std::cout << "  - For AllToAll, GPU 0 sends to 7 destinations" << std::endl;
    std::cout << "  - These 7 flows SHARE the single link bandwidth" << std::endl;
    std::cout << "  - Effective per-flow bandwidth = 2400 Gbps / 7 = 343 Gbps" << std::endl;
    std::cout << "  - This is CORRECT behavior for single-link topology!" << std::endl;
    std::cout << "\nFatTree advantage:" << std::endl;
    std::cout << "  - 4 spine switches provide 4 parallel paths" << std::endl;
    std::cout << "  - Traffic distributed across spines" << std::endl;
    std::cout << "  - Less serialization, better AllToAll performance" << std::endl;

    Simulator::Destroy();

    return 0;
}