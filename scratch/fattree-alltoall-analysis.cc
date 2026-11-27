/*
 * FatTree AllToAll Analysis - Compare with Switched
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <iostream>
#include <iomanip>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("FatTreeAllToAllAnalysis");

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
            if (g_flowEndTimes.find(key) == g_flowEndTimes.end()) continue;

            uint64_t start = g_flowStartTimes[key];
            uint64_t end = g_flowEndTimes[key];
            uint64_t duration = end - start;

            minDuration = std::min(minDuration, duration);
            maxDuration = std::max(maxDuration, duration);
            totalDuration += duration;
            earliestStart = std::min(earliestStart, start);
            latestEnd = std::max(latestEnd, end);
        }
    }

    std::cout << "\n=== FatTree Flow Summary ===" << std::endl;
    std::cout << "Total time span: " << (latestEnd - earliestStart) / 1000.0 << " µs" << std::endl;
    std::cout << "Min flow duration: " << minDuration / 1000.0 << " µs" << std::endl;
    std::cout << "Max flow duration: " << maxDuration / 1000.0 << " µs" << std::endl;
    std::cout << "Avg flow duration: " << (totalDuration / (numGpus * (numGpus - 1))) / 1000.0 << " µs" << std::endl;
    std::cout << "Serialization factor: " << (latestEnd - earliestStart) / (double)minDuration << "x" << std::endl;

    std::cout << "\n=== Compare with Switched ===" << std::endl;
    std::cout << "Switched: 2797.2 µs, 24.8x serialization" << std::endl;
    std::cout << "FatTree: " << (latestEnd - earliestStart) / 1000.0 << " µs, "
              << (latestEnd - earliestStart) / (double)minDuration << "x serialization" << std::endl;
    std::cout << "FatTree improvement: " << 2797.2 / ((latestEnd - earliestStart) / 1000.0) << "x faster" << std::endl;

    // Analyze by hop count
    std::cout << "\n=== Analysis by Source-Destination Pattern ===" << std::endl;
    uint32_t gpusPerLeaf = numGpus / 2;

    uint64_t sameLeafTime = 0, diffLeafTime = 0;
    int sameLeafCount = 0, diffLeafCount = 0;

    for (uint32_t src = 0; src < numGpus; src++)
    {
        for (uint32_t dest = 0; dest < numGpus; dest++)
        {
            if (src == dest) continue;

            auto key = std::make_pair(src, dest);
            if (g_flowEndTimes.find(key) == g_flowEndTimes.end()) continue;

            uint64_t duration = g_flowEndTimes[key] - g_flowStartTimes[key];

            uint32_t srcLeaf = src / gpusPerLeaf;
            uint32_t destLeaf = dest / gpusPerLeaf;

            if (srcLeaf == destLeaf)
            {
                sameLeafTime += duration;
                sameLeafCount++;
            }
            else
            {
                diffLeafTime += duration;
                diffLeafCount++;
            }
        }
    }

    std::cout << "Same-leaf flows (2-hop): " << sameLeafCount
              << ", avg " << (sameLeafTime / sameLeafCount) / 1000.0 << " µs" << std::endl;
    std::cout << "Different-leaf flows (4-hop): " << diffLeafCount
              << ", avg " << (diffLeafTime / diffLeafCount) / 1000.0 << " µs" << std::endl;
}

int main(int argc, char* argv[])
{
    uint32_t numGpus = 8;
    uint64_t dataSize = 16 * 1024 * 1024;
    std::string bandwidth = "2400Gbps";
    std::string latency = "500ns";

    CommandLine cmd;
    cmd.AddValue("bandwidth", "Link bandwidth", bandwidth);
    cmd.Parse(argc, argv);

    std::cout << "=== FatTree AllToAll Analysis ===" << std::endl;
    std::cout << "Config: " << numGpus << " GPUs, " << dataSize/(1024*1024) << " MB, " << bandwidth << std::endl;

    // Build FatTree
    NodeContainer nodes;
    nodes.Create(numGpus);

    uint32_t numLeafSwitches = 2;
    uint32_t gpusPerLeaf = numGpus / numLeafSwitches;
    uint32_t numSpineSwitches = gpusPerLeaf;

    NodeContainer leafSwitches, spineSwitches;
    leafSwitches.Create(numLeafSwitches);
    spineSwitches.Create(numSpineSwitches);
    nodes.Add(leafSwitches);
    nodes.Add(spineSwitches);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue(bandwidth));
    p2p.SetChannelAttribute("Delay", TimeValue(Time(latency)));

    NvSwitchHelper switchHelper;
    std::vector<Ptr<NetDevice>> leafSwDevs, spineSwDevs;

    for (uint32_t i = 0; i < numLeafSwitches; i++)
        leafSwDevs.push_back(switchHelper.Install(leafSwitches.Get(i)));
    for (uint32_t i = 0; i < numSpineSwitches; i++)
        spineSwDevs.push_back(switchHelper.Install(spineSwitches.Get(i)));

    std::vector<Mac48Address> gpuMacs(numGpus);
    std::vector<std::map<uint32_t, uint32_t>> gpuToLeafPort(numLeafSwitches);
    std::vector<std::map<uint32_t, uint32_t>> leafToSpinePort(numLeafSwitches);
    std::vector<std::map<uint32_t, uint32_t>> spineToLeafPort(numSpineSwitches);

    // Connect GPUs to leaf switches
    for (uint32_t i = 0; i < numGpus; i++)
    {
        uint32_t leafIdx = i / gpusPerLeaf;
        NetDeviceContainer link = p2p.Install(nodes.Get(i), leafSwitches.Get(leafIdx));
        switchHelper.AddPort(leafSwDevs[leafIdx], link.Get(1));
        gpuMacs[i] = Mac48Address::ConvertFrom(link.Get(0)->GetAddress());
        gpuToLeafPort[leafIdx][i] = leafSwDevs[leafIdx]->GetObject<NvSwitch>()->GetNPorts() - 1;
    }

    // Connect leaf to spine
    for (uint32_t l = 0; l < numLeafSwitches; l++)
    {
        for (uint32_t s = 0; s < numSpineSwitches; s++)
        {
            NetDeviceContainer link = p2p.Install(leafSwitches.Get(l), spineSwitches.Get(s));
            switchHelper.AddPort(leafSwDevs[l], link.Get(0));
            switchHelper.AddPort(spineSwDevs[s], link.Get(1));
            leafToSpinePort[l][s] = leafSwDevs[l]->GetObject<NvSwitch>()->GetNPorts() - 1;
            spineToLeafPort[s][l] = spineSwDevs[s]->GetObject<NvSwitch>()->GetNPorts() - 1;
        }
    }

    // Setup routing
    for (uint32_t l = 0; l < numLeafSwitches; l++)
    {
        Ptr<NvSwitch> leafSw = DynamicCast<NvSwitch>(leafSwDevs[l]);
        for (uint32_t gpuRank = 0; gpuRank < numGpus; gpuRank++)
        {
            uint32_t targetLeaf = gpuRank / gpusPerLeaf;
            if (targetLeaf == l)
                leafSw->AddStaticRoute(gpuMacs[gpuRank], gpuToLeafPort[l][gpuRank]);
            else
            {
                uint32_t spineIdx = gpuRank % numSpineSwitches;
                leafSw->AddStaticRoute(gpuMacs[gpuRank], leafToSpinePort[l][spineIdx]);
            }
        }
    }

    for (uint32_t s = 0; s < numSpineSwitches; s++)
    {
        Ptr<NvSwitch> spineSw = DynamicCast<NvSwitch>(spineSwDevs[s]);
        for (uint32_t gpuRank = 0; gpuRank < numGpus; gpuRank++)
        {
            uint32_t targetLeaf = gpuRank / gpusPerLeaf;
            spineSw->AddStaticRoute(gpuMacs[gpuRank], spineToLeafPort[s][targetLeaf]);
        }
    }

    // Create endpoints
    std::vector<Ptr<FabricEndpoint>> endpoints(numGpus);
    for (uint32_t i = 0; i < numGpus; i++)
    {
        endpoints[i] = CreateObject<FabricEndpoint>();
        endpoints[i]->SetRank(i);
        endpoints[i]->SetNumVirtualChannels(1);
        endpoints[i]->SetVcCredits(0, 100*1024*1024);
        endpoints[i]->SetBypassReorderBuffer(true);
        endpoints[i]->SetReceiveCallback(MakeCallback(&PacketReceived));
        endpoints[i]->AddNetDevice(nodes.Get(i)->GetDevice(0));
        nodes.Get(i)->AggregateObject(endpoints[i]);
    }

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

    Simulator::Stop(Seconds(30.0));
    Simulator::Run();

    std::cout << "Completed: " << g_completedFlows << "/" << g_expectedFlows << " flows" << std::endl;

    if (g_completedFlows == g_expectedFlows)
    {
        AnalyzeFlows(numGpus);
    }

    Simulator::Destroy();

    return 0;
}