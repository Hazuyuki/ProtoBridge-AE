/*
 * FatTree Broadcast Debug Test
 *
 * Isolate the FatTree Broadcast issue to understand what's happening
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <iostream>
#include <map>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("FatTreeBroadcastDebug");

static std::map<uint16_t, uint64_t> g_receiveTimes;
static uint32_t g_receivedCount = 0;
static uint32_t g_expectedPackets = 0;
static uint64_t g_lastReceiveTime = 0;

void PacketReceived(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    g_receivedCount++;
    g_lastReceiveTime = Simulator::Now().GetNanoSeconds();
    g_receiveTimes[destRank] = g_lastReceiveTime;

    std::cout << "Received packet " << g_receivedCount << " at GPU " << destRank
              << " flowId=" << header.GetFlowId()
              << " time=" << g_lastReceiveTime << " ns" << std::endl;

    if (g_receivedCount >= g_expectedPackets)
    {
        std::cout << "All packets received, stopping simulation" << std::endl;
        Simulator::Stop();
    }
}

int main(int argc, char* argv[])
{
    // Enable logging
    LogComponentEnable("FatTreeBroadcastDebug", LOG_LEVEL_INFO);
    LogComponentEnable("FabricEndpoint", LOG_LEVEL_DEBUG);
    LogComponentEnable("NvSwitch", LOG_LEVEL_DEBUG);

    uint32_t numGpus = 8;
    std::string bandwidth = "2400Gbps";
    std::string latency = "500ns";

    std::cout << "=== FatTree Broadcast Debug Test ===" << std::endl;
    std::cout << "Config: " << numGpus << " GPUs, " << bandwidth << ", " << latency << std::endl;

    // Build FatTree topology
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
    {
        leafSwDevs.push_back(switchHelper.Install(leafSwitches.Get(i)));
    }
    for (uint32_t i = 0; i < numSpineSwitches; i++)
    {
        spineSwDevs.push_back(switchHelper.Install(spineSwitches.Get(i)));
    }

    std::vector<Mac48Address> gpuMacs(numGpus);
    std::vector<std::map<uint32_t, uint32_t>> gpuToLeafPort(numLeafSwitches);

    // Connect GPUs to leaf switches
    for (uint32_t i = 0; i < numGpus; i++)
    {
        uint32_t leafIdx = i / gpusPerLeaf;
        NetDeviceContainer link = p2p.Install(nodes.Get(i), leafSwitches.Get(leafIdx));
        switchHelper.AddPort(leafSwDevs[leafIdx], link.Get(1));
        gpuMacs[i] = Mac48Address::ConvertFrom(link.Get(0)->GetAddress());
        gpuToLeafPort[leafIdx][i] = leafSwDevs[leafIdx]->GetObject<NvSwitch>()->GetNPorts() - 1;

        std::cout << "GPU " << i << " MAC: " << gpuMacs[i] << " on leaf " << leafIdx
                  << " port " << gpuToLeafPort[leafIdx][i] << std::endl;
    }

    std::vector<std::map<uint32_t, uint32_t>> leafToSpinePort(numLeafSwitches);
    std::vector<std::map<uint32_t, uint32_t>> spineToLeafPort(numSpineSwitches);

    // Connect leaf switches to spine switches
    for (uint32_t l = 0; l < numLeafSwitches; l++)
    {
        for (uint32_t s = 0; s < numSpineSwitches; s++)
        {
            NetDeviceContainer link = p2p.Install(leafSwitches.Get(l), spineSwitches.Get(s));
            switchHelper.AddPort(leafSwDevs[l], link.Get(0));
            switchHelper.AddPort(spineSwDevs[s], link.Get(1));

            leafToSpinePort[l][s] = leafSwDevs[l]->GetObject<NvSwitch>()->GetNPorts() - 1;
            spineToLeafPort[s][l] = spineSwDevs[s]->GetObject<NvSwitch>()->GetNPorts() - 1;

            std::cout << "Leaf " << l << " -> Spine " << s << " port " << leafToSpinePort[l][s] << std::endl;
        }
    }

    // Setup routing on leaf switches
    for (uint32_t l = 0; l < numLeafSwitches; l++)
    {
        Ptr<NvSwitch> leafSw = DynamicCast<NvSwitch>(leafSwDevs[l]);

        for (uint32_t gpuRank = 0; gpuRank < numGpus; gpuRank++)
        {
            uint32_t targetLeaf = gpuRank / gpusPerLeaf;
            if (targetLeaf == l)
            {
                leafSw->AddStaticRoute(gpuMacs[gpuRank], gpuToLeafPort[l][gpuRank]);
                std::cout << "Leaf " << l << " route: " << gpuMacs[gpuRank] << " -> port " << gpuToLeafPort[l][gpuRank] << " (local GPU " << gpuRank << ")" << std::endl;
            }
            else
            {
                uint32_t spineIdx = gpuRank % numSpineSwitches;
                leafSw->AddStaticRoute(gpuMacs[gpuRank], leafToSpinePort[l][spineIdx]);
                std::cout << "Leaf " << l << " route: " << gpuMacs[gpuRank] << " -> port " << leafToSpinePort[l][spineIdx] << " (via spine " << spineIdx << " to GPU " << gpuRank << ")" << std::endl;
            }
        }
    }

    // Setup routing on spine switches
    for (uint32_t s = 0; s < numSpineSwitches; s++)
    {
        Ptr<NvSwitch> spineSw = DynamicCast<NvSwitch>(spineSwDevs[s]);

        for (uint32_t gpuRank = 0; gpuRank < numGpus; gpuRank++)
        {
            uint32_t targetLeaf = gpuRank / gpusPerLeaf;
            spineSw->AddStaticRoute(gpuMacs[gpuRank], spineToLeafPort[s][targetLeaf]);
            std::cout << "Spine " << s << " route: " << gpuMacs[gpuRank] << " -> port " << spineToLeafPort[s][targetLeaf] << " (to leaf " << targetLeaf << " for GPU " << gpuRank << ")" << std::endl;
        }
    }

    // Create endpoints
    std::vector<Ptr<FabricEndpoint>> endpoints;
    for (uint32_t i = 0; i < numGpus; i++)
    {
        Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
        ep->SetRank(i);
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 100*1024*1024);
        ep->SetBypassReorderBuffer(true);
        ep->SetReceiveCallback(MakeCallback(&PacketReceived));
        ep->AddNetDevice(nodes.Get(i)->GetDevice(0));
        nodes.Get(i)->AggregateObject(ep);
        endpoints.push_back(ep);
    }

    // Setup endpoint routing and neighbor MACs
    for (uint32_t i = 0; i < numGpus; i++)
    {
        for (uint32_t j = 0; j < numGpus; j++)
        {
            if (i == j) continue;
            endpoints[i]->SetRoutingEntry(j, 0);
            endpoints[i]->SetNeighborMac(j, gpuMacs[j]);
        }
    }

    // Test Broadcast: GPU 0 sends 1 MB to GPU 1-7
    uint64_t dataSize = 256 * 1024;  // 256 KB - the problematic size
    g_expectedPackets = 7;
    g_receivedCount = 0;
    g_lastReceiveTime = 0;

    std::vector<uint8_t> data(dataSize, 0xAB);

    std::cout << "\n=== Starting Broadcast Test (GPU 0 -> GPU 1-7, " << dataSize/1024 << " KB each) ===" << std::endl;

    uint64_t startTime = Simulator::Now().GetNanoSeconds();

    for (uint32_t dest = 1; dest < numGpus; dest++)
    {
        std::cout << "GPU 0 sending to GPU " << dest << " (" << dataSize << " bytes)" << std::endl;
        endpoints[0]->SendData(dest, data.data(), dataSize, dest, 0);
    }

    std::cout << "Running simulation (max 10 seconds)..." << std::endl;
    Simulator::Stop(Seconds(10.0));
    Simulator::Run();

    double duration = (g_lastReceiveTime - startTime) / 1000.0;

    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Received: " << g_receivedCount << "/" << g_expectedPackets << " packets" << std::endl;
    std::cout << "Duration: " << duration << " µs" << std::endl;

    if (g_receivedCount < g_expectedPackets)
    {
        std::cout << "ERROR: Not all packets received!" << std::endl;
        std::cout << "Missing packets from GPUs:";
        for (int i = 1; i < 8; i++)
        {
            if (g_receiveTimes.find(i) == g_receiveTimes.end())
            {
                std::cout << " " << i;
            }
        }
        std::cout << std::endl;
    }

    Simulator::Destroy();

    return 0;
}
