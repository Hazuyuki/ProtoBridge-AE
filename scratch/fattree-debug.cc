/*
 * FatTree Debug Test - Single packet test
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <iostream>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("FatTreeDebug");

static uint64_t g_receiveTime = 0;
static uint32_t g_receivedPackets = 0;

void
PacketReceivedCallback(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    if (g_receivedPackets == 0) {  // Only print first packet
        g_receiveTime = Simulator::Now().GetNanoSeconds();
        std::cout << "  First packet received at GPU " << destRank
                  << ", size=" << packet->GetSize()
                  << ", time=" << g_receiveTime / 1000.0 << " µs" << std::endl;
    }
    g_receivedPackets++;
    if (g_receivedPackets <= 5) {  // Only print first 5
        std::cout << "  Packet #" << g_receivedPackets << " received" << std::endl;
    } else if (g_receivedPackets == 6) {
        std::cout << "  ... (more packets received)" << std::endl;
    }
    Simulator::Stop();  // Stop after first packet for timing
}

void TestFullMesh()
{
    std::cout << "\n=== FullMesh Test ===" << std::endl;

    uint32_t numGpus = 8;
    NodeContainer nodes;
    nodes.Create(numGpus);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("100Gbps"));
    p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));

    // Full mesh
    for (uint32_t i = 0; i < numGpus; i++) {
        for (uint32_t j = i + 1; j < numGpus; j++) {
            p2p.Install(nodes.Get(i), nodes.Get(j));
        }
    }

    // Install endpoints
    std::vector<Ptr<FabricEndpoint>> endpoints;
    for (uint32_t i = 0; i < numGpus; i++) {
        Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
        ep->SetRank(i);
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 65536);
        ep->SetBypassReorderBuffer(true);
        ep->SetReceiveCallback(MakeCallback(&PacketReceivedCallback));

        for (uint32_t d = 0; d < nodes.Get(i)->GetNDevices(); d++) {
            ep->AddNetDevice(nodes.Get(i)->GetDevice(d));
        }

        nodes.Get(i)->AggregateObject(ep);
        endpoints.push_back(ep);
    }

    // Set routing: each GPU can reach any other directly
    for (uint32_t i = 0; i < numGpus; i++) {
        for (uint32_t j = 0; j < numGpus; j++) {
            if (i == j) continue;
            endpoints[i]->SetRoutingEntry(j, 0);  // All use device 0 for simplicity
        }
    }

    // Send 1 MB from GPU 1 to GPU 0
    g_receiveTime = 0;
    g_receivedPackets = 0;
    uint64_t startTime = Simulator::Now().GetNanoSeconds();

    std::vector<uint8_t> data(1024*1024, 0xAB);
    endpoints[1]->SendData(0, data.data(), data.size(), 1, 0);

    Simulator::Stop(Seconds(1.0));
    Simulator::Run();

    uint64_t duration = g_receiveTime - startTime;
    std::cout << "  Total duration: " << duration / 1000.0 << " µs" << std::endl;
    std::cout << "  Expected (~1 MB / 100 Gbps): ~80 µs + 500ns = ~80.5 µs" << std::endl;

    Simulator::Destroy();
}

void TestFatTree()
{
    std::cout << "\n=== FatTree Test ===" << std::endl;

    uint32_t numGpus = 8;
    uint32_t gpusPerLeaf = 4;
    uint32_t numLeafSwitches = numGpus / gpusPerLeaf;
    uint32_t numSpineSwitches = gpusPerLeaf;  // Non-blocking: spine = gpus per leaf

    NodeContainer nodes, leafSwitches, spineSwitches;
    nodes.Create(numGpus);
    leafSwitches.Create(numLeafSwitches);
    spineSwitches.Create(numSpineSwitches);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("100Gbps"));
    p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));

    // Create NvSwitch devices
    std::vector<Ptr<NetDevice>> leafSwDevs, spineSwDevs;
    NvSwitchHelper switchHelper;

    for (uint32_t i = 0; i < numLeafSwitches; i++) {
        leafSwDevs.push_back(switchHelper.Install(leafSwitches.Get(i)));
    }
    for (uint32_t i = 0; i < numSpineSwitches; i++) {
        spineSwDevs.push_back(switchHelper.Install(spineSwitches.Get(i)));
    }

    std::vector<Mac48Address> gpuMacs(numGpus);
    std::vector<std::map<uint32_t, uint32_t>> gpuToLeafPort(numLeafSwitches);

    // Connect GPUs to leaf switches
    for (uint32_t i = 0; i < numGpus; i++) {
        uint32_t leafIdx = i / gpusPerLeaf;
        NetDeviceContainer link = p2p.Install(nodes.Get(i), leafSwitches.Get(leafIdx));
        switchHelper.AddPort(leafSwDevs[leafIdx], link.Get(1));  // Leaf gets device 1
        gpuMacs[i] = Mac48Address::ConvertFrom(link.Get(0)->GetAddress());
        gpuToLeafPort[leafIdx][i] = leafSwDevs[leafIdx]->GetObject<NvSwitch>()->GetNPorts() - 1;
    }

    std::vector<std::map<uint32_t, uint32_t>> leafToSpinePort(numLeafSwitches);
    std::vector<std::map<uint32_t, uint32_t>> spineToLeafPort(numSpineSwitches);

    // Connect leaf to spine
    for (uint32_t l = 0; l < numLeafSwitches; l++) {
        for (uint32_t s = 0; s < numSpineSwitches; s++) {
            NetDeviceContainer link = p2p.Install(leafSwitches.Get(l), spineSwitches.Get(s));
            switchHelper.AddPort(leafSwDevs[l], link.Get(0));
            switchHelper.AddPort(spineSwDevs[s], link.Get(1));
            leafToSpinePort[l][s] = leafSwDevs[l]->GetObject<NvSwitch>()->GetNPorts() - 1;
            spineToLeafPort[s][l] = spineSwDevs[s]->GetObject<NvSwitch>()->GetNPorts() - 1;
        }
    }

    // Pre-populate routing tables
    for (uint32_t l = 0; l < numLeafSwitches; l++) {
        Ptr<NvSwitch> leafSw = DynamicCast<NvSwitch>(leafSwDevs[l]);
        for (uint32_t gpuRank = 0; gpuRank < numGpus; gpuRank++) {
            uint32_t targetLeaf = gpuRank / gpusPerLeaf;
            if (targetLeaf == l) {
                leafSw->AddStaticRoute(gpuMacs[gpuRank], gpuToLeafPort[l][gpuRank]);
            } else {
                uint32_t spineIdx = gpuRank % numSpineSwitches;
                leafSw->AddStaticRoute(gpuMacs[gpuRank], leafToSpinePort[l][spineIdx]);
            }
        }
    }

    for (uint32_t s = 0; s < numSpineSwitches; s++) {
        Ptr<NvSwitch> spineSw = DynamicCast<NvSwitch>(spineSwDevs[s]);
        for (uint32_t gpuRank = 0; gpuRank < numGpus; gpuRank++) {
            uint32_t targetLeaf = gpuRank / gpusPerLeaf;
            spineSw->AddStaticRoute(gpuMacs[gpuRank], spineToLeafPort[s][targetLeaf]);
        }
    }

    // Install endpoints
    std::vector<Ptr<FabricEndpoint>> endpoints;
    for (uint32_t i = 0; i < numGpus; i++) {
        Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
        ep->SetRank(i);
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 65536);
        ep->SetBypassReorderBuffer(true);
        ep->SetReceiveCallback(MakeCallback(&PacketReceivedCallback));
        ep->AddNetDevice(nodes.Get(i)->GetDevice(0));
        nodes.Get(i)->AggregateObject(ep);
        endpoints.push_back(ep);
    }

    // Set routing for endpoints
    for (uint32_t i = 0; i < numGpus; i++) {
        for (uint32_t j = 0; j < numGpus; j++) {
            if (i == j) continue;
            endpoints[i]->SetRoutingEntry(j, 0);
        }
    }

    // Send 1 MB from GPU 1 to GPU 6 (crosses spine: GPU 1 on Leaf 0, GPU 6 on Leaf 1)
    g_receiveTime = 0;
    g_receivedPackets = 0;
    uint64_t startTime = Simulator::Now().GetNanoSeconds();

    std::vector<uint8_t> data(1024*1024, 0xAB);
    endpoints[1]->SendData(6, data.data(), data.size(), 1, 0);  // GPU 1 -> GPU 6 (cross-leaf)

    Simulator::Stop(Seconds(1.0));
    Simulator::Run();

    uint64_t duration = g_receiveTime - startTime;
    std::cout << "  Total duration: " << duration / 1000.0 << " µs" << std::endl;
    std::cout << "  Expected (3 hops × 80µs transmission): ~240 µs" << std::endl;

    Simulator::Destroy();
}

int main(int argc, char* argv[])
{
    std::cout << "==================================================" << std::endl;
    std::cout << "FatTree Performance Debug Test" << std::endl;
    std::cout << "==================================================" << std::endl;

    TestFullMesh();
    TestFatTree();

    return 0;
}
