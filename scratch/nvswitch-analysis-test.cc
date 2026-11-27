/*
 * NVSwitch Non-Blocking Analysis
 *
 * Key insight: A non-blocking switch has full crossbar bandwidth,
 * but EACH ENDPOINT is still limited by its own link bandwidth.
 *
 * For 8 GPUs with single 100 Gbps links to a non-blocking switch:
 *
 * Broadcast (GPU 0 → all):
 *   - GPU 0 has ONE 100 Gbps link to switch
 *   - Must send 7 packets (7 MB total) through that ONE link
 *   - Time = 7 MB / 100 Gbps = 560 µs (serialization on source link)
 *   - Switch forwards in parallel to all destinations
 *   - Total = ~560 µs
 *
 * Reduce (all → GPU 0):
 *   - All GPUs send simultaneously through their links
 *   - Each GPU has 100 Gbps, so all arrive at switch at same time (~80 µs)
 *   - Switch forwards all to GPU 0
 *   - But GPU 0 has ONE 100 Gbps link
 *   - Must receive 7 MB through that ONE link
 *   - Time = 7 MB / 100 Gbps = 560 µs (serialization on destination link)
 *   - Total = ~560 µs
 *
 * For both patterns, the bottleneck is the SINGLE LINK per GPU.
 * This is correct for a single-NIC configuration!
 *
 * Real NVLink systems (like A800):
 *   - Each GPU has 12 NVLink connections (12× 25 GB/s = 300 GB/s total)
 *   - Each NVSwitch has 36+ ports
 *   - Full bisection bandwidth between all GPUs
 *
 * To model real NVSwitch with full bisection bandwidth:
 *   - Each GPU should have MULTIPLE links to the switch
 *   - Or use aggregate bandwidth model
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <iostream>
#include <map>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("NvSwitchAnalysis");

static std::map<uint16_t, uint64_t> g_receiveTimes;
static uint32_t g_expectedPackets = 0;
static uint32_t g_receivedCount = 0;
static uint64_t g_lastReceiveTime = 0;

void PacketReceived(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    g_receivedCount++;
    g_lastReceiveTime = Simulator::Now().GetNanoSeconds();
    g_receiveTimes[destRank] = g_lastReceiveTime;

    if (g_receivedCount >= g_expectedPackets)
    {
        Simulator::Stop();
    }
}

// Model real NVLink bandwidth: each GPU has 300 GB/s to switch
// This means 300 GB/s = 2400 Gbps aggregate
// For 8 GPUs, switch needs 2400 Gbps per port = 24 links per GPU at 100 Gbps
// But we can model this more simply with higher bandwidth links

void TestHighBandwidthSwitch()
{
    std::cout << "\n=== High-Bandwidth Switch Test ===" << std::endl;
    std::cout << "Modeling real NVLink with 300 GB/s per GPU (2400 Gbps)" << std::endl;

    uint32_t numGpus = 8;
    NodeContainer nodes;
    nodes.Create(numGpus);

    Ptr<Node> switchNode = CreateObject<Node>();

    // Real NVLink: 300 GB/s per GPU = 2400 Gbps
    // Use 2400 Gbps links to model full bisection bandwidth
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("2400Gbps"));  // 300 GB/s
    p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));

    NvSwitchHelper switchHelper;
    Ptr<NetDevice> swDev = switchHelper.Install(switchNode);

    std::vector<Mac48Address> gpuMacs(numGpus);
    std::vector<uint32_t> gpuPorts(numGpus);

    for (uint32_t i = 0; i < numGpus; i++)
    {
        NetDeviceContainer link = p2p.Install(nodes.Get(i), switchNode);
        gpuMacs[i] = Mac48Address::ConvertFrom(link.Get(0)->GetAddress());
        gpuPorts[i] = switchHelper.AddPort(swDev, link.Get(1));
    }

    Ptr<NvSwitch> sw = DynamicCast<NvSwitch>(swDev);
    for (uint32_t i = 0; i < numGpus; i++)
    {
        sw->AddStaticRoute(gpuMacs[i], gpuPorts[i]);
    }

    std::vector<Ptr<FabricEndpoint>> endpoints;
    for (uint32_t i = 0; i < numGpus; i++)
    {
        Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
        ep->SetRank(i);
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 65536);
        ep->SetBypassReorderBuffer(true);
        ep->SetReceiveCallback(MakeCallback(&PacketReceived));
        ep->AddNetDevice(nodes.Get(i)->GetDevice(0));
        nodes.Get(i)->AggregateObject(ep);
        endpoints.push_back(ep);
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

    // Test 1: Broadcast
    g_receiveTimes.clear();
    g_receivedCount = 0;
    g_lastReceiveTime = 0;
    g_expectedPackets = 7;

    uint64_t startTime = Simulator::Now().GetNanoSeconds();
    uint64_t dataSize = 1024 * 1024;
    std::vector<uint8_t> data(dataSize, 0xAB);

    std::cout << "\nBroadcast (GPU 0 → GPU 1-7, 1 MB each):" << std::endl;
    for (uint32_t dest = 1; dest < numGpus; dest++)
    {
        endpoints[0]->SendData(dest, data.data(), dataSize, dest, 0);
    }

    Simulator::Stop(Seconds(1.0));
    Simulator::Run();

    std::cout << "  Total: " << (g_lastReceiveTime - startTime) / 1000.0 << " µs" << std::endl;
    std::cout << "  Expected: ~28 µs (7 MB / 2400 Gbps) - serialization on source link" << std::endl;

    Simulator::Destroy();

    // Test 2: Reduce
    nodes = NodeContainer();
    nodes.Create(numGpus);
    switchNode = CreateObject<Node>();

    p2p.SetDeviceAttribute("DataRate", StringValue("2400Gbps"));

    swDev = switchHelper.Install(switchNode);

    for (uint32_t i = 0; i < numGpus; i++)
    {
        NetDeviceContainer link = p2p.Install(nodes.Get(i), switchNode);
        gpuMacs[i] = Mac48Address::ConvertFrom(link.Get(0)->GetAddress());
        gpuPorts[i] = switchHelper.AddPort(swDev, link.Get(1));
    }

    sw = DynamicCast<NvSwitch>(swDev);
    for (uint32_t i = 0; i < numGpus; i++)
    {
        sw->AddStaticRoute(gpuMacs[i], gpuPorts[i]);
    }

    endpoints.clear();
    for (uint32_t i = 0; i < numGpus; i++)
    {
        Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
        ep->SetRank(i);
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 65536);
        ep->SetBypassReorderBuffer(true);
        ep->SetReceiveCallback(MakeCallback(&PacketReceived));
        ep->AddNetDevice(nodes.Get(i)->GetDevice(0));
        nodes.Get(i)->AggregateObject(ep);
        endpoints.push_back(ep);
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

    g_receiveTimes.clear();
    g_receivedCount = 0;
    g_lastReceiveTime = 0;

    startTime = Simulator::Now().GetNanoSeconds();

    std::cout << "\nReduce (GPU 1-7 → GPU 0, 1 MB each):" << std::endl;
    for (uint32_t src = 1; src < numGpus; src++)
    {
        endpoints[src]->SendData(0, data.data(), dataSize, src, 0);
    }

    Simulator::Stop(Seconds(1.0));
    Simulator::Run();

    std::cout << "  Total: " << (g_lastReceiveTime - startTime) / 1000.0 << " µs" << std::endl;
    std::cout << "  Expected: ~28 µs (7 MB / 2400 Gbps) - serialization on destination link" << std::endl;

    Simulator::Destroy();
}

int main(int argc, char* argv[])
{
    std::cout << "==================================================" << std::endl;
    std::cout << "NVSwitch Non-Blocking Analysis" << std::endl;
    std::cout << "==================================================" << std::endl;

    std::cout << "\nKey insight: Non-blocking switch has full crossbar," << std::endl;
    std::cout << "but each GPU is limited by its own link bandwidth." << std::endl;

    std::cout << "\nCurrent test uses 100 Gbps links:" << std::endl;
    std::cout << "  Broadcast/Reduce with 7× 1MB = 560 µs" << std::endl;
    std::cout << "  (7 MB serialized on single 100 Gbps link)" << std::endl;

    std::cout << "\nReal NVLink A800 uses 300 GB/s per GPU:" << std::endl;
    std::cout << "  Broadcast/Reduce with 7× 1MB = ~28 µs" << std::endl;
    std::cout << "  (7 MB through 2400 Gbps aggregate link)" << std::endl;

    TestHighBandwidthSwitch();

    std::cout << "\n=== Conclusion ===" << std::endl;
    std::cout << "The switch IS non-blocking. The bottleneck is:" << std::endl;
    std::cout << "  - For Broadcast: Source GPU's single link" << std::endl;
    std::cout << "  - For Reduce: Destination GPU's single link" << std::endl;
    std::cout << "\nTo model real NVLink systems, use higher bandwidth links" << std::endl;
    std::cout << "matching the aggregate NVLink bandwidth per GPU." << std::endl;

    return 0;
}
