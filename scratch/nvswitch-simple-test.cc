/*
 * NVSwitch Simple Non-Blocking Test
 *
 * Test basic packet forwarding timing without flow control complications.
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <iostream>
#include <map>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("NvSwitchSimpleTest");

static std::map<uint16_t, uint64_t> g_receiveTimes;
static uint32_t g_expectedPackets = 0;
static uint32_t g_receivedCount = 0;
static uint64_t g_lastReceiveTime = 0;

void PacketReceived(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    g_receivedCount++;
    g_lastReceiveTime = Simulator::Now().GetNanoSeconds();

    if (g_receivedCount == 1 || g_receiveTimes.find(destRank) == g_receiveTimes.end())
    {
        g_receiveTimes[destRank] = g_lastReceiveTime;
    }

    if (g_receivedCount >= g_expectedPackets)
    {
        Simulator::Stop();
    }
}

void TestBroadcast()
{
    std::cout << "\n=== Broadcast Test: GPU 0 → GPU 1-7 (1 MB each) ===" << std::endl;

    uint32_t numGpus = 8;
    NodeContainer nodes;
    nodes.Create(numGpus);

    Ptr<Node> switchNode = CreateObject<Node>();

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("100Gbps"));
    p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));

    NvSwitchHelper switchHelper;
    Ptr<NetDevice> swDev = switchHelper.Install(switchNode);

    std::vector<Mac48Address> gpuMacs(numGpus);
    std::vector<uint32_t> gpuPorts(numGpus);

    // Connect GPUs to switch
    for (uint32_t i = 0; i < numGpus; i++)
    {
        NetDeviceContainer link = p2p.Install(nodes.Get(i), switchNode);
        gpuMacs[i] = Mac48Address::ConvertFrom(link.Get(0)->GetAddress());
        gpuPorts[i] = switchHelper.AddPort(swDev, link.Get(1));
    }

    // Pre-populate switch routing table
    Ptr<NvSwitch> sw = DynamicCast<NvSwitch>(swDev);
    for (uint32_t i = 0; i < numGpus; i++)
    {
        sw->AddStaticRoute(gpuMacs[i], gpuPorts[i]);
    }

    // Install endpoints on GPU nodes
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

    // Setup routing - all use device 0
    for (uint32_t i = 0; i < numGpus; i++)
    {
        for (uint32_t j = 0; j < numGpus; j++)
        {
            if (i == j) continue;
            endpoints[i]->SetRoutingEntry(j, 0);
            endpoints[i]->SetNeighborMac(j, gpuMacs[j]);
        }
    }

    // Reset counters
    g_receiveTimes.clear();
    g_receivedCount = 0;
    g_lastReceiveTime = 0;
    g_expectedPackets = 7;  // GPU 0 sends to 7 others

    uint64_t startTime = Simulator::Now().GetNanoSeconds();
    uint64_t dataSize = 1024 * 1024;  // 1 MB
    std::vector<uint8_t> data(dataSize, 0xAB);

    std::cout << "Sending 7 × 1 MB packets from GPU 0..." << std::endl;

    // GPU 0 sends to GPU 1-7
    for (uint32_t dest = 1; dest < numGpus; dest++)
    {
        endpoints[0]->SendData(dest, data.data(), dataSize, dest, 0);
    }

    Simulator::Stop(Seconds(5.0));
    Simulator::Run();

    std::cout << "Received " << g_receivedCount << " packets" << std::endl;
    std::cout << "First arrivals per GPU:" << std::endl;

    for (const auto& kv : g_receiveTimes)
    {
        double duration = (kv.second - startTime) / 1000.0;
        std::cout << "  GPU " << kv.first << ": " << duration << " µs" << std::endl;
    }

    double totalDuration = (g_lastReceiveTime - startTime) / 1000.0;
    std::cout << "Total duration: " << totalDuration << " µs" << std::endl;
    std::cout << "Expected: ~80 µs (all arrive simultaneously through non-blocking switch)" << std::endl;

    Simulator::Destroy();
}

void TestReduce()
{
    std::cout << "\n=== Reduce Test: GPU 1-7 → GPU 0 (1 MB each) ===" << std::endl;

    uint32_t numGpus = 8;
    NodeContainer nodes;
    nodes.Create(numGpus);

    Ptr<Node> switchNode = CreateObject<Node>();

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("100Gbps"));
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

    g_receiveTimes.clear();
    g_receivedCount = 0;
    g_lastReceiveTime = 0;
    g_expectedPackets = 7;

    uint64_t startTime = Simulator::Now().GetNanoSeconds();
    uint64_t dataSize = 1024 * 1024;
    std::vector<uint8_t> data(dataSize, 0xAB);

    std::cout << "Sending 7 × 1 MB packets to GPU 0..." << std::endl;

    // GPU 1-7 send to GPU 0
    for (uint32_t src = 1; src < numGpus; src++)
    {
        endpoints[src]->SendData(0, data.data(), dataSize, src, 0);
    }

    Simulator::Stop(Seconds(5.0));
    Simulator::Run();

    std::cout << "Received " << g_receivedCount << " packets" << std::endl;

    double totalDuration = (g_lastReceiveTime - startTime) / 1000.0;
    std::cout << "Total duration: " << totalDuration << " µs" << std::endl;
    std::cout << "Expected: ~560 µs (7 × 80 µs serialized on switch→GPU0 link)" << std::endl;
    std::cout << "This is correct for many-to-one pattern with non-blocking switch." << std::endl;

    Simulator::Destroy();
}

void TestFullMeshBaseline()
{
    std::cout << "\n=== FullMesh Baseline: GPU 0 → GPU 1 (1 MB) ===" << std::endl;

    uint32_t numGpus = 2;
    NodeContainer nodes;
    nodes.Create(numGpus);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("100Gbps"));
    p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));

    p2p.Install(nodes.Get(0), nodes.Get(1));

    std::vector<Mac48Address> gpuMacs(numGpus);
    gpuMacs[0] = Mac48Address::ConvertFrom(nodes.Get(0)->GetDevice(0)->GetAddress());
    gpuMacs[1] = Mac48Address::ConvertFrom(nodes.Get(1)->GetDevice(0)->GetAddress());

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

    g_receiveTimes.clear();
    g_receivedCount = 0;
    g_expectedPackets = 1;

    uint64_t startTime = Simulator::Now().GetNanoSeconds();
    uint64_t dataSize = 1024 * 1024;
    std::vector<uint8_t> data(dataSize, 0xAB);

    endpoints[0]->SendData(1, data.data(), dataSize, 1, 0);

    Simulator::Stop(Seconds(1.0));
    Simulator::Run();

    double duration = (g_lastReceiveTime - startTime) / 1000.0;
    std::cout << "Duration: " << duration << " µs" << std::endl;
    std::cout << "Expected: ~80 µs (1 MB / 100 Gbps + 500ns latency)" << std::endl;

    Simulator::Destroy();
}

int main(int argc, char* argv[])
{
    std::cout << "==================================================" << std::endl;
    std::cout << "NVSwitch Simple Non-Blocking Test" << std::endl;
    std::cout << "==================================================" << std::endl;

    TestFullMeshBaseline();
    TestBroadcast();
    TestReduce();

    std::cout << "\n=== Analysis ===" << std::endl;
    std::cout << "If Broadcast takes same time as single packet (~80 µs)," << std::endl;
    std::cout << "the switch is non-blocking (parallel forwarding)." << std::endl;
    std::cout << "If Reduce takes 7× longer (~560 µs), that's correct" << std::endl;
    std::cout << "due to link serialization at destination." << std::endl;

    return 0;
}
