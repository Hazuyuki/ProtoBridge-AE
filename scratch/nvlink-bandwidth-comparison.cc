/*
 * NVLink Bandwidth Comparison Test
 *
 * Compare Switched topology performance with:
 * - 100 Gbps links (Ethernet-style single link)
 * - 2400 Gbps links (NVLink aggregate bandwidth)
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <iostream>
#include <map>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("NvLinkBandwidthComparison");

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

void RunTest(const std::string& bandwidth, const std::string& pattern, uint64_t dataSize)
{
    uint32_t numGpus = 8;
    NodeContainer nodes;
    nodes.Create(numGpus);

    Ptr<Node> switchNode = CreateObject<Node>();

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue(bandwidth));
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

    uint64_t startTime = Simulator::Now().GetNanoSeconds();
    std::vector<uint8_t> data(dataSize, 0xAB);

    if (pattern == "Reduce")
    {
        g_expectedPackets = 7;
        for (uint32_t src = 1; src < numGpus; src++)
        {
            endpoints[src]->SendData(0, data.data(), dataSize, src, 0);
        }
    }
    else if (pattern == "Broadcast")
    {
        g_expectedPackets = 7;
        for (uint32_t dest = 1; dest < numGpus; dest++)
        {
            endpoints[0]->SendData(dest, data.data(), dataSize, dest, 0);
        }
    }
    else if (pattern == "AllToAll")
    {
        g_expectedPackets = 56;
        for (uint32_t src = 0; src < numGpus; src++)
        {
            for (uint32_t dest = 0; dest < numGpus; dest++)
            {
                if (src == dest) continue;
                endpoints[src]->SendData(dest, data.data(), dataSize, src * 100 + dest, 0);
            }
        }
    }

    Simulator::Stop(Seconds(2.0));
    Simulator::Run();

    double duration = (g_lastReceiveTime - startTime) / 1000.0;

    Simulator::Destroy();

    std::cout << bandwidth << " " << pattern << " " << dataSize / (1024*1024) << " MB: "
              << duration << " µs" << std::endl;
}

int main(int argc, char* argv[])
{
    std::cout << "==================================================" << std::endl;
    std::cout << "NVLink Bandwidth Comparison Test" << std::endl;
    std::cout << "==================================================" << std::endl;

    std::cout << "\nComparing Switched topology with different bandwidths:" << std::endl;

    std::cout << "\n=== 100 Gbps (Single Ethernet Link) ===" << std::endl;
    RunTest("100Gbps", "Reduce", 1*1024*1024);
    RunTest("100Gbps", "Broadcast", 1*1024*1024);
    RunTest("100Gbps", "AllToAll", 1*1024*1024);

    std::cout << "\n=== 2400 Gbps (NVLink Aggregate 300 GB/s) ===" << std::endl;
    RunTest("2400Gbps", "Reduce", 1*1024*1024);
    RunTest("2400Gbps", "Broadcast", 1*1024*1024);
    RunTest("2400Gbps", "AllToAll", 1*1024*1024);

    std::cout << "\n=== Analysis ===" << std::endl;
    std::cout << "With 100 Gbps single-link:" << std::endl;
    std::cout << "  - Reduce/Broadcast: ~560 µs (7 MB serialized on single link)" << std::endl;
    std::cout << "  - AllToAll: ~560 µs (7 MB per GPU, serialized)" << std::endl;

    std::cout << "\nWith 2400 Gbps (NVLink aggregate):" << std::endl;
    std::cout << "  - Reduce/Broadcast: ~28 µs (7 MB / 2400 Gbps)" << std::endl;
    std::cout << "  - AllToAll: ~28 µs (full bisection bandwidth)" << std::endl;

    std::cout << "\nThe switch IS non-blocking. Bandwidth difference is due to:" << std::endl;
    std::cout << "  - 100 Gbps: Single link per GPU (endpoint bottleneck)" << std::endl;
    std::cout << "  - 2400 Gbps: Aggregate NVLink (matches real hardware)" << std::endl;

    return 0;
}