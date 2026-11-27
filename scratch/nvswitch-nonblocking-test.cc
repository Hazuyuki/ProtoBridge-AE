/*
 * NVSwitch Non-Blocking Test
 *
 * Real NVSwitch (like NVIDIA NVSwitch) is non-blocking:
 * - Multiple packets from different input ports can be forwarded simultaneously
 * - Crossbar fabric allows parallel connections
 *
 * For a Reduce operation (many-to-one):
 * - 7 GPUs each send 1 MB to GPU 0
 * - All 7 packets can arrive at the switch simultaneously
 * - The switch can forward them in parallel
 * - BUT: They must serialize on the single link to GPU 0
 *
 * Expected behavior:
 * - FullMesh: 84 µs (all packets arrive in parallel)
 * - Switched: 560 µs (7 packets × 80 µs serialized on final link)
 *
 * The question is: Should Switched match FullMesh for Reduce?
 *
 * Answer: NO - because of link serialization.
 * - In FullMesh: GPU1→GPU0, GPU2→GPU0, etc. are all DIRECT links
 *   So all 7 packets can be in-flight simultaneously
 * - In Switched: All packets must go through ONE switch port to GPU 0
 *   So they must serialize on that port
 *
 * This IS the correct non-blocking behavior!
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <iostream>
#include <map>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("NvSwitchNonBlockingTest");

static std::map<uint16_t, uint64_t> g_receiveTimes;  // destRank -> receive time
static uint32_t g_receivedCount = 0;

void PacketReceived(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    g_receiveTimes[destRank] = Simulator::Now().GetNanoSeconds();
    g_receivedCount++;
}

void TestAllToAll()
{
    std::cout << "\n=== AllToAll Test (GPU 0 sends to GPU 1-7 simultaneously) ===" << std::endl;

    uint32_t numGpus = 8;
    NodeContainer nodes;
    nodes.Create(numGpus);

    // Create switch
    Ptr<Node> switchNode = CreateObject<Node>();
    nodes.Add(switchNode);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("100Gbps"));
    p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));

    NvSwitchHelper switchHelper;
    Ptr<NetDevice> swDev = switchHelper.Install(switchNode);

    // Connect GPUs to switch
    for (uint32_t i = 0; i < numGpus; i++)
    {
        NetDeviceContainer link = p2p.Install(nodes.Get(i), switchNode);
        switchHelper.AddPort(swDev, link.Get(1));
    }

    // Install endpoints on GPU nodes only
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

    // Setup routing
    for (uint32_t i = 0; i < numGpus; i++)
    {
        for (uint32_t j = 0; j < numGpus; j++)
        {
            if (i == j) continue;
            endpoints[i]->SetRoutingEntry(j, 0);
        }
    }

    // Test: GPU 0 sends to GPU 1, 2, 3, 4, 5, 6, 7 simultaneously
    // With non-blocking switch, all should arrive at ~same time
    g_receiveTimes.clear();
    g_receivedCount = 0;

    uint64_t startTime = Simulator::Now().GetNanoSeconds();
    uint64_t dataSize = 1024 * 1024;  // 1 MB
    std::vector<uint8_t> data(dataSize, 0xAB);

    for (uint32_t dest = 1; dest < numGpus; dest++)
    {
        endpoints[0]->SendData(dest, data.data(), dataSize, dest, 0);
    }

    Simulator::Stop(Seconds(1.0));
    Simulator::Run();

    std::cout << "GPU 0 broadcast to GPUs 1-7 (1 MB each):" << std::endl;
    for (const auto& kv : g_receiveTimes)
    {
        double duration = (kv.second - startTime) / 1000.0;
        std::cout << "  GPU " << kv.first << " received at " << duration << " µs" << std::endl;
    }

    // Expected: all arrive at ~80 µs (single link transmission time)
    // This tests non-blocking: switch forwards all 7 simultaneously
    std::cout << "Expected: ~80 µs for all (non-blocking switch allows parallel forwarding)" << std::endl;

    Simulator::Destroy();
}

void TestReduce()
{
    std::cout << "\n=== Reduce Test (GPU 1-7 send to GPU 0 simultaneously) ===" << std::endl;

    uint32_t numGpus = 8;
    NodeContainer nodes;
    nodes.Create(numGpus);

    Ptr<Node> switchNode = CreateObject<Node>();
    nodes.Add(switchNode);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("100Gbps"));
    p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));

    NvSwitchHelper switchHelper;
    Ptr<NetDevice> swDev = switchHelper.Install(switchNode);

    for (uint32_t i = 0; i < numGpus; i++)
    {
        NetDeviceContainer link = p2p.Install(nodes.Get(i), switchNode);
        switchHelper.AddPort(swDev, link.Get(1));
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
        }
    }

    // Test: GPU 1-7 all send to GPU 0 simultaneously
    g_receiveTimes.clear();
    g_receivedCount = 0;

    uint64_t startTime = Simulator::Now().GetNanoSeconds();
    uint64_t dataSize = 1024 * 1024;  // 1 MB
    std::vector<uint8_t> data(dataSize, 0xAB);

    for (uint32_t src = 1; src < numGpus; src++)
    {
        endpoints[src]->SendData(0, data.data(), dataSize, src, 0);
    }

    Simulator::Stop(Seconds(1.0));
    Simulator::Run();

    std::cout << "GPU 1-7 send to GPU 0 (1 MB each, many-to-one):" << std::endl;

    // For many-to-one, packets serialize on the switch-to-GPU0 link
    // Each packet: 80 µs transmission
    // Total: 7 × 80 µs = 560 µs

    uint64_t lastReceiveTime = 0;
    for (const auto& kv : g_receiveTimes)
    {
        double duration = (kv.second - startTime) / 1000.0;
        std::cout << "  Flow from GPU " << kv.first << " received at " << duration << " µs" << std::endl;
        lastReceiveTime = std::max(lastReceiveTime, kv.second);
    }

    double totalDuration = (lastReceiveTime - startTime) / 1000.0;
    std::cout << "Total duration (last packet): " << totalDuration << " µs" << std::endl;
    std::cout << "Expected: ~560 µs (7 packets × 80 µs serialized on switch→GPU0 link)" << std::endl;
    std::cout << "This is CORRECT for non-blocking switch - serialization happens at destination link" << std::endl;

    Simulator::Destroy();
}

int main(int argc, char* argv[])
{
    std::cout << "==================================================" << std::endl;
    std::cout << "NVSwitch Non-Blocking Test" << std::endl;
    std::cout << "==================================================" << std::endl;
    std::cout << "\nReal NVSwitch is non-blocking with crossbar fabric." << std::endl;
    std::cout << "For many-to-one (Reduce): Packets serialize on destination link." << std::endl;
    std::cout << "For one-to-many (Broadcast): All arrive simultaneously." << std::endl;

    TestAllToAll();
    TestReduce();

    std::cout << "\n=== Conclusion ===" << std::endl;
    std::cout << "If Broadcast (one-to-many) takes ~80 µs for all packets," << std::endl;
    std::cout << "and Reduce (many-to-one) takes ~560 µs, the switch IS non-blocking." << std::endl;
    std::cout << "The difference is due to link serialization, not switch blocking." << std::endl;

    return 0;
}
