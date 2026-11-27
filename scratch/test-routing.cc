/*
 * test-routing.cc
 *
 * Simple test to verify packet routing works correctly
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("TestRouting");

static uint32_t g_received = 0;
static uint64_t g_endTime = 0;

void
PacketReceived(uint16_t srcRank, Ptr<Packet> packet, FabricHeader header)
{
    g_received++;
    g_endTime = Simulator::Now().GetNanoSeconds();
    std::cout << "Packet received at dest=" << header.GetDestRank()
              << " from src=" << header.GetSourceRank()
              << " size=" << packet->GetSize()
              << " time=" << g_endTime / 1000.0 << " µs"
              << " total_received=" << g_received << std::endl;

    if (g_received >= 3)  // Expect 3 packets (from ranks 1,2,3)
    {
        Simulator::Stop();
    }
}

int main()
{
    uint32_t numGpus = 4;

    std::cout << "=== Ring Routing Test ===" << std::endl;
    std::cout << "4 GPUs in ring topology" << std::endl;
    std::cout << "GPU 1,2,3 send to GPU 0" << std::endl;
    std::cout << "Expected: packets route through ring" << std::endl;

    NodeContainer nodes;
    nodes.Create(numGpus);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("100Gbps"));
    p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));

    // Create ring: 0-1, 1-2, 2-3, 3-0
    for (uint32_t i = 0; i < numGpus; i++)
    {
        uint32_t next = (i + 1) % numGpus;
        NetDeviceContainer link = p2p.Install(nodes.Get(i), nodes.Get(next));
        std::cout << "Link: GPU" << i << " <-> GPU" << next << std::endl;
    }

    // Install endpoints
    std::vector<Ptr<FabricEndpoint>> endpoints;
    for (uint32_t i = 0; i < numGpus; i++)
    {
        Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
        ep->SetRank(i);
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 65536);
        ep->SetBypassReorderBuffer(true);

        uint32_t devCount = 0;
        for (uint32_t d = 0; d < nodes.Get(i)->GetNDevices(); d++)
        {
            Ptr<PointToPointNetDevice> dev = DynamicCast<PointToPointNetDevice>(nodes.Get(i)->GetDevice(d));
            if (dev)
            {
                ep->AddNetDevice(dev);
                devCount++;
            }
        }

        std::cout << "GPU" << i << " has " << devCount << " devices" << std::endl;

        nodes.Get(i)->AggregateObject(ep);
        endpoints.push_back(ep);
    }

    // Setup routing for ring - determine which device connects to which neighbor
    std::cout << "\n=== Setting up routing ===" << std::endl;

    // First, map device index to neighbor rank for each endpoint
    std::vector<std::map<uint32_t, uint16_t>> deviceToNeighbor(numGpus);

    for (uint32_t i = 0; i < numGpus; i++)
    {
        Ptr<FabricEndpoint> ep = endpoints[i];
        for (uint32_t d = 0; d < nodes.Get(i)->GetNDevices(); d++)
        {
            Ptr<PointToPointNetDevice> dev = DynamicCast<PointToPointNetDevice>(nodes.Get(i)->GetDevice(d));
            if (dev)
            {
                Ptr<Channel> channel = dev->GetChannel();
                for (uint32_t c = 0; c < channel->GetNDevices(); c++)
                {
                    Ptr<NetDevice> peerDev = channel->GetDevice(c);
                    if (peerDev != dev)
                    {
                        // Find which rank this peer belongs to
                        for (uint32_t j = 0; j < numGpus; j++)
                        {
                            if (j == i) continue;
                            for (uint32_t pd = 0; pd < nodes.Get(j)->GetNDevices(); pd++)
                            {
                                if (nodes.Get(j)->GetDevice(pd) == peerDev)
                                {
                                    deviceToNeighbor[i][d] = j;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Now setup routing based on actual device connectivity
    for (uint32_t i = 0; i < numGpus; i++)
    {
        Ptr<FabricEndpoint> ep = endpoints[i];
        std::cout << "GPU" << i << " routing:" << std::endl;

        for (uint32_t j = 0; j < numGpus; j++)
        {
            if (i == j) continue;

            // Find the device that leads toward j
            // Start from i, follow ring links until we reach j
            // Determine if going forward or backward based on distance

            uint32_t forwardDist = (j > i) ? (j - i) : (numGpus - i + j);
            uint32_t backwardDist = (i > j) ? (i - j) : (numGpus - j + i);

            // Find which neighbor we should send to first
            uint16_t firstHop;
            if (forwardDist <= backwardDist)
            {
                // Go forward: next neighbor is (i+1) % numGpus
                firstHop = (i + 1) % numGpus;
            }
            else
            {
                // Go backward: prev neighbor is (i-1+numGpus) % numGpus
                firstHop = (i - 1 + numGpus) % numGpus;
            }

            // Find which device connects to firstHop
            uint32_t deviceIdx = 0;
            for (auto& kv : deviceToNeighbor[i])
            {
                if (kv.second == firstHop)
                {
                    deviceIdx = kv.first;
                    break;
                }
            }

            ep->SetRoutingEntry(j, deviceIdx);
            std::cout << "  to GPU" << j << ": first hop GPU" << firstHop
                      << " via device " << deviceIdx
                      << " (forward=" << forwardDist << ", backward=" << backwardDist << ")" << std::endl;
        }
    }

    // Setup MAC addresses
    std::cout << "\n=== Setting up MAC addresses ===" << std::endl;
    for (uint32_t i = 0; i < numGpus; i++)
    {
        Ptr<FabricEndpoint> ep = endpoints[i];
        for (uint32_t d = 0; d < nodes.Get(i)->GetNDevices(); d++)
        {
            Ptr<PointToPointNetDevice> dev = DynamicCast<PointToPointNetDevice>(nodes.Get(i)->GetDevice(d));
            if (dev)
            {
                Ptr<Channel> channel = dev->GetChannel();
                for (uint32_t c = 0; c < channel->GetNDevices(); c++)
                {
                    Ptr<NetDevice> peerDev = channel->GetDevice(c);
                    if (peerDev != dev)
                    {
                        Mac48Address peerMac = Mac48Address::ConvertFrom(peerDev->GetAddress());

                        // Find peer rank
                        for (uint32_t j = 0; j < numGpus; j++)
                        {
                            if (j == i) continue;
                            for (uint32_t pd = 0; pd < nodes.Get(j)->GetNDevices(); pd++)
                            {
                                if (nodes.Get(j)->GetDevice(pd) == peerDev)
                                {
                                    ep->SetNeighborMac(j, peerMac);
                                    std::cout << "GPU" << i << " device " << d
                                              << " -> neighbor GPU" << j << " MAC " << peerMac << std::endl;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Set receive callback on GPU 0
    endpoints[0]->SetReceiveCallback(MakeCallback(&PacketReceived));

    // Send packets from GPU 1,2,3 to GPU 0
    std::cout << "\n=== Sending packets ===" << std::endl;
    uint32_t dataSize = 1024;
    std::vector<uint8_t> data(dataSize, 0xAB);

    uint64_t startTime = Simulator::Now().GetNanoSeconds();

    for (uint32_t src = 1; src < numGpus; src++)
    {
        std::cout << "GPU" << src << " sending to GPU 0..." << std::endl;
        endpoints[src]->SendData(0, data.data(), dataSize, 1, 0);
    }

    // Run simulation
    Simulator::Stop(Seconds(1.0));  // Timeout
    Simulator::Run();

    uint64_t duration = g_endTime - startTime;

    std::cout << "\n=== Results ===" << std::endl;
    std::cout << "Packets received: " << g_received << " (expected 3)" << std::endl;
    std::cout << "Duration: " << duration / 1000.0 << " µs" << std::endl;

    Simulator::Destroy();

    return 0;
}