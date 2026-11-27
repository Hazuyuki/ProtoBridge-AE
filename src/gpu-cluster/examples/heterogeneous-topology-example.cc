/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 *
 * Heterogeneous Topology Example
 * Demonstrates GPU+Memory nodes with P2P and memory access traffic
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("HeterogeneousTopologyExample");

static uint32_t g_rxCount = 0;

void
PacketReceived(uint16_t srcRank, Ptr<Packet> packet, FabricHeader header)
{
    g_rxCount++;
    NS_LOG_INFO("RX from rank " << srcRank << " size " << packet->GetSize()
                << " type " << static_cast<int>(header.GetPacketType()));
}

int
main(int argc, char* argv[])
{
    std::string topology = "ring";
    uint32_t numNodes = 4;
    std::string dataRate = "100Gbps";
    std::string delay = "100ns";

    CommandLine cmd;
    cmd.AddValue("topology", "Topology type: ring, fullmesh, switch", topology);
    cmd.AddValue("numNodes", "Number of nodes", numNodes);
    cmd.AddValue("dataRate", "Link data rate", dataRate);
    cmd.AddValue("delay", "Link delay", delay);
    cmd.Parse(argc, argv);

    LogComponentEnable("HeterogeneousTopologyExample", LOG_LEVEL_INFO);

    NS_LOG_UNCOND("=== Heterogeneous Topology Example ===");
    NS_LOG_UNCOND("Topology: " << topology << " Nodes: " << numNodes);

    GpuClusterTopologyHelper cluster(numNodes, 1);
    cluster.SetLinkDataRate(dataRate);
    cluster.SetLinkDelay(delay);

    // Mark the last 2 nodes as Memory type
    if (numNodes >= 4)
    {
        cluster.SetDeviceType(numNodes - 1, DeviceType::MEMORY);
        cluster.SetDeviceType(numNodes - 2, DeviceType::MEMORY);
    }

    NodeContainer nodes;
    if (topology == "ring")
    {
        nodes = cluster.BuildRing();
    }
    else if (topology == "fullmesh")
    {
        nodes = cluster.BuildFullMesh();
    }
    else
    {
        nodes = cluster.BuildFullyConnected();
    }

    ApplicationContainer endpoints = cluster.GetEndpoints();

    // Configure endpoints
    for (uint32_t i = 0; i < endpoints.GetN(); ++i)
    {
        Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(i));
        if (ep)
        {
            ep->SetReceiveCallback(MakeCallback(&PacketReceived));
            ep->SetNumVirtualChannels(2);
            ep->SetVcCredits(0, 64);
            ep->SetVcCredits(1, 64);

            if (ep->GetDeviceType() == DeviceType::MEMORY)
            {
                ep->SetMemorySize(1024 * 1024);  // 1 MB
                ep->SetMemoryLatency(NanoSeconds(100));
            }
        }
    }

    // GPU 0 sends P2P traffic to GPU 1
    if (numNodes >= 2)
    {
        Ptr<P2pTraffic> p2p = CreateObject<P2pTraffic>();
        p2p->SetEndpoint(DynamicCast<FabricEndpoint>(endpoints.Get(0)));
        p2p->SetDestRank(1);
        p2p->SetPacketSize(512);
        p2p->SetMaxPackets(5);
        p2p->SetInterval(MicroSeconds(100));
        Simulator::Schedule(Seconds(0.001), &P2pTraffic::Start, p2p);
    }

    // GPU 0 sends memory reads to Memory node (rank numNodes-1)
    if (numNodes >= 2)
    {
        Ptr<MemoryAccessTraffic> memAccess = CreateObject<MemoryAccessTraffic>();
        memAccess->SetEndpoint(DynamicCast<FabricEndpoint>(endpoints.Get(0)));
        memAccess->SetMemoryRank(numNodes - 1);
        memAccess->SetAccessSize(64);
        memAccess->SetMaxAccesses(5);
        memAccess->SetInterval(MicroSeconds(50));
        Simulator::Schedule(Seconds(0.002), &MemoryAccessTraffic::Start, memAccess);
    }

    Simulator::Stop(Seconds(1.0));
    Simulator::Run();

    NS_LOG_UNCOND("\n=== Results ===");
    NS_LOG_UNCOND("Packets received: " << g_rxCount);

    for (uint32_t i = 0; i < endpoints.GetN(); ++i)
    {
        Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(i));
        if (ep)
        {
            NS_LOG_UNCOND("Node " << i << " type=" << static_cast<int>(ep->GetDeviceType())
                          << " devices=" << ep->GetNNetDevices());
        }
    }

    Simulator::Destroy();
    return 0;
}
