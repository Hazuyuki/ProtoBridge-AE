/*
 * Debug test for cross-fabric routing
 */

#include "ns3/core-module.h"
#include "ns3/gpu-cluster-module.h"
#include "ns3/point-to-point-module.h"

#include <iostream>
#include <map>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("CrossFabricDebug");

static std::map<uint16_t, uint32_t> g_packetsReceived;
static uint16_t g_testFlowId = 1;

void
PacketReceivedCallback(uint16_t srcRank, Ptr<Packet> packet, FabricHeader header)
{
    uint16_t flowId = header.GetFlowId();
    uint16_t destRank = header.GetDestRank();
    uint16_t src = header.GetSourceRank();

    std::cout << "RX: src=" << src << " -> dest=" << destRank
              << " flowId=" << flowId << " size=" << packet->GetSize() << std::endl;

    g_packetsReceived[flowId]++;
}

int
main(int argc, char* argv[])
{
    LogComponentEnable("CrossFabricDebug", LOG_LEVEL_INFO);
    LogComponentEnable("FabricEndpoint", LOG_LEVEL_DEBUG);

    uint32_t gpusPerNode = 8;

    std::cout << "=== Cross-Fabric Routing Debug Test ===" << std::endl;
    std::cout << "Node 0: GPUs 0-7 (NVLink)" << std::endl;
    std::cout << "Node 1: GPUs 8-15 (NVLink)" << std::endl;
    std::cout << "Gateway: GPU 7 <-> GPU 8 (Ethernet)" << std::endl;

    // Create hybrid topology
    HybridTopologyHelper helper;

    helper.AddNvLinkFabric(gpusPerNode, "fullmesh", 0, "300Gbps", "500ns");
    helper.AddNvLinkFabric(gpusPerNode, "fullmesh", gpusPerNode, "300Gbps", "500ns");

    uint16_t gateway1Rank = gpusPerNode - 1;  // GPU 7
    uint16_t gateway2Rank = gpusPerNode;       // GPU 8
    helper.AddCrossFabricLink(0, 1, gateway1Rank, gateway2Rank, "100Gbps", "10us");

    NodeContainer allNodes = helper.Build();
    helper.PopulateCrossFabricRouting();

    ApplicationContainer endpoints = helper.GetAllEndpoints();

    std::cout << "Total GPUs: " << helper.GetTotalNumGpus() << std::endl;

    // Set up receive callbacks on ALL endpoints
    for (uint32_t i = 0; i < endpoints.GetN(); ++i)
    {
        Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(i));
        if (ep)
        {
            ep->SetReceiveCallback(MakeCallback(&PacketReceivedCallback));

            // Print routing table
            std::cout << "\nGPU " << ep->GetRank() << " routing table:" << std::endl;
            // Can't access internal routing table directly, but we can test
        }
    }

    // Test 1: GPU 0 -> GPU 8 (cross-fabric)
    std::cout << "\n--- Test 1: GPU 0 -> GPU 8 (cross-fabric) ---" << std::endl;
    {
        g_packetsReceived.clear();
        g_testFlowId = 1;

        Ptr<FabricEndpoint> ep0 = DynamicCast<FabricEndpoint>(endpoints.Get(0));
        std::vector<uint8_t> data(1024, 0xAB);
        ep0->SendData(8, data.data(), 1024, g_testFlowId, 0);

        Simulator::Stop(Seconds(1.0));
        Simulator::Run();

        std::cout << "Packets received: " << g_packetsReceived[g_testFlowId] << std::endl;
    }

    // Test 2: GPU 8 -> GPU 0 (cross-fabric, reverse direction)
    std::cout << "\n--- Test 2: GPU 8 -> GPU 0 (cross-fabric reverse) ---" << std::endl;
    {
        g_packetsReceived.clear();
        g_testFlowId = 2;

        Ptr<FabricEndpoint> ep8 = DynamicCast<FabricEndpoint>(endpoints.Get(8));
        std::vector<uint8_t> data(1024, 0xCD);
        ep8->SendData(0, data.data(), 1024, g_testFlowId, 0);

        Simulator::Stop(Seconds(1.0));
        Simulator::Run();

        std::cout << "Packets received: " << g_packetsReceived[g_testFlowId] << std::endl;
    }

    // Test 3: GPU 10 -> GPU 0 (cross-fabric, non-gateway sender)
    std::cout << "\n--- Test 3: GPU 10 -> GPU 0 (cross-fabric, non-gateway) ---" << std::endl;
    {
        g_packetsReceived.clear();
        g_testFlowId = 3;

        Ptr<FabricEndpoint> ep10 = DynamicCast<FabricEndpoint>(endpoints.Get(10));
        std::vector<uint8_t> data(1024, 0xEF);
        ep10->SendData(0, data.data(), 1024, g_testFlowId, 0);

        Simulator::Stop(Seconds(1.0));
        Simulator::Run();

        std::cout << "Packets received: " << g_packetsReceived[g_testFlowId] << std::endl;
    }

    // Test 4: Multiple senders to GPU 0 (like Reduce)
    std::cout << "\n--- Test 4: GPUs 1,2,8,9,10 -> GPU 0 (multi-sender) ---" << std::endl;
    {
        g_packetsReceived.clear();
        g_testFlowId = 4;

        std::vector<uint8_t> data(1024, 0xAB);
        std::vector<uint16_t> senders = {1, 2, 8, 9, 10};

        for (uint16_t srcRank : senders)
        {
            Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(srcRank));
            if (ep)
            {
                ep->SendData(0, data.data(), 1024, g_testFlowId, 0);
            }
        }

        Simulator::Stop(Seconds(1.0));
        Simulator::Run();

        std::cout << "Packets received: " << g_packetsReceived[g_testFlowId] << " (expected 5)" << std::endl;
    }

    Simulator::Destroy();

    std::cout << "\n=== Debug Test Complete ===" << std::endl;

    return 0;
}
