#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("DebugFullMesh");

uint32_t receivedCount[4] = {0, 0, 0, 0};

void
OnPacketReceived(uint16_t rank, Ptr<Packet> packet, FabricHeader header)
{
    uint16_t destRank = header.GetDestRank();
    uint16_t srcRank = header.GetSourceRank();
    NS_LOG_UNCOND("Packet received at node " << rank << " from src " << srcRank << " to dest " << destRank);
    if (destRank < 4)
        receivedCount[destRank]++;
}

int main(int argc, char *argv[])
{
    LogComponentEnable("DebugFullMesh", LOG_LEVEL_INFO);
    LogComponentEnable("FabricEndpoint", LOG_LEVEL_DEBUG);

    GpuClusterTopologyHelper helper(4, 0);
    helper.SetLinkDataRate("100Gbps");
    helper.SetLinkDelay("500ns");
    NodeContainer nodes = helper.BuildFullMesh();
    ApplicationContainer endpoints = helper.GetEndpoints();

    for (uint32_t i = 0; i < 4; ++i)
    {
        Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(i));
        std::cout << "Node " << i << " has " << ep->GetNNetDevices() << " devices" << std::endl;
        
        // Print routing table
        for (uint32_t dst = 0; dst < 4; ++dst)
        {
            if (dst == i) continue;
            uint32_t devIdx = ep->GetRoutingDeviceIndex(dst);
            std::cout << "  Route to " << dst << " via device " << devIdx << std::endl;
        }
        
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 10000);
        ep->SetReceiveCallback(MakeCallback(&OnPacketReceived));
    }

    endpoints.Start(Seconds(0));

    Ptr<FabricEndpoint> ep0 = DynamicCast<FabricEndpoint>(endpoints.Get(0));

    uint8_t data[] = {0xAA, 0xBB, 0xCC};
    for (uint32_t dst = 1; dst < 4; ++dst)
    {
        std::cout << "Sending to dst " << dst << std::endl;
        ep0->SendData(dst, data, sizeof(data), dst, 0);
    }

    Simulator::Stop(MicroSeconds(1000));
    Simulator::Run();

    std::cout << "Results:" << std::endl;
    for (uint32_t i = 1; i < 4; ++i)
    {
        std::cout << "  Node " << i << " received: " << receivedCount[i] << std::endl;
    }

    Simulator::Destroy();
    return 0;
}
