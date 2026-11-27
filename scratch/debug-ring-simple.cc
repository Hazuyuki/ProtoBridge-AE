#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("DebugRingSimple");

uint32_t receivedCount = 0;

void
OnPacketReceived(uint16_t rank, Ptr<Packet> packet, FabricHeader header)
{
    NS_LOG_UNCOND("RX at rank " << rank << " src=" << header.GetSourceRank() << " dst=" << header.GetDestRank());
    receivedCount++;
}

int main(int argc, char *argv[])
{
    LogComponentEnable("DebugRingSimple", LOG_LEVEL_INFO);
    LogComponentEnable("FabricEndpoint", LOG_LEVEL_DEBUG);

    GpuClusterTopologyHelper helper(4, 0);
    helper.SetLinkDataRate("100Gbps");
    helper.SetLinkDelay("500ns");

    // No degradation model
    NodeContainer nodes = helper.BuildRing();
    ApplicationContainer endpoints = helper.GetEndpoints();

    for (uint32_t i = 0; i < 4; ++i)
    {
        Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(i));
        std::cout << "Node " << i << " routing table:" << std::endl;
        for (uint32_t dst = 0; dst < 4; ++dst)
        {
            if (dst == i) continue;
            uint32_t devIdx = ep->GetRoutingDeviceIndex(dst);
            std::cout << "  to " << dst << " via device " << devIdx << std::endl;
        }
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 10000);
        ep->SetReceiveCallback(MakeCallback(&OnPacketReceived));
    }

    endpoints.Start(Seconds(0));

    Ptr<FabricEndpoint> ep0 = DynamicCast<FabricEndpoint>(endpoints.Get(0));
    Ptr<FabricEndpoint> ep2 = DynamicCast<FabricEndpoint>(endpoints.Get(2));

    // Send from node 0 to node 2
    uint8_t data[] = {0x02};
    ep0->SendData(2, data, sizeof(data), 0, 0);

    Simulator::Stop(MicroSeconds(5000));
    Simulator::Run();

    NS_LOG_UNCOND("Results: received=" << receivedCount);

    Simulator::Destroy();
    return 0;
}
