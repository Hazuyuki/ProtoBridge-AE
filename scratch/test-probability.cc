#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("TestProbability");

uint32_t receivedCount = 0;

void
OnPacketReceived(uint16_t rank, Ptr<Packet> packet, FabricHeader header)
{
    if (header.GetDestRank() == 2)
    {
        receivedCount++;
    }
}

int main(int argc, char *argv[])
{
    LogComponentEnable("TestProbability", LOG_LEVEL_INFO);
    LogComponentEnable("FabricEndpoint", LOG_LEVEL_DEBUG);

    GpuClusterTopologyHelper helper(4, 0);
    helper.SetLinkDataRate("100Gbps");
    helper.SetLinkDelay("500ns");

    // Create degradation model with 50% packet loss
    Ptr<LinkDegradationModel> degradModel = CreateObject<LinkDegradationModel>();
    degradModel->SetPacketLossRate(0.5);
    helper.SetLinkDegradationModel(degradModel);

    NodeContainer nodes = helper.BuildRing();
    ApplicationContainer endpoints = helper.GetEndpoints();

    for (uint32_t i = 0; i < 4; ++i)
    {
        Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(i));
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 10000);
    }

    endpoints.Start(Seconds(0));

    Ptr<FabricEndpoint> ep0 = DynamicCast<FabricEndpoint>(endpoints.Get(0));
    Ptr<FabricEndpoint> ep2 = DynamicCast<FabricEndpoint>(endpoints.Get(2));

    ep2->SetReceiveCallback(MakeCallback(&OnPacketReceived));

    // Send 100 packets like the test
    for (uint32_t i = 0; i < 100; ++i)
    {
        uint8_t data[] = {0x02};
        ep0->SendData(2, data, sizeof(data), i, 0);
    }

    Simulator::Stop(MicroSeconds(5000));
    Simulator::Run();

    std::cout << "Results: received " << receivedCount << " packets out of 100" << std::endl;
    std::cout << "Expected: ~25 packets (50% loss at 2 hops = 25% survival rate)" << std::endl;

    Simulator::Destroy();
    return 0;
}
