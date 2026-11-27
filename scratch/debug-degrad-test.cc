#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("DebugDegradTest");

uint32_t receivedCount = 0;
uint32_t forwardCount = 0;

void
OnPacketReceived(uint16_t rank, Ptr<Packet> packet, FabricHeader header)
{
    NS_LOG_UNCOND("RX at rank " << rank << " src=" << header.GetSourceRank() << " dst=" << header.GetDestRank());
    if (header.GetDestRank() == rank)
        receivedCount++;
    else
        forwardCount++;
}

int main(int argc, char *argv[])
{
    LogComponentEnable("DebugDegradTest", LOG_LEVEL_INFO);
    LogComponentEnable("FabricEndpoint", LOG_LEVEL_DEBUG);
    LogComponentEnable("LinkDegradationModel", LOG_LEVEL_DEBUG);

    GpuClusterTopologyHelper helper(4, 0);
    helper.SetLinkDataRate("100Gbps");
    helper.SetLinkDelay("500ns");

    // Create degradation model with 50% packet loss
    Ptr<LinkDegradationModel> degradModel = CreateObject<LinkDegradationModel>();
    degradModel->SetPacketLossRate(0.5);
    // Use a seeded random stream for reproducibility
    Ptr<UniformRandomVariable> rng = CreateObject<UniformRandomVariable>();
    rng->SetStream(1000);  // Fixed stream
    degradModel->SetRandomStream(rng);

    helper.SetLinkDegradationModel(degradModel);
    NodeContainer nodes = helper.BuildRing();
    ApplicationContainer endpoints = helper.GetEndpoints();

    for (uint32_t i = 0; i < 4; ++i)
    {
        Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(i));
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 10000);
        ep->SetReceiveCallback(MakeCallback(&OnPacketReceived));
    }

    endpoints.Start(Seconds(0));

    Ptr<FabricEndpoint> ep0 = DynamicCast<FabricEndpoint>(endpoints.Get(0));

    // Just send 10 packets
    for (uint32_t i = 0; i < 10; ++i)
    {
        uint8_t data[] = {0x02};
        ep0->SendData(2, data, sizeof(data), i, 0);
    }

    Simulator::Stop(MicroSeconds(5000));
    Simulator::Run();

    NS_LOG_UNCOND("Results: received=" << receivedCount << " forwarded=" << forwardCount);

    Simulator::Destroy();
    return 0;
}
