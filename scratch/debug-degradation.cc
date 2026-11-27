#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("DebugDegradation");

uint32_t receivedCount = 0;
uint32_t forwardedCount = 0;

void
OnPacketReceived(uint16_t rank, Ptr<Packet> packet, FabricHeader header)
{
    NS_LOG_UNCOND("Packet received at node " << rank << " from src " << header.GetSourceRank()
                  << " to dest " << header.GetDestRank() << " size=" << packet->GetSize());
    if (header.GetDestRank() == 2)
    {
        receivedCount++;
    }
}

int main(int argc, char *argv[])
{
    LogComponentEnable("DebugDegradation", LOG_LEVEL_INFO);
    LogComponentEnable("FabricEndpoint", LOG_LEVEL_DEBUG);
    LogComponentEnable("LinkDegradationModel", LOG_LEVEL_DEBUG);

    GpuClusterTopologyHelper helper(4, 0);
    helper.SetLinkDataRate("100Gbps");
    helper.SetLinkDelay("500ns");

    // Create degradation model with 50% packet loss
    Ptr<LinkDegradationModel> degradModel = CreateObject<LinkDegradationModel>();
    degradModel->SetPacketLossRate(0.5);
    Ptr<UniformRandomVariable> rng = CreateObject<UniformRandomVariable>();
    rng->SetStream(42);  // Fixed seed for reproducibility
    degradModel->SetRandomStream(rng);

    helper.SetLinkDegradationModel(degradModel);
    NodeContainer nodes = helper.BuildRing();
    ApplicationContainer endpoints = helper.GetEndpoints();

    for (uint32_t i = 0; i < 4; ++i)
    {
        Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(i));
        std::cout << "Node " << i << " has " << ep->GetNNetDevices() << " devices" << std::endl;

        // Check if degradation model is attached
        Ptr<LinkDegradationModel> model = ep->GetLinkDegradationModel();
        if (model)
        {
            std::cout << "  Node " << i << " has degradation model with loss rate="
                      << model->GetPacketLossRate() << std::endl;
        }
        else
        {
            std::cout << "  Node " << i << " has NO degradation model!" << std::endl;
        }

        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 10000);
    }

    endpoints.Start(Seconds(0));

    Ptr<FabricEndpoint> ep0 = DynamicCast<FabricEndpoint>(endpoints.Get(0));
    Ptr<FabricEndpoint> ep2 = DynamicCast<FabricEndpoint>(endpoints.Get(2));

    ep2->SetReceiveCallback(MakeCallback(&OnPacketReceived));

    // Send 10 packets
    for (uint32_t i = 0; i < 10; ++i)
    {
        uint8_t data[] = {0xAA, 0xBB, 0xCC};
        ep0->SendData(2, data, sizeof(data), i, 0);
    }

    Simulator::Stop(MicroSeconds(5000));
    Simulator::Run();

    std::cout << "Results: received " << receivedCount << " packets out of 10" << std::endl;

    Simulator::Destroy();
    return 0;
}
