#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("TestStreamIds");

int main(int argc, char *argv[])
{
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
        Ptr<LinkDegradationModel> model = ep->GetLinkDegradationModel();

        if (model)
        {
            std::cout << "Node " << i << " degradation model:" << std::endl;
            std::cout << "  Packet loss rate: " << model->GetPacketLossRate() << std::endl;

            // Try to get the random stream info
            // We can't directly access the RNG, but we can test it
            Ptr<Packet> pkt = Create<Packet>(100);
            for (int j = 0; j < 10; ++j)
            {
                pkt = Create<Packet>(100);
                bool pass = model->ProcessPacket(pkt);
                std::cout << "  Test packet " << j << ": " << (pass ? "PASS" : "DROP") << std::endl;
            }
        }
    }

    return 0;
}