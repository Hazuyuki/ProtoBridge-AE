#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("TestRng");

int main(int argc, char *argv[])
{
    // Test the random variable directly
    Ptr<UniformRandomVariable> rng = CreateObject<UniformRandomVariable>();
    rng->SetStream(1);

    std::cout << "Testing UniformRandomVariable with stream 1:" << std::endl;
    for (int i = 0; i < 10; ++i)
    {
        double val = rng->GetValue();
        std::cout << "  " << val << " (less than 0.5? " << (val < 0.5 ? "yes" : "no") << ")" << std::endl;
    }

    // Test with stream 1001
    rng = CreateObject<UniformRandomVariable>();
    rng->SetStream(1001);
    std::cout << "\nTesting UniformRandomVariable with stream 1001:" << std::endl;
    for (int i = 0; i < 10; ++i)
    {
        double val = rng->GetValue();
        std::cout << "  " << val << " (less than 0.5? " << (val < 0.5 ? "yes" : "no") << ")" << std::endl;
    }

    // Test the degradation model directly
    std::cout << "\nTesting LinkDegradationModel:" << std::endl;
    Ptr<LinkDegradationModel> model = CreateObject<LinkDegradationModel>();
    model->SetPacketLossRate(0.5);

    rng = CreateObject<UniformRandomVariable>();
    rng->SetStream(42);
    model->SetRandomStream(rng);

    // Create dummy packets
    int passed = 0;
    int dropped = 0;
    for (int i = 0; i < 100; ++i)
    {
        Ptr<Packet> pkt = Create<Packet>(100);
        if (model->ProcessPacket(pkt))
        {
            passed++;
        }
        else
        {
            dropped++;
        }
    }
    std::cout << "  Passed: " << passed << ", Dropped: " << dropped << std::endl;

    return 0;
}
