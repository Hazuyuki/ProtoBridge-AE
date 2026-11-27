#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("TestStreams");

int main(int argc, char *argv[])
{
    // Test the stream IDs used in BuildRing
    std::cout << "Testing stream IDs used in BuildRing:" << std::endl;

    for (uint32_t src = 0; src < 4; ++src)
    {
        Ptr<UniformRandomVariable> rng = CreateObject<UniformRandomVariable>();
        rng->SetStream(src * 1000 + 1);

        std::cout << "Node " << src << " (stream " << (src * 1000 + 1) << "): " << std::endl;

        // Simulate receiving 10 packets
        int passed = 0;
        int dropped = 0;
        for (int i = 0; i < 10; ++i)
        {
            double val = rng->GetValue();
            if (val < 0.5)
            {
                dropped++;
            }
            else
            {
                passed++;
            }
            std::cout << "  packet " << i << ": val=" << val << (val < 0.5 ? " DROP" : " PASS") << std::endl;
        }
        std::cout << "  Passed: " << passed << ", Dropped: " << dropped << std::endl;
        std::cout << std::endl;
    }

    return 0;
}