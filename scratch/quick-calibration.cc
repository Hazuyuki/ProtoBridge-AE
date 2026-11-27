/*
 * Quick NCCL Calibration Test
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <map>
#include <iomanip>

using namespace ns3;

static std::map<uint16_t, uint64_t> g_bytesReceived;
static uint64_t g_endTime = 0;
static uint64_t g_expectedBytes = 0;

void PacketReceived(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    g_bytesReceived[destRank] += header.GetPayloadSize();
    g_endTime = Simulator::Now().GetNanoSeconds();
    uint64_t total = 0;
    for (const auto& p : g_bytesReceived) total += p.second;
    if (total >= g_expectedBytes) Simulator::Stop();
}

int main(int argc, char* argv[])
{
    uint64_t bw = 1200ULL * 1000000000ULL;  // 1200 Gbps
    uint32_t N = 4;

    std::cout << "=== Quick Calibration: 1200 Gbps NVLink ===" << std::endl;

    NodeContainer nodes;
    nodes.Create(N);

    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(bw)));
    p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));

    for (uint32_t i = 0; i < N; i++)
        p2p.Install(nodes.Get(i), nodes.Get((i+1) % N));

    std::vector<Ptr<FabricEndpoint>> eps;
    for (uint32_t i = 0; i < N; i++)
    {
        Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
        ep->SetRank(i);
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 100*1024*1024);
        ep->SetBypassReorderBuffer(true);

        for (uint32_t d = 0; d < nodes.Get(i)->GetNDevices(); d++)
        {
            auto dev = DynamicCast<PointToPointNetDevice>(nodes.Get(i)->GetDevice(d));
            if (dev)
            {
                ep->AddNetDevice(dev);
                auto channel = dev->GetChannel();
                for (uint32_t c = 0; c < channel->GetNDevices(); c++)
                {
                    auto peer = channel->GetDevice(c);
                    if (peer != dev)
                    {
                        for (uint32_t j = 0; j < N; j++)
                        {
                            if (j == i) continue;
                            for (uint32_t pd = 0; pd < nodes.Get(j)->GetNDevices(); pd++)
                            {
                                if (nodes.Get(j)->GetDevice(pd) == peer)
                                    ep->SetNeighborMac(j, Mac48Address::ConvertFrom(peer->GetAddress()));
                            }
                        }
                    }
                }
            }
        }
        for (uint32_t j = 0; j < N; j++)
            if (i != j) ep->SetRoutingEntry(j, 0);

        nodes.Get(i)->AggregateObject(ep);
        eps.push_back(ep);
    }

    // Real NCCL times (us)
    std::map<uint64_t, double> realTimes = {
        {1ULL*1024*1024, 69.0},
        {16ULL*1024*1024, 289.0},
    };

    std::cout << std::setw(10) << "Size" << std::setw(15) << "Real (us)"
              << std::setw(15) << "Sim (us)" << std::setw(12) << "Error" << std::endl;

    for (auto& kv : realTimes)
    {
        uint64_t size = kv.first;
        double realTime = kv.second;

        g_bytesReceived.clear();
        g_endTime = 0;

        for (auto& ep : eps)
        {
            ep->SetReceiveCallback(MakeCallback(&PacketReceived));
            ep->Initialize();
        }

        uint64_t segSize = size / N;
        std::vector<uint8_t> data(size, 0xAB);
        g_expectedBytes = size * N;

        // Ring AllReduce: 2*(N-1) steps
        for (uint32_t step = 0; step < 2*(N-1); step++)
        {
            for (uint32_t gpu = 0; gpu < N; gpu++)
            {
                uint32_t next = (gpu + 1) % N;
                eps[gpu]->SendData(next, data.data(), segSize, step*N+gpu, 0);
            }
        }

        Simulator::Stop(Seconds(10));
        Simulator::Run();
        Simulator::Destroy();

        double simTime = g_endTime / 1000.0;
        double error = std::abs(simTime - realTime) / realTime * 100;

        std::cout << std::setw(8) << size/1024 << " KB"
                  << std::setw(13) << std::fixed << std::setprecision(1) << realTime
                  << std::setw(15) << simTime
                  << std::setw(10) << std::setprecision(1) << error << "%" << std::endl;
    }

    return 0;
}
