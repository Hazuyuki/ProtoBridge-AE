/*
 * FatTree AllToAll Test
 * Run FatTree AllToAll experiments and append to existing CSV
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <fstream>
#include <iomanip>
#include <set>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("FatTreeAllToAll");

static std::set<std::pair<uint16_t, uint16_t>> g_receivedFlows;
static uint64_t g_endTime = 0;
static uint32_t g_expectedFlows = 0;

void
PacketReceived(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    g_receivedFlows.insert({destRank, header.GetFlowId()});
    g_endTime = Simulator::Now().GetNanoSeconds();
    if (g_receivedFlows.size() >= g_expectedFlows)
    {
        Simulator::Stop();
    }
}

std::string FormatSize(uint64_t bytes)
{
    if (bytes < 1024) return std::to_string(bytes) + " B";
    if (bytes < 1024*1024) return std::to_string(bytes/1024) + " KB";
    return std::to_string(bytes/(1024*1024)) + " MB";
}

class FatTreeBuilder
{
public:
    NodeContainer nodes;
    std::vector<Ptr<FabricEndpoint>> endpoints;
    uint32_t numGpus;

    void Build(uint32_t n, const std::string& bandwidth, const std::string& latency)
    {
        numGpus = n;

        uint32_t numLeafSwitches = 2;
        uint32_t gpusPerLeaf = numGpus / numLeafSwitches;
        uint32_t numSpineSwitches = gpusPerLeaf;

        nodes.Create(numGpus);

        NodeContainer leafSwitches, spineSwitches;
        leafSwitches.Create(numLeafSwitches);
        spineSwitches.Create(numSpineSwitches);
        nodes.Add(leafSwitches);
        nodes.Add(spineSwitches);

        PointToPointHelper p2p;
        p2p.SetDeviceAttribute("DataRate", StringValue(bandwidth));
        p2p.SetChannelAttribute("Delay", TimeValue(Time(latency)));

        NvSwitchHelper switchHelper;
        std::vector<Ptr<NetDevice>> leafSwDevs, spineSwDevs;

        for (uint32_t i = 0; i < numLeafSwitches; i++)
            leafSwDevs.push_back(switchHelper.Install(leafSwitches.Get(i)));
        for (uint32_t i = 0; i < numSpineSwitches; i++)
            spineSwDevs.push_back(switchHelper.Install(spineSwitches.Get(i)));

        std::vector<Mac48Address> gpuMacs(numGpus);
        std::vector<std::map<uint32_t, uint32_t>> gpuToLeafPort(numLeafSwitches);

        for (uint32_t i = 0; i < numGpus; i++)
        {
            uint32_t leafIdx = i / gpusPerLeaf;
            NetDeviceContainer link = p2p.Install(nodes.Get(i), leafSwitches.Get(leafIdx));
            switchHelper.AddPort(leafSwDevs[leafIdx], link.Get(1));
            gpuMacs[i] = Mac48Address::ConvertFrom(link.Get(0)->GetAddress());
            gpuToLeafPort[leafIdx][i] = leafSwDevs[leafIdx]->GetObject<NvSwitch>()->GetNPorts() - 1;
        }

        std::vector<std::map<uint32_t, uint32_t>> leafToSpinePort(numLeafSwitches);
        std::vector<std::map<uint32_t, uint32_t>> spineToLeafPort(numSpineSwitches);

        for (uint32_t l = 0; l < numLeafSwitches; l++)
        {
            for (uint32_t s = 0; s < numSpineSwitches; s++)
            {
                NetDeviceContainer link = p2p.Install(leafSwitches.Get(l), spineSwitches.Get(s));
                switchHelper.AddPort(leafSwDevs[l], link.Get(0));
                switchHelper.AddPort(spineSwDevs[s], link.Get(1));
                leafToSpinePort[l][s] = leafSwDevs[l]->GetObject<NvSwitch>()->GetNPorts() - 1;
                spineToLeafPort[s][l] = spineSwDevs[s]->GetObject<NvSwitch>()->GetNPorts() - 1;
            }
        }

        for (uint32_t l = 0; l < numLeafSwitches; l++)
        {
            Ptr<NvSwitch> leafSw = DynamicCast<NvSwitch>(leafSwDevs[l]);
            for (uint32_t gpuRank = 0; gpuRank < numGpus; gpuRank++)
            {
                uint32_t targetLeaf = gpuRank / gpusPerLeaf;
                if (targetLeaf == l)
                    leafSw->AddStaticRoute(gpuMacs[gpuRank], gpuToLeafPort[l][gpuRank]);
                else
                {
                    uint32_t spineIdx = gpuRank % numSpineSwitches;
                    leafSw->AddStaticRoute(gpuMacs[gpuRank], leafToSpinePort[l][spineIdx]);
                }
            }
        }

        for (uint32_t s = 0; s < numSpineSwitches; s++)
        {
            Ptr<NvSwitch> spineSw = DynamicCast<NvSwitch>(spineSwDevs[s]);
            for (uint32_t gpuRank = 0; gpuRank < numGpus; gpuRank++)
            {
                uint32_t targetLeaf = gpuRank / gpusPerLeaf;
                spineSw->AddStaticRoute(gpuMacs[gpuRank], spineToLeafPort[s][targetLeaf]);
            }
        }

        NodeContainer gpuNodes;
        for (uint32_t i = 0; i < numGpus; i++)
            gpuNodes.Add(nodes.Get(i));

        for (uint32_t i = 0; i < gpuNodes.GetN(); i++)
        {
            Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
            ep->SetRank(i);
            ep->SetNumVirtualChannels(1);
            ep->SetVcCredits(0, 100*1024*1024);
            ep->SetBypassReorderBuffer(true);

            for (uint32_t d = 0; d < gpuNodes.Get(i)->GetNDevices(); d++)
            {
                Ptr<PointToPointNetDevice> dev = DynamicCast<PointToPointNetDevice>(gpuNodes.Get(i)->GetDevice(d));
                if (dev)
                    ep->AddNetDevice(dev);
            }

            gpuNodes.Get(i)->AggregateObject(ep);
            endpoints.push_back(ep);
        }

        for (uint32_t i = 0; i < numGpus; i++)
        {
            for (uint32_t j = 0; j < numGpus; j++)
            {
                if (i == j) continue;
                endpoints[i]->SetRoutingEntry(j, 0);
                endpoints[i]->SetNeighborMac(j, gpuMacs[j]);
            }
        }
    }
};

double RunAllToAll(FatTreeBuilder& topo, uint64_t dataSize)
{
    for (auto& ep : topo.endpoints)
        ep->SetReceiveCallback(MakeCallback(&PacketReceived));

    g_receivedFlows.clear();
    g_endTime = 0;
    uint64_t startTime = Simulator::Now().GetNanoSeconds();

    std::vector<uint8_t> data(dataSize, 0xAB);

    g_expectedFlows = topo.numGpus * (topo.numGpus - 1);
    for (uint32_t src = 0; src < topo.numGpus; src++)
    {
        for (uint32_t dest = 0; dest < topo.numGpus; dest++)
        {
            if (src == dest) continue;
            topo.endpoints[src]->SendData(dest, data.data(), dataSize, src * 100 + dest, 0);
        }
    }

    Simulator::Stop(Seconds(30.0));
    Simulator::Run();

    uint64_t duration = g_endTime - startTime;
    Simulator::Destroy();

    return duration / 1000.0;
}

int main(int argc, char* argv[])
{
    uint32_t numGpus = 8;
    std::string bandwidth = "2400Gbps";
    std::string latency = "500ns";

    CommandLine cmd;
    cmd.AddValue("bandwidth", "Link bandwidth", bandwidth);
    cmd.Parse(argc, argv);

    std::cout << "=== FatTree AllToAll Test (" << bandwidth << ") ===" << std::endl;

    std::vector<uint64_t> dataSizes = {
        4*1024, 16*1024, 64*1024, 256*1024,
        1*1024*1024, 4*1024*1024, 16*1024*1024
    };

    std::ofstream csv("src/gpu-cluster/experiments/fattree-alltoall.csv");
    csv << "topology,collective,data_size_bytes,data_size_str,duration_us,num_packets\n";

    for (const auto& dataSize : dataSizes)
    {
        std::cout << FormatSize(dataSize) << ": ";

        FatTreeBuilder topo;
        topo.Build(numGpus, bandwidth, latency);

        double duration = RunAllToAll(topo, dataSize);
        uint32_t numPackets = g_receivedFlows.size();

        std::cout << duration << " µs (" << numPackets << " packets)" << std::endl;

        csv << "FatTree,AllToAll," << dataSize << "," << FormatSize(dataSize)
            << "," << duration << "," << numPackets << "\n";
    }

    csv.close();
    std::cout << "Results saved to fattree-alltoall.csv" << std::endl;

    return 0;
}