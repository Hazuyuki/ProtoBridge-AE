/*
 * ring-simulation-experiments.cc
 *
 * Actual packet-level simulation for Ring topology collectives
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <fstream>
#include <iomanip>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("RingSimulationExperiments");

static std::set<uint16_t> g_receivedRanks;
static uint64_t g_endTime = 0;
static uint32_t g_expected = 0;

void
PacketReceived(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    g_receivedRanks.insert(destRank);
    g_endTime = Simulator::Now().GetNanoSeconds();
    if (g_receivedRanks.size() >= g_expected)
    {
        Simulator::Stop();
    }
}

std::string FormatSize(uint64_t bytes)
{
    if (bytes < 1024) return std::to_string(bytes) + " B";
    if (bytes < 1024*1024) return std::to_string(bytes/1024) + " KB";
    if (bytes < 1024*1024*1024) return std::to_string(bytes/(1024*1024)) + " MB";
    return std::to_string(bytes/(1024*1024*1024)) + " GB";
}

double RunRingSimulation(uint32_t numGpus, const std::string& collective, uint64_t dataSize)
{
    NodeContainer nodes;
    nodes.Create(numGpus);

    PointToPointHelper p2p;
    // A800 NVLink 3.0: 8 lanes per GPU, 50 GB/s bidirectional per lane
    // For ring: 4 lanes per neighbor = 200 GB/s bidir = 100 GB/s unidir = 800 Gbps
    p2p.SetDeviceAttribute("DataRate", StringValue("800Gbps"));
    p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(500)));

    // Create ring
    for (uint32_t i = 0; i < numGpus; i++)
    {
        p2p.Install(nodes.Get(i), nodes.Get((i+1) % numGpus));
    }

    // Install endpoints
    std::vector<Ptr<FabricEndpoint>> endpoints;

    // Map device to neighbor
    std::vector<std::map<uint32_t, uint16_t>> deviceToNeighbor(numGpus);

    for (uint32_t i = 0; i < numGpus; i++)
    {
        Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
        ep->SetRank(i);
        ep->SetNumVirtualChannels(1);
        ep->SetVcCredits(0, 65536);
        ep->SetBypassReorderBuffer(true);

        for (uint32_t d = 0; d < nodes.Get(i)->GetNDevices(); d++)
        {
            Ptr<PointToPointNetDevice> dev = DynamicCast<PointToPointNetDevice>(nodes.Get(i)->GetDevice(d));
            if (dev)
            {
                ep->AddNetDevice(dev);

                // Find neighbor
                Ptr<Channel> channel = dev->GetChannel();
                for (uint32_t c = 0; c < channel->GetNDevices(); c++)
                {
                    Ptr<NetDevice> peerDev = channel->GetDevice(c);
                    if (peerDev != dev)
                    {
                        for (uint32_t j = 0; j < numGpus; j++)
                        {
                            for (uint32_t pd = 0; pd < nodes.Get(j)->GetNDevices(); pd++)
                            {
                                if (nodes.Get(j)->GetDevice(pd) == peerDev)
                                {
                                    deviceToNeighbor[i][d] = j;
                                    ep->SetNeighborMac(j, Mac48Address::ConvertFrom(peerDev->GetAddress()));
                                }
                            }
                        }
                    }
                }
            }
        }

        nodes.Get(i)->AggregateObject(ep);
        endpoints.push_back(ep);
    }

    // Setup routing
    for (uint32_t i = 0; i < numGpus; i++)
    {
        Ptr<FabricEndpoint> ep = endpoints[i];
        for (uint32_t j = 0; j < numGpus; j++)
        {
            if (i == j) continue;

            uint32_t forwardDist = (j > i) ? (j - i) : (numGpus - i + j);
            uint32_t backwardDist = (i > j) ? (i - j) : (numGpus - j + i);

            uint16_t firstHop = (forwardDist <= backwardDist)
                                ? ((i + 1) % numGpus)
                                : ((i - 1 + numGpus) % numGpus);

            uint32_t deviceIdx = 0;
            for (auto& kv : deviceToNeighbor[i])
            {
                if (kv.second == firstHop)
                {
                    deviceIdx = kv.first;
                    break;
                }
            }

            ep->SetRoutingEntry(j, deviceIdx);
        }
    }

    // Set callback on all endpoints
    for (auto& ep : endpoints)
    {
        ep->SetReceiveCallback(MakeCallback(&PacketReceived));
    }

    // Reset counters
    g_receivedRanks.clear();
    g_endTime = 0;
    uint64_t startTime = Simulator::Now().GetNanoSeconds();

    std::vector<uint8_t> data(dataSize, 0xAB);
    uint16_t flowId = 1;

    if (collective == "Reduce" || collective == "AllReduce" || collective == "AllGather")
    {
        // All GPUs send to GPU 0
        g_expected = numGpus - 1;
        for (uint32_t src = 1; src < numGpus; src++)
        {
            endpoints[src]->SendData(0, data.data(), dataSize, flowId, 0);
        }
    }
    else if (collective == "Broadcast")
    {
        // GPU 0 sends to all others
        g_expected = numGpus - 1;
        for (uint32_t dest = 1; dest < numGpus; dest++)
        {
            endpoints[0]->SendData(dest, data.data(), dataSize, flowId, 0);
        }
    }
    else if (collective == "AllToAll")
    {
        // Each GPU sends to all others
        g_expected = numGpus * (numGpus - 1);
        for (uint32_t src = 0; src < numGpus; src++)
        {
            for (uint32_t dest = 0; dest < numGpus; dest++)
            {
                if (src == dest) continue;
                endpoints[src]->SendData(dest, data.data(), dataSize, flowId + src, 0);
            }
        }
    }

    Simulator::Stop(Seconds(10.0));
    Simulator::Run();

    uint64_t duration = g_endTime - startTime;

    Simulator::Destroy();

    return duration / 1000.0;  // microseconds
}

int main(int argc, char* argv[])
{
    uint32_t numGpus = 8;

    CommandLine cmd;
    cmd.AddValue("numGpus", "Number of GPUs", numGpus);
    cmd.Parse(argc, argv);

    std::cout << "========================================" << std::endl;
    std::cout << "Ring Topology Packet-Level Simulation" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Configuration: " << numGpus << " GPUs, Ring topology" << std::endl;
    std::cout << "Link: 800 Gbps (A800 NVLink 3.0, 4 lanes/link), 500 ns latency" << std::endl;
    std::cout << std::endl;

    std::vector<std::string> collectives = {"Reduce", "Broadcast", "AllToAll"};
    std::vector<uint64_t> dataSizes = {
        64*1024, 256*1024, 1*1024*1024, 4*1024*1024,
        16*1024*1024, 64*1024*1024, 256*1024*1024
    };

    std::ofstream csv("src/gpu-cluster/experiments/ring-simulation-results.csv");
    csv << "collective,data_size_bytes,data_size_str,duration_us\n";

    std::ofstream md("src/gpu-cluster/experiments/ring-simulation-report.md");
    md << "# Ring Topology Packet-Level Simulation Results\n\n";
    md << "**Date:** 2026-04-23\n\n";
    md << "**Configuration:**\n\n";
    md << "| Parameter | Value |\n";
    md << "|-----------|-------|\n";
    md << "| Number of GPUs | " << numGpus << " |\n";
    md << "| Topology | Ring |\n";
    md << "| Link Bandwidth | 800 Gbps (A800 NVLink 3.0, 4 lanes/link) |\n";
    md << "| Link Latency | 500 ns |\n\n";
    md << "## Results\n\n";
    md << "| Collective | Data Size | Duration (µs) |\n";
    md << "|------------|-----------|---------------|\n";

    int total = collectives.size() * dataSizes.size();
    int current = 0;

    for (const auto& coll : collectives)
    {
        std::cout << "\n--- Collective: " << coll << " ---" << std::endl;

        for (const auto& size : dataSizes)
        {
            current++;
            std::cout << "  [" << current << "/" << total << "] " << FormatSize(size) << ": ";

            double duration = RunRingSimulation(numGpus, coll, size);

            std::cout << duration << " µs" << std::endl;

            csv << coll << "," << size << "," << FormatSize(size) << "," << duration << "\n";
            md << "| " << coll << " | " << FormatSize(size) << " | " << duration << " |\n";
        }
    }

    md << "\n## Notes\n\n";
    md << "- **Reduce**: All GPUs send to GPU 0 (N-1 packets)\n";
    md << "- **Broadcast**: GPU 0 sends to all others (N-1 packets)\n";
    md << "- **AllToAll**: Each GPU sends to all others (N*(N-1) packets)\n";
    md << "- Duration measured from first packet send to last packet receive\n";

    csv.close();
    md.close();

    std::cout << "\n========================================" << std::endl;
    std::cout << "Results saved to src/gpu-cluster/experiments/" << std::endl;
    std::cout << "========================================" << std::endl;

    return 0;
}