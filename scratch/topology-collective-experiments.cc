/*
 * topology-collective-experiments.cc
 *
 * Comprehensive packet-level simulation experiments across:
 * - Topologies: Ring, FullMesh, Switched, FatTree
 * - Collectives: AllReduce, AllGather, Reduce, Broadcast, AllToAll
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <fstream>
#include <iomanip>
#include <set>
#include <map>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("TopologyCollectiveExperiments");

// Global tracking - use bytes received to properly account for sprayed chunks
static std::map<uint16_t, uint64_t> g_bytesReceived;  // destRank -> total bytes received
static uint64_t g_endTime = 0;
static uint64_t g_expectedBytes = 0;  // Total bytes expected across all destinations
static uint32_t g_packetCount = 0;    // Total packets received

void
PacketReceived(uint16_t destRank, Ptr<Packet> packet, FabricHeader header)
{
    // Track bytes received per destination
    g_bytesReceived[destRank] += header.GetPayloadSize();
    g_packetCount++;
    g_endTime = Simulator::Now().GetNanoSeconds();

    // Calculate total bytes received across all destinations
    uint64_t totalReceived = 0;
    for (const auto& pair : g_bytesReceived)
    {
        totalReceived += pair.second;
    }

    if (totalReceived >= g_expectedBytes)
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

class TopologyBuilder
{
public:
    NodeContainer nodes;
    std::vector<Ptr<FabricEndpoint>> endpoints;
    uint32_t numGpus;
    std::string topologyType;
    uint64_t totalBandwidthPerGpu;  // Total bandwidth per GPU in bps

    void BuildRing(uint32_t n, uint64_t totalBwPerGpu, const std::string& latency)
    {
        numGpus = n;
        topologyType = "Ring";
        totalBandwidthPerGpu = totalBwPerGpu;

        // Each GPU has 2 links in ring topology
        uint64_t linkBw = totalBwPerGpu / 2;
        std::string bandwidth = std::to_string(linkBw / 1000000000) + "Gbps";

        nodes.Create(numGpus);

        PointToPointHelper p2p;
        p2p.SetDeviceAttribute("DataRate", StringValue(bandwidth));
        p2p.SetChannelAttribute("Delay", TimeValue(Time(latency)));

        // Create ring links
        for (uint32_t i = 0; i < numGpus; i++)
        {
            p2p.Install(nodes.Get(i), nodes.Get((i+1) % numGpus));
        }

        InstallEndpoints();
        SetupRingRouting();
    }

    void BuildFullMesh(uint32_t n, uint64_t totalBwPerGpu, const std::string& latency)
    {
        numGpus = n;
        topologyType = "FullMesh";
        totalBandwidthPerGpu = totalBwPerGpu;

        // Each GPU has (numGpus-1) links in full mesh
        uint64_t linkBw = totalBwPerGpu / (numGpus - 1);
        std::string bandwidth = std::to_string(linkBw / 1000000000) + "Gbps";

        nodes.Create(numGpus);

        PointToPointHelper p2p;
        p2p.SetDeviceAttribute("DataRate", StringValue(bandwidth));
        p2p.SetChannelAttribute("Delay", TimeValue(Time(latency)));

        // Create all pairwise links
        for (uint32_t i = 0; i < numGpus; i++)
        {
            for (uint32_t j = i + 1; j < numGpus; j++)
            {
                p2p.Install(nodes.Get(i), nodes.Get(j));
            }
        }

        InstallEndpoints();
        SetupFullMeshRouting();
    }

    void BuildSwitched(uint32_t n, uint64_t totalBwPerGpu, const std::string& latency)
    {
        numGpus = n;
        topologyType = "Switched";
        totalBandwidthPerGpu = totalBwPerGpu;

        // Real NVSwitch model: each GPU has multiple NVLinks to the switch
        // The switch uses source-based routing to achieve non-blocking crossbar behavior
        // Each source→destination pair uses a different link at the destination
        uint32_t numLinksPerGpu = numGpus - 1;  // 7 links for 8 GPUs (full mesh through switch)
        uint64_t linkBw = totalBwPerGpu / numLinksPerGpu;
        std::string bandwidth = std::to_string(linkBw / 1000000000) + "Gbps";

        nodes.Create(numGpus);

        // Create switch node
        Ptr<Node> switchNode = CreateObject<Node>();
        nodes.Add(switchNode);

        PointToPointHelper p2p;
        p2p.SetDeviceAttribute("DataRate", StringValue(bandwidth));
        p2p.SetChannelAttribute("Delay", TimeValue(Time(latency)));

        // Install NvSwitch on switch node
        NvSwitchHelper switchHelper;
        switchHelper.SetAttribute("VoqDepth", UintegerValue(10000));  // Large VOQ for sprayed chunks
        Ptr<NetDevice> swDev = switchHelper.Install(switchNode);
        Ptr<NvSwitch> sw = DynamicCast<NvSwitch>(swDev);
        sw->SetSourceBasedRouting(true);  // Enable source-based routing for crossbar behavior

        // Connect each GPU to switch with multiple links
        // Store MAC addresses and port mappings for routing
        std::vector<std::vector<Mac48Address>> gpuLinkMacs(numGpus);  // GPU -> link MACs
        std::vector<std::vector<uint32_t>> gpuLinkPorts(numGpus);     // GPU -> link ports on switch

        for (uint32_t i = 0; i < numGpus; i++)
        {
            gpuLinkMacs[i].resize(numLinksPerGpu);
            gpuLinkPorts[i].resize(numLinksPerGpu);

            for (uint32_t link = 0; link < numLinksPerGpu; link++)
            {
                NetDeviceContainer l = p2p.Install(nodes.Get(i), switchNode);
                uint32_t port = switchHelper.AddPort(swDev, l.Get(1));
                gpuLinkMacs[i][link] = Mac48Address::ConvertFrom(l.Get(0)->GetAddress());
                gpuLinkPorts[i][link] = port;
            }
        }

        // Setup spray routing: distribute packets across destination's all links
        // This enables full bandwidth utilization for sprayed packets
        sw->SetSprayRouting(true);
        for (uint32_t dest = 0; dest < numGpus; dest++)
        {
            // Add all ports for this destination
            std::vector<uint32_t> destPorts;
            for (uint32_t link = 0; link < numLinksPerGpu; link++)
            {
                destPorts.push_back(gpuLinkPorts[dest][link]);
            }
            sw->AddSprayPorts(gpuLinkMacs[dest][0], destPorts);
        }

        // Also add static routes for fallback
        for (uint32_t dest = 0; dest < numGpus; dest++)
        {
            sw->AddStaticRoute(gpuLinkMacs[dest][0], gpuLinkPorts[dest][0]);
        }

        // Only install endpoints on GPU nodes (not switch)
        NodeContainer gpuNodes;
        for (uint32_t i = 0; i < numGpus; i++)
        {
            gpuNodes.Add(nodes.Get(i));
        }

        InstallEndpointsOnNodes(gpuNodes);
        SetupSwitchedRoutingMultiLink(numLinksPerGpu, gpuLinkMacs);
    }

    void BuildFatTree(uint32_t n, uint64_t totalBwPerGpu, const std::string& latency)
    {
        numGpus = n;
        topologyType = "FatTree";
        totalBandwidthPerGpu = totalBwPerGpu;

        // Each GPU has 1 link to leaf switch
        uint64_t linkBw = totalBwPerGpu;
        std::string bandwidth = std::to_string(linkBw / 1000000000) + "Gbps";

        // Two-level fat tree: leaf switches connect to GPUs, spine switches connect to leafs
        // For non-blocking FatTree: numSpine >= gpusPerLeaf (full bisection bandwidth)
        uint32_t numLeafSwitches = (numGpus <= 8) ? 2 : 4;
        uint32_t gpusPerLeaf = numGpus / numLeafSwitches;
        uint32_t numSpineSwitches = gpusPerLeaf;  // Non-blocking: spine count = gpus per leaf

        nodes.Create(numGpus);

        // Create switch nodes
        NodeContainer leafSwitches, spineSwitches;
        leafSwitches.Create(numLeafSwitches);
        spineSwitches.Create(numSpineSwitches);
        nodes.Add(leafSwitches);
        nodes.Add(spineSwitches);

        PointToPointHelper p2p;
        p2p.SetDeviceAttribute("DataRate", StringValue(bandwidth));
        p2p.SetChannelAttribute("Delay", TimeValue(Time(latency)));

        // Install NvSwitch on all switches
        NvSwitchHelper switchHelper;
        switchHelper.SetAttribute("VoqDepth", UintegerValue(10000));  // Large VOQ for sprayed chunks
        std::vector<Ptr<NetDevice>> leafSwDevs, spineSwDevs;

        for (uint32_t i = 0; i < numLeafSwitches; i++)
        {
            leafSwDevs.push_back(switchHelper.Install(leafSwitches.Get(i)));
        }
        for (uint32_t i = 0; i < numSpineSwitches; i++)
        {
            spineSwDevs.push_back(switchHelper.Install(spineSwitches.Get(i)));
        }

        // Store GPU MAC addresses and their port numbers on leaf switches for routing
        std::vector<Mac48Address> gpuMacs(numGpus);
        std::vector<std::map<uint32_t, uint32_t>> gpuToLeafPort(numLeafSwitches);  // leafIdx: gpuRank -> port

        // Connect GPUs to leaf switches
        for (uint32_t i = 0; i < numGpus; i++)
        {
            uint32_t leafIdx = i / gpusPerLeaf;
            NetDeviceContainer link = p2p.Install(nodes.Get(i), leafSwitches.Get(leafIdx));
            switchHelper.AddPort(leafSwDevs[leafIdx], link.Get(1));
            gpuMacs[i] = Mac48Address::ConvertFrom(link.Get(0)->GetAddress());
            gpuToLeafPort[leafIdx][i] = leafSwDevs[leafIdx]->GetObject<NvSwitch>()->GetNPorts() - 1;
        }

        // Store spine port mappings for routing
        std::vector<std::map<uint32_t, uint32_t>> leafToSpinePort(numLeafSwitches);  // leafIdx: spineIdx -> port
        std::vector<std::map<uint32_t, uint32_t>> spineToLeafPort(numSpineSwitches);  // spineIdx: leafIdx -> port

        // Connect leaf switches to spine switches (full mesh between levels)
        // Each leaf connects to ALL spine switches for non-blocking
        for (uint32_t l = 0; l < numLeafSwitches; l++)
        {
            for (uint32_t s = 0; s < numSpineSwitches; s++)
            {
                NetDeviceContainer link = p2p.Install(leafSwitches.Get(l), spineSwitches.Get(s));
                switchHelper.AddPort(leafSwDevs[l], link.Get(0));  // Device on leaf switch
                switchHelper.AddPort(spineSwDevs[s], link.Get(1)); // Device on spine switch

                // Record port mappings
                leafToSpinePort[l][s] = leafSwDevs[l]->GetObject<NvSwitch>()->GetNPorts() - 1;
                spineToLeafPort[s][l] = spineSwDevs[s]->GetObject<NvSwitch>()->GetNPorts() - 1;
            }
        }

        // Pre-populate MAC routing tables for non-blocking FatTree
        // Leaf switch routing:
        // - Local GPUs -> direct GPU ports
        // - Remote GPUs -> spine ports (hash by GPU rank to distribute across spines)
        for (uint32_t l = 0; l < numLeafSwitches; l++)
        {
            Ptr<NvSwitch> leafSw = DynamicCast<NvSwitch>(leafSwDevs[l]);

            for (uint32_t gpuRank = 0; gpuRank < numGpus; gpuRank++)
            {
                uint32_t targetLeaf = gpuRank / gpusPerLeaf;
                if (targetLeaf == l)
                {
                    // Local GPU: route to GPU port
                    leafSw->AddStaticRoute(gpuMacs[gpuRank], gpuToLeafPort[l][gpuRank]);
                }
                else
                {
                    // Remote GPU: route through spine (hash GPU rank to spine for load balancing)
                    uint32_t spineIdx = gpuRank % numSpineSwitches;
                    leafSw->AddStaticRoute(gpuMacs[gpuRank], leafToSpinePort[l][spineIdx]);
                }
            }
        }

        // Spine switch routing: route GPU MACs to appropriate leaf
        for (uint32_t s = 0; s < numSpineSwitches; s++)
        {
            Ptr<NvSwitch> spineSw = DynamicCast<NvSwitch>(spineSwDevs[s]);

            for (uint32_t gpuRank = 0; gpuRank < numGpus; gpuRank++)
            {
                uint32_t targetLeaf = gpuRank / gpusPerLeaf;
                spineSw->AddStaticRoute(gpuMacs[gpuRank], spineToLeafPort[s][targetLeaf]);
            }
        }

        // Install endpoints only on GPU nodes
        NodeContainer gpuNodes;
        for (uint32_t i = 0; i < numGpus; i++)
        {
            gpuNodes.Add(nodes.Get(i));
        }

        InstallEndpointsOnNodes(gpuNodes);
        SetupFatTreeRouting(gpusPerLeaf, numLeafSwitches, gpuMacs);
    }

private:
    void InstallEndpoints()
    {
        for (uint32_t i = 0; i < numGpus; i++)
        {
            Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
            ep->SetRank(i);
            ep->SetNumVirtualChannels(1);
            ep->SetVcCredits(0, 100*1024*1024);  // 100 MB credits for large packets
            ep->SetBypassReorderBuffer(true);

            for (uint32_t d = 0; d < nodes.Get(i)->GetNDevices(); d++)
            {
                Ptr<PointToPointNetDevice> dev = DynamicCast<PointToPointNetDevice>(nodes.Get(i)->GetDevice(d));
                if (dev)
                {
                    ep->AddNetDevice(dev);

                    // Find neighbor MAC
                    Ptr<Channel> channel = dev->GetChannel();
                    for (uint32_t c = 0; c < channel->GetNDevices(); c++)
                    {
                        Ptr<NetDevice> peerDev = channel->GetDevice(c);
                        if (peerDev != dev)
                        {
                            // Find neighbor rank
                            for (uint32_t j = 0; j < numGpus; j++)
                            {
                                if (j == i) continue;
                                for (uint32_t pd = 0; pd < nodes.Get(j)->GetNDevices(); pd++)
                                {
                                    if (nodes.Get(j)->GetDevice(pd) == peerDev)
                                    {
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
    }

    void InstallEndpointsOnNodes(NodeContainer gpuNodes)
    {
        for (uint32_t i = 0; i < gpuNodes.GetN(); i++)
        {
            Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
            ep->SetRank(i);
            ep->SetNumVirtualChannels(1);
            ep->SetVcCredits(0, 100*1024*1024);  // 100 MB credits for large packets
            ep->SetBypassReorderBuffer(true);

            for (uint32_t d = 0; d < gpuNodes.Get(i)->GetNDevices(); d++)
            {
                Ptr<PointToPointNetDevice> dev = DynamicCast<PointToPointNetDevice>(gpuNodes.Get(i)->GetDevice(d));
                if (dev)
                {
                    ep->AddNetDevice(dev);
                }
            }

            gpuNodes.Get(i)->AggregateObject(ep);
            endpoints.push_back(ep);
        }
    }

    void SetupRingRouting()
    {
        // Map device index to neighbor rank
        std::vector<std::map<uint32_t, uint16_t>> deviceToNeighbor(numGpus);

        for (uint32_t i = 0; i < numGpus; i++)
        {
            for (uint32_t d = 0; d < nodes.Get(i)->GetNDevices(); d++)
            {
                Ptr<PointToPointNetDevice> dev = DynamicCast<PointToPointNetDevice>(nodes.Get(i)->GetDevice(d));
                if (dev)
                {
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
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // Setup routing using shortest path
        for (uint32_t i = 0; i < numGpus; i++)
        {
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

                endpoints[i]->SetRoutingEntry(j, deviceIdx);
            }
        }
    }

    void SetupFullMeshRouting()
    {
        // In full mesh, each device connects to one peer
        // Device indices correspond to peer ranks (sorted)
        for (uint32_t i = 0; i < numGpus; i++)
        {
            uint32_t devIdx = 0;
            for (uint32_t j = 0; j < numGpus; j++)
            {
                if (i == j) continue;
                endpoints[i]->SetRoutingEntry(j, devIdx++);
            }
        }
    }

    void SetupSwitchedRouting()
    {
        // All traffic goes through device 0 (single link to switch)
        for (uint32_t i = 0; i < numGpus; i++)
        {
            for (uint32_t j = 0; j < numGpus; j++)
            {
                if (i == j) continue;
                endpoints[i]->SetRoutingEntry(j, 0);
            }
        }
    }

    void SetupSwitchedRoutingMultiLink(uint32_t numLinksPerGpu,
                                        const std::vector<std::vector<Mac48Address>>& gpuLinkMacs)
    {
        // Multi-link NVSwitch with spraying: each GPU has multiple links to switch
        // Enable spraying and set all links for each destination
        for (uint32_t i = 0; i < numGpus; i++)
        {
            endpoints[i]->SetSprayingEnabled(true);
            endpoints[i]->SetSprayChunkSize(128*1024);  // 128KB chunks (matches NCCL LL128 threshold)

            for (uint32_t j = 0; j < numGpus; j++)
            {
                if (i == j) continue;

                // Set all available devices for spraying to this destination
                std::vector<uint32_t> allDevices;
                for (uint32_t link = 0; link < numLinksPerGpu; link++)
                {
                    allDevices.push_back(link);
                }
                endpoints[i]->SetRoutingDevices(j, allDevices);
                endpoints[i]->SetNeighborMac(j, gpuLinkMacs[j][0]);
            }
        }
    }

    void SetupFatTreeRouting(uint32_t gpusPerLeaf, uint32_t numLeafSwitches,
                              const std::vector<Mac48Address>& gpuMacs)
    {
        // All GPUs use device 0 (connected to leaf switch)
        // Set routing and neighbor MAC for each destination
        for (uint32_t i = 0; i < numGpus; i++)
        {
            for (uint32_t j = 0; j < numGpus; j++)
            {
                if (i == j) continue;
                endpoints[i]->SetRoutingEntry(j, 0);
                endpoints[i]->SetNeighborMac(j, gpuMacs[j]);  // Set destination GPU's MAC
            }
        }
    }
};

double RunCollective(TopologyBuilder& topo, const std::string& collective, uint64_t dataSize)
{
    // Set callbacks on all endpoints
    for (auto& ep : topo.endpoints)
    {
        ep->SetReceiveCallback(MakeCallback(&PacketReceived));
    }

    // Reset counters
    g_bytesReceived.clear();
    g_packetCount = 0;
    g_endTime = 0;
    uint64_t startTime = Simulator::Now().GetNanoSeconds();

    std::vector<uint8_t> data(dataSize, 0xAB);

    if (collective == "Reduce")
    {
        // All GPUs send to GPU 0
        g_expectedBytes = dataSize * (topo.numGpus - 1);  // N-1 GPUs send dataSize each
        for (uint32_t src = 1; src < topo.numGpus; src++)
        {
            topo.endpoints[src]->SendData(0, data.data(), dataSize, src, 0);
        }
    }
    else if (collective == "Broadcast")
    {
        // GPU 0 sends to all others
        g_expectedBytes = dataSize * (topo.numGpus - 1);  // 1 GPU sends to N-1 destinations
        for (uint32_t dest = 1; dest < topo.numGpus; dest++)
        {
            topo.endpoints[0]->SendData(dest, data.data(), dataSize, dest, 0);
        }
    }
    else if (collective == "AllReduce" || collective == "AllGather")
    {
        // Simplified: all GPUs send to GPU 0 (reduce phase)
        g_expectedBytes = dataSize * (topo.numGpus - 1);  // N-1 GPUs send dataSize each
        for (uint32_t src = 1; src < topo.numGpus; src++)
        {
            topo.endpoints[src]->SendData(0, data.data(), dataSize, src, 0);
        }
    }
    else if (collective == "AllToAll")
    {
        // Each GPU sends to all others
        g_expectedBytes = dataSize * topo.numGpus * (topo.numGpus - 1);  // N*(N-1) flows, each dataSize
        for (uint32_t src = 0; src < topo.numGpus; src++)
        {
            for (uint32_t dest = 0; dest < topo.numGpus; dest++)
            {
                if (src == dest) continue;
                topo.endpoints[src]->SendData(dest, data.data(), dataSize, src * 100 + dest, 0);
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
    // A800 NVLink 3.0: 8 lanes/GPU, 50 GB/s bidir/lane = 400 GB/s bidir = 200 GB/s unidir = 1600 Gbps
    uint64_t totalBandwidthPerGpu = 1600ULL * 1000000000ULL;  // 1600 Gbps per GPU total
    std::string latency = "500ns";

    CommandLine cmd;
    cmd.AddValue("numGpus", "Number of GPUs", numGpus);
    cmd.AddValue("bandwidth", "Total bandwidth per GPU in Gbps (will be divided among links)",
                 totalBandwidthPerGpu);
    cmd.AddValue("latency", "Link latency", latency);
    cmd.Parse(argc, argv);

    // Convert Gbps to bps if user specified in Gbps
    if (totalBandwidthPerGpu < 1000000000ULL) {
        totalBandwidthPerGpu *= 1000000000ULL;
    }

    std::cout << "==================================================" << std::endl;
    std::cout << "Topology Collective Experiments" << std::endl;
    std::cout << "==================================================" << std::endl;
    std::cout << "Configuration: " << numGpus << " GPUs, "
              << totalBandwidthPerGpu / 1000000000ULL << " Gbps total per GPU, "
              << latency << " latency" << std::endl;
    std::cout << "\nPer-topology link bandwidth:" << std::endl;
    std::cout << "  Ring:     " << (totalBandwidthPerGpu / 2) / 1000000000ULL << " Gbps per link (2 links/GPU)" << std::endl;
    std::cout << "  FullMesh: " << (totalBandwidthPerGpu / (numGpus - 1)) / 1000000000ULL << " Gbps per link (" << (numGpus - 1) << " links/GPU)" << std::endl;
    std::cout << "  Switched: " << (totalBandwidthPerGpu / (numGpus - 1)) / 1000000000ULL << " Gbps per link (" << (numGpus - 1) << " links/GPU, crossbar)" << std::endl;
    std::cout << "  FatTree:  " << totalBandwidthPerGpu / 1000000000ULL << " Gbps per link (1 link/GPU)" << std::endl;
    std::cout << "\nNote: Switched topology uses source-based routing for non-blocking crossbar" << std::endl;
    std::cout << "      Each source→destination pair uses a different link at destination" << std::endl;

    std::map<std::string, std::vector<std::string>> topoCollectives = {
        {"Ring", {"Reduce", "Broadcast", "AllReduce", "AllGather", "AllToAll"}},
        {"FullMesh", {"Reduce", "Broadcast", "AllReduce", "AllGather", "AllToAll"}},
        {"Switched", {"Reduce", "Broadcast", "AllReduce", "AllGather", "AllToAll"}},
        {"FatTree", {"Reduce", "Broadcast", "AllReduce", "AllGather", "AllToAll"}}
    };
    // Same data sizes for all topologies
    std::vector<uint64_t> dataSizes = {
        4*1024,           // 4 KB
        16*1024,          // 16 KB
        64*1024,          // 64 KB
        256*1024,         // 256 KB
        1*1024*1024,      // 1 MB
        4*1024*1024,      // 4 MB
        16*1024*1024      // 16 MB
    };

    std::ofstream csv("src/gpu-cluster/experiments/topology-collective-results.csv");
    csv << "topology,collective,data_size_bytes,data_size_str,duration_us,num_packets\n";

    int total = 0;
    for (const auto& kv : topoCollectives) {
        total += kv.second.size() * dataSizes.size();
    }
    int current = 0;

    for (const auto& kv : topoCollectives)
    {
        const auto& topoName = kv.first;
        const auto& collNames = kv.second;

        std::cout << "\n=== Topology: " << topoName << " ===" << std::endl;

        for (const auto& collName : collNames)
        {
            std::cout << "  Collective: " << collName << std::endl;

            for (const auto& dataSize : dataSizes)
            {
                current++;
                std::cout << "    [" << current << "/" << total << "] " << FormatSize(dataSize) << ": ";

                TopologyBuilder topo;

                if (topoName == "Ring")
                    topo.BuildRing(numGpus, totalBandwidthPerGpu, latency);
                else if (topoName == "FullMesh")
                    topo.BuildFullMesh(numGpus, totalBandwidthPerGpu, latency);
                else if (topoName == "Switched")
                    topo.BuildSwitched(numGpus, totalBandwidthPerGpu, latency);
                else if (topoName == "FatTree")
                    topo.BuildFatTree(numGpus, totalBandwidthPerGpu, latency);

                double duration = RunCollective(topo, collName, dataSize);

                uint32_t numPackets = g_packetCount;

                std::cout << duration << " µs (" << numPackets << " packets)" << std::endl;

                csv << topoName << "," << collName << "," << dataSize << ","
                    << FormatSize(dataSize) << "," << duration << "," << numPackets << "\n";
            }
        }
    }

    csv.close();

    std::cout << "\n==================================================" << std::endl;
    std::cout << "Results saved to src/gpu-cluster/experiments/" << std::endl;
    std::cout << "==================================================" << std::endl;

    return 0;
}