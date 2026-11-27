/*
 * NCCL-Style Ring AllReduce Simulation (Packet-Level)
 *
 * Supports two topology modes:
 * - Ring (4 GPUs): physical ring with direct links between neighbors
 * - Switched (8 GPUs): logical ring through NVSwitch with full connectivity
 *
 * Uses protocol-aware sending (SendDataAutoProtocol) and
 * size-dependent startup delay (NCCL kernel launch overhead).
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"
#include <fstream>
#include <map>
#include <cmath>
#include <iomanip>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("NcclRingAllreduce");

// Ring topology for ≤4 GPUs (direct links between neighbors)
class RingAllReduceTopology
{
public:
    NodeContainer nodes;
    std::vector<Ptr<FabricEndpoint>> endpoints;
    Ptr<RingAllReduce> ringAllReduce;
    uint32_t numGpus = 4;
    uint64_t linkBandwidthBps;
    uint64_t latencyNs;
    uint64_t startupDelayNs;

    void BuildRing(uint32_t n, uint64_t bwPerLink, uint64_t latNs, uint64_t startupNs)
    {
        numGpus = n;
        linkBandwidthBps = bwPerLink;
        latencyNs = latNs;
        startupDelayNs = startupNs;

        nodes.Create(numGpus);

        PointToPointHelper p2p;
        p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(bwPerLink)));
        p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(latNs)));

        for (uint32_t i = 0; i < numGpus; i++)
        {
            p2p.Install(nodes.Get(i), nodes.Get((i+1) % numGpus));
        }

        for (uint32_t i = 0; i < numGpus; i++)
        {
            Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
            ep->SetRank(i);
            ep->SetNumVirtualChannels(1);
            ep->SetVcCredits(0, 100*1024*1024);
            ep->SetBypassReorderBuffer(true);

            std::map<uint16_t, uint32_t> neighborToDevice;
            for (uint32_t d = 0; d < nodes.Get(i)->GetNDevices(); d++)
            {
                Ptr<PointToPointNetDevice> dev = DynamicCast<PointToPointNetDevice>(nodes.Get(i)->GetDevice(d));
                if (!dev) continue;

                ep->AddNetDevice(dev);

                Ptr<Channel> channel = dev->GetChannel();
                for (uint32_t c = 0; c < channel->GetNDevices(); c++)
                {
                    Ptr<NetDevice> peerDev = channel->GetDevice(c);
                    if (peerDev == dev) continue;

                    for (uint32_t n = 0; n < numGpus; n++)
                    {
                        for (uint32_t pd = 0; pd < nodes.Get(n)->GetNDevices(); pd++)
                        {
                            if (nodes.Get(n)->GetDevice(pd) == peerDev)
                            {
                                neighborToDevice[n] = d;
                                ep->SetNeighborMac(n, Mac48Address::ConvertFrom(peerDev->GetAddress()));
                            }
                        }
                    }
                }
            }

            // Route directly to each ring neighbor, clockwise for non-neighbors
            for (uint32_t j = 0; j < numGpus; j++)
            {
                if (i == j) continue;

                if (neighborToDevice.count(j))
                {
                    ep->SetRoutingEntry(j, neighborToDevice[j]);
                }
                else
                {
                    uint16_t clockwiseNeighbor = (i + 1) % numGpus;
                    uint32_t clockwiseDevice = neighborToDevice.count(clockwiseNeighbor) ?
                                              neighborToDevice[clockwiseNeighbor] : 0;
                    ep->SetRoutingEntry(j, clockwiseDevice);
                }
            }

            nodes.Get(i)->AggregateObject(ep);
            endpoints.push_back(ep);
        }

        for (auto& ep : endpoints)
        {
            ep->Initialize();
        }
    }
};

// Switched topology for 8 GPUs (all connect through NVSwitch)
// A800 8-GPU uses NVSwitch with full bisection bandwidth.
// Each GPU has 4 NVLinks to the switch, total 200 GB/s per direction.
class SwitchedRingAllReduceTopology
{
public:
    NodeContainer gpuNodes;
    Ptr<Node> switchNode;
    std::vector<Ptr<FabricEndpoint>> endpoints;
    Ptr<NvSwitch> nvSwitch;
    Ptr<RingAllReduce> ringAllReduce;
    uint32_t numGpus = 8;
    uint64_t linkBandwidthBps;
    uint64_t latencyNs;
    uint64_t startupDelayNs;
    uint32_t numLinksPerGpu;  // NVLinks per GPU to switch

    void BuildSwitched(uint32_t n, uint64_t bwPerLink, uint64_t latNs, uint64_t startupNs, uint32_t linksPerGpu = 4)
    {
        numGpus = n;
        linkBandwidthBps = bwPerLink;
        latencyNs = latNs;
        startupDelayNs = startupNs;
        numLinksPerGpu = linksPerGpu;

        gpuNodes.Create(numGpus);
        switchNode = CreateObject<Node>();

        PointToPointHelper p2p;
        p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(bwPerLink)));
        p2p.SetChannelAttribute("Delay", TimeValue(NanoSeconds(latNs)));

        // Install NVSwitch on switch node
        NvSwitchHelper switchHelper;
        Ptr<NetDevice> swDev = switchHelper.Install(switchNode);
        nvSwitch = DynamicCast<NvSwitch>(swDev);
        nvSwitch->SetVoqDepth(10000);
        nvSwitch->SetArbitrationInterval(100);

        // Connect each GPU to switch with numLinksPerGpu links
        // Track MAC addresses and port assignments for routing
        std::vector<std::vector<Mac48Address>> gpuMacs(numGpus);
        std::vector<std::vector<uint32_t>> gpuSwitchPorts(numGpus);

        for (uint32_t gpu = 0; gpu < numGpus; gpu++)
        {
            for (uint32_t link = 0; link < numLinksPerGpu; link++)
            {
                NetDeviceContainer devPair = p2p.Install(gpuNodes.Get(gpu), switchNode);
                Ptr<NetDevice> gpuDev = devPair.Get(0);
                Ptr<NetDevice> swDevPort = devPair.Get(1);

                uint32_t portIdx = nvSwitch->AddPort(DynamicCast<PointToPointNetDevice>(swDevPort));
                gpuMacs[gpu].push_back(Mac48Address::ConvertFrom(gpuDev->GetAddress()));
                gpuSwitchPorts[gpu].push_back(portIdx);
            }
        }

        // Set up static routing on switch: route to each GPU via first port
        for (uint32_t gpu = 0; gpu < numGpus; gpu++)
        {
            nvSwitch->AddStaticRoute(gpuMacs[gpu][0], gpuSwitchPorts[gpu][0]);
        }

        // Enable spray routing: each GPU can be reached via all its ports
        nvSwitch->SetSprayRouting(true);
        for (uint32_t gpu = 0; gpu < numGpus; gpu++)
        {
            nvSwitch->AddSprayPorts(gpuMacs[gpu][0], gpuSwitchPorts[gpu]);
        }

        // Install FabricEndpoint on each GPU
        for (uint32_t gpu = 0; gpu < numGpus; gpu++)
        {
            Ptr<FabricEndpoint> ep = CreateObject<FabricEndpoint>();
            ep->SetRank(gpu);
            ep->SetNumVirtualChannels(1);
            ep->SetVcCredits(0, 100*1024*1024);
            ep->SetBypassReorderBuffer(true);

            for (uint32_t link = 0; link < numLinksPerGpu; link++)
            {
                Ptr<PointToPointNetDevice> gpuDev = DynamicCast<PointToPointNetDevice>(
                    gpuNodes.Get(gpu)->GetDevice(link));
                ep->AddNetDevice(gpuDev);

                // Set neighbor MAC and routing for all other GPUs
                for (uint32_t dest = 0; dest < numGpus; dest++)
                {
                    if (dest == gpu) continue;
                    ep->SetNeighborMac(dest, gpuMacs[dest][0]);
                }
            }

            // Set routing: all destinations route via device 0 (or spray across all)
            for (uint32_t dest = 0; dest < numGpus; dest++)
            {
                if (dest == gpu) continue;
                ep->SetRoutingEntry(dest, 0);
            }

            // Enable spraying on the endpoint for multi-link bandwidth aggregation
            ep->SetSprayingEnabled(true);
            ep->SetSprayChunkSize(4 * 1024);  // 4 KB chunks for fine-grained spraying
            for (uint32_t dest = 0; dest < numGpus; dest++)
            {
                if (dest == gpu) continue;
                std::vector<uint32_t> routingDevices;
                for (uint32_t link = 0; link < numLinksPerGpu; link++)
                {
                    routingDevices.push_back(link);
                }
                ep->SetRoutingDevices(dest, routingDevices);
            }

            gpuNodes.Get(gpu)->AggregateObject(ep);
            endpoints.push_back(ep);
        }

        for (auto& ep : endpoints)
        {
            ep->Initialize();
        }
    }
};

static uint64_t g_durationNs = 0;

void
OnAllReduceComplete(uint64_t durationNs)
{
    g_durationNs = durationNs;
}

double
RunPacketLevelRingAllReduce(RingAllReduceTopology& topo, uint64_t dataSize)
{
    g_durationNs = 0;

    topo.ringAllReduce = CreateObject<RingAllReduce>();
    topo.ringAllReduce->Initialize(topo.numGpus, dataSize, topo.endpoints);
    topo.ringAllReduce->SetCompletionCallback(MakeCallback(&OnAllReduceComplete));
    topo.ringAllReduce->SetStartupDelay(NanoSeconds(topo.startupDelayNs));
    topo.ringAllReduce->Start();

    Simulator::Run();
    Simulator::Destroy();

    return g_durationNs / 1000.0;
}

double
RunSwitchedRingAllReduce(SwitchedRingAllReduceTopology& topo, uint64_t dataSize)
{
    g_durationNs = 0;

    topo.ringAllReduce = CreateObject<RingAllReduce>();
    topo.ringAllReduce->Initialize(topo.numGpus, dataSize, topo.endpoints);
    topo.ringAllReduce->SetCompletionCallback(MakeCallback(&OnAllReduceComplete));
    topo.ringAllReduce->SetStartupDelay(NanoSeconds(topo.startupDelayNs));
    topo.ringAllReduce->Start();

    Simulator::Run();
    Simulator::Destroy();

    return g_durationNs / 1000.0;
}

int main(int argc, char* argv[])
{
    CommandLine cmd;
    uint32_t numGpus = 4;
    uint64_t bandwidthGbps = 100;
    uint64_t latencyNs = 500;
    uint64_t startupDelayNs = 65000;     // 65 µs: large msg startup
    uint64_t smallStartupNs = 65000;     // 65 µs: same as large (flat startup)
    uint64_t startupThreshold = 1ULL * 1024ULL * 1024ULL;  // 1 MB
    std::string topology = "ring";       // "ring" or "switched"
    uint32_t linksPerGpu = 4;            // NVLinks per GPU to switch

    cmd.AddValue("numGpus", "Number of GPUs", numGpus);
    cmd.AddValue("bandwidth", "Link bandwidth in Gbps", bandwidthGbps);
    cmd.AddValue("latency", "Link latency in ns", latencyNs);
    cmd.AddValue("startup", "Startup delay in ns for large messages", startupDelayNs);
    cmd.AddValue("smallStartup", "Startup delay in ns for small messages", smallStartupNs);
    cmd.AddValue("startupThreshold", "Size threshold in bytes for startup transition", startupThreshold);
    cmd.AddValue("topology", "Topology type: ring or switched", topology);
    cmd.AddValue("linksPerGpu", "Links per GPU to switch (switched topology)", linksPerGpu);
    cmd.Parse(argc, argv);

    uint64_t bandwidthBps = bandwidthGbps * 1000000000ULL;

    auto getStartupDelay = [&](uint64_t dataSize) -> uint64_t {
        if (dataSize <= startupThreshold)
        {
            return smallStartupNs;
        }
        return startupDelayNs;
    };

    // Real NCCL measurements (A800 4-GPU and 8-GPU AllReduce)
    std::map<uint64_t, double> realNccl4 = {
        {64ULL*1024ULL, 65.0},
        {128ULL*1024ULL, 70.0},
        {256ULL*1024ULL, 67.0},
        {512ULL*1024ULL, 62.0},
        {1ULL*1024ULL*1024ULL, 69.0},
        {2ULL*1024ULL*1024ULL, 131.0},
        {4ULL*1024ULL*1024ULL, 143.0},
        {8ULL*1024ULL*1024ULL, 186.0},
        {16ULL*1024ULL*1024ULL, 289.0},
        {32ULL*1024ULL*1024ULL, 453.0},
        {64ULL*1024ULL*1024ULL, 832.0},
        {256ULL*1024ULL*1024ULL, 3080.0},
    };

    std::map<uint64_t, double> realNccl8 = {
        {64ULL*1024ULL, 85.0},
        {128ULL*1024ULL, 90.0},
        {256ULL*1024ULL, 90.0},
        {512ULL*1024ULL, 95.0},
        {1ULL*1024ULL*1024ULL, 95.0},
        {16ULL*1024ULL*1024ULL, 420.0},
        {64ULL*1024ULL*1024ULL, 1350.0},
        {256ULL*1024ULL*1024ULL, 5200.0},
    };

    // Select NCCL reference based on GPU count
    std::map<uint64_t, double>& realNccl = (numGpus == 8) ? realNccl8 : realNccl4;

    std::vector<uint64_t> sizes = {
        64ULL*1024ULL,
        128ULL*1024ULL, 256ULL*1024ULL, 512ULL*1024ULL, 1ULL*1024ULL*1024ULL,
        2ULL*1024ULL*1024ULL, 4ULL*1024ULL*1024ULL, 8ULL*1024ULL*1024ULL,
        16ULL*1024ULL*1024ULL, 32ULL*1024ULL*1024ULL, 64ULL*1024ULL*1024ULL,
        256ULL*1024ULL*1024ULL,
    };

    std::cout << "=== NCCL Ring AllReduce Simulation (Packet-Level) ===" << std::endl;
    std::cout << "Configuration:" << std::endl;
    std::cout << "  GPUs: " << numGpus << std::endl;
    std::cout << "  Topology: " << topology << std::endl;
    if (topology == "switched")
    {
        std::cout << "  Links per GPU: " << linksPerGpu << std::endl;
        std::cout << "  Aggregate BW per GPU: " << bandwidthGbps * linksPerGpu << " Gbps ("
                  << bandwidthGbps * linksPerGpu / 8 << " GB/s)" << std::endl;
    }
    std::cout << "  Link Bandwidth: " << bandwidthGbps << " Gbps (" << bandwidthGbps/8 << " GB/s)" << std::endl;
    std::cout << "  Link Latency: " << latencyNs << " ns" << std::endl;
    std::cout << "  Startup Delay: " << startupDelayNs << " ns (" << startupDelayNs/1000.0 << " µs)" << std::endl;
    std::cout << std::endl;

    double bwBytesPerSec = bandwidthGbps * 1e9 / 8.0;
    if (topology == "switched")
    {
        bwBytesPerSec *= linksPerGpu;  // Aggregate bandwidth
    }
    double factor = 2.0 * (numGpus - 1) / numGpus;

    std::cout << "Theoretical predictions:" << std::endl;
    std::cout << "  Ring formula: T = 2*(N-1)/N * D / BW + startup" << std::endl;
    std::cout << "  Factor: " << factor << std::endl;
    std::cout << "  Effective BW (bytes/s): " << bwBytesPerSec / 1e9 << " GB/s" << std::endl;
    std::cout << std::endl;

    std::cout << std::setw(10) << "Size"
              << std::setw(15) << "Sim (µs)"
              << std::setw(15) << "Theory (µs)"
              << std::setw(15) << "Real NCCL (µs)"
              << std::setw(12) << "Sim Error"
              << std::setw(12) << "Thy Error"
              << std::endl;
    std::cout << std::string(79, '-') << std::endl;

    double totalSimError = 0;
    double totalTheoryError = 0;
    int count = 0;

    for (auto size : sizes)
    {
        uint64_t sizeStartupNs = getStartupDelay(size);

        double simTime;
        if (topology == "switched")
        {
            SwitchedRingAllReduceTopology topo;
            topo.BuildSwitched(numGpus, bandwidthBps, latencyNs, sizeStartupNs, linksPerGpu);
            simTime = RunSwitchedRingAllReduce(topo, size);
        }
        else
        {
            RingAllReduceTopology topo;
            topo.BuildRing(numGpus, bandwidthBps, latencyNs, sizeStartupNs);
            simTime = RunPacketLevelRingAllReduce(topo, size);
        }

        double theoryTime = factor * size / bwBytesPerSec * 1e6 + sizeStartupNs / 1000.0;

        double realTime = realNccl.count(size) ? realNccl[size] : 0;

        std::cout << std::setw(10) << (size / 1024) << " KB"
                  << std::setw(15) << std::fixed << std::setprecision(1) << simTime
                  << std::setw(15) << theoryTime;

        if (realTime > 0)
        {
            double simError = std::abs(simTime - realTime) / realTime * 100;
            double thyError = std::abs(theoryTime - realTime) / realTime * 100;
            std::cout << std::setw(15) << realTime
                      << std::setw(10) << std::setprecision(1) << simError << "%"
                      << std::setw(10) << thyError << "%";
            totalSimError += simError;
            totalTheoryError += thyError;
            count++;
        }
        else
        {
            std::cout << std::setw(15) << "-"
                      << std::setw(12) << "-"
                      << std::setw(12) << "-";
        }
        std::cout << std::endl;
    }

    if (count > 0)
    {
        std::cout << std::string(79, '-') << std::endl;
        std::cout << "Average sim error: " << std::fixed << std::setprecision(1)
                  << totalSimError / count << "%" << std::endl;
        std::cout << "Average theory error: " << totalTheoryError / count << "%" << std::endl;
    }

    std::cout << std::endl;
    std::cout << "Notes:" << std::endl;
    std::cout << "  Step-serialized ring: N-1 steps per phase, 2 phases" << std::endl;
    std::cout << "  Protocol-aware sending: SendDataAutoProtocol (LL/LL128/SIMPLE)" << std::endl;
    std::cout << "  Startup delay models NCCL kernel launch overhead" << std::endl;

    return 0;
}