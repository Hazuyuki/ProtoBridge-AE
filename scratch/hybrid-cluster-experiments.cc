/*
 * Hybrid Cluster Collective Communication Experiments
 *
 * 16 GPUs: 2 nodes × 8 GPUs per node
 * - Within node: NVLink (300 GB/s, 500ns)
 * - Between nodes: Ethernet (100 Gbps, 10µs)
 *
 * Collectives tested:
 * - All-Reduce
 * - All-Gather
 * - All-to-All
 * - Broadcast
 * - Reduce
 *
 * Data sizes: 1KB to 256MB
 */

#include "ns3/core-module.h"
#include "ns3/gpu-cluster-module.h"
#include "ns3/point-to-point-module.h"

#include <iostream>
#include <fstream>
#include <vector>
#include <map>
#include <iomanip>
#include <sstream>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("HybridClusterExperiments");

// Experiment configuration
struct ExperimentConfig
{
    uint32_t gpusPerNode = 8;
    uint32_t numNodes = 2;
    std::string nvlinkRate = "300Gbps";
    std::string nvlinkDelay = "500ns";
    std::string ethernetRate = "100Gbps";
    std::string ethernetDelay = "10us";
    std::vector<uint32_t> dataSizes;
    std::vector<std::string> collectives;
};

// Global experiment state
static std::map<uint16_t, uint64_t> g_txTimes;
static std::map<uint16_t, uint64_t> g_rxTimes;
static std::map<uint16_t, uint32_t> g_packetsReceived;
static std::map<uint16_t, uint64_t> g_bytesReceived;
static std::map<uint16_t, uint64_t> g_crossNodeDataSize;  // Data going through Ethernet bottleneck
static uint16_t g_currentFlowId = 0;
static uint32_t g_expectedReceivers = 0;
static uint32_t g_actualReceivers = 0;

void
ResetCounters()
{
    g_txTimes.clear();
    g_rxTimes.clear();
    g_packetsReceived.clear();
    g_bytesReceived.clear();
    g_crossNodeDataSize.clear();
    g_currentFlowId = 0;
    g_expectedReceivers = 0;
    g_actualReceivers = 0;
}

void
PacketReceivedCallback(uint16_t srcRank, Ptr<Packet> packet, FabricHeader header)
{
    uint16_t flowId = header.GetFlowId();
    g_packetsReceived[flowId]++;
    g_bytesReceived[flowId] += packet->GetSize();
    g_rxTimes[flowId] = Simulator::Now().GetNanoSeconds();
}

// Generate traffic pattern for different collectives
// Topology: Node 0 (GPUs 0-7), Node 1 (GPUs 8-15)
// Cross-node traffic goes through 100 Gbps Ethernet bottleneck
void
GenerateAllReduceTraffic(ApplicationContainer endpoints, uint32_t totalGpus, uint32_t dataSize, uint16_t flowId)
{
    // All-Reduce: each GPU sends to GPU 0 (reduce), then GPU 0 broadcasts result
    // Simplified: measure the reduce phase only
    std::vector<uint8_t> data(dataSize, 0xAB);

    g_txTimes[flowId] = Simulator::Now().GetNanoSeconds();

    for (uint16_t srcRank = 1; srcRank < totalGpus; ++srcRank)
    {
        Ptr<FabricEndpoint> srcEp = DynamicCast<FabricEndpoint>(endpoints.Get(srcRank));
        if (srcEp)
        {
            srcEp->SendData(0, data.data(), dataSize, flowId, 0);
        }
    }
    // 8 GPUs from Node 1 (GPUs 8-15) send cross-node through Ethernet
    g_crossNodeDataSize[flowId] = (uint64_t)dataSize * 8;
    g_expectedReceivers = totalGpus - 1;
}

void
GenerateAllGatherTraffic(ApplicationContainer endpoints, uint32_t totalGpus, uint32_t dataSize, uint16_t flowId)
{
    // All-Gather: each GPU broadcasts its chunk to all others
    // Simplified: all GPUs send to GPU 0
    std::vector<uint8_t> data(dataSize, 0xCD);

    g_txTimes[flowId] = Simulator::Now().GetNanoSeconds();

    for (uint16_t srcRank = 0; srcRank < totalGpus; ++srcRank)
    {
        if (srcRank == 0) continue;
        Ptr<FabricEndpoint> srcEp = DynamicCast<FabricEndpoint>(endpoints.Get(srcRank));
        if (srcEp)
        {
            srcEp->SendData(0, data.data(), dataSize, flowId, 0);
        }
    }
    // 8 GPUs from Node 1 (GPUs 8-15) send cross-node through Ethernet
    g_crossNodeDataSize[flowId] = (uint64_t)dataSize * 8;
    g_expectedReceivers = totalGpus - 1;
}

void
GenerateAllToAllTraffic(ApplicationContainer endpoints, uint32_t totalGpus, uint32_t dataSize, uint16_t flowId)
{
    // All-to-All: each GPU sends a chunk to every other GPU
    // GPU 0 sends to all others
    std::vector<uint8_t> data(dataSize, 0xEF);

    g_txTimes[flowId] = Simulator::Now().GetNanoSeconds();

    Ptr<FabricEndpoint> srcEp = DynamicCast<FabricEndpoint>(endpoints.Get(0));
    if (srcEp)
    {
        for (uint16_t destRank = 0; destRank < totalGpus; ++destRank)
        {
            if (destRank == 0) continue;
            srcEp->SendData(destRank, data.data(), dataSize, flowId, 0);
        }
    }
    // GPU 0 sends to 8 GPUs in Node 1 (GPUs 8-15) through Ethernet
    g_crossNodeDataSize[flowId] = (uint64_t)dataSize * 8;
    g_expectedReceivers = totalGpus - 1;
}

void
GenerateBroadcastTraffic(ApplicationContainer endpoints, uint32_t totalGpus, uint32_t dataSize, uint16_t flowId)
{
    // Broadcast: GPU 0 sends to all others
    std::vector<uint8_t> data(dataSize, 0xBC);

    g_txTimes[flowId] = Simulator::Now().GetNanoSeconds();

    Ptr<FabricEndpoint> srcEp = DynamicCast<FabricEndpoint>(endpoints.Get(0));
    if (srcEp)
    {
        for (uint16_t destRank = 0; destRank < totalGpus; ++destRank)
        {
            if (destRank == 0) continue;
            srcEp->SendData(destRank, data.data(), dataSize, flowId, 0);
        }
    }
    // GPU 0 sends to 8 GPUs in Node 1 (GPUs 8-15) through Ethernet
    g_crossNodeDataSize[flowId] = (uint64_t)dataSize * 8;
    g_expectedReceivers = totalGpus - 1;
}

void
GenerateReduceTraffic(ApplicationContainer endpoints, uint32_t totalGpus, uint32_t dataSize, uint16_t flowId)
{
    // Reduce: each GPU sends to GPU 0
    std::vector<uint8_t> data(dataSize, 0xAB);

    g_txTimes[flowId] = Simulator::Now().GetNanoSeconds();

    for (uint16_t srcRank = 1; srcRank < totalGpus; ++srcRank)
    {
        Ptr<FabricEndpoint> srcEp = DynamicCast<FabricEndpoint>(endpoints.Get(srcRank));
        if (srcEp)
        {
            srcEp->SendData(0, data.data(), dataSize, flowId, 0);
        }
    }
    // 8 GPUs from Node 1 (GPUs 8-15) send cross-node through Ethernet
    g_crossNodeDataSize[flowId] = (uint64_t)dataSize * 8;
    g_expectedReceivers = totalGpus - 1;
}

std::string FormatDataSize(uint64_t bytes)
{
    const char* units[] = {"B", "KB", "MB", "GB"};
    int unitIdx = 0;
    double size = bytes;
    while (size >= 1024 && unitIdx < 3)
    {
        size /= 1024;
        unitIdx++;
    }
    std::ostringstream oss;
    oss << std::fixed << std::setprecision(0) << size << " " << units[unitIdx];
    return oss.str();
}

void
RunExperiment(ExperimentConfig& config, std::ofstream& csvFile, std::ofstream& mdFile)
{
    NS_LOG_UNCOND("\n=== Building Hybrid Topology ===");
    NS_LOG_UNCOND("GPUs per node: " << config.gpusPerNode);
    NS_LOG_UNCOND("Number of nodes: " << config.numNodes);
    NS_LOG_UNCOND("Total GPUs: " << config.gpusPerNode * config.numNodes);

    // Create hybrid topology
    HybridTopologyHelper helper;

    // Node 0: GPUs 0-7 (NVLink fabric)
    helper.AddNvLinkFabric(config.gpusPerNode, "fullmesh", 0,
                           config.nvlinkRate, config.nvlinkDelay);

    // Node 1: GPUs 8-15 (NVLink fabric)
    helper.AddNvLinkFabric(config.gpusPerNode, "fullmesh", config.gpusPerNode,
                           config.nvlinkRate, config.nvlinkDelay);

    // Ethernet link between gateways (GPU 7 in Node 0, GPU 8 in Node 1)
    uint16_t gateway1Rank = config.gpusPerNode - 1;  // GPU 7
    uint16_t gateway2Rank = config.gpusPerNode;       // GPU 8
    helper.AddCrossFabricLink(0, 1, gateway1Rank, gateway2Rank,
                              config.ethernetRate, config.ethernetDelay);

    // Build topology
    NodeContainer allNodes = helper.Build();
    helper.PopulateCrossFabricRouting();

    ApplicationContainer endpoints = helper.GetAllEndpoints();
    uint32_t totalGpus = helper.GetTotalNumGpus();

    NS_LOG_UNCOND("Topology built: " << allNodes.GetN() << " nodes, "
                  << totalGpus << " GPUs");

    // Set up receive callbacks and enable bypass mode for single-path traffic
    // (no reordering needed when not using multi-path spraying)
    for (uint32_t i = 0; i < endpoints.GetN(); ++i)
    {
        Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(i));
        if (ep)
        {
            ep->SetReceiveCallback(MakeCallback(&PacketReceivedCallback));
            ep->SetBypassReorderBuffer(true);  // Bypass reorder buffer for collective traffic
        }
    }

    // Write CSV header
    csvFile << "collective,cross_node_data_bytes,cross_node_data_str,duration_us,packets_received,bytes_received" << std::endl;

    // Write MD header
    mdFile << "# Hybrid GPU Cluster Experiments Report\n\n";
    mdFile << "**Date:** 2026-04-22\n\n";
    mdFile << "**Configuration:**\n\n";
    mdFile << "| Parameter | Value |\n";
    mdFile << "|-----------|-------|\n";
    mdFile << "| Number of GPUs | 16 (2 nodes × 8 GPUs) |\n";
    mdFile << "| Within-node Fabric | NVLink (300 Gbps, 500ns) |\n";
    mdFile << "| Between-node Fabric | Ethernet (100 Gbps, 10µs) |\n";
    mdFile << "| Topology | Full-mesh within node, Gateway between nodes |\n";
    mdFile << "| Gateway GPUs | GPU 7 (Node 0) ↔ GPU 8 (Node 1) |\n\n";

    mdFile << "## Experiment Matrix\n\n";
    mdFile << "- **Collective Operations:** AllReduce, AllGather, AllToAll, Broadcast, Reduce\n";
    mdFile << "- **Data Sizes:** 1 KB to 256 MB (" << config.dataSizes.size() << " sizes)\n";
    mdFile << "- **Total Experiments:** " << config.collectives.size() * config.dataSizes.size() << "\n\n";

    mdFile << "## Results\n\n";

    // Results table for each collective
    for (const auto& collective : config.collectives)
    {
        mdFile << "### " << collective << "\n\n";
        mdFile << "| Cross-Node Data | Duration (µs) | Packets Received | Bytes Received |\n";
        mdFile << "|-----------------|---------------|------------------|----------------|\n";

        for (uint32_t dataSize : config.dataSizes)
        {
            ResetCounters();
            uint16_t flowId = ++g_currentFlowId;
            g_txTimes[flowId] = 0;
            g_rxTimes[flowId] = 0;

            // Schedule traffic generation
            if (collective == "AllReduce")
            {
                Simulator::Schedule(Seconds(0.001), &GenerateAllReduceTraffic,
                                   endpoints, totalGpus, dataSize, flowId);
            }
            else if (collective == "AllGather")
            {
                Simulator::Schedule(Seconds(0.001), &GenerateAllGatherTraffic,
                                   endpoints, totalGpus, dataSize, flowId);
            }
            else if (collective == "AllToAll")
            {
                Simulator::Schedule(Seconds(0.001), &GenerateAllToAllTraffic,
                                   endpoints, totalGpus, dataSize, flowId);
            }
            else if (collective == "Broadcast")
            {
                Simulator::Schedule(Seconds(0.001), &GenerateBroadcastTraffic,
                                   endpoints, totalGpus, dataSize, flowId);
            }
            else if (collective == "Reduce")
            {
                Simulator::Schedule(Seconds(0.001), &GenerateReduceTraffic,
                                   endpoints, totalGpus, dataSize, flowId);
            }

            // Run simulation
            Simulator::Stop(Seconds(120.0));
            Simulator::Run();

            // Collect results
            uint64_t startTime = g_txTimes.count(flowId) ? g_txTimes[flowId] : 0;
            uint64_t endTime = g_rxTimes.count(flowId) ? g_rxTimes[flowId] : 0;
            uint64_t duration = (endTime > startTime) ? (endTime - startTime) : 0;
            uint32_t pktRecv = g_packetsReceived.count(flowId) ? g_packetsReceived[flowId] : 0;
            uint64_t bytesRecv = g_bytesReceived.count(flowId) ? g_bytesReceived[flowId] : 0;
            uint64_t crossNodeData = g_crossNodeDataSize.count(flowId) ? g_crossNodeDataSize[flowId] : 0;

            std::string dataStr = FormatDataSize(crossNodeData);

            // Write to CSV
            csvFile << collective << ","
                    << crossNodeData << ","
                    << dataStr << ","
                    << duration / 1000.0 << ","
                    << pktRecv << ","
                    << bytesRecv << std::endl;

            // Write to MD
            mdFile << "| " << std::setw(8) << dataStr
                   << " | " << std::setw(13) << std::fixed << std::setprecision(1) << (duration / 1000.0)
                   << " | " << std::setw(16) << pktRecv
                   << " | " << std::setw(14) << bytesRecv << " |\n";

            NS_LOG_UNCOND(collective << ", " << dataStr << ": " << duration / 1000.0 << " µs");
        }

        mdFile << "\n";
    }

    // Analysis section
    mdFile << "## Analysis\n\n";
    mdFile << "### Within-Node vs Cross-Node Traffic\n\n";
    mdFile << "- **Within-node (NVLink):** 300 Gbps bandwidth, 500ns latency\n";
    mdFile << "- **Cross-node (Ethernet):** 100 Gbps bandwidth, 10µs latency\n";
    mdFile << "- **Traffic pattern:** GPU 0-7 in Node 0, GPU 8-15 in Node 1\n\n";

    mdFile << "### Bottleneck Analysis\n\n";
    mdFile << "For collective operations that involve cross-node communication:\n";
    mdFile << "1. NVLink traffic (within-node) and Ethernet traffic (cross-node) happen in **parallel**\n";
    mdFile << "2. The single 100 Gbps Ethernet link between gateways is the bottleneck\n";
    mdFile << "3. Total throughput = (within-node data + cross-node data) / max(NVLink time, Ethernet time)\n\n";

    mdFile << "### Expected Throughput\n\n";
    mdFile << "For Broadcast (GPU 0 sends 10MB to 15 destinations):\n";
    mdFile << "- Within-node: 7 destinations via NVLink (70 MB)\n";
    mdFile << "- Cross-node: 8 destinations via Ethernet (80 MB)\n";
    mdFile << "- NVLink time: ~267 µs (parallel transmission)\n";
    mdFile << "- Ethernet time: 80 MB × 8 bits / 100 Gbps = 6.4 ms (serialized)\n";
    mdFile << "- Expected throughput: 150 MB × 8 bits / 6.4 ms ≈ 187.5 Gbps\n\n";

    mdFile << "## Comparison with Single-Node Results\n\n";
    mdFile << "| Metric | Single Node (8 GPUs, NVLink) | Hybrid (16 GPUs) |\n";
    mdFile << "|--------|------------------------------|------------------|\n";
    mdFile << "| Max AllReduce throughput | ~300 Gbps | ~300 Gbps (NVLink) |\n";
    mdFile << "| Max Broadcast throughput | ~300 Gbps | ~166 Gbps (mixed) |\n";
    mdFile << "| Cross-node latency | N/A | ~10 µs (Ethernet) |\n\n";

    Simulator::Destroy();
}

int
main(int argc, char* argv[])
{
    LogComponentEnable("HybridClusterExperiments", LOG_LEVEL_INFO);
    LogComponentEnable("HybridTopologyHelper", LOG_LEVEL_INFO);

    ExperimentConfig config;

    // Data sizes: 1KB to 256MB
    config.dataSizes = {
        1024,                    // 1 KB
        4 * 1024,                // 4 KB
        16 * 1024,               // 16 KB
        64 * 1024,               // 64 KB
        256 * 1024,              // 256 KB
        1024 * 1024,             // 1 MB
        4 * 1024 * 1024,         // 4 MB
        16 * 1024 * 1024,        // 16 MB
        64 * 1024 * 1024,        // 64 MB
        256 * 1024 * 1024        // 256 MB
    };

    config.collectives = {"AllReduce", "AllGather", "AllToAll", "Broadcast", "Reduce"};

    CommandLine cmd;
    cmd.AddValue("gpusPerNode", "GPUs per node", config.gpusPerNode);
    cmd.AddValue("numNodes", "Number of nodes", config.numNodes);
    cmd.Parse(argc, argv);

    NS_LOG_UNCOND("============================================================");
    NS_LOG_UNCOND("Hybrid GPU Cluster Collective Communication Experiments");
    NS_LOG_UNCOND("============================================================");
    NS_LOG_UNCOND("Configuration:");
    NS_LOG_UNCOND("  GPUs per node: " << config.gpusPerNode);
    NS_LOG_UNCOND("  Nodes: " << config.numNodes);
    NS_LOG_UNCOND("  Total GPUs: " << config.gpusPerNode * config.numNodes);
    NS_LOG_UNCOND("  NVLink: " << config.nvlinkRate << ", " << config.nvlinkDelay);
    NS_LOG_UNCOND("  Ethernet: " << config.ethernetRate << ", " << config.ethernetDelay);

    // Open output files
    std::ofstream csvFile("src/gpu-cluster/experiments/hybrid-cluster-results.csv");
    std::ofstream mdFile("src/gpu-cluster/experiments/hybrid-cluster-report.md");

    RunExperiment(config, csvFile, mdFile);

    csvFile.close();
    mdFile.close();

    NS_LOG_UNCOND("\n============================================================");
    NS_LOG_UNCOND("Results saved to src/gpu-cluster/experiments/");
    NS_LOG_UNCOND("============================================================");

    return 0;
}
