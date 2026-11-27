// SPDX-License-Identifier: GPL-2.0-only
#include "gpu-cluster-helper.h"
#include "ns3/mac48-address.h"
#include "ns3/point-to-point-helper.h"
#include "ns3/channel.h"
#include "ns3/string.h"

#include <algorithm>
#include <limits>
#include <queue>

namespace ns3
{

NodeContainer
GpuClusterTopologyHelper::BuildRailOptimizedFatTree(uint32_t rails,
                                                  uint32_t nodesPerLeaf,
                                                  uint32_t spines,
                                                  uint32_t parallelLinks,
                                                  uint32_t cores)
{
    NS_ABORT_MSG_IF(!rails || !nodesPerLeaf || !spines || !parallelLinks,
                    "Rail dimensions must be positive");
    NS_ABORT_MSG_IF(m_numGpus % rails, "A rail fabric requires complete enclosures");
    uint32_t enclosures = m_numGpus / rails;
    uint32_t leavesPerRail = (enclosures + nodesPerLeaf - 1) / nodesPerLeaf;
    uint32_t leaves = rails * leavesPerRail;
    NS_ABORT_MSG_IF(cores && (leaves % 64 || spines != leaves || cores * 2 != leaves || parallelLinks != 1),
                    "Three-tier rails require 32-leaf groups, one spine per leaf and half as many cores");
    uint32_t switches = leaves + spines + cores;
    m_gpuNodes.Create(m_numGpus);
    m_switchNodes.Create(switches);
    FabricEndpointHelper endpointHelper;
    m_endpoints = endpointHelper.Install(m_gpuNodes);
    NvSwitchHelper switchHelper;
    std::vector<Ptr<NvSwitch>> devices;
    for (uint32_t i = 0; i < switches; ++i)
    {
        auto sw = DynamicCast<NvSwitch>(switchHelper.Install(m_switchNodes.Get(i)));
        sw->SetSprayRouting(true);
        sw->SetLlrEnabled(m_switchLlrEnabled);
        if (m_fecModel) sw->SetFecModel(m_fecModel);
        devices.push_back(sw);
    }
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue(m_dataRate));
    p2p.SetChannelAttribute("Delay", StringValue(m_delay));
    p2p.SetQueue("ns3::DropTailQueue<Packet>");
    std::vector<Mac48Address> macs(m_numGpus);
    std::vector<uint32_t> home(m_numGpus);
    std::vector<std::vector<uint32_t>> gpuPorts(m_numGpus);
    for (uint32_t gpu = 0; gpu < m_numGpus; ++gpu)
    {
        uint32_t leaf = (gpu % rails) * leavesPerRail + (gpu / rails) / nodesPerLeaf;
        home[gpu] = leaf;
        auto ep = DynamicCast<FabricEndpoint>(m_endpoints.Get(gpu));
        ep->SetRank(gpu);
        ep->SetNodeId(leaf);
        ep->SetFabricType(static_cast<FabricType>(m_fabricType));
        auto type = m_deviceTypes.find(gpu);
        if (type != m_deviceTypes.end()) ep->SetDeviceType(type->second);
        ep->SetSprayingEnabled(m_linksPerGpu > 1);
        ep->SetSprayChunkSize(m_sprayChunkSize);
        for (uint32_t link = 0; link < m_linksPerGpu; ++link)
        {
            auto pair = p2p.Install(m_gpuNodes.Get(gpu), m_switchNodes.Get(leaf));
            ep->AddNetDevice(pair.Get(0));
            gpuPorts[gpu].push_back(switchHelper.AddPort(devices[leaf], pair.Get(1)));
            if (link == 0) macs[gpu] = Mac48Address::ConvertFrom(pair.Get(0)->GetAddress());
            if (m_linkDegradationModel)
                devices[leaf]->SetPortDegradationModel(gpuPorts[gpu].back(),
                    MakePortModel("intra_rack", "electrical", "NVLink", 0, 2.5));
        }
    }
    // Keep parallel links distinct so spray routing can use their full capacity.
    using Edge = std::pair<uint32_t, uint32_t>; // neighbor, local switch port
    std::vector<std::vector<Edge>> adjacency(switches);
    auto connect = [&](uint32_t a, uint32_t b) {
        auto pair = p2p.Install(m_switchNodes.Get(a), m_switchNodes.Get(b));
        uint32_t pa = switchHelper.AddPort(devices[a], pair.Get(0));
        uint32_t pb = switchHelper.AddPort(devices[b], pair.Get(1));
        adjacency[a].push_back({b, pa});
        adjacency[b].push_back({a, pb});
        if (m_linkDegradationModel)
        {
            bool optical = m_numGpus > 256;
            auto tier = optical ? "inter_row" : "inter_rack";
            auto medium = optical ? "optical" : "electrical";
            devices[a]->SetPortDegradationModel(pa, MakePortModel(tier, medium, "NVLink", 0, optical ? 20 : 5));
            devices[b]->SetPortDegradationModel(pb, MakePortModel(tier, medium, "NVLink", 0, optical ? 20 : 5));
        }
    };
    for (uint32_t leaf = 0; leaf < leaves; ++leaf)
        for (uint32_t spine = 0; spine < spines; ++spine)
            if (!cores || leaf / 32 == spine / 32)
                for (uint32_t link = 0; link < parallelLinks; ++link)
                    connect(leaf, leaves + spine);
    if (cores)
        for (uint32_t spine = 0; spine < spines; ++spine)
            for (uint32_t core = 0; core < cores; ++core)
                if (core / 32 == (spine % 32) % (cores / 32))
                    connect(leaves + spine, leaves + spines + core);

    for (uint32_t target = 0; target < leaves; ++target)
    {
        std::vector<uint32_t> distance(switches, std::numeric_limits<uint32_t>::max());
        std::queue<uint32_t> queue;
        distance[target] = 0;
        queue.push(target);
        while (!queue.empty())
        {
            auto current = queue.front(); queue.pop();
            for (auto edge : adjacency[current])
                if (distance[edge.first] == std::numeric_limits<uint32_t>::max())
                {
                    distance[edge.first] = distance[current] + 1;
                    queue.push(edge.first);
                }
        }
        for (uint32_t sw = 0; sw < switches; ++sw)
            for (uint32_t gpu = 0; gpu < m_numGpus; ++gpu)
                if (home[gpu] == target)
                {
                    std::vector<uint32_t> ports;
                    if (sw == target) ports = gpuPorts[gpu];
                    else
                        for (auto edge : adjacency[sw])
                            if (distance[edge.first] + 1 == distance[sw]) ports.push_back(edge.second);
                    NS_ABORT_MSG_IF(ports.empty(), "Disconnected rail switch");
                    devices[sw]->AddStaticRoute(macs[gpu], ports.front());
                    devices[sw]->AddSprayPorts(macs[gpu], ports);
                }
    }
    for (uint32_t gpu = 0; gpu < m_numGpus; ++gpu)
    {
        auto ep = DynamicCast<FabricEndpoint>(m_endpoints.Get(gpu));
        for (uint32_t dest = 0; dest < m_numGpus; ++dest)
            if (dest != gpu)
            {
                std::vector<uint32_t> routes;
                for (uint32_t link = 0; link < m_linksPerGpu; ++link) routes.push_back(link);
                ep->SetNeighborMac(dest, macs[dest]);
                ep->SetRoutingEntry(dest, 0);
                ep->SetRoutingDevices(dest, routes);
            }
    }
    AttachContentionModelToEndpoints();
    return NodeContainer(m_gpuNodes, m_switchNodes);
}

void
GpuClusterTopologyHelper::InstallSwitchRoute(Mac48Address destination,
                                            uint32_t targetSwitch,
                                            uint32_t targetPort)
{
    uint32_t count = m_switchNodes.GetN();
    NS_ABORT_MSG_IF(targetSwitch >= count, "Unknown attachment switch");
    std::vector<Ptr<NvSwitch>> switches(count);
    std::map<uint32_t, uint32_t> indices;
    for (uint32_t i = 0; i < count; ++i)
    {
        auto node = m_switchNodes.Get(i);
        indices[node->GetId()] = i;
        for (uint32_t d = 0; d < node->GetNDevices(); ++d)
            if (auto sw = DynamicCast<NvSwitch>(node->GetDevice(d))) switches[i] = sw;
        NS_ABORT_MSG_IF(!switches[i], "Switch node has no NvSwitch");
    }
    std::vector<std::vector<std::pair<uint32_t, uint32_t>>> edges(count);
    for (uint32_t i = 0; i < count; ++i)
        for (uint32_t port = 0; port < switches[i]->GetNPorts(); ++port)
        {
            auto channel = switches[i]->GetPort(port)->GetChannel();
            if (!channel) continue;
            for (uint32_t d = 0; d < channel->GetNDevices(); ++d)
            {
                auto it = indices.find(channel->GetDevice(d)->GetNode()->GetId());
                if (it != indices.end() && it->second != i) edges[i].push_back({it->second, port});
            }
        }
    std::vector<uint32_t> distance(count, count + 1);
    std::queue<uint32_t> queue;
    distance[targetSwitch] = 0;
    queue.push(targetSwitch);
    while (!queue.empty())
    {
        auto i = queue.front(); queue.pop();
        for (auto edge : edges[i])
            if (distance[edge.first] == count + 1)
            {
                distance[edge.first] = distance[i] + 1;
                queue.push(edge.first);
            }
    }
    for (uint32_t i = 0; i < count; ++i)
    {
        std::vector<uint32_t> ports;
        if (i == targetSwitch) ports.push_back(targetPort);
        else
            for (auto edge : edges[i])
                if (distance[edge.first] + 1 == distance[i]) ports.push_back(edge.second);
        NS_ABORT_MSG_IF(ports.empty(), "Memory attachment is unreachable");
        switches[i]->AddStaticRoute(destination, ports.front());
        switches[i]->AddSprayPorts(destination, ports);
    }
}
} // namespace ns3
