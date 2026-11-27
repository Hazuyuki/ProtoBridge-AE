#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("DebugMemoryTest");

uint32_t receivedCount = 0;
uint32_t sentCount = 0;

void
OnPacketReceived(uint16_t rank, Ptr<Packet> packet, FabricHeader header)
{
    NS_LOG_UNCOND("RX: Node " << rank << " got packet type " << (int)header.GetPacketType() 
                  << " from " << header.GetSourceRank() << " to " << header.GetDestRank()
                  << " size=" << packet->GetSize());
    receivedCount++;
}

int main(int argc, char *argv[])
{
    LogComponentEnable("DebugMemoryTest", LOG_LEVEL_INFO);
    LogComponentEnable("FabricEndpoint", LOG_LEVEL_DEBUG);
    LogComponentEnable("MemoryAccessTraffic", LOG_LEVEL_DEBUG);

    // Create nodes
    Ptr<Node> gpuNode = CreateObject<Node>();
    Ptr<Node> memNode = CreateObject<Node>();

    // Create endpoints
    Ptr<FabricEndpoint> gpuEp = CreateObject<FabricEndpoint>();
    gpuEp->SetRank(0);
    gpuEp->SetDeviceType(DeviceType::GPU);
    gpuNode->AddApplication(gpuEp);

    Ptr<FabricEndpoint> memEp = CreateObject<FabricEndpoint>();
    memEp->SetRank(1);
    memEp->SetDeviceType(DeviceType::MEMORY);
    memEp->SetMemorySize(4096);
    memEp->SetMemoryLatency(NanoSeconds(50));
    memNode->AddApplication(memEp);

    // Create link
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", StringValue("100Gbps"));
    p2p.SetChannelAttribute("Delay", StringValue("100ns"));

    NetDeviceContainer devices = p2p.Install(gpuNode, memNode);
    gpuEp->AddNetDevice(devices.Get(0));
    memEp->AddNetDevice(devices.Get(1));

    // Setup routing
    Mac48Address gpuMac = Mac48Address::ConvertFrom(devices.Get(0)->GetAddress());
    Mac48Address memMac = Mac48Address::ConvertFrom(devices.Get(1)->GetAddress());

    gpuEp->SetRoutingEntry(1, 0);
    gpuEp->SetNeighborMac(1, memMac);
    memEp->SetRoutingEntry(0, 0);
    memEp->SetNeighborMac(0, gpuMac);

    // Setup credits
    gpuEp->SetNumVirtualChannels(1);
    gpuEp->SetVcCredits(0, 1000);
    memEp->SetNumVirtualChannels(1);
    memEp->SetVcCredits(0, 1000);

    // Set callbacks
    gpuEp->SetReceiveCallback(MakeCallback(&OnPacketReceived));
    memEp->SetReceiveCallback(MakeCallback(&OnPacketReceived));

    // Schedule memory read after apps start
    Simulator::Schedule(MicroSeconds(10), [&]() {
        NS_LOG_UNCOND("Sending memory read from GPU to Memory");
        gpuEp->SendMemoryRead(1, 0, 64);
        sentCount++;
    });

    Simulator::Stop(MicroSeconds(1000));
    Simulator::Run();

    NS_LOG_UNCOND("Results: sent=" << sentCount << " received=" << receivedCount);

    Simulator::Destroy();
    return 0;
}
