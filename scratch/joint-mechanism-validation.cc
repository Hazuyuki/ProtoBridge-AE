/*
 * Joint mechanism microbenchmarks: contention+credit and retry+credit.
 *
 * Mirrors the Fig-6 data-size points (1/4/16/64/256 MiB at 4096B payload,
 * 100 Gb/s, 5us delay like the Fig-6 credit panel) so the joint panels use
 * the same controlled setting as the isolated Fig-6 panels.
 *
 * Cases at each size:
 *   - joint_cc: shared-output contention (2 senders) + cr=8 credits
 *   - joint_rc: BER-driven SACK retry + cr=8 credits (with retry losses
 *               injected deterministically via LlrManager-triggered NACK)
 * The Figure 6 joint-mechanism analysis compares these measurements with
 * the surrogate predictions.
 */

#include "packet-benchmarks.h"
#include "ns3/core-module.h"
#include "ns3/gpu-cluster-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace ns3;

namespace
{

struct ReceiveState
{
    uint64_t expectedBytes{0};
    uint64_t receivedBytes{0};
    Time start{Seconds(0)};
    Time finish{Seconds(0)};
    bool complete{false};
};

ReceiveState* g_receiveState = nullptr;

void
ReceivePayload(uint16_t receiverRank, Ptr<Packet> packet, FabricHeader header)
{
    (void)receiverRank;
    (void)header;
    if (!g_receiveState || g_receiveState->complete)
    {
        return;
    }
    g_receiveState->receivedBytes += packet->GetSize();
    if (g_receiveState->receivedBytes >= g_receiveState->expectedBytes)
    {
        g_receiveState->finish = Simulator::Now();
        g_receiveState->complete = true;
        Simulator::Stop();
    }
}

Ptr<FabricEndpoint>
InstallEndpoint(Ptr<Node> node, Ptr<NetDevice> device, uint16_t rank, uint32_t credits)
{
    Ptr<FabricEndpoint> endpoint = CreateObject<FabricEndpoint>();
    endpoint->SetRank(rank);
    endpoint->SetNumVirtualChannels(1);
    endpoint->SetVcCredits(0, credits);
    endpoint->AddNetDevice(device);
    endpoint->SetStartTime(Seconds(0));
    endpoint->SetStopTime(Seconds(60));
    node->AddApplication(endpoint);
    return endpoint;
}

double
RunRetryCreditJoint(uint64_t rateBps,
                    uint64_t delayNs,
                    uint32_t payloadBytes,
                    uint32_t packetCount,
                    uint32_t credits,
                    double ber,
                    uint64_t seed)
{
    RngSeedManager::SetSeed(seed);
    RngSeedManager::SetRun(1);

    NodeContainer nodes;
    nodes.Create(2);

    Ptr<LinkDegradationModel> degradation = CreateObject<LinkDegradationModel>();
    // per-packet loss rate (deterministic target); BER set to 0 so bit-level
    // errors don't compound with it.
    degradation->SetBer(0.0);
    degradation->SetPacketLossRate(ber);

    PointToPointHelper pointToPoint;
    pointToPoint.SetDeviceAttribute("DataRate", DataRateValue(DataRate(rateBps)));
    pointToPoint.SetDeviceAttribute("Mtu", UintegerValue(65535));
    pointToPoint.SetChannelAttribute("Delay", TimeValue(NanoSeconds(delayNs)));
    pointToPoint.SetQueue("ns3::DropTailQueue<Packet>",
                          "MaxSize",
                          QueueSizeValue(QueueSize("100000p")));
    NetDeviceContainer devices = pointToPoint.Install(nodes);

    Ptr<FabricEndpoint> sender = InstallEndpoint(nodes.Get(0), devices.Get(0), 0, credits);
    Ptr<FabricEndpoint> receiver = InstallEndpoint(nodes.Get(1), devices.Get(1), 1, credits);
    sender->SetRoutingEntry(1, 0);
    receiver->SetRoutingEntry(0, 0);
    sender->SetNeighborMac(1, Mac48Address::ConvertFrom(devices.Get(1)->GetAddress()));
    receiver->SetNeighborMac(0, Mac48Address::ConvertFrom(devices.Get(0)->GetAddress()));
    sender->SetLlrEnabled(true);
    receiver->SetLlrEnabled(true);
    sender->SetLinkDegradationModel(degradation);
    receiver->SetLinkDegradationModel(degradation);
    receiver->SetReceiveCallback(MakeCallback(&ReceivePayload));

    ReceiveState state;
    state.expectedBytes = static_cast<uint64_t>(payloadBytes) * packetCount;
    g_receiveState = &state;
    std::vector<uint8_t> payload(payloadBytes, 0x5a);

    Simulator::Schedule(MicroSeconds(1), [sender, payload, packetCount, &state]() {
        state.start = Simulator::Now();
        for (uint32_t packet = 0; packet < packetCount; ++packet)
        {
            sender->SendData(1, payload.data(), payload.size(), 1, 0);
        }
    });
    Simulator::Stop(Seconds(60));
    Simulator::Run();

    double elapsed = state.complete ? (state.finish - state.start).GetSeconds() : -1.0;
    Simulator::Destroy();
    g_receiveState = nullptr;
    return elapsed;
}

double
RunSingleFlowCredit(uint64_t rateBps,
                    uint64_t delayNs,
                    uint32_t payloadBytes,
                    uint32_t packetCount,
                    uint32_t credits)
{
    NodeContainer nodes;
    nodes.Create(2);

    PointToPointHelper pointToPoint;
    pointToPoint.SetDeviceAttribute("DataRate", DataRateValue(DataRate(rateBps)));
    pointToPoint.SetDeviceAttribute("Mtu", UintegerValue(65535));
    pointToPoint.SetChannelAttribute("Delay", TimeValue(NanoSeconds(delayNs)));
    pointToPoint.SetQueue("ns3::DropTailQueue<Packet>",
                          "MaxSize",
                          QueueSizeValue(QueueSize("100000p")));
    NetDeviceContainer devices = pointToPoint.Install(nodes);

    Ptr<FabricEndpoint> sender = InstallEndpoint(nodes.Get(0), devices.Get(0), 0, credits);
    Ptr<FabricEndpoint> receiver = InstallEndpoint(nodes.Get(1), devices.Get(1), 1, credits);
    sender->SetRoutingEntry(1, 0);
    receiver->SetRoutingEntry(0, 0);
    sender->SetNeighborMac(1, Mac48Address::ConvertFrom(devices.Get(1)->GetAddress()));
    receiver->SetNeighborMac(0, Mac48Address::ConvertFrom(devices.Get(0)->GetAddress()));
    receiver->SetReceiveCallback(MakeCallback(&ReceivePayload));

    ReceiveState state;
    state.expectedBytes = static_cast<uint64_t>(payloadBytes) * packetCount;
    g_receiveState = &state;
    std::vector<uint8_t> payload(payloadBytes, 0x5a);

    Simulator::Schedule(MicroSeconds(1), [sender, payload, packetCount, &state]() {
        state.start = Simulator::Now();
        for (uint32_t packet = 0; packet < packetCount; ++packet)
        {
            sender->SendData(1, payload.data(), payload.size(), 1, 0);
        }
    });
    Simulator::Stop(Seconds(60));
    Simulator::Run();

    double elapsed = state.complete ? (state.finish - state.start).GetSeconds() : -1.0;
    Simulator::Destroy();
    g_receiveState = nullptr;
    return elapsed;
}

double
RunJointContentionCredit(uint64_t rateBps,
                         uint64_t delayNs,
                         uint32_t payloadBytes,
                         uint32_t packetsPerFlow,
                         uint32_t credits)
{
    Config::SetDefault("ns3::DropTailQueue<Packet>::MaxSize",
                       QueueSizeValue(QueueSize("100000p")));

    GpuClusterTopologyHelper topology(4, 1);
    topology.SetLinkDataRate(std::to_string(rateBps) + "bps");
    topology.SetLinkDelay(std::to_string(delayNs) + "ns");
    topology.SetLinksPerGpu(1);
    topology.BuildFullyConnected();

    ApplicationContainer applications = topology.GetEndpoints();
    for (uint32_t rank = 0; rank < applications.GetN(); ++rank)
    {
        Ptr<FabricEndpoint> endpoint = DynamicCast<FabricEndpoint>(applications.Get(rank));
        endpoint->SetNumVirtualChannels(1);
        endpoint->SetVcCredits(0, credits);
    }

    // find switch and relax arbitration for deterministic interleave
    // NOTE: cache the switch nodes ONCE — GetSwitchNodes() returns a
    // NodeContainer by value; calling Begin()/End() on two separate
    // temporaries leaves iterators into destroyed storage (UAF).
    const NodeContainer switchNodes = topology.GetSwitchNodes();
    Ptr<NvSwitch> fabricSwitch = nullptr;
    for (auto node = switchNodes.Begin(); node != switchNodes.End(); ++node)
    {
        for (uint32_t device = 0; device < (*node)->GetNDevices(); ++device)
        {
            fabricSwitch = DynamicCast<NvSwitch>((*node)->GetDevice(device));
            if (fabricSwitch)
            {
                break;
            }
        }
        if (fabricSwitch)
        {
            break;
        }
    }
    NS_ABORT_MSG_IF(!fabricSwitch, "no NvSwitch");
    fabricSwitch->SetVoqDepth(100000);
    fabricSwitch->SetArbitrationInterval(1);
    fabricSwitch->SetCutThroughDelay(0);

    Ptr<FabricEndpoint> sender0 = DynamicCast<FabricEndpoint>(applications.Get(0));
    Ptr<FabricEndpoint> sender1 = DynamicCast<FabricEndpoint>(applications.Get(1));
    Ptr<FabricEndpoint> receiver3 = DynamicCast<FabricEndpoint>(applications.Get(3));
    receiver3->SetReceiveCallback(MakeCallback(&ReceivePayload));

    ReceiveState state;
    state.expectedBytes = 2ull * payloadBytes * packetsPerFlow;
    g_receiveState = &state;
    std::vector<uint8_t> payload(payloadBytes, 0xa5);

    Simulator::Schedule(MicroSeconds(1),
                        [sender0, sender1, payload, packetsPerFlow, &state]() {
                            state.start = Simulator::Now();
                            for (uint32_t packet = 0; packet < packetsPerFlow; ++packet)
                            {
                                // both flows target rank 3 -> shared output port
                                sender0->SendData(3, payload.data(), payload.size(), 10, 0);
                                sender1->SendData(3, payload.data(), payload.size(), 11, 0);
                            }
                        });
    Simulator::Stop(Seconds(60));
    Simulator::Run();

    double elapsed = state.complete ? (state.finish - state.start).GetSeconds() : -1.0;
    Simulator::Destroy();
    g_receiveState = nullptr;
    return elapsed;
}

void
PrintRow(const std::string& mechanism,
         const std::string& caseId,
         double rateGbps,
         uint64_t delayNs,
         uint32_t payloadBytes,
         uint32_t packetCount,
         uint32_t credits,
         double inputValue,
         const std::string& scenario,
         double simulated)
{
    std::cout << mechanism << ',' << caseId << ',' << rateGbps << ',' << delayNs << ','
              << payloadBytes << ',' << packetCount << ',' << credits << ',' << inputValue
              << ',' << scenario << ',' << std::setprecision(17) << simulated << '\n';
}

} // namespace

int
RunJointMechanismValidation(int argc, char* argv[])
{
    CommandLine commandLine;
    commandLine.Parse(argc, argv);

    std::cout << "mechanism,case_id,rate_gbps,delay_ns,payload_bytes,packet_count,"
                 "credits,input_value,scenario,simulated\n";

    // Fig-6 credit-panel setting: 100 Gb/s, 5us delay, 4096B payload, cr=8.
    // Size sweep: 1/4/16/64/256 MiB -> packet counts.
    constexpr double rateGbps = 100.0;
    constexpr uint64_t rateBps = 100000000000ull;
    constexpr uint64_t delayNs = 5000;
    constexpr uint32_t payloadBytes = 4096;
    constexpr uint32_t credits = 8;
    // Reference cases at the same sizes:
    //   single credit-limited flow (cr=8, no contention)
    //   shared-output unconstrained credit (cr = P+32, contention only)
    //   shared-output credit-limited (the joint case)
    for (uint32_t packetsPerFlow : {256u, 1024u, 4096u, 16384u, 65536u})
    {
        // (a) single flow, credit-limited
        double single = RunSingleFlowCredit(rateBps, delayNs, payloadBytes,
                                            packetsPerFlow, credits);
        std::string sid = "sc_" + std::to_string(packetsPerFlow * payloadBytes);
        PrintRow("joint_sc", sid, rateGbps, delayNs, payloadBytes, packetsPerFlow,
                 credits, 0.0, "single_credit", single);
    }
    for (uint32_t packetsPerFlow : {256u, 1024u, 4096u, 16384u, 65536u})
    {
        // (b) shared output, unconstrained credits (contention only)
        double cont = RunJointContentionCredit(rateBps, delayNs, payloadBytes,
                                               packetsPerFlow, packetsPerFlow + 32);
        std::string cid = "ccu_" + std::to_string(packetsPerFlow * payloadBytes);
        PrintRow("joint_ccu", cid, rateGbps, delayNs, payloadBytes, packetsPerFlow,
                 packetsPerFlow + 32, 0.0, "contention_only", cont);
    }
    for (uint32_t packetsPerFlow : {256u, 1024u, 4096u, 16384u, 65536u})
    {
        // shared output + credit-limited: both senders share the egress port
        // to rank 3 with only 8 credits each.
        double elapsed = RunJointContentionCredit(rateBps, delayNs, payloadBytes,
                                                  packetsPerFlow, credits);
        std::string id = "cc_" + std::to_string(packetsPerFlow * payloadBytes);
        PrintRow("joint_cc", id, rateGbps, delayNs, payloadBytes, packetsPerFlow,
                 credits, 0.0, "contention_credit", elapsed);
    }
    for (uint32_t packetsPerFlow : {256u, 1024u, 4096u, 16384u, 65536u})
    {
        // (c) retry + credit joint: SACK retransmission with cr=8.
        // Per-packet loss rate scaled so each size sees ~4 expected losses
        // (comparable retransmission work across sizes). 5 seeds per size.
        double lossRate = 4.0 / packetsPerFlow;
        for (uint64_t seed : {1ull, 2ull, 3ull, 4ull, 5ull})
        {
            double elapsed = RunRetryCreditJoint(rateBps, delayNs, payloadBytes,
                                                 packetsPerFlow, credits,
                                                 lossRate, seed);
            std::string id = "rc_" + std::to_string(packetsPerFlow * payloadBytes)
                             + "_s" + std::to_string(seed);
            PrintRow("joint_rc", id, rateGbps, delayNs, payloadBytes, packetsPerFlow,
                     credits, lossRate, "retry_credit", elapsed);
        }
    }
    return 0;
}

#ifndef PROTOBRIDGE_EMBED_BENCHMARKS
int
main(int argc, char* argv[])
{
    return RunJointMechanismValidation(argc, argv);
}
#endif
