/*
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Deterministic microbenchmarks for the scale-up packet mechanisms used by
 * ProtoBridge. The program emits machine-readable measurements; independent
 * analytical oracles live in the paper experiment script.
 */

#include "packet-benchmarks.h"
#include "ns3/core-module.h"
#include "ns3/gpu-cluster-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"

#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_set>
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
InstallEndpoint(Ptr<Node> node,
                Ptr<NetDevice> device,
                uint16_t rank,
                uint32_t credits)
{
    Ptr<FabricEndpoint> endpoint = CreateObject<FabricEndpoint>();
    endpoint->SetRank(rank);
    endpoint->SetNumVirtualChannels(1);
    endpoint->SetVcCredits(0, credits);
    endpoint->AddNetDevice(device);
    endpoint->SetStartTime(Seconds(0));
    endpoint->SetStopTime(Seconds(10));
    node->AddApplication(endpoint);
    return endpoint;
}

double
RunDirectTransfer(uint64_t rateBps,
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
    Simulator::Stop(Seconds(5));
    Simulator::Run();

    double elapsed = state.complete ? (state.finish - state.start).GetSeconds() : -1.0;
    Simulator::Destroy();
    g_receiveState = nullptr;
    return elapsed;
}

Ptr<NvSwitch>
FindSwitch(const NodeContainer& switchNodes)
{
    for (auto node = switchNodes.Begin(); node != switchNodes.End(); ++node)
    {
        for (uint32_t device = 0; device < (*node)->GetNDevices(); ++device)
        {
            Ptr<NvSwitch> fabricSwitch = DynamicCast<NvSwitch>((*node)->GetDevice(device));
            if (fabricSwitch)
            {
                return fabricSwitch;
            }
        }
    }
    return nullptr;
}

double
RunContention(bool sharedOutput,
              uint64_t rateBps,
              uint64_t delayNs,
              uint32_t payloadBytes,
              uint32_t packetsPerFlow)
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
        endpoint->SetVcCredits(0, packetsPerFlow + 32);
    }

    Ptr<NvSwitch> fabricSwitch = FindSwitch(topology.GetSwitchNodes());
    NS_ABORT_MSG_IF(!fabricSwitch, "Fully connected topology has no NvSwitch");
    fabricSwitch->SetVoqDepth(100000);
    fabricSwitch->SetArbitrationInterval(1);
    fabricSwitch->SetCutThroughDelay(0);

    Ptr<FabricEndpoint> sender0 = DynamicCast<FabricEndpoint>(applications.Get(0));
    Ptr<FabricEndpoint> sender1 = DynamicCast<FabricEndpoint>(applications.Get(1));
    Ptr<FabricEndpoint> receiver2 = DynamicCast<FabricEndpoint>(applications.Get(2));
    Ptr<FabricEndpoint> receiver3 = DynamicCast<FabricEndpoint>(applications.Get(3));
    receiver2->SetReceiveCallback(MakeCallback(&ReceivePayload));
    receiver3->SetReceiveCallback(MakeCallback(&ReceivePayload));

    ReceiveState state;
    state.expectedBytes = 2ull * payloadBytes * packetsPerFlow;
    g_receiveState = &state;
    std::vector<uint8_t> payload(payloadBytes, 0xa5);
    uint16_t destination0 = sharedOutput ? 3 : 2;
    uint16_t destination1 = 3;

    Simulator::Schedule(MicroSeconds(1),
                        [sender0,
                         sender1,
                         destination0,
                         destination1,
                         payload,
                         packetsPerFlow,
                         &state]() {
                            state.start = Simulator::Now();
                            for (uint32_t packet = 0; packet < packetsPerFlow; ++packet)
                            {
                                sender0->SendData(destination0,
                                                  payload.data(),
                                                  payload.size(),
                                                  10,
                                                  0);
                                sender1->SendData(destination1,
                                                  payload.data(),
                                                  payload.size(),
                                                  11,
                                                  0);
                            }
                        });
    Simulator::Stop(Seconds(5));
    Simulator::Run();

    double elapsed = state.complete ? (state.finish - state.start).GetSeconds() : -1.0;
    Simulator::Destroy();
    g_receiveState = nullptr;
    if (elapsed <= 0.0)
    {
        return -1.0;
    }
    return static_cast<double>(state.expectedBytes) / elapsed;
}

Ptr<Packet>
MakeRetryPacket(uint32_t sequence, uint16_t flow)
{
    Ptr<Packet> packet = Create<Packet>(4096);
    FabricHeader header;
    header.SetPacketType(FabricPacketType::DATA);
    header.SetSourceRank(0);
    header.SetDestRank(1);
    header.SetSequenceNumber(sequence);
    header.SetFlowId(flow);
    header.SetVirtualChannel(0);
    header.SetPayloadSize(4096);
    packet->AddHeader(header);
    return packet;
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

void
RunLinkTimingCases()
{
    for (double rateGbps : {25.0, 100.0, 400.0})
    {
        for (uint64_t delayNs : {100ull, 500ull, 2000ull})
        {
            for (uint32_t payloadBytes : {64u, 4096u})
            {
                uint64_t rateBps = static_cast<uint64_t>(rateGbps * 1e9);
                double elapsed = RunDirectTransfer(rateBps, delayNs, payloadBytes, 1, 64);
                std::string id = "r" + std::to_string(static_cast<uint32_t>(rateGbps))
                                 + "_d" + std::to_string(delayNs)
                                 + "_b" + std::to_string(payloadBytes);
                PrintRow("link", id, rateGbps, delayNs, payloadBytes, 1, 64, 0.0,
                         "single_packet", elapsed);
            }
        }
    }
}

void
RunCreditCases()
{
    constexpr double rateGbps = 100.0;
    constexpr uint64_t rateBps = 100000000000ull;
    constexpr uint32_t payloadBytes = 4096;
    constexpr uint32_t packetCount = 2048;
    for (uint64_t delayNs : {100ull, 1000ull, 5000ull})
    {
        for (uint32_t credits : {1u, 2u, 4u, 8u, 16u, 32u})
        {
            double elapsed = RunDirectTransfer(rateBps,
                                               delayNs,
                                               payloadBytes,
                                               packetCount,
                                               credits);
            double goodput = elapsed > 0.0
                                 ? static_cast<double>(payloadBytes) * packetCount / elapsed
                                 : -1.0;
            std::string id = "d" + std::to_string(delayNs)
                             + "_c" + std::to_string(credits);
            PrintRow("credit", id, rateGbps, delayNs, payloadBytes, packetCount,
                     credits, 0.0, "window", goodput);
        }
    }

    constexpr uint64_t sizeSweepDelayNs = 5000;
    constexpr uint32_t sizeSweepCredits = 8;
    for (uint32_t packetCount : {256u, 1024u, 4096u, 16384u, 65536u})
    {
        double elapsed = RunDirectTransfer(rateBps,
                                           sizeSweepDelayNs,
                                           payloadBytes,
                                           packetCount,
                                           sizeSweepCredits);
        double goodput = elapsed > 0.0
                             ? static_cast<double>(payloadBytes) * packetCount / elapsed
                             : -1.0;
        std::string id = "size_" + std::to_string(packetCount * payloadBytes);
        PrintRow("credit",
                 id,
                 rateGbps,
                 sizeSweepDelayNs,
                 payloadBytes,
                 packetCount,
                 sizeSweepCredits,
                 0.0,
                 "size_sweep",
                 goodput);
    }
}

void
RunContentionCases()
{
    constexpr double rateGbps = 100.0;
    constexpr uint64_t rateBps = 100000000000ull;
    constexpr uint64_t delayNs = 100;
    constexpr uint32_t payloadBytes = 4096;
    for (uint32_t packetsPerFlow : {256u, 1024u, 4096u, 16384u, 65536u})
    {
        for (bool shared : {false, true})
        {
            double goodput = RunContention(shared,
                                           rateBps,
                                           delayNs,
                                           payloadBytes,
                                           packetsPerFlow);
            std::string id = (shared ? "shared_" : "disjoint_")
                             + std::to_string(packetsPerFlow * payloadBytes);
            PrintRow("contention",
                     id,
                     rateGbps,
                     delayNs,
                     payloadBytes,
                     packetsPerFlow,
                     packetsPerFlow + 32,
                     0.0,
                     shared ? "shared_output" : "disjoint_outputs",
                     goodput);
        }
    }
}

void
RunFecCases()
{
    Ptr<FecModel> fec = CreateObject<FecModel>();
    fec->SetFecParams(544, 514, 15);
    for (double ber : {1e-4, 2e-4, 3e-4, 5e-4, 8e-4, 1e-3})
    {
        PrintRow("fec", "ber", 0.0, 0, 514, 1, 0, ber,
                 "rs544_514_15", fec->ComputePostFecBer(ber));
    }
    PrintRow("fec_wire", "one_codeword", 0.0, 0, 514, 1, 0, 0.0,
             "rs544_514_15", fec->GetEncodedSize(514));
    PrintRow("fec_wire", "two_codewords", 0.0, 0, 1028, 1, 0, 0.0,
             "rs544_514_15", fec->GetEncodedSize(1028));
    for (uint32_t payloadBytes :
         {1u << 20, 4u << 20, 16u << 20, 64u << 20, 256u << 20})
    {
        PrintRow("fec_wire",
                 "size_" + std::to_string(payloadBytes),
                 0.0,
                 0,
                 payloadBytes,
                 1,
                 0,
                 0.0,
                 "size_sweep",
                 fec->GetEncodedSize(payloadBytes));
    }
}

void
StoreRetryWindow(Ptr<LlrManager> manager, uint32_t packetCount, uint16_t flow)
{
    for (uint32_t sequence = 0; sequence < packetCount; ++sequence)
    {
        manager->StorePacket(sequence, MakeRetryPacket(sequence, flow), 1);
    }
}

void
RunRetryCases()
{
    constexpr uint16_t flow = 7;
    Ptr<LlrManager> gbn = CreateObject<LlrManager>();
    gbn->SetLlrMode(LlrMode::GO_BACK_N);
    StoreRetryWindow(gbn, 8, flow);
    auto gbnPackets = gbn->HandleRetryRequest(3, 1, flow);
    PrintRow("retry", "gbn_loss3", 0.0, 0, 4096, 8, 0, 3.0,
             "gbn", gbnPackets.size());

    Ptr<LlrManager> sack = CreateObject<LlrManager>();
    sack->SetLlrMode(LlrMode::SACK);
    StoreRetryWindow(sack, 8, flow);
    std::unordered_set<uint32_t> missing{3};
    auto sackPackets = sack->HandleSackRequest(missing, 1, flow);
    PrintRow("retry", "sack_loss3", 0.0, 0, 4096, 8, 0, 3.0,
             "sack", sackPackets.size());

    Ptr<LlrManager> limited = CreateObject<LlrManager>();
    limited->SetLlrMode(LlrMode::SACK);
    limited->SetMaxBufferSize(4);
    limited->SetOverflowPolicy(LlrOverflowPolicy::DROP_OLDEST);
    StoreRetryWindow(limited, 8, flow);
    std::unordered_set<uint32_t> requested{0, 1, 6};
    auto buffered = limited->HandleSackRequest(requested, 1, flow);
    (void)buffered;
    PrintRow("retry_buffer", "four_of_eight", 0.0, 0, 4096, 8, 4, 3.0,
             "source_reloads", limited->GetSourceReloadCount());
}

} // namespace

int
RunMechanismValidation(int argc, char* argv[])
{
    CommandLine commandLine;
    commandLine.Parse(argc, argv);

    std::cout << "mechanism,case_id,rate_gbps,delay_ns,payload_bytes,packet_count,"
                 "credits,input_value,scenario,simulated\n";
    RunLinkTimingCases();
    RunCreditCases();
    RunContentionCases();
    RunFecCases();
    RunRetryCases();
    return 0;
}

#ifndef PROTOBRIDGE_EMBED_BENCHMARKS
int
main(int argc, char* argv[])
{
    return RunMechanismValidation(argc, argv);
}
#endif
