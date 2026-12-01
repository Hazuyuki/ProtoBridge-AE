/*
 * SPDX-License-Identifier: GPL-2.0-only
 *
 * Validate the residual-bandwidth contention surrogate against finite,
 * bursty packet transfers through an ns-3 switch output.
 */

#include "packet-benchmarks.h"
#include "ns3/core-module.h"
#include "ns3/gpu-cluster-module.h"
#include "ns3/network-module.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

using namespace ns3;

namespace
{

constexpr uint16_t FOREGROUND_FLOW = 10;
constexpr uint16_t BACKGROUND_FLOW = 11;
constexpr uint32_t WIRE_HEADER_BYTES = 41;

struct ForegroundState
{
    uint64_t expectedBytes{0};
    uint64_t receivedBytes{0};
    Time start{Seconds(0)};
    Time finish{Seconds(0)};
    bool complete{false};
};

ForegroundState* g_state = nullptr;

void
ReceivePacket(uint16_t receiverRank, Ptr<Packet> packet, FabricHeader header)
{
    (void)receiverRank;
    if (!g_state || g_state->complete || header.GetFlowId() != FOREGROUND_FLOW)
    {
        return;
    }

    g_state->receivedBytes += packet->GetSize();
    if (g_state->receivedBytes >= g_state->expectedBytes)
    {
        g_state->finish = Simulator::Now();
        g_state->complete = true;
        Simulator::Stop();
    }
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
RunTransfer(uint64_t rateBps,
            uint64_t delayNs,
            uint32_t payloadBytes,
            uint32_t foregroundPackets,
            double backgroundLoad,
            uint32_t burstPackets,
            double phase)
{
    Config::SetDefault("ns3::DropTailQueue<Packet>::MaxSize",
                       QueueSizeValue(QueueSize("300000p")));

    GpuClusterTopologyHelper topology(4, 1);
    topology.SetLinkDataRate(std::to_string(rateBps) + "bps");
    topology.SetLinkDelay(std::to_string(delayNs) + "ns");
    topology.SetLinksPerGpu(1);
    topology.BuildFullyConnected();

    ApplicationContainer applications = topology.GetEndpoints();
    const uint32_t credits = std::max(foregroundPackets + 128, burstPackets + 128);
    for (uint32_t rank = 0; rank < applications.GetN(); ++rank)
    {
        Ptr<FabricEndpoint> endpoint = DynamicCast<FabricEndpoint>(applications.Get(rank));
        endpoint->SetNumVirtualChannels(1);
        endpoint->SetVcCredits(0, credits);
    }

    Ptr<NvSwitch> fabricSwitch = FindSwitch(topology.GetSwitchNodes());
    NS_ABORT_MSG_IF(!fabricSwitch, "Fully connected topology has no NvSwitch");
    fabricSwitch->SetVoqDepth(300000);
    fabricSwitch->SetArbitrationInterval(1);
    fabricSwitch->SetCutThroughDelay(0);

    Ptr<FabricEndpoint> foregroundSender =
        DynamicCast<FabricEndpoint>(applications.Get(0));
    Ptr<FabricEndpoint> backgroundSender =
        DynamicCast<FabricEndpoint>(applications.Get(1));
    Ptr<FabricEndpoint> receiver =
        DynamicCast<FabricEndpoint>(applications.Get(3));
    receiver->SetReceiveCallback(MakeCallback(&ReceivePacket));

    ForegroundState state;
    state.expectedBytes = static_cast<uint64_t>(payloadBytes) * foregroundPackets;
    g_state = &state;

    auto payload = std::make_shared<std::vector<uint8_t>>(payloadBytes, 0xa5);
    const double packetTimeNs =
        static_cast<double>(payloadBytes + WIRE_HEADER_BYTES) * 8.0e9 /
        static_cast<double>(rateBps);

    uint64_t foregroundStartNs = 1000;
    if (backgroundLoad > 0.0)
    {
        const uint64_t burstIntervalNs = std::max<uint64_t>(
            1,
            static_cast<uint64_t>(
                std::llround(packetTimeNs * burstPackets / backgroundLoad)));
        foregroundStartNs += static_cast<uint64_t>(
            std::llround((4.0 + phase) * burstIntervalNs));

        const double foregroundWireNs =
            static_cast<double>(foregroundPackets) * packetTimeNs;
        const uint64_t backgroundEndNs = foregroundStartNs +
            static_cast<uint64_t>(
                std::ceil(2.0 * foregroundWireNs / (1.0 - backgroundLoad)));

        for (uint64_t timeNs = 1000; timeNs <= backgroundEndNs;
             timeNs += burstIntervalNs)
        {
            Simulator::Schedule(
                NanoSeconds(timeNs),
                [backgroundSender, payload, burstPackets]() {
                    for (uint32_t packet = 0; packet < burstPackets; ++packet)
                    {
                        backgroundSender->SendData(
                            3,
                            payload->data(),
                            payload->size(),
                            BACKGROUND_FLOW,
                            0);
                    }
                });
        }
    }

    Simulator::Schedule(
        NanoSeconds(foregroundStartNs),
        [foregroundSender, payload, foregroundPackets, &state]() {
            state.start = Simulator::Now();
            for (uint32_t packet = 0; packet < foregroundPackets; ++packet)
            {
                foregroundSender->SendData(
                    3,
                    payload->data(),
                    payload->size(),
                    FOREGROUND_FLOW,
                    0);
            }
        });

    Simulator::Stop(Seconds(2));
    Simulator::Run();

    const double elapsed =
        state.complete ? (state.finish - state.start).GetSeconds() : -1.0;
    Simulator::Destroy();
    g_state = nullptr;
    return elapsed;
}

} // namespace

int
RunContentionValidation(int argc, char* argv[])
{
    (void)argc;
    (void)argv;

    constexpr uint64_t rateBps = 100000000000ull;
    constexpr uint64_t delayNs = 100;
    constexpr uint32_t payloadBytes = 4096;
    constexpr double phase = 0.37;
    const std::vector<uint32_t> sizesMiB = {1, 4, 16, 64, 256};
    const std::vector<double> loads = {0.10, 0.25, 0.50, 0.75};
    const std::vector<uint32_t> bursts = {1, 8, 32};

    std::cout << "size_mib,offered_load,burst_packets,phase,baseline_us,"
                 "simulated_us,formula_us,error_pct\n";
    std::cout << std::setprecision(12);
    for (uint32_t sizeMiB : sizesMiB)
    {
        const uint32_t foregroundPackets =
            static_cast<uint32_t>(
                (static_cast<uint64_t>(sizeMiB) * 1024 * 1024) / payloadBytes);
        const double packetTimeUs =
            std::llround(
                static_cast<double>(payloadBytes + WIRE_HEADER_BYTES) * 8.0e9 /
                static_cast<double>(rateBps)) /
            1000.0;
        const double serializedUs = foregroundPackets * packetTimeUs;
        const double baseline = RunTransfer(
            rateBps,
            delayNs,
            payloadBytes,
            foregroundPackets,
            0.0,
            1,
            phase);
        NS_ABORT_MSG_IF(baseline <= 0.0, "Baseline transfer did not complete");

        for (double load : loads)
        {
            for (uint32_t burst : bursts)
            {
                const double simulated = RunTransfer(
                    rateBps,
                    delayNs,
                    payloadBytes,
                    foregroundPackets,
                    load,
                    burst,
                    phase);
                NS_ABORT_MSG_IF(simulated <= 0.0, "Contended transfer did not complete");
                const double baselineUs = baseline * 1e6;
                const double simulatedUs = simulated * 1e6;
                const double formulaUs =
                    baselineUs + serializedUs * (1.0 / (1.0 - load) - 1.0);
                const double errorPct =
                    std::abs(formulaUs - simulatedUs) / simulatedUs * 100.0;
                std::cout << sizeMiB << "," << load << "," << burst << ","
                          << phase << "," << baselineUs << "," << simulatedUs
                          << "," << formulaUs << "," << errorPct << "\n";
            }
        }
    }
    return 0;
}

#ifndef PROTOBRIDGE_EMBED_BENCHMARKS
int
main(int argc, char* argv[])
{
    return RunContentionValidation(argc, argv);
}
#endif
