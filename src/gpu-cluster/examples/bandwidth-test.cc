/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 *
 * Bandwidth Test: Direct point-to-point NVLink performance measurement
 *
 * This example measures raw NVLink-like link bandwidth and latency
 * by sending packets directly between two GPU endpoints.
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-module.h"

#include <iomanip>

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("BandwidthTest");

// NVLink 3.0 parameters for A800
static const double NVLINK_BANDWIDTH = 300e9;  // 300 GB/s unidirectional
static const Time NVLINK_DELAY = NanoSeconds(500);  // 500 ns hardware latency
static const uint32_t NVLINK_MTU = 4096;  // 4 KB MTU

// Test configuration
static uint64_t g_totalBytes = 0;
static uint64_t g_expectedBytes = 0;
static Time g_startTime;
static Time g_endTime;
static uint32_t g_packetsReceived = 0;
static uint32_t g_packetsSent = 0;

void
PacketSent(uint32_t size, uint32_t seqNum)
{
    g_packetsSent++;
}

void
PacketReceived(uint16_t srcRank, Ptr<Packet> packet, FabricHeader header)
{
    g_packetsReceived++;
    g_totalBytes += packet->GetSize();

    if (g_packetsReceived == 1)
    {
        g_startTime = Simulator::Now();
    }

    if (g_totalBytes >= g_expectedBytes)
    {
        g_endTime = Simulator::Now();
        Simulator::Stop();
    }
}

void
RunBandwidthTest(uint64_t dataSize)
{
    NS_LOG_UNCOND("\n=== Bandwidth Test: " << dataSize << " bytes ===");

    // Reset counters
    g_totalBytes = 0;
    g_expectedBytes = dataSize;
    g_packetsReceived = 0;
    g_packetsSent = 0;

    // Create two nodes (sender and receiver)
    NodeContainer nodes;
    nodes.Create(2);

    // Create NVLink-like point-to-point channel
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(NVLINK_BANDWIDTH)));
    p2p.SetChannelAttribute("Delay", TimeValue(NVLINK_DELAY));
    p2p.SetDeviceAttribute("Mtu", UintegerValue(NVLINK_MTU));

    NetDeviceContainer devices = p2p.Install(nodes);

    // Create GPU endpoints
    Ptr<FabricEndpoint> sender = CreateObject<FabricEndpoint>();
    sender->SetRank(0);
    sender->SetNumVirtualChannels(1);
    sender->SetVcCredits(0, 1024);  // Large credit pool
    nodes.Get(0)->AddApplication(sender);

    // Add NetDevice to sender
    sender->AddNetDevice(devices.Get(0));

    Ptr<FabricEndpoint> receiver = CreateObject<FabricEndpoint>();
    receiver->SetRank(1);
    receiver->SetNumVirtualChannels(1);
    receiver->SetVcCredits(0, 1024);
    nodes.Get(1)->AddApplication(receiver);

    // Add NetDevice to receiver
    receiver->AddNetDevice(devices.Get(1));

    // Set receive callback
    receiver->SetReceiveCallback(MakeCallback(PacketReceived));

    // Start applications
    sender->SetStartTime(Seconds(0));
    receiver->SetStartTime(Seconds(0));

    // Schedule data transmission
    Simulator::Schedule(MicroSeconds(1), [&]() {
        g_startTime = Simulator::Now();

        // Calculate number of packets needed
        uint32_t numPackets = (dataSize + NVLINK_MTU - 1) / NVLINK_MTU;
        NS_LOG_UNCOND("Sending " << numPackets << " packets of max " << NVLINK_MTU << " bytes each");

        // Create data buffer
        std::vector<uint8_t> data(NVLINK_MTU, 0xAB);

        // Send packets in a burst
        for (uint32_t i = 0; i < numPackets; i++)
        {
            uint32_t pktSize = std::min((uint64_t)NVLINK_MTU, dataSize - (uint64_t)i * NVLINK_MTU);
            sender->SendData(1, data.data(), pktSize, 0, 0);
        }
    });

    // Run simulation
    Simulator::Stop(Seconds(10));  // Max timeout
    Simulator::Run();

    // Calculate results
    Time transferTime = g_endTime - g_startTime;
    double bandwidth = (double)g_totalBytes / transferTime.GetSeconds() / 1e9;
    double expectedTime = (double)dataSize / NVLINK_BANDWIDTH * 1e9;  // in ns

    NS_LOG_UNCOND("  Bytes sent: " << dataSize);
    NS_LOG_UNCOND("  Packets sent: " << g_packetsSent);
    NS_LOG_UNCOND("  Packets received: " << g_packetsReceived);
    NS_LOG_UNCOND("  Transfer time: " << transferTime.GetMicroSeconds() << " µs");
    NS_LOG_UNCOND("  Expected time (ideal): " << expectedTime / 1000 << " µs");
    NS_LOG_UNCOND("  Bandwidth: " << bandwidth << " GB/s");
    NS_LOG_UNCOND("  Efficiency: " << (bandwidth / (NVLINK_BANDWIDTH / 1e9) * 100) << "%");

    Simulator::Destroy();
}

void
RunLatencyTest()
{
    NS_LOG_UNCOND("\n=== Latency Test ===");

    // Reset counters
    g_totalBytes = 0;
    g_expectedBytes = 64;  // Small packet
    g_packetsReceived = 0;
    g_packetsSent = 0;

    // Create two nodes
    NodeContainer nodes;
    nodes.Create(2);

    // Create NVLink-like channel
    PointToPointHelper p2p;
    p2p.SetDeviceAttribute("DataRate", DataRateValue(DataRate(NVLINK_BANDWIDTH)));
    p2p.SetChannelAttribute("Delay", TimeValue(NVLINK_DELAY));
    p2p.SetDeviceAttribute("Mtu", UintegerValue(NVLINK_MTU));

    NetDeviceContainer devices = p2p.Install(nodes);

    // Create GPU endpoints
    Ptr<FabricEndpoint> sender = CreateObject<FabricEndpoint>();
    sender->SetRank(0);
    sender->SetNumVirtualChannels(1);
    sender->SetVcCredits(0, 1024);
    nodes.Get(0)->AddApplication(sender);
    sender->AddNetDevice(devices.Get(0));

    Ptr<FabricEndpoint> receiver = CreateObject<FabricEndpoint>();
    receiver->SetRank(1);
    receiver->SetNumVirtualChannels(1);
    receiver->SetVcCredits(0, 1024);
    nodes.Get(1)->AddApplication(receiver);
    receiver->AddNetDevice(devices.Get(1));

    receiver->SetReceiveCallback(MakeCallback(PacketReceived));

    sender->SetStartTime(Seconds(0));
    receiver->SetStartTime(Seconds(0));

    // Measure RTT for small packets
    std::vector<Time> latencies;
    uint32_t numTests = 10;

    for (uint32_t test = 0; test < numTests; test++)
    {
        g_packetsReceived = 0;
        g_expectedBytes = 64;

        Time sendTime = MicroSeconds(10 + test * 100);

        Simulator::Schedule(sendTime, [&]() {
            g_startTime = Simulator::Now();
            std::vector<uint8_t> data(64, 0xAB);
            sender->SendData(1, data.data(), 64, 0, 0);
        });

        Simulator::Run();
        latencies.push_back(g_endTime - g_startTime);
    }

    // Calculate average latency
    Time totalLatency;
    for (Time lat : latencies)
    {
        totalLatency += lat;
    }
    Time avgLatency = totalLatency / numTests;

    NS_LOG_UNCOND("  Average one-way latency: " << avgLatency.GetNanoSeconds() / 2 << " ns");
    NS_LOG_UNCOND("  Expected link latency: " << NVLINK_DELAY.GetNanoSeconds() << " ns");

    Simulator::Destroy();
}

int
main(int argc, char* argv[])
{
    CommandLine cmd;
    cmd.Parse(argc, argv);

    NS_LOG_UNCOND("GPU Cluster Network Simulator - Bandwidth Test");
    NS_LOG_UNCOND("Hardware: NVIDIA A800 with NVLink 3.0\n");

    NS_LOG_UNCOND("NVLink Parameters:");
    NS_LOG_UNCOND("  Bandwidth: " << NVLINK_BANDWIDTH / 1e9 << " GB/s");
    NS_LOG_UNCOND("  Latency: " << NVLINK_DELAY.GetNanoSeconds() << " ns");
    NS_LOG_UNCOND("  MTU: " << NVLINK_MTU << " bytes\n");

    // Run latency test first
    RunLatencyTest();

    // Run bandwidth tests with different data sizes
    std::vector<uint64_t> dataSizes = {
        1024,           // 1 KB
        64 * 1024,      // 64 KB
        1024 * 1024,    // 1 MB
        16 * 1024 * 1024,  // 16 MB
        64 * 1024 * 1024,  // 64 MB
    };

    for (uint64_t size : dataSizes)
    {
        RunBandwidthTest(size);
    }

    NS_LOG_UNCOND("\n=== Test Complete ===");

    return 0;
}
