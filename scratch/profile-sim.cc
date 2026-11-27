/*
 * profile-sim.cc
 *
 * Run a small simulation entirely from a protocol profile file. Loads the
 * profile, builds the ready-to-use bundle, wires it onto a 4-GPU ring, and
 * sends one DATA packet (rank 0 -> rank 2). Demonstrates that a single
 * `key=value` file yields a runnable protocol + packet-execution stack
 * (FEC + credit flow control + BER), with no CLI flag tedium and no
 * modification to the main simulator.
 *
 *   ./ns3 run "profile-sim --profile=configs/protocol_profiles/h200-ll128.profile"
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/gpu-cluster-module.h"
#include "ns3/protocol-profile.h"
#include "ns3/link-degradation.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("ProfileSim");

static uint32_t g_rxCount = 0;
static void
OnPacketReceived(uint16_t rank, Ptr<Packet> packet, FabricHeader header)
{
    NS_LOG_INFO("RX rank=" << rank << " src=" << header.GetSourceRank()
              << " dst=" << header.GetDestRank() << " type=" << static_cast<int>(header.GetPacketType()));
    ++g_rxCount;
}

int
main(int argc, char* argv[])
{
    std::string profilePath = "configs/protocol_profiles/h200-ll128.profile";
    uint32_t numGpus = 4;
    uint16_t dst = 2;
    std::string dataRate = "100Gbps";
    std::string delay = "500ns";
    CommandLine cmd;
    cmd.AddValue("profile", "Path to a .profile file", profilePath);
    cmd.AddValue("numGpus", "Number of GPUs in the ring", numGpus);
    cmd.AddValue("dst", "Destination rank for the test packet", dst);
    cmd.AddValue("dataRate", "Per-link data rate", dataRate);
    cmd.AddValue("delay", "Per-link propagation delay", delay);
    cmd.Parse(argc, argv);

    // 1) Load the profile -> ready-to-use bundle.
    ProtocolProfile prof;
    if (!prof.Load(profilePath))
    {
        NS_ABORT_MSG("could not load profile: " << profilePath);
    }
    ProtocolBundle b = prof.Build();

    std::cout << "[profile-sim] vendor=" << b.protocol->GetVendorName()
              << " fec=" << b.fec->GetN() << "/" << b.fec->GetK() << "/" << b.fec->GetT()
              << " vcs=" << b.credits->GetNumVcs()
              << " berOpt=" << b.berInterRackOptical << "\n";

    // 2) Build the ring topology.
    GpuClusterTopologyHelper helper(numGpus, 0);
    helper.SetLinkDataRate(dataRate);
    helper.SetLinkDelay(delay);
    helper.BuildRing();
    ApplicationContainer endpoints = helper.GetEndpoints();

    // 3) Link degradation (BER knob) for the packet-execution layer. The
    //    bundle exposes the three BER tiers; a single-node ring uses the
    //    optical tier (the conservative, always-set one).
    Ptr<LinkDegradationModel> degradation = CreateObject<LinkDegradationModel>();
    degradation->SetBer(b.berInterRackOptical);
    helper.SetLinkDegradationModel(degradation);

    // 4) Wire the bundle onto every endpoint + configure VC credits.
    uint32_t vcCount = b.credits->GetNumVcs();
    for (uint32_t i = 0; i < numGpus; ++i)
    {
        Ptr<FabricEndpoint> ep = DynamicCast<FabricEndpoint>(endpoints.Get(i));
        ep->SetProtocolModel(b.protocol);
        if (b.payloadBuilder)
        {
            ep->SetProtocolPayloadBuilder(b.payloadBuilder);
        }
        ep->SetFecModel(b.fec);
        ep->SetLinkDegradationModel(degradation);
        ep->SetNumVirtualChannels(vcCount);
        for (uint32_t v = 0; v < vcCount; ++v)
        {
            // mirror the bundle's per-VC credit depth
            ep->SetVcCredits(static_cast<uint8_t>(v),
                             b.credits->GetAvailableCredits(static_cast<uint8_t>(v)));
        }
        // Send-gate flow-control policy (credit by default; window/rate are
        // seam-only and admit with a warning) + link-level retry mode.
        ep->SetFlowControlPolicy(b.flowControl);
        ep->SetLlrEnabled(b.llrEnabled);
        if (b.llrEnabled)
        {
            ep->GetLlrManager()->SetLlrMode(b.llrMode == "sack"
                                               ? LlrMode::SACK
                                               : LlrMode::GO_BACK_N);
        }
        ep->SetReceiveCallback(MakeCallback(&OnPacketReceived));
    }

    endpoints.Start(Seconds(0));

    // 5) Inject one DATA packet: rank 0 -> dst.
    Ptr<FabricEndpoint> ep0 = DynamicCast<FabricEndpoint>(endpoints.Get(0));
    uint8_t data[] = {0xAB, 0xCD, 0xEF, 0x01};
    ep0->SendData(dst, data, sizeof(data), /*flowId=*/0, /*vcId=*/0);

    Simulator::Stop(MicroSeconds(5000));
    Simulator::Run();

    std::cout << "[profile-sim] delivered " << g_rxCount << " packet(s) to rank " << dst
              << " (expected 1)\n";

    Simulator::Destroy();
    return 0;
}
