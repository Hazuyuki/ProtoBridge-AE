/*
 * SPDX-License-Identifier: GPL-2.0-only
 * Author: GPU Cluster Simulator Team
 *
 * Workload Injector Example
 * Demonstrates NCCL launch delay simulation with execution-driven workload
 */

#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/point-to-point-module.h"
#include "ns3/gpu-cluster-helper.h"
#include "ns3/workload-injector.h"
#include "ns3/fabric-endpoint.h"

using namespace ns3;

NS_LOG_COMPONENT_DEFINE("WorkloadInjectorExample");

// Global counters for statistics
static uint32_t g_phasesCompleted = 0;
static uint32_t g_workloadsCompleted = 0;

void
PhaseComplete(uint32_t phaseIndex)
{
    g_phasesCompleted++;
    NS_LOG_UNCOND("Phase " << phaseIndex << " completed at " << Simulator::Now().GetNanoSeconds() << " ns");
}

void
WorkloadComplete()
{
    g_workloadsCompleted++;
    NS_LOG_UNCOND("Workload completed at " << Simulator::Now().GetNanoSeconds() << " ns");
}

int
main(int argc, char* argv[])
{
    // Enable logging
    LogComponentEnable("WorkloadInjectorExample", LOG_LEVEL_INFO);
    LogComponentEnable("WorkloadInjector", LOG_LEVEL_INFO);

    // Simulation parameters
    uint32_t numGpus = 4;
    uint32_t iterations = 3;
    bool persistentKernel = true;
    uint64_t dataSize = 1024 * 1024;  // 1 MB

    CommandLine cmd;
    cmd.AddValue("numGpus", "Number of GPUs", numGpus);
    cmd.AddValue("iterations", "Number of iterations", iterations);
    cmd.AddValue("persistentKernel", "Use persistent kernel mode", persistentKernel);
    cmd.AddValue("dataSize", "Data size in bytes", dataSize);
    cmd.Parse(argc, argv);

    NS_LOG_UNCOND("=== Workload Injector Example ===");
    NS_LOG_UNCOND("GPUs: " << numGpus);
    NS_LOG_UNCOND("Iterations: " << iterations);
    NS_LOG_UNCOND("Launch mode: " << (persistentKernel ? "Persistent Kernel" : "Traditional"));
    NS_LOG_UNCOND("Data size: " << dataSize << " bytes");

    // Create GPU cluster topology
    GpuClusterTopologyHelper cluster(numGpus, 1);
    cluster.SetLinkDataRate("100Gbps");
    cluster.SetLinkDelay("100ns");

    NodeContainer gpus = cluster.BuildFullyConnected();

    // Get GPU endpoints
    ApplicationContainer endpoints = cluster.GetGpuEndpoints();

    // Create workload injectors for each GPU
    std::vector<Ptr<WorkloadInjector>> injectors;

    for (uint32_t i = 0; i < numGpus; i++)
    {
        Ptr<FabricEndpoint> endpoint = DynamicCast<FabricEndpoint>(endpoints.Get(i));

        Ptr<WorkloadInjector> injector = CreateObject<WorkloadInjector>();
        injector->SetEndpoint(endpoint);
        injector->SetLaunchMode(persistentKernel ?
                                NcclLaunchMode::PERSISTENT_KERNEL :
                                NcclLaunchMode::TRADITIONAL);
        injector->SetIterations(iterations);

        // Define workload phases:
        // Phase 0: Compute (100us)
        // Phase 1: AllReduce communication
        WorkloadPhase computePhase;
        computePhase.isCompute = true;
        computePhase.duration = MicroSeconds(100);
        injector->AddPhase(computePhase);

        WorkloadPhase commPhase;
        commPhase.isCompute = false;
        commPhase.collective = CollectiveType::ALLREDUCE;
        commPhase.dataSize = dataSize;
        injector->AddPhase(commPhase);

        injector->SetPhaseCompleteCallback(MakeCallback(&PhaseComplete));
        injector->SetWorkloadCompleteCallback(MakeCallback(&WorkloadComplete));

        injectors.push_back(injector);
    }

    // Schedule workload start
    for (auto& injector : injectors)
    {
        Simulator::Schedule(Seconds(0.001), &WorkloadInjector::Start, injector);
    }

    // Run simulation
    NS_LOG_UNCOND("\n=== Starting Simulation ===");
    Simulator::Stop(Seconds(10));
    Simulator::Run();

    // Print statistics
    NS_LOG_UNCOND("\n=== Simulation Statistics ===");
    NS_LOG_UNCOND("Phases completed: " << g_phasesCompleted);
    NS_LOG_UNCOND("Workloads completed: " << g_workloadsCompleted);

    Simulator::Destroy();

    NS_LOG_UNCOND("\nSimulation completed successfully!");
    return 0;
}
