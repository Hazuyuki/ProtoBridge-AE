/*
 * trace-workload-injector.cc
 *
 * Trace-driven Workload Injector implementation.
 * Parses JSON trace config (from trace_to_ns3.py) and populates
 * WorkloadInjector phases for replaying real LLM inference patterns.
 */

#include "trace-workload-injector.h"
#include "ns3/log.h"
#include "ns3/simulator.h"

#include <fstream>
#include <sstream>
#include <cstdlib>

namespace ns3
{

NS_LOG_COMPONENT_DEFINE("TraceWorkloadInjector");

NS_OBJECT_ENSURE_REGISTERED(TraceWorkloadInjector);

TypeId
TraceWorkloadInjector::GetTypeId()
{
    static TypeId tid = TypeId("ns3::TraceWorkloadInjector")
                            .SetParent<WorkloadInjector>()
                            .SetGroupName("GpuCluster")
                            .AddConstructor<TraceWorkloadInjector>();
    return tid;
}

TraceWorkloadInjector::TraceWorkloadInjector()
    : m_modelName(""), m_phaseType("decode"), m_numLayers(0), m_hiddenSize(0)
{
}

TraceWorkloadInjector::~TraceWorkloadInjector()
{
}

uint32_t
TraceWorkloadInjector::LoadTraceFile(const std::string& filePath)
{
    NS_LOG_INFO("Loading trace file: " << filePath);

    std::ifstream file(filePath);
    if (!file.is_open())
    {
        NS_LOG_ERROR("Cannot open trace file: " << filePath);
        return 0;
    }

    // Read entire file into string
    std::stringstream ss;
    ss << file.rdbuf();
    std::string content = ss.str();
    file.close();

    // Simple JSON parser — we only need specific fields
    // Parse workload_phases array and metadata

    // Extract metadata fields
    m_modelName = ExtractJsonString(content, "model_name");
    m_phaseType = ExtractJsonString(content, "phase");
    m_numLayers = ExtractJsonInt(content, "num_layers");
    m_hiddenSize = ExtractJsonInt(content, "hidden_size");
    uint32_t numGpus = ExtractJsonInt(content, "num_gpus");

    SetNumGpus(numGpus);

    // Extract workload_phases array
    // Find the array start
    size_t phasesStart = content.find("\"workload_phases\"");
    if (phasesStart == std::string::npos)
    {
        NS_LOG_ERROR("No workload_phases found in trace file");
        return 0;
    }

    phasesStart = content.find('[', phasesStart);
    if (phasesStart == std::string::npos)
    {
        NS_LOG_ERROR("Malformed workload_phases array");
        return 0;
    }

    size_t phasesEnd = content.find(']', phasesStart);
    if (phasesEnd == std::string::npos)
    {
        NS_LOG_ERROR("Unclosed workload_phases array");
        return 0;
    }

    std::string phasesBlock = content.substr(phasesStart, phasesEnd - phasesStart + 1);

    // Parse each phase object in the array
    uint32_t count = 0;
    size_t pos = 0;
    while ((pos = phasesBlock.find('{', pos)) != std::string::npos)
    {
        size_t objEnd = phasesBlock.find('}', pos);
        if (objEnd == std::string::npos)
            break;

        std::string obj = phasesBlock.substr(pos, objEnd - pos + 1);
        pos = objEnd + 1;

        WorkloadPhase phase;
        phase.rootRank = 0;
        phase.isMemory = false;
        phase.memoryType = "";

        // Parse is_compute
        std::string isComputeStr = ExtractJsonString(obj, "is_compute");
        phase.isCompute = (isComputeStr == "true");

        std::string collectiveStr;
        std::string isMemoryStr = ExtractJsonString(obj, "is_memory");
        phase.isMemory = (isMemoryStr == "true");

        if (phase.isCompute)
        {
            // Compute phase: read duration_us
            uint32_t durationUs = ExtractJsonInt(obj, "duration_us");
            phase.duration = MicroSeconds(durationUs);
            phase.dataSize = 0;
            phase.collective = CollectiveType::ALLREDUCE;
            collectiveStr = "compute";
        }
        else if (phase.isMemory)
        {
            // Memory access phase (KV cache read/write, remote memory)
            phase.memoryType = ExtractJsonString(obj, "memory_type");
            phase.dataSize = ExtractJsonInt(obj, "data_size");
            phase.duration = Seconds(0);
            collectiveStr = phase.memoryType.empty() ? "memory" : phase.memoryType;
        }
        else
        {
            // Communication phase: read collective type and data_size
            collectiveStr = ExtractJsonString(obj, "collective");
            phase.collective = StringToCollectiveType(collectiveStr);
            phase.dataSize = ExtractJsonInt(obj, "data_size");
            phase.duration = Seconds(0);
            // P2P phases carry a peer rank in root_rank (sender's dest or
            // receiver's src). Reuse rootRank field.
            if (phase.collective == CollectiveType::P2P)
            {
                phase.rootRank = static_cast<uint16_t>(
                    ExtractJsonInt(obj, "root_rank"));
            }
        }

        AddPhase(phase);
        count++;

        NS_LOG_DEBUG("Loaded phase " << count << ": "
                    << (phase.isCompute ? "compute" : "comm")
                    << " collective=" << collectiveStr
                    << " dataSize=" << phase.dataSize);
    }

    NS_LOG_INFO("Loaded " << count << " phases from trace: "
                << "model=" << m_modelName
                << " phase=" << m_phaseType
                << " numGpus=" << numGpus);

    return count;
}

std::string
TraceWorkloadInjector::GetModelName() const
{
    return m_modelName;
}

std::string
TraceWorkloadInjector::GetPhaseType() const
{
    return m_phaseType;
}

uint32_t
TraceWorkloadInjector::GetNumLayers() const
{
    return m_numLayers;
}

uint32_t
TraceWorkloadInjector::GetHiddenSize() const
{
    return m_hiddenSize;
}

// --- Simple JSON extraction helpers ---
// (We avoid adding a full JSON library dependency to ns-3)

std::string
TraceWorkloadInjector::ExtractJsonString(const std::string& json,
                                          const std::string& key)
{
    std::string search = "\"" + key + "\"";
    size_t pos = json.find(search);
    if (pos == std::string::npos)
        return "";

    // Find the value after the key
    pos = json.find(':', pos + search.length());
    if (pos == std::string::npos)
        return "";

    // Skip whitespace
    pos++;
    while (pos < json.length() && (json[pos] == ' ' || json[pos] == '\t' || json[pos] == '\n'))
        pos++;

    // Check for quoted string
    if (pos < json.length() && json[pos] == '"')
    {
        size_t start = pos + 1;
        size_t end = json.find('"', start);
        if (end == std::string::npos)
            return "";
        return json.substr(start, end - start);
    }

    // Unquoted value (number, bool, null)
    size_t start = pos;
    size_t end = json.find_first_of(",}\n ", start);
    if (end == std::string::npos)
        end = json.length();
    return json.substr(start, end - start);
}

uint32_t
TraceWorkloadInjector::ExtractJsonInt(const std::string& json,
                                       const std::string& key)
{
    std::string val = ExtractJsonString(json, key);
    if (val.empty())
        return 0;
    // Handle large values that might exceed uint32_t
    unsigned long long v = std::stoull(val);
    return static_cast<uint32_t>(v);
}

CollectiveType
TraceWorkloadInjector::StringToCollectiveType(const std::string& str)
{
    if (str == "allreduce")
        return CollectiveType::ALLREDUCE;
    if (str == "allgather")
        return CollectiveType::ALLGATHER;
    if (str == "reducescatter")
        return CollectiveType::REDUCESCATTER;
    if (str == "broadcast")
        return CollectiveType::BROADCAST;
    if (str == "reduce")
        return CollectiveType::REDUCE;
    if (str == "alltoall")
        return CollectiveType::ALLTOALL;
    if (str == "p2p")
        return CollectiveType::P2P;
    return CollectiveType::ALLREDUCE;
}

} // namespace ns3