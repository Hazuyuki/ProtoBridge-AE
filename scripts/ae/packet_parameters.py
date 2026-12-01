ENQUEUE_RETRY = (
    "--ns3::FabricEndpoint::RetryBufferOnEnqueue=1",
    "--ns3::FabricEndpoint::DeduplicateCredits=0",
    "--ns3::FabricEndpoint::FilterStaleNacks=0",
)

JOINT_RETRY_CREDIT = (*ENQUEUE_RETRY, "--ns3::FabricEndpoint::SeparateRetryAck=1")

OPTICAL_OPERATIONS = (
    *JOINT_RETRY_CREDIT,
    "--ns3::FabricEndpoint::UniformBulkStripes=1",
    "--sharedEndpointErrorModel=1",
    "--ns3::RingAllReduce::WaitForIncoming=0",
)

OFFLOAD_TRANSPORT = (
    "--ns3::NvSwitch::ProtectOffloadResults=0",
    "--ns3::FabricEndpoint::ProtectOffloadResults=0",
    "--ns3::NvSwitch::ReliableVoqFeedback=0",
)

ALLREDUCE_PREDICTION = (
    *ENQUEUE_RETRY,
    "--ns3::FecModel::PackingBits=8",
    "--sharedEndpointErrorModel=1",
    "--ns3::TreeAllReduce::MatchFlowStep=0",
    "--ns3::FabricEndpoint::UniformBulkStripes=1",
    "--ns3::FabricEndpoint::CoalesceBulkFragments=0",
    "--ns3::FabricEndpoint::CreditOnArrival=1",
    "--ns3::FabricEndpoint::CreditAcknowledgesRetry=0",
    "--ns3::FabricEndpoint::RetryAsData=1",
    *OFFLOAD_TRANSPORT,
    "--useTransactionModel=0",
    "--ns3::FabricEndpoint::BufferOffloadInputs=1",
    "--ns3::LlrManager::RetainEvictedSource=0",
)

SURROGATE_FIGURES = (*OPTICAL_OPERATIONS, *OFFLOAD_TRANSPORT)

SURROGATE_ACCURACY = (
    *ENQUEUE_RETRY,
    *OFFLOAD_TRANSPORT,
    "--useTransactionModel=0",
    "--ns3::TreeAllReduce::MatchFlowStep=0",
    "--ns3::FabricEndpoint::UniformBulkStripes=1",
    "--sharedEndpointErrorModel=1",
)
