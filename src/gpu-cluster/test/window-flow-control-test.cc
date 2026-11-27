#include "ns3/test.h"
#include "ns3/fabric-endpoint.h"
#include "ns3/simulator.h"

using namespace ns3;

class WindowFlowControlTest : public TestCase
{
  public:
    WindowFlowControlTest()
        : TestCase("Window flow control bounds and releases outstanding packets")
    {
    }

    void DoRun() override
    {
        Ptr<FabricEndpoint> endpoint = CreateObject<FabricEndpoint>();
        endpoint->SetFlowControlPolicy(FlowControlPolicy::WINDOW);
        endpoint->SetWindowSize(2);

        NS_TEST_EXPECT_MSG_EQ(endpoint->FlowControlGate(0, 0, false), true,
                              "first packet admitted");
        NS_TEST_EXPECT_MSG_EQ(endpoint->FlowControlGate(0, 1, false), true,
                              "second packet admitted");
        NS_TEST_EXPECT_MSG_EQ(endpoint->FlowControlGate(0, 2, false), false,
                              "full window backpressures third packet");
        NS_TEST_EXPECT_MSG_EQ(endpoint->GetWindowOutstanding(), 2u,
                              "window tracks outstanding packets");

        endpoint->ReleaseWindow(1);
        NS_TEST_EXPECT_MSG_EQ(endpoint->GetWindowOutstanding(), 1u,
                              "feedback releases one slot");
        NS_TEST_EXPECT_MSG_EQ(endpoint->FlowControlGate(0, 2, false), true,
                              "released slot admits next packet");

        NS_TEST_EXPECT_MSG_EQ(endpoint->FlowControlGate(0, 3, true), true,
                              "bypass packet is admitted");
        NS_TEST_EXPECT_MSG_EQ(endpoint->GetWindowOutstanding(), 2u,
                              "bypass packet does not consume a slot");

        endpoint->ReleaseWindow(100);
        NS_TEST_EXPECT_MSG_EQ(endpoint->GetWindowOutstanding(), 0u,
                              "release saturates at zero");
        Simulator::Destroy();
    }
};

class WindowFlowControlTestSuite : public TestSuite
{
  public:
    WindowFlowControlTestSuite()
        : TestSuite("gpu-cluster-window-flow-control", Type::UNIT)
    {
        AddTestCase(new WindowFlowControlTest, TestCase::Duration::QUICK);
    }
};

static WindowFlowControlTestSuite g_windowFlowControlTestSuite;
