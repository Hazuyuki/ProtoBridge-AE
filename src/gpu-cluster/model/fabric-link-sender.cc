/* SPDX-License-Identifier: GPL-2.0-only */
#include "fabric-link-sender.h"

#include "ns3/point-to-point-net-device.h"
#include "ns3/queue.h"
#include "ns3/simulator.h"

namespace ns3
{
NS_OBJECT_ENSURE_REGISTERED(FabricLinkSender);

TypeId
FabricLinkSender::GetTypeId()
{
    static TypeId tid = TypeId("ns3::FabricLinkSender").SetParent<Object>()
                           .SetGroupName("GpuCluster").AddConstructor<FabricLinkSender>();
    return tid;
}

void
FabricLinkSender::Send(Ptr<NetDevice> device, Ptr<Packet> packet,
                       const Address& destination, uint16_t protocol)
{
    auto sender = device->GetObject<FabricLinkSender>();
    if (!sender)
    {
        sender = CreateObject<FabricLinkSender>();
        sender->m_device = device;
        device->AggregateObject(sender);
        device->TraceConnectWithoutContext("PhyTxEnd",
                                           MakeCallback(&FabricLinkSender::TxEnd, PeekPointer(sender)));
    }
    sender->m_pending.push({packet->Copy(), destination, protocol});
    sender->Drain();
}

void
FabricLinkSender::Drain()
{
    auto p2p = DynamicCast<PointToPointNetDevice>(m_device);
    while (m_device && !m_pending.empty())
    {
        const auto& next = m_pending.front();
        if (p2p)
        {
            auto queue = p2p->GetQueue();
            auto limit = queue->GetMaxSize();
            bool full = limit.GetUnit() == QueueSizeUnit::PACKETS
                ? queue->GetNPackets() >= limit.GetValue()
                : queue->GetNBytes() + next.packet->GetSize() + 2 > limit.GetValue();
            if (full) return;
        }
        // NetDevice::Send may prepend a PPP header even when it rejects a
        // packet. Keep the pending copy pristine until admission succeeds.
        bool accepted = m_device->Send(next.packet->Copy(), next.destination, next.protocol);
        NS_ABORT_MSG_IF(!accepted, "Fabric packet rejected despite available transmit queue space");
        m_pending.pop();
    }
}

void
FabricLinkSender::TxEnd(Ptr<const Packet> packet)
{
    (void)packet;
    // PhyTxEnd fires inside TransmitComplete, before its own queue dequeue.
    // Re-entering Send there would corrupt the device's transmit state.
    if (!m_pending.empty() && m_drain.IsExpired())
        m_drain = Simulator::ScheduleNow(&FabricLinkSender::Drain, this);
}

void
FabricLinkSender::DoDispose()
{
    Simulator::Cancel(m_drain);
    if (m_device)
        m_device->TraceDisconnectWithoutContext("PhyTxEnd",
                                                MakeCallback(&FabricLinkSender::TxEnd, this));
    m_device = nullptr;
    while (!m_pending.empty()) m_pending.pop();
    Object::DoDispose();
}
} // namespace ns3
