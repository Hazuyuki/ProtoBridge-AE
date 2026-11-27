/* SPDX-License-Identifier: GPL-2.0-only */
#ifndef FABRIC_LINK_SENDER_H
#define FABRIC_LINK_SENDER_H

#include "ns3/address.h"
#include "ns3/event-id.h"
#include "ns3/net-device.h"
#include "ns3/object.h"
#include "ns3/packet.h"

#include <queue>

namespace ns3
{
/** Source-side backpressure above a finite point-to-point transmit queue.
 * Pending packets have not entered the physical link. In particular, a full
 * local queue must not silently discard the reliable ACK/NACK control lane.
 */
class FabricLinkSender : public Object
{
  public:
    static TypeId GetTypeId();
    static void Send(Ptr<NetDevice> device, Ptr<Packet> packet,
                     const Address& destination, uint16_t protocol = 0x0800);

  private:
    void Drain();
    void TxEnd(Ptr<const Packet> packet);
    void DoDispose() override;
    struct Pending
    {
        Ptr<Packet> packet;
        Address destination;
        uint16_t protocol;
    };
    Ptr<NetDevice> m_device;
    std::queue<Pending> m_pending;
    EventId m_drain;
};
} // namespace ns3
#endif
