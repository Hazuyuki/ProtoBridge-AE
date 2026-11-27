#!/usr/bin/env python3
"""Generate multi-vendor GPU cluster simulator architecture diagram."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

fig, ax = plt.subplots(1, 1, figsize=(18, 22))
ax.set_xlim(0, 18)
ax.set_ylim(0, 22)
ax.axis('off')

# Colors
C_ABSTRACT = '#E3F2FD'
C_NVIDIA = '#76B900'  # NVIDIA green
C_GENERIC = '#B0BEC5'
C_HEADER = '#1565C0'
C_ENDPOINT = '#FF8F00'
C_CREDIT = '#E57373'
C_REORDER = '#9575CD'
C_FUTURE = '#CFD8DC'

def draw_box(ax, x, y, w, h, label, color, fontsize=11, bold=False):
    box = mpatches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.15",
                                   facecolor=color, edgecolor='#333333', linewidth=1.5)
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x + w/2, y + h/2, label, ha='center', va='center',
            fontsize=fontsize, fontweight=weight, color='#1a1a1a',
            wrap=True)

def draw_arrow(ax, x1, y1, x2, y2, label=''):
    ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                arrowprops=dict(arrowstyle='->', color='#555', lw=1.5))
    if label:
        mx, my = (x1+x2)/2, (y1+y2)/2
        ax.text(mx, my, label, ha='center', va='center', fontsize=9, color='#333')

# === Title ===
ax.text(9, 21.3, 'Multi-Vendor GPU Cluster Simulator Architecture', ha='center',
        fontsize=20, fontweight='bold', color='#1565C0')

# === Collective Layer (top) ===
ax.text(9, 20.4, 'Collective Layer', ha='center', fontsize=14, fontweight='bold', color='#333')
ax.add_patch(mpatches.FancyBboxPatch((0.5, 19.2), 17, 1.1, boxstyle="round,pad=0.1",
              facecolor='#F5F5F5', edgecolor='#999', linewidth=1))

draw_box(ax, 1, 19.3, 4.5, 0.9, 'CollectiveInjector\n(abstract)', C_ABSTRACT, fontsize=10, bold=True)
draw_box(ax, 6.5, 19.3, 4, 0.9, 'RingAllReduce\n(NVIDIA)', C_NVIDIA, fontsize=10, bold=True)
draw_box(ax, 11.5, 19.3, 4, 0.9, 'Future injectors:\nAllGather, AlltoAll', C_FUTURE, fontsize=9)

draw_arrow(ax, 5.5, 19.75, 6.5, 19.75, 'derives')
draw_arrow(ax, 10.5, 19.75, 11.5, 19.75, 'derives')

# === Protocol Layer (middle) ===
ax.text(9, 18.6, 'Protocol Layer', ha='center', fontsize=14, fontweight='bold', color='#333')
ax.add_patch(mpatches.FancyBboxPatch((0.5, 15.0), 17, 3.4, boxstyle="round,pad=0.1",
              facecolor='#F5F5F5', edgecolor='#999', linewidth=1))

draw_box(ax, 1, 17.6, 4.5, 0.9, 'ProtocolModel\n(abstract)', C_ABSTRACT, fontsize=10, bold=True)
draw_box(ax, 6.5, 17.6, 4, 0.9, 'NcclProtocolModel\n(NVIDIA)', C_NVIDIA, fontsize=10, bold=True)
draw_box(ax, 11.5, 17.6, 4, 0.9, 'Future models:\nRCCL (AMD), Xe (Intel)', C_FUTURE, fontsize=9)

draw_arrow(ax, 5.5, 18.05, 6.5, 18.05, 'derives')
draw_arrow(ax, 10.5, 18.05, 11.5, 18.05, 'derives')

draw_box(ax, 1, 15.4, 5.5, 1.8, 'nccl-protocol.h\nNcclProtocol enum\nNONE, LL, LL128, SIMPLE\nNcclProtocolToString()', C_GENERIC, fontsize=9)
draw_box(ax, 7, 15.4, 5.5, 1.8, 'NcclProtocolPayloadBuilder\nBuildChunks(), ExtractData()\nBuildLLLine(), BuildLL128Chunk()\nBuildSimpleChunk()', C_NVIDIA, fontsize=9)

draw_arrow(ax, 8.5, 17.6, 8.5, 17.2)
draw_arrow(ax, 9.5, 15.4+1.8, 8.5, 17.6)

# === Switch Layer ===
ax.text(9, 14.6, 'Switch Layer', ha='center', fontsize=14, fontweight='bold', color='#333')
ax.add_patch(mpatches.FancyBboxPatch((0.5, 12.7), 17, 1.7, boxstyle="round,pad=0.1",
              facecolor='#F5F5F5', edgecolor='#999', linewidth=1))

draw_box(ax, 1, 12.8, 4.5, 1.4, 'FabricSwitch\n(abstract,\ninherits NetDevice)', C_ABSTRACT, fontsize=10, bold=True)
draw_box(ax, 6.5, 12.8, 5, 1.4, 'NvSwitch (NVIDIA)\nVOQ, crossbar arb.\nspray routing\nin-network compute', C_NVIDIA, fontsize=9, bold=True)
draw_box(ax, 12.5, 12.8, 4, 1.4, 'Future switches:\nAMD Infinity\nIntel XeLink', C_FUTURE, fontsize=9)

draw_arrow(ax, 5.5, 13.5, 6.5, 13.5, 'derives')
draw_arrow(ax, 11.5, 13.5, 12.5, 13.5, 'derives')

# === Core Components ===
ax.text(9, 12.1, 'Core Components (vendor-generic)', ha='center', fontsize=14, fontweight='bold', color='#333')
ax.add_patch(mpatches.FancyBboxPatch((0.5, 5.5), 17, 6.4, boxstyle="round,pad=0.1",
              facecolor='#FFF8E1', edgecolor='#FF8F00', linewidth=1.5))

# FabricHeader (large box, center-left)
draw_box(ax, 1, 10.0, 7, 1.7, 'FabricHeader (34 bytes)\nm_packetType(1B) m_fabricType(1B) m_virtualChannel(1B)\nm_protocol(1B) ★ vendor-generic\nm_flowId(2B) m_sequenceNumber(4B) m_sourceRank(2B) m_destRank(2B)\nm_payloadSize(4B) m_creditCount(2B) m_effectiveDataSize(2B)\nm_srcMac(6B) m_dstMac(6B)', C_HEADER, fontsize=8, bold=True)

# FabricEndpoint (large box, right)
draw_box(ax, 9, 8.2, 7.5, 3.5, 'FabricEndpoint (Application)\n├ Ptr<ProtocolModel> ★ defaults Nccl\n├ Ptr<PayloadBuilder> (vendor)\n├ Ptr<CreditManager> (flow ctrl)\n├ ReorderBuffer per VC\n├ RoutingTable + spray\n├ LinkDegradationModel\n├ DeviceType: GPU/CPU/TPU/MEM\n└ SendDataAutoProtocol()\n   uses m_protocolModel->GetProtocolId()', C_ENDPOINT, fontsize=9, bold=True)

# CreditManager
draw_box(ax, 1, 8.5, 3.5, 1.2, 'CreditManager\nConsume/Return per VC\nExhaustion → send queue', C_CREDIT, fontsize=9)

# ReorderBuffer
draw_box(ax, 1, 7.0, 3.5, 1.2, 'ReorderBuffer\nIn-order delivery\nDuplicate detection', C_REORDER, fontsize=9)

# FabricType / DeviceType
draw_box(ax, 5, 7.0, 3, 1.2, 'fabric-type.h\nNVLINK, ETHERNET\nHYBRID', C_GENERIC, fontsize=9)
draw_box(ax, 5, 5.8, 3, 0.9, 'device-type.h\nGPU, CPU, TPU\nMEMORY', C_GENERIC, fontsize=9)

# Arrows from header to endpoint
draw_arrow(ax, 8, 10.85, 9, 10.85)
draw_arrow(ax, 4.5, 8.5, 9, 9.0)

# === Topology Helpers ===
ax.text(9, 5.1, 'Topology Helpers', ha='center', fontsize=14, fontweight='bold', color='#333')

draw_box(ax, 1, 4.0, 5, 0.9, 'GpuClusterTopologyHelper\nRing, FullMesh, Switched, FatTree', '#E8EAF6', fontsize=9, bold=True)
draw_box(ax, 7, 4.0, 5, 0.9, 'HybridTopologyHelper\nNVLink + Ethernet hybrid', '#E8EAF6', fontsize=9, bold=True)
draw_box(ax, 13, 4.0, 4, 0.9, 'NvSwitchHelper\nCreates NvSwitch', '#E8EAF6', fontsize=9)

# === Validation ===
ax.text(9, 3.3, 'Validation', ha='center', fontsize=14, fontweight='bold', color='#333')
draw_box(ax, 3, 2.3, 12, 0.8, '4-GPU NVIDIA A800, NVLink 3.0, NCCL RingAllReduce\n12 data sizes (64KB–256MB) | Average error: 10.3%', '#C8E6C9', fontsize=10, bold=True)

# Legend
ax.add_patch(mpatches.FancyBboxPatch((0.5, 0.3), 17, 1.6, boxstyle="round,pad=0.1",
              facecolor='#FAFAFA', edgecolor='#999', linewidth=1))
ax.text(1, 1.4, 'Legend:', fontsize=11, fontweight='bold')
draw_box(ax, 3, 1.1, 2, 0.6, 'Abstract', C_ABSTRACT, fontsize=9)
draw_box(ax, 6, 1.1, 2.2, 0.6, 'NVIDIA', C_NVIDIA, fontsize=9)
draw_box(ax, 9, 1.1, 2, 0.6, 'Generic', C_GENERIC, fontsize=9)
draw_box(ax, 12, 1.1, 2, 0.6, 'Future', C_FUTURE, fontsize=9)
ax.text(15, 1.4, '★ = key multi-vendor change', fontsize=10, color='#D32F2F', fontweight='bold')

plt.tight_layout()
plt.savefig('/share_data/zhuyu/ns-3.47/doc/architecture-diagram.png', dpi=150, bbox_inches='tight')
print("Saved architecture-diagram.png")