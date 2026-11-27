# ProtoBridge protocol profile -- SUE (Scale-Up Ethernet) 200G.
# Based on Broadcom SUE framework [SUE-Sim ref]:
#   https://github.com/kaima2022/SUE-Sim
# SUE uses IEEE 802.3 Ethernet PHY, CBFC (Credit-Based Flow Control),
# RS(544,514,15) FEC, and Link Level Retry (LLR).
# All PEX mechanisms are identical to NVLink/UB; only OTP parameters differ.
# Usage:  ./ns3 run "protocol-profile-demo --profile=configs/protocol_profiles/sue-200g.profile"

# --- protocol choice ---
# SUE runs NCCL on top of Ethernet; NcclProtocolModel provides the OTP layer.
protocolModel = ns3::NcclProtocolModel
forceProtocol = 0                       # 0 = auto-select (LL/LL128/SIMPLE)

# --- NCCL model attributes ---
# SUE uses standard NCCL startup; Ethernet framing adds ~2us L2 overhead.
StartupDelayLL = 17000
StartupDelayLL128 = 17000
StartupDelaySIMPLE = 17000
StartupNVLS = 25000
LlThreshold = 8192
Ll128Threshold = 2097152
PerGpuStartupDelayNs = 0

# --- packet execution layer: FEC ---
# SUE uses standard IEEE 802.3dj RS(544,514,15) -- identical to NVLink.
fecN = 544
fecK = 514
fecT = 15
fecEncodeLatencyNs = 50
fecDecodeLatencyNs = 80

# --- packet execution layer: link BER ---
# SUE targets <4m copper and short-reach optical.
# BER ranges from 1e-12 (good optical) to 1e-9 (copper with degradation).
berIntraNodeElectrical = 1e-15
berIntraRackElectrical = 1e-12
berInterRackOptical = 1e-9

# --- packet execution layer: flow control (CBFC = credit-based) ---
# SUE CBFC is credit-based flow control, same PEX mechanism as NVLink/UB.
vcCount = 4
vcCredits = 64

# --- send-gate flow-control policy ---
flowControl = credit                    # SUE mandates CBFC (credit-based)

# --- link-level retry (LLR) ---
# SUE mandates LLR (unlike NVLink which relies on FEC only).
llrEnabled = 1
llrMode = sack                          # SUE uses selective ACK
