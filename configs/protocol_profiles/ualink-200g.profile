# ProtoBridge protocol profile -- UALink 200G 1.0 Specification (ref [19]).
# Open industry-standard scale-up interconnect (UALink Consortium, April 2025).
# Based on IEEE 802.3dj PHY / RS(544,514) FEC, 640B DL Flit, credit-based flow
# control with LLR. Coexistence-ready: reuses IfProtocolModel (Infinity Fabric
# lineage) with UALink-specific parameters.
# Usage: ./ns3 run "protocol-profile-demo --profile=configs/protocol_profiles/ualink-200g.profile"

# --- protocol choice ---
# UALink shares Infinity Fabric ancestry and uses memory semantics (load/store/
# atomic). IfProtocolModel provides the closest existing abstraction.
protocolModel = ns3::IfProtocolModel
forceProtocol = 0                       # 0 = auto-select (SIMPLE for IF)

# --- IF model attributes (per-TypeId; applied via SetAttributeFailFree) ---
# UALink targets Req-To-Resp RTT < 1µs over <4m cable. IF startup ~70µs
# for collective launch; per-step latency tuned for UALink's low-latency flits.
StartupDelayNs = 70000
PerGpuStartupDelayNs = 0
PerStepLatencyNs = 100                  # UALink 640B flit pacing is tighter than IF
ChunkSize = 640                         # UALink DL Flit = 640 bytes (match flit boundary)

# --- packet execution layer: FEC ---
# UALink uses standard IEEE 802.3dj RS(544,514,15) FEC — identical to NVLink.
# 640B DL Flit aligns to one 680B FEC codeword (544 symbols, 514 data, t=15).
fecN = 544
fecK = 514
fecT = 15
fecEncodeLatencyNs = 50                 # RS FEC encode (same silicon as 802.3)
fecDecodeLatencyNs = 80                 # RS FEC decode

# --- packet execution layer: link BER ---
# UALink <4m copper cable; BER profile similar to intra-rack electrical.
berIntraNodeElectrical = 1e-15
berIntraRackElectrical = 1e-13
berInterRackOptical = 1e-12             # UALink is copper-only (<4m), but
                                        # abstraction reserves this for optical
                                        # variants; set more conservative than
                                        # NVLink's 1e-9 (UALink is short-reach)

# --- packet execution layer: flow control (credit-based, per spec) ---
# UALink spec: "Credit-Based Flow Control" with "Virtual Channels".
vcCount = 4                             # TL has request/data/response/write channels
vcCredits = 64                          # per-VC credit depth (DL flit granularity)

# --- send-gate flow-control policy ---
flowControl = credit                    # UALink spec mandates credit-based flow control

# --- link-level retry (LLR) ---
# UALink spec: "Link Layer Retransmission (LLR)" with replay on 640B DL Flit.
# 32-bit CRC checked per flit; replay buffer at DL layer.
llrEnabled = 1                          # UALink relies on LLR (unlike NVLink FEC-only)
llrMode = gobackn                       # Go-Back-N cumulative replay (spec default)