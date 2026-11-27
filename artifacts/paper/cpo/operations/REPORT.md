# CPO Operation-Level Packet Validation

The experiment uses real operations from the packet-validated 1024-GPU serving configurations. CPO uses pre-FEC BER 1e-9, the selected FEC and retransmission policy, and a 15-us protocol startup. O/E uses the selected electrical configuration without optical errors.

| Model | Operation | Payload | Endpoint | Topology | Time (us) | Time/MiB (us) | Speedup | Retransmissions |
|---|---|---:|---|---|---:|---:|---:|---:|
| DeepSeek-V3 | Prefill AR | 1.75 GiB | O/E 18x400 | ring | 4189.46 | 2.338 | 1.00x | 0 |
| DeepSeek-V3 | Prefill AR | 1.75 GiB | CPO 32x200 | ring | 4729.75 | 2.639 | 0.89x | 104 |
| DeepSeek-V3 | Prefill AR | 1.75 GiB | CPO 32x400 | ring | 2375.20 | 1.325 | 1.76x | 104 |
| DeepSeek-V3 | Prefill AR | 1.75 GiB | CPO 32x800 | ring | 1197.92 | 0.668 | 3.50x | 104 |
| DeepSeek-V3 | Prefill AR | 1.75 GiB | CPO 64x200 | 2dfullmesh | 1197.92 | 0.668 | 3.50x | 104 |
| DeepSeek-V3 | Prefill AR | 1.75 GiB | CPO 64x400 | 2dfullmesh | 609.29 | 0.340 | 6.88x | 104 |
| DeepSeek-V3 | Prefill AR | 1.75 GiB | CPO 64x800 | 2dfullmesh | 307.77 | 0.172 | 13.61x | 104 |
| DeepSeek-V3 | Prefill AR | 1.75 GiB | CPO 128x200 | 2dfullmesh | 609.29 | 0.340 | 6.88x | 104 |
| DeepSeek-V3 | Prefill AR | 1.75 GiB | CPO 128x400 | 2dfullmesh | 307.77 | 0.172 | 13.61x | 104 |
| DeepSeek-V3 | Prefill AR | 1.75 GiB | CPO 128x800 | 2dfullmesh | 164.27 | 0.092 | 25.50x | 104 |
| DeepSeek-V3 | Prefill PCP out AG | 896 MiB | O/E 18x400 | ring | 1970.82 | 2.200 | 1.00x | 0 |
| DeepSeek-V3 | Prefill PCP out AG | 896 MiB | CPO 32x200 | ring | 2225.32 | 2.484 | 0.89x | 351 |
| DeepSeek-V3 | Prefill PCP out AG | 896 MiB | CPO 32x400 | ring | 1120.27 | 1.250 | 1.76x | 351 |
| DeepSeek-V3 | Prefill PCP out AG | 896 MiB | CPO 32x800 | ring | 567.84 | 0.634 | 3.47x | 351 |
| DeepSeek-V3 | Prefill PCP out AG | 896 MiB | CPO 64x200 | 2dfullmesh | 3331.31 | 3.718 | 0.59x | 351 |
| DeepSeek-V3 | Prefill PCP out AG | 896 MiB | CPO 64x400 | 2dfullmesh | 1673.27 | 1.867 | 1.18x | 351 |
| DeepSeek-V3 | Prefill PCP out AG | 896 MiB | CPO 64x800 | 2dfullmesh | 843.87 | 0.942 | 2.34x | 351 |
| DeepSeek-V3 | Prefill PCP out AG | 896 MiB | CPO 128x200 | 2dfullmesh | 1673.27 | 1.867 | 1.18x | 351 |
| DeepSeek-V3 | Prefill PCP out AG | 896 MiB | CPO 128x400 | 2dfullmesh | 843.87 | 0.942 | 2.34x | 351 |
| DeepSeek-V3 | Prefill PCP out AG | 896 MiB | CPO 128x800 | 2dfullmesh | 426.27 | 0.476 | 4.62x | 351 |
| DeepSeek-V3 | Prefill PCP KV AG | 72 MiB | O/E 18x400 | ring | 172.44 | 2.395 | 1.00x | 0 |
| DeepSeek-V3 | Prefill PCP KV AG | 72 MiB | CPO 32x200 | ring | 193.59 | 2.689 | 0.89x | 32 |
| DeepSeek-V3 | Prefill PCP KV AG | 72 MiB | CPO 32x400 | ring | 104.42 | 1.450 | 1.65x | 32 |
| DeepSeek-V3 | Prefill PCP KV AG | 72 MiB | CPO 32x800 | ring | 59.89 | 0.832 | 2.88x | 32 |
| DeepSeek-V3 | Prefill PCP KV AG | 72 MiB | CPO 64x200 | 2dfullmesh | 282.91 | 3.929 | 0.61x | 32 |
| DeepSeek-V3 | Prefill PCP KV AG | 72 MiB | CPO 64x400 | 2dfullmesh | 149.08 | 2.071 | 1.16x | 32 |
| DeepSeek-V3 | Prefill PCP KV AG | 72 MiB | CPO 64x800 | 2dfullmesh | 82.15 | 1.141 | 2.10x | 32 |
| DeepSeek-V3 | Prefill PCP KV AG | 72 MiB | CPO 128x200 | 2dfullmesh | 149.08 | 2.071 | 1.16x | 32 |
| DeepSeek-V3 | Prefill PCP KV AG | 72 MiB | CPO 128x400 | 2dfullmesh | 82.15 | 1.141 | 2.10x | 32 |
| DeepSeek-V3 | Prefill PCP KV AG | 72 MiB | CPO 128x800 | 2dfullmesh | 48.49 | 0.673 | 3.56x | 32 |
| DeepSeek-V3 | Decode AR | 896 KiB | O/E 18x400 | ring | 21.30 | 24.343 | 1.00x | 0 |
| DeepSeek-V3 | Decode AR | 896 KiB | CPO 32x200 | ring | 22.34 | 25.526 | 0.95x | 0 |
| DeepSeek-V3 | Decode AR | 896 KiB | CPO 32x400 | ring | 19.41 | 22.183 | 1.10x | 0 |
| DeepSeek-V3 | Decode AR | 896 KiB | CPO 32x800 | ring | 17.98 | 20.554 | 1.18x | 0 |
| DeepSeek-V3 | Decode AR | 896 KiB | CPO 64x200 | 2dfullmesh | 17.99 | 20.555 | 1.18x | 0 |
| DeepSeek-V3 | Decode AR | 896 KiB | CPO 64x400 | 2dfullmesh | 16.66 | 19.035 | 1.28x | 0 |
| DeepSeek-V3 | Decode AR | 896 KiB | CPO 64x800 | 2dfullmesh | 15.98 | 18.267 | 1.33x | 0 |
| DeepSeek-V3 | Decode AR | 896 KiB | CPO 128x200 | 2dfullmesh | 16.66 | 19.035 | 1.28x | 0 |
| DeepSeek-V3 | Decode AR | 896 KiB | CPO 128x400 | 2dfullmesh | 15.98 | 18.267 | 1.33x | 0 |
| DeepSeek-V3 | Decode AR | 896 KiB | CPO 128x800 | 2dfullmesh | 15.65 | 17.883 | 1.36x | 0 |
| DeepSeek-V3 | Decode DCP query AG | 14 KiB | O/E 18x400 | ring | 15.36 | 1123.474 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP query AG | 14 KiB | CPO 32x200 | ring | 15.46 | 1131.154 | 0.99x | 0 |
| DeepSeek-V3 | Decode DCP query AG | 14 KiB | CPO 32x400 | ring | 15.42 | 1127.863 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP query AG | 14 KiB | CPO 32x800 | ring | 15.40 | 1126.766 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP query AG | 14 KiB | CPO 64x200 | 2dfullmesh | 15.49 | 1133.349 | 0.99x | 0 |
| DeepSeek-V3 | Decode DCP query AG | 14 KiB | CPO 64x400 | 2dfullmesh | 15.44 | 1128.960 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP query AG | 14 KiB | CPO 64x800 | 2dfullmesh | 15.42 | 1127.863 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP query AG | 14 KiB | CPO 128x200 | 2dfullmesh | 15.44 | 1128.960 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP query AG | 14 KiB | CPO 128x400 | 2dfullmesh | 15.42 | 1127.863 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP query AG | 14 KiB | CPO 128x800 | 2dfullmesh | 15.40 | 1126.766 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP LSE AG | 8 KiB | O/E 18x400 | ring | 15.33 | 1962.240 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP LSE AG | 8 KiB | CPO 32x200 | ring | 15.44 | 1975.680 | 0.99x | 0 |
| DeepSeek-V3 | Decode DCP LSE AG | 8 KiB | CPO 32x400 | ring | 15.40 | 1971.840 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP LSE AG | 8 KiB | CPO 32x800 | ring | 15.40 | 1971.840 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP LSE AG | 8 KiB | CPO 64x200 | 2dfullmesh | 15.45 | 1977.600 | 0.99x | 0 |
| DeepSeek-V3 | Decode DCP LSE AG | 8 KiB | CPO 64x400 | 2dfullmesh | 15.42 | 1973.760 | 0.99x | 0 |
| DeepSeek-V3 | Decode DCP LSE AG | 8 KiB | CPO 64x800 | 2dfullmesh | 15.40 | 1971.840 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP LSE AG | 8 KiB | CPO 128x200 | 2dfullmesh | 15.42 | 1973.760 | 0.99x | 0 |
| DeepSeek-V3 | Decode DCP LSE AG | 8 KiB | CPO 128x400 | 2dfullmesh | 15.40 | 1971.840 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP LSE AG | 8 KiB | CPO 128x800 | 2dfullmesh | 15.39 | 1969.920 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP out collective | 224 KiB | O/E 18x400 | ring | 15.81 | 72.274 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP out collective | 224 KiB | CPO 32x200 | ring | 15.97 | 73.029 | 0.99x | 0 |
| DeepSeek-V3 | Decode DCP out collective | 224 KiB | CPO 32x400 | ring | 15.68 | 71.657 | 1.01x | 0 |
| DeepSeek-V3 | Decode DCP out collective | 224 KiB | CPO 32x800 | ring | 15.54 | 71.040 | 1.02x | 0 |
| DeepSeek-V3 | Decode DCP out collective | 224 KiB | CPO 64x200 | 2dfullmesh | 16.26 | 74.331 | 0.97x | 0 |
| DeepSeek-V3 | Decode DCP out collective | 224 KiB | CPO 64x400 | 2dfullmesh | 15.82 | 72.343 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP out collective | 224 KiB | CPO 64x800 | 2dfullmesh | 15.60 | 71.314 | 1.01x | 0 |
| DeepSeek-V3 | Decode DCP out collective | 224 KiB | CPO 128x200 | 2dfullmesh | 15.82 | 72.343 | 1.00x | 0 |
| DeepSeek-V3 | Decode DCP out collective | 224 KiB | CPO 128x400 | 2dfullmesh | 15.60 | 71.314 | 1.01x | 0 |
| DeepSeek-V3 | Decode DCP out collective | 224 KiB | CPO 128x800 | 2dfullmesh | 15.49 | 70.834 | 1.02x | 0 |
| DeepSeek-V3 | Decode EP A2A | 28 KiB | O/E 18x400 | ring | 21.14 | 773.266 | 1.00x | 0 |
| DeepSeek-V3 | Decode EP A2A | 28 KiB | CPO 32x200 | ring | 22.97 | 839.936 | 0.92x | 2 |
| DeepSeek-V3 | Decode EP A2A | 28 KiB | CPO 32x400 | ring | 22.20 | 811.739 | 0.95x | 2 |
| DeepSeek-V3 | Decode EP A2A | 28 KiB | CPO 32x800 | ring | 21.94 | 802.341 | 0.96x | 2 |
| DeepSeek-V3 | Decode EP A2A | 28 KiB | CPO 64x200 | 2dfullmesh | 15.18 | 555.045 | 1.39x | 0 |
| DeepSeek-V3 | Decode EP A2A | 28 KiB | CPO 64x400 | 2dfullmesh | 15.13 | 553.399 | 1.40x | 0 |
| DeepSeek-V3 | Decode EP A2A | 28 KiB | CPO 64x800 | 2dfullmesh | 15.11 | 552.411 | 1.40x | 0 |
| DeepSeek-V3 | Decode EP A2A | 28 KiB | CPO 128x200 | 2dfullmesh | 15.13 | 553.399 | 1.40x | 0 |
| DeepSeek-V3 | Decode EP A2A | 28 KiB | CPO 128x400 | 2dfullmesh | 15.11 | 552.411 | 1.40x | 0 |
| DeepSeek-V3 | Decode EP A2A | 28 KiB | CPO 128x800 | 2dfullmesh | 15.09 | 551.753 | 1.40x | 0 |
| DeepSeek-V3 | Decode EP combine A2A | 28 KiB | O/E 18x400 | ring | 21.14 | 773.266 | 1.00x | 0 |
| DeepSeek-V3 | Decode EP combine A2A | 28 KiB | CPO 32x200 | ring | 22.97 | 839.936 | 0.92x | 2 |
| DeepSeek-V3 | Decode EP combine A2A | 28 KiB | CPO 32x400 | ring | 22.20 | 811.739 | 0.95x | 2 |
| DeepSeek-V3 | Decode EP combine A2A | 28 KiB | CPO 32x800 | ring | 21.94 | 802.341 | 0.96x | 2 |
| DeepSeek-V3 | Decode EP combine A2A | 28 KiB | CPO 64x200 | 2dfullmesh | 15.18 | 555.045 | 1.39x | 0 |
| DeepSeek-V3 | Decode EP combine A2A | 28 KiB | CPO 64x400 | 2dfullmesh | 15.13 | 553.399 | 1.40x | 0 |
| DeepSeek-V3 | Decode EP combine A2A | 28 KiB | CPO 64x800 | 2dfullmesh | 15.11 | 552.411 | 1.40x | 0 |
| DeepSeek-V3 | Decode EP combine A2A | 28 KiB | CPO 128x200 | 2dfullmesh | 15.13 | 553.399 | 1.40x | 0 |
| DeepSeek-V3 | Decode EP combine A2A | 28 KiB | CPO 128x400 | 2dfullmesh | 15.11 | 552.411 | 1.40x | 0 |
| DeepSeek-V3 | Decode EP combine A2A | 28 KiB | CPO 128x800 | 2dfullmesh | 15.09 | 551.753 | 1.40x | 0 |
| GLM-5.2 | Prefill AR | 1.5 GiB | O/E 18x400 | ring | 3593.11 | 2.339 | 1.00x | 0 |
| GLM-5.2 | Prefill AR | 1.5 GiB | CPO 32x200 | ring | 4054.91 | 2.640 | 0.89x | 81 |
| GLM-5.2 | Prefill AR | 1.5 GiB | CPO 32x400 | ring | 2037.38 | 1.326 | 1.76x | 81 |
| GLM-5.2 | Prefill AR | 1.5 GiB | CPO 32x800 | ring | 1028.61 | 0.670 | 3.49x | 81 |
| GLM-5.2 | Prefill AR | 1.5 GiB | CPO 64x200 | 2dfullmesh | 1028.61 | 0.670 | 3.49x | 81 |
| GLM-5.2 | Prefill AR | 1.5 GiB | CPO 64x400 | 2dfullmesh | 524.23 | 0.341 | 6.85x | 81 |
| GLM-5.2 | Prefill AR | 1.5 GiB | CPO 64x800 | 2dfullmesh | 265.99 | 0.173 | 13.51x | 81 |
| GLM-5.2 | Prefill AR | 1.5 GiB | CPO 128x200 | 2dfullmesh | 524.23 | 0.341 | 6.85x | 81 |
| GLM-5.2 | Prefill AR | 1.5 GiB | CPO 128x400 | 2dfullmesh | 265.99 | 0.173 | 13.51x | 81 |
| GLM-5.2 | Prefill AR | 1.5 GiB | CPO 128x800 | 2dfullmesh | 144.84 | 0.094 | 24.81x | 81 |
| GLM-5.2 | Prefill PCP out AG | 768 MiB | O/E 18x400 | ring | 1691.46 | 2.202 | 1.00x | 0 |
| GLM-5.2 | Prefill PCP out AG | 768 MiB | CPO 32x200 | ring | 1909.84 | 2.487 | 0.89x | 302 |
| GLM-5.2 | Prefill PCP out AG | 768 MiB | CPO 32x400 | ring | 962.58 | 1.253 | 1.76x | 302 |
| GLM-5.2 | Prefill PCP out AG | 768 MiB | CPO 32x800 | ring | 488.95 | 0.637 | 3.46x | 302 |
| GLM-5.2 | Prefill PCP out AG | 768 MiB | CPO 64x200 | 2dfullmesh | 2858.06 | 3.721 | 0.59x | 302 |
| GLM-5.2 | Prefill PCP out AG | 768 MiB | CPO 64x400 | 2dfullmesh | 1436.67 | 1.871 | 1.18x | 302 |
| GLM-5.2 | Prefill PCP out AG | 768 MiB | CPO 64x800 | 2dfullmesh | 725.78 | 0.945 | 2.33x | 302 |
| GLM-5.2 | Prefill PCP out AG | 768 MiB | CPO 128x200 | 2dfullmesh | 1436.67 | 1.871 | 1.18x | 302 |
| GLM-5.2 | Prefill PCP out AG | 768 MiB | CPO 128x400 | 2dfullmesh | 725.78 | 0.945 | 2.33x | 302 |
| GLM-5.2 | Prefill PCP out AG | 768 MiB | CPO 128x800 | 2dfullmesh | 367.66 | 0.479 | 4.60x | 302 |
| GLM-5.2 | Prefill PCP KV AG | 72 MiB | O/E 18x400 | ring | 172.44 | 2.395 | 1.00x | 0 |
| GLM-5.2 | Prefill PCP KV AG | 72 MiB | CPO 32x200 | ring | 193.59 | 2.689 | 0.89x | 32 |
| GLM-5.2 | Prefill PCP KV AG | 72 MiB | CPO 32x400 | ring | 104.42 | 1.450 | 1.65x | 32 |
| GLM-5.2 | Prefill PCP KV AG | 72 MiB | CPO 32x800 | ring | 59.89 | 0.832 | 2.88x | 32 |
| GLM-5.2 | Prefill PCP KV AG | 72 MiB | CPO 64x200 | 2dfullmesh | 282.91 | 3.929 | 0.61x | 32 |
| GLM-5.2 | Prefill PCP KV AG | 72 MiB | CPO 64x400 | 2dfullmesh | 149.08 | 2.071 | 1.16x | 32 |
| GLM-5.2 | Prefill PCP KV AG | 72 MiB | CPO 64x800 | 2dfullmesh | 82.15 | 1.141 | 2.10x | 32 |
| GLM-5.2 | Prefill PCP KV AG | 72 MiB | CPO 128x200 | 2dfullmesh | 149.08 | 2.071 | 1.16x | 32 |
| GLM-5.2 | Prefill PCP KV AG | 72 MiB | CPO 128x400 | 2dfullmesh | 82.15 | 1.141 | 2.10x | 32 |
| GLM-5.2 | Prefill PCP KV AG | 72 MiB | CPO 128x800 | 2dfullmesh | 48.49 | 0.673 | 3.56x | 32 |
| GLM-5.2 | Decode AR | 768 KiB | O/E 18x400 | ring | 20.55 | 27.400 | 1.00x | 0 |
| GLM-5.2 | Decode AR | 768 KiB | CPO 32x200 | ring | 21.51 | 28.680 | 0.96x | 0 |
| GLM-5.2 | Decode AR | 768 KiB | CPO 32x400 | ring | 19.04 | 25.380 | 1.08x | 0 |
| GLM-5.2 | Decode AR | 768 KiB | CPO 32x800 | ring | 17.76 | 23.680 | 1.16x | 0 |
| GLM-5.2 | Decode AR | 768 KiB | CPO 64x200 | 2dfullmesh | 17.61 | 23.477 | 1.17x | 0 |
| GLM-5.2 | Decode AR | 768 KiB | CPO 64x400 | 2dfullmesh | 16.46 | 21.947 | 1.25x | 0 |
| GLM-5.2 | Decode AR | 768 KiB | CPO 64x800 | 2dfullmesh | 15.89 | 21.181 | 1.29x | 0 |
| GLM-5.2 | Decode AR | 768 KiB | CPO 128x200 | 2dfullmesh | 16.46 | 21.947 | 1.25x | 0 |
| GLM-5.2 | Decode AR | 768 KiB | CPO 128x400 | 2dfullmesh | 15.89 | 21.181 | 1.29x | 0 |
| GLM-5.2 | Decode AR | 768 KiB | CPO 128x800 | 2dfullmesh | 15.61 | 20.808 | 1.32x | 0 |
| GLM-5.2 | Decode DCP query AG | 12 KiB | O/E 18x400 | ring | 15.36 | 1310.720 | 1.00x | 0 |
| GLM-5.2 | Decode DCP query AG | 12 KiB | CPO 32x200 | ring | 15.45 | 1318.400 | 0.99x | 0 |
| GLM-5.2 | Decode DCP query AG | 12 KiB | CPO 32x400 | ring | 15.42 | 1315.840 | 1.00x | 0 |
| GLM-5.2 | Decode DCP query AG | 12 KiB | CPO 32x800 | ring | 15.40 | 1314.560 | 1.00x | 0 |
| GLM-5.2 | Decode DCP query AG | 12 KiB | CPO 64x200 | 2dfullmesh | 15.48 | 1320.960 | 0.99x | 0 |
| GLM-5.2 | Decode DCP query AG | 12 KiB | CPO 64x400 | 2dfullmesh | 15.44 | 1317.120 | 1.00x | 0 |
| GLM-5.2 | Decode DCP query AG | 12 KiB | CPO 64x800 | 2dfullmesh | 15.40 | 1314.560 | 1.00x | 0 |
| GLM-5.2 | Decode DCP query AG | 12 KiB | CPO 128x200 | 2dfullmesh | 15.44 | 1317.120 | 1.00x | 0 |
| GLM-5.2 | Decode DCP query AG | 12 KiB | CPO 128x400 | 2dfullmesh | 15.40 | 1314.560 | 1.00x | 0 |
| GLM-5.2 | Decode DCP query AG | 12 KiB | CPO 128x800 | 2dfullmesh | 15.40 | 1314.560 | 1.00x | 0 |
| GLM-5.2 | Decode DCP LSE AG | 4 KiB | O/E 18x400 | ring | 15.31 | 3920.640 | 1.00x | 0 |
| GLM-5.2 | Decode DCP LSE AG | 4 KiB | CPO 32x200 | ring | 15.40 | 3943.680 | 0.99x | 0 |
| GLM-5.2 | Decode DCP LSE AG | 4 KiB | CPO 32x400 | ring | 15.40 | 3943.680 | 0.99x | 0 |
| GLM-5.2 | Decode DCP LSE AG | 4 KiB | CPO 32x800 | ring | 15.39 | 3939.840 | 1.00x | 0 |
| GLM-5.2 | Decode DCP LSE AG | 4 KiB | CPO 64x200 | 2dfullmesh | 15.42 | 3947.520 | 0.99x | 0 |
| GLM-5.2 | Decode DCP LSE AG | 4 KiB | CPO 64x400 | 2dfullmesh | 15.40 | 3943.680 | 0.99x | 0 |
| GLM-5.2 | Decode DCP LSE AG | 4 KiB | CPO 64x800 | 2dfullmesh | 15.40 | 3943.680 | 0.99x | 0 |
| GLM-5.2 | Decode DCP LSE AG | 4 KiB | CPO 128x200 | 2dfullmesh | 15.40 | 3943.680 | 0.99x | 0 |
| GLM-5.2 | Decode DCP LSE AG | 4 KiB | CPO 128x400 | 2dfullmesh | 15.40 | 3943.680 | 0.99x | 0 |
| GLM-5.2 | Decode DCP LSE AG | 4 KiB | CPO 128x800 | 2dfullmesh | 15.39 | 3939.840 | 1.00x | 0 |
| GLM-5.2 | Decode DCP out collective | 192 KiB | O/E 18x400 | ring | 15.73 | 83.920 | 1.00x | 0 |
| GLM-5.2 | Decode DCP out collective | 192 KiB | CPO 32x200 | ring | 15.88 | 84.720 | 0.99x | 0 |
| GLM-5.2 | Decode DCP out collective | 192 KiB | CPO 32x400 | ring | 15.64 | 83.440 | 1.01x | 0 |
| GLM-5.2 | Decode DCP out collective | 192 KiB | CPO 32x800 | ring | 15.51 | 82.720 | 1.01x | 0 |
| GLM-5.2 | Decode DCP out collective | 192 KiB | CPO 64x200 | 2dfullmesh | 16.14 | 86.080 | 0.97x | 0 |
| GLM-5.2 | Decode DCP out collective | 192 KiB | CPO 64x400 | 2dfullmesh | 15.77 | 84.080 | 1.00x | 0 |
| GLM-5.2 | Decode DCP out collective | 192 KiB | CPO 64x800 | 2dfullmesh | 15.57 | 83.040 | 1.01x | 0 |
| GLM-5.2 | Decode DCP out collective | 192 KiB | CPO 128x200 | 2dfullmesh | 15.77 | 84.080 | 1.00x | 0 |
| GLM-5.2 | Decode DCP out collective | 192 KiB | CPO 128x400 | 2dfullmesh | 15.57 | 83.040 | 1.01x | 0 |
| GLM-5.2 | Decode DCP out collective | 192 KiB | CPO 128x800 | 2dfullmesh | 15.48 | 82.560 | 1.02x | 0 |
| GLM-5.2 | Decode EP A2A | 24 KiB | O/E 18x400 | ring | 21.14 | 902.144 | 1.00x | 0 |
| GLM-5.2 | Decode EP A2A | 24 KiB | CPO 32x200 | ring | 22.71 | 968.960 | 0.93x | 2 |
| GLM-5.2 | Decode EP A2A | 24 KiB | CPO 32x400 | ring | 22.20 | 947.029 | 0.95x | 2 |
| GLM-5.2 | Decode EP A2A | 24 KiB | CPO 32x800 | ring | 21.94 | 936.064 | 0.96x | 2 |
| GLM-5.2 | Decode EP A2A | 24 KiB | CPO 64x200 | 2dfullmesh | 15.17 | 647.168 | 1.39x | 0 |
| GLM-5.2 | Decode EP A2A | 24 KiB | CPO 64x400 | 2dfullmesh | 15.12 | 645.248 | 1.40x | 0 |
| GLM-5.2 | Decode EP A2A | 24 KiB | CPO 64x800 | 2dfullmesh | 15.10 | 644.096 | 1.40x | 0 |
| GLM-5.2 | Decode EP A2A | 24 KiB | CPO 128x200 | 2dfullmesh | 15.12 | 645.248 | 1.40x | 0 |
| GLM-5.2 | Decode EP A2A | 24 KiB | CPO 128x400 | 2dfullmesh | 15.10 | 644.096 | 1.40x | 0 |
| GLM-5.2 | Decode EP A2A | 24 KiB | CPO 128x800 | 2dfullmesh | 15.09 | 643.712 | 1.40x | 0 |
| GLM-5.2 | Decode EP combine A2A | 24 KiB | O/E 18x400 | ring | 21.14 | 902.144 | 1.00x | 0 |
| GLM-5.2 | Decode EP combine A2A | 24 KiB | CPO 32x200 | ring | 22.71 | 968.960 | 0.93x | 2 |
| GLM-5.2 | Decode EP combine A2A | 24 KiB | CPO 32x400 | ring | 22.20 | 947.029 | 0.95x | 2 |
| GLM-5.2 | Decode EP combine A2A | 24 KiB | CPO 32x800 | ring | 21.94 | 936.064 | 0.96x | 2 |
| GLM-5.2 | Decode EP combine A2A | 24 KiB | CPO 64x200 | 2dfullmesh | 15.17 | 647.168 | 1.39x | 0 |
| GLM-5.2 | Decode EP combine A2A | 24 KiB | CPO 64x400 | 2dfullmesh | 15.12 | 645.248 | 1.40x | 0 |
| GLM-5.2 | Decode EP combine A2A | 24 KiB | CPO 64x800 | 2dfullmesh | 15.10 | 644.096 | 1.40x | 0 |
| GLM-5.2 | Decode EP combine A2A | 24 KiB | CPO 128x200 | 2dfullmesh | 15.12 | 645.248 | 1.40x | 0 |
| GLM-5.2 | Decode EP combine A2A | 24 KiB | CPO 128x400 | 2dfullmesh | 15.10 | 644.096 | 1.40x | 0 |
| GLM-5.2 | Decode EP combine A2A | 24 KiB | CPO 128x800 | 2dfullmesh | 15.09 | 643.712 | 1.40x | 0 |
| Qwen3-235B | Prefill AR | 1 GiB | O/E 18x400 | ring | 2400.41 | 2.344 | 1.00x | 0 |
| Qwen3-235B | Prefill AR | 1 GiB | CPO 32x200 | ring | 2709.16 | 2.646 | 0.89x | 56 |
| Qwen3-235B | Prefill AR | 1 GiB | CPO 32x400 | ring | 1363.71 | 1.332 | 1.76x | 56 |
| Qwen3-235B | Prefill AR | 1 GiB | CPO 32x800 | ring | 690.98 | 0.675 | 3.47x | 56 |
| Qwen3-235B | Prefill AR | 1 GiB | CPO 64x200 | ring | 1363.71 | 1.332 | 1.76x | 56 |
| Qwen3-235B | Prefill AR | 1 GiB | CPO 64x400 | ring | 690.98 | 0.675 | 3.47x | 56 |
| Qwen3-235B | Prefill AR | 1 GiB | CPO 64x800 | ring | 354.61 | 0.346 | 6.77x | 56 |
| Qwen3-235B | Prefill AR | 1 GiB | CPO 128x200 | ring | 690.98 | 0.675 | 3.47x | 56 |
| Qwen3-235B | Prefill AR | 1 GiB | CPO 128x400 | ring | 354.61 | 0.346 | 6.77x | 56 |
| Qwen3-235B | Prefill AR | 1 GiB | CPO 128x800 | ring | 182.99 | 0.179 | 13.12x | 56 |
| Qwen3-235B | Prefill PCP out AG | 512 MiB | O/E 18x400 | ring | 1132.74 | 2.212 | 1.00x | 0 |
| Qwen3-235B | Prefill PCP out AG | 512 MiB | CPO 32x200 | ring | 1288.15 | 2.516 | 0.88x | 221 |
| Qwen3-235B | Prefill PCP out AG | 512 MiB | CPO 32x400 | ring | 652.05 | 1.274 | 1.74x | 221 |
| Qwen3-235B | Prefill PCP out AG | 512 MiB | CPO 32x800 | ring | 331.37 | 0.647 | 3.42x | 221 |
| Qwen3-235B | Prefill PCP out AG | 512 MiB | CPO 64x200 | ring | 652.05 | 1.274 | 1.74x | 221 |
| Qwen3-235B | Prefill PCP out AG | 512 MiB | CPO 64x400 | ring | 331.37 | 0.647 | 3.42x | 221 |
| Qwen3-235B | Prefill PCP out AG | 512 MiB | CPO 64x800 | ring | 173.33 | 0.339 | 6.54x | 221 |
| Qwen3-235B | Prefill PCP out AG | 512 MiB | CPO 128x200 | ring | 331.37 | 0.647 | 3.42x | 221 |
| Qwen3-235B | Prefill PCP out AG | 512 MiB | CPO 128x400 | ring | 173.33 | 0.339 | 6.54x | 221 |
| Qwen3-235B | Prefill PCP out AG | 512 MiB | CPO 128x800 | ring | 92.94 | 0.182 | 12.19x | 221 |
| Qwen3-235B | Prefill PCP KV AG | 128 MiB | O/E 18x400 | ring | 294.66 | 2.302 | 1.00x | 0 |
| Qwen3-235B | Prefill PCP KV AG | 128 MiB | CPO 32x200 | ring | 332.19 | 2.595 | 0.89x | 55 |
| Qwen3-235B | Prefill PCP KV AG | 128 MiB | CPO 32x400 | ring | 173.55 | 1.356 | 1.70x | 55 |
| Qwen3-235B | Prefill PCP KV AG | 128 MiB | CPO 32x800 | ring | 96.98 | 0.758 | 3.04x | 55 |
| Qwen3-235B | Prefill PCP KV AG | 128 MiB | CPO 64x200 | ring | 173.55 | 1.356 | 1.70x | 55 |
| Qwen3-235B | Prefill PCP KV AG | 128 MiB | CPO 64x400 | ring | 96.98 | 0.758 | 3.04x | 55 |
| Qwen3-235B | Prefill PCP KV AG | 128 MiB | CPO 64x800 | ring | 56.69 | 0.443 | 5.20x | 55 |
| Qwen3-235B | Prefill PCP KV AG | 128 MiB | CPO 128x200 | ring | 96.98 | 0.758 | 3.04x | 55 |
| Qwen3-235B | Prefill PCP KV AG | 128 MiB | CPO 128x400 | ring | 56.69 | 0.443 | 5.20x | 55 |
| Qwen3-235B | Prefill PCP KV AG | 128 MiB | CPO 128x800 | ring | 35.32 | 0.276 | 8.34x | 55 |
| Qwen3-235B | Decode AR | 16 KiB | O/E 18x400 | ring | 16.35 | 1046.400 | 1.00x | 0 |
| Qwen3-235B | Decode AR | 16 KiB | CPO 32x200 | ring | 16.79 | 1074.240 | 0.97x | 0 |
| Qwen3-235B | Decode AR | 16 KiB | CPO 32x400 | ring | 16.65 | 1065.408 | 0.98x | 0 |
| Qwen3-235B | Decode AR | 16 KiB | CPO 32x800 | ring | 16.65 | 1065.408 | 0.98x | 0 |
| Qwen3-235B | Decode AR | 16 KiB | CPO 64x200 | ring | 16.65 | 1065.408 | 0.98x | 0 |
| Qwen3-235B | Decode AR | 16 KiB | CPO 64x400 | ring | 16.65 | 1065.408 | 0.98x | 0 |
| Qwen3-235B | Decode AR | 16 KiB | CPO 64x800 | ring | 16.59 | 1061.504 | 0.99x | 0 |
| Qwen3-235B | Decode AR | 16 KiB | CPO 128x200 | ring | 16.65 | 1065.408 | 0.98x | 0 |
| Qwen3-235B | Decode AR | 16 KiB | CPO 128x400 | ring | 16.59 | 1061.504 | 0.99x | 0 |
| Qwen3-235B | Decode AR | 16 KiB | CPO 128x800 | ring | 16.59 | 1061.504 | 0.99x | 0 |
| Qwen3-235B | Decode DCP query AG | 256 B | O/E 18x400 | ring | 15.01 | 61468.672 | 1.00x | 0 |
| Qwen3-235B | Decode DCP query AG | 256 B | CPO 32x200 | ring | 15.03 | 61546.496 | 1.00x | 0 |
| Qwen3-235B | Decode DCP query AG | 256 B | CPO 32x400 | ring | 15.03 | 61542.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP query AG | 256 B | CPO 32x800 | ring | 15.03 | 61542.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP query AG | 256 B | CPO 64x200 | ring | 15.03 | 61542.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP query AG | 256 B | CPO 64x400 | ring | 15.03 | 61542.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP query AG | 256 B | CPO 64x800 | ring | 15.03 | 61542.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP query AG | 256 B | CPO 128x200 | ring | 15.03 | 61542.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP query AG | 256 B | CPO 128x400 | ring | 15.03 | 61542.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP query AG | 256 B | CPO 128x800 | ring | 15.03 | 61542.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP LSE AG | 16 B | O/E 18x400 | ring | 15.01 | 983433.216 | 1.00x | 0 |
| Qwen3-235B | Decode DCP LSE AG | 16 B | CPO 32x200 | ring | 15.03 | 984678.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP LSE AG | 16 B | CPO 32x400 | ring | 15.03 | 984678.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP LSE AG | 16 B | CPO 32x800 | ring | 15.03 | 984678.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP LSE AG | 16 B | CPO 64x200 | ring | 15.03 | 984678.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP LSE AG | 16 B | CPO 64x400 | ring | 15.03 | 984678.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP LSE AG | 16 B | CPO 64x800 | ring | 15.03 | 984678.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP LSE AG | 16 B | CPO 128x200 | ring | 15.03 | 984678.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP LSE AG | 16 B | CPO 128x400 | ring | 15.03 | 984678.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP LSE AG | 16 B | CPO 128x800 | ring | 15.03 | 984678.400 | 1.00x | 0 |
| Qwen3-235B | Decode DCP out collective | 512 B | O/E 18x400 | ring | 15.01 | 30734.336 | 1.00x | 0 |
| Qwen3-235B | Decode DCP out collective | 512 B | CPO 32x200 | ring | 15.03 | 30773.248 | 1.00x | 0 |
| Qwen3-235B | Decode DCP out collective | 512 B | CPO 32x400 | ring | 15.03 | 30773.248 | 1.00x | 0 |
| Qwen3-235B | Decode DCP out collective | 512 B | CPO 32x800 | ring | 15.03 | 30771.200 | 1.00x | 0 |
| Qwen3-235B | Decode DCP out collective | 512 B | CPO 64x200 | ring | 15.03 | 30773.248 | 1.00x | 0 |
| Qwen3-235B | Decode DCP out collective | 512 B | CPO 64x400 | ring | 15.03 | 30771.200 | 1.00x | 0 |
| Qwen3-235B | Decode DCP out collective | 512 B | CPO 64x800 | ring | 15.03 | 30771.200 | 1.00x | 0 |
| Qwen3-235B | Decode DCP out collective | 512 B | CPO 128x200 | ring | 15.03 | 30771.200 | 1.00x | 0 |
| Qwen3-235B | Decode DCP out collective | 512 B | CPO 128x400 | ring | 15.03 | 30771.200 | 1.00x | 0 |
| Qwen3-235B | Decode DCP out collective | 512 B | CPO 128x800 | ring | 15.03 | 30771.200 | 1.00x | 0 |
| Qwen3-235B | Decode EP A2A | 512 B | O/E 18x400 | ring | 20.12 | 41205.760 | 1.00x | 0 |
| Qwen3-235B | Decode EP A2A | 512 B | CPO 32x200 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP A2A | 512 B | CPO 32x400 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP A2A | 512 B | CPO 32x800 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP A2A | 512 B | CPO 64x200 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP A2A | 512 B | CPO 64x400 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP A2A | 512 B | CPO 64x800 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP A2A | 512 B | CPO 128x200 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP A2A | 512 B | CPO 128x400 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP A2A | 512 B | CPO 128x800 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP combine A2A | 512 B | O/E 18x400 | ring | 20.12 | 41205.760 | 1.00x | 0 |
| Qwen3-235B | Decode EP combine A2A | 512 B | CPO 32x200 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP combine A2A | 512 B | CPO 32x400 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP combine A2A | 512 B | CPO 32x800 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP combine A2A | 512 B | CPO 64x200 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP combine A2A | 512 B | CPO 64x400 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP combine A2A | 512 B | CPO 64x800 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP combine A2A | 512 B | CPO 128x200 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP combine A2A | 512 B | CPO 128x400 | ring | 21.66 | 44351.488 | 0.93x | 0 |
| Qwen3-235B | Decode EP combine A2A | 512 B | CPO 128x800 | ring | 21.66 | 44351.488 | 0.93x | 0 |
