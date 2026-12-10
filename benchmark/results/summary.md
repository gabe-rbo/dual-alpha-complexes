# Benchmark summary

Hardware: Apple M1, 8 cores, 8.0 GB; macOS-27.2.1-arm64-arm-64bit; torch 2.14.1 (4 threads); Maple 2026.2, APPLE ARM64 MACOS, Nov 26 2026, Build ID 2058535n; repo commit b26ca7f.

Seconds = best of R repetitions after warm-up, construction only. `timeout` = exceeded 600 s; `skipped` = not run because the same path timed out at a smaller N of that family; speedups are Maple time / path time (`>` = Maple timed out).

| case | N | m | max dim | sizes | Maple s | Py CPU s | Py MPS s | Lean s | CPU/Maple | MPS/Maple | Lean/Maple | match | 2r margin |
|---|--:|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|---|--:|
| paper 4.2: cube [-1,1]^10, r=1 | 100 | 10 | 3 | [100, 640, 518, 134] | 0.088 | 0.0299 | 0.0332 | 0.0277 | 2.9x | 2.6x | 3.2x | all identical | 7.0e-05 |
| paper 4.2: cube [-1,1]^10, r=1 | 200 | 10 | 3 | [200, 2580, 4445, 3016] | 0.751 | 0.118 | 0.113 | 0.118 | 6.4x | 6.6x | 6.3x | all identical | 1.4e-05 |
| paper 4.2: cube [-1,1]^10, r=1 | 400 | 10 | 3 | [400, 11372, 42508, 55776] | 9.07 | 1.17 | 1.17 | 1.5 | 7.7x | 7.7x | 6.1x | MISMATCH: python-cpu, python-mps, lean | 9.8e-07 |
| circle S1 (R^2) | 50 | 2 | 2 | [50, 42, 0] | 0.005 | 0.00297 | 0.00522 | 0.00157 | 1.7x | 1.0x | 3.2x | all identical | 1.4e-04 |
| circle S1 (R^2) | 100 | 2 | 2 | [100, 89, 0] | 0.013 | 0.00683 | 0.0104 | 0.00364 | 1.9x | 1.3x | 3.6x | all identical | 1.8e-03 |
| circle S1 (R^2) | 200 | 2 | 2 | [200, 179, 0] | 0.024 | 0.00849 | 0.0115 | 0.00478 | 2.8x | 2.1x | 5.0x | all identical | 3.6e-03 |
| circle S1 (R^2) | 400 | 2 | 2 | [400, 357, 0] | 0.038 | 0.0126 | 0.0183 | 0.00701 | 3.0x | 2.1x | 5.4x | all identical | 2.0e-04 |
| circle S1 (R^2) | 800 | 2 | 2 | [800, 727, 0] | 0.092 | 0.0266 | 0.0323 | 0.0183 | 3.5x | 2.8x | 5.0x | all identical | 1.6e-04 |
| sphere S2 (R^3) | 50 | 3 | 3 | [50, 125, 71, 0] | 0.014 | 0.00951 | 0.0122 | 0.00461 | 1.5x | 1.1x | 3.0x | all identical | 7.4e-04 |
| sphere S2 (R^3) | 100 | 3 | 3 | [100, 223, 112, 0] | 0.024 | 0.0101 | 0.0121 | 0.00598 | 2.4x | 2.0x | 4.0x | all identical | 1.4e-04 |
| sphere S2 (R^3) | 200 | 3 | 3 | [200, 484, 263, 0] | 0.052 | 0.0185 | 0.0229 | 0.0104 | 2.8x | 2.3x | 5.0x | all identical | 6.9e-04 |
| sphere S2 (R^3) | 400 | 3 | 3 | [400, 969, 515, 0] | 0.104 | 0.0303 | 0.056 | 0.0164 | 3.4x | 1.9x | 6.3x | all identical | 6.2e-06 |
| sphere S2 (R^3) | 800 | 3 | 3 | [800, 2015, 1112, 0] | 0.245 | 0.127 | 0.0677 | 0.0308 | 1.9x | 3.6x | 8.0x | all identical | 1.2e-05 |
| torus (R^3) | 50 | 3 | 3 | [50, 193, 230, 87] | 0.028 | 0.0221 | 0.0243 | 0.00734 | 1.3x | 1.2x | 3.8x | all identical | 2.2e-04 |
| torus (R^3) | 100 | 3 | 3 | [100, 259, 185, 32] | 0.03 | 0.0212 | 0.024 | 0.00668 | 1.4x | 1.3x | 4.5x | all identical | 4.9e-04 |
| torus (R^3) | 200 | 3 | 3 | [200, 606, 444, 70] | 0.065 | 0.0288 | 0.0309 | 0.013 | 2.3x | 2.1x | 5.0x | all identical | 7.0e-04 |
| torus (R^3) | 400 | 3 | 3 | [400, 1066, 695, 68] | 0.109 | 0.0334 | 0.045 | 0.0179 | 3.3x | 2.4x | 6.1x | all identical | 1.2e-04 |
| torus (R^3) | 800 | 3 | 3 | [800, 2091, 1257, 73] | 0.224 | 0.0548 | 0.0573 | 0.0311 | 4.1x | 3.9x | 7.2x | all identical | 3.0e-04 |
| S3 (R^4) | 50 | 4 | 3 | [50, 256, 329, 128] | 0.039 | 0.018 | 0.022 | 0.01 | 2.2x | 1.8x | 3.9x | all identical | 8.2e-04 |
| S3 (R^4) | 100 | 4 | 3 | [100, 562, 764, 301] | 0.083 | 0.0271 | 0.03 | 0.016 | 3.1x | 2.8x | 5.2x | all identical | 8.0e-05 |
| S3 (R^4) | 200 | 4 | 3 | [200, 1068, 1332, 479] | 0.144 | 0.0372 | 0.0393 | 0.033 | 3.9x | 3.7x | 4.4x | all identical | 1.8e-04 |
| S3 (R^4) | 400 | 4 | 3 | [400, 2257, 2964, 1130] | 0.329 | 0.0631 | 0.0731 | 0.0422 | 5.2x | 4.5x | 7.8x | all identical | 6.5e-05 |
| S3 (R^4) | 800 | 4 | 3 | [800, 4432, 5616, 2070] | 0.673 | 0.106 | 0.11 | 0.0771 | 6.3x | 6.1x | 8.7x | all identical | 5.7e-05 |
| blobs d=2 | 50 | 2 | 2 | [50, 112, 64] | 0.014 | 0.0111 | 0.0146 | 0.00367 | 1.3x | 1.0x | 3.8x | all identical | 7.4e-04 |
| blobs d=2 | 100 | 2 | 2 | [100, 238, 136] | 0.03 | 0.0166 | 0.0208 | 0.00521 | 1.8x | 1.4x | 5.8x | all identical | 2.9e-04 |
| blobs d=2 | 200 | 2 | 2 | [200, 486, 287] | 0.054 | 0.0297 | 0.0317 | 0.00918 | 1.8x | 1.7x | 5.9x | all identical | 4.0e-06 |
| blobs d=2 | 400 | 2 | 2 | [400, 962, 574] | 0.109 | 0.0342 | 0.0383 | 0.0142 | 3.2x | 2.8x | 7.7x | all identical | 2.1e-05 |
| blobs d=2 | 800 | 2 | 2 | [800, 1969, 1159] | 0.245 | 0.0722 | 0.0646 | 0.027 | 3.4x | 3.8x | 9.1x | all identical | 1.5e-05 |
| blobs d=3 | 50 | 3 | 3 | [50, 180, 216, 84] | 0.025 | 0.0194 | 0.0197 | 0.00677 | 1.3x | 1.3x | 3.7x | all identical | 8.5e-04 |
| blobs d=3 | 100 | 3 | 3 | [100, 466, 653, 287] | 0.079 | 0.0335 | 0.0379 | 0.0143 | 2.4x | 2.1x | 5.5x | all identical | 2.7e-05 |
| blobs d=3 | 200 | 3 | 3 | [200, 1054, 1530, 676] | 0.21 | 0.0528 | 0.0553 | 0.0229 | 4.0x | 3.8x | 9.2x | all identical | 4.0e-05 |
| blobs d=3 | 400 | 3 | 3 | [400, 2177, 3249, 1472] | 0.464 | 0.0937 | 0.0962 | 0.0428 | 5.0x | 4.8x | 10.8x | all identical | 5.6e-05 |
| blobs d=3 | 800 | 3 | 3 | [800, 4891, 7543, 3476] | 1.22 | 0.212 | 0.214 | 0.103 | 5.8x | 5.7x | 11.9x | all identical | 7.7e-06 |
| blobs d=5 | 50 | 5 | 3 | [50, 284, 692, 828] | 0.097 | 0.0465 | 0.0544 | 0.0245 | 2.1x | 1.8x | 4.0x | all identical | 3.1e-04 |
| blobs d=5 | 100 | 5 | 3 | [100, 944, 3280, 5185] | 0.458 | 0.122 | 0.125 | 0.0682 | 3.7x | 3.7x | 6.7x | all identical | 3.4e-04 |
| blobs d=5 | 200 | 5 | 3 | [200, 2586, 10201, 17279] | 1.7 | 0.279 | 0.273 | 0.217 | 6.1x | 6.2x | 7.8x | all identical | 1.9e-05 |
| blobs d=5 | 400 | 5 | 3 | [400, 6514, 28426, 51204] | 5.23 | 0.694 | 0.743 | 0.753 | 7.5x | 7.0x | 6.9x | all identical | 1.0e-05 |
| blobs d=5 | 800 | 5 | 3 | [800, 15811, 74418, 140304] | 16.4 | 2.04 | 2.03 | 2.35 | 8.0x | 8.1x | 7.0x | all identical | 6.2e-08 |
| blobs d=8 | 50 | 8 | 3 | [50, 366, 1400, 3075] | 0.231 | 0.0791 | 0.0854 | 0.0597 | 2.9x | 2.7x | 3.9x | all identical | 5.4e-04 |
| blobs d=8 | 100 | 8 | 3 | [100, 1411, 8900, 30696] | 2.16 | 0.624 | 0.581 | 0.521 | 3.5x | 3.7x | 4.1x | all identical | 3.4e-05 |
| blobs d=8 | 200 | 8 | 3 | [200, 4745, 42521, 183490] | 14.1 | 3.8 | 3.94 | 3.7 | 3.7x | 3.6x | 3.8x | MISMATCH: python-cpu, python-mps, lean | 4.6e-05 |
| blobs d=8 | 400 | 8 | 3 | [400, 14489, 159232, 781318] | 69.9 | 19.5 | 20.1 | 18.1 | 3.6x | 3.5x | 3.9x | MISMATCH: python-cpu, python-mps, lean | 2.5e-06 |
| blobs d=16 | 50 | 16 | 3 | [50, 472, 3161, 15598] | 0.981 | 0.252 | 0.252 | 0.378 | 3.9x | 3.9x | 2.6x | all identical | 1.6e-01 |
| blobs d=16 | 100 | 16 | 3 | [100, 1705, 18969, 146276] | 9.1 | 2.97 | 2.84 | 3.74 | 3.1x | 3.2x | 2.4x | all identical | 5.4e-03 |
| blobs d=16 | 200 | 16 | 3 | [200, 6652, 133488, 1670748] | 125 | 59.1 | 59.7 | 57.4 | 2.1x | 2.1x | 2.2x | MISMATCH: python-cpu, python-mps, lean | 1.9e-03 |

Mismatches: [('paper 4.2: cube [-1,1]^10, r=1', 400, {'python-cpu': 'dim 1: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(98), np.int64(380))]; dim 2: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(236), np.int64(256), np.int64(380))]', 'python-mps': 'dim 1: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(98), np.int64(380))]; dim 2: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(236), np.int64(256), np.int64(380))]', 'lean': 'dim 1: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(98), np.int64(380))]; dim 2: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(236), np.int64(256), np.int64(380))]'}), ('blobs d=8', 200, {'python-cpu': 'dim 3: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(78), np.int64(155), np.int64(188), np.int64(198))]', 'python-mps': 'dim 3: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(78), np.int64(155), np.int64(188), np.int64(198))]', 'lean': 'dim 3: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(78), np.int64(155), np.int64(188), np.int64(198))]'}), ('blobs d=8', 400, {'python-cpu': 'dim 2: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(13), np.int64(340), np.int64(352))]; dim 3: |A\\B|=0 |B\\A|=7 e.g. [(np.int64(13), np.int64(60), np.int64(340), np.int64(352)), (np.int64(13), np.int64(91), np.int64(340), np.int64(352)), (np.int64(13), np.int64(109), np.int64(340), np.int64(352))]', 'python-mps': 'dim 2: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(13), np.int64(340), np.int64(352))]; dim 3: |A\\B|=0 |B\\A|=7 e.g. [(np.int64(13), np.int64(60), np.int64(340), np.int64(352)), (np.int64(13), np.int64(91), np.int64(340), np.int64(352)), (np.int64(13), np.int64(109), np.int64(340), np.int64(352))]', 'lean': 'dim 2: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(13), np.int64(340), np.int64(352))]; dim 3: |A\\B|=0 |B\\A|=7 e.g. [(np.int64(13), np.int64(60), np.int64(340), np.int64(352)), (np.int64(13), np.int64(91), np.int64(340), np.int64(352)), (np.int64(13), np.int64(109), np.int64(340), np.int64(352))]'}), ('blobs d=16', 200, {'python-cpu': 'dim 3: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(15), np.int64(29), np.int64(60), np.int64(173))]', 'python-mps': 'dim 3: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(15), np.int64(29), np.int64(60), np.int64(173))]', 'lean': 'dim 3: |A\\B|=0 |B\\A|=1 e.g. [(np.int64(15), np.int64(29), np.int64(60), np.int64(173))]'})]

Peak RSS over all cases (MB): maple 609, python-cpu 1304, python-mps 1411, lean 764

- ours, Python CPU vs Maple: speedup min 1.3x, median 3.1x, max 8.0x over 45 cases
- ours, Python MPS vs Maple: speedup min 1.0x, median 2.8x, max 8.1x over 45 cases
- ours, Lean engine vs Maple: speedup min 2.2x, median 5.0x, max 11.9x over 45 cases
