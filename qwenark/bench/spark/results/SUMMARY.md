
### compute

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|
| compute_sm121 | fp32_ffma | TFLOPS | TFLOPS | 30.65 (28.64-30.67) | 30.65 (29.22-30.67) | 30.64 (29.97-30.68) |
| compute_sm121 | fp16_hfma2 | TFLOPS | TFLOPS | 31.54 (31.52-31.58) | 31.58 (31.54-31.59) | 31.53 (31.51-31.54) |
| compute_sm121 | bf16_hfma2 | TFLOPS | TFLOPS | 31.54 (31.53-31.57) | 31.51 (31.29-31.6) | 31.52 (31.5-31.54) |
| compute_sm121 | mma_f16_f32acc_m16n8k16 | TFLOPS | TFLOPS | 125.5 (121.5-125.6) | 124.6 (120-125) | 125.6 (125.5-125.7) |
| compute_sm121 | mma_f16_f16acc_m16n8k16 | TFLOPS | TFLOPS | 125.6 (125.3-125.7) | 124.7 (124.6-124.8) | 125.6 (125.6-125.7) |
| compute_sm121 | mma_bf16_f32acc_m16n8k16 | TFLOPS | TFLOPS | 125.6 (124.6-125.9) | 124.8 (124.7-125) | 125.7 (125.7-125.7) |
| compute_sm121 | mma_tf32_f32acc_m16n8k8 | TFLOPS | TFLOPS | 62.4 (62.27-62.45) | 62.31 (62.16-62.43) | 62.79 (62.78-62.82) |
| compute_sm121 | mma_e4m3_f32acc_m16n8k32 | TFLOPS | TFLOPS | 249.5 (249.3-249.8) | 249.5 (248.3-249.6) | 251 (250.9-251.4) |
| compute_sm121 | mma_s8_s32acc_m16n8k32 | TFLOPS | TFLOPS | 250.1 (249.9-250.2) | 250.1 (249.5-250.2) | 251.5 (251.1-251.5) |
| compute_sm121 | mma_e2m1_f8f6f4_m16n8k32 | unsupported_in_build | bool | 1 | 1 | 1 |
| compute_sm121 | mma_mxfp8_e4m3_blockscale_m16n8k32 | unsupported_in_build | bool | 1 | 1 | 1 |
| compute_sm121 | mma_mxfp4_blockscale_m16n8k64 | unsupported_in_build | bool | 1 | 1 | 1 |
| compute_sm121 | mma_nvfp4_blockscale_m16n8k64 | unsupported_in_build | bool | 1 | 1 | 1 |
| compute_sm121a | fp32_ffma | TFLOPS | TFLOPS | 30.67 (29.86-30.7) | 30.67 (29.85-30.68) | 30.66 (29.89-30.7) |
| compute_sm121a | fp16_hfma2 | TFLOPS | TFLOPS | 31.53 (31.5-31.57) | 31.58 (31.54-31.6) | 31.52 (31.5-31.58) |
| compute_sm121a | bf16_hfma2 | TFLOPS | TFLOPS | 31.52 (31.35-31.54) | 31.6 (31.57-31.6) | 31.39 (31.11-31.5) |
| compute_sm121a | mma_f16_f32acc_m16n8k16 | TFLOPS | TFLOPS | 124.6 (122.5-124.9) | 125.7 (124.8-125.9) | 125.5 (125.5-125.6) |
| compute_sm121a | mma_f16_f16acc_m16n8k16 | TFLOPS | TFLOPS | 124.6 (124.4-124.8) | 124.5 (124.4-124.7) | 125.6 (125.6-125.7) |
| compute_sm121a | mma_bf16_f32acc_m16n8k16 | TFLOPS | TFLOPS | 124.8 (124.6-124.8) | 124.8 (124.8-124.8) | 125.7 (125.6-125.8) |
| compute_sm121a | mma_tf32_f32acc_m16n8k8 | TFLOPS | TFLOPS | 62.31 (62.23-62.38) | 62.37 (62.36-62.39) | 62.79 (62.78-62.8) |
| compute_sm121a | mma_e4m3_f32acc_m16n8k32 | TFLOPS | TFLOPS | 249.3 (244.2-249.5) | 249.4 (249.2-249.6) | 251.4 (251.1-251.4) |
| compute_sm121a | mma_s8_s32acc_m16n8k32 | TFLOPS | TFLOPS | 250.1 (249.5-250.2) | 249.8 (239.8-250.2) | 252.1 (251.5-252.1) |
| compute_sm121a | mma_e2m1_f8f6f4_m16n8k32 | TFLOPS | TFLOPS | 249.5 (249.2-249.5) | 249.5 (249.4-249.8) | 251.4 (251.2-251.4) |
| compute_sm121a | mma_mxfp8_e4m3_blockscale_m16n8k32 | TFLOPS | TFLOPS | 249 (247.5-249.2) | 249.5 (249.1-249.5) | 251.1 (250.6-251.3) |
| compute_sm121a | mma_mxfp4_blockscale_m16n8k64 | TFLOPS | TFLOPS | 498.9 (487.1-499.1) | 498 (489-499.1) | 501.7 (501.6-502.7) |
| compute_sm121a | mma_nvfp4_blockscale_m16n8k64 | TFLOPS | TFLOPS | 498.9 (497.4-499) | 499 (489.2-499.6) | 501.9 (501.4-502.4) |
| compute_sm121f | fp32_ffma | TFLOPS | TFLOPS | 30.66 (29.96-30.69) | 30.66 (29.89-30.7) | 30.64 (29.92-30.65) |
| compute_sm121f | fp16_hfma2 | TFLOPS | TFLOPS | 31.54 (31.51-31.57) | 31.58 (31.56-31.6) | 31.51 (31.48-31.52) |
| compute_sm121f | bf16_hfma2 | TFLOPS | TFLOPS | 31.54 (31.51-31.58) | 31.57 (31.32-31.61) | 31.54 (31.53-31.55) |
| compute_sm121f | mma_f16_f32acc_m16n8k16 | TFLOPS | TFLOPS | 125.6 (125.5-125.9) | 124.7 (124.5-125) | 125.6 (125.6-125.7) |
| compute_sm121f | mma_f16_f16acc_m16n8k16 | TFLOPS | TFLOPS | 125.6 (124.7-125.7) | 124.8 (122.7-124.8) | 125.6 (125.6-125.7) |
| compute_sm121f | mma_bf16_f32acc_m16n8k16 | TFLOPS | TFLOPS | 124.5 (122.3-124.7) | 124.7 (124.6-124.8) | 125.6 (125.6-125.9) |
| compute_sm121f | mma_tf32_f32acc_m16n8k8 | TFLOPS | TFLOPS | 62.37 (61.15-62.47) | 62.46 (62.38-62.51) | 62.8 (62.77-62.81) |
| compute_sm121f | mma_e4m3_f32acc_m16n8k32 | TFLOPS | TFLOPS | 249.5 (249.3-249.8) | 249.5 (249.2-249.9) | 251.4 (251-251.4) |
| compute_sm121f | mma_s8_s32acc_m16n8k32 | TFLOPS | TFLOPS | 249.6 (249.5-250.2) | 250.1 (249.8-250.1) | 252 (251.8-252.1) |
| compute_sm121f | mma_e2m1_f8f6f4_m16n8k32 | TFLOPS | TFLOPS | 249.3 (249.1-249.6) | 249.6 (249.5-249.9) | 251.3 (251.2-251.4) |
| compute_sm121f | mma_mxfp8_e4m3_blockscale_m16n8k32 | TFLOPS | TFLOPS | 249.5 (249.1-249.5) | 249.5 (249.3-249.6) | 249.5 (249.5-249.9) |
| compute_sm121f | mma_mxfp4_blockscale_m16n8k64 | TFLOPS | TFLOPS | 498.5 (497.1-499) | 499 (498.6-499.1) | 497.8 (497.2-497.9) |
| compute_sm121f | mma_nvfp4_blockscale_m16n8k64 | TFLOPS | TFLOPS | 497.7 (486.5-498.3) | 498.9 (498.3-499.6) | 498.4 (497.9-498.9) |

### cpubw

| run | params | metric | unit | ota-580.178-k7.0/- | base-580.142-k6.17/- |
|---|---|---|---|---|---|
| cpubw | threads=20 cpu0=- array=4GiB | read | GB/s | 96.62 (95.64-97.41) |  |
| cpubw | threads=20 cpu0=- array=4GiB | write | GB/s | 78.42 (77.8-79.6) |  |
| cpubw | threads=20 cpu0=- array=4GiB | copy(r+w) | GB/s | 124.8 (122.9-125.2) |  |
| cpubw | threads=20 cpu0=- array=4GiB | triad(2r+w) | GB/s | 121.8 (121-122.5) |  |
| cpubw | threads=10 cpu0=- array=4GiB | read | GB/s | 89.94 (89.14-90.11) |  |
| cpubw | threads=10 cpu0=- array=4GiB | write | GB/s | 77.16 (76.21-78.06) |  |
| cpubw | threads=10 cpu0=- array=4GiB | copy(r+w) | GB/s | 119.4 (118.3-119.9) |  |
| cpubw | threads=10 cpu0=- array=4GiB | triad(2r+w) | GB/s | 119 (118.7-119.5) |  |
| cpubw | threads=1 cpu0=- array=4GiB | read | GB/s | 22.15 (22.09-22.25) |  |
| cpubw | threads=1 cpu0=- array=4GiB | write | GB/s | 44.56 (44.12-44.72) |  |
| cpubw | threads=1 cpu0=- array=4GiB | copy(r+w) | GB/s | 47.84 (47.61-47.95) |  |
| cpubw | threads=1 cpu0=- array=4GiB | triad(2r+w) | GB/s | 44.31 (44.25-44.38) |  |
| cpubw_core0 | threads=1 cpu0=0 array=4GiB | read | GB/s | 22.12 (22.03-22.2) |  |
| cpubw_core0 | threads=1 cpu0=0 array=4GiB | write | GB/s | 44.51 (44.25-44.57) |  |
| cpubw_core0 | threads=1 cpu0=0 array=4GiB | copy(r+w) | GB/s | 47.76 (47.61-47.98) |  |
| cpubw_core0 | threads=1 cpu0=0 array=4GiB | triad(2r+w) | GB/s | 44.25 (44.06-44.28) |  |
| cpubw_core0 | threads=0 cpu0=0 array=4GiB | read | GB/s | 22.13 (22.1-22.2) |  |
| cpubw_core0 | threads=0 cpu0=0 array=4GiB | write | GB/s | 44.53 (44.33-44.67) |  |
| cpubw_core0 | threads=0 cpu0=0 array=4GiB | copy(r+w) | GB/s | 47.88 (47.7-47.94) |  |
| cpubw_core0 | threads=0 cpu0=0 array=4GiB | triad(2r+w) | GB/s | 44.23 (44.14-44.25) |  |
| cpubw_core15 | threads=1 cpu0=15 array=4GiB | read | GB/s | 28.02 (27.9-28.1) |  |
| cpubw_core15 | threads=1 cpu0=15 array=4GiB | write | GB/s | 55.78 (55.71-55.83) |  |
| cpubw_core15 | threads=1 cpu0=15 array=4GiB | copy(r+w) | GB/s | 53.15 (53.13-53.2) |  |
| cpubw_core15 | threads=1 cpu0=15 array=4GiB | triad(2r+w) | GB/s | 46.78 (46.7-46.82) |  |
| cpubw_core15 | threads=0 cpu0=15 array=4GiB | read | GB/s | 28.01 (27.9-28.04) |  |
| cpubw_core15 | threads=0 cpu0=15 array=4GiB | write | GB/s | 55.81 (55.78-62.04) |  |
| cpubw_core15 | threads=0 cpu0=15 array=4GiB | copy(r+w) | GB/s | 53.12 (53.06-53.16) |  |
| cpubw_core15 | threads=0 cpu0=15 array=4GiB | triad(2r+w) | GB/s | 46.77 (46.58-46.78) |  |
| cpubw_core5 | threads=1 cpu0=5 array=4GiB | read | GB/s | 27.5 (27.32-27.61) |  |
| cpubw_core5 | threads=1 cpu0=5 array=4GiB | write | GB/s | 50.05 (49.84-50.35) |  |
| cpubw_core5 | threads=1 cpu0=5 array=4GiB | copy(r+w) | GB/s | 48.43 (48.11-48.46) |  |
| cpubw_core5 | threads=1 cpu0=5 array=4GiB | triad(2r+w) | GB/s | 44.59 (44.55-44.64) |  |
| cpubw_core5 | threads=0 cpu0=5 array=4GiB | read | GB/s | 27.54 (27.48-27.64) |  |
| cpubw_core5 | threads=0 cpu0=5 array=4GiB | write | GB/s | 49.67 (49.15-50.05) |  |
| cpubw_core5 | threads=0 cpu0=5 array=4GiB | copy(r+w) | GB/s | 48.43 (48.39-48.46) |  |
| cpubw_core5 | threads=0 cpu0=5 array=4GiB | triad(2r+w) | GB/s | 44.57 (44.55-44.65) |  |
| cpubw | threads=20 cpu0=- array=1GiB | read | GB/s |  | 59.07 (38.08-85.25) |
| cpubw | threads=20 cpu0=- array=1GiB | write | GB/s |  | 59.13 (47.52-74.34) |
| cpubw | threads=20 cpu0=- array=1GiB | copy(r+w) | GB/s |  | 111 (61.95-112.7) |
| cpubw | threads=20 cpu0=- array=1GiB | triad(2r+w) | GB/s |  | 113.2 (110.1-114.2) |
| cpubw | threads=10 cpu0=- array=1GiB | read | GB/s |  | 53.4 (53.22-53.42) |
| cpubw | threads=10 cpu0=- array=1GiB | write | GB/s |  | 39.59 (39.37-39.63) |
| cpubw | threads=10 cpu0=- array=1GiB | copy(r+w) | GB/s |  | 66.19 (66.14-66.77) |
| cpubw | threads=10 cpu0=- array=1GiB | triad(2r+w) | GB/s |  | 65.71 (65.69-65.74) |
| cpubw | threads=1 cpu0=- array=1GiB | read | GB/s |  | 22.18 (22.11-22.19) |
| cpubw | threads=1 cpu0=- array=1GiB | write | GB/s |  | 44.52 (44.42-44.61) |
| cpubw | threads=1 cpu0=- array=1GiB | copy(r+w) | GB/s |  | 47.89 (47.77-48.11) |
| cpubw | threads=1 cpu0=- array=1GiB | triad(2r+w) | GB/s |  | 42.8 (42.77-42.93) |

### cublaslt

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | ota-580.178-k7.0-ctr-umd620-cu13.0/13.0 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|---|
| cublaslt | fp16_f32acc M=2048 N=2048 K=2048 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | fp16_f32acc M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 100.8 (99.99-101.2) | 107 (104.6-107.1) | 107.7 (106.2-108.4) |  |
| cublaslt | fp16_f32acc M=4096 N=4096 K=4096 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp16_f32acc M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 92.58 (92.29-93.04) | 103.6 (103.3-104) | 103.3 (102-103.7) | 99.92 (98.42-101.2) |
| cublaslt | fp16_f32acc M=8192 N=8192 K=8192 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | fp16_f32acc M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 92.48 (91.58-92.67) | 102.7 (102.3-103.1) | 102.4 (101.7-102.8) |  |
| cublaslt | fp16_f16acc M=2048 N=2048 K=2048 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | fp16_f16acc M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 90.94 (89.77-91.26) | 105.5 (104.8-105.9) | 106.9 (104.6-107.2) |  |
| cublaslt | fp16_f16acc M=4096 N=4096 K=4096 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp16_f16acc M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 85.07 (84.69-85.64) | 109.6 (108.4-110) | 109.2 (108.3-109.6) | 101.5 (101.1-101.8) |
| cublaslt | fp16_f16acc M=8192 N=8192 K=8192 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | fp16_f16acc M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 79.62 (79.16-79.96) | 113.8 (113.6-114.1) | 112.5 (109.7-112.9) |  |
| cublaslt | bf16_f32acc M=2048 N=2048 K=2048 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | bf16_f32acc M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 100.8 (99.28-101.1) | 106.3 (104.5-106.8) | 105.7 (104.1-106.1) |  |
| cublaslt | bf16_f32acc M=4096 N=4096 K=4096 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | bf16_f32acc M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 95.6 (95.08-95.99) | 102.9 (102.6-103.3) | 101.9 (101.2-102.2) | 100.7 (98.36-100.7) |
| cublaslt | bf16_f32acc M=8192 N=8192 K=8192 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | bf16_f32acc M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 91.9 (91.07-92.14) | 102.9 (102.2-103) | 101.8 (101-101.9) |  |
| cublaslt | tf32 M=2048 N=2048 K=2048 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | tf32 M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 33.35 (32.5-33.4) | 43.18 (42.26-43.32) | 43.17 (42.01-43.22) |  |
| cublaslt | tf32 M=4096 N=4096 K=4096 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | tf32 M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 35.37 (35.17-35.49) | 53.37 (52.73-53.54) | 52.98 (52.28-53.14) | 38.02 (37.87-38.19) |
| cublaslt | tf32 M=8192 N=8192 K=8192 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | tf32 M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 39.97 (39.18-40.18) | 54 (53.66-54.18) | 53.58 (53.43-53.64) |  |
| cublaslt | int8_s32 M=2048 N=2048 K=2048 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | int8_s32 M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 120.8 (120.1-121.2) | 139.8 (136.8-139.9) | 145.2 (143.6-145.3) |  |
| cublaslt | int8_s32 M=4096 N=4096 K=4096 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | int8_s32 M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 156.2 (155.7-156.8) | 166.9 (166-167.3) | 170.3 (169.1-170.7) | 158.2 (156.9-158.4) |
| cublaslt | int8_s32 M=8192 N=8192 K=8192 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | int8_s32 M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 134.3 (133.4-134.8) | 203.3 (200.7-204.3) | 197 (195-197.2) |  |
| cublaslt | fp8_e4m3_tensorscale M=2048 N=2048 K=2048 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | fp8_e4m3_tensorscale M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 182.7 (182.5-183) | 176 (174.4-176.3) | 175 (173.6-175.4) |  |
| cublaslt | fp8_e4m3_tensorscale M=4096 N=4096 K=4096 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp8_e4m3_tensorscale M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 213.5 (210.1-214.3) | 200.4 (198-201) | 197.3 (194.2-197.8) | 208.2 (205.6-209.3) |
| cublaslt | fp8_e4m3_tensorscale M=8192 N=8192 K=8192 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | fp8_e4m3_tensorscale M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 217.3 (213.9-218.6) | 217.4 (215.5-218.2) | 216.8 (214.6-217.7) |  |
| cublaslt | mxfp8_e4m3_vec32 M=2048 N=2048 K=2048 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | mxfp8_e4m3_vec32 M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 175.2 (173.7-175.5) | 182.8 (179.8-183.2) | 181.9 (178.8-182.4) |  |
| cublaslt | mxfp8_e4m3_vec32 M=4096 N=4096 K=4096 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | mxfp8_e4m3_vec32 M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 191.6 (189.1-192.4) | 190.7 (186-191.3) | 190.7 (186.6-191.3) | 188.3 (185.6-188.4) |
| cublaslt | mxfp8_e4m3_vec32 M=8192 N=8192 K=8192 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | mxfp8_e4m3_vec32 M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 203.3 (199.8-203.9) | 209.8 (206.5-210.7) | 206.4 (203.6-206.9) |  |
| cublaslt | nvfp4_e2m1_vec16 M=2048 N=2048 K=2048 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | nvfp4_e2m1_vec16 M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 300.5 (296.8-301.2) | 327 (322.8-327.6) | 326.7 (322.2-327.6) |  |
| cublaslt | nvfp4_e2m1_vec16 M=4096 N=4096 K=4096 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | nvfp4_e2m1_vec16 M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 359.1 (358.4-360) | 351.9 (347.8-353) | 361.1 (359.4-361.8) | 364.2 (363.1-364.4) |
| cublaslt | nvfp4_e2m1_vec16 M=8192 N=8192 K=8192 | supported | bool | 1 | 1 | 1 |  |
| cublaslt | nvfp4_e2m1_vec16 M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 382.1 (379.5-385) | 380.5 (379.8-382) | 398.2 (397.4-399) |  |
| cublaslt | fp16_f32acc M=10240 N=8 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp16_f32acc M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 2.29 (2.249-2.297) | 2.237 (2.191-2.244) | 2.31 (2.247-2.311) | 1.903 (1.87-1.907) |
| cublaslt | fp16_f32acc M=10240 N=128 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp16_f32acc M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 34.35 (34.24-34.48) | 34.28 (33.95-34.35) | 31.5 (31.19-31.74) | 31.41 (31.18-31.54) |
| cublaslt | fp16_f32acc M=10240 N=512 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp16_f32acc M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 92.98 (91.12-93.37) | 95.67 (93.97-96.01) | 92.52 (90.38-92.95) | 88.18 (87.5-88.84) |
| cublaslt | fp16_f16acc M=10240 N=8 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp16_f16acc M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 2.299 (2.25-2.306) | 2.313 (2.279-2.321) | 2.312 (2.265-2.323) | 2.294 (2.266-2.311) |
| cublaslt | fp16_f16acc M=10240 N=128 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp16_f16acc M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 34.23 (34.01-34.31) | 35.11 (34.93-35.14) | 34.9 (34.7-35) | 31.56 (31.45-31.63) |
| cublaslt | fp16_f16acc M=10240 N=512 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp16_f16acc M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 90.83 (89.16-91.13) | 96.8 (94.91-96.94) | 93.45 (91.91-93.76) | 86.17 (85.08-86.18) |
| cublaslt | bf16_f32acc M=10240 N=8 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | bf16_f32acc M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 2.297 (2.252-2.298) | 2.303 (2.259-2.31) | 2.302 (2.252-2.309) | 2.268 (2.224-2.277) |
| cublaslt | bf16_f32acc M=10240 N=128 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | bf16_f32acc M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 34.08 (33.97-34.26) | 34.84 (34.47-34.98) | 31.39 (31.23-31.55) | 31.68 (31.58-31.82) |
| cublaslt | bf16_f32acc M=10240 N=512 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | bf16_f32acc M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 93.02 (91.52-93.33) | 95.51 (93.84-95.8) | 92.84 (90.22-93) | 88.41 (86.77-88.42) |
| cublaslt | tf32 M=10240 N=8 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | tf32 M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 1.042 (1.017-1.042) | 1.055 (1.025-1.057) | 1.078 (1.061-1.081) | 1.006 (0.9866-1.006) |
| cublaslt | tf32 M=10240 N=128 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | tf32 M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 15.79 (15.62-15.83) | 16.16 (16.01-16.22) | 16.01 (15.96-16.06) | 14.61 (14.52-14.65) |
| cublaslt | tf32 M=10240 N=512 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | tf32 M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 31.2 (30.86-31.3) | 43.73 (43.25-43.89) | 42.94 (41.86-43.1) | 31.48 (31.32-31.7) |
| cublaslt | int8_s32 M=10240 N=8 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | int8_s32 M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 7.094 (7.043-7.097) | 8.898 (8.689-8.938) | 6.984 (6.856-7.019) | 7.767 (7.634-7.768) |
| cublaslt | int8_s32 M=10240 N=128 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | int8_s32 M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 71.37 (70.88-71.42) | 66.98 (66.13-67.24) | 77.54 (76.24-77.82) | 72.35 (72.14-72.45) |
| cublaslt | int8_s32 M=10240 N=512 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | int8_s32 M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 115.2 (114.7-115.4) | 136.7 (134.9-137) | 121.2 (120.4-121.5) | 105.1 (104.1-105.2) |
| cublaslt | fp8_e4m3_tensorscale M=10240 N=8 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp8_e4m3_tensorscale M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 2.202 (2.184-2.205) | 7.559 (7.396-7.579) | 6.717 (6.6-6.745) | 2.204 (2.203-2.205) |
| cublaslt | fp8_e4m3_tensorscale M=10240 N=128 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp8_e4m3_tensorscale M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 65.23 (64.59-65.44) | 83.67 (81.89-83.95) | 89.76 (88.16-90.14) | 81.56 (80.93-81.59) |
| cublaslt | fp8_e4m3_tensorscale M=10240 N=512 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | fp8_e4m3_tensorscale M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 181.2 (175.5-182.1) | 174 (170.6-174.6) | 165.2 (160.3-165.8) | 163 (159.9-163.6) |
| cublaslt | mxfp8_e4m3_vec32 M=10240 N=8 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | mxfp8_e4m3_vec32 M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 3.906 (3.837-3.918) | 6.807 (6.607-6.834) | 6.078 (5.985-6.12) | 3.925 (3.888-3.932) |
| cublaslt | mxfp8_e4m3_vec32 M=10240 N=128 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | mxfp8_e4m3_vec32 M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 72.87 (72.78-73.09) | 79.99 (78.22-80.04) | 82.61 (81.59-82.85) | 76.39 (76.39-76.73) |
| cublaslt | mxfp8_e4m3_vec32 M=10240 N=512 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | mxfp8_e4m3_vec32 M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 176.9 (172.8-177.7) | 178.7 (175-180.5) | 164.4 (162.4-165.1) | 161.5 (156.9-161.6) |
| cublaslt | nvfp4_e2m1_vec16 M=10240 N=8 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | nvfp4_e2m1_vec16 M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 7.061 (7.024-7.073) | 25.85 (25.57-25.94) | 26.16 (25.75-26.24) | 7.129 (7.097-7.141) |
| cublaslt | nvfp4_e2m1_vec16 M=10240 N=128 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | nvfp4_e2m1_vec16 M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 249.7 (248-250.3) | 308.3 (306-309.3) | 308.5 (305-309.4) | 241.2 (239.9-241.5) |
| cublaslt | nvfp4_e2m1_vec16 M=10240 N=512 K=2560 | supported | bool | 1 | 1 | 1 | 1 |
| cublaslt | nvfp4_e2m1_vec16 M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 311 (308.2-312) | 326.4 (323.2-327.5) | 317.3 (307.9-318.6) | 305.3 (303.4-306.3) |
| cublaslt_rerun | fp16_f32acc M=2048 N=2048 K=2048 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f32acc M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 99.33 (97.61-99.59) |  |  |  |
| cublaslt_rerun | fp16_f32acc M=4096 N=4096 K=4096 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f32acc M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 101 (100.1-101.3) |  |  |  |
| cublaslt_rerun | fp16_f32acc M=8192 N=8192 K=8192 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f32acc M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 101.2 (99.6-101.4) |  |  |  |
| cublaslt_rerun | fp16_f16acc M=2048 N=2048 K=2048 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f16acc M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 93.95 (93.33-94.24) |  |  |  |
| cublaslt_rerun | fp16_f16acc M=4096 N=4096 K=4096 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f16acc M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 99.93 (99.34-100.2) |  |  |  |
| cublaslt_rerun | fp16_f16acc M=8192 N=8192 K=8192 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f16acc M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 94.84 (94.56-94.92) |  |  |  |
| cublaslt_rerun | bf16_f32acc M=2048 N=2048 K=2048 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | bf16_f32acc M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 99.4 (97.88-99.46) |  |  |  |
| cublaslt_rerun | bf16_f32acc M=4096 N=4096 K=4096 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | bf16_f32acc M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 99.79 (98.68-100.1) |  |  |  |
| cublaslt_rerun | bf16_f32acc M=8192 N=8192 K=8192 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | bf16_f32acc M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 101.1 (100.1-101.3) |  |  |  |
| cublaslt_rerun | tf32 M=2048 N=2048 K=2048 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | tf32 M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 36.2 (35.36-36.3) |  |  |  |
| cublaslt_rerun | tf32 M=4096 N=4096 K=4096 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | tf32 M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 41.36 (40.48-41.38) |  |  |  |
| cublaslt_rerun | tf32 M=8192 N=8192 K=8192 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | tf32 M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 43.39 (42.54-43.54) |  |  |  |
| cublaslt_rerun | int8_s32 M=2048 N=2048 K=2048 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | int8_s32 M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 122.8 (122.1-123.2) |  |  |  |
| cublaslt_rerun | int8_s32 M=4096 N=4096 K=4096 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | int8_s32 M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 147 (146.5-147.3) |  |  |  |
| cublaslt_rerun | int8_s32 M=8192 N=8192 K=8192 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | int8_s32 M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 150.7 (149.8-151.1) |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=2048 N=2048 K=2048 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 181.9 (180.3-182.3) |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=4096 N=4096 K=4096 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 208.5 (204.8-209.1) |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=8192 N=8192 K=8192 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 221.5 (216.9-222.6) |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=2048 N=2048 K=2048 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 173.7 (172.9-174.1) |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=4096 N=4096 K=4096 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 188.3 (185.6-188.8) |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=8192 N=8192 K=8192 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 199.7 (197.1-200.2) |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=2048 N=2048 K=2048 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=2048 N=2048 K=2048 | TFLOPS | TFLOPS | 306 (304.9-306.9) |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=4096 N=4096 K=4096 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=4096 N=4096 K=4096 | TFLOPS | TFLOPS | 356.6 (356.2-357.6) |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=8192 N=8192 K=8192 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=8192 N=8192 K=8192 | TFLOPS | TFLOPS | 375 (370.5-377.5) |  |  |  |
| cublaslt_rerun | fp16_f32acc M=10240 N=8 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f32acc M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 2.001 (1.973-2.003) |  |  |  |
| cublaslt_rerun | fp16_f32acc M=10240 N=128 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f32acc M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 32.45 (31.9-32.55) |  |  |  |
| cublaslt_rerun | fp16_f32acc M=10240 N=512 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f32acc M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 89.26 (87.52-89.32) |  |  |  |
| cublaslt_rerun | fp16_f16acc M=10240 N=8 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f16acc M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 2.298 (2.235-2.307) |  |  |  |
| cublaslt_rerun | fp16_f16acc M=10240 N=128 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f16acc M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 31.92 (31.84-32) |  |  |  |
| cublaslt_rerun | fp16_f16acc M=10240 N=512 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp16_f16acc M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 87.28 (86.16-87.54) |  |  |  |
| cublaslt_rerun | bf16_f32acc M=10240 N=8 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | bf16_f32acc M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 2.288 (2.237-2.294) |  |  |  |
| cublaslt_rerun | bf16_f32acc M=10240 N=128 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | bf16_f32acc M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 32.35 (31.64-32.47) |  |  |  |
| cublaslt_rerun | bf16_f32acc M=10240 N=512 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | bf16_f32acc M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 89.34 (87.78-89.51) |  |  |  |
| cublaslt_rerun | tf32 M=10240 N=8 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | tf32 M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 1.031 (1.013-1.037) |  |  |  |
| cublaslt_rerun | tf32 M=10240 N=128 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | tf32 M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 15.26 (15.08-15.27) |  |  |  |
| cublaslt_rerun | tf32 M=10240 N=512 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | tf32 M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 31.92 (31.55-31.96) |  |  |  |
| cublaslt_rerun | int8_s32 M=10240 N=8 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | int8_s32 M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 6.424 (6.357-6.442) |  |  |  |
| cublaslt_rerun | int8_s32 M=10240 N=128 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | int8_s32 M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 70.63 (69.89-70.88) |  |  |  |
| cublaslt_rerun | int8_s32 M=10240 N=512 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | int8_s32 M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 106.4 (105.7-106.5) |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=10240 N=8 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 2.185 (2.165-2.185) |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=10240 N=128 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 84.41 (83.04-84.78) |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=10240 N=512 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | fp8_e4m3_tensorscale M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 171.8 (169.8-172.6) |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=10240 N=8 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 3.91 (3.83-3.921) |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=10240 N=128 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 78.43 (77.34-78.46) |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=10240 N=512 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | mxfp8_e4m3_vec32 M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 164.8 (161.3-165.4) |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=10240 N=8 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=10240 N=8 K=2560 | TFLOPS | TFLOPS | 7.006 (6.926-7.023) |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=10240 N=128 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=10240 N=128 K=2560 | TFLOPS | TFLOPS | 247.4 (243.4-247.9) |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=10240 N=512 K=2560 | supported | bool | 1 |  |  |  |
| cublaslt_rerun | nvfp4_e2m1_vec16 M=10240 N=512 K=2560 | TFLOPS | TFLOPS | 308.2 (307.3-309.5) |  |  |  |

### fio

| run | params | metric | unit | ota-580.178-k7.0/- |
|---|---|---|---|---|
| fio | randread_4k_qd1 | read_GBps | GB/s | 0.01686 |
| fio | randread_4k_qd1 | read_kIOPS | kIOPS | 4.117 |
| fio | randread_4k_qd1 | read_p50_lat_us | us | 199.7 |
| fio | randread_4k_qd32x4 | read_GBps | GB/s | 7.1 |
| fio | randread_4k_qd32x4 | read_kIOPS | kIOPS | 1733 |
| fio | randread_4k_qd32x4 | read_p50_lat_us | us | 68.1 |
| fio | randread_64k_qd16x4 | read_GBps | GB/s | 11.75 |
| fio | randread_64k_qd16x4 | read_kIOPS | kIOPS | 179.3 |
| fio | randread_64k_qd16x4 | read_p50_lat_us | us | 325.6 |
| fio | seqread_1M_qd32 | read_GBps | GB/s | 14.91 |
| fio | seqread_1M_qd32 | read_kIOPS | kIOPS | 14.22 |
| fio | seqread_1M_qd32 | read_p50_lat_us | us | 2212 |
| fio | seqread_8M_qd8x4 | read_GBps | GB/s | 14.41 |
| fio | seqread_8M_qd8x4 | read_kIOPS | kIOPS | 1.718 |
| fio | seqread_8M_qd8x4 | read_p50_lat_us | us | 1.822e+04 |
| fio | seqwrite_1M_qd32 | write_GBps | GB/s | 12.09 |
| fio | seqwrite_1M_qd32 | write_kIOPS | kIOPS | 11.53 |
| fio | seqwrite_1M_qd32 | write_p50_lat_us | us | 2638 |

### launch

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | ota-580.178-k7.0-ctr-umd620-cu13.0/13.0 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|---|
| launch | sched=auto | empty_launch_sync_rt_us | us | 4.767 (4.706-4.971) | 4.665 (4.595-4.815) | 4.681 (3.909-5.632) | 4.86 (4.825-4.982) |
| launch | sched=auto | small48x256_launch_sync_rt_us | us | 5.022 (4.234-5.451) | 4.943 (4.894-4.963) | 4.947 (4.878-4.962) | 5.057 (5.002-5.131) |
| launch | sched=auto | idle_stream_sync_us | us | 0.1292 (0.1286-0.1324) | 0.09208 (0.09178-0.09447) | 0.09369 (0.09347-0.09731) | 0.1297 (0.1292-0.1299) |
| launch | sched=auto | event_record_sync_idle_us | us | 0.2032 (0.2029-0.2052) | 0.1648 (0.1647-0.1678) | 0.1624 (0.1622-0.1782) | 0.2014 (0.201-0.2099) |
| launch | sched=auto | kernel_event_sync_rt_us | us | 4.761 (4.204-4.862) | 4.669 (4.594-4.686) | 4.672 (4.596-4.851) | 4.789 (4.757-4.808) |
| launch | sched=auto | kernel_event_query_poll_rt_us | us | 4.773 (4.729-4.847) | 4.67 (4.574-5.453) | 4.67 (4.602-4.688) | 4.788 (4.687-5.139) |
| launch | sched=auto stream_empty_1x1 | host_enqueue_us_per_kernel | us | 1.829 (1.818-1.857) | 1.682 (1.668-1.705) | 1.693 (1.687-1.725) | 1.78 (1.752-1.886) |
| launch | sched=auto stream_empty_1x1 | gpu_us_per_kernel | us | 2.038 (2.027-2.066) | 1.682 (1.668-1.705) | 1.693 (1.687-1.726) | 2.027 (2.02-2.028) |
| launch | sched=auto stream_small_48x256 | host_enqueue_us_per_kernel | us | 1.838 (1.817-1.839) | 1.544 (1.543-1.55) | 1.561 (1.56-1.574) | 1.712 (1.695-1.719) |
| launch | sched=auto stream_small_48x256 | gpu_us_per_kernel | us | 2.047 (2.026-2.048) | 1.544 (1.543-1.55) | 1.561 (1.561-1.574) | 2.043 (1.944-2.049) |
| launch | sched=auto stream_pdl_48x256 | host_enqueue_us_per_kernel | us | 1.595 (1.585-1.611) | 1.537 (1.537-1.538) | 1.548 (1.546-1.551) | 1.651 (1.628-1.698) |
| launch | sched=auto stream_pdl_48x256 | gpu_us_per_kernel | us | 1.596 (1.585-1.611) | 1.537 (1.537-1.538) | 1.548 (1.547-1.551) | 1.652 (1.629-1.699) |
| launch | sched=auto graph nodes=1 pdl=0 | gpu_us_per_node | us | 2.049 (2.045-2.063) | 2.049 (2.047-2.07) | 2.054 (2.054-2.07) | 2.059 (2.048-2.06) |
| launch | sched=auto graph nodes=1 pdl=0 | host_us_per_graph_launch | us | 1.944 (1.941-1.959) | 1.945 (1.943-1.965) | 1.945 (1.944-1.96) | 1.954 (1.944-1.954) |
| launch | sched=auto graph nodes=1 pdl=0 | graph_launch_sync_rt_us | us | 4.891 (4.832-5.064) | 4.891 (4.84-5.105) | 4.868 (4.797-4.878) | 4.899 (4.887-4.936) |
| launch | sched=auto graph nodes=1 pdl=0 | instantiate_us | us | 362.6 | 515.1 | 249.2 | 233.2 |
| launch | sched=auto graph nodes=1 pdl=1 | gpu_us_per_node | us | 2.049 (2.047-2.061) | 2.049 (2.048-2.05) | 2.055 (2.055-2.072) | 2.049 (2.047-2.049) |
| launch | sched=auto graph nodes=1 pdl=1 | host_us_per_graph_launch | us | 1.944 (1.943-1.956) | 1.944 (1.944-1.945) | 1.945 (1.944-1.945) | 1.945 (1.943-1.945) |
| launch | sched=auto graph nodes=1 pdl=1 | graph_launch_sync_rt_us | us | 4.898 (4.842-4.91) | 4.889 (4.807-5.567) | 4.879 (4.808-4.951) | 4.904 (4.891-4.909) |
| launch | sched=auto graph nodes=1 pdl=1 | instantiate_us | us | 6.928 | 6.336 | 8.912 | 11.78 |
| launch | sched=auto graph nodes=10 pdl=0 | gpu_us_per_node | us | 0.8196 (0.8195-0.832) | 0.8195 (0.8195-0.8198) | 0.8195 (0.8195-0.8197) | 0.8195 (0.8195-0.8199) |
| launch | sched=auto graph nodes=10 pdl=0 | host_us_per_graph_launch | us | 4.009 (4.009-4.134) | 4.009 (4.009-4.012) | 4.009 (4.009-4.01) | 4.009 (4.009-4.013) |
| launch | sched=auto graph nodes=10 pdl=0 | graph_launch_sync_rt_us | us | 10.73 (10.52-10.75) | 10.7 (10.55-10.72) | 10.93 (10.89-10.96) | 10.82 (10.81-10.86) |
| launch | sched=auto graph nodes=10 pdl=0 | instantiate_us | us | 14.74 | 16.8 | 17.89 | 20.59 |
| launch | sched=auto graph nodes=10 pdl=1 | gpu_us_per_node | us | 0.6146 (0.6146-0.6147) | 0.6147 (0.6146-0.6224) | 0.6147 (0.6146-0.6228) | 0.6146 (0.6146-0.6147) |
| launch | sched=auto graph nodes=10 pdl=1 | host_us_per_graph_launch | us | 3.007 (3.007-3.008) | 3.008 (3.007-3.034) | 3.008 (3.007-3.089) | 3.007 (3.007-3.008) |
| launch | sched=auto graph nodes=10 pdl=1 | graph_launch_sync_rt_us | us | 8.864 (7.915-8.934) | 8.928 (8.801-8.939) | 9.114 (8.861-9.152) | 8.952 (8.878-9.114) |
| launch | sched=auto graph nodes=10 pdl=1 | instantiate_us | us | 12.59 | 11.07 | 12.3 | 20.56 |
| launch | sched=auto graph nodes=100 pdl=0 | gpu_us_per_node | us | 0.6556 (0.6556-0.6645) | 0.6557 (0.6556-0.6557) | 0.6756 (0.6756-0.6759) | 0.6726 (0.6716-0.6729) |
| launch | sched=auto graph nodes=100 pdl=0 | host_us_per_graph_launch | us | 1.429 (1.422-1.438) | 1.582 (1.571-1.597) | 1.613 (1.609-1.632) | 1.434 (1.429-1.435) |
| launch | sched=auto graph nodes=100 pdl=0 | graph_launch_sync_rt_us | us | 68.59 (68.34-68.61) | 68.63 (68.59-68.67) | 70.33 (70.32-110.2) | 69.26 (69.21-69.32) |
| launch | sched=auto graph nodes=100 pdl=0 | instantiate_us | us | 174.3 | 189.6 | 93.13 | 270 |
| launch | sched=auto graph nodes=100 pdl=1 | gpu_us_per_node | us | 0.4709 (0.4709-0.471) | 0.471 (0.4709-0.478) | 0.4914 (0.4914-0.5004) | 0.4712 (0.4712-0.4713) |
| launch | sched=auto graph nodes=100 pdl=1 | host_us_per_graph_launch | us | 1.431 (1.424-1.437) | 1.59 (1.581-1.603) | 1.597 (1.584-1.61) | 1.433 (1.433-1.435) |
| launch | sched=auto graph nodes=100 pdl=1 | graph_launch_sync_rt_us | us | 49.51 (49.48-51.4) | 50.02 (49.89-59.15) | 50.68 (50.52-51.37) | 50.05 (49.82-50.09) |
| launch | sched=auto graph nodes=100 pdl=1 | instantiate_us | us | 61.25 | 67.95 | 67.04 | 62.66 |
| launch | sched=auto graph nodes=930 pdl=0 | gpu_us_per_node | us | 0.6431 (0.643-0.6441) | 0.647 (0.6464-0.6594) | 0.6602 (0.66-0.6603) | 0.6497 (0.6496-0.6498) |
| launch | sched=auto graph nodes=930 pdl=0 | host_us_per_graph_launch | us | 1.757 (1.742-1.767) | 2.845 (2.824-2.876) | 3.183 (2.939-3.261) | 1.798 (1.784-1.807) |
| launch | sched=auto graph nodes=930 pdl=0 | graph_launch_sync_rt_us | us | 601.1 (600.7-638.7) | 605.6 (604.9-605.8) | 617.9 (617.4-621.3) | 607.2 (607.1-607.4) |
| launch | sched=auto graph nodes=930 pdl=0 | instantiate_us | us | 1429 | 1580 | 1549 | 2247 |
| launch | sched=auto graph nodes=930 pdl=1 | gpu_us_per_node | us | 0.4517 (0.4516-0.4522) | 0.4544 (0.4543-0.4548) | 0.4685 (0.4685-0.4686) | 0.4571 (0.4571-0.4571) |
| launch | sched=auto graph nodes=930 pdl=1 | host_us_per_graph_launch | us | 1.754 (1.737-1.771) | 2.831 (2.811-2.853) | 3.163 (2.968-3.195) | 1.813 (1.772-1.819) |
| launch | sched=auto graph nodes=930 pdl=1 | graph_launch_sync_rt_us | us | 423.1 (422.8-454.6) | 426.6 (426.1-428.9) | 439.5 (439.1-439.8) | 427.9 (427.7-428.2) |
| launch | sched=auto graph nodes=930 pdl=1 | instantiate_us | us | 551.2 | 599.1 | 894.7 | 622.5 |
| launch | sched=auto | cross_stream_hop_us | us | 2.958 (2.863-2.996) | 2.195 (2.145-2.251) | 2.285 (2.083-2.634) | 2.16 (2.13-2.879) |
| launch_block | sched=block | empty_launch_sync_rt_us | us | 10.02 (9.711-15.76) |  |  | 11.3 (11.22-11.48) |
| launch_block | sched=block | small48x256_launch_sync_rt_us | us | 10.12 (9.765-26.42) |  |  | 11.25 (11.21-11.29) |
| launch_block | sched=block | idle_stream_sync_us | us | 0.1279 (0.1276-0.1323) |  |  | 0.1306 (0.1297-0.1312) |
| launch_block | sched=block | event_record_sync_idle_us | us | 0.2021 (0.2019-0.2061) |  |  | 0.2024 (0.202-0.2086) |
| launch_block | sched=block | kernel_event_sync_rt_us | us | 4.786 (4.723-4.802) |  |  | 4.807 (4.787-4.881) |
| launch_block | sched=block | kernel_event_query_poll_rt_us | us | 4.792 (4.67-4.797) |  |  | 4.794 (4.675-4.805) |
| launch_spin | sched=spin | empty_launch_sync_rt_us | us | 4.81 (4.73-4.956) |  |  | 4.845 (4.804-4.975) |
| launch_spin | sched=spin | small48x256_launch_sync_rt_us | us | 5.08 (5.01-5.102) |  |  | 5.077 (5.062-5.135) |
| launch_spin | sched=spin | idle_stream_sync_us | us | 0.1284 (0.128-0.1321) |  |  | 0.1303 (0.1298-0.1442) |
| launch_spin | sched=spin | event_record_sync_idle_us | us | 0.2027 (0.2021-0.2056) |  |  | 0.2051 (0.2047-0.2054) |
| launch_spin | sched=spin | kernel_event_sync_rt_us | us | 4.81 (4.725-4.828) |  |  | 4.783 (4.684-4.801) |
| launch_spin | sched=spin | kernel_event_query_poll_rt_us | us | 4.809 (4.741-4.816) |  |  | 4.782 (4.66-4.813) |
| launch_yield | sched=yield | empty_launch_sync_rt_us | us | 4.814 (4.74-4.986) |  |  |  |
| launch_yield | sched=yield | small48x256_launch_sync_rt_us | us | 5.04 (4.982-5.114) |  |  |  |
| launch_yield | sched=yield | idle_stream_sync_us | us | 0.1276 (0.1273-0.1311) |  |  |  |
| launch_yield | sched=yield | event_record_sync_idle_us | us | 0.2005 (0.1998-0.203) |  |  |  |
| launch_yield | sched=yield | kernel_event_sync_rt_us | us | 4.901 (4.792-4.922) |  |  |  |
| launch_yield | sched=yield | kernel_event_query_poll_rt_us | us | 4.793 (4.739-4.814) |  |  |  |

### persist

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | ota-580.178-k7.0-ctr-umd620-cu13.0/13.0 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|---|
| launch | sched=auto grid=48x256 | cg_grid_sync_us | us | 0.7761 (0.7754-0.837) | 0.7631 (0.7626-0.9871) | 0.7842 (0.7836-1.022) | 0.7916 (0.7905-0.8802) |
| launch | sched=auto grid=48x256 | atomic_grid_barrier_us | us | 1.219 (1.217-1.228) | 1.228 (1.228-1.23) | 1.23 (1.229-1.232) | 1.22 (1.218-1.226) |
| launch | sched=auto grid=96x256 | cg_grid_sync_us | us | 0.8252 (0.8249-0.8824) | 0.8148 (0.8138-0.8151) | 0.8321 (0.8315-0.8323) | 0.8372 (0.8371-0.8378) |
| launch | sched=auto grid=96x256 | atomic_grid_barrier_us | us | 1.287 (1.286-1.301) | 1.306 (1.306-1.306) | 1.304 (1.304-1.317) | 1.287 (1.287-1.316) |
| launch | sched=auto grid=192x256 | cg_grid_sync_us | us | 0.9934 (0.993-1.25) | 1.158 (0.9865-1.236) | 0.9892 (0.9883-1.247) | 1.006 (1-1.274) |
| launch | sched=auto grid=192x256 | atomic_grid_barrier_us | us | 1.318 (1.316-1.335) | 1.361 (1.358-1.373) | 1.333 (1.332-1.348) | 1.314 (1.313-1.325) |

### matvec

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | ota-580.178-k7.0-ctr-umd620-cu13.0/13.0 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|---|
| matvec | up N=10240 K=2560 B=1 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 242.3 (230.4-246.2) | 255.6 (237.5-256.3) | 250.4 (235-251.7) | 227 (214.7-227.6) |
| matvec | up N=10240 K=2560 B=1 kind=device ld=ldg verify=ok | stream_us | us | 60.86 (59.89-63.99) | 57.69 (57.53-62.09) | 58.89 (58.59-62.75) | 64.96 (64.8-68.69) |
| matvec | up N=10240 K=2560 B=1 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 251.3 (240.2-254.9) | 248.1 (242.7-254.1) | 250.2 (235.8-253.4) | 228.2 (226.7-231.6) |
| matvec | up N=10240 K=2560 B=1 kind=device ld=ldg verify=ok | graph_us | us | 58.67 (57.85-61.38) | 59.44 (58.02-60.75) | 58.93 (58.18-62.53) | 64.62 (63.68-65.03) |
| matvec | up N=10240 K=2560 B=1 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 245.3 (233.7-246.6) | 248.4 (237.9-253.4) | 252.1 (243.2-252.6) | 224 (221.8-228.6) |
| matvec | up N=10240 K=2560 B=1 kind=device ld=ldcs verify=ok | stream_us | us | 60.11 (59.8-63.11) | 59.37 (58.19-61.98) | 58.5 (58.37-60.62) | 65.84 (64.49-66.48) |
| matvec | up N=10240 K=2560 B=1 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 255.1 (254.8-255.3) | 249.7 (238.2-255.1) | 253.4 (249.9-253.7) | 235.7 (235.6-236.1) |
| matvec | up N=10240 K=2560 B=1 kind=device ld=ldcs verify=ok | graph_us | us | 57.81 (57.76-57.87) | 59.04 (57.79-61.91) | 58.18 (58.13-59) | 62.57 (62.47-62.58) |
| matvec | up N=10240 K=2560 B=8 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 225.8 (215-232) | 233.5 (215.9-237) | 219.4 (212.1-231.4) | 211.1 (202-218.7) |
| matvec | up N=10240 K=2560 B=8 kind=device ld=ldg verify=ok | stream_us | us | 65.29 (63.55-68.58) | 63.15 (62.23-68.28) | 67.22 (63.73-69.53) | 69.84 (67.42-72.98) |
| matvec | up N=10240 K=2560 B=8 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 226.5 (215.1-239.6) | 225.1 (217.3-239.2) | 234.6 (215.4-238) | 216.2 (209.4-225.8) |
| matvec | up N=10240 K=2560 B=8 kind=device ld=ldg verify=ok | graph_us | us | 65.11 (61.54-68.56) | 65.52 (61.66-67.85) | 62.86 (61.95-68.45) | 68.2 (65.31-70.43) |
| matvec | up N=10240 K=2560 B=8 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 227.7 (213.9-232.2) | 235.4 (218.1-237.7) | 231.7 (217.3-232.6) | 209.4 (209.2-217.5) |
| matvec | up N=10240 K=2560 B=8 kind=device ld=ldcs verify=ok | stream_us | us | 64.75 (63.51-68.93) | 62.65 (62.03-67.6) | 63.64 (63.4-67.87) | 70.43 (67.8-70.47) |
| matvec | up N=10240 K=2560 B=8 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 239.4 (225-239.6) | 239.2 (223.7-239.6) | 233.9 (217.6-237.7) | 217.3 (215-226.8) |
| matvec | up N=10240 K=2560 B=8 kind=device ld=ldcs verify=ok | graph_us | us | 61.6 (61.53-65.54) | 61.63 (61.53-65.93) | 63.04 (62.04-67.77) | 67.87 (65-68.58) |
| matvec | down N=2560 K=10240 B=1 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 240.3 (225.6-241.1) | 243.8 (239.2-252) | 246.7 (232.8-247.3) | 209.8 (206-220) |
| matvec | down N=2560 K=10240 B=1 kind=device ld=ldg verify=ok | stream_us | us | 61.36 (61.16-65.37) | 60.48 (58.51-61.65) | 59.77 (59.63-63.35) | 70.28 (67.04-71.57) |
| matvec | down N=2560 K=10240 B=1 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 250.5 (249.7-250.6) | 253.5 (242.1-254) | 248.9 (241.4-250) | 221 (219.4-226.7) |
| matvec | down N=2560 K=10240 B=1 kind=device ld=ldg verify=ok | graph_us | us | 58.86 (58.85-59.04) | 58.18 (58.05-60.91) | 59.25 (58.98-61.07) | 66.72 (65.04-67.21) |
| matvec | down N=2560 K=10240 B=1 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 242.8 (221.2-243.1) | 249 (233.4-250.7) | 247.2 (230.5-248.7) | 224.1 (224.1-224.6) |
| matvec | down N=2560 K=10240 B=1 kind=device ld=ldcs verify=ok | stream_us | us | 60.73 (60.65-66.65) | 59.21 (58.81-63.18) | 59.64 (59.3-63.97) | 65.79 (65.65-65.81) |
| matvec | down N=2560 K=10240 B=1 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 250.3 (248.3-250.6) | 251.1 (250.5-251.5) | 249.5 (249.2-249.8) | 220.2 (216.6-228.3) |
| matvec | down N=2560 K=10240 B=1 kind=device ld=ldcs verify=ok | graph_us | us | 58.91 (58.84-59.39) | 58.72 (58.64-58.87) | 59.09 (59.03-59.17) | 66.97 (64.58-68.08) |
| matvec | down N=2560 K=10240 B=8 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 224.5 (202.2-227.9) | 219.4 (206.6-232.8) | 231.8 (215.3-232.4) | 217.5 (217.4-217.9) |
| matvec | down N=2560 K=10240 B=8 kind=device ld=ldg verify=ok | stream_us | us | 65.68 (64.69-72.91) | 67.2 (63.34-71.38) | 63.62 (63.45-68.48) | 67.81 (67.66-67.81) |
| matvec | down N=2560 K=10240 B=8 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 221.8 (212.1-235.4) | 230 (209.2-236.5) | 231.8 (206.9-234.4) | 211.2 (201.9-224.6) |
| matvec | down N=2560 K=10240 B=8 kind=device ld=ldg verify=ok | graph_us | us | 66.49 (62.63-69.52) | 64.1 (62.36-70.49) | 63.6 (62.91-71.27) | 69.81 (65.66-73.02) |
| matvec | down N=2560 K=10240 B=8 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 230.5 (220.4-230.6) | 233.9 (218.2-234) | 233.9 (201.6-234.1) | 207.8 (197-218.9) |
| matvec | down N=2560 K=10240 B=8 kind=device ld=ldcs verify=ok | stream_us | us | 63.99 (63.94-66.9) | 63.04 (63.01-67.59) | 63.04 (62.99-73.13) | 70.95 (67.36-74.87) |
| matvec | down N=2560 K=10240 B=8 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 236.5 (220.2-236.7) | 237.8 (233.2-238) | 235.5 (235.4-235.8) | 216.6 (210.1-225) |
| matvec | down N=2560 K=10240 B=8 kind=device ld=ldcs verify=ok | graph_us | us | 62.36 (62.3-66.96) | 62.01 (61.96-63.22) | 62.6 (62.55-62.64) | 68.07 (65.53-70.18) |
| matvec | lm_head N=151936 K=2048 B=1 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 258.2 (255.9-262.5) | 261.1 (257.9-263.4) | 257.9 (253.9-261.7) |  |
| matvec | lm_head N=151936 K=2048 B=1 kind=device ld=ldg verify=ok | stream_us | us | 677.8 (666.8-684.1) | 670.4 (664.5-678.6) | 678.6 (668.9-689.3) |  |
| matvec | lm_head N=151936 K=2048 B=1 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 261.2 (258.1-263.5) | 264.8 (259-264.9) | 261.9 (257.1-262) |  |
| matvec | lm_head N=151936 K=2048 B=1 kind=device ld=ldg verify=ok | graph_us | us | 670.1 (664.2-678.1) | 661.1 (660.7-675.8) | 668.2 (668.1-680.8) |  |
| matvec | lm_head N=151936 K=2048 B=1 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 266.2 (266.1-266.9) | 264.9 (264.6-265) | 264.7 (262.8-264.7) |  |
| matvec | lm_head N=151936 K=2048 B=1 kind=device ld=ldcs verify=ok | stream_us | us | 657.4 (655.9-657.7) | 660.8 (660.5-661.4) | 661.2 (661.1-666) |  |
| matvec | lm_head N=151936 K=2048 B=1 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 267.1 (261-267.2) | 265.1 (260.2-265.3) | 265.1 (260.4-265.1) |  |
| matvec | lm_head N=151936 K=2048 B=1 kind=device ld=ldcs verify=ok | graph_us | us | 655.3 (655-670.6) | 660.3 (659.8-672.6) | 660.3 (660.2-672.2) |  |
| matvec | lm_head N=151936 K=2048 B=8 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 245.9 (242.8-250.5) | 246.6 (243-250.3) | 245 (240.6-249.3) |  |
| matvec | lm_head N=151936 K=2048 B=8 kind=device ld=ldg verify=ok | stream_us | us | 711.8 (698.7-720.9) | 709.6 (699.3-720.2) | 714.3 (702.2-727.5) |  |
| matvec | lm_head N=151936 K=2048 B=8 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 248.7 (244.9-251.3) | 249.9 (243.9-250.6) | 249.7 (245.9-249.7) |  |
| matvec | lm_head N=151936 K=2048 B=8 kind=device ld=ldg verify=ok | graph_us | us | 703.8 (696.6-714.7) | 700.4 (698.6-717.6) | 701.1 (700.9-711.9) |  |
| matvec | lm_head N=151936 K=2048 B=8 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 254.5 (254.4-254.6) | 255.1 (255.1-255.3) | 254.4 (251.4-254.5) |  |
| matvec | lm_head N=151936 K=2048 B=8 kind=device ld=ldcs verify=ok | stream_us | us | 687.9 (687.5-688.1) | 686.1 (685.6-686.2) | 687.9 (687.6-696.1) |  |
| matvec | lm_head N=151936 K=2048 B=8 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 255.2 (252-255.3) | 254 (249.3-255.9) | 254.9 (248.8-255.1) |  |
| matvec | lm_head N=151936 K=2048 B=8 kind=device ld=ldcs verify=ok | graph_us | us | 685.7 (685.6-694.6) | 689.1 (683.9-702) | 686.7 (686.2-703.5) |  |
| matvec | up N=10240 K=2560 B=1 kind=hostreg ld=ldg verify=ok | stream_GBps | GB/s | 160.4 (156.3-160.8) | 164.6 (164.4-164.9) | 163.5 (156.9-164.3) |  |
| matvec | up N=10240 K=2560 B=1 kind=hostreg ld=ldg verify=ok | stream_us | us | 91.9 (91.69-94.33) | 89.58 (89.44-89.71) | 90.21 (89.75-93.98) |  |
| matvec | up N=10240 K=2560 B=1 kind=hostreg ld=ldg verify=ok | graph_GBps | GB/s | 164 (152.7-164.1) | 164.7 (164.5-165) | 164.3 (159.5-164.6) |  |
| matvec | up N=10240 K=2560 B=1 kind=hostreg ld=ldg verify=ok | graph_us | us | 89.92 (89.88-96.59) | 89.52 (89.39-89.64) | 89.75 (89.57-92.46) |  |
| matvec | up N=10240 K=2560 B=1 kind=hostreg ld=ldcs verify=ok | stream_GBps | GB/s | 159.5 (159.4-159.8) | 163.6 (154.2-163.7) | 162.9 (161.6-163.3) |  |
| matvec | up N=10240 K=2560 B=1 kind=hostreg ld=ldcs verify=ok | stream_us | us | 92.45 (92.29-92.53) | 90.16 (90.06-95.63) | 90.51 (90.31-91.22) |  |
| matvec | up N=10240 K=2560 B=1 kind=hostreg ld=ldcs verify=ok | graph_GBps | GB/s | 163.3 (163.2-163.4) | 163.7 (163.5-163.8) | 163.4 (153.4-163.9) |  |
| matvec | up N=10240 K=2560 B=1 kind=hostreg ld=ldcs verify=ok | graph_us | us | 90.31 (90.24-90.38) | 90.07 (90-90.21) | 90.25 (89.98-96.12) |  |
| matvec | up N=10240 K=2560 B=8 kind=hostreg ld=ldg verify=ok | stream_GBps | GB/s | 150.3 (142.2-154.7) | 157.5 (146.1-159.4) | 151.3 (149.9-157.6) |  |
| matvec | up N=10240 K=2560 B=8 kind=hostreg ld=ldg verify=ok | stream_us | us | 98.08 (95.35-103.7) | 93.63 (92.52-100.9) | 97.46 (93.56-98.39) |  |
| matvec | up N=10240 K=2560 B=8 kind=hostreg ld=ldg verify=ok | graph_GBps | GB/s | 158.8 (145.8-158.9) | 153.1 (148.9-159.5) | 157.1 (145.4-159.1) |  |
| matvec | up N=10240 K=2560 B=8 kind=hostreg ld=ldg verify=ok | graph_us | us | 92.87 (92.79-101.2) | 96.34 (92.44-99.05) | 93.85 (92.69-101.4) |  |
| matvec | up N=10240 K=2560 B=8 kind=hostreg ld=ldcs verify=ok | stream_GBps | GB/s | 149.2 (143.1-149.5) | 152 (141.7-152.6) | 151.9 (151.8-152) |  |
| matvec | up N=10240 K=2560 B=8 kind=hostreg ld=ldcs verify=ok | stream_us | us | 98.84 (98.66-103) | 97 (96.64-104.1) | 97.06 (97.01-97.11) |  |
| matvec | up N=10240 K=2560 B=8 kind=hostreg ld=ldcs verify=ok | graph_GBps | GB/s | 152.3 (140.7-152.6) | 152.5 (146.9-153) | 151.6 (141.4-152.6) |  |
| matvec | up N=10240 K=2560 B=8 kind=hostreg ld=ldcs verify=ok | graph_us | us | 96.82 (96.65-104.8) | 96.72 (96.41-100.4) | 97.25 (96.6-104.3) |  |
| matvec | up N=10240 K=2560 B=1 kind=pageable ld=ldg verify=ok | stream_GBps | GB/s | 160.5 (152.7-160.9) | 164.4 (157.4-164.8) | 164.1 (156.5-164.3) |  |
| matvec | up N=10240 K=2560 B=1 kind=pageable ld=ldg verify=ok | stream_us | us | 91.88 (91.65-96.57) | 89.68 (89.47-93.7) | 89.87 (89.77-94.24) |  |
| matvec | up N=10240 K=2560 B=1 kind=pageable ld=ldg verify=ok | graph_GBps | GB/s | 164.2 (164-164.3) | 164.5 (157.5-164.9) | 164 (156-164.6) |  |
| matvec | up N=10240 K=2560 B=1 kind=pageable ld=ldg verify=ok | graph_us | us | 89.83 (89.72-89.89) | 89.63 (89.42-93.63) | 89.9 (89.59-94.54) |  |
| matvec | up N=10240 K=2560 B=1 kind=pageable ld=ldcs verify=ok | stream_GBps | GB/s | 159.6 (151.8-159.9) | 163.5 (163.4-163.9) | 163.4 (162.8-163.6) |  |
| matvec | up N=10240 K=2560 B=1 kind=pageable ld=ldcs verify=ok | stream_us | us | 92.41 (92.24-97.15) | 90.17 (89.94-90.23) | 90.22 (90.14-90.57) |  |
| matvec | up N=10240 K=2560 B=1 kind=pageable ld=ldcs verify=ok | graph_GBps | GB/s | 163.1 (162-163.3) | 163.6 (163.4-163.9) | 163.6 (163.3-163.7) |  |
| matvec | up N=10240 K=2560 B=1 kind=pageable ld=ldcs verify=ok | graph_us | us | 90.43 (90.29-91.02) | 90.13 (89.96-90.26) | 90.15 (90.06-90.3) |  |
| matvec | up N=10240 K=2560 B=8 kind=pageable ld=ldg verify=ok | stream_GBps | GB/s | 148.1 (134.5-154.4) | 152.5 (150.2-158.5) | 156.9 (145.5-158) |  |
| matvec | up N=10240 K=2560 B=8 kind=pageable ld=ldg verify=ok | stream_us | us | 99.56 (95.49-109.6) | 96.66 (93.02-98.14) | 93.97 (93.34-101.4) |  |
| matvec | up N=10240 K=2560 B=8 kind=pageable ld=ldg verify=ok | graph_GBps | GB/s | 155.6 (146.8-158) | 150.2 (145.2-159.2) | 158 (144.2-158.3) |  |
| matvec | up N=10240 K=2560 B=8 kind=pageable ld=ldg verify=ok | graph_us | us | 94.74 (93.34-100.5) | 98.18 (92.6-101.6) | 93.35 (93.16-102.3) |  |
| matvec | up N=10240 K=2560 B=8 kind=pageable ld=ldcs verify=ok | stream_GBps | GB/s | 148.5 (140.1-149.5) | 152.4 (145.8-152.7) | 151.9 (141.5-152.5) |  |
| matvec | up N=10240 K=2560 B=8 kind=pageable ld=ldcs verify=ok | stream_us | us | 99.31 (98.64-105.2) | 96.74 (96.55-101.1) | 97.04 (96.7-104.2) |  |
| matvec | up N=10240 K=2560 B=8 kind=pageable ld=ldcs verify=ok | graph_GBps | GB/s | 152.4 (142-152.7) | 152.7 (151.1-152.8) | 152.3 (140.6-152.6) |  |
| matvec | up N=10240 K=2560 B=8 kind=pageable ld=ldcs verify=ok | graph_us | us | 96.74 (96.55-103.8) | 96.54 (96.47-97.58) | 96.83 (96.62-104.8) |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 245.4 (229.9-246.6) | 246.8 (238.9-255.8) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=device ld=ldg verify=ok | stream_us | us | 60.1 (59.79-64.14) | 59.75 (57.64-61.72) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 244.9 (238-250.6) | 256.9 (240.5-258.2) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=device ld=ldg verify=ok | graph_us | us | 60.2 (58.84-61.95) | 57.41 (57.1-61.32) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 242.2 (231.7-246.9) | 253.1 (236.6-255.8) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=device ld=ldcs verify=ok | stream_us | us | 60.88 (59.73-63.63) | 58.25 (57.64-62.31) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 255.1 (232.1-255.5) | 254.5 (253.3-254.8) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=device ld=ldcs verify=ok | graph_us | us | 57.81 (57.71-63.54) | 57.95 (57.86-58.21) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 231 (211.6-232.1) | 221.9 (219.2-233) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=device ld=ldg verify=ok | stream_us | us | 63.84 (63.53-69.69) | 66.46 (63.29-67.26) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 228.1 (225.5-239.5) | 227.1 (215.3-236.4) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=device ld=ldg verify=ok | graph_us | us | 64.64 (61.57-65.39) | 64.93 (62.39-68.49) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 231.9 (211.4-233.1) | 232.5 (213.4-232.9) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=device ld=ldcs verify=ok | stream_us | us | 63.59 (63.25-69.75) | 63.43 (63.32-69.11) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 239.6 (239.3-239.7) | 238.6 (220.5-239.2) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=device ld=ldcs verify=ok | graph_us | us | 61.55 (61.5-61.62) | 61.81 (61.64-66.86) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=1 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 240.5 (226.7-240.7) | 241.6 (225-251.6) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=1 kind=device ld=ldg verify=ok | stream_us | us | 61.32 (61.26-65.03) | 61.04 (58.6-65.54) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=1 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 247.8 (233.1-250.4) | 253.1 (239-254.2) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=1 kind=device ld=ldg verify=ok | graph_us | us | 59.5 (58.88-63.27) | 58.25 (58-61.69) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=1 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 242.7 (222.5-243) | 250.2 (233-250.8) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=1 kind=device ld=ldcs verify=ok | stream_us | us | 60.76 (60.69-66.28) | 58.94 (58.79-63.28) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=1 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 250.1 (233.1-250.5) | 250.5 (232.8-251.5) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=1 kind=device ld=ldcs verify=ok | graph_us | us | 58.97 (58.85-63.25) | 58.86 (58.62-63.33) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=8 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 226.8 (205.4-226.9) | 218.6 (212.5-235) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=8 kind=device ld=ldg verify=ok | stream_us | us | 65.03 (64.98-71.78) | 67.47 (62.74-69.38) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=8 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 229.7 (213.2-235.5) | 236.5 (210.4-236.5) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=8 kind=device ld=ldg verify=ok | graph_us | us | 64.21 (62.62-69.16) | 62.36 (62.34-70.07) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=8 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 230.5 (208.5-230.5) | 236.8 (221.3-237) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=8 kind=device ld=ldcs verify=ok | stream_us | us | 63.98 (63.97-70.71) | 62.27 (62.22-66.63) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=8 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 236.5 (218.4-236.8) | 237.2 (236.9-237.3) |  |  |
| matvec_sm121a | down N=2560 K=10240 B=8 kind=device ld=ldcs verify=ok | graph_us | us | 62.35 (62.28-67.51) | 62.17 (62.14-62.24) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=1 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 259.1 (255.5-262.5) | 261.7 (258.9-264.7) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=1 kind=device ld=ldg verify=ok | stream_us | us | 675.6 (666.9-685) | 668.8 (661.2-676.2) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=1 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 263.3 (258.6-263.4) | 264.8 (259.5-264.9) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=1 kind=device ld=ldg verify=ok | graph_us | us | 664.9 (664.5-676.9) | 660.9 (660.7-674.4) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=1 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 265.6 (265.5-266.1) | 265.3 (260.5-265.4) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=1 kind=device ld=ldcs verify=ok | stream_us | us | 659 (657.7-659.1) | 659.7 (659.5-671.9) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=1 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 266.5 (266.5-266.7) | 265.4 (260.8-265.7) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=1 kind=device ld=ldcs verify=ok | graph_us | us | 656.7 (656.4-656.9) | 659.4 (658.9-671) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=8 kind=device ld=ldg verify=ok | stream_GBps | GB/s | 246.2 (242.5-250.1) | 246 (241.8-247.7) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=8 kind=device ld=ldg verify=ok | stream_us | us | 711 (699.8-721.8) | 711.4 (706.6-723.7) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=8 kind=device ld=ldg verify=ok | graph_GBps | GB/s | 250.9 (242.9-251) | 250.4 (246.4-250.6) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=8 kind=device ld=ldg verify=ok | graph_us | us | 697.7 (697.4-720.6) | 698.9 (698.5-710.5) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=8 kind=device ld=ldcs verify=ok | stream_GBps | GB/s | 254 (249.4-254.1) | 255.3 (251.2-255.4) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=8 kind=device ld=ldcs verify=ok | stream_us | us | 689 (688.9-701.9) | 685.7 (685.4-696.7) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=8 kind=device ld=ldcs verify=ok | graph_GBps | GB/s | 254.9 (254.9-255) | 256.1 (251.9-256.2) |  |  |
| matvec_sm121a | lm_head N=151936 K=2048 B=8 kind=device ld=ldcs verify=ok | graph_us | us | 686.7 (686.4-686.7) | 683.4 (683.3-694.7) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=hostreg ld=ldg verify=ok | stream_GBps | GB/s | 154.4 (151.1-161) | 164.6 (156.3-165) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=hostreg ld=ldg verify=ok | stream_us | us | 95.47 (91.61-97.62) | 89.6 (89.39-94.35) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=hostreg ld=ldg verify=ok | graph_GBps | GB/s | 164.1 (163.9-164.2) | 164.7 (164.7-164.9) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=hostreg ld=ldg verify=ok | graph_us | us | 89.85 (89.82-89.97) | 89.52 (89.39-89.55) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=hostreg ld=ldcs verify=ok | stream_GBps | GB/s | 159.6 (159.4-159.8) | 163.4 (152.8-163.9) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=hostreg ld=ldcs verify=ok | stream_us | us | 92.38 (92.27-92.53) | 90.26 (89.99-96.53) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=hostreg ld=ldcs verify=ok | graph_GBps | GB/s | 163.3 (163-163.5) | 163.9 (163.5-164) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=hostreg ld=ldcs verify=ok | graph_us | us | 90.3 (90.2-90.44) | 89.96 (89.93-90.17) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=hostreg ld=ldg verify=ok | stream_GBps | GB/s | 154.5 (143.4-154.8) | 157.8 (147.5-159.1) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=hostreg ld=ldg verify=ok | stream_us | us | 95.44 (95.27-102.8) | 93.45 (92.66-99.96) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=hostreg ld=ldg verify=ok | graph_GBps | GB/s | 159 (152-159.2) | 158.1 (146.2-159.2) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=hostreg ld=ldg verify=ok | graph_us | us | 92.75 (92.65-97.01) | 93.26 (92.64-100.9) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=hostreg ld=ldcs verify=ok | stream_GBps | GB/s | 148 (138.2-150) | 147.2 (145.8-152.5) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=hostreg ld=ldcs verify=ok | stream_us | us | 99.63 (98.28-106.7) | 100.2 (96.69-101.1) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=hostreg ld=ldcs verify=ok | graph_GBps | GB/s | 152.5 (146.3-152.8) | 152.6 (152.3-152.9) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=hostreg ld=ldcs verify=ok | graph_us | us | 96.71 (96.47-100.8) | 96.62 (96.47-96.8) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=pageable ld=ldg verify=ok | stream_GBps | GB/s | 160.6 (160.4-160.9) | 164.5 (164.2-164.6) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=pageable ld=ldg verify=ok | stream_us | us | 91.79 (91.64-91.95) | 89.65 (89.56-89.81) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=pageable ld=ldg verify=ok | graph_GBps | GB/s | 164.1 (163.8-164.2) | 164.7 (164.5-164.9) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=pageable ld=ldg verify=ok | graph_us | us | 89.88 (89.8-90.01) | 89.55 (89.42-89.66) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=pageable ld=ldcs verify=ok | stream_GBps | GB/s | 159.6 (159.3-159.9) | 163.5 (163.2-163.9) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=pageable ld=ldcs verify=ok | stream_us | us | 92.37 (92.21-92.57) | 90.18 (89.98-90.36) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=pageable ld=ldcs verify=ok | graph_GBps | GB/s | 163.1 (154.5-163.4) | 163.9 (163.5-164.1) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=1 kind=pageable ld=ldcs verify=ok | graph_us | us | 90.39 (90.26-95.44) | 89.94 (89.87-90.16) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=pageable ld=ldg verify=ok | stream_GBps | GB/s | 150.1 (148.8-155.9) | 152.6 (145.1-158.2) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=pageable ld=ldg verify=ok | stream_us | us | 98.26 (94.56-99.07) | 96.63 (93.2-101.6) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=pageable ld=ldg verify=ok | graph_GBps | GB/s | 155.8 (145-158.9) | 153.1 (148.4-159.1) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=pageable ld=ldg verify=ok | graph_us | us | 94.62 (92.8-101.7) | 96.33 (92.68-99.4) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=pageable ld=ldcs verify=ok | stream_GBps | GB/s | 149.3 (138.3-149.6) | 152.4 (141.3-152.5) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=pageable ld=ldcs verify=ok | stream_us | us | 98.76 (98.54-106.6) | 96.78 (96.66-104.4) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=pageable ld=ldcs verify=ok | graph_GBps | GB/s | 152.6 (152.4-152.7) | 152.5 (147-152.7) |  |  |
| matvec_sm121a | up N=10240 K=2560 B=8 kind=pageable ld=ldcs verify=ok | graph_us | us | 96.6 (96.56-96.73) | 96.68 (96.56-100.3) |  |  |

### matvec_moe

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | ota-580.178-k7.0-ctr-umd620-cu13.0/13.0 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|---|
| matvec | moe_gate_up E=512 Ne=1024 K=2048 topk=10 B=1 uniq_experts=10.0 | stream_GBps | GB/s | 236.7 (215.8-242.8) | 248 (226.3-256.1) | 246.6 (221-250.2) | 229.1 (228.7-229.7) |
| matvec | moe_gate_up E=512 Ne=1024 K=2048 topk=10 B=1 uniq_experts=10.0 | us_per_layer | us | 49.84 (48.58-54.67) | 47.57 (46.05-52.14) | 47.84 (47.16-53.37) | 51.5 (51.36-51.58) |
| matvec | moe_gate_up E=512 Ne=1024 K=2048 topk=10 B=8 uniq_experts=74.6 | stream_GBps | GB/s | 257.4 (248.7-258.5) | 259.8 (255.5-260.1) | 259.9 (252.1-260.2) |  |
| matvec | moe_gate_up E=512 Ne=1024 K=2048 topk=10 B=8 uniq_experts=74.6 | us_per_layer | us | 341.7 (340.2-353.7) | 338.6 (338.2-344.2) | 338.4 (338.1-348.9) |  |
| matvec | moe_down E=512 Ne=2048 K=512 topk=10 B=1 uniq_experts=10.0 | stream_GBps | GB/s | 219.9 (193.3-220.8) | 237.4 (226.2-238.5) | 230 (228.4-231.4) | 208.8 (207.9-208.9) |
| matvec | moe_down E=512 Ne=2048 K=512 topk=10 B=1 uniq_experts=10.0 | us_per_layer | us | 26.83 (26.71-30.52) | 24.85 (24.73-26.07) | 25.64 (25.49-25.83) | 28.24 (28.24-28.37) |
| matvec | moe_down E=512 Ne=2048 K=512 topk=10 B=8 uniq_experts=74.8 | stream_GBps | GB/s | 241.9 (230.2-242.3) | 235.3 (227-240.6) | 235.3 (227.2-241) |  |
| matvec | moe_down E=512 Ne=2048 K=512 topk=10 B=8 uniq_experts=74.8 | us_per_layer | us | 182.4 (182.1-191.6) | 187.5 (183.4-194.4) | 187.5 (183.1-194.2) |  |
| matvec_sm121a | moe_gate_up E=512 Ne=1024 K=2048 topk=10 B=1 uniq_experts=10.0 | stream_GBps | GB/s | 242.9 (241.8-243.5) | 254.6 (253.2-255) |  |  |
| matvec_sm121a | moe_gate_up E=512 Ne=1024 K=2048 topk=10 B=1 uniq_experts=10.0 | us_per_layer | us | 48.58 (48.45-48.78) | 46.34 (46.27-46.6) |  |  |
| matvec_sm121a | moe_gate_up E=512 Ne=1024 K=2048 topk=10 B=8 uniq_experts=74.6 | stream_GBps | GB/s | 258.2 (250.9-258.8) | 259.6 (252.9-259.8) |  |  |
| matvec_sm121a | moe_gate_up E=512 Ne=1024 K=2048 topk=10 B=8 uniq_experts=74.6 | us_per_layer | us | 340.7 (339.9-350.6) | 338.8 (338.6-347.8) |  |  |
| matvec_sm121a | moe_down E=512 Ne=2048 K=512 topk=10 B=1 uniq_experts=10.0 | stream_GBps | GB/s | 217.2 (216.8-218.9) | 235.4 (234.2-235.9) |  |  |
| matvec_sm121a | moe_down E=512 Ne=2048 K=512 topk=10 B=1 uniq_experts=10.0 | us_per_layer | us | 27.15 (26.94-27.21) | 25.05 (25-25.18) |  |  |
| matvec_sm121a | moe_down E=512 Ne=2048 K=512 topk=10 B=8 uniq_experts=74.8 | stream_GBps | GB/s | 235 (224.8-237.5) | 234.9 (227.8-240.5) |  |  |
| matvec_sm121a | moe_down E=512 Ne=2048 K=512 topk=10 B=8 uniq_experts=74.8 | us_per_layer | us | 187.7 (185.7-196.2) | 187.8 (183.4-193.7) |  |  |
| matvec | moe_gate_up E=512 Ne=1024 K=2048 topk=10 B=8 uniq_experts=74.7 | stream_GBps | GB/s |  |  |  | 246.3 (241.9-247.7) |
| matvec | moe_gate_up E=512 Ne=1024 K=2048 topk=10 B=8 uniq_experts=74.7 | us_per_layer | us |  |  |  | 358 (355.9-364.4) |
| matvec | moe_down E=512 Ne=2048 K=512 topk=10 B=8 uniq_experts=74.5 | stream_GBps | GB/s |  |  |  | 223.6 (219.4-224.5) |
| matvec | moe_down E=512 Ne=2048 K=512 topk=10 B=8 uniq_experts=74.5 | us_per_layer | us |  |  |  | 196.5 (195.7-200.2) |

### latency

| run | params | metric | unit | ota-580.178-k7.0/13.0 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|
| membw | kind=device ws=16KiB | ns_per_load | ns | 17.96 (17.92-18.33) |  |
| membw | kind=device ws=64KiB | ns_per_load | ns | 20.17 (20.16-20.21) | 19.92 (19.9-20.47) |
| membw | kind=device ws=128KiB | ns_per_load | ns | 111.3 (110.8-111.5) |  |
| membw | kind=device ws=256KiB | ns_per_load | ns | 135.8 (135.8-143) |  |
| membw | kind=device ws=1MiB | ns_per_load | ns | 135.9 (135.8-144.9) |  |
| membw | kind=device ws=4MiB | ns_per_load | ns | 135.7 (135.7-135.7) | 133.4 (133.4-133.4) |
| membw | kind=device ws=8MiB | ns_per_load | ns | 135.7 (135.7-135.7) |  |
| membw | kind=device ws=16MiB | ns_per_load | ns | 137.7 (137.6-138.9) |  |
| membw | kind=device ws=24MiB | ns_per_load | ns | 223.4 (222.4-227.7) |  |
| membw | kind=device ws=32MiB | ns_per_load | ns | 260 (259.5-262.6) |  |
| membw | kind=device ws=64MiB | ns_per_load | ns | 271.6 (271.3-274.2) | 272.1 (271.9-272.2) |
| membw | kind=device ws=256MiB | ns_per_load | ns | 282.4 (282.2-285.3) |  |
| membw | kind=device ws=1GiB | ns_per_load | ns | 284.6 (284.3-287) | 281.5 (281.4-281.6) |
| membw | kind=hostreg ws=4MiB | ns_per_load | ns | 139.6 (139.5-140.2) | 137.2 (137.2-137.3) |
| membw | kind=hostreg ws=8MiB | ns_per_load | ns | 136.8 (136.7-146.8) |  |
| membw | kind=hostreg ws=16MiB | ns_per_load | ns | 279.8 (279.6-346.6) |  |
| membw | kind=hostreg ws=24MiB | ns_per_load | ns | 395 (394.5-400.6) |  |
| membw | kind=hostreg ws=32MiB | ns_per_load | ns | 400.4 (399.3-403) |  |
| membw | kind=hostreg ws=64MiB | ns_per_load | ns | 397.3 (396.6-400.8) | 395.3 (395.2-395.4) |
| membw | kind=hostreg ws=256MiB | ns_per_load | ns | 396.3 (395.5-398) |  |
| membw | kind=hostreg ws=1GiB | ns_per_load | ns | 401.7 (401.5-404.9) | 400.5 (400.4-400.5) |
| membw | kind=pageable ws=4MiB | ns_per_load | ns | 135.2 (135.1-135.2) | 137.2 (137.2-137.4) |
| membw | kind=pageable ws=8MiB | ns_per_load | ns | 135.1 (135.1-135.2) |  |
| membw | kind=pageable ws=16MiB | ns_per_load | ns | 267.1 (266.6-325.9) |  |
| membw | kind=pageable ws=24MiB | ns_per_load | ns | 395.4 (395.3-398.8) |  |
| membw | kind=pageable ws=32MiB | ns_per_load | ns | 399 (398.2-401.4) |  |
| membw | kind=pageable ws=64MiB | ns_per_load | ns | 396.6 (396.4-399.1) | 396.4 (396.4-396.8) |
| membw | kind=pageable ws=256MiB | ns_per_load | ns | 396.5 (396.3-398.9) |  |
| membw | kind=pageable ws=1GiB | ns_per_load | ns | 401.5 (401.5-404.7) | 400.6 (400.5-401.1) |

### memcpy

| run | params | metric | unit | ota-580.178-k7.0/13.0 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|
| membw | D2D size=64MiB | GBps | GB/s | 121.6 (121.3-121.9) | 111.8 (111.7-112.4) |
| membw | H2D_hostreg size=64MiB | GBps | GB/s | 59.42 (59.33-59.45) | 59.53 (59.52-59.53) |
| membw | D2H_hostreg size=64MiB | GBps | GB/s | 59.62 (59.21-59.65) | 59.57 (59.56-59.58) |
| membw | H2D_pageable size=64MiB | GBps | GB/s | 59.37 (59.35-59.38) | 59.48 (59.48-59.5) |
| membw | D2H_pageable size=64MiB | GBps | GB/s | 59.74 (59.35-59.79) | 59.59 (59.56-59.61) |
| membw | D2D size=1GiB | GBps | GB/s | 122.7 (117.9-123) | 113.5 (113.5-113.6) |
| membw | H2D_hostreg size=1GiB | GBps | GB/s | 59.9 (57.88-59.92) | 59.92 (59.92-59.92) |
| membw | D2H_hostreg size=1GiB | GBps | GB/s | 59.91 (58.05-59.91) | 59.88 (59.88-59.91) |
| membw | H2D_pageable size=1GiB | GBps | GB/s | 59.88 (59.87-59.88) | 59.92 (59.92-59.92) |
| membw | D2H_pageable size=1GiB | GBps | GB/s | 59.91 (59.9-59.94) | 59.89 (59.89-59.92) |

### membw

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|
| membw | kind=device size=1MiB | read_GBps | GB/s | 9088 (9028-9103) |  | 9027 (8909-9030) |
| membw | kind=device size=1MiB | write_GBps | GB/s | 880.5 (849.2-881.7) |  | 908.4 (908.2-909.4) |
| membw | kind=device size=1MiB | copy_GBps(r+w) | GB/s | 1688 (1687-1691) |  | 1854 (1766-1855) |
| membw | kind=device size=2MiB | read_GBps | GB/s | 1.324e+04 (1.322e+04-1.327e+04) |  |  |
| membw | kind=device size=2MiB | write_GBps | GB/s | 984.7 (942.1-987.6) |  |  |
| membw | kind=device size=2MiB | copy_GBps(r+w) | GB/s | 2159 (1986-2161) |  |  |
| membw | kind=device size=4MiB | read_GBps | GB/s | 7428 (6922-8456) |  |  |
| membw | kind=device size=4MiB | write_GBps | GB/s | 1000 (908.2-1003) |  |  |
| membw | kind=device size=4MiB | copy_GBps(r+w) | GB/s | 1879 (1872-1880) |  |  |
| membw | kind=device size=8MiB | read_GBps | GB/s | 9408 (9357-9620) |  | 8140 (7860-8352) |
| membw | kind=device size=8MiB | write_GBps | GB/s | 1013 (941.5-1017) |  | 1019 (1017-1019) |
| membw | kind=device size=8MiB | copy_GBps(r+w) | GB/s | 1844 (1839-1844) |  | 954.3 (880.5-955.4) |
| membw | kind=device size=12MiB | read_GBps | GB/s | 2281 (2245-2326) |  |  |
| membw | kind=device size=12MiB | write_GBps | GB/s | 996.2 (870.8-1008) |  |  |
| membw | kind=device size=12MiB | copy_GBps(r+w) | GB/s | 487.7 (459.8-496.7) |  |  |
| membw | kind=device size=16MiB | read_GBps | GB/s | 2049 (2048-2054) |  | 2131 (2095-2131) |
| membw | kind=device size=16MiB | write_GBps | GB/s | 717.4 (646.8-720.9) |  | 481.7 (429.2-486.9) |
| membw | kind=device size=16MiB | copy_GBps(r+w) | GB/s | 259.1 (253.6-263.2) |  | 324.8 (324.6-325.1) |
| membw | kind=device size=20MiB | read_GBps | GB/s | 1936 (1916-1938) |  |  |
| membw | kind=device size=20MiB | write_GBps | GB/s | 349.1 (333.2-369.4) |  |  |
| membw | kind=device size=20MiB | copy_GBps(r+w) | GB/s | 277.1 (265-277.4) |  |  |
| membw | kind=device size=24MiB | read_GBps | GB/s | 1851 (1598-1876) |  | 1428 (1425-1429) |
| membw | kind=device size=24MiB | write_GBps | GB/s | 309.4 (290.9-310.3) |  | 274.8 (273.8-274.8) |
| membw | kind=device size=24MiB | copy_GBps(r+w) | GB/s | 273.9 (266.7-274.4) |  | 230.9 (229.3-231.1) |
| membw | kind=device size=28MiB | read_GBps | GB/s | 625.9 (596.6-647.5) |  |  |
| membw | kind=device size=28MiB | write_GBps | GB/s | 257.1 (245.8-258.5) |  |  |
| membw | kind=device size=28MiB | copy_GBps(r+w) | GB/s | 243 (242.8-243.1) |  |  |
| membw | kind=device size=32MiB | read_GBps | GB/s | 344 (341.8-346.2) |  | 390.4 (385.4-390.8) |
| membw | kind=device size=32MiB | write_GBps | GB/s | 232.6 (232.4-232.9) |  | 224.7 (219.5-225.1) |
| membw | kind=device size=32MiB | copy_GBps(r+w) | GB/s | 231.4 (224.7-232) |  | 220.6 (220.2-220.7) |
| membw | kind=device size=48MiB | read_GBps | GB/s | 301.7 (301.4-302.3) |  |  |
| membw | kind=device size=48MiB | write_GBps | GB/s | 201.4 (201.3-201.7) |  |  |
| membw | kind=device size=48MiB | copy_GBps(r+w) | GB/s | 227.2 (227-227.3) |  |  |
| membw | kind=device size=64MiB | read_GBps | GB/s | 297.5 (289.7-297.6) |  | 289.2 (289-289.2) |
| membw | kind=device size=64MiB | write_GBps | GB/s | 199.1 (198.7-199.4) |  | 199.2 (199.2-199.3) |
| membw | kind=device size=64MiB | copy_GBps(r+w) | GB/s | 225.5 (225.3-225.8) |  | 216.1 (216-216.5) |
| membw | kind=device size=128MiB | read_GBps | GB/s | 278.6 (268.9-279.5) |  |  |
| membw | kind=device size=128MiB | write_GBps | GB/s | 196.9 (196.8-197) |  |  |
| membw | kind=device size=128MiB | copy_GBps(r+w) | GB/s | 225.8 (225.6-226.3) |  |  |
| membw | kind=device size=256MiB | read_GBps | GB/s | 270.5 (260.4-270.9) |  |  |
| membw | kind=device size=256MiB | write_GBps | GB/s | 196.6 (196.5-196.7) |  |  |
| membw | kind=device size=256MiB | copy_GBps(r+w) | GB/s | 226 (225.8-226.3) |  |  |
| membw | kind=device size=512MiB | read_GBps | GB/s | 263.9 (262.6-264.7) |  |  |
| membw | kind=device size=512MiB | write_GBps | GB/s | 196.7 (196.6-196.8) |  |  |
| membw | kind=device size=512MiB | copy_GBps(r+w) | GB/s | 226.3 (226-226.3) |  |  |
| membw | kind=device size=1GiB | read_GBps | GB/s | 261.8 (252.7-262.5) |  | 238.7 (238.2-239) |
| membw | kind=device size=1GiB | write_GBps | GB/s | 196.7 (189.4-196.9) |  | 197.1 (197-197.3) |
| membw | kind=device size=1GiB | copy_GBps(r+w) | GB/s | 226 (225.8-226.6) |  | 216.6 (216.4-216.6) |
| membw | kind=device size=2GiB | read_GBps | GB/s | 261 (260.5-261.5) |  |  |
| membw | kind=device size=2GiB | write_GBps | GB/s | 194.3 (191.8-196.9) |  |  |
| membw | kind=device size=2GiB | copy_GBps(r+w) | GB/s | 225.2 (221.7-225.4) |  |  |
| membw | kind=device size=4GiB | read_GBps | GB/s | 259.1 (257.5-259.3) |  | 234.4 (232.1-235.4) |
| membw | kind=device size=4GiB | write_GBps | GB/s | 196.4 (188.3-196.7) |  | 196.7 (196.6-196.7) |
| membw | kind=device size=4GiB | copy_GBps(r+w) | GB/s | 224.9 (219.4-225) |  | 215.8 (215.6-216.1) |
| membw | kind=device size=8GiB | read_GBps | GB/s | 257.9 (253.6-258.5) |  |  |
| membw | kind=device size=8GiB | write_GBps | GB/s | 196.3 (192.4-196.4) |  |  |
| membw | kind=device size=8GiB | copy_GBps(r+w) | GB/s | 223.9 (221.9-224.2) |  |  |
| membw | kind=device size=16GiB | read_GBps | GB/s | 255.8 (253.8-256.6) |  |  |
| membw | kind=device size=16GiB | write_GBps | GB/s | 195.7 (193.4-196) |  |  |
| membw | kind=device size=16GiB | copy_GBps(r+w) | GB/s | 221.6 (221-222.7) |  |  |
| membw | kind=device size=32GiB | read_GBps | GB/s | 255.6 (254.2-255.8) |  |  |
| membw | kind=device size=32GiB | write_GBps | GB/s | 195 (194.3-195.3) |  |  |
| membw | kind=hostreg size=1MiB | read_GBps | GB/s | 9098 (9014-9103) |  | 8993 (8921-9032) |
| membw | kind=hostreg size=1MiB | write_GBps | GB/s | 786.6 (747.4-786.9) |  | 776.4 (776-776.4) |
| membw | kind=hostreg size=1MiB | copy_GBps(r+w) | GB/s | 1632 (1630-1634) |  | 1612 (1611-1612) |
| membw | kind=hostreg size=2MiB | read_GBps | GB/s | 1.325e+04 (1.322e+04-1.327e+04) |  |  |
| membw | kind=hostreg size=2MiB | write_GBps | GB/s | 899.8 (866.7-909) |  |  |
| membw | kind=hostreg size=2MiB | copy_GBps(r+w) | GB/s | 2138 (2136-2140) |  |  |
| membw | kind=hostreg size=4MiB | read_GBps | GB/s | 9949 (7859-1.01e+04) |  |  |
| membw | kind=hostreg size=4MiB | write_GBps | GB/s | 762.6 (690.8-764.6) |  |  |
| membw | kind=hostreg size=4MiB | copy_GBps(r+w) | GB/s | 2001 (1992-2003) |  |  |
| membw | kind=hostreg size=8MiB | read_GBps | GB/s | 7974 (7543-8315) |  | 8839 (8834-8872) |
| membw | kind=hostreg size=8MiB | write_GBps | GB/s | 536.1 (478.8-545.4) |  | 561.6 (552.6-562.3) |
| membw | kind=hostreg size=8MiB | copy_GBps(r+w) | GB/s | 326.4 (304.4-331.9) |  | 329.8 (318.3-331.3) |
| membw | kind=hostreg size=12MiB | read_GBps | GB/s | 2957 (2672-3037) |  |  |
| membw | kind=hostreg size=12MiB | write_GBps | GB/s | 349.3 (307.1-351.4) |  |  |
| membw | kind=hostreg size=12MiB | copy_GBps(r+w) | GB/s | 177.1 (170.7-178.3) |  |  |
| membw | kind=hostreg size=16MiB | read_GBps | GB/s | 274.2 (268.7-276.9) |  | 323.9 (322.2-324.1) |
| membw | kind=hostreg size=16MiB | write_GBps | GB/s | 167.8 (160.7-167.9) |  | 162.9 (162.8-163.1) |
| membw | kind=hostreg size=16MiB | copy_GBps(r+w) | GB/s | 171 (170.8-171.1) |  | 170.7 (170.7-170.8) |
| membw | kind=hostreg size=20MiB | read_GBps | GB/s | 188.1 (187.6-188.5) |  |  |
| membw | kind=hostreg size=20MiB | write_GBps | GB/s | 135.5 (131.3-135.7) |  |  |
| membw | kind=hostreg size=20MiB | copy_GBps(r+w) | GB/s | 167 (166.9-167.3) |  |  |
| membw | kind=hostreg size=24MiB | read_GBps | GB/s | 175.1 (169.5-175.2) |  | 168.6 (168-169.4) |
| membw | kind=hostreg size=24MiB | write_GBps | GB/s | 123.5 (123.4-123.6) |  | 124.5 (124-124.6) |
| membw | kind=hostreg size=24MiB | copy_GBps(r+w) | GB/s | 166 (158.4-166.2) |  | 164.7 (164.5-164.8) |
| membw | kind=hostreg size=28MiB | read_GBps | GB/s | 169.5 (169.1-169.7) |  |  |
| membw | kind=hostreg size=28MiB | write_GBps | GB/s | 119.1 (116.3-119.2) |  |  |
| membw | kind=hostreg size=28MiB | copy_GBps(r+w) | GB/s | 163.6 (163.5-163.7) |  |  |
| membw | kind=hostreg size=32MiB | read_GBps | GB/s | 168.7 (161.5-169) |  | 166.2 (166.1-166.3) |
| membw | kind=hostreg size=32MiB | write_GBps | GB/s | 118.1 (118-118.2) |  | 118.2 (118.1-118.3) |
| membw | kind=hostreg size=32MiB | copy_GBps(r+w) | GB/s | 163.7 (162.5-163.9) |  | 163.6 (163.5-163.6) |
| membw | kind=hostreg size=48MiB | read_GBps | GB/s | 164 (163.4-164.1) |  |  |
| membw | kind=hostreg size=48MiB | write_GBps | GB/s | 115.4 (112.8-115.5) |  |  |
| membw | kind=hostreg size=48MiB | copy_GBps(r+w) | GB/s | 162.9 (162.7-163) |  |  |
| membw | kind=hostreg size=64MiB | read_GBps | GB/s | 163.3 (163.2-163.4) |  | 163 (162.9-163.1) |
| membw | kind=hostreg size=64MiB | write_GBps | GB/s | 114.6 (112-114.6) |  | 114.9 (114.9-114.9) |
| membw | kind=hostreg size=64MiB | copy_GBps(r+w) | GB/s | 162.7 (162.7-162.8) |  | 162.7 (162.6-162.7) |
| membw | kind=hostreg size=128MiB | read_GBps | GB/s | 163.3 (156.9-163.4) |  |  |
| membw | kind=hostreg size=128MiB | write_GBps | GB/s | 113.8 (111.5-113.9) |  |  |
| membw | kind=hostreg size=128MiB | copy_GBps(r+w) | GB/s | 162.4 (155.6-162.7) |  |  |
| membw | kind=hostreg size=256MiB | read_GBps | GB/s | 163.2 (163-163.2) |  |  |
| membw | kind=hostreg size=256MiB | write_GBps | GB/s | 113.8 (111-113.8) |  |  |
| membw | kind=hostreg size=256MiB | copy_GBps(r+w) | GB/s | 162.7 (162.5-162.8) |  |  |
| membw | kind=hostreg size=512MiB | read_GBps | GB/s | 163.3 (157.6-163.4) |  |  |
| membw | kind=hostreg size=512MiB | write_GBps | GB/s | 113.8 (111.1-113.8) |  |  |
| membw | kind=hostreg size=512MiB | copy_GBps(r+w) | GB/s | 162.8 (162.7-162.9) |  |  |
| membw | kind=hostreg size=1GiB | read_GBps | GB/s | 163.2 (157.6-163.5) |  | 163.5 (163.2-163.6) |
| membw | kind=hostreg size=1GiB | write_GBps | GB/s | 113.8 (111.3-113.8) |  | 113.8 (112-114.4) |
| membw | kind=hostreg size=1GiB | copy_GBps(r+w) | GB/s | 162.7 (156-162.9) |  | 162.8 (162.8-162.9) |
| membw | kind=hostreg size=2GiB | read_GBps | GB/s | 163.3 (162.7-163.4) |  |  |
| membw | kind=hostreg size=2GiB | write_GBps | GB/s | 113.8 (111.4-113.8) |  |  |
| membw | kind=hostreg size=2GiB | copy_GBps(r+w) | GB/s | 162.6 (159.4-162.7) |  |  |
| membw | kind=hostreg size=4GiB | read_GBps | GB/s | 163.3 (163-163.4) |  | 163.2 (163-163.3) |
| membw | kind=hostreg size=4GiB | write_GBps | GB/s | 113.6 (108.8-113.8) |  | 113.7 (111.6-114.1) |
| membw | kind=hostreg size=4GiB | copy_GBps(r+w) | GB/s | 162.7 (159.4-162.7) |  | 162.6 (160.1-162.7) |
| membw | kind=hostreg size=8GiB | read_GBps | GB/s | 163.1 (160-163.2) |  |  |
| membw | kind=hostreg size=8GiB | write_GBps | GB/s | 112.4 (111-113.6) |  |  |
| membw | kind=hostreg size=8GiB | copy_GBps(r+w) | GB/s | 162.5 (159.4-162.6) |  |  |
| membw | kind=hostreg size=16GiB | read_GBps | GB/s | 163 (161.3-163.1) |  |  |
| membw | kind=hostreg size=16GiB | write_GBps | GB/s | 113.4 (112.1-113.5) |  |  |
| membw | kind=hostreg size=16GiB | copy_GBps(r+w) | GB/s | 161.8 (161.4-162.5) |  |  |
| membw | kind=pageable size=1MiB | read_GBps | GB/s | 9090 (8977-9097) |  | 9022 (8926-9025) |
| membw | kind=pageable size=1MiB | write_GBps | GB/s | 785.2 (747.1-789.4) |  | 775.9 (754.9-776.8) |
| membw | kind=pageable size=1MiB | copy_GBps(r+w) | GB/s | 1632 (1513-1633) |  | 1610 (1602-1612) |
| membw | kind=pageable size=2MiB | read_GBps | GB/s | 1.323e+04 (1.317e+04-1.325e+04) |  |  |
| membw | kind=pageable size=2MiB | write_GBps | GB/s | 899.6 (840.6-906.2) |  |  |
| membw | kind=pageable size=2MiB | copy_GBps(r+w) | GB/s | 2134 (1967-2141) |  |  |
| membw | kind=pageable size=4MiB | read_GBps | GB/s | 1.005e+04 (7318-1.023e+04) |  |  |
| membw | kind=pageable size=4MiB | write_GBps | GB/s | 766 (711.2-768.3) |  |  |
| membw | kind=pageable size=4MiB | copy_GBps(r+w) | GB/s | 2001 (1989-2005) |  |  |
| membw | kind=pageable size=8MiB | read_GBps | GB/s | 7888 (7624-8133) |  | 8806 (8744-8809) |
| membw | kind=pageable size=8MiB | write_GBps | GB/s | 544.3 (489-547) |  | 521.8 (517-551.6) |
| membw | kind=pageable size=8MiB | copy_GBps(r+w) | GB/s | 318.2 (294.7-336.4) |  | 319.4 (314.7-331.6) |
| membw | kind=pageable size=12MiB | read_GBps | GB/s | 2994 (2946-3023) |  |  |
| membw | kind=pageable size=12MiB | write_GBps | GB/s | 350.2 (317-351.6) |  |  |
| membw | kind=pageable size=12MiB | copy_GBps(r+w) | GB/s | 177.8 (170.3-178) |  |  |
| membw | kind=pageable size=16MiB | read_GBps | GB/s | 273.4 (262.8-274.5) |  | 321.5 (312-321.5) |
| membw | kind=pageable size=16MiB | write_GBps | GB/s | 167.8 (160.1-167.9) |  | 162.5 (161.8-163) |
| membw | kind=pageable size=16MiB | copy_GBps(r+w) | GB/s | 169.1 (169-169.3) |  | 170.1 (169.9-170.1) |
| membw | kind=pageable size=20MiB | read_GBps | GB/s | 187.5 (179.1-188.3) |  |  |
| membw | kind=pageable size=20MiB | write_GBps | GB/s | 135.6 (135.5-135.8) |  |  |
| membw | kind=pageable size=20MiB | copy_GBps(r+w) | GB/s | 166.9 (166.5-167) |  |  |
| membw | kind=pageable size=24MiB | read_GBps | GB/s | 175.2 (174.5-175.4) |  | 178.4 (176.3-179.8) |
| membw | kind=pageable size=24MiB | write_GBps | GB/s | 123.5 (123.1-123.8) |  | 123.9 (123.9-124.1) |
| membw | kind=pageable size=24MiB | copy_GBps(r+w) | GB/s | 164.5 (157.5-164.6) |  | 164 (163.8-164) |
| membw | kind=pageable size=28MiB | read_GBps | GB/s | 169.3 (168.8-169.7) |  |  |
| membw | kind=pageable size=28MiB | write_GBps | GB/s | 119.2 (116.1-119.4) |  |  |
| membw | kind=pageable size=28MiB | copy_GBps(r+w) | GB/s | 164.1 (163.8-164.3) |  |  |
| membw | kind=pageable size=32MiB | read_GBps | GB/s | 168.7 (168.2-168.8) |  | 169 (168.9-169.3) |
| membw | kind=pageable size=32MiB | write_GBps | GB/s | 118.2 (118.1-118.2) |  | 116.1 (116.1-116.1) |
| membw | kind=pageable size=32MiB | copy_GBps(r+w) | GB/s | 163.5 (157.1-163.7) |  | 163.3 (163.2-163.4) |
| membw | kind=pageable size=48MiB | read_GBps | GB/s | 163.9 (163.6-164.3) |  |  |
| membw | kind=pageable size=48MiB | write_GBps | GB/s | 114.5 (111.9-114.6) |  |  |
| membw | kind=pageable size=48MiB | copy_GBps(r+w) | GB/s | 162.8 (162.3-163) |  |  |
| membw | kind=pageable size=64MiB | read_GBps | GB/s | 163 (162.1-163.4) |  | 163.2 (162.8-163.4) |
| membw | kind=pageable size=64MiB | write_GBps | GB/s | 114.3 (114.3-114.4) |  | 114.8 (114.8-114.9) |
| membw | kind=pageable size=64MiB | copy_GBps(r+w) | GB/s | 162.4 (161.1-162.8) |  | 162.7 (162.7-162.8) |
| membw | kind=pageable size=128MiB | read_GBps | GB/s | 163.1 (162.9-163.3) |  |  |
| membw | kind=pageable size=128MiB | write_GBps | GB/s | 113.8 (111.3-113.9) |  |  |
| membw | kind=pageable size=128MiB | copy_GBps(r+w) | GB/s | 162.6 (162.5-162.7) |  |  |
| membw | kind=pageable size=256MiB | read_GBps | GB/s | 163.1 (156.7-163.4) |  |  |
| membw | kind=pageable size=256MiB | write_GBps | GB/s | 113.8 (113.8-113.8) |  |  |
| membw | kind=pageable size=256MiB | copy_GBps(r+w) | GB/s | 162.7 (162.5-162.7) |  |  |
| membw | kind=pageable size=512MiB | read_GBps | GB/s | 163.2 (161.4-163.3) |  |  |
| membw | kind=pageable size=512MiB | write_GBps | GB/s | 113.8 (111.4-113.8) |  |  |
| membw | kind=pageable size=512MiB | copy_GBps(r+w) | GB/s | 162.7 (162.6-162.8) |  |  |
| membw | kind=pageable size=1GiB | read_GBps | GB/s | 163.3 (157.4-163.4) |  | 163.6 (163-163.7) |
| membw | kind=pageable size=1GiB | write_GBps | GB/s | 113.8 (113.7-113.8) |  | 114.2 (114.1-114.2) |
| membw | kind=pageable size=1GiB | copy_GBps(r+w) | GB/s | 162.7 (155.9-162.9) |  | 162.7 (162.7-162.9) |
| membw | kind=pageable size=2GiB | read_GBps | GB/s | 163.4 (163.3-163.6) |  |  |
| membw | kind=pageable size=2GiB | write_GBps | GB/s | 113.8 (108.9-113.8) |  |  |
| membw | kind=pageable size=2GiB | copy_GBps(r+w) | GB/s | 162.6 (159.3-162.9) |  |  |
| membw | kind=pageable size=4GiB | read_GBps | GB/s | 163.1 (155.7-163.5) |  | 163 (162-163.1) |
| membw | kind=pageable size=4GiB | write_GBps | GB/s | 113.6 (111.2-113.7) |  | 111.7 (109.6-113.9) |
| membw | kind=pageable size=4GiB | copy_GBps(r+w) | GB/s | 162.6 (162.5-162.6) |  | 162.6 (162.6-162.7) |
| membw | kind=pageable size=8GiB | read_GBps | GB/s | 163.1 (160.2-163.1) |  |  |
| membw | kind=pageable size=8GiB | write_GBps | GB/s | 113.5 (111.7-113.6) |  |  |
| membw | kind=pageable size=8GiB | copy_GBps(r+w) | GB/s | 162.5 (160.5-162.5) |  |  |
| membw | kind=pageable size=16GiB | read_GBps | GB/s | 162.8 (161.1-163) |  |  |
| membw | kind=pageable size=16GiB | write_GBps | GB/s | 113.3 (112.8-113.5) |  |  |
| membw | kind=pageable size=16GiB | copy_GBps(r+w) | GB/s | 162.5 (161.5-162.6) |  |  |
| membw | kind=pinned size=1MiB | read_GBps | GB/s | 8693 (8657-8726) |  |  |
| membw | kind=pinned size=1MiB | write_GBps | GB/s | 191.1 (180.7-191.4) |  |  |
| membw | kind=pinned size=1MiB | copy_GBps(r+w) | GB/s | 394.7 (394.4-395.6) |  |  |
| membw | kind=pinned size=2MiB | read_GBps | GB/s | 1.17e+04 (1.165e+04-1.174e+04) |  |  |
| membw | kind=pinned size=2MiB | write_GBps | GB/s | 198.5 (189.4-200.1) |  |  |
| membw | kind=pinned size=2MiB | copy_GBps(r+w) | GB/s | 414.3 (405.2-414.7) |  |  |
| membw | kind=pinned size=4MiB | read_GBps | GB/s | 6303 (6247-6397) |  |  |
| membw | kind=pinned size=4MiB | write_GBps | GB/s | 205.8 (199.9-206.1) |  |  |
| membw | kind=pinned size=4MiB | copy_GBps(r+w) | GB/s | 307.1 (306.3-308.7) |  |  |
| membw | kind=pinned size=8MiB | read_GBps | GB/s | 4023 (3960-4186) |  |  |
| membw | kind=pinned size=8MiB | write_GBps | GB/s | 206.6 (197.6-207.2) |  |  |
| membw | kind=pinned size=8MiB | copy_GBps(r+w) | GB/s | 246.1 (245.5-246.4) |  |  |
| membw | kind=pinned size=12MiB | read_GBps | GB/s | 382.4 (335.1-407.1) |  |  |
| membw | kind=pinned size=12MiB | write_GBps | GB/s | 210 (209.8-210.1) |  |  |
| membw | kind=pinned size=12MiB | copy_GBps(r+w) | GB/s | 243.4 (243.3-243.7) |  |  |
| membw | kind=pinned size=16MiB | read_GBps | GB/s | 189.7 (185.9-192.3) |  |  |
| membw | kind=pinned size=16MiB | write_GBps | GB/s | 211.8 (211.6-212) |  |  |
| membw | kind=pinned size=16MiB | copy_GBps(r+w) | GB/s | 238.2 (237.9-238.6) |  |  |
| membw | kind=pinned size=20MiB | read_GBps | GB/s | 235.5 (229-237) |  |  |
| membw | kind=pinned size=20MiB | write_GBps | GB/s | 209.5 (209.1-209.6) |  |  |
| membw | kind=pinned size=20MiB | copy_GBps(r+w) | GB/s | 234.9 (227.2-235.4) |  |  |
| membw | kind=pinned size=24MiB | read_GBps | GB/s | 279.2 (273.1-281.3) |  |  |
| membw | kind=pinned size=24MiB | write_GBps | GB/s | 208.1 (208-208.2) |  |  |
| membw | kind=pinned size=24MiB | copy_GBps(r+w) | GB/s | 229.9 (229.7-230.3) |  |  |
| membw | kind=pinned size=28MiB | read_GBps | GB/s | 291.7 (291.6-291.8) |  |  |
| membw | kind=pinned size=28MiB | write_GBps | GB/s | 207.7 (200-207.9) |  |  |
| membw | kind=pinned size=28MiB | copy_GBps(r+w) | GB/s | 225.9 (225.8-226.2) |  |  |
| membw | kind=pinned size=32MiB | read_GBps | GB/s | 292.6 (292.5-292.7) |  |  |
| membw | kind=pinned size=32MiB | write_GBps | GB/s | 207.8 (200-208) |  |  |
| membw | kind=pinned size=32MiB | copy_GBps(r+w) | GB/s | 224.1 (217-224.1) |  |  |
| membw | kind=pinned size=48MiB | read_GBps | GB/s | 291.9 (283.1-291.9) |  |  |
| membw | kind=pinned size=48MiB | write_GBps | GB/s | 209.1 (200.3-209.2) |  |  |
| membw | kind=pinned size=48MiB | copy_GBps(r+w) | GB/s | 222.2 (221.9-222.6) |  |  |
| membw | kind=pinned size=64MiB | read_GBps | GB/s | 291.9 (286.6-292.1) |  |  |
| membw | kind=pinned size=64MiB | write_GBps | GB/s | 209.4 (195-209.7) |  |  |
| membw | kind=pinned size=64MiB | copy_GBps(r+w) | GB/s | 222.6 (222.3-222.9) |  |  |
| membw | kind=pinned size=128MiB | read_GBps | GB/s | 277.6 (271.8-278) |  |  |
| membw | kind=pinned size=128MiB | write_GBps | GB/s | 209.7 (201.5-210) |  |  |
| membw | kind=pinned size=128MiB | copy_GBps(r+w) | GB/s | 223.5 (215.8-223.8) |  |  |
| membw | kind=pinned size=256MiB | read_GBps | GB/s | 270.3 (260.3-270.6) |  |  |
| membw | kind=pinned size=256MiB | write_GBps | GB/s | 210.3 (210.2-210.5) |  |  |
| membw | kind=pinned size=256MiB | copy_GBps(r+w) | GB/s | 223.8 (223.2-224) |  |  |
| membw | kind=pinned size=512MiB | read_GBps | GB/s | 265.4 (265-265.5) |  |  |
| membw | kind=pinned size=512MiB | write_GBps | GB/s | 211.2 (195.7-211.6) |  |  |
| membw | kind=pinned size=512MiB | copy_GBps(r+w) | GB/s | 218.2 (218-218.6) |  |  |
| membw | kind=pinned size=1GiB | read_GBps | GB/s | 256.6 (255.4-256.8) |  |  |
| membw | kind=pinned size=1GiB | write_GBps | GB/s | 199.7 (192.5-200.4) |  |  |
| membw | kind=pinned size=1GiB | copy_GBps(r+w) | GB/s | 215.2 (214.2-215.7) |  |  |
| membw | kind=pinned size=2GiB | read_GBps | GB/s | 251.7 (246.3-252.1) |  |  |
| membw | kind=pinned size=2GiB | write_GBps | GB/s | 194.6 (186.7-195.2) |  |  |
| membw | kind=pinned size=2GiB | copy_GBps(r+w) | GB/s | 219.1 (215.8-219.2) |  |  |
| membw | kind=pinned size=4GiB | read_GBps | GB/s | 249.1 (247.8-250) |  |  |
| membw | kind=pinned size=4GiB | write_GBps | GB/s | 194.7 (188.2-195) |  |  |
| membw | kind=pinned size=4GiB | copy_GBps(r+w) | GB/s | 198.5 (188.7-211.2) |  |  |
| membw | kind=managed size=1MiB | read_GBps | GB/s | 9103 (9059-9111) |  |  |
| membw | kind=managed size=1MiB | write_GBps | GB/s | 896.8 (839-901) |  |  |
| membw | kind=managed size=1MiB | copy_GBps(r+w) | GB/s | 1856 (1714-1867) |  |  |
| membw | kind=managed size=2MiB | read_GBps | GB/s | 1.323e+04 (1.32e+04-1.325e+04) |  |  |
| membw | kind=managed size=2MiB | write_GBps | GB/s | 987.9 (984.7-991) |  |  |
| membw | kind=managed size=2MiB | copy_GBps(r+w) | GB/s | 2139 (1986-2143) |  |  |
| membw | kind=managed size=4MiB | read_GBps | GB/s | 9061 (8657-9444) |  |  |
| membw | kind=managed size=4MiB | write_GBps | GB/s | 1008 (947.8-1010) |  |  |
| membw | kind=managed size=4MiB | copy_GBps(r+w) | GB/s | 1880 (1753-1882) |  |  |
| membw | kind=managed size=8MiB | read_GBps | GB/s | 9152 (9007-9246) |  |  |
| membw | kind=managed size=8MiB | write_GBps | GB/s | 1016 (896.7-1019) |  |  |
| membw | kind=managed size=8MiB | copy_GBps(r+w) | GB/s | 272.4 (255.5-277.9) |  |  |
| membw | kind=managed size=12MiB | read_GBps | GB/s | 2307 (2289-2333) |  |  |
| membw | kind=managed size=12MiB | write_GBps | GB/s | 521.3 (435.3-527.2) |  |  |
| membw | kind=managed size=12MiB | copy_GBps(r+w) | GB/s | 166 (160.6-169.6) |  |  |
| membw | kind=managed size=16MiB | read_GBps | GB/s | 172.2 (165.2-176.1) |  |  |
| membw | kind=managed size=16MiB | write_GBps | GB/s | 169.4 (168.2-170) |  |  |
| membw | kind=managed size=16MiB | copy_GBps(r+w) | GB/s | 169.9 (163.2-170.3) |  |  |
| membw | kind=managed size=20MiB | read_GBps | GB/s | 165.7 (165.5-166.9) |  |  |
| membw | kind=managed size=20MiB | write_GBps | GB/s | 134.5 (130.5-134.6) |  |  |
| membw | kind=managed size=20MiB | copy_GBps(r+w) | GB/s | 166.1 (165.9-166.2) |  |  |
| membw | kind=managed size=24MiB | read_GBps | GB/s | 170.7 (170-170.9) |  |  |
| membw | kind=managed size=24MiB | write_GBps | GB/s | 123.4 (123.3-123.6) |  |  |
| membw | kind=managed size=24MiB | copy_GBps(r+w) | GB/s | 164.7 (157.9-165) |  |  |
| membw | kind=managed size=28MiB | read_GBps | GB/s | 167.3 (166.9-167.3) |  |  |
| membw | kind=managed size=28MiB | write_GBps | GB/s | 119.2 (116.1-119.3) |  |  |
| membw | kind=managed size=28MiB | copy_GBps(r+w) | GB/s | 163.9 (163.7-164.1) |  |  |
| membw | kind=managed size=32MiB | read_GBps | GB/s | 166.5 (159.5-167) |  |  |
| membw | kind=managed size=32MiB | write_GBps | GB/s | 117.6 (117.5-117.7) |  |  |
| membw | kind=managed size=32MiB | copy_GBps(r+w) | GB/s | 163.5 (162.1-163.8) |  |  |
| membw | kind=managed size=48MiB | read_GBps | GB/s | 163.9 (163.5-164.3) |  |  |
| membw | kind=managed size=48MiB | write_GBps | GB/s | 115.2 (112.7-115.3) |  |  |
| membw | kind=managed size=48MiB | copy_GBps(r+w) | GB/s | 162.9 (162.8-163.1) |  |  |
| membw | kind=managed size=64MiB | read_GBps | GB/s | 163.1 (157.1-163.4) |  |  |
| membw | kind=managed size=64MiB | write_GBps | GB/s | 114.2 (111.9-114.5) |  |  |
| membw | kind=managed size=64MiB | copy_GBps(r+w) | GB/s | 162.6 (155.7-162.7) |  |  |
| membw | kind=managed size=128MiB | read_GBps | GB/s | 162.8 (162.4-163) |  |  |
| membw | kind=managed size=128MiB | write_GBps | GB/s | 113.7 (111-113.7) |  |  |
| membw | kind=managed size=128MiB | copy_GBps(r+w) | GB/s | 162.5 (162.4-162.7) |  |  |
| membw | kind=managed size=256MiB | read_GBps | GB/s | 162.8 (156.7-163) |  |  |
| membw | kind=managed size=256MiB | write_GBps | GB/s | 113.7 (111.3-113.7) |  |  |
| membw | kind=managed size=256MiB | copy_GBps(r+w) | GB/s | 162.5 (162.4-162.7) |  |  |
| membw | kind=managed size=512MiB | read_GBps | GB/s | 163.1 (157.1-163.2) |  |  |
| membw | kind=managed size=512MiB | write_GBps | GB/s | 113.7 (113.2-113.7) |  |  |
| membw | kind=managed size=512MiB | copy_GBps(r+w) | GB/s | 162.6 (161-162.7) |  |  |
| membw | kind=managed size=1GiB | read_GBps | GB/s | 163 (162.6-163.2) |  |  |
| membw | kind=managed size=1GiB | write_GBps | GB/s | 113.6 (111.1-113.7) |  |  |
| membw | kind=managed size=1GiB | copy_GBps(r+w) | GB/s | 162.6 (162.5-162.7) |  |  |
| membw | kind=managed size=2GiB | read_GBps | GB/s | 163.2 (160.6-163.3) |  |  |
| membw | kind=managed size=2GiB | write_GBps | GB/s | 113.5 (109-113.7) |  |  |
| membw | kind=managed size=2GiB | copy_GBps(r+w) | GB/s | 162.6 (159.5-162.6) |  |  |
| membw | kind=managed size=4GiB | read_GBps | GB/s | 162.9 (157.4-163.1) |  |  |
| membw | kind=managed size=4GiB | write_GBps | GB/s | 113.5 (110.7-113.6) |  |  |
| membw | kind=managed size=4GiB | copy_GBps(r+w) | GB/s | 162.2 (159-162.3) |  |  |
| membw_codegen | kind=device size=8MiB width=4B | read_GBps | GB/s | 5509 (5389-5553) | 5177 (4943-5357) |  |
| membw_codegen | kind=device size=8MiB width=8B | read_GBps | GB/s | 6672 (5805-6830) | 6755 (6583-6779) |  |
| membw_codegen | kind=device size=8MiB width=16B | read_GBps | GB/s | 9155 (8742-9580) | 8969 (8511-9349) |  |
| membw_codegen | kind=device size=8MiB width=32B | read_GBps | GB/s | 2329 (2111-2476) | 2864 (2752-2954) |  |
| membw_codegen | kind=device size=1GiB width=4B | read_GBps | GB/s | 255.2 (253.3-255.7) | 254 (249.2-254.2) |  |
| membw_codegen | kind=device size=1GiB width=8B | read_GBps | GB/s | 262.5 (257.5-262.7) | 261.3 (252.8-261.8) |  |
| membw_codegen | kind=device size=1GiB width=16B | read_GBps | GB/s | 261.2 (257.3-262.1) | 260 (256.1-260.1) |  |
| membw_codegen | kind=device size=1GiB width=32B | read_GBps | GB/s | 261.3 (259.6-261.8) | 261.1 (260-261.3) |  |
| membw_codegen | kind=device size=1GiB blocks_per_sm=1 | read_GBps | GB/s | 263 (262.7-263.2) | 262.2 (252.8-262.5) |  |
| membw_codegen | kind=device size=1GiB blocks_per_sm=2 | read_GBps | GB/s | 263.6 (263.1-263.8) | 262.2 (261.9-262.5) |  |
| membw_codegen | kind=device size=1GiB blocks_per_sm=3 | read_GBps | GB/s | 261.9 (252.7-262.8) | 260.5 (259.7-260.7) |  |
| membw_codegen | kind=device size=1GiB blocks_per_sm=4 | read_GBps | GB/s | 262.3 (261.6-262.4) | 261.1 (261-261.7) |  |
| membw_codegen | kind=device size=1GiB blocks_per_sm=6 | read_GBps | GB/s | 261.7 (259.7-262.7) | 260.9 (251.7-261.2) |  |
| membw_codegen | kind=device size=1GiB blocks_per_sm=8 | read_GBps | GB/s | 261.7 (260.1-262.4) | 263 (262.7-263.2) |  |
| membw_codegen | kind=device size=1GiB blocks_per_sm=16 | read_GBps | GB/s | 260 (259.1-260.8) | 262.7 (261.8-263) |  |
| membw_codegen | kind=device size=1GiB blocks_per_sm=64 | read_GBps | GB/s | 262.9 (260.7-263.6) | 263.9 (254.6-264.2) |  |
| membw | kind=device size=8MiB width=4B | read_GBps | GB/s |  |  | 5292 (5168-5297) |
| membw | kind=device size=8MiB width=8B | read_GBps | GB/s |  |  | 6390 (6240-6408) |
| membw | kind=device size=8MiB width=16B | read_GBps | GB/s |  |  | 8256 (7982-8366) |
| membw | kind=device size=8MiB width=32B | read_GBps | GB/s |  |  | 2758 (2743-2759) |
| membw | kind=device size=1GiB width=4B | read_GBps | GB/s |  |  | 233.1 (233.1-233.5) |
| membw | kind=device size=1GiB width=8B | read_GBps | GB/s |  |  | 238.9 (238.7-239.1) |
| membw | kind=device size=1GiB width=16B | read_GBps | GB/s |  |  | 238.7 (238.1-238.8) |
| membw | kind=device size=1GiB width=32B | read_GBps | GB/s |  |  | 238.9 (238.4-238.9) |
| membw | kind=device size=1GiB blocks_per_sm=1 | read_GBps | GB/s |  |  | 243.3 (243.1-243.4) |
| membw | kind=device size=1GiB blocks_per_sm=2 | read_GBps | GB/s |  |  | 240.4 (240.1-240.9) |
| membw | kind=device size=1GiB blocks_per_sm=3 | read_GBps | GB/s |  |  | 239.2 (238.9-239.6) |
| membw | kind=device size=1GiB blocks_per_sm=4 | read_GBps | GB/s |  |  | 238.1 (238.1-238.6) |
| membw | kind=device size=1GiB blocks_per_sm=6 | read_GBps | GB/s |  |  | 238.8 (238.7-238.8) |
| membw | kind=device size=1GiB blocks_per_sm=8 | read_GBps | GB/s |  |  | 240.1 (240.1-240.3) |
| membw | kind=device size=1GiB blocks_per_sm=16 | read_GBps | GB/s |  |  | 239.2 (238.7-239.9) |
| membw | kind=device size=1GiB blocks_per_sm=64 | read_GBps | GB/s |  |  | 239.9 (239.8-239.9) |

### onchip

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|
| membw_codegen | smem int4 reads | smem_GBps | GB/s | 1.548e+04 (1.546e+04-1.55e+04) | 1.549e+04 (1.536e+04-1.55e+04) |  |
| membw_codegen | L1 ldg int4 16KiB/block | l1_GBps | GB/s | 1.521e+04 (1.521e+04-1.534e+04) | 1.52e+04 (1.513e+04-1.52e+04) |  |
| membw | smem int4 reads | smem_GBps | GB/s |  |  | 1.572e+04 (1.571e+04-1.572e+04) |
| membw | L1 ldg int4 16KiB/block | l1_GBps | GB/s |  |  | 1.547e+04 (1.546e+04-1.547e+04) |

### membw_pass

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | ota-580.178-k7.0-ctr-umd620-cu13.0/13.0 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|---|
| membw_codegen | kind=device size=256KiB pool=512MiB | eff_read_GBps | GB/s | 61.04 (58.06-64) | 111.7 (88.75-112.7) | 113.4 (19.97-114.1) |  |
| membw_codegen | kind=device size=256KiB pool=512MiB | us_per_launch | us | 4.295 (4.096-4.515) | 2.347 (2.327-2.954) | 2.311 (2.298-13.13) |  |
| membw_codegen | kind=device size=1MiB pool=512MiB | eff_read_GBps | GB/s | 154.8 (132.6-159) | 196.3 (163.5-197.4) | 198.3 (193.2-198.5) |  |
| membw_codegen | kind=device size=1MiB pool=512MiB | us_per_launch | us | 6.772 (6.596-7.907) | 5.341 (5.312-6.412) | 5.288 (5.283-5.426) |  |
| membw_codegen | kind=device size=4MiB pool=512MiB | eff_read_GBps | GB/s | 209.6 (191.4-221.1) | 237.8 (213.3-245.3) | 244.9 (237.8-245.4) |  |
| membw_codegen | kind=device size=4MiB pool=512MiB | us_per_launch | us | 20.01 (18.97-21.92) | 17.64 (17.1-19.66) | 17.12 (17.09-17.64) |  |
| membw_codegen | kind=device size=16MiB pool=512MiB | eff_read_GBps | GB/s | 255.8 (252-256.1) | 254.4 (236.2-256.6) | 259.8 (255.1-260.4) |  |
| membw_codegen | kind=device size=16MiB pool=512MiB | us_per_launch | us | 65.6 (65.52-66.57) | 65.95 (65.39-71.04) | 64.58 (64.43-65.77) |  |
| membw_codegen | kind=device size=64MiB pool=512MiB | eff_read_GBps | GB/s | 263.7 (256.2-263.8) | 263.1 (253.7-263.4) | 264 (257.4-264.2) |  |
| membw_codegen | kind=device size=64MiB pool=512MiB | us_per_launch | us | 254.5 (254.4-261.9) | 255 (254.8-264.5) | 254.2 (254-260.7) |  |
| membw_codegen | kind=hostreg size=256KiB pool=512MiB | eff_read_GBps | GB/s | 63.91 (63.55-63.98) | 90.26 (89.92-90.33) | 90.92 (90.87-91.13) |  |
| membw_codegen | kind=hostreg size=256KiB pool=512MiB | us_per_launch | us | 4.102 (4.097-4.125) | 2.904 (2.902-2.915) | 2.883 (2.877-2.885) |  |
| membw_codegen | kind=hostreg size=1MiB pool=512MiB | eff_read_GBps | GB/s | 112.2 (102.3-112.5) | 136.7 (136.3-137.2) | 137.1 (136.9-137.4) |  |
| membw_codegen | kind=hostreg size=1MiB pool=512MiB | us_per_launch | us | 9.346 (9.321-10.25) | 7.67 (7.64-7.694) | 7.649 (7.63-7.661) |  |
| membw_codegen | kind=hostreg size=4MiB pool=512MiB | eff_read_GBps | GB/s | 148.4 (147.6-149.3) | 157.9 (157.4-159.3) | 157.8 (157.6-158.9) |  |
| membw_codegen | kind=hostreg size=4MiB pool=512MiB | us_per_launch | us | 28.27 (28.09-28.41) | 26.56 (26.33-26.65) | 26.57 (26.39-26.62) |  |
| membw_codegen | kind=hostreg size=16MiB pool=512MiB | eff_read_GBps | GB/s | 161 (149.1-161.5) | 160.5 (156.9-164.4) | 163.6 (163.4-164.1) |  |
| membw_codegen | kind=hostreg size=16MiB pool=512MiB | us_per_launch | us | 104.2 (103.9-112.5) | 104.5 (102.1-106.9) | 102.5 (102.2-102.7) |  |
| membw_codegen | kind=hostreg size=64MiB pool=512MiB | eff_read_GBps | GB/s | 164 (163.7-164) | 164.3 (164.1-164.5) | 164.2 (164-164.3) |  |
| membw_codegen | kind=hostreg size=64MiB pool=512MiB | us_per_launch | us | 409.3 (409.1-409.8) | 408.5 (407.9-408.9) | 408.8 (408.4-409.2) |  |
| membw | kind=device size=256KiB pool=512MiB | eff_read_GBps | GB/s |  |  |  | 63.44 (57.62-63.99) |
| membw | kind=device size=256KiB pool=512MiB | us_per_launch | us |  |  |  | 4.132 (4.096-4.55) |
| membw | kind=device size=1MiB pool=512MiB | eff_read_GBps | GB/s |  |  |  | 149.1 (145.3-149.5) |
| membw | kind=device size=1MiB pool=512MiB | us_per_launch | us |  |  |  | 7.032 (7.013-7.216) |
| membw | kind=device size=4MiB pool=512MiB | eff_read_GBps | GB/s |  |  |  | 210.8 (205.2-211.9) |
| membw | kind=device size=4MiB pool=512MiB | us_per_launch | us |  |  |  | 19.9 (19.8-20.44) |
| membw | kind=device size=16MiB pool=512MiB | eff_read_GBps | GB/s |  |  |  | 237.5 (234.4-238.1) |
| membw | kind=device size=16MiB pool=512MiB | us_per_launch | us |  |  |  | 70.65 (70.47-71.58) |
| membw | kind=device size=64MiB pool=512MiB | eff_read_GBps | GB/s |  |  |  | 239.1 (237.9-243.4) |
| membw | kind=device size=64MiB pool=512MiB | us_per_launch | us |  |  |  | 280.7 (275.7-282.1) |
| membw | kind=hostreg size=256KiB pool=512MiB | eff_read_GBps | GB/s |  |  |  | 63.85 (63.59-63.98) |
| membw | kind=hostreg size=256KiB pool=512MiB | us_per_launch | us |  |  |  | 4.106 (4.097-4.122) |
| membw | kind=hostreg size=1MiB pool=512MiB | eff_read_GBps | GB/s |  |  |  | 112.3 (112-112.6) |
| membw | kind=hostreg size=1MiB pool=512MiB | us_per_launch | us |  |  |  | 9.336 (9.316-9.359) |
| membw | kind=hostreg size=4MiB pool=512MiB | eff_read_GBps | GB/s |  |  |  | 148.2 (147.6-149.4) |
| membw | kind=hostreg size=4MiB pool=512MiB | us_per_launch | us |  |  |  | 28.29 (28.08-28.42) |
| membw | kind=hostreg size=16MiB pool=512MiB | eff_read_GBps | GB/s |  |  |  | 161.1 (160.7-161.5) |
| membw | kind=hostreg size=16MiB pool=512MiB | us_per_launch | us |  |  |  | 104.2 (103.9-104.4) |
| membw | kind=hostreg size=64MiB pool=512MiB | eff_read_GBps | GB/s |  |  |  | 163.9 (163.9-164) |
| membw | kind=hostreg size=64MiB pool=512MiB | us_per_launch | us |  |  |  | 409.4 (409.1-409.6) |

### gather

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|
| membw_codegen | chunk=512B pool=8GiB | read_GBps | GB/s | 251.2 (250.8-251.6) | 239.3 (238.7-239.8) |  |
| membw_codegen | chunk=2KiB pool=8GiB | read_GBps | GB/s | 255.1 (254.3-256.4) | 254.9 (253.9-255.8) |  |
| membw_codegen | chunk=8KiB pool=8GiB | read_GBps | GB/s | 256.6 (256.1-257.3) | 255 (254.2-255.6) |  |
| membw_codegen | chunk=32KiB pool=8GiB | read_GBps | GB/s | 257.6 (257.3-257.9) | 257.2 (257-257.9) |  |
| membw_codegen | chunk=128KiB pool=8GiB | read_GBps | GB/s | 258 (257.8-258.3) | 256.8 (256.4-257.3) |  |
| membw_codegen | chunk=512KiB pool=8GiB | read_GBps | GB/s | 258.3 (251.8-258.4) | 257.1 (253.9-257.4) |  |
| membw_codegen | chunk=1152KiB pool=8GiB | read_GBps | GB/s | 257.2 (230.9-258) | 257.5 (256.9-257.9) |  |
| membw | chunk=512B pool=2GiB | read_GBps | GB/s |  |  | 228.6 (226.3-229.1) |
| membw | chunk=2KiB pool=2GiB | read_GBps | GB/s |  |  | 232.2 (232.1-232.4) |
| membw | chunk=8KiB pool=2GiB | read_GBps | GB/s |  |  | 233.8 (233.4-234.1) |
| membw | chunk=32KiB pool=2GiB | read_GBps | GB/s |  |  | 234.7 (233.7-234.8) |
| membw | chunk=128KiB pool=2GiB | read_GBps | GB/s |  |  | 235 (233.8-235.4) |
| membw | chunk=512KiB pool=2GiB | read_GBps | GB/s |  |  | 235.7 (234.3-236) |
| membw | chunk=1152KiB pool=2GiB | read_GBps | GB/s |  |  | 236 (235.9-236.1) |

### mmapio

| run | params | metric | unit | ota-580.178-k7.0/- |
|---|---|---|---|---|
| mmapio | file=16GiB cold mmap touch-1B/page 1thr | GBps | GB/s | 1.279 (1.108-1.301) |
| mmapio | file=16GiB cold mmap touch-1B/page 8thr | GBps | GB/s | 2.304 (2.294-2.395) |
| mmapio | file=16GiB cold mmap MADV_SEQUENTIAL full-read 1thr | GBps | GB/s | 1.286 (0.9598-1.29) |
| mmapio | file=16GiB cold mmap MADV_WILLNEED+touch 8thr | GBps | GB/s | 2.298 (2.257-2.598) |
| mmapio | file=16GiB cold MAP_POPULATE | GBps | GB/s | 1.295 (1.293-1.298) |
| mmapio | file=16GiB cold pread 8MiB 1thr | GBps | GB/s | 1.174 (1.157-1.188) |
| mmapio | file=16GiB cold pread 8MiB 8thr | GBps | GB/s | 2.532 (2.482-2.749) |
| mmapio | file=16GiB O_DIRECT pread 8MiB 4thr | GBps | GB/s | 12.72 (12.62-13.17) |
| mmapio | file=16GiB O_DIRECT pread 8MiB 8thr | GBps | GB/s | 10.5 (10.45-10.5) |
| mmapio | file=16GiB cold mmap GPU-first read 1GiB | GBps | GB/s | 0.4176 (0.3246-0.4201) |
| mmapio | file=16GiB warm mmap full-read 1thr | GBps | GB/s | 28.2 (28-28.39) |
| mmapio | file=16GiB warm mmap full-read 8thr | GBps | GB/s | 93.34 (78.04-94.82) |
| mmapio | file=16GiB warm mmap GPU read (ATS, unregistered) | GBps | GB/s | 165.3 (163.9-166.4) |

### pingpong

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|
| pingpong | kind=pinned | round_trip_us | us | 1.272 (1.269-1.308) | 1.239 (1.235-1.245) | 1.297 (1.269-1.356) |
| pingpong | kind=hostreg | round_trip_us | us | 1.445 (1.443-1.453) | 1.452 (1.449-1.463) | 1.442 (1.42-1.453) |
| pingpong | kind=pageable | round_trip_us | us | 1.444 (1.442-1.456) | 1.453 (1.45-1.463) | 1.443 (1.44-1.469) |
| pingpong | kind=managed | round_trip_us | us | 1.427 (1.426-1.437) | 1.427 (1.42-1.991) | 1.422 (1.408-1.439) |

### reduce

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|
| reduce | warp shfl_xor (5-step reduce) | Gshfl_per_s | G/s | 61.81 (61.79-61.82) | 61.35 (61.3-61.36) | 61.75 (61.75-61.76) |
| reduce | warp 5-step reduce, 1 warp | ns_per_warp_reduce | ns | 66.29 (66.28-66.8) | 66.76 (66.7-66.81) | 66.28 (66.27-66.3) |
| reduce | block reduce 256thr, 1 block | ns_per_block_reduce | ns | 167.4 (167.1-170.9) | 167.4 (167.1-167.5) | 165.9 (165.7-166.2) |
| reduce | block reduce 1024thr, 1 block | ns_per_block_reduce | ns | 272.9 (272.8-273) | 272.8 (272.8-272.9) | 271 (271-271.3) |
| reduce | array sum 1GiB fp32 | GBps | GB/s | 262.5 (260.8-263.1) | 258.5 (256.4-260.1) | 236.4 (236.1-236.4) |

### atomics

| run | params | metric | unit | ota-580.178-k7.0/13.0 | ota-580.178-k7.0-ctr/13.5 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|---|
| reduce | atomicAdd f32 same address | Gops | G/s | 0.7558 (0.7557-0.7559) | 0.7557 (0.7555-0.7559) | 0.7622 (0.7621-0.7623) |
| reduce | atomicAdd f32 per-warp address | Gops | G/s | 21.64 (21.46-21.86) | 21.98 (21.76-22.18) | 22.38 (22.34-22.44) |
| reduce | atomicAdd f32 distinct addresses | Gops | G/s | 119.9 (119.4-121) | 126.1 (124.4-128.2) | 137.5 (137.4-140) |
| reduce | atomicAdd f32 random over 16M floats | Gops | G/s | 1.444 (1.417-1.444) | 1.423 (1.399-1.428) | 1.784 (1.751-1.784) |
| reduce | atomicAdd u32 1024 hot addresses | Gops | G/s | 4.171 (4.137-4.235) | 4.136 (4.066-4.181) | 4.173 (4.111-4.22) |

### sustained

| run | params | metric | unit | ota-580.178-k7.0/13.0 | base-580.142-k6.17/13.0 |
|---|---|---|---|---|---|
| sustained_mem | mode=mem dur=180s | GBps_10s_windows | GB/s | 258 (257.3-258.1) |  |
| sustained_mem | mode=mem | first_30s | GB/s | 258 (257.3-258.1) |  |
| sustained_mem | mode=mem | last_30s | GB/s | 258 (258-258) |  |
| sustained_mma | mode=mma dur=600s | TFLOPS_10s_windows | TFLOPS | 123 (123-124.3) |  |
| sustained_mma | mode=mma | first_30s | TFLOPS | 124.1 (124.1-124.3) | 124.1 (124.1-124.1) |
| sustained_mma | mode=mma | last_30s | TFLOPS | 123 (123-123) | 124.1 (124.1-124.1) |
| sustained_mma | mode=mma dur=120s | TFLOPS_10s_windows | TFLOPS |  | 124.1 (124.1-124.1) |
