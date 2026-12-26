# DGX Spark (GB10) characterization for salmon-engine

Measured 2026-11-26 on the company DGX Spark with the suite in
`bench/spark/`. Raw RESULT lines are in `bench/spark/results/<config>/`, and every
table cell comes from them (`bench/spark/results/SUMMARY.md` has the full
cross-config tables). Cells show the median of 3–7 repetitions; `[min–max]` is
given where the spread matters.

## 1. Configurations tested

The host was kept on stock DGX OS. The only system change was NVIDIA's official
OTA update (`apt full-upgrade` to `dgx-spark-ota-update-meta 26.09.3`) followed
by a reboot. Other toolkit or driver versions were tried only inside containers.

| id | where | kernel | driver (KMD / UMD) | CUDA toolkit, cuBLASLt | use |
|---|---|---|---|---|---|
| **base** | host, before OTA | 6.17.0-1014-nvidia | 580.142 / 580.142 | 13.0.3 (nvcc 13.0.88), cuBLASLt 13.1.1 | short baseline (QUICK mode) |
| **ota** | host, after OTA (**final state**) | 7.0.0-1025-nvidia | 580.178.04 / 580.178.04 | 13.0.3 (nvcc 13.0.88), cuBLASLt 13.1.1 | primary, full suite |
| **ctr-13.5** | `nvidia/cuda:13.5.0-devel-ubuntu24.04` | 7.0.0-1025 | 580.178.04 / **620.70.06 forward-compat UMD** (bundled in the image) | 13.5.0, cuBLASLt 13.10 | secondary toolkit comparison |
| **ctr-umd620** | same container, running the host-built 13.0 binaries | 7.0.0-1025 | 580.178.04 / 620.70.06 | cudart 13.0 (static), cuBLASLt 13.10 from the image | separates the UMD effect from the toolkit effect |

Final host state:
- `/etc/dgx-release`: `DGX_OTA_VERSION="7.6.0"`. The image base line still says
  `DGX_SWBUILD_VERSION="7.2.3"`, because that is the original install image.
- Kernel 7.0.0-1025-nvidia. NVIDIA's 7.6.0 notes list 7.0.0-1019; 1025 is the
  newer kernel shipped by OTA meta 26.09.3.
- Driver 580.178.04, CUDA toolkit `cuda-toolkit-13-0 13.0.3-1` (nvcc V13.0.88),
  `/usr/local/cuda` → `/usr/local/cuda-13.0`.
- dgx-dashboard 0.39.3-5.
- The package diff against the pre-upgrade snapshot (`snapshots/post-ota/pkg-diff.txt`)
  has 228 entries, all from the OTA transaction: 10 added (kernel 7.0.0-1025 set,
  nvidia-firmware-580-580.178.04, nvidia-spark-cloud-init), 2 removed (old 6.17
  nvidia module packages), 216 upgraded.

Every kernel was built for both `-arch=sm_121f` and `-arch=sm_121a`, and the
compute test also for plain `sm_121`.

## 2. Results per metric

### 2.1 Device facts (info)

48 SMs; boost clock attribute 2418 MHz (2509–2554 MHz observed under load);
L2 24 MiB (18 MiB persisting max); 100 KiB smem/SM (99 KiB opt-in per block);
1536 threads/SM; 256-bit LPDDR5x at 8533 MT/s, so the theoretical peak is
**273 GB/s**. `pageableMemoryAccess=1` (uses host page tables),
`concurrentManagedAccess=1`, `hostRegisterReadOnly=0`, 1 copy engine.

`cudaMemGetInfo` reported free ≈ `MemFree` in both configs. On base it gave
61.0 GB free while MemFree was 59.5 GB and the page cache held 61 GB. On this
driver it does **not** count page cache as free, contrary to the forum report.
Budget memory against `/proc/meminfo` `MemAvailable` anyway.

### 2.2 GPU memory bandwidth (GB/s, read; streaming kernel, 16 B/thread, 4 loads in flight)

| size | device base | device **ota** | hostreg ota | pageable ota | pinned (cudaMallocHost) ota | managed ota |
|---|---|---|---|---|---|---|
| 8 MiB (L2) | 8140 | 9408 | 7974 | 7888 | 4023 | 9152 |
| 16 MiB (L2) | 2131 | 2049 | 274 | 273 | 190 | 172 |
| 24 MiB | 1428 | 1851 | 175 | 175 | 279 | 171 |
| 32 MiB | 390 | 344 | 169 | 169 | 293 | 167 |
| 64 MiB | 289 | 298 | 163 | 163 | 292 | 163 |
| 1 GiB | 238.7 | **261.8** | 163.2 | 163.3 | 256.6 | 163.0 |
| 4 GiB | 234.4 | 259.1 | 163.3 | 163.1 | 249.1 | 162.9 |
| 16 GiB | – | 255.8 | 163.0 | 162.8 | – | – |
| 32 GiB | – | 255.6 | – | – | – | – |

The L2 rows are in-kernel repeated reads. 32–64 MiB still gets partial L2 hits.

Write and copy at 1 GiB (ota): device write 196.7, copy (r+w) 226;
hostreg/pageable write 113.8, copy 162.7.

Findings:
- **DRAM read: 262 GB/s = 96% of the 273 GB/s theoretical** on the OTA config,
  against 239 GB/s on base. The gain is +9.7% and reproducible: array-sum 262.5
  vs 236.4 GB/s, matvec +7–13%.
- **Only `cudaMalloc` and `cudaMallocHost` memory reaches full bandwidth.**
  `cudaHostRegister`, plain malloc (ATS) and `cudaMallocManaged` all cap at
  **163 GB/s (−38%)** and have ~400 ns DRAM latency against 285 ns for
  `cudaMalloc`. This held even with 2 MiB-aligned `MADV_HUGEPAGE` buffers. The
  forum's "cudaHostRegister is the coherent path" is true for coherence, but it
  is the slow path for weights.
- Load width: 4 B/thread reaches 255, 8/16/32 B reach 261–262 at 1 GiB.
  In L2, 16 B/thread is best (9.2 TB/s). The "2× int4 adjacent" 32 B pattern
  drops to 2.3 TB/s in L2, so use 16 B vectors.
- Occupancy: 1 block/SM × 256 threads with 4 loads in flight already gives 263
  GB/s. Bandwidth doesn't need high occupancy.
- Gather (random chunk offsets, warp per chunk, 8 GiB pool): 512 B chunks 251,
  2 KiB 255, ≥ 8 KiB 257–258 GB/s. **Expert-row gathers cost ≤ 4% even at 512 B
  granularity.**
- cudaMemcpy: D2D 122.7 GB/s (copy engine, slower than a copy kernel at 226);
  H2D/D2H 59.9 GB/s for both hostreg and pageable memory. The pageable buffer
  here is 2 MiB-aligned, `MADV_HUGEPAGE`, and already touched by the CPU. It
  does not hold for a fresh `malloc`: the SSD cache once copied D2H into an
  untouched 1.5 GB `malloc` buffer and got about 130 MB/s. Use pinned staging.

### 2.3 Decode-like single pass (each launch reads a different buffer once; pool 512 MiB ≫ L2; device memory)

| bytes per kernel | base µs / GB/s | ota µs / GB/s | ctr-umd620 µs | ctr-13.5 µs / GB/s |
|---|---|---|---|---|
| 256 KiB | 4.32 / 61 | 4.30 / 61 | 2.31 | 2.35 / 112 |
| 1 MiB | 7.00 / 150 | 6.77 / 155 | 5.29 | 5.34 / 196 |
| 4 MiB | 19.7 / 212 | 20.0 / 210 | 17.1 | 17.6 / 238 |
| 16 MiB | 70.1 / 239 | 65.6 / 256 | 64.6 | 66.0 |
| 64 MiB | 278 / 242 | 254 / 264 | 254 | 255 |

The same pass from hostreg memory takes 9.3 µs (1 MiB) and 409 µs (64 MiB);
the 163 GB/s cap applies.

### 2.4 Latency (pointer chase, 128 B stride, single thread, ns/load, ota)

| working set | device | hostreg | pageable |
|---|---|---|---|
| 16–64 KiB (L1) | 18–20 | – | – |
| 256 KiB – 16 MiB (L2) | 136–138 | 137–140 (≤ 8 MiB) | 135 (≤ 8 MiB) |
| 24 MiB | 223 | 395 | 395 |
| 64 MiB | 272 | 397 | 397 |
| 1 GiB | 285 | 402 | 402 |

Base gave the same numbers within 1%.

### 2.5 On-chip

Shared memory 15.5 TB/s aggregate (≈ 322 GB/s/SM ≈ 128 B/clk/SM); L1
(`__ldg` hits) 15.2 TB/s. L2 streaming read 9.2–9.4 TB/s at 8 MiB (16 B
loads). Base: smem 15.7, L1 15.6.

### 2.6 CPU side (ota)

| test | 20 threads | 10 threads | 1 thread X925 (cpu 15) | 1 thread X925 (cpu 5) | 1 thread A725 (cpu 0) |
|---|---|---|---|---|---|
| read | 96.6 | 89.9 | 28.0 | 27.5 | 22.1 |
| write | 78.4 | 77.2 | 55.8 | 50.1 | 44.5 |
| copy (r+w) | 124.8 | 119.4 | 53.2 | 48.4 | 47.8 |
| triad | 121.8 | 119.0 | 46.8 | 44.6 | 44.3 |

CPUs 5–9 and 15–19 are X925 (3.9 GHz); 0–4 and 10–14 are A725.
The CPU reaches only ~45% of DRAM bandwidth, so keep the CPU off the hot path.

**CPU↔GPU coherence ping-pong** (1 GPU thread, 1 CPU thread, `ld.acquire.sys`
/ `st.release.sys`), round trip in µs:

| memory | base | ota |
|---|---|---|
| pinned (cudaMallocHost) | 1.30 | 1.27 |
| hostreg | 1.44 | 1.45 |
| pageable (ATS) | 1.44 | 1.44 |
| managed | 1.42 | 1.43 |

A host→GPU doorbell to a spinning persistent kernel costs about 0.65 µs one way.

### 2.7 Launch overhead (µs)

| metric | base | **ota** | ctr-umd620 | ctr-13.5 |
|---|---|---|---|---|
| empty kernel launch + `cudaStreamSynchronize` | 4.86 | 4.77 | 4.68 | 4.67 |
| same, `cudaDeviceScheduleBlockingSync` | 11.3 | 10.0 | – | – |
| `cudaStreamSynchronize` on an idle stream | 0.130 | 0.129 | 0.094 | 0.092 |
| event record + sync (idle) | 0.201 | 0.203 | – | 0.165 |
| back-to-back stream launches, GPU time per 48×256 kernel | 2.04 | 2.05 | **1.56** | 1.54 |
| same, with PDL (`programmaticStreamSerialization`) | 1.65 | 1.60 | 1.55 | 1.54 |
| host enqueue cost per launch | 1.71 | 1.84 | – | 1.54 |
| CUDA Graph, 930-node chain: GPU µs per node | 0.650 | **0.643** | 0.660 | 0.647 |
| CUDA Graph + PDL edges, 930 nodes: µs per node | 0.457 | **0.452** | 0.469 | 0.454 |
| graph launch (host side), 930 nodes | 1.80 | 1.76 | 3.18 | 2.85 |
| 930-node graph launch + sync, total | 607 | 601 | – | – |
| same with PDL | 428 | **423** | – | – |
| graph instantiate, 930 nodes / 930 PDL | 2247 / 623 | 1429 / 551 | – | – |
| cross-stream event hop | 2.16 | 2.96 | – | 2.19 |
| persistent kernel `grid.sync()`, 48 blocks | 0.79 | **0.78** | 0.78 | 0.76 |
| `grid.sync()`, 96 / 192 blocks | 0.84 / 1.01 | 0.83 / 0.99 | – | 0.81 / 1.16 |
| hand atomic grid barrier, 48 blocks | 1.22 | 1.22 | – | – |

`spin` and `yield` scheduling equal `auto` (4.8 µs round trip); `block`
doubles it.

### 2.8 Compute (TFLOPS; `mma.sync`, 192 blocks × 8 warps, 4 independent accumulators)

| instruction | sm_121 | sm_121a ota | sm_121f ota | sm_121f base | ctr-13.5 sm_121f |
|---|---|---|---|---|---|
| FP32 FFMA | 30.7 | 30.7 | 30.7 | 30.6 | 30.7 |
| FP16 HFMA2 / BF16 HFMA2 | 31.5 / 31.5 | 31.5 / 31.5 | 31.5 / 31.5 | 31.5 / 31.5 | 31.5 / 31.5 |
| mma f16 → f32 (m16n8k16) | 125.5 | 124.6 | 125.6 | 125.6 | 125.6 |
| mma f16 → f16 | 125.6 | 124.6 | 125.6 | 125.6 | – |
| mma bf16 → f32 | 125.6 | 124.8 | 124.5 | 125.6 | – |
| mma tf32 (m16n8k8) | 62.4 | 62.3 | 62.4 | 62.8 | – |
| mma e4m3 → f32 (m16n8k32) | 249.5 | 249.3 | 249.5 | 251.4 | – |
| mma s8 → s32 (m16n8k32) | 250.1 | 250.1 | 249.6 | 252.0 | – |
| `kind::f8f6f4` e2m1 (m16n8k32) | n/a | 249.5 | 249.3 | 251.3 | – |
| `kind::mxf8f6f4` MXFP8 block-scaled | n/a | 249.0 | 249.5 | 249.5 | – |
| `kind::mxf4` MXFP4 block-scaled (m16n8k64) | n/a | 498.9 | 498.5 | 497.8 | – |
| `kind::mxf4nvf4` **NVFP4** (ue4m3 scales, 4X, m16n8k64) | n/a | **498.9** | **497.7** | 498.4 | 498 |

Rates double at each step: FP16/BF16 125, FP8/INT8/FP6/FP4-in-8-bit 250,
packed FP4 500 TFLOPS. FP16 accumulation is not faster than FP32 accumulation.
**Both `sm_121a` and `sm_121f` expose the FP4 block-scaled instructions with
nvcc 13.0.88; plain `sm_121` does not.** The forum claim that FP4 needs
`sm_121f` didn't hold on 13.0.3. Codegen (matvec, membw) was identical between
`a` and `f` within noise.

**Sustained 10 min FP16 mma (ota):** 124.1 → 123.0 TFLOPS (−0.9%). SM clock
2509 MHz (2554 at start), GPU power 49–51 W, temperature 52→66 °C,
`clocks_event_reasons=0` throughout. No throttling. On base the 2-min run held
2535 MHz and 124.1 TFLOPS. The OTA config clocks ~1% lower under tensor load,
possibly trading power budget for the faster memory.

**Sustained 3 min streaming read (ota):** 258.0 GB/s flat, 2398 MHz,
~20.5 W, 55–59 °C.

### 2.9 cuBLASLt (TN, best of up to 8 heuristic algos; TFLOPS)

| type | M=N=K | ota (13.1.1) | ota rerun | ctr-umd620 (13.10) | ctr-13.5 (13.10) | hand `mma.sync` peak |
|---|---|---|---|---|---|---|
| FP16, f32 acc | 8192 | 92.5 | 101.2 | 102.4 | 102.7 | 125.6 |
| FP16, f16 acc | 8192 | 79.6 | 94.8 | 112.5 | 113.8 | 125.6 |
| BF16, f32 acc | 8192 | 91.9 | 101.1 | 101.8 | 102.9 | 125.6 |
| TF32 | 8192 | 40.0 | 43.4 | 53.6 | 54.0 | 62.4 |
| INT8 | 8192 | 134.3 | 150.7 | 197.0 | 203.3 | 250 |
| FP8 e4m3, tensor scale | 8192 | 217.3 | 221.5 | 216.8 | 217.4 | 250 |
| MXFP8 (VEC32 ue8m0) | 8192 | 203.3 | 199.7 | 206.4 | 209.8 | 250 |
| **NVFP4** (VEC16 ue4m3) | 8192 | 382.1 | 375.0 | 398.2 | 380.5 | 499 |
| NVFP4, M=10240 N=8 K=2560 | – | 7.06 | 7.01 | **26.2** | **25.9** | – |
| FP8, M=10240 N=8 K=2560 | – | 2.20 | 2.19 | 6.72 | 7.56 | – |
| NVFP4, M=10240 N=128 K=2560 | – | 249.7 | 247.4 | 308.5 | 308.3 | – |

Every type is supported on sm_121, including NVFP4 and MXFP8. Base (quick):
FP16 99.9 / NVFP4 364 at 4096³. The first ota pass ran right after other heavy
tests and came out 5–20% low; the rerun is representative. cuBLASLt reaches
~80% of the instruction peak for FP16/FP8 and ~76% for NVFP4. **cuBLASLt 13.10
(CUDA 13.5) is much better at small-N FP8/FP4 shapes (3.7×) and at INT8/TF32.**
The `ctr-umd620` column shows the gain comes from the library, not the driver.

### 2.10 Decode matvec (Q4_0-like nibbles + fp16 scale per 32, Q8_1 activations, dp4a; % of 262 GB/s)

| shape (weights) | B | base GB/s | **ota graph GB/s** | % peak | ota stream GB/s | ctr-13.5 graph | hostreg ota |
|---|---|---|---|---|---|---|---|
| up 10240×2560 (14.7 MB) | 1 | 235.7 | **255.1** (57.8 µs) | 97% | 245.3 | 249.7 | 163 (62%) |
| up 10240×2560 | 8 | 217.3 | 239.4 | 91% | 227.7 | 239.2 | 152 |
| down 2560×10240 | 1 | 220.2 | 250.3 | 96% | 242.8 | 251.1 | – |
| down 2560×10240 | 8 | 216.6 | 236.5 | 90% | 230.5 | 237.8 | – |
| lm_head 151936×2048 (175 MB) | 1 | – | 267.1 | 102% | 266.2 | 265.1 | – |
| lm_head 151936×2048 | 8 | – | 255.2 | 97% | 254.5 | 254.0 | – |
| MoE gate_up, 512 exp of 1024×2048, top-10 (11.8 MB/layer) | 1 | 229.1 | 236.7 (49.8 µs) | 90% | – | 248.0 | – |
| MoE gate_up, B=8 (74.6 unique experts) | 8 | 246.3 | 257.4 (342 µs) | 98% | – | 259.8 | – |
| MoE down, 512 exp of 2048×512, top-10 | 1 | 208.8 | 219.9 (26.8 µs) | 84% | – | 237.4 | – |
| MoE down, B=8 | 8 | 223.6 | 241.9 (182 µs) | 92% | – | 235.3 | – |

All kernels passed the CPU-reference check. `__ldcs` (evict-first) weight loads
beat `__ldg` by 1–4% under graphs. sm_121a and sm_121f were identical within
noise.

### 2.11 Reductions and atomics (ota; base in parentheses)

- Warp 5-step `shfl_xor` reduce: 66 ns latency (1 warp), 61.8 G shfl/s aggregate.
- Block reduce: 256 threads 167 ns, 1024 threads 273 ns.
- Full fp32 array sum, 1 GiB: 262.5 GB/s (236.4).
- atomicAdd f32: same address 0.76 G/s; per-warp address 21.6 G/s; distinct
  addresses 120 G/s (137); random over 16 M floats 1.44 G/s (1.78); u32 to 1024
  hot addresses 4.2 G/s.

### 2.12 Storage and mmap (ota, Samsung MZALC4T0HBL1 3.7 TB NVMe; fio run from a throwaway container)

| test | result |
|---|---|
| fio seq read 1 MiB QD32, O_DIRECT | **14.9 GB/s** |
| fio seq read 8 MiB QD8×4 | 14.4 GB/s |
| fio rand read 4 KiB QD32×4 | 7.1 GB/s, 1.73 M IOPS, p50 68 µs |
| fio rand read 64 KiB QD16×4 | 11.8 GB/s |
| fio rand read 4 KiB QD1 | 4.1 k IOPS, p50 200 µs |
| fio seq write 1 MiB QD32 | 12.1 GB/s |
| own O_DIRECT pread 8 MiB, 4 / 8 threads | 12.7 / 10.5 GB/s |
| cold buffered pread 8 MiB, 1 / 8 threads | 1.17 / 2.53 GB/s |
| cold mmap page-in, 1 thread (touch, MADV_SEQUENTIAL, MAP_POPULATE alike) | 1.28–1.30 GB/s |
| cold mmap page-in, 8 threads (touch or MADV_WILLNEED) | 2.30 GB/s |
| cold mmap, GPU-first access (GPU faults via ATS) | **0.42 GB/s** |
| warm page cache, CPU mmap read, 1 / 8 threads | 28.2 / 93.3 GB/s |
| warm page cache, GPU reads the mmap directly (ATS) | 165 GB/s |
| `cudaHostRegister(mmap, cudaHostRegisterReadOnly)` | not supported (attribute 0) |

All cold tests ran after `drop_caches`, a transient run-time action only.
The page-cache path is the bottleneck: buffered I/O and mmap fault-in run
**6–12× slower than O_DIRECT**. Loading an 84 GB GGUF via cold mmap would take
about 65 s; with O_DIRECT it takes about 6–7 s.

## 3. Recommended configuration

**Stock DGX OS 7.6.0 after the official OTA:** kernel 7.0.0-1025-nvidia,
driver 580.178.04, CUDA toolkit 13.0.3 (nvcc 13.0.88). This is the machine's
final state. Reasons:

1. It is the measured best host config. DRAM bandwidth is +9.7% over the
   pre-OTA stack (262 vs 239 GB/s), matvec gains +7–13%, launch and graph costs
   are equal or better, and there is no throttling. The ~1% tensor-clock drop
   doesn't matter for a bandwidth-bound decoder.
2. It is NVIDIA's supported Spark stack. Newer driver branches were ruled out by
   scope.
3. CUDA 13.0.3 has no codegen deficit: matvec, membw, compute and FP4 `mma`
   matched 13.5 within noise. The only 13.5 advantages are library- and
   UMD-level (cuBLASLt 13.10 small-N FP8/FP4, ~0.5 µs cheaper stream launches
   with the 620 forward-compat UMD). The engine doesn't need either: decode
   kernels are hand-written and launched via graphs, where the UMD advantage
   disappears (0.643 vs 0.660 µs per node).

Build flags for salmon-engine:

```
nvcc -O3 -std=c++17 -arch=sm_121a   # or sm_121f; identical SASS speed, both expose FP4 mma
     -lineinfo -Xlinker -rpath=/usr/local/cuda-13.0/lib64
```

Use `sm_121a` as the default. It is the arch-specific target that the
NVFP4/MXFP4 `mma.sync ... block_scale` instructions are documented for, and it
worked with 13.0.88. Keep `sm_121f` as a CMake option; it produced the same
results. Never build for plain `sm_121` (it has no FP4/FP6 instructions). Pin
**CUDA 13.0.3** (`/usr/local/cuda-13.0`); don't depend on the system
`/usr/local/cuda` symlink.

If a prefill path ever uses cuBLASLt FP8/NVFP4 at small N, run it in an
isolated CUDA 13.5 container or user-space env (cuBLASLt 13.10), not on the
host.

## 4. Implications for salmon-engine kernel design

**Bandwidth targets.** Plan on **255 GB/s sustained** for weight streaming
(measured 255–267 for well-shaped Q4 matvec, 258 over 3 min, theoretical 273).
- A dense 4-bit decode at batch 1 should reach ≥ 95% of that.
- Batch 8 costs 7–10% (x reloads/dp4a). MoE expert gathers cost nothing
  measurable at ≥ 2 KiB contiguous runs.
- Small kernels don't reach peak on their own: a 256 KiB read is
  launch-bound (61 GB/s); 4 MiB reaches 210; ≥ 16 MiB reaches 256. Fuse small
  per-layer ops, or overlap them with PDL.

**Memory allocation.**
- Weights, KV cache and activations go in `cudaMalloc`. `cudaMallocHost` is
  also full speed and CPU-visible; use it for buffers the CPU must touch.
- Do **not** read weights from `cudaHostRegister`ed, malloc'd (ATS),
  `cudaMallocManaged` or mmap'd memory: they cap at 163 GB/s (−38%) with 40%
  higher latency.
- Don't decode straight from the GGUF mmap either (165 GB/s warm, 0.42 GB/s
  cold). Load the GGUF with **O_DIRECT reads (4 threads, 8 MiB chunks)** into
  a pinned staging buffer, then copy to `cudaMalloc`. The copy can be a kernel
  at 226 GB/s or cudaMemcpy at 60 GB/s; overlap it with the reads. Expect
  6–7 s for 84 GB instead of about 65 s through the page cache.
- Stay ≤ 64 GB per test allocation and gate allocations on `MemAvailable`; the
  box can hang instead of OOM.

**Launch cost against graphs and persistent kernels**, at ~930 kernels per token:

| strategy | per-kernel overhead | 930 kernels |
|---|---|---|
| plain stream launches | 2.05 µs (host-bound: enqueue 1.84 µs) | ≈ 1.9 ms |
| stream + PDL | 1.60 µs | ≈ 1.5 ms |
| CUDA Graph | 0.64 µs | ≈ 0.60 ms |
| **CUDA Graph + PDL edges** | **0.45 µs** | **≈ 0.42 ms** |
| persistent kernel, `grid.sync()` per step (48 blocks) | 0.78 µs | ≈ 0.72 ms |

Use **one CUDA Graph per decode step, captured with PDL**
(`cudaLaunchAttributeProgrammaticStreamSerialization`, with
`griddepcontrol.wait` at kernel entry and `launch_dependents` after the last
dependent read).
- PDL cuts per-node cost by 30% and lets each kernel's prologue overlap the
  previous tail.
- A persistent megakernel doesn't win on GB10: a grid barrier costs more than a
  PDL graph edge. Use it only where it removes kernels entirely, not as a
  1:1 replacement.
- At 0.42 ms of overhead, a token that streams ~3 GB of active weights
  (~12 ms) is overhead-bound by < 4%. For small active sets the overhead is
  what limits tokens/s, so cut the node count (fuse norm+quant+matvec, fuse
  gate/up, fuse MoE routing).
- Graph instantiate is 0.55–1.4 ms: cache graph execs per batch size and
  sequence bucket, and use `cudaGraphExecUpdate` instead of re-instantiating.
- Host sync is cheap: idle `cudaStreamSynchronize` takes 0.13 µs and a launch
  plus sync round trip takes 4.8 µs. Keep the default scheduling;
  `BlockingSync` doubles latency.
- The CPU↔GPU doorbell over C2C coherent memory costs 1.27 µs round trip,
  enough for a host-driven sampler loop without a launch.

**Tensor formats on sm_121.**
- NVFP4 (`kind::mxf4nvf4`, ue4m3 per-16 scales) and MXFP4 run at **500
  TFLOPS**, 2× FP8/INT8 (250) and 4× FP16/BF16 (125). TF32 runs at 62.
- Decode (batch 1–8) is bandwidth-bound whatever the format, so the format
  matters only through bytes per weight. Q4/NVFP4 at ~4.5 bits is right.
- Prefill and batched decode (N ≥ 128) are where NVFP4 `mma` pays off:
  cuBLASLt already gets 248–309 TFLOPS at N=128–512 on 10240×2560.
- FP16 accumulation gains nothing over FP32 accumulation; accumulate in FP32.
- dp4a on Q8 activations is enough for batch-1 matvec (it is at 97% of
  bandwidth).

**Matvec kernel pattern that hit 97%.**
- One warp per row; 16 B weight load per lane per 32-weight block, with
  `__ldcs`.
- Activations pre-quantized to Q8 with (d, d·Σq), read through L1.
- 8 warps per block, a warp shuffle reduce, and the sequence captured in a
  graph.
- For K/32 < 32 (MoE down, K=512), split the warp into 2 rows of 16 lanes. It
  still lost ~10% at B=1 (84%), so tile more rows per warp there.

**Clocks, power and thermals.** No throttling under 10 min at full tensor load
(51 W GPU, 66 °C) or streaming load. Don't change clocks or power modes; the
defaults are fine.

**Toolkit pinning.** CUDA **13.0.3** on the host, `-arch=sm_121a` (`sm_121f`
equivalent). Compare newer toolkits only in containers (`bench/spark/container.sh`).
Note that NVIDIA's CUDA 13.5 images bring the 620.70.06 forward-compat UMD, so
container numbers mix toolkit and UMD effects; run the host-built binaries in
the same container to separate them.

## 5. How to reproduce

```
rsync -a bench/spark/ spark:salmon-engine-char/bench/
ssh spark 'cd salmon-engine-char/bench && ./run.sh <label> full && ./storage.sh <label> 16'
ssh spark 'cd salmon-engine-char/bench && ./container.sh <label>-ctr'       # CUDA 13.5 in docker
python3 bench/spark/aggregate.py bench/spark/results > bench/spark/results/SUMMARY.md
```

Snapshots for rollback and the package diff are in `snapshots/` (on the Spark
under `~/salmon-engine-char/snapshots/`).

## 6. Incidents and notes

- During the OTA step, `cuda-toolkit-13-5` and `fio` (76 packages in one apt
  transaction) were installed on the host. Scope then changed to "stock host",
  so they were purged before the reboot. Every package in that transaction had
  been absent before, and none remain. fio and CUDA 13.5 ran only from
  containers (`salmon-engine-fio`, `salmon-engine-bench`, both removed; the
  `nvidia/cuda:13.5.0-devel-ubuntu24.04` image is kept).
- The OTA removed the nvidia-580 module packages for 6.17.0-1008 and
  6.17.0-1014. Those kernels remain installed but have no GPU driver; the box
  boots 7.0.0-1025 by default.
- `~/vllm-env`'s `import torch` fails with `libcudnn.so.9` / `libcusparseLt.so.0`
  missing. The venv has no `nvidia-cudnn`/`cusparselt` wheels and no system
  cuDNN exists in either snapshot, so the failure predates this work. It is
  untouched.
- No alternative driver branches (595/615) were installed (out of scope).
