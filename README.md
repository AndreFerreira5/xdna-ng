<div align="center">

<img src="assets/xdna-ng.png" alt="xdna-ng" width="200"/>

# xdna-ng

[![ci](https://github.com/AndreFerreira5/xdna-ng/actions/workflows/ci.yml/badge.svg)](https://github.com/AndreFerreira5/xdna-ng/actions/workflows/ci.yml)


Linux zero-copy bridge (`Vulkan` ↔ `amdxdna`) offloading temporal upscaling and frame generation to AMD XDNA 2 NPUs. 

</div>

AMD APU systems comprise shared system memory used by both the GPU and NPU but the kernel drivers cannot directly access
each other's allocations. `xdna-ng` exports Vulkan buffers as `dma-buf` file descriptors, imports them into `amdxdna`, 
and passes GPU completion fences across as `sync_file` / `drm_syncobj` handles without copying frames through the CPU. 
This allows division of work in gaming scenarios, for example, where the GPU only executes graphical work and the NPU 
only executes neural work, improving work efficiency, lowering frame times, and thus improving FPS.

Developed and tested on a Strix Halo laptop running Gentoo Linux `7.3.5`.

## Current State

Done:
- C11 `amdxdna` DRM wrapper (`xdna_open`, `xdna_query_info`, `dma-buf` BO import/close, `sync_file` to `drm_syncobj` import and wait)
- Hardware context creation, PDI load, and raw `ERT_START_CU` command submission
- Vulkan handoff latency benchmark (`bench_handoff`) to prove feasibility
- 8-column, 32-core AIE2P INT8 kernels via MLIR-AIE / IRON (`conv1x1` 4-layer on-chip pipeline and `conv3x3` 1-px halo)
- End-to-end validation benchmark (`bench_gate`: `<= 2.5 ms` Vulkan `dma-buf` -> 32-core NPU -> Vulkan fence round-trip under 99% GPU load)

Planned:
- QAT INT8 U-Net training and weight export for temporal upscaling, async frame generation, and RT/GI denoising
- In-process C FFI integration (`libxdna_ng`)

## Benchmarks

Measurements are taken on a Strix Halo limited at around 90W.
Each row is 5 runs of 1,000 iterations after 50 warmup iterations (mean ± sample std dev, max is the worst sample out of 5000).

### GPU-to-NPU Handoff Latency

Vulkan buffer fill and `sync_file` export -> `amdxdna` `drm_syncobj` wait (`./build/bench_handoff`), measuring pure sync overhead without NPU compute.

| Workload | Queue | p50 (µs) | p95 (µs) | p99 (µs) | max (µs) |
|---|---|---:|---:|---:|---:|
| 4 KiB fill + handoff (idle) | GFX / Compute | 18.1 ± 0.7 | 33.2 ± 1.3 | 64.3 ± 4.0 | 137.3 |
| 16 MiB fill + handoff (idle) | GFX / Compute | 50.0 ± 2.7 | 64.3 ± 3.5 | 110.6 ± 26.3 | 549.9 |
| 16 MiB fill + handoff (99% GPU load) | GFX (`qfamily 0`) | 737.9 ± 453.7 | 22116.6 ± 458.9 | 25934.5 ± 277.5 | 30421.6 |
| 16 MiB fill + handoff (99% GPU load) | Async Compute | 57.6 ± 1.7 | 106.8 ± 5.9 | 201.6 ± 18.1 | 987.3 |

Under heavy 3D load (such as while gaming), submitting on `qfamily 0` proved to stall behind full graphics frames (22-26 ms),
so moving the submission to a dedicated async compute queue avoided that stall and brought p95 down to 107 µs (p99 202 µs).

### NPU Compute & Full Round-Trip

32-core (8-column) AIE2P INT8 kernels on 16 MiB tensors (32 MiB DDR I/O) and full Vulkan `dma-buf` -> 4-layer NPU -> Vulkan round-trip (`./build/bench_gate`).

| Workload | Load | p50 (ms) | p95 (ms) | p99 (ms) | max (ms) | Throughput |
|---|---|---:|---:|---:|---:|---|
| 4-layer `conv1x1` pipeline (`conv1x1_pipe4`) | Idle | 0.540 ± 0.002 | 0.559 ± 0.005 | 0.574 ± 0.005 | 1.256 | 7.95 TOPS, 62.1 GB/s |
| `conv3x3` 32x32 (`conv3x3_8col`) | Idle | 0.713 ± 0.001 | 0.736 ± 0.004 | 0.7measuring pure sync overhead without NPU compute49 ± 0.004 | 2.991 | 13.56 TOPS, 63.3 GB/s |
| Full round-trip (`bench_gate`, 4-layer NPU) | Idle | 0.634 ± 0.001 | 0.673 ± 0.002 | 0.724 ± 0.007 | 3.515 | 58.0 GB/s |
| 4-layer `conv1x1` pipeline (`conv1x1_pipe4`) | 99% GPU | 0.806 ± 0.008 | 0.929 ± 0.010 | 0.991 ± 0.014 | 1.538 | 5.33 TOPS, 41.6 GB/s |
| `conv3x3` 32x32 (`conv3x3_8col`) | 99% GPU | 1.020 ± 0.008 | 1.149 ± 0.002 | 1.206 ± 0.011 | 1.984 | 9.48 TOPS, 44.2 GB/s |
| Full round-trip (`bench_gate`, 4-layer NPU) | 99% GPU | 1.010 ± 0.005 | 1.153 ± 0.014 | 1.250 ± 0.027 | 2.163 | 37.9 GB/s |

Both kernels saturate NPU Shim DMA bandwidth (~62-63 GB/s idle, ~42-44 GB/s under 99% 3D GPU load). The full round-trip passes the 2.5 ms ceiling objective at 1.010 ms p50 (1.250 ms p99, 2.163 ms worst out of 5,000 frames).

## Build & Run

Needs Linux `amdxdna` kernel headers (`<drm/amdxdna_accel.h>`), a C11 compiler, and `libvulkan` headers/loader.

```sh
make
./build/info # query XDNA 2 info (topology, clocks, firmware)
./build/bench_handoff # run Vulkan dma-buf + sync_file -> amdxdna benchmark
make test # library guards and BO/sync roundtrip
make test-kernel # run build/kernels/add_one.* on the NPU (0x41 -> 0x42)
make bench-kernel # steady-state add_one submit/wait latency (50 warmup + 1000 iters)
make test-dmabuf-kernel # Vulkan dma-buf -> add_one -> readback (0x41 -> 0x42)
make test-conv1x1 # 1-core INT8 1x1 conv bit-exact check
make test-conv1x1-8col # 32-core INT8 1x1 conv on 16 MiB
make test-conv1x1-pipe4 # 32-core 4-layer on-chip pipelined 1x1 conv
make test-conv3x3-8col # 32-core INT8 3x3 conv with 1-px halo
make bench-gate # full Vulkan dma-buf -> 4-layer NPU -> Vulkan wait gate
```