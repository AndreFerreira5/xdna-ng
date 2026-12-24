<div align="center">

<img src="assets/xdna-ng.png" alt="xdna-ng" width="200"/>

# xdna-ng

[![ci](https://github.com/BrikWare/brik/actions/workflows/ci.yml/badge.svg)](https://github.com/BrikWare/brik/actions/workflows/ci.yml)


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
- Raw-ioctl `add_one` kernel execution test (`make test-kernel`)

Planned:
- MLIR-AIE / IRON INT8 U-Net benchmark (target: <= 2.5 ms round-trip)
- INT8 temporal upscaling, async frame generation, and RT/GI denoising (Arm NSS / NFRU baselines)

## Benchmarks

Measured with `./build/bench_handoff` on a Strix Halo limited at around ~90W due to thermals.
Each row is 5 runs of 1,000 iterations after 50 warmup iterations (mean ± sample std dev, max is the worst sample out of 5000).

| Workload | Queue | p50 (µs) | p95 (µs) | p99 (µs) | max (µs) |
|---|---|---:|---:|---:|---:|
| 4 KiB fill + handoff (idle) | GFX / Compute | 18.1 ± 0.7 | 33.2 ± 1.3 | 64.3 ± 4.0 | 137.3 |
| 16 MiB fill + handoff (idle) | GFX / Compute | 50.0 ± 2.7 | 64.3 ± 3.5 | 110.6 ± 26.3 | 549.9 |
| 16 MiB fill + handoff (99% GPU load) | GFX (`qfamily 0`) | 737.9 ± 453.7 | 22116.6 ± 458.9 | 25934.5 ± 277.5 | 30421.6 |
| 16 MiB fill + handoff (99% GPU load) | Async Compute | 57.6 ± 1.7 | 106.8 ± 5.9 | 201.6 ± 18.1 | 987.3 |

Under heavy 3D load (such as while gaming), submitting on `qfamily 0` proved to stall behind full graphics frames (22-26 ms),
so moving the submission to a dedicated async compute queue avoided that stall and brought p95 down to 107 µs (p99 202 µs).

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
```