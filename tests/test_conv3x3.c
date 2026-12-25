// 8-column (32-core) vectorized INT8 3x3 conv (aie::mmul<8,8,8>) test + benchmark.
// Run with `make test-conv3x3-8col`.

#include "xdna_ng.h"

#include <drm/amdxdna_accel.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define DEV_HEAP_SIZE (64u * 1024u * 1024u)
#define N_COLS        8u
#define N_TILES       8192u // 32 cores x 256 tiles = 524,288 pixels (16 MiB out)
#define TILE_A_BYTES  (6u * 4u * 18u * 8u)  // 3,456 B
#define TILE_W_BYTES  (9u * 4u * 4u * 64u)  // 9,216 B
#define TILE_C_BYTES  (4u * 4u * 16u * 8u)  // 2,048 B
#define FULL_A_BYTES  ((size_t)N_TILES * TILE_A_BYTES)
#define FULL_C_BYTES  ((size_t)N_TILES * TILE_C_BYTES)
#define CMD_BO_SIZE   4096u
#define WAIT_NS       2000000000LL
#define WARMUP        50
#define ITERS         1000

static void flush_range(const void *p, size_t len) {
    uintptr_t start = (uintptr_t)p & ~(uintptr_t)63;
    uintptr_t end = (uintptr_t)p + len;
    for (uintptr_t a = start; a < end; a += 64) {
        __builtin_ia32_clflush((const void *)a);
    }
    __sync_synchronize();
}

static int read_file(const char *path, uint8_t **out, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (!f) return -errno;
    if (fseek(f, 0, SEEK_END) != 0) { int rc = -errno; fclose(f); return rc; }
    long sz = ftell(f);
    if (sz <= 0) { fclose(f); return -EINVAL; }
    rewind(f);
    uint8_t *buf = malloc((size_t)sz);
    if (!buf) { fclose(f); return -ENOMEM; }
    if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) { free(buf); fclose(f); return -EIO; }
    fclose(f);
    *out = buf;
    *out_size = (size_t)sz;
    return 0;
}

static uint8_t *dev_bo_cpu(const xdna_bo *heap, const xdna_bo *bo) {
    if (bo->xdna_addr < heap->xdna_addr ||
        bo->xdna_addr - heap->xdna_addr + bo->size > heap->size) {
        return NULL;
    }
    return (uint8_t *)heap->mapped + (bo->xdna_addr - heap->xdna_addr);
}

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void cpu_ref_tile(const int8_t *A, const int8_t *W, int8_t *C) {
    for (int y = 0; y < 4; y++) {
        for (int n = 0; n < 4; n++) {
            for (int xb = 0; xb < 2; xb++) {
                int32_t acc[8][8] = {0};
                for (int tap = 0; tap < 9; tap++) {
                    int ky = tap / 3;
                    int kx = tap % 3;
                    const int8_t *wt = W + tap * 1024;
                    for (int k = 0; k < 4; k++) {
                        const int8_t *ab = A + ((y + ky) * 4 + k) * (18 * 8) + (xb * 8 + kx) * 8;
                        const int8_t *bb = wt + (k * 4 + n) * 64;
                        for (int r = 0; r < 8; r++) {
                            for (int c = 0; c < 8; c++) {
                                int32_t s = 0;
                                for (int j = 0; j < 8; j++) {
                                    s += (int32_t)ab[r * 8 + j] * (int32_t)bb[j * 8 + c];
                                }
                                acc[r][c] += s;
                            }
                        }
                    }
                }
                int8_t *cb = C + (y * 4 + n) * (16 * 8) + xb * 64;
                for (int r = 0; r < 8; r++) {
                    for (int c = 0; c < 8; c++) {
                        int32_t v = acc[r][c];
                        if (v < 0) v = 0;
                        if (v > 127) v = 127;
                        cb[r * 8 + c] = (int8_t)v;
                    }
                }
            }
        }
    }
}

int main(int argc, char **argv) {
    const char *pdi_path = argc > 1 ? argv[1] : "build/kernels/conv3x3_8col.pdi";
    const char *insts_path = argc > 2 ? argv[2] : "build/kernels/conv3x3_8col_insts.bin";

    uint8_t *pdi = NULL, *insts = NULL;
    size_t pdi_size = 0, insts_size = 0;
    int8_t *expected = malloc(FULL_C_BYTES);
    xdna_dev dev = { .fd = -1 };
    xdna_bo heap = {0}, pdi_bo = {0}, insts_bo = {0};
    xdna_bo bo_a = {0}, bo_w = {0}, bo_c = {0}, cmd = {0};
    xdna_ctx ctx = {0};
    int exit_code = 1;

    if (!expected) { fprintf(stderr, "oom\n"); goto cleanup; }

    int rc = read_file(pdi_path, &pdi, &pdi_size);
    if (rc < 0) { fprintf(stderr, "pdi %s: %s\n", pdi_path, strerror(-rc)); goto cleanup; }
    rc = read_file(insts_path, &insts, &insts_size);
    if (rc < 0 || insts_size % 4 != 0) { fprintf(stderr, "insts %s: bad\n", insts_path); goto cleanup; }

    rc = xdna_open(&dev, NULL);
    if (rc < 0) { fprintf(stderr, "xdna_open: %s\n", strerror(-rc)); goto cleanup; }

    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_DEV_HEAP, DEV_HEAP_SIZE, &heap);
    if (rc < 0 || xdna_bo_mmap(&dev, &heap) < 0) { fprintf(stderr, "dev heap failed\n"); goto cleanup; }

    rc = xdna_ctx_create(&dev, N_COLS * 4u, &ctx);
    if (rc < 0) { fprintf(stderr, "ctx create: %s\n", strerror(-rc)); goto cleanup; }

    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_DEV, (uint32_t)pdi_size, &pdi_bo);
    if (rc < 0) { fprintf(stderr, "pdi bo alloc: %s\n", strerror(-rc)); goto cleanup; }
    uint8_t *pdi_cpu = dev_bo_cpu(&heap, &pdi_bo);
    if (!pdi_cpu) { fprintf(stderr, "pdi bo outside heap\n"); goto cleanup; }
    memcpy(pdi_cpu, pdi, pdi_size);
    flush_range(pdi_cpu, pdi_size);

    rc = xdna_ctx_config_pdi(&dev, &ctx, &pdi_bo);
    if (rc < 0) { fprintf(stderr, "ctx config pdi: %s\n", strerror(-rc)); goto cleanup; }

    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_DEV, (uint32_t)insts_size, &insts_bo);
    if (rc < 0) { fprintf(stderr, "insts bo alloc: %s\n", strerror(-rc)); goto cleanup; }
    uint8_t *insts_cpu = dev_bo_cpu(&heap, &insts_bo);
    if (!insts_cpu) { fprintf(stderr, "insts bo outside heap\n"); goto cleanup; }
    memcpy(insts_cpu, insts, insts_size);
    flush_range(insts_cpu, insts_size);

    if (xdna_bo_alloc(&dev, AMDXDNA_BO_SHMEM, FULL_A_BYTES, &bo_a) < 0 ||
        xdna_bo_alloc(&dev, AMDXDNA_BO_SHMEM, TILE_W_BYTES, &bo_w) < 0 ||
        xdna_bo_alloc(&dev, AMDXDNA_BO_SHMEM, FULL_C_BYTES, &bo_c) < 0 ||
        xdna_bo_alloc(&dev, AMDXDNA_BO_CMD, CMD_BO_SIZE, &cmd) < 0) {
        fprintf(stderr, "bo alloc failed\n");
        goto cleanup;
    }
    if (xdna_bo_mmap(&dev, &bo_a) < 0 || xdna_bo_mmap(&dev, &bo_w) < 0 ||
        xdna_bo_mmap(&dev, &bo_c) < 0 || xdna_bo_mmap(&dev, &cmd) < 0) {
        fprintf(stderr, "bo mmap failed\n");
        goto cleanup;
    }

    int8_t *a_cpu = bo_a.mapped;
    int8_t *w_cpu = bo_w.mapped;
    int8_t *c_cpu = bo_c.mapped;
    // Small sparse values so 9x32 dot products stay well inside [-128, 127] at shift=0
    for (size_t i = 0; i < FULL_A_BYTES; i++) {
        a_cpu[i] = (int8_t)((int)(i * 7 + 3) % 3 - 1); // [-1, 1]
    }
    for (size_t i = 0; i < TILE_W_BYTES; i++) {
        w_cpu[i] = (i % 7 == 0) ? (int8_t)((i & 1) ? 1 : -1) : 0;
    }
    memset(c_cpu, 0x55, FULL_C_BYTES);
    flush_range(a_cpu, FULL_A_BYTES);
    flush_range(w_cpu, TILE_W_BYTES);
    flush_range(c_cpu, FULL_C_BYTES);

    // Verify 16 sample tiles spread across all 8 columns (full 8192-tile CPU ref would take ~2s)
    // plus check every tile's first/last bytes; or compute full ref on 64 tiles across all 32 cores
    uint32_t sample_stride = N_TILES / 64u;
    for (uint32_t s = 0; s < 64u; s++) {
        uint32_t t = s * sample_stride;
        cpu_ref_tile(a_cpu + (size_t)t * TILE_A_BYTES, w_cpu, expected + (size_t)t * TILE_C_BYTES);
    }

    uint32_t *pkt = cmd.mapped;
    memset(pkt, 0, cmd.size);
    pkt[0] = (3u << 28) | (0u << 23) | (16u << 12) | 1u;
    pkt[1] = 1u;
    uint8_t *args = (uint8_t *)&pkt[2];
    uint64_t op = 3;
    uint64_t iaddr = insts_bo.xdna_addr;
    uint32_t iwords = (uint32_t)(insts_size / 4);
    uint64_t a_addr = bo_a.xdna_addr;
    uint64_t w_addr = bo_w.xdna_addr;
    uint64_t c_addr = bo_c.xdna_addr;
    memcpy(args + 0x00, &op, 8);
    memcpy(args + 0x08, &iaddr, 8);
    memcpy(args + 0x10, &iwords, 4);
    memcpy(args + 0x14, &a_addr, 8);
    memcpy(args + 0x1c, &w_addr, 8);
    memcpy(args + 0x24, &c_addr, 8);
    flush_range(pkt, 17 * 4);

    uint32_t handles[4] = { insts_bo.handle, bo_a.handle, bo_w.handle, bo_c.handle };
    uint64_t seq = 0;
    int64_t t0 = now_ns();
    rc = xdna_exec(&dev, &ctx, &cmd, handles, 4, &seq);
    if (rc < 0) { fprintf(stderr, "xdna_exec: %s\n", strerror(-rc)); goto cleanup; }
    rc = xdna_ctx_wait(&dev, &ctx, seq, WAIT_NS);
    if (rc < 0) { fprintf(stderr, "xdna_ctx_wait: %s\n", strerror(-rc)); goto cleanup; }
    int64_t t1 = now_ns();

    flush_range(c_cpu, FULL_C_BYTES);
    size_t bad = 0, first_bad = 0;
    for (uint32_t s = 0; s < 64u; s++) {
        uint32_t t = s * sample_stride;
        for (size_t i = 0; i < TILE_C_BYTES; i++) {
            size_t idx = (size_t)t * TILE_C_BYTES + i;
            if (c_cpu[idx] != expected[idx]) {
                if (bad == 0) first_bad = idx;
                bad++;
            }
        }
    }
    if (bad != 0) {
        fprintf(stderr, "verify FAILED: %zu wrong in 64 sampled tiles, first at %zu (got=%d expected=%d)\n",
                bad, first_bad, (int)c_cpu[first_bad], (int)expected[first_bad]);
        goto cleanup;
    }
    printf("conv3x3 (8 cols, 32 cores) verify OK: 64 sampled tiles across all 32 cores bit-exact (cold=%.1f us)\n",
           (double)(t1 - t0) / 1000.0);

    for (int i = 0; i < WARMUP; i++) {
        pkt[0] = (3u << 28) | (0u << 23) | (16u << 12) | 1u;
        flush_range(pkt, 64);
        if (xdna_exec(&dev, &ctx, &cmd, handles, 4, &seq) < 0 ||
            xdna_ctx_wait(&dev, &ctx, seq, WAIT_NS) < 0) {
            fprintf(stderr, "warmup iter %d failed\n", i);
            goto cleanup;
        }
    }
    uint64_t samples[ITERS];
    double sum_ns = 0.0;
    for (int i = 0; i < ITERS; i++) {
        int64_t w0 = now_ns();
        pkt[0] = (3u << 28) | (0u << 23) | (16u << 12) | 1u;
        flush_range(pkt, 64);
        if (xdna_exec(&dev, &ctx, &cmd, handles, 4, &seq) < 0 ||
            xdna_ctx_wait(&dev, &ctx, seq, WAIT_NS) < 0) {
            fprintf(stderr, "warm iter %d failed\n", i);
            goto cleanup;
        }
        samples[i] = (uint64_t)(now_ns() - w0);
        sum_ns += (double)samples[i];
    }
    qsort(samples, ITERS, sizeof(samples[0]), cmp_u64);
    double p50_us = (double)samples[ITERS / 2] / 1e3;
    double ops = (double)N_TILES * 64.0 * 9.0 * 32.0 * 32.0 * 2.0; // 9.66 GOPS
    double gbps = (double)(FULL_A_BYTES + FULL_C_BYTES) / (p50_us * 1e3);
    printf("conv3x3 (8 cols, 32 cores) warm (%d iters): "
           "min=%.1f  p50=%.1f  p95=%.1f  p99=%.1f  max=%.1f  mean=%.1f us (%.3f ms p50) | %.2f TOPS | %.1f GB/s DDR\n",
           ITERS, (double)samples[0] / 1e3, p50_us, (double)samples[ITERS * 95 / 100] / 1e3,
           (double)samples[ITERS * 99 / 100] / 1e3, (double)samples[ITERS - 1] / 1e3,
           sum_ns / (double)ITERS / 1e3, p50_us / 1e3, ops / (p50_us * 1e6), gbps);
    exit_code = 0;

cleanup:
    if (dev.fd >= 0) {
        xdna_ctx_destroy(&dev, &ctx);
        xdna_bo_close(&dev, &cmd);
        xdna_bo_close(&dev, &bo_c);
        xdna_bo_close(&dev, &bo_w);
        xdna_bo_close(&dev, &bo_a);
        xdna_bo_close(&dev, &insts_bo);
        xdna_bo_close(&dev, &pdi_bo);
        xdna_bo_close(&dev, &heap);
        xdna_close(&dev);
    }
    free(expected);
    free(insts);
    free(pdi);
    return exit_code;
}
