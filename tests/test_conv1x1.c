// 1-core vectorized INT8 1x1 conv (aie::mmul<4,8,8>) correctness + latency test.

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
#define TILE_A_BYTES  (64u * 32u)
#define TILE_B_BYTES  (32u * 32u)
#define TILE_C_BYTES  (64u * 32u)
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

static void cpu_ref_tile(const int8_t *A, const int8_t *B, int8_t *C) {
    // Blocked layout matching conv1x1.cc:
    // A[16][4][4][8], B[4][4][8][8], C[16][4][4][8]
    for (int m = 0; m < 16; m++) {
        for (int n = 0; n < 4; n++) {
            int32_t acc[4][8] = {0};
            for (int k = 0; k < 4; k++) {
                const int8_t *ab = A + (m * 4 + k) * 32;
                const int8_t *bb = B + (k * 4 + n) * 64;
                for (int r = 0; r < 4; r++) {
                    for (int c = 0; c < 8; c++) {
                        int32_t s = 0;
                        for (int j = 0; j < 8; j++) {
                            s += (int32_t)ab[r * 8 + j] * (int32_t)bb[j * 8 + c];
                        }
                        acc[r][c] += s;
                    }
                }
            }
            int8_t *cb = C + (m * 4 + n) * 32;
            for (int r = 0; r < 4; r++) {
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

int main(int argc, char **argv) {
    const char *pdi_path = argc > 1 ? argv[1] : "build/kernels/conv1x1.pdi";
    const char *insts_path = argc > 2 ? argv[2] : "build/kernels/conv1x1_insts.bin";
    const uint32_t n_cols = argc > 3 ? (uint32_t)strtoul(argv[3], NULL, 10) : 1u;
    const uint32_t n_tiles = argc > 4 ? (uint32_t)strtoul(argv[4], NULL, 10) : 4u;
    const uint32_t n_layers = argc > 5 ? (uint32_t)strtoul(argv[5], NULL, 10) : 1u;
    const size_t full_a_bytes = (size_t)n_tiles * TILE_A_BYTES;
    const size_t full_b_bytes = (size_t)n_layers * TILE_B_BYTES;
    const size_t full_c_bytes = (size_t)n_tiles * TILE_C_BYTES;

    uint8_t *pdi = NULL, *insts = NULL;
    size_t pdi_size = 0, insts_size = 0;
    int8_t *expected = malloc(full_c_bytes);
    xdna_dev dev = { .fd = -1 };
    xdna_bo heap = {0}, pdi_bo = {0}, insts_bo = {0};
    xdna_bo bo_a = {0}, bo_b = {0}, bo_c = {0}, cmd = {0};
    xdna_ctx ctx = {0};
    int exit_code = 1;

    if (!expected) { fprintf(stderr, "oom\n"); goto cleanup; }

    int rc = read_file(pdi_path, &pdi, &pdi_size);
    if (rc < 0) { fprintf(stderr, "pdi %s: %s\n", pdi_path, strerror(-rc)); goto cleanup; }
    rc = read_file(insts_path, &insts, &insts_size);
    if (rc < 0 || insts_size % 4 != 0) { fprintf(stderr, "insts %s: %s\n", insts_path, rc < 0 ? strerror(-rc) : "bad size"); goto cleanup; }

    rc = xdna_open(&dev, NULL);
    if (rc < 0) { fprintf(stderr, "xdna_open: %s\n", strerror(-rc)); goto cleanup; }

    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_DEV_HEAP, DEV_HEAP_SIZE, &heap);
    if (rc < 0 || xdna_bo_mmap(&dev, &heap) < 0) { fprintf(stderr, "dev heap failed\n"); goto cleanup; }

    rc = xdna_ctx_create(&dev, n_cols * 4u, &ctx);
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

    if (xdna_bo_alloc(&dev, AMDXDNA_BO_SHMEM, full_a_bytes, &bo_a) < 0 ||
        xdna_bo_alloc(&dev, AMDXDNA_BO_SHMEM, full_b_bytes, &bo_b) < 0 ||
        xdna_bo_alloc(&dev, AMDXDNA_BO_SHMEM, full_c_bytes, &bo_c) < 0 ||
        xdna_bo_alloc(&dev, AMDXDNA_BO_CMD, CMD_BO_SIZE, &cmd) < 0) {
        fprintf(stderr, "bo alloc failed\n");
        goto cleanup;
    }
    if (xdna_bo_mmap(&dev, &bo_a) < 0 || xdna_bo_mmap(&dev, &bo_b) < 0 ||
        xdna_bo_mmap(&dev, &bo_c) < 0 || xdna_bo_mmap(&dev, &cmd) < 0) {
        fprintf(stderr, "bo mmap failed\n");
        goto cleanup;
    }

    int8_t *a_cpu = bo_a.mapped;
    int8_t *b_cpu = bo_b.mapped;
    int8_t *c_cpu = bo_c.mapped;
    for (size_t i = 0; i < full_a_bytes; i++) {
        a_cpu[i] = (int8_t)((int)(i * 7 + 3) % 5 - 2); // [-2, 2]
    }
    if (n_layers == 1) {
        for (size_t i = 0; i < full_b_bytes; i++) {
            b_cpu[i] = (int8_t)((int)(i * 11 + 1) % 3 - 1); // [-1, 1]
        }
    } else {
        // Sparse weights for multi-layer shift=0 chain (keeps activations in [-128, 127])
        memset(b_cpu, 0, full_b_bytes);
        for (uint32_t l = 0; l < n_layers; l++) {
            int8_t *wl = b_cpu + (size_t)l * TILE_B_BYTES;
            for (int c = 0; c < 32; c++) {
                int r0 = (c + (int)l * 3) % 32;
                int r1 = (c + (int)l * 7 + 1) % 32;
                wl[((r0 / 8) * 4 + (c / 8)) * 64 + (r0 % 8) * 8 + (c % 8)] = 1;
                wl[((r1 / 8) * 4 + (c / 8)) * 64 + (r1 % 8) * 8 + (c % 8)] = (c & 1) ? 1 : -1;
            }
        }
    }
    memset(c_cpu, 0x55, full_c_bytes);
    flush_range(a_cpu, full_a_bytes);
    flush_range(b_cpu, full_b_bytes);
    flush_range(c_cpu, full_c_bytes);

    int8_t tmp0[TILE_C_BYTES], tmp1[TILE_C_BYTES];
    for (uint32_t t = 0; t < n_tiles; t++) {
        const int8_t *src = a_cpu + (size_t)t * TILE_A_BYTES;
        int8_t *dst = expected + (size_t)t * TILE_C_BYTES;
        if (n_layers == 1) {
            cpu_ref_tile(src, b_cpu, dst);
        } else {
            for (uint32_t l = 0; l < n_layers; l++) {
                int8_t *cur_dst = (l == n_layers - 1) ? dst : ((l & 1) ? tmp1 : tmp0);
                cpu_ref_tile(src, b_cpu + (size_t)l * TILE_B_BYTES, cur_dst);
                src = cur_dst;
            }
        }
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
    uint64_t b_addr = bo_b.xdna_addr;
    uint64_t c_addr = bo_c.xdna_addr;
    memcpy(args + 0x00, &op, 8);
    memcpy(args + 0x08, &iaddr, 8);
    memcpy(args + 0x10, &iwords, 4);
    memcpy(args + 0x14, &a_addr, 8);
    memcpy(args + 0x1c, &b_addr, 8);
    memcpy(args + 0x24, &c_addr, 8);
    flush_range(pkt, 17 * 4);

    uint32_t handles[4] = { insts_bo.handle, bo_a.handle, bo_b.handle, bo_c.handle };
    uint64_t seq = 0;
    int64_t t0 = now_ns();
    rc = xdna_exec(&dev, &ctx, &cmd, handles, 4, &seq);
    if (rc < 0) { fprintf(stderr, "xdna_exec: %s\n", strerror(-rc)); goto cleanup; }
    rc = xdna_ctx_wait(&dev, &ctx, seq, WAIT_NS);
    if (rc < 0) { fprintf(stderr, "xdna_ctx_wait: %s\n", strerror(-rc)); goto cleanup; }
    int64_t t1 = now_ns();

    flush_range(c_cpu, full_c_bytes);
    size_t bad = 0, first_bad = 0;
    for (size_t i = 0; i < full_c_bytes; i++) {
        if (c_cpu[i] != expected[i]) {
            if (bad == 0) first_bad = i;
            bad++;
        }
    }
    if (bad != 0) {
        fprintf(stderr, "verify FAILED: %zu/%zu wrong, first at %zu (got=%d expected=%d)\n",
                bad, full_c_bytes, first_bad, (int)c_cpu[first_bad], (int)expected[first_bad]);
        goto cleanup;
    }
    printf("conv1x1 (%u cols) verify OK: %zu bytes bit-exact (cold=%.1f us)\n",
           n_cols, full_c_bytes, (double)(t1 - t0) / 1000.0);

    // Warm timing (50 warmup + 1000 iters)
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
    double ops = (double)n_layers * (double)n_tiles * 64.0 * 32.0 * 32.0 * 2.0; // MAC = 2 ops
    double gbps = (double)(full_a_bytes + full_c_bytes) / (p50_us * 1e3);
    printf("conv1x1 (%u cols x %u layers) warm (%d iters): "
           "min=%.1f  p50=%.1f  p95=%.1f  p99=%.1f  max=%.1f  mean=%.1f us (%.3f ms p50) | %.2f TOPS | %.1f GB/s DDR\n",
           n_cols, n_layers, ITERS,
           (double)samples[0] / 1e3, p50_us, (double)samples[ITERS * 95 / 100] / 1e3,
           (double)samples[ITERS * 99 / 100] / 1e3, (double)samples[ITERS - 1] / 1e3,
           sum_ns / (double)ITERS / 1e3, p50_us / 1e3, ops / (p50_us * 1e6), gbps);
    exit_code = 0;

cleanup:
    if (dev.fd >= 0) {
        xdna_ctx_destroy(&dev, &ctx);
        xdna_bo_close(&dev, &cmd);
        xdna_bo_close(&dev, &bo_c);
        xdna_bo_close(&dev, &bo_b);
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
