// Steady-state add_one submit/wait latency plus a two-queued-job check.
// Run with `make bench-kernel`.
//
// The timing loop reuses one context, one command BO and one in/out pair, so
// the numbers are submit + fence wait on a warm context (two ioctls and the
// driver wakeup), not pure NPU execution time.
//
// The two-job check relies on the hwctx syncobj being a dma-fence chain: waiting
// on seq 0 (point 0) waits for the chain head, so it returns only after the
// second queued job finished too.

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
#define FRAME_BYTES 4096u
#define CMD_BO_SIZE 4096u
#define WAIT_TIMEOUT_NS 2000000000LL
#define WARMUP 50
#define ITERS 1000

static void flush_range(const void *p, size_t len) {
    if (len == 0) {
        return;
    }
    uintptr_t start = (uintptr_t)p & ~(uintptr_t)63;
    uintptr_t end = (uintptr_t)p + len;
    for (uintptr_t a = start; a < end; a += 64) {
        __builtin_ia32_clflush((const void *)a);
    }
    __sync_synchronize();
}

static int read_file(const char *path, uint8_t **out, size_t *out_size) {
    FILE *f = fopen(path, "rb");
    if (f == NULL) {
        return -errno;
    }
    if (fseek(f, 0, SEEK_END) != 0) {
        int rc = -errno;
        fclose(f);
        return rc;
    }
    long size = ftell(f);
    if (size <= 0) {
        fclose(f);
        return -EINVAL;
    }
    rewind(f);
    uint8_t *buf = malloc((size_t)size);
    if (buf == NULL) {
        fclose(f);
        return -ENOMEM;
    }
    if (fread(buf, 1, (size_t)size, f) != (size_t)size) {
        free(buf);
        fclose(f);
        return -EIO;
    }
    fclose(f);
    *out = buf;
    *out_size = (size_t)size;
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

static void build_packet(xdna_bo *cmd, const xdna_bo *insts_bo, uint32_t insts_words,
                         const xdna_bo *in, const xdna_bo *out) {
    uint32_t *pkt = cmd->mapped;
    memset(pkt, 0, cmd->size);
    pkt[0] = (3u << 28) | (0u << 23) | (16u << 12) | 1u; // ERT_CU, START_CU, 16 words, NEW
    pkt[1] = 1u;
    uint8_t *args = (uint8_t *)&pkt[2];
    uint64_t arg0 = 3;
    uint64_t arg1 = insts_bo->xdna_addr;
    uint32_t arg2 = insts_words;
    uint64_t arg3 = in->xdna_addr;
    uint64_t arg4 = out->xdna_addr;
    memcpy(args + 0x00, &arg0, 8);
    memcpy(args + 0x08, &arg1, 8);
    memcpy(args + 0x10, &arg2, 4);
    memcpy(args + 0x14, &arg3, 8);
    memcpy(args + 0x1c, &arg4, 8);
    flush_range(pkt, 17 * 4);
}

static size_t count_bad(xdna_bo *bo) {
    flush_range(bo->mapped, FRAME_BYTES);
    const volatile uint8_t *p = bo->mapped;
    size_t bad = 0;
    for (size_t i = 0; i < FRAME_BYTES; i++) {
        if (p[i] != 0x42) {
            bad++;
        }
    }
    return bad;
}

static int cmp_u64(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a;
    const uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static void print_stats(const char *label, uint64_t *v, size_t n) {
    qsort(v, n, sizeof(v[0]), cmp_u64);
    double sum = 0;
    for (size_t i = 0; i < n; i++) {
        sum += (double)v[i];
    }
    printf("  %-5s min=%6.1f  p50=%6.1f  p95=%6.1f  p99=%6.1f  max=%6.1f  mean=%6.1f us\n",
           label, v[0] / 1000.0, v[n / 2] / 1000.0, v[n * 95 / 100] / 1000.0,
           v[n * 99 / 100] / 1000.0, v[n - 1] / 1000.0, sum / (double)n / 1000.0);
}

int main(int argc, char **argv) {
    const char *pdi_path = argc > 1 ? argv[1] : "build/kernels/add_one.pdi";
    const char *insts_path = argc > 2 ? argv[2] : "build/kernels/add_one_insts.bin";

    uint8_t *pdi = NULL;
    uint8_t *insts = NULL;
    size_t pdi_size = 0;
    size_t insts_size = 0;
    uint64_t *exec_ns = NULL;
    uint64_t *total_ns = NULL;
    xdna_dev dev = { .fd = -1 };
    xdna_bo heap = {0};
    xdna_bo pdi_bo = {0};
    xdna_bo in = {0};
    xdna_bo out = {0};
    xdna_bo out2 = {0};
    xdna_bo insts_bo = {0};
    xdna_bo cmd = {0};
    xdna_bo cmd2 = {0};
    xdna_ctx ctx = {0};
    uint64_t seq = 0;
    int rc = 0;
    int exit_code = 1;

    rc = read_file(pdi_path, &pdi, &pdi_size);
    if (rc < 0) {
        fprintf(stderr, "pdi %s: %s\n", pdi_path, strerror(-rc));
        goto cleanup;
    }
    rc = read_file(insts_path, &insts, &insts_size);
    if (rc < 0 || insts_size % 4 != 0) {
        fprintf(stderr, "insts %s: %s\n", insts_path, rc < 0 ? strerror(-rc) : "bad size");
        goto cleanup;
    }

    rc = xdna_open(&dev, NULL);
    if (rc < 0) {
        fprintf(stderr, "xdna_open: %s\n", strerror(-rc));
        goto cleanup;
    }

    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_DEV_HEAP, DEV_HEAP_SIZE, &heap);
    if (rc < 0) {
        fprintf(stderr, "dev heap alloc: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_bo_mmap(&dev, &heap);
    if (rc < 0) {
        fprintf(stderr, "dev heap mmap: %s\n", strerror(-rc));
        goto cleanup;
    }

    rc = xdna_ctx_create(&dev, 4, &ctx);
    if (rc < 0) {
        fprintf(stderr, "ctx create: %s\n", strerror(-rc));
        goto cleanup;
    }

    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_DEV, pdi_size, &pdi_bo);
    if (rc < 0) {
        fprintf(stderr, "pdi bo alloc: %s\n", strerror(-rc));
        goto cleanup;
    }
    uint8_t *pdi_cpu = dev_bo_cpu(&heap, &pdi_bo);
    if (pdi_cpu == NULL) {
        fprintf(stderr, "pdi bo outside heap\n");
        goto cleanup;
    }
    memcpy(pdi_cpu, pdi, pdi_size);
    flush_range(pdi_cpu, pdi_size);

    rc = xdna_ctx_config_pdi(&dev, &ctx, &pdi_bo);
    if (rc < 0) {
        fprintf(stderr, "ctx config pdi: %s\n", strerror(-rc));
        goto cleanup;
    }

    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_DEV, insts_size, &insts_bo);
    if (rc < 0) {
        fprintf(stderr, "insts bo alloc: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_SHMEM, FRAME_BYTES, &in);
    if (rc < 0) {
        fprintf(stderr, "in bo alloc: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_SHMEM, FRAME_BYTES, &out);
    if (rc < 0) {
        fprintf(stderr, "out bo alloc: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_SHMEM, FRAME_BYTES, &out2);
    if (rc < 0) {
        fprintf(stderr, "out2 bo alloc: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_CMD, CMD_BO_SIZE, &cmd);
    if (rc < 0) {
        fprintf(stderr, "cmd bo alloc: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_CMD, CMD_BO_SIZE, &cmd2);
    if (rc < 0) {
        fprintf(stderr, "cmd2 bo alloc: %s\n", strerror(-rc));
        goto cleanup;
    }

    struct { xdna_bo *bo; const char *name; } maps[] = {
        { &in, "in" }, { &out, "out" }, { &out2, "out2" },
        { &cmd, "cmd" }, { &cmd2, "cmd2" },
    };
    for (size_t i = 0; i < sizeof(maps) / sizeof(maps[0]); i++) {
        rc = xdna_bo_mmap(&dev, maps[i].bo);
        if (rc < 0) {
            fprintf(stderr, "%s bo mmap: %s\n", maps[i].name, strerror(-rc));
            goto cleanup;
        }
    }

    uint8_t *insts_cpu = dev_bo_cpu(&heap, &insts_bo);
    uint8_t *in_cpu = in.mapped;
    uint8_t *out_cpu = out.mapped;
    uint8_t *out2_cpu = out2.mapped;
    uint32_t *pkt = cmd.mapped;
    uint32_t *pkt2 = cmd2.mapped;
    if (insts_cpu == NULL) {
        fprintf(stderr, "insts bo outside heap\n");
        goto cleanup;
    }
    memcpy(insts_cpu, insts, insts_size);
    flush_range(insts_cpu, insts_size);

    build_packet(&cmd, &insts_bo, (uint32_t)(insts_size / 4), &in, &out);
    build_packet(&cmd2, &insts_bo, (uint32_t)(insts_size / 4), &in, &out2);

    memset(in_cpu, 0x41, FRAME_BYTES);
    memset(out_cpu, 0x00, FRAME_BYTES);
    memset(out2_cpu, 0x00, FRAME_BYTES);
    flush_range(in_cpu, FRAME_BYTES);
    flush_range(out_cpu, FRAME_BYTES);
    flush_range(out2_cpu, FRAME_BYTES);

    // Queue two jobs before waiting on the first. Point 0 resolves to the
    // chain head (job B), so returning means both jobs are done.
    uint32_t arg_handles[3] = { insts_bo.handle, in.handle, out.handle };
    uint32_t arg_handles2[3] = { insts_bo.handle, in.handle, out2.handle };
    uint64_t seq_a = 0;
    uint64_t seq_b = 0;

    rc = xdna_exec(&dev, &ctx, &cmd, arg_handles, 3, &seq_a);
    if (rc < 0) {
        fprintf(stderr, "exec job A: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_exec(&dev, &ctx, &cmd2, arg_handles2, 3, &seq_b);
    if (rc < 0) {
        fprintf(stderr, "exec job B: %s\n", strerror(-rc));
        goto cleanup;
    }
    if (seq_b != seq_a + 1) {
        fprintf(stderr, "unexpected seqs: A=%" PRIu64 " B=%" PRIu64 "\n", seq_a, seq_b);
        goto cleanup;
    }

    rc = xdna_ctx_wait(&dev, &ctx, seq_a, WAIT_TIMEOUT_NS);
    if (rc < 0) {
        fprintf(stderr, "wait seq %" PRIu64 ": %s\n", seq_a, strerror(-rc));
        goto cleanup;
    }
    size_t bad_a = count_bad(&out);
    size_t bad_b = count_bad(&out2);
    unsigned state_a = pkt[0] & 0xFu;
    unsigned state_b = pkt2[0] & 0xFu;
    printf("two queued jobs: seq %" PRIu64 "/%" PRIu64 ", states %u/%u, bad %zu/%zu\n",
           seq_a, seq_b, state_a, state_b, bad_a, bad_b);
    if (state_a != 4 || state_b != 4 || bad_a != 0 || bad_b != 0) {
        fprintf(stderr, "two-job check failed\n");
        goto cleanup;
    }

    rc = xdna_ctx_wait(&dev, &ctx, seq_b, WAIT_TIMEOUT_NS);
    if (rc < 0) {
        fprintf(stderr, "wait seq %" PRIu64 ": %s\n", seq_b, strerror(-rc));
        goto cleanup;
    }

    exec_ns = calloc(ITERS, sizeof(*exec_ns));
    total_ns = calloc(ITERS, sizeof(*total_ns));
    if (exec_ns == NULL || total_ns == NULL) {
        fprintf(stderr, "out of memory\n");
        goto cleanup;
    }

    memset(out_cpu, 0x00, FRAME_BYTES);
    flush_range(out_cpu, FRAME_BYTES);

    for (int i = 0; i < WARMUP + ITERS; i++) {
        int64_t t0 = now_ns();
        rc = xdna_exec(&dev, &ctx, &cmd, arg_handles, 3, &seq);
        if (rc < 0) {
            fprintf(stderr, "exec: %s\n", strerror(-rc));
            goto cleanup;
        }
        int64_t t1 = now_ns();
        rc = xdna_ctx_wait(&dev, &ctx, seq, WAIT_TIMEOUT_NS);
        if (rc < 0) {
            fprintf(stderr, "wait seq %" PRIu64 ": %s\n", seq, strerror(-rc));
            goto cleanup;
        }
        int64_t t2 = now_ns();
        if (i >= WARMUP) {
            exec_ns[i - WARMUP] = (uint64_t)(t1 - t0);
            total_ns[i - WARMUP] = (uint64_t)(t2 - t0);
        }
    }

    if (count_bad(&out) != 0) {
        fprintf(stderr, "verify failed after %d iterations\n", ITERS);
        goto cleanup;
    }

    printf("steady-state (%d warmup + %d iters):\n", WARMUP, ITERS);
    print_stats("total", total_ns, ITERS);
    print_stats("exec", exec_ns, ITERS);
    exit_code = 0;

cleanup:
    if (dev.fd >= 0) {
        xdna_ctx_destroy(&dev, &ctx);
        xdna_bo_close(&dev, &cmd2);
        xdna_bo_close(&dev, &cmd);
        xdna_bo_close(&dev, &insts_bo);
        xdna_bo_close(&dev, &out2);
        xdna_bo_close(&dev, &out);
        xdna_bo_close(&dev, &in);
        xdna_bo_close(&dev, &pdi_bo);
        xdna_bo_close(&dev, &heap);
        xdna_close(&dev);
    }
    free(total_ns);
    free(exec_ns);
    free(insts);
    free(pdi);
    return exit_code;
}
