// Executes the compiled add_one transaction on the NPU via xdna_ng and checks
// out[i] == in[i] + 1. Run with `make test-kernel`.
//
// Things that are easy to get wrong:
// - PDI and instructions are DEV BOs inside the 64 MiB dev heap; they have no
//   mapping of their own (see dev_bo_cpu).
// - Kernel args in/out are SHMEM BOs addressed by their mapped host VA (SVA).
//   That VA shows up as xdna_addr after xdna_bo_mmap().
// - The command is ERT_START_CU with the xclbin DPU arg blob, not ERT_START_NPU.
//   The firmware patches DDR_PATCH ops in the TXN from those arg values, so
//   userspace leaves insts.bin untouched.
// - NPU DMA does not snoop CPU caches; flush inputs before submit, invalidate
//   the output after completion.
// - The hwctx syncobj is a fence chain; wait on the seq returned by xdna_exec.

#include "xdna_ng.h"

#include <drm/amdxdna_accel.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DEV_HEAP_SIZE (64u * 1024u * 1024u)
#define FRAME_BYTES 4096u
#define CMD_BO_SIZE 4096u

static void flush_range(const void *p, size_t len) {
    if (len == 0) {
        return;
    }
    // align down: p may be a sub-buffer pointer, and the last line needs flushing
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

// DEV BOs cannot be mmap'ed on their own; they live inside the mapped dev heap.
static uint8_t *dev_bo_cpu(const xdna_bo *heap, const xdna_bo *bo) {
    if (bo->xdna_addr < heap->xdna_addr ||
        bo->xdna_addr - heap->xdna_addr + bo->size > heap->size) {
        return NULL;
    }
    return (uint8_t *)heap->mapped + (bo->xdna_addr - heap->xdna_addr);
}

int main(int argc, char **argv) {
    const char *pdi_path = argc > 1 ? argv[1] : "build/kernels/add_one.pdi";
    const char *insts_path = argc > 2 ? argv[2] : "build/kernels/add_one_insts.bin";

    uint8_t *pdi = NULL;
    uint8_t *insts = NULL;
    size_t pdi_size = 0;
    size_t insts_size = 0;
    xdna_dev dev = { .fd = -1 };
    xdna_bo heap = {0};
    xdna_bo pdi_bo = {0};
    xdna_bo in = {0};
    xdna_bo out = {0};
    xdna_bo insts_bo = {0};
    xdna_bo cmd = {0};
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
    printf("opened NPU\n");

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
    printf("dev heap handle=%u xdna_addr=0x%" PRIx64 " mapped=%p\n",
           heap.handle, heap.xdna_addr, heap.mapped);

    rc = xdna_ctx_create(&dev, 4, &ctx);
    if (rc < 0) {
        fprintf(stderr, "ctx create: %s\n", strerror(-rc));
        goto cleanup;
    }
    printf("ctx handle=%u syncobj=%u\n", ctx.handle, ctx.syncobj);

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
    printf("pdi loaded: %zu bytes, xdna_addr=0x%" PRIx64 "\n", pdi_size, pdi_bo.xdna_addr);

    rc = xdna_ctx_config_pdi(&dev, &ctx, &pdi_bo);
    if (rc < 0) {
        fprintf(stderr, "ctx config pdi: %s\n", strerror(-rc));
        goto cleanup;
    }
    printf("ctx configured with pdi\n");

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
    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_CMD, CMD_BO_SIZE, &cmd);
    if (rc < 0) {
        fprintf(stderr, "cmd bo alloc: %s\n", strerror(-rc));
        goto cleanup;
    }

    rc = xdna_bo_mmap(&dev, &in);
    if (rc < 0) {
        fprintf(stderr, "in bo mmap: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_bo_mmap(&dev, &out);
    if (rc < 0) {
        fprintf(stderr, "out bo mmap: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_bo_mmap(&dev, &cmd);
    if (rc < 0) {
        fprintf(stderr, "cmd bo mmap: %s\n", strerror(-rc));
        goto cleanup;
    }

    uint8_t *insts_cpu = dev_bo_cpu(&heap, &insts_bo);
    uint8_t *in_cpu = in.mapped;
    uint8_t *out_cpu = out.mapped;
    if (insts_cpu == NULL) {
        fprintf(stderr, "insts bo outside heap\n");
        goto cleanup;
    }
    memset(in_cpu, 0x41, FRAME_BYTES);
    memset(out_cpu, 0x00, FRAME_BYTES); // keeps repeated runs honest
    flush_range(in_cpu, FRAME_BYTES);
    flush_range(out_cpu, FRAME_BYTES);

    memcpy(insts_cpu, insts, insts_size);
    flush_range(insts_cpu, insts_size);
    printf("insts loaded: %zu bytes %u words\n",
           insts_size, (unsigned)(insts_size / 4));

    // ERT_START_CU for CU 0, then the xclbin DPU arg blob laid out as
    // opcode / instr / word count / bo0..bo4. Do not pre-add the 0x80000000
    // DDR aperture: the firmware adds it to the first 5 args itself.
    uint32_t *pkt = cmd.mapped;
    memset(pkt, 0, cmd.size);
    pkt[0] = (3u << 28) | (0u << 23) | (16u << 12) | 1u; // ERT_CU, START_CU, 16 words, NEW
    pkt[1] = 1u;                                        // CU mask: CU 0
    uint8_t *args_blob = (uint8_t *)&pkt[2];
    uint64_t arg0 = 3;
    uint64_t arg1 = insts_bo.xdna_addr;
    uint32_t arg2 = (uint32_t)(insts_size / 4);
    uint64_t arg3 = in.xdna_addr;
    uint64_t arg4 = out.xdna_addr;
    memcpy(args_blob + 0x00, &arg0, 8); // opcode
    memcpy(args_blob + 0x08, &arg1, 8); // instr
    memcpy(args_blob + 0x10, &arg2, 4); // ninstr (words)
    memcpy(args_blob + 0x14, &arg3, 8); // bo0
    memcpy(args_blob + 0x1c, &arg4, 8); // bo1

    flush_range(pkt, 17 * 4);
    uint32_t arg_handles[3] = { insts_bo.handle, in.handle, out.handle };
    rc = xdna_exec(&dev, &ctx, &cmd, arg_handles, 3, &seq);
    if (rc < 0) {
        fprintf(stderr, "xdna_exec: %s\n", strerror(-rc));
        goto cleanup;
    }
    printf("submitted seq=%" PRIu64 "\n", seq);

    rc = xdna_ctx_wait(&dev, &ctx, seq, 2000000000LL);
    if (rc < 0) {
        fprintf(stderr, "ctx wait: %s\n", strerror(-rc));
        goto cleanup;
    }
    flush_range(out_cpu, FRAME_BYTES);

    unsigned state = pkt[0] & 0xFu;
    if (state != 4) { // ERT_CMD_STATE_COMPLETED
        fprintf(stderr, "command did not complete: state=%u\n", state);
        goto cleanup;
    }

    const volatile uint8_t *out_map = out_cpu;
    size_t bad = 0;
    size_t first_bad = 0;
    for (size_t i = 0; i < FRAME_BYTES; i++) {
        if (out_map[i] != 0x42) {
            if (bad == 0) {
                first_bad = i;
            }
            bad++;
        }
    }
    if (bad != 0) {
        fprintf(stderr, "verify failed: %zu/%u wrong, first at %zu = 0x%02x\n",
                bad, FRAME_BYTES, first_bad, out_map[first_bad]);
        goto cleanup;
    }
    printf("verify ok: %u bytes 0x41 -> 0x42\n", FRAME_BYTES);
    exit_code = 0;

cleanup:
    if (dev.fd >= 0) {
        xdna_ctx_destroy(&dev, &ctx);
        xdna_bo_close(&dev, &cmd);
        xdna_bo_close(&dev, &insts_bo);
        xdna_bo_close(&dev, &out);
        xdna_bo_close(&dev, &in);
        xdna_bo_close(&dev, &pdi_bo);
        xdna_bo_close(&dev, &heap);
        xdna_close(&dev);
    }
    free(insts);
    free(pdi);
    return exit_code;
}
