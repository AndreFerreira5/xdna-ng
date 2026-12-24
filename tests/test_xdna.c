#include "xdna_ng.h"

#include <drm/amdxdna_accel.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(cond) do {                                                        \
    if (!(cond)) {                                                              \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);         \
        exit(1);                                                                \
    }                                                                           \
} while (0)

static void test_guards(void) {
    const xdna_dev bad = { .fd = -1 };
    const xdna_dev fake = { .fd = 0 };
    xdna_info info = {0};
    xdna_bo bo = {0};
    xdna_sync sync = {0};
    xdna_ctx ctx = {0};

    CHECK(xdna_open(NULL, NULL) == -EINVAL);
    CHECK(xdna_close(NULL) == -EINVAL);
    CHECK(xdna_close(&bad) == -EINVAL);
    CHECK(xdna_query_info(&bad, &info) == -EINVAL);
    CHECK(xdna_query_info(&fake, NULL) == -EINVAL);

    CHECK(xdna_bo_alloc(&bad, AMDXDNA_BO_CMD, 4096, &bo) == -EINVAL);
    CHECK(xdna_bo_alloc(&fake, AMDXDNA_BO_CMD, 0, &bo) == -EINVAL);
    CHECK(xdna_bo_alloc(&fake, AMDXDNA_BO_CMD, 4096, NULL) == -EINVAL);
    CHECK(xdna_bo_import_dmabuf(&bad, 0, 4096, &bo) == -EINVAL);
    CHECK(xdna_bo_import_dmabuf(&fake, -1, 4096, &bo) == -EINVAL);
    CHECK(xdna_bo_import_dmabuf(&fake, 0, 0, &bo) == -EINVAL);
    CHECK(xdna_bo_mmap(&bad, &bo) == -EINVAL);
    CHECK(xdna_bo_mmap(&fake, &bo) == -EINVAL);
    CHECK(xdna_bo_munmap(NULL) == -EINVAL);
    CHECK(xdna_bo_munmap(&bo) == 0);
    CHECK(xdna_bo_close(&bad, &bo) == -EINVAL);
    CHECK(xdna_bo_close(&fake, &bo) == 0);

    CHECK(xdna_sync_create(&bad, &sync) == -EINVAL);
    CHECK(xdna_sync_destroy(&bad, &sync) == -EINVAL);
    CHECK(xdna_sync_destroy(&fake, &sync) == 0);
    CHECK(xdna_sync_import_fd(&fake, &sync, 0) == -EINVAL);
    CHECK(xdna_sync_wait(&bad, &sync, 0) == -EINVAL);
    CHECK(xdna_sync_wait(&fake, &sync, 0) == -EINVAL);

    CHECK(xdna_ctx_wait(&bad, &ctx, 0, 0) == -EINVAL);
    CHECK(xdna_ctx_wait(&fake, &ctx, 0, 0) == -EINVAL);
    CHECK(xdna_ctx_wait(&fake, NULL, 0, 0) == -EINVAL);

    int sync_fd = -1;
    CHECK(xdna_ctx_export_fd(&bad, &ctx, 0, &sync_fd) == -EINVAL);
    CHECK(xdna_ctx_export_fd(&fake, &ctx, 0, &sync_fd) == -EINVAL);
    CHECK(xdna_ctx_export_fd(&fake, NULL, 0, &sync_fd) == -EINVAL);
    CHECK(xdna_ctx_export_fd(&fake, &ctx, 0, NULL) == -EINVAL);
}

static void test_bo_roundtrip(const xdna_dev *dev, const char *label, uint32_t type, uint64_t size) {
    xdna_bo bo = {0};
    int rc = xdna_bo_alloc(dev, type, size, &bo);
    if (rc < 0) {
        fprintf(stderr, "FAIL %s alloc: %s\n", label, strerror(-rc));
        exit(1);
    }
    CHECK(bo.handle != AMDXDNA_INVALID_BO_HANDLE);
    CHECK(bo.size == size);
    CHECK(bo.mapped == NULL);

    rc = xdna_bo_mmap(dev, &bo);
    if (rc < 0) {
        fprintf(stderr, "FAIL %s mmap: %s\n", label, strerror(-rc));
        xdna_bo_close(dev, &bo);
        exit(1);
    }
    CHECK(bo.mapped != NULL);
    CHECK(xdna_bo_mmap(dev, &bo) == 0); // idempotent

    printf("  BO %-5s handle=%u size=%" PRIu64 " xdna_addr=0x%" PRIx64 " map_offset=0x%" PRIx64 " mapped=%p\n",
           label, bo.handle, bo.size, bo.xdna_addr, bo.map_offset, bo.mapped);

    volatile uint32_t *words = (volatile uint32_t *)bo.mapped;
    words[0] = 0xDEADBEEFu;
    words[1] = 0x12345678u;
    CHECK(words[0] == 0xDEADBEEFu);
    CHECK(words[1] == 0x12345678u);

    CHECK(xdna_bo_munmap(&bo) == 0);
    CHECK(bo.mapped == NULL);
    CHECK(xdna_bo_munmap(&bo) == 0); // idempotent

    CHECK(xdna_bo_close(dev, &bo) == 0);
    CHECK(bo.handle == AMDXDNA_INVALID_BO_HANDLE);
    CHECK(bo.size == 0);
    CHECK(xdna_bo_close(dev, &bo) == 0); // idempotent
}

static void test_hw(void) {
    xdna_dev dev = { .fd = -1 };
    int rc = xdna_open(&dev, NULL);
    if (rc == -ENODEV) {
        printf("test_hw: skipped (no XDNA NPU)\n");
        return;
    }
    if (rc < 0) {
        fprintf(stderr, "FAIL xdna_open: %s\n", strerror(-rc));
        exit(1);
    }

    xdna_info info = {0};
    CHECK(xdna_query_info(&dev, &info) == 0);
    CHECK(info.cols > 0 && info.rows > 0 && info.npu_mhz > 0);

    test_bo_roundtrip(&dev, "CMD", AMDXDNA_BO_CMD, 4096);
    test_bo_roundtrip(&dev, "SHMEM", AMDXDNA_BO_SHMEM, 4096);

    xdna_sync sync = {0};
    CHECK(xdna_sync_create(&dev, &sync) == 0);
    CHECK(sync.handle != 0);
    CHECK(xdna_sync_destroy(&dev, &sync) == 0);
    CHECK(sync.handle == 0);
    CHECK(xdna_sync_destroy(&dev, &sync) == 0);

    CHECK(xdna_close(&dev) == 0);
    printf("test_hw: OK\n");
}

int main(void) {
    test_guards();
    printf("test_guards: OK\n");
    test_hw();
    return 0;
}
