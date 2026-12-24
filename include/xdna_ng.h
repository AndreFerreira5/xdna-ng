#ifndef XDNA_NG_H
#define XDNA_NG_H

#include <stdint.h>

typedef struct {
    int fd;
} xdna_dev;

/* Return 0 on success, negative -errno on failure. */
int xdna_open(xdna_dev *dev, const char *path);
int xdna_close(const xdna_dev *dev);

typedef struct {
    uint32_t npu_mhz;
    uint32_t h_mhz;
    uint32_t fw_major;
    uint32_t fw_minor;
    uint32_t fw_patch;
    uint32_t fw_build;
    uint16_t cols;
    uint16_t rows;
    uint16_t core_rows;
    uint16_t mem_rows;
} xdna_info;

int xdna_query_info(const xdna_dev *dev, xdna_info *out);

typedef struct {
    void *mapped;
    uint64_t map_offset; // offset for mmap() when the cpu needs to touch the BO
    uint64_t xdna_addr;
    uint64_t size;
    uint32_t handle;
    uint32_t type; // AMDXDNA_BO_* as passed to xdna_bo_alloc
} xdna_bo;

/* type: AMDXDNA_BO_SHMEM, AMDXDNA_BO_DEV_HEAP, AMDXDNA_BO_DEV, or AMDXDNA_BO_CMD */
int xdna_bo_alloc(const xdna_dev *dev, const uint32_t type, const uint64_t size, xdna_bo *out);
int xdna_bo_mmap(const xdna_dev *dev, xdna_bo *bo);
int xdna_bo_munmap(xdna_bo *bo);
int xdna_bo_import_dmabuf(const xdna_dev *dev, int dmabuf_fd, uint64_t size, xdna_bo *out);
int xdna_bo_close(const xdna_dev *dev, xdna_bo *bo);

typedef struct {
    uint32_t handle;
} xdna_sync;

int xdna_sync_create(const xdna_dev *dev, xdna_sync *out);
int xdna_sync_destroy(const xdna_dev *dev, xdna_sync *sync);
int xdna_sync_import_fd(const xdna_dev *dev, xdna_sync *sync, int sync_fd);
/* timeout_ns < 0 waits forever, >= 0 is a relative timeout in nanoseconds. */
int xdna_sync_wait(const xdna_dev *dev, const xdna_sync *sync, int64_t timeout_ns);

typedef struct {
    uint32_t handle;
    uint32_t syncobj;
} xdna_ctx;

int xdna_ctx_create(const xdna_dev *dev, uint32_t num_tiles, xdna_ctx *out);
int xdna_ctx_config_pdi(const xdna_dev *dev, const xdna_ctx *ctx, const xdna_bo *pdi_bo);
int xdna_ctx_destroy(const xdna_dev *dev, xdna_ctx *ctx);

/* Wait for the job that returned seq from xdna_exec. timeout_ns < 0 waits
 * forever, >= 0 is a relative timeout in nanoseconds. Point 0 waits for the
 * syncobj's chain head, so it also waits for jobs queued after it. */
int xdna_ctx_wait(const xdna_dev *dev, const xdna_ctx *ctx, uint64_t seq, int64_t timeout_ns);
/* Export the completion fence for job seq as a sync_file fd. Caller owns the fd.
 * Point 0 exports the syncobj's current chain head. */
int xdna_ctx_export_fd(const xdna_dev *dev, const xdna_ctx *ctx, uint64_t seq, int *sync_fd);

int xdna_exec(const xdna_dev *dev, const xdna_ctx *ctx, const xdna_bo *cmd_bo, const uint32_t *arg_bo_handles,
              uint32_t arg_count, uint64_t *seq);

#endif