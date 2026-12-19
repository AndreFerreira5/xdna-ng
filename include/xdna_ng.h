#ifndef XDNA_NG_H
#define XDNA_NG_H

#include <stdint.h>

typedef struct {
    int fd;
} xdna_dev;

typedef struct {
    uint16_t cols;
    uint16_t rows;
    uint16_t core_rows;
    uint16_t mem_rows;
    uint32_t npu_mhz;
    uint32_t h_mhz;
    uint32_t fw_major;
    uint32_t fw_minor;
    uint32_t fw_patch;
    uint32_t fw_build;
} xdna_info;

/* Return 0 on success, negative -errno on failure. */
int xdna_open(xdna_dev *dev, const char *path);
int xdna_close(const xdna_dev *dev);
int xdna_query_info(const xdna_dev *dev, xdna_info *out);

typedef struct {
    uint32_t handle;
    uint64_t size;
} xdna_bo;

typedef struct {
    uint32_t handle;
} xdna_sync;

int xdna_bo_import_dmabuf(const xdna_dev *dev, int dmabuf_fd, uint64_t size, xdna_bo *out);
int xdna_bo_close(const xdna_dev *dev, xdna_bo *bo);

#endif