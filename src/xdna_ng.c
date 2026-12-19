#include "xdna_ng.h"

#include <errno.h>
#include <stddef.h>
#include <fcntl.h>
#include <drm/drm.h>
#include <drm/amdxdna_accel.h>
#include <sys/ioctl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

static int query_param(int fd, uint32_t param, void *buf, uint32_t size);

int xdna_open(xdna_dev *dev, const char *path) {
    if (dev == NULL) return -EINVAL;

    // if path is provided use it
    if (path != NULL) {
        const int fd = open(path, O_RDWR | O_CLOEXEC);

        // if open can't open the provided path propagate its errno up
        if (fd < 0) {
            dev->fd = -1;
            return -errno;
        }

        // set fd with value returned by open()
        dev->fd = fd;
        return 0;
    }

    // if path is not provided iterate from 0 to 15 and keep the
    // first file descriptor that has the name "amdxdna"
    for (int i=0; i < 16; i++) {
        char dev_path[32];
        snprintf(dev_path, sizeof(dev_path), "/dev/accel/accel%d", i);
        const int fd = open(dev_path, O_RDWR | O_CLOEXEC);

        if (fd < 0) continue;

        char name[32] = {0};
        struct drm_version ver = {
            .name = name,
            .name_len = sizeof(name)-1,
        };
        if (ioctl(fd, DRM_IOCTL_VERSION, &ver) == 0) {
            const size_t n = ver.name_len < sizeof(name) ? ver.name_len : sizeof(name) - 1;
            name[n] = '\0';
            if (strcmp(name, "amdxdna_accel_driver") == 0) {
                dev->fd = fd;
                return 0;
            }
        }
        close(fd);
    }

    // if no npu is found
    return -ENODEV;
}

int xdna_close(const xdna_dev *dev) {
    if (dev == NULL || dev->fd < 0) return -EINVAL;
    if (close(dev->fd) == 0) return 0;
    return -errno;
}

int xdna_query_info(const xdna_dev *dev, xdna_info *out) {
    if (!dev || dev->fd < 0 || !out) {
        return -EINVAL;
    }

    struct amdxdna_drm_query_aie_metadata meta = {0};
    int rc = query_param(dev->fd, DRM_AMDXDNA_QUERY_AIE_METADATA, &meta, sizeof(meta));
    if (rc < 0) {
        return rc;
    }

    struct amdxdna_drm_query_clock_metadata clk = {0};
    rc = query_param(dev->fd, DRM_AMDXDNA_QUERY_CLOCK_METADATA, &clk, sizeof(clk));
    if (rc < 0) {
        return rc;
    }

    struct amdxdna_drm_query_firmware_version fw = {0};
    rc = query_param(dev->fd, DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, &fw, sizeof(fw));
    if (rc < 0) {
        return rc;
    }

    *out = (xdna_info){
        .cols = meta.cols,
        .rows = meta.rows,
        .core_rows = meta.core.row_count,
        .mem_rows = meta.mem.row_count,
        .npu_mhz = clk.mp_npu_clock.freq_mhz,
        .h_mhz = clk.h_clock.freq_mhz,
        .fw_major = fw.major,
        .fw_minor = fw.minor,
        .fw_patch = fw.patch,
        .fw_build = fw.build,
    };

    return 0;
}

static int query_param(int fd, uint32_t param, void *buf, uint32_t size) {
    struct amdxdna_drm_get_info req = {
        .param = param,
        .buffer_size = size,
        .buffer = (uintptr_t)buf,
    };
    return ioctl(fd, DRM_IOCTL_AMDXDNA_GET_INFO, &req) == 0 ? 0 : -errno;
}

int xdna_bo_import_dmabuf(const xdna_dev *dev, int dmabuf_fd, uint64_t size, xdna_bo *out) {
    if (dev == NULL || dev->fd < 0 || dmabuf_fd < 0 || size == 0 || out == NULL) {
        return -EINVAL;
    }

    // num_entries == 0 selects dmabuf_fd import instead of a user VA list
    struct amdxdna_drm_va_tbl vatbl = {
        .dmabuf_fd = dmabuf_fd,
        .num_entries = 0,
    };

    // For SHMEM import, amdxdna reads the va_tbl descriptor from cbo.vaddr
    struct amdxdna_drm_create_bo cbo = {
        .vaddr = (uintptr_t)&vatbl,
        .size = size,
        .type = AMDXDNA_BO_SHMEM,
    };

    if (ioctl(dev->fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &cbo) == -1) {
        return -errno;
    }

    out->handle = cbo.handle;
    out->size = size;

    return 0;
}

int xdna_bo_close(const xdna_dev *dev, xdna_bo *bo) {
    if (!dev || dev->fd < 0 || bo == NULL) return -EINVAL;
    if (bo->handle == AMDXDNA_INVALID_BO_HANDLE) return 0; // already closed buffer object

    struct drm_gem_close cl = {
        .handle = bo->handle,
    };

    if (ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &cl) == -1) {
        return -errno;
    }

    bo->handle = AMDXDNA_INVALID_BO_HANDLE;
    bo->size = 0;
    return 0;
}