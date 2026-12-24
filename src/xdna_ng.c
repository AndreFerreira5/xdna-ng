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
#include <time.h>
#include <sys/mman.h>

static int query_param(int fd, uint32_t param, void *buf, uint32_t size);
static int query_bo_info(const xdna_dev *dev, xdna_bo *bo);

int xdna_open(xdna_dev *dev, const char *path) {
    if (dev == NULL) return -EINVAL;
    dev->fd = -1;

    // if path is provided use it
    if (path != NULL) {
        const int fd = open(path, O_RDWR | O_CLOEXEC);

        // if open() can't open the provided path propagate its errno up
        if (fd < 0) {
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

int xdna_bo_alloc(const xdna_dev *dev, const uint32_t type, const uint64_t size, xdna_bo *out) {
    if (dev == NULL || dev->fd < 0 || size == 0 || out == NULL) {
        return -EINVAL;
    }

    struct amdxdna_drm_create_bo cbo = {
        .size = size,
        .type = type,
        .vaddr = 0,
        .flags = 0,
    };

    if (ioctl(dev->fd, DRM_IOCTL_AMDXDNA_CREATE_BO, &cbo) == -1) {
        return -errno;
    }

    *out = (xdna_bo){ .size = size, .handle = cbo.handle, .type = type };

    const int rc = query_bo_info(dev, out);
    if (rc != 0) {
        xdna_bo_close(dev, out);
        return rc;
    }

    return 0;
}

int xdna_bo_mmap(const xdna_dev *dev, xdna_bo *bo) {
    if (dev == NULL || dev->fd < 0 || bo == NULL || bo->handle == AMDXDNA_INVALID_BO_HANDLE || bo->size == 0) {
        return -EINVAL;
    }
    if (bo->mapped) {
        return 0;
    }

    void *p;
    if (bo->type == AMDXDNA_BO_DEV_HEAP) {
        // CREATE_HWCTX rejects the dev heap unless it is mapped at a 64 MiB aligned address, so reserve a range and overmap the slice
        const uint64_t align = 64ull * 1024ull * 1024ull;
        const size_t span = bo->size + align;
        uint8_t *res = mmap(NULL, span, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (res == MAP_FAILED) {
            return -errno;
        }
        const uintptr_t base = ((uintptr_t)res + align - 1) & ~(uintptr_t)(align - 1);
        const size_t head = base - (uintptr_t)res;
        const size_t tail = (uintptr_t)res + span - (base + bo->size);
        if (head > 0) {
            munmap(res, head);
        }
        if (tail > 0) {
            munmap((void *)(base + bo->size), tail);
        }
        p = mmap((void *)base, bo->size, PROT_READ | PROT_WRITE,
                 MAP_SHARED | MAP_FIXED, dev->fd, (off_t)bo->map_offset);
        if (p == MAP_FAILED) {
            munmap((void *)base, bo->size);
            return -errno;
        }
    } else {
        p = mmap(NULL, bo->size, PROT_READ | PROT_WRITE, MAP_SHARED, dev->fd, (off_t)bo->map_offset);
        if (p == MAP_FAILED) {
            return -errno;
        }
    }

    bo->mapped = p;

    // after mmap, GET_BO_INFO reports the host VA as xdna_addr for SHMEM BOs (the address the NPU uses through SVA)
    // DEV BOs keep their heap address
    const int rc = query_bo_info(dev, bo);
    if (rc != 0) {
        munmap(bo->mapped, bo->size);
        bo->mapped = NULL;
        return rc;
    }

    return 0;
}

int xdna_bo_munmap(xdna_bo *bo) {
    if (bo == NULL) {
        return -EINVAL;
    }
    if (bo->mapped == NULL) {
        return 0;
    }
    if (bo->size == 0) {
        return -EINVAL;
    }

    if (munmap(bo->mapped, bo->size) == -1) {
        return -errno;
    }

    bo->mapped = NULL;
    return 0;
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

    *out = (xdna_bo){ .size = size, .handle = cbo.handle, .type = AMDXDNA_BO_SHMEM };

    const int rc = query_bo_info(dev, out);
    if (rc != 0) {
        xdna_bo_close(dev, out);
        return rc;
    }

    return 0;
}

int xdna_bo_close(const xdna_dev *dev, xdna_bo *bo) {
    if (!dev || dev->fd < 0 || bo == NULL) return -EINVAL;
    if (bo->handle == AMDXDNA_INVALID_BO_HANDLE) return 0; // already closed buffer object

    struct drm_gem_close cl = {
        .handle = bo->handle,
    };

    const int rc = xdna_bo_munmap(bo);
    if (rc != 0) {
        return rc;
    }

    if (ioctl(dev->fd, DRM_IOCTL_GEM_CLOSE, &cl) == -1) {
        return -errno;
    }

    *bo = (xdna_bo){ .handle = AMDXDNA_INVALID_BO_HANDLE};
    return 0;
}

int xdna_sync_create(const xdna_dev *dev, xdna_sync *out) {
    if (!dev || dev->fd < 0 || out == NULL) return -EINVAL;

    struct drm_syncobj_create sc = {0};

    if (ioctl(dev->fd, DRM_IOCTL_SYNCOBJ_CREATE, &sc) == -1) {
        return -errno;
    }

    out->handle = sc.handle;
    return 0;
}

int xdna_sync_destroy(const xdna_dev *dev, xdna_sync *sync) {
    if (!dev || dev->fd < 0 || sync == NULL) return -EINVAL;
    if (sync->handle == 0) return 0; // sync already destroyed

    struct drm_syncobj_destroy sd = {
        .handle = sync->handle,
    };

    if (ioctl(dev->fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == -1) {
        return -errno;
    }

    sync->handle = 0;
    return 0;
}

int xdna_sync_import_fd(const xdna_dev *dev, xdna_sync *sync, const int sync_fd) {
    if (!dev || dev->fd < 0 || sync == NULL || sync->handle == 0 || sync_fd < 0) return -EINVAL;

    struct drm_syncobj_handle sh = {
        .handle = sync->handle,
        .fd = sync_fd,
        .flags = DRM_SYNCOBJ_FD_TO_HANDLE_FLAGS_IMPORT_SYNC_FILE
    };

    if (ioctl(dev->fd, DRM_IOCTL_SYNCOBJ_FD_TO_HANDLE, &sh) == -1) {
        return -errno;
    }

    return 0;
}

static int64_t abs_timeout_ns(int64_t timeout_ns) {
    if (timeout_ns < 0) {
        return INT64_MAX;
    }
    if (timeout_ns == 0) {
        return 0;
    }
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    const int64_t now_ns = (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
    return (timeout_ns > INT64_MAX - now_ns) ? INT64_MAX : now_ns + timeout_ns;
}

int xdna_sync_wait(const xdna_dev *dev, const xdna_sync *sync, int64_t timeout_ns) {
    if (!dev || dev->fd < 0 || sync == NULL || sync->handle == 0) return -EINVAL;

    struct drm_syncobj_wait sw = {
        .handles = (uintptr_t)&sync->handle,
        .timeout_nsec = abs_timeout_ns(timeout_ns),
        .count_handles = 1,
        .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_ALL,
    };

    if (ioctl(dev->fd, DRM_IOCTL_SYNCOBJ_WAIT, &sw) == -1) {
        return -errno;
    }

    return 0;
}

static int query_bo_info(const xdna_dev *dev, xdna_bo *bo) {
    if (dev == NULL || dev->fd < 0 || bo == NULL) {
        return -EINVAL;
    }

    struct amdxdna_drm_get_bo_info info = {
        .handle = bo->handle,
    };

    if (ioctl(dev->fd, DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info) == -1) {
        return -errno;
    }

    bo->xdna_addr = info.xdna_addr;
    bo->map_offset = info.map_offset;
    return 0;
}

int xdna_ctx_create(const xdna_dev *dev, uint32_t num_tiles, xdna_ctx *out) {
    if (dev == NULL || dev->fd < 0 || num_tiles <= 0 || out == NULL) {
        return -EINVAL;
    }

    struct amdxdna_qos_info qos = {0};

    struct amdxdna_drm_create_hwctx hwctx= {
        .qos_p = (uintptr_t)&qos,
        .num_tiles = num_tiles,
    };

    if (ioctl(dev->fd, DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &hwctx) == -1) {
        return -errno;
    }

    out->handle = hwctx.handle;
    out->syncobj = hwctx.syncobj_handle;
    return 0;
}

int xdna_ctx_config_pdi(const xdna_dev *dev, const xdna_ctx *ctx, const xdna_bo *pdi_bo) {
    if (dev == NULL || dev->fd < 0 || ctx == NULL || ctx->handle == AMDXDNA_INVALID_CTX_HANDLE || pdi_bo == NULL || pdi_bo->handle == AMDXDNA_INVALID_BO_HANDLE) {
        return -EINVAL;
    }

    struct {
        struct amdxdna_hwctx_param_config_cu hdr;
        struct amdxdna_cu_config cu;
    } cfg = {
        .hdr = { .num_cus = 1 },
        .cu  = { .cu_bo = pdi_bo->handle, .cu_func = 0 },
    };

    struct amdxdna_drm_config_hwctx ch = {
        .handle = ctx->handle,
        .param_type = DRM_AMDXDNA_HWCTX_CONFIG_CU,
        .param_val = (uintptr_t)&cfg,
        .param_val_size = sizeof(cfg),
    };

    if (ioctl(dev->fd, DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &ch) == -1) {
        return -errno;
    }

    return 0;
}

int xdna_ctx_destroy(const xdna_dev *dev, xdna_ctx *ctx) {
    if (ctx == NULL) {
        return -EINVAL;
    }
    if (ctx->handle == AMDXDNA_INVALID_CTX_HANDLE) {
        return 0;
    }
    if (dev == NULL || dev->fd < 0) {
        return -EINVAL;
    }

    struct amdxdna_drm_destroy_hwctx dh = {
        .handle = ctx->handle
    };

    if (ioctl(dev->fd, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &dh) == -1) {
        return -errno;
    }

    // the hwctx handed us a syncobj handle in our drm file
    // DESTROY_HWCTX only drops the driver's reference, so release our handle too
    if (ctx->syncobj != 0) {
        struct drm_syncobj_destroy sd = {
            .handle = ctx->syncobj,
        };
        if (ioctl(dev->fd, DRM_IOCTL_SYNCOBJ_DESTROY, &sd) == -1) {
            return -errno;
        }
    }

    *ctx = (xdna_ctx){0};
    return 0;
}

int xdna_ctx_export_fd(const xdna_dev *dev, const xdna_ctx *ctx, uint64_t seq, int *sync_fd) {
    if (dev == NULL || dev->fd < 0 || ctx == NULL || ctx->handle == AMDXDNA_INVALID_CTX_HANDLE || ctx->syncobj == 0 || sync_fd == NULL) {
        return -EINVAL;
    }
    *sync_fd = -1;

    struct drm_syncobj_handle h = {
        .handle = ctx->syncobj,
        .flags = DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_EXPORT_SYNC_FILE |
                 DRM_SYNCOBJ_HANDLE_TO_FD_FLAGS_TIMELINE,
        .fd = -1,
        .point = seq,
    };

    if (ioctl(dev->fd, DRM_IOCTL_SYNCOBJ_HANDLE_TO_FD, &h) == -1) {
        return -errno;
    }

    *sync_fd = h.fd;
    return 0;
}

int xdna_exec(const xdna_dev *dev, const xdna_ctx *ctx, const xdna_bo *cmd_bo,
              const uint32_t *arg_bo_handles, uint32_t arg_count, uint64_t *seq
) {
    if (dev == NULL || dev->fd < 0 || ctx == NULL ||
        ctx->handle == AMDXDNA_INVALID_CTX_HANDLE ||
        cmd_bo == NULL || cmd_bo->handle == AMDXDNA_INVALID_BO_HANDLE ||
        (arg_count > 0 && arg_bo_handles == NULL)) {
        return -EINVAL;
    }

    struct amdxdna_drm_exec_cmd ec = {
        .hwctx = ctx->handle,
        .type = AMDXDNA_CMD_SUBMIT_EXEC_BUF,
        .cmd_handles = cmd_bo->handle,
        .cmd_count = 1,
        .args = (uintptr_t)arg_bo_handles,
        .arg_count = arg_count,
    };

    if (ioctl(dev->fd, DRM_IOCTL_AMDXDNA_EXEC_CMD, &ec) == -1) {
        return -errno;
    }

    if (seq != NULL) {
        *seq = ec.seq;
    }
    return 0;
}

int xdna_ctx_wait(const xdna_dev *dev, const xdna_ctx *ctx, uint64_t seq, int64_t timeout_ns) {
    if (dev == NULL || dev->fd < 0 || ctx == NULL ||
        ctx->handle == AMDXDNA_INVALID_CTX_HANDLE || ctx->syncobj == 0) {
        return -EINVAL;
    }

    struct drm_syncobj_timeline_wait tw = {
        .handles = (uintptr_t)&ctx->syncobj,
        .points = (uintptr_t)&seq,
        .timeout_nsec = abs_timeout_ns(timeout_ns),
        .count_handles = 1,
        .flags = DRM_SYNCOBJ_WAIT_FLAGS_WAIT_FOR_SUBMIT,
    };

    if (ioctl(dev->fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &tw) == -1) {
        return -errno;
    }

    return 0;
}
