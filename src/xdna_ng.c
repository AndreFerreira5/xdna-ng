#include "xdna_ng.h"

#include <errno.h>
#include <stddef.h>
#include <fcntl.h>
#include <drm/drm.h>
#include <sys/ioctl.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>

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
    if (close(dev->fd) == 0) return 0;
    return -errno;
}