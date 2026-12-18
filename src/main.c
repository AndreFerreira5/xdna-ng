#include "xdna_ng.h"

#include <stdio.h>
#include <string.h>

int main(void) {
    xdna_dev dev;
    int rc = xdna_open(&dev, NULL);
    if (rc < 0) {
        fprintf(stderr, "xdna_open failed: %s\n", strerror(-rc));
        return 1;
    }

    xdna_info info;
    rc = xdna_query_info(&dev, &info);
    if (rc < 0) {
        fprintf(stderr, "xdna_query_info failed: %s\n", strerror(-rc));
        xdna_close(&dev);
        return 1;
    }

    printf("XDNA NPU: %u cols x %u rows (%u core rows, %u mem rows)\n",
             info.cols, info.rows, info.core_rows, info.mem_rows);
    printf("Clocks:   MP-NPU %u MHz, H-Clock %u MHz\n",
             info.npu_mhz, info.h_mhz);
    printf("Firmware: %u.%u.%u (build %u)\n",
           info.fw_major, info.fw_minor, info.fw_patch, info.fw_build);

    xdna_close(&dev);
    return 0;
}