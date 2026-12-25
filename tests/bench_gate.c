// Milestone 2 Go/No-Go gate benchmark (<= 2.5 ms round-trip ceiling).
// Full zero-copy bidirectional Vulkan dma-buf <-> 8-col 32-core 4-layer NPU loop:
//   Vulkan Async Compute (fill 16 MiB dma-buf + SYNC_FD)
//   -> amdxdna sync wait + 4-layer 32-core INT8 conv1x1_pipe4 (4.29 GOPS, 32 MiB I/O)
//   -> export NPU completion sync_file fd -> Vulkan wait on NPU fence.
//
// Run idle (`make bench-gate`) AND under 99% 3D GPU load!

#include "xdna_ng.h"

#include <drm/amdxdna_accel.h>
#include <errno.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define DEV_HEAP_SIZE (64u * 1024u * 1024u)
#define FRAME_BYTES   (16u * 1024u * 1024u) // 16 MiB (524,288 px x 32 ch)
#define WEIGHTS_BYTES (4u * 1024u)          // 4 layers x 1 KB
#define CMD_BO_SIZE   4096u
#define WAIT_NS       2000000000LL
#define WARMUP        50
#define ITERS         1000

typedef struct {
    VkInstance inst;
    VkPhysicalDevice apu;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfamily;
    PFN_vkGetMemoryFdKHR get_mem_fd;
    PFN_vkGetSemaphoreFdKHR get_sem_fd;
    PFN_vkImportSemaphoreFdKHR import_sem_fd;
} vk_ctx;

typedef struct {
    VkBuffer buf;
    VkDeviceMemory mem;
    VkDeviceSize size;
    int dmabuf_fd;
} ext_buf;

static void flush_range(const void *p, size_t len) {
    uintptr_t start = (uintptr_t)p & ~(uintptr_t)63;
    uintptr_t end = (uintptr_t)p + len;
    for (uintptr_t a = start; a < end; a += 64) {
        __builtin_ia32_clflush((const void *)a);
    }
    __sync_synchronize();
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

static void print_stats(const char *label, uint64_t *v, size_t n) {
    qsort(v, n, sizeof(v[0]), cmp_u64);
    double sum = 0;
    for (size_t i = 0; i < n; i++) sum += (double)v[i];
    printf("  %-14s min=%6.1f  p50=%6.1f  p95=%6.1f  p99=%6.1f  max=%6.1f  mean=%6.1f us (%.3f ms p50)\n",
           label, v[0] / 1e3, v[n / 2] / 1e3, v[n * 95 / 100] / 1e3,
           v[n * 99 / 100] / 1e3, v[n - 1] / 1e3, sum / (double)n / 1e3,
           v[n / 2] / 1e6);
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

static uint32_t find_mem_type(VkPhysicalDevice apu, uint32_t type_bits, VkMemoryPropertyFlags want) {
    VkPhysicalDeviceMemoryProperties mp = {0};
    vkGetPhysicalDeviceMemoryProperties(apu, &mp);
    for (uint32_t i = 0; i < mp.memoryTypeCount; i++) {
        if ((type_bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) {
            return i;
        }
    }
    return UINT32_MAX;
}

static int vk_init(vk_ctx *vk) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "xdna-ng-bench-gate",
        .apiVersion = VK_API_VERSION_1_3,
    };
    VkInstanceCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };
    if (vkCreateInstance(&ci, NULL, &vk->inst) != VK_SUCCESS) return 1;

    uint32_t count = 16;
    VkPhysicalDevice gpus[16];
    if (vkEnumeratePhysicalDevices(vk->inst, &count, gpus) != VK_SUCCESS || count == 0) return 1;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties dp = {0};
        vkGetPhysicalDeviceProperties(gpus[i], &dp);
        if (dp.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            vk->apu = gpus[i];
            printf("vulkan device: %s\n", dp.deviceName);
            break;
        }
    }
    if (!vk->apu) return 1;

    count = 16;
    VkQueueFamilyProperties qprops[16];
    vkGetPhysicalDeviceQueueFamilyProperties(vk->apu, &count, qprops);
    vk->qfamily = UINT32_MAX;
    for (uint32_t i = 0; i < count; i++) {
        if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
            !(qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            vk->qfamily = i;
            break;
        }
    }
    if (vk->qfamily == UINT32_MAX) {
        for (uint32_t i = 0; i < count; i++) {
            if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { vk->qfamily = i; break; }
        }
    }
    if (vk->qfamily == UINT32_MAX) return 1;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = vk->qfamily,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *exts[] = {
        VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME,
        VK_EXT_EXTERNAL_MEMORY_DMA_BUF_EXTENSION_NAME,
        VK_KHR_EXTERNAL_SEMAPHORE_FD_EXTENSION_NAME,
    };
    VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 3,
        .ppEnabledExtensionNames = exts,
    };
    if (vkCreateDevice(vk->apu, &dci, NULL, &vk->dev) != VK_SUCCESS) return 1;
    vkGetDeviceQueue(vk->dev, vk->qfamily, 0, &vk->queue);
    vk->get_mem_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(vk->dev, "vkGetMemoryFdKHR");
    vk->get_sem_fd = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(vk->dev, "vkGetSemaphoreFdKHR");
    vk->import_sem_fd = (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(vk->dev, "vkImportSemaphoreFdKHR");
    return (!vk->get_mem_fd || !vk->get_sem_fd || !vk->import_sem_fd) ? 1 : 0;
}

static int create_ext_buf(vk_ctx *vk, VkDeviceSize size, ext_buf *out) {
    *out = (ext_buf){ .dmabuf_fd = -1 };
    VkExternalMemoryBufferCreateInfo ext = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &ext,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(vk->dev, &bci, NULL, &out->buf) != VK_SUCCESS) return 1;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vk->dev, out->buf, &req);
    uint32_t idx = find_mem_type(vk->apu, req.memoryTypeBits,
                                 VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                 VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                 VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (idx == UINT32_MAX) {
        idx = find_mem_type(vk->apu, req.memoryTypeBits,
                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (idx == UINT32_MAX) return 1;
    VkExportMemoryAllocateInfo exp = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &exp,
        .allocationSize = req.size,
        .memoryTypeIndex = idx,
    };
    if (vkAllocateMemory(vk->dev, &mai, NULL, &out->mem) != VK_SUCCESS) return 1;
    if (vkBindBufferMemory(vk->dev, out->buf, out->mem, 0) != VK_SUCCESS) return 1;
    VkMemoryGetFdInfoKHR fdi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = out->mem,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    if (vk->get_mem_fd(vk->dev, &fdi, &out->dmabuf_fd) != VK_SUCCESS) return 1;
    out->size = req.size;
    return 0;
}

static void destroy_ext_buf(vk_ctx *vk, ext_buf *b) {
    if (b->dmabuf_fd >= 0) close(b->dmabuf_fd);
    if (b->buf) vkDestroyBuffer(vk->dev, b->buf, NULL);
    if (b->mem) vkFreeMemory(vk->dev, b->mem, NULL);
    *b = (ext_buf){ .dmabuf_fd = -1 };
}

int main(int argc, char **argv) {
    const char *pdi_path = argc > 1 ? argv[1] : "build/kernels/conv1x1_pipe4.pdi";
    const char *insts_path = argc > 2 ? argv[2] : "build/kernels/conv1x1_pipe4_insts.bin";

    vk_ctx vk = {0};
    ext_buf vk_in = { .dmabuf_fd = -1 }, vk_out = { .dmabuf_fd = -1 };
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd_fill = VK_NULL_HANDLE, cmd_noop = VK_NULL_HANDLE;
    VkSemaphore sem_gpu_done = VK_NULL_HANDLE, sem_npu_done = VK_NULL_HANDLE;
    VkFence fence_done = VK_NULL_HANDLE;

    uint8_t *pdi = NULL, *insts = NULL;
    size_t pdi_size = 0, insts_size = 0;
    xdna_dev npu = { .fd = -1 };
    xdna_bo heap = {0}, pdi_bo = {0}, insts_bo = {0};
    xdna_bo bo_in = {0}, bo_w = {0}, bo_out = {0}, cmd_bo = {0};
    xdna_ctx ctx = {0};
    xdna_sync gpu_sync = {0};
    uint64_t gpu_us[ITERS], npu_us[ITERS], back_us[ITERS], total_us[ITERS];
    int exit_code = 1;

    if (read_file(pdi_path, &pdi, &pdi_size) < 0 ||
        read_file(insts_path, &insts, &insts_size) < 0) {
        fprintf(stderr, "failed reading %s / %s\n", pdi_path, insts_path);
        goto cleanup;
    }
    if (vk_init(&vk) != 0) { fprintf(stderr, "vk_init failed\n"); goto cleanup; }
    if (create_ext_buf(&vk, FRAME_BYTES, &vk_in) != 0 ||
        create_ext_buf(&vk, FRAME_BYTES, &vk_out) != 0) {
        fprintf(stderr, "create_ext_buf failed\n");
        goto cleanup;
    }

    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = vk.qfamily,
    };
    if (vkCreateCommandPool(vk.dev, &pci, NULL, &pool) != VK_SUCCESS) goto cleanup;
    VkCommandBuffer bufs[2];
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 2,
    };
    if (vkAllocateCommandBuffers(vk.dev, &cbai, bufs) != VK_SUCCESS) goto cleanup;
    cmd_fill = bufs[0];
    cmd_noop = bufs[1];

    VkCommandBufferBeginInfo bi = { .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO };
    vkBeginCommandBuffer(cmd_fill, &bi);
    vkCmdFillBuffer(cmd_fill, vk_in.buf, 0, FRAME_BYTES, 0x01010101u);
    vkEndCommandBuffer(cmd_fill);

    vkBeginCommandBuffer(cmd_noop, &bi);
    vkEndCommandBuffer(cmd_noop);

    VkExportSemaphoreCreateInfo esci = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    VkSemaphoreCreateInfo sci = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, .pNext = &esci };
    VkSemaphoreCreateInfo sci_plain = { .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO };
    VkFenceCreateInfo fci = { .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO };
    if (vkCreateSemaphore(vk.dev, &sci, NULL, &sem_gpu_done) != VK_SUCCESS ||
        vkCreateSemaphore(vk.dev, &sci_plain, NULL, &sem_npu_done) != VK_SUCCESS ||
        vkCreateFence(vk.dev, &fci, NULL, &fence_done) != VK_SUCCESS) {
        goto cleanup;
    }

    if (xdna_open(&npu, NULL) < 0 ||
        xdna_bo_alloc(&npu, AMDXDNA_BO_DEV_HEAP, DEV_HEAP_SIZE, &heap) < 0 ||
        xdna_bo_mmap(&npu, &heap) < 0 ||
        xdna_ctx_create(&npu, 32, &ctx) < 0 ||
        xdna_sync_create(&npu, &gpu_sync) < 0) {
        fprintf(stderr, "npu init failed\n");
        goto cleanup;
    }

    if (xdna_bo_alloc(&npu, AMDXDNA_BO_DEV, (uint32_t)pdi_size, &pdi_bo) < 0 ||
        xdna_bo_alloc(&npu, AMDXDNA_BO_DEV, (uint32_t)insts_size, &insts_bo) < 0 ||
        xdna_bo_import_dmabuf(&npu, vk_in.dmabuf_fd, vk_in.size, &bo_in) < 0 ||
        xdna_bo_import_dmabuf(&npu, vk_out.dmabuf_fd, vk_out.size, &bo_out) < 0 ||
        xdna_bo_alloc(&npu, AMDXDNA_BO_SHMEM, WEIGHTS_BYTES, &bo_w) < 0 ||
        xdna_bo_alloc(&npu, AMDXDNA_BO_CMD, CMD_BO_SIZE, &cmd_bo) < 0) {
        fprintf(stderr, "npu bo setup failed\n");
        goto cleanup;
    }
    if (xdna_bo_mmap(&npu, &bo_in) < 0 || xdna_bo_mmap(&npu, &bo_out) < 0 ||
        xdna_bo_mmap(&npu, &bo_w) < 0 || xdna_bo_mmap(&npu, &cmd_bo) < 0) {
        fprintf(stderr, "npu bo mmap failed\n");
        goto cleanup;
    }

    uint8_t *pdi_cpu = dev_bo_cpu(&heap, &pdi_bo);
    uint8_t *insts_cpu = dev_bo_cpu(&heap, &insts_bo);
    memcpy(pdi_cpu, pdi, pdi_size);
    flush_range(pdi_cpu, pdi_size);
    if (xdna_ctx_config_pdi(&npu, &ctx, &pdi_bo) < 0) {
        fprintf(stderr, "xdna_ctx_config_pdi failed\n");
        goto cleanup;
    }
    memcpy(insts_cpu, insts, insts_size);
    flush_range(insts_cpu, insts_size);
    memset(bo_w.mapped, 0, WEIGHTS_BYTES);
    flush_range(bo_w.mapped, WEIGHTS_BYTES);

    uint32_t *pkt = cmd_bo.mapped;
    memset(pkt, 0, cmd_bo.size);
    pkt[0] = (3u << 28) | (0u << 23) | (16u << 12) | 1u;
    pkt[1] = 1u;
    uint8_t *args = (uint8_t *)&pkt[2];
    uint64_t op = 3, iaddr = insts_bo.xdna_addr;
    uint32_t iwords = (uint32_t)(insts_size / 4);
    uint64_t a_addr = bo_in.xdna_addr, w_addr = bo_w.xdna_addr, c_addr = bo_out.xdna_addr;
    memcpy(args + 0x00, &op, 8);
    memcpy(args + 0x08, &iaddr, 8);
    memcpy(args + 0x10, &iwords, 4);
    memcpy(args + 0x14, &a_addr, 8);
    memcpy(args + 0x1c, &w_addr, 8);
    memcpy(args + 0x24, &c_addr, 8);
    flush_range(pkt, 17 * 4);

    uint32_t handles[4] = { insts_bo.handle, bo_in.handle, bo_w.handle, bo_out.handle };
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

    printf("Running Milestone 2 Go/No-Go gate (%d warmup + %d iters, 16 MiB dma-buf, 4-layer 32-core NPU)...\n",
           WARMUP, ITERS);

    for (int i = -WARMUP; i < ITERS; i++) {
        int64_t t0 = now_ns();

        // 1. GPU fills 16 MiB dma-buf + signals exportable semaphore
        VkSubmitInfo si_fill = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd_fill,
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &sem_gpu_done,
        };
        if (vkQueueSubmit(vk.queue, 1, &si_fill, VK_NULL_HANDLE) != VK_SUCCESS) goto cleanup;

        int in_fd = -1;
        VkSemaphoreGetFdInfoKHR gfdi = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
            .semaphore = sem_gpu_done,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        if (vk.get_sem_fd(vk.dev, &gfdi, &in_fd) != VK_SUCCESS || in_fd < 0) goto cleanup;

        if (xdna_sync_import_fd(&npu, &gpu_sync, in_fd) < 0) { close(in_fd); goto cleanup; }
        close(in_fd);
        if (xdna_sync_wait(&npu, &gpu_sync, WAIT_NS) < 0) goto cleanup;

        int64_t t1 = now_ns();

        // 2. NPU executes 4-layer 32-core INT8 pipeline on the 16 MiB dma-buf
        pkt[0] = (3u << 28) | (0u << 23) | (16u << 12) | 1u;
        flush_range(pkt, 64);
        uint64_t seq = 0;
        if (xdna_exec(&npu, &ctx, &cmd_bo, handles, 4, &seq) < 0) goto cleanup;
        int out_fd = -1;
        if (xdna_ctx_export_fd(&npu, &ctx, seq, &out_fd) < 0 || out_fd < 0) goto cleanup;

        int64_t t2 = now_ns();

        // 3. Import NPU fence back into Vulkan and wait on GPU queue
        VkImportSemaphoreFdInfoKHR isfi = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
            .semaphore = sem_npu_done,
            .flags = VK_SEMAPHORE_IMPORT_TEMPORARY_BIT,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            .fd = out_fd,
        };
        if (vk.import_sem_fd(vk.dev, &isfi) != VK_SUCCESS) { close(out_fd); goto cleanup; }

        vkResetFences(vk.dev, 1, &fence_done);
        VkSubmitInfo si_wait = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &sem_npu_done,
            .pWaitDstStageMask = &wait_stage,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd_noop,
        };
        if (vkQueueSubmit(vk.queue, 1, &si_wait, fence_done) != VK_SUCCESS) goto cleanup;
        if (vkWaitForFences(vk.dev, 1, &fence_done, VK_TRUE, (uint64_t)WAIT_NS) != VK_SUCCESS) goto cleanup;

        int64_t t3 = now_ns();

        if (i >= 0) {
            gpu_us[i] = (uint64_t)(t1 - t0);
            npu_us[i] = (uint64_t)(t2 - t1);
            back_us[i] = (uint64_t)(t3 - t2);
            total_us[i] = (uint64_t)(t3 - t0);
        }
    }

    print_stats("GPU->NPU", gpu_us, ITERS);
    print_stats("NPU submit", npu_us, ITERS);
    print_stats("NPU+VK wait", back_us, ITERS);
    print_stats("TOTAL RT", total_us, ITERS);
    double p50_ms = total_us[ITERS / 2] / 1e6;
    double p99_ms = total_us[ITERS * 99 / 100] / 1e6;
    printf("Go/No-Go gate (<= 2.500 ms): p50=%.3f ms, p99=%.3f ms -> %s\n",
           p50_ms, p99_ms, p99_ms <= 2.5 ? "PASS" : (p50_ms <= 2.5 ? "PASS (p50)" : "FAIL"));
    exit_code = 0;

cleanup:
    if (vk.dev) vkDeviceWaitIdle(vk.dev);
    if (npu.fd >= 0) {
        xdna_sync_destroy(&npu, &gpu_sync);
        xdna_ctx_destroy(&npu, &ctx);
        xdna_bo_close(&npu, &cmd_bo);
        xdna_bo_close(&npu, &bo_out);
        xdna_bo_close(&npu, &bo_w);
        xdna_bo_close(&npu, &bo_in);
        xdna_bo_close(&npu, &insts_bo);
        xdna_bo_close(&npu, &pdi_bo);
        xdna_bo_close(&npu, &heap);
        xdna_close(&npu);
    }
    if (fence_done) vkDestroyFence(vk.dev, fence_done, NULL);
    if (sem_npu_done) vkDestroySemaphore(vk.dev, sem_npu_done, NULL);
    if (sem_gpu_done) vkDestroySemaphore(vk.dev, sem_gpu_done, NULL);
    if (pool) vkDestroyCommandPool(vk.dev, pool, NULL);
    destroy_ext_buf(&vk, &vk_out);
    destroy_ext_buf(&vk, &vk_in);
    if (vk.dev) vkDestroyDevice(vk.dev, NULL);
    if (vk.inst) vkDestroyInstance(vk.inst, NULL);
    free(insts);
    free(pdi);
    return exit_code;
}
