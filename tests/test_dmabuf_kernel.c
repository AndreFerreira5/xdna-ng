// GPU dma-buf -> NPU add_one -> readback test.
// Run with `make test-dmabuf-kernel`.
//
// Both buffers are Vulkan external memory exported as dma-bufs and imported
// into amdxdna. The GPU fills the input, a SYNC_FD gates the NPU job, and the
// output is checked through both the amdxdna mapping and Vulkan's mapping.
// On this driver an imported BO is addressed by the NPU through SVA, so the
// dmabuf must be mmap'ed into our process to give the BO its uva.

#include "xdna_ng.h"

#include <drm/amdxdna_accel.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

#define DEV_HEAP_SIZE (64u * 1024u * 1024u)
#define FRAME_BYTES 4096u
#define CMD_BO_SIZE 4096u
#define WAIT_TIMEOUT_NS 2000000000LL
#define LOOP_ITERS 100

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
        .pApplicationName = "xdna-ng-test-dmabuf",
        .apiVersion = VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo ci = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app,
    };

    VkInstance inst = VK_NULL_HANDLE;
    VkResult res = vkCreateInstance(&ci, NULL, &inst);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkCreateInstance failed: %d\n", res);
        return 1;
    }
    vk->inst = inst;

    uint32_t count = 16;
    VkPhysicalDevice gpus[16];
    if (vkEnumeratePhysicalDevices(inst, &count, gpus) != VK_SUCCESS || count == 0) {
        fprintf(stderr, "no Vulkan GPUs found\n");
        return 1;
    }

    VkPhysicalDevice apu = VK_NULL_HANDLE;
    for (uint32_t i = 0; i < count; i++) {
        VkPhysicalDeviceProperties dp = {0};
        vkGetPhysicalDeviceProperties(gpus[i], &dp);
        if (dp.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            apu = gpus[i];
            printf("vulkan device: %s\n", dp.deviceName);
            break;
        }
    }
    if (apu == VK_NULL_HANDLE) {
        fprintf(stderr, "no integrated GPUs found\n");
        return 1;
    }
    vk->apu = apu;

    count = 16;
    VkQueueFamilyProperties qprops[16];
    vkGetPhysicalDeviceQueueFamilyProperties(apu, &count, qprops);

    uint32_t qfamily = UINT32_MAX;
    for (uint32_t i = 0; i < count; i++) {
        if ((qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) &&
            !(qprops[i].queueFlags & VK_QUEUE_GRAPHICS_BIT)) {
            qfamily = i;
            break;
        }
    }
    if (qfamily == UINT32_MAX) {
        for (uint32_t i = 0; i < count; i++) {
            if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
                qfamily = i;
                break;
            }
        }
    }
    if (qfamily == UINT32_MAX) {
        fprintf(stderr, "no compute queue found\n");
        return 1;
    }
    vk->qfamily = qfamily;

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = qfamily,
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
    res = vkCreateDevice(apu, &dci, NULL, &vk->dev);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkCreateDevice failed: %d\n", res);
        return 1;
    }

    vkGetDeviceQueue(vk->dev, qfamily, 0, &vk->queue);
    vk->get_mem_fd = (PFN_vkGetMemoryFdKHR)vkGetDeviceProcAddr(vk->dev, "vkGetMemoryFdKHR");
    vk->get_sem_fd = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(vk->dev, "vkGetSemaphoreFdKHR");
    vk->import_sem_fd = (PFN_vkImportSemaphoreFdKHR)vkGetDeviceProcAddr(vk->dev, "vkImportSemaphoreFdKHR");
    if (vk->get_mem_fd == NULL || vk->get_sem_fd == NULL || vk->import_sem_fd == NULL) {
        fprintf(stderr, "vk external fd entry points missing\n");
        return 1;
    }
    return 0;
}

static void vk_cleanup(vk_ctx *vk) {
    if (vk->dev != VK_NULL_HANDLE) vkDestroyDevice(vk->dev, NULL);
    if (vk->inst != VK_NULL_HANDLE) vkDestroyInstance(vk->inst, NULL);
    *vk = (vk_ctx){0};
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
    VkResult res = vkCreateBuffer(vk->dev, &bci, NULL, &out->buf);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkCreateBuffer failed: %d\n", res);
        return 1;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vk->dev, out->buf, &req);
    // Non-host-visible VRAM dmabufs fail amdgpu mmap with EPERM, so prefer device-local + host-visible.
    uint32_t mem_index = find_mem_type(vk->apu, req.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    const char *mem_kind = "device-local host-visible coherent";
    if (mem_index == UINT32_MAX) {
        mem_index = find_mem_type(vk->apu, req.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
        mem_kind = "device-local host-visible";
    }
    if (mem_index == UINT32_MAX) {
        mem_index = find_mem_type(vk->apu, req.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                  VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        mem_kind = "host-visible coherent (fallback)";
    }
    if (mem_index == UINT32_MAX) {
        fprintf(stderr, "no usable memory type\n");
        return 1;
    }
    VkPhysicalDeviceMemoryProperties mp = {0};
    vkGetPhysicalDeviceMemoryProperties(vk->apu, &mp);
    printf("dmabuf memory type %u flags=0x%x (%s)\n", mem_index,
           mp.memoryTypes[mem_index].propertyFlags, mem_kind);

    VkExportMemoryAllocateInfo exp_mem = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &exp_mem,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_index,
    };
    res = vkAllocateMemory(vk->dev, &mai, NULL, &out->mem);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateMemory failed: %d\n", res);
        return 1;
    }

    res = vkBindBufferMemory(vk->dev, out->buf, out->mem, 0);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkBindBufferMemory failed: %d\n", res);
        return 1;
    }

    VkMemoryGetFdInfoKHR fdi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = out->mem,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    res = vk->get_mem_fd(vk->dev, &fdi, &out->dmabuf_fd);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkGetMemoryFdKHR failed: %d\n", res);
        return 1;
    }
    out->size = req.size;
    return 0;
}

static int create_staging_buf(vk_ctx *vk, VkDeviceSize size, VkBuffer *buf, VkDeviceMemory *mem) {
    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };
    if (vkCreateBuffer(vk->dev, &bci, NULL, buf) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateBuffer (staging) failed\n");
        return 1;
    }
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vk->dev, *buf, &req);
    const uint32_t mem_index = find_mem_type(vk->apu, req.memoryTypeBits,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_index == UINT32_MAX) {
        fprintf(stderr, "no host-visible coherent memory type (staging)\n");
        return 1;
    }
    VkMemoryAllocateInfo mai = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size,
        .memoryTypeIndex = mem_index,
    };
    if (vkAllocateMemory(vk->dev, &mai, NULL, mem) != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateMemory (staging) failed\n");
        return 1;
    }
    if (vkBindBufferMemory(vk->dev, *buf, *mem, 0) != VK_SUCCESS) {
        fprintf(stderr, "vkBindBufferMemory (staging) failed\n");
        return 1;
    }
    return 0;
}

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

static size_t count_not(const volatile uint8_t *p, size_t n, uint8_t want) {
    size_t bad = 0;
    for (size_t i = 0; i < n; i++) {
        if (p[i] != want) {
            bad++;
        }
    }
    return bad;
}

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static int cmp_u64(const void *a, const void *b) {
    const uint64_t x = *(const uint64_t *)a;
    const uint64_t y = *(const uint64_t *)b;
    return (x > y) - (x < y);
}

static int count_open_fds(void) {
    DIR *d = opendir("/proc/self/fd");
    if (d == NULL) {
        return -1;
    }
    int n = 0;
    while (readdir(d) != NULL) {
        n++;
    }
    closedir(d);
    return n;
}

static void print_latency(const char *label, uint64_t *samples, size_t n) {
    qsort(samples, n, sizeof(*samples), cmp_u64);
    uint64_t sum = 0;
    for (size_t i = 0; i < n; i++) {
        sum += samples[i];
    }
    printf("  %s min=%.1f p50=%.1f p95=%.1f p99=%.1f max=%.1f mean=%.1f us\n",
           label,
           samples[0] / 1000.0,
           samples[n / 2] / 1000.0,
           samples[(n * 95) / 100] / 1000.0,
           samples[(n * 99) / 100] / 1000.0,
           samples[n - 1] / 1000.0,
           (double)sum / (double)n / 1000.0);
}

int main(int argc, char **argv) {
    const char *pdi_path = argc > 1 ? argv[1] : "build/kernels/add_one.pdi";
    const char *insts_path = argc > 2 ? argv[2] : "build/kernels/add_one_insts.bin";

    vk_ctx vk = {0};
    ext_buf vin = { .dmabuf_fd = -1 };
    ext_buf vout = { .dmabuf_fd = -1 };
    VkSemaphore sem = VK_NULL_HANDLE;
    VkSemaphore npu_sem = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer vkcmd = VK_NULL_HANDLE;
    VkCommandBuffer copy_cmd = VK_NULL_HANDLE;
    VkCommandBuffer reset_cmd = VK_NULL_HANDLE;
    VkBuffer staging_buf = VK_NULL_HANDLE;
    VkDeviceMemory staging_mem = VK_NULL_HANDLE;
    void *staging_map = NULL;
    int npu_sync_fd = -1;
    uint8_t *pdi = NULL;
    uint8_t *insts = NULL;
    size_t pdi_size = 0;
    size_t insts_size = 0;
    xdna_dev dev = { .fd = -1 };
    xdna_bo heap = {0};
    xdna_bo pdi_bo = {0};
    xdna_bo insts_bo = {0};
    xdna_bo in = {0};
    xdna_bo out = {0};
    xdna_bo cmd = {0};
    xdna_ctx ctx = {0};
    xdna_sync sync = {0};
    uint64_t seq = 0;
    int rc = 0;
    int exit_code = 1;

    if (vk_init(&vk) != 0) {
        goto cleanup;
    }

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

    if (create_ext_buf(&vk, FRAME_BYTES, &vin) != 0 ||
        create_ext_buf(&vk, FRAME_BYTES, &vout) != 0) {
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
    rc = xdna_bo_alloc(&dev, AMDXDNA_BO_CMD, CMD_BO_SIZE, &cmd);
    if (rc < 0) {
        fprintf(stderr, "cmd bo alloc: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_bo_mmap(&dev, &cmd);
    if (rc < 0) {
        fprintf(stderr, "cmd bo mmap: %s\n", strerror(-rc));
        goto cleanup;
    }
    uint8_t *insts_cpu = dev_bo_cpu(&heap, &insts_bo);
    if (insts_cpu == NULL) {
        fprintf(stderr, "insts bo outside heap\n");
        goto cleanup;
    }
    memcpy(insts_cpu, insts, insts_size);
    flush_range(insts_cpu, insts_size);

    rc = xdna_bo_import_dmabuf(&dev, vin.dmabuf_fd, vin.size, &in);
    if (rc < 0) {
        fprintf(stderr, "in dmabuf import: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_bo_import_dmabuf(&dev, vout.dmabuf_fd, vout.size, &out);
    if (rc < 0) {
        fprintf(stderr, "out dmabuf import: %s\n", strerror(-rc));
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
    printf("in  size=%" PRIu64 " xdna_addr=0x%" PRIx64 " mapped=%p\n",
           in.size, in.xdna_addr, in.mapped);
    printf("out size=%" PRIu64 " xdna_addr=0x%" PRIx64 " mapped=%p\n",
           out.size, out.xdna_addr, out.mapped);
    if (in.xdna_addr != (uint64_t)(uintptr_t)in.mapped ||
        out.xdna_addr != (uint64_t)(uintptr_t)out.mapped) {
        fprintf(stderr, "imported BO xdna_addr does not match mapped uva\n");
        goto cleanup;
    }

    rc = xdna_sync_create(&dev, &sync);
    if (rc < 0) {
        fprintf(stderr, "sync create: %s\n", strerror(-rc));
        goto cleanup;
    }

    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = vk.qfamily,
    };
    if (vkCreateCommandPool(vk.dev, &pci, NULL, &pool) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateCommandPool failed\n");
        goto cleanup;
    }
    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(vk.dev, &cbai, &vkcmd) != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateCommandBuffers failed\n");
        goto cleanup;
    }
    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    if (vkBeginCommandBuffer(vkcmd, &bi) != VK_SUCCESS) {
        fprintf(stderr, "vkBeginCommandBuffer failed\n");
        goto cleanup;
    }
    vkCmdFillBuffer(vkcmd, vin.buf, 0, FRAME_BYTES, 0x41414141u);
    vkCmdFillBuffer(vkcmd, vout.buf, 0, FRAME_BYTES, 0x00000000u);
    if (vkEndCommandBuffer(vkcmd) != VK_SUCCESS) {
        fprintf(stderr, "vkEndCommandBuffer failed\n");
        goto cleanup;
    }

    VkExportSemaphoreCreateInfo exp_sem = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    VkSemaphoreCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &exp_sem,
    };
    if (vkCreateSemaphore(vk.dev, &sci, NULL, &sem) != VK_SUCCESS) {
        fprintf(stderr, "vkCreateSemaphore failed\n");
        goto cleanup;
    }

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &vkcmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &sem,
    };
    if (vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE) != VK_SUCCESS) {
        fprintf(stderr, "vkQueueSubmit failed\n");
        goto cleanup;
    }
    VkSemaphoreGetFdInfoKHR sfdi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
        .semaphore = sem,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };
    int sync_fd = -1;
    if (vk.get_sem_fd(vk.dev, &sfdi, &sync_fd) != VK_SUCCESS) {
        fprintf(stderr, "vkGetSemaphoreFdKHR failed\n");
        goto cleanup;
    }
    rc = xdna_sync_import_fd(&dev, &sync, sync_fd);
    close(sync_fd);
    if (rc < 0) {
        fprintf(stderr, "sync import: %s\n", strerror(-rc));
        goto cleanup;
    }
    rc = xdna_sync_wait(&dev, &sync, WAIT_TIMEOUT_NS);
    if (rc < 0) {
        fprintf(stderr, "gpu sync wait: %s\n", strerror(-rc));
        goto cleanup;
    }
    printf("gpu fill synced\n");

    if (create_staging_buf(&vk, FRAME_BYTES, &staging_buf, &staging_mem) != 0) {
        goto cleanup;
    }
    if (vkMapMemory(vk.dev, staging_mem, 0, VK_WHOLE_SIZE, 0, &staging_map) != VK_SUCCESS) {
        fprintf(stderr, "vkMapMemory (staging) failed\n");
        goto cleanup;
    }
    VkCommandBufferAllocateInfo cbai2 = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    if (vkAllocateCommandBuffers(vk.dev, &cbai2, &copy_cmd) != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateCommandBuffers (copy) failed\n");
        goto cleanup;
    }
    VkCommandBufferBeginInfo bi2 = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };
    if (vkBeginCommandBuffer(copy_cmd, &bi2) != VK_SUCCESS) {
        fprintf(stderr, "vkBeginCommandBuffer (copy) failed\n");
        goto cleanup;
    }
    VkBufferCopy region = {
        .size = FRAME_BYTES,
    };
    vkCmdCopyBuffer(copy_cmd, vout.buf, staging_buf, 1, &region);
    if (vkEndCommandBuffer(copy_cmd) != VK_SUCCESS) {
        fprintf(stderr, "vkEndCommandBuffer (copy) failed\n");
        goto cleanup;
    }

    if (vkAllocateCommandBuffers(vk.dev, &cbai2, &reset_cmd) != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateCommandBuffers (reset) failed\n");
        goto cleanup;
    }
    if (vkBeginCommandBuffer(reset_cmd, &bi2) != VK_SUCCESS) {
        fprintf(stderr, "vkBeginCommandBuffer (reset) failed\n");
        goto cleanup;
    }
    vkCmdFillBuffer(reset_cmd, vout.buf, 0, FRAME_BYTES, 0x00000000u);
    if (vkEndCommandBuffer(reset_cmd) != VK_SUCCESS) {
        fprintf(stderr, "vkEndCommandBuffer (reset) failed\n");
        goto cleanup;
    }

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSubmitInfo copy_si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .waitSemaphoreCount = 1,
        .pWaitSemaphores = &npu_sem,
        .pWaitDstStageMask = &wait_stage,
        .commandBufferCount = 1,
        .pCommandBuffers = &copy_cmd,
    };
    VkSubmitInfo reset_si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &reset_cmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &sem,
    };
    VkSemaphoreGetFdInfoKHR rsfdi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
        .semaphore = sem,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };

    uint32_t arg_handles[3] = { insts_bo.handle, in.handle, out.handle };
    uint64_t samples[LOOP_ITERS];
    const int fds_before = count_open_fds();

    for (int it = 0; it < LOOP_ITERS; it++) {
        const uint64_t t0 = now_ns();

        // Clear out to 0 on the GPU so a stale 0x42 cannot pass the check
        if (vkQueueSubmit(vk.queue, 1, &reset_si, VK_NULL_HANDLE) != VK_SUCCESS) {
            fprintf(stderr, "iter %d: vkQueueSubmit (reset) failed\n", it);
            goto cleanup;
        }
        int reset_fd = -1;
        if (vk.get_sem_fd(vk.dev, &rsfdi, &reset_fd) != VK_SUCCESS) {
            fprintf(stderr, "iter %d: vkGetSemaphoreFdKHR (reset) failed\n", it);
            goto cleanup;
        }
        rc = xdna_sync_import_fd(&dev, &sync, reset_fd);
        close(reset_fd);
        if (rc < 0) {
            fprintf(stderr, "iter %d: reset sync import: %s\n", it, strerror(-rc));
            goto cleanup;
        }
        rc = xdna_sync_wait(&dev, &sync, WAIT_TIMEOUT_NS);
        if (rc < 0) {
            fprintf(stderr, "iter %d: reset sync wait: %s\n", it, strerror(-rc));
            goto cleanup;
        }

        build_packet(&cmd, &insts_bo, (uint32_t)(insts_size / 4), &in, &out);
        rc = xdna_exec(&dev, &ctx, &cmd, arg_handles, 3, &seq);
        if (rc < 0) {
            fprintf(stderr, "iter %d: xdna_exec: %s\n", it, strerror(-rc));
            goto cleanup;
        }
        rc = xdna_ctx_export_fd(&dev, &ctx, seq, &npu_sync_fd);
        if (rc < 0) {
            fprintf(stderr, "iter %d: ctx export fd: %s\n", it, strerror(-rc));
            goto cleanup;
        }

        VkExportSemaphoreCreateInfo npu_exp_sem = {
            .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        VkSemaphoreCreateInfo npu_sci = {
            .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            .pNext = &npu_exp_sem,
        };
        if (vkCreateSemaphore(vk.dev, &npu_sci, NULL, &npu_sem) != VK_SUCCESS) {
            fprintf(stderr, "iter %d: vkCreateSemaphore (npu) failed\n", it);
            goto cleanup;
        }
        VkImportSemaphoreFdInfoKHR imp = {
            .sType = VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
            .semaphore = npu_sem,
            .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
            .fd = npu_sync_fd,
        };
        VkResult res = vk.import_sem_fd(vk.dev, &imp);
        if (res != VK_SUCCESS) {
            close(npu_sync_fd);
            npu_sync_fd = -1;
            fprintf(stderr, "iter %d: vkImportSemaphoreFdKHR failed: %d\n", it, res);
            goto cleanup;
        }
        // SYNC_FD import may or may not consume the fd; close it only if still open
        if (fcntl(npu_sync_fd, F_GETFD) != -1) {
            close(npu_sync_fd);
        }
        npu_sync_fd = -1;

        if (vkQueueSubmit(vk.queue, 1, &copy_si, VK_NULL_HANDLE) != VK_SUCCESS) {
            fprintf(stderr, "iter %d: vkQueueSubmit (copy) failed\n", it);
            goto cleanup;
        }
        if (vkQueueWaitIdle(vk.queue) != VK_SUCCESS) {
            fprintf(stderr, "iter %d: vkQueueWaitIdle failed\n", it);
            goto cleanup;
        }
        samples[it] = now_ns() - t0;
        vkDestroySemaphore(vk.dev, npu_sem, NULL);
        npu_sem = VK_NULL_HANDLE;

        const unsigned state = ((volatile uint32_t *)cmd.mapped)[0] & 0xFu;
        if (state != 4) {
            fprintf(stderr, "iter %d: command did not complete: state=%u\n", it, state);
            goto cleanup;
        }
        const size_t bad = count_not((const volatile uint8_t *)staging_map, FRAME_BYTES, 0x42);
        if (bad != 0) {
            fprintf(stderr, "iter %d: staging verify failed: %zu/%u wrong\n", it, bad, FRAME_BYTES);
            goto cleanup;
        }
    }

    const int fds_after = count_open_fds();
    printf("verify ok: %u bytes 0x41 -> 0x42 x%d (gpu copy waited on npu fence)\n",
           FRAME_BYTES, LOOP_ITERS);
    print_latency("gpu fill wait -> npu -> gpu copy", samples, LOOP_ITERS);
    printf("open fds: before=%d after=%d\n", fds_before, fds_after);
    if (fds_after != fds_before) {
        fprintf(stderr, "fd leak: %d -> %d\n", fds_before, fds_after);
        goto cleanup;
    }
    exit_code = 0;

cleanup:
    if (npu_sync_fd >= 0) {
        close(npu_sync_fd);
    }
    if (staging_map != NULL) {
        vkUnmapMemory(vk.dev, staging_mem);
    }
    if (vk.dev != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(vk.dev);
    }
    if (reset_cmd != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(vk.dev, pool, 1, &reset_cmd);
    }
    if (copy_cmd != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(vk.dev, pool, 1, &copy_cmd);
    }
    if (vkcmd != VK_NULL_HANDLE) {
        vkFreeCommandBuffers(vk.dev, pool, 1, &vkcmd);
    }
    if (pool != VK_NULL_HANDLE) {
        vkDestroyCommandPool(vk.dev, pool, NULL);
    }
    if (npu_sem != VK_NULL_HANDLE) {
        vkDestroySemaphore(vk.dev, npu_sem, NULL);
    }
    if (sem != VK_NULL_HANDLE) {
        vkDestroySemaphore(vk.dev, sem, NULL);
    }
    if (dev.fd >= 0) {
        xdna_ctx_destroy(&dev, &ctx);
        xdna_sync_destroy(&dev, &sync);
        xdna_bo_close(&dev, &cmd);
        xdna_bo_close(&dev, &insts_bo);
        xdna_bo_close(&dev, &out);
        xdna_bo_close(&dev, &in);
        xdna_bo_close(&dev, &pdi_bo);
        xdna_bo_close(&dev, &heap);
        xdna_close(&dev);
    }
    if (vin.dmabuf_fd >= 0) {
        close(vin.dmabuf_fd);
    }
    if (vout.dmabuf_fd >= 0) {
        close(vout.dmabuf_fd);
    }
    if (vk.dev != VK_NULL_HANDLE) {
        if (staging_buf != VK_NULL_HANDLE) vkDestroyBuffer(vk.dev, staging_buf, NULL);
        if (staging_mem != VK_NULL_HANDLE) vkFreeMemory(vk.dev, staging_mem, NULL);
        if (vin.buf != VK_NULL_HANDLE) vkDestroyBuffer(vk.dev, vin.buf, NULL);
        if (vin.mem != VK_NULL_HANDLE) vkFreeMemory(vk.dev, vin.mem, NULL);
        if (vout.buf != VK_NULL_HANDLE) vkDestroyBuffer(vk.dev, vout.buf, NULL);
        if (vout.mem != VK_NULL_HANDLE) vkFreeMemory(vk.dev, vout.mem, NULL);
    }
    free(insts);
    free(pdi);
    vk_cleanup(&vk);
    return exit_code;
}
