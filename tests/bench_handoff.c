#include <stdio.h>
#include <vulkan/vulkan.h>
#include <unistd.h>
#include <string.h>
#include <stdlib.h>
#include <time.h>
#include <inttypes.h>
#include "xdna_ng.h"

typedef struct {
    VkInstance inst;
    VkPhysicalDevice apu;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfamily;
    PFN_vkGetMemoryFdKHR get_mem_fd;
    PFN_vkGetSemaphoreFdKHR get_sem_fd;
} vk_ctx;

static uint32_t find_mem_type(VkPhysicalDevice apu, uint32_t type_bits, VkMemoryPropertyFlags want);
static int64_t now_ns(void);
static int cmp_double(const void *a, const void *b);

static int vk_init(vk_ctx *vk) {
    VkApplicationInfo app = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "xdna-ng-bench",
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

    /* get the number of available physical devices on this machine */
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(inst, &count, NULL);
    if (count == 0) {
        fprintf(stderr, "no Vulkan GPUs found\n");
        return 1;
    }
    if (count > 16) count = 16; // cap at 16

    VkPhysicalDevice gpus[16];
    vkEnumeratePhysicalDevices(inst, &count, gpus);

    /* iterate through all the found physical devices and use the first one that is an integrated gpu */
    VkPhysicalDevice apu = VK_NULL_HANDLE;
    for (uint32_t i=0; i<count; i++) {
        VkPhysicalDeviceProperties dp = {0};
        vkGetPhysicalDeviceProperties(gpus[i], &dp);

        // if later we move on to setups with a discrete gpu we need to alter this check!!
        if (dp.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) {
            apu = gpus[i];
            fprintf(stdout, "found device: %s\n", dp.deviceName);
            break;
        }
    }

    // if no apu found, exit
    if (apu == VK_NULL_HANDLE) {
        fprintf(stderr, "no integrated GPUs found\n");
        return 1;
    }
    vk->apu = apu;

    count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(apu, &count, NULL);
    if (count == 0) {
        fprintf(stderr, "the selected physical device has no properties\n");
        return 1;
    }
    if (count > 16) count = 16; // cap at 32

    VkQueueFamilyProperties qprops[16];
    vkGetPhysicalDeviceQueueFamilyProperties(apu, &count, qprops);

    /* iterate over all the device properties and find the first with VK_QUEUE_COMPUTE_BIT */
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
        fprintf(stderr, "no compute queue found\n"); return 1;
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
    if (vk->get_mem_fd == NULL) return 1;
    vk->get_sem_fd = (PFN_vkGetSemaphoreFdKHR)vkGetDeviceProcAddr(vk->dev, "vkGetSemaphoreFdKHR");
    if (vk->get_sem_fd == NULL) return 1;

    return 0;
}

static void vk_cleanup(vk_ctx *vk) {
    if (vk->dev != VK_NULL_HANDLE) vkDestroyDevice(vk->dev, NULL);
    if (vk->inst != VK_NULL_HANDLE) vkDestroyInstance(vk->inst, NULL);
    *vk = (vk_ctx){0};
}

int main() {
    vk_ctx vk = {0};
    if (vk_init(&vk) != 0) {
        vk_cleanup(&vk);
        return 1;
    }

    int exit_code = 1;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    int dmabuf_fd = -1;
    xdna_dev npu = { .fd = -1 };
    xdna_bo bo = {0};
    xdna_sync sync = {0};
    VkSemaphore sem = VK_NULL_HANDLE;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;

    const VkDeviceSize buf_size = 16 * 1024 * 1024; // 16 MiB

    VkExternalMemoryBufferCreateInfo ext_buf = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };

    VkBufferCreateInfo bci = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &ext_buf,
        .size = buf_size,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
    };

    VkResult res = vkCreateBuffer(vk.dev, &bci, NULL, &buf);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkCreateBuffer failed: %d\n", res);
        goto cleanup;
    }

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(vk.dev, buf, &req);
    const uint32_t mem_index = find_mem_type(vk.apu, req.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (mem_index == UINT32_MAX) {
        goto cleanup;
    }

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

    res = vkAllocateMemory(vk.dev, &mai, NULL, &mem);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateMemory failed: %d\n", res);
        goto cleanup;
    }

    res = vkBindBufferMemory(vk.dev, buf, mem, 0);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkBindBufferMemory failed: %d\n", res);
        goto cleanup;
    }

    VkMemoryGetFdInfoKHR fdi = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR,
        .memory = mem,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };

    res = vk.get_mem_fd(vk.dev, &fdi, &dmabuf_fd);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "PFN_vkGetMemoryFdKHR failed: %d\n", res);
        goto cleanup;
    }

    int err = xdna_open(&npu, NULL);
    if (err < 0) {
        fprintf(stderr, "Error opening XDNA NPU: %s\n", strerror(-err));
        goto cleanup;
    }

    err = xdna_bo_import_dmabuf(&npu, dmabuf_fd, req.size, &bo);
    if (err < 0) {
        fprintf(stderr, "Error importing XDNA NPU dmabuf: %s\n", strerror(-err));
        goto cleanup;
    }

    err = xdna_sync_create(&npu, &sync);
    if (err < 0) {
        fprintf(stderr, "Error creating XDNA NPU sync: %s\n", strerror(-err));
        goto cleanup;
    }

    printf("imported dmabuf fd=%d -> xdna bo handle=%u size=%lu xdna_addr=0x%" PRIx64 " map_offset=0x%" PRIx64"\n", dmabuf_fd, bo.handle, (unsigned long)bo.size, bo.xdna_addr, bo.map_offset);

    VkExportSemaphoreCreateInfo exp_sem = {
        .sType = VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
        .handleTypes = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };

    VkSemaphoreCreateInfo sci = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
        .pNext = &exp_sem,
    };

    res = vkCreateSemaphore(vk.dev, &sci, NULL, &sem);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkCreateSemaphore failed: %d\n", res);
        goto cleanup;
    }

    VkCommandPoolCreateInfo pci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .queueFamilyIndex = vk.qfamily,
    };

    res = vkCreateCommandPool(vk.dev, &pci, NULL, &pool);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkCreateCommandPool failed: %d\n", res);
        goto cleanup;
    }

    VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };

    res = vkAllocateCommandBuffers(vk.dev, &cbai, &cmd);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkAllocateCommandBuffers failed: %d\n", res);
        goto cleanup;
    }

    VkCommandBufferBeginInfo bi = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
    };

    res = vkBeginCommandBuffer(cmd, &bi);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkBeginCommandBuffer failed: %d\n", res);
        goto cleanup;
    }
    vkCmdFillBuffer(cmd, buf, 0, buf_size, 0x12345678);
    res = vkEndCommandBuffer(cmd);
    if (res != VK_SUCCESS) {
        fprintf(stderr, "vkEndCommandBuffer failed: %d\n", res);
        goto cleanup;
    }

    VkSubmitInfo si = {
        .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1,
        .pCommandBuffers = &cmd,
        .signalSemaphoreCount = 1,
        .pSignalSemaphores = &sem,
    };

    VkSemaphoreGetFdInfoKHR sfdi = {
        .sType = VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
        .semaphore = sem,
        .handleType = VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT,
    };

    int64_t t0, t1;
    double us[1000];
    for (int i=0; i < 50 + 1000; i++) {
        t0 = now_ns();

        res = vkQueueSubmit(vk.queue, 1, &si, VK_NULL_HANDLE);
        if (res != VK_SUCCESS) {
            fprintf(stderr, "vkQueueSubmit failed: %d\n", res);
            goto cleanup;
        }

        int sync_fd = -1;
        res = vk.get_sem_fd(vk.dev, &sfdi, &sync_fd);
        if (res != VK_SUCCESS) {
            fprintf(stderr, "PFN_vkGetSemaphoreFdKHR failed: %d\n", res);
            goto cleanup;
        }

        err = xdna_sync_import_fd(&npu, &sync, sync_fd);
        close(sync_fd);
        if (err < 0) {
            fprintf(stderr, "Error importing XDNA NPU sync file descriptor: %s\n", strerror(-err));
            goto cleanup;
        }

        err = xdna_sync_wait(&npu, &sync, 1000000000LL);
        if (err < 0) {
            fprintf(stderr, "Error waiting for XDNA NPU sync: %s\n", strerror(-err));
            goto cleanup;
        }

        t1 = now_ns();

        if (i >= 50) {
            us[i - 50] = (double)(t1 - t0) / 1000.0;
        }
    }

    qsort(us, 1000, sizeof(us[0]), cmp_double);
    printf("handoff (1000 iters): min=%.1f us  p50=%.1f us  p95=%.1f us  p99=%.1f us  max=%.1f us\n",
           us[0], us[500], us[950], us[990], us[999]);

    exit_code = 0;
    // cleanup label used only as a forward to prevent redundant code
    // destroys objects in reverse order as they were created
    cleanup:
        if (vk.dev != VK_NULL_HANDLE) vkDeviceWaitIdle(vk.dev);
        if (cmd != VK_NULL_HANDLE) vkFreeCommandBuffers(vk.dev, pool, 1, &cmd);
        if (pool != VK_NULL_HANDLE) vkDestroyCommandPool(vk.dev, pool, NULL);
        if (sem != VK_NULL_HANDLE) vkDestroySemaphore(vk.dev, sem, NULL);
        if (npu.fd >= 0) {
            xdna_sync_destroy(&npu, &sync);
            xdna_bo_close(&npu, &bo);
            xdna_close(&npu);
        }
        if (dmabuf_fd >= 0) {
            close(dmabuf_fd);
        }
        if (buf != VK_NULL_HANDLE) vkDestroyBuffer(vk.dev, buf, NULL);
        if (mem != VK_NULL_HANDLE) vkFreeMemory(vk.dev, mem, NULL);

    vk_cleanup(&vk);
    return exit_code;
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

static int64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

static int cmp_double(const void *a, const void *b) {
    double da = *(const double *)a,
           db = *(const double *)b;
    return (da > db) - (da < db);
}