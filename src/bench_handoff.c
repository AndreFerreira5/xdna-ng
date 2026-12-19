#include <stdio.h>
#include <vulkan/vulkan.h>

typedef struct {
    VkInstance inst;
    VkPhysicalDevice apu;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfamily;
    PFN_vkGetMemoryFdKHR get_mem_fd;
    PFN_vkGetSemaphoreFdKHR get_sem_fd;
} vk_ctx;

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
        if (qprops[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            qfamily = i;
            break;
        }
    }
    if (qfamily == UINT32_MAX) {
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

    vk_cleanup(&vk);
    return 0;
}