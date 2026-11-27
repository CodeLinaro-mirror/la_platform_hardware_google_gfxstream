// copyright (c) 2022 the android open source project
//
// licensed under the apache license, version 2.0 (the "license");
// you may not use this file except in compliance with the license.
// you may obtain a copy of the license at
//
// http://www.apache.org/licenses/license-2.0
//
// unless required by applicable law or agreed to in writing, software
// distributed under the license is distributed on an "as is" basis,
// without warranties or conditions of any kind, either express or implied.
// see the license for the specific language governing permissions and
// limitations under the license.

#include "vk_decoder_global_state.cpp"

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <vulkan/vulkan.h>

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <optional>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "gfxstream/BumpPool.h"
#include "gfxstream/common/testing/graphics_test_environment.h"
#include "gfxstream/host/features.h"
#include "gfxstream/system/System.h"
#include "gfxstream/testing/TestUtils.h"
#include "render_thread_info_vk.h"
#include "vk_common_operations.h"
#include "vk_reconstruction.h"
#include "vk_snapshot_handles.h"
#include "vk_utils.h"
#include "vulkan_boxed_handles.h"
#include "vulkan_dispatch.h"
#include "vulkan_stream.h"

namespace gfxstream {
namespace host {
namespace vk {

// Handles the device-cleanup test needs to inspect after teardown.
struct CommandBufferCleanupProbe {
    Boxed<VkCommandBuffer> boxedCmdBuf;
    std::shared_ptr<OrderMaintenanceInfo> cmdBufOrder;
};

struct VkDecoderGlobalStateTestPeer {
    // Peer tests run before VkDecoderGlobalStateTest::SetUpTestSuite() in a
    // single test binary, and Impl()'s vkDispatch() locks the process-wide
    // VulkanDispatch singleton on first call. Configure the test environment
    // before Impl() initializes it so later real-driver fixtures see Lavapipe.
    struct GraphicsTestEnvInit {
        GraphicsTestEnvInit() {
            static const bool sInitialized = []() {
                const bool ok = gfxstream::testing::SetupGraphicsTestEnvironment();
                EXPECT_TRUE(ok) << "Failed to configure graphics test environment";
                EXPECT_NE(
                    vkDispatch(
                        !gfxstream::testing::IsGraphicsTestEnvironmentProvidingVulkanDriver()),
                    nullptr);
                return ok;
            }();
            (void)sInitialized;
        }
    };
    GraphicsTestEnvInit envInit;
    VkDecoderGlobalState::Impl impl;

    void registerDescriptorPool(VkDescriptorPool pool,
                                std::vector<Boxed<VkDescriptorSet>> poolIds = {}) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        DescriptorPoolInfo info;
        info.preallocatedBoxedSets = std::move(poolIds);
        impl.mDescriptorPoolInfo[pool] = std::move(info);
    }

    void collectDescriptorPoolIds(gfxstream::base::BumpPool* pool, VkDevice device,
                                  VkDescriptorPool descriptorPool, uint32_t* pPoolIdCount,
                                  uint64_t* pPoolIds) {
        impl.on_vkCollectDescriptorPoolIdsGOOGLE(pool, kInvalidSnapshotApiCallHandle,
                                                 Boxed<VkDevice>(device), descriptorPool,
                                                 pPoolIdCount, pPoolIds);
    }

    VkDescriptorSet getOrAllocateDescriptorSetFromPoolAndId(
        VulkanDispatch* vk, VkDevice device, VkDescriptorPool pool, VkDescriptorSetLayout setLayout,
        uint64_t poolId, uint32_t pendingAlloc, bool* didAlloc) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.getOrAllocateDescriptorSetFromPoolAndIdLocked(
            vk, device, pool, setLayout, poolId, pendingAlloc, didAlloc);
    }

    void commitDescriptorSetUpdates(
        gfxstream::base::BumpPool* pool, VulkanDispatch* vk, VkDevice device,
        uint32_t descriptorPoolCount, const VkDescriptorPool* pDescriptorPools,
        uint32_t descriptorSetCount, const VkDescriptorSetLayout* pDescriptorSetLayouts,
        const uint64_t* pDescriptorSetPoolIds, const uint32_t* pDescriptorSetWhichPool,
        const uint32_t* pDescriptorSetPendingAllocation,
        const uint32_t* pDescriptorWriteStartingIndices, uint32_t pendingDescriptorWriteCount,
        const VkWriteDescriptorSet* pPendingDescriptorWrites,
        bool needToUnboxDescriptorSet = false) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        impl.on_vkQueueCommitDescriptorSetUpdatesGOOGLELocked(
            pool, kInvalidSnapshotApiCallHandle, vk, device, descriptorPoolCount, pDescriptorPools,
            descriptorSetCount, pDescriptorSetLayouts, pDescriptorSetPoolIds,
            pDescriptorSetWhichPool, pDescriptorSetPendingAllocation,
            pDescriptorWriteStartingIndices, pendingDescriptorWriteCount, pPendingDescriptorWrites,
            needToUnboxDescriptorSet);
    }

    void destroyCommandPoolWithExclusiveInfo(
        VkDevice device, VulkanDispatch* deviceDispatch, VkCommandPool commandPool,
        CommandPoolInfo& commandPoolInfo,
        std::unordered_map<VkCommandBuffer, CommandBufferInfo>& commandBufferInfos) {
        impl.destroyCommandPoolWithExclusiveInfo(device, deviceDispatch, commandPool,
                                                 commandPoolInfo, commandBufferInfos);
    }

    // Boxes one object of each device-owned type and registers it in the Impl
    // info maps, as if the guest had created it on `unboxedDevice`.
    CommandBufferCleanupProbe registerDeviceObjectsForCleanupTest(VulkanDispatch* globalVk,
                                                                  VulkanDispatch* deviceVk,
                                                                  VkDevice unboxedDevice) {
        impl.m_vk = globalVk;

        Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, deviceVk);
        VkCommandPool unboxedCmdPool = reinterpret_cast<VkCommandPool>(0xa001'0000ULL);
        Boxed<VkCommandPool> boxedCmdPool =
            new_boxed_non_dispatchable_VkCommandPool(unboxedCmdPool);
        VkCommandBuffer unboxedCmdBuf = reinterpret_cast<VkCommandBuffer>(0xa002'0000ULL);
        Boxed<VkCommandBuffer> boxedCmdBuf = new_boxed_VkCommandBuffer(unboxedCmdBuf, deviceVk);
        EXPECT_NE(nullptr, sBoxedHandleManager.getOrCreateReadStream(
                               boxedCmdBuf, gfxstream::host::FeatureSet{}));
        CommandBufferCleanupProbe probe;
        probe.boxedCmdBuf = boxedCmdBuf;
        probe.cmdBufOrder = ordmaint_VkCommandBuffer(boxedCmdBuf);

        VkBuffer unboxedBuffer = reinterpret_cast<VkBuffer>(0xa003'0000ULL);
        Boxed<VkBuffer> boxedBuffer = new_boxed_non_dispatchable_VkBuffer(unboxedBuffer);
        VkDeviceMemory unboxedMem = reinterpret_cast<VkDeviceMemory>(0xa004'0000ULL);
        Boxed<VkDeviceMemory> boxedMem = new_boxed_non_dispatchable_VkDeviceMemory(unboxedMem);
        VkDescriptorPool unboxedDescPool = reinterpret_cast<VkDescriptorPool>(0xa005'0000ULL);
        Boxed<VkDescriptorPool> boxedDescPool =
            new_boxed_non_dispatchable_VkDescriptorPool(unboxedDescPool);
        VkDescriptorUpdateTemplate unboxedTemplate =
            reinterpret_cast<VkDescriptorUpdateTemplate>(0xa006'0000ULL);
        Boxed<VkDescriptorUpdateTemplate> boxedTemplate =
            new_boxed_non_dispatchable_VkDescriptorUpdateTemplate(unboxedTemplate);
        VkSamplerYcbcrConversion unboxedYcbcr =
            reinterpret_cast<VkSamplerYcbcrConversion>(0xa007'0000ULL);
        Boxed<VkSamplerYcbcrConversion> boxedYcbcr =
            new_boxed_non_dispatchable_VkSamplerYcbcrConversion(unboxedYcbcr);
        VkShaderModule unboxedShader = reinterpret_cast<VkShaderModule>(0xa008'0000ULL);
        Boxed<VkShaderModule> boxedShader = new_boxed_non_dispatchable_VkShaderModule(unboxedShader);
        VkPipeline unboxedPipeline = reinterpret_cast<VkPipeline>(0xa009'0000ULL);
        Boxed<VkPipeline> boxedPipeline = new_boxed_non_dispatchable_VkPipeline(unboxedPipeline);
        VkPipelineCache unboxedCache = reinterpret_cast<VkPipelineCache>(0xa00a'0000ULL);
        Boxed<VkPipelineCache> boxedCache = new_boxed_non_dispatchable_VkPipelineCache(unboxedCache);
        VkPipelineLayout unboxedLayout = reinterpret_cast<VkPipelineLayout>(0xa00b'0000ULL);
        Boxed<VkPipelineLayout> boxedLayout =
            new_boxed_non_dispatchable_VkPipelineLayout(unboxedLayout);
        VkFramebuffer unboxedFb = reinterpret_cast<VkFramebuffer>(0xa00c'0000ULL);
        Boxed<VkFramebuffer> boxedFb = new_boxed_non_dispatchable_VkFramebuffer(unboxedFb);
        VkRenderPass unboxedRp = reinterpret_cast<VkRenderPass>(0xa00d'0000ULL);
        Boxed<VkRenderPass> boxedRp = new_boxed_non_dispatchable_VkRenderPass(unboxedRp);

        {
            std::lock_guard<std::mutex> lock(impl.mMutex);
            DeviceInfo& devInfo = impl.mDeviceInfo[unboxedDevice];
            devInfo.boxed = boxedDevice;
            devInfo.decompPipelines =
                std::make_unique<GpuDecompressionPipelineManager>(deviceVk, unboxedDevice);
            devInfo.deviceOpTracker = std::make_shared<DeviceOpTracker>(unboxedDevice, deviceVk);
            devInfo.externalFencePool =
                std::make_unique<ExternalFencePool<VulkanDispatch>>(deviceVk, unboxedDevice);

            CommandPoolInfo& poolInfo = impl.mCommandPoolInfo[unboxedCmdPool];
            poolInfo.device = unboxedDevice;
            poolInfo.boxed = boxedCmdPool;
            poolInfo.cmdBuffers.insert(unboxedCmdBuf);

            CommandBufferInfo& cmdInfo = impl.mCommandBufferInfo[unboxedCmdBuf];
            cmdInfo.device = unboxedDevice;
            cmdInfo.cmdPool = unboxedCmdPool;
            cmdInfo.boxed = boxedCmdBuf;

            BufferInfo& bufInfo = impl.mBufferInfo[unboxedBuffer];
            bufInfo.device = unboxedDevice;
            bufInfo.boxed = boxedBuffer;

            MemoryInfo& memInfo = impl.mMemoryInfo[unboxedMem];
            memInfo.device = unboxedDevice;
            memInfo.boxed = boxedMem;
            memInfo.directMapped = true;

            DescriptorPoolInfo& descPoolInfo = impl.mDescriptorPoolInfo[unboxedDescPool];
            descPoolInfo.device = unboxedDevice;
            descPoolInfo.boxed = boxedDescPool;

            DescriptorUpdateTemplateInfo& tmplInfo =
                impl.mDescriptorUpdateTemplateInfo[unboxedTemplate];
            tmplInfo.device = unboxedDevice;
            tmplInfo.boxed = boxedTemplate;
            tmplInfo.data.resize(256, 0xab);

            SamplerYcbcrConversionInfo& ycbcrInfo = impl.mSamplerYcbcrConversionInfo[unboxedYcbcr];
            ycbcrInfo.device = unboxedDevice;
            ycbcrInfo.boxed = boxedYcbcr;

            ShaderModuleInfo& shaderInfo = impl.mShaderModuleInfo[unboxedShader];
            shaderInfo.device = unboxedDevice;
            shaderInfo.boxed = boxedShader;

            PipelineInfo& pipeInfo = impl.mPipelineInfo[unboxedPipeline];
            pipeInfo.device = unboxedDevice;
            pipeInfo.boxed = boxedPipeline;

            PipelineCacheInfo& cacheInfo = impl.mPipelineCacheInfo[unboxedCache];
            cacheInfo.device = unboxedDevice;
            cacheInfo.boxed = boxedCache;

            PipelineLayoutInfo& layoutInfo = impl.mPipelineLayoutInfo[unboxedLayout];
            layoutInfo.device = unboxedDevice;
            layoutInfo.boxed = boxedLayout;

            FramebufferInfo& fbInfo = impl.mFramebufferInfo[unboxedFb];
            fbInfo.device = unboxedDevice;
            fbInfo.boxed = boxedFb;

            RenderPassInfo& rpInfo = impl.mRenderPassInfo[unboxedRp];
            rpInfo.device = unboxedDevice;
            rpInfo.boxed = boxedRp;
        }
        return probe;
    }

    // Mirrors process cleanup: extracts the device and every object it owns
    // from the Impl info maps.
    InstanceObjects::DeviceObjects extractDeviceObjectsForCleanupTest(VkDevice unboxedDevice) {
        InstanceObjects::DeviceObjects deviceObjects;
        std::lock_guard<std::mutex> lock(impl.mMutex);
        auto devIt = impl.mDeviceInfo.find(unboxedDevice);
        deviceObjects.device = impl.mDeviceInfo.extract(devIt);
        impl.extractDeviceAndDependenciesLocked(unboxedDevice, deviceObjects);
        return deviceObjects;
    }

    size_t descriptorUpdateTemplateInfoCount() {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mDescriptorUpdateTemplateInfo.size();
    }

    size_t samplerYcbcrConversionInfoCount() {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mSamplerYcbcrConversionInfo.size();
    }

    void destroyDeviceObjects(InstanceObjects::DeviceObjects& deviceObjects) {
        impl.destroyDeviceObjects(deviceObjects);
    }

    // Registers `unboxedInstance` with already boxed physical devices, as if
    // the first vkEnumeratePhysicalDevices call had populated them. Returns
    // the boxed instance handle.
    Boxed<VkInstance> registerInstanceWithPhysicalDevicesForCleanupTest(
        VulkanDispatch* globalVk, VulkanDispatch* instanceVk, VkInstance unboxedInstance,
        const std::vector<VkPhysicalDevice>& unboxedPhysicalDevices,
        std::vector<Boxed<VkPhysicalDevice>> boxedPhysicalDevices) {
        impl.m_vk = globalVk;
        Boxed<VkInstance> boxedInstance = new_boxed_VkInstance(unboxedInstance, instanceVk);

        std::lock_guard<std::mutex> lock(impl.mMutex);
        InstanceInfo& instanceInfo = impl.mInstanceInfo[unboxedInstance];
        instanceInfo.boxed = boxedInstance;
        instanceInfo.boxedPhysicalDevices = std::move(boxedPhysicalDevices);
        for (VkPhysicalDevice unboxedPhysicalDevice : unboxedPhysicalDevices) {
            impl.mPhysdevInfo[unboxedPhysicalDevice].instance = unboxedInstance;
        }
        return boxedInstance;
    }

    VkResult enumeratePhysicalDevices(Boxed<VkInstance> boxedInstance,
                                      uint32_t* pPhysicalDeviceCount,
                                      VkPhysicalDevice* pPhysicalDevices) {
        return impl.on_vkEnumeratePhysicalDevices(nullptr, kInvalidSnapshotApiCallHandle,
                                                  boxedInstance, pPhysicalDeviceCount,
                                                  pPhysicalDevices);
    }

    size_t physicalDeviceInfoCount() {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mPhysdevInfo.size();
    }

    // Mirrors vkDestroyInstanceImpl: extracts the instance and everything it
    // owns from the Impl info maps.
    InstanceObjects extractInstanceObjectsForCleanupTest(VkInstance unboxedInstance) {
        InstanceObjects instanceObjects;
        std::lock_guard<std::mutex> lock(impl.mMutex);
        impl.extractInstanceAndDependenciesLocked(unboxedInstance, instanceObjects);
        return instanceObjects;
    }

    void destroyInstanceObjects(InstanceObjects& instanceObjects) {
        impl.destroyInstanceObjects(instanceObjects);
    }

    void setSnapshotsEnabled(bool enabled) { impl.mSnapshotsEnabled = enabled; }

    VkDevice registerSnapshotImageTestRig(VulkanDispatch* globalVk, VulkanDispatch* instanceVk,
                                          VulkanDispatch* deviceVk, VkInstance unboxedInstance,
                                          VkPhysicalDevice unboxedPhysicalDevice,
                                          VkDevice unboxedDevice, uint32_t apiVersion,
                                          std::vector<std::string> instanceExtensions = {}) {
        impl.m_vk = globalVk;
        Boxed<VkInstance> boxedInstance = new_boxed_VkInstance(unboxedInstance, instanceVk);
        Boxed<VkPhysicalDevice> boxedPhysDev =
            new_boxed_VkPhysicalDevice(unboxedPhysicalDevice, instanceVk);
        Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, deviceVk);

        VkPhysicalDeviceMemoryProperties hostMemProps = {};
        hostMemProps.memoryHeapCount = 1;
        hostMemProps.memoryHeaps[0].size = 64ULL * 1024 * 1024;
        hostMemProps.memoryHeaps[0].flags = VK_MEMORY_HEAP_DEVICE_LOCAL_BIT;
        hostMemProps.memoryTypeCount = 1;
        hostMemProps.memoryTypes[0].heapIndex = 0;
        hostMemProps.memoryTypes[0].propertyFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

        std::lock_guard<std::mutex> lock(impl.mMutex);
        InstanceInfo& instanceInfo = impl.mInstanceInfo[unboxedInstance];
        instanceInfo.apiVersion = apiVersion;
        instanceInfo.enabledExtensionNames = std::move(instanceExtensions);
        instanceInfo.boxed = boxedInstance;
        instanceInfo.boxedPhysicalDevices = {boxedPhysDev};

        PhysicalDeviceInfo& physDevInfo = impl.mPhysdevInfo[unboxedPhysicalDevice];
        physDevInfo.instance = unboxedInstance;
        physDevInfo.props.apiVersion = apiVersion;
        physDevInfo.memoryPropertiesHelper = std::make_unique<EmulatedPhysicalDeviceMemoryProperties>(
            hostMemProps, /*hostColorBufferMemoryTypeIndex=*/0, gfxstream::host::FeatureSet{});

        DeviceInfo& devInfo = impl.mDeviceInfo[unboxedDevice];
        devInfo.physicalDevice = unboxedPhysicalDevice;
        devInfo.boxed = boxedDevice;
        devInfo.maxImageDimension2D = 4096;
        devInfo.decompPipelines =
            std::make_unique<GpuDecompressionPipelineManager>(deviceVk, unboxedDevice);
        devInfo.deviceOpTracker = std::make_shared<DeviceOpTracker>(unboxedDevice, deviceVk);
        devInfo.externalFencePool =
            std::make_unique<ExternalFencePool<VulkanDispatch>>(deviceVk, unboxedDevice);
        return boxedDevice.value();
    }

    VkResult createImage(gfxstream::base::BumpPool* pool, VkDevice boxedDevice,
                         const VkImageCreateInfo* pCreateInfo, VkImage* pImage) {
        return impl.on_vkCreateImage(pool, kInvalidSnapshotApiCallHandle,
                                     Boxed<VkDevice>(boxedDevice), pCreateInfo, nullptr, pImage);
    }

    void setBatchedDescriptorSetUpdateEnabled(bool enabled) {
        impl.mBatchedDescriptorSetUpdateEnabled = enabled;
    }

    VkResult createDescriptorSetLayout(Boxed<VkDevice> boxedDevice,
                                       const VkDescriptorSetLayoutCreateInfo* createInfo,
                                       Boxed<VkDescriptorSetLayout>* outBoxedLayout) {
        VkDescriptorSetLayout rawLayout = VK_NULL_HANDLE;
        VkResult res = impl.on_vkCreateDescriptorSetLayout(
            nullptr, kInvalidSnapshotApiCallHandle, boxedDevice, createInfo, nullptr, &rawLayout);
        *outBoxedLayout = Boxed<VkDescriptorSetLayout>(rawLayout);
        return res;
    }

    void destroyDescriptorSetLayout(Boxed<VkDevice> boxedDevice,
                                    VkDescriptorSetLayout unboxedLayout) {
        impl.on_vkDestroyDescriptorSetLayout(nullptr, kInvalidSnapshotApiCallHandle, boxedDevice,
                                             unboxedLayout, nullptr);
    }

    VkResult createDescriptorPool(Boxed<VkDevice> boxedDevice,
                                  const VkDescriptorPoolCreateInfo* createInfo,
                                  Boxed<VkDescriptorPool>* outBoxedPool) {
        VkDescriptorPool rawPool = VK_NULL_HANDLE;
        VkResult res = impl.on_vkCreateDescriptorPool(nullptr, kInvalidSnapshotApiCallHandle,
                                                      boxedDevice, createInfo, nullptr, &rawPool);
        *outBoxedPool = Boxed<VkDescriptorPool>(rawPool);
        return res;
    }

    VkResult resetDescriptorPool(Boxed<VkDevice> boxedDevice, VkDescriptorPool unboxedPool) {
        return impl.on_vkResetDescriptorPool(nullptr, kInvalidSnapshotApiCallHandle, boxedDevice,
                                             unboxedPool, 0);
    }

    void destroyDescriptorPool(Boxed<VkDevice> boxedDevice, VkDescriptorPool unboxedPool) {
        impl.on_vkDestroyDescriptorPool(nullptr, kInvalidSnapshotApiCallHandle, boxedDevice,
                                        unboxedPool, nullptr);
    }

    VkResult allocateDescriptorSets(Boxed<VkDevice> boxedDevice,
                                    const VkDescriptorSetAllocateInfo* allocInfo,
                                    VkDescriptorSet* outBoxedSets) {
        return impl.on_vkAllocateDescriptorSets(nullptr, kInvalidSnapshotApiCallHandle, boxedDevice,
                                                allocInfo, outBoxedSets);
    }

    VkResult freeDescriptorSets(Boxed<VkDevice> boxedDevice, VkDescriptorPool unboxedPool,
                                uint32_t count, const VkDescriptorSet* unboxedSets) {
        return impl.on_vkFreeDescriptorSets(nullptr, kInvalidSnapshotApiCallHandle, boxedDevice,
                                            unboxedPool, count, unboxedSets);
    }

    void updateDescriptorSets(gfxstream::base::BumpPool* pool, Boxed<VkDevice> boxedDevice,
                              uint32_t writeCount, const VkWriteDescriptorSet* writes,
                              uint32_t copyCount, const VkCopyDescriptorSet* copies) {
        impl.on_vkUpdateDescriptorSets(pool, kInvalidSnapshotApiCallHandle, boxedDevice, writeCount,
                                       writes, copyCount, copies);
    }

    void registerPreallocatedPoolWithState(VkDevice unboxedDevice, VkDescriptorPool unboxedPool,
                                           Boxed<VkDescriptorPool> boxedPool, uint32_t maxSets,
                                           VkDescriptorType type, uint32_t descriptorCount,
                                           std::vector<Boxed<VkDescriptorSet>> preallocatedIds) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        DescriptorPoolInfo info = {};
        info.device = unboxedDevice;
        info.boxed = boxedPool;
        info.maxSets = maxSets;
        info.usedSets = 0;
        info.pools.push_back({type, descriptorCount, 0});
        info.preallocatedBoxedSets = std::move(preallocatedIds);
        impl.mDescriptorPoolInfo[unboxedPool] = std::move(info);
    }

    uint32_t descriptorPoolUsedSets(VkDescriptorPool unboxedPool) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mDescriptorPoolInfo.at(unboxedPool).usedSets;
    }

    uint32_t descriptorPoolUsedCount(VkDescriptorPool unboxedPool, size_t poolIdx = 0) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mDescriptorPoolInfo.at(unboxedPool).pools.at(poolIdx).used;
    }

    size_t sparseBindingWriteCount(VkDescriptorSet unboxedSet, uint32_t binding) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mDescriptorSetInfo.at(unboxedSet).allWrites.at(binding).size();
    }

    bool sparseBindingHasImageView(VkDescriptorSet unboxedSet, uint32_t binding, uint32_t elem,
                                   VkImageView expectedView) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        const auto& map = impl.mDescriptorSetInfo.at(unboxedSet).allWrites.at(binding);
        auto it = map.find(elem);
        return it != map.end() &&
               it->second.writeType == DescriptorSetInfo::DescriptorWriteType::ImageInfo &&
               it->second.imageInfo.imageView == expectedView;
    }

    void setGuestVulkanOnly(bool enabled) { impl.mGuestVulkanOnly = enabled; }

    void registerCommandBuffer(VkCommandBuffer unboxedCmdBuf, Boxed<VkCommandBuffer> boxedCmdBuf) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        CommandBufferInfo& cmdInfo = impl.mCommandBufferInfo[unboxedCmdBuf];
        cmdInfo.boxed = boxedCmdBuf;
    }

    void cmdBindDescriptorSets(Boxed<VkCommandBuffer> boxedCmdBuf,
                               VkPipelineBindPoint pipelineBindPoint, VkPipelineLayout layout,
                               uint32_t firstSet, uint32_t descriptorSetCount,
                               const VkDescriptorSet* pDescriptorSets, uint32_t dynamicOffsetCount,
                               const uint32_t* pDynamicOffsets) {
        impl.on_vkCmdBindDescriptorSets(nullptr, kInvalidSnapshotApiCallHandle, boxedCmdBuf,
                                        pipelineBindPoint, layout, firstSet, descriptorSetCount,
                                        pDescriptorSets, dynamicOffsetCount, pDynamicOffsets);
    }

    CommandBufferInfo commandBufferInfo(VkCommandBuffer unboxedCmdBuf) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mCommandBufferInfo.at(unboxedCmdBuf);
    }

    bool needsShadowImageBindForTest(VulkanDispatch* vk, VkDevice unboxedDevice,
                                     VkImage unboxedImage, HandleType boundColorBuffer) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        MemoryInfo memInfo = {};
        memInfo.device = unboxedDevice;
        memInfo.boundColorBuffer = boundColorBuffer;
        const ImageInfo* imgInfo = gfxstream::base::find(impl.mImageInfo, unboxedImage);
        return impl.needsShadowImageBindLocked(vk, unboxedDevice, &memInfo, unboxedImage, imgInfo);
    }

    void attachCompressInfoForTest(VkDevice unboxedDevice, VkImage unboxedImage) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        ImageInfo& imgInfo = impl.mImageInfo.at(unboxedImage);
        imgInfo.compressInfo = std::make_unique<CompressedImageInfo>(unboxedDevice);
        imgInfo.compressInfo->setOutputImage(unboxedImage);
    }

    void attachAnbInfoForTest(VkImage unboxedImage) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        ImageInfo& imgInfo = impl.mImageInfo.at(unboxedImage);
        imgInfo.anbInfo = std::unique_ptr<AndroidNativeBufferInfo>(new AndroidNativeBufferInfo());
    }

    bool performShadowImageBindForTest(VulkanDispatch* vk, VkDevice unboxedDevice,
                                       VkDeviceMemory unboxedMemory, uint32_t memoryIndex,
                                       VkDeviceSize memorySize, VkImage* unboxedImage,
                                       VkDeviceSize memoryOffset = 0) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        DeviceInfo* devInfo = gfxstream::base::find(impl.mDeviceInfo, unboxedDevice);
        MemoryInfo memInfo = {};
        memInfo.device = unboxedDevice;
        memInfo.memoryIndex = memoryIndex;
        memInfo.size = memorySize;
        ImageInfo* imgInfo = gfxstream::base::find(impl.mImageInfo, *unboxedImage);
        return impl.performShadowImageBindLocked(vk, unboxedDevice, devInfo, &memInfo, unboxedImage,
                                                 &imgInfo, unboxedMemory, memoryOffset);
    }

    VkImageTiling imageTiling(VkImage unboxedImage) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mImageInfo.at(unboxedImage).imageCreateInfoShallow.tiling;
    }

    VkImageUsageFlags imageUsage(VkImage unboxedImage) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mImageInfo.at(unboxedImage).imageCreateInfoShallow.usage;
    }

    bool isShadowedImage(VkImage unboxedImage) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return std::holds_alternative<ImageInfo::ShadowedImageMemory>(
            impl.mImageInfo.at(unboxedImage).memoryState);
    }

    void setupShadowImageBarrierScenarioForTest(VkDevice unboxedDevice,
                                                VkCommandBuffer unboxedCmdBuf, VkImage optimalImage,
                                                VkImage linearImage, VkDeviceMemory linearMem,
                                                VkDeviceMemory optimalMem,
                                                bool markRenderedInCmdBuffer,
                                                VkImageLayout preBarrierLayout =
                                                    VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        DeviceInfo& devInfo = impl.mDeviceInfo[unboxedDevice];
        devInfo.emulateTextureEtc2 = false;
        devInfo.emulateTextureAstc = false;

        ImageInfo& imgInfo = impl.mImageInfo[optimalImage];
        imgInfo.device = unboxedDevice;
        imgInfo.imageCreateInfoShallow.extent = {64, 64, 1};
        imgInfo.layout =
            markRenderedInCmdBuffer ? preBarrierLayout : VK_IMAGE_LAYOUT_UNDEFINED;
        imgInfo.memoryState = ImageInfo::ShadowedImageMemory{
            .linearImage = linearImage,
            .linearImageMemory = linearMem,
            .linearImageLayout = VK_IMAGE_LAYOUT_PREINITIALIZED,
            .optimalImage = optimalImage,
            .optimalImageMemory = optimalMem,
        };

        CommandBufferInfo& cmdInfo = impl.mCommandBufferInfo[unboxedCmdBuf];
        cmdInfo = {};
        cmdInfo.device = unboxedDevice;
        if (markRenderedInCmdBuffer) {
            cmdInfo.renderedShadowImages.insert(optimalImage);
            cmdInfo.imageLayouts[optimalImage] = preBarrierLayout;
        }
    }

    void cmdPipelineBarrierForTest(Boxed<VkCommandBuffer> boxedCmdBuf,
                                   VkImageMemoryBarrier* barrier) {
        gfxstream::base::BumpPool pool;
        impl.on_vkCmdPipelineBarrier(&pool, kInvalidSnapshotApiCallHandle, boxedCmdBuf,
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0,
                                     nullptr, 1, barrier);
    }

    void cmdPipelineBarrier2ForTest(Boxed<VkCommandBuffer> boxedCmdBuf,
                                    VkImageMemoryBarrier2* barrier2) {
        gfxstream::base::BumpPool pool;
        VkDependencyInfo depInfo = {
            .sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            .pNext = nullptr,
            .dependencyFlags = 0,
            .memoryBarrierCount = 0,
            .pMemoryBarriers = nullptr,
            .bufferMemoryBarrierCount = 0,
            .pBufferMemoryBarriers = nullptr,
            .imageMemoryBarrierCount = 1,
            .pImageMemoryBarriers = barrier2,
        };
        impl.on_vkCmdPipelineBarrier2(&pool, kInvalidSnapshotApiCallHandle, boxedCmdBuf, &depInfo);
    }

    bool isImageMarkedRenderedInCmdBuffer(VkCommandBuffer unboxedCmdBuf, VkImage optimalImage) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        const auto& set = impl.mCommandBufferInfo.at(unboxedCmdBuf).renderedShadowImages;
        return set.find(optimalImage) != set.end();
    }

    void registerMappedMemoryForTest(VkDeviceMemory unboxedMemory, void* hostPtr,
                                     VkDeviceSize size) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        MemoryInfo info = {};
        info.ptr = hostPtr;
        info.size = size;
        impl.mMemoryInfo[unboxedMemory] = std::move(info);
    }

    void setGlDirectMemEnabledForTest(bool enabled) {
        impl.mTestFeatures.GlDirectMem.setEnabled(enabled);
    }

    void setUseOldMemoryCleanupPathForTest(bool enabled) {
        impl.mUseOldMemoryCleanupPath = enabled;
    }

    void* memoryPageAlignedHva(VkDeviceMemory unboxedMemory) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mMemoryInfo.at(unboxedMemory).pageAlignedHva;
    }

    VkResult mapMemoryForTest(Boxed<VkDevice> boxedDevice, VkDeviceMemory unboxedMemory,
                              VkDeviceSize offset, VkDeviceSize size, VkMemoryMapFlags flags,
                              void** ppData) {
        gfxstream::base::BumpPool pool;
        return impl.on_vkMapMemory(&pool, kInvalidSnapshotApiCallHandle, boxedDevice, unboxedMemory,
                                   offset, size, flags, ppData);
    }

    VkResult mapMemory2ForTest(Boxed<VkDevice> boxedDevice, const VkMemoryMapInfo* pMemoryMapInfo,
                               void** ppData) {
        gfxstream::base::BumpPool pool;
        return impl.on_vkMapMemory2(&pool, kInvalidSnapshotApiCallHandle, boxedDevice,
                                    pMemoryMapInfo, ppData);
    }

    VkResult mapMemoryIntoAddressSpaceForTest(Boxed<VkDevice> boxedDevice,
                                              VkDeviceMemory unboxedMemory, uint64_t* pAddress) {
        gfxstream::base::BumpPool pool;
        return impl.on_vkMapMemoryIntoAddressSpaceGOOGLE(&pool, kInvalidSnapshotApiCallHandle,
                                                         boxedDevice, unboxedMemory, pAddress);
    }
};

namespace {

class VkDecoderGlobalStateTest : public ::testing::Test {
   protected:
    static void SetUpTestSuite() {
        ASSERT_TRUE(gfxstream::testing::SetupGraphicsTestEnvironment())
            << "Failed to configure graphics test environment";
    }

    void SetUp() override {
        mVk = vkDispatch(!gfxstream::testing::IsGraphicsTestEnvironmentProvidingVulkanDriver());
        ASSERT_NE(mVk, nullptr);

        gfxstream::host::FeatureSet features;
        features.GlDirectMem.setEnabled(true);
        features.VulkanBatchedDescriptorSetUpdate.setEnabled(true);

        gfxstream::base::setEnvironmentVariable("ANDROID_EMU_VK_NO_CLEANUP", "1");
        mVkEmu = VkEmulation::create(mVk, {}, features);
        ASSERT_NE(mVkEmu, nullptr);

        VkDecoderGlobalState::initialize(mVkEmu.get());
        mState = VkDecoderGlobalState::get();
        ASSERT_NE(mState, nullptr);

        mThreadInfo = std::make_unique<RenderThreadInfoVk>();
        mThreadInfo->ctx_id = 1;
    }

    void TearDown() override {
        if (mBoxedDevice != VK_NULL_HANDLE) {
            mState->on_vkDestroyDevice(&mPool, kInvalidSnapshotApiCallHandle, mBoxedDevice, nullptr);
            mBoxedDevice = VK_NULL_HANDLE;
        }
        if (mBoxedInstance != VK_NULL_HANDLE) {
            mState->on_vkDestroyInstance(&mPool, kInvalidSnapshotApiCallHandle, mBoxedInstance,
                                         nullptr);
            mBoxedInstance = VK_NULL_HANDLE;
        }
        mThreadInfo.reset();
        VkDecoderGlobalState::reset();
        mVkEmu.reset();
    }

    void createInstanceAndDevice() {
        const VkApplicationInfo appInfo = {
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "VkDecoderGlobalStateTest",
            .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
            .pEngineName = "gfxstream",
            .engineVersion = VK_MAKE_VERSION(1, 0, 0),
            .apiVersion = VK_API_VERSION_1_1,
        };
        const VkInstanceCreateInfo instanceCi = {
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pApplicationInfo = &appInfo,
        };
        ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateInstance(&mPool, kInvalidSnapshotApiCallHandle,
                                                          &instanceCi, nullptr, &mBoxedInstance));
        ASSERT_NE(VK_NULL_HANDLE, mBoxedInstance);

        uint32_t physDevCount = 0;
        ASSERT_EQ(VK_SUCCESS,
                  mState->on_vkEnumeratePhysicalDevices(&mPool, kInvalidSnapshotApiCallHandle,
                                                        mBoxedInstance, &physDevCount, nullptr));
        ASSERT_GT(physDevCount, 0u);
        std::vector<VkPhysicalDevice> physDevs(physDevCount, VK_NULL_HANDLE);
        ASSERT_EQ(VK_SUCCESS, mState->on_vkEnumeratePhysicalDevices(
                                  &mPool, kInvalidSnapshotApiCallHandle, mBoxedInstance,
                                  &physDevCount, physDevs.data()));
        mBoxedPhysDev = physDevs[0];
        ASSERT_NE(VK_NULL_HANDLE, mBoxedPhysDev);

        VkPhysicalDeviceSamplerYcbcrConversionFeatures ycbcrFeatures = {
            .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES,
            .samplerYcbcrConversion = VK_TRUE,
        };
        const float queuePriority = 1.0f;
        const VkDeviceQueueCreateInfo queueCi = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = 0,
            .queueCount = 1,
            .pQueuePriorities = &queuePriority,
        };
        const VkDeviceCreateInfo deviceCi = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .pNext = &ycbcrFeatures,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &queueCi,
        };
        ASSERT_EQ(VK_SUCCESS,
                  mState->on_vkCreateDevice(&mPool, kInvalidSnapshotApiCallHandle, mBoxedPhysDev,
                                            &deviceCi, nullptr, &mBoxedDevice));
        ASSERT_NE(VK_NULL_HANDLE, mBoxedDevice);

        mState->on_vkGetDeviceQueue(&mPool, kInvalidSnapshotApiCallHandle, mBoxedDevice, 0, 0,
                                    &mBoxedQueue);
        ASSERT_NE(VK_NULL_HANDLE, mBoxedQueue);
    }

    VkDescriptorPool createDescriptorPool(uint32_t maxSets) {
        const VkDescriptorPoolSize poolSize = {
            .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = maxSets,
        };
        const VkDescriptorPoolCreateInfo poolCi = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets = maxSets,
            .poolSizeCount = 1,
            .pPoolSizes = &poolSize,
        };
        VkDescriptorPool boxedPool = VK_NULL_HANDLE;
        EXPECT_EQ(VK_SUCCESS,
                  mState->on_vkCreateDescriptorPool(&mPool, kInvalidSnapshotApiCallHandle,
                                                    mBoxedDevice, &poolCi, nullptr, &boxedPool));
        return boxedPool;
    }

    VkDescriptorSetLayout createDescriptorSetLayout() {
        const VkDescriptorSetLayoutBinding binding = {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
        const VkDescriptorSetLayoutCreateInfo layoutCi = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1,
            .pBindings = &binding,
        };
        VkDescriptorSetLayout boxedLayout = VK_NULL_HANDLE;
        EXPECT_EQ(VK_SUCCESS, mState->on_vkCreateDescriptorSetLayout(
                                  &mPool, kInvalidSnapshotApiCallHandle, mBoxedDevice, &layoutCi,
                                  nullptr, &boxedLayout));
        return boxedLayout;
    }

    VulkanDispatch* mVk = nullptr;
    std::unique_ptr<VkEmulation> mVkEmu;
    VkDecoderGlobalState* mState = nullptr;
    std::unique_ptr<RenderThreadInfoVk> mThreadInfo;
    gfxstream::base::BumpPool mPool;
    VkInstance mBoxedInstance = VK_NULL_HANDLE;
    VkPhysicalDevice mBoxedPhysDev = VK_NULL_HANDLE;
    VkDevice mBoxedDevice = VK_NULL_HANDLE;
    VkQueue mBoxedQueue = VK_NULL_HANDLE;
};

TEST(VkDecoderGlobalStateDescriptorSetPoolIdTest, BogusPoolIdReturnsNullWithoutCrash) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    VkDevice device = reinterpret_cast<VkDevice>(0x1111'0000);
    VkDescriptorPool pool = reinterpret_cast<VkDescriptorPool>(0x2222'0000);
    VkDescriptorSetLayout setLayout = reinterpret_cast<VkDescriptorSetLayout>(0x3333'0000);

    peer.registerDescriptorPool(pool);

    bool didAlloc = true;
    constexpr uint64_t kBogusPoolId = 0xdeadbeef'cafebabeULL;
    EXPECT_FALSE(sBoxedHandleManager.isLive(Boxed<VkDescriptorSet>::fromRaw(kBogusPoolId)));

    VkDescriptorSet result = peer.getOrAllocateDescriptorSetFromPoolAndId(
        &vk, device, pool, setLayout, kBogusPoolId, /*pendingAlloc=*/1, &didAlloc);
    EXPECT_EQ(VK_NULL_HANDLE, result);
    EXPECT_FALSE(didAlloc);

    gfxstream::base::BumpPool bumpPool;
    uint32_t whichPool = 0;
    uint32_t pendingAlloc = 1;
    uint32_t writeStartIndex = 0;
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
    };
    peer.commitDescriptorSetUpdates(
        &bumpPool, &vk, device,
        /*descriptorPoolCount=*/1, &pool,
        /*descriptorSetCount=*/1, &setLayout, &kBogusPoolId, &whichPool, &pendingAlloc,
        &writeStartIndex, /*pendingDescriptorWriteCount=*/1, &write);
}

TEST(VkDecoderGlobalStateDescriptorSetPoolIdTest, UnallocatedAndAllocatedPoolIdHandling) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    VkDevice device = reinterpret_cast<VkDevice>(0x1111'0000);
    VkDescriptorPool pool = reinterpret_cast<VkDescriptorPool>(0x2222'0000);
    VkDescriptorSetLayout setLayout = reinterpret_cast<VkDescriptorSetLayout>(0x3333'0000);
    VkDescriptorSet expectedSet = reinterpret_cast<VkDescriptorSet>(0x4444'0000);

    peer.registerDescriptorPool(pool);

    Boxed<VkDescriptorSet> boxedNullSet = new_boxed_non_dispatchable_VkDescriptorSet(VK_NULL_HANDLE);
    uint64_t nullPoolId = boxedNullSet.toRaw();
    bool didAlloc = true;
    EXPECT_EQ(VK_NULL_HANDLE,
              peer.getOrAllocateDescriptorSetFromPoolAndId(
                  &vk, device, pool, setLayout, nullPoolId, /*pendingAlloc=*/0, &didAlloc));
    EXPECT_FALSE(didAlloc);
    delete_VkDescriptorSet(boxedNullSet);

    Boxed<VkDescriptorSet> boxedValidSet = new_boxed_non_dispatchable_VkDescriptorSet(expectedSet);
    uint64_t validPoolId = boxedValidSet.toRaw();
    didAlloc = true;
    EXPECT_EQ(expectedSet,
              peer.getOrAllocateDescriptorSetFromPoolAndId(
                  &vk, device, pool, setLayout, validPoolId, /*pendingAlloc=*/0, &didAlloc));
    EXPECT_FALSE(didAlloc);
    delete_VkDescriptorSet(boxedValidSet);
}

TEST(VkDecoderGlobalStateDescriptorSetPoolIdTest, CollectDescriptorPoolIdsClampsCount) {
    VkDecoderGlobalStateTestPeer peer;
    gfxstream::base::BumpPool bumpPool;
    VkDevice device = reinterpret_cast<VkDevice>(0x1111'0000);
    VkDescriptorPool pool = reinterpret_cast<VkDescriptorPool>(0x2222'0000);

    peer.registerDescriptorPool(pool, {Boxed<VkDescriptorSet>::fromRaw(101),
                                       Boxed<VkDescriptorSet>::fromRaw(102),
                                       Boxed<VkDescriptorSet>::fromRaw(103),
                                       Boxed<VkDescriptorSet>::fromRaw(104)});

    uint32_t count = 0;
    peer.collectDescriptorPoolIds(&bumpPool, device, pool, &count, nullptr);
    EXPECT_EQ(4u, count);

    uint64_t outIds[4] = {0, 0, 0, 0};
    count = 1;
    peer.collectDescriptorPoolIds(&bumpPool, device, pool, &count, outIds);
    EXPECT_EQ(1u, count);
    EXPECT_EQ(101u, outIds[0]);
    EXPECT_EQ(0u, outIds[1]);

    count = 10;
    peer.collectDescriptorPoolIds(&bumpPool, device, pool, &count, outIds);
    EXPECT_EQ(4u, count);
    EXPECT_EQ(101u, outIds[0]);
    EXPECT_EQ(102u, outIds[1]);
    EXPECT_EQ(103u, outIds[2]);
    EXPECT_EQ(104u, outIds[3]);
}

TEST(VkDecoderGlobalStateBoxedHandleTest, OrderMaintenanceInfoOutlivesDeletedHandle) {
    Boxed<VkCommandBuffer> boxed =
        new_boxed_VkCommandBuffer(reinterpret_cast<VkCommandBuffer>(0x5555'0000), nullptr);
    std::shared_ptr<OrderMaintenanceInfo> order = ordmaint_VkCommandBuffer(boxed);
    ASSERT_NE(nullptr, order);
    EXPECT_EQ(order, ordmaint_VkCommandBuffer(boxed));

    delete_VkCommandBuffer(boxed);
    EXPECT_EQ(nullptr, ordmaint_VkCommandBuffer(boxed));
    EXPECT_EQ(1, order.use_count());
}

TEST(VkDecoderGlobalStateBoxedHandleTest, ConcurrentOrderMaintenanceInfoLookupAndDelete) {
    constexpr int kIterations = 20000;
    std::atomic<uint64_t> currentHandle{0};
    std::atomic<bool> done{false};

    std::thread reader([&]() {
        while (!done.load(std::memory_order_acquire)) {
            Boxed<VkCommandBuffer> boxed =
                Boxed<VkCommandBuffer>::fromRaw(currentHandle.load(std::memory_order_acquire));
            std::shared_ptr<OrderMaintenanceInfo> order = ordmaint_VkCommandBuffer(boxed);
            if (order) {
                EXPECT_EQ(0u, __atomic_load_n(&order->sequenceNumber, __ATOMIC_ACQUIRE));
            }
        }
    });

    for (int i = 0; i < kIterations; ++i) {
        Boxed<VkCommandBuffer> boxed =
            new_boxed_VkCommandBuffer(reinterpret_cast<VkCommandBuffer>(0x5555'0000), nullptr);
        currentHandle.store(boxed.toRaw(), std::memory_order_release);
        delete_VkCommandBuffer(boxed);
    }

    done.store(true, std::memory_order_release);
    reader.join();
}

// Regression test for b/573373414: the host driver can hand out the same unboxed handle value
// for a new object right after the previous object was destroyed, and the new boxed handle may be
// registered before the old boxed handle is removed. Removing the old boxed handle must not drop
// the reverse mapping owned by the new boxed handle, otherwise unboxed_to_boxed_* lookups fail
// and (among other things) snapshot dependency tracking for dedicated allocations breaks.
TEST(BoxedHandleManagerReverseMapTest, RemoveOldBoxedHandleKeepsReusedUnboxedMapping) {
    VkImage underlying = reinterpret_cast<VkImage>(0x5555'0000);

    Boxed<VkImage> boxedOld = new_boxed_non_dispatchable_VkImage(underlying);
    ASSERT_NE(Boxed<VkImage>(), boxedOld);
    EXPECT_EQ(boxedOld, unboxed_to_boxed_non_dispatchable_VkImage(underlying));

    // Host destroys the old image and immediately reuses the handle value for a new image, whose
    // boxed handle gets registered before the old boxed handle is deleted.
    Boxed<VkImage> boxedNew = new_boxed_non_dispatchable_VkImage(underlying);
    ASSERT_NE(Boxed<VkImage>(), boxedNew);
    ASSERT_NE(boxedOld, boxedNew);
    EXPECT_EQ(boxedNew, unboxed_to_boxed_non_dispatchable_VkImage(underlying));

    delete_VkImage(boxedOld);
    EXPECT_FALSE(sBoxedHandleManager.isLive(boxedOld));
    // The new boxed handle must still be reachable from the (reused) unboxed handle.
    EXPECT_EQ(boxedNew, unboxed_to_boxed_non_dispatchable_VkImage(underlying));

    delete_VkImage(boxedNew);
    EXPECT_EQ(Boxed<VkImage>(), unboxed_to_boxed_non_dispatchable_VkImage(underlying));
}

TEST(BoxedHandleManagerReverseMapTest, UpdateOldUnboxedDoesNotDropReusedMapping) {
    VkImage underlyingA = reinterpret_cast<VkImage>(0x6666'0000);
    VkImage underlyingB = reinterpret_cast<VkImage>(0x7777'0000);

    Boxed<VkImage> boxed1 = new_boxed_non_dispatchable_VkImage(underlyingA);
    // Another boxed handle takes over underlyingA (reuse) before boxed1 is re-pointed.
    Boxed<VkImage> boxed2 = new_boxed_non_dispatchable_VkImage(underlyingA);
    EXPECT_EQ(boxed2, unboxed_to_boxed_non_dispatchable_VkImage(underlyingA));

    set_boxed_non_dispatchable_VkImage(boxed1, underlyingB);
    EXPECT_EQ(boxed1, unboxed_to_boxed_non_dispatchable_VkImage(underlyingB));
    // boxed2's mapping for underlyingA must survive boxed1's update.
    EXPECT_EQ(boxed2, unboxed_to_boxed_non_dispatchable_VkImage(underlyingA));

    delete_VkImage(boxed1);
    delete_VkImage(boxed2);
    EXPECT_EQ(Boxed<VkImage>(), unboxed_to_boxed_non_dispatchable_VkImage(underlyingA));
    EXPECT_EQ(Boxed<VkImage>(), unboxed_to_boxed_non_dispatchable_VkImage(underlyingB));
}

TEST(BoxedHandleManagerReverseMapTest, NullUnboxedHandleIsNeverReverseMapped) {
    // Boxing VK_NULL_HANDLE must not register key 0 in the reverse map: it could never be erased
    // (eraseReverseMappingLocked skips 0) and would make lookups of VK_NULL_HANDLE return a
    // stale boxed handle.
    Boxed<VkImage> boxedNull = new_boxed_non_dispatchable_VkImage(VK_NULL_HANDLE);
    ASSERT_NE(Boxed<VkImage>(), boxedNull);
    EXPECT_EQ(Boxed<VkImage>(), unboxed_to_boxed_non_dispatchable_VkImage(VK_NULL_HANDLE));

    VkImage underlying = reinterpret_cast<VkImage>(0x9999'0000);
    set_boxed_non_dispatchable_VkImage(boxedNull, underlying);
    EXPECT_EQ(boxedNull, unboxed_to_boxed_non_dispatchable_VkImage(underlying));
    set_boxed_non_dispatchable_VkImage(boxedNull, VK_NULL_HANDLE);
    EXPECT_EQ(Boxed<VkImage>(), unboxed_to_boxed_non_dispatchable_VkImage(underlying));
    EXPECT_EQ(Boxed<VkImage>(), unboxed_to_boxed_non_dispatchable_VkImage(VK_NULL_HANDLE));

    delete_VkImage(boxedNull);
    EXPECT_EQ(Boxed<VkImage>(), unboxed_to_boxed_non_dispatchable_VkImage(VK_NULL_HANDLE));
}

TEST(BoxedHandleManagerReverseMapTest, DelayedRemoveClearsReverseMapping) {
    VkDevice device = reinterpret_cast<VkDevice>(0x1111'0000);
    VkSampler underlying = reinterpret_cast<VkSampler>(0x8888'0000);

    Boxed<VkSampler> boxed = new_boxed_non_dispatchable_VkSampler(underlying);
    EXPECT_EQ(boxed, unboxed_to_boxed_non_dispatchable_VkSampler(underlying));

    delayed_delete_VkSampler(boxed, device, nullptr);
    // Still alive until the delayed removes for the device are processed.
    EXPECT_EQ(boxed, unboxed_to_boxed_non_dispatchable_VkSampler(underlying));

    sBoxedHandleManager.processDelayedRemoves(device);
    EXPECT_FALSE(sBoxedHandleManager.isLive(boxed));
    EXPECT_EQ(Boxed<VkSampler>(), unboxed_to_boxed_non_dispatchable_VkSampler(underlying));
}

TEST(BoxedHandleTypeTagValidationTest, RejectsCrossTypeLookupUpdateAndDelete) {
    VkDevice device = reinterpret_cast<VkDevice>(0x1234'0000ULL);
    VkBuffer unboxedBuffer = reinterpret_cast<VkBuffer>(0x4444'1111ULL);
    Boxed<VkBuffer> boxedBuffer = new_boxed(unboxedBuffer);
    ASSERT_TRUE(static_cast<bool>(boxedBuffer));

    // Reinterpret a live VkBuffer's raw handle bits as VkImage (simulating a cross-type handle
    // arriving on the wire via fromRaw).
    Boxed<VkImage> wrongTypeImage = Boxed<VkImage>::fromRaw(boxedBuffer.toRaw());
    EXPECT_FALSE(sBoxedHandleManager.isLive(wrongTypeImage));
    EXPECT_EQ(VK_NULL_HANDLE, try_unbox(wrongTypeImage));
    EXPECT_EQ(Boxed<VkImage>(),
              unboxed_to_boxed(reinterpret_cast<VkImage>(unboxedBuffer)));

    // Cross-type update, delete, and delayed delete must not corrupt or remove the live VkBuffer.
    set_boxed(wrongTypeImage, reinterpret_cast<VkImage>(0x9999'1111ULL));
    EXPECT_EQ(unboxedBuffer, unbox(boxedBuffer));

    delete_boxed(wrongTypeImage);
    EXPECT_EQ(unboxedBuffer, unbox(boxedBuffer));

    bool delayedCbCalled = false;
    delayed_delete_boxed(wrongTypeImage, device, [&]() { delayedCbCalled = true; });
    sBoxedHandleManager.processDelayedRemoves(device);
    EXPECT_FALSE(delayedCbCalled);
    EXPECT_EQ(unboxedBuffer, unbox(boxedBuffer));

    // Dispatchable cross-type lookup, dispatch, and ordmaint must also be rejected.
    VulkanDispatch cmdVk = {};
    VkCommandBuffer unboxedCmd = reinterpret_cast<VkCommandBuffer>(0x4444'2222ULL);
    Boxed<VkCommandBuffer> boxedCmd = new_boxed(unboxedCmd, &cmdVk);
    Boxed<VkQueue> wrongTypeQueue = Boxed<VkQueue>::fromRaw(boxedCmd.toRaw());
    EXPECT_FALSE(sBoxedHandleManager.isLive(wrongTypeQueue));
    EXPECT_EQ(nullptr, sBoxedHandleManager.getDispatch(wrongTypeQueue));
    EXPECT_EQ(VK_NULL_HANDLE, try_unbox(wrongTypeQueue));
    EXPECT_EQ(nullptr, ordmaint(wrongTypeQueue));
    delete_boxed(wrongTypeQueue);
    EXPECT_EQ(unboxedCmd, unbox(boxedCmd));
    EXPECT_EQ(&cmdVk, dispatch(boxedCmd));
    EXPECT_NE(nullptr, ordmaint(boxedCmd));

    delete_boxed(boxedCmd);
    delete_boxed(boxedBuffer);
}

TEST(BoxedHandleTypeTagValidationTest, RejectsForgedTypeTagOnLiveSlot) {
    VkBuffer unboxedBuffer = reinterpret_cast<VkBuffer>(0x4444'3333ULL);
    Boxed<VkBuffer> boxedBuffer = new_boxed(unboxedBuffer);
    ASSERT_TRUE(static_cast<bool>(boxedBuffer));

    // Forge a handle with Tag_VkImage in the upper 16 bits pointing at boxedBuffer's live slot.
    const uint64_t forgedRaw =
        BoxedHandleManager::Store::EM::withType(boxedBuffer.toRaw(), Tag_VkImage);
    Boxed<VkImage> forgedImage = Boxed<VkImage>::fromRaw(forgedRaw);

    EXPECT_FALSE(sBoxedHandleManager.isLive(forgedImage));
    EXPECT_EQ(VK_NULL_HANDLE, try_unbox(forgedImage));

    set_boxed(forgedImage, reinterpret_cast<VkImage>(0x9999'3333ULL));
    EXPECT_EQ(unboxedBuffer, unbox(boxedBuffer));

    VkDevice device = reinterpret_cast<VkDevice>(0x1234'3333ULL);
    bool forgedLinearDelayedCalled = false;
    delayed_delete_boxed(forgedImage, device, [&]() { forgedLinearDelayedCalled = true; });
    sBoxedHandleManager.processDelayedRemoves(device);
    EXPECT_FALSE(forgedLinearDelayedCalled);

    delete_boxed(forgedImage);
    EXPECT_EQ(unboxedBuffer, unbox(boxedBuffer));

    // If a live handle is queued for delayed delete and then deleted directly before
    // processDelayedRemoves runs, processDelayedRemoves must re-check liveness and skip the
    // callback.
    bool alreadyDeletedDelayedCalled = false;
    delayed_delete_boxed(boxedBuffer, device, [&]() { alreadyDeletedDelayedCalled = true; });
    delete_boxed(boxedBuffer);
    sBoxedHandleManager.processDelayedRemoves(device);
    EXPECT_FALSE(alreadyDeletedDelayedCalled);

    // Dead handle passed to delayed_delete_boxed must also not run the callback.
    bool deadDelayedCalled = false;
    delayed_delete_boxed(boxedBuffer, device, [&]() { deadDelayedCalled = true; });
    sBoxedHandleManager.processDelayedRemoves(device);
    EXPECT_FALSE(deadDelayedCalled);

    // Overflow-map slot (index >= 16000) where HybridEntityManager::mMap keys only on index_u64,
    // exercising BoxedHandleInfo::tag checks directly.
    const uint64_t overflowBufferRaw =
        BoxedHandleManager::Store::EM::makeHandle(16000, /*generation=*/1, Tag_VkBuffer);
    sBoxedHandleManager.replayHandles({overflowBufferRaw});
    VkBuffer overflowUnboxedBuffer = reinterpret_cast<VkBuffer>(0x4444'3334ULL);
    Boxed<VkBuffer> overflowBoxedBuffer = new_boxed(overflowUnboxedBuffer);
    ASSERT_EQ(overflowBufferRaw, overflowBoxedBuffer.toRaw());

    const uint64_t forgedOverflowRaw =
        BoxedHandleManager::Store::EM::withType(overflowBoxedBuffer.toRaw(), Tag_VkImage);
    Boxed<VkImage> forgedOverflowImage = Boxed<VkImage>::fromRaw(forgedOverflowRaw);
    const Boxed<VkQueue> forgedOverflowQueue = Boxed<VkQueue>::fromRaw(
        BoxedHandleManager::Store::EM::withType(overflowBoxedBuffer.toRaw(), Tag_VkQueue));

    EXPECT_FALSE(sBoxedHandleManager.isLive(forgedOverflowImage));
    EXPECT_EQ(VK_NULL_HANDLE, try_unbox(forgedOverflowImage));
    EXPECT_EQ(nullptr, sBoxedHandleManager.getDispatch(forgedOverflowQueue));
    EXPECT_EQ(nullptr, ordmaint(forgedOverflowQueue));

    set_boxed(forgedOverflowImage, reinterpret_cast<VkImage>(0x9999'3334ULL));
    EXPECT_EQ(overflowUnboxedBuffer, unbox(overflowBoxedBuffer));

    bool forgedOverflowDelayedCalled = false;
    delayed_delete_boxed(forgedOverflowImage, device,
                         [&]() { forgedOverflowDelayedCalled = true; });
    sBoxedHandleManager.processDelayedRemoves(device);
    EXPECT_FALSE(forgedOverflowDelayedCalled);

    delete_boxed(forgedOverflowImage);
    EXPECT_EQ(overflowUnboxedBuffer, unbox(overflowBoxedBuffer));

    delete_boxed(overflowBoxedBuffer);
    EXPECT_FALSE(sBoxedHandleManager.isLive(overflowBoxedBuffer));
    EXPECT_EQ(VK_NULL_HANDLE, try_unbox(overflowBoxedBuffer));
}

TEST(BoxedHandleTypeTagValidationTest, ConcurrentLookupUpdateAndDeleteLinearAndOverflow) {
    for (bool useOverflowSlot : {false, true}) {
        constexpr int kIterations = 2000;
        constexpr int kReaderCount = 2;
        std::atomic<bool> start{false};
        std::atomic<bool> done{false};
        std::atomic<uint64_t> publishedRaw{0};

        std::vector<std::thread> readers;
        readers.reserve(kReaderCount);
        for (int r = 0; r < kReaderCount; ++r) {
            readers.emplace_back([&]() {
                while (!start.load(std::memory_order_acquire)) {
                }
                while (!done.load(std::memory_order_acquire)) {
                    const uint64_t raw = publishedRaw.load(std::memory_order_acquire);
                    if (!raw) continue;
                    const Boxed<VkFence> candidate = Boxed<VkFence>::fromRaw(raw);
                    const std::optional<UnboxedHandle> underlying =
                        sBoxedHandleManager.getUnderlying(candidate);
                    if (underlying.has_value()) {
                        const uint64_t val = toRaw(*underlying);
                        EXPECT_TRUE(val == 0x5555'1111ULL || val == 0x5555'2222ULL);
                    }
                    const Boxed<VkImage> forgedImage = Boxed<VkImage>::fromRaw(
                        BoxedHandleManager::Store::EM::withType(raw, Tag_VkImage));
                    EXPECT_FALSE(sBoxedHandleManager.isLive(forgedImage));
                    const Boxed<VkQueue> forgedQueue = Boxed<VkQueue>::fromRaw(
                        BoxedHandleManager::Store::EM::withType(raw, Tag_VkQueue));
                    EXPECT_EQ(nullptr, sBoxedHandleManager.getDispatch(forgedQueue));
                    EXPECT_EQ(nullptr, sBoxedHandleManager.getOrderMaintenanceInfo(forgedQueue));
                }
            });
        }

        start.store(true, std::memory_order_release);
        for (int i = 0; i < kIterations; ++i) {
            if (useOverflowSlot) {
                const uint64_t replayRaw = BoxedHandleManager::Store::EM::makeHandle(
                    16000 + (i % 4), /*generation=*/1, Tag_VkFence);
                sBoxedHandleManager.replayHandles({replayRaw});
            }
            Boxed<VkFence> boxed = new_boxed(reinterpret_cast<VkFence>(0x5555'1111ULL));
            publishedRaw.store(boxed.toRaw(), std::memory_order_release);
            set_boxed(boxed, reinterpret_cast<VkFence>(0x5555'2222ULL));
            delete_boxed(boxed);
        }

        done.store(true, std::memory_order_release);
        for (auto& reader : readers) {
            reader.join();
        }
    }
}

TEST(BoxedHandleTypeTagValidationTest, ReverseMapSeparatesSameNumericHostHandlesByTypeTag) {
    constexpr uint64_t kSharedHostHandleA = 0x4444'4444ULL;
    constexpr uint64_t kSharedHostHandleB = 0x4444'4445ULL;

    VkFence fenceA = reinterpret_cast<VkFence>(kSharedHostHandleA);
    VkFence fenceB = reinterpret_cast<VkFence>(kSharedHostHandleB);
    VkSemaphore semaphoreA = reinterpret_cast<VkSemaphore>(kSharedHostHandleA);

    Boxed<VkFence> boxedFence = new_boxed(fenceA);
    Boxed<VkSemaphore> boxedSemaphore = new_boxed(semaphoreA);

    EXPECT_EQ(boxedFence, unboxed_to_boxed(fenceA));
    EXPECT_EQ(boxedSemaphore, unboxed_to_boxed(semaphoreA));

    // Updating or deleting one type must not disturb the other type's reverse mapping.
    set_boxed(boxedFence, fenceB);
    EXPECT_EQ(Boxed<VkFence>(), unboxed_to_boxed(fenceA));
    EXPECT_EQ(boxedFence, unboxed_to_boxed(fenceB));
    EXPECT_EQ(boxedSemaphore, unboxed_to_boxed(semaphoreA));

    set_boxed(boxedFence, fenceA);
    delete_boxed(boxedSemaphore);
    EXPECT_EQ(Boxed<VkSemaphore>(), unboxed_to_boxed(semaphoreA));
    EXPECT_EQ(boxedFence, unboxed_to_boxed(fenceA));

    delete_boxed(boxedFence);
    EXPECT_EQ(Boxed<VkFence>(), unboxed_to_boxed(fenceA));
}

TEST(BoxedHandleTypeTagValidationTest, PoolIdAllocationRejectsNonDescriptorSetHandle) {
    const uint64_t baselineHandles = sBoxedHandleManager.getHandlesCount();
    ASSERT_TRUE(gfxstream::testing::SetupGraphicsTestEnvironment())
        << "Failed to configure graphics test environment";
    VulkanDispatch* vk =
        vkDispatch(!gfxstream::testing::IsGraphicsTestEnvironmentProvidingVulkanDriver());
    ASSERT_NE(vk, nullptr);

    {
        gfxstream::host::FeatureSet features;
        features.GlDirectMem.setEnabled(true);
        features.VulkanBatchedDescriptorSetUpdate.setEnabled(true);
        gfxstream::base::setEnvironmentVariable("ANDROID_EMU_VK_NO_CLEANUP", "1");

        std::unique_ptr<VkEmulation> vkEmu = VkEmulation::create(vk, {}, features);
        ASSERT_NE(vkEmu, nullptr);
        VkDecoderGlobalState::initialize(vkEmu.get());
        VkDecoderGlobalState* state = VkDecoderGlobalState::get();
        ASSERT_NE(state, nullptr);

        auto threadInfo = std::make_unique<RenderThreadInfoVk>();
        threadInfo->ctx_id = 1;
        gfxstream::base::BumpPool pool;

        VkInstance boxedInstance = VK_NULL_HANDLE;
        VkDevice boxedDevice = VK_NULL_HANDLE;
        VkDescriptorPool boxedPool = VK_NULL_HANDLE;
        VkDescriptorSetLayout boxedLayout = VK_NULL_HANDLE;
        VkDescriptorPool unboxedPool = VK_NULL_HANDLE;
        VkDescriptorSetLayout unboxedLayout = VK_NULL_HANDLE;

        struct CleanupGuard {
            VkDecoderGlobalState* mState;
            gfxstream::base::BumpPool* mPool;
            VkInstance* mBoxedInstance;
            VkDevice* mBoxedDevice;
            VkDescriptorPool* mBoxedPool;
            VkDescriptorPool* mUnboxedPool;
            VkDescriptorSetLayout* mBoxedLayout;
            VkDescriptorSetLayout* mUnboxedLayout;
            std::unique_ptr<RenderThreadInfoVk>* mThreadInfo;
            std::unique_ptr<VkEmulation>* mVkEmu;
            ~CleanupGuard() {
                if (*mBoxedLayout != VK_NULL_HANDLE) {
                    mState->on_vkDestroyDescriptorSetLayout(mPool, kInvalidSnapshotApiCallHandle,
                                                            *mBoxedDevice, *mUnboxedLayout,
                                                            nullptr);
                    delete_VkDescriptorSetLayout(Boxed<VkDescriptorSetLayout>(*mBoxedLayout));
                }
                if (*mBoxedPool != VK_NULL_HANDLE) {
                    mState->on_vkDestroyDescriptorPool(mPool, kInvalidSnapshotApiCallHandle,
                                                       *mBoxedDevice, *mUnboxedPool, nullptr);
                    delete_VkDescriptorPool(Boxed<VkDescriptorPool>(*mBoxedPool));
                }
                if (*mBoxedDevice != VK_NULL_HANDLE) {
                    mState->on_vkDestroyDevice(mPool, kInvalidSnapshotApiCallHandle, *mBoxedDevice,
                                               nullptr);
                }
                if (*mBoxedInstance != VK_NULL_HANDLE) {
                    mState->on_vkDestroyInstance(mPool, kInvalidSnapshotApiCallHandle,
                                                 *mBoxedInstance, nullptr);
                }
                mThreadInfo->reset();
                VkDecoderGlobalState::reset();
                mVkEmu->reset();
            }
        } cleanup{state,        &pool,        &boxedInstance, &boxedDevice, &boxedPool,
                  &unboxedPool, &boxedLayout, &unboxedLayout, &threadInfo,  &vkEmu};
        (void)cleanup;

        const VkApplicationInfo appInfo = {
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "BoxedHandleTypeTagValidationTest",
            .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
            .pEngineName = "gfxstream",
            .engineVersion = VK_MAKE_VERSION(1, 0, 0),
            .apiVersion = VK_API_VERSION_1_1,
        };
        const VkInstanceCreateInfo instanceCi = {
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pApplicationInfo = &appInfo,
        };
        ASSERT_EQ(VK_SUCCESS, state->on_vkCreateInstance(&pool, kInvalidSnapshotApiCallHandle,
                                                         &instanceCi, nullptr, &boxedInstance));
        ASSERT_NE(VK_NULL_HANDLE, boxedInstance);

        uint32_t physDevCount = 0;
        ASSERT_EQ(VK_SUCCESS,
                  state->on_vkEnumeratePhysicalDevices(&pool, kInvalidSnapshotApiCallHandle,
                                                       boxedInstance, &physDevCount, nullptr));
        ASSERT_GT(physDevCount, 0u);
        std::vector<VkPhysicalDevice> physDevs(physDevCount, VK_NULL_HANDLE);
        ASSERT_EQ(VK_SUCCESS, state->on_vkEnumeratePhysicalDevices(
                                  &pool, kInvalidSnapshotApiCallHandle, boxedInstance,
                                  &physDevCount, physDevs.data()));

        const float queuePriority = 1.0f;
        const VkDeviceQueueCreateInfo queueCi = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = 0,
            .queueCount = 1,
            .pQueuePriorities = &queuePriority,
        };
        const VkDeviceCreateInfo deviceCi = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &queueCi,
        };
        ASSERT_EQ(VK_SUCCESS,
                  state->on_vkCreateDevice(&pool, kInvalidSnapshotApiCallHandle, physDevs[0],
                                           &deviceCi, nullptr, &boxedDevice));
        ASSERT_NE(VK_NULL_HANDLE, boxedDevice);

        VkQueue boxedQueue = VK_NULL_HANDLE;
        state->on_vkGetDeviceQueue(&pool, kInvalidSnapshotApiCallHandle, boxedDevice, 0, 0,
                                   &boxedQueue);
        ASSERT_NE(VK_NULL_HANDLE, boxedQueue);

        const VkDescriptorPoolSize poolSize = {
            .type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
        };
        const VkDescriptorPoolCreateInfo poolCi = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
            .maxSets = 1,
            .poolSizeCount = 1,
            .pPoolSizes = &poolSize,
        };
        ASSERT_EQ(VK_SUCCESS,
                  state->on_vkCreateDescriptorPool(&pool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &poolCi, nullptr, &boxedPool));
        ASSERT_NE(VK_NULL_HANDLE, boxedPool);
        unboxedPool = unbox_VkDescriptorPool(Boxed<VkDescriptorPool>(boxedPool));

        const VkDescriptorSetLayoutBinding binding = {
            .binding = 0,
            .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
            .descriptorCount = 1,
            .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT,
        };
        const VkDescriptorSetLayoutCreateInfo layoutCi = {
            .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .bindingCount = 1,
            .pBindings = &binding,
        };
        ASSERT_EQ(VK_SUCCESS, state->on_vkCreateDescriptorSetLayout(
                                  &pool, kInvalidSnapshotApiCallHandle, boxedDevice, &layoutCi,
                                  nullptr, &boxedLayout));
        ASSERT_NE(VK_NULL_HANDLE, boxedLayout);
        unboxedLayout = unbox_VkDescriptorSetLayout(Boxed<VkDescriptorSetLayout>(boxedLayout));

        static int sAllocCalls = 0;
        static int sFreeCalls = 0;
        static int sUpdateCalls = 0;
        sAllocCalls = 0;
        sFreeCalls = 0;
        sUpdateCalls = 0;
        VulkanDispatch* deviceVk = dispatch_VkDevice(Boxed<VkDevice>(boxedDevice));
        ASSERT_NE(deviceVk, nullptr);
        deviceVk->vkAllocateDescriptorSets = [](VkDevice, const VkDescriptorSetAllocateInfo*,
                                                VkDescriptorSet*) -> VkResult {
            ++sAllocCalls;
            return VK_SUCCESS;
        };
        deviceVk->vkFreeDescriptorSets = [](VkDevice, VkDescriptorPool, uint32_t,
                                            const VkDescriptorSet*) -> VkResult {
            ++sFreeCalls;
            return VK_SUCCESS;
        };
        deviceVk->vkUpdateDescriptorSets = [](VkDevice, uint32_t, const VkWriteDescriptorSet*,
                                              uint32_t,
                                              const VkCopyDescriptorSet*) { ++sUpdateCalls; };

        VkImage unboxedImage = reinterpret_cast<VkImage>(0x4444'9999ULL);
        Boxed<VkImage> boxedImage = new_boxed(unboxedImage);
        const uint64_t rawImageId = boxedImage.toRaw();
        uint32_t whichPool = 0;
        uint32_t pendingAlloc = 1;
        uint32_t writeStartIndex = 0;
        VkWriteDescriptorSet write = {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        };
        state->on_vkQueueCommitDescriptorSetUpdatesGOOGLE(
            &pool, kInvalidSnapshotApiCallHandle, boxedQueue,
            /*descriptorPoolCount=*/1, &unboxedPool,
            /*descriptorSetCount=*/1, &unboxedLayout, &rawImageId, &whichPool, &pendingAlloc,
            &writeStartIndex, /*pendingDescriptorWriteCount=*/1, &write);

        EXPECT_EQ(0, sAllocCalls);
        EXPECT_EQ(0, sFreeCalls);
        EXPECT_EQ(0, sUpdateCalls);
        // The live VkImage must remain untouched.
        EXPECT_EQ(unboxedImage, unbox(boxedImage));

        delete_boxed(boxedImage);
    }

    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

TEST(BoxedHandleTypeTagValidationTest, GenericOverloadedApiRoundTrip) {
    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0x4444'aaaaULL);
    VulkanDispatch devVk = {};
    Boxed<VkDevice> boxedDevice = new_boxed(unboxedDevice, &devVk);
    EXPECT_EQ(unboxedDevice, unbox(boxedDevice));
    EXPECT_EQ(unboxedDevice, try_unbox(boxedDevice));
    EXPECT_EQ(&devVk, dispatch(boxedDevice));
    EXPECT_NE(nullptr, ordmaint(boxedDevice));
    EXPECT_EQ(boxedDevice, unboxed_to_boxed(unboxedDevice));

    VkBuffer unboxedBufferA = reinterpret_cast<VkBuffer>(0x4444'bbbbULL);
    VkBuffer unboxedBufferB = reinterpret_cast<VkBuffer>(0x4444'ccccULL);
    Boxed<VkBuffer> boxedBuffer = new_boxed(unboxedBufferA);
    EXPECT_EQ(unboxedBufferA, unbox(boxedBuffer));
    EXPECT_EQ(boxedBuffer, unboxed_to_boxed(unboxedBufferA));

    set_boxed(boxedBuffer, unboxedBufferB);
    EXPECT_EQ(unboxedBufferB, unbox(boxedBuffer));
    EXPECT_EQ(Boxed<VkBuffer>(), unboxed_to_boxed(unboxedBufferA));
    EXPECT_EQ(boxedBuffer, unboxed_to_boxed(unboxedBufferB));

    bool delayedCalled = false;
    delayed_delete_boxed(boxedBuffer, unboxedDevice, [&]() { delayedCalled = true; });
    EXPECT_FALSE(delayedCalled);
    sBoxedHandleManager.processDelayedRemoves(unboxedDevice);
    EXPECT_TRUE(delayedCalled);
    EXPECT_EQ(VK_NULL_HANDLE, try_unbox(boxedBuffer));

    delete_boxed(boxedDevice);
    EXPECT_EQ(VK_NULL_HANDLE, try_unbox(boxedDevice));
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest, DestroyCommandPoolDeletesBoxedCommandBuffers) {
    VkDecoderGlobalStateTestPeer peer;
    const uint64_t baselineHandles = sBoxedHandleManager.getHandlesCount();

    static int sDestroyedPools = 0;
    sDestroyedPools = 0;
    VulkanDispatch deviceVk = {};
    deviceVk.vkDestroyCommandPool = [](VkDevice, VkCommandPool, const VkAllocationCallbacks*) {
        ++sDestroyedPools;
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xb001'0000ULL);
    VkCommandPool unboxedPool = reinterpret_cast<VkCommandPool>(0xb002'0000ULL);
    Boxed<VkCommandPool> boxedPool = new_boxed_non_dispatchable_VkCommandPool(unboxedPool);
    VkCommandBuffer unboxedCmdBuf = reinterpret_cast<VkCommandBuffer>(0xb003'0000ULL);
    Boxed<VkCommandBuffer> boxedCmdBuf = new_boxed_VkCommandBuffer(unboxedCmdBuf, &deviceVk);
    ASSERT_NE(nullptr, sBoxedHandleManager.getOrCreateReadStream(boxedCmdBuf,
                                                                 gfxstream::host::FeatureSet{}));
    std::shared_ptr<OrderMaintenanceInfo> cmdBufOrder = ordmaint_VkCommandBuffer(boxedCmdBuf);
    ASSERT_NE(nullptr, cmdBufOrder);
    EXPECT_EQ(2, cmdBufOrder.use_count());

    CommandPoolInfo poolInfo;
    poolInfo.device = unboxedDevice;
    poolInfo.boxed = boxedPool;
    poolInfo.cmdBuffers.insert(unboxedCmdBuf);

    std::unordered_map<VkCommandBuffer, CommandBufferInfo> cmdBufferInfos;
    CommandBufferInfo& cmdInfo = cmdBufferInfos[unboxedCmdBuf];
    cmdInfo.device = unboxedDevice;
    cmdInfo.cmdPool = unboxedPool;
    cmdInfo.boxed = boxedCmdBuf;

    peer.destroyCommandPoolWithExclusiveInfo(unboxedDevice, &deviceVk, unboxedPool, poolInfo,
                                             cmdBufferInfos);
    delete_VkCommandPool(boxedPool);

    EXPECT_EQ(1, sDestroyedPools);
    EXPECT_TRUE(cmdBufferInfos.empty());
    EXPECT_FALSE(sBoxedHandleManager.isLive(boxedCmdBuf));
    EXPECT_EQ(1, cmdBufOrder.use_count());
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest, DeviceCleanupDeletesAllExtractedBoxedHandles) {
    VkDecoderGlobalStateTestPeer peer;
    const uint64_t baselineHandles = sBoxedHandleManager.getHandlesCount();

    static int sDestroyCalls = 0;
    sDestroyCalls = 0;
    // Direct ICD loading leaves non-global entry points (such as vkDestroyDevice)
    // null on the global dispatch table; cleanup must use the device dispatch.
    VulkanDispatch globalVk = {};
    VulkanDispatch deviceVk = {};
    deviceVk.vkDestroyDevice = [](VkDevice, const VkAllocationCallbacks*) { ++sDestroyCalls; };
    deviceVk.vkDeviceWaitIdle = [](VkDevice) -> VkResult { return VK_SUCCESS; };
    deviceVk.vkDestroyBuffer = [](VkDevice, VkBuffer, const VkAllocationCallbacks*) {
        ++sDestroyCalls;
    };
    deviceVk.vkFreeMemory = [](VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {
        ++sDestroyCalls;
    };
    deviceVk.vkFreeCommandBuffers = [](VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*) {
        ++sDestroyCalls;
    };
    deviceVk.vkDestroyCommandPool = [](VkDevice, VkCommandPool, const VkAllocationCallbacks*) {
        ++sDestroyCalls;
    };
    deviceVk.vkDestroyDescriptorPool =
        [](VkDevice, VkDescriptorPool, const VkAllocationCallbacks*) { ++sDestroyCalls; };
    deviceVk.vkDestroyDescriptorSetLayout =
        [](VkDevice, VkDescriptorSetLayout layout, const VkAllocationCallbacks*) {
            if (layout != VK_NULL_HANDLE) ++sDestroyCalls;
        };
    deviceVk.vkDestroyDescriptorUpdateTemplate =
        [](VkDevice, VkDescriptorUpdateTemplate, const VkAllocationCallbacks*) { ++sDestroyCalls; };
    deviceVk.vkDestroySamplerYcbcrConversion =
        [](VkDevice, VkSamplerYcbcrConversion, const VkAllocationCallbacks*) { ++sDestroyCalls; };
    deviceVk.vkDestroyShaderModule = [](VkDevice, VkShaderModule, const VkAllocationCallbacks*) {
        ++sDestroyCalls;
    };
    deviceVk.vkDestroyPipeline = [](VkDevice, VkPipeline, const VkAllocationCallbacks*) {
        ++sDestroyCalls;
    };
    deviceVk.vkDestroyPipelineCache = [](VkDevice, VkPipelineCache, const VkAllocationCallbacks*) {
        ++sDestroyCalls;
    };
    deviceVk.vkDestroyPipelineLayout =
        [](VkDevice, VkPipelineLayout layout, const VkAllocationCallbacks*) {
            if (layout != VK_NULL_HANDLE) ++sDestroyCalls;
        };
    deviceVk.vkDestroyFramebuffer = [](VkDevice, VkFramebuffer, const VkAllocationCallbacks*) {
        ++sDestroyCalls;
    };
    deviceVk.vkDestroyRenderPass = [](VkDevice, VkRenderPass, const VkAllocationCallbacks*) {
        ++sDestroyCalls;
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xc001'0000ULL);
    CommandBufferCleanupProbe probe =
        peer.registerDeviceObjectsForCleanupTest(&globalVk, &deviceVk, unboxedDevice);

    InstanceObjects::DeviceObjects deviceObjects =
        peer.extractDeviceObjectsForCleanupTest(unboxedDevice);
    EXPECT_EQ(0u, peer.descriptorUpdateTemplateInfoCount());
    EXPECT_EQ(0u, peer.samplerYcbcrConversionInfoCount());

    peer.destroyDeviceObjects(deviceObjects);

    EXPECT_EQ(14, sDestroyCalls);
    EXPECT_FALSE(sBoxedHandleManager.isLive(probe.boxedCmdBuf));
    ASSERT_NE(nullptr, probe.cmdBufOrder);
    EXPECT_EQ(1, probe.cmdBufOrder.use_count());
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest,
     EnumeratePhysicalDevicesReturnsInstanceOwnedHandlesUntilInstanceDestroyed) {
    VkDecoderGlobalStateTestPeer peer;
    const uint64_t baselineHandles = sBoxedHandleManager.getHandlesCount();

    static int sDestroyedInstances = 0;
    sDestroyedInstances = 0;
    // Direct ICD loading leaves vkDestroyInstance null on the global dispatch
    // table; instance cleanup must dispatch through the boxed instance table.
    VulkanDispatch globalVk = {};
    VulkanDispatch instanceVk = {};
    instanceVk.vkDestroyInstance = [](VkInstance, const VkAllocationCallbacks*) {
        ++sDestroyedInstances;
    };

    VkInstance unboxedInstance = reinterpret_cast<VkInstance>(0xd001'0000ULL);
    const std::vector<VkPhysicalDevice> unboxedPhysicalDevices = {
        reinterpret_cast<VkPhysicalDevice>(0xd002'0000ULL),
        reinterpret_cast<VkPhysicalDevice>(0xd003'0000ULL),
    };
    const std::vector<Boxed<VkPhysicalDevice>> boxedPhysicalDevices = {
        new_boxed_VkPhysicalDevice(unboxedPhysicalDevices[0], &instanceVk),
        new_boxed_VkPhysicalDevice(unboxedPhysicalDevices[1], &instanceVk),
    };
    Boxed<VkInstance> boxedInstance = peer.registerInstanceWithPhysicalDevicesForCleanupTest(
        &globalVk, &instanceVk, unboxedInstance, unboxedPhysicalDevices, boxedPhysicalDevices);
    EXPECT_EQ(2u, peer.physicalDeviceInfoCount());

    // Count-only query reports every physical device without writing handles.
    uint32_t count = 0;
    EXPECT_EQ(VK_SUCCESS, peer.enumeratePhysicalDevices(boxedInstance, &count, nullptr));
    EXPECT_EQ(2u, count);

    // An array that is too small gets only as many handles as it can hold,
    // the count is updated to the number written and VK_INCOMPLETE returned.
    VkPhysicalDevice out[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    count = 1;
    EXPECT_EQ(VK_INCOMPLETE, peer.enumeratePhysicalDevices(boxedInstance, &count, out));
    EXPECT_EQ(1u, count);
    EXPECT_EQ(boxedPhysicalDevices[0].value(), out[0]);
    EXPECT_EQ(VK_NULL_HANDLE, out[1]);

    // Repeated enumeration on the same instance returns the same boxed
    // handles and does not box new ones.
    for (int i = 0; i < 2; ++i) {
        out[0] = out[1] = VK_NULL_HANDLE;
        count = 2;
        EXPECT_EQ(VK_SUCCESS, peer.enumeratePhysicalDevices(boxedInstance, &count, out));
        EXPECT_EQ(2u, count);
        EXPECT_EQ(boxedPhysicalDevices[0].value(), out[0]);
        EXPECT_EQ(boxedPhysicalDevices[1].value(), out[1]);
    }
    EXPECT_EQ(baselineHandles + 3, sBoxedHandleManager.getHandlesCount());

    // Destroying the instance releases its physical devices with it.
    InstanceObjects instanceObjects = peer.extractInstanceObjectsForCleanupTest(unboxedInstance);
    EXPECT_EQ(0u, peer.physicalDeviceInfoCount());
    peer.destroyInstanceObjects(instanceObjects);

    EXPECT_EQ(1, sDestroyedInstances);
    for (Boxed<VkPhysicalDevice> boxedPhysicalDevice : boxedPhysicalDevices) {
        EXPECT_FALSE(sBoxedHandleManager.isLive(boxedPhysicalDevice));
    }
    EXPECT_FALSE(sBoxedHandleManager.isLive(boxedInstance));
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

TEST(VkDecoderGlobalStateBindlessDescriptorTest,
     VariableDescriptorCountPoolValidationAndDefaultZero) {
    VkDecoderGlobalStateTestPeer peer;
    peer.setBatchedDescriptorSetUpdateEnabled(true);

    static uint64_t sNextHandle = 0xe100'0000ULL;
    VulkanDispatch deviceVk = {};
    deviceVk.vkCreateDescriptorSetLayout = [](VkDevice, const VkDescriptorSetLayoutCreateInfo*,
                                              const VkAllocationCallbacks*,
                                              VkDescriptorSetLayout* pSetLayout) -> VkResult {
        *pSetLayout = reinterpret_cast<VkDescriptorSetLayout>(++sNextHandle);
        return VK_SUCCESS;
    };
    deviceVk.vkDestroyDescriptorSetLayout = [](VkDevice, VkDescriptorSetLayout,
                                               const VkAllocationCallbacks*) {};
    deviceVk.vkAllocateDescriptorSets = [](VkDevice, const VkDescriptorSetAllocateInfo* ci,
                                           VkDescriptorSet* pSets) -> VkResult {
        for (uint32_t i = 0; i < ci->descriptorSetCount; ++i) {
            pSets[i] = reinterpret_cast<VkDescriptorSet>(++sNextHandle);
        }
        return VK_SUCCESS;
    };
    deviceVk.vkDestroyDescriptorPool = [](VkDevice, VkDescriptorPool,
                                          const VkAllocationCallbacks*) {};

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xe001'0000ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);
    VkDescriptorPool unboxedPool = reinterpret_cast<VkDescriptorPool>(0xe002'0000ULL);
    Boxed<VkDescriptorPool> boxedPool = new_boxed_non_dispatchable_VkDescriptorPool(unboxedPool);
    peer.registerPreallocatedPoolWithState(unboxedDevice, unboxedPool, boxedPool, /*maxSets=*/3,
                                           VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                           /*descriptorCount=*/64, {});

    VkDescriptorSetLayoutBinding binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .descriptorCount = 500000,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    VkDescriptorBindingFlags bindingFlag = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = 1,
        .pBindingFlags = &bindingFlag,
    };
    VkDescriptorSetLayoutCreateInfo layoutCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &flagsCi,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    Boxed<VkDescriptorSetLayout> boxedLayout;
    ASSERT_EQ(VK_SUCCESS, peer.createDescriptorSetLayout(boxedDevice, &layoutCi, &boxedLayout));
    VkDescriptorSetLayout unboxedLayout = unbox_VkDescriptorSetLayout(boxedLayout);

    // Exceeding pool capacity via explicit variable count fails validation.
    uint32_t tooMany = 128;
    VkDescriptorSetVariableDescriptorCountAllocateInfo varAi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
        .descriptorSetCount = 1,
        .pDescriptorCounts = &tooMany,
    };
    VkDescriptorSetAllocateInfo allocCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .pNext = &varAi,
        .descriptorPool = unboxedPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &unboxedLayout,
    };
    VkDescriptorSet boxedSet1 = VK_NULL_HANDLE;
    EXPECT_EQ(VK_ERROR_OUT_OF_POOL_MEMORY,
              peer.allocateDescriptorSets(boxedDevice, &allocCi, &boxedSet1));
    EXPECT_EQ(0u, peer.descriptorPoolUsedSets(unboxedPool));

    // Requesting 16 descriptors from a 500k max-bound layout succeeds and charges 16.
    uint32_t validCount = 16;
    varAi.pDescriptorCounts = &validCount;
    ASSERT_EQ(VK_SUCCESS, peer.allocateDescriptorSets(boxedDevice, &allocCi, &boxedSet1));
    EXPECT_EQ(1u, peer.descriptorPoolUsedSets(unboxedPool));
    EXPECT_EQ(16u, peer.descriptorPoolUsedCount(unboxedPool));

    // Omitting VkDescriptorSetVariableDescriptorCountAllocateInfo defaults the variable count to 0.
    allocCi.pNext = nullptr;
    VkDescriptorSet boxedSet2 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, peer.allocateDescriptorSets(boxedDevice, &allocCi, &boxedSet2));
    EXPECT_EQ(2u, peer.descriptorPoolUsedSets(unboxedPool));
    EXPECT_EQ(16u, peer.descriptorPoolUsedCount(unboxedPool));

    peer.destroyDescriptorPool(boxedDevice, unboxedPool);
    delete_VkDescriptorPool(boxedPool);
    peer.destroyDescriptorSetLayout(boxedDevice, unboxedLayout);
    delete_VkDescriptorSetLayout(boxedLayout);
    delete_VkDevice(boxedDevice);
}

TEST(VkDecoderGlobalStateBindlessDescriptorTest,
     NonPreallocatedBoxedSetsDoNotLeakUnderBatchedMode) {
    VkDecoderGlobalStateTestPeer peer;
    peer.setBatchedDescriptorSetUpdateEnabled(true);
    const uint64_t baselineHandles = sBoxedHandleManager.getHandlesCount();

    static uint64_t sNextHandle = 0xe200'0000ULL;
    VulkanDispatch deviceVk = {};
    deviceVk.vkCreateDescriptorSetLayout = [](VkDevice, const VkDescriptorSetLayoutCreateInfo*,
                                              const VkAllocationCallbacks*,
                                              VkDescriptorSetLayout* pSetLayout) -> VkResult {
        *pSetLayout = reinterpret_cast<VkDescriptorSetLayout>(++sNextHandle);
        return VK_SUCCESS;
    };
    deviceVk.vkDestroyDescriptorSetLayout = [](VkDevice, VkDescriptorSetLayout,
                                               const VkAllocationCallbacks*) {};
    deviceVk.vkAllocateDescriptorSets = [](VkDevice, const VkDescriptorSetAllocateInfo* ci,
                                           VkDescriptorSet* pSets) -> VkResult {
        for (uint32_t i = 0; i < ci->descriptorSetCount; ++i) {
            pSets[i] = reinterpret_cast<VkDescriptorSet>(++sNextHandle);
        }
        return VK_SUCCESS;
    };
    deviceVk.vkFreeDescriptorSets = [](VkDevice, VkDescriptorPool, uint32_t,
                                       const VkDescriptorSet*) -> VkResult { return VK_SUCCESS; };
    deviceVk.vkResetDescriptorPool = [](VkDevice, VkDescriptorPool,
                                        VkDescriptorPoolResetFlags) -> VkResult {
        return VK_SUCCESS;
    };
    deviceVk.vkDestroyDescriptorPool = [](VkDevice, VkDescriptorPool,
                                          const VkAllocationCallbacks*) {};

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xe201'0000ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);
    VkDescriptorPool unboxedPool = reinterpret_cast<VkDescriptorPool>(0xe202'0000ULL);
    Boxed<VkDescriptorPool> boxedPool = new_boxed_non_dispatchable_VkDescriptorPool(unboxedPool);
    Boxed<VkDescriptorSet> preallocSlot =
        new_boxed_non_dispatchable_VkDescriptorSet(VK_NULL_HANDLE);
    uint64_t preallocId = preallocSlot.toRaw();
    peer.registerPreallocatedPoolWithState(unboxedDevice, unboxedPool, boxedPool, /*maxSets=*/4,
                                           VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                           /*descriptorCount=*/64, {preallocSlot});

    VkDescriptorSetLayoutBinding binding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .descriptorCount = 1024,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    VkDescriptorBindingFlags bindingFlag = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = 1,
        .pBindingFlags = &bindingFlag,
    };
    VkDescriptorSetLayoutCreateInfo layoutCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &flagsCi,
        .bindingCount = 1,
        .pBindings = &binding,
    };
    Boxed<VkDescriptorSetLayout> boxedLayout;
    ASSERT_EQ(VK_SUCCESS, peer.createDescriptorSetLayout(boxedDevice, &layoutCi, &boxedLayout));
    VkDescriptorSetLayout unboxedLayout = unbox_VkDescriptorSetLayout(boxedLayout);

    uint32_t varCount = 8;
    VkDescriptorSetVariableDescriptorCountAllocateInfo varAi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
        .descriptorSetCount = 1,
        .pDescriptorCounts = &varCount,
    };
    VkDescriptorSetAllocateInfo allocCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .pNext = &varAi,
        .descriptorPool = unboxedPool,
        .descriptorSetCount = 1,
        .pSetLayouts = &unboxedLayout,
    };

    // 1. Individual free deletes non-preallocated boxed handle.
    VkDescriptorSet boxedSync1 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, peer.allocateDescriptorSets(boxedDevice, &allocCi, &boxedSync1));
    VkDescriptorSet unboxedSync1 = unbox_VkDescriptorSet(Boxed<VkDescriptorSet>(boxedSync1));
    ASSERT_EQ(VK_SUCCESS, peer.freeDescriptorSets(boxedDevice, unboxedPool, 1, &unboxedSync1));
    EXPECT_FALSE(sBoxedHandleManager.isLive(Boxed<VkDescriptorSet>(boxedSync1)));
    EXPECT_TRUE(sBoxedHandleManager.isLive(preallocSlot));
    EXPECT_EQ(0u, peer.descriptorPoolUsedSets(unboxedPool));
    EXPECT_EQ(0u, peer.descriptorPoolUsedCount(unboxedPool));

    // 2. Pool reset deletes non-preallocated boxed handle while keeping preallocated slot alive.
    VkDescriptorSet boxedSync2 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, peer.allocateDescriptorSets(boxedDevice, &allocCi, &boxedSync2));
    bool didAlloc = false;
    VkDescriptorSet preallocUnboxed = peer.getOrAllocateDescriptorSetFromPoolAndId(
        &deviceVk, unboxedDevice, unboxedPool, unboxedLayout, preallocId,
        /*pendingAlloc=*/1, &didAlloc);
    ASSERT_NE(VK_NULL_HANDLE, preallocUnboxed);
    EXPECT_EQ(preallocSlot, unboxed_to_boxed(preallocUnboxed));
    ASSERT_EQ(VK_SUCCESS, peer.resetDescriptorPool(boxedDevice, unboxedPool));
    EXPECT_FALSE(sBoxedHandleManager.isLive(Boxed<VkDescriptorSet>(boxedSync2)));
    EXPECT_EQ(std::optional<UnboxedHandle>{kNullUnboxedHandle},
              sBoxedHandleManager.getUnderlying(preallocSlot));
    EXPECT_EQ(Boxed<VkDescriptorSet>(), unboxed_to_boxed(preallocUnboxed));
    EXPECT_EQ(0u, peer.descriptorPoolUsedSets(unboxedPool));

    // 3. Pool destroy deletes both non-preallocated and preallocated boxed handles.
    VkDescriptorSet boxedSync3 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, peer.allocateDescriptorSets(boxedDevice, &allocCi, &boxedSync3));
    peer.destroyDescriptorPool(boxedDevice, unboxedPool);
    EXPECT_FALSE(sBoxedHandleManager.isLive(Boxed<VkDescriptorSet>(boxedSync3)));
    EXPECT_FALSE(sBoxedHandleManager.isLive(preallocSlot));

    delete_VkDescriptorPool(boxedPool);
    peer.destroyDescriptorSetLayout(boxedDevice, unboxedLayout);
    delete_VkDescriptorSetLayout(boxedLayout);
    delete_VkDevice(boxedDevice);
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

TEST(VkDecoderGlobalStateBindlessDescriptorTest, ReallocatingPoolIdAndSparseDescriptorCopy) {
    VkDecoderGlobalStateTestPeer peer;
    peer.setBatchedDescriptorSetUpdateEnabled(true);
    gfxstream::base::BumpPool bumpPool;

    static uint64_t sNextHandle = 0xe300'0000ULL;
    VulkanDispatch deviceVk = {};
    deviceVk.vkCreateDescriptorSetLayout = [](VkDevice, const VkDescriptorSetLayoutCreateInfo*,
                                              const VkAllocationCallbacks*,
                                              VkDescriptorSetLayout* pSetLayout) -> VkResult {
        *pSetLayout = reinterpret_cast<VkDescriptorSetLayout>(++sNextHandle);
        return VK_SUCCESS;
    };
    deviceVk.vkDestroyDescriptorSetLayout = [](VkDevice, VkDescriptorSetLayout,
                                               const VkAllocationCallbacks*) {};
    deviceVk.vkAllocateDescriptorSets = [](VkDevice, const VkDescriptorSetAllocateInfo* ci,
                                           VkDescriptorSet* pSets) -> VkResult {
        for (uint32_t i = 0; i < ci->descriptorSetCount; ++i) {
            pSets[i] = reinterpret_cast<VkDescriptorSet>(++sNextHandle);
        }
        return VK_SUCCESS;
    };
    deviceVk.vkFreeDescriptorSets = [](VkDevice, VkDescriptorPool, uint32_t,
                                       const VkDescriptorSet*) -> VkResult { return VK_SUCCESS; };
    static VkDescriptorSet sLastDriverUpdatedDstSet = VK_NULL_HANDLE;
    sLastDriverUpdatedDstSet = VK_NULL_HANDLE;
    deviceVk.vkUpdateDescriptorSets = [](VkDevice, uint32_t writeCount,
                                         const VkWriteDescriptorSet* pWrites, uint32_t,
                                         const VkCopyDescriptorSet*) {
        if (writeCount > 0 && pWrites != nullptr) {
            sLastDriverUpdatedDstSet = pWrites[0].dstSet;
        }
    };
    deviceVk.vkDestroyDescriptorPool = [](VkDevice, VkDescriptorPool,
                                          const VkAllocationCallbacks*) {};

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xe301'0000ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);
    VkDescriptorPool unboxedPool = reinterpret_cast<VkDescriptorPool>(0xe302'0000ULL);
    Boxed<VkDescriptorPool> boxedPool = new_boxed_non_dispatchable_VkDescriptorPool(unboxedPool);
    Boxed<VkDescriptorSet> preallocSlot =
        new_boxed_non_dispatchable_VkDescriptorSet(VK_NULL_HANDLE);
    uint64_t preallocId = preallocSlot.toRaw();
    peer.registerPreallocatedPoolWithState(unboxedDevice, unboxedPool, boxedPool, /*maxSets=*/4,
                                           VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                           /*descriptorCount=*/500000, {preallocSlot});

    VkDescriptorSetLayoutBinding fixedBinding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .descriptorCount = 4,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    VkDescriptorSetLayoutCreateInfo fixedLayoutCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 1,
        .pBindings = &fixedBinding,
    };
    Boxed<VkDescriptorSetLayout> boxedFixedLayout;
    ASSERT_EQ(VK_SUCCESS,
              peer.createDescriptorSetLayout(boxedDevice, &fixedLayoutCi, &boxedFixedLayout));
    VkDescriptorSetLayout unboxedFixedLayout = unbox_VkDescriptorSetLayout(boxedFixedLayout);

    // Re-realizing the same poolId releases previous pool accounting instead of double-charging.
    bool didAlloc = false;
    ASSERT_NE(VK_NULL_HANDLE,
              peer.getOrAllocateDescriptorSetFromPoolAndId(&deviceVk, unboxedDevice, unboxedPool,
                                                           unboxedFixedLayout, preallocId,
                                                           /*pendingAlloc=*/1, &didAlloc));
    EXPECT_EQ(1u, peer.descriptorPoolUsedSets(unboxedPool));
    EXPECT_EQ(4u, peer.descriptorPoolUsedCount(unboxedPool));

    ASSERT_NE(VK_NULL_HANDLE,
              peer.getOrAllocateDescriptorSetFromPoolAndId(&deviceVk, unboxedDevice, unboxedPool,
                                                           unboxedFixedLayout, preallocId,
                                                           /*pendingAlloc=*/1, &didAlloc));
    EXPECT_EQ(1u, peer.descriptorPoolUsedSets(unboxedPool));
    EXPECT_EQ(4u, peer.descriptorPoolUsedCount(unboxedPool));

    // Sparse high-index write and copy keep per-binding storage O(written descriptors).
    VkDescriptorSetLayoutBinding bindlessBinding = {
        .binding = 0,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .descriptorCount = 200000,
        .stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT,
    };
    VkDescriptorBindingFlags varFlag = VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT;
    VkDescriptorSetLayoutBindingFlagsCreateInfo flagsCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = 1,
        .pBindingFlags = &varFlag,
    };
    VkDescriptorSetLayoutCreateInfo bindlessLayoutCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &flagsCi,
        .bindingCount = 1,
        .pBindings = &bindlessBinding,
    };
    Boxed<VkDescriptorSetLayout> boxedBindlessLayout;
    ASSERT_EQ(VK_SUCCESS,
              peer.createDescriptorSetLayout(boxedDevice, &bindlessLayoutCi, &boxedBindlessLayout));
    VkDescriptorSetLayout unboxedBindlessLayout = unbox_VkDescriptorSetLayout(boxedBindlessLayout);

    uint32_t varCounts[2] = {200000, 200000};
    VkDescriptorSetVariableDescriptorCountAllocateInfo varAi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_VARIABLE_DESCRIPTOR_COUNT_ALLOCATE_INFO,
        .descriptorSetCount = 2,
        .pDescriptorCounts = varCounts,
    };
    VkDescriptorSetLayout layouts[2] = {unboxedBindlessLayout, unboxedBindlessLayout};
    VkDescriptorSetAllocateInfo allocCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
        .pNext = &varAi,
        .descriptorPool = unboxedPool,
        .descriptorSetCount = 2,
        .pSetLayouts = layouts,
    };
    VkDescriptorSet boxedSets[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    ASSERT_EQ(VK_SUCCESS, peer.allocateDescriptorSets(boxedDevice, &allocCi, boxedSets));
    VkDescriptorSet srcSet = unbox_VkDescriptorSet(Boxed<VkDescriptorSet>(boxedSets[0]));
    VkDescriptorSet dstSet = unbox_VkDescriptorSet(Boxed<VkDescriptorSet>(boxedSets[1]));

    VkImageView fakeView = reinterpret_cast<VkImageView>(0xe399'0000ULL);
    VkDescriptorImageInfo imgInfo = {
        .imageView = fakeView,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkWriteDescriptorSet write = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = srcSet,
        .dstBinding = 0,
        .dstArrayElement = 123456,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &imgInfo,
    };
    VkCopyDescriptorSet copy = {
        .sType = VK_STRUCTURE_TYPE_COPY_DESCRIPTOR_SET,
        .srcSet = srcSet,
        .srcBinding = 0,
        .srcArrayElement = 123456,
        .dstSet = dstSet,
        .dstBinding = 0,
        .dstArrayElement = 199999,
        .descriptorCount = 1,
    };
    peer.updateDescriptorSets(&bumpPool, boxedDevice, 1, &write, 1, &copy);

    EXPECT_EQ(1u, peer.sparseBindingWriteCount(srcSet, 0));
    EXPECT_EQ(1u, peer.sparseBindingWriteCount(dstSet, 0));
    EXPECT_TRUE(peer.sparseBindingHasImageView(dstSet, 0, 199999, fakeView));

    // Snapshot load replays writes with boxed dstSet and pendingAlloc = 0; verify
    // needToUnboxDescriptorSet unboxes dstSet to the underlying host VkDescriptorSet.
    uint64_t boxedDstId = reinterpret_cast<uint64_t>(boxedSets[1]);
    uint32_t whichPool = 0;
    uint32_t pendingAlloc = 0;
    uint32_t writeStartIdx = 0;
    VkWriteDescriptorSet snapshotWrite = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
        .dstSet = boxedSets[1],
        .dstBinding = 0,
        .dstArrayElement = 77777,
        .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
        .pImageInfo = &imgInfo,
    };
    peer.commitDescriptorSetUpdates(&bumpPool, &deviceVk, unboxedDevice, 1, &unboxedPool, 1,
                                    &unboxedBindlessLayout, &boxedDstId, &whichPool, &pendingAlloc,
                                    &writeStartIdx, 1, &snapshotWrite,
                                    /*needToUnboxDescriptorSet=*/true);
    EXPECT_EQ(dstSet, sLastDriverUpdatedDstSet);
    EXPECT_TRUE(peer.sparseBindingHasImageView(dstSet, 0, 77777, fakeView));

    peer.destroyDescriptorPool(boxedDevice, unboxedPool);
    delete_VkDescriptorPool(boxedPool);
    peer.destroyDescriptorSetLayout(boxedDevice, unboxedFixedLayout);
    delete_VkDescriptorSetLayout(boxedFixedLayout);
    peer.destroyDescriptorSetLayout(boxedDevice, unboxedBindlessLayout);
    delete_VkDescriptorSetLayout(boxedBindlessLayout);
    delete_VkDevice(boxedDevice);
}

TEST(VkDecoderGlobalStateBindlessDescriptorTest,
     BatchedPoolCreateUnpatchedFallbackAndInlineUniformBlock) {
    const size_t baselineHandles = sBoxedHandleManager.getHandlesCount();
    VkDecoderGlobalStateTestPeer peer;
    peer.setBatchedDescriptorSetUpdateEnabled(true);
    gfxstream::base::BumpPool bumpPool;

    static uint64_t sNextHandle = 0xe400'0000ULL;
    static bool sFailNextAlloc = false;
    static uint32_t sLastSeenDriverVarCount = 0;
    sFailNextAlloc = false;
    sLastSeenDriverVarCount = 0;

    VulkanDispatch deviceVk = {};
    deviceVk.vkCreateDescriptorPool = [](VkDevice, const VkDescriptorPoolCreateInfo*,
                                         const VkAllocationCallbacks*,
                                         VkDescriptorPool* pPool) -> VkResult {
        *pPool = reinterpret_cast<VkDescriptorPool>(++sNextHandle);
        return VK_SUCCESS;
    };
    deviceVk.vkDestroyDescriptorPool = [](VkDevice, VkDescriptorPool,
                                          const VkAllocationCallbacks*) {};
    deviceVk.vkCreateDescriptorSetLayout = [](VkDevice, const VkDescriptorSetLayoutCreateInfo*,
                                              const VkAllocationCallbacks*,
                                              VkDescriptorSetLayout* pSetLayout) -> VkResult {
        *pSetLayout = reinterpret_cast<VkDescriptorSetLayout>(++sNextHandle);
        return VK_SUCCESS;
    };
    deviceVk.vkDestroyDescriptorSetLayout = [](VkDevice, VkDescriptorSetLayout,
                                               const VkAllocationCallbacks*) {};
    deviceVk.vkAllocateDescriptorSets = [](VkDevice, const VkDescriptorSetAllocateInfo* ci,
                                           VkDescriptorSet* pSets) -> VkResult {
        if (sFailNextAlloc) {
            return VK_ERROR_OUT_OF_POOL_MEMORY;
        }
        const auto* varInfo =
            vk_find_struct<VkDescriptorSetVariableDescriptorCountAllocateInfo>(ci);
        sLastSeenDriverVarCount =
            (varInfo && varInfo->descriptorSetCount > 0 && varInfo->pDescriptorCounts)
                ? varInfo->pDescriptorCounts[0]
                : 0xffffffffu;
        for (uint32_t i = 0; i < ci->descriptorSetCount; ++i) {
            pSets[i] = reinterpret_cast<VkDescriptorSet>(++sNextHandle);
        }
        return VK_SUCCESS;
    };
    deviceVk.vkFreeDescriptorSets = [](VkDevice, VkDescriptorPool, uint32_t,
                                       const VkDescriptorSet*) -> VkResult { return VK_SUCCESS; };
    deviceVk.vkUpdateDescriptorSets = [](VkDevice, uint32_t, const VkWriteDescriptorSet*, uint32_t,
                                         const VkCopyDescriptorSet*) {};

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xe401'0000ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);

    // 1. on_vkCreateDescriptorPool uses mBatchedDescriptorSetUpdateEnabled without requiring
    // m_vkEmulation and mints preallocatedBoxedSets.
    VkDescriptorPoolSize poolSizes[2] = {
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 16},
        {VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 64},
    };
    VkDescriptorPoolCreateInfo poolCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT,
        .maxSets = 3,
        .poolSizeCount = 2,
        .pPoolSizes = poolSizes,
    };
    Boxed<VkDescriptorPool> boxedPool;
    ASSERT_EQ(VK_SUCCESS, peer.createDescriptorPool(boxedDevice, &poolCi, &boxedPool));
    VkDescriptorPool unboxedPool = unbox_VkDescriptorPool(boxedPool);

    uint32_t poolIdCount = 0;
    peer.collectDescriptorPoolIds(&bumpPool, boxedDevice.value(), unboxedPool, &poolIdCount,
                                  nullptr);
    ASSERT_EQ(3u, poolIdCount);
    std::vector<uint64_t> poolIds(poolIdCount, 0);
    peer.collectDescriptorPoolIds(&bumpPool, boxedDevice.value(), unboxedPool, &poolIdCount,
                                  poolIds.data());

    // 2. Unpatched batched guest allocating a variable-count layout via poolId gets a clamped
    // VkDescriptorSetVariableDescriptorCountAllocateInfo accounting for fixed same-type bindings.
    VkDescriptorSetLayoutBinding mixedBindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 4, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 100, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorBindingFlags mixedFlags[2] = {
        0,
        VK_DESCRIPTOR_BINDING_VARIABLE_DESCRIPTOR_COUNT_BIT,
    };
    VkDescriptorSetLayoutBindingFlagsCreateInfo mixedFlagsCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO,
        .bindingCount = 2,
        .pBindingFlags = mixedFlags,
    };
    VkDescriptorSetLayoutCreateInfo mixedLayoutCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .pNext = &mixedFlagsCi,
        .bindingCount = 2,
        .pBindings = mixedBindings,
    };
    Boxed<VkDescriptorSetLayout> boxedMixedLayout;
    ASSERT_EQ(VK_SUCCESS,
              peer.createDescriptorSetLayout(boxedDevice, &mixedLayoutCi, &boxedMixedLayout));
    VkDescriptorSetLayout unboxedMixedLayout = unbox_VkDescriptorSetLayout(boxedMixedLayout);

    // 3. Driver allocation failure does not corrupt pool accounting or mDescriptorSetInfo.
    sFailNextAlloc = true;
    bool didAlloc = true;
    EXPECT_EQ(VK_NULL_HANDLE,
              peer.getOrAllocateDescriptorSetFromPoolAndId(&deviceVk, unboxedDevice, unboxedPool,
                                                           unboxedMixedLayout, poolIds[0],
                                                           /*pendingAlloc=*/1, &didAlloc));
    EXPECT_FALSE(didAlloc);
    EXPECT_EQ(0u, peer.descriptorPoolUsedSets(unboxedPool));
    EXPECT_EQ(0u, peer.descriptorPoolUsedCount(unboxedPool));

    sFailNextAlloc = false;
    VkDescriptorSet fallbackSet = peer.getOrAllocateDescriptorSetFromPoolAndId(
        &deviceVk, unboxedDevice, unboxedPool, unboxedMixedLayout, poolIds[0],
        /*pendingAlloc=*/1, &didAlloc);
    ASSERT_NE(VK_NULL_HANDLE, fallbackSet);
    EXPECT_TRUE(didAlloc);
    EXPECT_EQ(12u, sLastSeenDriverVarCount);
    EXPECT_EQ(16u, peer.descriptorPoolUsedCount(unboxedPool, 0));

    // 4. Zero-count InlineUniformBlock write does not wrap into a higher binding or abort the
    // remaining writes in the batch, and valid InlineUniformBlock copies do not wrap either.
    VkDescriptorSetLayoutBinding iubBindings[2] = {
        {0, VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK, 0, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 2, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo iubLayoutCi = {
        .sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .bindingCount = 2,
        .pBindings = iubBindings,
    };
    Boxed<VkDescriptorSetLayout> boxedIubLayout;
    ASSERT_EQ(VK_SUCCESS,
              peer.createDescriptorSetLayout(boxedDevice, &iubLayoutCi, &boxedIubLayout));
    VkDescriptorSetLayout unboxedIubLayout = unbox_VkDescriptorSetLayout(boxedIubLayout);

    ASSERT_EQ(VK_SUCCESS, peer.freeDescriptorSets(boxedDevice, unboxedPool, 1, &fallbackSet));
    VkDescriptorSet iubSet = peer.getOrAllocateDescriptorSetFromPoolAndId(
        &deviceVk, unboxedDevice, unboxedPool, unboxedIubLayout, poolIds[0], /*pendingAlloc=*/1,
        &didAlloc);
    ASSERT_NE(VK_NULL_HANDLE, iubSet);

    uint8_t iubBytes[4] = {1, 2, 3, 4};
    VkWriteDescriptorSetInlineUniformBlock iubWriteNext = {
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_INLINE_UNIFORM_BLOCK,
        .dataSize = 4,
        .pData = iubBytes,
    };
    VkImageView expectedImg = reinterpret_cast<VkImageView>(0xe499'0001ULL);
    VkDescriptorImageInfo imgInfo = {
        .imageView = expectedImg,
        .imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
    };
    VkWriteDescriptorSet batchWrites[2] = {
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .pNext = &iubWriteNext,
            .dstSet = iubSet,
            .dstBinding = 0,
            .dstArrayElement = 0,
            .descriptorCount = 4,
            .descriptorType = VK_DESCRIPTOR_TYPE_INLINE_UNIFORM_BLOCK,
        },
        {
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            .dstSet = iubSet,
            .dstBinding = 1,
            .dstArrayElement = 1,
            .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
            .pImageInfo = &imgInfo,
        },
    };
    peer.updateDescriptorSets(&bumpPool, boxedDevice, 2, batchWrites, 0, nullptr);
    EXPECT_EQ(0u, peer.sparseBindingWriteCount(iubSet, 0));
    EXPECT_EQ(1u, peer.sparseBindingWriteCount(iubSet, 1));
    EXPECT_TRUE(peer.sparseBindingHasImageView(iubSet, 1, 1, expectedImg));

    peer.destroyDescriptorPool(boxedDevice, unboxedPool);
    delete_VkDescriptorPool(boxedPool);
    peer.destroyDescriptorSetLayout(boxedDevice, unboxedMixedLayout);
    delete_VkDescriptorSetLayout(boxedMixedLayout);
    peer.destroyDescriptorSetLayout(boxedDevice, unboxedIubLayout);
    delete_VkDescriptorSetLayout(boxedIubLayout);
    delete_VkDevice(boxedDevice);
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

class VkDecoderGlobalStateSnapshotImageFlagsTest : public VkDecoderGlobalStateTest {
   protected:
    static constexpr VkImageUsageFlags kTransferUsage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    void initState(bool enableSnapshots) {
        mVk = vkDispatch(!gfxstream::testing::IsGraphicsTestEnvironmentProvidingVulkanDriver());
        ASSERT_NE(mVk, nullptr);

        gfxstream::host::FeatureSet features;
        features.GlDirectMem.setEnabled(true);
        features.VulkanBatchedDescriptorSetUpdate.setEnabled(true);
        features.VulkanSnapshots.setEnabled(enableSnapshots);

        gfxstream::base::setEnvironmentVariable("ANDROID_EMU_VK_NO_CLEANUP", "1");
        mVkEmu = VkEmulation::create(mVk, {}, features);
        ASSERT_NE(mVkEmu, nullptr);

        VkDecoderGlobalState::initialize(mVkEmu.get());
        mState = VkDecoderGlobalState::get();
        ASSERT_NE(mState, nullptr);

        mThreadInfo = std::make_unique<RenderThreadInfoVk>();
        mThreadInfo->ctx_id = 1;
    }

    void SetUp() override {
        mBaselineHandles = sBoxedHandleManager.getHandlesCount();
        sLastCreatedUsage = 0;
        sLastCreatedStencilUsage = 0;
        sLastMemReqUsage = 0;
        sLastMemReqStencilUsage = 0;
        sFormatProps1Calls = 0;
        sFormatProps2Calls = 0;
        sFormatProps2KhrCalls = 0;
        sAllowTransferUsage = true;
        sTransferUnsupportedDrmModifier.reset();
        sFormatProps = {
            .maxExtent = {4096, 4096, 256},
            .maxMipLevels = 12,
            .maxArrayLayers = 256,
            .sampleCounts = VK_SAMPLE_COUNT_1_BIT,
            .maxResourceSize = 1ULL << 30,
        };
        sExternalFeatures =
            VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT | VK_EXTERNAL_MEMORY_FEATURE_IMPORTABLE_BIT;
        sCompatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
        sObservedExternalHandleType = static_cast<VkExternalMemoryHandleTypeFlagBits>(0);
        sObservedFormatListViewCount = 0;
        sObservedDrmModifier = 0;
        sObservedStencilUsage = 0;
        sNextImageId = 0xe100'0000ULL;

        initState(/*enableSnapshots=*/true);
    }

    void TearDown() override {
        VkDecoderGlobalStateTest::TearDown();
        EXPECT_EQ(mBaselineHandles, sBoxedHandleManager.getHandlesCount());
    }

    void createSnapshotRig(uint32_t apiVersion, const std::vector<std::string>& exts) {
        struct ScopedEnumVersionOverride {
            VulkanDispatch* vk = nullptr;
            PFN_vkEnumerateInstanceVersion saved = nullptr;
            ScopedEnumVersionOverride(VulkanDispatch* dispatch, bool disable)
                : vk(disable ? dispatch : nullptr),
                  saved(vk ? vk->vkEnumerateInstanceVersion : nullptr) {
                if (vk) {
                    vk->vkEnumerateInstanceVersion = nullptr;
                }
            }
            ~ScopedEnumVersionOverride() {
                if (vk) {
                    vk->vkEnumerateInstanceVersion = saved;
                }
            }
        };

        std::vector<const char*> extPtrs;
        extPtrs.reserve(exts.size());
        for (const std::string& ext : exts) {
            extPtrs.push_back(ext.c_str());
        }
        const VkApplicationInfo appInfo = {
            .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
            .pApplicationName = "VkDecoderGlobalStateSnapshotImageFlagsTest",
            .applicationVersion = VK_MAKE_VERSION(1, 0, 0),
            .pEngineName = "gfxstream",
            .engineVersion = VK_MAKE_VERSION(1, 0, 0),
            .apiVersion = apiVersion,
        };
        const VkInstanceCreateInfo instanceCi = {
            .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            .pApplicationInfo = &appInfo,
            .enabledExtensionCount = static_cast<uint32_t>(extPtrs.size()),
            .ppEnabledExtensionNames = extPtrs.empty() ? nullptr : extPtrs.data(),
        };
        {
            ScopedEnumVersionOverride overrideEnumVersion(mVk, apiVersion < VK_API_VERSION_1_1);
            ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateInstance(&mPool, kInvalidSnapshotApiCallHandle,
                                                              &instanceCi, nullptr,
                                                              &mBoxedInstance));
        }
        ASSERT_NE(VK_NULL_HANDLE, mBoxedInstance);

        uint32_t physDevCount = 0;
        ASSERT_EQ(VK_SUCCESS,
                  mState->on_vkEnumeratePhysicalDevices(&mPool, kInvalidSnapshotApiCallHandle,
                                                        mBoxedInstance, &physDevCount, nullptr));
        ASSERT_GT(physDevCount, 0u);
        std::vector<VkPhysicalDevice> physDevs(physDevCount, VK_NULL_HANDLE);
        ASSERT_EQ(VK_SUCCESS, mState->on_vkEnumeratePhysicalDevices(
                                  &mPool, kInvalidSnapshotApiCallHandle, mBoxedInstance,
                                  &physDevCount, physDevs.data()));
        mBoxedPhysDev = physDevs[0];
        ASSERT_NE(VK_NULL_HANDLE, mBoxedPhysDev);

        const float queuePriority = 1.0f;
        const VkDeviceQueueCreateInfo queueCi = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            .queueFamilyIndex = 0,
            .queueCount = 1,
            .pQueuePriorities = &queuePriority,
        };
        const VkDeviceCreateInfo deviceCi = {
            .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            .queueCreateInfoCount = 1,
            .pQueueCreateInfos = &queueCi,
        };
        ASSERT_EQ(VK_SUCCESS,
                  mState->on_vkCreateDevice(&mPool, kInvalidSnapshotApiCallHandle, mBoxedPhysDev,
                                            &deviceCi, nullptr, &mBoxedDevice));
        ASSERT_NE(VK_NULL_HANDLE, mBoxedDevice);

        VulkanDispatch* instanceVk = dispatch_VkInstance(Boxed<VkInstance>(mBoxedInstance));
        ASSERT_NE(instanceVk, nullptr);
        instanceVk->vkGetPhysicalDeviceImageFormatProperties =
            [](VkPhysicalDevice, VkFormat, VkImageType, VkImageTiling, VkImageUsageFlags usage,
               VkImageCreateFlags, VkImageFormatProperties* pProps) -> VkResult {
            ++sFormatProps1Calls;
            if (!sAllowTransferUsage && (usage & kTransferUsage) != 0) {
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
            *pProps = sFormatProps;
            return VK_SUCCESS;
        };
        instanceVk->vkGetPhysicalDeviceImageFormatProperties2 = &onGetImageFormatProperties2;
        instanceVk->vkGetPhysicalDeviceImageFormatProperties2KHR = &onGetImageFormatProperties2Khr;

        VulkanDispatch* deviceVk = dispatch_VkDevice(Boxed<VkDevice>(mBoxedDevice));
        ASSERT_NE(deviceVk, nullptr);
        // Device dispatch intentionally leaves physical-device entry points null, matching
        // vkGetDeviceProcAddr behavior per the Vulkan specification.
        deviceVk->vkGetPhysicalDeviceImageFormatProperties = nullptr;
        deviceVk->vkGetPhysicalDeviceImageFormatProperties2 = nullptr;
        deviceVk->vkGetPhysicalDeviceImageFormatProperties2KHR = nullptr;
        deviceVk->vkCreateImage = [](VkDevice, const VkImageCreateInfo* pCreateInfo,
                                     const VkAllocationCallbacks*, VkImage* pImage) -> VkResult {
            sLastCreatedUsage = pCreateInfo->usage;
            sLastCreatedStencilUsage = getStencilUsage(pCreateInfo);
            *pImage = reinterpret_cast<VkImage>(sNextImageId++);
            return VK_SUCCESS;
        };
        deviceVk->vkDestroyImage = [](VkDevice, VkImage, const VkAllocationCallbacks*) {};
        deviceVk->vkGetDeviceImageMemoryRequirements =
            [](VkDevice, const VkDeviceImageMemoryRequirements* pInfo,
               VkMemoryRequirements2* pMemoryRequirements) {
                sLastMemReqUsage = pInfo->pCreateInfo->usage;
                sLastMemReqStencilUsage = getStencilUsage(pInfo->pCreateInfo);
                pMemoryRequirements->memoryRequirements.size =
                    (pInfo->pCreateInfo->usage & kTransferUsage) == kTransferUsage ? 8192 : 4096;
                pMemoryRequirements->memoryRequirements.alignment = 256;
                pMemoryRequirements->memoryRequirements.memoryTypeBits = 0x1;
            };
    }

    VkDevice registerRig(uint32_t apiVersion = VK_API_VERSION_1_1,
                         std::vector<std::string> exts = {}) {
        createSnapshotRig(apiVersion, exts);
        return mBoxedDevice;
    }

    static VkImageCreateInfo makeBaseImageCreateInfo(VkImageUsageFlags usage) {
        return VkImageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = {64, 64, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
    }

    static VkImageUsageFlags getStencilUsage(const VkImageCreateInfo* pCreateInfo) {
        const auto* stencilUsageCi = vk_find_struct<VkImageStencilUsageCreateInfo>(pCreateInfo);
        return stencilUsageCi ? stencilUsageCi->stencilUsage : 0;
    }

    static VkResult handleImageFormatProperties2(const VkPhysicalDeviceImageFormatInfo2* pInfo,
                                                 VkImageFormatProperties2* pProps) {
        std::optional<uint64_t> drmModifier;
        for (const auto* node = reinterpret_cast<const VkBaseInStructure*>(pInfo->pNext); node;
             node = node->pNext) {
            // VkExternalMemoryImageCreateInfo is only valid on VkImageCreateInfo, never on
            // VkPhysicalDeviceImageFormatInfo2.
            EXPECT_NE(VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO, node->sType);
            if (node->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_IMAGE_FORMAT_INFO) {
                sObservedExternalHandleType =
                    reinterpret_cast<const VkPhysicalDeviceExternalImageFormatInfo*>(node)
                        ->handleType;
            } else if (node->sType == VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO) {
                sObservedFormatListViewCount =
                    reinterpret_cast<const VkImageFormatListCreateInfo*>(node)->viewFormatCount;
            } else if (node->sType ==
                       VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_IMAGE_DRM_FORMAT_MODIFIER_INFO_EXT) {
                drmModifier =
                    reinterpret_cast<const VkPhysicalDeviceImageDrmFormatModifierInfoEXT*>(node)
                        ->drmFormatModifier;
                sObservedDrmModifier = *drmModifier;
            } else if (node->sType == VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO) {
                sObservedStencilUsage =
                    reinterpret_cast<const VkImageStencilUsageCreateInfo*>(node)->stencilUsage;
            }
        }
        const bool rejectTransferUsage =
            !sAllowTransferUsage ||
            (drmModifier.has_value() && drmModifier == sTransferUnsupportedDrmModifier);
        if (rejectTransferUsage && (pInfo->usage & kTransferUsage) != 0) {
            return VK_ERROR_FORMAT_NOT_SUPPORTED;
        }
        pProps->imageFormatProperties = sFormatProps;
        if (auto* extProps = vk_find_struct<VkExternalImageFormatProperties>(pProps)) {
            extProps->externalMemoryProperties.externalMemoryFeatures = sExternalFeatures;
            extProps->externalMemoryProperties.compatibleHandleTypes = sCompatibleHandleTypes;
        }
        return VK_SUCCESS;
    }

    static VkResult onGetImageFormatProperties2(VkPhysicalDevice,
                                                const VkPhysicalDeviceImageFormatInfo2* pInfo,
                                                VkImageFormatProperties2* pProps) {
        ++sFormatProps2Calls;
        return handleImageFormatProperties2(pInfo, pProps);
    }

    static VkResult onGetImageFormatProperties2Khr(VkPhysicalDevice,
                                                   const VkPhysicalDeviceImageFormatInfo2* pInfo,
                                                   VkImageFormatProperties2* pProps) {
        ++sFormatProps2KhrCalls;
        return handleImageFormatProperties2(pInfo, pProps);
    }

    uint64_t mBaselineHandles = 0;

    static inline VkImageUsageFlags sLastCreatedUsage = 0;
    static inline VkImageUsageFlags sLastCreatedStencilUsage = 0;
    static inline VkImageUsageFlags sLastMemReqUsage = 0;
    static inline VkImageUsageFlags sLastMemReqStencilUsage = 0;
    static inline int sFormatProps1Calls = 0;
    static inline int sFormatProps2Calls = 0;
    static inline int sFormatProps2KhrCalls = 0;
    static inline bool sAllowTransferUsage = true;
    static inline std::optional<uint64_t> sTransferUnsupportedDrmModifier;
    static inline VkImageFormatProperties sFormatProps = {};
    static inline VkExternalMemoryFeatureFlags sExternalFeatures = 0;
    static inline VkExternalMemoryHandleTypeFlags sCompatibleHandleTypes = 0;
    static inline VkExternalMemoryHandleTypeFlagBits sObservedExternalHandleType =
        static_cast<VkExternalMemoryHandleTypeFlagBits>(0);
    static inline uint32_t sObservedFormatListViewCount = 0;
    static inline uint64_t sObservedDrmModifier = 0;
    static inline VkImageUsageFlags sObservedStencilUsage = 0;
    static inline uint64_t sNextImageId = 0xe100'0000ULL;
};

TEST_F(VkDecoderGlobalStateSnapshotImageFlagsTest,
       UsesInstanceDispatchAndAddsTransferFlagsWhenSupported) {
    VkDevice boxedDevice = registerRig();
    ASSERT_NE(VK_NULL_HANDLE, boxedDevice);
    ASSERT_EQ(nullptr,
              dispatch_VkDevice(Boxed<VkDevice>(boxedDevice))
                  ->vkGetPhysicalDeviceImageFormatProperties);

    VkImageCreateInfo ci = makeBaseImageCreateInfo(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                                   VK_IMAGE_USAGE_SAMPLED_BIT);
    VkImage boxedImage = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage));
    EXPECT_EQ(1, sFormatProps1Calls);
    EXPECT_EQ(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | kTransferUsage,
              sLastCreatedUsage);

    // If transfer usage only supports 1x samples, 4x MSAA images must keep their original usage.
    VkImageCreateInfo msaaCi = ci;
    msaaCi.samples = VK_SAMPLE_COUNT_4_BIT;
    VkImage boxedMsaaImage = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &msaaCi, nullptr, &boxedMsaaImage));
    EXPECT_EQ(2, sFormatProps1Calls);
    EXPECT_EQ(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, sLastCreatedUsage);

    sAllowTransferUsage = false;
    VkImage boxedImageUnsupported = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS,
              mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle, boxedDevice, &ci,
                                       nullptr, &boxedImageUnsupported));
    EXPECT_EQ(3, sFormatProps1Calls);
    EXPECT_EQ(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, sLastCreatedUsage);
}

TEST_F(VkDecoderGlobalStateSnapshotImageFlagsTest,
       SkipsRedundantFormatQueryWhenTransferFlagsAlreadySet) {
    VkDevice boxedDevice = registerRig();
    ASSERT_NE(VK_NULL_HANDLE, boxedDevice);
    VkImageCreateInfo ci =
        makeBaseImageCreateInfo(VK_IMAGE_USAGE_SAMPLED_BIT | kTransferUsage);

    VkImage boxedImage = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage));
    EXPECT_EQ(0, sFormatProps1Calls);
    EXPECT_EQ(0, sFormatProps2Calls);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT | kTransferUsage, sLastCreatedUsage);
}

TEST_F(VkDecoderGlobalStateSnapshotImageFlagsTest,
       QueriesExternalImageFormatProperties2WhenExternalMemoryPresent) {
    VkDevice boxedDevice = registerRig(VK_API_VERSION_1_1);
    ASSERT_NE(VK_NULL_HANDLE, boxedDevice);

    VkExternalMemoryImageCreateInfo extMemCi = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkImageCreateInfo ci = makeBaseImageCreateInfo(VK_IMAGE_USAGE_SAMPLED_BIT);
    ci.pNext = &extMemCi;

    // Driver reports format unsupported for transfer usage with this external handle type.
    sAllowTransferUsage = false;
    VkImage boxedImage1 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage1));
    EXPECT_EQ(0, sFormatProps1Calls);
    EXPECT_EQ(1, sFormatProps2Calls);
    EXPECT_EQ(VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, sObservedExternalHandleType);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT, sLastCreatedUsage);

    // Driver returns VK_SUCCESS, but externalMemoryFeatures == 0 (handle type not usable with
    // transfer usage).
    sAllowTransferUsage = true;
    sExternalFeatures = 0;
    VkImage boxedImage2 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage2));
    EXPECT_EQ(0, sFormatProps1Calls);
    EXPECT_EQ(2, sFormatProps2Calls);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT, sLastCreatedUsage);

    // Driver reports external handle type is importable/exportable and compatible with transfer
    // usage.
    sExternalFeatures = VK_EXTERNAL_MEMORY_FEATURE_EXPORTABLE_BIT;
    sCompatibleHandleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT;
    VkImage boxedImage3 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage3));
    EXPECT_EQ(0, sFormatProps1Calls);
    EXPECT_EQ(3, sFormatProps2Calls);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT | kTransferUsage, sLastCreatedUsage);
}

TEST_F(VkDecoderGlobalStateSnapshotImageFlagsTest,
       UsesImageFormatProperties2KHRAndForwardsCompatiblePNextStructs) {
    VkDevice boxedDevice =
        registerRig(VK_API_VERSION_1_0, {VK_KHR_GET_PHYSICAL_DEVICE_PROPERTIES_2_EXTENSION_NAME});
    ASSERT_NE(VK_NULL_HANDLE, boxedDevice);

    const VkFormat viewFormats[2] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB};
    VkExternalMemoryImageCreateInfo extMemCi = {
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO,
        .pNext = nullptr,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT,
    };
    VkImageFormatListCreateInfo formatListCi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO,
        .pNext = &extMemCi,
        .viewFormatCount = 2,
        .pViewFormats = viewFormats,
    };
    VkImageCreateInfo ci = makeBaseImageCreateInfo(VK_IMAGE_USAGE_SAMPLED_BIT);
    ci.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
    ci.pNext = &formatListCi;

    VkImage boxedImage = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage));
    EXPECT_EQ(0, sFormatProps1Calls);
    EXPECT_EQ(0, sFormatProps2Calls);
    EXPECT_EQ(1, sFormatProps2KhrCalls);
    EXPECT_EQ(2u, sObservedFormatListViewCount);
    EXPECT_EQ(VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT, sObservedExternalHandleType);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT | kTransferUsage, sLastCreatedUsage);
    // Original guest pNext chain must remain intact.
    EXPECT_EQ(&extMemCi, formatListCi.pNext);
}

TEST_F(VkDecoderGlobalStateSnapshotImageFlagsTest,
       MirrorsTransferUsageAdjustmentInGetDeviceImageMemoryRequirements) {
    VkDevice boxedDevice = registerRig();
    ASSERT_NE(VK_NULL_HANDLE, boxedDevice);

    VkImageCreateInfo ci = makeBaseImageCreateInfo(VK_IMAGE_USAGE_SAMPLED_BIT);
    VkDeviceImageMemoryRequirements reqInfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
        .pNext = nullptr,
        .pCreateInfo = &ci,
        .planeAspect = VK_IMAGE_ASPECT_NONE,
    };
    VkMemoryRequirements2 memReqs = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
    };

    mState->on_vkGetDeviceImageMemoryRequirements(&mPool, kInvalidSnapshotApiCallHandle,
                                                  boxedDevice, &reqInfo, &memReqs);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT | kTransferUsage, sLastMemReqUsage);
    EXPECT_EQ(8192u, memReqs.memoryRequirements.size);

    // When driver rejects transfer usage, memory requirements query uses original usage too.
    sAllowTransferUsage = false;
    mState->on_vkGetDeviceImageMemoryRequirements(&mPool, kInvalidSnapshotApiCallHandle,
                                                  boxedDevice, &reqInfo, &memReqs);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT, sLastMemReqUsage);
    EXPECT_EQ(4096u, memReqs.memoryRequirements.size);

    // When snapshots are disabled, no transfer flags are added.
    VkDecoderGlobalStateTest::TearDown();
    mState = nullptr;
    mBoxedPhysDev = VK_NULL_HANDLE;
    sAllowTransferUsage = true;
    ASSERT_NO_FATAL_FAILURE(initState(/*enableSnapshots=*/false));
    boxedDevice = registerRig();
    ASSERT_NE(VK_NULL_HANDLE, boxedDevice);
    mState->on_vkGetDeviceImageMemoryRequirements(&mPool, kInvalidSnapshotApiCallHandle,
                                                  boxedDevice, &reqInfo, &memReqs);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT, sLastMemReqUsage);
    EXPECT_EQ(4096u, memReqs.memoryRequirements.size);
}

TEST_F(VkDecoderGlobalStateSnapshotImageFlagsTest,
       HandlesDrmFormatModifiersAndSkipsUnrecognizedPNextStructs) {
    VkDevice boxedDevice = registerRig();
    ASSERT_NE(VK_NULL_HANDLE, boxedDevice);

    constexpr uint64_t kModifier = 0x0100000000000001ULL;
    VkImageDrmFormatModifierListCreateInfoEXT drmListCi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
        .pNext = nullptr,
        .drmFormatModifierCount = 1,
        .pDrmFormatModifiers = &kModifier,
    };
    VkImageCreateInfo drmCi = makeBaseImageCreateInfo(VK_IMAGE_USAGE_SAMPLED_BIT);
    drmCi.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
    drmCi.pNext = &drmListCi;

    VkImage boxedDrmImage = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &drmCi, nullptr, &boxedDrmImage));
    EXPECT_EQ(0, sFormatProps1Calls);
    EXPECT_EQ(1, sFormatProps2Calls);
    EXPECT_EQ(kModifier, sObservedDrmModifier);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT | kTransferUsage, sLastCreatedUsage);

    // Unrecognized VkImageCreateInfo-only structs (e.g. VkImageSwapchainCreateInfoKHR) fall back
    // conservatively without querying or mutating usage.
    VkImageSwapchainCreateInfoKHR swapchainCi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_SWAPCHAIN_CREATE_INFO_KHR,
        .pNext = nullptr,
        .swapchain = VK_NULL_HANDLE,
    };
    VkImageCreateInfo swapImgCi = makeBaseImageCreateInfo(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    swapImgCi.pNext = &swapchainCi;

    VkImage boxedSwapImage = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS,
              mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle, boxedDevice,
                                       &swapImgCi, nullptr, &boxedSwapImage));
    EXPECT_EQ(0, sFormatProps1Calls);
    EXPECT_EQ(1, sFormatProps2Calls);
    EXPECT_EQ(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, sLastCreatedUsage);
}

TEST_F(VkDecoderGlobalStateSnapshotImageFlagsTest, AddsTransferFlagsToSeparateStencilUsage) {
    VkDevice boxedDevice = registerRig();
    ASSERT_NE(VK_NULL_HANDLE, boxedDevice);

    constexpr VkImageUsageFlags kDepthStencilUsage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    VkImageStencilUsageCreateInfo stencilUsageCi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_STENCIL_USAGE_CREATE_INFO,
        .pNext = nullptr,
        .stencilUsage = kDepthStencilUsage,
    };
    VkImageCreateInfo ci = makeBaseImageCreateInfo(kDepthStencilUsage);
    ci.format = VK_FORMAT_D24_UNORM_S8_UINT;
    ci.pNext = &stencilUsageCi;

    VkImage boxedImage1 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage1));
    EXPECT_EQ(1, sFormatProps2Calls);
    EXPECT_EQ(kDepthStencilUsage | kTransferUsage, sObservedStencilUsage);
    EXPECT_EQ(kDepthStencilUsage | kTransferUsage, sLastCreatedUsage);
    EXPECT_EQ(kDepthStencilUsage | kTransferUsage, sLastCreatedStencilUsage);
    // Original guest pNext chain must remain intact.
    EXPECT_EQ(kDepthStencilUsage, stencilUsageCi.stencilUsage);

    VkDeviceImageMemoryRequirements reqInfo = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_IMAGE_MEMORY_REQUIREMENTS,
        .pNext = nullptr,
        .pCreateInfo = &ci,
        .planeAspect = VK_IMAGE_ASPECT_NONE,
    };
    VkMemoryRequirements2 memReqs = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_REQUIREMENTS_2,
    };
    mState->on_vkGetDeviceImageMemoryRequirements(&mPool, kInvalidSnapshotApiCallHandle,
                                                  boxedDevice, &reqInfo, &memReqs);
    EXPECT_EQ(2, sFormatProps2Calls);
    EXPECT_EQ(kDepthStencilUsage | kTransferUsage, sLastMemReqUsage);
    EXPECT_EQ(kDepthStencilUsage | kTransferUsage, sLastMemReqStencilUsage);

    // The stencil usage still needs the transfer flags when only the depth usage has them.
    ci.usage = kDepthStencilUsage | kTransferUsage;
    VkImage boxedImage2 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage2));
    EXPECT_EQ(3, sFormatProps2Calls);
    EXPECT_EQ(kDepthStencilUsage | kTransferUsage, sLastCreatedUsage);
    EXPECT_EQ(kDepthStencilUsage | kTransferUsage, sLastCreatedStencilUsage);

    // No driver query is needed once all aspects already request the transfer flags.
    stencilUsageCi.stencilUsage = kDepthStencilUsage | kTransferUsage;
    VkImage boxedImage3 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage3));
    EXPECT_EQ(3, sFormatProps2Calls);
    EXPECT_EQ(kDepthStencilUsage | kTransferUsage, sLastCreatedStencilUsage);
}

TEST_F(VkDecoderGlobalStateSnapshotImageFlagsTest, SkipsSparseImagesRequestedWithCreateFlags2) {
    VkDevice boxedDevice = registerRig();
    ASSERT_NE(VK_NULL_HANDLE, boxedDevice);

    VkImageCreateFlags2CreateInfoKHR flags2Ci = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_FLAGS_2_CREATE_INFO_KHR,
        .pNext = nullptr,
        .flags = VK_IMAGE_CREATE_2_SPARSE_BINDING_BIT_KHR,
    };
    VkImageCreateInfo ci = makeBaseImageCreateInfo(VK_IMAGE_USAGE_SAMPLED_BIT);
    ci.pNext = &flags2Ci;

    VkImage boxedSparseImage = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS,
              mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle, boxedDevice, &ci,
                                       nullptr, &boxedSparseImage));
    EXPECT_EQ(0, sFormatProps2Calls);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT, sLastCreatedUsage);

    // Non-sparse 64-bit create flags do not prevent adding the transfer flags.
    flags2Ci.flags = VK_IMAGE_CREATE_2_MUTABLE_FORMAT_BIT_KHR;
    VkImage boxedImage = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage));
    EXPECT_EQ(1, sFormatProps2Calls);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT | kTransferUsage, sLastCreatedUsage);
}

TEST_F(VkDecoderGlobalStateSnapshotImageFlagsTest,
       RequiresAllListedDrmFormatModifiersToSupportTransferFlags) {
    VkDevice boxedDevice = registerRig();
    ASSERT_NE(VK_NULL_HANDLE, boxedDevice);

    const uint64_t modifiers[2] = {0x0100000000000001ULL, 0x0100000000000002ULL};
    VkImageDrmFormatModifierListCreateInfoEXT drmListCi = {
        .sType = VK_STRUCTURE_TYPE_IMAGE_DRM_FORMAT_MODIFIER_LIST_CREATE_INFO_EXT,
        .pNext = nullptr,
        .drmFormatModifierCount = 2,
        .pDrmFormatModifiers = modifiers,
    };
    VkImageCreateInfo ci = makeBaseImageCreateInfo(VK_IMAGE_USAGE_SAMPLED_BIT);
    ci.tiling = VK_IMAGE_TILING_DRM_FORMAT_MODIFIER_EXT;
    ci.pNext = &drmListCi;

    // The driver may select any listed modifier, so a single modifier without transfer support
    // keeps the original usage.
    sTransferUnsupportedDrmModifier = modifiers[1];
    VkImage boxedImage1 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage1));
    EXPECT_EQ(2, sFormatProps2Calls);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT, sLastCreatedUsage);

    sTransferUnsupportedDrmModifier.reset();
    VkImage boxedImage2 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mState->on_vkCreateImage(&mPool, kInvalidSnapshotApiCallHandle,
                                                   boxedDevice, &ci, nullptr, &boxedImage2));
    EXPECT_EQ(4, sFormatProps2Calls);
    EXPECT_EQ(modifiers[1], sObservedDrmModifier);
    EXPECT_EQ(VK_IMAGE_USAGE_SAMPLED_BIT | kTransferUsage, sLastCreatedUsage);
}

class VkDecoderGlobalStateSyncFdFenceTest : public VkDecoderGlobalStateTest {
   protected:
    static constexpr uint64_t kWaitTimeoutNs = 1000ULL * 1000ULL * 1000ULL;

    void SetUp() override {
        mBaselineHandles = sBoxedHandleManager.getHandlesCount();
        VkDecoderGlobalStateTest::SetUp();
        createInstanceAndDevice();
        mUnboxedDev = unbox_VkDevice(Boxed<VkDevice>(mBoxedDevice));

        VulkanDispatch* deviceVk = dispatch_VkDevice(Boxed<VkDevice>(mBoxedDevice));
        ASSERT_NE(deviceVk, nullptr);
        {
            std::lock_guard<std::mutex> lock(sFakeMutex);
            sNextFence = 0xf100'0000ULL;
            sSignaledFences.clear();
            sWaitedFences.clear();
            sDestroyedFences.clear();
            sDestroyedDevices.clear();
            sFakeWaitHook = nullptr;
            sRealDestroyDevice =
                deviceVk->vkDestroyDevice ? deviceVk->vkDestroyDevice : mVk->vkDestroyDevice;
        }

        deviceVk->vkDestroyDevice = &fakeDestroyDevice;
        deviceVk->vkCreateFence = &fakeCreateFence;
        deviceVk->vkDestroyFence = &fakeDestroyFence;
        deviceVk->vkResetFences = &fakeResetFences;
        deviceVk->vkGetFenceStatus = &fakeGetFenceStatus;
        deviceVk->vkWaitForFences = &fakeWaitForFences;
        deviceVk->vkQueueSubmit = &fakeQueueSubmit;
    }

    void TearDown() override {
        VkDecoderGlobalStateTest::TearDown();
        {
            std::lock_guard<std::mutex> lock(sFakeMutex);
            sRealDestroyDevice = nullptr;
        }
        EXPECT_EQ(mBaselineHandles, sBoxedHandleManager.getHandlesCount());
    }

    Boxed<VkFence> createFence(bool exportable, bool signaled) {
        VkExportFenceCreateInfo exportInfo = {
            .sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            .pNext = nullptr,
            .handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        VkFenceCreateInfo createInfo = {
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = exportable ? &exportInfo : nullptr,
            .flags = signaled ? VK_FENCE_CREATE_SIGNALED_BIT : 0u,
        };
        VkFence boxedFence = VK_NULL_HANDLE;
        EXPECT_EQ(VK_SUCCESS, mState->on_vkCreateFence(&mPool, kInvalidSnapshotApiCallHandle,
                                                       mBoxedDevice, &createInfo, nullptr,
                                                       &boxedFence));
        return Boxed<VkFence>(boxedFence);
    }

    // Runs only on_vkDestroyFence, leaving the boxed handle live until delete_VkFence() runs,
    // matching the window in OP_vkDestroyFence after mMutex is released.
    void destroyFenceWithoutDeletingBoxedHandle(Boxed<VkFence> boxedFence) {
        mState->on_vkDestroyFence(&mPool, kInvalidSnapshotApiCallHandle, mBoxedDevice,
                                  try_unbox_VkFence(boxedFence), nullptr);
    }

    // Like the decoder, deletes the boxed handle after the fence is destroyed.
    void destroyFence(Boxed<VkFence> boxedFence) {
        destroyFenceWithoutDeletingBoxedHandle(boxedFence);
        delete_VkFence(boxedFence);
    }

    void destroyDevice() {
        mState->on_vkDestroyDevice(&mPool, kInvalidSnapshotApiCallHandle, mBoxedDevice, nullptr);
        mBoxedDevice = VK_NULL_HANDLE;
    }

    VkResult resetFence(Boxed<VkFence> boxedFence) {
        VkFence fence = unbox_VkFence(boxedFence);
        return mState->on_vkResetFences(&mPool, kInvalidSnapshotApiCallHandle, mBoxedDevice, 1,
                                        &fence);
    }

    void markFenceSubmitted(Boxed<VkFence> boxedFence) {
        VkFence fence = unbox_VkFence(boxedFence);
        signalFence(fence);
        ASSERT_EQ(VK_SUCCESS, mState->on_vkQueueSubmit(&mPool, kInvalidSnapshotApiCallHandle,
                                                       mBoxedQueue, 0, nullptr, fence));
    }

    VkDecoderGlobalState::SyncFdFence acquireSyncFdFence(Boxed<VkFence> boxedFence) {
        return mState->acquireSyncFdFence(boxedFence);
    }

    VkResult waitForSyncFdFence(const VkDecoderGlobalState::SyncFdFence& fence, uint64_t timeout) {
        return mState->waitForSyncFdFence(fence, timeout);
    }

    // Waits on another thread, to fail instead of hanging if the wait does not return.
    VkResult waitWithDeadline(const VkDecoderGlobalState::SyncFdFence& fence, uint64_t timeoutNs) {
        std::promise<VkResult> promise;
        std::future<VkResult> result = promise.get_future();
        std::thread waiter([&] { promise.set_value(waitForSyncFdFence(fence, timeoutNs)); });
        if (result.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
            GFXSTREAM_FATAL("waitForSyncFdFence() did not return.");
        }
        waiter.join();
        return result.get();
    }

    static void signalFence(VkFence fence) {
        std::lock_guard<std::mutex> lock(sFakeMutex);
        sSignaledFences.insert(fence);
    }

    static void setFakeWaitHook(std::function<VkResult(VkFence)> hook) {
        std::lock_guard<std::mutex> lock(sFakeMutex);
        sFakeWaitHook = std::move(hook);
    }

    static std::vector<VkFence> waitedFences() {
        std::lock_guard<std::mutex> lock(sFakeMutex);
        return sWaitedFences;
    }

    static std::vector<VkFence> destroyedFences() {
        std::lock_guard<std::mutex> lock(sFakeMutex);
        return sDestroyedFences;
    }

    static std::vector<VkDevice> destroyedDevices() {
        std::lock_guard<std::mutex> lock(sFakeMutex);
        return sDestroyedDevices;
    }

    static void fakeDestroyDevice(VkDevice device, const VkAllocationCallbacks* pAllocator) {
        PFN_vkDestroyDevice realDestroy = nullptr;
        {
            std::lock_guard<std::mutex> lock(sFakeMutex);
            sDestroyedDevices.push_back(device);
            realDestroy = sRealDestroyDevice;
        }
        if (realDestroy) {
            realDestroy(device, pAllocator);
        }
    }

    static VkResult fakeCreateFence(VkDevice, const VkFenceCreateInfo* pCreateInfo,
                                    const VkAllocationCallbacks*, VkFence* pFence) {
        std::lock_guard<std::mutex> lock(sFakeMutex);
        *pFence = reinterpret_cast<VkFence>(sNextFence++);
        if (pCreateInfo->flags & VK_FENCE_CREATE_SIGNALED_BIT) {
            sSignaledFences.insert(*pFence);
        }
        return VK_SUCCESS;
    }

    static void fakeDestroyFence(VkDevice, VkFence fence, const VkAllocationCallbacks*) {
        std::lock_guard<std::mutex> lock(sFakeMutex);
        sSignaledFences.erase(fence);
        sDestroyedFences.push_back(fence);
    }

    static VkResult fakeResetFences(VkDevice, uint32_t fenceCount, const VkFence* pFences) {
        std::lock_guard<std::mutex> lock(sFakeMutex);
        for (uint32_t i = 0; i < fenceCount; ++i) {
            sSignaledFences.erase(pFences[i]);
        }
        return VK_SUCCESS;
    }

    static VkResult fakeGetFenceStatus(VkDevice, VkFence fence) {
        std::lock_guard<std::mutex> lock(sFakeMutex);
        return sSignaledFences.count(fence) ? VK_SUCCESS : VK_NOT_READY;
    }

    static VkResult fakeWaitForFences(VkDevice, uint32_t fenceCount, const VkFence* pFences,
                                      VkBool32, uint64_t) {
        std::function<VkResult(VkFence)> waitHook;
        {
            std::lock_guard<std::mutex> lock(sFakeMutex);
            for (uint32_t i = 0; i < fenceCount; ++i) {
                sWaitedFences.push_back(pFences[i]);
            }
            waitHook = sFakeWaitHook;
        }
        if (waitHook && fenceCount > 0) {
            return waitHook(pFences[0]);
        }
        return VK_SUCCESS;
    }

    static VkResult fakeQueueSubmit(VkQueue, uint32_t, const VkSubmitInfo*, VkFence) {
        return VK_SUCCESS;
    }

    uint64_t mBaselineHandles = 0;
    VkDevice mUnboxedDev = VK_NULL_HANDLE;

    static inline std::mutex sFakeMutex;
    static inline uint64_t sNextFence = 0xf100'0000ULL;
    static inline std::unordered_set<VkFence> sSignaledFences;
    static inline std::vector<VkFence> sWaitedFences;
    static inline std::vector<VkFence> sDestroyedFences;
    static inline std::vector<VkDevice> sDestroyedDevices;
    static inline std::function<VkResult(VkFence)> sFakeWaitHook;
    static inline PFN_vkDestroyDevice sRealDestroyDevice = nullptr;
};

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, ExportedFenceIsNotRecycledUntilItsWaitsComplete) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/true);
    const VkFence exportedFence = unbox_VkFence(boxedFence);

    // Exported twice before the guest destroys it, which puts it into the recycling pool.
    const auto syncFdFence1 = acquireSyncFdFence(boxedFence);
    const auto syncFdFence2 = acquireSyncFdFence(boxedFence);
    EXPECT_EQ(exportedFence, syncFdFence1.fence);
    EXPECT_EQ(exportedFence, syncFdFence2.fence);
    destroyFence(boxedFence);

    Boxed<VkFence> boxedFence2 = createFence(/*exportable=*/true, /*signaled=*/true);
    EXPECT_NE(exportedFence, unbox_VkFence(boxedFence2));

    EXPECT_EQ(VK_SUCCESS, waitWithDeadline(syncFdFence1, kWaitTimeoutNs));
    Boxed<VkFence> boxedFence3 = createFence(/*exportable=*/true, /*signaled=*/true);
    EXPECT_NE(exportedFence, unbox_VkFence(boxedFence3));

    EXPECT_EQ(VK_SUCCESS, waitWithDeadline(syncFdFence2, kWaitTimeoutNs));
    EXPECT_THAT(waitedFences(), ::testing::ElementsAre(exportedFence, exportedFence));

    Boxed<VkFence> boxedFence4 = createFence(/*exportable=*/true, /*signaled=*/true);
    EXPECT_EQ(exportedFence, unbox_VkFence(boxedFence4));

    destroyFence(boxedFence2);
    destroyFence(boxedFence3);
    destroyFence(boxedFence4);
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, WaitUsesExportedFenceWhenGuestResetsIt) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/false);
    const VkFence exportedFence = unbox_VkFence(boxedFence);
    markFenceSubmitted(boxedFence);

    const auto syncFdFence = acquireSyncFdFence(boxedFence);
    ASSERT_EQ(exportedFence, syncFdFence.fence);

    // Resetting an exportable fence points its boxed handle at a replacement fence, which is not
    // waitable until it is submitted.
    ASSERT_EQ(VK_SUCCESS, resetFence(boxedFence));
    ASSERT_NE(exportedFence, unbox_VkFence(boxedFence));
    signalFence(exportedFence);

    EXPECT_EQ(VK_SUCCESS, waitWithDeadline(syncFdFence, kWaitTimeoutNs));
    EXPECT_THAT(waitedFences(), ::testing::ElementsAre(exportedFence));

    destroyFence(boxedFence);
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, WaitForFenceThatIsNeverSubmittedTimesOut) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/false);
    const auto syncFdFence = acquireSyncFdFence(boxedFence);
    ASSERT_NE(VK_NULL_HANDLE, syncFdFence.fence);

    EXPECT_EQ(VK_TIMEOUT, waitWithDeadline(syncFdFence, /*timeoutNs=*/10'000'000));
    EXPECT_THAT(waitedFences(), ::testing::IsEmpty());

    destroyFence(boxedFence);
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, WaitStartsWhenFenceIsSubmittedAfterExport) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/false);
    const auto syncFdFence = acquireSyncFdFence(boxedFence);
    ASSERT_NE(VK_NULL_HANDLE, syncFdFence.fence);

    // The export can be processed before the submission that signals the fence.
    std::promise<VkResult> promise;
    std::future<VkResult> result = promise.get_future();
    std::thread waiter(
        [&] { promise.set_value(waitForSyncFdFence(syncFdFence, 30 * kWaitTimeoutNs)); });
    EXPECT_EQ(std::future_status::timeout, result.wait_for(std::chrono::milliseconds(50)));

    markFenceSubmitted(boxedFence);
    EXPECT_EQ(std::future_status::ready, result.wait_for(std::chrono::seconds(10)));
    waiter.join();
    EXPECT_EQ(VK_SUCCESS, result.get());
    EXPECT_THAT(waitedFences(), ::testing::ElementsAre(syncFdFence.fence));

    destroyFence(boxedFence);
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, FencesThatCannotBeResolvedAreNotWaitedOn) {
    auto syncFdFence = acquireSyncFdFence(Boxed<VkFence>());
    EXPECT_EQ(VK_NULL_HANDLE, syncFdFence.fence);
    EXPECT_EQ(VK_SUCCESS, waitForSyncFdFence(syncFdFence, kWaitTimeoutNs));

    Boxed<VkFence> boxedFence = createFence(/*exportable=*/false, /*signaled=*/true);
    syncFdFence = acquireSyncFdFence(boxedFence);
    EXPECT_EQ(VK_NULL_HANDLE, syncFdFence.fence);
    EXPECT_EQ(VK_SUCCESS, waitForSyncFdFence(syncFdFence, kWaitTimeoutNs));
    destroyFence(boxedFence);

    // Destroyed by the guest before the export was processed.
    boxedFence = createFence(/*exportable=*/true, /*signaled=*/true);
    destroyFence(boxedFence);
    syncFdFence = acquireSyncFdFence(boxedFence);
    EXPECT_EQ(VK_NULL_HANDLE, syncFdFence.fence);
    EXPECT_EQ(VK_SUCCESS, waitForSyncFdFence(syncFdFence, kWaitTimeoutNs));

    EXPECT_THAT(waitedFences(), ::testing::IsEmpty());
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, PendingWaitSkipsFenceOfDestroyedDevice) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/true);
    const VkFence exportedFence = unbox_VkFence(boxedFence);
    const auto syncFdFence = acquireSyncFdFence(boxedFence);
    ASSERT_EQ(exportedFence, syncFdFence.fence);
    destroyFence(boxedFence);

    destroyDevice();
    EXPECT_THAT(destroyedFences(), ::testing::Contains(exportedFence));

    EXPECT_EQ(VK_SUCCESS, waitForSyncFdFence(syncFdFence, kWaitTimeoutNs));
    EXPECT_THAT(waitedFences(), ::testing::IsEmpty());
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, ConcurrentWaitsWhileGuestRecyclesFences) {
    constexpr int kIterations = 200;
    constexpr int kWaiterCount = 2;

    std::mutex queueMutex;
    std::condition_variable queueCv;
    std::deque<VkDecoderGlobalState::SyncFdFence> queue;
    bool exportsDone = false;

    // Exported host fences whose wait has not started yet. Their pins are held for longer than
    // this, so new guest fences must never get one of them.
    std::mutex queuedMutex;
    std::unordered_map<VkFence, int> queuedFences;
    std::atomic<int> recycledWhileQueued{0};
    std::atomic<int> failedWaits{0};

    std::atomic<bool> start{false};
    std::vector<std::thread> waiters;
    for (int i = 0; i < kWaiterCount; ++i) {
        waiters.emplace_back([&] {
            while (!start.load()) {
                std::this_thread::yield();
            }
            while (true) {
                VkDecoderGlobalState::SyncFdFence syncFdFence;
                {
                    std::unique_lock<std::mutex> lock(queueMutex);
                    queueCv.wait(lock, [&] { return exportsDone || !queue.empty(); });
                    if (queue.empty()) {
                        return;
                    }
                    syncFdFence = queue.front();
                    queue.pop_front();
                }
                {
                    std::lock_guard<std::mutex> lock(queuedMutex);
                    if (--queuedFences[syncFdFence.fence] == 0) {
                        queuedFences.erase(syncFdFence.fence);
                    }
                }
                if (waitForSyncFdFence(syncFdFence, kWaitTimeoutNs) != VK_SUCCESS) {
                    ++failedWaits;
                }
            }
        });
    }

    start = true;
    for (int i = 0; i < kIterations; ++i) {
        Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/true);
        {
            std::lock_guard<std::mutex> lock(queuedMutex);
            if (queuedFences.count(unbox_VkFence(boxedFence))) {
                ++recycledWhileQueued;
            }
        }

        const auto syncFdFence = acquireSyncFdFence(boxedFence);
        EXPECT_NE(VK_NULL_HANDLE, syncFdFence.fence);
        {
            std::lock_guard<std::mutex> lock(queuedMutex);
            ++queuedFences[syncFdFence.fence];
        }
        {
            std::lock_guard<std::mutex> lock(queueMutex);
            queue.push_back(syncFdFence);
        }
        queueCv.notify_one();

        if (i % 2) {
            // Reset, then resubmitted and completed before being destroyed.
            EXPECT_EQ(VK_SUCCESS, resetFence(boxedFence));
            {
                std::lock_guard<std::mutex> lock(queuedMutex);
                if (queuedFences.count(unbox_VkFence(boxedFence))) {
                    ++recycledWhileQueued;
                }
            }
            markFenceSubmitted(boxedFence);
            signalFence(unbox_VkFence(boxedFence));
        }
        destroyFence(boxedFence);
    }
    {
        std::lock_guard<std::mutex> lock(queueMutex);
        exportsDone = true;
    }
    queueCv.notify_all();
    for (auto& waiter : waiters) {
        waiter.join();
    }

    EXPECT_EQ(0, recycledWhileQueued.load());
    EXPECT_EQ(0, failedWaits.load());
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, DestroyedFenceCannotBeAcquiredBeforeBoxedHandleIsDeleted) {
    Boxed<VkFence> boxedFence1 = createFence(/*exportable=*/true, /*signaled=*/true);
    const VkFence hostFence = unbox_VkFence(boxedFence1);

    // OP_vkDestroyFence releases mMutex inside on_vkDestroyFence before calling delete_VkFence.
    destroyFenceWithoutDeletingBoxedHandle(boxedFence1);

    EXPECT_EQ(VK_NULL_HANDLE, acquireSyncFdFence(boxedFence1).fence);

    // Another thread can recycle hostFence for a new guest fence before boxedFence1 is deleted.
    Boxed<VkFence> boxedFence2 = createFence(/*exportable=*/true, /*signaled=*/true);
    EXPECT_EQ(hostFence, unbox_VkFence(boxedFence2));
    EXPECT_EQ(VK_NULL_HANDLE, acquireSyncFdFence(boxedFence1).fence);

    delete_VkFence(boxedFence1);
    EXPECT_EQ(boxedFence2, unboxed_to_boxed_non_dispatchable_VkFence(hostFence));

    const auto syncFdFence2 = acquireSyncFdFence(boxedFence2);
    EXPECT_EQ(hostFence, syncFdFence2.fence);
    EXPECT_EQ(VK_SUCCESS, waitWithDeadline(syncFdFence2, kWaitTimeoutNs));

    destroyFence(boxedFence2);
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, DeviceDestroyCancelsInFlightUnsubmittedFenceWait) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/false);
    const VkFence exportedFence = unbox_VkFence(boxedFence);
    const auto syncFdFence = acquireSyncFdFence(boxedFence);
    ASSERT_EQ(exportedFence, syncFdFence.fence);

    std::promise<VkResult> promise;
    std::future<VkResult> result = promise.get_future();
    std::thread waiter(
        [&] { promise.set_value(waitForSyncFdFence(syncFdFence, 30 * kWaitTimeoutNs)); });
    EXPECT_EQ(std::future_status::timeout, result.wait_for(std::chrono::milliseconds(50)));

    destroyDevice();

    EXPECT_EQ(std::future_status::ready, result.wait_for(std::chrono::seconds(5)));
    waiter.join();
    EXPECT_EQ(VK_SUCCESS, result.get());
    EXPECT_THAT(waitedFences(), ::testing::IsEmpty());
    EXPECT_THAT(destroyedFences(), ::testing::Contains(exportedFence));
    EXPECT_THAT(destroyedDevices(), ::testing::ElementsAre(mUnboxedDev));
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, DeviceDestroyDrainsInFlightDriverFenceWait) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/true);
    const VkFence exportedFence = unbox_VkFence(boxedFence);
    const auto syncFdFence = acquireSyncFdFence(boxedFence);
    ASSERT_EQ(exportedFence, syncFdFence.fence);

    std::promise<void> enteredDriverWait;
    std::future<void> enteredDriverWaitFuture = enteredDriverWait.get_future();
    std::promise<void> allowDriverWaitToReturn;
    std::shared_future<void> allowDriverWaitFuture = allowDriverWaitToReturn.get_future().share();
    setFakeWaitHook([&](VkFence) {
        enteredDriverWait.set_value();
        allowDriverWaitFuture.wait();
        return VK_SUCCESS;
    });

    std::promise<VkResult> waitResultPromise;
    std::future<VkResult> waitResult = waitResultPromise.get_future();
    std::thread waiter(
        [&] { waitResultPromise.set_value(waitForSyncFdFence(syncFdFence, kWaitTimeoutNs)); });
    EXPECT_EQ(std::future_status::ready,
              enteredDriverWaitFuture.wait_for(std::chrono::seconds(5)));

    const VkDevice boxedDevice = mBoxedDevice;
    std::promise<void> destroyDonePromise;
    std::future<void> destroyDone = destroyDonePromise.get_future();
    std::thread destroyer([&] {
        destroyDevice();
        destroyDonePromise.set_value();
    });

    // While vkWaitForFences is in flight, neither the fence, device, nor dispatch may be destroyed.
    EXPECT_EQ(std::future_status::timeout, destroyDone.wait_for(std::chrono::milliseconds(50)));
    EXPECT_THAT(destroyedFences(), ::testing::IsEmpty());
    EXPECT_THAT(destroyedDevices(), ::testing::IsEmpty());
    EXPECT_NE(nullptr, dispatch_VkDevice(Boxed<VkDevice>(boxedDevice)));

    allowDriverWaitToReturn.set_value();

    EXPECT_EQ(std::future_status::ready, waitResult.wait_for(std::chrono::seconds(5)));
    EXPECT_EQ(std::future_status::ready, destroyDone.wait_for(std::chrono::seconds(5)));
    waiter.join();
    destroyer.join();

    EXPECT_EQ(VK_SUCCESS, waitResult.get());
    EXPECT_THAT(destroyedFences(), ::testing::Contains(exportedFence));
    EXPECT_THAT(destroyedDevices(), ::testing::ElementsAre(mUnboxedDev));
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, DeviceDestroyCancelsStepPollingDriverFenceWait) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/false);
    const VkFence exportedFence = unbox_VkFence(boxedFence);
    markFenceSubmitted(boxedFence);
    const auto syncFdFence = acquireSyncFdFence(boxedFence);
    ASSERT_EQ(exportedFence, syncFdFence.fence);

    std::atomic<bool> enteredDriverWait{false};
    setFakeWaitHook([&](VkFence) {
        enteredDriverWait = true;
        return VK_TIMEOUT;
    });

    std::promise<VkResult> waitResultPromise;
    std::future<VkResult> waitResult = waitResultPromise.get_future();
    std::thread waiter([&] {
        waitResultPromise.set_value(waitForSyncFdFence(syncFdFence, 30 * kWaitTimeoutNs));
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!enteredDriverWait.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    EXPECT_TRUE(enteredDriverWait.load());

    destroyDevice();

    EXPECT_EQ(std::future_status::ready, waitResult.wait_for(std::chrono::seconds(5)));
    waiter.join();
    EXPECT_EQ(VK_SUCCESS, waitResult.get());
    EXPECT_THAT(destroyedFences(), ::testing::Contains(exportedFence));
    EXPECT_THAT(destroyedDevices(), ::testing::ElementsAre(mUnboxedDev));
}

TEST(VkDecoderGlobalStateCmdBindDescriptorSetsTest,
     GuestVulkanOnlySkipsAllDescriptorSetsAndGraphicsTracking) {
    VkDecoderGlobalStateTestPeer peer;
    peer.setGuestVulkanOnly(true);

    static int sBindCalls = 0;
    sBindCalls = 0;
    VulkanDispatch deviceVk = {};
    deviceVk.vkCmdBindDescriptorSets = [](VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout,
                                          uint32_t, uint32_t, const VkDescriptorSet*, uint32_t,
                                          const uint32_t*) { ++sBindCalls; };

    VkCommandBuffer unboxedCmdBuf = reinterpret_cast<VkCommandBuffer>(0xc001'0000ULL);
    Boxed<VkCommandBuffer> boxedCmdBuf = new_boxed_VkCommandBuffer(unboxedCmdBuf, &deviceVk);
    peer.registerCommandBuffer(unboxedCmdBuf, boxedCmdBuf);

    VkPipelineLayout graphicsLayout = reinterpret_cast<VkPipelineLayout>(0xc002'0000ULL);
    VkPipelineLayout computeLayout = reinterpret_cast<VkPipelineLayout>(0xc003'0000ULL);
    VkDescriptorSet graphicsSet = reinterpret_cast<VkDescriptorSet>(0xc004'0000ULL);
    VkDescriptorSet computeSet = reinterpret_cast<VkDescriptorSet>(0xc005'0000ULL);
    uint32_t dynamicOffset = 64;

    peer.cmdBindDescriptorSets(boxedCmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsLayout,
                               /*firstSet=*/0, /*descriptorSetCount=*/1, &graphicsSet,
                               /*dynamicOffsetCount=*/1, &dynamicOffset);
    EXPECT_EQ(1, sBindCalls);
    CommandBufferInfo info = peer.commandBufferInfo(unboxedCmdBuf);
    EXPECT_TRUE(info.allDescriptorSets.empty());
    EXPECT_EQ(VK_NULL_HANDLE, info.descriptorLayout);
    EXPECT_TRUE(info.currentDescriptorSets.empty());
    EXPECT_TRUE(info.dynamicOffsets.empty());

    peer.cmdBindDescriptorSets(boxedCmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, computeLayout,
                               /*firstSet=*/2, /*descriptorSetCount=*/1, &computeSet,
                               /*dynamicOffsetCount=*/1, &dynamicOffset);
    EXPECT_EQ(2, sBindCalls);
    info = peer.commandBufferInfo(unboxedCmdBuf);
    EXPECT_TRUE(info.allDescriptorSets.empty());
    EXPECT_EQ(computeLayout, info.descriptorLayout);
    EXPECT_EQ(2u, info.firstSet);
    EXPECT_THAT(info.currentDescriptorSets, ::testing::ElementsAre(computeSet));
    EXPECT_THAT(info.dynamicOffsets, ::testing::ElementsAre(dynamicOffset));

    delete_VkCommandBuffer(boxedCmdBuf);
}

TEST(VkDecoderGlobalStateCmdBindDescriptorSetsTest,
     DefaultModeTracksAllDescriptorSetsForGraphicsAndCompute) {
    VkDecoderGlobalStateTestPeer peer;
    peer.setGuestVulkanOnly(false);

    static int sBindCalls = 0;
    sBindCalls = 0;
    VulkanDispatch deviceVk = {};
    deviceVk.vkCmdBindDescriptorSets = [](VkCommandBuffer, VkPipelineBindPoint, VkPipelineLayout,
                                          uint32_t, uint32_t, const VkDescriptorSet*, uint32_t,
                                          const uint32_t*) { ++sBindCalls; };

    VkCommandBuffer unboxedCmdBuf = reinterpret_cast<VkCommandBuffer>(0xc011'0000ULL);
    Boxed<VkCommandBuffer> boxedCmdBuf = new_boxed_VkCommandBuffer(unboxedCmdBuf, &deviceVk);
    peer.registerCommandBuffer(unboxedCmdBuf, boxedCmdBuf);

    VkPipelineLayout graphicsLayout = reinterpret_cast<VkPipelineLayout>(0xc012'0000ULL);
    VkPipelineLayout computeLayout = reinterpret_cast<VkPipelineLayout>(0xc013'0000ULL);
    VkDescriptorSet graphicsSet = reinterpret_cast<VkDescriptorSet>(0xc014'0000ULL);
    VkDescriptorSet computeSet = reinterpret_cast<VkDescriptorSet>(0xc015'0000ULL);
    uint32_t dynamicOffset = 128;

    peer.cmdBindDescriptorSets(boxedCmdBuf, VK_PIPELINE_BIND_POINT_GRAPHICS, graphicsLayout,
                               /*firstSet=*/1, /*descriptorSetCount=*/1, &graphicsSet,
                               /*dynamicOffsetCount=*/1, &dynamicOffset);
    EXPECT_EQ(1, sBindCalls);
    CommandBufferInfo info = peer.commandBufferInfo(unboxedCmdBuf);
    EXPECT_THAT(info.allDescriptorSets, ::testing::UnorderedElementsAre(graphicsSet));
    EXPECT_EQ(VK_NULL_HANDLE, info.descriptorLayout);
    EXPECT_TRUE(info.currentDescriptorSets.empty());
    EXPECT_TRUE(info.dynamicOffsets.empty());

    peer.cmdBindDescriptorSets(boxedCmdBuf, VK_PIPELINE_BIND_POINT_COMPUTE, computeLayout,
                               /*firstSet=*/3, /*descriptorSetCount=*/1, &computeSet,
                               /*dynamicOffsetCount=*/1, &dynamicOffset);
    EXPECT_EQ(2, sBindCalls);
    info = peer.commandBufferInfo(unboxedCmdBuf);
    EXPECT_THAT(info.allDescriptorSets,
                ::testing::UnorderedElementsAre(graphicsSet, computeSet));
    EXPECT_EQ(computeLayout, info.descriptorLayout);
    EXPECT_EQ(3u, info.firstSet);
    EXPECT_THAT(info.currentDescriptorSets, ::testing::ElementsAre(computeSet));
    EXPECT_THAT(info.dynamicOffsets, ::testing::ElementsAre(dynamicOffset));

    delete_VkCommandBuffer(boxedCmdBuf);
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, AcquireSyncFdFenceRejectsSemaphoreHandle) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/true);
    const VkFence exportedFence = unbox_VkFence(boxedFence);

    // Positive control: the exportable fence is registered in mSyncFdFencePins and resolves.
    const auto validSyncFdFence = acquireSyncFdFence(boxedFence);
    ASSERT_EQ(exportedFence, validSyncFdFence.fence);
    EXPECT_EQ(VK_SUCCESS, waitWithDeadline(validSyncFdFence, kWaitTimeoutNs));

    // Mint a VkSemaphore sharing the exact same numeric host handle value as the still-pinned
    // VkFence (as can happen on index-based Vulkan drivers).
    Boxed<VkSemaphore> boxedSemaphore = new_boxed(reinterpret_cast<VkSemaphore>(exportedFence));
    EXPECT_EQ(boxedFence, unboxed_to_boxed(exportedFence));
    EXPECT_EQ(boxedSemaphore, unboxed_to_boxed(reinterpret_cast<VkSemaphore>(exportedFence)));

    // Passing the semaphore's raw boxed bits down the fence export path must be rejected by its
    // runtime type tag without acquiring a pin or queuing a wait.
    const auto wrongTypeSyncFdFence =
        acquireSyncFdFence(Boxed<VkFence>::fromRaw(boxedSemaphore.toRaw()));
    EXPECT_EQ(VK_NULL_HANDLE, wrongTypeSyncFdFence.fence);

    delete_boxed(boxedSemaphore);
    destroyFence(boxedFence);
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, UnsubmittedFenceIsReusedAcrossRepeatedResets) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/false);
    const VkFence fence1 = unbox_VkFence(boxedFence);

    // First reset swaps out fence1 (pool is empty) and pools it as idle unsignaled.
    ASSERT_EQ(VK_SUCCESS, resetFence(boxedFence));
    const VkFence fence2 = unbox_VkFence(boxedFence);
    EXPECT_NE(fence1, fence2);

    // Subsequent resets ping-pong between fence1 and fence2 without allocating new host fences.
    for (int i = 0; i < 10; ++i) {
        ASSERT_EQ(VK_SUCCESS, resetFence(boxedFence));
        EXPECT_EQ((i % 2 == 0) ? fence1 : fence2, unbox_VkFence(boxedFence));
    }

    destroyFence(boxedFence);
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, DestroyedUnsubmittedFenceReusedOnlyForUnsignaledCreate) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/false);
    const VkFence unsubmittedFence = unbox_VkFence(boxedFence);
    destroyFence(boxedFence);

    // Signaled create cannot reuse an unsignaled fence.
    Boxed<VkFence> signaledFence = createFence(/*exportable=*/true, /*signaled=*/true);
    EXPECT_NE(unsubmittedFence, unbox_VkFence(signaledFence));

    // Unsignaled create reuses the pooled idle unsignaled fence.
    Boxed<VkFence> unsignaledFence = createFence(/*exportable=*/true, /*signaled=*/false);
    EXPECT_EQ(unsubmittedFence, unbox_VkFence(unsignaledFence));

    destroyFence(signaledFence);
    destroyFence(unsignaledFence);
}

TEST_F(VkDecoderGlobalStateSyncFdFenceTest, UnsubmittedFenceWithPendingWaitNotRecycledEarly) {
    Boxed<VkFence> boxedFence = createFence(/*exportable=*/true, /*signaled=*/false);
    const VkFence exportedFence = unbox_VkFence(boxedFence);
    const auto syncFdFence = acquireSyncFdFence(boxedFence);
    ASSERT_EQ(exportedFence, syncFdFence.fence);

    // Destroy while unsubmitted and pinned by an outstanding sync fd wait.
    destroyFence(boxedFence);

    Boxed<VkFence> boxedFence2 = createFence(/*exportable=*/true, /*signaled=*/false);
    EXPECT_NE(exportedFence, unbox_VkFence(boxedFence2));

    // Once the wait finishes (times out because never submitted), the fence can be reused.
    EXPECT_EQ(VK_TIMEOUT, waitWithDeadline(syncFdFence, /*timeoutNs=*/10'000'000));
    Boxed<VkFence> boxedFence3 = createFence(/*exportable=*/true, /*signaled=*/false);
    EXPECT_EQ(exportedFence, unbox_VkFence(boxedFence3));

    destroyFence(boxedFence2);
    destroyFence(boxedFence3);
}

class VkDecoderGlobalStateShadowImageBindPeerTest : public ::testing::Test {
   protected:
    static constexpr VkImageUsageFlags kTransferUsage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    void SetUp() override {
        mBaselineHandles = sBoxedHandleManager.getHandlesCount();
        sLastCreatedUsage = 0;
        sNextImageId = 0xe100'0000ULL;
        sFormatProps = {
            .maxExtent = {4096, 4096, 256},
            .maxMipLevels = 12,
            .maxArrayLayers = 256,
            .sampleCounts = VK_SAMPLE_COUNT_1_BIT,
            .maxResourceSize = 1ULL << 30,
        };

        mInstanceVk.vkDestroyInstance = [](VkInstance, const VkAllocationCallbacks*) {};
        mDeviceVk.vkDestroyDevice = [](VkDevice, const VkAllocationCallbacks*) {};
        mDeviceVk.vkDeviceWaitIdle = [](VkDevice) -> VkResult { return VK_SUCCESS; };
        mDeviceVk.vkCreateImage = [](VkDevice, const VkImageCreateInfo* pCreateInfo,
                                     const VkAllocationCallbacks*, VkImage* pImage) -> VkResult {
            sLastCreatedUsage = pCreateInfo->usage;
            *pImage = reinterpret_cast<VkImage>(sNextImageId++);
            return VK_SUCCESS;
        };
        mDeviceVk.vkDestroyImage = [](VkDevice, VkImage, const VkAllocationCallbacks*) {};
        mDeviceVk.vkDestroyDescriptorSetLayout =
            [](VkDevice, VkDescriptorSetLayout, const VkAllocationCallbacks*) {};
        mDeviceVk.vkDestroyPipelineLayout =
            [](VkDevice, VkPipelineLayout, const VkAllocationCallbacks*) {};
        mInstanceVk.vkGetPhysicalDeviceImageFormatProperties =
            [](VkPhysicalDevice, VkFormat, VkImageType, VkImageTiling, VkImageUsageFlags,
               VkImageCreateFlags, VkImageFormatProperties* pProps) -> VkResult {
            *pProps = sFormatProps;
            return VK_SUCCESS;
        };
        mPeer.setSnapshotsEnabled(true);
    }

    void TearDown() override {
        InstanceObjects instanceObjects = mPeer.extractInstanceObjectsForCleanupTest(mUnboxedInst);
        mPeer.destroyInstanceObjects(instanceObjects);
        EXPECT_EQ(mBaselineHandles, sBoxedHandleManager.getHandlesCount());
    }

    VkDevice registerRig() {
        return mPeer.registerSnapshotImageTestRig(&mGlobalVk, &mInstanceVk, &mDeviceVk,
                                                  mUnboxedInst, mUnboxedPhysDev, mUnboxedDev,
                                                  VK_API_VERSION_1_1);
    }

    static VkImageCreateInfo makeBaseImageCreateInfo(VkImageUsageFlags usage) {
        return VkImageCreateInfo{
            .sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .imageType = VK_IMAGE_TYPE_2D,
            .format = VK_FORMAT_R8G8B8A8_UNORM,
            .extent = {64, 64, 1},
            .mipLevels = 1,
            .arrayLayers = 1,
            .samples = VK_SAMPLE_COUNT_1_BIT,
            .tiling = VK_IMAGE_TILING_OPTIMAL,
            .usage = usage,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED,
        };
    }

    VkDecoderGlobalStateTestPeer mPeer;
    VulkanDispatch mGlobalVk = {};
    VulkanDispatch mInstanceVk = {};
    VulkanDispatch mDeviceVk = {};
    gfxstream::base::BumpPool mPool;
    uint64_t mBaselineHandles = 0;

    VkInstance mUnboxedInst = reinterpret_cast<VkInstance>(0xe001'0000ULL);
    VkPhysicalDevice mUnboxedPhysDev = reinterpret_cast<VkPhysicalDevice>(0xe002'0000ULL);
    VkDevice mUnboxedDev = reinterpret_cast<VkDevice>(0xe003'0000ULL);

    static inline VkImageUsageFlags sLastCreatedUsage = 0;
    static inline VkImageFormatProperties sFormatProps = {};
    static inline uint64_t sNextImageId = 0xe100'0000ULL;
};

TEST_F(VkDecoderGlobalStateShadowImageBindPeerTest,
       ShadowImageBindReplacesOptimalWithLinearWhenSnapshotsEnabled) {
    VkDevice boxedDevice = registerRig();
    mInstanceVk.vkGetPhysicalDeviceFormatProperties =
        [](VkPhysicalDevice, VkFormat, VkFormatProperties* pFormatProperties) {
            *pFormatProperties = {};
            pFormatProperties->linearTilingFeatures =
                VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
        };
    static VkImageUsageFlags sLastLinearCreatedUsage = 0;
    static VkImageUsageFlags sDisallowedLinearUsage = 0;
    sLastLinearCreatedUsage = 0;
    sDisallowedLinearUsage = kTransferUsage;
    mDeviceVk.vkCreateImage = [](VkDevice, const VkImageCreateInfo* pCreateInfo,
                                 const VkAllocationCallbacks*, VkImage* pImage) -> VkResult {
        sLastCreatedUsage = pCreateInfo->usage;
        if (pCreateInfo->tiling == VK_IMAGE_TILING_LINEAR) {
            sLastLinearCreatedUsage = pCreateInfo->usage;
            // Simulate a host ICD whose linearTilingFeatures support COLOR_ATTACHMENT/SAMPLED
            // without the disallowed transfer usage: linear replacement must not inherit
            // snapshot-injected transfer usage validated only for VK_IMAGE_TILING_OPTIMAL.
            if ((pCreateInfo->usage & sDisallowedLinearUsage) != 0) {
                return VK_ERROR_FORMAT_NOT_SUPPORTED;
            }
        }
        *pImage = reinterpret_cast<VkImage>(sNextImageId++);
        return VK_SUCCESS;
    };
    mDeviceVk.vkGetImageMemoryRequirements = [](VkDevice, VkImage,
                                                VkMemoryRequirements* pMemoryRequirements) {
        pMemoryRequirements->size = 4096;
        pMemoryRequirements->alignment = 256;
        pMemoryRequirements->memoryTypeBits = 0x1;
    };
    static VkImage sBoundImage = VK_NULL_HANDLE;
    sBoundImage = VK_NULL_HANDLE;
    mDeviceVk.vkBindImageMemory = [](VkDevice, VkImage image, VkDeviceMemory,
                                     VkDeviceSize) -> VkResult {
        sBoundImage = image;
        return VK_SUCCESS;
    };

    const VkImageUsageFlags guestUsage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageCreateInfo ci = makeBaseImageCreateInfo(guestUsage);
    VkImage rawBoxedImage = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mPeer.createImage(&mPool, boxedDevice, &ci, &rawBoxedImage));
    EXPECT_EQ(guestUsage | kTransferUsage, sLastCreatedUsage);
    Boxed<VkImage> boxedImage(rawBoxedImage);
    VkImage originalUnboxedImage = unbox_VkImage(boxedImage);
    ASSERT_NE(VK_NULL_HANDLE, originalUnboxedImage);
    EXPECT_EQ(VK_IMAGE_TILING_OPTIMAL, mPeer.imageTiling(originalUnboxedImage));

    VkDeviceMemory unboxedMem = reinterpret_cast<VkDeviceMemory>(0xe200'0000ULL);
    VkImage currentUnboxedImage = originalUnboxedImage;
    ASSERT_TRUE(mPeer.performShadowImageBindForTest(&mDeviceVk, mUnboxedDev, unboxedMem,
                                                    /*memoryIndex=*/0, /*memorySize=*/4096,
                                                    &currentUnboxedImage));
    EXPECT_NE(originalUnboxedImage, currentUnboxedImage);
    EXPECT_EQ(currentUnboxedImage, sBoundImage);
    EXPECT_EQ(currentUnboxedImage, unbox_VkImage(boxedImage));
    EXPECT_EQ(boxedImage, unboxed_to_boxed_non_dispatchable_VkImage(currentUnboxedImage));
    EXPECT_EQ(VK_IMAGE_TILING_LINEAR, mPeer.imageTiling(currentUnboxedImage));
    EXPECT_EQ(guestUsage, sLastLinearCreatedUsage);
    EXPECT_EQ(guestUsage, mPeer.imageUsage(currentUnboxedImage));
    EXPECT_FALSE(mPeer.isShadowedImage(currentUnboxedImage));

    // Guest-requested TRANSFER_SRC_BIT must be preserved while snapshot-injected TRANSFER_DST_BIT
    // is omitted on the linear replacement image.
    sDisallowedLinearUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    const VkImageUsageFlags guestUsageWithTransferSrc =
        guestUsage | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    VkImageCreateInfo ciWithTransferSrc = makeBaseImageCreateInfo(guestUsageWithTransferSrc);
    VkImage rawBoxedImage2 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS,
              mPeer.createImage(&mPool, boxedDevice, &ciWithTransferSrc, &rawBoxedImage2));
    EXPECT_EQ(guestUsage | kTransferUsage, sLastCreatedUsage);
    Boxed<VkImage> boxedImage2(rawBoxedImage2);
    VkImage originalUnboxedImage2 = unbox_VkImage(boxedImage2);
    VkImage currentUnboxedImage2 = originalUnboxedImage2;
    ASSERT_TRUE(mPeer.performShadowImageBindForTest(&mDeviceVk, mUnboxedDev, unboxedMem,
                                                    /*memoryIndex=*/0, /*memorySize=*/4096,
                                                    &currentUnboxedImage2));
    EXPECT_NE(originalUnboxedImage2, currentUnboxedImage2);
    EXPECT_EQ(guestUsageWithTransferSrc, sLastLinearCreatedUsage);
    EXPECT_EQ(guestUsageWithTransferSrc, mPeer.imageUsage(currentUnboxedImage2));
    EXPECT_FALSE(mPeer.isShadowedImage(currentUnboxedImage2));
}

TEST_F(VkDecoderGlobalStateShadowImageBindPeerTest,
       ShadowImageBindSkipsLinearReplacementWhenCompressInfoOrAnbInfoPresent) {
    VkDevice boxedDevice = registerRig();
    mInstanceVk.vkGetPhysicalDeviceFormatProperties = [](VkPhysicalDevice, VkFormat,
                                                         VkFormatProperties* pFormatProperties) {
        *pFormatProperties = {};
        pFormatProperties->linearTilingFeatures =
            VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    };
    mDeviceVk.vkGetImageMemoryRequirements = [](VkDevice, VkImage,
                                                VkMemoryRequirements* pMemoryRequirements) {
        pMemoryRequirements->size = 4096;
        pMemoryRequirements->alignment = 256;
        pMemoryRequirements->memoryTypeBits = 0x1;
    };
    static uint64_t sNextAllocMemId = 0xe300'0000ULL;
    mDeviceVk.vkAllocateMemory = [](VkDevice, const VkMemoryAllocateInfo*,
                                    const VkAllocationCallbacks*,
                                    VkDeviceMemory* pMemory) -> VkResult {
        *pMemory = reinterpret_cast<VkDeviceMemory>(sNextAllocMemId++);
        return VK_SUCCESS;
    };
    mDeviceVk.vkFreeMemory = [](VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {};
    mDeviceVk.vkBindImageMemory = [](VkDevice, VkImage, VkDeviceMemory, VkDeviceSize) -> VkResult {
        return VK_SUCCESS;
    };
    static std::unordered_map<VkImage, int> sDestroyCounts;
    sDestroyCounts.clear();
    mDeviceVk.vkDestroyImage = [](VkDevice, VkImage image, const VkAllocationCallbacks*) {
        ++sDestroyCounts[image];
    };

    const VkImageCreateInfo ci =
        makeBaseImageCreateInfo(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
    const VkDeviceMemory unboxedMem = reinterpret_cast<VkDeviceMemory>(0xe200'0000ULL);

    // 1. Image owning CompressedImageInfo must be excluded from needsShadowImageBindLocked and
    // must never have its mOutputImage destroyed/replaced by performShadowImageBindLocked.
    VkImage rawCompressedBoxed = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mPeer.createImage(&mPool, boxedDevice, &ci, &rawCompressedBoxed));
    const VkImage compressedOutputImage = unbox_VkImage(Boxed<VkImage>(rawCompressedBoxed));
    mPeer.attachCompressInfoForTest(mUnboxedDev, compressedOutputImage);

    EXPECT_FALSE(mPeer.needsShadowImageBindForTest(&mDeviceVk, mUnboxedDev, compressedOutputImage,
                                                   /*boundColorBuffer=*/1));
    VkImage currentCompressedImage = compressedOutputImage;
    ASSERT_TRUE(mPeer.performShadowImageBindForTest(&mDeviceVk, mUnboxedDev, unboxedMem,
                                                    /*memoryIndex=*/0, /*memorySize=*/4096,
                                                    &currentCompressedImage));
    EXPECT_EQ(compressedOutputImage, currentCompressedImage);
    EXPECT_EQ(0, sDestroyCounts[compressedOutputImage]);

    // 2. Image owning AndroidNativeBufferInfo must also be excluded from needsShadowImageBindLocked
    // and linear replacement.
    VkImage rawAnbBoxed = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, mPeer.createImage(&mPool, boxedDevice, &ci, &rawAnbBoxed));
    const VkImage anbImage = unbox_VkImage(Boxed<VkImage>(rawAnbBoxed));
    mPeer.attachAnbInfoForTest(anbImage);

    EXPECT_FALSE(mPeer.needsShadowImageBindForTest(&mDeviceVk, mUnboxedDev, anbImage,
                                                   /*boundColorBuffer=*/1));
    VkImage currentAnbImage = anbImage;
    ASSERT_TRUE(mPeer.performShadowImageBindForTest(&mDeviceVk, mUnboxedDev, unboxedMem,
                                                    /*memoryIndex=*/0, /*memorySize=*/4096,
                                                    &currentAnbImage));
    EXPECT_EQ(anbImage, currentAnbImage);
    EXPECT_EQ(0, sDestroyCounts[anbImage]);
}

TEST(VkDecoderGlobalStateShadowImageBarrierTest,
     PostRenderBarrierFromUndefinedIsTreatedAsReleaseInsteadOfAcquire) {
    struct RecordedEvent {
        enum class Kind { ImageBarrier, CopyImage } kind;
        VkImage image = VK_NULL_HANDLE;
        VkImageLayout oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImageLayout newLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkImage copySrc = VK_NULL_HANDLE;
        VkImage copyDst = VK_NULL_HANDLE;
    };
    static std::vector<RecordedEvent> sEvents;

    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    vk.vkCmdPipelineBarrier = [](VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags,
                                 VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t,
                                 const VkBufferMemoryBarrier*, uint32_t imageMemoryBarrierCount,
                                 const VkImageMemoryBarrier* pImageMemoryBarriers) {
        for (uint32_t i = 0; i < imageMemoryBarrierCount; ++i) {
            sEvents.push_back({
                .kind = RecordedEvent::Kind::ImageBarrier,
                .image = pImageMemoryBarriers[i].image,
                .oldLayout = pImageMemoryBarriers[i].oldLayout,
                .newLayout = pImageMemoryBarriers[i].newLayout,
            });
        }
    };
    vk.vkCmdPipelineBarrier2 = [](VkCommandBuffer, const VkDependencyInfo* pDependencyInfo) {
        for (uint32_t i = 0; i < pDependencyInfo->imageMemoryBarrierCount; ++i) {
            sEvents.push_back({
                .kind = RecordedEvent::Kind::ImageBarrier,
                .image = pDependencyInfo->pImageMemoryBarriers[i].image,
                .oldLayout = pDependencyInfo->pImageMemoryBarriers[i].oldLayout,
                .newLayout = pDependencyInfo->pImageMemoryBarriers[i].newLayout,
            });
        }
    };
    vk.vkCmdCopyImage = [](VkCommandBuffer, VkImage srcImage, VkImageLayout, VkImage dstImage,
                           VkImageLayout, uint32_t, const VkImageCopy*) {
        sEvents.push_back({
            .kind = RecordedEvent::Kind::CopyImage,
            .copySrc = srcImage,
            .copyDst = dstImage,
        });
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xf001'0000ULL);
    VkCommandBuffer unboxedCmdBuf = reinterpret_cast<VkCommandBuffer>(0xf002'0000ULL);
    VkImage optimalImage = reinterpret_cast<VkImage>(0xf003'0000ULL);
    VkImage linearImage = reinterpret_cast<VkImage>(0xf004'0000ULL);
    VkDeviceMemory linearMem = reinterpret_cast<VkDeviceMemory>(0xf005'0000ULL);
    VkDeviceMemory optimalMem = reinterpret_cast<VkDeviceMemory>(0xf006'0000ULL);

    Boxed<VkCommandBuffer> boxedCmdBuf = new_boxed_VkCommandBuffer(unboxedCmdBuf, &vk);
    struct CmdBufCleanup {
        Boxed<VkCommandBuffer> handle;
        ~CmdBufCleanup() { delete_VkCommandBuffer(handle); }
    } cleanup{boxedCmdBuf};

    auto runBarrier = [&](bool useSync2) {
        if (useSync2) {
            VkImageMemoryBarrier2 barrier2 = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                .pNext = nullptr,
                .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                .dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = optimalImage,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            peer.cmdPipelineBarrier2ForTest(boxedCmdBuf, &barrier2);
        } else {
            VkImageMemoryBarrier barrier = {
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = optimalImage,
                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
            };
            peer.cmdPipelineBarrierForTest(boxedCmdBuf, &barrier);
        }
    };

    for (const bool useSync2 : {false, true}) {
        SCOPED_TRACE(useSync2 ? "vkCmdPipelineBarrier2" : "vkCmdPipelineBarrier");

        // When optimalImage has NOT been rendered to in this command buffer, transitioning from
        // UNDEFINED to SHADER_READ_ONLY_OPTIMAL acquires from linearImage -> optimalImage and
        // keeps oldLayout = VK_IMAGE_LAYOUT_UNDEFINED on the initial host barrier.
        sEvents.clear();
        peer.setupShadowImageBarrierScenarioForTest(unboxedDevice, unboxedCmdBuf, optimalImage,
                                                    linearImage, linearMem, optimalMem,
                                                    /*markRenderedInCmdBuffer=*/false);
        runBarrier(useSync2);
        ASSERT_GE(sEvents.size(), 4u);
        EXPECT_EQ(RecordedEvent::Kind::ImageBarrier, sEvents[0].kind);
        EXPECT_EQ(optimalImage, sEvents[0].image);
        EXPECT_EQ(VK_IMAGE_LAYOUT_UNDEFINED, sEvents[0].oldLayout);
        EXPECT_EQ(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, sEvents[0].newLayout);

        auto copyIt = std::find_if(sEvents.begin(), sEvents.end(), [](const RecordedEvent& e) {
            return e.kind == RecordedEvent::Kind::CopyImage;
        });
        ASSERT_NE(sEvents.end(), copyIt);
        EXPECT_EQ(linearImage, copyIt->copySrc);
        EXPECT_EQ(optimalImage, copyIt->copyDst);

        // When optimalImage HAS been rendered to in this command buffer, transitioning to
        // SHADER_READ_ONLY_OPTIMAL with guest oldLayout = UNDEFINED must:
        // 1. Rewrite the initial host barrier's oldLayout to the pre-barrier host layout (not
        //    VK_IMAGE_LAYOUT_UNDEFINED, which would let the host driver discard optimalImage
        //    before the release copy).
        // 2. Release optimalImage -> linearImage rather than acquiring linearImage ->
        //    optimalImage.
        for (const VkImageLayout preBarrierLayout :
             {VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL}) {
            SCOPED_TRACE(preBarrierLayout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL
                             ? "pre_layout_color_attachment"
                             : "pre_layout_general");
            sEvents.clear();
            peer.setupShadowImageBarrierScenarioForTest(unboxedDevice, unboxedCmdBuf, optimalImage,
                                                        linearImage, linearMem, optimalMem,
                                                        /*markRenderedInCmdBuffer=*/true,
                                                        preBarrierLayout);
            runBarrier(useSync2);
            ASSERT_GE(sEvents.size(), 4u);
            EXPECT_EQ(RecordedEvent::Kind::ImageBarrier, sEvents[0].kind);
            EXPECT_EQ(optimalImage, sEvents[0].image);
            EXPECT_EQ(preBarrierLayout, sEvents[0].oldLayout);
            EXPECT_EQ(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, sEvents[0].newLayout);

            copyIt = std::find_if(sEvents.begin(), sEvents.end(), [](const RecordedEvent& e) {
                return e.kind == RecordedEvent::Kind::CopyImage;
            });
            ASSERT_NE(sEvents.end(), copyIt);
            EXPECT_GT(copyIt, sEvents.begin());
            EXPECT_EQ(optimalImage, copyIt->copySrc);
            EXPECT_EQ(linearImage, copyIt->copyDst);
            EXPECT_FALSE(peer.isImageMarkedRenderedInCmdBuffer(unboxedCmdBuf, optimalImage));
        }
    }
}

std::vector<uint8_t> makeBindImageMemoryPacket(bool withSeqno, uint64_t boxedDevice,
                                               uint64_t boxedImage, uint64_t boxedMemory,
                                               uint64_t memoryOffset, uint32_t seqno = 42) {
    const uint32_t opcode = OP_vkBindImageMemory;
    const uint32_t packetLen = static_cast<uint32_t>(
        2 * sizeof(uint32_t) + (withSeqno ? sizeof(uint32_t) : 0) + 4 * sizeof(uint64_t));
    std::vector<uint8_t> packet(packetLen);
    size_t offset = 0;
    auto append = [&](const auto& val) {
        std::memcpy(packet.data() + offset, &val, sizeof(val));
        offset += sizeof(val);
    };
    append(opcode);
    append(packetLen);
    if (withSeqno) {
        append(seqno);
    }
    append(boxedDevice);
    append(boxedImage);
    append(boxedMemory);
    append(memoryOffset);
    EXPECT_EQ(packetLen, offset);
    return packet;
}

TEST(VkDecoderGlobalStateShadowImageBarrierTest,
     BindImageMemoryPacketRecordsBoxedImageDependencyWhenUnboxedImageReplaced) {
    for (const bool withSeqno : {false, true}) {
        SCOPED_TRACE(withSeqno ? "with_seqno" : "without_seqno");
        VkReconstruction reconstruction;
        const uint8_t dummyPacket = 1;

        const uint64_t boxedDevice =
            BoxedHandleManager::Store::EM::makeHandle(1, /*generation=*/1, Tag_VkDevice);
        const uint64_t boxedImage =
            BoxedHandleManager::Store::EM::makeHandle(2, /*generation=*/1, Tag_VkImage);
        const uint64_t boxedMemory =
            BoxedHandleManager::Store::EM::makeHandle(3, /*generation=*/1, Tag_VkDeviceMemory);
        const uint64_t bindHandle =
            BoxedHandleManager::Store::EM::makeHandle(4, /*generation=*/1, Tag_VkBindMemory);

        const auto createImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&boxedImage, 1);
        reconstruction.setApiTrace(createImageCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&boxedImage, 1, createImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(createImageCall, &boxedImage, 1);
        reconstruction.destroyApiCallInfoIfUnused(createImageCall);

        const auto allocMemCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&boxedMemory, 1);
        reconstruction.setApiTrace(allocMemCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&boxedMemory, 1, allocMemCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(allocMemCall, &boxedMemory, 1);
        reconstruction.destroyApiCallInfoIfUnused(allocMemCall);

        const std::vector<uint8_t> packet =
            makeBindImageMemoryPacket(withSeqno, boxedDevice, boxedImage, boxedMemory,
                                      /*memoryOffset=*/0);

        // Simulate VkDecoderSnapshot::vkBindImageMemory when the old unboxed VkImage was replaced
        // during on_vkBindImageMemory (so unboxed_to_boxed_non_dispatchable_VkImage returns 0).
        const auto bindImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&bindHandle, 1);
        reconstruction.forEachHandleAddApi(&bindHandle, 1, bindImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(bindImageCall, &bindHandle, 1);
        reconstruction.setApiTrace(bindImageCall, packet.data(), packet.size());
        reconstruction.addHandleDependency(&bindHandle, 1, boxedMemory);
        reconstruction.addHandleDependency(&bindHandle, 1, /*unboxed_to_boxed(oldImage)=*/0);
        reconstruction.destroyApiCallInfoIfUnused(bindImageCall);

        EXPECT_TRUE(reconstruction.hasApiCall(createImageCall));
        EXPECT_TRUE(reconstruction.hasApiCall(allocMemCall));
        EXPECT_TRUE(reconstruction.hasApiCall(bindImageCall));

        reconstruction.removeHandles(&boxedImage, 1, true);
        EXPECT_FALSE(reconstruction.hasApiCall(createImageCall));
        EXPECT_FALSE(reconstruction.hasApiCall(bindImageCall));
        EXPECT_TRUE(reconstruction.hasApiCall(allocMemCall));

        // Also verify the Tag_VkDeviceMemory parent dependency is still recorded when the
        // authoritative boxedImage is extracted from the OP_vkBindImageMemory packet.
        const uint64_t boxedImage2 =
            BoxedHandleManager::Store::EM::makeHandle(5, /*generation=*/1, Tag_VkImage);
        const uint64_t bindHandle2 =
            BoxedHandleManager::Store::EM::makeHandle(6, /*generation=*/1, Tag_VkBindMemory);

        const auto createImageCall2 = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&boxedImage2, 1);
        reconstruction.setApiTrace(createImageCall2, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&boxedImage2, 1, createImageCall2,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(createImageCall2, &boxedImage2, 1);
        reconstruction.destroyApiCallInfoIfUnused(createImageCall2);

        const std::vector<uint8_t> packet2 =
            makeBindImageMemoryPacket(withSeqno, boxedDevice, boxedImage2, boxedMemory,
                                      /*memoryOffset=*/0);
        const auto bindImageCall2 = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&bindHandle2, 1);
        reconstruction.forEachHandleAddApi(&bindHandle2, 1, bindImageCall2,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(bindImageCall2, &bindHandle2, 1);
        reconstruction.setApiTrace(bindImageCall2, packet2.data(), packet2.size());
        reconstruction.addHandleDependency(&bindHandle2, 1, boxedMemory);
        reconstruction.addHandleDependency(&bindHandle2, 1, /*unboxed_to_boxed(oldImage)=*/0);
        reconstruction.destroyApiCallInfoIfUnused(bindImageCall2);

        EXPECT_TRUE(reconstruction.hasApiCall(createImageCall2));
        EXPECT_TRUE(reconstruction.hasApiCall(bindImageCall2));

        reconstruction.removeHandles(&boxedMemory, 1, true);
        EXPECT_FALSE(reconstruction.hasApiCall(allocMemCall));
        EXPECT_FALSE(reconstruction.hasApiCall(bindImageCall2));
        EXPECT_TRUE(reconstruction.hasApiCall(createImageCall2));
    }
}

TEST(VkDecoderGlobalStateShadowImageBarrierTest,
     BindImageMemoryPacketIgnoresReusedStaleUnboxedImageHandle) {
    for (const bool withSeqno : {false, true}) {
        SCOPED_TRACE(withSeqno ? "with_seqno" : "without_seqno");
        VkReconstruction reconstruction;
        const uint8_t dummyPacket = 1;

        const uint64_t boxedDevice =
            BoxedHandleManager::Store::EM::makeHandle(1, /*generation=*/1, Tag_VkDevice);
        const uint64_t bindHandle =
            BoxedHandleManager::Store::EM::makeHandle(2, /*generation=*/1, Tag_VkBindMemory);
        const VkDeviceMemory unboxedMemory = reinterpret_cast<VkDeviceMemory>(0xf101'0000ULL);
        const VkImage originalUnboxedImage = reinterpret_cast<VkImage>(0xf102'0000ULL);
        const VkImage replacementUnboxedImage = reinterpret_cast<VkImage>(0xf103'0000ULL);

        const Boxed<VkDeviceMemory> boxedMemory =
            new_boxed_non_dispatchable_VkDeviceMemory(unboxedMemory);
        const Boxed<VkImage> boxedImage = new_boxed_non_dispatchable_VkImage(originalUnboxedImage);
        Boxed<VkImage> unrelatedBoxedImage;
        struct Cleanup {
            Boxed<VkDeviceMemory> memory;
            Boxed<VkImage> image;
            Boxed<VkImage>* unrelatedImage;
            ~Cleanup() {
                if (*unrelatedImage) {
                    delete_VkImage(*unrelatedImage);
                }
                if (image) {
                    delete_VkImage(image);
                }
                if (memory) {
                    delete_VkDeviceMemory(memory);
                }
            }
        } cleanup{boxedMemory, boxedImage, &unrelatedBoxedImage};

        const uint64_t rawBoxedMemory = boxedMemory.toRaw();
        const auto allocMemCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&rawBoxedMemory, 1);
        reconstruction.setApiTrace(allocMemCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&rawBoxedMemory, 1, allocMemCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(allocMemCall, &rawBoxedMemory, 1);
        reconstruction.destroyApiCallInfoIfUnused(allocMemCall);

        const uint64_t rawBoxedImage = boxedImage.toRaw();
        const auto createImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&rawBoxedImage, 1);
        reconstruction.setApiTrace(createImageCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&rawBoxedImage, 1, createImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(createImageCall, &rawBoxedImage, 1);
        reconstruction.destroyApiCallInfoIfUnused(createImageCall);

        // Simulate performShadowImageBindLocked replacing originalUnboxedImage with
        // replacementUnboxedImage, followed by another thread's vkCreateImage receiving the
        // destroyed originalUnboxedImage handle before VkDecoderSnapshot::vkBindImageMemory runs.
        set_boxed_non_dispatchable_VkImage(boxedImage, replacementUnboxedImage);
        unrelatedBoxedImage = new_boxed_non_dispatchable_VkImage(originalUnboxedImage);
        ASSERT_EQ(unrelatedBoxedImage,
                  unboxed_to_boxed_non_dispatchable_VkImage(originalUnboxedImage));

        const uint64_t rawUnrelatedBoxedImage = unrelatedBoxedImage.toRaw();
        const auto createUnrelatedImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&rawUnrelatedBoxedImage, 1);
        reconstruction.setApiTrace(createUnrelatedImageCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&rawUnrelatedBoxedImage, 1, createUnrelatedImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(createUnrelatedImageCall, &rawUnrelatedBoxedImage,
                                               1);
        reconstruction.destroyApiCallInfoIfUnused(createUnrelatedImageCall);

        const std::vector<uint8_t> packet = makeBindImageMemoryPacket(
            withSeqno, boxedDevice, rawBoxedImage, rawBoxedMemory, /*memoryOffset=*/0);

        // Mirror VkDecoderSnapshot::Impl::vkBindImageMemory's exact call sequence with the stale
        // originalUnboxedImage handle.
        const auto bindImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&bindHandle, 1);
        reconstruction.forEachHandleAddApi(&bindHandle, 1, bindImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(bindImageCall, &bindHandle, 1);
        reconstruction.setApiTrace(bindImageCall, packet.data(), packet.size());
        reconstruction.addHandleDependency(
            &bindHandle, 1,
            unboxed_to_boxed_non_dispatchable_VkDeviceMemory(unboxedMemory).toRaw());
        reconstruction.addHandleDependency(
            &bindHandle, 1,
            unboxed_to_boxed_non_dispatchable_VkImage(originalUnboxedImage).toRaw());
        reconstruction.destroyApiCallInfoIfUnused(bindImageCall);

        EXPECT_TRUE(reconstruction.hasApiCall(createImageCall));
        EXPECT_TRUE(reconstruction.hasApiCall(createUnrelatedImageCall));
        EXPECT_TRUE(reconstruction.hasApiCall(bindImageCall));

        // Destroying the unrelated image that reused originalUnboxedImage must NOT drop
        // boxedImage's bind call.
        reconstruction.removeHandles(&rawUnrelatedBoxedImage, 1, true);
        EXPECT_FALSE(reconstruction.hasApiCall(createUnrelatedImageCall));
        EXPECT_TRUE(reconstruction.hasApiCall(bindImageCall));

        // Destroying boxedImage itself must reclaim both createImageCall and bindImageCall.
        reconstruction.removeHandles(&rawBoxedImage, 1, true);
        EXPECT_FALSE(reconstruction.hasApiCall(createImageCall));
        EXPECT_FALSE(reconstruction.hasApiCall(bindImageCall));
        EXPECT_TRUE(reconstruction.hasApiCall(allocMemCall));
    }
}

TEST(VkDecoderGlobalStateShadowImageBarrierTest,
     BindImageMemoryPacketValidatesLiveImageNodeAndHandlesTrailingBytes) {
    const uint8_t dummyPacket = 1;
    const uint64_t boxedDevice =
        BoxedHandleManager::Store::EM::makeHandle(1, /*generation=*/1, Tag_VkDevice);
    const uint64_t boxedImage =
        BoxedHandleManager::Store::EM::makeHandle(2, /*generation=*/1, Tag_VkImage);
    const uint64_t unknownBoxedImage =
        BoxedHandleManager::Store::EM::makeHandle(99, /*generation=*/1, Tag_VkImage);
    const uint64_t boxedMemory =
        BoxedHandleManager::Store::EM::makeHandle(3, /*generation=*/1, Tag_VkDeviceMemory);
    const uint64_t bindHandle =
        BoxedHandleManager::Store::EM::makeHandle(4, /*generation=*/1, Tag_VkBindMemory);

    // 1. Padded OP_vkBindImageMemory packets (both 40-byte no-seqno + 4 trailing bytes = 44 bytes
    // and 44-byte with-seqno + 4 trailing bytes = 48 bytes) must resolve boxedImage from the
    // forward header offset rather than reading trailing-shifted bytes or rejecting trailing data.
    for (const bool withSeqno : {false, true}) {
        SCOPED_TRACE(withSeqno ? "padded_with_seqno" : "padded_without_seqno");
        VkReconstruction reconstruction;

        const auto createImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&boxedImage, 1);
        reconstruction.setApiTrace(createImageCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&boxedImage, 1, createImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(createImageCall, &boxedImage, 1);
        reconstruction.destroyApiCallInfoIfUnused(createImageCall);

        const auto allocMemCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&boxedMemory, 1);
        reconstruction.setApiTrace(allocMemCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&boxedMemory, 1, allocMemCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(allocMemCall, &boxedMemory, 1);
        reconstruction.destroyApiCallInfoIfUnused(allocMemCall);

        std::vector<uint8_t> paddedPacket = makeBindImageMemoryPacket(
            withSeqno, boxedDevice, boxedImage, boxedMemory, /*memoryOffset=*/0);
        paddedPacket.resize(paddedPacket.size() + sizeof(uint32_t), 0);
        const uint32_t paddedLen = static_cast<uint32_t>(paddedPacket.size());
        std::memcpy(paddedPacket.data() + sizeof(uint32_t), &paddedLen, sizeof(paddedLen));

        const auto bindImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&bindHandle, 1);
        reconstruction.forEachHandleAddApi(&bindHandle, 1, bindImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(bindImageCall, &bindHandle, 1);
        reconstruction.setApiTrace(bindImageCall, paddedPacket.data(), paddedPacket.size());
        reconstruction.addHandleDependency(&bindHandle, 1, boxedMemory);
        reconstruction.addHandleDependency(&bindHandle, 1, /*unboxed_to_boxed(oldImage)=*/0);
        reconstruction.destroyApiCallInfoIfUnused(bindImageCall);

        reconstruction.removeHandles(&boxedImage, 1, true);
        EXPECT_FALSE(reconstruction.hasApiCall(createImageCall));
        EXPECT_FALSE(reconstruction.hasApiCall(bindImageCall));
        EXPECT_TRUE(reconstruction.hasApiCall(allocMemCall));
    }

    // 2. If the packet carries an unknown/non-live image handle, setApiTrace must NOT arm
    // mAuthoritativeBindImageHandle to suppress a valid Tag_VkImage dependency passed afterward.
    {
        VkReconstruction reconstruction;

        const auto createImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&boxedImage, 1);
        reconstruction.setApiTrace(createImageCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&boxedImage, 1, createImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(createImageCall, &boxedImage, 1);
        reconstruction.destroyApiCallInfoIfUnused(createImageCall);

        const auto allocMemCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&boxedMemory, 1);
        reconstruction.setApiTrace(allocMemCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&boxedMemory, 1, allocMemCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(allocMemCall, &boxedMemory, 1);
        reconstruction.destroyApiCallInfoIfUnused(allocMemCall);

        const std::vector<uint8_t> unknownImgPacket = makeBindImageMemoryPacket(
            /*withSeqno=*/true, boxedDevice, unknownBoxedImage, boxedMemory, /*memoryOffset=*/0);

        const auto bindImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&bindHandle, 1);
        reconstruction.forEachHandleAddApi(&bindHandle, 1, bindImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(bindImageCall, &bindHandle, 1);
        reconstruction.setApiTrace(bindImageCall, unknownImgPacket.data(), unknownImgPacket.size());
        reconstruction.addHandleDependency(&bindHandle, 1, boxedMemory);
        reconstruction.addHandleDependency(&bindHandle, 1, boxedImage);
        reconstruction.destroyApiCallInfoIfUnused(bindImageCall);

        reconstruction.removeHandles(&boxedImage, 1, true);
        EXPECT_FALSE(reconstruction.hasApiCall(createImageCall));
        EXPECT_FALSE(reconstruction.hasApiCall(bindImageCall));
        EXPECT_TRUE(reconstruction.hasApiCall(allocMemCall));
    }
}

TEST(VkDecoderGlobalStateShadowImageBarrierTest,
     BindImageMemoryPacketUsesGlobalStateFeatureFlagWhenInitialized) {
    const uint8_t dummyPacket = 1;
    const uint64_t boxedDevice =
        BoxedHandleManager::Store::EM::makeHandle(1, /*generation=*/1, Tag_VkDevice);
    const uint64_t boxedImage =
        BoxedHandleManager::Store::EM::makeHandle(2, /*generation=*/1, Tag_VkImage);
    const uint64_t fallbackBoxedImage =
        BoxedHandleManager::Store::EM::makeHandle(5, /*generation=*/1, Tag_VkImage);
    const uint64_t unknownBoxedImage =
        BoxedHandleManager::Store::EM::makeHandle(99, /*generation=*/1, Tag_VkImage);
    const uint64_t boxedMemory =
        BoxedHandleManager::Store::EM::makeHandle(3, /*generation=*/1, Tag_VkDeviceMemory);
    const uint64_t bindHandle =
        BoxedHandleManager::Store::EM::makeHandle(4, /*generation=*/1, Tag_VkBindMemory);

    auto seedBaseHandles = [&](VkReconstruction& reconstruction) {
        const auto createImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&boxedImage, 1);
        reconstruction.setApiTrace(createImageCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&boxedImage, 1, createImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(createImageCall, &boxedImage, 1);
        reconstruction.destroyApiCallInfoIfUnused(createImageCall);

        const auto createFallbackImageCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&fallbackBoxedImage, 1);
        reconstruction.setApiTrace(createFallbackImageCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&fallbackBoxedImage, 1, createFallbackImageCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(createFallbackImageCall, &fallbackBoxedImage, 1);
        reconstruction.destroyApiCallInfoIfUnused(createFallbackImageCall);

        const auto allocMemCall = reconstruction.createApiCallInfo();
        reconstruction.addHandles(&boxedMemory, 1);
        reconstruction.setApiTrace(allocMemCall, &dummyPacket, sizeof(dummyPacket));
        reconstruction.forEachHandleAddApi(&boxedMemory, 1, allocMemCall,
                                           VkReconstruction::CREATED);
        reconstruction.setCreatedHandlesForApi(allocMemCall, &boxedMemory, 1);
        reconstruction.destroyApiCallInfoIfUnused(allocMemCall);
        return createImageCall;
    };

    ASSERT_TRUE(gfxstream::testing::SetupGraphicsTestEnvironment())
        << "Failed to configure graphics test environment";
    VulkanDispatch* vk =
        vkDispatch(!gfxstream::testing::IsGraphicsTestEnvironmentProvidingVulkanDriver());
    ASSERT_NE(vk, nullptr);

    struct ScopedInitializedGlobalState {
        std::unique_ptr<VkEmulation> vkEmu;
        ScopedInitializedGlobalState(VulkanDispatch* dispatch,
                                     bool queueSubmitWithCommandsEnabled) {
            EXPECT_EQ(nullptr, VkDecoderGlobalState::tryGet());
            gfxstream::host::FeatureSet features;
            features.GlDirectMem.setEnabled(true);
            features.VulkanQueueSubmitWithCommands.setEnabled(queueSubmitWithCommandsEnabled);
            gfxstream::base::setEnvironmentVariable("ANDROID_EMU_VK_NO_CLEANUP", "1");
            vkEmu = VkEmulation::create(dispatch, {}, features);
            EXPECT_NE(nullptr, vkEmu);
            if (vkEmu) {
                VkDecoderGlobalState::initialize(vkEmu.get());
            }
        }
        ~ScopedInitializedGlobalState() {
            if (VkDecoderGlobalState::tryGet() != nullptr) {
                VkDecoderGlobalState::reset();
            }
            vkEmu.reset();
        }
    };

    for (const bool queueSubmitWithCommands : {false, true}) {
        SCOPED_TRACE(queueSubmitWithCommands ? "queue_submit_with_commands_enabled"
                                             : "queue_submit_with_commands_disabled");
        ScopedInitializedGlobalState scopedGlobal(vk, queueSubmitWithCommands);
        ASSERT_NE(nullptr, VkDecoderGlobalState::tryGet());
        ASSERT_EQ(
            queueSubmitWithCommands,
            VkDecoderGlobalState::tryGet()->getFeatures().VulkanQueueSubmitWithCommands.enabled());

        // 1. Matching packet layout (including trailing bytes) resolves boxedImage via tryGet() and
        // arms mAuthoritativeBindImageHandle to ignore any subsequent Tag_VkImage parent.
        for (const bool withTrailingBytes : {false, true}) {
            VkReconstruction reconstruction;
            const auto createImageCall = seedBaseHandles(reconstruction);

            std::vector<uint8_t> packet = makeBindImageMemoryPacket(
                /*withSeqno=*/queueSubmitWithCommands, boxedDevice, boxedImage, boxedMemory,
                /*memoryOffset=*/0);
            if (withTrailingBytes) {
                packet.resize(packet.size() + sizeof(uint32_t), 0);
                const uint32_t paddedLen = static_cast<uint32_t>(packet.size());
                std::memcpy(packet.data() + sizeof(uint32_t), &paddedLen, sizeof(paddedLen));
            }

            const auto bindImageCall = reconstruction.createApiCallInfo();
            reconstruction.addHandles(&bindHandle, 1);
            reconstruction.forEachHandleAddApi(&bindHandle, 1, bindImageCall,
                                               VkReconstruction::CREATED);
            reconstruction.setCreatedHandlesForApi(bindImageCall, &bindHandle, 1);
            reconstruction.setApiTrace(bindImageCall, packet.data(), packet.size());
            reconstruction.addHandleDependency(&bindHandle, 1, boxedMemory);
            // Must be ignored because setApiTrace recorded boxedImage authoritatively.
            reconstruction.addHandleDependency(&bindHandle, 1, fallbackBoxedImage);
            reconstruction.destroyApiCallInfoIfUnused(bindImageCall);

            reconstruction.removeHandles(&fallbackBoxedImage, 1, true);
            EXPECT_TRUE(reconstruction.hasApiCall(bindImageCall));

            reconstruction.removeHandles(&boxedImage, 1, true);
            EXPECT_FALSE(reconstruction.hasApiCall(createImageCall));
            EXPECT_FALSE(reconstruction.hasApiCall(bindImageCall));
        }

        // 2. Opposite seqno layout packet is rejected on the tryGet() != nullptr path (unlike the
        // standalone fallback), and does NOT arm mAuthoritativeBindImageHandle.
        {
            VkReconstruction reconstruction;
            seedBaseHandles(reconstruction);

            const std::vector<uint8_t> mismatchedPacket = makeBindImageMemoryPacket(
                /*withSeqno=*/!queueSubmitWithCommands, boxedDevice, boxedImage, boxedMemory,
                /*memoryOffset=*/0);

            const auto bindImageCall = reconstruction.createApiCallInfo();
            reconstruction.addHandles(&bindHandle, 1);
            reconstruction.forEachHandleAddApi(&bindHandle, 1, bindImageCall,
                                               VkReconstruction::CREATED);
            reconstruction.setCreatedHandlesForApi(bindImageCall, &bindHandle, 1);
            reconstruction.setApiTrace(bindImageCall, mismatchedPacket.data(),
                                       mismatchedPacket.size());
            reconstruction.addHandleDependency(&bindHandle, 1, boxedMemory);
            reconstruction.addHandleDependency(&bindHandle, 1, fallbackBoxedImage);
            reconstruction.destroyApiCallInfoIfUnused(bindImageCall);

            // Removing boxedImage must NOT reclaim bindImageCall because mismatchedPacket was
            // rejected; removing fallbackBoxedImage MUST reclaim bindImageCall.
            reconstruction.removeHandles(&boxedImage, 1, true);
            EXPECT_TRUE(reconstruction.hasApiCall(bindImageCall));

            reconstruction.removeHandles(&fallbackBoxedImage, 1, true);
            EXPECT_FALSE(reconstruction.hasApiCall(bindImageCall));
        }

        // 3. Unknown/non-live Tag_VkImage node on the tryGet() != nullptr path is rejected and
        // does NOT arm mAuthoritativeBindImageHandle.
        {
            VkReconstruction reconstruction;
            seedBaseHandles(reconstruction);

            const std::vector<uint8_t> unknownImgPacket = makeBindImageMemoryPacket(
                /*withSeqno=*/queueSubmitWithCommands, boxedDevice, unknownBoxedImage, boxedMemory,
                /*memoryOffset=*/0);

            const auto bindImageCall = reconstruction.createApiCallInfo();
            reconstruction.addHandles(&bindHandle, 1);
            reconstruction.forEachHandleAddApi(&bindHandle, 1, bindImageCall,
                                               VkReconstruction::CREATED);
            reconstruction.setCreatedHandlesForApi(bindImageCall, &bindHandle, 1);
            reconstruction.setApiTrace(bindImageCall, unknownImgPacket.data(),
                                       unknownImgPacket.size());
            reconstruction.addHandleDependency(&bindHandle, 1, boxedMemory);
            reconstruction.addHandleDependency(&bindHandle, 1, fallbackBoxedImage);
            reconstruction.destroyApiCallInfoIfUnused(bindImageCall);

            reconstruction.removeHandles(&fallbackBoxedImage, 1, true);
            EXPECT_FALSE(reconstruction.hasApiCall(bindImageCall));
        }

        // 4. Truncated payload length (< headerBytes + kBindImageMemoryPayloadBytes, even with a
        // live boxedImage at headerBytes + sizeof(uint64_t)) is rejected and does NOT arm
        // mAuthoritativeBindImageHandle.
        {
            VkReconstruction reconstruction;
            seedBaseHandles(reconstruction);

            std::vector<uint8_t> truncatedPacket = makeBindImageMemoryPacket(
                /*withSeqno=*/queueSubmitWithCommands, boxedDevice, boxedImage, boxedMemory,
                /*memoryOffset=*/0);
            truncatedPacket.resize(truncatedPacket.size() - sizeof(uint32_t));
            const uint32_t truncatedLen = static_cast<uint32_t>(truncatedPacket.size());
            std::memcpy(truncatedPacket.data() + sizeof(uint32_t), &truncatedLen,
                        sizeof(truncatedLen));

            const auto bindImageCall = reconstruction.createApiCallInfo();
            reconstruction.addHandles(&bindHandle, 1);
            reconstruction.forEachHandleAddApi(&bindHandle, 1, bindImageCall,
                                               VkReconstruction::CREATED);
            reconstruction.setCreatedHandlesForApi(bindImageCall, &bindHandle, 1);
            reconstruction.setApiTrace(bindImageCall, truncatedPacket.data(),
                                       truncatedPacket.size());
            reconstruction.addHandleDependency(&bindHandle, 1, boxedMemory);
            reconstruction.addHandleDependency(&bindHandle, 1, fallbackBoxedImage);
            reconstruction.destroyApiCallInfoIfUnused(bindImageCall);

            reconstruction.removeHandles(&boxedImage, 1, true);
            EXPECT_TRUE(reconstruction.hasApiCall(bindImageCall));

            reconstruction.removeHandles(&fallbackBoxedImage, 1, true);
            EXPECT_FALSE(reconstruction.hasApiCall(bindImageCall));
        }
    }
    EXPECT_EQ(nullptr, VkDecoderGlobalState::tryGet());
}

TEST(VkDecoderGlobalStateMemoryMapRedactionTest, MapMemoryReturnsSentinelInsteadOfHostVa) {
    VkDecoderGlobalStateTestPeer peer;
    constexpr VkDeviceSize kMemorySize = 256;
    alignas(16) uint8_t backing[kMemorySize] = {};
    const VkDeviceMemory mappedMemory = reinterpret_cast<VkDeviceMemory>(0xb001'0000ULL);
    const VkDeviceMemory unmappedMemory = reinterpret_cast<VkDeviceMemory>(0xb002'0000ULL);
    const VkDeviceMemory unknownMemory = reinterpret_cast<VkDeviceMemory>(0xb003'0000ULL);
    const Boxed<VkDevice> dummyDevice(VK_NULL_HANDLE);
    void* const expectedSentinel = reinterpret_cast<void*>(static_cast<uintptr_t>(1));

    peer.registerMappedMemoryForTest(mappedMemory, backing, kMemorySize);
    peer.registerMappedMemoryForTest(unmappedMemory, nullptr, kMemorySize);

    // Offset 0 returns a non-null sentinel instead of the backing host pointer.
    void* outData = nullptr;
    EXPECT_EQ(VK_SUCCESS, peer.mapMemoryForTest(dummyDevice, mappedMemory, /*offset=*/0,
                                                kMemorySize, /*flags=*/0, &outData));
    EXPECT_EQ(expectedSentinel, outData);
    EXPECT_NE(static_cast<void*>(backing), outData);

    // Non-zero offsets within [0, kMemorySize] also return the sentinel.
    outData = nullptr;
    EXPECT_EQ(VK_SUCCESS, peer.mapMemoryForTest(dummyDevice, mappedMemory, /*offset=*/64,
                                                /*size=*/64, /*flags=*/0, &outData));
    EXPECT_EQ(expectedSentinel, outData);
    EXPECT_NE(static_cast<void*>(backing + 64), outData);

    outData = nullptr;
    EXPECT_EQ(VK_SUCCESS, peer.mapMemoryForTest(dummyDevice, mappedMemory, kMemorySize,
                                                /*size=*/0, /*flags=*/0, &outData));
    EXPECT_EQ(expectedSentinel, outData);

    // Internal host pointer lookup must remain intact for host-side consumers.
    EXPECT_EQ(backing, peer.impl.getMappedHostPointer(mappedMemory));

    // Invalid inputs fail without overwriting *ppData.
    void* const untouched = reinterpret_cast<void*>(static_cast<uintptr_t>(0xdead));
    outData = untouched;
    EXPECT_EQ(VK_ERROR_MEMORY_MAP_FAILED,
              peer.mapMemoryForTest(dummyDevice, mappedMemory, kMemorySize + 1, /*size=*/1,
                                    /*flags=*/0, &outData));
    EXPECT_EQ(untouched, outData);

    EXPECT_EQ(VK_ERROR_MEMORY_MAP_FAILED,
              peer.mapMemoryForTest(dummyDevice, mappedMemory, /*offset=*/0, kMemorySize,
                                    /*flags=*/0, nullptr));
    EXPECT_EQ(VK_ERROR_MEMORY_MAP_FAILED,
              peer.mapMemoryForTest(dummyDevice, unmappedMemory, /*offset=*/0, kMemorySize,
                                    /*flags=*/0, &outData));
    EXPECT_EQ(untouched, outData);
    EXPECT_EQ(VK_ERROR_MEMORY_MAP_FAILED,
              peer.mapMemoryForTest(dummyDevice, unknownMemory, /*offset=*/0, kMemorySize,
                                    /*flags=*/0, &outData));
    EXPECT_EQ(untouched, outData);
}

TEST(VkDecoderGlobalStateMemoryMapRedactionTest, MapMemory2ReturnsSentinelInsteadOfHostVa) {
    VkDecoderGlobalStateTestPeer peer;
    constexpr VkDeviceSize kMemorySize = 256;
    alignas(16) uint8_t backing[kMemorySize] = {};
    const VkDeviceMemory mappedMemory = reinterpret_cast<VkDeviceMemory>(0xb004'0000ULL);
    const Boxed<VkDevice> dummyDevice(VK_NULL_HANDLE);
    void* const expectedSentinel = reinterpret_cast<void*>(static_cast<uintptr_t>(1));

    peer.registerMappedMemoryForTest(mappedMemory, backing, kMemorySize);

    VkMemoryMapInfo mapInfo = {
        .sType = VK_STRUCTURE_TYPE_MEMORY_MAP_INFO,
        .pNext = nullptr,
        .flags = 0,
        .memory = mappedMemory,
        .offset = 32,
        .size = 64,
    };
    void* outData = nullptr;
    EXPECT_EQ(VK_SUCCESS, peer.mapMemory2ForTest(dummyDevice, &mapInfo, &outData));
    EXPECT_EQ(expectedSentinel, outData);
    EXPECT_NE(static_cast<void*>(backing + 32), outData);

    EXPECT_EQ(VK_ERROR_MEMORY_MAP_FAILED, peer.mapMemory2ForTest(dummyDevice, nullptr, &outData));
    EXPECT_EQ(VK_ERROR_MEMORY_MAP_FAILED, peer.mapMemory2ForTest(dummyDevice, &mapInfo, nullptr));

    mapInfo.offset = kMemorySize + 1;
    void* const untouched = reinterpret_cast<void*>(static_cast<uintptr_t>(0xbeef));
    outData = untouched;
    EXPECT_EQ(VK_ERROR_MEMORY_MAP_FAILED, peer.mapMemory2ForTest(dummyDevice, &mapInfo, &outData));
    EXPECT_EQ(untouched, outData);
}

TEST(VkDecoderGlobalStateMemoryMapRedactionTest, MapMemoryIntoAddressSpaceStripsUpperHostVaBits) {
    VkDecoderGlobalStateTestPeer peer;
    peer.setGlDirectMemEnabledForTest(true);
    peer.setUseOldMemoryCleanupPathForTest(true);

    VulkanDispatch devVk = {};
    const VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xb010'0000ULL);
    const Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &devVk);

    const VkDeviceMemory alignedMem = reinterpret_cast<VkDeviceMemory>(0xb011'0000ULL);
    const VkDeviceMemory unalignedMemA = reinterpret_cast<VkDeviceMemory>(0xb012'0000ULL);
    const VkDeviceMemory unalignedMemB = reinterpret_cast<VkDeviceMemory>(0xb013'0000ULL);
    constexpr uintptr_t kBaseA = sizeof(uintptr_t) >= 8
                                     ? static_cast<uintptr_t>(0x7f12'3456'0000ULL)
                                     : static_cast<uintptr_t>(0x1234'0000ULL);
    constexpr uintptr_t kBaseB = sizeof(uintptr_t) >= 8
                                     ? static_cast<uintptr_t>(0x5555'abcd'0000ULL)
                                     : static_cast<uintptr_t>(0x5678'0000ULL);
    void* const alignedHostPtr = reinterpret_cast<void*>(kBaseA);
    void* const unalignedHostPtrA = reinterpret_cast<void*>(kBaseA + 0x240);
    void* const unalignedHostPtrB = reinterpret_cast<void*>(kBaseB + 0x240);
    peer.registerMappedMemoryForTest(alignedMem, alignedHostPtr, 4096);
    peer.registerMappedMemoryForTest(unalignedMemA, unalignedHostPtrA, 4096);
    peer.registerMappedMemoryForTest(unalignedMemB, unalignedHostPtrB, 4096);

    // Null pAddress fails safely without crashing.
    EXPECT_EQ(VK_ERROR_MEMORY_MAP_FAILED,
              peer.mapMemoryIntoAddressSpaceForTest(boxedDevice, alignedMem, nullptr));

    // Page-aligned memory returns sub-page offset 0 with all upper host VA bits stripped.
    uint64_t address = 0x2000'0000ULL;
    EXPECT_EQ(VK_SUCCESS, peer.mapMemoryIntoAddressSpaceForTest(boxedDevice, alignedMem, &address));
    EXPECT_EQ(0ULL, address);

    // Unaligned memories with different upper host VAs and the same sub-page offset return only
    // that offset relative to pageAlignedHva (no upper host VA bits leaked).
    uint64_t unalignedAddressA = 0x3000'0000ULL;
    uint64_t unalignedAddressB = 0x3100'0000ULL;
    EXPECT_EQ(VK_SUCCESS, peer.mapMemoryIntoAddressSpaceForTest(boxedDevice, unalignedMemA,
                                                                &unalignedAddressA));
    EXPECT_EQ(VK_SUCCESS, peer.mapMemoryIntoAddressSpaceForTest(boxedDevice, unalignedMemB,
                                                                &unalignedAddressB));
    EXPECT_EQ(0x240ULL, unalignedAddressA);
    EXPECT_EQ(static_cast<uint64_t>(
                  reinterpret_cast<uintptr_t>(unalignedHostPtrA) -
                  reinterpret_cast<uintptr_t>(peer.memoryPageAlignedHva(unalignedMemA))),
              unalignedAddressA);
    EXPECT_EQ(unalignedAddressA, unalignedAddressB);

    // Unknown memory returns error and leaves *pAddress untouched.
    const VkDeviceMemory unknownMem = reinterpret_cast<VkDeviceMemory>(0xb014'0000ULL);
    uint64_t unknownAddress = 0x4000'0000ULL;
    EXPECT_EQ(VK_ERROR_OUT_OF_HOST_MEMORY,
              peer.mapMemoryIntoAddressSpaceForTest(boxedDevice, unknownMem, &unknownAddress));
    EXPECT_EQ(0x4000'0000ULL, unknownAddress);

    delete_VkDevice(boxedDevice);
}

}  // namespace
}  // namespace vk
}  // namespace host
}  // namespace gfxstream
