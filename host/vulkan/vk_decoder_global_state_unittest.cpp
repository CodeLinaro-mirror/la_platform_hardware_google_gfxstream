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

#include <atomic>
#include <ctime>
#include <future>
#include <thread>

#include "gfxstream/testing/TestUtils.h"

namespace gfxstream {
namespace host {
namespace vk {

// Handles the device-cleanup test needs to inspect after teardown.
struct CommandBufferCleanupProbe {
    Boxed<VkCommandBuffer> boxedCmdBuf;
    std::shared_ptr<OrderMaintenanceInfo> cmdBufOrder;
};

struct VkDecoderGlobalStateTestPeer {
    VkDecoderGlobalState state;
    VkDecoderGlobalState::Impl& impl = *state.mImpl;
    VkDecoderGlobalState* prevGlobalState = nullptr;

    explicit VkDecoderGlobalStateTestPeer(VkEmulation* emu = nullptr)
        : state(emu), prevGlobalState(sGlobalDecoderState) {
        sGlobalDecoderState = &state;
    }

    ~VkDecoderGlobalStateTestPeer() { sGlobalDecoderState = prevGlobalState; }

    void registerDescriptorPool(VkDescriptorPool pool, std::vector<uint64_t> poolIds = {}) {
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
    CommandBufferCleanupProbe registerDeviceObjectsForCleanupTest(
        VulkanDispatch* globalVk, VulkanDispatch* deviceVk, VkDevice unboxedDevice,
        VkPhysicalDevice unboxedPhysicalDevice = VK_NULL_HANDLE) {
        impl.m_vk = globalVk;

        Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, deviceVk);
        VkCommandPool unboxedCmdPool = reinterpret_cast<VkCommandPool>(0xa001'0000ULL);
        Boxed<VkCommandPool> boxedCmdPool =
            new_boxed_non_dispatchable_VkCommandPool(unboxedCmdPool);
        VkCommandBuffer unboxedCmdBuf = reinterpret_cast<VkCommandBuffer>(0xa002'0000ULL);
        Boxed<VkCommandBuffer> boxedCmdBuf = new_boxed_VkCommandBuffer(unboxedCmdBuf, deviceVk);
        BoxedHandleInfo* cmdBufBoxedInfo = sBoxedHandleManager.get(boxedCmdBuf);
        EXPECT_NE(nullptr, cmdBufBoxedInfo);
        if (cmdBufBoxedInfo) {
            cmdBufBoxedInfo->readStream =
                std::make_unique<VulkanMemReadingStream>(nullptr, gfxstream::host::FeatureSet{});
        }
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
            devInfo.physicalDevice = unboxedPhysicalDevice;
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
        VulkanDispatch* globalVk, VkInstance unboxedInstance,
        const std::vector<VkPhysicalDevice>& unboxedPhysicalDevices,
        std::vector<Boxed<VkPhysicalDevice>> boxedPhysicalDevices) {
        impl.m_vk = globalVk;
        Boxed<VkInstance> boxedInstance = new_boxed_VkInstance(unboxedInstance, globalVk);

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
                                           std::vector<uint64_t> preallocatedIds) {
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

    void setVulkanQueueSubmitWithCommands(bool enabled) {
        impl.mTestFeatures.VulkanQueueSubmitWithCommands.setEnabled(enabled);
    }

    struct ExportFenceSnapshot {
        bool exists = false;
        Boxed<VkFence> boxed;
        uint32_t pendingExportWaits = 0;
        bool recycleWhenExportWaitsDone = false;
    };

    void registerDeviceWithExternalFencePool(VkDevice unboxedDevice, Boxed<VkDevice> boxedDevice,
                                             VulkanDispatch* vk,
                                             std::optional<uint32_t> contextId = std::nullopt,
                                             VulkanDispatch* globalVk = nullptr) {
        if (globalVk) {
            impl.m_vk = globalVk;
        }
        std::lock_guard<std::mutex> lock(impl.mMutex);
        DeviceInfo& devInfo = impl.mDeviceInfo[unboxedDevice];
        devInfo.boxed = boxedDevice;
        devInfo.virtioGpuContextId = contextId;
        devInfo.decompPipelines =
            std::make_unique<GpuDecompressionPipelineManager>(vk, unboxedDevice);
        devInfo.deviceOpTracker = std::make_shared<DeviceOpTracker>(unboxedDevice, vk);
        devInfo.externalFencePool =
            std::make_unique<ExternalFencePool<VulkanDispatch>>(vk, unboxedDevice);
    }

    void registerFence(VkDevice unboxedDevice, VulkanDispatch* vk, VkFence fence,
                       Boxed<VkFence> boxed) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        FenceInfo& info = impl.mFenceInfo[fence];
        info.device = unboxedDevice;
        info.vk = vk;
        info.boxed = boxed;
        info.external = false;
        info.state = FenceInfo::State::kWaitable;
    }

    void registerExternalFence(VkDevice unboxedDevice, VulkanDispatch* vk, VkFence fence,
                               Boxed<VkFence> boxed, uint32_t pendingExportWaits = 0,
                               bool recycleWhenExportWaitsDone = false) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        FenceInfo& info = impl.mFenceInfo[fence];
        info.device = unboxedDevice;
        info.vk = vk;
        info.boxed = boxed;
        info.external = true;
        info.generation = ++impl.mNextFenceGeneration;
        info.state = FenceInfo::State::kWaitable;
        info.pendingExportWaits = pendingExportWaits;
        info.recycleWhenExportWaitsDone = recycleWhenExportWaitsDone;
    }

    void registerExportSemaphoreSync(VkDevice unboxedDevice, VulkanDispatch* vk, uint64_t syncId,
                                     VkFence underlyingFence, uint32_t contextId = 0) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        ExportedSemaphoreSyncInfo& syncInfo =
            impl.mExportedSemaphoreSyncs[{.device = unboxedDevice, .syncId = syncId}];
        syncInfo.device = unboxedDevice;
        syncInfo.contextId = contextId;
        syncInfo.vk = vk;
        syncInfo.underlying = underlyingFence;
        syncInfo.tracksOrigFenceWait = true;
    }

    bool hasExportSemaphoreSync(VkDevice unboxedDevice, uint64_t syncId) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mExportedSemaphoreSyncs.find({.device = unboxedDevice, .syncId = syncId}) !=
               impl.mExportedSemaphoreSyncs.end();
    }

    ExportFenceSnapshot getExportFenceSnapshot(VkFence fence) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        auto* info = gfxstream::base::find(impl.mFenceInfo, fence);
        if (!info) {
            return {};
        }
        return {
            .exists = true,
            .boxed = info->boxed,
            .pendingExportWaits = info->pendingExportWaits,
            .recycleWhenExportWaitsDone = info->recycleWhenExportWaitsDone,
        };
    }

    void registerSemaphoreWithLatestFence(VkDevice unboxedDevice, VulkanDispatch* vk,
                                          VkSemaphore semaphore, Boxed<VkSemaphore> boxedSemaphore,
                                          VkFence latestFence, DeviceOpWaitable latestUse,
                                          std::weak_ptr<void> latestFenceLifetime = {}) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        DeviceInfo& devInfo = impl.mDeviceInfo[unboxedDevice];
        if (!devInfo.deviceOpTracker) {
            devInfo.deviceOpTracker = std::make_shared<DeviceOpTracker>(unboxedDevice, vk);
        }
        SemaphoreInfo& semInfo = impl.mSemaphoreInfo[semaphore];
        semInfo.device = unboxedDevice;
        semInfo.boxed = boxedSemaphore;
        auto* fi = gfxstream::base::find(impl.mFenceInfo, latestFence);
        semInfo.latestFence = latestFence;
        semInfo.latestFenceGeneration = fi ? fi->generation : 0;
        semInfo.latestFenceLifetime = std::move(latestFenceLifetime);
        semInfo.latestUse = std::move(latestUse);
    }

    VkFence popExternalFence(VkDevice unboxedDevice) {
        VkFenceCreateInfo createInfo = {
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
        };
        std::lock_guard<std::mutex> lock(impl.mMutex);
        VkFence fence = VK_NULL_HANDLE;
        EXPECT_EQ(VK_SUCCESS, impl.mDeviceInfo[unboxedDevice].externalFencePool->pop(
                                  &createInfo, &fence));
        return fence;
    }

    void addExternalFenceToPool(VkDevice unboxedDevice, VkFence fence) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        impl.mDeviceInfo[unboxedDevice].externalFencePool->add(fence);
    }

    std::vector<VkFence> popAllExternalFences(VkDevice unboxedDevice) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        return impl.mDeviceInfo[unboxedDevice].externalFencePool->popAll();
    }

    void clearDeviceAndFenceInfo(VkDevice unboxedDevice) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        impl.mExportedSemaphoreSyncs.clear();
        impl.mSemaphoreInfo.clear();
        impl.mFenceInfo.clear();
        impl.mDeviceInfo.erase(unboxedDevice);
    }

    VkResult getSemaphoreGOOGLE(Boxed<VkDevice> boxedDevice, VkSemaphore semaphore,
                                uint64_t syncId) {
        gfxstream::base::BumpPool pool;
        return impl.on_vkGetSemaphoreGOOGLE(&pool, kInvalidSnapshotApiCallHandle, boxedDevice,
                                            semaphore, syncId);
    }

    VkResult resetFences(Boxed<VkDevice> boxedDevice, uint32_t fenceCount, const VkFence* pFences) {
        gfxstream::base::BumpPool pool;
        return impl.on_vkResetFences(&pool, kInvalidSnapshotApiCallHandle, boxedDevice, fenceCount,
                                     pFences);
    }

    VkResult waitForFence(Boxed<VkDevice> boxedDevice, Boxed<VkFence> boxedFence,
                          uint64_t timeout) {
        return state.waitForFence(boxedDevice, boxedFence, timeout);
    }

    void cleanupContextExportedSemaphoreSyncs(uint32_t contextId) {
        state.cleanupContextExportedSemaphoreSyncs(contextId);
    }

    void registerNotWaitableFence(VkDevice unboxedDevice, VulkanDispatch* vk, VkFence fence,
                                  Boxed<VkFence> boxed) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        FenceInfo& info = impl.mFenceInfo[fence];
        info.device = unboxedDevice;
        info.vk = vk;
        info.boxed = boxed;
        info.external = false;
        info.generation = ++impl.mNextFenceGeneration;
        info.state = FenceInfo::State::kNotWaitable;
    }

    VkResult createFence(Boxed<VkDevice> boxedDevice, bool exportSyncFd,
                         Boxed<VkFence>* outBoxedFence) {
        VkExportFenceCreateInfo exportCi = {
            .sType = VK_STRUCTURE_TYPE_EXPORT_FENCE_CREATE_INFO,
            .pNext = nullptr,
            .handleTypes = VK_EXTERNAL_FENCE_HANDLE_TYPE_SYNC_FD_BIT,
        };
        VkFenceCreateInfo createInfo = {
            .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
            .pNext = exportSyncFd ? &exportCi : nullptr,
            .flags = 0,
        };
        VkFence rawFence = VK_NULL_HANDLE;
        gfxstream::base::BumpPool pool;
        VkResult res = impl.on_vkCreateFence(&pool, kInvalidSnapshotApiCallHandle, boxedDevice,
                                             &createInfo, nullptr, &rawFence);
        *outBoxedFence = Boxed<VkFence>(rawFence);
        return res;
    }

    void clearAll() {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        impl.clearLocked();
    }

    uint32_t activeAsyncDeviceWaits(VkDevice unboxedDevice) {
        std::shared_ptr<AsyncDeviceWaitState> waitState;
        {
            std::lock_guard<std::mutex> lock(impl.mMutex);
            auto* devInfo = gfxstream::base::find(impl.mDeviceInfo, unboxedDevice);
            if (!devInfo) {
                return 0;
            }
            waitState = devInfo->asyncWaitState;
        }
        if (!waitState) {
            return 0;
        }
        std::lock_guard<std::mutex> lock(waitState->mutex);
        return waitState->activeOps;
    }

    void destroyFence(VkDevice device, VulkanDispatch* vk, VkFence fence) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        impl.destroyFenceLocked(device, vk, fence, /*allowExternalFenceRecycling=*/true);
    }

    void destroyDevice(Boxed<VkDevice> boxedDevice) {
        gfxstream::base::BumpPool pool;
        impl.on_vkDestroyDevice(&pool, kInvalidSnapshotApiCallHandle, boxedDevice, nullptr);
    }

    void setDisableCoherentMemoryAndEmulate(bool enabled) {
        impl.mTestFeatures.VulkanDisableCoherentMemoryAndEmulate.setEnabled(enabled);
    }

    void setAllocateHostVisibleAsUdmabuf(bool enabled) {
        impl.mTestFeatures.VulkanAllocateHostVisibleAsUdmabuf.setEnabled(enabled);
    }

    void setDeviceContextId(VkDevice unboxedDevice, uint32_t contextId) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        impl.mDeviceInfo[unboxedDevice].virtioGpuContextId = contextId;
    }

    void registerDeviceAndQueueForSubmitTest(VulkanDispatch* deviceVk, VkDevice unboxedDevice,
                                             Boxed<VkDevice> boxedDevice, VkQueue unboxedQueue,
                                             Boxed<VkQueue> boxedQueue) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        DeviceInfo& devInfo = impl.mDeviceInfo[unboxedDevice];
        devInfo.boxed = boxedDevice;
        devInfo.deviceOpTracker = std::make_shared<DeviceOpTracker>(unboxedDevice, deviceVk);
        devInfo.asyncWaitState = std::make_shared<AsyncDeviceWaitState>();

        QueueInfo& queueInfo = impl.mQueueInfo[unboxedQueue];
        queueInfo.device = unboxedDevice;
        queueInfo.boxed = boxedQueue;
        queueInfo.queueMutex = std::make_shared<std::mutex>();
        queueInfo.pendingOps = std::make_shared<PhysicalQueuePendingOps>();
    }

    void registerMemoryForCoherentEmulationTest(VkDevice unboxedDevice, VkDeviceMemory unboxedMem,
                                                void* ptr, VkDeviceSize size, bool needUnmap,
                                                bool hasSharedMemory, bool tracked = true) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        MemoryInfo& memInfo = impl.mMemoryInfo[unboxedMem];
        memInfo.device = unboxedDevice;
        memInfo.ptr = ptr;
        memInfo.size = size;
        memInfo.needUnmap = needUnmap;
        memInfo.isHostVisible = true;
        if (hasSharedMemory) {
            memInfo.sharedMemory.emplace("", 0);
        }
        if (tracked) {
            impl.mDeviceInfo[unboxedDevice].emulatedCoherentMemories.insert(unboxedMem);
        }
    }

    bool registerMemoryForGetBlobTest(VkDevice unboxedDevice, VkDeviceMemory unboxedMem, void* ptr,
                                      VkDeviceSize size, bool needUnmap, uint64_t blobId,
                                      uint32_t caching, bool withOpenSharedMemory,
                                      std::optional<HandleType> boundColorBuffer = std::nullopt) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        MemoryInfo& memInfo = impl.mMemoryInfo[unboxedMem];
        memInfo.device = unboxedDevice;
        memInfo.ptr = ptr;
        memInfo.size = size;
        memInfo.needUnmap = needUnmap;
        memInfo.isHostVisible = true;
        memInfo.boundColorBuffer = boundColorBuffer;
        memInfo.blobId = blobId;
        memInfo.caching = caching;
        if (withOpenSharedMemory) {
            memInfo.sharedMemory.emplace("", 4096);
            if (memInfo.sharedMemory->createNoMapping(0600) != 0) {
                return false;
            }
        }
        return true;
    }

    bool isTrackedEmulatedCoherent(VkDevice unboxedDevice, VkDeviceMemory unboxedMem) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        const auto* devInfo = gfxstream::base::find(impl.mDeviceInfo, unboxedDevice);
        return devInfo && devInfo->emulatedCoherentMemories.count(unboxedMem) > 0;
    }

    VkResult getBlobGOOGLE(Boxed<VkDevice> boxedDevice, VkDeviceMemory unboxedMem) {
        gfxstream::base::BumpPool pool;
        return impl.on_vkGetBlobGOOGLE(&pool, kInvalidSnapshotApiCallHandle, boxedDevice,
                                       unboxedMem);
    }

    std::pair<uint64_t, bool> getMemoryHostmemIdAndMapped(VkDeviceMemory unboxedMem) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        const auto* info = gfxstream::base::find(impl.mMemoryInfo, unboxedMem);
        if (!info) {
            return {0, false};
        }
        return {info->hostmemId, info->virtioGpuMapped};
    }

    VkResult queueSubmit(Boxed<VkQueue> boxedQueue, uint32_t submitCount,
                         const VkSubmitInfo* pSubmits, VkFence unboxedFence) {
        return impl.on_vkQueueSubmit(nullptr, kInvalidSnapshotApiCallHandle, boxedQueue,
                                     submitCount, pSubmits, unboxedFence);
    }

    VkResult queueWaitIdle(Boxed<VkQueue> boxedQueue) {
        return impl.on_vkQueueWaitIdle(nullptr, kInvalidSnapshotApiCallHandle, boxedQueue);
    }

    VkResult getFenceStatus(Boxed<VkDevice> boxedDevice, VkFence unboxedFence) {
        return impl.on_vkGetFenceStatus(nullptr, kInvalidSnapshotApiCallHandle, boxedDevice,
                                        unboxedFence);
    }

    VkResult waitForFences(Boxed<VkDevice> boxedDevice, uint32_t fenceCount, const VkFence* pFences,
                           VkBool32 waitAll, uint64_t timeout) {
        return impl.on_vkWaitForFences(nullptr, kInvalidSnapshotApiCallHandle, boxedDevice,
                                       fenceCount, pFences, waitAll, timeout);
    }

    VkResult waitSemaphores(Boxed<VkDevice> boxedDevice, const VkSemaphoreWaitInfo* pWaitInfo,
                            uint64_t timeout) {
        return impl.on_vkWaitSemaphores(nullptr, kInvalidSnapshotApiCallHandle, boxedDevice,
                                        pWaitInfo, timeout);
    }

    void registerAnbImageForDevice(VkDevice unboxedDevice, VkQueue unboxedQueue,
                                   VkImage unboxedImage,
                                   std::unique_ptr<AndroidNativeBufferInfo> anbInfo) {
        std::lock_guard<std::mutex> lock(impl.mMutex);
        impl.mDeviceInfo[unboxedDevice].queues[0].push_back(unboxedQueue);
        ImageInfo& imgInfo = impl.mImageInfo[unboxedImage];
        imgInfo.device = unboxedDevice;
        imgInfo.anbInfo = std::move(anbInfo);
    }

    VkResult acquireImageANDROID(Boxed<VkDevice> boxedDevice, VkImage unboxedImage,
                                 VkSemaphore semaphore, VkFence fence) {
        return impl.on_vkAcquireImageANDROID(nullptr, kInvalidSnapshotApiCallHandle, boxedDevice,
                                             unboxedImage, /*nativeFenceFd=*/-1, semaphore, fence);
    }

    VkResult queueSignalReleaseImageANDROID(Boxed<VkQueue> boxedQueue, VkImage unboxedImage,
                                            int* outFenceFd) {
        return impl.on_vkQueueSignalReleaseImageANDROID(nullptr, kInvalidSnapshotApiCallHandle,
                                                        boxedQueue, 0, nullptr, unboxedImage,
                                                        outFenceFd);
    }
};

struct AndroidNativeBufferInfoTestPeer {
    static std::unique_ptr<AndroidNativeBufferInfo> createForTest(
        VulkanDispatch* vk, VkDevice device, VkImage image, bool useVulkanNativeImage = false) {
        std::unique_ptr<AndroidNativeBufferInfo> info(new AndroidNativeBufferInfo());
        info->mDeviceDispatch = vk;
        info->mDevice = device;
        info->mImage = image;
        info->mUseVulkanNativeImage = useVulkanNativeImage;
        info->mQsriWaitFencePool =
            std::make_unique<AndroidNativeBufferInfo::QsriWaitFencePool>(vk, device);
        info->mQsriTimeline = std::make_unique<VkQsriTimeline>();
        return info;
    }

    static std::unique_ptr<VkEmulation> createEmulationForTest(
        gfxstream::host::GlobalState* globalState) {
        std::unique_ptr<VkEmulation> emu(new VkEmulation());
        emu->m_globalState = globalState;
        emu->mDeviceInfo.externalMemoryMode = ExternalMemory::Mode::NotSupported;
        return emu;
    }

    static VkResult getFenceFromPool(AndroidNativeBufferInfo& info, VkFence* outFence) {
        return info.mQsriWaitFencePool->getFenceFromPool(outFence);
    }

    static void returnFenceToPool(AndroidNativeBufferInfo& info, VkFence fence) {
        info.mQsriWaitFencePool->returnFence(fence);
    }
};

namespace {

TEST(VkDecoderGlobalStateDescriptorSetPoolIdTest, BogusPoolIdReturnsNullWithoutCrash) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    VkDevice device = reinterpret_cast<VkDevice>(0x1111'0000);
    VkDescriptorPool pool = reinterpret_cast<VkDescriptorPool>(0x2222'0000);
    VkDescriptorSetLayout setLayout = reinterpret_cast<VkDescriptorSetLayout>(0x3333'0000);

    peer.registerDescriptorPool(pool);

    bool didAlloc = true;
    constexpr uint64_t kBogusPoolId = 0xdeadbeef'cafebabeULL;
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(kBogusPoolId));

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
    uint64_t nullPoolId = reinterpret_cast<uint64_t>(boxedNullSet.value());
    bool didAlloc = true;
    EXPECT_EQ(VK_NULL_HANDLE,
              peer.getOrAllocateDescriptorSetFromPoolAndId(
                  &vk, device, pool, setLayout, nullPoolId, /*pendingAlloc=*/0, &didAlloc));
    EXPECT_FALSE(didAlloc);
    delete_VkDescriptorSet(boxedNullSet);

    Boxed<VkDescriptorSet> boxedValidSet = new_boxed_non_dispatchable_VkDescriptorSet(expectedSet);
    uint64_t validPoolId = reinterpret_cast<uint64_t>(boxedValidSet.value());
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

    peer.registerDescriptorPool(pool, {101, 102, 103, 104});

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
        currentHandle.store(reinterpret_cast<uint64_t>(boxed.value()), std::memory_order_release);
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
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(boxedOld));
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
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(boxed));
    EXPECT_EQ(Boxed<VkSampler>(), unboxed_to_boxed_non_dispatchable_VkSampler(underlying));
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
    BoxedHandleInfo* cmdBufBoxedInfo = sBoxedHandleManager.get(boxedCmdBuf);
    ASSERT_NE(nullptr, cmdBufBoxedInfo);
    cmdBufBoxedInfo->readStream =
        std::make_unique<VulkanMemReadingStream>(nullptr, gfxstream::host::FeatureSet{});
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
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(boxedCmdBuf));
    EXPECT_EQ(1, cmdBufOrder.use_count());
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

struct CleanupTestDispatchState {
    VkResult waitIdleResult = VK_SUCCESS;
    int destroyCalls = 0;
    int nextOrder = 1;
    int freeMemoryOrder = 0;
    int destroyDeviceOrder = 0;
    int destroyInstanceOrder = 0;
};

CleanupTestDispatchState* gCleanupDispatchState = nullptr;

std::pair<VulkanDispatch, VulkanDispatch> makeCleanupTestDispatches(
    CleanupTestDispatchState* state) {
    gCleanupDispatchState = state;
    VulkanDispatch globalVk = {};
    globalVk.vkDestroyInstance = [](VkInstance, const VkAllocationCallbacks*) {
        gCleanupDispatchState->destroyInstanceOrder = gCleanupDispatchState->nextOrder++;
    };
    globalVk.vkDestroyDevice = [](VkDevice, const VkAllocationCallbacks*) {
        gCleanupDispatchState->destroyDeviceOrder = gCleanupDispatchState->nextOrder++;
        ++gCleanupDispatchState->destroyCalls;
    };

    VulkanDispatch deviceVk = {};
    deviceVk.vkDeviceWaitIdle = [](VkDevice) -> VkResult {
        return gCleanupDispatchState->waitIdleResult;
    };
    deviceVk.vkDestroyBuffer = [](VkDevice, VkBuffer, const VkAllocationCallbacks*) {
        ++gCleanupDispatchState->destroyCalls;
    };
    deviceVk.vkFreeMemory = [](VkDevice, VkDeviceMemory, const VkAllocationCallbacks*) {
        gCleanupDispatchState->freeMemoryOrder = gCleanupDispatchState->nextOrder++;
        ++gCleanupDispatchState->destroyCalls;
    };
    deviceVk.vkFreeCommandBuffers = [](VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*) {
        ++gCleanupDispatchState->destroyCalls;
    };
    deviceVk.vkDestroyCommandPool = [](VkDevice, VkCommandPool, const VkAllocationCallbacks*) {
        ++gCleanupDispatchState->destroyCalls;
    };
    deviceVk.vkDestroyDescriptorPool =
        [](VkDevice, VkDescriptorPool, const VkAllocationCallbacks*) {
            ++gCleanupDispatchState->destroyCalls;
        };
    deviceVk.vkDestroyDescriptorSetLayout =
        [](VkDevice, VkDescriptorSetLayout layout, const VkAllocationCallbacks*) {
            if (layout != VK_NULL_HANDLE) ++gCleanupDispatchState->destroyCalls;
        };
    deviceVk.vkDestroyDescriptorUpdateTemplate =
        [](VkDevice, VkDescriptorUpdateTemplate, const VkAllocationCallbacks*) {
            ++gCleanupDispatchState->destroyCalls;
        };
    deviceVk.vkDestroySamplerYcbcrConversion =
        [](VkDevice, VkSamplerYcbcrConversion, const VkAllocationCallbacks*) {
            ++gCleanupDispatchState->destroyCalls;
        };
    deviceVk.vkDestroyShaderModule = [](VkDevice, VkShaderModule, const VkAllocationCallbacks*) {
        ++gCleanupDispatchState->destroyCalls;
    };
    deviceVk.vkDestroyPipeline = [](VkDevice, VkPipeline, const VkAllocationCallbacks*) {
        ++gCleanupDispatchState->destroyCalls;
    };
    deviceVk.vkDestroyPipelineCache = [](VkDevice, VkPipelineCache, const VkAllocationCallbacks*) {
        ++gCleanupDispatchState->destroyCalls;
    };
    deviceVk.vkDestroyPipelineLayout =
        [](VkDevice, VkPipelineLayout layout, const VkAllocationCallbacks*) {
            if (layout != VK_NULL_HANDLE) ++gCleanupDispatchState->destroyCalls;
        };
    deviceVk.vkDestroyFramebuffer = [](VkDevice, VkFramebuffer, const VkAllocationCallbacks*) {
        ++gCleanupDispatchState->destroyCalls;
    };
    deviceVk.vkDestroyRenderPass = [](VkDevice, VkRenderPass, const VkAllocationCallbacks*) {
        ++gCleanupDispatchState->destroyCalls;
    };
    return {globalVk, deviceVk};
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest, DeviceCleanupDeletesAllExtractedBoxedHandles) {
    VkDecoderGlobalStateTestPeer peer;
    const uint64_t baselineHandles = sBoxedHandleManager.getHandlesCount();

    CleanupTestDispatchState dispatchState;
    auto [globalVk, deviceVk] = makeCleanupTestDispatches(&dispatchState);

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xc001'0000ULL);
    CommandBufferCleanupProbe probe =
        peer.registerDeviceObjectsForCleanupTest(&globalVk, &deviceVk, unboxedDevice);

    InstanceObjects::DeviceObjects deviceObjects =
        peer.extractDeviceObjectsForCleanupTest(unboxedDevice);
    EXPECT_EQ(0u, peer.descriptorUpdateTemplateInfoCount());
    EXPECT_EQ(0u, peer.samplerYcbcrConversionInfoCount());

    peer.destroyDeviceObjects(deviceObjects);

    EXPECT_EQ(14, dispatchState.destroyCalls);
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(probe.boxedCmdBuf));
    ASSERT_NE(nullptr, probe.cmdBufOrder);
    EXPECT_EQ(1, probe.cmdBufOrder.use_count());
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest, InstanceCleanupDestroysLostDeviceBeforeInstance) {
    VkDecoderGlobalStateTestPeer peer;
    const uint64_t baselineHandles = sBoxedHandleManager.getHandlesCount();

    CleanupTestDispatchState dispatchState;
    dispatchState.waitIdleResult = VK_ERROR_DEVICE_LOST;
    auto [globalVk, deviceVk] = makeCleanupTestDispatches(&dispatchState);

    VkInstance unboxedInstance = reinterpret_cast<VkInstance>(0xc001'1000ULL);
    VkPhysicalDevice unboxedPhysDev = reinterpret_cast<VkPhysicalDevice>(0xc001'1001ULL);
    Boxed<VkPhysicalDevice> boxedPhysDev = new_boxed_VkPhysicalDevice(unboxedPhysDev, &globalVk);
    peer.registerInstanceWithPhysicalDevicesForCleanupTest(&globalVk, unboxedInstance,
                                                           {unboxedPhysDev}, {boxedPhysDev});

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xc001'1002ULL);
    CommandBufferCleanupProbe probe = peer.registerDeviceObjectsForCleanupTest(
        &globalVk, &deviceVk, unboxedDevice, unboxedPhysDev);

    InstanceObjects instanceObjects = peer.extractInstanceObjectsForCleanupTest(unboxedInstance);
    ASSERT_EQ(1u, instanceObjects.devices.size());

    peer.destroyInstanceObjects(instanceObjects);

    EXPECT_EQ(14, dispatchState.destroyCalls);
    EXPECT_GT(dispatchState.freeMemoryOrder, 0);
    EXPECT_GT(dispatchState.destroyDeviceOrder, dispatchState.freeMemoryOrder);
    EXPECT_GT(dispatchState.destroyInstanceOrder, dispatchState.destroyDeviceOrder);
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(probe.boxedCmdBuf));
    ASSERT_NE(nullptr, probe.cmdBufOrder);
    EXPECT_EQ(1, probe.cmdBufOrder.use_count());
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest,
     DeviceCleanupSkipsDestructionOnNonDeviceLostWaitIdleError) {
    VkDecoderGlobalStateTestPeer peer;
    const uint64_t baselineHandles = sBoxedHandleManager.getHandlesCount();

    CleanupTestDispatchState dispatchState;
    dispatchState.waitIdleResult = VK_ERROR_OUT_OF_HOST_MEMORY;
    auto [globalVk, deviceVk] = makeCleanupTestDispatches(&dispatchState);

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xc001'2000ULL);
    CommandBufferCleanupProbe probe =
        peer.registerDeviceObjectsForCleanupTest(&globalVk, &deviceVk, unboxedDevice);

    InstanceObjects::DeviceObjects deviceObjects =
        peer.extractDeviceObjectsForCleanupTest(unboxedDevice);

    peer.destroyDeviceObjects(deviceObjects);

    EXPECT_EQ(0, dispatchState.destroyCalls);
    EXPECT_NE(nullptr, sBoxedHandleManager.get(probe.boxedCmdBuf));

    // Clean up extracted handles so sBoxedHandleManager returns to baseline.
    dispatchState.waitIdleResult = VK_SUCCESS;
    peer.destroyDeviceObjects(deviceObjects);
    EXPECT_EQ(14, dispatchState.destroyCalls);
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest,
     AsyncQueueSubmitDeviceLostWakesBlockedWaiterAndShortCircuits) {
    VkDecoderGlobalStateTestPeer peer;
    static std::atomic<int> sSubmitCalls{0};
    static std::atomic<int> sWaitOrStatusCalls{0};
    sSubmitCalls.store(0);
    sWaitOrStatusCalls.store(0);

    VulkanDispatch deviceVk = {};
    deviceVk.vkQueueSubmit = [](VkQueue, uint32_t, const VkSubmitInfo*, VkFence) -> VkResult {
        sSubmitCalls.fetch_add(1);
        return VK_ERROR_DEVICE_LOST;
    };
    deviceVk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32,
                                  uint64_t) -> VkResult {
        sWaitOrStatusCalls.fetch_add(1);
        return VK_TIMEOUT;
    };
    deviceVk.vkGetFenceStatus = [](VkDevice, VkFence) -> VkResult {
        sWaitOrStatusCalls.fetch_add(1);
        return VK_NOT_READY;
    };
    deviceVk.vkQueueWaitIdle = [](VkQueue) -> VkResult {
        sWaitOrStatusCalls.fetch_add(1);
        return VK_SUCCESS;
    };
    deviceVk.vkWaitSemaphores = [](VkDevice, const VkSemaphoreWaitInfo*, uint64_t) -> VkResult {
        sWaitOrStatusCalls.fetch_add(1);
        return VK_TIMEOUT;
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xc002'0000ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);
    VkQueue unboxedQueue = reinterpret_cast<VkQueue>(0xc002'0001ULL);
    Boxed<VkQueue> boxedQueue = new_boxed_VkQueue(unboxedQueue, &deviceVk);
    VkFence unboxedFence = reinterpret_cast<VkFence>(0xc002'0002ULL);
    Boxed<VkFence> boxedFence = new_boxed_non_dispatchable_VkFence(unboxedFence);

    peer.registerDeviceAndQueueForSubmitTest(&deviceVk, unboxedDevice, boxedDevice, unboxedQueue,
                                             boxedQueue);
    peer.registerNotWaitableFence(unboxedDevice, &deviceVk, unboxedFence, boxedFence);

    // Block a waiter inside waitForFence(checkWaitState=true) on a kNotWaitable fence before
    // the async submission fails with VK_ERROR_DEVICE_LOST.
    auto waitFuture = std::async(std::launch::async, [&]() {
        return peer.waitForFence(boxedDevice, boxedFence, 5'000'000'000ULL);
    });
    const auto pollDeadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (peer.activeAsyncDeviceWaits(unboxedDevice) == 0 &&
           std::chrono::steady_clock::now() < pollDeadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    ASSERT_EQ(1u, peer.activeAsyncDeviceWaits(unboxedDevice));

    VkSubmitInfo submitInfo = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO};
    EXPECT_EQ(VK_ERROR_DEVICE_LOST, peer.queueSubmit(boxedQueue, 1, &submitInfo, unboxedFence));

    ASSERT_EQ(std::future_status::ready, waitFuture.wait_for(std::chrono::milliseconds(1000)));
    EXPECT_EQ(VK_ERROR_DEVICE_LOST, waitFuture.get());

    // Subsequent submissions and wait/status calls must short-circuit without hitting the driver.
    EXPECT_EQ(VK_ERROR_DEVICE_LOST, peer.queueSubmit(boxedQueue, 1, &submitInfo, unboxedFence));
    EXPECT_EQ(1, sSubmitCalls.load());
    EXPECT_EQ(VK_ERROR_DEVICE_LOST,
              peer.waitForFences(boxedDevice, 1, &unboxedFence, VK_TRUE, 10'000'000ULL));
    EXPECT_EQ(VK_ERROR_DEVICE_LOST, peer.getFenceStatus(boxedDevice, unboxedFence));
    EXPECT_EQ(VK_ERROR_DEVICE_LOST, peer.queueWaitIdle(boxedQueue));
    VkSemaphoreWaitInfo semWaitInfo = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    EXPECT_EQ(VK_ERROR_DEVICE_LOST, peer.waitSemaphores(boxedDevice, &semWaitInfo, 10'000'000ULL));
    EXPECT_EQ(0, sWaitOrStatusCalls.load());

    peer.clearAll();
    delete_VkFence(boxedFence);
    delete_VkQueue(boxedQueue);
    delete_VkDevice(boxedDevice);
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest,
     ResetFencesAndExternalFencePoolPropagateDeviceLost) {
    // Case 1: vkResetFences on regular fences propagates VK_ERROR_DEVICE_LOST and marks device.
    {
        VkDecoderGlobalStateTestPeer peer;
        static std::atomic<int> sStatusCalls{0};
        sStatusCalls.store(0);
        VulkanDispatch vk = {};
        vk.vkResetFences = [](VkDevice, uint32_t, const VkFence*) -> VkResult {
            return VK_ERROR_DEVICE_LOST;
        };
        vk.vkGetFenceStatus = [](VkDevice, VkFence) -> VkResult {
            sStatusCalls.fetch_add(1);
            return VK_NOT_READY;
        };

        VkDevice dev = reinterpret_cast<VkDevice>(0xc002'1000ULL);
        Boxed<VkDevice> boxedDev = new_boxed_VkDevice(dev, &vk);
        peer.registerDeviceWithExternalFencePool(dev, boxedDev, &vk);
        VkFence fence = reinterpret_cast<VkFence>(0xc002'1001ULL);
        Boxed<VkFence> boxedFence = new_boxed_non_dispatchable_VkFence(fence);
        peer.registerFence(dev, &vk, fence, boxedFence);

        EXPECT_EQ(VK_ERROR_DEVICE_LOST, peer.resetFences(boxedDev, 1, &fence));
        EXPECT_EQ(VK_ERROR_DEVICE_LOST, peer.getFenceStatus(boxedDev, fence));
        EXPECT_EQ(0, sStatusCalls.load());

        peer.clearDeviceAndFenceInfo(dev);
        delete_VkFence(boxedFence);
        delete_VkDevice(boxedDev);
    }

    // Case 2: ExternalFencePool::pop observing VK_ERROR_DEVICE_LOST during on_vkCreateFence
    // propagates the error instead of aborting via VK_CHECK.
    {
        VkDecoderGlobalStateTestPeer peer;
        VulkanDispatch vk = {};
        vk.vkGetFenceStatus = [](VkDevice, VkFence) -> VkResult { return VK_ERROR_DEVICE_LOST; };

        VkDevice dev = reinterpret_cast<VkDevice>(0xc002'2000ULL);
        Boxed<VkDevice> boxedDev = new_boxed_VkDevice(dev, &vk);
        peer.registerDeviceWithExternalFencePool(dev, boxedDev, &vk);
        VkFence pooledFence = reinterpret_cast<VkFence>(0xc002'2001ULL);
        peer.addExternalFenceToPool(dev, pooledFence);

        Boxed<VkFence> outFence;
        EXPECT_EQ(VK_ERROR_DEVICE_LOST,
                  peer.createFence(boxedDev, /*exportSyncFd=*/true, &outFence));
        EXPECT_EQ(VK_NULL_HANDLE, outFence.value());
        EXPECT_EQ(1u, peer.popAllExternalFences(dev).size());

        peer.clearDeviceAndFenceInfo(dev);
        delete_VkDevice(boxedDev);
    }

    // Case 3: vkCreateFence failing during external fence reset propagates VK_ERROR_DEVICE_LOST.
    {
        VkDecoderGlobalStateTestPeer peer;
        static std::atomic<int> sCreateFenceCalls{0};
        sCreateFenceCalls.store(0);
        VulkanDispatch vk = {};
        vk.vkCreateFence = [](VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*,
                              VkFence*) -> VkResult {
            sCreateFenceCalls.fetch_add(1);
            return VK_ERROR_DEVICE_LOST;
        };

        VkDevice dev = reinterpret_cast<VkDevice>(0xc002'3000ULL);
        Boxed<VkDevice> boxedDev = new_boxed_VkDevice(dev, &vk);
        peer.registerDeviceWithExternalFencePool(dev, boxedDev, &vk);
        VkFence extFence = reinterpret_cast<VkFence>(0xc002'3001ULL);
        Boxed<VkFence> boxedExtFence = new_boxed_non_dispatchable_VkFence(extFence);
        peer.registerExternalFence(dev, &vk, extFence, boxedExtFence);

        EXPECT_EQ(VK_ERROR_DEVICE_LOST, peer.resetFences(boxedDev, 1, &extFence));
        EXPECT_EQ(VK_ERROR_DEVICE_LOST, peer.resetFences(boxedDev, 1, &extFence));
        EXPECT_EQ(1, sCreateFenceCalls.load());

        peer.clearDeviceAndFenceInfo(dev);
        delete_VkFence(boxedExtFence);
        delete_VkDevice(boxedDev);
    }
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest, WaitForFencesDeviceLostWakesConcurrentWaitSemaphores) {
    VkDecoderGlobalStateTestPeer peer;
    static std::promise<void>* sEnteredSemWait = nullptr;
    std::promise<void> enteredSemWait;
    sEnteredSemWait = &enteredSemWait;

    VulkanDispatch vk = {};
    vk.vkWaitSemaphores = [](VkDevice, const VkSemaphoreWaitInfo*, uint64_t) -> VkResult {
        if (sEnteredSemWait) {
            sEnteredSemWait->set_value();
            sEnteredSemWait = nullptr;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        return VK_TIMEOUT;
    };
    vk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
        return VK_ERROR_DEVICE_LOST;
    };

    VkDevice dev = reinterpret_cast<VkDevice>(0xc002'4000ULL);
    Boxed<VkDevice> boxedDev = new_boxed_VkDevice(dev, &vk);
    peer.registerDeviceWithExternalFencePool(dev, boxedDev, &vk);
    VkFence fence = reinterpret_cast<VkFence>(0xc002'4001ULL);
    Boxed<VkFence> boxedFence = new_boxed_non_dispatchable_VkFence(fence);
    peer.registerFence(dev, &vk, fence, boxedFence);

    VkSemaphoreWaitInfo semWaitInfo = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    auto semWaitFuture = std::async(std::launch::async, [&]() {
        return peer.waitSemaphores(boxedDev, &semWaitInfo, 5'000'000'000ULL);
    });
    ASSERT_EQ(std::future_status::ready,
              enteredSemWait.get_future().wait_for(std::chrono::milliseconds(500)));

    EXPECT_EQ(VK_ERROR_DEVICE_LOST,
              peer.waitForFences(boxedDev, 1, &fence, VK_TRUE, 10'000'000ULL));

    ASSERT_EQ(std::future_status::ready, semWaitFuture.wait_for(std::chrono::milliseconds(1000)));
    EXPECT_EQ(VK_ERROR_DEVICE_LOST, semWaitFuture.get());

    peer.clearDeviceAndFenceInfo(dev);
    delete_VkFence(boxedFence);
    delete_VkDevice(boxedDev);
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest,
     WaitForExportedSemaphoreSyncPropagatesDeviceLostAndShortCircuits) {
    VkDecoderGlobalStateTestPeer peer;
    static std::atomic<int> sWaitCalls{0};
    sWaitCalls.store(0);
    VulkanDispatch vk = {};
    vk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
        sWaitCalls.fetch_add(1);
        return VK_ERROR_DEVICE_LOST;
    };

    VkDevice dev = reinterpret_cast<VkDevice>(0xc002'5000ULL);
    Boxed<VkDevice> boxedDev = new_boxed_VkDevice(dev, &vk);
    peer.registerDeviceWithExternalFencePool(dev, boxedDev, &vk, /*contextId=*/95u);

    VkFence underlyingFence = reinterpret_cast<VkFence>(0xc002'5001ULL);
    constexpr uint64_t kSyncId1 = 101ULL;
    constexpr uint64_t kSyncId2 = 102ULL;
    peer.registerExportSemaphoreSync(dev, &vk, kSyncId1, underlyingFence, /*contextId=*/95u);
    peer.registerExportSemaphoreSync(dev, &vk, kSyncId2, underlyingFence, /*contextId=*/95u);

    EXPECT_EQ(VK_ERROR_DEVICE_LOST,
              peer.waitForFence(boxedDev, Boxed<VkFence>::fromRaw(kSyncId1), 10'000'000ULL));
    EXPECT_EQ(1, sWaitCalls.load());
    EXPECT_FALSE(peer.hasExportSemaphoreSync(dev, kSyncId1));

    // Second exported semaphore wait on the same lost device must short-circuit without calling
    // vkWaitForFences again.
    EXPECT_EQ(VK_ERROR_DEVICE_LOST,
              peer.waitForFence(boxedDev, Boxed<VkFence>::fromRaw(kSyncId2), 10'000'000ULL));
    EXPECT_EQ(1, sWaitCalls.load());
    EXPECT_FALSE(peer.hasExportSemaphoreSync(dev, kSyncId2));

    peer.clearDeviceAndFenceInfo(dev);
    delete_VkDevice(boxedDev);
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest,
     AnbAcquireAndQsriPropagateDeviceLostAndSignalTimeline) {
    // Part 1: QsriWaitFencePool::getFenceFromPool propagates VK_ERROR_DEVICE_LOST on both
    // vkCreateFence and vkResetFences and retains the fence for destructor cleanup.
    {
        static std::atomic<VkResult> sCreateFenceResult{VK_ERROR_DEVICE_LOST};
        static std::atomic<VkResult> sResetFencesResult{VK_ERROR_DEVICE_LOST};
        static std::atomic<int> sDestroyedFences{0};
        sCreateFenceResult.store(VK_ERROR_DEVICE_LOST);
        sResetFencesResult.store(VK_ERROR_DEVICE_LOST);
        sDestroyedFences.store(0);

        VulkanDispatch vk = {};
        vk.vkCreateFence = [](VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*,
                              VkFence* outFence) -> VkResult {
            VkResult res = sCreateFenceResult.load();
            if (res == VK_SUCCESS) {
                *outFence = reinterpret_cast<VkFence>(0xc002'6010ULL);
            }
            return res;
        };
        vk.vkResetFences = [](VkDevice, uint32_t, const VkFence*) -> VkResult {
            return sResetFencesResult.load();
        };
        vk.vkDestroyFence = [](VkDevice, VkFence, const VkAllocationCallbacks*) {
            sDestroyedFences.fetch_add(1);
        };
        vk.vkDestroyImage = [](VkDevice, VkImage, const VkAllocationCallbacks*) {};

        VkDevice dev = reinterpret_cast<VkDevice>(0xc002'6000ULL);
        VkImage img = reinterpret_cast<VkImage>(0xc002'6001ULL);
        {
            auto anbInfo = AndroidNativeBufferInfoTestPeer::createForTest(&vk, dev, img);
            VkFence fence = reinterpret_cast<VkFence>(0xdead'beefULL);
            EXPECT_EQ(VK_ERROR_DEVICE_LOST,
                      AndroidNativeBufferInfoTestPeer::getFenceFromPool(*anbInfo, &fence));
            EXPECT_EQ(VK_NULL_HANDLE, fence);

            sCreateFenceResult.store(VK_SUCCESS);
            EXPECT_EQ(VK_SUCCESS,
                      AndroidNativeBufferInfoTestPeer::getFenceFromPool(*anbInfo, &fence));
            ASSERT_EQ(reinterpret_cast<VkFence>(0xc002'6010ULL), fence);
            AndroidNativeBufferInfoTestPeer::returnFenceToPool(*anbInfo, fence);

            // Second pop hits vkResetFences == VK_ERROR_DEVICE_LOST; fence must remain tracked
            // in the pool and be destroyed by ~QsriWaitFencePool().
            fence = reinterpret_cast<VkFence>(0xdead'beefULL);
            EXPECT_EQ(VK_ERROR_DEVICE_LOST,
                      AndroidNativeBufferInfoTestPeer::getFenceFromPool(*anbInfo, &fence));
            EXPECT_EQ(VK_NULL_HANDLE, fence);
        }
        EXPECT_EQ(1, sDestroyedFences.load());
    }

    // Part 2: on_vkAcquireImageANDROID firstTimeSetup propagates VK_ERROR_DEVICE_LOST, marks the
    // device lost, short-circuits subsequent acquire calls, and on_vkQueueSignalReleaseImageANDROID
    // short-circuits while signaling registered QSRI timeline callbacks.
    {
        VkDecoderGlobalStateTestPeer peer;
        static std::atomic<int> sSubmitCalls{0};
        sSubmitCalls.store(0);
        VulkanDispatch vk = {};
        vk.vkQueueSubmit = [](VkQueue, uint32_t, const VkSubmitInfo*, VkFence) -> VkResult {
            sSubmitCalls.fetch_add(1);
            return VK_ERROR_DEVICE_LOST;
        };
        vk.vkDestroyImage = [](VkDevice, VkImage, const VkAllocationCallbacks*) {};

        VkDevice dev = reinterpret_cast<VkDevice>(0xc002'6100ULL);
        Boxed<VkDevice> boxedDev = new_boxed_VkDevice(dev, &vk);
        VkQueue queue = reinterpret_cast<VkQueue>(0xc002'6101ULL);
        Boxed<VkQueue> boxedQueue = new_boxed_VkQueue(queue, &vk);
        VkImage img = reinterpret_cast<VkImage>(0xc002'6102ULL);
        VkFence fence = reinterpret_cast<VkFence>(0xc002'6103ULL);

        peer.registerDeviceAndQueueForSubmitTest(&vk, dev, boxedDev, queue, boxedQueue);
        auto anbInfo = AndroidNativeBufferInfoTestPeer::createForTest(&vk, dev, img);
        bool qsriCallbackFired = false;
        ASSERT_TRUE(anbInfo->registerQsriCallback(img, [&]() { qsriCallbackFired = true; })
                        .CallbackScheduledOrFired());
        peer.registerAnbImageForDevice(dev, queue, img, std::move(anbInfo));

        EXPECT_EQ(VK_ERROR_DEVICE_LOST,
                  peer.acquireImageANDROID(boxedDev, img, VK_NULL_HANDLE, fence));
        EXPECT_EQ(1, sSubmitCalls.load());

        // Second acquire short-circuits without hitting vkQueueSubmit again.
        EXPECT_EQ(VK_ERROR_DEVICE_LOST,
                  peer.acquireImageANDROID(boxedDev, img, VK_NULL_HANDLE, fence));
        EXPECT_EQ(1, sSubmitCalls.load());

        // QSRI on the lost device short-circuits and signals mQsriTimeline so callbacks fire.
        int fenceFd = 0;
        EXPECT_EQ(VK_ERROR_DEVICE_LOST,
                  peer.queueSignalReleaseImageANDROID(boxedQueue, img, &fenceFd));
        EXPECT_TRUE(qsriCallbackFired);

        peer.clearAll();
        delete_VkQueue(boxedQueue);
        delete_VkDevice(boxedDev);
    }
}

class FakeAnbGlobalState : public gfxstream::host::GlobalState {
   public:
    IColorBufferRef findColorBuffer(uint32_t) override { return nullptr; }
    void openColorBufferByWindow(uint32_t) override {}
    bool closeColorBufferByWindow(uint32_t) override { return false; }
    uint32_t genHandleLocked() override { return ++mNextHandle; }

    bool registerProcessCleanupCallback(void*, uint64_t, std::function<void()>) override {
        return true;
    }
    bool unregisterProcessCleanupCallback(void*) override { return true; }
    std::shared_ptr<const ProcessResources> getProcessResources(uint64_t) override {
        return nullptr;
    }

    gfxstream::base::Lock& getGlobalLock() override { return mGlobalLock; }
    void lockGlobalState() override ACQUIRE(getGlobalLock()) {
        ++lockCount;
        mGlobalLock.lock();
    }
    void unlockGlobalState() override RELEASE(getGlobalLock()) {
        ++unlockCount;
        mGlobalLock.unlock();
    }

    int getColorBufferScreenshot(IColorBuffer*, int, int, int, GfxstreamFormat, void*, const Rect&,
                                 const std::optional<std::array<float, 16>>&) override {
        return -1;
    }

    float getDpr() const override { return 1.0f; }
    int windowWidth() const override { return 0; }
    int windowHeight() const override { return 0; }
    float getPx() const override { return 0.0f; }
    float getPy() const override { return 0.0f; }
    int getZrot() const override { return 0; }

    bool bindContext(uint32_t, uint32_t, uint32_t) override { return false; }

    void invalidateColorBuffer(uint32_t) override {}
    void flushColorBuffer(uint32_t) override {}
    void flushColorBufferFromBytes(uint32_t, const void*, size_t) override {}

    CancelableFuture scheduleAsyncWork(std::function<void()> work, std::string_view) override {
        auto promise = std::make_shared<AutoCancelingPromise>();
        CancelableFuture future = promise->GetFuture();
        pendingTasks.push_back({std::move(work), std::move(promise)});
        return future;
    }

    void runPendingAsyncWork() {
        auto tasks = std::move(pendingTasks);
        pendingTasks.clear();
        for (auto& task : tasks) {
            if (task.work) {
                task.work();
            }
            task.promise->MarkComplete();
        }
    }

    struct PendingAsyncTask {
        std::function<void()> work;
        std::shared_ptr<AutoCancelingPromise> promise;
    };

    int lockCount = 0;
    int unlockCount = 0;
    std::vector<PendingAsyncTask> pendingTasks;

   private:
    gfxstream::base::Lock mGlobalLock;
    uint32_t mNextHandle = 0;
};

TEST(VkDecoderGlobalStateProcessCleanupLeakTest,
     AnbQsriRuntimeDeviceLostPathsRecoverAndSignalTimeline) {
    struct QsriScenario {
        bool useVulkanNativeImage;
        VkResult qsriCreateFenceResult;
        VkResult submitResult;
        VkResult waitResult;
        VkResult expectedQsriResult;
        int expectedDestroyedQsriFences;
        bool expectAsyncTask;
    };

    const QsriScenario scenarios[] = {
        // 1. getFenceFromPool() returns VK_ERROR_DEVICE_LOST.
        {false, VK_ERROR_DEVICE_LOST, VK_SUCCESS, VK_SUCCESS, VK_ERROR_DEVICE_LOST, 0, false},
        // 2. vkQueueSubmit() returns VK_ERROR_DEVICE_LOST; qsriFence is returned to pool.
        {false, VK_SUCCESS, VK_ERROR_DEVICE_LOST, VK_SUCCESS, VK_ERROR_DEVICE_LOST, 1, false},
        // 3. mUseVulkanNativeImage async wait returns VK_ERROR_DEVICE_LOST; onDeviceLost runs.
        {true, VK_SUCCESS, VK_SUCCESS, VK_ERROR_DEVICE_LOST, VK_SUCCESS, 1, true},
        // 4. Non-native synchronous wait returns VK_ERROR_DEVICE_LOST; skips staging readback.
        {false, VK_SUCCESS, VK_SUCCESS, VK_ERROR_DEVICE_LOST, VK_ERROR_DEVICE_LOST, 1, false},
    };

    static const VkFence kQueueFence = reinterpret_cast<VkFence>(0xc002'7010ULL);
    static const VkFence kQsriFence = reinterpret_cast<VkFence>(0xc002'7020ULL);

    for (size_t i = 0; i < std::size(scenarios); ++i) {
        const auto& sc = scenarios[i];
        SCOPED_TRACE(i);

        static std::atomic<int> sCreateFenceCalls{0};
        static std::atomic<VkResult> sQsriCreateFenceResult{VK_SUCCESS};
        static std::atomic<VkResult> sSubmitResult{VK_SUCCESS};
        static std::atomic<VkResult> sWaitResult{VK_SUCCESS};
        static std::atomic<int> sSubmitCalls{0};
        static std::atomic<int> sDestroyedQsriFences{0};
        static std::atomic<int> sInvalidateCalls{0};
        sCreateFenceCalls.store(0);
        sQsriCreateFenceResult.store(sc.qsriCreateFenceResult);
        sSubmitResult.store(sc.submitResult);
        sWaitResult.store(sc.waitResult);
        sSubmitCalls.store(0);
        sDestroyedQsriFences.store(0);
        sInvalidateCalls.store(0);

        VulkanDispatch vk = {};
        vk.vkCreateCommandPool = [](VkDevice, const VkCommandPoolCreateInfo*,
                                    const VkAllocationCallbacks*,
                                    VkCommandPool* outPool) -> VkResult {
            *outPool = reinterpret_cast<VkCommandPool>(0xc002'7001ULL);
            return VK_SUCCESS;
        };
        vk.vkAllocateCommandBuffers = [](VkDevice, const VkCommandBufferAllocateInfo*,
                                         VkCommandBuffer* outCb) -> VkResult {
            *outCb = reinterpret_cast<VkCommandBuffer>(0xc002'7002ULL);
            return VK_SUCCESS;
        };
        vk.vkCreateFence = [](VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*,
                              VkFence* outFence) -> VkResult {
            const int callIdx = sCreateFenceCalls.fetch_add(1);
            if (callIdx == 0) {
                // QueueState::setup() fence.
                *outFence = kQueueFence;
                return VK_SUCCESS;
            }
            const VkResult res = sQsriCreateFenceResult.load();
            if (res == VK_SUCCESS) {
                *outFence = kQsriFence;
            }
            return res;
        };
        vk.vkBeginCommandBuffer = [](VkCommandBuffer, const VkCommandBufferBeginInfo*) -> VkResult {
            return VK_SUCCESS;
        };
        vk.vkCmdPipelineBarrier = [](VkCommandBuffer, VkPipelineStageFlags, VkPipelineStageFlags,
                                     VkDependencyFlags, uint32_t, const VkMemoryBarrier*, uint32_t,
                                     const VkBufferMemoryBarrier*, uint32_t,
                                     const VkImageMemoryBarrier*) {};
        vk.vkCmdCopyImageToBuffer = [](VkCommandBuffer, VkImage, VkImageLayout, VkBuffer, uint32_t,
                                       const VkBufferImageCopy*) {};
        vk.vkEndCommandBuffer = [](VkCommandBuffer) -> VkResult { return VK_SUCCESS; };
        vk.vkQueueSubmit = [](VkQueue, uint32_t, const VkSubmitInfo*, VkFence) -> VkResult {
            sSubmitCalls.fetch_add(1);
            return sSubmitResult.load();
        };
        vk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32,
                                uint64_t) -> VkResult { return sWaitResult.load(); };
        vk.vkInvalidateMappedMemoryRanges = [](VkDevice, uint32_t,
                                               const VkMappedMemoryRange*) -> VkResult {
            sInvalidateCalls.fetch_add(1);
            return VK_SUCCESS;
        };
        vk.vkQueueWaitIdle = [](VkQueue) -> VkResult { return VK_SUCCESS; };
        vk.vkFreeCommandBuffers = [](VkDevice, VkCommandPool, uint32_t, const VkCommandBuffer*) {};
        vk.vkDestroyCommandPool = [](VkDevice, VkCommandPool, const VkAllocationCallbacks*) {};
        vk.vkDestroyFence = [](VkDevice, VkFence fence, const VkAllocationCallbacks*) {
            if (fence == kQsriFence) {
                sDestroyedQsriFences.fetch_add(1);
            }
        };
        vk.vkDestroyImage = [](VkDevice, VkImage, const VkAllocationCallbacks*) {};

        FakeAnbGlobalState fakeGlobalState;
        auto fakeEmu = AndroidNativeBufferInfoTestPeer::createEmulationForTest(&fakeGlobalState);
        VkDecoderGlobalStateTestPeer peer(fakeEmu.get());

        VkDevice dev = reinterpret_cast<VkDevice>(0xc002'7100ULL + i * 0x10);
        Boxed<VkDevice> boxedDev = new_boxed_VkDevice(dev, &vk);
        VkQueue queue = reinterpret_cast<VkQueue>(0xc002'7101ULL + i * 0x10);
        Boxed<VkQueue> boxedQueue = new_boxed_VkQueue(queue, &vk);
        VkImage img = reinterpret_cast<VkImage>(0xc002'7102ULL + i * 0x10);
        VkFence acquireFence = reinterpret_cast<VkFence>(0xc002'7103ULL + i * 0x10);

        peer.registerDeviceAndQueueForSubmitTest(&vk, dev, boxedDev, queue, boxedQueue);
        auto anbInfo = AndroidNativeBufferInfoTestPeer::createForTest(
            &vk, dev, img, sc.useVulkanNativeImage);
        bool qsriCallbackFired = false;
        ASSERT_TRUE(anbInfo->registerQsriCallback(img, [&]() { qsriCallbackFired = true; })
                        .CallbackScheduledOrFired());
        peer.registerAnbImageForDevice(dev, queue, img, std::move(anbInfo));

        int fenceFd = 0;
        EXPECT_EQ(sc.expectedQsriResult,
                  peer.queueSignalReleaseImageANDROID(boxedQueue, img, &fenceFd));
        EXPECT_EQ(-1, fenceFd);
        EXPECT_EQ(1, fakeGlobalState.lockCount);
        EXPECT_EQ(1, fakeGlobalState.unlockCount);
        EXPECT_EQ(0, sInvalidateCalls.load());

        if (sc.expectAsyncTask) {
            ASSERT_EQ(1u, fakeGlobalState.pendingTasks.size());
            EXPECT_FALSE(qsriCallbackFired);
            fakeGlobalState.runPendingAsyncWork();
        } else {
            EXPECT_TRUE(fakeGlobalState.pendingTasks.empty());
        }
        EXPECT_TRUE(qsriCallbackFired);

        // Follow-up acquire must short-circuit with VK_ERROR_DEVICE_LOST without hitting
        // vkQueueSubmit again, proving deviceLost was propagated in every scenario.
        const int submitsBeforeFollowup = sSubmitCalls.load();
        EXPECT_EQ(VK_ERROR_DEVICE_LOST,
                  peer.acquireImageANDROID(boxedDev, img, VK_NULL_HANDLE, acquireFence));
        EXPECT_EQ(submitsBeforeFollowup, sSubmitCalls.load());

        peer.clearAll();
        EXPECT_EQ(sc.expectedDestroyedQsriFences, sDestroyedQsriFences.load());
        delete_VkQueue(boxedQueue);
        delete_VkDevice(boxedDev);
    }
}

TEST(VkDecoderGlobalStateProcessCleanupLeakTest,
     EnumeratePhysicalDevicesReturnsInstanceOwnedHandlesUntilInstanceDestroyed) {
    VkDecoderGlobalStateTestPeer peer;
    const uint64_t baselineHandles = sBoxedHandleManager.getHandlesCount();

    static int sDestroyedInstances = 0;
    sDestroyedInstances = 0;
    VulkanDispatch globalVk = {};
    globalVk.vkDestroyInstance = [](VkInstance, const VkAllocationCallbacks*) {
        ++sDestroyedInstances;
    };

    VkInstance unboxedInstance = reinterpret_cast<VkInstance>(0xd001'0000ULL);
    const std::vector<VkPhysicalDevice> unboxedPhysicalDevices = {
        reinterpret_cast<VkPhysicalDevice>(0xd002'0000ULL),
        reinterpret_cast<VkPhysicalDevice>(0xd003'0000ULL),
    };
    const std::vector<Boxed<VkPhysicalDevice>> boxedPhysicalDevices = {
        new_boxed_VkPhysicalDevice(unboxedPhysicalDevices[0], &globalVk),
        new_boxed_VkPhysicalDevice(unboxedPhysicalDevices[1], &globalVk),
    };
    Boxed<VkInstance> boxedInstance = peer.registerInstanceWithPhysicalDevicesForCleanupTest(
        &globalVk, unboxedInstance, unboxedPhysicalDevices, boxedPhysicalDevices);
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
        EXPECT_EQ(nullptr, sBoxedHandleManager.get(boxedPhysicalDevice));
    }
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(boxedInstance));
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
    uint64_t preallocId = reinterpret_cast<uint64_t>(preallocSlot.value());
    peer.registerPreallocatedPoolWithState(unboxedDevice, unboxedPool, boxedPool, /*maxSets=*/4,
                                           VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                           /*descriptorCount=*/64, {preallocId});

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
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(reinterpret_cast<uint64_t>(boxedSync1)));
    EXPECT_NE(nullptr, sBoxedHandleManager.get(preallocId));
    EXPECT_EQ(0u, peer.descriptorPoolUsedSets(unboxedPool));
    EXPECT_EQ(0u, peer.descriptorPoolUsedCount(unboxedPool));

    // 2. Pool reset deletes non-preallocated boxed handle while keeping preallocated slot alive.
    VkDescriptorSet boxedSync2 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, peer.allocateDescriptorSets(boxedDevice, &allocCi, &boxedSync2));
    bool didAlloc = false;
    ASSERT_NE(VK_NULL_HANDLE, peer.getOrAllocateDescriptorSetFromPoolAndId(
                                  &deviceVk, unboxedDevice, unboxedPool, unboxedLayout, preallocId,
                                  /*pendingAlloc=*/1, &didAlloc));
    ASSERT_EQ(VK_SUCCESS, peer.resetDescriptorPool(boxedDevice, unboxedPool));
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(reinterpret_cast<uint64_t>(boxedSync2)));
    ASSERT_NE(nullptr, sBoxedHandleManager.get(preallocId));
    EXPECT_EQ(0u, sBoxedHandleManager.get(preallocId)->underlying);
    EXPECT_EQ(0u, peer.descriptorPoolUsedSets(unboxedPool));

    // 3. Pool destroy deletes both non-preallocated and preallocated boxed handles.
    VkDescriptorSet boxedSync3 = VK_NULL_HANDLE;
    ASSERT_EQ(VK_SUCCESS, peer.allocateDescriptorSets(boxedDevice, &allocCi, &boxedSync3));
    peer.destroyDescriptorPool(boxedDevice, unboxedPool);
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(reinterpret_cast<uint64_t>(boxedSync3)));
    EXPECT_EQ(nullptr, sBoxedHandleManager.get(preallocId));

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
    uint64_t preallocId = reinterpret_cast<uint64_t>(preallocSlot.value());
    peer.registerPreallocatedPoolWithState(unboxedDevice, unboxedPool, boxedPool, /*maxSets=*/4,
                                           VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                           /*descriptorCount=*/500000, {preallocId});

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

TEST(VkDecoderSeqnoBackoffTest, WaitsWithSleepBackoffAndResumesWhenSeqnoAdvances) {
    VkDecoderGlobalStateTestPeer peer;
    peer.setVulkanQueueSubmitWithCommands(true);

    auto resources = ProcessResources::create();
    ASSERT_NE(nullptr, resources);
    std::atomic<uint32_t>* seqnoPtr = resources->getSequenceNumberPtr();
    ASSERT_NE(nullptr, seqnoPtr);
    EXPECT_EQ(0u, seqnoPtr->load());

    // Build a 20-byte OP_vkTraceAsyncGOOGLE packet with seqno = 2 (waiting for seqno 1).
    std::vector<uint8_t> packet(20, 0);
    const uint32_t opcode = OP_vkTraceAsyncGOOGLE;
    const uint32_t packetLen = 20;
    const uint32_t seqno = 2;
    const uint64_t traceId = 77;
    std::memcpy(packet.data(), &opcode, sizeof(opcode));
    std::memcpy(packet.data() + 4, &packetLen, sizeof(packetLen));
    std::memcpy(packet.data() + 8, &seqno, sizeof(seqno));
    std::memcpy(packet.data() + 12, &traceId, sizeof(traceId));

    std::atomic<bool> shouldExit{false};
    std::atomic<uint64_t> threadCpuTimeUs{0};
    std::promise<void> enteredDecode;
    auto enteredFuture = enteredDecode.get_future();

    auto decodeFuture = std::async(std::launch::async, [&]() -> size_t {
        VkDecoder decoder;
        TrivialStream trivialStream;
        GfxApiLogger logger;
        VkDecoderContext context = {
            .processName = "seqno-backoff-test",
            .gfxApiLogger = &logger,
            .shouldExit = &shouldExit,
        };
        enteredDecode.set_value();
        const size_t consumed =
            decoder.decode(packet.data(), packet.size(), &trivialStream, resources.get(), context);
#if defined(__linux__)
        struct timespec ts = {};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) == 0) {
            threadCpuTimeUs.store(static_cast<uint64_t>(ts.tv_sec) * 1'000'000ULL +
                                  static_cast<uint64_t>(ts.tv_nsec) / 1000ULL);
        }
#endif
        return consumed;
    });
    struct ExitGuard {
        std::atomic<bool>& flag;
        ~ExitGuard() { flag.store(true, std::memory_order_relaxed); }
    } exitGuard{shouldExit};

    ASSERT_EQ(std::future_status::ready, enteredFuture.wait_for(std::chrono::milliseconds(200)));
    // Hold seqno at 0 for 30ms so the decoder enters its backoff loop.
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
    EXPECT_EQ(0u, seqnoPtr->load());

    // Advance seqno to 1; decoder should wake up promptly, process seqno 2, and advance seqno to 2.
    seqnoPtr->store(1, std::memory_order_seq_cst);
    ASSERT_EQ(std::future_status::ready, decodeFuture.wait_for(std::chrono::milliseconds(500)));
    EXPECT_EQ(packet.size(), decodeFuture.get());
    EXPECT_EQ(2u, seqnoPtr->load());
#if defined(__linux__)
    // With a 100 us sleep backoff after 1000 spins, 30ms of waiting should consume well under
    // 10ms of thread CPU time (whereas an unbounded sched_yield loop burns ~30ms of CPU time).
    EXPECT_LT(threadCpuTimeUs.load(), 10'000ULL);
#endif
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest, DefersRecycleUntilExportWaitCompletes) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    static std::atomic<uint64_t> nextReplacement{0x4210'0000ULL};
    nextReplacement.store(0x4210'0000ULL);
    vk.vkCreateFence = [](VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*,
                          VkFence* pFence) -> VkResult {
        *pFence = reinterpret_cast<VkFence>(nextReplacement.fetch_add(1));
        return VK_SUCCESS;
    };
    vk.vkGetFenceStatus = [](VkDevice, VkFence) -> VkResult { return VK_SUCCESS; };
    vk.vkResetFences = [](VkDevice, uint32_t, const VkFence*) -> VkResult { return VK_SUCCESS; };
    vk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
        return VK_SUCCESS;
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0x4200'0001ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &vk);

    constexpr int kExtraDeferredFences = 32;
    VkFence origFence = reinterpret_cast<VkFence>(0x4201'0000ULL);
    VkFence normalFence = reinterpret_cast<VkFence>(0x4201'0100ULL);
    constexpr uint64_t kSyncId = 0x4202'0000ULL;
    std::vector<VkFence> resetList;
    std::vector<Boxed<VkFence>> boxedFences;
    resetList.push_back(origFence);
    boxedFences.push_back(new_boxed_non_dispatchable_VkFence(origFence));
    for (int i = 0; i < kExtraDeferredFences; ++i) {
        VkFence extra = reinterpret_cast<VkFence>(0x4201'0001ULL + i);
        resetList.push_back(extra);
        boxedFences.push_back(new_boxed_non_dispatchable_VkFence(extra));
    }
    resetList.push_back(normalFence);
    boxedFences.push_back(new_boxed_non_dispatchable_VkFence(normalFence));

    peer.registerDeviceWithExternalFencePool(unboxedDevice, boxedDevice, &vk);
    for (size_t i = 0; i < resetList.size(); ++i) {
        const uint32_t pendingWaits = (resetList[i] == normalFence) ? 0u : 1u;
        peer.registerExternalFence(unboxedDevice, &vk, resetList[i], boxedFences[i], pendingWaits);
    }
    peer.registerExportSemaphoreSync(unboxedDevice, &vk, kSyncId, origFence);

    // Reset all external fences in one call so inserting replacements forces mFenceInfo to rehash.
    EXPECT_EQ(VK_SUCCESS, peer.resetFences(boxedDevice, static_cast<uint32_t>(resetList.size()),
                                           resetList.data()));

    {
        auto origSnap = peer.getExportFenceSnapshot(origFence);
        ASSERT_TRUE(origSnap.exists);
        EXPECT_EQ(Boxed<VkFence>{}, origSnap.boxed);
        EXPECT_EQ(1u, origSnap.pendingExportWaits);
        EXPECT_TRUE(origSnap.recycleWhenExportWaitsDone);

        auto pooled = peer.popAllExternalFences(unboxedDevice);
        ASSERT_EQ(1u, pooled.size());
        EXPECT_EQ(normalFence, pooled[0]);
    }

    // Once the exported semaphore sync wait completes, origFence is recycled into the pool.
    EXPECT_EQ(VK_SUCCESS,
              peer.waitForFence(boxedDevice, Boxed<VkFence>::fromRaw(kSyncId), 1'000'000ULL));

    {
        auto origSnap = peer.getExportFenceSnapshot(origFence);
        ASSERT_TRUE(origSnap.exists);
        EXPECT_EQ(0u, origSnap.pendingExportWaits);
        EXPECT_FALSE(origSnap.recycleWhenExportWaitsDone);

        auto pooled = peer.popAllExternalFences(unboxedDevice);
        ASSERT_EQ(1u, pooled.size());
        EXPECT_EQ(origFence, pooled[0]);
    }

    peer.clearDeviceAndFenceInfo(unboxedDevice);
    for (auto boxed : boxedFences) {
        delete_VkFence(boxed);
    }
    delete_VkDevice(boxedDevice);
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest,
     CleanupContextExportedSemaphoreSyncsRecyclesDeferredUnderlyingFence) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0x4200'0002ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &vk);

    constexpr uint32_t kContextId = 7u;
    constexpr uint64_t kSyncId = 1ULL;
    VkFence origFence = reinterpret_cast<VkFence>(0x4203'0000ULL);
    peer.registerDeviceWithExternalFencePool(unboxedDevice, boxedDevice, &vk, kContextId);
    peer.registerExternalFence(unboxedDevice, &vk, origFence, Boxed<VkFence>{},
                               /*pendingExportWaits=*/1u, /*recycleWhenExportWaitsDone=*/true);
    peer.registerExportSemaphoreSync(unboxedDevice, &vk, kSyncId, origFence, kContextId);
    EXPECT_TRUE(peer.hasExportSemaphoreSync(unboxedDevice, kSyncId));

    peer.cleanupContextExportedSemaphoreSyncs(kContextId);

    {
        EXPECT_FALSE(peer.hasExportSemaphoreSync(unboxedDevice, kSyncId));
        auto origSnap = peer.getExportFenceSnapshot(origFence);
        ASSERT_TRUE(origSnap.exists);
        EXPECT_EQ(0u, origSnap.pendingExportWaits);
        EXPECT_FALSE(origSnap.recycleWhenExportWaitsDone);

        auto pooled = peer.popAllExternalFences(unboxedDevice);
        ASSERT_EQ(1u, pooled.size());
        EXPECT_EQ(origFence, pooled[0]);
    }

    peer.clearDeviceAndFenceInfo(unboxedDevice);
    delete_VkDevice(boxedDevice);
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest, PullsAlreadyPooledFenceBackOutOnSemaphoreExport) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    static std::atomic<uint64_t> nextSemaphore{0x4220'0000ULL};
    nextSemaphore.store(0x4220'0000ULL);
    vk.vkCreateSemaphore = [](VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*,
                              VkSemaphore* pSemaphore) -> VkResult {
        *pSemaphore = reinterpret_cast<VkSemaphore>(nextSemaphore.fetch_add(1));
        return VK_SUCCESS;
    };
    vk.vkDestroySemaphore = [](VkDevice, VkSemaphore, const VkAllocationCallbacks*) {};
    vk.vkGetFenceStatus = [](VkDevice, VkFence) -> VkResult { return VK_SUCCESS; };
    vk.vkResetFences = [](VkDevice, uint32_t, const VkFence*) -> VkResult { return VK_SUCCESS; };
    vk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
        return VK_SUCCESS;
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0x4200'0003ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &vk);
    VkFence origFence = reinterpret_cast<VkFence>(0x4205'0000ULL);
    Boxed<VkFence> boxedOrigFence = new_boxed_non_dispatchable_VkFence(origFence);
    VkSemaphore origSemaphore = reinterpret_cast<VkSemaphore>(0x4206'0000ULL);
    Boxed<VkSemaphore> boxedSemaphore = new_boxed_non_dispatchable_VkSemaphore(origSemaphore);
    constexpr uint64_t kSyncId = 0x4207'0000ULL;

    std::promise<void> pendingOp;
    DeviceOpWaitable pendingWaitable = pendingOp.get_future().share();

    peer.registerDeviceWithExternalFencePool(unboxedDevice, boxedDevice, &vk);
    peer.registerExternalFence(unboxedDevice, &vk, origFence, boxedOrigFence);
    peer.registerSemaphoreWithLatestFence(unboxedDevice, &vk, origSemaphore, boxedSemaphore,
                                          origFence, pendingWaitable);

    // Guest destroys origFence before vkGetSemaphoreGOOGLE, pushing it into externalFencePool.
    peer.destroyFence(unboxedDevice, &vk, origFence);

    // Exporting the semaphore while its submission is still pending must pull origFence back out
    // of externalFencePool so pop() cannot reset and reuse it before waitForFence completes.
    EXPECT_EQ(VK_SUCCESS, peer.getSemaphoreGOOGLE(boxedDevice, origSemaphore, kSyncId));
    EXPECT_EQ(VK_NULL_HANDLE, peer.popExternalFence(unboxedDevice));
    {
        auto origSnap = peer.getExportFenceSnapshot(origFence);
        ASSERT_TRUE(origSnap.exists);
        EXPECT_EQ(1u, origSnap.pendingExportWaits);
        EXPECT_TRUE(origSnap.recycleWhenExportWaitsDone);
    }

    // Once waitForFence finishes, origFence is returned to externalFencePool.
    EXPECT_EQ(VK_SUCCESS,
              peer.waitForFence(boxedDevice, Boxed<VkFence>::fromRaw(kSyncId), 1'000'000ULL));
    {
        auto origSnap = peer.getExportFenceSnapshot(origFence);
        ASSERT_TRUE(origSnap.exists);
        EXPECT_EQ(0u, origSnap.pendingExportWaits);
        EXPECT_FALSE(origSnap.recycleWhenExportWaitsDone);

        auto pooled = peer.popAllExternalFences(unboxedDevice);
        ASSERT_EQ(1u, pooled.size());
        EXPECT_EQ(origFence, pooled[0]);
    }

    pendingOp.set_value();
    peer.clearDeviceAndFenceInfo(unboxedDevice);
    delete_VkSemaphore(boxedSemaphore);
    delete_VkFence(boxedOrigFence);
    delete_VkDevice(boxedDevice);
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest,
     SameSyncIdAcrossContextsAndIntegerFenceHandleDoNotCollide) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    static std::atomic<uint64_t> nextSemaphore{0x4230'0000ULL};
    nextSemaphore.store(0x4230'0000ULL);
    vk.vkCreateSemaphore = [](VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*,
                              VkSemaphore* pSemaphore) -> VkResult {
        *pSemaphore = reinterpret_cast<VkSemaphore>(nextSemaphore.fetch_add(1));
        return VK_SUCCESS;
    };
    vk.vkDestroySemaphore = [](VkDevice, VkSemaphore, const VkAllocationCallbacks*) {};
    vk.vkGetFenceStatus = [](VkDevice, VkFence) -> VkResult { return VK_SUCCESS; };
    vk.vkResetFences = [](VkDevice, uint32_t, const VkFence*) -> VkResult { return VK_SUCCESS; };
    vk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
        return VK_SUCCESS;
    };

    VkDevice devA = reinterpret_cast<VkDevice>(0x4200'0010ULL);
    VkDevice devB = reinterpret_cast<VkDevice>(0x4200'0020ULL);
    VkDevice devZeroCtx = reinterpret_cast<VkDevice>(0x4200'0021ULL);
    Boxed<VkDevice> boxedDevA = new_boxed_VkDevice(devA, &vk);
    Boxed<VkDevice> boxedDevB = new_boxed_VkDevice(devB, &vk);
    Boxed<VkDevice> boxedDevZeroCtx = new_boxed_VkDevice(devZeroCtx, &vk);
    peer.registerDeviceWithExternalFencePool(devA, boxedDevA, &vk, /*contextId=*/0u);
    peer.registerDeviceWithExternalFencePool(devB, boxedDevB, &vk, /*contextId=*/20u);
    peer.registerDeviceWithExternalFencePool(devZeroCtx, boxedDevZeroCtx, &vk, /*contextId=*/0u);

    // Integer VkFence handle 1 in mFenceInfo on devA + identical syncId = 1 across both different
    // Virtio-GPU contexts AND multiple devices sharing contextId = 0.
    constexpr uint64_t kSyncId = 1ULL;
    VkFence fenceA = reinterpret_cast<VkFence>(kSyncId);
    VkFence fenceB = reinterpret_cast<VkFence>(0x4231'0000ULL);
    VkFence fenceZeroCtx = reinterpret_cast<VkFence>(0x4231'0001ULL);
    Boxed<VkFence> boxedFenceA = new_boxed_non_dispatchable_VkFence(fenceA);
    Boxed<VkFence> boxedFenceB = new_boxed_non_dispatchable_VkFence(fenceB);
    Boxed<VkFence> boxedFenceZeroCtx = new_boxed_non_dispatchable_VkFence(fenceZeroCtx);
    VkSemaphore semA = reinterpret_cast<VkSemaphore>(0x4232'0001ULL);
    VkSemaphore semB = reinterpret_cast<VkSemaphore>(0x4232'0002ULL);
    VkSemaphore semZeroCtx = reinterpret_cast<VkSemaphore>(0x4232'0003ULL);
    Boxed<VkSemaphore> boxedSemA = new_boxed_non_dispatchable_VkSemaphore(semA);
    Boxed<VkSemaphore> boxedSemB = new_boxed_non_dispatchable_VkSemaphore(semB);
    Boxed<VkSemaphore> boxedSemZeroCtx = new_boxed_non_dispatchable_VkSemaphore(semZeroCtx);

    std::promise<void> pendingOp;
    DeviceOpWaitable pendingWaitable = pendingOp.get_future().share();

    peer.registerExternalFence(devA, &vk, fenceA, boxedFenceA);
    peer.registerExternalFence(devB, &vk, fenceB, boxedFenceB);
    peer.registerExternalFence(devZeroCtx, &vk, fenceZeroCtx, boxedFenceZeroCtx);
    peer.registerSemaphoreWithLatestFence(devA, &vk, semA, boxedSemA, fenceA, pendingWaitable);
    peer.registerSemaphoreWithLatestFence(devB, &vk, semB, boxedSemB, fenceB, pendingWaitable);
    peer.registerSemaphoreWithLatestFence(devZeroCtx, &vk, semZeroCtx, boxedSemZeroCtx,
                                          fenceZeroCtx, pendingWaitable);

    EXPECT_EQ(VK_SUCCESS, peer.getSemaphoreGOOGLE(boxedDevA, semA, kSyncId));
    EXPECT_EQ(VK_SUCCESS, peer.getSemaphoreGOOGLE(boxedDevB, semB, kSyncId));
    EXPECT_EQ(VK_SUCCESS, peer.getSemaphoreGOOGLE(boxedDevZeroCtx, semZeroCtx, kSyncId));
    EXPECT_TRUE(peer.hasExportSemaphoreSync(devA, kSyncId));
    EXPECT_TRUE(peer.hasExportSemaphoreSync(devB, kSyncId));
    EXPECT_TRUE(peer.hasExportSemaphoreSync(devZeroCtx, kSyncId));

    // Context 0 cleanup must be a no-op so shared-zero-context transports cannot wipe other
    // devices' exports.
    peer.cleanupContextExportedSemaphoreSyncs(0u);
    EXPECT_TRUE(peer.hasExportSemaphoreSync(devA, kSyncId));
    EXPECT_TRUE(peer.hasExportSemaphoreSync(devZeroCtx, kSyncId));

    EXPECT_EQ(VK_SUCCESS,
              peer.waitForFence(boxedDevA, Boxed<VkFence>::fromRaw(kSyncId), 1'000'000ULL));
    EXPECT_FALSE(peer.hasExportSemaphoreSync(devA, kSyncId));
    EXPECT_TRUE(peer.hasExportSemaphoreSync(devB, kSyncId));
    EXPECT_TRUE(peer.hasExportSemaphoreSync(devZeroCtx, kSyncId));

    EXPECT_EQ(VK_SUCCESS,
              peer.waitForFence(boxedDevB, Boxed<VkFence>::fromRaw(kSyncId), 1'000'000ULL));
    EXPECT_EQ(VK_SUCCESS,
              peer.waitForFence(boxedDevZeroCtx, Boxed<VkFence>::fromRaw(kSyncId), 1'000'000ULL));
    EXPECT_FALSE(peer.hasExportSemaphoreSync(devB, kSyncId));
    EXPECT_FALSE(peer.hasExportSemaphoreSync(devZeroCtx, kSyncId));

    pendingOp.set_value();
    peer.clearDeviceAndFenceInfo(devA);
    peer.clearDeviceAndFenceInfo(devB);
    peer.clearDeviceAndFenceInfo(devZeroCtx);
    delete_VkSemaphore(boxedSemA);
    delete_VkSemaphore(boxedSemB);
    delete_VkSemaphore(boxedSemZeroCtx);
    delete_VkFence(boxedFenceA);
    delete_VkFence(boxedFenceB);
    delete_VkFence(boxedFenceZeroCtx);
    delete_VkDevice(boxedDevA);
    delete_VkDevice(boxedDevB);
    delete_VkDevice(boxedDevZeroCtx);
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest,
     DestroyDeviceDestroysUnpooledPooledAndDeferredExternalFencesOnce) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch globalVk = {};
    VulkanDispatch deviceVk = {};
    static std::vector<VkFence>* sDestroyedFences = nullptr;
    std::vector<VkFence> destroyedFences;
    sDestroyedFences = &destroyedFences;

    globalVk.vkDestroyDevice = [](VkDevice, const VkAllocationCallbacks*) {};
    deviceVk.vkDeviceWaitIdle = [](VkDevice) -> VkResult { return VK_SUCCESS; };
    deviceVk.vkDestroyDescriptorSetLayout = [](VkDevice, VkDescriptorSetLayout,
                                               const VkAllocationCallbacks*) {};
    deviceVk.vkDestroyPipelineLayout = [](VkDevice, VkPipelineLayout,
                                          const VkAllocationCallbacks*) {};
    deviceVk.vkCreateSemaphore = [](VkDevice, const VkSemaphoreCreateInfo*,
                                    const VkAllocationCallbacks*,
                                    VkSemaphore* pSemaphore) -> VkResult {
        *pSemaphore = reinterpret_cast<VkSemaphore>(0x4240'0099ULL);
        return VK_SUCCESS;
    };
    deviceVk.vkDestroySemaphore = [](VkDevice, VkSemaphore, const VkAllocationCallbacks*) {};
    deviceVk.vkDestroyFence = [](VkDevice, VkFence fence, const VkAllocationCallbacks*) {
        if (sDestroyedFences) {
            sDestroyedFences->push_back(fence);
        }
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0x4200'0030ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);
    peer.registerDeviceWithExternalFencePool(unboxedDevice, boxedDevice, &deviceVk,
                                             /*contextId=*/30u, &globalVk);

    VkFence unpooledFence = reinterpret_cast<VkFence>(0x4240'0001ULL);
    VkFence pooledFence = reinterpret_cast<VkFence>(0x4240'0002ULL);
    VkFence deferredFence = reinterpret_cast<VkFence>(0x4240'0003ULL);
    VkFence unconsumedOpFence = reinterpret_cast<VkFence>(0x4240'0004ULL);
    Boxed<VkFence> boxedUnpooled = new_boxed_non_dispatchable_VkFence(unpooledFence);
    Boxed<VkFence> boxedPooled = new_boxed_non_dispatchable_VkFence(pooledFence);

    peer.registerExternalFence(unboxedDevice, &deviceVk, unpooledFence, boxedUnpooled);
    peer.registerExternalFence(unboxedDevice, &deviceVk, pooledFence, boxedPooled);
    peer.destroyFence(unboxedDevice, &deviceVk, pooledFence);
    delete_VkFence(boxedPooled);
    peer.registerExternalFence(unboxedDevice, &deviceVk, deferredFence, Boxed<VkFence>{},
                               /*pendingExportWaits=*/1u, /*recycleWhenExportWaitsDone=*/true);

    // Also leave an unconsumed vkGetSemaphoreGOOGLE export holding a fenceLifetime deleter.
    std::shared_ptr<void> unconsumedLifetime(reinterpret_cast<void*>(unconsumedOpFence),
                                             [unboxedDevice, &deviceVk, unconsumedOpFence](void*) {
                                                 deviceVk.vkDestroyFence(
                                                     unboxedDevice, unconsumedOpFence, nullptr);
                                             });
    VkSemaphore sem = reinterpret_cast<VkSemaphore>(0x4240'0010ULL);
    Boxed<VkSemaphore> boxedSem = new_boxed_non_dispatchable_VkSemaphore(sem);
    std::promise<void> pendingOp;
    DeviceOpWaitable pendingWaitable = pendingOp.get_future().share();
    peer.registerSemaphoreWithLatestFence(unboxedDevice, &deviceVk, sem, boxedSem,
                                          unconsumedOpFence, pendingWaitable, unconsumedLifetime);
    ASSERT_EQ(VK_SUCCESS, peer.getSemaphoreGOOGLE(boxedDevice, sem, /*syncId=*/55ULL));
    unconsumedLifetime.reset();
    pendingOp.set_value();

    peer.destroyDevice(boxedDevice);
    sDestroyedFences = nullptr;

    EXPECT_FALSE(peer.hasExportSemaphoreSync(unboxedDevice, 55ULL));
    EXPECT_EQ(4u, destroyedFences.size());
    EXPECT_EQ(1, std::count(destroyedFences.begin(), destroyedFences.end(), unpooledFence));
    EXPECT_EQ(1, std::count(destroyedFences.begin(), destroyedFences.end(), pooledFence));
    EXPECT_EQ(1, std::count(destroyedFences.begin(), destroyedFences.end(), deferredFence));
    EXPECT_EQ(1, std::count(destroyedFences.begin(), destroyedFences.end(), unconsumedOpFence));
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest,
     DestroyDeviceWaitsForConcurrentSyncThreadWaitAndFenceLifetime) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch globalVk = {};
    VulkanDispatch deviceVk = {};

    static std::atomic<bool> sDeviceDestroyed{false};
    static std::atomic<bool> sUsedAfterDeviceDestroy{false};
    static std::promise<void>* sEnteredWait = nullptr;
    static std::shared_future<void>* sUnblockWait = nullptr;
    sDeviceDestroyed.store(false);
    sUsedAfterDeviceDestroy.store(false);

    std::promise<void> enteredWait;
    std::promise<void> unblockWaitPromise;
    std::shared_future<void> unblockWait = unblockWaitPromise.get_future().share();
    sEnteredWait = &enteredWait;
    sUnblockWait = &unblockWait;
    struct WaitCallbackResetGuard {
        ~WaitCallbackResetGuard() {
            sEnteredWait = nullptr;
            sUnblockWait = nullptr;
        }
    } waitCallbackResetGuard;

    globalVk.vkDestroyDevice = [](VkDevice, const VkAllocationCallbacks*) {
        sDeviceDestroyed.store(true, std::memory_order_seq_cst);
    };
    deviceVk.vkDeviceWaitIdle = [](VkDevice) -> VkResult { return VK_SUCCESS; };
    deviceVk.vkDestroyDescriptorSetLayout = [](VkDevice, VkDescriptorSetLayout,
                                               const VkAllocationCallbacks*) {};
    deviceVk.vkDestroyPipelineLayout = [](VkDevice, VkPipelineLayout,
                                          const VkAllocationCallbacks*) {};
    deviceVk.vkDestroySemaphore = [](VkDevice, VkSemaphore, const VkAllocationCallbacks*) {};
    deviceVk.vkCreateSemaphore = [](VkDevice, const VkSemaphoreCreateInfo*,
                                    const VkAllocationCallbacks*,
                                    VkSemaphore* pSemaphore) -> VkResult {
        *pSemaphore = reinterpret_cast<VkSemaphore>(0x4250'0099ULL);
        return VK_SUCCESS;
    };
    deviceVk.vkDestroyFence = [](VkDevice, VkFence, const VkAllocationCallbacks*) {
        if (sDeviceDestroyed.load(std::memory_order_seq_cst)) {
            sUsedAfterDeviceDestroy.store(true, std::memory_order_seq_cst);
        }
    };
    deviceVk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32,
                                  uint64_t) -> VkResult {
        if (sEnteredWait) {
            sEnteredWait->set_value();
            sEnteredWait = nullptr;
        }
        if (sUnblockWait) {
            sUnblockWait->wait();
        }
        if (sDeviceDestroyed.load(std::memory_order_seq_cst)) {
            sUsedAfterDeviceDestroy.store(true, std::memory_order_seq_cst);
        }
        return VK_SUCCESS;
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0x4200'0040ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);
    peer.registerDeviceWithExternalFencePool(unboxedDevice, boxedDevice, &deviceVk,
                                             /*contextId=*/40u, &globalVk);

    VkFence createdOpFence = reinterpret_cast<VkFence>(0x4250'0001ULL);
    std::shared_ptr<void> fenceLifetime(
        reinterpret_cast<void*>(createdOpFence), [unboxedDevice, &deviceVk, createdOpFence](void*) {
            deviceVk.vkDestroyFence(unboxedDevice, createdOpFence, nullptr);
        });
    VkSemaphore sem = reinterpret_cast<VkSemaphore>(0x4250'0002ULL);
    Boxed<VkSemaphore> boxedSem = new_boxed_non_dispatchable_VkSemaphore(sem);
    std::promise<void> pendingOp;
    DeviceOpWaitable pendingWaitable = pendingOp.get_future().share();
    peer.registerSemaphoreWithLatestFence(unboxedDevice, &deviceVk, sem, boxedSem, createdOpFence,
                                          pendingWaitable, fenceLifetime);

    constexpr uint64_t kSyncId = 77ULL;
    ASSERT_EQ(VK_SUCCESS, peer.getSemaphoreGOOGLE(boxedDevice, sem, kSyncId));
    // Drop the test's copy so SyncThread holds the sole remaining fenceLifetime reference.
    fenceLifetime.reset();
    pendingOp.set_value();

    auto waitFuture = std::async(std::launch::async, [&]() {
        return peer.waitForFence(boxedDevice, Boxed<VkFence>::fromRaw(kSyncId), 1'000'000'000ULL);
    });
    bool unblockedWait = false;
    struct UnblockWaitGuard {
        std::promise<void>& promise;
        bool& fulfilled;
        ~UnblockWaitGuard() {
            if (!fulfilled) {
                promise.set_value();
                fulfilled = true;
            }
        }
    } unblockWaitGuard{unblockWaitPromise, unblockedWait};

    ASSERT_EQ(std::future_status::ready,
              enteredWait.get_future().wait_for(std::chrono::milliseconds(500)));

    auto destroyFuture = std::async(std::launch::async, [&]() { peer.destroyDevice(boxedDevice); });

    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    unblockWaitPromise.set_value();
    unblockedWait = true;

    ASSERT_EQ(std::future_status::ready, waitFuture.wait_for(std::chrono::milliseconds(500)));
    ASSERT_EQ(std::future_status::ready, destroyFuture.wait_for(std::chrono::milliseconds(500)));
    EXPECT_TRUE(sDeviceDestroyed.load());
    EXPECT_FALSE(sUsedAfterDeviceDestroy.load());
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest, DestroyDeviceWakesAndDrainsWaitingBoxedFence) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch globalVk = {};
    VulkanDispatch deviceVk = {};

    globalVk.vkDestroyDevice = [](VkDevice, const VkAllocationCallbacks*) {};
    deviceVk.vkDeviceWaitIdle = [](VkDevice) -> VkResult { return VK_SUCCESS; };
    deviceVk.vkDestroyDescriptorSetLayout = [](VkDevice, VkDescriptorSetLayout,
                                               const VkAllocationCallbacks*) {};
    deviceVk.vkDestroyPipelineLayout = [](VkDevice, VkPipelineLayout,
                                          const VkAllocationCallbacks*) {};
    deviceVk.vkDestroyFence = [](VkDevice, VkFence, const VkAllocationCallbacks*) {};

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0x4200'0050ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);
    peer.registerDeviceWithExternalFencePool(unboxedDevice, boxedDevice, &deviceVk,
                                             /*contextId=*/50u, &globalVk);

    VkFence fence = reinterpret_cast<VkFence>(0x4260'0001ULL);
    Boxed<VkFence> boxedFence = new_boxed_non_dispatchable_VkFence(fence);
    peer.registerNotWaitableFence(unboxedDevice, &deviceVk, fence, boxedFence);

    auto waitFuture = std::async(std::launch::async, [&]() {
        return peer.waitForFence(boxedDevice, boxedFence, 5'000'000'000ULL);
    });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
    while (peer.activeAsyncDeviceWaits(unboxedDevice) == 0u &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    ASSERT_EQ(1u, peer.activeAsyncDeviceWaits(unboxedDevice));

    peer.destroyDevice(boxedDevice);

    ASSERT_EQ(std::future_status::ready, waitFuture.wait_for(std::chrono::milliseconds(500)));
    EXPECT_EQ(VK_TIMEOUT, waitFuture.get());
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest,
     IgnoresRecycledExternalFenceReusedBeforeSemaphoreExport) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    const VkFence kExpectedOrigFence = reinterpret_cast<VkFence>(0x4208'0000ULL);
    vk.vkCreateFence = [](VkDevice, const VkFenceCreateInfo*, const VkAllocationCallbacks*,
                          VkFence* pFence) -> VkResult {
        *pFence = reinterpret_cast<VkFence>(0x4208'0000ULL);
        return VK_SUCCESS;
    };
    vk.vkGetFenceStatus = [](VkDevice, VkFence) -> VkResult { return VK_SUCCESS; };
    vk.vkResetFences = [](VkDevice, uint32_t, const VkFence*) -> VkResult { return VK_SUCCESS; };
    vk.vkCreateSemaphore = [](VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*,
                              VkSemaphore* pSemaphore) -> VkResult {
        *pSemaphore = reinterpret_cast<VkSemaphore>(0x4208'0099ULL);
        return VK_SUCCESS;
    };
    vk.vkDestroySemaphore = [](VkDevice, VkSemaphore, const VkAllocationCallbacks*) {};

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0x4200'0060ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &vk);
    peer.registerDeviceWithExternalFencePool(unboxedDevice, boxedDevice, &vk, /*contextId=*/60u);

    Boxed<VkFence> boxedF1;
    ASSERT_EQ(VK_SUCCESS, peer.createFence(boxedDevice, /*exportSyncFd=*/true, &boxedF1));
    VkFence origFence = try_unbox_VkFence(boxedF1);
    ASSERT_EQ(kExpectedOrigFence, origFence);

    VkSemaphore sem = reinterpret_cast<VkSemaphore>(0x4208'0001ULL);
    Boxed<VkSemaphore> boxedSem = new_boxed_non_dispatchable_VkSemaphore(sem);
    std::promise<void> pendingOp;
    DeviceOpWaitable pendingWaitable = pendingOp.get_future().share();
    peer.registerSemaphoreWithLatestFence(unboxedDevice, &vk, sem, boxedSem, origFence,
                                          pendingWaitable);

    // Destroy F1 (moves origFence to externalFencePool), then create external fence F2 which pops
    // and resets the same origFence handle before vkGetSemaphoreGOOGLE runs.
    peer.destroyFence(unboxedDevice, &vk, origFence);
    Boxed<VkFence> boxedF2;
    ASSERT_EQ(VK_SUCCESS, peer.createFence(boxedDevice, /*exportSyncFd=*/true, &boxedF2));
    ASSERT_EQ(origFence, try_unbox_VkFence(boxedF2));

    constexpr uint64_t kSyncId = 600ULL;
    EXPECT_EQ(VK_SUCCESS, peer.getSemaphoreGOOGLE(boxedDevice, sem, kSyncId));
    auto snap = peer.getExportFenceSnapshot(origFence);
    ASSERT_TRUE(snap.exists);
    EXPECT_EQ(0u, snap.pendingExportWaits);
    EXPECT_FALSE(snap.recycleWhenExportWaitsDone);
    EXPECT_FALSE(peer.hasExportSemaphoreSync(unboxedDevice, kSyncId));

    pendingOp.set_value();
    peer.clearDeviceAndFenceInfo(unboxedDevice);
    delete_VkSemaphore(boxedSem);
    delete_VkFence(boxedF1);
    delete_VkFence(boxedF2);
    delete_VkDevice(boxedDevice);
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest, RejectsCrossDeviceSemaphoreExport) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    static std::vector<VkSemaphore>* sDestroyedSemaphores = nullptr;
    std::vector<VkSemaphore> destroyedSemaphores;
    sDestroyedSemaphores = &destroyedSemaphores;
    const VkSemaphore kReplacementSem = reinterpret_cast<VkSemaphore>(0x4209'0099ULL);

    vk.vkCreateSemaphore = [](VkDevice, const VkSemaphoreCreateInfo*, const VkAllocationCallbacks*,
                              VkSemaphore* pSemaphore) -> VkResult {
        *pSemaphore = reinterpret_cast<VkSemaphore>(0x4209'0099ULL);
        return VK_SUCCESS;
    };
    vk.vkDestroySemaphore = [](VkDevice, VkSemaphore sem, const VkAllocationCallbacks*) {
        if (sDestroyedSemaphores) {
            sDestroyedSemaphores->push_back(sem);
        }
    };

    VkDevice devA = reinterpret_cast<VkDevice>(0x4200'0071ULL);
    VkDevice devB = reinterpret_cast<VkDevice>(0x4200'0072ULL);
    Boxed<VkDevice> boxedDevA = new_boxed_VkDevice(devA, &vk);
    Boxed<VkDevice> boxedDevB = new_boxed_VkDevice(devB, &vk);
    peer.registerDeviceWithExternalFencePool(devA, boxedDevA, &vk, /*contextId=*/71u);
    peer.registerDeviceWithExternalFencePool(devB, boxedDevB, &vk, /*contextId=*/72u);

    VkFence fenceA = reinterpret_cast<VkFence>(0x4209'0001ULL);
    Boxed<VkFence> boxedFenceA = new_boxed_non_dispatchable_VkFence(fenceA);
    VkSemaphore semA = reinterpret_cast<VkSemaphore>(0x4209'0002ULL);
    Boxed<VkSemaphore> boxedSemA = new_boxed_non_dispatchable_VkSemaphore(semA);
    std::promise<void> pendingOp;
    DeviceOpWaitable pendingWaitable = pendingOp.get_future().share();
    peer.registerExternalFence(devA, &vk, fenceA, boxedFenceA);
    peer.registerSemaphoreWithLatestFence(devA, &vk, semA, boxedSemA, fenceA, pendingWaitable);

    constexpr uint64_t kSyncId = 700ULL;
    EXPECT_EQ(VK_ERROR_INVALID_EXTERNAL_HANDLE, peer.getSemaphoreGOOGLE(boxedDevB, semA, kSyncId));
    sDestroyedSemaphores = nullptr;

    EXPECT_EQ(0, std::count(destroyedSemaphores.begin(), destroyedSemaphores.end(), semA));
    EXPECT_EQ(1,
              std::count(destroyedSemaphores.begin(), destroyedSemaphores.end(), kReplacementSem));
    EXPECT_FALSE(peer.hasExportSemaphoreSync(devB, kSyncId));
    EXPECT_EQ(0u, peer.getExportFenceSnapshot(fenceA).pendingExportWaits);

    pendingOp.set_value();
    peer.clearDeviceAndFenceInfo(devA);
    peer.clearDeviceAndFenceInfo(devB);
    delete_VkSemaphore(boxedSemA);
    delete_VkFence(boxedFenceA);
    delete_VkDevice(boxedDevA);
    delete_VkDevice(boxedDevB);
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest, ClearLockedClearsExportedSemaphoreSyncs) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    VkDevice dev = reinterpret_cast<VkDevice>(0x4200'0080ULL);
    Boxed<VkDevice> boxedDev = new_boxed_VkDevice(dev, &vk);
    peer.registerDeviceWithExternalFencePool(dev, boxedDev, &vk, /*contextId=*/80u);

    VkFence origFence = reinterpret_cast<VkFence>(0x420a'0001ULL);
    constexpr uint64_t kSyncId = 88ULL;
    peer.registerExportSemaphoreSync(dev, &vk, kSyncId, origFence, /*contextId=*/80u);
    ASSERT_TRUE(peer.hasExportSemaphoreSync(dev, kSyncId));

    peer.clearAll();
    EXPECT_FALSE(peer.hasExportSemaphoreSync(dev, kSyncId));
}

TEST(VkDecoderGlobalStateExportFenceRecycleTest, WaitForFenceRejectsUnboxedRawDeviceHandle) {
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch vk = {};
    vk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32, uint64_t) -> VkResult {
        return VK_SUCCESS;
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0x4200'0090ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &vk);
    peer.registerDeviceWithExternalFencePool(unboxedDevice, boxedDevice, &vk, /*contextId=*/90u);

    VkFence origFence = reinterpret_cast<VkFence>(0x420b'0001ULL);
    constexpr uint64_t kSyncId = 99ULL;
    peer.registerExportSemaphoreSync(unboxedDevice, &vk, kSyncId, origFence, /*contextId=*/90u);
    ASSERT_TRUE(peer.hasExportSemaphoreSync(unboxedDevice, kSyncId));

    EXPECT_EQ(VK_SUCCESS, peer.waitForFence(Boxed<VkDevice>::fromRaw(0x4200'0090ULL),
                                            Boxed<VkFence>::fromRaw(kSyncId), 1'000'000ULL));
    EXPECT_TRUE(peer.hasExportSemaphoreSync(unboxedDevice, kSyncId));

    EXPECT_EQ(VK_SUCCESS,
              peer.waitForFence(boxedDevice, Boxed<VkFence>::fromRaw(kSyncId), 1'000'000ULL));
    EXPECT_FALSE(peer.hasExportSemaphoreSync(unboxedDevice, kSyncId));

    peer.clearDeviceAndFenceInfo(unboxedDevice);
    delete_VkDevice(boxedDevice);
}

TEST(VkDecoderAsyncResetsTest, DecodesReplyLessResetOpcodes) {
    VkDecoderGlobalStateTestPeer peer;
    peer.setVulkanQueueSubmitWithCommands(true);

    static VkFence lastResetFence = VK_NULL_HANDLE;
    static VkCommandPool lastResetCmdPool = VK_NULL_HANDLE;
    static VkCommandPoolResetFlags lastResetCmdPoolFlags = 0;
    static VkDescriptorPool lastResetDescPool = VK_NULL_HANDLE;
    static VkDescriptorPoolResetFlags lastResetDescPoolFlags = 0;
    static VkEvent lastResetEvent = VK_NULL_HANDLE;
    lastResetFence = VK_NULL_HANDLE;
    lastResetCmdPool = VK_NULL_HANDLE;
    lastResetCmdPoolFlags = 0;
    lastResetDescPool = VK_NULL_HANDLE;
    lastResetDescPoolFlags = 0;
    lastResetEvent = VK_NULL_HANDLE;

    VulkanDispatch vk = {};
    vk.vkResetFences = [](VkDevice, uint32_t count, const VkFence* pFences) -> VkResult {
        if (count == 1) {
            lastResetFence = pFences[0];
        }
        return VK_SUCCESS;
    };
    vk.vkResetCommandPool = [](VkDevice, VkCommandPool pool,
                               VkCommandPoolResetFlags flags) -> VkResult {
        lastResetCmdPool = pool;
        lastResetCmdPoolFlags = flags;
        return VK_SUCCESS;
    };
    vk.vkResetDescriptorPool = [](VkDevice, VkDescriptorPool pool,
                                  VkDescriptorPoolResetFlags flags) -> VkResult {
        lastResetDescPool = pool;
        lastResetDescPoolFlags = flags;
        return VK_SUCCESS;
    };
    vk.vkResetEvent = [](VkDevice, VkEvent event) -> VkResult {
        lastResetEvent = event;
        return VK_SUCCESS;
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0x5200'0001ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &vk);
    peer.registerDeviceWithExternalFencePool(unboxedDevice, boxedDevice, &vk);
    VkFence unboxedFence = reinterpret_cast<VkFence>(0x5200'0010ULL);
    Boxed<VkFence> boxedFence = new_boxed_non_dispatchable_VkFence(unboxedFence);
    peer.registerFence(unboxedDevice, &vk, unboxedFence, boxedFence);
    VkCommandPool unboxedCmdPool = reinterpret_cast<VkCommandPool>(0x5200'0020ULL);
    Boxed<VkCommandPool> boxedCmdPool = new_boxed_non_dispatchable_VkCommandPool(unboxedCmdPool);
    VkDescriptorPool unboxedDescPool = reinterpret_cast<VkDescriptorPool>(0x5200'0030ULL);
    Boxed<VkDescriptorPool> boxedDescPool =
        new_boxed_non_dispatchable_VkDescriptorPool(unboxedDescPool);
    VkEvent unboxedEvent = reinterpret_cast<VkEvent>(0x5200'0040ULL);
    Boxed<VkEvent> boxedEvent = new_boxed_non_dispatchable_VkEvent(unboxedEvent);

    auto resources = ProcessResources::create();
    ASSERT_NE(nullptr, resources);
    std::atomic<uint32_t>* seqnoPtr = resources->getSequenceNumberPtr();
    ASSERT_NE(nullptr, seqnoPtr);

    auto appendBytes = [](std::vector<uint8_t>& buf, const void* src, size_t n) {
        const auto* bytes = static_cast<const uint8_t*>(src);
        buf.insert(buf.end(), bytes, bytes + n);
    };
    auto appendVal = [&](std::vector<uint8_t>& buf, auto val) {
        appendBytes(buf, &val, sizeof(val));
    };

    std::vector<uint8_t> streamBuf;
    const uint64_t devRaw = boxedDevice.toRaw();

    // 1. OP_vkResetFencesAsyncGOOGLE (seqno 1)
    {
        const uint32_t opcode = OP_vkResetFencesAsyncGOOGLE;
        const uint32_t packetLen = 4 + 4 + 4 + 8 + 4 + 8;
        const uint32_t seqno = 1;
        const uint32_t fenceCount = 1;
        const uint64_t fenceRaw = boxedFence.toRaw();
        appendVal(streamBuf, opcode);
        appendVal(streamBuf, packetLen);
        appendVal(streamBuf, seqno);
        appendVal(streamBuf, devRaw);
        appendVal(streamBuf, fenceCount);
        appendVal(streamBuf, fenceRaw);
    }

    // 2. OP_vkResetCommandPoolAsyncGOOGLE (seqno 2)
    {
        const uint32_t opcode = OP_vkResetCommandPoolAsyncGOOGLE;
        const uint32_t packetLen = 4 + 4 + 4 + 8 + 8 + 4;
        const uint32_t seqno = 2;
        const uint64_t poolRaw = boxedCmdPool.toRaw();
        const VkCommandPoolResetFlags flags = VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT;
        appendVal(streamBuf, opcode);
        appendVal(streamBuf, packetLen);
        appendVal(streamBuf, seqno);
        appendVal(streamBuf, devRaw);
        appendVal(streamBuf, poolRaw);
        appendVal(streamBuf, flags);
    }

    // 3. OP_vkResetDescriptorPoolAsyncGOOGLE (seqno 3)
    {
        const uint32_t opcode = OP_vkResetDescriptorPoolAsyncGOOGLE;
        const uint32_t packetLen = 4 + 4 + 4 + 8 + 8 + 4;
        const uint32_t seqno = 3;
        const uint64_t poolRaw = boxedDescPool.toRaw();
        const VkDescriptorPoolResetFlags flags = 0;
        appendVal(streamBuf, opcode);
        appendVal(streamBuf, packetLen);
        appendVal(streamBuf, seqno);
        appendVal(streamBuf, devRaw);
        appendVal(streamBuf, poolRaw);
        appendVal(streamBuf, flags);
    }

    // 4. OP_vkResetEventAsyncGOOGLE (seqno 4)
    {
        const uint32_t opcode = OP_vkResetEventAsyncGOOGLE;
        const uint32_t packetLen = 4 + 4 + 4 + 8 + 8;
        const uint32_t seqno = 4;
        const uint64_t eventRaw = boxedEvent.toRaw();
        appendVal(streamBuf, opcode);
        appendVal(streamBuf, packetLen);
        appendVal(streamBuf, seqno);
        appendVal(streamBuf, devRaw);
        appendVal(streamBuf, eventRaw);
    }

    VkDecoder decoder;
    TrivialStream trivialStream;
    GfxApiLogger logger;
    std::atomic<bool> shouldExit{false};
    VkDecoderContext context = {
        .processName = "async-resets-test",
        .gfxApiLogger = &logger,
        .shouldExit = &shouldExit,
    };
    const size_t consumed = decoder.decode(streamBuf.data(), streamBuf.size(), &trivialStream,
                                           resources.get(), context);
    EXPECT_EQ(streamBuf.size(), consumed);
    EXPECT_EQ(4u, seqnoPtr->load());
    EXPECT_EQ(unboxedFence, lastResetFence);
    EXPECT_EQ(unboxedCmdPool, lastResetCmdPool);
    EXPECT_EQ(VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT, lastResetCmdPoolFlags);
    EXPECT_EQ(unboxedDescPool, lastResetDescPool);
    EXPECT_EQ(0u, lastResetDescPoolFlags);
    EXPECT_EQ(unboxedEvent, lastResetEvent);

    peer.clearDeviceAndFenceInfo(unboxedDevice);
    delete_VkEvent(boxedEvent);
    delete_VkDescriptorPool(boxedDescPool);
    delete_VkCommandPool(boxedCmdPool);
    delete_VkFence(boxedFence);
    delete_VkDevice(boxedDevice);
}

TEST(VkDecoderGlobalStateCoherentEmulationTest,
     FlushesOnSubmitAndInvalidatesOnWaitsForTrackedDriverMappedMemory) {
    const size_t baselineHandles = sBoxedHandleManager.getHandlesCount();
    VkDecoderGlobalStateTestPeer peer;
    peer.setDisableCoherentMemoryAndEmulate(true);

    static std::vector<VkDeviceMemory> sFlushedMemories;
    static std::vector<VkDeviceMemory> sInvalidatedMemories;
    static std::vector<std::string> sSyncOrder;
    sFlushedMemories.clear();
    sInvalidatedMemories.clear();
    sSyncOrder.clear();

    VulkanDispatch deviceVk = {};
    deviceVk.vkFlushMappedMemoryRanges = [](VkDevice, uint32_t rangeCount,
                                            const VkMappedMemoryRange* pRanges) -> VkResult {
        for (uint32_t i = 0; i < rangeCount; ++i) {
            sFlushedMemories.push_back(pRanges[i].memory);
        }
        sSyncOrder.push_back("flush");
        return VK_SUCCESS;
    };
    deviceVk.vkInvalidateMappedMemoryRanges = [](VkDevice, uint32_t rangeCount,
                                                 const VkMappedMemoryRange* pRanges) -> VkResult {
        for (uint32_t i = 0; i < rangeCount; ++i) {
            sInvalidatedMemories.push_back(pRanges[i].memory);
        }
        sSyncOrder.push_back("invalidate");
        return VK_SUCCESS;
    };
    deviceVk.vkQueueSubmit = [](VkQueue, uint32_t, const VkSubmitInfo*, VkFence) -> VkResult {
        return VK_SUCCESS;
    };
    deviceVk.vkQueueWaitIdle = [](VkQueue) -> VkResult { return VK_SUCCESS; };
    deviceVk.vkGetFenceStatus = [](VkDevice, VkFence) -> VkResult { return VK_SUCCESS; };
    deviceVk.vkWaitForFences = [](VkDevice, uint32_t, const VkFence*, VkBool32,
                                  uint64_t) -> VkResult { return VK_SUCCESS; };
    deviceVk.vkDestroyFence = [](VkDevice, VkFence, const VkAllocationCallbacks*) {};

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xf001'0000ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);
    VkQueue unboxedQueue = reinterpret_cast<VkQueue>(0xf002'0000ULL);
    Boxed<VkQueue> boxedQueue = new_boxed_VkQueue(unboxedQueue, &deviceVk);
    VkFence unboxedFence = reinterpret_cast<VkFence>(0xf003'0000ULL);
    Boxed<VkFence> boxedFence = new_boxed_non_dispatchable_VkFence(unboxedFence);

    peer.registerDeviceAndQueueForSubmitTest(&deviceVk, unboxedDevice, boxedDevice, unboxedQueue,
                                             boxedQueue);
    peer.registerNotWaitableFence(unboxedDevice, &deviceVk, unboxedFence, boxedFence);

    alignas(64) uint8_t driverMappedBuf[128] = {};
    alignas(64) uint8_t preMappedSharedBuf[128] = {};
    alignas(64) uint8_t untrackedBuf[128] = {};
    VkDeviceMemory driverMappedMem = reinterpret_cast<VkDeviceMemory>(0xf010'0001ULL);
    VkDeviceMemory preMappedSharedMem = reinterpret_cast<VkDeviceMemory>(0xf010'0002ULL);
    VkDeviceMemory unmappedMem = reinterpret_cast<VkDeviceMemory>(0xf010'0003ULL);
    VkDeviceMemory untrackedMem = reinterpret_cast<VkDeviceMemory>(0xf010'0004ULL);

    peer.registerMemoryForCoherentEmulationTest(unboxedDevice, driverMappedMem, driverMappedBuf,
                                                sizeof(driverMappedBuf), /*needUnmap=*/true,
                                                /*hasSharedMemory=*/true, /*tracked=*/true);
    peer.registerMemoryForCoherentEmulationTest(unboxedDevice, preMappedSharedMem,
                                                preMappedSharedBuf, sizeof(preMappedSharedBuf),
                                                /*needUnmap=*/false, /*hasSharedMemory=*/true,
                                                /*tracked=*/true);
    peer.registerMemoryForCoherentEmulationTest(unboxedDevice, unmappedMem, nullptr, 128,
                                                /*needUnmap=*/false, /*hasSharedMemory=*/false,
                                                /*tracked=*/true);
    peer.registerMemoryForCoherentEmulationTest(unboxedDevice, untrackedMem, untrackedBuf,
                                                sizeof(untrackedBuf), /*needUnmap=*/true,
                                                /*hasSharedMemory=*/true, /*tracked=*/false);

    ASSERT_EQ(VK_SUCCESS, peer.queueSubmit(boxedQueue, 0, nullptr, unboxedFence));
    EXPECT_EQ((std::vector<VkDeviceMemory>{driverMappedMem}), sFlushedMemories);
    EXPECT_TRUE(sInvalidatedMemories.empty());
    EXPECT_EQ((std::vector<std::string>{"flush"}), sSyncOrder);

    sFlushedMemories.clear();
    sInvalidatedMemories.clear();
    sSyncOrder.clear();
    ASSERT_EQ(VK_SUCCESS, peer.queueWaitIdle(boxedQueue));
    EXPECT_EQ((std::vector<VkDeviceMemory>{driverMappedMem}), sFlushedMemories);
    EXPECT_EQ((std::vector<VkDeviceMemory>{driverMappedMem}), sInvalidatedMemories);
    EXPECT_EQ((std::vector<std::string>{"flush", "invalidate"}), sSyncOrder);

    sFlushedMemories.clear();
    sInvalidatedMemories.clear();
    sSyncOrder.clear();
    ASSERT_EQ(VK_SUCCESS, peer.getFenceStatus(boxedDevice, unboxedFence));
    EXPECT_EQ((std::vector<VkDeviceMemory>{driverMappedMem}), sFlushedMemories);
    EXPECT_EQ((std::vector<VkDeviceMemory>{driverMappedMem}), sInvalidatedMemories);
    EXPECT_EQ((std::vector<std::string>{"flush", "invalidate"}), sSyncOrder);

    sFlushedMemories.clear();
    sInvalidatedMemories.clear();
    sSyncOrder.clear();
    ASSERT_EQ(VK_SUCCESS, peer.waitForFences(boxedDevice, 1, &unboxedFence, VK_TRUE, 0));
    EXPECT_EQ((std::vector<VkDeviceMemory>{driverMappedMem}), sFlushedMemories);
    EXPECT_EQ((std::vector<VkDeviceMemory>{driverMappedMem}), sInvalidatedMemories);
    EXPECT_EQ((std::vector<std::string>{"flush", "invalidate"}), sSyncOrder);

    peer.clearDeviceAndFenceInfo(unboxedDevice);
    delete_VkFence(boxedFence);
    delete_VkQueue(boxedQueue);
    delete_VkDevice(boxedDevice);
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

#if defined(__linux__)
TEST(VkDecoderGlobalStateCoherentEmulationTest,
     GetBlobSkipsDuplicateHostMappingOnDescriptorExportAndAssignsHostmemIdOnMappingPath) {
    const size_t baselineHandles = sBoxedHandleManager.getHandlesCount();
    VkDecoderGlobalStateTestPeer peer;
    VulkanDispatch deviceVk = {};
    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xf001'1000ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);
    VkQueue unboxedQueue = reinterpret_cast<VkQueue>(0xf002'1000ULL);
    Boxed<VkQueue> boxedQueue = new_boxed_VkQueue(unboxedQueue, &deviceVk);
    peer.registerDeviceAndQueueForSubmitTest(&deviceVk, unboxedDevice, boxedDevice, unboxedQueue,
                                             boxedQueue);
    constexpr uint32_t kContextId = 7u;
    peer.setDeviceContextId(unboxedDevice, kContextId);

    // 1. Descriptor-export path (needUnmap == true, sharedMemory set): must register blob
    // descriptor without adding a duplicate ExternalObjectManager mapping.
    constexpr uint64_t kExportBlobId = 501u;
    alignas(4096) uint8_t buf[4096] = {};
    VkDeviceMemory exportMem = reinterpret_cast<VkDeviceMemory>(0xf010'1001ULL);
    peer.setAllocateHostVisibleAsUdmabuf(true);
    ASSERT_TRUE(peer.registerMemoryForGetBlobTest(unboxedDevice, exportMem, buf, sizeof(buf),
                                                  /*needUnmap=*/true, kExportBlobId,
                                                  MAP_CACHE_CACHED,
                                                  /*withOpenSharedMemory=*/true));
    ASSERT_EQ(VK_SUCCESS, peer.getBlobGOOGLE(boxedDevice, exportMem));
    EXPECT_TRUE(ExternalObjectManager::get()
                    ->removeBlobDescriptorInfo(kContextId, kExportBlobId)
                    .has_value());
    EXPECT_FALSE(
        ExternalObjectManager::get()->removeMapping(kContextId, kExportBlobId).has_value());
    EXPECT_EQ(std::make_pair(uint64_t{0}, false), peer.getMemoryHostmemIdAndMapped(exportMem));

    // 2. Host-mapping else path (needUnmap == true, no sharedMemory): must register mapping and
    // record hostmemId = blobId.
    constexpr uint64_t kMapBlobId = 502u;
    alignas(4096) uint8_t buf2[4096] = {};
    VkDeviceMemory mapMem = reinterpret_cast<VkDeviceMemory>(0xf010'1002ULL);
    peer.setAllocateHostVisibleAsUdmabuf(false);
    ASSERT_TRUE(peer.registerMemoryForGetBlobTest(unboxedDevice, mapMem, buf2, sizeof(buf2),
                                                  /*needUnmap=*/true, kMapBlobId, MAP_CACHE_CACHED,
                                                  /*withOpenSharedMemory=*/false));
    ASSERT_EQ(VK_SUCCESS, peer.getBlobGOOGLE(boxedDevice, mapMem));
    auto removedMap = ExternalObjectManager::get()->removeMapping(kContextId, kMapBlobId);
    ASSERT_TRUE(removedMap.has_value());
    EXPECT_EQ(buf2, removedMap->addr);
    EXPECT_EQ(std::make_pair(kMapBlobId, true), peer.getMemoryHostmemIdAndMapped(mapMem));

    peer.clearAll();
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}

TEST(VkDecoderGlobalStateCoherentEmulationTest,
     GetBlobLazilyMapsHostVisibleBlobAndSkipsBoundColorBuffer) {
    const size_t baselineHandles = sBoxedHandleManager.getHandlesCount();
    VkDecoderGlobalStateTestPeer peer;
    peer.setDisableCoherentMemoryAndEmulate(true);
    peer.setAllocateHostVisibleAsUdmabuf(true);

    alignas(64) static uint8_t sBlobBuf[4096] = {};
    static std::vector<VkDeviceMemory> sMappedMemories;
    sMappedMemories.clear();

    VulkanDispatch deviceVk = {};
    deviceVk.vkMapMemory = [](VkDevice, VkDeviceMemory mem, VkDeviceSize, VkDeviceSize,
                              VkMemoryMapFlags, void** ppData) -> VkResult {
        sMappedMemories.push_back(mem);
        *ppData = sBlobBuf;
        return VK_SUCCESS;
    };

    VkDevice unboxedDevice = reinterpret_cast<VkDevice>(0xf001'2000ULL);
    Boxed<VkDevice> boxedDevice = new_boxed_VkDevice(unboxedDevice, &deviceVk);
    VkQueue unboxedQueue = reinterpret_cast<VkQueue>(0xf002'2000ULL);
    Boxed<VkQueue> boxedQueue = new_boxed_VkQueue(unboxedQueue, &deviceVk);
    peer.registerDeviceAndQueueForSubmitTest(&deviceVk, unboxedDevice, boxedDevice, unboxedQueue,
                                             boxedQueue);
    constexpr uint32_t kContextId = 9u;
    peer.setDeviceContextId(unboxedDevice, kContextId);

    VkDeviceMemory blobMem = reinterpret_cast<VkDeviceMemory>(0xf010'2001ULL);
    VkDeviceMemory cbMem = reinterpret_cast<VkDeviceMemory>(0xf010'2002ULL);
    ASSERT_TRUE(peer.registerMemoryForGetBlobTest(unboxedDevice, blobMem, nullptr, 4096,
                                                  /*needUnmap=*/false, 601u, MAP_CACHE_CACHED,
                                                  /*withOpenSharedMemory=*/true));
    ASSERT_TRUE(peer.registerMemoryForGetBlobTest(unboxedDevice, cbMem, nullptr, 4096,
                                                  /*needUnmap=*/false, 602u, MAP_CACHE_CACHED,
                                                  /*withOpenSharedMemory=*/true,
                                                  /*boundColorBuffer=*/HandleType{77}));

    // Regular host-visible blob lazily maps on vkGetBlobGOOGLE and enters per-device tracking.
    ASSERT_EQ(VK_SUCCESS, peer.getBlobGOOGLE(boxedDevice, blobMem));
    EXPECT_TRUE(ExternalObjectManager::get()->removeBlobDescriptorInfo(kContextId, 601u).has_value());
    EXPECT_EQ((std::vector<VkDeviceMemory>{blobMem}), sMappedMemories);
    EXPECT_TRUE(peer.isTrackedEmulatedCoherent(unboxedDevice, blobMem));

    // Bound ColorBuffer scanout allocation is not host-mapped or tracked for coherent sync.
    sMappedMemories.clear();
    ASSERT_EQ(VK_SUCCESS, peer.getBlobGOOGLE(boxedDevice, cbMem));
    EXPECT_TRUE(ExternalObjectManager::get()->removeBlobDescriptorInfo(kContextId, 602u).has_value());
    EXPECT_TRUE(sMappedMemories.empty());
    EXPECT_FALSE(peer.isTrackedEmulatedCoherent(unboxedDevice, cbMem));

    peer.clearAll();
    EXPECT_EQ(baselineHandles, sBoxedHandleManager.getHandlesCount());
}
#endif

#if !defined(_WIN32)
TEST(VkCommonOperationsExternalMemoryTest, DupExternalMemoryHandlesAhbAndPosixFds) {
    // Non-owning AHB handle passes through unchanged without calling dup().
    constexpr ExternalHandleType kDummyAhbPtr = 0x12345678LL;
    auto ahbDup = dupExternalMemory(ExternalHandleInfo{
        .handle = kDummyAhbPtr,
        .streamHandleType = STREAM_HANDLE_TYPE_PLATFORM_AHB,
    });
    ASSERT_TRUE(ahbDup.has_value());
    EXPECT_EQ(ahbDup->handle, kDummyAhbPtr);
    EXPECT_EQ(ahbDup->streamHandleType, static_cast<uint32_t>(STREAM_HANDLE_TYPE_PLATFORM_AHB));

    // POSIX fd blob handle types duplicate the underlying fd.
    for (uint32_t handleType : {
             static_cast<uint32_t>(STREAM_HANDLE_TYPE_MEM_OPAQUE_FD),
             static_cast<uint32_t>(STREAM_HANDLE_TYPE_MEM_DMABUF),
             static_cast<uint32_t>(STREAM_HANDLE_TYPE_MEM_SHM),
         }) {
        int pipeFds[2] = {-1, -1};
        ASSERT_EQ(pipe(pipeFds), 0);
        close(pipeFds[1]);
        gfxstream::base::ManagedDescriptor readFd(pipeFds[0]);
        auto duped = dupExternalMemory(ExternalHandleInfo{
            .handle = pipeFds[0],
            .streamHandleType = handleType,
        });
        ASSERT_TRUE(duped.has_value());
        gfxstream::base::ManagedDescriptor dupedFd(duped->getFd());
        EXPECT_NE(duped->getFd(), pipeFds[0]);
        EXPECT_GE(duped->getFd(), 0);
        EXPECT_EQ(duped->streamHandleType, handleType);
    }

    // Negative fd and missing handleInfo are rejected.
    EXPECT_FALSE(dupExternalMemory(ExternalHandleInfo{
                                       .handle = -1,
                                       .streamHandleType = STREAM_HANDLE_TYPE_MEM_SHM,
                                   })
                     .has_value());
    EXPECT_FALSE(dupExternalMemory(std::nullopt).has_value());
}
#endif

}  // namespace
}  // namespace vk
}  // namespace host
}  // namespace gfxstream
