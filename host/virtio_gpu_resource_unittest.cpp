// Copyright (C) 2026 The Android Open Source Project
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "virtio_gpu_resource.h"

#include <cerrno>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#if !defined(_WIN32)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <gtest/gtest.h>

#include "gfxstream/virtio-gpu-gfxstream-renderer.h"
#include "virtgpu_gfxstream_protocol.h"
#include "virtio_gpu_format_utils.h"
#include "virtio_gpu_frontend.h"
#include "virtio_gpu_pipe.h"

namespace gfxstream {
namespace host {
namespace {

TEST(VirtioGpuFormatUtilsSecurityTest, GetTransferOffsetAndSize64BitNoOverflow) {
    // 65536 * 65536 * 4 = 16 GiB (wraps 32-bit uint32_t to 0 without size_t widening)
    const size_t offset = GetTransferOffset(VIRGL_FORMAT_R8G8B8A8_UNORM,
                                            /*totalWidth=*/65536,
                                            /*totalHeight=*/65536,
                                            /*x=*/0,
                                            /*y=*/65535,
                                            /*w=*/65536,
                                            /*h=*/1);
    EXPECT_EQ(offset, static_cast<size_t>(65535ULL) * 65536ULL * 4ULL);

    const size_t rgbSize = GetTransferSize(VIRGL_FORMAT_R8G8B8A8_UNORM,
                                           /*totalWidth=*/65536,
                                           /*totalHeight=*/65536,
                                           /*x=*/0,
                                           /*y=*/0,
                                           /*w=*/65536,
                                           /*h=*/65536);
    EXPECT_EQ(rgbSize, 65536ULL * 65536ULL * 4ULL);

    const size_t yuvSize = GetTransferSize(VIRGL_FORMAT_YV12,
                                           /*totalWidth=*/65536,
                                           /*totalHeight=*/65536,
                                           /*x=*/0,
                                           /*y=*/0,
                                           /*w=*/65536,
                                           /*h=*/65536);
    EXPECT_GT(yuvSize, 0x100000000ULL);

    // Zero width/height must never underflow (h - 1U)
    EXPECT_EQ(GetTransferSize(VIRGL_FORMAT_R8G8B8A8_UNORM, 16, 16, 0, 0, 16, 0), 0U);
    EXPECT_EQ(GetTransferSize(VIRGL_FORMAT_R8G8B8A8_UNORM, 0, 16, 0, 0, 16, 16), 0U);
}

TEST(VirtioGpuFormatUtilsTest, GetGfxstreamFormatFromDrmFormat) {
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_ABGR8888),
              GfxstreamFormat::R8G8B8A8_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_XBGR8888),
              GfxstreamFormat::R8G8B8X8_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_ARGB8888),
              GfxstreamFormat::B8G8R8A8_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_XRGB8888),
              GfxstreamFormat::B8G8R8A8_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_BGR888), GfxstreamFormat::R8G8B8_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_RGB888), GfxstreamFormat::R8G8B8_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_RGB565), GfxstreamFormat::R5G6B5_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_RG88), GfxstreamFormat::R8G8_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_GR88), GfxstreamFormat::R8G8_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_R8), GfxstreamFormat::R8_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_R16), GfxstreamFormat::R16_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_ABGR16161616F),
              GfxstreamFormat::R16G16B16A16_FLOAT);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_ABGR2101010),
              GfxstreamFormat::R10G10B10A2_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_XBGR2101010),
              GfxstreamFormat::R10G10B10A2_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_ARGB2101010),
              GfxstreamFormat::B10G10R10A2_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_XRGB2101010),
              GfxstreamFormat::B10G10R10A2_UNORM);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_NV12), GfxstreamFormat::NV12);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_NV21), GfxstreamFormat::NV21);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_P010), GfxstreamFormat::P010);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_P210), GfxstreamFormat::P210);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_YUV420), GfxstreamFormat::YV21);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(DRM_FORMAT_YVU420), GfxstreamFormat::YV12);
    EXPECT_EQ(GetGfxstreamFormatFromDrmFormat(0), std::nullopt);
}

TEST(VirtioGpuFrontendImportResourceTest, ValidatesImportArgumentsAndHandlesExistingResource) {
    VirtioGpuFrontend frontend;

    struct stream_renderer_handle dummyHandle = {
        .os_handle = -1,
        .handle_type = STREAM_HANDLE_TYPE_MEM_DMABUF,
    };
    struct stream_renderer_import_data dummyData = {
        .flags = 0,
        .size = 4096,
    };

    // Null import_handle or import_data must return -EINVAL.
    EXPECT_EQ(frontend.importResource(1, nullptr, &dummyData), -EINVAL);
    EXPECT_EQ(frontend.importResource(1, &dummyHandle, nullptr), -EINVAL);

    // Null arguments to VirtioGpuResource::Create must return std::nullopt.
    EXPECT_FALSE(VirtioGpuResource::Create(1, nullptr, &dummyData).has_value());
    EXPECT_FALSE(VirtioGpuResource::Create(1, &dummyHandle, nullptr).has_value());

    // STREAM_RENDERER_IMPORT_FLAG_RESOURCE_EXISTS on non-existent resource must return -EINVAL.
    struct stream_renderer_import_data existsData = {
        .flags = STREAM_RENDERER_IMPORT_FLAG_RESOURCE_EXISTS,
        .size = 4096,
    };
    EXPECT_EQ(frontend.importResource(999, &dummyHandle, &existsData), -EINVAL);

    // Create a PIPE resource with handle 1.
    struct stream_renderer_resource_create_args createArgs = {
        .handle = 1,
        .target = 0,
        .format = VIRGL_FORMAT_R8_UNORM,
        .bind = VIRGL_BIND_CUSTOM,
        .width = 64,
        .height = 1,
        .depth = 1,
        .array_size = 1,
    };
    ASSERT_EQ(frontend.createResource(&createArgs, nullptr, 0), 0);

#if !defined(_WIN32)
    // Importing an already-existing resource without STREAM_RENDERER_IMPORT_FLAG_RESOURCE_EXISTS
    // succeeds (returns 0) and closes the transferred file descriptor.
    int pipeFds[2] = {-1, -1};
    ASSERT_EQ(pipe(pipeFds), 0);
    close(pipeFds[1]);

    struct stream_renderer_handle transferredHandle = {
        .os_handle = pipeFds[0],
        .handle_type = STREAM_HANDLE_TYPE_MEM_DMABUF,
    };
    EXPECT_EQ(frontend.importResource(1, &transferredHandle, &dummyData), 0);
    EXPECT_EQ(fcntl(pipeFds[0], F_GETFD), -1);
    EXPECT_EQ(errno, EBADF);
#endif
}

TEST(VirtioGpuResourceSecurityTest, RejectsPipeTransferReadAndWriteOutOfBoundsAndOverflow) {
    struct stream_renderer_resource_create_args args = {
        .handle = 1,
        .target = 0,                      // PIPE_BUFFER
        .format = VIRGL_FORMAT_R8_UNORM,
        .bind = VIRGL_BIND_CUSTOM,        // VirtioGpuResourceType::PIPE
        .width = 0x2000,
        .height = 1,
        .depth = 1,
        .array_size = 1,
    };

    // Attach only 4 KiB linear backing buffer.
    std::vector<uint8_t> backing(4096, 0x41);
    struct iovec iov = {.iov_base = backing.data(), .iov_len = backing.size()};

    auto resOpt = VirtioGpuResource::Create(&args, &iov, 1);
    ASSERT_TRUE(resOpt.has_value());
    VirtioGpuResource& res = *resOpt;

    res.SetHostPipe(std::make_shared<VirtioGpuPipe>(/*renderer=*/nullptr, /*id=*/1));

    // Null box must reject cleanly with -EINVAL.
    EXPECT_EQ(res.TransferRead(0, nullptr, std::nullopt), -EINVAL);
    EXPECT_EQ(res.TransferWrite(0, nullptr, std::nullopt), -EINVAL);

    // 1. Direct OOB offset (box.x = 0x10000000, box.w = 0x1000 > mLinear.size() = 0x1000)
    stream_renderer_box oobBox = {.x = 0x10000000, .y = 0, .z = 0, .w = 0x1000, .h = 1, .d = 1};
    EXPECT_EQ(res.TransferRead(0, &oobBox, std::nullopt), -EINVAL);
    EXPECT_EQ(res.TransferWrite(0, &oobBox, std::nullopt), -EINVAL);

    // 2. 32-bit uint32_t overflow (box.x = 0xFFFFF800, box.w = 0x1000 -> x + w wraps u32 to 0x800!)
    stream_renderer_box overflowBox = {
        .x = 0xFFFFF800U, .y = 0, .z = 0, .w = 0x1000U, .h = 1, .d = 1};
    EXPECT_EQ(res.TransferRead(0, &overflowBox, std::nullopt), -EINVAL);
    EXPECT_EQ(res.TransferWrite(0, &overflowBox, std::nullopt), -EINVAL);

    // 3. Exact boundary OOB (box.x = 2048, box.w = 2049 -> 4097 > 4096)
    stream_renderer_box offByOneBox = {.x = 2048, .y = 0, .z = 0, .w = 2049, .h = 1, .d = 1};
    EXPECT_EQ(res.TransferRead(0, &offByOneBox, std::nullopt), -EINVAL);
    EXPECT_EQ(res.TransferWrite(0, &offByOneBox, std::nullopt), -EINVAL);

    // 4. AttachIov size_t overflow must reject cleanly and clear mLinear/mIovs
    struct iovec overflowIovs[2] = {
        {.iov_base = backing.data(), .iov_len = 4096},
        {.iov_base = backing.data(), .iov_len = std::numeric_limits<size_t>::max()},
    };
    res.AttachIov(overflowIovs, 2);
    stream_renderer_box smallBox = {.x = 0, .y = 0, .z = 0, .w = 16, .h = 1, .d = 1};
    EXPECT_EQ(res.TransferRead(0, &smallBox, std::nullopt), -EINVAL);
    EXPECT_EQ(res.TransferWrite(0, &smallBox, std::nullopt), -EINVAL);
}

#ifdef GFXSTREAM_BUILD_WITH_SNAPSHOT_FRONTEND_SUPPORT
TEST(VirtioGpuResourceSecurityTest, RejectsUndersizedLinearBackingOnBufferAndColorBufferTransfers) {
    std::vector<uint8_t> smallBacking(4096, 0x42);
    struct iovec iov = {.iov_base = smallBacking.data(), .iov_len = smallBacking.size()};
    stream_renderer_box tinyBox = {.x = 0, .y = 0, .z = 0, .w = 16, .h = 1, .d = 1};

    // 1. BUFFER resource with width=65536, height=65536 (4 GiB -> u32 wraps width*height to 0!)
    // Without 64-bit bounds check in BOTH ReadFromBufferToLinear and WriteToBufferFromLinear,
    // step-2 would pass requiredSize=0 / skip check and dereference FrameBuffer::getFB() OOB!
    snapshot::VirtioGpuResourceSnapshot bufSnap;
    bufSnap.set_id(10);
    bufSnap.set_type(static_cast<snapshot::VirtioGpuResourceType>(VirtioGpuResourceType::BUFFER));
    auto* bufCreate = bufSnap.mutable_create_args();
    bufCreate->set_id(10);
    bufCreate->set_target(0);
    bufCreate->set_format(VIRGL_FORMAT_R8_UNORM);
    bufCreate->set_bind(1U << 4);
    bufCreate->set_width(65536);
    bufCreate->set_height(65536);
    bufCreate->set_depth(1);
    bufCreate->set_array_size(1);

    auto bufResOpt = VirtioGpuResource::Restore(bufSnap);
    ASSERT_TRUE(bufResOpt.has_value());
    bufResOpt->AttachIov(&iov, 1);
    EXPECT_EQ(bufResOpt->TransferRead(0, &tinyBox, std::nullopt), -EINVAL);
    EXPECT_EQ(bufResOpt->TransferWrite(0, &tinyBox, std::nullopt), -EINVAL);

    // 2. COLOR_BUFFER resource with width=65536, height=65536 RGBA8 (16 GiB -> u32 wraps to 0!)
    // Without 64-bit GetTransferSize + bounds check in BOTH ReadFromColorBufferToLinear and
    // WriteToColorBufferFromLinear, step-2 would read/write 16 GiB past mLinear!
    snapshot::VirtioGpuResourceSnapshot cbSnap;
    cbSnap.set_id(11);
    cbSnap.set_type(
        static_cast<snapshot::VirtioGpuResourceType>(VirtioGpuResourceType::COLOR_BUFFER));
    auto* cbCreate = cbSnap.mutable_create_args();
    cbCreate->set_id(11);
    cbCreate->set_target(2);
    cbCreate->set_format(VIRGL_FORMAT_R8G8B8A8_UNORM);
    cbCreate->set_bind(VIRGL_BIND_SAMPLER_VIEW);
    cbCreate->set_width(65536);
    cbCreate->set_height(65536);
    cbCreate->set_depth(1);
    cbCreate->set_array_size(1);

    auto cbResOpt = VirtioGpuResource::Restore(cbSnap);
    ASSERT_TRUE(cbResOpt.has_value());
    cbResOpt->AttachIov(&iov, 1);
    EXPECT_EQ(cbResOpt->TransferRead(0, &tinyBox, std::nullopt), -EINVAL);
    EXPECT_EQ(cbResOpt->TransferWrite(0, &tinyBox, std::nullopt), -EINVAL);
}

TEST(VirtioGpuResourceSecurityTest, ValidatesUnattachedColorBufferTransferReadCallerIovs) {
    snapshot::VirtioGpuResourceSnapshot cbSnap;
    cbSnap.set_id(12);
    cbSnap.set_type(
        static_cast<snapshot::VirtioGpuResourceType>(VirtioGpuResourceType::COLOR_BUFFER));
    auto* cbCreate = cbSnap.mutable_create_args();
    cbCreate->set_id(12);
    cbCreate->set_target(2);
    cbCreate->set_format(VIRGL_FORMAT_R8G8B8A8_UNORM);
    cbCreate->set_bind(VIRGL_BIND_SAMPLER_VIEW);
    cbCreate->set_width(4);
    cbCreate->set_height(4);
    cbCreate->set_depth(1);
    cbCreate->set_array_size(1);

    auto cbResOpt = VirtioGpuResource::Restore(cbSnap);
    ASSERT_TRUE(cbResOpt.has_value());

    std::vector<uint8_t> fullBuf(4 * 4 * 4, 0);
    std::vector<struct iovec> fullIovs = {{.iov_base = fullBuf.data(), .iov_len = fullBuf.size()}};
    stream_renderer_box validBox = {.x = 0, .y = 0, .z = 0, .w = 4, .h = 4, .d = 1};

    // Invalid box bounds
    stream_renderer_box emptyBox = {.x = 0, .y = 0, .z = 0, .w = 0, .h = 4, .d = 1};
    stream_renderer_box oobBox = {.x = 2, .y = 0, .z = 0, .w = 3, .h = 4, .d = 1};
    EXPECT_EQ(cbResOpt->TransferRead(0, &emptyBox, fullIovs), -EINVAL);
    EXPECT_EQ(cbResOpt->TransferRead(0, &oobBox, fullIovs), -EINVAL);

    // Null iov_base with non-zero length
    std::vector<struct iovec> nullIovs = {{.iov_base = nullptr, .iov_len = fullBuf.size()}};
    EXPECT_EQ(cbResOpt->TransferRead(0, &validBox, nullIovs), -EINVAL);

    // size_t overflow across caller iovs
    std::vector<struct iovec> overflowIovs = {
        {.iov_base = fullBuf.data(), .iov_len = 16},
        {.iov_base = fullBuf.data(), .iov_len = std::numeric_limits<size_t>::max()},
    };
    EXPECT_EQ(cbResOpt->TransferRead(0, &validBox, overflowIovs), -EINVAL);

    // Undersized caller iovs
    std::vector<struct iovec> smallIovs = {{.iov_base = fullBuf.data(), .iov_len = 16}};
    EXPECT_EQ(cbResOpt->TransferRead(0, &validBox, smallIovs), -EINVAL);

    // Valid caller iovs without an initialized FrameBuffer must return -EINVAL rather than crash
    EXPECT_EQ(cbResOpt->TransferRead(0, &validBox, fullIovs), -EINVAL);
}
#endif  // GFXSTREAM_BUILD_WITH_SNAPSHOT_FRONTEND_SUPPORT

TEST(VirtioGpuFrontendCapsTest, VulkanCapsetAdvertisesAsyncResetsByDefault) {
    VirtioGpuFrontend frontend;
    uint32_t capsetSize = 0;
    frontend.getCapset(VIRTGPU_CAPSET_GFXSTREAM_VULKAN, &capsetSize);
    ASSERT_EQ(capsetSize, sizeof(struct gfxstream::vulkanCapset));

    struct gfxstream::vulkanCapset capset = {};
    frontend.fillCaps(VIRTGPU_CAPSET_GFXSTREAM_VULKAN, &capset);
    EXPECT_EQ(capset.hasAsyncResets, 1u);
}

TEST(VirtioGpuResourceBlobOwnershipTest, UnifiedBlobDescriptorHandlesOwnedFdsAndNonOwningAhb) {
    gfxstream::host::FeatureSet features;
    features.ExternalBlob.setEnabled(true);
    constexpr uint32_t kCtxId = 41u;

    // Non-owning AHB handle passes through ExportBlob without closing and can be exported again.
    constexpr ExternalHandleType kDummyAhb = 0x12345678LL;
    ExternalObjectManager::get()->addBlobDescriptorInfo(
        kCtxId, 1001u, kDummyAhb, STREAM_HANDLE_TYPE_PLATFORM_AHB, 0, std::nullopt);
    struct stream_renderer_create_blob ahbBlobArgs = {
        .blob_mem = STREAM_BLOB_MEM_HOST3D,
        .blob_flags = STREAM_BLOB_FLAG_USE_MAPPABLE,
        .blob_id = 1001u,
        .size = 4096,
    };
    auto ahbResOpt =
        VirtioGpuResource::Create(features, 4096, kCtxId, 2001u, nullptr, &ahbBlobArgs, nullptr);
    ASSERT_TRUE(ahbResOpt.has_value());
    struct stream_renderer_handle outAhb = {};
    EXPECT_EQ(ahbResOpt->ExportBlob(&outAhb), 0);
    EXPECT_EQ(outAhb.os_handle, kDummyAhb);
    EXPECT_EQ(outAhb.handle_type, static_cast<uint32_t>(STREAM_HANDLE_TYPE_PLATFORM_AHB));

#if !defined(_WIN32)
    // Owned POSIX fd transfers ownership on first ExportBlob; second ExportBlob fails with -EINVAL.
    int pipeFds[2] = {-1, -1};
    ASSERT_EQ(pipe(pipeFds), 0);
    close(pipeFds[1]);
    ExternalObjectManager::get()->addBlobDescriptorInfo(
        kCtxId, 1002u, ManagedDescriptor(pipeFds[0]), STREAM_HANDLE_TYPE_MEM_DMABUF, 0,
        std::nullopt);
    struct stream_renderer_create_blob fdBlobArgs = {
        .blob_mem = STREAM_BLOB_MEM_HOST3D,
        .blob_flags = STREAM_BLOB_FLAG_USE_MAPPABLE,
        .blob_id = 1002u,
        .size = 4096,
    };
    auto fdResOpt =
        VirtioGpuResource::Create(features, 4096, kCtxId, 2002u, nullptr, &fdBlobArgs, nullptr);
    ASSERT_TRUE(fdResOpt.has_value());
    struct stream_renderer_handle outFd = {};
    EXPECT_EQ(fdResOpt->ExportBlob(&outFd), 0);
    EXPECT_EQ(outFd.os_handle, pipeFds[0]);
    EXPECT_EQ(outFd.handle_type, static_cast<uint32_t>(STREAM_HANDLE_TYPE_MEM_DMABUF));
    EXPECT_EQ(fdResOpt->ExportBlob(&outFd), -EINVAL);
    close(pipeFds[0]);

    // Unexported owned POSIX fd is closed automatically when VirtioGpuResource is destroyed.
    int leakFds[2] = {-1, -1};
    ASSERT_EQ(pipe(leakFds), 0);
    close(leakFds[1]);
    {
        ExternalObjectManager::get()->addBlobDescriptorInfo(
            kCtxId, 1003u, ManagedDescriptor(leakFds[0]), STREAM_HANDLE_TYPE_MEM_SHM, 0,
            std::nullopt);
        struct stream_renderer_create_blob unexportedBlobArgs = {
            .blob_mem = STREAM_BLOB_MEM_HOST3D,
            .blob_flags = STREAM_BLOB_FLAG_USE_MAPPABLE,
            .blob_id = 1003u,
            .size = 4096,
        };
        auto unexportedResOpt = VirtioGpuResource::Create(features, 4096, kCtxId, 2003u, nullptr,
                                                          &unexportedBlobArgs, nullptr);
        ASSERT_TRUE(unexportedResOpt.has_value());
    }
    EXPECT_EQ(fcntl(leakFds[0], F_GETFD), -1);
    EXPECT_EQ(errno, EBADF);
#endif
}

}  // namespace
}  // namespace host
}  // namespace gfxstream
