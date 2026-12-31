#pragma once

#include "bwgf/bwgf_ir.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace bwgf {

// -----------------------------------------------------------------------------
// Core Handles & Hardware Limits
// -----------------------------------------------------------------------------
using ResourceHandle = uint64_t;
constexpr ResourceHandle INVALID_HANDLE = 0;

enum class QueueType : uint8_t {
    Graphics = 0x01,   // Raster + DDG + Fragment
    Compute  = 0x02,   // Async Compute + DDG Topology Solvers
    RayTrace = 0x03,   // Hardware BVH Traversal
    DMACopy  = 0x04    // BriansOmnibus Zero-Copy / BriansDB Streaming
};

enum class ResourceState : uint32_t {
    Undefined       = 0,
    Common          = 1 << 0,
    VertexBuffer    = 1 << 1,
    IndexBuffer     = 1 << 2,
    DDGTopology     = 1 << 3,  // Native Half-Edge / Vertex / Face buffers
    ShaderResource  = 1 << 4,
    UnorderedAccess = 1 << 5,
    RenderTarget    = 1 << 6,
    DepthStencil    = 1 << 7,
    AccelStruct     = 1 << 8,  // Ray-Tracing BVH
    CopySource      = 1 << 9,
    CopyDest        = 1 << 10,
    BDBCompressed   = 1 << 11  // Raw IGDC / BriansDB stream ready for L1 hardware decode
};

inline constexpr ResourceState operator|(ResourceState a, ResourceState b) {
    return static_cast<ResourceState>(static_cast<uint32_t>(a) | static_cast<uint32_t>(b));
}

enum class PixelFormat : uint16_t {
    Unknown       = 0,
    RGBA8_UNORM   = 1,
    RGBA16_FLOAT  = 2,
    RGBA32_FLOAT  = 3,
    R32_FLOAT     = 4,
    D32_FLOAT     = 5,
    BDB1_IGDC     = 100 // Native BriansDB IGDC compressed block format
};

// -----------------------------------------------------------------------------
// BriansDB (IGDC) Direct DMA Streaming Descriptors
// -----------------------------------------------------------------------------
enum class BDBStreamMode : uint8_t {
    PassThroughCompressed = 0x01, // Stream raw BDB1 blocks to VRAM; decode on-the-fly in L1
    HardwareDecompress    = 0x02  // Decompress via BWGFGPU DMA engine during PCIe/Omnibus transfer
};

struct BriansDBDMADescriptor {
    uint64_t host_src_phys_addr{0};   // Pinned host / BriansOmnibus physical address, 8-byte words
    uint64_t compressed_size_bytes{0};
    uint64_t uncompressed_size_bytes{0};
    uint32_t igdc_magic{0x31424442};  // "BDB1"
    uint32_t block_count{0};
    BDBStreamMode mode{BDBStreamMode::PassThroughCompressed};
    ResourceHandle dst_resource{INVALID_HANDLE};
    uint64_t dst_offset_bytes{0};
};

// -----------------------------------------------------------------------------
// Explicit Resource Barriers & Descriptors
// -----------------------------------------------------------------------------
struct ResourceBarrier {
    ResourceHandle resource{INVALID_HANDLE};
    ResourceState before{ResourceState::Undefined};
    ResourceState after{ResourceState::Common};
    uint32_t subresource{0xFFFFFFFF}; // All subresources
};

struct BufferDesc {
    uint64_t size_bytes{0};
    uint32_t stride_bytes{0};
    ResourceState initial_state{ResourceState::Common};
    bool host_visible{false};
    std::string debug_name;
};

struct TextureDesc {
    uint32_t width{1};
    uint32_t height{1};
    uint32_t depth_or_layers{1};
    uint32_t mip_levels{1};
    PixelFormat format{PixelFormat::RGBA8_UNORM};
    ResourceState initial_state{ResourceState::Common};
    std::string debug_name;
};

struct DDGMeshDesc {
    uint32_t vertex_count{0};
    uint32_t halfedge_count{0};
    uint32_t face_count{0};
    bool is_bdb_compressed{false};
    std::string debug_name;
};

// -----------------------------------------------------------------------------
// Pipeline State Objects (Graphics, Compute, DDG, & Hardware Ray-Tracing)
// -----------------------------------------------------------------------------
enum class PipelineKind : uint8_t {
    Graphics  = 0x01,
    Compute   = 0x02,
    DDG       = 0x03,
    RayTrace  = 0x04
};

struct PipelineDesc {
    PipelineKind kind{PipelineKind::Graphics};
    std::vector<uint8_t> vertex_or_primary_ir;   // Compiled BWGI bytecode
    std::vector<uint8_t> fragment_or_secondary_ir; // Optional fragment / closesthit BWGI
    PixelFormat render_target_format{PixelFormat::RGBA8_UNORM};
    PixelFormat depth_format{PixelFormat::D32_FLOAT};
    bool enable_depth_test{true};
    std::string debug_name;
    bool cull_backfaces{true};
};

class PipelineState {
public:
    PipelineState(ResourceHandle handle, PipelineDesc desc);
    ~PipelineState() = default;

    ResourceHandle handle() const noexcept { return handle_; }
    PipelineKind kind() const noexcept { return desc_.kind; }
    const PipelineDesc& desc() const noexcept { return desc_; }

private:
    ResourceHandle handle_{INVALID_HANDLE};
    PipelineDesc desc_;
};

// -----------------------------------------------------------------------------
// Hardware Command Encoding (Zero-Translation Ring Buffer Packets)
// -----------------------------------------------------------------------------
enum class CmdPacketOp : uint16_t {
    BeginRenderPass   = 0x1001,
    EndRenderPass     = 0x1002,
    SetPipeline       = 0x1003,
    ResourceBarrier   = 0x1004,
    BindDescriptorSet = 0x1005,
    PushConstants     = 0x1006,
    DrawIndexed       = 0x1010,
    DispatchCompute   = 0x1020,
    DispatchDDG       = 0x1030, // Native DDG Half-Edge / Curvature pass
    DispatchRays      = 0x1040, // Hardware BVH Ray-Tracing dispatch
    DMATransferBDB    = 0x1050  // Direct BriansDB IGDC DMA transfer
};

struct EncodedCommand {
    CmdPacketOp op;
    uint64_t arg0{0};
    uint64_t arg1{0};
    uint64_t arg2{0};
    uint32_t param0{0};
    uint32_t param1{0};
    uint32_t param2{0};
};

// Records commands for one queue type. Recording a command the queue cannot run, or
// drawing outside a render pass, throws std::logic_error at the call that did it.
class CommandList {
public:
    explicit CommandList(QueueType queue_type);

    void reset();
    void close();
    bool is_closed() const noexcept { return closed_; }
    QueueType queue_type() const noexcept { return queue_type_; }

    // Synchronization & Barriers
    void pipeline_barrier(std::span<const ResourceBarrier> barriers);

    // State & Bindings
    void set_pipeline(const PipelineState& pso);
    void bind_resource(uint32_t slot, ResourceHandle handle);
    void set_push_constants(std::span<const uint32_t> constants);

    // Render Pass & Rasterization
    void begin_render_pass(ResourceHandle color_target, ResourceHandle depth_target,
                           float clear_r = 0.0f, float clear_g = 0.0f,
                           float clear_b = 0.0f, float clear_a = 1.0f);
    void end_render_pass();
    void draw_indexed(uint32_t index_count, uint32_t instance_count = 1,
                      uint32_t first_index = 0, int32_t vertex_offset = 0);

    // Compute, DDG & Ray-Tracing Dispatches
    void dispatch(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z);
    void dispatch_ddg(ResourceHandle ddg_mesh, uint32_t element_count);
    void dispatch_rays(ResourceHandle tlas, uint32_t width, uint32_t height, uint32_t depth = 1);

    // Direct BriansDB (IGDC) DMA Transfer
    void enqueue_bdb_dma(const BriansDBDMADescriptor& dma_desc);

    const std::vector<EncodedCommand>& commands() const noexcept { return commands_; }
    const std::vector<ResourceBarrier>& recorded_barriers() const noexcept { return barriers_; }
    const std::vector<BriansDBDMADescriptor>& recorded_dma_transfers() const noexcept { return dma_transfers_; }

private:
    void require_open(const char* what) const;
    void require_queue(const char* what, bool allowed) const;

    QueueType queue_type_;
    bool closed_{false};
    bool in_render_pass_{false};
    bool has_pipeline_{false};
    std::vector<EncodedCommand> commands_;
    std::vector<ResourceBarrier> barriers_;
    std::vector<BriansDBDMADescriptor> dma_transfers_;
};

// -----------------------------------------------------------------------------
// Hardware Device & BriansOmnibus / BriansTriadOS Backend Interface
// -----------------------------------------------------------------------------
struct DeviceCapabilities {
    std::string device_name{"BWGFGPU-Gen1"};
    uint64_t dedicated_vram_bytes{32ULL * 1024 * 1024 * 1024}; // 32 GB
    bool supports_hardware_ddg{true};
    bool supports_hardware_rt{true};
    bool supports_bdb_igdc_dma{true};
    uint32_t omnibus_ring_slots{4096};
};

class IExecutionBackend {
public:
    virtual ~IExecutionBackend() = default;

    // Resource lifetime. Device reports every live resource, including those created
    // before the backend was attached. Backends that manage resources themselves can
    // ignore these.
    virtual void on_create_buffer(ResourceHandle, const BufferDesc&) {}
    virtual void on_create_texture(ResourceHandle, const TextureDesc&) {}
    virtual void on_create_ddg_mesh(ResourceHandle, const DDGMeshDesc&) {}
    virtual void on_create_pipeline(const PipelineState&) {}
    virtual void on_destroy(ResourceHandle) {}

    virtual void submit(QueueType queue, std::span<const CommandList* const> lists, uint64_t fence_value) = 0;
    virtual void wait_idle() = 0;
};

class Device {
public:
    explicit Device(DeviceCapabilities caps = {});
    ~Device() = default;

    void attach_backend(std::shared_ptr<IExecutionBackend> backend);
    const DeviceCapabilities& capabilities() const noexcept { return caps_; }

    // Resource Creation
    ResourceHandle create_buffer(const BufferDesc& desc);
    ResourceHandle create_texture(const TextureDesc& desc);
    ResourceHandle create_ddg_mesh(const DDGMeshDesc& desc);
    // Validates the bytecode; throws std::invalid_argument if it is not well-formed BWGI.
    std::shared_ptr<PipelineState> create_pipeline(const PipelineDesc& desc);
    // Throws std::invalid_argument for a handle that is not live.
    void destroy_resource(ResourceHandle handle);

    // Command Lists & Queue Submission
    std::unique_ptr<CommandList> create_command_list(QueueType queue = QueueType::Graphics);
    uint64_t submit(QueueType queue, std::span<const CommandList* const> lists);
    void wait_idle();

    uint64_t completed_fence() const noexcept { return fence_counter_; }

private:
    DeviceCapabilities caps_;
    std::shared_ptr<IExecutionBackend> backend_;
    std::unordered_map<ResourceHandle, std::variant<BufferDesc, TextureDesc, DDGMeshDesc,
                                                    std::shared_ptr<PipelineState>>> resources_;
    uint64_t next_handle_{1};
    uint64_t fence_counter_{0};
};

} // namespace bwgf
