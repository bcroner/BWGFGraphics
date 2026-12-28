#include "bwgf/bwgf.hpp"
#include <bit>
#include <stdexcept>

namespace bwgf {

PipelineState::PipelineState(ResourceHandle handle, PipelineDesc desc)
    : handle_(handle), desc_(std::move(desc)) {}

CommandList::CommandList(QueueType queue_type) : queue_type_(queue_type) {
    commands_.reserve(256);
}

void CommandList::reset() {
    closed_ = false;
    commands_.clear();
    barriers_.clear();
    dma_transfers_.clear();
}

void CommandList::close() {
    closed_ = true;
}

void CommandList::pipeline_barrier(std::span<const ResourceBarrier> barriers) {
    if (closed_) throw std::logic_error("Cannot record barrier on closed CommandList");
    uint32_t start_idx = static_cast<uint32_t>(barriers_.size());
    barriers_.insert(barriers_.end(), barriers.begin(), barriers.end());
    commands_.push_back({CmdPacketOp::ResourceBarrier, 0, 0, 0, start_idx,
                         static_cast<uint32_t>(barriers.size()), 0});
}

void CommandList::set_pipeline(const PipelineState& pso) {
    if (closed_) throw std::logic_error("Cannot bind pipeline on closed CommandList");
    commands_.push_back({CmdPacketOp::SetPipeline, pso.handle(), 0, 0,
                         static_cast<uint32_t>(pso.kind()), 0, 0});
}

void CommandList::bind_resource(uint32_t slot, ResourceHandle handle) {
    if (closed_) throw std::logic_error("Cannot bind resource on closed CommandList");
    commands_.push_back({CmdPacketOp::BindDescriptorSet, handle, 0, 0, slot, 0, 0});
}

void CommandList::set_push_constants(std::span<const uint32_t> constants) {
    if (closed_) throw std::logic_error("Cannot set push constants on closed CommandList");
    for (size_t i = 0; i < constants.size(); ++i) {
        commands_.push_back({CmdPacketOp::PushConstants, 0, 0, 0,
                             static_cast<uint32_t>(i), constants[i], 0});
    }
}

void CommandList::begin_render_pass(ResourceHandle color_target, ResourceHandle depth_target,
                                    float clear_r, float clear_g, float clear_b, float clear_a) {
    if (closed_) throw std::logic_error("Cannot begin render pass on closed CommandList");
    uint64_t packed_rg = (static_cast<uint64_t>(std::bit_cast<uint32_t>(clear_r)) << 32) |
                          static_cast<uint64_t>(std::bit_cast<uint32_t>(clear_g));
    uint64_t packed_ba = (static_cast<uint64_t>(std::bit_cast<uint32_t>(clear_b)) << 32) |
                          static_cast<uint64_t>(std::bit_cast<uint32_t>(clear_a));
    commands_.push_back({CmdPacketOp::BeginRenderPass, color_target, depth_target, packed_rg,
                         static_cast<uint32_t>(packed_ba >> 32),
                         static_cast<uint32_t>(packed_ba & 0xFFFFFFFFu), 0});
}

void CommandList::end_render_pass() {
    if (closed_) throw std::logic_error("Cannot end render pass on closed CommandList");
    commands_.push_back({CmdPacketOp::EndRenderPass});
}

void CommandList::draw_indexed(uint32_t index_count, uint32_t instance_count,
                               uint32_t first_index, int32_t vertex_offset) {
    if (closed_) throw std::logic_error("Cannot draw on closed CommandList");
    commands_.push_back({CmdPacketOp::DrawIndexed, static_cast<uint64_t>(vertex_offset), 0, 0,
                         index_count, instance_count, first_index});
}

void CommandList::dispatch(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) {
    if (closed_) throw std::logic_error("Cannot dispatch on closed CommandList");
    commands_.push_back({CmdPacketOp::DispatchCompute, 0, 0, 0, groups_x, groups_y, groups_z});
}

void CommandList::dispatch_ddg(ResourceHandle ddg_mesh, uint32_t element_count) {
    if (closed_) throw std::logic_error("Cannot dispatch DDG on closed CommandList");
    commands_.push_back({CmdPacketOp::DispatchDDG, ddg_mesh, 0, 0, element_count, 0, 0});
}

void CommandList::dispatch_rays(ResourceHandle tlas, uint32_t width, uint32_t height, uint32_t depth) {
    if (closed_) throw std::logic_error("Cannot dispatch rays on closed CommandList");
    commands_.push_back({CmdPacketOp::DispatchRays, tlas, 0, 0, width, height, depth});
}

void CommandList::enqueue_bdb_dma(const BriansDBDMADescriptor& dma_desc) {
    if (closed_) throw std::logic_error("Cannot enqueue DMA on closed CommandList");
    uint32_t dma_idx = static_cast<uint32_t>(dma_transfers_.size());
    dma_transfers_.push_back(dma_desc);
    commands_.push_back({CmdPacketOp::DMATransferBDB, dma_desc.dst_resource,
                         dma_desc.host_src_phys_addr, dma_desc.compressed_size_bytes,
                         dma_idx, static_cast<uint32_t>(dma_desc.mode), 0});
}

Device::Device(DeviceCapabilities caps) : caps_(std::move(caps)) {}

void Device::attach_backend(std::shared_ptr<IExecutionBackend> backend) {
    backend_ = std::move(backend);
}

ResourceHandle Device::create_buffer(const BufferDesc&) {
    return next_handle_++;
}

ResourceHandle Device::create_texture(const TextureDesc&) {
    return next_handle_++;
}

ResourceHandle Device::create_ddg_mesh(const DDGMeshDesc&) {
    return next_handle_++;
}

std::shared_ptr<PipelineState> Device::create_pipeline(const PipelineDesc& desc) {
    if (desc.vertex_or_primary_ir.size() < sizeof(ir::IR_MAGIC)) {
        throw std::invalid_argument("PipelineDesc requires valid compiled BWGI bytecode");
    }
    return std::make_shared<PipelineState>(next_handle_++, desc);
}

void Device::destroy_resource(ResourceHandle) {}

std::unique_ptr<CommandList> Device::create_command_list(QueueType queue) {
    return std::make_unique<CommandList>(queue);
}

uint64_t Device::submit(QueueType queue, std::span<const CommandList* const> lists) {
    for (const auto* cmd : lists) {
        if (!cmd || !cmd->is_closed()) {
            throw std::logic_error("All submitted CommandLists must be closed first");
        }
    }
    fence_counter_++;
    if (backend_) {
        backend_->submit(queue, lists, fence_counter_);
    }
    return fence_counter_;
}

void Device::wait_idle() {
    if (backend_) {
        backend_->wait_idle();
    }
}

} // namespace bwgf
