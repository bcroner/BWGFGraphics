#include "bwgf/bwgf.hpp"
#include <algorithm>
#include <bit>
#include <stdexcept>
#include <utility>

namespace bwgf {

PipelineState::PipelineState(ResourceHandle handle, PipelineDesc desc)
    : handle_(handle), desc_(std::move(desc)) {}

CommandList::CommandList(QueueType queue_type) : queue_type_(queue_type) {
    commands_.reserve(256);
}

void CommandList::require_open(const char* what) const {
    if (closed_) throw std::logic_error(std::string("Cannot ") + what + " on closed CommandList");
}

void CommandList::require_queue(const char* what, bool allowed) const {
    require_open(what);
    if (!allowed) throw std::logic_error(std::string("Cannot ") + what + " on this queue type");
}

void CommandList::reset() {
    closed_ = false;
    in_render_pass_ = false;
    has_pipeline_ = false;
    commands_.clear();
    barriers_.clear();
    dma_transfers_.clear();
}

void CommandList::close() {
    if (in_render_pass_) throw std::logic_error("Cannot close a CommandList inside a render pass");
    closed_ = true;
}

void CommandList::pipeline_barrier(std::span<const ResourceBarrier> barriers) {
    require_open("record barrier");
    uint32_t start_idx = static_cast<uint32_t>(barriers_.size());
    barriers_.insert(barriers_.end(), barriers.begin(), barriers.end());
    commands_.push_back({CmdPacketOp::ResourceBarrier, 0, 0, 0, start_idx,
                         static_cast<uint32_t>(barriers.size()), 0});
}

void CommandList::set_pipeline(const PipelineState& pso) {
    require_queue("bind pipeline", queue_type_ != QueueType::DMACopy);
    has_pipeline_ = true;
    commands_.push_back({CmdPacketOp::SetPipeline, pso.handle(), 0, 0,
                         static_cast<uint32_t>(pso.kind()), 0, 0});
}

void CommandList::bind_resource(uint32_t slot, ResourceHandle handle) {
    require_queue("bind resource", queue_type_ != QueueType::DMACopy);
    commands_.push_back({CmdPacketOp::BindDescriptorSet, handle, 0, 0, slot, 0, 0});
}

void CommandList::set_push_constants(std::span<const uint32_t> constants) {
    require_queue("set push constants", queue_type_ != QueueType::DMACopy);
    for (size_t i = 0; i < constants.size(); ++i) {
        commands_.push_back({CmdPacketOp::PushConstants, 0, 0, 0,
                             static_cast<uint32_t>(i), constants[i], 0});
    }
}

void CommandList::begin_render_pass(ResourceHandle color_target, ResourceHandle depth_target,
                                    float clear_r, float clear_g, float clear_b, float clear_a) {
    require_queue("begin render pass", queue_type_ == QueueType::Graphics || queue_type_ == QueueType::RayTrace);
    if (in_render_pass_) throw std::logic_error("Cannot begin render pass inside another render pass");
    in_render_pass_ = true;
    uint64_t packed_rg = (static_cast<uint64_t>(std::bit_cast<uint32_t>(clear_r)) << 32) |
                          static_cast<uint64_t>(std::bit_cast<uint32_t>(clear_g));
    commands_.push_back({CmdPacketOp::BeginRenderPass, color_target, depth_target, packed_rg,
                         std::bit_cast<uint32_t>(clear_b), std::bit_cast<uint32_t>(clear_a), 0});
}

void CommandList::end_render_pass() {
    require_open("end render pass");
    if (!in_render_pass_) throw std::logic_error("Cannot end render pass: none is open");
    in_render_pass_ = false;
    commands_.push_back({CmdPacketOp::EndRenderPass});
}

void CommandList::draw_indexed(uint32_t index_count, uint32_t instance_count,
                               uint32_t first_index, int32_t vertex_offset) {
    require_queue("draw", queue_type_ == QueueType::Graphics);
    if (!in_render_pass_) throw std::logic_error("Cannot draw outside a render pass");
    commands_.push_back({CmdPacketOp::DrawIndexed, static_cast<uint64_t>(static_cast<int64_t>(vertex_offset)), 0, 0,
                         index_count, instance_count, first_index});
}

void CommandList::dispatch(uint32_t groups_x, uint32_t groups_y, uint32_t groups_z) {
    require_queue("dispatch", queue_type_ != QueueType::DMACopy);
    if (!has_pipeline_) throw std::logic_error("Cannot dispatch without a pipeline");
    commands_.push_back({CmdPacketOp::DispatchCompute, 0, 0, 0, groups_x, groups_y, groups_z});
}

void CommandList::dispatch_ddg(ResourceHandle ddg_mesh, uint32_t element_count) {
    require_queue("dispatch DDG", queue_type_ == QueueType::Graphics || queue_type_ == QueueType::Compute);
    if (!has_pipeline_) throw std::logic_error("Cannot dispatch DDG without a pipeline");
    commands_.push_back({CmdPacketOp::DispatchDDG, ddg_mesh, 0, 0, element_count, 0, 0});
}

void CommandList::dispatch_rays(ResourceHandle tlas, uint32_t width, uint32_t height, uint32_t depth) {
    require_queue("dispatch rays", queue_type_ == QueueType::Graphics || queue_type_ == QueueType::RayTrace);
    commands_.push_back({CmdPacketOp::DispatchRays, tlas, 0, 0, width, height, depth});
}

void CommandList::enqueue_bdb_dma(const BriansDBDMADescriptor& dma_desc) {
    require_open("enqueue DMA");
    uint32_t dma_idx = static_cast<uint32_t>(dma_transfers_.size());
    dma_transfers_.push_back(dma_desc);
    commands_.push_back({CmdPacketOp::DMATransferBDB, dma_desc.dst_resource,
                         dma_desc.host_src_phys_addr, dma_desc.compressed_size_bytes,
                         dma_idx, static_cast<uint32_t>(dma_desc.mode), 0});
}

Device::Device(DeviceCapabilities caps) : caps_(std::move(caps)) {}

namespace {
void announce(IExecutionBackend& backend, ResourceHandle h, const BufferDesc& d) { backend.on_create_buffer(h, d); }
void announce(IExecutionBackend& backend, ResourceHandle h, const TextureDesc& d) { backend.on_create_texture(h, d); }
void announce(IExecutionBackend& backend, ResourceHandle h, const DDGMeshDesc& d) { backend.on_create_ddg_mesh(h, d); }
void announce(IExecutionBackend& backend, ResourceHandle, const std::shared_ptr<PipelineState>& p) {
    backend.on_create_pipeline(*p);
}
} // namespace

void Device::attach_backend(std::shared_ptr<IExecutionBackend> backend) {
    backend_ = std::move(backend);
    if (!backend_) return;
    std::vector<ResourceHandle> handles;
    handles.reserve(resources_.size());
    for (const auto& [h, desc] : resources_) handles.push_back(h);
    std::sort(handles.begin(), handles.end()); // replay in creation order
    for (ResourceHandle h : handles) {
        std::visit([&](const auto& desc) { announce(*backend_, h, desc); }, resources_.at(h));
    }
}

ResourceHandle Device::create_buffer(const BufferDesc& desc) {
    const ResourceHandle h = next_handle_++;
    if (backend_) backend_->on_create_buffer(h, desc);
    resources_.emplace(h, desc);
    return h;
}

ResourceHandle Device::create_texture(const TextureDesc& desc) {
    if (desc.width == 0 || desc.height == 0) throw std::invalid_argument("Texture dimensions must be at least 1");
    const ResourceHandle h = next_handle_++;
    if (backend_) backend_->on_create_texture(h, desc);
    resources_.emplace(h, desc);
    return h;
}

ResourceHandle Device::create_ddg_mesh(const DDGMeshDesc& desc) {
    const ResourceHandle h = next_handle_++;
    if (backend_) backend_->on_create_ddg_mesh(h, desc);
    resources_.emplace(h, desc);
    return h;
}

std::shared_ptr<PipelineState> Device::create_pipeline(const PipelineDesc& desc) {
    try {
        (void)ir::Module::deserialize(desc.vertex_or_primary_ir);
        if (!desc.fragment_or_secondary_ir.empty()) (void)ir::Module::deserialize(desc.fragment_or_secondary_ir);
    } catch (const std::runtime_error& e) {
        throw std::invalid_argument(std::string("PipelineDesc requires valid compiled BWGI bytecode: ") + e.what());
    }
    auto pso = std::make_shared<PipelineState>(next_handle_++, desc);
    if (backend_) backend_->on_create_pipeline(*pso);
    resources_.emplace(pso->handle(), pso);
    return pso;
}

void Device::destroy_resource(ResourceHandle handle) {
    if (resources_.erase(handle) == 0) throw std::invalid_argument("destroy_resource: handle is not live");
    if (backend_) backend_->on_destroy(handle);
}

std::unique_ptr<CommandList> Device::create_command_list(QueueType queue) {
    return std::make_unique<CommandList>(queue);
}

uint64_t Device::submit(QueueType queue, std::span<const CommandList* const> lists) {
    for (const auto* cmd : lists) {
        if (!cmd || !cmd->is_closed()) {
            throw std::logic_error("All submitted CommandLists must be closed first");
        }
        // The graphics queue can run anything; the others run only their own lists.
        if (queue != QueueType::Graphics && cmd->queue_type() != queue) {
            throw std::logic_error("CommandList was recorded for a different queue type");
        }
    }
    const uint64_t fence = fence_counter_ + 1;
    if (backend_) backend_->submit(queue, lists, fence);
    fence_counter_ = fence;
    return fence;
}

void Device::wait_idle() {
    if (backend_) {
        backend_->wait_idle();
    }
}

} // namespace bwgf
