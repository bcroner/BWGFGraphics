#pragma once

#include "bwgf/bwgf.hpp"
#include "bwgf/bwgf_ir.hpp"
#include "bwgf/bwgf_scene3d.hpp"
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace bwgf::ref {

struct Vec4f {
    float x{0.0f}, y{0.0f}, z{0.0f}, w{1.0f};
};

struct RenderTarget2D {
    uint32_t width{0};
    uint32_t height{0};
    PixelFormat format{PixelFormat::RGBA8_UNORM};
    std::vector<Vec4f> pixels;
    std::vector<float> depth;
};

struct ShaderContext {
    scene::Vec3 world_pos;
    scene::Vec3 normal;
    scene::Vec2 uv;
    scene::Vec3 mean_curvature;
    float gaussian_curvature{0.0f};
    const scene::BVH* tlas{nullptr};
};

class ShaderVM {
public:
    Vec4f execute(const ir::FunctionIR& fn, std::span<const Vec4f> inputs,
                  const ShaderContext* ctx = nullptr) const;
};

class ReferenceBackend final : public IExecutionBackend {
public:
    ReferenceBackend() = default;

    void register_render_target(ResourceHandle handle, uint32_t width, uint32_t height,
                                PixelFormat format = PixelFormat::RGBA8_UNORM);
    void register_pipeline(const PipelineState& pso);
    void register_scene_mesh(ResourceHandle handle, scene::HalfEdgeMesh mesh);
    void set_camera(const scene::Camera& cam) { camera_ = cam; }

    void submit(QueueType queue, std::span<const CommandList* const> lists, uint64_t fence_value) override;
    void wait_idle() override {}

    bool save_ppm(ResourceHandle color_target, const std::string& filepath) const;
    const RenderTarget2D* get_render_target(ResourceHandle handle) const;

private:
    std::unordered_map<ResourceHandle, RenderTarget2D> render_targets_;
    std::unordered_map<ResourceHandle, ir::Module> pipelines_;
    std::unordered_map<ResourceHandle, scene::HalfEdgeMesh> meshes_;
    std::unordered_map<ResourceHandle, scene::BVH> bvhs_;

    scene::Camera camera_;
    ResourceHandle active_color_target_{INVALID_HANDLE};
    ResourceHandle active_pipeline_{INVALID_HANDLE};
    ResourceHandle bound_mesh_{INVALID_HANDLE};
    ShaderVM vm_;

    void execute_command_list(const CommandList& cmd);
    void rasterize_bound_mesh(RenderTarget2D& rt, const ir::FunctionIR* frag_fn);
    void raytrace_scene(RenderTarget2D& rt, ResourceHandle tlas_handle, const ir::FunctionIR* rgen_fn);
};

} // namespace bwgf::ref
