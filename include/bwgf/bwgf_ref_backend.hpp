#pragma once

#include "bwgf/bwgf.hpp"
#include "bwgf/bwgf_ir.hpp"
#include "bwgf/bwgf_scene3d.hpp"
#include <array>
#include <bit>
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace bwgf::ref {

struct Vec4f {
    float x{0.0f}, y{0.0f}, z{0.0f}, w{1.0f};
};

// One 128-bit shader register: four lanes whose bits are f32, i32, u32 or bool.
struct Register {
    std::array<uint32_t, 4> bits{};

    float f(size_t lane) const noexcept { return std::bit_cast<float>(bits[lane]); }
    uint32_t u(size_t lane = 0) const noexcept { return bits[lane]; }
    int32_t i(size_t lane = 0) const noexcept { return static_cast<int32_t>(bits[lane]); }
    void set(size_t lane, float v) noexcept { bits[lane] = std::bit_cast<uint32_t>(v); }

    static Register scalar(float v) noexcept { return vec(v, v, v, v); }
    static Register word(uint32_t v) noexcept { return {{v, v, v, v}}; }
    static Register vec(float x, float y = 0.0f, float z = 0.0f, float w = 0.0f) noexcept {
        return {{std::bit_cast<uint32_t>(x), std::bit_cast<uint32_t>(y),
                 std::bit_cast<uint32_t>(z), std::bit_cast<uint32_t>(w)}};
    }
    static Register vec(const scene::Vec3& v) noexcept { return vec(v.x, v.y, v.z); }
    static Register vec(const scene::Vec2& v) noexcept { return vec(v.x, v.y); }
    Vec4f to_vec4() const noexcept { return {f(0), f(1), f(2), f(3)}; }
    scene::Vec3 to_vec3() const noexcept { return {f(0), f(1), f(2)}; }
};

struct RenderTarget2D {
    uint32_t width{0};
    uint32_t height{0};
    PixelFormat format{PixelFormat::RGBA8_UNORM};
    std::vector<Vec4f> pixels;
    std::vector<float> depth; // 0 at the near plane, 1 at the far plane
};

struct ShaderContext {
    scene::Vec3 world_pos;
    scene::Vec3 normal;
    scene::Vec2 uv;
    scene::Vec3 mean_curvature;     // pointwise H * n
    float gaussian_curvature{0.0f}; // pointwise K
    const scene::BVH* tlas{nullptr};
};

// Everything a shader can reach outside its own registers. The defaults behave as an
// empty scene, so a host overrides only what it provides.
class ShaderHost {
public:
    virtual ~ShaderHost() = default;
    virtual Vec4f sample_texel(uint32_t handle, float u, float v);
    virtual void fetch_patch(uint32_t mesh, uint32_t patch, std::span<Register> face);
    virtual void fetch_halfedge(uint32_t mesh, uint32_t id, std::span<Register> halfedge);
    virtual void fetch_vertex(uint32_t mesh, uint32_t id, std::span<Register> vertex);
    virtual float exterior_derivative(uint32_t slot, uint32_t origin, uint32_t target);
    virtual void trace_ray(uint32_t tlas, std::span<const Register> ray, std::span<Register> payload);
    virtual Register load_buffer(uint32_t slot, uint32_t element);
    virtual void store_buffer(uint32_t slot, uint32_t element, const Register& value);
    virtual uint32_t push_constant(uint32_t index);
    virtual void builtin(ir::Builtin id, std::span<Register> out);
};

class ShaderVM {
public:
    // Instructions one invocation may run before the VM decides it will never finish.
    static constexpr uint64_t STEP_LIMIT = 50'000'000;

    // Runs a validated function. inputs and outputs are laid out as BWGSL_SPEC.md section 7
    // describes; missing inputs read as zero. Throws std::runtime_error at STEP_LIMIT.
    void run(const ir::FunctionIR& fn, std::span<const Register> inputs, std::span<Register> outputs,
             ShaderHost& host) const;

    // One value per parameter: ddg_* parameters are filled from ctx, scalars from inputs[i].x.
    Vec4f execute(const ir::FunctionIR& fn, std::span<const Vec4f> inputs,
                  const ShaderContext* ctx = nullptr) const;
};

// Executes BWGF command lists on the CPU. It favors correctness over speed and reports
// misuse (missing resources, wrong barrier states, out-of-range access) by throwing.
//
// Binding slots: 0 = DDG mesh, 1 = material texture, 2 = dispatch_ddg output buffer.
// Shaders reach buffers in any slot with buffer_load and buffer_store.
class ReferenceBackend final : public IExecutionBackend {
public:
    ReferenceBackend() = default;

    // Resources created through the Device after attach_backend register themselves. These
    // calls supply contents, or register resources for a backend used on its own.
    void register_render_target(ResourceHandle handle, uint32_t width, uint32_t height,
                                PixelFormat format = PixelFormat::RGBA8_UNORM);
    void register_pipeline(const PipelineState& pso);
    void register_scene_mesh(ResourceHandle handle, scene::HalfEdgeMesh mesh);
    void register_texture(ResourceHandle handle, uint32_t width, uint32_t height, std::span<const uint8_t> rgba8);
    void write_buffer(ResourceHandle handle, std::span<const uint8_t> bytes, uint64_t offset = 0);
    std::span<const uint8_t> read_buffer(ResourceHandle handle) const;

    // Makes host memory visible to DMA at a physical address. The memory must stay valid
    // until it is unmapped.
    void map_host_memory(uint64_t phys_addr, std::span<const uint8_t> memory);
    void unmap_host_memory(uint64_t phys_addr);

    void set_camera(const scene::Camera& cam) { camera_ = cam; }
    void set_light_direction(const scene::Vec3& toward_light) { light_dir_ = scene::normalize(toward_light); }

    void submit(QueueType queue, std::span<const CommandList* const> lists, uint64_t fence_value) override;
    void wait_idle() override {}

    void on_create_buffer(ResourceHandle handle, const BufferDesc& desc) override;
    void on_create_texture(ResourceHandle handle, const TextureDesc& desc) override;
    void on_create_ddg_mesh(ResourceHandle handle, const DDGMeshDesc& desc) override;
    void on_create_pipeline(const PipelineState& pso) override { register_pipeline(pso); }
    void on_destroy(ResourceHandle handle) override;

    bool save_ppm(ResourceHandle color_target, const std::string& filepath) const;
    const RenderTarget2D* get_render_target(ResourceHandle handle) const;
    const scene::HalfEdgeMesh* get_mesh(ResourceHandle handle) const;
    uint64_t completed_fence() const noexcept { return completed_fence_; }

private:
    struct Buffer {
        std::vector<uint8_t> bytes;
    };
    struct Texture {
        uint32_t width{0};
        uint32_t height{0};
        std::vector<uint32_t> texels;     // RGBA8, red in the low byte
        std::vector<uint64_t> compressed; // pass-through IGDC words, decoded on first use
    };
    struct Pipeline {
        PipelineKind kind{PipelineKind::Graphics};
        bool depth_test{true};
        bool cull_backfaces{true};
        ir::Module primary;
        ir::Module secondary;
        const ir::FunctionIR* find(ir::ShaderStage stage) const noexcept;
    };
    struct State { // reset for each command list
        ResourceHandle color{INVALID_HANDLE};
        ResourceHandle depth{INVALID_HANDLE};
        const Pipeline* pipeline{nullptr};
        std::unordered_map<uint32_t, ResourceHandle> slots;
        std::vector<uint32_t> push_constants;
    };
    class Host;

    std::unordered_map<ResourceHandle, RenderTarget2D> render_targets_;
    std::unordered_map<ResourceHandle, Pipeline> pipelines_;
    std::unordered_map<ResourceHandle, scene::HalfEdgeMesh> meshes_;
    std::unordered_map<ResourceHandle, scene::BVH> bvhs_;
    std::unordered_map<ResourceHandle, Buffer> buffers_;
    std::unordered_map<ResourceHandle, Texture> textures_;
    std::unordered_map<ResourceHandle, ResourceState> resource_states_;
    std::unordered_map<uint64_t, std::span<const uint8_t>> host_memory_;

    scene::Camera camera_;
    scene::Vec3 light_dir_{scene::normalize({0.6f, 0.8f, 0.7f})};
    uint64_t completed_fence_{0};
    ShaderVM vm_;

    void execute_command_list(const CommandList& cmd);
    void begin_render_pass(State& st, const EncodedCommand& pkt);
    void draw(State& st, const EncodedCommand& pkt);
    void dispatch_compute(State& st, const EncodedCommand& pkt);
    void dispatch_ddg(State& st, const EncodedCommand& pkt);
    void dispatch_rays(State& st, const EncodedCommand& pkt);
    void transfer(const BriansDBDMADescriptor& dma);
    void barrier(const ResourceBarrier& b);
    Vec4f sample(ResourceHandle handle, float u, float v);
};

} // namespace bwgf::ref
