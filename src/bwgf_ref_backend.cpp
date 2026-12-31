#include "bwgf/bwgf_ref_backend.hpp"

#include "bwgf/bwgf_igdc.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <utility>

namespace bwgf::ref {

using ir::DataType;
using ir::ShaderStage;
using scene::Vec3;

namespace {

constexpr uint32_t kSlotMesh = 0;
constexpr uint32_t kSlotMaterial = 1;
constexpr uint32_t kSlotDdgOutput = 2;
constexpr uint32_t kSlotRayOutput = 3;
constexpr uint32_t kNone = UINT32_MAX;
constexpr uint32_t kMaxRayDepth = 8;

// Register blocks of the composite types, in builtin_fields() order.
using VertexRegs = std::array<Register, 10>;
using HalfEdgeRegs = std::array<Register, 8>;
using FaceRegs = std::array<Register, 7>;
using RayRegs = std::array<Register, 4>;
using PayloadRegs = std::array<Register, 11>;

VertexRegs vertex_registers(const Vec3& position, const Vec3& normal, const scene::Vec2& uv, const Vec3& mean,
                            float gauss, float area, uint32_t index, uint32_t patch, uint32_t texture, uint32_t atom) {
    return {Register::vec(position), Register::vec(normal), Register::vec(uv), Register::vec(mean),
            Register::scalar(gauss), Register::scalar(area), Register::word(index), Register::word(patch),
            Register::word(texture), Register::word(atom)};
}

VertexRegs mesh_vertex(const scene::HalfEdgeMesh& mesh, uint32_t i, uint32_t texture) {
    const auto& v = mesh.vertices[i];
    const uint32_t he = mesh.vertex_halfedge[i];
    return vertex_registers(v.position, v.normal, v.uv, v.mean_curvature_vector(), v.gaussian_curvature_density(),
                            v.dual_area, i, he == kNone ? kNone : mesh.halfedges[he].face, texture, v.atomic_number);
}

uint32_t nearest_corner(const float (&w)[3]) {
    if (w[0] >= w[1]) return w[0] >= w[2] ? 0 : 2;
    return w[1] >= w[2] ? 1 : 2;
}

// The surface point at barycentric weights w of face, whose vertices are c.
VertexRegs surface_vertex(const scene::HalfEdgeMesh& mesh, const uint32_t c[3], const float (&w)[3], uint32_t face,
                          uint32_t texture) {
    Vec3 position, normal, mean;
    scene::Vec2 uv;
    float gauss = 0.0f, area = 0.0f;
    for (int k = 0; k < 3; ++k) {
        const auto& v = mesh.vertices[c[k]];
        position = position + v.position * w[k];
        normal = normal + v.normal * w[k];
        mean = mean + v.mean_curvature_vector() * w[k];
        uv.x += v.uv.x * w[k];
        uv.y += v.uv.y * w[k];
        gauss += v.gaussian_curvature_density() * w[k];
        area += v.dual_area * w[k];
    }
    const uint32_t near = nearest_corner(w);
    return vertex_registers(position, scene::normalize(normal), uv, mean, gauss, area, c[near], face, texture,
                            mesh.vertices[c[near]].atomic_number);
}

HalfEdgeRegs halfedge_registers(const scene::HalfEdgeMesh& mesh, uint32_t he) {
    if (he >= mesh.halfedges.size()) {
        HalfEdgeRegs none{};
        for (int i = 0; i < 6; ++i) none[static_cast<size_t>(i)] = Register::word(kNone);
        return none;
    }
    const auto& h = mesh.halfedges[he];
    const uint32_t origin = mesh.indices[he];
    return {Register::word(he), Register::word(origin), Register::word(h.vertex), Register::word(h.next),
            Register::word(h.twin), Register::word(h.face), Register::scalar(mesh.cotan_weight(he)),
            Register::vec(mesh.vertices[h.vertex].position - mesh.vertices[origin].position)};
}

FaceRegs face_registers(const scene::HalfEdgeMesh& mesh, uint32_t f) {
    const uint32_t* c = &mesh.indices[size_t{f} * 3];
    const Vec3 &a = mesh.vertices[c[0]].position, &b = mesh.vertices[c[1]].position, &d = mesh.vertices[c[2]].position;
    const Vec3 n = scene::cross(b - a, d - a);
    return {Register::word(f), Register::word(c[0]), Register::word(c[1]), Register::word(c[2]),
            Register::scalar(0.5f * scene::length(n)), Register::vec(scene::normalize(n)),
            Register::vec((a + b + d) * (1.0f / 3.0f))};
}

RayRegs ray_registers(const Vec3& origin, const Vec3& dir, float t_min, float t_max) {
    return {Register::vec(origin), Register::vec(dir), Register::scalar(t_min), Register::scalar(t_max)};
}

Vec4f to_color(const Register& r, DataType type) {
    switch (type) {
        case DataType::Vec4: return r.to_vec4();
        case DataType::Vec3: return {r.f(0), r.f(1), r.f(2), 1.0f};
        case DataType::Vec2: return {r.f(0), r.f(1), 0.0f, 1.0f};
        default: return {r.f(0), r.f(0), r.f(0), 1.0f};
    }
}

// What a stage can supply to its entry point's parameters.
struct Sources {
    std::span<const Register> vertex, halfedge, face, ray, payload, varyings;
    Register tlas{}, mesh{}, uv{}, pixel{}, position{}, normal{};
    Register color = Register::scalar(1.0f);
    bool has_uv{false}, has_pixel{false}, has_surface{false};
    std::span<const uint32_t> push_constants;
};

// Works out once per draw where each parameter comes from, then fills them per invocation.
class InputPlan {
public:
    InputPlan(const ir::FunctionIR& fn, const Sources& available, const std::string& varying_type = {}) {
        bool mesh_given = false;
        uint32_t push = 0;
        for (const auto& p : fn.params) {
            Entry e{};
            auto block = [&](std::span<const Register> Sources::*member) {
                if ((available.*member).empty()) unavailable(fn, p);
                e.block = member;
            };
            auto single = [&](Register Sources::*member) { e.single = member; };
            switch (p.type) {
                case DataType::DDGVertex: block(&Sources::vertex); break;
                case DataType::DDGHalfEdge: block(&Sources::halfedge); break;
                case DataType::DDGFace: block(&Sources::face); break;
                case DataType::RayDesc: block(&Sources::ray); break;
                case DataType::RayPayload: block(&Sources::payload); break;
                case DataType::Struct:
                    if (p.type_name != varying_type) unavailable(fn, p);
                    block(&Sources::varyings);
                    break;
                case DataType::AccelStruct: single(&Sources::tlas); break;
                case DataType::Vec2:
                    if (p.name == "uv" && available.has_uv) single(&Sources::uv);
                    else if (p.name == "pixel" && available.has_pixel) single(&Sources::pixel);
                    else unavailable(fn, p);
                    break;
                case DataType::Vec3:
                    if (p.name == "position" && available.has_surface) single(&Sources::position);
                    else if (p.name == "normal" && available.has_surface) single(&Sources::normal);
                    else unavailable(fn, p);
                    break;
                case DataType::Vec4: // meshes here carry no vertex colors, so every corner is white
                    if (p.name == "color" && available.has_pixel && available.has_surface) single(&Sources::color);
                    else unavailable(fn, p);
                    break;
                case DataType::U32:
                    if (!mesh_given) { // the first u32 is the bound mesh
                        mesh_given = true;
                        single(&Sources::mesh);
                        break;
                    }
                    [[fallthrough]];
                case DataType::I32:
                case DataType::F32:
                case DataType::F16:
                case DataType::Bool: e.push = push++; break;
                default: unavailable(fn, p);
            }
            entries_.push_back(e);
        }
        inputs_.resize(fn.input_slots);
    }

    std::span<const Register> fill(const Sources& s) {
        size_t slot = 0;
        auto put = [&](const Register& r) { if (slot < inputs_.size()) inputs_[slot++] = r; };
        for (const Entry& e : entries_) {
            if (e.block) for (const Register& r : s.*(e.block)) put(r);
            else if (e.single) put(s.*(e.single));
            else put(Register::word(e.push < s.push_constants.size() ? s.push_constants[e.push] : 0));
        }
        return inputs_;
    }

private:
    struct Entry {
        std::span<const Register> Sources::*block{nullptr};
        Register Sources::*single{nullptr};
        uint32_t push{0};
    };
    std::vector<Entry> entries_;
    std::vector<Register> inputs_;

    [[noreturn]] static void unavailable(const ir::FunctionIR& fn, const ir::ParamDesc& p) {
        throw std::logic_error("Shader '" + fn.name + "': parameter '" + p.name + ": " +
                               (p.type == DataType::Struct ? p.type_name : std::string(ir::to_string(p.type))) +
                               "' is not available in the " + std::string(ir::to_string(fn.stage)) +
                               " stage (BWGSL_SPEC.md, section 7)");
    }
};

} // namespace

// -----------------------------------------------------------------------------
// Shader access to backend resources
// -----------------------------------------------------------------------------
class ReferenceBackend::Host final : public ShaderHost {
public:
    Host(ReferenceBackend& backend, State& state, float aspect)
        : backend_(backend), state_(state), view_projection_(backend.camera_.view_projection(aspect)) {}

    uint32_t instance{0};
    uint32_t vertex{0};

    uint32_t material() const {
        const auto it = state_.slots.find(kSlotMaterial);
        return it == state_.slots.end() ? 0 : static_cast<uint32_t>(it->second);
    }

    Vec4f sample_texel(uint32_t handle, float u, float v) override {
        if (backend_.textures_.contains(handle) || backend_.render_targets_.contains(handle)) {
            return backend_.sample(handle, u, v);
        }
        if (const uint32_t m = material(); m != 0) return backend_.sample(m, u, v);
        return ShaderHost::sample_texel(handle, u, v);
    }

    void fetch_patch(uint32_t handle, uint32_t patch, std::span<Register> out) override {
        const auto& mesh = find_mesh(handle, patch, "bdb_fetch_ddg_patch", [](const auto& m) { return m.indices.size() / 3; });
        const FaceRegs regs = face_registers(mesh, patch);
        std::copy(regs.begin(), regs.end(), out.begin());
    }

    void fetch_halfedge(uint32_t handle, uint32_t id, std::span<Register> out) override {
        const auto& mesh = find_mesh(handle, id, "ddg_fetch_halfedge", [](const auto& m) { return m.halfedges.size(); });
        const HalfEdgeRegs regs = halfedge_registers(mesh, id);
        std::copy(regs.begin(), regs.end(), out.begin());
    }

    void fetch_vertex(uint32_t handle, uint32_t id, std::span<Register> out) override {
        const auto& mesh = find_mesh(handle, id, "ddg_fetch_vertex", [](const auto& m) { return m.vertices.size(); });
        const VertexRegs regs = mesh_vertex(mesh, id, material());
        std::copy(regs.begin(), regs.end(), out.begin());
    }

    float exterior_derivative(uint32_t slot, uint32_t origin, uint32_t target) override {
        return load_buffer(slot, target).f(0) - load_buffer(slot, origin).f(0);
    }

    Register load_buffer(uint32_t slot, uint32_t element) override {
        Register r;
        std::memcpy(r.bits.data(), locate(slot, element, "buffer_load"), 16);
        return r;
    }

    void store_buffer(uint32_t slot, uint32_t element, const Register& value) override {
        std::memcpy(locate(slot, element, "buffer_store"), value.bits.data(), 16);
    }

    uint32_t push_constant(uint32_t index) override {
        if (index >= state_.push_constants.size()) throw std::out_of_range("Push constant index is past the last one set");
        return state_.push_constants[index];
    }

    void builtin(ir::Builtin id, std::span<Register> out) override {
        switch (id) {
            case ir::Builtin::ViewProjection:
                for (size_t c = 0; c < 4; ++c) {
                    const float* m = view_projection_.m[c];
                    out[c] = Register::vec(m[0], m[1], m[2], m[3]);
                }
                break;
            case ir::Builtin::CameraPosition: out[0] = Register::vec(backend_.camera_.position); break;
            case ir::Builtin::LightDirection: out[0] = Register::vec(backend_.light_dir_); break;
            case ir::Builtin::InstanceId: out[0] = Register::word(instance); break;
            case ir::Builtin::VertexId: out[0] = Register::word(vertex); break;
            case ir::Builtin::Count: break;
        }
    }

    void trace_ray(uint32_t tlas, std::span<const Register> ray, std::span<Register> payload) override {
        const auto bvh = backend_.bvhs_.find(tlas);
        if (bvh == backend_.bvhs_.end()) throw std::runtime_error("trace_ray: acceleration structure is not a mesh");
        // Copies: the closest-hit shader runs on another register file and returns a new payload.
        RayRegs r;
        std::copy(ray.begin(), ray.end(), r.begin());
        PayloadRegs p;
        std::copy(payload.begin(), payload.end(), p.begin());

        const bool too_deep = ray_depth_ >= kMaxRayDepth;
        scene::RayHit hit;
        if (!too_deep) hit = bvh->second.trace(r[0].to_vec3(), r[1].to_vec3(), r[2].f(0), r[3].f(0));
        p[1] = Register::word(hit.hit);
        p[2] = Register::scalar(hit.hit ? hit.t : r[3].f(0));
        p[10] = Register::word(ray_depth_);

        const Pipeline* pipe = state_.pipeline;
        const ir::FunctionIR* shader =
            pipe && !too_deep ? pipe->find(hit.hit ? ShaderStage::ClosestHit : ShaderStage::Miss) : nullptr;
        Sources src;
        src.ray = r;
        src.tlas = Register::word(tlas);
        src.mesh = src.tlas;
        src.push_constants = state_.push_constants;
        VertexRegs vertex_regs;
        HalfEdgeRegs halfedge_regs;
        FaceRegs face_regs;
        if (hit.hit) {
            p[3] = Register::vec(hit.position);
            p[4] = Register::vec(hit.normal);
            p[5] = Register::vec(hit.uv);
            p[6] = Register::vec(hit.mean_curvature);
            p[7] = Register::scalar(hit.gaussian_curvature);
            p[8] = Register::word(hit.prim_id);
            p[9] = Register::vec(hit.u, hit.v);
            if (shader) {
                const auto& mesh = backend_.meshes_.at(tlas);
                const float w[3] = {1.0f - hit.u - hit.v, hit.u, hit.v};
                vertex_regs = surface_vertex(mesh, &mesh.indices[size_t{hit.prim_id} * 3], w, hit.prim_id, material());
                halfedge_regs = halfedge_registers(mesh, hit.prim_id * 3 + nearest_corner(w));
                face_regs = face_registers(mesh, hit.prim_id);
                src.has_uv = src.has_surface = true;
                src.vertex = vertex_regs;
                src.halfedge = halfedge_regs;
                src.face = face_regs;
                src.position = p[3];
                src.normal = p[4];
                src.uv = p[5];
            }
        }
        if (shader) {
            src.payload = p;
            InputPlan plan(*shader, src);
            PayloadRegs out{};
            const auto inputs = plan.fill(src);
            ++ray_depth_;
            try {
                backend_.vm_.run(*shader, inputs, out, *this);
            } catch (...) {
                --ray_depth_;
                throw;
            }
            --ray_depth_;
            p = out;
        }
        std::copy(p.begin(), p.end(), payload.begin());
    }

private:
    ReferenceBackend& backend_;
    State& state_;
    scene::Mat4 view_projection_;
    uint32_t ray_depth_{0};

    template <typename Count>
    const scene::HalfEdgeMesh& find_mesh(uint32_t handle, uint32_t id, const char* what, Count count) const {
        const auto it = backend_.meshes_.find(handle);
        if (it == backend_.meshes_.end()) throw std::runtime_error(std::string(what) + ": handle is not a mesh");
        if (id >= count(it->second)) {
            throw std::out_of_range(std::string(what) + ": id " + std::to_string(id) + " is past the end of the mesh");
        }
        return it->second;
    }

    uint8_t* locate(uint32_t slot, uint32_t element, const char* what) {
        const auto bound = state_.slots.find(slot);
        const auto it = bound == state_.slots.end() ? backend_.buffers_.end() : backend_.buffers_.find(bound->second);
        if (it == backend_.buffers_.end()) {
            throw std::runtime_error(std::string(what) + ": no buffer is bound at slot " + std::to_string(slot));
        }
        const uint64_t at = uint64_t{element} * 16;
        if (at + 16 > it->second.bytes.size()) {
            throw std::out_of_range(std::string(what) + ": element " + std::to_string(element) + " is past the end of slot " +
                                    std::to_string(slot));
        }
        return it->second.bytes.data() + at;
    }
};

// -----------------------------------------------------------------------------
// Resources
// -----------------------------------------------------------------------------
const ir::FunctionIR* ReferenceBackend::Pipeline::find(ShaderStage stage) const noexcept {
    if (const auto* fn = primary.find(stage)) return fn;
    return secondary.find(stage);
}

void ReferenceBackend::register_render_target(ResourceHandle handle, uint32_t width, uint32_t height, PixelFormat format) {
    if (width == 0 || height == 0) throw std::invalid_argument("Render target dimensions must be at least 1");
    RenderTarget2D rt;
    rt.width = width;
    rt.height = height;
    rt.format = format;
    const size_t n = static_cast<size_t>(width) * height;
    if (format != PixelFormat::D32_FLOAT) rt.pixels.resize(n);
    rt.depth.assign(n, 1.0f);
    textures_.erase(handle);
    render_targets_[handle] = std::move(rt);
}

void ReferenceBackend::register_pipeline(const PipelineState& pso) {
    Pipeline p;
    p.kind = pso.kind();
    p.depth_test = pso.desc().enable_depth_test;
    p.cull_backfaces = pso.desc().cull_backfaces;
    p.primary = ir::Module::deserialize(pso.desc().vertex_or_primary_ir);
    if (!pso.desc().fragment_or_secondary_ir.empty()) {
        p.secondary = ir::Module::deserialize(pso.desc().fragment_or_secondary_ir);
    }
    pipelines_[pso.handle()] = std::move(p);
}

void ReferenceBackend::register_scene_mesh(ResourceHandle handle, scene::HalfEdgeMesh mesh) {
    if (mesh.vertex_halfedge.size() != mesh.vertices.size()) {
        throw std::invalid_argument("Build the mesh with build_from_triangles or a loader before registering it");
    }
    auto& slot = meshes_[handle]; // map nodes do not move, so the BVH can point at it
    slot = std::move(mesh);
    bvhs_[handle].build(slot);
}

void ReferenceBackend::register_texture(ResourceHandle handle, uint32_t width, uint32_t height,
                                        std::span<const uint8_t> rgba8) {
    const size_t n = static_cast<size_t>(width) * height;
    if (n == 0 || rgba8.size() != n * 4) throw std::invalid_argument("Texture data does not match its dimensions");
    Texture t{width, height, std::vector<uint32_t>(n), {}};
    std::memcpy(t.texels.data(), rgba8.data(), rgba8.size());
    textures_[handle] = std::move(t);
}

void ReferenceBackend::write_buffer(ResourceHandle handle, std::span<const uint8_t> bytes, uint64_t offset) {
    const auto it = buffers_.find(handle);
    if (it == buffers_.end()) throw std::invalid_argument("write_buffer: handle is not a buffer");
    if (offset > it->second.bytes.size() || bytes.size() > it->second.bytes.size() - offset) {
        throw std::out_of_range("write_buffer: write is past the end of the buffer");
    }
    std::copy(bytes.begin(), bytes.end(), it->second.bytes.begin() + static_cast<std::ptrdiff_t>(offset));
}

std::span<const uint8_t> ReferenceBackend::read_buffer(ResourceHandle handle) const {
    const auto it = buffers_.find(handle);
    if (it == buffers_.end()) throw std::invalid_argument("read_buffer: handle is not a buffer");
    return it->second.bytes;
}

void ReferenceBackend::map_host_memory(uint64_t phys_addr, std::span<const uint8_t> memory) {
    host_memory_[phys_addr] = memory;
}

void ReferenceBackend::unmap_host_memory(uint64_t phys_addr) { host_memory_.erase(phys_addr); }

void ReferenceBackend::on_create_buffer(ResourceHandle handle, const BufferDesc& desc) {
    buffers_[handle].bytes.assign(desc.size_bytes, 0);
    resource_states_[handle] = desc.initial_state;
}

void ReferenceBackend::on_create_texture(ResourceHandle handle, const TextureDesc& desc) {
    const auto state = static_cast<uint32_t>(desc.initial_state);
    const auto target = static_cast<uint32_t>(ResourceState::RenderTarget | ResourceState::DepthStencil);
    if ((state & target) != 0 || desc.format == PixelFormat::D32_FLOAT) {
        register_render_target(handle, desc.width, desc.height, desc.format);
    } else {
        textures_[handle] = {desc.width, desc.height,
                             std::vector<uint32_t>(static_cast<size_t>(desc.width) * desc.height, 0), {}};
    }
    resource_states_[handle] = desc.initial_state;
}

void ReferenceBackend::on_create_ddg_mesh(ResourceHandle handle, const DDGMeshDesc&) {
    register_scene_mesh(handle, {});
    resource_states_[handle] = ResourceState::Undefined;
}

void ReferenceBackend::on_destroy(ResourceHandle handle) {
    render_targets_.erase(handle);
    pipelines_.erase(handle);
    bvhs_.erase(handle);
    meshes_.erase(handle);
    buffers_.erase(handle);
    textures_.erase(handle);
    resource_states_.erase(handle);
}

Vec4f ReferenceBackend::sample(ResourceHandle handle, float u, float v) {
    // Bilinear with repeat addressing, texel centers at half coordinates.
    auto bilinear = [u, v](uint32_t w, uint32_t h, auto&& fetch) {
        if (!std::isfinite(u) || !std::isfinite(v)) return Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
        const float x = (u - std::floor(u)) * static_cast<float>(w) - 0.5f;
        const float y = (v - std::floor(v)) * static_cast<float>(h) - 0.5f;
        const float fx = x - std::floor(x), fy = y - std::floor(y);
        const auto wrap = [](float c, uint32_t n) {
            const int64_t i = static_cast<int64_t>(std::floor(c)) % static_cast<int64_t>(n);
            return static_cast<uint32_t>(i < 0 ? i + n : i);
        };
        const uint32_t x0 = wrap(x, w), y0 = wrap(y, h), x1 = (x0 + 1) % w, y1 = (y0 + 1) % h;
        const auto lerp = [](const Vec4f& a, const Vec4f& b, float t) {
            return Vec4f{a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t};
        };
        return lerp(lerp(fetch(x0, y0), fetch(x1, y0), fx), lerp(fetch(x0, y1), fetch(x1, y1), fx), fy);
    };

    if (const auto it = textures_.find(handle); it != textures_.end()) {
        Texture& t = it->second;
        if (!t.compressed.empty()) {
            const auto words = igdc::decode_words(t.compressed, t.texels.size());
            for (size_t i = 0; i < words.size(); ++i) t.texels[i] = static_cast<uint32_t>(words[i]);
            t.compressed.clear();
        }
        return bilinear(t.width, t.height, [&t](uint32_t x, uint32_t y) {
            const uint32_t c = t.texels[static_cast<size_t>(y) * t.width + x];
            const auto ch = [c](int shift) { return static_cast<float>((c >> shift) & 0xFFu) / 255.0f; };
            return Vec4f{ch(0), ch(8), ch(16), ch(24)};
        });
    }
    if (const auto it = render_targets_.find(handle); it != render_targets_.end() && !it->second.pixels.empty()) {
        const RenderTarget2D& rt = it->second;
        return bilinear(rt.width, rt.height,
                        [&rt](uint32_t x, uint32_t y) { return rt.pixels[static_cast<size_t>(y) * rt.width + x]; });
    }
    throw std::runtime_error("bdb_decode_texel: the material bound at slot 1 is not a texture");
}

// -----------------------------------------------------------------------------
// Command execution
// -----------------------------------------------------------------------------
void ReferenceBackend::submit(QueueType, std::span<const CommandList* const> lists, uint64_t fence_value) {
    for (const auto* cmd : lists) {
        if (cmd) execute_command_list(*cmd);
    }
    completed_fence_ = fence_value;
}

void ReferenceBackend::execute_command_list(const CommandList& cmd) {
    State st;
    for (const auto& pkt : cmd.commands()) {
        switch (pkt.op) {
            case CmdPacketOp::BeginRenderPass: begin_render_pass(st, pkt); break;
            case CmdPacketOp::EndRenderPass: st.color = st.depth = INVALID_HANDLE; break;
            case CmdPacketOp::SetPipeline: {
                const auto it = pipelines_.find(pkt.arg0);
                if (it == pipelines_.end()) throw std::runtime_error("SetPipeline: unknown pipeline");
                st.pipeline = &it->second;
                break;
            }
            case CmdPacketOp::ResourceBarrier:
                for (uint32_t i = 0; i < pkt.param1; ++i) barrier(cmd.recorded_barriers().at(size_t{pkt.param0} + i));
                break;
            case CmdPacketOp::BindDescriptorSet: st.slots[pkt.param0] = pkt.arg0; break;
            case CmdPacketOp::PushConstants:
                if (st.push_constants.size() <= pkt.param0) st.push_constants.resize(size_t{pkt.param0} + 1, 0);
                st.push_constants[pkt.param0] = pkt.param1;
                break;
            case CmdPacketOp::DrawIndexed: draw(st, pkt); break;
            case CmdPacketOp::DispatchCompute: dispatch_compute(st, pkt); break;
            case CmdPacketOp::DispatchDDG: dispatch_ddg(st, pkt); break;
            case CmdPacketOp::DispatchRays: dispatch_rays(st, pkt); break;
            case CmdPacketOp::DMATransferBDB: transfer(cmd.recorded_dma_transfers().at(pkt.param0)); break;
        }
    }
}

void ReferenceBackend::begin_render_pass(State& st, const EncodedCommand& pkt) {
    st.color = pkt.arg0;
    st.depth = pkt.arg1;
    if (st.color == INVALID_HANDLE && st.depth == INVALID_HANDLE) throw std::runtime_error("BeginRenderPass: no render target");
    if (st.color != INVALID_HANDLE) {
        const auto it = render_targets_.find(st.color);
        if (it == render_targets_.end() || it->second.pixels.empty()) {
            throw std::runtime_error("BeginRenderPass: color target is not a render target");
        }
        const Vec4f clear{std::bit_cast<float>(static_cast<uint32_t>(pkt.arg2 >> 32)),
                          std::bit_cast<float>(static_cast<uint32_t>(pkt.arg2 & 0xFFFFFFFFu)),
                          std::bit_cast<float>(pkt.param0), std::bit_cast<float>(pkt.param1)};
        std::fill(it->second.pixels.begin(), it->second.pixels.end(), clear);
        std::fill(it->second.depth.begin(), it->second.depth.end(), 1.0f);
    }
    if (st.depth != INVALID_HANDLE) {
        const auto it = render_targets_.find(st.depth);
        if (it == render_targets_.end()) throw std::runtime_error("BeginRenderPass: depth target is not a render target");
        if (st.color != INVALID_HANDLE) {
            const auto& color = render_targets_.at(st.color);
            if (color.width != it->second.width || color.height != it->second.height) {
                throw std::runtime_error("BeginRenderPass: color and depth targets differ in size");
            }
        }
        std::fill(it->second.depth.begin(), it->second.depth.end(), 1.0f);
    }
}

namespace {

struct ClipVertex {
    float x, y, z, w;
    std::array<float, 3> weight; // barycentric weight of each original corner
};

// Sutherland-Hodgman against the near plane (clip z >= 0).
size_t clip_near(const std::array<ClipVertex, 3>& in, std::array<ClipVertex, 4>& out) {
    size_t n = 0;
    for (size_t i = 0; i < 3; ++i) {
        const ClipVertex &a = in[i], &b = in[(i + 1) % 3];
        if (a.z >= 0.0f) out[n++] = a;
        if ((a.z >= 0.0f) != (b.z >= 0.0f)) {
            const float t = a.z / (a.z - b.z);
            auto lerp = [t](float p, float q) { return p + (q - p) * t; };
            out[n++] = {lerp(a.x, b.x), lerp(a.y, b.y), 0.0f, lerp(a.w, b.w),
                        {lerp(a.weight[0], b.weight[0]), lerp(a.weight[1], b.weight[1]), lerp(a.weight[2], b.weight[2])}};
        }
    }
    return n;
}

// Calls shade(pixel_index, weights, depth) for every pixel center the triangle covers.
template <typename Shade>
void rasterize(uint32_t width, uint32_t height, const ClipVertex& a, const ClipVertex& b, const ClipVertex& c,
               bool cull, Shade&& shade) {
    const ClipVertex* v[3] = {&a, &b, &c};
    float x[3], y[3], z[3], inv_w[3];
    for (int i = 0; i < 3; ++i) {
        if (!(v[i]->w > 0.0f)) return;
        inv_w[i] = 1.0f / v[i]->w;
        x[i] = (v[i]->x * inv_w[i] * 0.5f + 0.5f) * static_cast<float>(width);
        y[i] = (0.5f - v[i]->y * inv_w[i] * 0.5f) * static_cast<float>(height);
        z[i] = v[i]->z * inv_w[i];
        if (!std::isfinite(x[i]) || !std::isfinite(y[i]) || !std::isfinite(z[i])) return;
    }
    // Double precision keeps edge tests exact enough for vertices far outside the screen.
    const auto edge = [&](int i, int j, double px, double py) {
        return (double{x[i]} - px) * (double{y[j]} - py) - (double{y[i]} - py) * (double{x[j]} - px);
    };
    const double area = edge(1, 2, x[0], y[0]);
    if (area == 0.0 || (cull && area > 0.0)) return; // counter-clockwise triangles face the camera

    const auto bound = [](float value, uint32_t size) {
        return static_cast<int64_t>(std::clamp(value, 0.0f, static_cast<float>(size)));
    };
    const int64_t x0 = bound(std::floor(std::min({x[0], x[1], x[2]})), width);
    const int64_t x1 = bound(std::ceil(std::max({x[0], x[1], x[2]})), width);
    const int64_t y0 = bound(std::floor(std::min({y[0], y[1], y[2]})), height);
    const int64_t y1 = bound(std::ceil(std::max({y[0], y[1], y[2]})), height);
    for (int64_t py = y0; py < y1; ++py) {
        for (int64_t px = x0; px < x1; ++px) {
            const double sx = static_cast<double>(px) + 0.5, sy = static_cast<double>(py) + 0.5;
            const double e0 = edge(1, 2, sx, sy) / area, e1 = edge(2, 0, sx, sy) / area, e2 = 1.0 - e0 - e1;
            if (e0 < 0.0 || e1 < 0.0 || e2 < 0.0) continue;
            const float depth = static_cast<float>(e0 * z[0] + e1 * z[1] + e2 * z[2]); // linear in screen space
            if (depth < 0.0f || depth > 1.0f) continue;
            // Everything else is linear in space, not on screen: weigh by 1/w.
            const double p[3] = {e0 * inv_w[0], e1 * inv_w[1], e2 * inv_w[2]};
            const double sum = p[0] + p[1] + p[2];
            float weight[3];
            for (size_t k = 0; k < 3; ++k) {
                weight[k] = static_cast<float>((p[0] * a.weight[k] + p[1] * b.weight[k] + p[2] * c.weight[k]) / sum);
            }
            shade(static_cast<size_t>(py) * width + static_cast<size_t>(px), weight, depth);
        }
    }
}

} // namespace

void ReferenceBackend::draw(State& st, const EncodedCommand& pkt) {
    const auto bound = st.slots.find(kSlotMesh);
    const auto mesh_it = bound == st.slots.end() ? meshes_.end() : meshes_.find(bound->second);
    if (mesh_it == meshes_.end()) throw std::runtime_error("DrawIndexed: no mesh is bound at slot 0");
    const scene::HalfEdgeMesh& mesh = mesh_it->second;
    const uint32_t index_count = pkt.param0, instances = pkt.param1, first_index = pkt.param2;
    const int64_t vertex_offset = static_cast<int64_t>(pkt.arg0);
    if (uint64_t{first_index} + index_count > mesh.indices.size()) throw std::out_of_range("DrawIndexed: index range is past the end of the mesh");
    if (first_index % 3 != 0) throw std::runtime_error("DrawIndexed: first_index must start a triangle");

    RenderTarget2D* color = st.color == INVALID_HANDLE ? nullptr : &render_targets_.at(st.color);
    RenderTarget2D& depth_rt = render_targets_.at(st.depth == INVALID_HANDLE ? st.color : st.depth);
    const uint32_t width = depth_rt.width, height = depth_rt.height;
    const float aspect = static_cast<float>(width) / static_cast<float>(height);

    const Pipeline* pipe = st.pipeline;
    const ir::FunctionIR* vertex_fn = pipe ? pipe->find(ShaderStage::Vertex) : nullptr;
    const ir::FunctionIR* fragment_fn = pipe ? pipe->find(ShaderStage::Fragment) : nullptr;
    const ir::FunctionIR* surface_fn = pipe && !fragment_fn ? pipe->find(ShaderStage::DDGEval) : nullptr;
    if (pipe && !vertex_fn && !fragment_fn && !surface_fn) {
        throw std::logic_error("DrawIndexed: the pipeline has no vertex, fragment or ddg_eval shader");
    }
    const ir::FunctionIR* pixel_fn = fragment_fn ? fragment_fn : surface_fn;

    Host host(*this, st, aspect);
    const uint32_t material = host.material();
    const scene::Mat4 vp = camera_.view_projection(aspect);

    // Stand-ins that tell InputPlan what each stage can supply.
    VertexRegs vertex_regs{};
    HalfEdgeRegs halfedge_regs{};
    FaceRegs face_regs{};
    Sources src;
    src.mesh = src.tlas = Register::word(static_cast<uint32_t>(bound->second));
    src.push_constants = st.push_constants;
    src.vertex = vertex_regs;
    src.halfedge = halfedge_regs;

    src.has_uv = src.has_surface = true;
    std::optional<InputPlan> vertex_plan;
    if (vertex_fn) vertex_plan.emplace(*vertex_fn, src);
    const size_t varying_count = vertex_fn ? vertex_fn->output_slots : 0;
    std::vector<Register> varyings(varying_count);
    std::vector<bool> flat(varying_count, false); // integers do not interpolate; they come from the first corner
    if (vertex_fn) {
        for (const auto& in : vertex_fn->instructions) {
            if (in.op != ir::OpCode::StoreOutput) continue;
            flat[in.dst_reg] = in.dst_type == DataType::U32 || in.dst_type == DataType::I32 || in.dst_type == DataType::Bool;
        }
    }
    src.face = face_regs;
    src.varyings = varyings;
    src.has_pixel = true;
    std::optional<InputPlan> pixel_plan;
    if (pixel_fn) pixel_plan.emplace(*pixel_fn, src, vertex_fn ? vertex_fn->return_type_name : std::string());

    std::vector<Register> vertex_outputs(varying_count * mesh.vertices.size());
    std::vector<ClipVertex> clip(mesh.vertices.size());

    for (uint32_t instance = 0; instance < instances; ++instance) {
        host.instance = instance;
        for (uint32_t i = 0; i < mesh.vertices.size(); ++i) {
            if (!vertex_fn) {
                const Vec3& p = mesh.vertices[i].position;
                float c[4];
                for (int row = 0; row < 4; ++row) c[row] = vp.m[0][row] * p.x + vp.m[1][row] * p.y + vp.m[2][row] * p.z + vp.m[3][row];
                clip[i] = {c[0], c[1], c[2], c[3], {}};
                continue;
            }
            host.vertex = i;
            vertex_regs = mesh_vertex(mesh, i, material);
            halfedge_regs = halfedge_registers(mesh, mesh.vertex_halfedge[i]);
            src.position = vertex_regs[0];
            src.normal = vertex_regs[1];
            src.uv = vertex_regs[2];
            const std::span<Register> out(&vertex_outputs[i * varying_count], varying_count);
            vm_.run(*vertex_fn, vertex_plan->fill(src), out, host);
            clip[i] = {out[0].f(0), out[0].f(1), out[0].f(2), out[0].f(3), {}};
        }

        for (uint32_t t = 0; t < index_count / 3; ++t) {
            const uint32_t face = first_index / 3 + t;
            uint32_t corner[3];
            for (uint32_t k = 0; k < 3; ++k) {
                const int64_t i = int64_t{mesh.indices[size_t{face} * 3 + k]} + vertex_offset;
                if (i < 0 || i >= static_cast<int64_t>(mesh.vertices.size())) throw std::out_of_range("DrawIndexed: vertex_offset leaves the mesh");
                corner[k] = static_cast<uint32_t>(i);
            }
            std::array<ClipVertex, 3> tri;
            for (size_t k = 0; k < 3; ++k) {
                tri[k] = clip[corner[k]];
                tri[k].weight = {k == 0 ? 1.0f : 0.0f, k == 1 ? 1.0f : 0.0f, k == 2 ? 1.0f : 0.0f};
            }
            std::array<ClipVertex, 4> poly;
            const size_t n = clip_near(tri, poly);

            auto shade = [&](size_t pixel, const float (&w)[3], float depth) {
                if (!pipe || pipe->depth_test) {
                    if (depth >= depth_rt.depth[pixel]) return;
                    depth_rt.depth[pixel] = depth;
                }
                if (!color) return;
                vertex_regs = surface_vertex(mesh, corner, w, face, material);
                src.position = vertex_regs[0];
                src.normal = vertex_regs[1];
                src.uv = vertex_regs[2];
                src.pixel = Register::vec(static_cast<float>(pixel % width) + 0.5f, static_cast<float>(pixel / width) + 0.5f);
                Vec4f base{0.7f, 0.7f, 0.7f, 1.0f};
                if (pixel_fn) {
                    const uint32_t near = nearest_corner(w);
                    halfedge_regs = halfedge_registers(mesh, face * 3 + near);
                    face_regs = face_registers(mesh, face);
                    for (size_t s = 0; s < varying_count; ++s) {
                        if (flat[s]) {
                            varyings[s] = vertex_outputs[corner[0] * varying_count + s];
                            continue;
                        }
                        for (size_t lane = 0; lane < 4; ++lane) {
                            float value = 0.0f;
                            for (size_t k = 0; k < 3; ++k) value += vertex_outputs[corner[k] * varying_count + s].f(lane) * w[k];
                            varyings[s].set(lane, value);
                        }
                    }
                    Register out;
                    vm_.run(*pixel_fn, pixel_plan->fill(src), {&out, 1}, host);
                    base = to_color(out, pixel_fn->return_type);
                }
                if (fragment_fn) { // a fragment shader has the last word
                    color->pixels[pixel] = base;
                    return;
                }
                const Vec3 normal = vertex_regs[1].to_vec3();
                const Vec3 view = scene::normalize(camera_.position - vertex_regs[0].to_vec3());
                const Vec3 half_vec = scene::normalize(light_dir_ + view);
                const float lit = 0.14f + std::max(0.0f, scene::dot(normal, light_dir_));
                const float spec = std::pow(std::max(0.0f, scene::dot(normal, half_vec)), 32.0f) * 0.45f;
                color->pixels[pixel] = {base.x * lit + spec, base.y * lit + spec, base.z * lit + spec, 1.0f};
            };
            for (size_t k = 1; k + 1 < n; ++k) {
                rasterize(width, height, poly[0], poly[k], poly[k + 1], !pipe || pipe->cull_backfaces, shade);
            }
        }
    }
}

void ReferenceBackend::dispatch_compute(State& st, const EncodedCommand& pkt) {
    const ir::FunctionIR* fn = st.pipeline ? st.pipeline->find(ShaderStage::Compute) : nullptr;
    if (!fn) throw std::logic_error("DispatchCompute: the pipeline has no compute shader");
    Host host(*this, st, 1.0f);
    const uint64_t size[3] = {uint64_t{pkt.param0} * fn->workgroup[0], uint64_t{pkt.param1} * fn->workgroup[1],
                              uint64_t{pkt.param2} * fn->workgroup[2]};
    if (std::max({size[0], size[1], size[2]}) > UINT32_MAX) throw std::out_of_range("DispatchCompute: too many invocations");
    std::array<Register, 3> id{};
    for (uint64_t z = 0; z < size[2]; ++z) {
        id[2] = Register::word(static_cast<uint32_t>(z));
        for (uint64_t y = 0; y < size[1]; ++y) {
            id[1] = Register::word(static_cast<uint32_t>(y));
            for (uint64_t x = 0; x < size[0]; ++x) {
                id[0] = Register::word(static_cast<uint32_t>(x));
                vm_.run(*fn, id, {}, host);
            }
        }
    }
}

void ReferenceBackend::dispatch_ddg(State& st, const EncodedCommand& pkt) {
    const auto mesh_it = meshes_.find(pkt.arg0);
    if (mesh_it == meshes_.end()) throw std::runtime_error("DispatchDDG: handle is not a mesh");
    const ir::FunctionIR* fn = st.pipeline ? st.pipeline->find(ShaderStage::DDGEval) : nullptr;
    if (!fn) throw std::logic_error("DispatchDDG: the pipeline has no ddg_eval shader");
    const scene::HalfEdgeMesh& mesh = mesh_it->second;
    const uint32_t count = pkt.param0 == 0 ? static_cast<uint32_t>(mesh.vertices.size()) : pkt.param0;
    if (count > mesh.vertices.size()) throw std::out_of_range("DispatchDDG: more elements than the mesh has vertices");

    Host host(*this, st, 1.0f);
    VertexRegs vertex_regs{};
    HalfEdgeRegs halfedge_regs{};
    FaceRegs face_regs{};
    Sources src;
    src.mesh = src.tlas = Register::word(static_cast<uint32_t>(pkt.arg0));
    src.push_constants = st.push_constants;
    src.vertex = vertex_regs;
    src.halfedge = halfedge_regs;
    src.face = face_regs;
    src.has_uv = src.has_surface = true;
    InputPlan plan(*fn, src);
    const bool store = fn->output_slots != 0 && st.slots.contains(kSlotDdgOutput);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t he = mesh.vertex_halfedge[i];
        host.vertex = i;
        vertex_regs = mesh_vertex(mesh, i, host.material());
        halfedge_regs = halfedge_registers(mesh, he);
        face_regs = he == kNone ? FaceRegs{} : face_registers(mesh, mesh.halfedges[he].face);
        src.position = vertex_regs[0];
        src.normal = vertex_regs[1];
        src.uv = vertex_regs[2];
        Register out;
        vm_.run(*fn, plan.fill(src), {&out, 1}, host);
        if (!store) continue;
        for (size_t lane = ir::lane_count(fn->return_type); lane < 4; ++lane) out.bits[lane] = 0;
        host.store_buffer(kSlotDdgOutput, i, out);
    }
}

void ReferenceBackend::dispatch_rays(State& st, const EncodedCommand& pkt) {
    ResourceHandle target = st.color;
    if (target == INVALID_HANDLE) {
        if (const auto it = st.slots.find(kSlotRayOutput); it != st.slots.end()) target = it->second;
    }
    const auto rt_it = render_targets_.find(target);
    if (rt_it == render_targets_.end() || rt_it->second.pixels.empty()) {
        throw std::runtime_error("DispatchRays: needs a render pass, or a render target bound at slot 3");
    }
    RenderTarget2D& rt = rt_it->second;
    const auto bvh_it = bvhs_.find(pkt.arg0);
    if (bvh_it == bvhs_.end()) throw std::runtime_error("DispatchRays: acceleration structure is not a mesh");
    if (pkt.param0 > rt.width || pkt.param1 > rt.height) throw std::out_of_range("DispatchRays: larger than the render target");
    if (pkt.param2 != 1) throw std::runtime_error("DispatchRays: depth must be 1 for a 2D target");
    const uint32_t width = pkt.param0, height = pkt.param1;
    if (width == 0 || height == 0) return;

    const ir::FunctionIR* raygen = st.pipeline ? st.pipeline->find(ShaderStage::RayGen) : nullptr;
    const ir::FunctionIR* surface = st.pipeline && !raygen ? st.pipeline->find(ShaderStage::DDGEval) : nullptr;
    if (st.pipeline && !raygen && !surface) throw std::logic_error("DispatchRays: the pipeline has no raygen or ddg_eval shader");

    const scene::BVH& bvh = bvh_it->second;
    const scene::HalfEdgeMesh& mesh = meshes_.at(pkt.arg0);
    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    Host host(*this, st, aspect);

    RayRegs ray_regs{};
    VertexRegs vertex_regs{};
    HalfEdgeRegs halfedge_regs{};
    FaceRegs face_regs{};
    Sources src;
    src.mesh = src.tlas = Register::word(static_cast<uint32_t>(pkt.arg0));
    src.push_constants = st.push_constants;
    src.ray = ray_regs;
    src.has_uv = src.has_pixel = true;
    if (surface) {
        src.has_surface = true;
        src.vertex = vertex_regs;
        src.halfedge = halfedge_regs;
        src.face = face_regs;
    }
    std::optional<InputPlan> plan;
    if (raygen || surface) plan.emplace(raygen ? *raygen : *surface, src);

    const Vec3 light_pos{2.2f, 2.8f, 2.5f};
    for (uint32_t y = 0; y < height; ++y) {
        for (uint32_t x = 0; x < width; ++x) {
            const float px = static_cast<float>(x) + 0.5f, py = static_cast<float>(y) + 0.5f;
            const float u = px / static_cast<float>(width), v = py / static_cast<float>(height);
            const auto ray = camera_.generate_ray(u, v, aspect);
            Vec4f& pixel = rt.pixels[static_cast<size_t>(y) * rt.width + x];
            src.pixel = Register::vec(px, py);

            if (raygen) {
                ray_regs = ray_registers(ray.origin, ray.direction, camera_.near_plane, camera_.far_plane);
                src.uv = Register::vec(u, v);
                Register out;
                vm_.run(*raygen, plan->fill(src), {&out, 1}, host);
                if (raygen->output_slots != 0) pixel = to_color(out, raygen->return_type);
                continue;
            }

            // No raygen shader: a built-in one lights the surface shader's color.
            const auto hit = bvh.trace(ray.origin, ray.direction, 1e-4f);
            if (!hit.hit) continue;
            Vec4f base{0.8f, 0.5f, 0.2f, 1.0f};
            if (surface) {
                const float w[3] = {1.0f - hit.u - hit.v, hit.u, hit.v};
                vertex_regs = surface_vertex(mesh, &mesh.indices[size_t{hit.prim_id} * 3], w, hit.prim_id, host.material());
                const uint32_t near = nearest_corner(w);
                halfedge_regs = halfedge_registers(mesh, hit.prim_id * 3 + near);
                face_regs = face_registers(mesh, hit.prim_id);
                src.position = vertex_regs[0];
                src.normal = vertex_regs[1];
                src.uv = vertex_regs[2];
                Register out;
                vm_.run(*surface, plan->fill(src), {&out, 1}, host);
                base = to_color(out, surface->return_type);
            }
            const bool back = scene::dot(hit.face_normal, ray.direction) > 0.0f;
            const Vec3 normal = back ? hit.normal * -1.0f : hit.normal;
            const Vec3 start = hit.position + hit.face_normal * (back ? -1e-3f : 1e-3f);

            const Vec3 to_light = light_pos - hit.position;
            const float light_dist = scene::length(to_light);
            const Vec3 light = to_light / light_dist;
            const float shadow = bvh.trace(start, light, 1e-4f, light_dist).hit ? 0.2f : 1.0f;
            const Vec3 mirror = ray.direction - normal * (2.0f * scene::dot(ray.direction, normal));
            const Vec4f refl = bvh.trace(start, scene::normalize(mirror), 1e-4f).hit ? Vec4f{0.35f, 0.45f, 0.65f, 1.0f}
                                                                                    : Vec4f{0.08f, 0.12f, 0.22f, 1.0f};
            const float lit = 0.15f + std::max(0.0f, scene::dot(normal, light)) * shadow;
            const float facing = std::clamp(-scene::dot(normal, ray.direction), 0.0f, 1.0f);
            const float fresnel = 0.08f + 0.35f * std::pow(1.0f - facing, 3.0f);
            pixel = {base.x * lit + refl.x * fresnel, base.y * lit + refl.y * fresnel, base.z * lit + refl.z * fresnel, 1.0f};
        }
    }
}

void ReferenceBackend::transfer(const BriansDBDMADescriptor& dma) {
    constexpr uint32_t kMagic = 0x31424442; // "BDB1"
    if (dma.igdc_magic != kMagic) throw std::runtime_error("BriansDB DMA: descriptor magic is not BDB1");
    if (dma.compressed_size_bytes == 0) throw std::runtime_error("BriansDB DMA: transfer is empty");

    std::span<const uint8_t> source;
    for (const auto& [base, memory] : host_memory_) {
        if (dma.host_src_phys_addr < base) continue;
        const uint64_t at = dma.host_src_phys_addr - base;
        if (at <= memory.size() && dma.compressed_size_bytes <= memory.size() - at) {
            source = memory.subspan(static_cast<size_t>(at), static_cast<size_t>(dma.compressed_size_bytes));
            break;
        }
    }
    if (source.empty()) throw std::runtime_error("BriansDB DMA: source is not mapped host memory");

    const auto as_words = [&source] {
        if (source.size() % 8 != 0) throw std::runtime_error("BriansDB DMA: IGDC streams are whole 64-bit words");
        std::vector<uint64_t> words(source.size() / 8);
        std::memcpy(words.data(), source.data(), source.size());
        return words;
    };
    const auto decoded = [&](uint64_t max_bytes) { // the bytes the decoder writes
        const auto words = igdc::decode_words(as_words(), max_bytes / 8 + (max_bytes % 8 != 0));
        std::vector<uint8_t> bytes(words.size() * 8);
        std::memcpy(bytes.data(), words.data(), bytes.size());
        if (dma.uncompressed_size_bytes != 0) {
            const uint64_t want = dma.uncompressed_size_bytes;
            if (want > bytes.size() || bytes.size() - want >= 8) {
                throw std::runtime_error("BriansDB DMA: stream does not decode to uncompressed_size_bytes");
            }
            bytes.resize(static_cast<size_t>(want)); // the last word may be padded
        }
        return bytes;
    };
    const bool decompress = dma.mode == BDBStreamMode::HardwareDecompress;

    if (const auto it = buffers_.find(dma.dst_resource); it != buffers_.end()) {
        const uint64_t capacity = it->second.bytes.size();
        if (dma.dst_offset_bytes > capacity) throw std::out_of_range("BriansDB DMA: destination offset is past the buffer");
        if (decompress) write_buffer(dma.dst_resource, decoded(capacity - dma.dst_offset_bytes + 7), dma.dst_offset_bytes);
        else write_buffer(dma.dst_resource, source, dma.dst_offset_bytes);
        return;
    }
    if (const auto it = textures_.find(dma.dst_resource); it != textures_.end()) {
        // BWGFGPU's texture layout: one RGBA8 texel in the low half of each word.
        Texture& t = it->second;
        if (dma.dst_offset_bytes != 0) throw std::runtime_error("BriansDB DMA: textures are written whole");
        const auto stream = as_words();
        const auto words = igdc::decode_words(stream, t.texels.size()); // also checks a pass-through stream now
        if (words.size() != t.texels.size()) throw std::runtime_error("BriansDB DMA: stream does not fill the texture");
        if (decompress) {
            for (size_t i = 0; i < words.size(); ++i) t.texels[i] = static_cast<uint32_t>(words[i]);
            t.compressed.clear();
        } else {
            t.compressed = stream;
        }
        return;
    }
    if (meshes_.contains(dma.dst_resource)) {
        if (dma.dst_offset_bytes != 0) throw std::runtime_error("BriansDB DMA: meshes are written whole");
        if (!decompress) {
            register_scene_mesh(dma.dst_resource, scene::HalfEdgeMesh::from_bdb_bytes(source));
            return;
        }
        if (dma.uncompressed_size_bytes == 0) throw std::runtime_error("BriansDB DMA: a compressed mesh needs uncompressed_size_bytes");
        register_scene_mesh(dma.dst_resource, scene::HalfEdgeMesh::from_bdb_bytes(decoded(dma.uncompressed_size_bytes)));
        return;
    }
    throw std::runtime_error("BriansDB DMA: destination is not a buffer, texture or mesh");
}

void ReferenceBackend::barrier(const ResourceBarrier& b) {
    const auto it = resource_states_.find(b.resource);
    if (it == resource_states_.end()) throw std::runtime_error("ResourceBarrier: unknown resource");
    if (b.before != ResourceState::Undefined && it->second != ResourceState::Undefined && it->second != b.before) {
        throw std::runtime_error("ResourceBarrier: resource " + std::to_string(b.resource) + " is not in the 'before' state");
    }
    it->second = b.after;
}

const RenderTarget2D* ReferenceBackend::get_render_target(ResourceHandle handle) const {
    auto it = render_targets_.find(handle);
    return it != render_targets_.end() ? &it->second : nullptr;
}

const scene::HalfEdgeMesh* ReferenceBackend::get_mesh(ResourceHandle handle) const {
    auto it = meshes_.find(handle);
    return it != meshes_.end() ? &it->second : nullptr;
}

bool ReferenceBackend::save_ppm(ResourceHandle color_target, const std::string& filepath) const {
    const auto* rt = get_render_target(color_target);
    if (!rt || rt->pixels.empty()) return false;

    std::vector<uint8_t> rgb;
    rgb.reserve(rt->pixels.size() * 3);
    const auto to_u8 = [](float c) { return static_cast<uint8_t>((c > 0.0f ? std::min(c, 1.0f) : 0.0f) * 255.0f + 0.5f); }; // NaN is black
    for (const auto& px : rt->pixels) rgb.insert(rgb.end(), {to_u8(px.x), to_u8(px.y), to_u8(px.z)});

    std::ofstream out(filepath, std::ios::binary);
    out << "P6\n" << rt->width << " " << rt->height << "\n255\n";
    out.write(reinterpret_cast<const char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
    out.close();
    return static_cast<bool>(out);
}

} // namespace bwgf::ref
