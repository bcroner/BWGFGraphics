#include "bwgf/bwgf_ref_backend.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace bwgf::ref {

namespace {
class ByteReader {
public:
    explicit ByteReader(std::span<const uint8_t> data) : data_(data) {}

    template <typename T>
    T read_pod() {
        if (offset_ + sizeof(T) > data_.size()) {
            throw std::runtime_error("Unexpected EOF while deserializing BWGI bytecode");
        }
        T val{};
        std::memcpy(&val, data_.data() + offset_, sizeof(T));
        offset_ += sizeof(T);
        return val;
    }

    std::string read_str() {
        uint16_t len = read_pod<uint16_t>();
        if (offset_ + len > data_.size()) {
            throw std::runtime_error("Unexpected EOF reading string in BWGI bytecode");
        }
        std::string s(reinterpret_cast<const char*>(data_.data() + offset_), len);
        offset_ += len;
        return s;
    }

private:
    std::span<const uint8_t> data_;
    size_t offset_{0};
};

ir::Module deserialize_ir(std::span<const uint8_t> bytecode) {
    ByteReader reader(bytecode);
    if (reader.read_pod<uint32_t>() != ir::IR_MAGIC) {
        throw std::runtime_error("Invalid BWGI magic header");
    }
    [[maybe_unused]] uint16_t maj = reader.read_pod<uint16_t>();
    [[maybe_unused]] uint16_t min = reader.read_pod<uint16_t>();
    uint16_t struct_count = reader.read_pod<uint16_t>();
    uint16_t fn_count = reader.read_pod<uint16_t>();

    ir::Module mod;
    for (uint16_t i = 0; i < struct_count; ++i) {
        ir::StructDef st;
        st.name = reader.read_str();
        uint16_t field_count = reader.read_pod<uint16_t>();
        for (uint16_t f = 0; f < field_count; ++f) {
            std::string fname = reader.read_str();
            auto ftype = static_cast<ir::DataType>(reader.read_pod<uint8_t>());
            uint32_t off = reader.read_pod<uint32_t>();
            st.fields.push_back({std::move(fname), ftype, off});
        }
        mod.structs.push_back(std::move(st));
    }

    for (uint16_t i = 0; i < fn_count; ++i) {
        ir::FunctionIR fn;
        fn.name = reader.read_str();
        fn.stage = static_cast<ir::ShaderStage>(reader.read_pod<uint8_t>());
        fn.return_type = static_cast<ir::DataType>(reader.read_pod<uint8_t>());
        fn.max_registers = reader.read_pod<uint16_t>();
        uint16_t param_count = reader.read_pod<uint16_t>();
        for (uint16_t p = 0; p < param_count; ++p) {
            std::string pname = reader.read_str();
            auto ptype = static_cast<ir::DataType>(reader.read_pod<uint8_t>());
            uint16_t preg = reader.read_pod<uint16_t>();
            fn.params.push_back({std::move(pname), ptype, preg});
        }
        uint32_t inst_count = reader.read_pod<uint32_t>();
        for (uint32_t k = 0; k < inst_count; ++k) {
            ir::Instruction inst;
            inst.op = static_cast<ir::OpCode>(reader.read_pod<uint16_t>());
            inst.dst_type = static_cast<ir::DataType>(reader.read_pod<uint8_t>());
            inst.dst_reg = reader.read_pod<uint16_t>();
            inst.src0 = reader.read_pod<uint16_t>();
            inst.src1 = reader.read_pod<uint16_t>();
            inst.src2 = reader.read_pod<uint16_t>();
            inst.imm = reader.read_pod<uint32_t>();
            fn.instructions.push_back(inst);
        }
        mod.functions.push_back(std::move(fn));
    }
    return mod;
}
} // namespace

Vec4f ShaderVM::execute(const ir::FunctionIR& fn, std::span<const Vec4f> inputs,
                        const ShaderContext* ctx) const {
    std::vector<Vec4f> regs(std::max<uint16_t>(fn.max_registers + 4, 32));
    Vec4f output{};

    for (const auto& inst : fn.instructions) {
        switch (inst.op) {
            case ir::OpCode::LoadInput:
                if (inst.imm < inputs.size()) regs[inst.dst_reg] = inputs[inst.imm];
                break;
            case ir::OpCode::LoadConstF32: {
                float v = std::bit_cast<float>(inst.imm);
                regs[inst.dst_reg] = {v, v, v, v};
                break;
            }
            case ir::OpCode::LoadConstU32: {
                float v = static_cast<float>(inst.imm);
                regs[inst.dst_reg] = {v, v, v, v};
                break;
            }
            case ir::OpCode::ExtractField: {
                Vec4f s = regs[inst.src0];
                regs[inst.dst_reg] = ctx ? Vec4f{ctx->uv.x, ctx->uv.y, 0.0f, 1.0f} : s;
                break;
            }
            case ir::OpCode::Add: {
                const auto& a = regs[inst.src0];
                const auto& b = regs[inst.src1];
                regs[inst.dst_reg] = {a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w};
                break;
            }
            case ir::OpCode::Sub: {
                const auto& a = regs[inst.src0];
                const auto& b = regs[inst.src1];
                regs[inst.dst_reg] = {a.x - b.x, a.y - b.y, a.z - b.z, a.w - b.w};
                break;
            }
            case ir::OpCode::Mul: {
                const auto& a = regs[inst.src0];
                const auto& b = regs[inst.src1];
                regs[inst.dst_reg] = {a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w};
                break;
            }
            case ir::OpCode::Div: {
                const auto& a = regs[inst.src0];
                const auto& b = regs[inst.src1];
                regs[inst.dst_reg] = {
                    b.x != 0.0f ? a.x / b.x : 0.0f,
                    b.y != 0.0f ? a.y / b.y : 0.0f,
                    b.z != 0.0f ? a.z / b.z : 0.0f,
                    b.w != 0.0f ? a.w / b.w : 0.0f
                };
                break;
            }
            case ir::OpCode::ConstructVec: {
                const auto& a = regs[inst.src0];
                const auto& b = regs[inst.src1];
                regs[inst.dst_reg] = {a.x, a.y, a.z, b.x};
                break;
            }
            case ir::OpCode::DDGMeanCurvature: {
                if (ctx) {
                    regs[inst.dst_reg] = {
                        std::abs(ctx->mean_curvature.x) * 1.5f,
                        std::abs(ctx->mean_curvature.y) * 1.5f,
                        std::abs(ctx->mean_curvature.z) * 1.5f,
                        1.0f
                    };
                }
                break;
            }
            case ir::OpCode::DDGGaussianCurvature: {
                if (ctx) {
                    float k = std::clamp(0.4f + ctx->gaussian_curvature * 4.0f, 0.15f, 1.2f);
                    regs[inst.dst_reg] = {k, k, k, k};
                }
                break;
            }
            case ir::OpCode::BDBDecodeTexel: {
                float u = ctx ? ctx->uv.x : regs[inst.src1].x;
                float v = ctx ? ctx->uv.y : regs[inst.src1].y;
                float checker = ((static_cast<int>(u * 12.0f) + static_cast<int>(v * 12.0f)) & 1)
                                    ? 0.90f : 0.35f;
                regs[inst.dst_reg] = {0.25f + 0.65f * u, checker * 0.75f, 0.35f + 0.65f * v, 1.0f};
                break;
            }
            case ir::OpCode::BDBFetchDDGPatch:
                regs[inst.dst_reg] = {1.0f, 1.0f, 1.0f, 1.0f};
                break;
            case ir::OpCode::StoreOutput:
                output = regs[inst.src0];
                break;
            case ir::OpCode::Return:
                return output;
            default:
                break;
        }
    }
    return output;
}

void ReferenceBackend::register_render_target(ResourceHandle handle, uint32_t width, uint32_t height,
                                              PixelFormat format) {
    RenderTarget2D rt;
    rt.width = width;
    rt.height = height;
    rt.format = format;
    rt.pixels.resize(static_cast<size_t>(width) * height);
    rt.depth.assign(static_cast<size_t>(width) * height, 1e30f);
    render_targets_[handle] = std::move(rt);
}

void ReferenceBackend::register_pipeline(const PipelineState& pso) {
    pipelines_[pso.handle()] = deserialize_ir(pso.desc().vertex_or_primary_ir);
}

void ReferenceBackend::register_scene_mesh(ResourceHandle handle, scene::HalfEdgeMesh mesh) {
    meshes_[handle] = std::move(mesh);
    bvhs_[handle].build(meshes_[handle]);
}

void ReferenceBackend::submit(QueueType, std::span<const CommandList* const> lists, uint64_t) {
    for (const auto* cmd : lists) {
        if (cmd) execute_command_list(*cmd);
    }
}

void ReferenceBackend::rasterize_bound_mesh(RenderTarget2D& rt, const ir::FunctionIR* frag_fn) {
    auto mesh_it = meshes_.find(bound_mesh_);
    if (mesh_it == meshes_.end()) return;
    const auto& mesh = mesh_it->second;

    const scene::Vec3 light_dir = scene::normalize({0.6f, 0.8f, 0.7f});
    const scene::Vec3 view_pos = camera_.position;

    uint32_t tri_count = static_cast<uint32_t>(mesh.indices.size() / 3);
    for (uint32_t t = 0; t < tri_count; ++t) {
        const auto& v0 = mesh.vertices[mesh.indices[t * 3 + 0]];
        const auto& v1 = mesh.vertices[mesh.indices[t * 3 + 1]];
        const auto& v2 = mesh.vertices[mesh.indices[t * 3 + 2]];

        float x0, y0, z0, x1, y1, z1, x2, y2, z2;
        if (!camera_.project_to_screen(v0.position, rt.width, rt.height, x0, y0, z0) ||
            !camera_.project_to_screen(v1.position, rt.width, rt.height, x1, y1, z1) ||
            !camera_.project_to_screen(v2.position, rt.width, rt.height, x2, y2, z2)) {
            continue;
        }

        float area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if (area >= 0.0f) continue;

        int min_x = std::max(0, static_cast<int>(std::floor(std::min({x0, x1, x2}))));
        int max_x = std::min(static_cast<int>(rt.width) - 1, static_cast<int>(std::ceil(std::max({x0, x1, x2}))));
        int min_y = std::max(0, static_cast<int>(std::floor(std::min({y0, y1, y2}))));
        int max_y = std::min(static_cast<int>(rt.height) - 1, static_cast<int>(std::ceil(std::max({y0, y1, y2}))));

        for (int py = min_y; py <= max_y; ++py) {
            for (int px = min_x; px <= max_x; ++px) {
                float sx = static_cast<float>(px) + 0.5f;
                float sy = static_cast<float>(py) + 0.5f;

                float w0 = ((x1 - sx) * (y2 - sy) - (y1 - sy) * (x2 - sx)) / area;
                float w1 = ((x2 - sx) * (y0 - sy) - (y2 - sy) * (x0 - sx)) / area;
                float w2 = 1.0f - w0 - w1;
                if (w0 < 0.0f || w1 < 0.0f || w2 < 0.0f) continue;

                float depth = w0 * z0 + w1 * z1 + w2 * z2;
                size_t pix_idx = static_cast<size_t>(py) * rt.width + px;
                if (depth >= rt.depth[pix_idx]) continue;
                rt.depth[pix_idx] = depth;

                ShaderContext ctx;
                ctx.world_pos = v0.position * w0 + v1.position * w1 + v2.position * w2;
                ctx.normal = scene::normalize(v0.normal * w0 + v1.normal * w1 + v2.normal * w2);
                ctx.uv = {v0.uv.x * w0 + v1.uv.x * w1 + v2.uv.x * w2,
                          v0.uv.y * w0 + v1.uv.y * w1 + v2.uv.y * w2};
                ctx.mean_curvature = v0.mean_curvature_normal * w0 +
                                     v1.mean_curvature_normal * w1 +
                                     v2.mean_curvature_normal * w2;
                ctx.gaussian_curvature = v0.gaussian_curvature * w0 +
                                         v1.gaussian_curvature * w1 +
                                         v2.gaussian_curvature * w2;

                Vec4f base_col{0.7f, 0.7f, 0.7f, 1.0f};
                if (frag_fn) {
                    std::array<Vec4f, 3> inputs = {
                        Vec4f{ctx.uv.x, ctx.uv.y, 0.0f, 1.0f},
                        Vec4f{ctx.normal.x, ctx.normal.y, ctx.normal.z, 1.0f},
                        Vec4f{1.0f, 0.0f, 0.0f, 1.0f}
                    };
                    base_col = vm_.execute(*frag_fn, inputs, &ctx);
                }

                float ndotl = std::max(0.0f, scene::dot(ctx.normal, light_dir));
                scene::Vec3 view_dir = scene::normalize(view_pos - ctx.world_pos);
                scene::Vec3 half_vec = scene::normalize(light_dir + view_dir);
                float spec = std::pow(std::max(0.0f, scene::dot(ctx.normal, half_vec)), 32.0f) * 0.45f;
                float ambient = 0.14f;

                rt.pixels[pix_idx] = {
                    base_col.x * (ambient + ndotl) + spec,
                    base_col.y * (ambient + ndotl) + spec,
                    base_col.z * (ambient + ndotl) + spec,
                    1.0f
                };
            }
        }
    }
}

void ReferenceBackend::raytrace_scene(RenderTarget2D& rt, ResourceHandle tlas_handle,
                                      const ir::FunctionIR* rgen_fn) {
    auto bvh_it = bvhs_.find(tlas_handle);
    if (bvh_it == bvhs_.end()) return;
    const auto& bvh = bvh_it->second;

    const scene::Vec3 light_pos{2.2f, 2.8f, 2.5f};
    const float aspect = static_cast<float>(rt.width) / static_cast<float>(rt.height);

    for (uint32_t y = 0; y < rt.height; ++y) {
        for (uint32_t x = 0; x < rt.width; ++x) {
            float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(rt.width);
            float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(rt.height);

            auto ray = camera_.generate_ray(u, v, aspect);
            auto hit = bvh.trace(ray.origin, ray.direction);
            size_t idx = static_cast<size_t>(y) * rt.width + x;

            if (!hit.hit) continue;

            ShaderContext ctx;
            ctx.world_pos = hit.position;
            ctx.normal = hit.normal;
            ctx.uv = {hit.u, hit.v};
            ctx.mean_curvature = hit.mean_curvature;
            ctx.gaussian_curvature = hit.gaussian_curvature;
            ctx.tlas = &bvh;

            Vec4f base_col{0.8f, 0.5f, 0.2f, 1.0f};
            if (rgen_fn) {
                std::array<Vec4f, 3> inputs = {
                    Vec4f{u, v, 0.0f, 1.0f},
                    Vec4f{hit.normal.x, hit.normal.y, hit.normal.z, 1.0f},
                    Vec4f{1.0f, 0.0f, 0.0f, 1.0f}
                };
                base_col = vm_.execute(*rgen_fn, inputs, &ctx);
            }

            scene::Vec3 to_light = light_pos - hit.position;
            float dist_to_light = scene::length(to_light);
            scene::Vec3 light_dir = to_light / dist_to_light;
            auto shadow_hit = bvh.trace(hit.position + hit.normal * 1e-3f, light_dir, 1e-3f, dist_to_light);
            float shadow = shadow_hit.hit ? 0.2f : 1.0f;

            scene::Vec3 refl_dir = ray.direction - hit.normal * (2.0f * scene::dot(ray.direction, hit.normal));
            auto refl_hit = bvh.trace(hit.position + hit.normal * 1e-3f, scene::normalize(refl_dir));
            Vec4f refl_col = refl_hit.hit ? Vec4f{0.35f, 0.45f, 0.65f, 1.0f} : Vec4f{0.08f, 0.12f, 0.22f, 1.0f};

            float ndotl = std::max(0.0f, scene::dot(hit.normal, light_dir)) * shadow;
            float fresnel = 0.08f + 0.35f * std::pow(1.0f - std::max(0.0f, scene::dot(hit.normal, ray.direction * -1.0f)), 3.0f);

            rt.pixels[idx] = {
                base_col.x * (0.15f + ndotl) + refl_col.x * fresnel,
                base_col.y * (0.15f + ndotl) + refl_col.y * fresnel,
                base_col.z * (0.15f + ndotl) + refl_col.z * fresnel,
                1.0f
            };
        }
    }
}

void ReferenceBackend::execute_command_list(const CommandList& cmd) {
    for (const auto& pkt : cmd.commands()) {
        switch (pkt.op) {
            case CmdPacketOp::BeginRenderPass: {
                active_color_target_ = pkt.arg0;
                auto it = render_targets_.find(active_color_target_);
                if (it != render_targets_.end()) {
                    float r = std::bit_cast<float>(static_cast<uint32_t>(pkt.arg2 >> 32));
                    float g = std::bit_cast<float>(static_cast<uint32_t>(pkt.arg2 & 0xFFFFFFFFu));
                    float b = std::bit_cast<float>(pkt.param0);
                    float a = std::bit_cast<float>(pkt.param1);
                    std::fill(it->second.pixels.begin(), it->second.pixels.end(), Vec4f{r, g, b, a});
                    std::fill(it->second.depth.begin(), it->second.depth.end(), 1e30f);
                }
                break;
            }
            case CmdPacketOp::SetPipeline:
                active_pipeline_ = pkt.arg0;
                break;
            case CmdPacketOp::BindDescriptorSet:
                if (pkt.param0 == 0) bound_mesh_ = pkt.arg0;
                break;
            case CmdPacketOp::DrawIndexed: {
                auto rt_it = render_targets_.find(active_color_target_);
                auto pso_it = pipelines_.find(active_pipeline_);
                if (rt_it != render_targets_.end()) {
                    const ir::FunctionIR* fn = (pso_it != pipelines_.end() && !pso_it->second.functions.empty())
                                                   ? &pso_it->second.functions[0] : nullptr;
                    rasterize_bound_mesh(rt_it->second, fn);
                }
                break;
            }
            case CmdPacketOp::DispatchRays: {
                auto rt_it = render_targets_.find(active_color_target_);
                auto pso_it = pipelines_.find(active_pipeline_);
                if (rt_it != render_targets_.end()) {
                    const ir::FunctionIR* fn = (pso_it != pipelines_.end() && !pso_it->second.functions.empty())
                                                   ? &pso_it->second.functions[0] : nullptr;
                    raytrace_scene(rt_it->second, pkt.arg0, fn);
                }
                break;
            }
            case CmdPacketOp::EndRenderPass:
                active_color_target_ = INVALID_HANDLE;
                break;
            default:
                break;
        }
    }
}

const RenderTarget2D* ReferenceBackend::get_render_target(ResourceHandle handle) const {
    auto it = render_targets_.find(handle);
    return it != render_targets_.end() ? &it->second : nullptr;
}

bool ReferenceBackend::save_ppm(ResourceHandle color_target, const std::string& filepath) const {
    const auto* rt = get_render_target(color_target);
    if (!rt) return false;

    std::ofstream out(filepath, std::ios::binary);
    if (!out) return false;

    out << "P6\n" << rt->width << " " << rt->height << "\n255\n";
    for (const auto& px : rt->pixels) {
        auto to_u8 = [](float c) -> uint8_t {
            float clamped = std::clamp(c, 0.0f, 1.0f);
            return static_cast<uint8_t>(clamped * 255.0f + 0.5f);
        };
        uint8_t rgb[3] = {to_u8(px.x), to_u8(px.y), to_u8(px.z)};
        out.write(reinterpret_cast<const char*>(rgb), 3);
    }
    return true;
}

} // namespace bwgf::ref
