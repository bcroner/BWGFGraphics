#include "bwgf/bwgf_igdc.hpp"
#include "bwgf/bwgf_ref_backend.hpp"
#include "bwgf/bwgsl_compiler.hpp"
#include "test.hpp"
#include <algorithm>
#include <cstring>
#include <fstream>
#include <iterator>
#include <utility>

using namespace bwgf;
using scene::HalfEdgeMesh;
using scene::Vec3;

namespace {

std::vector<uint8_t> compile(const std::string& src) { return compiler::Compiler().compile(src).serialize(); }

std::string shader_file(const std::string& name) {
    std::ifstream in(std::string(BWGF_SHADER_DIR) + "/" + name);
    CHECK(in.good());
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

template <typename T>
std::span<const uint8_t> bytes_of(const std::vector<T>& v) {
    return {reinterpret_cast<const uint8_t*>(v.data()), v.size() * sizeof(T)};
}

struct Rig {
    Device device;
    std::shared_ptr<ref::ReferenceBackend> backend = std::make_shared<ref::ReferenceBackend>();
    Rig() { device.attach_backend(backend); }

    ResourceHandle mesh(HalfEdgeMesh m) {
        const auto h = device.create_ddg_mesh({static_cast<uint32_t>(m.vertices.size()), static_cast<uint32_t>(m.halfedges.size()),
                                               static_cast<uint32_t>(m.indices.size() / 3), false, "mesh"});
        backend->register_scene_mesh(h, std::move(m));
        return h;
    }
    ResourceHandle target(uint32_t w, uint32_t h) {
        return device.create_texture({w, h, 1, 1, PixelFormat::RGBA8_UNORM, ResourceState::RenderTarget, "rt"});
    }
    ResourceHandle buffer(uint64_t size) { return device.create_buffer({size, 16, ResourceState::UnorderedAccess, false, "buf"}); }
    std::shared_ptr<PipelineState> pipeline(const std::string& src, PipelineKind kind = PipelineKind::Graphics) {
        PipelineDesc d;
        d.kind = kind;
        d.vertex_or_primary_ir = compile(src);
        return device.create_pipeline(d);
    }
    void run(CommandList& cmd) {
        cmd.close();
        const CommandList* lists[] = {&cmd};
        device.submit(cmd.queue_type(), lists);
    }
    const ref::RenderTarget2D& draw(ResourceHandle m, const std::string& src, uint32_t w = 64, uint32_t h = 64) {
        const auto rt = target(w, h);
        const auto pso = pipeline(src);
        CommandList cmd(QueueType::Graphics);
        cmd.begin_render_pass(rt, INVALID_HANDLE, 0, 0, 0, 0);
        cmd.set_pipeline(*pso);
        cmd.bind_resource(0, m);
        cmd.draw_indexed(static_cast<uint32_t>(backend->get_mesh(m)->indices.size()));
        cmd.end_render_pass();
        run(cmd);
        return *backend->get_render_target(rt);
    }
    const ref::RenderTarget2D& trace(ResourceHandle m, const std::string& src, uint32_t w = 64, uint32_t h = 64) {
        const auto rt = target(w, h);
        const auto pso = pipeline(src, PipelineKind::RayTrace);
        CommandList cmd(QueueType::RayTrace);
        cmd.begin_render_pass(rt, INVALID_HANDLE, 0, 0, 0, 0);
        cmd.set_pipeline(*pso);
        cmd.dispatch_rays(m, w, h);
        cmd.end_render_pass();
        run(cmd);
        return *backend->get_render_target(rt);
    }
};

// A rectangle facing +z with uv from (0, 0) at the lower left.
HalfEdgeMesh quad(float half = 1.0f, float z0 = 0.0f, float z1 = 0.0f) {
    HalfEdgeMesh m;
    const Vec3 p[] = {{-half, -half, z0}, {half, -half, z0}, {half, half, z1}, {-half, half, z1}};
    const scene::Vec2 uv[] = {{0, 0}, {1, 0}, {1, 1}, {0, 1}};
    const uint32_t idx[] = {0, 1, 2, 0, 2, 3};
    m.build_from_triangles(p, uv, idx);
    return m;
}

const ref::Vec4f& at(const ref::RenderTarget2D& rt, uint32_t x, uint32_t y) { return rt.pixels[size_t{y} * rt.width + x]; }

} // namespace

TEST(raster_and_ray_tracing_see_the_same_surface) {
    // Curvature, uv, normal and position must agree at every pixel both paths cover.
    Rig rig;
    const auto m = rig.mesh(HalfEdgeMesh::create_displaced_icosphere(3));
    struct Probe { const char* expr; float eps; };
    for (const Probe probe : {Probe{"vec4(v.position, 1)", 4e-3f}, Probe{"vec4(v.uv, 0, 1)", 4e-3f}, Probe{"vec4(v.normal, 1)", 2e-2f},
                              Probe{"vec4(vec3(ddg_gaussian_curvature(v)), 1)", 0.3f}}) {
        const std::string e = probe.expr;
        const auto& raster = rig.draw(m, "@fragment fn f(v: ddg_vertex) -> vec4 { return " + e + "; }", 96, 96);
        const auto& traced = rig.trace(m,
            "@raygen fn g(s: accel_struct, r: ray_desc) -> vec4 { var p = ray_payload(); trace_ray(s, r, p); return p.color; }"
            "@closesthit fn h(p: ray_payload, v: ddg_vertex) -> ray_payload { var o = p; o.color = " + e + "; return o; }", 96, 96);
        size_t both = 0, one = 0, off = 0;
        for (size_t i = 0; i < raster.pixels.size(); ++i) {
            const auto &a = raster.pixels[i], &b = traced.pixels[i];
            if (a.w != b.w) { ++one; continue; }
            if (a.w == 0) continue;
            ++both;
            off += std::max({std::abs(a.x - b.x), std::abs(a.y - b.y), std::abs(a.z - b.z)}) > probe.eps;
        }
        CHECK(both > 2000);
        CHECK(one < 12);  // silhouettes may round differently
        CHECK(off < 12);  // as may creases where a neighbouring triangle wins
    }
}

TEST(interpolation_is_perspective_correct) {
    // A floor receding from the camera: at each pixel the uv must match the exact ray hit.
    Rig rig;
    scene::Camera cam;
    cam.position = {0, 0, 3};
    rig.backend->set_camera(cam);
    const auto m = rig.mesh(quad(1.0f, 1.5f, -4.0f));
    const auto& uv = rig.draw(m, "@fragment fn f(uv: vec2) -> vec4 { return vec4(uv, 0, 1); }");
    int covered = 0;
    for (uint32_t y = 0; y < 64; ++y) {
        for (uint32_t x = 0; x < 64; ++x) {
            if (at(uv, x, y).w == 0) continue;
            ++covered;
            const auto ray = cam.generate_ray((float(x) + 0.5f) / 64, (float(y) + 0.5f) / 64, 1);
            // Plane through y = -1, z = 1.5 and y = 1, z = -4.
            const float t = (0.25f / 2.75f * 0 - (cam.position.y * 2.75f + cam.position.z + 1.25f)) /
                            (ray.direction.y * 2.75f + ray.direction.z);
            const Vec3 p = ray.origin + ray.direction * t;
            CHECK_NEAR(at(uv, x, y).x, (p.x + 1) / 2, 1e-3);
            CHECK_NEAR(at(uv, x, y).y, (p.y + 1) / 2, 1e-3);
        }
    }
    CHECK(covered > 500);
}

TEST(triangles_crossing_the_near_plane_are_clipped) {
    Rig rig;
    scene::Camera cam;
    cam.position = {0, 0.5f, 0};
    cam.target = {0, 0.5f, -1};
    rig.backend->set_camera(cam);
    HalfEdgeMesh floor; // passes under and behind the camera
    const Vec3 p[] = {{-9, 0, 9}, {9, 0, 9}, {9, 0, -9}, {-9, 0, -9}};
    const uint32_t idx[] = {0, 1, 2, 0, 2, 3};
    floor.build_from_triangles(p, {}, idx);
    const auto& rt = rig.draw(rig.mesh(std::move(floor)), "@fragment fn f() -> vec4 { return vec4(1); }");
    CHECK(at(rt, 32, 63).w == 1); // the floor at the camera's feet
    CHECK(at(rt, 32, 40).w == 1);
    CHECK(at(rt, 32, 10).w == 0); // sky
}

TEST(depth_order_culling_and_ranges) {
    Rig rig;
    HalfEdgeMesh two;
    const Vec3 p[] = {{-1, -1, 0}, {1, -1, 0}, {0, 1, 0}, {-1, -1, 0.5f}, {1, -1, 0.5f}, {0, 1, 0.5f}};
    const uint32_t idx[] = {3, 4, 5, 0, 1, 2}; // the nearer triangle first
    two.build_from_triangles(p, {}, idx);
    const auto m = rig.mesh(std::move(two));
    const std::string src = "@fragment fn f(face: ddg_face) -> vec4 { return vec4(f32(face.index), 0, 0, 1); }";
    CHECK_NEAR(at(rig.draw(m, src), 32, 32).x, 0, 0);

    auto render = [&](bool depth, bool cull, uint32_t first, uint32_t count, Vec3 eye) {
        scene::Camera cam;
        cam.position = eye;
        rig.backend->set_camera(cam);
        PipelineDesc d;
        d.vertex_or_primary_ir = compile(src);
        d.enable_depth_test = depth;
        d.cull_backfaces = cull;
        const auto pso = rig.device.create_pipeline(d);
        const auto rt = rig.target(64, 64);
        CommandList cmd(QueueType::Graphics);
        cmd.begin_render_pass(rt, INVALID_HANDLE, 0, 0, 0, 0);
        cmd.set_pipeline(*pso);
        cmd.bind_resource(0, m);
        cmd.draw_indexed(count, 1, first);
        cmd.end_render_pass();
        rig.run(cmd);
        return at(*rig.backend->get_render_target(rt), 32, 32);
    };
    CHECK_NEAR(render(false, true, 0, 6, {0, 0, 3}).x, 1, 0); // no depth test: the last one drawn wins
    CHECK_NEAR(render(true, true, 3, 3, {0, 0, 3}).x, 1, 0);  // only the second triangle
    CHECK_NEAR(render(true, true, 0, 6, {0, 0, -3}).w, 0, 0); // seen from behind
    CHECK_NEAR(render(true, false, 0, 6, {0, 0, -3}).x, 1, 0);
    CHECK_THROWS(render(true, true, 3, 6, {0, 0, 3}), "past the end of the mesh");
}

TEST(vertex_shader_varyings_and_instances) {
    Rig rig;
    const auto m = rig.mesh(quad(0.4f));
    const auto rt = rig.target(64, 64);
    const auto pso = rig.pipeline(R"(
        struct V { clip: vec4; tint: vec2; id: u32; };
        @vertex fn vs(v: ddg_vertex) -> V {
            let shift = f32(instance_id()) - 0.5;
            return V(vec4(v.position.xy + vec2(shift, 0), 0.5, 1.0), v.uv, instance_id() + push_u32(0));
        }
        @fragment fn fs(in: V, pixel: vec2) -> vec4 { return vec4(in.tint, f32(in.id), pixel.x); }
    )");
    CommandList cmd(QueueType::Graphics);
    cmd.begin_render_pass(rt, INVALID_HANDLE, 0, 0, 0, 0);
    cmd.set_pipeline(*pso);
    cmd.bind_resource(0, m);
    const uint32_t constants[] = {5};
    cmd.set_push_constants(constants);
    cmd.draw_indexed(6, 2);
    cmd.end_render_pass();
    rig.run(cmd);
    const auto& out = *rig.backend->get_render_target(rt);
    CHECK_NEAR(at(out, 16, 32).z, 5, 0);
    CHECK_NEAR(at(out, 48, 32).z, 6, 0);
    CHECK_NEAR(at(out, 48, 32).w, 48.5, 0);
    CHECK_NEAR(at(out, 16, 32).x, 0.5, 0.05);
    CHECK_NEAR(at(out, 32, 32).w, 0, 0); // the gap between them
}

TEST(separate_vertex_and_fragment_modules) {
    Rig rig;
    PipelineDesc d;
    d.vertex_or_primary_ir = compile("@vertex fn vs(v: ddg_vertex) -> vec4 { return vec4(v.position, 1); }");
    d.fragment_or_secondary_ir = compile("@fragment fn fs() -> vec3 { return vec3(0.25); }");
    const auto pso = rig.device.create_pipeline(d);
    const auto rt = rig.target(8, 8), depth = rig.device.create_texture({8, 8, 1, 1, PixelFormat::D32_FLOAT, ResourceState::DepthStencil, "d"});
    CommandList cmd(QueueType::Graphics);
    cmd.begin_render_pass(rt, depth);
    cmd.set_pipeline(*pso);
    cmd.bind_resource(0, rig.mesh(quad(2.0f, 0.25f, 0.25f)));
    cmd.draw_indexed(6);
    cmd.end_render_pass();
    rig.run(cmd);
    CHECK_NEAR(at(*rig.backend->get_render_target(rt), 4, 4).y, 0.25, 0);
    CHECK_NEAR(rig.backend->get_render_target(depth)->depth[36], 0.25, 1e-6);
}

TEST(textures_are_sampled_and_streamed) {
    Rig rig;
    const uint32_t texels[] = {0xFF0000FF, 0xFF00FF00, 0xFFFF0000, 0xFFFFFFFF}; // red, green / blue, white
    const auto tex = rig.device.create_texture({2, 2, 1, 1, PixelFormat::BDB1_IGDC, ResourceState::CopyDest, "t"});
    const auto m = rig.mesh(quad());
    auto sample = [&](const std::string& uv) {
        const auto rt = rig.target(16, 16);
        const auto pso = rig.pipeline("@fragment fn f(v: ddg_vertex) -> vec4 { return bdb_decode_texel(v.tex_handle, " + uv + "); }");
        CommandList cmd(QueueType::Graphics);
        cmd.begin_render_pass(rt, INVALID_HANDLE);
        cmd.set_pipeline(*pso);
        cmd.bind_resource(0, m);
        cmd.bind_resource(1, tex);
        cmd.draw_indexed(6);
        cmd.end_render_pass();
        rig.run(cmd);
        return at(*rig.backend->get_render_target(rt), 8, 8);
    };
    // The BWGFGPU layout: one texel per 64-bit word, run-length coded.
    const auto stream = igdc::encode_words(std::vector<uint64_t>(std::begin(texels), std::end(texels)));
    rig.backend->map_host_memory(0x20000000, bytes_of(stream));
    for (const auto mode : {BDBStreamMode::PassThroughCompressed, BDBStreamMode::HardwareDecompress}) {
        const std::vector<uint8_t> blank(16, 0);
        rig.backend->register_texture(tex, 2, 2, blank);
        BriansDBDMADescriptor dma;
        dma.host_src_phys_addr = 0x20000000;
        dma.compressed_size_bytes = stream.size() * 8;
        dma.mode = mode;
        dma.dst_resource = tex;
        CommandList copy(QueueType::DMACopy);
        copy.enqueue_bdb_dma(dma);
        rig.run(copy);
        CHECK_NEAR(sample("vec2(0.25, 0.25)").x, 1, 1e-6);
        CHECK_NEAR(sample("vec2(0.25, 0.25)").y, 0, 1e-6);
        CHECK_NEAR(sample("vec2(0.75, 0.25)").y, 1, 1e-6);
        CHECK_NEAR(sample("vec2(1.25, -0.25)").z, 1, 1e-6); // repeats
        CHECK_NEAR(sample("vec2(0.5, 0.25)").x, 0.5, 1e-6); // blends
    }
}

TEST(dma_into_buffers_and_meshes) {
    Rig rig;
    std::vector<uint64_t> words(100, 7);
    words.push_back(9);
    const auto stream = igdc::encode_words(words);
    rig.backend->map_host_memory(0x1000, bytes_of(stream));
    const auto buf = rig.buffer(1024);
    BriansDBDMADescriptor dma;
    dma.host_src_phys_addr = 0x1000;
    dma.compressed_size_bytes = stream.size() * 8;
    dma.uncompressed_size_bytes = words.size() * 8;
    dma.mode = BDBStreamMode::HardwareDecompress;
    dma.dst_resource = buf;
    dma.dst_offset_bytes = 16;
    auto send = [&](const BriansDBDMADescriptor& d) {
        CommandList cmd(QueueType::DMACopy);
        cmd.enqueue_bdb_dma(d);
        rig.run(cmd);
    };
    send(dma);
    uint64_t got = 0;
    std::memcpy(&got, rig.backend->read_buffer(buf).data() + 16 + 800, 8);
    CHECK(got == 9);
    auto bad = dma;
    bad.host_src_phys_addr = 0x9000;
    CHECK_THROWS(send(bad), "not mapped");
    bad = dma;
    bad.dst_offset_bytes = 1000;
    CHECK_THROWS(send(bad), "past");
    bad = dma;
    bad.uncompressed_size_bytes = 640;
    CHECK_THROWS(send(bad), "uncompressed_size_bytes");
    bad = dma;
    bad.igdc_magic = 0;
    CHECK_THROWS(send(bad), "magic");

    const auto file = HalfEdgeMesh::create_displaced_icosphere(1).to_bdb_bytes();
    rig.backend->map_host_memory(0x100000, file);
    const auto m = rig.device.create_ddg_mesh({42, 240, 80, true, "streamed"});
    BriansDBDMADescriptor mesh_dma;
    mesh_dma.host_src_phys_addr = 0x100000;
    mesh_dma.compressed_size_bytes = file.size();
    mesh_dma.dst_resource = m;
    send(mesh_dma);
    CHECK(rig.backend->get_mesh(m)->vertices.size() == 42);
}

TEST(compute_writes_buffers) {
    Rig rig;
    const auto buf = rig.buffer(16 * 16 * 24);
    const auto pso = rig.pipeline(shader_file("fill_gradient.bwgsl"), PipelineKind::Compute);
    CommandList cmd(QueueType::Compute);
    cmd.set_pipeline(*pso);
    cmd.bind_resource(0, buf);
    const uint32_t width[] = {24};
    cmd.set_push_constants(width);
    cmd.dispatch(3, 2, 1); // 24 x 16
    rig.run(cmd);
    const auto* f = reinterpret_cast<const float*>(rig.backend->read_buffer(buf).data());
    CHECK_NEAR(f[(9 * 24 + 21) * 4 + 0], 21, 0);
    CHECK_NEAR(f[(9 * 24 + 21) * 4 + 1], 9, 0);
    CHECK_NEAR(f[(15 * 24 + 23) * 4 + 3], 1, 0);

    CommandList over(QueueType::Compute);
    over.set_pipeline(*pso);
    over.bind_resource(0, buf);
    over.set_push_constants(width);
    over.dispatch(3, 3, 1);
    CHECK_THROWS(rig.run(over), "past the end of slot 0");
}

TEST(ddg_dispatch_evaluates_every_vertex) {
    Rig rig;
    const auto m = rig.mesh(HalfEdgeMesh::create_displaced_icosphere(2, 0.0f));
    const auto n = static_cast<uint32_t>(rig.backend->get_mesh(m)->vertices.size());
    const auto buf = rig.buffer(16 * n);
    const auto pso = rig.pipeline(
        "@ddg_eval fn f(v: ddg_vertex, he: ddg_halfedge, mesh: u32) -> vec4 {"
        "  let face = bdb_fetch_ddg_patch(mesh, v.patch_id);"
        "  let other = ddg_fetch_vertex(mesh, he.target);"
        "  return vec4(ddg_gaussian_curvature(v) * v.dual_area, length(ddg_mean_curvature(v, he)),"
        "              distance(v.position + he.vector, other.position), face.area); }", PipelineKind::DDG);
    CommandList cmd(QueueType::Compute);
    cmd.set_pipeline(*pso);
    cmd.bind_resource(2, buf);
    cmd.dispatch_ddg(m, n);
    rig.run(cmd);
    const auto* f = reinterpret_cast<const float*>(rig.backend->read_buffer(buf).data());
    double sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        sum += f[i * 4];
        CHECK_NEAR(f[i * 4 + 1], 1.0 / 0.85, 0.02);
        CHECK_NEAR(f[i * 4 + 2], 0, 1e-6);
        CHECK(f[i * 4 + 3] > 0);
    }
    CHECK_NEAR(sum, 12.566, 1e-2);
}

TEST(heat_flow_conserves_heat_and_spreads) {
    Rig rig;
    const auto m = rig.mesh(HalfEdgeMesh::create_displaced_icosphere(2, 0.0f));
    const auto& mesh = *rig.backend->get_mesh(m);
    const size_t n = mesh.vertices.size();
    std::vector<float> start(n * 4, 0.0f);
    start[0] = 1.0f;
    ResourceHandle now = rig.buffer(n * 16), next = rig.buffer(n * 16);
    rig.backend->write_buffer(now, bytes_of(start));
    const auto pso = rig.pipeline(shader_file("heat_step.bwgsl"), PipelineKind::DDG);
    auto total = [&](ResourceHandle h) {
        const auto* f = reinterpret_cast<const float*>(rig.backend->read_buffer(h).data());
        double s = 0;
        for (size_t i = 0; i < n; ++i) s += double{f[i * 4]} * mesh.vertices[i].dual_area;
        return s;
    };
    const double before = total(now);
    for (int step = 0; step < 400; ++step) {
        CommandList cmd(QueueType::Compute);
        cmd.set_pipeline(*pso);
        cmd.bind_resource(3, now);
        cmd.bind_resource(2, next);
        const uint32_t dt[] = {std::bit_cast<uint32_t>(0.004f)};
        cmd.set_push_constants(dt);
        cmd.dispatch_ddg(m, 0);
        rig.run(cmd);
        std::swap(now, next);
    }
    CHECK_NEAR(total(now), before, before * 1e-3);
    const auto* f = reinterpret_cast<const float*>(rig.backend->read_buffer(now).data());
    double mean = before / (4 * 3.14159 * 0.85 * 0.85);
    CHECK_NEAR(f[0], mean, mean); // the spike has decayed toward the average
    CHECK(f[4 * 100] > 0);
}

TEST(ray_tracing_stages_recurse) {
    Rig rig;
    const auto m = rig.mesh(HalfEdgeMesh::create_displaced_icosphere(2, 0.0f));
    const std::string common = "@raygen fn g(s: accel_struct, r: ray_desc) -> vec4 { var p = ray_payload(); trace_ray(s, r, p); return p.color; }"
                               "@miss fn m(p: ray_payload) -> ray_payload { var o = p; o.color = vec4(0, 1, 0, 1); return o; }";
    const auto& flat = rig.trace(m, common + "@closesthit fn h(p: ray_payload) -> ray_payload { var o = p; o.color = vec4(p.t, 0, f32(p.prim_id), 1); return o; }");
    CHECK_NEAR(at(flat, 0, 0).y, 1, 0);
    CHECK_NEAR(at(flat, 32, 32).x, std::sqrt(0.4 * 0.4 + 2.6 * 2.6) - 0.85, 0.03);
    // Every hit fires another ray at the surface; the depth limit must end it with the miss shader skipped.
    const auto& deep = rig.trace(m, common + "@closesthit fn h(p: ray_payload, r: ray_desc, s: accel_struct) -> ray_payload {"
                                             " var o = ray_payload(); trace_ray(s, r, o); o.color = vec4(f32(max(o.depth, p.depth)), 0, 0, 1);"
                                             " o.depth = max(o.depth, p.depth); return o; }", 8, 8);
    CHECK_NEAR(at(deep, 4, 4).x, 8, 0);
}

TEST(shipped_shaders_render) {
    Rig rig;
    const auto m = rig.mesh(HalfEdgeMesh::create_displaced_icosphere(3));
    auto lit = [](const ref::RenderTarget2D& rt) {
        size_t n = 0;
        for (const auto& p : rt.pixels) {
            CHECK(std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z));
            n += p.x + p.y + p.z > 0.15f;
        }
        return n;
    };
    CHECK(lit(rig.draw(m, shader_file("ddg_surface.bwgsl"))) > 700);
    CHECK(lit(rig.draw(m, shader_file("lit_mesh.bwgsl"))) > 700);
    CHECK(lit(rig.trace(m, shader_file("ddg_surface.bwgsl"))) > 700);
    CHECK(lit(rig.trace(m, shader_file("mirror_rays.bwgsl"))) > 700);
}

TEST(misuse_is_reported) {
    Rig rig;
    const auto pso = rig.pipeline("@fragment fn f() -> vec4 { return vec4(1); }");
    const auto rt = rig.target(4, 4);

    CommandList dma(QueueType::DMACopy);
    CHECK_THROWS(dma.set_pipeline(*pso), "on this queue type");
    CommandList compute(QueueType::Compute);
    CHECK_THROWS(compute.begin_render_pass(rt, 0), "on this queue type");
    CHECK_THROWS(compute.dispatch(1, 1, 1), "without a pipeline");
    CommandList gfx(QueueType::Graphics);
    CHECK_THROWS(gfx.draw_indexed(3), "outside a render pass");
    CHECK_THROWS(gfx.end_render_pass(), "none is open");
    gfx.begin_render_pass(rt, 0);
    CHECK_THROWS(gfx.close(), "inside a render pass");
    gfx.set_pipeline(*pso);
    gfx.draw_indexed(3);
    gfx.end_render_pass();
    CHECK_THROWS(rig.run(gfx), "no mesh is bound");
    CHECK_THROWS(gfx.draw_indexed(3), "on closed CommandList");
    const CommandList* lists[] = {&gfx};
    CHECK_THROWS(rig.device.submit(QueueType::Compute, lists), "different queue type");
    CHECK(rig.device.completed_fence() == 0); // a failed submission completes nothing

    PipelineDesc junk;
    junk.vertex_or_primary_ir = {'B', 'W', 'G', 'I', 0, 0};
    CHECK_THROWS(rig.device.create_pipeline(junk), "valid compiled BWGI");
    CHECK_THROWS(rig.device.destroy_resource(999), "not live");

    const auto m = rig.mesh(quad());
    CHECK_THROWS(rig.draw(m, "@fragment fn f(ray: ray_desc) -> vec4 { return vec4(1); }"), "'ray: ray_desc' is not available in the fragment stage");
    CHECK_NEAR(at(rig.draw(m, "@fragment fn f(color: vec4) -> vec4 { return 0.5 * color; }"), 32, 32).y, 0.5, 0);
    CHECK_THROWS(rig.trace(m, "@raygen fn f(normal: vec3) -> vec4 { return vec4(1); }"), "'normal: vec3' is not available in the raygen stage");
    CHECK_THROWS(rig.draw(m, "@miss fn f(p: ray_payload) -> ray_payload { return p; }"), "no vertex, fragment or ddg_eval");
    CHECK_THROWS(rig.draw(m, "@fragment fn f() -> vec4 { return buffer_load(9, 0); }"), "no buffer is bound at slot 9");
}

TEST(barriers_check_state) {
    Rig rig;
    const auto buf = rig.buffer(16);
    auto go = [&](ResourceState before, ResourceState after) {
        CommandList cmd(QueueType::Compute);
        const ResourceBarrier b[] = {{buf, before, after}};
        cmd.pipeline_barrier(b);
        rig.run(cmd);
    };
    go(ResourceState::UnorderedAccess, ResourceState::ShaderResource);
    CHECK_THROWS(go(ResourceState::UnorderedAccess, ResourceState::Common), "not in the 'before' state");
    go(ResourceState::ShaderResource, ResourceState::Common);
}

TEST(resource_lifetime) {
    Device device;
    const auto before = device.create_texture({4, 4, 1, 1, PixelFormat::RGBA8_UNORM, ResourceState::RenderTarget, "early"});
    auto backend = std::make_shared<ref::ReferenceBackend>();
    device.attach_backend(backend); // learns about resources that already exist
    CHECK(backend->get_render_target(before) != nullptr);
    device.destroy_resource(before);
    CHECK(backend->get_render_target(before) == nullptr);
}

// The calls BriansGameEngine's Engine/Rendering/BWGFBridge.hpp makes, with its shader.
TEST(brians_game_engine_contract) {
    Device device;
    auto backend = std::make_shared<ref::ReferenceBackend>();
    device.attach_backend(backend);
    PipelineDesc desc;
    desc.kind = PipelineKind::DDG;
    desc.vertex_or_primary_ir = compile(R"(
        @ddg_eval
        fn main(v: ddg_vertex, he: ddg_halfedge, bdb_mesh: u32) -> vec4 {
            let H: vec3 = ddg_mean_curvature(v, he);
            let K: f32 = ddg_gaussian_curvature(v);
            let albedo: vec4 = bdb_decode_texel(bdb_mesh, v.uv);
            return vec4(albedo.xyz * K + H, 1.0);
        }
    )");
    const auto pso = device.create_pipeline(desc);
    backend->register_pipeline(*pso);
    auto mesh = HalfEdgeMesh::create_displaced_icosphere(3, 0.16f);
    const auto tris = static_cast<uint32_t>(mesh.indices.size() / 3);
    const auto handle = device.create_ddg_mesh({static_cast<uint32_t>(mesh.vertices.size()),
                                                static_cast<uint32_t>(mesh.halfedges.size()), tris, true, "DefaultDDGSphere"});
    backend->register_scene_mesh(handle, std::move(mesh));
    const auto rt = device.create_texture({80, 60, 1, 1, PixelFormat::RGBA8_UNORM, ResourceState::RenderTarget, "BWGFViewportRT"});
    backend->register_render_target(rt, 80, 60);
    for (const bool rays : {true, false}) {
        auto cmd = device.create_command_list(rays ? QueueType::RayTrace : QueueType::Graphics);
        cmd->begin_render_pass(rt, INVALID_HANDLE, 0.04f, 0.05f, 0.09f, 1.0f);
        cmd->set_pipeline(*pso);
        if (rays) {
            cmd->dispatch_rays(handle, 80, 60, 1);
        } else {
            cmd->bind_resource(0, handle);
            cmd->draw_indexed(tris * 3);
        }
        cmd->end_render_pass();
        cmd->close();
        const CommandList* lists[] = {cmd.get()};
        device.submit(cmd->queue_type(), lists);
        device.wait_idle();
        const auto* out = backend->get_render_target(rt);
        CHECK(out && out->pixels.size() == 80 * 60);
        CHECK(out->pixels[30 * 80 + 40].x != 0.04f);
        CHECK_NEAR(out->pixels[0].z, 0.09, 1e-6);
    }
}
