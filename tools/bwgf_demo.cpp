#include "bwgf/bwgf.hpp"
#include "bwgf/bwgf_ref_backend.hpp"
#include "bwgf/bwgf_scene3d.hpp"
#include "bwgf/bwgsl_compiler.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>

int main(int argc, char** argv) {
    std::ifstream in("shaders/ddg_surface.bwgsl");
    if (!in) {
        std::cerr << "Could not open shaders/ddg_surface.bwgsl\n";
        return 1;
    }
    std::ostringstream ss;
    ss << in.rdbuf();

    bwgf::compiler::Compiler compiler;
    auto bytecode = compiler.compile(ss.str()).serialize();

    bwgf::Device device;
    auto backend = std::make_shared<bwgf::ref::ReferenceBackend>();
    device.attach_backend(backend);

    std::string bdb_path = (argc >= 2) ? argv[1] : "";
    std::string out_prefix = (argc >= 3) ? argv[2] : "build/render_3d";

    bwgf::scene::HalfEdgeMesh mesh = bdb_path.empty()
        ? bwgf::scene::HalfEdgeMesh::create_displaced_icosphere(3, 0.16f)
        : bwgf::scene::HalfEdgeMesh::load_bdb(bdb_path);

    uint32_t tri_count = static_cast<uint32_t>(mesh.indices.size() / 3);
    std::cout << "[BWGF 3D] Loaded Half-Edge Mesh"
              << (bdb_path.empty() ? " (Procedural Icosphere)" : (" from " + bdb_path))
              << ": " << mesh.vertices.size() << " vertices, "
              << mesh.halfedges.size() << " half-edges, "
              << tri_count << " triangles\n";

    auto mesh_handle = device.create_ddg_mesh({
        static_cast<uint32_t>(mesh.vertices.size()),
        static_cast<uint32_t>(mesh.halfedges.size()),
        tri_count,
        true, bdb_path.empty() ? "DisplacedIcosphere3D" : bdb_path
    });
    backend->register_scene_mesh(mesh_handle, std::move(mesh));

    auto rt_raster = device.create_texture({640, 480, 1, 1, bwgf::PixelFormat::RGBA8_UNORM,
                                            bwgf::ResourceState::RenderTarget, "RasterRT"});
    auto rt_raytrace = device.create_texture({640, 480, 1, 1, bwgf::PixelFormat::RGBA8_UNORM,
                                              bwgf::ResourceState::RenderTarget, "RayTraceRT"});
    backend->register_render_target(rt_raster, 640, 480);
    backend->register_render_target(rt_raytrace, 640, 480);

    bwgf::PipelineDesc pso_desc;
    pso_desc.kind = bwgf::PipelineKind::DDG;
    pso_desc.vertex_or_primary_ir = bytecode;
    auto pso = device.create_pipeline(pso_desc);
    backend->register_pipeline(*pso);

    auto cmd_raster = device.create_command_list(bwgf::QueueType::Graphics);
    cmd_raster->begin_render_pass(rt_raster, bwgf::INVALID_HANDLE, 0.04f, 0.05f, 0.09f, 1.0f);
    cmd_raster->set_pipeline(*pso);
    cmd_raster->bind_resource(0, mesh_handle);
    cmd_raster->draw_indexed(tri_count * 3);
    cmd_raster->end_render_pass();
    cmd_raster->close();

    auto cmd_rt = device.create_command_list(bwgf::QueueType::RayTrace);
    cmd_rt->begin_render_pass(rt_raytrace, bwgf::INVALID_HANDLE, 0.04f, 0.05f, 0.09f, 1.0f);
    cmd_rt->set_pipeline(*pso);
    cmd_rt->dispatch_rays(mesh_handle, 640, 480, 1);
    cmd_rt->end_render_pass();
    cmd_rt->close();

    const bwgf::CommandList* lists[] = {cmd_raster.get(), cmd_rt.get()};
    uint64_t fence = device.submit(bwgf::QueueType::Graphics, lists);
    device.wait_idle();

    backend->save_ppm(rt_raster, out_prefix + "_raster.ppm");
    backend->save_ppm(rt_raytrace, out_prefix + "_raytrace.ppm");
    std::cout << "[BWGF Demo] Fence #" << fence << " complete -> "
              << out_prefix << "_raster.ppm & " << out_prefix << "_raytrace.ppm\n";
    return 0;
}
