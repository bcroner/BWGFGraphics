#include "bwgf/bwgf.hpp"
#include "bwgf/bwgf_ref_backend.hpp"
#include "bwgf/bwgf_scene3d.hpp"
#include "bwgf/bwgsl_compiler.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <utility>

#ifndef BWGF_SHADER_DIR
#define BWGF_SHADER_DIR "shaders"
#endif

namespace {

constexpr uint32_t kWidth = 640, kHeight = 480;

std::vector<uint8_t> compile(const std::string& name) {
    for (const std::string& dir : {std::string("shaders"), std::string(BWGF_SHADER_DIR)}) {
        std::ifstream in(dir + "/" + name);
        if (!in) continue;
        const std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        return bwgf::compiler::Compiler().compile(source).serialize();
    }
    throw std::runtime_error("Could not open shaders/" + name);
}

} // namespace

// bwgf_demo [mesh.bdb | mesh.obj] [output prefix]
// Renders one mesh four ways: the DDG surface shader through the rasterizer and through the
// built-in ray tracer, then the full vertex/fragment and raygen/closesthit/miss pipelines.
int main(int argc, char** argv) try {
    const std::string mesh_path = argc >= 2 ? argv[1] : "";
    const std::string prefix = argc >= 3 ? argv[2] : "render_3d";

    bwgf::Device device;
    auto backend = std::make_shared<bwgf::ref::ReferenceBackend>();
    device.attach_backend(backend);

    bwgf::scene::HalfEdgeMesh mesh = mesh_path.empty()
        ? bwgf::scene::HalfEdgeMesh::create_displaced_icosphere(4, 0.16f)
        : bwgf::scene::HalfEdgeMesh::load(mesh_path);
    const uint32_t tri_count = static_cast<uint32_t>(mesh.indices.size() / 3);
    std::cout << "[BWGF 3D] Loaded Half-Edge Mesh"
              << (mesh_path.empty() ? " (Procedural Icosphere)" : (" from " + mesh_path))
              << ": " << mesh.vertices.size() << " vertices, "
              << mesh.halfedges.size() << " half-edges, " << tri_count << " triangles\n";

    const auto mesh_handle = device.create_ddg_mesh({
        static_cast<uint32_t>(mesh.vertices.size()), static_cast<uint32_t>(mesh.halfedges.size()), tri_count,
        false, mesh_path.empty() ? "DisplacedIcosphere3D" : mesh_path});
    backend->register_scene_mesh(mesh_handle, std::move(mesh));

    struct Pass {
        const char* name;
        const char* shader;
        bwgf::PipelineKind kind;
        bool rays;
        bwgf::ResourceHandle target{bwgf::INVALID_HANDLE};
    };
    Pass passes[] = {{"raster", "ddg_surface.bwgsl", bwgf::PipelineKind::DDG, false},
                     {"raytrace", "ddg_surface.bwgsl", bwgf::PipelineKind::DDG, true},
                     {"lit", "lit_mesh.bwgsl", bwgf::PipelineKind::Graphics, false},
                     {"mirror", "mirror_rays.bwgsl", bwgf::PipelineKind::RayTrace, true}};

    std::vector<std::unique_ptr<bwgf::CommandList>> recorded;
    std::vector<const bwgf::CommandList*> lists;
    for (Pass& pass : passes) {
        bwgf::PipelineDesc desc;
        desc.kind = pass.kind;
        desc.vertex_or_primary_ir = compile(pass.shader);
        const auto pso = device.create_pipeline(desc);
        pass.target = device.create_texture({kWidth, kHeight, 1, 1, bwgf::PixelFormat::RGBA8_UNORM,
                                             bwgf::ResourceState::RenderTarget, pass.name});

        auto cmd = device.create_command_list(pass.rays ? bwgf::QueueType::RayTrace : bwgf::QueueType::Graphics);
        cmd->begin_render_pass(pass.target, bwgf::INVALID_HANDLE, 0.04f, 0.05f, 0.09f, 1.0f);
        cmd->set_pipeline(*pso);
        if (pass.rays) {
            cmd->dispatch_rays(mesh_handle, kWidth, kHeight, 1);
        } else {
            cmd->bind_resource(0, mesh_handle);
            cmd->draw_indexed(tri_count * 3);
        }
        cmd->end_render_pass();
        cmd->close();
        lists.push_back(cmd.get());
        recorded.push_back(std::move(cmd));
    }

    const uint64_t fence = device.submit(bwgf::QueueType::Graphics, lists);
    device.wait_idle();
    for (const Pass& pass : passes) {
        const std::string path = prefix + "_" + pass.name + ".ppm";
        if (!backend->save_ppm(pass.target, path)) throw std::runtime_error("Failed to write " + path);
        std::cout << "[BWGF Demo] Fence #" << fence << " complete -> " << path << "\n";
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "bwgf_demo: " << e.what() << "\n";
    return 1;
}
