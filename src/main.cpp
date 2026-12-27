#include "bwgf_risc_vm.hpp"
#include "ddg_bdb_adapter.hpp"
#include <cassert>
#include <cmath>
#include <iostream>
#include <string_view>

using namespace bwgf;
using namespace bwgf::bdb;
using namespace bwgf::ir;
using namespace bwgf::vm;

int main(int argc, char** argv) {
    // 1. Build a 3D regular tetrahedron manifold & compute DEC cotangent weights + mean curvature
    std::vector<Vec3f> verts = {
        {1.0f,  1.0f,  1.0f},
        {1.0f, -1.0f, -1.0f},
        {-1.0f, 1.0f, -1.0f},
        {-1.0f,-1.0f,  1.0f}
    };
    std::vector<std::array<uint32_t, 3>> faces = {
        {0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 3, 2}
    };

    BwgfManifold manifold = BwgfManifold::from_triangle_mesh(verts, faces);
    assert(manifold.cotan_edges.size() == 6);
    assert(manifold.mean_curvature[0] > 0.0f);

    // 2. Pack & unpack losslessly through BriansDB BDB1 DDG container
    auto bdb_blob = DdgBriansDbAdapter::pack_to_bdb(manifold);
    BwgfManifold restored = DdgBriansDbAdapter::unpack_from_bdb(bdb_blob);
    assert(restored.vertices.size() == 4 && restored.cotan_edges.size() == 6);
    assert(std::fabs(restored.mean_curvature[0] - manifold.mean_curvature[0]) < 1e-4f);

    // 3. Compile clean-slate BWGF-SL shader -> 32-bit BWGF-IR & execute on RISC Graphics VM
    const char* shader_src = R"(
        // Clean-slate BWGF-SL DDG + Ray-Differential + Walk-on-Spheres Shader
        ddg.cotan
        ddg.curv
        ray.trace
        ray.diff
        wos.step
        vfmadd
        ret
    )";
    auto ir_prog = BwgfShaderCompiler::compile_source(shader_src);
    BwgfRiscGraphicsVM vm;
    uint64_t retired = vm.execute(ir_prog, restored);
    assert(retired == 7 && vm.get_reg(9) > 0.05f && vm.get_reg(10) > 1.0f);

    if (argc > 1 && std::string_view(argv[1]) == "--self-test") {
        std::cout << "[PASS] BWGFGraphics: Clean-slate BWGF-IR RISC ISA, DEC manifold, WoS ray tracer & BriansDB BDB1 verified.\n";
    } else {
        std::cout << "BWGFGraphics RISC Runtime Ready (" << bdb_blob.size() << "B BDB1 Manifold)\n";
    }
    return 0;
}
