// Self-test and example for the header-only BWGF-IR RISC layer (include/bwgf_*.hpp).
#include "bwgf_risc_vm.hpp"
#include "ddg_bdb_adapter.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {
void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(std::string("self-test failed: ") + what);
}
bool near(float a, float b, float eps = 1e-4f) { return std::fabs(a - b) < eps; }
} // namespace

int main(int argc, char** argv) try {
    using namespace bwgf;

    // 1. A regular tetrahedron inscribed in the cube [-1, 1]^3
    const std::vector<Vec3f> verts = {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}};
    const std::vector<std::array<uint32_t, 3>> faces = {{0, 1, 2}, {0, 2, 3}, {0, 3, 1}, {1, 3, 2}};
    const BwgfManifold manifold = BwgfManifold::from_triangle_mesh(verts, faces);
    check(manifold.cotan_edges.size() == 6, "a tetrahedron has six edges");
    const float cot60 = 1.0f / std::sqrt(3.0f);
    for (const auto& e : manifold.cotan_edges) check(near(e.weight, cot60), "every edge weight is cot(60 degrees)");

    // 2. Pack and unpack through the BriansDB BDB1 DDG container
    const auto blob = bdb::DdgBriansDbAdapter::pack_to_bdb(manifold);
    const BwgfManifold restored = bdb::DdgBriansDbAdapter::unpack_from_bdb(blob);
    check(restored.faces == manifold.faces, "faces survive the round trip");
    check(near(restored.mean_curvature[0], manifold.mean_curvature[0]), "curvature survives the round trip");

    // 3. Assemble a program and run it. From (0, 0, 5) toward -z the ray meets the edge
    //    from vertex 0 to vertex 3 at (0, 0, 1).
    const auto program = ir::BwgfShaderCompiler::compile_source(R"(
        ddg.cotan   r1, r20, r21      // edge between the vertices in r20 and r21
        ddg.curv    r2, r20
        ddg.laplace r3, r20           // r3..r5
        ray.trace   r6, r10, r13      // origin r10..r12, direction r13..r15
        ray.diff    r7, r6, r2
        wos.step    r8, r16           // point r16..r18
        ret
    )");
    vm::BwgfRiscGraphicsVM machine;
    machine.set_reg(20, 0.0f);
    machine.set_reg(21, 1.0f);
    machine.set_vec3(10, {0.0f, 0.0f, 5.0f});
    machine.set_vec3(13, {0.0f, 0.0f, -1.0f});
    machine.set_vec3(16, {0.0f, 0.0f, 0.0f});
    check(machine.execute(program, restored) == 7, "seven instructions retire");
    check(near(machine.get_reg(1), cot60), "ddg.cotan");
    check(near(machine.get_reg(2), manifold.mean_curvature[0]), "ddg.curv");
    check(near(length(machine.get_vec3(3)), 2.0f * manifold.mean_curvature[0] * manifold.dual_vertex_areas[0]), "ddg.laplace");
    check(near(machine.get_reg(6), 4.0f), "ray.trace");
    check(near(machine.get_reg(7), 0.01f + 4.0f * (0.02f + 0.5f * machine.get_reg(2))), "ray.diff");
    check(near(machine.get_reg(8), cot60), "wos.step: the inscribed sphere has radius 1/sqrt(3)");

    if (argc > 1 && std::string_view(argv[1]) == "--self-test") {
        std::cout << "[PASS] BWGFGraphics RISC layer: assembler, DEC operators, ray tracer, WoS and BDB1 container verified.\n";
    } else {
        std::cout << "BWGFGraphics RISC Runtime Ready (" << blob.size() << "B BDB1 Manifold)\n";
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "[FAIL] " << e.what() << "\n";
    return 1;
}
