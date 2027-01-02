// The shape of the generated code. BWGFGPU's `make bwgsl` runs it on the hardware model and
// compares the results with the reference VM.
#include "bwgf/bwgf_gpu_codegen.hpp"
#include "bwgf/bwgsl_compiler.hpp"
#include "test.hpp"
#include <cstdint>

using namespace bwgf;

namespace {

gpu_codegen::Program generate(const std::string& src, const gpu_codegen::Options& options = {}) {
    return gpu_codegen::compile(compiler::Compiler().compile(src).functions.at(0), options);
}
uint32_t field(uint64_t word, int shift) { return static_cast<uint32_t>(word >> shift) & 0xFF; }

} // namespace

TEST(gpu_fixed_point) {
    CHECK(gpu_codegen::to_fixed(1.5f) == 0x18000);
    CHECK(gpu_codegen::to_fixed(-0.25f) == -0x4000);
    CHECK(gpu_codegen::to_fixed(1e9f) == INT32_MAX);
    CHECK(gpu_codegen::to_fixed(-1e9f) == INT32_MIN);
    CHECK_NEAR(gpu_codegen::from_fixed(0x18000), 1.5, 0);
}

TEST(gpu_code_is_well_formed) {
    const auto p = generate("@fragment fn main(uv: vec2) -> vec4 { var t = 0.0; for (var i = 0; i < 4; i += 1) { "
                            "if uv.x > t { t += uv.y; } else { t -= sin(uv.x); } } return vec4(t); }");
    CHECK(field(p.code.back(), 56) == 0x5F); // HALT
    CHECK(p.registers > 0 && p.registers < 20);
    int backward = 0;
    for (size_t i = 0; i < p.code.size(); ++i) {
        const uint32_t op = field(p.code[i], 56);
        if (op != 0x52 && op != 0x57) continue; // JMP, BR_Z
        const int64_t target = static_cast<int64_t>(i) + 1 + static_cast<int32_t>(static_cast<uint32_t>(p.code[i]));
        CHECK(target >= 0 && target < static_cast<int64_t>(p.code.size()));
        backward += target <= static_cast<int64_t>(i);
    }
    CHECK(backward == 1);
}

TEST(gpu_registers_are_reused) {
    std::string src = "@fragment fn main(uv: vec2) -> f32 { var t = uv.x;";
    for (int i = 0; i < 150; ++i) src += " t = t * uv.y + 0.5;";
    CHECK(generate(src + " return t; }").registers < 12);
}

TEST(gpu_buffers_and_errors) {
    const std::string store = "@compute(4, 2, 1) fn main(x: u32) { buffer_store(2, x, vec4(1)); }";
    const auto p = generate(store, {{{2, 0x24100}}});
    CHECK(p.workgroup[0] == 4 && p.workgroup[1] == 2);
    int stores = 0;
    for (uint64_t w : p.code) stores += field(w, 56) == 0x41 && (w & 0x3FFFE) == 0x24100;
    CHECK(stores == 2); // the element's two words
    CHECK_THROWS(generate(store), "buffer slot 2, which has no address");
    // the surface: position and normal come from register 253
    {
        const auto surf = generate("@fragment fn main(position: vec3, normal: vec3) -> vec4 { return vec4(position * normal.z, 1); }");
        bool reads_surface = false;
        for (uint64_t w : surf.code) reads_surface |= field(w, 56) == 0x09 && field(w, 40) == 253;   // SHUF from v253
        CHECK(reads_surface);
    }
    CHECK_THROWS(generate("@fragment fn main(v: ddg_vertex) -> vec4 { return vec4(v.uv, 0, 1); }"), "composite parameter");
    CHECK_THROWS(generate("@miss fn main(p: ray_payload) -> ray_payload { return p; }"), "BWGFGPU runs @fragment and @compute");
}
