#pragma once

#include "bwgf/bwgf_ir.hpp"
#include <cstdint>
#include <unordered_map>
#include <vector>

// Compiles BWGI to BWGFGPU machine code: 64-bit instructions for the shader cores of
// github.com/bcroner/BWGFGPU. The calling convention is in BWGSL_SPEC.md, section 11.
namespace bwgf::gpu_codegen {

struct Options {
    // Where each buffer slot lives, as a 64-bit word address in the GPU's scratchpad. An
    // element is two words: four Q16.16 lanes, x in the low half of the first word.
    std::unordered_map<uint32_t, uint32_t> buffers;
    uint32_t push_constants{0x24000}; // word address; one 32-bit constant in the low half of each word
};

struct Program {
    std::vector<uint64_t> code;
    ir::ShaderStage stage{ir::ShaderStage::Compute};
    uint16_t workgroup[3]{1, 1, 1};
    uint32_t registers{0}; // most hardware registers in use at once, out of 236
};

// Throws std::runtime_error, naming the function and the feature, when a shader needs
// something the hardware does not provide or does not fit its limits.
Program compile(const ir::FunctionIR& fn, const Options& options = {});

// Q16.16, saturating. The GPU computes in this format: 1/65536 steps, +-32768 range.
int32_t to_fixed(float value) noexcept;
inline float from_fixed(int32_t value) noexcept { return static_cast<float>(value) / 65536.0f; }

} // namespace bwgf::gpu_codegen
