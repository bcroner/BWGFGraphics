#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace bwgf::ir {

// Clean-Slate 32-bit Fixed-Width RISC Graphics Instruction Set (Zero Legacy SPIR-V/GL State)
// Encoding: [31:24 opcode] [23:16 dst] [15:8 src1] [7:0 src2]
enum class Opcode : uint8_t {
    NOP         = 0x00,
    VADD_F32    = 0x01,
    VFMADD_F32  = 0x02,
    VDOT3_F32   = 0x03,
    VNORM_F32   = 0x04,
    DDG_COTAN   = 0x10,
    DDG_LAPLACE = 0x11,
    DDG_CURV    = 0x12,
    RAY_TRACE   = 0x20,
    RAY_DIFF    = 0x21,
    WOS_STEP    = 0x22,
    LD_BINDLESS = 0x30,
    ST_BINDLESS = 0x31,
    RET         = 0xFF
};

struct Instruction32 {
    uint32_t word;

    static constexpr Instruction32 encode(Opcode op, uint8_t dst, uint8_t src1, uint8_t src2) noexcept {
        return Instruction32{
            (static_cast<uint32_t>(op) << 24) |
            (static_cast<uint32_t>(dst) << 16) |
            (static_cast<uint32_t>(src1) << 8) |
            static_cast<uint32_t>(src2)
        };
    }

    [[nodiscard]] constexpr Opcode opcode() const noexcept { return static_cast<Opcode>((word >> 24) & 0xFFu); }
    [[nodiscard]] constexpr uint8_t dst() const noexcept   { return static_cast<uint8_t>((word >> 16) & 0xFFu); }
    [[nodiscard]] constexpr uint8_t src1() const noexcept  { return static_cast<uint8_t>((word >> 8) & 0xFFu); }
    [[nodiscard]] constexpr uint8_t src2() const noexcept  { return static_cast<uint8_t>(word & 0xFFu); }
};

class BwgfShaderCompiler {
public:
    [[nodiscard]] static std::vector<Instruction32> compile_source(std::string_view src) {
        std::vector<Instruction32> program;
        size_t pos = 0;
        while (pos < src.size()) {
            size_t end = src.find('\n', pos);
            if (end == std::string_view::npos) end = src.size();
            std::string_view line = src.substr(pos, end - pos);
            pos = end + 1;

            while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r')) line.remove_prefix(1);
            if (line.empty() || line.starts_with("//") || line.starts_with("#")) continue;

            if (line.starts_with("ddg.cotan"))        program.push_back(Instruction32::encode(Opcode::DDG_COTAN, 1, 2, 3));
            else if (line.starts_with("ddg.laplace")) program.push_back(Instruction32::encode(Opcode::DDG_LAPLACE, 4, 0, 1));
            else if (line.starts_with("ddg.curv"))    program.push_back(Instruction32::encode(Opcode::DDG_CURV, 5, 0, 4));
            else if (line.starts_with("ray.trace"))   program.push_back(Instruction32::encode(Opcode::RAY_TRACE, 6, 7, 8));
            else if (line.starts_with("ray.diff"))    program.push_back(Instruction32::encode(Opcode::RAY_DIFF, 9, 6, 5));
            else if (line.starts_with("wos.step"))    program.push_back(Instruction32::encode(Opcode::WOS_STEP, 10, 6, 11));
            else if (line.starts_with("vfmadd"))      program.push_back(Instruction32::encode(Opcode::VFMADD_F32, 12, 9, 10));
            else if (line.starts_with("ret"))         program.push_back(Instruction32::encode(Opcode::RET, 0, 0, 0));
        }
        if (program.empty() || program.back().opcode() != Opcode::RET) {
            program.push_back(Instruction32::encode(Opcode::RET, 0, 0, 0));
        }
        return program;
    }
};

} // namespace bwgf::ir
