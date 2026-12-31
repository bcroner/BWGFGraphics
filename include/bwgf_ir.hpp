#pragma once
#include <array>
#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bwgf::ir {

// Clean-Slate 32-bit Fixed-Width RISC Graphics Instruction Set (Zero Legacy SPIR-V/GL State)
// Encoding: [31:24 opcode] [23:16 dst] [15:8 src1] [7:0 src2]
//
// Registers r0-r255 hold one float each; a vec3 is three consecutive registers named by
// the first. Mesh elements are addressed by the integer value of a register.
enum class Opcode : uint8_t {
    NOP         = 0x00,
    VADD_F32    = 0x01, // dst = src1 + src2
    VFMADD_F32  = 0x02, // dst = src1 * src2 + dst
    VDOT3_F32   = 0x03, // dst = vec3 src1 . vec3 src2
    VNORM_F32   = 0x04, // vec3 dst = normalize(vec3 src1)
    DDG_COTAN   = 0x10, // dst = cotangent weight of the edge between vertices src1 and src2
    DDG_LAPLACE = 0x11, // vec3 dst = cotangent Laplacian of position at vertex src1
    DDG_CURV    = 0x12, // dst = mean curvature magnitude at vertex src1
    RAY_TRACE   = 0x20, // dst = distance along vec3 direction src2 from vec3 origin src1, or -1
    RAY_DIFF    = 0x21, // dst = ray footprint after distance src1 off curvature src2
    WOS_STEP    = 0x22, // dst = distance from vec3 point src1 to the surface
    LD_BINDLESS = 0x30, // dst = memory[src1 + src2]
    ST_BINDLESS = 0x31, // memory[src1 + src2] = dst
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

// Assembles one instruction per line: "ray.trace r6, r10, r13". Comments start with // or #.
class BwgfShaderCompiler {
public:
    [[nodiscard]] static std::vector<Instruction32> compile_source(std::string_view src) {
        std::vector<Instruction32> program;
        size_t line_no = 0;
        for (size_t pos = 0; pos < src.size();) {
            size_t end = src.find('\n', pos);
            if (end == std::string_view::npos) end = src.size();
            std::string_view line = src.substr(pos, end - pos);
            pos = end + 1;
            ++line_no;
            line = line.substr(0, line.find("//"));
            line = line.substr(0, line.find('#'));

            const std::string_view name = next_word(line);
            if (name.empty()) continue;
            const Mnemonic* m = nullptr;
            for (const auto& candidate : kMnemonics) if (candidate.name == name) m = &candidate;
            if (!m) fail(line_no, "unknown instruction '" + std::string(name) + "'");

            std::array<uint8_t, 3> regs{};
            for (size_t i = 0; i < m->operands; ++i) regs[i] = parse_register(next_word(line), line_no);
            if (!next_word(line).empty()) fail(line_no, "too many operands for '" + std::string(name) + "'");
            program.push_back(Instruction32::encode(m->op, regs[0], regs[1], regs[2]));
        }
        if (program.empty() || program.back().opcode() != Opcode::RET) {
            program.push_back(Instruction32::encode(Opcode::RET, 0, 0, 0));
        }
        return program;
    }

private:
    struct Mnemonic {
        std::string_view name;
        Opcode op;
        size_t operands;
    };
    static constexpr std::array<Mnemonic, 14> kMnemonics = {{
        {"nop", Opcode::NOP, 0},                 {"vadd", Opcode::VADD_F32, 3},
        {"vfmadd", Opcode::VFMADD_F32, 3},       {"vdot3", Opcode::VDOT3_F32, 3},
        {"vnorm", Opcode::VNORM_F32, 2},         {"ddg.cotan", Opcode::DDG_COTAN, 3},
        {"ddg.laplace", Opcode::DDG_LAPLACE, 2}, {"ddg.curv", Opcode::DDG_CURV, 2},
        {"ray.trace", Opcode::RAY_TRACE, 3},     {"ray.diff", Opcode::RAY_DIFF, 3},
        {"wos.step", Opcode::WOS_STEP, 2},       {"ld", Opcode::LD_BINDLESS, 3},
        {"st", Opcode::ST_BINDLESS, 3},          {"ret", Opcode::RET, 0},
    }};

    [[noreturn]] static void fail(size_t line, const std::string& why) {
        throw std::runtime_error("BWGF-IR line " + std::to_string(line) + ": " + why);
    }

    static std::string_view next_word(std::string_view& line) {
        constexpr std::string_view separators = " \t\r,";
        const size_t start = line.find_first_not_of(separators);
        if (start == std::string_view::npos) {
            line = {};
            return {};
        }
        line.remove_prefix(start);
        const std::string_view word = line.substr(0, line.find_first_of(separators));
        line.remove_prefix(word.size());
        return word;
    }

    static uint8_t parse_register(std::string_view word, size_t line) {
        unsigned value = 256;
        if (word.size() >= 2 && word.front() == 'r') {
            const auto [end, ec] = std::from_chars(word.data() + 1, word.data() + word.size(), value);
            if (ec != std::errc{} || end != word.data() + word.size()) value = 256;
        }
        if (value > 255) fail(line, "expected a register r0-r255, got '" + std::string(word) + "'");
        return static_cast<uint8_t>(value);
    }
};

} // namespace bwgf::ir
