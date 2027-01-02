#include "bwgf/bwgf_gpu_codegen.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <initializer_list>
#include <iterator>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace bwgf::gpu_codegen {

using ir::DataType;
using ir::MathFn;
using ir::OpCode;

int32_t to_fixed(float value) noexcept {
    if (std::isnan(value)) return 0;
    const double scaled = std::nearbyint(static_cast<double>(value) * 65536.0);
    return static_cast<int32_t>(std::clamp(scaled, -2147483648.0, 2147483647.0));
}

namespace {

// Opcodes of the shader cores (BWGFGPU docs/PROGRAMMING.md).
enum class Hw : uint8_t {
    Mov = 0x01, Add = 0x02, Sub = 0x03, Mul = 0x04, Fma = 0x05, Dot = 0x08, Shuffle = 0x09, Pack = 0x0A,
    Unpack = 0x0B, Min = 0x0C, Max = 0x0D, Div = 0x0E, Sqrt = 0x0F, IMul = 0x10, And = 0x11, Or = 0x12,
    Xor = 0x13, Shl = 0x14, Shr = 0x15, Sar = 0x16, Log2 = 0x17, Exp2 = 0x18, Load = 0x40, Store = 0x41,
    TexSample = 0x43, CmpLt = 0x50, Select = 0x51, Jump = 0x52, CmpEq = 0x56, BranchZero = 0x57, Halt = 0x5F
};

using Reg = uint8_t;
constexpr Reg kScratchBase = 236;  // 236..249 hold intermediate values of one operation
constexpr Reg kPosition = 250;     // {0, z, y, x} in a compute dispatch, packed pixel positions when drawing
constexpr Reg kTexcoord = 251;     // {mip, v, u} in texels
constexpr Reg kColor = 252;        // interpolated vertex color, RGBA8
constexpr Reg kSurface = 253;      // lanes 0..2 the triangle's unit normal, lane 3 the pixel's depth as an integer
constexpr Reg kOutput = 254;
constexpr Reg kZero = 255;
constexpr uint32_t kMaxInstructions = 1024;
constexpr uint32_t kOne = 0x10000;
constexpr uint32_t kTextureLog2 = 6; // textures are 64 x 64

constexpr uint32_t kDivFixed = 0, kDivSigned = 1, kDivUnsigned = 2;

constexpr uint32_t fixed(double v) {
    return static_cast<uint32_t>(static_cast<int32_t>(v * 65536.0 + (v < 0 ? -0.5 : 0.5)));
}

// Selectors for Shuffle: 0-3 lanes of a, 4-7 lanes of b, 8 zero; the result's x lane first.
constexpr uint32_t lanes(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return x | y << 4 | z << 8 | w << 12; }

class Generator {
public:
    Generator(const ir::FunctionIR& fn, const Options& options) : fn_(fn), options_(options) {}

    Program run() {
        switch (fn_.stage) {
            case ir::ShaderStage::Fragment:
            case ir::ShaderStage::Compute: break;
            default: fail("is a @" + std::string(ir::to_string(fn_.stage)) + " shader; BWGFGPU runs @fragment and @compute");
        }
        allocate();
        for (index_ = 0; index_ < fn_.instructions.size(); ++index_) {
            start_[index_] = static_cast<uint32_t>(code_.size());
            scratch_ = 0;
            lower(fn_.instructions[index_]);
        }
        if (code_.size() > kMaxInstructions) {
            fail("compiles to " + std::to_string(code_.size()) + " instructions; the instruction cache holds " +
                 std::to_string(kMaxInstructions));
        }
        for (const auto& [at, target] : fixups_) {
            const int32_t offset = static_cast<int32_t>(start_[target]) - static_cast<int32_t>(at) - 1;
            code_[at] |= static_cast<uint32_t>(offset);
        }
        Program out;
        out.code = std::move(code_);
        out.stage = fn_.stage;
        std::copy(std::begin(fn_.workgroup), std::end(fn_.workgroup), std::begin(out.workgroup));
        out.registers = peak_;
        return out;
    }

private:
    const ir::FunctionIR& fn_;
    const Options& options_;
    std::vector<uint64_t> code_;
    std::vector<uint32_t> start_;                      // first machine instruction of each BWGI instruction
    std::vector<std::pair<uint32_t, uint32_t>> fixups_; // machine branch, BWGI target
    std::vector<uint8_t> assigned_;                    // BWGI register -> hardware register
    size_t index_{0};
    uint32_t scratch_{0};
    uint32_t peak_{0};

    [[noreturn]] void fail(const std::string& why) const {
        throw std::runtime_error("BWGFGPU: shader '" + fn_.name + "' " + why);
    }
    [[noreturn]] void unsupported(const std::string& what) const { fail("uses " + what + ", which BWGFGPU does not have"); }

    // ---- register allocation -------------------------------------------------------------
    // Linear scan over live intervals. A value that is live around a loop stays live for the
    // whole loop.
    void allocate() {
        const size_t n = fn_.instructions.size(), regs = fn_.max_registers;
        start_.assign(n + 1, 0);
        assigned_.assign(regs, kZero);
        constexpr uint32_t kNever = std::numeric_limits<uint32_t>::max();
        struct Interval {
            uint32_t first{kNever}, last{0};
            bool read_first{false};
        };
        std::vector<Interval> live(regs);
        std::vector<std::pair<uint32_t, uint32_t>> loops;
        for (uint32_t i = 0; i < n; ++i) {
            const ir::Instruction& in = fn_.instructions[i];
            const ir::OperandWidths w = ir::operand_widths(in);
            auto touch = [&](uint32_t r, bool read) {
                if (live[r].first == kNever) live[r] = {i, i, read};
                live[r].last = i;
            };
            const uint32_t srcs[3] = {in.src0, in.src1, in.src2};
            for (int s = 0; s < 3; ++s) for (uint32_t k = 0; k < w.src[s]; ++k) touch(srcs[s] + k, true);
            for (uint32_t k = 0; k < w.dst; ++k) touch(in.dst_reg + k, false);
            if ((in.op == OpCode::Branch || in.op == OpCode::BranchCond) && in.imm <= i) loops.emplace_back(in.imm, i);
        }
        for (bool changed = true; changed;) {
            changed = false;
            for (auto& v : live) {
                if (v.first == kNever) continue;
                for (const auto& [top, bottom] : loops) {
                    if (v.first > bottom || v.last < top) continue;
                    const bool enters = v.first < top;                    // defined before the loop, used in it
                    const bool leaves = v.first >= top && v.last > bottom; // defined in the loop, used after it
                    const bool carried = v.first >= top && v.read_first;  // read before it is written
                    const uint32_t first = (leaves || carried) ? std::min(v.first, top) : v.first;
                    const uint32_t last = (enters || leaves || carried) ? std::max(v.last, bottom) : v.last;
                    if (first != v.first || last != v.last) {
                        v.first = first;
                        v.last = last;
                        changed = true;
                    }
                }
            }
        }

        std::vector<uint32_t> order;
        for (uint32_t r = 0; r < regs; ++r) if (live[r].first != kNever) order.push_back(r);
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return live[a].first < live[b].first; });
        std::array<uint32_t, kScratchBase> busy_until{};
        std::array<bool, kScratchBase> used{};
        for (uint32_t r : order) {
            if (live[r].read_first) fail("reads a register before writing it");
            uint32_t hw = 0, in_use = 1;
            while (hw < kScratchBase && used[hw] && busy_until[hw] >= live[r].first) ++hw;
            if (hw == kScratchBase) fail("needs more than " + std::to_string(kScratchBase) + " registers at once");
            for (uint32_t i = 0; i < kScratchBase; ++i) in_use += used[i] && busy_until[i] >= live[r].first;
            peak_ = std::max(peak_, in_use);
            used[hw] = true;
            busy_until[hw] = live[r].last;
            assigned_[r] = static_cast<uint8_t>(hw);
        }
    }

    Reg reg(uint32_t r) const { return assigned_[r]; }

    // ---- emission ------------------------------------------------------------------------
    // Rule for everything below: only the last instruction of an operation writes its
    // destination, because the destination can be one of its sources.
    uint32_t emit(Hw op, Reg dst = 0, Reg a = 0, Reg b = 0, uint32_t imm = 0) {
        code_.push_back(uint64_t{static_cast<uint8_t>(op)} << 56 | uint64_t{dst} << 48 | uint64_t{a} << 40 |
                        uint64_t{b} << 32 | imm);
        return static_cast<uint32_t>(code_.size() - 1);
    }

    Reg temp() {
        const uint32_t r = kScratchBase + scratch_++;
        if (r >= kPosition) throw std::logic_error("BWGFGPU code generator ran out of scratch registers");
        return static_cast<Reg>(r);
    }
    Reg temp(Hw op, Reg a, Reg b = kZero, uint32_t imm = 0) {
        const Reg t = temp();
        emit(op, t, a, b, imm);
        return t;
    }
    void constant_to(Reg dst, uint32_t bits) { emit(Hw::Mov, dst, 0, 1, bits); }
    Reg constant(uint32_t bits) {
        if (bits == 0) return kZero;
        const Reg t = temp();
        constant_to(t, bits);
        return t;
    }
    void move(Reg dst, Reg src) { if (dst != src) emit(Hw::Mov, dst, src, 0); }
    Reg splat(Reg a, uint32_t lane = 0) { return temp(Hw::Shuffle, a, a, lanes(lane, lane, lane, lane)); }
    Reg negate(Reg a) { return temp(Hw::Sub, kZero, a); }
    Reg absolute(Reg a) { return temp(Hw::Max, a, negate(a)); }
    Reg sign_mask(Reg a) { return temp(Hw::Sar, a, kZero, 31); } // all ones in lanes below zero
    // Per lane: mask ? a : b
    void blend(Reg dst, Reg mask, Reg a, Reg b) {
        const Reg t = temp(Hw::And, temp(Hw::Xor, a, b), mask);
        emit(Hw::Xor, dst, t, b);
    }
    Reg blend(Reg mask, Reg a, Reg b) {
        const Reg t = temp();
        blend(t, mask, a, b);
        return t;
    }
    Reg clamp_raw(Reg a, uint32_t lo, uint32_t hi) { return temp(Hw::Min, temp(Hw::Max, a, constant(lo)), constant(hi)); }

    // The slow operations take how many lanes to compute.
    static uint32_t lane_field(uint32_t n) { return (n & 3u) << 4; }

    // ---- values --------------------------------------------------------------------------
    static bool is_integer(DataType t) { return t == DataType::I32 || t == DataType::U32 || t == DataType::Bool; }

    uint32_t fixed_constant(uint32_t bits) const {
        const float v = std::bit_cast<float>(bits);
        if (!std::isfinite(v) || std::abs(v) >= 32768.0f) {
            fail("uses the constant " + std::to_string(v) + "; BWGFGPU numbers stay between -32768 and 32768");
        }
        return static_cast<uint32_t>(to_fixed(v));
    }

    void load_input(const ir::Instruction& in) {
        const Reg dst = reg(in.dst_reg);
        const ir::ParamDesc* param = nullptr;
        uint32_t scalars = 0; // push constants are numbered over the scalar parameters
        bool mesh_given = false;
        for (const auto& p : fn_.params) {
            const bool scalar = is_integer(p.type) || p.type == DataType::F32 || p.type == DataType::F16;
            if (p.reg == in.imm) { // entry parameters sit in slot order from register 0
                param = &p;
                break;
            }
            if (!scalar) continue;
            if (p.type == DataType::U32 && !mesh_given) mesh_given = true;
            else ++scalars;
        }
        if (!param) unsupported("a composite parameter (only scalars, and uv, pixel, color, position and normal, reach its shaders)");

        if (fn_.stage == ir::ShaderStage::Compute) { // u32 x, y, z
            const uint32_t axis = in.imm;
            emit(Hw::Shuffle, dst, kPosition, kZero, lanes(axis, 8, 8, 8));
            return;
        }
        const std::string_view name = param->name;
        if (param->type == DataType::Vec2 && name == "uv") {
            // u and v arrive in texels; the bits above v hold the mip level.
            const Reg uv = temp(Hw::Shuffle, kTexcoord, kZero, lanes(0, 1, 8, 8));
            const Reg u_only = temp(Hw::Shuffle, uv, kZero, lanes(0, 8, 8, 8));
            const Reg v_only = temp(Hw::And, temp(Hw::Shuffle, uv, kZero, lanes(8, 1, 8, 8)), constant(0x00FFFFFF));
            emit(Hw::Sar, dst, temp(Hw::Or, u_only, v_only), kZero, kTextureLog2);
        } else if (param->type == DataType::Vec2 && name == "pixel") {
            // Lane 1 is {y, x}, 16 bits each; the center is half a pixel in.
            const Reg packed = temp(Hw::Shuffle, kPosition, kZero, lanes(1, 1, 8, 8));
            const Reg x = temp(Hw::Shl, temp(Hw::Shuffle, packed, kZero, lanes(0, 8, 8, 8)), kZero, 16);
            const Reg y = temp(Hw::Shuffle, temp(Hw::And, packed, constant(0xFFFF0000)), kZero, lanes(8, 1, 8, 8));
            emit(Hw::Add, dst, temp(Hw::Or, x, y), constant(kOne / 2));
        } else if (param->type == DataType::Vec4 && name == "color") {
            emit(Hw::Unpack, dst, kColor);
        } else if (param->type == DataType::Vec3 && name == "normal") {
            // One normal per triangle, of length 1, turned to face the viewer (z <= 0).
            emit(Hw::Shuffle, dst, kSurface, kZero, lanes(0, 1, 2, 8));
        } else if (param->type == DataType::Vec3 && name == "position") {
            // x and y as for `pixel`; z is the depth in the same units, which fixed point holds up to 32767.
            emit(Hw::Shuffle, dst, kSurface, kZero, lanes(8, 8, 3, 8));
            emit(Hw::Min, dst, dst, constant(0x7FFF));
            emit(Hw::Shl, dst, dst, kZero, 16);
            const Reg packed = temp(Hw::Shuffle, kPosition, kZero, lanes(1, 1, 8, 8));
            const Reg x = temp(Hw::Shl, temp(Hw::Shuffle, packed, kZero, lanes(0, 8, 8, 8)), kZero, 16);
            const Reg y = temp(Hw::Shuffle, temp(Hw::And, packed, constant(0xFFFF0000)), kZero, lanes(8, 1, 8, 8));
            const Reg xy = temp(Hw::Add, temp(Hw::Or, x, y), constant(kOne / 2));
            emit(Hw::Or, dst, dst, temp(Hw::Shuffle, xy, kZero, lanes(0, 1, 8, 8)));
        } else if (ir::lane_count(param->type) == 1 && param->type != DataType::AccelStruct) {
            if (param->type == DataType::U32 && !mesh_given) constant_to(dst, 0); // the mesh handle: nothing to refer to
            else emit(Hw::Load, dst, kZero, 0, options_.push_constants + scalars);
        } else {
            unsupported("the parameter '" + param->name + ": " + std::string(ir::to_string(param->type)) + "'");
        }
    }

    void store_output(const ir::Instruction& in) {
        const Reg src = reg(in.src0);
        switch (in.dst_type) {
            case DataType::Vec4: emit(Hw::Pack, kOutput, src); return;
            case DataType::Vec3: emit(Hw::Pack, kOutput, temp(Hw::Shuffle, src, constant(kOne), lanes(0, 1, 2, 4))); return;
            case DataType::Vec2: emit(Hw::Pack, kOutput, temp(Hw::Shuffle, src, constant(kOne), lanes(0, 1, 8, 4))); return;
            case DataType::F32:
            case DataType::F16: emit(Hw::Pack, kOutput, temp(Hw::Shuffle, src, constant(kOne), lanes(0, 0, 0, 4))); return;
            default: unsupported("this output type");
        }
    }

    // Scratchpad address of a buffer element, minus the slot's constant base.
    std::pair<Reg, uint32_t> element(const ir::Instruction& in) {
        // The slot must be known now: it selects a constant address.
        const auto slot = constant_value(in.src0);
        if (!slot) unsupported("a buffer slot that is not a constant");
        const auto it = options_.buffers.find(*slot);
        if (it == options_.buffers.end()) fail("uses buffer slot " + std::to_string(*slot) + ", which has no address");
        const Reg index = reg(in.src1);
        return {temp(Hw::Add, index, index), it->second};
    }

    // The value of a register written exactly once, by a constant.
    std::optional<uint32_t> constant_value(uint32_t r) const {
        std::optional<uint32_t> value;
        size_t writes = 0;
        for (const auto& in : fn_.instructions) {
            const uint32_t width = ir::operand_widths(in).dst;
            if (in.op == OpCode::StoreOutput || r < in.dst_reg || r >= in.dst_reg + width) continue;
            ++writes;
            if (in.op == OpCode::LoadConstU32) value = in.imm;
        }
        return writes == 1 ? value : std::nullopt;
    }

    // ---- math ----------------------------------------------------------------------------
    // sqrt(dot(a, a)) by way of the largest lane, so that neither tiny nor large vectors lose
    // their length to the fixed-point format. Returns {a / m, |a / m|, m}.
    std::array<Reg, 3> scaled_length(Reg a, uint32_t n) {
        const Reg mag = absolute(temp(Hw::Shuffle, a, kZero, n == 2 ? lanes(0, 1, 8, 8) : n == 3 ? lanes(0, 1, 2, 8) : lanes(0, 1, 2, 3)));
        const Reg pair = temp(Hw::Max, mag, temp(Hw::Shuffle, mag, mag, lanes(1, 0, 3, 2)));
        const Reg top = temp(Hw::Max, pair, temp(Hw::Shuffle, pair, pair, lanes(2, 3, 0, 1)));
        const Reg unit = temp(Hw::Div, a, top, kDivFixed | lane_field(n));
        const Reg len = temp(Hw::Sqrt, temp(Hw::Dot, unit, unit, n), kZero, lane_field(1));
        return {unit, len, top};
    }

    void normalize(Reg dst, Reg a, uint32_t n) {
        const auto [unit, len, top] = scaled_length(a, n);
        (void)top;
        emit(Hw::Div, dst, unit, splat(len), kDivFixed | lane_field(n));
    }

    void length(Reg dst, Reg a, uint32_t n) {
        const auto [unit, len, top] = scaled_length(a, n);
        (void)unit;
        emit(Hw::Mul, dst, len, top);
    }

    Reg floor(Reg a) { return temp(Hw::And, a, constant(0xFFFF0000)); }

    // sin(a), or cos(a) = sin(a + pi / 2)
    void sine(Reg dst, Reg a, uint32_t n, bool cosine) {
        constexpr double pi = 3.14159265358979323846;
        const Reg turn = constant(fixed(2 * pi));
        // w folds the angle into [-pi/2, pi/2] with the same sine: with u = (a - pi/2) mod 2 pi,
        // w = |u - pi| - pi/2.
        const Reg shifted = cosine ? a : temp(Hw::Sub, a, constant(fixed(pi / 2)));
        const Reg whole = temp(Hw::IMul, temp(Hw::Div, shifted, turn, kDivSigned | lane_field(n)), turn);
        const Reg wrapped = temp_over(temp(Hw::Sub, shifted, whole));
        const Reg period = constant(fixed(2 * pi));
        emit(Hw::Add, wrapped, wrapped, temp(Hw::And, sign_mask(wrapped), period));
        emit(Hw::Sub, wrapped, wrapped, constant(fixed(pi)));
        emit(Hw::Max, wrapped, wrapped, negate(wrapped));
        emit(Hw::Sub, wrapped, wrapped, constant(fixed(pi / 2)));
        scratch_ = 1;
        polynomial(dst, wrapped, {1.0, -1.0 / 6, 1.0 / 120, -1.0 / 5040});
    }

    // Restarts scratch allocation just above r, whose value survives.
    Reg temp_over(Reg r) {
        const Reg base = kScratchBase;
        if (r != base) emit(Hw::Mov, base, r, 0);
        scratch_ = 1;
        return base;
    }

    // w * (c0 + c1 w^2 + c2 w^4 + ...). Uses the scratch registers above w.
    void polynomial(Reg dst, Reg w, std::initializer_list<double> coefficients) {
        const std::vector<double> c(coefficients);
        const Reg square = temp(Hw::Mul, w, w);
        const Reg sum = temp();
        const Reg k = temp();
        constant_to(sum, fixed(c.back()));
        for (size_t i = c.size() - 1; i-- > 0;) {
            constant_to(k, fixed(c[i]));
            emit(Hw::Fma, sum, sum, square, k);
        }
        emit(Hw::Mul, dst, sum, w);
    }

    void arctangent2(Reg dst, Reg y, Reg x, uint32_t n) {
        constexpr double pi = 3.14159265358979323846;
        const Reg ax = absolute(x), ay = absolute(y);
        const Reg ratio = temp(Hw::Div, temp(Hw::Min, ax, ay), temp(Hw::Max, ax, ay), kDivFixed | lane_field(n));
        const Reg steep = sign_mask(temp(Hw::Sub, ax, ay)); // |y| > |x|
        // Keep ratio, steep and copies of the signs; free the rest.
        const Reg flip_x = sign_mask(x), flip_y = sign_mask(y);
        const std::array<Reg, 4> kept = {ratio, steep, flip_x, flip_y};
        for (size_t i = 0; i < kept.size(); ++i) emit(Hw::Mov, static_cast<Reg>(kScratchBase + i), kept[i], 0);
        scratch_ = 4;
        const Reg r = kScratchBase, s = kScratchBase + 1, fx = kScratchBase + 2, fy = kScratchBase + 3;
        polynomial(r, r, {0.9998660, -0.3302995, 0.1801410, -0.0851330, 0.0208351});
        scratch_ = 4;
        blend(r, s, temp(Hw::Sub, constant(fixed(pi / 2)), r), r);
        scratch_ = 4;
        blend(r, fx, temp(Hw::Sub, constant(fixed(pi)), r), r);
        scratch_ = 4;
        blend(dst, fy, negate(r), r);
    }

    void math(const ir::Instruction& in) {
        const auto fn = static_cast<MathFn>(in.imm & 0xFFu);
        const uint32_t n = in.imm >> 8;
        const Reg d = reg(in.dst_reg), a = reg(in.src0), b = reg(in.src1), c = reg(in.src2);
        const uint32_t field = lane_field(n);
        if (is_integer(in.dst_type)) {
            integer_math(fn, in.dst_type, d, a, b, c);
            return;
        }
        switch (fn) {
            case MathFn::Abs: emit(Hw::Max, d, a, negate(a)); return;
            case MathFn::Sign: emit(Hw::Shl, d, clamp_raw(a, 0xFFFFFFFF, 1), kZero, 16); return;
            case MathFn::Floor: emit(Hw::And, d, a, constant(0xFFFF0000)); return;
            case MathFn::Ceil: emit(Hw::Sub, d, kZero, floor(negate(a))); return;
            case MathFn::Fract: emit(Hw::And, d, a, constant(0xFFFF)); return;
            case MathFn::Round: { // adding just under a half when the whole part is even sends ties to even
                const Reg odd = temp(Hw::And, temp(Hw::Shr, a, kZero, 16), constant(1));
                emit(Hw::And, d, temp(Hw::Add, temp(Hw::Add, a, constant(0x7FFF)), odd), constant(0xFFFF0000));
                return;
            }
            case MathFn::Sqrt: emit(Hw::Sqrt, d, a, 0, field); return;
            case MathFn::InverseSqrt: emit(Hw::Div, d, constant(kOne), temp(Hw::Sqrt, a, kZero, field), kDivFixed | field); return;
            case MathFn::Exp2: emit(Hw::Exp2, d, a, 0, field); return;
            case MathFn::Exp: emit(Hw::Exp2, d, temp(Hw::Mul, a, constant(fixed(1.4426950408889634))), 0, field); return;
            case MathFn::Log2: emit(Hw::Log2, d, a, 0, field); return;
            case MathFn::Log: emit(Hw::Mul, d, temp(Hw::Log2, a, kZero, field), constant(fixed(0.6931471805599453))); return;
            case MathFn::Pow: { // exp2(b * log2(a)), and zero where a <= 0
                const Reg y = temp(Hw::Exp2, temp(Hw::Mul, b, temp(Hw::Log2, a, kZero, field)), kZero, field);
                emit(Hw::And, d, y, sign_mask(negate(a)));
                return;
            }
            case MathFn::Sin: sine(d, a, n, false); return;
            case MathFn::Cos: sine(d, a, n, true); return;
            case MathFn::Tan: {
                // Each sine reuses the scratch registers from the bottom, so park what must last at the top.
                const Reg saved = static_cast<Reg>(kPosition - 1), s = static_cast<Reg>(kPosition - 2);
                emit(Hw::Mov, saved, a, 0);
                sine(s, saved, n, false);
                scratch_ = 0;
                const Reg cosine = static_cast<Reg>(kPosition - 3);
                sine(cosine, saved, n, true);
                emit(Hw::Div, d, s, cosine, kDivFixed | field);
                return;
            }
            case MathFn::Atan: arctangent2(d, a, constant(kOne), n); return;
            case MathFn::Atan2: arctangent2(d, a, b, n); return;
            case MathFn::Asin:
            case MathFn::Acos: { // atan2(x, sqrt(1 - x^2)) and the other way round
                const Reg x = static_cast<Reg>(kPosition - 1), other = static_cast<Reg>(kPosition - 2);
                emit(Hw::Mov, x, clamp_raw(a, static_cast<uint32_t>(-static_cast<int32_t>(kOne)), kOne), 0);
                emit(Hw::Sqrt, other, temp(Hw::Sub, constant(kOne), temp(Hw::Mul, x, x)), 0, field);
                scratch_ = 0;
                if (fn == MathFn::Asin) arctangent2(d, x, other, n);
                else arctangent2(d, other, x, n);
                return;
            }
            case MathFn::Saturate: emit(Hw::Min, d, temp(Hw::Max, a, kZero), constant(kOne)); return;
            case MathFn::Length: length(d, a, n); return;
            case MathFn::Distance: length(d, temp(Hw::Sub, a, b), n); return;
            case MathFn::Min: emit(Hw::Min, d, a, b); return;
            case MathFn::Max: emit(Hw::Max, d, a, b); return;
            case MathFn::Step: // 1 + (0 or -1), in raw units
                emit(Hw::Shl, d, temp(Hw::Add, sign_mask(temp(Hw::Sub, b, a)), constant(1)), kZero, 16);
                return;
            case MathFn::Reflect: {
                const Reg dot = temp(Hw::Dot, a, b, n);
                emit(Hw::Sub, d, a, temp(Hw::Mul, splat(temp(Hw::Add, dot, dot)), b));
                return;
            }
            case MathFn::Clamp: emit(Hw::Min, d, temp(Hw::Max, a, b), c); return;
            case MathFn::Mix: emit(Hw::Fma, d, temp(Hw::Sub, b, a), c, a); return;
            case MathFn::Smoothstep: {
                const Reg t = clamp_raw(temp(Hw::Div, temp(Hw::Sub, c, a), temp(Hw::Sub, b, a), kDivFixed | field), 0, kOne);
                const Reg slope = temp(Hw::Sub, constant(3 * kOne), temp(Hw::Add, t, t));
                emit(Hw::Mul, d, temp(Hw::Mul, t, t), slope);
                return;
            }
            case MathFn::Count: break;
        }
        unsupported("this math function");
    }

    // The hardware compares signed; flipping the top bit makes that an unsigned comparison.
    Reg flipped(Reg a) { return temp(Hw::Xor, a, constant(0x80000000)); }

    void integer_math(MathFn fn, DataType type, Reg d, Reg a, Reg b, Reg c) {
        const bool is_signed = type == DataType::I32;
        switch (fn) {
            case MathFn::Abs: is_signed ? static_cast<void>(emit(Hw::Max, d, a, negate(a))) : move(d, a); return;
            case MathFn::Sign:
                if (is_signed) emit(Hw::Mov, d, clamp_raw(a, 0xFFFFFFFF, 1), 0);
                else emit(Hw::Add, d, temp(Hw::CmpEq, a, kZero), constant(1)); // -1 + 1 for zero, 0 + 1 otherwise
                return;
            case MathFn::Min:
            case MathFn::Max: {
                const Hw op = fn == MathFn::Min ? Hw::Min : Hw::Max;
                if (is_signed) emit(op, d, a, b);
                else emit(Hw::Xor, d, temp(op, flipped(a), flipped(b)), constant(0x80000000));
                return;
            }
            case MathFn::Clamp:
                if (is_signed) emit(Hw::Min, d, temp(Hw::Max, a, b), c);
                else emit(Hw::Xor, d, temp(Hw::Min, temp(Hw::Max, flipped(a), flipped(b)), flipped(c)), constant(0x80000000));
                return;
            default: unsupported("this integer math function");
        }
    }

    // Booleans are all ones or all zeros in the hardware, one or zero in BWGI constants.
    void convert(Reg d, Reg a, DataType from, DataType to) {
        const bool from_float = !is_integer(from), to_float = !is_integer(to);
        if (from_float == to_float && (from_float || (from != DataType::Bool && to != DataType::Bool))) {
            move(d, a);
        } else if (to == DataType::Bool) {
            if (from == DataType::Bool) move(d, a);
            else emit(Hw::CmpEq, d, temp(Hw::CmpEq, a, kZero), kZero);
        } else if (from == DataType::Bool) {
            const Reg one = temp(Hw::Shr, a, kZero, 31);
            if (to_float) emit(Hw::Shl, d, one, kZero, 16);
            else move(d, one);
        } else if (to_float) { // whole numbers beyond the format saturate
            Reg v = a;
            if (from == DataType::U32) v = temp(Hw::Select, constant(0x7FFFFFFF), a, temp(Hw::CmpLt, a, kZero));
            emit(Hw::Shl, d, clamp_raw(v, static_cast<uint32_t>(-32768), 32767), kZero, 16);
        } else { // truncate toward zero; u32 has no negatives
            const Reg v = to == DataType::U32 ? temp(Hw::Max, a, kZero) : temp(Hw::Add, a, temp(Hw::And, sign_mask(a), constant(0xFFFF)));
            emit(Hw::Sar, d, v, kZero, 16);
        }
    }

    void compare(const ir::Instruction& in) {
        const auto type = static_cast<DataType>(in.imm);
        const Reg d = reg(in.dst_reg);
        Reg a = reg(in.src0), b = reg(in.src1);
        const bool ordered = in.op == OpCode::CmpLt || in.op == OpCode::CmpLe;
        if (ordered && type == DataType::U32) {
            a = flipped(a);
            b = flipped(b);
        }
        switch (in.op) {
            case OpCode::CmpEq: emit(Hw::CmpEq, d, a, b); return;
            case OpCode::CmpNe: emit(Hw::CmpEq, d, temp(Hw::CmpEq, a, b), kZero); return;
            case OpCode::CmpLt: emit(Hw::CmpLt, d, a, b); return;
            default: emit(Hw::CmpEq, d, temp(Hw::CmpLt, b, a), kZero); return; // a <= b is not b < a
        }
    }

    void divide(const ir::Instruction& in) {
        const Reg d = reg(in.dst_reg), a = reg(in.src0), b = reg(in.src1);
        const bool integer = is_integer(in.dst_type);
        const uint32_t field = lane_field(std::max(1u, ir::lane_count(in.dst_type)));
        if (in.op == OpCode::Div) {
            emit(Hw::Div, d, a, b, (!integer ? kDivFixed : in.dst_type == DataType::U32 ? kDivUnsigned : kDivSigned) | field);
            return;
        }
        // The remainder of the raw values is the remainder of the fixed-point ones. By zero it is zero.
        const Reg q = temp(Hw::Div, a, b, (in.dst_type == DataType::U32 ? kDivUnsigned : kDivSigned) | field);
        const Reg rem = temp(Hw::Sub, a, temp(Hw::IMul, q, b));
        const Reg by_zero = temp(Hw::Sar, temp(Hw::Or, b, negate(b)), kZero, 31); // all ones where b != 0
        emit(Hw::And, d, rem, by_zero);
    }

    void matrix_times_vector(Reg dst, uint32_t matrix, Reg v, uint32_t n) {
        Reg sum = temp(Hw::Mul, reg(matrix), splat(v, 0));
        for (uint32_t c = 1; c < n; ++c) {
            const uint32_t mark = scratch_;
            emit(Hw::Fma, sum, reg(matrix + c), splat(v, c), sum);
            scratch_ = mark;
        }
        move(dst, sum);
    }

    void sample_texture(const ir::Instruction& in) {
        // Texel centers sit at half coordinates; the sampler wraps and blends from the texel at or
        // below its input, using the full-size image.
        const Reg texel = temp(Hw::Sub, temp(Hw::Shl, reg(in.src1), kZero, kTextureLog2), constant(kOne / 2));
        const Reg wrapped = temp(Hw::And, texel, constant((64u << 16) - 1));
        emit(Hw::Unpack, reg(in.dst_reg), temp(Hw::TexSample, wrapped));
    }

    void branch(Hw op, Reg condition, uint32_t target) {
        fixups_.emplace_back(emit(op, 0, condition), target);
    }

    void lower(const ir::Instruction& in) {
        const Reg d = ir::operand_widths(in).dst != 0 ? reg(in.dst_reg) : kZero;
        const auto a = [&] { return reg(in.src0); };
        const auto b = [&] { return reg(in.src1); };
        switch (in.op) {
            case OpCode::Nop: return;
            case OpCode::LoadInput: load_input(in); return;
            case OpCode::StoreOutput: store_output(in); return;
            case OpCode::Move: move(d, a()); return;
            case OpCode::LoadConstF32: constant_to(d, fixed_constant(in.imm)); return;
            case OpCode::LoadConstU32: constant_to(d, in.dst_type == DataType::Bool && in.imm != 0 ? 0xFFFFFFFFu : in.imm); return;
            case OpCode::ExtractField: {
                std::array<uint32_t, 4> s{8, 8, 8, 8};
                for (uint32_t i = 0; i < ir::swizzle_count(in.imm); ++i) s[i] = ir::swizzle_lane(in.imm, i);
                emit(Hw::Shuffle, d, a(), kZero, lanes(s[0], s[1], s[2], s[3]));
                return;
            }
            case OpCode::InsertField: {
                std::array<uint32_t, 4> s{0, 1, 2, 3};
                for (uint32_t i = 0; i < ir::swizzle_count(in.imm); ++i) s[ir::swizzle_lane(in.imm, i)] = 4 + i;
                emit(Hw::Shuffle, d, a(), b(), lanes(s[0], s[1], s[2], s[3]));
                return;
            }
            case OpCode::ConstructVec: {
                const uint32_t count[3] = {in.imm & 0xFu, (in.imm >> 4) & 0xFu, (in.imm >> 8) & 0xFu};
                std::array<uint32_t, 4> s{8, 8, 8, 8};
                uint32_t lane = 0;
                for (uint32_t i = 0; i < count[0]; ++i) s[lane++] = i;
                for (uint32_t i = 0; i < count[1]; ++i) s[lane++] = 4 + i;
                const Reg second = count[1] != 0 ? b() : kZero;
                if (count[2] == 0) {
                    emit(Hw::Shuffle, d, a(), second, lanes(s[0], s[1], s[2], s[3]));
                    return;
                }
                const Reg head = temp(Hw::Shuffle, a(), second, lanes(s[0], s[1], s[2], s[3]));
                std::array<uint32_t, 4> t{0, 1, 2, 3};
                for (uint32_t i = 0; i < count[2]; ++i) t[lane++] = 4 + i;
                emit(Hw::Shuffle, d, head, reg(in.src2), lanes(t[0], t[1], t[2], t[3]));
                return;
            }
            case OpCode::Convert: convert(d, a(), static_cast<DataType>(in.imm), in.dst_type); return;
            case OpCode::Add: emit(Hw::Add, d, a(), b()); return;
            case OpCode::Sub: emit(Hw::Sub, d, a(), b()); return;
            case OpCode::Mul: emit(is_integer(in.dst_type) ? Hw::IMul : Hw::Mul, d, a(), b()); return;
            case OpCode::Div:
            case OpCode::Mod: divide(in); return;
            case OpCode::BitAnd: emit(Hw::And, d, a(), b()); return;
            case OpCode::BitOr: emit(Hw::Or, d, a(), b()); return;
            case OpCode::BitXor: emit(Hw::Xor, d, a(), b()); return;
            case OpCode::Shl: emit(Hw::Shl, d, a(), b()); return;
            case OpCode::Shr: emit(in.dst_type == DataType::I32 ? Hw::Sar : Hw::Shr, d, a(), b()); return;
            case OpCode::FMA: emit(Hw::Fma, d, a(), b(), reg(in.src2)); return;
            case OpCode::Neg: emit(Hw::Sub, d, kZero, a()); return;
            case OpCode::Dot: emit(Hw::Dot, d, a(), b(), in.imm); return;
            case OpCode::Cross: {
                const Reg left = temp(Hw::Mul, temp(Hw::Shuffle, a(), kZero, lanes(1, 2, 0, 8)), temp(Hw::Shuffle, b(), kZero, lanes(2, 0, 1, 8)));
                const Reg right = temp(Hw::Mul, temp(Hw::Shuffle, a(), kZero, lanes(2, 0, 1, 8)), temp(Hw::Shuffle, b(), kZero, lanes(1, 2, 0, 8)));
                emit(Hw::Sub, d, left, right);
                return;
            }
            case OpCode::Normalize: normalize(d, a(), ir::lane_count(in.dst_type)); return;
            case OpCode::Return: emit(Hw::Halt); return;
            case OpCode::Branch:
                if (in.imm != index_ + 1) branch(Hw::Jump, 0, in.imm);
                return;
            case OpCode::BranchCond: branch(Hw::BranchZero, a(), in.imm); return;
            case OpCode::CmpEq:
            case OpCode::CmpNe:
            case OpCode::CmpLt:
            case OpCode::CmpLe: compare(in); return;
            case OpCode::LogicNot: emit(Hw::CmpEq, d, a(), kZero); return;
            case OpCode::Select: emit(Hw::Select, d, b(), a(), reg(in.src2)); return; // the hardware takes the true value first
            case OpCode::Math: math(in); return;
            case OpCode::MatMulVec: matrix_times_vector(d, in.src0, b(), in.imm); return;
            case OpCode::MatMulMat:
                for (uint32_t c = 0; c < in.imm; ++c) {
                    scratch_ = 0;
                    matrix_times_vector(reg(in.dst_reg + c), in.src0, reg(in.src1 + c), in.imm);
                }
                return;
            case OpCode::MatTranspose:
                for (uint32_t row = 0; row < in.imm; ++row) {
                    scratch_ = 0;
                    const Reg low = temp(Hw::Shuffle, reg(in.src0), reg(in.src0 + 1u), lanes(row, 4 + row, 8, 8));
                    const Reg high = in.imm == 4 ? temp(Hw::Shuffle, reg(in.src0 + 2u), reg(in.src0 + 3u), lanes(row, 4 + row, 8, 8))
                                                 : temp(Hw::Shuffle, reg(in.src0 + 2u), kZero, lanes(row, 8, 8, 8));
                    emit(Hw::Shuffle, reg(in.dst_reg + row), low, high, lanes(0, 1, 4, 5));
                }
                return;
            case OpCode::LoadPush: emit(Hw::Load, d, a(), 0, options_.push_constants); return;
            case OpCode::BufferLoad: {
                const auto [address, base] = element(in);
                const Reg low = temp(Hw::Load, address, kZero, base);
                const Reg high = temp(Hw::Load, address, kZero, base + 1);
                emit(Hw::Shuffle, d, low, high, lanes(0, 1, 4, 5));
                return;
            }
            case OpCode::BufferStore: {
                const auto [address, base] = element(in);
                emit(Hw::Store, 0, address, reg(in.src2), base);
                emit(Hw::Store, 0, address, temp(Hw::Shuffle, reg(in.src2), kZero, lanes(2, 3, 8, 8)), base + 1);
                return;
            }
            case OpCode::BDBDecodeTexel: sample_texture(in); return;
            case OpCode::LoadBuiltin: unsupported("camera, light or instance values");
            case OpCode::DDGMeanCurvature:
            case OpCode::DDGGaussianCurvature:
            case OpCode::DDGCotanWeight:
            case OpCode::DDGExteriorDeriv:
            case OpCode::DDGFetchHalfEdge:
            case OpCode::DDGFetchVertex:
            case OpCode::BDBFetchDDGPatch: unsupported("mesh geometry inside a shader");
            case OpCode::RTTraceRay: unsupported("ray tracing from inside a shader");
            case OpCode::Call:
            case OpCode::BDBDecompressBlock:
            case OpCode::RTReportHit: break;
        }
        unsupported(std::string(ir::to_string(in.op)));
    }
};

} // namespace

Program compile(const ir::FunctionIR& fn, const Options& options) { return Generator(fn, options).run(); }

} // namespace bwgf::gpu_codegen
