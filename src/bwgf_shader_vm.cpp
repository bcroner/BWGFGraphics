#include "bwgf/bwgf_ref_backend.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace bwgf::ref {

using ir::DataType;
using ir::MathFn;
using ir::OpCode;

// -----------------------------------------------------------------------------
// ShaderHost defaults: an empty scene
// -----------------------------------------------------------------------------
Vec4f ShaderHost::sample_texel(uint32_t, float u, float v) {
    // The stand-in material used wherever no texture is bound.
    const bool odd = ((static_cast<int64_t>(std::floor(u * 12.0f)) + static_cast<int64_t>(std::floor(v * 12.0f))) & 1) != 0;
    return {0.25f + 0.65f * u, (odd ? 0.90f : 0.35f) * 0.75f, 0.35f + 0.65f * v, 1.0f};
}
void ShaderHost::fetch_patch(uint32_t, uint32_t, std::span<Register> face) { std::fill(face.begin(), face.end(), Register{}); }
void ShaderHost::fetch_halfedge(uint32_t, uint32_t, std::span<Register> he) { std::fill(he.begin(), he.end(), Register{}); }
void ShaderHost::fetch_vertex(uint32_t, uint32_t, std::span<Register> v) { std::fill(v.begin(), v.end(), Register{}); }
float ShaderHost::exterior_derivative(uint32_t, uint32_t, uint32_t) { return 0.0f; }
void ShaderHost::trace_ray(uint32_t, std::span<const Register>, std::span<Register> payload) { payload[1] = Register{}; }
Register ShaderHost::load_buffer(uint32_t, uint32_t) { return {}; }
void ShaderHost::store_buffer(uint32_t, uint32_t, const Register&) {}
uint32_t ShaderHost::push_constant(uint32_t) { return 0; }
void ShaderHost::builtin(ir::Builtin, std::span<Register> out) { std::fill(out.begin(), out.end(), Register{}); }

namespace {

// Register files are reused between invocations, one per level of trace_ray recursion.
struct RegisterPool {
    std::vector<std::vector<Register>> files;
    size_t depth{0};
};
thread_local RegisterPool pool;

class RegisterFile {
public:
    explicit RegisterFile(size_t count) {
        if (pool.files.size() <= pool.depth) pool.files.emplace_back();
        auto& file = pool.files[pool.depth++];
        file.assign(count, Register{});
        data_ = file.data(); // stays put when pool.files grows: moving a vector keeps its storage
    }
    ~RegisterFile() { --pool.depth; }
    RegisterFile(const RegisterFile&) = delete;
    RegisterFile& operator=(const RegisterFile&) = delete;
    Register* data() const noexcept { return data_; }

private:
    Register* data_;
};

bool is_integer(DataType t) noexcept { return t == DataType::I32 || t == DataType::U32 || t == DataType::Bool; }

template <typename F>
Register map(const Register& a, F f) {
    Register r;
    for (size_t i = 0; i < 4; ++i) r.set(i, f(a.f(i)));
    return r;
}
template <typename F>
Register map(const Register& a, const Register& b, F f) {
    Register r;
    for (size_t i = 0; i < 4; ++i) r.set(i, f(a.f(i), b.f(i)));
    return r;
}

uint32_t integer_op(OpCode op, DataType type, uint32_t a, uint32_t b) noexcept {
    const auto sa = static_cast<int32_t>(a), sb = static_cast<int32_t>(b);
    const bool is_signed = type == DataType::I32;
    switch (op) {
        case OpCode::Add: return a + b;
        case OpCode::Sub: return a - b;
        case OpCode::Mul: return a * b;
        case OpCode::Div:
            if (b == 0) return 0;
            if (!is_signed) return a / b;
            return sb == -1 ? 0u - a : static_cast<uint32_t>(sa / sb);
        case OpCode::Mod:
            if (b == 0) return 0;
            if (!is_signed) return a % b;
            return sb == -1 ? 0u : static_cast<uint32_t>(sa % sb);
        case OpCode::BitAnd: return a & b;
        case OpCode::BitOr: return a | b;
        case OpCode::BitXor: return a ^ b;
        case OpCode::Shl: return a << (b & 31u);
        case OpCode::Shr: return is_signed ? static_cast<uint32_t>(sa >> (b & 31u)) : a >> (b & 31u);
        default: return 0;
    }
}

float float_op(OpCode op, float a, float b) noexcept {
    switch (op) {
        case OpCode::Add: return a + b;
        case OpCode::Sub: return a - b;
        case OpCode::Mul: return a * b;
        case OpCode::Div: return b != 0.0f ? a / b : 0.0f;
        case OpCode::Mod: return b != 0.0f ? std::fmod(a, b) : 0.0f;
        default: return 0.0f;
    }
}

bool compare(OpCode op, DataType type, const Register& a, const Register& b) noexcept {
    auto test = [op](auto x, auto y) {
        switch (op) {
            case OpCode::CmpEq: return x == y;
            case OpCode::CmpNe: return x != y;
            case OpCode::CmpLt: return x < y;
            default: return x <= y;
        }
    };
    if (type == DataType::I32) return test(a.i(), b.i());
    if (is_integer(type)) return test(a.u(), b.u());
    return test(a.f(0), b.f(0));
}

uint32_t convert(uint32_t bits, DataType from, DataType to) noexcept {
    const bool from_float = !is_integer(from) && from != DataType::AccelStruct;
    const bool to_float = to == DataType::F32 || to == DataType::F16;
    if (to == DataType::Bool) return from_float ? std::bit_cast<float>(bits) != 0.0f : bits != 0;
    if (from_float && to_float) return bits;
    if (to_float) {
        return std::bit_cast<uint32_t>(from == DataType::I32 ? static_cast<float>(static_cast<int32_t>(bits))
                                                             : static_cast<float>(bits));
    }
    if (!from_float) return bits;
    const double v = std::trunc(static_cast<double>(std::bit_cast<float>(bits))); // saturates; NaN becomes 0
    if (std::isnan(v)) return 0;
    if (to == DataType::I32) return static_cast<uint32_t>(static_cast<int32_t>(std::clamp(v, -2147483648.0, 2147483647.0)));
    return static_cast<uint32_t>(std::clamp(v, 0.0, 4294967295.0));
}

float dot_lanes(const Register& a, const Register& b, uint32_t lanes) noexcept {
    float s = 0.0f;
    for (uint32_t i = 0; i < lanes; ++i) s += a.f(i) * b.f(i);
    return s;
}

Register integer_math(MathFn fn, DataType type, const Register& a, const Register& b, const Register& c) noexcept {
    auto pick = [&](auto x, auto lo, auto hi) {
        using T = decltype(x);
        switch (fn) {
            case MathFn::Min: return std::min<T>(x, lo);
            case MathFn::Max: return std::max<T>(x, lo);
            default: return std::min<T>(std::max<T>(x, lo), hi);
        }
    };
    if (type == DataType::I32) {
        const int32_t x = a.i();
        if (fn == MathFn::Abs) return Register::word(x < 0 ? 0u - a.u() : a.u());
        if (fn == MathFn::Sign) return Register::word(static_cast<uint32_t>((x > 0) - (x < 0)));
        return Register::word(static_cast<uint32_t>(pick(x, b.i(), c.i())));
    }
    if (fn == MathFn::Abs) return a;
    if (fn == MathFn::Sign) return Register::word(a.u() != 0);
    return Register::word(pick(a.u(), b.u(), c.u()));
}

Register float_math(MathFn fn, uint32_t lanes, const Register& a, const Register& b, const Register& c) {
    switch (fn) {
        case MathFn::Abs: return map(a, [](float x) { return std::abs(x); });
        case MathFn::Sign: return map(a, [](float x) { return static_cast<float>((x > 0.0f) - (x < 0.0f)); });
        case MathFn::Floor: return map(a, [](float x) { return std::floor(x); });
        case MathFn::Ceil: return map(a, [](float x) { return std::ceil(x); });
        case MathFn::Fract: return map(a, [](float x) { return x - std::floor(x); });
        case MathFn::Round: return map(a, [](float x) { return std::nearbyint(x); });
        case MathFn::Sqrt: return map(a, [](float x) { return std::sqrt(std::max(x, 0.0f)); });
        case MathFn::InverseSqrt: return map(a, [](float x) { return x > 0.0f ? 1.0f / std::sqrt(x) : 0.0f; });
        case MathFn::Exp: return map(a, [](float x) { return std::exp(x); });
        case MathFn::Log: return map(a, [](float x) { return std::log(x); });
        case MathFn::Exp2: return map(a, [](float x) { return std::exp2(x); });
        case MathFn::Log2: return map(a, [](float x) { return std::log2(x); });
        case MathFn::Sin: return map(a, [](float x) { return std::sin(x); });
        case MathFn::Cos: return map(a, [](float x) { return std::cos(x); });
        case MathFn::Tan: return map(a, [](float x) { return std::tan(x); });
        case MathFn::Asin: return map(a, [](float x) { return std::asin(std::clamp(x, -1.0f, 1.0f)); });
        case MathFn::Acos: return map(a, [](float x) { return std::acos(std::clamp(x, -1.0f, 1.0f)); });
        case MathFn::Atan: return map(a, [](float x) { return std::atan(x); });
        case MathFn::Saturate: return map(a, [](float x) { return std::min(std::max(x, 0.0f), 1.0f); });
        case MathFn::Length: return Register::scalar(std::sqrt(dot_lanes(a, a, lanes)));
        case MathFn::Min: return map(a, b, [](float x, float y) { return std::min(x, y); });
        case MathFn::Max: return map(a, b, [](float x, float y) { return std::max(x, y); });
        case MathFn::Pow: return map(a, b, [](float x, float y) { return std::pow(x, y); });
        case MathFn::Atan2: return map(a, b, [](float y, float x) { return std::atan2(y, x); });
        case MathFn::Step: return map(a, b, [](float edge, float x) { return x < edge ? 0.0f : 1.0f; });
        case MathFn::Reflect: {
            const float k = 2.0f * dot_lanes(a, b, lanes);
            return map(a, b, [k](float i, float n) { return i - k * n; });
        }
        case MathFn::Distance: {
            const Register d = map(a, b, [](float x, float y) { return x - y; });
            return Register::scalar(std::sqrt(dot_lanes(d, d, lanes)));
        }
        case MathFn::Clamp: {
            Register r;
            for (size_t i = 0; i < 4; ++i) r.set(i, std::min(std::max(a.f(i), b.f(i)), c.f(i)));
            return r;
        }
        case MathFn::Mix: {
            Register r;
            for (size_t i = 0; i < 4; ++i) r.set(i, a.f(i) + (b.f(i) - a.f(i)) * c.f(i));
            return r;
        }
        case MathFn::Smoothstep: {
            Register r;
            for (size_t i = 0; i < 4; ++i) {
                const float span = b.f(i) - a.f(i);
                const float t = span != 0.0f ? std::clamp((c.f(i) - a.f(i)) / span, 0.0f, 1.0f) : 0.0f;
                r.set(i, t * t * (3.0f - 2.0f * t));
            }
            return r;
        }
        case MathFn::Count: break;
    }
    return {};
}

Register mat_mul_vec(const Register* m, const Register& v, uint32_t n) noexcept {
    Register r;
    for (uint32_t row = 0; row < n; ++row) {
        float s = 0.0f;
        for (uint32_t col = 0; col < n; ++col) s += m[col].f(row) * v.f(col);
        r.set(row, s);
    }
    return r;
}

} // namespace

void ShaderVM::run(const ir::FunctionIR& fn, std::span<const Register> inputs, std::span<Register> outputs,
                   ShaderHost& host) const {
    const RegisterFile file(fn.max_registers);
    Register* const r = file.data();
    const ir::Instruction* const code = fn.instructions.data();

    size_t pc = 0;
    for (uint64_t steps = 0;; ++steps) {
        if (steps == STEP_LIMIT) {
            throw std::runtime_error("Shader '" + fn.name + "' ran " + std::to_string(STEP_LIMIT) +
                                     " instructions without returning; is a loop endless?");
        }
        const ir::Instruction& in = code[pc++];
        switch (in.op) {
            case OpCode::Nop: break;
            case OpCode::LoadInput: r[in.dst_reg] = in.imm < inputs.size() ? inputs[in.imm] : Register{}; break;
            case OpCode::StoreOutput:
                if (in.dst_reg < outputs.size()) outputs[in.dst_reg] = r[in.src0];
                break;
            case OpCode::Move: r[in.dst_reg] = r[in.src0]; break;
            case OpCode::LoadConstF32:
            case OpCode::LoadConstU32: r[in.dst_reg] = Register::word(in.imm); break;
            case OpCode::ExtractField: {
                const Register s = r[in.src0];
                Register d;
                for (uint32_t i = 0; i < ir::swizzle_count(in.imm); ++i) d.bits[i] = s.bits[ir::swizzle_lane(in.imm, i)];
                r[in.dst_reg] = d;
                break;
            }
            case OpCode::InsertField: {
                Register d = r[in.src0];
                const Register s = r[in.src1];
                for (uint32_t i = 0; i < ir::swizzle_count(in.imm); ++i) d.bits[ir::swizzle_lane(in.imm, i)] = s.bits[i];
                r[in.dst_reg] = d;
                break;
            }
            case OpCode::ConstructVec: {
                const uint16_t srcs[3] = {in.src0, in.src1, in.src2};
                Register d;
                uint32_t lane = 0;
                for (uint32_t s = 0; s < 3; ++s) {
                    for (uint32_t i = 0; i < ((in.imm >> (s * 4)) & 0xFu); ++i) d.bits[lane++] = r[srcs[s]].bits[i];
                }
                r[in.dst_reg] = d;
                break;
            }
            case OpCode::Convert:
                r[in.dst_reg] = Register::word(convert(r[in.src0].u(), static_cast<DataType>(in.imm), in.dst_type));
                break;
            case OpCode::Add: case OpCode::Sub: case OpCode::Mul: case OpCode::Div: case OpCode::Mod:
            case OpCode::BitAnd: case OpCode::BitOr: case OpCode::BitXor: case OpCode::Shl: case OpCode::Shr: {
                const Register a = r[in.src0], b = r[in.src1];
                if (is_integer(in.dst_type)) {
                    r[in.dst_reg] = Register::word(integer_op(in.op, in.dst_type, a.u(), b.u()));
                } else {
                    r[in.dst_reg] = map(a, b, [op = in.op](float x, float y) { return float_op(op, x, y); });
                }
                break;
            }
            case OpCode::FMA: {
                const Register a = r[in.src0], b = r[in.src1], c = r[in.src2];
                Register d;
                for (size_t i = 0; i < 4; ++i) d.set(i, std::fma(a.f(i), b.f(i), c.f(i)));
                r[in.dst_reg] = d;
                break;
            }
            case OpCode::Neg:
                r[in.dst_reg] = in.dst_type == DataType::I32 ? Register::word(0u - r[in.src0].u())
                                                             : map(r[in.src0], [](float x) { return -x; });
                break;
            case OpCode::Dot: r[in.dst_reg] = Register::scalar(dot_lanes(r[in.src0], r[in.src1], in.imm)); break;
            case OpCode::Cross:
                r[in.dst_reg] = Register::vec(scene::cross(r[in.src0].to_vec3(), r[in.src1].to_vec3()));
                break;
            case OpCode::Normalize: {
                const Register a = r[in.src0];
                const float len = std::sqrt(dot_lanes(a, a, ir::lane_count(in.dst_type)));
                r[in.dst_reg] = len > 0.0f ? map(a, [len](float x) { return x / len; }) : Register{};
                break;
            }
            case OpCode::Return: return;
            case OpCode::Branch: pc = in.imm; break;
            case OpCode::BranchCond:
                if (r[in.src0].u() == 0) pc = in.imm;
                break;
            case OpCode::CmpEq: case OpCode::CmpNe: case OpCode::CmpLt: case OpCode::CmpLe:
                r[in.dst_reg] = Register::word(compare(in.op, static_cast<DataType>(in.imm), r[in.src0], r[in.src1]));
                break;
            case OpCode::LogicNot: r[in.dst_reg] = Register::word(r[in.src0].u() == 0); break;
            case OpCode::Select: r[in.dst_reg] = r[in.src2].u() != 0 ? r[in.src1] : r[in.src0]; break;
            case OpCode::Math: {
                const auto id = static_cast<MathFn>(in.imm & 0xFFu);
                r[in.dst_reg] = is_integer(in.dst_type)
                                    ? integer_math(id, in.dst_type, r[in.src0], r[in.src1], r[in.src2])
                                    : float_math(id, in.imm >> 8, r[in.src0], r[in.src1], r[in.src2]);
                break;
            }
            case OpCode::MatMulVec: r[in.dst_reg] = mat_mul_vec(&r[in.src0], r[in.src1], in.imm); break;
            case OpCode::MatMulMat: {
                std::array<Register, 4> d;
                for (uint32_t c = 0; c < in.imm; ++c) d[c] = mat_mul_vec(&r[in.src0], r[in.src1 + c], in.imm);
                std::copy_n(d.begin(), in.imm, &r[in.dst_reg]);
                break;
            }
            case OpCode::MatTranspose: {
                std::array<Register, 4> d{};
                for (uint32_t c = 0; c < in.imm; ++c) {
                    for (uint32_t row = 0; row < in.imm; ++row) d[row].bits[c] = r[in.src0 + c].bits[row];
                }
                std::copy_n(d.begin(), in.imm, &r[in.dst_reg]);
                break;
            }
            case OpCode::LoadBuiltin: {
                const auto id = static_cast<ir::Builtin>(in.imm);
                host.builtin(id, {&r[in.dst_reg], id == ir::Builtin::ViewProjection ? size_t{4} : size_t{1}});
                break;
            }
            case OpCode::LoadPush: r[in.dst_reg] = Register::word(host.push_constant(r[in.src0].u())); break;
            case OpCode::BufferLoad: r[in.dst_reg] = host.load_buffer(r[in.src0].u(), r[in.src1].u()); break;
            case OpCode::BufferStore: host.store_buffer(r[in.src0].u(), r[in.src1].u(), r[in.src2]); break;

            // ddg_vertex carries its pointwise curvature, ddg_halfedge its cotangent weight.
            case OpCode::DDGMeanCurvature: r[in.dst_reg] = r[in.src0 + 3]; break;
            case OpCode::DDGGaussianCurvature: r[in.dst_reg] = r[in.src0 + 4]; break;
            case OpCode::DDGCotanWeight: r[in.dst_reg] = r[in.src1 + 6]; break;
            case OpCode::DDGExteriorDeriv:
                r[in.dst_reg] = Register::scalar(
                    host.exterior_derivative(r[in.src1].u(), r[in.src0 + 1].u(), r[in.src0 + 2].u()));
                break;
            case OpCode::DDGFetchHalfEdge:
                host.fetch_halfedge(r[in.src0].u(), r[in.src1].u(), {&r[in.dst_reg], ir::register_count(DataType::DDGHalfEdge)});
                break;
            case OpCode::DDGFetchVertex:
                host.fetch_vertex(r[in.src0].u(), r[in.src1].u(), {&r[in.dst_reg], ir::register_count(DataType::DDGVertex)});
                break;
            case OpCode::BDBDecodeTexel: {
                const Vec4f t = host.sample_texel(r[in.src0].u(), r[in.src1].f(0), r[in.src1].f(1));
                r[in.dst_reg] = Register::vec(t.x, t.y, t.z, t.w);
                break;
            }
            case OpCode::BDBFetchDDGPatch:
                host.fetch_patch(r[in.src0].u(), r[in.src1].u(), {&r[in.dst_reg], ir::register_count(DataType::DDGFace)});
                break;
            case OpCode::RTTraceRay:
                host.trace_ray(r[in.src0].u(), {&r[in.src1], ir::register_count(DataType::RayDesc)},
                               {&r[in.src2], ir::register_count(DataType::RayPayload)});
                break;
            case OpCode::Call:
            case OpCode::BDBDecompressBlock:
            case OpCode::RTReportHit:
                throw std::runtime_error("Unsupported opcode " + std::string(ir::to_string(in.op)));
        }
    }
}

Vec4f ShaderVM::execute(const ir::FunctionIR& fn, std::span<const Vec4f> inputs, const ShaderContext* ctx) const {
    std::vector<Register> regs(fn.input_slots);
    for (size_t p = 0; p < fn.params.size(); ++p) {
        const size_t slot = fn.params[p].reg; // entry parameters occupy the first registers in slot order
        const DataType type = fn.params[p].type;
        const Vec4f in = p < inputs.size() ? inputs[p] : Vec4f{0.0f, 0.0f, 0.0f, 0.0f};
        if (type == DataType::DDGVertex && ctx) {
            regs[slot + 0] = Register::vec(ctx->world_pos);
            regs[slot + 1] = Register::vec(ctx->normal);
            regs[slot + 2] = Register::vec(ctx->uv);
            regs[slot + 3] = Register::vec(ctx->mean_curvature);
            regs[slot + 4] = Register::scalar(ctx->gaussian_curvature);
        } else if (is_integer(type) || type == DataType::AccelStruct) {
            regs[slot] = Register::word(convert(std::bit_cast<uint32_t>(in.x), DataType::F32,
                                                type == DataType::AccelStruct ? DataType::U32 : type));
        } else if (ir::lane_count(type) != 0) {
            regs[slot] = Register::vec(in.x, in.y, in.z, in.w);
        }
    }
    std::vector<Register> out(std::max<size_t>(fn.output_slots, 1));
    ShaderHost host;
    run(fn, regs, out, host);
    return out[0].to_vec4();
}

} // namespace bwgf::ref
