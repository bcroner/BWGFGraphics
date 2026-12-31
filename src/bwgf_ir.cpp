#include "bwgf/bwgf_ir.hpp"

#include <array>
#include <bit>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>

namespace bwgf::ir {

static_assert(std::endian::native == std::endian::little, "BWGI is little-endian; add byte swaps for this host");

namespace {

constexpr BuiltinField kVertexFields[] = {
    {"position", DataType::Vec3},       {"normal", DataType::Vec3},
    {"uv", DataType::Vec2},             {"mean_curvature", DataType::Vec3},
    {"gaussian_curvature", DataType::F32}, {"dual_area", DataType::F32},
    {"index", DataType::U32},           {"patch_id", DataType::U32},
    {"tex_handle", DataType::U32},      {"atomic_number", DataType::U32}};

constexpr BuiltinField kHalfEdgeFields[] = {
    {"index", DataType::U32}, {"origin", DataType::U32}, {"target", DataType::U32},
    {"next", DataType::U32},  {"twin", DataType::U32},   {"face", DataType::U32},
    {"cotan_weight", DataType::F32}, {"vector", DataType::Vec3}};

constexpr BuiltinField kFaceFields[] = {
    {"index", DataType::U32}, {"v0", DataType::U32}, {"v1", DataType::U32}, {"v2", DataType::U32},
    {"area", DataType::F32},  {"normal", DataType::Vec3}, {"centroid", DataType::Vec3}};

constexpr BuiltinField kRayFields[] = {
    {"origin", DataType::Vec3}, {"direction", DataType::Vec3}, {"t_min", DataType::F32}, {"t_max", DataType::F32}};

constexpr BuiltinField kPayloadFields[] = {
    {"color", DataType::Vec4},          {"hit", DataType::Bool},
    {"t", DataType::F32},               {"position", DataType::Vec3},
    {"normal", DataType::Vec3},         {"uv", DataType::Vec2},
    {"mean_curvature", DataType::Vec3}, {"gaussian_curvature", DataType::F32},
    {"prim_id", DataType::U32},         {"barycentrics", DataType::Vec2},
    {"depth", DataType::U32}};

template <typename T>
void write_pod(std::vector<uint8_t>& buf, const T& val) {
    static_assert(std::is_trivially_copyable_v<T>);
    const size_t at = buf.size();
    buf.resize(at + sizeof(T));
    std::memcpy(buf.data() + at, &val, sizeof(T));
}

uint16_t checked_u16(size_t n, const char* what) {
    if (n > std::numeric_limits<uint16_t>::max()) {
        throw std::length_error(std::string("BWGI: too many ") + what);
    }
    return static_cast<uint16_t>(n);
}

void write_str(std::vector<uint8_t>& buf, const std::string& s) {
    write_pod(buf, checked_u16(s.size(), "characters in a name"));
    buf.insert(buf.end(), s.begin(), s.end());
}

class ByteReader {
public:
    explicit ByteReader(std::span<const uint8_t> data) : data_(data) {}

    template <typename T>
    T read() {
        if (data_.size() - offset_ < sizeof(T)) throw std::runtime_error("BWGI: truncated bytecode");
        T val{};
        std::memcpy(&val, data_.data() + offset_, sizeof(T));
        offset_ += sizeof(T);
        return val;
    }

    std::string read_str() {
        const uint16_t len = read<uint16_t>();
        if (data_.size() - offset_ < len) throw std::runtime_error("BWGI: truncated string");
        std::string s(reinterpret_cast<const char*>(data_.data() + offset_), len);
        offset_ += len;
        return s;
    }

    size_t remaining() const noexcept { return data_.size() - offset_; }

private:
    std::span<const uint8_t> data_;
    size_t offset_{0};
};

constexpr size_t kInstructionBytes = 15;

bool valid_type(DataType t) noexcept { return to_string(t) != "?"; }

uint32_t math_operands(MathFn fn) noexcept {
    if (fn <= MathFn::Length) return 1;
    if (fn <= MathFn::Distance) return 2;
    return 3;
}

uint32_t builtin_registers(Builtin b) noexcept { return b == Builtin::ViewProjection ? 4 : 1; }

} // namespace

std::span<const BuiltinField> builtin_fields(DataType type) noexcept {
    switch (type) {
        case DataType::DDGVertex: return kVertexFields;
        case DataType::DDGHalfEdge: return kHalfEdgeFields;
        case DataType::DDGFace: return kFaceFields;
        case DataType::RayDesc: return kRayFields;
        case DataType::RayPayload: return kPayloadFields;
        default: return {};
    }
}

uint32_t lane_count(DataType type) noexcept {
    switch (type) {
        case DataType::F32: case DataType::F16: case DataType::I32:
        case DataType::U32: case DataType::Bool: case DataType::AccelStruct: return 1;
        case DataType::Vec2: return 2;
        case DataType::Vec3: return 3;
        case DataType::Vec4: return 4;
        default: return 0;
    }
}

uint32_t register_count(DataType type) noexcept {
    if (lane_count(type) != 0) return 1;
    if (type == DataType::Mat3) return 3;
    if (type == DataType::Mat4) return 4;
    return static_cast<uint32_t>(builtin_fields(type).size());
}

OperandWidths operand_widths(const Instruction& inst) noexcept {
    const uint32_t d = register_count(inst.dst_type);
    switch (inst.op) {
        case OpCode::Nop: return {};
        case OpCode::LoadInput:
        case OpCode::LoadConstF32:
        case OpCode::LoadConstU32: return {1, {0, 0, 0}};
        case OpCode::StoreOutput: return {0, {1, 0, 0}, true}; // dst_reg is an output slot
        case OpCode::Move:
        case OpCode::ExtractField:
        case OpCode::Convert:
        case OpCode::Normalize:
        case OpCode::Neg:
        case OpCode::LogicNot:
        case OpCode::LoadPush: return {1, {1, 0, 0}};
        case OpCode::ConstructVec: {
            OperandWidths w{1, {0, 0, 0}};
            for (uint32_t i = 0; i < 3; ++i) w.src[i] = ((inst.imm >> (i * 4)) & 0xFu) ? 1u : 0u;
            return w;
        }
        case OpCode::InsertField:
        case OpCode::Add: case OpCode::Sub: case OpCode::Mul: case OpCode::Div:
        case OpCode::Dot: case OpCode::Cross: case OpCode::Mod:
        case OpCode::BitAnd: case OpCode::BitOr: case OpCode::BitXor:
        case OpCode::Shl: case OpCode::Shr:
        case OpCode::CmpEq: case OpCode::CmpNe: case OpCode::CmpLt: case OpCode::CmpLe:
        case OpCode::BufferLoad: return {1, {1, 1, 0}};
        case OpCode::FMA:
        case OpCode::Select: return {1, {1, 1, 1}};
        case OpCode::Return: return {0, {0, 0, 0}, true};
        case OpCode::Branch: return {0, {0, 0, 0}, true};
        case OpCode::BranchCond: return {0, {1, 0, 0}, true};
        case OpCode::Math: {
            const uint32_t id = inst.imm & 0xFFu;
            if (id >= static_cast<uint32_t>(MathFn::Count)) return {0, {0, 0, 0}, false, false};
            const uint32_t n = math_operands(static_cast<MathFn>(id));
            return {1, {1, n > 1 ? 1u : 0u, n > 2 ? 1u : 0u}};
        }
        case OpCode::MatMulVec: return {1, {inst.imm, 1, 0}, false, inst.imm == 3 || inst.imm == 4};
        case OpCode::MatMulMat: return {inst.imm, {inst.imm, inst.imm, 0}, false, inst.imm == 3 || inst.imm == 4};
        case OpCode::MatTranspose: return {inst.imm, {inst.imm, 0, 0}, false, inst.imm == 3 || inst.imm == 4};
        case OpCode::LoadBuiltin:
            if (inst.imm >= static_cast<uint32_t>(Builtin::Count)) return {0, {0, 0, 0}, false, false};
            return {builtin_registers(static_cast<Builtin>(inst.imm)), {0, 0, 0}};
        case OpCode::BufferStore: return {0, {1, 1, 1}, true};
        case OpCode::DDGMeanCurvature:
        case OpCode::DDGGaussianCurvature: return {1, {register_count(DataType::DDGVertex), 0, 0}};
        case OpCode::DDGCotanWeight: return {1, {0, register_count(DataType::DDGHalfEdge), 0}};
        case OpCode::DDGExteriorDeriv: return {1, {register_count(DataType::DDGHalfEdge), 1, 0}};
        case OpCode::BDBDecodeTexel: return {1, {1, 1, 0}};
        case OpCode::DDGFetchHalfEdge: return {d, {1, 1, 0}, false, inst.dst_type == DataType::DDGHalfEdge};
        case OpCode::DDGFetchVertex: return {d, {1, 1, 0}, false, inst.dst_type == DataType::DDGVertex};
        case OpCode::BDBFetchDDGPatch: return {d, {1, 1, 0}, false, inst.dst_type == DataType::DDGFace};
        case OpCode::RTTraceRay:
            return {0, {1, register_count(DataType::RayDesc), register_count(DataType::RayPayload)}, true};
        case OpCode::Call:
        case OpCode::BDBDecompressBlock:
        case OpCode::RTReportHit: break;
    }
    return {0, {0, 0, 0}, true, false};
}

const FunctionIR* Module::find(ShaderStage stage) const noexcept {
    for (const auto& fn : functions) if (fn.stage == stage) return &fn;
    return nullptr;
}

const StructDef* Module::find_struct(std::string_view name) const noexcept {
    for (const auto& st : structs) if (st.name == name) return &st;
    return nullptr;
}

void Module::validate() const {
    for (const auto& fn : functions) {
        auto fail = [&fn](size_t pc, const std::string& why) {
            throw std::runtime_error("BWGI: function '" + fn.name + "', instruction " + std::to_string(pc) + ": " + why);
        };
        if (fn.stage < ShaderStage::Vertex || fn.stage > ShaderStage::Miss) fail(0, "unknown shader stage");
        if (fn.input_slots > fn.max_registers) fail(0, "more input slots than registers");
        if (fn.instructions.empty() || fn.instructions.back().op != OpCode::Return) {
            fail(fn.instructions.size(), "function does not end in Return");
        }
        for (size_t pc = 0; pc < fn.instructions.size(); ++pc) {
            const Instruction& in = fn.instructions[pc];
            const OperandWidths w = operand_widths(in);
            if (!w.known) fail(pc, "unsupported opcode " + std::string(to_string(in.op)));
            if (uint32_t{in.dst_reg} + w.dst > fn.max_registers) fail(pc, "destination register out of range");
            const uint32_t srcs[3] = {in.src0, in.src1, in.src2};
            for (int i = 0; i < 3; ++i) {
                if (w.src[i] != 0 && srcs[i] + w.src[i] > fn.max_registers) fail(pc, "source register out of range");
            }
            if ((in.op == OpCode::Branch || in.op == OpCode::BranchCond) && in.imm >= fn.instructions.size()) {
                fail(pc, "branch target out of range");
            }
            if (in.op == OpCode::LoadInput && in.imm >= fn.input_slots) fail(pc, "input slot out of range");
            if (in.op == OpCode::StoreOutput && in.dst_reg >= fn.output_slots) fail(pc, "output slot out of range");
            if ((in.op == OpCode::ExtractField || in.op == OpCode::InsertField) &&
                (swizzle_count(in.imm) == 0 || swizzle_count(in.imm) > 4)) fail(pc, "bad swizzle mask");
            if (in.op == OpCode::ConstructVec && (in.imm & 0xFu) + ((in.imm >> 4) & 0xFu) + ((in.imm >> 8) & 0xFu) > 4) {
                fail(pc, "vector constructor has more than four lanes");
            }
            if (in.op == OpCode::Dot && (in.imm == 0 || in.imm > 4)) fail(pc, "bad lane count");
            if (in.op == OpCode::Math && ((in.imm >> 8) == 0 || (in.imm >> 8) > 4)) fail(pc, "bad lane count");
        }
    }
}

std::vector<uint8_t> Module::serialize() const {
    std::vector<uint8_t> out;
    out.reserve(1024);

    write_pod(out, IR_MAGIC);
    write_pod(out, IR_VERSION_MAJOR);
    write_pod(out, IR_VERSION_MINOR);
    write_pod(out, checked_u16(structs.size(), "structs"));
    write_pod(out, checked_u16(functions.size(), "functions"));

    for (const auto& st : structs) {
        write_str(out, st.name);
        write_pod(out, checked_u16(st.fields.size(), "struct fields"));
        for (const auto& f : st.fields) {
            write_str(out, f.name);
            write_pod(out, static_cast<uint8_t>(f.type));
            write_pod(out, f.offset_bytes);
            write_str(out, f.type_name);
        }
    }

    for (const auto& fn : functions) {
        write_str(out, fn.name);
        write_pod(out, static_cast<uint8_t>(fn.stage));
        write_pod(out, static_cast<uint8_t>(fn.return_type));
        write_str(out, fn.return_type_name);
        write_pod(out, fn.max_registers);
        write_pod(out, fn.input_slots);
        write_pod(out, fn.output_slots);
        for (uint16_t g : fn.workgroup) write_pod(out, g);
        write_pod(out, checked_u16(fn.params.size(), "parameters"));
        for (const auto& p : fn.params) {
            write_str(out, p.name);
            write_pod(out, static_cast<uint8_t>(p.type));
            write_pod(out, p.reg);
            write_str(out, p.type_name);
        }
        write_pod(out, static_cast<uint32_t>(fn.instructions.size()));
        for (const auto& inst : fn.instructions) {
            write_pod(out, static_cast<uint16_t>(inst.op));
            write_pod(out, static_cast<uint8_t>(inst.dst_type));
            write_pod(out, inst.dst_reg);
            write_pod(out, inst.src0);
            write_pod(out, inst.src1);
            write_pod(out, inst.src2);
            write_pod(out, inst.imm);
        }
    }
    return out;
}

Module Module::deserialize(std::span<const uint8_t> bytecode) {
    ByteReader r(bytecode);
    if (bytecode.size() < 4 || r.read<uint32_t>() != IR_MAGIC) throw std::runtime_error("BWGI: bad magic");
    const uint16_t major = r.read<uint16_t>();
    const uint16_t minor = r.read<uint16_t>();
    if (major != IR_VERSION_MAJOR || minor != IR_VERSION_MINOR) {
        throw std::runtime_error("BWGI: version " + std::to_string(major) + "." + std::to_string(minor) +
                                 " bytecode, expected " + std::to_string(IR_VERSION_MAJOR) + "." +
                                 std::to_string(IR_VERSION_MINOR) + "; recompile the shader with this bwgslc");
    }
    const uint16_t struct_count = r.read<uint16_t>();
    const uint16_t fn_count = r.read<uint16_t>();

    auto read_type = [&r] {
        const auto t = static_cast<DataType>(r.read<uint8_t>());
        if (!valid_type(t)) throw std::runtime_error("BWGI: unknown data type");
        return t;
    };

    Module mod;
    for (uint16_t i = 0; i < struct_count; ++i) {
        StructDef st;
        st.name = r.read_str();
        const uint16_t field_count = r.read<uint16_t>();
        for (uint16_t f = 0; f < field_count; ++f) {
            StructField field;
            field.name = r.read_str();
            field.type = read_type();
            field.offset_bytes = r.read<uint32_t>();
            field.type_name = r.read_str();
            st.fields.push_back(std::move(field));
        }
        mod.structs.push_back(std::move(st));
    }

    for (uint16_t i = 0; i < fn_count; ++i) {
        FunctionIR fn;
        fn.name = r.read_str();
        fn.stage = static_cast<ShaderStage>(r.read<uint8_t>());
        fn.return_type = read_type();
        fn.return_type_name = r.read_str();
        fn.max_registers = r.read<uint16_t>();
        fn.input_slots = r.read<uint16_t>();
        fn.output_slots = r.read<uint16_t>();
        for (uint16_t& g : fn.workgroup) g = r.read<uint16_t>();
        const uint16_t param_count = r.read<uint16_t>();
        for (uint16_t p = 0; p < param_count; ++p) {
            ParamDesc param;
            param.name = r.read_str();
            param.type = read_type();
            param.reg = r.read<uint16_t>();
            param.type_name = r.read_str();
            fn.params.push_back(std::move(param));
        }
        const uint32_t inst_count = r.read<uint32_t>();
        if (inst_count > r.remaining() / kInstructionBytes) throw std::runtime_error("BWGI: truncated bytecode");
        fn.instructions.reserve(inst_count);
        for (uint32_t k = 0; k < inst_count; ++k) {
            Instruction inst;
            inst.op = static_cast<OpCode>(r.read<uint16_t>());
            inst.dst_type = read_type();
            inst.dst_reg = r.read<uint16_t>();
            inst.src0 = r.read<uint16_t>();
            inst.src1 = r.read<uint16_t>();
            inst.src2 = r.read<uint16_t>();
            inst.imm = r.read<uint32_t>();
            fn.instructions.push_back(inst);
        }
        mod.functions.push_back(std::move(fn));
    }
    if (r.remaining() != 0) throw std::runtime_error("BWGI: trailing bytes after the last function");
    mod.validate();
    return mod;
}

std::string_view to_string(OpCode op) noexcept {
    switch (op) {
#define BWGF_OP(name) case OpCode::name: return #name;
        BWGF_OP(Nop) BWGF_OP(LoadInput) BWGF_OP(StoreOutput) BWGF_OP(Move) BWGF_OP(LoadConstF32)
        BWGF_OP(LoadConstU32) BWGF_OP(ExtractField) BWGF_OP(ConstructVec) BWGF_OP(InsertField) BWGF_OP(Convert)
        BWGF_OP(Add) BWGF_OP(Sub) BWGF_OP(Mul) BWGF_OP(Div) BWGF_OP(FMA) BWGF_OP(Dot) BWGF_OP(Cross)
        BWGF_OP(Normalize) BWGF_OP(Mod) BWGF_OP(Neg) BWGF_OP(BitAnd) BWGF_OP(BitOr) BWGF_OP(BitXor)
        BWGF_OP(Shl) BWGF_OP(Shr) BWGF_OP(Call) BWGF_OP(Return) BWGF_OP(Branch) BWGF_OP(BranchCond)
        BWGF_OP(CmpEq) BWGF_OP(CmpNe) BWGF_OP(CmpLt) BWGF_OP(CmpLe) BWGF_OP(LogicNot) BWGF_OP(Select)
        BWGF_OP(Math) BWGF_OP(MatMulVec) BWGF_OP(MatMulMat) BWGF_OP(MatTranspose) BWGF_OP(LoadBuiltin)
        BWGF_OP(LoadPush) BWGF_OP(BufferLoad) BWGF_OP(BufferStore) BWGF_OP(DDGMeanCurvature)
        BWGF_OP(DDGGaussianCurvature) BWGF_OP(DDGCotanWeight) BWGF_OP(DDGExteriorDeriv) BWGF_OP(DDGFetchHalfEdge) BWGF_OP(DDGFetchVertex) BWGF_OP(BDBDecodeTexel)
        BWGF_OP(BDBFetchDDGPatch) BWGF_OP(BDBDecompressBlock) BWGF_OP(RTTraceRay) BWGF_OP(RTReportHit)
#undef BWGF_OP
    }
    return "?";
}

std::string_view to_string(DataType type) noexcept {
    switch (type) {
        case DataType::Void: return "void";
        case DataType::F32: return "f32";
        case DataType::F16: return "f16";
        case DataType::I32: return "i32";
        case DataType::U32: return "u32";
        case DataType::Bool: return "bool";
        case DataType::Vec2: return "vec2";
        case DataType::Vec3: return "vec3";
        case DataType::Vec4: return "vec4";
        case DataType::Mat3: return "mat3";
        case DataType::Mat4: return "mat4";
        case DataType::DDGVertex: return "ddg_vertex";
        case DataType::DDGHalfEdge: return "ddg_halfedge";
        case DataType::DDGFace: return "ddg_face";
        case DataType::RayDesc: return "ray_desc";
        case DataType::RayPayload: return "ray_payload";
        case DataType::AccelStruct: return "accel_struct";
        case DataType::Struct: return "struct";
    }
    return "?";
}

std::string_view to_string(ShaderStage stage) noexcept {
    switch (stage) {
        case ShaderStage::Vertex: return "vertex";
        case ShaderStage::Fragment: return "fragment";
        case ShaderStage::Compute: return "compute";
        case ShaderStage::DDGEval: return "ddg_eval";
        case ShaderStage::RayGen: return "raygen";
        case ShaderStage::ClosestHit: return "closesthit";
        case ShaderStage::Miss: return "miss";
    }
    return "?";
}

std::string_view to_string(MathFn fn) noexcept {
    static constexpr std::array<std::string_view, static_cast<size_t>(MathFn::Count)> names = {
        "abs", "sign", "floor", "ceil", "fract", "round", "sqrt", "inverse_sqrt", "exp", "log", "exp2", "log2",
        "sin", "cos", "tan", "asin", "acos", "atan", "saturate", "length", "min", "max", "pow", "atan2",
        "step", "reflect", "distance", "clamp", "mix", "smoothstep"};
    const auto i = static_cast<size_t>(fn);
    return i < names.size() ? names[i] : "?";
}

std::string disassemble(const Module& module) {
    std::string out;
    auto type_label = [](DataType t, const std::string& name) {
        return t == DataType::Struct ? name : std::string(to_string(t));
    };
    for (const auto& st : module.structs) {
        out += "struct " + st.name + " {";
        for (const auto& f : st.fields) out += " " + f.name + ": " + type_label(f.type, f.type_name) + ";";
        out += " }\n";
    }
    for (const auto& fn : module.functions) {
        out += "@" + std::string(to_string(fn.stage)) + " fn " + fn.name + "(";
        for (size_t i = 0; i < fn.params.size(); ++i) {
            if (i) out += ", ";
            out += fn.params[i].name + ": " + type_label(fn.params[i].type, fn.params[i].type_name) + " = r" +
                   std::to_string(fn.params[i].reg);
        }
        out += ") -> " + type_label(fn.return_type, fn.return_type_name) + "  // " +
               std::to_string(fn.max_registers) + " registers\n";
        for (size_t pc = 0; pc < fn.instructions.size(); ++pc) {
            const auto& in = fn.instructions[pc];
            const OperandWidths w = operand_widths(in);
            char head[48];
            std::snprintf(head, sizeof(head), "  %4zu  %-20s ", pc, std::string(to_string(in.op)).c_str());
            out += head;
            std::string args;
            auto add = [&args](const std::string& s) { args += (args.empty() ? "" : ", ") + s; };
            if (w.dst) add("r" + std::to_string(in.dst_reg) + ":" + std::string(to_string(in.dst_type)));
            if (in.op == OpCode::StoreOutput) add("out" + std::to_string(in.dst_reg));
            const uint16_t srcs[3] = {in.src0, in.src1, in.src2};
            for (int i = 0; i < 3; ++i) if (w.src[i]) add("r" + std::to_string(srcs[i]));
            if (in.op == OpCode::LoadConstF32) {
                char f[32];
                std::snprintf(f, sizeof(f), "%g", static_cast<double>(std::bit_cast<float>(in.imm)));
                add(f);
            } else if (in.op == OpCode::Math) {
                add(std::string(to_string(static_cast<MathFn>(in.imm & 0xFFu))));
            } else if (in.op == OpCode::ExtractField || in.op == OpCode::InsertField) {
                std::string sw = ".";
                for (uint32_t i = 0; i < swizzle_count(in.imm) && i < 4; ++i) sw += "xyzw"[swizzle_lane(in.imm, i)];
                add(sw);
            } else if (in.op == OpCode::Branch || in.op == OpCode::BranchCond) {
                add("-> " + std::to_string(in.imm));
            } else if (in.op != OpCode::Return && in.op != OpCode::StoreOutput && in.imm != 0) {
                add("#" + std::to_string(in.imm));
            }
            out += args + "\n";
        }
    }
    return out;
}

} // namespace bwgf::ir
