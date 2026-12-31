#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

// BWGI: the bytecode bwgslc emits and every BWGF backend consumes.
// The byte layout is documented in BWGSL_SPEC.md, section 8.
namespace bwgf::ir {

constexpr uint32_t IR_MAGIC = 0x49475742; // "BWGI"
constexpr uint16_t IR_VERSION_MAJOR = 0;
constexpr uint16_t IR_VERSION_MINOR = 2;

enum class ShaderStage : uint8_t {
    Vertex = 0x01,
    Fragment = 0x02,
    Compute = 0x03,
    DDGEval = 0x04,
    RayGen = 0x05,
    ClosestHit = 0x06,
    Miss = 0x07
};

enum class DataType : uint8_t {
    Void = 0x00,
    F32 = 0x01,
    F16 = 0x02,
    I32 = 0x03,
    U32 = 0x04,
    Bool = 0x05,
    Vec2 = 0x10,
    Vec3 = 0x11,
    Vec4 = 0x12,
    Mat3 = 0x20,
    Mat4 = 0x21,
    DDGVertex = 0x30,
    DDGHalfEdge = 0x31,
    DDGFace = 0x32,
    RayDesc = 0x40,
    RayPayload = 0x41,
    AccelStruct = 0x42,
    Struct = 0xFF
};

enum class OpCode : uint16_t {
    Nop = 0x0000,
    LoadInput = 0x0010,    // dst = input slot imm
    StoreOutput = 0x0011,  // output slot dst_reg = src0
    Move = 0x0012,
    LoadConstF32 = 0x0013, // splat of the float whose bits are imm
    LoadConstU32 = 0x0014, // splat of imm (also carries i32 and bool constants)
    ExtractField = 0x0015, // swizzle src0; imm = swizzle mask
    ConstructVec = 0x0016, // concatenate src0..src2; imm = lane count of each, 4 bits apiece
    InsertField = 0x0017,  // dst = src0 with lanes imm replaced by src1.xyzw in order
    Convert = 0x0018,      // imm = source DataType
    Add = 0x0020,
    Sub = 0x0021,
    Mul = 0x0022,
    Div = 0x0023,
    FMA = 0x0024,
    Dot = 0x0025,          // imm = lane count
    Cross = 0x0026,
    Normalize = 0x0027,
    Mod = 0x0028,
    Neg = 0x0029,
    BitAnd = 0x002A,
    BitOr = 0x002B,
    BitXor = 0x002C,
    Shl = 0x002D,
    Shr = 0x002E,
    Call = 0x0030,         // reserved: bwgslc inlines every helper function
    Return = 0x0031,
    Branch = 0x0032,       // imm = absolute instruction index
    BranchCond = 0x0033,   // jump to imm when src0.x is false
    CmpEq = 0x0040,        // comparisons: imm = operand DataType, result Bool
    CmpNe = 0x0041,
    CmpLt = 0x0042,
    CmpLe = 0x0043,
    LogicNot = 0x0044,
    Select = 0x0045,       // src2 ? src1 : src0
    Math = 0x0060,         // imm = MathFn | (operand lane count << 8)
    MatMulVec = 0x0070,    // imm = matrix dimension
    MatMulMat = 0x0071,
    MatTranspose = 0x0072,
    LoadBuiltin = 0x0080,  // imm = Builtin
    LoadPush = 0x0081,     // push constant word src0.x, reinterpreted as dst_type
    BufferLoad = 0x0082,   // dst = buffer bound at slot src0, 16-byte element src1
    BufferStore = 0x0083,  // buffer bound at slot src0, element src1 = src2
    DDGMeanCurvature = 0x0100,
    DDGGaussianCurvature = 0x0101,
    DDGCotanWeight = 0x0102,
    DDGExteriorDeriv = 0x0103,
    DDGFetchHalfEdge = 0x0104, // dst = half-edge src1 of mesh src0
    DDGFetchVertex = 0x0105,   // dst = vertex src1 of mesh src0
    BDBDecodeTexel = 0x0200,
    BDBFetchDDGPatch = 0x0201,
    BDBDecompressBlock = 0x0202, // reserved: block decode happens in the DMA engine
    RTTraceRay = 0x0300,         // src0 = tlas, src1 = ray_desc, src2 = ray_payload (read and written)
    RTReportHit = 0x0301         // reserved: triangles are the only primitive
};

enum class MathFn : uint8_t {
    Abs, Sign, Floor, Ceil, Fract, Round, Sqrt, InverseSqrt, Exp, Log, Exp2, Log2,
    Sin, Cos, Tan, Asin, Acos, Atan, Saturate,       // one operand
    Length,                                          // one operand, scalar result
    Min, Max, Pow, Atan2, Step, Reflect, Distance,   // two operands
    Clamp, Mix, Smoothstep,                          // three operands
    Count
};

enum class Builtin : uint8_t {
    ViewProjection, // mat4
    CameraPosition, // vec3
    LightDirection, // vec3, pointing toward the light
    InstanceId,     // u32
    VertexId,       // u32
    Count
};

struct Instruction {
    OpCode op{OpCode::Nop};
    DataType dst_type{DataType::Void};
    uint16_t dst_reg{0};
    uint16_t src0{0};
    uint16_t src1{0};
    uint16_t src2{0};
    uint32_t imm{0};
};

struct ParamDesc {
    std::string name;
    DataType type{DataType::Void};
    uint16_t reg{0};
    std::string type_name{}; // set when type is Struct
};

struct StructField {
    std::string name;
    DataType type{DataType::Void};
    uint32_t offset_bytes{0}; // 16 bytes per register
    std::string type_name{};
};

struct StructDef {
    std::string name;
    std::vector<StructField> fields;
};

struct FunctionIR {
    std::string name;
    ShaderStage stage{ShaderStage::Compute};
    DataType return_type{DataType::Void};
    std::vector<ParamDesc> params;
    std::vector<Instruction> instructions;
    uint16_t max_registers{0};
    uint16_t input_slots{0};  // registers the caller fills, in parameter order
    uint16_t output_slots{0}; // registers the function returns
    uint16_t workgroup[3]{1, 1, 1};
    std::string return_type_name{};
};

struct Module {
    std::vector<StructDef> structs;
    std::vector<FunctionIR> functions;

    std::vector<uint8_t> serialize() const;

    // Parses and validates. Throws std::runtime_error on anything malformed, so a
    // module that deserializes is safe to execute.
    static Module deserialize(std::span<const uint8_t> bytecode);

    // Checks register ranges, branch targets, opcodes and slot counts.
    void validate() const;

    const FunctionIR* find(ShaderStage stage) const noexcept;
    const StructDef* find_struct(std::string_view name) const noexcept;
};

// -----------------------------------------------------------------------------
// Register layout. Scalars and vectors take one 128-bit register, matrices one per
// column, and composites one per field, in the order builtin_fields() lists them.
// -----------------------------------------------------------------------------
struct BuiltinField {
    std::string_view name;
    DataType type;
};

std::span<const BuiltinField> builtin_fields(DataType type) noexcept;
uint32_t lane_count(DataType type) noexcept;     // 0 for anything wider than a register
uint32_t register_count(DataType type) noexcept; // 0 for Void and Struct

struct OperandWidths {
    uint32_t dst{0};
    uint32_t src[3]{0, 0, 0};
    bool side_effect{false};
    bool known{true};
};
OperandWidths operand_widths(const Instruction& inst) noexcept;

std::string_view to_string(OpCode op) noexcept;
std::string_view to_string(DataType type) noexcept;
std::string_view to_string(ShaderStage stage) noexcept;
std::string_view to_string(MathFn fn) noexcept;
std::string disassemble(const Module& module);

// Swizzle masks: lane count in bits 8..11, then two bits per lane from bit 0.
constexpr uint32_t swizzle(uint32_t count, uint32_t a, uint32_t b = 0, uint32_t c = 0, uint32_t d = 0) noexcept {
    return (count << 8) | a | (b << 2) | (c << 4) | (d << 6);
}
constexpr uint32_t swizzle_count(uint32_t mask) noexcept { return (mask >> 8) & 0xFu; }
constexpr uint32_t swizzle_lane(uint32_t mask, uint32_t i) noexcept { return (mask >> (i * 2)) & 3u; }

} // namespace bwgf::ir
