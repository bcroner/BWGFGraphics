#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace bwgf::ir {

constexpr uint32_t IR_MAGIC = 0x49475742; // "BWGI"
constexpr uint16_t IR_VERSION_MAJOR = 0;
constexpr uint16_t IR_VERSION_MINOR = 1;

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
    LoadInput = 0x0010,
    StoreOutput = 0x0011,
    Move = 0x0012,
    LoadConstF32 = 0x0013,
    LoadConstU32 = 0x0014,
    ExtractField = 0x0015,
    ConstructVec = 0x0016,
    Add = 0x0020,
    Sub = 0x0021,
    Mul = 0x0022,
    Div = 0x0023,
    FMA = 0x0024,
    Dot = 0x0025,
    Cross = 0x0026,
    Normalize = 0x0027,
    Call = 0x0030,
    Return = 0x0031,
    Branch = 0x0032,
    BranchCond = 0x0033,
    DDGMeanCurvature = 0x0100,
    DDGGaussianCurvature = 0x0101,
    DDGCotanWeight = 0x0102,
    DDGExteriorDeriv = 0x0103,
    BDBDecodeTexel = 0x0200,
    BDBFetchDDGPatch = 0x0201,
    BDBDecompressBlock = 0x0202,
    RTTraceRay = 0x0300,
    RTReportHit = 0x0301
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
    DataType type;
    uint16_t reg;
};

struct StructField {
    std::string name;
    DataType type;
    uint32_t offset_bytes;
};

struct StructDef {
    std::string name;
    std::vector<StructField> fields;
};

struct FunctionIR {
    std::string name;
    ShaderStage stage;
    DataType return_type;
    std::vector<ParamDesc> params;
    std::vector<Instruction> instructions;
    uint16_t max_registers{0};
};

struct Module {
    std::vector<StructDef> structs;
    std::vector<FunctionIR> functions;

    std::vector<uint8_t> serialize() const;
};

} // namespace bwgf::ir
