#include "bwgf/bwgsl_compiler.hpp"
#include <bit>
#include <cctype>
#include <functional>

namespace bwgf::ir {

namespace {
template <typename T>
void write_pod(std::vector<uint8_t>& buf, const T& val) {
    const auto* ptr = reinterpret_cast<const uint8_t*>(&val);
    buf.insert(buf.end(), ptr, ptr + sizeof(T));
}

void write_str(std::vector<uint8_t>& buf, const std::string& s) {
    uint16_t len = static_cast<uint16_t>(s.size());
    write_pod(buf, len);
    buf.insert(buf.end(), s.begin(), s.end());
}
} // namespace

std::vector<uint8_t> Module::serialize() const {
    std::vector<uint8_t> out;
    out.reserve(1024);

    write_pod(out, IR_MAGIC);
    write_pod(out, IR_VERSION_MAJOR);
    write_pod(out, IR_VERSION_MINOR);
    write_pod(out, static_cast<uint16_t>(structs.size()));
    write_pod(out, static_cast<uint16_t>(functions.size()));

    for (const auto& st : structs) {
        write_str(out, st.name);
        write_pod(out, static_cast<uint16_t>(st.fields.size()));
        for (const auto& f : st.fields) {
            write_str(out, f.name);
            write_pod(out, static_cast<uint8_t>(f.type));
            write_pod(out, f.offset_bytes);
        }
    }

    for (const auto& fn : functions) {
        write_str(out, fn.name);
        write_pod(out, static_cast<uint8_t>(fn.stage));
        write_pod(out, static_cast<uint8_t>(fn.return_type));
        write_pod(out, fn.max_registers);
        write_pod(out, static_cast<uint16_t>(fn.params.size()));
        for (const auto& p : fn.params) {
            write_str(out, p.name);
            write_pod(out, static_cast<uint8_t>(p.type));
            write_pod(out, p.reg);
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

} // namespace bwgf::ir

namespace bwgf::compiler {

Lexer::Lexer(std::string_view source) : src_(source) {}

char Lexer::peek(size_t offset) const {
    if (pos_ + offset >= src_.size()) return '\0';
    return src_[pos_ + offset];
}

char Lexer::advance() {
    char c = src_[pos_++];
    if (c == '\n') {
        line_++;
        col_ = 1;
    } else {
        col_++;
    }
    return c;
}

void Lexer::skip_whitespace_and_comments() {
    while (pos_ < src_.size()) {
        char c = peek();
        if (std::isspace(static_cast<unsigned char>(c))) {
            advance();
        } else if (c == '/' && peek(1) == '/') {
            while (pos_ < src_.size() && peek() != '\n') advance();
        } else {
            break;
        }
    }
}

std::vector<Token> Lexer::tokenize() {
    std::vector<Token> tokens;
    while (true) {
        skip_whitespace_and_comments();
        if (pos_ >= src_.size()) {
            tokens.push_back({TokenKind::EndOfFile, "", line_, col_});
            break;
        }

        uint32_t start_line = line_;
        uint32_t start_col = col_;
        char c = advance();

        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            std::string ident(1, c);
            while (std::isalnum(static_cast<unsigned char>(peek())) || peek() == '_') {
                ident.push_back(advance());
            }
            TokenKind kind = TokenKind::Identifier;
            if (ident == "struct") kind = TokenKind::KwStruct;
            else if (ident == "fn") kind = TokenKind::KwFn;
            else if (ident == "let") kind = TokenKind::KwLet;
            else if (ident == "return") kind = TokenKind::KwReturn;
            tokens.push_back({kind, std::move(ident), start_line, start_col});
        } else if (std::isdigit(static_cast<unsigned char>(c))) {
            std::string num(1, c);
            bool is_float = false;
            while (std::isdigit(static_cast<unsigned char>(peek())) || peek() == '.') {
                if (peek() == '.') is_float = true;
                num.push_back(advance());
            }
            tokens.push_back({is_float ? TokenKind::FloatLiteral : TokenKind::IntLiteral,
                              std::move(num), start_line, start_col});
        } else {
            switch (c) {
                case '@': tokens.push_back({TokenKind::At, "@", start_line, start_col}); break;
                case ':': tokens.push_back({TokenKind::Colon, ":", start_line, start_col}); break;
                case ';': tokens.push_back({TokenKind::Semicolon, ";", start_line, start_col}); break;
                case ',': tokens.push_back({TokenKind::Comma, ",", start_line, start_col}); break;
                case '.': tokens.push_back({TokenKind::Dot, ".", start_line, start_col}); break;
                case '=': tokens.push_back({TokenKind::Equal, "=", start_line, start_col}); break;
                case '+': tokens.push_back({TokenKind::Plus, "+", start_line, start_col}); break;
                case '*': tokens.push_back({TokenKind::Star, "*", start_line, start_col}); break;
                case '/': tokens.push_back({TokenKind::Slash, "/", start_line, start_col}); break;
                case '(': tokens.push_back({TokenKind::LParen, "(", start_line, start_col}); break;
                case ')': tokens.push_back({TokenKind::RParen, ")", start_line, start_col}); break;
                case '{': tokens.push_back({TokenKind::LBrace, "{", start_line, start_col}); break;
                case '}': tokens.push_back({TokenKind::RBrace, "}", start_line, start_col}); break;
                case '-':
                    if (peek() == '>') {
                        advance();
                        tokens.push_back({TokenKind::Arrow, "->", start_line, start_col});
                    } else {
                        tokens.push_back({TokenKind::Minus, "-", start_line, start_col});
                    }
                    break;
                default:
                    throw CompileError(start_line, start_col, std::string("Unexpected character: ") + c);
            }
        }
    }
    return tokens;
}

const Token& Compiler::peek(size_t offset) const {
    if (pos_ + offset >= tokens_.size()) return tokens_.back();
    return tokens_[pos_ + offset];
}

const Token& Compiler::advance() {
    if (pos_ < tokens_.size()) pos_++;
    return tokens_[pos_ - 1];
}

bool Compiler::match(TokenKind kind) {
    if (peek().kind == kind) {
        advance();
        return true;
    }
    return false;
}

const Token& Compiler::expect(TokenKind kind, const std::string& err_msg) {
    if (peek().kind != kind) {
        throw CompileError(peek().line, peek().col, err_msg + " (got '" + peek().text + "')");
    }
    return advance();
}

uint16_t Compiler::alloc_reg() {
    return next_reg_++;
}

ir::DataType Compiler::parse_type() {
    const Token& tok = expect(TokenKind::Identifier, "Expected type name");
    if (tok.text == "f32") return ir::DataType::F32;
    if (tok.text == "f16") return ir::DataType::F16;
    if (tok.text == "i32") return ir::DataType::I32;
    if (tok.text == "u32") return ir::DataType::U32;
    if (tok.text == "bool") return ir::DataType::Bool;
    if (tok.text == "vec2") return ir::DataType::Vec2;
    if (tok.text == "vec3") return ir::DataType::Vec3;
    if (tok.text == "vec4") return ir::DataType::Vec4;
    if (tok.text == "mat3") return ir::DataType::Mat3;
    if (tok.text == "mat4") return ir::DataType::Mat4;
    if (tok.text == "ddg_vertex") return ir::DataType::DDGVertex;
    if (tok.text == "ddg_halfedge") return ir::DataType::DDGHalfEdge;
    if (tok.text == "ddg_face") return ir::DataType::DDGFace;
    if (tok.text == "ray_desc") return ir::DataType::RayDesc;
    if (tok.text == "ray_payload") return ir::DataType::RayPayload;
    if (tok.text == "accel_struct") return ir::DataType::AccelStruct;
    return ir::DataType::Struct;
}

ir::ShaderStage Compiler::parse_stage_attribute() {
    expect(TokenKind::At, "Expected '@'");
    const Token& tok = expect(TokenKind::Identifier, "Expected stage attribute");
    if (tok.text == "vertex") return ir::ShaderStage::Vertex;
    if (tok.text == "fragment") return ir::ShaderStage::Fragment;
    if (tok.text == "compute") return ir::ShaderStage::Compute;
    if (tok.text == "ddg_eval") return ir::ShaderStage::DDGEval;
    if (tok.text == "raygen") return ir::ShaderStage::RayGen;
    if (tok.text == "closesthit") return ir::ShaderStage::ClosestHit;
    if (tok.text == "miss") return ir::ShaderStage::Miss;
    throw CompileError(tok.line, tok.col, "Unknown shader stage '@" + tok.text + "'");
}

void Compiler::parse_struct() {
    expect(TokenKind::KwStruct, "Expected 'struct'");
    const Token& name = expect(TokenKind::Identifier, "Expected struct name");
    expect(TokenKind::LBrace, "Expected '{'");

    ir::StructDef def;
    def.name = name.text;
    uint32_t offset = 0;

    while (!match(TokenKind::RBrace)) {
        const Token& field_name = expect(TokenKind::Identifier, "Expected field name");
        expect(TokenKind::Colon, "Expected ':'");
        ir::DataType ftype = parse_type();
        expect(TokenKind::Semicolon, "Expected ';'");

        def.fields.push_back({field_name.text, ftype, offset});
        offset += 16;
    }

    match(TokenKind::Semicolon);
    module_.structs.push_back(std::move(def));
}

void Compiler::parse_function(ir::ShaderStage stage) {
    symbols_.clear();
    next_reg_ = 0;

    expect(TokenKind::KwFn, "Expected 'fn'");
    const Token& name = expect(TokenKind::Identifier, "Expected function name");
    expect(TokenKind::LParen, "Expected '('");

    ir::FunctionIR fn;
    fn.name = name.text;
    fn.stage = stage;

    if (!match(TokenKind::RParen)) {
        do {
            const Token& pname = expect(TokenKind::Identifier, "Expected parameter name");
            expect(TokenKind::Colon, "Expected ':'");
            ir::DataType ptype = parse_type();
            uint16_t reg = alloc_reg();
            fn.params.push_back({pname.text, ptype, reg});
            symbols_[pname.text] = {reg, ptype};
            fn.instructions.push_back({ir::OpCode::LoadInput, ptype, reg, 0, 0, 0,
                                       static_cast<uint32_t>(fn.params.size() - 1)});
        } while (match(TokenKind::Comma));
        expect(TokenKind::RParen, "Expected ')'");
    }

    if (match(TokenKind::Arrow)) {
        fn.return_type = parse_type();
    } else {
        fn.return_type = ir::DataType::Void;
    }

    expect(TokenKind::LBrace, "Expected '{'");
    while (!match(TokenKind::RBrace)) {
        parse_statement(fn);
    }

    fn.max_registers = next_reg_;
    module_.functions.push_back(std::move(fn));
}

void Compiler::parse_statement(ir::FunctionIR& fn) {
    if (match(TokenKind::KwLet)) {
        const Token& var_name = expect(TokenKind::Identifier, "Expected variable name");
        ir::DataType declared_type = ir::DataType::Void;
        if (match(TokenKind::Colon)) {
            declared_type = parse_type();
        }
        expect(TokenKind::Equal, "Expected '='");
        Symbol rhs = parse_expression(fn);
        expect(TokenKind::Semicolon, "Expected ';'");

        ir::DataType final_type = (declared_type != ir::DataType::Void) ? declared_type : rhs.type;
        symbols_[var_name.text] = {rhs.reg, final_type};
    } else if (match(TokenKind::KwReturn)) {
        if (peek().kind != TokenKind::Semicolon) {
            Symbol ret = parse_expression(fn);
            expect(TokenKind::Semicolon, "Expected ';'");
            fn.instructions.push_back({ir::OpCode::StoreOutput, ret.type, 0, ret.reg, 0, 0, 0});
            fn.instructions.push_back({ir::OpCode::Return, ret.type, 0, ret.reg, 0, 0, 0});
        } else {
            expect(TokenKind::Semicolon, "Expected ';'");
            fn.instructions.push_back({ir::OpCode::Return, ir::DataType::Void, 0, 0, 0, 0, 0});
        }
    } else {
        parse_expression(fn);
        expect(TokenKind::Semicolon, "Expected ';'");
    }
}

Compiler::Symbol Compiler::parse_expression(ir::FunctionIR& fn) {
    Symbol lhs = parse_term(fn);
    while (peek().kind == TokenKind::Plus || peek().kind == TokenKind::Minus) {
        TokenKind op = advance().kind;
        Symbol rhs = parse_term(fn);
        uint16_t dst = alloc_reg();
        ir::OpCode ir_op = (op == TokenKind::Plus) ? ir::OpCode::Add : ir::OpCode::Sub;
        fn.instructions.push_back({ir_op, lhs.type, dst, lhs.reg, rhs.reg, 0, 0});
        lhs = {dst, lhs.type};
    }
    return lhs;
}

Compiler::Symbol Compiler::parse_term(ir::FunctionIR& fn) {
    Symbol lhs = parse_factor(fn);
    while (peek().kind == TokenKind::Star || peek().kind == TokenKind::Slash) {
        TokenKind op = advance().kind;
        Symbol rhs = parse_factor(fn);
        uint16_t dst = alloc_reg();
        ir::OpCode ir_op = (op == TokenKind::Star) ? ir::OpCode::Mul : ir::OpCode::Div;
        fn.instructions.push_back({ir_op, lhs.type, dst, lhs.reg, rhs.reg, 0, 0});
        lhs = {dst, lhs.type};
    }
    return lhs;
}

Compiler::Symbol Compiler::parse_factor(ir::FunctionIR& fn) {
    const Token& tok = advance();

    if (tok.kind == TokenKind::FloatLiteral) {
        float val = std::stof(tok.text);
        uint16_t dst = alloc_reg();
        fn.instructions.push_back({ir::OpCode::LoadConstF32, ir::DataType::F32, dst, 0, 0, 0,
                                   std::bit_cast<uint32_t>(val)});
        return {dst, ir::DataType::F32};
    }

    if (tok.kind == TokenKind::IntLiteral) {
        uint32_t val = static_cast<uint32_t>(std::stoul(tok.text));
        uint16_t dst = alloc_reg();
        fn.instructions.push_back({ir::OpCode::LoadConstU32, ir::DataType::U32, dst, 0, 0, 0, val});
        return {dst, ir::DataType::U32};
    }

    if (tok.kind == TokenKind::Identifier) {
        if (match(TokenKind::LParen)) {
            return parse_call_or_intrinsic(fn, tok.text, tok.line, tok.col);
        }

        auto it = symbols_.find(tok.text);
        if (it == symbols_.end()) {
            throw CompileError(tok.line, tok.col, "Undefined identifier '" + tok.text + "'");
        }
        Symbol sym = it->second;

        while (match(TokenKind::Dot)) {
            const Token& field = expect(TokenKind::Identifier, "Expected field or swizzle after '.'");
            uint16_t dst = alloc_reg();
            ir::DataType out_type = (field.text.size() == 3) ? ir::DataType::Vec3 :
                                    (field.text.size() == 2) ? ir::DataType::Vec2 : ir::DataType::F32;
            uint32_t field_hash = static_cast<uint32_t>(std::hash<std::string>{}(field.text));
            fn.instructions.push_back({ir::OpCode::ExtractField, out_type, dst, sym.reg, 0, 0, field_hash});
            sym = {dst, out_type};
        }
        return sym;
    }

    if (tok.kind == TokenKind::LParen) {
        Symbol inner = parse_expression(fn);
        expect(TokenKind::RParen, "Expected ')'");
        return inner;
    }

    throw CompileError(tok.line, tok.col, "Unexpected token in expression: '" + tok.text + "'");
}

Compiler::Symbol Compiler::parse_call_or_intrinsic(ir::FunctionIR& fn,
                                                   const std::string& name,
                                                   uint32_t line,
                                                   uint32_t col) {
    std::vector<Symbol> args;
    if (!match(TokenKind::RParen)) {
        do {
            args.push_back(parse_expression(fn));
        } while (match(TokenKind::Comma));
        expect(TokenKind::RParen, "Expected ')'");
    }

    uint16_t dst = alloc_reg();
    uint16_t s0 = args.size() > 0 ? args[0].reg : 0;
    uint16_t s1 = args.size() > 1 ? args[1].reg : 0;
    uint16_t s2 = args.size() > 2 ? args[2].reg : 0;

    if (name == "ddg_mean_curvature") {
        fn.instructions.push_back({ir::OpCode::DDGMeanCurvature, ir::DataType::Vec3, dst, s0, s1, 0, 0});
        return {dst, ir::DataType::Vec3};
    }
    if (name == "ddg_gaussian_curvature") {
        fn.instructions.push_back({ir::OpCode::DDGGaussianCurvature, ir::DataType::F32, dst, s0, 0, 0, 0});
        return {dst, ir::DataType::F32};
    }
    if (name == "ddg_cotan_weight") {
        fn.instructions.push_back({ir::OpCode::DDGCotanWeight, ir::DataType::F32, dst, s0, s1, 0, 0});
        return {dst, ir::DataType::F32};
    }
    if (name == "bdb_decode_texel") {
        fn.instructions.push_back({ir::OpCode::BDBDecodeTexel, ir::DataType::Vec4, dst, s0, s1, 0, 0});
        return {dst, ir::DataType::Vec4};
    }
    if (name == "bdb_fetch_ddg_patch") {
        fn.instructions.push_back({ir::OpCode::BDBFetchDDGPatch, ir::DataType::DDGFace, dst, s0, s1, 0, 0});
        return {dst, ir::DataType::DDGFace};
    }
    if (name == "trace_ray") {
        fn.instructions.push_back({ir::OpCode::RTTraceRay, ir::DataType::Void, dst, s0, s1, s2, 0});
        return {dst, ir::DataType::Void};
    }
    if (name == "vec2" || name == "vec3" || name == "vec4") {
        ir::DataType vtype = (name == "vec2") ? ir::DataType::Vec2 :
                             (name == "vec3") ? ir::DataType::Vec3 : ir::DataType::Vec4;
        fn.instructions.push_back({ir::OpCode::ConstructVec, vtype, dst, s0, s1, s2,
                                   static_cast<uint32_t>(args.size())});
        return {dst, vtype};
    }

    throw CompileError(line, col, "Unknown function or intrinsic '" + name + "'");
}

ir::Module Compiler::compile(std::string_view source) {
    Lexer lexer(source);
    tokens_ = lexer.tokenize();
    pos_ = 0;
    module_ = ir::Module{};

    while (peek().kind != TokenKind::EndOfFile) {
        if (peek().kind == TokenKind::KwStruct) {
            parse_struct();
        } else if (peek().kind == TokenKind::At) {
            ir::ShaderStage stage = parse_stage_attribute();
            parse_function(stage);
        } else {
            throw CompileError(peek().line, peek().col, "Expected 'struct' or '@stage' attribute at top level");
        }
    }

    return std::move(module_);
}

} // namespace bwgf::compiler
