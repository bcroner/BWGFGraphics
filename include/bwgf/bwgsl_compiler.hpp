#pragma once

#include "bwgf/bwgf_ir.hpp"
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace bwgf::compiler {

enum class TokenKind {
    EndOfFile,
    Identifier,
    IntLiteral,
    FloatLiteral,
    At,
    Colon,
    Semicolon,
    Comma,
    Dot,
    Arrow,
    Equal,
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
    LBrace,
    RBrace,
    KwStruct,
    KwFn,
    KwLet,
    KwReturn
};

struct Token {
    TokenKind kind;
    std::string text;
    uint32_t line{1};
    uint32_t col{1};
};

class CompileError : public std::runtime_error {
public:
    CompileError(uint32_t line, uint32_t col, const std::string& msg)
        : std::runtime_error("BWGSL Error [" + std::to_string(line) + ":" + std::to_string(col) + "]: " + msg) {}
};

class Lexer {
public:
    explicit Lexer(std::string_view source);
    std::vector<Token> tokenize();

private:
    std::string_view src_;
    size_t pos_{0};
    uint32_t line_{1};
    uint32_t col_{1};

    char peek(size_t offset = 0) const;
    char advance();
    void skip_whitespace_and_comments();
};

class Compiler {
public:
    ir::Module compile(std::string_view source);

private:
    std::vector<Token> tokens_;
    size_t pos_{0};
    ir::Module module_;

    struct Symbol {
        uint16_t reg;
        ir::DataType type;
    };
    std::unordered_map<std::string, Symbol> symbols_;
    uint16_t next_reg_{0};

    const Token& peek(size_t offset = 0) const;
    const Token& advance();
    bool match(TokenKind kind);
    const Token& expect(TokenKind kind, const std::string& err_msg);

    ir::DataType parse_type();
    ir::ShaderStage parse_stage_attribute();
    void parse_struct();
    void parse_function(ir::ShaderStage stage);
    void parse_statement(ir::FunctionIR& fn);
    Symbol parse_expression(ir::FunctionIR& fn);
    Symbol parse_term(ir::FunctionIR& fn);
    Symbol parse_factor(ir::FunctionIR& fn);
    Symbol parse_call_or_intrinsic(ir::FunctionIR& fn, const std::string& name, uint32_t line, uint32_t col);

    uint16_t alloc_reg();
};

} // namespace bwgf::compiler
