#pragma once

#include "bwgf/bwgf_ir.hpp"
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace bwgf::compiler {

enum class TokenKind {
    EndOfFile,
    Identifier,
    IntLiteral,
    FloatLiteral,
    At, Colon, Semicolon, Comma, Dot, Arrow, Question,
    LParen, RParen, LBrace, RBrace, LBracket, RBracket,
    Equal, PlusEqual, MinusEqual, StarEqual, SlashEqual,
    Plus, Minus, Star, Slash, Percent,
    EqualEqual, BangEqual, Less, LessEqual, Greater, GreaterEqual,
    Bang, AmpAmp, PipePipe,
    Amp, Pipe, Caret, ShiftLeft, ShiftRight,
    KwStruct, KwFn, KwLet, KwVar, KwReturn,
    KwIf, KwElse, KwWhile, KwFor, KwBreak, KwContinue, KwTrue, KwFalse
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
        : std::runtime_error("BWGSL Error [" + std::to_string(line) + ":" + std::to_string(col) + "]: " + msg),
          line_(line), col_(col) {}
    uint32_t line() const noexcept { return line_; }
    uint32_t col() const noexcept { return col_; }

private:
    uint32_t line_;
    uint32_t col_;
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
    bool accept(char c);
    void skip_whitespace_and_comments();
    Token number(uint32_t line, uint32_t col, char first);
};

// Compiles BWGSL source to a validated BWGI module. Throws CompileError, with the
// line and column of the problem, on any lexical, syntax or type error.
class Compiler {
public:
    ir::Module compile(std::string_view source);
};

} // namespace bwgf::compiler
