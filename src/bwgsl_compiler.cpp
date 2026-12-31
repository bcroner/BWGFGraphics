#include "bwgf/bwgsl_compiler.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <memory>
#include <optional>
#include <unordered_map>
#include <utility>

namespace bwgf::compiler {

using ir::DataType;
using ir::MathFn;
using ir::OpCode;

// =============================================================================
// Lexer
// =============================================================================
Lexer::Lexer(std::string_view source) : src_(source) {}

char Lexer::peek(size_t offset) const {
    return pos_ + offset < src_.size() ? src_[pos_ + offset] : '\0';
}

char Lexer::advance() {
    const char c = src_[pos_++];
    if (c == '\n') {
        line_++;
        col_ = 1;
    } else {
        col_++;
    }
    return c;
}

bool Lexer::accept(char c) {
    if (peek() != c) return false;
    advance();
    return true;
}

void Lexer::skip_whitespace_and_comments() {
    while (pos_ < src_.size()) {
        const char c = peek();
        if (std::isspace(static_cast<unsigned char>(c))) {
            advance();
        } else if (c == '/' && peek(1) == '/') {
            while (pos_ < src_.size() && peek() != '\n') advance();
        } else if (c == '/' && peek(1) == '*') {
            const uint32_t line = line_, col = col_;
            advance();
            advance();
            while (pos_ < src_.size() && !(peek() == '*' && peek(1) == '/')) advance();
            if (pos_ >= src_.size()) throw CompileError(line, col, "Unterminated block comment");
            advance();
            advance();
        } else {
            break;
        }
    }
}

Token Lexer::number(uint32_t line, uint32_t col, char first) {
    std::string num(1, first);
    auto digit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)) != 0; };

    if (first == '0' && (peek() == 'x' || peek() == 'X')) {
        num.push_back(advance());
        while (std::isxdigit(static_cast<unsigned char>(peek()))) num.push_back(advance());
        if (num.size() == 2) throw CompileError(line, col, "Hex literal has no digits");
        return {TokenKind::IntLiteral, std::move(num), line, col};
    }

    bool is_float = false;
    while (digit(peek())) num.push_back(advance());
    if (peek() == '.' && !std::isalpha(static_cast<unsigned char>(peek(1)))) {
        is_float = true;
        num.push_back(advance());
        while (digit(peek())) num.push_back(advance());
    }
    if (peek() == 'e' || peek() == 'E') {
        const size_t sign = (peek(1) == '+' || peek(1) == '-') ? 1 : 0;
        if (digit(peek(1 + sign))) {
            is_float = true;
            for (size_t i = 0; i < 1 + sign; ++i) num.push_back(advance());
            while (digit(peek())) num.push_back(advance());
        }
    }
    if (peek() == 'f') {
        is_float = true;
        advance();
    }
    if (std::isalnum(static_cast<unsigned char>(peek())) || peek() == '_' || peek() == '.') {
        throw CompileError(line, col, "Malformed number '" + num + peek() + "'");
    }
    return {is_float ? TokenKind::FloatLiteral : TokenKind::IntLiteral, std::move(num), line, col};
}

std::vector<Token> Lexer::tokenize() {
    static const std::unordered_map<std::string_view, TokenKind> keywords = {
        {"struct", TokenKind::KwStruct}, {"fn", TokenKind::KwFn},       {"let", TokenKind::KwLet},
        {"var", TokenKind::KwVar},       {"return", TokenKind::KwReturn}, {"if", TokenKind::KwIf},
        {"else", TokenKind::KwElse},     {"while", TokenKind::KwWhile}, {"for", TokenKind::KwFor},
        {"break", TokenKind::KwBreak},   {"continue", TokenKind::KwContinue},
        {"true", TokenKind::KwTrue},     {"false", TokenKind::KwFalse}};

    std::vector<Token> tokens;
    while (true) {
        skip_whitespace_and_comments();
        const uint32_t line = line_, col = col_;
        if (pos_ >= src_.size()) {
            tokens.push_back({TokenKind::EndOfFile, "end of file", line, col});
            return tokens;
        }
        const char c = advance();
        if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
            std::string ident(1, c);
            while (std::isalnum(static_cast<unsigned char>(peek())) || peek() == '_') ident.push_back(advance());
            const auto it = keywords.find(ident);
            const TokenKind kind = it == keywords.end() ? TokenKind::Identifier : it->second;
            tokens.push_back({kind, std::move(ident), line, col});
            continue;
        }
        if (std::isdigit(static_cast<unsigned char>(c)) ||
            (c == '.' && std::isdigit(static_cast<unsigned char>(peek())))) {
            if (c == '.') {
                std::string num = "0.";
                while (std::isdigit(static_cast<unsigned char>(peek()))) num.push_back(advance());
                accept('f');
                tokens.push_back({TokenKind::FloatLiteral, std::move(num), line, col});
            } else {
                tokens.push_back(number(line, col, c));
            }
            continue;
        }

        auto emit = [&](TokenKind k, const char* text) { tokens.push_back({k, text, line, col}); };
        switch (c) {
            case '@': emit(TokenKind::At, "@"); break;
            case ':': emit(TokenKind::Colon, ":"); break;
            case ';': emit(TokenKind::Semicolon, ";"); break;
            case ',': emit(TokenKind::Comma, ","); break;
            case '.': emit(TokenKind::Dot, "."); break;
            case '?': emit(TokenKind::Question, "?"); break;
            case '(': emit(TokenKind::LParen, "("); break;
            case ')': emit(TokenKind::RParen, ")"); break;
            case '{': emit(TokenKind::LBrace, "{"); break;
            case '}': emit(TokenKind::RBrace, "}"); break;
            case '[': emit(TokenKind::LBracket, "["); break;
            case ']': emit(TokenKind::RBracket, "]"); break;
            case '%': emit(TokenKind::Percent, "%"); break;
            case '^': emit(TokenKind::Caret, "^"); break;
            case '=': accept('=') ? emit(TokenKind::EqualEqual, "==") : emit(TokenKind::Equal, "="); break;
            case '!': accept('=') ? emit(TokenKind::BangEqual, "!=") : emit(TokenKind::Bang, "!"); break;
            case '+': accept('=') ? emit(TokenKind::PlusEqual, "+=") : emit(TokenKind::Plus, "+"); break;
            case '*': accept('=') ? emit(TokenKind::StarEqual, "*=") : emit(TokenKind::Star, "*"); break;
            case '/': accept('=') ? emit(TokenKind::SlashEqual, "/=") : emit(TokenKind::Slash, "/"); break;
            case '&': accept('&') ? emit(TokenKind::AmpAmp, "&&") : emit(TokenKind::Amp, "&"); break;
            case '|': accept('|') ? emit(TokenKind::PipePipe, "||") : emit(TokenKind::Pipe, "|"); break;
            case '-':
                if (accept('>')) emit(TokenKind::Arrow, "->");
                else if (accept('=')) emit(TokenKind::MinusEqual, "-=");
                else emit(TokenKind::Minus, "-");
                break;
            case '<':
                if (accept('=')) emit(TokenKind::LessEqual, "<=");
                else if (accept('<')) emit(TokenKind::ShiftLeft, "<<");
                else emit(TokenKind::Less, "<");
                break;
            case '>':
                if (accept('=')) emit(TokenKind::GreaterEqual, ">=");
                else if (accept('>')) emit(TokenKind::ShiftRight, ">>");
                else emit(TokenKind::Greater, ">");
                break;
            default:
                throw CompileError(line, col, std::string("Unexpected character: ") + c);
        }
    }
}

namespace {

// =============================================================================
// Syntax tree
// =============================================================================
struct Pos {
    uint32_t line{1};
    uint32_t col{1};
};

struct TypeName {
    std::string name; // empty means "not given"
    Pos pos;
};

struct Expr;
struct Stmt;
using ExprPtr = std::unique_ptr<Expr>;
using StmtPtr = std::unique_ptr<Stmt>;
using Block = std::vector<StmtPtr>;

enum class ExprKind { Int, Float, Bool, Name, Unary, Binary, Call, Member, Index };

struct Expr {
    ExprKind kind;
    Pos pos;
    std::string text;            // name, member or literal spelling
    TokenKind op{};              // Unary and Binary
    std::vector<ExprPtr> args{}; // operands, call arguments, or the object of Member and Index
};

enum class StmtKind { Let, Var, Assign, Return, If, While, For, Break, Continue, Expression, Nested };

struct Stmt {
    StmtKind kind;
    Pos pos;
    std::string name{};
    TypeName type{};
    TokenKind op{}; // Assign
    ExprPtr target{};
    ExprPtr value{}; // initializer, condition or returned value
    StmtPtr init{};
    StmtPtr step{};
    Block body{};
    Block otherwise{};
};

struct ParamAst {
    std::string name;
    TypeName type;
    Pos pos;
};

struct FunctionAst {
    std::string name;
    Pos pos;
    std::optional<ir::ShaderStage> stage;
    uint16_t workgroup[3]{1, 1, 1};
    std::vector<ParamAst> params;
    TypeName return_type;
    Block body;
};

struct StructAst {
    std::string name;
    Pos pos;
    std::vector<ParamAst> fields;
};

struct Program {
    std::vector<StructAst> structs;
    std::vector<FunctionAst> functions;
};

uint64_t parse_int(const std::string& text, Pos pos) {
    errno = 0;
    const int base = text.size() > 1 && (text[1] == 'x' || text[1] == 'X') ? 16 : 10;
    const uint64_t v = std::strtoull(text.c_str(), nullptr, base);
    if (errno != 0 || v > std::numeric_limits<uint32_t>::max()) {
        throw CompileError(pos.line, pos.col, "Integer literal '" + text + "' does not fit in 32 bits");
    }
    return v;
}

// =============================================================================
// Parser
// =============================================================================
class Parser {
public:
    explicit Parser(std::vector<Token> tokens) : tokens_(std::move(tokens)) {}

    Program parse() {
        Program prog;
        while (!at(TokenKind::EndOfFile)) {
            if (at(TokenKind::KwStruct)) prog.structs.push_back(parse_struct());
            else if (at(TokenKind::At) || at(TokenKind::KwFn)) prog.functions.push_back(parse_function());
            else fail("Expected 'struct', 'fn' or a '@stage' attribute at top level");
        }
        return prog;
    }

private:
    // Bounds recursion, so a pathological input gives an error rather than a stack overflow.
    struct DepthGuard {
        explicit DepthGuard(Parser& p) : parser(p) {
            if (++parser.depth_ > 200) parser.fail("Code is nested too deeply");
        }
        ~DepthGuard() { --parser.depth_; }
        DepthGuard(const DepthGuard&) = delete;
        DepthGuard& operator=(const DepthGuard&) = delete;
        Parser& parser;
    };

    std::vector<Token> tokens_;
    size_t pos_{0};
    int depth_{0};

    const Token& peek() const { return tokens_[std::min(pos_, tokens_.size() - 1)]; }
    bool at(TokenKind k) const { return peek().kind == k; }
    const Token& advance() {
        const Token& t = peek();
        if (pos_ + 1 < tokens_.size()) pos_++;
        return t;
    }
    bool match(TokenKind k) {
        if (!at(k)) return false;
        advance();
        return true;
    }
    Pos here() const { return {peek().line, peek().col}; }
    [[noreturn]] void fail(const std::string& msg) const { throw CompileError(peek().line, peek().col, msg); }
    const Token& expect(TokenKind k, const std::string& msg) {
        if (!at(k)) fail(msg + " (got '" + peek().text + "')");
        return advance();
    }

    TypeName parse_type() {
        const Pos p = here();
        return {expect(TokenKind::Identifier, "Expected type name").text, p};
    }

    StructAst parse_struct() {
        advance();
        StructAst st;
        st.pos = here();
        st.name = expect(TokenKind::Identifier, "Expected struct name").text;
        expect(TokenKind::LBrace, "Expected '{'");
        while (!match(TokenKind::RBrace)) {
            ParamAst field;
            field.pos = here();
            field.name = expect(TokenKind::Identifier, "Expected field name").text;
            expect(TokenKind::Colon, "Expected ':'");
            field.type = parse_type();
            st.fields.push_back(std::move(field));
            if (!match(TokenKind::Semicolon) && !match(TokenKind::Comma) && !at(TokenKind::RBrace)) {
                fail("Expected ';' after struct field");
            }
        }
        match(TokenKind::Semicolon);
        return st;
    }

    void parse_stage(FunctionAst& fn) {
        const Token& tok = expect(TokenKind::Identifier, "Expected stage attribute");
        static const std::unordered_map<std::string_view, ir::ShaderStage> stages = {
            {"vertex", ir::ShaderStage::Vertex},   {"fragment", ir::ShaderStage::Fragment},
            {"compute", ir::ShaderStage::Compute}, {"ddg_eval", ir::ShaderStage::DDGEval},
            {"raygen", ir::ShaderStage::RayGen},   {"closesthit", ir::ShaderStage::ClosestHit},
            {"miss", ir::ShaderStage::Miss}};
        const auto it = stages.find(tok.text);
        if (it == stages.end()) throw CompileError(tok.line, tok.col, "Unknown shader stage '@" + tok.text + "'");
        fn.stage = it->second;
        if (at(TokenKind::LParen)) {
            if (fn.stage != ir::ShaderStage::Compute) fail("Only @compute takes a workgroup size");
            advance();
            for (int i = 0; i < 3; ++i) {
                const Pos p = here();
                const uint64_t n = parse_int(expect(TokenKind::IntLiteral, "Expected workgroup size").text, p);
                if (n == 0 || n > 1024) throw CompileError(p.line, p.col, "Workgroup size must be 1 to 1024");
                fn.workgroup[i] = static_cast<uint16_t>(n);
                if (!match(TokenKind::Comma)) break;
            }
            expect(TokenKind::RParen, "Expected ')'");
        }
    }

    FunctionAst parse_function() {
        FunctionAst fn;
        if (match(TokenKind::At)) parse_stage(fn);
        expect(TokenKind::KwFn, "Expected 'fn'");
        fn.pos = here();
        fn.name = expect(TokenKind::Identifier, "Expected function name").text;
        expect(TokenKind::LParen, "Expected '('");
        if (!match(TokenKind::RParen)) {
            do {
                ParamAst p;
                p.pos = here();
                p.name = expect(TokenKind::Identifier, "Expected parameter name").text;
                expect(TokenKind::Colon, "Expected ':'");
                p.type = parse_type();
                fn.params.push_back(std::move(p));
            } while (match(TokenKind::Comma));
            expect(TokenKind::RParen, "Expected ')'");
        }
        if (match(TokenKind::Arrow)) fn.return_type = parse_type();
        fn.body = parse_block();
        return fn;
    }

    Block parse_block() {
        const DepthGuard guard(*this);
        expect(TokenKind::LBrace, "Expected '{'");
        Block block;
        while (!match(TokenKind::RBrace)) {
            if (at(TokenKind::EndOfFile)) fail("Missing '}'");
            block.push_back(parse_statement());
        }
        return block;
    }

    StmtPtr make(StmtKind kind, Pos p) {
        auto s = std::make_unique<Stmt>();
        s->kind = kind;
        s->pos = p;
        return s;
    }

    // A declaration, assignment or call without its trailing semicolon.
    StmtPtr parse_simple() {
        const Pos p = here();
        if (at(TokenKind::KwLet) || at(TokenKind::KwVar)) {
            auto s = make(advance().kind == TokenKind::KwLet ? StmtKind::Let : StmtKind::Var, p);
            s->name = expect(TokenKind::Identifier, "Expected variable name").text;
            if (match(TokenKind::Colon)) s->type = parse_type();
            if (s->kind == StmtKind::Var && !s->type.name.empty() && !at(TokenKind::Equal)) return s;
            expect(TokenKind::Equal, "Expected '='");
            s->value = parse_expression();
            return s;
        }
        ExprPtr e = parse_expression();
        switch (peek().kind) {
            case TokenKind::Equal: case TokenKind::PlusEqual: case TokenKind::MinusEqual:
            case TokenKind::StarEqual: case TokenKind::SlashEqual: {
                auto s = make(StmtKind::Assign, p);
                s->op = advance().kind;
                s->target = std::move(e);
                s->value = parse_expression();
                return s;
            }
            default: {
                auto s = make(StmtKind::Expression, p);
                s->value = std::move(e);
                return s;
            }
        }
    }

    StmtPtr parse_if(Pos p) {
        const DepthGuard guard(*this);
        auto s = make(StmtKind::If, p);
        s->value = parse_expression();
        s->body = parse_block();
        if (match(TokenKind::KwElse)) {
            const Pos q = here();
            if (match(TokenKind::KwIf)) s->otherwise.push_back(parse_if(q));
            else s->otherwise = parse_block();
        }
        return s;
    }

    StmtPtr parse_statement() {
        const Pos p = here();
        switch (peek().kind) {
            case TokenKind::KwReturn: {
                advance();
                auto s = make(StmtKind::Return, p);
                if (!at(TokenKind::Semicolon)) s->value = parse_expression();
                expect(TokenKind::Semicolon, "Expected ';'");
                return s;
            }
            case TokenKind::KwIf:
                advance();
                return parse_if(p);
            case TokenKind::KwWhile: {
                advance();
                auto s = make(StmtKind::While, p);
                s->value = parse_expression();
                s->body = parse_block();
                return s;
            }
            case TokenKind::KwFor: {
                advance();
                auto s = make(StmtKind::For, p);
                expect(TokenKind::LParen, "Expected '(' after 'for'");
                if (!at(TokenKind::Semicolon)) s->init = parse_simple();
                expect(TokenKind::Semicolon, "Expected ';'");
                if (!at(TokenKind::Semicolon)) s->value = parse_expression();
                expect(TokenKind::Semicolon, "Expected ';'");
                if (!at(TokenKind::RParen)) s->step = parse_simple();
                expect(TokenKind::RParen, "Expected ')'");
                s->body = parse_block();
                return s;
            }
            case TokenKind::KwBreak:
            case TokenKind::KwContinue: {
                auto s = make(advance().kind == TokenKind::KwBreak ? StmtKind::Break : StmtKind::Continue, p);
                expect(TokenKind::Semicolon, "Expected ';'");
                return s;
            }
            case TokenKind::LBrace: {
                auto s = make(StmtKind::Nested, p);
                s->body = parse_block();
                return s;
            }
            default: {
                auto s = parse_simple();
                expect(TokenKind::Semicolon, "Expected ';'");
                return s;
            }
        }
    }

    ExprPtr node(ExprKind kind, Pos p, std::string text = {}) {
        auto e = std::make_unique<Expr>();
        e->kind = kind;
        e->pos = p;
        e->text = std::move(text);
        return e;
    }

    static int precedence(TokenKind k) {
        switch (k) {
            case TokenKind::PipePipe: return 1;
            case TokenKind::AmpAmp: return 2;
            case TokenKind::Pipe: return 3;
            case TokenKind::Caret: return 4;
            case TokenKind::Amp: return 5;
            case TokenKind::EqualEqual: case TokenKind::BangEqual: return 6;
            case TokenKind::Less: case TokenKind::LessEqual:
            case TokenKind::Greater: case TokenKind::GreaterEqual: return 7;
            case TokenKind::ShiftLeft: case TokenKind::ShiftRight: return 8;
            case TokenKind::Plus: case TokenKind::Minus: return 9;
            case TokenKind::Star: case TokenKind::Slash: case TokenKind::Percent: return 10;
            default: return 0;
        }
    }

    ExprPtr parse_expression(int min_precedence = 1) {
        const DepthGuard guard(*this);
        ExprPtr lhs = parse_unary();
        while (true) {
            const int prec = precedence(peek().kind);
            if (prec == 0 || prec < min_precedence) return lhs;
            const Pos p = here();
            const TokenKind op = advance().kind;
            ExprPtr rhs = parse_expression(prec + 1);
            auto e = node(ExprKind::Binary, p);
            e->op = op;
            e->args.push_back(std::move(lhs));
            e->args.push_back(std::move(rhs));
            lhs = std::move(e);
        }
    }

    ExprPtr parse_unary() {
        const DepthGuard guard(*this);
        const Pos p = here();
        if (at(TokenKind::Minus) || at(TokenKind::Bang)) {
            auto e = node(ExprKind::Unary, p);
            e->op = advance().kind;
            e->args.push_back(parse_unary());
            return e;
        }
        return parse_postfix();
    }

    ExprPtr parse_postfix() {
        ExprPtr e = parse_primary();
        while (true) {
            const Pos p = here();
            if (match(TokenKind::Dot)) {
                auto m = node(ExprKind::Member, p,
                              expect(TokenKind::Identifier, "Expected field or swizzle after '.'").text);
                m->args.push_back(std::move(e));
                e = std::move(m);
            } else if (match(TokenKind::LBracket)) {
                auto m = node(ExprKind::Index, p, expect(TokenKind::IntLiteral, "Index must be an integer literal").text);
                expect(TokenKind::RBracket, "Expected ']'");
                m->args.push_back(std::move(e));
                e = std::move(m);
            } else {
                return e;
            }
        }
    }

    ExprPtr parse_primary() {
        const Pos p = here();
        const Token tok = advance();
        switch (tok.kind) {
            case TokenKind::IntLiteral: return node(ExprKind::Int, p, tok.text);
            case TokenKind::FloatLiteral: return node(ExprKind::Float, p, tok.text);
            case TokenKind::KwTrue:
            case TokenKind::KwFalse: return node(ExprKind::Bool, p, tok.text);
            case TokenKind::LParen: {
                ExprPtr inner = parse_expression();
                expect(TokenKind::RParen, "Expected ')'");
                return inner;
            }
            case TokenKind::Identifier: {
                if (!match(TokenKind::LParen)) return node(ExprKind::Name, p, tok.text);
                auto call = node(ExprKind::Call, p, tok.text);
                if (!match(TokenKind::RParen)) {
                    do call->args.push_back(parse_expression());
                    while (match(TokenKind::Comma));
                    expect(TokenKind::RParen, "Expected ')'");
                }
                return call;
            }
            default:
                throw CompileError(p.line, p.col, "Unexpected token in expression: '" + tok.text + "'");
        }
    }
};

// =============================================================================
// Types
// =============================================================================
struct Type {
    DataType base{DataType::Void};
    int struct_id{-1};
    bool operator==(const Type&) const = default;
};

bool is_float_scalar(Type t) { return t.base == DataType::F32 || t.base == DataType::F16; }
bool is_int(Type t) { return t.base == DataType::I32 || t.base == DataType::U32; }
bool is_vector(Type t) {
    return t.base == DataType::Vec2 || t.base == DataType::Vec3 || t.base == DataType::Vec4;
}
bool is_matrix(Type t) { return t.base == DataType::Mat3 || t.base == DataType::Mat4; }
bool is_floaty(Type t) { return is_float_scalar(t) || is_vector(t); }
uint32_t matrix_dim(Type t) { return t.base == DataType::Mat3 ? 3 : 4; }
Type vector_of(uint32_t lanes) {
    switch (lanes) {
        case 1: return {DataType::F32};
        case 2: return {DataType::Vec2};
        case 3: return {DataType::Vec3};
        default: return {DataType::Vec4};
    }
}

struct Field {
    std::string name;
    Type type;
};

struct Value {
    Type type;
    uint16_t reg{0};
    bool is_literal{false}; // an integer literal that takes its type from context
    int64_t literal{0};
    bool borrowed{false};   // the register belongs to a mutable variable
};

struct Symbol {
    Type type;
    uint16_t reg{0};
    bool is_mutable{false};
};

// =============================================================================
// Code generator
// =============================================================================
class Generator {
public:
    explicit Generator(const Program& prog) : prog_(prog) {}

    ir::Module run() {
        declare_structs();
        for (const auto& fn : prog_.functions) {
            if (functions_.contains(fn.name)) fail(fn.pos, "Function '" + fn.name + "' is defined twice");
            if (is_reserved_name(fn.name)) fail(fn.pos, "'" + fn.name + "' is a built-in name");
            functions_[fn.name] = &fn;
        }
        for (const auto& fn : prog_.functions) {
            if (fn.stage) generate_entry(fn);
        }
        // Helpers are inlined where they are used, so compile unused ones too: errors in
        // them should not wait until someone calls them.
        for (const auto& fn : prog_.functions) {
            if (!fn.stage && !used_helpers_.contains(fn.name)) check_helper(fn);
        }
        module_.validate();
        return std::move(module_);
    }

private:
    struct StructInfo {
        std::string name;
        std::vector<Field> fields;
    };
    struct Loop {
        std::vector<size_t> breaks;
        std::vector<size_t> continues;
    };
    struct Frame { // one per inlined function
        const FunctionAst* fn;
        Type return_type;
        uint16_t result_reg{0};
        std::vector<size_t> returns;
        size_t scope_base{0};
        size_t loop_base{0};
    };

    const Program& prog_;
    ir::Module module_;
    ir::FunctionIR fn_;
    std::vector<StructInfo> structs_;
    std::unordered_map<std::string, int> struct_ids_;
    std::unordered_map<std::string, const FunctionAst*> functions_;
    std::unordered_map<std::string, bool> used_helpers_;
    std::vector<std::unordered_map<std::string, Symbol>> scopes_;
    std::vector<Loop> loops_;
    std::vector<Frame> frames_;
    uint32_t next_reg_{0};

    [[noreturn]] static void fail(Pos p, const std::string& msg) { throw CompileError(p.line, p.col, msg); }

    // ---- types ---------------------------------------------------------------
    static std::optional<DataType> builtin_type(const std::string& n) {
        static const std::unordered_map<std::string_view, DataType> types = {
            {"void", DataType::Void}, {"f32", DataType::F32}, {"f16", DataType::F16}, {"i32", DataType::I32},
            {"u32", DataType::U32}, {"bool", DataType::Bool}, {"vec2", DataType::Vec2}, {"vec3", DataType::Vec3},
            {"vec4", DataType::Vec4}, {"mat3", DataType::Mat3}, {"mat4", DataType::Mat4},
            {"ddg_vertex", DataType::DDGVertex}, {"ddg_halfedge", DataType::DDGHalfEdge},
            {"ddg_face", DataType::DDGFace}, {"ray_desc", DataType::RayDesc},
            {"ray_payload", DataType::RayPayload}, {"accel_struct", DataType::AccelStruct}};
        const auto it = types.find(n);
        if (it == types.end()) return std::nullopt;
        return it->second;
    }

    Type resolve(const TypeName& t) const {
        if (t.name.empty()) return {};
        if (const auto b = builtin_type(t.name)) return {*b};
        const auto it = struct_ids_.find(t.name);
        if (it == struct_ids_.end()) fail(t.pos, "Unknown type '" + t.name + "'");
        return {DataType::Struct, it->second};
    }

    std::string name_of(Type t) const {
        return t.base == DataType::Struct ? structs_[static_cast<size_t>(t.struct_id)].name
                                          : std::string(ir::to_string(t.base));
    }

    std::vector<Field> fields_of(Type t) const {
        if (t.base == DataType::Struct) return structs_[static_cast<size_t>(t.struct_id)].fields;
        std::vector<Field> out;
        for (const auto& f : ir::builtin_fields(t.base)) out.push_back({std::string(f.name), {f.type}});
        return out;
    }

    uint32_t registers(Type t) const {
        if (t.base != DataType::Struct) return ir::register_count(t.base);
        uint32_t n = 0;
        for (const auto& f : structs_[static_cast<size_t>(t.struct_id)].fields) n += registers(f.type);
        return n;
    }

    // The register-sized type of each register in t.
    void leaves(Type t, std::vector<DataType>& out) const {
        if (is_matrix(t)) {
            out.insert(out.end(), matrix_dim(t), vector_of(matrix_dim(t)).base);
        } else if (const auto fields = fields_of(t); !fields.empty()) {
            for (const auto& f : fields) leaves(f.type, out);
        } else if (t.base != DataType::Void) {
            out.push_back(t.base);
        }
    }

    void declare_structs() {
        for (const auto& st : prog_.structs) {
            if (builtin_type(st.name) || struct_ids_.contains(st.name)) {
                fail(st.pos, "Type '" + st.name + "' is defined twice");
            }
            if (st.fields.empty()) fail(st.pos, "Struct '" + st.name + "' has no fields");
            StructInfo info;
            info.name = st.name;
            ir::StructDef def;
            def.name = st.name;
            uint32_t offset = 0;
            for (const auto& f : st.fields) {
                const Type type = resolve(f.type); // a struct can only contain structs declared before it
                if (type.base == DataType::Void) fail(f.type.pos, "A field cannot be void");
                for (const auto& other : info.fields) {
                    if (other.name == f.name) fail(f.pos, "Field '" + f.name + "' is defined twice");
                }
                info.fields.push_back({f.name, type});
                def.fields.push_back({f.name, type.base, offset, type.base == DataType::Struct ? f.type.name : ""});
                offset += registers(type) * 16;
                if (offset > 16 * 4096) fail(st.pos, "Struct '" + st.name + "' is too large");
            }
            struct_ids_[st.name] = static_cast<int>(structs_.size());
            structs_.push_back(std::move(info));
            module_.structs.push_back(std::move(def));
        }
    }

    // ---- emission --------------------------------------------------------------
    uint16_t alloc(uint32_t count = 1) {
        const uint32_t r = next_reg_;
        next_reg_ += count;
        if (next_reg_ > 0xFFFF) throw CompileError(1, 1, "Shader needs more than 65535 registers");
        return static_cast<uint16_t>(r);
    }

    size_t emit(OpCode op, DataType type = DataType::Void, uint16_t dst = 0, uint16_t s0 = 0, uint16_t s1 = 0,
                uint16_t s2 = 0, uint32_t imm = 0) {
        if (fn_.instructions.size() > 2'000'000) throw CompileError(1, 1, "Shader is too large");
        fn_.instructions.push_back({op, type, dst, s0, s1, s2, imm});
        return fn_.instructions.size() - 1;
    }

    Value emit_value(OpCode op, Type type, uint16_t s0 = 0, uint16_t s1 = 0, uint16_t s2 = 0, uint32_t imm = 0) {
        const uint16_t dst = alloc(registers(type));
        emit(op, type.base, dst, s0, s1, s2, imm);
        return {type, dst};
    }

    size_t label() const { return fn_.instructions.size(); }
    void patch(size_t at) { fn_.instructions[at].imm = static_cast<uint32_t>(label()); }

    void copy(Type type, uint16_t dst, uint16_t src) {
        std::vector<DataType> parts;
        leaves(type, parts);
        for (size_t i = 0; i < parts.size(); ++i) {
            emit(OpCode::Move, parts[i], static_cast<uint16_t>(dst + i), static_cast<uint16_t>(src + i));
        }
    }

    Value constant(Type type, double v) {
        if (type.base == DataType::F32 || type.base == DataType::F16) {
            return emit_value(OpCode::LoadConstF32, type, 0, 0, 0, std::bit_cast<uint32_t>(static_cast<float>(v)));
        }
        return emit_value(OpCode::LoadConstU32, type, 0, 0, 0, static_cast<uint32_t>(static_cast<int64_t>(v)));
    }

    // Gives an integer literal its default type, i32.
    Value settle(Value v, Pos p) {
        if (!v.is_literal) return v;
        return coerce(v, {DataType::I32}, p, "");
    }

    static bool interchangeable(Type a, Type b) { return a == b || (is_float_scalar(a) && is_float_scalar(b)); }

    Value coerce(Value v, Type want, Pos p, const std::string& what) {
        if (v.is_literal) {
            if (is_float_scalar(want)) return constant(want, static_cast<double>(v.literal));
            if (want.base == DataType::U32) {
                if (v.literal < 0 || v.literal > std::numeric_limits<uint32_t>::max()) {
                    fail(p, "Value " + std::to_string(v.literal) + " does not fit in u32");
                }
                return constant(want, static_cast<double>(v.literal));
            }
            if (want.base == DataType::I32) {
                if (v.literal < std::numeric_limits<int32_t>::min() || v.literal > std::numeric_limits<int32_t>::max()) {
                    fail(p, "Value " + std::to_string(v.literal) + " does not fit in i32");
                }
                return constant(want, static_cast<double>(v.literal));
            }
            v.type = {DataType::I32};
        }
        if (!interchangeable(v.type, want)) {
            fail(p, what + " expects " + name_of(want) + ", got " + name_of(v.type));
        }
        v.type = want;
        return v;
    }

    Value splat(Value v, Type vec) {
        return emit_value(OpCode::ExtractField, vec, v.reg, 0, 0, ir::swizzle(ir::lane_count(vec.base), 0));
    }

    Value zero(Type type) {
        std::vector<DataType> parts;
        leaves(type, parts);
        const uint16_t dst = alloc(static_cast<uint32_t>(parts.size()));
        for (size_t i = 0; i < parts.size(); ++i) {
            emit(OpCode::LoadConstU32, parts[i], static_cast<uint16_t>(dst + i)); // all-zero bits in every type
        }
        return {type, dst};
    }

    // ---- scopes ----------------------------------------------------------------
    void declare(Pos p, const std::string& name, Symbol sym) {
        if (scopes_.back().contains(name)) fail(p, "'" + name + "' is already defined in this scope");
        scopes_.back()[name] = sym;
    }

    const Symbol* lookup(const std::string& name) const {
        const size_t base = frames_.empty() ? 0 : frames_.back().scope_base;
        for (size_t i = scopes_.size(); i > base; --i) {
            const auto it = scopes_[i - 1].find(name);
            if (it != scopes_[i - 1].end()) return &it->second;
        }
        return nullptr;
    }

    // ---- functions -------------------------------------------------------------
    static bool always_returns(const Block& block) {
        for (const auto& s : block) {
            if (s->kind == StmtKind::Return) return true;
            if (s->kind == StmtKind::Nested && always_returns(s->body)) return true;
            if (s->kind == StmtKind::If && always_returns(s->body) && always_returns(s->otherwise)) return true;
        }
        return false;
    }

    void require_return(const FunctionAst& fn, Type ret) const {
        if (ret.base != DataType::Void && !always_returns(fn.body)) {
            fail(fn.pos, "Function '" + fn.name + "' can end without returning " + name_of(ret));
        }
    }

    void begin_function() {
        fn_ = {};
        scopes_.clear();
        loops_.clear();
        frames_.clear();
        next_reg_ = 0;
        scopes_.emplace_back();
    }

    // Opens a frame whose return statements jump to the end; close_body() lands them there.
    void open_body(const FunctionAst& fn, Type ret) {
        Frame frame{&fn, ret, alloc(registers(ret)), {}, scopes_.size() - 1, loops_.size()};
        frames_.push_back(std::move(frame));
        generate_block(fn.body);
        // Return statements in tail position jump to the next instruction; drop those.
        auto& returns = frames_.back().returns;
        while (!returns.empty() && returns.back() + 1 == label() && !is_target(label())) {
            fn_.instructions.pop_back();
            returns.pop_back();
        }
        for (size_t at : returns) patch(at);
    }

    bool is_target(size_t index) const {
        return std::any_of(fn_.instructions.begin(), fn_.instructions.end(), [index](const auto& in) {
            return (in.op == OpCode::Branch || in.op == OpCode::BranchCond) && in.imm == index;
        });
    }

    void check_stage_signature(const FunctionAst& fn, Type ret) const {
        const auto stage = *fn.stage;
        auto need = [&](bool ok, const std::string& rule) {
            if (!ok) fail(fn.pos, "@" + std::string(ir::to_string(stage)) + " function '" + fn.name + "' " + rule);
        };
        switch (stage) {
            case ir::ShaderStage::Vertex: {
                const bool vec4_first = ret.base == DataType::Vec4 ||
                    (ret.base == DataType::Struct && fields_of(ret).front().type.base == DataType::Vec4);
                need(vec4_first, "must return vec4, or a struct whose first field is the vec4 clip-space position");
                break;
            }
            case ir::ShaderStage::Fragment:
            case ir::ShaderStage::DDGEval:
            case ir::ShaderStage::RayGen:
                need(is_vector(ret) || ret.base == DataType::F32 ||
                         (ret.base == DataType::Void && stage != ir::ShaderStage::Fragment),
                     "must return f32, vec2, vec3 or vec4");
                break;
            case ir::ShaderStage::Compute:
                need(ret.base == DataType::Void, "cannot return a value; write to a buffer with buffer_store");
                for (const auto& p : fn.params) {
                    need(resolve(p.type).base == DataType::U32, "takes only u32 parameters (the x, y, z invocation id)");
                }
                need(fn.params.size() <= 3, "takes at most three parameters");
                break;
            case ir::ShaderStage::ClosestHit:
            case ir::ShaderStage::Miss:
                need(ret.base == DataType::RayPayload, "must return ray_payload");
                break;
        }
    }

    void generate_entry(const FunctionAst& ast) {
        const Type ret = resolve(ast.return_type);
        check_stage_signature(ast, ret);
        require_return(ast, ret);
        begin_function();
        fn_.name = ast.name;
        fn_.stage = *ast.stage;
        fn_.return_type = ret.base;
        if (ret.base == DataType::Struct) fn_.return_type_name = name_of(ret);
        std::copy(std::begin(ast.workgroup), std::end(ast.workgroup), std::begin(fn_.workgroup));

        uint32_t slot = 0;
        for (const auto& p : ast.params) {
            const Type type = resolve(p.type);
            if (type.base == DataType::Void) fail(p.type.pos, "A parameter cannot be void");
            std::vector<DataType> parts;
            leaves(type, parts);
            const uint16_t reg = alloc(static_cast<uint32_t>(parts.size()));
            for (size_t i = 0; i < parts.size(); ++i) {
                emit(OpCode::LoadInput, parts[i], static_cast<uint16_t>(reg + i), 0, 0, 0, slot++);
            }
            fn_.params.push_back({p.name, type.base, reg, type.base == DataType::Struct ? p.type.name : ""});
            declare(p.pos, p.name, {type, reg, false});
        }
        fn_.input_slots = static_cast<uint16_t>(slot);

        open_body(ast, ret);
        std::vector<DataType> parts;
        leaves(ret, parts);
        fn_.output_slots = static_cast<uint16_t>(parts.size());
        for (size_t i = 0; i < parts.size(); ++i) {
            emit(OpCode::StoreOutput, parts[i], static_cast<uint16_t>(i),
                 static_cast<uint16_t>(frames_.back().result_reg + i));
        }
        emit(OpCode::Return, ret.base);
        fn_.max_registers = static_cast<uint16_t>(next_reg_);
        eliminate_dead_code();
        module_.functions.push_back(std::move(fn_));
    }

    void check_helper(const FunctionAst& ast) {
        begin_function();
        std::vector<Value> args;
        for (const auto& p : ast.params) args.push_back(zero(resolve(p.type)));
        inline_call(ast, args, ast.pos);
    }

    Value inline_call(const FunctionAst& ast, const std::vector<Value>& args, Pos p) {
        if (ast.stage) fail(p, "Cannot call '@" + std::string(ir::to_string(*ast.stage)) + "' entry point '" + ast.name + "'");
        for (const auto& f : frames_) {
            if (f.fn == &ast) fail(p, "Recursive call to '" + ast.name + "'; BWGSL functions are inlined");
        }
        if (frames_.size() > 64) fail(p, "Calls are nested too deeply");
        if (args.size() != ast.params.size()) {
            fail(p, "'" + ast.name + "' takes " + std::to_string(ast.params.size()) + " arguments, got " +
                        std::to_string(args.size()));
        }
        used_helpers_[ast.name] = true;
        const Type ret = resolve(ast.return_type);
        require_return(ast, ret);
        scopes_.emplace_back();
        for (size_t i = 0; i < args.size(); ++i) {
            const Type type = resolve(ast.params[i].type);
            if (type.base == DataType::Void) fail(ast.params[i].type.pos, "A parameter cannot be void");
            const Value v = coerce(args[i], type, p, "Argument '" + ast.params[i].name + "' of '" + ast.name + "'");
            declare(ast.params[i].pos, ast.params[i].name, {type, v.reg, false});
        }
        open_body(ast, ret);
        const Value result{ret, frames_.back().result_reg};
        frames_.pop_back();
        scopes_.pop_back();
        return result;
    }

    // Removes instructions whose results nothing reads. Runs to a fixed point.
    void eliminate_dead_code() {
        auto& code = fn_.instructions;
        while (true) {
            std::vector<bool> read(fn_.max_registers, false);
            for (const auto& in : code) {
                const auto w = ir::operand_widths(in);
                const uint32_t srcs[3] = {in.src0, in.src1, in.src2};
                for (int i = 0; i < 3; ++i) {
                    for (uint32_t k = 0; k < w.src[i]; ++k) read[srcs[i] + k] = true;
                }
            }
            std::vector<uint32_t> remap(code.size() + 1, 0);
            std::vector<ir::Instruction> kept;
            kept.reserve(code.size());
            for (size_t i = 0; i < code.size(); ++i) {
                remap[i] = static_cast<uint32_t>(kept.size());
                const auto w = ir::operand_widths(code[i]);
                bool live = w.side_effect;
                for (uint32_t k = 0; k < w.dst && !live; ++k) live = read[code[i].dst_reg + k];
                if (live) kept.push_back(code[i]);
            }
            remap[code.size()] = static_cast<uint32_t>(kept.size());
            for (auto& in : kept) {
                if (in.op == OpCode::Branch || in.op == OpCode::BranchCond) in.imm = remap[in.imm];
            }
            if (kept.size() == code.size()) return;
            code = std::move(kept);
        }
    }

    // ---- statements ------------------------------------------------------------
    void generate_block(const Block& block) {
        scopes_.emplace_back();
        for (const auto& s : block) generate(*s);
        scopes_.pop_back();
    }

    size_t branch_if_false(const Expr& cond, const char* what) {
        const Value c = expression(cond);
        if (c.is_literal || c.type.base != DataType::Bool) {
            fail(cond.pos, std::string("The condition of '") + what + "' must be bool");
        }
        return emit(OpCode::BranchCond, DataType::Bool, 0, c.reg);
    }

    void generate(const Stmt& s) {
        switch (s.kind) {
            case StmtKind::Let:
            case StmtKind::Var: {
                const Type declared = resolve(s.type);
                Value v;
                if (!s.value) {
                    v = zero(declared);
                } else {
                    v = expression(*s.value);
                    v = s.type.name.empty() ? settle(v, s.pos) : coerce(v, declared, s.value->pos, "'" + s.name + "'");
                }
                if (v.type.base == DataType::Void) fail(s.pos, "'" + s.name + "' has no value");
                const bool is_var = s.kind == StmtKind::Var;
                if (is_var || v.borrowed) {
                    const uint16_t reg = alloc(registers(v.type));
                    copy(v.type, reg, v.reg);
                    v.reg = reg;
                }
                declare(s.pos, s.name, {v.type, v.reg, is_var});
                break;
            }
            case StmtKind::Assign: assign(s); break;
            case StmtKind::Return: {
                const Frame frame = frames_.back(); // a copy: evaluating the value can grow frames_
                if (!s.value) {
                    if (frame.return_type.base != DataType::Void) {
                        fail(s.pos, "'" + frame.fn->name + "' must return " + name_of(frame.return_type));
                    }
                } else {
                    if (frame.return_type.base == DataType::Void) {
                        fail(s.pos, "'" + frame.fn->name + "' has no return type");
                    }
                    const Value v = coerce(expression(*s.value), frame.return_type, s.value->pos, "return");
                    copy(v.type, frames_.back().result_reg, v.reg);
                }
                frames_.back().returns.push_back(emit(OpCode::Branch));
                break;
            }
            case StmtKind::If: {
                const size_t to_else = branch_if_false(*s.value, "if");
                generate_block(s.body);
                if (s.otherwise.empty()) {
                    patch(to_else);
                } else {
                    const size_t to_end = emit(OpCode::Branch);
                    patch(to_else);
                    generate_block(s.otherwise);
                    patch(to_end);
                }
                break;
            }
            case StmtKind::While:
            case StmtKind::For: {
                scopes_.emplace_back();
                if (s.init) generate(*s.init);
                const size_t top = label();
                std::optional<size_t> exit;
                if (s.value) exit = branch_if_false(*s.value, s.kind == StmtKind::For ? "for" : "while");
                loops_.emplace_back();
                generate_block(s.body);
                for (size_t at : loops_.back().continues) patch(at);
                if (s.step) generate(*s.step);
                emit(OpCode::Branch, DataType::Void, 0, 0, 0, 0, static_cast<uint32_t>(top));
                if (exit) patch(*exit);
                for (size_t at : loops_.back().breaks) patch(at);
                loops_.pop_back();
                scopes_.pop_back();
                break;
            }
            case StmtKind::Break:
            case StmtKind::Continue: {
                const bool is_break = s.kind == StmtKind::Break;
                if (loops_.size() <= frames_.back().loop_base) {
                    fail(s.pos, is_break ? "'break' outside a loop" : "'continue' outside a loop");
                }
                (is_break ? loops_.back().breaks : loops_.back().continues).push_back(emit(OpCode::Branch));
                break;
            }
            case StmtKind::Expression:
                if (s.value->kind != ExprKind::Call) fail(s.pos, "This expression has no effect");
                expression(*s.value);
                break;
            case StmtKind::Nested: generate_block(s.body); break;
        }
    }

    // A place that can be written: whole registers, or some lanes of one register.
    struct Place {
        Type type;
        uint16_t reg{0};
        uint32_t lanes{0}; // swizzle mask, 0 for the whole value
    };

    Place place(const Expr& e) {
        if (e.kind == ExprKind::Name) {
            const Symbol* sym = lookup(e.text);
            if (!sym) fail(e.pos, "Undefined identifier '" + e.text + "'");
            if (!sym->is_mutable) fail(e.pos, "'" + e.text + "' cannot be assigned; declare it with 'var'");
            return {sym->type, sym->reg};
        }
        if (e.kind != ExprKind::Member && e.kind != ExprKind::Index) fail(e.pos, "Cannot assign to this expression");
        Place base = place(*e.args[0]);
        if (base.lanes != 0) fail(e.pos, "Cannot select part of a swizzle here");
        if (e.kind == ExprKind::Index) {
            const uint64_t i = parse_int(e.text, e.pos);
            if (is_matrix(base.type)) {
                check_index(e, i, matrix_dim(base.type));
                return {vector_of(matrix_dim(base.type)), static_cast<uint16_t>(base.reg + i)};
            }
            if (!is_vector(base.type)) fail(e.pos, "Cannot index " + name_of(base.type));
            check_index(e, i, ir::lane_count(base.type.base));
            return {{DataType::F32}, base.reg, ir::swizzle(1, static_cast<uint32_t>(i))};
        }
        if (is_vector(base.type)) {
            const uint32_t mask = parse_swizzle(e, base.type);
            const uint32_t n = ir::swizzle_count(mask);
            for (uint32_t i = 0; i < n; ++i) {
                for (uint32_t j = 0; j < i; ++j) {
                    if (ir::swizzle_lane(mask, i) == ir::swizzle_lane(mask, j)) {
                        fail(e.pos, "Cannot assign to '." + e.text + "': a component is repeated");
                    }
                }
            }
            return {vector_of(n), base.reg, mask};
        }
        const auto [type, offset] = find_field(e, base.type);
        return {type, static_cast<uint16_t>(base.reg + offset)};
    }

    void assign(const Stmt& s) {
        const Place dst = place(*s.target);
        Value v = expression(*s.value);
        if (s.op != TokenKind::Equal) {
            Value current{dst.type, dst.reg};
            if (dst.lanes != 0) current = emit_value(OpCode::ExtractField, dst.type, dst.reg, 0, 0, dst.lanes);
            const TokenKind op = s.op == TokenKind::PlusEqual    ? TokenKind::Plus
                                 : s.op == TokenKind::MinusEqual ? TokenKind::Minus
                                 : s.op == TokenKind::StarEqual  ? TokenKind::Star
                                                                 : TokenKind::Slash;
            v = binary(op, current, v, s.pos);
        }
        v = coerce(v, dst.type, s.value->pos, "Assignment");
        if (dst.lanes != 0) {
            emit(OpCode::InsertField, DataType::Vec4, dst.reg, dst.reg, v.reg, 0, dst.lanes);
            return;
        }
        if (v.borrowed && registers(v.type) > 1) { // source and target registers may overlap
            const uint16_t tmp = alloc(registers(v.type));
            copy(v.type, tmp, v.reg);
            v.reg = tmp;
        }
        copy(dst.type, dst.reg, v.reg);
    }

    // ---- expressions -----------------------------------------------------------
    static void check_index(const Expr& e, uint64_t i, uint32_t size) {
        if (i >= size) fail(e.pos, "Index " + e.text + " is out of range (0 to " + std::to_string(size - 1) + ")");
    }

    uint32_t parse_swizzle(const Expr& e, Type vec) const {
        const uint32_t lanes = ir::lane_count(vec.base);
        const std::string& s = e.text;
        if (s.size() > 4) fail(e.pos, "'." + s + "' is not a component of " + name_of(vec));
        for (const std::string_view set : {std::string_view("xyzw"), std::string_view("rgba"), std::string_view("uv")}) {
            uint32_t mask = static_cast<uint32_t>(s.size()) << 8;
            bool ok = true;
            for (size_t i = 0; i < s.size() && ok; ++i) {
                const size_t lane = set.find(s[i]);
                ok = lane != std::string_view::npos && lane < lanes;
                if (ok) mask |= static_cast<uint32_t>(lane) << (i * 2);
            }
            if (ok) return mask;
        }
        fail(e.pos, "'." + s + "' is not a component of " + name_of(vec));
    }

    std::pair<Type, uint32_t> find_field(const Expr& e, Type type) const {
        uint32_t offset = 0;
        const auto fields = fields_of(type);
        for (const auto& f : fields) {
            if (f.name == e.text) return {f.type, offset};
            offset += registers(f.type);
        }
        if (fields.empty()) fail(e.pos, name_of(type) + " has no fields");
        std::string names;
        for (const auto& f : fields) names += (names.empty() ? "" : ", ") + f.name;
        fail(e.pos, name_of(type) + " has no field '" + e.text + "' (it has " + names + ")");
    }

    Value expression(const Expr& e) {
        switch (e.kind) {
            case ExprKind::Int: {
                Value v;
                v.type = {DataType::I32};
                v.is_literal = true;
                v.literal = static_cast<int64_t>(parse_int(e.text, e.pos));
                return v;
            }
            case ExprKind::Float: return constant({DataType::F32}, std::strtod(e.text.c_str(), nullptr));
            case ExprKind::Bool: return constant({DataType::Bool}, e.text == "true" ? 1.0 : 0.0);
            case ExprKind::Name: {
                const Symbol* sym = lookup(e.text);
                if (!sym) fail(e.pos, "Undefined identifier '" + e.text + "'");
                Value v{sym->type, sym->reg};
                v.borrowed = sym->is_mutable;
                return v;
            }
            case ExprKind::Unary: return unary(e);
            case ExprKind::Binary: {
                if (e.op == TokenKind::AmpAmp || e.op == TokenKind::PipePipe) return short_circuit(e);
                const Value a = expression(*e.args[0]);
                const Value b = expression(*e.args[1]);
                return binary(e.op, a, b, e.pos);
            }
            case ExprKind::Member: {
                const Value base = expression(*e.args[0]);
                if (!base.is_literal && is_vector(base.type)) {
                    const uint32_t mask = parse_swizzle(e, base.type);
                    return emit_value(OpCode::ExtractField, vector_of(ir::swizzle_count(mask)), base.reg, 0, 0, mask);
                }
                const auto [type, offset] = find_field(e, base.type);
                Value v{type, static_cast<uint16_t>(base.reg + offset)};
                v.borrowed = base.borrowed;
                return v;
            }
            case ExprKind::Index: {
                const Value base = expression(*e.args[0]);
                const uint64_t i = parse_int(e.text, e.pos);
                if (is_matrix(base.type)) {
                    check_index(e, i, matrix_dim(base.type));
                    Value v{vector_of(matrix_dim(base.type)), static_cast<uint16_t>(base.reg + i)};
                    v.borrowed = base.borrowed;
                    return v;
                }
                if (base.is_literal || !is_vector(base.type)) fail(e.pos, "Cannot index " + name_of(base.type));
                check_index(e, i, ir::lane_count(base.type.base));
                return emit_value(OpCode::ExtractField, {DataType::F32}, base.reg, 0, 0,
                                  ir::swizzle(1, static_cast<uint32_t>(i)));
            }
            case ExprKind::Call: return call(e);
        }
        fail(e.pos, "Unsupported expression");
    }

    Value unary(const Expr& e) {
        Value v = expression(*e.args[0]);
        if (e.op == TokenKind::Bang) {
            if (v.is_literal || v.type.base != DataType::Bool) fail(e.pos, "'!' needs a bool");
            return emit_value(OpCode::LogicNot, v.type, v.reg);
        }
        if (v.is_literal) {
            v.literal = -v.literal;
            return v;
        }
        if (!is_floaty(v.type) && v.type.base != DataType::I32) fail(e.pos, "Cannot negate " + name_of(v.type));
        return emit_value(OpCode::Neg, v.type, v.reg);
    }

    Value short_circuit(const Expr& e) {
        const Type boolean{DataType::Bool};
        const char* op = e.op == TokenKind::AmpAmp ? "&&" : "||";
        const Value a = coerce(expression(*e.args[0]), boolean, e.args[0]->pos, op);
        const uint16_t dst = alloc();
        emit(OpCode::Move, DataType::Bool, dst, a.reg);
        uint16_t test = dst;
        if (e.op == TokenKind::PipePipe) test = emit_value(OpCode::LogicNot, boolean, dst).reg;
        const size_t skip = emit(OpCode::BranchCond, DataType::Bool, 0, test);
        const Value b = coerce(expression(*e.args[1]), boolean, e.args[1]->pos, op);
        emit(OpCode::Move, DataType::Bool, dst, b.reg);
        patch(skip);
        return {boolean, dst};
    }

    static std::string spelling(TokenKind op) {
        switch (op) {
            case TokenKind::Plus: return "+";
            case TokenKind::Minus: return "-";
            case TokenKind::Star: return "*";
            case TokenKind::Slash: return "/";
            case TokenKind::Percent: return "%";
            case TokenKind::EqualEqual: return "==";
            case TokenKind::BangEqual: return "!=";
            case TokenKind::Less: return "<";
            case TokenKind::LessEqual: return "<=";
            case TokenKind::Greater: return ">";
            case TokenKind::GreaterEqual: return ">=";
            case TokenKind::Amp: return "&";
            case TokenKind::Pipe: return "|";
            case TokenKind::Caret: return "^";
            case TokenKind::ShiftLeft: return "<<";
            case TokenKind::ShiftRight: return ">>";
            default: return "?";
        }
    }

    std::optional<Value> fold(TokenKind op, const Value& a, const Value& b, Pos p) {
        int64_t r = 0;
        switch (op) {
            case TokenKind::Plus: r = a.literal + b.literal; break;
            case TokenKind::Minus: r = a.literal - b.literal; break;
            case TokenKind::Star:
                // Both operands are below 2^33 in magnitude, so split the range check from the product.
                if (a.literal != 0 && std::abs(b.literal) > (int64_t{1} << 33) / std::abs(a.literal)) {
                    fail(p, "Integer constant does not fit in 32 bits");
                }
                r = a.literal * b.literal;
                break;
            case TokenKind::Slash:
            case TokenKind::Percent:
                if (b.literal == 0) fail(p, "Division by zero");
                r = op == TokenKind::Slash ? a.literal / b.literal : a.literal % b.literal;
                break;
            default: return std::nullopt;
        }
        if (std::abs(r) > (int64_t{1} << 33)) fail(p, "Integer constant does not fit in 32 bits");
        Value v = a;
        v.literal = r;
        return v;
    }

    Value binary(TokenKind op, Value a, Value b, Pos p) {
        if (a.is_literal && b.is_literal) {
            if (const auto folded = fold(op, a, b, p)) return *folded;
        }
        auto adapt = [this, p](Value& lit, const Value& other) {
            if (!lit.is_literal) return;
            const Type want = (is_floaty(other.type) || is_matrix(other.type)) ? Type{DataType::F32}
                              : is_int(other.type)                             ? other.type
                                                                               : Type{DataType::I32};
            lit = coerce(lit, want, p, "operand");
        };
        adapt(a, b);
        adapt(b, a);

        auto mismatch = [&]() -> Value {
            fail(p, "Cannot apply '" + spelling(op) + "' to " + name_of(a.type) + " and " + name_of(b.type));
        };

        switch (op) {
            case TokenKind::Plus:
            case TokenKind::Minus:
            case TokenKind::Star:
            case TokenKind::Slash:
            case TokenKind::Percent: {
                if (op == TokenKind::Star && (is_matrix(a.type) || is_matrix(b.type))) return matrix_product(a, b, p);
                Type type = a.type;
                if (is_floaty(a.type) && is_floaty(b.type)) {
                    if (is_vector(a.type) && is_float_scalar(b.type)) b = splat(b, a.type);
                    else if (is_float_scalar(a.type) && is_vector(b.type)) a = splat(a, type = b.type);
                    else if (!interchangeable(a.type, b.type)) return mismatch();
                } else if (!is_int(a.type) || a.type != b.type) {
                    return mismatch();
                }
                const OpCode code = op == TokenKind::Plus    ? OpCode::Add
                                    : op == TokenKind::Minus ? OpCode::Sub
                                    : op == TokenKind::Star  ? OpCode::Mul
                                    : op == TokenKind::Slash ? OpCode::Div
                                                             : OpCode::Mod;
                return emit_value(code, type, a.reg, b.reg);
            }
            case TokenKind::Amp:
            case TokenKind::Pipe:
            case TokenKind::Caret:
            case TokenKind::ShiftLeft:
            case TokenKind::ShiftRight: {
                if (!is_int(a.type) || a.type != b.type) return mismatch();
                const OpCode code = op == TokenKind::Amp         ? OpCode::BitAnd
                                    : op == TokenKind::Pipe      ? OpCode::BitOr
                                    : op == TokenKind::Caret     ? OpCode::BitXor
                                    : op == TokenKind::ShiftLeft ? OpCode::Shl
                                                                 : OpCode::Shr;
                return emit_value(code, a.type, a.reg, b.reg);
            }
            default: break;
        }

        const bool equality = op == TokenKind::EqualEqual || op == TokenKind::BangEqual;
        const bool scalar = is_float_scalar(a.type) || is_int(a.type) || (equality && a.type.base == DataType::Bool);
        if (!scalar || !interchangeable(a.type, b.type)) return mismatch();
        if (op == TokenKind::Greater || op == TokenKind::GreaterEqual) std::swap(a, b);
        const OpCode code = op == TokenKind::EqualEqual                              ? OpCode::CmpEq
                            : op == TokenKind::BangEqual                             ? OpCode::CmpNe
                            : (op == TokenKind::Less || op == TokenKind::Greater)    ? OpCode::CmpLt
                                                                                     : OpCode::CmpLe;
        return emit_value(code, {DataType::Bool}, a.reg, b.reg, 0, static_cast<uint32_t>(a.type.base));
    }

    Value matrix_product(Value a, Value b, Pos p) {
        if (is_matrix(a.type) && is_matrix(b.type) && a.type == b.type) {
            return emit_value(OpCode::MatMulMat, a.type, a.reg, b.reg, 0, matrix_dim(a.type));
        }
        if (is_matrix(a.type) && b.type == vector_of(matrix_dim(a.type))) {
            return emit_value(OpCode::MatMulVec, b.type, a.reg, b.reg, 0, matrix_dim(a.type));
        }
        if (is_float_scalar(a.type)) std::swap(a, b);
        if (is_matrix(a.type) && is_float_scalar(b.type)) {
            const uint32_t n = matrix_dim(a.type);
            const Type column = vector_of(n);
            const Value s = splat(b, column);
            const uint16_t dst = alloc(n);
            for (uint32_t i = 0; i < n; ++i) {
                emit(OpCode::Mul, column.base, static_cast<uint16_t>(dst + i), static_cast<uint16_t>(a.reg + i), s.reg);
            }
            return {a.type, dst};
        }
        fail(p, "Cannot multiply " + name_of(a.type) + " and " + name_of(b.type));
    }

    // ---- calls -----------------------------------------------------------------
    static const std::unordered_map<std::string_view, MathFn>& math_functions() {
        static const auto table = [] {
            std::unordered_map<std::string_view, MathFn> t;
            for (uint8_t i = 0; i < static_cast<uint8_t>(MathFn::Count); ++i) {
                t[ir::to_string(static_cast<MathFn>(i))] = static_cast<MathFn>(i);
            }
            return t;
        }();
        return table;
    }

    static bool is_reserved_name(const std::string& n) {
        static const std::unordered_map<std::string_view, int> names = {
            {"dot", 0}, {"cross", 0}, {"normalize", 0}, {"fma", 0}, {"select", 0}, {"transpose", 0},
            {"buffer_load", 0}, {"buffer_store", 0}, {"push_u32", 0}, {"push_i32", 0}, {"push_f32", 0},
            {"view_projection", 0}, {"camera_position", 0}, {"light_direction", 0}, {"instance_id", 0},
            {"vertex_id", 0}, {"ddg_mean_curvature", 0}, {"ddg_gaussian_curvature", 0}, {"ddg_cotan_weight", 0},
            {"ddg_exterior_deriv", 0}, {"ddg_fetch_halfedge", 0}, {"ddg_fetch_vertex", 0}, {"bdb_decode_texel", 0}, {"bdb_fetch_ddg_patch", 0}, {"trace_ray", 0}};
        return builtin_type(n) || names.contains(n) || math_functions().contains(n);
    }

    Value call(const Expr& e) {
        const std::string& name = e.text;

        // trace_ray writes its payload, so that argument is a variable rather than a value.
        if (name == "trace_ray") return trace_ray(e);

        std::vector<Value> args;
        args.reserve(e.args.size());
        for (const auto& a : e.args) args.push_back(expression(*a));

        if (const auto it = functions_.find(name); it != functions_.end()) return inline_call(*it->second, args, e.pos);
        if (const auto t = builtin_type(name)) return construct(e, {*t}, args);
        if (const auto it = struct_ids_.find(name); it != struct_ids_.end()) {
            return construct(e, {DataType::Struct, it->second}, args);
        }
        if (const auto it = math_functions().find(name); it != math_functions().end()) return math(e, it->second, args);

        auto arity = [&](size_t n) {
            if (args.size() != n) {
                fail(e.pos, "'" + name + "' takes " + std::to_string(n) + (n == 1 ? " argument" : " arguments") +
                                ", got " + std::to_string(args.size()));
            }
        };
        auto arg = [&](size_t i, DataType want) {
            return coerce(args[i], {want}, e.args[i]->pos, "Argument " + std::to_string(i + 1) + " of '" + name + "'").reg;
        };

        if (name == "dot") {
            arity(2);
            if (args[0].is_literal || !is_vector(args[0].type)) fail(e.pos, "'dot' needs two vectors");
            const uint16_t a = args[0].reg, b = arg(1, args[0].type.base);
            return emit_value(OpCode::Dot, {DataType::F32}, a, b, 0, ir::lane_count(args[0].type.base));
        }
        if (name == "cross") {
            arity(2);
            const uint16_t a = arg(0, DataType::Vec3), b = arg(1, DataType::Vec3);
            return emit_value(OpCode::Cross, {DataType::Vec3}, a, b);
        }
        if (name == "normalize") {
            arity(1);
            if (args[0].is_literal || !is_vector(args[0].type)) fail(e.pos, "'normalize' needs a vector");
            return emit_value(OpCode::Normalize, args[0].type, args[0].reg);
        }
        if (name == "fma") {
            arity(3);
            const Type t = args[0].is_literal ? Type{DataType::F32} : args[0].type;
            if (!is_floaty(t)) fail(e.pos, "'fma' needs floating-point arguments");
            const uint16_t a = arg(0, t.base), b = arg(1, t.base), c = arg(2, t.base);
            return emit_value(OpCode::FMA, t, a, b, c);
        }
        if (name == "select") {
            arity(3);
            const Type t = args[0].is_literal ? (args[1].is_literal ? Type{DataType::I32} : args[1].type) : args[0].type;
            if (registers(t) != 1) fail(e.pos, "'select' works on scalars and vectors");
            const uint16_t a = arg(0, t.base), b = arg(1, t.base), c = arg(2, DataType::Bool);
            return emit_value(OpCode::Select, t, a, b, c);
        }
        if (name == "transpose") {
            arity(1);
            if (!is_matrix(args[0].type)) fail(e.pos, "'transpose' needs a matrix");
            return emit_value(OpCode::MatTranspose, args[0].type, args[0].reg, 0, 0, matrix_dim(args[0].type));
        }
        if (name == "buffer_load") {
            arity(2);
            const uint16_t slot = arg(0, DataType::U32), index = arg(1, DataType::U32);
            return emit_value(OpCode::BufferLoad, {DataType::Vec4}, slot, index);
        }
        if (name == "buffer_store") {
            arity(3);
            const uint16_t slot = arg(0, DataType::U32), index = arg(1, DataType::U32), v = arg(2, DataType::Vec4);
            emit(OpCode::BufferStore, DataType::Void, 0, slot, index, v);
            return {};
        }
        if (name == "push_u32" || name == "push_i32" || name == "push_f32") {
            arity(1);
            const DataType t = name == "push_u32" ? DataType::U32 : name == "push_i32" ? DataType::I32 : DataType::F32;
            const uint16_t index = arg(0, DataType::U32);
            return emit_value(OpCode::LoadPush, {t}, index);
        }
        struct BuiltinCall { std::string_view name; ir::Builtin id; DataType type; };
        static constexpr BuiltinCall builtins[] = {
            {"view_projection", ir::Builtin::ViewProjection, DataType::Mat4},
            {"camera_position", ir::Builtin::CameraPosition, DataType::Vec3},
            {"light_direction", ir::Builtin::LightDirection, DataType::Vec3},
            {"instance_id", ir::Builtin::InstanceId, DataType::U32},
            {"vertex_id", ir::Builtin::VertexId, DataType::U32}};
        for (const auto& b : builtins) {
            if (name != b.name) continue;
            arity(0);
            return emit_value(OpCode::LoadBuiltin, {b.type}, 0, 0, 0, static_cast<uint32_t>(b.id));
        }
        if (name == "ddg_mean_curvature" || name == "ddg_cotan_weight") {
            arity(2);
            const uint16_t v = arg(0, DataType::DDGVertex), he = arg(1, DataType::DDGHalfEdge);
            return name == "ddg_mean_curvature" ? emit_value(OpCode::DDGMeanCurvature, {DataType::Vec3}, v, he)
                                                : emit_value(OpCode::DDGCotanWeight, {DataType::F32}, v, he);
        }
        if (name == "ddg_gaussian_curvature") {
            arity(1);
            return emit_value(OpCode::DDGGaussianCurvature, {DataType::F32}, arg(0, DataType::DDGVertex));
        }
        if (name == "ddg_exterior_deriv") {
            arity(2);
            const uint16_t he = arg(0, DataType::DDGHalfEdge), slot = arg(1, DataType::U32);
            return emit_value(OpCode::DDGExteriorDeriv, {DataType::F32}, he, slot);
        }
        if (name == "ddg_fetch_halfedge" || name == "ddg_fetch_vertex") {
            arity(2);
            const uint16_t mesh = arg(0, DataType::U32), id = arg(1, DataType::U32);
            return name == "ddg_fetch_vertex" ? emit_value(OpCode::DDGFetchVertex, {DataType::DDGVertex}, mesh, id)
                                              : emit_value(OpCode::DDGFetchHalfEdge, {DataType::DDGHalfEdge}, mesh, id);
        }
        if (name == "bdb_decode_texel") {
            arity(2);
            const uint16_t handle = arg(0, DataType::U32), uv = arg(1, DataType::Vec2);
            return emit_value(OpCode::BDBDecodeTexel, {DataType::Vec4}, handle, uv);
        }
        if (name == "bdb_fetch_ddg_patch") {
            arity(2);
            const uint16_t handle = arg(0, DataType::U32), patch_id = arg(1, DataType::U32);
            return emit_value(OpCode::BDBFetchDDGPatch, {DataType::DDGFace}, handle, patch_id);
        }
        fail(e.pos, "Unknown function or intrinsic '" + name + "'");
    }

    Value trace_ray(const Expr& e) {
        if (e.args.size() != 3) {
            fail(e.pos, "'trace_ray' takes 3 arguments, got " + std::to_string(e.args.size()));
        }
        const Value tlas = coerce(expression(*e.args[0]), {DataType::AccelStruct}, e.args[0]->pos, "Argument 1 of 'trace_ray'");
        const Value ray = coerce(expression(*e.args[1]), {DataType::RayDesc}, e.args[1]->pos, "Argument 2 of 'trace_ray'");
        const Place payload = place(*e.args[2]);
        if (payload.type.base != DataType::RayPayload) {
            fail(e.args[2]->pos, "Argument 3 of 'trace_ray' expects ray_payload, got " + name_of(payload.type));
        }
        emit(OpCode::RTTraceRay, DataType::Void, 0, tlas.reg, ray.reg, payload.reg);
        return {};
    }

    Value math(const Expr& e, MathFn fn, std::vector<Value>& args) {
        const size_t want = fn <= MathFn::Length ? 1 : fn <= MathFn::Distance ? 2 : 3;
        if (args.size() != want) {
            fail(e.pos, "'" + e.text + "' takes " + std::to_string(want) + (want == 1 ? " argument" : " arguments") +
                            ", got " + std::to_string(args.size()));
        }
        // The widest argument sets the type; scalars broadcast to it.
        Type type{DataType::F32};
        bool all_int = true;
        for (const auto& a : args) {
            if (is_vector(a.type)) type = a.type;
            if (a.is_literal) continue;
            if (!is_int(a.type)) all_int = false;
        }
        const bool int_ok = fn == MathFn::Abs || fn == MathFn::Sign || fn == MathFn::Min || fn == MathFn::Max || fn == MathFn::Clamp;
        if (all_int && int_ok) {
            type = {DataType::I32};
            for (const auto& a : args) if (!a.is_literal) type = a.type;
        }
        if ((fn == MathFn::Length || fn == MathFn::Distance || fn == MathFn::Reflect) && !is_vector(type)) {
            fail(e.pos, "'" + e.text + "' needs vectors");
        }
        uint16_t regs[3]{0, 0, 0};
        for (size_t i = 0; i < args.size(); ++i) {
            Value v = args[i];
            if (v.is_literal) v = coerce(v, is_int(type) ? type : Type{DataType::F32}, e.args[i]->pos, "argument");
            if (is_vector(type) && is_float_scalar(v.type)) v = splat(v, type);
            regs[i] = coerce(v, type, e.args[i]->pos, "Argument " + std::to_string(i + 1) + " of '" + e.text + "'").reg;
        }
        const Type result = (fn == MathFn::Length || fn == MathFn::Distance) ? Type{DataType::F32} : type;
        return emit_value(OpCode::Math, result, regs[0], regs[1], regs[2],
                          static_cast<uint32_t>(fn) | (ir::lane_count(type.base) << 8));
    }

    Value construct(const Expr& e, Type type, std::vector<Value>& args) {
        if (type.base == DataType::Void) fail(e.pos, "Cannot construct void");
        if (args.empty()) return zero(type);

        if (is_vector(type)) return construct_vector(e, type, args);
        if (is_matrix(type)) {
            const uint32_t n = matrix_dim(type);
            if (args.size() != n) fail(e.pos, "'" + e.text + "' takes " + std::to_string(n) + " column vectors");
            const uint16_t dst = alloc(n);
            for (uint32_t i = 0; i < n; ++i) {
                const Value c = coerce(args[i], vector_of(n), e.args[i]->pos, "Column " + std::to_string(i));
                emit(OpCode::Move, c.type.base, static_cast<uint16_t>(dst + i), c.reg);
            }
            return {type, dst};
        }
        if (ir::lane_count(type.base) == 1) { // scalar conversion
            if (args.size() != 1) fail(e.pos, "'" + e.text + "' converts one value");
            if (args[0].is_literal && (is_float_scalar(type) || is_int(type))) return coerce(args[0], type, e.pos, e.text);
            const Value v = settle(args[0], e.pos);
            if (type.base == DataType::AccelStruct ? v.type.base != DataType::U32
                                                   : ir::lane_count(v.type.base) != 1) {
                fail(e.pos, "Cannot convert " + name_of(v.type) + " to " + name_of(type));
            }
            return emit_value(OpCode::Convert, type, v.reg, 0, 0, static_cast<uint32_t>(v.type.base));
        }

        const auto fields = fields_of(type);
        if (args.size() != fields.size()) {
            fail(e.pos, "'" + e.text + "' has " + std::to_string(fields.size()) + " fields, got " +
                            std::to_string(args.size()) + " values");
        }
        const uint16_t dst = alloc(registers(type));
        uint32_t offset = 0;
        for (size_t i = 0; i < fields.size(); ++i) {
            const Value v = coerce(args[i], fields[i].type, e.args[i]->pos, "Field '" + fields[i].name + "'");
            copy(v.type, static_cast<uint16_t>(dst + offset), v.reg);
            offset += registers(fields[i].type);
        }
        return {type, dst};
    }

    Value construct_vector(const Expr& e, Type type, std::vector<Value>& args) {
        const uint32_t want = ir::lane_count(type.base);
        uint32_t have = 0;
        for (size_t i = 0; i < args.size(); ++i) {
            if (args[i].is_literal) args[i] = coerce(args[i], {DataType::F32}, e.args[i]->pos, "component");
            if (!is_floaty(args[i].type)) {
                fail(e.args[i]->pos, "'" + e.text + "' takes f32 and vectors, got " + name_of(args[i].type) +
                                         "; convert with f32(...)");
            }
            have += ir::lane_count(args[i].type.base);
        }
        if (args.size() == 1 && have == 1) return splat(args[0], type);
        if (have != want) {
            fail(e.pos, "'" + e.text + "' needs " + std::to_string(want) + " components, got " + std::to_string(have));
        }
        const size_t head = std::min<size_t>(args.size(), 3);
        uint16_t regs[3]{0, 0, 0};
        uint32_t imm = 0;
        for (size_t i = 0; i < head; ++i) {
            regs[i] = args[i].reg;
            imm |= ir::lane_count(args[i].type.base) << (i * 4);
        }
        Value v = emit_value(OpCode::ConstructVec, type, regs[0], regs[1], regs[2], imm);
        if (args.size() == 4) { // only vec4(f32, f32, f32, f32)
            v = emit_value(OpCode::InsertField, type, v.reg, args[3].reg, 0, ir::swizzle(1, 3));
        }
        return v;
    }
};

} // namespace

ir::Module Compiler::compile(std::string_view source) {
    Lexer lexer(source);
    Parser parser(lexer.tokenize());
    const Program program = parser.parse();
    return Generator(program).run();
}

} // namespace bwgf::compiler
