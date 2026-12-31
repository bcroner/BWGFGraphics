#include "bwgf/bwgf_ref_backend.hpp"
#include "bwgf/bwgsl_compiler.hpp"
#include "test.hpp"

using namespace bwgf;
using ref::Vec4f;

namespace {

ir::Module compile(const std::string& src) { return compiler::Compiler().compile(src); }

// Runs the body of a function returning vec4 with inputs a and b.
Vec4f eval(const std::string& body, float a = 0.0f, float b = 0.0f, const std::string& helpers = "") {
    const auto mod = compile(helpers + "\n@ddg_eval fn main(a: f32, b: f32) -> vec4 {" + body + "}");
    const auto copy = ir::Module::deserialize(mod.serialize()); // every test also covers the byte format
    const Vec4f in[] = {{a, 0, 0, 0}, {b, 0, 0, 0}};
    return ref::ShaderVM().execute(copy.functions.at(0), in);
}
float eval1(const std::string& expr, float a = 0.0f, float b = 0.0f) {
    return eval("return vec4(f32(" + expr + "));", a, b).x;
}
void check_vec(const Vec4f& v, float x, float y, float z, float w, int line) {
    const char* names = "result";
    test::near(v.x, x, 1e-4, __FILE__, line, names);
    test::near(v.y, y, 1e-4, __FILE__, line, names);
    test::near(v.z, z, 1e-4, __FILE__, line, names);
    test::near(v.w, w, 1e-4, __FILE__, line, names);
}
#define CHECK_VEC(v, x, y, z, w) check_vec((v), (x), (y), (z), (w), __LINE__)

} // namespace

TEST(arithmetic_and_precedence) {
    CHECK_NEAR(eval1("1.0 + 2.0 * 3.0 - 8.0 / 4.0"), 5.0, 0);
    CHECK_NEAR(eval1("-(a - b) * 2", 1, 3), 4.0, 0);
    CHECK_NEAR(eval1("a - b - 1.0", 10, 3), 6.0, 0);
    CHECK_NEAR(eval1("-a * -b", 2, 3), 6.0, 0);
    CHECK_NEAR(eval1("1.5e2 + .5 + 2f"), 152.5, 0);
    CHECK_NEAR(eval1("a / b", 1, 0), 0.0, 0); // division by zero is defined as zero
}

TEST(integers) {
    CHECK_NEAR(eval1("7 / 2"), 3, 0);
    CHECK_NEAR(eval1("i32(a) / 2", -7), -3, 0);
    CHECK_NEAR(eval1("i32(a) % 3", -7), -1, 0);
    CHECK_NEAR(eval1("(u32(a) << 4 | 0xF) ^ 1", 2), 46, 0);
    CHECK_NEAR(eval1("i32(a) >> 1", -8), -4, 0);
    CHECK_NEAR(eval1("u32(a)", -5), 0, 0); // conversions saturate
    CHECK_NEAR(eval1("i32(a) / (i32(a) - 5)", 5), 0, 0);
    // Exact above 2^24, where a float could not hold it.
    CHECK_NEAR(eval1("(u32(a) + 16777217) - 16777216", 0), 1, 0);
}

TEST(vectors_and_swizzles) {
    CHECK_VEC(eval("let v = vec4(1.0, 2.0, 3.0, 4.0); return v.wzyx;"), 4, 3, 2, 1);
    CHECK_VEC(eval("let v = vec4(1.0, 2.0, 3.0, 4.0); return vec4(v.xy, v.ba);"), 1, 2, 3, 4);
    CHECK_VEC(eval("return vec4(vec3(1.0, 2.0, 3.0) * 2.0, 1);"), 2, 4, 6, 1);
    CHECK_VEC(eval("return 1.0 - vec4(vec2(a), vec2(b));", 1, 2), 0, 0, -1, -1);
    CHECK_VEC(eval("var v = vec4(); v.y = 5.0; v.xw = vec2(1.0, 2.0); v.z += 3.0; v[0] -= 1; return v;"), 0, 5, 3, 2);
    CHECK_VEC(eval("var v = vec4(1,2,3,4); v.xy = v.yx; return v;"), 2, 1, 3, 4);
    CHECK_VEC(eval("return vec4(1.0, vec2(2.0, 3.0), 4.0);"), 1, 2, 3, 4);
}

TEST(math_functions) {
    CHECK_NEAR(eval1("dot(vec3(1,2,3), vec3(4,5,6))"), 32, 1e-5);
    CHECK_NEAR(eval1("length(vec2(3.0, 4.0))"), 5, 1e-5);
    CHECK_NEAR(eval1("length(normalize(vec3(3.0, 4.0, 5.0)))"), 1, 1e-5);
    CHECK_NEAR(eval1("distance(vec3(1.0), vec3(1.0, 1.0, 3.0))"), 2, 1e-5);
    CHECK_NEAR(eval1("clamp(a, 0, 1)", 5), 1, 0);
    CHECK_NEAR(eval1("clamp(i32(a), 0, 3)", 5), 3, 0);
    CHECK_NEAR(eval1("smoothstep(0.0, 2.0, a)", 1), 0.5, 1e-6);
    CHECK_NEAR(eval1("pow(2.0, 10.0) + sqrt(16.0) + atan2(0.0, 1.0)"), 1028, 1e-3);
    CHECK_NEAR(eval1("fma(2.0, 3.0, 4.0)"), 10, 0);
    CHECK_NEAR(eval1("select(1.0, 2.0, a > b)", 3, 2), 2, 0);
    CHECK_VEC(eval("return vec4(cross(vec3(1,0,0), vec3(0,1,0)), 0);"), 0, 0, 1, 0);
    CHECK_VEC(eval("return mix(vec4(0.0), vec4(2.0), 0.25);"), 0.5f, 0.5f, 0.5f, 0.5f);
    CHECK_VEC(eval("return vec4(reflect(vec3(1,-1,0), vec3(0,1,0)), 0);"), 1, 1, 0, 0);
    CHECK_VEC(eval("return vec4(fract(-0.25), sign(-2.0), floor(-0.5), round(2.5));"), 0.75f, -1, -1, 2);
}

TEST(matrices) {
    const std::string m = "let m = mat3(vec3(1,2,3), vec3(4,5,6), vec3(7,8,10));";
    CHECK_VEC(eval(m + "return vec4(m * vec3(1,0,2), 0);"), 15, 18, 23, 0);
    CHECK_VEC(eval(m + "return vec4(transpose(m)[0], m[2].z);"), 1, 4, 7, 10);
    CHECK_VEC(eval(m + "return vec4((m * transpose(m))[0], 0);"), 66, 78, 97, 0);
    CHECK_VEC(eval(m + "let k = 2 * m; return vec4(k[1], 0);"), 8, 10, 12, 0);
    CHECK_VEC(eval("var m = mat4(); m[1].z = 3.0; m[3] = vec4(1.0); return m * vec4(0,1,0,1);"), 1, 1, 4, 1);
}

TEST(control_flow) {
    CHECK_NEAR(eval("if a > b { return vec4(1); } else if a == b { return vec4(2); } return vec4(3);", 2, 2).x, 2, 0);
    CHECK_NEAR(eval("var s = 0.0; for (var i = 0; i < 10; i += 1) { if i == 3 { continue; } if i == 6 { break; } s += f32(i); } return vec4(s);").x, 12, 0);
    CHECK_NEAR(eval("var n = 0; var x = 27; while x != 1 { if x % 2 == 0 { x /= 2; } else { x = 3 * x + 1; } n += 1; } return vec4(f32(n));").x, 111, 0);
    CHECK_NEAR(eval("var s = 0.0; for (var i = 0; i < 3; i += 1) { for (var j = 0; j < 3; j += 1) { if j > i { break; } s += 1.0; } } return vec4(s);").x, 6, 0);
    // && and || skip their right side: dividing the buffer would throw otherwise.
    CHECK_NEAR(eval1("a > 0.0 && b > 0.0", 1, 0), 0, 0);
    CHECK_NEAR(eval1("a > 0.0 || b > 0.0", 1, 0), 1, 0);
    CHECK_NEAR(eval1("!(a > 0.0) || b >= 0.0 && true", 1, 0), 1, 0);
}

TEST(variables_do_not_alias) {
    CHECK_NEAR(eval("var x = 1.0; let y = x; x = 5.0; return vec4(y);").x, 1, 0);
    CHECK_NEAR(eval("var x = 1.0; { let x = 9.0; } return vec4(x);").x, 1, 0);
    CHECK_NEAR(eval("var p = ray_payload(); let q = p; p.t = 4.0; return vec4(q.t + p.t);").x, 4, 0);
}

TEST(functions_and_structs) {
    const std::string helpers = R"(
        struct Pair { a: f32; m: mat3; b: vec3; };
        struct Outer { p: Pair; k: f32; };
        fn make(x: f32) -> Outer { return Outer(Pair(x, mat3(vec3(1), vec3(2), vec3(3)), vec3(x, 0, 1)), 7.0); }
        fn pick(o: Outer, first: bool) -> f32 { if first { return o.p.a; } return o.k + o.p.b.x; }
        fn twice(x: f32) -> f32 { return x + x; }
    )";
    CHECK_VEC(eval("var o = make(a); o.p.b.x = 100.0; let n = make(b); return vec4(pick(o, true), pick(o, false), pick(n, false), twice(twice(a)));", 3, 4, helpers),
              3, 107, 11, 12);
    CHECK_NEAR(eval("return vec4(make(a).p.m[2].y);", 3, 4, helpers).x, 3, 0);
}

TEST(compile_errors_name_the_problem) {
    auto bad = [](const std::string& body, const std::string& message) {
        CHECK_THROWS(eval(body), message);
    };
    bad("return vec4(q);", "Undefined identifier 'q'");
    bad("let x = 1.0; x = 2.0; return vec4(x);", "cannot be assigned");
    bad("a = 2.0; return vec4(a);", "cannot be assigned");
    bad("return vec3(1.0);", "return expects vec4, got vec3");
    bad("if a { } return vec4(1);", "must be bool");
    bad("return vec4(1.0, 2.0);", "needs 4 components, got 2");
    bad("return vec4(1.0) + vec3(1.0);", "Cannot apply '+' to vec4 and vec3");
    bad("let i = 3; return vec4(a * i);", "Cannot apply '*' to f32 and i32");
    bad("return vec4(1.0).xq;", "not a component");
    bad("return vec4(vec2(1.0).z);", "not a component");
    bad("var v = vec4(1); v.xx = vec2(1); return v;", "repeated");
    bad("return vec4(nope(1.0));", "Unknown function or intrinsic 'nope'");
    bad("break; return vec4(1);", "outside a loop");
    bad("let x = 1; let x = 2; return vec4(1);", "already defined");
    bad("let x = 5000000000; return vec4(1);", "does not fit");
    bad("a + b; return vec4(1);", "no effect");
    bad("return vec4(1.0.0);", "BWGSL Error");
    bad("return vec4($);", "Unexpected character");
    bad("if a > 0.0 { return vec4(1); }", "can end without returning");
    bad("let m = mat3(vec3(1), vec3(1), vec3(1)); return vec4(m[3], 1);", "out of range");

    CHECK_THROWS(compile("fn f() -> f32 { return g(); } fn g() -> f32 { return f(); } @fragment fn m() -> f32 { return f(); }"), "Recursive");
    CHECK_THROWS(compile("fn unused() -> f32 { return vec2(1); }"), "return expects f32");
    CHECK_THROWS(compile("fn dot() {}"), "built-in name");
    CHECK_THROWS(compile("struct A { x: B; }; struct B { x: f32; };"), "Unknown type 'B'");
    CHECK_THROWS(compile("@pixel fn m() {}"), "Unknown shader stage");
    CHECK_THROWS(compile("@vertex fn m() -> vec3 { return vec3(1); }"), "must return vec4");
    CHECK_THROWS(compile("@compute fn m() -> f32 { return 1.0; }"), "cannot return a value");
    CHECK_THROWS(compile("@miss fn m() -> vec4 { return vec4(1); }"), "must return ray_payload");
    CHECK_THROWS(compile("/* open"), "Unterminated");
    CHECK_THROWS(compile(std::string("@fragment fn m() -> f32 { return ") + std::string(5000, '(')), "nested too deeply");
    try {
        compile("@fragment fn m() -> f32 {\n  return\n    zz;\n}");
        CHECK(false);
    } catch (const compiler::CompileError& e) {
        CHECK(e.line() == 3 && e.col() == 5);
    }
}

TEST(bytecode_rejects_damage) {
    const auto good = compile("struct S { x: f32; }; @ddg_eval fn main(a: f32, v: ddg_vertex) -> vec4 { "
                              "if a > 0.0 { return vec4(v.uv, 0, 1); } return vec4(a); }").serialize();
    const auto again = ir::Module::deserialize(good).serialize();
    CHECK(good == again);
    for (size_t n = 0; n < good.size(); ++n) {
        CHECK_THROWS(ir::Module::deserialize({good.data(), n}), "BWGI");
    }
    // No single corrupted byte may crash the reader, or the VM on what the reader accepts.
    for (size_t i = 0; i < good.size(); ++i) {
        for (const uint8_t flip : {uint8_t{0x01}, uint8_t{0x80}, uint8_t{0xFF}}) {
            auto damaged = good;
            damaged[i] = static_cast<uint8_t>(damaged[i] ^ flip);
            try {
                const auto mod = ir::Module::deserialize(damaged);
                for (const auto& fn : mod.functions) {
                    bool loops = false; // a flipped branch can make an endless loop; the step limit covers it, slowly
                    for (size_t pc = 0; pc < fn.instructions.size(); ++pc) {
                        const auto& in = fn.instructions[pc];
                        loops |= (in.op == ir::OpCode::Branch || in.op == ir::OpCode::BranchCond) && in.imm <= pc;
                    }
                    if (loops) continue;
                    std::vector<ref::Register> in(fn.input_slots), out(4);
                    ref::ShaderHost host;
                    ref::ShaderVM().run(fn, in, out, host);
                }
            } catch (const std::runtime_error&) {
            }
        }
    }
    auto old = good;
    old[6] = 1; // minor version
    CHECK_THROWS(ir::Module::deserialize(old), "recompile the shader");
}

TEST(endless_loops_are_reported) {
    CHECK_THROWS(eval("while true { } return vec4(1);"), "endless");
}

TEST(dead_code_is_removed) {
    const auto mod = compile("@ddg_eval fn main(v: ddg_vertex, he: ddg_halfedge) -> f32 { let unused = v.uv * 2.0; return v.dual_area; }");
    size_t loads = 0;
    for (const auto& in : mod.functions[0].instructions) loads += in.op == ir::OpCode::LoadInput;
    CHECK(loads == 1);
    CHECK(mod.functions[0].input_slots == 18);
    CHECK(ir::disassemble(mod).find("LoadInput") != std::string::npos);
}
