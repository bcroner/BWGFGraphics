#pragma once

#include <cmath>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

// A minimal test harness: TEST(name) { CHECK(...); }
namespace test {

struct Case {
    const char* name;
    void (*run)();
};
inline std::vector<Case>& cases() {
    static std::vector<Case> all;
    return all;
}
struct Register {
    Register(const char* name, void (*run)()) { cases().push_back({name, run}); }
};

[[noreturn]] inline void fail(const char* file, int line, const std::string& what) {
    throw std::runtime_error(std::string(file) + ":" + std::to_string(line) + ": " + what);
}
inline void near(double a, double b, double eps, const char* file, int line, const char* expr) {
    if (!(std::fabs(a - b) <= eps)) {
        fail(file, line, std::string(expr) + ": " + std::to_string(a) + " vs " + std::to_string(b));
    }
}
// Checks that f throws and that the message contains text.
inline void throws(const std::function<void()>& f, const std::string& text, const char* file, int line) {
    try {
        f();
    } catch (const std::exception& e) {
        if (std::string(e.what()).find(text) == std::string::npos) {
            fail(file, line, "wrong error: \"" + std::string(e.what()) + "\", expected \"" + text + "\"");
        }
        return;
    }
    fail(file, line, "expected an error containing \"" + text + "\"");
}

} // namespace test

#define TEST(name)                                              \
    static void test_##name();                                  \
    static const test::Register register_##name(#name, test_##name); \
    static void test_##name()
#define CHECK(cond) do { if (!(cond)) test::fail(__FILE__, __LINE__, #cond); } while (false)
#define CHECK_NEAR(a, b, eps) test::near((a), (b), (eps), __FILE__, __LINE__, #a " near " #b)
#define CHECK_THROWS(stmt, text) test::throws([&] { stmt; }, text, __FILE__, __LINE__)
