#include "test.hpp"
#include <cstring>
#include <iostream>

int main(int argc, char** argv) {
    int failed = 0, ran = 0;
    for (const auto& c : test::cases()) {
        if (argc > 1 && !std::strstr(c.name, argv[1])) continue;
        ++ran;
        try {
            c.run();
            std::cout << "ok    " << c.name << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "FAIL  " << c.name << "\n      " << e.what() << "\n";
        }
    }
    std::cout << ran - failed << " of " << ran << " passed\n";
    return failed == 0 && ran > 0 ? 0 : 1;
}
