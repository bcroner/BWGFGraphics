#include "bwgf/bwgsl_compiler.hpp"
#include <fstream>
#include <iostream>
#include <sstream>

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: bwgslc <input.bwgsl> <output.bwgir>\n";
        return 1;
    }

    std::ifstream in(argv[1]);
    if (!in) {
        std::cerr << "Failed to open input shader: " << argv[1] << "\n";
        return 1;
    }

    std::ostringstream ss;
    ss << in.rdbuf();

    try {
        bwgf::compiler::Compiler compiler;
        auto mod = compiler.compile(ss.str());
        auto bytecode = mod.serialize();

        std::ofstream out(argv[2], std::ios::binary);
        out.write(reinterpret_cast<const char*>(bytecode.data()),
                  static_cast<std::streamsize>(bytecode.size()));

        std::cout << "[bwgslc] Compiled " << argv[1] << " -> " << argv[2]
                  << " (" << bytecode.size() << " bytes, "
                  << mod.structs.size() << " structs, "
                  << mod.functions.size() << " functions)\n";
    } catch (const std::exception& ex) {
        std::cerr << ex.what() << "\n";
        return 1;
    }

    return 0;
}
