#include "bwgf/bwgsl_compiler.hpp"
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

// bwgslc: compiles .bwgsl source to .bwgir bytecode.
int main(int argc, char** argv) {
    bool dump = false;
    std::vector<std::string> paths;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dump") dump = true;
        else if (arg.size() > 1 && arg[0] == '-') paths.clear(), i = argc; // unknown option: show usage
        else paths.push_back(arg);
    }
    if (paths.empty() || paths.size() > 2 || (paths.size() == 1 && !dump)) {
        std::cerr << "Usage: bwgslc [--dump] <input.bwgsl> <output.bwgir>\n"
                     "       bwgslc --dump <input.bwgsl | input.bwgir>\n\n"
                     "  --dump  print the bytecode as text\n";
        return 2;
    }

    try {
        std::ifstream in(paths[0], std::ios::binary);
        if (!in) throw std::runtime_error("Failed to open " + paths[0]);
        const std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

        bwgf::ir::Module mod;
        if (source.starts_with("BWGI")) {
            const std::vector<uint8_t> bytes(source.begin(), source.end());
            mod = bwgf::ir::Module::deserialize(bytes);
        } else {
            mod = bwgf::compiler::Compiler().compile(source);
        }
        if (dump) std::cout << bwgf::ir::disassemble(mod);
        if (paths.size() == 2) {
            const auto bytecode = mod.serialize();
            std::ofstream out(paths[1], std::ios::binary);
            out.write(reinterpret_cast<const char*>(bytecode.data()), static_cast<std::streamsize>(bytecode.size()));
            out.close();
            if (!out) throw std::runtime_error("Failed to write " + paths[1]);
            std::cout << "[bwgslc] Compiled " << paths[0] << " -> " << paths[1] << " (" << bytecode.size() << " bytes, "
                      << mod.structs.size() << " structs, " << mod.functions.size() << " functions)\n";
        }
    } catch (const std::exception& ex) {
        std::cerr << paths[0] << ": " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
