#include "bwgf/bwgf_gpu_codegen.hpp"
#include "bwgf/bwgsl_compiler.hpp"
#include <cstdio>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

namespace {

struct Arguments {
    bool dump{false};
    bool gpu{false};
    std::string entry;
    bwgf::gpu_codegen::Options options;
    std::vector<std::string> paths;
};

// "3=0x24100": buffer slot 3 at scratchpad word 0x24100
void add_buffer(Arguments& args, const std::string& text) {
    const size_t eq = text.find('=');
    if (eq == std::string::npos) throw std::invalid_argument("--buffer needs slot=address");
    args.options.buffers[static_cast<uint32_t>(std::stoul(text.substr(0, eq), nullptr, 0))] =
        static_cast<uint32_t>(std::stoul(text.substr(eq + 1), nullptr, 0));
}

bool parse(int argc, char** argv, Arguments& args) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--dump") args.dump = true;
        else if (arg == "--target=bwgfgpu") args.gpu = true;
        else if (arg.starts_with("--entry=")) args.entry = arg.substr(8);
        else if (arg.starts_with("--buffer=")) {
            try {
                add_buffer(args, arg.substr(9));
            } catch (const std::exception&) {
                return false;
            }
        } else if (arg.starts_with("-")) return false;
        else args.paths.push_back(arg);
    }
    return args.paths.size() == 2 || (args.paths.size() == 1 && args.dump);
}

const bwgf::ir::FunctionIR& choose_entry(const bwgf::ir::Module& mod, const std::string& name) {
    if (name.empty() && mod.functions.size() == 1) return mod.functions[0];
    for (const auto& fn : mod.functions) if (fn.name == name) return fn;
    throw std::runtime_error(name.empty() ? "has " + std::to_string(mod.functions.size()) + " entry points; choose one with --entry=name"
                                          : "has no entry point '" + name + "'");
}

void write_file(const std::string& path, const void* data, size_t size) {
    std::ofstream out(path, std::ios::binary);
    out.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
    out.close();
    if (!out) throw std::runtime_error("Failed to write " + path);
}

} // namespace

// bwgslc: compiles .bwgsl source to .bwgir bytecode, or to BWGFGPU machine code.
int main(int argc, char** argv) {
    Arguments args;
    if (!parse(argc, argv, args)) {
        std::cerr << "Usage: bwgslc [options] <input.bwgsl | input.bwgir> [output]\n\n"
                     "  --dump                print the result as text; the output file is then optional\n"
                     "  --target=bwgfgpu      write BWGFGPU instructions (64-bit words) instead of bytecode\n"
                     "  --entry=name          the entry point to compile for the GPU, if there are several\n"
                     "  --buffer=slot=word    where a buffer slot lives in the GPU's scratchpad; repeatable\n";
        return 2;
    }

    const std::string& input = args.paths[0];
    try {
        std::ifstream in(input, std::ios::binary);
        if (!in) throw std::runtime_error("Failed to open " + input);
        const std::string source((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

        bwgf::ir::Module mod;
        if (source.starts_with("BWGI")) {
            const std::vector<uint8_t> bytes(source.begin(), source.end());
            mod = bwgf::ir::Module::deserialize(bytes);
        } else {
            mod = bwgf::compiler::Compiler().compile(source);
        }

        if (args.gpu) {
            const auto program = bwgf::gpu_codegen::compile(choose_entry(mod, args.entry), args.options);
            if (args.dump) {
                for (size_t i = 0; i < program.code.size(); ++i) {
                    std::printf("%4zu  %016llX\n", i, static_cast<unsigned long long>(program.code[i]));
                }
            }
            if (args.paths.size() == 2) {
                write_file(args.paths[1], program.code.data(), program.code.size() * 8);
                std::cout << "[bwgslc] Compiled " << input << " -> " << args.paths[1] << " (" << program.code.size()
                          << " BWGFGPU instructions, " << program.registers << " registers)\n";
            }
            return 0;
        }

        if (args.dump) std::cout << bwgf::ir::disassemble(mod);
        if (args.paths.size() == 2) {
            const auto bytecode = mod.serialize();
            write_file(args.paths[1], bytecode.data(), bytecode.size());
            std::cout << "[bwgslc] Compiled " << input << " -> " << args.paths[1] << " (" << bytecode.size() << " bytes, "
                      << mod.structs.size() << " structs, " << mod.functions.size() << " functions)\n";
        }
    } catch (const std::exception& ex) {
        std::cerr << input << ": " << ex.what() << "\n";
        return 1;
    }
    return 0;
}
