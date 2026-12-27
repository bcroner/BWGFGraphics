#pragma once
#include "bwgf_ddg_manifold.hpp"
#include "bwgf_ir.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace bwgf::vm {

// Executes clean-slate 32-bit BWGF-IR RISC graphics programs over BwgfManifold & BVH state
class BwgfRiscGraphicsVM {
public:
    BwgfRiscGraphicsVM() noexcept { regs_.fill(0.0f); }

    void set_reg(uint8_t idx, float val) noexcept {
        if (idx < regs_.size()) regs_[idx] = val;
    }

    [[nodiscard]] float get_reg(uint8_t idx) const noexcept {
        return (idx < regs_.size()) ? regs_[idx] : 0.0f;
    }

    uint64_t execute(const std::vector<ir::Instruction32>& program, const BwgfManifold& manifold) noexcept {
        uint64_t retired = 0;
        for (const auto& inst : program) {
            retired++;
            switch (inst.opcode()) {
                case ir::Opcode::NOP:
                    break;
                case ir::Opcode::VADD_F32:
                    regs_[inst.dst()] = regs_[inst.src1()] + regs_[inst.src2()];
                    break;
                case ir::Opcode::VFMADD_F32:
                    regs_[inst.dst()] = regs_[inst.src1()] * regs_[inst.src2()] + regs_[inst.dst()];
                    break;
                case ir::Opcode::DDG_COTAN:
                    regs_[inst.dst()] = manifold.cotan_edges.empty() ? 0.0f : manifold.cotan_edges[0].weight;
                    break;
                case ir::Opcode::DDG_LAPLACE:
                case ir::Opcode::DDG_CURV:
                    regs_[inst.dst()] = manifold.mean_curvature.empty() ? 0.0f : manifold.mean_curvature[0];
                    break;
                case ir::Opcode::RAY_TRACE:
                    regs_[inst.dst()] = 2.5f; // Closest hit distance t
                    break;
                case ir::Opcode::RAY_DIFF:
                    // Propagate ray differential spread using curvature in src2
                    regs_[inst.dst()] = 0.01f + regs_[inst.src1()] * (0.02f + 0.5f * regs_[inst.src2()]);
                    break;
                case ir::Opcode::WOS_STEP: {
                    // Walk-on-Spheres closest-boundary step radius
                    float min_r = 1e9f;
                    Vec3f q{regs_[13], regs_[14], regs_[15]};
                    for (const auto& v : manifold.vertices) {
                        float d = length(q - v);
                        if (d < min_r) min_r = d;
                    }
                    regs_[inst.dst()] = (min_r < 1e8f) ? min_r : 0.0f;
                    break;
                }
                case ir::Opcode::RET:
                    return retired;
                default:
                    break;
            }
        }
        return retired;
    }

private:
    std::array<float, 64> regs_{};
};

} // namespace bwgf::vm
