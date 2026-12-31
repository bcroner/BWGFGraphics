#pragma once
#include "bwgf_ddg_manifold.hpp"
#include "bwgf_ir.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace bwgf::vm {

// Executes clean-slate 32-bit BWGF-IR RISC graphics programs over a BwgfManifold.
// Throws std::out_of_range when a program addresses a register triple, vertex, edge or
// memory word that does not exist.
class BwgfRiscGraphicsVM {
public:
    explicit BwgfRiscGraphicsVM(size_t memory_words = 0) : memory_(memory_words, 0.0f) {}

    void set_reg(uint8_t idx, float val) noexcept { regs_[idx] = val; }
    void set_vec3(uint8_t idx, Vec3f v) { store3(idx, v); }
    [[nodiscard]] float get_reg(uint8_t idx) const noexcept { return regs_[idx]; }
    [[nodiscard]] Vec3f get_vec3(uint8_t idx) const { return load3(idx); }
    [[nodiscard]] std::vector<float>& memory() noexcept { return memory_; }

    // Returns the number of instructions retired.
    uint64_t execute(const std::vector<ir::Instruction32>& program, const BwgfManifold& manifold) {
        uint64_t retired = 0;
        for (const auto& inst : program) {
            retired++;
            float& dst = regs_[inst.dst()];
            const float a = regs_[inst.src1()];
            const float b = regs_[inst.src2()];
            switch (inst.opcode()) {
                case ir::Opcode::NOP: break;
                case ir::Opcode::VADD_F32: dst = a + b; break;
                case ir::Opcode::VFMADD_F32: dst = a * b + dst; break;
                case ir::Opcode::VDOT3_F32: dst = dot(load3(inst.src1()), load3(inst.src2())); break;
                case ir::Opcode::VNORM_F32: {
                    const Vec3f v = load3(inst.src1());
                    const float len = length(v);
                    store3(inst.dst(), len > 0.0f ? v * (1.0f / len) : Vec3f{});
                    break;
                }
                case ir::Opcode::DDG_COTAN: dst = cotan_weight(manifold, element(a, manifold.vertices.size()), element(b, manifold.vertices.size())); break;
                case ir::Opcode::DDG_LAPLACE: store3(inst.dst(), laplacian(manifold, element(a, manifold.vertices.size()))); break;
                case ir::Opcode::DDG_CURV: dst = manifold.mean_curvature[element(a, manifold.mean_curvature.size())]; break;
                case ir::Opcode::RAY_TRACE: dst = closest_hit(manifold, load3(inst.src1()), load3(inst.src2())); break;
                case ir::Opcode::RAY_DIFF:
                    // Ray differential spread: a base footprint that widens with distance and curvature
                    dst = 0.01f + a * (0.02f + 0.5f * b);
                    break;
                case ir::Opcode::WOS_STEP: dst = surface_distance(manifold, load3(inst.src1())); break;
                case ir::Opcode::LD_BINDLESS: dst = memory_[element(a + b, memory_.size())]; break;
                case ir::Opcode::ST_BINDLESS: memory_[element(a + b, memory_.size())] = dst; break;
                case ir::Opcode::RET: return retired;
                default: throw std::runtime_error("BWGF-IR: unknown opcode");
            }
        }
        return retired;
    }

private:
    std::array<float, 256> regs_{};
    std::vector<float> memory_;

    [[nodiscard]] Vec3f load3(uint8_t base) const {
        if (base > 253) throw std::out_of_range("BWGF-IR: a vec3 does not fit above r253");
        return {regs_[base], regs_[base + 1u], regs_[base + 2u]};
    }
    void store3(uint8_t base, Vec3f v) {
        if (base > 253) throw std::out_of_range("BWGF-IR: a vec3 does not fit above r253");
        regs_[base] = v.x;
        regs_[base + 1u] = v.y;
        regs_[base + 2u] = v.z;
    }

    static uint32_t element(float index, size_t count) {
        if (!(index >= 0.0f) || index >= static_cast<float>(count)) throw std::out_of_range("BWGF-IR: index is out of range");
        return static_cast<uint32_t>(index);
    }

    static float cotan_weight(const BwgfManifold& m, uint32_t u, uint32_t v) {
        for (const auto& e : m.cotan_edges) {
            if ((e.v0 == u && e.v1 == v) || (e.v0 == v && e.v1 == u)) return e.weight;
        }
        throw std::out_of_range("BWGF-IR: no edge joins those vertices");
    }

    static Vec3f laplacian(const BwgfManifold& m, uint32_t v) {
        Vec3f sum{};
        for (const auto& e : m.cotan_edges) {
            if (e.v0 == v) sum = sum + (m.vertices[e.v1] - m.vertices[v]) * e.weight;
            else if (e.v1 == v) sum = sum + (m.vertices[e.v0] - m.vertices[v]) * e.weight;
        }
        return sum;
    }

    // Moller-Trumbore over every face; -1 for a miss.
    static float closest_hit(const BwgfManifold& m, Vec3f origin, Vec3f dir) {
        float best = std::numeric_limits<float>::infinity();
        for (const auto& f : m.faces) {
            const Vec3f p0 = m.vertices[f[0]];
            const Vec3f e1 = m.vertices[f[1]] - p0, e2 = m.vertices[f[2]] - p0;
            const Vec3f h = cross(dir, e2);
            const float det = dot(e1, h);
            if (det == 0.0f) continue;
            const Vec3f s = origin - p0;
            const float u = dot(s, h) / det;
            const Vec3f q = cross(s, e1);
            const float v = dot(dir, q) / det;
            const float t = dot(e2, q) / det;
            if (u >= 0.0f && v >= 0.0f && u + v <= 1.0f && t > 1e-5f) best = std::min(best, t);
        }
        return std::isinf(best) ? -1.0f : best;
    }

    // Distance to the closest point of a triangle, by Voronoi region.
    static float triangle_distance(Vec3f p, Vec3f a, Vec3f b, Vec3f c) {
        const Vec3f ab = b - a, ac = c - a, ap = p - a;
        const float d1 = dot(ab, ap), d2 = dot(ac, ap);
        if (d1 <= 0.0f && d2 <= 0.0f) return length(ap);
        const Vec3f bp = p - b;
        const float d3 = dot(ab, bp), d4 = dot(ac, bp);
        if (d3 >= 0.0f && d4 <= d3) return length(bp);
        const float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) return length(ap - ab * (d1 / (d1 - d3)));
        const Vec3f cp = p - c;
        const float d5 = dot(ab, cp), d6 = dot(ac, cp);
        if (d6 >= 0.0f && d5 <= d6) return length(cp);
        const float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) return length(ap - ac * (d2 / (d2 - d6)));
        const float va = d3 * d6 - d5 * d4;
        if (va <= 0.0f && d4 >= d3 && d5 >= d6) {
            return length(bp - (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))));
        }
        const float sum = va + vb + vc;
        return length(ap - ab * (vb / sum) - ac * (vc / sum));
    }

    // Walk-on-Spheres step: the largest sphere around q that does not cross the surface.
    static float surface_distance(const BwgfManifold& m, Vec3f q) {
        if (m.faces.empty()) return 0.0f;
        float best = std::numeric_limits<float>::infinity();
        for (const auto& f : m.faces) {
            best = std::min(best, triangle_distance(q, m.vertices[f[0]], m.vertices[f[1]], m.vertices[f[2]]));
        }
        return best;
    }
};

} // namespace bwgf::vm
