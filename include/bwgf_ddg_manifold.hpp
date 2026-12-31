#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

namespace bwgf {

struct Vec3f {
    float x = 0.0f, y = 0.0f, z = 0.0f;
    Vec3f operator+(const Vec3f& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    Vec3f operator-(const Vec3f& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    Vec3f operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
};

inline float dot(Vec3f a, Vec3f b) noexcept { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline Vec3f cross(Vec3f a, Vec3f b) noexcept {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline float length(Vec3f v) noexcept { return std::sqrt(dot(v, v)); }

struct CotanEdgeWeight {
    uint32_t v0;
    uint32_t v1;
    float    weight; // 0.5 * (cot(alpha) + cot(beta))
};

// Discrete Differential Geometry (DEC) Manifold Representation
struct BwgfManifold {
    std::vector<Vec3f>                   vertices;
    std::vector<std::array<uint32_t, 3>> faces;
    std::vector<float>                   dual_vertex_areas; // Hodge star_0
    std::vector<CotanEdgeWeight>         cotan_edges;       // Hodge star_1
    std::vector<float>                   mean_curvature;    // ||L * X|| / (2 * A_i)

    static float cotan_angle(Vec3f a, Vec3f b) noexcept {
        float c = dot(a, b);
        float s = length(cross(a, b));
        return (s > 1e-6f) ? (c / s) : 0.0f;
    }

    static BwgfManifold from_triangle_mesh(
        std::vector<Vec3f> verts,
        std::vector<std::array<uint32_t, 3>> tris)
    {
        BwgfManifold m;
        m.vertices = std::move(verts);
        m.faces    = std::move(tris);
        const size_t nv = m.vertices.size();
        m.dual_vertex_areas.assign(nv, 0.0f);
        m.mean_curvature.assign(nv, 0.0f);

        std::unordered_map<uint64_t, float> edge_weights;
        auto edge_key = [](uint32_t a, uint32_t b) -> uint64_t {
            if (a > b) std::swap(a, b);
            return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
        };

        for (const auto& f : m.faces) {
            if (f[0] >= nv || f[1] >= nv || f[2] >= nv) throw std::invalid_argument("Face index is past the last vertex");
            Vec3f p0 = m.vertices[f[0]];
            Vec3f p1 = m.vertices[f[1]];
            Vec3f p2 = m.vertices[f[2]];
            float area = 0.5f * length(cross(p1 - p0, p2 - p0));
            for (int k = 0; k < 3; ++k) m.dual_vertex_areas[f[k]] += area / 3.0f;

            float c0 = cotan_angle(p1 - p0, p2 - p0);
            float c1 = cotan_angle(p2 - p1, p0 - p1);
            float c2 = cotan_angle(p0 - p2, p1 - p2);

            edge_weights[edge_key(f[1], f[2])] += 0.5f * c0;
            edge_weights[edge_key(f[2], f[0])] += 0.5f * c1;
            edge_weights[edge_key(f[0], f[1])] += 0.5f * c2;
        }

        m.cotan_edges.reserve(edge_weights.size());
        for (const auto& [k, w] : edge_weights) {
            m.cotan_edges.push_back({static_cast<uint32_t>(k >> 32), static_cast<uint32_t>(k & 0xFFFFFFFFu), w});
        }
        // Hash order differs between standard libraries; sorting makes files and results reproducible.
        std::sort(m.cotan_edges.begin(), m.cotan_edges.end(), [](const auto& a, const auto& b) {
            return a.v0 != b.v0 ? a.v0 < b.v0 : a.v1 < b.v1;
        });
        std::vector<Vec3f> laplacian_x(nv, Vec3f{});
        for (const auto& e : m.cotan_edges) {
            Vec3f diff = m.vertices[e.v1] - m.vertices[e.v0];
            laplacian_x[e.v0] = laplacian_x[e.v0] + (diff * e.weight);
            laplacian_x[e.v1] = laplacian_x[e.v1] - (diff * e.weight);
        }

        for (size_t i = 0; i < nv; ++i) {
            float a = std::max(1e-6f, m.dual_vertex_areas[i]);
            m.mean_curvature[i] = length(laplacian_x[i]) / (2.0f * a);
        }
        return m;
    }
};

} // namespace bwgf
