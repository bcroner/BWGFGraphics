#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace bwgf::scene {

struct Vec3 {
    float x{0.0f}, y{0.0f}, z{0.0f};

    Vec3 operator+(const Vec3& o) const noexcept { return {x + o.x, y + o.y, z + o.z}; }
    Vec3 operator-(const Vec3& o) const noexcept { return {x - o.x, y - o.y, z - o.z}; }
    Vec3 operator*(float s) const noexcept { return {x * s, y * s, z * s}; }
    Vec3 operator/(float s) const noexcept { return {x / s, y / s, z / s}; }
};

inline float dot(const Vec3& a, const Vec3& b) noexcept {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

inline Vec3 cross(const Vec3& a, const Vec3& b) noexcept {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

inline float length(const Vec3& v) noexcept {
    return std::sqrt(dot(v, v));
}

inline Vec3 normalize(const Vec3& v) noexcept {
    float len = length(v);
    return len > 1e-8f ? v / len : Vec3{0.0f, 1.0f, 0.0f};
}

struct Vec2 {
    float x{0.0f}, y{0.0f};
};

// Column-major 4x4 matrix: m[column][row].
struct Mat4 {
    float m[4][4]{};
};

// -----------------------------------------------------------------------------
// Perspective Camera
// -----------------------------------------------------------------------------
struct Camera {
    Vec3 position{0.0f, 0.4f, 2.6f};
    Vec3 target{0.0f, 0.0f, 0.0f};
    Vec3 up{0.0f, 1.0f, 0.0f};
    float fov_y_deg{45.0f};
    float near_plane{0.1f};
    float far_plane{100.0f};

    struct Ray {
        Vec3 origin;
        Vec3 direction;
    };

    Ray generate_ray(float u, float v, float aspect) const noexcept;
    bool project_to_screen(const Vec3& world_pos, uint32_t width, uint32_t height,
                           float& out_x, float& out_y, float& out_depth) const noexcept;

    // World to clip space. Visible depth runs from 0 at the near plane to 1 at the far plane.
    Mat4 view_projection(float aspect) const noexcept;
};

// -----------------------------------------------------------------------------
// Half-Edge Mesh with Discrete Differential Geometry (DDG) Operators
// -----------------------------------------------------------------------------
struct HalfEdge {
    uint32_t vertex{0};     // Target vertex index
    uint32_t next{0};       // Next half-edge around face
    uint32_t twin{UINT32_MAX}; // Opposite half-edge, or UINT32_MAX on a boundary
    uint32_t face{0};       // Incident triangle face
};

struct VertexDDG {
    Vec3 position;
    Vec3 normal;
    Vec2 uv;

    // Integrated over the vertex's dual cell, so they sum to surface totals:
    Vec3 mean_curvature_normal; // integral of H * n, from the cotangent Laplacian
    float gaussian_curvature{0.0f}; // angle defect: 2*pi - sum(theta_i), or pi - sum on a boundary

    float dual_area{0.0f};      // mixed Voronoi dual cell area
    bool boundary{false};
    uint8_t atomic_number{0};   // from BDB1 archives that carry them, otherwise 0

    // Pointwise curvature, which does not depend on how finely the mesh is divided.
    Vec3 mean_curvature_vector() const noexcept {
        return dual_area > 0.0f ? mean_curvature_normal / dual_area : Vec3{};
    }
    float gaussian_curvature_density() const noexcept {
        return dual_area > 0.0f ? gaussian_curvature / dual_area : 0.0f;
    }
};

class HalfEdgeMesh {
public:
    std::vector<VertexDDG> vertices;
    std::vector<uint32_t> indices;
    std::vector<HalfEdge> halfedges;        // halfedges[3 * f + k] runs from corner k of face f to corner k + 1
    std::vector<uint32_t> vertex_halfedge;  // one half-edge leaving each vertex, or UINT32_MAX

    // Builds half-edge topology, vertex normals, and discrete H & K curvatures.
    // Vertices at exactly the same position (split for texture seams) count as one point of
    // the surface. Throws std::invalid_argument on out-of-range indices.
    void build_from_triangles(std::span<const Vec3> positions,
                              std::span<const Vec2> uvs,
                              std::span<const uint32_t> tri_indices);

    // Procedural geodesic icosahedron / displaced sphere for instant DDG & RT testing
    static HalfEdgeMesh create_displaced_icosphere(uint32_t subdivisions = 2, float ripple = 0.18f);

    // Cotangent weight of the edge a half-edge lies on: (cot(alpha) + cot(beta)) / 2.
    float cotan_weight(uint32_t halfedge) const noexcept;

    // Load a mesh from disk. All of these throw std::runtime_error when the file cannot be
    // read as a mesh. load() chooses by extension.
    static HalfEdgeMesh load(const std::string& filepath);
    static HalfEdgeMesh load_obj(const std::string& filepath);

    // Reads every BDB1 mesh layout in use (see BWGSL_SPEC.md, section 9). fit_to_view centers
    // and scales DDG manifolds (stream type 0x0044) to 0.75 units; pass false for file coordinates.
    static HalfEdgeMesh load_bdb(const std::string& filepath, bool fit_to_view = true);
    static HalfEdgeMesh from_bdb_bytes(std::span<const uint8_t> bytes, bool fit_to_view = true);

    // Writes the 0x0044 DDG manifold layout BDECAD, BriansAssetGenerator and BriansGameEngine
    // share. Texture coordinates are not part of that layout.
    std::vector<uint8_t> to_bdb_bytes() const;
    void save_bdb(const std::string& filepath) const;
};

// -----------------------------------------------------------------------------
// 3D Bounding Volume Hierarchy (BVH) for Hardware Ray-Tracing Emulation
// -----------------------------------------------------------------------------
struct RayHit {
    bool hit{false};
    float t{1e30f};
    uint32_t prim_id{0};
    float u{0.0f}; // barycentric weight of corner 1
    float v{0.0f}; // barycentric weight of corner 2
    Vec3 position;
    Vec3 normal;         // interpolated vertex normal
    Vec3 mean_curvature; // pointwise
    float gaussian_curvature{0.0f}; // pointwise
    Vec2 uv;             // interpolated texture coordinate
    Vec3 face_normal;    // geometric normal
};

class BVH {
public:
    // Keeps a pointer to the mesh, which must outlive the BVH and not move.
    void build(const HalfEdgeMesh& mesh);
    RayHit trace(const Vec3& origin, const Vec3& dir, float t_min = 1e-4f, float t_max = 1e30f) const;

private:
    struct AABB {
        Vec3 min{1e30f, 1e30f, 1e30f};
        Vec3 max{-1e30f, -1e30f, -1e30f};
        void expand(const Vec3& p) noexcept;
        void expand(const AABB& b) noexcept;
        bool intersect(const Vec3& orig, const Vec3& inv_dir, float t_min, float t_max) const noexcept;
    };

    struct Node {
        AABB bounds;
        uint32_t left_first{0};
        uint32_t right_child{0};
        uint32_t count{0}; // >0 means leaf node
    };

    const HalfEdgeMesh* mesh_{nullptr};
    std::vector<uint32_t> tri_indices_;
    std::vector<Node> nodes_;

    uint32_t build_recursive(uint32_t start, uint32_t end, uint32_t depth);
};

} // namespace bwgf::scene
