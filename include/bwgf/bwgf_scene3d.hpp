#include <string>
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <span>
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
};

// -----------------------------------------------------------------------------
// Half-Edge Mesh with Discrete Differential Geometry (DDG) Operators
// -----------------------------------------------------------------------------
struct HalfEdge {
    uint32_t vertex{0};     // Target vertex index
    uint32_t next{0};       // Next half-edge around face
    uint32_t twin{UINT32_MAX}; // Opposite half-edge
    uint32_t face{0};       // Incident triangle face
};

struct VertexDDG {
    Vec3 position;
    Vec3 normal;
    Vec2 uv;
    Vec3 mean_curvature_normal; // H * n via cotangent Laplacian
    float gaussian_curvature{0.0f}; // Angle defect K = 2*pi - sum(theta_i)
};

class HalfEdgeMesh {
public:
    std::vector<VertexDDG> vertices;
    std::vector<uint32_t> indices;
    std::vector<HalfEdge> halfedges;

    // Builds half-edge topology, vertex normals, and discrete H & K curvatures
    void build_from_triangles(std::span<const Vec3> positions,
                              std::span<const Vec2> uvs,
                              std::span<const uint32_t> tri_indices);

    // Procedural geodesic icosahedron / displaced sphere for instant DDG & RT testing
    static HalfEdgeMesh create_displaced_icosphere(uint32_t subdivisions = 2, float ripple = 0.18f);

    // Load Wavefront .obj or BriansDB .bdb (BDB1) mesh from disk
    static HalfEdgeMesh load_obj(const std::string& filepath);
    static HalfEdgeMesh load_bdb(const std::string& filepath);
};

// -----------------------------------------------------------------------------
// 3D Bounding Volume Hierarchy (BVH) for Hardware Ray-Tracing Emulation
// -----------------------------------------------------------------------------
struct RayHit {
    bool hit{false};
    float t{1e30f};
    uint32_t prim_id{0};
    float u{0.0f};
    float v{0.0f};
    Vec3 position;
    Vec3 normal;
    Vec3 mean_curvature;
    float gaussian_curvature{0.0f};
};

class BVH {
public:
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

    uint32_t build_recursive(uint32_t start, uint32_t end);
};

} // namespace bwgf::scene
