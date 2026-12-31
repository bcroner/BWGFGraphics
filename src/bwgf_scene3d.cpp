#include "bwgf/bwgf_scene3d.hpp"
#include <algorithm>
#include <bit>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <numbers>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace bwgf::scene {

namespace {

constexpr float kPi = std::numbers::pi_v<float>;

struct CameraBasis {
    Vec3 forward, right, up;
};

CameraBasis camera_basis(const Camera& cam) noexcept {
    CameraBasis b;
    b.forward = normalize(cam.target - cam.position);
    Vec3 side = cross(b.forward, cam.up);
    if (length(side) < 1e-6f) { // looking straight along the up vector
        side = cross(b.forward, std::abs(b.forward.x) < 0.9f ? Vec3{1.0f, 0.0f, 0.0f} : Vec3{0.0f, 0.0f, 1.0f});
    }
    b.right = normalize(side);
    b.up = cross(b.right, b.forward);
    return b;
}

float half_height(const Camera& cam) noexcept { return std::tan(cam.fov_y_deg * kPi / 360.0f); }

struct PositionKey {
    uint32_t x, y, z;
    bool operator==(const PositionKey&) const = default;
};
struct PositionHash {
    size_t operator()(const PositionKey& k) const noexcept {
        uint64_t h = k.x * 0x9E3779B97F4A7C15ull;
        h = (h ^ (h >> 32) ^ k.y) * 0xBF58476D1CE4E5B9ull;
        h = (h ^ (h >> 32) ^ k.z) * 0x94D049BB133111EBull;
        return static_cast<size_t>(h ^ (h >> 31));
    }
};
PositionKey position_key(const Vec3& p) noexcept {
    auto bits = [](float f) { return std::bit_cast<uint32_t>(f == 0.0f ? 0.0f : f); }; // -0 equals +0
    return {bits(p.x), bits(p.y), bits(p.z)};
}

float cotangent(const Vec3& a, const Vec3& b) noexcept {
    const float s = length(cross(a, b));
    return s > 0.0f ? dot(a, b) / s : 0.0f;
}

} // namespace

Camera::Ray Camera::generate_ray(float u, float v, float aspect) const noexcept {
    const CameraBasis b = camera_basis(*this);
    const float half_h = half_height(*this);
    const float x = (2.0f * u - 1.0f) * half_h * aspect;
    const float y = (1.0f - 2.0f * v) * half_h;
    return {position, normalize(b.forward + b.right * x + b.up * y)};
}

Mat4 Camera::view_projection(float aspect) const noexcept {
    const CameraBasis b = camera_basis(*this);
    const float half_h = half_height(*this);
    const float sx = 1.0f / (half_h * aspect);
    const float sy = 1.0f / half_h;
    const float sz = far_plane / (far_plane - near_plane);

    // Each row dots a world position with a scaled camera axis.
    const Vec3 rows[4] = {b.right * sx, b.up * sy, b.forward * sz, b.forward};
    Mat4 out;
    for (int r = 0; r < 4; ++r) {
        out.m[0][r] = rows[r].x;
        out.m[1][r] = rows[r].y;
        out.m[2][r] = rows[r].z;
        out.m[3][r] = -dot(rows[r], position);
    }
    out.m[3][2] -= sz * near_plane;
    return out;
}

bool Camera::project_to_screen(const Vec3& world_pos, uint32_t width, uint32_t height,
                               float& out_x, float& out_y, float& out_depth) const noexcept {
    const CameraBasis b = camera_basis(*this);
    const Vec3 rel = world_pos - position;
    const float z = dot(rel, b.forward);
    if (z <= near_plane || z >= far_plane) return false;

    const float aspect = static_cast<float>(width) / static_cast<float>(height);
    const float half_h = half_height(*this);
    const float ndc_x = dot(rel, b.right) / (z * half_h * aspect);
    const float ndc_y = dot(rel, b.up) / (z * half_h);
    out_x = (ndc_x * 0.5f + 0.5f) * static_cast<float>(width);
    out_y = (0.5f - ndc_y * 0.5f) * static_cast<float>(height);
    out_depth = z;
    return true;
}

void HalfEdgeMesh::build_from_triangles(std::span<const Vec3> positions,
                                        std::span<const Vec2> uvs,
                                        std::span<const uint32_t> tri_indices) {
    if (tri_indices.size() % 3 != 0) throw std::invalid_argument("Triangle index count is not a multiple of three");
    if (positions.size() >= UINT32_MAX || tri_indices.size() >= UINT32_MAX) throw std::invalid_argument("Mesh is too large");
    for (uint32_t i : tri_indices) {
        if (i >= positions.size()) throw std::invalid_argument("Triangle index is past the last vertex");
    }

    vertices.assign(positions.size(), {});
    for (size_t i = 0; i < positions.size(); ++i) {
        vertices[i].position = positions[i];
        vertices[i].uv = (i < uvs.size()) ? uvs[i] : Vec2{0.0f, 0.0f};
    }
    indices.assign(tri_indices.begin(), tri_indices.end());
    halfedges.assign(indices.size(), {});
    vertex_halfedge.assign(vertices.size(), UINT32_MAX);

    // Vertices split along a texture seam are still one point of the surface.
    std::vector<uint32_t> point(vertices.size());
    {
        std::unordered_map<PositionKey, uint32_t, PositionHash> first;
        first.reserve(vertices.size());
        for (uint32_t i = 0; i < vertices.size(); ++i) {
            point[i] = first.try_emplace(position_key(vertices[i].position), i).first->second;
        }
    }

    struct PointData {
        double nx{0}, ny{0}, nz{0};
        double hx{0}, hy{0}, hz{0};
        double angle{0}, area{0};
        bool boundary{false};
    };
    std::vector<PointData> data(vertices.size());

    // Directed edges. More than one half-edge on a directed edge means the mesh is
    // non-manifold there, and those half-edges get no twin.
    struct EdgeSlot {
        uint32_t halfedge;
        uint32_t uses;
    };
    std::unordered_map<uint64_t, EdgeSlot> edges;
    edges.reserve(halfedges.size());
    auto edge_key = [](uint32_t a, uint32_t b) { return (static_cast<uint64_t>(a) << 32) | b; };

    const uint32_t face_count = static_cast<uint32_t>(indices.size() / 3);
    for (uint32_t f = 0; f < face_count; ++f) {
        const uint32_t* tri = &indices[f * 3];
        for (uint32_t k = 0; k < 3; ++k) {
            const uint32_t he = f * 3 + k;
            const uint32_t to = tri[(k + 1) % 3];
            halfedges[he] = {to, f * 3 + (k + 1) % 3, UINT32_MAX, f};
            if (vertex_halfedge[tri[k]] == UINT32_MAX) vertex_halfedge[tri[k]] = he;
            const auto [it, fresh] = edges.try_emplace(edge_key(point[tri[k]], point[to]), EdgeSlot{he, 0});
            it->second.uses++;
        }

        const Vec3 p[3] = {vertices[tri[0]].position, vertices[tri[1]].position, vertices[tri[2]].position};
        const Vec3 fn = cross(p[1] - p[0], p[2] - p[0]);
        const float area = 0.5f * length(fn);
        if (!(area > 0.0f)) continue; // degenerate: no normal, no angles worth summing

        float cot[3];
        int obtuse = -1;
        for (int k = 0; k < 3; ++k) {
            cot[k] = cotangent(p[(k + 1) % 3] - p[k], p[(k + 2) % 3] - p[k]);
            if (cot[k] < 0.0f) obtuse = k;
        }

        for (int k = 0; k < 3; ++k) {
            const Vec3 a = p[(k + 1) % 3] - p[k];
            const Vec3 b = p[(k + 2) % 3] - p[k];
            PointData& d = data[point[tri[k]]];
            d.nx += fn.x;
            d.ny += fn.y;
            d.nz += fn.z;
            // Mixed Voronoi area (Meyer et al. 2003). An equal three-way split would be simpler,
            // but skews pointwise curvature by 15% at vertices without six neighbors.
            d.area += obtuse < 0 ? (dot(a, a) * cot[(k + 2) % 3] + dot(b, b) * cot[(k + 1) % 3]) / 8.0
                                 : area / (obtuse == k ? 2.0 : 4.0);
            d.angle += std::atan2(length(cross(a, b)), dot(a, b));

            // The angle at corner k weighs the opposite edge. Each half of the integrated
            // mean curvature normal is cot * (p_i - p_j) / 4.
            const Vec3 edge = (p[(k + 1) % 3] - p[(k + 2) % 3]) * (0.25f * cot[k]);
            PointData& d1 = data[point[tri[(k + 1) % 3]]];
            PointData& d2 = data[point[tri[(k + 2) % 3]]];
            d1.hx += edge.x;
            d1.hy += edge.y;
            d1.hz += edge.z;
            d2.hx -= edge.x;
            d2.hy -= edge.y;
            d2.hz -= edge.z;
        }
    }

    for (uint32_t he = 0; he < halfedges.size(); ++he) {
        const uint32_t from = point[indices[he]];
        const uint32_t to = point[halfedges[he].vertex];
        const auto forward = edges.find(edge_key(from, to));
        const auto back = edges.find(edge_key(to, from));
        if (back != edges.end() && back->second.uses == 1 && forward->second.uses == 1) {
            halfedges[he].twin = back->second.halfedge;
        } else {
            data[from].boundary = data[to].boundary = true;
        }
    }

    for (uint32_t i = 0; i < vertices.size(); ++i) {
        const PointData& d = data[point[i]];
        VertexDDG& v = vertices[i];
        v.normal = {0.0f, 1.0f, 0.0f};
        const double len = std::sqrt(d.nx * d.nx + d.ny * d.ny + d.nz * d.nz);
        if (len > 0.0) {
            v.normal = {static_cast<float>(d.nx / len), static_cast<float>(d.ny / len), static_cast<float>(d.nz / len)};
        }
        v.boundary = d.boundary;
        v.dual_area = static_cast<float>(d.area);
        // The Laplacian of a boundary point also carries the pull of the open edge, which is
        // not surface curvature, so report none there.
        if (d.area > 0.0) {
            const double full = d.boundary ? std::numbers::pi : 2.0 * std::numbers::pi;
            v.gaussian_curvature = static_cast<float>(full - d.angle);
            if (!d.boundary) {
                v.mean_curvature_normal = {static_cast<float>(d.hx), static_cast<float>(d.hy), static_cast<float>(d.hz)};
            }
        }
    }
}

float HalfEdgeMesh::cotan_weight(uint32_t halfedge) const noexcept {
    auto opposite = [this](uint32_t he) {
        const uint32_t base = he - he % 3;
        const Vec3& apex = vertices[indices[base + (he + 2) % 3]].position;
        return cotangent(vertices[indices[he]].position - apex, vertices[halfedges[he].vertex].position - apex);
    };
    if (halfedge >= halfedges.size()) return 0.0f;
    const uint32_t twin = halfedges[halfedge].twin;
    return 0.5f * (opposite(halfedge) + (twin == UINT32_MAX ? 0.0f : opposite(twin)));
}

HalfEdgeMesh HalfEdgeMesh::create_displaced_icosphere(uint32_t subdivisions, float ripple) {
    const float t = (1.0f + std::sqrt(5.0f)) * 0.5f;
    std::vector<Vec3> pos = {
        normalize({-1,  t,  0}), normalize({ 1,  t,  0}), normalize({-1, -t,  0}), normalize({ 1, -t,  0}),
        normalize({ 0, -1,  t}), normalize({ 0,  1,  t}), normalize({ 0, -1, -t}), normalize({ 0,  1, -t}),
        normalize({ t,  0, -1}), normalize({ t,  0,  1}), normalize({-t,  0, -1}), normalize({-t,  0,  1})
    };

    std::vector<uint32_t> idx = {
        0, 11, 5,  0, 5, 1,   0, 1, 7,   0, 7, 10,  0, 10, 11,
        1, 5, 9,   5, 11, 4,  11, 10, 2, 10, 7, 6,  7, 1, 8,
        3, 9, 4,   3, 4, 2,   3, 2, 6,   3, 6, 8,   3, 8, 9,
        4, 9, 5,   2, 4, 11,  6, 2, 10,  8, 6, 7,   9, 8, 1
    };

    for (uint32_t s = 0; s < subdivisions; ++s) {
        std::unordered_map<uint64_t, uint32_t> mid_cache;
        auto get_mid = [&](uint32_t a, uint32_t b) -> uint32_t {
            uint64_t key = (static_cast<uint64_t>(std::min(a, b)) << 32) | std::max(a, b);
            auto it = mid_cache.find(key);
            if (it != mid_cache.end()) return it->second;
            uint32_t m = static_cast<uint32_t>(pos.size());
            pos.push_back(normalize((pos[a] + pos[b]) * 0.5f));
            mid_cache[key] = m;
            return m;
        };

        std::vector<uint32_t> next_idx;
        next_idx.reserve(idx.size() * 4);
        for (size_t i = 0; i < idx.size(); i += 3) {
            uint32_t v0 = idx[i], v1 = idx[i + 1], v2 = idx[i + 2];
            uint32_t a = get_mid(v0, v1);
            uint32_t b = get_mid(v1, v2);
            uint32_t c = get_mid(v2, v0);
            next_idx.insert(next_idx.end(), {v0, a, c, v1, b, a, v2, c, b, a, b, c});
        }
        idx = std::move(next_idx);
    }

    std::vector<Vec2> uvs(pos.size());
    for (size_t i = 0; i < pos.size(); ++i) {
        Vec3 n = pos[i];
        float u = 0.5f + std::atan2(n.z, n.x) / (2.0f * kPi);
        float v = 0.5f - std::asin(std::clamp(n.y, -1.0f, 1.0f)) / kPi;
        uvs[i] = {u, v};

        float disp = 0.85f + ripple * std::sin(n.x * 5.0f) * std::cos(n.y * 5.0f) * std::sin(n.z * 5.0f);
        pos[i] = n * disp;
    }

    HalfEdgeMesh mesh;
    mesh.build_from_triangles(pos, uvs, idx);
    return mesh;
}

void BVH::AABB::expand(const Vec3& p) noexcept {
    min.x = std::min(min.x, p.x);
    min.y = std::min(min.y, p.y);
    min.z = std::min(min.z, p.z);
    max.x = std::max(max.x, p.x);
    max.y = std::max(max.y, p.y);
    max.z = std::max(max.z, p.z);
}

void BVH::AABB::expand(const AABB& b) noexcept {
    expand(b.min);
    expand(b.max);
}

bool BVH::AABB::intersect(const Vec3& orig, const Vec3& inv_dir, float t_min, float t_max) const noexcept {
    float tx1 = (min.x - orig.x) * inv_dir.x;
    float tx2 = (max.x - orig.x) * inv_dir.x;
    t_min = std::max(t_min, std::min(tx1, tx2));
    t_max = std::min(t_max, std::max(tx1, tx2));

    float ty1 = (min.y - orig.y) * inv_dir.y;
    float ty2 = (max.y - orig.y) * inv_dir.y;
    t_min = std::max(t_min, std::min(ty1, ty2));
    t_max = std::min(t_max, std::max(ty1, ty2));

    float tz1 = (min.z - orig.z) * inv_dir.z;
    float tz2 = (max.z - orig.z) * inv_dir.z;
    t_min = std::max(t_min, std::min(tz1, tz2));
    t_max = std::min(t_max, std::max(tz1, tz2));

    return t_max >= t_min;
}

namespace {
constexpr uint32_t kMaxSpatialDepth = 48;
constexpr uint32_t kStackSize = kMaxSpatialDepth + 32 + 2;
} // namespace

void BVH::build(const HalfEdgeMesh& mesh) {
    mesh_ = &mesh;
    uint32_t tri_count = static_cast<uint32_t>(mesh.indices.size() / 3);
    tri_indices_.resize(tri_count);
    for (uint32_t i = 0; i < tri_count; ++i) tri_indices_[i] = i;

    nodes_.clear();
    nodes_.reserve(tri_count * 2);
    if (tri_count > 0) {
        build_recursive(0, tri_count, 0);
    }
}

uint32_t BVH::build_recursive(uint32_t start, uint32_t end, uint32_t depth) {
    uint32_t node_idx = static_cast<uint32_t>(nodes_.size());
    nodes_.push_back({});

    AABB bounds;
    AABB centroid_bounds;
    for (uint32_t i = start; i < end; ++i) {
        uint32_t t = tri_indices_[i];
        const Vec3& p0 = mesh_->vertices[mesh_->indices[t * 3 + 0]].position;
        const Vec3& p1 = mesh_->vertices[mesh_->indices[t * 3 + 1]].position;
        const Vec3& p2 = mesh_->vertices[mesh_->indices[t * 3 + 2]].position;
        bounds.expand(p0);
        bounds.expand(p1);
        bounds.expand(p2);
        centroid_bounds.expand((p0 + p1 + p2) * (1.0f / 3.0f));
    }
    nodes_[node_idx].bounds = bounds;

    uint32_t count = end - start;
    if (count <= 4) {
        nodes_[node_idx].left_first = start;
        nodes_[node_idx].count = count;
        return node_idx;
    }

    Vec3 extent = centroid_bounds.max - centroid_bounds.min;
    int axis = 0;
    if (extent.y > extent.x) axis = 1;
    if (extent.z > (axis == 0 ? extent.x : extent.y)) axis = 2;

    auto get_axis = [axis](const Vec3& v) -> float {
        return axis == 0 ? v.x : (axis == 1 ? v.y : v.z);
    };

    float split_pos = 0.5f * (get_axis(centroid_bounds.min) + get_axis(centroid_bounds.max));
    auto mid_it = std::partition(tri_indices_.begin() + start, tri_indices_.begin() + end,
        [&](uint32_t t) {
            const Vec3& p0 = mesh_->vertices[mesh_->indices[t * 3 + 0]].position;
            const Vec3& p1 = mesh_->vertices[mesh_->indices[t * 3 + 1]].position;
            const Vec3& p2 = mesh_->vertices[mesh_->indices[t * 3 + 2]].position;
            Vec3 c = (p0 + p1 + p2) * (1.0f / 3.0f);
            return get_axis(c) < split_pos;
        });

    uint32_t mid = static_cast<uint32_t>(mid_it - tri_indices_.begin());
    // Past this depth halve the range instead, which bounds the tree (and the traversal
    // stack) at kMaxSpatialDepth + 32 levels.
    if (mid == start || mid == end || depth >= kMaxSpatialDepth) mid = start + count / 2;

    uint32_t left = build_recursive(start, mid, depth + 1);
    uint32_t right = build_recursive(mid, end, depth + 1);
    nodes_[node_idx].left_first = left;
    nodes_[node_idx].right_child = right;
    nodes_[node_idx].count = 0;
    return node_idx;
}

RayHit BVH::trace(const Vec3& origin, const Vec3& dir, float t_min, float t_max) const {
    RayHit best;
    best.t = t_max;
    if (!mesh_ || nodes_.empty()) return best;

    Vec3 inv_dir{
        std::abs(dir.x) > 1e-8f ? 1.0f / dir.x : 1e8f,
        std::abs(dir.y) > 1e-8f ? 1.0f / dir.y : 1e8f,
        std::abs(dir.z) > 1e-8f ? 1.0f / dir.z : 1e8f
    };

    uint32_t stack[kStackSize];
    int stack_ptr = 0;
    stack[stack_ptr++] = 0;

    while (stack_ptr > 0) {
        const Node& node = nodes_[stack[--stack_ptr]];
        if (!node.bounds.intersect(origin, inv_dir, t_min, best.t)) continue;

        if (node.count > 0) {
            for (uint32_t i = 0; i < node.count; ++i) {
                uint32_t t_idx = tri_indices_[node.left_first + i];
                const auto& v0 = mesh_->vertices[mesh_->indices[t_idx * 3 + 0]];
                const auto& v1 = mesh_->vertices[mesh_->indices[t_idx * 3 + 1]];
                const auto& v2 = mesh_->vertices[mesh_->indices[t_idx * 3 + 2]];

                // Möller–Trumbore intersection
                Vec3 e1 = v1.position - v0.position;
                Vec3 e2 = v2.position - v0.position;
                Vec3 h = cross(dir, e2);
                float a = dot(e1, h);
                if (std::abs(a) < 1e-14f) continue; // scales with triangle area, so keep it tiny

                float f = 1.0f / a;
                Vec3 s = origin - v0.position;
                float u = f * dot(s, h);
                if (u < 0.0f || u > 1.0f) continue;

                Vec3 q = cross(s, e1);
                float v = f * dot(dir, q);
                if (v < 0.0f || u + v > 1.0f) continue;

                float t = f * dot(e2, q);
                if (t > t_min && t < best.t) {
                    best.hit = true;
                    best.t = t;
                    best.prim_id = t_idx;
                    best.u = u;
                    best.v = v;
                }
            }
        } else {
            stack[stack_ptr++] = node.right_child;
            stack[stack_ptr++] = node.left_first;
        }
    }

    if (best.hit) {
        const auto& v0 = mesh_->vertices[mesh_->indices[best.prim_id * 3 + 0]];
        const auto& v1 = mesh_->vertices[mesh_->indices[best.prim_id * 3 + 1]];
        const auto& v2 = mesh_->vertices[mesh_->indices[best.prim_id * 3 + 2]];
        const float w = 1.0f - best.u - best.v;
        best.position = v0.position * w + v1.position * best.u + v2.position * best.v;
        best.normal = normalize(v0.normal * w + v1.normal * best.u + v2.normal * best.v);
        best.face_normal = normalize(cross(v1.position - v0.position, v2.position - v0.position));
        best.uv = {v0.uv.x * w + v1.uv.x * best.u + v2.uv.x * best.v,
                   v0.uv.y * w + v1.uv.y * best.u + v2.uv.y * best.v};
        best.mean_curvature = v0.mean_curvature_vector() * w + v1.mean_curvature_vector() * best.u +
                              v2.mean_curvature_vector() * best.v;
        best.gaussian_curvature = v0.gaussian_curvature_density() * w + v1.gaussian_curvature_density() * best.u +
                                  v2.gaussian_curvature_density() * best.v;
    }
    return best;
}

// -----------------------------------------------------------------------------
// Mesh files
// -----------------------------------------------------------------------------
namespace {

std::vector<uint8_t> read_file(const std::string& filepath, const char* kind) {
    std::ifstream in(filepath, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error(std::string("Failed to open ") + kind + " file: " + filepath);
    const std::streamoff size = in.tellg();
    if (size < 0) throw std::runtime_error(std::string("Failed to read ") + kind + " file: " + filepath);
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    in.seekg(0);
    if (size > 0 && !in.read(reinterpret_cast<char*>(bytes.data()), size)) {
        throw std::runtime_error(std::string("Failed to read ") + kind + " file: " + filepath);
    }
    return bytes;
}

// Resolves a 1-based or negative OBJ index.
uint32_t obj_index(std::string_view text, size_t count, size_t line) {
    auto fail = [&](const char* why) {
        throw std::runtime_error("OBJ line " + std::to_string(line) + ": " + why + " '" + std::string(text) + "'");
    };
    int64_t v = 0;
    const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), v);
    if (ec != std::errc{} || end != text.data() + text.size()) fail("bad index");
    const int64_t i = v > 0 ? v - 1 : static_cast<int64_t>(count) + v;
    if (v == 0 || i < 0 || i >= static_cast<int64_t>(count)) fail("index out of range");
    return static_cast<uint32_t>(i);
}

Vec2 spherical_uv(const Vec3& p) noexcept {
    const Vec3 n = normalize(p);
    return {0.5f + std::atan2(n.z, n.x) / (2.0f * kPi), 0.5f - std::asin(std::clamp(n.y, -1.0f, 1.0f)) / kPi};
}

template <typename T>
T load_pod(std::span<const uint8_t> bytes, size_t offset) noexcept {
    T v{};
    std::memcpy(&v, bytes.data() + offset, sizeof(T));
    return v;
}

constexpr uint16_t kStreamDdgManifold = 0x0044;
constexpr uint16_t kFlagDeltaEncoded = 0x0001;
constexpr uint16_t kFlagCotanWeights = 0x0002;
constexpr uint16_t kFlagAtomicNumbers = 0x0004;
constexpr size_t kDdgHeaderBytes = 44;

std::vector<uint32_t> load_indices(std::span<const uint8_t> bytes, size_t offset, uint32_t triangles) {
    std::vector<uint32_t> idx(static_cast<size_t>(triangles) * 3);
    if (!idx.empty()) std::memcpy(idx.data(), bytes.data() + offset, idx.size() * sizeof(uint32_t));
    return idx;
}

HalfEdgeMesh finish_mesh(const std::vector<Vec3>& pos, std::vector<Vec2> uvs, const std::vector<uint32_t>& idx) {
    for (const Vec3& p : pos) {
        if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
            throw std::runtime_error("BDB1 mesh has a vertex position that is not a finite number");
        }
    }
    if (uvs.empty()) {
        uvs.reserve(pos.size());
        for (const Vec3& p : pos) uvs.push_back(spherical_uv(p));
    }
    HalfEdgeMesh mesh;
    try {
        mesh.build_from_triangles(pos, uvs, idx);
    } catch (const std::invalid_argument& e) {
        throw std::runtime_error(std::string("BDB1 mesh is corrupt: ") + e.what());
    }
    return mesh;
}

// The 44-byte DDG manifold: delta positions, faces, cotangent edges, atomic numbers.
HalfEdgeMesh parse_ddg_manifold(std::span<const uint8_t> b, bool fit_to_view) {
    if (b.size() < kDdgHeaderBytes) throw std::runtime_error("BDB1 DDG manifold is shorter than its header");
    const uint16_t flags = load_pod<uint16_t>(b, 6);
    const uint32_t nv = load_pod<uint32_t>(b, 8), nf = load_pod<uint32_t>(b, 12), ne = load_pod<uint32_t>(b, 16);
    const uint64_t faces_at = kDdgHeaderBytes + uint64_t{nv} * 12;
    const uint64_t edges_at = faces_at + uint64_t{nf} * 12;
    const uint64_t atoms_at = edges_at + uint64_t{ne} * 12;
    if (nv == 0 || nf == 0) throw std::runtime_error("BDB1 DDG manifold is empty");
    if (b.size() < atoms_at) throw std::runtime_error("BDB1 DDG manifold is truncated");

    std::vector<Vec3> pos(nv);
    Vec3 acc, lo{INFINITY, INFINITY, INFINITY}, hi{-INFINITY, -INFINITY, -INFINITY};
    for (uint32_t i = 0; i < nv; ++i) {
        const auto d = load_pod<std::array<float, 3>>(b, kDdgHeaderBytes + size_t{i} * 12);
        acc = acc + Vec3{d[0], d[1], d[2]};
        pos[i] = acc;
        lo = {std::min(lo.x, acc.x), std::min(lo.y, acc.y), std::min(lo.z, acc.z)};
        hi = {std::max(hi.x, acc.x), std::max(hi.y, acc.y), std::max(hi.z, acc.z)};
    }
    if (fit_to_view) {
        const Vec3 center = (lo + hi) * 0.5f;
        const float scale = 0.75f / std::max({hi.x - lo.x, hi.y - lo.y, hi.z - lo.z, 1e-4f});
        for (Vec3& p : pos) p = (p - center) * scale;
    }

    HalfEdgeMesh mesh = finish_mesh(pos, {}, load_indices(b, static_cast<size_t>(faces_at), nf));
    if ((flags & kFlagAtomicNumbers) != 0) {
        if (b.size() < atoms_at + nv) throw std::runtime_error("BDB1 DDG manifold is truncated");
        for (uint32_t i = 0; i < nv; ++i) mesh.vertices[i].atomic_number = b[static_cast<size_t>(atoms_at) + i];
    }
    return mesh;
}

// BWGF3DModelingTool's BriansDBBridge: version 1 with explicit half-edge records.
HalfEdgeMesh parse_halfedge_dump(std::span<const uint8_t> b) {
    const uint32_t nv = load_pod<uint32_t>(b, 8), nf = load_pod<uint32_t>(b, 12), nh = load_pod<uint32_t>(b, 16);
    std::vector<Vec3> pos(nv);
    std::vector<Vec2> uvs(nv);
    for (uint32_t i = 0; i < nv; ++i) {
        const auto r = load_pod<std::array<float, 8>>(b, 20 + size_t{i} * 36);
        pos[i] = {r[0], r[1], r[2]};
        uvs[i] = {r[6], r[7]};
    }
    const size_t faces_at = 20 + size_t{nv} * 36, he_at = faces_at + size_t{nf} * 16;
    std::vector<uint32_t> idx;
    std::vector<uint32_t> loop;
    for (uint32_t f = 0; f < nf; ++f) {
        const int32_t first = load_pod<int32_t>(b, faces_at + size_t{f} * 16);
        int32_t he = first;
        loop.clear();
        do {
            if (he < 0 || static_cast<uint32_t>(he) >= nh || loop.size() > nh) {
                throw std::runtime_error("BDB1 half-edge mesh is corrupt: a face loop does not close");
            }
            const size_t at = he_at + static_cast<size_t>(he) * 20;
            loop.push_back(static_cast<uint32_t>(load_pod<int32_t>(b, at)));
            he = load_pod<int32_t>(b, at + 8);
        } while (he != first);
        for (size_t i = 1; i + 1 < loop.size(); ++i) idx.insert(idx.end(), {loop[0], loop[i], loop[i + 1]});
    }
    return finish_mesh(pos, std::move(uvs), idx);
}

// BWGF3DModelingTool's ConformalUvAndBdbExporter: delta positions interleaved with texture coordinates.
HalfEdgeMesh parse_sculpt_export(std::span<const uint8_t> b) {
    const uint32_t nv = load_pod<uint32_t>(b, 4), nf = load_pod<uint32_t>(b, 8);
    std::vector<Vec3> pos(nv);
    std::vector<Vec2> uvs(nv);
    Vec3 acc;
    for (uint32_t i = 0; i < nv; ++i) {
        const auto r = load_pod<std::array<float, 5>>(b, 12 + size_t{i} * 20);
        acc = acc + Vec3{r[0], r[1], r[2]};
        pos[i] = acc;
        uvs[i] = {r[3], r[4]};
    }
    return finish_mesh(pos, std::move(uvs), load_indices(b, 12 + size_t{nv} * 20, nf));
}

// Absolute positions and indices after a 16-byte header (BWGFGraphics 0.5) or a 20-byte one
// (BriansGameEngine, stream type 1).
HalfEdgeMesh parse_plain(std::span<const uint8_t> b, size_t header) {
    const uint32_t nv = load_pod<uint32_t>(b, 8), nf = load_pod<uint32_t>(b, 12);
    std::vector<Vec3> pos(nv);
    std::memcpy(pos.data(), b.data() + header, size_t{nv} * sizeof(Vec3));
    return finish_mesh(pos, {}, load_indices(b, header + size_t{nv} * 12, nf));
}

} // namespace

HalfEdgeMesh HalfEdgeMesh::load(const std::string& filepath) {
    std::string ext = filepath.substr(std::min(filepath.size(), filepath.find_last_of('.')));
    std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".obj") return load_obj(filepath);
    if (ext == ".bdb") return load_bdb(filepath);
    throw std::runtime_error("Unsupported mesh file (expected .obj or .bdb): " + filepath);
}

HalfEdgeMesh HalfEdgeMesh::load_obj(const std::string& filepath) {
    std::ifstream in(filepath);
    if (!in) throw std::runtime_error("Failed to open OBJ file: " + filepath);

    std::vector<Vec3> positions, normals, out_pos, out_normal;
    std::vector<Vec2> texcoords, out_uv;
    std::vector<uint32_t> out_idx, face;
    // (position, texture coordinate, normal) -> output vertex
    std::unordered_map<PositionKey, uint32_t, PositionHash> corners;

    std::string line, tag, token;
    for (size_t line_no = 1; std::getline(in, line); ++line_no) {
        std::istringstream iss(line);
        if (!(iss >> tag) || tag[0] == '#') continue;
        if (tag == "v") {
            Vec3 p;
            if (!(iss >> p.x >> p.y >> p.z)) throw std::runtime_error("OBJ line " + std::to_string(line_no) + ": bad vertex");
            positions.push_back(p);
        } else if (tag == "vt") {
            Vec2 uv;
            if (!(iss >> uv.x)) throw std::runtime_error("OBJ line " + std::to_string(line_no) + ": bad texture coordinate");
            iss >> uv.y; // optional
            texcoords.push_back(uv);
        } else if (tag == "vn") {
            Vec3 n;
            if (!(iss >> n.x >> n.y >> n.z)) throw std::runtime_error("OBJ line " + std::to_string(line_no) + ": bad normal");
            normals.push_back(n);
        } else if (tag == "f") {
            face.clear();
            while (iss >> token) {
                if (token[0] == '#') break;
                const std::string_view t = token;
                const size_t s1 = t.find('/');
                const uint32_t pi = obj_index(t.substr(0, s1), positions.size(), line_no);
                uint32_t ti = UINT32_MAX, ni = UINT32_MAX;
                if (s1 != std::string_view::npos) {
                    const size_t s2 = t.find('/', s1 + 1);
                    const std::string_view vt = t.substr(s1 + 1, s2 == std::string_view::npos ? s2 : s2 - s1 - 1);
                    if (!vt.empty()) ti = obj_index(vt, texcoords.size(), line_no);
                    if (s2 != std::string_view::npos && s2 + 1 < t.size()) ni = obj_index(t.substr(s2 + 1), normals.size(), line_no);
                }
                const auto [it, fresh] = corners.try_emplace(PositionKey{pi, ti, ni}, static_cast<uint32_t>(out_pos.size()));
                if (fresh) {
                    out_pos.push_back(positions[pi]);
                    out_uv.push_back(ti == UINT32_MAX ? Vec2{} : texcoords[ti]);
                    out_normal.push_back(ni == UINT32_MAX ? Vec3{} : normals[ni]);
                }
                face.push_back(it->second);
            }
            if (face.size() < 3) throw std::runtime_error("OBJ line " + std::to_string(line_no) + ": face has fewer than three corners");
            for (size_t i = 1; i + 1 < face.size(); ++i) out_idx.insert(out_idx.end(), {face[0], face[i], face[i + 1]});
        }
    }
    if (out_idx.empty()) throw std::runtime_error("OBJ file has no faces: " + filepath);

    HalfEdgeMesh mesh;
    mesh.build_from_triangles(out_pos, out_uv, out_idx);
    for (size_t i = 0; i < out_normal.size(); ++i) { // normals given in the file win over smooth ones
        if (length(out_normal[i]) > 0.0f) mesh.vertices[i].normal = normalize(out_normal[i]);
    }
    return mesh;
}

HalfEdgeMesh HalfEdgeMesh::load_bdb(const std::string& filepath, bool fit_to_view) {
    const auto bytes = read_file(filepath, "BriansDB (.bdb)");
    try {
        return from_bdb_bytes(bytes, fit_to_view);
    } catch (const std::runtime_error& e) {
        throw std::runtime_error(std::string(e.what()) + " (" + filepath + ")");
    }
}

HalfEdgeMesh HalfEdgeMesh::from_bdb_bytes(std::span<const uint8_t> b, bool fit_to_view) {
    if (b.size() < 16 || std::memcmp(b.data(), "BDB1", 4) != 0) throw std::runtime_error("Not a BDB1 file");

    // Five mesh layouts and the BriansDB media database share the BDB1 magic. The manifold
    // names itself; the rest are recognised by a size only that layout can have.
    if (load_pod<uint16_t>(b, 4) == kStreamDdgManifold) return parse_ddg_manifold(b, fit_to_view);

    const uint32_t w1 = load_pod<uint32_t>(b, 4), w2 = load_pod<uint32_t>(b, 8), w3 = load_pod<uint32_t>(b, 12);
    const uint64_t size = b.size();
    if (w1 == 1 && size >= 20 && w2 != 0 && w3 != 0 &&
        size == 20 + uint64_t{w2} * 36 + uint64_t{w3} * 16 + uint64_t{load_pod<uint32_t>(b, 16)} * 20) {
        return parse_halfedge_dump(b);
    }
    if (w1 != 0 && w2 != 0 && size == 12 + uint64_t{w1} * 20 + uint64_t{w2} * 12) return parse_sculpt_export(b);
    if (w2 != 0 && w3 != 0 && size == 16 + uint64_t{w2} * 12 + uint64_t{w3} * 12) return parse_plain(b, 16);
    if (load_pod<uint16_t>(b, 4) == 1 && w2 != 0 && w3 != 0 && size == 20 + uint64_t{w2} * 12 + uint64_t{w3} * 12) return parse_plain(b, 20);
    throw std::runtime_error("BDB1 file is not a mesh this version can read, or it is truncated");
}

std::vector<uint8_t> HalfEdgeMesh::to_bdb_bytes() const {
    if (vertices.empty() || indices.empty()) throw std::runtime_error("Cannot save an empty mesh");
    std::vector<uint8_t> out;
    auto put = [&out](const auto& v) {
        const size_t at = out.size();
        out.resize(at + sizeof(v));
        std::memcpy(out.data() + at, &v, sizeof(v));
    };

    struct Edge {
        uint32_t a, b;
        float weight;
    };
    std::vector<Edge> cotan;
    for (uint32_t he = 0; he < halfedges.size(); ++he) {
        const uint32_t twin = halfedges[he].twin;
        if (twin != UINT32_MAX && twin < he) continue; // each edge once
        cotan.push_back({indices[he], halfedges[he].vertex, cotan_weight(he)});
    }
    const bool atoms = std::any_of(vertices.begin(), vertices.end(), [](const auto& v) { return v.atomic_number != 0; });

    Vec3 lo = vertices[0].position, hi = lo;
    for (const auto& v : vertices) {
        lo = {std::min(lo.x, v.position.x), std::min(lo.y, v.position.y), std::min(lo.z, v.position.z)};
        hi = {std::max(hi.x, v.position.x), std::max(hi.y, v.position.y), std::max(hi.z, v.position.z)};
    }
    out.insert(out.end(), {'B', 'D', 'B', '1'});
    put(kStreamDdgManifold);
    put(static_cast<uint16_t>(kFlagDeltaEncoded | kFlagCotanWeights | (atoms ? kFlagAtomicNumbers : 0)));
    put(static_cast<uint32_t>(vertices.size()));
    put(static_cast<uint32_t>(indices.size() / 3));
    put(static_cast<uint32_t>(cotan.size()));
    put(lo);
    put(hi);

    // Delta against what the reader will have reconstructed, so rounding never accumulates.
    Vec3 decoded;
    for (const auto& v : vertices) {
        const Vec3 delta = v.position - decoded;
        put(delta);
        decoded = decoded + delta;
    }
    for (uint32_t i : indices) put(i);
    for (const auto& e : cotan) put(e);
    if (atoms) for (const auto& v : vertices) out.push_back(v.atomic_number);
    return out;
}

void HalfEdgeMesh::save_bdb(const std::string& filepath) const {
    const auto bytes = to_bdb_bytes();
    std::ofstream out(filepath, std::ios::binary);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();
    if (!out) throw std::runtime_error("Failed to write " + filepath);
}

} // namespace bwgf::scene
