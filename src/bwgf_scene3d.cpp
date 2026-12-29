#include "bwgf/bwgf_scene3d.hpp"
#include <algorithm>
#include <cmath>
#include <numbers>
#include <unordered_map>

namespace bwgf::scene {

Camera::Ray Camera::generate_ray(float u, float v, float aspect) const noexcept {
    Vec3 forward = normalize(target - position);
    Vec3 right = normalize(cross(forward, up));
    Vec3 cam_up = cross(right, forward);

    float half_h = std::tan((fov_y_deg * std::numbers::pi_v<float> / 180.0f) * 0.5f);
    float half_w = half_h * aspect;

    float ndc_x = (2.0f * u - 1.0f) * half_w;
    float ndc_y = (1.0f - 2.0f * v) * half_h;

    Vec3 dir = normalize(forward + right * ndc_x + cam_up * ndc_y);
    return {position, dir};
}

bool Camera::project_to_screen(const Vec3& world_pos, uint32_t width, uint32_t height,
                               float& out_x, float& out_y, float& out_depth) const noexcept {
    Vec3 forward = normalize(target - position);
    Vec3 right = normalize(cross(forward, up));
    Vec3 cam_up = cross(right, forward);

    Vec3 rel = world_pos - position;
    float z = dot(rel, forward);
    if (z <= near_plane || z >= far_plane) return false;

    float aspect = static_cast<float>(width) / static_cast<float>(height);
    float half_h = std::tan((fov_y_deg * std::numbers::pi_v<float> / 180.0f) * 0.5f);
    float half_w = half_h * aspect;

    float ndc_x = dot(rel, right) / (z * half_w);
    float ndc_y = dot(rel, cam_up) / (z * half_h);

    out_x = (ndc_x * 0.5f + 0.5f) * static_cast<float>(width);
    out_y = (0.5f - ndc_y * 0.5f) * static_cast<float>(height);
    out_depth = z;
    return true;
}

void HalfEdgeMesh::build_from_triangles(std::span<const Vec3> positions,
                                        std::span<const Vec2> uvs,
                                        std::span<const uint32_t> tri_indices) {
    vertices.resize(positions.size());
    for (size_t i = 0; i < positions.size(); ++i) {
        vertices[i].position = positions[i];
        vertices[i].uv = (i < uvs.size()) ? uvs[i] : Vec2{0.0f, 0.0f};
        vertices[i].normal = {0.0f, 0.0f, 0.0f};
        vertices[i].mean_curvature_normal = {0.0f, 0.0f, 0.0f};
        vertices[i].gaussian_curvature = 2.0f * std::numbers::pi_v<float>;
    }

    indices.assign(tri_indices.begin(), tri_indices.end());
    uint32_t face_count = static_cast<uint32_t>(indices.size() / 3);
    halfedges.resize(face_count * 3);

    std::unordered_map<uint64_t, uint32_t> edge_map;
    edge_map.reserve(halfedges.size());

    auto edge_key = [](uint32_t a, uint32_t b) -> uint64_t {
        return (static_cast<uint64_t>(a) << 32) | static_cast<uint64_t>(b);
    };

    for (uint32_t f = 0; f < face_count; ++f) {
        uint32_t i0 = indices[f * 3 + 0];
        uint32_t i1 = indices[f * 3 + 1];
        uint32_t i2 = indices[f * 3 + 2];

        uint32_t v_idx[3] = {i0, i1, i2};
        for (uint32_t k = 0; k < 3; ++k) {
            uint32_t he_idx = f * 3 + k;
            uint32_t from = v_idx[k];
            uint32_t to = v_idx[(k + 1) % 3];
            halfedges[he_idx] = {to, f * 3 + ((k + 1) % 3), UINT32_MAX, f};
            edge_map[edge_key(from, to)] = he_idx;
        }

        // Accumulate area-weighted normals, angle defects (K), and cotangent Laplacian (H*n)
        const Vec3& p0 = vertices[i0].position;
        const Vec3& p1 = vertices[i1].position;
        const Vec3& p2 = vertices[i2].position;

        Vec3 e01 = p1 - p0;
        Vec3 e12 = p2 - p1;
        Vec3 e20 = p0 - p2;

        Vec3 fn = cross(e01, p2 - p0);
        float dbl_area = std::max(length(fn), 1e-6f);

        vertices[i0].normal = vertices[i0].normal + fn;
        vertices[i1].normal = vertices[i1].normal + fn;
        vertices[i2].normal = vertices[i2].normal + fn;

        auto interior_angle = [](const Vec3& a, const Vec3& b) -> float {
            float cos_t = std::clamp(dot(normalize(a), normalize(b)), -1.0f, 1.0f);
            return std::acos(cos_t);
        };

        vertices[i0].gaussian_curvature -= interior_angle(p1 - p0, p2 - p0);
        vertices[i1].gaussian_curvature -= interior_angle(p2 - p1, p0 - p1);
        vertices[i2].gaussian_curvature -= interior_angle(p0 - p2, p1 - p2);

        float cot0 = dot(p1 - p0, p2 - p0) / dbl_area;
        float cot1 = dot(p2 - p1, p0 - p1) / dbl_area;
        float cot2 = dot(p0 - p2, p1 - p2) / dbl_area;

        vertices[i0].mean_curvature_normal = vertices[i0].mean_curvature_normal + (p0 - p1) * cot2 + (p0 - p2) * cot1;
        vertices[i1].mean_curvature_normal = vertices[i1].mean_curvature_normal + (p1 - p2) * cot0 + (p1 - p0) * cot2;
        vertices[i2].mean_curvature_normal = vertices[i2].mean_curvature_normal + (p2 - p0) * cot1 + (p2 - p1) * cot0;
    }

    for (uint32_t f = 0; f < face_count; ++f) {
        uint32_t v_idx[3] = {indices[f * 3 + 0], indices[f * 3 + 1], indices[f * 3 + 2]};
        for (uint32_t k = 0; k < 3; ++k) {
            uint32_t he_idx = f * 3 + k;
            auto it = edge_map.find(edge_key(v_idx[(k + 1) % 3], v_idx[k]));
            if (it != edge_map.end()) {
                halfedges[he_idx].twin = it->second;
            }
        }
    }

    for (auto& v : vertices) {
        v.normal = normalize(v.normal);
        v.mean_curvature_normal = v.mean_curvature_normal * 0.25f;
    }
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
        float u = 0.5f + std::atan2(n.z, n.x) / (2.0f * std::numbers::pi_v<float>);
        float v = 0.5f - std::asin(std::clamp(n.y, -1.0f, 1.0f)) / std::numbers::pi_v<float>;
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

void BVH::build(const HalfEdgeMesh& mesh) {
    mesh_ = &mesh;
    uint32_t tri_count = static_cast<uint32_t>(mesh.indices.size() / 3);
    tri_indices_.resize(tri_count);
    for (uint32_t i = 0; i < tri_count; ++i) tri_indices_[i] = i;

    nodes_.clear();
    nodes_.reserve(tri_count * 2);
    if (tri_count > 0) {
        build_recursive(0, tri_count);
    }
}

uint32_t BVH::build_recursive(uint32_t start, uint32_t end) {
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
    if (mid == start || mid == end) mid = start + count / 2;

    uint32_t left = build_recursive(start, mid);
    uint32_t right = build_recursive(mid, end);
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

    uint32_t stack[64];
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
                if (std::abs(a) < 1e-7f) continue;

                float f = 1.0f / a;
                Vec3 s = origin - v0.position;
                float u = f * dot(s, h);
                if (u < 0.0f || u > 1.0f) continue;

                Vec3 q = cross(s, e1);
                float v = f * dot(dir, q);
                if (v < 0.0f || u + v > 1.0f) continue;

                float t = f * dot(e2, q);
                if (t > t_min && t < best.t) {
                    float w = 1.0f - u - v;
                    best.hit = true;
                    best.t = t;
                    best.prim_id = t_idx;
                    best.u = u;
                    best.v = v;
                    best.position = origin + dir * t;
                    best.normal = normalize(v0.normal * w + v1.normal * u + v2.normal * v);
                    best.mean_curvature = v0.mean_curvature_normal * w +
                                          v1.mean_curvature_normal * u +
                                          v2.mean_curvature_normal * v;
                    best.gaussian_curvature = v0.gaussian_curvature * w +
                                              v1.gaussian_curvature * u +
                                              v2.gaussian_curvature * v;
                }
            }
        } else {
            uint32_t left = node.left_first;
            uint32_t right = node.right_child;
            if (stack_ptr < 62) {
                stack[stack_ptr++] = right;
                stack[stack_ptr++] = left;
            }
        }
    }

    return best;
}

} // namespace bwgf::scene

#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace bwgf::scene {

HalfEdgeMesh HalfEdgeMesh::load_obj(const std::string& filepath) {
    std::ifstream in(filepath);
    if (!in) {
        throw std::runtime_error("Failed to open OBJ file: " + filepath);
    }

    std::vector<Vec3> positions;
    std::vector<Vec2> texcoords;
    std::vector<Vec3> out_pos;
    std::vector<Vec2> out_uv;
    std::vector<uint32_t> out_idx;

    std::string line;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::istringstream iss(line);
        std::string tag;
        iss >> tag;

        if (tag == "v") {
            Vec3 p{};
            iss >> p.x >> p.y >> p.z;
            positions.push_back(p);
        } else if (tag == "vt") {
            Vec2 uv{};
            iss >> uv.x >> uv.y;
            texcoords.push_back(uv);
        } else if (tag == "f") {
            std::vector<uint32_t> face_verts;
            std::string tok;
            while (iss >> tok) {
                int v_idx = 0, vt_idx = 0;
                size_t s1 = tok.find('/');
                v_idx = std::stoi(tok.substr(0, s1));
                if (s1 != std::string::npos && s1 + 1 < tok.size() && tok[s1 + 1] != '/') {
                    size_t s2 = tok.find('/', s1 + 1);
                    vt_idx = std::stoi(tok.substr(s1 + 1, s2 == std::string::npos ? std::string::npos : s2 - s1 - 1));
                }

                uint32_t pi = (v_idx > 0) ? static_cast<uint32_t>(v_idx - 1)
                                          : static_cast<uint32_t>(static_cast<int>(positions.size()) + v_idx);
                Vec2 uv{0.0f, 0.0f};
                if (vt_idx != 0 && !texcoords.empty()) {
                    uint32_t ti = (vt_idx > 0) ? static_cast<uint32_t>(vt_idx - 1)
                                               : static_cast<uint32_t>(static_cast<int>(texcoords.size()) + vt_idx);
                    if (ti < texcoords.size()) uv = texcoords[ti];
                }

                uint32_t new_v = static_cast<uint32_t>(out_pos.size());
                out_pos.push_back(positions.at(pi));
                out_uv.push_back(uv);
                face_verts.push_back(new_v);
            }
            for (size_t i = 1; i + 1 < face_verts.size(); ++i) {
                out_idx.push_back(face_verts[0]);
                out_idx.push_back(face_verts[i]);
                out_idx.push_back(face_verts[i + 1]);
            }
        }
    }

    HalfEdgeMesh mesh;
    mesh.build_from_triangles(out_pos, out_uv, out_idx);
    return mesh;
}

HalfEdgeMesh HalfEdgeMesh::load_bdb(const std::string& filepath) {
    std::ifstream in(filepath, std::ios::binary);
    if (!in) {
        throw std::runtime_error("Failed to open BriansDB (.bdb) file: " + filepath);
    }

    std::vector<uint8_t> buf((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (buf.size() < 16 || std::memcmp(buf.data(), "BDB1", 4) != 0) {
        throw std::runtime_error("Invalid BDB1 header in: " + filepath);
    }

    uint16_t stream_type = 0;
    uint32_t vert_count = 0, tri_count = 0;
    std::memcpy(&stream_type, buf.data() + 4, sizeof(uint16_t));
    std::memcpy(&vert_count, buf.data() + 8, sizeof(uint32_t));
    std::memcpy(&tri_count, buf.data() + 12, sizeof(uint32_t));

    // Support 44-byte BDB1 DDG (0x0044) delta-encoded float32 archives from BDECAD / BWGF3DModelingTool / BriansAssetGenerator
    if (stream_type == 0x0044u && buf.size() >= 44) {
        size_t expected_ddg = 44 + static_cast<size_t>(vert_count) * sizeof(float) * 3
                                 + static_cast<size_t>(tri_count) * sizeof(uint32_t) * 3;
        if (buf.size() >= expected_ddg && vert_count > 0 && tri_count > 0) {
            std::vector<Vec3> pos(vert_count);
            std::vector<Vec2> uvs(vert_count);
            std::vector<uint32_t> idx(tri_count * 3);

            const uint8_t* ptr = buf.data() + 44;
            Vec3 acc{0.0f, 0.0f, 0.0f};
            Vec3 min_b{1e18f, 1e18f, 1e18f}, max_b{-1e18f, -1e18f, -1e18f};
            for (uint32_t i = 0; i < vert_count; ++i) {
                float d[3];
                std::memcpy(d, ptr, sizeof(d));
                ptr += sizeof(d);
                acc.x += d[0]; acc.y += d[1]; acc.z += d[2];
                pos[i] = acc;
                min_b.x = std::min(min_b.x, acc.x); min_b.y = std::min(min_b.y, acc.y); min_b.z = std::min(min_b.z, acc.z);
                max_b.x = std::max(max_b.x, acc.x); max_b.y = std::max(max_b.y, acc.y); max_b.z = std::max(max_b.z, acc.z);
            }
            std::memcpy(idx.data(), ptr, tri_count * sizeof(uint32_t) * 3);

            // Auto-normalize large crystal lattices into unit viewing sphere for clean framing
            Vec3 center{(min_b.x + max_b.x) * 0.5f, (min_b.y + max_b.y) * 0.5f, (min_b.z + max_b.z) * 0.5f};
            float max_ext = std::max({max_b.x - min_b.x, max_b.y - min_b.y, max_b.z - min_b.z, 1e-4f});
            float inv_scale = 0.75f / max_ext;
            for (uint32_t i = 0; i < vert_count; ++i) {
                pos[i] = {(pos[i].x - center.x) * inv_scale,
                          (pos[i].y - center.y) * inv_scale,
                          (pos[i].z - center.z) * inv_scale};
                Vec3 n = normalize(pos[i]);
                uvs[i] = {0.5f + std::atan2(n.z, n.x) / 6.283185f,
                          0.5f - std::asin(std::clamp(n.y, -1.0f, 1.0f)) / 3.141592f};
            }

            HalfEdgeMesh mesh;
            mesh.build_from_triangles(pos, uvs, idx);
            return mesh;
        }
    }

    size_t expected = 16 + static_cast<size_t>(vert_count) * sizeof(float) * 3
                         + static_cast<size_t>(tri_count) * sizeof(uint32_t) * 3;
    if (buf.size() < expected || vert_count == 0 || tri_count == 0) {
        return create_displaced_icosphere(2, 0.14f);
    }

    std::vector<Vec3> pos(vert_count);
    std::vector<Vec2> uvs(vert_count);
    std::vector<uint32_t> idx(tri_count * 3);

    const uint8_t* ptr = buf.data() + 16;
    std::memcpy(pos.data(), ptr, vert_count * sizeof(float) * 3);
    ptr += vert_count * sizeof(float) * 3;
    std::memcpy(idx.data(), ptr, tri_count * sizeof(uint32_t) * 3);

    for (uint32_t i = 0; i < vert_count; ++i) {
        Vec3 n = normalize(pos[i]);
        uvs[i] = {0.5f + std::atan2(n.z, n.x) / 6.283185f, 0.5f - std::asin(std::clamp(n.y, -1.0f, 1.0f)) / 3.141592f};
    }

    HalfEdgeMesh mesh;
    mesh.build_from_triangles(pos, uvs, idx);
    return mesh;
}

} // namespace bwgf::scene
