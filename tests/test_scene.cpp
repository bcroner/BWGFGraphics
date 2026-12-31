#include "bwgf/bwgf_igdc.hpp"
#include "bwgf/bwgf_scene3d.hpp"
#include "test.hpp"
#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <random>

using namespace bwgf;
using scene::HalfEdgeMesh;
using scene::Vec2;
using scene::Vec3;

namespace {

struct TempFile {
    std::string path;
    explicit TempFile(const std::string& name) : path((std::filesystem::temp_directory_path() / ("bwgf_test_" + name)).string()) {}
    ~TempFile() { std::error_code ec; std::filesystem::remove(path, ec); }
    void write(const std::string& text) const { std::ofstream(path, std::ios::binary) << text; }
};

struct Bytes {
    std::vector<uint8_t> data;
    template <typename T>
    Bytes& put(const T& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        data.insert(data.end(), p, p + sizeof(T));
        return *this;
    }
};
constexpr uint32_t kMagic = 0x31424442;

double total_gauss(const HalfEdgeMesh& m) {
    double s = 0;
    for (const auto& v : m.vertices) s += v.gaussian_curvature;
    return s;
}

const char* kCube = R"(
v -1 -1 -1
v 1 -1 -1
v 1 1 -1
v -1 1 -1
v -1 -1 1
v 1 -1 1
v 1 1 1
v -1 1 1
vt 0 0
vt 1 0
vt 1 1
vt 0 1
f 4/1 3/2 2/3 1/4
f 5/1 6/2 7/3 8/4
f 1/1 2/2 6/3 5/4
f 2/1 3/2 7/3 6/4
f 3/1 4/2 8/3 7/4
f -5/1 -8/2 -4/3 -1/4   # negative indices count back from the end
)";

} // namespace

TEST(sphere_curvature_matches_theory) {
    const auto m = HalfEdgeMesh::create_displaced_icosphere(4, 0.0f);
    const float r = 0.85f;
    double area = 0;
    for (const auto& v : m.vertices) {
        CHECK(!v.boundary);
        CHECK_NEAR(v.gaussian_curvature_density(), 1.0 / (r * r), 0.02);
        const Vec3 h = v.mean_curvature_vector();
        CHECK_NEAR(scene::length(h), 1.0 / r, 0.01);
        CHECK_NEAR(scene::dot(scene::normalize(h), v.normal), 1.0, 1e-3); // points outward
        area += v.dual_area;
    }
    CHECK_NEAR(area, 4 * std::numbers::pi * r * r, 0.03);
    CHECK_NEAR(total_gauss(m), 4 * std::numbers::pi, 1e-3); // Gauss-Bonnet
}

TEST(curvature_does_not_depend_on_resolution) {
    for (uint32_t level : {2u, 3u, 5u}) {
        const auto m = HalfEdgeMesh::create_displaced_icosphere(level, 0.0f);
        CHECK_NEAR(m.vertices[0].gaussian_curvature_density(), 1.384, 0.06);
    }
}

TEST(halfedge_topology_is_consistent) {
    const auto m = HalfEdgeMesh::create_displaced_icosphere(2);
    CHECK(m.halfedges.size() == m.indices.size());
    for (uint32_t h = 0; h < m.halfedges.size(); ++h) {
        const auto& he = m.halfedges[h];
        CHECK(he.twin != UINT32_MAX && m.halfedges[he.twin].twin == h);
        CHECK(m.halfedges[he.twin].vertex == m.indices[h]);
        CHECK(m.halfedges[m.halfedges[he.next].next].next == h);
        CHECK_NEAR(m.cotan_weight(h), m.cotan_weight(he.twin), 1e-6);
    }
    for (uint32_t v = 0; v < m.vertices.size(); ++v) CHECK(m.indices[m.vertex_halfedge[v]] == v);
}

TEST(open_surfaces_have_boundaries) {
    // A flat 4 x 4 grid: no curvature inside, and Gauss-Bonnet gives 2 * pi for a disk.
    std::vector<Vec3> pos;
    std::vector<uint32_t> idx;
    for (int y = 0; y < 4; ++y) for (int x = 0; x < 4; ++x) pos.push_back({float(x), float(y), 0});
    for (uint32_t y = 0; y < 3; ++y) for (uint32_t x = 0; x < 3; ++x) {
        const uint32_t a = y * 4 + x;
        idx.insert(idx.end(), {a, a + 1, a + 5, a, a + 5, a + 4});
    }
    HalfEdgeMesh m;
    m.build_from_triangles(pos, {}, idx);
    CHECK_NEAR(total_gauss(m), 2 * std::numbers::pi, 1e-5);
    CHECK(m.vertices[0].boundary && !m.vertices[5].boundary);
    for (const auto& v : m.vertices) {
        CHECK_NEAR(scene::length(v.mean_curvature_normal), 0, 1e-5);
        if (!v.boundary) CHECK_NEAR(v.gaussian_curvature, 0, 1e-5);
    }
}

TEST(bad_geometry) {
    HalfEdgeMesh m;
    const Vec3 p[] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, 0, 1}};
    const uint32_t outside[] = {0, 1, 4}, partial[] = {0, 1};
    CHECK_THROWS(m.build_from_triangles(p, {}, outside), "past the last vertex");
    CHECK_THROWS(m.build_from_triangles(p, {}, partial), "multiple of three");
    // Three faces on one edge, plus a degenerate face: no twin on the shared edge, no NaN.
    const uint32_t fan[] = {0, 1, 2, 0, 1, 3, 1, 0, 2, 0, 0, 1};
    m.build_from_triangles(p, {}, fan);
    CHECK(m.halfedges[0].twin == UINT32_MAX);
    for (const auto& v : m.vertices) CHECK(std::isfinite(v.gaussian_curvature) && std::isfinite(v.normal.x));
}

TEST(obj_with_texture_seams_is_still_closed) {
    const TempFile f("cube.obj");
    f.write(kCube);
    const auto m = HalfEdgeMesh::load(f.path);
    CHECK(m.indices.size() == 36);
    CHECK(m.vertices.size() < 36 && m.vertices.size() > 8); // corners are shared, seams are split
    for (const auto& he : m.halfedges) CHECK(he.twin != UINT32_MAX);
    // Each cube corner holds an eighth of 4 * pi: a defect of pi / 2.
    for (const auto& v : m.vertices) CHECK_NEAR(v.gaussian_curvature, std::numbers::pi / 2, 1e-5);
}

TEST(obj_normals_win_and_errors_are_reported) {
    const TempFile f("tri.obj");
    f.write("v 0 0 0\nv 1 0 0\nv 0 1 0\nvn 0 0 -2\nf 1//1 2//1 3//1\n");
    CHECK_NEAR(HalfEdgeMesh::load_obj(f.path).vertices[0].normal.z, -1, 0);
    f.write("v 0 0 0\nf 1 2 3\n");
    CHECK_THROWS(HalfEdgeMesh::load_obj(f.path), "line 2: index out of range '2'");
    f.write("v 0 0 0\nf 1 x 1\n");
    CHECK_THROWS(HalfEdgeMesh::load_obj(f.path), "bad index");
    f.write("v 0 0 0\n");
    CHECK_THROWS(HalfEdgeMesh::load_obj(f.path), "no faces");
    CHECK_THROWS(HalfEdgeMesh::load_obj("/no/such/file.obj"), "Failed to open");
    CHECK_THROWS(HalfEdgeMesh::load("mesh.stl"), "Unsupported mesh file");
}

TEST(bdb_manifold_round_trip) {
    auto m = HalfEdgeMesh::create_displaced_icosphere(3);
    for (auto& v : m.vertices) v.position = v.position + Vec3{1000.0f, 0.0f, 0.0f}; // far from the origin, where deltas round
    m.vertices[7].atomic_number = 14;
    const TempFile f("mesh.bdb");
    m.save_bdb(f.path);
    const auto back = HalfEdgeMesh::load_bdb(f.path, false);
    CHECK(back.indices == m.indices);
    CHECK(back.vertices[7].atomic_number == 14 && back.vertices[8].atomic_number == 0);
    for (size_t i = 0; i < m.vertices.size(); ++i) {
        CHECK_NEAR(scene::length(back.vertices[i].position - m.vertices[i].position), 0, 2e-4);
    }
    // The default centers the mesh and scales its longest side to 0.75.
    const auto fit = HalfEdgeMesh::load_bdb(f.path);
    float hi = 0;
    for (const auto& v : fit.vertices) hi = std::max({hi, std::abs(v.position.x), std::abs(v.position.y), std::abs(v.position.z)});
    CHECK_NEAR(hi, 0.375, 1e-3);

    const auto bytes = m.to_bdb_bytes();
    for (size_t n : {size_t{0}, size_t{3}, size_t{20}, size_t{60}, bytes.size() - 1}) {
        CHECK_THROWS(HalfEdgeMesh::from_bdb_bytes({bytes.data(), n}), n < 16 ? "Not a BDB1 file" : n < 44 ? "shorter than its header" : "truncated");
    }
    auto huge = bytes;
    std::memset(huge.data() + 8, 0xFF, 12); // counts of four billion
    CHECK_THROWS(HalfEdgeMesh::from_bdb_bytes(huge), "truncated");
}

TEST(bdb_other_layouts) {
    const Vec3 p[] = {{1, 1, 1}, {1, -1, -1}, {-1, 1, -1}, {-1, -1, 1}};
    const uint32_t tri[] = {0, 1, 2, 0, 2, 3, 0, 3, 1, 1, 3, 2};
    auto check = [&](const Bytes& b) {
        const auto m = HalfEdgeMesh::from_bdb_bytes(b.data);
        CHECK(m.vertices.size() == 4 && m.indices.size() == 12);
        CHECK_NEAR(m.vertices[3].position.z, 1, 0);
        CHECK_NEAR(total_gauss(m), 4 * std::numbers::pi, 1e-5);
        for (const auto& he : m.halfedges) CHECK(he.twin != UINT32_MAX);
        return m;
    };

    Bytes plain;
    plain.put(kMagic).put(uint32_t{0}).put(uint32_t{4}).put(uint32_t{4}).put(p).put(tri);
    check(plain);

    Bytes engine; // BriansGameEngine generated assets
    engine.put(kMagic).put(uint16_t{1}).put(uint16_t{0}).put(uint32_t{4}).put(uint32_t{4}).put(uint32_t{0}).put(p).put(tri);
    check(engine);

    Bytes sculpt; // ConformalUvAndBdbExporter
    sculpt.put(kMagic).put(uint32_t{4}).put(uint32_t{4});
    Vec3 prev;
    for (const Vec3& v : p) {
        sculpt.put(v - prev).put(Vec2{0.25f, 0.5f});
        prev = v;
    }
    sculpt.put(tri);
    CHECK_NEAR(check(sculpt).vertices[2].uv.x, 0.25, 0);

    Bytes dump; // BriansDBBridge
    dump.put(kMagic).put(uint32_t{1}).put(uint32_t{4}).put(uint32_t{4}).put(uint32_t{12});
    for (const Vec3& v : p) dump.put(v).put(Vec3{}).put(Vec2{0.5f, 0.75f}).put(int32_t{0});
    for (int32_t f = 0; f < 4; ++f) dump.put(f * 3).put(Vec3{});
    for (int32_t h = 0; h < 12; ++h) {
        const int32_t base = h - h % 3;
        dump.put(static_cast<int32_t>(tri[base + (h + 1) % 3])).put(int32_t{-1}).put(base + (h + 1) % 3).put(base + (h + 2) % 3).put(h / 3);
    }
    CHECK_NEAR(check(dump).vertices[0].uv.y, 0.75, 0);
    dump.data[dump.data.size() - 12] = 99; // a next pointer past the end
    CHECK_THROWS(HalfEdgeMesh::from_bdb_bytes(dump.data), "does not close");

    Bytes media; // a BriansDB database is not a mesh, and must not turn into one
    media.put(kMagic).put(uint64_t{5}).put(uint32_t{4}).put(std::array<uint8_t, 40>{});
    CHECK_THROWS(HalfEdgeMesh::from_bdb_bytes(media.data), "not a mesh");
}

TEST(bvh_agrees_with_brute_force) {
    const auto m = HalfEdgeMesh::create_displaced_icosphere(3, 0.2f);
    scene::BVH bvh;
    bvh.build(m);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> d(-1.5f, 1.5f);
    int hits = 0, disagree = 0;
    for (int i = 0; i < 2000; ++i) {
        const Vec3 o{d(rng), d(rng), d(rng)};
        Vec3 dir = scene::normalize({d(rng), d(rng), d(rng)});
        if (i % 10 == 0) dir = {0, i % 20 ? 1.0f : -1.0f, 0}; // axis-aligned rays divide by zero
        float best = 1e30f;
        for (size_t t = 0; t < m.indices.size(); t += 3) {
            const Vec3 a = m.vertices[m.indices[t]].position;
            const Vec3 e1 = m.vertices[m.indices[t + 1]].position - a, e2 = m.vertices[m.indices[t + 2]].position - a;
            const Vec3 h = scene::cross(dir, e2);
            const float det = scene::dot(e1, h);
            if (det == 0) continue;
            const Vec3 s = o - a, q = scene::cross(s, e1);
            const float u = scene::dot(s, h) / det, v = scene::dot(dir, q) / det, t_hit = scene::dot(e2, q) / det;
            if (u >= 0 && v >= 0 && u + v <= 1 && t_hit > 1e-4f) best = std::min(best, t_hit);
        }
        const auto hit = bvh.trace(o, dir);
        if ((best < 1e20f) != hit.hit) { ++disagree; continue; } // grazing an edge can round either way
        if (!hit.hit) continue;
        ++hits;
        CHECK_NEAR(hit.t, best, 1e-3);
        CHECK_NEAR(scene::length(hit.position - (o + dir * hit.t)), 0, 1e-4);
    }
    CHECK(hits > 400);
    CHECK(disagree < 5);
}

TEST(bvh_handles_dense_and_clustered_meshes) {
    // Triangles in exponentially shrinking clusters defeat midpoint splits.
    std::vector<Vec3> pos;
    std::vector<uint32_t> idx;
    float x = 1.0f;
    for (uint32_t i = 0; i < 400; ++i) {
        const uint32_t b = static_cast<uint32_t>(pos.size());
        pos.insert(pos.end(), {{x, -1, -1}, {x, 1, -1}, {x, 0, 1}});
        idx.insert(idx.end(), {b, b + 1, b + 2});
        x *= 0.8f;
    }
    HalfEdgeMesh m;
    m.build_from_triangles(pos, {}, idx);
    scene::BVH bvh;
    bvh.build(m);
    CHECK_NEAR(bvh.trace({5, 0, 0}, {-1, 0, 0}).t, 4.0, 1e-5);
    CHECK_NEAR(bvh.trace({-5, 0, 0}, {1, 0, 0}).t, 5.0, 1e-5);
}

TEST(camera_matrix_agrees_with_rays) {
    scene::Camera cam;
    cam.position = {1, 2, 3};
    const float aspect = 4.0f / 3.0f;
    const auto vp = cam.view_projection(aspect);
    const auto ray = cam.generate_ray(0.8f, 0.3f, aspect);
    const Vec3 p = ray.origin + ray.direction * 5.0f;
    float c[4];
    for (int r = 0; r < 4; ++r) c[r] = vp.m[0][r] * p.x + vp.m[1][r] * p.y + vp.m[2][r] * p.z + vp.m[3][r];
    CHECK_NEAR(c[0] / c[3] * 0.5f + 0.5f, 0.8, 1e-5);
    CHECK_NEAR(0.5f - c[1] / c[3] * 0.5f, 0.3, 1e-5);
    float x, y, depth;
    CHECK(cam.project_to_screen(p, 400, 300, x, y, depth));
    CHECK_NEAR(x, 320, 1e-2);
    CHECK_NEAR(depth, c[3], 1e-4);
    cam.position = {0, 5, 0}; // straight down, along the up vector
    CHECK_NEAR(cam.generate_ray(0.5f, 0.5f, 1).direction.y, -1, 1e-6);
    CHECK_NEAR(scene::length(cam.generate_ray(0.9f, 0.1f, 1).direction), 1, 1e-6);
}

TEST(igdc_words_round_trip) {
    std::vector<uint64_t> words = {5, 5, 5, 5, 0, 0, 0xFFFFFFFFFFull, 0xFFFFFFFFFFull, uint64_t{1} << 40, uint64_t{1} << 40, ~uint64_t{0}};
    words.insert(words.end(), 70000, 42); // longer than one run can say
    const auto enc = igdc::encode_words(words);
    CHECK(enc.size() == 8);
    CHECK(igdc::decode_words(enc, words.size()) == words);
    CHECK_THROWS(igdc::decode_words(enc, words.size() - 1), "past its destination");
    const uint64_t reserved[] = {uint64_t{1} << 56};
    CHECK_THROWS(igdc::encode_words(reserved), "0x01");
    // The word the RTL decodes for "write 0x1234 three times".
    const uint64_t run[] = {0x1234, 0x1234, 0x1234};
    CHECK(igdc::encode_words(run) == std::vector<uint64_t>{0x0100030000001234ull});
}
