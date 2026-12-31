#pragma once
#include "bwgf_ddg_manifold.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

namespace bwgf::bdb {

// BriansDB (.bdb / BDB1) DDG manifold container: delta-coded float32 positions, faces, edges
constexpr uint32_t BDB_DDG_MAGIC = 0x31424442u; // "BDB1"
constexpr uint16_t STREAM_TYPE_DDG_MANIFOLD = 0x0044;

struct BdbDdgHeader {
    uint32_t magic;
    uint16_t stream_type;
    uint16_t flags;         // bit 0 = IGDC delta-encoded, bit 1 = DEC cotan weights included
    uint32_t vertex_count;
    uint32_t face_count;
    uint32_t edge_count;
    float    bbox_min[3];
    float    bbox_max[3];
};

static_assert(sizeof(BdbDdgHeader) == 44, "BdbDdgHeader must match the 44-byte BDB1 layout");

class DdgBriansDbAdapter {
public:
    // Serializes a DEC BwgfManifold into a BriansDB BDB1 container
    [[nodiscard]] static std::vector<uint8_t> pack_to_bdb(const BwgfManifold& m) {
        BdbDdgHeader hdr{};
        hdr.magic        = BDB_DDG_MAGIC;
        hdr.stream_type  = STREAM_TYPE_DDG_MANIFOLD;
        hdr.flags        = 0x0003;
        hdr.vertex_count = static_cast<uint32_t>(m.vertices.size());
        hdr.face_count   = static_cast<uint32_t>(m.faces.size());
        hdr.edge_count   = static_cast<uint32_t>(m.cotan_edges.size());

        if (!m.vertices.empty()) {
            hdr.bbox_min[0] = hdr.bbox_max[0] = m.vertices[0].x;
            hdr.bbox_min[1] = hdr.bbox_max[1] = m.vertices[0].y;
            hdr.bbox_min[2] = hdr.bbox_max[2] = m.vertices[0].z;
            for (const auto& v : m.vertices) {
                hdr.bbox_min[0] = std::min(hdr.bbox_min[0], v.x);
                hdr.bbox_min[1] = std::min(hdr.bbox_min[1], v.y);
                hdr.bbox_min[2] = std::min(hdr.bbox_min[2], v.z);
                hdr.bbox_max[0] = std::max(hdr.bbox_max[0], v.x);
                hdr.bbox_max[1] = std::max(hdr.bbox_max[1], v.y);
                hdr.bbox_max[2] = std::max(hdr.bbox_max[2], v.z);
            }
        }

        std::vector<uint8_t> blob(sizeof(BdbDdgHeader));
        std::memcpy(blob.data(), &hdr, sizeof(BdbDdgHeader));

        auto append_pod = [&blob](const auto& val) {
            const uint8_t* p = reinterpret_cast<const uint8_t*>(&val);
            blob.insert(blob.end(), p, p + sizeof(val));
        };

        // Delta against what the reader will have reconstructed, so rounding never accumulates
        Vec3f decoded{};
        for (const auto& v : m.vertices) {
            Vec3f delta = v - decoded;
            append_pod(delta);
            decoded = decoded + delta;
        }
        for (const auto& f : m.faces) append_pod(f);
        for (const auto& e : m.cotan_edges) append_pod(e);
        return blob;
    }

    // Restores a DEC BwgfManifold. Faces are exact; positions agree to float32 rounding.
    [[nodiscard]] static BwgfManifold unpack_from_bdb(const std::vector<uint8_t>& blob) {
        if (blob.size() < sizeof(BdbDdgHeader)) {
            throw std::runtime_error("Corrupt BDB1 DDG archive");
        }
        BdbDdgHeader hdr{};
        std::memcpy(&hdr, blob.data(), sizeof(BdbDdgHeader));
        if (hdr.magic != BDB_DDG_MAGIC || hdr.stream_type != STREAM_TYPE_DDG_MANIFOLD) {
            throw std::runtime_error("Invalid BDB1 DDG magic or stream type");
        }

        const uint64_t need = sizeof(BdbDdgHeader) +
            (uint64_t{hdr.vertex_count} + hdr.face_count + hdr.edge_count) * 12;
        if (blob.size() < need) throw std::runtime_error("Truncated BDB1 payload");

        size_t off = sizeof(BdbDdgHeader);
        auto read_pod = [&blob, &off](auto& out) {
            if (off + sizeof(out) > blob.size()) throw std::runtime_error("Truncated BDB1 payload");
            std::memcpy(&out, blob.data() + off, sizeof(out));
            off += sizeof(out);
        };

        std::vector<Vec3f> verts(hdr.vertex_count);
        Vec3f acc{};
        for (uint32_t i = 0; i < hdr.vertex_count; ++i) {
            Vec3f delta{};
            read_pod(delta);
            acc = acc + delta;
            verts[i] = acc;
        }

        std::vector<std::array<uint32_t, 3>> faces(hdr.face_count);
        for (uint32_t i = 0; i < hdr.face_count; ++i) read_pod(faces[i]);

        return BwgfManifold::from_triangle_mesh(std::move(verts), std::move(faces));
    }
};

} // namespace bwgf::bdb
