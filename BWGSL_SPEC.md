# BWGSL (BWGF Shading Language) Specification v0.1

## Shader Stages
- `@vertex` — Vertex transformation stage
- `@fragment` — Pixel / fragment shading stage
- `@compute` — General-purpose compute dispatch
- `@ddg_eval` — Discrete Differential Geometry (DDG) mesh operator stage
- `@raygen` — Hardware ray generation stage
- `@closesthit` — Hardware ray closest-hit stage
- `@miss` — Hardware ray miss stage

## Type System
- **Scalars:** `f32`, `f16`, `i32`, `u32`, `bool`
- **Vectors & Matrices:** `vec2`, `vec3`, `vec4`, `mat3`, `mat4`
- **Native DDG Primitives:** `ddg_vertex`, `ddg_halfedge`, `ddg_face`
- **Native Ray-Tracing Types:** `ray_desc`, `ray_payload`, `accel_struct`

## Built-in Hardware Intrinsics
- `bdb_decode_texel(handle: u32, uv: vec2) -> vec4` — Hardware BriansDB (IGDC) texel decompression
- `bdb_fetch_ddg_patch(handle: u32, patch_id: u32) -> ddg_face` — Streams compressed DDG half-edge patch into registers
- `ddg_mean_curvature(v: ddg_vertex, he: ddg_halfedge) -> vec3` — Discrete cotangent Laplacian mean curvature normal
- `ddg_gaussian_curvature(v: ddg_vertex) -> f32` — Discrete angle-defect Gaussian curvature
- `ddg_cotan_weight(v: ddg_vertex, he: ddg_halfedge) -> f32` — Half-edge cotangent weight
- `trace_ray(tlas: accel_struct, ray: ray_desc, payload: ray_payload) -> void` — Hardware BVH traversal
