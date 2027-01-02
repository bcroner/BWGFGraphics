# BWGSL (BWGF Shading Language) Specification v0.2

BWGSL source (`.bwgsl`) compiles to BWGI bytecode (`.bwgir`).

## 1. Program structure

A file holds structs and functions in any order, except that a struct may only contain structs declared above it. A function with a stage attribute is an entry point. One without is a helper that any function in the file can call. Helpers are inlined, so they cannot recurse. Comments are `//` and `/* */`.

```wgsl
struct Pair { a: f32; b: vec3; };

fn half(x: f32) -> f32 { return 0.5 * x; }

@fragment
fn main(uv: vec2) -> vec4 { return vec4(uv, half(1.0), 1.0); }
```

## 2. Stages

| Attribute | Runs | Returns |
| :--- | :--- | :--- |
| `@vertex` | once per mesh vertex and instance | `vec4` clip position, or a struct whose first field is it |
| `@fragment` | once per covered pixel | `f32`, `vec2`, `vec3` or `vec4` color |
| `@compute(x, y, z)` | workgroup size times `dispatch` counts; the size defaults to 1 | nothing |
| `@ddg_eval` | per vertex in `dispatch_ddg`, or per pixel as a surface shader | `f32` or a vector, or nothing |
| `@raygen` | once per pixel in `dispatch_rays` | `f32` or a vector color, or nothing |
| `@closesthit` | when `trace_ray` hits | `ray_payload` |
| `@miss` | when `trace_ray` does not | `ray_payload` |

Clip space has x and y from -1 to 1 with y up, and z from 0 (near) to 1 (far) after division by w. Counter-clockwise triangles face the camera.

## 3. Types

- **Scalars:** `f32`, `f16`, `i32`, `u32`, `bool`. The reference VM evaluates `f16` at `f32` precision.
- **Vectors and matrices:** `vec2`, `vec3`, `vec4`, `mat3`, `mat4`, all floating point. Matrices are column-major.
- **Composites:** your structs, and the built-in ones below. Fields are read with `.name`.

| Type | Fields |
| :--- | :--- |
| `ddg_vertex` | `position`, `normal: vec3`; `uv: vec2`; `mean_curvature: vec3`; `gaussian_curvature`, `dual_area: f32`; `index`, `patch_id`, `tex_handle`, `atomic_number: u32` |
| `ddg_halfedge` | `index`, `origin`, `target`, `next`, `twin`, `face: u32`; `cotan_weight: f32`; `vector: vec3` |
| `ddg_face` | `index`, `v0`, `v1`, `v2: u32`; `area: f32`; `normal`, `centroid: vec3` |
| `ray_desc` | `origin`, `direction: vec3`; `t_min`, `t_max: f32` |
| `ray_payload` | `color: vec4`; `hit: bool`; `t: f32`; `position`, `normal: vec3`; `uv: vec2`; `mean_curvature: vec3`; `gaussian_curvature: f32`; `prim_id: u32`; `barycentrics: vec2`; `depth: u32` |
| `accel_struct` | none; pass it to `trace_ray` |

`patch_id` is a face index. `twin` is `4294967295` on a boundary. On an interpolated `ddg_vertex`, `index` and `atomic_number` come from the nearest corner.

A type name is also a constructor: `vec4(v.xyz, 1.0)`, `vec3(0.5)` (repeats), `mat3(c0, c1, c2)` (columns), `Pair(1.0, v)`, `u32(x)`. With no arguments it gives zero. Float-to-integer conversion truncates and saturates.

There are no implicit conversions, except that an integer literal takes the type its context needs: `2 * x` works for any numeric `x`.

## 4. Statements

- `let name = value;` is constant. `var name = value;` can be reassigned. Both accept a type (`let n: u32 = 3;`), and `var name: type;` starts at zero.
- Assignment: `=`, `+=`, `-=`, `*=`, `/=`, to a variable, a field, or a swizzle without repeats (`v.xy = ...`).
- `if cond { } else if cond { } else { }`, `while cond { }`, `for (init; cond; step) { }`, `break;`, `continue;`, `return value;`. Conditions are `bool`; braces are required and parentheses are optional except in `for`.

## 5. Expressions

Operators, loosest first: `||`, `&&`, `|`, `^`, `&`, `== !=`, `< <= > >=`, `<< >>`, `+ -`, `* / %`, then unary `- !`.

- `&&` and `||` skip the right side when the left decides.
- Arithmetic is per component, and a scalar pairs with any vector. `matrix * vector`, `matrix * matrix` and `matrix * scalar` are linear algebra.
- Division and remainder by zero give zero. Integers wrap. Shifts use the low five bits of the count.
- Comparisons take scalars.
- Swizzles: up to four of `xyzw`, `rgba` or `uv`. `v[0]` and `m[2]` take literal indices; `m[2]` is a column.

## 6. Built-in functions

**Math**, per component: `abs sign floor ceil fract round sqrt inverse_sqrt exp log exp2 log2 sin cos tan asin acos atan saturate min max pow atan2 step clamp mix smoothstep fma`. `abs`, `sign`, `min`, `max` and `clamp` also take integers. `round` sends halves to even.

**Vectors and matrices:** `dot cross length distance normalize reflect transpose`. Normalizing a zero vector gives zero.

`select(if_false, if_true, condition)` picks a value.

**Scene:** `view_projection() -> mat4`, `camera_position() -> vec3`, `light_direction() -> vec3` (toward the light), `instance_id() -> u32`, `vertex_id() -> u32`.

**Resources**, where a slot is what `bind_resource` was given:

- `buffer_load(slot: u32, element: u32) -> vec4` and `buffer_store(slot: u32, element: u32, value: vec4)`. Elements are 16 bytes.
- `push_u32(i: u32)`, `push_i32(i: u32)`, `push_f32(i: u32)` read push constant word `i`.

**Discrete differential geometry:**

- `ddg_mean_curvature(v: ddg_vertex, he: ddg_halfedge) -> vec3` is H n, the cotangent Laplacian over dual area. It points outward where the surface is convex.
- `ddg_gaussian_curvature(v: ddg_vertex) -> f32` is K, the angle defect over dual area. Multiply by `v.dual_area` for the defect itself. Defects sum to 2π times the Euler characteristic.
- `ddg_cotan_weight(v: ddg_vertex, he: ddg_halfedge) -> f32` is (cot α + cot β) / 2 for the edge.
- `ddg_exterior_deriv(he: ddg_halfedge, slot: u32) -> f32` is the exterior derivative along `he` of the 0-form in a buffer: `x` at `he.target` minus `x` at `he.origin`, one element per vertex.
- `ddg_fetch_vertex(mesh: u32, id: u32) -> ddg_vertex` and `ddg_fetch_halfedge(mesh: u32, id: u32) -> ddg_halfedge`.

Both curvatures are pointwise, so they do not change when a mesh is refined. A sphere of radius r has |H n| = 1/r and K = 1/r². Dual areas are mixed Voronoi areas. Boundary vertices measure their defect from π and report zero mean curvature.

**BriansDB:**

- `bdb_decode_texel(handle: u32, uv: vec2) -> vec4` samples a texture bilinearly with repeat. If `handle` is not a texture it samples the material at slot 1, and with none bound it returns a built-in checker material.
- `bdb_fetch_ddg_patch(handle: u32, patch_id: u32) -> ddg_face` fetches one face of a mesh.

**Ray tracing:** `trace_ray(tlas: accel_struct, ray: ray_desc, payload)`, where `payload` is a `var` of type `ray_payload`. It fills every field except `color`, then runs the closest-hit or miss shader if the pipeline has one, and the payload becomes that shader's result. `depth` counts the traces above this one. At depth 8 a ray counts as a miss and runs no shader.

## 7. What entry points receive

Parameters are matched by type. An entry point may take any subset, in any order.

| Parameter | Value | Stages |
| :--- | :--- | :--- |
| `ddg_vertex` | the vertex, or the interpolated surface point | all but raygen, miss, compute |
| `ddg_halfedge` | a half-edge leaving that vertex, or leaving the nearest corner | same |
| `ddg_face` | the face | same, but not vertex |
| `ray_desc` | the current ray | raygen, closesthit, miss |
| `ray_payload` | the payload so far | closesthit, miss |
| `accel_struct` | the bound or traced mesh | all but compute |
| the vertex stage's struct | interpolated varyings; integers and bools come from the first corner | fragment, ddg_eval |
| `uv: vec2` | texture coordinate; screen position 0 to 1 in raygen | all but miss, compute |
| `pixel: vec2` | pixel center | fragment, raygen, ddg_eval as a surface shader |
| `color: vec4` | vertex color; white in the reference backend | fragment |
| `position: vec3`, `normal: vec3` | surface point | same as `ddg_vertex` |
| first `u32` | mesh handle | all but compute |
| other scalars | push constants, in order from word 0 | all but compute |
| up to three `u32` | invocation id x, y, z | compute only |

### Host side

- Slot 0 is the mesh for `draw_indexed`, slot 1 the material texture, slot 2 receives `dispatch_ddg` results (one 16-byte element per vertex), and slot 3 is the output of `dispatch_rays` outside a render pass. Buffers can use any slot not needed for these.
- A `Graphics` pipeline can hold both stages in one module or split them between `vertex_or_primary_ir` and `fragment_or_secondary_ir`. Without a vertex shader the camera transform is applied.
- With `@ddg_eval` in place of `@fragment` or `@raygen`, the returned color is lit by a built-in light.

## 8. BWGI bytecode, version 0.2

Little-endian, with no padding. `str` is a `u16` length followed by bytes.

```
module    u32 magic "BWGI", u16 major, u16 minor, u16 struct_count, u16 function_count,
          struct[], function[]
struct    str name, u16 field_count, { str name, u8 type, u32 offset, str type_name }[]
function  str name, u8 stage, u8 return_type, str return_type_name,
          u16 registers, u16 input_slots, u16 output_slots, u16 workgroup[3],
          u16 param_count, { str name, u8 type, u16 register, str type_name }[],
          u32 instruction_count, instruction[]
instruction  u16 opcode, u8 type, u16 dst, u16 src0, u16 src1, u16 src2, u32 imm   (15 bytes)
```

Registers are 128 bits. Scalars and vectors take one, matrices one per column, and composites one per field in the order section 3 lists them. Opcodes, types and swizzle masks are defined in `include/bwgf/bwgf_ir.hpp`.

`Module::deserialize` rejects other versions, unknown opcodes, registers or branch targets out of range, and trailing bytes. Opcodes `Call`, `BDBDecompressBlock` and `RTReportHit` are reserved and rejected.

## 9. BDB1 mesh files

`HalfEdgeMesh::load_bdb` reads five layouts that share the `BDB1` magic. All are little-endian.

| Layout | Written by | Recognized by |
| :--- | :--- | :--- |
| DDG manifold: 44-byte header, delta positions, faces, cotangent edges, optional atomic numbers | BDECAD, BriansAssetGenerator, `ddg_bdb_adapter.hpp`, `save_bdb` | stream type `0x0044` at byte 4 |
| Half-edge dump, version 1: explicit vertex, face and half-edge records | BWGF3DModelingTool `BriansDBBridge` | version 1 and exact size |
| Sculpt export: 12-byte header, delta positions with texture coordinates | BWGF3DModelingTool `ConformalUvAndBdbExporter` | exact size |
| Plain: 16-byte header, absolute positions | BWGFGraphics 0.5 | exact size |
| Generated: 20-byte header, absolute positions | BriansGameEngine | stream type `0x0001` and exact size |

A BriansDB media database also starts with `BDB1`. It is not a mesh, and loading one is an error.

## 10. IGDC word streams

`enqueue_bdb_dma` moves 64-bit words. A word whose top byte is `0x01` is a run, with the count in bits 55 to 40 and the value in bits 39 to 0. Any other word is a literal. `HardwareDecompress` expands runs in transit; `PassThroughCompressed` stores the stream as it is. Textures use one RGBA8 texel per word, in the low half. A mesh destination takes a whole BDB1 mesh file.

## 11. The BWGFGPU target

`gpu_codegen::compile` and `bwgslc --target=bwgfgpu` turn one `@fragment` or `@compute` entry point into instructions for BWGFGPU's shader cores (instruction set: `docs/PROGRAMMING.md` in that repository).

**Numbers.** `f32` becomes Q16.16 fixed point: steps of 1/65536, from -32768 to 32768. Constants outside that range are an error. Sums and products that leave it wrap; division, conversion and `exp2` saturate. `length` and `normalize` scale their input first, so vectors of any representable size work. `pow` of a negative base gives zero.

**Inputs.** Fragment: `uv`, `pixel`, `color`, `position`, `normal`, and scalars. `position` is the pixel's centre and its depth, in pixels (depth above 32767 reads as 32767). `normal` is the triangle's, one for all its pixels, of length 1 and turned to face the viewer: vertex normals are not interpolated. As on the reference backend, the first `u32` is the mesh handle, here always zero, and the other scalars are push constants. Compute: up to three `u32`, the invocation id.

**Memory**, as 64-bit scratchpad word addresses:

- Push constants start at `0x24000`, one per word in the low 32 bits, Q16.16 for `f32`.
- Each buffer slot needs an address, given with `Options::buffers` or `--buffer=slot=word`, and must be a constant in the shader. An element takes two words: `{y, x}` then `{w, z}`, each Q16.16.
- `bdb_decode_texel` samples the full-size level of the 64x64 texture, whatever handle it is given.

**Compute size.** Multiply the group counts by `Program::workgroup` to get the grid for `CMD_DISPATCH_COMPUTE`.

**Limits.** 1,024 instructions, 236 registers in use at once, and 65,535 instructions run per invocation. Not available: other stages, mesh geometry and curvature, camera and light values, `instance_id`, and `trace_ray`.
