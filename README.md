# BWGFGraphics

**BWGFGraphics** is a C++20 low-level graphics API, a shader language (BWGSL) with a bytecode compiler (`bwgslc`), and a CPU reference backend that rasterizes, ray-traces and runs compute. It is the graphics layer of the BWGF stack (`BWGFGPU`, `BriansOmnibus`, `BriansTriadOS`, `BriansGameEngine`), and discrete differential geometry (DDG) is built into the language: curvature, cotangent weights and half-edges are things a shader can ask for by name.

![One mesh rendered four ways](docs/render.png)

*One mesh, four pipelines, from `bwgf_demo`. Top: `ddg_surface.bwgsl` rasterized and ray-traced. Bottom: `lit_mesh.bwgsl` (vertex and fragment shaders) and `mirror_rays.bwgsl` (raygen, closest-hit and miss shaders).*

## Build and run

Needs CMake 3.20 and a C++20 compiler. There are no other dependencies.

```bash
cmake -S . -B build
cmake --build build -j
ctest --test-dir build --output-on-failure

./build/bwgf_demo                     # writes render_3d_{raster,raytrace,lit,mirror}.ppm
./build/bwgf_demo model.bdb out       # any .bdb or .obj mesh
./build/bwgslc shaders/lit_mesh.bwgsl lit_mesh.bwgir
./build/bwgslc --dump shaders/lit_mesh.bwgsl    # read the bytecode
./build/bwgslc --target=bwgfgpu shaders/textured_glow.bwgsl textured_glow.bin   # BWGFGPU machine code
```

To use it from another project, either `add_subdirectory(BWGFGraphics)` or install it and call `find_package(BWGFGraphics 0.7)`. Link `BWGF::core`.

## A shader

```wgsl
@ddg_eval
fn main(v: ddg_vertex, he: ddg_halfedge) -> vec4 {
    let H = ddg_mean_curvature(v, he);      // H * n, from the cotangent Laplacian
    let K = ddg_gaussian_curvature(v);      // angle defect over dual area
    return vec4(0.5 + 0.1 * H, 0.5 + 0.1 * K);
}
```

The language has vectors, matrices, structs, helper functions, `if`, `while`, `for`, mutable variables and a math library. [BWGSL_SPEC.md](BWGSL_SPEC.md) covers all of it, along with the bytecode format and what each stage receives.

## What is here

| Part | Files |
| :--- | :--- |
| Host API: resources, command lists, barriers, fences, BriansDB DMA | `include/bwgf/bwgf.hpp` |
| BWGSL compiler, with errors that give line and column | `include/bwgf/bwgsl_compiler.hpp` |
| BWGI bytecode: serializer, validating reader, disassembler | `include/bwgf/bwgf_ir.hpp` |
| Half-edge meshes, curvature, BVH, `.obj` and `.bdb` files | `include/bwgf/bwgf_scene3d.hpp` |
| Reference backend and shader VM | `include/bwgf/bwgf_ref_backend.hpp` |
| IGDC word stream used by BWGFGPU's DMA engine | `include/bwgf/bwgf_igdc.hpp` |
| Code generator for BWGFGPU's shader cores | `include/bwgf/bwgf_gpu_codegen.hpp` |
| BWGF-IR, a separate header-only 32-bit RISC layer | `include/bwgf_ir.hpp`, `bwgf_risc_vm.hpp`, `bwgf_ddg_manifold.hpp`, `ddg_bdb_adapter.hpp` |

| Example shader | Shows |
| :--- | :--- |
| `ddg_surface.bwgsl` | shading by curvature |
| `lit_mesh.bwgsl` | vertex and fragment stages with varyings |
| `mirror_rays.bwgsl` | recursive reflections and shadow rays |
| `heat_step.bwgsl` | heat flow on a surface by walking half-edges |
| `fill_gradient.bwgsl` | compute writing a buffer; runs on BWGFGPU |
| `textured_glow.bwgsl` | fragment shader with a texture and a loop; runs on BWGFGPU |

## Status

The reference backend implements every shader stage and command, and it is the only backend in this repository.

- **Running on BWGFGPU.** `bwgslc --target=bwgfgpu` compiles `@fragment` and `@compute` shaders. The BWGFGPU repository runs them on its simulated hardware and compares the results with the reference VM (`make bwgsl`). A pixel there receives `uv`, `pixel` and `color`; its rasterizer does not pass on normals, positions or curvature, so shaders that use mesh geometry, the camera, or `trace_ray` are refused with an error that says why.
- **BriansDB archives.** The DMA path decodes the word-level IGDC stream BWGFGPU's hardware decodes. BriansDB's full archival codec and media databases stay in the BriansDB repository.
- **Speed.** The reference backend is single-threaded and written to be correct. Use it for tests, previews and tools.

## Changes in 0.7.0

- Code generator for BWGFGPU, and `bwgslc --target=bwgfgpu`.
- `load_bdb` reads the 20-byte-header meshes BriansGameEngine generates.
- Fragment shaders can take `color: vec4`, the vertex color. It is white in the reference backend, whose meshes have none.

## Changes in 0.6.0

- `ddg_mean_curvature` and `ddg_gaussian_curvature` return real pointwise values. Version 0.5 returned values rescaled for display, so shaders tuned to those need their own scaling; `ddg_surface.bwgsl` shows one way.
- Bytecode is version 0.2. Recompile `.bwgir` files; older ones are rejected with a message saying so.
- `load_bdb` throws on a file it cannot read. It used to return a sphere.
- `RenderTarget2D::depth` holds 0 to 1 from near to far plane, not distance.
- Recording an invalid command, or submitting to the wrong queue, now throws.

## License

[GNU AGPL-3.0](LICENSE)
