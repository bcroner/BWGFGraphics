# BWGFGraphics

**BWGFGraphics** is a zero-overhead C++20 low-level graphics API, shader language (`bwgsl`), IR bytecode compiler (`bwgslc`), and CPU reference rasterizer / 3D BVH ray-tracer built natively for `BWGFGPU`, `BriansOmnibus`, and `BriansTriadOS`.

## Key Features
- **BWGSL Shading Language & Bytecode Compiler (`bwgslc`)**: Compiles `.bwgsl` shaders with native Discrete Differential Geometry (`ddg_vertex`, `ddg_halfedge`, `ddg_face`), ray-tracing (`accel_struct`, `ray_desc`), and `BriansDB` (`BDB1` / IGDC) hardware decompression intrinsics into flat `BWGI` bytecode.
- **Zero-Translation C++20 Host Runtime (`bwgf.hpp`)**: Explicit resource barriers, multi-queue command lists (`Graphics`, `Compute`, `RayTrace`, `DMACopy`), and direct `BriansDBDMADescriptor` streaming.
- **Half-Edge DDG Geometry & 3D BVH Engine (`bwgf_scene3d.hpp`)**: Computes discrete cotangent Laplacian mean curvature normals ($H\mathbf{n}$) and angle-defect Gaussian curvature ($K$), builds 3D Bounding Volume Hierarchies, and loads `.obj` and `.bdb` (`BDB1`) meshes.
- **Reference Software Rasterizer & Ray-Tracer (`bwgf_ref_backend.hpp`)**: Executes `BWGI` bytecode on the CPU with perspective Z-buffered triangle rasterization and BVH ray-tracing with shadow rays and Fresnel reflections.

## Build & Run
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
./build/bwgslc shaders/ddg_surface.bwgsl build/ddg_surface.bwgir
./build/bwgf_demo
```
