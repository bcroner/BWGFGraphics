# BWGFGraphics

**Clean-Slate RISC Graphics Standard (`BWGF-SL` / `BWGF-IR`), Discrete Differential Geometry (DDG) & Walk-on-Spheres Ray-Tracing Runtime**

`BWGFGraphics` replaces legacy rasterization boilerplate with a 32-bit fixed-width RISC graphics instruction set (`DDG.COTAN`, `DDG.LAPLACE`, `DDG.CURV`, `RAY.TRACE`, `RAY.DIFF`, `WOS.STEP`, `LD.BINDLESS`) and native [BriansDB](https://github.com) (`.bdb` / `BDB1`) delta-compressed manifold serialization.

## Build & Verify

```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
./bwgf_graphics_cli --self-test
```
