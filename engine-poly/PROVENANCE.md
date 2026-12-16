# Vendored: PolyStrata `strata-poly` engine (Strata fork)

- Source: PolyStrata `engine/` tree, commit `88dcc0ab182b7d8c4f74eea74d8712d57bbb4d9d`
  (project 0.2.20-poly, engine 0.1.66), copied 2026-12-16.
- **The fork's own cut is engine 0.1.67** (`CMakeLists.txt`'s project version, as the main
  engine's is): 0.1.66 is the upstream base the release packages carry; from 0.1.67 the
  version numbers this tree's changes (first: the `--moe-top-k` routed-expert override,
  #9554).  `strata-poly --version` prints it, and a `--build` install stamps it (with the
  source hash) into the component's BUILD.json, so a stale binary is told from this source's.
- This is a **modifiable local fork**, not a submodule/upstream link: Strata will change
  it (first planned: port the `moe-top-k` / `--moe-topk-norm-calibration` routed-expert
  override, #9554, from Strata's `engine/src/program/generate.cpp`). Upstream sync is a
  deliberate cherry-pick. The engine choice and the measurements are in
  [docs/QWEN4_35B.md](../docs/QWEN4_35B.md) (section 16).
- Build: `cmake -S engine-poly -DSTRATA_GEOMETRY=q4_lite -DSTRATA_ENABLE_CUDA=ON
  -DSTRATA_NATIVE_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=<arch> -DSTRATA_BUILD_POLY=ON
  -DSTRATA_BUILD_TESTS=OFF` -> `strata-poly`. No ggml/llama.cpp needed.
  `strata setup --build` with poly chosen does this and installs the result as the
  component `strata-poly` (terminal/setup.py `build_poly_engine`), unless the installed
  component is already this exact source.
