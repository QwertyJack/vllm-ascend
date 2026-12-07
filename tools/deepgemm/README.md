# Building DeepGEMM on Ascend 950

The standard vLLM Ascend build fetches a pinned DeepGEMM-Ascend revision and
builds it with the dependency's native Torch extension. The resulting wheel
contains `vllm_ascend.third_party.deep_gemm`, including the extension and the
headers needed by the device JIT. The same package is staged in editable builds.
The pin and CMake target live in
[`deepgemm.cmake`](../../cmake/external_projects/deepgemm.cmake).

Install with `pip install '.[deepgemm]'` or `pip install -e '.[deepgemm]'` from the repository root
in a supported 950 Torch/CANN build environment. For a local checkout, set
`DEEPGEMM_SRC_DIR` to its path and initialize its `third-party/deep-jit` and
`third-party/magic_enum` submodules. `FETCHCONTENT_BASE_DIR` controls the default
download directory.

The build applies `patches/paged-sparse-mqa-core-count.patch` to a private
source copy. This extends the pinned revision's paged sparse MQA scheduler
beyond 64 AIV ranges so C1 decode can use all 36 AICs on Ascend 950DT.
Both the host extension and packaged JIT headers use the patched copy;
`DEEPGEMM_SRC_DIR` is left unchanged. Remove this patch when the upstream
DeepGEMM-Ascend pin includes the dynamic range scan and capacity checks.

The A5 Dockerfiles install GCC with C++20 `<format>` support and elfutils headers.
An explicit `CXX` overrides automatic compiler selection for DeepGEMM. The
native setup generates Python stubs using the two parser packages in
`tools/deepgemm/requirements-build.txt`. Isolated A5 native builds request these
automatically. With `--no-build-isolation`, install them first using
`pip install -r tools/deepgemm/requirements-build.txt`.

Run `python tools/deepgemm/verify_install.py` to check the installed extension
and JIT headers.

## Paged sparse MQA validation

On Ascend 950, run the regression and BS=64 microbenchmark against the built
package:

```bash
python -m pytest -q tests/e2e/nightly/single_node/ops/singlecard_ops/test_deepgemm_paged_sparse_mqa.py
python tests/e2e/nightly/single_node/ops/singlecard_ops/benchmark_deepgemm_paged_sparse_mqa.py --cores 32 --output core32.json
python tests/e2e/nightly/single_node/ops/singlecard_ops/benchmark_deepgemm_paged_sparse_mqa.py --cores 36 --output core36.json
```

The benchmark uses FP4, 32 query heads, head dimension 128, sparse block size 8,
page size 128, and 2048 candidate blocks. It checks FIRST and REUSE against a CPU
reference, then records NPU graph timings for metadata preparation, FIRST
(including KV preparation), REUSE, and preparation + FIRST. Each result is the
median of seven samples of 100 calls with repeated inputs and warm caches.
Compare separate baseline and patched builds using separate JIT cache directories.
