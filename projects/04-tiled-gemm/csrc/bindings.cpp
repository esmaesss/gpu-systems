#include <torch/extension.h>

torch::Tensor gemm_fp32(torch::Tensor A, torch::Tensor B, const std::string& variant);
torch::Tensor gemm_wmma(torch::Tensor A, torch::Tensor B);
torch::Tensor gemm_wmma_tiled(torch::Tensor A, torch::Tensor B);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemm_fp32", &gemm_fp32, "fp32 GEMM: variant = naive | tiled | regtile");
    m.def("gemm_wmma", &gemm_wmma, "fp16 tensor-core GEMM (fp32 accumulate)");
    m.def("gemm_wmma_tiled", &gemm_wmma_tiled, "fp16 tensor-core GEMM with shared memory");
}
