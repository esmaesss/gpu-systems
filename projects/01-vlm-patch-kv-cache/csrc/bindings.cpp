#include <torch/extension.h>

torch::Tensor launch_fused_patch_tokenize(
torch::Tensor input,
torch::Tensor mean,
torch::Tensor std,
int patch_size
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
m.def(
    "fused_patch_tokenize",
    &launch_fused_patch_tokenize,
    "Fused image patch extraction and channel-wise normalization on CUDA"
);
}
