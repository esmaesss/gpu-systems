#include <torch/extension.h>

torch::Tensor launch_separable_conv2d(
    torch::Tensor input,
    torch::Tensor kernel_1d,
    int radius
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "separable_conv2d",
        &launch_separable_conv2d,
        "Shared-memory tiled separable 2D convolution on CUDA"
    );
}
