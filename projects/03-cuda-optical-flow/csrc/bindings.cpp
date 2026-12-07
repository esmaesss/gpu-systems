#include <torch/extension.h>

torch::Tensor launch_lucas_kanade_flow(
    torch::Tensor prev_frame,
    torch::Tensor curr_frame,
    int win_radius,
    float eps
);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "lucas_kanade_flow",
        &launch_lucas_kanade_flow,
        "Shared-memory windowed Lucas-Kanade optical flow on CUDA"
    );
}
