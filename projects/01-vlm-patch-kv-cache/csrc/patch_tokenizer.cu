#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace {

__global__ void fused_patch_tokenize_kernel(
const float* __restrict__ input,
float* __restrict__ output,
const float* __restrict__ mean,
const float* __restrict__ inv_std,
int batch_size,
int channels,
int height,
int width,
int patch_size,
int num_patches_w,
int num_patches,
int patch_dim
) {
int idx = blockIdx.x * blockDim.x + threadIdx.x;
int total_elems = batch_size * num_patches * patch_dim;
if (idx >= total_elems) {
    return;
}

int patch_feat_idx = idx % patch_dim;
int tmp = idx / patch_dim;
int patch_idx = tmp % num_patches;
int b = tmp / num_patches;

int py = patch_idx / num_patches_w;
int px = patch_idx % num_patches_w;

int area_per_channel = patch_size * patch_size;
int c = patch_feat_idx / area_per_channel;
int rem = patch_feat_idx % area_per_channel;
int dy = rem / patch_size;
int dx = rem % patch_size;

int y = py * patch_size + dy;
int x = px * patch_size + dx;

int in_offset = ((b * channels + c) * height + y) * width + x;
float val = input[in_offset];
float normed = (val - mean[c]) * inv_std[c];

output[idx] = normed;
}

}  // namespace

torch::Tensor launch_fused_patch_tokenize(
torch::Tensor input,
torch::Tensor mean,
torch::Tensor std,
int patch_size
) {
TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
TORCH_CHECK(mean.is_cuda() && std.is_cuda(), "mean and std must be CUDA tensors");
TORCH_CHECK(input.dtype() == torch::kFloat32, "currently supports float32");
TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W]");

input = input.contiguous();
mean = mean.contiguous();
std = std.contiguous();

const int batch_size = static_cast<int>(input.size(0));
const int channels = static_cast<int>(input.size(1));
const int height = static_cast<int>(input.size(2));
const int width = static_cast<int>(input.size(3));

TORCH_CHECK(height % patch_size == 0 && width % patch_size == 0,
            "H and W must be divisible by patch_size");
TORCH_CHECK(mean.numel() == channels && std.numel() == channels,
            "mean and std must match channel count");

const int num_patches_h = height / patch_size;
const int num_patches_w = width / patch_size;
const int num_patches = num_patches_h * num_patches_w;
const int patch_dim = channels * patch_size * patch_size;

auto inv_std = 1.0f / std;
auto output = torch::empty(
    {batch_size, num_patches, patch_dim},
    input.options()
);

const int total_elems = batch_size * num_patches * patch_dim;
const int threads = 256;
const int blocks = (total_elems + threads - 1) / threads;

cudaStream_t stream = at::cuda::getCurrentCUDAStream();
fused_patch_tokenize_kernel<<<blocks, threads, 0, stream>>>(
    input.data_ptr<float>(),
    output.data_ptr<float>(),
    mean.data_ptr<float>(),
    inv_std.data_ptr<float>(),
    batch_size,
    channels,
    height,
    width,
    patch_size,
    num_patches_w,
    num_patches,
    patch_dim
);

C10_CUDA_KERNEL_LAUNCH_CHECK();
return output;
}
