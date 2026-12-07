#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int TILE_W = 16;
constexpr int TILE_H = 16;
constexpr int MAX_R = 8;

__device__ __forceinline__ int clamp_idx(int idx, int max_val) {
    if (idx < 0) return 0;
    if (idx >= max_val) return max_val - 1;
    return idx;
}

__global__ void horiz_conv_shared_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    const float* __restrict__ k1d,
    int batch_size,
    int channels,
    int height,
    int width,
    int radius
) {
    __shared__ float smem[TILE_H][TILE_W + 2 * MAX_R + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int out_x = blockIdx.x * TILE_W + tx;
    int out_y = blockIdx.y * TILE_H + ty;
    int b_c = blockIdx.z;

    if (b_c >= batch_size * channels || out_y >= height) {
        return;
    }

    int stride_w = TILE_W + 2 * radius;
    int base_x = blockIdx.x * TILE_W - radius;
    int flat_tid = ty * TILE_W + tx;
    int total_smem_elems = TILE_H * stride_w;
    int num_threads = TILE_W * TILE_H;

    const float* plane_in = in + b_c * height * width;
    float* plane_out = out + b_c * height * width;

    for (int i = flat_tid; i < total_smem_elems; i += num_threads) {
        int sy = i / stride_w;
        int sx = i % stride_w;
        int gy = blockIdx.y * TILE_H + sy;
        int gx = clamp_idx(base_x + sx, width);
        int cy = clamp_idx(gy, height);
        smem[sy][sx] = (sy < TILE_H) ? plane_in[cy * width + gx] : 0.0f;
    }

    __syncthreads();

    if (out_x < width && ty < TILE_H) {
        float acc = 0.0f;
        int klen = 2 * radius + 1;
        for (int t = 0; t < klen; ++t) {
            acc += smem[ty][tx + t] * k1d[t];
        }
        plane_out[out_y * width + out_x] = acc;
    }
}

__global__ void vert_conv_shared_kernel(
    const float* __restrict__ in,
    float* __restrict__ out,
    const float* __restrict__ k1d,
    int batch_size,
    int channels,
    int height,
    int width,
    int radius
) {
    __shared__ float smem[TILE_H + 2 * MAX_R][TILE_W + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int out_x = blockIdx.x * TILE_W + tx;
    int out_y = blockIdx.y * TILE_H + ty;
    int b_c = blockIdx.z;

    if (b_c >= batch_size * channels || out_x >= width) {
        return;
    }

    int stride_h = TILE_H + 2 * radius;
    int base_y = blockIdx.y * TILE_H - radius;
    int flat_tid = ty * TILE_W + tx;
    int total_smem_elems = stride_h * TILE_W;
    int num_threads = TILE_W * TILE_H;

    const float* plane_in = in + b_c * height * width;
    float* plane_out = out + b_c * height * width;

    for (int i = flat_tid; i < total_smem_elems; i += num_threads) {
        int sy = i / TILE_W;
        int sx = i % TILE_W;
        int gy = clamp_idx(base_y + sy, height);
        int gx = clamp_idx(blockIdx.x * TILE_W + sx, width);
        smem[sy][sx] = (sx < TILE_W) ? plane_in[gy * width + gx] : 0.0f;
    }

    __syncthreads();

    if (out_y < height && tx < TILE_W) {
        float acc = 0.0f;
        int klen = 2 * radius + 1;
        for (int t = 0; t < klen; ++t) {
            acc += smem[ty + t][tx] * k1d[t];
        }
        plane_out[out_y * width + out_x] = acc;
    }
}

}  // namespace

torch::Tensor launch_separable_conv2d(
    torch::Tensor input,
    torch::Tensor kernel_1d,
    int radius
) {
    TORCH_CHECK(input.is_cuda(), "input must be a CUDA tensor");
    TORCH_CHECK(kernel_1d.is_cuda(), "kernel_1d must be a CUDA tensor");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(kernel_1d.dtype() == torch::kFloat32, "kernel_1d must be float32");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W]");
    TORCH_CHECK(radius > 0 && radius <= MAX_R, "radius must be in [1, 8]");
    TORCH_CHECK(kernel_1d.numel() == 2 * radius + 1, "kernel_1d length must equal 2*radius + 1");

    input = input.contiguous();
    kernel_1d = kernel_1d.contiguous();

    const int batch_size = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));

    auto tmp = torch::empty_like(input);
    auto output = torch::empty_like(input);

    dim3 threads(TILE_W, TILE_H, 1);
    dim3 blocks(
        (width + TILE_W - 1) / TILE_W,
        (height + TILE_H - 1) / TILE_H,
        batch_size * channels
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    horiz_conv_shared_kernel<<<blocks, threads, 0, stream>>>(
        input.data_ptr<float>(),
        tmp.data_ptr<float>(),
        kernel_1d.data_ptr<float>(),
        batch_size,
        channels,
        height,
        width,
        radius
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    vert_conv_shared_kernel<<<blocks, threads, 0, stream>>>(
        tmp.data_ptr<float>(),
        output.data_ptr<float>(),
        kernel_1d.data_ptr<float>(),
        batch_size,
        channels,
        height,
        width,
        radius
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return output;
}
