#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr int TILE_W = 16;
constexpr int TILE_H = 16;
constexpr int MAX_WIN_R = 6;

__device__ __forceinline__ int clamp_idx(int idx, int max_val) {
    if (idx < 0) return 0;
    if (idx >= max_val) return max_val - 1;
    return idx;
}

__global__ void compute_derivatives_kernel(
    const float* __restrict__ prev,
    const float* __restrict__ curr,
    float* __restrict__ ix,
    float* __restrict__ iy,
    float* __restrict__ it,
    int batch_size,
    int height,
    int width
) {
    constexpr int PAD = 1;
    __shared__ float s_prev[TILE_H + 2 * PAD][TILE_W + 2 * PAD + 1];
    __shared__ float s_curr[TILE_H + 2 * PAD][TILE_W + 2 * PAD + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int gx_base = blockIdx.x * TILE_W - PAD;
    int gy_base = blockIdx.y * TILE_H - PAD;
    int b = blockIdx.z;

    if (b >= batch_size) {
        return;
    }

    int stride = TILE_W + 2 * PAD;
    int total_elems = (TILE_H + 2 * PAD) * stride;
    int tid = ty * TILE_W + tx;
    int num_threads = TILE_W * TILE_H;

    const float* p_plane = prev + b * height * width;
    const float* c_plane = curr + b * height * width;

    for (int i = tid; i < total_elems; i += num_threads) {
        int sy = i / stride;
        int sx = i % stride;
        int gy = clamp_idx(gy_base + sy, height);
        int gx = clamp_idx(gx_base + sx, width);
        int idx = gy * width + gx;
        s_prev[sy][sx] = p_plane[idx];
        s_curr[sy][sx] = c_plane[idx];
    }

    __syncthreads();

    int out_x = blockIdx.x * TILE_W + tx;
    int out_y = blockIdx.y * TILE_H + ty;
    if (out_x < width && out_y < height) {
        int sy = ty + PAD;
        int sx = tx + PAD;
        float dx_val = 0.5f * (s_prev[sy][sx + 1] - s_prev[sy][sx - 1]);
        float dy_val = 0.5f * (s_prev[sy + 1][sx] - s_prev[sy - 1][sx]);
        float dt_val = s_curr[sy][sx] - s_prev[sy][sx];

        int out_idx = (b * height + out_y) * width + out_x;
        ix[out_idx] = dx_val;
        iy[out_idx] = dy_val;
        it[out_idx] = dt_val;
    }
}

__global__ void horiz_tensor_sum_kernel(
    const float* __restrict__ ix,
    const float* __restrict__ iy,
    const float* __restrict__ it,
    float* __restrict__ h_xx,
    float* __restrict__ h_yy,
    float* __restrict__ h_xy,
    float* __restrict__ h_xt,
    float* __restrict__ h_yt,
    int batch_size,
    int height,
    int width,
    int win_radius
) {
    __shared__ float s_xx[TILE_H][TILE_W + 2 * MAX_WIN_R + 1];
    __shared__ float s_yy[TILE_H][TILE_W + 2 * MAX_WIN_R + 1];
    __shared__ float s_xy[TILE_H][TILE_W + 2 * MAX_WIN_R + 1];
    __shared__ float s_xt[TILE_H][TILE_W + 2 * MAX_WIN_R + 1];
    __shared__ float s_yt[TILE_H][TILE_W + 2 * MAX_WIN_R + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int out_x = blockIdx.x * TILE_W + tx;
    int out_y = blockIdx.y * TILE_H + ty;
    int b = blockIdx.z;

    // Only block-uniform early exits are safe before __syncthreads().
    if (b >= batch_size) {
        return;
    }

    int stride_w = TILE_W + 2 * win_radius;
    int base_x = blockIdx.x * TILE_W - win_radius;
    int tid = ty * TILE_W + tx;
    int num_threads = TILE_W * TILE_H;
    int total_elems = TILE_H * stride_w;

    int plane_offset = b * height * width;
    const float* p_ix = ix + plane_offset;
    const float* p_iy = iy + plane_offset;
    const float* p_it = it + plane_offset;

    for (int i = tid; i < total_elems; i += num_threads) {
        int sy = i / stride_w;
        int sx = i % stride_w;
        int gy = clamp_idx(blockIdx.y * TILE_H + sy, height);
        int gx = clamp_idx(base_x + sx, width);
        int idx = gy * width + gx;

        float vx = p_ix[idx];
        float vy = p_iy[idx];
        float vt = p_it[idx];

        s_xx[sy][sx] = vx * vx;
        s_yy[sy][sx] = vy * vy;
        s_xy[sy][sx] = vx * vy;
        s_xt[sy][sx] = vx * vt;
        s_yt[sy][sx] = vy * vt;
    }

    __syncthreads();

    if (out_x < width && out_y < height) {
        float sum_xx = 0.0f;
        float sum_yy = 0.0f;
        float sum_xy = 0.0f;
        float sum_xt = 0.0f;
        float sum_yt = 0.0f;

        int klen = 2 * win_radius + 1;
        for (int t = 0; t < klen; ++t) {
            sum_xx += s_xx[ty][tx + t];
            sum_yy += s_yy[ty][tx + t];
            sum_xy += s_xy[ty][tx + t];
            sum_xt += s_xt[ty][tx + t];
            sum_yt += s_yt[ty][tx + t];
        }

        int out_idx = plane_offset + out_y * width + out_x;
        h_xx[out_idx] = sum_xx;
        h_yy[out_idx] = sum_yy;
        h_xy[out_idx] = sum_xy;
        h_xt[out_idx] = sum_xt;
        h_yt[out_idx] = sum_yt;
    }
}

__global__ void vert_sum_and_solve_kernel(
    const float* __restrict__ h_xx,
    const float* __restrict__ h_yy,
    const float* __restrict__ h_xy,
    const float* __restrict__ h_xt,
    const float* __restrict__ h_yt,
    float* __restrict__ flow_out,
    int batch_size,
    int height,
    int width,
    int win_radius,
    float eps
) {
    __shared__ float s_xx[TILE_H + 2 * MAX_WIN_R][TILE_W + 1];
    __shared__ float s_yy[TILE_H + 2 * MAX_WIN_R][TILE_W + 1];
    __shared__ float s_xy[TILE_H + 2 * MAX_WIN_R][TILE_W + 1];
    __shared__ float s_xt[TILE_H + 2 * MAX_WIN_R][TILE_W + 1];
    __shared__ float s_yt[TILE_H + 2 * MAX_WIN_R][TILE_W + 1];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int out_x = blockIdx.x * TILE_W + tx;
    int out_y = blockIdx.y * TILE_H + ty;
    int b = blockIdx.z;

    // Only block-uniform early exits are safe before __syncthreads().
    if (b >= batch_size) {
        return;
    }

    int stride_h = TILE_H + 2 * win_radius;
    int base_y = blockIdx.y * TILE_H - win_radius;
    int tid = ty * TILE_W + tx;
    int num_threads = TILE_W * TILE_H;
    int total_elems = stride_h * TILE_W;

    int plane_offset = b * height * width;

    for (int i = tid; i < total_elems; i += num_threads) {
        int sy = i / TILE_W;
        int sx = i % TILE_W;
        int gy = clamp_idx(base_y + sy, height);
        int col_x = clamp_idx(blockIdx.x * TILE_W + sx, width);
        int idx = plane_offset + gy * width + col_x;

        s_xx[sy][sx] = h_xx[idx];
        s_yy[sy][sx] = h_yy[idx];
        s_xy[sy][sx] = h_xy[idx];
        s_xt[sy][sx] = h_xt[idx];
        s_yt[sy][sx] = h_yt[idx];
    }

    __syncthreads();

    if (out_x < width && out_y < height) {
        float sum_xx = 0.0f;
        float sum_yy = 0.0f;
        float sum_xy = 0.0f;
        float sum_xt = 0.0f;
        float sum_yt = 0.0f;

        int klen = 2 * win_radius + 1;
        for (int t = 0; t < klen; ++t) {
            sum_xx += s_xx[ty + t][tx];
            sum_yy += s_yy[ty + t][tx];
            sum_xy += s_xy[ty + t][tx];
            sum_xt += s_xt[ty + t][tx];
            sum_yt += s_yt[ty + t][tx];
        }

        // Scale-invariant conditioning test: det / trace^2 lies in [0, 0.25]
        // regardless of intensity range, contrast or window size. Small values
        // mean an edge (aperture problem) or flat region -> flow is unobservable.
        float det = sum_xx * sum_yy - sum_xy * sum_xy;
        float tr = sum_xx + sum_yy;
        float u = 0.0f;
        float v = 0.0f;
        if (tr > 1e-12f && det > eps * tr * tr) {
            float inv_det = 1.0f / det;
            u = inv_det * (-sum_yy * sum_xt + sum_xy * sum_yt);
            v = inv_det * (sum_xy * sum_xt - sum_xx * sum_yt);
        }

        int flow_plane_stride = 2 * height * width;
        int base_out = b * flow_plane_stride + out_y * width + out_x;
        flow_out[base_out] = u;
        flow_out[base_out + height * width] = v;
    }
}

}  // namespace

torch::Tensor launch_lucas_kanade_flow(
    torch::Tensor prev_frame,
    torch::Tensor curr_frame,
    int win_radius,
    float eps
) {
    TORCH_CHECK(prev_frame.is_cuda() && curr_frame.is_cuda(), "frames must be CUDA tensors");
    TORCH_CHECK(prev_frame.sizes() == curr_frame.sizes(), "prev_frame and curr_frame must have identical shapes");
    TORCH_CHECK(prev_frame.dtype() == torch::kFloat32 && curr_frame.dtype() == torch::kFloat32, "frames must be float32");
    TORCH_CHECK(prev_frame.dim() == 4 && prev_frame.size(1) == 1, "expected frames with shape [B, 1, H, W]");
    TORCH_CHECK(win_radius >= 1 && win_radius <= MAX_WIN_R, "win_radius must be in [1, 6]");

    prev_frame = prev_frame.contiguous();
    curr_frame = curr_frame.contiguous();

    const int batch_size = static_cast<int>(prev_frame.size(0));
    const int height = static_cast<int>(prev_frame.size(2));
    const int width = static_cast<int>(prev_frame.size(3));

    auto opts = prev_frame.options();
    auto ix = torch::empty({batch_size, height, width}, opts);
    auto iy = torch::empty({batch_size, height, width}, opts);
    auto it = torch::empty({batch_size, height, width}, opts);

    auto h_xx = torch::empty({batch_size, height, width}, opts);
    auto h_yy = torch::empty({batch_size, height, width}, opts);
    auto h_xy = torch::empty({batch_size, height, width}, opts);
    auto h_xt = torch::empty({batch_size, height, width}, opts);
    auto h_yt = torch::empty({batch_size, height, width}, opts);

    auto flow_out = torch::empty({batch_size, 2, height, width}, opts);

    dim3 threads(TILE_W, TILE_H, 1);
    dim3 blocks(
        (width + TILE_W - 1) / TILE_W,
        (height + TILE_H - 1) / TILE_H,
        batch_size
    );

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    compute_derivatives_kernel<<<blocks, threads, 0, stream>>>(
        prev_frame.data_ptr<float>(),
        curr_frame.data_ptr<float>(),
        ix.data_ptr<float>(),
        iy.data_ptr<float>(),
        it.data_ptr<float>(),
        batch_size,
        height,
        width
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    horiz_tensor_sum_kernel<<<blocks, threads, 0, stream>>>(
        ix.data_ptr<float>(),
        iy.data_ptr<float>(),
        it.data_ptr<float>(),
        h_xx.data_ptr<float>(),
        h_yy.data_ptr<float>(),
        h_xy.data_ptr<float>(),
        h_xt.data_ptr<float>(),
        h_yt.data_ptr<float>(),
        batch_size,
        height,
        width,
        win_radius
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    vert_sum_and_solve_kernel<<<blocks, threads, 0, stream>>>(
        h_xx.data_ptr<float>(),
        h_yy.data_ptr<float>(),
        h_xy.data_ptr<float>(),
        h_xt.data_ptr<float>(),
        h_yt.data_ptr<float>(),
        flow_out.data_ptr<float>(),
        batch_size,
        height,
        width,
        win_radius,
        eps
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return flow_out;
}
