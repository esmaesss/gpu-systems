// Kernel 5: tensor cores + shared memory.
// A block of 16 warps computes a 64x64 tile of C.
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

using namespace nvcuda;

namespace {

constexpr int BLK = 64;       // a block computes 64x64 values of C
constexpr int STEP = 32;      // values of K loaded per step
constexpr int THREADS = 512;  // 16 warps x 32 threads

__global__ void gemm_wmma_tiled_kernel(const half* __restrict__ A, const half* __restrict__ B,
                                       float* __restrict__ C, int M, int N, int K) {
    __shared__ __align__(16) half As[BLK][STEP];
    __shared__ __align__(16) half Bs[STEP][BLK];

    int warp_id = threadIdx.x / 32;       // 0..15
    int tile_row = (warp_id / 4) * 16;    // 0, 16, 32, 48
    int tile_col = (warp_id % 4) * 16;
    int block_row = blockIdx.y * BLK;
    int block_col = blockIdx.x * BLK;

    // Each thread copies 4 neighbouring halfs (8 bytes) at once.
    int i = threadIdx.x * 4;
    int am = i / STEP, ak = i % STEP;     // position in As
    int bk = i / BLK, bn = i % BLK;       // position in Bs

    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k0 = 0; k0 < K; k0 += STEP) {
        float2 a4 = make_float2(0.0f, 0.0f);
        float2 b4 = make_float2(0.0f, 0.0f);
        int ar = block_row + am, ac = k0 + ak;
        int br = k0 + bk, bc = block_col + bn;
        if (ar < M && ac < K) a4 = *(const float2*)&A[ar * K + ac];
        if (br < K && bc < N) b4 = *(const float2*)&B[br * N + bc];
        *(float2*)&As[am][ak] = a4;
        *(float2*)&Bs[bk][bn] = b4;
        __syncthreads();   // wait until the tiles are full

        for (int k = 0; k < STEP; k += 16) {
            wmma::load_matrix_sync(a_frag, &As[tile_row][k], STEP);
            wmma::load_matrix_sync(b_frag, &Bs[k][tile_col], BLK);
            wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
        }
        __syncthreads();   // wait until everyone has finished reading
    }

    int row = block_row + tile_row, col = block_col + tile_col;
    if (row < M && col < N)
        wmma::store_matrix_sync(C + row * N + col, c_frag, N, wmma::mem_row_major);
}

}  // namespace

torch::Tensor gemm_wmma_tiled(torch::Tensor A, torch::Tensor B) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A and B must be 2D");
    TORCH_CHECK(A.size(1) == B.size(0), "inner dimensions must match");
    TORCH_CHECK(A.scalar_type() == torch::kFloat16 && B.scalar_type() == torch::kFloat16, "A and B must be fp16");
    A = A.contiguous();
    B = B.contiguous();
    const int M = A.size(0), K = A.size(1), N = B.size(1);
    TORCH_CHECK(M % 16 == 0 && N % 16 == 0 && K % 16 == 0, "M, N, K must be divisible by 16");
    auto C = torch::empty({M, N}, A.options().dtype(torch::kFloat32));

    dim3 threads(THREADS);
    dim3 blocks((N + BLK - 1) / BLK, (M + BLK - 1) / BLK);
    gemm_wmma_tiled_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(A.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(B.data_ptr<at::Half>()),
        C.data_ptr<float>(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}
