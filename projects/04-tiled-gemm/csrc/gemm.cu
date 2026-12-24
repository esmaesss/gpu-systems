// 04 - Matrix multiplication (GEMM) from naive to tensor cores.
// All matrices are row-major. C[M, N] = A[M, K] @ B[K, N].
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>

namespace {

// ---------------------------------------------------------------------------
// Kernel 1: naive. One thread computes one element of C.
// Every thread reads a full row of A and a full column of B from global
// memory, so the same values are re-read from slow memory many times.
// ---------------------------------------------------------------------------
__global__ void gemm_naive_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                  float* __restrict__ C, int M, int N, int K) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;  // x -> column: neighbouring threads
    int row = blockIdx.y * blockDim.y + threadIdx.y;  // read neighbouring B/C addresses (coalesced)
    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: shared-memory tiling. A block computes a TILE x TILE piece of C.
// It walks along K in steps of TILE: all threads copy one TILE x TILE piece
// of A and of B into shared memory, wait, then each thread uses that piece
// TILE times. Each global value is now loaded once per block, not per thread.
// ---------------------------------------------------------------------------
constexpr int TILE = 32;

__global__ void gemm_tiled_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                  float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty;
    int col = blockIdx.x * TILE + tx;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += TILE) {
        // Every thread loads exactly one element of each tile (0 if outside).
        As[ty][tx] = (row < M && k0 + tx < K) ? A[row * K + k0 + tx] : 0.0f;
        Bs[ty][tx] = (k0 + ty < K && col < N) ? B[(k0 + ty) * N + col] : 0.0f;
        __syncthreads();  // tile fully loaded before anyone reads it

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();  // everyone done reading before the next tile overwrites it
    }
    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

// ---------------------------------------------------------------------------
// Kernel 3: register tiling. Each thread computes a TM x TN = 4x4 patch of C
// held in registers (the fastest memory). A block of 16x16 = 256 threads
// covers BM x BN = 64x64 outputs. Per step along K, a thread loads 4 values
// of A and 4 of B into registers and does 16 multiply-adds with them:
// more math per memory read.
// ---------------------------------------------------------------------------
constexpr int BM = 64, BN = 64, BK = 16, TM = 4, TN = 4;

__global__ void gemm_regtile_kernel(const float* __restrict__ A, const float* __restrict__ B,
                                    float* __restrict__ C, int M, int N, int K) {
    __shared__ float As[BK][BM + 4];  // stored transposed: As[k][m], +4 padding
    __shared__ float Bs[BK][BN + 4];

    int tx = threadIdx.x, ty = threadIdx.y;   // 16 x 16
    int tid = ty * 16 + tx;
    int block_row = blockIdx.y * BM;
    int block_col = blockIdx.x * BN;

    float acc[TM][TN] = {0.0f};
    float a_reg[TM], b_reg[TN];

    for (int k0 = 0; k0 < K; k0 += BK) {
        // Load A tile (BM x BK = 1024 values) and B tile (BK x BN = 1024):
        // 256 threads x 4 values each.
        for (int i = tid; i < BM * BK; i += 256) {
            int m = i / BK, k = i % BK;
            int gr = block_row + m, gk = k0 + k;
            As[k][m] = (gr < M && gk < K) ? A[gr * K + gk] : 0.0f;
        }
        for (int i = tid; i < BK * BN; i += 256) {
            int k = i / BN, n = i % BN;
            int gk = k0 + k, gc = block_col + n;
            Bs[k][n] = (gk < K && gc < N) ? B[gk * N + gc] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int i = 0; i < TM; ++i) a_reg[i] = As[k][ty * TM + i];
            #pragma unroll
            for (int j = 0; j < TN; ++j) b_reg[j] = Bs[k][tx * TN + j];
            #pragma unroll
            for (int i = 0; i < TM; ++i)
                #pragma unroll
                for (int j = 0; j < TN; ++j)
                    acc[i][j] += a_reg[i] * b_reg[j];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < TM; ++i) {
        int r = block_row + ty * TM + i;
        #pragma unroll
        for (int j = 0; j < TN; ++j) {
            int c = block_col + tx * TN + j;
            if (r < M && c < N) C[r * N + c] = acc[i][j];
        }
    }
}

// ---------------------------------------------------------------------------
// Kernel 4: tensor cores (WMMA). Tensor cores multiply small 16x16 matrix
// pieces in one instruction. Inputs are fp16, the sum is kept in fp32.
// One warp (32 threads) computes one 16x16 tile of C; a block of 4 warps
// computes 32x32. Requires M, N, K to be multiples of 16.
// ---------------------------------------------------------------------------
using namespace nvcuda;
constexpr int WM = 16, WN = 16, WK = 16;

__global__ void gemm_wmma_kernel(const half* __restrict__ A, const half* __restrict__ B,
                                 float* __restrict__ C, int M, int N, int K) {
    int warp_id = threadIdx.x / 32;           // 0..3
    int warp_row = (blockIdx.y * 2 + warp_id / 2) * WM;
    int warp_col = (blockIdx.x * 2 + warp_id % 2) * WN;
    if (warp_row >= M || warp_col >= N) return;  // whole warp exits together: safe (no __syncthreads here)

    wmma::fragment<wmma::matrix_a, WM, WN, WK, half, wmma::row_major> a_frag;
    wmma::fragment<wmma::matrix_b, WM, WN, WK, half, wmma::row_major> b_frag;
    wmma::fragment<wmma::accumulator, WM, WN, WK, float> c_frag;
    wmma::fill_fragment(c_frag, 0.0f);

    for (int k0 = 0; k0 < K; k0 += WK) {
        wmma::load_matrix_sync(a_frag, A + warp_row * K + k0, K);
        wmma::load_matrix_sync(b_frag, B + k0 * N + warp_col, N);
        wmma::mma_sync(c_frag, a_frag, b_frag, c_frag);
    }
    wmma::store_matrix_sync(C + warp_row * N + warp_col, c_frag, N, wmma::mem_row_major);
}

void check_inputs(const torch::Tensor& A, const torch::Tensor& B, c10::ScalarType dtype) {
    TORCH_CHECK(A.is_cuda() && B.is_cuda(), "A and B must be CUDA tensors");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 2, "A and B must be 2D");
    TORCH_CHECK(A.size(1) == B.size(0), "inner dimensions must match: A[M,K] @ B[K,N]");
    TORCH_CHECK(A.scalar_type() == dtype && B.scalar_type() == dtype, "wrong dtype");
}

}  // namespace

torch::Tensor gemm_fp32(torch::Tensor A, torch::Tensor B, const std::string& variant) {
    check_inputs(A, B, torch::kFloat32);
    A = A.contiguous();
    B = B.contiguous();
    const int M = A.size(0), K = A.size(1), N = B.size(1);
    auto C = torch::empty({M, N}, A.options());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();

    if (variant == "naive") {
        dim3 threads(16, 16);
        dim3 blocks((N + 15) / 16, (M + 15) / 16);
        gemm_naive_kernel<<<blocks, threads, 0, stream>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else if (variant == "tiled") {
        dim3 threads(TILE, TILE);
        dim3 blocks((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);
        gemm_tiled_kernel<<<blocks, threads, 0, stream>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else if (variant == "regtile") {
        dim3 threads(16, 16);
        dim3 blocks((N + BN - 1) / BN, (M + BM - 1) / BM);
        gemm_regtile_kernel<<<blocks, threads, 0, stream>>>(A.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(), M, N, K);
    } else {
        TORCH_CHECK(false, "unknown variant: ", variant, " (use naive, tiled or regtile)");
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}

torch::Tensor gemm_wmma(torch::Tensor A, torch::Tensor B) {
    check_inputs(A, B, torch::kFloat16);
    A = A.contiguous();
    B = B.contiguous();
    const int M = A.size(0), K = A.size(1), N = B.size(1);
    TORCH_CHECK(M % 16 == 0 && N % 16 == 0 && K % 16 == 0, "wmma path needs M, N, K divisible by 16");
    auto C = torch::empty({M, N}, A.options().dtype(torch::kFloat32));

    dim3 threads(128);  // 4 warps
    dim3 blocks((N + 31) / 32, (M + 31) / 32);
    gemm_wmma_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const half*>(A.data_ptr<at::Half>()),
        reinterpret_cast<const half*>(B.data_ptr<at::Half>()),
        C.data_ptr<float>(), M, N, K);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return C;
}
