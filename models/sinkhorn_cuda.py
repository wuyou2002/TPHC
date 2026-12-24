"""Warp-shuffle 100%-register CUDA Sinkhorn-Knopp (N=4 & N=8, exact forward +
exact reverse-replay backward, zero shared memory, zero extra saved tensors).

Inspired by open-source mHC.cu warp-level kernels:
- N=4: 4 consecutive lanes per 4x4 matrix (8 matrices per warp)
- N=8: 8 consecutive lanes per 8x8 matrix (4 matrices per warp)
- Backward reparameterizes Z = G * A (log-space gradient) so each normalization
  step backward is simply Z <- Z - A * sum_d(Z), unscaling A <- A * scale in
  registers with 0 extra tensors saved from forward.
- Registered via torch.library.custom_op + register_autograd so
  torch.compile(mode="max-autotune") traces with 0 graph breaks and captures
  directly into CUDA Graphs.
"""
import fcntl
import os
import torch
import torch.nn.functional as F

_EXT = None
_OPS_REGISTERED = False

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

template <typename T>
__device__ __forceinline__ float to_f32(T v) { return static_cast<float>(v); }
template <typename T>
__device__ __forceinline__ T from_f32(float v) { return static_cast<T>(v); }

__device__ __forceinline__ float warp4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    return v;
}
__device__ __forceinline__ float warp4_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 1);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    return v;
}

__device__ __forceinline__ float warp8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, 4));
    return v;
}
__device__ __forceinline__ float warp8_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 1);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    return v;
}

// ---------------- N = 4 (4 threads per 4x4 matrix) ----------------

template <typename scalar_t, int ITERS>
__global__ void sinkhorn_fwd_n4_kernel(
    const scalar_t* __restrict__ X,
    scalar_t* __restrict__ Y,
    int64_t T
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t mat_idx = tid >> 2;
    int lane = threadIdx.x & 3;
    bool valid = mat_idx < T;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int64_t base = mat_idx * 16 + lane * 4;
    if (valid) {
        a0 = to_f32(X[base + 0]);
        a1 = to_f32(X[base + 1]);
        a2 = to_f32(X[base + 2]);
        a3 = to_f32(X[base + 3]);
    }

    float m0 = warp4_max(a0);
    float m1 = warp4_max(a1);
    float m2 = warp4_max(a2);
    float m3 = warp4_max(a3);

    a0 = expf(a0 - m0);
    a1 = expf(a1 - m1);
    a2 = expf(a2 - m2);
    a3 = expf(a3 - m3);

    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        float c0 = fmaxf(warp4_sum(a0), 1e-12f);
        float c1 = fmaxf(warp4_sum(a1), 1e-12f);
        float c2 = fmaxf(warp4_sum(a2), 1e-12f);
        float c3 = fmaxf(warp4_sum(a3), 1e-12f);
        a0 /= c0; a1 /= c1; a2 /= c2; a3 /= c3;

        float r = fmaxf(a0 + a1 + a2 + a3, 1e-12f);
        float r_inv = 1.0f / r;
        a0 *= r_inv; a1 *= r_inv; a2 *= r_inv; a3 *= r_inv;
    }

    if (valid) {
        Y[base + 0] = from_f32<scalar_t>(a0);
        Y[base + 1] = from_f32<scalar_t>(a1);
        Y[base + 2] = from_f32<scalar_t>(a2);
        Y[base + 3] = from_f32<scalar_t>(a3);
    }
}

template <typename scalar_t, int ITERS>
__global__ void sinkhorn_bwd_n4_kernel(
    const scalar_t* __restrict__ X,
    const scalar_t* __restrict__ dY,
    scalar_t* __restrict__ dX,
    int64_t T
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t mat_idx = tid >> 2;
    int lane = threadIdx.x & 3;
    int group_base = (threadIdx.x & 31) & ~3;
    bool valid = mat_idx < T;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    float g0 = 0.f, g1 = 0.f, g2 = 0.f, g3 = 0.f;
    int64_t base = mat_idx * 16 + lane * 4;
    if (valid) {
        a0 = to_f32(X[base + 0]); a1 = to_f32(X[base + 1]);
        a2 = to_f32(X[base + 2]); a3 = to_f32(X[base + 3]);
        g0 = to_f32(dY[base + 0]); g1 = to_f32(dY[base + 1]);
        g2 = to_f32(dY[base + 2]); g3 = to_f32(dY[base + 3]);
    }

    float m0 = warp4_max(a0); float m1 = warp4_max(a1);
    float m2 = warp4_max(a2); float m3 = warp4_max(a3);
    a0 = expf(a0 - m0); a1 = expf(a1 - m1);
    a2 = expf(a2 - m2); a3 = expf(a3 - m3);

    float c_saved[ITERS];
    float r_saved[ITERS];

    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        float c0 = fmaxf(warp4_sum(a0), 1e-12f);
        float c1 = fmaxf(warp4_sum(a1), 1e-12f);
        float c2 = fmaxf(warp4_sum(a2), 1e-12f);
        float c3 = fmaxf(warp4_sum(a3), 1e-12f);
        c_saved[k] = (lane == 0) ? c0 : ((lane == 1) ? c1 : ((lane == 2) ? c2 : c3));
        a0 /= c0; a1 /= c1; a2 /= c2; a3 /= c3;

        float r = fmaxf(a0 + a1 + a2 + a3, 1e-12f);
        r_saved[k] = r;
        float r_inv = 1.0f / r;
        a0 *= r_inv; a1 *= r_inv; a2 *= r_inv; a3 *= r_inv;
    }

    float z0 = g0 * a0, z1 = g1 * a1, z2 = g2 * a2, z3 = g3 * a3;

    #pragma unroll
    for (int k = ITERS - 1; k >= 0; --k) {
        float r = r_saved[k];
        float zs = (r > 1e-12f) ? (z0 + z1 + z2 + z3) : 0.0f;
        z0 -= a0 * zs; z1 -= a1 * zs; z2 -= a2 * zs; z3 -= a3 * zs;
        a0 *= r; a1 *= r; a2 *= r; a3 *= r;

        float cs = c_saved[k];
        float c0 = __shfl_sync(0xffffffff, cs, group_base + 0);
        float c1 = __shfl_sync(0xffffffff, cs, group_base + 1);
        float c2 = __shfl_sync(0xffffffff, cs, group_base + 2);
        float c3 = __shfl_sync(0xffffffff, cs, group_base + 3);

        float zc0 = (c0 > 1e-12f) ? warp4_sum(z0) : 0.0f;
        float zc1 = (c1 > 1e-12f) ? warp4_sum(z1) : 0.0f;
        float zc2 = (c2 > 1e-12f) ? warp4_sum(z2) : 0.0f;
        float zc3 = (c3 > 1e-12f) ? warp4_sum(z3) : 0.0f;

        z0 -= a0 * zc0; z1 -= a1 * zc1; z2 -= a2 * zc2; z3 -= a3 * zc3;
        a0 *= c0; a1 *= c1; a2 *= c2; a3 *= c3;
    }

    if (valid) {
        dX[base + 0] = from_f32<scalar_t>(z0);
        dX[base + 1] = from_f32<scalar_t>(z1);
        dX[base + 2] = from_f32<scalar_t>(z2);
        dX[base + 3] = from_f32<scalar_t>(z3);
    }
}

// ---------------- N = 8 (8 threads per 8x8 matrix) ----------------

template <typename scalar_t, int ITERS>
__global__ void sinkhorn_fwd_n8_kernel(
    const scalar_t* __restrict__ X,
    scalar_t* __restrict__ Y,
    int64_t T
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t mat_idx = tid >> 3;
    int lane = threadIdx.x & 7;
    bool valid = mat_idx < T;

    float a[8];
    int64_t base = mat_idx * 64 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        a[j] = valid ? to_f32(X[base + j]) : 0.f;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float m = warp8_max(a[j]);
        a[j] = expf(a[j] - m);
    }

    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float c = fmaxf(warp8_sum(a[j]), 1e-12f);
            a[j] /= c;
        }
        float r = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) r += a[j];
        float r_inv = 1.0f / fmaxf(r, 1e-12f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] *= r_inv;
    }

    if (valid) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            Y[base + j] = from_f32<scalar_t>(a[j]);
        }
    }
}

template <typename scalar_t, int ITERS>
__global__ void sinkhorn_bwd_n8_kernel(
    const scalar_t* __restrict__ X,
    const scalar_t* __restrict__ dY,
    scalar_t* __restrict__ dX,
    int64_t T
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t mat_idx = tid >> 3;
    int lane = threadIdx.x & 7;
    int group_base = (threadIdx.x & 31) & ~7;
    bool valid = mat_idx < T;

    float a[8], g[8];
    int64_t base = mat_idx * 64 + lane * 8;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        a[j] = valid ? to_f32(X[base + j]) : 0.f;
        g[j] = valid ? to_f32(dY[base + j]) : 0.f;
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float m = warp8_max(a[j]);
        a[j] = expf(a[j] - m);
    }

    float c_saved[ITERS];
    float r_saved[ITERS];

    #pragma unroll
    for (int k = 0; k < ITERS; ++k) {
        float c_mine = 1.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float c = fmaxf(warp8_sum(a[j]), 1e-12f);
            if (lane == j) c_mine = c;
            a[j] /= c;
        }
        c_saved[k] = c_mine;

        float r = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) r += a[j];
        r = fmaxf(r, 1e-12f);
        r_saved[k] = r;
        float r_inv = 1.0f / r;
        #pragma unroll
        for (int j = 0; j < 8; ++j) a[j] *= r_inv;
    }

    float z[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) z[j] = g[j] * a[j];

    #pragma unroll
    for (int k = ITERS - 1; k >= 0; --k) {
        float r = r_saved[k];
        float zs = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) zs += z[j];
        if (r <= 1e-12f) zs = 0.f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            z[j] -= a[j] * zs;
            a[j] *= r;
        }

        float cs = c_saved[k];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float c = __shfl_sync(0xffffffff, cs, group_base + j);
            float zc = (c > 1e-12f) ? warp8_sum(z[j]) : 0.0f;
            z[j] -= a[j] * zc;
            a[j] *= c;
        }
    }

    if (valid) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            dX[base + j] = from_f32<scalar_t>(z[j]);
        }
    }
}

torch::Tensor sinkhorn_fwd_cuda(torch::Tensor x) {
    auto x_c = x.contiguous();
    auto y = torch::empty_like(x_c);
    int64_t N = x_c.size(-1);
    int64_t T = x_c.numel() / (N * N);
    const int threads = 256;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (N == 4) {
        int blocks = static_cast<int>((T * 4 + threads - 1) / threads);
        AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, x_c.scalar_type(), "sinkhorn_fwd_n4", [&] {
            sinkhorn_fwd_n4_kernel<scalar_t, 20><<<blocks, threads, 0, stream>>>(
                x_c.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), T);
        });
    } else if (N == 8) {
        int blocks = static_cast<int>((T * 8 + threads - 1) / threads);
        AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, x_c.scalar_type(), "sinkhorn_fwd_n8", [&] {
            sinkhorn_fwd_n8_kernel<scalar_t, 20><<<blocks, threads, 0, stream>>>(
                x_c.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), T);
        });
    } else {
        TORCH_CHECK(false, "sinkhorn_fwd_cuda only supports N=4 or N=8");
    }
    return y;
}

torch::Tensor sinkhorn_bwd_cuda(torch::Tensor x, torch::Tensor dy) {
    auto x_c = x.contiguous();
    auto dy_c = dy.contiguous();
    auto dx = torch::empty_like(x_c);
    int64_t N = x_c.size(-1);
    int64_t T = x_c.numel() / (N * N);
    const int threads = 256;
    auto stream = at::cuda::getCurrentCUDAStream();
    if (N == 4) {
        int blocks = static_cast<int>((T * 4 + threads - 1) / threads);
        AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, x_c.scalar_type(), "sinkhorn_bwd_n4", [&] {
            sinkhorn_bwd_n4_kernel<scalar_t, 20><<<blocks, threads, 0, stream>>>(
                x_c.data_ptr<scalar_t>(), dy_c.data_ptr<scalar_t>(), dx.data_ptr<scalar_t>(), T);
        });
    } else if (N == 8) {
        int blocks = static_cast<int>((T * 8 + threads - 1) / threads);
        AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, x_c.scalar_type(), "sinkhorn_bwd_n8", [&] {
            sinkhorn_bwd_n8_kernel<scalar_t, 20><<<blocks, threads, 0, stream>>>(
                x_c.data_ptr<scalar_t>(), dy_c.data_ptr<scalar_t>(), dx.data_ptr<scalar_t>(), T);
        });
    } else {
        TORCH_CHECK(false, "sinkhorn_bwd_cuda only supports N=4 or N=8");
    }
    return dx;
}
"""

_CPP_SRC = """
torch::Tensor sinkhorn_fwd_cuda(torch::Tensor x);
torch::Tensor sinkhorn_bwd_cuda(torch::Tensor x, torch::Tensor dy);
"""


def _get_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load_inline

    build_dir = "/tmp/tphc_sinkhorn_cuda_ext"
    os.makedirs(build_dir, exist_ok=True)
    lock_path = "/tmp/tphc_sinkhorn_cuda_ext.lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            _EXT = load_inline(
                name="tphc_sinkhorn_cuda_ext",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=["sinkhorn_fwd_cuda", "sinkhorn_bwd_cuda"],
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                build_directory=build_dir,
                verbose=False,
            )
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
    return _EXT


@torch.library.custom_op("tphc::sinkhorn_cuda_fwd", mutates_args=())
def _sk_fwd(x: torch.Tensor) -> torch.Tensor:
    return _get_ext().sinkhorn_fwd_cuda(x)


@_sk_fwd.register_fake
def _(x: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


@torch.library.custom_op("tphc::sinkhorn_cuda_bwd", mutates_args=())
def _sk_bwd(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    return _get_ext().sinkhorn_bwd_cuda(x, dy)


@_sk_bwd.register_fake
def _(x: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(x)


def _setup(ctx, inputs, output):
    (x,) = inputs
    ctx.save_for_backward(x)


def _bwd(ctx, grad_y):
    (x,) = ctx.saved_tensors
    return _sk_bwd(x, grad_y)


torch.library.register_autograd("tphc::sinkhorn_cuda_fwd", _bwd, setup_context=_setup)


def warmup_sinkhorn_cuda() -> None:
    """Pre-compile/load the CUDA extension outside CUDA graph capture."""
    if torch.cuda.is_available() and os.environ.get("TPHC_DISABLE_CUDA_SINKHORN", "0") != "1":
        _get_ext()


def sinkhorn_knopps_cuda(log_alpha: torch.Tensor, iters: int = 20) -> torch.Tensor:
    """Drop-in replacement for sinkhorn_knopps(log_alpha, iters=20).
    Uses warp-shuffle register-only CUDA kernel for CUDA N in {4, 8}, iters==20,
    and falls back to exact PyTorch implementation otherwise.
    Set TPHC_DISABLE_CUDA_SINKHORN=1 to force the pure-PyTorch fallback.
    """
    if (
        iters == 20
        and log_alpha.is_cuda
        and log_alpha.ndim >= 2
        and log_alpha.shape[-1] == log_alpha.shape[-2]
        and log_alpha.shape[-1] in (4, 8)
        and log_alpha.dtype in (torch.float32, torch.bfloat16, torch.float16)
        and os.environ.get("TPHC_DISABLE_CUDA_SINKHORN", "0") != "1"
    ):
        return torch.ops.tphc.sinkhorn_cuda_fwd(log_alpha)

    dtype = log_alpha.dtype
    log_alpha = log_alpha.float()
    log_alpha = log_alpha - log_alpha.amax(dim=-2, keepdim=True).detach()
    alpha = log_alpha.exp()
    for _ in range(iters):
        alpha = F.normalize(alpha, p=1, dim=-2)
        alpha = F.normalize(alpha, p=1, dim=-1)
    return alpha.to(dtype)
