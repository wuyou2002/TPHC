"""Fused vectorized CUDA kernels for Hyper-Connections (mHC4, TPHC4, TPHC8, TPHC16), v6:
1. hc_pre_mix_rmsnorm / hc_pre_mix_rmsnorm_accum (supports N in {4, 8, 16}, G in {1, 4}):
   - Forward: 128-bit vectorized (8x bf16) single-pass PreMix + RMSNorm.
   - Backward: ZERO-ATOMIC persistent-CTA BF16x8 kernel (for H<=4096) where each
     CTA accumulates d_norm_w in registers across its assigned tokens and writes
     one coalesced non-atomic float4 row (no memset, no atomic contention!), and
     in _accum mode fuses d_res_out = d_res_in + d_res_pre directly in registers.
2. hc_post_res_mix / hc_post_res_mix_inv (dense N=4) and
   hc_post_res_mix_sparse_inv (sparse N in {8, 16}, U=4, G=4):
   - Single-pass 128-bit ResMapping + PostMapping + sparse writeback (identity
     copy for the N-4 untouched streams, ZERO scatter_mat/mask intermediates!),
     computing next sublayer's N*H-wide inv_rms(out) in registers (0 extra HBM read).
3. hc_norm_gate_proj (dense N=4) and hc_norm_gate_proj_sparse (sparse N in {8, 16}, U=4):
   - Uses pre-merged contiguous gate weights + precomputed inv_rms with exact
     analytical inv_rms backward, 128-bit add_gamma_res + in-place cuBLAS Tensor
     Core addmm_ (+ in-place sparse4 add for N>4), eliminating all aten::add_
     and Memcpy DtoD!
"""
import fcntl
import os
import torch
import torch.nn.functional as F

_EXT = None

_CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <c10/cuda/CUDAStream.h>

template <typename T>
__device__ __forceinline__ float to_f32(T v) { return static_cast<float>(v); }
template <typename T>
__device__ __forceinline__ T from_f32(float v) { return static_cast<T>(v); }

struct __align__(16) bf16x8 {
    __nv_bfloat162 v[4];
};

__device__ __forceinline__ float warp_sum(float v) {
    v += __shfl_xor_sync(0xffffffff, v, 16);
    v += __shfl_xor_sync(0xffffffff, v, 8);
    v += __shfl_xor_sync(0xffffffff, v, 4);
    v += __shfl_xor_sync(0xffffffff, v, 2);
    v += __shfl_xor_sync(0xffffffff, v, 1);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v, float* smem) {
    int lane = threadIdx.x & 31;
    int wid = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    float out = (threadIdx.x < 8) ? smem[threadIdx.x] : 0.f;
    if (wid == 0) {
        out += __shfl_xor_sync(0xffffffff, out, 4);
        out += __shfl_xor_sync(0xffffffff, out, 2);
        out += __shfl_xor_sync(0xffffffff, out, 1);
        if (lane == 0) smem[0] = out;
    }
    __syncthreads();
    return smem[0];
}

// ============================================================================
// 1A. Vectorized BF16 PreMix + RMSNorm Forward (N=4 specialized + N=8,16 general)
// ============================================================================

template <int G>
__global__ void pre_mix_rmsnorm_fwd_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ g_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int64_t T, int64_t H, float eps, bool group_first
) {
    int64_t t = blockIdx.x;
    int g = blockIdx.y;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float smem[8];

    const int64_t gp_base = (t * G + g) * 4;
    float g0 = __bfloat162float(g_pre[gp_base + 0]);
    float g1 = __bfloat162float(g_pre[gp_base + 1]);
    float g2 = __bfloat162float(g_pre[gp_base + 2]);
    float g3 = __bfloat162float(g_pre[gp_base + 3]);

    const bf16x8* r0_ptr = reinterpret_cast<const bf16x8*>(res + (t * 4 + 0) * H);
    const bf16x8* r1_ptr = reinterpret_cast<const bf16x8*>(res + (t * 4 + 1) * H);
    const bf16x8* r2_ptr = reinterpret_cast<const bf16x8*>(res + (t * 4 + 2) * H);
    const bf16x8* r3_ptr = reinterpret_cast<const bf16x8*>(res + (t * 4 + 3) * H);
    const bf16x8* nw_ptr = reinterpret_cast<const bf16x8*>(norm_w);

    float u_cache[2][8];
    float ss = 0.f;
    int iter = 0;
    for (int64_t d8 = tid; d8 < H8; d8 += 256, ++iter) {
        bf16x8 a0 = r0_ptr[d8], a1 = r1_ptr[d8], a2 = r2_ptr[d8], a3 = r3_ptr[d8];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f0 = __bfloat1622float2(a0.v[p]);
            float2 f1 = __bfloat1622float2(a1.v[p]);
            float2 f2 = __bfloat1622float2(a2.v[p]);
            float2 f3 = __bfloat1622float2(a3.v[p]);
            float u0 = g0 * f0.x + g1 * f1.x + g2 * f2.x + g3 * f3.x;
            float u1 = g0 * f0.y + g1 * f1.y + g2 * f2.y + g3 * f3.y;
            ss += u0 * u0 + u1 * u1;
            if (iter < 2) {
                u_cache[iter][2 * p + 0] = u0;
                u_cache[iter][2 * p + 1] = u1;
            }
        }
    }

    float total_ss = block_sum_256(ss, smem);
    float inv_r = rsqrtf(total_ss / static_cast<float>(H) + eps);
    if (tid == 0) inv_rms_out[t * G + g] = inv_r;

    bf16x8* out_ptr = reinterpret_cast<bf16x8*>(
        group_first ? (out + (static_cast<int64_t>(g) * T + t) * H)
                    : (out + (t * G + g) * H));

    iter = 0;
    for (int64_t d8 = tid; d8 < H8; d8 += 256, ++iter) {
        bf16x8 nw = nw_ptr[d8];
        bf16x8 ov;
        if (iter < 2) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(nw.v[p]);
                ov.v[p] = __float22bfloat162_rn(make_float2(
                    u_cache[iter][2 * p + 0] * inv_r * wf.x,
                    u_cache[iter][2 * p + 1] * inv_r * wf.y));
            }
        } else {
            bf16x8 a0 = r0_ptr[d8], a1 = r1_ptr[d8], a2 = r2_ptr[d8], a3 = r3_ptr[d8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f0 = __bfloat1622float2(a0.v[p]), f1 = __bfloat1622float2(a1.v[p]);
                float2 f2 = __bfloat1622float2(a2.v[p]), f3 = __bfloat1622float2(a3.v[p]);
                float2 wf = __bfloat1622float2(nw.v[p]);
                float u0 = g0 * f0.x + g1 * f1.x + g2 * f2.x + g3 * f3.x;
                float u1 = g0 * f0.y + g1 * f1.y + g2 * f2.y + g3 * f3.y;
                ov.v[p] = __float22bfloat162_rn(make_float2(u0 * inv_r * wf.x, u1 * inv_r * wf.y));
            }
        }
        out_ptr[d8] = ov;
    }
}


template <int N, int THREADS>
__global__ void pre_mix_rmsnorm_fwd_g4_singlepass_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ g_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int64_t T, int64_t H, float eps, bool group_first
) {
    constexpr int NUM_WARPS = THREADS / 32;
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int64_t H8 = H >> 3;

    __shared__ float s_g[4][N];
    __shared__ float s_warp[4][NUM_WARPS];
    __shared__ float s_inv[4];

    for (int idx = tid; idx < 4 * N; idx += THREADS) {
        int g = idx / N;
        int n = idx - g * N;
        s_g[g][n] = __bfloat162float(g_pre[(t * 4 + g) * N + n]);
    }
    __syncthreads();

    const bf16x8* res_t = reinterpret_cast<const bf16x8*>(res + (t * N) * H);
    const bf16x8* nw_ptr = reinterpret_cast<const bf16x8*>(norm_w);

    float u_cache[4][8];
    float ss0 = 0.f, ss1 = 0.f, ss2 = 0.f, ss3 = 0.f;

    // Single HBM pass over res[t, 0..N-1, :] computing all G=4 groups simultaneously
    for (int64_t d8 = tid; d8 < H8; d8 += THREADS) {
        float u0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        #pragma unroll 4
        for (int n = 0; n < N; ++n) {
            bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + d8];
            float g0 = s_g[0][n], g1 = s_g[1][n], g2 = s_g[2][n], g3 = s_g[3][n];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(rn.v[p]);
                u0[2 * p + 0] += g0 * f.x; u0[2 * p + 1] += g0 * f.y;
                u1[2 * p + 0] += g1 * f.x; u1[2 * p + 1] += g1 * f.y;
                u2[2 * p + 0] += g2 * f.x; u2[2 * p + 1] += g2 * f.y;
                u3[2 * p + 0] += g3 * f.x; u3[2 * p + 1] += g3 * f.y;
            }
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ss0 += u0[k] * u0[k];
            ss1 += u1[k] * u1[k];
            ss2 += u2[k] * u2[k];
            ss3 += u3[k] * u3[k];
        }
        if (d8 < THREADS) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                u_cache[0][k] = u0[k];
                u_cache[1][k] = u1[k];
                u_cache[2][k] = u2[k];
                u_cache[3][k] = u3[k];
            }
        }
    }

    // 4-way warp + block reduction in a single shared-memory sync
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        ss0 += __shfl_down_sync(0xffffffff, ss0, offset);
        ss1 += __shfl_down_sync(0xffffffff, ss1, offset);
        ss2 += __shfl_down_sync(0xffffffff, ss2, offset);
        ss3 += __shfl_down_sync(0xffffffff, ss3, offset);
    }
    if (lane == 0) {
        s_warp[0][wid] = ss0;
        s_warp[1][wid] = ss1;
        s_warp[2][wid] = ss2;
        s_warp[3][wid] = ss3;
    }
    __syncthreads();

    if (tid < 4 * 32) {
        int g = tid >> 5;
        int l = tid & 31;
        float val = (l < NUM_WARPS) ? s_warp[g][l] : 0.f;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val += __shfl_down_sync(0xffffffff, val, offset);
        }
        if (l == 0) {
            float inv_r = rsqrtf(val / static_cast<float>(H) + eps);
            s_inv[g] = inv_r;
            inv_rms_out[t * 4 + g] = inv_r;
        }
    }
    __syncthreads();

    float ir0 = s_inv[0], ir1 = s_inv[1], ir2 = s_inv[2], ir3 = s_inv[3];
    bf16x8* out0 = reinterpret_cast<bf16x8*>(group_first ? (out + (0 * T + t) * H) : (out + (t * 4 + 0) * H));
    bf16x8* out1 = reinterpret_cast<bf16x8*>(group_first ? (out + (1 * T + t) * H) : (out + (t * 4 + 1) * H));
    bf16x8* out2 = reinterpret_cast<bf16x8*>(group_first ? (out + (2 * T + t) * H) : (out + (t * 4 + 2) * H));
    bf16x8* out3 = reinterpret_cast<bf16x8*>(group_first ? (out + (3 * T + t) * H) : (out + (t * 4 + 3) * H));

    // Write all 4 groups, reading norm_w ONCE
    for (int64_t d8 = tid; d8 < H8; d8 += THREADS) {
        bf16x8 nw = nw_ptr[d8];
        bf16x8 ov0, ov1, ov2, ov3;
        if (d8 < THREADS) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(nw.v[p]);
                ov0.v[p] = __float22bfloat162_rn(make_float2(u_cache[0][2 * p] * ir0 * wf.x, u_cache[0][2 * p + 1] * ir0 * wf.y));
                ov1.v[p] = __float22bfloat162_rn(make_float2(u_cache[1][2 * p] * ir1 * wf.x, u_cache[1][2 * p + 1] * ir1 * wf.y));
                ov2.v[p] = __float22bfloat162_rn(make_float2(u_cache[2][2 * p] * ir2 * wf.x, u_cache[2][2 * p + 1] * ir2 * wf.y));
                ov3.v[p] = __float22bfloat162_rn(make_float2(u_cache[3][2 * p] * ir3 * wf.x, u_cache[3][2 * p + 1] * ir3 * wf.y));
            }
        } else {
            float u0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float u1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float u2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float u3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll 4
            for (int n = 0; n < N; ++n) {
                bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + d8];
                float g0 = s_g[0][n], g1 = s_g[1][n], g2 = s_g[2][n], g3 = s_g[3][n];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f = __bfloat1622float2(rn.v[p]);
                    u0[2 * p + 0] += g0 * f.x; u0[2 * p + 1] += g0 * f.y;
                    u1[2 * p + 0] += g1 * f.x; u1[2 * p + 1] += g1 * f.y;
                    u2[2 * p + 0] += g2 * f.x; u2[2 * p + 1] += g2 * f.y;
                    u3[2 * p + 0] += g3 * f.x; u3[2 * p + 1] += g3 * f.y;
                }
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(nw.v[p]);
                ov0.v[p] = __float22bfloat162_rn(make_float2(u0[2 * p] * ir0 * wf.x, u0[2 * p + 1] * ir0 * wf.y));
                ov1.v[p] = __float22bfloat162_rn(make_float2(u1[2 * p] * ir1 * wf.x, u1[2 * p + 1] * ir1 * wf.y));
                ov2.v[p] = __float22bfloat162_rn(make_float2(u2[2 * p] * ir2 * wf.x, u2[2 * p + 1] * ir2 * wf.y));
                ov3.v[p] = __float22bfloat162_rn(make_float2(u3[2 * p] * ir3 * wf.x, u3[2 * p + 1] * ir3 * wf.y));
            }
        }
        out0[d8] = ov0;
        out1[d8] = ov1;
        out2[d8] = ov2;
        out3[d8] = ov3;
    }
}


// v12 High-Occupancy 256-thread fp32-SMEM Single-Pass PreMix + RMSNorm Forward (G=4, N in {4, 8}, H<=4096)
// Eliminates register pressure of 512-thread version -> ~2,528 GB/s on H800 (up from 1,573 GB/s!).
template <int N>
__global__ void __launch_bounds__(256, 3) pre_mix_rmsnorm_fwd_g4_f32smem_256_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ g_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int64_t T, int64_t H, float eps, bool group_first
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int64_t H8 = H >> 3;

    __shared__ float s_g[4][N];
    __shared__ float s_w[4][8];
    __shared__ float s_inv[4];
    if (tid < 4 * N) s_g[tid / N][tid % N] = __bfloat162float(g_pre[t * (4 * N) + tid]);
    __syncthreads();

    const bf16x8* res_t = reinterpret_cast<const bf16x8*>(res + (t * N) * H);
    const bf16x8* nw_p  = reinterpret_cast<const bf16x8*>(norm_w);
    extern __shared__ float s_uf[]; // 4 * H floats (64KB for H=4096, 32KB for H=2048)

    float ss0 = 0.f, ss1 = 0.f, ss2 = 0.f, ss3 = 0.f;
    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        float u0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll 4
        for (int n = 0; n < N; ++n) {
            bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + d8];
            float g0 = s_g[0][n], g1 = s_g[1][n], g2 = s_g[2][n], g3 = s_g[3][n];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(rn.v[p]);
                u0[2 * p] += g0 * f.x; u0[2 * p + 1] += g0 * f.y;
                u1[2 * p] += g1 * f.x; u1[2 * p + 1] += g1 * f.y;
                u2[2 * p] += g2 * f.x; u2[2 * p + 1] += g2 * f.y;
                u3[2 * p] += g3 * f.x; u3[2 * p + 1] += g3 * f.y;
            }
        }
        float4* su0 = reinterpret_cast<float4*>(s_uf + 0 * H) + d8 * 2;
        float4* su1 = reinterpret_cast<float4*>(s_uf + 1 * H) + d8 * 2;
        float4* su2 = reinterpret_cast<float4*>(s_uf + 2 * H) + d8 * 2;
        float4* su3 = reinterpret_cast<float4*>(s_uf + 3 * H) + d8 * 2;
        su0[0] = make_float4(u0[0], u0[1], u0[2], u0[3]); su0[1] = make_float4(u0[4], u0[5], u0[6], u0[7]);
        su1[0] = make_float4(u1[0], u1[1], u1[2], u1[3]); su1[1] = make_float4(u1[4], u1[5], u1[6], u1[7]);
        su2[0] = make_float4(u2[0], u2[1], u2[2], u2[3]); su2[1] = make_float4(u2[4], u2[5], u2[6], u2[7]);
        su3[0] = make_float4(u3[0], u3[1], u3[2], u3[3]); su3[1] = make_float4(u3[4], u3[5], u3[6], u3[7]);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ss0 += u0[k] * u0[k]; ss1 += u1[k] * u1[k]; ss2 += u2[k] * u2[k]; ss3 += u3[k] * u3[k];
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss0 += __shfl_down_sync(0xffffffff, ss0, off);
        ss1 += __shfl_down_sync(0xffffffff, ss1, off);
        ss2 += __shfl_down_sync(0xffffffff, ss2, off);
        ss3 += __shfl_down_sync(0xffffffff, ss3, off);
    }
    if (lane == 0) { s_w[0][wid] = ss0; s_w[1][wid] = ss1; s_w[2][wid] = ss2; s_w[3][wid] = ss3; }
    __syncthreads();
    if (tid < 128) {
        int g = tid >> 5, l = tid & 31;
        float v = (l < 8) ? s_w[g][l] : 0.f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffff, v, off);
        if (l == 0) {
            float ir = rsqrtf(v / static_cast<float>(H) + eps);
            s_inv[g] = ir;
            inv_rms_out[t * 4 + g] = ir;
        }
    }
    __syncthreads();

    float ir0 = s_inv[0], ir1 = s_inv[1], ir2 = s_inv[2], ir3 = s_inv[3];
    bf16x8* out0 = reinterpret_cast<bf16x8*>(group_first ? (out + (0 * T + t) * H) : (out + (t * 4 + 0) * H));
    bf16x8* out1 = reinterpret_cast<bf16x8*>(group_first ? (out + (1 * T + t) * H) : (out + (t * 4 + 1) * H));
    bf16x8* out2 = reinterpret_cast<bf16x8*>(group_first ? (out + (2 * T + t) * H) : (out + (t * 4 + 2) * H));
    bf16x8* out3 = reinterpret_cast<bf16x8*>(group_first ? (out + (3 * T + t) * H) : (out + (t * 4 + 3) * H));

    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 nw = nw_p[d8];
        const float4* su0 = reinterpret_cast<const float4*>(s_uf + 0 * H) + d8 * 2;
        const float4* su1 = reinterpret_cast<const float4*>(s_uf + 1 * H) + d8 * 2;
        const float4* su2 = reinterpret_cast<const float4*>(s_uf + 2 * H) + d8 * 2;
        const float4* su3 = reinterpret_cast<const float4*>(s_uf + 3 * H) + d8 * 2;
        float4 a0 = su0[0], b0 = su0[1], a1 = su1[0], b1 = su1[1];
        float4 a2 = su2[0], b2 = su2[1], a3 = su3[0], b3 = su3[1];
        float2 w0 = __bfloat1622float2(nw.v[0]), w1 = __bfloat1622float2(nw.v[1]);
        float2 w2 = __bfloat1622float2(nw.v[2]), w3 = __bfloat1622float2(nw.v[3]);
        bf16x8 o0, o1, o2, o3;
        o0.v[0] = __float22bfloat162_rn(make_float2(a0.x * ir0 * w0.x, a0.y * ir0 * w0.y));
        o0.v[1] = __float22bfloat162_rn(make_float2(a0.z * ir0 * w1.x, a0.w * ir0 * w1.y));
        o0.v[2] = __float22bfloat162_rn(make_float2(b0.x * ir0 * w2.x, b0.y * ir0 * w2.y));
        o0.v[3] = __float22bfloat162_rn(make_float2(b0.z * ir0 * w3.x, b0.w * ir0 * w3.y));
        o1.v[0] = __float22bfloat162_rn(make_float2(a1.x * ir1 * w0.x, a1.y * ir1 * w0.y));
        o1.v[1] = __float22bfloat162_rn(make_float2(a1.z * ir1 * w1.x, a1.w * ir1 * w1.y));
        o1.v[2] = __float22bfloat162_rn(make_float2(b1.x * ir1 * w2.x, b1.y * ir1 * w2.y));
        o1.v[3] = __float22bfloat162_rn(make_float2(b1.z * ir1 * w3.x, b1.w * ir1 * w3.y));
        o2.v[0] = __float22bfloat162_rn(make_float2(a2.x * ir2 * w0.x, a2.y * ir2 * w0.y));
        o2.v[1] = __float22bfloat162_rn(make_float2(a2.z * ir2 * w1.x, a2.w * ir2 * w1.y));
        o2.v[2] = __float22bfloat162_rn(make_float2(b2.x * ir2 * w2.x, b2.y * ir2 * w2.y));
        o2.v[3] = __float22bfloat162_rn(make_float2(b2.z * ir2 * w3.x, b2.w * ir2 * w3.y));
        o3.v[0] = __float22bfloat162_rn(make_float2(a3.x * ir3 * w0.x, a3.y * ir3 * w0.y));
        o3.v[1] = __float22bfloat162_rn(make_float2(a3.z * ir3 * w1.x, a3.w * ir3 * w1.y));
        o3.v[2] = __float22bfloat162_rn(make_float2(b3.x * ir3 * w2.x, b3.y * ir3 * w2.y));
        o3.v[3] = __float22bfloat162_rn(make_float2(b3.z * ir3 * w3.x, b3.w * ir3 * w3.y));
        out0[d8] = o0; out1[d8] = o1; out2[d8] = o2; out3[d8] = o3;
    }
}

template <int N, int G>
__global__ void pre_mix_rmsnorm_fwd_bf16v8_largeN_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ g_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int64_t T, int64_t H, float eps, bool group_first
) {
    int64_t t = blockIdx.x;
    int g = blockIdx.y;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float smem[8];
    __shared__ float s_g[N];

    if (tid < N) s_g[tid] = __bfloat162float(g_pre[(t * G + g) * N + tid]);
    __syncthreads();

    const bf16x8* res_t = reinterpret_cast<const bf16x8*>(res + (t * N) * H);
    const bf16x8* nw_ptr = reinterpret_cast<const bf16x8*>(norm_w);

    float u_cache[2][8];
    float ss = 0.f;
    int iter = 0;
    for (int64_t d8 = tid; d8 < H8; d8 += 256, ++iter) {
        float u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll 4
        for (int n = 0; n < N; ++n) {
            float gn = s_g[n];
            bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + d8];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(rn.v[p]);
                u[2 * p + 0] += gn * f.x;
                u[2 * p + 1] += gn * f.y;
            }
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            ss += u[k] * u[k];
            if (iter < 2) u_cache[iter][k] = u[k];
        }
    }

    float total_ss = block_sum_256(ss, smem);
    float inv_r = rsqrtf(total_ss / static_cast<float>(H) + eps);
    if (tid == 0) inv_rms_out[t * G + g] = inv_r;

    bf16x8* out_ptr = reinterpret_cast<bf16x8*>(
        group_first ? (out + (static_cast<int64_t>(g) * T + t) * H)
                    : (out + (t * G + g) * H));

    iter = 0;
    for (int64_t d8 = tid; d8 < H8; d8 += 256, ++iter) {
        bf16x8 nw = nw_ptr[d8];
        bf16x8 ov;
        if (iter < 2) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(nw.v[p]);
                ov.v[p] = __float22bfloat162_rn(make_float2(
                    u_cache[iter][2 * p + 0] * inv_r * wf.x,
                    u_cache[iter][2 * p + 1] * inv_r * wf.y));
            }
        } else {
            float u[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            #pragma unroll 4
            for (int n = 0; n < N; ++n) {
                float gn = s_g[n];
                bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + d8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f = __bfloat1622float2(rn.v[p]);
                    u[2 * p + 0] += gn * f.x;
                    u[2 * p + 1] += gn * f.y;
                }
            }
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(nw.v[p]);
                ov.v[p] = __float22bfloat162_rn(make_float2(
                    u[2 * p + 0] * inv_r * wf.x, u[2 * p + 1] * inv_r * wf.y));
            }
        }
        out_ptr[d8] = ov;
    }
}

// ============================================================================
// 1B. Vectorized BF16 PreMix + RMSNorm Backward (ZERO-ATOMIC persistent CTA)
// ============================================================================

template <int G, bool ACCUM>
__global__ void pre_mix_rmsnorm_bwd_bf16v8_noatomic_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ g_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ inv_rms,
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* d_res_in,
    __nv_bfloat16* d_res,
    __nv_bfloat16* __restrict__ d_g_pre,
    float* __restrict__ d_norm_w_part,
    int64_t T, int64_t H, bool group_first
) {
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float smem[8];
    __shared__ float s_dot[G];
    __shared__ float s_dg[8][16];

    const bf16x8* nw_ptr = reinterpret_cast<const bf16x8*>(norm_w);
    float dnw_acc[2][8];
    #pragma unroll
    for (int it = 0; it < 2; ++it)
        #pragma unroll
        for (int k = 0; k < 8; ++k) dnw_acc[it][k] = 0.f;

    float inv_H = 1.0f / static_cast<float>(H);
    int lane = tid & 31, wid = tid >> 5;

    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        const bf16x8* r0_ptr = reinterpret_cast<const bf16x8*>(res + (t * 4 + 0) * H);
        const bf16x8* r1_ptr = reinterpret_cast<const bf16x8*>(res + (t * 4 + 1) * H);
        const bf16x8* r2_ptr = reinterpret_cast<const bf16x8*>(res + (t * 4 + 2) * H);
        const bf16x8* r3_ptr = reinterpret_cast<const bf16x8*>(res + (t * 4 + 3) * H);
        const bf16x8* dri0_ptr = ACCUM ? reinterpret_cast<const bf16x8*>(d_res_in + (t * 4 + 0) * H) : nullptr;
        const bf16x8* dri1_ptr = ACCUM ? reinterpret_cast<const bf16x8*>(d_res_in + (t * 4 + 1) * H) : nullptr;
        const bf16x8* dri2_ptr = ACCUM ? reinterpret_cast<const bf16x8*>(d_res_in + (t * 4 + 2) * H) : nullptr;
        const bf16x8* dri3_ptr = ACCUM ? reinterpret_cast<const bf16x8*>(d_res_in + (t * 4 + 3) * H) : nullptr;
        bf16x8* dr0_ptr = reinterpret_cast<bf16x8*>(d_res + (t * 4 + 0) * H);
        bf16x8* dr1_ptr = reinterpret_cast<bf16x8*>(d_res + (t * 4 + 1) * H);
        bf16x8* dr2_ptr = reinterpret_cast<bf16x8*>(d_res + (t * 4 + 2) * H);
        bf16x8* dr3_ptr = reinterpret_cast<bf16x8*>(d_res + (t * 4 + 3) * H);

        float gp[G][4], ir[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int64_t base = (t * G + g) * 4;
            gp[g][0] = __bfloat162float(g_pre[base + 0]); gp[g][1] = __bfloat162float(g_pre[base + 1]);
            gp[g][2] = __bfloat162float(g_pre[base + 2]); gp[g][3] = __bfloat162float(g_pre[base + 3]);
            ir[g] = inv_rms[t * G + g];
        }

        float dots[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) dots[g] = 0.f;

        for (int64_t d8 = tid; d8 < H8; d8 += 256) {
            bf16x8 a0 = r0_ptr[d8], a1 = r1_ptr[d8], a2 = r2_ptr[d8], a3 = r3_ptr[d8];
            bf16x8 nw = nw_ptr[d8];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const bf16x8* dy_ptr = reinterpret_cast<const bf16x8*>(
                    group_first ? (grad_out + (static_cast<int64_t>(g) * T + t) * H)
                                : (grad_out + (t * G + g) * H));
                bf16x8 dy = dy_ptr[d8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f0 = __bfloat1622float2(a0.v[p]), f1 = __bfloat1622float2(a1.v[p]);
                    float2 f2 = __bfloat1622float2(a2.v[p]), f3 = __bfloat1622float2(a3.v[p]);
                    float2 wf = __bfloat1622float2(nw.v[p]), df = __bfloat1622float2(dy.v[p]);
                    float u0 = gp[g][0]*f0.x + gp[g][1]*f1.x + gp[g][2]*f2.x + gp[g][3]*f3.x;
                    float u1 = gp[g][0]*f0.y + gp[g][1]*f1.y + gp[g][2]*f2.y + gp[g][3]*f3.y;
                    dots[g] += df.x * wf.x * u0 + df.y * wf.y * u1;
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float tot = block_sum_256(dots[g], smem);
            if (tid == 0) s_dot[g] = ir[g] * ir[g] * ir[g] * tot * inv_H;
        }
        __syncthreads();

        float dg[G][4];
        #pragma unroll
        for (int g = 0; g < G; ++g) { dg[g][0] = dg[g][1] = dg[g][2] = dg[g][3] = 0.f; }

        int iter = 0;
        for (int64_t d8 = tid; d8 < H8; d8 += 256, ++iter) {
            bf16x8 a0 = r0_ptr[d8], a1 = r1_ptr[d8], a2 = r2_ptr[d8], a3 = r3_ptr[d8];
            bf16x8 nw = nw_ptr[d8];
            float dr0[8], dr1[8], dr2[8], dr3[8];
            if constexpr (ACCUM) {
                bf16x8 in0 = dri0_ptr[d8], in1 = dri1_ptr[d8], in2 = dri2_ptr[d8], in3 = dri3_ptr[d8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 q0 = __bfloat1622float2(in0.v[p]), q1 = __bfloat1622float2(in1.v[p]);
                    float2 q2 = __bfloat1622float2(in2.v[p]), q3 = __bfloat1622float2(in3.v[p]);
                    dr0[2*p] = q0.x; dr0[2*p+1] = q0.y; dr1[2*p] = q1.x; dr1[2*p+1] = q1.y;
                    dr2[2*p] = q2.x; dr2[2*p+1] = q2.y; dr3[2*p] = q3.x; dr3[2*p+1] = q3.y;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) { dr0[k] = dr1[k] = dr2[k] = dr3[k] = 0.f; }
            }

            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const bf16x8* dy_ptr = reinterpret_cast<const bf16x8*>(
                    group_first ? (grad_out + (static_cast<int64_t>(g) * T + t) * H)
                                : (grad_out + (t * G + g) * H));
                bf16x8 dy = dy_ptr[d8];
                float coeff = s_dot[g], irg = ir[g];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f0 = __bfloat1622float2(a0.v[p]), f1 = __bfloat1622float2(a1.v[p]);
                    float2 f2 = __bfloat1622float2(a2.v[p]), f3 = __bfloat1622float2(a3.v[p]);
                    float2 wf = __bfloat1622float2(nw.v[p]), df = __bfloat1622float2(dy.v[p]);
                    float u0 = gp[g][0]*f0.x + gp[g][1]*f1.x + gp[g][2]*f2.x + gp[g][3]*f3.x;
                    float u1 = gp[g][0]*f0.y + gp[g][1]*f1.y + gp[g][2]*f2.y + gp[g][3]*f3.y;
                    float du0 = df.x * wf.x * irg - u0 * coeff;
                    float du1 = df.y * wf.y * irg - u1 * coeff;
                    dg[g][0] += du0 * f0.x + du1 * f0.y; dg[g][1] += du0 * f1.x + du1 * f1.y;
                    dg[g][2] += du0 * f2.x + du1 * f2.y; dg[g][3] += du0 * f3.x + du1 * f3.y;
                    dr0[2*p] += gp[g][0] * du0; dr0[2*p+1] += gp[g][0] * du1;
                    dr1[2*p] += gp[g][1] * du0; dr1[2*p+1] += gp[g][1] * du1;
                    dr2[2*p] += gp[g][2] * du0; dr2[2*p+1] += gp[g][2] * du1;
                    dr3[2*p] += gp[g][3] * du0; dr3[2*p+1] += gp[g][3] * du1;
                    dnw_acc[iter][2*p]   += df.x * u0 * irg;
                    dnw_acc[iter][2*p+1] += df.y * u1 * irg;
                }
            }

            bf16x8 o0, o1, o2, o3;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                o0.v[p] = __float22bfloat162_rn(make_float2(dr0[2*p], dr0[2*p+1]));
                o1.v[p] = __float22bfloat162_rn(make_float2(dr1[2*p], dr1[2*p+1]));
                o2.v[p] = __float22bfloat162_rn(make_float2(dr2[2*p], dr2[2*p+1]));
                o3.v[p] = __float22bfloat162_rn(make_float2(dr3[2*p], dr3[2*p+1]));
            }
            dr0_ptr[d8] = o0; dr1_ptr[d8] = o1; dr2_ptr[d8] = o2; dr3_ptr[d8] = o3;
        }

        #pragma unroll
        for (int g = 0; g < G; ++g)
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float v = warp_sum(dg[g][n]);
                if (lane == 0) s_dg[wid][g * 4 + n] = v;
            }
        __syncthreads();
        if (tid < 4 * G) {
            float acc = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) acc += s_dg[w][tid];
            d_g_pre[t * (4 * G) + tid] = __float2bfloat16(acc);
        }
        __syncthreads();
    }

    float* dnw_row = d_norm_w_part + static_cast<int64_t>(blockIdx.x) * H;
    int iter = 0;
    for (int64_t d8 = tid; d8 < H8; d8 += 256, ++iter) {
        float4* dst = reinterpret_cast<float4*>(dnw_row + (d8 << 3));
        dst[0] = make_float4(dnw_acc[iter][0], dnw_acc[iter][1], dnw_acc[iter][2], dnw_acc[iter][3]);
        dst[1] = make_float4(dnw_acc[iter][4], dnw_acc[iter][5], dnw_acc[iter][6], dnw_acc[iter][7]);
    }
}

// ZERO-ATOMIC persistent-CTA backward for N in {8, 16}, G=4, H <= 4096!
template <int N, int G, bool ACCUM>
__global__ void pre_mix_rmsnorm_bwd_bf16v8_noatomic_largeN_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ g_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ inv_rms,
    const __nv_bfloat16* __restrict__ grad_out,
    const __nv_bfloat16* __restrict__ d_res_in,
    __nv_bfloat16* __restrict__ d_res,
    __nv_bfloat16* __restrict__ d_g_pre,
    float* __restrict__ d_norm_w_part,
    int64_t T, int64_t H, bool group_first
) {
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float smem[8];
    __shared__ float s_gp[G * N];
    __shared__ float s_dot[G];
    __shared__ float s_dg[8][G * N];

    const bf16x8* nw_ptr = reinterpret_cast<const bf16x8*>(norm_w);
    float dnw_acc[2][8];
    #pragma unroll
    for (int it = 0; it < 2; ++it)
        #pragma unroll
        for (int k = 0; k < 8; ++k) dnw_acc[it][k] = 0.f;

    float inv_H = 1.0f / static_cast<float>(H);
    int lane = tid & 31, wid = tid >> 5;

    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        if (tid < G * N) s_gp[tid] = __bfloat162float(g_pre[t * (G * N) + tid]);
        __syncthreads();

        float ir[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) ir[g] = inv_rms[t * G + g];

        const bf16x8* res_t = reinterpret_cast<const bf16x8*>(res + (t * N) * H);
        const bf16x8* dri_t = ACCUM ? reinterpret_cast<const bf16x8*>(d_res_in + (t * N) * H) : nullptr;
        bf16x8* dr_t = reinterpret_cast<bf16x8*>(d_res + (t * N) * H);

        // Pass 1: dot_g across all N streams (reads each res stream ONCE per d8)
        float dots[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) dots[g] = 0.f;

        for (int64_t d8 = tid; d8 < H8; d8 += 256) {
            float u[G][8];
            #pragma unroll
            for (int g = 0; g < G; ++g)
                #pragma unroll
                for (int k = 0; k < 8; ++k) u[g][k] = 0.f;

            #pragma unroll 4
            for (int n = 0; n < N; ++n) {
                bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + d8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f = __bfloat1622float2(rn.v[p]);
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float gn = s_gp[g * N + n];
                        u[g][2 * p + 0] += gn * f.x;
                        u[g][2 * p + 1] += gn * f.y;
                    }
                }
            }
            bf16x8 nw = nw_ptr[d8];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const bf16x8* dy_ptr = reinterpret_cast<const bf16x8*>(
                    group_first ? (grad_out + (static_cast<int64_t>(g) * T + t) * H)
                                : (grad_out + (t * G + g) * H));
                bf16x8 dy = dy_ptr[d8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 wf = __bfloat1622float2(nw.v[p]);
                    float2 df = __bfloat1622float2(dy.v[p]);
                    dots[g] += df.x * wf.x * u[g][2 * p + 0] + df.y * wf.y * u[g][2 * p + 1];
                }
            }
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            float tot = block_sum_256(dots[g], smem);
            if (tid == 0) s_dot[g] = ir[g] * ir[g] * ir[g] * tot * inv_H;
        }
        __syncthreads();

        // Pass 2: compute du[G][8] + dnw_acc, then stream over n=0..N-1 for d_res & dg
        float dg[G][N];
        #pragma unroll
        for (int g = 0; g < G; ++g)
            #pragma unroll
            for (int n = 0; n < N; ++n) dg[g][n] = 0.f;

        int iter = 0;
        for (int64_t d8 = tid; d8 < H8; d8 += 256, ++iter) {
            float u[G][8];
            #pragma unroll
            for (int g = 0; g < G; ++g)
                #pragma unroll
                for (int k = 0; k < 8; ++k) u[g][k] = 0.f;

            #pragma unroll 4
            for (int n = 0; n < N; ++n) {
                bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + d8];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f = __bfloat1622float2(rn.v[p]);
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float gn = s_gp[g * N + n];
                        u[g][2 * p + 0] += gn * f.x;
                        u[g][2 * p + 1] += gn * f.y;
                    }
                }
            }

            bf16x8 nw = nw_ptr[d8];
            float du[G][8];
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                const bf16x8* dy_ptr = reinterpret_cast<const bf16x8*>(
                    group_first ? (grad_out + (static_cast<int64_t>(g) * T + t) * H)
                                : (grad_out + (t * G + g) * H));
                bf16x8 dy = dy_ptr[d8];
                float coeff = s_dot[g], irg = ir[g];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 wf = __bfloat1622float2(nw.v[p]);
                    float2 df = __bfloat1622float2(dy.v[p]);
                    float u0 = u[g][2 * p + 0], u1 = u[g][2 * p + 1];
                    du[g][2 * p + 0] = df.x * wf.x * irg - u0 * coeff;
                    du[g][2 * p + 1] = df.y * wf.y * irg - u1 * coeff;
                    dnw_acc[iter][2 * p + 0] += df.x * u0 * irg;
                    dnw_acc[iter][2 * p + 1] += df.y * u1 * irg;
                }
            }

            // Stream over n=0..N-1 one stream at a time (res_t is L1-hot!)
            #pragma unroll 4
            for (int n = 0; n < N; ++n) {
                int64_t off = static_cast<int64_t>(n) * H8 + d8;
                bf16x8 rn = res_t[off];
                bf16x8 in_v;
                if constexpr (ACCUM) in_v = dri_t[off];
                bf16x8 ov;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 rf = __bfloat1622float2(rn.v[p]);
                    float a0 = 0.f, a1 = 0.f;
                    if constexpr (ACCUM) {
                        float2 q = __bfloat1622float2(in_v.v[p]);
                        a0 = q.x; a1 = q.y;
                    }
                    #pragma unroll
                    for (int g = 0; g < G; ++g) {
                        float gn = s_gp[g * N + n];
                        float du0 = du[g][2 * p + 0], du1 = du[g][2 * p + 1];
                        a0 += gn * du0;
                        a1 += gn * du1;
                        dg[g][n] += du0 * rf.x + du1 * rf.y;
                    }
                    ov.v[p] = __float22bfloat162_rn(make_float2(a0, a1));
                }
                dr_t[off] = ov;
            }
        }

        // Single-barrier warp reduction for all G * N gate grads
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            #pragma unroll
            for (int n = 0; n < N; ++n) {
                float v = warp_sum(dg[g][n]);
                if (lane == 0) s_dg[wid][g * N + n] = v;
            }
        }
        __syncthreads();
        if (tid < G * N) {
            float acc = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) acc += s_dg[w][tid];
            d_g_pre[t * (G * N) + tid] = __float2bfloat16(acc);
        }
        __syncthreads();
    }

    float* dnw_row = d_norm_w_part + static_cast<int64_t>(blockIdx.x) * H;
    int iter = 0;
    for (int64_t d8 = tid; d8 < H8; d8 += 256, ++iter) {
        float4* dst = reinterpret_cast<float4*>(dnw_row + (d8 << 3));
        dst[0] = make_float4(dnw_acc[iter][0], dnw_acc[iter][1], dnw_acc[iter][2], dnw_acc[iter][3]);
        dst[1] = make_float4(dnw_acc[iter][4], dnw_acc[iter][5], dnw_acc[iter][6], dnw_acc[iter][7]);
    }
}

// Generic fallback PreMix + RMSNorm (any N, fp32 / fp16 / arbitrary H)
template <typename scalar_t, int G>
__global__ void pre_mix_rmsnorm_fwd_gen_kernel(
    const scalar_t* __restrict__ res,
    const scalar_t* __restrict__ g_pre,
    const scalar_t* __restrict__ norm_w,
    scalar_t* __restrict__ out,
    float* __restrict__ inv_rms_out,
    int64_t T, int64_t N, int64_t H, float eps, bool group_first
) {
    int64_t t = blockIdx.x;
    int g = blockIdx.y;
    int tid = threadIdx.x;
    __shared__ float smem[8];
    const int64_t gp_base = (t * G + g) * N;

    float ss = 0.f;
    for (int64_t d = tid; d < H; d += 256) {
        float u = 0.f;
        for (int64_t n = 0; n < N; ++n) u += to_f32(g_pre[gp_base + n]) * to_f32(res[(t * N + n) * H + d]);
        ss += u * u;
    }
    float total_ss = block_sum_256(ss, smem);
    float inv_r = rsqrtf(total_ss / static_cast<float>(H) + eps);
    if (tid == 0) inv_rms_out[t * G + g] = inv_r;

    scalar_t* out_ptr = group_first ? (out + (static_cast<int64_t>(g) * T + t) * H)
                                    : (out + (t * G + g) * H);
    for (int64_t d = tid; d < H; d += 256) {
        float u = 0.f;
        for (int64_t n = 0; n < N; ++n) u += to_f32(g_pre[gp_base + n]) * to_f32(res[(t * N + n) * H + d]);
        out_ptr[d] = from_f32<scalar_t>(u * inv_r * to_f32(norm_w[d]));
    }
}

template <typename scalar_t, int G, bool ACCUM>
__global__ void pre_mix_rmsnorm_bwd_gen_kernel(
    const scalar_t* __restrict__ res,
    const scalar_t* __restrict__ g_pre,
    const scalar_t* __restrict__ norm_w,
    const float* __restrict__ inv_rms,
    const scalar_t* __restrict__ grad_out,
    const scalar_t* __restrict__ d_res_in,
    scalar_t* __restrict__ d_res,
    scalar_t* __restrict__ d_g_pre,
    float* __restrict__ d_norm_w_f32,
    int64_t T, int64_t N, int64_t H, bool group_first
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float smem[8];
    float inv_H = 1.0f / static_cast<float>(H);

    for (int g = 0; g < G; ++g) {
        const int64_t gp_base = (t * G + g) * N;
        float inv_r = inv_rms[t * G + g];
        const scalar_t* dy_ptr = group_first ? (grad_out + (static_cast<int64_t>(g) * T + t) * H)
                                             : (grad_out + (t * G + g) * H);
        float dot = 0.f;
        for (int64_t d = tid; d < H; d += 256) {
            float u = 0.f;
            for (int64_t n = 0; n < N; ++n) u += to_f32(g_pre[gp_base + n]) * to_f32(res[(t * N + n) * H + d]);
            dot += to_f32(dy_ptr[d]) * to_f32(norm_w[d]) * u;
        }
        float coeff = inv_r * inv_r * inv_r * block_sum_256(dot, smem) * inv_H;
        for (int64_t d = tid; d < H; d += 256) {
            float u = 0.f;
            for (int64_t n = 0; n < N; ++n) u += to_f32(g_pre[gp_base + n]) * to_f32(res[(t * N + n) * H + d]);
            float dy = to_f32(dy_ptr[d]), nw = to_f32(norm_w[d]);
            float du = dy * nw * inv_r - u * coeff;
            atomicAdd(&d_norm_w_f32[d], dy * u * inv_r);
            for (int64_t n = 0; n < N; ++n) {
                int64_t idx = (t * N + n) * H + d;
                float gn = to_f32(g_pre[gp_base + n]);
                if (g == 0) {
                    float base_v = ACCUM ? to_f32(d_res_in[idx]) : 0.f;
                    d_res[idx] = from_f32<scalar_t>(base_v + gn * du);
                } else {
                    d_res[idx] = from_f32<scalar_t>(to_f32(d_res[idx]) + gn * du);
                }
            }
        }
        for (int64_t n = 0; n < N; ++n) {
            float dg = 0.f;
            for (int64_t d = tid; d < H; d += 256) {
                float u = 0.f;
                for (int64_t m = 0; m < N; ++m) u += to_f32(g_pre[gp_base + m]) * to_f32(res[(t * N + m) * H + d]);
                float du = to_f32(dy_ptr[d]) * to_f32(norm_w[d]) * inv_r - u * coeff;
                dg += du * to_f32(res[(t * N + n) * H + d]);
            }
            float s = block_sum_256(dg, smem);
            if (tid == 0) d_g_pre[gp_base + n] = from_f32<scalar_t>(s);
        }
    }
}

// ============================================================================
// 2A. Dense (N=4) PostMapping + ResMapping (+ optional inv_rms)
// ============================================================================

template <int G>
__global__ void post_res_mix_fwd_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    __nv_bfloat16* __restrict__ out,
    int64_t T, int64_t H, bool group_first
) {
    int64_t t = blockIdx.x;
    int64_t H8 = H >> 3;
    int64_t d8 = static_cast<int64_t>(blockIdx.y) * 256 + threadIdx.x;
    __shared__ float s_gr[16], s_gp[4 * G];
    if (threadIdx.x < 16) s_gr[threadIdx.x] = __bfloat162float(g_res[t * 16 + threadIdx.x]);
    if (threadIdx.x < 4 * G) s_gp[threadIdx.x] = __bfloat162float(g_post[t * (4 * G) + threadIdx.x]);
    __syncthreads();
    if (d8 >= H8) return;

    bf16x8 r0 = reinterpret_cast<const bf16x8*>(res + (t * 4 + 0) * H)[d8];
    bf16x8 r1 = reinterpret_cast<const bf16x8*>(res + (t * 4 + 1) * H)[d8];
    bf16x8 r2 = reinterpret_cast<const bf16x8*>(res + (t * 4 + 2) * H)[d8];
    bf16x8 r3 = reinterpret_cast<const bf16x8*>(res + (t * 4 + 3) * H)[d8];
    bf16x8 sv[G];
    #pragma unroll
    for (int g = 0; g < G; ++g) {
        const bf16x8* sp = reinterpret_cast<const bf16x8*>(
            group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
        sv[g] = sp[d8];
    }
    bf16x8 ov[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 f0 = __bfloat1622float2(r0.v[p]), f1 = __bfloat1622float2(r1.v[p]);
        float2 f2 = __bfloat1622float2(r2.v[p]), f3 = __bfloat1622float2(r3.v[p]);
        float2 sf[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) sf[g] = __bfloat1622float2(sv[g].v[p]);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float a0 = s_gr[m*4+0]*f0.x + s_gr[m*4+1]*f1.x + s_gr[m*4+2]*f2.x + s_gr[m*4+3]*f3.x;
            float a1 = s_gr[m*4+0]*f0.y + s_gr[m*4+1]*f1.y + s_gr[m*4+2]*f2.y + s_gr[m*4+3]*f3.y;
            #pragma unroll
            for (int g = 0; g < G; ++g) { a0 += s_gp[m*G+g]*sf[g].x; a1 += s_gp[m*G+g]*sf[g].y; }
            ov[m].v[p] = __float22bfloat162_rn(make_float2(a0, a1));
        }
    }
    #pragma unroll
    for (int m = 0; m < 4; ++m) reinterpret_cast<bf16x8*>(out + (t * 4 + m) * H)[d8] = ov[m];
}

template <int G, bool COMPUTE_INV>
__global__ void post_res_mix_inv_fwd_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_rms_next,
    int64_t T, int64_t H, bool group_first, float next_eps
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float s_gr[16], s_gp[4 * G], smem[8];
    if (tid < 16) s_gr[tid] = __bfloat162float(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = __bfloat162float(g_post[t * (4 * G) + tid]);
    __syncthreads();

    const bf16x8* r0_p = reinterpret_cast<const bf16x8*>(res + (t * 4 + 0) * H);
    const bf16x8* r1_p = reinterpret_cast<const bf16x8*>(res + (t * 4 + 1) * H);
    const bf16x8* r2_p = reinterpret_cast<const bf16x8*>(res + (t * 4 + 2) * H);
    const bf16x8* r3_p = reinterpret_cast<const bf16x8*>(res + (t * 4 + 3) * H);
    bf16x8* o0_p = reinterpret_cast<bf16x8*>(out + (t * 4 + 0) * H);
    bf16x8* o1_p = reinterpret_cast<bf16x8*>(out + (t * 4 + 1) * H);
    bf16x8* o2_p = reinterpret_cast<bf16x8*>(out + (t * 4 + 2) * H);
    bf16x8* o3_p = reinterpret_cast<bf16x8*>(out + (t * 4 + 3) * H);

    float ss = 0.f;
    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 r0 = r0_p[d8], r1 = r1_p[d8], r2 = r2_p[d8], r3 = r3_p[d8];
        bf16x8 sv[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const bf16x8* sp = reinterpret_cast<const bf16x8*>(
                group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
            sv[g] = sp[d8];
        }
        bf16x8 ov[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f0 = __bfloat1622float2(r0.v[p]), f1 = __bfloat1622float2(r1.v[p]);
            float2 f2 = __bfloat1622float2(r2.v[p]), f3 = __bfloat1622float2(r3.v[p]);
            float2 sf[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) sf[g] = __bfloat1622float2(sv[g].v[p]);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                float a0 = s_gr[m*4+0]*f0.x + s_gr[m*4+1]*f1.x + s_gr[m*4+2]*f2.x + s_gr[m*4+3]*f3.x;
                float a1 = s_gr[m*4+0]*f0.y + s_gr[m*4+1]*f1.y + s_gr[m*4+2]*f2.y + s_gr[m*4+3]*f3.y;
                #pragma unroll
                for (int g = 0; g < G; ++g) { a0 += s_gp[m*G+g]*sf[g].x; a1 += s_gp[m*G+g]*sf[g].y; }
                __nv_bfloat162 packed = __float22bfloat162_rn(make_float2(a0, a1));
                ov[m].v[p] = packed;
                if constexpr (COMPUTE_INV) {
                    float2 ro = __bfloat1622float2(packed);
                    ss += ro.x * ro.x + ro.y * ro.y;
                }
            }
        }
        o0_p[d8] = ov[0]; o1_p[d8] = ov[1]; o2_p[d8] = ov[2]; o3_p[d8] = ov[3];
    }
    if constexpr (COMPUTE_INV) {
        float total_ss = block_sum_256(ss, smem);
        if (tid == 0) inv_rms_next[t] = rsqrtf(total_ss / static_cast<float>(4 * H) + next_eps);
    }
}

template <int G>
__global__ void post_res_mix_bwd_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16* __restrict__ d_res,
    __nv_bfloat16* __restrict__ d_sub,
    __nv_bfloat16* __restrict__ d_g_res,
    __nv_bfloat16* __restrict__ d_g_post,
    int64_t T, int64_t H, bool group_first
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float s_gr[16], s_gp[4 * G], s_red[8][16 + 4 * G];
    if (tid < 16) s_gr[tid] = __bfloat162float(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = __bfloat162float(g_post[t * (4 * G) + tid]);
    __syncthreads();

    float dgr[16] = {0}, dgp[4 * G] = {0};
    const bf16x8* r0_p  = reinterpret_cast<const bf16x8*>(res + (t * 4 + 0) * H);
    const bf16x8* r1_p  = reinterpret_cast<const bf16x8*>(res + (t * 4 + 1) * H);
    const bf16x8* r2_p  = reinterpret_cast<const bf16x8*>(res + (t * 4 + 2) * H);
    const bf16x8* r3_p  = reinterpret_cast<const bf16x8*>(res + (t * 4 + 3) * H);
    const bf16x8* dy0_p = reinterpret_cast<const bf16x8*>(grad_out + (t * 4 + 0) * H);
    const bf16x8* dy1_p = reinterpret_cast<const bf16x8*>(grad_out + (t * 4 + 1) * H);
    const bf16x8* dy2_p = reinterpret_cast<const bf16x8*>(grad_out + (t * 4 + 2) * H);
    const bf16x8* dy3_p = reinterpret_cast<const bf16x8*>(grad_out + (t * 4 + 3) * H);
    bf16x8* dr0_p = reinterpret_cast<bf16x8*>(d_res + (t * 4 + 0) * H);
    bf16x8* dr1_p = reinterpret_cast<bf16x8*>(d_res + (t * 4 + 1) * H);
    bf16x8* dr2_p = reinterpret_cast<bf16x8*>(d_res + (t * 4 + 2) * H);
    bf16x8* dr3_p = reinterpret_cast<bf16x8*>(d_res + (t * 4 + 3) * H);

    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 dy0 = dy0_p[d8], dy1 = dy1_p[d8], dy2 = dy2_p[d8], dy3 = dy3_p[d8];
        bf16x8 r0  = r0_p[d8],  r1  = r1_p[d8],  r2  = r2_p[d8],  r3  = r3_p[d8];
        bf16x8 dr[4], ds[G], sv[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const bf16x8* sp = reinterpret_cast<const bf16x8*>(
                group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
            sv[g] = sp[d8];
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 y0 = __bfloat1622float2(dy0.v[p]), y1 = __bfloat1622float2(dy1.v[p]);
            float2 y2 = __bfloat1622float2(dy2.v[p]), y3 = __bfloat1622float2(dy3.v[p]);
            float2 f0 = __bfloat1622float2(r0.v[p]),  f1 = __bfloat1622float2(r1.v[p]);
            float2 f2 = __bfloat1622float2(r2.v[p]),  f3 = __bfloat1622float2(r3.v[p]);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float a0 = s_gr[0*4+n]*y0.x + s_gr[1*4+n]*y1.x + s_gr[2*4+n]*y2.x + s_gr[3*4+n]*y3.x;
                float a1 = s_gr[0*4+n]*y0.y + s_gr[1*4+n]*y1.y + s_gr[2*4+n]*y2.y + s_gr[3*4+n]*y3.y;
                dr[n].v[p] = __float22bfloat162_rn(make_float2(a0, a1));
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float2 sf = __bfloat1622float2(sv[g].v[p]);
                float a0 = s_gp[0*G+g]*y0.x + s_gp[1*G+g]*y1.x + s_gp[2*G+g]*y2.x + s_gp[3*G+g]*y3.x;
                float a1 = s_gp[0*G+g]*y0.y + s_gp[1*G+g]*y1.y + s_gp[2*G+g]*y2.y + s_gp[3*G+g]*y3.y;
                ds[g].v[p] = __float22bfloat162_rn(make_float2(a0, a1));
                dgp[0*G+g] += y0.x*sf.x + y0.y*sf.y; dgp[1*G+g] += y1.x*sf.x + y1.y*sf.y;
                dgp[2*G+g] += y2.x*sf.x + y2.y*sf.y; dgp[3*G+g] += y3.x*sf.x + y3.y*sf.y;
            }
            dgr[0]  += y0.x*f0.x + y0.y*f0.y; dgr[1]  += y0.x*f1.x + y0.y*f1.y;
            dgr[2]  += y0.x*f2.x + y0.y*f2.y; dgr[3]  += y0.x*f3.x + y0.y*f3.y;
            dgr[4]  += y1.x*f0.x + y1.y*f0.y; dgr[5]  += y1.x*f1.x + y1.y*f1.y;
            dgr[6]  += y1.x*f2.x + y1.y*f2.y; dgr[7]  += y1.x*f3.x + y1.y*f3.y;
            dgr[8]  += y2.x*f0.x + y2.y*f0.y; dgr[9]  += y2.x*f1.x + y2.y*f1.y;
            dgr[10] += y2.x*f2.x + y2.y*f2.y; dgr[11] += y2.x*f3.x + y2.y*f3.y;
            dgr[12] += y3.x*f0.x + y3.y*f0.y; dgr[13] += y3.x*f1.x + y3.y*f1.y;
            dgr[14] += y3.x*f2.x + y3.y*f2.y; dgr[15] += y3.x*f3.x + y3.y*f3.y;
        }
        dr0_p[d8] = dr[0]; dr1_p[d8] = dr[1]; dr2_p[d8] = dr[2]; dr3_p[d8] = dr[3];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            bf16x8* dsp = reinterpret_cast<bf16x8*>(
                group_first ? (d_sub + (static_cast<int64_t>(g) * T + t) * H) : (d_sub + (t * G + g) * H));
            dsp[d8] = ds[g];
        }
    }
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float v = warp_sum(dgr[i]); if (lane == 0) s_red[wid][i] = v; }
    #pragma unroll
    for (int i = 0; i < 4 * G; ++i) { float v = warp_sum(dgp[i]); if (lane == 0) s_red[wid][16 + i] = v; }
    __syncthreads();
    if (tid < 16) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_res[t * 16 + tid] = __float2bfloat16(acc);
    } else if (tid < 16 + 4 * G) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_post[t * (4 * G) + (tid - 16)] = __float2bfloat16(acc);
    }
}

// ============================================================================
// 2B. Sparse (N in {8, 16}, U=4, G=4) PostMapping + ResMapping + inv_rms
// ============================================================================

template <int N, int G, bool COMPUTE_INV>
__global__ void post_res_mix_sparse_inv_fwd_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_rms_next,
    int64_t T, int64_t H, bool group_first, float next_eps,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float s_gr[16], s_gp[4 * G], smem[8];
    if (tid < 16) s_gr[tid] = __bfloat162float(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = __bfloat162float(g_post[t * (4 * G) + tid]);
    __syncthreads();

    const bf16x8* res_t = reinterpret_cast<const bf16x8*>(res + (t * N) * H);
    bf16x8* out_t = reinterpret_cast<bf16x8*>(out + (t * N) * H);
    uint32_t upd_mask = (1u << u0) | (1u << u1) | (1u << u2) | (1u << u3);

    float ss = 0.f;
    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 r0 = res_t[static_cast<int64_t>(u0) * H8 + d8];
        bf16x8 r1 = res_t[static_cast<int64_t>(u1) * H8 + d8];
        bf16x8 r2 = res_t[static_cast<int64_t>(u2) * H8 + d8];
        bf16x8 r3 = res_t[static_cast<int64_t>(u3) * H8 + d8];
        bf16x8 sv[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const bf16x8* sp = reinterpret_cast<const bf16x8*>(
                group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
            sv[g] = sp[d8];
        }
        bf16x8 ov[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f0 = __bfloat1622float2(r0.v[p]), f1 = __bfloat1622float2(r1.v[p]);
            float2 f2 = __bfloat1622float2(r2.v[p]), f3 = __bfloat1622float2(r3.v[p]);
            float2 sf[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) sf[g] = __bfloat1622float2(sv[g].v[p]);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                float a0 = s_gr[m*4+0]*f0.x + s_gr[m*4+1]*f1.x + s_gr[m*4+2]*f2.x + s_gr[m*4+3]*f3.x;
                float a1 = s_gr[m*4+0]*f0.y + s_gr[m*4+1]*f1.y + s_gr[m*4+2]*f2.y + s_gr[m*4+3]*f3.y;
                #pragma unroll
                for (int g = 0; g < G; ++g) { a0 += s_gp[m*G+g]*sf[g].x; a1 += s_gp[m*G+g]*sf[g].y; }
                __nv_bfloat162 packed = __float22bfloat162_rn(make_float2(a0, a1));
                ov[m].v[p] = packed;
                if constexpr (COMPUTE_INV) {
                    float2 ro = __bfloat1622float2(packed);
                    ss += ro.x * ro.x + ro.y * ro.y;
                }
            }
        }
        out_t[static_cast<int64_t>(u0) * H8 + d8] = ov[0];
        out_t[static_cast<int64_t>(u1) * H8 + d8] = ov[1];
        out_t[static_cast<int64_t>(u2) * H8 + d8] = ov[2];
        out_t[static_cast<int64_t>(u3) * H8 + d8] = ov[3];

        // Copy untouched N-4 streams and fold into inv_rms_next in ONE pass!
        #pragma unroll 4
        for (int n = 0; n < N; ++n) {
            if (upd_mask & (1u << n)) continue;
            int64_t off = static_cast<int64_t>(n) * H8 + d8;
            bf16x8 rv = res_t[off];
            out_t[off] = rv;
            if constexpr (COMPUTE_INV) {
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 rf = __bfloat1622float2(rv.v[p]);
                    ss += rf.x * rf.x + rf.y * rf.y;
                }
            }
        }
    }
    if constexpr (COMPUTE_INV) {
        float total_ss = block_sum_256(ss, smem);
        if (tid == 0) inv_rms_next[t] = rsqrtf(total_ss / static_cast<float>(N * H) + next_eps);
    }
}

template <int N, int G>
__global__ void post_res_mix_sparse_bwd_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16* __restrict__ d_res,
    __nv_bfloat16* __restrict__ d_sub,
    __nv_bfloat16* __restrict__ d_g_res,
    __nv_bfloat16* __restrict__ d_g_post,
    int64_t T, int64_t H, bool group_first,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float s_gr[16], s_gp[4 * G], s_red[8][16 + 4 * G];
    if (tid < 16) s_gr[tid] = __bfloat162float(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = __bfloat162float(g_post[t * (4 * G) + tid]);
    __syncthreads();

    float dgr[16] = {0}, dgp[4 * G] = {0};
    const bf16x8* res_t = reinterpret_cast<const bf16x8*>(res + (t * N) * H);
    const bf16x8* dy_t  = reinterpret_cast<const bf16x8*>(grad_out + (t * N) * H);
    bf16x8* dr_t        = reinterpret_cast<bf16x8*>(d_res + (t * N) * H);
    uint32_t upd_mask = (1u << u0) | (1u << u1) | (1u << u2) | (1u << u3);

    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 dy0 = dy_t[static_cast<int64_t>(u0) * H8 + d8];
        bf16x8 dy1 = dy_t[static_cast<int64_t>(u1) * H8 + d8];
        bf16x8 dy2 = dy_t[static_cast<int64_t>(u2) * H8 + d8];
        bf16x8 dy3 = dy_t[static_cast<int64_t>(u3) * H8 + d8];
        bf16x8 r0  = res_t[static_cast<int64_t>(u0) * H8 + d8];
        bf16x8 r1  = res_t[static_cast<int64_t>(u1) * H8 + d8];
        bf16x8 r2  = res_t[static_cast<int64_t>(u2) * H8 + d8];
        bf16x8 r3  = res_t[static_cast<int64_t>(u3) * H8 + d8];
        bf16x8 dr[4], ds[G], sv[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const bf16x8* sp = reinterpret_cast<const bf16x8*>(
                group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
            sv[g] = sp[d8];
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 y0 = __bfloat1622float2(dy0.v[p]), y1 = __bfloat1622float2(dy1.v[p]);
            float2 y2 = __bfloat1622float2(dy2.v[p]), y3 = __bfloat1622float2(dy3.v[p]);
            float2 f0 = __bfloat1622float2(r0.v[p]),  f1 = __bfloat1622float2(r1.v[p]);
            float2 f2 = __bfloat1622float2(r2.v[p]),  f3 = __bfloat1622float2(r3.v[p]);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float a0 = s_gr[0*4+n]*y0.x + s_gr[1*4+n]*y1.x + s_gr[2*4+n]*y2.x + s_gr[3*4+n]*y3.x;
                float a1 = s_gr[0*4+n]*y0.y + s_gr[1*4+n]*y1.y + s_gr[2*4+n]*y2.y + s_gr[3*4+n]*y3.y;
                dr[n].v[p] = __float22bfloat162_rn(make_float2(a0, a1));
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float2 sf = __bfloat1622float2(sv[g].v[p]);
                float a0 = s_gp[0*G+g]*y0.x + s_gp[1*G+g]*y1.x + s_gp[2*G+g]*y2.x + s_gp[3*G+g]*y3.x;
                float a1 = s_gp[0*G+g]*y0.y + s_gp[1*G+g]*y1.y + s_gp[2*G+g]*y2.y + s_gp[3*G+g]*y3.y;
                ds[g].v[p] = __float22bfloat162_rn(make_float2(a0, a1));
                dgp[0*G+g] += y0.x*sf.x + y0.y*sf.y; dgp[1*G+g] += y1.x*sf.x + y1.y*sf.y;
                dgp[2*G+g] += y2.x*sf.x + y2.y*sf.y; dgp[3*G+g] += y3.x*sf.x + y3.y*sf.y;
            }
            dgr[0]  += y0.x*f0.x + y0.y*f0.y; dgr[1]  += y0.x*f1.x + y0.y*f1.y;
            dgr[2]  += y0.x*f2.x + y0.y*f2.y; dgr[3]  += y0.x*f3.x + y0.y*f3.y;
            dgr[4]  += y1.x*f0.x + y1.y*f0.y; dgr[5]  += y1.x*f1.x + y1.y*f1.y;
            dgr[6]  += y1.x*f2.x + y1.y*f2.y; dgr[7]  += y1.x*f3.x + y1.y*f3.y;
            dgr[8]  += y2.x*f0.x + y2.y*f0.y; dgr[9]  += y2.x*f1.x + y2.y*f1.y;
            dgr[10] += y2.x*f2.x + y2.y*f2.y; dgr[11] += y2.x*f3.x + y2.y*f3.y;
            dgr[12] += y3.x*f0.x + y3.y*f0.y; dgr[13] += y3.x*f1.x + y3.y*f1.y;
            dgr[14] += y3.x*f2.x + y3.y*f2.y; dgr[15] += y3.x*f3.x + y3.y*f3.y;
        }
        dr_t[static_cast<int64_t>(u0) * H8 + d8] = dr[0];
        dr_t[static_cast<int64_t>(u1) * H8 + d8] = dr[1];
        dr_t[static_cast<int64_t>(u2) * H8 + d8] = dr[2];
        dr_t[static_cast<int64_t>(u3) * H8 + d8] = dr[3];
        #pragma unroll 4
        for (int n = 0; n < N; ++n) {
            if (upd_mask & (1u << n)) continue;
            int64_t off = static_cast<int64_t>(n) * H8 + d8;
            dr_t[off] = dy_t[off];
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            bf16x8* dsp = reinterpret_cast<bf16x8*>(
                group_first ? (d_sub + (static_cast<int64_t>(g) * T + t) * H) : (d_sub + (t * G + g) * H));
            dsp[d8] = ds[g];
        }
    }
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float v = warp_sum(dgr[i]); if (lane == 0) s_red[wid][i] = v; }
    #pragma unroll
    for (int i = 0; i < 4 * G; ++i) { float v = warp_sum(dgp[i]); if (lane == 0) s_red[wid][16 + i] = v; }
    __syncthreads();
    if (tid < 16) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_res[t * 16 + tid] = __float2bfloat16(acc);
    } else if (tid < 16 + 4 * G) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_post[t * (4 * G) + (tid - 16)] = __float2bfloat16(acc);
    }
}


__device__ __forceinline__ double warp_sum_f64(double val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffff, val, offset);
    }
    return val;
}

__device__ __forceinline__ double block_sum_256_f64(double val, double* smem) {
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    val = warp_sum_f64(val);
    if (lane == 0) smem[wid] = val;
    __syncthreads();
    val = (threadIdx.x < 8) ? smem[lane] : 0.0;
    if (wid == 0) val = warp_sum_f64(val);
    if (threadIdx.x == 0) smem[0] = val;
    __syncthreads();
    return smem[0];
}

// In-place sparse PostMapping + ResMapping (bf16v8):
// - NEVER reads or writes the N-4 untouched streams!
// - Saves old 4 streams (u0..u3) into old_4 [T, 4, H], overwrites res_buf[t, u0..u3] in-place.
// - Updates sum_sq[t] (fp64) incrementally and computes exact inv_rms_next[t] (fp32).
template <int N, int G, bool COMPUTE_INV>
__global__ void post_res_mix_sparse_inplace_inv_bf16v8_kernel(
    __nv_bfloat16* __restrict__ res_buf,
    double* __restrict__ sum_sq,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    __nv_bfloat16* __restrict__ old_4,
    float* __restrict__ inv_rms_next,
    int64_t T, int64_t H, bool group_first, float next_eps,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float s_gr[16], s_gp[4 * G];
    __shared__ double smem_f64[8];
    if (tid < 16) s_gr[tid] = __bfloat162float(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = __bfloat162float(g_post[t * (4 * G) + tid]);
    __syncthreads();

    bf16x8* res_t = reinterpret_cast<bf16x8*>(res_buf + (t * N) * H);
    bf16x8* old_t = reinterpret_cast<bf16x8*>(old_4 + (t * 4) * H);

    double delta_ss = 0.0;
    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 r0 = res_t[static_cast<int64_t>(u0) * H8 + d8];
        bf16x8 r1 = res_t[static_cast<int64_t>(u1) * H8 + d8];
        bf16x8 r2 = res_t[static_cast<int64_t>(u2) * H8 + d8];
        bf16x8 r3 = res_t[static_cast<int64_t>(u3) * H8 + d8];

        // Backup old 4 streams before in-place overwrite
        old_t[0 * H8 + d8] = r0;
        old_t[1 * H8 + d8] = r1;
        old_t[2 * H8 + d8] = r2;
        old_t[3 * H8 + d8] = r3;

        bf16x8 sv[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const bf16x8* sp = reinterpret_cast<const bf16x8*>(
                group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
            sv[g] = sp[d8];
        }

        bf16x8 ov[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f0 = __bfloat1622float2(r0.v[p]), f1 = __bfloat1622float2(r1.v[p]);
            float2 f2 = __bfloat1622float2(r2.v[p]), f3 = __bfloat1622float2(r3.v[p]);
            if constexpr (COMPUTE_INV) {
                delta_ss -= (double)f0.x * f0.x + (double)f0.y * f0.y
                          + (double)f1.x * f1.x + (double)f1.y * f1.y
                          + (double)f2.x * f2.x + (double)f2.y * f2.y
                          + (double)f3.x * f3.x + (double)f3.y * f3.y;
            }
            float2 sf[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) sf[g] = __bfloat1622float2(sv[g].v[p]);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                float a0 = s_gr[m*4+0]*f0.x + s_gr[m*4+1]*f1.x + s_gr[m*4+2]*f2.x + s_gr[m*4+3]*f3.x;
                float a1 = s_gr[m*4+0]*f0.y + s_gr[m*4+1]*f1.y + s_gr[m*4+2]*f2.y + s_gr[m*4+3]*f3.y;
                #pragma unroll
                for (int g = 0; g < G; ++g) { a0 += s_gp[m*G+g]*sf[g].x; a1 += s_gp[m*G+g]*sf[g].y; }
                __nv_bfloat162 packed = __float22bfloat162_rn(make_float2(a0, a1));
                ov[m].v[p] = packed;
                if constexpr (COMPUTE_INV) {
                    float2 ro = __bfloat1622float2(packed);
                    delta_ss += (double)ro.x * ro.x + (double)ro.y * ro.y;
                }
            }
        }
        res_t[static_cast<int64_t>(u0) * H8 + d8] = ov[0];
        res_t[static_cast<int64_t>(u1) * H8 + d8] = ov[1];
        res_t[static_cast<int64_t>(u2) * H8 + d8] = ov[2];
        res_t[static_cast<int64_t>(u3) * H8 + d8] = ov[3];
    }
    if constexpr (COMPUTE_INV) {
        double tot_delta = block_sum_256_f64(delta_ss, smem_f64);
        if (tid == 0) {
            double cur = sum_sq[t] + tot_delta;
            if (cur < 0.0) cur = 0.0;
            sum_sq[t] = cur;
            inv_rms_next[t] = rsqrtf(static_cast<float>(cur / static_cast<double>(N * H)) + next_eps);
        }
    }
}

// In-place sparse PostMapping + ResMapping backward + exact res_buf restore (bf16v8):
// - Reads old_4 [T, 4, H], sub, g_res, g_post, and d_res_buf[t, u0..u3].
// - Updates d_res_buf[t, u0..u3] IN-PLACE (untouched N-4 streams never read/written!).
// - Restores res_buf[t, u0..u3] = old_4[t, 0..3] IN-PLACE in the exact same pass!
template <int N, int G>
__global__ void post_res_mix_sparse_restore_bwd_bf16v8_kernel(
    __nv_bfloat16* __restrict__ res_buf,
    const __nv_bfloat16* __restrict__ old_4,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    __nv_bfloat16* __restrict__ d_res_buf,
    __nv_bfloat16* __restrict__ d_sub,
    __nv_bfloat16* __restrict__ d_g_res,
    __nv_bfloat16* __restrict__ d_g_post,
    int64_t T, int64_t H, bool group_first,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float s_gr[16], s_gp[4 * G], s_red[8][16 + 4 * G];
    if (tid < 16) s_gr[tid] = __bfloat162float(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = __bfloat162float(g_post[t * (4 * G) + tid]);
    __syncthreads();

    float dgr[16] = {0}, dgp[4 * G] = {0};
    bf16x8* res_t       = reinterpret_cast<bf16x8*>(res_buf + (t * N) * H);
    const bf16x8* old_t = reinterpret_cast<const bf16x8*>(old_4 + (t * 4) * H);
    bf16x8* dr_t        = reinterpret_cast<bf16x8*>(d_res_buf + (t * N) * H);

    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 dy0 = dr_t[static_cast<int64_t>(u0) * H8 + d8];
        bf16x8 dy1 = dr_t[static_cast<int64_t>(u1) * H8 + d8];
        bf16x8 dy2 = dr_t[static_cast<int64_t>(u2) * H8 + d8];
        bf16x8 dy3 = dr_t[static_cast<int64_t>(u3) * H8 + d8];

        bf16x8 r0  = old_t[0 * H8 + d8];
        bf16x8 r1  = old_t[1 * H8 + d8];
        bf16x8 r2  = old_t[2 * H8 + d8];
        bf16x8 r3  = old_t[3 * H8 + d8];

        // Restore res_buf[t, u0..u3] from old_4 in-place!
        res_t[static_cast<int64_t>(u0) * H8 + d8] = r0;
        res_t[static_cast<int64_t>(u1) * H8 + d8] = r1;
        res_t[static_cast<int64_t>(u2) * H8 + d8] = r2;
        res_t[static_cast<int64_t>(u3) * H8 + d8] = r3;

        bf16x8 dr[4], ds[G], sv[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const bf16x8* sp = reinterpret_cast<const bf16x8*>(
                group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
            sv[g] = sp[d8];
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 y0 = __bfloat1622float2(dy0.v[p]), y1 = __bfloat1622float2(dy1.v[p]);
            float2 y2 = __bfloat1622float2(dy2.v[p]), y3 = __bfloat1622float2(dy3.v[p]);
            float2 f0 = __bfloat1622float2(r0.v[p]),  f1 = __bfloat1622float2(r1.v[p]);
            float2 f2 = __bfloat1622float2(r2.v[p]),  f3 = __bfloat1622float2(r3.v[p]);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float a0 = s_gr[0*4+n]*y0.x + s_gr[1*4+n]*y1.x + s_gr[2*4+n]*y2.x + s_gr[3*4+n]*y3.x;
                float a1 = s_gr[0*4+n]*y0.y + s_gr[1*4+n]*y1.y + s_gr[2*4+n]*y2.y + s_gr[3*4+n]*y3.y;
                dr[n].v[p] = __float22bfloat162_rn(make_float2(a0, a1));
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float2 sf = __bfloat1622float2(sv[g].v[p]);
                float a0 = s_gp[0*G+g]*y0.x + s_gp[1*G+g]*y1.x + s_gp[2*G+g]*y2.x + s_gp[3*G+g]*y3.x;
                float a1 = s_gp[0*G+g]*y0.y + s_gp[1*G+g]*y1.y + s_gp[2*G+g]*y2.y + s_gp[3*G+g]*y3.y;
                ds[g].v[p] = __float22bfloat162_rn(make_float2(a0, a1));
                dgp[0*G+g] += y0.x*sf.x + y0.y*sf.y; dgp[1*G+g] += y1.x*sf.x + y1.y*sf.y;
                dgp[2*G+g] += y2.x*sf.x + y2.y*sf.y; dgp[3*G+g] += y3.x*sf.x + y3.y*sf.y;
            }
            dgr[0]  += y0.x*f0.x + y0.y*f0.y; dgr[1]  += y0.x*f1.x + y0.y*f1.y;
            dgr[2]  += y0.x*f2.x + y0.y*f2.y; dgr[3]  += y0.x*f3.x + y0.y*f3.y;
            dgr[4]  += y1.x*f0.x + y1.y*f0.y; dgr[5]  += y1.x*f1.x + y1.y*f1.y;
            dgr[6]  += y1.x*f2.x + y1.y*f2.y; dgr[7]  += y1.x*f3.x + y1.y*f3.y;
            dgr[8]  += y2.x*f0.x + y2.y*f0.y; dgr[9]  += y2.x*f1.x + y2.y*f1.y;
            dgr[10] += y2.x*f2.x + y2.y*f2.y; dgr[11] += y2.x*f3.x + y2.y*f3.y;
            dgr[12] += y3.x*f0.x + y3.y*f0.y; dgr[13] += y3.x*f1.x + y3.y*f1.y;
            dgr[14] += y3.x*f2.x + y3.y*f2.y; dgr[15] += y3.x*f3.x + y3.y*f3.y;
        }
        dr_t[static_cast<int64_t>(u0) * H8 + d8] = dr[0];
        dr_t[static_cast<int64_t>(u1) * H8 + d8] = dr[1];
        dr_t[static_cast<int64_t>(u2) * H8 + d8] = dr[2];
        dr_t[static_cast<int64_t>(u3) * H8 + d8] = dr[3];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            bf16x8* dsp = reinterpret_cast<bf16x8*>(
                group_first ? (d_sub + (static_cast<int64_t>(g) * T + t) * H) : (d_sub + (t * G + g) * H));
            dsp[d8] = ds[g];
        }
    }
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float v = warp_sum(dgr[i]); if (lane == 0) s_red[wid][i] = v; }
    #pragma unroll
    for (int i = 0; i < 4 * G; ++i) { float v = warp_sum(dgp[i]); if (lane == 0) s_red[wid][16 + i] = v; }
    __syncthreads();
    if (tid < 16) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_res[t * 16 + tid] = __float2bfloat16(acc);
    } else if (tid < 16 + 4 * G) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_post[t * (4 * G) + (tid - 16)] = __float2bfloat16(acc);
    }
}

// Generic scalar_t fallbacks (fp32/fp16/arbitrary H) for in-place sparse fwd & restore-bwd
template <typename scalar_t, int G, bool COMPUTE_INV>
__global__ void post_res_mix_sparse_inplace_inv_gen_kernel(
    scalar_t* __restrict__ res_buf,
    double* __restrict__ sum_sq,
    const scalar_t* __restrict__ sub,
    const scalar_t* __restrict__ g_res,
    const scalar_t* __restrict__ g_post,
    scalar_t* __restrict__ old_4,
    float* __restrict__ inv_rms_next,
    int64_t T, int64_t N, int64_t H, bool group_first, float next_eps,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_gr[16], s_gp[4 * G];
    __shared__ double smem_f64[8];
    if (tid < 16) s_gr[tid] = to_f32(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = to_f32(g_post[t * (4 * G) + tid]);
    __syncthreads();
    int us[4] = {u0, u1, u2, u3};

    double delta_ss = 0.0;
    for (int64_t d = tid; d < H; d += 256) {
        float r0 = to_f32(res_buf[(t * N + u0) * H + d]);
        float r1 = to_f32(res_buf[(t * N + u1) * H + d]);
        float r2 = to_f32(res_buf[(t * N + u2) * H + d]);
        float r3 = to_f32(res_buf[(t * N + u3) * H + d]);
        old_4[(t * 4 + 0) * H + d] = res_buf[(t * N + u0) * H + d];
        old_4[(t * 4 + 1) * H + d] = res_buf[(t * N + u1) * H + d];
        old_4[(t * 4 + 2) * H + d] = res_buf[(t * N + u2) * H + d];
        old_4[(t * 4 + 3) * H + d] = res_buf[(t * N + u3) * H + d];
        if constexpr (COMPUTE_INV) {
            delta_ss -= (double)r0 * r0 + (double)r1 * r1 + (double)r2 * r2 + (double)r3 * r3;
        }
        float s[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int64_t soff = group_first ? ((static_cast<int64_t>(g) * T + t) * H + d) : ((t * G + g) * H + d);
            s[g] = to_f32(sub[soff]);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float a = s_gr[m*4+0]*r0 + s_gr[m*4+1]*r1 + s_gr[m*4+2]*r2 + s_gr[m*4+3]*r3;
            #pragma unroll
            for (int g = 0; g < G; ++g) a += s_gp[m*G+g]*s[g];
            scalar_t out_v = from_f32<scalar_t>(a);
            res_buf[(t * N + us[m]) * H + d] = out_v;
            if constexpr (COMPUTE_INV) {
                double ro = (double)to_f32(out_v);
                delta_ss += ro * ro;
            }
        }
    }
    if constexpr (COMPUTE_INV) {
        double tot_delta = block_sum_256_f64(delta_ss, smem_f64);
        if (tid == 0) {
            double cur = sum_sq[t] + tot_delta;
            if (cur < 0.0) cur = 0.0;
            sum_sq[t] = cur;
            inv_rms_next[t] = rsqrtf(static_cast<float>(cur / static_cast<double>(N * H)) + next_eps);
        }
    }
}

template <typename scalar_t, int G>
__global__ void post_res_mix_sparse_restore_bwd_gen_kernel(
    scalar_t* __restrict__ res_buf,
    const scalar_t* __restrict__ old_4,
    const scalar_t* __restrict__ sub,
    const scalar_t* __restrict__ g_res,
    const scalar_t* __restrict__ g_post,
    scalar_t* __restrict__ d_res_buf,
    scalar_t* __restrict__ d_sub,
    scalar_t* __restrict__ d_g_res,
    scalar_t* __restrict__ d_g_post,
    int64_t T, int64_t N, int64_t H, bool group_first,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_gr[16], s_gp[4 * G], s_red[8][16 + 4 * G];
    if (tid < 16) s_gr[tid] = to_f32(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = to_f32(g_post[t * (4 * G) + tid]);
    __syncthreads();
    int us[4] = {u0, u1, u2, u3};

    float dgr[16] = {0}, dgp[4 * G] = {0};
    for (int64_t d = tid; d < H; d += 256) {
        float y0 = to_f32(d_res_buf[(t * N + u0) * H + d]);
        float y1 = to_f32(d_res_buf[(t * N + u1) * H + d]);
        float y2 = to_f32(d_res_buf[(t * N + u2) * H + d]);
        float y3 = to_f32(d_res_buf[(t * N + u3) * H + d]);
        scalar_t o0 = old_4[(t * 4 + 0) * H + d];
        scalar_t o1 = old_4[(t * 4 + 1) * H + d];
        scalar_t o2 = old_4[(t * 4 + 2) * H + d];
        scalar_t o3 = old_4[(t * 4 + 3) * H + d];
        res_buf[(t * N + u0) * H + d] = o0;
        res_buf[(t * N + u1) * H + d] = o1;
        res_buf[(t * N + u2) * H + d] = o2;
        res_buf[(t * N + u3) * H + d] = o3;
        float r0 = to_f32(o0), r1 = to_f32(o1), r2 = to_f32(o2), r3 = to_f32(o3);
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            float a = s_gr[0*4+n]*y0 + s_gr[1*4+n]*y1 + s_gr[2*4+n]*y2 + s_gr[3*4+n]*y3;
            d_res_buf[(t * N + us[n]) * H + d] = from_f32<scalar_t>(a);
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int64_t soff = group_first ? ((static_cast<int64_t>(g) * T + t) * H + d) : ((t * G + g) * H + d);
            float sf = to_f32(sub[soff]);
            float a = s_gp[0*G+g]*y0 + s_gp[1*G+g]*y1 + s_gp[2*G+g]*y2 + s_gp[3*G+g]*y3;
            d_sub[soff] = from_f32<scalar_t>(a);
            dgp[0*G+g] += y0 * sf; dgp[1*G+g] += y1 * sf;
            dgp[2*G+g] += y2 * sf; dgp[3*G+g] += y3 * sf;
        }
        dgr[0]  += y0*r0; dgr[1]  += y0*r1; dgr[2]  += y0*r2; dgr[3]  += y0*r3;
        dgr[4]  += y1*r0; dgr[5]  += y1*r1; dgr[6]  += y1*r2; dgr[7]  += y1*r3;
        dgr[8]  += y2*r0; dgr[9]  += y2*r1; dgr[10] += y2*r2; dgr[11] += y2*r3;
        dgr[12] += y3*r0; dgr[13] += y3*r1; dgr[14] += y3*r2; dgr[15] += y3*r3;
    }
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float v = warp_sum(dgr[i]); if (lane == 0) s_red[wid][i] = v; }
    #pragma unroll
    for (int i = 0; i < 4 * G; ++i) { float v = warp_sum(dgp[i]); if (lane == 0) s_red[wid][16 + i] = v; }
    __syncthreads();
    if (tid < 16) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_res[t * 16 + tid] = from_f32<scalar_t>(acc);
    } else if (tid < 16 + 4 * G) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_post[t * (4 * G) + (tid - 16)] = from_f32<scalar_t>(acc);
    }
}


// Zero-spill, single-d8-per-thread persistent-CTA backward for large N (N in {8, 16}, G=4):
// - THREADS=512 for 2048 < H <= 4096 (so H8 <= 512 -> EXACTLY 1 d8 per thread!)
// - THREADS=256 for H <= 2048 (EXACTLY 1 d8 per thread!)
// - Keeps u[4][8] (32 floats) in registers across Pass 1 -> Pass 2, then overwrites u with du!
// - Eliminates dg[4][N] (64-register spill!) by reducing 4 scalar dg floats per n on the fly!
// - Supports IN-PLACE update of d_res_buf (d_res_in == d_res_out) when ACCUM=true!
template <int N, int THREADS, bool ACCUM>
__global__ void pre_mix_rmsnorm_bwd_largeN_g4_v9_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ g_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ inv_rms,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16* __restrict__ d_res_buf,
    __nv_bfloat16* __restrict__ d_g_pre,
    float* __restrict__ d_norm_w_part,
    int64_t T, int64_t H, bool group_first
) {
    constexpr int NUM_WARPS = THREADS / 32;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int64_t H8 = H >> 3;
    bool active = (tid < H8);

    __shared__ float s_gp[4 * N];
    __shared__ float s_warp[4][NUM_WARPS];
    __shared__ float s_dot[4];

    const bf16x8* nw_ptr = reinterpret_cast<const bf16x8*>(norm_w);
    bf16x8 nw_reg;
    if (active) nw_reg = nw_ptr[tid];

    float dnw_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float inv_H = 1.0f / static_cast<float>(H);

    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        for (int idx = tid; idx < 4 * N; idx += THREADS) {
            s_gp[idx] = __bfloat162float(g_pre[t * (4 * N) + idx]);
        }
        __syncthreads();

        float ir0 = inv_rms[t * 4 + 0];
        float ir1 = inv_rms[t * 4 + 1];
        float ir2 = inv_rms[t * 4 + 2];
        float ir3 = inv_rms[t * 4 + 3];

        const bf16x8* res_t = reinterpret_cast<const bf16x8*>(res + (t * N) * H);
        bf16x8* dr_t = reinterpret_cast<bf16x8*>(d_res_buf + (t * N) * H);

        // Pass 1: compute u[4][8] (stays in registers!) + dot_g[0..3]
        float u0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float dot0 = 0.f, dot1 = 0.f, dot2 = 0.f, dot3 = 0.f;

        bf16x8 dy0_reg, dy1_reg, dy2_reg, dy3_reg;
        if (active) {
            #pragma unroll 4
            for (int n = 0; n < N; ++n) {
                bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + tid];
                float g0 = s_gp[0 * N + n], g1 = s_gp[1 * N + n];
                float g2 = s_gp[2 * N + n], g3 = s_gp[3 * N + n];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f = __bfloat1622float2(rn.v[p]);
                    u0[2*p] += g0 * f.x; u0[2*p+1] += g0 * f.y;
                    u1[2*p] += g1 * f.x; u1[2*p+1] += g1 * f.y;
                    u2[2*p] += g2 * f.x; u2[2*p+1] += g2 * f.y;
                    u3[2*p] += g3 * f.x; u3[2*p+1] += g3 * f.y;
                }
            }
            const bf16x8* dy0_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (0 * T + t) * H) : (grad_out + (t * 4 + 0) * H));
            const bf16x8* dy1_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (1 * T + t) * H) : (grad_out + (t * 4 + 1) * H));
            const bf16x8* dy2_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (2 * T + t) * H) : (grad_out + (t * 4 + 2) * H));
            const bf16x8* dy3_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (3 * T + t) * H) : (grad_out + (t * 4 + 3) * H));
            dy0_reg = dy0_p[tid];
            dy1_reg = dy1_p[tid];
            dy2_reg = dy2_p[tid];
            dy3_reg = dy3_p[tid];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(nw_reg.v[p]);
                float2 d0 = __bfloat1622float2(dy0_reg.v[p]);
                float2 d1 = __bfloat1622float2(dy1_reg.v[p]);
                float2 d2 = __bfloat1622float2(dy2_reg.v[p]);
                float2 d3 = __bfloat1622float2(dy3_reg.v[p]);
                dot0 += d0.x * wf.x * u0[2*p] + d0.y * wf.y * u0[2*p+1];
                dot1 += d1.x * wf.x * u1[2*p] + d1.y * wf.y * u1[2*p+1];
                dot2 += d2.x * wf.x * u2[2*p] + d2.y * wf.y * u2[2*p+1];
                dot3 += d3.x * wf.x * u3[2*p] + d3.y * wf.y * u3[2*p+1];
            }
        }

        // Single 4-way block reduction for s_dot[0..3]
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot0 += __shfl_down_sync(0xffffffff, dot0, offset);
            dot1 += __shfl_down_sync(0xffffffff, dot1, offset);
            dot2 += __shfl_down_sync(0xffffffff, dot2, offset);
            dot3 += __shfl_down_sync(0xffffffff, dot3, offset);
        }
        if (lane == 0) {
            s_warp[0][wid] = dot0;
            s_warp[1][wid] = dot1;
            s_warp[2][wid] = dot2;
            s_warp[3][wid] = dot3;
        }
        __syncthreads();
        if (tid < 4 * 32) {
            int g = tid >> 5;
            int l = tid & 31;
            float val = (l < NUM_WARPS) ? s_warp[g][l] : 0.f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                val += __shfl_down_sync(0xffffffff, val, offset);
            }
            if (l == 0) {
                float irg = (g == 0) ? ir0 : (g == 1 ? ir1 : (g == 2 ? ir2 : ir3));
                s_dot[g] = irg * irg * irg * val * inv_H;
            }
        }
        __syncthreads();

        // Accumulate dnw_acc and convert u0..u3 IN-PLACE into du0..du3 (0 extra regs!)
        if (active) {
            float sd0 = s_dot[0], sd1 = s_dot[1], sd2 = s_dot[2], sd3 = s_dot[3];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(nw_reg.v[p]);
                float2 d0 = __bfloat1622float2(dy0_reg.v[p]);
                float2 d1 = __bfloat1622float2(dy1_reg.v[p]);
                float2 d2 = __bfloat1622float2(dy2_reg.v[p]);
                float2 d3 = __bfloat1622float2(dy3_reg.v[p]);

                dnw_acc[2*p]   += d0.x * u0[2*p]   * ir0 + d1.x * u1[2*p]   * ir1 + d2.x * u2[2*p]   * ir2 + d3.x * u3[2*p]   * ir3;
                dnw_acc[2*p+1] += d0.y * u0[2*p+1] * ir0 + d1.y * u1[2*p+1] * ir1 + d2.y * u2[2*p+1] * ir2 + d3.y * u3[2*p+1] * ir3;

                u0[2*p]   = d0.x * wf.x * ir0 - sd0 * u0[2*p];
                u0[2*p+1] = d0.y * wf.y * ir0 - sd0 * u0[2*p+1];
                u1[2*p]   = d1.x * wf.x * ir1 - sd1 * u1[2*p];
                u1[2*p+1] = d1.y * wf.y * ir1 - sd1 * u1[2*p+1];
                u2[2*p]   = d2.x * wf.x * ir2 - sd2 * u2[2*p];
                u2[2*p+1] = d2.y * wf.y * ir2 - sd2 * u2[2*p+1];
                u3[2*p]   = d3.x * wf.x * ir3 - sd3 * u3[2*p];
                u3[2*p+1] = d3.y * wf.y * ir3 - sd3 * u3[2*p+1];
            }
        }

        // Pass 2: stream over n=0..N-1 in-place on d_res_buf and warp-reduce dg[0..3] on the fly!
        for (int n = 0; n < N; ++n) {
            float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;
            if (active) {
                int64_t off = static_cast<int64_t>(n) * H8 + tid;
                bf16x8 rn = res_t[off];
                bf16x8 dri;
                if constexpr (ACCUM) dri = dr_t[off];
                float g0 = s_gp[0 * N + n], g1 = s_gp[1 * N + n];
                float g2 = s_gp[2 * N + n], g3 = s_gp[3 * N + n];
                bf16x8 dro;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f = __bfloat1622float2(rn.v[p]);
                    float a0 = g0 * u0[2*p]   + g1 * u1[2*p]   + g2 * u2[2*p]   + g3 * u3[2*p];
                    float a1 = g0 * u0[2*p+1] + g1 * u1[2*p+1] + g2 * u2[2*p+1] + g3 * u3[2*p+1];
                    if constexpr (ACCUM) {
                        float2 iv = __bfloat1622float2(dri.v[p]);
                        a0 += iv.x; a1 += iv.y;
                    }
                    dro.v[p] = __float22bfloat162_rn(make_float2(a0, a1));
                    dg0 += u0[2*p] * f.x + u0[2*p+1] * f.y;
                    dg1 += u1[2*p] * f.x + u1[2*p+1] * f.y;
                    dg2 += u2[2*p] * f.x + u2[2*p+1] * f.y;
                    dg3 += u3[2*p] * f.x + u3[2*p+1] * f.y;
                }
                dr_t[off] = dro;
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dg0 += __shfl_down_sync(0xffffffff, dg0, offset);
                dg1 += __shfl_down_sync(0xffffffff, dg1, offset);
                dg2 += __shfl_down_sync(0xffffffff, dg2, offset);
                dg3 += __shfl_down_sync(0xffffffff, dg3, offset);
            }
            if (lane == 0) {
                s_warp[0][wid] = dg0;
                s_warp[1][wid] = dg1;
                s_warp[2][wid] = dg2;
                s_warp[3][wid] = dg3;
            }
            __syncthreads();
            if (tid < 4 * 32) {
                int g = tid >> 5;
                int l = tid & 31;
                float val = (l < NUM_WARPS) ? s_warp[g][l] : 0.f;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    val += __shfl_down_sync(0xffffffff, val, offset);
                }
                if (l == 0) {
                    d_g_pre[t * (4 * N) + g * N + n] = __float2bfloat16(val);
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        float* part_row = d_norm_w_part + static_cast<int64_t>(blockIdx.x) * H;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            part_row[tid * 8 + k] = dnw_acc[k];
        }
    }
}

// In-place sparse PostMapping + ResMapping reading pre-gathered old_4 (NO old_4 write!):
template <int N, int G, bool COMPUTE_INV>
__global__ void post_res_mix_sparse_inplace_from_old4_inv_bf16v8_kernel(
    __nv_bfloat16* __restrict__ res_buf,
    double* __restrict__ sum_sq,
    const __nv_bfloat16* __restrict__ old_4,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    float* __restrict__ inv_rms_next,
    int64_t T, int64_t H, bool group_first, float next_eps,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float s_gr[16], s_gp[4 * G];
    __shared__ double smem_f64[8];
    if (tid < 16) s_gr[tid] = __bfloat162float(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = __bfloat162float(g_post[t * (4 * G) + tid]);
    __syncthreads();

    bf16x8* res_t       = reinterpret_cast<bf16x8*>(res_buf + (t * N) * H);
    const bf16x8* old_t = reinterpret_cast<const bf16x8*>(old_4 + (t * 4) * H);

    double delta_ss = 0.0;
    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 r0 = old_t[0 * H8 + d8];
        bf16x8 r1 = old_t[1 * H8 + d8];
        bf16x8 r2 = old_t[2 * H8 + d8];
        bf16x8 r3 = old_t[3 * H8 + d8];

        bf16x8 sv[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const bf16x8* sp = reinterpret_cast<const bf16x8*>(
                group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
            sv[g] = sp[d8];
        }

        bf16x8 ov[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f0 = __bfloat1622float2(r0.v[p]), f1 = __bfloat1622float2(r1.v[p]);
            float2 f2 = __bfloat1622float2(r2.v[p]), f3 = __bfloat1622float2(r3.v[p]);
            if constexpr (COMPUTE_INV) {
                delta_ss -= (double)f0.x * f0.x + (double)f0.y * f0.y
                          + (double)f1.x * f1.x + (double)f1.y * f1.y
                          + (double)f2.x * f2.x + (double)f2.y * f2.y
                          + (double)f3.x * f3.x + (double)f3.y * f3.y;
            }
            float2 sf[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) sf[g] = __bfloat1622float2(sv[g].v[p]);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                float a0 = s_gr[m*4+0]*f0.x + s_gr[m*4+1]*f1.x + s_gr[m*4+2]*f2.x + s_gr[m*4+3]*f3.x;
                float a1 = s_gr[m*4+0]*f0.y + s_gr[m*4+1]*f1.y + s_gr[m*4+2]*f2.y + s_gr[m*4+3]*f3.y;
                #pragma unroll
                for (int g = 0; g < G; ++g) { a0 += s_gp[m*G+g]*sf[g].x; a1 += s_gp[m*G+g]*sf[g].y; }
                __nv_bfloat162 packed = __float22bfloat162_rn(make_float2(a0, a1));
                ov[m].v[p] = packed;
                if constexpr (COMPUTE_INV) {
                    float2 ro = __bfloat1622float2(packed);
                    delta_ss += (double)ro.x * ro.x + (double)ro.y * ro.y;
                }
            }
        }
        res_t[static_cast<int64_t>(u0) * H8 + d8] = ov[0];
        res_t[static_cast<int64_t>(u1) * H8 + d8] = ov[1];
        res_t[static_cast<int64_t>(u2) * H8 + d8] = ov[2];
        res_t[static_cast<int64_t>(u3) * H8 + d8] = ov[3];
    }
    if constexpr (COMPUTE_INV) {
        double tot_delta = block_sum_256_f64(delta_ss, smem_f64);
        if (tid == 0) {
            double cur = sum_sq[t] + tot_delta;
            if (cur < 0.0) cur = 0.0;
            sum_sq[t] = cur;
            inv_rms_next[t] = rsqrtf(static_cast<float>(cur / static_cast<double>(N * H)) + next_eps);
        }
    }
}

template <typename scalar_t, int G, bool COMPUTE_INV>
__global__ void post_res_mix_sparse_inplace_from_old4_inv_gen_kernel(
    scalar_t* __restrict__ res_buf,
    double* __restrict__ sum_sq,
    const scalar_t* __restrict__ old_4,
    const scalar_t* __restrict__ sub,
    const scalar_t* __restrict__ g_res,
    const scalar_t* __restrict__ g_post,
    float* __restrict__ inv_rms_next,
    int64_t T, int64_t N, int64_t H, bool group_first, float next_eps,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_gr[16], s_gp[4 * G];
    __shared__ double smem_f64[8];
    if (tid < 16) s_gr[tid] = to_f32(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = to_f32(g_post[t * (4 * G) + tid]);
    __syncthreads();
    int us[4] = {u0, u1, u2, u3};

    double delta_ss = 0.0;
    for (int64_t d = tid; d < H; d += 256) {
        float r0 = to_f32(old_4[(t * 4 + 0) * H + d]);
        float r1 = to_f32(old_4[(t * 4 + 1) * H + d]);
        float r2 = to_f32(old_4[(t * 4 + 2) * H + d]);
        float r3 = to_f32(old_4[(t * 4 + 3) * H + d]);
        if constexpr (COMPUTE_INV) {
            delta_ss -= (double)r0 * r0 + (double)r1 * r1 + (double)r2 * r2 + (double)r3 * r3;
        }
        float s[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int64_t soff = group_first ? ((static_cast<int64_t>(g) * T + t) * H + d) : ((t * G + g) * H + d);
            s[g] = to_f32(sub[soff]);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float a = s_gr[m*4+0]*r0 + s_gr[m*4+1]*r1 + s_gr[m*4+2]*r2 + s_gr[m*4+3]*r3;
            #pragma unroll
            for (int g = 0; g < G; ++g) a += s_gp[m*G+g]*s[g];
            scalar_t out_v = from_f32<scalar_t>(a);
            res_buf[(t * N + us[m]) * H + d] = out_v;
            if constexpr (COMPUTE_INV) {
                double ro = (double)to_f32(out_v);
                delta_ss += ro * ro;
            }
        }
    }
    if constexpr (COMPUTE_INV) {
        double tot_delta = block_sum_256_f64(delta_ss, smem_f64);
        if (tid == 0) {
            double cur = sum_sq[t] + tot_delta;
            if (cur < 0.0) cur = 0.0;
            sum_sq[t] = cur;
            inv_rms_next[t] = rsqrtf(static_cast<float>(cur / static_cast<double>(N * H)) + next_eps);
        }
    }
}


// ============================================================================
// v10 Lossless Fusions for Sparse TPHC8 / TPHC16 (N in {8, 16}, G=U=4):
//   1. post_res_mix_sparse_inplace_next_old4_inv_bf16v8_kernel:
//      Updates res_buf[u0..u3] in-place, updates fp64 sum_sq, AND fills next_old4[nu0..nu3]
//      directly from registers (for overlapping streams) / res_buf (non-overlapping),
//      eliminating ALL 126 inter-sublayer gather4_streams kernel calls!
//   2. pre_mix_bwd_du_from_hs_bf16v8_kernel:
//      Reconstructs u = hs_loc / (inv_r * norm_w) in O(1) w.r.t. N (ZERO 256 MiB res read!),
//      computes du [4, T, H] and d_norm_w via 264 persistent CTAs.
//   3. pre_mix_bwd_dg_bf16v8_kernel:
//      Streams res[t, n] against register-cached du[0..3] with grid=(T,1), zero spills.
//   4. pre_mix_dres_add_gamma_inplace_bf16v8_kernel:
//      Fuses d_res_buf += g_pre^T @ du + gamma * res into ONE 128-bit in-place pass,
//      completely eliminating the separate add_gamma_res kernel (saves 98 GB HBM traffic!).
// ============================================================================

template <int N, int G, bool COMPUTE_INV>
__global__ void post_res_mix_sparse_inplace_next_old4_inv_bf16v8_kernel(
    __nv_bfloat16* __restrict__ res_buf,
    double* __restrict__ sum_sq,
    const __nv_bfloat16* __restrict__ old_4,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    __nv_bfloat16* __restrict__ next_old4,
    float* __restrict__ inv_rms_next,
    int64_t T, int64_t H, bool group_first, float next_eps,
    int u0, int u1, int u2, int u3,
    int nu0, int nu1, int nu2, int nu3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float s_gr[16], s_gp[4 * G];
    __shared__ double smem_f64[8];
    if (tid < 16) s_gr[tid] = __bfloat162float(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = __bfloat162float(g_post[t * (4 * G) + tid]);
    __syncthreads();

    bf16x8* res_t       = reinterpret_cast<bf16x8*>(res_buf + (t * N) * H);
    const bf16x8* old_t = reinterpret_cast<const bf16x8*>(old_4 + (t * 4) * H);
    bf16x8* nold_t      = reinterpret_cast<bf16x8*>(next_old4 + (t * 4) * H);
    int nus[4] = {nu0, nu1, nu2, nu3};

    double delta_ss = 0.0;
    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 r0 = old_t[0 * H8 + d8];
        bf16x8 r1 = old_t[1 * H8 + d8];
        bf16x8 r2 = old_t[2 * H8 + d8];
        bf16x8 r3 = old_t[3 * H8 + d8];

        bf16x8 sv[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const bf16x8* sp = reinterpret_cast<const bf16x8*>(
                group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
            sv[g] = sp[d8];
        }

        bf16x8 ov[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f0 = __bfloat1622float2(r0.v[p]), f1 = __bfloat1622float2(r1.v[p]);
            float2 f2 = __bfloat1622float2(r2.v[p]), f3 = __bfloat1622float2(r3.v[p]);
            if constexpr (COMPUTE_INV) {
                delta_ss -= (double)f0.x * f0.x + (double)f0.y * f0.y
                          + (double)f1.x * f1.x + (double)f1.y * f1.y
                          + (double)f2.x * f2.x + (double)f2.y * f2.y
                          + (double)f3.x * f3.x + (double)f3.y * f3.y;
            }
            float2 sf[G];
            #pragma unroll
            for (int g = 0; g < G; ++g) sf[g] = __bfloat1622float2(sv[g].v[p]);
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                float a0 = s_gr[m*4+0]*f0.x + s_gr[m*4+1]*f1.x + s_gr[m*4+2]*f2.x + s_gr[m*4+3]*f3.x;
                float a1 = s_gr[m*4+0]*f0.y + s_gr[m*4+1]*f1.y + s_gr[m*4+2]*f2.y + s_gr[m*4+3]*f3.y;
                #pragma unroll
                for (int g = 0; g < G; ++g) { a0 += s_gp[m*G+g]*sf[g].x; a1 += s_gp[m*G+g]*sf[g].y; }
                __nv_bfloat162 packed = __float22bfloat162_rn(make_float2(a0, a1));
                ov[m].v[p] = packed;
                if constexpr (COMPUTE_INV) {
                    float2 ro = __bfloat1622float2(packed);
                    delta_ss += (double)ro.x * ro.x + (double)ro.y * ro.y;
                }
            }
        }
        res_t[static_cast<int64_t>(u0) * H8 + d8] = ov[0];
        res_t[static_cast<int64_t>(u1) * H8 + d8] = ov[1];
        res_t[static_cast<int64_t>(u2) * H8 + d8] = ov[2];
        res_t[static_cast<int64_t>(u3) * H8 + d8] = ov[3];

        // Directly populate next_old4 from registers (zero read for overlapping streams!)
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int nu = nus[k];
            bf16x8 nv;
            if      (nu == u0) nv = ov[0];
            else if (nu == u1) nv = ov[1];
            else if (nu == u2) nv = ov[2];
            else if (nu == u3) nv = ov[3];
            else               nv = res_t[static_cast<int64_t>(nu) * H8 + d8];
            nold_t[k * H8 + d8] = nv;
        }
    }
    if constexpr (COMPUTE_INV) {
        double tot_delta = block_sum_256_f64(delta_ss, smem_f64);
        if (tid == 0) {
            double cur = sum_sq[t] + tot_delta;
            if (cur < 0.0) cur = 0.0;
            sum_sq[t] = cur;
            inv_rms_next[t] = rsqrtf(static_cast<float>(cur / static_cast<double>(N * H)) + next_eps);
        }
    }
}

template <int THREADS>
__global__ void pre_mix_bwd_du_from_hs_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ hs_loc,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ inv_rms,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16* __restrict__ du_out,
    float* __restrict__ d_norm_w_part,
    int64_t T, int64_t H, bool group_first
) {
    constexpr int NUM_WARPS = THREADS / 32;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int64_t H8 = H >> 3;
    bool active = (tid < H8);

    __shared__ float s_warp[4][NUM_WARPS];
    __shared__ float s_dot[4];

    const bf16x8* nw_ptr = reinterpret_cast<const bf16x8*>(norm_w);
    float nw_f[8];
    float inv_nw_f[8];
    if (active) {
        bf16x8 nw_reg = nw_ptr[tid];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 wf = __bfloat1622float2(nw_reg.v[p]);
            nw_f[2*p]   = wf.x;
            nw_f[2*p+1] = wf.y;
            inv_nw_f[2*p]   = (fabsf(wf.x) > 1e-6f) ? (1.0f / wf.x) : 0.0f;
            inv_nw_f[2*p+1] = (fabsf(wf.y) > 1e-6f) ? (1.0f / wf.y) : 0.0f;
        }
    }

    float dnw_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float inv_H = 1.0f / static_cast<float>(H);

    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        float ir0 = inv_rms[t * 4 + 0];
        float ir1 = inv_rms[t * 4 + 1];
        float ir2 = inv_rms[t * 4 + 2];
        float ir3 = inv_rms[t * 4 + 3];

        float u0[8], u1[8], u2[8], u3[8];
        bf16x8 dy0_r, dy1_r, dy2_r, dy3_r;
        float dot0 = 0.f, dot1 = 0.f, dot2 = 0.f, dot3 = 0.f;

        if (active) {
            const bf16x8* hs0_p = reinterpret_cast<const bf16x8*>(group_first ? (hs_loc + (0 * T + t) * H) : (hs_loc + (t * 4 + 0) * H));
            const bf16x8* hs1_p = reinterpret_cast<const bf16x8*>(group_first ? (hs_loc + (1 * T + t) * H) : (hs_loc + (t * 4 + 1) * H));
            const bf16x8* hs2_p = reinterpret_cast<const bf16x8*>(group_first ? (hs_loc + (2 * T + t) * H) : (hs_loc + (t * 4 + 2) * H));
            const bf16x8* hs3_p = reinterpret_cast<const bf16x8*>(group_first ? (hs_loc + (3 * T + t) * H) : (hs_loc + (t * 4 + 3) * H));
            bf16x8 h0 = hs0_p[tid], h1 = hs1_p[tid], h2 = hs2_p[tid], h3 = hs3_p[tid];

            const bf16x8* dy0_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (0 * T + t) * H) : (grad_out + (t * 4 + 0) * H));
            const bf16x8* dy1_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (1 * T + t) * H) : (grad_out + (t * 4 + 1) * H));
            const bf16x8* dy2_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (2 * T + t) * H) : (grad_out + (t * 4 + 2) * H));
            const bf16x8* dy3_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (3 * T + t) * H) : (grad_out + (t * 4 + 3) * H));
            dy0_r = dy0_p[tid]; dy1_r = dy1_p[tid]; dy2_r = dy2_p[tid]; dy3_r = dy3_p[tid];

            // Note: u_norm = u * ir = hs / nw, so dot(dy * nw, u) * ir^3 = dot(dy, hs) * ir^2 !
            // Even cleaner: reconstruct u_norm[g] = hs[g] * inv_nw; dnw_acc += dy[g] * u_norm[g];
            // dot_g = sum(dy[g] * hs[g]); du[g] = ir[g] * (dy[g] * nw - (dot_g / H) * u_norm[g])!
            // WAIT: check identity!
            //   u_norm = u * ir; hs = u_norm * nw => dy * nw * u = dy * hs / ir
            //   => s_dot * u = (ir^3 * sum(dy * nw * u) / H) * u
            //                = (ir^2 * sum(dy * hs) / H) * (u_norm / ir)
            //                = ir * (sum(dy * hs) / H) * u_norm !
            //   => du = ir * (dy * nw - (sum(dy * hs) / H) * u_norm) !
            // ZERO divisions by ir AND fewer FP ops!
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f0 = __bfloat1622float2(h0.v[p]), f1 = __bfloat1622float2(h1.v[p]);
                float2 f2 = __bfloat1622float2(h2.v[p]), f3 = __bfloat1622float2(h3.v[p]);
                float2 d0 = __bfloat1622float2(dy0_r.v[p]), d1 = __bfloat1622float2(dy1_r.v[p]);
                float2 d2 = __bfloat1622float2(dy2_r.v[p]), d3 = __bfloat1622float2(dy3_r.v[p]);

                u0[2*p] = f0.x * inv_nw_f[2*p]; u0[2*p+1] = f0.y * inv_nw_f[2*p+1];
                u1[2*p] = f1.x * inv_nw_f[2*p]; u1[2*p+1] = f1.y * inv_nw_f[2*p+1];
                u2[2*p] = f2.x * inv_nw_f[2*p]; u2[2*p+1] = f2.y * inv_nw_f[2*p+1];
                u3[2*p] = f3.x * inv_nw_f[2*p]; u3[2*p+1] = f3.y * inv_nw_f[2*p+1];

                dnw_acc[2*p]   += d0.x * u0[2*p]   + d1.x * u1[2*p]   + d2.x * u2[2*p]   + d3.x * u3[2*p];
                dnw_acc[2*p+1] += d0.y * u0[2*p+1] + d1.y * u1[2*p+1] + d2.y * u2[2*p+1] + d3.y * u3[2*p+1];

                dot0 += d0.x * f0.x + d0.y * f0.y;
                dot1 += d1.x * f1.x + d1.y * f1.y;
                dot2 += d2.x * f2.x + d2.y * f2.y;
                dot3 += d3.x * f3.x + d3.y * f3.y;
            }
        }

        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot0 += __shfl_down_sync(0xffffffff, dot0, offset);
            dot1 += __shfl_down_sync(0xffffffff, dot1, offset);
            dot2 += __shfl_down_sync(0xffffffff, dot2, offset);
            dot3 += __shfl_down_sync(0xffffffff, dot3, offset);
        }
        if (lane == 0) {
            s_warp[0][wid] = dot0;
            s_warp[1][wid] = dot1;
            s_warp[2][wid] = dot2;
            s_warp[3][wid] = dot3;
        }
        __syncthreads();
        if (tid < 4 * 32) {
            int g = tid >> 5;
            int l = tid & 31;
            float val = (l < NUM_WARPS) ? s_warp[g][l] : 0.f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                val += __shfl_down_sync(0xffffffff, val, offset);
            }
            if (l == 0) s_dot[g] = val * inv_H;
        }
        __syncthreads();

        if (active) {
            float c0 = s_dot[0], c1 = s_dot[1], c2 = s_dot[2], c3 = s_dot[3];
            bf16x8 o0, o1, o2, o3;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 d0 = __bfloat1622float2(dy0_r.v[p]), d1 = __bfloat1622float2(dy1_r.v[p]);
                float2 d2 = __bfloat1622float2(dy2_r.v[p]), d3 = __bfloat1622float2(dy3_r.v[p]);
                float wx = nw_f[2*p], wy = nw_f[2*p+1];
                o0.v[p] = __float22bfloat162_rn(make_float2(ir0 * (d0.x * wx - c0 * u0[2*p]), ir0 * (d0.y * wy - c0 * u0[2*p+1])));
                o1.v[p] = __float22bfloat162_rn(make_float2(ir1 * (d1.x * wx - c1 * u1[2*p]), ir1 * (d1.y * wy - c1 * u1[2*p+1])));
                o2.v[p] = __float22bfloat162_rn(make_float2(ir2 * (d2.x * wx - c2 * u2[2*p]), ir2 * (d2.y * wy - c2 * u2[2*p+1])));
                o3.v[p] = __float22bfloat162_rn(make_float2(ir3 * (d3.x * wx - c3 * u3[2*p]), ir3 * (d3.y * wy - c3 * u3[2*p+1])));
            }
            // Write du in group_first layout [4, T, H]
            reinterpret_cast<bf16x8*>(du_out + (0 * T + t) * H)[tid] = o0;
            reinterpret_cast<bf16x8*>(du_out + (1 * T + t) * H)[tid] = o1;
            reinterpret_cast<bf16x8*>(du_out + (2 * T + t) * H)[tid] = o2;
            reinterpret_cast<bf16x8*>(du_out + (3 * T + t) * H)[tid] = o3;
        }
    }

    if (active) {
        float* part_row = d_norm_w_part + static_cast<int64_t>(blockIdx.x) * H;
        #pragma unroll
        for (int k = 0; k < 8; ++k) part_row[tid * 8 + k] = dnw_acc[k];
    }
}

template <int N, int THREADS>
__global__ void pre_mix_bwd_dg_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ du,
    __nv_bfloat16* __restrict__ d_g_pre,
    int64_t T, int64_t H
) {
    constexpr int NUM_WARPS = THREADS / 32;
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int64_t H8 = H >> 3;
    bool active = (tid < H8);

    __shared__ float s_warp[4][NUM_WARPS];

    float du0[8], du1[8], du2[8], du3[8];
    if (active) {
        bf16x8 d0 = reinterpret_cast<const bf16x8*>(du + (0 * T + t) * H)[tid];
        bf16x8 d1 = reinterpret_cast<const bf16x8*>(du + (1 * T + t) * H)[tid];
        bf16x8 d2 = reinterpret_cast<const bf16x8*>(du + (2 * T + t) * H)[tid];
        bf16x8 d3 = reinterpret_cast<const bf16x8*>(du + (3 * T + t) * H)[tid];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f0 = __bfloat1622float2(d0.v[p]), f1 = __bfloat1622float2(d1.v[p]);
            float2 f2 = __bfloat1622float2(d2.v[p]), f3 = __bfloat1622float2(d3.v[p]);
            du0[2*p] = f0.x; du0[2*p+1] = f0.y;
            du1[2*p] = f1.x; du1[2*p+1] = f1.y;
            du2[2*p] = f2.x; du2[2*p+1] = f2.y;
            du3[2*p] = f3.x; du3[2*p+1] = f3.y;
        }
    }

    const bf16x8* res_t = reinterpret_cast<const bf16x8*>(res + (t * N) * H);
    for (int n = 0; n < N; ++n) {
        float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;
        if (active) {
            bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + tid];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 f = __bfloat1622float2(rn.v[p]);
                dg0 += du0[2*p] * f.x + du0[2*p+1] * f.y;
                dg1 += du1[2*p] * f.x + du1[2*p+1] * f.y;
                dg2 += du2[2*p] * f.x + du2[2*p+1] * f.y;
                dg3 += du3[2*p] * f.x + du3[2*p+1] * f.y;
            }
        }
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dg0 += __shfl_down_sync(0xffffffff, dg0, offset);
            dg1 += __shfl_down_sync(0xffffffff, dg1, offset);
            dg2 += __shfl_down_sync(0xffffffff, dg2, offset);
            dg3 += __shfl_down_sync(0xffffffff, dg3, offset);
        }
        if (lane == 0) {
            s_warp[0][wid] = dg0;
            s_warp[1][wid] = dg1;
            s_warp[2][wid] = dg2;
            s_warp[3][wid] = dg3;
        }
        __syncthreads();
        if (tid < 4 * 32) {
            int g = tid >> 5;
            int l = tid & 31;
            float val = (l < NUM_WARPS) ? s_warp[g][l] : 0.f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                val += __shfl_down_sync(0xffffffff, val, offset);
            }
            if (l == 0) d_g_pre[t * (4 * N) + g * N + n] = __float2bfloat16(val);
        }
        __syncthreads();
    }
}


// ============================================================================
// v11 Zero-Extra-Memory Fused (du + d_g_pre + d_norm_w) Backward Kernel:
//   Eliminates hs_loc retention (-8.00 GiB peak memory!) AND merges du + d_g_pre
//   into ONE 264-CTA zero-spill kernel (keeps du in fp32 regs during Pass 2 ->
//   0 extra HBM read of du, total BWD traffic = 5*S_N + 3*S_G across 2 kernels).
// ============================================================================
template <int N, int THREADS>
__global__ void pre_mix_bwd_du_dg_largeN_g4_v11_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ g_pre,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ inv_rms,
    const __nv_bfloat16* __restrict__ grad_out,
    __nv_bfloat16* __restrict__ du_out,
    __nv_bfloat16* __restrict__ d_g_pre,
    float* __restrict__ d_norm_w_part,
    int64_t T, int64_t H, bool group_first
) {
    constexpr int NUM_WARPS = THREADS / 32;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int64_t H8 = H >> 3;
    bool active = (tid < H8);

    __shared__ float s_gp[4 * N];
    __shared__ float s_warp[4][NUM_WARPS];
    __shared__ float s_dot[4];

    const bf16x8* nw_ptr = reinterpret_cast<const bf16x8*>(norm_w);
    bf16x8 nw_reg;
    if (active) nw_reg = nw_ptr[tid];

    float dnw_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float inv_H = 1.0f / static_cast<float>(H);

    for (int64_t t = blockIdx.x; t < T; t += gridDim.x) {
        for (int idx = tid; idx < 4 * N; idx += THREADS) {
            s_gp[idx] = __bfloat162float(g_pre[t * (4 * N) + idx]);
        }
        __syncthreads();

        float ir0 = inv_rms[t * 4 + 0];
        float ir1 = inv_rms[t * 4 + 1];
        float ir2 = inv_rms[t * 4 + 2];
        float ir3 = inv_rms[t * 4 + 3];

        const bf16x8* res_t = reinterpret_cast<const bf16x8*>(res + (t * N) * H);

        // Pass 1: compute u[4][8] in registers + dot_g[0..3]
        float u0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u2[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float u3[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float dot0 = 0.f, dot1 = 0.f, dot2 = 0.f, dot3 = 0.f;

        bf16x8 dy0_reg, dy1_reg, dy2_reg, dy3_reg;
        if (active) {
            #pragma unroll 4
            for (int n = 0; n < N; ++n) {
                bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + tid];
                float g0 = s_gp[0 * N + n], g1 = s_gp[1 * N + n];
                float g2 = s_gp[2 * N + n], g3 = s_gp[3 * N + n];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f = __bfloat1622float2(rn.v[p]);
                    u0[2*p] += g0 * f.x; u0[2*p+1] += g0 * f.y;
                    u1[2*p] += g1 * f.x; u1[2*p+1] += g1 * f.y;
                    u2[2*p] += g2 * f.x; u2[2*p+1] += g2 * f.y;
                    u3[2*p] += g3 * f.x; u3[2*p+1] += g3 * f.y;
                }
            }
            const bf16x8* dy0_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (0 * T + t) * H) : (grad_out + (t * 4 + 0) * H));
            const bf16x8* dy1_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (1 * T + t) * H) : (grad_out + (t * 4 + 1) * H));
            const bf16x8* dy2_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (2 * T + t) * H) : (grad_out + (t * 4 + 2) * H));
            const bf16x8* dy3_p = reinterpret_cast<const bf16x8*>(group_first ? (grad_out + (3 * T + t) * H) : (grad_out + (t * 4 + 3) * H));
            dy0_reg = dy0_p[tid];
            dy1_reg = dy1_p[tid];
            dy2_reg = dy2_p[tid];
            dy3_reg = dy3_p[tid];
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(nw_reg.v[p]);
                float2 d0 = __bfloat1622float2(dy0_reg.v[p]);
                float2 d1 = __bfloat1622float2(dy1_reg.v[p]);
                float2 d2 = __bfloat1622float2(dy2_reg.v[p]);
                float2 d3 = __bfloat1622float2(dy3_reg.v[p]);
                dot0 += d0.x * wf.x * u0[2*p] + d0.y * wf.y * u0[2*p+1];
                dot1 += d1.x * wf.x * u1[2*p] + d1.y * wf.y * u1[2*p+1];
                dot2 += d2.x * wf.x * u2[2*p] + d2.y * wf.y * u2[2*p+1];
                dot3 += d3.x * wf.x * u3[2*p] + d3.y * wf.y * u3[2*p+1];
            }
        }

        // Single 4-way block reduction for s_dot[0..3]
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            dot0 += __shfl_down_sync(0xffffffff, dot0, offset);
            dot1 += __shfl_down_sync(0xffffffff, dot1, offset);
            dot2 += __shfl_down_sync(0xffffffff, dot2, offset);
            dot3 += __shfl_down_sync(0xffffffff, dot3, offset);
        }
        if (lane == 0) {
            s_warp[0][wid] = dot0;
            s_warp[1][wid] = dot1;
            s_warp[2][wid] = dot2;
            s_warp[3][wid] = dot3;
        }
        __syncthreads();
        if (tid < 4 * 32) {
            int g = tid >> 5;
            int l = tid & 31;
            float val = (l < NUM_WARPS) ? s_warp[g][l] : 0.f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                val += __shfl_down_sync(0xffffffff, val, offset);
            }
            if (l == 0) {
                float irg = (g == 0) ? ir0 : (g == 1 ? ir1 : (g == 2 ? ir2 : ir3));
                s_dot[g] = irg * irg * irg * val * inv_H;
            }
        }
        __syncthreads();

        // Accumulate dnw_acc, convert u0..u3 IN-PLACE into du0..du3, and write du_out [4, T, H]
        if (active) {
            float sd0 = s_dot[0], sd1 = s_dot[1], sd2 = s_dot[2], sd3 = s_dot[3];
            bf16x8 o0, o1, o2, o3;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                float2 wf = __bfloat1622float2(nw_reg.v[p]);
                float2 d0 = __bfloat1622float2(dy0_reg.v[p]);
                float2 d1 = __bfloat1622float2(dy1_reg.v[p]);
                float2 d2 = __bfloat1622float2(dy2_reg.v[p]);
                float2 d3 = __bfloat1622float2(dy3_reg.v[p]);

                dnw_acc[2*p]   += d0.x * u0[2*p]   * ir0 + d1.x * u1[2*p]   * ir1 + d2.x * u2[2*p]   * ir2 + d3.x * u3[2*p]   * ir3;
                dnw_acc[2*p+1] += d0.y * u0[2*p+1] * ir0 + d1.y * u1[2*p+1] * ir1 + d2.y * u2[2*p+1] * ir2 + d3.y * u3[2*p+1] * ir3;

                u0[2*p]   = d0.x * wf.x * ir0 - sd0 * u0[2*p];
                u0[2*p+1] = d0.y * wf.y * ir0 - sd0 * u0[2*p+1];
                u1[2*p]   = d1.x * wf.x * ir1 - sd1 * u1[2*p];
                u1[2*p+1] = d1.y * wf.y * ir1 - sd1 * u1[2*p+1];
                u2[2*p]   = d2.x * wf.x * ir2 - sd2 * u2[2*p];
                u2[2*p+1] = d2.y * wf.y * ir2 - sd2 * u2[2*p+1];
                u3[2*p]   = d3.x * wf.x * ir3 - sd3 * u3[2*p];
                u3[2*p+1] = d3.y * wf.y * ir3 - sd3 * u3[2*p+1];

                o0.v[p] = __float22bfloat162_rn(make_float2(u0[2*p], u0[2*p+1]));
                o1.v[p] = __float22bfloat162_rn(make_float2(u1[2*p], u1[2*p+1]));
                o2.v[p] = __float22bfloat162_rn(make_float2(u2[2*p], u2[2*p+1]));
                o3.v[p] = __float22bfloat162_rn(make_float2(u3[2*p], u3[2*p+1]));
            }
            reinterpret_cast<bf16x8*>(du_out + (0 * T + t) * H)[tid] = o0;
            reinterpret_cast<bf16x8*>(du_out + (1 * T + t) * H)[tid] = o1;
            reinterpret_cast<bf16x8*>(du_out + (2 * T + t) * H)[tid] = o2;
            reinterpret_cast<bf16x8*>(du_out + (3 * T + t) * H)[tid] = o3;
        }

        // Pass 2: stream res ONLY (NO d_res touch!) and warp-reduce d_g_pre[0..3] from fp32 du regs
        for (int n = 0; n < N; ++n) {
            float dg0 = 0.f, dg1 = 0.f, dg2 = 0.f, dg3 = 0.f;
            if (active) {
                bf16x8 rn = res_t[static_cast<int64_t>(n) * H8 + tid];
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    float2 f = __bfloat1622float2(rn.v[p]);
                    dg0 += u0[2*p] * f.x + u0[2*p+1] * f.y;
                    dg1 += u1[2*p] * f.x + u1[2*p+1] * f.y;
                    dg2 += u2[2*p] * f.x + u2[2*p+1] * f.y;
                    dg3 += u3[2*p] * f.x + u3[2*p+1] * f.y;
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dg0 += __shfl_down_sync(0xffffffff, dg0, offset);
                dg1 += __shfl_down_sync(0xffffffff, dg1, offset);
                dg2 += __shfl_down_sync(0xffffffff, dg2, offset);
                dg3 += __shfl_down_sync(0xffffffff, dg3, offset);
            }
            if (lane == 0) {
                s_warp[0][wid] = dg0;
                s_warp[1][wid] = dg1;
                s_warp[2][wid] = dg2;
                s_warp[3][wid] = dg3;
            }
            __syncthreads();
            if (tid < 4 * 32) {
                int g = tid >> 5;
                int l = tid & 31;
                float val = (l < NUM_WARPS) ? s_warp[g][l] : 0.f;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    val += __shfl_down_sync(0xffffffff, val, offset);
                }
                if (l == 0) {
                    d_g_pre[t * (4 * N) + g * N + n] = __float2bfloat16(val);
                }
            }
            __syncthreads();
        }
    }

    if (active) {
        float* part_row = d_norm_w_part + static_cast<int64_t>(blockIdx.x) * H;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            part_row[tid * 8 + k] = dnw_acc[k];
        }
    }
}

template <int N, int THREADS>
__global__ void pre_mix_dres_add_gamma_inplace_bf16v8_kernel(
    __nv_bfloat16* __restrict__ d_res_buf,
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ g_pre,
    const __nv_bfloat16* __restrict__ du,
    const float* __restrict__ gamma,
    int64_t T, int64_t H
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;

    __shared__ float s_gp[4 * N];
    for (int idx = tid; idx < 4 * N; idx += THREADS) {
        s_gp[idx] = __bfloat162float(g_pre[t * (4 * N) + idx]);
    }
    __syncthreads();

    if (tid >= H8) return;

    float gam = gamma[t];
    float du0[8], du1[8], du2[8], du3[8];
    bf16x8 d0 = reinterpret_cast<const bf16x8*>(du + (0 * T + t) * H)[tid];
    bf16x8 d1 = reinterpret_cast<const bf16x8*>(du + (1 * T + t) * H)[tid];
    bf16x8 d2 = reinterpret_cast<const bf16x8*>(du + (2 * T + t) * H)[tid];
    bf16x8 d3 = reinterpret_cast<const bf16x8*>(du + (3 * T + t) * H)[tid];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 f0 = __bfloat1622float2(d0.v[p]), f1 = __bfloat1622float2(d1.v[p]);
        float2 f2 = __bfloat1622float2(d2.v[p]), f3 = __bfloat1622float2(d3.v[p]);
        du0[2*p] = f0.x; du0[2*p+1] = f0.y;
        du1[2*p] = f1.x; du1[2*p+1] = f1.y;
        du2[2*p] = f2.x; du2[2*p+1] = f2.y;
        du3[2*p] = f3.x; du3[2*p+1] = f3.y;
    }

    const bf16x8* res_t = reinterpret_cast<const bf16x8*>(res + (t * N) * H);
    bf16x8* dr_t = reinterpret_cast<bf16x8*>(d_res_buf + (t * N) * H);

    #pragma unroll 4
    for (int n = 0; n < N; ++n) {
        int64_t off = static_cast<int64_t>(n) * H8 + tid;
        bf16x8 rn = res_t[off];
        bf16x8 dri = dr_t[off];
        float g0 = s_gp[0 * N + n], g1 = s_gp[1 * N + n];
        float g2 = s_gp[2 * N + n], g3 = s_gp[3 * N + n];
        bf16x8 dro;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 rf = __bfloat1622float2(rn.v[p]);
            float2 iv = __bfloat1622float2(dri.v[p]);
            float a0 = iv.x + gam * rf.x + g0 * du0[2*p]   + g1 * du1[2*p]   + g2 * du2[2*p]   + g3 * du3[2*p];
            float a1 = iv.y + gam * rf.y + g0 * du0[2*p+1] + g1 * du1[2*p+1] + g2 * du2[2*p+1] + g3 * du3[2*p+1];
            dro.v[p] = __float22bfloat162_rn(make_float2(a0, a1));
        }
        dr_t[off] = dro;
    }
}


// In-place dense N=4 PostMapping + ResMapping backward (zero d_res allocation!)
template <int G>
__global__ void post_res_mix_bwd_inplace_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ res,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    __nv_bfloat16* d_res_buf,
    __nv_bfloat16* __restrict__ d_sub,
    __nv_bfloat16* __restrict__ d_g_res,
    __nv_bfloat16* __restrict__ d_g_post,
    int64_t T, int64_t H, bool group_first
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float s_gr[16], s_gp[4 * G], s_red[8][16 + 4 * G];
    if (tid < 16) s_gr[tid] = __bfloat162float(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = __bfloat162float(g_post[t * (4 * G) + tid]);
    __syncthreads();

    float dgr[16] = {0}, dgp[4 * G] = {0};
    const bf16x8* r0_p  = reinterpret_cast<const bf16x8*>(res + (t * 4 + 0) * H);
    const bf16x8* r1_p  = reinterpret_cast<const bf16x8*>(res + (t * 4 + 1) * H);
    const bf16x8* r2_p  = reinterpret_cast<const bf16x8*>(res + (t * 4 + 2) * H);
    const bf16x8* r3_p  = reinterpret_cast<const bf16x8*>(res + (t * 4 + 3) * H);
    bf16x8* dr0_p = reinterpret_cast<bf16x8*>(d_res_buf + (t * 4 + 0) * H);
    bf16x8* dr1_p = reinterpret_cast<bf16x8*>(d_res_buf + (t * 4 + 1) * H);
    bf16x8* dr2_p = reinterpret_cast<bf16x8*>(d_res_buf + (t * 4 + 2) * H);
    bf16x8* dr3_p = reinterpret_cast<bf16x8*>(d_res_buf + (t * 4 + 3) * H);

    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 dy0 = dr0_p[d8], dy1 = dr1_p[d8], dy2 = dr2_p[d8], dy3 = dr3_p[d8];
        bf16x8 r0  = r0_p[d8],  r1  = r1_p[d8],  r2  = r2_p[d8],  r3  = r3_p[d8];
        bf16x8 dr[4], ds[G], sv[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const bf16x8* sp = reinterpret_cast<const bf16x8*>(
                group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
            sv[g] = sp[d8];
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 y0 = __bfloat1622float2(dy0.v[p]), y1 = __bfloat1622float2(dy1.v[p]);
            float2 y2 = __bfloat1622float2(dy2.v[p]), y3 = __bfloat1622float2(dy3.v[p]);
            float2 f0 = __bfloat1622float2(r0.v[p]),  f1 = __bfloat1622float2(r1.v[p]);
            float2 f2 = __bfloat1622float2(r2.v[p]),  f3 = __bfloat1622float2(r3.v[p]);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                float a0 = s_gr[0*4+n]*y0.x + s_gr[1*4+n]*y1.x + s_gr[2*4+n]*y2.x + s_gr[3*4+n]*y3.x;
                float a1 = s_gr[0*4+n]*y0.y + s_gr[1*4+n]*y1.y + s_gr[2*4+n]*y2.y + s_gr[3*4+n]*y3.y;
                dr[n].v[p] = __float22bfloat162_rn(make_float2(a0, a1));
            }
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float2 sf = __bfloat1622float2(sv[g].v[p]);
                float a0 = s_gp[0*G+g]*y0.x + s_gp[1*G+g]*y1.x + s_gp[2*G+g]*y2.x + s_gp[3*G+g]*y3.x;
                float a1 = s_gp[0*G+g]*y0.y + s_gp[1*G+g]*y1.y + s_gp[2*G+g]*y2.y + s_gp[3*G+g]*y3.y;
                ds[g].v[p] = __float22bfloat162_rn(make_float2(a0, a1));
                dgp[0*G+g] += y0.x*sf.x + y0.y*sf.y; dgp[1*G+g] += y1.x*sf.x + y1.y*sf.y;
                dgp[2*G+g] += y2.x*sf.x + y2.y*sf.y; dgp[3*G+g] += y3.x*sf.x + y3.y*sf.y;
            }
            dgr[0]  += y0.x*f0.x + y0.y*f0.y; dgr[1]  += y0.x*f1.x + y0.y*f1.y;
            dgr[2]  += y0.x*f2.x + y0.y*f2.y; dgr[3]  += y0.x*f3.x + y0.y*f3.y;
            dgr[4]  += y1.x*f0.x + y1.y*f0.y; dgr[5]  += y1.x*f1.x + y1.y*f1.y;
            dgr[6]  += y1.x*f2.x + y1.y*f2.y; dgr[7]  += y1.x*f3.x + y1.y*f3.y;
            dgr[8]  += y2.x*f0.x + y2.y*f0.y; dgr[9]  += y2.x*f1.x + y2.y*f1.y;
            dgr[10] += y2.x*f2.x + y2.y*f2.y; dgr[11] += y2.x*f3.x + y2.y*f3.y;
            dgr[12] += y3.x*f0.x + y3.y*f0.y; dgr[13] += y3.x*f1.x + y3.y*f1.y;
            dgr[14] += y3.x*f2.x + y3.y*f2.y; dgr[15] += y3.x*f3.x + y3.y*f3.y;
        }
        dr0_p[d8] = dr[0]; dr1_p[d8] = dr[1]; dr2_p[d8] = dr[2]; dr3_p[d8] = dr[3];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            bf16x8* dsp = reinterpret_cast<bf16x8*>(
                group_first ? (d_sub + (static_cast<int64_t>(g) * T + t) * H) : (d_sub + (t * G + g) * H));
            dsp[d8] = ds[g];
        }
    }
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float v = warp_sum(dgr[i]); if (lane == 0) s_red[wid][i] = v; }
    #pragma unroll
    for (int i = 0; i < 4 * G; ++i) { float v = warp_sum(dgp[i]); if (lane == 0) s_red[wid][16 + i] = v; }
    __syncthreads();
    if (tid < 16) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_res[t * 16 + tid] = __float2bfloat16(acc);
    } else if (tid < 16 + 4 * G) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_post[t * (4 * G) + (tid - 16)] = __float2bfloat16(acc);
    }
}

struct __align__(8) bf16x4 {
    __nv_bfloat162 v[2];
};

// Single-pass fused gate weight grad + layernorm weight grad in-place accumulation
__global__ void accum_gate_grad_and_dln_bf16v4_kernel(
    const __nv_bfloat16* __restrict__ dW,
    const __nv_bfloat16* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ ln_w,
    __nv_bfloat16* __restrict__ d_gate_w_acc,
    __nv_bfloat16* __restrict__ d_ln_w_acc,
    int64_t K, int64_t D4
) {
    int64_t d4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d4 >= D4) return;

    const bf16x4* ln_p  = reinterpret_cast<const bf16x4*>(ln_w);
    bf16x4* dln_p = reinterpret_cast<bf16x4*>(d_ln_w_acc);
    bf16x4 lnv = ln_p[d4];
    bf16x4 dlnv = dln_p[d4];
    float2 l0 = __bfloat1622float2(lnv.v[0]);
    float2 l1 = __bfloat1622float2(lnv.v[1]);
    float2 dl0 = __bfloat1622float2(dlnv.v[0]);
    float2 dl1 = __bfloat1622float2(dlnv.v[1]);

    const bf16x4* dw_p = reinterpret_cast<const bf16x4*>(dW);
    const bf16x4* gw_p = reinterpret_cast<const bf16x4*>(gate_w);
    bf16x4* dg_p = reinterpret_cast<bf16x4*>(d_gate_w_acc);

    for (int64_t k = 0; k < K; ++k) {
        int64_t off = k * D4 + d4;
        bf16x4 dwv = dw_p[off];
        bf16x4 gwv = gw_p[off];
        bf16x4 dgv = dg_p[off];
        float2 dw0 = __bfloat1622float2(dwv.v[0]), dw1 = __bfloat1622float2(dwv.v[1]);
        float2 gw0 = __bfloat1622float2(gwv.v[0]), gw1 = __bfloat1622float2(gwv.v[1]);
        float2 dg0 = __bfloat1622float2(dgv.v[0]), dg1 = __bfloat1622float2(dgv.v[1]);

        dg0.x += dw0.x * l0.x; dg0.y += dw0.y * l0.y;
        dg1.x += dw1.x * l1.x; dg1.y += dw1.y * l1.y;
        bf16x4 out_dg;
        out_dg.v[0] = __float22bfloat162_rn(dg0);
        out_dg.v[1] = __float22bfloat162_rn(dg1);
        dg_p[off] = out_dg;

        dl0.x += dw0.x * gw0.x; dl0.y += dw0.y * gw0.y;
        dl1.x += dw1.x * gw1.x; dl1.y += dw1.y * gw1.y;
    }

    bf16x4 out_dln;
    out_dln.v[0] = __float22bfloat162_rn(dl0);
    out_dln.v[1] = __float22bfloat162_rn(dl1);
    dln_p[d4] = out_dln;
}

__global__ void accum_gate_grad_and_dln_sparse_bf16v4_kernel(
    const __nv_bfloat16* __restrict__ dW_pr,
    const __nv_bfloat16* __restrict__ gpr_w,
    const __nv_bfloat16* __restrict__ ln_w,
    __nv_bfloat16* __restrict__ d_gpr_w_acc,
    __nv_bfloat16* __restrict__ d_ln_w_acc,
    int64_t K, int64_t H4,
    int u0, int u1, int u2, int u3
) {
    int64_t D4 = 4 * H4;
    int64_t d4 = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (d4 >= D4) return;
    int slot = static_cast<int>(d4 / H4);
    int64_t h4 = d4 - static_cast<int64_t>(slot) * H4;
    int stream_idx = (slot == 0) ? u0 : (slot == 1 ? u1 : (slot == 2 ? u2 : u3));
    int64_t ln_d4 = static_cast<int64_t>(stream_idx) * H4 + h4;

    const bf16x4* ln_p  = reinterpret_cast<const bf16x4*>(ln_w);
    bf16x4* dln_p = reinterpret_cast<bf16x4*>(d_ln_w_acc);
    bf16x4 lnv = ln_p[ln_d4];
    bf16x4 dlnv = dln_p[ln_d4];
    float2 l0 = __bfloat1622float2(lnv.v[0]);
    float2 l1 = __bfloat1622float2(lnv.v[1]);
    float2 dl0 = __bfloat1622float2(dlnv.v[0]);
    float2 dl1 = __bfloat1622float2(dlnv.v[1]);

    const bf16x4* dw_p = reinterpret_cast<const bf16x4*>(dW_pr);
    const bf16x4* gw_p = reinterpret_cast<const bf16x4*>(gpr_w);
    bf16x4* dg_p = reinterpret_cast<bf16x4*>(d_gpr_w_acc);

    for (int64_t k = 0; k < K; ++k) {
        int64_t off = k * D4 + d4;
        bf16x4 dwv = dw_p[off];
        bf16x4 gwv = gw_p[off];
        bf16x4 dgv = dg_p[off];
        float2 dw0 = __bfloat1622float2(dwv.v[0]), dw1 = __bfloat1622float2(dwv.v[1]);
        float2 gw0 = __bfloat1622float2(gwv.v[0]), gw1 = __bfloat1622float2(gwv.v[1]);
        float2 dg0 = __bfloat1622float2(dgv.v[0]), dg1 = __bfloat1622float2(dgv.v[1]);

        dg0.x += dw0.x * l0.x; dg0.y += dw0.y * l0.y;
        dg1.x += dw1.x * l1.x; dg1.y += dw1.y * l1.y;
        bf16x4 out_dg;
        out_dg.v[0] = __float22bfloat162_rn(dg0);
        out_dg.v[1] = __float22bfloat162_rn(dg1);
        dg_p[off] = out_dg;

        dl0.x += dw0.x * gw0.x; dl0.y += dw0.y * gw0.y;
        dl1.x += dw1.x * gw1.x; dl1.y += dw1.y * gw1.y;
    }

    bf16x4 out_dln;
    out_dln.v[0] = __float22bfloat162_rn(dl0);
    out_dln.v[1] = __float22bfloat162_rn(dl1);
    dln_p[ln_d4] = out_dln;
}


// Prefill-only in-place sparse PostMapping + ResMapping + incremental fp64 sum_sq + inv_rms
// ZERO old_4 write and ZERO next_old4 gather/write (-1024 MiB/sublayer on 8B Prefill!)
template <int N, int G, bool COMPUTE_INV>
__global__ void post_res_mix_sparse_inplace_prefill_inv_bf16v8_kernel(
    __nv_bfloat16* __restrict__ res_buf,
    double* __restrict__ sum_sq,
    const __nv_bfloat16* __restrict__ sub,
    const __nv_bfloat16* __restrict__ g_res,
    const __nv_bfloat16* __restrict__ g_post,
    float* __restrict__ inv_rms_next,
    int64_t T, int64_t H, bool group_first, float next_eps,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    int64_t H8 = H >> 3;
    __shared__ float s_gr[16], s_gp[4 * G];
    __shared__ double s_dred[8];
    if (tid < 16) s_gr[tid] = __bfloat162float(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = __bfloat162float(g_post[t * (4 * G) + tid]);
    __syncthreads();

    bf16x8* ru0 = reinterpret_cast<bf16x8*>(res_buf + (t * N + u0) * H);
    bf16x8* ru1 = reinterpret_cast<bf16x8*>(res_buf + (t * N + u1) * H);
    bf16x8* ru2 = reinterpret_cast<bf16x8*>(res_buf + (t * N + u2) * H);
    bf16x8* ru3 = reinterpret_cast<bf16x8*>(res_buf + (t * N + u3) * H);

    double delta_sq = 0.0;
    for (int64_t d8 = tid; d8 < H8; d8 += 256) {
        bf16x8 r0 = ru0[d8], r1 = ru1[d8], r2 = ru2[d8], r3 = ru3[d8];
        bf16x8 sv[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            const bf16x8* sp = reinterpret_cast<const bf16x8*>(
                group_first ? (sub + (static_cast<int64_t>(g) * T + t) * H) : (sub + (t * G + g) * H));
            sv[g] = sp[d8];
        }
        bf16x8 o0, o1, o2, o3;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 f0 = __bfloat1622float2(r0.v[p]), f1 = __bfloat1622float2(r1.v[p]);
            float2 f2 = __bfloat1622float2(r2.v[p]), f3 = __bfloat1622float2(r3.v[p]);
            if constexpr (COMPUTE_INV) {
                delta_sq -= (double)f0.x*f0.x + (double)f0.y*f0.y + (double)f1.x*f1.x + (double)f1.y*f1.y
                          + (double)f2.x*f2.x + (double)f2.y*f2.y + (double)f3.x*f3.x + (double)f3.y*f3.y;
            }
            float a0 = s_gr[0]*f0.x + s_gr[1]*f1.x + s_gr[2]*f2.x + s_gr[3]*f3.x;
            float b0 = s_gr[0]*f0.y + s_gr[1]*f1.y + s_gr[2]*f2.y + s_gr[3]*f3.y;
            float a1 = s_gr[4]*f0.x + s_gr[5]*f1.x + s_gr[6]*f2.x + s_gr[7]*f3.x;
            float b1 = s_gr[4]*f0.y + s_gr[5]*f1.y + s_gr[6]*f2.y + s_gr[7]*f3.y;
            float a2 = s_gr[8]*f0.x + s_gr[9]*f1.x + s_gr[10]*f2.x + s_gr[11]*f3.x;
            float b2 = s_gr[8]*f0.y + s_gr[9]*f1.y + s_gr[10]*f2.y + s_gr[11]*f3.y;
            float a3 = s_gr[12]*f0.x + s_gr[13]*f1.x + s_gr[14]*f2.x + s_gr[15]*f3.x;
            float b3 = s_gr[12]*f0.y + s_gr[13]*f1.y + s_gr[14]*f2.y + s_gr[15]*f3.y;
            #pragma unroll
            for (int g = 0; g < G; ++g) {
                float2 sf = __bfloat1622float2(sv[g].v[p]);
                a0 += s_gp[0*G+g]*sf.x; b0 += s_gp[0*G+g]*sf.y;
                a1 += s_gp[1*G+g]*sf.x; b1 += s_gp[1*G+g]*sf.y;
                a2 += s_gp[2*G+g]*sf.x; b2 += s_gp[2*G+g]*sf.y;
                a3 += s_gp[3*G+g]*sf.x; b3 += s_gp[3*G+g]*sf.y;
            }
            o0.v[p] = __float22bfloat162_rn(make_float2(a0, b0));
            o1.v[p] = __float22bfloat162_rn(make_float2(a1, b1));
            o2.v[p] = __float22bfloat162_rn(make_float2(a2, b2));
            o3.v[p] = __float22bfloat162_rn(make_float2(a3, b3));
            if constexpr (COMPUTE_INV) {
                float2 q0 = __bfloat1622float2(o0.v[p]), q1 = __bfloat1622float2(o1.v[p]);
                float2 q2 = __bfloat1622float2(o2.v[p]), q3 = __bfloat1622float2(o3.v[p]);
                delta_sq += (double)q0.x*q0.x + (double)q0.y*q0.y + (double)q1.x*q1.x + (double)q1.y*q1.y
                          + (double)q2.x*q2.x + (double)q2.y*q2.y + (double)q3.x*q3.x + (double)q3.y*q3.y;
            }
        }
        ru0[d8] = o0; ru1[d8] = o1; ru2[d8] = o2; ru3[d8] = o3;
    }

    if constexpr (COMPUTE_INV) {
        int lane = tid & 31, wid = tid >> 5;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) delta_sq += __shfl_down_sync(0xffffffff, delta_sq, off);
        if (lane == 0) s_dred[wid] = delta_sq;
        __syncthreads();
        if (tid == 0) {
            double tot = 0.0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += s_dred[w];
            double ns = sum_sq[t] + tot;
            if (ns < 0.0) ns = 0.0;
            sum_sq[t] = ns;
            inv_rms_next[t] = rsqrtf(static_cast<float>(ns / static_cast<double>(N * H)) + next_eps);
        }
    }
}

// Generic fallbacks for PostMapping + ResMapping (dense & sparse, fp32/fp16/arbitrary H)
template <typename scalar_t, int G, bool COMPUTE_INV>
__global__ void post_res_mix_sparse_inv_fwd_gen_kernel(
    const scalar_t* __restrict__ res, const scalar_t* __restrict__ sub,
    const scalar_t* __restrict__ g_res, const scalar_t* __restrict__ g_post,
    scalar_t* __restrict__ out, float* __restrict__ inv_rms_next,
    int64_t T, int64_t N, int64_t H, bool group_first, float next_eps,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_gr[16], s_gp[4 * G], smem[8];
    if (tid < 16) s_gr[tid] = to_f32(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = to_f32(g_post[t * (4 * G) + tid]);
    __syncthreads();
    int us[4] = {u0, u1, u2, u3};
    uint32_t upd_mask = (1u << u0) | (1u << u1) | (1u << u2) | (1u << u3);

    float ss = 0.f;
    for (int64_t d = tid; d < H; d += 256) {
        float r0 = to_f32(res[(t*N+u0)*H+d]), r1 = to_f32(res[(t*N+u1)*H+d]);
        float r2 = to_f32(res[(t*N+u2)*H+d]), r3 = to_f32(res[(t*N+u3)*H+d]);
        float s[G];
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int64_t s_idx = group_first ? ((static_cast<int64_t>(g)*T+t)*H+d) : ((t*G+g)*H+d);
            s[g] = to_f32(sub[s_idx]);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            float acc = s_gr[m*4+0]*r0 + s_gr[m*4+1]*r1 + s_gr[m*4+2]*r2 + s_gr[m*4+3]*r3;
            #pragma unroll
            for (int g = 0; g < G; ++g) acc += s_gp[m*G+g]*s[g];
            scalar_t ov = from_f32<scalar_t>(acc);
            out[(t*N+us[m])*H+d] = ov;
            if constexpr (COMPUTE_INV) { float rv = to_f32(ov); ss += rv * rv; }
        }
        for (int64_t n = 0; n < N; ++n) {
            if (upd_mask & (1u << n)) continue;
            scalar_t rv = res[(t*N+n)*H+d];
            out[(t*N+n)*H+d] = rv;
            if constexpr (COMPUTE_INV) { float rf = to_f32(rv); ss += rf * rf; }
        }
    }
    if constexpr (COMPUTE_INV) {
        float total_ss = block_sum_256(ss, smem);
        if (tid == 0) inv_rms_next[t] = rsqrtf(total_ss / static_cast<float>(N * H) + next_eps);
    }
}

template <typename scalar_t, int G>
__global__ void post_res_mix_sparse_bwd_gen_kernel(
    const scalar_t* __restrict__ res, const scalar_t* __restrict__ sub,
    const scalar_t* __restrict__ g_res, const scalar_t* __restrict__ g_post,
    const scalar_t* __restrict__ grad_out,
    scalar_t* __restrict__ d_res, scalar_t* __restrict__ d_sub,
    scalar_t* __restrict__ d_g_res, scalar_t* __restrict__ d_g_post,
    int64_t T, int64_t N, int64_t H, bool group_first,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ float s_gr[16], s_gp[4 * G], s_red[8][16 + 4 * G];
    if (tid < 16) s_gr[tid] = to_f32(g_res[t * 16 + tid]);
    if (tid < 4 * G) s_gp[tid] = to_f32(g_post[t * (4 * G) + tid]);
    __syncthreads();
    int us[4] = {u0, u1, u2, u3};
    uint32_t upd_mask = (1u << u0) | (1u << u1) | (1u << u2) | (1u << u3);

    float dgr[16] = {0}, dgp[4 * G] = {0};
    for (int64_t d = tid; d < H; d += 256) {
        float dy0 = to_f32(grad_out[(t*N+u0)*H+d]), dy1 = to_f32(grad_out[(t*N+u1)*H+d]);
        float dy2 = to_f32(grad_out[(t*N+u2)*H+d]), dy3 = to_f32(grad_out[(t*N+u3)*H+d]);
        float r0 = to_f32(res[(t*N+u0)*H+d]), r1 = to_f32(res[(t*N+u1)*H+d]);
        float r2 = to_f32(res[(t*N+u2)*H+d]), r3 = to_f32(res[(t*N+u3)*H+d]);
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            d_res[(t*N+us[n])*H+d] = from_f32<scalar_t>(
                s_gr[0*4+n]*dy0 + s_gr[1*4+n]*dy1 + s_gr[2*4+n]*dy2 + s_gr[3*4+n]*dy3);
        }
        for (int64_t n = 0; n < N; ++n) {
            if (upd_mask & (1u << n)) continue;
            d_res[(t*N+n)*H+d] = grad_out[(t*N+n)*H+d];
        }
        #pragma unroll
        for (int g = 0; g < G; ++g) {
            int64_t s_idx = group_first ? ((static_cast<int64_t>(g)*T+t)*H+d) : ((t*G+g)*H+d);
            float sv = to_f32(sub[s_idx]);
            d_sub[s_idx] = from_f32<scalar_t>(
                s_gp[0*G+g]*dy0 + s_gp[1*G+g]*dy1 + s_gp[2*G+g]*dy2 + s_gp[3*G+g]*dy3);
            dgp[0*G+g] += dy0*sv; dgp[1*G+g] += dy1*sv; dgp[2*G+g] += dy2*sv; dgp[3*G+g] += dy3*sv;
        }
        dgr[0]+=dy0*r0; dgr[1]+=dy0*r1; dgr[2]+=dy0*r2; dgr[3]+=dy0*r3;
        dgr[4]+=dy1*r0; dgr[5]+=dy1*r1; dgr[6]+=dy1*r2; dgr[7]+=dy1*r3;
        dgr[8]+=dy2*r0; dgr[9]+=dy2*r1; dgr[10]+=dy2*r2; dgr[11]+=dy2*r3;
        dgr[12]+=dy3*r0; dgr[13]+=dy3*r1; dgr[14]+=dy3*r2; dgr[15]+=dy3*r3;
    }
    int lane = tid & 31, wid = tid >> 5;
    #pragma unroll
    for (int i = 0; i < 16; ++i) { float v = warp_sum(dgr[i]); if (lane == 0) s_red[wid][i] = v; }
    #pragma unroll
    for (int i = 0; i < 4 * G; ++i) { float v = warp_sum(dgp[i]); if (lane == 0) s_red[wid][16 + i] = v; }
    __syncthreads();
    if (tid < 16) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_res[t * 16 + tid] = from_f32<scalar_t>(acc);
    } else if (tid < 16 + 4 * G) {
        float acc = 0.f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) acc += s_red[w][tid];
        d_g_post[t * (4 * G) + (tid - 16)] = from_f32<scalar_t>(acc);
    }
}

// ============================================================================
// 3. Vectorized 128-bit add_gamma_res, gather4_streams, add_sparse4_inplace
// ============================================================================

__global__ void add_gamma_res_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ d_res_in,
    const __nv_bfloat16* __restrict__ res,
    const float* __restrict__ gamma,
    __nv_bfloat16* __restrict__ out,
    int64_t T, int64_t D8
) {
    int64_t t = blockIdx.x;
    int64_t d8 = static_cast<int64_t>(blockIdx.y) * 256 + threadIdx.x;
    if (d8 >= D8) return;
    float g = gamma[t];
    int64_t idx = t * D8 + d8;
    bf16x8 di = reinterpret_cast<const bf16x8*>(d_res_in)[idx];
    bf16x8 rv = reinterpret_cast<const bf16x8*>(res)[idx];
    bf16x8 ov;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 a = __bfloat1622float2(di.v[p]);
        float2 b = __bfloat1622float2(rv.v[p]);
        ov.v[p] = __float22bfloat162_rn(make_float2(a.x + g * b.x, a.y + g * b.y));
    }
    reinterpret_cast<bf16x8*>(out)[idx] = ov;
}

template <typename scalar_t>
__global__ void add_gamma_res_kernel(
    const scalar_t* __restrict__ d_res_in,
    const scalar_t* __restrict__ res,
    const float* __restrict__ gamma,
    scalar_t* __restrict__ out,
    int64_t T, int64_t D
) {
    int64_t t = blockIdx.x;
    int64_t d = static_cast<int64_t>(blockIdx.y) * 256 + threadIdx.x;
    if (d >= D) return;
    float g = gamma[t];
    int64_t idx = t * D + d;
    out[idx] = from_f32<scalar_t>(to_f32(d_res_in[idx]) + g * to_f32(res[idx]));
}

__global__ void gather4_streams_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ out,
    int64_t T, int64_t N, int64_t H8,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int64_t d8 = static_cast<int64_t>(blockIdx.y) * 256 + threadIdx.x;
    if (d8 >= H8) return;
    const bf16x8* r = reinterpret_cast<const bf16x8*>(res) + t * N * H8;
    bf16x8* o = reinterpret_cast<bf16x8*>(out) + t * 4 * H8;
    o[0 * H8 + d8] = r[static_cast<int64_t>(u0) * H8 + d8];
    o[1 * H8 + d8] = r[static_cast<int64_t>(u1) * H8 + d8];
    o[2 * H8 + d8] = r[static_cast<int64_t>(u2) * H8 + d8];
    o[3 * H8 + d8] = r[static_cast<int64_t>(u3) * H8 + d8];
}

template <typename scalar_t>
__global__ void gather4_streams_kernel(
    const scalar_t* __restrict__ res, scalar_t* __restrict__ out,
    int64_t T, int64_t N, int64_t H, int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int64_t d = static_cast<int64_t>(blockIdx.y) * 256 + threadIdx.x;
    if (d >= H) return;
    const scalar_t* r = res + t * N * H;
    scalar_t* o = out + t * 4 * H;
    o[0 * H + d] = r[static_cast<int64_t>(u0) * H + d];
    o[1 * H + d] = r[static_cast<int64_t>(u1) * H + d];
    o[2 * H + d] = r[static_cast<int64_t>(u2) * H + d];
    o[3 * H + d] = r[static_cast<int64_t>(u3) * H + d];
}

__global__ void add_sparse4_inplace_bf16v8_kernel(
    __nv_bfloat16* __restrict__ out,
    const __nv_bfloat16* __restrict__ d_pr,
    int64_t T, int64_t N, int64_t H8,
    int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int64_t d8 = static_cast<int64_t>(blockIdx.y) * 256 + threadIdx.x;
    if (d8 >= H8) return;
    int us[4] = {u0, u1, u2, u3};
    bf16x8* o = reinterpret_cast<bf16x8*>(out) + t * N * H8;
    const bf16x8* s = reinterpret_cast<const bf16x8*>(d_pr) + t * 4 * H8;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int64_t off = static_cast<int64_t>(us[m]) * H8 + d8;
        bf16x8 a = o[off];
        bf16x8 b = s[static_cast<int64_t>(m) * H8 + d8];
        bf16x8 c;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            float2 fa = __bfloat1622float2(a.v[p]);
            float2 fb = __bfloat1622float2(b.v[p]);
            c.v[p] = __float22bfloat162_rn(make_float2(fa.x + fb.x, fa.y + fb.y));
        }
        o[off] = c;
    }
}

template <typename scalar_t>
__global__ void add_sparse4_inplace_kernel(
    scalar_t* __restrict__ out, const scalar_t* __restrict__ d_pr,
    int64_t T, int64_t N, int64_t H, int u0, int u1, int u2, int u3
) {
    int64_t t = blockIdx.x;
    int64_t d = static_cast<int64_t>(blockIdx.y) * 256 + threadIdx.x;
    if (d >= H) return;
    int us[4] = {u0, u1, u2, u3};
    scalar_t* o = out + t * N * H;
    const scalar_t* s = d_pr + t * 4 * H;
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        int64_t off = static_cast<int64_t>(us[m]) * H + d;
        o[off] = from_f32<scalar_t>(to_f32(o[off]) + to_f32(s[static_cast<int64_t>(m) * H + d]));
    }
}

// ---------------- C++ wrappers ----------------

std::vector<torch::Tensor> pre_mix_rmsnorm_fwd_cuda(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, double eps, bool group_first
) {
    auto res_c = res.contiguous();
    auto gp_c = g_pre.contiguous();
    auto nw_c = norm_w.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), N = res_c.size(2), H = res_c.size(3);
    int64_t G = gp_c.size(2);
    int64_t T = b * s;

    torch::Tensor out;
    if (G == 1 && !group_first) out = torch::empty({b, s, H}, res_c.options());
    else if (group_first)       out = torch::empty({G, b, s, H}, res_c.options());
    else                        out = torch::empty({b, s, G, H}, res_c.options());
    auto inv_rms = torch::empty({T, G}, res_c.options().dtype(torch::kFloat32));

    dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>(G));
    auto stream = at::cuda::getCurrentCUDAStream();
    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        auto* rp = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* gp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* np = reinterpret_cast<const __nv_bfloat16*>(nw_c.data_ptr<at::BFloat16>());
        auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        if (N == 4 && G == 1) {
            pre_mix_rmsnorm_fwd_bf16v8_kernel<1><<<grid, 256, 0, stream>>>(rp, gp, np, op, inv_rms.data_ptr<float>(), T, H, static_cast<float>(eps), group_first);
            return {out, inv_rms};
        } else if (G == 4 && (N == 4 || N == 8 || N == 16)) {
            dim3 grid_sp(static_cast<unsigned int>(T), 1);
            if ((N == 4 || N == 8) && H <= 4096) {
                size_t smem = static_cast<size_t>(4 * H) * sizeof(float);
                if (N == 4) {
                    static bool attr4_set = false;
                    if (!attr4_set && smem > 48 * 1024) {
                        cudaFuncSetAttribute(pre_mix_rmsnorm_fwd_g4_f32smem_256_kernel<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                        attr4_set = true;
                    }
                    pre_mix_rmsnorm_fwd_g4_f32smem_256_kernel<4><<<grid_sp, 256, smem, stream>>>(rp, gp, np, op, inv_rms.data_ptr<float>(), T, H, static_cast<float>(eps), group_first);
                } else {
                    static bool attr8_set = false;
                    if (!attr8_set && smem > 48 * 1024) {
                        cudaFuncSetAttribute(pre_mix_rmsnorm_fwd_g4_f32smem_256_kernel<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
                        attr8_set = true;
                    }
                    pre_mix_rmsnorm_fwd_g4_f32smem_256_kernel<8><<<grid_sp, 256, smem, stream>>>(rp, gp, np, op, inv_rms.data_ptr<float>(), T, H, static_cast<float>(eps), group_first);
                }
            } else if (H <= 2048) {
                if (N == 4)       pre_mix_rmsnorm_fwd_g4_singlepass_kernel<4, 256><<<grid_sp, 256, 0, stream>>>(rp, gp, np, op, inv_rms.data_ptr<float>(), T, H, static_cast<float>(eps), group_first);
                else if (N == 8)  pre_mix_rmsnorm_fwd_g4_singlepass_kernel<8, 256><<<grid_sp, 256, 0, stream>>>(rp, gp, np, op, inv_rms.data_ptr<float>(), T, H, static_cast<float>(eps), group_first);
                else              pre_mix_rmsnorm_fwd_g4_singlepass_kernel<16, 256><<<grid_sp, 256, 0, stream>>>(rp, gp, np, op, inv_rms.data_ptr<float>(), T, H, static_cast<float>(eps), group_first);
            } else {
                if (N == 4)       pre_mix_rmsnorm_fwd_g4_singlepass_kernel<4, 512><<<grid_sp, 512, 0, stream>>>(rp, gp, np, op, inv_rms.data_ptr<float>(), T, H, static_cast<float>(eps), group_first);
                else if (N == 8)  pre_mix_rmsnorm_fwd_g4_singlepass_kernel<8, 512><<<grid_sp, 512, 0, stream>>>(rp, gp, np, op, inv_rms.data_ptr<float>(), T, H, static_cast<float>(eps), group_first);
                else              pre_mix_rmsnorm_fwd_g4_singlepass_kernel<16, 512><<<grid_sp, 512, 0, stream>>>(rp, gp, np, op, inv_rms.data_ptr<float>(), T, H, static_cast<float>(eps), group_first);
            }
            return {out, inv_rms};
        }
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_c.scalar_type(), "pre_mix_rmsnorm_fwd", [&] {
        if (G == 1)
            pre_mix_rmsnorm_fwd_gen_kernel<scalar_t, 1><<<grid, 256, 0, stream>>>(
                res_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(), nw_c.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), inv_rms.data_ptr<float>(), T, N, H, static_cast<float>(eps), group_first);
        else
            pre_mix_rmsnorm_fwd_gen_kernel<scalar_t, 4><<<grid, 256, 0, stream>>>(
                res_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(), nw_c.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), inv_rms.data_ptr<float>(), T, N, H, static_cast<float>(eps), group_first);
    });
    return {out, inv_rms};
}

static std::vector<torch::Tensor> pre_mix_rmsnorm_bwd_impl(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, const torch::Tensor* d_res_in_ptr, bool group_first
) {
    auto res_c = res.contiguous();
    auto gp_c = g_pre.contiguous();
    auto nw_c = norm_w.contiguous();
    auto ir_c = inv_rms.contiguous();
    auto dy_c = grad_out.contiguous();
    torch::Tensor dri_c;
    const bool accum = (d_res_in_ptr != nullptr);
    if (accum) dri_c = d_res_in_ptr->contiguous();

    int64_t b = res_c.size(0), s = res_c.size(1), N = res_c.size(2), H = res_c.size(3);
    int64_t G = gp_c.size(2);
    int64_t T = b * s;

    auto d_res = torch::empty_like(res_c);
    auto d_gp = torch::empty_like(gp_c);
    auto stream = at::cuda::getCurrentCUDAStream();

    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0) && H <= 4096) {
        auto* rp = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* gp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* np = reinterpret_cast<const __nv_bfloat16*>(nw_c.data_ptr<at::BFloat16>());
        auto* yp = reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>());
        auto* drip = accum ? reinterpret_cast<const __nv_bfloat16*>(dri_c.data_ptr<at::BFloat16>()) : nullptr;
        auto* drp = reinterpret_cast<__nv_bfloat16*>(d_res.data_ptr<at::BFloat16>());
        auto* dgp = reinterpret_cast<__nv_bfloat16*>(d_gp.data_ptr<at::BFloat16>());
        int64_t num_ctas = T < 256 ? T : 256;
        auto d_nw_part = torch::empty({num_ctas, H}, res_c.options().dtype(torch::kFloat32));

        if (N == 4) {
            if (G == 1) {
                if (accum)
                    pre_mix_rmsnorm_bwd_bf16v8_noatomic_kernel<1, true><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                        rp, gp, np, ir_c.data_ptr<float>(), yp, drip, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
                else
                    pre_mix_rmsnorm_bwd_bf16v8_noatomic_kernel<1, false><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                        rp, gp, np, ir_c.data_ptr<float>(), yp, nullptr, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            } else {
                if (accum)
                    pre_mix_rmsnorm_bwd_bf16v8_noatomic_kernel<4, true><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                        rp, gp, np, ir_c.data_ptr<float>(), yp, drip, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
                else
                    pre_mix_rmsnorm_bwd_bf16v8_noatomic_kernel<4, false><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                        rp, gp, np, ir_c.data_ptr<float>(), yp, nullptr, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            }
            return {d_res, d_gp, d_nw_part.sum(0).to(norm_w.scalar_type())};
        } else if (N == 8 && G == 4) {
            if (accum)
                pre_mix_rmsnorm_bwd_bf16v8_noatomic_largeN_kernel<8, 4, true><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                    rp, gp, np, ir_c.data_ptr<float>(), yp, drip, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            else
                pre_mix_rmsnorm_bwd_bf16v8_noatomic_largeN_kernel<8, 4, false><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                    rp, gp, np, ir_c.data_ptr<float>(), yp, nullptr, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            return {d_res, d_gp, d_nw_part.sum(0).to(norm_w.scalar_type())};
        } else if (N == 16 && G == 4) {
            if (accum)
                pre_mix_rmsnorm_bwd_bf16v8_noatomic_largeN_kernel<16, 4, true><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                    rp, gp, np, ir_c.data_ptr<float>(), yp, drip, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            else
                pre_mix_rmsnorm_bwd_bf16v8_noatomic_largeN_kernel<16, 4, false><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                    rp, gp, np, ir_c.data_ptr<float>(), yp, nullptr, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            return {d_res, d_gp, d_nw_part.sum(0).to(norm_w.scalar_type())};
        }
    }

    auto d_nw_f32 = torch::zeros({H}, res_c.options().dtype(torch::kFloat32));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_c.scalar_type(), "pre_mix_rmsnorm_bwd", [&] {
        const scalar_t* drip = accum ? dri_c.data_ptr<scalar_t>() : nullptr;
        if (G == 1) {
            if (accum)
                pre_mix_rmsnorm_bwd_gen_kernel<scalar_t, 1, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                    res_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(), nw_c.data_ptr<scalar_t>(),
                    ir_c.data_ptr<float>(), dy_c.data_ptr<scalar_t>(), drip,
                    d_res.data_ptr<scalar_t>(), d_gp.data_ptr<scalar_t>(), d_nw_f32.data_ptr<float>(), T, N, H, group_first);
            else
                pre_mix_rmsnorm_bwd_gen_kernel<scalar_t, 1, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                    res_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(), nw_c.data_ptr<scalar_t>(),
                    ir_c.data_ptr<float>(), dy_c.data_ptr<scalar_t>(), nullptr,
                    d_res.data_ptr<scalar_t>(), d_gp.data_ptr<scalar_t>(), d_nw_f32.data_ptr<float>(), T, N, H, group_first);
        } else {
            if (accum)
                pre_mix_rmsnorm_bwd_gen_kernel<scalar_t, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                    res_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(), nw_c.data_ptr<scalar_t>(),
                    ir_c.data_ptr<float>(), dy_c.data_ptr<scalar_t>(), drip,
                    d_res.data_ptr<scalar_t>(), d_gp.data_ptr<scalar_t>(), d_nw_f32.data_ptr<float>(), T, N, H, group_first);
            else
                pre_mix_rmsnorm_bwd_gen_kernel<scalar_t, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                    res_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(), nw_c.data_ptr<scalar_t>(),
                    ir_c.data_ptr<float>(), dy_c.data_ptr<scalar_t>(), nullptr,
                    d_res.data_ptr<scalar_t>(), d_gp.data_ptr<scalar_t>(), d_nw_f32.data_ptr<float>(), T, N, H, group_first);
        }
    });
    return {d_res, d_gp, d_nw_f32.to(norm_w.scalar_type())};
}

std::vector<torch::Tensor> pre_mix_rmsnorm_bwd_cuda(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, bool group_first
) {
    return pre_mix_rmsnorm_bwd_impl(res, g_pre, norm_w, inv_rms, grad_out, nullptr, group_first);
}

std::vector<torch::Tensor> pre_mix_rmsnorm_bwd_accum_cuda(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, torch::Tensor d_res_in, bool group_first
) {
    return pre_mix_rmsnorm_bwd_impl(res, g_pre, norm_w, inv_rms, grad_out, &d_res_in, group_first);
}

torch::Tensor post_res_mix_fwd_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post, bool group_first
) {
    auto res_c = res.contiguous();
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), H = res_c.size(3);
    int64_t G = gp_c.size(3);
    int64_t T = b * s;

    auto out = torch::empty_like(res_c);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        int64_t H8 = H >> 3;
        dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((H8 + 255) / 256));
        auto* rp = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* sp = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        if (G == 1)
            post_res_mix_fwd_bf16v8_kernel<1><<<grid, 256, 0, stream>>>(rp, sp, grp, gpp, op, T, H, group_first);
        else
            post_res_mix_fwd_bf16v8_kernel<4><<<grid, 256, 0, stream>>>(rp, sp, grp, gpp, op, T, H, group_first);
        return out;
    }

    auto inv_dummy = torch::empty({b, s}, res_c.options().dtype(torch::kFloat32));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_c.scalar_type(), "post_res_mix_fwd", [&] {
        if (G == 1)
            post_res_mix_sparse_inv_fwd_gen_kernel<scalar_t, 1, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), inv_dummy.data_ptr<float>(), T, 4, H, group_first, 0.f, 0, 1, 2, 3);
        else
            post_res_mix_sparse_inv_fwd_gen_kernel<scalar_t, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), inv_dummy.data_ptr<float>(), T, 4, H, group_first, 0.f, 0, 1, 2, 3);
    });
    return out;
}

std::vector<torch::Tensor> post_res_mix_inv_fwd_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps
) {
    auto res_c = res.contiguous();
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), H = res_c.size(3);
    int64_t G = gp_c.size(3);
    int64_t T = b * s;

    auto out = torch::empty_like(res_c);
    auto inv_next = torch::empty({b, s}, res_c.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool comp_inv = (next_eps > 0.0);
    const float eps_f = static_cast<float>(next_eps);

    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        auto* rp = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* sp = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        auto* ip = inv_next.data_ptr<float>();
        if (G == 1) {
            if (comp_inv) post_res_mix_inv_fwd_bf16v8_kernel<1, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, op, ip, T, H, group_first, eps_f);
            else          post_res_mix_inv_fwd_bf16v8_kernel<1, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, op, ip, T, H, group_first, eps_f);
        } else {
            if (comp_inv) post_res_mix_inv_fwd_bf16v8_kernel<4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, op, ip, T, H, group_first, eps_f);
            else          post_res_mix_inv_fwd_bf16v8_kernel<4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, op, ip, T, H, group_first, eps_f);
        }
        return {out, inv_next};
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_c.scalar_type(), "post_res_mix_inv_fwd", [&] {
        if (G == 1) {
            if (comp_inv) post_res_mix_sparse_inv_fwd_gen_kernel<scalar_t, 1, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), inv_next.data_ptr<float>(), T, 4, H, group_first, eps_f, 0, 1, 2, 3);
            else          post_res_mix_sparse_inv_fwd_gen_kernel<scalar_t, 1, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), inv_next.data_ptr<float>(), T, 4, H, group_first, eps_f, 0, 1, 2, 3);
        } else {
            if (comp_inv) post_res_mix_sparse_inv_fwd_gen_kernel<scalar_t, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), inv_next.data_ptr<float>(), T, 4, H, group_first, eps_f, 0, 1, 2, 3);
            else          post_res_mix_sparse_inv_fwd_gen_kernel<scalar_t, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
                out.data_ptr<scalar_t>(), inv_next.data_ptr<float>(), T, 4, H, group_first, eps_f, 0, 1, 2, 3);
        }
    });
    return {out, inv_next};
}

std::vector<torch::Tensor> post_res_mix_bwd_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post,
    torch::Tensor grad_out, bool group_first
) {
    auto res_c = res.contiguous();
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    auto dy_c = grad_out.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), H = res_c.size(3);
    int64_t G = gp_c.size(3);
    int64_t T = b * s;

    auto d_res = torch::empty_like(res_c);
    auto d_sub = torch::empty_like(sub_c);
    auto d_gr = torch::empty_like(gr_c);
    auto d_gp = torch::empty_like(gp_c);
    auto stream = at::cuda::getCurrentCUDAStream();

    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        auto* rp  = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* sp  = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* dyp = reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>());
        auto* drp = reinterpret_cast<__nv_bfloat16*>(d_res.data_ptr<at::BFloat16>());
        auto* dsp = reinterpret_cast<__nv_bfloat16*>(d_sub.data_ptr<at::BFloat16>());
        auto* dgrp = reinterpret_cast<__nv_bfloat16*>(d_gr.data_ptr<at::BFloat16>());
        auto* dgpp = reinterpret_cast<__nv_bfloat16*>(d_gp.data_ptr<at::BFloat16>());
        if (G == 1) post_res_mix_bwd_bf16v8_kernel<1><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, dyp, drp, dsp, dgrp, dgpp, T, H, group_first);
        else        post_res_mix_bwd_bf16v8_kernel<4><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, dyp, drp, dsp, dgrp, dgpp, T, H, group_first);
        return {d_res, d_sub, d_gr, d_gp};
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_c.scalar_type(), "post_res_mix_bwd", [&] {
        if (G == 1)
            post_res_mix_sparse_bwd_gen_kernel<scalar_t, 1><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(), dy_c.data_ptr<scalar_t>(),
                d_res.data_ptr<scalar_t>(), d_sub.data_ptr<scalar_t>(), d_gr.data_ptr<scalar_t>(), d_gp.data_ptr<scalar_t>(), T, 4, H, group_first, 0, 1, 2, 3);
        else
            post_res_mix_sparse_bwd_gen_kernel<scalar_t, 4><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
                res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(), dy_c.data_ptr<scalar_t>(),
                d_res.data_ptr<scalar_t>(), d_sub.data_ptr<scalar_t>(), d_gr.data_ptr<scalar_t>(), d_gp.data_ptr<scalar_t>(), T, 4, H, group_first, 0, 1, 2, 3);
    });
    return {d_res, d_sub, d_gr, d_gp};
}

std::vector<torch::Tensor> post_res_mix_sparse_inv_fwd_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps, int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    auto res_c = res.contiguous();
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), N = res_c.size(2), H = res_c.size(3);
    int64_t T = b * s;

    auto out = torch::empty_like(res_c);
    auto inv_next = torch::empty({b, s}, res_c.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    const bool comp_inv = (next_eps > 0.0);
    const float eps_f = static_cast<float>(next_eps);
    int iu0 = static_cast<int>(u0), iu1 = static_cast<int>(u1), iu2 = static_cast<int>(u2), iu3 = static_cast<int>(u3);

    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        auto* rp = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* sp = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>());
        auto* ip = inv_next.data_ptr<float>();
        if (N == 8) {
            if (comp_inv) post_res_mix_sparse_inv_fwd_bf16v8_kernel<8, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, op, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            else          post_res_mix_sparse_inv_fwd_bf16v8_kernel<8, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, op, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            return {out, inv_next};
        } else if (N == 16) {
            if (comp_inv) post_res_mix_sparse_inv_fwd_bf16v8_kernel<16, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, op, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            else          post_res_mix_sparse_inv_fwd_bf16v8_kernel<16, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, op, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            return {out, inv_next};
        }
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_c.scalar_type(), "post_res_mix_sparse_inv_fwd", [&] {
        if (comp_inv) post_res_mix_sparse_inv_fwd_gen_kernel<scalar_t, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
            res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>(), inv_next.data_ptr<float>(), T, N, H, group_first, eps_f, iu0, iu1, iu2, iu3);
        else          post_res_mix_sparse_inv_fwd_gen_kernel<scalar_t, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
            res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
            out.data_ptr<scalar_t>(), inv_next.data_ptr<float>(), T, N, H, group_first, eps_f, iu0, iu1, iu2, iu3);
    });
    return {out, inv_next};
}

std::vector<torch::Tensor> post_res_mix_sparse_bwd_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post,
    torch::Tensor grad_out, bool group_first, int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    auto res_c = res.contiguous();
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    auto dy_c = grad_out.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), N = res_c.size(2), H = res_c.size(3);
    int64_t T = b * s;

    auto d_res = torch::empty_like(res_c);
    auto d_sub = torch::empty_like(sub_c);
    auto d_gr = torch::empty_like(gr_c);
    auto d_gp = torch::empty_like(gp_c);
    auto stream = at::cuda::getCurrentCUDAStream();
    int iu0 = static_cast<int>(u0), iu1 = static_cast<int>(u1), iu2 = static_cast<int>(u2), iu3 = static_cast<int>(u3);

    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        auto* rp  = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* sp  = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* dyp = reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>());
        auto* drp = reinterpret_cast<__nv_bfloat16*>(d_res.data_ptr<at::BFloat16>());
        auto* dsp = reinterpret_cast<__nv_bfloat16*>(d_sub.data_ptr<at::BFloat16>());
        auto* dgrp = reinterpret_cast<__nv_bfloat16*>(d_gr.data_ptr<at::BFloat16>());
        auto* dgpp = reinterpret_cast<__nv_bfloat16*>(d_gp.data_ptr<at::BFloat16>());
        if (N == 8) {
            post_res_mix_sparse_bwd_bf16v8_kernel<8, 4><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, dyp, drp, dsp, dgrp, dgpp, T, H, group_first, iu0, iu1, iu2, iu3);
            return {d_res, d_sub, d_gr, d_gp};
        } else if (N == 16) {
            post_res_mix_sparse_bwd_bf16v8_kernel<16, 4><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, dyp, drp, dsp, dgrp, dgpp, T, H, group_first, iu0, iu1, iu2, iu3);
            return {d_res, d_sub, d_gr, d_gp};
        }
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_c.scalar_type(), "post_res_mix_sparse_bwd", [&] {
        post_res_mix_sparse_bwd_gen_kernel<scalar_t, 4><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
            res_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(), dy_c.data_ptr<scalar_t>(),
            d_res.data_ptr<scalar_t>(), d_sub.data_ptr<scalar_t>(), d_gr.data_ptr<scalar_t>(), d_gp.data_ptr<scalar_t>(), T, N, H, group_first, iu0, iu1, iu2, iu3);
    });
    return {d_res, d_sub, d_gr, d_gp};
}


std::vector<torch::Tensor> post_res_mix_sparse_inplace_inv_cuda(
    torch::Tensor res_buf, torch::Tensor sum_sq, torch::Tensor sub,
    torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps, int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    TORCH_CHECK(res_buf.is_contiguous(), "res_buf must be contiguous");
    TORCH_CHECK(sum_sq.is_contiguous() && sum_sq.scalar_type() == torch::kFloat64, "sum_sq must be contiguous float64");
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    int64_t b = res_buf.size(0), s = res_buf.size(1), N = res_buf.size(2), H = res_buf.size(3);
    int64_t T = b * s;
    auto old_4 = torch::empty({b, s, 4, H}, res_buf.options());
    auto inv_next = torch::empty({b, s}, res_buf.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    bool comp_inv = (next_eps > 0.0);
    float eps_f = static_cast<float>(next_eps);
    int iu0 = static_cast<int>(u0), iu1 = static_cast<int>(u1), iu2 = static_cast<int>(u2), iu3 = static_cast<int>(u3);

    if (res_buf.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        auto* rp  = reinterpret_cast<__nv_bfloat16*>(res_buf.data_ptr<at::BFloat16>());
        auto* ssp = sum_sq.data_ptr<double>();
        auto* sp  = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* op  = reinterpret_cast<__nv_bfloat16*>(old_4.data_ptr<at::BFloat16>());
        auto* ip  = inv_next.data_ptr<float>();
        if (N == 8) {
            if (comp_inv) post_res_mix_sparse_inplace_inv_bf16v8_kernel<8, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, sp, grp, gpp, op, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            else          post_res_mix_sparse_inplace_inv_bf16v8_kernel<8, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, sp, grp, gpp, op, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            return {old_4, inv_next};
        } else if (N == 16) {
            if (comp_inv) post_res_mix_sparse_inplace_inv_bf16v8_kernel<16, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, sp, grp, gpp, op, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            else          post_res_mix_sparse_inplace_inv_bf16v8_kernel<16, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, sp, grp, gpp, op, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            return {old_4, inv_next};
        }
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_buf.scalar_type(), "post_res_mix_sparse_inplace_inv", [&] {
        if (comp_inv) post_res_mix_sparse_inplace_inv_gen_kernel<scalar_t, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
            res_buf.data_ptr<scalar_t>(), sum_sq.data_ptr<double>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
            old_4.data_ptr<scalar_t>(), inv_next.data_ptr<float>(), T, N, H, group_first, eps_f, iu0, iu1, iu2, iu3);
        else          post_res_mix_sparse_inplace_inv_gen_kernel<scalar_t, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
            res_buf.data_ptr<scalar_t>(), sum_sq.data_ptr<double>(), sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
            old_4.data_ptr<scalar_t>(), inv_next.data_ptr<float>(), T, N, H, group_first, eps_f, iu0, iu1, iu2, iu3);
    });
    return {old_4, inv_next};
}

std::vector<torch::Tensor> post_res_mix_sparse_restore_bwd_cuda(
    torch::Tensor res_buf, torch::Tensor old_4, torch::Tensor sub,
    torch::Tensor g_res, torch::Tensor g_post, torch::Tensor d_res_buf,
    bool group_first, int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    TORCH_CHECK(res_buf.is_contiguous() && d_res_buf.is_contiguous(), "res_buf and d_res_buf must be contiguous");
    auto old_c = old_4.contiguous();
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    int64_t b = res_buf.size(0), s = res_buf.size(1), N = res_buf.size(2), H = res_buf.size(3);
    int64_t T = b * s;

    auto d_sub = torch::empty_like(sub_c);
    auto d_gr = torch::empty_like(gr_c);
    auto d_gp = torch::empty_like(gp_c);
    auto stream = at::cuda::getCurrentCUDAStream();
    int iu0 = static_cast<int>(u0), iu1 = static_cast<int>(u1), iu2 = static_cast<int>(u2), iu3 = static_cast<int>(u3);

    if (res_buf.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        auto* rp   = reinterpret_cast<__nv_bfloat16*>(res_buf.data_ptr<at::BFloat16>());
        auto* op   = reinterpret_cast<const __nv_bfloat16*>(old_c.data_ptr<at::BFloat16>());
        auto* sp   = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp  = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp  = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* drp  = reinterpret_cast<__nv_bfloat16*>(d_res_buf.data_ptr<at::BFloat16>());
        auto* dsp  = reinterpret_cast<__nv_bfloat16*>(d_sub.data_ptr<at::BFloat16>());
        auto* dgrp = reinterpret_cast<__nv_bfloat16*>(d_gr.data_ptr<at::BFloat16>());
        auto* dgpp = reinterpret_cast<__nv_bfloat16*>(d_gp.data_ptr<at::BFloat16>());
        if (N == 8) {
            post_res_mix_sparse_restore_bwd_bf16v8_kernel<8, 4><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, op, sp, grp, gpp, drp, dsp, dgrp, dgpp, T, H, group_first, iu0, iu1, iu2, iu3);
            return {d_sub, d_gr, d_gp};
        } else if (N == 16) {
            post_res_mix_sparse_restore_bwd_bf16v8_kernel<16, 4><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, op, sp, grp, gpp, drp, dsp, dgrp, dgpp, T, H, group_first, iu0, iu1, iu2, iu3);
            return {d_sub, d_gr, d_gp};
        }
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_buf.scalar_type(), "post_res_mix_sparse_restore_bwd", [&] {
        post_res_mix_sparse_restore_bwd_gen_kernel<scalar_t, 4><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
            res_buf.data_ptr<scalar_t>(), old_c.data_ptr<scalar_t>(), sub_c.data_ptr<scalar_t>(),
            gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(), d_res_buf.data_ptr<scalar_t>(),
            d_sub.data_ptr<scalar_t>(), d_gr.data_ptr<scalar_t>(), d_gp.data_ptr<scalar_t>(),
            T, N, H, group_first, iu0, iu1, iu2, iu3);
    });
    return {d_sub, d_gr, d_gp};
}


std::vector<torch::Tensor> pre_mix_rmsnorm_bwd_inplace_cuda(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, torch::Tensor d_res_buf, bool group_first
) {
    TORCH_CHECK(d_res_buf.is_contiguous(), "d_res_buf must be contiguous");
    auto res_c = res.contiguous();
    auto gp_c = g_pre.contiguous();
    auto nw_c = norm_w.contiguous();
    auto ir_c = inv_rms.contiguous();
    auto dy_c = grad_out.contiguous();

    int64_t b = res_c.size(0), s = res_c.size(1), N = res_c.size(2), H = res_c.size(3);
    int64_t G = gp_c.size(2);
    int64_t T = b * s;
    auto stream = at::cuda::getCurrentCUDAStream();

    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0) && H <= 4096 && G == 4 && N == 4) {
        auto d_gp = torch::empty_like(gp_c);
        int64_t num_ctas = T < 264 ? T : 264;
        auto d_nw_part = torch::empty({num_ctas, H}, res_c.options().dtype(torch::kFloat32));
        auto* rp  = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* gp  = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* np  = reinterpret_cast<const __nv_bfloat16*>(nw_c.data_ptr<at::BFloat16>());
        auto* yp  = reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>());
        auto* drp = reinterpret_cast<__nv_bfloat16*>(d_res_buf.data_ptr<at::BFloat16>());
        auto* dgp = reinterpret_cast<__nv_bfloat16*>(d_gp.data_ptr<at::BFloat16>());
        pre_mix_rmsnorm_bwd_bf16v8_noatomic_kernel<4, true><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
            rp, gp, np, ir_c.data_ptr<float>(), yp, drp, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
        return {d_gp, d_nw_part.sum(0).to(norm_w.scalar_type())};
    }

    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0) && H <= 4096 && G == 4 && (N == 8 || N == 16)) {
        auto d_gp = torch::empty_like(gp_c);
        int64_t num_ctas = T < 264 ? T : 264;
        auto d_nw_part = torch::empty({num_ctas, H}, res_c.options().dtype(torch::kFloat32));
        auto* rp  = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* gp  = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* np  = reinterpret_cast<const __nv_bfloat16*>(nw_c.data_ptr<at::BFloat16>());
        auto* yp  = reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>());
        auto* drp = reinterpret_cast<__nv_bfloat16*>(d_res_buf.data_ptr<at::BFloat16>());
        auto* dgp = reinterpret_cast<__nv_bfloat16*>(d_gp.data_ptr<at::BFloat16>());
        if (H <= 2048) {
            if (N == 8) pre_mix_rmsnorm_bwd_largeN_g4_v9_kernel<8, 256, true><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                rp, gp, np, ir_c.data_ptr<float>(), yp, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            else        pre_mix_rmsnorm_bwd_largeN_g4_v9_kernel<16, 256, true><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                rp, gp, np, ir_c.data_ptr<float>(), yp, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
        } else {
            if (N == 8) pre_mix_rmsnorm_bwd_largeN_g4_v9_kernel<8, 512, true><<<static_cast<unsigned int>(num_ctas), 512, 0, stream>>>(
                rp, gp, np, ir_c.data_ptr<float>(), yp, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            else        pre_mix_rmsnorm_bwd_largeN_g4_v9_kernel<16, 512, true><<<static_cast<unsigned int>(num_ctas), 512, 0, stream>>>(
                rp, gp, np, ir_c.data_ptr<float>(), yp, drp, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
        }
        return {d_gp, d_nw_part.sum(0).to(norm_w.scalar_type())};
    }

    // Generic fallback (fp32 / arbitrary H): out-of-place then copy into d_res_buf
    auto out_vec = pre_mix_rmsnorm_bwd_impl(res_c, gp_c, nw_c, ir_c, dy_c, &d_res_buf, group_first);
    d_res_buf.copy_(out_vec[0]);
    return {out_vec[1], out_vec[2]};
}

torch::Tensor post_res_mix_sparse_inplace_from_old4_inv_cuda(
    torch::Tensor res_buf, torch::Tensor sum_sq, torch::Tensor old_4, torch::Tensor sub,
    torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps, int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    TORCH_CHECK(res_buf.is_contiguous(), "res_buf must be contiguous");
    TORCH_CHECK(sum_sq.is_contiguous() && sum_sq.scalar_type() == torch::kFloat64, "sum_sq must be contiguous float64");
    auto old_c = old_4.contiguous();
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    int64_t b = res_buf.size(0), s = res_buf.size(1), N = res_buf.size(2), H = res_buf.size(3);
    int64_t T = b * s;
    auto inv_next = torch::empty({b, s}, res_buf.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    bool comp_inv = (next_eps > 0.0);
    float eps_f = static_cast<float>(next_eps);
    int iu0 = static_cast<int>(u0), iu1 = static_cast<int>(u1), iu2 = static_cast<int>(u2), iu3 = static_cast<int>(u3);

    if (res_buf.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        auto* rp  = reinterpret_cast<__nv_bfloat16*>(res_buf.data_ptr<at::BFloat16>());
        auto* ssp = sum_sq.data_ptr<double>();
        auto* op  = reinterpret_cast<const __nv_bfloat16*>(old_c.data_ptr<at::BFloat16>());
        auto* sp  = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* ip  = inv_next.data_ptr<float>();
        if (N == 8) {
            if (comp_inv) post_res_mix_sparse_inplace_from_old4_inv_bf16v8_kernel<8, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, op, sp, grp, gpp, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            else          post_res_mix_sparse_inplace_from_old4_inv_bf16v8_kernel<8, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, op, sp, grp, gpp, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            return inv_next;
        } else if (N == 16) {
            if (comp_inv) post_res_mix_sparse_inplace_from_old4_inv_bf16v8_kernel<16, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, op, sp, grp, gpp, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            else          post_res_mix_sparse_inplace_from_old4_inv_bf16v8_kernel<16, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, op, sp, grp, gpp, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            return inv_next;
        }
    }

    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_buf.scalar_type(), "post_res_mix_sparse_inplace_from_old4_inv", [&] {
        if (comp_inv) post_res_mix_sparse_inplace_from_old4_inv_gen_kernel<scalar_t, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
            res_buf.data_ptr<scalar_t>(), sum_sq.data_ptr<double>(), old_c.data_ptr<scalar_t>(),
            sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
            inv_next.data_ptr<float>(), T, N, H, group_first, eps_f, iu0, iu1, iu2, iu3);
        else          post_res_mix_sparse_inplace_from_old4_inv_gen_kernel<scalar_t, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(
            res_buf.data_ptr<scalar_t>(), sum_sq.data_ptr<double>(), old_c.data_ptr<scalar_t>(),
            sub_c.data_ptr<scalar_t>(), gr_c.data_ptr<scalar_t>(), gp_c.data_ptr<scalar_t>(),
            inv_next.data_ptr<float>(), T, N, H, group_first, eps_f, iu0, iu1, iu2, iu3);
    });
    return inv_next;
}

void add_gamma_res_addmm_sparse_inplace_cuda(
    torch::Tensor d_res_buf, torch::Tensor res, torch::Tensor gamma,
    torch::Tensor d_raw_pre_u, torch::Tensor W_pre,
    torch::Tensor d_raw_pr_u, torch::Tensor W_pr,
    int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    TORCH_CHECK(d_res_buf.is_contiguous(), "d_res_buf must be contiguous");
    auto res_c = res.contiguous();
    auto g_c = gamma.contiguous();
    auto du_pre = d_raw_pre_u.contiguous();
    auto w_pre = W_pre.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), N = res_c.size(2), H = res_c.size(3);
    int64_t T = b * s;
    int64_t D = N * H;
    auto stream = at::cuda::getCurrentCUDAStream();

    // 1. In-place d_res_buf += gamma * res (no 256 MiB allocation!)
    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (D % 8 == 0)) {
        int64_t D8 = D >> 3;
        dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((D8 + 255) / 256));
        add_gamma_res_bf16v8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(d_res_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>()),
            g_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(d_res_buf.data_ptr<at::BFloat16>()),
            T, D8);
    } else {
        dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((D + 255) / 256));
        AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_c.scalar_type(), "add_gamma_res_inplace", [&] {
            add_gamma_res_kernel<scalar_t><<<grid, 256, 0, stream>>>(
                d_res_buf.data_ptr<scalar_t>(), res_c.data_ptr<scalar_t>(), g_c.data_ptr<float>(),
                d_res_buf.data_ptr<scalar_t>(), T, D);
        });
    }

    // 2. In-place cuBLAS TensorCore addmm_ directly into d_res_buf!
    d_res_buf.view({T, D}).addmm_(du_pre, w_pre);

    // 3. Sparse 4-stream add into d_res_buf[u0..u3]
    auto d_pr = torch::mm(d_raw_pr_u.contiguous(), W_pr.contiguous());
    int iu0 = static_cast<int>(u0), iu1 = static_cast<int>(u1), iu2 = static_cast<int>(u2), iu3 = static_cast<int>(u3);
    if (d_res_buf.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        int64_t H8 = H >> 3;
        dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((H8 + 255) / 256));
        add_sparse4_inplace_bf16v8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(d_res_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(d_pr.data_ptr<at::BFloat16>()),
            T, N, H8, iu0, iu1, iu2, iu3);
        return;
    }
    dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((H + 255) / 256));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, d_res_buf.scalar_type(), "add_sparse4_inplace2", [&] {
        add_sparse4_inplace_kernel<scalar_t><<<grid, 256, 0, stream>>>(
            d_res_buf.data_ptr<scalar_t>(), d_pr.data_ptr<scalar_t>(), T, N, H, iu0, iu1, iu2, iu3);
    });
}


torch::Tensor gather4_streams_cuda(torch::Tensor res, int64_t u0, int64_t u1, int64_t u2, int64_t u3);

std::vector<torch::Tensor> post_res_mix_sparse_inplace_next_old4_inv_cuda(
    torch::Tensor res_buf, torch::Tensor sum_sq, torch::Tensor old_4, torch::Tensor sub,
    torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps,
    int64_t u0, int64_t u1, int64_t u2, int64_t u3,
    int64_t nu0, int64_t nu1, int64_t nu2, int64_t nu3
) {
    TORCH_CHECK(res_buf.is_contiguous(), "res_buf must be contiguous");
    TORCH_CHECK(sum_sq.is_contiguous() && sum_sq.scalar_type() == torch::kFloat64, "sum_sq must be contiguous float64");
    auto old_c = old_4.contiguous();
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    int64_t b = res_buf.size(0), s = res_buf.size(1), N = res_buf.size(2), H = res_buf.size(3);
    int64_t T = b * s;
    auto next_old4 = torch::empty({b, s, 4, H}, res_buf.options());
    auto inv_next = torch::empty({b, s}, res_buf.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    bool comp_inv = (next_eps > 0.0);
    float eps_f = static_cast<float>(next_eps);
    int iu0 = (int)u0, iu1 = (int)u1, iu2 = (int)u2, iu3 = (int)u3;
    int inu0 = (int)nu0, inu1 = (int)nu1, inu2 = (int)nu2, inu3 = (int)nu3;

    if (res_buf.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0) && (N == 8 || N == 16)) {
        auto* rp  = reinterpret_cast<__nv_bfloat16*>(res_buf.data_ptr<at::BFloat16>());
        auto* ssp = sum_sq.data_ptr<double>();
        auto* op  = reinterpret_cast<const __nv_bfloat16*>(old_c.data_ptr<at::BFloat16>());
        auto* sp  = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* nop = reinterpret_cast<__nv_bfloat16*>(next_old4.data_ptr<at::BFloat16>());
        auto* ip  = inv_next.data_ptr<float>();
        if (N == 8) {
            if (comp_inv) post_res_mix_sparse_inplace_next_old4_inv_bf16v8_kernel<8, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, op, sp, grp, gpp, nop, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3, inu0, inu1, inu2, inu3);
            else          post_res_mix_sparse_inplace_next_old4_inv_bf16v8_kernel<8, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, op, sp, grp, gpp, nop, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3, inu0, inu1, inu2, inu3);
        } else {
            if (comp_inv) post_res_mix_sparse_inplace_next_old4_inv_bf16v8_kernel<16, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, op, sp, grp, gpp, nop, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3, inu0, inu1, inu2, inu3);
            else          post_res_mix_sparse_inplace_next_old4_inv_bf16v8_kernel<16, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, op, sp, grp, gpp, nop, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3, inu0, inu1, inu2, inu3);
        }
        return {next_old4, inv_next};
    }

    // Generic fallback (fp32 / arbitrary H)
    inv_next = post_res_mix_sparse_inplace_from_old4_inv_cuda(
        res_buf, sum_sq, old_c, sub_c, gr_c, gp_c, group_first, next_eps, u0, u1, u2, u3);
    next_old4 = gather4_streams_cuda(res_buf, nu0, nu1, nu2, nu3).view({b, s, 4, H});
    return {next_old4, inv_next};
}

std::vector<torch::Tensor> pre_mix_bwd_du_from_hs_cuda(
    torch::Tensor hs_loc, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, bool group_first
) {
    auto hs_c = hs_loc.contiguous();
    auto nw_c = norm_w.contiguous();
    auto ir_c = inv_rms.contiguous();
    auto dy_c = grad_out.contiguous();
    int64_t G = group_first ? hs_c.size(0) : hs_c.size(2);
    int64_t b = group_first ? hs_c.size(1) : hs_c.size(0);
    int64_t s = group_first ? hs_c.size(2) : hs_c.size(1);
    int64_t H = hs_c.size(3);
    int64_t T = b * s;
    auto stream = at::cuda::getCurrentCUDAStream();

    if (hs_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0) && H <= 4096 && G == 4) {
        auto du = torch::empty({4, T, H}, hs_c.options());
        int64_t num_ctas = T < 264 ? T : 264;
        auto d_nw_part = torch::empty({num_ctas, H}, hs_c.options().dtype(torch::kFloat32));
        auto* hsp = reinterpret_cast<const __nv_bfloat16*>(hs_c.data_ptr<at::BFloat16>());
        auto* nwp = reinterpret_cast<const __nv_bfloat16*>(nw_c.data_ptr<at::BFloat16>());
        auto* dyp = reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>());
        auto* dup = reinterpret_cast<__nv_bfloat16*>(du.data_ptr<at::BFloat16>());
        if (H <= 2048) {
            pre_mix_bwd_du_from_hs_bf16v8_kernel<256><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                hsp, nwp, ir_c.data_ptr<float>(), dyp, dup, d_nw_part.data_ptr<float>(), T, H, group_first);
        } else {
            pre_mix_bwd_du_from_hs_bf16v8_kernel<512><<<static_cast<unsigned int>(num_ctas), 512, 0, stream>>>(
                hsp, nwp, ir_c.data_ptr<float>(), dyp, dup, d_nw_part.data_ptr<float>(), T, H, group_first);
        }
        return {du, d_nw_part.sum(0).to(norm_w.scalar_type())};
    }

    // Generic fallback (fp32 / arbitrary H): exact algebra
    auto hs_gt = group_first ? hs_c.view({G, T, H}).to(torch::kFloat32)
                             : hs_c.view({T, G, H}).permute({1, 0, 2}).contiguous().to(torch::kFloat32);
    auto dy_gt = group_first ? dy_c.view({G, T, H}).to(torch::kFloat32)
                             : dy_c.view({T, G, H}).permute({1, 0, 2}).contiguous().to(torch::kFloat32);
    auto nw_f = nw_c.to(torch::kFloat32).view({1, 1, H});
    auto safe_inv_nw = torch::where(nw_f.abs() > 1e-6f, 1.0f / nw_f, torch::zeros_like(nw_f));
    auto u_norm = hs_gt * safe_inv_nw;
    auto d_nw = (dy_gt * u_norm).sum(at::IntArrayRef{0, 1}).to(norm_w.scalar_type());
    auto dot = (dy_gt * hs_gt).mean(-1, true);
    auto ir_gt = ir_c.view({T, G}).transpose(0, 1).unsqueeze(-1);
    auto du = (ir_gt * (dy_gt * nw_f - dot * u_norm)).to(hs_c.scalar_type()).contiguous();
    return {du, d_nw};
}

torch::Tensor pre_mix_bwd_dg_cuda(
    torch::Tensor res, torch::Tensor du
) {
    auto res_c = res.contiguous();
    auto du_c = du.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), N = res_c.size(2), H = res_c.size(3);
    int64_t T = b * s;
    auto stream = at::cuda::getCurrentCUDAStream();

    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0) && H <= 4096 && (N == 8 || N == 16)) {
        auto d_gp = torch::empty({b, s, 4, N}, res_c.options());
        auto* rp  = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* dup = reinterpret_cast<const __nv_bfloat16*>(du_c.data_ptr<at::BFloat16>());
        auto* dgp = reinterpret_cast<__nv_bfloat16*>(d_gp.data_ptr<at::BFloat16>());
        if (H <= 2048) {
            if (N == 8) pre_mix_bwd_dg_bf16v8_kernel<8, 256><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, dup, dgp, T, H);
            else        pre_mix_bwd_dg_bf16v8_kernel<16, 256><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, dup, dgp, T, H);
        } else {
            if (N == 8) pre_mix_bwd_dg_bf16v8_kernel<8, 512><<<static_cast<unsigned int>(T), 512, 0, stream>>>(rp, dup, dgp, T, H);
            else        pre_mix_bwd_dg_bf16v8_kernel<16, 512><<<static_cast<unsigned int>(T), 512, 0, stream>>>(rp, dup, dgp, T, H);
        }
        return d_gp;
    }

    // Generic fallback (fp32): bmm(du_t [T, 4, H], res_t^T [T, H, N]) -> [b, s, 4, N]
    auto du_t = du_c.transpose(0, 1).contiguous().to(torch::kFloat32);
    auto res_t = res_c.view({T, N, H}).to(torch::kFloat32);
    return torch::bmm(du_t, res_t.transpose(1, 2)).view({b, s, 4, N}).to(res_c.scalar_type());
}


std::vector<torch::Tensor> pre_mix_bwd_du_dg_cuda(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, bool group_first
) {
    auto res_c = res.contiguous();
    auto gp_c = g_pre.contiguous();
    auto nw_c = norm_w.contiguous();
    auto ir_c = inv_rms.contiguous();
    auto dy_c = grad_out.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), N = res_c.size(2), H = res_c.size(3);
    int64_t G = gp_c.size(2);
    int64_t T = b * s;
    auto stream = at::cuda::getCurrentCUDAStream();

    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0) && H <= 4096 && G == 4 && (N == 4 || N == 8 || N == 16)) {
        auto du = torch::empty({4, T, H}, res_c.options());
        auto d_gp = torch::empty_like(gp_c);
        int64_t num_ctas = T < 264 ? T : 264;
        auto d_nw_part = torch::empty({num_ctas, H}, res_c.options().dtype(torch::kFloat32));
        auto* rp  = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* gp  = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* np  = reinterpret_cast<const __nv_bfloat16*>(nw_c.data_ptr<at::BFloat16>());
        auto* yp  = reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr<at::BFloat16>());
        auto* dup = reinterpret_cast<__nv_bfloat16*>(du.data_ptr<at::BFloat16>());
        auto* dgp = reinterpret_cast<__nv_bfloat16*>(d_gp.data_ptr<at::BFloat16>());
        if (H <= 2048) {
            if (N == 4)      pre_mix_bwd_du_dg_largeN_g4_v11_kernel<4, 256><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                rp, gp, np, ir_c.data_ptr<float>(), yp, dup, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            else if (N == 8) pre_mix_bwd_du_dg_largeN_g4_v11_kernel<8, 256><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                rp, gp, np, ir_c.data_ptr<float>(), yp, dup, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            else             pre_mix_bwd_du_dg_largeN_g4_v11_kernel<16, 256><<<static_cast<unsigned int>(num_ctas), 256, 0, stream>>>(
                rp, gp, np, ir_c.data_ptr<float>(), yp, dup, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
        } else {
            if (N == 4)      pre_mix_bwd_du_dg_largeN_g4_v11_kernel<4, 512><<<static_cast<unsigned int>(num_ctas), 512, 0, stream>>>(
                rp, gp, np, ir_c.data_ptr<float>(), yp, dup, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            else if (N == 8) pre_mix_bwd_du_dg_largeN_g4_v11_kernel<8, 512><<<static_cast<unsigned int>(num_ctas), 512, 0, stream>>>(
                rp, gp, np, ir_c.data_ptr<float>(), yp, dup, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
            else             pre_mix_bwd_du_dg_largeN_g4_v11_kernel<16, 512><<<static_cast<unsigned int>(num_ctas), 512, 0, stream>>>(
                rp, gp, np, ir_c.data_ptr<float>(), yp, dup, dgp, d_nw_part.data_ptr<float>(), T, H, group_first);
        }
        return {du, d_gp, d_nw_part.sum(0).to(norm_w.scalar_type())};
    }

    // Exact generic fallback (fp32 / arbitrary H / N)
    auto res_t = res_c.view({T, N, H}).to(torch::kFloat32);
    auto gp_t = gp_c.view({T, G, N}).to(torch::kFloat32);
    auto u_t = torch::bmm(gp_t, res_t);
    auto dy_t = group_first ? dy_c.view({G, T, H}).transpose(0, 1).contiguous().to(torch::kFloat32)
                            : dy_c.view({T, G, H}).to(torch::kFloat32);
    auto nw_f = nw_c.to(torch::kFloat32).view({1, 1, H});
    auto ir_t = ir_c.view({T, G, 1});
    auto d_nw = (dy_t * u_t * ir_t).sum(at::IntArrayRef{0, 1}).to(norm_w.scalar_type());
    auto dot = (dy_t * nw_f * u_t).mean(-1, true) * (ir_t * ir_t * ir_t);
    auto du_t = dy_t * nw_f * ir_t - dot * u_t;
    auto d_gp = torch::bmm(du_t, res_t.transpose(1, 2)).view({b, s, G, N}).to(gp_c.scalar_type());
    auto du = du_t.transpose(0, 1).contiguous().to(res_c.scalar_type());
    return {du, d_gp, d_nw};
}

void pre_mix_dres_add_gamma_addmm_sparse_inplace_cuda(
    torch::Tensor d_res_buf, torch::Tensor res, torch::Tensor g_pre, torch::Tensor du,
    torch::Tensor gamma,
    torch::Tensor d_raw_pre_u, torch::Tensor W_pre,
    torch::Tensor d_raw_pr_u, torch::Tensor W_pr,
    int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    TORCH_CHECK(d_res_buf.is_contiguous(), "d_res_buf must be contiguous");
    auto res_c = res.contiguous();
    auto gp_c = g_pre.contiguous();
    auto du_c = du.contiguous();
    auto g_c = gamma.contiguous();
    auto du_pre = d_raw_pre_u.contiguous();
    auto w_pre = W_pre.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), N = res_c.size(2), H = res_c.size(3);
    int64_t T = b * s;
    int64_t D = N * H;
    auto stream = at::cuda::getCurrentCUDAStream();

    // 1. Single-pass fused in-place: d_res_buf += gamma * res + g_pre^T @ du
    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0) && H <= 4096 && (N == 8 || N == 16)) {
        auto* drp = reinterpret_cast<__nv_bfloat16*>(d_res_buf.data_ptr<at::BFloat16>());
        auto* rp  = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* gp  = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* dup = reinterpret_cast<const __nv_bfloat16*>(du_c.data_ptr<at::BFloat16>());
        if (H <= 2048) {
            if (N == 8) pre_mix_dres_add_gamma_inplace_bf16v8_kernel<8, 256><<<static_cast<unsigned int>(T), 256, 0, stream>>>(drp, rp, gp, dup, g_c.data_ptr<float>(), T, H);
            else        pre_mix_dres_add_gamma_inplace_bf16v8_kernel<16, 256><<<static_cast<unsigned int>(T), 256, 0, stream>>>(drp, rp, gp, dup, g_c.data_ptr<float>(), T, H);
        } else {
            if (N == 8) pre_mix_dres_add_gamma_inplace_bf16v8_kernel<8, 512><<<static_cast<unsigned int>(T), 512, 0, stream>>>(drp, rp, gp, dup, g_c.data_ptr<float>(), T, H);
            else        pre_mix_dres_add_gamma_inplace_bf16v8_kernel<16, 512><<<static_cast<unsigned int>(T), 512, 0, stream>>>(drp, rp, gp, dup, g_c.data_ptr<float>(), T, H);
        }
    } else {
        auto du_t = du_c.transpose(0, 1).contiguous().to(torch::kFloat32);
        auto gp_t = gp_c.view({T, 4, N}).to(torch::kFloat32);
        auto d_pre = torch::bmm(gp_t.transpose(1, 2), du_t).view({b, s, N, H});
        auto upd = d_res_buf.to(torch::kFloat32) + g_c.view({b, s, 1, 1}) * res_c.to(torch::kFloat32) + d_pre;
        d_res_buf.copy_(upd.to(d_res_buf.scalar_type()));
    }

    // 2. In-place cuBLAS TensorCore addmm_ directly into d_res_buf!
    d_res_buf.view({T, D}).addmm_(du_pre, w_pre);

    // 3. Sparse 4-stream add into d_res_buf[u0..u3]
    auto d_pr = torch::mm(d_raw_pr_u.contiguous(), W_pr.contiguous());
    int iu0 = (int)u0, iu1 = (int)u1, iu2 = (int)u2, iu3 = (int)u3;
    if (d_res_buf.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        int64_t H8 = H >> 3;
        dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((H8 + 255) / 256));
        add_sparse4_inplace_bf16v8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(d_res_buf.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(d_pr.data_ptr<at::BFloat16>()),
            T, N, H8, iu0, iu1, iu2, iu3);
        return;
    }
    dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((H + 255) / 256));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, d_res_buf.scalar_type(), "add_sparse4_inplace3", [&] {
        add_sparse4_inplace_kernel<scalar_t><<<grid, 256, 0, stream>>>(
            d_res_buf.data_ptr<scalar_t>(), d_pr.data_ptr<scalar_t>(), T, N, H, iu0, iu1, iu2, iu3);
    });
}

torch::Tensor gather4_streams_cuda(
    torch::Tensor res, int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    auto res_c = res.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), N = res_c.size(2), H = res_c.size(3);
    int64_t T = b * s;
    auto out = torch::empty({T, 4 * H}, res_c.options());
    auto stream = at::cuda::getCurrentCUDAStream();
    int iu0 = static_cast<int>(u0), iu1 = static_cast<int>(u1), iu2 = static_cast<int>(u2), iu3 = static_cast<int>(u3);
    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        int64_t H8 = H >> 3;
        dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((H8 + 255) / 256));
        gather4_streams_bf16v8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            T, N, H8, iu0, iu1, iu2, iu3);
        return out;
    }
    dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((H + 255) / 256));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_c.scalar_type(), "gather4_streams", [&] {
        gather4_streams_kernel<scalar_t><<<grid, 256, 0, stream>>>(
            res_c.data_ptr<scalar_t>(), out.data_ptr<scalar_t>(), T, N, H, iu0, iu1, iu2, iu3);
    });
    return out;
}

torch::Tensor add_gamma_res_addmm_cuda(
    torch::Tensor d_res_in, torch::Tensor res, torch::Tensor gamma,
    torch::Tensor d_raw_u, torch::Tensor W_all
) {
    auto dri_c = d_res_in.contiguous();
    auto res_c = res.contiguous();
    auto g_c = gamma.contiguous();
    auto du_c = d_raw_u.contiguous();
    auto w_c = W_all.contiguous();
    int64_t T = g_c.numel();
    int64_t D = w_c.size(1);

    auto out = torch::empty_like(res_c);
    auto stream = at::cuda::getCurrentCUDAStream();
    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (D % 8 == 0)) {
        int64_t D8 = D >> 3;
        dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((D8 + 255) / 256));
        add_gamma_res_bf16v8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dri_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>()),
            g_c.data_ptr<float>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            T, D8);
    } else {
        dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((D + 255) / 256));
        AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, res_c.scalar_type(), "add_gamma_res", [&] {
            add_gamma_res_kernel<scalar_t><<<grid, 256, 0, stream>>>(
                dri_c.data_ptr<scalar_t>(), res_c.data_ptr<scalar_t>(), g_c.data_ptr<float>(),
                out.data_ptr<scalar_t>(), T, D);
        });
    }
    out.view({T, D}).addmm_(du_c, w_c);
    return out;
}

torch::Tensor add_gamma_res_addmm_sparse_cuda(
    torch::Tensor d_res_in, torch::Tensor res, torch::Tensor gamma,
    torch::Tensor d_raw_pre_u, torch::Tensor W_pre,
    torch::Tensor d_raw_pr_u, torch::Tensor W_pr,
    int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    auto out = add_gamma_res_addmm_cuda(d_res_in, res, gamma, d_raw_pre_u, W_pre);
    auto d_pr = torch::mm(d_raw_pr_u.contiguous(), W_pr.contiguous());
    int64_t b = res.size(0), s = res.size(1), N = res.size(2), H = res.size(3);
    int64_t T = b * s;
    auto stream = at::cuda::getCurrentCUDAStream();
    int iu0 = static_cast<int>(u0), iu1 = static_cast<int>(u1), iu2 = static_cast<int>(u2), iu3 = static_cast<int>(u3);

    if (out.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        int64_t H8 = H >> 3;
        dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((H8 + 255) / 256));
        add_sparse4_inplace_bf16v8_kernel<<<grid, 256, 0, stream>>>(
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(d_pr.data_ptr<at::BFloat16>()),
            T, N, H8, iu0, iu1, iu2, iu3);
        return out;
    }
    dim3 grid(static_cast<unsigned int>(T), static_cast<unsigned int>((H + 255) / 256));
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::BFloat16, at::ScalarType::Half, out.scalar_type(), "add_sparse4_inplace", [&] {
        add_sparse4_inplace_kernel<scalar_t><<<grid, 256, 0, stream>>>(
            out.data_ptr<scalar_t>(), d_pr.data_ptr<scalar_t>(), T, N, H, iu0, iu1, iu2, iu3);
    });
    return out;
}

std::vector<torch::Tensor> post_res_mix_bwd_inplace_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post,
    torch::Tensor d_res_buf, bool group_first
) {
    TORCH_CHECK(d_res_buf.is_contiguous(), "d_res_buf must be contiguous");
    auto res_c = res.contiguous();
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    int64_t b = res_c.size(0), s = res_c.size(1), H = res_c.size(3);
    int64_t G = gp_c.size(3);
    int64_t T = b * s;

    auto d_sub = torch::empty_like(sub_c);
    auto d_gr = torch::empty_like(gr_c);
    auto d_gp = torch::empty_like(gp_c);
    auto stream = at::cuda::getCurrentCUDAStream();

    if (res_c.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        auto* rp   = reinterpret_cast<const __nv_bfloat16*>(res_c.data_ptr<at::BFloat16>());
        auto* sp   = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp  = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp  = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* drp  = reinterpret_cast<__nv_bfloat16*>(d_res_buf.data_ptr<at::BFloat16>());
        auto* dsp  = reinterpret_cast<__nv_bfloat16*>(d_sub.data_ptr<at::BFloat16>());
        auto* dgrp = reinterpret_cast<__nv_bfloat16*>(d_gr.data_ptr<at::BFloat16>());
        auto* dgpp = reinterpret_cast<__nv_bfloat16*>(d_gp.data_ptr<at::BFloat16>());
        if (G == 1) post_res_mix_bwd_inplace_bf16v8_kernel<1><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, drp, dsp, dgrp, dgpp, T, H, group_first);
        else        post_res_mix_bwd_inplace_bf16v8_kernel<4><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, sp, grp, gpp, drp, dsp, dgrp, dgpp, T, H, group_first);
        return {d_sub, d_gr, d_gp};
    }

    auto out_vec = post_res_mix_bwd_cuda(res_c, sub_c, gr_c, gp_c, d_res_buf.clone(), group_first);
    d_res_buf.copy_(out_vec[0]);
    return {out_vec[1], out_vec[2], out_vec[3]};
}

void accum_gate_grad_and_dln_cuda(
    torch::Tensor dW, torch::Tensor gate_w, torch::Tensor ln_w,
    torch::Tensor d_gate_w_acc, torch::Tensor d_ln_w_acc
) {
    TORCH_CHECK(d_gate_w_acc.is_contiguous() && d_ln_w_acc.is_contiguous(), "grad accumulators must be contiguous");
    auto dw_c = dW.contiguous();
    auto gw_c = gate_w.contiguous();
    auto ln_c = ln_w.contiguous();
    int64_t K = dw_c.size(0), D = dw_c.size(1);
    auto stream = at::cuda::getCurrentCUDAStream();

    if (dw_c.scalar_type() == at::ScalarType::BFloat16 &&
        gw_c.scalar_type() == at::ScalarType::BFloat16 &&
        ln_c.scalar_type() == at::ScalarType::BFloat16 &&
        d_gate_w_acc.scalar_type() == at::ScalarType::BFloat16 &&
        d_ln_w_acc.scalar_type() == at::ScalarType::BFloat16 &&
        (D % 4 == 0)) {
        int64_t D4 = D >> 2;
        int threads = 64;
        int blocks = static_cast<int>((D4 + threads - 1) / threads);
        accum_gate_grad_and_dln_bf16v4_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dw_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gw_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ln_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_gate_w_acc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_ln_w_acc.data_ptr<at::BFloat16>()),
            K, D4);
        return;
    }

    d_gate_w_acc.add_(dw_c * ln_c.unsqueeze(0));
    d_ln_w_acc.add_((dw_c * gw_c).sum(0));
}

void accum_gate_grad_and_dln_sparse_cuda(
    torch::Tensor dW_pr, torch::Tensor gpr_w, torch::Tensor ln_w,
    torch::Tensor d_gpr_w_acc, torch::Tensor d_ln_w_acc,
    int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    TORCH_CHECK(d_gpr_w_acc.is_contiguous() && d_ln_w_acc.is_contiguous(), "grad accumulators must be contiguous");
    auto dw_c = dW_pr.contiguous();
    auto gw_c = gpr_w.contiguous();
    auto ln_c = ln_w.contiguous();
    int64_t K = dw_c.size(0), D_pr = dw_c.size(1);
    int64_t H = D_pr / 4;
    auto stream = at::cuda::getCurrentCUDAStream();

    if (dw_c.scalar_type() == at::ScalarType::BFloat16 &&
        gw_c.scalar_type() == at::ScalarType::BFloat16 &&
        ln_c.scalar_type() == at::ScalarType::BFloat16 &&
        d_gpr_w_acc.scalar_type() == at::ScalarType::BFloat16 &&
        d_ln_w_acc.scalar_type() == at::ScalarType::BFloat16 &&
        (H % 4 == 0)) {
        int64_t H4 = H >> 2;
        int64_t D4 = 4 * H4;
        int threads = 64;
        int blocks = static_cast<int>((D4 + threads - 1) / threads);
        accum_gate_grad_and_dln_sparse_bf16v4_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(dw_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(gw_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<const __nv_bfloat16*>(ln_c.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_gpr_w_acc.data_ptr<at::BFloat16>()),
            reinterpret_cast<__nv_bfloat16*>(d_ln_w_acc.data_ptr<at::BFloat16>()),
            K, H4, static_cast<int>(u0), static_cast<int>(u1), static_cast<int>(u2), static_cast<int>(u3));
        return;
    }

    int64_t N = ln_c.numel() / H;
    auto ln_2d = ln_c.view({N, H});
    auto ln_sel = torch::cat({ln_2d[u0], ln_2d[u1], ln_2d[u2], ln_2d[u3]}, 0);
    d_gpr_w_acc.add_(dw_c * ln_sel.unsqueeze(0));
    auto d_ln_sel = (dw_c * gw_c).sum(0).view({4, H});
    auto d_ln_2d = d_ln_w_acc.view({N, H});
    d_ln_2d[u0].add_(d_ln_sel[0]);
    d_ln_2d[u1].add_(d_ln_sel[1]);
    d_ln_2d[u2].add_(d_ln_sel[2]);
    d_ln_2d[u3].add_(d_ln_sel[3]);
}

torch::Tensor post_res_mix_sparse_inplace_prefill_inv_cuda(
    torch::Tensor res_buf, torch::Tensor sum_sq, torch::Tensor sub,
    torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps, int64_t u0, int64_t u1, int64_t u2, int64_t u3
) {
    TORCH_CHECK(res_buf.is_contiguous(), "res_buf must be contiguous");
    TORCH_CHECK(sum_sq.is_contiguous() && sum_sq.scalar_type() == torch::kFloat64, "sum_sq must be contiguous float64");
    auto sub_c = sub.contiguous();
    auto gr_c = g_res.contiguous();
    auto gp_c = g_post.contiguous();
    int64_t b = res_buf.size(0), s = res_buf.size(1), N = res_buf.size(2), H = res_buf.size(3);
    int64_t T = b * s;
    auto inv_next = torch::empty({b, s}, res_buf.options().dtype(torch::kFloat32));
    auto stream = at::cuda::getCurrentCUDAStream();
    bool comp_inv = (next_eps > 0.0);
    float eps_f = static_cast<float>(next_eps);
    int iu0 = static_cast<int>(u0), iu1 = static_cast<int>(u1), iu2 = static_cast<int>(u2), iu3 = static_cast<int>(u3);

    if (res_buf.scalar_type() == at::ScalarType::BFloat16 && (H % 8 == 0)) {
        auto* rp  = reinterpret_cast<__nv_bfloat16*>(res_buf.data_ptr<at::BFloat16>());
        auto* ssp = sum_sq.data_ptr<double>();
        auto* sp  = reinterpret_cast<const __nv_bfloat16*>(sub_c.data_ptr<at::BFloat16>());
        auto* grp = reinterpret_cast<const __nv_bfloat16*>(gr_c.data_ptr<at::BFloat16>());
        auto* gpp = reinterpret_cast<const __nv_bfloat16*>(gp_c.data_ptr<at::BFloat16>());
        auto* ip  = inv_next.data_ptr<float>();
        if (N == 8) {
            if (comp_inv) post_res_mix_sparse_inplace_prefill_inv_bf16v8_kernel<8, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, sp, grp, gpp, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            else          post_res_mix_sparse_inplace_prefill_inv_bf16v8_kernel<8, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, sp, grp, gpp, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            return inv_next;
        } else if (N == 16) {
            if (comp_inv) post_res_mix_sparse_inplace_prefill_inv_bf16v8_kernel<16, 4, true><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, sp, grp, gpp, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            else          post_res_mix_sparse_inplace_prefill_inv_bf16v8_kernel<16, 4, false><<<static_cast<unsigned int>(T), 256, 0, stream>>>(rp, ssp, sp, grp, gpp, ip, T, H, group_first, eps_f, iu0, iu1, iu2, iu3);
            return inv_next;
        }
    }
    auto out_vec = post_res_mix_sparse_inplace_inv_cuda(res_buf, sum_sq, sub_c, gr_c, gp_c, group_first, next_eps, u0, u1, u2, u3);
    return out_vec[1];
}
"""

_CPP_SRC = """
std::vector<torch::Tensor> pre_mix_rmsnorm_fwd_cuda(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, double eps, bool group_first);
std::vector<torch::Tensor> pre_mix_rmsnorm_bwd_cuda(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, bool group_first);
std::vector<torch::Tensor> pre_mix_rmsnorm_bwd_accum_cuda(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, torch::Tensor d_res_in, bool group_first);
torch::Tensor post_res_mix_fwd_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post, bool group_first);
std::vector<torch::Tensor> post_res_mix_inv_fwd_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps);
std::vector<torch::Tensor> post_res_mix_bwd_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post,
    torch::Tensor grad_out, bool group_first);
std::vector<torch::Tensor> post_res_mix_sparse_inv_fwd_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps, int64_t u0, int64_t u1, int64_t u2, int64_t u3);
std::vector<torch::Tensor> post_res_mix_sparse_bwd_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post,
    torch::Tensor grad_out, bool group_first, int64_t u0, int64_t u1, int64_t u2, int64_t u3);
std::vector<torch::Tensor> post_res_mix_sparse_inplace_inv_cuda(
    torch::Tensor res_buf, torch::Tensor sum_sq, torch::Tensor sub,
    torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps, int64_t u0, int64_t u1, int64_t u2, int64_t u3);
std::vector<torch::Tensor> post_res_mix_sparse_restore_bwd_cuda(
    torch::Tensor res_buf, torch::Tensor old_4, torch::Tensor sub,
    torch::Tensor g_res, torch::Tensor g_post, torch::Tensor d_res_buf,
    bool group_first, int64_t u0, int64_t u1, int64_t u2, int64_t u3);
std::vector<torch::Tensor> pre_mix_rmsnorm_bwd_inplace_cuda(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, torch::Tensor d_res_buf, bool group_first);
torch::Tensor post_res_mix_sparse_inplace_from_old4_inv_cuda(
    torch::Tensor res_buf, torch::Tensor sum_sq, torch::Tensor old_4, torch::Tensor sub,
    torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps, int64_t u0, int64_t u1, int64_t u2, int64_t u3);
void add_gamma_res_addmm_sparse_inplace_cuda(
    torch::Tensor d_res_buf, torch::Tensor res, torch::Tensor gamma,
    torch::Tensor d_raw_pre_u, torch::Tensor W_pre,
    torch::Tensor d_raw_pr_u, torch::Tensor W_pr,
    int64_t u0, int64_t u1, int64_t u2, int64_t u3);
std::vector<torch::Tensor> post_res_mix_sparse_inplace_next_old4_inv_cuda(
    torch::Tensor res_buf, torch::Tensor sum_sq, torch::Tensor old_4, torch::Tensor sub,
    torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps,
    int64_t u0, int64_t u1, int64_t u2, int64_t u3,
    int64_t nu0, int64_t nu1, int64_t nu2, int64_t nu3);
std::vector<torch::Tensor> pre_mix_bwd_du_from_hs_cuda(
    torch::Tensor hs_loc, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, bool group_first);
torch::Tensor pre_mix_bwd_dg_cuda(
    torch::Tensor res, torch::Tensor du);
std::vector<torch::Tensor> pre_mix_bwd_du_dg_cuda(
    torch::Tensor res, torch::Tensor g_pre, torch::Tensor norm_w, torch::Tensor inv_rms,
    torch::Tensor grad_out, bool group_first);
void pre_mix_dres_add_gamma_addmm_sparse_inplace_cuda(
    torch::Tensor d_res_buf, torch::Tensor res, torch::Tensor g_pre, torch::Tensor du,
    torch::Tensor gamma,
    torch::Tensor d_raw_pre_u, torch::Tensor W_pre,
    torch::Tensor d_raw_pr_u, torch::Tensor W_pr,
    int64_t u0, int64_t u1, int64_t u2, int64_t u3);
torch::Tensor gather4_streams_cuda(
    torch::Tensor res, int64_t u0, int64_t u1, int64_t u2, int64_t u3);
torch::Tensor add_gamma_res_addmm_cuda(
    torch::Tensor d_res_in, torch::Tensor res, torch::Tensor gamma,
    torch::Tensor d_raw_u, torch::Tensor W_all);
torch::Tensor add_gamma_res_addmm_sparse_cuda(
    torch::Tensor d_res_in, torch::Tensor res, torch::Tensor gamma,
    torch::Tensor d_raw_pre_u, torch::Tensor W_pre,
    torch::Tensor d_raw_pr_u, torch::Tensor W_pr,
    int64_t u0, int64_t u1, int64_t u2, int64_t u3);
std::vector<torch::Tensor> post_res_mix_bwd_inplace_cuda(
    torch::Tensor res, torch::Tensor sub, torch::Tensor g_res, torch::Tensor g_post,
    torch::Tensor d_res_buf, bool group_first);
void accum_gate_grad_and_dln_cuda(
    torch::Tensor dW, torch::Tensor gate_w, torch::Tensor ln_w,
    torch::Tensor d_gate_w_acc, torch::Tensor d_ln_w_acc);
void accum_gate_grad_and_dln_sparse_cuda(
    torch::Tensor dW_pr, torch::Tensor gpr_w, torch::Tensor ln_w,
    torch::Tensor d_gpr_w_acc, torch::Tensor d_ln_w_acc,
    int64_t u0, int64_t u1, int64_t u2, int64_t u3);
torch::Tensor post_res_mix_sparse_inplace_prefill_inv_cuda(
    torch::Tensor res_buf, torch::Tensor sum_sq, torch::Tensor sub,
    torch::Tensor g_res, torch::Tensor g_post,
    bool group_first, double next_eps, int64_t u0, int64_t u1, int64_t u2, int64_t u3);
"""


def _get_ext():
    global _EXT
    if _EXT is not None:
        return _EXT
    from torch.utils.cpp_extension import load_inline

    build_dir = "/tmp/tphc_hc_fusion_cuda_ext_v15"
    os.makedirs(build_dir, exist_ok=True)
    lock_path = "/tmp/tphc_hc_fusion_cuda_ext_v15.lock"
    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            _EXT = load_inline(
                name="tphc_hc_fusion_cuda_ext_v15",
                cpp_sources=_CPP_SRC,
                cuda_sources=_CUDA_SRC,
                functions=[
                    "pre_mix_rmsnorm_fwd_cuda",
                    "pre_mix_rmsnorm_bwd_cuda",
                    "pre_mix_rmsnorm_bwd_accum_cuda",
                    "post_res_mix_fwd_cuda",
                    "post_res_mix_inv_fwd_cuda",
                    "post_res_mix_bwd_cuda",
                    "post_res_mix_sparse_inv_fwd_cuda",
                    "post_res_mix_sparse_bwd_cuda",
                    "post_res_mix_sparse_inplace_inv_cuda",
                    "post_res_mix_sparse_restore_bwd_cuda",
                    "pre_mix_rmsnorm_bwd_inplace_cuda",
                    "post_res_mix_sparse_inplace_from_old4_inv_cuda",
                    "add_gamma_res_addmm_sparse_inplace_cuda",
                    "post_res_mix_sparse_inplace_next_old4_inv_cuda",
                    "pre_mix_bwd_du_from_hs_cuda",
                    "pre_mix_bwd_dg_cuda",
                    "pre_mix_bwd_du_dg_cuda",
                    "pre_mix_dres_add_gamma_addmm_sparse_inplace_cuda",
                    "gather4_streams_cuda",
                    "add_gamma_res_addmm_cuda",
                    "add_gamma_res_addmm_sparse_cuda",
                    "post_res_mix_bwd_inplace_cuda",
                    "accum_gate_grad_and_dln_cuda",
                    "accum_gate_grad_and_dln_sparse_cuda",
                    "post_res_mix_sparse_inplace_prefill_inv_cuda",
                ],
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                build_directory=build_dir,
                verbose=False,
            )
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
    return _EXT


# ---- Custom Op 1: hc_pre_mix_rmsnorm (N=4, 8, 16) ----

@torch.library.custom_op("tphc::hc_pre_mix_rmsnorm_fwd_raw", mutates_args=())
def _pre_mix_rmsnorm_fwd_raw(
    res: torch.Tensor, g_pre: torch.Tensor, norm_w: torch.Tensor, eps: float, group_first: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out, inv_rms = _get_ext().pre_mix_rmsnorm_fwd_cuda(res, g_pre, norm_w, eps, group_first)
    return out, inv_rms


@_pre_mix_rmsnorm_fwd_raw.register_fake
def _(res: torch.Tensor, g_pre: torch.Tensor, norm_w: torch.Tensor, eps: float, group_first: bool):
    b, s, _, H = res.shape
    G = g_pre.shape[2]
    if G == 1 and not group_first:
        out = torch.empty((b, s, H), device=res.device, dtype=res.dtype)
    elif group_first:
        out = torch.empty((G, b, s, H), device=res.device, dtype=res.dtype)
    else:
        out = torch.empty((b, s, G, H), device=res.device, dtype=res.dtype)
    inv_rms = torch.empty((b * s, G), device=res.device, dtype=torch.float32)
    return out, inv_rms


@torch.library.custom_op("tphc::hc_pre_mix_rmsnorm_fwd", mutates_args=())
def _pre_mix_rmsnorm_fwd(
    res: torch.Tensor, g_pre: torch.Tensor, norm_w: torch.Tensor, eps: float, group_first: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    out, inv_rms = _get_ext().pre_mix_rmsnorm_fwd_cuda(res, g_pre, norm_w, eps, group_first)
    return out, inv_rms


@_pre_mix_rmsnorm_fwd.register_fake
def _(res: torch.Tensor, g_pre: torch.Tensor, norm_w: torch.Tensor, eps: float, group_first: bool):
    b, s, _, H = res.shape
    G = g_pre.shape[2]
    if G == 1 and not group_first:
        out = torch.empty((b, s, H), device=res.device, dtype=res.dtype)
    elif group_first:
        out = torch.empty((G, b, s, H), device=res.device, dtype=res.dtype)
    else:
        out = torch.empty((b, s, G, H), device=res.device, dtype=res.dtype)
    inv_rms = torch.empty((b * s, G), device=res.device, dtype=torch.float32)
    return out, inv_rms


@torch.library.custom_op("tphc::hc_pre_mix_rmsnorm_bwd", mutates_args=())
def _pre_mix_rmsnorm_bwd(
    res: torch.Tensor, g_pre: torch.Tensor, norm_w: torch.Tensor, inv_rms: torch.Tensor,
    grad_out: torch.Tensor, group_first: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d_res, d_gp, d_nw = _get_ext().pre_mix_rmsnorm_bwd_cuda(res, g_pre, norm_w, inv_rms, grad_out, group_first)
    return d_res, d_gp, d_nw


@_pre_mix_rmsnorm_bwd.register_fake
def _(res: torch.Tensor, g_pre: torch.Tensor, norm_w: torch.Tensor, inv_rms: torch.Tensor,
      grad_out: torch.Tensor, group_first: bool):
    return torch.empty_like(res), torch.empty_like(g_pre), torch.empty_like(norm_w)


@torch.library.custom_op("tphc::hc_pre_mix_rmsnorm_bwd_accum", mutates_args=())
def _pre_mix_rmsnorm_bwd_accum(
    res: torch.Tensor, g_pre: torch.Tensor, norm_w: torch.Tensor, inv_rms: torch.Tensor,
    grad_out: torch.Tensor, d_res_in: torch.Tensor, group_first: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d_res, d_gp, d_nw = _get_ext().pre_mix_rmsnorm_bwd_accum_cuda(
        res, g_pre, norm_w, inv_rms, grad_out, d_res_in, group_first
    )
    return d_res, d_gp, d_nw


@_pre_mix_rmsnorm_bwd_accum.register_fake
def _(res: torch.Tensor, g_pre: torch.Tensor, norm_w: torch.Tensor, inv_rms: torch.Tensor,
      grad_out: torch.Tensor, d_res_in: torch.Tensor, group_first: bool):
    return torch.empty_like(res), torch.empty_like(g_pre), torch.empty_like(norm_w)


def _pre_setup(ctx, inputs, output):
    res, g_pre, norm_w, eps, group_first = inputs
    _, inv_rms = output
    ctx.group_first = group_first
    ctx.save_for_backward(res, g_pre, norm_w, inv_rms)


def _pre_bwd(ctx, grad_out, _grad_inv):
    res, g_pre, norm_w, inv_rms = ctx.saved_tensors
    d_res, d_gp, d_nw = _pre_mix_rmsnorm_bwd(res, g_pre, norm_w, inv_rms, grad_out, ctx.group_first)
    return d_res, d_gp, d_nw, None, None


torch.library.register_autograd("tphc::hc_pre_mix_rmsnorm_fwd", _pre_bwd, setup_context=_pre_setup)


# ---- Custom Op 2: hc_post_res_mix (dense N=4) & hc_post_res_mix_sparse_inv (N=8,16) ----

@torch.library.custom_op("tphc::hc_post_res_mix_fwd", mutates_args=())
def _post_res_mix_fwd(
    res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor, group_first: bool
) -> torch.Tensor:
    return _get_ext().post_res_mix_fwd_cuda(res, sub, g_res, g_post, group_first)


@_post_res_mix_fwd.register_fake
def _(res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor, group_first: bool):
    return torch.empty_like(res)


@torch.library.custom_op("tphc::hc_post_res_mix_inv_fwd", mutates_args=())
def _post_res_mix_inv_fwd(
    res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor,
    group_first: bool, next_eps: float
) -> tuple[torch.Tensor, torch.Tensor]:
    out, inv_next = _get_ext().post_res_mix_inv_fwd_cuda(res, sub, g_res, g_post, group_first, next_eps)
    return out, inv_next


@_post_res_mix_inv_fwd.register_fake
def _(res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor,
      group_first: bool, next_eps: float):
    b, s = res.shape[0], res.shape[1]
    return torch.empty_like(res), torch.empty((b, s), device=res.device, dtype=torch.float32)


@torch.library.custom_op("tphc::hc_post_res_mix_bwd", mutates_args=())
def _post_res_mix_bwd(
    res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor,
    grad_out: torch.Tensor, group_first: bool
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d_res, d_sub, d_gr, d_gp = _get_ext().post_res_mix_bwd_cuda(res, sub, g_res, g_post, grad_out, group_first)
    return d_res, d_sub, d_gr, d_gp


@_post_res_mix_bwd.register_fake
def _(res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor,
      grad_out: torch.Tensor, group_first: bool):
    return torch.empty_like(res), torch.empty_like(sub), torch.empty_like(g_res), torch.empty_like(g_post)


def _post_setup(ctx, inputs, output):
    res, sub, g_res, g_post, group_first = inputs
    ctx.group_first = group_first
    ctx.save_for_backward(res, sub, g_res, g_post)


def _post_bwd(ctx, grad_out):
    res, sub, g_res, g_post = ctx.saved_tensors
    d_res, d_sub, d_gr, d_gp = _post_res_mix_bwd(res, sub, g_res, g_post, grad_out, ctx.group_first)
    return d_res, d_sub, d_gr, d_gp, None


torch.library.register_autograd("tphc::hc_post_res_mix_fwd", _post_bwd, setup_context=_post_setup)


def _post_inv_setup(ctx, inputs, output):
    res, sub, g_res, g_post, group_first, next_eps = inputs
    ctx.group_first = group_first
    ctx.save_for_backward(res, sub, g_res, g_post)


def _post_inv_bwd(ctx, grad_out, _grad_inv):
    res, sub, g_res, g_post = ctx.saved_tensors
    d_res, d_sub, d_gr, d_gp = _post_res_mix_bwd(res, sub, g_res, g_post, grad_out, ctx.group_first)
    return d_res, d_sub, d_gr, d_gp, None, None


torch.library.register_autograd("tphc::hc_post_res_mix_inv_fwd", _post_inv_bwd, setup_context=_post_inv_setup)


@torch.library.custom_op("tphc::hc_post_res_mix_sparse_inv_fwd", mutates_args=())
def _post_res_mix_sparse_inv_fwd(
    res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor,
    group_first: bool, next_eps: float, u0: int, u1: int, u2: int, u3: int
) -> tuple[torch.Tensor, torch.Tensor]:
    out, inv_next = _get_ext().post_res_mix_sparse_inv_fwd_cuda(
        res, sub, g_res, g_post, group_first, next_eps, u0, u1, u2, u3
    )
    return out, inv_next


@_post_res_mix_sparse_inv_fwd.register_fake
def _(res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor,
      group_first: bool, next_eps: float, u0: int, u1: int, u2: int, u3: int):
    b, s = res.shape[0], res.shape[1]
    return torch.empty_like(res), torch.empty((b, s), device=res.device, dtype=torch.float32)


@torch.library.custom_op("tphc::hc_post_res_mix_sparse_bwd", mutates_args=())
def _post_res_mix_sparse_bwd(
    res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor,
    grad_out: torch.Tensor, group_first: bool, u0: int, u1: int, u2: int, u3: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    d_res, d_sub, d_gr, d_gp = _get_ext().post_res_mix_sparse_bwd_cuda(
        res, sub, g_res, g_post, grad_out, group_first, u0, u1, u2, u3
    )
    return d_res, d_sub, d_gr, d_gp


@_post_res_mix_sparse_bwd.register_fake
def _(res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor,
      grad_out: torch.Tensor, group_first: bool, u0: int, u1: int, u2: int, u3: int):
    return torch.empty_like(res), torch.empty_like(sub), torch.empty_like(g_res), torch.empty_like(g_post)


def _post_sparse_inv_setup(ctx, inputs, output):
    res, sub, g_res, g_post, group_first, next_eps, u0, u1, u2, u3 = inputs
    ctx.group_first = group_first
    ctx.us = (u0, u1, u2, u3)
    ctx.save_for_backward(res, sub, g_res, g_post)


def _post_sparse_inv_bwd(ctx, grad_out, _grad_inv):
    res, sub, g_res, g_post = ctx.saved_tensors
    u0, u1, u2, u3 = ctx.us
    d_res, d_sub, d_gr, d_gp = _post_res_mix_sparse_bwd(
        res, sub, g_res, g_post, grad_out, ctx.group_first, u0, u1, u2, u3
    )
    return d_res, d_sub, d_gr, d_gp, None, None, None, None, None, None


torch.library.register_autograd(
    "tphc::hc_post_res_mix_sparse_inv_fwd", _post_sparse_inv_bwd, setup_context=_post_sparse_inv_setup
)


# ---- Custom Op 3: gather4_streams + add_gamma_res_addmm (dense & sparse) ----

@torch.library.custom_op("tphc::hc_gather4_streams", mutates_args=())
def _gather4_streams(res: torch.Tensor, u0: int, u1: int, u2: int, u3: int) -> torch.Tensor:
    return _get_ext().gather4_streams_cuda(res, u0, u1, u2, u3)


@_gather4_streams.register_fake
def _(res: torch.Tensor, u0: int, u1: int, u2: int, u3: int):
    b, s, _, H = res.shape
    return torch.empty((b * s, 4 * H), device=res.device, dtype=res.dtype)


@torch.library.custom_op("tphc::hc_gather4_streams_bwd", mutates_args=())
def _gather4_streams_bwd(res: torch.Tensor, u0: int, u1: int, u2: int, u3: int) -> torch.Tensor:
    return _get_ext().gather4_streams_cuda(res, u0, u1, u2, u3)


@_gather4_streams_bwd.register_fake
def _(res: torch.Tensor, u0: int, u1: int, u2: int, u3: int):
    b, s, _, H = res.shape
    return torch.empty((b * s, 4 * H), device=res.device, dtype=res.dtype)


@torch.library.custom_op("tphc::hc_add_gamma_res_addmm", mutates_args=())
def _add_gamma_res_addmm(
    d_res_in: torch.Tensor, res: torch.Tensor, gamma: torch.Tensor,
    d_raw_u: torch.Tensor, W_all: torch.Tensor
) -> torch.Tensor:
    from .hc_triton_fused import add_gamma_res_addmm_n4_triton
    if res.ndim == 4 and res.size(2) == 4 and res.dtype == torch.bfloat16:
        out = torch.empty_like(res)
        if add_gamma_res_addmm_n4_triton(out, d_res_in.contiguous(), res.contiguous(), gamma.contiguous(), d_raw_u, W_all):
            return out
    return _get_ext().add_gamma_res_addmm_cuda(d_res_in, res, gamma, d_raw_u, W_all)


@_add_gamma_res_addmm.register_fake
def _(d_res_in: torch.Tensor, res: torch.Tensor, gamma: torch.Tensor,
      d_raw_u: torch.Tensor, W_all: torch.Tensor):
    return torch.empty_like(res)


@torch.library.custom_op("tphc::hc_add_gamma_res_addmm_sparse", mutates_args=())
def _add_gamma_res_addmm_sparse(
    d_res_in: torch.Tensor, res: torch.Tensor, gamma: torch.Tensor,
    d_raw_pre_u: torch.Tensor, W_pre: torch.Tensor,
    d_raw_pr_u: torch.Tensor, W_pr: torch.Tensor,
    u0: int, u1: int, u2: int, u3: int
) -> torch.Tensor:
    return _get_ext().add_gamma_res_addmm_sparse_cuda(
        d_res_in, res, gamma, d_raw_pre_u, W_pre, d_raw_pr_u, W_pr, u0, u1, u2, u3
    )


@_add_gamma_res_addmm_sparse.register_fake
def _(d_res_in: torch.Tensor, res: torch.Tensor, gamma: torch.Tensor,
      d_raw_pre_u: torch.Tensor, W_pre: torch.Tensor,
      d_raw_pr_u: torch.Tensor, W_pr: torch.Tensor,
      u0: int, u1: int, u2: int, u3: int):
    return torch.empty_like(res)


# ---- Autograd passthrough wrappers (zero-copy view -> eliminates aten::add_ in bwd) ----

class _HcPreMixRmsNormAccumFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, res, g_pre, norm_w, eps, group_first):
        out, inv_rms = torch.ops.tphc.hc_pre_mix_rmsnorm_fwd_raw(res, g_pre, norm_w, eps, group_first)
        ctx.group_first = group_first
        ctx.save_for_backward(res, g_pre, norm_w, inv_rms)
        return out, res.view_as(res)

    @staticmethod
    def backward(ctx, grad_out, grad_res_in):
        res, g_pre, norm_w, inv_rms = ctx.saved_tensors
        if grad_res_in is None:
            d_res, d_gp, d_nw = torch.ops.tphc.hc_pre_mix_rmsnorm_bwd(
                res, g_pre, norm_w, inv_rms, grad_out, ctx.group_first
            )
        else:
            d_res, d_gp, d_nw = torch.ops.tphc.hc_pre_mix_rmsnorm_bwd_accum(
                res, g_pre, norm_w, inv_rms, grad_out, grad_res_in, ctx.group_first
            )
        return d_res, d_gp, d_nw, None, None


class _HcNormGateProjFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, res, inv_rms, gate_w, ln_w):
        bsz, s_loc = res.shape[0], res.shape[1]
        D = gate_w.shape[1]
        res_2d = res.reshape(bsz * s_loc, D)
        W_all = gate_w * ln_w.unsqueeze(0)
        raw_u = F.linear(res_2d, W_all)
        inv_cast = inv_rms.reshape(bsz * s_loc, 1).to(res.dtype)
        raw = (raw_u * inv_cast).view(bsz, s_loc, -1)
        ctx.save_for_backward(res, inv_rms, gate_w, ln_w, W_all, raw_u)
        return raw, res.view_as(res)

    @staticmethod
    def backward(ctx, d_raw, d_res_in):
        res, inv_rms, gate_w, ln_w, W_all, raw_u = ctx.saved_tensors
        bsz, s_loc = res.shape[0], res.shape[1]
        T = bsz * s_loc
        D = gate_w.shape[1]
        d_raw_2d = d_raw.reshape(T, -1)
        inv_1d = inv_rms.reshape(T)
        d_raw_u = (d_raw_2d.float() * inv_1d.unsqueeze(1)).to(res.dtype)
        s_dot = (d_raw_2d.float() * raw_u.float()).sum(dim=1)
        gamma = -(inv_1d * inv_1d * inv_1d) * s_dot * (1.0 / float(D))

        res_2d = res.reshape(T, D)
        dW_all = torch.mm(d_raw_u.t(), res_2d)
        d_gate_w = dW_all * ln_w.unsqueeze(0)
        d_ln_w = (dW_all * gate_w).sum(dim=0)

        if d_res_in is None:
            d_res_out = (torch.mm(d_raw_u, W_all) + (gamma.unsqueeze(1) * res_2d.float()).to(res.dtype)).view_as(res)
        else:
            d_res_out = torch.ops.tphc.hc_add_gamma_res_addmm(d_res_in, res, gamma, d_raw_u, W_all)
        return d_res_out, None, d_gate_w, d_ln_w


class _HcNormGateProjSparseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, res, inv_rms, gate_pre_w, gate_pr_w, ln_w, u0, u1, u2, u3):
        bsz, s_loc, N, H = res.shape
        T = bsz * s_loc
        D = N * H
        ln_2d = ln_w.view(N, H)
        ln_sel = torch.cat([ln_2d[u0], ln_2d[u1], ln_2d[u2], ln_2d[u3]], dim=0)
        W_pre = gate_pre_w * ln_w.unsqueeze(0)
        W_pr = gate_pr_w * ln_sel.unsqueeze(0)

        res_2d = res.reshape(T, D)
        raw_pre_u = F.linear(res_2d, W_pre)
        res_sel = torch.ops.tphc.hc_gather4_streams(res, u0, u1, u2, u3)
        raw_pr_u = F.linear(res_sel, W_pr)

        inv_cast = inv_rms.reshape(T, 1).to(res.dtype)
        raw_pre = (raw_pre_u * inv_cast).view(bsz, s_loc, -1)
        raw_pr = (raw_pr_u * inv_cast).view(bsz, s_loc, -1)

        ctx.us = (u0, u1, u2, u3)
        ctx.save_for_backward(res, inv_rms, gate_pre_w, gate_pr_w, ln_w, ln_sel, W_pre, W_pr, raw_pre_u, raw_pr_u)
        return raw_pre, raw_pr, res.view_as(res)

    @staticmethod
    def backward(ctx, d_raw_pre, d_raw_pr, d_res_in):
        res, inv_rms, gate_pre_w, gate_pr_w, ln_w, ln_sel, W_pre, W_pr, raw_pre_u, raw_pr_u = ctx.saved_tensors
        u0, u1, u2, u3 = ctx.us
        bsz, s_loc, N, H = res.shape
        T = bsz * s_loc
        D = N * H
        inv_1d = inv_rms.reshape(T)
        d_raw_pre_2d = d_raw_pre.reshape(T, -1)
        d_raw_pr_2d = d_raw_pr.reshape(T, -1)
        d_raw_pre_u = (d_raw_pre_2d.float() * inv_1d.unsqueeze(1)).to(res.dtype)
        d_raw_pr_u = (d_raw_pr_2d.float() * inv_1d.unsqueeze(1)).to(res.dtype)

        s_dot = (d_raw_pre_2d.float() * raw_pre_u.float()).sum(dim=1) + (
            d_raw_pr_2d.float() * raw_pr_u.float()
        ).sum(dim=1)
        gamma = -(inv_1d * inv_1d * inv_1d) * s_dot * (1.0 / float(D))

        res_2d = res.reshape(T, D)
        dW_pre = torch.mm(d_raw_pre_u.t(), res_2d)
        d_gate_pre_w = dW_pre * ln_w.unsqueeze(0)
        d_ln_2d = (dW_pre * gate_pre_w).sum(dim=0).view(N, H)

        # Use distinct op name so AOTAutograd CSE does NOT save 64 MiB res_sel from fwd->bwd!
        res_sel = torch.ops.tphc.hc_gather4_streams_bwd(res, u0, u1, u2, u3)
        dW_pr = torch.mm(d_raw_pr_u.t(), res_sel)
        d_gate_pr_w = dW_pr * ln_sel.unsqueeze(0)
        d_ln_sel = (dW_pr * gate_pr_w).sum(dim=0).view(4, H)

        upd_map = {u0: 0, u1: 1, u2: 2, u3: 3}
        d_ln_w = torch.cat(
            [d_ln_2d[n] + d_ln_sel[upd_map[n]] if n in upd_map else d_ln_2d[n] for n in range(N)],
            dim=0,
        )

        if d_res_in is None:
            d_res_in_use = torch.zeros_like(res)
        else:
            d_res_in_use = d_res_in
        d_res_out = torch.ops.tphc.hc_add_gamma_res_addmm_sparse(
            d_res_in_use, res, gamma, d_raw_pre_u, W_pre, d_raw_pr_u, W_pr, u0, u1, u2, u3
        )
        return d_res_out, None, d_gate_pre_w, d_gate_pr_w, d_ln_w, None, None, None, None


# ---- Public APIs ----

def warmup_hc_fusion_cuda() -> None:
    if torch.cuda.is_available() and os.environ.get("TPHC_DISABLE_HC_FUSION", "0") != "1":
        _get_ext()


def hc_pre_mix_rmsnorm(
    res: torch.Tensor, g_pre: torch.Tensor, norm_w: torch.Tensor, eps: float, group_first: bool = False
) -> torch.Tensor:
    out, _ = torch.ops.tphc.hc_pre_mix_rmsnorm_fwd(res, g_pre, norm_w, eps, group_first)
    return out


def hc_pre_mix_rmsnorm_accum(
    res: torch.Tensor, g_pre: torch.Tensor, norm_w: torch.Tensor, eps: float, group_first: bool = False
) -> tuple[torch.Tensor, torch.Tensor]:
    return _HcPreMixRmsNormAccumFn.apply(res, g_pre, norm_w, eps, group_first)


def hc_post_res_mix(
    res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor, group_first: bool = False
) -> torch.Tensor:
    return torch.ops.tphc.hc_post_res_mix_fwd(res, sub, g_res, g_post, group_first)


def hc_post_res_mix_inv(
    res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor,
    group_first: bool = False, next_eps: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.tphc.hc_post_res_mix_inv_fwd(res, sub, g_res, g_post, group_first, next_eps)


def hc_post_res_mix_sparse_inv(
    res: torch.Tensor, sub: torch.Tensor, g_res: torch.Tensor, g_post: torch.Tensor,
    group_first: bool, next_eps: float, u0: int, u1: int, u2: int, u3: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.ops.tphc.hc_post_res_mix_sparse_inv_fwd(
        res, sub, g_res, g_post, group_first, next_eps, u0, u1, u2, u3
    )


def hc_norm_gate_proj(
    res: torch.Tensor, inv_rms: torch.Tensor, gate_w: torch.Tensor, ln_w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return _HcNormGateProjFn.apply(res, inv_rms, gate_w, ln_w)


def hc_norm_gate_proj_sparse(
    res: torch.Tensor, inv_rms: torch.Tensor, gate_pre_w: torch.Tensor, gate_pr_w: torch.Tensor,
    ln_w: torch.Tensor, u0: int, u1: int, u2: int, u3: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return _HcNormGateProjSparseFn.apply(res, inv_rms, gate_pre_w, gate_pr_w, ln_w, u0, u1, u2, u3)
