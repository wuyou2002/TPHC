"""Hopper-tuned Triton TensorCore fused epilogue kernels for TPHC backward.

Fuses:
  d_res_buf += gamma * res + g_pre^T @ du + d_raw_pre_u @ W_pre
              [+ sparse4(d_raw_pr_u @ W_pr, u0..u3)]

into ONE single pass over (res, d_res_buf), eliminating:
  - cuBLAS addmm_'s full read+write of d_res_buf (2 * T*N*H*2 bytes)
  - torch.mm(d_raw_pr_u, W_pr) temp allocation + write/read
  - add_sparse4_inplace_bf16v8_kernel read/write of 4 streams

100% CUDAGraph capturable and mathematically equivalent (fp32 accumulation).
"""
from typing import Optional

import torch
import triton
import triton.language as tl


@triton.jit
def _pre_mix_dres_add_gamma_addmm_fused_kernel(
    d_res_ptr,
    res_ptr,
    g_pre_ptr,
    du_ptr,
    gamma_ptr,
    a_pre_ptr,
    w_pre_ptr,
    a_pr_ptr,
    w_pr_ptr,
    T,
    H,
    u0,
    u1,
    u2,
    u3,
    N: tl.constexpr,
    K_PRE: tl.constexpr,
    HAS_SPARSE_PR: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(H, BN)

    # Stream index innermost: consecutive CTAs share (pid_m, pid_n) across all N
    # streams -> high L2 hit rate on du (4*BM*BN) and a_pre (BM*K_PRE).
    n = pid % N
    rem = pid // N
    pid_n = rem % num_n
    pid_m = rem // num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < T
    n_mask = offs_n < H
    mn_mask = m_mask[:, None] & n_mask[None, :]
    stride_t = N * H
    nh_offs = n * H + offs_n

    gam = tl.load(gamma_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)

    # 1. TensorCore GEMM: a_pre[offs_m, :] @ w_pre[:, n*H + offs_n]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    if K_PRE == BK:
        offs_k = tl.arange(0, BK)
        a_tile = tl.load(
            a_pre_ptr + offs_m[:, None] * K_PRE + offs_k[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        b_tile = tl.load(
            w_pre_ptr + offs_k[:, None] * stride_t + nh_offs[None, :],
            mask=n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a_tile, b_tile, acc)
    else:
        for k0 in tl.static_range(0, K_PRE, BK):
            offs_k = k0 + tl.arange(0, BK)
            k_mask = offs_k < K_PRE
            a_tile = tl.load(
                a_pre_ptr + offs_m[:, None] * K_PRE + offs_k[None, :],
                mask=m_mask[:, None] & k_mask[None, :],
                other=0.0,
            )
            b_tile = tl.load(
                w_pre_ptr + offs_k[:, None] * stride_t + nh_offs[None, :],
                mask=k_mask[:, None] & n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a_tile, b_tile, acc)

    # 2. Optional sparse4 TensorCore GEMM (CTA-uniform branch on stream n)
    if HAS_SPARSE_PR:
        j = -1
        if n == u0:
            j = 0
        elif n == u1:
            j = 1
        elif n == u2:
            j = 2
        elif n == u3:
            j = 3
        if j >= 0:
            offs_kpr = tl.arange(0, 32)
            a_pr = tl.load(
                a_pr_ptr + offs_m[:, None] * 32 + offs_kpr[None, :],
                mask=m_mask[:, None],
                other=0.0,
            )
            b_pr = tl.load(
                w_pr_ptr + offs_kpr[:, None] * (4 * H) + (j * H + offs_n)[None, :],
                mask=n_mask[None, :],
                other=0.0,
            )
            acc = tl.dot(a_pr, b_pr, acc)

    # 3. Stream g_pre^T @ du one group at a time (zero register pressure)
    du_base = offs_m[:, None] * H + offs_n[None, :]
    gp_base = offs_m * (4 * N) + n
    gp0 = tl.load(g_pre_ptr + gp_base + 0 * N, mask=m_mask, other=0.0).to(tl.float32)
    acc += gp0[:, None] * tl.load(du_ptr + 0 * T * H + du_base, mask=mn_mask, other=0.0).to(tl.float32)
    gp1 = tl.load(g_pre_ptr + gp_base + 1 * N, mask=m_mask, other=0.0).to(tl.float32)
    acc += gp1[:, None] * tl.load(du_ptr + 1 * T * H + du_base, mask=mn_mask, other=0.0).to(tl.float32)
    gp2 = tl.load(g_pre_ptr + gp_base + 2 * N, mask=m_mask, other=0.0).to(tl.float32)
    acc += gp2[:, None] * tl.load(du_ptr + 2 * T * H + du_base, mask=mn_mask, other=0.0).to(tl.float32)
    gp3 = tl.load(g_pre_ptr + gp_base + 3 * N, mask=m_mask, other=0.0).to(tl.float32)
    acc += gp3[:, None] * tl.load(du_ptr + 3 * T * H + du_base, mask=mn_mask, other=0.0).to(tl.float32)

    # 4. Single-pass epilogue: read res + read d_res_buf -> store updated d_res_buf
    res_offs = offs_m[:, None] * stride_t + nh_offs[None, :]
    acc += gam[:, None] * tl.load(res_ptr + res_offs, mask=mn_mask, other=0.0).to(tl.float32)
    acc += tl.load(d_res_ptr + res_offs, mask=mn_mask, other=0.0).to(tl.float32)
    tl.store(d_res_ptr + res_offs, acc.to(tl.bfloat16), mask=mn_mask)




@triton.jit
def _pre_mix_dres_add_gamma_addmm_fused_unmasked_kernel(
    d_res_ptr,
    res_ptr,
    g_pre_ptr,
    du_ptr,
    gamma_ptr,
    a_pre_ptr,
    w_pre_ptr,
    a_pr_ptr,
    w_pr_ptr,
    T,
    H,
    u0,
    u1,
    u2,
    u3,
    N: tl.constexpr,
    K_PRE: tl.constexpr,
    HAS_SPARSE_PR: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    EVICT_RES: tl.constexpr,
):
    """Unmasked Hopper single-warpgroup WGMMA fast path (T % BM == 0, H % BN == 0, K_PRE in {32, 64})."""
    pid = tl.program_id(0)
    num_n = H // BN

    # Stream index innermost: consecutive CTAs share (pid_m, pid_n) across all N
    # streams -> high L2 hit rate on du (4*BM*BN) and a_pre (BM*K_PRE).
    n = pid % N
    rem = pid // N
    pid_n = rem % num_n
    pid_m = rem // num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    stride_t = N * H
    nh_offs = n * H + offs_n

    gam = tl.load(gamma_ptr + offs_m).to(tl.float32)

    # 1. Single-step unmasked Hopper WGMMA: a_pre[offs_m, :] @ w_pre[:, n*H + offs_n]
    offs_k = tl.arange(0, K_PRE)
    a_tile = tl.load(a_pre_ptr + offs_m[:, None] * K_PRE + offs_k[None, :])
    b_tile = tl.load(w_pre_ptr + offs_k[:, None] * stride_t + nh_offs[None, :])
    acc = tl.dot(a_tile, b_tile)

    # 2. Optional sparse4 TensorCore GEMM (CTA-uniform branch on stream n)
    if HAS_SPARSE_PR:
        j = -1
        if n == u0:
            j = 0
        elif n == u1:
            j = 1
        elif n == u2:
            j = 2
        elif n == u3:
            j = 3
        if j >= 0:
            offs_kpr = tl.arange(0, 32)
            a_pr = tl.load(a_pr_ptr + offs_m[:, None] * 32 + offs_kpr[None, :])
            b_pr = tl.load(w_pr_ptr + offs_kpr[:, None] * (4 * H) + (j * H + offs_n)[None, :])
            acc = tl.dot(a_pr, b_pr, acc)

    # 3. Stream g_pre^T @ du one group at a time (L2-hot across all N streams)
    du_base = offs_m[:, None] * H + offs_n[None, :]
    gp_base = offs_m * (4 * N) + n
    gp0 = tl.load(g_pre_ptr + gp_base + 0 * N).to(tl.float32)
    acc += gp0[:, None] * tl.load(du_ptr + 0 * T * H + du_base).to(tl.float32)
    gp1 = tl.load(g_pre_ptr + gp_base + 1 * N).to(tl.float32)
    acc += gp1[:, None] * tl.load(du_ptr + 1 * T * H + du_base).to(tl.float32)
    gp2 = tl.load(g_pre_ptr + gp_base + 2 * N).to(tl.float32)
    acc += gp2[:, None] * tl.load(du_ptr + 2 * T * H + du_base).to(tl.float32)
    gp3 = tl.load(g_pre_ptr + gp_base + 3 * N).to(tl.float32)
    acc += gp3[:, None] * tl.load(du_ptr + 3 * T * H + du_base).to(tl.float32)

    # 4. Single-pass epilogue: read res + read d_res_buf -> store updated d_res_buf
    res_offs = offs_m[:, None] * stride_t + nh_offs[None, :]
    if EVICT_RES:
        acc += gam[:, None] * tl.load(res_ptr + res_offs, eviction_policy="evict_first").to(tl.float32)
        acc += tl.load(d_res_ptr + res_offs, eviction_policy="evict_first").to(tl.float32)
        tl.store(d_res_ptr + res_offs, acc.to(tl.bfloat16), eviction_policy="evict_first")
    else:
        acc += gam[:, None] * tl.load(res_ptr + res_offs).to(tl.float32)
        acc += tl.load(d_res_ptr + res_offs).to(tl.float32)
        tl.store(d_res_ptr + res_offs, acc.to(tl.bfloat16))


def pre_mix_dres_add_gamma_addmm_fused_inplace(
    d_res_buf: torch.Tensor,
    res: torch.Tensor,
    g_pre: torch.Tensor,
    du: torch.Tensor,
    gamma: torch.Tensor,
    d_raw_pre_u: torch.Tensor,
    W_pre: torch.Tensor,
    d_raw_pr_u: Optional[torch.Tensor] = None,
    W_pr: Optional[torch.Tensor] = None,
    u0: int = 0,
    u1: int = 1,
    u2: int = 2,
    u3: int = 3,
) -> None:
    """In-place fused TensorCore update of d_res_buf for TPHC4 (dense) and TPHC8/16 (sparse)."""
    b, s, N, H = res.shape
    T = b * s
    K_PRE = d_raw_pre_u.shape[1]
    has_sparse = d_raw_pr_u is not None and W_pr is not None

    if (
        d_res_buf.dtype == torch.bfloat16
        and res.dtype == torch.bfloat16
        and d_res_buf.is_contiguous()
        and res.is_contiguous()
        and g_pre.is_contiguous()
        and du.is_contiguous()
        and gamma.is_contiguous()
        and (H % 64 == 0)
        and N in (4, 8, 16)
        and K_PRE in (32, 48, 64)
        and ((not has_sparse) or d_raw_pr_u.shape[1] == 32)
    ):
        a_pre = d_raw_pre_u if d_raw_pre_u.is_contiguous() else d_raw_pre_u.contiguous()
        w_pre = W_pre if W_pre.is_contiguous() else W_pre.contiguous()
        if has_sparse:
            a_pr = d_raw_pr_u if d_raw_pr_u.is_contiguous() else d_raw_pr_u.contiguous()
            w_pr = W_pr if W_pr.is_contiguous() else W_pr.contiguous()
        else:
            a_pr = a_pre
            w_pr = w_pre

        if N == 4:
            BM, BN, BK, nw, ns = 16, 128, 16, 2, 1
        elif N == 8:
            BM, BN, BK, nw, ns = 64, 64, 32, 4, 1
        else:
            BM, BN, BK, nw, ns = 64, 64, 64, 4, (2 if T <= 4096 else 1)

        grid = (triton.cdiv(T, BM) * triton.cdiv(H, BN) * N,)
        if N in (8, 16) and K_PRE == BK and (T % BM == 0) and (H % BN == 0):
            evict_res = (N == 16 and T <= 4096)
            _pre_mix_dres_add_gamma_addmm_fused_unmasked_kernel[grid](
                d_res_buf,
                res,
                g_pre,
                du,
                gamma,
                a_pre,
                w_pre,
                a_pr,
                w_pr,
                T,
                H,
                u0,
                u1,
                u2,
                u3,
                N=N,
                K_PRE=K_PRE,
                HAS_SPARSE_PR=has_sparse,
                BM=BM,
                BN=BN,
                EVICT_RES=evict_res,
                num_warps=nw,
                num_stages=ns,
            )
            return

        _pre_mix_dres_add_gamma_addmm_fused_kernel[grid](
            d_res_buf,
            res,
            g_pre,
            du,
            gamma,
            a_pre,
            w_pre,
            a_pr,
            w_pr,
            T,
            H,
            u0,
            u1,
            u2,
            u3,
            N=N,
            K_PRE=K_PRE,
            HAS_SPARSE_PR=has_sparse,
            BM=BM,
            BN=BN,
            BK=BK,
            num_warps=nw,
            num_stages=ns,
        )
        return

    # Exact generic fallback (fp32 / non-standard shapes)
    du_t = du.transpose(0, 1).contiguous().float()
    gp_t = g_pre.reshape(T, 4, N).float()
    d_pre = torch.bmm(gp_t.transpose(1, 2), du_t).view(b, s, N, H)
    upd = d_res_buf.float() + gamma.view(b, s, 1, 1) * res.float() + d_pre
    d_res_buf.copy_(upd.to(d_res_buf.dtype))
    d_res_buf.view(T, N * H).addmm_(d_raw_pre_u.contiguous(), W_pre.contiguous())
    if has_sparse:
        d_pr = torch.mm(d_raw_pr_u.contiguous(), W_pr.contiguous()).view(b, s, 4, H)
        for j, u in enumerate((u0, u1, u2, u3)):
            d_res_buf[:, :, u, :].add_(d_pr[:, :, j, :])


@triton.jit
def _add_gamma_res_addmm_n4_kernel(
    out_ptr,
    d_res_in_ptr,
    res_ptr,
    gamma_ptr,
    a_ptr,
    w_ptr,
    T,
    H,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    num_n = tl.cdiv(H, BN)
    n = pid % 4
    rem = pid // 4
    pid_n = rem % num_n
    pid_m = rem // num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    m_mask = offs_m < T
    n_mask = offs_n < H
    mn_mask = m_mask[:, None] & n_mask[None, :]
    stride_t = 4 * H
    nh_offs = n * H + offs_n

    gam = tl.load(gamma_ptr + offs_m, mask=m_mask, other=0.0).to(tl.float32)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        k_mask = offs_k < K
        a_tile = tl.load(
            a_ptr + offs_m[:, None] * K + offs_k[None, :],
            mask=m_mask[:, None] & k_mask[None, :],
            other=0.0,
        )
        b_tile = tl.load(
            w_ptr + offs_k[:, None] * stride_t + nh_offs[None, :],
            mask=k_mask[:, None] & n_mask[None, :],
            other=0.0,
        )
        acc = tl.dot(a_tile, b_tile, acc)

    res_offs = offs_m[:, None] * stride_t + nh_offs[None, :]
    acc += gam[:, None] * tl.load(res_ptr + res_offs, mask=mn_mask, other=0.0).to(tl.float32)
    acc += tl.load(d_res_in_ptr + res_offs, mask=mn_mask, other=0.0).to(tl.float32)
    tl.store(out_ptr + res_offs, acc.to(tl.bfloat16), mask=mn_mask)




@triton.jit
def _add_gamma_res_addmm_n4_k48_unmasked_kernel(
    out_ptr,
    d_res_in_ptr,
    res_ptr,
    gamma_ptr,
    a_ptr,
    w_ptr,
    T,
    H,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    """Unmasked 2-step (32+16) TensorCore epilogue for TPHC4 K=48 (T % BM == 0, H % BN == 0)."""
    pid = tl.program_id(0)
    stride_t = 4 * H
    num_n = stride_t // BN
    pid_n = pid % num_n
    pid_m = pid // num_n

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    gam = tl.load(gamma_ptr + offs_m).to(tl.float32)

    k0 = tl.arange(0, 32)
    acc = tl.dot(
        tl.load(a_ptr + offs_m[:, None] * 48 + k0[None, :]),
        tl.load(w_ptr + k0[:, None] * stride_t + offs_n[None, :]),
    )
    k1 = 32 + tl.arange(0, 16)
    acc = tl.dot(
        tl.load(a_ptr + offs_m[:, None] * 48 + k1[None, :]),
        tl.load(w_ptr + k1[:, None] * stride_t + offs_n[None, :]),
        acc,
    )

    res_offs = offs_m[:, None] * stride_t + offs_n[None, :]
    acc += gam[:, None] * tl.load(res_ptr + res_offs).to(tl.float32)
    acc += tl.load(d_res_in_ptr + res_offs).to(tl.float32)
    tl.store(out_ptr + res_offs, acc.to(tl.bfloat16))


def add_gamma_res_addmm_n4_triton(
    out: torch.Tensor,
    d_res_in: torch.Tensor,
    res: torch.Tensor,
    gamma: torch.Tensor,
    d_raw_u: torch.Tensor,
    W_all: torch.Tensor,
) -> bool:
    """Single-pass TensorCore epilogue: out = d_res_in + gamma*res + d_raw_u @ W_all
    for N=4 (mHC4 K=24, TPHC4 K=48). Supports out is d_res_in (in-place).
    Returns True if Triton fast path ran, False if caller should fall back."""
    if res.ndim != 4 or res.size(2) != 4:
        return False
    b, s, _, H = res.shape
    T = b * s
    K = d_raw_u.size(1)
    if not (
        out.dtype == torch.bfloat16
        and d_res_in.dtype == torch.bfloat16
        and res.dtype == torch.bfloat16
        and out.is_contiguous()
        and d_res_in.is_contiguous()
        and res.is_contiguous()
        and gamma.is_contiguous()
        and (H % 64 == 0)
        and K in (24, 48)
    ):
        return False

    a_c = d_raw_u if d_raw_u.is_contiguous() else d_raw_u.contiguous()
    w_c = W_all if W_all.is_contiguous() else W_all.contiguous()
    BM, BN, BK = 32, 128, 16
    if K == 48 and (T % BM == 0) and ((4 * H) % BN == 0):
        grid = ((T // BM) * ((4 * H) // BN),)
        _add_gamma_res_addmm_n4_k48_unmasked_kernel[grid](
            out, d_res_in, res, gamma, a_c, w_c,
            T, H, BM=BM, BN=BN,
            num_warps=4, num_stages=1,
        )
        return True
    grid = (triton.cdiv(T, BM) * triton.cdiv(H, BN) * 4,)
    _add_gamma_res_addmm_n4_kernel[grid](
        out, d_res_in, res, gamma, a_c, w_c,
        T, H, K=K, BM=BM, BN=BN, BK=BK,
        num_warps=4, num_stages=1,
    )
    return True


# ============================================================================
# Hopper TMA WGMMA Prefill Kernels (1-GPU TPHC4 / TPHC8 / TPHC16)
# ============================================================================

try:
    from triton.tools.experimental_descriptor import create_2d_tma_descriptor as _create_2d_tma_desc
    _HAS_HOPPER_TMA = True
except Exception:
    _create_2d_tma_desc = None
    _HAS_HOPPER_TMA = False


@triton.jit
def _tma_grouped_gemm_kernel(
    a_desc,
    b_desc,
    c_desc,
    T,
    N_out,
    K_g,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, BM)
    num_n = tl.cdiv(N_out, BN)
    tiles_per_g = num_m * num_n
    g = pid // tiles_per_g
    rem = pid % tiles_per_g

    num_pid_in_group = GROUP_M * num_n
    group_id = rem // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((rem % num_pid_in_group) % group_size_m)
    pid_n = (rem % num_pid_in_group) // group_size_m

    off_m = g * T + pid_m * BM
    off_n = g * N_out + pid_n * BN
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K_g, BK):
        a = tl._experimental_descriptor_load(a_desc, [off_m, k0], [BM, BK], tl.bfloat16)
        b = tl._experimental_descriptor_load(b_desc, [off_n, k0], [BN, BK], tl.bfloat16)
        acc = tl.dot(a, b.T, acc)
    tl._experimental_descriptor_store(c_desc, acc.to(tl.bfloat16), [off_m, pid_n * BN])


@triton.jit
def _tma_grouped_gate_up_silu_kernel(
    a_desc,
    b_desc,
    c_desc,
    T,
    I_g,
    H,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, BM)
    num_n = tl.cdiv(I_g, BN)
    tiles_per_g = num_m * num_n
    g = pid // tiles_per_g
    rem = pid % tiles_per_g

    num_pid_in_group = GROUP_M * num_n
    group_id = rem // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((rem % num_pid_in_group) % group_size_m)
    pid_n = (rem % num_pid_in_group) // group_size_m

    off_m = g * T + pid_m * BM
    off_ng = g * (2 * I_g) + pid_n * BN
    off_nu = off_ng + I_g
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        a = tl._experimental_descriptor_load(a_desc, [off_m, k0], [BM, BK], tl.bfloat16)
        bg = tl._experimental_descriptor_load(b_desc, [off_ng, k0], [BN, BK], tl.bfloat16)
        acc_g = tl.dot(a, bg.T, acc_g)
        bu = tl._experimental_descriptor_load(b_desc, [off_nu, k0], [BN, BK], tl.bfloat16)
        acc_u = tl.dot(a, bu.T, acc_u)
    act = (acc_g * tl.sigmoid(acc_g)) * acc_u
    tl._experimental_descriptor_store(c_desc, act.to(tl.bfloat16), [off_m, pid_n * BN])


@triton.jit
def _qkv_split_rope_bhsd_kernel(
    proj_ptr,
    cos_ptr,
    sin_ptr,
    q_ptr,
    k_ptr,
    v_ptr,
    s,
    N_Q: tl.constexpr,
    N_KV: tl.constexpr,
    HD: tl.constexpr,
    BS: tl.constexpr,
):
    gb = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    HALF: tl.constexpr = HD // 2
    TOT_H: tl.constexpr = (N_Q + 2 * N_KV) * HD

    offs_s = pid_s * BS + tl.arange(0, BS).to(tl.int64)
    offs_h = tl.arange(0, HALF).to(tl.int64)
    s_mask = offs_s < s

    c0 = tl.load(cos_ptr + offs_s[:, None] * HD + offs_h[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + offs_s[:, None] * HD + (HALF + offs_h)[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
    sn0 = tl.load(sin_ptr + offs_s[:, None] * HD + offs_h[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
    sn1 = tl.load(sin_ptr + offs_s[:, None] * HD + (HALF + offs_h)[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)

    proj_base = proj_ptr + gb * s * TOT_H + offs_s[:, None] * TOT_H

    for h in tl.static_range(N_Q):
        p_off = h * HD
        x0 = tl.load(proj_base + p_off + offs_h[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(proj_base + p_off + (HALF + offs_h)[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
        q_base = q_ptr + (gb * N_Q + h) * s * HD + offs_s[:, None] * HD
        tl.store(q_base + offs_h[None, :], (x0 * c0 - x1 * sn0).to(tl.bfloat16), mask=s_mask[:, None])
        tl.store(q_base + (HALF + offs_h)[None, :], (x1 * c1 + x0 * sn1).to(tl.bfloat16), mask=s_mask[:, None])

    for h in tl.static_range(N_KV):
        p_off = (N_Q + h) * HD
        x0 = tl.load(proj_base + p_off + offs_h[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
        x1 = tl.load(proj_base + p_off + (HALF + offs_h)[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
        k_base = k_ptr + (gb * N_KV + h) * s * HD + offs_s[:, None] * HD
        tl.store(k_base + offs_h[None, :], (x0 * c0 - x1 * sn0).to(tl.bfloat16), mask=s_mask[:, None])
        tl.store(k_base + (HALF + offs_h)[None, :], (x1 * c1 + x0 * sn1).to(tl.bfloat16), mask=s_mask[:, None])

    for h in tl.static_range(N_KV):
        p_off = (N_Q + N_KV + h) * HD
        x0 = tl.load(proj_base + p_off + offs_h[None, :], mask=s_mask[:, None], other=0.0)
        x1 = tl.load(proj_base + p_off + (HALF + offs_h)[None, :], mask=s_mask[:, None], other=0.0)
        v_base = v_ptr + (gb * N_KV + h) * s * HD + offs_s[:, None] * HD
        tl.store(v_base + offs_h[None, :], x0, mask=s_mask[:, None])
        tl.store(v_base + (HALF + offs_h)[None, :], x1, mask=s_mask[:, None])


def tma_grouped_gate_up_silu(x: torch.Tensor, w_gate_up: torch.Tensor) -> torch.Tensor:
    """Hopper TMA WGMMA fused Grouped GateUp + SiLU-GLU:
    x: [G, T, H], w_gate_up: [G, 2*I_g, H] -> [G, T, I_g]."""
    G, T, H = x.shape
    I_g = w_gate_up.shape[1] // 2
    if (
        _HAS_HOPPER_TMA
        and x.dtype == torch.bfloat16
        and w_gate_up.dtype == torch.bfloat16
        and x.is_contiguous()
        and w_gate_up.is_contiguous()
        and T >= 128
        and (T % 128 == 0)
        and (I_g % 128 == 0)
        and (H % 64 == 0)
    ):
        BM, BN, BK = 128, 128, 64
        out = torch.empty((G, T, I_g), dtype=x.dtype, device=x.device)
        da = _create_2d_tma_desc(x.data_ptr(), G * T, H, BM, BK, 2)
        db = _create_2d_tma_desc(w_gate_up.data_ptr(), G * 2 * I_g, H, BN, BK, 2)
        dc = _create_2d_tma_desc(out.data_ptr(), G * T, I_g, BM, BN, 2)
        grid = (G * (T // BM) * (I_g // BN),)
        _tma_grouped_gate_up_silu_kernel[grid](
            da, db, dc, T, I_g, H,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
            num_warps=8, num_stages=4,
        )
        return out
    gate, up = torch.bmm(x, w_gate_up.transpose(1, 2)).chunk(2, dim=-1)
    return torch.nn.functional.silu(gate) * up


def tma_grouped_gemm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Hopper TMA WGMMA Grouped GEMM (BM=128, BN=256, w=8, st=4; 787 TFLOPS on H800):
    x: [G, T, K_g], w: [G, N_out, K_g] -> [G, T, N_out].
    Used on large K_g>=2048 & N_out>=1536 shapes (8B QKV & 8B Down); falls back to bmm otherwise."""
    G, T, K_g = x.shape
    N_out = w.shape[1]
    if (
        _HAS_HOPPER_TMA
        and x.dtype == torch.bfloat16
        and w.dtype == torch.bfloat16
        and x.is_contiguous()
        and w.is_contiguous()
        and K_g >= 2048
        and N_out >= 1536
        and T >= 128
        and (T % 128 == 0)
        and (N_out % 256 == 0)
        and (K_g % 64 == 0)
    ):
        BM, BN, BK = 128, 256, 64
        out = torch.empty((G, T, N_out), dtype=x.dtype, device=x.device)
        da = _create_2d_tma_desc(x.data_ptr(), G * T, K_g, BM, BK, 2)
        db = _create_2d_tma_desc(w.data_ptr(), G * N_out, K_g, BN, BK, 2)
        dc = _create_2d_tma_desc(out.data_ptr(), G * T, N_out, BM, BN, 2)
        grid = (G * (T // BM) * (N_out // BN),)
        _tma_grouped_gemm_kernel[grid](
            da, db, dc, T, N_out, K_g,
            BM=BM, BN=BN, BK=BK, GROUP_M=8,
            num_warps=8, num_stages=4,
        )
        return out
    return torch.bmm(x, w.transpose(1, 2))


def qkv_split_rope_bhsd(
    proj: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    b: int,
    s: int,
    n_q: int,
    n_kv: int,
    head_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Coalesced single-pass QKV split + RoPE -> contiguous (G*b, n_heads, s, head_dim) for SDPA."""
    G = proj.shape[0]
    gb = G * b
    if (
        proj.dtype == torch.bfloat16
        and proj.is_contiguous()
        and head_dim in (64, 128)
        and cos.shape[-1] == head_dim
        and cos.shape[0] == 1
    ):
        cos_c = cos if cos.is_contiguous() else cos.contiguous()
        sin_c = sin if sin.is_contiguous() else sin.contiguous()
        q = torch.empty((gb, n_q, s, head_dim), dtype=proj.dtype, device=proj.device)
        k = torch.empty((gb, n_kv, s, head_dim), dtype=proj.dtype, device=proj.device)
        v = torch.empty((gb, n_kv, s, head_dim), dtype=proj.dtype, device=proj.device)
        BS = 16
        grid = (gb, triton.cdiv(s, BS))
        _qkv_split_rope_bhsd_kernel[grid](
            proj, cos_c, sin_c, q, k, v, s,
            N_Q=n_q, N_KV=n_kv, HD=head_dim, BS=BS,
            num_warps=4,
        )
        return q, k, v

    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    q_sz, kv_sz = n_q * head_dim, n_kv * head_dim
    q, k, v = proj.split([q_sz, kv_sz, kv_sz], dim=-1)
    q = q.reshape(gb, s, n_q, head_dim).transpose(1, 2)
    k = k.reshape(gb, s, n_kv, head_dim).transpose(1, 2)
    v = v.reshape(gb, s, n_kv, head_dim).transpose(1, 2)
    q, k = apply_rotary_pos_emb(q, k, cos, sin)
    return q, k, v


# ============================================================================
# Train-mode Hopper TMA GateUp+SiLU (no recompute) & Coalesced QKV+RoPE Bwd
# ============================================================================

@triton.jit
def _tma_grouped_gate_up_silu_train_kernel(
    a_desc,
    b_desc,
    act_desc,
    gate_desc,
    up_desc,
    T,
    I_g,
    H,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(T, BM)
    num_n = tl.cdiv(I_g, BN)
    tiles_per_g = num_m * num_n
    g = pid // tiles_per_g
    rem = pid % tiles_per_g

    num_pid_in_group = GROUP_M * num_n
    group_id = rem // num_pid_in_group
    first_pid_m = group_id * GROUP_M
    group_size_m = min(num_m - first_pid_m, GROUP_M)
    pid_m = first_pid_m + ((rem % num_pid_in_group) % group_size_m)
    pid_n = (rem % num_pid_in_group) // group_size_m

    off_m = g * T + pid_m * BM
    off_ng = g * (2 * I_g) + pid_n * BN
    off_nu = off_ng + I_g
    acc_g = tl.zeros((BM, BN), dtype=tl.float32)
    acc_u = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, H, BK):
        a = tl._experimental_descriptor_load(a_desc, [off_m, k0], [BM, BK], tl.bfloat16)
        bg = tl._experimental_descriptor_load(b_desc, [off_ng, k0], [BN, BK], tl.bfloat16)
        acc_g = tl.dot(a, bg.T, acc_g)
        bu = tl._experimental_descriptor_load(b_desc, [off_nu, k0], [BN, BK], tl.bfloat16)
        acc_u = tl.dot(a, bu.T, acc_u)
    g_bf = acc_g.to(tl.bfloat16)
    u_bf = acc_u.to(tl.bfloat16)
    act_bf = ((acc_g * tl.sigmoid(acc_g)) * acc_u).to(tl.bfloat16)
    tl._experimental_descriptor_store(gate_desc, g_bf, [off_m, pid_n * BN])
    tl._experimental_descriptor_store(up_desc, u_bf, [off_m, pid_n * BN])
    tl._experimental_descriptor_store(act_desc, act_bf, [off_m, pid_n * BN])


@triton.jit
def _grouped_silu_mul_bwd_kernel(
    d_act_ptr,
    gate_ptr,
    up_ptr,
    d_gu_ptr,
    T,
    I_g,
    BLOCK: tl.constexpr,
):
    # Grid: (G * T, cdiv(I_g, BLOCK))
    row = tl.program_id(0).to(tl.int64)
    pid_c = tl.program_id(1).to(tl.int64)
    offs = pid_c * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offs < I_g

    in_off = row * I_g + offs
    da = tl.load(d_act_ptr + in_off, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(gate_ptr + in_off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(up_ptr + in_off, mask=mask, other=0.0).to(tl.float32)

    sig = tl.sigmoid(g)
    silu_g = g * sig
    du = da * silu_g
    dg = da * u * (sig + silu_g * (1.0 - sig))

    out_row = row * (2 * I_g)
    tl.store(d_gu_ptr + out_row + offs, dg.to(tl.bfloat16), mask=mask)
    tl.store(d_gu_ptr + out_row + I_g + offs, du.to(tl.bfloat16), mask=mask)


@triton.jit
def _qkv_split_rope_bhsd_bwd_kernel(
    dq_ptr,
    dk_ptr,
    dv_ptr,
    cos_ptr,
    sin_ptr,
    dproj_ptr,
    s,
    N_Q: tl.constexpr,
    N_KV: tl.constexpr,
    HD: tl.constexpr,
    BS: tl.constexpr,
):
    gb = tl.program_id(0).to(tl.int64)
    pid_s = tl.program_id(1).to(tl.int64)
    HALF: tl.constexpr = HD // 2
    TOT_H: tl.constexpr = (N_Q + 2 * N_KV) * HD

    offs_s = pid_s * BS + tl.arange(0, BS).to(tl.int64)
    offs_h = tl.arange(0, HALF).to(tl.int64)
    s_mask = offs_s < s

    c0 = tl.load(cos_ptr + offs_s[:, None] * HD + offs_h[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
    c1 = tl.load(cos_ptr + offs_s[:, None] * HD + (HALF + offs_h)[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
    sn0 = tl.load(sin_ptr + offs_s[:, None] * HD + offs_h[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
    sn1 = tl.load(sin_ptr + offs_s[:, None] * HD + (HALF + offs_h)[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)

    dproj_base = dproj_ptr + gb * s * TOT_H + offs_s[:, None] * TOT_H

    for h in tl.static_range(N_Q):
        q_base = dq_ptr + (gb * N_Q + h) * s * HD + offs_s[:, None] * HD
        do0 = tl.load(q_base + offs_h[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
        do1 = tl.load(q_base + (HALF + offs_h)[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
        p_off = h * HD
        tl.store(dproj_base + p_off + offs_h[None, :], (do0 * c0 + do1 * sn1).to(tl.bfloat16), mask=s_mask[:, None])
        tl.store(dproj_base + p_off + (HALF + offs_h)[None, :], (do1 * c1 - do0 * sn0).to(tl.bfloat16), mask=s_mask[:, None])

    for h in tl.static_range(N_KV):
        k_base = dk_ptr + (gb * N_KV + h) * s * HD + offs_s[:, None] * HD
        do0 = tl.load(k_base + offs_h[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
        do1 = tl.load(k_base + (HALF + offs_h)[None, :], mask=s_mask[:, None], other=0.0).to(tl.float32)
        p_off = (N_Q + h) * HD
        tl.store(dproj_base + p_off + offs_h[None, :], (do0 * c0 + do1 * sn1).to(tl.bfloat16), mask=s_mask[:, None])
        tl.store(dproj_base + p_off + (HALF + offs_h)[None, :], (do1 * c1 - do0 * sn0).to(tl.bfloat16), mask=s_mask[:, None])

    for h in tl.static_range(N_KV):
        v_base = dv_ptr + (gb * N_KV + h) * s * HD + offs_s[:, None] * HD
        v0 = tl.load(v_base + offs_h[None, :], mask=s_mask[:, None], other=0.0)
        v1 = tl.load(v_base + (HALF + offs_h)[None, :], mask=s_mask[:, None], other=0.0)
        p_off = (N_Q + N_KV + h) * HD
        tl.store(dproj_base + p_off + offs_h[None, :], v0, mask=s_mask[:, None])
        tl.store(dproj_base + p_off + (HALF + offs_h)[None, :], v1, mask=s_mask[:, None])


class _TmaGroupedGateUpSiluTrainFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor, w_gate_up: torch.Tensor) -> torch.Tensor:
        G, T, H = x.shape
        I_g = w_gate_up.shape[1] // 2
        x_c = x if x.is_contiguous() else x.contiguous()
        w_c = w_gate_up if w_gate_up.is_contiguous() else w_gate_up.contiguous()
        if (
            _HAS_HOPPER_TMA
            and x_c.dtype == torch.bfloat16
            and w_c.dtype == torch.bfloat16
            and T >= 128
            and (T % 128 == 0)
            and (I_g % 128 == 0)
            and (H % 64 == 0)
        ):
            BM, BN, BK = 128, 128, 64
            act = torch.empty((G, T, I_g), dtype=x_c.dtype, device=x_c.device)
            gate = torch.empty((G, T, I_g), dtype=x_c.dtype, device=x_c.device)
            up = torch.empty((G, T, I_g), dtype=x_c.dtype, device=x_c.device)
            da = _create_2d_tma_desc(x_c.data_ptr(), G * T, H, BM, BK, 2)
            db = _create_2d_tma_desc(w_c.data_ptr(), G * 2 * I_g, H, BN, BK, 2)
            d_act = _create_2d_tma_desc(act.data_ptr(), G * T, I_g, BM, BN, 2)
            d_g = _create_2d_tma_desc(gate.data_ptr(), G * T, I_g, BM, BN, 2)
            d_u = _create_2d_tma_desc(up.data_ptr(), G * T, I_g, BM, BN, 2)
            grid = (G * (T // BM) * (I_g // BN),)
            _tma_grouped_gate_up_silu_train_kernel[grid](
                da, db, d_act, d_g, d_u, T, I_g, H,
                BM=BM, BN=BN, BK=BK, GROUP_M=8,
                num_warps=8, num_stages=4,
            )
        else:
            gu = torch.bmm(x_c, w_c.transpose(1, 2))
            gate, up = gu.chunk(2, dim=-1)
            gate = gate.contiguous()
            up = up.contiguous()
            act = torch.nn.functional.silu(gate) * up
        ctx.save_for_backward(x_c, w_c, gate, up)
        return act

    @staticmethod
    def backward(ctx, d_act: torch.Tensor):
        x_c, w_c, gate, up = ctx.saved_tensors
        G, T, I_g = gate.shape
        da_c = d_act if d_act.is_contiguous() else d_act.contiguous()
        if da_c.dtype == torch.bfloat16:
            d_gu = torch.empty((G, T, 2 * I_g), dtype=da_c.dtype, device=da_c.device)
            if I_g >= 1024:
                BLOCK = 2048
                nw_silu = 8
            else:
                BLOCK = 256
                nw_silu = 4
            grid = (G * T, triton.cdiv(I_g, BLOCK))
            _grouped_silu_mul_bwd_kernel[grid](
                da_c, gate, up, d_gu, T, I_g, BLOCK=BLOCK, num_warps=nw_silu
            )
        else:
            sig = torch.sigmoid(gate.float())
            silu_g = gate.float() * sig
            du = (da_c.float() * silu_g).to(da_c.dtype)
            dg = (da_c.float() * up.float() * (sig + silu_g * (1.0 - sig))).to(da_c.dtype)
            d_gu = torch.cat([dg, du], dim=-1)

        d_x = torch.bmm(d_gu, w_c)
        d_w = torch.bmm(d_gu.transpose(1, 2), x_c)
        return d_x, d_w


class _QkvSplitRopeBhsdFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, proj: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, b: int, s: int, n_q: int, n_kv: int, head_dim: int):
        proj_c = proj if proj.is_contiguous() else proj.contiguous()
        cos_c = cos if cos.is_contiguous() else cos.contiguous()
        sin_c = sin if sin.is_contiguous() else sin.contiguous()
        q, k, v = qkv_split_rope_bhsd(proj_c, cos_c, sin_c, b, s, n_q, n_kv, head_dim)
        ctx.meta = (proj_c.shape[0], b, s, n_q, n_kv, head_dim)
        ctx.save_for_backward(cos_c, sin_c)
        return q, k, v

    @staticmethod
    def backward(ctx, dq: torch.Tensor, dk: torch.Tensor, dv: torch.Tensor):
        G, b, s, n_q, n_kv, head_dim = ctx.meta
        cos_c, sin_c = ctx.saved_tensors
        gb = G * b
        dq_c = dq if dq.is_contiguous() else dq.contiguous()
        dk_c = dk if dk.is_contiguous() else dk.contiguous()
        dv_c = dv if dv.is_contiguous() else dv.contiguous()
        tot_h = (n_q + 2 * n_kv) * head_dim

        if dq_c.dtype == torch.bfloat16 and head_dim in (64, 128) and cos_c.shape[0] == 1:
            d_proj = torch.empty((G, b * s, tot_h), dtype=dq_c.dtype, device=dq_c.device)
            BS = 16
            grid = (gb, triton.cdiv(s, BS))
            _qkv_split_rope_bhsd_bwd_kernel[grid](
                dq_c, dk_c, dv_c, cos_c, sin_c, d_proj, s,
                N_Q=n_q, N_KV=n_kv, HD=head_dim, BS=BS,
                num_warps=4,
            )
            return d_proj, None, None, None, None, None, None, None

        # Exact generic fallback (fp32)
        half = head_dim // 2
        c0 = cos_c[:, :, :half].unsqueeze(1).float()
        c1 = cos_c[:, :, half:].unsqueeze(1).float()
        s0 = sin_c[:, :, :half].unsqueeze(1).float()
        s1 = sin_c[:, :, half:].unsqueeze(1).float()
        dq0, dq1 = dq_c[..., :half].float(), dq_c[..., half:].float()
        dk0, dk1 = dk_c[..., :half].float(), dk_c[..., half:].float()
        dxq = torch.cat([dq0 * c0 + dq1 * s1, dq1 * c1 - dq0 * s0], dim=-1).to(dq_c.dtype)
        dxk = torch.cat([dk0 * c0 + dk1 * s1, dk1 * c1 - dk0 * s0], dim=-1).to(dk_c.dtype)
        dxq = dxq.transpose(1, 2).reshape(G, b * s, n_q * head_dim)
        dxk = dxk.transpose(1, 2).reshape(G, b * s, n_kv * head_dim)
        dxv = dv_c.transpose(1, 2).reshape(G, b * s, n_kv * head_dim)
        d_proj = torch.cat([dxq, dxk, dxv], dim=-1)
        return d_proj, None, None, None, None, None, None, None


def tma_grouped_gate_up_silu_train(x: torch.Tensor, w_gate_up: torch.Tensor) -> torch.Tensor:
    return _TmaGroupedGateUpSiluTrainFn.apply(x, w_gate_up)


def qkv_split_rope_bhsd_autograd(
    proj: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
    b: int, s: int, n_q: int, n_kv: int, head_dim: int,
):
    return _QkvSplitRopeBhsdFn.apply(proj, cos, sin, b, s, n_q, n_kv, head_dim)
