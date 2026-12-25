"""Two-microbatch compute-communication overlap engine for TP+SP training
(inspired by GHC Appendix H Table 11 / DualPipe).

Splits each batch (B, S) (B >= 2, B even) into two equal microbatches
mb0 = batch[:B//2] and mb1 = batch[B//2:] and executes a 2-stage fused
layer-by-layer ping-pong schedule across CUDA streams (compute_stream +
high-priority comm_stream + dedicated sp_sync_stream) in BOTH forward and
backward:

  Forward steady state per sublayer l (0 .. L-2):
    1. wait CommIn_l(0)  -> Backbone_l(0)          -> launch CommOut_l(0)   [overlaps CommIn_l(1)]
    2. wait CommIn_l(1)  -> Backbone_l(1)          -> launch CommOut_l(1)   [overlaps CommOut_l(0)]
    3. wait CommOut_l(0) -> Post_l + Pre_{l+1}(0)  -> launch CommIn_{l+1}(0)[overlaps CommOut_l(1)]
    4. wait CommOut_l(1) -> Post_l + Pre_{l+1}(1)  -> launch CommIn_{l+1}(1)[overlaps CommIn_{l+1}(0)]

  Backward steady state (exact mirror, l = L-1 .. 1):
    1. wait CommOut_l_bwd(0) -> Backbone_l_bwd(0)           -> launch CommIn_l_bwd(0)    [overlaps CommOut_l_bwd(1)]
    2. wait CommOut_l_bwd(1) -> Backbone_l_bwd(1)           -> launch CommIn_l_bwd(1)    [overlaps CommIn_l_bwd(0)]
    3. wait CommIn_l_bwd(0)  -> (Pre_l + Post_{l-1})_bwd(0) -> launch CommOut_{l-1}_bwd(0)[overlaps CommIn_l_bwd(1)]
    4. wait CommIn_l_bwd(1)  -> (Pre_l + Post_{l-1})_bwd(1) -> launch CommOut_{l-1}_bwd(1)[overlaps CommOut_{l-1}_bwd(0)]

Key engineering features:
  - Zero-SM Hardware Copy Engine 2D DMA collectives (models/p2p_dma_comm.py):
    eliminates NCCL SM contention AND eliminates pre/post permute().contiguous()
    copies around AllToAll, AllGather, and ReduceScatter on single-node NVLink.
    Automatically falls back to NCCL if P2P IPC is unavailable or disabled via
    TPHC_DISABLE_P2P_DMA=1.
  - Fused QKV and Gate/Up projections for mhc-llama and vanilla llama (single
    GEMM per QKV and single GEMM per Gate/Up, matching tphc-llama).
  - Bucketed async SP replicated-parameter gradient AllReduce overlapped with
    backward compute across 4 layer buckets (hiding 75-95% of 52-209 MiB SP
    grad sync latency).
  - Full support for dense TPHC4 (N=G=U=4), sparse TPHC8/TPHC16 (N in {8,16},
    G=U=4), mHC4 (N=4), and vanilla Llama.
  - Fuses Post_l + Pre_{l+1} into ONE compiled stage (~6 shared graphs total),
    pre-allocated CUDA events, aggressive _free_output_storage() memory release,
    and mathematically exact (0.00 algorithmic approximation).
"""
from typing import Callable, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import repeat_kv, use_gqa_in_sdpa
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from .modeling_llama_tphc import (
    _a2a_group_to_seq,
    _a2a_seq_to_group,
    _raw_all_gather_seq,
)
from .modeling_llama_mhc import _raw_reduce_scatter_seq
from .p2p_dma_comm import can_use_p2p_dma, create_p2p_dma_comm
from .hc_triton_fused import add_gamma_res_addmm_n4_triton, pre_mix_dres_add_gamma_addmm_fused_inplace
from .sinkhorn_cuda import sinkhorn_knopps_cuda


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    in_dtype = x.dtype
    x_f = x.to(torch.float32)
    var = x_f.pow(2).mean(-1, keepdim=True)
    x_f = x_f * torch.rsqrt(var + eps)
    return weight * x_f.to(in_dtype)


def _gates_from_raw_tphc(
    raw: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    a_pre: torch.Tensor,
    a_post: torch.Tensor,
    a_res: torch.Tensor,
    G: int,
    N: int,
):
    bsz, s_loc, _ = raw.shape
    r_pre, r_post, r_res = raw.split([G * N, N * G, N * N], dim=-1)
    g_pre = F.sigmoid(a_pre * r_pre.view(bsz, s_loc, G, N) + b_pre)
    g_post = F.sigmoid(a_post * r_post.view(bsz, s_loc, N, G) + b_post)
    g_res = sinkhorn_knopps_cuda(a_res * r_res.view(bsz, s_loc, N, N) + b_res)
    return g_pre, g_post, g_res


def _gates_from_raw_tphc_sparse(
    raw_pre: torch.Tensor,
    raw_pr: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    a_pre: torch.Tensor,
    a_post: torch.Tensor,
    a_res: torch.Tensor,
    G: int,
    N: int,
    U: int,
):
    bsz, s_loc, _ = raw_pre.shape
    g_pre = F.sigmoid(a_pre * raw_pre.view(bsz, s_loc, G, N) + b_pre)
    r_post, r_res = raw_pr.split([U * G, U * U], dim=-1)
    g_post = F.sigmoid(a_post * r_post.view(bsz, s_loc, U, G) + b_post)
    g_res = sinkhorn_knopps_cuda(a_res * r_res.view(bsz, s_loc, U, U) + b_res)
    return g_pre, g_post, g_res


def _gates_from_raw_mhc(
    raw: torch.Tensor,
    b_pre: torch.Tensor,
    b_post: torch.Tensor,
    b_res: torch.Tensor,
    a_pre: torch.Tensor,
    a_post: torch.Tensor,
    a_res: torch.Tensor,
    N: int,
):
    bsz, s_loc, _ = raw.shape
    r_pre, r_post, r_res = raw.split([N, N, N * N], dim=-1)
    g_pre = F.sigmoid(a_pre * r_pre + b_pre).unsqueeze(2)
    g_post = 2.0 * F.sigmoid(a_post * r_post.view(bsz, s_loc, N, 1) + b_post)
    g_res = sinkhorn_knopps_cuda(a_res * r_res.view(bsz, s_loc, N, N) + b_res)
    return g_pre, g_post, g_res


def _launch_comm(
    x: torch.Tensor,
    comm_fn: Callable,
    cs: torch.cuda.Stream,
    ms: torch.cuda.Stream,
    ev_ready: torch.cuda.Event,
    ev_done: torch.cuda.Event,
):
    alloc_fn = getattr(comm_fn, "_alloc_out", None)
    if alloc_fn is not None:
        # Allocate contiguous input & output strictly on `cs` -> ZERO cross-stream
        # allocations on `ms` and ZERO record_stream limbo during CUDAGraph capture!
        x_c = x if x.is_contiguous() else x.contiguous()
        out = alloc_fn(x_c)
        ev_ready.record(cs)
        with torch.cuda.stream(ms):
            ms.wait_event(ev_ready)
            comm_fn(x_c, out)
            ev_done.record(ms)
        return (out, x_c), ev_done
    ev_ready.record(cs)
    x.record_stream(ms)
    with torch.cuda.stream(ms):
        ms.wait_event(ev_ready)
        out = comm_fn(x)
        ev_done.record(ms)
    return out, ev_done


def _wait_comm(raw, ev_done: torch.cuda.Event, cs: torch.cuda.Stream) -> torch.Tensor:
    cs.wait_event(ev_done)
    if isinstance(raw, tuple):
        return raw[0]
    raw.record_stream(cs)
    return raw


def _free_output_storage(t: torch.Tensor) -> None:
    """Release storage of a forward output tensor that is never read by its
    backward (F.linear / RMSNorm / hc_pre_mix_rmsnorm) once the async comm
    consuming it has been enqueued and awaited. Preserves tensor shape &
    grad_fn for torch.autograd.backward(), saving 10-16 GiB at b=8."""
    t.untyped_storage().resize_(0)


def _accum_grad(param: nn.Parameter, g: torch.Tensor) -> None:
    if param.grad is None:
        param.grad = g
    else:
        param.grad.add_(g)


def _extract_hc_pre_params(layer, is_attn: bool, sparse: bool = False):
    sub = "attn" if is_attn else "mlp"
    ln = getattr(layer, f"layernorm_{sub}")
    pre = getattr(layer, f"pre_mapping_{sub}")
    post = getattr(layer, f"post_mapping_{sub}")
    res = getattr(layer, f"res_mapping_{sub}")
    rms = layer.input_layernorm if is_attn else layer.post_attention_layernorm
    if sparse:
        gpre = getattr(layer, f"gate_pre_w_{sub}", None)
        gpr = getattr(layer, f"gate_pr_w_{sub}", None)
        if gpre is None or gpr is None:
            raise RuntimeError(f"two_mb_overlap sparse requires pre-merged layer.gate_{{pre,pr}}_w_{sub}")
        return (
            ln.weight,
            gpre,
            gpr,
            pre.bias, post.bias, res.bias,
            pre.alpha, post.alpha, res.alpha,
            rms.weight,
        )
    gate_w = getattr(layer, f"gate_w_{sub}", None)
    if gate_w is None:
        raise RuntimeError(f"two_mb_overlap v3 requires pre-merged layer.gate_w_{sub}")
    return (
        ln.weight,
        gate_w,
        pre.bias, post.bias, res.bias,
        pre.alpha, post.alpha, res.alpha,
        rms.weight,
    )


def _fuse_qkv_gate_up_weights(model):
    """Merge q/k/v -> qkv_proj and gate/up -> gate_up_proj weights in-place for
    mhc-llama and vanilla llama under TP+SP (1 GEMM instead of 3 for QKV and
    1 GEMM instead of 2 for Gate/Up, matching tphc-llama). Must be called
    before AdamW is constructed; AdamW is elementwise so updates are bit-exact."""
    q_size = kv_size = None
    for layer in model.model.layers:
        attn = layer.self_attn
        mlp = layer.mlp
        if not hasattr(attn, "qkv_proj_w"):
            assert attn.q_proj.bias is None and attn.k_proj.bias is None and attn.v_proj.bias is None
            qw, kw, vw = attn.q_proj.weight, attn.k_proj.weight, attn.v_proj.weight
            q_size = int(qw.shape[0])
            kv_size = int(kw.shape[0])
            attn.qkv_proj_w = nn.Parameter(
                torch.cat([qw.data, kw.data, vw.data], dim=0).detach().clone().contiguous()
            )
            attn._qkv_sizes = (q_size, kv_size)
            attn.q_proj.weight = None
            attn.k_proj.weight = None
            attn.v_proj.weight = None
        else:
            q_size, kv_size = attn._qkv_sizes

        if not hasattr(mlp, "gate_up_proj_w"):
            assert mlp.gate_proj.bias is None and mlp.up_proj.bias is None
            gw, uw = mlp.gate_proj.weight, mlp.up_proj.weight
            mlp.gate_up_proj_w = nn.Parameter(
                torch.cat([gw.data, uw.data], dim=0).detach().clone().contiguous()
            )
            mlp.gate_proj.weight = None
            mlp.up_proj.weight = None
    return q_size, kv_size


class TwoMicrobatchTpSpRunner:
    """Executes forward + backward with fused 2-stage two-microbatch compute-comm overlap."""

    def __init__(
        self,
        model,
        compile: bool = False,
        compile_mode: str = "max-autotune-no-cudagraphs",
        use_p2p_dma: bool = True,
        fuse_qkv_gate_up: bool = True,
        graph_mode: bool = False,
    ):
        self.model = model
        self.cfg = model.config
        self.model_type = self.cfg.model_type
        self.group, self.rank, self.tp = model.model._tp_sp
        self.comm_stream = torch.cuda.Stream(priority=-1)

        # Auto-detect single-node NVLink P2P Copy Engine DMA support
        self._want_p2p_dma = bool(use_p2p_dma and can_use_p2p_dma(self.rank, self.tp, self.group))
        self._p2p_dma = None
        self._p2p_max_bytes = 0
        self._graph_mode = bool(graph_mode)
        self._ev_p2p_rst = (torch.cuda.Event(), torch.cuda.Event())
        # Dedicated stream for async bucketed SP grad AllReduce when P2P DMA frees NCCL;
        # falls back to comm_stream when NCCL collectives run on comm_stream (deadlock-free).
        self.sp_sync_stream = torch.cuda.Stream() if self._want_p2p_dma else self.comm_stream
        self.dw_stream = torch.cuda.Stream()
        self._ev_dw = ((torch.cuda.Event(), torch.cuda.Event()), (torch.cuda.Event(), torch.cuda.Event()))
        self._dw_all_buf = None
        self._dw_pre_buf = None
        self._dw_pr_buf = None
        self._prefill_w_folded = None
        self._sync_sp_grads_cur = True
        self._kv_k = None
        self._kv_v = None
        self._kv_shape = None
        self._n_kv_local = int(self.cfg.num_key_value_heads) // self.tp
        self._head_dim = int(self.cfg.hidden_size) // int(self.cfg.num_attention_heads)

        if getattr(self.cfg, "hidden_act", "silu") != "silu":
            raise ValueError(f"two_mb_overlap currently requires hidden_act='silu', got {self.cfg.hidden_act}")

        # In two-microbatch overlap, each compiled function is called across both
        # microbatches and all 32 layers before backward, so CUDA graphs would
        # alias static output buffers. max-autotune-no-cudagraphs keeps identical
        # autotuned Triton/cuBLAS GEMM kernels with zero static-buffer aliasing.
        if compile:
            mode = "max-autotune-no-cudagraphs" if compile_mode == "max-autotune" else compile_mode
            compile_fn = lambda fn: torch.compile(fn, mode=mode)
            if self.model_type == "tphc-llama" and int(getattr(self.cfg, "num_streams", 4)) > 4:
                torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        else:
            compile_fn = lambda fn: fn

        l0 = model.model.layers[0]
        eps_rms = float(l0.input_layernorm.variance_epsilon)
        eps_exit = float(model.model.norm.variance_epsilon)
        head_dim = int(l0.self_attn.head_dim)
        scaling = float(l0.self_attn.scaling)
        num_kv_groups = int(l0.self_attn.num_key_value_groups)
        self.num_layers = len(model.model.layers)
        self.num_subs = 2 * self.num_layers
        self.is_sparse = False
        self.is_tphc4_inplace = False
        self._sub_upd: list[tuple[int, int, int, int]] = []

        if self.model_type == "tphc-llama":
            from .hc_fusion_cuda import (
                hc_post_res_mix,
                hc_post_res_mix_inv,
                hc_post_res_mix_sparse_inv,
                hc_pre_mix_rmsnorm_accum,
                hc_norm_gate_proj,
                hc_norm_gate_proj_sparse,
            )

            G = int(self.cfg.num_groups)
            N = int(self.cfg.num_streams)
            U = int(self.cfg.num_updates)
            if G != self.tp:
                raise ValueError(f"two_mb_overlap for tphc-llama currently expects G==tp (got G={G}, tp={self.tp})")
            self.has_gates = True
            self.num_streams = N
            self.num_updates = U
            eps_ln = float(l0.layernorm_attn.variance_epsilon)
            q_size = int(l0.self_attn.q_size)
            kv_size = int(l0.self_attn.kv_size)

            if N == 4 and G == 4 and U == 4 and l0._identity_update:
                from .hc_fusion_cuda import _get_ext as _get_hc_ext

                self.is_sparse = False
                self.is_tphc4_inplace = True
                self._hc_ext = _get_hc_ext()
                self._eps_ln = eps_ln
                self._eps_rms = eps_rms
                self._G = G
                self._N = N
                self._U = U
                H_dim = int(self.cfg.hidden_size)
                inv_D4 = 1.0 / float(N * H_dim)

                def _tphc4_gates_fwd(raw_u, inv_ln, b_pre, b_post, b_res, a_pre, a_post, a_res):
                    b, sl = inv_ln.shape
                    T = b * sl
                    inv_cast = inv_ln.reshape(T, 1).to(raw_u.dtype)
                    raw = (raw_u * inv_cast).view(b, sl, G * N + N * G + N * N)
                    r_pre, r_post, r_res = raw.split([G * N, N * G, N * N], dim=-1)
                    g_pre = torch.sigmoid(a_pre * r_pre.view(b, sl, G, N) + b_pre)
                    g_post = torch.sigmoid(a_post * r_post.view(b, sl, N, G) + b_post)
                    z_res = a_res * r_res.view(b, sl, N, N) + b_res
                    g_res = sinkhorn_knopps_cuda(z_res)
                    return g_pre, g_post, g_res, z_res

                def _tphc4_gates_bwd(
                    d_g_pre, d_g_post, d_g_res, g_pre, g_post, z_res,
                    raw_u, inv_ln, a_pre, a_post, a_res,
                ):
                    b, sl = inv_ln.shape
                    T = b * sl
                    dtype = raw_u.dtype
                    inv_1d = inv_ln.reshape(T)
                    inv_cast = inv_1d.unsqueeze(1).to(dtype)
                    raw = (raw_u * inv_cast).view(b, sl, G * N + N * G + N * N)
                    r_pre, r_post, r_res = raw.split([G * N, N * G, N * N], dim=-1)

                    d_z_pre = d_g_pre.float() * g_pre.float() * (1.0 - g_pre.float())
                    d_b_pre = d_z_pre.sum(dim=(0, 1)).to(a_pre.dtype)
                    d_a_pre = (d_z_pre * r_pre.view(b, sl, G, N).float()).sum().view_as(a_pre).to(a_pre.dtype)
                    d_r_pre_2d = (d_z_pre * a_pre.float()).to(dtype).reshape(T, G * N)

                    d_z_post = d_g_post.float() * g_post.float() * (1.0 - g_post.float())
                    d_b_post = d_z_post.sum(dim=(0, 1)).to(a_post.dtype)
                    d_a_post = (d_z_post * r_post.view(b, sl, N, G).float()).sum().view_as(a_post).to(a_post.dtype)
                    d_r_post_2d = (d_z_post * a_post.float()).to(dtype).reshape(T, N * G)

                    d_z_res = torch.ops.tphc.sinkhorn_cuda_bwd(z_res, d_g_res).float()
                    d_b_res = d_z_res.sum(dim=(0, 1)).to(a_res.dtype)
                    d_a_res = (d_z_res * r_res.view(b, sl, N, N).float()).sum().view_as(a_res).to(a_res.dtype)
                    d_r_res_2d = (d_z_res * a_res.float()).to(dtype).reshape(T, N * N)

                    d_raw_2d = torch.cat([d_r_pre_2d, d_r_post_2d, d_r_res_2d], dim=-1)
                    d_raw_u = (d_raw_2d.float() * inv_1d.unsqueeze(1)).to(dtype)
                    s_dot = (d_raw_2d.float() * raw_u.float()).sum(dim=1)
                    gamma = -(inv_1d * inv_1d * inv_1d) * s_dot * inv_D4
                    return d_b_pre, d_a_pre, d_b_post, d_a_post, d_b_res, d_a_res, d_raw_u, gamma

                def _exit_norm_fn(h_sum, exit_w):
                    return _rmsnorm(h_sum, exit_w, eps_exit)

                self._tphc4_gates_fwd = compile_fn(_tphc4_gates_fwd)
                self._tphc4_gates_bwd = compile_fn(_tphc4_gates_bwd)
                self._exit_norm_fn = compile_fn(_exit_norm_fn)

                def _pre_fn(res, ln_w, gate_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w):
                    b, sl = res.shape[0], res.shape[1]
                    inv0 = torch.rsqrt(res.reshape(b, sl, -1).float().pow(2).mean(dim=-1) + eps_ln).detach()
                    raw, res_p0 = hc_norm_gate_proj(res, inv0, gate_w, ln_w)
                    gp, gpost, gres = _gates_from_raw_tphc(raw, b_pre, b_post, b_res, a_pre, a_post, a_res, G, N)
                    hs, res_p1 = hc_pre_mix_rmsnorm_accum(res_p0, gp, rms_w, eps_rms, True)
                    return res_p1, hs, gpost, gres

                def _post_pre_fn(
                    res, sub_out, gres, gpost,
                    ln_w, gate_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w,
                ):
                    h_next, inv_next = hc_post_res_mix_inv(res, sub_out, gres, gpost, True, eps_ln)
                    raw, h_p0 = hc_norm_gate_proj(h_next, inv_next, gate_w, ln_w)
                    gp, gpost_n, gres_n = _gates_from_raw_tphc(raw, b_pre, b_post, b_res, a_pre, a_post, a_res, G, N)
                    hs_next, h_p1 = hc_pre_mix_rmsnorm_accum(h_p0, gp, rms_w, eps_rms, True)
                    return h_p1, hs_next, gpost_n, gres_n

                def _post_exit_fn(res, sub_out, gres, gpost, exit_w):
                    h_last = hc_post_res_mix(res, sub_out, gres, gpost, True)
                    return _rmsnorm(h_last.sum(dim=-2), exit_w, eps_exit)

            elif (not l0._identity_update) and N in (8, 16) and G == 4 and U == 4:
                from .hc_fusion_cuda import _get_ext as _get_hc_ext

                self.is_sparse = True
                self._hc_ext = _get_hc_ext()
                self._eps_ln = eps_ln
                self._eps_rms = eps_rms
                self._G = G
                self._N = N
                self._U = U
                H_dim = int(self.cfg.hidden_size)
                inv_D = 1.0 / float(N * H_dim)

                def _sparse_gates_fwd(
                    raw_pre_u, raw_pr_u, inv_ln,
                    b_pre, b_post, b_res, a_pre, a_post, a_res,
                ):
                    b, sl = inv_ln.shape
                    T = b * sl
                    inv_cast = inv_ln.reshape(T, 1).to(raw_pre_u.dtype)
                    r_pre = (raw_pre_u * inv_cast).view(b, sl, G, N)
                    raw_pr = (raw_pr_u * inv_cast).view(b, sl, U * G + U * U)
                    r_post, r_res = raw_pr.split([U * G, U * U], dim=-1)
                    g_pre = torch.sigmoid(a_pre * r_pre + b_pre)
                    g_post = torch.sigmoid(a_post * r_post.view(b, sl, U, G) + b_post)
                    z_res = a_res * r_res.view(b, sl, U, U) + b_res
                    g_res = sinkhorn_knopps_cuda(z_res)
                    return g_pre, g_post, g_res, z_res

                def _sparse_gates_bwd(
                    d_g_pre, d_g_post, d_g_res, g_pre, g_post, z_res,
                    raw_pre_u, raw_pr_u, inv_ln, a_pre, a_post, a_res,
                ):
                    b, sl = inv_ln.shape
                    T = b * sl
                    dtype = raw_pre_u.dtype
                    inv_1d = inv_ln.reshape(T)
                    inv_cast = inv_1d.unsqueeze(1).to(dtype)
                    r_pre = (raw_pre_u * inv_cast).view(b, sl, G, N)
                    raw_pr = (raw_pr_u * inv_cast).view(b, sl, U * G + U * U)
                    r_post, r_res = raw_pr.split([U * G, U * U], dim=-1)

                    d_z_pre = d_g_pre.float() * g_pre.float() * (1.0 - g_pre.float())
                    d_b_pre = d_z_pre.sum(dim=(0, 1)).to(a_pre.dtype)
                    d_a_pre = (d_z_pre * r_pre.float()).sum().view_as(a_pre).to(a_pre.dtype)
                    d_raw_pre_2d = (d_z_pre * a_pre.float()).to(dtype).reshape(T, G * N)

                    d_z_post = d_g_post.float() * g_post.float() * (1.0 - g_post.float())
                    d_b_post = d_z_post.sum(dim=(0, 1)).to(a_post.dtype)
                    d_a_post = (d_z_post * r_post.view(b, sl, U, G).float()).sum().view_as(a_post).to(a_post.dtype)
                    d_r_post_2d = (d_z_post * a_post.float()).to(dtype).reshape(T, U * G)

                    d_z_res = torch.ops.tphc.sinkhorn_cuda_bwd(z_res, d_g_res).float()
                    d_b_res = d_z_res.sum(dim=(0, 1)).to(a_res.dtype)
                    d_a_res = (d_z_res * r_res.view(b, sl, U, U).float()).sum().view_as(a_res).to(a_res.dtype)
                    d_r_res_2d = (d_z_res * a_res.float()).to(dtype).reshape(T, U * U)
                    d_raw_pr_2d = torch.cat([d_r_post_2d, d_r_res_2d], dim=-1)

                    d_raw_pre_u = (d_raw_pre_2d.float() * inv_1d.unsqueeze(1)).to(dtype)
                    d_raw_pr_u = (d_raw_pr_2d.float() * inv_1d.unsqueeze(1)).to(dtype)
                    s_dot = (d_raw_pre_2d.float() * raw_pre_u.float()).sum(dim=1) + (
                        d_raw_pr_2d.float() * raw_pr_u.float()
                    ).sum(dim=1)
                    gamma = -(inv_1d * inv_1d * inv_1d) * s_dot * inv_D
                    return (
                        d_b_pre, d_a_pre, d_b_post, d_a_post, d_b_res, d_a_res,
                        d_raw_pre_u, d_raw_pr_u, gamma,
                    )

                def _exit_norm_fn(h_sum, exit_w):
                    return _rmsnorm(h_sum, exit_w, eps_exit)

                self._sparse_gates_fwd = compile_fn(_sparse_gates_fwd)
                self._sparse_gates_bwd = compile_fn(_sparse_gates_bwd)
                self._exit_norm_fn = compile_fn(_exit_norm_fn)
                _pre_fn = _post_pre_fn = _post_exit_fn = None
            else:
                raise ValueError(
                    f"two_mb_overlap for tphc-llama supports dense N=G=U=4 or sparse N in {{8,16}}, G=U=4 "
                    f"(got N={N}, G={G}, U={U})"
                )

            def _attn_bb(hs, cos, sin, qkv_w, o_w):
                b, s, _, _ = hs.shape
                proj = F.linear(hs.squeeze(-2), qkv_w)
                q, k, v = proj.split([q_size, kv_size, kv_size], dim=-1)
                q = q.reshape(b, s, -1, head_dim).transpose(1, 2)
                k = k.reshape(b, s, -1, head_dim).transpose(1, 2)
                v = v.reshape(b, s, -1, head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                if num_kv_groups > 1 and not use_gqa_in_sdpa(None, k):
                    k = repeat_kv(k, num_kv_groups)
                    v = repeat_kv(v, num_kv_groups)
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=(s > 1), scale=scaling)
                else:
                    out = F.scaled_dot_product_attention(
                        q, k, v, is_causal=(s > 1), scale=scaling, enable_gqa=(num_kv_groups > 1)
                    )
                out = out.transpose(1, 2).reshape(b, s, -1)
                return F.linear(out, o_w).unsqueeze(-2)

            def _attn_bb_kv(hs, cos, sin, qkv_w, o_w, k_slot, v_slot):
                b, s, _, _ = hs.shape
                proj = F.linear(hs.squeeze(-2), qkv_w)
                q, k, v = proj.split([q_size, kv_size, kv_size], dim=-1)
                q = q.reshape(b, s, -1, head_dim).transpose(1, 2)
                k = k.reshape(b, s, -1, head_dim).transpose(1, 2)
                v = v.reshape(b, s, -1, head_dim).transpose(1, 2)
                q, k = apply_rotary_pos_emb(q, k, cos, sin)
                k_slot.copy_(k)
                v_slot.copy_(v)
                if num_kv_groups > 1 and not use_gqa_in_sdpa(None, k):
                    k = repeat_kv(k, num_kv_groups)
                    v = repeat_kv(v, num_kv_groups)
                    out = F.scaled_dot_product_attention(q, k, v, is_causal=(s > 1), scale=scaling)
                else:
                    out = F.scaled_dot_product_attention(
                        q, k, v, is_causal=(s > 1), scale=scaling, enable_gqa=(num_kv_groups > 1)
                    )
                out = out.transpose(1, 2).reshape(b, s, -1)
                return F.linear(out, o_w).unsqueeze(-2)

            def _mlp_bb(hs, gate_up_w, down_w):
                gate, up = F.linear(hs.squeeze(-2), gate_up_w).chunk(2, dim=-1)
                return F.linear(F.silu(gate) * up, down_w).unsqueeze(-2)

            self._pre_params = []
            self._bb_params = []
            self._is_attn = []
            for layer in model.model.layers:
                assert layer.self_attn.qkv_proj.bias is None and layer.self_attn.o_proj.bias is None
                assert layer.mlp.gate_up_proj.bias is None and layer.mlp.down_proj.bias is None
                self._pre_params.append(_extract_hc_pre_params(layer, True, sparse=self.is_sparse))
                self._bb_params.append((layer.self_attn.qkv_proj.weight, layer.self_attn.o_proj.weight))
                self._is_attn.append(True)
                self._pre_params.append(_extract_hc_pre_params(layer, False, sparse=self.is_sparse))
                self._bb_params.append((layer.mlp.gate_up_proj.weight, layer.mlp.down_proj.weight))
                self._is_attn.append(False)
                if self.is_sparse:
                    upd = layer._upd_tuple
                    self._sub_upd.append(upd)
                    self._sub_upd.append(upd)

            self._set_nccl_comms_tphc()

        elif self.model_type in ("mhc-llama", "llama"):
            is_mhc = self.model_type == "mhc-llama"
            self.has_gates = is_mhc
            self.num_streams = int(self.cfg.num_streams) if is_mhc else 1
            if is_mhc and self.num_streams != 4:
                raise ValueError("two_mb_overlap for mhc-llama requires N=4")

            if is_mhc:
                from .hc_fusion_cuda import (
                    hc_post_res_mix,
                    hc_post_res_mix_inv,
                    hc_pre_mix_rmsnorm_accum,
                    hc_norm_gate_proj,
                )

                N = self.num_streams
                eps_ln = float(l0.layernorm_attn.variance_epsilon)

                def _pre_fn(res, ln_w, gate_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w):
                    b, sl = res.shape[0], res.shape[1]
                    inv0 = torch.rsqrt(res.reshape(b, sl, -1).float().pow(2).mean(dim=-1) + eps_ln).detach()
                    raw, res_p0 = hc_norm_gate_proj(res, inv0, gate_w, ln_w)
                    gp, gpost, gres = _gates_from_raw_mhc(raw, b_pre, b_post, b_res, a_pre, a_post, a_res, N)
                    hs, res_p1 = hc_pre_mix_rmsnorm_accum(res_p0, gp, rms_w, eps_rms, False)
                    return res_p1, hs, gpost, gres

                def _post_pre_fn(
                    res, sub_out, gres, gpost,
                    ln_w, gate_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w,
                ):
                    h_next, inv_next = hc_post_res_mix_inv(res, sub_out, gres, gpost, False, eps_ln)
                    raw, h_p0 = hc_norm_gate_proj(h_next, inv_next, gate_w, ln_w)
                    gp, gpost_n, gres_n = _gates_from_raw_mhc(raw, b_pre, b_post, b_res, a_pre, a_post, a_res, N)
                    hs_next, h_p1 = hc_pre_mix_rmsnorm_accum(h_p0, gp, rms_w, eps_rms, False)
                    return h_p1, hs_next, gpost_n, gres_n

                def _post_exit_fn(res, sub_out, gres, gpost, exit_w):
                    h_last = hc_post_res_mix(res, sub_out, gres, gpost, False)
                    return _rmsnorm(h_last.sum(dim=-2), exit_w, eps_exit)
            else:
                def _pre_fn(res, rms_w):
                    return _rmsnorm(res, rms_w, eps_rms)

                def _post_pre_fn(res, sub_out, rms_w):
                    h_next = res + sub_out
                    hs_next = _rmsnorm(h_next, rms_w, eps_rms)
                    return h_next, hs_next

                def _post_exit_fn(res, sub_out, exit_w):
                    return _rmsnorm(res + sub_out, exit_w, eps_exit)

            self._fused_qkv_gate_up = bool(fuse_qkv_gate_up)
            if self._fused_qkv_gate_up:
                q_size, kv_size = _fuse_qkv_gate_up_weights(model)

                def _attn_bb(hs, cos, sin, qkv_w, o_w):
                    b, s, _ = hs.shape
                    proj = F.linear(hs, qkv_w)
                    q, k, v = proj.split([q_size, kv_size, kv_size], dim=-1)
                    q = q.reshape(b, s, -1, head_dim).transpose(1, 2)
                    k = k.reshape(b, s, -1, head_dim).transpose(1, 2)
                    v = v.reshape(b, s, -1, head_dim).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    if num_kv_groups > 1 and not use_gqa_in_sdpa(None, k):
                        k = repeat_kv(k, num_kv_groups)
                        v = repeat_kv(v, num_kv_groups)
                        out = F.scaled_dot_product_attention(q, k, v, is_causal=(s > 1), scale=scaling)
                    else:
                        out = F.scaled_dot_product_attention(
                            q, k, v, is_causal=(s > 1), scale=scaling, enable_gqa=(num_kv_groups > 1)
                        )
                    out = out.transpose(1, 2).reshape(b, s, -1)
                    return F.linear(out, o_w)

                def _attn_bb_kv(hs, cos, sin, qkv_w, o_w, k_slot, v_slot):
                    b, s, _ = hs.shape
                    proj = F.linear(hs, qkv_w)
                    q, k, v = proj.split([q_size, kv_size, kv_size], dim=-1)
                    q = q.reshape(b, s, -1, head_dim).transpose(1, 2)
                    k = k.reshape(b, s, -1, head_dim).transpose(1, 2)
                    v = v.reshape(b, s, -1, head_dim).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    k_slot.copy_(k)
                    v_slot.copy_(v)
                    if num_kv_groups > 1 and not use_gqa_in_sdpa(None, k):
                        k = repeat_kv(k, num_kv_groups)
                        v = repeat_kv(v, num_kv_groups)
                        out = F.scaled_dot_product_attention(q, k, v, is_causal=(s > 1), scale=scaling)
                    else:
                        out = F.scaled_dot_product_attention(
                            q, k, v, is_causal=(s > 1), scale=scaling, enable_gqa=(num_kv_groups > 1)
                        )
                    out = out.transpose(1, 2).reshape(b, s, -1)
                    return F.linear(out, o_w)

                def _mlp_bb(hs, gate_up_w, down_w):
                    gate, up = F.linear(hs, gate_up_w).chunk(2, dim=-1)
                    return F.linear(F.silu(gate) * up, down_w)
            else:
                def _attn_bb(hs, cos, sin, q_w, k_w, v_w, o_w):
                    b, s, _ = hs.shape
                    q = F.linear(hs, q_w).view(b, s, -1, head_dim).transpose(1, 2)
                    k = F.linear(hs, k_w).view(b, s, -1, head_dim).transpose(1, 2)
                    v = F.linear(hs, v_w).view(b, s, -1, head_dim).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    if num_kv_groups > 1 and not use_gqa_in_sdpa(None, k):
                        k = repeat_kv(k, num_kv_groups)
                        v = repeat_kv(v, num_kv_groups)
                        out = F.scaled_dot_product_attention(q, k, v, is_causal=(s > 1), scale=scaling)
                    else:
                        out = F.scaled_dot_product_attention(
                            q, k, v, is_causal=(s > 1), scale=scaling, enable_gqa=(num_kv_groups > 1)
                        )
                    out = out.transpose(1, 2).reshape(b, s, -1)
                    return F.linear(out, o_w)

                def _attn_bb_kv(hs, cos, sin, q_w, k_w, v_w, o_w, k_slot, v_slot):
                    b, s, _ = hs.shape
                    q = F.linear(hs, q_w).view(b, s, -1, head_dim).transpose(1, 2)
                    k = F.linear(hs, k_w).view(b, s, -1, head_dim).transpose(1, 2)
                    v = F.linear(hs, v_w).view(b, s, -1, head_dim).transpose(1, 2)
                    q, k = apply_rotary_pos_emb(q, k, cos, sin)
                    k_slot.copy_(k)
                    v_slot.copy_(v)
                    if num_kv_groups > 1 and not use_gqa_in_sdpa(None, k):
                        k = repeat_kv(k, num_kv_groups)
                        v = repeat_kv(v, num_kv_groups)
                        out = F.scaled_dot_product_attention(q, k, v, is_causal=(s > 1), scale=scaling)
                    else:
                        out = F.scaled_dot_product_attention(
                            q, k, v, is_causal=(s > 1), scale=scaling, enable_gqa=(num_kv_groups > 1)
                        )
                    out = out.transpose(1, 2).reshape(b, s, -1)
                    return F.linear(out, o_w)

                def _mlp_bb(hs, gate_w, up_w, down_w):
                    return F.linear(F.silu(F.linear(hs, gate_w)) * F.linear(hs, up_w), down_w)

            self._pre_params = []
            self._bb_params = []
            self._is_attn = []
            for layer in model.model.layers:
                if is_mhc:
                    self._pre_params.append(_extract_hc_pre_params(layer, True))
                    self._pre_params.append(_extract_hc_pre_params(layer, False))
                else:
                    self._pre_params.append((layer.input_layernorm.weight,))
                    self._pre_params.append((layer.post_attention_layernorm.weight,))
                if self._fused_qkv_gate_up:
                    self._bb_params.append((layer.self_attn.qkv_proj_w, layer.self_attn.o_proj.weight))
                    self._is_attn.append(True)
                    self._bb_params.append((layer.mlp.gate_up_proj_w, layer.mlp.down_proj.weight))
                    self._is_attn.append(False)
                else:
                    self._bb_params.append((
                        layer.self_attn.q_proj.weight,
                        layer.self_attn.k_proj.weight,
                        layer.self_attn.v_proj.weight,
                        layer.self_attn.o_proj.weight,
                    ))
                    self._is_attn.append(True)
                    self._bb_params.append((
                        layer.mlp.gate_proj.weight,
                        layer.mlp.up_proj.weight,
                        layer.mlp.down_proj.weight,
                    ))
                    self._is_attn.append(False)

            self._set_nccl_comms_ag_rs()
        else:
            raise ValueError(f"Unsupported model_type for two_mb_overlap: {self.model_type}")

        # Compile ONLY 6 shared stage functions for the entire model!
        if not self.is_sparse:
            self._pre0_fn = compile_fn(_pre_fn)
            self._post_pre_fn = compile_fn(_post_pre_fn)
            self._post_exit_fn = compile_fn(_post_exit_fn)
        self._attn_bb_fn = compile_fn(_attn_bb)
        self._attn_bb_kv_fn = compile_fn(_attn_bb_kv)
        self._mlp_bb_fn = compile_fn(_mlp_bb)

        def _head_loss(n_full, labels):
            logits = self.model.lm_head(n_full)
            loss = self.model.loss_function(logits=logits, labels=labels, vocab_size=self.cfg.vocab_size)
            return loss, logits

        self._head_loss = compile_fn(_head_loss)

        # Pre-allocate CUDA events: (num_subs + 4) slots x 2 microbatches x 2 (ready/done)
        n_ev = self.num_subs + 4
        self._ev_fwd_in = [((torch.cuda.Event(), torch.cuda.Event()), (torch.cuda.Event(), torch.cuda.Event())) for _ in range(n_ev)]
        self._ev_fwd_out = [((torch.cuda.Event(), torch.cuda.Event()), (torch.cuda.Event(), torch.cuda.Event())) for _ in range(n_ev)]
        self._ev_bwd_out = [((torch.cuda.Event(), torch.cuda.Event()), (torch.cuda.Event(), torch.cuda.Event())) for _ in range(n_ev)]
        self._ev_bwd_in = [((torch.cuda.Event(), torch.cuda.Event()), (torch.cuda.Event(), torch.cuda.Event())) for _ in range(n_ev)]

        # Build 4 async SP gradient AllReduce buckets aligned to reverse sublayer completion
        self._build_sp_buckets()

    def _set_nccl_comms_tphc(self):
        self.comm_in = lambda x: _a2a_group_to_seq(x, self.group, self.tp)
        self.comm_out = lambda x: _a2a_seq_to_group(x, self.group, self.tp)
        self.comm_in_bwd = self.comm_out
        self.comm_out_bwd = self.comm_in
        self._ag_seq = lambda x: _raw_all_gather_seq(x, self.tp, self.group)

    def _set_nccl_comms_ag_rs(self):
        self.comm_in = lambda x: _raw_all_gather_seq(x, self.tp, self.group)
        self.comm_out = lambda x: _raw_reduce_scatter_seq(x, self.tp, self.group)
        self.comm_in_bwd = self.comm_out
        self.comm_out_bwd = self.comm_in
        self._ag_seq = self.comm_in

    def _ensure_p2p_dma(self, needed_bytes: int):
        """Lazily initialize or grow Zero-SM P2P DMA ring buffer on first step."""
        if not self._want_p2p_dma:
            return
        if self._p2p_dma is not None and needed_bytes <= self._p2p_max_bytes:
            return
        if self._p2p_dma is not None:
            torch.cuda.synchronize()
            dist.barrier(group=self.group)
            self._p2p_dma.close()
            self._p2p_dma = None
        alloc_bytes = max(needed_bytes, 1024 * 1024)
        self._p2p_dma = create_p2p_dma_comm(
            self.rank, self.tp, group=self.group, num_slots=4, max_bytes=alloc_bytes, rs_blocks=48
        )
        self._p2p_max_bytes = alloc_bytes
        tp_w = self.tp
        dma = self._p2p_dma
        def _wrap_p2p(fn, alloc):
            def _f(x, out=None):
                return fn(x, out)
            _f._alloc_out = alloc
            return _f

        _g2s = _wrap_p2p(dma.a2a_group_to_seq, lambda x: torch.empty((x.size(1), tp_w * x.size(2), 1, x.size(3)), dtype=x.dtype, device=x.device))
        _s2g = _wrap_p2p(dma.a2a_seq_to_group, lambda x: torch.empty((tp_w, x.size(0), x.size(1) // tp_w, x.size(3)), dtype=x.dtype, device=x.device))
        _ags = _wrap_p2p(dma.all_gather_seq,   lambda x: torch.empty((x.size(0), tp_w * x.size(1), x.size(2)), dtype=x.dtype, device=x.device))
        _rss = _wrap_p2p(dma.reduce_scatter_seq, lambda x: torch.empty((x.size(0), x.size(1) // tp_w, x.size(2)), dtype=x.dtype, device=x.device))
        if self.model_type == "tphc-llama":
            self.comm_in = _g2s
            self.comm_out = _s2g
            self.comm_in_bwd = _s2g
            self.comm_out_bwd = _g2s
            self._ag_seq = _ags
        else:
            self.comm_in = _ags
            self.comm_out = _rss
            self.comm_in_bwd = _rss
            self.comm_out_bwd = _ags
            self._ag_seq = _ags

    def _build_sp_buckets(self):
        """Partition replicated SP params into 8 reverse-order zero-copy static
        contiguous gradient buckets so AllReduce runs IN-PLACE with ZERO torch.cat,
        ZERO unpack copy_, and ZERO record_stream limbo."""
        self._sp_trigger_to_bucket: dict[int, int] = {}
        self._sp_buckets: list[dict[torch.dtype, list[nn.Parameter]]] = []
        self._sp_bucket_bufs = None
        self._ev_sp_sync: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []

        if getattr(self.model, "_sp_grad_sync_ctrl", None) is None:
            return

        n_buckets = min(8, self.num_subs)
        bounds = [int(round(self.num_subs * i / n_buckets)) for i in range(n_buckets + 1)]
        seen_ids = set()

        def _collect(params_iter):
            out = []
            for p in params_iter:
                if (
                    isinstance(p, nn.Parameter)
                    and p.requires_grad
                    and getattr(p, "_partial_grad_sync", None) is not None
                    and id(p) not in seen_ids
                ):
                    seen_ids.add(id(p))
                    out.append(p)
            return out

        raw_buckets: list[tuple[int, list[nn.Parameter]]] = []
        for bi in range(n_buckets):
            rev_i = n_buckets - 1 - bi
            lo, hi = bounds[rev_i], bounds[rev_i + 1]
            plist = []
            if bi == 0:
                plist.extend(_collect([self.model.model.norm.weight]))
            for l in range(hi - 1, lo - 1, -1):
                plist.extend(_collect(self._pre_params[l]))
            raw_buckets.append((lo, plist))

        leftovers = _collect(self.model.parameters())
        if leftovers:
            raw_buckets[-1][1].extend(leftovers)

        for bi, (trigger_l, plist) in enumerate(raw_buckets):
            by_dtype: dict[torch.dtype, list[nn.Parameter]] = {}
            for p in plist:
                by_dtype.setdefault(p.dtype, []).append(p)
            self._sp_trigger_to_bucket[trigger_l] = bi
            self._sp_buckets.append(by_dtype)
            self._ev_sp_sync.append((torch.cuda.Event(), torch.cuda.Event()))

    def _prepare_sp_grad_buckets(self):
        """Lazily allocate contiguous 256B-aligned static flat gradient buffers
        and bind each SP param's .grad directly as a view into its bucket buffer."""
        if not self._sp_buckets:
            return
        if self._sp_bucket_bufs is None:
            align = 128  # 256B aligned in bf16, 512B aligned in fp32
            all_bufs = []
            for by_dtype in self._sp_buckets:
                entries = []
                for dtype, plist in by_dtype.items():
                    if not plist:
                        continue
                    offsets = []
                    total = 0
                    for p in plist:
                        offsets.append((p, total, p.numel()))
                        total += ((p.numel() + align - 1) // align) * align
                    buf = torch.zeros(total, dtype=dtype, device=plist[0].device)
                    views = [(p, buf[off : off + n].view_as(p)) for p, off, n in offsets]
                    entries.append((buf, views))
                all_bufs.append(entries)
            self._sp_bucket_bufs = all_bufs

        for entries in self._sp_bucket_bufs:
            for buf, views in entries:
                # Fast path (full_cg with set_to_none=False): all views already bound & zeroed!
                all_bound = True
                for p, v in views:
                    if p.grad is None or p.grad.data_ptr() != v.data_ptr():
                        all_bound = False
                        break
                if all_bound:
                    continue
                # Re-bind after set_to_none=True or first step
                any_existing = any(p.grad is not None for p, _ in views)
                if not any_existing:
                    buf.zero_()
                    for p, v in views:
                        p.grad = v
                else:
                    saved_existing = []
                    for p, v in views:
                        if p.grad is not None and p.grad.data_ptr() != v.data_ptr():
                            saved_existing.append((v, p.grad.detach().clone()))
                    buf.zero_()
                    for v, g_old in saved_existing:
                        v.copy_(g_old)
                    for p, v in views:
                        p.grad = v

    def _launch_sp_bucket(self, trigger_l: int, cs: torch.cuda.Stream, sp_s: torch.cuda.Stream, pending: list):
        if not self._sync_sp_grads_cur:
            return
        bi = self._sp_trigger_to_bucket.get(trigger_l)
        if bi is None or self._sp_bucket_bufs is None:
            return
        entries = self._sp_bucket_bufs[bi]
        if not entries:
            return
        ev_r, ev_d = self._ev_sp_sync[bi]
        ev_r.record(cs)
        with torch.cuda.stream(sp_s):
            sp_s.wait_event(ev_r)
            for buf, _views in entries:
                dist.all_reduce(buf, group=self.group)
            ev_d.record(sp_s)
        pending.append((entries, ev_d))

    def close(self):
        if self._p2p_dma is not None:
            self._p2p_dma.close()
            self._p2p_dma = None

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass

    def _sparse_pre_fwd(
        self, res_buf: torch.Tensor, inv_ln: torch.Tensor, upd, pre_params,
        pre_old4: Optional[torch.Tensor] = None,
        W_pre: Optional[torch.Tensor] = None,
        W_pr: Optional[torch.Tensor] = None,
    ):
        """Autograd-free sparse Pre_l forward reading live res_buf (H_l).
        Reuses pre_old4 populated by Post_{l-1} and hoisted (W_pre, W_pr)."""
        with torch.no_grad():
            ln_w, gpre_w, gpr_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = pre_params
            u0, u1, u2, u3 = upd
            b, sl, N, H = res_buf.shape
            T = b * sl
            if W_pre is None or W_pr is None:
                ln_2d = ln_w.view(N, H)
                ln_sel = torch.cat([ln_2d[u0], ln_2d[u1], ln_2d[u2], ln_2d[u3]], dim=0)
                W_pre = gpre_w * ln_w.unsqueeze(0)
                W_pr = gpr_w * ln_sel.unsqueeze(0)
            raw_pre_u = F.linear(res_buf.reshape(T, N * H), W_pre)
            if pre_old4 is None:
                res_sel = self._hc_ext.gather4_streams_cuda(res_buf, u0, u1, u2, u3)
                old4 = res_sel.view(b, sl, 4, H)
            else:
                old4 = pre_old4
                res_sel = pre_old4.reshape(T, 4 * H)
            raw_pr_u = F.linear(res_sel, W_pr)
            g_pre, g_post, g_res, z_res = self._sparse_gates_fwd(
                raw_pre_u, raw_pr_u, inv_ln, b_pre, b_post, b_res, a_pre, a_post, a_res
            )
            hs_loc, inv_pre = self._hc_ext.pre_mix_rmsnorm_fwd_cuda(
                res_buf, g_pre, rms_w, self._eps_rms, True
            )
        saved = (inv_ln, raw_pre_u, raw_pr_u, g_pre, g_post, z_res, inv_pre)
        return hs_loc, g_post, g_res, old4, saved

    def _tphc4_pre_fwd(
        self, res: torch.Tensor, inv_ln: torch.Tensor, pre_params, W_all: torch.Tensor,
    ):
        """Autograd-free dense TPHC4 Pre_l forward (v13 zero-hs_loc)."""
        with torch.no_grad():
            _ln_w, _gate_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = pre_params
            b, sl, N, H = res.shape
            T = b * sl
            raw_u = F.linear(res.reshape(T, N * H), W_all)
            g_pre, g_post, g_res, z_res = self._tphc4_gates_fwd(
                raw_u, inv_ln, b_pre, b_post, b_res, a_pre, a_post, a_res
            )
            hs_loc, inv_pre = self._hc_ext.pre_mix_rmsnorm_fwd_cuda(
                res, g_pre, rms_w, self._eps_rms, True
            )
        saved = (inv_ln, raw_u, g_pre, g_post, z_res, inv_pre)
        return hs_loc, g_post, g_res, saved

    def _forward_backward_tphc4_inplace(
        self, input_ids: torch.Tensor, labels: torch.Tensor, return_logits: bool = False
    ):
        """v13 autograd-free in-place 2-microbatch overlap for dense TPHC4 (N=G=U=4):
          1) Single mutable d_res_buf per microbatch (in-place Post bwd + fused Triton epilogue)
          2) Single-pass fused TensorCore d_res += gamma*res + g_pre^T@du + d_raw_u @ W_all
          3) Async dw_stream for merged mb0+mb1 dW_all + fused accum_gate_grad_and_dln_cuda
          4) Zero-copy 8-bucket static contiguous SP gradient AllReduce."""
        cs = torch.cuda.current_stream()
        ms = self.comm_stream
        sp_s = self.sp_sync_stream
        dw_s = self.dw_stream
        m = self.model.model
        exit_w = m.norm.weight
        ext = self._hc_ext
        eps_ln = self._eps_ln

        sync_ctrl = getattr(self.model, "_sp_grad_sync_ctrl", None)
        if sync_ctrl is not None:
            sync_ctrl["defer"] = True
        self._prefill_w_folded = None
        self._prepare_sp_grad_buckets()

        ids0, ids1 = input_ids.chunk(2, dim=0)
        lab0, lab1 = labels.chunk(2, dim=0)

        emb0 = m.embed_tokens(ids0)
        emb1 = m.embed_tokens(ids1)
        b_mb, s, h_dim = emb0.shape
        s_loc = s // self.tp
        T_loc = b_mb * s_loc
        D = 4 * h_dim

        self._ensure_p2p_dma(b_mb * s * h_dim * emb0.element_size())
        ag_seq = self._ag_seq

        if self._dw_all_buf is None or self._dw_all_buf.shape != (48, D) or self._dw_all_buf.dtype != emb0.dtype:
            self._dw_all_buf = torch.empty((48, D), dtype=emb0.dtype, device=emb0.device)
        dw_all_buf = self._dw_all_buf

        pos_ids = torch.arange(0, s, device=emb0.device).unsqueeze(0)
        cos, sin = m.rotary_emb(emb0, pos_ids)

        e0_loc = emb0[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].detach()
        e1_loc = emb1[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].detach()
        res0_cur = e0_loc.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
        res1_cur = e1_loc.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
        inv0_0 = torch.rsqrt(e0_loc.float().pow(2).mean(dim=-1) + eps_ln)
        inv1_0 = torch.rsqrt(e1_loc.float().pow(2).mean(dim=-1) + eps_ln)

        # ---- Stage 0 entry ----
        ln_w0, gate_w0 = self._pre_params[0][0], self._pre_params[0][1]
        with torch.no_grad():
            W_all0 = gate_w0 * ln_w0.unsqueeze(0)
        hs0_loc, gp0_cur, gr0_cur, pre0_s0 = self._tphc4_pre_fwd(res0_cur, inv0_0, self._pre_params[0], W_all0)
        hs0_full_raw, ev_in0 = _launch_comm(hs0_loc, self.comm_in, cs, ms, *self._ev_fwd_in[0][0])

        hs1_loc, gp1_cur, gr1_cur, pre0_s1 = self._tphc4_pre_fwd(res1_cur, inv1_0, self._pre_params[0], W_all0)
        hs1_full_raw, ev_in1 = _launch_comm(hs1_loc, self.comm_in, cs, ms, *self._ev_fwd_in[0][1])
        del W_all0

        pre_tape = [(pre0_s0, pre0_s1)]
        post_tape = []
        bb_tape = []

        # ---- Forward ping-pong ----
        for l in range(self.num_subs):
            bb_w = self._bb_params[l]
            is_attn = self._is_attn[l]

            hs0_full = _wait_comm(hs0_full_raw, ev_in0, cs).detach().requires_grad_(True)
            del hs0_loc
            bb0 = self._attn_bb_fn(hs0_full, cos, sin, *bb_w) if is_attn else self._mlp_bb_fn(hs0_full, *bb_w)
            sub0_loc_raw, ev_out0 = _launch_comm(bb0.detach(), self.comm_out, cs, ms, *self._ev_fwd_out[l][0])

            hs1_full = _wait_comm(hs1_full_raw, ev_in1, cs).detach().requires_grad_(True)
            del hs1_loc
            bb1 = self._attn_bb_fn(hs1_full, cos, sin, *bb_w) if is_attn else self._mlp_bb_fn(hs1_full, *bb_w)
            sub1_loc_raw, ev_out1 = _launch_comm(bb1.detach(), self.comm_out, cs, ms, *self._ev_fwd_out[l][1])

            bb_tape.append((hs0_full, bb0, hs1_full, bb1))

            if l < self.num_subs - 1:
                next_pre_w = self._pre_params[l + 1]
                with torch.no_grad():
                    W_all_n = next_pre_w[1] * next_pre_w[0].unsqueeze(0)

                sub0_loc = _wait_comm(sub0_loc_raw, ev_out0, cs).detach()
                _free_output_storage(bb0)
                with torch.no_grad():
                    h0_n, inv0_n = ext.post_res_mix_inv_fwd_cuda(res0_cur, sub0_loc, gr0_cur, gp0_cur, True, eps_ln)
                hs0_loc, gp0_n, gr0_n, ps0 = self._tphc4_pre_fwd(h0_n, inv0_n, next_pre_w, W_all_n)
                hs0_full_raw, ev_in0 = _launch_comm(hs0_loc, self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][0])

                sub1_loc = _wait_comm(sub1_loc_raw, ev_out1, cs).detach()
                _free_output_storage(bb1)
                with torch.no_grad():
                    h1_n, inv1_n = ext.post_res_mix_inv_fwd_cuda(res1_cur, sub1_loc, gr1_cur, gp1_cur, True, eps_ln)
                hs1_loc, gp1_n, gr1_n, ps1 = self._tphc4_pre_fwd(h1_n, inv1_n, next_pre_w, W_all_n)
                hs1_full_raw, ev_in1 = _launch_comm(hs1_loc, self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][1])
                del W_all_n

                post_tape.append((res0_cur, sub0_loc, gr0_cur, gp0_cur, res1_cur, sub1_loc, gr1_cur, gp1_cur))
                pre_tape.append((ps0, ps1))
                res0_cur, gp0_cur, gr0_cur = h0_n, gp0_n, gr0_n
                res1_cur, gp1_cur, gr1_cur = h1_n, gp1_n, gr1_n
            else:
                sub0_loc_last = _wait_comm(sub0_loc_raw, ev_out0, cs).detach()
                _free_output_storage(bb0)
                with torch.no_grad():
                    h0_last = ext.post_res_mix_fwd_cuda(res0_cur, sub0_loc_last, gr0_cur, gp0_cur, True)
                h0_sum_leaf = h0_last.sum(dim=-2).detach().requires_grad_(True)
                del h0_last
                n0_loc = self._exit_norm_fn(h0_sum_leaf, exit_w)
                n0_full_raw, ev_ex0 = _launch_comm(
                    n0_loc.detach(), ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][0]
                )

                sub1_loc_last = _wait_comm(sub1_loc_raw, ev_out1, cs).detach()
                _free_output_storage(bb1)
                with torch.no_grad():
                    h1_last = ext.post_res_mix_fwd_cuda(res1_cur, sub1_loc_last, gr1_cur, gp1_cur, True)
                h1_sum_leaf = h1_last.sum(dim=-2).detach().requires_grad_(True)
                del h1_last
                n1_loc = self._exit_norm_fn(h1_sum_leaf, exit_w)
                n1_full_raw, ev_ex1 = _launch_comm(
                    n1_loc.detach(), ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][1]
                )

        # ---- Head + CE loss + ExitNorm bwd + Post_{L-1} in-place bwd ----
        n0_full = _wait_comm(n0_full_raw, ev_ex0, cs).detach().requires_grad_(True)
        loss0, logits0 = self._head_loss(n0_full, lab0)
        torch.autograd.backward(loss0 * 0.5)
        d_n0_loc = n0_full.grad[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].contiguous()
        loss0_val = loss0.detach().float()
        logits0_out = logits0.detach() if return_logits else None
        del loss0, logits0, n0_full
        torch.autograd.backward(n0_loc, d_n0_loc)
        d_res0 = h0_sum_leaf.grad.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
        del n0_loc, d_n0_loc, h0_sum_leaf
        with torch.no_grad():
            d_sub0_last, d_gr0, d_gp0 = ext.post_res_mix_bwd_inplace_cuda(
                res0_cur, sub0_loc_last, gr0_cur, gp0_cur, d_res0, True
            )
        d_bb0_raw, ev_bo0 = _launch_comm(
            d_sub0_last, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[self.num_subs - 1][0]
        )
        res0_bwd = res0_cur
        del res0_cur, sub0_loc_last, d_sub0_last, gr0_cur, gp0_cur

        n1_full = _wait_comm(n1_full_raw, ev_ex1, cs).detach().requires_grad_(True)
        loss1, logits1 = self._head_loss(n1_full, lab1)
        torch.autograd.backward(loss1 * 0.5)
        d_n1_loc = n1_full.grad[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].contiguous()
        loss1_val = loss1.detach().float()
        logits1_out = logits1.detach() if return_logits else None
        del loss1, logits1, n1_full
        torch.autograd.backward(n1_loc, d_n1_loc)
        d_res1 = h1_sum_leaf.grad.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
        del n1_loc, d_n1_loc, h1_sum_leaf
        with torch.no_grad():
            d_sub1_last, d_gr1, d_gp1 = ext.post_res_mix_bwd_inplace_cuda(
                res1_cur, sub1_loc_last, gr1_cur, gp1_cur, d_res1, True
            )
        d_bb1_raw, ev_bo1 = _launch_comm(
            d_sub1_last, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[self.num_subs - 1][1]
        )
        res1_bwd = res1_cur
        del res1_cur, sub1_loc_last, d_sub1_last, gr1_cur, gp1_cur

        total_loss = 0.5 * (loss0_val + loss1_val)
        full_logits = torch.cat([logits0_out, logits1_out], dim=0) if return_logits else None

        pending_sp_syncs = []
        ev_dw0_r, ev_dw0_d = self._ev_dw[0]
        ev_dw1_r, ev_dw1_d = self._ev_dw[1]

        # ---- Reverse ping-pong backward ----
        for l in range(self.num_subs - 1, -1, -1):
            hs0_full, bb0, hs1_full, bb1 = bb_tape.pop()

            d_bb0 = _wait_comm(d_bb0_raw, ev_bo0, cs)
            torch.autograd.backward(bb0, d_bb0)
            d_hs0_raw, ev_bi0 = _launch_comm(hs0_full.grad, self.comm_in_bwd, cs, ms, *self._ev_bwd_in[l][0])
            del bb0, d_bb0, hs0_full

            d_bb1 = _wait_comm(d_bb1_raw, ev_bo1, cs)
            torch.autograd.backward(bb1, d_bb1)
            d_hs1_raw, ev_bi1 = _launch_comm(hs1_full.grad, self.comm_in_bwd, cs, ms, *self._ev_bwd_in[l][1])
            del bb1, d_bb1, hs1_full

            ps0, ps1 = pre_tape.pop()
            ln_w, gate_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = self._pre_params[l]
            with torch.no_grad():
                W_all = gate_w * ln_w.unsqueeze(0)
                if gate_w.grad is None:
                    gate_w.grad = torch.zeros_like(gate_w)
                if ln_w.grad is None:
                    ln_w.grad = torch.zeros_like(ln_w)

            if l > 0:
                res0_prev, sub0_loc, gr0_p, gp0_p, res1_prev, sub1_loc, gr1_p, gp1_p = post_tape.pop()

            # ---- mb0: single-pass in-place Pre_l_bwd(0) (no du!) + fused TensorCore epilogue + Post_{l-1}(0) ----
            d_hs0_loc = _wait_comm(d_hs0_raw, ev_bi0, cs)
            with torch.no_grad():
                inv_ln0, raw_u0, g_pre0, g_post0, z_res0, inv_pre0 = ps0
                d_g_pre0, d_rms_w0 = ext.pre_mix_rmsnorm_bwd_inplace_cuda(
                    res0_bwd, g_pre0, rms_w, inv_pre0, d_hs0_loc, d_res0, True
                )
                _accum_grad(rms_w, d_rms_w0)
                d_b_pre0, d_a_pre0, d_b_post0, d_a_post0, d_b_res0, d_a_res0, d_raw_u0, gamma0 = (
                    self._tphc4_gates_bwd(
                        d_g_pre0, d_gp0, d_gr0, g_pre0, g_post0, z_res0,
                        raw_u0, inv_ln0, a_pre, a_post, a_res,
                    )
                )
                _accum_grad(b_pre, d_b_pre0)
                _accum_grad(a_pre, d_a_pre0)
                _accum_grad(b_post, d_b_post0)
                _accum_grad(a_post, d_a_post0)
                _accum_grad(b_res, d_b_res0)
                _accum_grad(a_res, d_a_res0)

                torch.mm(d_raw_u0.t(), res0_bwd.reshape(T_loc, D), out=dw_all_buf)
                if not add_gamma_res_addmm_n4_triton(d_res0, d_res0, res0_bwd, gamma0, d_raw_u0, W_all):
                    d_res0.copy_(ext.add_gamma_res_addmm_cuda(d_res0, res0_bwd, gamma0, d_raw_u0, W_all))
                if l > 0:
                    d_sub0, d_gr0, d_gp0 = ext.post_res_mix_bwd_inplace_cuda(
                        res0_prev, sub0_loc, gr0_p, gp0_p, d_res0, True
                    )
                    d_bb0_raw, ev_bo0 = _launch_comm(
                        d_sub0, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[l - 1][0]
                    )
                    del sub0_loc, gr0_p, gp0_p, d_sub0
                else:
                    d_slice0 = d_res0.sum(dim=2)
                    d_emb0_raw, ev_em0 = _launch_comm(d_slice0, ag_seq, cs, ms, *self._ev_bwd_out[self.num_subs][0])

            # ---- mb1: single-pass in-place Pre_l_bwd(1) + merged dW_all + fused TensorCore epilogue + Post_{l-1}(1) ----
            d_hs1_loc = _wait_comm(d_hs1_raw, ev_bi1, cs)
            with torch.no_grad():
                inv_ln1, raw_u1, g_pre1, g_post1, z_res1, inv_pre1 = ps1
                d_g_pre1, d_rms_w1 = ext.pre_mix_rmsnorm_bwd_inplace_cuda(
                    res1_bwd, g_pre1, rms_w, inv_pre1, d_hs1_loc, d_res1, True
                )
                _accum_grad(rms_w, d_rms_w1)
                d_b_pre1, d_a_pre1, d_b_post1, d_a_post1, d_b_res1, d_a_res1, d_raw_u1, gamma1 = (
                    self._tphc4_gates_bwd(
                        d_g_pre1, d_gp1, d_gr1, g_pre1, g_post1, z_res1,
                        raw_u1, inv_ln1, a_pre, a_post, a_res,
                    )
                )
                _accum_grad(b_pre, d_b_pre1)
                _accum_grad(a_pre, d_a_pre1)
                _accum_grad(b_post, d_b_post1)
                _accum_grad(a_post, d_a_post1)
                _accum_grad(b_res, d_b_res1)
                _accum_grad(a_res, d_a_res1)

                dw_all_buf.addmm_(d_raw_u1.t(), res1_bwd.reshape(T_loc, D))
                ext.accum_gate_grad_and_dln_cuda(dw_all_buf, gate_w, ln_w, gate_w.grad, ln_w.grad)
                if not add_gamma_res_addmm_n4_triton(d_res1, d_res1, res1_bwd, gamma1, d_raw_u1, W_all):
                    d_res1.copy_(ext.add_gamma_res_addmm_cuda(d_res1, res1_bwd, gamma1, d_raw_u1, W_all))
                if l > 0:
                    d_sub1, d_gr1, d_gp1 = ext.post_res_mix_bwd_inplace_cuda(
                        res1_prev, sub1_loc, gr1_p, gp1_p, d_res1, True
                    )
                    d_bb1_raw, ev_bo1 = _launch_comm(
                        d_sub1, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[l - 1][1]
                    )
                    del sub1_loc, gr1_p, gp1_p, d_sub1
                else:
                    d_slice1 = d_res1.sum(dim=2)
                    d_emb1_raw, ev_em1 = _launch_comm(d_slice1, ag_seq, cs, ms, *self._ev_bwd_out[self.num_subs][1])

            del d_hs0_loc, d_hs1_loc, ps0, ps1, d_raw_u0, d_raw_u1, W_all
            if l > 0:
                res0_bwd, res1_bwd = res0_prev, res1_prev
                self._launch_sp_bucket(l, cs, sp_s, pending_sp_syncs)
            else:
                del res0_bwd, res1_bwd, d_res0, d_res1
                self._launch_sp_bucket(0, cs, sp_s, pending_sp_syncs)
                d_emb0 = _wait_comm(d_emb0_raw, ev_em0, cs)
                torch.autograd.backward(emb0, d_emb0)
                d_emb1 = _wait_comm(d_emb1_raw, ev_em1, cs)
                torch.autograd.backward(emb1, d_emb1)

        if self._graph_mode and self._p2p_dma is not None:
            ev_r, ev_d = self._ev_p2p_rst
            ev_r.record(cs)
            with torch.cuda.stream(ms):
                ms.wait_event(ev_r)
                self._p2p_dma.reset_graph_step()
                ev_d.record(ms)
            cs.wait_event(ev_d)

        for _entries, ev_d in pending_sp_syncs:
            cs.wait_event(ev_d)
        if sync_ctrl is not None:
            sync_ctrl["defer"] = False

        if self._graph_mode:
            return total_loss.detach(), full_logits
        return total_loss.item(), full_logits

    def _forward_backward_sparse(
        self, input_ids: torch.Tensor, labels: torch.Tensor, return_logits: bool = False
    ):
        """v13 zero-recompute in-place delta-checkpointed 2-microbatch overlap for
        sparse TPHC8 / TPHC16 (N in {8, 16}, U=G=4):
          - Hoisted (W_pre, W_pr) shared across mb0 & mb1 (50% less weight traffic)
          - Single-pass fused Triton TensorCore d_res += gamma*res + g_pre^T@du + addmm_ + sparse4
          - Async dw_stream merging mb0+mb1 dW_pre/dW_pr + single-pass accum_gate_grad_and_dln
          - Zero-copy 8-bucket static contiguous SP gradient AllReduce."""
        cs = torch.cuda.current_stream()
        ms = self.comm_stream
        sp_s = self.sp_sync_stream
        dw_s = self.dw_stream
        m = self.model.model
        exit_w = m.norm.weight
        ext = self._hc_ext
        N = self._N
        eps_ln = self._eps_ln

        sync_ctrl = getattr(self.model, "_sp_grad_sync_ctrl", None)
        if sync_ctrl is not None:
            sync_ctrl["defer"] = True
        self._prefill_w_folded = None
        self._prepare_sp_grad_buckets()

        ids0, ids1 = input_ids.chunk(2, dim=0)
        lab0, lab1 = labels.chunk(2, dim=0)

        emb0 = m.embed_tokens(ids0)
        emb1 = m.embed_tokens(ids1)
        b_mb, s, h_dim = emb0.shape
        s_loc = s // self.tp
        T_loc = b_mb * s_loc
        D = N * h_dim

        self._ensure_p2p_dma(b_mb * s * h_dim * emb0.element_size())
        ag_seq = self._ag_seq

        if self._dw_pre_buf is None or self._dw_pre_buf.shape != (4 * N, D) or self._dw_pre_buf.dtype != emb0.dtype:
            self._dw_pre_buf = torch.empty((4 * N, D), dtype=emb0.dtype, device=emb0.device)
            self._dw_pr_buf = torch.empty((32, 4 * h_dim), dtype=emb0.dtype, device=emb0.device)
        dw_pre_buf = self._dw_pre_buf
        dw_pr_buf = self._dw_pr_buf

        pos_ids = torch.arange(0, s, device=emb0.device).unsqueeze(0)
        cos, sin = m.rotary_emb(emb0, pos_ids)

        e0_loc = emb0[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].detach()
        e1_loc = emb1[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].detach()
        res0_buf = e0_loc.unsqueeze(2).expand(-1, -1, N, -1).contiguous()
        res1_buf = e1_loc.unsqueeze(2).expand(-1, -1, N, -1).contiguous()
        sum_sq0 = (e0_loc.float().pow(2).sum(dim=-1, dtype=torch.float64) * float(N)).reshape(T_loc).contiguous()
        sum_sq1 = (e1_loc.float().pow(2).sum(dim=-1, dtype=torch.float64) * float(N)).reshape(T_loc).contiguous()
        inv0_0 = torch.rsqrt((sum_sq0 / float(D)).float() + eps_ln).view(b_mb, s_loc)
        inv1_0 = torch.rsqrt((sum_sq1 / float(D)).float() + eps_ln).view(b_mb, s_loc)

        # ---- Stage 0 entry (hoist W_pre0, W_pr0 once for both mb0 & mb1) ----
        upd0 = self._sub_upd[0]
        p0 = self._pre_params[0]
        with torch.no_grad():
            ln_2d_0 = p0[0].view(N, h_dim)
            ln_sel_0 = torch.cat([ln_2d_0[upd0[0]], ln_2d_0[upd0[1]], ln_2d_0[upd0[2]], ln_2d_0[upd0[3]]], dim=0)
            W_pre0 = p0[1] * p0[0].unsqueeze(0)
            W_pr0 = p0[2] * ln_sel_0.unsqueeze(0)

        hs0_loc, gp0_cur, gr0_cur, old4_0_cur, pre0_s0 = self._sparse_pre_fwd(
            res0_buf, inv0_0, upd0, p0, W_pre=W_pre0, W_pr=W_pr0
        )
        hs0_full_raw, ev_in0 = _launch_comm(hs0_loc, self.comm_in, cs, ms, *self._ev_fwd_in[0][0])

        hs1_loc, gp1_cur, gr1_cur, old4_1_cur, pre0_s1 = self._sparse_pre_fwd(
            res1_buf, inv1_0, upd0, p0, W_pre=W_pre0, W_pr=W_pr0
        )
        hs1_full_raw, ev_in1 = _launch_comm(hs1_loc, self.comm_in, cs, ms, *self._ev_fwd_in[0][1])
        del W_pre0, W_pr0, ln_sel_0

        pre_tape = [(pre0_s0, pre0_s1)]
        post_tape = []
        bb_tape = []

        # ---- Steady-state forward loop: 4-step symmetric ping-pong ----
        for l in range(self.num_subs):
            bb_w = self._bb_params[l]
            is_attn = self._is_attn[l]

            hs0_full = _wait_comm(hs0_full_raw, ev_in0, cs).detach().requires_grad_(True)
            del hs0_loc
            bb0 = self._attn_bb_fn(hs0_full, cos, sin, *bb_w) if is_attn else self._mlp_bb_fn(hs0_full, *bb_w)
            sub0_loc_raw, ev_out0 = _launch_comm(bb0.detach(), self.comm_out, cs, ms, *self._ev_fwd_out[l][0])

            hs1_full = _wait_comm(hs1_full_raw, ev_in1, cs).detach().requires_grad_(True)
            del hs1_loc
            bb1 = self._attn_bb_fn(hs1_full, cos, sin, *bb_w) if is_attn else self._mlp_bb_fn(hs1_full, *bb_w)
            sub1_loc_raw, ev_out1 = _launch_comm(bb1.detach(), self.comm_out, cs, ms, *self._ev_fwd_out[l][1])

            bb_tape.append((hs0_full, bb0, hs1_full, bb1))

            if l < self.num_subs - 1:
                upd_l = self._sub_upd[l]
                upd_n = self._sub_upd[l + 1]
                next_pre_w = self._pre_params[l + 1]
                with torch.no_grad():
                    ln_2d_n = next_pre_w[0].view(N, h_dim)
                    ln_sel_n = torch.cat([ln_2d_n[upd_n[0]], ln_2d_n[upd_n[1]], ln_2d_n[upd_n[2]], ln_2d_n[upd_n[3]]], dim=0)
                    W_pre_n = next_pre_w[1] * next_pre_w[0].unsqueeze(0)
                    W_pr_n = next_pre_w[2] * ln_sel_n.unsqueeze(0)

                sub0_loc = _wait_comm(sub0_loc_raw, ev_out0, cs).detach()
                _free_output_storage(bb0)
                old4_0_n, inv0_n = ext.post_res_mix_sparse_inplace_next_old4_inv_cuda(
                    res0_buf, sum_sq0, old4_0_cur, sub0_loc, gr0_cur, gp0_cur, True, eps_ln, *upd_l, *upd_n
                )
                hs0_loc, gp0_n, gr0_n, old4_0_n, ps0 = self._sparse_pre_fwd(
                    res0_buf, inv0_n, upd_n, next_pre_w, pre_old4=old4_0_n, W_pre=W_pre_n, W_pr=W_pr_n
                )
                hs0_full_raw, ev_in0 = _launch_comm(hs0_loc, self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][0])

                sub1_loc = _wait_comm(sub1_loc_raw, ev_out1, cs).detach()
                _free_output_storage(bb1)
                old4_1_n, inv1_n = ext.post_res_mix_sparse_inplace_next_old4_inv_cuda(
                    res1_buf, sum_sq1, old4_1_cur, sub1_loc, gr1_cur, gp1_cur, True, eps_ln, *upd_l, *upd_n
                )
                hs1_loc, gp1_n, gr1_n, old4_1_n, ps1 = self._sparse_pre_fwd(
                    res1_buf, inv1_n, upd_n, next_pre_w, pre_old4=old4_1_n, W_pre=W_pre_n, W_pr=W_pr_n
                )
                hs1_full_raw, ev_in1 = _launch_comm(hs1_loc, self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][1])
                del W_pre_n, W_pr_n, ln_sel_n

                post_tape.append((old4_0_cur, sub0_loc, gr0_cur, gp0_cur, old4_1_cur, sub1_loc, gr1_cur, gp1_cur))
                pre_tape.append((ps0, ps1))
                gp0_cur, gr0_cur, old4_0_cur = gp0_n, gr0_n, old4_0_n
                gp1_cur, gr1_cur, old4_1_cur = gp1_n, gr1_n, old4_1_n
            else:
                upd_last = self._sub_upd[l]
                sub0_loc_last = _wait_comm(sub0_loc_raw, ev_out0, cs).detach()
                _free_output_storage(bb0)
                ext.post_res_mix_sparse_inplace_from_old4_inv_cuda(
                    res0_buf, sum_sq0, old4_0_cur, sub0_loc_last, gr0_cur, gp0_cur, True, 0.0, *upd_last
                )
                old4_0_last = old4_0_cur
                h0_sum_leaf = res0_buf.sum(dim=-2).detach().requires_grad_(True)
                n0_loc = self._exit_norm_fn(h0_sum_leaf, exit_w)
                n0_full_raw, ev_ex0 = _launch_comm(
                    n0_loc.detach(), ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][0]
                )

                sub1_loc_last = _wait_comm(sub1_loc_raw, ev_out1, cs).detach()
                _free_output_storage(bb1)
                ext.post_res_mix_sparse_inplace_from_old4_inv_cuda(
                    res1_buf, sum_sq1, old4_1_cur, sub1_loc_last, gr1_cur, gp1_cur, True, 0.0, *upd_last
                )
                old4_1_last = old4_1_cur
                h1_sum_leaf = res1_buf.sum(dim=-2).detach().requires_grad_(True)
                n1_loc = self._exit_norm_fn(h1_sum_leaf, exit_w)
                n1_full_raw, ev_ex1 = _launch_comm(
                    n1_loc.detach(), ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][1]
                )

        # ---- Head + CE loss + ExitNorm bwd + Post_{L-1} restore-bwd ----
        upd_last = self._sub_upd[self.num_subs - 1]

        n0_full = _wait_comm(n0_full_raw, ev_ex0, cs).detach().requires_grad_(True)
        loss0, logits0 = self._head_loss(n0_full, lab0)
        torch.autograd.backward(loss0 * 0.5)
        d_n0_loc = n0_full.grad[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].contiguous()
        loss0_val = loss0.detach().float()
        logits0_out = logits0.detach() if return_logits else None
        del loss0, logits0, n0_full
        torch.autograd.backward(n0_loc, d_n0_loc)
        d_res0 = h0_sum_leaf.grad.unsqueeze(2).expand(-1, -1, N, -1).contiguous()
        del n0_loc, d_n0_loc, h0_sum_leaf
        d_sub0_last, d_gr0, d_gp0 = ext.post_res_mix_sparse_restore_bwd_cuda(
            res0_buf, old4_0_last, sub0_loc_last, gr0_cur, gp0_cur, d_res0, True, *upd_last
        )
        d_bb0_raw, ev_bo0 = _launch_comm(
            d_sub0_last, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[self.num_subs - 1][0]
        )
        old4_0_bwd = old4_0_last
        del old4_0_last, sub0_loc_last, d_sub0_last, gr0_cur, gp0_cur

        n1_full = _wait_comm(n1_full_raw, ev_ex1, cs).detach().requires_grad_(True)
        loss1, logits1 = self._head_loss(n1_full, lab1)
        torch.autograd.backward(loss1 * 0.5)
        d_n1_loc = n1_full.grad[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].contiguous()
        loss1_val = loss1.detach().float()
        logits1_out = logits1.detach() if return_logits else None
        del loss1, logits1, n1_full
        torch.autograd.backward(n1_loc, d_n1_loc)
        d_res1 = h1_sum_leaf.grad.unsqueeze(2).expand(-1, -1, N, -1).contiguous()
        del n1_loc, d_n1_loc, h1_sum_leaf
        d_sub1_last, d_gr1, d_gp1 = ext.post_res_mix_sparse_restore_bwd_cuda(
            res1_buf, old4_1_last, sub1_loc_last, gr1_cur, gp1_cur, d_res1, True, *upd_last
        )
        d_bb1_raw, ev_bo1 = _launch_comm(
            d_sub1_last, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[self.num_subs - 1][1]
        )
        old4_1_bwd = old4_1_last
        del old4_1_last, sub1_loc_last, d_sub1_last, gr1_cur, gp1_cur

        total_loss = 0.5 * (loss0_val + loss1_val)
        full_logits = torch.cat([logits0_out, logits1_out], dim=0) if return_logits else None

        pending_sp_syncs = []
        ev_dw0_r, ev_dw0_d = self._ev_dw[0]
        ev_dw1_r, ev_dw1_d = self._ev_dw[1]

        # ---- Reverse 4-step symmetric ping-pong backward ----
        for l in range(self.num_subs - 1, -1, -1):
            hs0_full, bb0, hs1_full, bb1 = bb_tape.pop()

            d_bb0 = _wait_comm(d_bb0_raw, ev_bo0, cs)
            torch.autograd.backward(bb0, d_bb0)
            d_hs0_raw, ev_bi0 = _launch_comm(hs0_full.grad, self.comm_in_bwd, cs, ms, *self._ev_bwd_in[l][0])
            del bb0, d_bb0, hs0_full

            d_bb1 = _wait_comm(d_bb1_raw, ev_bo1, cs)
            torch.autograd.backward(bb1, d_bb1)
            d_hs1_raw, ev_bi1 = _launch_comm(hs1_full.grad, self.comm_in_bwd, cs, ms, *self._ev_bwd_in[l][1])
            del bb1, d_bb1, hs1_full

            ps0, ps1 = pre_tape.pop()
            upd_l = self._sub_upd[l]
            u0, u1, u2, u3 = upd_l
            ln_w, gpre_w, gpr_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = self._pre_params[l]
            with torch.no_grad():
                ln_2d = ln_w.view(N, h_dim)
                ln_sel = torch.cat([ln_2d[u0], ln_2d[u1], ln_2d[u2], ln_2d[u3]], dim=0)
                W_pre = gpre_w * ln_w.unsqueeze(0)
                W_pr = gpr_w * ln_sel.unsqueeze(0)
                if gpre_w.grad is None:
                    gpre_w.grad = torch.zeros_like(gpre_w)
                if gpr_w.grad is None:
                    gpr_w.grad = torch.zeros_like(gpr_w)
                if ln_w.grad is None:
                    ln_w.grad = torch.zeros_like(ln_w)

            if l > 0:
                old4_0, sub0_loc, gr0_p, gp0_p, old4_1, sub1_loc, gr1_p, gp1_p = post_tape.pop()
                upd_p = self._sub_upd[l - 1]

            # ---- mb0: Pre_l_bwd(0) + async dW(0) overlapped with fused Triton d_res(0) ----
            d_hs0_loc = _wait_comm(d_hs0_raw, ev_bi0, cs)
            with torch.no_grad():
                inv_ln0, raw_pre_u0, raw_pr_u0, g_pre0, g_post0, z_res0, inv_pre0 = ps0
                du0, d_g_pre0, d_rms_w0 = ext.pre_mix_bwd_du_dg_cuda(
                    res0_buf, g_pre0, rms_w, inv_pre0, d_hs0_loc, True
                )
                _accum_grad(rms_w, d_rms_w0)
                (
                    d_b_pre0, d_a_pre0, d_b_post0, d_a_post0, d_b_res0, d_a_res0,
                    d_raw_pre_u0, d_raw_pr_u0, gamma0,
                ) = self._sparse_gates_bwd(
                    d_g_pre0, d_gp0, d_gr0, g_pre0, g_post0, z_res0,
                    raw_pre_u0, raw_pr_u0, inv_ln0, a_pre, a_post, a_res,
                )
                _accum_grad(b_pre, d_b_pre0)
                _accum_grad(a_pre, d_a_pre0)
                _accum_grad(b_post, d_b_post0)
                _accum_grad(a_post, d_a_post0)
                _accum_grad(b_res, d_b_res0)
                _accum_grad(a_res, d_a_res0)

                torch.mm(d_raw_pre_u0.t(), res0_buf.reshape(T_loc, D), out=dw_pre_buf)
                torch.mm(d_raw_pr_u0.t(), old4_0_bwd.reshape(T_loc, 4 * h_dim), out=dw_pr_buf)
                pre_mix_dres_add_gamma_addmm_fused_inplace(
                    d_res0, res0_buf, g_pre0, du0, gamma0,
                    d_raw_pre_u0, W_pre, d_raw_pr_u0, W_pr, u0, u1, u2, u3
                )
                del old4_0_bwd, d_hs0_loc, ps0, du0, d_raw_pre_u0, d_raw_pr_u0

                if l > 0:
                    d_sub0, d_gr0, d_gp0 = ext.post_res_mix_sparse_restore_bwd_cuda(
                        res0_buf, old4_0, sub0_loc, gr0_p, gp0_p, d_res0, True, *upd_p
                    )
                    d_bb0_raw, ev_bo0 = _launch_comm(
                        d_sub0, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[l - 1][0]
                    )
                    old4_0_bwd = old4_0
                    del old4_0, sub0_loc, gr0_p, gp0_p, d_sub0
                else:
                    d_slice0 = d_res0.sum(dim=2)
                    d_emb0_raw, ev_em0 = _launch_comm(d_slice0, ag_seq, cs, ms, *self._ev_bwd_out[self.num_subs][0])
                    del d_res0, res0_buf

            # ---- mb1: Pre_l_bwd(1) + async dW(1)+fused accum overlapped with fused Triton d_res(1) ----
            d_hs1_loc = _wait_comm(d_hs1_raw, ev_bi1, cs)
            with torch.no_grad():
                inv_ln1, raw_pre_u1, raw_pr_u1, g_pre1, g_post1, z_res1, inv_pre1 = ps1
                du1, d_g_pre1, d_rms_w1 = ext.pre_mix_bwd_du_dg_cuda(
                    res1_buf, g_pre1, rms_w, inv_pre1, d_hs1_loc, True
                )
                _accum_grad(rms_w, d_rms_w1)
                (
                    d_b_pre1, d_a_pre1, d_b_post1, d_a_post1, d_b_res1, d_a_res1,
                    d_raw_pre_u1, d_raw_pr_u1, gamma1,
                ) = self._sparse_gates_bwd(
                    d_g_pre1, d_gp1, d_gr1, g_pre1, g_post1, z_res1,
                    raw_pre_u1, raw_pr_u1, inv_ln1, a_pre, a_post, a_res,
                )
                _accum_grad(b_pre, d_b_pre1)
                _accum_grad(a_pre, d_a_pre1)
                _accum_grad(b_post, d_b_post1)
                _accum_grad(a_post, d_a_post1)
                _accum_grad(b_res, d_b_res1)
                _accum_grad(a_res, d_a_res1)

                dw_pre_buf.addmm_(d_raw_pre_u1.t(), res1_buf.reshape(T_loc, D))
                dw_pr_buf.addmm_(d_raw_pr_u1.t(), old4_1_bwd.reshape(T_loc, 4 * h_dim))
                ext.accum_gate_grad_and_dln_cuda(dw_pre_buf, gpre_w, ln_w, gpre_w.grad, ln_w.grad)
                ext.accum_gate_grad_and_dln_sparse_cuda(
                    dw_pr_buf, gpr_w, ln_w, gpr_w.grad, ln_w.grad, u0, u1, u2, u3
                )
                pre_mix_dres_add_gamma_addmm_fused_inplace(
                    d_res1, res1_buf, g_pre1, du1, gamma1,
                    d_raw_pre_u1, W_pre, d_raw_pr_u1, W_pr, u0, u1, u2, u3
                )
                del old4_1_bwd, d_hs1_loc, ps1, du1, d_raw_pre_u1, d_raw_pr_u1, W_pre, W_pr, ln_sel

                if l > 0:
                    d_sub1, d_gr1, d_gp1 = ext.post_res_mix_sparse_restore_bwd_cuda(
                        res1_buf, old4_1, sub1_loc, gr1_p, gp1_p, d_res1, True, *upd_p
                    )
                    d_bb1_raw, ev_bo1 = _launch_comm(
                        d_sub1, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[l - 1][1]
                    )
                    old4_1_bwd = old4_1
                    del old4_1, sub1_loc, gr1_p, gp1_p, d_sub1
                else:
                    d_slice1 = d_res1.sum(dim=2)
                    d_emb1_raw, ev_em1 = _launch_comm(d_slice1, ag_seq, cs, ms, *self._ev_bwd_out[self.num_subs][1])
                    del d_res1, res1_buf

            if l > 0:
                self._launch_sp_bucket(l, cs, sp_s, pending_sp_syncs)
            else:
                self._launch_sp_bucket(0, cs, sp_s, pending_sp_syncs)
                d_emb0 = _wait_comm(d_emb0_raw, ev_em0, cs)
                torch.autograd.backward(emb0, d_emb0)
                d_emb1 = _wait_comm(d_emb1_raw, ev_em1, cs)
                torch.autograd.backward(emb1, d_emb1)

        if self._graph_mode and self._p2p_dma is not None:
            ev_r, ev_d = self._ev_p2p_rst
            ev_r.record(cs)
            with torch.cuda.stream(ms):
                ms.wait_event(ev_r)
                self._p2p_dma.reset_graph_step()
                ev_d.record(ms)
            cs.wait_event(ev_d)

        for _entries, ev_d in pending_sp_syncs:
            cs.wait_event(ev_d)
        if sync_ctrl is not None:
            sync_ctrl["defer"] = False

        if self._graph_mode:
            return total_loss.detach(), full_logits
        return total_loss.item(), full_logits

    def forward_backward(
        self,
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        return_logits: bool = False,
        sync_sp_grads: bool = True,
    ):
        """Runs exact 2-microbatch ping-pong forward + backward and returns
        (total_loss_float_or_tensor, full_logits_or_None).
        Set sync_sp_grads=False on intermediate gradient-accumulation micro-steps
        and sync_sp_grads=True on the final micro-step before optimizer.step()."""
        if input_ids.shape[0] < 2 or input_ids.shape[0] % 2 != 0:
            raise ValueError(f"two_mb_overlap requires even batch_size >= 2, got {input_ids.shape[0]}")
        self._sync_sp_grads_cur = bool(sync_sp_grads)
        try:
            if self.is_sparse:
                return self._forward_backward_sparse(input_ids, labels, return_logits=return_logits)
            if self.is_tphc4_inplace:
                return self._forward_backward_tphc4_inplace(input_ids, labels, return_logits=return_logits)
            return self._forward_backward_dense_body(input_ids, labels, return_logits=return_logits)
        finally:
            self._sync_sp_grads_cur = True

    def _forward_backward_dense_body(self, input_ids: torch.Tensor, labels: torch.Tensor, return_logits: bool = False):

        cs = torch.cuda.current_stream()
        ms = self.comm_stream
        sp_s = self.sp_sync_stream
        m = self.model.model
        exit_w = m.norm.weight

        # Defer per-param SP grad sync hooks; we launch async bucketed AllReduces during backward
        sync_ctrl = getattr(self.model, "_sp_grad_sync_ctrl", None)
        if sync_ctrl is not None:
            sync_ctrl["defer"] = True
        self._prefill_w_folded = None
        self._prepare_sp_grad_buckets()

        ids0, ids1 = input_ids.chunk(2, dim=0)
        lab0, lab1 = labels.chunk(2, dim=0)

        emb0 = m.embed_tokens(ids0)
        emb1 = m.embed_tokens(ids1)
        b_mb, s, h_dim = emb0.shape
        s_loc = s // self.tp

        # Lazily ensure P2P DMA ring buffer fits (b_mb, s, h_dim)
        self._ensure_p2p_dma(b_mb * s * h_dim * emb0.element_size())
        ag_seq = self._ag_seq

        pos_ids = torch.arange(0, s, device=emb0.device).unsqueeze(0)
        cos, sin = m.rotary_emb(emb0, pos_ids)

        h0_s = emb0[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].detach()
        h1_s = emb1[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].detach()
        if self.num_streams > 1:
            h0 = h0_s.unsqueeze(2).expand(-1, -1, self.num_streams, -1).contiguous()
            h1 = h1_s.unsqueeze(2).expand(-1, -1, self.num_streams, -1).contiguous()
        else:
            h0 = h0_s.contiguous()
            h1 = h1_s.contiguous()

        # ---- Stage 0 entry: Pre_0(0) -> CommIn_0(0); Pre_0(1) -> CommIn_0(1) ----
        h0_pre0_leaf = h0.requires_grad_(True)
        if self.has_gates:
            if self.is_sparse:
                h0_p, hs0_loc, gp0, gr0 = self._pre0_fn(h0_pre0_leaf, *self._sub_upd[0], *self._pre_params[0])
            else:
                h0_p, hs0_loc, gp0, gr0 = self._pre0_fn(h0_pre0_leaf, *self._pre_params[0])
        else:
            hs0_loc = self._pre0_fn(h0_pre0_leaf, *self._pre_params[0])
            h0_p = gp0 = gr0 = None
        hs0_full_raw, ev_in0 = _launch_comm(hs0_loc.detach(), self.comm_in, cs, ms, *self._ev_fwd_in[0][0])

        h1_pre0_leaf = h1.requires_grad_(True)
        if self.has_gates:
            if self.is_sparse:
                h1_p, hs1_loc, gp1, gr1 = self._pre0_fn(h1_pre0_leaf, *self._sub_upd[0], *self._pre_params[0])
            else:
                h1_p, hs1_loc, gp1, gr1 = self._pre0_fn(h1_pre0_leaf, *self._pre_params[0])
        else:
            hs1_loc = self._pre0_fn(h1_pre0_leaf, *self._pre_params[0])
            h1_p = gp1 = gr1 = None
        hs1_full_raw, ev_in1 = _launch_comm(hs1_loc.detach(), self.comm_in, cs, ms, *self._ev_fwd_in[0][1])

        pre0_tape = (h0_pre0_leaf, h0_p, hs0_loc, gp0, gr0, h1_pre0_leaf, h1_p, hs1_loc, gp1, gr1)
        hs0_loc_prev, hs1_loc_prev = hs0_loc, hs1_loc

        res0_cur = h0
        res1_cur = h1
        gp0_cur, gr0_cur = gp0, gr0
        gp1_cur, gr1_cur = gp1, gr1

        bb_tape = []        # per sublayer l = 0..L-1
        post_pre_tape = []  # per transition l = 0..L-2

        # ---- Steady-state forward loop: 4-step symmetric ping-pong ----
        for l in range(self.num_subs):
            bb_w = self._bb_params[l]
            is_attn = self._is_attn[l]

            # 1. Backbone_l(0) — overlaps with CommIn_l(1)!
            hs0_full = _wait_comm(hs0_full_raw, ev_in0, cs).detach().requires_grad_(True)
            _free_output_storage(hs0_loc_prev)
            bb0 = self._attn_bb_fn(hs0_full, cos, sin, *bb_w) if is_attn else self._mlp_bb_fn(hs0_full, *bb_w)
            sub0_loc_raw, ev_out0 = _launch_comm(bb0.detach(), self.comm_out, cs, ms, *self._ev_fwd_out[l][0])

            # 2. Backbone_l(1) — overlaps with CommOut_l(0)!
            hs1_full = _wait_comm(hs1_full_raw, ev_in1, cs).detach().requires_grad_(True)
            _free_output_storage(hs1_loc_prev)
            bb1 = self._attn_bb_fn(hs1_full, cos, sin, *bb_w) if is_attn else self._mlp_bb_fn(hs1_full, *bb_w)
            sub1_loc_raw, ev_out1 = _launch_comm(bb1.detach(), self.comm_out, cs, ms, *self._ev_fwd_out[l][1])

            bb_tape.append((hs0_full, bb0, hs1_full, bb1))

            if l < self.num_subs - 1:
                next_pre_w = self._pre_params[l + 1]

                # 3. Fused Post_l + Pre_{l+1}(0) — overlaps with CommOut_l(1)!
                sub0_loc = _wait_comm(sub0_loc_raw, ev_out0, cs).detach().requires_grad_(True)
                _free_output_storage(bb0)
                res0_leaf = res0_cur.detach().requires_grad_(True)
                if self.has_gates:
                    gr0_leaf = gr0_cur.detach().requires_grad_(True)
                    gp0_leaf = gp0_cur.detach().requires_grad_(True)
                    if self.is_sparse:
                        h0_n, hs0_loc_n, gp0_n, gr0_n = self._post_pre_fn(
                            res0_leaf, sub0_loc, gr0_leaf, gp0_leaf,
                            *self._sub_upd[l], *self._sub_upd[l + 1], *next_pre_w,
                        )
                    else:
                        h0_n, hs0_loc_n, gp0_n, gr0_n = self._post_pre_fn(
                            res0_leaf, sub0_loc, gr0_leaf, gp0_leaf, *next_pre_w
                        )
                else:
                    gr0_leaf = gp0_leaf = gp0_n = gr0_n = None
                    h0_n, hs0_loc_n = self._post_pre_fn(res0_leaf, sub0_loc, *next_pre_w)
                hs0_full_raw, ev_in0 = _launch_comm(
                    hs0_loc_n.detach(), self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][0]
                )

                # 4. Fused Post_l + Pre_{l+1}(1) — overlaps with CommIn_{l+1}(0)!
                sub1_loc = _wait_comm(sub1_loc_raw, ev_out1, cs).detach().requires_grad_(True)
                _free_output_storage(bb1)
                res1_leaf = res1_cur.detach().requires_grad_(True)
                if self.has_gates:
                    gr1_leaf = gr1_cur.detach().requires_grad_(True)
                    gp1_leaf = gp1_cur.detach().requires_grad_(True)
                    if self.is_sparse:
                        h1_n, hs1_loc_n, gp1_n, gr1_n = self._post_pre_fn(
                            res1_leaf, sub1_loc, gr1_leaf, gp1_leaf,
                            *self._sub_upd[l], *self._sub_upd[l + 1], *next_pre_w,
                        )
                    else:
                        h1_n, hs1_loc_n, gp1_n, gr1_n = self._post_pre_fn(
                            res1_leaf, sub1_loc, gr1_leaf, gp1_leaf, *next_pre_w
                        )
                else:
                    gr1_leaf = gp1_leaf = gp1_n = gr1_n = None
                    h1_n, hs1_loc_n = self._post_pre_fn(res1_leaf, sub1_loc, *next_pre_w)
                hs1_full_raw, ev_in1 = _launch_comm(
                    hs1_loc_n.detach(), self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][1]
                )

                post_pre_tape.append((
                    res0_leaf, sub0_loc, gr0_leaf, gp0_leaf, h0_n, hs0_loc_n, gp0_n, gr0_n,
                    res1_leaf, sub1_loc, gr1_leaf, gp1_leaf, h1_n, hs1_loc_n, gp1_n, gr1_n,
                ))
                res0_cur, gp0_cur, gr0_cur = h0_n, gp0_n, gr0_n
                res1_cur, gp1_cur, gr1_cur = h1_n, gp1_n, gr1_n
                hs0_loc_prev, hs1_loc_prev = hs0_loc_n, hs1_loc_n
            else:
                # Final sublayer L-1: Fused Post_{L-1} + ExitNorm -> GatherSeq
                sub0_loc = _wait_comm(sub0_loc_raw, ev_out0, cs).detach().requires_grad_(True)
                _free_output_storage(bb0)
                res0_last = res0_cur.detach().requires_grad_(True)
                if self.has_gates:
                    gr0_last = gr0_cur.detach().requires_grad_(True)
                    gp0_last = gp0_cur.detach().requires_grad_(True)
                    if self.is_sparse:
                        n0_loc = self._post_exit_fn(
                            res0_last, sub0_loc, gr0_last, gp0_last, *self._sub_upd[l], exit_w
                        )
                    else:
                        n0_loc = self._post_exit_fn(res0_last, sub0_loc, gr0_last, gp0_last, exit_w)
                else:
                    gr0_last = gp0_last = None
                    n0_loc = self._post_exit_fn(res0_last, sub0_loc, exit_w)
                n0_full_raw, ev_ex0 = _launch_comm(
                    n0_loc.detach(), ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][0]
                )

                sub1_loc = _wait_comm(sub1_loc_raw, ev_out1, cs).detach().requires_grad_(True)
                _free_output_storage(bb1)
                res1_last = res1_cur.detach().requires_grad_(True)
                if self.has_gates:
                    gr1_last = gr1_cur.detach().requires_grad_(True)
                    gp1_last = gp1_cur.detach().requires_grad_(True)
                    if self.is_sparse:
                        n1_loc = self._post_exit_fn(
                            res1_last, sub1_loc, gr1_last, gp1_last, *self._sub_upd[l], exit_w
                        )
                    else:
                        n1_loc = self._post_exit_fn(res1_last, sub1_loc, gr1_last, gp1_last, exit_w)
                else:
                    gr1_last = gp1_last = None
                    n1_loc = self._post_exit_fn(res1_last, sub1_loc, exit_w)
                n1_full_raw, ev_ex1 = _launch_comm(
                    n1_loc.detach(), ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][1]
                )

        # ---- Head + CE loss + Head_bwd + PostExit_bwd (mb0 frees logits0 before mb1!) ----
        n0_full = _wait_comm(n0_full_raw, ev_ex0, cs).detach().requires_grad_(True)
        loss0, logits0 = self._head_loss(n0_full, lab0)
        torch.autograd.backward(loss0 * 0.5)
        d_n0_loc = n0_full.grad[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].contiguous()
        loss0_val = loss0.detach().float()
        logits0_out = logits0.detach() if return_logits else None
        del loss0, logits0, n0_full
        torch.autograd.backward(n0_loc, d_n0_loc)
        del n0_loc, d_n0_loc
        d_bb0_raw, ev_bo0 = _launch_comm(
            sub0_loc.grad, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[self.num_subs - 1][0]
        )
        d_res0 = res0_last.grad
        d_gp0 = gp0_last.grad if self.has_gates else None
        d_gr0 = gr0_last.grad if self.has_gates else None
        del res0_last, sub0_loc, gp0_last, gr0_last

        n1_full = _wait_comm(n1_full_raw, ev_ex1, cs).detach().requires_grad_(True)
        loss1, logits1 = self._head_loss(n1_full, lab1)
        torch.autograd.backward(loss1 * 0.5)
        d_n1_loc = n1_full.grad[:, self.rank * s_loc : (self.rank + 1) * s_loc, :].contiguous()
        loss1_val = loss1.detach().float()
        logits1_out = logits1.detach() if return_logits else None
        del loss1, logits1, n1_full
        torch.autograd.backward(n1_loc, d_n1_loc)
        del n1_loc, d_n1_loc
        d_bb1_raw, ev_bo1 = _launch_comm(
            sub1_loc.grad, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[self.num_subs - 1][1]
        )
        d_res1 = res1_last.grad
        d_gp1 = gp1_last.grad if self.has_gates else None
        d_gr1 = gr1_last.grad if self.has_gates else None
        del res1_last, sub1_loc, gp1_last, gr1_last

        total_loss = 0.5 * (loss0_val + loss1_val)
        full_logits = torch.cat([logits0_out, logits1_out], dim=0) if return_logits else None

        pending_sp_syncs = []

        # ---- Reverse 4-step symmetric ping-pong backward ----
        for l in range(self.num_subs - 1, -1, -1):
            hs0_full, bb0, hs1_full, bb1 = bb_tape.pop()

            # 1. Backbone_l_bwd(0) — overlaps with CommOut_l_bwd(1)!
            d_bb0 = _wait_comm(d_bb0_raw, ev_bo0, cs)
            torch.autograd.backward(bb0, d_bb0)
            d_hs0_raw, ev_bi0 = _launch_comm(hs0_full.grad, self.comm_in_bwd, cs, ms, *self._ev_bwd_in[l][0])
            del bb0, d_bb0, hs0_full

            # 2. Backbone_l_bwd(1) — overlaps with CommIn_l_bwd(0)!
            d_bb1 = _wait_comm(d_bb1_raw, ev_bo1, cs)
            torch.autograd.backward(bb1, d_bb1)
            d_hs1_raw, ev_bi1 = _launch_comm(hs1_full.grad, self.comm_in_bwd, cs, ms, *self._ev_bwd_in[l][1])
            del bb1, d_bb1, hs1_full

            if l > 0:
                (
                    res0_leaf, sub0_loc, gr0_leaf, gp0_leaf, h0_n, hs0_loc_n, gp0_n, gr0_n,
                    res1_leaf, sub1_loc, gr1_leaf, gp1_leaf, h1_n, hs1_loc_n, gp1_n, gr1_n,
                ) = post_pre_tape.pop()

                # 3. Fused (Pre_l + Post_{l-1})_bwd(0) — overlaps with CommIn_l_bwd(1)!
                d_hs0_loc = _wait_comm(d_hs0_raw, ev_bi0, cs)
                if self.has_gates:
                    torch.autograd.backward(
                        [h0_n, hs0_loc_n, gp0_n, gr0_n], [d_res0, d_hs0_loc, d_gp0, d_gr0]
                    )
                else:
                    torch.autograd.backward([h0_n, hs0_loc_n], [d_res0, d_hs0_loc])
                d_bb0_raw, ev_bo0 = _launch_comm(
                    sub0_loc.grad, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[l - 1][0]
                )
                d_res0 = res0_leaf.grad
                d_gp0 = gp0_leaf.grad if self.has_gates else None
                d_gr0 = gr0_leaf.grad if self.has_gates else None
                del res0_leaf, sub0_loc, gr0_leaf, gp0_leaf, h0_n, hs0_loc_n, gp0_n, gr0_n, d_hs0_loc

                # 4. Fused (Pre_l + Post_{l-1})_bwd(1) — overlaps with CommOut_{l-1}_bwd(0)!
                d_hs1_loc = _wait_comm(d_hs1_raw, ev_bi1, cs)
                if self.has_gates:
                    torch.autograd.backward(
                        [h1_n, hs1_loc_n, gp1_n, gr1_n], [d_res1, d_hs1_loc, d_gp1, d_gr1]
                    )
                else:
                    torch.autograd.backward([h1_n, hs1_loc_n], [d_res1, d_hs1_loc])
                d_bb1_raw, ev_bo1 = _launch_comm(
                    sub1_loc.grad, self.comm_out_bwd, cs, ms, *self._ev_bwd_out[l - 1][1]
                )
                d_res1 = res1_leaf.grad
                d_gp1 = gp1_leaf.grad if self.has_gates else None
                d_gr1 = gr1_leaf.grad if self.has_gates else None
                del res1_leaf, sub1_loc, gr1_leaf, gp1_leaf, h1_n, hs1_loc_n, gp1_n, gr1_n, d_hs1_loc

                # Launch async SP grad AllReduce bucket as soon as this block finishes!
                self._launch_sp_bucket(l, cs, sp_s, pending_sp_syncs)
            else:
                # l == 0: Pre_0_bwd + Entry Embed AG
                h0_pre0_leaf, h0_p, hs0_loc, gp0, gr0, h1_pre0_leaf, h1_p, hs1_loc, gp1, gr1 = pre0_tape
                del pre0_tape

                d_hs0_loc = _wait_comm(d_hs0_raw, ev_bi0, cs)
                if self.has_gates:
                    torch.autograd.backward([h0_p, hs0_loc, gp0, gr0], [d_res0, d_hs0_loc, d_gp0, d_gr0])
                    d_h0 = h0_pre0_leaf.grad
                else:
                    torch.autograd.backward(hs0_loc, d_hs0_loc)
                    d_h0 = h0_pre0_leaf.grad + d_res0
                d_slice0 = d_h0.sum(dim=2) if self.num_streams > 1 else d_h0
                d_emb0_raw, ev_em0 = _launch_comm(d_slice0, ag_seq, cs, ms, *self._ev_bwd_out[self.num_subs][0])

                d_hs1_loc = _wait_comm(d_hs1_raw, ev_bi1, cs)
                if self.has_gates:
                    torch.autograd.backward([h1_p, hs1_loc, gp1, gr1], [d_res1, d_hs1_loc, d_gp1, d_gr1])
                    d_h1 = h1_pre0_leaf.grad
                else:
                    torch.autograd.backward(hs1_loc, d_hs1_loc)
                    d_h1 = h1_pre0_leaf.grad + d_res1
                d_slice1 = d_h1.sum(dim=2) if self.num_streams > 1 else d_h1
                d_emb1_raw, ev_em1 = _launch_comm(d_slice1, ag_seq, cs, ms, *self._ev_bwd_out[self.num_subs][1])

                # Final SP grad bucket overlaps with Entry Embed AG + emb0/emb1 backward!
                self._launch_sp_bucket(0, cs, sp_s, pending_sp_syncs)

                d_emb0 = _wait_comm(d_emb0_raw, ev_em0, cs)
                torch.autograd.backward(emb0, d_emb0)
                d_emb1 = _wait_comm(d_emb1_raw, ev_em1, cs)
                torch.autograd.backward(emb1, d_emb1)

        # ---- Wait for any remaining async SP grad AllReduce buckets ----
        if self._graph_mode and self._p2p_dma is not None:
            ev_r, ev_d = self._ev_p2p_rst
            ev_r.record(cs)
            with torch.cuda.stream(ms):
                ms.wait_event(ev_r)
                self._p2p_dma.reset_graph_step()
                ev_d.record(ms)
            cs.wait_event(ev_d)

        for _flats, ev_d in pending_sp_syncs:
            cs.wait_event(ev_d)
        if sync_ctrl is not None:
            sync_ctrl["defer"] = False

        if self._graph_mode:
            return total_loss.detach(), full_logits
        return total_loss.item(), full_logits

    def _ensure_prefill_folded_weights(self) -> list[torch.Tensor]:
        """Pre-fold ln_w into gate weights once for 4-GPU eval/Prefill:
          - Sparse TPHC8/16: W_comb = [W_pre; W_pr_scattered] (1 GEMM, zero old4 / next_old4!)
          - Dense TPHC4: W_all = gate_w * ln_w."""
        if self._prefill_w_folded is not None:
            return self._prefill_w_folded
        N = self._N
        H = int(self.cfg.hidden_size)
        folded = []
        with torch.no_grad():
            if self.is_sparse:
                for l, p in enumerate(self._pre_params):
                    ln_w, gpre_w, gpr_w = p[0], p[1], p[2]
                    u0, u1, u2, u3 = self._sub_upd[l]
                    ln_2d = ln_w.view(N, H)
                    ln_sel = torch.cat([ln_2d[u0], ln_2d[u1], ln_2d[u2], ln_2d[u3]], dim=0)
                    W_pre = gpre_w * ln_w.unsqueeze(0)
                    W_pr = (gpr_w * ln_sel.unsqueeze(0)).view(32, 4, H)
                    W_comb = torch.zeros((4 * N + 32, N * H), dtype=W_pre.dtype, device=W_pre.device)
                    W_comb[: 4 * N].copy_(W_pre)
                    W_pr_dst = W_comb[4 * N :].view(32, N, H)
                    W_pr_dst[:, u0, :].copy_(W_pr[:, 0, :])
                    W_pr_dst[:, u1, :].copy_(W_pr[:, 1, :])
                    W_pr_dst[:, u2, :].copy_(W_pr[:, 2, :])
                    W_pr_dst[:, u3, :].copy_(W_pr[:, 3, :])
                    folded.append(W_comb.contiguous())
            else:
                for p in self._pre_params:
                    folded.append((p[1] * p[0].unsqueeze(0)).contiguous())
        self._prefill_w_folded = folded
        return folded

    def ensure_kv_cache(self, batch_size: int, max_cache_len: int, dtype: torch.dtype, device: torch.device):
        """Pre-allocate static [num_layers, B, n_kv_local, max_cache_len, head_dim] K/V buffers
        for zero-4D-mask, FlashAttention-2 & CUDAGraph compatible Prefill KV writing."""
        num_layers = self.num_subs // 2
        shape = (num_layers, batch_size, self._n_kv_local, max_cache_len, self._head_dim)
        if self._kv_k is None or self._kv_shape != shape or self._kv_k.dtype != dtype or self._kv_k.device != device:
            self._kv_k = torch.empty(shape, dtype=dtype, device=device)
            self._kv_v = torch.empty(shape, dtype=dtype, device=device)
            self._kv_shape = shape
        return self._kv_k, self._kv_v

    def _forward_only_tphc4(self, input_ids: torch.Tensor, kv_cache: bool = False, max_cache_len: int = 0) -> torch.Tensor:
        """Pure-forward 2-microbatch ping-pong Prefill for dense TPHC4 using statically
        pre-folded W_all + Zero-SM P2P DMA + CUDAGraph."""
        with torch.no_grad():
            cs = torch.cuda.current_stream()
            ms = self.comm_stream
            m = self.model.model
            exit_w = m.norm.weight
            ext = self._hc_ext
            eps_ln = self._eps_ln
            eps_rms = self._eps_rms
            folded_w = self._ensure_prefill_folded_weights()

            ids0, ids1 = input_ids.chunk(2, dim=0)
            emb0 = m.embed_tokens(ids0)
            emb1 = m.embed_tokens(ids1)
            b_mb, s, h_dim = emb0.shape
            s_loc = s // self.tp
            T_loc = b_mb * s_loc
            D = 4 * h_dim

            self._ensure_p2p_dma(b_mb * s * h_dim * emb0.element_size())
            ag_seq = self._ag_seq

            pos_ids = torch.arange(0, s, device=emb0.device).unsqueeze(0)
            cos, sin = m.rotary_emb(emb0, pos_ids)

            e0_loc = emb0[:, self.rank * s_loc : (self.rank + 1) * s_loc, :]
            e1_loc = emb1[:, self.rank * s_loc : (self.rank + 1) * s_loc, :]
            res0_cur = e0_loc.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
            res1_cur = e1_loc.unsqueeze(2).expand(-1, -1, 4, -1).contiguous()
            inv0_cur = torch.rsqrt(e0_loc.float().pow(2).mean(dim=-1) + eps_ln)
            inv1_cur = torch.rsqrt(e1_loc.float().pow(2).mean(dim=-1) + eps_ln)

            p0 = self._pre_params[0]
            hs0_loc, gp0_cur, gr0_cur, _ = self._tphc4_pre_fwd(res0_cur, inv0_cur, p0, folded_w[0])
            hs0_full_raw, ev_in0 = _launch_comm(hs0_loc, self.comm_in, cs, ms, *self._ev_fwd_in[0][0])

            hs1_loc, gp1_cur, gr1_cur, _ = self._tphc4_pre_fwd(res1_cur, inv1_cur, p0, folded_w[0])
            hs1_full_raw, ev_in1 = _launch_comm(hs1_loc, self.comm_in, cs, ms, *self._ev_fwd_in[0][1])

            if kv_cache:
                kv_k, kv_v = self.ensure_kv_cache(2 * b_mb, max_cache_len or s, emb0.dtype, emb0.device)
            else:
                kv_k = kv_v = None

            for l in range(self.num_subs):
                bb_w = self._bb_params[l]
                is_attn = self._is_attn[l]
                layer_idx = l >> 1

                hs0_full = _wait_comm(hs0_full_raw, ev_in0, cs)
                if is_attn:
                    if kv_k is not None:
                        bb0 = self._attn_bb_kv_fn(
                            hs0_full, cos, sin, *bb_w,
                            kv_k[layer_idx, :b_mb, :, :s, :], kv_v[layer_idx, :b_mb, :, :s, :],
                        )
                    else:
                        bb0 = self._attn_bb_fn(hs0_full, cos, sin, *bb_w)
                else:
                    bb0 = self._mlp_bb_fn(hs0_full, *bb_w)
                sub0_loc_raw, ev_out0 = _launch_comm(bb0, self.comm_out, cs, ms, *self._ev_fwd_out[l][0])

                hs1_full = _wait_comm(hs1_full_raw, ev_in1, cs)
                if is_attn:
                    if kv_k is not None:
                        bb1 = self._attn_bb_kv_fn(
                            hs1_full, cos, sin, *bb_w,
                            kv_k[layer_idx, b_mb:, :, :s, :], kv_v[layer_idx, b_mb:, :, :s, :],
                        )
                    else:
                        bb1 = self._attn_bb_fn(hs1_full, cos, sin, *bb_w)
                else:
                    bb1 = self._mlp_bb_fn(hs1_full, *bb_w)
                sub1_loc_raw, ev_out1 = _launch_comm(bb1, self.comm_out, cs, ms, *self._ev_fwd_out[l][1])

                if l < self.num_subs - 1:
                    next_pre_w = self._pre_params[l + 1]
                    W_n = folded_w[l + 1]

                    sub0_loc = _wait_comm(sub0_loc_raw, ev_out0, cs)
                    res0_cur, inv0_n = ext.post_res_mix_inv_fwd_cuda(res0_cur, sub0_loc, gr0_cur, gp0_cur, True, eps_ln)
                    hs0_loc, gp0_cur, gr0_cur, _ = self._tphc4_pre_fwd(res0_cur, inv0_n, next_pre_w, W_n)
                    hs0_full_raw, ev_in0 = _launch_comm(hs0_loc, self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][0])

                    sub1_loc = _wait_comm(sub1_loc_raw, ev_out1, cs)
                    res1_cur, inv1_n = ext.post_res_mix_inv_fwd_cuda(res1_cur, sub1_loc, gr1_cur, gp1_cur, True, eps_ln)
                    hs1_loc, gp1_cur, gr1_cur, _ = self._tphc4_pre_fwd(res1_cur, inv1_n, next_pre_w, W_n)
                    hs1_full_raw, ev_in1 = _launch_comm(hs1_loc, self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][1])
                else:
                    sub0_loc = _wait_comm(sub0_loc_raw, ev_out0, cs)
                    res0_cur = ext.post_res_mix_fwd_cuda(res0_cur, sub0_loc, gr0_cur, gp0_cur, True)
                    n0_loc = self._exit_norm_fn(res0_cur.sum(dim=-2), exit_w)
                    n0_full_raw, ev_ex0 = _launch_comm(n0_loc, ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][0])

                    sub1_loc = _wait_comm(sub1_loc_raw, ev_out1, cs)
                    res1_cur = ext.post_res_mix_fwd_cuda(res1_cur, sub1_loc, gr1_cur, gp1_cur, True)
                    n1_loc = self._exit_norm_fn(res1_cur.sum(dim=-2), exit_w)
                    n1_full_raw, ev_ex1 = _launch_comm(n1_loc, ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][1])

            n0_full = _wait_comm(n0_full_raw, ev_ex0, cs)
            logits0 = self.model.lm_head(n0_full)
            n1_full = _wait_comm(n1_full_raw, ev_ex1, cs)

            if self._graph_mode and self._p2p_dma is not None:
                ev_r, ev_d = self._ev_p2p_rst
                ev_r.record(cs)
                with torch.cuda.stream(ms):
                    ms.wait_event(ev_r)
                    self._p2p_dma.reset_graph_step()
                    ev_d.record(ms)
                cs.wait_event(ev_d)

            logits1 = self.model.lm_head(n1_full)
            return torch.cat([logits0, logits1], dim=0)

    def _forward_only_sparse(self, input_ids: torch.Tensor, kv_cache: bool = False, max_cache_len: int = 0) -> torch.Tensor:
        """Pure-forward 2-microbatch ping-pong Prefill for sparse TPHC8 / TPHC16:
        Static pre-folded W_comb=[W_pre; W_pr_scattered] (1 GEMM) + zero-old4 in-place
        post_res_mix_sparse_inplace_prefill_inv_cuda + Zero-SM P2P DMA + CUDAGraph."""
        with torch.no_grad():
            cs = torch.cuda.current_stream()
            ms = self.comm_stream
            m = self.model.model
            exit_w = m.norm.weight
            ext = self._hc_ext
            N = self._N
            eps_ln = self._eps_ln
            eps_rms = self._eps_rms
            folded_w = self._ensure_prefill_folded_weights()

            ids0, ids1 = input_ids.chunk(2, dim=0)
            emb0 = m.embed_tokens(ids0)
            emb1 = m.embed_tokens(ids1)
            b_mb, s, h_dim = emb0.shape
            s_loc = s // self.tp
            T_loc = b_mb * s_loc
            D = N * h_dim

            self._ensure_p2p_dma(b_mb * s * h_dim * emb0.element_size())
            ag_seq = self._ag_seq

            pos_ids = torch.arange(0, s, device=emb0.device).unsqueeze(0)
            cos, sin = m.rotary_emb(emb0, pos_ids)

            e0_loc = emb0[:, self.rank * s_loc : (self.rank + 1) * s_loc, :]
            e1_loc = emb1[:, self.rank * s_loc : (self.rank + 1) * s_loc, :]
            res0_buf = e0_loc.unsqueeze(2).expand(-1, -1, N, -1).contiguous()
            res1_buf = e1_loc.unsqueeze(2).expand(-1, -1, N, -1).contiguous()
            sum_sq0 = (e0_loc.float().pow(2).sum(dim=-1, dtype=torch.float64) * float(N)).reshape(T_loc).contiguous()
            sum_sq1 = (e1_loc.float().pow(2).sum(dim=-1, dtype=torch.float64) * float(N)).reshape(T_loc).contiguous()
            inv0_0 = torch.rsqrt((sum_sq0 / float(D)).float() + eps_ln).view(b_mb, s_loc)
            inv1_0 = torch.rsqrt((sum_sq1 / float(D)).float() + eps_ln).view(b_mb, s_loc)

            def _pre_comb(res_buf, inv_ln, pre_p, W_comb):
                _ln_w, _gpre, _gpr, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = pre_p
                raw_comb = F.linear(res_buf.reshape(T_loc, D), W_comb)
                raw_pre_u, raw_pr_u = raw_comb.split([4 * N, 32], dim=-1)
                g_pre, g_post, g_res, _ = self._sparse_gates_fwd(
                    raw_pre_u, raw_pr_u, inv_ln, b_pre, b_post, b_res, a_pre, a_post, a_res
                )
                hs_loc, _ = ext.pre_mix_rmsnorm_fwd_cuda(res_buf, g_pre, rms_w, eps_rms, True)
                return hs_loc, g_post, g_res

            hs0_loc, gp0_cur, gr0_cur = _pre_comb(res0_buf, inv0_0, self._pre_params[0], folded_w[0])
            hs0_full_raw, ev_in0 = _launch_comm(hs0_loc, self.comm_in, cs, ms, *self._ev_fwd_in[0][0])

            hs1_loc, gp1_cur, gr1_cur = _pre_comb(res1_buf, inv1_0, self._pre_params[0], folded_w[0])
            hs1_full_raw, ev_in1 = _launch_comm(hs1_loc, self.comm_in, cs, ms, *self._ev_fwd_in[0][1])

            if kv_cache:
                kv_k, kv_v = self.ensure_kv_cache(2 * b_mb, max_cache_len or s, emb0.dtype, emb0.device)
            else:
                kv_k = kv_v = None

            for l in range(self.num_subs):
                bb_w = self._bb_params[l]
                is_attn = self._is_attn[l]
                layer_idx = l >> 1

                hs0_full = _wait_comm(hs0_full_raw, ev_in0, cs)
                if is_attn:
                    if kv_k is not None:
                        bb0 = self._attn_bb_kv_fn(
                            hs0_full, cos, sin, *bb_w,
                            kv_k[layer_idx, :b_mb, :, :s, :], kv_v[layer_idx, :b_mb, :, :s, :],
                        )
                    else:
                        bb0 = self._attn_bb_fn(hs0_full, cos, sin, *bb_w)
                else:
                    bb0 = self._mlp_bb_fn(hs0_full, *bb_w)
                sub0_loc_raw, ev_out0 = _launch_comm(bb0, self.comm_out, cs, ms, *self._ev_fwd_out[l][0])

                hs1_full = _wait_comm(hs1_full_raw, ev_in1, cs)
                if is_attn:
                    if kv_k is not None:
                        bb1 = self._attn_bb_kv_fn(
                            hs1_full, cos, sin, *bb_w,
                            kv_k[layer_idx, b_mb:, :, :s, :], kv_v[layer_idx, b_mb:, :, :s, :],
                        )
                    else:
                        bb1 = self._attn_bb_fn(hs1_full, cos, sin, *bb_w)
                else:
                    bb1 = self._mlp_bb_fn(hs1_full, *bb_w)
                sub1_loc_raw, ev_out1 = _launch_comm(bb1, self.comm_out, cs, ms, *self._ev_fwd_out[l][1])

                upd_l = self._sub_upd[l]
                if l < self.num_subs - 1:
                    next_pre_w = self._pre_params[l + 1]
                    W_n = folded_w[l + 1]

                    sub0_loc = _wait_comm(sub0_loc_raw, ev_out0, cs)
                    inv0_n = ext.post_res_mix_sparse_inplace_prefill_inv_cuda(
                        res0_buf, sum_sq0, sub0_loc, gr0_cur, gp0_cur, True, eps_ln, *upd_l
                    )
                    hs0_loc, gp0_cur, gr0_cur = _pre_comb(res0_buf, inv0_n, next_pre_w, W_n)
                    hs0_full_raw, ev_in0 = _launch_comm(hs0_loc, self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][0])

                    sub1_loc = _wait_comm(sub1_loc_raw, ev_out1, cs)
                    inv1_n = ext.post_res_mix_sparse_inplace_prefill_inv_cuda(
                        res1_buf, sum_sq1, sub1_loc, gr1_cur, gp1_cur, True, eps_ln, *upd_l
                    )
                    hs1_loc, gp1_cur, gr1_cur = _pre_comb(res1_buf, inv1_n, next_pre_w, W_n)
                    hs1_full_raw, ev_in1 = _launch_comm(hs1_loc, self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][1])
                else:
                    sub0_loc = _wait_comm(sub0_loc_raw, ev_out0, cs)
                    ext.post_res_mix_sparse_inplace_prefill_inv_cuda(
                        res0_buf, sum_sq0, sub0_loc, gr0_cur, gp0_cur, True, 0.0, *upd_l
                    )
                    n0_loc = self._exit_norm_fn(res0_buf.sum(dim=-2), exit_w)
                    n0_full_raw, ev_ex0 = _launch_comm(n0_loc, ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][0])

                    sub1_loc = _wait_comm(sub1_loc_raw, ev_out1, cs)
                    ext.post_res_mix_sparse_inplace_prefill_inv_cuda(
                        res1_buf, sum_sq1, sub1_loc, gr1_cur, gp1_cur, True, 0.0, *upd_l
                    )
                    n1_loc = self._exit_norm_fn(res1_buf.sum(dim=-2), exit_w)
                    n1_full_raw, ev_ex1 = _launch_comm(n1_loc, ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][1])

            n0_full = _wait_comm(n0_full_raw, ev_ex0, cs)
            logits0 = self.model.lm_head(n0_full)
            n1_full = _wait_comm(n1_full_raw, ev_ex1, cs)

            if self._graph_mode and self._p2p_dma is not None:
                ev_r, ev_d = self._ev_p2p_rst
                ev_r.record(cs)
                with torch.cuda.stream(ms):
                    ms.wait_event(ev_r)
                    self._p2p_dma.reset_graph_step()
                    ev_d.record(ms)
                cs.wait_event(ev_d)

            logits1 = self.model.lm_head(n1_full)
            return torch.cat([logits0, logits1], dim=0)

    def forward_only(self, input_ids: torch.Tensor, kv_cache: bool = False, max_cache_len: int = 0) -> torch.Tensor:
        """Pure-forward 2-microbatch ping-pong Prefill (Llama, mHC4, TPHC4/8/16,
        Zero-SM P2P DMA + optional zero-4D-mask static KV write + full CUDAGraph capturable)."""
        if input_ids.shape[0] < 2 or input_ids.shape[0] % 2 != 0:
            raise ValueError(f"two_mb_overlap requires even batch_size >= 2, got {input_ids.shape[0]}")
        if self.is_sparse:
            return self._forward_only_sparse(input_ids, kv_cache=kv_cache, max_cache_len=max_cache_len)
        if self.is_tphc4_inplace:
            return self._forward_only_tphc4(input_ids, kv_cache=kv_cache, max_cache_len=max_cache_len)

        with torch.no_grad():
            cs = torch.cuda.current_stream()
            ms = self.comm_stream
            m = self.model.model
            exit_w = m.norm.weight

            ids0, ids1 = input_ids.chunk(2, dim=0)
            emb0 = m.embed_tokens(ids0)
            emb1 = m.embed_tokens(ids1)
            b_mb, s, h_dim = emb0.shape
            s_loc = s // self.tp

            self._ensure_p2p_dma(b_mb * s * h_dim * emb0.element_size())
            ag_seq = self._ag_seq

            pos_ids = torch.arange(0, s, device=emb0.device).unsqueeze(0)
            cos, sin = m.rotary_emb(emb0, pos_ids)

            h0_s = emb0[:, self.rank * s_loc : (self.rank + 1) * s_loc, :]
            h1_s = emb1[:, self.rank * s_loc : (self.rank + 1) * s_loc, :]
            if self.num_streams > 1:
                res0_cur = h0_s.unsqueeze(2).expand(-1, -1, self.num_streams, -1).contiguous()
                res1_cur = h1_s.unsqueeze(2).expand(-1, -1, self.num_streams, -1).contiguous()
            else:
                res0_cur = h0_s.contiguous()
                res1_cur = h1_s.contiguous()

            if self.has_gates:
                res0_cur, hs0_loc, gp0_cur, gr0_cur = self._pre0_fn(res0_cur, *self._pre_params[0])
            else:
                hs0_loc = self._pre0_fn(res0_cur, *self._pre_params[0])
                gp0_cur = gr0_cur = None
            hs0_full_raw, ev_in0 = _launch_comm(hs0_loc, self.comm_in, cs, ms, *self._ev_fwd_in[0][0])

            if self.has_gates:
                res1_cur, hs1_loc, gp1_cur, gr1_cur = self._pre0_fn(res1_cur, *self._pre_params[0])
            else:
                hs1_loc = self._pre0_fn(res1_cur, *self._pre_params[0])
                gp1_cur = gr1_cur = None
            hs1_full_raw, ev_in1 = _launch_comm(hs1_loc, self.comm_in, cs, ms, *self._ev_fwd_in[0][1])

            if kv_cache:
                kv_k, kv_v = self.ensure_kv_cache(2 * b_mb, max_cache_len or s, emb0.dtype, emb0.device)
            else:
                kv_k = kv_v = None

            for l in range(self.num_subs):
                bb_w = self._bb_params[l]
                is_attn = self._is_attn[l]
                layer_idx = l >> 1

                hs0_full = _wait_comm(hs0_full_raw, ev_in0, cs)
                if is_attn:
                    if kv_k is not None:
                        bb0 = self._attn_bb_kv_fn(
                            hs0_full, cos, sin, *bb_w,
                            kv_k[layer_idx, :b_mb, :, :s, :], kv_v[layer_idx, :b_mb, :, :s, :],
                        )
                    else:
                        bb0 = self._attn_bb_fn(hs0_full, cos, sin, *bb_w)
                else:
                    bb0 = self._mlp_bb_fn(hs0_full, *bb_w)
                sub0_loc_raw, ev_out0 = _launch_comm(bb0, self.comm_out, cs, ms, *self._ev_fwd_out[l][0])

                hs1_full = _wait_comm(hs1_full_raw, ev_in1, cs)
                if is_attn:
                    if kv_k is not None:
                        bb1 = self._attn_bb_kv_fn(
                            hs1_full, cos, sin, *bb_w,
                            kv_k[layer_idx, b_mb:, :, :s, :], kv_v[layer_idx, b_mb:, :, :s, :],
                        )
                    else:
                        bb1 = self._attn_bb_fn(hs1_full, cos, sin, *bb_w)
                else:
                    bb1 = self._mlp_bb_fn(hs1_full, *bb_w)
                sub1_loc_raw, ev_out1 = _launch_comm(bb1, self.comm_out, cs, ms, *self._ev_fwd_out[l][1])

                if l < self.num_subs - 1:
                    next_pre_w = self._pre_params[l + 1]

                    sub0_loc = _wait_comm(sub0_loc_raw, ev_out0, cs)
                    if self.has_gates:
                        res0_cur, hs0_loc_n, gp0_cur, gr0_cur = self._post_pre_fn(
                            res0_cur, sub0_loc, gr0_cur, gp0_cur, *next_pre_w
                        )
                    else:
                        res0_cur, hs0_loc_n = self._post_pre_fn(res0_cur, sub0_loc, *next_pre_w)
                    hs0_full_raw, ev_in0 = _launch_comm(hs0_loc_n, self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][0])

                    sub1_loc = _wait_comm(sub1_loc_raw, ev_out1, cs)
                    if self.has_gates:
                        res1_cur, hs1_loc_n, gp1_cur, gr1_cur = self._post_pre_fn(
                            res1_cur, sub1_loc, gr1_cur, gp1_cur, *next_pre_w
                        )
                    else:
                        res1_cur, hs1_loc_n = self._post_pre_fn(res1_cur, sub1_loc, *next_pre_w)
                    hs1_full_raw, ev_in1 = _launch_comm(hs1_loc_n, self.comm_in, cs, ms, *self._ev_fwd_in[l + 1][1])
                else:
                    sub0_loc = _wait_comm(sub0_loc_raw, ev_out0, cs)
                    if self.has_gates:
                        n0_loc = self._post_exit_fn(res0_cur, sub0_loc, gr0_cur, gp0_cur, exit_w)
                    else:
                        n0_loc = self._post_exit_fn(res0_cur, sub0_loc, exit_w)
                    n0_full_raw, ev_ex0 = _launch_comm(n0_loc, ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][0])

                    sub1_loc = _wait_comm(sub1_loc_raw, ev_out1, cs)
                    if self.has_gates:
                        n1_loc = self._post_exit_fn(res1_cur, sub1_loc, gr1_cur, gp1_cur, exit_w)
                    else:
                        n1_loc = self._post_exit_fn(res1_cur, sub1_loc, exit_w)
                    n1_full_raw, ev_ex1 = _launch_comm(n1_loc, ag_seq, cs, ms, *self._ev_fwd_in[self.num_subs][1])

            n0_full = _wait_comm(n0_full_raw, ev_ex0, cs)
            logits0 = self.model.lm_head(n0_full)
            n1_full = _wait_comm(n1_full_raw, ev_ex1, cs)

            if self._graph_mode and self._p2p_dma is not None:
                ev_r, ev_d = self._ev_p2p_rst
                ev_r.record(cs)
                with torch.cuda.stream(ms):
                    ms.wait_event(ev_r)
                    self._p2p_dma.reset_graph_step()
                    ev_d.record(ms)
                cs.wait_event(ev_d)

            logits1 = self.model.lm_head(n1_full)
            return torch.cat([logits0, logits1], dim=0)
