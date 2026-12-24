"""Single-GPU zero-recompute in-place runner for TPHC4 / TPHC8 / TPHC16 (N in {4, 8, 16}, G=U=4).

Brings the exact v14 in-place CUDA + Hopper Triton TensorCore epilogue pipeline to 1-GPU Prefill & Train:
  - TPHC8 / TPHC16 (sparse, N in {8, 16}):
    * Single mutable N-stream residual buffer res_buf [b, s, N, H] + fp64 sum_sq
    * Prefill: 100% in-place 4-stream update + next_old4 fusion (zero untouched-stream copy, zero gather4)
    * Train: single mutable res_buf + d_res_buf, v11 zero-spill pre_mix_bwd_du_dg_cuda,
      v14 fused Triton TensorCore epilogue pre_mix_dres_add_gamma_addmm_fused_inplace,
      and v14 single-pass accum_gate_grad_and_dln(_sparse)_cuda with persistent dw scratch buffers.
  - TPHC4 (dense, N=4):
    * Single mutable d_res_buf, single-pass in-place pre_mix_rmsnorm_bwd_inplace_cuda (no du),
      v14 zero-du Triton TensorCore epilogue add_gamma_res_addmm_n4_triton (2,632 GB/s),
      in-place post_res_mix_bwd_inplace_cuda, and single-pass accum_gate_grad_and_dln_cuda.
  - 100% capturable inside torch.cuda.CUDAGraph() (--full_cudagraph) and also works in no_cg.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

from .hc_fusion_cuda import _get_ext as _get_hc_ext
from .hc_triton_fused import (
    add_gamma_res_addmm_n4_triton,
    pre_mix_dres_add_gamma_addmm_fused_inplace,
    qkv_split_rope_bhsd,
    qkv_split_rope_bhsd_autograd,
    tma_grouped_gate_up_silu,
    tma_grouped_gate_up_silu_train,
    tma_grouped_gemm,
)
from .modeling_llama_tphc import _BatchedLinearGFFn
from .sinkhorn_cuda import sinkhorn_knopps_cuda


def _accum_grad(p: nn.Parameter, g: torch.Tensor) -> None:
    if p.grad is None:
        p.grad = g.detach().clone()
    else:
        p.grad.add_(g)


def _rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(x.dtype) * weight


class SingleGpuSparseTphcRunner:
    """In-place v14 runner for single-GPU TPHC4 / TPHC8 / TPHC16 (N in {4, 8, 16}, G=U=4)."""

    def __init__(
        self,
        model: nn.Module,
        compile: bool = True,
        compile_mode: str = "default",
    ) -> None:
        self.model = model
        self.cfg = model.config
        if self.cfg.model_type != "tphc-llama":
            raise ValueError(f"SingleGpuSparseTphcRunner requires tphc-llama, got {self.cfg.model_type}")
        if self.cfg.hidden_act != "silu":
            raise ValueError(f"SingleGpuSparseTphcRunner requires hidden_act='silu', got {self.cfg.hidden_act}")

        G = int(self.cfg.num_groups)
        N = int(self.cfg.num_streams)
        U = int(self.cfg.num_updates)
        if not (N in (4, 8, 16) and G == 4 and U == 4):
            raise ValueError(f"SingleGpuSparseTphcRunner requires N in {{4,8,16}}, G=U=4 (got N={N}, G={G}, U={U})")

        l0 = model.model.layers[0]
        self._is_sparse = (N > 4)
        if self._is_sparse:
            if getattr(l0, "gate_pre_w_attn", None) is None:
                raise RuntimeError("prepare_fused_hc(model) must be called before SingleGpuSparseTphcRunner")
        else:
            if not getattr(l0, "_identity_update", False) or getattr(l0, "gate_w_attn", None) is None:
                raise RuntimeError("prepare_fused_hc(model) must be called for dense TPHC4 before SingleGpuSparseTphcRunner")

        if compile:
            mode = "max-autotune-no-cudagraphs" if compile_mode == "max-autotune" else compile_mode
            if mode == "reduce-overhead":
                mode = "default"
            compile_fn = lambda fn: torch.compile(fn, mode=mode)
            torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 32)
        else:
            compile_fn = lambda fn: fn

        self._hc_ext = _get_hc_ext()
        self._G = G
        self._N = N
        self._U = U
        self._H = int(self.cfg.hidden_size)
        self._D = N * self._H
        self._inv_D = 1.0 / float(self._D)
        self._eps_ln = float(l0.layernorm_attn.variance_epsilon)
        self._eps_rms = float(l0.input_layernorm.variance_epsilon)
        self._eps_exit = float(model.model.norm.variance_epsilon)
        self.num_layers = len(model.model.layers)
        self.num_subs = 2 * self.num_layers

        self._dw_all_buf: Optional[torch.Tensor] = None
        self._dw_pre_buf: Optional[torch.Tensor] = None
        self._dw_pr_buf: Optional[torch.Tensor] = None
        self._prefill_w_folded: Optional[list[torch.Tensor]] = None; self._kv_k = None; self._kv_v = None; self._kv_shape = None
        self._head_dim = int(l0.self_attn.head_dim)
        self._scaling = float(l0.self_attn.scaling)
        self._q_size = int(l0.self_attn.q_size)
        self._n_q_g = int(l0.self_attn.per_group_num_attention_heads)
        self._n_kv_g = int(l0.self_attn.per_group_num_key_value_heads)
        self._n_kv_grp = self._n_q_g // self._n_kv_g

        head_dim = int(l0.self_attn.head_dim)
        scaling = float(l0.self_attn.scaling)
        q_size = int(l0.self_attn.q_size)
        kv_size = int(l0.self_attn.kv_size)
        n_q_g = int(l0.self_attn.per_group_num_attention_heads)
        n_kv_g = int(l0.self_attn.per_group_num_key_value_heads)
        n_kv_grp = n_q_g // n_kv_g
        eps_exit = self._eps_exit
        inv_D = self._inv_D

        if self._is_sparse:
            def _sparse_gates_fwd(
                raw_pre_u, raw_pr_u, inv_ln,
                b_pre, b_post, b_res, a_pre, a_post, a_res,
            ):
                b, s = inv_ln.shape
                T = b * s
                inv_cast = inv_ln.reshape(T, 1).to(raw_pre_u.dtype)
                r_pre = (raw_pre_u * inv_cast).view(b, s, G, N)
                raw_pr = (raw_pr_u * inv_cast).view(b, s, U * G + U * U)
                r_post, r_res = raw_pr.split([U * G, U * U], dim=-1)
                g_pre = torch.sigmoid(a_pre * r_pre + b_pre)
                g_post = torch.sigmoid(a_post * r_post.view(b, s, U, G) + b_post)
                z_res = a_res * r_res.view(b, s, U, U) + b_res
                g_res = sinkhorn_knopps_cuda(z_res)
                return g_pre, g_post, g_res, z_res

            def _sparse_gates_bwd(
                d_g_pre, d_g_post, d_g_res, g_pre, g_post, z_res,
                raw_pre_u, raw_pr_u, inv_ln, a_pre, a_post, a_res,
            ):
                b, s = inv_ln.shape
                T = b * s
                dtype = raw_pre_u.dtype
                inv_1d = inv_ln.reshape(T)
                inv_cast = inv_1d.unsqueeze(1).to(dtype)
                r_pre = (raw_pre_u * inv_cast).view(b, s, G, N)
                raw_pr = (raw_pr_u * inv_cast).view(b, s, U * G + U * U)
                r_post, r_res = raw_pr.split([U * G, U * U], dim=-1)

                d_z_pre = d_g_pre.float() * g_pre.float() * (1.0 - g_pre.float())
                d_b_pre = d_z_pre.sum(dim=(0, 1)).to(a_pre.dtype)
                d_a_pre = (d_z_pre * r_pre.float()).sum().view_as(a_pre).to(a_pre.dtype)
                d_raw_pre_2d = (d_z_pre * a_pre.float()).to(dtype).reshape(T, G * N)

                d_z_post = d_g_post.float() * g_post.float() * (1.0 - g_post.float())
                d_b_post = d_z_post.sum(dim=(0, 1)).to(a_post.dtype)
                d_a_post = (d_z_post * r_post.view(b, s, U, G).float()).sum().view_as(a_post).to(a_post.dtype)
                d_r_post_2d = (d_z_post * a_post.float()).to(dtype).reshape(T, U * G)

                d_z_res = torch.ops.tphc.sinkhorn_cuda_bwd(z_res, d_g_res).float()
                d_b_res = d_z_res.sum(dim=(0, 1)).to(a_res.dtype)
                d_a_res = (d_z_res * r_res.view(b, s, U, U).float()).sum().view_as(a_res).to(a_res.dtype)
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

            self._sparse_gates_fwd = compile_fn(_sparse_gates_fwd)
            self._sparse_gates_bwd = compile_fn(_sparse_gates_bwd)
        else:
            def _dense4_gates_fwd(raw_u, inv_ln, b_pre, b_post, b_res, a_pre, a_post, a_res):
                b, s = inv_ln.shape
                T = b * s
                inv_cast = inv_ln.reshape(T, 1).to(raw_u.dtype)
                raw = (raw_u * inv_cast).view(b, s, G * N + N * G + N * N)
                r_pre, r_post, r_res = raw.split([G * N, N * G, N * N], dim=-1)
                g_pre = torch.sigmoid(a_pre * r_pre.view(b, s, G, N) + b_pre)
                g_post = torch.sigmoid(a_post * r_post.view(b, s, N, G) + b_post)
                z_res = a_res * r_res.view(b, s, N, N) + b_res
                g_res = sinkhorn_knopps_cuda(z_res)
                return g_pre, g_post, g_res, z_res

            def _dense4_gates_bwd(
                d_g_pre, d_g_post, d_g_res, g_pre, g_post, z_res,
                raw_u, inv_ln, a_pre, a_post, a_res,
            ):
                b, s = inv_ln.shape
                T = b * s
                dtype = raw_u.dtype
                inv_1d = inv_ln.reshape(T)
                inv_cast = inv_1d.unsqueeze(1).to(dtype)
                raw = (raw_u * inv_cast).view(b, s, G * N + N * G + N * N)
                r_pre, r_post, r_res = raw.split([G * N, N * G, N * N], dim=-1)

                d_z_pre = d_g_pre.float() * g_pre.float() * (1.0 - g_pre.float())
                d_b_pre = d_z_pre.sum(dim=(0, 1)).to(a_pre.dtype)
                d_a_pre = (d_z_pre * r_pre.view(b, s, G, N).float()).sum().view_as(a_pre).to(a_pre.dtype)
                d_r_pre_2d = (d_z_pre * a_pre.float()).to(dtype).reshape(T, G * N)

                d_z_post = d_g_post.float() * g_post.float() * (1.0 - g_post.float())
                d_b_post = d_z_post.sum(dim=(0, 1)).to(a_post.dtype)
                d_a_post = (d_z_post * r_post.view(b, s, N, G).float()).sum().view_as(a_post).to(a_post.dtype)
                d_r_post_2d = (d_z_post * a_post.float()).to(dtype).reshape(T, N * G)

                d_z_res = torch.ops.tphc.sinkhorn_cuda_bwd(z_res, d_g_res).float()
                d_b_res = d_z_res.sum(dim=(0, 1)).to(a_res.dtype)
                d_a_res = (d_z_res * r_res.view(b, s, N, N).float()).sum().view_as(a_res).to(a_res.dtype)
                d_r_res_2d = (d_z_res * a_res.float()).to(dtype).reshape(T, N * N)

                d_raw_2d = torch.cat([d_r_pre_2d, d_r_post_2d, d_r_res_2d], dim=-1)
                d_raw_u = (d_raw_2d.float() * inv_1d.unsqueeze(1)).to(dtype)
                s_dot = (d_raw_2d.float() * raw_u.float()).sum(dim=1)
                gamma = -(inv_1d * inv_1d * inv_1d) * s_dot * inv_D
                return d_b_pre, d_a_pre, d_b_post, d_a_post, d_b_res, d_a_res, d_raw_u, gamma

            self._dense4_gates_fwd = compile_fn(_dense4_gates_fwd)
            self._dense4_gates_bwd = compile_fn(_dense4_gates_bwd)

        def _attn_bb(hs, cos, sin, qkv_w, o_w):
            _, b, s, _ = hs.shape
            T = b * s
            proj = _BatchedLinearGFFn.apply(hs.reshape(G, T, -1), qkv_w, None)
            q, k, v = qkv_split_rope_bhsd_autograd(proj, cos, sin, b, s, n_q_g, n_kv_g, head_dim)
            out = F.scaled_dot_product_attention(
                q, k, v,
                dropout_p=0.0,
                is_causal=(s > 1),
                scale=scaling,
                enable_gqa=(n_kv_grp > 1),
            )
            out = out.transpose(1, 2).reshape(G, T, q_size)
            return _BatchedLinearGFFn.apply(out, o_w, None).reshape(G, b, s, -1)

        def _mlp_bb(hs, gate_up_w, down_w):
            _, b, s, _ = hs.shape
            T = b * s
            act = tma_grouped_gate_up_silu_train(hs.reshape(G, T, -1), gate_up_w)
            return _BatchedLinearGFFn.apply(act, down_w, None).reshape(G, b, s, -1)

        def _exit_norm_fn(h_sum, exit_w):
            return _rmsnorm(h_sum, exit_w, eps_exit)

        def _head_fwd_fn(normed, lm_w):
            return F.linear(normed, lm_w)

        def _head_loss_fn(normed, lm_w, labels):
            logits = F.linear(normed, lm_w)
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
                reduction="mean",
            )
            return loss, logits

        self._attn_bb_fn = _attn_bb
        self._mlp_bb_fn = _mlp_bb
        self._exit_norm_fn = compile_fn(_exit_norm_fn)
        self._head_fwd_fn = compile_fn(_head_fwd_fn)
        self._head_loss_fn = compile_fn(_head_loss_fn)

        self._pre_params = []
        self._bb_params = []
        self._is_attn = []
        self._sub_upd: list[tuple[int, int, int, int]] = []
        for layer in model.model.layers:
            if self._is_sparse:
                upd = tuple(int(u) for u in layer._upd_tuple)
                self._pre_params.append((
                    layer.layernorm_attn.weight,
                    layer.gate_pre_w_attn,
                    layer.gate_pr_w_attn,
                    layer.pre_mapping_attn.bias,
                    layer.post_mapping_attn.bias,
                    layer.res_mapping_attn.bias,
                    layer.pre_mapping_attn.alpha,
                    layer.post_mapping_attn.alpha,
                    layer.res_mapping_attn.alpha,
                    layer.input_layernorm.weight,
                ))
                self._sub_upd.append(upd)
            else:
                self._pre_params.append((
                    layer.layernorm_attn.weight,
                    layer.gate_w_attn,
                    layer.pre_mapping_attn.bias,
                    layer.post_mapping_attn.bias,
                    layer.res_mapping_attn.bias,
                    layer.pre_mapping_attn.alpha,
                    layer.post_mapping_attn.alpha,
                    layer.res_mapping_attn.alpha,
                    layer.input_layernorm.weight,
                ))
            self._bb_params.append((layer.self_attn.qkv_proj.weight, layer.self_attn.o_proj.weight))
            self._is_attn.append(True)

            if self._is_sparse:
                upd = tuple(int(u) for u in layer._upd_tuple)
                self._pre_params.append((
                    layer.layernorm_mlp.weight,
                    layer.gate_pre_w_mlp,
                    layer.gate_pr_w_mlp,
                    layer.pre_mapping_mlp.bias,
                    layer.post_mapping_mlp.bias,
                    layer.res_mapping_mlp.bias,
                    layer.pre_mapping_mlp.alpha,
                    layer.post_mapping_mlp.alpha,
                    layer.res_mapping_mlp.alpha,
                    layer.post_attention_layernorm.weight,
                ))
                self._sub_upd.append(upd)
            else:
                self._pre_params.append((
                    layer.layernorm_mlp.weight,
                    layer.gate_w_mlp,
                    layer.pre_mapping_mlp.bias,
                    layer.post_mapping_mlp.bias,
                    layer.res_mapping_mlp.bias,
                    layer.pre_mapping_mlp.alpha,
                    layer.post_mapping_mlp.alpha,
                    layer.res_mapping_mlp.alpha,
                    layer.post_attention_layernorm.weight,
                ))
            self._bb_params.append((layer.mlp.gate_up_proj.weight, layer.mlp.down_proj.weight))
            self._is_attn.append(False)

    def _sparse_pre_fwd(
        self, res_buf: torch.Tensor, inv_ln: torch.Tensor, upd, pre_params,
        pre_old4: Optional[torch.Tensor] = None,
    ):
        with torch.no_grad():
            ln_w, gpre_w, gpr_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = pre_params
            u0, u1, u2, u3 = upd
            b, s, N, H = res_buf.shape
            T = b * s
            ln_2d = ln_w.view(N, H)
            ln_sel = torch.cat([ln_2d[u0], ln_2d[u1], ln_2d[u2], ln_2d[u3]], dim=0)
            W_pre = gpre_w * ln_w.unsqueeze(0)
            W_pr = gpr_w * ln_sel.unsqueeze(0)
            raw_pre_u = F.linear(res_buf.reshape(T, N * H), W_pre)
            if pre_old4 is None:
                res_sel = self._hc_ext.gather4_streams_cuda(res_buf, u0, u1, u2, u3)
                old4 = res_sel.view(b, s, 4, H)
            else:
                old4 = pre_old4
                res_sel = pre_old4.reshape(T, 4 * H)
            raw_pr_u = F.linear(res_sel, W_pr)
            g_pre, g_post, g_res, z_res = self._sparse_gates_fwd(
                raw_pre_u, raw_pr_u, inv_ln, b_pre, b_post, b_res, a_pre, a_post, a_res
            )
            hs, inv_pre = self._hc_ext.pre_mix_rmsnorm_fwd_cuda(
                res_buf, g_pre, rms_w, self._eps_rms, True
            )
        saved = (inv_ln, raw_pre_u, raw_pr_u, g_pre, g_post, z_res, inv_pre)
        return hs, g_post, g_res, old4, saved

    def _sparse_pre_bwd_inplace(
        self, res_buf: torch.Tensor, old4_cur: torch.Tensor, d_res_buf: torch.Tensor,
        d_hs: torch.Tensor, d_g_post: torch.Tensor, d_g_res: torch.Tensor,
        saved, upd, pre_params,
    ) -> None:
        with torch.no_grad():
            inv_ln, raw_pre_u, raw_pr_u, g_pre, g_post, z_res, inv_pre = saved
            ln_w, gpre_w, gpr_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = pre_params
            u0, u1, u2, u3 = upd
            b, s, N, H = res_buf.shape
            T = b * s
            D = N * H
            ext = self._hc_ext

            # 1. Zero-extra-mem single-kernel (du, d_g_pre, d_rms_w)
            du, d_g_pre, d_rms_w = ext.pre_mix_bwd_du_dg_cuda(
                res_buf, g_pre, rms_w, inv_pre, d_hs, True
            )
            _accum_grad(rms_w, d_rms_w)

            (
                d_b_pre, d_a_pre, d_b_post, d_a_post, d_b_res, d_a_res,
                d_raw_pre_u, d_raw_pr_u, gamma,
            ) = self._sparse_gates_bwd(
                d_g_pre, d_g_post, d_g_res, g_pre, g_post, z_res,
                raw_pre_u, raw_pr_u, inv_ln, a_pre, a_post, a_res,
            )
            _accum_grad(b_pre, d_b_pre)
            _accum_grad(a_pre, d_a_pre)
            _accum_grad(b_post, d_b_post)
            _accum_grad(a_post, d_a_post)
            _accum_grad(b_res, d_b_res)
            _accum_grad(a_res, d_a_res)

            ln_2d = ln_w.view(N, H)
            ln_sel = torch.cat([ln_2d[u0], ln_2d[u1], ln_2d[u2], ln_2d[u3]], dim=0)
            W_pre = gpre_w * ln_w.unsqueeze(0)
            W_pr = gpr_w * ln_sel.unsqueeze(0)

            if gpre_w.grad is None:
                gpre_w.grad = torch.zeros_like(gpre_w)
            if gpr_w.grad is None:
                gpr_w.grad = torch.zeros_like(gpr_w)
            if ln_w.grad is None:
                ln_w.grad = torch.zeros_like(ln_w)

            # 2. Persistent dw_buf + single-pass fused accum_gate_grad_and_dln(_sparse)_cuda
            torch.mm(d_raw_pre_u.t(), res_buf.reshape(T, D), out=self._dw_pre_buf)
            torch.mm(d_raw_pr_u.t(), old4_cur.reshape(T, 4 * H), out=self._dw_pr_buf)
            ext.accum_gate_grad_and_dln_cuda(self._dw_pre_buf, gpre_w, ln_w, gpre_w.grad, ln_w.grad)
            ext.accum_gate_grad_and_dln_sparse_cuda(
                self._dw_pr_buf, gpr_w, ln_w, gpr_w.grad, ln_w.grad, u0, u1, u2, u3
            )

            # 3. Single-pass fused Triton TensorCore epilogue:
            #    d_res_buf += gamma*res + g_pre^T@du + d_raw_pre_u@W_pre + sparse4(d_raw_pr_u@W_pr)
            pre_mix_dres_add_gamma_addmm_fused_inplace(
                d_res_buf, res_buf, g_pre, du, gamma,
                d_raw_pre_u, W_pre, d_raw_pr_u, W_pr, u0, u1, u2, u3,
            )

    def _dense4_pre_fwd(self, res: torch.Tensor, inv_ln: torch.Tensor, pre_params):
        with torch.no_grad():
            ln_w, gate_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = pre_params
            b, s, N, H = res.shape
            T = b * s
            W_all = gate_w * ln_w.unsqueeze(0)
            raw_u = F.linear(res.reshape(T, N * H), W_all)
            g_pre, g_post, g_res, z_res = self._dense4_gates_fwd(
                raw_u, inv_ln, b_pre, b_post, b_res, a_pre, a_post, a_res
            )
            hs, inv_pre = self._hc_ext.pre_mix_rmsnorm_fwd_cuda(
                res, g_pre, rms_w, self._eps_rms, True
            )
        saved = (inv_ln, raw_u, g_pre, g_post, z_res, inv_pre)
        return hs, g_post, g_res, saved

    def _dense4_pre_bwd_inplace(
        self, res_l: torch.Tensor, d_res_buf: torch.Tensor,
        d_hs: torch.Tensor, d_g_post: torch.Tensor, d_g_res: torch.Tensor,
        saved, pre_params,
    ) -> None:
        with torch.no_grad():
            inv_ln, raw_u, g_pre, g_post, z_res, inv_pre = saved
            ln_w, gate_w, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = pre_params
            b, s, N, H = res_l.shape
            T = b * s
            D = N * H
            ext = self._hc_ext

            # 1. Single-pass in-place pre_mix_bwd (NO du write/read!)
            d_g_pre, d_rms_w = ext.pre_mix_rmsnorm_bwd_inplace_cuda(
                res_l, g_pre, rms_w, inv_pre, d_hs, d_res_buf, True
            )
            _accum_grad(rms_w, d_rms_w)

            d_b_pre, d_a_pre, d_b_post, d_a_post, d_b_res, d_a_res, d_raw_u, gamma = (
                self._dense4_gates_bwd(
                    d_g_pre, d_g_post, d_g_res, g_pre, g_post, z_res,
                    raw_u, inv_ln, a_pre, a_post, a_res,
                )
            )
            _accum_grad(b_pre, d_b_pre)
            _accum_grad(a_pre, d_a_pre)
            _accum_grad(b_post, d_b_post)
            _accum_grad(a_post, d_a_post)
            _accum_grad(b_res, d_b_res)
            _accum_grad(a_res, d_a_res)

            W_all = gate_w * ln_w.unsqueeze(0)
            if gate_w.grad is None:
                gate_w.grad = torch.zeros_like(gate_w)
            if ln_w.grad is None:
                ln_w.grad = torch.zeros_like(ln_w)

            # 2. Persistent dw_all_buf + single-pass fused accum_gate_grad_and_dln_cuda
            torch.mm(d_raw_u.t(), res_l.reshape(T, D), out=self._dw_all_buf)
            ext.accum_gate_grad_and_dln_cuda(self._dw_all_buf, gate_w, ln_w, gate_w.grad, ln_w.grad)

            # 3. Single-pass zero-du Triton TensorCore epilogue: d_res_buf += gamma*res + d_raw_u @ W_all
            if not add_gamma_res_addmm_n4_triton(d_res_buf, d_res_buf, res_l, gamma, d_raw_u, W_all):
                d_res_buf.copy_(ext.add_gamma_res_addmm_cuda(d_res_buf, res_l, gamma, d_raw_u, W_all))

    def _ensure_prefill_folded_weights(self) -> list[torch.Tensor]:
        """Pre-fold ln_w into gate weights once for eval/Prefill:
          - Dense N=4: W_all = gate_w * ln_w [48, 4*H]
          - Sparse N in {8, 16}: W_comb = [W_pre; W_pr_scattered] [4*N + 32, N*H]
            computing BOTH raw_pre_u and raw_pr_u in ONE GEMM with ZERO old4 / next_old4!"""
        if self._prefill_w_folded is not None:
            return self._prefill_w_folded
        N, H = self._N, self._H
        folded = []
        with torch.no_grad():
            if not self._is_sparse:
                for p in self._pre_params:
                    ln_w, gate_w = p[0], p[1]
                    folded.append((gate_w * ln_w.unsqueeze(0)).contiguous())
            else:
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
        self._prefill_w_folded = folded
        return folded

    def ensure_kv_cache(self, batch_size: int, max_cache_len: int, dtype: torch.dtype, device: torch.device):
        """Pre-allocate static [num_layers, G, B, n_kv_g, max_cache_len, head_dim] K/V buffers
        (same total bytes as [num_layers, B, n_kv_total, max_cache_len, head_dim]) for zero-4D-mask
        FlashAttention-2 & CUDAGraph compatible Prefill KV writing."""
        num_layers = self.num_subs // 2
        shape = (num_layers, self._G, batch_size, self._n_kv_g, max_cache_len, self._head_dim)
        if self._kv_k is None or self._kv_shape != shape or self._kv_k.dtype != dtype or self._kv_k.device != device:
            self._kv_k = torch.empty(shape, dtype=dtype, device=device)
            self._kv_v = torch.empty(shape, dtype=dtype, device=device)
            self._kv_shape = shape
        return self._kv_k, self._kv_v

    def _prefill_attn_bb(
        self, hs: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
        qkv_w: torch.Tensor, o_w: torch.Tensor,
        k_slot: Optional[torch.Tensor] = None, v_slot: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        G, b, s, H = hs.shape
        T = b * s
        proj = tma_grouped_gemm(hs.reshape(G, T, H), qkv_w)
        q, k, v = qkv_split_rope_bhsd(proj, cos, sin, b, s, self._n_q_g, self._n_kv_g, self._head_dim)
        if k_slot is not None:
            k_slot.copy_(k.view(G, b, self._n_kv_g, s, self._head_dim))
            v_slot.copy_(v.view(G, b, self._n_kv_g, s, self._head_dim))
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=0.0,
            is_causal=(s > 1),
            scale=self._scaling,
            enable_gqa=(self._n_kv_grp > 1),
        )
        out = out.transpose(1, 2).reshape(G, T, self._q_size).contiguous()
        return tma_grouped_gemm(out, o_w).reshape(G, b, s, H)

    def _prefill_mlp_bb(self, hs: torch.Tensor, gate_up_w: torch.Tensor, down_w: torch.Tensor) -> torch.Tensor:
        G, b, s, H = hs.shape
        T = b * s
        act = tma_grouped_gate_up_silu(hs.reshape(G, T, H), gate_up_w)
        return tma_grouped_gemm(act, down_w).reshape(G, b, s, H)

    def forward_only(self, input_ids: torch.Tensor, kv_cache: bool = False, max_cache_len: int = 0) -> torch.Tensor:
        """Hopper TMA WGMMA Prefill (TPHC4/8/16):
          - Static pre-folded W_all / merged W_comb=[W_pre; W_pr_scattered] (zero old4 / next_old4!)
          - Fused Hopper TMA WGMMA Grouped GateUp+SiLU & Grouped QKV/Down
          - Coalesced single-pass QKV split + RoPE
          - 100% CUDAGraph capturable."""
        with torch.no_grad():
            b, s = input_ids.shape
            T = b * s
            N, H, D = self._N, self._H, self._D
            eps_ln = self._eps_ln
            eps_rms = self._eps_rms
            ext = self._hc_ext
            folded_w = self._ensure_prefill_folded_weights()

            embeds = self.model.model.embed_tokens(input_ids)
            if kv_cache:
                kv_k, kv_v = self.ensure_kv_cache(b, max_cache_len or s, embeds.dtype, embeds.device)
            else:
                kv_k = kv_v = None
            pos_ids = torch.arange(s, device=input_ids.device).unsqueeze(0)
            cos, sin = self.model.model.rotary_emb(embeds, pos_ids)

            if not self._is_sparse:
                res_cur = embeds.unsqueeze(2).expand(b, s, 4, H).contiguous()
                inv_cur = torch.rsqrt(embeds.float().pow(2).mean(dim=-1) + eps_ln)
                for l in range(self.num_subs):
                    _ln_w, _gw, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = self._pre_params[l]
                    raw_u = F.linear(res_cur.reshape(T, D), folded_w[l])
                    g_pre, g_post, g_res, _ = self._dense4_gates_fwd(
                        raw_u, inv_cur, b_pre, b_post, b_res, a_pre, a_post, a_res
                    )
                    hs, _ = ext.pre_mix_rmsnorm_fwd_cuda(res_cur, g_pre, rms_w, eps_rms, True)
                    bb_w = self._bb_params[l]
                    sub = (
                        self._prefill_attn_bb(
                            hs, cos, sin, *bb_w,
                            kv_k[l >> 1, :, :, :, :s, :] if kv_k is not None else None,
                            kv_v[l >> 1, :, :, :, :s, :] if kv_v is not None else None,
                        )
                        if self._is_attn[l]
                        else self._prefill_mlp_bb(hs, *bb_w)
                    )
                    if l < self.num_subs - 1:
                        res_cur, inv_cur = ext.post_res_mix_inv_fwd_cuda(res_cur, sub, g_res, g_post, True, eps_ln)
                    else:
                        res_cur = ext.post_res_mix_fwd_cuda(res_cur, sub, g_res, g_post, True)
                h_sum = res_cur.sum(dim=2)
                normed = self._exit_norm_fn(h_sum, self.model.model.norm.weight)
                return self._head_fwd_fn(normed, self.model.lm_head.weight)

            # Sparse N in {8, 16}: single GEMM W_comb + zero-old4 in-place post_res_mix!
            res_buf = embeds.unsqueeze(2).expand(b, s, N, H).contiguous()
            sum_sq = (embeds.float().pow(2).sum(dim=-1, dtype=torch.float64) * float(N)).reshape(T).contiguous()
            inv_cur = torch.rsqrt((sum_sq / float(D)).float() + eps_ln).view(b, s)

            for l in range(self.num_subs):
                upd_l = self._sub_upd[l]
                _ln_w, _gpre, _gpr, b_pre, b_post, b_res, a_pre, a_post, a_res, rms_w = self._pre_params[l]
                raw_comb = F.linear(res_buf.reshape(T, D), folded_w[l])
                raw_pre_u, raw_pr_u = raw_comb.split([4 * N, 32], dim=-1)
                g_pre, g_post, g_res, _ = self._sparse_gates_fwd(
                    raw_pre_u, raw_pr_u, inv_cur, b_pre, b_post, b_res, a_pre, a_post, a_res
                )
                hs, _ = ext.pre_mix_rmsnorm_fwd_cuda(res_buf, g_pre, rms_w, eps_rms, True)
                bb_w = self._bb_params[l]
                sub = (
                        self._prefill_attn_bb(
                            hs, cos, sin, *bb_w,
                            kv_k[l >> 1, :, :, :, :s, :] if kv_k is not None else None,
                            kv_v[l >> 1, :, :, :, :s, :] if kv_v is not None else None,
                        )
                        if self._is_attn[l]
                        else self._prefill_mlp_bb(hs, *bb_w)
                    )
                next_eps = eps_ln if l < self.num_subs - 1 else 0.0
                inv_cur = ext.post_res_mix_sparse_inplace_prefill_inv_cuda(
                    res_buf, sum_sq, sub, g_res, g_post, True, next_eps, *upd_l
                )

            h_sum = res_buf.sum(dim=2)
            normed = self._exit_norm_fn(h_sum, self.model.model.norm.weight)
            return self._head_fwd_fn(normed, self.model.lm_head.weight)

    def forward_backward(
        self, input_ids: torch.Tensor, labels: torch.Tensor, return_logits: bool = False
    ):
        """Zero-recompute in-place forward + backward (CUDAGraph capturable) for TPHC4/8/16."""
        self._prefill_w_folded = None
        self._kv_k = None
        self._kv_v = None
        self._kv_shape = None
        b, s = input_ids.shape
        N, H, D = self._N, self._H, self._D
        eps_ln = self._eps_ln
        ext = self._hc_ext

        embeds = self.model.model.embed_tokens(input_ids)
        with torch.no_grad():
            pos_ids = torch.arange(s, device=input_ids.device).unsqueeze(0)
            cos, sin = self.model.model.rotary_emb(embeds.detach(), pos_ids)

        if not self._is_sparse:
            if self._dw_all_buf is None or self._dw_all_buf.shape != (48, D) or self._dw_all_buf.dtype != embeds.dtype:
                self._dw_all_buf = torch.empty((48, D), dtype=embeds.dtype, device=embeds.device)
            with torch.no_grad():
                res_cur = embeds.detach().unsqueeze(2).expand(b, s, 4, H).contiguous()
                inv_cur = torch.rsqrt(embeds.detach().float().pow(2).mean(dim=-1) + eps_ln)

            pre_tape = []
            post_tape = []
            bb_tape = []

            for l in range(self.num_subs):
                hs, g_post, g_res, pre_saved = self._dense4_pre_fwd(res_cur, inv_cur, self._pre_params[l])
                hs_leaf = hs.detach().requires_grad_(True)
                bb_w = self._bb_params[l]
                bb = self._attn_bb_fn(hs_leaf, cos, sin, *bb_w) if self._is_attn[l] else self._mlp_bb_fn(hs_leaf, *bb_w)
                sub_det = bb.detach()

                pre_tape.append(pre_saved)
                post_tape.append((res_cur, sub_det, g_res, g_post))
                bb_tape.append((hs_leaf, bb))

                with torch.no_grad():
                    if l < self.num_subs - 1:
                        res_cur, inv_cur = ext.post_res_mix_inv_fwd_cuda(res_cur, sub_det, g_res, g_post, True, eps_ln)
                    else:
                        res_cur = ext.post_res_mix_fwd_cuda(res_cur, sub_det, g_res, g_post, True)

            h_sum_leaf = res_cur.sum(dim=2).detach().requires_grad_(True)
            del res_cur
            normed = self._exit_norm_fn(h_sum_leaf, self.model.model.norm.weight)
            loss, logits = self._head_loss_fn(normed, self.model.lm_head.weight, labels)
            loss.backward()

            d_res_buf = h_sum_leaf.grad.unsqueeze(2).expand(b, s, 4, H).contiguous()

            for l in range(self.num_subs - 1, -1, -1):
                res_l, sub_l, gr_l, gp_l = post_tape[l]
                hs_leaf, bb = bb_tape[l]
                pre_saved = pre_tape[l]

                with torch.no_grad():
                    d_sub, d_g_res, d_g_post = ext.post_res_mix_bwd_inplace_cuda(
                        res_l, sub_l, gr_l, gp_l, d_res_buf, True
                    )
                torch.autograd.backward(bb, d_sub)
                self._dense4_pre_bwd_inplace(
                    res_l, d_res_buf, hs_leaf.grad, d_g_post, d_g_res,
                    pre_saved, self._pre_params[l],
                )
                post_tape[l] = None
                bb_tape[l] = None
                pre_tape[l] = None

            torch.autograd.backward(embeds, d_res_buf.sum(dim=2))
            return loss.detach(), (logits.detach() if return_logits else None)

        # ---- Sparse N in {8, 16} ----
        if self._dw_pre_buf is None or self._dw_pre_buf.shape != (4 * N, D) or self._dw_pre_buf.dtype != embeds.dtype:
            self._dw_pre_buf = torch.empty((4 * N, D), dtype=embeds.dtype, device=embeds.device)
            self._dw_pr_buf = torch.empty((32, 4 * H), dtype=embeds.dtype, device=embeds.device)

        with torch.no_grad():
            res_buf = embeds.detach().unsqueeze(2).expand(b, s, N, H).contiguous()
            sum_sq = (embeds.detach().float().pow(2).sum(dim=-1, dtype=torch.float64) * float(N)).reshape(b * s).contiguous()
            inv_cur = torch.rsqrt((sum_sq / float(D)).float() + eps_ln).view(b, s)

        old4_cur: Optional[torch.Tensor] = None
        pre_tape = []
        post_tape = []
        bb_tape = []

        for l in range(self.num_subs):
            upd_l = self._sub_upd[l]
            hs, g_post, g_res, old4_cur, pre_saved = self._sparse_pre_fwd(
                res_buf, inv_cur, upd_l, self._pre_params[l], pre_old4=old4_cur
            )
            hs_leaf = hs.detach().requires_grad_(True)
            bb_w = self._bb_params[l]
            bb = self._attn_bb_fn(hs_leaf, cos, sin, *bb_w) if self._is_attn[l] else self._mlp_bb_fn(hs_leaf, *bb_w)
            sub_det = bb.detach()

            pre_tape.append(pre_saved)
            post_tape.append((old4_cur, sub_det, g_res, g_post))
            bb_tape.append((hs_leaf, bb))

            with torch.no_grad():
                if l < self.num_subs - 1:
                    upd_n = self._sub_upd[l + 1]
                    old4_cur, inv_cur = ext.post_res_mix_sparse_inplace_next_old4_inv_cuda(
                        res_buf, sum_sq, old4_cur, sub_det, g_res, g_post, True, eps_ln, *upd_l, *upd_n
                    )
                else:
                    ext.post_res_mix_sparse_inplace_from_old4_inv_cuda(
                        res_buf, sum_sq, old4_cur, sub_det, g_res, g_post, True, 0.0, *upd_l
                    )

        h_sum_leaf = res_buf.sum(dim=2).detach().requires_grad_(True)
        normed = self._exit_norm_fn(h_sum_leaf, self.model.model.norm.weight)
        loss, logits = self._head_loss_fn(normed, self.model.lm_head.weight, labels)
        loss.backward()

        d_res_buf = h_sum_leaf.grad.unsqueeze(2).expand(b, s, N, H).contiguous()

        for l in range(self.num_subs - 1, -1, -1):
            upd_l = self._sub_upd[l]
            old4_l, sub_l, gr_l, gp_l = post_tape[l]
            hs_leaf, bb = bb_tape[l]
            pre_saved = pre_tape[l]

            with torch.no_grad():
                d_sub, d_g_res, d_g_post = ext.post_res_mix_sparse_restore_bwd_cuda(
                    res_buf, old4_l, sub_l, gr_l, gp_l, d_res_buf, True, *upd_l
                )
            torch.autograd.backward(bb, d_sub)
            self._sparse_pre_bwd_inplace(
                res_buf, old4_l, d_res_buf, hs_leaf.grad, d_g_post, d_g_res,
                pre_saved, upd_l, self._pre_params[l],
            )
            post_tape[l] = None
            bb_tape[l] = None
            pre_tape[l] = None

        torch.autograd.backward(embeds, d_res_buf.sum(dim=2))
        return loss.detach(), (logits.detach() if return_logits else None)
