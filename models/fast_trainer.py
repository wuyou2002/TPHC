"""High-performance real-dataset CLM Trainer backed by:
  - TwoMicrobatchTpSpRunner (multi-GPU TP+SP, 2-microbatch compute-comm overlap,
    replayable Zero-SM P2P Copy Engine DMA, 8-bucket zero-copy SP grad sync)
  - SingleGpuSparseTphcRunner (1-GPU group_first + zero-recompute in-place sparse
    TPHC4/8/16 + Hopper TMA WGMMA + coalesced QKV+RoPE)
  - Fused 1-GPU Llama / mHC4 path (FlashAttention-2 + fused HC + AdamW fused=True)

Supports real HuggingFace tokenized/packed datasets, gradient accumulation
(with deferred SP AllReduce), exact TP global L2 grad clipping, HuggingFace LR
schedulers (live 0-D CUDA tensor LR inside CUDAGraph), full-step CUDAGraph
capture without corrupting early training steps, exact validation (loss,
perplexity, accuracy), and checkpoint save/resume.
"""
import gc
import json
import logging
import math
import os
import shutil
import time
import types
from pathlib import Path
from typing import Any, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Replicate
from torch.distributed.tensor.parallel import (
    ColwiseParallel,
    RowwiseParallel,
    parallelize_module,
)
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler
from transformers import default_data_collator, get_scheduler
from transformers.modeling_outputs import BaseModelOutputWithPast

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


# ---------------------------------------------------------------------------
# Helpers: TP+SP setup for vanilla Llama & 1-GPU FlashAttention-2 bypass
# ---------------------------------------------------------------------------

def apply_vanilla_llama_tp_sp(model: nn.Module, mesh) -> nn.Module:
    """Apply zero-DTensor Megatron TP+SP to vanilla HuggingFace LlamaForCausalLM
    (matching tp_bench.py's apply_vanilla_llama_tp(..., tp_sp=True))."""
    from models.modeling_llama_mhc import (
        LocalColwiseLinear,
        PartialRowwiseLinear,
        _register_sp_grad_sync,
    )

    cfg = model.config
    tp_size = mesh.size()
    if (
        cfg.num_attention_heads % tp_size != 0
        or cfg.num_key_value_heads % tp_size != 0
        or cfg.intermediate_size % tp_size != 0
        or cfg.hidden_size % tp_size != 0
        or cfg.vocab_size % tp_size != 0
    ):
        raise ValueError("llama --tp_sp requires heads, kv_heads, hidden, intermediate, vocab divisible by TP size")

    group = mesh.get_group()
    rank = dist.get_rank(group)
    tp_sp_ctx = (group, rank, tp_size)

    model = parallelize_module(
        model,
        mesh,
        {"lm_head": ColwiseParallel(output_layouts=Replicate())},
    )

    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    q_out_l = (cfg.num_attention_heads // tp_size) * head_dim
    kv_out_l = (cfg.num_key_value_heads // tp_size) * head_dim
    o_in_l = q_out_l
    mlp_l = cfg.intermediate_size // tp_size

    sp_params = [model.model.norm.weight]
    for layer in model.model.layers:
        layer._tp_sp = tp_sp_ctx
        layer.self_attn.q_proj = LocalColwiseLinear(layer.self_attn.q_proj, rank, q_out_l)
        layer.self_attn.k_proj = LocalColwiseLinear(layer.self_attn.k_proj, rank, kv_out_l)
        layer.self_attn.v_proj = LocalColwiseLinear(layer.self_attn.v_proj, rank, kv_out_l)
        layer.self_attn.o_proj = PartialRowwiseLinear(layer.self_attn.o_proj, tp_sp_ctx, o_in_l)
        layer.mlp.gate_proj = LocalColwiseLinear(layer.mlp.gate_proj, rank, mlp_l)
        layer.mlp.up_proj = LocalColwiseLinear(layer.mlp.up_proj, rank, mlp_l)
        layer.mlp.down_proj = PartialRowwiseLinear(layer.mlp.down_proj, tp_sp_ctx, mlp_l)
        sp_params.extend(layer.input_layernorm.parameters())
        sp_params.extend(layer.post_attention_layernorm.parameters())

    model.model._tp_sp = tp_sp_ctx
    model._sp_grad_sync_ctrl = _register_sp_grad_sync(sp_params, group)
    return model


def _patch_llama_1gpu_fa2(model: nn.Module) -> None:
    """Avoid HF 4.57 materializing a 4D bool causal mask on 1-GPU Llama so SDPA hits FlashAttention-2."""
    def _llama_1gpu_forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        cache_position=None,
        use_cache=None,
        **kwargs,
    ):
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if cache_position is None:
            cache_position = torch.arange(0, inputs_embeds.shape[1], device=inputs_embeds.device)
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)
        causal_mask = None if (attention_mask is None and past_key_values is None) else attention_mask
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for decoder_layer in self.layers[: self.config.num_hidden_layers]:
            hidden_states = decoder_layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
                **kwargs,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

    model.model.forward = types.MethodType(_llama_1gpu_forward, model.model)


# ---------------------------------------------------------------------------
# Multi-optimizer wrapper (fused AdamW for local tensors + AdamW for DTensor)
# with live 0-D CUDA tensor LR support for full CUDAGraph capture
# ---------------------------------------------------------------------------

class _FastMultiOptimizer:
    def __init__(
        self,
        optimizers: list[torch.optim.Optimizer],
        lr_tensor: Optional[torch.Tensor] = None,
        dt_proxies: Optional[list[tuple[nn.Parameter, nn.Parameter]]] = None,
    ):
        self._opts = optimizers
        self._lr_tensor = lr_tensor
        # Pairs of (DTensor param, zero-copy local-shard nn.Parameter proxy)
        # Folding DTensor local shards into the single fused AdamW avoids PyTorch 2.6's
        # unfused DTensor capturable=True AdamW NaN bug and runs as one fused kernel.
        self._dt_proxies: list[tuple[nn.Parameter, nn.Parameter]] = dt_proxies or []

    def rebind_dt_proxies(self) -> None:
        for p_dt, p_loc in self._dt_proxies:
            if p_loc.data_ptr() != p_dt._local_tensor.data_ptr():
                p_loc.data = p_dt._local_tensor

    def set_lr(self, lr_val: float) -> None:
        if self._lr_tensor is not None:
            self._lr_tensor.fill_(float(lr_val))
        else:
            for o in self._opts:
                for g in o.param_groups:
                    g["lr"] = float(lr_val)

    def zero_grad(self, set_to_none: bool = True) -> None:
        for o in self._opts:
            o.zero_grad(set_to_none=set_to_none)
        for p_dt, p_loc in self._dt_proxies:
            if set_to_none:
                p_dt.grad = None
                p_loc.grad = None
            elif p_dt.grad is not None:
                p_dt.grad._local_tensor.zero_()

    def step(self) -> None:
        for p_dt, p_loc in self._dt_proxies:
            if p_dt.grad is not None:
                p_loc.grad = p_dt.grad._local_tensor
        for o in self._opts:
            o.step()

    def state_dict(self) -> dict[str, Any]:
        return {"opts": [o.state_dict() for o in self._opts]}

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        saved = sd["opts"]
        if len(saved) != len(self._opts):
            raise ValueError(f"Optimizer count mismatch: {len(saved)} vs {len(self._opts)}")
        for o, osd in zip(self._opts, saved):
            o.load_state_dict(osd)
        # Re-bind 0-D CUDA lr_tensor if capturable CUDAGraph mode is active
        if self._lr_tensor is not None:
            for o in self._opts:
                for g in o.param_groups:
                    g["lr"] = self._lr_tensor


def _build_fast_optimizer(
    model: nn.Module,
    lr: float,
    weight_decay: float,
    betas: tuple[float, float],
    eps: float,
    capturable: bool,
    device: torch.device,
) -> _FastMultiOptimizer:
    lr_arg: Any = torch.tensor(float(lr), dtype=torch.float32, device=device) if capturable else float(lr)
    lr_tensor = lr_arg if capturable else None

    plain_decay, plain_nodecay = [], []
    dt_proxies: list[tuple[nn.Parameter, nn.Parameter]] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_no_decay = (
            p.ndim < 2
            or name.endswith(".bias")
            or "norm" in name.lower()
            or "alpha_" in name
            or "bias_" in name
        )
        if isinstance(p, DTensor):
            p_loc = nn.Parameter(p._local_tensor)
            dt_proxies.append((p, p_loc))
            target = p_loc
        else:
            target = p
        (plain_nodecay if is_no_decay else plain_decay).append(target)

    opts: list[torch.optim.Optimizer] = []
    plain_groups = []
    if plain_decay:
        plain_groups.append({"params": plain_decay, "weight_decay": weight_decay})
    if plain_nodecay:
        plain_groups.append({"params": plain_nodecay, "weight_decay": 0.0})
    if plain_groups:
        opts.append(
            torch.optim.AdamW(
                plain_groups, lr=lr_arg, betas=betas, eps=eps, fused=True, capturable=capturable
            )
        )

    return _FastMultiOptimizer(opts, lr_tensor=lr_tensor, dt_proxies=dt_proxies)


# ---------------------------------------------------------------------------
# Exact global TP L2 gradient clipping (zero CPU sync, CUDAGraph-safe)
# ---------------------------------------------------------------------------

def _scale_and_clip_grads_tp(
    sharded_params: list[nn.Parameter],
    replicated_params: list[nn.Parameter],
    grad_scale: float,
    max_grad_norm: float,
    tp_group,
    device: torch.device,
) -> torch.Tensor:
    """In-place scales grads by grad_scale and clips global L2 norm across TP ranks.
    Returns 0-D fp32 CUDA tensor of pre-clip global grad norm (zero host sync)."""
    sharded_grads = []
    rep_grads = []
    by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}

    for p in sharded_params:
        if p.grad is not None:
            g = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
            sharded_grads.append(g)
            by_dtype.setdefault(g.dtype, []).append(g)
    for p in replicated_params:
        if p.grad is not None:
            g = p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad
            rep_grads.append(g)
            by_dtype.setdefault(g.dtype, []).append(g)

    if grad_scale != 1.0:
        for glist in by_dtype.values():
            torch._foreach_mul_(glist, grad_scale)

    zero = torch.zeros((), dtype=torch.float32, device=device)
    if sharded_grads:
        s_norms = torch._foreach_norm(sharded_grads, 2.0)
        sharded_sq = torch.stack([n.float() for n in s_norms]).square().sum()
    else:
        sharded_sq = zero.clone()

    if tp_group is not None:
        dist.all_reduce(sharded_sq, group=tp_group)

    if rep_grads:
        r_norms = torch._foreach_norm(rep_grads, 2.0)
        rep_sq = torch.stack([n.float() for n in r_norms]).square().sum()
    else:
        rep_sq = zero

    total_norm = torch.sqrt(sharded_sq + rep_sq)

    if max_grad_norm is not None and max_grad_norm > 0.0:
        clip_coef = torch.clamp(float(max_grad_norm) / (total_norm + 1e-6), max=1.0)
        for dtype, glist in by_dtype.items():
            # Multiply each tensor in-place by 0-D scalar tensor (100% CUDAGraph-safe!)
            coef_d = clip_coef.to(dtype)
            torch._foreach_mul_(glist, coef_d)

    return total_norm


# ---------------------------------------------------------------------------
# FastCLMTrainer: real-dataset training & evaluation engine
# ---------------------------------------------------------------------------

class FastCLMTrainer:
    """Real-dataset training + evaluation engine wiring TwoMicrobatchTpSpRunner
    and SingleGpuSparseTphcRunner into run_clm.py."""

    def __init__(
        self,
        model: nn.Module,
        training_args,
        train_dataset=None,
        eval_dataset=None,
        tokenizer=None,
        tp_sp: bool = False,
        tp_size: int = 0,
        compile_runner: bool = True,
        compile_mode: str = "default",
        full_cudagraph: bool = False,
    ):
        self.args = training_args
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.tokenizer = tokenizer
        self.tp_sp = bool(tp_sp)
        self.compile_runner = bool(compile_runner)
        self.compile_mode = compile_mode
        self.full_cudagraph = bool(full_cudagraph)

        # Distributed setup (supports torchrun / accelerate launch / plain python)
        if dist.is_available() and dist.is_initialized():
            self.rank = dist.get_rank()
            self.world = dist.get_world_size()
            local_rank = int(os.environ.get("LOCAL_RANK", self.rank % max(1, torch.cuda.device_count())))
        elif int(os.environ.get("WORLD_SIZE", "1")) > 1:
            local_rank = int(os.environ.get("LOCAL_RANK", "0"))
            torch.cuda.set_device(local_rank)
            dist.init_process_group("nccl")
            self.rank = dist.get_rank()
            self.world = dist.get_world_size()
        else:
            self.rank = 0
            self.world = 1
            local_rank = 0

        torch.cuda.set_device(local_rank)
        self.device = torch.device(f"cuda:{local_rank}")
        self.is_main = (self.rank == 0)

        # Resolve 2D DP x TP topology
        tp_size = int(tp_size or 0)
        if tp_size > 0:
            if tp_size > self.world or (self.world % tp_size != 0):
                raise ValueError(
                    f"--tp_size={tp_size} must divide world_size={self.world} (1 <= tp_size <= world_size)."
                )
            self.tp_size = tp_size
        else:
            # Auto: --tp_sp uses all ranks as 1D TP; --use_fast_runner alone uses pure DP (tp_size=1)
            self.tp_size = self.world if (self.world > 1 and self.tp_sp) else 1
        self.dp_size = self.world // self.tp_size

        self.tp_mesh = None
        self.tp_group = None
        self.tp_rank = 0
        self.dp_group = None
        self.dp_rank = 0
        if self.dp_size > 1 and self.tp_size > 1:
            mesh_2d = init_device_mesh("cuda", (self.dp_size, self.tp_size), mesh_dim_names=("dp", "tp"))
            self.dp_group = mesh_2d["dp"].get_group()
            self.dp_rank = int(mesh_2d["dp"].get_local_rank())
            self.tp_mesh = mesh_2d["tp"]
            self.tp_group = self.tp_mesh.get_group()
            self.tp_rank = int(self.tp_mesh.get_local_rank())
        elif self.tp_size > 1:
            self.tp_mesh = init_device_mesh("cuda", (self.tp_size,))
            self.tp_group = self.tp_mesh.get_group()
            self.tp_rank = int(self.tp_mesh.get_local_rank())
        elif self.dp_size > 1:
            self.dp_group = dist.group.WORLD
            self.dp_rank = self.rank

        # Cast model to bf16 (or requested dtype) and move to GPU
        target_dtype = torch.bfloat16 if getattr(training_args, "bf16", False) else next(model.parameters()).dtype
        model = model.to(device=self.device, dtype=target_dtype)
        model.config.use_cache = False

        # Apply TP+SP (within tp_mesh) or 1-GPU fusion & construct runner
        self.runner = None
        self.sparse_1g_runner = None
        self._dp_buckets = None
        self.config = model.config
        mtype = self.config.model_type

        if self.tp_size > 1:
            if mtype == "tphc-llama":
                from models.modeling_llama_tphc import apply_tensor_parallel
                model = apply_tensor_parallel(model, self.tp_mesh, tp_sp=True)
            elif mtype == "mhc-llama":
                from models.modeling_llama_mhc import apply_tensor_parallel
                model = apply_tensor_parallel(model, self.tp_mesh, tp_sp=True)
            elif mtype == "llama":
                model = apply_vanilla_llama_tp_sp(model, self.tp_mesh)
            else:
                raise ValueError(f"Unsupported model_type={mtype} for tp_size={self.tp_size}")

            from models.two_mb_overlap import TwoMicrobatchTpSpRunner
            self.runner = TwoMicrobatchTpSpRunner(
                model,
                compile=self.compile_runner,
                compile_mode=self.compile_mode,
                graph_mode=self.full_cudagraph,
            )
            self.tp_group = self.runner.group
            runner_name = "TwoMicrobatchTpSpRunner"
        else:
            if mtype == "tphc-llama":
                from models.modeling_llama_tphc import prepare_fused_hc
                model = prepare_fused_hc(model)
                N = int(getattr(self.config, "num_streams", 4))
                G = int(getattr(self.config, "num_groups", 4))
                U = int(getattr(self.config, "num_updates", 4))
                if N in (4, 8, 16) and G == 4 and U == 4:
                    from models.single_gpu_sparse import SingleGpuSparseTphcRunner
                    self.sparse_1g_runner = SingleGpuSparseTphcRunner(
                        model, compile=self.compile_runner, compile_mode=self.compile_mode
                    )
                    runner_name = "SingleGpuSparseTphcRunner"
                else:
                    if self.compile_runner:
                        model.forward = torch.compile(model.forward, mode=self.compile_mode)
                    runner_name = "CompiledFused1GPU"
            elif mtype == "mhc-llama":
                from models.modeling_llama_mhc import prepare_fused_hc
                model = prepare_fused_hc(model)
                if self.compile_runner:
                    eff_mode = "max-autotune-no-cudagraphs" if (self.full_cudagraph and self.compile_mode == "max-autotune") else self.compile_mode
                    model.forward = torch.compile(model.forward, mode=eff_mode)
                runner_name = "CompiledFusedMHC1GPU"
            elif mtype == "llama":
                _patch_llama_1gpu_fa2(model)
                if self.compile_runner:
                    eff_mode = "max-autotune-no-cudagraphs" if (self.full_cudagraph and self.compile_mode == "max-autotune") else self.compile_mode
                    model.forward = torch.compile(model.forward, mode=eff_mode)
                runner_name = "CompiledFA2Llama1GPU"
            else:
                raise ValueError(f"Unsupported model_type={mtype} for FastCLMTrainer")

        self.model = model

        if self.dp_size > 1:
            dp_src = dist.get_global_rank(self.dp_group, 0)
            with torch.no_grad():
                for p in self.model.parameters():
                    t = p._local_tensor if isinstance(p, DTensor) else p.data
                    dist.broadcast(t, src=dp_src, group=self.dp_group)

        # Classify TP-sharded vs replicated params for exact global TP grad norm clipping
        if self.runner is not None:
            bb_ids = {id(p) for tup in self.runner._bb_params for p in tup}
            bb_ids.add(id(self.model.lm_head.weight))
            self._sharded_params = [p for p in self.model.parameters() if p.requires_grad and id(p) in bb_ids]
            self._replicated_params = [p for p in self.model.parameters() if p.requires_grad and id(p) not in bb_ids]
        else:
            self._sharded_params = [p for p in self.model.parameters() if p.requires_grad]
            self._replicated_params = []

        # Optimizer
        betas = (float(getattr(training_args, "adam_beta1", 0.9)), float(getattr(training_args, "adam_beta2", 0.999)))
        eps = float(getattr(training_args, "adam_epsilon", 1e-8))
        self.optimizer = _build_fast_optimizer(
            self.model,
            lr=float(training_args.learning_rate),
            weight_decay=float(training_args.weight_decay),
            betas=betas,
            eps=eps,
            capturable=self.full_cudagraph,
            device=self.device,
        )

        # Training state
        self.global_step = 0
        self.epoch = 0.0
        self.best_eval_loss = float("inf")
        self.best_checkpoint: Optional[str] = None
        self._saved_checkpoints: list[str] = []

        if self.is_main:
            local_params = sum((p.to_local() if isinstance(p, DTensor) else p).numel() for p in self.model.parameters())
            logger.info(
                f"[FastCLMTrainer] runner={runner_name} | model={mtype} | "
                f"world={self.world} (dp={self.dp_size} x tp={self.tp_size}) | "
                f"local_params={local_params/1e6:.1f}M | dtype={target_dtype} | "
                f"compile={self.compile_runner}({self.compile_mode}) | full_cudagraph={self.full_cudagraph}"
            )

    def _build_lr_scheduler(self, total_opt_steps: int):
        # Lightweight 1-param dummy optimizer solely to drive HF's exact get_scheduler math
        dummy_p = nn.Parameter(torch.zeros(1))
        dummy_opt = torch.optim.SGD([dummy_p], lr=float(self.args.learning_rate))
        if getattr(self.args, "warmup_steps", 0) > 0:
            warmup_steps = int(self.args.warmup_steps)
        else:
            warmup_steps = int(round(float(getattr(self.args, "warmup_ratio", 0.0)) * total_opt_steps))
        sched_type = getattr(self.args, "lr_scheduler_type", "cosine")
        sched = get_scheduler(
            name=sched_type,
            optimizer=dummy_opt,
            num_warmup_steps=warmup_steps,
            num_training_steps=max(1, total_opt_steps),
        )
        return sched, dummy_opt

    def _make_train_loader(self, epoch_idx: int, batch_size: int) -> DataLoader:
        # All TP ranks in the same DP replica iterate identical batches in lockstep;
        # distinct DP replicas get disjoint batch-interleaved shards so DP=d,GA=g
        # processes the exact same global batch per step as DP=1,GA=d*g!
        n = len(self.train_dataset)
        g = torch.Generator()
        g.manual_seed(int(self.args.seed) + int(epoch_idx))
        perm = torch.randperm(n, generator=g).tolist()
        if self.dp_size > 1:
            global_micro = batch_size * self.dp_size
            n_global_batches = n // global_micro
            shard_indices: list[int] = []
            for b_idx in range(n_global_batches):
                start = b_idx * global_micro + self.dp_rank * batch_size
                shard_indices.extend(perm[start : start + batch_size])
        else:
            shard_indices = perm
        return DataLoader(
            self.train_dataset,
            batch_size=batch_size,
            sampler=shard_indices,
            collate_fn=default_data_collator,
            drop_last=True,
            pin_memory=True,
            num_workers=int(getattr(self.args, "dataloader_num_workers", 0)),
        )

    def _forward_backward_one(
        self, input_ids: torch.Tensor, labels: torch.Tensor, sync_sp_grads: bool
    ) -> torch.Tensor:
        if self.runner is not None:
            loss_val, _ = self.runner.forward_backward(
                input_ids, labels, return_logits=False, sync_sp_grads=sync_sp_grads
            )
            if isinstance(loss_val, torch.Tensor):
                return loss_val.float()
            return torch.tensor(float(loss_val), dtype=torch.float32, device=self.device)
        elif self.sparse_1g_runner is not None:
            loss_t, _ = self.sparse_1g_runner.forward_backward(input_ids, labels, return_logits=False)
            return loss_t.detach().float()
        else:
            out = self.model(input_ids=input_ids, labels=labels)
            out.loss.backward()
            return out.loss.detach().float()

    def _init_dp_buckets(self, max_bucket_bytes: int = 64 * 1024 * 1024) -> None:
        # Group all parameters with active grads by dtype into fixed-address flat buckets
        # (2 _foreach_copy_ kernels + 1 NCCL AllReduce per bucket, 100% CUDAGraph-safe).
        by_dtype: dict[torch.dtype, list[nn.Parameter]] = {}
        for p in self.model.parameters():
            if not p.requires_grad or p.grad is None:
                continue
            g = p.grad._local_tensor if isinstance(p.grad, DTensor) else p.grad
            by_dtype.setdefault(g.dtype, []).append(p)

        buckets: list[tuple[torch.Tensor, list[torch.Tensor], list[nn.Parameter]]] = []
        for dtype, params in by_dtype.items():
            elem_size = torch.empty((), dtype=dtype).element_size()
            max_elems = max(1, max_bucket_bytes // elem_size)
            cur_params: list[nn.Parameter] = []
            cur_elems = 0

            def _flush():
                nonlocal cur_params, cur_elems
                if not cur_params:
                    return
                buf = torch.empty(cur_elems, dtype=dtype, device=self.device)
                views: list[torch.Tensor] = []
                off = 0
                for pp in cur_params:
                    gg = pp.grad._local_tensor if isinstance(pp.grad, DTensor) else pp.grad
                    n = gg.numel()
                    views.append(buf[off : off + n].view(gg.shape))
                    off += n
                buckets.append((buf, views, cur_params))
                cur_params = []
                cur_elems = 0

            for p in params:
                g = p.grad._local_tensor if isinstance(p.grad, DTensor) else p.grad
                n = g.numel()
                if cur_params and cur_elems + n > max_elems:
                    _flush()
                cur_params.append(p)
                cur_elems += n
            _flush()
        self._dp_buckets = buckets

    def _allreduce_dp_grads(self) -> None:
        if self._dp_buckets is None:
            self._init_dp_buckets()
        for flat_buf, flat_views, bucket_params in self._dp_buckets:
            grads = [
                p.grad._local_tensor if isinstance(p.grad, DTensor) else p.grad
                for p in bucket_params
            ]
            torch._foreach_copy_(flat_views, grads)
            dist.all_reduce(flat_buf, op=dist.ReduceOp.SUM, group=self.dp_group)
            torch._foreach_copy_(grads, flat_views)

    def _run_opt_step_body(
        self,
        ids_list: list[torch.Tensor],
        labels_list: list[torch.Tensor],
        grad_accum: int,
        set_to_none: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.optimizer.zero_grad(set_to_none=set_to_none)
        loss_sum = torch.zeros((), dtype=torch.float32, device=self.device)
        for ga in range(grad_accum):
            loss_t = self._forward_backward_one(
                ids_list[ga], labels_list[ga], sync_sp_grads=(ga == grad_accum - 1)
            )
            loss_sum = loss_sum + loss_t
        avg_loss = loss_sum * (1.0 / float(grad_accum))
        if self.dp_size > 1:
            self._allreduce_dp_grads()
            dist.all_reduce(avg_loss, op=dist.ReduceOp.SUM, group=self.dp_group)
            avg_loss = avg_loss * (1.0 / float(self.dp_size))
        grad_norm = _scale_and_clip_grads_tp(
            self._sharded_params,
            self._replicated_params,
            grad_scale=1.0 / float(grad_accum * self.dp_size),
            max_grad_norm=float(getattr(self.args, "max_grad_norm", 1.0)),
            tp_group=self.tp_group,
            device=self.device,
        )
        self.optimizer.step()
        return avg_loss, grad_norm

    def save_checkpoint(self, out_dir: str, lr_scheduler=None, is_final: bool = False) -> None:
        out_path = Path(out_dir)
        if self.is_main:
            out_path.mkdir(parents=True, exist_ok=True)
        if self.world > 1:
            dist.barrier()

        # Save per-TP-shard model & optimizer state from dp_rank==0 only (zero OOM & DP-size agnostic!)
        rank_tag = f"_rank{self.tp_rank}" if self.tp_size > 1 else ""
        if self.dp_rank == 0:
            # Strip DTensor wrappers so checkpoints are mesh-agnostic & resumable across any DP size
            clean_sd = {
                k: (v._local_tensor.detach().cpu() if isinstance(v, DTensor) else v.detach().cpu())
                if isinstance(v, torch.Tensor)
                else v
                for k, v in self.model.state_dict().items()
            }
            torch.save(clean_sd, out_path / f"model{rank_tag}.pt")
            if not is_final:
                torch.save(self.optimizer.state_dict(), out_path / f"optimizer{rank_tag}.pt")

        if self.is_main:
            self.config.save_pretrained(out_path)
            if self.tokenizer is not None:
                self.tokenizer.save_pretrained(out_path)
            state = {
                "global_step": self.global_step,
                "epoch": self.epoch,
                "best_eval_loss": self.best_eval_loss,
                "best_checkpoint": self.best_checkpoint,
                "tp_size": self.tp_size,
                "dp_size": self.dp_size,
                "tp_world_size": self.tp_size,
                "lr_scheduler_state": lr_scheduler.state_dict() if lr_scheduler is not None else None,
            }
            (out_path / "fast_trainer_state.json").write_text(json.dumps(state, indent=2))

        if self.world > 1:
            dist.barrier()

        if not is_final:
            self._saved_checkpoints.append(str(out_path))
            limit = getattr(self.args, "save_total_limit", None)
            if limit is not None and limit > 0:
                while len(self._saved_checkpoints) > limit:
                    oldest = self._saved_checkpoints.pop(0)
                    if oldest == self.best_checkpoint:
                        # Keep best checkpoint; drop the next oldest if possible
                        if self._saved_checkpoints:
                            self._saved_checkpoints.insert(0, oldest)
                            oldest = self._saved_checkpoints.pop(1)
                        else:
                            self._saved_checkpoints.append(oldest)
                            break
                    if self.is_main and os.path.isdir(oldest):
                        shutil.rmtree(oldest, ignore_errors=True)
            if self.world > 1:
                dist.barrier()

    def load_checkpoint(self, ckpt_dir: str, lr_scheduler=None) -> None:
        ckpt_path = Path(ckpt_dir)
        rank_tag = f"_rank{self.tp_rank}" if self.tp_size > 1 else ""
        model_file = ckpt_path / f"model{rank_tag}.pt"
        if not model_file.exists():
            raise FileNotFoundError(f"Checkpoint file not found: {model_file}")

        raw_sd = torch.load(model_file, map_location=self.device, weights_only=False)
        cur_sd = self.model.state_dict()
        state_dict = {}
        for k, v in raw_sd.items():
            if isinstance(v, DTensor):
                v = v._local_tensor
            cur = cur_sd.get(k, None)
            if isinstance(cur, DTensor) and isinstance(v, torch.Tensor):
                state_dict[k] = DTensor.from_local(
                    v.to(device=self.device, dtype=cur._local_tensor.dtype),
                    cur.device_mesh,
                    cur.placements,
                    run_check=False,
                )
            else:
                state_dict[k] = v
        self.model.load_state_dict(state_dict, strict=True)
        self.optimizer.rebind_dt_proxies()

        opt_file = ckpt_path / f"optimizer{rank_tag}.pt"
        if opt_file.exists():
            opt_sd = torch.load(opt_file, map_location=self.device, weights_only=False)
            self.optimizer.load_state_dict(opt_sd)

        state_file = ckpt_path / "fast_trainer_state.json"
        if state_file.exists():
            st = json.loads(state_file.read_text())
            self.global_step = int(st.get("global_step", 0))
            self.epoch = float(st.get("epoch", 0.0))
            self.best_eval_loss = float(st.get("best_eval_loss", float("inf")))
            self.best_checkpoint = st.get("best_checkpoint", None)
            if lr_scheduler is not None and st.get("lr_scheduler_state") is not None:
                lr_scheduler.load_state_dict(st["lr_scheduler_state"])

        if self.runner is not None:
            self.runner._prefill_w_folded = None
        if self.sparse_1g_runner is not None:
            self.sparse_1g_runner._prefill_w_folded = None
        if self.world > 1:
            dist.barrier()
        if self.is_main:
            logger.info(f"[FastCLMTrainer] Resumed from {ckpt_dir} at global_step={self.global_step}")

    def train(self, resume_from_checkpoint: Optional[str] = None) -> dict[str, Any]:
        if self.train_dataset is None:
            raise ValueError("train_dataset is required for train()")

        bs = int(self.args.per_device_train_batch_size)
        grad_accum = int(getattr(self.args, "gradient_accumulation_steps", 1))
        if self.runner is not None and (bs < 2 or bs % 2 != 0):
            raise ValueError(
                f"TwoMicrobatchTpSpRunner (--tp_sp) requires even per_device_train_batch_size >= 2, got {bs}"
            )

        batches_per_epoch = len(self.train_dataset) // (bs * self.dp_size)
        opt_steps_per_epoch = max(1, batches_per_epoch // grad_accum)
        if getattr(self.args, "max_steps", -1) and int(self.args.max_steps) > 0:
            total_opt_steps = int(self.args.max_steps)
            num_epochs = math.ceil(total_opt_steps / opt_steps_per_epoch)
        else:
            num_epochs = max(1, int(math.ceil(float(self.args.num_train_epochs))))
            total_opt_steps = int(round(float(self.args.num_train_epochs) * opt_steps_per_epoch))

        lr_scheduler, dummy_opt = self._build_lr_scheduler(total_opt_steps)

        if resume_from_checkpoint is not None:
            self.load_checkpoint(resume_from_checkpoint, lr_scheduler=lr_scheduler)

        start_epoch = int(self.global_step // opt_steps_per_epoch)
        skip_steps_in_start_epoch = int(self.global_step % opt_steps_per_epoch)

        logging_steps = max(1, int(getattr(self.args, "logging_steps", 50)))
        eval_strategy = str(getattr(self.args, "eval_strategy", "no")).lower()
        eval_steps = int(getattr(self.args, "eval_steps", 500) or 500)
        save_strategy = str(getattr(self.args, "save_strategy", "no")).lower()
        save_steps = int(getattr(self.args, "save_steps", 500) or 500)

        # CUDAGraph capture state (steps 1..2 run eagerly on real batches to warm up
        # without corrupting weights; step 3 captures the static graph and replays!)
        cg_stream = torch.cuda.Stream() if self.full_cudagraph else None
        cg_graph: Optional[torch.cuda.CUDAGraph] = None
        cg_warmup_done = 0
        static_ids: Optional[list[torch.Tensor]] = None
        static_labels: Optional[list[torch.Tensor]] = None
        static_loss: Optional[torch.Tensor] = None
        static_gnorm: Optional[torch.Tensor] = None

        self.model.train()
        t_train_start = time.perf_counter()
        t_log_start = t_train_start
        running_loss = 0.0
        running_steps = 0
        total_loss_accum = 0.0
        total_steps_run = 0
        tokens_per_opt_step = None

        if self.is_main:
            logger.info(
                f"[FastCLMTrainer] Starting training: epochs={num_epochs}, "
                f"total_opt_steps={total_opt_steps}, batch_size={bs}, grad_accum={grad_accum}, "
                f"dp={self.dp_size}, tp={self.tp_size}, global_batch={bs * grad_accum * self.dp_size}"
            )

        for ep in range(start_epoch, num_epochs):
            loader = self._make_train_loader(ep, bs)
            loader_iter = iter(loader)

            if ep == start_epoch and skip_steps_in_start_epoch > 0:
                for _ in range(skip_steps_in_start_epoch * grad_accum):
                    next(loader_iter, None)

            for step_in_ep in range(
                skip_steps_in_start_epoch if ep == start_epoch else 0, opt_steps_per_epoch
            ):
                if self.global_step >= total_opt_steps:
                    break

                micro_ids = []
                micro_labels = []
                eof = False
                for _ in range(grad_accum):
                    batch = next(loader_iter, None)
                    if batch is None:
                        eof = True
                        break
                    micro_ids.append(batch["input_ids"].to(self.device, non_blocking=True))
                    micro_labels.append(batch["labels"].to(self.device, non_blocking=True))
                if eof:
                    break

                if tokens_per_opt_step is None:
                    tokens_per_opt_step = int(micro_ids[0].numel()) * grad_accum * self.dp_size

                cur_lr = float(lr_scheduler.get_last_lr()[0])
                self.optimizer.set_lr(cur_lr)

                if self.full_cudagraph:
                    assert cg_stream is not None
                    if static_ids is None:
                        static_ids = [t.clone() for t in micro_ids]
                        static_labels = [t.clone() for t in micro_labels]
                    else:
                        for ga in range(grad_accum):
                            static_ids[ga].copy_(micro_ids[ga], non_blocking=True)
                            static_labels[ga].copy_(micro_labels[ga], non_blocking=True)

                    if cg_warmup_done < 2:
                        # Real eager warmup on cg_stream (first 2 real batches -> zero corruption!)
                        cg_stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(cg_stream):
                            step_loss_t, step_gnorm_t = self._run_opt_step_body(
                                static_ids, static_labels, grad_accum, set_to_none=False
                            )
                        cg_stream.synchronize()
                        cg_warmup_done += 1
                    else:
                        if cg_graph is None:
                            cg_stream.synchronize()
                            gc.collect()
                            torch.cuda.empty_cache()
                            if self.world > 1:
                                dist.barrier()
                            cg_graph = torch.cuda.CUDAGraph()
                            # Recording does NOT execute kernels -> weights stay at exact step 2!
                            with torch.cuda.graph(cg_graph, stream=cg_stream):
                                static_loss, static_gnorm = self._run_opt_step_body(
                                    static_ids, static_labels, grad_accum, set_to_none=False
                                )
                            cg_stream.synchronize()
                            if self.world > 1:
                                dist.barrier()
                            torch.cuda.reset_peak_memory_stats()

                        # Re-copy step 3's (and all subsequent steps') live inputs + LR, then replay!
                        self.optimizer.set_lr(cur_lr)
                        cg_stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(cg_stream):
                            cg_graph.replay()
                        cg_stream.synchronize()
                        step_loss_t, step_gnorm_t = static_loss, static_gnorm
                else:
                    step_loss_t, step_gnorm_t = self._run_opt_step_body(
                        micro_ids, micro_labels, grad_accum, set_to_none=True
                    )
                    if total_steps_run == 1:
                        torch.cuda.reset_peak_memory_stats()

                # Advance LR scheduler in sync with optimizer step
                dummy_opt.step()
                lr_scheduler.step()

                self.global_step += 1
                self.epoch = self.global_step / float(opt_steps_per_epoch)
                loss_val = float(step_loss_t.item())
                running_loss += loss_val
                running_steps += 1
                total_loss_accum += loss_val
                total_steps_run += 1

                if self.global_step % logging_steps == 0 or self.global_step == total_opt_steps:
                    torch.cuda.synchronize()
                    now = time.perf_counter()
                    dt = max(1e-6, now - t_log_start)
                    ms_step = (dt / running_steps) * 1000.0
                    tok_s = (tokens_per_opt_step * running_steps) / dt
                    peak_gib = torch.cuda.max_memory_allocated() / (1024 ** 3)
                    gnorm_val = float(step_gnorm_t.item())
                    if self.is_main:
                        logger.info(
                            f"step={self.global_step}/{total_opt_steps} | epoch={self.epoch:.3f} | "
                            f"loss={running_loss / running_steps:.4f} | lr={cur_lr:.2e} | "
                            f"grad_norm={gnorm_val:.3f} | {ms_step:.1f} ms/step | "
                            f"{tok_s:,.0f} tok/s | peak={peak_gib:.2f} GiB"
                        )
                    running_loss = 0.0
                    running_steps = 0
                    t_log_start = now

                # Periodic evaluation
                eval_metrics = None
                if (
                    self.eval_dataset is not None
                    and "steps" in eval_strategy
                    and self.global_step % eval_steps == 0
                ):
                    eval_metrics = self.evaluate()
                    self.model.train()

                # Periodic checkpointing
                if "steps" in save_strategy and self.global_step % save_steps == 0:
                    ckpt_dir = os.path.join(self.args.output_dir, f"checkpoint-{self.global_step}")
                    if eval_metrics is not None and eval_metrics["eval_loss"] < self.best_eval_loss:
                        self.best_eval_loss = eval_metrics["eval_loss"]
                        self.best_checkpoint = ckpt_dir
                    self.save_checkpoint(ckpt_dir, lr_scheduler=lr_scheduler, is_final=False)

            if self.global_step >= total_opt_steps:
                break

            if self.eval_dataset is not None and "epoch" in eval_strategy:
                eval_metrics = self.evaluate()
                self.model.train()
                if "epoch" in save_strategy:
                    ckpt_dir = os.path.join(self.args.output_dir, f"checkpoint-{self.global_step}")
                    if eval_metrics["eval_loss"] < self.best_eval_loss:
                        self.best_eval_loss = eval_metrics["eval_loss"]
                        self.best_checkpoint = ckpt_dir
                    self.save_checkpoint(ckpt_dir, lr_scheduler=lr_scheduler, is_final=False)

        if cg_graph is not None:
            del cg_graph
            cg_graph = None
            torch.cuda.synchronize()

        if getattr(self.args, "load_best_model_at_end", False) and self.best_checkpoint is not None:
            if os.path.isdir(self.best_checkpoint):
                self.load_checkpoint(self.best_checkpoint, lr_scheduler=None)

        total_time = time.perf_counter() - t_train_start
        avg_train_loss = total_loss_accum / max(1, total_steps_run)
        metrics = {
            "train_runtime": total_time,
            "train_steps_per_second": total_steps_run / max(1e-6, total_time),
            "train_loss": avg_train_loss,
            "global_step": self.global_step,
            "epoch": self.epoch,
            "peak_mem_gib": torch.cuda.max_memory_allocated() / (1024 ** 3),
        }
        return metrics

    @torch.no_grad()
    def evaluate(self) -> dict[str, float]:
        if self.eval_dataset is None:
            raise ValueError("eval_dataset is required for evaluate()")

        self.model.eval()
        # Invalidate any cached pre-folded Prefill weights so eval uses live trained weights!
        if self.runner is not None:
            self.runner._prefill_w_folded = None
        if self.sparse_1g_runner is not None:
            self.sparse_1g_runner._prefill_w_folded = None

        eval_bs = int(getattr(self.args, "per_device_eval_batch_size", self.args.per_device_train_batch_size))
        if self.runner is not None and eval_bs % 2 != 0:
            eval_bs = max(2, eval_bs + 1)

        if self.dp_size > 1:
            eval_sampler = list(range(self.dp_rank, len(self.eval_dataset), self.dp_size))
        else:
            eval_sampler = SequentialSampler(self.eval_dataset)
        loader = DataLoader(
            self.eval_dataset,
            batch_size=eval_bs,
            sampler=eval_sampler,
            collate_fn=default_data_collator,
            drop_last=False,
            pin_memory=True,
            num_workers=int(getattr(self.args, "dataloader_num_workers", 0)),
        )

        total_nll = 0.0
        total_tokens = 0
        total_correct = 0
        t0 = time.perf_counter()

        for batch in loader:
            input_ids = batch["input_ids"].to(self.device, non_blocking=True)
            labels = batch["labels"].to(self.device, non_blocking=True)
            b_orig = input_ids.shape[0]

            if self.runner is not None:
                # TwoMicrobatchTpSpRunner.forward_only requires even batch_size >= 2
                if b_orig < 2 or b_orig % 2 != 0:
                    pad_ids = torch.cat([input_ids, input_ids[:1]], dim=0)
                    logits = self.runner.forward_only(pad_ids)[:b_orig]
                else:
                    logits = self.runner.forward_only(input_ids)
            elif self.sparse_1g_runner is not None:
                logits = self.sparse_1g_runner.forward_only(input_ids)
            else:
                logits = self.model(input_ids=input_ids).logits

            shift_logits = logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            valid_mask = shift_labels.ne(-100)
            n_valid = int(valid_mask.sum().item())
            if n_valid > 0:
                loss_sum = F.cross_entropy(
                    shift_logits.view(-1, shift_logits.size(-1)).float(),
                    shift_labels.view(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_nll += float(loss_sum.item())
                preds = shift_logits.argmax(dim=-1)
                total_correct += int(((preds == shift_labels) & valid_mask).sum().item())
                total_tokens += n_valid

        if self.dp_size > 1:
            stats = torch.tensor(
                [total_nll, float(total_tokens), float(total_correct)],
                dtype=torch.float64,
                device=self.device,
            )
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=self.dp_group)
            total_nll = float(stats[0].item())
            total_tokens = int(round(stats[1].item()))
            total_correct = int(round(stats[2].item()))

        eval_loss = total_nll / max(1, total_tokens)
        eval_acc = total_correct / max(1, total_tokens)
        try:
            ppl = math.exp(eval_loss)
        except OverflowError:
            ppl = float("inf")
        dt = time.perf_counter() - t0

        metrics = {
            "eval_loss": eval_loss,
            "perplexity": ppl,
            "eval_accuracy": eval_acc,
            "eval_runtime": dt,
            "eval_tokens": total_tokens,
        }
        if self.is_main:
            logger.info(
                f"[Eval step={self.global_step}] eval_loss={eval_loss:.4f} | "
                f"ppl={ppl:.2f} | acc={eval_acc:.4f} | time={dt:.2f}s"
            )
        return metrics

    def save_model(self, output_dir: Optional[str] = None) -> None:
        self.save_checkpoint(output_dir or self.args.output_dir, is_final=True)

    def save_metrics(self, split: str, metrics: dict[str, Any]) -> None:
        if not self.is_main:
            return
        out_path = Path(self.args.output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        (out_path / f"{split}_results.json").write_text(json.dumps(metrics, indent=2))
