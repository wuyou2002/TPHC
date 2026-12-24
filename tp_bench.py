#!/usr/bin/env python
"""TP4 training-efficiency benchmark: tphc-llama vs mhc-llama.

No checkpoints, no lr schedule — just: same data, same batch, N steps,
report median s/step, tokens/s, and peak memory per rank.

Launch: torchrun --nproc_per_node=4 tp_bench.py --config_name configs/tinyllama_tphc.json
"""
import argparse
import os
import statistics
import time
import types

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor

import models  # noqa: F401
from transformers import AutoConfig, AutoModelForCausalLM


class _PrefillWriteOnlyStaticKV:
    """Zero-4D-mask static KV buffer wrapper for 1-GPU Llama / mHC4 Prefill.
    Writes prefill (k, v) in-place into [L, B, n_kv, max_cache_len, hd] and returns
    the unpadded [B, n_kv, S, hd] tensors so SDPA stays on FlashAttention-2 (is_causal=True)
    and remains 100% CUDAGraph capturable."""

    _prefill_causal_only = True

    def __init__(self, num_layers: int, batch_size: int, n_kv: int, max_cache_len: int,
                 head_dim: int, dtype: torch.dtype, device: torch.device):
        # Separate 4D buffer per layer so torch.compile functionalization sees 1 mutation per
        # tensor (no cross-layer alias cloning of a giant 5D KV buffer).
        self.k = [torch.empty((batch_size, n_kv, max_cache_len, head_dim), dtype=dtype, device=device) for _ in range(num_layers)]
        self.v = [torch.empty((batch_size, n_kv, max_cache_len, head_dim), dtype=dtype, device=device) for _ in range(num_layers)]

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
        s = key_states.shape[-2]
        self.k[layer_idx][:, :, :s, :].copy_(key_states)
        self.v[layer_idx][:, :, :s, :].copy_(value_states)
        return key_states, value_states

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return 0

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int):
        return cache_position.shape[0], 0


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--config_name", required=True)
    p.add_argument("--config_overrides", default=None)
    p.add_argument("--num_steps", type=int, default=30)
    p.add_argument("--warmup_steps", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--block_size", type=int, default=2048)
    p.add_argument("--shard_pre_mapping", action="store_true",
                   help="tphc-llama only: shard the PreMapping gate projection "
                        "along its output dim so each rank computes only its local fractions")
    p.add_argument("--shard_streams", action="store_true",
                   help="tphc-llama only (route C): shard the residual stream dim across "
                        "TP ranks — mapping gates partial + reduce-scatter read/write, "
                        "o_proj/down stop all-gathering. Dense N==U regime only.")
    p.add_argument("--tp_sp", action="store_true",
                   help="tphc-llama / mhc-llama / llama: sequence-parallel residual streams "
                        "(AllToAll for TPHC, Megatron SP AG/RS for mHC & vanilla Llama) — 1.5C forward comm, requires block_size % tp == 0.")
    p.add_argument("--compile", action="store_true",
                   help="torch.compile(model.forward) with mode=default: aot_autograd compiles "
                        "fwd AND bwd (fusion of the elementwise-heavy mapping/backward chains). "
                        "No cudagraphs (mode=reduce-overhead is unsafe for training + NCCL).")
    p.add_argument("--compile_mode", default="default", choices=["default", "reduce-overhead", "max-autotune"],
                   help="torch.compile mode. max-autotune: Triton GEMM templates + epilogue fusion "
                        "(e.g. the res-mix bmm + add), at a much longer compile time.")
    p.add_argument("--build_layerwise", action="store_true",
                   help="deprecated (tp_infer.py removed); use --gpu_init instead.")
    p.add_argument("--forward_only", action="store_true",
                   help="measure forward only (no labels/CE, no_grad, no optimizer); pair with "
                        "--kv_cache for full static KV-buffer prefill with FlashAttention-2 + CUDAGraph.")
    p.add_argument("--fused_adamw", action="store_true",
                   help="use AdamW(fused=True) for all plain local tensors (DTensors, e.g. lm_head, "
                        "use a separate foreach=False optimizer)")
    p.add_argument("--two_mb_overlap", action="store_true",
                   help="split batch into 2 microbatches with async compute-comm stream overlap "
                        "(requires --tp_sp and even batch_size >= 2)")
    p.add_argument("--gpu_init", action="store_true",
                   help="construct model directly on GPU (~0.5s vs ~200s CPU init) and reset "
                        "peak memory stats after TP sharding to report true step peak memory")
    p.add_argument("--full_cudagraph", action="store_true",
                   help="capture entire training step (zero_grad + forward + NCCL + backward + "
                        "AdamW) into a single CUDA Graph to eliminate inter-collective CPU gaps")
    p.add_argument("--kv_cache", action="store_true",
                   help="with --forward_only: pre-allocate static K/V buffers [L, B, n_kv_local, "
                        "block_size + kv_cache_extra, hd] and write prefill K/V in-place without "
                        "4D mask (keeps FlashAttention-2 + full_cudagraph + two_mb_overlap)")
    p.add_argument("--kv_cache_extra", type=int, default=144,
                   help="extra decode capacity appended to block_size for --kv_cache "
                        "(default 144 = warmup_decode(8) + decode_tokens(128) + 8)")
    p.add_argument("--seed", type=int, default=1234)
    return p.parse_args()


def apply_vanilla_llama_tp(model, mesh, tp_sp: bool = False):
    """Apply TP (or zero-DTensor Megatron TP+SP) to vanilla HuggingFace LlamaForCausalLM."""
    from torch.distributed.tensor import Replicate
    from torch.distributed.tensor.parallel import (
        ColwiseParallel, RowwiseParallel, parallelize_module,
    )
    tp_size = mesh.size()
    if tp_size == 1:
        # match mhc/tphc (plain model at tp==1): running the Megatron
        # DTensor plan on a 1-rank mesh adds ~9 GiB of DTensor autograd
        # overhead in the compiled graph.
        return model

    if not tp_sp:
        return parallelize_module(model, mesh, {
            "model.layers.*.self_attn.q_proj": ColwiseParallel(),
            "model.layers.*.self_attn.k_proj": ColwiseParallel(),
            "model.layers.*.self_attn.v_proj": ColwiseParallel(),
            "model.layers.*.self_attn.o_proj": RowwiseParallel(),
            "model.layers.*.mlp.gate_proj": ColwiseParallel(),
            "model.layers.*.mlp.up_proj": ColwiseParallel(),
            "model.layers.*.mlp.down_proj": RowwiseParallel(),
            "lm_head": ColwiseParallel(output_layouts=Replicate()),
        })

    # Zero-DTensor Megatron TP+SP (apples-to-apples with mHC4 + tp_sp & TPHC4 + tp_sp)
    from transformers.cache_utils import DynamicCache
    from transformers.masking_utils import create_causal_mask
    from transformers.modeling_outputs import BaseModelOutputWithPast
    from models.modeling_llama_mhc import (
        LocalColwiseLinear,
        PartialRowwiseLinear,
        _TpAllGatherSeq,
        _TpGatherSeq,
        _TpReduceScatterSeq,
        _TpSliceSeq,
        _register_sp_grad_sync,
    )

    cfg = model.config
    if (cfg.num_attention_heads % tp_size != 0
            or cfg.num_key_value_heads % tp_size != 0
            or cfg.intermediate_size % tp_size != 0
            or cfg.hidden_size % tp_size != 0
            or cfg.vocab_size % tp_size != 0):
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

    def _tp_sp_layer_forward(
        self,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        use_cache=False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        grp, _, tp = self._tp_sp
        residual = hidden_states                                        # (b, s/tp, h)
        hs = self.input_layernorm(hidden_states)                        # (b, s/tp, h)
        hs = _TpAllGatherSeq.apply(hs, grp, tp)                         # (b, s, h)
        attn_out, _ = self.self_attn(
            hidden_states=hs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )                                                               # (b, s, h) partial
        attn_out = _TpReduceScatterSeq.apply(attn_out, grp, tp)         # (b, s/tp, h)
        hidden_states = residual + attn_out

        residual = hidden_states
        hs = self.post_attention_layernorm(hidden_states)               # (b, s/tp, h)
        hs = _TpAllGatherSeq.apply(hs, grp, tp)                         # (b, s, h)
        hs = self.mlp(hs)                                               # (b, s, h) partial
        hs = _TpReduceScatterSeq.apply(hs, grp, tp)                     # (b, s/tp, h)
        hidden_states = residual + hs
        return hidden_states

    def _tp_sp_model_forward(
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
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)
        if cache_position is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            cache_position = torch.arange(
                past_seen_tokens, past_seen_tokens + inputs_embeds.shape[1], device=inputs_embeds.device
            )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if (
            attention_mask is None
            and past_key_values is None
            and getattr(self.config, "_attn_implementation", "sdpa") == "sdpa"
        ):
            # Avoid HF 4.57 materializing a 4D bool causal mask (which forces PyTorch SDPA
            # to fall back from FlashAttention-2 to slower SM80 fmha_cutlass + repeat_kv).
            causal_mask = None
        else:
            causal_mask = create_causal_mask(
                config=self.config,
                input_embeds=inputs_embeds,
                attention_mask=attention_mask,
                cache_position=cache_position,
                past_key_values=past_key_values,
                position_ids=position_ids,
            )
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)

        grp, r, tp = self._tp_sp
        if inputs_embeds.shape[1] % tp != 0:
            raise ValueError(f"tp_sp requires seq_len ({inputs_embeds.shape[1]}) divisible by TP size ({tp})")
        hidden_states = _TpSliceSeq.apply(inputs_embeds, grp, r, tp)    # (b, s/tp, h)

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

        hidden_states = self.norm(hidden_states)                        # (b, s/tp, h)
        hidden_states = _TpGatherSeq.apply(hidden_states, grp, r, tp)   # (b, s, h)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
        )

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
        layer.forward = types.MethodType(_tp_sp_layer_forward, layer)
        sp_params.extend(layer.input_layernorm.parameters())
        sp_params.extend(layer.post_attention_layernorm.parameters())

    model.model._tp_sp = tp_sp_ctx
    model.model.forward = types.MethodType(_tp_sp_model_forward, model.model)
    model._sp_grad_sync_ctrl = _register_sp_grad_sync(sp_params, group)
    return model


def main():
    args = parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = f"cuda:{rank}"
    torch.manual_seed(args.seed)

    config = AutoConfig.from_pretrained(args.config_name)
    config.use_cache = False
    if args.config_overrides:
        config.update_from_string(args.config_overrides)

    if config.model_type == "mhc-llama":
        from models.modeling_llama_mhc import apply_tensor_parallel
        tp_kwargs = {"shard_streams": args.shard_streams,
                     "tp_sp": args.tp_sp}
    elif config.model_type == "tphc-llama":
        from models.modeling_llama_tphc import apply_tensor_parallel
        tp_kwargs = {"shard_pre_mapping": args.shard_pre_mapping,
                     "shard_streams": args.shard_streams,
                     "tp_sp": args.tp_sp}
    elif config.model_type == "llama":
        apply_tensor_parallel = apply_vanilla_llama_tp
        tp_kwargs = {"tp_sp": args.tp_sp}
    else:
        raise ValueError(f"unsupported model_type {config.model_type}")

    if args.build_layerwise:
        raise RuntimeError("--build_layerwise was removed along with tp_infer.py; use --gpu_init instead.")
    else:
        if args.gpu_init:
            with torch.device(device):
                model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16)
        else:
            model = AutoModelForCausalLM.from_config(config, dtype=torch.bfloat16).to(device)
        if world > 1:
            mesh = init_device_mesh("cuda", (world,))
            model = apply_tensor_parallel(model, mesh, **tp_kwargs)
        elif config.model_type == "mhc-llama":
            from models.modeling_llama_mhc import prepare_fused_hc
            model = prepare_fused_hc(model)
        elif config.model_type == "tphc-llama":
            from models.modeling_llama_tphc import prepare_fused_hc
            model = prepare_fused_hc(model)
        elif config.model_type == "llama":
            # Match mHC/TPHC FlashAttention-2 path on 1 GPU (avoid HF 4.57 4D bool mask)
            import types
            from transformers.modeling_outputs import BaseModelOutputWithPast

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
                causal_mask = None if (
                    attention_mask is None
                    and (past_key_values is None or getattr(past_key_values, "_prefill_causal_only", False))
                ) else attention_mask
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
        if args.gpu_init:
            import gc
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
    model.train() if not args.forward_only else model.eval()
    runner = None
    sparse_1g_runner = None
    if args.two_mb_overlap:
        assert args.tp_sp, "--two_mb_overlap requires --tp_sp"
        # --two_mb_overlap supports both training (forward_backward) and prefill (forward_only)
        assert args.batch_size >= 2 and args.batch_size % 2 == 0, "--two_mb_overlap requires even batch_size >= 2"
        from models.two_mb_overlap import TwoMicrobatchTpSpRunner
        runner = TwoMicrobatchTpSpRunner(model, compile=args.compile, compile_mode=args.compile_mode, graph_mode=args.full_cudagraph)
    elif (
        world == 1
        and config.model_type == "tphc-llama"
        and int(getattr(config, "num_streams", 4)) in (4, 8, 16)
        and int(getattr(config, "num_groups", 4)) == 4
        and int(getattr(config, "num_updates", 4)) == 4
        and os.environ.get("TPHC_DISABLE_HC_FUSION", "0") != "1"
    ):
        from models.single_gpu_sparse import SingleGpuSparseTphcRunner
        sparse_1g_runner = SingleGpuSparseTphcRunner(
            model, compile=args.compile, compile_mode=args.compile_mode
        )
    elif args.compile:
        # When --full_cudagraph captures the entire step (including NCCL + AdamW)
        # into ONE outer CUDA Graph, disable Inductor's internal CUDAGraphTrees so
        # capture does not nest while keeping identical autotuned Triton/cuBLAS kernels.
        eff_mode = args.compile_mode
        if args.full_cudagraph:
            if eff_mode == "max-autotune":
                eff_mode = "max-autotune-no-cudagraphs"
            elif eff_mode == "reduce-overhead":
                eff_mode = "default"
        model.forward = torch.compile(model.forward, mode=eff_mode)

    local_params = sum((p.to_local() if isinstance(p, DTensor) else p).numel() for p in model.parameters())
    if rank == 0:
        print(f"model={config.model_type} | local params={local_params/1e6:.1f}M | tp={world}")

    if args.kv_cache and not args.forward_only:
        raise ValueError("--kv_cache requires --forward_only")
    max_cache_len = (args.block_size + args.kv_cache_extra) if args.kv_cache else 0
    static_kv_1g = None
    if args.forward_only and args.kv_cache and runner is None and sparse_1g_runner is None:
        n_kv_local = int(config.num_key_value_heads) // world
        head_dim = int(config.hidden_size) // int(config.num_attention_heads)
        static_kv_1g = _PrefillWriteOnlyStaticKV(
            int(config.num_hidden_layers), args.batch_size, n_kv_local, max_cache_len,
            head_dim, torch.bfloat16, device,
        )

    if args.forward_only:
        optimizer = None
    elif args.fused_adamw:
        plain_params = [p for p in model.parameters() if not isinstance(p, DTensor)]
        dt_params = [p for p in model.parameters() if isinstance(p, DTensor)]
        opts = []
        if plain_params:
            opts.append(torch.optim.AdamW(plain_params, lr=1e-4, fused=True, capturable=args.full_cudagraph))
        if dt_params:
            opts.append(torch.optim.AdamW(dt_params, lr=1e-4, foreach=False, capturable=args.full_cudagraph))

        class _MultiOpt:
            def __init__(self, optimizers):
                self._opts = optimizers
            def step(self):
                for o in self._opts:
                    o.step()
            def zero_grad(self, set_to_none=True):
                for o in self._opts:
                    o.zero_grad(set_to_none=set_to_none)

        optimizer = _MultiOpt(opts)
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, foreach=False, capturable=args.full_cudagraph)

    # synthetic fixed-length data (identical on both TP ranks; content is
    # irrelevant for throughput)
    g = torch.Generator(device="cpu").manual_seed(args.seed)
    data = torch.randint(0, config.vocab_size, (256, args.block_size), generator=g).cuda()

    step_times = []
    if args.full_cudagraph:
        # --full_cudagraph + --two_mb_overlap supported via multi-stream fork-join capture & replayable P2P DMA
        cg_stream = torch.cuda.Stream()
        static_batch = data[0 : args.batch_size].clone()
        static_labels = None if args.forward_only else static_batch.clone()
        n_warm = max(args.warmup_steps, 3)

        torch.cuda.synchronize()
        with torch.cuda.stream(cg_stream):
            for step in range(n_warm):
                batch = data[(step * args.batch_size) % 256: (step * args.batch_size) % 256 + args.batch_size]
                static_batch.copy_(batch)
                if runner is not None:
                    if args.forward_only:
                        out = runner.forward_only(static_batch, kv_cache=args.kv_cache, max_cache_len=max_cache_len)
                    else:
                        static_labels.copy_(batch)
                        optimizer.zero_grad(set_to_none=False)
                        static_loss, _ = runner.forward_backward(static_batch, static_labels)
                        optimizer.step()
                elif sparse_1g_runner is not None:
                    if args.forward_only:
                        out = sparse_1g_runner.forward_only(static_batch, kv_cache=args.kv_cache, max_cache_len=max_cache_len)
                    else:
                        static_labels.copy_(batch)
                        optimizer.zero_grad(set_to_none=False)
                        static_loss, _ = sparse_1g_runner.forward_backward(static_batch, static_labels)
                        optimizer.step()
                elif args.forward_only:
                    with torch.no_grad():
                        if static_kv_1g is not None:
                            out = model(static_batch, past_key_values=static_kv_1g, use_cache=True)
                        else:
                            out = model(static_batch)
                else:
                    static_labels.copy_(batch)
                    optimizer.zero_grad(set_to_none=False)
                    out = model(static_batch, labels=static_labels)
                    out.loss.backward()
                    optimizer.step()
        cg_stream.synchronize()
        if args.forward_only:
            del out
        import gc as _gc
        _gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        if world > 1:
            dist.barrier()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cg_stream):
            if runner is not None:
                if args.forward_only:
                    static_out = runner.forward_only(static_batch, kv_cache=args.kv_cache, max_cache_len=max_cache_len)
                else:
                    optimizer.zero_grad(set_to_none=False)
                    static_loss, _ = runner.forward_backward(static_batch, static_labels)
                    optimizer.step()
            elif sparse_1g_runner is not None:
                if args.forward_only:
                    static_out = sparse_1g_runner.forward_only(static_batch, kv_cache=args.kv_cache, max_cache_len=max_cache_len)
                else:
                    optimizer.zero_grad(set_to_none=False)
                    static_loss, _ = sparse_1g_runner.forward_backward(static_batch, static_labels)
                    optimizer.step()
            elif args.forward_only:
                with torch.no_grad():
                    if static_kv_1g is not None:
                        static_out = model(static_batch, past_key_values=static_kv_1g, use_cache=True)
                    else:
                        static_out = model(static_batch)
            else:
                optimizer.zero_grad(set_to_none=False)
                static_out = model(static_batch, labels=static_labels)
                static_out.loss.backward()
                optimizer.step()
        cg_stream.synchronize()
        if world > 1:
            dist.barrier()

        # 1 unmeasured replay warmup
        with torch.cuda.stream(cg_stream):
            graph.replay()
        cg_stream.synchronize()

        for step in range(args.num_steps):
            idx = ((n_warm + step) * args.batch_size) % 256
            batch = data[idx : idx + args.batch_size]
            cg_stream.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(cg_stream):
                static_batch.copy_(batch)
                if not args.forward_only:
                    static_labels.copy_(batch)
                graph.replay()
            cg_stream.synchronize()
            step_times.append(time.perf_counter() - t0)
        if runner is not None:
            if args.forward_only:
                out = static_out
            else:
                last_loss = static_loss.item()
        elif sparse_1g_runner is not None:
            if args.forward_only:
                out = static_out
            else:
                last_loss = static_loss.item()
        else:
            out = static_out
            if not args.forward_only:
                last_loss = static_out.loss.item()
    else:
        for step in range(args.warmup_steps + args.num_steps):
            batch = data[(step * args.batch_size) % 256: (step * args.batch_size) % 256 + args.batch_size]
            torch.cuda.synchronize()
            t0 = time.perf_counter()

            if sparse_1g_runner is not None:
                if args.forward_only:
                    out = sparse_1g_runner.forward_only(batch, kv_cache=args.kv_cache, max_cache_len=max_cache_len)
                else:
                    loss_t, _ = sparse_1g_runner.forward_backward(batch, batch.clone())
                    last_loss = loss_t.item()
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            elif runner is not None:
                if args.forward_only:
                    out = runner.forward_only(batch, kv_cache=args.kv_cache, max_cache_len=max_cache_len)
                else:
                    last_loss, _ = runner.forward_backward(batch, batch.clone())
                    optimizer.step()
                    optimizer.zero_grad(set_to_none=True)
            elif args.forward_only:
                with torch.no_grad():
                    if static_kv_1g is not None:
                        out = model(batch, past_key_values=static_kv_1g, use_cache=True)
                    else:
                        out = model(batch)  # no labels: skip the CE fp32-logits path
            else:
                out = model(batch, labels=batch.clone())
                last_loss = out.loss.item()
                out.loss.backward()
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

            torch.cuda.synchronize()
            if step == args.warmup_steps - 1:
                torch.cuda.reset_peak_memory_stats()
            elif step >= args.warmup_steps:
                step_times.append(time.perf_counter() - t0)

    med = statistics.median(step_times)
    tok_s = args.batch_size * args.block_size * world / med  # pure TP: world ranks share one batch
    # tokens/s above counts the logical batch once; per-GPU memory below
    peak = torch.cuda.max_memory_allocated() / 2**30
    if rank == 0:
        print(f"RESULT: model={config.model_type} tp={world} batch={args.batch_size}x{args.block_size} "
              f"{'shard_pre_mapping ' if args.shard_pre_mapping else ''}"
              f"{'shard_streams ' if args.shard_streams else ''}"
              f"{'tp_sp ' if args.tp_sp else ''}"
              f"{'fused_adamw ' if args.fused_adamw else ''}"
              f"{'two_mb_overlap ' if args.two_mb_overlap else ''}"
              f"{'full_cudagraph ' if args.full_cudagraph else ''}"
              f"{'kv_cache ' if args.kv_cache else ''}"
              f"{'compiled' if args.compile else 'eager'}"
              f"{'(' + args.compile_mode + ')' if args.compile and args.compile_mode != 'default' else ''}")
        print(f"  median s/step = {med*1000:.1f} ms")
        print(f"  tokens/s      = {tok_s:,.0f}")
        print(f"  peak mem/rank = {peak:.2f} GiB")
        if args.forward_only:
            print(f"  logits mean   = {(out if isinstance(out, torch.Tensor) else out.logits).float().mean().item():.4f}")
        else:
            print(f"  loss (last)   = {last_loss:.4f}")
    if args.compile:
        # compiled regions + NCCL occasionally make the teardown barrier hang
        # (watchdog SIGABRT after 480s; seen with max-autotune). Results are
        # printed above — flush and hard-exit (bench-only).
        torch.cuda.synchronize()
        os._exit(0)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
