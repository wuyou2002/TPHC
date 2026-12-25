# TPHC

Official code for the paper "[TPHC: Improving Hyper-Connections with Tensor-Parallel
Grouped Updates](https://arxiv.org/abs/2611.23026)".

TPHC maintains `num_streams` (N) parallel residual streams. Each decoder layer reads
them through a learned `PreMapping`, computes attention and MLP on `num_groups` (G)
grouped sublayer streams, and writes back `num_updates` (U) of the residual streams
through learned `PostMapping` / doubly-stochastic `ResMapping` gates.

This branch (`feat/tp-sp`) provides an end-to-end high-performance training and
prefill stack for Llama, mHC, and TPHC (N = 4 / 8 / 16, G = U = 4), combining:

- **Fused CUDA & Triton kernels** for Sinkhorn-Knopp doubly-stochastic gates,
  single-pass `PreMapping` + RMSNorm, sparse residual `PostMapping`/`ResMapping`
  write-backs, fused QKV + RoPE, and Triton GEMM epilogue fusion.
- **Zero-SM NVLink Hardware Copy Engine P2P DMA** (`models/p2p_dma_comm.py`) for
  CUDAGraph-replayable `AllToAll`, `AllGather`, and `ReduceScatter` across intra-node
  TP subgroups without consuming SM compute cycles.
- **2-Microbatch Compute–Communication Overlap** (`models/two_mb_overlap.py`) with
  Megatron-style Tensor + Sequence Parallelism (TP+SP) and 8-bucket zero-copy SP
  gradient synchronization.
- **Single-GPU Sparse Runner** (`models/single_gpu_sparse.py`) with in-place sparse
  residual updates for TPHC4/8/16 and pre-folded Prefill weights.
- **Real-Dataset Trainer with 2D `DP × TP` Parallelism & Full-Step CUDA Graph**
  (`models/fast_trainer.py`, wired directly into `run_clm.py`).

## Repository structure

| Path | Description |
| --- | --- |
| [run_clm.py](run_clm.py) / [run_clm.sh](run_clm.sh) | Real-dataset causal LM pretraining & evaluation (supports default HF `Trainer` and `FastCLMTrainer` via `--use_fast_runner` / `--tp_sp` / `--tp_size`). |
| [tp_bench.py](tp_bench.py) | Unified 1-GPU & multi-GPU training and prefill (with static KV cache) benchmark harness. |
| [run_harness.py](run_harness.py) | Zero-shot downstream evaluation via `lm-evaluation-harness`. |
| [models/modeling_llama_tphc.py](models/modeling_llama_tphc.py) | TPHC Llama model definition (`tphc-llama`), `apply_tensor_parallel`, and fused HC preparation. |
| [models/modeling_llama_mhc.py](models/modeling_llama_mhc.py) | mHC Llama model definition (`mhc-llama`) and TP+SP linear wrappers. |
| [models/fast_trainer.py](models/fast_trainer.py) | `FastCLMTrainer`: real-dataset training/eval loop supporting 2D `DP × TP`, coalesced CUDAGraph-safe DP gradient AllReduce, global TP/DP L2 grad clipping, zero-copy fused `AdamW`, and mesh-agnostic checkpoint save/resume. |
| [models/two_mb_overlap.py](models/two_mb_overlap.py) | `TwoMicrobatchTpSpRunner`: 2-microbatch ping-pong overlap for multi-GPU TP+SP training and prefill (with optional static zero-4D-mask KV cache). |
| [models/single_gpu_sparse.py](models/single_gpu_sparse.py) | `SingleGpuSparseTphcRunner`: specialized single-GPU training & prefill runner for TPHC4/8/16 (`G = U = 4`). |
| [models/hc_fusion_cuda.py](models/hc_fusion_cuda.py) | Custom CUDA kernels for fused HC gate projection, single-pass pre-mix + RMSNorm, post/res mix, and fused QKV split + RoPE. |
| [models/hc_triton_fused.py](models/hc_triton_fused.py) | Custom Triton kernels for grouped GEMM epilogue fusion (post/res residual write-back and fused gate gradients). |
| [models/sinkhorn_cuda.py](models/sinkhorn_cuda.py) | Custom CUDA forward/backward kernels for Sinkhorn-Knopp doubly-stochastic projection. |
| [models/p2p_dma_comm.py](models/p2p_dma_comm.py) | Zero-SM NVLink IPC Copy Engine P2P DMA collective engine (CUDAGraph-replayable, TP-subgroup device-ID aware). |
| [configs/](configs/) | Model configs for TinyLlama 1.1B and Llama-3.1 8B across Llama, mHC, and TPHC. |

## Models and configurations

| Model dimensions | Llama | mHC | TPHC |
| --- | --- | --- | --- |
| TinyLlama (1.1B) | [Config](configs/tinyllama.json) | [Config](configs/tinyllama_mhc.json) | [Config](configs/tinyllama_tphc.json) |
| Llama-3.1 (8B) | [Config](configs/llama8b.json) | [Config](configs/llama8b_mhc.json) | [Config](configs/llama8b_tphc.json) |

Both TPHC configs start with four residual streams, four sublayer groups, and four updated streams per layer. Three fields control this behavior in the [TPHC implementation](models/modeling_llama_tphc.py).

| Config field | Role |
| --- | --- |
| `num_streams` (N) | Total residual streams carried between layers. |
| `num_groups` (G) | Groups of attention heads or feed-forward channels. `PreMapping` mixes the N streams separately for each group. |
| `num_updates` (U) | Streams updated per layer. `PostMapping` mixes group outputs for each selected stream, and the doubly stochastic `ResMapping` mixes their residuals. The other streams pass through. |

The TPHC and [mHC](models/modeling_llama_mhc.py) models are registered with Hugging Face Transformers as `tphc-llama` and `mhc-llama`, respectively.

## Installation

The reference environment uses Python 3.12, CUDA 12.4, PyTorch 2.6.0+cu124 (also verified on PyTorch 2.5.1+cu124), and Transformers 4.57.0 on Hopper GPUs (e.g. H800 80GB). Use matching PyTorch and Transformers versions when comparing timings, since compiler and attention kernels vary between releases.

```bash
python -m pip install -r requirements.txt
```

Custom CUDA extensions (`hc_fusion_cuda.py`, `sinkhorn_cuda.py`, `p2p_dma_comm.py`) are JIT-compiled automatically on first run via `torch.utils.cpp_extension.load_inline` and cached under `/tmp`.

## Pretraining

### 1. Default Hugging Face Trainer (Accelerate)

The original [training script](run_clm.sh) launches [run_clm.py](run_clm.py) with Accelerate to train a four-stream TPHC model from scratch on MiniPile (2,048-token sequences, bfloat16, SDPA).

```bash
bash run_clm.sh
```

### 2. High-Performance `FastCLMTrainer` (`run_clm.py`)

Pass `--use_fast_runner` (and optionally `--tp_sp`, `--tp_size`, `--full_cudagraph`) to train on real datasets with the fused runners, exact gradient accumulation, cosine/linear LR schedulers, exact token-weighted validation, and checkpoint save/resume.

Key flags:

- `--use_fast_runner`: Enables `FastCLMTrainer` (1-GPU `SingleGpuSparseTphcRunner` / fused Llama & mHC4, or multi-GPU DP / TP+SP).
- `--tp_sp`: Enables 1D TP+SP across all launched ranks (`TwoMicrobatchTpSpRunner`; implies `--use_fast_runner`).
- `--tp_size K`: Explicitly sets the TP group size for **2D `DP × TP` parallelism** (`dp_size = world_size // K`, `1 <= K <= world_size`). When `K = 1`, each rank runs the fast single-GPU runner with coalesced DP gradient AllReduce; when `K > 1`, each TP subgroup runs `TwoMicrobatchTpSpRunner` + Zero-SM P2P DMA with outer DP synchronization.
- `--full_cudagraph`: Captures the full optimizer step (zero_grad + grad_accum forward/backward + DP/TP sync + global L2 grad clipping + fused AdamW) into a single CUDA Graph after 2 eager real-batch warmup steps.
- `--compile_runner` / `--compile_mode`: Controls `torch.compile` inside the runners (default: `True`, `default`).

> **Constraints when `tp_size > 1`**: `per_device_train_batch_size` must be an even integer `>= 2` (split into 2 overlapped microbatches); `block_size`, `hidden_size`, `intermediate_size`, `vocab_size`, `num_attention_heads`, and `num_key_value_heads` must be divisible by `tp_size`; for TPHC, `TwoMicrobatchTpSpRunner` expects `num_groups == tp_size` (e.g. `tp_size=4` for standard TPHC4/8/16 with `G=4`).

#### 1× GPU (Single-GPU Sparse Runner + Full CUDA Graph)

```bash
OMP_NUM_THREADS=4 \
python run_clm.py \
    --config_name configs/tinyllama_tphc.json \
    --tokenizer_name <TOKENIZER_PATH> \
    --dataset_name JeanKaddour/minipile \
    --block_size 2048 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --lr_scheduler_type cosine --warmup_ratio 0.015 --learning_rate 3e-4 --weight_decay 0.1 \
    --bf16 --do_train --do_eval --num_train_epochs 1 \
    --save_strategy steps --save_steps 500 --save_total_limit 2 \
    --eval_strategy steps --eval_steps 500 --logging_steps 50 \
    --output_dir outputs/tinyllama-tphc-1gpu \
    --use_fast_runner --full_cudagraph
```

#### 4× GPU (1D `DP=1 × TP=4` with 2-Microbatch Overlap + Zero-SM P2P DMA)

```bash
OMP_NUM_THREADS=4 \
torchrun --nproc_per_node=4 run_clm.py \
    --config_name configs/tinyllama_tphc.json \
    --tokenizer_name <TOKENIZER_PATH> \
    --dataset_name JeanKaddour/minipile \
    --block_size 2048 \
    --per_device_train_batch_size 8 \
    --per_device_eval_batch_size 8 \
    --gradient_accumulation_steps 1 \
    --lr_scheduler_type cosine --warmup_ratio 0.015 --learning_rate 3e-4 --weight_decay 0.1 \
    --bf16 --do_train --do_eval --num_train_epochs 1 \
    --save_strategy steps --save_steps 500 --save_total_limit 2 \
    --eval_strategy steps --eval_steps 500 --logging_steps 50 \
    --output_dir outputs/tinyllama-tphc-4gpu \
    --use_fast_runner --tp_sp --full_cudagraph
```

#### 8× GPU (2D `DP × TP` Parallelism)

- **1.1B TPHC4/8/16 (`DP=8 × TP=1`, global batch = `8 × 8 × 4 × 2048 = 524,288` tokens/step)**:
  ```bash
  OMP_NUM_THREADS=4 \
  torchrun --nproc_per_node=8 run_clm.py \
      --config_name configs/tinyllama_tphc.json \
      --tokenizer_name <TOKENIZER_PATH> \
      --dataset_name JeanKaddour/minipile \
      --block_size 2048 \
      --per_device_train_batch_size 8 \
      --per_device_eval_batch_size 8 \
      --gradient_accumulation_steps 4 \
      --lr_scheduler_type cosine --warmup_ratio 0.015 --learning_rate 3e-4 --weight_decay 0.1 \
      --bf16 --do_train --do_eval --num_train_epochs 1 \
      --save_strategy steps --save_steps 500 --save_total_limit 2 \
      --eval_strategy steps --eval_steps 500 --logging_steps 50 \
      --output_dir outputs/tinyllama-tphc-dp8-tp1 \
      --use_fast_runner --tp_size 1 --full_cudagraph
  ```

- **8B TPHC4/8/16 (`DP=2 × TP=4`, global batch = `2 × 8 × 16 × 2048 = 524,288` tokens/step)**:
  ```bash
  OMP_NUM_THREADS=4 \
  torchrun --nproc_per_node=8 run_clm.py \
      --config_name configs/llama8b_tphc.json \
      --tokenizer_name <TOKENIZER_PATH> \
      --dataset_name <DATASET> \
      --block_size 2048 \
      --per_device_train_batch_size 8 \
      --per_device_eval_batch_size 8 \
      --gradient_accumulation_steps 16 \
      --lr_scheduler_type cosine --warmup_ratio 0.015 --learning_rate 3e-4 --weight_decay 0.1 \
      --bf16 --do_train --do_eval --num_train_epochs 1 \
      --save_strategy steps --save_steps 500 --save_total_limit 2 \
      --eval_strategy steps --eval_steps 500 --logging_steps 20 \
      --output_dir outputs/llama8b-tphc-dp2-tp4 \
      --use_fast_runner --tp_size 4 --full_cudagraph
  ```
  (If 8B memory is tight under `--full_cudagraph`, reduce `per_device_train_batch_size` to `4` with `gradient_accumulation_steps=32` or omit `--full_cudagraph`.)

#### Resuming from checkpoints

Add `--resume_from_checkpoint outputs/.../checkpoint-<STEP>` to any `FastCLMTrainer` command. Checkpoints are saved per TP shard from `dp_rank == 0` as mesh-agnostic plain tensors, so a checkpoint can be resumed with either the same DP size or a different DP size (keeping `tp_size` identical).

## Benchmarks (`tp_bench.py`)

[tp_bench.py](tp_bench.py) benchmarks both training steps (forward + backward + AdamW) and prefill latency (with optional zero-4D-mask static KV cache writes) using randomly initialized weights and synthetic token IDs, reporting median step time and peak allocated GPU memory on rank 0.

### 4× GPU TP+SP Training (2-microbatch overlap + Zero-SM P2P DMA + Full CUDA Graph)

```bash
OMP_NUM_THREADS=4 \
torchrun --nproc_per_node=4 tp_bench.py \
    --config_name configs/tinyllama_tphc.json \
    --batch_size 8 --block_size 2048 \
    --tp_sp --two_mb_overlap --compile --fused_adamw --full_cudagraph --gpu_init
```

### 4× GPU TP+SP Prefill (with static KV cache)

```bash
OMP_NUM_THREADS=4 \
torchrun --nproc_per_node=4 tp_bench.py \
    --config_name configs/tinyllama_tphc.json \
    --batch_size 8 --block_size 2048 \
    --tp_sp --two_mb_overlap --forward_only --kv_cache --compile --full_cudagraph --gpu_init
```

### 1× GPU Training & Prefill

```bash
# Training (SingleGpuSparseTphcRunner + Full CUDA Graph)
python tp_bench.py \
    --config_name configs/tinyllama_tphc.json \
    --batch_size 8 --block_size 2048 \
    --compile --fused_adamw --full_cudagraph --gpu_init

# Prefill (with static KV cache)
python tp_bench.py \
    --config_name configs/tinyllama_tphc.json \
    --batch_size 8 --block_size 2048 \
    --forward_only --kv_cache --compile --full_cudagraph --gpu_init
```

To benchmark 8 or 16 residual streams (keeping `G = U = 4`), add `--config_overrides num_streams=8` or `--config_overrides num_streams=16` to any command above. For the legacy stream-sharded path without `--tp_sp --two_mb_overlap`, pass `--shard_streams` instead.

## Zero-shot evaluation

[run_harness.py](run_harness.py) evaluates a trained checkpoint with PyTorch SDPA on HellaSwag, OpenBookQA, WinoGrande, ARC-Challenge, ARC-Easy, and PIQA using the [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness).

```bash
python run_harness.py \
    --model_name_or_path outputs/tinyllama-tphc4 \
    --output harness/tinyllama-tphc4.json
```
