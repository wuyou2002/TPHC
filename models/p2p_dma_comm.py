"""Zero-SM Hardware Copy Engine DMA collectives for single-node NVLink TP+SP.

Implements zero-copy, zero-SM-occupancy peer-to-peer DMA collectives using
CUDA IPC memory handles, cudaMemcpyAsync / cudaMemcpy2DAsync, and GPU-side
cuStreamWriteValue32 / cuStreamWaitValue32 synchronization (inspired by GHC
Appendix H):

  - a2a_group_to_seq(x): (G, b, s_loc, h) -> (b, tp * s_loc, 1, h)
      Zero SM occupancy, eliminates post-AllToAll permute().contiguous().
  - a2a_seq_to_group(x): (b, tp * s_loc, 1, h) -> (G, b, s_loc, h)
      Zero SM occupancy, eliminates pre-AllToAll permute().contiguous().
  - all_gather_seq(x): (b, s_loc, h) -> (b, tp * s_loc, h)
      Zero SM occupancy, eliminates BOTH pre- and post-AllGather permutes.
  - reduce_scatter_seq(x): (b, tp * s_loc, h) -> (b, s_loc, h)
      Zero-SM 2D P2P DMA push + low-SM 128-bit vectorized local reduction
      (fp32 accumulation), eliminating BOTH pre- and post-RS permutes and
      NCCL SM contention during transfer.

All collectives execute purely on the caller's current CUDA stream with zero
CPU synchronization and automatic ring-buffer flow control.
"""
import ctypes
import fcntl
import os
import socket
import torch
import torch.distributed as dist
from torch.utils.cpp_extension import load_inline

_EXT = None

CUDA_SRC = r"""
#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <ATen/cuda/CUDAContext.h>
#include <vector>
#include <cstdint>
#include <stdexcept>
#include <string>

#define CUDA_CHECK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    throw std::runtime_error(std::string("P2PDma CUDA error: ") + cudaGetErrorString(e)); } } while(0)
#define CU_CHECK(x) do { CUresult e = (x); if (e != CUDA_SUCCESS) { \
    const char* s = nullptr; cuGetErrorString(e, &s); \
    throw std::runtime_error(std::string("P2PDma CU error: ") + (s ? s : "unknown")); } } while(0)

// Low-SM 128-bit vectorized local reduction for reduce_scatter_seq:
// Reads `world - 1` contiguous peer slices from `local_slot` (shape [world, b, row_elems])
// plus the strided local self slice from `self_inp` (shape [b, world, row_elems], slice rank),
// accumulates in fp32, and writes contiguous `out` (shape [b, row_elems]).
template <int MAX_WORLD>
__global__ void rs_local_sum_bf16v8_kernel(
    const __nv_bfloat16* __restrict__ local_slot,
    const __nv_bfloat16* __restrict__ self_inp,
    __nv_bfloat16* __restrict__ out,
    int world,
    int rank,
    int b,
    int64_t row_v8) {
    int64_t chunk_v8 = (int64_t)b * row_v8;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < chunk_v8;
         idx += stride) {
        int bi = (int)(idx / row_v8);
        int64_t ri = idx - (int64_t)bi * row_v8;
        int64_t self_off = ((int64_t)bi * world + rank) * row_v8 + ri;

        float acc[8];
        uint4 sv = reinterpret_cast<const uint4*>(self_inp)[self_off];
        const __nv_bfloat16* sb = reinterpret_cast<const __nv_bfloat16*>(&sv);
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc[k] = __bfloat162float(sb[k]);

        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            uint4 pv = reinterpret_cast<const uint4*>(local_slot)[(int64_t)p * chunk_v8 + idx];
            const __nv_bfloat16* pb = reinterpret_cast<const __nv_bfloat16*>(&pv);
            #pragma unroll
            for (int k = 0; k < 8; ++k) acc[k] += __bfloat162float(pb[k]);
        }

        uint4 ov;
        __nv_bfloat16* ob = reinterpret_cast<__nv_bfloat16*>(&ov);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ob[k] = __float2bfloat16(acc[k]);
        reinterpret_cast<uint4*>(out)[idx] = ov;
    }
}

__global__ void rs_local_sum_fp32_kernel(
    const float* __restrict__ local_slot,
    const float* __restrict__ self_inp,
    float* __restrict__ out,
    int world,
    int rank,
    int b,
    int64_t row_elems) {
    int64_t chunk_elems = (int64_t)b * row_elems;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
         idx < chunk_elems;
         idx += stride) {
        int bi = (int)(idx / row_elems);
        int64_t ri = idx - (int64_t)bi * row_elems;
        int64_t self_off = ((int64_t)bi * world + rank) * row_elems + ri;

        float acc = self_inp[self_off];
        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            acc += local_slot[(int64_t)p * chunk_elems + idx];
        }
        out[idx] = acc;
    }
}


// Two-phase GPU-side system-scope barrier + local_flags[0..2*world-1] reset for
// infinite CUDA Graph replays with zero host intervention and zero data races.
__global__ void p2p_graph_end_reset_kernel(
    uint32_t* local_flags,
    uint32_t* const* peer_flags_arr,
    uint32_t* dev_epoch,
    int rank,
    int world
) {
    uint32_t e = (*dev_epoch) + 1u;
    *dev_epoch = e;
    uint32_t phase1 = 2u * e - 1u;
    uint32_t phase2 = 2u * e;
    int bar_off = 2 * world;

    // Phase 1: wait until ALL ranks have finished all DMA ops of current replay
    __threadfence_system();
    for (int p = 0; p < world; ++p) {
        if (p != rank) {
            atomicExch_system(peer_flags_arr[p] + bar_off + rank, phase1);
        }
    }
    for (int p = 0; p < world; ++p) {
        if (p != rank) {
            while (atomicAdd_system(local_flags + bar_off + p, 0u) < phase1) {}
        }
    }

    // Safe to zero local arrived/consumed flags (no peer will write old flags)
    for (int i = 0; i < 2 * world; ++i) {
        atomicExch_system(local_flags + i, 0u);
    }
    __threadfence_system();

    // Phase 2: ensure ALL ranks finished zeroing before ANY rank starts next replay
    for (int p = 0; p < world; ++p) {
        if (p != rank) {
            atomicExch_system(peer_flags_arr[p] + bar_off + rank, phase2);
        }
    }
    for (int p = 0; p < world; ++p) {
        if (p != rank) {
            while (atomicAdd_system(local_flags + bar_off + p, 0u) < phase2) {}
        }
    }
}

struct P2PDmaComm {
    int rank;
    int world;
    int device_id;
    int num_slots;
    int rs_blocks;
    size_t max_bytes; // max total tensor bytes per slot (world * max_chunk_bytes)

    void* local_recv = nullptr;      // [num_slots, max_bytes]
    uint32_t* local_flags = nullptr; // [3 * world]: arrived, consumed, graph-reset barrier
    uint32_t* dev_epoch = nullptr;   // [1] GPU-resident monotonic replay counter
    uint32_t** dev_peer_flags = nullptr; // [world] device copy of peer_flags

    std::vector<void*> peer_recv;
    std::vector<uint32_t*> peer_flags;
    uint32_t step = 0;
    bool closed = false;

    P2PDmaComm(int rank_, int world_, int num_slots_, int64_t max_bytes_, int rs_blocks_)
        : rank(rank_), world(world_), device_id(rank_), num_slots(num_slots_), rs_blocks(rs_blocks_),
          max_bytes((size_t)max_bytes_),
          peer_recv(world_, nullptr), peer_flags(world_, nullptr) {
        CUDA_CHECK(cudaGetDevice(&device_id));
        CUDA_CHECK(cudaMalloc(&local_recv, (size_t)num_slots * max_bytes));
        CUDA_CHECK(cudaMalloc(&local_flags, (size_t)(3 * world) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(local_flags, 0, (size_t)(3 * world) * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dev_epoch, sizeof(uint32_t)));
        CUDA_CHECK(cudaMemset(dev_epoch, 0, sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&dev_peer_flags, (size_t)world * sizeof(uint32_t*)));
        CUDA_CHECK(cudaDeviceSynchronize());
        peer_recv[rank] = local_recv;
        peer_flags[rank] = local_flags;
    }

    std::vector<uint8_t> get_handles() {
        cudaIpcMemHandle_t h_buf, h_flg;
        CUDA_CHECK(cudaIpcGetMemHandle(&h_buf, local_recv));
        CUDA_CHECK(cudaIpcGetMemHandle(&h_flg, local_flags));
        std::vector<uint8_t> out(2 * sizeof(cudaIpcMemHandle_t));
        memcpy(out.data(), &h_buf, sizeof(h_buf));
        memcpy(out.data() + sizeof(h_buf), &h_flg, sizeof(h_flg));
        return out;
    }

    void open_peer_handles(const std::vector<std::vector<uint8_t>>& all_h) {
        CUDA_CHECK(cudaSetDevice(device_id));
        for (int p = 0; p < world; ++p) {
            if (p == rank) continue;
            cudaIpcMemHandle_t h_buf, h_flg;
            memcpy(&h_buf, all_h[p].data(), sizeof(h_buf));
            memcpy(&h_flg, all_h[p].data() + sizeof(h_buf), sizeof(h_flg));
            CUDA_CHECK(cudaIpcOpenMemHandle(&peer_recv[p], h_buf, cudaIpcMemLazyEnablePeerAccess));
            CUDA_CHECK(cudaIpcOpenMemHandle((void**)&peer_flags[p], h_flg, cudaIpcMemLazyEnablePeerAccess));
        }
        CUDA_CHECK(cudaMemcpy(dev_peer_flags, peer_flags.data(), (size_t)world * sizeof(uint32_t*), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaDeviceSynchronize());
    }

    void reset_graph_step() {
        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        p2p_graph_end_reset_kernel<<<1, 1, 0, stream>>>(
            local_flags, dev_peer_flags, dev_epoch, rank, world);
        step = 0;
    }

    inline size_t begin_slot(CUstream custream, size_t total_bytes) {
        if (total_bytes > max_bytes) {
            throw std::runtime_error(
                "P2PDmaComm buffer overflow: need " + std::to_string(total_bytes) +
                " > max_bytes " + std::to_string(max_bytes));
        }
        step += 1;
        int slot = (int)((step - 1) % (uint32_t)num_slots);
        if (step > (uint32_t)num_slots) {
            uint32_t need_consumed = step - (uint32_t)num_slots;
            for (int p = 0; p < world; ++p) {
                if (p == rank) continue;
                CU_CHECK(cuStreamWaitValue32(
                    custream, (CUdeviceptr)(local_flags + world + p),
                    need_consumed, CU_STREAM_WAIT_VALUE_GEQ));
            }
        }
        return (size_t)slot * max_bytes;
    }

    // (G=world, b, s_loc, h) -> (b, world * s_loc, 1, h)
    // Pure hardware Copy Engine DMA (0 SM), zero permute copy!
    torch::Tensor a2a_group_to_seq(const torch::Tensor& inp_in, c10::optional<torch::Tensor> out_opt = c10::nullopt) {
        torch::Tensor inp = inp_in.is_contiguous() ? inp_in : inp_in.contiguous();
        int64_t g = inp.size(0);
        int64_t b = inp.size(1);
        int64_t s_loc = inp.size(2);
        int64_t h = inp.size(3);
        if (g != world) throw std::runtime_error("a2a_group_to_seq requires G == world");

        size_t elem_size = (size_t)inp.element_size();
        size_t row_bytes = (size_t)(s_loc * h) * elem_size;
        size_t chunk_bytes = (size_t)b * row_bytes;
        size_t total_bytes = (size_t)world * chunk_bytes;
        size_t out_row_pitch = (size_t)world * row_bytes;

        torch::Tensor out = out_opt.has_value() ? out_opt.value() : torch::empty({b, world * s_loc, 1, h}, inp.options());

        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        CUstream custream = (CUstream)stream;
        size_t slot_off = begin_slot(custream, total_bytes);

        const char* src_base = (const char*)inp.data_ptr();
        char* dst_out = (char*)out.data_ptr();

        // 1. Push contiguous peer slices via 1D NVLink DMA (0 SM)
        for (int offset = 1; offset < world; ++offset) {
            int p = (rank + offset) % world;
            char* remote_dst = (char*)peer_recv[p] + slot_off + (size_t)rank * chunk_bytes;
            CUDA_CHECK(cudaMemcpyAsync(
                remote_dst, src_base + (size_t)p * chunk_bytes, chunk_bytes,
                cudaMemcpyDeviceToDevice, stream));
            CU_CHECK(cuStreamWriteValue32(
                custream, (CUdeviceptr)(peer_flags[p] + rank),
                step, CU_STREAM_WRITE_VALUE_DEFAULT));
        }

        // 2. Self slice: direct 2D unpack into out[:, rank*s_loc:, :] (overlaps with pushes!)
        const char* self_src = src_base + (size_t)rank * chunk_bytes;
        char* self_dst = dst_out + (size_t)rank * row_bytes;
        if (b == 1) {
            CUDA_CHECK(cudaMemcpyAsync(self_dst, self_src, row_bytes, cudaMemcpyDeviceToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(
                self_dst, out_row_pitch, self_src, row_bytes, row_bytes, (size_t)b,
                cudaMemcpyDeviceToDevice, stream));
        }

        // 3. Wait for peers and 2D-unpack straight into out (0 SM, zero permute!)
        char* local_slot = (char*)local_recv + slot_off;
        for (int offset = 1; offset < world; ++offset) {
            int p = (rank + offset) % world;
            CU_CHECK(cuStreamWaitValue32(
                custream, (CUdeviceptr)(local_flags + p),
                step, CU_STREAM_WAIT_VALUE_GEQ));
            const char* p_src = local_slot + (size_t)p * chunk_bytes;
            char* p_dst = dst_out + (size_t)p * row_bytes;
            if (b == 1) {
                CUDA_CHECK(cudaMemcpyAsync(p_dst, p_src, row_bytes, cudaMemcpyDeviceToDevice, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    p_dst, out_row_pitch, p_src, row_bytes, row_bytes, (size_t)b,
                    cudaMemcpyDeviceToDevice, stream));
            }
            CU_CHECK(cuStreamWriteValue32(
                custream, (CUdeviceptr)(peer_flags[p] + world + rank),
                step, CU_STREAM_WRITE_VALUE_DEFAULT));
        }
        return out;
    }

    // (b, world * s_loc, 1, h) -> (G=world, b, s_loc, h)
    // Pure hardware Copy Engine DMA (0 SM), zero permute copy!
    torch::Tensor a2a_seq_to_group(const torch::Tensor& inp_in, c10::optional<torch::Tensor> out_opt = c10::nullopt) {
        torch::Tensor inp = inp_in.is_contiguous() ? inp_in : inp_in.contiguous();
        int64_t b = inp.size(0);
        int64_t s = inp.size(1);
        int64_t h = inp.size(inp.dim() - 1);
        int64_t s_loc = s / world;

        size_t elem_size = (size_t)inp.element_size();
        size_t row_bytes = (size_t)(s_loc * h) * elem_size;
        size_t chunk_bytes = (size_t)b * row_bytes;
        size_t total_bytes = (size_t)world * chunk_bytes;
        size_t in_row_pitch = (size_t)world * row_bytes;

        torch::Tensor out = out_opt.has_value() ? out_opt.value() : torch::empty({world, b, s_loc, h}, inp.options());

        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        CUstream custream = (CUstream)stream;
        size_t slot_off = begin_slot(custream, total_bytes);

        const char* src_base = (const char*)inp.data_ptr();
        char* dst_out = (char*)out.data_ptr();

        // 1. 2D-pack and push directly over NVLink DMA into peer's contiguous slot (0 SM!)
        for (int offset = 1; offset < world; ++offset) {
            int p = (rank + offset) % world;
            const char* p_src = src_base + (size_t)p * row_bytes;
            char* remote_dst = (char*)peer_recv[p] + slot_off + (size_t)rank * chunk_bytes;
            if (b == 1) {
                CUDA_CHECK(cudaMemcpyAsync(remote_dst, p_src, row_bytes, cudaMemcpyDeviceToDevice, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    remote_dst, row_bytes, p_src, in_row_pitch, row_bytes, (size_t)b,
                    cudaMemcpyDeviceToDevice, stream));
            }
            CU_CHECK(cuStreamWriteValue32(
                custream, (CUdeviceptr)(peer_flags[p] + rank),
                step, CU_STREAM_WRITE_VALUE_DEFAULT));
        }

        // 2. Self slice: 2D-pack into out[rank] (overlaps with remote pushes!)
        const char* self_src = src_base + (size_t)rank * row_bytes;
        char* self_dst = dst_out + (size_t)rank * chunk_bytes;
        if (b == 1) {
            CUDA_CHECK(cudaMemcpyAsync(self_dst, self_src, row_bytes, cudaMemcpyDeviceToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(
                self_dst, row_bytes, self_src, in_row_pitch, row_bytes, (size_t)b,
                cudaMemcpyDeviceToDevice, stream));
        }

        // 3. Wait for peers and 1D-copy contiguous chunks into out[p] (0 SM!)
        char* local_slot = (char*)local_recv + slot_off;
        for (int offset = 1; offset < world; ++offset) {
            int p = (rank + offset) % world;
            CU_CHECK(cuStreamWaitValue32(
                custream, (CUdeviceptr)(local_flags + p),
                step, CU_STREAM_WAIT_VALUE_GEQ));
            CUDA_CHECK(cudaMemcpyAsync(
                dst_out + (size_t)p * chunk_bytes,
                local_slot + (size_t)p * chunk_bytes,
                chunk_bytes, cudaMemcpyDeviceToDevice, stream));
            CU_CHECK(cuStreamWriteValue32(
                custream, (CUdeviceptr)(peer_flags[p] + world + rank),
                step, CU_STREAM_WRITE_VALUE_DEFAULT));
        }
        return out;
    }

    // (b, s_loc, h) -> (b, world * s_loc, h)
    // Pure hardware Copy Engine DMA (0 SM), eliminates BOTH pre- and post-AG permutes!
    torch::Tensor all_gather_seq(const torch::Tensor& inp_in, c10::optional<torch::Tensor> out_opt = c10::nullopt) {
        torch::Tensor inp = inp_in.is_contiguous() ? inp_in : inp_in.contiguous();
        int64_t b = inp.size(0);
        int64_t s_loc = inp.size(1);
        int64_t h = inp.size(2);

        size_t elem_size = (size_t)inp.element_size();
        size_t row_bytes = (size_t)(s_loc * h) * elem_size;
        size_t chunk_bytes = (size_t)b * row_bytes;
        size_t total_bytes = (size_t)world * chunk_bytes;
        size_t out_row_pitch = (size_t)world * row_bytes;

        torch::Tensor out = out_opt.has_value() ? out_opt.value() : torch::empty({b, world * s_loc, h}, inp.options());

        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        CUstream custream = (CUstream)stream;
        size_t slot_off = begin_slot(custream, total_bytes);

        const char* src_base = (const char*)inp.data_ptr();
        char* dst_out = (char*)out.data_ptr();

        // 1. Broadcast our contiguous (b, s_loc, h) to all peers via 1D NVLink DMA (0 SM!)
        for (int offset = 1; offset < world; ++offset) {
            int p = (rank + offset) % world;
            char* remote_dst = (char*)peer_recv[p] + slot_off + (size_t)rank * chunk_bytes;
            CUDA_CHECK(cudaMemcpyAsync(
                remote_dst, src_base, chunk_bytes,
                cudaMemcpyDeviceToDevice, stream));
            CU_CHECK(cuStreamWriteValue32(
                custream, (CUdeviceptr)(peer_flags[p] + rank),
                step, CU_STREAM_WRITE_VALUE_DEFAULT));
        }

        // 2. Self slice: 2D-unpack into out[:, rank*s_loc:, :]
        char* self_dst = dst_out + (size_t)rank * row_bytes;
        if (b == 1) {
            CUDA_CHECK(cudaMemcpyAsync(self_dst, src_base, row_bytes, cudaMemcpyDeviceToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpy2DAsync(
                self_dst, out_row_pitch, src_base, row_bytes, row_bytes, (size_t)b,
                cudaMemcpyDeviceToDevice, stream));
        }

        // 3. Wait for peers and 2D-unpack into out[:, p*s_loc:, :] (0 SM!)
        char* local_slot = (char*)local_recv + slot_off;
        for (int offset = 1; offset < world; ++offset) {
            int p = (rank + offset) % world;
            CU_CHECK(cuStreamWaitValue32(
                custream, (CUdeviceptr)(local_flags + p),
                step, CU_STREAM_WAIT_VALUE_GEQ));
            const char* p_src = local_slot + (size_t)p * chunk_bytes;
            char* p_dst = dst_out + (size_t)p * row_bytes;
            if (b == 1) {
                CUDA_CHECK(cudaMemcpyAsync(p_dst, p_src, row_bytes, cudaMemcpyDeviceToDevice, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    p_dst, out_row_pitch, p_src, row_bytes, row_bytes, (size_t)b,
                    cudaMemcpyDeviceToDevice, stream));
            }
            CU_CHECK(cuStreamWriteValue32(
                custream, (CUdeviceptr)(peer_flags[p] + world + rank),
                step, CU_STREAM_WRITE_VALUE_DEFAULT));
        }
        return out;
    }

    // (b, world * s_loc, h) -> (b, s_loc, h)
    // Zero-SM 2D P2P DMA scatter + low-SM 128-bit fp32-accum local sum!
    torch::Tensor reduce_scatter_seq(const torch::Tensor& inp_in, c10::optional<torch::Tensor> out_opt = c10::nullopt) {
        torch::Tensor inp = inp_in.is_contiguous() ? inp_in : inp_in.contiguous();
        int64_t b = inp.size(0);
        int64_t s = inp.size(1);
        int64_t h = inp.size(2);
        int64_t s_loc = s / world;
        int64_t row_elems = s_loc * h;

        size_t elem_size = (size_t)inp.element_size();
        size_t row_bytes = (size_t)row_elems * elem_size;
        size_t chunk_bytes = (size_t)b * row_bytes;
        size_t total_bytes = (size_t)world * chunk_bytes;
        size_t in_row_pitch = (size_t)world * row_bytes;

        torch::Tensor out = out_opt.has_value() ? out_opt.value() : torch::empty({b, s_loc, h}, inp.options());

        cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();
        CUstream custream = (CUstream)stream;
        size_t slot_off = begin_slot(custream, total_bytes);

        const char* src_base = (const char*)inp.data_ptr();

        // 1. 2D-push peer slices directly over NVLink DMA (0 SM!)
        for (int offset = 1; offset < world; ++offset) {
            int p = (rank + offset) % world;
            const char* p_src = src_base + (size_t)p * row_bytes;
            char* remote_dst = (char*)peer_recv[p] + slot_off + (size_t)rank * chunk_bytes;
            if (b == 1) {
                CUDA_CHECK(cudaMemcpyAsync(remote_dst, p_src, row_bytes, cudaMemcpyDeviceToDevice, stream));
            } else {
                CUDA_CHECK(cudaMemcpy2DAsync(
                    remote_dst, row_bytes, p_src, in_row_pitch, row_bytes, (size_t)b,
                    cudaMemcpyDeviceToDevice, stream));
            }
            CU_CHECK(cuStreamWriteValue32(
                custream, (CUdeviceptr)(peer_flags[p] + rank),
                step, CU_STREAM_WRITE_VALUE_DEFAULT));
        }

        // 2. Wait for all peers' DMA pushes to arrive
        for (int offset = 1; offset < world; ++offset) {
            int p = (rank + offset) % world;
            CU_CHECK(cuStreamWaitValue32(
                custream, (CUdeviceptr)(local_flags + p),
                step, CU_STREAM_WAIT_VALUE_GEQ));
        }

        // 3. Low-SM vectorized local reduction directly from local_slot + self_inp -> out
        char* local_slot = (char*)local_recv + slot_off;
        int threads = 256;
        if (inp.scalar_type() == torch::kBFloat16 && (row_elems % 8 == 0)) {
            int64_t row_v8 = row_elems / 8;
            int64_t total_v8 = (int64_t)b * row_v8;
            int blocks = (int)std::min<int64_t>((int64_t)rs_blocks, (total_v8 + threads - 1) / threads);
            if (blocks < 1) blocks = 1;
            rs_local_sum_bf16v8_kernel<16><<<blocks, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(local_slot),
                reinterpret_cast<const __nv_bfloat16*>(inp.data_ptr()),
                reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
                world, rank, (int)b, row_v8);
        } else if (inp.scalar_type() == torch::kFloat32) {
            int64_t total_elems = (int64_t)b * row_elems;
            int blocks = (int)std::min<int64_t>((int64_t)rs_blocks, (total_elems + threads - 1) / threads);
            if (blocks < 1) blocks = 1;
            rs_local_sum_fp32_kernel<<<blocks, threads, 0, stream>>>(
                reinterpret_cast<const float*>(local_slot),
                reinterpret_cast<const float*>(inp.data_ptr()),
                reinterpret_cast<float*>(out.data_ptr()),
                world, rank, (int)b, row_elems);
        } else {
            throw std::runtime_error("reduce_scatter_seq only supports bf16 (row_elems%8==0) and fp32");
        }

        // 4. Signal peers that local_slot has been consumed
        for (int offset = 1; offset < world; ++offset) {
            int p = (rank + offset) % world;
            CU_CHECK(cuStreamWriteValue32(
                custream, (CUdeviceptr)(peer_flags[p] + world + rank),
                step, CU_STREAM_WRITE_VALUE_DEFAULT));
        }
        return out;
    }

    void close() {
        if (closed) return;
        closed = true;
        for (int p = 0; p < world; ++p) {
            if (p != rank) {
                if (peer_recv[p]) { cudaIpcCloseMemHandle(peer_recv[p]); peer_recv[p] = nullptr; }
                if (peer_flags[p]) { cudaIpcCloseMemHandle(peer_flags[p]); peer_flags[p] = nullptr; }
            }
        }
        if (local_recv) { cudaFree(local_recv); local_recv = nullptr; }
        if (local_flags) { cudaFree(local_flags); local_flags = nullptr; }
        if (dev_epoch) { cudaFree(dev_epoch); dev_epoch = nullptr; }
        if (dev_peer_flags) { cudaFree(dev_peer_flags); dev_peer_flags = nullptr; }
    }

    ~P2PDmaComm() { close(); }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    py::class_<P2PDmaComm>(m, "P2PDmaComm")
        .def(py::init<int, int, int, int64_t, int>())
        .def("get_handles", &P2PDmaComm::get_handles)
        .def("open_peer_handles", &P2PDmaComm::open_peer_handles)
        .def("a2a_group_to_seq", &P2PDmaComm::a2a_group_to_seq, py::arg("inp"), py::arg("out") = py::none())
        .def("a2a_seq_to_group", &P2PDmaComm::a2a_seq_to_group, py::arg("inp"), py::arg("out") = py::none())
        .def("all_gather_seq", &P2PDmaComm::all_gather_seq, py::arg("inp"), py::arg("out") = py::none())
        .def("reduce_scatter_seq", &P2PDmaComm::reduce_scatter_seq, py::arg("inp"), py::arg("out") = py::none())
        .def("reset_graph_step", &P2PDmaComm::reset_graph_step)
        .def("close", &P2PDmaComm::close);
}
"""


def _load_ext(group=None):
    global _EXT
    if _EXT is not None:
        return _EXT
    build_dir = "/tmp/p2p_dma_comm_ext_v4"
    os.makedirs(build_dir, exist_ok=True)
    lock_path = os.path.join(build_dir, ".build.lock")
    with open(lock_path, "w") as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            _EXT = load_inline(
                name="p2p_dma_comm_v4",
                cpp_sources="",
                cuda_sources=CUDA_SRC,
                extra_cuda_cflags=["-O3", "--use_fast_math"],
                extra_ldflags=["-lcuda"],
                with_cuda=True,
                build_directory=build_dir,
                verbose=False,
            )
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)
    if dist.is_initialized():
        dist.barrier(group=group)
    return _EXT


def can_use_p2p_dma(rank: int, world: int, group=None) -> bool:
    """Check if intra-node NVLink P2P IPC + stream mem ops are supported across `group`."""
    if os.environ.get("TPHC_DISABLE_P2P_DMA", "0") == "1":
        return False
    if world < 2 or world > 8:
        return False
    my_dev = int(torch.cuda.current_device())
    my_host = socket.gethostname()
    peer_info = [None] * world
    dist.all_gather_object(peer_info, (my_host, my_dev), group=group)
    hosts = {h for h, _ in peer_info}
    devs = [d for _, d in peer_info]
    if len(hosts) != 1 or len(set(devs)) != world:
        return False
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        libcudart = ctypes.CDLL("libcudart.so")
        memops = ctypes.c_int(0)
        if libcuda.cuDeviceGetAttribute(ctypes.byref(memops), 83, my_dev) != 0 or memops.value == 0:
            ok_local = 0
        else:
            ok_local = 1
            for p_dev in devs:
                if p_dev == my_dev:
                    continue
                can = ctypes.c_int(0)
                if libcudart.cudaDeviceCanAccessPeer(ctypes.byref(can), my_dev, p_dev) != 0 or can.value == 0:
                    ok_local = 0
                    break
    except Exception:
        ok_local = 0
    t = torch.tensor([ok_local], dtype=torch.int32, device=torch.device("cuda", my_dev))
    dist.all_reduce(t, op=dist.ReduceOp.MIN, group=group)
    return bool(t.item() == 1)


def create_p2p_dma_comm(
    rank: int,
    world: int,
    group=None,
    num_slots: int = 4,
    max_bytes: int = 64 * 1024 * 1024,
    rs_blocks: int = 48,
):
    """Build and initialize a P2PDmaComm instance across all ranks in `group`."""
    ext = _load_ext(group=group)
    comm = ext.P2PDmaComm(rank, world, num_slots, max_bytes, rs_blocks)
    h = comm.get_handles()
    all_h = [None] * world
    dist.all_gather_object(all_h, h, group=group)
    comm.open_peer_handles(all_h)
    dist.barrier(group=group)
    return comm
