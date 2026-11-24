#pragma once

// Matmul weights stored once, DRAM width-sharded as [K, N].
//
// The default TTNN matmul reads an interleaved weight, where every core pulls pages from every
// DRAM bank and the banks see a scattered access pattern. At decode (M <= 32 rows) the GEMM is a
// pure weight stream, so that costs roughly half of the Blackhole DRAM bandwidth. The DRAM-sharded
// program pins one reader core next to each bank and streams that bank's slice of N sequentially,
// which is what tt-transformers does for decode.
//
// That program needs the weight pre-transposed to [K, N] (it has no transpose_b) and width-sharded
// over the DRAM banks. Keeping that copy next to the interleaved [N, K] weight would double the
// memory of the model, so the sharded copy is the only one: prefill (M > 32) runs the 2D multicast
// matmul, which also reads a DRAM width-sharded in1. Model weights are uploaded straight into that
// layout from the host. Too-wide outputs (lm_head) are split into N chunks so each decode reader's
// circular buffers fit in L1.
//
// A consumer that needs the plain [N, K] tensor (another op, get_tensor, a matmul shape the sharded
// programs do not take) gets it rebuilt once by restore_interleaved_weight(), after which the
// weight keeps both copies.

#include <memory>
#include <optional>
#include <vector>

#include <ttnn/device.hpp>
#include <ttnn/tensor/tensor.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

struct ggml_tensor;

namespace ttggml {

struct ShardedWeightChunk {
    std::shared_ptr<tt::tt_metal::Tensor> weight;   // [1, 1, K, n_tiles * 32], DRAM WIDTH_SHARDED
    uint32_t n0 = 0;                               // first output column, in tiles
    uint32_t n_tiles = 0;                          // chunk width in tiles
    uint32_t per_core_N = 0;                       // tiles per DRAM bank
    uint32_t in0_block_w = 0;                      // decode program
    uint32_t in0_cores = 0;                        // decode: activation is width-sharded over this many cores
};

struct ShardedWeight {
    std::vector<ShardedWeightChunk> chunks;
    uint32_t n = 0;
    uint32_t k = 0;
    tt::tt_metal::DataType dtype = tt::tt_metal::DataType::BFLOAT16;
    // Set when TTNN rejected the program for this weight; those calls use the interleaved weight.
    bool decode_failed = false;
    bool prefill_failed = false;
};

// Mode from GGML_METALIUM_DRAM_SHARDED_MATMUL: 0 = off, 1 = model weights, uploaded sharded
// (default), 2 = any leaf src0, converted on first matmul use (lets test-backend-ops exercise
// the path).
int sharded_matmul_mode();

// Upload hook for set_tensor. When `tensor` is a 2-D model weight the sharded matmul can take,
// stores it as a ShardedWeight on its extra, with no interleaved tensor, and returns true.
bool upload_sharded_weight(
    ggml_tensor * tensor,
    const void * data,
    tt::tt_metal::distributed::MeshDevice * device,
    tt::tt_metal::DataType dtype);

// Rebuilds the interleaved [1, 1, N, K] tensor of a weight that only has its sharded copy.
tt::tt_metal::Tensor restore_interleaved_weight(const ShardedWeight & sw);

// x @ weight^T through the sharded copy of weight_node (ggml's src0, the [N, K] weight); x is the
// realized [1, 1, M, K] input. Returns the result in out_mem (DRAM interleaved if unset), or
// nullopt when the weight or the shape is not eligible; the caller then uses the regular matmul
// on realize_ggml_view(weight_node).
std::optional<tt::tt_metal::Tensor> try_sharded_matmul(
    const ggml_tensor * weight_node,
    const tt::tt_metal::Tensor & x,
    const std::optional<const ttnn::Activation> & activation,
    const std::optional<tt::tt_metal::MemoryConfig> & out_mem,
    const ttnn::DeviceComputeKernelConfig & compute_config);

}  // namespace ttggml
