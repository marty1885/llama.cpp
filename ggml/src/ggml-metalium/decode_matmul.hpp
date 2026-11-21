#pragma once

// Bandwidth-bound decode GEMM (M <= 32 rows) against a DRAM width-sharded copy of the weight.
//
// The default TTNN matmul reads an interleaved weight, where every core pulls pages from every
// DRAM bank and the banks see a scattered access pattern. At decode the GEMM is a pure weight
// stream, so that costs roughly half of the Blackhole DRAM bandwidth. The DRAM-sharded program
// pins one reader core next to each bank and streams that bank's slice of N sequentially, which
// is what tt-transformers does for decode.
//
// The sharded copy is [K, N] (pre-transposed, the DRAM-sharded program has no transpose_b) and is
// built once per weight on first decode use, then cached on the weight's extra. Too-wide outputs
// (lm_head) are split into N chunks so each reader's circular buffers fit in L1.

#include <memory>
#include <optional>
#include <vector>

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/operations/matmul/matmul.hpp>

struct ggml_tensor;

namespace ttggml {

struct DecodeWeightChunk {
    std::shared_ptr<tt::tt_metal::Tensor> weight;   // [1, 1, K, n_chunk], DRAM WIDTH_SHARDED
    uint32_t n_tiles = 0;                          // chunk width in tiles
    uint32_t in0_block_w = 0;
    uint32_t in0_cores = 0;                        // activation is width-sharded over this many cores
    uint32_t per_core_N = 0;
};

struct DecodeWeight {
    std::vector<DecodeWeightChunk> chunks;
    uint32_t k_tiles = 0;
    uint32_t n = 0;
    // The source tensor the copy was built from. If the weight is re-uploaded the extra's tensor
    // pointer changes and the copy is rebuilt.
    const tt::tt_metal::Tensor* source = nullptr;
};

// Mode from GGML_METALIUM_DRAM_SHARDED_MATMUL: 0 = off, 1 = model weights only (default),
// 2 = any leaf src0 (lets test-backend-ops exercise the path).
int decode_matmul_mode();

// Returns the result in out_mem (DRAM interleaved if unset) or nullopt when the shape/placement
// is not eligible, in which case the caller uses the regular interleaved matmul.
// weight_node is ggml's src0 (the [N, K] weight), w its realized tensor, x the [.., M, K] input.
std::optional<tt::tt_metal::Tensor> try_decode_matmul(
    const ggml_tensor * weight_node,
    const tt::tt_metal::Tensor & w,
    const tt::tt_metal::Tensor & x,
    const std::optional<const ttnn::Activation> & activation,
    const std::optional<tt::tt_metal::MemoryConfig> & out_mem,
    const ttnn::DeviceComputeKernelConfig & compute_config);

}  // namespace ttggml
