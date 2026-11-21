#include "decode_matmul.hpp"

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-backend-impl.h"
#include "ggml-metalium-internal.hpp"

#include <tt-metalium/work_split.hpp>
#include <ttnn/operations/core/core.hpp>
#include <ttnn/operations/copy/typecast/typecast.hpp>
#include <ttnn/operations/data_movement/concat/concat.hpp>
#include <ttnn/operations/data_movement/slice/slice.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/types.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <string>

using tt::tt_metal::BufferType;
using tt::tt_metal::CoreCoord;
using tt::tt_metal::CoreRange;
using tt::tt_metal::CoreRangeSet;
using tt::tt_metal::DataType;
using tt::tt_metal::Layout;
using tt::tt_metal::MemoryConfig;
using tt::tt_metal::ShardOrientation;
using tt::tt_metal::ShardSpec;
using tt::tt_metal::Tensor;
using tt::tt_metal::TensorMemoryLayout;

namespace ttggml {

namespace {

constexpr uint32_t TILE = 32;

uint32_t env_u32(const char * name, uint32_t def) {
    const char * v = std::getenv(name);
    if (v == nullptr || *v == '\0') {
        return def;
    }
    char * end = nullptr;
    unsigned long r = std::strtoul(v, &end, 10);
    return (end != v) ? (uint32_t)r : def;
}

bool verbose() {
    static const bool v = env_u32("GGML_METALIUM_DRAM_SHARDED_VERBOSE", 0) != 0;
    return v;
}

uint32_t tile_bytes(DataType t) {
    switch (t) {
        case DataType::BFLOAT16: return 2048;
        case DataType::BFLOAT8_B: return 1088;
        case DataType::BFLOAT4_B: return 576;
        default: return 0;
    }
}

uint32_t largest_divisor_leq(uint32_t n, uint32_t cap) {
    for (uint32_t d = std::min(n, cap); d > 1; --d) {
        if (n % d == 0) {
            return d;
        }
    }
    return 1;
}

uint32_t div_up(uint32_t a, uint32_t b) { return (a + b - 1) / b; }

void build_decode_weight(const Tensor & w, DecodeWeight & out) {
    auto * device = w.device();
    const auto shape = w.logical_shape();
    const uint32_t N = shape[-2];
    const uint32_t K = shape[-1];
    const uint32_t Kt = K / TILE;
    const uint32_t Nt = N / TILE;

    const CoreCoord dram = device->dram_grid_size();
    const uint32_t banks = dram.x * dram.y;
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t grid_cores = grid.x * grid.y;
    const uint32_t ts = tile_bytes(w.dtype());

    // L1 budget per DRAM reader core. in1 is triple buffered: 3 * per_core_N * in0_block_w tiles.
    const uint32_t max_per_core_n = std::max<uint32_t>(1, env_u32("GGML_METALIUM_DRAM_SHARDED_MAX_N", 24));
    const uint32_t in1_budget = env_u32("GGML_METALIUM_DRAM_SHARDED_IN1_KB", 768) * 1024;

    const uint32_t chunk_nt_max = max_per_core_n * banks;
    const uint32_t n_chunks = div_up(Nt, chunk_nt_max);
    const uint32_t chunk_nt = div_up(Nt, n_chunks);

    // One bf16 transpose source for all chunks (block-float cannot be transposed directly).
    Tensor wb = w.dtype() == DataType::BFLOAT16 ? w : ttnn::typecast(w, DataType::BFLOAT16);

    const CoreRangeSet dram_grid(CoreRange(CoreCoord{0, 0}, CoreCoord{dram.x - 1, dram.y - 1}));

    out.chunks.clear();
    out.k_tiles = Kt;
    out.n = N;
    for (uint32_t n0 = 0; n0 < Nt; n0 += chunk_nt) {
        const uint32_t nt = std::min(chunk_nt, Nt - n0);
        const uint32_t pcn = div_up(nt, banks);

        uint32_t bw = 1;
        for (uint32_t cand : {8u, 4u, 2u}) {
            if (Kt % cand == 0 && 3u * pcn * cand * ts <= in1_budget) {
                bw = cand;
                break;
            }
        }
        const uint32_t in0_cores = largest_divisor_leq(Kt / bw, grid_cores);

        Tensor wc = wb;
        if (n_chunks > 1) {
            std::array<uint32_t, 4> begin{0, 0, n0 * TILE, 0};
            std::array<uint32_t, 4> end{1, 1, (n0 + nt) * TILE, K};
            std::array<uint32_t, 4> step{1, 1, 1, 1};
            wc = ttnn::slice(wb, begin, end, step);
        }
        Tensor wt = ttnn::transpose(wc, -2, -1);  // [1, 1, K, nt*32]
        if (w.dtype() != DataType::BFLOAT16) {
            wt = ttnn::typecast(wt, w.dtype());
        }
        ShardSpec spec(dram_grid, {K, pcn * TILE}, ShardOrientation::ROW_MAJOR);
        MemoryConfig mc(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM, spec);

        DecodeWeightChunk c;
        c.weight = std::make_shared<Tensor>(ttnn::to_memory_config(wt, mc));
        c.n_tiles = nt;
        c.in0_block_w = bw;
        c.in0_cores = in0_cores;
        c.per_core_N = pcn;
        out.chunks.push_back(std::move(c));

        if (verbose()) {
            fmt::println(stderr,
                "metalium: dram-sharded weight [{}x{}] chunk n0={} nt={} banks={} per_core_N={} in0_block_w={} "
                "in0_cores={}", N, K, n0, nt, banks, pcn, bw, in0_cores);
        }
    }
}

}  // namespace

int decode_matmul_mode() {
    static const int mode = (int)env_u32("GGML_METALIUM_DRAM_SHARDED_MATMUL", 1);
    return mode;
}

std::optional<Tensor> try_decode_matmul(
        const ggml_tensor * weight_node,
        const Tensor & w,
        const Tensor & x,
        const std::optional<const ttnn::Activation> & activation,
        const std::optional<MemoryConfig> & out_mem,
        const ttnn::DeviceComputeKernelConfig & compute_config) {
    const int mode = decode_matmul_mode();
    if (mode == 0 || weight_node == nullptr) {
        return std::nullopt;
    }

    // Only leaf weights that nothing writes between uploads: the cache is keyed on the upload.
    if (weight_node->view_src != nullptr || weight_node->op != GGML_OP_NONE || weight_node->extra == nullptr) {
        return std::nullopt;
    }
    if (mode == 1 && (weight_node->buffer == nullptr ||
                      ggml_backend_buffer_get_usage(weight_node->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
        return std::nullopt;
    }
    auto * meta = (ggml_tensor_extra_metalium *)weight_node->extra;
    if (meta->is_row_folded() || meta->tensor == nullptr || meta->tensor.get() != &w) {
        return std::nullopt;
    }

    // Shapes: weight [1, 1, N, K], input [1, 1, M <= 32, K], all tile aligned.
    if (w.storage_type() != tt::tt_metal::StorageType::DEVICE || x.storage_type() != tt::tt_metal::StorageType::DEVICE ||
        w.layout() != Layout::TILE || x.layout() != Layout::TILE || tile_bytes(w.dtype()) == 0 ||
        x.dtype() != DataType::BFLOAT16 || w.memory_config().is_sharded() || x.memory_config().is_sharded()) {
        return std::nullopt;
    }
    const auto ws = w.logical_shape();
    const auto xs = x.logical_shape();
    if (ws.rank() != 4 || xs.rank() != 4 || ws[0] != 1 || ws[1] != 1 || xs[0] != 1 || xs[1] != 1) {
        return std::nullopt;
    }
    const uint32_t N = ws[2];
    const uint32_t K = ws[3];
    if (xs[3] != K || xs[2] == 0 || xs[2] > TILE || K % TILE != 0 || N % TILE != 0) {
        return std::nullopt;
    }
    const auto arch = w.device()->arch();
    if (arch != tt::ARCH::BLACKHOLE && arch != tt::ARCH::WORMHOLE_B0) {
        return std::nullopt;
    }

    if (meta->decode_weight_failed) {
        return std::nullopt;
    }
    try {
        if (meta->decode_weight == nullptr || meta->decode_weight->source != meta->tensor.get()) {
            auto dw = std::make_shared<DecodeWeight>();
            build_decode_weight(w, *dw);
            dw->source = meta->tensor.get();
            meta->decode_weight = std::move(dw);
        }
        const DecodeWeight & dw = *meta->decode_weight;

        auto * device = x.device();
        const CoreCoord grid = device->compute_with_storage_grid_size();
        const auto fused = ttnn::operations::matmul::get_fused_activation(activation);
        const MemoryConfig final_mem = out_mem.value_or(ttnn::DRAM_MEMORY_CONFIG);
        const MemoryConfig sharded_out(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1);

        std::vector<Tensor> outs;
        outs.reserve(dw.chunks.size());
        uint32_t last_in0_cores = 0;
        std::optional<Tensor> xsharded;
        for (const auto & c : dw.chunks) {
            if (!xsharded || c.in0_cores != last_in0_cores) {
                const CoreRangeSet cores = tt::tt_metal::num_cores_to_corerangeset(c.in0_cores, grid, true);
                ShardSpec spec(cores, {TILE, (dw.k_tiles / c.in0_cores) * TILE}, ShardOrientation::ROW_MAJOR);
                xsharded = ttnn::to_memory_config(x, MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1, spec));
                last_in0_cores = c.in0_cores;
            }
            ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastDRAMShardedProgramConfig pc{
                .in0_block_w = c.in0_block_w,
                .per_core_M = 1,
                .per_core_N = c.per_core_N,
                .fused_activation = fused,
            };
            Tensor o = ttnn::operations::matmul::matmul(
                *xsharded, *c.weight,
                /* transpose_a           = */ false,
                /* transpose_b           = */ false,
                /* memory_config         = */ sharded_out,
                /* dtype                 = */ std::nullopt,
                /* program_config        = */ pc,
                /* activation            = */ std::nullopt,
                /* compute_kernel_config = */ compute_config);
            outs.push_back(ttnn::to_memory_config(o, final_mem));
        }
        if (outs.size() == 1) {
            return std::move(outs[0]);
        }
        return ttnn::concat(outs, 3, final_mem);
    } catch (const std::exception & e) {
        // TTNN validation rejected this weight; keep the interleaved path for it from now on.
        fmt::println(stderr, "metalium: DRAM-sharded decode matmul disabled for '{}' [{}x{}]: {}",
            weight_node->name, N, K, e.what());
        meta->decode_weight.reset();
        meta->decode_weight_failed = true;
        return std::nullopt;
    }
}

}  // namespace ttggml
