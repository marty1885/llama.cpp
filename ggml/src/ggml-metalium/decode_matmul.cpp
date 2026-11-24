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
#include <ttnn/operations/data_movement/tilize_with_val_padding/tilize_with_val_padding.hpp>
#include <ttnn/operations/data_movement/transpose/transpose.hpp>
#include <ttnn/types.hpp>

#include <fmt/format.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <thread>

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
using tt::tt_metal::distributed::MeshDevice;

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

bool arch_supported(MeshDevice * device) {
    const auto arch = device->arch();
    return arch == tt::ARCH::BLACKHOLE || arch == tt::ARCH::WORMHOLE_B0;
}

// Splits an [N, K] weight into DRAM-sharded chunks and picks the decode program parameters of each.
std::vector<ShardedWeightChunk> plan_chunks(MeshDevice * device, uint32_t N, uint32_t K, DataType dtype) {
    const uint32_t Kt = K / TILE;
    const uint32_t Nt = N / TILE;
    const CoreCoord dram = device->dram_grid_size();
    const uint32_t banks = dram.x * dram.y;
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t grid_cores = grid.x * grid.y;
    const uint32_t ts = tile_bytes(dtype);

    // L1 budget per DRAM reader core. in1 is triple buffered: 3 * per_core_N * in0_block_w tiles.
    const uint32_t max_per_core_n = std::max<uint32_t>(1, env_u32("GGML_METALIUM_DRAM_SHARDED_MAX_N", 24));
    const uint32_t in1_budget = env_u32("GGML_METALIUM_DRAM_SHARDED_IN1_KB", 768) * 1024;

    const uint32_t chunk_nt_max = max_per_core_n * banks;
    const uint32_t n_chunks = div_up(Nt, chunk_nt_max);
    const uint32_t chunk_nt = div_up(Nt, n_chunks);

    std::vector<ShardedWeightChunk> chunks;
    for (uint32_t n0 = 0; n0 < Nt; n0 += chunk_nt) {
        ShardedWeightChunk c;
        c.n0 = n0;
        c.n_tiles = std::min(chunk_nt, Nt - n0);
        c.per_core_N = div_up(c.n_tiles, banks);
        c.in0_block_w = 1;
        for (uint32_t cand : {8u, 4u, 2u}) {
            if (Kt % cand == 0 && 3u * c.per_core_N * cand * ts <= in1_budget) {
                c.in0_block_w = cand;
                break;
            }
        }
        c.in0_cores = largest_divisor_leq(Kt / c.in0_block_w, grid_cores);
        chunks.push_back(std::move(c));
    }
    return chunks;
}

MemoryConfig chunk_memory_config(MeshDevice * device, uint32_t K, const ShardedWeightChunk & c) {
    const CoreCoord dram = device->dram_grid_size();
    const CoreRangeSet dram_grid(CoreRange(CoreCoord{0, 0}, CoreCoord{dram.x - 1, dram.y - 1}));
    ShardSpec spec(dram_grid, {K, c.per_core_N * TILE}, ShardOrientation::ROW_MAJOR);
    return MemoryConfig(TensorMemoryLayout::WIDTH_SHARDED, BufferType::DRAM, spec);
}

void log_chunks(const char * name, const ShardedWeight & sw) {
    if (!verbose()) {
        return;
    }
    for (const auto & c : sw.chunks) {
        fmt::println(stderr,
            "metalium: dram-sharded weight '{}' [{}x{}] chunk n0={} nt={} per_core_N={} in0_block_w={} in0_cores={}",
            name, sw.n, sw.k, c.n0, c.n_tiles, c.per_core_N, c.in0_block_w, c.in0_cores);
    }
}

// Device-side conversion of an interleaved [1, 1, N, K] weight (mode 2).
std::shared_ptr<ShardedWeight> shard_device_weight(const Tensor & w) {
    auto * device = w.device();
    const auto shape = w.logical_shape();
    auto sw = std::make_shared<ShardedWeight>();
    sw->n = shape[-2];
    sw->k = shape[-1];
    sw->dtype = w.dtype();
    sw->chunks = plan_chunks(device, sw->n, sw->k, sw->dtype);

    // One bf16 transpose source for all chunks (block-float cannot be transposed directly).
    Tensor wb = w.dtype() == DataType::BFLOAT16 ? w : ttnn::typecast(w, DataType::BFLOAT16);
    for (auto & c : sw->chunks) {
        Tensor wc = wb;
        if (sw->chunks.size() > 1) {
            std::array<uint32_t, 4> begin{0, 0, c.n0 * TILE, 0};
            std::array<uint32_t, 4> end{1, 1, (c.n0 + c.n_tiles) * TILE, sw->k};
            std::array<uint32_t, 4> step{1, 1, 1, 1};
            wc = ttnn::slice(wb, begin, end, step);
        }
        Tensor wt = ttnn::transpose(wc, -2, -1);  // [1, 1, K, nt*32]
        if (w.dtype() != DataType::BFLOAT16) {
            wt = ttnn::typecast(wt, w.dtype());
        }
        c.weight = std::make_shared<Tensor>(ttnn::to_memory_config(wt, chunk_memory_config(device, sw->k, c)));
    }
    return sw;
}

// Runs fn(begin, end) over [0, n) split across the host's cores.
template <typename F>
void parallel_for(size_t n, F && fn) {
    const size_t hw = std::max(1u, std::thread::hardware_concurrency());
    const size_t workers = std::min<size_t>(std::min<size_t>(hw, 16), std::max<size_t>(1, n / 64));
    if (workers <= 1) {
        fn(size_t{0}, n);
        return;
    }
    std::vector<std::thread> threads;
    const size_t step = (n + workers - 1) / workers;
    for (size_t b = 0; b < n; b += step) {
        threads.emplace_back([&fn, b, e = std::min(n, b + step)] { fn(b, e); });
    }
    for (auto & t : threads) {
        t.join();
    }
}

// Rows [r0, r0 + rows) of a contiguous 2-D ggml weight as float.
void rows_to_float(const ggml_tensor * t, const void * data, uint32_t r0, uint32_t rows, float * out) {
    const size_t K = (size_t)t->ne[0];
    const char * base = (const char *)data + (size_t)r0 * t->nb[1];
    const auto * traits = ggml_get_type_traits(t->type);
    parallel_for(rows, [&](size_t b, size_t e) {
        const char * src = base + b * t->nb[1];
        float * dst = out + b * K;
        const size_t n = (e - b) * K;
        if (t->type == GGML_TYPE_F32) {
            std::memcpy(dst, src, n * sizeof(float));
        } else {
            traits->to_float(src, dst, (int64_t)n);
        }
    });
}

// Blocked transpose of a [rows, K] matrix: dst[k * rows + j] = src[j * K + k].
void transpose_rows(const float * src, uint32_t rows, uint32_t K, float * dst) {
    constexpr uint32_t B = 32;
    const uint32_t k_blocks = (K + B - 1) / B;
    parallel_for(k_blocks, [&](size_t kb0, size_t kb1) {
        for (uint32_t j0 = 0; j0 < rows; j0 += B) {
            const uint32_t j1 = std::min(rows, j0 + B);
            for (uint32_t k0 = (uint32_t)kb0 * B; k0 < std::min<uint32_t>(K, (uint32_t)kb1 * B); k0 += B) {
                const uint32_t k1 = std::min(K, k0 + B);
                for (uint32_t j = j0; j < j1; ++j) {
                    const float * s = src + (size_t)j * K;
                    for (uint32_t k = k0; k < k1; ++k) {
                        dst[(size_t)k * rows + j] = s[k];
                    }
                }
            }
        }
    });
}

// Row-major float [rows, cols] to an interleaved tiled tensor of `dtype`. Tiles are packed on the
// device (as the regular upload does); host-side block-float packing is far slower.
Tensor interleaved_from_host(std::vector<float> && v, uint32_t rows, uint32_t cols, DataType dtype, MeshDevice * device) {
    Tensor t(tt::tt_metal::HostBuffer(std::move(v)), ttnn::Shape({1, 1, rows, cols}), DataType::FLOAT32, Layout::ROW_MAJOR);
    return ttnn::tilize_with_zero_padding(t.to_device(device), std::nullopt, dtype);
}

// The tile layouts the decode and prefill programs below are built for.
bool weight_shape_ok(uint32_t N, uint32_t K, DataType dtype) {
    return N > 0 && K > 0 && N % TILE == 0 && K % TILE == 0 && tile_bytes(dtype) != 0;
}

std::optional<ttnn::operations::unary::UnaryWithParam> fused_activation(
        const std::optional<const ttnn::Activation> & activation) {
    return ttnn::operations::matmul::get_fused_activation(activation);
}

// M <= 32: DRAM-sharded program, activation width-sharded in L1.
Tensor decode_matmul(const ShardedWeight & sw, const Tensor & x,
                     const std::optional<const ttnn::Activation> & activation,
                     const MemoryConfig & final_mem, const ttnn::DeviceComputeKernelConfig & compute_config) {
    auto * device = x.device();
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t Kt = sw.k / TILE;
    const auto fused = fused_activation(activation);
    const MemoryConfig sharded_out(TensorMemoryLayout::WIDTH_SHARDED, BufferType::L1);

    std::vector<Tensor> outs;
    outs.reserve(sw.chunks.size());
    uint32_t last_in0_cores = 0;
    std::optional<Tensor> xsharded;
    for (const auto & c : sw.chunks) {
        if (!xsharded || c.in0_cores != last_in0_cores) {
            const CoreRangeSet cores = tt::tt_metal::num_cores_to_corerangeset(c.in0_cores, grid, true);
            ShardSpec spec(cores, {TILE, (Kt / c.in0_cores) * TILE}, ShardOrientation::ROW_MAJOR);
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
}

// Largest out_subblock_h * out_subblock_w within the dst register budget, widest first.
std::pair<uint32_t, uint32_t> pick_subblock(uint32_t per_core_M, uint32_t per_core_N, uint32_t max_tiles) {
    std::pair<uint32_t, uint32_t> best{1, 1};
    for (uint32_t w = std::min(per_core_N, max_tiles); w >= 1; --w) {
        if (per_core_N % w != 0) {
            continue;
        }
        for (uint32_t h = std::min(per_core_M, max_tiles / w); h >= 1; --h) {
            if (per_core_M % h == 0 && h * w > best.first * best.second) {
                best = {h, w};
            }
        }
    }
    return best;
}

// M > 32: 2D multicast matmul. in0 is the interleaved activation, in1 the same DRAM-sharded chunk
// the decode program reads; each worker column streams its slice of N straight from the banks.
Tensor prefill_matmul(const ShardedWeight & sw, const Tensor & x_in,
                      const std::optional<const ttnn::Activation> & activation,
                      const MemoryConfig & final_mem, const ttnn::DeviceComputeKernelConfig & compute_config) {
    auto * device = x_in.device();
    const Tensor x = x_in.memory_config().is_sharded() ? ttnn::to_memory_config(x_in, ttnn::DRAM_MEMORY_CONFIG) : x_in;
    const CoreCoord grid = device->compute_with_storage_grid_size();
    const uint32_t gy = grid.y;
    const uint32_t Kt = sw.k / TILE;
    const uint32_t M = x.logical_shape()[2];
    const uint32_t Mt = div_up(M, TILE);
    const uint32_t ts = tile_bytes(sw.dtype);
    const uint32_t budget = env_u32("GGML_METALIUM_DRAM_SHARDED_PREFILL_L1_KB", 900) * 1024;
    const uint32_t dst_tiles = ttnn::get_fp32_dest_acc_en(compute_config) ? 4 : 8;
    const auto fused = fused_activation(activation);
    const bool chunked = sw.chunks.size() > 1;

    // Circular buffers of one worker: double-buffered in0 and in1 blocks plus the output block.
    auto cb_bytes = [&](uint32_t pcm, uint32_t pcn, uint32_t bw) {
        return 2u * pcm * bw * 2048u + 2u * pcn * bw * ts + pcm * pcn * 2048u;
    };

    std::vector<Tensor> outs;
    outs.reserve(sw.chunks.size());
    for (const auto & c : sw.chunks) {
        // One worker column per DRAM bank shard. The 2D program's in1 reader walks the banks
        // assuming a worker block holds at least one whole shard (per_core_N >= the shard width);
        // a narrower block over-reads into its neighbour's columns.
        const uint32_t pcn = c.per_core_N;
        if (div_up(c.n_tiles, pcn) > grid.x) {
            throw std::runtime_error("more DRAM bank shards than worker columns");
        }

        // Rows of tiles per pass: as many as fit, split over the grid's rows.
        uint32_t pcm = div_up(Mt, gy);
        while (pcm > 1 && cb_bytes(pcm, pcn, 1) > budget) {
            --pcm;
        }
        const uint32_t rows_per_pass = std::min(Mt, pcm * gy) * TILE;

        std::vector<Tensor> parts;
        for (uint32_t m0 = 0; m0 < M; m0 += rows_per_pass) {
            const uint32_t m1 = std::min(M, m0 + rows_per_pass);
            Tensor xs = x;
            if (m0 != 0 || m1 != M) {
                std::array<uint32_t, 4> begin{0, 0, m0, 0};
                std::array<uint32_t, 4> end{1, 1, m1, sw.k};
                std::array<uint32_t, 4> step{1, 1, 1, 1};
                xs = ttnn::slice(x, begin, end, step);
            }
            const uint32_t pmt = div_up(m1 - m0, TILE);
            const uint32_t per_core_M = div_up(pmt, gy);
            uint32_t bw = 1;
            for (uint32_t cand : {8u, 4u, 2u}) {
                if (Kt % cand == 0 && cb_bytes(per_core_M, pcn, cand) <= budget) {
                    bw = cand;
                    break;
                }
            }
            const auto [sh, swd] = pick_subblock(per_core_M, pcn, dst_tiles);
            ttnn::operations::matmul::MatmulMultiCoreReuseMultiCastProgramConfig pc{
                .compute_with_storage_grid_size = grid,
                .in0_block_w = bw,
                .out_subblock_h = sh,
                .out_subblock_w = swd,
                .out_block_h = per_core_M,
                .out_block_w = pcn,
                .per_core_M = per_core_M,
                .per_core_N = pcn,
                .transpose_mcast = false,
                .fused_activation = fused,
                .fuse_batch = true,
            };
            const bool single = !chunked && m0 == 0 && m1 == M;
            parts.push_back(ttnn::operations::matmul::matmul(
                xs, *c.weight,
                /* transpose_a           = */ false,
                /* transpose_b           = */ false,
                /* memory_config         = */ single ? final_mem : ttnn::DRAM_MEMORY_CONFIG,
                /* dtype                 = */ std::nullopt,
                /* program_config        = */ pc,
                /* activation            = */ std::nullopt,
                /* compute_kernel_config = */ compute_config));
        }
        if (parts.size() == 1) {
            outs.push_back(std::move(parts[0]));
        } else {
            outs.push_back(ttnn::concat(parts, 2, chunked ? ttnn::DRAM_MEMORY_CONFIG : final_mem));
        }
    }
    if (outs.size() == 1) {
        return std::move(outs[0]);
    }
    return ttnn::concat(outs, 3, final_mem);
}

}  // namespace

int sharded_matmul_mode() {
    static const int mode = (int)env_u32("GGML_METALIUM_DRAM_SHARDED_MATMUL", 1);
    return mode;
}

bool upload_sharded_weight(ggml_tensor * tensor, const void * data, MeshDevice * device, DataType dtype) {
    if (sharded_matmul_mode() != 1 || tensor->extra == nullptr || tensor->view_src != nullptr ||
        tensor->buffer == nullptr ||
        ggml_backend_buffer_get_usage(tensor->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
        return false;
    }
    if (tensor->ne[2] != 1 || tensor->ne[3] != 1 || !ggml_is_contiguous(tensor) || !arch_supported(device)) {
        return false;
    }
    const ggml_type type = tensor->type;
    const bool float_type = type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
    if (!float_type && !(ggml_is_quantized(type) && ggml_get_type_traits(type)->to_float != nullptr)) {
        return false;
    }
    const uint32_t K = (uint32_t)tensor->ne[0];
    const uint32_t N = (uint32_t)tensor->ne[1];
    if (!weight_shape_ok(N, K, dtype)) {
        return false;
    }

    auto * meta = (ggml_tensor_extra_metalium *)tensor->extra;
    try {
        auto sw = std::make_shared<ShardedWeight>();
        sw->n = N;
        sw->k = K;
        sw->dtype = dtype;
        sw->chunks = plan_chunks(device, N, K, dtype);
        for (auto & c : sw->chunks) {
            // Rows of this chunk as fp32 tiles, transposed on the device, then rounded to the
            // weight format once.
            const uint32_t rows = c.n_tiles * TILE;
            std::vector<float> src((size_t)rows * K);
            rows_to_float(tensor, data, c.n0 * TILE, rows, src.data());
            Tensor wt = ttnn::transpose(interleaved_from_host(std::move(src), rows, K, DataType::FLOAT32, device), -2, -1);
            if (dtype != DataType::FLOAT32) {
                wt = ttnn::typecast(wt, dtype);
            }
            c.weight = std::make_shared<Tensor>(ttnn::to_memory_config(wt, chunk_memory_config(device, K, c)));
        }
        log_chunks(tensor->name, *sw);
        meta->tensor.reset();
        meta->row_folded.reset();
        meta->sharded_weight = std::move(sw);
        meta->sharded_weight_failed = false;
        return true;
    } catch (const std::exception & e) {
        fmt::println(stderr, "metalium: could not store '{}' [{}x{}] DRAM-sharded, using the interleaved layout: {}",
            tensor->name, N, K, e.what());
        meta->sharded_weight.reset();
        return false;
    }
}

Tensor restore_interleaved_weight(const ShardedWeight & sw) {
    auto * device = sw.chunks.front().weight->device();
    std::vector<float> full((size_t)sw.n * sw.k);
    for (const auto & c : sw.chunks) {
        const uint32_t cols = c.n_tiles * TILE;
        const std::vector<float> kn = c.weight->to_vector<float>();  // [K, cols]
        float * dst = full.data() + (size_t)c.n0 * TILE * sw.k;
        transpose_rows(kn.data(), sw.k, cols, dst);                 // -> [cols, K]
    }
    return interleaved_from_host(std::move(full), sw.n, sw.k, sw.dtype, device);
}

std::optional<Tensor> try_sharded_matmul(
        const ggml_tensor * weight_node,
        const Tensor & x,
        const std::optional<const ttnn::Activation> & activation,
        const std::optional<MemoryConfig> & out_mem,
        const ttnn::DeviceComputeKernelConfig & compute_config) {
    const int mode = sharded_matmul_mode();
    if (mode == 0 || weight_node == nullptr) {
        return std::nullopt;
    }
    // Only leaf weights that nothing writes between uploads: the copy is tied to the upload.
    if (weight_node->view_src != nullptr || weight_node->op != GGML_OP_NONE || weight_node->extra == nullptr) {
        return std::nullopt;
    }
    auto * meta = (ggml_tensor_extra_metalium *)weight_node->extra;
    if (meta->is_row_folded()) {
        return std::nullopt;
    }

    // Input: [1, 1, M, K] bf16 tiles on the device.
    if (x.storage_type() != tt::tt_metal::StorageType::DEVICE || x.layout() != Layout::TILE ||
        x.dtype() != DataType::BFLOAT16) {
        return std::nullopt;
    }
    const auto xs = x.logical_shape();
    if (xs.rank() != 4 || xs[0] != 1 || xs[1] != 1 || xs[2] == 0) {
        return std::nullopt;
    }

    if (meta->sharded_weight == nullptr) {
        // Mode 2: convert any eligible interleaved leaf on first use and drop the original.
        if (mode != 2 || meta->sharded_weight_failed || meta->tensor == nullptr) {
            return std::nullopt;
        }
        const Tensor & w = *meta->tensor;
        const auto ws = w.logical_shape();
        if (w.storage_type() != tt::tt_metal::StorageType::DEVICE || w.layout() != Layout::TILE ||
            w.memory_config().is_sharded() || ws.rank() != 4 || ws[0] != 1 || ws[1] != 1 ||
            !weight_shape_ok(ws[2], ws[3], w.dtype()) || !arch_supported(w.device())) {
            meta->sharded_weight_failed = true;
            return std::nullopt;
        }
        try {
            meta->sharded_weight = shard_device_weight(w);
            log_chunks(weight_node->name, *meta->sharded_weight);
            meta->tensor.reset();
        } catch (const std::exception & e) {
            fmt::println(stderr, "metalium: DRAM-sharded copy of '{}' failed: {}", weight_node->name, e.what());
            meta->sharded_weight.reset();
            meta->sharded_weight_failed = true;
            return std::nullopt;
        }
    }

    ShardedWeight & sw = *meta->sharded_weight;
    if (xs[3] != sw.k) {
        return std::nullopt;
    }
    const bool decode = xs[2] <= TILE;
    bool & failed = decode ? sw.decode_failed : sw.prefill_failed;
    if (failed) {
        return std::nullopt;
    }
    const MemoryConfig final_mem = out_mem.value_or(ttnn::DRAM_MEMORY_CONFIG);
    try {
        if (decode) {
            return decode_matmul(sw, x, activation, final_mem, compute_config);
        }
        return prefill_matmul(sw, x, activation, final_mem, compute_config);
    } catch (const std::exception & e) {
        // TTNN validation rejected this shape; the caller falls back to the interleaved weight.
        fmt::println(stderr, "metalium: DRAM-sharded {} matmul disabled for '{}' [{}x{}]: {}",
            decode ? "decode" : "prefill", weight_node->name, sw.n, sw.k, e.what());
        failed = true;
        return std::nullopt;
    }
}

}  // namespace ttggml
