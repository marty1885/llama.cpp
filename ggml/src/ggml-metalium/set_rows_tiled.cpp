#include "set_rows_tiled.hpp"
#include "tt-metalium/host_api.hpp"
#include "tt-metalium/kernel_types.hpp"
#include <ttnn/device_operation.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include "ttnn/types.hpp"
#include "utils.hpp"

#include <variant>

using namespace tt::tt_metal;

namespace {

uint32_t outer_volume(const ttnn::Shape& s) {
    uint32_t v = 1;
    for (int i = 0; i + 2 < (int)s.rank(); i++) {
        v *= s[i];
    }
    return v;
}

struct SetRowsTiledDeviceOperation {
    struct operation_attributes_t { uint32_t n_tokens; };
    struct tensor_args_t { const Tensor& src; const Tensor& idx; const Tensor& cache; };
    using spec_return_value_t = ttnn::TensorSpec;
    using tensor_return_value_t = Tensor;

    struct ProgramFactory {
        struct shared_variables_t {
            tt::tt_metal::KernelHandle dm;
            tt::tt_metal::CoreRangeSet all_cores;
        };
        using cached_program_t = ttnn::device_operation::CachedProgram<shared_variables_t>;
        static cached_program_t create(
            const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
        static void override_runtime_arguments(
            cached_program_t&, const operation_attributes_t&, const tensor_args_t&, tensor_return_value_t&);
    };
    using program_factory_t = std::variant<ProgramFactory>;
    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&) {
        return ProgramFactory{};
    }
    static void validate_on_program_cache_miss(const operation_attributes_t& a, const tensor_args_t& t) {
        TT_FATAL(ttggml::set_rows_tiled_supported(t.src, t.idx, t.cache, a.n_tokens),
            "set_rows_tiled: unsupported tensors (src {}, idx {}, cache {})",
            t.src.logical_shape(), t.idx.logical_shape(), t.cache.logical_shape());
    }
    static void validate_on_program_cache_hit(const operation_attributes_t& a, const tensor_args_t& t) {
        validate_on_program_cache_miss(a, t);
    }
    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t& t) {
        return t.cache.tensor_spec();
    }
    static tensor_return_value_t create_output_tensors(const operation_attributes_t&, const tensor_args_t& t) {
        return t.cache;  // in place
    }
};

SetRowsTiledDeviceOperation::ProgramFactory::cached_program_t
SetRowsTiledDeviceOperation::ProgramFactory::create(
    const operation_attributes_t& a, const tensor_args_t& t, tensor_return_value_t& out) {
    tt::tt_metal::Program program{};
    const uint32_t Wt = t.cache.padded_shape()[-1] / 32;
    auto* sbuf = t.src.buffer();
    auto* ibuf = t.idx.buffer();
    auto* obuf = out.buffer();
    const uint32_t idx_page_bytes = (uint32_t)ibuf->page_size();

    IDevice* device = t.src.device();
    auto grid = device->compute_with_storage_grid_size();
    auto [num_cores, all_cores, cg1, cg2, work1, work2] = tt::tt_metal::split_work_to_cores(grid, Wt);

    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_0, 1, t.src.dtype());
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_1, 1, t.cache.dtype());
    const uint32_t idx_cb_bytes = ((idx_page_bytes + 63) / 64) * 64;  // keep the L1 scratch 64B aligned
    MakeCircularBuffer(program, all_cores, tt::CBIndex::c_2, idx_cb_bytes, idx_cb_bytes, tt::DataFormat::UInt32);

    std::vector<uint32_t> ct;
    TensorAccessorArgs(*sbuf).append_to(ct);
    TensorAccessorArgs(*obuf).append_to(ct);
    TensorAccessorArgs(*ibuf).append_to(ct);
    KernelHandle dm = CreateMetaliumKernel(program, "set_rows_tiled_dm", all_cores, DataMovementConfig{
        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = ct});

    uint32_t start = 0;
    for (const auto& [group, work] : {std::make_pair(cg1, work1), std::make_pair(cg2, work2)}) {
        for (const auto& range : group.ranges()) {
            for (const auto& core : range) {
                SetRuntimeArgs(program, dm, core, std::vector<uint32_t>{
                    (uint32_t)sbuf->address(), (uint32_t)obuf->address(), (uint32_t)ibuf->address(),
                    a.n_tokens, Wt, start, start + work, idx_page_bytes});
                start += work;
            }
        }
    }
    return {std::move(program), {dm, all_cores}};
}

void SetRowsTiledDeviceOperation::ProgramFactory::override_runtime_arguments(
    cached_program_t& cp, const operation_attributes_t&, const tensor_args_t& t, tensor_return_value_t& out) {
    auto& program = cp.program;
    for (const auto& range : cp.shared_variables.all_cores.ranges()) {
        for (const auto& core : range) {
            auto& ra = GetRuntimeArgs(program, cp.shared_variables.dm, core);
            ra[0] = t.src.buffer()->address();
            ra[1] = out.buffer()->address();
            ra[2] = t.idx.buffer()->address();
        }
    }
}

} // namespace

bool ttggml::set_rows_tiled_supported(const Tensor& src, const Tensor& idx, const Tensor& cache, uint32_t n_tokens) {
    if (src.storage_type() != StorageType::DEVICE || idx.storage_type() != StorageType::DEVICE ||
        cache.storage_type() != StorageType::DEVICE) {
        return false;
    }
    if (src.layout() != ttnn::TILE_LAYOUT || cache.layout() != ttnn::TILE_LAYOUT ||
        src.dtype() != DataType::BFLOAT16 || cache.dtype() != DataType::BFLOAT16) {
        return false;
    }
    if (idx.layout() != ttnn::ROW_MAJOR_LAYOUT || idx.dtype() != DataType::UINT32) {
        return false;
    }
    const auto& ss = src.logical_shape();
    const auto& cs = cache.logical_shape();
    const auto& is = idx.logical_shape();
    if (ss.rank() < 2 || cs.rank() < 2 || outer_volume(ss) != 1 || outer_volume(cs) != 1) {
        return false;
    }
    if (ss[-1] != cs[-1] || ss[-2] != n_tokens || is.volume() != n_tokens || is[-1] != n_tokens) {
        return false;
    }
    // the kernel stages one index page in L1
    return n_tokens > 0 && n_tokens <= 8192;
}

ttnn::Tensor ttggml::set_rows_tiled(const Tensor& src, const Tensor& idx, const Tensor& cache, uint32_t n_tokens) {
    return ttnn::device_operation::launch<SetRowsTiledDeviceOperation>(
        SetRowsTiledDeviceOperation::operation_attributes_t{n_tokens},
        SetRowsTiledDeviceOperation::tensor_args_t{src, idx, cache});
}
