#pragma once

#include <ttnn/tensor/tensor.hpp>
#include <ttnn/tensor/types.hpp>

namespace ttggml {
using namespace ttnn;

// In-place row write: cache[idx[t], :] = src[t, :] for t in [0, n_tokens).
//   src   : TILE bf16 [1, 1, n_tokens, W]
//   idx   : ROW_MAJOR uint32 [1, 1, 1, n_tokens] (device resident; read by the kernel)
//   cache : TILE bf16 [1, 1, R, W], modified in place and returned
// Runs entirely on device (no host round trip), so it is safe under trace capture.
ttnn::Tensor set_rows_tiled(const Tensor& src, const Tensor& idx, const Tensor& cache, uint32_t n_tokens);

// Whether set_rows_tiled() can handle these tensors.
bool set_rows_tiled_supported(const Tensor& src, const Tensor& idx, const Tensor& cache, uint32_t n_tokens);
}
