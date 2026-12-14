#include <cstdint>

// In-place SET_ROWS into a TILE bf16 tensor (e.g. the KV cache), driven by a device-resident
// index tensor so it stays trace-safe (no host read of the indices).
//
//   src   : [1, 1, n_tokens, W] TILE bf16   (row t = the new row for token t)
//   cache : [1, 1, R, W]        TILE bf16   (row idx[t] <- src row t), written in place
//   idx   : ROW_MAJOR uint32 [1, 1, 1, n_tokens], a single page of n_tokens ids
//
// Each core owns a contiguous range of column tiles [ct_start, ct_end) and walks every token,
// so no two cores ever touch the same cache tile. For each (token, column tile) it reads the
// whole source and destination tiles into L1, copies the one row across, and writes the whole
// destination tile back. Whole-tile transfers keep every NOC access tile-aligned (Blackhole's
// DRAM needs 64B alignment; 32B face-row transfers are not safe there).
//
// TT tile = four 16x16 faces at byte offsets TL=0, TR=512, BL=1024, BR=1536 (bf16).
// Logical row r of a tile is the two 32-byte face rows at (r/16)*1024 + (r%16)*32 (+512).
//
// Runtime args:
//   0 src_addr  1 cache_addr  2 idx_addr  3 n_tokens  4 Wt (column tiles)
//   5 ct_start  6 ct_end      7 idx_page_bytes
// Compile args: src, cache, idx TensorAccessorArgs (in that order).

static inline void copy_tile_row(uint32_t src_l1, uint32_t sr, uint32_t dst_l1, uint32_t dr) {
    for (uint32_t half = 0; half < 2; half++) {
        const uint32_t so = (sr / 16) * 1024 + (sr % 16) * 32 + half * 512;
        const uint32_t dof = (dr / 16) * 1024 + (dr % 16) * 32 + half * 512;
        volatile tt_l1_ptr uint32_t* s = (volatile tt_l1_ptr uint32_t*)(src_l1 + so);
        volatile tt_l1_ptr uint32_t* d = (volatile tt_l1_ptr uint32_t*)(dst_l1 + dof);
        for (uint32_t w = 0; w < 8; w++) {   // 32 bytes = 16 bf16
            d[w] = s[w];
        }
    }
}

void kernel_main() {
    const uint32_t src_addr       = get_arg_val<uint32_t>(0);
    const uint32_t cache_addr     = get_arg_val<uint32_t>(1);
    const uint32_t idx_addr       = get_arg_val<uint32_t>(2);
    const uint32_t n_tokens       = get_arg_val<uint32_t>(3);
    const uint32_t Wt             = get_arg_val<uint32_t>(4);
    const uint32_t ct_start       = get_arg_val<uint32_t>(5);
    const uint32_t ct_end         = get_arg_val<uint32_t>(6);
    const uint32_t idx_page_bytes = get_arg_val<uint32_t>(7);

    constexpr uint32_t cb_src = tt::CBIndex::c_0;
    constexpr uint32_t cb_dst = tt::CBIndex::c_1;
    constexpr uint32_t cb_idx = tt::CBIndex::c_2;

    const uint32_t tb = get_tile_size(cb_src);
    constexpr auto src_args   = TensorAccessorArgs<0>();
    constexpr auto cache_args = TensorAccessorArgs<src_args.next_compile_time_args_offset()>();
    constexpr auto idx_args   = TensorAccessorArgs<cache_args.next_compile_time_args_offset()>();
    const auto src   = TensorAccessor(src_args, src_addr, tb);
    const auto cache = TensorAccessor(cache_args, cache_addr, tb);
    const auto idx   = TensorAccessor(idx_args, idx_addr, idx_page_bytes);

    cb_reserve_back(cb_src, 1);
    cb_reserve_back(cb_dst, 1);
    cb_reserve_back(cb_idx, 1);
    const uint32_t src_l1 = get_write_ptr(cb_src);
    const uint32_t dst_l1 = get_write_ptr(cb_dst);
    const uint32_t idx_l1 = get_write_ptr(cb_idx);

    noc_async_read_page(0, idx, idx_l1);
    noc_async_read_barrier();
    volatile tt_l1_ptr uint32_t* ids = (volatile tt_l1_ptr uint32_t*)idx_l1;

    for (uint32_t ct = ct_start; ct < ct_end; ct++) {
        for (uint32_t t = 0; t < n_tokens; t++) {
            const uint32_t r = ids[t];
            noc_async_read_tile((t / 32) * Wt + ct, src, src_l1);
            noc_async_read_tile((r / 32) * Wt + ct, cache, dst_l1);
            noc_async_read_barrier();
            copy_tile_row(src_l1, t % 32, dst_l1, r % 32);
            noc_async_write_tile((r / 32) * Wt + ct, cache, dst_l1);
            noc_async_write_barrier();
        }
    }
}
