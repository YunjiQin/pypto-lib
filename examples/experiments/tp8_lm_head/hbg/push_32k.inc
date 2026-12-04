static __aicore__ void lm_head_dispatch_push(
    __gm__ bfloat16_t* hidden_window, __gm__ bfloat16_t* selected_hidden,
    int64_t tp_rank, int64_t group_base, __gm__ int64_t* context,
    int32_t block, int32_t /*block_count*/) {
#if defined(__DAV_VEC__)
  set_mask_norm();
  set_vector_mask(-1, -1);
  constexpr int peers = 8;
  constexpr int rows = 72;
  constexpr int width = 5120;
  constexpr int elements = rows * width;
  constexpr int stage_bytes = 32 * 1024;
  constexpr int stage_elems = stage_bytes / sizeof(bfloat16_t);
  constexpr int local_rows = 3;
  __gm__ bfloat16_t* slot = hidden_window + tp_rank * elements;
  if (block < peers - 1) {
    const uint32_t peer = group_base + (tp_rank + 1 + block) % peers;
    auto* comm = reinterpret_cast<__gm__ CommContext*>(context);
    const uint64_t offset = reinterpret_cast<uint64_t>(slot) - comm->windowsIn[comm->rankId];
    slot = reinterpret_cast<__gm__ bfloat16_t*>(comm->windowsIn[peer] + offset);

    // Flatten the contiguous source and destination so that full stages carry
    // exactly 32 KiB, including those crossing a 5120-element row boundary.
    using Shape = pto::Shape<1, 1, 1, 1, elements>;
    using Stride = pto::Stride<elements, elements, elements, elements, 1>;
    using Flat = pto::GlobalTensor<bfloat16_t, Shape, Stride, pto::Layout::ND>;
    using Stage = pto::Tile<pto::TileType::Vec, bfloat16_t, 1, stage_elems,
                            pto::BLayout::RowMajor, pto::DYNAMIC, pto::DYNAMIC>;
    Stage ping(1, stage_elems);
    Stage pong(1, stage_elems);
    TASSIGN(ping, 0);
    TASSIGN(pong, stage_bytes);
    Flat src(selected_hidden, Shape(), Stride());
    Flat dst(slot, Shape(), Stride());
    pipe_barrier(PIPE_ALL);
    pto::comm::TPUT(dst, src, ping, pong);
  } else {
    const int offset = (block - (peers - 1)) * local_rows * width;
    slot += offset;
    using Shape = pto::Shape<1, 1, 1, local_rows, width>;
    using Stride = pto::Stride<local_rows*width, local_rows*width, local_rows*width, width, 1>;
    using View = pto::GlobalTensor<bfloat16_t, Shape, Stride, pto::Layout::ND>;
    using Stage = pto::Tile<pto::TileType::Vec, bfloat16_t, local_rows, width,
                            pto::BLayout::RowMajor, pto::DYNAMIC, pto::DYNAMIC>;
    Stage tile(local_rows, width);
    TASSIGN(tile, 0);
    View src(selected_hidden + offset, Shape(), Stride());
    View dst(slot, Shape(), Stride());
    pipe_barrier(PIPE_ALL);
    pto::comm::TPUT(dst, src, tile);
  }
  pipe_barrier(PIPE_ALL);
  PTOAS__DCCI_SINGLE_CACHE_LINE(slot);
  pipe_barrier(PIPE_ALL);
  dsb(DSB_DDR);
#endif
  ptoas_auto_sync_tail(PTOAutoSyncTailMode::kBarrierAll);
}
