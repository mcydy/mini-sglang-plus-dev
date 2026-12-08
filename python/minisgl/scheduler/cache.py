from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Req
from minisgl.kvcache import BaseCacheHandle, MatchResult, create_prefix_cache
from minisgl.utils import div_ceil

if TYPE_CHECKING:
    from .utils import PendingReq


class CacheManager:
    def __init__(self, num_pages: int, page_size: int, page_table: torch.Tensor, type: str):
        # The `_free_slots` follows a page-aligned manner. For example, if page_size = 2,
        # the `_free_slots` may look like [0, 2, 4, 6, ...], and each slot represents a page.
        device = page_table.device
        self.free_slots = torch.arange(num_pages, dtype=torch.int32, device=device) * page_size
        self.prefix_cache = create_prefix_cache(device=device, type=type)
        self.device = device
        self.num_pages = num_pages
        self.page_table = page_table
        self.page_size = page_size

    def match_req(self, req: PendingReq) -> MatchResult:
        input_len = req.input_len
        assert input_len > 0, "Input length must be greater than 0."
        return self.prefix_cache.match_prefix(req.input_ids[: input_len - 1])

    @property
    def available_size(self) -> int:
        return self.prefix_cache.size_info.evictable_size + len(self.free_slots) * self.page_size

    def lock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=False)

    def unlock(self, handle: BaseCacheHandle) -> None:
        self.prefix_cache.lock_handle(handle, unlock=True)

    def allocate_paged(self, reqs: List[Req]) -> None:
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []
        for req in reqs:
            first_page = div_ceil(req.cached_len, self.page_size)
            last_page = div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.table_idx, first_page, last_page))
        if needed_pages > 0:
            allocated = self._page_to_token(self._allocate(needed_pages))
            _write_page_table(self.page_table, allocated, allocation_info, self.page_size)

    def cache_req(self, req: Req, *, finished: bool) -> None:
        # ==================================== valid cache region ====================================
        # [0, req.cached_len)                       This part is valid for attention kernel read/write.
        # [0, old_handle.cached_len)                This part is in the prefix cache before prefill.
        # [old_handle.cached_len, req.cached_len)   This part is allocated by cache manager for this request.
        # ================================== allocated cache region ==================================
        # [old_handle.cached_len, cached_len)       This part was not in the prefix cache when prefill,
        #                                           but later cached by other requests.
        #                                           We must free them to avoid memory leak.
        # [cached_len, new_handle.cached_len)       This part is newly inserted into the prefix cache.
        # [new_handle.cached_len, req.cached_len)   This part is tailing part that can not inserted into the prefix cache.
        #                                           We should free it if the request has finished.
        insert_ids = req.input_ids[: req.cached_len]
        page_indices = self.page_table[req.table_idx, : req.cached_len]
        old_handle = req.cache_handle
        cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
        # unlock until all operations on handle is done
        self.unlock(old_handle)
        # this part is already in the prefix cache, free it
        self._free(page_indices[old_handle.cached_len : cached_len])
        if finished:  # this tail part should be freed
            self._free(page_indices[new_handle.cached_len :])
        else:  # keep the tail part, update the handle
            req.cache_handle = new_handle
            self.lock(new_handle)

    def check_integrity(self) -> None:
        # spec 新增
        leftover = len(getattr(self, "spec_temp", {}))
        if leftover:
            raise RuntimeError(
                f"CacheManager integrity check failed: spec_temp 未清理 {leftover} 个请求，"
                "说明 _process_last_data 没调用 commit_spec_pages"
            )
        # end
        self.prefix_cache.check_integrity()
        cache_pages = self.prefix_cache.size_info.total_size // self.page_size
        if len(self.free_slots) + cache_pages != self.num_pages:
            raise RuntimeError(
                "CacheManager integrity check failed:"
                f" free_pages({len(self.free_slots)}) +"
                f" cache_pages({cache_pages}) != num_pages({self.num_pages})"
            )
        if self.page_size > 1:
            assert torch.all(self.free_slots % self.page_size == 0)

    @contextmanager
    def lazy_free_region(self):
        def lazy_free(indices: torch.Tensor) -> None:
            lazy_free_list.append(indices[:: self.page_size])

        lazy_free_list: List[torch.Tensor] = []
        try:
            self._free = lazy_free
            yield
        finally:
            del self._free
            self.free_slots = torch.cat([self.free_slots] + lazy_free_list)

    def _allocate(self, needed_pages: int) -> torch.Tensor:
        if needed_pages > (free_pages := len(self.free_slots)):
            evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)
            self.free_slots = torch.cat([self.free_slots, evicted[:: self.page_size]])
            assert len(self.free_slots) >= needed_pages, "Eviction did not free enough space."
        allocated = self.free_slots[:needed_pages]
        self.free_slots = self.free_slots[needed_pages:]
        return allocated

    # 将释放的物理页索引重新归还给全局的空闲池
    def _free(self, indices: torch.Tensor) -> None:
        if len(indices) > 0:
            self.free_slots = torch.cat([self.free_slots, indices[:: self.page_size]])

    # 页号映射到物理显存中具体的 Token 位置。
    # 输入 pages：一个张量，包含了一系列物理页号。如 [10, 25]
    # 输出：一个展平后的张量，包含这些页中所有 Token 的具体索引。
    # 比如： page_size = 16，每页16个token，输入页号 [10, 25]：
    #       页 10 包含 Token 索引：160 到 175（即 10*16 到 10*16+15）
    #       页 25 包含 Token 索引：400 到 415（即 25*16 到 25*16+15）
    #       输出就是 [160, 161, ..., 175, 400, 401, ..., 415]

    def _page_to_token(self, pages: torch.Tensor) -> torch.Tensor:
        if self.page_size == 1:
            return pages
        # [X * page_size] -> [X * page_size, ..., X * page_size + page_size - 1]
        offsets = torch.arange(self.page_size, device=self.device, dtype=torch.int32)
        return (pages.unsqueeze(1) + offsets).flatten()
    # ════════════════════════════════════════════════════════════════════
    # spec 新增：投机解码VERIFY的KV页生命周期
    # ════════════════════════════════════════════════════════════════════
    def allocate_spec_pages(self, req: Req, start_pos: int, count: int) -> torch.Tensor:
        """为 VERIFY 的 [start_pos, start_pos+count) 正式扣账分配新页并写 page_table。

        为什么不复用 allocate_paged：
            它按 req.cached_len → req.device_len 算区间，而 verify 时 device_len
            还没推进（complete_one 在 forward_batch 里才调），Req.extend_len 又是
            只读 property。这里直接按【绝对位置】分，绕开这两个字段。

        ★ start_pos 传 L（不是 L-1）：
            verify 的 K+1 个输入是 [ctx[-1], c0..c_{K-1}]，位置 [L-1 .. L+K-1]。
            第 0 个位置 L-1 是已提交 token 的重算位，复用原有页（由原allocate_paged 覆盖），不新分配、不污染共享前缀；
            后面 K 个位置 [L .. L+K-1] 才是本次要新开的临时页。
        """
        if count <= 0:
            return torch.empty(0, dtype=torch.int32, device=self.device)

        assert self.page_size == 1, (
            f"spec 临时页目前只支持 page_size=1，实际={self.page_size}；"
            "page_size>1 需按页对齐补齐区间"
        )
        end_pos = start_pos + count
        assert 0 <= start_pos < end_pos <= self.page_table.shape[1], (
            f"spec 页区间越界 [{start_pos}, {end_pos}) vs "
            f"page_table 第二维 {self.page_table.shape[1]}"
        )

        # 关键：走 _allocate，页才真正从 free_slots 扣掉，check_integrity 才平
        allocated = self._page_to_token(self._allocate(count))
        self.page_table[req.table_idx, start_pos:end_pos] = allocated
        return allocated

    def register_spec_pages(
        self, req: Req, start_pos: int, count: int, allocated: torch.Tensor
    ) -> None:
        """把本次临时页区间记在 CacheManager 上（不挂 req，避免 __slots__）。"""
        if not isinstance(getattr(self, "spec_temp", None), dict):
            self.spec_temp = {}
        self.spec_temp[req.uid] = {
            "start_pos": int(start_pos),
            "end_pos": int(start_pos + count),
            "allocated": allocated.detach().clone(),
            "table_idx": int(req.table_idx),
        }

    def commit_spec_pages(self, req: Req, kv_commit_end: int) -> dict:
        """按 accepted 边界拆账，必须在 cache_req(finished=True) 之前调用。

            [start_pos, kv_commit_end)  保留 -> 成为正常 KV，请求结束时由 cache_req 统一回收
            [kv_commit_end, end_pos)    释放 -> 立刻归还 free_slots

          kv_commit_end = committed_len + accepted_len 正好就是 有效页边界：
          bonus / 修正token是logits输出、没有KV，不占页，下一步当普通 decode 重算。
        """
        st = getattr(self, "spec_temp", {}).pop(req.uid, None)
        if st is None:
            return {"kept": 0, "released": 0, "reason": "no spec_temp"}

        start, end = st["start_pos"], st["end_pos"]
        cut = max(start, min(int(kv_commit_end), end))
        keep = cut - start
        release = end - cut

        if release > 0:
            # 只归还被拒段；accepted 段绝不能 free，否则和 cache_req 重复计数
            self._free(st["allocated"][keep:])
            #   抹成 -1：这些页已归还，留着旧页号会被下一轮 cache_req / allocate_paged
            #   当成合法页再次 _free。写 -1 安全，因为：
            #   1.attention 的 seq_len 到 kv_commit_end 为止，读不到这段；
            #   2.cache_req 取 page_table[:req.cached_len]，cached_len << kv_commit_end，也不含这段；
            #   3.下一轮 allocate_paged 会覆盖 [cached_len, device_len) 把它写回合法页。
            self.page_table[st["table_idx"], cut:end] = -1

        return {
            "kept": keep,
            "released": release,
            "start": start,
            "end": end,
            "commit_end": int(kv_commit_end),
        }

def _write_page_table(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    needed_tokens = len(allocated)
    table_idx_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    positions_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    offset = 0
    for table_idx, first_page, last_page in allocation_info:
        first_pos, last_pos = first_page * page_size, last_page * page_size
        length = last_pos - first_pos
        table_idx_host[offset : offset + length].fill_(table_idx)
        torch.arange(first_pos, last_pos, out=positions_host[offset : offset + length])
        offset += length
    assert offset == needed_tokens, "Mismatch in allocated tokens and filled tokens."
    table_idxs = table_idx_host.to(page_table.device, non_blocking=True)
    offsets = positions_host.to(page_table.device, non_blocking=True)
    page_table[table_idxs, offsets] = allocated
