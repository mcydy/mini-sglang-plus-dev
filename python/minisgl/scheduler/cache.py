from __future__ import annotations

from contextlib import contextmanager
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Req
from minisgl.kvcache import BaseCacheHandle, MatchResult, create_prefix_cache
from minisgl.utils import div_ceil, init_logger
from minisgl.offload import chain_page_hashes

logger = init_logger(__name__)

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
        # input_len = req.input_len
        # assert input_len > 0, "Input length must be greater than 0."
        # return self.prefix_cache.match_prefix(req.input_ids[: input_len - 1])
        ids = req.input_ids[: req.input_len - 1]
        off = getattr(self, "offload", None)
        if off is None:
            return self.prefix_cache.match_prefix(ids)
        # l2 add
        r = self._match_req_with_l2(req, ids)
        logger.warning(
            "[OFFLOAD][MATCH] uid=%s 输入长度=%d -> 最终可复用前缀=%d l2统计=%s",
            getattr(req, "uid", "?"), int(req.input_len),
            _handle_len(_handle_of(r)), off.stats(),
        )
        # l2 end
        return r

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
        # spec end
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
        # l2 add
        self.check_l2_integrity()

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
            # evicted = self.prefix_cache.evict((needed_pages - free_pages) * self.page_size)
            # l2 add
            evicted = self._evict_with_backup((needed_pages - free_pages) * self.page_size)
            # l2 end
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
    # ════════════════════════════════════════════════════════════════════
    # Hicache 新增方法 l2 add
    # ════════════════════════════════════════════════════════════════════
    def _kv_buffer(self):
        for n in ("kv_buffer", "kv_cache", "kvcache", "_kv_buffer"):
            v = getattr(self, n, None)
            if v is not None:
                return v
        raise RuntimeError(
            "CacheManager 上没有 KV pool"
        )

    def _cfg_value(self, name: str, default):
        cfg = getattr(self, "_cfg", None)
        return getattr(cfg, name, default) if cfg is not None else default

    def _alloc_l1_pages(self, n_pages: int) -> tuple[torch.Tensor, torch.Tensor]:
        P = int(self.page_size)
        pages = self._allocate(n_pages)
        token_slots = self._page_to_token(pages)
        starts = _to_list(pages)
        if len(starts) != n_pages or any(s % P != 0 for s in starts):
            raise AssertionError(f"页起始未按 P={P} 对齐：{starts[:8]}")
        return pages, token_slots

    def _evict_with_backup(self, size: int) -> torch.Tensor:
        off = getattr(self, "offload", None)
        if off is None:
            logger.warning("[OFFLOAD][EVICT-SKIP] offload=None size=%d", size)
            return self.prefix_cache.evict(size)

        evicted = self.prefix_cache.evict(size)
        if len(evicted) == 0:
            logger.warning("[OFFLOAD][EVICT-SKIP] evicted=0 size=%d", size)
            return evicted

        nodes = getattr(self.prefix_cache, "last_evicted_nodes", None)
        if nodes is None:
            raise RuntimeError(
                "RadixPrefixCache 未记录 last_evicted_nodes；请按 cache_py_patch.md §0 "
                "给 radix_cache.py 加 3 行。evict() 只返回 node.value 物理 slot，"
                "不带 token ids，L2 的 page_hash 没有输入。"
            )
        keys, views = off.keys_and_views_from_radix_nodes(
            self._kv_buffer(), nodes, page_size=self.page_size
        )
        if keys:
            off.backup_from_gpu(keys, views, non_blocking=False)   # Phase 1 全同步
            # l3 add
            l3 = getattr(self, "mooncake_l3", None)
            if l3 is not None:
                l3.enqueue_from_l2(off, keys)
            # l3 end
            # logger.warning(
            #     "[OFFLOAD][EVICT] size=%d evicted_tokens=%d pages=%d parts=%d",
            #     size, len(evicted), len(keys), off.stats().get("part_count", 1),
            # )
            logger.warning(
                "[OFFLOAD][EVICT] 请求腾出token=%d 实际逐出token=%d 共多少页=%d k/v切片多少个=%d",
                size, len(evicted), len(keys), off.stats().get("part_count", 1),
            )
        return evicted

    def _match_req_with_l2(self, req, token_ids=None):
        P = int(self.page_size)
        raw = token_ids if token_ids is not None else req.input_ids[: req.input_len - 1]
        if not hasattr(raw, "detach"):
            raw = torch.as_tensor(raw, device=self.device)
        ids = _to_list(raw)                       # 一次 CPU 搬回，供 page_hash 用

        #----------------------------------l1中查找-------------------------------------------------
        r1 = self.prefix_cache.match_prefix(raw)  #  原 L1 逻辑，不递归
        # 不支持l2,直接返回
        off = getattr(self, "offload", None)
        if off is None:
            return r1

        cached = _handle_len(_handle_of(r1))
        if cached % P != 0:
            raise AssertionError(
                f"match_prefix 返回 {cached} 未按 P={P} 对齐；_tree_walk 的 align_down 被绕过"
            )
        #----------------------------------l2中查找-------------------------------------------------
        keys: list[bytes] = []
        # for _p, k in _iter_page_hashes(ids, P, start_pos=cached):
        #     if not off.exists([k])[0]:
        #         break                             # 连续前缀：第一个 miss 就停
        first_p = cached // P
        for p, k in chain_page_hashes(ids, P):    #  从第 0 页滚，不能从 cached 起
            if p < first_p:
                continue
            if not off.exists([k])[0]:
                break                             # 第一个 miss 就停
            keys.append(k)
        #----------------------------------l3中查找-------------------------------------------------
        # l3 add 不支持l3,就不再缓存池中找
        l3 = getattr(self, "mooncake_l3", None)
        if l3 is not None:
            keys = l3.extend_prefix(off, ids, P, cached, keys)
        # l3 end


        #----------------------------------l1统计匹配率-------------------------------------------------
        if not keys:
            # logger.warning(
            #         "[OFFLOAD][PROBE] uid=%s l1=%d hit_pages=%d first_miss_at=%s l2_used=%d",
            #         getattr(req, "uid", "?"), cached, len(keys),
            #         cached + len(keys) * P, off.stats()["used"],
            #     )
            logger.warning(
                    "[OFFLOAD][L1PROBE] uid=%s l1命中=%d token。l2续命中=%d 页。  首个未命中的位置=%s l2已存=%d",
                    getattr(req, "uid", "?"), cached, len(keys),
                    cached + len(keys) * P, off.stats()["used"],
                )
            return r1                             # L2 无额外命中，纯原路径

        #----------------------------------l2/l3命中 锁页--------------------------------------------------
        n_pages = len(keys)
        new_cached = cached + n_pages * P
        if len(ids) < new_cached:
            raise AssertionError(
                f"序列长度 {len(ids)} < L2 命中后 {new_cached}；"
                "token_ids 与 match_prefix 入参不同源"
            )

        # l2 add
        h1 = _handle_of(r1)
        # r1 未锁，evict 可能逐出它；cached=0 时 h1 是 root，lock/unlock 是零操作
        self.prefix_cache.lock_handle(h1, unlock=False)

        #----------------------------------旧kv 驱逐加载到L2-------------------------------------------------
        try:
            pages, token_slots = self._alloc_l1_pages(n_pages)
        except (RuntimeError, AssertionError) as e:
            _LOG.warning("[OFFLOAD][HIT-SKIP] %s uid=%s", e, getattr(req, "uid", "?"))
            return r1
        finally:
            self.prefix_cache.lock_handle(h1, unlock=True)   # 计数一加一减抵消
        # l2 end

        views = [off.gpu_page_view(self._kv_buffer(), int(s)) for s in _to_list(pages)]

        #---------------------------------l2/l3命中 加载回GPU显存--------------------------------------------
        # 全有或全无：任一 miss 就归还刚分的页，整段回退到 L1
        if off.load_back_to_gpu(keys, views, non_blocking=False) != n_pages:
            self._free(token_slots)
            logger.warning(
                "[OFFLOAD][LOAD] partial miss -> 整段回退 uid=%s", getattr(req, "uid", "?")
            )
            return r1

        #   不在 match 阶段碰 page_table：此刻 req 是 PendingReq，没有 table_idx。
        #   框架分配槽位后会用 handle.get_matched_indices() 自己写 page_table。
        #   我们要做的只是：让返回 handle 的 indices 包含「L1 段 + L2 恢复段」。
        if len(_to_list(token_slots)) != new_cached - cached:
            raise AssertionError("token_slots 长度与命中段不匹配")

        #   重新挂树：恢复段已被 evict 删掉，不插回去则框架取不到这段索引，
        #   lock_handle 也保护不到它。L1 段索引从 r1 自己的 handle 取，
        #   不依赖 table_idx（树里 node.value 存的就是物理索引）。
        # l1_handle = _handle_of(r1)
        # l1_indices = l1_handle.get_matched_indices()          # 长度 = cached
        # full_ids = raw[:new_cached]                           # 原切片，dtype 天然一致
        # full_indices = torch.cat([
        #     l1_indices.detach().to(token_slots.device, dtype=token_slots.dtype),
        #     token_slots,
        # ])
        # l2 add
        l1_handle = _handle_of(r1)
        #   cached == 0 时 r1 指向 root，RadixCacheHandle.get_matched_indices()
        #   的 value_list 为空、torch.cat([]) 会炸。框架自己走空切片分支，从不
        #   在这个场景调它。L2 侧也必须绕过。
        if cached > 0:
            l1_indices = l1_handle.get_matched_indices().detach().to(
                token_slots.device, dtype=token_slots.dtype
            )
        else:
            l1_indices = torch.empty(
                0, dtype=token_slots.dtype, device=token_slots.device
            )
        full_ids = raw[:new_cached]                           # 原切片，dtype 天然一致
        full_indices = torch.cat([l1_indices, token_slots])
        assert len(full_indices) == new_cached, "L1 + L2 恢复段长度不符"

        ins = self.prefix_cache.insert_prefix(full_ids, full_indices)
        r2 = _new_match_result(_handle_of(ins))               #  真 RadixCacheHandle

        # logger.warning(
        #     "[OFFLOAD][HIT] uid=%s l1=%d l2_pages=%d -> cached=%d",
        #     getattr(req, "uid", "?"), cached, n_pages, new_cached,
        # )
        logger.warning(
            "[OFFLOAD][HIT] uid=%s 命中L1token=%d l2恢复页=%d -> 最终可复用前缀=%d",
            getattr(req, "uid", "?"), cached, n_pages, new_cached,
        )
        return r2

    def check_l2_integrity(self, strict: bool = True) -> None:
        """check_integrity() 末尾调用。原恒等式一行不动；offload=None 直接 return。"""
        off = getattr(self, "offload", None)
        if off is None:
            return
        st = off.stats()
        assert 0 <= st.get("used", 0) <= st.get("capacity", 0), f"L2 账本越界: {st}"
        free_host = getattr(off, "host_slot_free", None)
        if free_host is not None:
            assert len(free_host) + st["used"] == st["capacity"], (
                f"L2 host_slot 账本不平: free={len(free_host)} used={st['used']} "
                f"cap={st['capacity']}"
            )
        if not strict:
            return

        P = int(self.page_size)
        tree_slots: set[int] = set()
        stack = [self.prefix_cache.root_node]
        while stack:
            node = stack.pop()
            if not node.is_root():
                tree_slots.update(int(x) for x in _to_list(node.value)[::P])
            stack.extend(node.children.values())
        free_slots = {int(x) for x in _to_list(self.free_slots)}
        overlap = tree_slots & free_slots
        assert not overlap, f"脏命中 / 重复 free：{sorted(overlap)[:8]}"
        for uid, stt in getattr(self, "spec_temp", {}).items():
            for s in _to_list(stt.get("allocated", [])):
                if int(s) in tree_slots:
                    raise AssertionError(
                        f"uid={uid} 的 spec_temp 页 {int(s)} 出现在 RadixTree 中"
                    )
        logger.warning(
            "[OFFLOAD][LEDGER] 页大小=%d 树内页tree_pages=%d 空闲页free=%d  l2=%s",
            P, len(tree_slots), len(free_slots), st,
        )

    def offload_stats(self) -> dict:
        off = getattr(self, "offload", None)
        if off is None:
            return {"enabled": False}
        return {"enabled": True, **off.stats()}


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

# ════════════════════════════════════════════════════════════════════
# Hicache 新增方法 l2 add
# ════════════════════════════════════════════════════════════════════
def _to_list(t) -> list[int]:
    """张量 -> Python int list；GPU 一次搬回，避免逐元素 .item() 隐式同步。"""
    if isinstance(t, (list, tuple)):
        return [int(x) for x in t]
    x = t.detach()
    if bool(getattr(x, "is_cuda", False)) or str(getattr(x, "device", "cpu")) != "cpu":
        x = x.to("cpu")
    v = x.tolist()
    if isinstance(v, (int, float)):
        return [int(v)]
    return [int(i) for i in v]


def _handle_of(x):
    if hasattr(x, "get_matched_indices"):
        return x
    for name in ("cuda_handle", "handle"):
        v = getattr(x, name, None)
        if v is not None and hasattr(v, "get_matched_indices"):
            return v
    if isinstance(x, tuple):
        for v in x:
            if hasattr(v, "get_matched_indices"):
                return v
    raise TypeError(f"无法从 {type(x).__name__} 取出 BaseCacheHandle")


def _handle_len(h) -> int:
    for name in ("cached_len", "prefix_len", "matched_len", "length", "num_matched"):
        v = getattr(h, name, None)
        if isinstance(v, int) and not isinstance(v, bool):
            return int(v)
    if dataclasses.is_dataclass(h):
        for f in dataclasses.fields(h):
            v = getattr(h, f.name)
            if isinstance(v, int) and not isinstance(v, bool):
                return int(v)
    raise TypeError("BaseCacheHandle 里找不到 int 型匹配长度字段")


def _new_match_result(handle):
    """构造与原框架完全相同类型的 MatchResult（单字段 cuda_handle）。"""
    return MatchResult(handle)


def _iter_page_hashes(ids: list[int], P: int, start_pos: int):
    # L2 缓存哈希生成器
    # 调用 offload 模块，按页（Page）切分 Token 序列并生成链式哈希。
    from minisgl.offload import iter_page_hashes
    return iter_page_hashes(ids, P, start_pos=start_pos)


def _expand_pages(pages: torch.Tensor, P: int, device) -> torch.Tensor:
    """页起始数组 -> token 级物理 slot。仅 _page_to_token 缺失时兜底。"""
    out: list[int] = []
    for s in _to_list(pages):
        out.extend(s + i for i in range(P))
    return torch.tensor(out, dtype=pages.dtype, device=device)


def _write_l2_page_table(self, token_slots, table_idx: int, cached: int, new_cached: int) -> None:
    P = int(self.page_size)
    _write_page_table(
        self.page_table,
        token_slots,
        [(int(table_idx), cached // P, new_cached // P)],
        P,
    )