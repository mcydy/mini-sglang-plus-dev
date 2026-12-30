from __future__ import annotations

from collections import OrderedDict
from typing import Any, Callable, Sequence

import torch
from  minisgl.utils import init_logger
from .base import L2Entry, OffloadBackend
from .page_hash import page_hash, chain_page_hashes

_Parts = tuple["torch.Tensor", ...]

logger = init_logger(__name__)


def make_kvcache_pool_page_view(page_size: int) -> Callable[[Any, int], _Parts]:
    """ 返回 (K_layer0, V_layer0, K_layer1, V_layer1, ...) 共 2*num_layers 个切片。
        每个切片形状 [page_size, ...]，第一维是 raw token 位置。
    """
    P = int(page_size)
    def fn(pool, page_idx: int):
        parts = []
        for layer in range(int(pool.num_layers)):
            parts.append(pool.k_cache(layer)[page_idx])   # 整页，形状 [P, kv_heads, head_dim]
            parts.append(pool.v_cache(layer)[page_idx])
        return tuple(parts)
    return fn 

def _normalize_parts(x) -> _Parts:
    """page_view_fn 可以返回单个 Tensor 或一串 Tensor，统一成 tuple。"""
    if hasattr(x, "detach") and hasattr(x, "numel"):
        return (x,)
    parts = tuple(x)
    if not parts:
        raise ValueError("page_view_fn 返回了空 parts")
    for p in parts:
        if not (hasattr(p, "detach") and hasattr(p, "numel")):
            raise TypeError(f"page_view_fn 的 part 不是 Tensor: {type(p)}")
    return parts

def _node_full_ids(node, cpu) -> list[int]:
    parts = []
    while not node.is_root():
        parts.append(node._key)
        node = node.parent
    parts.reverse()
    out: list[int] = []
    for t in parts:
        out.extend(cpu(t))
    return out

class LocalHostBackend(OffloadBackend):
    """本机 L2 """
    def __init__(
        self,
        *,
        kv_buffer: Any,
        page_size: int,
        host_ratio: float = 2.0,
        num_pages: int | None = None,
        page_view_fn: Callable[[Any, int], Any] | None = None,
        pin_memory: bool = True,
    ) -> None:
        self.page_size = int(page_size)
        if self.page_size <= 0:
            raise ValueError("page_size 必须 > 0")
        if host_ratio <= 0:
            raise ValueError("host_ratio 必须 > 0")

        if num_pages is None:
            raise ValueError("传了 page_view_fn 就必须同时传 num_pages")
        self.page_view_fn = page_view_fn
        inferred_pages = int(num_pages)

        self.num_pages = inferred_pages
        if self.num_pages <= 0:
            raise ValueError("num_pages 必须 > 0")

        # 用第 0 页探测 parts 的 shape / dtype / 字节数；只建视图，不复制数据
        probe = _normalize_parts(self.page_view_fn(kv_buffer, 0))
        self.part_shapes = [tuple(p.shape) for p in probe]
        self.part_dtypes = [p.dtype for p in probe]
        self.part_nbytes = [int(p.numel() * p.element_size()) for p in probe]
        self.part_offsets: list[int] = []
        off = 0
        for nb in self.part_nbytes:
            self.part_offsets.append(off)
            off += nb
        self.page_nbytes = int(off)          # 一整页总字节数（stats / bytes 路径用）
        if self.page_nbytes <= 0:
            raise ValueError("单页字节数为 0，检查 page_view_fn")
        if len(probe) != 2 * _num_layers_of(kv_buffer) and hasattr(kv_buffer, "num_layers"):
            pass

        self.capacity = max(1, int(self.num_pages * float(host_ratio)))
        use_pin = bool(pin_memory and torch.cuda.is_available())
        self.pinned = use_pin
        self.host_pool = torch.empty(
            (self.capacity, self.page_nbytes),
            dtype=torch.uint8,
            device="cpu",
            pin_memory=use_pin,
        )

        # pop() 从尾部取 -> 先分配 0,1,2,...；归还时 append 回尾部
        self.host_slot_free: list[int] = list(range(self.capacity - 1, -1, -1))
        self._entries: OrderedDict[bytes, L2Entry] = OrderedDict()
        self._clock = 0
        self.stats_ = {"hits": 0, "misses": 0, "puts": 0, "evictions": 0}

    def _num_parts(self) -> int:
        return len(self.part_nbytes)

    def _check_parts(self, parts: _Parts) -> None:
        if len(parts) != self._num_parts():
            raise ValueError(
                f"page_view_fn 返回 {len(parts)} 个 part，探测时是 "
                f"{self._num_parts()} 个；页视图必须形状固定"
            )
        for j, p in enumerate(parts):
            nb = int(p.numel() * p.element_size())
            if nb != self.part_nbytes[j]:
                raise ValueError(
                    f"part[{j}] 字节数 {nb} != 探测值 {self.part_nbytes[j]}"
                )
            if p.dtype != self.part_dtypes[j]:
                raise ValueError(
                    f"part[{j}] dtype {p.dtype} != 探测值 {self.part_dtypes[j]}"
                )

    def _tick(self) -> int:
        self._clock += 1
        return self._clock

    def _touch(self, key: bytes) -> L2Entry | None:
        e = self._entries.get(key)
        if e is None:
            return None
        self._entries.move_to_end(key)
        e.last_access = self._tick()
        return e

    def _evict_lru(self, n: int) -> None:
        for _ in range(min(n, len(self._entries))):
            _, e = self._entries.popitem(last=False)
            self.host_slot_free.append(e.host_slot)
            self.stats_["evictions"] += 1

    def _ensure_capacity(self, keys: Sequence[bytes]) -> None:
        new_keys = sum(1 for k in keys if k not in self._entries)
        if new_keys > self.capacity:
            raise RuntimeError(
                f"单批需要 {new_keys} 个新L2槽，但 capacity={self.capacity}；"
                "调大 l2_host_ratio 或分批 backup"
            )
        deficit = new_keys - len(self.host_slot_free)
        if deficit > 0:
            self._evict_lru(deficit)

    def _slot_for_put(self, key: bytes, n_tokens: int) -> int:
        e = self._entries.get(key)
        if e is not None:                       # 同 key 原地覆盖，不新分配
            self._entries.move_to_end(key)
            e.n_tokens = n_tokens
            e.dirty = False
            e.last_access = self._tick()
            return e.host_slot
        slot = self.host_slot_free.pop()
        self._entries[key] = L2Entry(
            page_hash=key, host_slot=slot, n_tokens=n_tokens,
            page_size=self.page_size, last_access=self._tick(), dirty=False,
        )
        return slot

    # -----------------基础操作-------------------------------------- 
    def exists(self, keys: Sequence[bytes]) -> list[bool]:
        # 纯查询：不动 LRU、不计数（命中数由 get/load_back_to_gpu 统计）
        return [bytes(k) in self._entries for k in keys]

    def get(self, keys: Sequence[bytes]) -> list[bytes | None]:
        out: list[bytes | None] = []
        for k in keys:
            key = bytes(k)
            e = self._touch(key)
            if e is None:
                self.stats_["misses"] += 1
                out.append(None)
            else:
                self.stats_["hits"] += 1
                out.append(self.host_pool[e.host_slot].numpy().tobytes())
        return out

    def put(self, keys: Sequence[bytes], values: Sequence[bytes]) -> None:
        keys = [bytes(k) for k in keys]
        values_b = [bytes(v) for v in values]
        if len(keys) != len(values_b):
            raise ValueError("put: keys/values 长度不一致")
        self._ensure_capacity(keys)
        for key, val in zip(keys, values_b, strict=True):
            if len(val) != self.page_nbytes:
                raise ValueError(
                    f"put: 单页字节数 {len(val)} != page_nbytes={self.page_nbytes}"
                )
            slot = self._slot_for_put(key, self.page_size)
            src = torch.frombuffer(bytearray(val), dtype=torch.uint8)
            self.host_pool[slot].copy_(src)
        self.stats_["puts"] += len(keys)

    def evict(self, keys: Sequence[bytes]) -> None:
        for k in keys:
            e = self._entries.pop(bytes(k), None)
            if e is not None:
                self.host_slot_free.append(e.host_slot)
                self.stats_["evictions"] += 1

    def stats(self) -> dict:
        return {
            **self.stats_,
            "used": len(self._entries),
            "capacity": self.capacity,
            "free_host_slots": len(self.host_slot_free),
            "num_pages_l1": self.num_pages,
            "page_size": self.page_size,
            "page_nbytes": self.page_nbytes,
            "part_count": self._num_parts(),
            "pinned": self.pinned,
        }

    def clear(self) -> None:
        self._entries.clear()
        self.host_slot_free = list(range(self.capacity - 1, -1, -1))
        self.stats_ = {"hits": 0, "misses": 0, "puts": 0, "evictions": 0}

    def gpu_page_view(self, kv_buffer: Any, phys_slot: int) -> _Parts:
        phys_slot = int(phys_slot)
        if phys_slot % self.page_size != 0:
            raise ValueError(
                f"phys_slot={phys_slot} 不是 page_size={self.page_size} 的整数倍"
            )
        page_idx = phys_slot // self.page_size
        if not (0 <= page_idx < self.num_pages):
            raise IndexError(f"page_idx={page_idx} 越界，num_pages={self.num_pages}")
        return _normalize_parts(self.page_view_fn(kv_buffer, page_idx))

    def gpu_page_views_from_indices(
        self, kv_buffer: Any, indices: torch.Tensor
    ) -> list[_Parts]:
        t = indices.detach()
        if hasattr(t, "is_cuda") and bool(getattr(t, "is_cuda", False)):
            t = t.to("cpu")
        elif hasattr(t, "device") and str(getattr(t, "device", "cpu")) != "cpu":
            t = t.to("cpu")
        slots = t.tolist()
        if isinstance(slots, int):
            slots = [slots]
        page_starts = [int(s) for s in slots[:: self.page_size]]
        return [self.gpu_page_view(kv_buffer, s) for s in page_starts]

    # -----------------把被驱逐出去的radix节点，转换成keys、views，用于后续卸载到l2/l3----------------------
    def keys_and_views_from_radix_nodes(
        self,
        kv_buffer: Any,
        nodes,
        *,
        page_size: int | None = None,
    ) -> tuple[list[bytes], list[_Parts]]:
        '''keys:分布式存储的寻址键,views:内存视图'''
        P = int(page_size or self.page_size)
        if P != self.page_size:
            raise ValueError(f"后端 page_size={self.page_size} 与传入 {P} 不一致")

        def _cpu_list(t):
            x = t.detach()
            if hasattr(x, "is_cuda") and bool(getattr(x, "is_cuda", False)):
                x = x.to("cpu")
            elif hasattr(x, "device") and str(getattr(x, "device", "cpu")) != "cpu":
                x = x.to("cpu")
            v = x.tolist()
            return [v] if isinstance(v, (int, float)) else list(v)

        keys: list[bytes] = []
        views: list[_Parts] = []
        # for node in nodes:
        #     key_ids = _cpu_list(node._key)
        #     val_ids = _cpu_list(node.value)
        #     if len(key_ids) != len(val_ids):
        #         raise AssertionError("RadixTreeNode._key 与 .value 长度不一致")
        #     if len(key_ids) % P != 0:
        #         raise AssertionError(
        #             f"节点长度 {len(key_ids)} 不是 P={P} 的倍数"
        #         )
        #     for p in range(0, len(key_ids), P):
        #         keys.append(page_hash(key_ids[p : p + P], P))
        #         views.append(self.gpu_page_view(kv_buffer, int(val_ids[p])))
        for node in nodes:
            full = _node_full_ids(node, _cpu_list)
            val_ids = _cpu_list(node.value)
            start_p = len(full) // P - len(val_ids) // P
            for p, key in chain_page_hashes(full, P):
                if p < start_p:
                    continue
                keys.append(key)
                views.append(self.gpu_page_view(kv_buffer, int(val_ids[(p - start_p) * P])))
        
        if len(keys) != len(views):
            raise AssertionError("keys/views 长度不一致")
        return keys, views

    # -----------------写入：L1->L2---------------------------------------------------
    def backup_from_gpu(
        self,
        keys: Sequence[bytes],
        gpu_views: Sequence[Any],
        *,
        non_blocking: bool = False,
    ) -> list[int]:
        """D2H"""
        keys = [bytes(k) for k in keys]
        views = [_normalize_parts(v) for v in gpu_views]
        if len(keys) != len(views):
            raise ValueError("backup_from_gpu: keys/gpu_views 长度不一致")
        for parts in views:
            self._check_parts(parts)
        self._ensure_capacity(keys)

        slots: list[int] = []
        for key, parts in zip(keys, views, strict=True):
            slot = self._slot_for_put(key, self.page_size)
            for j, part in enumerate(parts):
                off, nb = self.part_offsets[j], self.part_nbytes[j]
                dst = self.host_pool[slot][off : off + nb]     # uint8 视图
                src = part.contiguous().reshape(-1).view(torch.uint8)
                if src.numel() != nb:
                    raise ValueError(f"part[{j}] 展平字节数不符: {src.numel()} vs {nb}")
                dst.copy_(src, non_blocking=non_blocking)
            slots.append(slot)
        self.stats_["puts"] += len(keys)
        logger.warning("[OFFLOAD][D2H] 显存到内存多少页=%d 多少字节=%d 累计备份=%d",
             len(keys), len(keys) * self.page_nbytes, self.stats_["puts"])
        return slots

    # -----------------写回：L2->L1---------------------------------------------------
    def load_back_to_gpu(
        self,
        keys: Sequence[bytes],
        gpu_views: Sequence[Any],
        *,
        non_blocking: bool = False,
    ) -> int:
        """H2D"""
        keys = [bytes(k) for k in keys]
        views = [_normalize_parts(v) for v in gpu_views]
        if len(keys) != len(views):
            raise ValueError("load_back_to_gpu: keys/gpu_views 长度不一致")
        missing = [k for k in keys if k not in self._entries]
        if missing:
            self.stats_["misses"] += len(missing)
            return 0
        for parts in views:
            self._check_parts(parts)

        for key, parts in zip(keys, views, strict=True):
            e = self._touch(key)
            assert e is not None and not e.dirty
            for j, part in enumerate(parts):
                off, nb = self.part_offsets[j], self.part_nbytes[j]
                src_u8 = self.host_pool[e.host_slot][off : off + nb]
                src = src_u8.view(self.part_dtypes[j]).reshape(self.part_shapes[j])
                part.copy_(src, non_blocking=non_blocking)

        self.stats_["hits"] += len(keys)
        logger.warning("[OFFLOAD][H2D] keys=%d bytes=%d total_hits=%d",
             len(keys), len(keys) * self.page_nbytes, self.stats_["hits"])
        return len(keys)


def _num_layers_of(obj) -> int:
    n = getattr(obj, "num_layers", None)
    return int(n) if n is not None else 0
