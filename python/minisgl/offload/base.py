from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import IntEnum
from typing import Sequence

@dataclass
class L2Entry:
    """L2 侧的一条索引记录"""
    page_hash: bytes              # 页的唯一标识
    host_slot: int                # OffloadBackend 内部的槽位号（LocalHostBackend 里是host_pool 的第几行；MooncakeBackend 里退化为0 / 不用）。
    n_tokens: int                 # 页包含的token数量
    page_size: int                # 页占用的内存大小
    last_access: int = 0          # 上一次访问的时间戳
    dirty: bool = False           # 正常write_back下恒False。True是L2副本已过期，禁止load_back。
    tree_key: tuple | None = None # 可选：仅用于自检【L2 hash 与 RadixTree children key 切法一致】，不参与寻址。

    @property
    def key(self) -> bytes:
        return self.page_hash


class OffloadBackend(ABC):
    """L2 接口:
        对齐 HiCache 自定义存储后端的三方法接口（get/exists/set），多一个evict供本机LRU使用。
    注意：
        keys 必须是【整页 token 序列】的内容寻址 hash，不是 table_idx、不是绝对位置、不是物理slot。
        values 是单页KV的裸字节，长度必须 == page_nbytes
    """
    @abstractmethod
    def exists(self, keys: Sequence[bytes]) -> list[bool]:
        """纯查询：不更新 LRU、不计数。命中数统一由 get() / load_back_to_gpu() 统计，避免 exists + get 双计。"""

    @abstractmethod
    def get(self, keys: Sequence[bytes]) -> list[bytes | None]:
        """返回裸字节；miss 返回 None。会更新 LRU 与 hits/misses。"""

    @abstractmethod
    def put(self, keys: Sequence[bytes], values: Sequence[bytes]) -> None:
        """写入/覆盖。同 key 已存在时原地覆盖，不新分配 host_slot。"""

    @abstractmethod
    def evict(self, keys: Sequence[bytes]) -> None:
        """显式删除指定 key，归还 host_slot。"""

    def stats(self) -> dict:
        return {}

    def clear(self) -> None:
        """清空后端（测试 / 重启用）。子类必须覆盖。"""
        raise NotImplementedError
