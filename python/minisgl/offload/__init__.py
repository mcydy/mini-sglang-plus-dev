from __future__ import annotations
from typing import Any
import torch

from .base import L2Entry, OffloadBackend
from .localhost_l2 import (
    LocalHostBackend,
    make_kvcache_pool_page_view,
)
from .page_hash import (
    iter_page_hashes,
    chain_page_hashes,
    page_hash,
)

__all__ = [
    "OffloadBackend",
    "L2Entry",
    "LocalHostBackend",
    "make_kvcache_pool_page_view",
    "page_hash",
    "iter_page_hashes",
    "chain_page_hashes",
    "create_offload_backend",
]


def create_offload_backend(
    cfg: Any,
    *,
    kv_buffer: Any,
    page_size: int,
) -> OffloadBackend | None:
    """按配置创建后端。cfg字段tscheduler中配置开关"""
    if not bool(getattr(cfg, "enable_l2_offload", False)):
        return None

    kind = str(getattr(cfg, "l2_backend", "local_host")).lower()
    if kind in ("local_host", "dram"):
        return LocalHostBackend(
            kv_buffer=kv_buffer,
            page_size=page_size,
            host_ratio=float(getattr(cfg, "l2_host_ratio", 2.0)),
            num_pages=getattr(cfg, "l2_num_pages", None),
            page_view_fn=getattr(cfg, "l2_page_view_fn", None),
        )

    raise ValueError(f"未知 l2_backend={kind!r}")
