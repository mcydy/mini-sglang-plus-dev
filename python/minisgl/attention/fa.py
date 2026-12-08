from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Tuple

import torch
from minisgl.core import Batch, get_global_ctx
from minisgl.utils import is_sm100_supported

from .base import BaseAttnBackend, BaseAttnMetadata
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


@dataclass
class FACaptureData(BaseCaptureData):
    """FlashAttention 的 CUDA Graph 捕获数据（复用基类的缓冲）。"""

    pass


@dataclass
class FAMetadata(BaseAttnMetadata):
    """FlashAttention 注意力元数据。

    - cu_seqlens_k / cu_seqlens_q：K/Q 序列的累积长度（flash_attn 的 varlen 接口需要）
    - cache_seqlens：每个序列在缓存中的总长度
    - max_seqlen_k / max_seqlen_q：K/Q 的最大序列长度
    - page_table：分页 KV 缓存的页表（每行是一个序列的页号序列）
    """

    cu_seqlens_k: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cache_seqlens: torch.Tensor
    max_seqlen_k: int
    max_seqlen_q: int

    page_table: torch.Tensor

    def get_last_indices(self, bs: int) -> torch.Tensor:
        """返回每个序列最后一个 token 的位置（cu_seqlens_q 相邻差 1 即最后位置）。"""
        return self.cu_seqlens_q[1 : 1 + bs] - 1


class FlashAttentionBackend(BaseAttnBackend):
    """基于 sgl_kernel（分页 KV 缓存版 flash_attn）的注意力后端。

    依赖 `sgl_kernel.flash_attn.flash_attn_with_kvcache`，支持分页 KV 缓存
    与 CUDA Graph 捕获/回放。
    """

    def __init__(self, config: ModelConfig):
        ctx = get_global_ctx()
        self.config = config
        self.kvcache = ctx.kv_cache  # 物理 KV 缓存池
        self.page_size = ctx.page_size
        self.capture: FACaptureData | None = None  # CUDA Graph 捕获缓冲
        self.max_graph_bs = 0
        self.capture_bs: List[int] = []  # 捕获的 batch 大小列表
        self.scale = config.head_dim**-0.5  # softmax 缩放因子
        # 根据 GPU 架构选择 flash_attn 版本（SM100 用 v4，否则 v3）
        self.version = 4 if is_sm100_supported() else 3

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        metadata = batch.attn_metadata
        assert isinstance(metadata, FAMetadata)
        # 先把本层新算出的 k/v 写入分页缓存
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        # 调用 sgl_kernel 的分页 flash_attn
        return _fa_sgl_impl(
            q=q,
            k_cache=self.kvcache.k_cache(layer_id),
            v_cache=self.kvcache.v_cache(layer_id),
            page_table=metadata.page_table,
            cache_seqlens=metadata.cache_seqlens,
            cu_seqlens_q=metadata.cu_seqlens_q,
            cu_seqlens_k=metadata.cu_seqlens_k,
            max_seqlen_q=metadata.max_seqlen_q,
            softmax_scale=self.scale,
            version=self.version,
        )
    
    def prepare_metadata(self, batch: Batch, spec_info: dict | None = None) -> None:
        """根据 batch 中的请求信息生成 FAMetadata。

        spec 新增 spec_info： 
            仅VERIFY传入，None走原路径。
            {uid: {"extend_len": K+1, "device_len": L+K, "cached_len": L-1}}
            让FA把本req当成 部分缓存命中的增量 prefill ：
            K+1个query对齐到KV末尾，causal=True 保证位置 i 只看 ≤ i。
            不改 Req.extend_len，不改 batch.is_prefill。
        """
        reqs = batch.padded_reqs

        padded_size = len(reqs)
        if spec_info is None:
            seqlens_q   = [req.extend_len for req in reqs]   # 本次新计算的 token 数
            seqlens_k   = [req.device_len for req in reqs]   # 缓存中的总长度
            cached_lens = [req.cached_len for req in reqs]   # 命中的前缀长度
        else:
            # spec 新增
            seqlens_q   = [int(spec_info[req.uid]["extend_len"]) for req in reqs]
            seqlens_k   = [int(spec_info[req.uid]["device_len"]) for req in reqs]
            cached_lens = [int(spec_info[req.uid]["cached_len"]) for req in reqs]

        max_seqlen_k = max(seqlens_k)
        max_seqlen_q = max(seqlens_q)
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}

        device = self.kvcache.device
        cache_seqlens = torch.tensor(seqlens_k, **CPU_KWARGS)
        cache_seqlens = cache_seqlens.to(device, non_blocking=True)
        cu_seqlens_k = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0)
        cu_seqlens_k = cu_seqlens_k.to(device, non_blocking=True)

        if spec_info is not None:
            # spec 新增： VERIFY强制走extend-prefill，不依赖 all(cached_lens==0)
            cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)
            cu_seqlens_q = cu_seqlens_q.to(device, non_blocking=True)
        elif max_seqlen_q == 1:
            # decode 阶段：每个序列只算 1 个 token，cu_seqlens_q 就是 [0,1,2,...,bs]
            cu_seqlens_q = torch.arange(0, padded_size + 1, device=device, dtype=torch.int32)
        elif all(l == 0 for l in cached_lens):
            # 纯 prefill 且无缓存命中：Q 与 K 长度一致
            cu_seqlens_q = cu_seqlens_k
        else:
            # normal extend prefill, with partial cache hit
            # 部分缓存命中的 extend prefill：Q 只包含新计算的 token
            cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)
            cu_seqlens_q = cu_seqlens_q.to(self.kvcache.device, non_blocking=True)

        #   max_seqlen_k 现在是 L+K，
        #   切片自动把 allocate_spec_pages 写入的 [L, L+K) 页带进 new_page_table
        page_table = get_global_ctx().page_table
        # NOTE: 全局页表按 page_size=1 组织，这里需要按实际页大小切片
        new_page_table = torch.stack(
            [page_table[req.table_idx, : max_seqlen_k : self.page_size] for req in reqs]
        )
        if self.page_size > 1:
            # 页号除以页大小，得到真正的物理页号
            new_page_table.div_(self.page_size, rounding_mode="floor")
        batch.attn_metadata = FAMetadata(
            cu_seqlens_k=cu_seqlens_k,
            cu_seqlens_q=cu_seqlens_q,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=max_seqlen_k,
            max_seqlen_q=max_seqlen_q,
            page_table=new_page_table,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        """初始化 CUDA Graph 捕获缓冲（按最大 batch 大小分配）。"""
        assert self.capture is None, "Capture already initialized."
        max_bs = max(bs_list)
        capture = FACaptureData.create(max_bs, max_seq_len // self.page_size, self.kvcache.device)
        self.max_graph_bs = max_bs
        self.capture = capture
        self.capture_bs = sorted(bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        """捕获前：用捕获缓冲构造元数据（decode 专用，max_seqlen_q=1）。"""
        assert (bs := batch.size) in self.capture_bs and self.capture
        capture = self.capture
        metadata = FAMetadata(
            cu_seqlens_k=capture.cu_seqlens_k[: bs + 1],
            cu_seqlens_q=capture.cu_seqlens_q[: bs + 1],
            cache_seqlens=capture.seq_lens[:bs],
            max_seqlen_k=capture.page_table.size(1) * self.page_size,
            max_seqlen_q=1,  # decode only
            page_table=capture.page_table[:bs, :],
        )
        batch.attn_metadata = metadata

    def prepare_for_replay(self, batch: Batch) -> None:
        """回放前：把真实元数据拷贝到捕获缓冲（保持地址不变，Graph 才能复用）。"""
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, FAMetadata)
        assert self.capture is not None and bs in self.capture_bs
        # cu_seqlens_q is always [0, 1, 2, ..., bs] for decode (i.e. no-op)
        table_len = metadata.page_table.size(1)
        self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.cu_seqlens_k)
        self.capture.seq_lens[:bs].copy_(metadata.cache_seqlens)
        self.capture.page_table[:bs, :table_len].copy_(metadata.page_table)


def _fa_sgl_impl(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    version: int,
    sm_margin: int = 0,
    window_size: Tuple[int, int] = (-1, -1),  # -1 means infinite context window
    softcap: float = 0.0,  # 0.0 means deactivated
    num_splits: int = 0,  # Can be tuned for speed
    pack_gqa: bool | None = None,  # Can be tuned for speed
    causal: bool = True,
) -> torch.Tensor:
    """封装 sgl_kernel 的分页 flash_attn 调用。"""
    try:
        from sgl_kernel.flash_attn import flash_attn_with_kvcache
    except ImportError as e:
        raise ImportError(
            "sgl_kernel.flash_attn is not found. Please install it with `pip install sgl-kernel`.\n"
            "If you're sure it's correctly installed, try `apt update && apt install libnuma1`."
        ) from e

    return flash_attn_with_kvcache(  # type: ignore
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k_new=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        softmax_scale=softmax_scale,
        sm_margin=sm_margin,
        window_size=window_size,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        causal=causal,
        ver=version,  # TODO: support FA4 on blackwell
    )
