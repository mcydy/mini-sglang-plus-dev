from __future__ import annotations

import hashlib
import struct
from typing import Iterator, Sequence

_NAMESPACE = b"mini-sglang/l2/v1"

# ---------------------------------------------------------------------------
# vLLM的哈希匹配：
#    vLLM的Automatic Prefix Caching（APC）采用"扁平的链式哈希"方案。逻辑是：当前块的哈希 = 父块哈希 + 本块token序列。
# SGLang的基数树匹配：
#    SGLang的RadixTree：擅长在单机内存中动态维护节点分裂，自动寻找最长公共前缀。
# 本方案说明：
#    基数树是一棵保存在单机内存里的指针树，很难直接跨机寻址。而链式哈希算出的32字节Key，适合做分布式存储的键值对。
# ---------------------------------------------------------------------------
def chain_page_hashes(token_ids, page_size: int):
    """前缀链式哈希:
        相同 token 页出现在不同绝对位置/不同前缀时key必然不同
    比如： 
        输入：
            chain_page_hashes([10, 20, 30, 40, 50, 60, 70, 80], page_size=4)
        输出：
            第 0 页 Key: 8f14de2a... (基于 namespace + [10,20,30,40] 计算)
            第 1 页 Key: a1b2c3d4... (基于 第0页的Key + [50,60,70,80] 计算)
        作用：
            如果使用普通的哈希（只算当前页），[10, 20, 30, 40] 算出来的 Key 是一样的，系统就会错误地把请求 A 的 KV Cache 复用给请求 B，导致模型输出完全错乱。
            请求 A：[1, 2, 3, 4] + [10, 20, 30, 40]
            请求 B：[5, 6, 7, 8] + [10, 20, 30, 40]
    """
    P = int(page_size)
    ids = _as_int_list(token_ids)
    prev = _NAMESPACE + b"\x01" + struct.pack("<I", P)   # 版本化，与旧 v1 key 区分
    for p in range(len(ids) // P):
        prev = hashlib.sha256(prev + struct.pack(f"<{P}q", *ids[p * P : (p + 1) * P])).digest()
        yield p, prev

def iter_page_hashes(
    token_ids,
    page_size: int,
    *,
    start_pos: int = 0,
    max_pages: int | None = None,
) -> Iterator[tuple[int, bytes]]:
    """独立页哈希:
        按 KV Cache 的Page粒度，对token序列做页对齐、切分、逐页计算 page_hash
        从页对齐的start_pos起，逐页产出 (逻辑页号, key)，尾部不足一页即停。
    """
    page_size = int(page_size)
    if start_pos % page_size != 0:
        raise ValueError(
            f"start_pos={start_pos} 未按 page_size={page_size} 对齐；"
        )

    ids = _as_int_list(token_ids)     #  一次搬回，避免每页一次 GPU->CPU
    total_pages = len(ids) // page_size
    first = start_pos // page_size
    last = total_pages if max_pages is None else min(total_pages, first + int(max_pages))
    for p in range(first, last):
        yield p, page_hash(ids[p * page_size : (p + 1) * page_size], page_size)

def page_hash(
    token_ids,
    page_size: int,
    *,
    namespace: bytes = _NAMESPACE,
) -> bytes:
    """普通哈希：
        一整页 token ids -> 32 字节内容寻址 key。
        入参可以是 list/tuple/torch.Tensor（CPU 或 GPU），GPU 会自动一次搬回。
        末尾不足一整页的尾部不进 L2，不调本函数。
    """
    page_size = int(page_size)
    ids = _as_int_list(token_ids)
    if len(ids) != page_size:
        raise ValueError(
            f"page_hash 需要恰好 {page_size} 个 token，实得 {len(ids)}；"
            "不足一整页的尾部不要调用本函数"
        )
    header = namespace + b"\x00" + struct.pack("<I", page_size) # 版本 0、把page_size打包成4字节二进制
    payload = struct.pack(f"<{page_size}q", *ids)               # token id 连续序列化后的原始字节
    return hashlib.sha256(header + payload).digest()

def _as_int_list(token_ids) -> list[int]:
    """把入参统一成 Python int list"""
    if hasattr(token_ids, "detach") and hasattr(token_ids, "tolist"): # 判断是不是PyTorch tensor
        t = token_ids.detach()
        if hasattr(t, "is_cuda") and bool(getattr(t, "is_cuda", False)):
            t = t.to("cpu")
        elif hasattr(t, "device") and str(getattr(t, "device", "cpu")) != "cpu":
            t = t.to("cpu")
        vals = t.tolist()
        if isinstance(vals, (int, float)): # 0 维标量
            vals = [vals]
        return [int(x) for x in vals]
    return [int(x) for x in token_ids]

def page_key_hex(key: bytes, n: int = 12) -> str:
    """日志里打短hash用，不把 32 字节全打出来。"""
    return bytes(key)[:n].hex()


