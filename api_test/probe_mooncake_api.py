"""Mooncake Store 真实 API 语义探针。

不依赖 minisgl / torch / GPU，只连 master 做一次真实 put→get 往返。
必须在【跑 minisgl 的同一个 conda 环境】里执行：

python probe_mooncake_api.py

它会打印：
  ① dir(store) 里所有可用方法（判断方法名候选表对不对）
  ② 每个关键方法的内省签名
  ③ 不存在 key 的 is_exist / batch_exists / get 返回（★ 判断"假存在"）
  ④ put 的返回值，紧接着 get 的返回【类型 / 长度 / 前 16 字节】
  ⑤ 一个小对象 + 一个 2359296 字节大对象，看大 value 有没有被截断

把整段输出贴出来即可定稿 _PUT/_GET/_EXISTS/_BATCH_EXISTS 四张表。
"""
from __future__ import annotations

import argparse
import inspect
import os
import time


def _preload_cudart() -> None:
    """ 关键：mooncake/_store.so 链接了 cudaMemcpyBatchAsync（CUDA 12.8+ 才有）。

    直接 `import mooncake.store` 时，动态链接器会去找【系统】的
    libcudart.so.12；若它是 12.1~12.6 就报 undefined symbol。
    minisgl 能正常起，是因为它先 import torch，torch 自带的
    nvidia/cuda_runtime/lib/libcudart.so.12（新版）已以 RTLD_GLOBAL 载入，
    同一进程里 mooncake 复用它即可解析符号。探针必须复现这个顺序。
    """
    try:
        import torch  # noqa: F401
        print(f"[preload] torch {torch.__version__} / CUDA {torch.version.cuda} "
              "已载入自带 libcudart.so.12 ✅")
        return
    except Exception as e:
        print(f"[preload] import torch 失败（{type(e).__name__}: {e}），改走 ctypes")

    import ctypes
    import glob
    import sys
    cands: list[str] = []
    for base in sys.path:
        cands += glob.glob(os.path.join(base, "nvidia", "cuda_runtime", "lib",
                                        "libcudart.so.12*"))
    cands += glob.glob("/usr/local/cuda*/lib64/libcudart.so.12*")
    for p in dict.fromkeys(cands):
        try:
            ctypes.CDLL(p, mode=ctypes.RTLD_GLOBAL)
            print(f"[preload] ctypes 已加载 {p} ✅")
            return
        except OSError as ex:
            print(f"[preload] 跳过 {p}: {ex}")
    raise RuntimeError(
        "找不到含 cudaMemcpyBatchAsync 的 libcudart.so.12。"
        "检查 LD_LIBRARY_PATH，或改装 mooncake-transfer-engine-non-cuda"
    )


ap = argparse.ArgumentParser()
ap.add_argument("--page-bytes", type=int, default=2359296,
                help="模拟真实一页 KV 的字节数，默认与 P=16 一致")
ap.add_argument("--master", default=os.environ.get("MOONCAKE_MASTER", "127.0.0.1:50051"))
ap.add_argument("--host", default=os.environ.get("MOONCAKE_LOCAL_HOSTNAME", "127.0.0.1"))
args = ap.parse_args()


def brief(v, limit=120):
    r = repr(v)
    return r if len(r) <= limit else r[:limit] + f"... <共 {len(r)} 字符>"


def main() -> int:
    _preload_cudart()
    from mooncake.store import MooncakeDistributedStore

    s = MooncakeDistributedStore()
    a = (args.host, "P2PHANDSHAKE", 512 << 20, 128 << 20, "tcp", "", args.master)
    try:
        rc = s.setup(*a)
        print("setup(7 位置参数) ->", repr(rc))
    except Exception as e:
        try:
            rc = s.setup(
                local_hostname=args.host, metadata_server="P2PHANDSHAKE",
                global_segment_size=512 << 20, local_buffer_size=128 << 20,
                protocol="tcp", device_name="", master_server_address=args.master,
            )
            print("setup(kwarg) ->", repr(rc))
        except Exception as e2:
            print("setup 全失败:", type(e).__name__, e, "|", type(e2).__name__, e2)
            return 1

    print()
    print("=" * 72)
    print("① 可用方法（不看私有）")
    print("=" * 72)
    try:
        import ctypes.util
        print("  find_library('cudart') ->", ctypes.util.find_library("cudart"))
        print("  LD_LIBRARY_PATH        ->", os.environ.get("LD_LIBRARY_PATH", "<未设置>"))
    except Exception:
        pass
    methods = [m for m in dir(s) if not m.startswith("_") and callable(getattr(s, m, None))]
    print(methods)

    print()
    print("=" * 72)
    print("② 关键方法签名")
    print("=" * 72)
    for n in ("put", "get", "is_exist", "is_exists", "exists", "batch_exists",
              "batch_get_into", "batch_put_from", "remove", "close"):
        fn = getattr(s, n, None)
        if fn is None:
            print(f"  {n:18s} -> <不存在>")
            continue
        try:
            sig = str(inspect.signature(fn))
        except Exception as e:
            sig = f"<无法内省 {type(e).__name__}>"
        doc = (getattr(fn, "__doc__", None) or "").strip().splitlines()
        print(f"  {n:18s} -> {sig}  doc={doc[0][:90] if doc else ''}")

    stem = f"minisgl/probe/{os.getpid()}/{int(time.time())}"
    k_small, k_big, k_missing = stem + "/small", stem + "/big", stem + "/missing"
    v_small = b"hello mooncake"
    v_big = bytes((i % 251 for i in range(args.page_bytes)))

    def call(name, *a_):
        fn = getattr(s, name, None)
        if fn is None:
            return f"<方法 {name} 不存在>"
        try:
            r = fn(*a_)
            if isinstance(r, (bytes, bytearray, memoryview)):
                return f"type={type(r).__name__} len={len(r)} head={bytes(r)[:16].hex()!r}"
            return f"type={type(r).__name__} value={brief(r)}"
        except Exception as e:
            return f"EXC {type(e).__name__}: {e}"

    print()
    print("=" * 72)
    print("③ ★ 不存在的 key：is_exist / batch_exists / get 返回什么")
    print("=" * 72)
    for n in ("is_exist", "is_exists", "exists", "batch_exists", "get"):
        arg = [k_missing] if n == "batch_exists" else k_missing
        print(f"  {n:16s}(missing) -> {call(n, *([arg] if isinstance(arg, list) else [arg]))}")

    print()
    print("=" * 72)
    print("④ put → get 往返（小对象）")
    print("=" * 72)
    for n in ("put", "batch_put_from"):
        a_ = ([k_small], [v_small]) if n == "batch_put_from" else (k_small, v_small)
        print(f"  {n:16s} -> {call(n, *a_)}")
    for n in ("is_exist", "batch_exists", "get"):
        arg = [k_small] if n == "batch_exists" else k_small
        print(f"  {n:16s}(k_small) -> {call(n, *([arg] if isinstance(arg, list) else [arg]))}")

    print()
    print("=" * 72)
    print(f"⑤ put → get 往返（大对象 {args.page_bytes} 字节，看有没有被截断）")
    print("=" * 72)
    for n in ("put", "batch_put_from"):
        a_ = ([k_big], [v_big]) if n == "batch_put_from" else (k_big, v_big)
        print(f"  {n:16s} -> {call(n, *a_)}")
    for n in ("is_exist", "batch_exists", "get"):
        arg = [k_big] if n == "batch_exists" else k_big
        print(f"  {n:16s}(k_big) -> {call(n, *([arg] if isinstance(arg, list) else [arg]))}")

    print()
    print("=" * 72)
    print("⑥ 混合 batch_exists([存在, 不存在]) —— 是否返回「从头连续存在数」")
    print("=" * 72)
    print("  ", call("batch_exists", [k_small, k_missing]))
    print("  ", call("batch_exists", [k_missing, k_small]))
    print("  ", call("batch_exists", [k_small, k_big]))

    print()
    print("=" * 72)
    print("判读")
    print("=" * 72)
    print("  · get 返回的 len 必须等于 page_bytes；不是 -> _GET 候选表或 put 参数不对")
    print("  · is_exist(missing) 若返回一个被当成「真」的值 -> exists_prefix 假存在的根因")
    print("  · put 返回非 0/False 且 get 取不回 -> 对象根本没写进去（看 ④）")
    print("  · 大对象 len < page_bytes -> binding 对 value 长度做了限制/编码")
    try:
        s.close()
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
