#!/usr/bin/env python3
"""查看 Mooncake L3 里存了哪些数据

默认只走 master 的 HTTP 管理接口，全部标准库，不 import mooncake / torch：
  python inspect_l3.py                      # 列全部 key + 分组统计
  python inspect_l3.py --prefix mc/        # 只看我们的 chain-hash key
  python inspect_l3.py --detail <KEY>      # 看某个 key 的副本描述符
  python inspect_l3.py --peek 5            # 额外看前 5 个对象的真实字节指纹

端口说明：不同版本把 HTTP 管理接口挂在 8080（--http_metadata_server_port）
或 9003（--metrics_port）上，脚本会自动探测，两个都不通会明确提示怎么重启 master。
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter


def _get(base: str, path: str, timeout: float = 3.0) -> str:
    url = base + path
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"HTTP {e.code} @ {url}") from e
    except urllib.error.URLError as e:
        raise RuntimeError(f"连不上 {url}: {e.reason}") from e


def _probe_base(hosts: list[str], ports: list[int]) -> str:
    tried = []
    for h in hosts:
        for p in ports:
            base = f"http://{h}:{p}"
            try:
                _get(base, "/get_all_keys", timeout=1.5)
                return base
            except Exception as e:
                tried.append(f"{base} -> {type(e).__name__}")
    raise RuntimeError(
        "master 的 HTTP 管理接口一个都没通（试过：\n  " + "\n  ".join(tried) + "\n）。\n"
        "★ 重启 master 时带上：\n"
        "  mooncake_master --enable_http_metadata_server=true \\\n"
        "    --http_metadata_server_host=127.0.0.1 --http_metadata_server_port=8080 \\\n"
        "    --metrics_port=9003 --rpc_port=50051\n"
        "注意 MOONCAKE_MASTER=127.0.0.1:50051 是 RPC 端口，不是 HTTP 端口，别 curl 50051。"
    )


def _key_prefix(key: str) -> str:
    """mc/<tag>/r0-1/p16/<64hex> -> mc/<tag>/r0-1/p16/"""
    parts = key.split("/")
    return "/".join(parts[:-1]) + "/" if len(parts) >= 2 else key


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=None, help="master HTTP 主机（默认从 MOONCAKE_MASTER 推 + 127.0.0.1）")
    ap.add_argument("--port", type=int, nargs="*", default=None, help="候选端口，默认 [8080, 9003]")
    ap.add_argument("--prefix", default="mc/", help="只显示以此开头的 key；传空串显示全部")
    ap.add_argument("--limit", type=int, default=20, help="最多打印多少个 key")
    ap.add_argument("--detail", default=None, help="查询单个 key 的副本描述符")
    ap.add_argument("--peek", type=int, default=0, metavar="N",
                    help="额外读前 N 个对象的 size + 前 16 字节 hex（需要 mooncake 客户端）")
    args = ap.parse_args()

    env_host = None
    for v in (os.environ.get("MOONCAKE_MASTER", ""),):
        if ":" in v:
            env_host = v.rsplit(":", 1)[0]
    hosts = [args.host] if args.host else [h for h in (env_host, "127.0.0.1", "localhost") if h]
    ports = args.port or [8080, 9003]

    base = _probe_base(hosts, ports)
    print(f"[OK] master HTTP = {base}\n")

    if args.detail:
        q = urllib.parse.quote(args.detail, safe="")
        txt = _get(base, f"/query_key?key={q}")
        print(f"── /query_key?key={args.detail} ──")
        try:
            print(json.dumps(json.loads(txt), ensure_ascii=False, indent=2))
        except Exception:
            print(txt)
        return 0

    raw = _get(base, "/get_all_keys")
    keys = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    shown = [k for k in keys if not args.prefix or k.startswith(args.prefix)]

    print(f"── 全部对象数 = {len(keys)}   本 namespace = {len(shown)} "
          f"(prefix={args.prefix!r}) ──")
    if not keys:
        print("  ⚠ 一个都没有。可能是：还没触发 evict / scheduler 重启后段被撤销 / "
              "master 重启过。内嵌 client 的 segment 随进程消失，必须趁服务活着看。")
        return 0

    groups = Counter(_key_prefix(k) for k in shown)
    print("\n── 按 namespace 分组（key 形如 mc/<tag>/r<rank>-<tp>/p<page>/<64hex>）──")
    for g, n in groups.most_common():
        est = n * 2359296 / (1 << 20)
        print(f"  {n:5d} 页  ~{est:8.1f} MiB   {g}")

    print(f"\n── 前 {min(args.limit, len(shown))} 个 key ──")
    for k in shown[:args.limit]:
        print("  " + k)
    if len(shown) > args.limit:
        print(f"  ... 还有 {len(shown) - args.limit} 个")

    # 副本描述符（一次批量，失败就跳过，不影响主输出）
    if shown:
        sample = shown[:min(8, len(shown))]
        try:
            q = urllib.parse.quote(",".join(sample), safe="")
            txt = _get(base, f"/batch_query_keys?keys={q}")
            print("\n── 副本描述符（前 8 个，含 size / 落在哪个 segment）──")
            try:
                print(json.dumps(json.loads(txt), ensure_ascii=False, indent=2)[:2000])
            except Exception:
                print(txt[:2000])
        except Exception as e:
            print(f"\n  （/batch_query_keys 不可用，跳过：{e}）")

    try:
        s = _get(base, "/metrics/summary", timeout=2.0)
        print("\n── /metrics/summary ──")
        print(s[:1500])
    except Exception:
        pass

    if args.peek > 0:
        _peek_bytes(shown[:args.peek])

    print("\n提示：/get_all_keys 只列【当前仍存在】的对象；"
          "累计写入 253 页但列表更少是正常的（segment 1gb 满后 L3 侧会驱逐）。")
    return 0


def _peek_bytes(keys: list[str]) -> None:
    """可选：建一个只读 dummy client，看对象真实大小与头 16 字节指纹。"""
    print(f"\n── peek 前 {len(keys)} 个对象（需要 mooncake 客户端）──")
    try:
        try:
            import torch  # noqa: F401  ★ 必须先载入新版 libcudart，否则 undefined symbol
        except Exception as e:
            raise RuntimeError(f"import torch 失败: {e}") from e
        from mooncake.store import MooncakeDistributedStore
    except Exception as e:
        print(f"  ✗ 跳过：{e}")
        return

    host = os.environ.get("MOONCAKE_LOCAL_HOSTNAME", "127.0.0.1")
    master = os.environ.get("MOONCAKE_MASTER", "127.0.0.1:50051")
    proto = os.environ.get("MOONCAKE_PROTOCOL", "tcp")
    dev = os.environ.get("MOONCAKE_DEVICE", "")
    s = MooncakeDistributedStore()
    try:
        # dummy client：不贡献 segment（0），只发 Get 请求
        rc = s.setup(host, "P2PHANDSHAKE", 0, 16 * 1024 * 1024,
                     proto, dev, master)
        if isinstance(rc, int) and rc != 0:
            print(f"  ✗ setup 返回 {rc}，跳过"); return
        for k in keys:
            try:
                b = s.get(k)
                if not b:
                    print(f"  {k[:28]}…  <空/不存在>")
                else:
                    print(f"  {k[:28]}…  len={len(b)}  head={bytes(b[:16]).hex()}")
            except Exception as e:
                print(f"  {k[:28]}…  get 异常 {type(e).__name__}: {e}")
        try:
            s.close()
        except Exception:
            pass
    except Exception as e:
        print(f"  ✗ setup 失败：{type(e).__name__}: {e}")
        print("    （P2PHANDSHAKE 下第二个 client 可能与内嵌 client 冲突；"
              "此时改用 --detail 看副本描述符即可）")


if __name__ == "__main__":
    sys.exit(main())
