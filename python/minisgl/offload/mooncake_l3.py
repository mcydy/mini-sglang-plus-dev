from __future__ import annotations

import hashlib
import importlib
import inspect
import logging
import os
import queue
import threading
import time
from collections import OrderedDict
from typing import Any, Sequence
from minisgl.utils import init_logger

_LOG = logging.getLogger("minisgl.offload")

logger = init_logger(__name__)

# ---------------------------------------------------------------------------
# binding 能力探测表（兼容mooncake历史版本）
# ---------------------------------------------------------------------------
_MODULES = ("mooncake.store", "mooncake.mooncake_store", "mooncake.distributed_store", "mooncake") # 要导入哪个模块
_CLASSES = ("MooncakeDistributedStore", "DistributedStore", "MooncakeStore") # 用哪个类来建连接
_PUT = ("put", "Put", "batch_put_from", "BatchPutFrom") # 写入一个对象
_GET = ("get", "Get", "batch_get_into", "BatchGetInto") # 读取一个对象
_EXISTS = ("is_exist", "is_exists", "exists", "Exists") # 判断是否存在一个对象
_BATCH_EXISTS = ("batch_exists", "batch_is_exist", "BatchExists") # 批量判断是否存在底盘个对象是否存在
_REMOVE = ("remove", "Remove", "delete") # 删除一个对象
_ALREADY = ("already_exists", "already exist", "object_already_exists", "duplicate") # 判断 写入失败是不是因为已存在"


def _ok(rc: Any) -> bool:
    if rc is None or isinstance(rc, (bytes, bytearray, memoryview)):
        return True
    if isinstance(rc, bool):
        return rc
    if isinstance(rc, int):
        return rc == 0
    if isinstance(rc, (list, tuple)):
        return all(_ok(x) for x in rc)
    return any(h in str(rc).lower() for h in _ALREADY)

def _bytes(v: Any) -> bytes | None:
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v)
    if isinstance(v, (list, tuple)) and v:
        if all(isinstance(x, (bytes, bytearray, memoryview)) for x in v):
            return bytes(v[0])                    # batch_get 返回 list[bytes]
        if len(v) == 2:
            a, b = v
            if isinstance(b, (bytes, bytearray, memoryview)) and _ok(a):
                return bytes(b)
            if isinstance(a, (bytes, bytearray, memoryview)) and _ok(b):
                return bytes(a)
    return None

def _try(obj: Any, names: Sequence[str], *a, **kw):
    for n in names:
        fn = getattr(obj, n, None)
        if not callable(fn):
            continue
        try:
            return n, fn(*a, **kw)
        except TypeError:
            continue
    return None, None

def _sz(v: int | str) -> int:
    if isinstance(v, int):
        return v
    s = str(v).strip().lower()
    for suf, m in (("gb", 1 << 30), ("g", 1 << 30), ("mb", 1 << 20), ("m", 1 << 20),
                   ("kb", 1 << 10), ("k", 1 << 10)):
        if s.endswith(suf):
            return int(float(s[:-len(suf)].strip()) * m)
    return int(float(s))


class MooncakeL3:
    """L3 的全部逻辑：L3不可用时安全退化到只用L2。"""
    def __init__(self, *, model_path: str, tp_rank: int, tp_size: int,
                 dtype: str, page_size: int, batch_size: int = 128) -> None:
        self.page_size = int(page_size)
        self.batch_size = max(1, int(batch_size))
        self.disabled = False
        self.stats_ = {"puts": 0, "gets": 0, "exists": 0, "written": 0, "failed": 0}
        self._err: str | None = None

        # key namespace：不带这些字段，不同模型/TP 实例会互读 KV
        raw = f"chain-v2|{os.path.basename(str(model_path).rstrip('/'))}|{tp_rank}|{tp_size}|{dtype}|{page_size}|page_first"
        tag = hashlib.sha256(raw.encode()).hexdigest()[:16]
        self.prefix = f"mc/{tag}/r{tp_rank}-{tp_size}/p{page_size}/"
        self.ns = {"model": model_path, "tp_rank": tp_rank, "tp_size": tp_size,
                   "dtype": dtype, "page_size": page_size, "tag": tag}

        self._q: queue.Queue = queue.Queue()
        self._pending: "OrderedDict[str, bytes]" = OrderedDict()
        self._lock = threading.Lock()
        self._inflight = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="l3-writeback", daemon=True)
        self._thread.start()

        try:
            self._connect()
        except Exception as e:                     # 起不来退化到l2
            self.disabled = True
            self._err = f"{type(e).__name__}: {e}"
            logger.warning("[OFFLOAD][L3] 连接失败，安全退化到 L2: %s", self._err)

    # ------------------------连接------------------------------------------
    def _connect(self) -> None:
        cls = None
        last = None
        for m in _MODULES:
            try:
                mod = importlib.import_module(m)
            except Exception as e:
                last = e
                continue
            for c in _CLASSES:
                cls = getattr(mod, c, None)
                if cls is not None:
                    self.cls = f"{m}.{c}"
                    break
            if cls is not None:
                break
        if cls is None:
            raise ImportError(f"未找到 Mooncake Store 客户端（{_MODULES}）：{last!r}")
        self.store = cls()

        setup = getattr(self.store, "setup", None)
        if not callable(setup):
            raise RuntimeError(f"{self.cls} 没有 setup()")
        sig = None
        try:
            sig = inspect.signature(setup)
            params = set(sig.parameters)
            # setup(self, **kwargs) 这类签名不要按名字过滤，否则参数会被清空
            has_var_kw = any(
                p.kind is inspect.Parameter.VAR_KEYWORD
                for p in sig.parameters.values()
            )
        except (TypeError, ValueError):
            params, has_var_kw = set(), False

        env = lambda k, d: os.environ.get(k) or d
        base = {
            "local_hostname": env("MOONCAKE_LOCAL_HOSTNAME", "localhost"),
            "metadata_server": env("MOONCAKE_TE_META_DATA_SERVER", "P2PHANDSHAKE"),
            "global_segment_size": _sz(env("MOONCAKE_GLOBAL_SEGMENT_SIZE", "4gb")),
            "local_buffer_size": _sz(env("MOONCAKE_LOCAL_BUFFER_SIZE", "512mb")),
            "protocol": env("MOONCAKE_PROTOCOL", "tcp"),
            "device_name": env("MOONCAKE_DEVICE", ""),
        }
        methods = [m for m in dir(self.store)
                   if not m.startswith("_") and callable(getattr(self.store, m, None))]
        attempts: list[str] = []
        setup_ok = False

        args = (
            base["local_hostname"],
            base["metadata_server"],
            base["global_segment_size"],
            base["local_buffer_size"],
            base["protocol"],
            base["device_name"],
            env("MOONCAKE_MASTER", "127.0.0.1:50051"),
        )
        try:
            rc = setup(*args)
            if rc is not None and not _ok(rc):
                raise RuntimeError(f"setup 返回 {rc!r}")
            self.setup_kw = "positional(7)"
            setup_ok = True
        except Exception as e:                
            attempts.append(f"positional(7): {type(e).__name__}: {e}")

        if not setup_ok:
            for mk in ("master_server_address", "master_server_addr", "master"):
                kw = {**base, mk: env("MOONCAKE_MASTER", "127.0.0.1:50051")}
                if has_var_kw:
                    pass                        # 原样传
                elif params:                    # 只留能对上的
                    kw = {k: v for k, v in kw.items() if k in params}
                else:                           # 只留核心参数
                    core = {"local_hostname", "metadata_server", "global_segment_size",
                            "local_buffer_size", "protocol", "device_name", mk}
                    kw = {k: v for k, v in kw.items() if k in core}
                try:
                    rc = setup(**kw)
                    if rc is not None and not _ok(rc):
                        raise RuntimeError(f"setup 返回 {rc!r}")
                    self.setup_kw = f"kwarg({mk}):{list(kw)}"
                    setup_ok = True
                    break
                except Exception as e:
                    attempts.append(f"kwarg({mk}): {type(e).__name__}: {e}")

        if not setup_ok:
            logger.warning(
                "[OFFLOAD][L3][CFG-FAIL] cls=%s signature=%s methods=%s args=%s attempts=%s",
                self.cls, str(sig) if sig is not None else "n/a", methods, args, attempts,
            )
            raise RuntimeError(
                f"setup() 的位置参数与 kwarg 两种方式都失败；"
                f"signature={sig}；methods={methods}；attempts={attempts}。"
            )

        logger.warning("[OFFLOAD][L3][CFG] 已接入 cls=%s master=%s proto=%s ns=%s "
                     "setup=%s signature=%s methods=%s",
                     self.cls, env("MOONCAKE_MASTER", "127.0.0.1:50051"),
                     env("MOONCAKE_PROTOCOL", "tcp"), self.ns, self.setup_kw,
                     str(sig) if sig is not None else "n/a", methods)

    # ---------------------基本操作--------------------------------------------- 
    def key(self, page_hash: bytes) -> str:
        return self.prefix + bytes(page_hash).hex()

    def exists_prefix(self, keys: Sequence[str]) -> int:
        if self.disabled or not keys:
            return 0
        self.stats_["exists"] += 1
        try:
            name, rc = _try(self.store, _BATCH_EXISTS, list(keys))
            if name and isinstance(rc, int) and 0 <= rc <= len(keys):
                return int(rc)
            n = 0
            for k in keys:
                nm, r = _try(self.store, _EXISTS, k)
                if nm is None or not _ok(r):
                    break
                n += 1
            return n
        except Exception as e:
            return self._fail(e)

    def get(self, keys: Sequence[str]) -> list[bytes | None]:
        if self.disabled:
            return [None] * len(keys)
        out = []
        for k in keys:
            try:
                _, rc = _try(self.store, _GET, k)
                b = _bytes(rc)
                out.append(b)
                if b is not None:
                    self.stats_["gets"] += 1
            except Exception as e:
                self._fail(e)
                out.append(None)
        return out

    def _put_sync(self, keys: Sequence[str], blobs: Sequence[bytes]) -> int:
        name, rc = _try(self.store, ("batch_put_from", "BatchPutFrom"),
                        list(keys), list(blobs))
        if name:
            if isinstance(rc, (list, tuple)) and len(rc) == len(keys):
                return sum(1 for x in rc if _ok(x))
            return len(keys) if _ok(rc) else 0
        good = 0
        for k, b in zip(keys, blobs, strict=True):
            nm, r = _try(self.store, _PUT, k, b)
            if nm is None:
                continue
            if _ok(r):                 # 同 key 已存在 = 成功且不覆盖
                good += 1
        return good

    def _fail(self, e: Exception) -> int:
        self.stats_["failed"] += 1
        self._err = f"{type(e).__name__}: {e}"
        logger.warning("[OFFLOAD][L3] 调用失败，安全退化到 L2: %s", self._err)
        return 0

    # --------------------写：L2 -> L3----------------------------------- 
    def enqueue_from_l2(self, off: Any, keys: Sequence[bytes]) -> int:
        """_evict_with_backup 里 D2H 之后调。数据从L2读出去写，不从GPU直写。
            不计数、不动L2 LRU。只入队，不等 PutEnd
        """
        if self.disabled or not keys:
            return 0
        try:
            entries, pool = getattr(off, "_entries", None), getattr(off, "host_pool", None)
            if entries is None or pool is None:
                blobs = list(off.get(keys))        # 兜底：会轻微污染 L2 hits
            else:
                blobs = []
                for k in keys:
                    e = entries.get(bytes(k))
                    blobs.append(
                        None if e is None or getattr(e, "dirty", False)
                        else pool[e.host_slot].numpy().tobytes()
                    )
            pairs = [(self.key(k), b) for k, b in zip(keys, blobs, strict=True) if b is not None]
            if not pairs:
                return 0
            with self._lock:
                for n, b in pairs:
                    self._pending[n] = b
            self._q.put(True)
            logger.warning("[OFFLOAD][L3][ENQUEUE] 入队 keys=%d pending=%d",
                         len(pairs), len(self._pending))
            return len(pairs)
        except Exception as e:
            return self._fail(e)

    def _run(self) -> None:
        '''异步写mooncake'''
        while not self._stop.is_set():
            try:
                self._q.get(timeout=0.01)
            except queue.Empty:
                continue
            while True:
                with self._lock:
                    if not self._pending:
                        break
                    items = [(k, self._pending.pop(k))
                             for k in list(self._pending)[: self.batch_size]]
                    self._inflight += len(items)
                try:
                    good = self._put_sync([k for k, _ in items], [b for _, b in items])
                    with self._lock:
                        self.stats_["written"] += good
                        self.stats_["failed"] += len(items) - good
                    if good == len(items):
                        logger.warning("[OFFLOAD][L3][WRITE] 成功 %d 页 累计写入=%d 剩余待写=%d",
                                     good, self.stats_["written"], len(self._pending))
                    else:
                        logger.warning("[OFFLOAD][L3][WRITE] 部分失败 %d/%d，主链已退化到 L2 "
                                     "累计写入=%d 失败=%d",
                                     len(items) - good, len(items),
                                     self.stats_["written"], self.stats_["failed"])
                except Exception as e:
                    self._fail(e)
                finally:
                    with self._lock:
                        self._inflight -= len(items)

    # ------------- 读：L3 -> L2------------------------ 
    def extend_prefix(self, off: Any, ids: list[int], P: int,
                      cached: int, l2_keys: list[bytes]) -> list[bytes]:
        """
            L2 缓存 miss 之后，去 L3（Mooncake）向后探测、连续预取前缀 KV 页，加载进 L2，
            把命中的 page key 合并返回；同时保证连续前缀、防LRU挤掉旧页、校验兜底，不改动上层主分配逻辑。**
        """
        if self.disabled:
            return l2_keys
        try:
            try:
                from minisgl.offload.page_hash import chain_page_hashes
            except ImportError:
                from offload.page_hash import chain_page_hashes

            all_keys = [k for _p, k in chain_page_hashes(ids, P)]
            start = cached // P + len(l2_keys)
            rest = all_keys[start:]
            if not rest:
                return l2_keys

            names = [self.key(k) for k in rest]
            want = int(getattr(off, "page_nbytes", 0) or off.stats().get("page_nbytes", 0))

            blobs: list[bytes] = []
            first_bad: tuple[int, str, int] | None = None
            for i, nm in enumerate(names):
                rc: Any = None
                try:
                    _, rc = _try(self.store, _GET, nm)
                    b = _bytes(rc)
                except Exception as e:                 # 不再只 catch TypeError
                    b = None
                    self._err = f"{type(e).__name__}: {e}"
                ok = b is not None and (want <= 0 or len(b) == want)
                if not ok:
                    first_bad = (i, type(rc).__name__, len(b) if b is not None else -1)
                    break
                blobs.append(b)

            n = len(blobs)
            if n == 0:
                logger.warning(
                    "[OFFLOAD][L3][PROBE] 第 0 页未取回 method=%s rc_type=%s "
                    "rc_len=%s want=%d rest=%d ns=%s err=%s",
                    _GET, first_bad[1] if first_bad else "n/a",
                    first_bad[2] if first_bad else -1,
                    want, len(rest), self.ns.get("tag"), self._err,
                )
                return l2_keys

            take = rest[:n]
            self.stats_["gets"] += n
            if n < len(rest):
                logger.warning("[OFFLOAD][L3][PREFETCH] 连续命中=%d/%d，第 %d 页起中断 want=%d",
                             n, len(rest), n, want)

            #  防 prefetch 触发 L2 LRU 把已命中的前缀页挤掉
            entries = getattr(off, "_entries", None)
            if entries is not None and hasattr(entries, "move_to_end"):
                for k in l2_keys:
                    if bytes(k) in entries:
                        entries.move_to_end(bytes(k))

            off.put(take, blobs)                   # 灌进 L2（ABC bytes 路径）
            merged = l2_keys + take
            if not all(off.exists(merged)):        # 全量复核，任一被挤掉就整段回退
                logger.warning("[OFFLOAD][L3][PREFETCH] L2 复核失败，整段回退到纯 L2 段")
                return l2_keys

            logger.warning("[OFFLOAD][L3][PREFETCH] L3->L2 页数=%d 合计=%d",
                         n, len(merged))
            return merged
        except Exception as e:                     # L3 不可用 = L3 全 miss
            self._fail(e)
            return l2_keys

    # ---------------生命周期管理---------------------------------------------- 
    def flush(self, timeout: float = 10.0) -> bool:
        """重启 scheduler 前 / shutdown 时调，等所有 PutEnd 完成。"""
        if self.disabled:
            return True
        deadline = time.monotonic() + max(0.0, float(timeout))
        while time.monotonic() < deadline:
            with self._lock:
                if not self._pending and self._inflight == 0:
                    return True
            time.sleep(0.01)
        return False

    def stats(self) -> dict:
        with self._lock:
            return {**self.stats_, "disabled": self.disabled, "ns": self.ns,
                    "pending": len(self._pending), "inflight": self._inflight,
                    "last_error": self._err}

    def close(self, timeout: float = 10.0) -> None:
        try:
            self.flush(timeout)
        except BaseException as e:
            logger.warning("[OFFLOAD][L3][CLOSE] flush 被打断: %r", e)
        try:
            self._stop.set()
            self._q.put(True)
            self._thread.join(timeout=1.0)
        except BaseException as e:
            logger.warning("[OFFLOAD][L3][CLOSE] 后台线程收尾被打断: %r", e)
        finally:
            self._stop.set()
        # 故意不 Remove 任何对象：L3 的用途就是跨 scheduler 重启持久
        if not self.disabled:
            fn = getattr(self.store, "close", None)
            if callable(fn):
                try:
                    fn()
                except BaseException as e:
                    logger.warning("[OFFLOAD][L3][CLOSE] store.close 异常: %r", e)


# ===========================================================================
# mooncake挂载函数
# ===========================================================================
def attach_mooncake_l3(cache_manager: Any, config: Any, *, enabled: bool) -> None:
    if not enabled:
        cache_manager.mooncake_l3 = None
        logger.warning("[OFFLOAD][L3] 未开启（enable_mooncake_l3=False）")
        return
    tp = getattr(config, "tp_info", None)
    cache_manager.mooncake_l3 = MooncakeL3(
        model_path=str(getattr(config, "model_path", "unknown")),
        tp_rank=int(getattr(tp, "rank", 0)) if tp else 0,
        tp_size=int(getattr(tp, "size", 1)) if tp else 1,
        dtype=str(getattr(config, "dtype", "unknown")),
        page_size=int(cache_manager.page_size),
    )

