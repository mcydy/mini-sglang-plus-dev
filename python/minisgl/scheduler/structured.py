"""结构化输出（XGrammar 约束解码）"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from minisgl.utils import init_logger

if TYPE_CHECKING:
    from minisgl.core import Batch

logger = init_logger(__name__)

LEVEL = os.environ.get("MINISGL_STRUCTURED", "off").strip().lower()
_ANY_JSON_SCHEMA = "{}"
_OBJECT_JSON_SCHEMA = '{"type": "object"}'
_VALID_LEVELS = ("off", "json", "regex")
if LEVEL not in _VALID_LEVELS:
    raise ValueError(f"MINISGL_STRUCTURED 必须是 {_VALID_LEVELS} 之一，实际 = {LEVEL!r}")


@dataclass
class _MatcherState:
    matcher: Any
    kind: str
    desc: str
    accepted: int = 0


def _is_chunked(req: Any) -> bool:
    return type(req).__name__ == "ChunkedReq"


def _parse_response_format(rf: Any) -> tuple[str, str] | None:
    """把 OpenAI response_format 统一提取并转换为 (kind, payload) 格式。"""
    if isinstance(rf, dict) and rf:
        t = str(rf.get("type", ""))
        if t == "json_schema":
            schema = rf.get("json_schema", {})
            if isinstance(schema, dict):
                schema = schema.get("schema", schema)
            return "json_schema", json.dumps(schema, sort_keys=True, ensure_ascii=False)
        if t == "json_object":
            return "json_object", ""
        if t == "regex" or "regex" in rf:
            return "regex", str(rf.get("regex", rf.get("pattern", "")))
        if t == "grammar" or "grammar" in rf:
            return "ebnf", str(rf.get("grammar", ""))
        if t == "ebnf" or "ebnf" in rf:
            return "ebnf", str(rf.get("ebnf", ""))
    if LEVEL == "json":
        return "json_object", ""
    return None


def _make_tokenizer_info(xgr: Any, tokenizer: Any, vocab_size: int, eos: int | None) -> Any:
    stop = [int(eos)] if eos is not None else None
    return xgr.TokenizerInfo.from_huggingface(
        tokenizer, vocab_size=int(vocab_size), stop_token_ids=stop
    )


class StructuredManager:
    """按 uid 维护 XGrammar matcher，并产出每步的 GPU bitmask。"""
    def __init__(
        self,
        tokenizer: Any,
        vocab_size: int,
        eos_token_id: int | None,
        device: torch.device,
        max_running_req: int,
    ) -> None:
        self.enabled = LEVEL != "off"
        self.device = device
        self.vocab_size = int(vocab_size)
        self.max_running_req = int(max_running_req)
        self._states: dict[int, _MatcherState] = {}
        self._compiled: dict[tuple[str, str], Any] = {}
        self.xgr: Any = None
        self._cpu_bitmask: torch.Tensor | None = None
        self._gpu_bitmask: torch.Tensor | None = None

        if not self.enabled:
            logger.warning_rank0("[STRUCT][CFG] 开关=off，等价原路径")
            return

        import xgrammar as xgr
        self.xgr = xgr
        self.tokenizer_info = _make_tokenizer_info(xgr, tokenizer, vocab_size, eos_token_id)
        try:
            self.compiler = xgr.GrammarCompiler(self.tokenizer_info, max_threads=8, cache_enabled=True)
        except TypeError:
            self.compiler = xgr.GrammarCompiler(self.tokenizer_info)

        # CPU侧每步覆写，GPU侧预分配不重新申请
        self._cpu_bitmask = xgr.allocate_token_bitmask(self.max_running_req, self.vocab_size)
        self._gpu_bitmask = torch.empty(self._cpu_bitmask.shape, dtype=self._cpu_bitmask.dtype, device=device)

        logger.warning_rank0(
            f"[STRUCT][CFG] 开关={LEVEL} vocab_size={self.vocab_size} "
            f"bitmask={tuple(self._cpu_bitmask.shape)} dtype={self._cpu_bitmask.dtype} "
            f"max_running_req={self.max_running_req}"
        )

    # ------------------------------------------------------------------
    # 语法编译（按schema内容缓存，跨请求复用CompiledGrammar）
    # ------------------------------------------------------------------
    def _compile(self, kind: str, payload: str) -> Any:
        key = (kind, payload)
        if key in self._compiled:
            return self._compiled[key]
        c, xgr = self.compiler, self.xgr
        if kind in ("json_schema", "json_object"):
            schema = payload if kind == "json_schema" else _ANY_JSON_SCHEMA
            try:
                g = c.compile_json_schema(schema)
            except Exception as e:
                if kind == "json_schema":
                    raise
                logger.warning_rank0(
                    f"[STRUCT][COMPILE] 任意 JSON schema 编译失败({e})，退化成 object"
                )
                g = c.compile_json_schema(_OBJECT_JSON_SCHEMA)
        elif kind == "regex":
            try:
                g = c.compile_regex(payload)
            except (AttributeError, TypeError):
                g = c.compile_grammar(payload)
        else:  # ebnf
            g = c.compile_grammar(payload)
        self._compiled[key] = g
        logger.warning_rank0(f"[STRUCT][COMPILE] 类型={kind} 语法已编译并缓存")
        return g

    def _new_matcher(self, g: Any) -> Any:
        xgr = self.xgr
        try:
            return xgr.GrammarMatcher(g)
        except TypeError:
            return g.create_matcher()

    def ensure(self, req: Any) -> _MatcherState | None:
        """为请求建立 matcher。无约束请求返回 None。"""
        if not self.enabled:
            return None
        uid = int(req.uid)
        if uid in self._states:
            return self._states[uid]
        rf = getattr(getattr(req, "sampling_params", None), "response_format", None)
        parsed = _parse_response_format(rf)
        if parsed is None:
            return None
        kind, payload = parsed
        try:
            g = self._compile(kind, payload)
            matcher = self._new_matcher(g)
        except Exception as e:
            logger.warning_rank0(
                f"[STRUCT][COMPILE] uid={uid} 类型={kind} 失败：{type(e).__name__}: {e}；"
                f"该请求退回无约束"
            )
            return None
        desc = payload[:96] if payload else kind
        st = _MatcherState(matcher=matcher, kind=kind, desc=desc)
        self._states[uid] = st
        logger.warning_rank0(f"[STRUCT][FSM] 请求={uid} 类型={kind} 语法={desc}")
        return st

    # ------------------------------------------------------------------
    # 产出每步bitmask
    # ------------------------------------------------------------------
    def fill(self, batch: "Batch") -> torch.Tensor | None:
        """返回GPU bitmask；无约束请求返回 None。"""
        if not self.enabled:
            return None
        xgr, bsz = self.xgr, int(batch.size)
        assert self._cpu_bitmask is not None and self._gpu_bitmask is not None
        assert bsz <= self.max_running_req, "batch.size 超过 bitmask 预分配行数"
        bm = self._cpu_bitmask[:bsz]
        xgr.reset_token_bitmask(bm)

        filled = 0
        for i, req in enumerate(batch.reqs):
            if _is_chunked(req):
                continue
            st = self.ensure(req)
            if st is None:
                continue
            try:
                st.matcher.fill_next_token_bitmask(bm, i)
                filled += 1
            except Exception as e:
                logger.warning_rank0(
                    f"[STRUCT][FILL] 请求={req.uid} 行={i} 失败 {type(e).__name__}: {e}；"
                    f"该行本步放行（不静默算错）"
                )
        if filled == 0:
            return None
        # CPU -> GPU；bitmask 只有几百 KB，graph 之外的普通 eager 拷贝
        self._gpu_bitmask[:bsz].copy_(bm, non_blocking=True)
        logger.debug(
            f"[STRUCT][MASK] 约束行={filled}/{bsz} 字节={bm.numel() * bm.element_size()}"
        )
        return self._gpu_bitmask[:bsz]

    # ------------------------------------------------------------------
    # 推进每步状态
    # ------------------------------------------------------------------
    def accept(self, uid: int, token: int) -> None:
        if not self.enabled:
            return
        st = self._states.get(int(uid))
        if st is None:
            return
        try:
            st.matcher.accept_token(int(token))
            st.accepted += 1
        except Exception as e:
            logger.warning_rank0(
                f"[STRUCT][ACCEPT] 请求={uid} token={token} 失败 {type(e).__name__}: {e}"
            )

    def is_terminated(self, uid: int) -> bool:
        if not self.enabled:
            return False
        st = self._states.get(int(uid))
        if st is None:
            return False
        try:
            return bool(st.matcher.is_terminated())
        except Exception:
            return False

    def rollback(self, uid: int, n: int) -> None:
        """留给 spec decode 组合：K+1 逐位置 accept 后拒绝时回滚（本期 gate 跳过）。"""
        if not self.enabled:
            return
        st = self._states.get(int(uid))
        if st is None or n <= 0:
            return
        try:
            st.matcher.rollback(int(n))
            st.accepted = max(0, st.accepted - int(n))
        except Exception as e:
            logger.warning_rank0(f"[STRUCT][ROLLBACK] 请求={uid} n={n} 失败：{e}")

    def drop(self, uid: int) -> None:
        if self._states.pop(int(uid), None) is not None:
            logger.warning_rank0(f"[STRUCT][FSM] 请求={uid} matcher 已释放")

    def has_active(self) -> bool:
        """overlap 局部退化判据：当前是否有带约束的在途请求。"""
        return bool(self._states)

    def close(self) -> None:
        n = len(self._states)
        self._states.clear()
        self._compiled.clear()
        if self.enabled:
            logger.warning_rank0(f"[STRUCT][CFG] 关闭，释放 {n} 个 matcher")


def apply_token_bitmask(logits: torch.Tensor, bitmask: torch.Tensor) -> torch.Tensor:
    """把不合法token的logits设为-inf
        假设 bitmask 规定：只有第 0 个和第 2 个 Token 是合法的
            bitmask = [1, 0, 1, 0, 0]
        应用掩码后，非法的 Token 1, 3, 4 的分数被变成了 -inf
            logits = tensor([[ 5.2, -inf,  4.8, -inf, -inf ]]) 
    """
    import xgrammar as xgr

    xgr.apply_token_bitmask_inplace(logits, bitmask)
    logger.debug(f"[STRUCT][MASK] logits={logits.shape} bitmask{bitmask.shape}")
    return logits


def attach_structured(sched: Any) -> StructuredManager:
    """挂载 structured"""
    from minisgl.env import ENV

    mgr = StructuredManager(
        tokenizer=sched.tokenizer,
        vocab_size=sched.engine.sampler.vocab_size,
        eos_token_id=sched.eos_token_id,
        device=sched.device,
        max_running_req=int(sched.engine.page_table.shape[0]),
    )
    if mgr.enabled and not bool(getattr(ENV, "DISABLE_OVERLAP_SCHEDULING", False)):
        logger.warning_rank0(
            "[STRUCT][CFG] overlap开启时约束状态会落后一拍，或者不开启overlap"
        )
    return mgr
