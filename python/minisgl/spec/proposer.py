"""n-gram（上下文匹配）/ prompt-lookup（prompt查表） proposer —— 投机解码的数据层。

作用：
    给定 ctx_ids（prompt + 已提交token），预测接下来K个token。

方法：
    取末尾n个token作为suffix，在历史里找相同n-gram出现的位置，命中后把该位置【之后】的token抄出来当候选。零权重、零GPU。

设计说明：
  * 长匹配优先：n 从 max_n 递减到 min_n，3-gram 命中就不再用 1-gram（1-gram 几乎必然命中，但抄出来的东西没有参考价值）。
  * 末尾自身不算命中：建索引时只扫 pos <= L-n-1，保证匹配点后面【至少还有 1 个已提交 token】，否则就是拿当前尾巴抄自己。
  * match_policy:
      "first"  → 最早匹配，后续最长，通常落在 prompt 里。适合 RAG/摘要/代码编辑/会议纪要（生成内容抄 prompt）。默认。
      "latest" → 最近匹配，适合模型在重复自己刚输出的内容。
  * 返回长度 <= k：scheduler 组批时按 len(candidates) 分桶，或把本桶Batch.spec_k 取 min(len)。需要定长就用 propose_with_mask()。

与 forward 层的契约（别搞反）：
    spec_input_ids = [ctx_ids[-1], *candidates]          # 长度 K+1
    spec_positions = [L-1, L, ..., L-1+K]                # 长度 K+1
    第 0 个位置的 logits 是 最后一个已提交token之后 的预测 -> 比对candidates[0]；
    第 K 个位置的 logits 是全接受时的bonus token。见 build_spec_inputs()。

回滚：KV 回滚后ctx_ids会变短。无状态版天然安全（每次重算）；
     StatefulNGramProposer会在propose()里检测长度回退并惰性失效旧索引。
"""

from __future__ import annotations

from typing import Dict, List, Literal, Protocol, Sequence, Tuple

TokenId = int
MatchPolicy = Literal["first", "latest"]


# ─────────────────────────────────────────────────────────────────────────────
# 接口
# ─────────────────────────────────────────────────────────────────────────────
class Proposer(Protocol):
    def propose(self, ctx_ids: Sequence[TokenId], k: int) -> List[TokenId]: ...


# ─────────────────────────────────────────────────────────────────────────────
# 主实现：无状态、纯函数，W1 用这个
# ─────────────────────────────────────────────────────────────────────────────
class NGramProposer:
    """无状态 n-gram proposer。

    Args:
        max_n:        最长 n-gram 阶数，建议 3（4 以上命中率骤降）。
        min_n:        降阶下限，建议 1 或 2。设 2 可避免 单token命中乱抄。
        match_policy: "first" / "latest"，见模块 docstring。
        max_scan:     0 = 扫全历史；>0 = 只扫最近 N 个 token。
                      W1 用 0（长 prompt 里的复制命中很值钱）；
                      W3 profile 显示 propose 成 CPU 热点时再设 2048~4096，
                      或换 StatefulNGramProposer。
    """

    def __init__(
        self,
        max_n: int = 3,
        min_n: int = 1,
        match_policy: MatchPolicy = "first",
        max_scan: int = 0,
    ) -> None:
        if max_n < 1 or min_n < 1 or min_n > max_n:
            raise ValueError(f"invalid n-gram range: min_n={min_n}, max_n={max_n}")
        if match_policy not in ("first", "latest"):
            raise ValueError(f"unknown match_policy: {match_policy}")
        if max_scan < 0:
            raise ValueError("max_scan must be >= 0")

        self.max_n = max_n
        self.min_n = min_n
        self.match_policy = match_policy
        self.max_scan = max_scan

        # 供 spec/metrics.py 取，不参与决策
        self.last_match_n: int = 0          # 0 = 未命中
        self.last_match_pos: int = -1
        self.last_propose_len: int = 0

    def propose(self, ctx_ids: Sequence[TokenId], k: int) -> List[TokenId]:
        """返回长度 <= k 的候选；未命中返回 []（scheduler 应 bypass 本步 spec）。"""
        self.last_match_n = 0
        self.last_match_pos = -1
        self.last_propose_len = 0

        ids = list(ctx_ids)
        L = len(ids)
        if k <= 0 or L < 2:
            return []

        max_n_eff = min(self.max_n, L - 1)   # 必须留出「后面至少 1 个 token」
        start = max(0, L - self.max_scan) if self.max_scan > 0 else 0

        # 长匹配优先
        for n in range(max_n_eff, self.min_n - 1, -1):
            suffix = tuple(ids[L - n :])
            # 注意： range 上界是 L-n，不含 pos = L-n（末尾自身）；
            #       且保证 pos+n < L，命中后一定抄得到东西。
            index: Dict[Tuple[TokenId, ...], int] = {}
            for pos in range(start, L - n):
                key = tuple(ids[pos : pos + n])
                if self.match_policy == "first":
                    index.setdefault(key, pos)     # 保留最早 → 后续最长
                else:
                    index[key] = pos               # 覆盖 → 最近

            pos = index.get(suffix)
            if pos is None or pos + n >= L:
                continue

            cand = ids[pos + n : pos + n + k]
            if not cand:
                continue

            self.last_match_n = n
            self.last_match_pos = pos
            self.last_propose_len = len(cand)
            return cand

        return []

    def propose_with_mask(
        self, ctx_ids: Sequence[TokenId], k: int
    ) -> Tuple[List[TokenId], int]:
        """定长版：pad 成恰好 k 个，返回 (padded, valid_len)。

        pad 值 -1 与 forward_batch 里 pad_emitted_tokens(pad=-1) 的约定一致，
        方便 Batch.spec_k 统一成一个数、用 mask 屏蔽无效位。
        """
        cand = self.propose(ctx_ids, k)
        valid = len(cand)
        return cand + [-1] * (k - valid), valid


# ─────────────────────────────────────────────────────────────────────────────
# 可选：有状态增量版，性能优化时再换（接口完全兼容 Proposer）
# ─────────────────────────────────────────────────────────────────────────────
class StatefulNGramProposer:
    """per-request 增量索引，避免每 decode step 对长 prompt 重建 O(L*max_n)。

    注意： 天然支持 KV 回滚：propose() 发现 ctx_ids 比内部状态短时，惰性把
          越界的索引条目判为失效，不需要主动清理（查到 pos+n >= L 就当 miss）。

    用法： 每个 Req 持有一个实例，挂在 req.spec_state.proposer。
    """

    def __init__(
        self,
        max_n: int = 3,
        min_n: int = 1,
        match_policy: MatchPolicy = "first",
    ) -> None:
        if max_n < 1 or min_n < 1 or min_n > max_n:
            raise ValueError(f"invalid n-gram range: min_n={min_n}, max_n={max_n}")
        self.max_n = max_n
        self.min_n = min_n
        self.match_policy = match_policy
        self._tokens: List[TokenId] = []
        # n -> {n-gram tuple -> pos}；只存一个 pos，由 policy 决定 first/latest
        self._index: Dict[int, Dict[Tuple[TokenId, ...], int]] = {
            n: {} for n in range(min_n, max_n + 1)
        }
        self.last_match_n: int = 0
        self.last_propose_len: int = 0

    def reset(self, prompt_ids: Sequence[TokenId]) -> None:
        self._tokens = list(prompt_ids)
        self._index = {n: {} for n in range(self.min_n, self.max_n + 1)}
        self._rebuild()

    def _rebuild(self) -> None:
        L = len(self._tokens)
        for n, idx in self._index.items():
            if L - n < 1:
                continue
            for pos in range(0, L - n):
                key = tuple(self._tokens[pos : pos + n])
                if self.match_policy == "first":
                    idx.setdefault(key, pos)
                else:
                    idx[key] = pos

    def _sync(self, ctx_ids: Sequence[TokenId]) -> None:
        ids = list(ctx_ids)
        if len(ids) < len(self._tokens):
            # 回滚：截断 token 列表；索引条目不删，靠 pos+n >= L 惰性失效
            self._tokens = ids
        elif len(ids) > len(self._tokens):
            # 增量：只为新增的尾部位置补索引
            old_L = len(self._tokens)
            self._tokens = ids
            L = len(ids)
            for n, idx in self._index.items():
                # 新增 token 使 [old_L-n, L-n) 这些起始位置变得合法
                for pos in range(max(0, old_L - n), L - n):
                    key = tuple(ids[pos : pos + n])
                    if self.match_policy == "first":
                        idx.setdefault(key, pos)
                    else:
                        idx[key] = pos

    def propose(self, ctx_ids: Sequence[TokenId], k: int) -> List[TokenId]:
        self._sync(ctx_ids)
        self.last_match_n = 0
        self.last_propose_len = 0

        ids = self._tokens
        L = len(ids)
        if k <= 0 or L < 2:
            return []

        max_n_eff = min(self.max_n, L - 1)
        for n in range(max_n_eff, self.min_n - 1, -1):
            idx = self._index.get(n)
            if idx is None:
                continue
            suffix = tuple(ids[L - n :])
            pos = idx.get(suffix)
            if pos is None or pos + n >= L:      # ★ 回滚后的惰性失效
                continue
            cand = ids[pos + n : pos + n + k]
            if not cand:
                continue
            self.last_match_n = n
            self.last_propose_len = len(cand)
            return cand
        return []


# ─────────────────────────────────────────────────────────────────────────────
# 数据层 -> forward 层的输入构造（挂在 ctx.forward_batch 之前）
# ─────────────────────────────────────────────────────────────────────────────
def build_spec_inputs(
    ctx_ids: Sequence[TokenId], candidates: Sequence[TokenId]
) -> Tuple[List[TokenId], List[int]]:
    """构造 VERIFY 分支的 (input_ids, positions)，两者长度都是 K+1。

    ctx_ids: 已经生成并确认的token序列
    candidates：带验证的后续预测序列

    input_ids[0] = ctx_ids[-1]（最后一个已提交 token，其 KV 已在池里，verify 会在临时 slot 上重算它，不污染主 handle）
    input_ids[i] = candidates[i-1]，i >= 1
    positions    = [L-1 ... L-1+K]，绝对位置，RoPE 不能从 0 重排。

    注意：model.forward() 无参数、靠 self.ctx.batch 取张量，
         所以这两个 list 必须在 with self.ctx.forward_batch(batch) 之前挂到 batch 上。
    """
    if not candidates:
        return [], []
    L = len(ctx_ids)
    if L == 0:
        raise ValueError("ctx_ids must not be empty when candidates exist")
    input_ids = [ctx_ids[-1], *list(candidates)]
    positions = list(range(L - 1, L - 1 + len(input_ids)))
    return input_ids, positions


# ─────────────────────────────────────────────────────────────────────────────
# 自测： python proposer.py
# ─────────────────────────────────────────────────────────────────────────────
def _selftest() -> None:
    # 1. 基本命中 + 排除末尾自身
    ids = [1, 2, 3, 1, 2, 4, 5, 1, 2]          # L=9
    p_first = NGramProposer(max_n=3, min_n=1, match_policy="first")
    assert p_first.propose(ids, 3) == [3, 1, 2]
    assert p_first.last_match_n == 2

    p_latest = NGramProposer(max_n=3, min_n=1, match_policy="latest")
    assert p_latest.propose(ids, 3) == [4, 5, 1]

    # 2. 末尾自身绝不算命中；但「真实的历史重复」算命中
    assert NGramProposer(max_n=3, min_n=1).propose([1, 2, 3], 3) == []
    # [7,7,7]：pos=0 的 (7,7) 是真实历史（与 suffix 重叠一个 token，合法），
    # 后面确实还有第 3 个 7 → 预测 [7] 是正确行为，不是自指。
    assert NGramProposer(max_n=3, min_n=1).propose([7, 7, 7], 3) == [7]

    # 3. 长匹配优先（3-gram 命中时不退化到 1-gram）
    ids3 = [7, 8, 9, 4, 5, 7, 8, 9]
    p3 = NGramProposer(max_n=3, min_n=1)
    assert p3.propose(ids3, 2) == [4, 5]
    assert p3.last_match_n == 3

    # 4. 边界：空 / k=0 / 单 token
    assert NGramProposer().propose([], 4) == []
    assert NGramProposer().propose([1, 2, 3, 1, 2], 0) == []
    assert NGramProposer().propose([42], 4) == []

    # 5. 候选不足 k → 短返回 + propose_with_mask 给 pad/valid_len
    short = [1, 2, 3, 1, 2]
    assert p_first.propose(short, 4) == [3, 1, 2]
    padded, valid = p_first.propose_with_mask(short, 4)
    assert padded == [3, 1, 2, -1] and valid == 3

    # 6. min_n 的下限语义：构造「只有 1-gram 能命中」的序列
    only_1gram = [1, 2, 3, 1, 2, 1]
    assert NGramProposer(max_n=3, min_n=2).propose(only_1gram, 3) == []
    assert NGramProposer(max_n=3, min_n=1).propose(only_1gram, 3) == [2, 3, 1]

    # 7. Stateful 版：增量 + 回滚后不吐出被回滚掉的 token
    s = StatefulNGramProposer(max_n=3, min_n=1, match_policy="first")
    base = [1, 2, 3, 1, 2]
    assert s.propose(base, 3) == [3, 1, 2]
    s.propose(base + [4, 5], 3)                  # 增长
    assert s.propose(base, 3) == [3, 1, 2]      # 回滚，结果应与初始一致

    # 8. build_spec_inputs 契约
    cand = [10, 20, 30]
    inp, pos = build_spec_inputs([1, 2, 3], cand)
    assert inp == [3, 10, 20, 30]                # K+1 = 4
    assert pos == [2, 3, 4, 5]                   # 绝对位置连续
    assert len(inp) == len(pos) == len(cand) + 1
    assert build_spec_inputs([1, 2, 3], []) == ([], [])

    print("proposer selftest: all ok")

if __name__ == "__main__":
    _selftest()