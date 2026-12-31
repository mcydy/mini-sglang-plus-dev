# =============================================================================
# scheduler.py — 调度器（Scheduler）主类
#
# Scheduler 运行在每个 TP worker 进程上，是系统的"调度大脑"。它负责：
#   1. 从 tokenizer 接收请求消息（UserMsg），并分发处理
#   2. 调度 prefill / decode 批次（PrefillManager / DecodeManager）
#   3. 准备批次数据（页分配、位置编码、注意力元数据）
#   4. 调用 Engine 执行前向 + 采样
#   5. 处理结果、释放资源、把输出 token 发回 detokenizer
#
# 主循环支持两种模式：
#   - overlap_loop（默认）：调度与执行重叠，隐藏 CPU 调度延迟
#   - normal_loop：串行版本（通过环境变量 DISABLE_OVERLAP_SCHEDULING 启用）
# =============================================================================
from __future__ import annotations

from typing import TYPE_CHECKING, List, NamedTuple, NoReturn, Set, Tuple, TypeAlias

import torch
from minisgl.core import Batch, Req
from minisgl.env import ENV
from minisgl.message import (
    AbortBackendMsg,
    BaseBackendMsg,
    BatchBackendMsg,
    DetokenizeMsg,
    ExitMsg,
    UserMsg,
)
from minisgl.utils import init_logger, load_tokenizer

from .cache import CacheManager
from .config import SchedulerConfig
from .decode import DecodeManager
from .io import SchedulerIOMixin
from .prefill import ChunkedReq, PrefillManager
from .table import TableManager

# spec 新增
from minisgl.spec.proposer import NGramProposer, build_spec_inputs

# l3 add
from minisgl.offload.mooncake_l3 import attach_mooncake_l3

# structured add
from .structured import attach_structured

if TYPE_CHECKING:
    from minisgl.engine import BatchSamplingArgs, ForwardOutput


logger = init_logger(__name__)

Indice2D: TypeAlias = Tuple[torch.Tensor, torch.Tensor]


# For overlap scheduling, we also need to cache some other data to avoid IMA
class ForwardInput(NamedTuple):
    """一次前向所需的全部输入数据（为 overlap 调度缓存，避免重复分配内存）。

    属性：
        batch: 待前向的批次
        sample_args: 采样参数
        input_tuple: (token_mapping, positions)，token_mapping 用于从 token_pool 取输入
        write_tuple: (req_mapping, seq_lens)，用于把输出 token 写回 token_pool

        在token_pool/page_table这张[257, 85312]二维表上按坐标批量取写；257是max_num_reqs + 1；85312最长token
    """

    batch: Batch
    sample_args: BatchSamplingArgs
    input_tuple: Indice2D  # (token_mapping, positions)
    write_tuple: Indice2D  # (req_mapping, seq_lens or -1)


ForwardData: TypeAlias = "Tuple[ForwardInput, ForwardOutput]"


class Scheduler(SchedulerIOMixin):
    """调度器：串联消息处理、批次调度、前向执行与结果回传。"""

    def __init__(self, config: SchedulerConfig):
        from minisgl.engine import Engine

        self.engine = Engine(config)

        # use another stream to overlap metadata processing with computation
        # 另开一个 stream 用于元数据处理，与 engine 的计算 stream 重叠
        self.device = self.engine.device
        self.stream = torch.cuda.Stream(device=self.device)
        self.engine_stream_ctx = torch.cuda.stream(self.engine.stream)
        torch.cuda.set_stream(self.stream)

        # initialize other managers
        self.table_manager = TableManager(config.max_running_req, self.engine.page_table)
        self.cache_manager = CacheManager(
            self.engine.num_pages, config.page_size, self.engine.page_table, config.cache_type
        )
        self.decode_manager = DecodeManager(config.page_size)
        self.prefill_manager = PrefillManager(
            self.cache_manager, self.table_manager, self.decode_manager
        )

        # some alias for easy access
        self.finished_reqs: Set[Req] = set()
        self.tokenizer = load_tokenizer(config.model_path)
        self.eos_token_id = self.tokenizer.eos_token_id
        self.token_pool = self.table_manager.token_pool
        self.prefill_budget = config.max_extend_tokens
        # self.config = config

        # spec 新增 ------------------------------------------------------------------------------
        from types import SimpleNamespace
        self.spec_cfg = SimpleNamespace(
            enable = False,              # 投机解码开关 True
            k=4, max_n=3, min_n=2,
            prepare_spec= False,
            p16_spec_ready = False,      # 未适配offload
        )
        self.host_ids = {}  # uid -> [input_ids + 已接受 token]

        # l2 add --------------------------------------------------------------------------------
        from minisgl.offload import create_offload_backend, make_kvcache_pool_page_view
        self.offload_cfg = SimpleNamespace(
            enable_l2_offload = True,         # l2开关
            l2_backend        = "local_host", # 目前仅此一种实现
            l2_host_ratio     = 2.0,          # host 容量 = L1 页数 × 2
            l2_num_pages      = self.engine.num_pages,        #  不含 dummy page
            l2_page_view_fn   = make_kvcache_pool_page_view(config.page_size),
            enable_mooncake_l3 = False        # False 时逐行等价原路径, cache_manager中挂载mooncake_l3
        )

        # CacheManager 构造时拿不到 KV 池；这里可以得到engine和cfg
        self.cache_manager._cfg = self.offload_cfg
        self.cache_manager.kv_buffer = self.engine.kv_cache
        self.cache_manager.offload = create_offload_backend(
            self.offload_cfg,
            kv_buffer=self.cache_manager.kv_buffer,
            page_size=config.page_size,
        )
        if self.offload_cfg.enable_l2_offload:
            logger.warning_rank0(
                f"[OFFLOAD][CFG] 后端={self.offload_cfg.l2_backend} "
                f"页token大小={config.page_size} 容量倍率ratio={self.offload_cfg.l2_host_ratio} "
                f"写策略=write_back sync=True "
                f"初始统计={self.cache_manager.offload_stats()}"
            )

        # l3 add --------------------------------------------------------------------------------
        attach_mooncake_l3(self.cache_manager, config, enabled=self.offload_cfg.enable_mooncake_l3)

        # structured add-------------------------------------------------------------------------
        self.structured = attach_structured(self)

        # Initialize the I/O mixin
        super().__init__(config, self.engine.tp_cpu_group)

    def run_when_idle(self) -> None:
        """Called when the scheduler is idle to perform background tasks."""
        logger.info_rank0("Scheduler is idle, waiting for new reqs...")
        self.cache_manager.check_integrity()
        # l2 add
        st = self.cache_manager.offload_stats()
        if st.get("enabled"):
            logger.warning_rank0(f"[OFFLOAD][STATS] {st}")
        # l2 end

    def overlap_loop(self, last_data: ForwardData | None) -> ForwardData | None:
        """
        The main loop of overlapping scheduling and execution.

        It will overlap the execution of current batch and processing of last batch's results,
        which can effectively hide CPU latency and improve GPU utilization.

        重叠调度主循环：把"当前批次的执行"与"上一批次结果的处理"重叠起来，
        从而隐藏 CPU 调度延迟、提高 GPU 利用率。
        提交N -> 等N-1 -> 结算N-1 -> 把N留给下一轮,用一拍延迟换掉GPU的空转等待
        """
        blocking = not (
            last_data is not None  # don't block if we have a batch to be processed
            or self.prefill_manager.runnable
            or self.decode_manager.runnable
        )
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        # structured add 局部退化，让mask不错位
        if self.structured.has_active() and last_data is not None:
            self._process_last_data(last_data)
            last_data = None
        # structured end

        logger.debug(f"执行下一批batch-------------------------------------------------------")
        forward_input = self._schedule_next_batch()
        ongoing_data = None
        if forward_input is not None:
            with self.engine_stream_ctx:  # run the batch in the engine's stream
                self.engine.stream.wait_stream(self.stream)
                ongoing_data = (forward_input, self._forward(forward_input))
                logger.debug(f"提交一次前向，输出 {ongoing_data} ")

        self._process_last_data(last_data) # 这里是真正阻塞点，等待上一轮完成token生成
        logger.debug(f"前向输出 {last_data}")
        return ongoing_data

    def normal_loop(self) -> None:
        """串行调度主循环（不重叠，用于对比实验）。提交N -> 等N-> 结算N，GPU在等CPU """
        blocking = not (self.prefill_manager.runnable or self.decode_manager.runnable)
        for msg in self.receive_msg(blocking=blocking):
            self._process_one_msg(msg)

        forward_input = self._schedule_next_batch()
        ongoing_data = None
        if forward_input is not None:
            ongoing_data = (forward_input, self._forward(forward_input))

        self._process_last_data(ongoing_data)

    @torch.inference_mode()
    def run_forever(self) -> NoReturn:
        """调度器主入口：根据配置选择重叠或串行主循环，无限运行。"""
        if ENV.DISABLE_OVERLAP_SCHEDULING:
            with self.engine_stream_ctx:
                self.engine.stream.wait_stream(self.stream)
                while True:
                    self.normal_loop()
        else:
            assert torch.cuda.current_stream() == self.stream
            data = None
            while True:
                data = self.overlap_loop(data)

    def shutdown(self) -> None:
        """关闭调度器：同步设备、同步所有 rank、关闭引擎。"""
        torch.cuda.synchronize(self.device)
        self.sync_all_ranks()
        self.engine.shutdown()
        # l3 add
        # self.cache_manager.mooncake_l3.close()   # 会崩
        l3 = getattr(self.cache_manager, "mooncake_l3", None); l3.close() if l3 is not None else None
        # l3 end

        # structured add
        if getattr(self, "structured", None) is not None:
            self.structured.close()

    # spec 新增
    def _process_last_data(self, last_data: ForwardData | None) -> None:
        """处理上一批前向的结果：追加 token、判断完成、释放资源、发送 detokenize 消息。"""
        if last_data is None:
            return

        batch, (_, next_tokens_cpu, copy_done) = last_data[0].batch, last_data[1]  # 0是输出、1是输出
        copy_done.synchronize()  # 原这里阻塞等待上一轮GPU事件 完成copy
        # spec 新增
        spec_out = getattr(batch, "spec_out", None) or getattr(self.engine, "_spec_out_holder", None)
        # end
        reply: List[DetokenizeMsg] = []
        new_finished_reqs: Set[Req] = set()
        with self.cache_manager.lazy_free_region():
            for i, req in enumerate(batch.reqs):
                if isinstance(req, ChunkedReq):
                    continue

                # spec 新增
                emitted = spec_out[i]["emitted_tokens"] if spec_out else [int(next_tokens_cpu[i].item())]
                # 前n-1个token补进host侧；最后一个仍走原append_host
                for t in emitted[:-1]:
                    req.append_host(torch.tensor([t], dtype=next_tokens_cpu.dtype))
                    self.host_ids.setdefault(req.uid, []).append(int(t))
                    reply.append(DetokenizeMsg(uid=req.uid, next_token=int(t), finished=False))
                # spec end

                next_token = next_tokens_cpu[i]
                req.append_host(next_token.unsqueeze(0))
                next_token = int(next_token.item())
                self.structured.accept(req.uid, next_token) # structured add
                # spec 新增
                self.host_ids.setdefault(req.uid, []).append(next_token)
                # end
                finished = not req.can_decode
                if not req.sampling_params.ignore_eos:
                    finished |= next_token == self.eos_token_id
                finished |= self.structured.is_terminated(req.uid) # structured add
                reply.append(DetokenizeMsg(uid=req.uid, next_token=next_token, finished=finished))

                # spec 新增
                if spec_out:
                    r = spec_out[i]
                    stat = self.cache_manager.commit_spec_pages(req, r["kv_commit_end"])
                    logger.warning_rank0(
                        f"[SPEC][COMMIT] uid={req.uid} kept={stat['kept']} "
                        f"released={stat['released']} commit_end={stat['commit_end']}"
                    )
                    self.token_pool[req.table_idx, r["kv_commit_end"]] = torch.tensor(
                        int(r["emitted_tokens"][-1]),
                        dtype=self.token_pool.dtype,
                        device=self.device,
                    )
                    self.spec_meta.pop(req.uid, None)

                # NOTE: overlap scheduling may make the request freed twice, skip second free
                if finished and req not in self.finished_reqs:
                    self.structured.drop(req.uid)  # structured add
                    self.decode_manager.remove_req(req)
                    self._free_req_resources(req)
                    self.host_ids.pop(req.uid, None) # spec add
                    new_finished_reqs.add(req)
                elif batch.is_prefill:  # for prefill, non-chunk req, cache the prefix
                    self.cache_manager.cache_req(req, finished=False)

        self.finished_reqs = new_finished_reqs
        self.send_result(reply)
        logger.debug(
            f"[SPEC][OUT] uid={req.uid} "
            f"fwd_emitted={[int(x) for x in emitted]} "
            f"reply_tokens={[m.next_token for m in reply if m.uid == req.uid]} "
            f"host_len={len(self.host_ids.get(req.uid, []))}\n"
        )



    def _process_one_msg(self, msg: BaseBackendMsg) -> None:
        """分发处理一条后端消息。"""
        if isinstance(msg, BatchBackendMsg):
            for msg in msg.data:
                self._process_one_msg(msg)
        elif isinstance(msg, ExitMsg):
            raise KeyboardInterrupt
        elif isinstance(msg, UserMsg):
            logger.debug_rank0("后端处理进程Received user msg: %s，并加入请求列表等待调度", msg)
            input_len, max_seq_len = len(msg.input_ids), self.engine.max_seq_len
            max_output_len = max_seq_len - input_len
            if max_output_len <= 0:
                return logger.warning_rank0(
                    f"Input sequence length {input_len} exceeds {max_seq_len}, "
                    f"request {msg.uid} is dropped."
                )
            if msg.sampling_params.max_tokens > max_output_len:
                msg.sampling_params.max_tokens = max_output_len
                logger.warning_rank0(
                    f"Adjust max_tokens to {max_output_len} for request {msg.uid}."
                )
            # spce 新增 二次
            self.host_ids[msg.uid] = list(msg.input_ids)

            self.prefill_manager.add_one_req(msg)
        elif isinstance(msg, AbortBackendMsg):
            logger.debug_rank0("Aborting request %d", msg.uid)
            req_to_free = self.prefill_manager.abort_req(msg.uid)
            req_to_free = req_to_free or self.decode_manager.abort_req(msg.uid)
            if req_to_free is not None:
                self._free_req_resources(req_to_free)
        else:
            logger.error(f"Unknown message type: {type(msg)}")
            raise NotImplementedError

    def _free_req_resources(self, req: Req) -> None:
        """释放请求占用的资源：页表槽位 + KV cache 页。"""
        self.table_manager.free(req.table_idx)
        self.cache_manager.cache_req(req, finished=True)


    # spec 新增修改
    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        """准备一个批次的前向输入：填充、分配页、构造位置/映射、准备注意力元数据。
           spec 开关：self.spec_cfg.prepare_spec（默认 False）
        """
        cfg = getattr(self, "spec_cfg", None)
        prepare_on = bool(getattr(cfg, "prepare_spec", False))
        marked = bool(
            getattr(batch, "is_spec_verify", getattr(self, "spec_batch_verify", False))
        )
        meta = getattr(self, "spec_meta", None)
        use_spec = (
            prepare_on
            and marked
            and isinstance(meta, dict)
            and len(meta) > 0
            and all(req.uid in meta for req in batch.reqs)   # 整批统一，缺一个就退回
        )

        if not getattr(self, "_spec_prep_logged", False):
            self._spec_prep_logged = True
            logger.warning_rank0(
                f"[SPEC][PREP] prepare_spec={prepare_on} marked={marked} "
                f"meta={len(meta) if isinstance(meta, dict) else 0} "
                f"use_spec={use_spec} -> "
                f"{'K+1 分支' if use_spec else '原路径(逐行等价)'}"
            )

        # ════════════════════════════════════════════════════════════════
        # 原路径,开关关闭时走这里
        # ════════════════════════════════════════════════════════════════
        if not use_spec:
            self.engine.graph_runner.pad_batch(batch) # reqs数量不够，虚拟request填充
            self.cache_manager.allocate_paged(batch.reqs) # 分配KV Cache 物理页
            logger.debug(f"batch开始位置编码")
            batch.positions = _make_positions(batch, self.device) # 计算下一个token的绝对位置
            input_mapping = _make_input_tuple(batch, self.device) # 这一轮的输入token应该从哪里取
            write_mapping = _make_write_tuple(batch, self.device) # 这一轮的输出token应该写到哪里
            batch.out_loc = self.engine.page_table[input_mapping] # 这一轮的kv cache写到物理显存的哪个地址
            self.engine.attn_backend.prepare_metadata(batch) # 打包成fa、fi需要的格式
            sample_args = self.engine.sampler.prepare(batch) # structured add
            sample_args.token_bitmask = self.structured.fill(batch)
            return ForwardInput(                             # 打包返回
                batch=batch,
                sample_args=sample_args,
                # sample_args=self.engine.sampler.prepare(batch),
                input_tuple=input_mapping,
                write_tuple=write_mapping,
            )

        # ════════════════════════════════════════════════════════════════
        # 新增VERIFY分支：只改 位置/输入映射/页分配/跳过pad
        # write_tuple、out_loc、sampler.prepare、prepare_metadata 调用全部沿用
        # ════════════════════════════════════════════════════════════════
        K = int(meta[batch.reqs[0].uid]["k"])

        # 1. 跳过 pad_batch；但prepare_metadata可能读padded_reqs，显式指回真实reqs
        try:
            batch.padded_reqs = list(batch.reqs)
        except (AttributeError, TypeError):
            pass
        try:
            if self.engine.graph_runner.can_use_cuda_graph(batch):
                logger.warning_rank0(
                    "[SPEC][PREP] graph_runner 仍判定可 replay；"
                    "需确认 can_use_cuda_graph 对 is_spec_verify 返回 False"
                )
        except Exception:
            pass

        # 2. 原调用保留,负责 L-1 那个 已提交 token 重算位 的常规1页记账
        self.cache_manager.allocate_paged(batch.reqs)

        # 3. [L, L+K) 的 K 个临时页正式扣账
        #    绕开只读 extend_len / 尚未推进的 device_len（allocate_paged读的是
        #    cached_len -> device_len，改 extend_len 从根上无效）
        for req in batch.reqs:
            m = meta[req.uid]
            L, k = int(m["committed_len"]), int(m["k"])
            allocated = self.cache_manager.allocate_spec_pages(
                req, start_pos=L, count=k
            )
            self.cache_manager.register_spec_pages(req, L, k, allocated)
            logger.warning_rank0(
                f"[SPEC][PREP] uid={req.uid} 分配 {k} 个临时页 "
                f"page_table[{req.table_idx}, {L}..{L+k-1}] "
                f"out_loc={self.engine.page_table[req.table_idx, L-1:L+k].tolist()}"
            )

        # 4. K+1 个绝对位置 + 同长度 input_mapping
        batch.positions, input_mapping = _make_spec_inputs(batch, self.device, meta)

        # 5. write_tuple/out_loc 沿用原逻辑
        write_mapping = _make_write_tuple(batch, self.device)
        batch.out_loc = self.engine.page_table[input_mapping]

        # spec 新增改动：把增量prefill的三个长度 显式交给fa metadata
        spec_info = {}
        for req in batch.reqs:
            m = meta[req.uid]
            L, k = int(m["committed_len"]), int(m["k"])
            spec_info[req.uid] = {
                "extend_len": k + 1,     # q_len = K+1
                "device_len": L + k,     # k_len = L+K（含新增的 K 个页）
                "cached_len": L - 1,     # L-1 是重算位，不计入已缓存
            }
        self.engine.attn_backend.prepare_metadata(batch, spec_info=spec_info)

        L0 = int(meta[batch.reqs[0].uid]["committed_len"])
        logger.warning_rank0(
            f"[SPEC][PREP] VERIFY K={K} positions={len(batch.positions)} "
            f"q_len={K+1} k_len={L0+K} cached_len={L0-1} "
            f"out_loc={tuple(batch.out_loc.shape)}"
        )

        return ForwardInput(
            batch=batch,
            sample_args=self.engine.sampler.prepare(batch),
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )

    # spec 新增：决策是否挂载投机解码到batch上
    def _maybe_attach_spec(self, batch: Batch | None) -> Batch | None:
        """投机解码决策层
        """
        PROOF = False   #日志开关，先都开着

        def _proof(msg: str) -> None:
            if PROOF:
                logger.warning_rank0(f"[SPEC][ATTACH] {msg}")
            else:
                logger.debug(f"[SPEC][ATTACH] {msg}")

        self._spec_log_n = getattr(self, "_spec_log_n", 0) + 1
        step = self._spec_log_n

        if batch is None:
            logger.debug(f"[SPEC] step={step} enter, batch=None (idle)")
            return None

        cfg = getattr(self, "spec_cfg", None)
        enable = bool(getattr(cfg, "enable", False))
        K = int(getattr(cfg, "k", 4))
        no_overlap = bool(getattr(ENV, "DISABLE_OVERLAP_SCHEDULING", False))
        phase = getattr(batch, "phase", "decode")
        is_prefill = bool(getattr(batch, "is_prefill", False))

        # 注意打印的token_pool=(257, 85312) 最多同时处理多少个请求槽，85312每个槽可以写的最大位置(最多token)
        _proof(
            f"step={step} ENTER batch_size={len(batch.reqs)} phase={phase} "
            f"is_prefill={is_prefill} | enable={enable} k={K} "
            f"DISABLE_OVERLAP_SCHEDULING={no_overlap} "
            f"token_pool={tuple(self.token_pool.shape)}"
        )

        def _put(obj, name, value) -> None:
            try:
                setattr(obj, name, value)
            except (AttributeError, TypeError):
                pass

        if not isinstance(getattr(self, "spec_meta", None), dict):
            self.spec_meta = {}
        self.spec_batch_verify = False
        _put(batch, "is_spec_verify", False)

        def _clear(req) -> None:
            _put(req, "spec_k", 0)
            _put(req, "spec_candidates", None)
            self.spec_meta.pop(req.uid, None)

        # l2 add
        # P>1 且 spec 页对齐未适配,安全退化，别崩
        if self.cache_manager.page_size > 1 and not bool(getattr(cfg, "p16_spec_ready", False)):
            _proof(f"step={step} GATE BLOCKED -> P>1 且 spec 页对齐未适配")
            for req in batch.reqs:
                _clear(req)
            self.spec_meta.clear()
            self.spec_batch_verify = False
            return batch
        # l2 end
        reasons = []
        if not enable:
            reasons.append("spec_cfg.enable=False(未配置,当前等价于原路径)")
        if not no_overlap:
            reasons.append("overlap 未关(必须 DISABLE_OVERLAP_SCHEDULING=1)")
        if K < 1:
            reasons.append(f"k={K}<1")
        if is_prefill:
            reasons.append("is_prefill=True")
        if phase != "decode":
            reasons.append(f"phase={phase}")
        gate_ok = not reasons
        if not gate_ok:
            _proof(f"step={step} GATE BLOCKED -> " + " ; ".join(reasons))
            for req in batch.reqs:
                _clear(req)
            return batch
        _proof(f"step={step} GATE OK -> 开始 propose")

        def _sp_dict(sp) -> dict:
            if sp is None:
                return {}
            d = getattr(sp, "__dict__", None)
            if isinstance(d, dict):
                return dict(d)
            asdict = getattr(sp, "_asdict", None)  # NamedTuple
            if callable(asdict):
                return dict(asdict())
            return {"repr": repr(sp)}

        def _is_greedy(req) -> bool:
            sp = getattr(req, "sampling_params", None)

            force = bool(getattr(cfg, "force_greedy_gate", False))
            if force:
                if step <= 3:
                    _proof(f"step={step} SP uid={req.uid} FORCE_GREEDY_GATE=True "
                           f"(仅链路验证, 禁止用于 parity/消融)")
                return True

            # 框架自带语义优先；property 不在 __dict__ 里，用 getattr 才拿得到
            ig = getattr(sp, "is_greedy", None)
            if ig is not None:
                if step <= 3:
                    _proof(
                        f"step={step} SP uid={req.uid} reason=is_greedy_property "
                        f"value={bool(ig)} temperature={getattr(sp, 'temperature', None)} "
                        f"top_p={getattr(sp, 'top_p', None)} top_k={getattr(sp, 'top_k', None)}"
                    )
                return bool(ig)

            do_sample = getattr(sp, "do_sample", None)
            if do_sample is not None:
                return not bool(do_sample)

            t  = getattr(sp, "temperature", 0.0)
            tp = getattr(sp, "top_p", 1.0)
            tk = getattr(sp, "top_k", 0)
            tp = 1.0 if tp is None else tp
            tk = 0 if tk is None else tk
            return (t is None or t <= 1e-6) and tp >= 1.0 and tk in (0, 1, -1)

        def _ctx(req) -> tuple[list[int], str]:
            host = getattr(self, "host_ids", None)
            if isinstance(host, dict):
                seq = host.get(req.uid)
                if seq:
                    return [int(x) for x in seq], "host_ids"
            torch.cuda.synchronize(self.device)
            n = int(req.device_len)
            return [
                int(x) for x in self.token_pool[req.table_idx, :n].detach().cpu().tolist()
            ], "gpu_fallback(每步同步,仅验正确性)"

        #-------------------------------------------------------------------------------------------------------------
        proposer = getattr(self, "proposer", None)
        if proposer is None:
            proposer = NGramProposer(
                max_n=int(getattr(cfg, "max_n", 3)),
                min_n=int(getattr(cfg, "min_n", 2)),
            )
            self.proposer = proposer
            _proof(f"step={step} proposer 懒构造 max_n={proposer.max_n} min_n={proposer.min_n}")

        attached = 0
        miss = {}          # uid -> 原因
        pool_max = int(self.token_pool.shape[1])
        for req in batch.reqs:
            if not _is_greedy(req):
                miss[req.uid] = "non_greedy"
                _clear(req)
                continue

            ctx, src = _ctx(req)
            if len(ctx) < 2:
                miss[req.uid] = f"ctx_too_short(L={len(ctx)})"
                _clear(req)
                continue

            padded, valid = proposer.propose_with_mask(ctx, K)
            if valid == 0:
                miss[req.uid] = (
                    f"ngram_miss(L={len(ctx)} src={src} "
                    f"try min_n={proposer.min_n}->1)"
                )
                _clear(req)
                self.spec_bypass = getattr(self, "spec_bypass", 0) + 1
                continue

            real = [c for c in padded if c != -1]
            fill = real[-1]
            safe = [c if c != -1 else fill for c in padded]
            input_ids, positions = build_spec_inputs(ctx, safe)

            if positions[-1] >= pool_max:
                miss[req.uid] = f"pos_overflow(positions[-1]={positions[-1]} pool={pool_max})"
                _clear(req)
                self.spec_bypass = getattr(self, "spec_bypass", 0) + 1
                continue

            idx = torch.tensor(positions, dtype=torch.int64, device=self.device)
            vals = torch.tensor(input_ids, dtype=self.token_pool.dtype, device=self.device)
            # 关键写入
            self.token_pool[req.table_idx, idx] = vals

            self.spec_meta[req.uid] = {
                "k": K,
                "valid": valid,
                "mask": [i < valid for i in range(K)],
                "candidates": real,
                "committed_len": len(ctx),
                "input_ids": input_ids,
                "positions": positions,
            }
            _put(req, "spec_k", K)
            _put(req, "spec_candidates", real)
            attached += 1


            _proof(
                f"step={step} req uid={req.uid} ATTACH "
                f"ctx_len={len(ctx)} src={src} valid={valid}/{K} "
                f"match_n={proposer.last_match_n} match_pos={proposer.last_match_pos} "
                f"cand={real} input_ids={input_ids} positions={positions} "
                f"-> token_pool[{req.table_idx}, {positions[0]}..{positions[-1]}]"
            )
            _proof(
                f"step={step} | 请求 uid={req.uid} 挂载投机候选成功 | "
                f"已提交序列长度={len(ctx)}，序列来源={src}，"
                f"有效候选={valid}/{K} | "
                f"命中阶数={proposer.last_match_n}，历史命中位置={proposer.last_match_pos} | "
                f"预测的下 {valid} 个 token 候选={real} | "
                f"实际写入的 {len(input_ids)} 个输入={input_ids}（第 1 个是 ctx[-1]，后面才是候选） | "
                f"RoPE 绝对位置={positions} | "
                f"写入坐标：token_pool[请求槽位 {req.table_idx}, 位置 {positions[0]}..{positions[-1]}]"
            )

        ok = attached > 0 and attached == len(batch.reqs)
        self.spec_batch_verify = ok
        _put(batch, "is_spec_verify", ok)

        if ok:
            _proof(
                f"step={step} OK VERIFY ENABLED "
                f"attached={attached}/{len(batch.reqs)} K={K} "
                f"pool_writes={len(self.spec_meta)} "
                f"example_uid={next(iter(self.spec_meta))} "
                f"example_pos={self.spec_meta[next(iter(self.spec_meta))]['positions']}"
            )
        else:
            _proof(
                f"step={step} !!! FALLBACK -> 普通 decode "
                f"attached={attached}/{len(batch.reqs)} miss={miss}"
            )
            for req in batch.reqs:
                _clear(req)
            self.spec_meta.clear()
            self.spec_bypass = getattr(self, "spec_bypass", 0) + 1

        return batch

    def _schedule_next_batch(self) -> ForwardInput | None:
        """调度下一批：优先 prefill，其次 decode。"""
        # TODO: support other policies: e.g. DECODE first
        batch = (
            # 准备下一次批次参与的请求
            self.prefill_manager.schedule_next_batch(self.prefill_budget)
            or self.decode_manager.schedule_next_batch()
        )

        # spec 新增：这里新增多个token，原地挂上K个候选，变成VERIFY批次，不进行前向
        if batch is None:
            return None
        batch = self._maybe_attach_spec(batch)

        # 准备下一批次token
        return self._prepare_batch(batch) if batch else None

    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        """执行前向：从 token_pool 取输入 -> engine 前向+采样 -> 写回 token_pool。"""
        batch, sample_args, input_mapping, output_mapping = forward_input
        # 比如： rows = torch.tensor([255, 255, 255, 255, 255], dtype=torch.int64)  或rows = [255,255,255,255,255, 128,128,128,128,128] # table_idx
        #       cols = torch.tensor([34,  35,  36,  37,  38 ], dtype=torch.int64)  或cols = [34, 35, 36, 37, 38,  49, 50, 51, 52, 53]  # 绝对位置
        #       input_mapping = (rows, cols)
        # 逐对取 (255,34), (255,35), (255,36), (255,37), (255,38)
        batch.input_ids = self.token_pool[input_mapping]
        # forward_output = self.engine.forward_batch(batch, sample_args)
        # spec 新增
        forward_output = self.engine.forward_batch(
            batch, sample_args,
            spec_meta=self.spec_meta if getattr(batch, "is_spec_verify", False)
                      or getattr(self, "spec_batch_verify", False) else None,
        )
        # spec end

        # 比如： output_mapping = ([255], [34])
        #       token_pool[[255], [34]] = 425
        self.token_pool[output_mapping] = forward_output.next_tokens_gpu
        self.decode_manager.filter_reqs(forward_input.batch.reqs)
        return forward_output


def _make_positions(batch: Batch, device: torch.device) -> torch.Tensor:
    """为批次中每个 token 构造位置编码（用于 RoPE），按请求顺序拼接。"""
    needed_size = sum(r.extend_len for r in batch.padded_reqs)
    indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        torch.arange(
            req.cached_len,
            req.device_len,
            dtype=torch.int32,
            out=indices_host[offset : offset + length],
        )
        offset += length
    return indices_host.to(device, non_blocking=True)


def _make_input_tuple(batch: Batch, device: torch.device) -> Indice2D:
    """构造输入映射：(每个 token 所属的请求槽位, 位置编码)。"""
    mapping_host = torch.empty(len(batch.positions), dtype=torch.int64, pin_memory=True)
    offset = 0
    for req in batch.padded_reqs:
        length = req.extend_len
        mapping_host[offset : offset + length].fill_(req.table_idx)
        offset += length
    return mapping_host.to(device, non_blocking=True), batch.positions.to(torch.int64)


def _make_write_tuple(batch: Batch, device: torch.device) -> Indice2D:
    """构造输出映射：(请求槽位, 写入位置)。写入位置为 -1 表示该请求已结束。"""
    mapping_list = [req.table_idx for req in batch.reqs]
    mapping_host = torch.tensor(mapping_list, dtype=torch.int64, pin_memory=True)
    write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]
    write_host = torch.tensor(write_list, dtype=torch.int64, pin_memory=True)
    return mapping_host.to(device, non_blocking=True), write_host.to(device, non_blocking=True)


# spec 新增
def _make_spec_inputs(batch: Batch, device: torch.device, spec_meta: dict) -> tuple:
    """verify 专用：按 spec_meta[uid]["positions"] 产出K+1个绝对位置 + 输入映射。

    不复用 _make_positions/_make_input_tuple：
        原 helper 用 arange(cached_len, device_len) 只产 1 个 decode 位置；
        spec 要的是 [L-1 .. L-1+K]，且 input_mapping 必须和它同长度。
        返回结构与原 _make_input_tuple 完全一致：(mapping[int64], positions[int64])，
        这样 batch.out_loc = page_table[input_mapping] 一行都不用改。
    """
    pos_host: list[int] = []
    map_host: list[int] = []
    for req in batch.reqs:
        p = spec_meta[req.uid]["positions"]          # [L-1 .. L-1+K]，长度 K+1
        pos_host.extend(int(x) for x in p)
        map_host.extend([int(req.table_idx)] * len(p))

    positions = torch.tensor(pos_host, dtype=torch.int32, pin_memory=True).to(
        device, non_blocking=True
    )
    mapping = torch.tensor(map_host, dtype=torch.int64, pin_memory=True).to(
        device, non_blocking=True
    )
    return positions, (mapping, positions.to(torch.int64))