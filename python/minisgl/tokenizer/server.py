from __future__ import annotations

import multiprocessing as mp
from typing import List

import torch
from minisgl.message import (
    AbortBackendMsg,
    AbortMsg,
    BaseBackendMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchBackendMsg,
    BatchFrontendMsg,
    BatchTokenizerMsg,
    DetokenizeMsg,
    TokenizeMsg,
    UserMsg,
    UserReply,
)
from minisgl.utils import ZmqPullQueue, ZmqPushQueue, init_logger, load_tokenizer


def _unwrap_msg(msg: BaseTokenizerMsg) -> List[BaseTokenizerMsg]:
    if isinstance(msg, BatchTokenizerMsg):
        return msg.data
    return [msg]


@torch.inference_mode()
def tokenize_worker(
    *,
    tokenizer_path: str,
    addr: str,
    create: bool,
    backend_addr: str,
    frontend_addr: str,
    local_bs: int,
    tokenizer_id: int = -1,
    model_source: str = "huggingface",
    ack_queue: mp.Queue[str] | None = None,
) -> None:
    send_backend = ZmqPushQueue(backend_addr, create=False, encoder=BaseBackendMsg.encoder)
    send_frontend = ZmqPushQueue(frontend_addr, create=False, encoder=BaseFrontendMsg.encoder)
    recv_listener = ZmqPullQueue(addr, create=create, decoder=BatchTokenizerMsg.decoder)
    assert local_bs > 0
    tokenizer = load_tokenizer(tokenizer_path)
    logger = init_logger(__name__, f"tokenizer_{tokenizer_id}")

    from .detokenize import DetokenizeManager
    from .tokenize import TokenizeManager

    tokenize_manager = TokenizeManager(tokenizer)
    detokenize_manager = DetokenizeManager(tokenizer)

    if ack_queue is not None:
        ack_queue.put(f"Tokenize server {tokenizer_id} is ready")

    try:
        while True:
            pending_msg = _unwrap_msg(recv_listener.get())
            while len(pending_msg) < local_bs and not recv_listener.empty():
                pending_msg.extend(_unwrap_msg(recv_listener.get()))

            logger.debug(f"Received {pending_msg} ")

            detokenize_msg = [m for m in pending_msg if isinstance(m, DetokenizeMsg)]
            tokenize_msg = [m for m in pending_msg if isinstance(m, TokenizeMsg)]
            abort_msg = [m for m in pending_msg if isinstance(m, AbortMsg)]
            assert len(detokenize_msg) + len(tokenize_msg) + len(abort_msg) == len(pending_msg)

            # spec 新增
            if len(detokenize_msg) > 0:
                replies = detokenize_manager.detokenize(detokenize_msg)

                #   隐式开关：只有同一uid一步收到多条才为真。
                #   baseline/prefill/普通decode/prepare_spec=False全部为False，直接走下面原路径
                uids = [m.uid for m in detokenize_msg]
                has_multi = len(uids) != len(set(uids))

                if not has_multi:
                    # ══════════════════ 原路径 ═════════════════
                    batch_output = BatchFrontendMsg(
                        data=[
                            UserReply(
                                uid=msg.uid,
                                incremental_output=reply,
                                finished=msg.finished,
                            )
                            for msg, reply in zip(detokenize_msg, replies, strict=True)
                        ]
                    )
                    # ═══════════════════════════════════════════
                else:
                    # spec 新增 ═══════ 仅投机解码一步多 token 时走这里 ═══════
                    # detokenize() 对本批N条返回 本批前缀累积串 ：' B' / ' B C' / ' B C D' / ...
                    # 全发给前端会把前缀反复拼（curl出现 ' B B C B C D ...'）。
                    # 按uid压成1条：取最后一条 = 本批全文，正好当本步增量。
                    from collections import OrderedDict
                    grouped = OrderedDict()
                    for msg, reply in zip(detokenize_msg, replies, strict=True):
                        grouped.setdefault(msg.uid, []).append(
                            UserReply(
                                uid=msg.uid,
                                incremental_output=reply,
                                finished=msg.finished,
                            )
                        )

                    out_data: List[UserReply] = []
                    for uid, rs in grouped.items():
                        last = rs[-1]
                        out_data.append(
                            UserReply(
                                uid=uid,
                                incremental_output=last.incremental_output,
                                finished=any(r.finished for r in rs),  # 中途 EOS 不丢
                            )
                        )
                        logger.debug(
                            f"[DETOK][MERGE] uid={uid} {len(rs)} 条压成 1 条 "
                            f"output={last.incremental_output!r}"
                        )
                    batch_output = BatchFrontendMsg(data=out_data)
                    # ═══════════════════════════════════════════

                # 原路径
                if len(batch_output.data) == 1:
                    batch_output = batch_output.data[0]
                send_frontend.put(batch_output)
                logger.debug(f"detokenize返回给前端处理结果 {batch_output} ")


            if len(tokenize_msg) > 0:
                tensors = tokenize_manager.tokenize(tokenize_msg)
                batch_output = BatchBackendMsg(
                    data=[
                        UserMsg(
                            uid=msg.uid,
                            input_ids=t,
                            sampling_params=msg.sampling_params,
                        )
                        for msg, t in zip(tokenize_msg, tensors, strict=True)
                    ]
                )
                if len(batch_output.data) == 1:
                    batch_output = batch_output.data[0]
                send_backend.put(batch_output)
                logger.debug(f"tokenize发送给后端处理1 {batch_output} ")
            if len(abort_msg) > 0:
                batch_output = BatchBackendMsg(
                    data=[AbortBackendMsg(uid=msg.uid) for msg in abort_msg]
                )
                if len(batch_output.data) == 1:
                    batch_output = batch_output.data[0]
                send_backend.put(batch_output)
                logger.debug(f"tokenize发送给后端处理2 {batch_output} ")
    except KeyboardInterrupt:
        pass
