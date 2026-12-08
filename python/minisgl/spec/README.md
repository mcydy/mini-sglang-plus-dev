# n-gram 投机解码（Speculative Decoding）

在 mini-sglang 上实现 **n-gram 投机解码**：用已提交序列做最长 n-gram 匹配，一次提出 `K=4` 个候选 token；把这些候选连同 1 个重算位一起做一次 **K+1 token 的增量 prefill 前向**，逐位置 argmax 比对后一次吐出最多 `K+1` 个 token。

- **候选来源**：NGramProposer 查表，不通过模型预测，也不引入 draft model
- **验证方式**：greedy 逐位置 argmax 比对；拒绝时吐【已接受候选 + 拒绝位修正 token】，全接受时额外吐 1 个 bonus token
- **KV 语义**：修正 / bonus(额外) token 是 logits 输出、不占 KV，下一步按普通 decode 重算
- **实测效果**：同一份 24-token 输出，普通 decode 需 **26 次前向**，投机路径只需 **7 次**（prefill + 1 次 n-gram 未命中 fallback + 5 次 verify）
---

## 1. 快速开始

### 1.1 启动

```bash
MINISGL_DISABLE_OVERLAP_SCHEDULING=1 python -m minisgl \
  --model /home/jeff/work/demo/Qwen3-4B-Instruct-2507 \
  --port 1919 \
  --attention-backend fa \
  --cuda-graph-max-bs 2
```

### 1.2 测试

```bash
sh test_1919_spec.sh
```

脚本等价于下面这条请求：

```bash
curl http://127.0.0.1:1919/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "/home/jeff/work/demo/Qwen3-4B-Instruct-2507",
    "messages": [{"role":"user","content":"请重复下面内容：A B C D A B C D A B C D A B C D A B C D"}],
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": 1,
    "max_tokens": 64
  }'
```

### 1.3 期望输出

```json
{"choices":[{"message":{"content":"A B C D A B C D A B C D A B C D A B C D A B C D"},"finish_reason":"stop"}]}
```

**content 必须与关闭 spec 时的 baseline 逐字一致**

### 1.4 关掉 spec 做对照

```bash

python -m minisgl --model ... --port 1919 --attention-backend fa --cuda-graph-max-bs 2
```

同一请求会变成每步 1 个 token、26 步完成，输出相同。这组7步 vs 26步的



## 2. 前置条件

不满足时fallback

1. `temperature=0.0 / top_p=1.0 / top_k=1`—— 请求body用greedy采样，非 greedy 直接 `FALLBACK`
2. `MINISGL_DISABLE_OVERLAP_SCHEDULING=1`—— 启动命令行关闭重叠调度
3. `--attention-backend fa` —— 目前只支持了fa注意力后端
4. `page_size = 1`——`allocate_spec_pages` —— 目前只支持page_size为1
5. `prefill` 阶段不投机，从第一个 decode step 起才可能 attach
6. verify 步走 eager（CUDA Graph 静态 buffer 是 1-token 形状，喂 5 个会 `Target [1] vs Tensor [5]`）

---

## 3. 实现链路

[ATTACH]挂载 -> [PREP]准备 -> [FWD]前向 -> [COMMIT]提交 -> [OUT]输出

