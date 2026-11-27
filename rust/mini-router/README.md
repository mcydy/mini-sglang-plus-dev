
# 说明
```
基于 mini-sglang 实现轻量 PD 分离调度器 mini-router：参考sglang 生产级网关的 PDRouter 设计，在单机双实例上实现：双策略选对 → bootstrap_room 注入 → 并发双发 → 仅回 decode 流 → prefill 失败级联取消 → 重试重新配对 全链路；KV 传输抽象为可替换接口（默认前缀句柄 stub），引擎侧仅增加 prefill/decode 角色分支。实现字符级近似前缀树的 cache_aware 与 power_of_two 双策略及熔断/负载反馈，基于公开会议数据回放「实时流 / 整点散会洪峰 / 同会议多轮追问」三场景并建立四格消融：逐 token 一致性 100%、多轮前缀命中不退化、洪峰下实时流 TPOT P99 降低 __%、prefill 故障下 decode 在 __ 步内取。
```
# 环境
```
export PREFILL_WORKERS="http://127.0.0.1:30000,http://127.0.0.1:30002"
export PREFILL_BOOTSTRAP_HOSTS="127.0.0.1,127.0.0.1"
export PREFILL_BOOTSTRAP_PORTS="8998,8999"
export BOOTSTRAP_HOST=127.0.0.1
export RUST_LOG="info,mini_router=debug,tower_http=debug"
export ROUTER_POLICY=power_of_two

```

# 启动命令

```
# 启动第一个prefill
sglang serve   --model-path ../../demo/Qwen3-0.6B   --disaggregation-mode prefill   --disaggregation-transfer-backend nixl   --disaggregation-bootstrap-port 8998  --host 127.0.0.1 --port 30000   --context-length 4096 --mem-fraction-static 0.15   --attention-backend triton --disable-radix-cache --log-level debug --log-requests --log-requests-level 3


# 启动第二个prefill
sglang serve   --model-path ../../demo/Qwen3-0.6B   --disaggregation-mode prefill   --disaggregation-transfer-backend nixl   --disaggregation-bootstrap-port 8999  --host 127.0.0.1 --port 30002   --context-length 4096 --mem-fraction-static 0.15   --attention-backend triton --disable-radix-cache --log-level debug --log-requests --log-requests-level 3


# 启动decode
sglang serve   --model-path ../../demo/Qwen3-0.6B   --disaggregation-mode decode  --disaggregation-transfer-backend nixl  --disaggregation-bootstrap-port 8998  --host 127.0.0.1 --port 30001  --context-length 4096 --mem-fraction-static 0.25  --attention-backend triton --disable-radix-cache --log-level debug --log-requests --log-requests-level 3

```

# 测试
```
curl http://127.0.0.1:3000/dispatch \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen3-0.6B",
    "messages": [
      {"role": "user", "content": "法国的首都是巴黎吗"}
    ],
    "max_tokens": 32,
    "temperature": 0
  }'


# 并发 16 条各不相同的 prompt，制造 idx=0 在途负载
for i in $(seq 1 16); do
  curl -s http://127.0.0.1:3000/dispatch -H 'Content-Type: application/json' \
    -d "{\"model\":\"Qwen3-0.6B\",\"messages\":[{\"role\":\"user\",\"content\":\"测试问题${i}\"}],\"stream\":false,\"max_tokens\":1}" &
done
wait

```

# todolist

> 已经实现：双策略选对 → bootstrap_room 注入 → 并发双发 → 仅回 decode 流。
> 未实现：prefill失败级联取消 -> 重试重新配对。
> 未实现：KV传输抽象为可替换接口
