# 结构化输出（XGrammar）
* 只在logits出来后、采样之前。插一张per-request的 token bitmask。
* 一个开关：MINISGL_STRUCTURED = off | json | regex
      off   —— 等价原路径
      json  —— 请求没带 response_format 时默认约束成 JSON object
      regex —— 需请求里带 response_format={"type":"regex","regex":"..."}
---

## 安装xgrammar 0.2.9
```bash
uv pip install xgrammar --index-url https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple
```

## 启动命令
```bash
DISABLE_OVERLAP_SCHEDULING=1 MINISGL_STRUCTURED=json python -m minisgl   \
      --model /home/jeff/work/demo/Qwen3-4B-Instruct-2507 \
      --port 1919   \
      --attention-backend fa \
      --cuda-graph-max-bs 16
```

## 测试请求示例
```bash
# 不传 response_format 也生效
curl -s http://127.0.0.1:1919/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"Qwen3-4B-Instruct-2507",
  "messages":[{"role":"user","content":"给我一个人的信息，用 JSON"}],
  "max_tokens":128,"temperature":0.0
}' | jq -r '.choices[0].message.content' | jq .

# 指定 JSON Schema
curl -s http://127.0.0.1:1919/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"Qwen3-4B-Instruct-2507",
  "messages":[{"role":"user","content":"随便写一段散文，不要输出 JSON"}],
  "max_tokens":64,"temperature":0.0,
  "response_format":{"type":"json_schema","json_schema":{"schema":{
     "type":"object","properties":{"code":{"type":"string","const":"ZZZ"}},
     "required":["code"],"additionalProperties":false}}}
}' | jq -r '.choices[0].message.content' | jq .

curl -s http://127.0.0.1:1919/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"Qwen3-4B-Instruct-2507",
  "messages":[{"role":"user","content":"给我一个人的信息"}],
  "max_tokens":128,"temperature":0.0,
  "response_format":{"type":"json_schema","json_schema":{"schema":{
     "type":"object","properties":{"name":{"type":"string"},"age":{"type":"integer"}},
     "required":["name","age"]}}}
}' | jq -r '.choices[0].message.content' | jq .

curl -s http://127.0.0.1:1919/v1/chat/completions   -H 'Content-Type: application/json'   -d '{
    "model": "your-model",
    "messages": [{"role": "user", "content": "hi"}],
    "response_format": {
      "type": "json_schema",
      "json_schema": {
        "name": "test",
        "schema": {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
      }
    }
  }' | jq .

# regex
curl -s http://127.0.0.1:1919/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model":"Qwen3-4B-Instruct-2507",
  "messages":[{"role":"user","content":"输出一个日期"}],
  "max_tokens":32,"temperature":0.0,
  "response_format":{"type":"regex","regex":"[0-9]{4}-[0-9]{2}-[0-9]{2}"}
}'
```
## 日志
```text
[STRUCT][CFG] 开关=json vocab_size=151936 bitmask=(257, 4748) dtype=torch.int32 max_running_req=257
[STRUCT][COMPILE] 类型=json_schema 语法已编译并缓存
[STRUCT][FSM] 请求=0 类型=json_schema 语法={"additionalProperties": false, "properties": {"code": {"const": "ZZZ", "type": "string"}}, "req
[STRUCT][FSM] 请求=0 matcher 已释放
```
