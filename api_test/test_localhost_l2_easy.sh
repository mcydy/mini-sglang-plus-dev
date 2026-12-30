#!/usr/bin/env bash
set -e
URL=http://127.0.0.1:1919/v1/chat/completions
MODEL=/home/jeff/work/demo/Qwen3-4B-Instruct-2507

mk_payload() {   # $1=tag  $2=输出文件
python3 - "$1" "$2" <<'PY'
import json, sys
tag, out = sys.argv[1], sys.argv[2]
# ~600 tokens，A 与 C 用同一个 tag 保证逐 token 相同
text = (f"[{tag}] " + "the quick brown fox jumps over the lazy dog. ") * 40
json.dump({
    "model": "/home/jeff/work/demo/Qwen3-4B-Instruct-2507",
    "messages": [{"role": "user", "content": text}],
    "temperature": 0.0, "top_p": 1.0, "top_k": 1,
    "max_tokens": 64,                       # 快速结束，让 cache_req 把前缀交给树
}, open(out, "w"))
PY
}

mk_payload AAA /tmp/a.json
mk_payload BBB /tmp/b.json

echo "=== req#1 A：填充 evictable 页 ==="
curl -sS $URL -H "Content-Type: application/json" --data-binary @/tmp/a.json >/dev/null

echo "=== req#2 B：不同前缀，逼出缺页 evict ==="
curl -sS $URL -H "Content-Type: application/json" --data-binary @/tmp/b.json >/dev/null

echo "=== req#3 C = A 原样重发：L2 命中 ==="
curl -sS $URL -H "Content-Type: application/json" --data-binary @/tmp/a.json
