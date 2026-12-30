#!/usr/bin/env bash
# =============================================================================
# L3 验收脚本
#
# 用法：
#   bash test_mooncake.sh run                        # 主验收（不重启）
#   bash test_mooncake.sh phase1                     # 重启命中：写入阶段
#   bash test_mooncake.sh phase2                     # 重启命中：重启后重发
#   bash test_mooncake.sh check                      # 只重看已有结果
#
# 可选参数：
#   --url URL        --model PATH      --max-tokens N   --fill N(默认6)
#   --gap SEC(默认1) --settle SEC(默认4) --out DIR      --log FILE
#
# 前置：
#   mooncake_master 已起； L3 接通

# =============================================================================
set -euo pipefail

URL="http://127.0.0.1:1919/v1/chat/completions"
MODEL="/home/jeff/work/demo/Qwen3-4B-Instruct-2507"
MAX_TOKENS=64
FILL=6
GAP=1
SETTLE=4
OUT="/tmp/l3_parity"
LOG=""
MODE="run"

while [[ $# -gt 0 ]]; do
  case "$1" in
    run|phase1|phase2|check) MODE="$1"; shift ;;
    --url)        URL="$2"; shift 2 ;;
    --model)      MODEL="$2"; shift 2 ;;
    --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
    --fill)       FILL="$2"; shift 2 ;;
    --gap)        GAP="$2"; shift 2 ;;
    --settle)     SETTLE="$2"; shift 2 ;;
    --out)        OUT="$2"; shift 2 ;;
    --log)        LOG="$2"; shift 2 ;;
    *) echo "未知参数: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$OUT"
TAGS=(B C D E F G H I J K L M N O P)
if (( FILL > ${#TAGS[@]} )); then
  echo "--fill 最大 ${#TAGS[@]}，当前 $FILL" >&2; exit 2
fi

# ---------------------------------------------------------------- payload
# A 与所有 A' 必须从同一个文件生成，差一个字符 chain hash 就对不上。
# tag 放在最前面，保证 A 与 B/C/D/... 从第 0 页起就分叉。
mk_payload() {  # $1=tag  $2=输出文件
  python3 - "$1" "$2" "$MODEL" "$MAX_TOKENS" <<'PY'
import json, sys
tag, out, model, max_tokens = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
text = (f"[{tag}] " + "the quick brown fox jumps over the lazy dog. ") * 40
json.dump({
    "model": model,
    "messages": [{"role": "user", "content": text}],
    "temperature": 0.0, "top_p": 1.0, "top_k": 1,
    "max_tokens": max_tokens,
}, open(out, "w"), ensure_ascii=False)
PY
}

post() {  # $1=payload.json  $2=响应落盘
  local code
  code=$(curl -sS -o "$2" -w '%{http_code}' \
         -H "Content-Type: application/json" \
         --data-binary @"$1" "$URL")
  if [[ "$code" != "200" ]]; then
    echo "  ✗ HTTP $code：$(head -c 300 "$2")" >&2
    return 1
  fi
  # 提前拦住 error JSON，避免 diff 两个空 content 假 OK
  python3 - "$2" <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
assert "choices" in d and d["choices"][0]["message"]["content"] is not None, \
    f"响应异常: {str(d)[:300]}"
PY
}

save_content() {  # $1=json $2=txt
  python3 - "$1" "$2" <<'PY'
import json, sys
open(sys.argv[2], "w").write(json.load(open(sys.argv[1]))["choices"][0]["message"]["content"])
PY
}

do_phase1() {
  echo "=== 阶段 1：写入 L3 并挤空 L2 ==="
  mk_payload AAA "$OUT/a.json"

  echo "  [1] A 首次 prefill"
  post "$OUT/a.json" "$OUT/a_first.json"; sleep "$GAP"

  echo "  [2] A 原样重发 → L1 100% 命中，存为 parity 金标准"
  post "$OUT/a.json" "$OUT/a_l1.json"; save_content "$OUT/a_l1.json" "$OUT/base.txt"; sleep "$GAP"

  # 每条不同前缀都会 evict 前一条 → D2H 进 L2 + 后台 ENQUEUE 进 L3。
  # 6 条累计约 37+39*5 ≈ 232 页 > L2 capacity 128 → L2 LRU 把 A 的 33 页挤掉。
  local i tag
  for ((i = 0; i < FILL; i++)); do
    tag="${TAGS[$i]}"
    mk_payload "$tag" "$OUT/fill_${tag}.json"
    echo "  [$((3 + i))] 填充 $tag（逼 evict / 刷 L3 / 挤 L2）"
    post "$OUT/fill_${tag}.json" "$OUT/fill_${tag}_resp.json"
    sleep "$GAP"
  done

  echo "  … 等待 ${SETTLE}s 让后台 PutEnd 全部完成（L3 写回是异步的）"
  sleep "$SETTLE"
  echo "  阶段 1 完成。若走重启模式，现在 kill 并重启 scheduler，再跑 phase2。"
}

do_phase2() {
  echo "=== 阶段 2：A 原样重发，期望 L2 miss → L3 PREFETCH → HIT ==="
  [[ -f "$OUT/a.json" ]] || mk_payload AAA "$OUT/a.json"
  post "$OUT/a.json" "$OUT/a_l3.json"
  save_content "$OUT/a_l3.json" "$OUT/l3.txt"
  echo "  响应已存 $OUT/a_l3.json"
}

do_check() {
  echo "=== parity 一票否决 ==="
  if [[ ! -f "$OUT/a_l1.json" || ! -f "$OUT/a_l3.json" ]]; then
    echo "  ✗ 缺结果文件，先跑 run / phase1+phase2" >&2; exit 1
  fi
  python3 - "$OUT/a_l1.json" "$OUT/a_l3.json" <<'PY'
import json, sys, difflib
a = json.load(open(sys.argv[1]))["choices"][0]["message"]["content"]
b = json.load(open(sys.argv[2]))["choices"][0]["message"]["content"]
if a == b:
    print(f"  PARITY OK ✅  ({len(a)} 字符逐字一致)")
else:
    print("  PARITY FAIL ❌  L3 恢复的 KV 与 L1 金标准不一致")
    print("".join(list(difflib.unified_diff(
        a.splitlines(True), b.splitlines(True),
        fromfile="L1命中", tofile="L3恢复"))[:40]))
    raise SystemExit(1)
PY

  echo
  echo "=== 服务端日志判据（对着勾） ==="
  cat <<'TXT'
  ① [OFFLOAD][L3][ENQUEUE] 入队 keys=...                    → L2→L3 入队
  ② [OFFLOAD][L3][WRITE]   / STATS[L3] written>0           → PutEnd 完成（异步，别急）
  ③ [OFFLOAD][STATS] evictions>0 或 used 停在 capacity     → L2 确实把 A 挤掉了 ★关键
  ④ [OFFLOAD][L3][PREFETCH] L3->L2 页数=33 合计=33        → L3 预取命中 ★核心
  ⑤ [OFFLOAD][H2D] keys=33 + [OFFLOAD][HIT] -> cached=528 → 搬回并重新挂树
  ⑥ idle [OFFLOAD][LEDGER] 严格账本通过，无 AssertionError
TXT
  if [[ -n "$LOG" && -f "$LOG" ]]; then
    echo
    echo "=== $LOG 实际命中 ==="
    for pat in 'CFG' 'CFG-FAIL' 'ENQUEUE' 'WRITE' 'PREFETCH' 'H2D' 'HIT' 'EVICT' 'LEDGER'; do
      printf "  %-10s %s 行\n" "$pat" "$(grep -c "\[OFFLOAD\].*$pat" "$LOG" 2>/dev/null || true)"
    done
    echo "  ---- [OFFLOAD][L3] 全部行 ----"
    grep -n '\[OFFLOAD\]\[L3\]' "$LOG" | tail -40 || true
  elif [[ -n "$LOG" ]]; then
    echo "  （--log 指定的文件不存在，跳过自动 grep）"
  else
    echo "  提示：加 --log /path/to/server.log 可自动 grep 上面这些行"
  fi
}

case "$MODE" in
  run)    do_phase1; do_phase2; do_check ;;
  phase1) do_phase1 ;;
  phase2) do_phase2; do_check ;;
  check)  do_check ;;
esac
