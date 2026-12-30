#!/usr/bin/env bash
# =============================================================================
# L2 脚本
# 用法：
#   bash  test_hicache.sh  run                # 主验收：A→A→B→A + 一票否决 diff
#   bash  test_hicache.sh  baseline           # 关 l2 重启后跑，二次确认 baseline
#   bash  test_hicache.sh  check              # 只用已有结果重新比对，不发请求
#   bash  test_hicache.sh .sh run --log /path/to/server.log
#
#   req#1 A 首次 prefill        → 树里留下 37 页 evictable
#   req#2 A 原样重发            → L1 100% 命中，作为零重启金标准
#   req#3 B 不同前缀            → 逼出 evict 37 页 + D2H 备份
#   req#4 A 原样重发            → L1 已被逐出，走 L2 恢复 33 页 + H2D
#   diff(req#2, req#4) 逐字一致 → 恢复的 528 个 KV 才是对的# 主验收
# =============================================================================
set -euo pipefail

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-1919}"
MODEL="${MODEL:-/home/jeff/work/demo/Qwen3-4B-Instruct-2507}"
MAX_TOKENS="${MAX_TOKENS:-64}"
OUT="${OUT:-/tmp/l2_parity}"
GAP="${GAP:-1}"
LOG="${LOG:-}"

usage() {
  sed -n '2,30p' "$0"
}

cmd="${1:-run}"
shift || true
while [[ $# -gt 0 ]]; do
  case "$1" in
    --host)        HOST="$2";        shift 2 ;;
    --port)        PORT="$2";        shift 2 ;;
    --model)       MODEL="$2";       shift 2 ;;
    --max-tokens)  MAX_TOKENS="$2";  shift 2 ;;
    --out)         OUT="$2";         shift 2 ;;
    --gap)         GAP="$2";         shift 2 ;;
    --log)         LOG="$2";         shift 2 ;;
    -h|--help)     usage; exit 0 ;;
    *) echo "[FAIL] 未知参数: $1"; usage; exit 1 ;;
  esac
done

URL="http://${HOST}:${PORT}/v1/chat/completions"
mkdir -p "$OUT"

# ---------------------------------------------------------------------------
# payload：A 与 B 从第 0 页 tag 起就分叉，chain hash 不会互相覆盖
# A ≈ 528 tokens / 37 页，B ≈ 568 tokens / 39 页，64 页 L1 装不下两条
# ---------------------------------------------------------------------------
make_payloads() {
  python3 - "$MODEL" "$MAX_TOKENS" "$OUT" <<'PY'
import json, sys
model, max_tokens, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
PHRASE = "the quick brown fox jumps over the lazy dog. "

def write(name, tag, reps):
    text = (f"[{tag}] " + PHRASE) * reps
    obj = {
        "model": model,
        "messages": [{"role": "user", "content": text}],
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": 1,
        "max_tokens": max_tokens,
    }
    with open(f"{out}/{name}.json", "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    return text

a = write("a", "AAA", 40)
b = write("b", "BBB", 44)
print(f"[PAYLOAD] A chars={len(a)}  B chars={len(b)}  max_tokens={max_tokens}")
PY
}

# 发一条请求：存原始 json，并抽出 content 到同 stem 的 .txt
send() {
  local payload="$1" stem="$2"
  local dst="$OUT/${stem}.json"
  local code
  if ! code=$(curl -sS -o "$dst" -w '%{http_code}' -X POST "$URL" \
        -H 'Content-Type: application/json' --data-binary "@${payload}"); then
    echo "[FAIL] ${stem}: curl 连不上 ${URL}"; exit 1
  fi
  if [[ "$code" != "200" ]]; then
    echo "[FAIL] ${stem}: HTTP ${code}"
    cat "$dst"; echo; exit 1
  fi
  python3 - "$dst" "$OUT/${stem}.txt" "$stem" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
c = d["choices"][0]["message"]["content"]
open(sys.argv[2], "w", encoding="utf-8").write(c)
print(f"[{sys.argv[3]}] 200 OK  {len(c)} chars  preview={c[:60]!r}")
PY
  sleep "$GAP"   # 等 idle / cache_req 完成，让页真正进入 evictable
}

show_expect() {
  cat <<'EOF'

服务端日志应出现（数字按 max_tokens 略有浮动）：
  req#3  [OFFLOAD][EVICT] pages=37 + [OFFLOAD][D2H] keys=37
  req#4  [OFFLOAD][EVICT] pages=39 + [OFFLOAD][D2H] keys=39   ← 腾 33 页
         [OFFLOAD][H2D]   keys=33 + [OFFLOAD][HIT] -> cached=528
  idle   [OFFLOAD][STATS] hits=33 puts=76 used=76 free_host_slots=52
每次 idle 的 [OFFLOAD][LEDGER] 不抛断言 = strict 账本通过
EOF
}

# ---------------------------------------------------------------------------
do_run() {
  make_payloads
  echo "=== URL=${URL}  OUT=${OUT}  顺序 A→A→B→A（串行，勿并发）==="
  send "$OUT/a.json" req1_A_prefill
  send "$OUT/a.json" req2_A_l1hit
  send "$OUT/b.json" req3_B_evict
  send "$OUT/a.json" req4_A_l2hit
  cp "$OUT/req2_A_l1hit.txt" "$OUT/base.txt"
  cp "$OUT/req4_A_l2hit.txt" "$OUT/l2.txt"
  show_expect
  if [[ -n "$LOG" && -f "$LOG" ]]; then
    echo "--- 日志关键行 (${LOG}) ---"
    grep -E '\[OFFLOAD\]\[(EVICT|D2H|H2D|HIT|STATS|LEDGER)\]' "$LOG" | tail -24 || true
  fi
  do_check
}

# 关掉 enable_l2_offload 重启后跑：单发一条 A，与 req#2 金标准再比一次
do_baseline() {
  make_payloads
  echo "=== 二次确认：需已关 enable_l2_offload 重启，参数一字不改 ==="
  send "$OUT/a.json" baseline_l2off
  if [[ ! -f "$OUT/base.txt" ]]; then
    echo "[WARN] ${OUT}/base.txt 不存在，先跑 run"; exit 1
  fi
  echo "=== BASELINE: req#2 (L1 命中) vs 关 L2 单跑 A ==="
  if diff -u "$OUT/base.txt" "$OUT/baseline_l2off.txt"; then
    echo "BASELINE OK ✅  —— L2 进程对首次 prefill 无副作用"
  else
    echo "BASELINE FAIL ❌"; exit 1
  fi
}

# 一票否决：req#2 (L1 100% 命中) vs req#4 (L2 恢复 528 token)
do_check() {
  if [[ ! -f "$OUT/base.txt" || ! -f "$OUT/l2.txt" ]]; then
    echo "[FAIL] 缺少 ${OUT}/base.txt 或 ${OUT}/l2.txt，先跑 run"; exit 1
  fi
  echo
  echo "=== PARITY 一票否决: req#2 (L1 命中) vs req#4 (L2 恢复) ==="
  if diff -u "$OUT/base.txt" "$OUT/l2.txt"; then
    echo "PARITY OK ✅  —— 恢复的 528 个 KV 与 L1 逐 token 一致"
  else
    echo "PARITY FAIL ❌  —— 流程走完不等于 KV 正确，先查 72-part 拼接 / phys_slot//P / chain hash 写侧起点"
    exit 1
  fi
  cat <<'EOF'

剩余门禁（日志证明不了，需手动补）：
  1 真 torch 字节级 smoke: backup → 该页 72 part 全 zero_() → load_back → 逐 part torch.equal
  2 造 cached>0 的「L1 前半命中 + L2 续接」用例（本脚本只压了 l1=0 全量恢复）
  3 才勾 Phase 1b；别拿这条重复型负载出 TPOT / 命中率数字
  4 「重启服务后仍命中」是 L3/Mooncake 的验收项，本机 DRAM 随进程消失，L2 不做
EOF
}

case "$cmd" in
  run)      do_run ;;
  baseline) do_baseline ;;
  check)    do_check ;;
  -h|--help|help) usage ;;
  *) echo "[FAIL] 未知子命令: $cmd"; usage; exit 1 ;;
esac
