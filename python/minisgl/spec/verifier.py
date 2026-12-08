from dataclasses import dataclass

@dataclass
class VerifyResult:
    accepted_len: int
    rejected_pos: int | None
    bonus_token: int | None
    emitted_tokens: list[int]

# 贪心验证 只验证最优解
def verify_greedy(spec_logits, candidates: list[int], mask: list[bool] | None = None):
    """spec_logits: [K+1, V]。

    前K行比对候选；第K行只在全接受时取bonus(额外的奖励token)。

    注意： reject@i 时必须吐：candidates[:i] + [preds[i]] 
          candidates：草稿小模型生成的K个候选 Token。
          preds：目标大模型 对这K个位置并行前向计算后，得出的真实概率分布（或贪心解码下的最优Token）
          即 已接受候选 + 拒绝位的target修正 token。
          不能只吐 accepted 候选，也不能只吐 preds[:i]。
          如 位置3预测的"我"，被拒绝了，目标模型认为是"出。
          "candidates[:3] + [preds[3]] 即 ["好", "啊", "，"] + ["出"] = ["好", "啊", "，", "出"]
    """
    preds = [int(x) for x in spec_logits.argmax(dim=-1).tolist()] # 这里隐式把GPU前向的数据同步到cpu的，可以不调torch.cuda.current_stream().synchronize() 
    k = len(candidates)

    if len(preds) < k + 1:
        raise ValueError(
            f"spec_logits 行数不足: preds={len(preds)}, need={k + 1}"
        )

    if mask is None:
        mask = [True] * k
    if len(mask) < k:
        mask = list(mask) + [True] * (k - len(mask))

    cand = [int(x) for x in candidates]

    accepted = 0
    for i in range(k):
        if (not mask[i]) or preds[i] != cand[i]:
            emitted = cand[:accepted] + [preds[i]]
            return VerifyResult(
                accepted_len=accepted,
                rejected_pos=i,
                bonus_token=None,
                emitted_tokens=emitted,
            )
        accepted += 1

    # 全接受：K 个候选 + 第 K 行的 bonus token
    return VerifyResult(
        accepted_len=k,
        rejected_pos=None,
        bonus_token=preds[k],
        emitted_tokens=cand + [preds[k]],
    )

import torch


# 测试
def run_examples():
    # 词表大小假设为 100
    V = 100 

    # ==========================================
    # 示例 1：全接受 (Draft 完美预测)
    # ==========================================
    # Draft 预测的候选：[10, 22, 30]
    candidates_1 = [10, 22, 30]

    print("=== Draft 预测值 [10，22, 30] ===\n")
    
    # Target 模型前向输出的真实 logits 张量 [K+1, V] -> [4, 100]
    # 初始化全 0，然后在我们期望的 Token ID 位置填入最高分 10.0
    logits_1 = torch.zeros(4, V)
    logits_1[0, 10] = 10.0  # 第0行，Token 10 得分最高
    logits_1[1, 22] = 10.0  # 第1行，Token 22 得分最高
    logits_1[2, 30] = 10.0  # 第2行，Token 30 得分最高
    logits_1[3, 40] = 10.0  # 第3行，Token 40 得分最高 (作为 Bonus)

    print("=== 示例 1：全接受 ===")
    res_1 = verify_greedy(logits_1, candidates_1)
    print(f"输出: {res_1}\n")


    # ==========================================
    # 示例 2：中途拒绝 (第1个位置猜错)
    # ==========================================
    # Draft 预测的候选：[10, 20, 30]  (注意第1个猜成了 20)
    candidates_2 = [10, 20, 30]
    
    # Target 模型的预测依然是 [10, 22, 30, 40]
    logits_2 = torch.zeros(4, V)
    logits_2[0, 10] = 10.0
    logits_2[1, 22] = 10.0  # Target 认为这里应该是 22，但 Draft 猜了 20
    logits_2[2, 30] = 10.0
    logits_2[3, 40] = 10.0

    print("=== 示例 2：中途拒绝 ===")
    res_2 = verify_greedy(logits_2, candidates_2)
    print(f"输出: {res_2}\n")


    # ==========================================
    # 示例 3：首个拒绝 (第0个位置就猜错)
    # ==========================================
    # Draft 预测的候选：[15, 20, 30] (注意第0个猜成了 15)
    candidates_3 = [15, 20, 30]
    
    # Target 模型的预测依然是 [10, 22, 30, 40]
    logits_3 = torch.zeros(4, V)
    logits_3[0, 10] = 10.0  # Target 认为这里应该是 10，但 Draft 猜了 15
    logits_3[1, 22] = 10.0
    logits_3[2, 30] = 10.0
    logits_3[3, 40] = 10.0

    print("=== 示例 3：首个拒绝 ===")
    res_3 = verify_greedy(logits_3, candidates_3)
    print(f"输出: {res_3}\n")


    # ==========================================
    # 示例 4：Mask 强制拒绝 (第1个位置被拦截)
    # ==========================================
    # Draft 预测的候选：[10, 20, 30]
    candidates_4 = [10, 20, 30]
    
    # Target 模型的预测与 Draft 完全一致：[10, 20, 30, 40]
    logits_4 = torch.zeros(4, V)
    logits_4[0, 10] = 10.0
    logits_4[1, 20] = 10.0 
    logits_4[2, 30] = 10.0
    logits_4[3, 40] = 10.0

    # 强制屏蔽第1个位置 (index 1)
    mask_4 = [True, False, True]

    print("=== 示例 4：Mask 强制拒绝 ===")
    res_4 = verify_greedy(logits_4, candidates_4, mask=mask_4)
    print(f"输出: {res_4}\n")

if __name__ == "__main__":
    run_examples()