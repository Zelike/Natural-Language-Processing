import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F

from neural_lm_core import (FFNNLM, RNNLM, EOS, SOS, UNK, ctx_ids, corpus_nll,
                            ffnn_ctx, ffnn_step_logits, ffnn_windows, generate,
                            load_cloze, load_vocab, rnn_io, rnn_prefix_logits,
                            topk_words, write_csv)

ROOT = Path(__file__).resolve().parent

with open(ROOT / "config.json", encoding="utf-8") as f:
    config = json.load(f)
v_out, v_in = load_vocab(ROOT / "vocab.json")
id2w = {i: w for w, i in v_out.items()}
arch = {m["tag"]: m for m in config["models"]}
dev_nll_map = {m["tag"]: m["dev_nll"] for m in config["models"]}

models = {}
for tag, m in arch.items():
    model = (FFNNLM(len(v_in), len(v_out), m=m["m"], d=m["d"], hidden=m["hidden"])
             if m["kind"] == "ffnn" else RNNLM(len(v_in), len(v_out), d=m["d"], hidden=m["hidden"]))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{tag}.pt", weights_only=True))
    model.eval()
    models[tag] = (m["kind"], model)

# 二.5 固定测试：teacher forcing，75 个有效目标
test_refs = load_cloze(ROOT / "data" / "test.csv")
assert sum(len(s) + 1 for s in test_refs) == 75

@torch.no_grad()
def ffnn_score_steps(model, sent, m):
    return [(i, " ".join(ctx), tgt,
             F.log_softmax(model(torch.tensor([ctx_ids(ctx, v_in)])), dim=-1)[0, v_out.get(tgt, v_out[UNK])].item(),
             tgt == EOS)
            for i, (ctx, tgt) in enumerate(ffnn_windows(sent, m), 1)]

@torch.no_grad()
def rnn_score_steps(model, sent):
    xs, ys = rnn_io(sent)
    xi = torch.tensor([ctx_ids(xs, v_in)])
    with torch.no_grad():
        logits, _ = model(xi)
    logp = F.log_softmax(logits[0], dim=-1)
    return [(i, " ".join(xs[:i + 1]), t, logp[i, v_out.get(t, v_out[UNK])].item(), t == EOS)
            for i, t in enumerate(ys)]

score_rows, test_rows = [], []
print("固定测试（各模型使用验证集选出的最佳参数，评价规则不变）：")
for tag, (kind, model) in models.items():
    m = arch[tag].get("m", 2)
    total, count = corpus_nll(model, kind, test_refs, v_in, v_out, m)
    assert count == 75
    nll = total / count
    test_rows.append([tag, f"{arch[tag].get('m', '-')}/{arch[tag]['d']}/{arch[tag]['hidden']}",
                      count, f"{nll:.4f}", f"{math.exp(nll):.4f}",
                      f"最佳轮次{arch[tag]['best_epoch']}, 种子{config['seed']}"])
    print(f"  {tag:8s} 测试NLL={nll:.4f}  测试PPL={math.exp(nll):.4f}"
          f"   (验证NLL={dev_nll_map[tag]:.4f})")

# 至少三句逐词评分，必须含句末步骤
picked = [test_refs[0], test_refs[1], max(test_refs, key=len)]
for si, sent in enumerate(picked, 1):
    kind, model = models["RNN_h64"]
    steps = (ffnn_score_steps(models["FFNN_m2"][1], sent, arch["FFNN_m2"]["m"]) if si == 1
             else rnn_score_steps(model, sent))
    model_name = "FFNN_m2" if si == 1 else "RNN_h64"
    sent_logp = sum(s[3] for s in steps)
    print(f"  逐词评分{si}: {' '.join(sent)} [{model_name}] 句logP={sent_logp:.4f}")
    for i, hist, tgt, lp, is_eos in steps:
        score_rows.append([si, " ".join(sent), model_name, i, hist, tgt,
                           "是" if is_eos else "否", f"{lp:.4f}"])

write_csv(ROOT / "results" / "test_evaluation.csv",
          ["model", "m_d_H", "n_tokens", "test_nll", "test_ppl", "note"], test_rows)
write_csv(ROOT / "results" / "test_scoring.csv",
          ["sentence_id", "sentence", "model", "step", "input_history", "target", "is_eos", "log_prob"],
          score_rows)

# 二.6 诊断 D01-D06
print("\nD01 空前缀:")
z_ffnn = models["FFNN_m2"][1](torch.tensor([[v_in[SOS]] * arch["FFNN_m2"]["m"]]))[0]
z_rnn, _ = rnn_prefix_logits(models["RNN_h64"][1], [], v_in)
for tag, z in (("FFNN", z_ffnn), ("RNN", z_rnn)):
    top, _ = topk_words(z, id2w, 3)
    print(f"  {tag} Top-3: " + ", ".join(f"{w}({p:.3f})" for w, p in top))
print("  两个模型都能从句首分布给出第一词，无空张量错误")

print("\nD02 OOV前缀「智能助手 正在」:")
prefix = "智能助手 正在".split()
oov = [w for w in prefix if w not in v_in]
unk_id = v_in[UNK]
print(f"  OOV词: {oov} -> 统一映射为 <unk>(输入id {unk_id})；注意其输入嵌入未经训练，映射只为统一程序行为")
for tag, (kind, model) in models.items():
    z = (ffnn_step_logits(model, prefix, v_in, arch[tag].get("m", 2)) if kind == "ffnn"
         else rnn_prefix_logits(model, prefix, v_in)[0])
    top, _ = topk_words(z, id2w, 5)
    p_unk = F.softmax(z, dim=-1)[v_out[UNK]].item()
    print(f"  {tag}: Top-5 " + ", ".join(f"{w}({p:.3f})" for w, p in top) + f" | P(<unk>)={p_unk:.4f}")

print("\nD03 FFNN(m=1) 结构性检验:")
kind1, model1 = models["FFNN_m1"]
z1 = model1(torch.tensor([ctx_ids(ffnn_ctx("学校 今天".split(), 1), v_in)]))
z2 = model1(torch.tensor([ctx_ids(ffnn_ctx("学生 今天".split(), 1), v_in)]))
diff = (z1 - z2).abs().max().item()
print(f"  「学校 今天」与「学生 今天」的输出分布最大差 = {diff:.2e}")
assert diff < 1e-8
print("  m=1 时两个前缀的窗口实际都只剩『今天』，同一模型必然输出同一分布——这是窗口机制的结构性质，与训练好坏无关")

print("\nD04 RNN 从句首处理同两前缀:")
_, rnn_m = models["RNN_h64"]
zp1, h1 = rnn_prefix_logits(rnn_m, "学校 今天".split(), v_in)
zp2, h2 = rnn_prefix_logits(rnn_m, "学生 今天".split(), v_in)
print(f"  隐状态差 max|h1-h2|={(h1 - h2).abs().max().item():.6f}, 分布差 max|z1-z2|={(zp1 - zp2).abs().max().item():.6f}")
print("  RNN 保留了「学校/学生」的区别（状态延续前缀），但状态有差不代表输出排名一定改变")

print("\nD06 最大新增词数=2 流程检查:")
words, steps, reason = generate(rnn_m, "rnn", "研究人员 正在".split(), v_in, id2w,
                                mode="greedy", max_new=2)
assert reason == "max_length" and len(words) == 2
print(f"  生成 {''.join(words)} | 新增{len(words)}词 | 停止原因={reason}（正确记录长度截断，未冒充正常句末）")

print("\nD05（仅分析，不保留错误实现）: 把每步 Top-5 概率重新归一化后展示，得到的是"
      "『前5词内部的相对比例』，不再是原词表分布中的概率：Top-5 和通常远小于 1，"
      "归一化会系统性放大这5词的概率，且丢失被截断词的真实概率信息。")

# 诊断分析表
md = ["# 诊断分析", "",
      "| 诊断项 | 观察到的输出/数值 | 原因 | 支持的结论与限制 |",
      "|---|---|---|---|",
      "| D02 | `智能助手` 映射为 <unk>，两模型正常给出 Top-5 | 词表外词统一走 <unk> 编号；其输入嵌入从未被训练 | 程序行为统一，但不代表模型理解新词；不得为多个 OOV 制造虚假差异 |",
      "| D03 | FFNN(m=1) 两前缀输出分布最大差 < 1e-8 | m=1 窗口只保留最后一词，两个前缀实际输入相同 | 固定窗口模型的结构性上下文截断；与是否训练好无关 |",
      "| D04 | RNN 隐状态差与分布差均非零 | 隐藏状态延续读入的完整前缀 | RNN 能区分两前缀，但状态不同不保证排名不同 |",
      "| D06 | max_new=2 时停止原因记录为 max_length | 未生成 </s> 达到长度上限 | 停止原因区分『正常句末』与『长度截断』，流程正确 |",
      "", "D01: 空前缀下 FFNN 补足 m 个 `<s>`、RNN 仅输入 `<s>`，均无空张量错误。",
      "D05: Top-5 归一化值不能冒充原分布概率（见运行输出中的分析）。"]
(ROOT / "results" / "diagnostic_analysis.md").write_text("\n".join(md), encoding="utf-8")
print("\ntest_evaluation.csv / test_scoring.csv / diagnostic_analysis.md 已写入 results/")
