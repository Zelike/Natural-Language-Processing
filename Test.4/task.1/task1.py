import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from neural_lm_core import (EOS, SOS, UNK, FFNNLM, RNNLM, build_vocabs, ctx_ids,
                            ffnn_step_logits, ffnn_windows, generate, rnn_io,
                            rnn_prefix_logits, sentence_loss, set_seeds, topk_words)

TOY = [
    "学校 今天 发布 通知".split(),
    "学校 明天 发布 通知".split(),
    "学生 今天 提交 报告".split(),
    "学生 明天 提交 报告".split(),
    "教师 今天 发布 作业".split(),
    "教师 明天 提交 作业".split(),
]

# 区域1：构造预测样本
v_out, v_in = build_vocabs(TOY)
id2w = {i: w for w, i in v_out.items()}
print(f"普通词表 {len(set(w for s in TOY for w in s))} 项 | 预测词表 {len(v_out)} 项 | 输入词表 {len(v_in)} 项")
print("预测词表:", " ".join(v_out))
print("输入词表:", " ".join(v_in))
assert SOS not in v_out and EOS in v_out and UNK in v_out

pairs_all = []
for sent in TOY:
    pairs_all += ffnn_windows(sent, m=2)
print(f"\nm=2 样本示例（每句 5 条，共 {len(pairs_all)} 条）：")
for ctx, tgt in pairs_all[:5]:
    print(f"  {' '.join(ctx):14s} (id {ctx_ids(ctx, v_in)}) -> {tgt} (id {v_out[tgt]})")

all_pairs = {m: [p for s in TOY for p in ffnn_windows(s, m)] for m in (1, 2, 3)}
X = {m: torch.tensor([ctx_ids(c, v_in) for c, _ in all_pairs[m]]) for m in (1, 2, 3)}
Y = {m: torch.tensor([v_out[t] for _, t in all_pairs[m]]) for m in (1, 2, 3)}
for m in (1, 2, 3):
    print(f"m={m}: 输入 {tuple(X[m].shape)}  目标 {tuple(Y[m].shape)}  每句 {len(ffnn_windows(TOY[0], m))} 个预测位置")
assert all(Y[m].shape == (30,) for m in (1, 2, 3))
assert not any(SOS in [id2w[int(i)] for i in Y[m]] for m in (1, 2, 3)), "出现 <s> 目标"
print("边界检查：30 = 6句 × (L+1)=5，目标只含普通词与 </s>，无 <s> -- 通过")

# 区域2：前馈模型、形状链与训练前分布
set_seeds(42)
ffnn = FFNNLM(n_in=len(v_in), n_out=len(v_out), m=2, d=16, hidden=32)
demo_ctx, demo_tgt = pairs_all[2]
xd = torch.tensor([ctx_ids(demo_ctx, v_in)])
e = ffnn.emb(xd)
h = torch.tanh(ffnn.hidden(e.flatten(1)))
z = ffnn.output(h)
print(f"\n形状链: 输入 {tuple(xd.shape)} -> 嵌入 {tuple(e.shape)} -> 拼接 [1, {e.numel()}] -> 隐藏 {tuple(h.shape)} -> logits {tuple(z.shape)}")
probs = F.softmax(z, dim=-1)[0]
print(f"上下文 {' '.join(demo_ctx)} 的分布概率和 = {probs.sum().item():.6f}（=1 由 softmax 保证，不代表语义正确）")


def show_top5(model, kind, prefix, tag):
    z = ffnn_step_logits(model, prefix, v_in, 2) if kind == "ffnn" else rnn_prefix_logits(model, prefix, v_in)[0]
    top, total = topk_words(z, id2w)
    print(f"{tag} 前缀「{' '.join(prefix)}」Top-5（原始概率，不归一化）：")
    for r, (w, p) in enumerate(top, 1):
        print(f"  {r}. {w:4s} p={p:.4f}")
    print(f"  完整分布概率和 = {total:.6f}")


show_top5(ffnn, "ffnn", ["学校", "今天"], "训练前")
show_top5(ffnn, "ffnn", ["学生", "今天"], "训练前")
print("随机初始化的输出与语言无关：分布只是任意参数下的均匀化噪声，Top-5 无任何语言学保证。")

# 区域3：训练、嵌入联合更新与逐词评分
emb_before = ffnn.emb.weight.detach().clone()
opt = torch.optim.Adam(ffnn.parameters(), lr=0.01)
losses = []
for epoch in range(100):
    opt.zero_grad()
    loss = F.cross_entropy(ffnn(X[2]), Y[2])
    assert torch.isfinite(loss), f"epoch {epoch} 损失非有限"
    loss.backward()
    opt.step()
    losses.append(loss.item())
print(f"\n训练 100 轮：loss {losses[0]:.4f} -> {losses[-1]:.4f}（全程有限）")
plt.figure(figsize=(6, 3.5))
plt.plot(losses)
plt.xlabel("epoch")
plt.ylabel("cross entropy")
plt.title("FFNN toy loss")
plt.tight_layout()
plt.savefig(Path(__file__).parent / "ffnn_toy_loss.png", dpi=150)

diff = (ffnn.emb.weight.detach() - emb_before).abs().max().item()
print(f"「学校」输入嵌入训练前后最大变化 = {diff:.6f}（嵌入随下一词预测目标被反向传播共同更新，不再保持随机值）")
show_top5(ffnn, "ffnn", ["学校", "今天"], "训练后")
show_top5(ffnn, "ffnn", ["学生", "今天"], "训练后")


def ffnn_score(model, sent, m=2):
    print(f"逐词评分「{' '.join(sent)}」（含句末）：")
    total = 0.0
    for ctx, tgt in ffnn_windows(sent, m):
        zz = model(torch.tensor([ctx_ids(ctx, v_in)]))
        lp = F.log_softmax(zz, dim=-1)[0, v_out[tgt]].item()
        total += lp
        print(f"  {' '.join(ctx):16s} -> {tgt:4s} logP={lp:+.4f}")
    n = len(sent) + 1
    print(f"  句 logP={total:+.4f}  NLL={-total / n:.4f}  PPL={math.exp(-total / n):.4f}")


ffnn_score(ffnn, "学校 今天 发布 通知".split())
ffnn_score(ffnn, "学校 今天 提交 报告".split())
print("新组合「学校 今天 提交 报告」获得有限概率，是因为嵌入空间中各词向量已被拉到可组合的位置，"
      "并非模型'理解'了该句；训练句概率更高只说明记忆效应。")

# 区域4：RNN 对齐、状态检查与训练
rnn_pairs = [rnn_io(s) for s in TOY]
n_targets = sum(len(y) for _, y in rnn_pairs)
print(f"\nRNN 样本：每句输入=目标长度 {len(rnn_io(TOY[0])[0])}，总有效目标 {n_targets}（=30）")
assert n_targets == 30

set_seeds(123)
rnn = RNNLM(n_in=len(v_in), n_out=len(v_out), d=16, hidden=32)
rnn.eval()
xs, ys = rnn_io(TOY[0])
xi = torch.tensor([ctx_ids(xs, v_in)])
with torch.no_grad():
    full, _ = rnn(xi)
    h = torch.zeros(1, 1, 32)
    parts = []
    for wid in xi[0]:
        out, h = rnn.rnn(rnn.emb(wid.view(1, 1)), h)
        parts.append(rnn.output(out[0, 0]))
    step_logits = torch.stack(parts)
max_diff = (full[0] - step_logits).abs().max().item()
print(f"整句一次输入 vs 逐词传递隐藏状态：逐步 logits 最大差 = {max_diff:.2e}（浮点容差内等价）")
assert max_diff < 1e-5


def rnn_state_after(model, prefix):
    with torch.no_grad():
        return rnn_prefix_logits(model, prefix, v_in)


h1, z1 = rnn_state_after(rnn, ["学校", "今天"])
h2, z2 = rnn_state_after(rnn, ["学生", "今天"])
print(f"读入「学校 今天」vs「学生 今天」后的隐藏状态差: max|h1-h2|={(h1 - h2).abs().max().item():.6f}, "
      f"分布差 max|z1-z2|={(z1 - z2).abs().max().item():.6f}")
print("（状态不同不保证输出排名不同；此处为未训练模型，仅验证状态机制区分了前缀）")

opt2 = torch.optim.Adam(rnn.parameters(), lr=0.01)
rnn.train()
rnn_losses = []
for epoch in range(100):
    epoch_loss = 0.0
    for sent in TOY:
        opt2.zero_grad()
        loss = sentence_loss(rnn, "rnn", sent, v_in, v_out, m=2)
        loss.backward()
        opt2.step()
        epoch_loss += loss.item()
    assert math.isfinite(epoch_loss)
    rnn_losses.append(epoch_loss)
print(f"RNN 训练 100 轮：句损失和 {rnn_losses[0]:.4f} -> {rnn_losses[-1]:.4f}，反向传播链路正常")
