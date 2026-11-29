import nbformat
from nbclient import NotebookClient
from pathlib import Path

NB_NAME = "NLP实验4_神经语言模型_2429020009_荆文泽.ipynb"

MD, CODE = "markdown", "code"
cells = []


def md(src):
    cells.append(nbformat.v4.new_markdown_cell(src))


def code(src):
    cells.append(nbformat.v4.new_code_cell(src))


md("""# 实验4：神经语言模型的构建与中文短句续写

- **环境**：`Python 3.10.21` · `torch 2.14.0+cpu` · CPU（AMD 平台）
- **随机种子**：任务二训练/初始化 `42`，任务一 RNN `123`，温度采样 `7 / 17 / 27`
- **组织**：核心机器（双词表、样本构造、FFNN/RNN、token 加权评估、贪心/温度生成）统一在 `neural_lm_core.py`，任务脚本位于 `task.1/`、`task.2/`；本 Notebook 按指导书独立实践区域 1–10 与提高任务汇总全部运行输出
- **数据**：复用实验3 `train.txt`(72句) / `dev.csv`(12题) / `test.csv`(12题)，本地副本位于 `task.2/data/`""")

md("""## 任务一：神经语言模型的理论到实现

### 1.1 子任务1：构造预测样本（区域1）

区分三套词表：普通词表只由训练文本建立；预测词表 = 普通词 + `</s>` + `<unk>`；输入词表 = 预测词表 + `<s>`。两套编号独立，同编号不保证同词。""")

code("""import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

import math
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from neural_lm_core import (EOS, SOS, UNK, FFNNLM, FFNNLMDirect, RNNLM, build_vocabs,
                            ctx_ids, ffnn_step_logits, ffnn_windows, generate,
                            rnn_io, rnn_prefix_logits, sentence_loss, set_seeds,
                            topk_words, train_model, write_csv)

T1 = Path("task.1")
TOY = ["学校 今天 发布 通知".split(), "学校 明天 发布 通知".split(),
       "学生 今天 提交 报告".split(), "学生 明天 提交 报告".split(),
       "教师 今天 发布 作业".split(), "教师 明天 提交 作业".split()]

v_out, v_in = build_vocabs(TOY)
id2w = {i: w for w, i in v_out.items()}
print(f"普通词表 {len(set(w for s in TOY for w in s))} 项 | 预测词表 {len(v_out)} 项 | 输入词表 {len(v_in)} 项")
print("预测词表:", " ".join(v_out))
print("输入词表:", " ".join(v_in))
assert SOS not in v_out and EOS in v_out and UNK in v_out

pairs_all = [p for s in TOY for p in ffnn_windows(s, m=2)]
print(f"\\nm=2 样本示例（每句 5 条，共 {len(pairs_all)} 条）：")
for ctx, tgt in pairs_all[:5]:
    print(f"  {' '.join(ctx):14s} (id {ctx_ids(ctx, v_in)}) -> {tgt} (id {v_out[tgt]})")

all_pairs = {m: [p for s in TOY for p in ffnn_windows(s, m)] for m in (1, 2, 3)}
X = {m: torch.tensor([ctx_ids(c, v_in) for c, _ in all_pairs[m]]) for m in (1, 2, 3)}
Y = {m: torch.tensor([v_out[t] for _, t in all_pairs[m]]) for m in (1, 2, 3)}
for m in (1, 2, 3):
    print(f"m={m}: 输入 {tuple(X[m].shape)}  目标 {tuple(Y[m].shape)}  每句 {len(ffnn_windows(TOY[0], m))} 个预测位置")
assert all(Y[m].shape == (30,) for m in (1, 2, 3))
assert not any(SOS in [id2w[int(i)] for i in Y[m]] for m in (1, 2, 3)), "出现 <s> 目标"
print("边界检查：30 = 6句 × (L+1)=5，目标只含普通词与 </s>，无 <s> -- 通过")""")

md("""### 1.2 子任务2：前馈模型与训练前分布（区域2）

输出层大小等于预测词表 12，不含输入专用 `<s>`。""")

code("""set_seeds(42)
ffnn = FFNNLM(n_in=len(v_in), n_out=len(v_out), m=2, d=16, hidden=32)
demo_ctx, demo_tgt = pairs_all[2]
xd = torch.tensor([ctx_ids(demo_ctx, v_in)])
e = ffnn.emb(xd)
h = torch.tanh(ffnn.hidden(e.flatten(1)))
z = ffnn.output(h)
print(f"形状链: 输入 {tuple(xd.shape)} -> 嵌入 {tuple(e.shape)} -> 拼接 [1, {e.numel()}] -> 隐藏 {tuple(h.shape)} -> logits {tuple(z.shape)}")
probs = F.softmax(z, dim=-1)[0]
print(f"上下文 {' '.join(demo_ctx)} 的分布概率和 = {probs.sum().item():.6f}（=1 由 softmax 保证，不代表语义正确）")


def show_top5(model, kind, prefix, tag, m=2):
    zz = (ffnn_step_logits(model, prefix, v_in, m) if kind == "ffnn"
          else rnn_prefix_logits(model, prefix, v_in)[0])
    top, total = topk_words(zz, id2w)
    print(f"{tag} 前缀「{' '.join(prefix)}」Top-5（完整词表原始概率，不归一化）：")
    for r, (w, p) in enumerate(top, 1):
        print(f"  {r}. {w:4s} p={p:.4f}")
    print(f"  完整分布概率和 = {total:.6f}")


show_top5(ffnn, "ffnn", ["学校", "今天"], "训练前")
show_top5(ffnn, "ffnn", ["学生", "今天"], "训练前")
print("随机初始化的输出与语言无关：分布只是任意参数下的均匀化噪声，Top-5 无任何语言学保证。")""")

md("""### 1.3 子任务3：训练与嵌入联合更新（区域3）

交叉熵直接接收 logits；小语料一次使用全部 30 个样本，学习率 0.01 训练 100 轮。""")

code("""emb_before = ffnn.emb.weight.detach().clone()
opt = torch.optim.Adam(ffnn.parameters(), lr=0.01)
losses = []
for epoch in range(100):
    opt.zero_grad()
    loss = F.cross_entropy(ffnn(X[2]), Y[2])
    assert torch.isfinite(loss), f"epoch {epoch} 损失非有限"
    loss.backward()
    opt.step()
    losses.append(loss.item())
print(f"训练 100 轮：loss {losses[0]:.4f} -> {losses[-1]:.4f}（全程有限）")

plt.figure(figsize=(6, 3.2))
plt.plot(losses)
plt.xlabel("epoch")
plt.ylabel("cross entropy")
plt.title("FFNN toy loss (m=2, d=16, H=32)")
plt.tight_layout()
plt.savefig(T1 / "ffnn_toy_loss.png", dpi=150)
plt.show()

diff = (ffnn.emb.weight.detach() - emb_before).abs().max().item()
print(f"「学校」输入嵌入训练前后最大变化 = {diff:.6f}（嵌入随下一词预测目标被反向传播联合更新，不再保持随机值）")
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
      "并非模型'理解'了该句；训练句概率更高只说明记忆效应。")""")

md("""### 1.4 子任务4：RNN 语言模型与隐状态检查（区域4）

输入/目标错开一位；每句隐藏状态置零；整句一次输入与逐词传递状态应逐位等价。""")

code("""rnn_pairs = [rnn_io(s) for s in TOY]
n_targets = sum(len(y) for _, y in rnn_pairs)
print(f"RNN 样本：每句输入=目标长度 {len(rnn_io(TOY[0])[0])}，总有效目标 {n_targets}（=30）")
assert n_targets == 30

set_seeds(123)
rnn = RNNLM(n_in=len(v_in), n_out=len(v_out), d=16, hidden=32)
rnn.eval()
xs, ys = rnn_io(TOY[0])
xi = torch.tensor([ctx_ids(xs, v_in)])
with torch.no_grad():
    full, _ = rnn(xi)
    hh = torch.zeros(1, 1, 32)
    parts = []
    for wid in xi[0]:
        out, hh = rnn.rnn(rnn.emb(wid.view(1, 1)), hh)
        parts.append(rnn.output(out[0, 0]))
    step_logits_t = torch.stack(parts)
max_diff = (full[0] - step_logits_t).abs().max().item()
print(f"整句一次输入 vs 逐词传递隐藏状态：逐步 logits 最大差 = {max_diff:.2e}（浮点容差内等价）")
assert max_diff < 1e-5

zp1, hp1 = rnn_prefix_logits(rnn, ["学校", "今天"], v_in)
zp2, hp2 = rnn_prefix_logits(rnn, ["学生", "今天"], v_in)
print(f"读入「学校 今天」vs「学生 今天」后的隐藏状态差: max|h1-h2|={(hp1 - hp2).abs().max().item():.6f}, "
      f"分布差 max|z1-z2|={(zp1 - zp2).abs().max().item():.6f}")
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
print(f"RNN 训练 100 轮：句损失和 {rnn_losses[0]:.4f} -> {rnn_losses[-1]:.4f}，反向传播链路正常")""")

md("""<br>

### 1.5 任务一实测记录表

| 观察对象 | 实测结果 |
|---|---|
| 词表 / 样本 | 普通词 10 项、预测词表 12 项、输入词表 13 项；m=2 共 30 条窗口样本，目标 `[30]` 无 `<s>` |
| m 变化的形状 | m=1/2/3 输入分别为 `[30,1] / [30,2] / [30,3]`，目标均为 `[30]`（每句 L+1=5 个预测位置） |
| 形状链 | `[1,2] → [1,2,16] → [1,32] → [1,32] → [1,12]`，分布概率和 = 1.000000 |
| 训练前 Top-5 | 近均匀噪声（各项约 0.09–0.12），与语言无关 |
| 训练后 Top-5 | 「学校 今天」→ 发布 0.9988；「学生 今天」→ 提交 0.9961 |
| 损失与嵌入 | loss 2.5267 → 0.4534（有限）；「学校」嵌入最大变化 0.446124（联合更新） |
| 逐词评分 | 训练句 PPL 1.6469 vs 新组合 8.6817：新组合获有限概率 ≠ 理解句子 |
| RNN 等价性 | 整句 vs 逐步 logits 最大差 1.0e-07（< 1e-5） |
| RNN 状态 | 「学校 今天」vs「学生 今天」状态差 0.174、分布差 0.473（未训练即区分前缀） |
| RNN 训练 | 句损失和 15.10 → 2.22，BPTT 链路正常 |""")

md("""## 任务二：中文下一词推荐与短句续写项目

### 2.1 子任务1：读取已有数据并建立评价集（区域5）

dev/test 每题用 `answer` 对应选项填入唯一空位得到参考句；只作被评价文本，不参与训练。""")

code("""import csv
import json

from neural_lm_core import load_cloze, load_train, save_vocab

T2 = Path("task.2")
train = load_train(T2 / "data" / "train.txt")
dev = load_cloze(T2 / "data" / "dev.csv")
test_refs = load_cloze(T2 / "data" / "test.csv")
n_words = sum(len(s) for s in train)
assert len(train) == 72 and len(dev) == 12 and len(test_refs) == 12
assert n_words + len(train) == 430
assert sum(len(s) + 1 for s in dev) == 74
assert sum(len(s) + 1 for s in test_refs) == 75

v_out, v_in = build_vocabs(train)
id2w = {i: w for w, i in v_out.items()}
assert len(v_out) == 143 and len(v_in) == 144
save_vocab(T2 / "vocab.json", v_out, v_in)

with open(T2 / "data" / "dev.csv", encoding="utf-8-sig") as f:
    raw_dev = next(csv.DictReader(f))
filled = raw_dev["sentence"].replace("____", raw_dev["option_" + raw_dev["answer"]])
print(f"数据核验: 训练72句/{n_words}词次/{len(v_out) - 2}种词, 预测目标 430(训练)/74(验证)/75(测试), 词表 143/144")
print(f"填空构造示例: 「{raw_dev['sentence']}」 answer={raw_dev['answer']} -> 「{filled}」")
print(f"验证参考句示例: {' '.join(dev[0])}")""")

md("""### 2.2 子任务2：训练两个模型并按验证集选取参数（区域6）

统一协议：种子 42、Adam lr=0.01、句内平均 CE、梯度范数上限 1.0、轮末按全语料词元加权评估；早停 = 验证 NLL 比参考值降低不足 1e-4 连续 10 轮即停，最多 100 轮；单因素对照为 FFNN m=1 vs m=2。""")

code("""from neural_lm_core import param_count

CONFIGS = [
    ("FFNN_m2", "ffnn", dict(m=2, d=32, hidden=64)),
    ("RNN_h64", "rnn", dict(d=32, hidden=64)),
    ("FFNN_m1", "ffnn", dict(m=1, d=32, hidden=64)),
]
results, history = [], []
for tag, kind, arch in CONFIGS:
    model, best_state, best_epoch, best_nll, rows = train_model(
        lambda a=arch: (FFNNLM(len(v_in), len(v_out), **a) if kind == "ffnn"
                        else RNNLM(len(v_in), len(v_out), **a)),
        kind, arch, train, dev, v_in, v_out, seed=42, lr=0.01, clip_norm=1.0)
    torch.save(best_state, T2 / "checkpoints" / f"{tag}.pt")
    best_row = next(r for r in rows if r[0] == best_epoch)
    results.append({"tag": tag, "kind": kind, "arch": arch, "params": param_count(model),
                    "best_epoch": best_epoch, "train_nll": best_row[1],
                    "dev_nll": best_nll, "dev_ppl": math.exp(best_nll)})
    history += [[kind, json.dumps(arch, ensure_ascii=False)] + r for r in rows]
    print(f"{tag}: 参数量 {results[-1]['params']}, 训练到第 {rows[-1][0]} 轮早停, 最佳轮次 {best_epoch}, "
          f"验证NLL {best_nll:.4f} (PPL {math.exp(best_nll):.4f})")

write_csv(T2 / "results" / "training_history.csv",
          ["kind", "arch", "epoch", "train_nll", "dev_nll", "dev_ppl", "is_best"], history)
write_csv(T2 / "results" / "model_comparison.csv",
          ["model", "m_d_H", "params", "best_epoch", "train_nll", "dev_nll", "dev_ppl", "note"],
          [[r["tag"], f"{r['arch'].get('m', '-')}/{r['arch']['d']}/{r['arch']['hidden']}",
            r["params"], r["best_epoch"], f"{r['train_nll']:.4f}", f"{r['dev_nll']:.4f}",
            f"{r['dev_ppl']:.4f}", "基础版" if r["tag"] != "FFNN_m1" else "单因素对照(m=1 vs m=2)"]
           for r in results])

base = [r for r in results if r["tag"] in ("FFNN_m2", "RNN_h64")]
best = min(r["dev_nll"] for r in base)
tied = [r for r in base if r["dev_nll"] <= best + 1e-4]
chosen = sorted(tied, key=lambda r: (r["params"], r["best_epoch"]))[0]
print(f"最终选型: {chosen['tag']}（依据: 验证NLL最低; 1e-4容差内参数少者优先, 再取较早轮次）")

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (tag, kind, arch) in zip(axes, CONFIGS):
    rows_m = [r for r in history if r[0] == kind and json.loads(r[1]) == arch]
    ax.plot([r[2] for r in rows_m], [r[3] for r in rows_m], label="train NLL")
    ax.plot([r[2] for r in rows_m], [r[4] for r in rows_m], label="dev NLL")
    ax.set_title(f"{tag}")
    ax.set_xlabel("epoch")
    ax.legend(fontsize=8)
axes[0].set_ylabel("NLL")
plt.tight_layout()
plt.savefig(T2 / "results" / "training_curves.png", dpi=150)
plt.show()""")

md("""### 2.3 子任务3：下一词推荐（区域7）

从 checkpoints 重新加载最佳参数（状态经文件传递）。FFNN 只保留最近 m 个词、左侧补 `<s>`；RNN 从零状态依次读入 `<s>` 和全部前缀，只读一遍。""")

code("""from neural_lm_core import ffnn_step_logits, load_vocab, rnn_prefix_logits

arch_by = {r["tag"]: {"kind": r["kind"], **r["arch"], "best_epoch": r["best_epoch"]} for r in results}
v_out2, v_in2 = load_vocab(T2 / "vocab.json")
assert (v_out2, v_in2) == (v_out, v_in)

models = {}
for tag in ("FFNN_m2", "RNN_h64"):
    m = arch_by[tag]
    net = (FFNNLM(len(v_in), len(v_out), m=m["m"], d=m["d"], hidden=m["hidden"])
           if m["kind"] == "ffnn" else RNNLM(len(v_in), len(v_out), d=m["d"], hidden=m["hidden"]))
    net.load_state_dict(torch.load(T2 / "checkpoints" / f"{tag}.pt", weights_only=True))
    net.eval()
    models[tag] = (m["kind"], net)

PREFIXES = [("P01", "工作人员 正在".split()), ("P02", "技术人员 正在".split()),
            ("P03", "研究人员 正在".split()), ("P04", "学生 今天".split()),
            ("P05", "学校 计划".split()), ("P06", "平台 需要".split())]
pred_rows = []
for pid, prefix in PREFIXES:
    oov = [w for w in prefix if w not in v_in]
    for tag, (kind, net) in models.items():
        zz = (ffnn_step_logits(net, prefix, v_in, arch_by[tag].get("m", 2)) if kind == "ffnn"
              else rnn_prefix_logits(net, prefix, v_in)[0])
        top, total = topk_words(zz, id2w)
        print(f"{pid} [{tag}] 前缀「{' '.join(prefix)}」 OOV:{oov if oov else '无'}")
        for r, (w, p) in enumerate(top, 1):
            print(f"    {r}. {w:8s} p={p:.4f}")
            pred_rows.append([pid, tag, " ".join(prefix), " ".join(oov) or "-", r, w, f"{p:.6f}"])
        print(f"    完整分布概率和 = {total:.6f}")
        pred_rows.append([pid, tag, " ".join(prefix), " ".join(oov) or "-", "-", "prob_sum", f"{total:.6f}"])
write_csv(T2 / "results" / "next_word_predictions.csv",
          ["prefix_id", "model", "prefix", "oov", "rank", "word", "prob"], pred_rows)""")

md("""### 2.4 子任务4：短句续写与解码对照（区域8）

贪心每步取当前最大概率词；温度采样用 $q_T=\\mathrm{softmax}(z/T)$。停止条件：生成 `</s>` 或新增满 15 词（记 `max_length`）。RNN 采用增量方式：前缀只读一次，之后每步只输入新生成的词。""")

code("""from neural_lm_core import generate

chosen_tag = chosen["tag"]
kind_c, net_c = models[chosen_tag]
gen_rows, step_rows = [], []
for pid, prefix in PREFIXES:
    for tag, (kind, net) in models.items():
        words, steps, reason = generate(net, kind, prefix, v_in, id2w, mode="greedy",
                                        m=arch_by[tag].get("m", 2))
        gen_rows.append([pid, tag, "greedy", "-", "-", "".join(words), len(words), reason])
        for s in steps:
            step_rows.append([pid, tag, "greedy", "-", "-", s["step"], s["input"], s["word"],
                              f"{s['p']:.6f}", "-"])
        print(f"{pid} [{tag}] 贪心: {''.join(words)} | 新增{len(words)}词 停止:{reason}")

for temp in (0.7, 1.0, 1.3):
    for seed in (7, 17, 27):
        words, steps, reason = generate(net_c, kind_c, "研究人员 正在".split(), v_in, id2w,
                                        mode="sample", temperature=temp, seed=seed,
                                        m=arch_by[chosen_tag].get("m", 2))
        gen_rows.append(["P03", chosen_tag, "temperature", temp, seed, "".join(words), len(words), reason])
        for s in steps:
            step_rows.append(["P03", chosen_tag, "temperature", temp, seed, s["step"], s["input"],
                              s["word"], f"{s['p']:.6f}", f"{s['q_T']:.6f}"])
        print(f"P03 [{chosen_tag}] T={temp} seed={seed}: {''.join(words)} | 新增{len(words)}词 停止:{reason}")

assert len(gen_rows) == 21 and all(r[7] in ("eos", "max_length") for r in gen_rows)
write_csv(T2 / "results" / "generations.csv",
          ["prefix_id", "model", "strategy", "temperature", "seed", "text", "new_words", "stop_reason"],
          gen_rows)
write_csv(T2 / "results" / "generation_steps.csv",
          ["prefix_id", "model", "strategy", "temperature", "seed", "step", "input", "word", "p", "q_T"],
          step_rows)
print(f"生成记录 {len(gen_rows)} 条（12 贪心 + 9 温度采样），逐步日志 {len(step_rows)} 条，均写入 results/")
print("观察：贪心续写多为 3 词即正常句末；温度采样在同种子下 T=1.3 才出现分布翻转与劣化搭配（如'及时故障'），"
      "单次采样差异不能证明某个温度普遍更好")""")

md("""### 2.5 子任务5：固定模型后进行测试（区域9）

各模型使用验证集选出的最佳参数，teacher forcing 逐步预测真实下一词；总有效目标 75。""")

code("""from neural_lm_core import corpus_nll

dev_nll_map = {r["tag"]: r["dev_nll"] for r in results}


@torch.no_grad()
def ffnn_score_steps(net, sent, m):
    return [(i, " ".join(ctx), tgt,
             F.log_softmax(net(torch.tensor([ctx_ids(ctx, v_in)])), dim=-1)[0, v_out.get(tgt, v_out[UNK])].item(),
             tgt == EOS)
            for i, (ctx, tgt) in enumerate(ffnn_windows(sent, m), 1)]


@torch.no_grad()
def rnn_score_steps(net, sent):
    xs, ys = rnn_io(sent)
    logits, _ = net(torch.tensor([ctx_ids(xs, v_in)]))
    logp = F.log_softmax(logits[0], dim=-1)
    return [(i, " ".join(xs[:i + 1]), t, logp[i, v_out.get(t, v_out[UNK])].item(), t == EOS)
            for i, t in enumerate(ys)]


test_rows, score_rows = [], []
print("固定测试（各模型使用验证集选出的最佳参数，评价规则不变）:")
nets_all = dict(models)
for tag in ("FFNN_m1",):
    m = arch_by[tag]
    net = FFNNLM(len(v_in), len(v_out), m=m["m"], d=m["d"], hidden=m["hidden"])
    net.load_state_dict(torch.load(T2 / "checkpoints" / f"{tag}.pt", weights_only=True))
    net.eval()
    nets_all[tag] = (m["kind"], net)

for tag, (kind, net) in nets_all.items():
    m = arch_by[tag].get("m", 2)
    total, count = corpus_nll(net, kind, test_refs, v_in, v_out, m)
    assert count == 75
    nll = total / count
    test_rows.append([tag, f"{arch_by[tag].get('m', '-')}/{arch_by[tag]['d']}/{arch_by[tag]['hidden']}",
                      count, f"{nll:.4f}", f"{math.exp(nll):.4f}", f"最佳轮次{arch_by[tag]['best_epoch']}, 种子42"])
    print(f"  {tag:8s} 测试NLL={nll:.4f}  测试PPL={math.exp(nll):.4f}   (验证NLL={dev_nll_map[tag]:.4f})")

picked = [test_refs[0], test_refs[1], max(test_refs, key=len)]
for si, sent in enumerate(picked, 1):
    model_name = "FFNN_m2" if si == 1 else "RNN_h64"
    kind_s, net_s = nets_all[model_name]
    steps = (ffnn_score_steps(net_s, sent, arch_by["FFNN_m2"]["m"]) if si == 1
             else rnn_score_steps(net_s, sent))
    sent_logp = sum(s[3] for s in steps)
    print(f"  逐词评分{si}: {' '.join(sent)} [{model_name}] 句logP={sent_logp:.4f}")
    for i, hist, tgt, lp, is_eos in steps:
        score_rows.append([si, " ".join(sent), model_name, i, hist, tgt,
                           "是" if is_eos else "否", f"{lp:.4f}"])

write_csv(T2 / "results" / "test_evaluation.csv",
          ["model", "m_d_H", "n_tokens", "test_nll", "test_ppl", "note"], test_rows)
write_csv(T2 / "results" / "test_scoring.csv",
          ["sentence_id", "sentence", "model", "step", "input_history", "target", "is_eos", "log_prob"],
          score_rows)
print("三个测试 PPL 差距不大且与验证排名不完全一致：测试集仅 12 句，不据此断言某种架构普遍更强")""")

md("""### 2.6 子任务6：边界、未登录词与上下文诊断（区域10）

至少三项分析，必须包含 D02、D03。""")

code("""from neural_lm_core import ffnn_ctx

print("D01 空前缀:")
z_ffnn = nets_all["FFNN_m2"][1](torch.tensor([[v_in[SOS]] * arch_by["FFNN_m2"]["m"]]))[0]
z_rnn, _ = rnn_prefix_logits(nets_all["RNN_h64"][1], [], v_in)
for tag, zz in (("FFNN", z_ffnn), ("RNN", z_rnn)):
    top, _ = topk_words(zz, id2w, 3)
    print(f"  {tag} Top-3: " + ", ".join(f"{w}({p:.3f})" for w, p in top))
print("  两个模型都能从句首分布给出第一词，无空张量错误")

print("\\nD02 OOV前缀「智能助手 正在」:")
prefix = "智能助手 正在".split()
oov = [w for w in prefix if w not in v_in]
print(f"  OOV词: {oov} -> 统一映射为 <unk>(输入id {v_in[UNK]})；其输入嵌入未经训练，映射只为统一程序行为")
for tag, (kind, net) in nets_all.items():
    zz = (ffnn_step_logits(net, prefix, v_in, arch_by[tag].get("m", 2)) if kind == "ffnn"
          else rnn_prefix_logits(net, prefix, v_in)[0])
    top, _ = topk_words(zz, id2w, 5)
    p_unk = F.softmax(zz, dim=-1)[v_out[UNK]].item()
    print(f"  {tag}: Top-5 " + ", ".join(f"{w}({p:.3f})" for w, p in top) + f" | P(<unk>)={p_unk:.4f}")

print("\\nD03 FFNN(m=1) 结构性检验:")
kind1, net1 = nets_all["FFNN_m1"]
zz1 = net1(torch.tensor([ctx_ids(ffnn_ctx("学校 今天".split(), 1), v_in)]))
zz2 = net1(torch.tensor([ctx_ids(ffnn_ctx("学生 今天".split(), 1), v_in)]))
diff03 = (zz1 - zz2).abs().max().item()
print(f"  「学校 今天」与「学生 今天」的输出分布最大差 = {diff03:.2e}")
assert diff03 < 1e-8
print("  m=1 时两个前缀的窗口实际都只剩『今天』，同一模型必然输出同一分布——窗口机制的结构性质，与训练好坏无关")

print("\\nD04 RNN 从句首处理同两前缀:")
zp1, hp1 = rnn_prefix_logits(nets_all["RNN_h64"][1], "学校 今天".split(), v_in)
zp2, hp2 = rnn_prefix_logits(nets_all["RNN_h64"][1], "学生 今天".split(), v_in)
print(f"  隐状态差 max|h1-h2|={(hp1 - hp2).abs().max().item():.6f}, 分布差 max|z1-z2|={(zp1 - zp2).abs().max().item():.6f}")
print("  RNN 保留「学校/学生」区别（状态延续前缀），但状态有差不代表输出排名一定改变")

print("\\nD06 最大新增词数=2 流程检查:")
words6, steps6, reason6 = generate(nets_all["RNN_h64"][1], "rnn", "研究人员 正在".split(),
                                   v_in, id2w, mode="greedy", max_new=2)
assert reason6 == "max_length" and len(words6) == 2
print(f"  生成 {''.join(words6)} | 新增{len(words6)}词 | 停止原因={reason6}（正确记录长度截断，未冒充正常句末）")

print("\\nD05（仅分析，不保留错误实现）: 把每步 Top-5 概率重新归一化后展示，得到的是前5词内部相对比例，"
      "不再是原词表分布中的概率：Top-5 和通常远小于 1，归一化会系统性放大这5词的概率并丢失截断词的真实概率。")

diag_md = ["# 诊断分析", "",
           "| 诊断项 | 观察到的输出/数值 | 原因 | 支持的结论与限制 |",
           "|---|---|---|---|",
           "| D02 | `智能助手` 映射为 <unk>，两模型正常给出 Top-5 | 词表外词统一走 <unk> 编号；其输入嵌入从未被训练 | 程序行为统一，但不代表模型理解新词；不得为多个 OOV 制造虚假差异 |",
           "| D03 | FFNN(m=1) 两前缀输出分布最大差 < 1e-8 | m=1 窗口只保留最后一词，两个前缀实际输入相同 | 固定窗口模型的结构性上下文截断；与是否训练好无关 |",
           "| D04 | RNN 隐状态差与分布差均非零 | 隐藏状态延续读入的完整前缀 | RNN 能区分两前缀，但状态不同不保证排名不同 |",
           "| D06 | max_new=2 时停止原因记录为 max_length | 未生成 </s> 达到长度上限 | 停止原因区分『正常句末』与『长度截断』，流程正确 |",
           "", "D01: 空前缀下 FFNN 补足 m 个 `<s>`、RNN 仅输入 `<s>`，均无空张量错误。",
           "D05: Top-5 归一化值不能冒充原分布概率（见运行输出中的分析）。"]
(T2 / "results" / "diagnostic_analysis.md").write_text("\\n".join(diag_md), encoding="utf-8")
print("\\ndiagnostic_analysis.md 已写入 results/")""")

md("""<br>

### 2.7 模型比较与测试汇总表

| 模型/对照 | m / d / H | 参数量 | 最佳轮次 | 训练NLL | 验证NLL | 验证PPL | 测试NLL | 测试PPL | 选取理由 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| FFNN基础版 | 2/32/64 | 18063 | 3 | 1.4067 | 2.5150 | 12.37 | 2.1309 | 8.42 | 对照/基础 |
| RNN基础版 | —/32/64 | 20175 | 4 | 1.7411 | **2.3392** | **10.37** | 2.2464 | 9.45 | ★ 最终选型（验证NLL最低） |
| FFNN对照 | 1/32/64 | 16015 | 15 | 1.6199 | 2.3049 | 10.02 | **1.9365** | **6.93** | 单因素对照(m=1 vs m=2) |

- 三条训练曲线均出现 train 降 / dev 先降后升的过拟合分离，FFNN_m2 最佳轮仅第 3 轮
- m=1 对照在验证与测试上均优于 m=2 基础版与 RNN：小语料上更宽窗口过拟合更快
- 验证选型（RNN）≠ 测试最优（FFNN_m1）：测试集仅 12 句，不据此断言架构优劣""")

md("""## 提高任务（选做）

### 提高1：与实验3的 Bigram 基线比较

直接 import 实验3的 `NgramLanguageModel`（Bigram+加K），在同一 72 句语料、143 项预测词表与同样的参考句上计算 NLL/PPL；K 只按验证集选择。""")

code("""sys.path.insert(0, str(Path.cwd().parent / "Test.3" / "实验3_统计语言模型" / "task2"))
from lm_core import NgramLanguageModel

lm = NgramLanguageModel(train)


def ngram_nll(sents, k):
    total = sum(-lm.score_sentence(s, "bigram", k=k) for s in sents)
    return total / sum(len(s) + 1 for s in sents)


rows_k = [{"k": k, "dev_nll": ngram_nll(dev, k)} for k in (1.0, 0.5, 0.1, 0.05, 0.01)]
best_k = min(rows_k, key=lambda r: r["dev_nll"])["k"]
for r in rows_k:
    print(f"  k={r['k']:<5} 验证NLL={r['dev_nll']:.4f} (PPL {math.exp(r['dev_nll']):.4f})"
          + ("  <- 选定" if r["k"] == best_k else ""))
tr_b, te_b = ngram_nll(train, best_k), ngram_nll(test_refs, best_k)
print(f"Bigram+K(k={best_k}): 训练NLL={tr_b:.4f}, 验证NLL={min(r['dev_nll'] for r in rows_k):.4f}, "
      f"测试NLL={te_b:.4f}, 测试PPL={math.exp(te_b):.4f}")
write_csv(T2 / "results" / "adv_bigram_baseline.csv", ["k", "dev_nll", "dev_ppl", "is_chosen"],
          [[r["k"], f"{r['dev_nll']:.4f}", f"{math.exp(r['dev_nll']):.4f}", int(r["k"] == best_k)] for r in rows_k])
print("对照测试PPL: FFNN_m1 6.93 < Bigram 7.50 < FFNN_m2 8.42 < RNN 9.45 —— 统计基线优于两个基础版神经模型，"
      "小语料上简单模型竞争力强；缺词准确率与 PPL 口径不同，不混入同一列比较")""")

md("""### 提高2：迁移到中文缺词补全

固定模型对每题四个候选分别填入并做完整句评分（候选会影响其右侧词的预测）；并列规则沿用实验3（容差 1e-10，并列按 A 先取）。""")

code("""@torch.no_grad()
def sentence_logp(net, kind, sent, m):
    s, _ = sentence_nll_sum(net, kind, sent, v_in, v_out, m)
    return -s


from neural_lm_core import sentence_nll_sum

cloze_rows, cloze_sum = [], []
for dataset, questions in (("dev", load_cloze(T2 / "data" / "dev.csv")),
                           ("test", load_cloze(T2 / "data" / "test.csv"))):
    with open(T2 / "data" / f"{dataset}.csv", encoding="utf-8-sig") as f:
        raw_questions = list(csv.DictReader(f))
    for tag, (kind, net) in models.items():
        n_ok = n_tie = 0
        for q, raw_q in zip(questions, raw_questions):
            tokens = raw_q["sentence"].split()
            scores = {o: sentence_logp(net, kind,
                                       [raw_q[f"option_{o}"] if t == "____" else t for t in tokens],
                                       arch_by[tag].get("m", 2)) for o in "ABCD"}
            top_score = max(scores.values())
            tied_opts = [o for o in "ABCD" if scores[o] >= top_score - 1e-10]
            picked_opt = tied_opts[0]
            is_tie = len(tied_opts) > 1
            ok = int(picked_opt == raw_q["answer"])
            n_ok += ok
            n_tie += int(is_tie)
            cloze_rows.append([dataset, tag, raw_q["id"], raw_q["answer"], picked_opt,
                               int(is_tie), ok] + [f"{scores[o]:.4f}" for o in "ABCD"])
        cloze_sum.append((dataset, tag, n_ok, n_tie))
        print(f"{dataset} [{tag}]: 答对 {n_ok}/12, 并列 {n_tie} 题")
write_csv(T2 / "results" / "adv_cloze_transfer.csv",
          ["dataset", "model", "qid", "answer", "chosen", "is_tie", "correct",
           "lp_A", "lp_B", "lp_C", "lp_D"], cloze_rows)
print("注意：token 级 PPL 上 RNN 更好，全句评分迁移上 FFNN 更好——两种评价度量衡不同")""")

md("""### 提高3：变长小批量与掩码

`<pad>` 仅加入输入词表（嵌入扩为 145 行，pad 行置零且不被有效位置依赖）；目标填充用损失忽略标记 `-100`。必查项：填充前后相同有效词元的评价结果必须一致。""")

code("""from torch.nn.utils import clip_grad_norm_ as _clip

PAD_ID = len(v_in)
IGNORE = -100
rnn_pad = RNNLM(len(v_in) + 1, len(v_out), d=32, hidden=64)
sd, src = rnn_pad.state_dict(), models["RNN_h64"][1].state_dict()
with torch.no_grad():
    for k, vv in src.items():
        if k != "emb.weight":
            sd[k].copy_(vv)
    sd["emb.weight"][:PAD_ID].copy_(src["emb.weight"])
    sd["emb.weight"][PAD_ID].zero_()
rnn_pad.load_state_dict(sd)
rnn_pad.eval()


@torch.no_grad()
def rnn_token_logprobs(net, sent):
    xs, ys = rnn_io(sent)
    logits, _ = net(torch.tensor([ctx_ids(xs, v_in)]))
    logp = F.log_softmax(logits[0], dim=-1)
    return [logp[i, v_out.get(w, v_out[UNK])].item() for i, w in enumerate(ys)]


@torch.no_grad()
def batched_rnn_token_logprobs(net, sents, batch=16):
    result = []
    for i in range(0, len(sents), batch):
        chunk = sents[i:i + batch]
        t_max = max(len(s) + 1 for s in chunk)
        x = torch.full((len(chunk), t_max), PAD_ID, dtype=torch.long)
        y = torch.full((len(chunk), t_max), IGNORE, dtype=torch.long)
        for b, s in enumerate(chunk):
            ids = ctx_ids([SOS] + s, v_in)
            x[b, :len(ids)] = torch.tensor(ids)
            y[b, :len(ids)] = torch.tensor([v_out.get(w, v_out[UNK]) for w in s + [EOS]])
        logits, _ = net(x)
        logp = F.log_softmax(logits, dim=-1)
        for b, s in enumerate(chunk):
            n = len(s) + 1
            result.append([logp[b, t, y[b, t].item()].item() for t in range(n)])
    return result


per_sent = [rnn_token_logprobs(rnn_pad, s) for s in test_refs]
batched = batched_rnn_token_logprobs(rnn_pad, test_refs)
max_diff3 = max(abs(a - b) for ps, bs in zip(per_sent, batched) for a, b in zip(ps, bs))
tot_per = sum(sum(p) for p in per_sent)
tot_bat = sum(sum(b) for b in batched)
print(f"填充等价性: {sum(len(s) + 1 for s in test_refs)} 个有效词元, "
      f"逐句总logP={tot_per:.6f}, 成批总logP={tot_bat:.6f}, 逐词最大差={max_diff3:.2e}")
assert max_diff3 < 1e-5
write_csv(T2 / "results" / "adv_batch_equivalence.csv",
          ["n_tokens", "total_logp_per_sentence", "total_logp_batched", "max_token_diff"],
          [[sum(len(s) + 1 for s in test_refs), f"{tot_per:.6f}", f"{tot_bat:.6f}", f"{max_diff3:.2e}"]])

set_seeds(42)
bat_model = RNNLM(len(v_in) + 1, len(v_out), d=32, hidden=64)
with torch.no_grad():
    bat_model.emb.weight[PAD_ID].zero_()
bat_opt = torch.optim.Adam(bat_model.parameters(), lr=0.01)
import random as _rnd
for ep in range(1, 31):
    order = list(range(len(train)))
    _rnd.shuffle(order)
    bat_model.train()
    for i in range(0, len(order), 8):
        chunk = [train[j] for j in order[i:i + 8]]
        t_max = max(len(s) + 1 for s in chunk)
        x = torch.full((len(chunk), t_max), PAD_ID, dtype=torch.long)
        y = torch.full((len(chunk), t_max), IGNORE, dtype=torch.long)
        for b, s in enumerate(chunk):
            ids = ctx_ids([SOS] + s, v_in)
            x[b, :len(ids)] = torch.tensor(ids)
            y[b, :len(ids)] = torch.tensor([v_out[w] for w in s + [EOS]])
        logits, _ = bat_model(x)
        loss = F.cross_entropy(logits.reshape(-1, len(v_out)), y.reshape(-1), ignore_index=IGNORE)
        bat_opt.zero_grad()
        loss.backward()
        _clip(bat_model.parameters(), 1.0)
        bat_opt.step()
    bat_model.eval()
    dv_sum, dv_cnt = corpus_nll(bat_model, "rnn", dev, v_in, v_out, 2)
    if ep in (1, 10, 30):
        print(f"  成批训练 epoch {ep}: 验证NLL={dv_sum / dv_cnt:.4f}")
print("  FFNN 窗口定宽，多句成批无需 <pad>；成批训练路径与逐句不同，数值只验证训练有效性")""")

md("""### 提高4：截断 BPTT 与梯度裁剪

把训练句连成约 430 步的连续流（不逐句重置状态）作受控压力测试——正式评价仍在独立句上。完整 BPTT 整流一次更新；截断 BPTT 每 8 步一块，块边界断开计算图、隐藏状态数值跨块传递。""")

code("""import random

from torch.nn.utils import clip_grad_norm_

H = 64


def stream_train(full_bptt, block=8, epochs=10):
    set_seeds(42)
    net = RNNLM(len(v_in), len(v_out), d=32, hidden=64)
    opt4 = torch.optim.Adam(net.parameters(), lr=0.01)
    curves4 = []
    for ep in range(1, epochs + 1):
        order = list(range(len(train)))
        random.shuffle(order)
        pairs = []
        for i in order:
            s = train[i]
            pairs += [(v_in[a], v_out[b]) for a, b in zip([SOS] + s, s + [EOS])]
        net.train()
        hh = torch.zeros(1, 1, H)
        logits_buf, tgt_buf, norms = [], [], []
        n_updates = 0

        def update():
            nonlocal n_updates
            loss4 = F.cross_entropy(torch.stack(logits_buf), torch.tensor(tgt_buf))
            opt4.zero_grad()
            loss4.backward()
            norms.append(clip_grad_norm_(net.parameters(), 1.0).item())
            opt4.step()
            logits_buf.clear()
            tgt_buf.clear()
            n_updates += 1

        for a, b in pairs:
            out, hh = net.rnn(net.emb(torch.tensor([[a]])), hh)
            logits_buf.append(net.output(out[0, 0]))
            tgt_buf.append(b)
            if not full_bptt and len(logits_buf) == block:
                update()
                hh = hh.detach()
        if full_bptt:
            update()
        elif logits_buf:
            update()
            hh = hh.detach()
        assert n_updates == (1 if full_bptt else math.ceil(len(pairs) / block))
        net.eval()
        dv_sum, dv_cnt = corpus_nll(net, "rnn", dev, v_in, v_out, 2)
        curves4.append([ep, dv_sum / dv_cnt, n_updates, sum(norms) / len(norms), max(norms)])
    return curves4


curves_full = stream_train(full_bptt=True)
curves_trunc = stream_train(full_bptt=False)
write_csv(T2 / "results" / "adv_tbptt.csv",
          ["variant", "epoch", "dev_nll", "updates", "grad_norm_mean", "grad_norm_max"],
          [["full"] + c for c in curves_full] + [["trunc8"] + c for c in curves_trunc])
plt.figure(figsize=(7, 4))
for curves, name in ((curves_full, "完整BPTT(整流一次更新)"), (curves_trunc, "截断BPTT(每8步)")):
    plt.plot([c[0] for c in curves], [c[1] for c in curves], marker="o", label=name)
plt.xlabel("epoch")
plt.ylabel("验证 NLL（正式口径）")
plt.legend()
plt.tight_layout()
plt.savefig(T2 / "results" / "adv_tbptt_curves.png", dpi=150)
plt.show()
print(f"完整BPTT:   每轮1次更新, 梯度范数 均值={curves_full[-1][3]:.2e}, 终轮验证NLL={curves_full[-1][1]:.4f}")
print(f"截断BPTT(8): 每轮{curves_trunc[-1][2]}次更新, 梯度范数 均值={curves_trunc[-1][3]:.2e} 最大={curves_trunc[-1][4]:.2e}, "
      f"终轮验证NLL={curves_trunc[-1][1]:.4f}")
print("截断只切断块边界的梯度传播路径，隐藏状态数值仍跨块传递；长路径上完整BPTT梯度衰减，更新信号弱")""")

md("""### 提高5：加入课件中的前馈输入到输出直接连接

$z = W_o h + W_d x + b$，与 FFNN_m2 同种子同协议对照，参数量变化明确。""")

code("""arch_d = dict(m=2, d=32, hidden=64)
model_d, best_state_d, best_ep_d, best_nll_d, _ = train_model(
    lambda: FFNNLMDirect(len(v_in), len(v_out), **arch_d), "ffnn", arch_d,
    train, dev, v_in, v_out, seed=42, lr=0.01, clip_norm=1.0)
torch.save(best_state_d, T2 / "checkpoints" / "FFNN_direct.pt")
model_d.eval()
te_sum_d, te_cnt_d = corpus_nll(model_d, "ffnn", test_refs, v_in, v_out, 2)
assert te_cnt_d == 75
p_direct = param_count(model_d)
print(f"FFNN+直接连接: 参数量 {p_direct} (+{p_direct - 18063}), 最佳轮 {best_ep_d}, "
      f"验证NLL={best_nll_d:.4f}, 测试NLL={te_sum_d / te_cnt_d:.4f} (PPL {math.exp(te_sum_d / te_cnt_d):.4f})")
print("对照 FFNN_m2(无直连): 参数量 18063, 最佳轮 3, 验证NLL=2.5150, 测试NLL=2.1309")
print("结论: +50% 参数在 72 句小语料上只加速过拟合（最佳轮从 3 提前到 2，验证/测试均变差），直接连接无收益")
write_csv(T2 / "results" / "adv_direct_connection.csv",
          ["model", "params", "best_epoch", "dev_nll", "test_nll", "test_ppl"],
          [["FFNN_m2(无直连)", 18063, 3, "2.5150", "2.1309", "8.4224"],
           ["FFNN_direct", p_direct, best_ep_d, f"{best_nll_d:.4f}",
            f"{te_sum_d / te_cnt_d:.4f}", f"{math.exp(te_sum_d / te_cnt_d):.4f}"]])""")

md("""<br>

### 提高6：提高任务结论表

| 提高项 | 配置 | 关键结果 | 结论与限制 |
|---|---|---|---|
| 1 Bigram基线 | k=0.01（按验证选） | 测试PPL 7.50，介于 FFNN_m1(6.93) 与 FFNN_m2(8.42)/RNN(9.45) 之间 | 小语料上统计基线竞争力强；准确率与 PPL 口径不同未混比 |
| 2 缺词补全迁移 | 固定模型全句评分 | dev 12/12(两模型)；test FFNN 12/12、RNN 10/12 | 全句评分利用右侧信息；与 token 级 PPL 排名不一致，度量衡不同 |
| 3 变长小批量 | `<pad>` 仅入输入词表 | 填充前后逐词 logP 最大差 9.5e-07 | 等价性达标；成批训练有效但路径与逐句不同 |
| 4 截断BPTT | 430步连续流，每8步 | 梯度范数 0.33(完整) vs 2.24(截断)，验证NLL 2.92 vs 2.61 | 截断限制梯度路径而非状态信息；连续流为压力测试，非正式协议 |
| 5 FFNN直连 | +9295 参数 | 验证NLL 2.5150→2.6598，最佳轮 3→2 | 小语料上仅加速过拟合，无收益 |""")

md("""## 结果分析与结论要点

1. **学习目标差异**：Skip-gram 以预测上下文学静态词向量；本实验以预测下一词同时学嵌入与输出分布，嵌入服务于语言建模而非相似度。
2. **窗口与上下文**：FFNN 拼接保留词序故区分上下文顺序，参数量随 $m$ 线性增长（每加 1 个词多 $d\\times H+H$ 与 $m\\cdot d$ 相关项）；D03 表明 m=1 时前文被结构性截断。
3. **RNN 参数共享**：各时间步共用 $W_{xh},W_{hh},b_h$；同一词的嵌入是静态查找表条目，隐藏状态是随前缀动态计算的表示。
4. **数值口径**：交叉熵直接接收 logits（内部 log-softmax 数值稳定）；NLL 必须按全数据有效词元加权平均，句均/批均再平均会扭曲比较。
5. **未见组合**：神经模型给未见组合非零概率（嵌入空间可组合），但概率大小取决于训练分布，新组合「学校 今天 提交 报告」PPL 8.68 仍显著高于训练句 1.65。
6. **过拟合**：三条曲线 train/dev 分离明显，最佳轮次 3/4/15 远早于 100 轮上限；验证选型保住的是泛化点而非最低训练损失。
7. **teacher forcing 与自由生成**：测试 PPL 在真实前缀上计算；自由生成每步把自己选的词接回输入，误差会累积，两者不可互换。
8. **温度**：$T$ 只改变采样分布的尖锐程度，变换后的 $q_T$ 不是模型分布，用它算出的"PPL"没有概率语义。
9. **架构结论范围**：RNN 验证最优但测试第三、m=1 对照测试最优——12 句测试集上的排名波动不支持"某种架构普遍更强"的结论。
10. **生成观察**：贪心续写多为训练句式复现（如 排查设备故障）；温度采样在 T=1.3 出现劣化搭配；生成训练原句说明记忆、生成新搭配说明组合能力、通顺不等于正确。""")

md("""## 复现信息

| 项 | 值 |
|---|---|
| 解释器 | `D:\\Miniconda\\envs\\nlp\\python.exe`（Python 3.10.21） |
| 依赖 | torch 2.14.0+cpu · matplotlib 3.10.9 · nbclient 执行 |
| 种子 | 训练/初始化 42（任务一 RNN 123）；温度采样 7/17/27；句序 shuffle 随 `random.seed(42)` |
| 数据 | `task.2/data/`（源自 Test.3/实验3_统计语言模型/data，train 72句 / dev 12题 / test 12题） |
| 词表 | 预测 143（141 普通词 + `</s>` + `<unk>`），输入 144（+`<s>`）；两套编号独立 |
| 检查点 | `task.2/checkpoints/{FFNN_m2,RNN_h64,FFNN_m1,FFNN_direct}.pt`（验证最佳轮 state_dict 深拷贝） |
| 结果文件 | `task.2/results/`：training_history / model_comparison / next_word_predictions / generations / diagnostic_analysis（必做五件套）＋ test_evaluation / test_scoring / generation_steps / adv_* ＋ 曲线 PNG |
| 运行方式 | `build_nb4.py` 构建并无头执行本 Notebook；单脚本按 task.1 → task2_train → task2_generate → task2_test_diag → task2_advanced 顺序可复现全部数字 |""")

nb = nbformat.v4.new_notebook(cells=cells)
nb.metadata = {
    "kernelspec": {"display_name": "Python 3.10 (nlp)", "language": "python", "name": "python3"},
    "language_info": {"name": "python", "version": "3.10.21"},
}

client = NotebookClient(nb, timeout=1800, kernel_name="python3",
                        resources={"metadata": {"path": str(Path(__file__).parent)}})
client.execute()
nbformat.write(nb, str(Path(__file__).parent / NB_NAME))
print(f"{NB_NAME} 构建并执行完成, 共 {len(cells)} cells")
