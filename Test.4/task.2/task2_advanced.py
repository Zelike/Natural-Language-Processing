import csv
import json
import math
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
sys.path.insert(0, str(ROOT.parent.parent / "Test.3" / "实验3_统计语言模型" / "task2"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
import torch
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

from lm_core import NgramLanguageModel
from neural_lm_core import (FFNNLMDirect, FFNNLM, RNNLM, EOS, SOS, UNK, build_vocabs,
                            corpus_nll, ctx_ids, load_cloze, load_train, load_vocab,
                            param_count, rnn_io, sentence_nll_sum, set_seeds,
                            train_model, write_csv)

v_out, v_in = load_vocab(ROOT / "vocab.json")
id2w = {i: w for w, i in v_out.items()}
train = load_train(ROOT / "data" / "train.txt")
dev = load_cloze(ROOT / "data" / "dev.csv")
test_refs = load_cloze(ROOT / "data" / "test.csv")
assert sum(len(s) + 1 for s in train) == 430
assert sum(len(s) + 1 for s in dev) == 74 and sum(len(s) + 1 for s in test_refs) == 75

with open(ROOT / "config.json", encoding="utf-8") as f:
    config = json.load(f)
arch = {m["tag"]: m for m in config["models"]}

models = {}
for tag in ("FFNN_m2", "RNN_h64"):
    m = arch[tag]
    model = (FFNNLM(len(v_in), len(v_out), m=m["m"], d=m["d"], hidden=m["hidden"])
             if m["kind"] == "ffnn" else RNNLM(len(v_in), len(v_out), d=m["d"], hidden=m["hidden"]))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{tag}.pt", weights_only=True))
    model.eval()
    models[tag] = (m["kind"], model)

# 提高1：复用实验3 Bigram+K 作为统计基线，K 只按验证集选择
lm = NgramLanguageModel(train)


def ngram_nll(sents, k):
    total = sum(-lm.score_sentence(s, "bigram", k=k) for s in sents)
    n = sum(len(s) + 1 for s in sents)
    return total / n


rows = []
for k in (1.0, 0.5, 0.1, 0.05, 0.01):
    dv = ngram_nll(dev, k)
    rows.append({"k": k, "dev_nll": dv, "is_chosen": 0})
best_k = min(rows, key=lambda r: r["dev_nll"])["k"]
for r in rows:
    r["is_chosen"] = int(r["k"] == best_k)
write_csv(ROOT / "results" / "adv_bigram_baseline.csv", ["k", "dev_nll", "dev_ppl", "is_chosen"],
          [[r["k"], f"{r['dev_nll']:.4f}", f"{math.exp(r['dev_nll']):.4f}", r["is_chosen"]] for r in rows])
best_dev = next(r["dev_nll"] for r in rows if r["is_chosen"])
tr_nll, te_nll = ngram_nll(train, best_k), ngram_nll(test_refs, best_k)
print(f"提高1 Bigram+K: 选定 k={best_k}（仅按验证NLL）, 训练NLL={tr_nll:.4f}, "
      f"验证NLL={best_dev:.4f}, 测试NLL={te_nll:.4f}, 测试PPL={math.exp(te_nll):.4f}")

# 提高2：缺词补全迁移——固定模型对四候选做完整句评分
def load_questions(path):
    with open(path, encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


@torch.no_grad()
def sentence_logp(model, kind, sent, m):
    s, _ = sentence_nll_sum(model, kind, sent, v_in, v_out, m)
    return -s


TOL = 1e-10
rows, summary = [], []
for dataset, questions in (("dev", load_questions(ROOT / "data" / "dev.csv")),
                           ("test", load_questions(ROOT / "data" / "test.csv"))):
    for tag, (kind, model) in models.items():
        n_correct = n_tie = 0
        for q in questions:
            tokens = q["sentence"].split()
            scores = {}
            for opt in "ABCD":
                filled = [q[f"option_{opt}"] if t == "____" else t for t in tokens]
                scores[opt] = sentence_logp(model, kind, filled, arch[tag].get("m", 2))
            top = max(scores.values())
            tied = [o for o in "ABCD" if scores[o] >= top - TOL]
            chosen = tied[0]
            is_tie = len(tied) > 1
            correct = int(chosen == q["answer"])
            n_correct += correct
            n_tie += int(is_tie)
            rows.append([dataset, tag, q["id"], q["answer"], chosen, int(is_tie), correct]
                        + [f"{scores[o]:.4f}" for o in "ABCD"])
        summary.append((dataset, tag, n_correct, n_tie))
        print(f"提高2 {dataset} [{tag}]: 答对 {n_correct}/12, 并列 {n_tie} 题")
write_csv(ROOT / "results" / "adv_cloze_transfer.csv",
          ["dataset", "model", "qid", "answer", "chosen", "is_tie", "correct",
           "lp_A", "lp_B", "lp_C", "lp_D"], rows)

# 提高3：变长小批量与掩码（仅 RNN 需要 <pad>；FFNN 窗口定宽天然成批）
# <pad> 仅入输入词表：既有 checkpoint 扩展一行 pad 嵌入；右填充下 pad 只影响
# 其后被忽略的 pad 输出位，不进入任何有效位置的计算
PAD_ID = len(v_in)
IGNORE = -100
rnn_pad = RNNLM(len(v_in) + 1, len(v_out), d=32, hidden=64)
sd, src = rnn_pad.state_dict(), models["RNN_h64"][1].state_dict()
with torch.no_grad():
    for k, v in src.items():
        if k != "emb.weight":
            sd[k].copy_(v)
    sd["emb.weight"][:PAD_ID].copy_(src["emb.weight"])
    sd["emb.weight"][PAD_ID].zero_()
rnn_pad.load_state_dict(sd)
rnn_pad.eval()


@torch.no_grad()
def rnn_token_logprobs(model, sent):
    xs, ys = rnn_io(sent)
    logits, _ = model(torch.tensor([ctx_ids(xs, v_in)]))
    logp = F.log_softmax(logits[0], dim=-1)
    return [logp[i, v_out.get(w, v_out[UNK])].item() for i, w in enumerate(ys)]


@torch.no_grad()
def batched_rnn_token_logprobs(model, sents, batch=16):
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
        logits, _ = model(x)
        logp = F.log_softmax(logits, dim=-1)
        for b, s in enumerate(chunk):
            n = len(s) + 1
            result.append([logp[b, t, y[b, t].item()].item() for t in range(n)])
    return result


kind_r, rnn_m = models["RNN_h64"]
per_sent = [rnn_token_logprobs(rnn_pad, s) for s in test_refs]
batched = batched_rnn_token_logprobs(rnn_pad, test_refs)
max_diff = max(abs(a - b) for ps, bs in zip(per_sent, batched) for a, b in zip(ps, bs))
tot_per, tot_bat = sum(sum(p) for p in per_sent), sum(sum(b) for b in batched)
print(f"提高3 填充等价性: {sum(len(s) + 1 for s in test_refs)} 个有效词元, "
      f"逐句总logP={tot_per:.6f}, 成批总logP={tot_bat:.6f}, 逐词最大差={max_diff:.2e}")
assert max_diff < 1e-5
write_csv(ROOT / "results" / "adv_batch_equivalence.csv",
          ["n_tokens", "total_logp_per_sentence", "total_logp_batched", "max_token_diff"],
          [[sum(len(s) + 1 for s in test_refs), f"{tot_per:.6f}", f"{tot_bat:.6f}", f"{max_diff:.2e}"]])

set_seeds(42)
bat_model = RNNLM(len(v_in) + 1, len(v_out), d=32, hidden=64)
with torch.no_grad():
    bat_model.emb.weight[PAD_ID].zero_()
bat_opt = torch.optim.Adam(bat_model.parameters(), lr=0.01)
for ep in range(1, 31):
    order = list(range(len(train)))
    random.shuffle(order)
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
        clip_grad_norm_(bat_model.parameters(), 1.0)
        bat_opt.step()
    bat_model.eval()
    dv_sum, dv_cnt = corpus_nll(bat_model, "rnn", dev, v_in, v_out, 2)
    if ep in (1, 5, 10, 20, 30):
        print(f"  成批训练 epoch {ep}: 验证NLL={dv_sum / dv_cnt:.4f}")
print(f"  （逐句更新基线最佳验证NLL=2.3392，成批训练路径不同，数值只验证训练有效性）")

# 提高4：连续长流上的完整 BPTT vs 截断 BPTT(每8步)
# 为使截断产生实际效果，把训练句连成一条约430步的连续流（不逐句重置状态）；
# 这是对梯度机制的受控压力测试，正式评价仍在独立句上进行
H = 64


def stream_train(full_bptt, block=8, epochs=10):
    set_seeds(42)
    model = RNNLM(len(v_in), len(v_out), d=32, hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    curves = []
    for ep in range(1, epochs + 1):
        order = list(range(len(train)))
        random.shuffle(order)
        pairs = []
        for i in order:
            s = train[i]
            xs, ys = [SOS] + s, s + [EOS]
            pairs += [(v_in[a], v_out[b]) for a, b in zip(xs, ys)]
        model.train()
        h = torch.zeros(1, 1, H)
        logits_buf, tgt_buf, norms = [], [], []
        n_updates = 0

        def update():
            nonlocal n_updates
            loss = F.cross_entropy(torch.stack(logits_buf), torch.tensor(tgt_buf))
            opt.zero_grad()
            loss.backward()
            norms.append(clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            logits_buf.clear()
            tgt_buf.clear()
            n_updates += 1

        for a, b in pairs:
            out, h = model.rnn(model.emb(torch.tensor([[a]])), h)
            logits_buf.append(model.output(out[0, 0]))
            tgt_buf.append(b)
            if not full_bptt and len(logits_buf) == block:
                update()
                h = h.detach()
        if full_bptt:
            update()
        elif logits_buf:
            update()
            h = h.detach()
        assert n_updates == (1 if full_bptt else math.ceil(len(pairs) / block))
        model.eval()
        dv_sum, dv_cnt = corpus_nll(model, "rnn", dev, v_in, v_out, 2)
        curves.append([ep, dv_sum / dv_cnt, n_updates,
                       sum(norms) / len(norms), max(norms)])
    return curves


curves_full = stream_train(full_bptt=True)
curves_trunc = stream_train(full_bptt=False)
write_csv(ROOT / "results" / "adv_tbptt.csv",
          ["variant", "epoch", "dev_nll", "updates", "grad_norm_mean", "grad_norm_max"],
          [["full"] + c for c in curves_full] + [["trunc8"] + c for c in curves_trunc])
plt.figure(figsize=(7, 4))
for curves, name in ((curves_full, "完整BPTT(整流一次更新)"), (curves_trunc, "截断BPTT(每8步)")):
    plt.plot([c[0] for c in curves], [c[1] for c in curves], marker="o", label=name)
plt.xlabel("epoch")
plt.ylabel("验证 NLL（正式口径）")
plt.legend()
plt.tight_layout()
plt.savefig(ROOT / "results" / "adv_tbptt_curves.png", dpi=150)
print(f"提高4 完整BPTT:   每轮1次更新, 梯度范数 均值={curves_full[-1][3]:.2e} 最大={curves_full[-1][4]:.2e}, "
      f"终轮验证NLL={curves_full[-1][1]:.4f}")
print(f"提高4 截断BPTT(8): 每轮{curves_trunc[-1][2]}次更新, 梯度范数 均值={curves_trunc[-1][3]:.2e} 最大={curves_trunc[-1][4]:.2e}, "
      f"终轮验证NLL={curves_trunc[-1][1]:.4f}")
print("  截断只切断块边界的梯度传播路径，隐藏状态的数值仍跨块传递；块内信息不因截断而从状态中删除")

# 提高5：FFNN 加入课件中的输入到输出直接连接
arch_d = dict(m=2, d=32, hidden=64)
model_d, best_state, best_ep, best_nll, _ = train_model(
    lambda: FFNNLMDirect(len(v_in), len(v_out), **arch_d), "ffnn", arch_d,
    train, dev, v_in, v_out, seed=42, lr=0.01, clip_norm=1.0)
torch.save(best_state, ROOT / "checkpoints" / "FFNN_direct.pt")
model_d.eval()
te_sum, te_cnt = corpus_nll(model_d, "ffnn", test_refs, v_in, v_out, 2)
assert te_cnt == 75
p_direct = param_count(model_d)
print(f"提高5 FFNN+直接连接: 参数量 {p_direct} (+{p_direct - 18063}), 最佳轮 {best_ep}, "
      f"验证NLL={best_nll:.4f}, 测试NLL={te_sum / te_cnt:.4f} (PPL {math.exp(te_sum / te_cnt):.4f})")
write_csv(ROOT / "results" / "adv_direct_connection.csv",
          ["model", "params", "best_epoch", "train_nll", "dev_nll", "dev_ppl", "test_nll", "test_ppl"],
          [["FFNN_m2(无直连)", 18063, arch["FFNN_m2"]["best_epoch"], "", f"{arch['FFNN_m2']['dev_nll']:.4f}", "", "", ""],
           ["FFNN_direct", p_direct, best_ep, "", f"{best_nll:.4f}", f"{math.exp(best_nll):.4f}",
            f"{te_sum / te_cnt:.4f}", f"{math.exp(te_sum / te_cnt):.4f}"]])
