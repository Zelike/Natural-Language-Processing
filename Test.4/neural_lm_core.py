import copy
import csv
import json
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import clip_grad_norm_

UNK = "<unk>"
EOS = "</s>"
SOS = "<s>"


def set_seeds(seed):
    random.seed(seed)
    torch.manual_seed(seed)


def build_vocabs(train_sents):
    # 普通词按首现顺序；预测词表=普通词+</s>+<unk>，输入词表=预测词表+<s>
    # 两套编号刻意独立，同编号不保证同词
    words = []
    for sent in train_sents:
        for w in sent:
            if w not in words:
                words.append(w)
    v_out = {w: i for i, w in enumerate(words + [EOS, UNK])}
    v_in = {w: i for i, w in enumerate([SOS] + words + [EOS, UNK])}
    return v_out, v_in


def save_vocab(path, v_out, v_in):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"out": v_out, "in": v_in}, f, ensure_ascii=False, indent=1)


def load_vocab(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    return d["out"], d["in"]


def load_train(path):
    with open(path, encoding="utf-8") as f:
        return [line.split() for line in f if line.strip()]


def load_cloze(path):
    # 用 answer 对应选项填唯一空位，得到评价参考句
    with open(path, encoding="utf-8-sig") as f:
        rows = csv.DictReader(f)
        return [r["sentence"].replace("____", r["option_" + r["answer"]]).split() for r in rows]


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def ffnn_windows(sent, m):
    # 句首补 m 个 <s>，目标为普通词+一个 </s>，每句 L+1 个预测位置
    seq = [SOS] * m + sent + [EOS]
    return [(seq[i - m:i], seq[i]) for i in range(m, len(seq))]


def rnn_io(sent):
    # 输入/目标错开一位：X=<s>+句词，Y=句词+</s>
    return [SOS] + sent, sent + [EOS]


def ctx_ids(words, v_in):
    return [v_in.get(w, v_in[UNK]) for w in words]


class FFNNLM(nn.Module):
    def __init__(self, n_in, n_out, m, d, hidden):
        super().__init__()
        self.m = m
        self.emb = nn.Embedding(n_in, d)
        self.hidden = nn.Linear(m * d, hidden)
        self.output = nn.Linear(hidden, n_out)

    def forward(self, ctx):
        # ctx [B, m] -> emb [B, m, d] -> 按词序拼接 [B, m*d] -> logits [B, n_out]
        h = torch.tanh(self.hidden(self.emb(ctx).flatten(1)))
        return self.output(h)


class RNNLM(nn.Module):
    def __init__(self, n_in, n_out, d, hidden):
        super().__init__()
        self.emb = nn.Embedding(n_in, d)
        self.rnn = nn.RNN(d, hidden, batch_first=True)
        self.output = nn.Linear(hidden, n_out)

    def forward(self, x, h0=None):
        # x [B, T] -> out [B, T, n_out]，h_n [1, B, H] 不受 batch_first 影响
        out, h_n = self.rnn(self.emb(x), h0)
        return self.output(out), h_n


class FFNNLMDirect(nn.Module):
    # 提高5：课件中的输入到输出直接连接，z = W_o·h + W_d·x + b
    def __init__(self, n_in, n_out, m, d, hidden):
        super().__init__()
        self.m = m
        self.emb = nn.Embedding(n_in, d)
        self.hidden = nn.Linear(m * d, hidden)
        self.direct = nn.Linear(m * d, n_out)
        self.output = nn.Linear(hidden, n_out)

    def forward(self, ctx):
        x = self.emb(ctx).flatten(1)
        return self.output(torch.tanh(self.hidden(x))) + self.direct(x)


def param_count(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def train_model(make_model, kind, arch_tag, train_sents, eval_sents, v_in, v_out,
                seed=42, lr=0.01, max_epochs=100, clip_norm=1.0, patience=10, improve=1e-4):
    # 统一训练协议：同种子同句序；句内平均CE；轮末按全语料词元加权评估
    set_seeds(seed)
    model = make_model()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best_nll, best_state, best_epoch = math.inf, None, -1
    ref_nll, wait, epoch = math.inf, 0, 0
    rows = []
    for epoch in range(1, max_epochs + 1):
        order = list(range(len(train_sents)))
        random.shuffle(order)
        model.train()
        for i in order:
            opt.zero_grad()
            loss = sentence_loss(model, kind, train_sents[i], v_in, v_out, arch_tag.get("m", 2))
            loss.backward()
            clip_grad_norm_(model.parameters(), clip_norm)
            opt.step()
        model.eval()
        tr_sum, tr_cnt = corpus_nll(model, kind, train_sents, v_in, v_out, arch_tag.get("m", 2))
        dv_sum, dv_cnt = corpus_nll(model, kind, eval_sents, v_in, v_out, arch_tag.get("m", 2))
        tr_nll, dv_nll = tr_sum / tr_cnt, dv_sum / dv_cnt
        is_best = dv_nll < best_nll
        if is_best:
            best_nll, best_epoch = dv_nll, epoch
            best_state = copy.deepcopy(model.state_dict())
        if dv_nll < ref_nll - improve:
            ref_nll, wait = dv_nll, 0
        else:
            wait += 1
        rows.append([epoch, tr_nll, dv_nll, math.exp(dv_nll), int(is_best)])
        if wait >= patience:
            break
    return model, best_state, best_epoch, best_nll, rows


def sentence_loss(model, kind, sent, v_in, v_out, m):
    # 句内平均交叉熵；训练句目标全在词表内，直接查号
    if kind == "ffnn":
        ctxs, tgts = zip(*ffnn_windows(sent, m))
        x = torch.tensor([ctx_ids(c, v_in) for c in ctxs])
        y = torch.tensor([v_out[w] for w in tgts])
        return F.cross_entropy(model(x), y)
    xs, ys = rnn_io(sent)
    x = torch.tensor([ctx_ids(xs, v_in)])
    y = torch.tensor([v_out[w] for w in ys])
    logits, _ = model(x)
    return F.cross_entropy(logits.squeeze(0), y)


@torch.no_grad()
def sentence_nll_sum(model, kind, sent, v_in, v_out, m):
    # 只累加有效词元负对数概率，聚合口径由调用方决定
    if kind == "ffnn":
        ctxs, tgts = zip(*ffnn_windows(sent, m))
        x = torch.tensor([ctx_ids(c, v_in) for c in ctxs])
        y = torch.tensor([v_out.get(w, v_out[UNK]) for w in tgts])
        logits = model(x)
        n = len(tgts)
    else:
        xs, ys = rnn_io(sent)
        x = torch.tensor([ctx_ids(xs, v_in)])
        y = torch.tensor([v_out.get(w, v_out[UNK]) for w in ys])
        logits, _ = model(x)
        logits = logits.squeeze(0)
        n = len(ys)
    logp = F.log_softmax(logits, dim=-1)
    return -logp.gather(1, y.unsqueeze(1)).sum().item(), n


@torch.no_grad()
def corpus_nll(model, kind, sents, v_in, v_out, m):
    # 逐句累加后再按总词元平均，不得句均后再平均
    total, count = 0.0, 0
    for sent in sents:
        s, n = sentence_nll_sum(model, kind, sent, v_in, v_out, m)
        total += s
        count += n
    return total, count


def ffnn_ctx(history, m):
    # 长度不足 m 时在左侧补 <s>，只保留最近 m 个词
    return history[-m:] if len(history) >= m else [SOS] * (m - len(history)) + history


@torch.no_grad()
def ffnn_step_logits(model, history, v_in, m):
    return model(torch.tensor([ctx_ids(ffnn_ctx(history, m), v_in)]))[0]


@torch.no_grad()
def rnn_prefix_logits(model, prefix, v_in):
    # 依次读入 <s> 和全部前缀，取最后一个输入位置的输出
    logits, h = model(torch.tensor([ctx_ids([SOS] + prefix, v_in)]))
    return logits[0, -1], h


@torch.no_grad()
def rnn_step_logits(model, word, v_in, h):
    logits, h2 = model(torch.tensor([ctx_ids([word], v_in)]), h)
    return logits[0, 0], h2


@torch.no_grad()
def topk_words(logits, id2w, k=5):
    # 完整预测词表上的原始概率；Top-k 之和必然小于 1，不重新归一化
    probs = F.softmax(logits, dim=-1)
    vals, idx = probs.topk(k)
    return [(id2w[int(i)], vals[j].item()) for j, i in enumerate(idx)], probs.sum().item()


@torch.no_grad()
def generate(model, kind, prefix, v_in, id2w_out, mode="greedy", temperature=1.0, seed=None, m=2, max_new=15):
    # RNN 采用增量方式：前缀只读一次，之后每步只输入新生成的词
    gen = torch.Generator().manual_seed(seed) if mode == "sample" else None
    steps, words = [], []
    if kind == "ffnn":
        history = list(prefix)
        for t in range(max_new):
            z = ffnn_step_logits(model, history, v_in, m)
            w, reason = _pick(z, id2w_out, mode, temperature, gen, steps, t, ffnn_ctx(history, m))
            if reason:
                return words, steps, reason
            words.append(w)
            history.append(w)
        return words, steps, "max_length"
    logits, h = rnn_prefix_logits(model, prefix, v_in)
    fed = []
    for t in range(max_new):
        input_desc = [SOS] + prefix if t == 0 else fed[-1:]
        w, reason = _pick(logits, id2w_out, mode, temperature, gen, steps, t, input_desc)
        if reason:
            return words, steps, reason
        words.append(w)
        fed.append(w)
        logits, h = rnn_step_logits(model, w, v_in, h)
    return words, steps, "max_length"


def _pick(z, id2w_out, mode, temperature, gen, steps, t, input_words):
    # 贪心只记原模型概率 p；采样另记温度分布概率 q_T，p 仍为原模型概率
    probs = F.softmax(z, dim=-1)
    if mode == "greedy":
        idx = int(probs.argmax())
        steps.append({"step": t + 1, "input": " ".join(input_words), "word": id2w_out[idx],
                      "p": probs[idx].item()})
    else:
        q = F.softmax(z / temperature, dim=-1)
        idx = int(torch.multinomial(q, 1, generator=gen))
        steps.append({"step": t + 1, "input": " ".join(input_words), "word": id2w_out[idx],
                      "p": probs[idx].item(), "q_T": q[idx].item()})
    w = id2w_out[idx]
    if w == EOS:
        return w, "eos"
    return w, None
