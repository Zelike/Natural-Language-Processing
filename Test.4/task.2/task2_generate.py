import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from neural_lm_core import (FFNNLM, RNNLM, generate, ffnn_step_logits, load_vocab,
                            rnn_prefix_logits, topk_words, write_csv)

ROOT = Path(__file__).resolve().parent
PREFIXES = [
    ("P01", "工作人员 正在".split()),
    ("P02", "技术人员 正在".split()),
    ("P03", "研究人员 正在".split()),
    ("P04", "学生 今天".split()),
    ("P05", "学校 计划".split()),
    ("P06", "平台 需要".split()),
]

with open(ROOT / "config.json", encoding="utf-8") as f:
    config = json.load(f)
v_out, v_in = load_vocab(ROOT / "vocab.json")
id2w = {i: w for w, i in v_out.items()}
arch = {m["tag"]: m for m in config["models"]}
chosen_tag = config["selected"]["tag"]

models = {}
for tag, kind in (("FFNN_m2", "ffnn"), ("RNN_h64", "rnn")):
    a = arch[tag]
    model = (FFNNLM(len(v_in), len(v_out), m=a["m"], d=a["d"], hidden=a["hidden"])
             if kind == "ffnn" else RNNLM(len(v_in), len(v_out), d=a["d"], hidden=a["hidden"]))
    model.load_state_dict(torch.load(ROOT / "checkpoints" / f"{tag}.pt", weights_only=True))
    model.eval()
    models[tag] = (kind, model)

# 二.3 六前缀下一词 Top-5
pred_rows, print_cache = [], []
for pid, prefix in PREFIXES:
    oov = [w for w in prefix if w not in v_in]
    for tag, (kind, model) in models.items():
        z = (ffnn_step_logits(model, prefix, v_in, arch[tag].get("m", 2)) if kind == "ffnn"
             else rnn_prefix_logits(model, prefix, v_in)[0])
        top, total = topk_words(z, id2w)
        print_cache.append((pid, tag, " ".join(prefix), oov, top, total))
        for rank, (w, p) in enumerate(top, 1):
            pred_rows.append([pid, tag, " ".join(prefix), " ".join(oov) or "-", rank, w, f"{p:.6f}", f"{total:.6f}"])

for pid, tag, ptxt, oov, top, total in print_cache:
    print(f"{pid} [{tag}] 前缀「{ptxt}」 OOV:{oov if oov else '无'}")
    for r, (w, p) in enumerate(top, 1):
        print(f"    {r}. {w:8s} p={p:.4f}")
    print(f"    完整分布概率和 = {total:.6f}")
write_csv(ROOT / "results" / "next_word_predictions.csv",
          ["prefix_id", "model", "prefix", "oov", "rank", "word", "prob", "prob_sum"], pred_rows)

# 二.4 贪心续写 12 条 + 选定模型温度采样 9 条
gen_rows, step_rows = [], []
for pid, prefix in PREFIXES:
    for tag, (kind, model) in models.items():
        words, steps, reason = generate(model, kind, prefix, v_in, id2w, mode="greedy",
                                        m=arch[tag].get("m", 2))
        text = "".join(words)
        gen_rows.append([pid, tag, "greedy", "-", "-", text, len(words), reason])
        for s in steps:
            step_rows.append([pid, tag, "greedy", "-", "-", s["step"], s["input"], s["word"],
                              f"{s['p']:.6f}", "-"])
        stop = "（未生成句末）" if reason == "max_length" else ""
        print(f"{pid} [{tag}] 贪心: {text} | 新增{len(words)}词 停止:{reason}{stop}")

kind_c, model_c = models[chosen_tag]
for T in (0.7, 1.0, 1.3):
    for seed in (7, 17, 27):
        words, steps, reason = generate(model_c, kind_c, "研究人员 正在".split(), v_in, id2w,
                                        mode="sample", temperature=T, seed=seed,
                                        m=arch[chosen_tag].get("m", 2))
        text = "".join(words)
        gen_rows.append(["P03", chosen_tag, "temperature", T, seed, text, len(words), reason])
        for s in steps:
            step_rows.append(["P03", chosen_tag, "temperature", T, seed, s["step"], s["input"],
                              s["word"], f"{s['p']:.6f}", f"{s['q_T']:.6f}"])
        print(f"P03 [{chosen_tag}] T={T} seed={seed}: {text} | 新增{len(words)}词 停止:{reason}")

assert len(gen_rows) == 21 and all(r[7] in ("eos", "max_length") for r in gen_rows)
assert all(r[6] <= 15 for r in gen_rows)
write_csv(ROOT / "results" / "generations.csv",
          ["prefix_id", "model", "strategy", "temperature", "seed", "text", "new_words", "stop_reason"],
          gen_rows)
write_csv(ROOT / "results" / "generation_steps.csv",
          ["prefix_id", "model", "strategy", "temperature", "seed", "step", "input", "word", "p", "q_T"],
          step_rows)
print(f"\n生成记录 {len(gen_rows)} 条（12 贪心 + 9 温度采样），逐步日志 {len(step_rows)} 条，均写入 results/")
