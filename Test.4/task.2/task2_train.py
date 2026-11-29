import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from neural_lm_core import (FFNNLM, RNNLM, build_vocabs, load_cloze, load_train,
                            param_count, save_vocab, train_model, write_csv)

ROOT = Path(__file__).resolve().parent
SEED, LR, MAX_EPOCHS, CLIP, PATIENCE, IMPROVE = 42, 0.01, 100, 1.0, 10, 1e-4

train = load_train(ROOT / "data" / "train.txt")
dev = load_cloze(ROOT / "data" / "dev.csv")
test_refs = load_cloze(ROOT / "data" / "test.csv")

# 二.1 数据核验
n_words = sum(len(s) for s in train)
assert len(train) == 72 and len(dev) == 12 and len(test_refs) == 12
assert n_words + len(train) == 430
assert sum(len(s) + 1 for s in dev) == 74
assert sum(len(s) + 1 for s in test_refs) == 75
v_out, v_in = build_vocabs(train)
assert len(v_out) == 143 and len(v_in) == 144
save_vocab(ROOT / "vocab.json", v_out, v_in)
print(f"数据核验: 训练72句/{n_words}词次/{len(v_out) - 2}种词, 预测目标 430(训练)/74(验证)/75(测试), 词表 143/144, dev/test 无OOV")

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
        kind, arch, train, dev, v_in, v_out,
        seed=SEED, lr=LR, max_epochs=MAX_EPOCHS, clip_norm=CLIP,
        patience=PATIENCE, improve=IMPROVE)
    torch.save(best_state, ROOT / "checkpoints" / f"{tag}.pt")
    best_row = next(r for r in rows if r[0] == best_epoch)
    results.append({
        "tag": tag, "kind": kind, "arch": arch, "params": param_count(model),
        "best_epoch": best_epoch, "train_nll": best_row[1],
        "dev_nll": best_nll, "dev_ppl": math.exp(best_nll),
    })
    history += [[kind, json.dumps(arch, ensure_ascii=False)] + r for r in rows]
    print(f"{tag}: 训练到第 {rows[-1][0]} 轮早停, 最佳轮次 {best_epoch}, 最佳验证NLL {best_nll:.4f} (PPL {math.exp(best_nll):.4f})")

# 二.2 最终选型：验证NLL最低; 1e-4容差内参数少者优先, 再取较早轮次
base = [r for r in results if r["tag"] in ("FFNN_m2", "RNN_h64")]
best = min(r["dev_nll"] for r in base)
tied = [r for r in base if r["dev_nll"] <= best + IMPROVE]
chosen = sorted(tied, key=lambda r: (r["params"], r["best_epoch"]))[0]
print(f"\n最终选型: {chosen['tag']}（依据: 验证NLL最低; 容差1e-4内取参数更少、轮次更早者）")

write_csv(ROOT / "results" / "training_history.csv",
          ["kind", "arch", "epoch", "train_nll", "dev_nll", "dev_ppl", "is_best"], history)
write_csv(ROOT / "results" / "model_comparison.csv",
          ["model", "m_d_H", "params", "best_epoch", "train_nll", "dev_nll", "dev_ppl", "note"],
          [[r["tag"],
            f"{r['arch'].get('m', '-')}/{r['arch']['d']}/{r['arch']['hidden']}",
            r["params"], r["best_epoch"], f"{r['train_nll']:.4f}", f"{r['dev_nll']:.4f}",
            f"{r['dev_ppl']:.4f}",
            "基础版" if r["tag"] != "FFNN_m1" else "单因素对照(m=1 vs m=2)"] for r in results])

fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (tag, kind, arch) in zip(axes, CONFIGS):
    rows = [r for r in history if r[0] == kind and json.loads(r[1]) == arch]
    ax.plot([r[2] for r in rows], [r[3] for r in rows], label="train NLL")
    ax.plot([r[2] for r in rows], [r[4] for r in rows], label="dev NLL")
    ax.set_title(f"{tag} (d={arch['d']}, H={arch['hidden']})")
    ax.set_xlabel("epoch")
    ax.legend(fontsize=8)
axes[0].set_ylabel("NLL")
plt.tight_layout()
plt.savefig(ROOT / "results" / "training_curves.png", dpi=150)

config = {
    "seed": SEED, "lr": LR, "max_epochs": MAX_EPOCHS, "grad_clip": CLIP,
    "early_stop": {"patience": PATIENCE, "significant_improve": IMPROVE},
    "data": {"train": "data/train.txt", "dev": "data/dev.csv", "test": "data/test.csv",
             "origin": "Test.3/实验3_统计语言模型/data", "train_sentences": 72,
             "vocab_out": 143, "vocab_in": 144},
    "models": [{"tag": r["tag"], "kind": r["kind"], **r["arch"],
                "params": r["params"], "best_epoch": r["best_epoch"],
                "dev_nll": round(r["dev_nll"], 6)} for r in results],
    "selected": {"tag": chosen["tag"], "rule": "最低验证NLL; 1e-4容差内参数少者优先, 再取较早轮次"},
    "env": {"python": "3.10.21", "torch": __import__("torch").__version__, "device": "cpu"},
}
with open(ROOT / "config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=1)
print("\n模型比较:")
for r in results:
    print(f"  {r['tag']:8s} 参数量 {r['params']:6d}  最佳轮 {r['best_epoch']:3d}  "
          f"训练NLL {r['train_nll']:.4f}  验证NLL {r['dev_nll']:.4f}  验证PPL {r['dev_ppl']:.4f}")
