import json
import math
from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F


def scaled_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    visible: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    d_k = q.size(-1)
    scores = (q @ k.transpose(-2, -1)) / math.sqrt(d_k)
    if visible is not None:
        scores = scores.masked_fill(~visible, float("-inf"))
    attn = F.softmax(scores, dim=-1)
    hidden = attn @ v
    return attn, hidden


class TinyMLM(nn.Module):
    def __init__(self, input_vocab_size: int, output_vocab_size: int, max_len: int, d_model: int = 16):
        super().__init__()
        self.token_emb = nn.Embedding(input_vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, output_vocab_size)

    def forward(
        self,
        ids: torch.Tensor,
        visible: torch.Tensor | None = None,
        return_attn: bool = False,
    ):
        bsz, seq_len = ids.shape
        positions = torch.arange(seq_len, device=ids.device).unsqueeze(0).expand(bsz, seq_len)
        x = self.token_emb(ids) + self.pos_emb(positions)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        attn, hidden = scaled_attention(q, k, v, visible=visible)
        logits = self.out_proj(hidden)
        if return_attn:
            return hidden, logits, attn
        return hidden, logits


def mlm_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        labels.reshape(-1),
        ignore_index=-100,
    )


def main() -> None:
    results: dict = {}

    # 1. scaled_attention 手算对照与自检
    print("=" * 60)
    print("【步骤 1】scaled_attention 手算对照与自检")
    print("=" * 60)
    torch.manual_seed(42)
    x_demo = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    raw_dots = x_demo[0, 0] @ x_demo[0].T
    scaled_dots = raw_dots / math.sqrt(x_demo.size(-1))
    print("输入形状:", tuple(x_demo.shape))
    print("第一个查询的原始点积:", raw_dots.tolist())
    print("第一个查询的缩放分数:", [round(v, 6) for v in scaled_dots.tolist()])

    a, h = scaled_attention(x_demo, x_demo, x_demo)
    assert a.shape == (1, 3, 3) and h.shape == (1, 3, 2)
    torch.testing.assert_close(a.sum(-1), torch.ones_like(a.sum(-1)))
    torch.testing.assert_close(a[0, 0], torch.tensor([0.4011, 0.1978, 0.4011]), rtol=0, atol=1e-4)
    torch.testing.assert_close(h[0, 0], torch.tensor([0.8022, 0.5989]), rtol=0, atol=1e-4)

    visible_demo = torch.tensor([[[True, True, False]]])
    a_masked, _ = scaled_attention(x_demo, x_demo, x_demo, visible_demo)
    assert torch.isfinite(a_masked).all() and (a_masked[..., 2] == 0).all()
    torch.testing.assert_close(a_masked.sum(-1), torch.ones_like(a_masked.sum(-1)))

    print("数值与屏蔽检查通过。")
    print("第一个查询的注意力权重 A[0, 0]:", [round(v, 6) for v in a[0, 0].tolist()])
    print("第一个查询的上下文向量 H[0, 0]:", [round(v, 6) for v in h[0, 0].tolist()])
    print("完整注意力矩阵 A[0]:\n", a[0])

    results["step1"] = {
        "raw_dots_q0": raw_dots.tolist(),
        "scaled_dots_q0": scaled_dots.tolist(),
        "a00": a[0, 0].tolist(),
        "h00": h[0, 0].tolist(),
        "a_full": a[0].tolist(),
        "a_masked_q0": a_masked[0, 0].tolist(),
    }

    # 2. TinyMLM 与双向 / 仅左侧上下文对照
    print("\n" + "=" * 60)
    print("【步骤 2】TinyMLM 与双向 / 仅左侧上下文对照")
    print("=" * 60)
    sentences = ["小林去学校上课", "小林去医院看病", "小周在学校读书", "小周在医院上班"]
    chars = sorted(set("".join(sentences)))
    output_id = {char: i for i, char in enumerate(chars)}
    id_to_char = {i: char for char, i in output_id.items()}
    input_id = {token: i for i, token in enumerate(["[PAD]", "[MASK]", *chars])}
    width = max(map(len, sentences)) + 1

    ids = torch.full((len(sentences), width), input_id["[PAD]"], dtype=torch.long)
    labels = torch.full_like(ids, -100)
    pos = []
    masked_views = []
    for row, sentence in enumerate(sentences):
        (index,) = [i for i, char in enumerate(sentence) if char in {"学", "医"}]
        pos.append(index)
        ids[row, : len(sentence)] = torch.tensor([input_id[c] for c in sentence])
        ids[row, index] = input_id["[MASK]"]
        labels[row, index] = output_id[sentence[index]]
        masked_text = sentence[:index] + "[MASK]" + sentence[index + 1 :]
        masked_views.append(masked_text)
        print(f"  样本 {row}: {masked_text}  (位置={index}, 目标字='{sentence[index]}')")

    valid_keys = ids.ne(input_id["[PAD]"])[:, None, :]
    full_view = valid_keys.expand(-1, width, -1)
    left_view = full_view & torch.ones(width, width, dtype=torch.bool).tril()
    assert labels.ne(-100).sum().item() == 4

    torch.manual_seed(42)
    model = TinyMLM(len(input_id), len(output_id), width, d_model=16)

    model.eval()
    with torch.no_grad():
        h_full, scores = model(ids, full_view)
        h_left, _ = model(ids, left_view)

    assert h_full.shape[:2] == ids.shape and scores.shape == (*ids.shape, len(chars))
    torch.testing.assert_close(h_left[0, pos[0]], h_left[1, pos[1]], rtol=0, atol=1e-5)

    delta_full = (h_full[0, pos[0]] - h_full[1, pos[1]]).abs().max().item()
    delta_left = (h_left[0, pos[0]] - h_left[1, pos[1]]).abs().max().item()
    print(f"双向（full_view）：前两句遮字位置向量的最大绝对差 = {delta_full:.6g}")
    print(f"仅左侧（left_view）：前两句遮字位置向量的最大绝对差 = {delta_left:.6g}")

    results["step2"] = {
        "vocab_input_size": len(input_id),
        "vocab_output_size": len(output_id),
        "width": width,
        "mask_positions": pos,
        "delta_full": delta_full,
        "delta_left": delta_left,
    }

    # 3. mlm_loss 自检与训练
    print("\n" + "=" * 60)
    print("【步骤 3】mlm_loss 自检与模型训练")
    print("=" * 60)
    probe = torch.zeros(*ids.shape, len(chars), requires_grad=True)
    probe_loss = mlm_loss(probe, labels)
    torch.testing.assert_close(probe_loss.detach(), torch.tensor(math.log(len(chars))))
    probe_loss.backward()
    has_gradient = probe.grad.abs().sum(-1).gt(0)
    assert torch.equal(has_gradient, labels.ne(-100))
    print(f"mlm_loss 自检通过：均匀分布损失 = {probe_loss.item():.6f} (ln({len(chars)}) = {math.log(len(chars)):.6f})，仅 4 个有效位置有梯度。")

    seed = 0
    lr = 1e-2
    epochs = 200
    torch.manual_seed(seed)
    model = TinyMLM(len(input_id), len(output_id), width, d_model=16)

    tracked_param_name = "q_proj.weight"
    init_weights = {
        "q_proj.weight": model.q_proj.weight.detach().clone(),
        "k_proj.weight": model.k_proj.weight.detach().clone(),
        "v_proj.weight": model.v_proj.weight.detach().clone(),
        "out_proj.weight": model.out_proj.weight.detach().clone(),
    }

    def evaluate_probs(m: TinyMLM, view: torch.Tensor):
        m.eval()
        with torch.no_grad():
            _, lg, att = m(ids, view, return_attn=True)
            loss_val = mlm_loss(lg, labels).item()
            probs = F.softmax(lg, dim=-1)
            per_sent = []
            for i, s in enumerate(sentences):
                p_idx = pos[i]
                target_char = s[p_idx]
                target_id = output_id[target_char]
                target_prob = probs[i, p_idx, target_id].item()
                pred_id = probs[i, p_idx].argmax().item()
                pred_char = id_to_char[pred_id]
                pred_prob = probs[i, p_idx, pred_id].item()
                per_sent.append(
                    {
                        "sentence": s,
                        "masked": masked_views[i],
                        "target_char": target_char,
                        "target_prob": target_prob,
                        "pred_char": pred_char,
                        "pred_prob": pred_prob,
                        "attn_at_mask": att[i, p_idx].tolist(),
                    }
                )
        return loss_val, per_sent

    init_loss, init_per_sent = evaluate_probs(model, full_view)
    print(f"\n训练前（full_view）初始损失: {init_loss:.6f}")
    for row in init_per_sent:
        print(
            f"  {row['masked']} | 目标='{row['target_char']}' 概率={row['target_prob']:.4f} "
            f"| Top-1='{row['pred_char']}' ({row['pred_prob']:.4f})"
        )

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    checkpoints = {}
    model.train()
    for step in range(1, epochs + 1):
        optimizer.zero_grad()
        _, logits = model(ids, full_view)
        loss = mlm_loss(logits, labels)
        loss.backward()
        optimizer.step()
        if step in {1, 10, 25, 50, 100, 150, 200}:
            checkpoints[step] = loss.item()

    final_loss, final_per_sent = evaluate_probs(model, full_view)
    _, final_left_per_sent = evaluate_probs(model, left_view)

    weight_deltas = {
        name: (dict(model.named_parameters())[name].detach() - init_w).abs().max().item()
        for name, init_w in init_weights.items()
    }

    print(f"\n训练设置: seed={seed}, optimizer=Adam(lr={lr}), steps={epochs}, view=full_view")
    print("损失变化节点:", {k: round(v, 6) for k, v in checkpoints.items()})
    print(f"训练后（full_view）最终损失: {final_loss:.6f}")
    for row in final_per_sent:
        print(
            f"  {row['masked']} | 目标='{row['target_char']}' 概率={row['target_prob']:.6f} "
            f"| Top-1='{row['pred_char']}' ({row['pred_prob']:.6f})"
        )

    print("\n训练后若改用仅左侧（left_view）推理:")
    for row in final_left_per_sent[:2]:
        print(
            f"  {row['masked']} | 目标='{row['target_char']}' 概率={row['target_prob']:.6f} "
            f"| Top-1='{row['pred_char']}' ({row['pred_prob']:.6f})"
        )

    print("\n参数最大绝对变化（max |W_after - W_before|）:")
    for name, delta in weight_deltas.items():
        print(f"  {name}: {delta:.6f}")

    print("\n训练后前两句在 [MASK] 位置的注意力分布:")
    for i in range(2):
        tokens = list(sentences[i])
        tokens[pos[i]] = "[MASK]"
        tokens.append("[PAD]")
        weights = final_per_sent[i]["attn_at_mask"]
        pairs = ", ".join(f"{tok}:{w:.3f}" for tok, w in zip(tokens, weights))
        print(f"  句{i} ({sentences[i]}): {pairs}")

    results["step3"] = {
        "seed": seed,
        "optimizer": "Adam",
        "lr": lr,
        "steps": epochs,
        "uniform_probe_loss": probe_loss.item(),
        "init_loss": init_loss,
        "final_loss": final_loss,
        "loss_checkpoints": checkpoints,
        "init_per_sent": init_per_sent,
        "final_per_sent": final_per_sent,
        "final_left_per_sent_first2": final_left_per_sent[:2],
        "tracked_param": tracked_param_name,
        "weight_deltas": weight_deltas,
    }

    out_json = Path(__file__).parent / "task1_results.json"
    out_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n实测结果已保存至: {out_json}")


if __name__ == "__main__":
    main()
