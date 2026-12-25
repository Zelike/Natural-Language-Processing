# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TASK1_DIR = ROOT / "task1"
TASK2_DIR = ROOT / "task2"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def run_task1() -> None:
    print("=" * 72)
    print("【任务一】预训练语言模型原理实现（scaled_attention / TinyMLM / mlm_loss）")
    print("=" * 72)
    sys.path.insert(0, str(TASK1_DIR))
    import task1 as t1

    t1.main()


def run_task2_offline() -> None:
    print("\n" + "=" * 72)
    print("【任务二】湖南工商大学校园智能问答助手（全流程离线可复现核验）")
    print("=" * 72)
    sys.path.insert(0, str(TASK2_DIR))

    # 1. 来源清单与切片抽查
    sources = json.loads((TASK2_DIR / "sources.json").read_text(encoding="utf-8"))
    chunks_path = TASK2_DIR / "data" / "chunks" / "chunks.jsonl"
    chunks = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    counts = Counter(c["doc_id"] for c in chunks)

    print("\n[步骤 1-2] 公开资料清单与切片统计")
    for s in sources:
        print(f"  {s['doc_id']} | {s['title']} | {s['url']}")
    print(f"  总切片数: {len(chunks)} | 分文档统计: {dict(counts)}")

    by_id = {c["chunk_id"]: c for c in chunks}
    for cid in ("D1-09", "D2-25"):
        c = by_id[cid]
        print(f"  抽查 [{cid}] {c['locator']} -> {c['text'][:110]}...")

    # 2. BM25 + BGE 混合检索与多轮改写
    from retriever import CampusRetriever

    print("\n[步骤 3] BM25 + BGE 混合检索与多轮条件改写")
    retriever = CampusRetriever()
    for label, q in [
        ("规范表述", "课程考核未通过后如何参加补考？"),
        ("口语改写1", "这门课没过怎么办？"),
        ("口语改写2", "挂科了怎么补考？"),
    ]:
        hits = retriever.search(q, top_k=3)
        print(f"  {label} | {q} -> {[(h.chunk_id, round(h.cosine_similarity, 4)) for h in hits]}")

    hist: list[str] = []
    for idx, q in enumerate(
        [
            "挂科了怎么补考？",
            "我是普通全日制本科生，我问的是这份通知对应的开学补考",
            "那如果期末无故缺考还能参加吗？",
        ],
        1,
    ):
        rw, hits = retriever.search_with_history(q, user_history=hist, top_k=3)
        print(f"  第 {idx} 轮改写: {rw.rewritten_query}")
        print(f"    Top-3: {[(h.chunk_id, round(h.cosine_similarity, 4), h.locator) for h in hits]}")
        hist.append(q)

    # 3. 步骤 4 对照与步骤 6 评测汇总（读取落盘实测 JSON）
    ab = json.loads((TASK2_DIR / "eval" / "step4_ablation_results.json").read_text(encoding="utf-8"))
    ev8 = json.loads((TASK2_DIR / "eval" / "eval_8q_results.json").read_text(encoding="utf-8"))
    hyb = json.loads((TASK2_DIR / "eval" / "hybrid_retest_results.json").read_text(encoding="utf-8"))

    print("\n[步骤 4] Prompt 对照实验摘要")
    exp2 = ab["exp2_zeroshot_vs_fewshot"]
    print(f"  冻结 Top-3: {[h['chunk_id'] for h in exp2['frozen_top3']]}")
    print(f"  无示范引用核验: {exp2['zero_shot']['citation_report']}")
    print(f"  有示范引用核验: {exp2['few_shot']['citation_report']}")

    print("\n[步骤 6] 8 题性能评测与诊断汇总")
    print(f"  模型: {ev8['model']} | enable_thinking={ev8['enable_thinking']} | 可答题 Top-3 命中: {ev8['retrieval_hit_ratio_answerable']}")
    for r in ev8["records"]:
        print(f"  {r['qid']} ({r['category']}) | Top-3={r['top3_ids']} | hit={r['retrieval_hit_ref']} | cite={r['citation_report']['status']}")
    diag = ev8["diagnostic_extra"]
    print(f"  额外诊断 {diag['qid']} | 目标={diag['ref_chunk_ids']} | Top-3={diag['top3_ids']} | cite={diag['citation_report']['status']}")
    st = hyb["stress_48_depts"]["full_query"]
    print(f"  检索改进对照: 8题 {hyb['eval_8q_before_dense']['hit_ratio']} -> {hyb['eval_8q_after_hybrid']['hit_ratio']}, 48部门 Top-1 {st['dense_top1']} -> {st['hybrid_top1']}")


def main() -> None:
    parser = argparse.ArgumentParser(description="NLP 实验5 综合汇总运行脚本（任务一 + 任务二）")
    parser.add_argument("--rebuild-index", action="store_true", help="重新清洗切片并重建 Chroma 向量库")
    parser.add_argument("--eval-live", action="store_true", help="调用百炼 API 重新执行步骤4与步骤6评测（需配置 DASHSCOPE_API_KEY）")
    parser.add_argument("--web", action="store_true", help="启动本地校园问答网页服务（http://127.0.0.1:8000）")
    args = parser.parse_args()

    run_task1()

    if args.rebuild_index:
        subprocess.run([sys.executable, str(TASK2_DIR / "clean_and_chunk.py")], check=True)
        subprocess.run([sys.executable, str(TASK2_DIR / "build_index.py")], check=True)

    if args.eval_live:
        if not os.environ.get("DASHSCOPE_API_KEY", "").strip():
            raise SystemExit("未检测到环境变量 DASHSCOPE_API_KEY，无法执行在线评测。")
        subprocess.run([sys.executable, str(TASK2_DIR / "eval" / "step4_ablation.py")], check=True)
        subprocess.run([sys.executable, str(TASK2_DIR / "eval" / "eval_8q.py")], check=True)

    run_task2_offline()

    if args.web:
        print("\n启动校园智能问答网页服务（Ctrl+C 停止）...")
        subprocess.run([sys.executable, str(TASK2_DIR / "web_app.py")], check=True)


if __name__ == "__main__":
    main()
