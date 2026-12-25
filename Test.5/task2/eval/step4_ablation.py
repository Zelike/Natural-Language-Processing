from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

TASK2_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TASK2_DIR))

from generator import CampusGenerator
from retriever import CampusRetriever

OUTPUT_PATH = Path(__file__).resolve().parent / "step4_ablation_results.json"


def run_ablation() -> None:
    retriever = CampusRetriever()
    generator = CampusGenerator(temperature=0.1, top_p=0.9)

    results: dict[str, object] = {
        "model": generator.model,
        "temperature": generator.temperature,
        "top_p": generator.top_p,
        "exp1_direct_vs_rag": [],
        "exp2_zeroshot_vs_fewshot": {},
    }

    # 实验 ①：同一模型与参数下，对比直接提问 vs RAG 回答
    exp1_queries = [
        "湖南工商大学2026—2027学年度第一学期开学补考如果发现课程漏排了，应该联系哪个科室、打什么电话？",
        "我是普通全日制本科生，2026—2027学年度第一学期开学补考什么时候考？如果期末无故缺考还能参加吗？",
    ]
    print("=== 实验 ①：直接提问 vs RAG 回答 ===")
    for q in exp1_queries:
        rw, hits = retriever.search_with_history(q, user_history=[], top_k=3)
        direct_res = generator.generate_direct(q)
        rag_res = generator.generate_rag(
            query=q,
            hits=hits,
            conditions_summary=rw.conditions.to_summary(),
            clarification_hint=rw.clarification_question,
            use_few_shot=True,
        )
        if direct_res.error or rag_res.error:
            raise RuntimeError(direct_res.error or rag_res.error)

        print(f"\n问题：{q}")
        print(f"Top-3：{[h.chunk_id for h in hits]}")
        print(f"[直接提问]\n{direct_res.answer}")
        print(f"[RAG + Few-shot]（核验：{rag_res.citation_report.status}，引用：{rag_res.citation_report.cited_ids}）\n{rag_res.answer}")

        results["exp1_direct_vs_rag"].append(
            {
                "query": q,
                "rewritten_query": rw.rewritten_query,
                "top3": [asdict(h) for h in hits],
                "direct_answer": direct_res.answer,
                "rag_answer": rag_res.answer,
                "citation_report": asdict(rag_res.citation_report),
            }
        )

    # 实验 ②：固定同一组 Top-3 检索片段，对比加入示范前后的引用格式与内容（测试跨主题迁移）
    q2 = "挂科了怎么补考？"
    rw2, hits2 = retriever.search_with_history(q2, user_history=[], top_k=3)
    zero_res = generator.generate_rag(
        query=q2,
        hits=hits2,
        conditions_summary=rw2.conditions.to_summary(),
        clarification_hint=rw2.clarification_question,
        use_few_shot=False,
    )
    few_res = generator.generate_rag(
        query=q2,
        hits=hits2,
        conditions_summary=rw2.conditions.to_summary(),
        clarification_hint=rw2.clarification_question,
        use_few_shot=True,
    )
    if zero_res.error or few_res.error:
        raise RuntimeError(zero_res.error or few_res.error)

    print("\n=== 实验 ②：固定 Top-3 片段，对比无示范 vs 有示范 ===")
    print(f"问题：{q2} | 固定 Top-3：{[h.chunk_id for h in hits2]}")
    print(f"[无示范 Zero-shot]（核验：{zero_res.citation_report.status}，引用：{zero_res.citation_report.cited_ids}）\n{zero_res.answer}")
    print(f"\n[有示范 Few-shot]（核验：{few_res.citation_report.status}，引用：{few_res.citation_report.cited_ids}）\n{few_res.answer}")

    results["exp2_zeroshot_vs_fewshot"] = {
        "query": q2,
        "conditions_summary": rw2.conditions.to_summary(),
        "clarification_hint": rw2.clarification_question,
        "frozen_top3": [asdict(h) for h in hits2],
        "zero_shot": {
            "answer": zero_res.answer,
            "citation_report": asdict(zero_res.citation_report),
        },
        "few_shot": {
            "answer": few_res.answer,
            "citation_report": asdict(few_res.citation_report),
        },
    }

    OUTPUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已保存实验结果 -> {OUTPUT_PATH}")


if __name__ == "__main__":
    run_ablation()
