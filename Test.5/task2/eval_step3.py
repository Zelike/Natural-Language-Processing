from __future__ import annotations

from retriever import CampusRetriever, RetrievedChunk


def print_hits(hits: list[RetrievedChunk]) -> None:
    print("  评分含义：cosine_similarity = 1 - cosine_distance（L2 归一化，相似度越高/距离越小越相关）")
    for h in hits:
        excerpt = h.text.replace("\n", " ")
        if len(excerpt) > 130:
            excerpt = excerpt[:130] + "..."
        print(
            f"  Top-{h.rank} [{h.chunk_id}] sim={h.cosine_similarity:.4f} (dist={h.cosine_distance:.4f})"
            f" | {h.title} | {h.locator}"
        )
        print(f"       摘录：{excerpt}")


def main() -> None:
    retriever = CampusRetriever()

    print("\n--- 测试 A：同一业务的规范表述 vs 口语改写 ---")
    for label, q in [
        ("规范表述", "课程考核未通过后如何参加补考？"),
        ("口语改写", "这门课没过怎么办？"),
        ("口语改写2", "挂科了怎么补考？"),
    ]:
        print(f"\n[{label}] 原问题：{q}")
        print_hits(retriever.search(q, top_k=3))

    print("\n--- 测试 B：部门办公室电话 vs 业务科室电话 ---")
    for q in ["教务处电话是多少？", "补考课程漏排了找谁联系，电话是多少？"]:
        print(f"\n原问题：{q}")
        print_hits(retriever.search(q, top_k=3))

    print("\n--- 测试 C：多轮提问条件补全与检索改写 ---")
    user_history: list[str] = []
    turns = [
        "挂科了怎么补考？",
        "我是普通全日制本科生，我问的是这份通知对应的开学补考",
        "那如果期末无故缺考还能参加吗？",
    ]
    for idx, query in enumerate(turns, 1):
        rw, hits = retriever.search_with_history(query, user_history=user_history, top_k=3)
        print(f"\n[第 {idx} 轮] 用户输入：{query}")
        print(f"  已确认条件：{rw.conditions.to_summary()}")
        print(f"  实际检索问句：{rw.rewritten_query}")
        print(f"  是否需追问：{rw.needs_clarification} -> {rw.clarification_question}")
        print_hits(hits)
        user_history.append(query)


if __name__ == "__main__":
    main()
