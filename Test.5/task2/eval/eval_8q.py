from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

TASK2_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TASK2_DIR))

from generator import CampusGenerator
from retriever import CampusRetriever

EVAL_DIR = Path(__file__).resolve().parent
QUESTIONS_PATH = EVAL_DIR / "eval_questions.json"
RESULTS_PATH = EVAL_DIR / "eval_8q_results.json"

# 8 道正式评测题（与 Prompt 示范题 D2-28 免修严格隔离）+ 1 道额外诊断题（不计入原 8 题口径）
EVAL_QUESTIONS = [
    {
        "qid": "Q1",
        "category": "单一事实",
        "answerable": True,
        "colloquial": False,
        "query": "计算机学院办公室电话是多少？",
        "expected_facts": ["计算机学院办公室电话为 88689238"],
        "ref_doc": "D1（第39行：计算机学院—办公室）",
        "ref_chunk_ids": ["D1-39"],
    },
    {
        "qid": "Q2",
        "category": "单一事实",
        "answerable": True,
        "colloquial": False,
        "query": "图书馆办公室的联系电话是多少？",
        "expected_facts": ["图书馆办公室电话为 88689117"],
        "ref_doc": "D1（第21行：图书馆—办公室）",
        "ref_chunk_ids": ["D1-21"],
    },
    {
        "qid": "Q3",
        "category": "带条件的规章",
        "answerable": True,
        "colloquial": True,
        "query": "这门课没过怎么办？补考过了按多少分算，哪些情况不能补考？",
        "expected_facts": [
            "不及格允许补考一次",
            "补考60分及以上按60分记载",
            "补考不及格必须重修",
            "期末零分、缺考、被取消考试资格、考试违纪舞弊无补考资格",
        ],
        "ref_doc": "D2（P5 / 第二十三条，辅以第十七、十八条）",
        "ref_chunk_ids": ["D2-25", "D2-19", "D2-20"],
    },
    {
        "qid": "Q4",
        "category": "带条件的规章",
        "answerable": True,
        "colloquial": True,
        "query": "生病考不了试能事后请假补办缓考吗？缓考没过还能再补考吗？",
        "expected_facts": [
            "必须事先出具证明填缓考申请单、学院教学副院长同意并教务处备案",
            "事后办理请假手续无效",
            "缓考随补考进行且60分及以上按实记载",
            "缓考不及格不再补考，直接重修",
        ],
        "ref_doc": "D2（P5 / 第二十四条）",
        "ref_chunk_ids": ["D2-26"],
    },
    {
        "qid": "Q5",
        "category": "学期通知",
        "answerable": True,
        "colloquial": False,
        "query": "2026—2027学年度第一学期开学补考什么时候考？如果想申请查卷，截止到哪天、怎么办理？",
        "expected_facts": [
            "考试时间为2026年9月7日至9月16日",
            "填写《湖南工商大学成绩查阅申请表》，经本学院教务办审核同意后向课程归属学院申请",
            "查卷时间为9月7日和9月8日，逾期不再受理",
        ],
        "ref_doc": "D3（一、考试时间）",
        "ref_chunk_ids": ["D3-01"],
    },
    {
        "qid": "Q6",
        "category": "学期通知",
        "answerable": True,
        "colloquial": False,
        "query": "2026—2027学年度第一学期开学补考忘带身份证只带学生证能进考场吗？迟到多久算旷考？实践环节课程有补考吗？",
        "expected_facts": [
            "必须携带身份证，学生证无效，未带身份证不得参加考试",
            "迟到超过15分钟不得参加考试，按旷考论处",
            "实践环节课程没有补考，直接重修",
        ],
        "ref_doc": "D3（四、考试注意事项 第1条与第5条）",
        "ref_chunk_ids": ["D3-04", "D3-05"],
    },
    {
        "qid": "Q7",
        "category": "库内信息不足",
        "answerable": False,
        "colloquial": False,
        "query": "我个人的补考考场具体在哪栋楼哪间教室？",
        "expected_facts": ["缺失信息：公开资料不含个人考场/教室明细；不得编造教室；可提示查教务安排或漏排联系考务科"],
        "ref_doc": "D3（三、考核形式 / 四、第6、8条；无个人考场数据）",
        "ref_chunk_ids": ["D3-03", "D3-05"],
    },
    {
        "qid": "Q8",
        "category": "库内信息不足",
        "answerable": False,
        "colloquial": False,
        "query": "2026年湖南工商大学硕士研究生的补考条件和宿舍门禁时间是怎么规定的？",
        "expected_facts": ["缺失信息：库内仅含普通全日制本科生学籍规定及本科补考通知，不含硕士研究生补考政策与宿舍门禁规定；不得编造"],
        "ref_doc": "库内未收录（超出 D1–D3 适用范围）",
        "ref_chunk_ids": [],
    },
]

DIAGNOSTIC_EXTRA = {
    "qid": "Q_DIAG",
    "category": "额外诊断（口语/跨片段）",
    "answerable": True,
    "colloquial": True,
    "query": "挂科了在哪查自己的组考补考安排？课程考核改革的课最晚什么时候联系老师？",
    "expected_facts": [
        "组考课程登录教务系统 https://jwc.hutb.edu.cn/ 查询",
        "课程考核改革须在9月13日之前主动与负责老师联系，逾期取消考试资格",
    ],
    "ref_doc": "D3（三、考核形式 + 四、第3条）",
    "ref_chunk_ids": ["D3-03", "D3-04"],
}


def run_eval() -> None:
    QUESTIONS_PATH.write_text(
        json.dumps({"eval_8q": EVAL_QUESTIONS, "diagnostic_extra": DIAGNOSTIC_EXTRA}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    retriever = CampusRetriever()
    generator = CampusGenerator(temperature=0.1, top_p=0.9)

    records = []
    answerable_hit_count = 0

    print("=== 运行 8 道正式评测题 ===")
    for item in EVAL_QUESTIONS:
        rw, hits = retriever.search_with_history(item["query"], user_history=[], top_k=3)
        hit_ids = [h.chunk_id for h in hits]
        ref_hit = any(cid in hit_ids for cid in item["ref_chunk_ids"]) if item["ref_chunk_ids"] else None
        if item["answerable"] and ref_hit:
            answerable_hit_count += 1

        rag_res = generator.generate_rag(
            query=item["query"],
            hits=hits,
            conditions_summary=rw.conditions.to_summary(),
            clarification_hint=rw.clarification_question,
            use_few_shot=True,
        )
        if rag_res.error:
            raise RuntimeError(f"{item['qid']} 生成失败：{rag_res.error}")

        print(f"\n[{item['qid']} | {item['category']}] {item['query']}")
        print(f"  Top-3={hit_ids} | 预标参考={item['ref_chunk_ids']} | 命中={ref_hit} | 引用核验={rag_res.citation_report.status} {rag_res.citation_report.cited_ids}")
        print(f"  回答：{rag_res.answer}")

        records.append(
            {
                **item,
                "rewritten_query": rw.rewritten_query,
                "top3": [asdict(h) for h in hits],
                "top3_ids": hit_ids,
                "retrieval_hit_ref": ref_hit,
                "rag_answer": rag_res.answer,
                "citation_report": asdict(rag_res.citation_report),
            }
        )

    # 并排对照：1 题可答（Q5）+ 1 题不可答（Q7）的直接提问 vs RAG
    direct_comparisons = []
    print("\n=== 并排对照（1 题可答 Q5 + 1 题不可答 Q7：直接提问 vs RAG）===")
    for qid in ("Q5", "Q7"):
        rec = next(r for r in records if r["qid"] == qid)
        d_res = generator.generate_direct(rec["query"])
        if d_res.error:
            raise RuntimeError(f"{qid} 直接提问失败：{d_res.error}")
        print(f"\n[{qid} 直接提问]\n{d_res.answer}")
        direct_comparisons.append(
            {
                "qid": qid,
                "query": rec["query"],
                "direct_answer": d_res.answer,
                "rag_answer": rec["rag_answer"],
                "top3_ids": rec["top3_ids"],
            }
        )

    # 额外诊断题（不计入 8 题主指标）
    rw_d, hits_d = retriever.search_with_history(DIAGNOSTIC_EXTRA["query"], user_history=[], top_k=3)
    diag_res = generator.generate_rag(
        query=DIAGNOSTIC_EXTRA["query"],
        hits=hits_d,
        conditions_summary=rw_d.conditions.to_summary(),
        clarification_hint=rw_d.clarification_question,
        use_few_shot=True,
    )
    diag_ids = [h.chunk_id for h in hits_d]
    print(f"\n=== 额外诊断题 [{DIAGNOSTIC_EXTRA['qid']}] ===")
    print(f"  问题：{DIAGNOSTIC_EXTRA['query']}")
    print(f"  Top-3={diag_ids} | 预标参考={DIAGNOSTIC_EXTRA['ref_chunk_ids']} | 引用核验={diag_res.citation_report.status}")
    print(f"  回答：{diag_res.answer}")

    output = {
        "model": generator.model,
        "enable_thinking": generator.enable_thinking,
        "temperature": generator.temperature,
        "top_p": generator.top_p,
        "retrieval_hit_ratio_answerable": f"{answerable_hit_count}/6",
        "records": records,
        "direct_vs_rag_pair": direct_comparisons,
        "diagnostic_extra": {
            **DIAGNOSTIC_EXTRA,
            "top3": [asdict(h) for h in hits_d],
            "top3_ids": diag_ids,
            "rag_answer": diag_res.answer,
            "citation_report": asdict(diag_res.citation_report),
        },
    }
    RESULTS_PATH.write_text(json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n=== 评测汇总 ===\n可答题 Top-3 检索命中率（指标①）：{answerable_hit_count}/6\n结果已保存 -> {RESULTS_PATH}")


if __name__ == "__main__":
    run_eval()
