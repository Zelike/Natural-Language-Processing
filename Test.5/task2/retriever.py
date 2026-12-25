from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import chromadb
from sentence_transformers import SentenceTransformer

from config import (
    BGE_QUERY_INSTRUCTION,
    CHROMA_DIR,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
)


@dataclass
class RetrievedChunk:
    rank: int
    chunk_id: str
    doc_id: str
    title: str
    scope: str
    locator: str
    url: str
    text: str
    cosine_distance: float
    cosine_similarity: float


@dataclass
class DialogueConditions:
    topic: str | None = None
    student_type: str | None = None
    grade: str | None = None
    semester: str | None = None
    extra_notes: list[str] = field(default_factory=list)

    def to_summary(self) -> str:
        parts = []
        if self.student_type:
            parts.append(f"学生类别：{self.student_type}")
        if self.grade:
            parts.append(f"所在年级：{self.grade}")
        if self.semester:
            parts.append(f"适用学期/通知：{self.semester}")
        if self.topic:
            parts.append(f"核心事项：{self.topic}")
        if self.extra_notes:
            parts.append("补充条件：" + "；".join(self.extra_notes))
        return "；".join(parts) if parts else "无（用户尚未补充具体学生类别、年级或学期）"


@dataclass
class RewriteResult:
    original_query: str
    rewritten_query: str
    conditions: DialogueConditions
    needs_clarification: bool
    clarification_question: str | None = None


class MultiTurnQueryRewriter:
    TOPIC_PATTERNS: list[tuple[str, str]] = [
        (r"补考|挂科|没过|不及格|重修", "课程考核不及格与补考重修"),
        (r"缓考", "缓考办理与考核"),
        (r"免修", "课程免修申请"),
        (r"查卷|查分|成绩查阅", "成绩查阅与查卷"),
        (r"绩点|学分|成绩换算|总评", "课程成绩与绩点计算"),
        (r"休学|复学", "休学与复学"),
        (r"退学|警示", "学业警示与退学"),
        (r"转专业|转学", "转专业与转学"),
        (r"毕业|结业|学位", "毕业与结业"),
        (r"电话|联系方式|怎么联系|打给谁", "部门办公电话与联系方式"),
        (r"考场|教室|在哪考|怎么查安排", "补考考场与考试安排查询"),
    ]

    STUDENT_TYPE_PATTERNS: list[tuple[str, str]] = [
        (r"普通全日制本科|全日制本科|本科生|本科", "普通全日制本科生"),
        (r"研究生|硕士|博士", "研究生"),
        (r"专科|高职|成教|继续教育", "非普通全日制本科生"),
    ]

    GRADE_PATTERNS: list[tuple[str, str]] = [
        (r"2026\s*级|大一", "2026级（大一）"),
        (r"2025\s*级|大二", "2025级（大二）"),
        (r"2024\s*级|大三", "2024级（大三）"),
        (r"2023\s*级|大四", "2023级（大四）"),
    ]

    SEMESTER_PATTERNS: list[tuple[str, str]] = [
        (r"2026\s*[—\-－~至]\s*2027\s*学年(?:度)?第?一学期", "2026—2027学年度第一学期"),
        (r"2025\s*[—\-－~至]\s*2026\s*学年(?:度)?第?二学期", "2025—2026学年度第二学期"),
        (r"(?:这份通知|当前通知|通知里|开学通知|本学期|这学期)(?:对应的)?(?:开学)?(?:补考|缓考)?", "2026—2027学年度第一学期开学补考（缓考）通知"),
    ]

    FOLLOWUP_HINTS = (
        "我问的是", "我说的是", "补充", "我是", "就是", "那", "这份通知",
        "这个学期", "本学期", "大一", "大二", "大三", "大四", "本科", "如果", "要是",
    )

    TERM_SENSITIVE_TOPICS = {
        "课程考核不及格与补考重修",
        "缓考办理与考核",
        "成绩查阅与查卷",
        "补考考场与考试安排查询",
    }

    def extract_conditions(self, user_turns: list[str]) -> DialogueConditions:
        # 仅解析用户输入历史，绝不把模型历史回答混入检索条件
        cond = DialogueConditions()
        for msg in user_turns:
            text = msg.strip()
            for pat, label in self.TOPIC_PATTERNS:
                if re.search(pat, text):
                    cond.topic = label
                    break
            for pat, label in self.STUDENT_TYPE_PATTERNS:
                if re.search(pat, text):
                    cond.student_type = label
                    break
            for pat, label in self.GRADE_PATTERNS:
                if re.search(pat, text):
                    cond.grade = label
                    break
            for pat, label in self.SEMESTER_PATTERNS:
                if re.search(pat, text):
                    cond.semester = label
                    break
            for kw in ("无故缺考", "缺考", "旷考", "0分", "零分", "违纪", "舞弊", "实践", "实验", "形势与政策", "辅修", "查卷"):
                if kw in text and kw not in cond.extra_notes:
                    cond.extra_notes.append(kw)
        return cond

    def rewrite(
        self,
        current_query: str,
        user_history: list[str] | None = None,
        manual_student_type: str | None = None,
        manual_semester: str | None = None,
        manual_grade: str | None = None,
    ) -> RewriteResult:
        history = list(user_history or [])
        cond = self.extract_conditions([*history, current_query])
        # 仅在当前与历史提问均未显式提及身份/年级/学期时，才回退到登录学生的绑定档案
        if manual_student_type and not cond.student_type:
            cond.student_type = manual_student_type
        if manual_grade and not cond.grade:
            cond.grade = manual_grade
        if manual_semester and not cond.semester:
            cond.semester = manual_semester

        is_followup = bool(history) and (
            len(current_query.strip()) <= 24
            or any(h in current_query for h in self.FOLLOWUP_HINTS)
        )

        parts: list[str] = []
        if cond.student_type and cond.student_type not in current_query:
            parts.append(cond.student_type)
        if cond.semester and cond.semester not in current_query:
            parts.append(cond.semester)
        if is_followup and cond.topic and not any(
            k in current_query for k in ("补考", "缓考", "重修", "电话", "休学", "免修", "绩点", "查卷")
        ):
            parts.append(cond.topic)

        rewritten = f"{' '.join(parts)} {current_query.strip()}" if parts else current_query.strip()

        needs_clarification = False
        clarification_q = None
        if cond.topic in self.TERM_SENSITIVE_TOPICS:
            missing = []
            if not cond.student_type:
                missing.append("学生类别（是否为普通全日制本科生）")
            if not cond.semester:
                missing.append("具体学期（例如是否为 2026—2027 学年度第一学期开学补考）")
            if missing:
                needs_clarification = True
                clarification_q = f"为避免套错政策或学期安排，请确认你的{'与'.join(missing)}？"

        return RewriteResult(
            original_query=current_query,
            rewritten_query=rewritten,
            conditions=cond,
            needs_clarification=needs_clarification,
            clarification_question=clarification_q,
        )


def _tokenize_bm25(text: str) -> list[str]:
    # 提取英文数字词元与中文 2-gram / 3-gram，用 IDF 压低重复模板前缀、凸显短实体名
    tokens = [t.lower() for t in re.findall(r"[A-Za-z0-9]+", text)]
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        n = len(run)
        if n == 1:
            tokens.append(run)
        else:
            tokens.extend(run[i : i + 2] for i in range(n - 1))
            if n >= 3:
                tokens.extend(run[i : i + 3] for i in range(n - 2))
    return tokens


class CampusRetriever:
    def __init__(self, model: SentenceTransformer | None = None) -> None:
        if model is not None:
            self.model = model
        else:
            try:
                self.model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu", local_files_only=True)
            except Exception:
                self.model = SentenceTransformer(EMBEDDING_MODEL_NAME, device="cpu")
        self.client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self.collection = self.client.get_collection(name=COLLECTION_NAME)
        self.rewriter = MultiTurnQueryRewriter()
        self._init_bm25()

    def _init_bm25(self) -> None:
        raw = self.collection.get(include=["documents", "metadatas"])
        self._bm25_docs: list[dict[str, Any]] = []
        df: Counter[str] = Counter()
        total_len = 0
        for cid, doc, meta in zip(raw["ids"], raw["documents"], raw["metadatas"]):
            toks = _tokenize_bm25(f"{meta.get('locator', '')} {doc}")
            tf = Counter(toks)
            total_len += len(toks)
            for term in tf:
                df[term] += 1
            self._bm25_docs.append(
                {"id": cid, "doc": doc, "meta": meta, "tf": tf, "len": len(toks)}
            )
        n_docs = max(len(self._bm25_docs), 1)
        self._bm25_avgdl = total_len / n_docs if total_len else 1.0
        self._bm25_idf = {
            term: math.log((n_docs - freq + 0.5) / (freq + 0.5) + 1.0)
            for term, freq in df.items()
        }

    def _bm25_ranks(self, query: str, doc_filter: str | None = None, limit: int = 20) -> dict[str, int]:
        q_toks = _tokenize_bm25(query)
        if not q_toks or not self._bm25_docs:
            return {}
        k1, b = 1.5, 0.75
        scored: list[tuple[float, str]] = []
        for item in self._bm25_docs:
            if doc_filter and item["meta"].get("doc_id") != doc_filter:
                continue
            tf = item["tf"]
            dl = item["len"]
            s = 0.0
            for t in q_toks:
                f = tf.get(t, 0)
                if not f:
                    continue
                idf = self._bm25_idf.get(t, 0.0)
                s += idf * (f * (k1 + 1.0)) / (f + k1 * (1.0 - b + b * dl / self._bm25_avgdl))
            if s > 0.0:
                scored.append((s, item["id"]))
        scored.sort(key=lambda x: x[0], reverse=True)
        return {cid: rank for rank, (_, cid) in enumerate(scored[:limit], 1)}

    def encode_query(self, query: str) -> list[float]:
        # BGE 查询侧必须加指令前缀，且做 L2 归一化与建库对齐
        prompted = f"{BGE_QUERY_INSTRUCTION}{query.strip()}"
        return self.model.encode(
            [prompted],
            normalize_embeddings=True,
            show_progress_bar=False,
        )[0].tolist()

    def search(
        self,
        query: str,
        top_k: int = 3,
        doc_filter: str | None = None,
        hybrid: bool = True,
    ) -> list[RetrievedChunk]:
        total = max(self.collection.count(), 1)
        # 中小规模语料（<=512片）全量精确拉取以消除 HNSW 近似漏召回与截断偏置
        pool_k = total if (hybrid and total <= 512) else min(max(top_k * 8, 30), total) if hybrid else min(top_k, total)
        kwargs: dict[str, Any] = {
            "query_embeddings": [self.encode_query(query)],
            "n_results": pool_k,
            "include": ["documents", "metadatas", "distances"],
        }
        if doc_filter:
            kwargs["where"] = {"doc_id": doc_filter}

        res = self.collection.query(**kwargs)
        dense_map: dict[str, tuple[int, str, dict[str, Any], float]] = {}
        for rank, (cid, doc, meta, dist) in enumerate(
            zip(res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]), 1
        ):
            dense_map[cid] = (rank, doc, meta, float(dist))

        if not hybrid:
            ordered_ids = list(dense_map.keys())[:top_k]
        else:
            bm25_ranks = self._bm25_ranks(query, doc_filter=doc_filter, limit=pool_k)
            k_rrf = 20.0
            cand_ids = set(dense_map.keys()) | set(bm25_ranks.keys())
            fused: list[tuple[float, str]] = []
            for cid in cand_ids:
                score = 0.0
                if cid in dense_map:
                    score += 1.0 / (k_rrf + dense_map[cid][0])
                if cid in bm25_ranks:
                    score += 1.0 / (k_rrf + bm25_ranks[cid])
                fused.append((score, cid))
            fused.sort(key=lambda x: x[0], reverse=True)
            ordered_ids = [cid for _, cid in fused[:top_k]]

        doc_lookup = {item["id"]: item for item in self._bm25_docs}
        results: list[RetrievedChunk] = []
        for rank, cid in enumerate(ordered_ids, 1):
            if cid in dense_map:
                _, doc, meta, cos_dist = dense_map[cid]
            else:
                item = doc_lookup[cid]
                doc, meta, cos_dist = item["doc"], item["meta"], 1.0
            results.append(
                RetrievedChunk(
                    rank=rank,
                    chunk_id=cid,
                    doc_id=meta["doc_id"],
                    title=meta["title"],
                    scope=meta["scope"],
                    locator=meta["locator"],
                    url=meta["url"],
                    text=doc,
                    cosine_distance=cos_dist,
                    cosine_similarity=1.0 - cos_dist,
                )
            )
        return results

    def search_with_history(
        self,
        current_query: str,
        user_history: list[str] | None = None,
        top_k: int = 3,
        manual_student_type: str | None = None,
        manual_semester: str | None = None,
    ) -> tuple[RewriteResult, list[RetrievedChunk]]:
        rw = self.rewriter.rewrite(
            current_query,
            user_history=user_history,
            manual_student_type=manual_student_type,
            manual_semester=manual_semester,
        )
        return rw, self.search(rw.rewritten_query, top_k=top_k)
