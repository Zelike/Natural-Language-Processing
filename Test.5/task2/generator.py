from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from config import (
    BASE_DIR,
    LLM_API_KEY_ENV,
    LLM_BASE_URL,
    LLM_ENABLE_THINKING,
    LLM_MODEL_NAME,
)
from retriever import RetrievedChunk

load_dotenv(BASE_DIR / ".env")

SYSTEM_PROMPT = (
    "你是湖南工商大学校园问答助手。只能严格依据本轮提供的学校资料回答问题，禁止编造资料之外的电话、日期、地点、政策或个人考场信息。\n"
    "回答规则：\n"
    "1. 对电话号码、资格条件、例外限制和办理步骤，逐项在句末标注支持该结论的片段编号，必须严格使用资料给出的原始编号如 [D2-25]，不得自创子序号（如 [D3-05-6]）。\n"
    "2. 只能引用本轮资料中实际给出的片段编号，严禁照抄格式示范中的编号或编造不存在的编号。\n"
    "3. 明确写清适用对象、文件版本（如校行发〔2019〕58号历史样本）或适用学期；若缺少必要条件，先答有依据的一般规定，再提出 1 个具体追问。\n"
    "4. 资料未包含答案时，直接说明缺少哪项信息；若资料给出官方查询入口或业务科室电话，如实附带引用编号。"
)

# 示范题单独保留（免修规定 D2-28），不纳入第 6 步 8 道评测题
FEW_SHOT_DEMO = """--- 以下仅作输出格式示范（示范中的编号与事实只属于该示范，回答正式问题时严禁照抄示范编号） ---
已确认的用户条件：学生类别：普通全日制本科生；核心事项：课程免修申请
本轮资料：
[D2-28]
标题：湖南工商大学普通全日制本科学生学籍管理规定
适用范围：普通全日制本科学生（校行发〔2019〕58号一般学籍与考核、补考/缓考/重修规定；若查现行政策需另核实修订版）
位置：P5-P6 / 五、补考、缓考、重修、免修、补修 / 第二十六条（第1/2段）
正文：【五、补考、缓考、重修、免修、补修】第二十六条 学生已掌握某门课程的知识、理论和技能，并且从未有过已修读课程的补考、重修记录，对该门课程可以申请免修，直接参加考核。1.学生申请免修课程，须于该课程开课后 1 周内提出书面申请，填写《免修课程申请表》并附有关课程的自学笔记和作业等交学院教务办公室，经学院分管教学副院长组织教师审查并批准后报教务处。2.一学期申请免修的课程不得超过 3 门（含 3 门）。同一门课程只能提出 1 次免修申请，免修课程累计 3 门未通过的，不得再提出免修申请。3.思想政治理论课、体育课、实践教学环节，如实验、社会调查、毕业实习、学年论文、毕业论文（毕业设计）等不得申请免修。
用户问题：什么情况下可以申请免修？体育课能免修吗？

示范回答：
根据《湖南工商大学普通全日制本科学生学籍管理规定》（校行发〔2019〕58号历史样本，适用于普通全日制本科生），相关规定如下：
1. **申请条件**：已掌握某门课程的知识、理论和技能，且从未有过已修读课程的补考或重修记录，可申请免修并直接参加考核 [D2-28]。
2. **办理步骤与限制**：须在开课后 1 周内提交书面申请，填写《免修课程申请表》并附自学笔记与作业交学院教务办公室，经学院分管教学副院长组织审查批准后报教务处 [D2-28]；每学期最多申请 3 门（含），同一课程限申请 1 次，累计 3 门免修未通过则不得再申请 [D2-28]。
3. **体育课是否可免修**：原则上思想政治理论课、体育课及实验、社会调查、毕业实习、毕业论文等实践教学环节均不得申请免修 [D2-28]。如涉及因病不能正常上体育课的特殊情形，当前片段未包含对应条款，无法据此确认。
--- 示范结束，以下请仅依据本轮资料回答正式问题 ---"""

CITATION_PATTERN = re.compile(r"\[(D\d+-[^\[\]\s，。；、]+)\]")


@dataclass
class CitationReport:
    cited_ids: list[str]
    matched_ids: list[str]
    unmatched_ids: list[str]
    status: str  # "引用核验通过" | "引用未匹配" | "未标注引用"


@dataclass
class GenerationResult:
    answer: str
    model: str
    used_few_shot: bool
    citation_report: CitationReport | None = None
    error: str | None = None


def format_evidence(hits: list[RetrievedChunk]) -> str:
    if not hits:
        return "（本轮未检索到任何学校资料）"
    blocks = []
    for h in hits:
        blocks.append(
            f"[{h.chunk_id}]\n"
            f"标题：{h.title}\n"
            f"适用范围：{h.scope}\n"
            f"位置：{h.locator}\n"
            f"正文：{h.text}"
        )
    return "\n\n".join(blocks)


def build_rag_user_prompt(
    query: str,
    hits: list[RetrievedChunk],
    conditions_summary: str,
    clarification_hint: str | None = None,
    use_few_shot: bool = True,
) -> str:
    evidence_block = format_evidence(hits)
    extra_hint = f"\n系统提示（待确认条件）：{clarification_hint}" if clarification_hint else ""
    body = (
        f"已确认的用户条件：{conditions_summary}{extra_hint}\n\n"
        f"本轮资料：\n{evidence_block}\n\n"
        f"用户问题：{query}"
    )
    if use_few_shot:
        return f"{FEW_SHOT_DEMO}\n\n{body}"
    return body


def verify_citations(answer: str, hits: list[RetrievedChunk]) -> CitationReport:
    seen: list[str] = []
    for cid in CITATION_PATTERN.findall(answer):
        if cid not in seen:
            seen.append(cid)

    valid_ids = {h.chunk_id for h in hits}
    matched = [cid for cid in seen if cid in valid_ids]
    unmatched = [cid for cid in seen if cid not in valid_ids]

    if unmatched:
        status = "引用未匹配"
    elif matched:
        status = "引用核验通过"
    else:
        status = "未标注引用"

    return CitationReport(
        cited_ids=seen,
        matched_ids=matched,
        unmatched_ids=unmatched,
        status=status,
    )


class CampusGenerator:
    def __init__(
        self,
        model: str = LLM_MODEL_NAME,
        temperature: float = 0.1,
        top_p: float = 0.9,
        enable_thinking: bool | None = LLM_ENABLE_THINKING,
        timeout: float = 45.0,
    ) -> None:
        self.model = model
        self.temperature = temperature
        self.top_p = top_p
        self.enable_thinking = enable_thinking
        self.timeout = timeout

    def _get_client(self) -> OpenAI:
        api_key = os.environ.get(LLM_API_KEY_ENV, "").strip()
        if not api_key:
            raise RuntimeError(f"未检测到环境变量 {LLM_API_KEY_ENV}，请先配置阿里云百炼 API Key。")
        return OpenAI(api_key=api_key, base_url=LLM_BASE_URL, timeout=self.timeout)

    def _chat(self, messages: list[dict[str, str]]) -> str:
        client = self._get_client()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": self.temperature,
            "top_p": self.top_p,
        }
        if self.enable_thinking is not None and self.model.startswith("qwen3"):
            kwargs["extra_body"] = {"enable_thinking": self.enable_thinking}
        resp = client.chat.completions.create(**kwargs)
        return (resp.choices[0].message.content or "").strip()

    def generate_direct(self, query: str) -> GenerationResult:
        messages = [
            {"role": "system", "content": "你是湖南工商大学校园问答助手，请直接回答用户问题。"},
            {"role": "user", "content": query},
        ]
        try:
            answer = self._chat(messages)
            return GenerationResult(answer=answer, model=self.model, used_few_shot=False)
        except Exception as e:
            return GenerationResult(answer="", model=self.model, used_few_shot=False, error=str(e))

    def generate_rag(
        self,
        query: str,
        hits: list[RetrievedChunk],
        conditions_summary: str,
        clarification_hint: str | None = None,
        use_few_shot: bool = True,
    ) -> GenerationResult:
        user_prompt = build_rag_user_prompt(
            query=query,
            hits=hits,
            conditions_summary=conditions_summary,
            clarification_hint=clarification_hint,
            use_few_shot=use_few_shot,
        )
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ]
        try:
            answer = self._chat(messages)
            report = verify_citations(answer, hits)
            return GenerationResult(
                answer=answer,
                model=self.model,
                used_few_shot=use_few_shot,
                citation_report=report,
            )
        except Exception as e:
            return GenerationResult(
                answer="",
                model=self.model,
                used_few_shot=use_few_shot,
                error=str(e),
            )

    def stream_rag(
        self,
        query: str,
        hits: list[RetrievedChunk],
        conditions_summary: str,
        clarification_hint: str | None = None,
        use_few_shot: bool = True,
        enable_thinking: bool = False,
        attachments: list[dict[str, Any]] | None = None,
    ):
        user_prompt = build_rag_user_prompt(
            query=query,
            hits=hits,
            conditions_summary=conditions_summary,
            clarification_hint=clarification_hint,
            use_few_shot=use_few_shot,
        )
        atts = attachments or []
        text_atts = [a for a in atts if a.get("kind") == "text" and a.get("extracted_text")]
        img_atts = [a for a in atts if a.get("kind") == "image" and a.get("data_url")]

        if text_atts:
            att_blocks = [
                f"【用户上传文件：{a.get('name', '未命名')}】\n{a['extracted_text'][:4000]}"
                for a in text_atts
            ]
            user_prompt += (
                "\n\n以下为用户自行上传的文件内容（仅作当前问题分析参考，不属于学校公开资料编号 [D1-D3]；"
                "涉及校规政策仍以本轮资料为准并标注对应 [D1-D3] 编号）：\n"
                + "\n\n".join(att_blocks)
            )
        if img_atts:
            user_prompt += (
                "\n\n用户同时上传了图片。请结合图片内容直接解答用户问题；"
                "若图片涉及湖南工商大学校规、电话或补考安排，请对照本轮学校资料并标注 [D1-D3] 编号；"
                "若图片为纯学习题目或非校规内容，请直接依据图片清晰作答，无需强行套用无关校规编号。"
            )

        user_content: Any = user_prompt
        if img_atts:
            user_content = [{"type": "text", "text": user_prompt}]
            for a in img_atts:
                user_content.append({"type": "image_url", "image_url": {"url": a["data_url"]}})

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]
        try:
            client = self._get_client()
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "stream": True,
            }
            if self.model.startswith("qwen3"):
                kwargs["extra_body"] = {"enable_thinking": enable_thinking}

            thinking_parts: list[str] = []
            answer_parts: list[str] = []
            stream = client.chat.completions.create(**kwargs)
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    thinking_parts.append(reasoning)
                    yield {"type": "thinking", "delta": reasoning}
                content = getattr(delta, "content", None)
                if content:
                    answer_parts.append(content)
                    yield {"type": "delta", "delta": content}

            full_answer = "".join(answer_parts).strip()
            full_thinking = "".join(thinking_parts).strip()
            report = verify_citations(full_answer, hits)
            yield {
                "type": "done",
                "answer": full_answer,
                "thinking": full_thinking,
                "citation_report": {
                    "cited_ids": report.cited_ids,
                    "matched_ids": report.matched_ids,
                    "unmatched_ids": report.unmatched_ids,
                    "status": report.status,
                },
            }
        except Exception as e:
            yield {"type": "error", "message": str(e)}

    def stream_direct(self, query: str, enable_thinking: bool = False):
        messages = [
            {"role": "system", "content": "你是湖南工商大学校园问答助手，请直接回答用户问题。"},
            {"role": "user", "content": query},
        ]
        try:
            client = self._get_client()
            kwargs: dict[str, Any] = {
                "model": self.model,
                "messages": messages,
                "temperature": self.temperature,
                "top_p": self.top_p,
                "stream": True,
            }
            if self.model.startswith("qwen3"):
                kwargs["extra_body"] = {"enable_thinking": enable_thinking}

            thinking_parts: list[str] = []
            answer_parts: list[str] = []
            for chunk in client.chat.completions.create(**kwargs):
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    thinking_parts.append(reasoning)
                    yield {"type": "thinking", "delta": reasoning}
                content = getattr(delta, "content", None)
                if content:
                    answer_parts.append(content)
                    yield {"type": "delta", "delta": content}

            yield {
                "type": "done",
                "answer": "".join(answer_parts).strip(),
                "thinking": "".join(thinking_parts).strip(),
                "citation_report": None,
            }
        except Exception as e:
            yield {"type": "error", "message": str(e)}
