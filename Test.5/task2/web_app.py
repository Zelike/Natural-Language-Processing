from __future__ import annotations

import base64
import io
import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import uvicorn
from pypdf import PdfReader
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

logging.getLogger("pypdf").setLevel(logging.ERROR)

from config import (
    BASE_DIR,
    CHROMA_DIR,
    CHUNKS_PATH,
    COLLECTION_NAME,
    DATA_DIR,
    EMBEDDING_MODEL_NAME,
    LLM_API_KEY_ENV,
    LLM_MODEL_NAME,
    SOURCES_PATH,
)
from generator import CampusGenerator
from retriever import CampusRetriever

WEB_INDEX = BASE_DIR / "web" / "index.html"
WEB_ASSETS = BASE_DIR / "web" / "assets"
SESSIONS_PATH = DATA_DIR / "sessions.json"

_retriever: CampusRetriever | None = None
_index_error: str | None = None
_generator = CampusGenerator(model=LLM_MODEL_NAME, temperature=0.1, top_p=0.9)


def init_retriever() -> None:
    global _retriever, _index_error
    if not CHROMA_DIR.exists():
        _index_error = f"向量库目录不存在：{CHROMA_DIR}，请先运行 build_index.py 建库。"
        return
    try:
        r = CampusRetriever()
        if r.collection.count() == 0:
            _index_error = f"向量库集合 {COLLECTION_NAME} 为空，请先运行 build_index.py 建库。"
            return
        _retriever = r
        _index_error = None
    except Exception as e:
        _index_error = f"向量索引加载失败：{e}"


def load_sources() -> list[dict[str, Any]]:
    if not SOURCES_PATH.exists():
        return []
    return json.loads(SOURCES_PATH.read_text(encoding="utf-8"))


def load_sessions() -> list[dict[str, Any]]:
    if not SESSIONS_PATH.exists():
        return []
    try:
        return json.loads(SESSIONS_PATH.read_text(encoding="utf-8"))
    except Exception:
        return []


def save_sessions(sessions: list[dict[str, Any]]) -> None:
    SESSIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    SESSIONS_PATH.write_text(json.dumps(sessions, ensure_ascii=False, indent=2), encoding="utf-8")


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def make_title(text: str) -> str:
    clean = text.strip().replace("\n", " ")
    return clean[:16] + ("…" if len(clean) > 16 else "") if clean else "新对话"


def sse_pack(event: str, payload: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


async def index_page(_: Request) -> FileResponse:
    return FileResponse(WEB_INDEX)


async def serve_asset(request: Request) -> FileResponse | JSONResponse:
    name = Path(request.path_params["filename"]).name
    target = WEB_ASSETS / name
    if not target.is_file():
        return JSONResponse({"error": "Asset not found"}, status_code=404)
    return FileResponse(target, headers={"Cache-Control": "public, max-age=3600"})


async def api_status(_: Request) -> JSONResponse:
    if _retriever is None and _index_error is None:
        init_retriever()
    return JSONResponse(
        {
            "index_count": _retriever.collection.count() if _retriever else 0,
            "index_error": _index_error,
            "api_ready": bool(os.environ.get(LLM_API_KEY_ENV, "").strip()),
            "model": LLM_MODEL_NAME,
            "embedding_model": EMBEDDING_MODEL_NAME.split("/")[-1],
            "sources": load_sources(),
        }
    )


async def api_list_sessions(_: Request) -> JSONResponse:
    sessions = load_sessions()
    summary = [
        {
            "id": s["id"],
            "title": s["title"],
            "updated_at": s["updated_at"],
            "message_count": len(s.get("messages", [])),
        }
        for s in sessions
    ]
    return JSONResponse({"sessions": summary})


async def api_create_session(_: Request) -> JSONResponse:
    sessions = load_sessions()
    session = {
        "id": uuid.uuid4().hex[:10],
        "title": "新聊天",
        "updated_at": now_iso(),
        "messages": [],
        "user_history": [],
        "conditions": None,
    }
    sessions.insert(0, session)
    save_sessions(sessions)
    return JSONResponse(session)


async def api_get_session(request: Request) -> JSONResponse:
    sid = request.path_params["sid"]
    for s in load_sessions():
        if s["id"] == sid:
            return JSONResponse(s)
    return JSONResponse({"error": "会话不存在"}, status_code=404)


def load_all_chunks() -> list[dict[str, Any]]:
    if not CHUNKS_PATH.exists():
        return []
    with open(CHUNKS_PATH, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


async def api_chunks(request: Request) -> JSONResponse:
    doc_id = (request.query_params.get("doc_id") or "").strip()
    q = (request.query_params.get("q") or "").strip().lower()
    items = load_all_chunks()
    if doc_id and doc_id != "ALL":
        items = [c for c in items if c["doc_id"] == doc_id]
    if q:
        items = [
            c for c in items
            if q in c["text"].lower() or q in c["locator"].lower() or q in c["chunk_id"].lower()
        ]
    return JSONResponse({"total": len(items), "chunks": items[:80]})


async def api_upload(request: Request) -> JSONResponse:
    form = await request.form()
    upload = form.get("file")
    if upload is None:
        return JSONResponse({"error": "未收到文件"}, status_code=400)

    filename = getattr(upload, "filename", "未命名文件") or "未命名文件"
    content_type = (getattr(upload, "content_type", "") or "").lower()
    raw = await upload.read()
    size = len(raw)
    ext = Path(filename).suffix.lower()

    if size == 0:
        return JSONResponse({"error": "文件内容为空"}, status_code=400)

    if content_type.startswith("image/") or ext in (".png", ".jpg", ".jpeg", ".webp", ".gif"):
        if size > 5 * 1024 * 1024:
            return JSONResponse({"error": "图片大小请控制在 5MB 以内"}, status_code=400)
        mime = content_type if content_type.startswith("image/") else f"image/{ext.lstrip('.') or 'png'}"
        if mime == "image/jpg":
            mime = "image/jpeg"
        b64 = base64.b64encode(raw).decode("ascii")
        return JSONResponse(
            {
                "id": uuid.uuid4().hex[:8],
                "kind": "image",
                "name": filename,
                "size": size,
                "data_url": f"data:{mime};base64,{b64}",
            }
        )

    if ext == ".pdf":
        if size > 8 * 1024 * 1024:
            return JSONResponse({"error": "PDF 大小请控制在 8MB 以内"}, status_code=400)
        try:
            reader = PdfReader(io.BytesIO(raw))
            pages_txt = [(p.extract_text() or "").strip() for p in reader.pages[:15]]
            text = "\n\n".join(t for t in pages_txt if t).strip()
        except Exception as e:
            return JSONResponse({"error": f"PDF 解析失败：{e}"}, status_code=400)
        if not text:
            return JSONResponse({"error": "该 PDF 未检测到可提取文字，建议截图后以图片上传"}, status_code=400)
        return JSONResponse(
            {
                "id": uuid.uuid4().hex[:8],
                "kind": "text",
                "name": filename,
                "size": size,
                "extracted_text": text[:6000],
                "snippet": text[:120],
            }
        )

    if ext in (".txt", ".md", ".csv", ".json", ".py", ".log"):
        if size > 2 * 1024 * 1024:
            return JSONResponse({"error": "文本文件请控制在 2MB 以内"}, status_code=400)
        text = ""
        for enc in ("utf-8", "gb18030", "gbk"):
            try:
                text = raw.decode(enc)
                break
            except Exception:
                continue
        return JSONResponse(
            {
                "id": uuid.uuid4().hex[:8],
                "kind": "text",
                "name": filename,
                "size": size,
                "extracted_text": text[:6000],
                "snippet": text[:120],
            }
        )

    return JSONResponse({"error": "目前支持 PNG/JPG/WEBP 图片，以及 PDF/TXT/MD/CSV 文档"}, status_code=400)


async def api_delete_session(request: Request) -> JSONResponse:
    sid = request.path_params["sid"]
    sessions = [s for s in load_sessions() if s["id"] != sid]
    save_sessions(sessions)
    return JSONResponse({"ok": True})


def suggest_followups(query: str, cond: dict[str, Any], hits: list[dict[str, Any]], needs_clarify: bool) -> list[str]:
    tips: list[str] = []
    if needs_clarify and not cond.get("semester"):
        tips.append("我是普通全日制本科生，问的是2026—2027学年度第一学期那份通知里的开学补考")
    hit_docs = {h["doc_id"] for h in hits}
    if "D3" in hit_docs and "缺考" not in query:
        tips.append("如果期末无故缺考或实践课挂科，还能参加补考吗？")
    elif "D2" in hit_docs and "缓考" not in query:
        tips.append("生病考不了试能事后补办缓考吗？缓考没过怎么办？")
    elif "D1" in hit_docs:
        tips.append("补考课程漏排了应该联系哪个业务科室，电话是多少？")
    return tips[:2]


async def api_chat_stream(request: Request) -> StreamingResponse:
    body = await request.json()
    sid = body.get("session_id")
    query = (body.get("query") or "").strip()
    enable_thinking = bool(body.get("enable_thinking", False))
    manual_stu = body.get("manual_student_type") or None
    manual_grade = body.get("manual_grade") or None
    manual_sem = body.get("manual_semester") or None
    attachments = body.get("attachments") or []
    doc_filter = body.get("doc_filter") or None
    if doc_filter == "ALL":
        doc_filter = None
    top_k = max(1, min(int(body.get("top_k", 3)), 6))
    rag_mode = body.get("rag_mode", "rag")

    def event_stream():
        t0 = time.perf_counter()
        if not query and not attachments:
            yield sse_pack("error", {"message": "请输入问题或上传图片/文件后再发送。"})
            return

        effective_query = query or "请帮我解读上传的图片或文件内容，并说明与校内相关规定或问题的解答。"

        if _retriever is None and _index_error is None:
            init_retriever()

        sessions = load_sessions()
        session = next((s for s in sessions if s["id"] == sid), None)
        if session is None:
            session = {
                "id": sid or uuid.uuid4().hex[:10],
                "title": make_title(query or attachments[0].get("name", "图片/文件咨询")),
                "updated_at": now_iso(),
                "messages": [],
                "user_history": [],
                "conditions": None,
            }
            sessions.insert(0, session)

        if not session["messages"]:
            session["title"] = make_title(query or attachments[0].get("name", "图片/文件咨询"))

        # 会话持久化保存轻量附件预览（图片保留 data_url 供回看，长文本只存摘要）
        saved_atts = [
            {
                "kind": a.get("kind"),
                "name": a.get("name"),
                "data_url": a.get("data_url") if a.get("kind") == "image" else None,
            }
            for a in attachments
        ]
        session["messages"].append({"role": "user", "content": query, "attachments": saved_atts, "ts": now_iso()})
        session["updated_at"] = now_iso()

        if rag_mode == "direct":
            yield sse_pack("step", {"stage": "纯模型直答（未检索校内资料）…", "session_id": session["id"], "title": session["title"]})
            final_answer = ""
            final_thinking = ""
            stream_err = None
            for ev in _generator.stream_direct(query=query, enable_thinking=enable_thinking):
                if ev["type"] == "thinking":
                    yield sse_pack("thinking", {"delta": ev["delta"]})
                elif ev["type"] == "delta":
                    yield sse_pack("delta", {"delta": ev["delta"]})
                elif ev["type"] == "done":
                    final_answer = ev["answer"]
                    final_thinking = ev["thinking"]
                elif ev["type"] == "error":
                    stream_err = f"模型接口调用失败：{ev['message']}"
            elapsed = round(time.perf_counter() - t0, 2)
            assistant_msg = {
                "role": "assistant",
                "content": "" if stream_err else final_answer,
                "error": stream_err,
                "thinking": final_thinking,
                "enable_thinking": enable_thinking,
                "rag_mode": "direct",
                "original_query": query,
                "rewritten_query": query,
                "hits": [],
                "citation_report": None,
                "followups": [],
                "elapsed": elapsed,
                "ts": now_iso(),
            }
            session["messages"].append(assistant_msg)
            session["updated_at"] = now_iso()
            sessions = [session, *[s for s in sessions if s["id"] != session["id"]]]
            save_sessions(sessions)
            if stream_err:
                yield sse_pack("error", {"message": stream_err, "elapsed": elapsed})
            else:
                yield sse_pack("done", {"session_id": session["id"], "title": session["title"], "citation_report": None, "elapsed": elapsed, "followups": [], "message": assistant_msg})
            return

        if _index_error or _retriever is None:
            err_msg = f"系统索引故障（非资料未提及）：{_index_error}"
            session["messages"].append({"role": "assistant", "content": "", "error": err_msg, "ts": now_iso()})
            save_sessions(sessions)
            yield sse_pack("error", {"message": err_msg, "session_id": session["id"]})
            return

        yield sse_pack("step", {"stage": "正在识别条件并查阅校内卷宗…", "session_id": session["id"], "title": session["title"]})

        rw = _retriever.rewriter.rewrite(
            current_query=effective_query,
            user_history=session.get("user_history", []),
            manual_student_type=manual_stu,
            manual_grade=manual_grade,
            manual_semester=manual_sem,
        )
        hits = _retriever.search(rw.rewritten_query, top_k=top_k, doc_filter=doc_filter)
        if query:
            session.setdefault("user_history", []).append(query)
        cond_dict = {
            "topic": rw.conditions.topic,
            "student_type": rw.conditions.student_type,
            "grade": rw.conditions.grade,
            "semester": rw.conditions.semester,
            "extra_notes": rw.conditions.extra_notes,
            "summary": rw.conditions.to_summary(),
        }
        session["conditions"] = cond_dict

        hits_data = [asdict(h) for h in hits]
        followups = suggest_followups(effective_query, cond_dict, hits_data, rw.needs_clarification)
        yield sse_pack(
            "retrieval",
            {
                "original_query": rw.original_query,
                "rewritten_query": rw.rewritten_query,
                "conditions": cond_dict,
                "clarification_question": rw.clarification_question,
                "doc_filter": doc_filter or "ALL",
                "top_k": top_k,
                "hits": hits_data,
            },
        )

        yield sse_pack("step", {"stage": "深度思考中…" if enable_thinking else "正在对照原文与附件撰写回答…"})

        final_answer = ""
        final_thinking = ""
        citation_report = None
        stream_err = None

        for ev in _generator.stream_rag(
            query=effective_query,
            hits=hits,
            conditions_summary=rw.conditions.to_summary(),
            clarification_hint=rw.clarification_question,
            use_few_shot=True,
            enable_thinking=enable_thinking,
            attachments=attachments,
        ):
            if ev["type"] == "thinking":
                yield sse_pack("thinking", {"delta": ev["delta"]})
            elif ev["type"] == "delta":
                yield sse_pack("delta", {"delta": ev["delta"]})
            elif ev["type"] == "done":
                final_answer = ev["answer"]
                final_thinking = ev["thinking"]
                citation_report = ev["citation_report"]
            elif ev["type"] == "error":
                stream_err = f"模型接口调用失败（非资料未提及）：{ev['message']}"

        elapsed = round(time.perf_counter() - t0, 2)
        if stream_err:
            assistant_msg = {
                "role": "assistant",
                "content": "",
                "error": stream_err,
                "thinking": final_thinking,
                "enable_thinking": enable_thinking,
                "rag_mode": "rag",
                "doc_filter": doc_filter or "ALL",
                "top_k": top_k,
                "original_query": rw.original_query,
                "rewritten_query": rw.rewritten_query,
                "conditions": cond_dict,
                "hits": hits_data,
                "followups": [],
                "elapsed": elapsed,
                "ts": now_iso(),
            }
            session["messages"].append(assistant_msg)
            save_sessions(sessions)
            yield sse_pack("error", {"message": stream_err, "elapsed": elapsed})
            return

        assistant_msg = {
            "role": "assistant",
            "content": final_answer,
            "error": None,
            "thinking": final_thinking,
            "enable_thinking": enable_thinking,
            "rag_mode": "rag",
            "doc_filter": doc_filter or "ALL",
            "top_k": top_k,
            "original_query": rw.original_query,
            "rewritten_query": rw.rewritten_query,
            "conditions": cond_dict,
            "hits": hits_data,
            "citation_report": citation_report,
            "followups": followups,
            "elapsed": elapsed,
            "ts": now_iso(),
        }
        session["messages"].append(assistant_msg)
        session["updated_at"] = now_iso()
        sessions = [session, *[s for s in sessions if s["id"] != session["id"]]]
        save_sessions(sessions)

        yield sse_pack(
            "done",
            {
                "session_id": session["id"],
                "title": session["title"],
                "citation_report": citation_report,
                "elapsed": elapsed,
                "followups": followups,
                "message": assistant_msg,
            },
        )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@asynccontextmanager
async def lifespan(_: Starlette):
    init_retriever()
    yield


app = Starlette(
    routes=[
        Route("/", index_page),
        Route("/assets/{filename:str}", serve_asset, methods=["GET"]),
        Route("/api/status", api_status),
        Route("/api/chunks", api_chunks, methods=["GET"]),
        Route("/api/upload", api_upload, methods=["POST"]),
        Route("/api/sessions", api_list_sessions, methods=["GET"]),
        Route("/api/sessions", api_create_session, methods=["POST"]),
        Route("/api/sessions/{sid}", api_get_session, methods=["GET"]),
        Route("/api/sessions/{sid}", api_delete_session, methods=["DELETE"]),
        Route("/api/chat/stream", api_chat_stream, methods=["POST"]),
    ],
    lifespan=lifespan,
)


if __name__ == "__main__":
    print("Starting HUTB Campus QA on http://127.0.0.1:8000", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
