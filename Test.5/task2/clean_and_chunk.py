from __future__ import annotations

import json
import logging
import re
from typing import Any

from bs4 import BeautifulSoup
from pypdf import PdfReader

from config import (
    BASE_DIR,
    CHUNKS_DIR,
    CHUNKS_PATH,
    MAX_CHUNK_CHARS,
    OVERLAP_CHARS,
    SOURCES_PATH,
)

logging.getLogger("pypdf").setLevel(logging.ERROR)


def load_sources() -> dict[str, dict[str, Any]]:
    with open(SOURCES_PATH, "r", encoding="utf-8") as f:
        return {item["doc_id"]: item for item in json.load(f)}


def normalize_spaces(text: str) -> str:
    text = text.replace("\u00a0", " ").replace("\u3000", " ")
    return re.sub(r"[ \t]+", " ", text).strip()


def join_pdf_lines(raw_text: str) -> str:
    lines = [normalize_spaces(l) for l in raw_text.splitlines()]
    lines = [l for l in lines if l]
    if not lines:
        return ""

    out: list[str] = [lines[0]]
    item_start_re = re.compile(r"^(?:\d+\.|（[一二三四五六七八九十]+）|\(\d+\)|说明：|平均学分绩点|每门课程|即：)")
    for line in lines[1:]:
        prev = out[-1]
        if item_start_re.match(line) or prev.endswith(("：", ":", "；")):
            out.append("\n" + line)
        elif re.search(r"[A-Za-z0-9]$", prev) and re.match(r"^[A-Za-z0-9]", line):
            out.append(" " + line)
        else:
            out.append(line)
    return "".join(out)


def split_long_article(
    header_prefix: str,
    body: str,
    max_chars: int = MAX_CHUNK_CHARS,
    overlap_chars: int = OVERLAP_CHARS,
) -> list[str]:
    full = f"{header_prefix}{body}"
    if len(full) <= max_chars:
        return [full]

    units = [u.strip() for u in re.split(r"(?<=[。；\n])", body) if u.strip()]
    budget = max_chars - len(header_prefix)
    chunks: list[str] = []
    buf: list[str] = []
    buf_len = 0

    for u in units:
        if buf and buf_len + len(u) > budget:
            chunks.append(header_prefix + "".join(buf).strip())
            # 按完整子句回溯重叠，避免半词截断
            overlap_units: list[str] = []
            ov_len = 0
            for prev_u in reversed(buf):
                overlap_units.insert(0, prev_u)
                ov_len += len(prev_u)
                if ov_len >= overlap_chars:
                    break
            if len(overlap_units) == len(buf) and len(buf) > 1:
                overlap_units = [buf[-1]]
            buf = [*overlap_units, u]
            buf_len = sum(len(x) for x in buf)
        else:
            buf.append(u)
            buf_len += len(u)

    if buf:
        chunks.append(header_prefix + "".join(buf).strip())
    return chunks


def parse_d1(source: dict[str, Any]) -> list[dict[str, Any]]:
    html = (BASE_DIR / source["raw_path"]).read_text(encoding="utf-8")
    container = BeautifulSoup(html, "lxml").select_one("#show-content")
    if container is None:
        raise ValueError("D1_phone.html 未找到 #show-content 容器")

    # 原页无 <table>，部门名(<strong>)与“科室+号码”分处相邻 <p>，需成对绑定
    pairs: list[tuple[str, str, str]] = []
    current_dept: str | None = None

    for p in container.find_all("p"):
        if "title" in (p.get("class") or []):
            continue
        txt = normalize_spaces(p.get_text(" ", strip=True))
        if not txt or txt.startswith("发布时间"):
            continue

        strong = p.find("strong")
        strong_txt = normalize_spaces(strong.get_text(" ", strip=True)) if strong else ""

        if strong_txt:
            current_dept = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", strong_txt)
            rest = txt.replace(strong_txt, "", 1).strip()
            m_inline = re.search(r"^(.*?)\s*(\d{7,8})$", rest)
            if m_inline:
                pairs.append((current_dept, m_inline.group(1).strip() or "办公室", m_inline.group(2)))
                current_dept = None
        elif current_dept:
            m = re.search(r"^(.*?)\s*(\d{7,8})$", txt)
            if m:
                pairs.append((current_dept, m.group(1).strip() or "办公室", m.group(2).strip()))
                current_dept = None

    chunks: list[dict[str, Any]] = []
    for idx, (dept, office, phone) in enumerate(pairs, 1):
        chunks.append(
            {
                "chunk_id": f"D1-{idx:02d}",
                "doc_id": source["doc_id"],
                "title": source["title"],
                "scope": f"{source['scope']}（{source['version_or_term']}）",
                "locator": f"第{idx:02d}行（{dept}—{office}）",
                "url": source["url"],
                "text": f"湖南工商大学二级部门办公室电话｜部门：{dept}｜科室：{office}｜办公电话：{phone}",
            }
        )
    return chunks


def _clean_gpa_table_in_article14(text: str) -> str:
    if "百分制成绩、等级成绩、绩点的换算如下表" not in text:
        return text
    # 还原 PDF 私用区括号与纵向拆列的绩点换算表
    return (
        "第十四条 考核成绩采用百分制或五等级制，再通过绩点进行综合评价。百分制成绩、等级成绩、绩点的换算如下表：\n"
        "百分制成绩与绩点对照：[97,100] 对应绩点 4.0；[94,97) 对应绩点 3.8；[90,94) 对应绩点 3.6；"
        "[87,90) 对应绩点 3.4；[84,87) 对应绩点 3.2；[80,84) 对应绩点 3.0；"
        "[77,80) 对应绩点 2.8；[74,77) 对应绩点 2.6；[70,74) 对应绩点 2.4；"
        "[67,70) 对应绩点 2.0；[64,67) 对应绩点 1.5；[60,64) 对应绩点 1.0；[0,60) 对应绩点 0。\n"
        "等级说明：[90,100] 为优秀；[80,90) 为良好；[70,80) 为中等；[60,70) 为及格；[0,60) 为不及格。\n"
        "每门课程的学分绩点：课程学分×所得绩点。\n"
        "平均学分绩点是该生所读全部课程所得学分绩点之和，除以该生同期修读的学分。即：\n"
        "平均学分绩点：∑（课程学分×所得绩点）/∑课程学分。平均学分绩点每学期计算 1 次。"
    )


def parse_d2(source: dict[str, Any]) -> list[dict[str, Any]]:
    reader = PdfReader(str(BASE_DIR / source["raw_path"]))

    annotated_lines: list[tuple[int, str]] = []
    for page_no, page in enumerate(reader.pages, 1):
        for li, line in enumerate((page.extract_text() or "").splitlines()):
            s = line.strip()
            if not s:
                continue
            # 去除每页首行独立原册页码（57~68）并修正已知抽取错字
            if li == 0 and re.fullmatch(r"\d{1,3}", s):
                continue
            s = re.sub(r"^第—条", "第一条", s).replace("不得超过 l 周", "不得超过 1 周")
            annotated_lines.append((page_no, s))

    section_re = re.compile(r"^([一二三四五六七八九十]+、.+)$")
    article_re = re.compile(r"^(第[一二三四五六七八九十百零]+条)\s*(.*)$")

    current_section = "总则"
    articles: list[dict[str, Any]] = []
    cur_art: dict[str, Any] | None = None

    for page_no, line in annotated_lines:
        if line.startswith("湖南工商大学普通全日制本科学生学籍管理规定") or line.startswith("（校行发〔2019〕58"):
            continue

        sec_m = section_re.match(line)
        if sec_m:
            current_section = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "", sec_m.group(1))
            continue

        art_m = article_re.match(line)
        if art_m:
            if cur_art is not None:
                articles.append(cur_art)
            cur_art = {
                "article_no": art_m.group(1),
                "section": current_section,
                "pages": [page_no],
                "lines": [f"{art_m.group(1)} {art_m.group(2)}".strip()],
            }
        elif cur_art is not None:
            if page_no not in cur_art["pages"]:
                cur_art["pages"].append(page_no)
            cur_art["lines"].append(line)

    if cur_art is not None:
        articles.append(cur_art)

    chunks: list[dict[str, Any]] = []
    seq = 0
    for art in articles:
        body = join_pdf_lines("\n".join(art["lines"]))
        if art["article_no"] == "第十四条":
            body = _clean_gpa_table_in_article14(body)

        pages = art["pages"]
        page_label = f"P{pages[0]}" if len(pages) == 1 else f"P{pages[0]}-P{pages[-1]}"
        header_prefix = f"【{art['section']}】"

        if len(header_prefix + body) <= MAX_CHUNK_CHARS:
            parts = [header_prefix + body]
        else:
            m_no = re.match(r"^(第[一二三四五六七八九十百零]+条)\s*", body)
            art_no = m_no.group(1) if m_no else art["article_no"]
            pure_body = body[m_no.end():] if m_no else body
            parts = split_long_article(f"{header_prefix}{art_no} ", pure_body)

        for p_idx, part_text in enumerate(parts, 1):
            seq += 1
            sub_tag = f"（第{p_idx}/{len(parts)}段）" if len(parts) > 1 else ""
            chunks.append(
                {
                    "chunk_id": f"D2-{seq:02d}",
                    "doc_id": source["doc_id"],
                    "title": source["title"],
                    "scope": source["scope"],
                    "locator": f"{page_label} / {art['section']} / {art['article_no']}{sub_tag}",
                    "url": source["url"],
                    "text": part_text,
                }
            )
    return chunks


def parse_d3(source: dict[str, Any]) -> list[dict[str, Any]]:
    html = (BASE_DIR / source["raw_path"]).read_text(encoding="utf-8")
    cont = BeautifulSoup(html, "lxml").select_one("div.wz-cont")
    if cont is None:
        raise ValueError("D3_bukao.html 未找到 div.wz-cont 容器")

    paras = []
    for p in cont.find_all("p"):
        txt = normalize_spaces(p.get_text("", strip=False))
        if txt and txt not in ("教务处", "2026年9月3日"):
            paras.append(txt)

    sec_re = re.compile(r"^([一二三四五六七八九十]+、.+)$")
    sections: list[tuple[str, list[str]]] = []
    intro_lines: list[str] = []
    cur_sec: str | None = None
    cur_lines: list[str] = []

    for line in paras:
        m = sec_re.match(line)
        if m:
            if cur_sec is not None:
                sections.append((cur_sec, cur_lines))
            cur_sec = m.group(1)
            cur_lines = []
        elif cur_sec is None:
            intro_lines.append(line)
        else:
            cur_lines.append(line)
    if cur_sec is not None:
        sections.append((cur_sec, cur_lines))

    notice_prefix = "【2026—2027学年度第一学期本科生开学补考（缓考）安排通知】"
    chunks: list[dict[str, Any]] = []
    seq = 0

    for sec_title, lines in sections:
        body_lines = [l for l in lines if not l.startswith("附件 ")]
        if sec_title.startswith("四、") and len(body_lines) >= 6:
            groups = [
                ("四、考试注意事项（第1—4条：证件、违纪与特殊课程）", body_lines[:4]),
                ("四、考试注意事项（第5—8条：实践环节、漏排处理与考务科电话）", body_lines[4:]),
            ]
            for sub_loc, grp in groups:
                seq += 1
                chunks.append(
                    {
                        "chunk_id": f"D3-{seq:02d}",
                        "doc_id": source["doc_id"],
                        "title": source["title"],
                        "scope": source["scope"],
                        "locator": sub_loc,
                        "url": source["url"],
                        "text": f"{notice_prefix}{sub_loc}\n" + "\n".join(grp),
                    }
                )
        else:
            seq += 1
            extra_intro = ("\n".join(intro_lines) + "\n") if (seq == 1 and intro_lines) else ""
            chunks.append(
                {
                    "chunk_id": f"D3-{seq:02d}",
                    "doc_id": source["doc_id"],
                    "title": source["title"],
                    "scope": source["scope"],
                    "locator": sec_title,
                    "url": source["url"],
                    "text": f"{notice_prefix}{extra_intro}{sec_title}\n" + "\n".join(body_lines),
                }
            )
    return chunks


def run_clean_and_chunk() -> list[dict[str, Any]]:
    sources = load_sources()
    all_chunks = [*parse_d1(sources["D1"]), *parse_d2(sources["D2"]), *parse_d3(sources["D3"])]

    CHUNKS_DIR.mkdir(parents=True, exist_ok=True)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for ch in all_chunks:
            f.write(json.dumps(ch, ensure_ascii=False) + "\n")

    by_doc: dict[str, list[int]] = {}
    for ch in all_chunks:
        by_doc.setdefault(ch["doc_id"], []).append(len(ch["text"]))

    print(f"切片完成，共写入 {len(all_chunks)} 条片段 -> {CHUNKS_PATH}")
    for doc_id, lens in by_doc.items():
        print(f"  {doc_id}: {len(lens):2d} 片 | 长度 min={min(lens)}, median={sorted(lens)[len(lens)//2]}, max={max(lens)}")
    return all_chunks


if __name__ == "__main__":
    run_clean_and_chunk()
