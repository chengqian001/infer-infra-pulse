"""Full-text extractor for arXiv papers (HTML / ar5iv / pypdf PDF) and technical blogs."""

from __future__ import annotations

import io
import re
from typing import Any, Dict, Tuple

from bs4 import BeautifulSoup
from pypdf import PdfReader

from .collectors.base import http_get


def _clean_extracted_text(text: str, max_chars: int = 42000) -> str:
    if not text:
        return ""
    text = re.sub(r"([a-zA-Z])-\n([a-zA-Z])", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()

    if len(text) <= max_chars:
        return text

    head_budget = int(max_chars * 0.82)
    tail_budget = max_chars - head_budget - 120
    return (
        text[:head_budget].rstrip()
        + "\n\n...[中间部分篇幅较长已智能截断，以下为论文/文章后段实验结论部分]...\n\n"
        + text[-tail_budget:].lstrip()
    )


def _html_to_structured_text(html_content: str) -> str:
    soup = BeautifulSoup(html_content, "lxml")
    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer", "header", "aside", "form"]):
        tag.decompose()

    main_node = (
        soup.find("article")
        or soup.find("main")
        or soup.find("div", class_=re.compile(r"(post-content|article-content|entry-content|markdown|ltx_page_main)", re.I))
        or soup.body
        or soup
    )

    blocks = []
    for elem in main_node.find_all(["h1", "h2", "h3", "h4", "p", "li", "pre", "table"]):
        name = elem.name.lower()
        txt = elem.get_text(" ", strip=True)
        if not txt or len(txt) < 3:
            continue
        if name in ("h1", "h2", "h3", "h4"):
            prefix = "#" * int(name[1])
            blocks.append(f"\n{prefix} {txt}\n")
        elif name == "pre":
            code_txt = elem.get_text("\n", strip=True)
            if len(code_txt) <= 2000:
                blocks.append(f"\n```\n{code_txt}\n```\n")
        elif name == "table":
            rows = []
            for tr in elem.find_all("tr")[:20]:
                cells = [c.get_text(" ", strip=True) for c in tr.find_all(["th", "td"])]
                if any(cells):
                    rows.append(" | ".join(cells))
            if rows:
                blocks.append("\n[表格数据]\n" + "\n".join(rows) + "\n")
        elif name == "li":
            if not elem.find(["ul", "ol"]):
                blocks.append(f"- {txt}")
        else:
            blocks.append(txt)

    if len(blocks) < 5:
        return main_node.get_text("\n", strip=True)
    return "\n".join(blocks)


def _extract_arxiv_full_text(arxiv_id: str, pdf_url: str, max_chars: int = 42000) -> Tuple[str, str]:
    html_candidates = [
        (f"https://arxiv.org/html/{arxiv_id}", "arXiv 官方 HTML 全文"),
        (f"https://ar5iv.labs.arxiv.org/html/{arxiv_id}", "ar5iv HTML 全文"),
    ]
    for url, label in html_candidates:
        try:
            resp = http_get(url, timeout=20, retries=1)
            if resp.status_code == 200 and "text/html" in resp.headers.get("Content-Type", ""):
                extracted = _html_to_structured_text(resp.text)
                if len(extracted) >= 2500:
                    return _clean_extracted_text(extracted, max_chars=max_chars), label
        except Exception:
            continue

    target_pdf = pdf_url or f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    try:
        resp = http_get(target_pdf, timeout=30, retries=1)
        reader = PdfReader(io.BytesIO(resp.content))
        page_texts = []
        max_pages = min(len(reader.pages), 18)
        for p_idx in range(max_pages):
            try:
                ptxt = reader.pages[p_idx].extract_text() or ""
                if ptxt.strip():
                    page_texts.append(f"\n--- [Page {p_idx + 1}] ---\n{ptxt}")
            except Exception:
                continue
        joined = "\n".join(page_texts)
        if len(joined) >= 1200:
            return _clean_extracted_text(joined, max_chars=max_chars), f"arXiv PDF 全文解析 (前 {max_pages} 页)"
    except Exception:
        pass

    return "", ""


def extract_full_content_for_item(item: Dict[str, Any], max_chars: int = 42000) -> Tuple[str, str]:
    arxiv_id = (item.get("arxiv_id") or "").strip()
    pdf_url = (item.get("pdf_url") or "").strip()

    if arxiv_id:
        txt, source_label = _extract_arxiv_full_text(arxiv_id, pdf_url, max_chars=max_chars)
        if txt:
            return txt, source_label

    hint = (item.get("full_text_hint") or "").strip()
    url = (item.get("url") or "").strip()

    if url:
        try:
            resp = http_get(url, timeout=20, retries=1)
            ctype = resp.headers.get("Content-Type", "").lower()
            if "application/pdf" in ctype or url.lower().endswith(".pdf"):
                reader = PdfReader(io.BytesIO(resp.content))
                pages = [reader.pages[i].extract_text() or "" for i in range(min(len(reader.pages), 16))]
                joined = "\n".join(pages)
                if len(joined) > len(hint):
                    return _clean_extracted_text(joined, max_chars=max_chars), "PDF 原文解析"
            else:
                web_txt = _html_to_structured_text(resp.text)
                if len(web_txt) >= max(800, len(hint)):
                    return _clean_extracted_text(web_txt, max_chars=max_chars), "网页正文全文提取"
        except Exception:
            pass

    if len(hint) >= 400:
        return _clean_extracted_text(hint, max_chars=max_chars), "RSS / Release 内嵌全文"

    fallback = (item.get("raw_summary") or "").strip()
    return fallback, "原始摘要 (全文站点受限降级)"
