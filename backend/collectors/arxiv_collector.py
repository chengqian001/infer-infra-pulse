"""arXiv Paper Collector targeting Inference Infrastructure categories and keywords."""

from __future__ import annotations

from datetime import datetime
import re
from typing import Callable, List, Optional
import xml.etree.ElementTree as ET

from .base import RawItem, http_get, is_in_window, parse_datetime_utc
from ..taxonomy import extract_arxiv_id

ATOM_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

ARXIV_QUERIES = [
    (
        "(cat:cs.DC OR cat:cs.AR OR cat:cs.PF OR cat:cs.SY) AND "
        "(all:\"inference\" OR all:\"serving\" OR all:\"KV cache\" OR all:\"quantization\" "
        "OR all:\"GPU\" OR all:\"CUDA\" OR all:\"LLM\" OR all:\"attention\" OR all:\"MoE\")"
    ),
    (
        "(cat:cs.LG OR cat:cs.CL OR cat:cs.AI) AND "
        "(all:\"KV cache\" OR all:\"speculative decoding\" OR all:\"LLM serving\" "
        "OR all:\"LLM inference\" OR all:\"disaggregated\" OR all:\"vLLM\" OR all:\"SGLang\" "
        "OR all:\"FlashAttention\" OR all:\"FP8\" OR all:\"FP4\" OR all:\"expert parallelism\" "
        "OR all:\"quantization\" OR all:\"kernel fusion\" OR all:\"prefill\")"
    ),
]


def collect_arxiv_papers(
    window_start: datetime,
    window_end: datetime,
    max_per_query: int = 120,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[RawItem]:
    seen_ids = set()
    items: List[RawItem] = []

    for idx, query in enumerate(ARXIV_QUERIES, start=1):
        try:
            resp = http_get(
                "https://export.arxiv.org/api/query",
                params={
                    "search_query": query,
                    "sortBy": "submittedDate",
                    "sortOrder": "descending",
                    "start": 0,
                    "max_results": max_per_query,
                },
                timeout=25,
            )
            root = ET.fromstring(resp.text)
        except Exception as exc:
            if log_fn:
                log_fn(f"[arXiv] 查询批次 {idx} 请求异常: {exc}")
            continue

        for entry in root.findall("atom:entry", ATOM_NS):
            id_text = (entry.findtext("atom:id", default="", namespaces=ATOM_NS) or "").strip()
            arxiv_id = extract_arxiv_id(id_text)
            if not arxiv_id or arxiv_id in seen_ids:
                continue

            pub_str = entry.findtext("atom:published", default="", namespaces=ATOM_NS)
            upd_str = entry.findtext("atom:updated", default="", namespaces=ATOM_NS)
            pub_dt = parse_datetime_utc(pub_str)
            upd_dt = parse_datetime_utc(upd_str)

            effective_dt = None
            if is_in_window(pub_dt, window_start, window_end):
                effective_dt = pub_dt
            elif is_in_window(upd_dt, window_start, window_end):
                effective_dt = upd_dt

            if effective_dt is None:
                continue

            seen_ids.add(arxiv_id)

            raw_title = entry.findtext("atom:title", default="", namespaces=ATOM_NS) or ""
            title = re.sub(r"\s+", " ", raw_title).strip()
            raw_summary = entry.findtext("atom:summary", default="", namespaces=ATOM_NS) or ""
            summary = re.sub(r"\s+", " ", raw_summary).strip()

            author_names = [
                (a.findtext("atom:name", default="", namespaces=ATOM_NS) or "").strip()
                for a in entry.findall("atom:author", ATOM_NS)
            ]
            author_names = [a for a in author_names if a]
            authors_str = ", ".join(author_names[:6]) + (" et al." if len(author_names) > 6 else "")

            categories = [
                c.attrib.get("term", "")
                for c in entry.findall("atom:category", ATOM_NS)
                if c.attrib.get("term")
            ]

            items.append(
                RawItem(
                    title=title,
                    url=f"https://arxiv.org/abs/{arxiv_id}",
                    source_name="arXiv",
                    item_type="paper",
                    published_at=effective_dt,
                    authors=authors_str,
                    raw_summary=summary,
                    arxiv_id=arxiv_id,
                    pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                    dedicated_infra=False,
                    metrics={"categories": categories[:5]},
                    source_badges=["arXiv"],
                )
            )

    if log_fn:
        log_fn(f"[arXiv] 时间窗口内命中候选论文 {len(items)} 篇")
    return items
