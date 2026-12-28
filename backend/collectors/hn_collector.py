"""Hacker News Collector via Algolia Search-by-Date API with exact timestamp filtering."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Callable, List, Optional

from .base import RawItem, http_get, parse_datetime_utc, strip_html_tags
from ..taxonomy import extract_arxiv_id

HN_QUERY_TERMS = [
    "vLLM",
    "SGLang",
    "TensorRT-LLM",
    "llama.cpp",
    "KV cache",
    "LLM inference",
    "LLM serving",
    "speculative decoding",
    "FlashAttention",
    "FlashInfer",
    "CUDA kernel",
    "Triton",
    "FP8",
    "quantization",
    "MoE",
]


def collect_hackernews(
    window_start: datetime,
    window_end: datetime,
    min_points: int = 5,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[RawItem]:
    start_ts = int(window_start.astimezone(timezone.utc).timestamp())
    end_ts = int(window_end.astimezone(timezone.utc).timestamp())

    seen_ids = set()
    items: List[RawItem] = []

    for term in HN_QUERY_TERMS:
        try:
            resp = http_get(
                "https://hn.algolia.com/api/v1/search_by_date",
                params={
                    "query": term,
                    "tags": "story",
                    "numericFilters": f"created_at_i>={start_ts},created_at_i<={end_ts},points>={min_points}",
                    "hitsPerPage": 40,
                },
                timeout=15,
                retries=1,
            )
            hits = (resp.json() or {}).get("hits") or []
        except Exception as exc:
            if log_fn:
                log_fn(f"[Hacker News] 关键词 '{term}' 查询跳过: {exc}")
            continue

        for hit in hits:
            obj_id = str(hit.get("objectID") or "")
            if not obj_id or obj_id in seen_ids:
                continue
            seen_ids.add(obj_id)

            title = str(hit.get("title") or "").strip()
            if not title:
                continue

            hn_url = f"https://news.ycombinator.com/item?id={obj_id}"
            target_url = str(hit.get("url") or "").strip() or hn_url
            pub_dt = parse_datetime_utc(hit.get("created_at_i") or hit.get("created_at"))
            if pub_dt is None:
                continue

            points = int(hit.get("points") or 0)
            comments = int(hit.get("num_comments") or 0)
            story_text = strip_html_tags(str(hit.get("story_text") or ""), max_len=1500)
            arxiv_id = extract_arxiv_id(target_url)

            items.append(
                RawItem(
                    title=title,
                    url=target_url,
                    source_name="Hacker News",
                    item_type="paper" if arxiv_id else "blog",
                    published_at=pub_dt,
                    authors=str(hit.get("author") or ""),
                    raw_summary=story_text or f"Hacker News 热门技术讨论（{points} points, {comments} comments）。",
                    arxiv_id=arxiv_id,
                    pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None,
                    discussion_url=hn_url,
                    dedicated_infra=False,
                    metrics={"hn_points": points, "comments": comments},
                    source_badges=[f"HN {points} pts"],
                )
            )

    if log_fn:
        log_fn(f"[Hacker News] 时间窗口内命中技术热点 {len(items)} 条")
    return items
