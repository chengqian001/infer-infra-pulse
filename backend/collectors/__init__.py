"""Multi-source concurrent collector orchestrator, relevance filter, and cross-source deduplicator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from .arxiv_collector import collect_arxiv_papers
from .base import RawItem
from .github_collector import collect_github_releases
from .hf_collector import collect_hf_daily_papers
from .hn_collector import collect_hackernews
from .reddit_collector import collect_reddit_posts
from .rss_collector import collect_rss_blogs
from ..taxonomy import canonicalize_url, compute_heat_score, evaluate_relevance, extract_arxiv_id


def _title_fingerprint(title: str) -> str:
    cleaned = re.sub(r"^\[[^\]]+\]\s*", "", (title or "").lower())
    cleaned = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", "", cleaned)
    return cleaned[:90]


def collect_all_sources(
    window_start: datetime,
    window_end: datetime,
    settings: Dict[str, Any],
    log_fn: Optional[Callable[[str], None]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    tasks: Dict[str, Callable[[], List[RawItem]]] = {}

    if settings.get("enable_arxiv", True):
        tasks["arxiv"] = lambda: collect_arxiv_papers(window_start, window_end, log_fn=log_fn)
    if settings.get("enable_hf_papers", True):
        tasks["hf_papers"] = lambda: collect_hf_daily_papers(window_start, window_end, log_fn=log_fn)
    if settings.get("enable_rss_blogs", True):
        feeds = settings.get("rss_feeds") or []
        tasks["rss_blogs"] = lambda: collect_rss_blogs(feeds, window_start, window_end, log_fn=log_fn)
    if settings.get("enable_hackernews", True):
        tasks["hackernews"] = lambda: collect_hackernews(window_start, window_end, log_fn=log_fn)
    if settings.get("enable_reddit", True):
        tasks["reddit"] = lambda: collect_reddit_posts(window_start, window_end, log_fn=log_fn)
    if settings.get("enable_github_releases", True):
        repos = settings.get("github_repos") or []
        tasks["github_releases"] = lambda: collect_github_releases(repos, window_start, window_end, log_fn=log_fn)

    raw_pool: List[RawItem] = []
    source_stats: Dict[str, Any] = {}

    with ThreadPoolExecutor(max_workers=6) as executor:
        future_map = {executor.submit(fn): name for name, fn in tasks.items()}
        for future in as_completed(future_map):
            src_key = future_map[future]
            try:
                res = future.result()
                raw_pool.extend(res)
                source_stats[src_key] = {"raw_count": len(res), "status": "ok"}
            except Exception as exc:
                source_stats[src_key] = {"raw_count": 0, "status": f"error: {exc}"}
                if log_fn:
                    log_fn(f"[采集警告] 数据源 {src_key} 执行异常: {exc}")

    custom_keywords = settings.get("custom_keywords") or []
    merged_by_key: Dict[str, Dict[str, Any]] = {}
    title_to_key: Dict[str, str] = {}

    for raw in raw_pool:
        arxiv_id = raw.arxiv_id or extract_arxiv_id(raw.url)
        is_rel, rel_score, category_label, matched_kws = evaluate_relevance(
            raw.title,
            raw.raw_summary,
            dedicated_source=raw.dedicated_infra,
            custom_keywords=custom_keywords,
        )
        if not is_rel:
            continue

        canon_url = canonicalize_url(raw.url)
        primary_key = f"arxiv:{arxiv_id}" if arxiv_id else f"url:{canon_url}"
        tfp = _title_fingerprint(raw.title)
        if tfp and tfp in title_to_key and len(tfp) >= 20:
            primary_key = title_to_key[tfp]
        elif tfp and len(tfp) >= 20:
            title_to_key[tfp] = primary_key

        if primary_key not in merged_by_key:
            merged_by_key[primary_key] = {
                "title": raw.title,
                "url": f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else raw.url,
                "source_name": raw.source_name,
                "item_type": "paper" if arxiv_id else raw.item_type,
                "published_at": raw.published_at.isoformat(),
                "published_dt": raw.published_at,
                "authors": raw.authors,
                "raw_summary": raw.raw_summary,
                "full_text_hint": raw.full_text_hint,
                "arxiv_id": arxiv_id,
                "pdf_url": raw.pdf_url or (f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None),
                "discussion_url": raw.discussion_url,
                "dedicated_infra": raw.dedicated_infra,
                "metrics": dict(raw.metrics or {}),
                "source_badges": list(raw.source_badges or [raw.source_name]),
                "relevance_score": rel_score,
                "category": category_label,
                "matched_keywords": matched_kws,
            }
        else:
            existing = merged_by_key[primary_key]
            if raw.source_name == "arXiv":
                existing["source_name"] = "arXiv"
                existing["title"] = raw.title
            if len(raw.raw_summary or "") > len(existing.get("raw_summary") or ""):
                existing["raw_summary"] = raw.raw_summary
            if len(raw.full_text_hint or "") > len(existing.get("full_text_hint") or ""):
                existing["full_text_hint"] = raw.full_text_hint
            if raw.authors and not existing.get("authors"):
                existing["authors"] = raw.authors
            if raw.discussion_url and not existing.get("discussion_url"):
                existing["discussion_url"] = raw.discussion_url
            if raw.pdf_url and not existing.get("pdf_url"):
                existing["pdf_url"] = raw.pdf_url
            existing["dedicated_infra"] = existing["dedicated_infra"] or raw.dedicated_infra
            existing["relevance_score"] = max(existing["relevance_score"], rel_score)

            for mk, mv in (raw.metrics or {}).items():
                if isinstance(mv, (int, float)):
                    existing["metrics"][mk] = max(int(existing["metrics"].get(mk, 0) or 0), int(mv))
                elif mv and not existing["metrics"].get(mk):
                    existing["metrics"][mk] = mv

            for badge in raw.source_badges or []:
                if badge not in existing["source_badges"]:
                    existing["source_badges"].append(badge)

            for kw in matched_kws:
                if kw not in existing["matched_keywords"] and len(existing["matched_keywords"]) < 10:
                    existing["matched_keywords"].append(kw)

    final_items: List[Dict[str, Any]] = []
    for item in merged_by_key.values():
        heat = compute_heat_score(
            item["metrics"],
            source_type=item["item_type"],
            dedicated_source=item["dedicated_infra"],
        )
        item["heat_score"] = heat
        item["initial_rank_score"] = round(item["relevance_score"] * 0.55 + heat * 0.45, 2)
        item.pop("published_dt", None)
        final_items.append(item)

    final_items.sort(
        key=lambda x: (x["initial_rank_score"], x["heat_score"], x["published_at"]),
        reverse=True,
    )

    max_items = int(settings.get("max_total_items", 80) or 80)
    trimmed = final_items[:max_items]

    diagnostics = {
        "raw_total": len(raw_pool),
        "relevant_deduped_total": len(final_items),
        "kept_total": len(trimmed),
        "sources": source_stats,
    }
    if log_fn:
        log_fn(
            f"[跨源汇总] 共拉取原始条目 {len(raw_pool)} 条 -> 推理 Infra 相关性过滤与跨源去重后保留 {len(trimmed)} 条"
        )
    return trimmed, diagnostics
