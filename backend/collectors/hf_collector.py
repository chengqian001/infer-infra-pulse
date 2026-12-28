"""Hugging Face Daily Papers Collector for community-curated hot papers."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import re
from typing import Callable, List, Optional

from .base import RawItem, http_get, is_in_window, parse_datetime_utc


def collect_hf_daily_papers(
    window_start: datetime,
    window_end: datetime,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[RawItem]:
    s_utc = window_start.astimezone(timezone.utc)
    e_utc = window_end.astimezone(timezone.utc)

    dates_to_check: List[str] = []
    cursor = (s_utc - timedelta(hours=6)).date()
    end_date = e_utc.date()
    while cursor <= end_date:
        dates_to_check.append(cursor.isoformat())
        cursor += timedelta(days=1)

    seen_ids = set()
    items: List[RawItem] = []

    for date_str in dates_to_check[-4:]:
        try:
            resp = http_get(
                "https://huggingface.co/api/daily_papers",
                params={"date": date_str},
                timeout=20,
            )
            entries = resp.json()
            if not isinstance(entries, list):
                continue
        except Exception as exc:
            if log_fn:
                log_fn(f"[HF Papers] 日期 {date_str} 获取跳过: {exc}")
            continue

        for record in entries:
            paper = record.get("paper") or {}
            arxiv_id = str(paper.get("id") or "").strip()
            if not arxiv_id or arxiv_id in seen_ids:
                continue

            hf_pub_dt = parse_datetime_utc(record.get("publishedAt"))
            paper_pub_dt = parse_datetime_utc(paper.get("publishedAt"))

            effective_dt = None
            if is_in_window(hf_pub_dt, window_start, window_end):
                effective_dt = hf_pub_dt
            elif is_in_window(paper_pub_dt, window_start, window_end):
                effective_dt = paper_pub_dt

            if effective_dt is None:
                continue

            seen_ids.add(arxiv_id)
            title = re.sub(r"\s+", " ", str(paper.get("title") or record.get("title") or "")).strip()
            summary = re.sub(
                r"\s+",
                " ",
                str(paper.get("ai_summary") or paper.get("summary") or record.get("summary") or ""),
            ).strip()

            authors_raw = paper.get("authors") or []
            author_names = []
            for a in authors_raw[:6]:
                if isinstance(a, dict):
                    name = a.get("name") or (a.get("user") or {}).get("fullname") or ""
                    if name:
                        author_names.append(str(name).strip())
            authors_str = ", ".join(author_names) + (" et al." if len(authors_raw) > 6 else "")

            upvotes = int(paper.get("upvotes") or record.get("paper", {}).get("upvotes") or 0)
            comments = int(record.get("numComments") or 0)
            github_repo = paper.get("githubRepo") or ""
            github_stars = int(paper.get("githubStars") or 0)

            badge = f"HF Papers ↑{upvotes}" if upvotes > 0 else "HF Papers"
            items.append(
                RawItem(
                    title=title,
                    url=f"https://arxiv.org/abs/{arxiv_id}",
                    source_name="HuggingFace Daily Papers",
                    item_type="paper",
                    published_at=effective_dt,
                    authors=authors_str,
                    raw_summary=summary,
                    arxiv_id=arxiv_id,
                    pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf",
                    discussion_url=f"https://huggingface.co/papers/{arxiv_id}",
                    dedicated_infra=False,
                    metrics={
                        "hf_upvotes": upvotes,
                        "comments": comments,
                        "github_repo": github_repo,
                        "github_stars": github_stars,
                    },
                    source_badges=[badge],
                )
            )

    if log_fn:
        log_fn(f"[HF Papers] 时间窗口内命中热点论文 {len(items)} 篇")
    return items
