"""Reddit Collector for r/LocalLLaMA and r/MachineLearning technical inference posts."""

from __future__ import annotations

from datetime import datetime
from typing import Callable, List, Optional

from .base import RawItem, http_get, is_in_window, parse_datetime_utc, strip_html_tags
from ..rss_fallback_helper import parse_reddit_rss_if_needed
from ..taxonomy import extract_arxiv_id

SUBREDDITS = [
    ("LocalLLaMA", 10),
    ("MachineLearning", 12),
]


def collect_reddit_posts(
    window_start: datetime,
    window_end: datetime,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[RawItem]:
    items: List[RawItem] = []
    reddit_headers = {
        "User-Agent": "windows:inferpulse.research.radar:v1.0 (by /u/inferpulse_reader)",
    }

    for sub, min_score in SUBREDDITS:
        loaded_via_json = False
        try:
            resp = http_get(
                f"https://www.reddit.com/r/{sub}/new.json",
                params={"limit": 85},
                headers=reddit_headers,
                timeout=15,
                retries=1,
            )
            children = ((resp.json() or {}).get("data") or {}).get("children") or []
            loaded_via_json = True
            for child in children:
                data = child.get("data") or {}
                pub_dt = parse_datetime_utc(data.get("created_utc"))
                if not is_in_window(pub_dt, window_start, window_end):
                    continue
                score = int(data.get("score") or 0)
                if score < min_score:
                    continue

                title = str(data.get("title") or "").strip()
                selftext = strip_html_tags(str(data.get("selftext") or ""), max_len=2500)
                permalink = f"https://www.reddit.com{data.get('permalink', '')}"
                ext_url = str(data.get("url") or "").strip()
                is_self = bool(data.get("is_self", False))
                target_url = permalink if (is_self or not ext_url) else ext_url
                comments = int(data.get("num_comments") or 0)
                arxiv_id = extract_arxiv_id(target_url) or extract_arxiv_id(selftext)

                items.append(
                    RawItem(
                        title=title,
                        url=f"https://arxiv.org/abs/{arxiv_id}" if arxiv_id else target_url,
                        source_name=f"Reddit r/{sub}",
                        item_type="paper" if arxiv_id else "community",
                        published_at=pub_dt,
                        authors=str(data.get("author") or ""),
                        raw_summary=selftext or f"Reddit r/{sub} 社区高热讨论（↑{score}, {comments} 评论）。",
                        full_text_hint=selftext if len(selftext) > 500 else "",
                        arxiv_id=arxiv_id,
                        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None,
                        discussion_url=permalink,
                        dedicated_infra=False,
                        metrics={"reddit_score": score, "comments": comments},
                        source_badges=[f"r/{sub} ↑{score}"],
                    )
                )
        except Exception:
            loaded_via_json = False

        if not loaded_via_json:
            fallback_items = parse_reddit_rss_if_needed(sub, window_start, window_end, reddit_headers, log_fn)
            items.extend(fallback_items)

    if log_fn:
        log_fn(f"[Reddit] 时间窗口内命中候选讨论 {len(items)} 条")
    return items
