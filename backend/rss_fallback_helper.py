"""Fallback Atom RSS helper for Reddit when JSON endpoints apply strict rate limits."""

from __future__ import annotations

from datetime import datetime
from typing import Callable, Dict, List, Optional

from .collectors.base import RawItem, http_get, is_in_window, parse_datetime_utc, strip_html_tags
from .collectors.rss_collector import _parse_feed_entries


def parse_reddit_rss_if_needed(
    subreddit: str,
    window_start: datetime,
    window_end: datetime,
    headers: Dict[str, str],
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[RawItem]:
    items: List[RawItem] = []
    rss_url = f"https://www.reddit.com/r/{subreddit}/new/.rss"
    try:
        resp = http_get(rss_url, headers=headers, timeout=15, retries=1)
        entries = _parse_feed_entries(resp.text, rss_url)
        for entry in entries:
            pub_dt = parse_datetime_utc(entry.get("pub_date"))
            if not is_in_window(pub_dt, window_start, window_end):
                continue
            summary = strip_html_tags(entry.get("summary", ""), max_len=1800)
            items.append(
                RawItem(
                    title=entry["title"],
                    url=entry["link"],
                    source_name=f"Reddit r/{subreddit}",
                    item_type="community",
                    published_at=pub_dt,
                    authors=entry.get("author", ""),
                    raw_summary=summary,
                    discussion_url=entry["link"],
                    dedicated_infra=False,
                    metrics={"reddit_score": 10},
                    source_badges=[f"r/{subreddit}"],
                )
            )
    except Exception as exc:
        if log_fn:
            log_fn(f"[Reddit] r/{subreddit} 请求跳过: {exc}")
    return items
