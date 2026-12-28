"""GitHub Core Inference Engine Releases Collector via rate-limit-free Atom feeds."""

from __future__ import annotations

from datetime import datetime
from typing import Callable, List, Optional

from .base import RawItem, http_get, is_in_window, parse_datetime_utc, strip_html_tags
from .rss_collector import _parse_feed_entries


def collect_github_releases(
    repos: List[str],
    window_start: datetime,
    window_end: datetime,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[RawItem]:
    items: List[RawItem] = []

    for repo in repos:
        repo_clean = repo.strip().strip("/")
        if not repo_clean or "/" not in repo_clean:
            continue
        atom_url = f"https://github.com/{repo_clean}/releases.atom"
        try:
            resp = http_get(atom_url, timeout=15, retries=1)
            entries = _parse_feed_entries(resp.text, atom_url)
        except Exception as exc:
            if log_fn:
                log_fn(f"[GitHub Releases] {repo_clean} 获取跳过: {exc}")
            continue

        for entry in entries[:6]:
            pub_dt = parse_datetime_utc(entry.get("pub_date"))
            if not is_in_window(pub_dt, window_start, window_end):
                continue

            raw_notes = strip_html_tags(entry.get("content_full") or entry.get("summary") or "", max_len=25000)
            if len(raw_notes) < 80 and "nightly" in entry["title"].lower():
                continue

            title = f"[{repo_clean} Release] {entry['title']}"
            items.append(
                RawItem(
                    title=title,
                    url=entry["link"],
                    source_name=f"GitHub ({repo_clean})",
                    item_type="release",
                    published_at=pub_dt,
                    authors=entry.get("author") or repo_clean.split("/")[0],
                    raw_summary=raw_notes[:1600] if raw_notes else f"{repo_clean} 发布新版本 {entry['title']}",
                    full_text_hint=raw_notes,
                    dedicated_infra=True,
                    metrics={},
                    source_badges=[f"GitHub {repo_clean.split('/')[-1]}"],
                )
            )

    if log_fn:
        log_fn(f"[GitHub Releases] 时间窗口内命中核心框架新版本 {len(items)} 个")
    return items
