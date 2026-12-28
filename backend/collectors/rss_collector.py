"""RSS / Atom Feed Collector for Official Inference Infrastructure & AI Tech Blogs."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urljoin
import xml.etree.ElementTree as ET

from bs4 import BeautifulSoup

from .base import RawItem, http_get, is_in_window, parse_datetime_utc, strip_html_tags


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def _parse_feed_entries(xml_text: str, base_url: str) -> List[Dict[str, str]]:
    entries: List[Dict[str, str]] = []
    try:
        root = ET.fromstring(xml_text.strip())
        candidate_nodes = [
            elem for elem in root.iter() if _local_tag(elem.tag) in ("item", "entry")
        ]

        for node in candidate_nodes:
            title = ""
            link = ""
            pub_date = ""
            summary = ""
            content_full = ""
            author = ""

            for child in list(node):
                ctag = _local_tag(child.tag)
                text_val = (child.text or "").strip()
                if ctag == "title" and not title:
                    title = text_val
                elif ctag == "link":
                    href = child.attrib.get("href", "").strip()
                    rel = child.attrib.get("rel", "alternate").strip()
                    if href and (rel == "alternate" or not link):
                        link = urljoin(base_url, href)
                    elif text_val and not link:
                        link = urljoin(base_url, text_val)
                elif ctag in ("pubdate", "published", "updated", "date") and not pub_date:
                    pub_date = text_val
                elif ctag in ("description", "summary") and not summary:
                    summary = text_val
                elif ctag in ("encoded", "content") and not content_full:
                    content_full = text_val
                elif ctag in ("creator", "author") and not author:
                    if text_val:
                        author = text_val
                    else:
                        for sub in list(child):
                            if _local_tag(sub.tag) == "name" and sub.text:
                                author = sub.text.strip()

            if title and link:
                entries.append(
                    {
                        "title": strip_html_tags(title, max_len=300),
                        "link": link,
                        "pub_date": pub_date,
                        "summary": summary or content_full,
                        "content_full": content_full or summary,
                        "author": author,
                    }
                )
        return entries
    except Exception:
        soup = BeautifulSoup(xml_text, "xml")
        nodes = soup.find_all(["item", "entry"])
        for node in nodes:
            t_node = node.find("title")
            l_node = node.find("link")
            link = ""
            if l_node:
                link = l_node.get("href") or l_node.get_text(strip=True)
            d_node = (
                node.find("pubDate")
                or node.find("published")
                or node.find("updated")
                or node.find("dc:date")
            )
            s_node = node.find("description") or node.find("summary")
            c_node = node.find("content:encoded") or node.find("content")
            if t_node and link:
                entries.append(
                    {
                        "title": strip_html_tags(t_node.get_text(" ", strip=True), max_len=300),
                        "link": urljoin(base_url, link),
                        "pub_date": d_node.get_text(strip=True) if d_node else "",
                        "summary": s_node.get_text(" ", strip=True) if s_node else "",
                        "content_full": c_node.get_text(" ", strip=True) if c_node else "",
                        "author": "",
                    }
                )
        return entries


def collect_rss_blogs(
    feeds: List[Dict[str, Any]],
    window_start: datetime,
    window_end: datetime,
    log_fn: Optional[Callable[[str], None]] = None,
) -> List[RawItem]:
    items: List[RawItem] = []

    for feed_cfg in feeds:
        if not feed_cfg.get("enabled", True):
            continue
        name = str(feed_cfg.get("name") or "Tech Blog")
        url = str(feed_cfg.get("url") or "").strip()
        dedicated = bool(feed_cfg.get("dedicated_infra", False))
        if not url:
            continue

        try:
            resp = http_get(url, timeout=18, retries=1)
            parsed_entries = _parse_feed_entries(resp.text, url)
        except Exception as exc:
            if log_fn:
                log_fn(f"[技术博客] {name} 抓取跳过: {exc}")
            continue

        for entry in parsed_entries:
            pub_dt = parse_datetime_utc(entry.get("pub_date"))
            if not is_in_window(pub_dt, window_start, window_end):
                continue

            clean_summary = strip_html_tags(entry.get("summary", ""), max_len=1800)
            full_hint = strip_html_tags(entry.get("content_full", ""), max_len=45000)

            items.append(
                RawItem(
                    title=entry["title"],
                    url=entry["link"],
                    source_name=name,
                    item_type="blog",
                    published_at=pub_dt,
                    authors=entry.get("author", ""),
                    raw_summary=clean_summary,
                    full_text_hint=full_hint if len(full_hint) > 600 else "",
                    dedicated_infra=dedicated,
                    metrics={},
                    source_badges=[name],
                )
            )

    if log_fn:
        log_fn(f"[技术博客 RSS] 时间窗口内命中博文 {len(items)} 篇")
    return items
