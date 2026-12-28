"""Base types, HTTP fetching helper, and timezone-aware date window utilities for collectors."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import re
from typing import Any, Dict, List, Optional, Tuple

from dateutil import parser as date_parser
import pytz
import requests

DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "InferPulse/1.0 (+https://localhost/infer-infra-pulse)"
    ),
    "Accept": "application/xml,application/atom+xml,application/rss+xml,application/json,text/html,*/*;q=0.8",
}


@dataclass
class RawItem:
    title: str
    url: str
    source_name: str
    item_type: str
    published_at: datetime
    authors: str = ""
    raw_summary: str = ""
    full_text_hint: str = ""
    arxiv_id: Optional[str] = None
    pdf_url: Optional[str] = None
    discussion_url: Optional[str] = None
    dedicated_infra: bool = False
    metrics: Dict[str, Any] = field(default_factory=dict)
    source_badges: List[str] = field(default_factory=list)


def get_standard_window(
    now_dt: Optional[datetime] = None,
    tz_name: str = "Asia/Shanghai",
    anchor_hour: int = 10,
    anchor_minute: int = 0,
    window_hours: int = 48,
    mode: str = "standard_10am",
    custom_start_iso: Optional[str] = None,
    custom_end_iso: Optional[str] = None,
) -> Tuple[datetime, datetime]:
    try:
        tz = pytz.timezone(tz_name)
    except Exception:
        tz = pytz.timezone("Asia/Shanghai")

    if now_dt is None:
        now_local = datetime.now(tz)
    elif now_dt.tzinfo is None:
        now_local = tz.localize(now_dt)
    else:
        now_local = now_dt.astimezone(tz)

    if mode == "custom" and custom_start_iso and custom_end_iso:
        start_dt = parse_datetime_utc(custom_start_iso, default_tz=tz)
        end_dt = parse_datetime_utc(custom_end_iso, default_tz=tz)
        if start_dt and end_dt and start_dt < end_dt:
            return start_dt.astimezone(tz), end_dt.astimezone(tz)

    if mode == "rolling_48h":
        end_local = now_local
        start_local = end_local - timedelta(hours=window_hours)
        return start_local, end_local

    end_local = now_local.replace(hour=anchor_hour, minute=anchor_minute, second=0, microsecond=0)
    start_local = end_local - timedelta(hours=window_hours)
    return start_local, end_local


def parse_datetime_utc(value: Any, default_tz: Any = timezone.utc) -> Optional[datetime]:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            return value.replace(tzinfo=default_tz).astimezone(timezone.utc)
        return value.astimezone(timezone.utc)
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value), tz=timezone.utc)

    text = str(value).strip()
    if not text:
        return None
    if text.isdigit():
        return datetime.fromtimestamp(float(text), tz=timezone.utc)

    try:
        tzinfos = {
            "EST": -18000,
            "EDT": -14400,
            "CST": -21600,
            "CDT": -18000,
            "PST": -28800,
            "PDT": -25200,
            "GMT": 0,
            "UTC": 0,
        }
        dt = date_parser.parse(text, tzinfos=tzinfos)
        if dt.tzinfo is None:
            if hasattr(default_tz, "localize"):
                dt = default_tz.localize(dt)
            else:
                dt = dt.replace(tzinfo=default_tz)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def is_in_window(dt_utc: Optional[datetime], start_dt: datetime, end_dt: datetime) -> bool:
    if dt_utc is None:
        return False
    s_utc = start_dt.astimezone(timezone.utc)
    e_utc = end_dt.astimezone(timezone.utc)
    t_utc = dt_utc.astimezone(timezone.utc)
    return s_utc <= t_utc <= e_utc


def strip_html_tags(html_text: str, max_len: int = 2000) -> str:
    if not html_text:
        return ""
    cleaned = re.sub(r"<script[^>]*>.*?</script>", " ", html_text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<style[^>]*>.*?</style>", " ", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = (
        cleaned.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", '"')
        .replace("&#39;", "'")
    )
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    if len(cleaned) > max_len:
        return cleaned[:max_len].rstrip() + "..."
    return cleaned


def http_get(
    url: str,
    params: Optional[Dict[str, Any]] = None,
    headers: Optional[Dict[str, str]] = None,
    timeout: int = 20,
    retries: int = 2,
) -> requests.Response:
    merged_headers = dict(DEFAULT_HEADERS)
    if headers:
        merged_headers.update(headers)
    last_err: Optional[Exception] = None
    for attempt in range(retries + 1):
        try:
            resp = requests.get(url, params=params, headers=merged_headers, timeout=timeout)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            last_err = exc
            if attempt == retries:
                raise
    raise RuntimeError(f"HTTP GET failed for {url}: {last_err}")
