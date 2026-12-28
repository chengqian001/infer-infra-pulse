"""Automated unit and integration tests for InferPulse."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sys

import pytz
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app import create_app
from backend.collectors.base import get_standard_window, is_in_window, parse_datetime_utc
from backend.collectors.rss_collector import _parse_feed_entries, _parse_html_dated_blog_entries
from backend.config import DATA_DIR, TMP_DIR
from backend.database import Database
from backend.llm_client import extract_json_payload
from backend.pipeline import PipelineRunner
from backend.scheduler import DailyScheduler
from backend.static_site_builder import export_digest_to_archive_and_site
from backend.taxonomy import canonicalize_url, evaluate_relevance, extract_arxiv_id
from cli_run import apply_env_settings


def test_storage_located_on_e_drive():
    assert str(PROJECT_ROOT).upper().startswith("E:")
    assert str(DATA_DIR).upper().startswith("E:")
    assert str(TMP_DIR).upper().startswith("E:")


def test_standard_10am_48h_window():
    tz = pytz.timezone("Asia/Shanghai")
    fake_now = tz.localize(datetime(2026, 12, 28, 12, 55, 0))
    w_start, w_end = get_standard_window(
        now_dt=fake_now,
        tz_name="Asia/Shanghai",
        anchor_hour=10,
        anchor_minute=0,
        window_hours=48,
        mode="standard_10am",
    )
    assert w_end.strftime("%Y-%m-%d %H:%M") == "2026-12-28 10:00"
    assert w_start.strftime("%Y-%m-%d %H:%M") == "2026-12-26 10:00"

    inside_dt = parse_datetime_utc("2026-12-27T03:00:00Z")
    assert is_in_window(inside_dt, w_start, w_end) is True

    before_dt = parse_datetime_utc("2026-12-26T01:59:00Z")
    assert is_in_window(before_dt, w_start, w_end) is False

    after_dt = parse_datetime_utc("2026-12-28T02:05:00Z")
    assert is_in_window(after_dt, w_start, w_end) is False


def test_inference_infra_relevance_and_categorization():
    ok_kv, score_kv, cat_kv, kws_kv = evaluate_relevance(
        "RadixKV: Prefix-Aware KV Cache Compression and Offloading for Disaggregated LLM Serving",
        "We reduce TTFT and memory bandwidth pressure in vLLM and SGLang across GPU clusters.",
    )
    assert ok_kv is True
    assert score_kv >= 6.0
    assert cat_kv in ("KV Cache 与长上下文优化", "推理引擎与集群调度")
    assert any("kv" in k or "vllm" in k for k in kws_kv)

    ok_noise, _score_n, _, _ = evaluate_relevance(
        "3D U-Net for Brain Tumor Medical Image Segmentation on MRI Scans",
        "We evaluate dice similarity scores across hospital clinical cohorts.",
    )
    assert ok_noise is False


def test_url_and_arxiv_normalization():
    assert extract_arxiv_id("https://arxiv.org/pdf/2512.09876v2.pdf") == "2512.09876"
    assert canonicalize_url("https://arxiv.org/pdf/2512.09876v2.pdf") == "https://arxiv.org/abs/2512.09876"
    assert (
        canonicalize_url("https://blog.vllm.ai/2026/12/27/pd-serving/?utm_source=twitter&ref=hn")
        == "https://blog.vllm.ai/2026/12/27/pd-serving"
    )


def test_llm_json_extractor_handles_reasoning_tags_and_fences():
    raw = """<think>Let me score...</think>
```json
{
  "items": [
    {"idx": 0, "llm_score": 9.1, "title_zh": "测试标题",}
  ]
}
```"""
    parsed = extract_json_payload(raw)
    assert parsed["items"][0]["llm_score"] == 9.1


def test_rss_and_atom_parser():
    sample_atom = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>SGLang v0.5 Zero-Overhead Scheduler</title>
        <link rel="alternate" href="https://lmsys.org/blog/2026-12-27-sglang/"/>
        <updated>2026-12-27T08:30:00Z</updated>
        <summary>Deep dive into CPU overhead elimination for LLM serving.</summary>
      </entry>
    </feed>"""
    entries = _parse_feed_entries(sample_atom, "https://lmsys.org/rss.xml")
    assert len(entries) == 1
    assert entries[0]["link"] == "https://lmsys.org/blog/2026-12-27-sglang/"

    sample_html = """<html><body>
      <div class="post"><a href="/2026/12/27/vllm-v1-disaggregated.html">vLLM V1 Disaggregated Serving Architecture</a></div>
      <div class="post"><a href="/blog/2026-12-28-sglang-ep/">SGLang Large-Scale MoE Expert Parallelism</a></div>
    </body></html>"""
    html_entries = _parse_html_dated_blog_entries(sample_html, "https://blog.vllm.ai/")
    assert len(html_entries) == 2
    assert html_entries[0]["pub_date"] == "2026-12-27T12:00:00Z"
    assert html_entries[1]["pub_date"] == "2026-12-28T12:00:00Z"


def test_database_scheduler_and_flask_routes(tmp_path):
    db = Database(db_path=tmp_path / "test.db")
    db.save_settings({"llm_api_key": "sk-test-1234567890", "schedule_hour": 10})
    db.save_settings({"llm_api_key": "********", "top_k_deep_read": 5})
    s = db.get_settings()
    assert s["llm_api_key"] == "sk-test-1234567890"
    assert s["top_k_deep_read"] == 5

    d_id = db.create_digest("2026-12-26T10:00:00+08:00", "2026-12-28T10:00:00+08:00", "scheduled", "running")
    inserted = db.insert_items_for_digest(
        d_id,
        [
            {
                "title": "DeepEP: Efficient MoE All-to-All Communication",
                "url": "https://arxiv.org/abs/2612.00001",
                "source_name": "arXiv",
                "item_type": "paper",
                "published_at": "2026-12-27T05:00:00+00:00",
                "raw_summary": "High throughput RDMA and NVLink kernels for MoE inference.",
                "relevance_score": 9.2,
                "heat_score": 8.5,
                "initial_rank_score": 8.9,
                "source_badges": ["arXiv"],
                "matched_keywords": ["deepep", "moe"],
            }
        ],
    )
    item_id = inserted[0]["id"]
    db.save_item_deep_dive(item_id, True, "### 核心导读\nNVLink 与 RDMA 异步流水线。", "Full paper", "PDF")
    db.update_digest(d_id, status="completed", total_items=1, selected_count=1, overview_markdown="MoE 通信。")

    pipeline = PipelineRunner(db)
    sched = DailyScheduler(db, pipeline)
    assert sched.get_status()["schedule_time"] == "10:00"

    app = create_app(start_scheduler=False)
    client = app.test_client()
    assert client.get("/").status_code == 200
    assert client.get("/api/bootstrap").status_code == 200
    assert client.get("/static/css/style.css").status_code == 200
    assert client.get("/static/js/app.js").status_code == 200


def test_github_actions_static_site_builder_and_env(tmp_path, monkeypatch):
    db = Database(db_path=tmp_path / "ci.db")
    monkeypatch.setenv("LLM_API_KEY", "sk-ci-secret-9999")
    monkeypatch.setenv("LLM_DEEP_MODEL", "deepseek-reasoner")
    monkeypatch.setenv("CUSTOM_KEYWORDS", "Mooncake, FlashMLA")

    applied = apply_env_settings(db, top_k_override=3)
    assert applied["llm_api_key"] == "sk-ci-secret-9999"
    assert applied["top_k_deep_read"] == 3

    archives_dir = tmp_path / "archives"
    reports_dir = tmp_path / "reports"
    site_dir = tmp_path / "site"

    d1 = db.create_digest("2026-12-26T10:00:00+08:00", "2026-12-28T10:00:00+08:00", "scheduled", "completed")
    outputs = export_digest_to_archive_and_site(db, d1, archives_dir=archives_dir, reports_dir=reports_dir, site_dir=site_dir)
    assert outputs["latest_md"].exists()
    assert (site_dir / ".nojekyll").exists()
    assert (site_dir / "index.html").exists()


def test_github_workflow_yaml_and_gitignore():
    wf_path = PROJECT_ROOT / ".github" / "workflows" / "daily_inferpulse.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    triggers = wf.get("on") or wf.get(True)
    assert triggers["schedule"][0]["cron"] == "0 2 * * *"
    assert "deploy_pages" in wf["jobs"]
    assert "data/*.db" in (PROJECT_ROOT / ".gitignore").read_text(encoding="utf-8")
