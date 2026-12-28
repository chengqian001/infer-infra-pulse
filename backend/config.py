"""Configuration defaults, curated data sources, and LLM provider presets."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
TMP_DIR = DATA_DIR / "tmp"
DATA_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR.mkdir(parents=True, exist_ok=True)

# Keep temporary files inside the project drive (e.g., E:\) instead of C:\Users\...\Temp
os.environ.setdefault("TMP", str(TMP_DIR))
os.environ.setdefault("TEMP", str(TMP_DIR))

DB_PATH = DATA_DIR / "inferpulse.db"

# Curated official technical blog RSS/Atom feeds focused on AI/LLM Inference Infrastructure
DEFAULT_RSS_FEEDS: List[Dict[str, Any]] = [
    {
        "name": "vLLM Official Blog",
        "url": "https://blog.vllm.ai/",
        "feed_type": "html_dated_links",
        "dedicated_infra": True,
        "enabled": True,
    },
    {
        "name": "LMSYS Org Blog (SGLang / FastChat)",
        "url": "https://lmsys.org/blog/",
        "feed_type": "html_dated_links",
        "dedicated_infra": True,
        "enabled": True,
    },
    {
        "name": "NVIDIA Technical Blog",
        "url": "https://developer.nvidia.com/blog/feed/",
        "dedicated_infra": False,
        "enabled": True,
    },
    {
        "name": "PyTorch Official Blog",
        "url": "https://pytorch.org/blog/feed.xml",
        "dedicated_infra": False,
        "enabled": True,
    },
    {
        "name": "Hugging Face Blog",
        "url": "https://huggingface.co/blog/feed.xml",
        "dedicated_infra": False,
        "enabled": True,
    },
    {
        "name": "Modular Blog (MAX / Mojo)",
        "url": "https://www.modular.com/blog/rss.xml",
        "dedicated_infra": True,
        "enabled": True,
    },
    {
        "name": "SemiAnalysis (AI Infra & Hardware)",
        "url": "https://www.semianalysis.com/feed",
        "dedicated_infra": False,
        "enabled": True,
    },
    {
        "name": "Lilian Weng Blog",
        "url": "https://lilianweng.github.io/index.xml",
        "dedicated_infra": False,
        "enabled": True,
    },
    {
        "name": "Sebastian Raschka Ahead of AI",
        "url": "https://magazine.sebastianraschka.com/feed",
        "dedicated_infra": False,
        "enabled": True,
    },
    {
        "name": "Simon Willison Weblog",
        "url": "https://simonwillison.net/atom/everything/",
        "dedicated_infra": False,
        "enabled": True,
    },
]

# Core open-source Inference Infra repositories monitored for major technical releases
DEFAULT_GITHUB_REPOS: List[str] = [
    "vllm-project/vllm",
    "sgl-project/sglang",
    "NVIDIA/TensorRT-LLM",
    "ggml-org/llama.cpp",
    "flashinfer-ai/flashinfer",
    "Dao-AILab/flash-attention",
    "kvcache-ai/Mooncake",
    "deepseek-ai/DeepEP",
    "deepseek-ai/FlashMLA",
    "ai-dynamo/dynamo",
    "triton-lang/triton",
]

LLM_PROVIDER_PRESETS: Dict[str, Dict[str, str]] = {
    "openai_compatible": {
        "label": "OpenAI 兼容接口 (OpenAI / DeepSeek / 硅基流动 / 百炼 / OpenRouter / 本地模型)",
        "base_url": "https://api.openai.com/v1",
        "fast_model": "gpt-4o-mini",
        "deep_model": "gpt-4o",
    },
    "deepseek": {
        "label": "DeepSeek 官方 API",
        "base_url": "https://api.deepseek.com/v1",
        "fast_model": "deepseek-chat",
        "deep_model": "deepseek-reasoner",
    },
    "gemini": {
        "label": "Google Gemini 官方 API",
        "base_url": "https://generativelanguage.googleapis.com/v1beta",
        "fast_model": "gemini-2.5-flash",
        "deep_model": "gemini-2.5-pro",
    },
    "anthropic": {
        "label": "Anthropic Claude 官方 API",
        "base_url": "https://api.anthropic.com/v1",
        "fast_model": "claude-3-5-haiku-latest",
        "deep_model": "claude-sonnet-4-20250514",
    },
}

DEFAULT_SETTINGS: Dict[str, Any] = {
    # Schedule settings: run daily at 10:00 covering [T-48h 10:00, T 10:00]
    "schedule_enabled": True,
    "schedule_hour": 10,
    "schedule_minute": 0,
    "window_hours": 48,
    "timezone": os.environ.get("INFERPULSE_TZ", "Asia/Shanghai"),
    "catch_up_on_startup": False,
    # LLM settings
    "llm_provider": os.environ.get("INFERPULSE_LLM_PROVIDER", "openai_compatible"),
    "llm_base_url": os.environ.get("INFERPULSE_LLM_BASE_URL", "https://api.deepseek.com/v1"),
    "llm_api_key": os.environ.get("INFERPULSE_LLM_API_KEY", ""),
    "llm_fast_model": os.environ.get("INFERPULSE_FAST_MODEL", "deepseek-chat"),
    "llm_deep_model": os.environ.get("INFERPULSE_DEEP_MODEL", "deepseek-chat"),
    "llm_temperature": 0.25,
    # Selection & crawling controls
    "top_k_deep_read": 4,
    "max_total_items": 80,
    "enable_arxiv": True,
    "enable_hf_papers": True,
    "enable_rss_blogs": True,
    "enable_hackernews": True,
    "enable_reddit": True,
    "enable_github_releases": True,
    "custom_keywords": [],
    "rss_feeds": DEFAULT_RSS_FEEDS,
    "github_repos": DEFAULT_GITHUB_REPOS,
}
