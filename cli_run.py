"""Headless CLI Runner for GitHub Actions and unattended cron execution."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from backend.config import BASE_DIR
from backend.database import Database
from backend.pipeline import PipelineRunner
from backend.static_site_builder import export_digest_to_archive_and_site


def apply_env_settings(db: Database, top_k_override: int | None = None) -> dict:
    updates = {}

    api_key = (
        os.environ.get("LLM_API_KEY")
        or os.environ.get("INFERPULSE_LLM_API_KEY")
        or ""
    ).strip()
    if api_key:
        updates["llm_api_key"] = api_key

    provider = (
        os.environ.get("LLM_PROVIDER")
        or os.environ.get("INFERPULSE_LLM_PROVIDER")
        or ""
    ).strip()
    if provider:
        updates["llm_provider"] = provider

    base_url = (
        os.environ.get("LLM_BASE_URL")
        or os.environ.get("INFERPULSE_LLM_BASE_URL")
        or ""
    ).strip()
    if base_url:
        updates["llm_base_url"] = base_url

    fast_model = (
        os.environ.get("LLM_FAST_MODEL")
        or os.environ.get("INFERPULSE_FAST_MODEL")
        or ""
    ).strip()
    if fast_model:
        updates["llm_fast_model"] = fast_model

    deep_model = (
        os.environ.get("LLM_DEEP_MODEL")
        or os.environ.get("INFERPULSE_DEEP_MODEL")
        or ""
    ).strip()
    if deep_model:
        updates["llm_deep_model"] = deep_model

    tz_name = os.environ.get("INFERPULSE_TZ", "").strip()
    if tz_name:
        updates["timezone"] = tz_name

    env_top_k = os.environ.get("TOP_K_DEEP_READ", "").strip()
    if top_k_override is not None:
        updates["top_k_deep_read"] = max(1, min(10, int(top_k_override)))
    elif env_top_k.isdigit():
        updates["top_k_deep_read"] = max(1, min(10, int(env_top_k)))

    custom_kws = os.environ.get("CUSTOM_KEYWORDS", "").strip()
    if custom_kws:
        updates["custom_keywords"] = [x.strip() for x in custom_kws.split(",") if x.strip()]

    if updates:
        return db.save_settings(updates)
    return db.get_settings()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="InferPulse Headless CLI Runner (GitHub Actions / Cron)"
    )
    parser.add_argument(
        "--window-mode",
        default="standard_10am",
        choices=["standard_10am", "rolling_48h"],
        help="检索时间窗口模式：standard_10am (前天10:00->今天10:00) 或 rolling_48h (过去48小时)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="精选深度精读篇数 (默认读取配置或 TOP_K_DEEP_READ=4)",
    )
    parser.add_argument(
        "--crawl-only",
        action="store_true",
        help="仅采集数据源，不调用大模型 API",
    )
    parser.add_argument(
        "--site-dir",
        default=str(BASE_DIR / "site"),
        help="生成的静态站点输出目录 (默认 ./site)",
    )
    args = parser.parse_args()

    ci_db_path = Path(os.environ.get("INFERPULSE_DB_PATH", str(BASE_DIR / "data" / "inferpulse_ci.db")))
    db = Database(db_path=ci_db_path)
    settings = apply_env_settings(db, top_k_override=args.top_k)

    has_key = bool(str(settings.get("llm_api_key") or "").strip())
    if not has_key and not args.crawl_only:
        print(
            "[提示] 未检测到环境变量 LLM_API_KEY，本次将自动以「仅采集模式」运行。"
            "请在 GitHub 仓库 Settings -> Secrets and variables -> Actions 中添加 LLM_API_KEY 以启用全量中文介绍与深度精读！",
            flush=True,
        )

    runner = PipelineRunner(db, echo_stdout=True)
    digest_id = runner.run_sync(
        trigger_type="scheduled",
        window_mode=args.window_mode,
        crawl_only=args.crawl_only,
        raise_on_error=True,
    )

    outputs = export_digest_to_archive_and_site(
        db=db,
        digest_id=digest_id,
        archives_dir=BASE_DIR / "data" / "archives",
        reports_dir=BASE_DIR / "reports",
        site_dir=Path(args.site_dir),
    )

    print("\n========================================================", flush=True)
    print(f"  日报构建与静态站点导出完成！(Digest #{digest_id})", flush=True)
    print(f"  JSON 归档: {outputs['archive_json']}", flush=True)
    print(f"  Markdown 报告: {outputs['report_md']}", flush=True)
    print(f"  GitHub Pages 静态目录: {outputs['site_dir']}", flush=True)
    print("========================================================\n", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
