"""InferPulse Web Application Entrypoint & REST API."""

from __future__ import annotations

import argparse
import threading
import webbrowser

from flask import Flask, Response, jsonify, render_template, request

from backend.config import LLM_PROVIDER_PRESETS
from backend.database import Database
from backend.llm_client import LLMClient
from backend.pipeline import PipelineRunner
from backend.scheduler import DailyScheduler


def create_app(start_scheduler: bool = True) -> Flask:
    app = Flask(__name__, template_folder="templates", static_folder="static")
    if hasattr(app, "json") and hasattr(app.json, "ensure_ascii"):
        app.json.ensure_ascii = False
    else:
        app.config["JSON_AS_ASCII"] = False

    db = Database()
    pipeline = PipelineRunner(db)
    scheduler = DailyScheduler(db, pipeline)
    if start_scheduler:
        scheduler.start()

    app.extensions["db"] = db
    app.extensions["pipeline"] = pipeline
    app.extensions["scheduler"] = scheduler

    def _sanitize_settings(raw_settings: dict) -> dict:
        out = dict(raw_settings)
        key = str(out.get("llm_api_key") or "").strip()
        out["has_api_key"] = bool(key) or (
            "localhost" in str(out.get("llm_base_url", ""))
            or "127.0.0.1" in str(out.get("llm_base_url", ""))
        )
        if key:
            out["llm_api_key_preview"] = f"{key[:4]}...{key[-4:]}" if len(key) > 8 else "已配置"
            out["llm_api_key"] = "********"
        else:
            out["llm_api_key_preview"] = ""
            out["llm_api_key"] = ""
        return out

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/bootstrap")
    def api_bootstrap():
        settings = db.get_settings()
        digests = db.list_digests(limit=50)
        latest_detail = None
        if digests:
            latest_id = digests[0]["id"]
            latest_detail = {
                "digest": digests[0],
                "items": db.get_items_for_digest(latest_id),
            }
        return jsonify(
            {
                "settings": _sanitize_settings(settings),
                "presets": LLM_PROVIDER_PRESETS,
                "scheduler": scheduler.get_status(),
                "pipeline": pipeline.get_live_status(),
                "digests": digests,
                "latest": latest_detail,
            }
        )

    @app.route("/api/status")
    def api_status():
        return jsonify(
            {
                "pipeline": pipeline.get_live_status(),
                "scheduler": scheduler.get_status(),
            }
        )

    @app.route("/api/digests")
    def api_list_digests():
        return jsonify({"digests": db.list_digests(limit=60)})

    @app.route("/api/digests/<int:digest_id>")
    def api_get_digest(digest_id: int):
        digest = db.get_digest(digest_id)
        if not digest:
            return jsonify({"error": "未找到该期日报"}), 404
        items = db.get_items_for_digest(digest_id)
        return jsonify({"digest": digest, "items": items})

    @app.route("/api/digests/<int:digest_id>", methods=["DELETE"])
    def api_delete_digest(digest_id: int):
        db.delete_digest(digest_id)
        return jsonify({"ok": True})

    @app.route("/api/digests/<int:digest_id>/export.md")
    def api_export_markdown(digest_id: int):
        md_content = db.export_digest_markdown(digest_id)
        filename = f"inferpulse_digest_{digest_id}.md"
        return Response(
            md_content,
            mimetype="text/markdown; charset=utf-8",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    @app.route("/api/run", methods=["POST"])
    def api_trigger_run():
        body = request.get_json(silent=True) or {}
        window_mode = str(body.get("window_mode") or "standard_10am")
        custom_start = body.get("custom_start")
        custom_end = body.get("custom_end")
        crawl_only = bool(body.get("crawl_only", False))

        ok, msg = pipeline.start_run_async(
            trigger_type="manual",
            window_mode=window_mode,
            custom_start_iso=custom_start,
            custom_end_iso=custom_end,
            crawl_only=crawl_only,
        )
        if not ok:
            return jsonify({"ok": False, "error": msg}), 409
        return jsonify({"ok": True, "message": msg})

    @app.route("/api/digests/<int:digest_id>/analyze", methods=["POST"])
    def api_analyze_existing_digest(digest_id: int):
        ok, msg = pipeline.rerun_ai_on_digest_async(digest_id)
        if not ok:
            return jsonify({"ok": False, "error": msg}), 409
        return jsonify({"ok": True, "message": msg})

    @app.route("/api/items/<int:item_id>/deep-read", methods=["POST"])
    def api_deep_read_item(item_id: int):
        try:
            result = pipeline.deep_read_item_on_demand(item_id)
            updated_item = db.get_item(item_id)
            return jsonify({"ok": True, "result": result, "item": updated_item})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/items/<int:item_id>/qa", methods=["GET", "POST"])
    def api_item_qa(item_id: int):
        if request.method == "GET":
            return jsonify({"history": db.get_item_qa_history(item_id)})

        body = request.get_json(silent=True) or {}
        question = str(body.get("question") or "").strip()
        if not question:
            return jsonify({"ok": False, "error": "问题不能为空"}), 400
        try:
            qa = pipeline.answer_item_question(item_id, question)
            return jsonify({"ok": True, "qa": qa})
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    @app.route("/api/settings", methods=["GET", "POST"])
    def api_settings():
        if request.method == "GET":
            return jsonify(
                {
                    "settings": _sanitize_settings(db.get_settings()),
                    "presets": LLM_PROVIDER_PRESETS,
                }
            )
        body = request.get_json(silent=True) or {}
        updated = db.save_settings(body)
        return jsonify(
            {
                "ok": True,
                "settings": _sanitize_settings(updated),
                "scheduler": scheduler.get_status(),
            }
        )

    @app.route("/api/settings/test-llm", methods=["POST"])
    def api_test_llm():
        body = request.get_json(silent=True) or {}
        current = db.get_settings()
        merged = dict(current)
        for k, v in body.items():
            if k == "llm_api_key" and v == "********":
                continue
            merged[k] = v
        try:
            client = LLMClient(merged)
            res = client.test_connection()
            return jsonify(res)
        except Exception as exc:
            return jsonify({"ok": False, "error": str(exc)}), 400

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="InferPulse - 推理 Infra 每日雷达与精读系统")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址 (默认 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8765, help="监听端口 (默认 8765)")
    parser.add_argument("--open-browser", action="store_true", help="启动后自动打开默认浏览器")
    args = parser.parse_args()

    flask_app = create_app(start_scheduler=True)
    url = f"http://{args.host}:{args.port}"
    print(f"\n========================================================")
    print(f"  InferPulse · 推理 Infra 每日热点雷达与精读系统已启动")
    print(f"  本地访问地址: {url}")
    print(f"  数据存储位置: E:\\infer-infra-pulse\\data (不占用 C 盘空间)")
    print(f"  定时任务已就绪: 默认每日 10:00 自动检索过去 48 小时热点")
    print(f"========================================================\n")

    if args.open_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()

    flask_app.run(host=args.host, port=args.port, debug=False, threaded=True)
