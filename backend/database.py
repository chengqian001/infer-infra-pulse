"""SQLite persistence layer for digests, discovered papers/blogs, deep-dive reports, Q&A, and settings."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, Dict, List, Optional

from .config import DB_PATH, DEFAULT_SETTINGS


class Database:
    def __init__(self, db_path: Path = DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_schema(self) -> None:
        with self._write_lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS settings (
                    key TEXT PRIMARY KEY,
                    value_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS digests (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL,
                    run_date TEXT NOT NULL,
                    window_start TEXT NOT NULL,
                    window_end TEXT NOT NULL,
                    trigger_type TEXT NOT NULL,
                    status TEXT NOT NULL,
                    total_items INTEGER DEFAULT 0,
                    selected_count INTEGER DEFAULT 0,
                    overview_markdown TEXT DEFAULT '',
                    diagnostics_json TEXT DEFAULT '{}',
                    error_message TEXT DEFAULT ''
                );

                CREATE TABLE IF NOT EXISTS items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    digest_id INTEGER NOT NULL REFERENCES digests(id) ON DELETE CASCADE,
                    item_type TEXT NOT NULL,
                    source_name TEXT NOT NULL,
                    source_badges_json TEXT DEFAULT '[]',
                    title TEXT NOT NULL,
                    title_zh TEXT DEFAULT '',
                    url TEXT NOT NULL,
                    pdf_url TEXT DEFAULT '',
                    discussion_url TEXT DEFAULT '',
                    arxiv_id TEXT DEFAULT '',
                    authors TEXT DEFAULT '',
                    published_at TEXT NOT NULL,
                    category TEXT DEFAULT '',
                    tags_json TEXT DEFAULT '[]',
                    raw_summary TEXT DEFAULT '',
                    full_text_hint TEXT DEFAULT '',
                    summary_zh TEXT DEFAULT '',
                    metrics_json TEXT DEFAULT '{}',
                    dedicated_infra INTEGER DEFAULT 0,
                    relevance_score REAL DEFAULT 0,
                    heat_score REAL DEFAULT 0,
                    initial_rank_score REAL DEFAULT 0,
                    llm_score REAL DEFAULT 0,
                    final_score REAL DEFAULT 0,
                    value_reason TEXT DEFAULT '',
                    is_selected INTEGER DEFAULT 0,
                    extraction_method TEXT DEFAULT '',
                    full_text_excerpt TEXT DEFAULT '',
                    deep_dive_markdown TEXT DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_items_digest ON items(digest_id);

                CREATE TABLE IF NOT EXISTS item_qa (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    item_id INTEGER NOT NULL REFERENCES items(id) ON DELETE CASCADE,
                    created_at TEXT NOT NULL,
                    question TEXT NOT NULL,
                    answer TEXT NOT NULL
                );
                """
            )

    def get_settings(self) -> Dict[str, Any]:
        merged = json.loads(json.dumps(DEFAULT_SETTINGS))
        with self._connect() as conn:
            rows = conn.execute("SELECT key, value_json FROM settings").fetchall()
            for r in rows:
                try:
                    merged[r["key"]] = json.loads(r["value_json"])
                except Exception:
                    continue
        return merged

    def save_settings(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        current = self.get_settings()
        with self._write_lock, self._connect() as conn:
            for k, v in updates.items():
                if k not in DEFAULT_SETTINGS:
                    continue
                if k == "llm_api_key" and v == "********":
                    continue
                current[k] = v
                conn.execute(
                    "INSERT INTO settings(key, value_json) VALUES (?, ?) "
                    "ON CONFLICT(key) DO UPDATE SET value_json = excluded.value_json",
                    (k, json.dumps(v, ensure_ascii=False)),
                )
        return current

    def create_digest(
        self,
        window_start: str,
        window_end: str,
        trigger_type: str = "manual",
        status: str = "running",
    ) -> int:
        now_iso = datetime.now().isoformat()
        run_date = window_end[:10] if len(window_end) >= 10 else now_iso[:10]
        with self._write_lock, self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO digests(created_at, run_date, window_start, window_end, trigger_type, status)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (now_iso, run_date, window_start, window_end, trigger_type, status),
            )
            return int(cur.lastrowid)

    def update_digest(self, digest_id: int, **fields: Any) -> None:
        allowed = {
            "status",
            "total_items",
            "selected_count",
            "overview_markdown",
            "diagnostics_json",
            "error_message",
        }
        pairs = [(k, v) for k, v in fields.items() if k in allowed]
        if not pairs:
            return
        set_clause = ", ".join(f"{k} = ?" for k, _ in pairs)
        values = [v for _, v in pairs] + [digest_id]
        with self._write_lock, self._connect() as conn:
            conn.execute(f"UPDATE digests SET {set_clause} WHERE id = ?", values)

    def refresh_digest_selected_count(self, digest_id: int) -> None:
        with self._write_lock, self._connect() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM items WHERE digest_id = ? AND is_selected = 1",
                (digest_id,),
            ).fetchone()
            cnt = int(row["cnt"]) if row else 0
            conn.execute("UPDATE digests SET selected_count = ? WHERE id = ?", (cnt, digest_id))

    def has_scheduled_run_for_date(self, date_yyyy_mm_dd: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM digests WHERE trigger_type = 'scheduled' AND created_at LIKE ? LIMIT 1",
                (f"{date_yyyy_mm_dd}%",),
            ).fetchone()
            return row is not None

    def has_any_run_for_date(self, date_yyyy_mm_dd: str) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT id FROM digests WHERE created_at LIKE ? LIMIT 1",
                (f"{date_yyyy_mm_dd}%",),
            ).fetchone()
            return row is not None

    def get_digest(self, digest_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM digests WHERE id = ?", (digest_id,)).fetchone()
            if not row:
                return None
            return self._row_to_digest(row)

    def list_digests(self, limit: int = 60) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM digests ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
            return [self._row_to_digest(r) for r in rows]

    def delete_digest(self, digest_id: int) -> None:
        with self._write_lock, self._connect() as conn:
            conn.execute("DELETE FROM digests WHERE id = ?", (digest_id,))

    def _row_to_digest(self, row: sqlite3.Row) -> Dict[str, Any]:
        d = dict(row)
        try:
            d["diagnostics"] = json.loads(d.get("diagnostics_json") or "{}")
        except Exception:
            d["diagnostics"] = {}
        return d

    def insert_items_for_digest(self, digest_id: int, items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        inserted: List[Dict[str, Any]] = []
        with self._write_lock, self._connect() as conn:
            for it in items:
                init_score = float(it.get("initial_rank_score") or 0.0)
                cur = conn.execute(
                    """
                    INSERT INTO items(
                        digest_id, item_type, source_name, source_badges_json,
                        title, url, pdf_url, discussion_url, arxiv_id, authors,
                        published_at, category, tags_json, raw_summary, full_text_hint,
                        metrics_json, dedicated_infra, relevance_score, heat_score,
                        initial_rank_score, final_score
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        digest_id,
                        it.get("item_type", "paper"),
                        it.get("source_name", ""),
                        json.dumps(it.get("source_badges") or [], ensure_ascii=False),
                        it.get("title", ""),
                        it.get("url", ""),
                        it.get("pdf_url") or "",
                        it.get("discussion_url") or "",
                        it.get("arxiv_id") or "",
                        it.get("authors") or "",
                        it.get("published_at", ""),
                        it.get("category") or "",
                        json.dumps(it.get("matched_keywords") or [], ensure_ascii=False),
                        it.get("raw_summary") or "",
                        it.get("full_text_hint") or "",
                        json.dumps(it.get("metrics") or {}, ensure_ascii=False),
                        1 if it.get("dedicated_infra") else 0,
                        float(it.get("relevance_score") or 0.0),
                        float(it.get("heat_score") or 0.0),
                        init_score,
                        init_score,
                    ),
                )
                row_copy = dict(it)
                row_copy["id"] = int(cur.lastrowid)
                row_copy["digest_id"] = digest_id
                inserted.append(row_copy)
        return inserted

    def update_item_triage(
        self,
        item_id: int,
        title_zh: str,
        summary_zh: str,
        category: str,
        tags: List[str],
        llm_score: float,
        final_score: float,
        value_reason: str,
    ) -> None:
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE items
                SET title_zh = ?, summary_zh = ?, category = ?, tags_json = ?,
                    llm_score = ?, final_score = ?, value_reason = ?
                WHERE id = ?
                """,
                (
                    title_zh,
                    summary_zh,
                    category,
                    json.dumps(tags, ensure_ascii=False),
                    llm_score,
                    final_score,
                    value_reason,
                    item_id,
                ),
            )

    def save_item_deep_dive(
        self,
        item_id: int,
        is_selected: bool,
        deep_dive_markdown: str,
        full_text_excerpt: str,
        extraction_method: str,
    ) -> None:
        with self._write_lock, self._connect() as conn:
            conn.execute(
                """
                UPDATE items
                SET is_selected = ?, deep_dive_markdown = ?, full_text_excerpt = ?, extraction_method = ?
                WHERE id = ?
                """,
                (1 if is_selected else 0, deep_dive_markdown, full_text_excerpt, extraction_method, item_id),
            )

    def save_item_full_text_only(self, item_id: int, full_text_excerpt: str, extraction_method: str) -> None:
        with self._write_lock, self._connect() as conn:
            conn.execute(
                "UPDATE items SET full_text_excerpt = ?, extraction_method = ? WHERE id = ?",
                (full_text_excerpt, extraction_method, item_id),
            )

    def get_items_for_digest(self, digest_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM items
                WHERE digest_id = ?
                ORDER BY is_selected DESC, final_score DESC, initial_rank_score DESC, id ASC
                """,
                (digest_id,),
            ).fetchall()
            return [self._row_to_item(r, include_full_excerpt=False) for r in rows]

    def get_item(self, item_id: int) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM items WHERE id = ?", (item_id,)).fetchone()
            if not row:
                return None
            return self._row_to_item(row, include_full_excerpt=True)

    def _row_to_item(self, row: sqlite3.Row, include_full_excerpt: bool = False) -> Dict[str, Any]:
        d = dict(row)
        d["is_selected"] = bool(d.get("is_selected"))
        d["dedicated_infra"] = bool(d.get("dedicated_infra"))
        for json_col, out_col, default_val in (
            ("source_badges_json", "source_badges", []),
            ("tags_json", "tags", []),
            ("metrics_json", "metrics", {}),
        ):
            try:
                d[out_col] = json.loads(d.get(json_col) or json.dumps(default_val))
            except Exception:
                d[out_col] = default_val
            d.pop(json_col, None)
        if not include_full_excerpt:
            d.pop("full_text_excerpt", None)
            d.pop("full_text_hint", None)
        return d

    def get_item_qa_history(self, item_id: int) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, item_id, created_at, question, answer FROM item_qa WHERE item_id = ? ORDER BY id ASC",
                (item_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def add_item_qa(self, item_id: int, question: str, answer: str) -> Dict[str, Any]:
        now_iso = datetime.now().isoformat()
        with self._write_lock, self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO item_qa(item_id, created_at, question, answer) VALUES (?, ?, ?, ?)",
                (item_id, now_iso, question, answer),
            )
            return {
                "id": int(cur.lastrowid),
                "item_id": item_id,
                "created_at": now_iso,
                "question": question,
                "answer": answer,
            }

    def export_digest_markdown(self, digest_id: int) -> str:
        digest = self.get_digest(digest_id)
        if not digest:
            return "# 未找到日报记录"
        items = self.get_items_for_digest(digest_id)
        selected = [it for it in items if it.get("is_selected") and it.get("deep_dive_markdown")]

        lines = [
            f"# InferPulse 推理 Infra 每日雷达报告 ({digest['run_date']})",
            "",
            f"- **检索时间窗口**: `{digest['window_start']}` 至 `{digest['window_end']}`",
            f"- **全量相关收录**: {len(items)} 篇 | **深度精读讲解**: {len(selected)} 篇",
            "",
            "---",
            "",
            "## 一、48 小时推理 Infra 热点全景导读",
            "",
            digest.get("overview_markdown") or "（暂无全景导读）",
            "",
            "---",
            "",
            f"## 二、精选高价值论文与技术博客深度讲解 ({len(selected)} 篇)",
            "",
        ]

        for idx, it in enumerate(selected, start=1):
            t_zh = it.get("title_zh") or it["title"]
            lines.extend(
                [
                    f"### 精读 {idx}：{t_zh}",
                    f"- **英文原标题**: {it['title']}",
                    f"- **来源 / 类型**: {it['source_name']} ({it['item_type']}) | **细分方向**: {it.get('category', '-')}",
                    f"- **综合评分**: {it.get('final_score', '-')} (AI 价值分: {it.get('llm_score', '-')} / 热度分: {it.get('heat_score', '-')})",
                    f"- **原文链接**: {it['url']}",
                    "",
                    it.get("deep_dive_markdown") or "",
                    "",
                    "---",
                    "",
                ]
            )

        lines.extend([f"## 三、48 小时全量相关内容清单与简介 ({len(items)} 篇)", ""])
        for idx, it in enumerate(items, start=1):
            t_zh = f"（{it['title_zh']}）" if it.get("title_zh") else ""
            intro = it.get("summary_zh") or it.get("raw_summary") or ""
            badges = " / ".join(it.get("source_badges") or [it["source_name"]])
            lines.extend(
                [
                    f"#### {idx}. [{it['title']}]({it['url']}) {t_zh}",
                    f"- **来源**: {badges} | **方向**: {it.get('category', '-')} | **评分**: {it.get('final_score', '-')}",
                    f"- **内容介绍**: {intro}",
                    "",
                ]
            )
        return "\n".join(lines)
