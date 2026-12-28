"""Built-in timezone-aware background scheduler triggering daily at 10:00 (covering T-48h 10:00 -> T 10:00)."""

from __future__ import annotations

from datetime import datetime, timedelta
import threading
from typing import Any, Dict, Optional

import pytz

from .database import Database
from .pipeline import PipelineRunner


class DailyScheduler:
    def __init__(self, db: Database, pipeline: PipelineRunner) -> None:
        self.db = db
        self.pipeline = pipeline
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._last_triggered_date: Optional[str] = None
        self._startup_checked = False

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._loop, name="InferPulseDailyScheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

    def _resolve_tz(self, tz_name: str) -> Any:
        try:
            return pytz.timezone(tz_name)
        except Exception:
            return pytz.timezone("Asia/Shanghai")

    def get_status(self) -> Dict[str, Any]:
        settings = self.db.get_settings()
        enabled = bool(settings.get("schedule_enabled", True))
        hour = int(settings.get("schedule_hour", 10))
        minute = int(settings.get("schedule_minute", 0))
        tz_name = str(settings.get("timezone") or "Asia/Shanghai")
        window_hours = int(settings.get("window_hours", 48))

        tz = self._resolve_tz(tz_name)
        now_local = datetime.now(tz)
        target_today = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0)

        today_str = now_local.strftime("%Y-%m-%d")
        already_ran_today = (
            self._last_triggered_date == today_str or self.db.has_scheduled_run_for_date(today_str)
        )

        if now_local < target_today and not already_ran_today:
            next_run = target_today
        else:
            next_run = target_today + timedelta(days=1)

        next_window_end = next_run
        next_window_start = next_window_end - timedelta(hours=window_hours)

        return {
            "enabled": enabled,
            "schedule_time": f"{hour:02d}:{minute:02d}",
            "timezone": tz_name,
            "window_hours": window_hours,
            "next_run_iso": next_run.isoformat() if enabled else None,
            "next_run_display": next_run.strftime("%Y-%m-%d %H:%M") if enabled else "已暂停",
            "next_window_display": (
                f"{next_window_start.strftime('%m-%d %H:%M')} → {next_window_end.strftime('%m-%d %H:%M')}"
            ),
            "seconds_until_next": max(0, int((next_run - now_local).total_seconds())) if enabled else None,
            "already_ran_today": already_ran_today,
        }

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                self._tick()
            except Exception:
                pass
            self._stop_event.wait(15.0)

    def _tick(self) -> None:
        settings = self.db.get_settings()
        if not settings.get("schedule_enabled", True):
            return

        tz = self._resolve_tz(str(settings.get("timezone") or "Asia/Shanghai"))
        hour = int(settings.get("schedule_hour", 10))
        minute = int(settings.get("schedule_minute", 0))

        now_local = datetime.now(tz)
        today_str = now_local.strftime("%Y-%m-%d")
        target_today = now_local.replace(hour=hour, minute=minute, second=0, microsecond=0)

        if not self._startup_checked:
            self._startup_checked = True
            if (
                settings.get("catch_up_on_startup", False)
                and now_local >= target_today
                and not self.db.has_any_run_for_date(today_str)
            ):
                self._last_triggered_date = today_str
                self.pipeline.start_run_async(trigger_type="scheduled", window_mode="standard_10am")
                return

        diff_sec = (now_local - target_today).total_seconds()
        if 0 <= diff_sec < 120:
            if self._last_triggered_date != today_str and not self.db.has_scheduled_run_for_date(today_str):
                self._last_triggered_date = today_str
                self.pipeline.start_run_async(trigger_type="scheduled", window_mode="standard_10am")
