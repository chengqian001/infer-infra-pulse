@echo off
chcp 65001 >nul
title InferPulse - 推理 Infra 每日雷达与精读系统 (E盘独立存储)
cd /d "%~dp0"
if not exist "%~dp0data\tmp" mkdir "%~dp0data\tmp"
set TMP=%~dp0data\tmp
set TEMP=%~dp0data\tmp
echo 正在从 E 盘启动 InferPulse (http://127.0.0.1:8765) ...
echo 所有抓取内容、数据库与缓存均保存在 %~dp0data ，绝不占用 C 盘空间。
python app.py --port 8765 --open-browser
pause
