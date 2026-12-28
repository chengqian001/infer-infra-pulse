"""Static Site & Historical Archive Builder for GitHub Actions + GitHub Pages deployment."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
from typing import Any, Dict, List

from .config import BASE_DIR
from .database import Database


def export_digest_to_archive_and_site(
    db: Database,
    digest_id: int,
    archives_dir: Path = BASE_DIR / "data" / "archives",
    reports_dir: Path = BASE_DIR / "reports",
    site_dir: Path = BASE_DIR / "site",
) -> Dict[str, Path]:
    digest = db.get_digest(digest_id)
    if not digest:
        raise ValueError(f"未找到日报 #{digest_id}")

    items = db.get_items_for_digest(digest_id)
    md_text = db.export_digest_markdown(digest_id)

    slug = str(digest.get("run_date") or "latest").strip()
    archives_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    archive_payload = {
        "slug": slug,
        "digest": {
            "id": digest["id"],
            "slug": slug,
            "created_at": digest["created_at"],
            "run_date": digest["run_date"],
            "window_start": digest["window_start"],
            "window_end": digest["window_end"],
            "trigger_type": digest["trigger_type"],
            "status": digest["status"],
            "total_items": len(items),
            "selected_count": sum(1 for it in items if it.get("is_selected") and it.get("deep_dive_markdown")),
            "overview_markdown": digest.get("overview_markdown") or "",
            "diagnostics": digest.get("diagnostics") or {},
        },
        "items": items,
    }

    archive_file = archives_dir / f"{slug}.json"
    archive_file.write_text(json.dumps(archive_payload, ensure_ascii=False, indent=2), encoding="utf-8")

    report_file = reports_dir / f"{slug}.md"
    report_file.write_text(md_text, encoding="utf-8")

    latest_report_file = reports_dir / "LATEST.md"
    latest_report_file.write_text(md_text, encoding="utf-8")

    build_static_site_from_archives(
        archives_dir=archives_dir,
        reports_dir=reports_dir,
        site_dir=site_dir,
    )

    return {
        "archive_json": archive_file,
        "report_md": report_file,
        "latest_md": latest_report_file,
        "site_dir": site_dir,
    }


def build_static_site_from_archives(
    archives_dir: Path = BASE_DIR / "data" / "archives",
    reports_dir: Path = BASE_DIR / "reports",
    site_dir: Path = BASE_DIR / "site",
) -> Path:
    if site_dir.exists():
        shutil.rmtree(site_dir)

    (site_dir / "css").mkdir(parents=True, exist_ok=True)
    (site_dir / "js").mkdir(parents=True, exist_ok=True)
    (site_dir / "data" / "digests").mkdir(parents=True, exist_ok=True)
    (site_dir / "reports").mkdir(parents=True, exist_ok=True)

    (site_dir / ".nojekyll").write_text("", encoding="utf-8")

    src_css = BASE_DIR / "static" / "css" / "style.css"
    shutil.copyfile(src_css, site_dir / "css" / "style.css")

    index_entries: List[Dict[str, Any]] = []
    archive_files = sorted(archives_dir.glob("*.json"), key=lambda p: p.stem, reverse=True)

    for jf in archive_files:
        try:
            payload = json.loads(jf.read_text(encoding="utf-8"))
            d = payload.get("digest") or {}
            slug = str(payload.get("slug") or jf.stem)
            d["slug"] = slug
            index_entries.append(d)
            (site_dir / "data" / "digests" / f"{slug}.json").write_text(
                json.dumps(payload, ensure_ascii=False),
                encoding="utf-8",
            )
        except Exception:
            continue

    if reports_dir.exists():
        for md_f in reports_dir.glob("*.md"):
            shutil.copyfile(md_f, site_dir / "reports" / md_f.name)

    (site_dir / "data" / "index.json").write_text(
        json.dumps({"digests": index_entries}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    (site_dir / "index.html").write_text(STATIC_INDEX_HTML, encoding="utf-8")
    (site_dir / "js" / "static_app.js").write_text(STATIC_APP_JS, encoding="utf-8")
    return site_dir


STATIC_INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN" data-theme="dark">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>InferPulse · 推理 Infra 每日热点雷达与精读 (GitHub Pages)</title>
  <link rel="stylesheet" href="./css/style.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.10/dist/katex.min.css" crossorigin="anonymous" />
  <script defer src="https://cdn.jsdelivr.net/npm/marked@12.0.2/marked.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.10/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.10/dist/contrib/auto-render.min.js" crossorigin="anonymous"></script>
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <div class="brand-logo">⚡</div>
      <div>
        <div class="brand-title">InferPulse <span class="brand-tag">GitHub Actions Cloud Edition</span></div>
        <div class="brand-sub">每日北京时间 10:00 自动检索前天 10:00 至今天 10:00 推理 Infra 热点论文与技术博客</div>
      </div>
    </div>
    <div class="topbar-right">
      <div class="status-pill">
        <span class="dot dot-green"></span>
        <span>GitHub Actions 每日 10:00 (UTC+8) 自动更新</span>
      </div>
      <button class="btn btn-ghost icon-btn" onclick="toggleTheme()" title="切换深色 / 浅色主题">
        <span id="themeIcon">☀️</span>
      </button>
    </div>
  </header>

  <div class="workspace">
    <aside class="sidebar">
      <div class="sidebar-header">
        <h3>📅 历史日报归档</h3>
        <span id="digestCountBadge" class="badge">0 期</span>
      </div>
      <div id="digestList" class="digest-list"></div>
    </aside>

    <main class="main-panel">
      <div id="emptyState" class="welcome-card hidden">
        <div class="welcome-icon">🔭</div>
        <h2>暂无已发布的日报数据</h2>
        <p>请在 GitHub 仓库的 <strong>Actions → Daily Inference Infra Radar</strong> 中点击 <strong>Run workflow</strong> 生成首期精读报告。</p>
      </div>

      <div id="digestContent" class="digest-content hidden">
        <div class="digest-hero-card">
          <div class="digest-hero-top">
            <div>
              <div class="digest-meta-line">
                <span class="badge badge-accent">⏰ GitHub Actions 自动构建</span>
                <span id="activeWindowText" class="window-range-text"></span>
              </div>
              <h1 id="activeDigestTitle" class="digest-title"></h1>
            </div>
            <div class="digest-hero-actions">
              <a id="exportMdLink" class="btn btn-secondary btn-sm" href="#" target="_blank">📥 查看 / 下载 Markdown 原稿</a>
            </div>
          </div>
          <div id="sourceSummaryPills" class="source-pills-row"></div>
          <div class="overview-box">
            <div class="overview-label">🧭 48 小时推理 Infra 热点全景导读</div>
            <div id="overviewMarkdown" class="markdown-body"></div>
          </div>
        </div>

        <div class="tabs-bar">
          <button id="tabBtnFeatured" class="tab-btn active" onclick="switchMainTab('featured')">
            🌟 主编精选深度阅读与讲解 <span id="featuredCountPill" class="tab-pill">0</span>
          </button>
          <button id="tabBtnAll" class="tab-btn" onclick="switchMainTab('all')">
            📚 48h 全量相关内容清单与介绍 <span id="allCountPill" class="tab-pill">0</span>
          </button>
        </div>

        <section id="tabPanelFeatured" class="tab-panel">
          <div id="featuredEmptyBox" class="info-callout hidden">
            <strong>本期暂无深度精读条目</strong>
            <p>请确认已在 GitHub Repository Secrets 中配置 <code>LLM_API_KEY</code>，并切换到「48h 全量相关内容清单」浏览抓取条目。</p>
          </div>
          <div id="featuredSelectorGrid" class="featured-selector-grid"></div>
          <article id="deepDiveReader" class="deep-reader-card hidden">
            <div class="deep-reader-header">
              <div class="deep-reader-badges" id="readerBadges"></div>
              <h2 id="readerTitleZh" class="reader-title-zh"></h2>
              <div id="readerTitleEn" class="reader-title-en"></div>
              <div id="readerAuthorsMeta" class="reader-meta"></div>
              <div id="readerValueReason" class="value-reason-banner"></div>
              <div class="reader-links" id="readerLinks"></div>
            </div>
            <div id="readerMarkdownBody" class="markdown-body deep-markdown"></div>
          </article>
        </section>

        <section id="tabPanelAll" class="tab-panel hidden">
          <div class="filter-bar">
            <input id="searchKeywordInput" type="text" class="filter-search" placeholder="🔍 搜索标题、中文介绍、技术关键词、作者..." oninput="renderAllItemsList()" />
            <select id="filterTypeSelect" class="filter-select" onchange="renderAllItemsList()">
              <option value="all">全部类型</option>
              <option value="paper">📄 学术论文 (arXiv / HF)</option>
              <option value="blog">✍️ 官方技术博客 / HN</option>
              <option value="community">🔥 社区深度讨论 (Reddit)</option>
              <option value="release">📦 核心框架 Release</option>
            </select>
            <select id="filterCategorySelect" class="filter-select" onchange="renderAllItemsList()">
              <option value="all">全部推理 Infra 细分方向</option>
              <option value="推理引擎与集群调度">推理引擎与集群调度</option>
              <option value="KV Cache 与长上下文优化">KV Cache 与长上下文优化</option>
              <option value="投机采样与解码加速">投机采样与解码加速</option>
              <option value="低比特量化与精度优化">低比特量化与精度优化</option>
              <option value="高性能算子与图编译">高性能算子与图编译</option>
              <option value="MoE 与分布式并行通信">MoE 与分布式并行通信</option>
              <option value="异构硬件与端侧推理">异构硬件与端侧推理</option>
              <option value="推理系统综合架构">推理系统综合架构</option>
            </select>
            <select id="sortOrderSelect" class="filter-select" onchange="renderAllItemsList()">
              <option value="final_score">按综合价值评分排序</option>
              <option value="heat_score">按社区热度排序</option>
              <option value="published_at">按发布时间最新排序</option>
            </select>
          </div>
          <div id="allItemsContainer" class="all-items-list"></div>
        </section>
      </div>
    </main>
  </div>
  <script src="./js/static_app.js"></script>
</body>
</html>
"""

STATIC_APP_JS = """/* InferPulse Static GitHub Pages Viewer */
const state = { digests: [], currentDigest: null, currentItems: [], activeFeaturedIdx: 0 };

document.addEventListener("DOMContentLoaded", async () => {
  const saved = localStorage.getItem("inferpulse_theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("themeIcon").textContent = saved === "dark" ? "☀️" : "🌙";
  await loadStaticIndex();
});

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("inferpulse_theme", next);
  document.getElementById("themeIcon").textContent = next === "dark" ? "☀️" : "🌙";
}

function escapeHtml(str) {
  return String(str || "").replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

function renderMarkdownInto(el, mdText) {
  if (!el) return;
  if (window.marked && typeof window.marked.parse === "function") {
    el.innerHTML = window.marked.parse(mdText || "", { breaks: true, gfm: true });
  } else {
    el.innerHTML = `<pre style="white-space:pre-wrap">${escapeHtml(mdText || "")}</pre>`;
  }
  if (window.renderMathInElement) {
    try {
      window.renderMathInElement(el, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false }
        ],
        throwOnError: false
      });
    } catch (_) {}
  }
}

async function loadStaticIndex() {
  try {
    const resp = await fetch("./data/index.json?t=" + Date.now());
    const data = await resp.json();
    state.digests = data.digests || [];
    document.getElementById("digestCountBadge").textContent = state.digests.length + " 期";
    if (!state.digests.length) {
      document.getElementById("emptyState").classList.remove("hidden");
      return;
    }
    renderSidebar();
    await loadDigestSlug(state.digests[0].slug);
  } catch (_) {
    document.getElementById("emptyState").classList.remove("hidden");
  }
}

function renderSidebar() {
  const activeSlug = state.currentDigest ? state.currentDigest.slug : null;
  document.getElementById("digestList").innerHTML = state.digests.map((d) => {
    const ws = (d.window_start || "").slice(5, 16).replace("T", " ");
    const we = (d.window_end || "").slice(5, 16).replace("T", " ");
    return `
      <div class="digest-item ${d.slug === activeSlug ? "active" : ""}" onclick="loadDigestSlug('${escapeHtml(d.slug)}')">
        <div class="digest-item-top"><span>${escapeHtml(d.run_date)} 日报</span></div>
        <div class="digest-item-window">${escapeHtml(ws)} → ${escapeHtml(we)}</div>
        <div class="digest-item-stats">
          <span>全量 ${d.total_items || 0} 篇</span> · <span>精读 ${d.selected_count || 0} 篇</span>
        </div>
      </div>
    `;
  }).join("");
}

async function loadDigestSlug(slug) {
  const resp = await fetch(`./data/digests/${slug}.json?t=` + Date.now());
  const payload = await resp.json();
  state.currentDigest = payload.digest;
  state.currentItems = payload.items || [];
  state.activeFeaturedIdx = 0;

  document.getElementById("emptyState").classList.add("hidden");
  document.getElementById("digestContent").classList.remove("hidden");
  renderSidebar();

  const d = state.currentDigest;
  const ws = (d.window_start || "").slice(0, 16).replace("T", " ");
  const we = (d.window_end || "").slice(0, 16).replace("T", " ");
  document.getElementById("activeWindowText").textContent = `检索窗口: ${ws} → ${we}`;
  document.getElementById("activeDigestTitle").textContent = `推理 Infra 热点日报 (${d.run_date})`;
  document.getElementById("exportMdLink").href = `./reports/${slug}.md`;
  renderMarkdownInto(document.getElementById("overviewMarkdown"), d.overview_markdown || "");

  const items = state.currentItems;
  document.getElementById("sourceSummaryPills").innerHTML = `
    <span class="source-stat-pill">📊 共命中相关内容 <strong>${items.length}</strong> 篇</span>
    <span class="source-stat-pill">📄 论文: <strong>${items.filter(i=>i.item_type==='paper').length}</strong></span>
    <span class="source-stat-pill">✍️ 技术博客 / HN: <strong>${items.filter(i=>i.item_type==='blog').length}</strong></span>
    <span class="source-stat-pill">🔥 社区: <strong>${items.filter(i=>i.item_type==='community').length}</strong></span>
    <span class="source-stat-pill">📦 Release: <strong>${items.filter(i=>i.item_type==='release').length}</strong></span>
  `;

  const featured = items.filter((it) => it.is_selected && it.deep_dive_markdown);
  document.getElementById("featuredCountPill").textContent = featured.length;
  document.getElementById("allCountPill").textContent = items.length;
  renderFeatured(featured);
  renderAllItemsList();
  switchMainTab(featured.length > 0 ? "featured" : "all");
}

function switchMainTab(tab) {
  document.getElementById("tabBtnFeatured").classList.toggle("active", tab === "featured");
  document.getElementById("tabBtnAll").classList.toggle("active", tab === "all");
  document.getElementById("tabPanelFeatured").classList.toggle("hidden", tab !== "featured");
  document.getElementById("tabPanelAll").classList.toggle("hidden", tab !== "all");
}

function renderFeatured(featured) {
  const emptyBox = document.getElementById("featuredEmptyBox");
  const grid = document.getElementById("featuredSelectorGrid");
  const reader = document.getElementById("deepDiveReader");
  if (!featured.length) {
    emptyBox.classList.remove("hidden");
    grid.innerHTML = "";
    reader.classList.add("hidden");
    return;
  }
  emptyBox.classList.add("hidden");
  reader.classList.remove("hidden");
  grid.innerHTML = featured.map((item, idx) => `
    <div class="featured-mini-card ${idx === state.activeFeaturedIdx ? "active" : ""}" onclick="selectFeaturedIdx(${idx})">
      <div class="mini-card-top">
        <span class="badge ${item.item_type==='paper'?'badge-paper':'badge-blog'}">精读 #${idx+1}</span>
        <span class="badge badge-score">★ ${Number(item.final_score||0).toFixed(1)}</span>
      </div>
      <div class="mini-card-title">${escapeHtml(item.title_zh || item.title)}</div>
      <div class="mini-card-sub">${escapeHtml(item.source_name)} · ${escapeHtml(item.category||"")}</div>
    </div>
  `).join("");

  const item = featured[state.activeFeaturedIdx] || featured[0];
  document.getElementById("readerBadges").innerHTML = [
    `<span class="badge badge-score">★ ${Number(item.final_score||0).toFixed(1)}</span>`,
    `<span class="badge badge-accent">${escapeHtml(item.category||"")}</span>`,
    ...(item.source_badges||[item.source_name]).map(b=>`<span class="badge">${escapeHtml(b)}</span>`),
    item.extraction_method ? `<span class="badge">📖 ${escapeHtml(item.extraction_method)}</span>` : ""
  ].join("");
  document.getElementById("readerTitleZh").textContent = item.title_zh || item.title;
  document.getElementById("readerTitleEn").textContent = item.title_zh ? item.title : "";
  document.getElementById("readerAuthorsMeta").textContent =
    `发布时间 (UTC): ${(item.published_at||"").slice(0,16).replace("T"," ")} | 作者/团队: ${item.authors || item.source_name}`;
  const reasonEl = document.getElementById("readerValueReason");
  if (item.value_reason) {
    reasonEl.classList.remove("hidden");
    reasonEl.innerHTML = `<strong>💡 入选理由：</strong>${escapeHtml(item.value_reason)}`;
  } else {
    reasonEl.classList.add("hidden");
  }
  const links = [`<a class="btn btn-secondary btn-sm" href="${escapeHtml(item.url)}" target="_blank" rel="noopener">🔗 查看原文 ↗</a>`];
  if (item.pdf_url) links.push(`<a class="btn btn-ghost btn-sm" href="${escapeHtml(item.pdf_url)}" target="_blank" rel="noopener">📑 打开 PDF ↗</a>`);
  if (item.discussion_url && item.discussion_url !== item.url) links.push(`<a class="btn btn-ghost btn-sm" href="${escapeHtml(item.discussion_url)}" target="_blank" rel="noopener">💬 社区讨论 ↗</a>`);
  document.getElementById("readerLinks").innerHTML = links.join("");
  renderMarkdownInto(document.getElementById("readerMarkdownBody"), item.deep_dive_markdown || "");
}

function selectFeaturedIdx(idx) {
  state.activeFeaturedIdx = idx;
  renderFeatured(state.currentItems.filter((it) => it.is_selected && it.deep_dive_markdown));
}

function jumpToFeaturedByItemId(itemId) {
  const featured = state.currentItems.filter((it) => it.is_selected && it.deep_dive_markdown);
  const idx = featured.findIndex((f) => f.id === itemId);
  if (idx !== -1) {
    state.activeFeaturedIdx = idx;
    renderFeatured(featured);
    switchMainTab("featured");
    window.scrollTo({ top: 0, behavior: "smooth" });
  }
}

function renderAllItemsList() {
  const kw = (document.getElementById("searchKeywordInput").value || "").trim().toLowerCase();
  const typeFilter = document.getElementById("filterTypeSelect").value;
  const catFilter = document.getElementById("filterCategorySelect").value;
  const sortBy = document.getElementById("sortOrderSelect").value;

  const filtered = state.currentItems.filter((it) => {
    if (typeFilter !== "all" && it.item_type !== typeFilter) return false;
    if (catFilter !== "all" && it.category !== catFilter) return false;
    if (kw) {
      const hay = `${it.title} ${it.title_zh} ${it.summary_zh} ${it.raw_summary} ${(it.tags||[]).join(" ")} ${it.source_name}`.toLowerCase();
      if (!hay.includes(kw)) return false;
    }
    return true;
  }).sort((a, b) => sortBy === "published_at"
    ? String(b.published_at||"").localeCompare(String(a.published_at||""))
    : Number(b[sortBy]||0) - Number(a[sortBy]||0)
  );

  const container = document.getElementById("allItemsContainer");
  if (!filtered.length) {
    container.innerHTML = `<div class="empty-hint">当前筛选条件下没有匹配的条目。</div>`;
    return;
  }
  container.innerHTML = filtered.map((it, idx) => {
    const hasDeep = Boolean(it.is_selected && it.deep_dive_markdown);
    return `
      <div class="item-card">
        <div class="item-card-top">
          <div class="item-badges">
            <span class="badge">#${idx+1}</span>
            <span class="badge badge-score">★ ${Number(it.final_score||0).toFixed(1)}</span>
            <span class="badge badge-accent">${escapeHtml(it.category||"")}</span>
            ${(it.source_badges||[it.source_name]).map(b=>`<span class="badge">${escapeHtml(b)}</span>`).join("")}
          </div>
          <span style="font-size:12px;color:var(--text-muted);">${escapeHtml((it.published_at||"").slice(0,16).replace("T"," "))} UTC</span>
        </div>
        <div class="item-title-zh"><a href="${escapeHtml(it.url)}" target="_blank" rel="noopener">${escapeHtml(it.title_zh || it.title)} ↗</a></div>
        ${it.title_zh ? `<div class="item-title-en">${escapeHtml(it.title)}</div>` : ""}
        <div class="item-summary">${escapeHtml(it.summary_zh || it.raw_summary || "")}</div>
        ${it.value_reason ? `<div class="item-reason">💡 <strong>价值点评：</strong>${escapeHtml(it.value_reason)}</div>` : ""}
        <div class="item-footer">
          <div class="item-tags">${(it.tags||[]).map(t=>`<span class="tag-chip">#${escapeHtml(t)}</span>`).join("")}</div>
          <div>
            ${hasDeep ? `<button class="btn btn-primary btn-sm" onclick="jumpToFeaturedByItemId(${it.id})">✅ 阅读深度精读</button>` : ""}
          </div>
        </div>
      </div>
    `;
  }).join("");
}
"""
