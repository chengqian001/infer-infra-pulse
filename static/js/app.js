/* InferPulse Frontend Controller */

const state = {
  settings: {},
  presets: {},
  scheduler: {},
  pipeline: {},
  digests: [],
  currentDigest: null,
  currentItems: [],
  activeFeaturedId: null,
  activeTab: "featured",
  pollTimer: null,
};

document.addEventListener("DOMContentLoaded", () => {
  initTheme();
  bootstrapApp();
});

function initTheme() {
  const saved = localStorage.getItem("inferpulse_theme") || "dark";
  document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("themeIcon").textContent = saved === "dark" ? "☀️" : "🌙";
}

function toggleTheme() {
  const cur = document.documentElement.getAttribute("data-theme") || "dark";
  const next = cur === "dark" ? "light" : "dark";
  document.documentElement.setAttribute("data-theme", next);
  localStorage.setItem("inferpulse_theme", next);
  document.getElementById("themeIcon").textContent = next === "dark" ? "☀️" : "🌙";
}

function renderMarkdown(mdText) {
  if (!mdText) return "";
  if (window.marked && typeof window.marked.parse === "function") {
    return window.marked.parse(mdText, { breaks: true, gfm: true });
  }
  let html = escapeHtml(mdText);
  html = html.replace(/^### (.*)$/gm, "<h3>$1</h3>");
  html = html.replace(/^## (.*)$/gm, "<h2>$1</h2>");
  html = html.replace(/^# (.*)$/gm, "<h1>$1</h1>");
  html = html.replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>");
  html = html.replace(/`([^`]+)`/g, "<code>$1</code>");
  html = html.replace(/\n\n/g, "</p><p>");
  html = html.replace(/\n- /g, "<br>• ");
  return `<p>${html}</p>`;
}

function renderMarkdownInto(el, mdText) {
  if (!el) return;
  el.innerHTML = renderMarkdown(mdText);
  if (window.renderMathInElement) {
    try {
      window.renderMathInElement(el, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
          { left: "\\[", right: "\\]", display: true },
          { left: "\\(", right: "\\)", display: false },
        ],
        throwOnError: false,
      });
    } catch (_) {}
  }
}

function escapeHtml(str) {
  return String(str || "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function showToast(msg) {
  const box = document.getElementById("toastContainer");
  const item = document.createElement("div");
  item.className = "toast";
  item.textContent = msg;
  box.appendChild(item);
  setTimeout(() => item.remove(), 3800);
}

async function bootstrapApp() {
  try {
    const resp = await fetch("/api/bootstrap");
    const data = await resp.json();
    state.settings = data.settings || {};
    state.presets = data.presets || {};
    state.scheduler = data.scheduler || {};
    state.pipeline = data.pipeline || {};
    state.digests = data.digests || [];

    updateTopbarStatus();
    renderDigestSidebar();

    if (data.latest && data.latest.digest) {
      setActiveDigestData(data.latest.digest, data.latest.items || []);
    } else {
      showWelcomeState();
    }

    syncPipelineBanner(state.pipeline);
    startPollingLoop();
  } catch (err) {
    showToast("初始化加载失败: " + err.message);
  }
}

function startPollingLoop() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  state.pollTimer = setInterval(async () => {
    try {
      const wasRunning = Boolean(state.pipeline && state.pipeline.is_running);
      const resp = await fetch("/api/status");
      const data = await resp.json();
      state.pipeline = data.pipeline || {};
      state.scheduler = data.scheduler || {};
      updateTopbarStatus();
      syncPipelineBanner(state.pipeline);

      if (wasRunning && !state.pipeline.is_running) {
        showToast("🎉 搜索与精读任务执行完毕，已为您刷新最新日报！");
        await refreshDigestsAndSelect(state.pipeline.current_digest_id);
      } else if (state.pipeline.is_running && state.pipeline.current_digest_id) {
        if (!state.digests.some((d) => d.id === state.pipeline.current_digest_id)) {
          await refreshDigestsOnly();
        }
      }
    } catch (_) {}
  }, 2500);
}

async function refreshDigestsOnly() {
  const resp = await fetch("/api/digests");
  const data = await resp.json();
  state.digests = data.digests || [];
  renderDigestSidebar();
}

async function refreshDigestsAndSelect(targetDigestId) {
  await refreshDigestsOnly();
  const idToLoad = targetDigestId || (state.digests[0] && state.digests[0].id);
  if (idToLoad) {
    await loadDigestById(idToLoad);
  }
}

function updateTopbarStatus() {
  const sched = state.scheduler || {};
  const schedEl = document.getElementById("schedulerText");
  const dotEl = document.querySelector("#schedulerBadge .dot");
  if (sched.enabled) {
    dotEl.className = "dot dot-green";
    schedEl.textContent = `每日 ${sched.schedule_time} 自动运行 · 下次: ${sched.next_run_display} (${sched.next_window_display})`;
  } else {
    dotEl.className = "dot dot-gray";
    schedEl.textContent = "每日定时搜索已暂停";
  }

  const keyDot = document.getElementById("apiKeyDot");
  const keyTxt = document.getElementById("apiKeyStatusText");
  if (state.settings.has_api_key) {
    keyDot.className = "dot dot-green";
    keyTxt.textContent = `LLM 已就绪 (${state.settings.llm_deep_model || state.settings.llm_fast_model})`;
  } else {
    keyDot.className = "dot dot-amber";
    keyTxt.textContent = "未配置 API Key (点击设置)";
  }
}

function syncPipelineBanner(p) {
  const banner = document.getElementById("progressBanner");
  const runBtn = document.getElementById("runBtn");
  if (!p || !p.is_running) {
    banner.classList.add("hidden");
    runBtn.disabled = false;
    runBtn.textContent = "🚀 立即搜索与精读";
    return;
  }

  banner.classList.remove("hidden");
  runBtn.disabled = true;
  runBtn.textContent = "⏳ 任务运行中...";

  const stageMap = {
    initializing: "初始化",
    collecting: "阶段 1/3 · 多源并发检索",
    triage: "阶段 2/3 · 全量中文介绍与价值打分",
    overview: "阶段 2/3 · 撰写全景热点导读",
    deep_reading: "阶段 3/3 · 抓取原文全文并深度讲解",
  };
  document.getElementById("progressStageLabel").textContent = stageMap[p.stage] || "正在执行";
  document.getElementById("progressMessage").textContent = p.message || "";
  const pct = Math.max(4, Math.min(100, Number(p.progress_pct || 5)));
  document.getElementById("progressPctText").textContent = `${pct}%`;
  document.getElementById("progressBarFill").style.width = `${pct}%`;

  const logPre = document.getElementById("progressLogs");
  logPre.textContent = (p.logs || []).join("\n");
  logPre.scrollTop = logPre.scrollHeight;
}

function toggleLogsDrawer() {
  document.getElementById("progressLogs").classList.toggle("hidden");
}

function renderDigestSidebar() {
  const listEl = document.getElementById("digestList");
  document.getElementById("digestCountBadge").textContent = `${state.digests.length} 期`;

  if (!state.digests.length) {
    listEl.innerHTML = `<div class="empty-hint">暂无历史记录，点击右上角「立即搜索与精读」即可生成首期报告。</div>`;
    return;
  }

  const activeId = state.currentDigest ? state.currentDigest.id : null;
  listEl.innerHTML = state.digests
    .map((d) => {
      const ws = formatShortTime(d.window_start);
      const we = formatShortTime(d.window_end);
      const trig = d.trigger_type === "scheduled" ? "⏰ 10点自动" : "🖐️ 手动检索";
      const stLabel =
        d.status === "completed"
          ? "✅ 已完成"
          : d.status === "collected_no_llm"
          ? "📥 已采集(待精读)"
          : d.status === "running"
          ? "⏳ 运行中"
          : "⚠️ 异常";
      return `
        <div class="digest-item ${d.id === activeId ? "active" : ""}" onclick="loadDigestById(${d.id})">
          <div class="digest-item-top">
            <span>${escapeHtml(d.run_date)} 日报</span>
            <span style="font-size:11px;font-weight:500;">${trig}</span>
          </div>
          <div class="digest-item-window">${escapeHtml(ws)} → ${escapeHtml(we)}</div>
          <div class="digest-item-stats">
            <span>全量 ${d.total_items || 0} 篇</span>
            <span>·</span>
            <span>精读 ${d.selected_count || 0} 篇</span>
            <span>·</span>
            <span>${stLabel}</span>
          </div>
        </div>
      `;
    })
    .join("");
}

function formatShortTime(isoStr) {
  if (!isoStr) return "";
  return isoStr.slice(5, 16).replace("T", " ");
}

function showWelcomeState() {
  document.getElementById("welcomeState").classList.remove("hidden");
  document.getElementById("digestContent").classList.add("hidden");
}

async function loadDigestById(digestId) {
  try {
    const resp = await fetch(`/api/digests/${digestId}`);
    if (!resp.ok) throw new Error("加载日报失败");
    const data = await resp.json();
    setActiveDigestData(data.digest, data.items || []);
  } catch (err) {
    showToast(err.message);
  }
}

function setActiveDigestData(digest, items) {
  state.currentDigest = digest;
  state.currentItems = items;

  document.getElementById("welcomeState").classList.add("hidden");
  document.getElementById("digestContent").classList.remove("hidden");
  renderDigestSidebar();

  const trigBadge = document.getElementById("activeTriggerBadge");
  trigBadge.textContent = digest.trigger_type === "scheduled" ? "⏰ 每日 10:00 定时搜索" : "🚀 手动触发检索";

  const ws = (digest.window_start || "").slice(0, 16).replace("T", " ");
  const we = (digest.window_end || "").slice(0, 16).replace("T", " ");
  document.getElementById("activeWindowText").textContent = `检索窗口: ${ws} → ${we}`;
  document.getElementById("activeDigestTitle").textContent = `推理 Infra 热点日报 (${digest.run_date})`;

  const statusMap = {
    completed: "✅ 全量介绍与精读已完成",
    collected_no_llm: "📥 已采集原始条目（待执行 AI 精读）",
    running: "⏳ 正在处理中...",
    failed: "⚠️ 执行异常",
  };
  document.getElementById("activeStatusBadge").textContent = statusMap[digest.status] || digest.status;
  document.getElementById("exportMdLink").href = `/api/digests/${digest.id}/export.md`;

  const overviewMd =
    digest.status === "failed" && digest.error_message
      ? `**执行遇到错误**：\n\`\`\`\n${digest.error_message}\n\`\`\``
      : digest.overview_markdown || "正在生成或暂无本期导读。";
  renderMarkdownInto(document.getElementById("overviewMarkdown"), overviewMd);

  const countsByType = {
    paper: items.filter((i) => i.item_type === "paper").length,
    blog: items.filter((i) => i.item_type === "blog").length,
    community: items.filter((i) => i.item_type === "community").length,
    release: items.filter((i) => i.item_type === "release").length,
  };
  document.getElementById("sourceSummaryPills").innerHTML = `
    <span class="source-stat-pill">📊 共命中相关内容 <strong>${items.length}</strong> 篇</span>
    <span class="source-stat-pill">📄 学术论文 (arXiv/HF): <strong>${countsByType.paper}</strong></span>
    <span class="source-stat-pill">✍️ 技术博客 / HN: <strong>${countsByType.blog}</strong></span>
    <span class="source-stat-pill">🔥 社区讨论: <strong>${countsByType.community}</strong></span>
    <span class="source-stat-pill">📦 核心框架 Release: <strong>${countsByType.release}</strong></span>
  `;

  const featured = items.filter((it) => it.is_selected && it.deep_dive_markdown);
  document.getElementById("featuredCountPill").textContent = featured.length;
  document.getElementById("allCountPill").textContent = items.length;

  renderFeaturedSection(featured);
  renderAllItemsList();

  if (featured.length === 0 && items.length > 0) {
    switchMainTab("all");
  } else {
    switchMainTab("featured");
  }
}

function switchMainTab(tab) {
  state.activeTab = tab;
  document.getElementById("tabBtnFeatured").classList.toggle("active", tab === "featured");
  document.getElementById("tabBtnAll").classList.toggle("active", tab === "all");
  document.getElementById("tabPanelFeatured").classList.toggle("hidden", tab !== "featured");
  document.getElementById("tabPanelAll").classList.toggle("hidden", tab !== "all");
}

function renderFeaturedSection(featured) {
  const emptyBox = document.getElementById("featuredEmptyBox");
  const grid = document.getElementById("featuredSelectorGrid");
  const reader = document.getElementById("deepDiveReader");

  if (!featured.length) {
    emptyBox.classList.remove("hidden");
    grid.innerHTML = "";
    reader.classList.add("hidden");
    state.activeFeaturedId = null;
    return;
  }

  emptyBox.classList.add("hidden");
  if (!featured.some((f) => f.id === state.activeFeaturedId)) {
    state.activeFeaturedId = featured[0].id;
  }

  grid.innerHTML = featured
    .map((item, idx) => {
      const isAct = item.id === state.activeFeaturedId;
      const typeLabel = item.item_type === "paper" ? "📄 精选论文" : "✍️ 精选技术博客";
      const typeCls = item.item_type === "paper" ? "badge-paper" : "badge-blog";
      const displayTitle = item.title_zh || item.title;
      return `
        <div class="featured-mini-card ${isAct ? "active" : ""}" onclick="selectFeaturedArticle(${item.id})">
          <div class="mini-card-top">
            <span class="badge ${typeCls}">精读 #${idx + 1} · ${typeLabel}</span>
            <span class="badge badge-score">★ ${Number(item.final_score || 0).toFixed(1)}</span>
          </div>
          <div class="mini-card-title">${escapeHtml(displayTitle)}</div>
          <div class="mini-card-sub">${escapeHtml(item.source_name)} · ${escapeHtml(item.category || "")}</div>
        </div>
      `;
    })
    .join("");

  const activeItem = featured.find((f) => f.id === state.activeFeaturedId) || featured[0];
  renderDeepDiveArticle(activeItem);
}

function selectFeaturedArticle(itemId) {
  state.activeFeaturedId = itemId;
  const featured = state.currentItems.filter((it) => it.is_selected && it.deep_dive_markdown);
  renderFeaturedSection(featured);
}

async function renderDeepDiveArticle(item) {
  const reader = document.getElementById("deepDiveReader");
  reader.classList.remove("hidden");

  const badgesHtml = [
    `<span class="badge badge-score">综合评分 ★ ${Number(item.final_score || 0).toFixed(1)} (AI 价值 ${Number(item.llm_score || 0).toFixed(1)})</span>`,
    `<span class="badge badge-accent">${escapeHtml(item.category || "推理 Infra")}</span>`,
    ...(item.source_badges || [item.source_name]).map((b) => `<span class="badge">${escapeHtml(b)}</span>`),
    item.extraction_method ? `<span class="badge">📖 全文来源: ${escapeHtml(item.extraction_method)}</span>` : "",
  ].join("");
  document.getElementById("readerBadges").innerHTML = badgesHtml;

  document.getElementById("readerTitleZh").textContent = item.title_zh || item.title;
  document.getElementById("readerTitleEn").textContent = item.title_zh ? item.title : "";

  const pubTime = (item.published_at || "").slice(0, 16).replace("T", " ");
  document.getElementById("readerAuthorsMeta").textContent =
    `发布时间 (UTC): ${pubTime}  |  作者/团队: ${item.authors || item.source_name}`;

  const reasonEl = document.getElementById("readerValueReason");
  if (item.value_reason) {
    reasonEl.classList.remove("hidden");
    reasonEl.innerHTML = `<strong>💡 入选理由：</strong>${escapeHtml(item.value_reason)}`;
  } else {
    reasonEl.classList.add("hidden");
  }

  const links = [`<a class="btn btn-secondary btn-sm" href="${escapeHtml(item.url)}" target="_blank" rel="noopener">🔗 查看原文 ↗</a>`];
  if (item.pdf_url) {
    links.push(`<a class="btn btn-ghost btn-sm" href="${escapeHtml(item.pdf_url)}" target="_blank" rel="noopener">📑 打开 PDF ↗</a>`);
  }
  if (item.discussion_url && item.discussion_url !== item.url) {
    links.push(`<a class="btn btn-ghost btn-sm" href="${escapeHtml(item.discussion_url)}" target="_blank" rel="noopener">💬 社区讨论 ↗</a>`);
  }
  document.getElementById("readerLinks").innerHTML = links.join("");

  renderMarkdownInto(document.getElementById("readerMarkdownBody"), item.deep_dive_markdown || "");
  loadQaHistory(item.id);
}

async function loadQaHistory(itemId) {
  const box = document.getElementById("qaHistoryList");
  box.innerHTML = "";
  try {
    const resp = await fetch(`/api/items/${itemId}/qa`);
    const data = await resp.json();
    (data.history || []).forEach((turn) => appendQaTurnDom(turn));
  } catch (_) {}
}

function appendQaTurnDom(turn) {
  const box = document.getElementById("qaHistoryList");
  const wrap = document.createElement("div");
  wrap.className = "qa-turn";
  const qDiv = document.createElement("div");
  qDiv.className = "qa-q";
  qDiv.textContent = "🙋 追问：" + turn.question;
  const aDiv = document.createElement("div");
  aDiv.className = "markdown-body";
  renderMarkdownInto(aDiv, turn.answer);
  wrap.appendChild(qDiv);
  wrap.appendChild(aDiv);
  box.appendChild(wrap);
}

function askPresetQuestion(qText) {
  document.getElementById("qaInput").value = qText;
  submitQaQuestion();
}

async function submitQaQuestion() {
  const itemId = state.activeFeaturedId;
  if (!itemId) return;
  const input = document.getElementById("qaInput");
  const btn = document.getElementById("qaSubmitBtn");
  const question = input.value.trim();
  if (!question) return;

  btn.disabled = true;
  btn.textContent = "思考中...";
  try {
    const resp = await fetch(`/api/items/${itemId}/qa`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "追问失败");
    input.value = "";
    appendQaTurnDom(data.qa);
  } catch (err) {
    showToast("追问出错: " + err.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "发送追问";
  }
}

function renderAllItemsList() {
  const container = document.getElementById("allItemsContainer");
  const kw = (document.getElementById("searchKeywordInput").value || "").trim().toLowerCase();
  const typeFilter = document.getElementById("filterTypeSelect").value;
  const catFilter = document.getElementById("filterCategorySelect").value;
  const sortBy = document.getElementById("sortOrderSelect").value;

  let filtered = state.currentItems.filter((it) => {
    if (typeFilter !== "all" && it.item_type !== typeFilter) return false;
    if (catFilter !== "all" && it.category !== catFilter) return false;
    if (kw) {
      const hay = `${it.title} ${it.title_zh} ${it.summary_zh} ${it.raw_summary} ${(it.tags || []).join(" ")} ${it.authors} ${it.source_name}`.toLowerCase();
      if (!hay.includes(kw)) return false;
    }
    return true;
  });

  filtered.sort((a, b) => {
    if (sortBy === "published_at") {
      return String(b.published_at || "").localeCompare(String(a.published_at || ""));
    }
    return Number(b[sortBy] || 0) - Number(a[sortBy] || 0);
  });

  if (!filtered.length) {
    container.innerHTML = `<div class="empty-hint">当前筛选条件下没有匹配的条目。</div>`;
    return;
  }

  container.innerHTML = filtered
    .map((it, idx) => {
      const typeMap = {
        paper: ["📄 论文", "badge-paper"],
        blog: ["✍️ 技术博客", "badge-blog"],
        community: ["🔥 社区讨论", "badge-accent"],
        release: ["📦 版本发布", "badge-release"],
      };
      const [tLabel, tClass] = typeMap[it.item_type] || ["条目", ""];
      const badges = (it.source_badges || [it.source_name])
        .map((b) => `<span class="badge">${escapeHtml(b)}</span>`)
        .join("");

      const intro = it.summary_zh || it.raw_summary || "（暂无简介）";
      const hasDeep = Boolean(it.is_selected && it.deep_dive_markdown);
      const deepActionBtn = hasDeep
        ? `<button class="btn btn-primary btn-sm" onclick="jumpToDeepRead(${it.id})">✅ 已精读 · 阅读详细讲解</button>`
        : `<button id="deepBtn_${it.id}" class="btn btn-secondary btn-sm" onclick="triggerSingleDeepRead(${it.id})">✨ 深度精读此篇</button>`;

      return `
        <div class="item-card">
          <div class="item-card-top">
            <div class="item-badges">
              <span class="badge">#${idx + 1}</span>
              <span class="badge ${tClass}">${tLabel}</span>
              <span class="badge badge-score">★ ${Number(it.final_score || 0).toFixed(1)}</span>
              <span class="badge badge-accent">${escapeHtml(it.category || "推理 Infra")}</span>
              ${badges}
            </div>
            <span style="font-size:12px;color:var(--text-muted);">${escapeHtml((it.published_at || "").slice(0, 16).replace("T", " "))} UTC</span>
          </div>

          <div class="item-title-zh">
            <a href="${escapeHtml(it.url)}" target="_blank" rel="noopener">${escapeHtml(it.title_zh || it.title)} ↗</a>
          </div>
          ${it.title_zh ? `<div class="item-title-en">${escapeHtml(it.title)}</div>` : ""}

          <div class="item-summary">${escapeHtml(intro)}</div>
          ${it.value_reason ? `<div class="item-reason">💡 <strong>价值点评：</strong>${escapeHtml(it.value_reason)}</div>` : ""}

          <div class="item-footer">
            <div class="item-tags">
              ${(it.tags || []).map((t) => `<span class="tag-chip">#${escapeHtml(t)}</span>`).join("")}
            </div>
            <div style="display:flex; gap:8px; align-items:center;">
              ${it.pdf_url ? `<a class="btn btn-ghost btn-sm" href="${escapeHtml(it.pdf_url)}" target="_blank" rel="noopener">PDF ↗</a>` : ""}
              ${deepActionBtn}
            </div>
          </div>
        </div>
      `;
    })
    .join("");
}

function jumpToDeepRead(itemId) {
  state.activeFeaturedId = itemId;
  const featured = state.currentItems.filter((it) => it.is_selected && it.deep_dive_markdown);
  renderFeaturedSection(featured);
  switchMainTab("featured");
  window.scrollTo({ top: 0, behavior: "smooth" });
}

async function triggerSingleDeepRead(itemId) {
  const btn = document.getElementById(`deepBtn_${itemId}`);
  if (btn) {
    btn.disabled = true;
    btn.textContent = "⏳ 正在抓取全文并精读...";
  }
  showToast("正在抓取论文/博客完整正文并生成深度讲解，大约需要 30~60 秒...");
  try {
    const resp = await fetch(`/api/items/${itemId}/deep-read`, { method: "POST" });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "深度精读失败");

    const idx = state.currentItems.findIndex((x) => x.id === itemId);
    if (idx !== -1 && data.item) {
      state.currentItems[idx] = data.item;
    }
    const featured = state.currentItems.filter((it) => it.is_selected && it.deep_dive_markdown);
    document.getElementById("featuredCountPill").textContent = featured.length;
    showToast("🎉 深度阅读与详细讲解生成完毕！");
    jumpToDeepRead(itemId);
  } catch (err) {
    showToast("精读失败: " + err.message);
    if (btn) {
      btn.disabled = false;
      btn.textContent = "✨ 深度精读此篇";
    }
  }
}

async function rerunAiAnalysis() {
  if (!state.currentDigest) return;
  try {
    const resp = await fetch(`/api/digests/${state.currentDigest.id}/analyze`, { method: "POST" });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "启动失败");
    showToast("已启动大模型全量介绍与精选精读，请查看顶部实时进度条！");
  } catch (err) {
    showToast(err.message);
  }
}

async function deleteCurrentDigest() {
  if (!state.currentDigest) return;
  if (!confirm(`确定要删除 ${state.currentDigest.run_date} 这期日报记录吗？`)) return;
  await fetch(`/api/digests/${state.currentDigest.id}`, { method: "DELETE" });
  state.currentDigest = null;
  await refreshDigestsOnly();
  if (state.digests.length) {
    await loadDigestById(state.digests[0].id);
  } else {
    showWelcomeState();
  }
}

function openRunModal() {
  const now = new Date();
  const prev = new Date(now.getTime() - 48 * 3600 * 1000);
  document.getElementById("customEndInput").value = toLocalDatetimeValue(now);
  document.getElementById("customStartInput").value = toLocalDatetimeValue(prev);
  document.getElementById("crawlOnlyCheckbox").checked = !state.settings.has_api_key;
  document.getElementById("runModal").classList.remove("hidden");
}

function closeRunModal() {
  document.getElementById("runModal").classList.add("hidden");
}

function toLocalDatetimeValue(d) {
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}T${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

function toggleCustomTimeInputs() {
  const mode = document.querySelector('input[name="windowMode"]:checked').value;
  document.getElementById("customTimeRow").classList.toggle("hidden", mode !== "custom");
}

async function confirmTriggerRun() {
  const window_mode = document.querySelector('input[name="windowMode"]:checked').value;
  const custom_start = document.getElementById("customStartInput").value;
  const custom_end = document.getElementById("customEndInput").value;
  const crawl_only = document.getElementById("crawlOnlyCheckbox").checked;

  closeRunModal();
  try {
    const resp = await fetch("/api/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ window_mode, custom_start, custom_end, crawl_only }),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "启动任务失败");
    showToast("🚀 检索任务已启动，正在并发拉取全球推理 Infra 数据源...");
  } catch (err) {
    showToast(err.message);
  }
}

function openSettingsModal() {
  const s = state.settings || {};
  document.getElementById("cfgProvider").value = s.llm_provider || "openai_compatible";
  document.getElementById("cfgBaseUrl").value = s.llm_base_url || "";
  document.getElementById("cfgApiKey").value = s.llm_api_key || "";
  document.getElementById("savedKeyHint").textContent = s.llm_api_key_preview ? `(当前已存: ${s.llm_api_key_preview})` : "(未配置)";
  document.getElementById("cfgFastModel").value = s.llm_fast_model || "";
  document.getElementById("cfgDeepModel").value = s.llm_deep_model || "";
  document.getElementById("cfgTopK").value = s.top_k_deep_read || 4;

  document.getElementById("cfgSchedHour").value = s.schedule_hour ?? 10;
  document.getElementById("cfgSchedMinute").value = s.schedule_minute ?? 0;
  document.getElementById("cfgWindowHours").value = s.window_hours ?? 48;
  document.getElementById("cfgTimezone").value = s.timezone || "Asia/Shanghai";
  document.getElementById("cfgSchedEnabled").checked = s.schedule_enabled !== false;
  document.getElementById("cfgCatchUp").checked = Boolean(s.catch_up_on_startup);

  document.getElementById("cfgSrcArxiv").checked = s.enable_arxiv !== false;
  document.getElementById("cfgSrcHf").checked = s.enable_hf_papers !== false;
  document.getElementById("cfgSrcRss").checked = s.enable_rss_blogs !== false;
  document.getElementById("cfgSrcHn").checked = s.enable_hackernews !== false;
  document.getElementById("cfgSrcReddit").checked = s.enable_reddit !== false;
  document.getElementById("cfgSrcGithub").checked = s.enable_github_releases !== false;

  document.getElementById("cfgCustomKeywords").value = (s.custom_keywords || []).join(", ");
  const rssLines = (s.rss_feeds || [])
    .map((f) => `${f.name} | ${f.url} | ${f.dedicated_infra ? "true" : "false"}`)
    .join("\n");
  document.getElementById("cfgRssLines").value = rssLines;
  document.getElementById("testLlmResult").textContent = "";

  document.getElementById("settingsModal").classList.remove("hidden");
}

function closeSettingsModal() {
  document.getElementById("settingsModal").classList.add("hidden");
}

function applyProviderPreset() {
  const p = document.getElementById("cfgProvider").value;
  const preset = state.presets[p];
  if (!preset) return;
  document.getElementById("cfgBaseUrl").value = preset.base_url;
  document.getElementById("cfgFastModel").value = preset.fast_model;
  document.getElementById("cfgDeepModel").value = preset.deep_model;
}

function collectSettingsForm() {
  const kwRaw = document.getElementById("cfgCustomKeywords").value;
  const custom_keywords = kwRaw
    .split(",")
    .map((s) => s.trim())
    .filter(Boolean);

  const rss_feeds = document
    .getElementById("cfgRssLines")
    .value.split("\n")
    .map((line) => line.trim())
    .filter(Boolean)
    .map((line) => {
      const parts = line.split("|").map((x) => x.trim());
      return {
        name: parts[0] || "Custom Blog",
        url: parts[1] || "",
        dedicated_infra: String(parts[2] || "false").toLowerCase() === "true",
        enabled: true,
      };
    })
    .filter((f) => f.url);

  return {
    llm_provider: document.getElementById("cfgProvider").value,
    llm_base_url: document.getElementById("cfgBaseUrl").value.trim(),
    llm_api_key: document.getElementById("cfgApiKey").value.trim(),
    llm_fast_model: document.getElementById("cfgFastModel").value.trim(),
    llm_deep_model: document.getElementById("cfgDeepModel").value.trim(),
    top_k_deep_read: Number(document.getElementById("cfgTopK").value || 4),
    schedule_hour: Number(document.getElementById("cfgSchedHour").value || 10),
    schedule_minute: Number(document.getElementById("cfgSchedMinute").value || 0),
    window_hours: Number(document.getElementById("cfgWindowHours").value || 48),
    timezone: document.getElementById("cfgTimezone").value.trim() || "Asia/Shanghai",
    schedule_enabled: document.getElementById("cfgSchedEnabled").checked,
    catch_up_on_startup: document.getElementById("cfgCatchUp").checked,
    enable_arxiv: document.getElementById("cfgSrcArxiv").checked,
    enable_hf_papers: document.getElementById("cfgSrcHf").checked,
    enable_rss_blogs: document.getElementById("cfgSrcRss").checked,
    enable_hackernews: document.getElementById("cfgSrcHn").checked,
    enable_reddit: document.getElementById("cfgSrcReddit").checked,
    enable_github_releases: document.getElementById("cfgSrcGithub").checked,
    custom_keywords,
    rss_feeds,
  };
}

async function testLlmConnection() {
  const btn = document.getElementById("testLlmBtn");
  const out = document.getElementById("testLlmResult");
  btn.disabled = true;
  out.style.color = "var(--text-secondary)";
  out.textContent = "正在连接大模型 API...";

  try {
    const payload = collectSettingsForm();
    const resp = await fetch("/api/settings/test-llm", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error(data.error || "连接失败");
    out.style.color = "var(--green)";
    out.textContent = `✅ 连接成功！模型回复：${data.reply}`;
  } catch (err) {
    out.style.color = "var(--red)";
    out.textContent = `❌ 失败：${err.message}`;
  } finally {
    btn.disabled = false;
  }
}

async function saveSettings() {
  try {
    const payload = collectSettingsForm();
    const resp = await fetch("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await resp.json();
    if (!resp.ok || !data.ok) throw new Error("保存失败");
    state.settings = data.settings;
    state.scheduler = data.scheduler;
    updateTopbarStatus();
    closeSettingsModal();
    showToast("✅ 配置已保存至 E 盘数据库并实时生效！");
  } catch (err) {
    showToast("保存失败: " + err.message);
  }
}
