"""Three-Stage Inference Infra Pipeline: Crawl -> Full-List Introductions & Value Scoring -> Deep-Dive Reading & Explanation."""

from __future__ import annotations

from datetime import datetime
import json
import threading
import traceback
from typing import Any, Dict, List, Optional, Tuple

from .collectors import collect_all_sources
from .collectors.base import get_standard_window
from .content_extractor import extract_full_content_for_item
from .database import Database
from .llm_client import LLMClient, extract_json_payload

TRIAGE_SYSTEM_PROMPT = """你是一位在大模型与 AI 推理系统（Inference Infrastructure）领域拥有深厚造诣的首席架构师（熟悉 vLLM、SGLang、TensorRT-LLM、PD 分离、KV Cache 压缩与卸载、投机采样、FP8/FP4/INT4 低比特量化、CUDA/Triton/CUTLASS/FlashAttention/FlashInfer 算子优化、MoE 专家并行与 DeepEP 通信优化等）。

你的任务是对过去 48 小时内检索到的推理 Infra 相关论文和技术博客进行【逐篇专业中文介绍】与【技术价值评估打分】。

请严格输出合法的 JSON 对象（不要输出多余解释文字），格式如下：
{
  "items": [
    {
      "idx": 0,
      "is_strictly_infer_infra": true,
      "title_zh": "准确专业的中文标题",
      "category": "从以下选一：推理引擎与集群调度 | KV Cache 与长上下文优化 | 投机采样与解码加速 | 低比特量化与精度优化 | 高性能算子与图编译 | MoE 与分布式并行通信 | 异构硬件与端侧推理 | 推理系统综合架构",
      "tags": ["关键技术词1", "关键技术词2", "关键技术词3"],
      "summary_zh": "130~220字的高密度中文技术介绍：直击它解决什么推理瓶颈、核心技术方案或系统设计是什么、给出了什么量化结果或工程价值（严禁空洞套话）",
      "llm_score": 8.6,
      "value_reason": "一句话犀利点评其核心亮点或局限，说明为何打这个分数"
    }
  ]
}

评分准则 (1.0 ~ 10.0 分)：
- 9.0 ~ 10.0：极具突破性的推理系统/核心算子/架构工作，或核心框架（如 vLLM/SGLang/NVIDIA/DeepSeek 等）重磅技术干货，有扎实吞吐/延迟提升与极高落地价值。
- 7.5 ~ 8.9：针对明确推理瓶颈（KV Cache、量化、投机解码、MoE 通信、调度等）提出了清晰有效的新方法或深度工程实践分析。
- 6.0 ~ 7.4：常规改进、特定边缘场景优化或一般性推理技术讨论。
- < 6.0：与核心推理 Infra 关联较弱、纯刷榜无系统洞察或信息量单薄（若完全无关请将 is_strictly_infer_infra 设为 false）。"""

OVERVIEW_SYSTEM_PROMPT = """你是一位 AI 推理基础设施（Inference Infra）首席技术主编。请根据本期（过去 48 小时）收录的推理 Infra 论文与技术博客清单，撰写一份简明扼要、洞察深刻的【48 小时推理 Infra 热点全景导读】（Markdown 格式，250~450 字）。
要求：
1. 提炼本期最值得关注的 2~3 个技术风向（例如某类 KV Cache 方案集中涌现、核心推理框架的新架构演进、低精度算子突破等）；
2. 点名提及最具代表性的几项工作，帮助读者 30 秒把握全局脉络；
3. 语言干练专业，不讲废话。"""

DEEP_DIVE_SYSTEM_PROMPT = """你是一位顶级的 AI 推理基础设施（Inference Infrastructure）首席架构师兼技术导师。
现在请你对这篇精选出的高价值推理 Infra 论文/技术博客的【完整原文内容】进行深入研读，并为我撰写一份逻辑严密、深入浅出、干货拉满的【深度阅读与详细讲解报告】（使用优雅的 Markdown 格式，必要时使用 LaTeX 公式 `$...$` / `$$...$$` 辅助拆解机制）。

请按以下五个模块展开详细讲解（切忌泛泛而谈或只复述摘要，必须深入到原文的具体机制、设计细节与实验数字）：

### 1. 核心导读与一句话洞察 (TL;DR)
- **它解决了什么核心问题**、**核心创新手段是什么**、**最终取得了怎样的硬核收益**（给出具体吞吐/TTFT/TPOT/显存/算力利用率数字）。

### 2. 背景痛点与系统瓶颈剖析 (Why It Matters)
- 现有主流推理系统（如标准 vLLM / SGLang / FlashAttention / 常规量化或并行方案）在该场景下卡在什么物理瓶颈？（例如：HBM 带宽受限 Memory-bound、算力受限 Compute-bound、All-to-All 通信尾延迟、KV Cache 显存爆炸、Prefill 与 Decode 干扰等）。
- 之前的方法为什么不够好？

### 3. 核心架构与关键技术深潜 (How It Works — 重点详讲)
- 抽丝剥茧地讲清楚它的核心方法、系统架构、数据结构或算法执行流程。
- 深入关键细节（例如：分块策略、内存布局、调度状态机、算子流水线设计、量化缩放因子处理、投机树验证机制、通信隐藏策略等）。如果原文有核心公式或流程，请清晰推导并配以通俗直觉解释。

### 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)
- 测试硬件平台（如 H100 / A100 / B200 等）、模型规模（Dense / MoE, 7B~671B）、对比基线（Baselines）与负载特征。
- 核心加速比、精度无损/微损表现，以及消融实验（Ablation Study）揭示了哪个子模块贡献最大。

### 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)
- **适用场景**：这项技术最适合在什么样的生产推理场景落地？
- **潜在代价与局限性**：它引入了什么额外开销、硬件前提假设或边界条件？
- **给推理 Infra 工程师的启发**：我们可以从中借鉴什么设计思想？

（篇幅要求：全文约 2200~3800 字，结构紧凑、重在硬核细节与数据，请务必完整写完上述全部 5 个小节，切勿在文末表格或段落中途截断。）"""


class PipelineRunner:
    def __init__(self, db: Database, echo_stdout: bool = False) -> None:
        self.db = db
        self.echo_stdout = echo_stdout
        self._lock = threading.Lock()
        self._state: Dict[str, Any] = {
            "is_running": False,
            "current_digest_id": None,
            "stage": "idle",
            "progress_pct": 0,
            "message": "就绪",
            "logs": [],
            "started_at": None,
        }

    def get_live_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "is_running": self._state["is_running"],
                "current_digest_id": self._state["current_digest_id"],
                "stage": self._state["stage"],
                "progress_pct": self._state["progress_pct"],
                "message": self._state["message"],
                "logs": list(self._state["logs"][-60:]),
                "started_at": self._state["started_at"],
            }

    def _log(self, msg: str, stage: Optional[str] = None, pct: Optional[int] = None) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        if self.echo_stdout:
            print(line, flush=True)
        with self._lock:
            self._state["logs"].append(line)
            self._state["message"] = msg
            if stage is not None:
                self._state["stage"] = stage
            if pct is not None:
                self._state["progress_pct"] = pct

    def run_sync(
        self,
        trigger_type: str = "scheduled",
        window_mode: str = "standard_10am",
        custom_start_iso: Optional[str] = None,
        custom_end_iso: Optional[str] = None,
        crawl_only: bool = False,
        raise_on_error: bool = True,
    ) -> int:
        with self._lock:
            self._state = {
                "is_running": True,
                "current_digest_id": None,
                "stage": "initializing",
                "progress_pct": 2,
                "message": "正在初始化无头检索与精读任务...",
                "logs": [],
                "started_at": datetime.now().isoformat(),
            }
        self._execute_pipeline(
            trigger_type=trigger_type,
            window_mode=window_mode,
            custom_start_iso=custom_start_iso,
            custom_end_iso=custom_end_iso,
            crawl_only=crawl_only,
        )
        digest_id = self._state.get("current_digest_id")
        if digest_id is None:
            raise RuntimeError("流水线未生成有效的日报记录")
        digest = self.db.get_digest(int(digest_id))
        if raise_on_error and digest and digest.get("status") == "failed":
            raise RuntimeError(f"流水线执行失败: {digest.get('error_message')}")
        return int(digest_id)

    def start_run_async(
        self,
        trigger_type: str = "manual",
        window_mode: str = "standard_10am",
        custom_start_iso: Optional[str] = None,
        custom_end_iso: Optional[str] = None,
        crawl_only: bool = False,
    ) -> Tuple[bool, str]:
        with self._lock:
            if self._state["is_running"]:
                return False, "当前已有搜索与精读任务正在运行中，请稍候查看进度。"
            self._state = {
                "is_running": True,
                "current_digest_id": None,
                "stage": "initializing",
                "progress_pct": 2,
                "message": "正在初始化搜索任务...",
                "logs": [],
                "started_at": datetime.now().isoformat(),
            }

        t = threading.Thread(
            target=self._execute_pipeline,
            kwargs={
                "trigger_type": trigger_type,
                "window_mode": window_mode,
                "custom_start_iso": custom_start_iso,
                "custom_end_iso": custom_end_iso,
                "crawl_only": crawl_only,
            },
            daemon=True,
        )
        t.start()
        return True, "任务已启动"

    def rerun_ai_on_digest_async(self, digest_id: int) -> Tuple[bool, str]:
        with self._lock:
            if self._state["is_running"]:
                return False, "当前已有任务正在执行，请等待完成后再试。"
            self._state = {
                "is_running": True,
                "current_digest_id": digest_id,
                "stage": "triage",
                "progress_pct": 20,
                "message": "正在加载已采集条目并启动大模型分析...",
                "logs": [],
                "started_at": datetime.now().isoformat(),
            }

        t = threading.Thread(
            target=self._execute_ai_stages_for_existing_digest,
            kwargs={"digest_id": digest_id},
            daemon=True,
        )
        t.start()
        return True, "已启动 AI 简介生成与精选精读"

    def _execute_pipeline(
        self,
        trigger_type: str,
        window_mode: str,
        custom_start_iso: Optional[str],
        custom_end_iso: Optional[str],
        crawl_only: bool,
    ) -> None:
        digest_id: Optional[int] = None
        try:
            settings = self.db.get_settings()
            w_start, w_end = get_standard_window(
                tz_name=settings.get("timezone", "Asia/Shanghai"),
                anchor_hour=int(settings.get("schedule_hour", 10)),
                anchor_minute=int(settings.get("schedule_minute", 0)),
                window_hours=int(settings.get("window_hours", 48)),
                mode=window_mode,
                custom_start_iso=custom_start_iso,
                custom_end_iso=custom_end_iso,
            )

            label = f"{w_start.strftime('%Y-%m-%d %H:%M')} 至 {w_end.strftime('%Y-%m-%d %H:%M')}"
            self._log(f"确定检索时间窗口: {label} ({settings.get('timezone', 'Asia/Shanghai')})", "collecting", 6)

            digest_id = self.db.create_digest(
                window_start=w_start.isoformat(),
                window_end=w_end.isoformat(),
                trigger_type=trigger_type,
                status="running",
            )
            with self._lock:
                self._state["current_digest_id"] = digest_id

            self._log("正在并发检索 arXiv、HF Daily Papers、核心推理框架技术博客、HN、Reddit 与 GitHub...", "collecting", 12)
            items, diagnostics = collect_all_sources(
                w_start,
                w_end,
                settings=settings,
                log_fn=lambda m: self._log(m),
            )

            inserted_items = self.db.insert_items_for_digest(digest_id, items)
            self.db.update_digest(
                digest_id,
                total_items=len(inserted_items),
                diagnostics_json=json.dumps(diagnostics, ensure_ascii=False),
            )

            if not inserted_items:
                self.db.update_digest(
                    digest_id,
                    status="completed",
                    overview_markdown=(
                        f"在时间窗口 **{label}** 内暂未检索到新发布的推理 Infra 论文或技术博客。"
                        "（提示：周末 arXiv 不发布新论文属正常现象，您可尝试切换为滚动时间或自定义时间段检索。）"
                    ),
                )
                self._log("该时间窗口内未发现新条目，任务完成。", "completed", 100)
                return

            llm = LLMClient(settings)
            if crawl_only or not llm.is_configured:
                msg_overview = (
                    f"已完成 **{label}** 时间窗口内的全网搜索，共收录 **{len(inserted_items)}** 篇推理 Infra 相关论文与技术博客。\n\n"
                    "> 当前为「仅采集 / 未配置 API Key」状态，以下列表展示原始英文摘要与规则分类评分。"
                    "在右上角 **系统与 API 设置** 中配置您的大模型 API Key 后，点击 **「对本期执行 AI 简介与深度精读」** 即可自动生成全量中文介绍并挑选高价值内容做深度讲解！"
                )
                self.db.update_digest(
                    digest_id,
                    status="collected_no_llm",
                    overview_markdown=msg_overview,
                )
                self._log(
                    f"采集完成（共 {len(inserted_items)} 篇）。配置 API Key 后可随时触发 AI 全量介绍与精选精读。",
                    "completed",
                    100,
                )
                return

            self._run_llm_analysis_and_deep_read(digest_id, inserted_items, settings, llm, label)

        except Exception as exc:
            err_detail = f"{exc}\n{traceback.format_exc()}"
            self._log(f"任务执行出错: {exc}", "error", 100)
            if digest_id is not None:
                self.db.update_digest(digest_id, status="failed", error_message=err_detail[:2000])
        finally:
            with self._lock:
                self._state["is_running"] = False

    def _execute_ai_stages_for_existing_digest(self, digest_id: int) -> None:
        try:
            settings = self.db.get_settings()
            llm = LLMClient(settings)
            if not llm.is_configured:
                raise RuntimeError("请先在右上角「系统与 API 设置」中配置有效的大模型 API Key。")

            digest = self.db.get_digest(digest_id)
            if not digest:
                raise RuntimeError(f"未找到日报记录 #{digest_id}")

            items = self.db.get_items_for_digest(digest_id)
            if not items:
                raise RuntimeError("该期日报中没有待分析的条目。")

            self.db.update_digest(digest_id, status="running", error_message="")
            label = f"{digest['window_start'][:16].replace('T', ' ')} 至 {digest['window_end'][:16].replace('T', ' ')}"
            self._run_llm_analysis_and_deep_read(digest_id, items, settings, llm, label)
        except Exception as exc:
            self._log(f"AI 分析执行失败: {exc}", "error", 100)
            self.db.update_digest(digest_id, status="failed", error_message=str(exc))
        finally:
            with self._lock:
                self._state["is_running"] = False

    def _run_llm_analysis_and_deep_read(
        self,
        digest_id: int,
        items: List[Dict[str, Any]],
        settings: Dict[str, Any],
        llm: LLMClient,
        window_label: str,
    ) -> None:
        batch_size = 10
        total = len(items)
        self._log(f"开始对全部 {total} 篇相关内容生成专业中文介绍与价值评分...", "triage", 28)

        kept_items: List[Dict[str, Any]] = []
        for start_idx in range(0, total, batch_size):
            batch = items[start_idx : start_idx + batch_size]
            pct = 28 + int((start_idx / max(1, total)) * 28)
            self._log(
                f"正在生成全量中文简介与评分 ({start_idx + 1}~{min(start_idx + batch_size, total)} / {total})...",
                "triage",
                pct,
            )

            prompt_entries = [
                {
                    "idx": local_i,
                    "type": it["item_type"],
                    "source": it["source_name"],
                    "badges": it.get("source_badges", []),
                    "title": it["title"],
                    "authors": it.get("authors", ""),
                    "abstract_or_summary": (it.get("raw_summary") or "")[:1400],
                }
                for local_i, it in enumerate(batch)
            ]

            try:
                raw_reply = llm.chat(
                    messages=[
                        {"role": "system", "content": TRIAGE_SYSTEM_PROMPT},
                        {
                            "role": "user",
                            "content": f"请分析以下 {len(batch)} 篇候选内容并输出 JSON：\n"
                            + json.dumps(prompt_entries, ensure_ascii=False, indent=2),
                        },
                    ],
                    use_deep_model=False,
                    max_tokens=4096,
                )
                parsed = extract_json_payload(raw_reply)
                result_list = parsed.get("items") if isinstance(parsed, dict) else parsed
                by_idx = {
                    int(r.get("idx", -1)): r
                    for r in (result_list or [])
                    if isinstance(r, dict) and "idx" in r
                }
            except Exception as exc:
                self._log(f"[简介批次降级] 批次 {start_idx // batch_size + 1} 解析异常，保留原始信息: {exc}")
                by_idx = {}

            for local_i, it in enumerate(batch):
                r = by_idx.get(local_i)
                if r:
                    strict_ok = bool(r.get("is_strictly_infer_infra", True))
                    llm_score = float(r.get("llm_score", it.get("initial_rank_score", 6.5)) or 6.5)
                    llm_score = round(min(10.0, max(1.0, llm_score)), 2)
                    if not strict_ok and llm_score < 5.0 and not it.get("dedicated_infra"):
                        llm_score = min(llm_score, 3.5)

                    title_zh = str(r.get("title_zh") or "").strip()
                    summary_zh = str(r.get("summary_zh") or "").strip()
                    category = str(r.get("category") or it.get("category") or "推理系统综合架构").strip()
                    tags = r.get("tags") if isinstance(r.get("tags"), list) else it.get("matched_keywords", [])
                    value_reason = str(r.get("value_reason") or "").strip()
                else:
                    llm_score = float(it.get("initial_rank_score") or 6.5)
                    title_zh = ""
                    summary_zh = it.get("raw_summary") or ""
                    category = it.get("category") or "推理系统综合架构"
                    tags = it.get("matched_keywords") or []
                    value_reason = "基于领域关键词与社区热度自动评估"

                heat_score = float(it.get("heat_score") or 5.0)
                final_score = round(llm_score * 0.74 + heat_score * 0.26, 2)

                self.db.update_item_triage(
                    item_id=it["id"],
                    title_zh=title_zh,
                    summary_zh=summary_zh,
                    category=category,
                    tags=tags[:5],
                    llm_score=llm_score,
                    final_score=final_score,
                    value_reason=value_reason,
                )
                it.update(
                    {
                        "title_zh": title_zh,
                        "summary_zh": summary_zh,
                        "category": category,
                        "tags": tags[:5],
                        "llm_score": llm_score,
                        "final_score": final_score,
                        "value_reason": value_reason,
                    }
                )
                if final_score >= 4.2:
                    kept_items.append(it)

        if not kept_items:
            kept_items = list(items)

        kept_items.sort(key=lambda x: (x.get("final_score", 0), x.get("llm_score", 0)), reverse=True)

        self._log("正在生成过去 48 小时推理 Infra 热点趋势全景导读...", "overview", 60)
        overview_md = self._generate_overview(llm, kept_items[:25], window_label)
        self.db.update_digest(digest_id, overview_markdown=overview_md)

        top_k = max(1, min(10, int(settings.get("top_k_deep_read", 4) or 4)))
        selected = self._select_diverse_top_items(kept_items, top_k=top_k)

        self._log(
            f"已从 {len(kept_items)} 篇内容中精选出 {len(selected)} 篇最高价值论文与博客，开始抓取全文并逐篇深度精读...",
            "deep_reading",
            65,
        )

        for idx, sel_item in enumerate(selected, start=1):
            pct = 65 + int(((idx - 1) / max(1, len(selected))) * 32)
            short_title = (sel_item.get("title_zh") or sel_item["title"])[:42]
            self._log(f"[精读 {idx}/{len(selected)}] 正在抓取全文并深度研读《{short_title}...》", "deep_reading", pct)
            try:
                self._perform_single_deep_read(sel_item, llm)
            except Exception as exc:
                self._log(f"[精读警告] 《{short_title}》精读生成异常: {exc}")

        self.db.update_digest(digest_id, status="completed", selected_count=len(selected))
        self._log(f"今日推理 Infra 检索与 {len(selected)} 篇深度精读讲解已全部完成！", "completed", 100)

    def _select_diverse_top_items(self, sorted_items: List[Dict[str, Any]], top_k: int) -> List[Dict[str, Any]]:
        if len(sorted_items) <= top_k:
            return sorted_items

        papers = [x for x in sorted_items if x.get("item_type") == "paper" and x.get("llm_score", 0) >= 6.5]
        blogs = [x for x in sorted_items if x.get("item_type") != "paper" and x.get("llm_score", 0) >= 6.5]

        selected: List[Dict[str, Any]] = []
        selected_ids = set()

        if papers and top_k >= 2:
            selected.append(papers[0])
            selected_ids.add(papers[0]["id"])
        if blogs and top_k >= 2:
            selected.append(blogs[0])
            selected_ids.add(blogs[0]["id"])

        for item in sorted_items:
            if len(selected) >= top_k:
                break
            if item["id"] not in selected_ids:
                selected.append(item)
                selected_ids.add(item["id"])

        selected.sort(key=lambda x: x.get("final_score", 0), reverse=True)
        return selected

    def _generate_overview(self, llm: LLMClient, top_items: List[Dict[str, Any]], window_label: str) -> str:
        digest_briefs = [
            f"- [{it['item_type'].upper()} | {it['source_name']} | 评分 {it.get('llm_score', '-')}] "
            f"{it.get('title_zh') or it['title']}: {it.get('summary_zh') or it.get('raw_summary', '')[:160]}"
            for it in top_items
        ]
        try:
            return llm.chat(
                messages=[
                    {"role": "system", "content": OVERVIEW_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"时间窗口：{window_label}\n本期核心收录内容如下：\n" + "\n".join(digest_briefs),
                    },
                ],
                use_deep_model=False,
                max_tokens=1500,
            )
        except Exception as exc:
            return f"本期（{window_label}）共检索收录 {len(top_items)} 篇高相关推理 Infra 论文与技术博客。（综述生成提示：{exc}）"

    def _perform_single_deep_read(self, item: Dict[str, Any], llm: LLMClient) -> Dict[str, Any]:
        full_text, extract_source = extract_full_content_for_item(item, max_chars=42000)

        user_prompt = (
            f"请深入阅读并详细讲解以下推理 Infra {'学术论文' if item.get('item_type') == 'paper' else '技术博客/工程发布'}：\n\n"
            f"- **原始标题**: {item['title']}\n"
            f"- **中文标题**: {item.get('title_zh') or item['title']}\n"
            f"- **来源 / 作者**: {item['source_name']} | {item.get('authors') or '官方团队'}\n"
            f"- **原文链接**: {item['url']}\n"
            f"- **全文提取方式**: {extract_source}（共 {len(full_text)} 字符）\n"
            f"- **初筛价值点评**: {item.get('value_reason') or ''}\n\n"
            f"================ 原文完整内容开始 ================\n"
            f"{full_text}\n"
            f"================ 原文完整内容结束 ================\n"
        )

        deep_markdown = llm.chat(
            messages=[
                {"role": "system", "content": DEEP_DIVE_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            use_deep_model=True,
            max_tokens=8192,
            timeout=240,
        )

        self.db.save_item_deep_dive(
            item_id=item["id"],
            is_selected=True,
            deep_dive_markdown=deep_markdown,
            full_text_excerpt=full_text[:28000],
            extraction_method=extract_source,
        )
        return {
            "item_id": item["id"],
            "extraction_method": extract_source,
            "deep_dive_markdown": deep_markdown,
        }

    def deep_read_item_on_demand(self, item_id: int) -> Dict[str, Any]:
        settings = self.db.get_settings()
        llm = LLMClient(settings)
        if not llm.is_configured:
            raise RuntimeError("请先在右上角「系统与 API 设置」中填入大模型 API Key。")
        item = self.db.get_item(item_id)
        if not item:
            raise RuntimeError(f"未找到条目 #{item_id}")
        res = self._perform_single_deep_read(item, llm)
        self.db.refresh_digest_selected_count(item["digest_id"])
        return res

    def answer_item_question(self, item_id: int, question: str) -> Dict[str, Any]:
        settings = self.db.get_settings()
        llm = LLMClient(settings)
        if not llm.is_configured:
            raise RuntimeError("请先在「系统与 API 设置」中配置大模型 API Key。")

        item = self.db.get_item(item_id)
        if not item:
            raise RuntimeError("未找到对应论文或博客条目。")

        full_text = item.get("full_text_excerpt") or ""
        if not full_text:
            full_text, method = extract_full_content_for_item(item, max_chars=28000)
            self.db.save_item_full_text_only(item_id, full_text[:28000], method)

        history = self.db.get_item_qa_history(item_id)
        messages: List[Dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "你是一位精通大模型推理基础设施（Inference Infra）的首席架构师导师。"
                    "请基于下方提供的论文/技术博客原文与已有精读报告，准确、深入、清晰地回答用户的追问。"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"【当前研读文献】{item['title']}\n"
                    f"【已有精读笔记】\n{(item.get('deep_dive_markdown') or '')[:6000]}\n\n"
                    f"【原文核心正文】\n{full_text[:20000]}"
                ),
            },
            {"role": "assistant", "content": "我已完整掌握该篇推理 Infra 文献的正文与技术细节，请提出你的问题。"},
        ]
        for turn in history[-8:]:
            messages.append({"role": "user", "content": turn["question"]})
            messages.append({"role": "assistant", "content": turn["answer"]})
        messages.append({"role": "user", "content": question})

        answer = llm.chat(messages=messages, use_deep_model=True, max_tokens=3000, timeout=150)
        return self.db.add_item_qa(item_id=item_id, question=question, answer=answer)
