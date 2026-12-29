# InferPulse 推理 Infra 每日雷达报告 (2026-12-29)

- **检索时间窗口**: `2026-12-27T10:00:00+08:00` 至 `2026-12-29T10:00:00+08:00`
- **全量相关收录**: 52 篇 | **深度精读讲解**: 4 篇

---

## 一、48 小时推理 Infra 热点全景导读

# 48 小时推理 Infra 热点全景导读（12.27–12.29）

**风向一：KV Cache 压缩从"省内存"走向"改注意力路径"。** 本期最重的一篇是 **2KB Token**（9.2）：把全层 K/V 压成单个 2KB int4 共享码，融合内核直接对其做注意力、不解包，L4 上解码快 7.9–9.0×。与之呼应的是 **KV-Kashin**（无码本 2-bit key，H200 上 KV 容量 6.9×）和 **FlashAdapter-KV**（SSD 卸载场景的跨层潜在索引）。理论侧 **"比特便宜，维度不便宜"**（9.0）给出关键警示：压缩的真正代价是信号抹除而非噪声，MSE 无法预测功能损伤——这直接解释了为何"共享跨层码"路线能成立。

**风向二：调度粒度上移，Agent 与稀疏注意力成为一等公民。** **vLLM-Router**（8.8）把多轮 Agent 视为程序而非请求，跨轮复用缓存；**MoE Agent 服务**（8.5）按工作流 slice 调度以提升专家局部性。DeepSeek 侧 **Linear Indexer**（8.9）指出 Lightning Indexer 占 256K 预填充 GPU 忙碌时间 33.3%，免训练折叠 64 头为 1，TTFT 加速 1.39–1.73×。

**风向三：投机解码与循环层的系统化。** **LEND**（8.8）借目标模型冻结头读长上下文，1M 输入下接受长度 4.91；**TreeStack**（8.8）解决循环层树验证的状态克隆，内存降 28–70×。

**工程侧**：vLLM Ascend 完成从厂商分支到原生插件的范式收敛；llama.cpp 修掉 SWA 槽位回收与 K-shift 重复 RoPE 缩放两个长上下文正确性 bug。

---

## 二、精选高价值论文与技术博客深度讲解 (4 篇)

### 精读 1：vLLM-Router 的 Agent 感知调度：从请求到程序
- **英文原标题**: From Requests to Programs: Agent-Aware Scheduling in vLLM-Router Dec 28, 2026 · 33 min read How vLLM-Router optimizes throughput and latency for multi-turn agent inference by balancing cluster load and reusing cached work across turns. AgentX results on NVIDIA H20-3e and Ascend 9...
- **来源 / 类型**: vLLM Official Blog (blog) | **细分方向**: 推理引擎与集群调度
- **综合评分**: 8.2 (AI 价值分: 8.8 / 热度分: 6.5)
- **原文链接**: https://blog.vllm.ai/blog/2026-12-28-vllm-router-agent-aware-scheduling

# 深度阅读报告：vLLM-Router 的 Agent 感知调度——从请求到程序

> **原文**：*From Requests to Programs: Agent-Aware Scheduling in vLLM-Router*（vLLM Official Blog, 2026-12-28）
> **核心命题**：把调度粒度从"单请求"提升到"多轮程序（Program）"，在跨轮 KV 复用与集群负载均衡之间做显式权衡。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**它解决了什么核心问题**：多轮 Agent 推理（编码 Agent、工具调用 Agent）中，一个任务会拆成几十上百次模型调用，相邻轮次共享 95%+ 的输入前缀。但传统路由（如 vLLM-Router 0.1.15 的 session 一致性哈希）只按"单请求"调度，导致一个反直觉的现象：**即使前缀缓存命中率高达 ~95%，请求仍要在引擎队列里平均等待 19.58 秒**——因为首轮放置决定了后续几十轮的落点，多个 session 的工具调用同时结束后会集体涌回同一个副本，缓存全命中却全部排队，而其他副本算力闲置。

**核心创新手段**：vLLM-Router 把调度对象从 Request 升级为 **Program**（用 `Program ID` 串联同一 Agent 的多轮请求），并引入四件套协同机制：

1. **两级 Tokenizer 缓存（L0/L1）**：避免每轮对长前缀重复 CPU 分词；
2. **Agent-Aware 准入控制**：以 Program 为单位做准入，含"当前轮 KV + 未来增长 headroom"双检查，并用 **Progress-TTL** 动态决定轮间保留时长；
3. **KV-aware 负载均衡**：订阅 ZeroMQ KV 事件维护近实时前缀索引，把"前缀复用收益"与"在途负载成本"折算成统一的时间单位比较；
4. **Session Affinity**：跨轮绑定执行副本（colocated）或 D 副本（disaggregated），P 侧可每轮重选。

**硬核收益（AgentX Full 回放，DeepSeek-V4.1-Flash-1017 + DSpark 投机解码）**：

| 场景 | 关键数字 |
|---|---|
| H20-3e Colocated, C128 | 首 token 平均提前 **5.58 s**（15.65 vs 21.23 s）；引擎队列 19.58 → 8.52 s，含网关总排队约 14.14 s（**-28%**）；E2E 70.68 → 69.47 s（-1.71%）；吞吐基本持平（+0.14%） |
| H20-3e Colocated, C64 | 吞吐 **1,788.05 tok/s**，较 0.1.15 **+5.51%**，较 Dynamo +12.41%，较 SMG +1.50% |
| Ascend 910C Colocated, C64 | 吞吐 **994.85 tok/s**，较 0.1.15 **+25.47%**，较 Dynamo +5.87%，较 SMG +19.91%；E2E 均值 -26.45%，P99 -33.39% |
| H20-3e Disaggregated, C128 | 吞吐 **2,275.10 tok/s**（+2.28% vs 0.1.15，+9.63% vs Dynamo，+1.27% vs SMG）；E2E 56.20 s（-8.86% / -19.04% / -9.24%）；P 队列长度绝对差 29.22 → 9.33（**-68.1%**） |
| 前端分词（mock 双 Rust gRPC worker） | L1 缓存使前端中位耗时 58–70 ms → **3.2–3.5 ms**，客户端 TTFT 中位数降 **46.8%–49.0%** |

一句话洞察：**Agent 推理的性能瓶颈不在单次推理，而在"首轮放置 × 轮间到达分布 × 缓存驻留"三者耦合形成的排队动力学；把调度粒度提升到 Program 并用时间成本模型统一度量复用收益与负载代价，是解开这个耦合的关键。**

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 负载特征：长前缀 + 间歇性需求

AgentX 数据集（`semianalysis_cc_traces_weka_062126`）含 393 个源 session、98,827 次模型请求。原文给出三个关键统计：

- **前缀重叠极高**：某 256k session 第 40 轮输入 131,264 token，其中 **129,408 token 与上一轮前缀匹配，重叠率 98.6%**；52.5% 的相邻顶层请求对共享超过 128,000 token，而共享前缀之外的中位新增 token 仅 **1,600**。
- **轮间间隔呈重尾分布**：28,051 个轮间间隔中，**79.3% ≤ 10 秒**；但 > 1 分钟的间隔虽只占 **12.3%**，却贡献了 **89.2%** 的轮间总时长。
- **副本切换破坏复用**：模拟显示，session 固定在单副本时仅 **3.1%** 输入 token 落在本地匹配前缀之外；在 4 副本间轮转则升至 **11.2%**。

### 2.2 四类系统瓶颈

**(1) CPU 侧重复分词（Tokenizer-bound）**：引擎能复用 KV，但每轮仍要在 CPU 上把整段长文本重新 tokenize。高并发下这成为 TTFT 与集群吞吐的隐性瓶颈——这是典型的"GPU 侧已优化、CPU 侧被忽略"的失衡。

**(2) 间歇性需求与"未来需求不可见"**：工具调用使每个 session 的算力需求呈脉冲式。逐请求独立调度时，调度器看不到未完成任务的未来需求：若某副本在短工具调用期间接了大量新任务，返回的 Agent 即使 100% 前缀命中也要排队；内存压力下还可能触发 KV block 驱逐，导致前缀重算。反之，若为长工具调用预留容量，又会阻塞新任务、造成资源闲置。

**(3) 前缀复用 vs 副本负载的两难**：最短队列的副本未必最快返回首 token——长上下文下还取决于能复用多少历史计算。仅按负载路由会低估重算与传输成本；仅按最长前缀匹配路由又会把工作过度集中到一个副本，把省下的计算又赔进排队。在 P/D 分离且支持增量传输时，D 副本缺失的 KV 越多，P 需要发送的数据越多，这个权衡更尖锐。

**(4) 副本切换打断 KV 复用**：模型回复本身会成为下一轮 prompt 的一部分，其 KV 留在解码它的副本上。切副本意味着传输或重算缺失状态。

### 2.3 之前的方法为什么不够好

- **一致性哈希（vLLM-Router 0.1.15）**：保证 session 亲和，但完全不做负载感知，首轮放置一旦失衡，后续几十轮全部继承这个失衡。
- **Dynamo v1.7.0**：有 KV-aware routing + session affinity + ThunderAgent 准入，但 ThunderAgent 偏好"活跃 program 已分配 token 最少的副本"，KV selector 在该副本仍 eligible 时尊重该选择——**准入与放置耦合**，导致首轮 TTFT 偏高（匹配首轮均值 37.85 s vs vLLM-Router 14.54 s，差 23.31 s / 61.6%）。
- **SMG v1.15.0**：逐请求准入，全局 in-flight 上限触发时后续轮次也要重新排队；且按到达顺序排队，不做重算成本排序。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 总体架构：把生命周期、缓存状态、实时负载纳入同一决策

vLLM-Router 的调度决策由四条链路汇聚（原文 Figure 5）：

```
请求准备（L0/L1 分词缓存 → token IDs）
        ↓
Agent-Aware 准入控制（Program 级：容量 + 增长 headroom）
        ↓
KV-aware 负载均衡（前缀复用收益 vs 在途负载成本）
        ↓
Session Affinity（跨轮绑定执行副本 / D 副本）
```

关键设计原则：**准入（admission）与放置（placement）解耦**。Program 先获得"准入资格"（逻辑容量预留），再在每轮独立选择具体副本。这样既能让一个准入覆盖多轮，又能在每轮重新平衡负载。

### 3.2 Worker 集成与两级 Tokenizer 缓存

- **HTTP worker**：按需向后端请求 token IDs。
- **gRPC worker（vLLM Rust frontend）**：Router 用 `vllm-chat` 和 `vllm-tokenizer` 两个 Rust crate 在本地渲染 chat template 并分词，把 token IDs 发给 worker 推理，同时复用于前缀匹配与重试——**省掉一次网络往返和一次冗余分词**。
- **L0 缓存**：精确输入匹配直接返回 token IDs。
- **L1 缓存**：Agent 追加工具输出后，复用"到已验证 tokenizer 边界为止的最长匹配前缀"，只编码剩余文本。

> 直觉解释：L1 的本质是把"前缀缓存"的思想从 GPU 侧 KV 前移到 CPU 侧 tokenizer——既然 98.6% 的文本没变，就没必要重新编码 98.6% 的文本。实测在 C128 的一小时内，L1 为约 **7.04 亿 token** 复用了分词结果。

### 3.3 Agent-Aware 准入控制

**Program 粒度**：用 `Program ID` 跨轮关联请求、共享准入状态。同一用户任务内，主 Agent 与其 subagent 可用不同 Program ID 独立申请准入。

**首轮准入的三重检查**：

1. **并发与负载**：启用 global queueing 时，每个 model pool 维护单一 pending 队列（新 program 与恢复 program 共享）。副本达到 active-program 上限或积压过多等待请求时停止准入。新 program 等待时**不承诺副本**，以便负载变化时重新考虑放置。
2. **当前轮 KV**：由输入长度 + 期望输出长度估算 KV footprint，排除容量不足的副本。优先用 worker 上报的实时 KV 使用量，否则用活跃 program 的逻辑分配估算。
3. **未来轮次 headroom**：估算方式为
   $$\text{headroom} \approx \mathbb{E}[\text{剩余轮数}] \times \overline{\text{每轮新增 token}}$$
   其中每轮新增 token 由近期轮次统计得出。**colocated 服务中 headroom 只影响准入判断，但只对当前轮计费**——这是避免"预留即浪费"的关键设计。

**准入确认与逐轮派发**：

- **容量复查**：确认准入前再查一次容量，防止多个 program 争抢同一空间（colocated 查执行副本，disaggregated 查 D 副本）。
- **一次准入覆盖多轮**：网关仍逐请求派发。disaggregated 下可对每个 D 副本限制 in-flight 请求数（从派发到 P 起算，直到 decode 完成），D 达上限时网关暂缓新请求。
- **优先级**：可优先派发 prefill 工作量小的请求；但为防止大请求反复让位给小请求，等待超过阈值后最老的 eligible 请求获得优先权（防饥饿）。

### 3.4 成本模型与 Progress-TTL（本文最精巧的部分）

成本模型把收益与代价统一折算为**时间单位**。

**(a) Batching gains（批处理收益）**：若 colocated 副本能容纳当前轮但缺少增长 headroom，调度器估算"更大 batch 能省多少 decode 时间"（基于 batch size 与总上下文长度）。**只有当节省的 decode 时间能覆盖新增的 prefill 工作与预期重算成本时，才放宽 headroom 检查**。disaggregated 下，headroom 不足的 D 副本直接不合格。

**(b) Dynamic retention（Progress-TTL）**：每轮结束后要决定"保留多久"（TTL）。做法：

1. 对副本近期轮间间隔拟合**对数正态分布**；
2. 用该分布估计"下一请求在各候选保留期内到达的概率" $P(\text{arrive} < \text{TTL})$；
3. 估计有重算风险的 token 的 prefill 时间；
4. 估计对并发解码的影响。

核心决策公式（原文给出）：

$$\text{Expected net benefit} = P(\text{next turn arrives before expiry}) \times T_{\text{recompute}} - \overline{T_{\text{retention}}}$$

其中 $\overline{T_{\text{retention}}}$ 是平均保留时间——因为保留期内等待工具的 program **仍占用副本的 active-program 名额**，保留越久，新 program 等待越久，这个代价用平均保留时间度量。

调度器选择期望净收益最大的保留期，默认上限 10 秒（`max_acting_ttl_seconds`）。历史数据不足时立即 pause。保留在下一轮到达或计时器到期时结束。**Progress-TTL 在 colocated program 调度下默认启用，也可在 D 上运行。**

> 直觉解释：这是一个"押注"模型——押下一轮会不会在 TTL 内回来。押对了省下重算 prefill 的时间，押错了白占一个名额。对数正态拟合让押注概率随该副本的实际到达节奏自适应，而不是拍一个固定 TTL。

### 3.5 程序的继续、暂停与恢复状态机

| 状态转移 | 行为 |
|---|---|
| **保留期内继续** | 保留准入资格；若新一轮超出 KV 预留，重新检查容量 |
| **暂停后恢复** | 保留期到期 → program 暂停并释放逻辑容量（物理 KV block 由引擎管理驱逐）；下一轮重新申请准入。colocated global queueing 下**优先尝试原副本**；达到等待上限的 program 获优先权；达到连续轮次上限的 program 让位一次给同优先级 peer |
| **完成** | 显式 end 信号在在途请求结束后清理状态；长期暂停且无 end 信号的记录也会被回收 |

### 3.6 KV-aware 负载均衡

**跨集群 KV 追踪**：

- **KV 事件订阅**：Router 通过 **ZeroMQ** 订阅 worker 的 store / evict / clear 事件，维护每个副本的近实时前缀索引。事件序号出现空洞时，使受影响索引失效并尝试 replay。
- **匹配规则**：用引擎的 block 与 hash 规则查询索引。匹配价值受两个因素调节：
  - **分层 KV 缓存**：设备驻留 block 可立即复用；host memory 或外部存储的 block 需按搬运成本**打折**。
  - **混合注意力**：full attention 要求连续前缀；sliding-window attention 检查恢复点紧邻的窗口；带对齐 checkpoint 的 linear attention 要求 checkpoint 处状态匹配；compressed sparse attention 要求对齐压缩比。**调度器取所有 cache group 都能恢复的最长前缀**——这是与 vLLM worker 规则严格对齐的细节，避免"以为命中实则不可恢复"。

**权衡前缀复用与实时负载**：

- **Colocated P/D**：首轮取"网关 in-flight 计数"与"worker 上报请求数"的**较大值**（降低上报延迟影响）。有前缀命中时：
  $$\text{score} = \big(\text{未缓存 token 数} + \text{剩余 prefill 工作}\big) \times \text{放置后预计请求数}$$
  取最小 score。无前缀命中时，先比活跃请求数，再用剩余 prefill 工作破平。
- **Disaggregated P/D**：首轮偏好**预计上下文 footprint 最小**的 D 副本（本地 KV 命中不增加新占用，且增量传输时可跳过）。每轮派发前评估"用 P 还是让 D 本地算缺失后缀"：
  - **Prefill Progress**：派发时估算每个请求的 prefill 工作量；P worker 通过 gRPC **流式上报剩余 token 数**，使调度器能扣减已完成工作，并在实际缓存命中少于预期时**上调**估算。每轮累加"在途剩余工作 + 排队工作 + 新请求需重算 token"，选总工作量最小的 P。
  - **Local prefill on D（Prefill Bypass）**：若 D 支持本地 prefill、处于空闲、且能复用缓存前缀，则在"未缓存比例小"或"候选 P 繁忙"时绕过 P。D 执行前会复查重算预算，放得下就本地算缺失后缀并解码，**同时省掉 P 排队与 KV 传输**；否则仍走 P。

### 3.7 Session Affinity

用 Program ID 查已有绑定：colocated 复用执行副本，disaggregated 复用 D 副本。**即使 prefill 放置每轮变化，同一个 D 仍能复用本地 KV**——这是 disaggregated 下"负载可重分布 + 缓存不丢失"的关键。

重要边界：**准入与亲和的生命周期不同**。暂停的 program 可保留绑定；恢复时先试原副本，原副本离开池则另选。**绑定不钉住 KV block**——复用仍取决于前缀匹配与 block 是否驻留。

---

## 4. 实验评估与 Benchmark 关键发现

### 4.1 实验设置

- **模型与引擎**：DeepSeek-V4.1-Flash-1017，vLLM 0.32.0 + **DSpark 投机解码**。H20-3e 启用 prefix caching，每 DP rank 最多 32 并发序列、每 batch 8,192 token；Ascend 910C 用 vLLM-Ascend 0.32.0 + **W4A8 量化**。
- **硬件**：两平台各 2 台服务器。H20-3e 每台 8 GPU × 140 GB；Ascend 910C 每台 16 die × 64 GB。
- **并行**：H20-3e 每节点 TP4 × DP2（colocated 两节点都做 P+D；disaggregated 一节点专 P、一节点专 D）；Ascend 910C 仅测 colocated，DP4 × TP4。
- **负载**：AgentX Full 回放，InferenceX AgentX Harness 1.0.14 按原始轮次顺序发流式 HTTP 请求，保留 subagent 依赖；trace 及其子任务全空闲时 gap 截断 300 s，全局空闲截断 10 s。单次回放、1 小时测量窗口、随机种子 42。
- **并发**：H20-3e 测 C8/C32/C64/C128；Ascend 910C 测 C16/C32/C64/C96。
- **基线**：vLLM-Router 0.1.15（HTTP + 一致性哈希）、Dynamo v1.7.0（gRPC + tokenizer cache + KV-aware routing + session affinity + ThunderAgent 准入）、SMG v1.15.0（gRPC + tokenizer cache + KV-aware routing + session affinity + 全局优先级准入单请求类）。
- **重要声明**：各系统在 worker 协议、tokenizer 缓存、调度策略上整体不同，**测量无法隔离单一特性的贡献**——这是阅读结论时必须记住的限定。

### 4.2 Colocated 结果

**吞吐**：两平台最大增益都出现在 C64。

- H20-3e C64：**1,788.05 tok/s**，+5.51% vs 0.1.15、+12.41% vs Dynamo、+1.50% vs SMG。C8 与 SMG 实质打平（356.88 vs 356.23，差 0.18%）。C128 与 0.1.15 打平（1,854.10 vs 1,851.55，+0.14%），但比 Dynamo 高 3.32%、比 SMG 高 3.45%；一小时内比 0.1.15 多完成 140 个请求，但每请求输出 token 少约 16 个。
- Ascend 910C C64：**994.85 tok/s**，+25.47% vs 0.1.15（792.93）、+5.87% vs Dynamo（939.67）、+19.91% vs SMG（829.68）。C32 与 SMG 差距仅 0.58%。
- **C96 全体退化**：四系统 TPOT 均值升至 C64 的 2.5–3.4 倍；E2E 增量中 **93%–94% 发生在首 token 之后**。vLLM-Router 的 TPOT 从 63.72 → 216.49 ms，完成请求数 5,300 → 3,442，平均响应 676 → 599 token，吞吐跌至 572.67 tok/s。这是典型的过载拐点。

**延迟**：

- H20-3e C128：E2E 均值 **69.47 s**，-1.71% / -6.02% / -3.80%（vs 0.1.15 / Dynamo / SMG）；P99 比 Dynamo 高 0.76 s。
- Ascend 910C C64：E2E 均值与 P99 分别低 **26.45%** 与 **33.39%**；E2E 从 52.09 → 38.31 s，**省下的 13.78 s 中有 12.71 s 来自首 token 之后的生成阶段**。E2E 比 Dynamo 低 12.43%、比 SMG 低 19.05%；P99 277.81 s vs Dynamo 315.47 s、SMG 325.13 s。
- **TTFT**：H20-3e 上 SMG 在 C8/C32/C64 最低（C32：1.03 vs 1.17 s）；C128 时 vLLM-Router 最低，**15.65 s，比 0.1.15 低 26.26%**。Ascend 910C 上 vLLM-Router 的 TTFT 在四档并发下比 0.1.15 低 **12.00%–33.35%**；C64 从 3.21 → 2.14 s（比 Dynamo 低 16.23%、比 SMG 低 26.04%）；C16 时 SMG 最低（914 ms vs 938 ms）。
- **TPOT**：C64 时 vLLM-Router 在两平台均为最低（Ascend 910C：63.72 ms，比 0.1.15 低 30.46%、比 Dynamo 低 14.89%、比 SMG 低 20.64%）。但 H20-3e C128 时 vLLM-Router 的 TPOT 最高（65.31 ms vs 0.1.15 的 57.86 ms）——**首 token 提前 5.58 s，剩余 token 多花 4.37 s，净省 1.21 s**。这是"用 TPOT 换 TTFT"的显式权衡。

### 4.3 匹配请求分析（Figure 13，C128，6,727 个匹配请求）

按 `source_trace_id` + `conversation_id` + `turn_index` 匹配，主 Agent 与各 subagent 的轮次分别计数、等权：

- **1,232 个首轮**：vLLM-Router 四项统计全部最低——均值 **14.54 s**、P50 9.58、P95 44.18、P99 65.00。对比 Dynamo 首轮均值 37.85 s，**差 23.31 s（61.6%）**。
- **5,495 个后续轮**：vLLM-Router 均值最低（**17.40 s**，0.1.15 为 22.03 s）且 P99 最低（85.10 s）；Dynamo P50 最低（6.19 s），SMG P95 最低（44.47 s）。
- **按间隔分组**（主 Agent 后续轮）：≤10 s 组 1,502 个请求，Dynamo 均值最低（15.56 vs vLLM-Router 17.72 s）；>60 s 组 228 个请求，vLLM-Router 最低（24.27 s）。原文明确提醒：两组请求不同，**不能据此隔离 gap 时长的影响**。
- **队列分解**：四副本平均运行序列数 107.03 → **118.73**；引擎队列均值 19.58 → **8.52 s**，网关准入另加 5.63 s，总排队估算 **14.14 s（约 -28%）**。
- **机制归因**：vLLM-Router 把 program 准入与放置分离，按并发、剩余 prefill 工作、潜在前缀复用对 eligible 副本排序；0.1.15 用一致性哈希。两者在 C128 的前缀命中率都接近 95%，但后续轮 TTFT 均值从 22.03 → 17.40 s。相对 SMG，vLLM-Router 的"一次准入覆盖多轮"使后续轮无需重新排队——**5,495 个匹配后续轮贡献了总 TTFT 差异的约 65%**。

### 4.4 Disaggregated 结果（H20-3e）

- **吞吐**：C128 达 **2,275.10 tok/s**，+2.28% vs 0.1.15、+9.63% vs Dynamo、+1.27% vs SMG。C64 时 SMG 最高（1,979.58 vs 1,954.79）。C8/C32 吞吐与 SMG 差距在 1% 内。
- **延迟**：C128 时 E2E 均值与 P99 均最低（**56.20 s / 266.56 s**），均值 -8.86% / -19.04% / -9.24%。但 C8/C32/C64 时 vLLM-Router 的 P99 E2E 高于全部三个基线；C64 时 SMG 的 E2E 均值最低（21.84 vs 22.36 s）。
- **TTFT**：四档并发下均值均最低；C128 为 **37.64 s**（0.1.15 41.30、Dynamo 51.90、SMG 44.17），P99 高于 Dynamo。
- **TPOT**：C8/C32/C64 时比 0.1.15 高 7.8%–9.6%；C128 反转（20.65 vs 21.73 ms），但 Dynamo/SMG 仍快约 1 ms/token——此时 TTFT 的收益覆盖了 TPOT 的代价。
- **P 侧均衡**：C128 时两配置 P 侧前缀命中率都接近 95%，但 **P 队列长度平均绝对差从 29.22 降到 9.33（-68.1%）**；比 Dynamo 小 40.8%（Dynamo 开 soft affinity 时 6,093 对相邻请求全部固定同一 P）。引擎队列：P 侧 29.27 → 14.88 s，D 侧 6.98 → 1.58 s；但网关新增等待估算 16.87 s（含 1.97 s 准入 + 14.90 s 等 D 接收 in-flight）。总排队估算 33.33 vs 36.25 s，客户端 TTFT 净降 3.66 s。7,252 个匹配请求的 E2E 均值短 6.88 s（56.095 vs 62.978 s）。
- **D 侧并发**：vLLM-Router 平均 43.80 运行序列（Dynamo 37.91、0.1.15 45.78）——原文明确指出**并发序列数本身不能预测更高吞吐**。
- **派发决策统计**：同一 D 槽位竞争时，按重算成本选择 5,262 次，按等待时间选择 1,593 次。

### 4.5 消融视角的间接证据

原文未做严格单特性消融（已声明），但可提取的贡献度线索：

1. **L1 分词缓存**：mock worker 实验隔离出前端耗时 58–70 ms → 3.2–3.5 ms，TTFT 中位降 46.8%–49.0%——**这是纯 CPU 侧收益，与推理时间无关**。
2. **Program 级准入（一次准入覆盖多轮）**：相对 SMG 的 TTFT 差异中约 **65%** 来自 5,495 个后续轮。
3. **准入与放置解耦**：相对 Dynamo 的最大 TTFT 改善出现在**首轮**（37.85 → 14.54 s，-61.6%）。
4. **Prefill Progress + 每轮重选 P**：P 队列长度差 -68.1%，是 disaggregated 下 TTFT 改善的主因。
5. **Progress-TTL**：无独立数字，但它是"保留期内免重新准入"能成立的前提。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **多轮 Agent / 工具调用型负载**：编码 Agent、深度研究 Agent、带 subagent 的任务编排——特征是长共享前缀（>128k token 重叠）、轮间间隔重尾（79.3% ≤ 10 s 但 12.3% 的长间隔占 89.2% 时间）。
- **高并发 + 长上下文**：C64–C128 区间收益最大；C8 低并发下与基线基本打平（甚至 SMG 的 TTFT 更低），说明**该机制的价值随并发升高而放大**。
- **P/D 分离部署**：收益尤其明显（E2E -19% vs Dynamo），因为"P 每轮重选 + D 保持亲和"的组合在分离架构下才能同时拿到负载均衡与缓存复用。
- **异构硬件**：Ascend 910C 上 +25.47% 吞吐说明机制不依赖 NVIDIA 特性（但需 W4A8 量化与 vLLM-Ascend 支持）。
- **RL 多轮 rollout**（原文展望）：少数长轨迹拖慢整个 batch，可用轨迹级进度 + 副本负载做调度。

### 5.2 潜在代价与局限性

1. **TPOT 可能变差**：H20-3e C128 colocated 下 TPOT 65.31 ms 为四系统最高（vs 0.1.15 的 57.86 ms）；disaggregated C8–C64 下 TPOT 高 7.8%–9.6%。这是"用生成阶段换首 token"的显式取舍，**对 TPOT 敏感的流式交互场景需谨慎**。
2. **P99 尾延迟不总是最优**：disaggregated C8/C32/C64 下 P99 E2E 高于全部基线；colocated C128 下 P99 比 Dynamo 高 0.76 s。均值改善不等于尾部改善。
3. **网关侧新增排队**：disaggregated 下网关等待估算 16.87 s（含 14.90 s 等 D 槽位），把引擎队列的收益部分转移到了网关。**总排队估算依赖各阶段计数器覆盖的请求集合略有不同，原文明确标注为 estimate**。
4. **依赖 worker 侧能力与补丁**：Prefill Progress 需 vLLM 含 #68044 且用 Rust gRPC frontend；Prefill Bypass 需 D 声明本地 prefill 支持并自行执行 KV 预算检查；实验配置还用了 per-request prefill progress 与 local KV budget check 的 worker 补丁（虽已合入 main）。
5. **KV 事件可靠性要求**：ZeroMQ 事件序号空洞会使索引失效并触发 replay；分层缓存需按搬运成本打折；混合注意力（sliding-window / linear / compressed sparse）要求严格对齐规则，**取所有 cache group 都能恢复的最长前缀**——实现复杂度高，且依赖与 worker 规则完全一致。
6. **超参数需校准**：`token_capacity_per_dp_rank` 需按引擎上报的每 rank KV 容量填（示例 131072）；`max_acting_ttl_seconds` 默认 10 s；Progress-TTL 依赖对数正态拟合，历史不足时直接 pause。原文展望中明确提到要做**在线调参**（用排队延迟、缓存复用、吞吐动态调整准入上限、保留期与放置权重）。
7. **过载拐点陡峭**：Ascend 910C C96 时四系统 TPOT 升至 2.5–3.4 倍，vLLM-Router 吞吐从 994.85 跌至 572.67 tok/s——调度优化不能消除容量上限，只能推迟拐点。
8. **实验严谨性限定**：单次回放、随机种子 42、1 小时窗口；各系统整体配置不同，**无法隔离单特性贡献**；原文自己也把 C8 的 0.18% 差距、C128 的 0.14% 差距视为"practical ties"。

### 5.3 给推理 Infra 工程师的启发

1. **调度粒度是新的性能杠杆**。当单请求级优化（FlashAttention、量化、投机解码）接近边际收益递减时，把调度对象从 Request 提升到 Program/Trajectory，能解锁跨轮复用与负载均衡的联合优化空间。**先问"我的调度器看得见未来几轮吗"**。
2. **准入与放置解耦**是通用范式：准入管"逻辑容量与公平性"，放置管"每轮实时负载与缓存亲和"。二者生命周期不同（准入可跨轮，放置可每轮变），强行耦合（如 Dynamo 的 ThunderAgent 偏好被 KV selector 尊重）会牺牲首轮 TTFT。
3. **把收益与代价折算到同一单位（时间）**。Progress-TTL 的 `P(到达) × T_recompute − T_retention` 与 colocated 的 `(未缓存 token + 剩余 prefill) × 放置后请求数` 都是"统一度量"的范例——比多目标加权打分更可解释、更易调参。
4. **别忽略 CPU 侧**。L1 分词缓存把前端从 58–70 ms 压到 3.2–3.5 ms、TTFT 降近一半，说明在 GPU 优化到极致后，**tokenizer 与 chat template 渲染是下一个瓶颈**。用 Rust crate 本地化 + 前缀级缓存是低成本高回报的改造。
5. **缓存索引要"打折"与"对齐"**。分层 KV 按搬运成本打折、混合注意力按各 cache group 可恢复性取交集——**"以为命中"比"未命中"更危险**，因为它会导致错误的放置决策。
6. **保留期是资源承诺，不是免费午餐**。等待工具的 program 仍占 active-program 名额；用平均保留时间度量这个机会成本，并用对数正态拟合自适应，比固定 TTL 更稳健。
7. **区分"缓存命中率"与"有效复用率"**。C128 下两配置命中率都 ~95%，但队列时间差 2.3 倍——**命中率是必要非充分指标**，真正要看的是"命中后是否还要排队"以及"缺失 KV 的传输/重算成本"。
8. **为过载设计降级路径**。C96 的陡峭退化提示：调度器应有明确的过载信号（TPOT 突增、完成请求数下降）与降级策略（缩短 TTL、收紧准入、优先短请求），而不是让系统自由落体。

---

**一句话收尾**：这篇博客的价值不在于某个单点技巧，而在于它示范了**如何把"多轮 Agent 推理"这个新负载形态，翻译成一套可计算、可调参、可落地的调度语言**——Program 生命周期、KV 事件索引、时间成本模型、Progress-TTL 四者咬合，才让"95% 缓存命中却仍排队 19.58 秒"这个反直觉现象被真正消解。对推理 Infra 工程师而言，最值得带走的不是配置参数，而是这套**"把未来需求显式建模进当前决策"**的方法论：当负载从"独立请求流"变成"有状态、间歇性、长共享前缀的程序流"时，调度器的视野必须从"这一秒的队列"扩展到"这个任务接下来几十轮的到达分布与缓存驻留"。这也是 vLLM-Router 把调度对象命名为 **Program** 而非 Session 的深意——它调度的不是一个连接，而是一段有进度、有依赖、有生命周期的工作。

---

### 附：落地检查清单（可直接对照部署）

| 检查项 | 要求 / 建议值 | 依据 |
|---|---|---|
| 每轮携带同一 `Program ID` | `vllm_xargs.agentic_context.program_id`（如 `task-1:agent-1`） | 跨轮关联准入状态与亲和绑定 |
| 启用 prefix caching + KV events | gRPC worker 必须开启 | KV-aware 路由与索引的前提 |
| `token_capacity_per_dp_rank` | 填引擎上报的每 rank KV 容量（示例 131072） | 容量估算与 headroom 检查 |
| `metrics_base_urls` | 每个 worker 映射到其 HTTP metrics 端点 | 实时负载与 KV 使用量上报 |
| `global_queue` | colocated 建议 `true` | 新/恢复 program 共享队列，负载变化时可重选放置 |
| `binding_strategy` | `kv_aware` | 首轮按容量+负载分散，后续轮按复用+剩余工作排序 |
| `max_acting_ttl_seconds` | 默认 10 s，按工具调用分布校准 | Progress-TTL 上限 |
| disaggregated 额外项 | 静态 gRPC worker + NIXL pull；P/D 均 `--policy kv_aware`；关闭 batch-gain 准入；可选 `--enable-prefill-progress`（P 侧，需含 #68044 的 vLLM build + Rust gRPC frontend）；D 侧声明本地 prefill 支持并自执行 KV 预算 | Prefill Progress 与 Prefill Bypass |
| 过载监控 | 盯 TPOT 突增、完成请求数下降、P99 E2E | C96 拐点经验 |

---

**（报告完）**

---

### 精读 2：vLLM Ascend 插件架构演进：从厂商分支到原生插件
- **英文原标题**: From Vendor Forks to Native Plugins: Inside vLLM Ascend's Plugin Architecture and Evolution Dec 28, 2026 · 17 min read Two years after vLLM's hardware plugin RFC, here is how vLLM Ascend evolved across multi-process hooks, CustomOp and PluggableLayer dispatch, customized KV cache...
- **来源 / 类型**: vLLM Official Blog (blog) | **细分方向**: 异构硬件与端侧推理
- **综合评分**: 7.76 (AI 价值分: 8.2 / 热度分: 6.5)
- **原文链接**: https://blog.vllm.ai/blog/2026-12-28-vllm-ascend-hardware-plugin

# 深度阅读报告：vLLM Ascend 插件架构演进——从厂商分支到原生插件

> **原文**：*From Vendor Forks to Native Plugins: Inside vLLM Ascend's Plugin Architecture and Evolution*（vLLM Official Blog, 2026-12-28）
> **定位**：这不是一篇“跑分型”论文，而是一篇**异构硬件后端如何在不 fork 上游的前提下深度接入推理引擎**的架构工程总结。它的价值在于把“插件钩子应该放在哪一层”这个抽象问题，拆成了可复用的六层扩展点契约。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**核心问题**：昇腾（Ascend）NPU 要在 vLLM 上跑出原生性能，历史上只有两条路——要么维护一个长期落后上游数月的厂商 fork（`vllm-ascend` 早期形态），要么在 `vllm` 核心代码里塞满 `if is_npu` 分支。前者带来巨大的 rebase 债务，后者污染上游。同时，前沿模型（DeepSeek-V4/V4.1-Flash、GLM-5.3-Flash、Qwen4、Kimi K3.1、MiniMax-M3 及 MTP/DSpark/DFlash 投机解码器）需要 **Day-0** 支持，而上游不可能为每个新模型边界都预留钩子。

**核心创新手段**：把“替换整个子系统”（Worker / AttentionBackend）的粗粒度插件，下沉为**六层细粒度扩展点**，并配合一套**受治理的临时补丁生命周期**：

1. `vllm.platform_plugins` / `vllm.general_plugins` 双 entry_points 组，解决 V1 引擎多进程（API Server / EngineCore / Worker 分进程）下的设备上下文泄漏问题；
2. `@CustomOp.register_oot`：**构造期**类替换（而非仅覆盖 `forward`），支持 `__init__` 额外 buffer 与权重加载后重排；
3. `PluggableLayer`：跨子模块的**复合层融合**，保住未被切分的张量；
4. Triton Dispatcher：基于**对象 identity** 的跨模块内核重绑定；
5. `@register_kv_cache_dtype` + 异构 `KVCacheSpec` + `KVCacheConfigBuilder`：可插拔 KV Cache dtype / 布局 / 分组放置；
6. `BreakableACLGraphWrapper` / `UpdatableGraph`：**免编译**静态图捕获与原地参数刷新。

**硬核收益**（原文给出的可验证数字/事实）：
- 单一 `REGISTERED_ASCEND_OPS` 表覆盖 **30+ 核心算子与 PluggableLayer 复合块**，一次 `AscendMMEncoderAttention` 注册即服务 **Qwen2.5-VL、InternViT、FunASR 等数十个视觉/音频模型文件**，并**删除**了原先覆盖整个 `VisionAttention.forward` 的 `patch_qwen2_5_vl.py` 猴子补丁；
- 支持 **64-NPU Wide-EP** 部署（Atlas 950 SuperPoD 上跑 DeepSeek-V4.1-Flash）；
- 覆盖 **310P（无 Triton）、Atlas A2/A3、A5** 四代硬件于**同一代码库**；
- 量化格式覆盖 **W8A8 / W4A8 / W4A4**，KV dtype 覆盖 **fp8 / int8 / mxfp8 / mxfp4 / hif8**；
- 工程治理侧：上游 PR 上跑**静态 AST 签名 diff 分析**（不编译 C++、不跑 NPU 推理），CI 采用 **main2main 双基线**（pinned release + verified main commit）。

**一句话洞察**：*插件设计的胜负手不在“能不能替换”，而在“钩子放在哪一层”——原文的判据是：**在所有硬件融合所需输入仍然同时可得的、最窄的边界上拦截**。*

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 为什么“替换 Worker / AttentionBackend”不够

2025 年的粗粒度插件（整块替换 `Worker` 或 `AttentionBackend`）确实让 `vllm-ascend` 走出了 tree，但生产优化立刻暴露缺口：**前沿模型的 Day-0 支持需要独立 out-of-tree 模型定义，而为了加速一个通用算子去复制上游模型文件或 fork runner，维护债又回来了**。这是一个典型的“粒度错配”：

- 粒度太粗（fork runner）→ 上游每次重构 runner 控制流，你都要手工移植；
- 粒度太细（只覆盖 `forward`）→ 拿不到 `__init__` 阶段的 buffer 分配与权重加载后的重排时机。

### 2.2 昇腾硬件带来的四类物理约束

原文虽未用“memory-bound / compute-bound”措辞，但机制描述指向明确的硬件瓶颈：

1. **Cube 引擎的布局约束**：昇腾 Cube 单元要求权重为 **FRACTAL_NZ** 分形布局（KV Cache 侧对应 `PA_NZ`）。这意味着量化 Linear / MoE 层必须在**权重加载之后**做一次 repack，且 repack 结果要绑定到 `csrc/ torch.ops._C_ascend`（aclnn）内核。标准 vLLM 的 `CustomOp` 只允许覆盖 `forward`，**没有 post-load hook**，这是硬阻塞。
2. **算子融合窗口被上游切碎**：DeepSeek MLA 中，昇腾有融合内核 `npu_kv_rmsnorm_rope_cache`，一次 launch 完成“对压缩 latent KV（`kv_c`）做 RMSNorm + 对位置 key 切片（`k_pe`）做 RoPE + 写入分槽 KV Cache”。但上游默认 MLA wrapper 在调用内层 attention backend 之前，**已经把 KV 投影张量切分、归一化、旋转完毕**——融合窗口在到达插件之前就消失了。这是“单算子边界太窄”的典型。
3. **KV Cache 的异构性**：GPU 默认假设每层 K/V 张量同构，或 Cutlass fp8 用裸 `uint8` 存储。昇腾 CANN attention / sparse-attention 内核要求：硬件特定 payload dtype、Cube 对齐的 `PA_NZ` 块格式、**与数据同址的量化 scale**、以及跨 MLA / SFA(DSA/QSA) / 混合线性注意力 / 投机 drafter 的**多组件 page 拓扑**。核心 allocator 无法表达这些。
4. **非 `nn.Module` 路径的逃逸**：采样（`gumbel_sample`）与结构化输出语法掩码（`apply_grammar_bitmask`）直接从 worker loop 调 Triton kernel。Python 的 `from module import func` 在每个导入文件里绑定**局部引用**，替换 `gumbel_sample` 曾需 patch **5 个上游模块**，且上游新增第 6 处 import 会**静默绕过** NPU 实现——这是最阴险的一类回归。

### 2.3 多进程与导入期副作用

V1 引擎中 API Server、EngineCore scheduler、per-device worker 分属不同进程。若 `register()` 在 API Server 进程里就急切创建 NPU 上下文，会污染进程状态；而 `@current_platform.inference_mode()` 这类装饰器在 **import 时**求值，要求平台解析必须延迟。这是“插件发现”本身成为系统瓶颈的一个反直觉点。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 平台与多进程运行时层：双 entry_points 组

```python
entry_points = {
  "vllm.platform_plugins": ["ascend = vllm_ascend:register"],
  "vllm.general_plugins": [
    "ascend_kv_connector = vllm_ascend:register_connector",
    "ascend_model_loader = vllm_ascend:register_model_loader",
    "ascend_service_profiling = vllm_ascend:register_service_profiling",
    "ascend_model = vllm_ascend:register_model",
  ],
}
def register():
    return "vllm_ascend.platform.NPUPlatform"   # 只返回类路径，不建 NPU 上下文
```

**设计要点**：
- `vllm.platform_plugins` 是**惰性平台发现**——只返回类路径字符串，vLLM 把平台解析推迟到首次真实访问，并在隔离子进程测试中校验“导入纯净性”（import purity）。
- `vllm.general_plugins` 在**每个** spawn 出的 EngineCore / worker 子进程执行前自动调用，注册 KVConnector、权重传输引擎、高吞吐 checkpoint loader（`bigtensorloader` / `netloader` / `rfork`）、服务级 profiling 钩子，以及**惰性**的 out-of-tree `ModelRegistry` 条目。

`NPUPlatform` 激活后接管配置解析：
- `pre_register_and_update()`：在参数解析完成前动态注入昇腾量化后端（`--quantization ascend`，走 ModelSlim）与自定义 KV dtype handler；
- `check_and_update_config()`：把 `--additional-config` 校验为结构化 `AscendConfig`，并绑定 worker、KV cache config builder、scheduler（`--scheduler-cls`）与静态图模式；
- **`HardwareProfile` / `HardwareCapability`**：用能力查询取代散落的芯片名判断，使 310P（无 Triton）、A2/A3、A5 共用一套代码。这是“可维护性”的关键抽象——例如 `supports(COMPATIBILITY_OP_IMPLEMENTATIONS)` 决定是否覆盖为 310P 兼容子类。
- 并行与分离式服务：HCCL 设备通信器支持 TP/DP/PP/EP（含 64-NPU Wide-EP），PCP/DCP 支持长上下文；KVConnector 对接 Mooncake 与 HIXL 支撑跨节点 PD 分离。

### 3.2 模型与算子层：三种粒度的拦截

**（a）算子替换：`@CustomOp.register_oot`（构造期替换）**

关键差异在于**时机**：不是覆盖 `forward`，而是在**构造时**把类换成昇腾子类。这样 `__init__` 里的额外 buffer（RoPE 需要）与 post-load 权重 repack（量化 Linear / MoE 需要 FRACTAL_NZ）都能落地。

```python
REGISTERED_ASCEND_OPS = {
  "RMSNorm": AscendRMSNorm,
  "RotaryEmbedding": AscendRotaryEmbedding,
  "QKVParallelLinear": AscendQKVParallelLinear,
  "MMEncoderAttention": AscendMMEncoderAttention,
  "MultiHeadLatentAttentionWrapper": AscendMultiHeadLatentAttention,
  "MoERunner": AscendMoERunner,
  # ... 30+ 单算子与 PluggableLayer 复合块
}
if get_current_hardware_profile().supports(HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS):
    REGISTERED_ASCEND_OPS.update({"RMSNorm": AscendRMSNorm310, ...})
for name, op_cls in REGISTERED_ASCEND_OPS.items():
    CustomOp.register_oot(_decorated_op_cls=op_cls, name=name)
```

**收益量化**：`MMEncoderAttention` 被 Qwen2.5-VL、InternViT、FunASR 等数十个视觉/音频模型文件共用，**一次注册**即全部获得 NPU 实现；原先 `patch_qwen2_5_vl.py` 覆盖整个 `VisionAttention.forward` 的补丁被**删除**。

**（b）复合层融合：`PluggableLayer`**

当单算子边界太窄时，用 `PluggableLayer` 替换**拥有共享权重与状态的复合模块**，把**未被切分的张量**直接喂给融合内核。典型：`MultiHeadLatentAttentionWrapper`（DeepSeek / Kimi MLA）→ 一次 launch 完成 `npu_kv_rmsnorm_rope_cache`；`MoERunner` / `RoutedExperts`；混合线性注意力 `GatedDeltaNetAttention`。

**（c）非模块内核：Triton Dispatcher**

`NPUPlatform.register_triton_kernel_overrides` 通过**对象 identity 匹配**，在已加载模块与 JIT warmup cache 中重绑定所有引用，从**一张声明式表**完成替换，并支持**原地 launch 参数覆盖**（如 `BLOCK_SIZE` 调优）。这直接消灭了“5 处 patch + 第 6 处静默逃逸”的脆弱性。

| 扩展钩子 | 拦截范围 | 代表负载 |
|---|---|---|
| `get_attn_backend_cls` / `get_moe_backends` | attention backend 选择、MoE backend 注册 | CANN FlashAttention、PagedAttention、paged MLA、Ascend MoE |
| `CustomOp.register_oot` | 构造期类替换、状态初始化、FRACTAL_NZ 权重重排 | RoPE、RMSNorm、量化 Linear、MMEncoderAttention |
| `PluggableLayer` | 跨子模块多算子融合，保留未切分张量 | DeepSeek/Kimi MLA wrapper、MoERunner、GatedDeltaNetAttention |
| Triton Dispatcher | 基于 identity 的覆盖 / launch 调优 | `gumbel_sample`、`apply_grammar_bitmask` |

### 3.3 定制 KV Cache：三个上游接缝

**（1）可插拔 dtype handler（`@register_kv_cache_dtype`）**
在平台预注册阶段，`kv_cache_dtype_handlers.py` 为 `fp8 / int8 / mxfp8 / mxfp4 / hif8` 注册昇腾 handler。**重新注册 `"fp8"`** 是关键技巧：把存储映射为原生 `torch.float8_e4m3fn` 而非 `torch.uint8`，并返回 `KVQuantMode.CUSTOM`，让昇腾 backend 自行管理量化 payload 与 scale 内核，同时 `--kv-cache-dtype` 的 CLI 校验**原生可用**——即“不破坏标准 vLLM 体验”。

**（2）异构 `KVCacheSpec` 与物理视图**
- `AscendMLAAttentionSpec`：区分 **component-major（`[NoPE][RoPE]`）** 与 **token-interleaved** 两种 MLA page 排布，记录内嵌 scale 维度与 block-stride 寻址；
- `AscendSFAIndexerCacheSpec`：建模 **TP 复制的稀疏 indexer key/scale cache**——与 MLA 共享逻辑 block ID，但拥有**独立物理区域**；
- `AscendPackedAttentionSpec`：把多张量 K、V 与 fp32 scale **打包进单个 kernel page**（如 MiniMax-M3 INT8）。
运行时，attention backend 在统一 backing allocation 上暴露**带 stride 的张量视图**，或启用 `enable_kv_nz` 的 `PA_NZ` 分形布局供 Cube 引擎读取。

**（3）分组与放置（`AscendKVCacheConfigBuilder`）**
跨 worker 的 block 预算仍留在 `vllm.v1.core.kv_cache_planning`，分组与物理张量放置委托给 `NPUPlatform.get_kv_cache_config_builder_cls()`。它把异构层划分为**协同的 `KVCacheGroup`**：
- 配对 MLA 与 SFA indexer 组；
- 把 DCP 分片的长上下文 page 与**复制的** sliding-window / Mamba-GDN 递归状态池**同址放置**；
- 当 page size 匹配时，把 DSpark draft window **别名（alias）**到 target backing page；
- 为分层稀疏注意力（HiSparse）与逐层 AscendStore offload 计算 host 常驻内存池大小。

**为什么这很重要**：page 几何、TP/DCP 分片规则、host/device 驻留全部被**编码进 cache plan**，于是 KVConnector（Mooncake / HIXL / AscendStore）可以直接从 `KVCacheConfig` 元数据规划逐层 TP 切片、component-major 原始 page 拉取、稀疏/逐层 offload，**无需在 scheduler 里硬编码模型形状**。

### 3.4 静态图层：免编译 ACLGraph 重放

- **`BreakableACLGraphWrapper`**：继承上游 `BreakableCUDAGraphWrapper`，在 `ModelAclGraphManager` 内于**运行时动态切分并捕获**静态 NPU 执行段，段间以 eager callback 衔接——**避免模型编译启动延迟与 trace 脆弱性**，并可对捕获段跑 CANN `super_kernel_optimize()`。DeepSeek-V4、DeepSeek-V4.1-Flash、GLM-5.3-Flash **默认**走此路径。
- **`ACLGraphWrapper` + `UpdatableGraph`**：接入 `NPUPlatform.get_static_graph_wrapper_cls()`，用 `torch.npu.NPUGraph` 捕获重放；`UpdatableGraph` 通过 `torch.npu.graph_task_update_begin/end` 在**专用 update stream** 上**原地刷新全图 attention 任务参数**，无需重新捕获。
- **动态异步 EPLB**：复用上游 `EPLBController` 控制面，插入 HIXL **单边（one-sided）**专家传输与**原地路由表更新**，实现**零 host 同步停顿**。

### 3.5 与上游锁步：双轨 Day-0 与 CI 护栏

**双轨 bring-up**：
1. *快速 out-of-tree 孵化*：`ModelRegistry.register_model`（`ascend_model`）注册惰性架构覆盖，过渡性 runtime shim 隔离在 `vllm_ascend/patch/`，并附**上游 PR 计划**；
2. *契约上收*：模式稳定后与 `#sig-extensible-hardware` 合作把干净契约上游化并**退役本地 shim**。`register_oot`、`PluggableLayer`、`register_kv_cache_dtype`、`KVCacheConfigBuilder` 均属此类；Triton Dispatcher 同时服务昇腾采样内核与 `apply_grammar_bitmask` 的 CPU launch 参数调优。**vLLM Plugin Interface 的三位 committer 中有两位同时是 vLLM Ascend committer**——这是接口共设计的组织保障。

**CI 护栏**：
- *上游 PR 静态接口分析*：`tests/e2e/vllm_interface` 中的兼容性分析器做**快速 AST 签名与 override diff**，不编译 C++、不跑 NPU 推理，在 code review 阶段就暴露接口破坏；
- *main2main 双基线 CI*：同时跑 pinned release 与 verified upstream main。原文给的实证案例很有说服力——当 vLLM 把新请求 KV block ID 打包进 `int32` 数组时，调用方仍可通过兼容 property 读 `block_ids`，但**构造请求的昇腾 scheduler 必须适配新的存储格式**，单基线 CI 抓不到这类问题。

**下一步：Model Runner V2 的“数据就绪契约”**
MRV2 是 `vllm-ascend` 定制最重的部分。原文要摆脱二选一：脆弱的**位置式回调**（上游重排内部步骤即漂移）vs **完全独立 runner fork**（手工移植特性）。方向是把契约定义在**数据就绪与同步时机**上：投机解码（MTP / DSpark）中 NPU 可能拒绝 draft token，只需**乐观序列长度上界**的 host 代码可立即在 CPU 继续、不阻塞流水线；而需要**拒绝后精确长度**的消费者，则在 NPU 同步完成后按更新后的 batch 顺序读取。把这些**值不变量与时序不变量**写进共享单测，上游即可自由演进 runner 控制流。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

需要坦白：**本文是架构演进博客，不含端到端吞吐/TTFT/TPOT 对比表**，也没有传统意义上的 ablation study。可提取的“硬数字与可验证事实”如下：

| 维度 | 具体内容 |
|---|---|
| 硬件平台 | 310P（Triton-free）、Atlas A2、Atlas A3、A5；Atlas 950 SuperPoD（64-NPU Wide-EP） |
| 模型规模/家族 | Qwen3.6-35B-A3B（示例命令，TP=4 + EP，`--max-model-len 32768`）；DeepSeek-V4 / V4.1-Flash、GLM-5.3-Flash、Qwen4、Kimi K3.1、MiniMax-M3；投机 drafter：MTP / DSpark / DFlash；多模态：Qwen2.5-VL、InternViT、FunASR |
| 量化覆盖 | 权重 W8A8 / W4A8 / W4A4（FRACTAL_NZ）；KV dtype：fp8 / int8 / mxfp8 / mxfp4（QSA 用双值打包 uint8 E2M1）/ hif8 |
| 算子注册规模 | `REGISTERED_ASCEND_OPS` 覆盖 **30+** 单算子与 PluggableLayer 复合块 |
| 复用收益 | 一次 `AscendMMEncoderAttention` 注册服务**数十个**视觉/音频模型文件；删除 `patch_qwen2_5_vl.py` 整函数级补丁 |
| 版本锚点 | 镜像 `quay.io/ascend/vllm-ascend:v0.30.0.post2`；实现细节基于 `cf929ec` + 上游 `a29e776` |
| 治理指标 | 上游 PR 静态 AST 分析（零编译、零 NPU 推理）；main2main 双基线 CI；Plugin Interface 3 位 committer 中 2 位来自 Ascend |

**“消融式”的因果归因**（原文隐含的贡献排序）：
1. **`@CustomOp.register_oot` 的构造期替换**贡献最大——它同时解锁了 `__init__` buffer 与 post-load FRACTAL_NZ repack，是量化 Linear/MoE 能跑 Cube 内核的前提；
2. **`PluggableLayer`** 是 MLA 融合内核（`npu_kv_rmsnorm_rope_cache`）从“不可用”到“可用”的唯一路径，属于**能力型**而非**加速型**贡献；
3. **Triton Dispatcher** 的贡献是**消除静默回归**（从 5 处 patch 到 1 张表），属于可靠性收益；
4. **`KVCacheConfigBuilder`** 的贡献是**解耦**——让 KVConnector 无需硬编码模型形状，直接决定 PD 分离与 offload 的可扩展性。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **异构加速器厂商 / 自研芯片团队**：需要在不 fork 上游的前提下交付 Day-0 模型支持与原生内核性能。本文的六层钩子清单可直接当作**接入 checklist**。
- **多代硬件共存的长期维护团队**：`HardwareProfile` / `HardwareCapability` 的能力查询模式，是把“芯片名 if-else”重构为可演进抽象的范本（310P 无 Triton 的兼容子类覆盖是很好的示范）。
- **需要 PD 分离 / 分层 KV offload / 稀疏注意力的长上下文服务**：`KVCacheSpec` + `KVCacheConfigBuilder` 的“把几何与驻留编码进 plan”思路，对任何非均匀 KV 布局（MLA、混合线性注意力、投机 draft window 别名）都适用。
- **高频上游 rebase 的插件仓库**：静态 AST 接口分析 + main2main 双基线 CI 是低成本高回报的工程实践。

### 5.2 潜在代价与局限性

1. **临时补丁的治理成本是真实的**：`vllm_ascend/patch/` 按加载时机分组（platform patch 可包 EngineCore 启动并替换默认 scheduler；worker patch 在 worker 初始化时加载），要求作者**文档化 target / rationale / retirement plan**、在 issue 中跟踪移除、关联上游 PR。这套流程本身需要人力，且“退役”依赖上游 hook 落地节奏——**Day-0 速度与上游收敛之间存在结构性张力**。
2. **`register_oot` 是构造期全局替换，语义侵入性强**：一旦某算子被替换，所有模型共享该实现，调试时“为什么这个模型行为不同”的定位成本上升；`REGISTERED_ASCEND_OPS` 的 30+ 条目也意味着**升级上游算子签名时需同步维护一张大表**。
3. **Triton Dispatcher 依赖 identity 匹配**：若上游把 kernel 包一层 wrapper、或做 JIT 缓存键变更，identity 匹配可能失效——虽然比 `from x import f` 稳健得多，但仍非零风险。
4. **静态图仍是“可断图”而非全图**：`BreakableACLGraphWrapper` 在 eager callback 处切段，意味着**段间仍有 host 侧开销**；`UpdatableGraph` 的原地刷新只覆盖 attention 任务参数，其他动态量仍需重捕获或走 eager。
5. **MRV2 数据就绪契约尚未定型**：原文明确说“仍在探索如何表达每块数据何时就绪”，这是当前架构的**开放边界**——位置式回调的漂移问题在 MRV2 完全落地前依然存在。
6. **硬件前提假设**：依赖 CANN / aclnn 内核、HCCL 通信、`torch.npu.NPUGraph`、`super_kernel_optimize()` 等昇腾专有能力；`PA_NZ`、`FRACTAL_NZ`、mxfp4 双值打包等布局是硬件绑定的，**不可跨后端复用**。

### 5.3 给推理 Infra 工程师的启发

1. **“最窄边界”原则**：拦截点应选在**所有硬件融合所需输入仍同时可得的最窄边界**。MLA 的例子说明：一旦上游把张量切分/归一化/旋转做完，融合窗口就永久关闭——**钩子位置是架构决策，不是实现细节**。
2. **区分“构造期”与“执行期”扩展点**：只覆盖 `forward` 的插件体系无法支撑需要额外 buffer 与权重后处理的硬件。设计插件 API 时，**构造期 hook 与 post-load hook 应是一等公民**。
3. **用能力查询替代硬件枚举**：`HardwareCapability` 让“310P 无 Triton”这类差异变成一次 `supports()` 判断，而非散落的条件分支——这是多代硬件长期共存的可维护性根基。
4. **把“临时”制度化**：允许 monkey-patch，但强制**加载时机分组 + 退役计划 + 上游 PR 关联**。这比“禁止 patch”（导致交付延迟）和“放任 patch”（导致技术债爆炸）都更现实。
5. **CI 要测“两个基线”**：只测 pinned release 会漏掉上游 main 的存储格式/控制流变更（`int32` block ID 案例）；只测 main 会引入噪声。**双基线 + 静态 AST diff** 是插件仓库的最优成本结构。
6. **把不变量写进共享单测，而非写进回调顺序**：MRV2 的“数据就绪契约”思路——用**值不变量 + 同步时序不变量**替代位置式回调——是任何深度定制 runner 的后端都应借鉴的长期解。
7. **KV Cache 的“计划与执行分离”**：把 page 几何、分片规则、host/device 驻留编码进 `KVCacheConfig`，让 connector 从元数据推导行为，**避免在 scheduler 里硬编码模型形状**——这对任何需要 PD 分离或分层 offload 的系统都是可迁移的设计。

---

**结语**：这篇文章的真正贡献不是某个内核加速比，而是给出了一份**“异构后端如何与快速演进的上游引擎共生”的完整工程方法论**：六层钩子契约 + 受治理的补丁生命周期 + 双基线 CI + 数据就绪契约的下一步。对推理 Infra 工程师而言，它最值得抄的不是代码，而是**钩子放置的判据**与**临时补丁的退役纪律**。

---

### 精读 3：2KB Token：直接注意力于共享跨层 KV Cache
- **英文原标题**: The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache
- **来源 / 类型**: arXiv (paper) | **细分方向**: KV Cache 与长上下文优化
- **综合评分**: 7.72 (AI 价值分: 9.2 / 热度分: 3.5)
- **原文链接**: https://arxiv.org/abs/2612.40502

# 《The 2KB Token》深度阅读与详细讲解报告

> **论文**：The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache（arXiv:2612.40502，Lucian Bicsi）
> **一句话定位**：把每个 token 在全部层上的 K/V 压成一个 **2KB 的 int4 共享码**，并让注意力**直接在码空间里算**（永不还原 bf16），从而在精度近乎无损的前提下把长上下文解码容量放大 **56–84×**、解码速度反超 FlashDecoding bf16。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**核心问题**：长上下文推理的真正瓶颈是 **KV Cache 的 HBM 容量与带宽**，而不是算力。以 Qwen3-4B（36 层）为例，一个 token 的 bf16 K/V 占 **147 KB**（Llama-3.1-8B 为 131 KB，Qwen3-32B 为 262 KB）；一条 32k 序列就要 4.7 GB。24GB 的 L4 在 Qwen3-4B 上并发到 **B=4** 就 OOM（Llama-3.1-8B 只能 B=2），96GiB 的 RTX PRO 6000 在 Qwen3-32B 上只能跑 **5 条** 32k 序列。即便装得下，每生成一个 token 都要把数 GB 的 KV 从 HBM 流一遍，算力大量空转。

**核心创新（三件套）**：
1. **跨层共享 2KB int4 码**：所有层的 K/V 归一化到统一度量后，编码进同一个 $r=4096$ 维、16 级奇整数网格 $\mathcal{Q}_{16}$ 的 int4 向量（2 字节打包 2 个坐标 → 2048 B/token），相对 bf16 原始压缩 **64–128×**。
2. **码空间直接注意力（零物化）**：利用解码线性性，把 key 解码器折进 query、把 value 解码器折进输出，注意力**从不把 K/V 还原成 bf16**——这是 MLA 的"事后、跨层、int4 泛化"，可套在任意预训练 GQA 模型上且**权重全冻结**。
3. **全局 + 环形扇区分片（Global + Cyclic Sector Sharding）**：每层只读写 2KB 码中的 $r_{\text{layer}}=1536$ 个坐标（$g=256$ 全局 + $b=1280$ 环形局部），把每层逻辑读量降到 **1.5 KB/token（比 bf16 低 2.67×）**，同时把 codec 矩阵缩小 2.67×。

**硬核收益**：
- **精度**：Qwen3-4B 在 8 任务 LongBench 保留 **99.30%** bf16，32k RULER **97.1%**；叠加 50% SnapKV 到 **1KB/token（144×）** 仍有 **99.37%**；Llama-3.1-8B **98.83%** 且 32k RULER 全 needle 任务 **100%**；64 层 Qwen3-32B 在同样 2KB 预算下 LongBench **100.59%**（49.62 vs 49.33）、32k RULER 四任务全 **100.0%**。
- **速度**：L4 上 32k 解码端到端比 FlashDecoding bf16 快 **1.06–1.32×**（Qwen3-0.6B 达 1.44×），注意力内核比"逐层重建 K/V"快 **7.9–9.0×**；Blackwell 上 B=4 即反超 bf16，峰值吞吐 **2.10–2.87×**。
- **容量**：L4 上 Qwen3-4B 支持 **169 条** 32k 并发（5.41M tokens，峰值吞吐 2.96×），Llama-3.1-8B **79 条**（7.84×）；96GiB Blackwell 上 Qwen3-4B **1064 条**（34.05M tokens，583.0 tok/s，56× batch），Qwen3-32B **336 条**（10.75M tokens，160.3 tok/s，84× batch，2.87× 峰值吞吐）。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

**物理瓶颈是 Memory-bound**。Decode 阶段每步只算一个 token 的注意力，算术强度极低，性能完全由"每步从 HBM 读多少 KV 字节"决定。bf16 下每层每 token 读 $2H_{kv}d \times 2 = 4096$ B（Qwen3 的 $H_{kv}=8, d=128$），36 层就是 147 KB/token——这就是为什么 batch 一大就撞带宽墙。

**现有三条路线各有硬伤**：

- **逐层量化（KIVI、KVQuant）**：每层独立压到 ~2 bit/value，算上 group scale 实际只有 **5–8×**。它完全没碰"跨层冗余"这块最大的肥肉——相邻层的 KV 高度相关，逐层压等于把同一份信息重复存了 36 遍。
- **Token 驱逐（StreamingLLM、H2O、SnapKV）**：靠丢 token 凑预算，但后续 query 一旦需要被丢的上下文就崩。它和"压缩保留 token"是正交的（本文正是靠正交性叠加到 1KB）。
- **已有跨层压缩（KVTC、PiedPiperKV）**：压缩率能到 20–45×，但**解码变慢**。KVTC 是"仅存储"——必须先把熵编码的 cache 解回 bf16 才能做注意力；PiedPiperKV 逐层在线重建 K/V，解码比 bf16 **慢 1.6–2.3×**。根因是：**压缩省了 HBM 容量，却没省 HBM 读带宽，甚至因为解压计算/中间物化而更慢**。

**本文要回答的尖锐问题**：能不能让一个 token 只占 2KB，**精度追平 bf16，同时解码还更快**？作者指出一个关键陷阱：如果每层把完整 2KB 码读两遍（一遍算 score、一遍算 value），就是 4KB/token/layer，**和 bf16 的 4KB 一模一样**，带宽优势归零——这正是"稠密码空间注意力仍略慢于 FlashDecoding"的原因。破局点必须是**每层读得更少**（第 2.2 节的环形分片），而不是只把码变小。

---

## 3. 核心架构与关键技术深潜 (How It Works)

方法分四步：**(1) 归一化 → (2) 共享码 + 分片编码 → (3) 折叠投影 + 融合内核 → (4) KL 自蒸馏训练**。

### 3.1 缓存预处理：RoPE 均值剥离 + 白化（Section 2.1）

不同层的 K/V 尺度差异巨大，且 key 常带一个被位置旋转的大常数偏置。压缩前必须把它们拉到**统一度量**，否则某一层/某个 head 会霸占共享码的比特预算。三步：

1. **减去旋转后的 key 均值**。一个 RoPE 前的常数向量 $\mu_{\ell,h}$ 经旋转后变成位置相关的大向量 $R_{p_t}\mu_{\ell,h}$。在覆盖 $[0, S_{\text{pos}})$ 的校准文本上估计
$$\mu_{\ell,h}=\frac{1}{N}\sum_t R_{p_t}^{\top}k_{t,\ell,h}$$
编码前减掉 $R_{p_t}\mu_{\ell,h}$，**不把比特浪费在位置的已知函数上**；解码时 $q^{\top}R_{p_t}\mu_{\ell,h}$ 用三角加法解析补回（每 64-token tile 只需算 $d/2$ 个 sin/cos）。

2. **按注意力用法加权方向**。key 误差 $\delta k$ 造成的期望 logit 平方误差是 $\delta k^{\top}A_{K,\ell,h}\delta k$，其中 $A_{K,\ell,h}=\sum_{g=1}^{G}\mathbb{E}[q_{\ell,h,g}q_{\ell,h,g}^{\top}]$ 是共享该 KV head 的 $G$ 个 query head 的二阶矩；value 误差 $\delta v$ 扰动层输出 $\delta v^{\top}A_{V,\ell,h}\delta v$，$A_{V,\ell,h}=\sum_g W_{O,\ell,h,g}^{\top}W_{O,\ell,h,g}$。左乘对称平方根 $L_{K}=A_K^{1/2}$、$L_V=A_V^{1/2}$（特征值下限 $10^{-4}\bar\lambda$ 保可逆）后，**注意力加权误差就变成普通欧氏距离**——这是"按重要性分配比特"的数学依据。

3. **层能量均衡**。每个 $(\ell,K)$、$(\ell,V)$ 块乘标量 $w_{K,\ell},w_{V,\ell}$ 到单位方差，形成归一化目标
$$y_{t,\ell}=\big[\,w_{K,\ell}\,\mathrm{vec}((k_{t,\ell}-R_{p_t}\mu_\ell)L_{K,\ell}),\; w_{V,\ell}\,\mathrm{vec}(v_{t,\ell}L_{V,\ell})\,\big]\in\mathbb{R}^{2H_{kv}d}$$
并减去校准均值 $c_\ell$（解码时加回）。整套框架 $(\mu,L,L^{-1},w,c)$ 在 4 个 4k 校准块上约 **11 秒**算完。

### 3.2 每层读得更少：全局 + 环形扇区分片（Section 2.2）

这是**速度能反超 bf16 的关键**。每个 token 仍占 2KB（$r=4096$），但每层 $\ell$ 只读写 $r_{\text{layer}}=g+b<r$ 个坐标：前 $g$ 个是**全局共享坐标**（承载 token 身份等全网通用特征），后 $b$ 个是**环形局部扇区**，在剩余 $r-g$ 个坐标上像 ring buffer 一样回绕：

$$I_\ell=\{0,\dots,g{-}1\}\cup\Big\{g+\big((s_\ell{-}g{+}j)\bmod(r{-}g)\big)\Big\}_{j=0}^{b-1},\quad s_\ell=g+\Big(64\cdot\mathrm{round}\big(\tfrac{\ell(r-g)}{64L}\big)\bmod(r-g)\Big)$$

$g,b$ 都是 64 的倍数（32 字节）以保证 GPU 访存合并。取 $r=4096$、$r_{\text{layer}}=1536$（$g=256,b=1280$）时，每层 HBM 读降到 **1536 B/token/layer（比 bf16 低 2.67×）**，codec 也缩小 2.67×（Qwen3-4B 上 453.8 MB，占权重 5.6%，约 3100 token 回本）。

**为什么用环形回绕而不是从 $g$ 滑到 $r-b$ 的开区间带？** 开区间带会让边界层（$\ell\approx 0$ 和 $\ell\approx L-1$）的私有坐标度数很低，而中间检索层被挤爆（28 层模型上 $b=1280$ 时中间层度数 13–14 vs 边界 1–3）。模 $r-g$ 回绕后每个局部坐标度数均匀为 $Lb/(r-g)$（28 层上 9.3），缓解中间层拥塞。早层（词法）和晚层（语义）子空间近乎正交，共享坐标几乎无干扰。实测**环形扇区把 32k 复制错误降低 30–34%**，且 GPU 回绕开销 **0.00 ms**。

编码是**逐层流式**的，从不构造全深度 token 向量：
$$h_t=\sum_{\ell=0}^{L-1}\mathrm{scatter}_{I_\ell}\big((y_{t,\ell}-c_\ell)E_\ell\big),\quad z_t=\mathrm{quant}_{\mathcal{Q}_M}(h_t),\quad \hat y_{t,\ell}=z_{t,I_\ell}D_\ell+c_\ell$$
其中 $\mathrm{quant}_{\mathcal{Q}_M}$ 把每个坐标舍入到 $\mathcal{Q}_M=\{-(M-1),\dots,M-1\}$ 中最近的奇整数（$M=2$ 时取符号）。**快速初始化**约 14 秒：对全局切片和每个 128 变量局部桶做随机 PCA，用单位正态最优均匀步长量化到 $\mathcal{Q}_M$，再解 ridge 回归得 $D_\ell$、伪逆得 $E_\ell$，重标定 $E_\ell$ 列使 $h_t$ 匹配量化展宽，最后在量化码上重拟合一次 $D_\ell$。

### 3.3 码空间直接注意力：折叠投影与融合内核（Section 2.3）

核心恒等式极其朴素：若 $\hat k_t\approx z_t D_K$、$\hat v_t\approx z_t D_V$，则
$$q^{\top}\hat k_t=(q^{\top}D_K^{\top})\,z_t^{\top},\qquad \sum_t p_t\hat v_t=\Big(\sum_t p_t z_t\Big)D_V$$
即 **Pass 1** 把单个 query 投影进码空间再扫 $z_t$ 算 score，**Pass 2** 用 softmax 权重对码求平均，最后把**一个**平均码投影回 value 空间。白化逆 $L_\ell^{-1}$ 和尺度 $w_\ell$ 离线折进每 KV head 的解码矩阵：
$$W_{K,\ell,h}=\frac{\log_2 e}{\sqrt d\,w_{K,\ell}}L_{K,\ell,h}^{-1}D_{K,\ell,h}^{\top}\in\mathbb{R}^{d\times r_{\text{layer}}},\quad W_{V,\ell,h}=\frac{1}{w_{V,\ell}}D_{V,\ell,h}L_{V,\ell,h}^{-1}\in\mathbb{R}^{r_{\text{layer}}\times d}$$
均值折进偏置 $c^f$，编码器偏置折进单个 $e_{\text{bias}}\in\mathbb{R}^r$。矩阵 fp16 存 + 每 head fp32 峰值 scale，折叠编码器相对误差仅 $2.08\times10^{-4}$。最终 base-2 注意力分数：
$$s_t=\underbrace{(q^{\top}W_{K,\ell,h})}_{\tilde q\in\mathbb{R}^{r_{\text{layer}}}}z_{t,I_\ell}^{\top}+q^{\top}c_{K,\ell,h}^{f}+\sum_{j=0}^{d/2-1}\big(A_j\cos(p_t\omega_j)+B_j\sin(p_t\omega_j)\big)$$
value 输出 $o_{\text{code}}=(\sum_t p_t z_{t,I_\ell})W_{V,\ell,h}+(\sum_t p_t)c_{V,\ell,h}^f$。注意 RoPE 均值项被解析补回，**不占码空间**。

**内核工程细节**：
- **无分支 nibble 解包**：每个 4-bit nibble $v$ 通过一次按位 OR 进 IEEE-754 的 $2^{10}$ 指数位（`0x6400`）、bitcast 成 fp16、减 1032.0 得到 $v-8$；奇网格映射 $2v-15=2(v-8)+1$ 把 $2\times$ 折进 $\tilde q$、$+1$ 折进标量偏移。
- **合并扇区加载**：Pass 1 用 $(B_T=64,B_K=128/256)$ 字节 tile，L4 上达 **219 GB/s**（HBM 300 GB/s）。列索引先算 $\mathrm{col}_{\text{raw}}$，再用一次无分支回绕 $\mathrm{col}=\mathrm{col}_{\text{raw}}-\mathbf{1}[\mathrm{col}_{\text{raw}}\ge r/2](r/2-g/2)$，36 层 32k 微基准 **12.14 vs 12.16 ms**，回绕零开销。
- **批摊销投影**：$B>1$ 时用一次 grouped bmm $[H_{kv},BG,d]\times[H_{kv},d,r_{\text{layer}}]$，$W_K,W_V$ 对全部 $B$ 条序列只读一次；编码器按 16 个 token 一批。
- **融合在线 softmax**：稠密解码用运行时编译的协作 CUDA 内核（L4 sm_89：159 寄存器/线程零溢出；Blackwell sm_120：157 寄存器零溢出）。每 384 线程块处理 16 个 query head、32-token tile，把 768 字节扇区暂存 shared memory，边算 score 边累 value，用 $2^{m-m'}$ 重标定分母与和，**消除 $B\times H_q\times S$ 分数矩阵**。按 SM 数（L4 58、Blackwell 188）选 token split 最小化波量化扫描+归约成本，并限制部分和 $B\cdot\text{splits}\le308$（≤59.8 MB，对比两遍法 B=160 时 729.97 MB）。单元测试到 $S=40000$（含曾溢出 fp16 的 flat-softmax 最坏情形）与 $B=4$，相对 fp32 解码注意力误差 $\le1.53\times10^{-3}$。

### 3.4 为自由生成而训练：KL Healing（Section 2.4）

纯 MSE 重建在困惑度和 teacher-forced 检索上很好，但**自由生成会崩**：Qwen3-0.6B 32k 上，冻结 MSE 解码器只能干净复制 **18%** 的植入 48-token 片段（中位 14 token 就首次出错）——一旦生成错一个 token，后续复制全盘皆输。于是**冻结全部 LLM 权重**，只训 $(E,D)$ 让读码模型的 next-token 分布匹配精确 cache：
$$\mathcal{L}(E,D)=\frac{1}{T-W}\sum_{t=W}^{T-1}D_{\mathrm{KL}}\big(p_{\text{full}}(\cdot\mid x_{\le t})\,\|\,p_{\text{code}}(\cdot\mid x_{\le t};E,D)\big)$$
梯度经舍入用直通估计（反向 $\partial\tilde z/\partial h=1$，$M\le4$ 时 clamp 到 $[-M+1,M-1]$）。用 block-sparse FlexAttention 处理精确滑窗、跨层激活检查点、坐标归一化 Adam（坐标尺度跨 100×）。**三个关键训练细节**：
1. **重复复制段落**：每条训练序列最后 1/4（$n_{\text{rep}}=T/4$）重复前面随机 32–256 token 片段，目标仍是纯自蒸馏 KL（无任务标签），逼 $(E,D)$ 保留逐字召回所需的尖锐 key。
2. **位置跳变**：给连续序列加随机偏移 $o\in[0,S_{\text{pos}}-T]$ 会欠采样接近 $S_{\text{pos}}$ 的位置、且从不训练 $>T$ 的距离；改为均匀采样尾部偏移并在重复段前插入随机位置间隙，覆盖到 32k 相对距离。
3. **超出目标视界的位置余量**：重复源取自 $[0,T-n_{\text{rep}})$，若 $S_{\text{pos}}=32768$ 则 $>30720$ 的位置没被当复制源训练，生成超过 32k 时召回骤降；设 $S_{\text{pos}}=36864$（+4k 余量）消除边界悬崖。

整个离线训练在单张 L4 上 **2.3–6.4 小时**完成，推理时**零写时搜索**。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**平台**：24GB L4（300 GB/s，58 SM）、96GiB RTX PRO 6000 Blackwell（1.8 TB/s，188 SM）；H100/B200（3.35 TB/s）吞吐未测。
**模型**：Qwen3-0.6B/4B（36 层）、Llama-3.1-8B-Instruct、Qwen3-32B（64 层）。
**基线**：FlashDecoding bf16、逐层重建 K/V（同 2KB 足迹）、LongBench 8 任务、32k RULER（含 Qwen3-32B 的 5-hop 变量追踪）。

**精度（近乎无损）**：
- Qwen3-4B：LongBench **99.30%**、32k RULER **97.1%**；+50% SnapKV → 1KB/token（144×）仍 **99.37%**。
- Llama-3.1-8B：LongBench **98.83%**、32k RULER 全 needle **100%**（codec 开销 2.5%）。
- Qwen3-32B（64 层，同 2KB 预算，128× 原始、1.23% 开销）：LongBench **100.59%**（49.62 vs 49.33）、32k RULER 四任务全 **100.0%**，端到端 **1.86×** 更快。

**速度**：L4 32k 端到端比 FlashDecoding bf16 快 **1.06–1.32×**（0.6B 达 1.44×），注意力内核比逐层重建快 **7.9–9.0×**；Blackwell 上 B=4 反超 bf16（在 bf16 的 B=19 极限处快 1.44×，显存少 9.5×），峰值吞吐 **2.10–2.87×**。

**容量**：L4 上 Qwen3-4B **169 条** 32k（5.41M tokens，峰值吞吐 2.96×）、Llama-3.1-8B **79 条**（7.84×），对比 bf16 极限 3 和 1；Blackwell 上 Qwen3-4B **1064 条**（34.05M tokens，583.0 tok/s，56× batch）、Qwen3-32B **336 条**（10.75M tokens，160.3 tok/s，84× batch，2.87× 峰值吞吐），对比 bf16 极限 19 和 4。

**消融关键发现**：
- **int4 被两侧夹逼**：$\texttt{int1}<\texttt{int2}\ll\texttt{int4}>\texttt{int8}$——int4 是甜点，int8 收益递减。
- **环形扇区 > 开区间带 > 稠密码**：在相同内存下环形把 32k 复制错误降 30–34%，且内核零额外开销。
- **训练越过目标位置视界**消除晚上下文召回悬崖（对应 3.4 第 3 点）。
- **KL healing vs 纯 MSE**：MSE 在自由生成复制上仅 18% 干净率，KL 自蒸馏是精度保持的决定性贡献。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

**适用场景**：长上下文（≥8k–32k）**高并发 decode 服务**、显存受限的单卡/边缘部署（24GB L4 上把 32k 并发从 3 提到 169）、以及需要与驱逐策略（SnapKV 等）叠加到 1KB/token 的极致压缩场景。对短 prompt（<3k）单请求不划算。

**潜在代价与局限**：
1. **Prefill 无加速**：编码时仍算精确 prefill 注意力，prefill 延迟与 bf16 持平（但 Qwen3-4B 峰值 prefill 显存降 3.6 GB）。
2. **固定 codec 参数开销**：Qwen3-4B 453.8 MB（5.6%）、Llama-3.1-8B 403.4 MB（2.5%）、Qwen3-32B 806.8 MB（1.2%）；B=1 时约 **3100–3300 token 回本**，对 <3k 单 prompt 不划算。每步读 $(W_K,W_V)$ 花 227–403 MB（L4 <0.8 ms，Blackwell <0.25 ms），靠 batch 摊销。
3. **精度受限于 healed 视界 $S_{\text{pos}}$**：post-RoPE 编码把精度绑定在训练视界内，扩到 128k 需离线重设 $S_{\text{pos}}>128\text{k}$。
4. **未验证**：70B+/MoE、长链式思维推理轨迹、H100/B200 吞吐；eager `model.generate()` 仍有 Python 调度开销（需 CUDA graph 包装）。

**给推理 Infra 工程师的启发**：
- **"压缩必须同时省带宽"是第一性原理**：只省容量不省读量的压缩（KVTC 存储型、PiedPiperKV 重建型）在 decode 上必输；本文用**每层只读子集**把逻辑读量压到 bf16 的 1/2.67，才换来反超。
- **线性解码器 = 可折叠 = 零物化**：把解码矩阵折进 query/output 是 MLA 思想的通用化，任何"线性低秩 KV 表示"都能这么干，避免中间 bf16 物化。
- **训练目标要匹配部署模式**：MSE 重建 ≠ 自由生成；用**自蒸馏 KL + 重复复制 + 位置跳变 + 视界余量**这套配方，是长上下文压缩精度保持的通用范式。
- **环形分片是负载均衡的优雅解**：用模运算把共享坐标度数均匀化，零内核开销解决"中间层拥塞"，这个技巧可迁移到任何跨层共享结构。
- **正交叠加**：压缩保留 token + 驱逐丢 token 可叠加（2KB→1KB），设计时应预留组合接口。

**一句话总结**：这篇工作把"跨层共享 + 码空间注意力 + 环形分片 + KL healing"四件事拧成一股绳，证明了**压缩率、精度、速度三者可以同时赢**——前提是压缩方案从设计之初就把 HBM 读带宽而非仅容量当作第一约束。

---

### 精读 4：比特便宜，维度不便宜：压缩通过抹除模型自身信号损害语言模型
- **英文原标题**: Bits Are Cheap, Dimensions Are Not: Compression Hurts Language Models by Erasing Their Own Signal
- **来源 / 类型**: arXiv (paper) | **细分方向**: 低比特量化与精度优化
- **综合评分**: 7.57 (AI 价值分: 9.0 / 热度分: 3.5)
- **原文链接**: https://arxiv.org/abs/2612.43177

# 深度阅读报告：Bits Are Cheap, Dimensions Are Not

> **论文**：*Bits Are Cheap, Dimensions Are Not: Compression Hurts Language Models by Erasing Their Own Signal*
> **作者**：Yingwei Song, Kelly Peng, Huanrui Yang（arXiv 2612.43177）

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：压缩误差并非均质的"噪声"，而是正交分解为**信号抹除（signal erasure）**与**无关噪声（uncorrelated noise）**两部分；语言模型对前者的惩罚远重于后者——因此"少存几个比特"远比"少留几个维度"便宜，而 MSE 作为压缩代理指标在原理上就是错的。

**核心问题**：量化（quantization）与降维（low-rank projection / sparsification）两条压缩路线长期共用 MSE 作为校准与比较准则，隐含假设"等 MSE ⇒ 等损伤"。论文用两个受控实验直接证伪该假设：

- **异常一（MSE 上升但模型变好）**：对中间层 RMS 归一化隐状态施加 MSE 最优的 1-bit Lloyd–Max 量化后，将重建残差乘以 $1.3$。由于质心量化器已最小化 MSE，缩放使平方误差**严格增加 16%**，但在 5 个 LLM 中的 4 个上，输出分布反而更接近未压缩模型，**KL 散度最多下降 48%**。
- **异常二（等 MSE 不等损伤）**：将同一层投影到解释 60% 方差的主成分上，与"在每个 token、每个子空间上能量匹配的随机噪声"对比。两者逐 token、逐子空间的 MSE 完全相同，但**丢弃维度造成的输出 KL 高出 5.5–11.7 倍**。

**核心创新手段**：在主子空间分块 $k$ 内将重建写成

$$\hat{x}_k = (1-a_k)\,x_k + n_k,\qquad 1-a_k=\frac{\mathbb{E}\langle \hat{x}_k, x_k\rangle}{\mathbb{E}\|x_k\|^2}$$

其中 $a_k$ 为**抹除率**（token 自身信号被移除的份额），$n_k$ 为与信号不相关的**噪声**。平方误差只看到二者之和：

$$\mathbb{E}\|\hat{x}_k-x_k\|^2 = a_k^2\,\mathbb{E}\|x_k\|^2 + \mathbb{E}\|n_k\|^2$$

由此把量化与降维统一到**一条"抹除份额"轴**上：3-bit 量化抹除 3%，1-bit 抹除 36%，丢一个维度是 100%。

**硬核收益**：
- 用仅匹配"抹除 + 噪声能量"的合成扰动替换 23 种真实压缩器，在 5 个 LLM × 3 个深度 × 2 个领域共 **460 个设置**中，**96%** 的设置将输出 KL 复现到 $1.5\times$ 以内（仅匹配误差幅值只有 **36%**）；在 **15/15** 组缩放对比中正确预测 KL 变化方向（含浅层 Mistral-7B 的 **+48% 反转**）。
- 机制归因：恢复每个 token 约 **20%** 的"开启"门控 MLP 神经元，可消除 **76–91%** 的超额抹除损伤；抹除惩罚在 **19 个稠密 LLM（0.4B–15B）** 上普遍成立（2.2–7.7×）。
- 工程落地：两条零额外内存规则将 sub-2-bit KV Cache 在 GSM8K + HumanEval（3 模型、1,260 题）上的汇总准确率从 **28.3% → 48.4%（1 bit）**、**52.9% → 63.0%（1.5 bit）**（未压缩 67.5%）。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 推理 Infra 的真实物理瓶颈

在长上下文与高并发推理中，KV Cache 的显存占用与 HBM 带宽是首要瓶颈：每 token 每层需存 $2 \times H \times d_{\text{head}}$ 个元素，序列长度线性增长。业界两条主流压缩杠杆——**降低每坐标比特数**（KIVI、QuaRot、SpinQuant 等）与**减少保留维度**（SliceGPT、Palu、SVD-LLM 等）——在系统层面被当作可互换的"比特预算"来分配（如 GEAR、KV-COBRA 联合选择 bit 与 rank）。

### 2.2 现有方法为何不够好

1. **代理指标错位**：所有方法都以 MSE / 相对重建误差 $D_b$ 作为块级代价函数做 bit allocation（water-filling、动态规划）。但论文证明 MSE 对功能损伤的预测能力极差：仅复制误差幅值时，对真实损伤的低估可达 **85×**，命中率仅 36%；对 PCA（$R^2=0.6$）甚至只预测到真实损伤的 **1/7（ratio 0.14）**。
2. **比特与维度被错误地等价交易**：在等比特预算下，water-filling 在 1–2 bit 会丢弃 46–48% 的维度（Table 13），而这些被丢弃的块是**纯抹除**（$a=1$），代价被严重低估。论文 Table 13 显示：1 bit 时 KLT-WF0 的 KL 为 0.1671，而"等比特 PCA + 最近邻"高达 1.1842（Qwen3-4B），差 7 倍。
3. **多步生成的误差累积被忽视**：Table 14 显示，在 60% 解释方差目标下，PCA 在单 token 决策的 ARC-C 上还能保持 76.7%，但在需要数百 token 累积的 GSM8K / HumanEval 上**崩塌到 2–7%**（Qwen3-4B：GSM8K 6.7%、HumanEval 6.0%），而量化与随机投影仍保持 60–76%。即使把 PCA 的 rank 提到与量化器在干净序列上匹配，平均也只解出 5% GSM8K / 14% HumanEval（对比 70% / 67%）。
4. **sub-2-bit 区间的"双重抹除"无人处理**：低于 2 bit 时，bit allocator 开始给某些块分配 **0 bit**（纯抹除），而保留 1–2 bit 的块解码后**幅值收缩**（centroid 量化器的固有抹除）。标准流程对两者都无补偿。

### 2.3 理论缺口

论文指出，方差/能量并非重要性的良好代理（与 Salfati 2026、Shihab et al. 2026 呼应）；向量检索领域已知"沿向量方向的误差比横向误差更贵"（Guo et al. 2020 的 anisotropic quantization），但从未被系统性地迁移到 LLM 隐状态压缩，也从未被用来解释"为何 MSE 上升反而模型变好"。

---

## 3. 核心架构与关键技术深潜 (How It Works — 重点详讲)

### 3.1 正交分解：抹除 vs 噪声

设 $x$ 为某 token 的隐状态（RMS 归一化、中心化），$\hat{x}$ 为压缩后状态。将空间切成 10 个主成分块 $k$，定义

$$1-a_k=\frac{\mathbb{E}\langle\hat{x}_k,x_k\rangle}{\mathbb{E}\|x_k\|^2},\qquad \hat{x}_k=(1-a_k)x_k+n_k$$

$n_k$ 与 $x_k$ 不相关。关键恒等式（Eq. 2）表明 MSE 只看到 $a_k^2\mathbb{E}\|x_k\|^2+\mathbb{E}\|n_k\|^2$ 的和，**丢弃了二者的区分**。

**为何压缩器必然抹除**：
- **投影**是极端情形：被丢弃方向 $a=1$，无噪声。
- **质心量化器**（Lloyd–Max）把值映射到 cell 均值，而均值携带的能量低于其所代表的值的能量。若量化器留下相对误差 $D$，则

$$a = D,\qquad \mathbb{E}\|n\|^2 = D(1-D)\,\mathbb{E}\|x\|^2$$

即**抹除份额恰等于相对误差 $D$**。对高斯数据：3 bit → 3%，2 bit → 12%，1 bit → 36%。"更少的比特不只是让误差更大，而是改变了误差的种类。"
- **均匀网格量化器**（round-to-nearest-level 而非 round-to-mean）几乎不抹除，代价是同比特率下误差更大——这解释了为何旋转后均匀量化（RHT-Unif）在 3–4 bit 全面胜出（Table 13：Llama-3.1-8B 4 bit 时 RHT-Unif KL 0.0026 vs KLT-WF0 0.0238）。

### 3.2 统一轴与缩放的最优解

Figure 2 将 23 种压缩器按"抹除份额"排序：几乎不抹除的压缩器，其损伤与等能量纯噪声相当（中位比 **0.98**）；抹除份额 >80% 时，比值升至 **4.8**。在抹除份额约 1/2 处，乘积量化（product quantization）与保留 top-10% 坐标的代价相当——**这就是"比特便宜、维度不便宜"的定量含义**。

**缩放如何交易误差**：将量化状态乘以 $g$，抹除变为 $1-g(1-D)$，噪声能量变为 $g^2D(1-D)$。1 bit、$g=1.3$ 时，抹除份额从 36% 降到 7%，总误差升 16%，但输出 KL 改善——因为用低成本噪声换掉了高成本抹除。

若一单位抹除能量的代价是噪声的 $\kappa$ 倍，最优缩放为

$$g^\star=\frac{\kappa}{\kappa(1-D)+D}$$

$\kappa=1$ 时 $g^\star=1$（MSE 最优）；$\kappa\to\infty$ 时趋于无偏缩放 $1/(1-D)$。这直接给出 Rule 2 的解码公式。

### 3.3 严格替换测试（Section 3）

**方法**：对每个压缩器，仅从压缩状态读出每个子空间的 $a_k$ 与每个 token 的噪声能量 $\|n_k\|$（**不使用压缩器造成的损伤**），然后丢弃压缩器，构造合成扰动

$$\tilde{x}_k=(1-a_k)x_k+\|n_k\|\,\xi_k,\qquad \xi_k\sim\mathcal{N}(0,I)$$

对比 $\tilde{x}$ 与真实 $\hat{x}$ 的输出 KL。对照组只复制误差能量（全部当作噪声），且知道每个 token 每个子空间的误差大小——比任何 MSE 准则信息更多。

**结果**（Table 1、Table 2）：
- 仅复制误差幅值：低估达 85×，命中率 36%；PCA $R^2=0.6$ 时 ratio 仅 0.14。
- 复制抹除 + 噪声：**96%** 命中（中位误差 1.04×），损伤跨度达 4 个数量级；跨模型/深度/文本泛化（Table 2：prose 浅/中/深 112/115、111/115、111/115；code 106/115）。
- **缩放方向预测**：15/15 组全部预测正确符号；除浅层 Mistral-7B 外，百分比变化误差约 3 个百分点。浅层 Mistral-7B 的 +48% 反转被正确预测——符号由该层对抹除 vs 噪声的相对敏感度决定，合成扰动可直接评估。

**两参数模型的边界**（重要，工程上必须知道）：
1. **最近邻 token 替换**（nearest-token swap）：实际损伤大于预测（ratio 0.65），因为它注入了**另一个 token 的特征**，既非抹除也非随机噪声。
2. **code 域上的粗粒度 top-$k$ / 乘积量化**：实际损伤小于预测。
3. **稀疏自编码器（SAE）**：15 个 Gemma-2-9B 公开 SAE 中，34–60% 误差是抹除信号，但模型**高估**其损伤 1.3×（中位）至 2.3×（中层）——因为 SAE 选择性地省略低重要性特征，这是**特征级**区分，两个聚合量无法表达。

### 3.4 机制归因：token 激活的 MLP 神经元（Section 4）

**为何模型对抹除更敏感**：现代 MLP 是门控的，神经元输出 $\phi(g)\,v$，仅当 gate $g>0$ 时贡献。对任一 token，**仅约 1/5 的神经元开启**，且开启是因为该 token 携带的内容。抹除 token 自身信号恰好打击这些神经元，而随机噪声没有理由专门命中它们。

**实验**：抹除中层低方差方向，与"范数和角度逐 token 匹配"的噪声对比——抹除损伤是噪声的 **4.0–6.0 倍**。随后在前向传播中把选定子集的下游神经元恢复为干净激活：
- 恢复**开启神经元**：消除 **76–91%** 的超额损伤（比值降到 1.4–1.8×，残留 9–24%）。
- 对照 1：恢复同样数量但"对另一个 token 开启"的神经元 → 只消除约一半。
- 对照 2：恢复全部关闭神经元（集合大 4 倍）→ 残留更多。
- 结论：驱动超额损伤的是 **token 特定的神经元激活**。

**深度缩放**：抹除该方向 1/3 幅值 → 比等能量噪声贵 2.2–4.8×；完全抹除 → 贵 **6.6–14.8×**。这解释了为何丢维度远糟于粗量化。

**二阶 Fisher 曲率分解**（Appendix，Table 12）：对隐状态小扰动 $\delta$，token $t$ 的 KL 二阶近似为

$$Q_t(\delta)=\tfrac{1}{2}\delta^\top F_t\,\delta=\tfrac{1}{2}\operatorname{Var}_{v\sim p_t}(\dot{z}_v)$$

其中 $F_t$ 是拉回到隐状态的 Fisher 矩阵，$\dot{z}$ 是 logits 沿 $\delta$ 的方向导数（二阶导数项因两项都是 $p_t$ 下的平均而抵消，故前向模式导数可精确给出 $Q_t$）。将抹除与匹配噪声的差异拆成三部分：随机化 token 位置符号（去跨 token 交互）、从另一随机位置抽取扰动（去局部曲率对齐）、只留二阶矩统计。结果：**统计量解释几乎为零**（+0.5% ~ +2.9%），**局部曲率对齐解释 40–97%**，**跨 token 交互解释 2–59%**。Mistral-7B 的原始平均被极少数大激活 token 主导（+267%），去掉 top 1% 输入范数后与其他模型一致。

**普适性**：19 个稠密 LLM（0.4B–15B），抹除损伤是范数+角度匹配噪声的 **2.2–7.7×**（如 qwen25-1p5b 4.24×、smollm2-360m 2.84×）。

### 3.5 两条 sub-2-bit KV Cache 规则（Section 5）

**设置**：所有层的 key/value 按 128 个主成分分块，每块 0–4 bit，由精确动态规划选择。标准块代价为相对误差 $D_b$ 乘以层敏感度。

**Rule 1 — 惩罚被丢弃的块**：丢弃块是纯抹除，将其代价乘以 $\kappa$（抹除能量相对 1-bit 量化器误差的价格），每层在 8 段文本上测一次并裁剪到 $[1.2,4]$。效果：1.5 bit 时丢弃块比例从约 1/3 降到 **16–27%**。

**Rule 2 — 把值缩放回去**：以 $b$ bit 存储的值用 $1/(1-D_b)$ 解码，零额外内存（scale 只依赖 $b$）。**key 不缩放**——key 通过 attention softmax 起作用，缩放对部分模型有益、部分有害。

**结果**（GSM8K + HumanEval，3 模型，1,260 题）：

| 配置 | 无规则 | 仅 Rule 1 | 仅 Rule 2 | 两规则 | 未压缩 |
|---|---|---|---|---|---|
| 1.5 bit | 52.9% | 56.5% | 56.0% | **63.0%** | 67.5% |
| 1 bit | 28.3% | 38.5% | 38.2% | **48.4%** | 67.5% |

两规则单独都不够，合用比任一单独高 **6.5–10.2 个点**，四个配对 95% 区间均不含零——因为它们作用于不同块（被丢弃的 vs 被保留的），增益可加。1 bit 时 GSM8K +18 点、HumanEval +23 点；1.5 bit 时增益主要来自代码，尤其 Llama-3.1-8B 的 HumanEval 从 **4% → 51%**。

**多层可加性**：将单层抹除/噪声代价（8 段校准文本）跨所有块与层求和，与 81 个全层分配的实测 KL 对比：固定比特率下平均秩相关 **0.82**（误差幅值加权仅 **0.16**），71/81 落在 1.5× 内（对照 63/81）；主要失手在未缩放的 1 bit（复合误差达可加和的 2.9×）。用完整可加模型优化每块 bit 数与增益可再降 KL 6–16%，但**无进一步准确率提升**——证明两条简单规则已捕获实用增益。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**硬件与规模**：论文为**模拟量化**（simulated quantization），未报告 wall-clock runtime；模型规模 0.4B–15B（主实验 5 个：Qwen3-4B/8B、Llama-3.1-8B、Mistral-7B、Gemma-2-9B；泛化实验 19 个稠密 LLM）。数据：WikiText（拟合）、held-out WikiText 与 HumanEval 代码（测试）；任务：GSM8K、HumanEval、ARC-C。

**核心数字汇总**：
- 1-bit Lloyd–Max + 1.3× 缩放：MSE **+16%**，KL **−48%**（5 模型中 4 个）。
- 等 MSE 下 PCA vs 匹配噪声：KL 高 **5.5–11.7×**。
- 23 压缩器 × 5 模型 × 3 深度 × 2 领域 = **460 设置**：抹除+噪声模型 96% 命中（1.5× 内），误差幅值 36%；中位误差 1.04×。
- 缩放方向预测：**15/15** 正确。
- 开启神经元恢复：消除 **76–91%** 超额损伤。
- 19 模型抹除惩罚：**2.2–7.7×**。
- sub-2-bit KV：1 bit **28.3% → 48.4%**；1.5 bit **52.9% → 63.0%**（未压缩 67.5%）。
- 全层分配排序：秩相关 **0.82 vs 0.16**。

**消融揭示的贡献排序**：
1. **抹除 vs 噪声的区分**是最大贡献（36% → 96% 命中率），远超任何误差幅值信息。
2. **Rule 1 与 Rule 2 互补且可加**（单独 38.5/38.2 vs 合用 48.4），说明"丢弃块"与"保留块收缩"是两个独立失效模式。
3. **token 激活神经元**是超额损伤的主通路（76–91%），且对照实验排除了"任意等量神经元"的解释。
4. **局部 Fisher 曲率对齐**是二阶解释的主项（40–97%），统计量几乎无贡献（<3%）。
5. **完整可加模型优化**（降 KL 6–16%）对准确率无增益 → 简单规则已足够，工程上不必上复杂优化器。

**边界失效**：最近邻 token 替换（ratio 0.65）、code 域粗粒度 top-$k$/PQ、SAE（高估 1.3–2.3×）。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **sub-2-bit KV Cache 压缩**（最直接）：任何做 1–1.5 bit KV 量化的推理引擎（KIVI 类、混合精度 allocator、bit-rank 联合方案如 GEAR/KV-COBRA）都应把块代价从 $D_b$ 改为"抹除加权代价"，并在解码端加 $1/(1-D_b)$ 缩放。零额外内存、零额外算力（scale 只依赖 $b$，可预计算查表）。
- **混合精度 bit allocation**：在 1–2 bit 区间，water-filling 会丢 46–48% 维度，必须对 0-bit 块施加 $\kappa\in[1.2,4]$ 的惩罚。
- **长链多步生成任务**（数学、代码）：此处 PCA/低秩压缩的崩塌最严重（2–7%），而量化+缩放可保持 60–76%，选型时应优先"保维度、降比特"。
- **压缩器选型与校准**：用"抹除份额"而非 MSE 作为校准目标；3–4 bit 以上用旋转+均匀量化（RHT-Unif 在 3–4 bit 全面胜出），1–2 bit 用带抹除惩罚的 KLT-WF0。

### 5.2 潜在代价与局限性

1. **单层刻画而非端到端预测**：替换测试从压缩状态读 $a_k$ 与噪声能量，是**单层损伤刻画**而非从干净状态预测；全 cache 的可加扩展在未缩放 1 bit 会低估总 KL 达 2.9×。
2. **$\kappa$ 需逐层校准**：每层需 8 段文本测一次并裁剪到 $[1.2,4]$，引入少量离线校准成本与超参敏感性。
3. **key 不缩放**：Rule 2 只对 value 生效，key 的抹除补偿留白（因 softmax 下缩放效果模型相关）。
4. **模拟量化**：未报告真实 kernel 的 wall-clock、显存与带宽收益；实际部署需验证 dequant 开销与 scale 查表的访存模式。
5. **模型规模上限 9B（主实验）**：MoE、超长上下文（>128K）、以及 70B+ 规模未验证；SAE 边界说明"特征级选择性省略"是两参数模型无法表达的现象。
6. **理论开放问题**：为何预训练会诱导对"token 自身信号"如此选择性的敏感度，仍是未解之谜。

### 5.3 给推理 Infra 工程师的启发

1. **代理指标即架构决策**：MSE 是"能量视角"，而模型是"方向/曲率视角"。任何压缩/量化/剪枝的代价函数都应问一句：这个误差是**沿信号方向**还是**横向**？前者贵 $\kappa$ 倍。
2. **比特与维度不可等价交易**：在 bit budget 分配器中，0-bit 块必须显式加价；"省比特"优先于"省维度"。这直接改写 mixed-precision allocator 的目标函数。
3. **解码端 bias correction 是免费的午餐**：centroid 量化器的固有收缩可用 $1/(1-D_b)$ 精确补偿，零内存零算力——这是 sub-2-bit 部署的必做项。
4. **误差的可加性可用于快速排序**：单层代价求和即可对 81 个全层分配排序（$\rho=0.82$），无需端到端跑完所有配置——这对大规模自动调优（auto-tuning）流水线是巨大加速。
5. **关注"开启神经元"通路**：token 特定的稀疏激活是损伤放大器；未来可探索在压缩时对高激活 token 做自适应保真（per-token 精度），或对 gate 正区间做保护。
6. **多步生成是压缩的放大器**：单 token 指标（如 ARC-C）会严重高估压缩方案的可用性；评估必须用 GSM8K/HumanEval 这类长链任务，并关注"分歧步数"（Table 14 中 PCA 的 divergence step 常为 3.0，量化可达 26–160）。

---

**总结**：这篇论文的价值不在于提出新算子，而在于**重写了压缩误差的度量语言**——把"误差多大"换成"误差是抹除还是噪声"。对推理 Infra 而言，它给出了一个可直接嵌入现有 KV 量化流水线的、零开销的两条规则，以及一个能解释"为何 MSE 上升反而模型变好"的统一理论框架。

---

## 三、48 小时全量相关内容清单与简介 (52 篇)

#### 1. [From Requests to Programs: Agent-Aware Scheduling in vLLM-Router Dec 28, 2026 · 33 min read How vLLM-Router optimizes throughput and latency for multi-turn agent inference by balancing cluster load and reusing cached work across turns. AgentX results on NVIDIA H20-3e and Ascend 9...](https://blog.vllm.ai/blog/2026-12-28-vllm-router-agent-aware-scheduling) （vLLM-Router 的 Agent 感知调度：从请求到程序）
- **来源**: vLLM Official Blog | **方向**: 推理引擎与集群调度 | **评分**: 8.2
- **内容介绍**: vLLM 官方博客深入介绍 vLLM-Router 如何针对多轮 Agent 推理优化吞吐与延迟。核心思路是将多轮对话视为一个程序而非独立请求，通过跨轮次复用缓存工作（如 KV Cache）并平衡集群负载，减少重复计算。文章展示了 AgentX 在 NVIDIA H20-3e 和昇腾 910C 上的实验结果，验证了该调度策略在真实 Agent 负载下的有效性。该工作将调度粒度从单请求提升到任务级，对多轮 Agent 场景的推理效率有显著提升。

#### 2. [From Vendor Forks to Native Plugins: Inside vLLM Ascend's Plugin Architecture and Evolution Dec 28, 2026 · 17 min read Two years after vLLM's hardware plugin RFC, here is how vLLM Ascend evolved across multi-process hooks, CustomOp and PluggableLayer dispatch, customized KV cache...](https://blog.vllm.ai/blog/2026-12-28-vllm-ascend-hardware-plugin) （vLLM Ascend 插件架构演进：从厂商分支到原生插件）
- **来源**: vLLM Official Blog | **方向**: 异构硬件与端侧推理 | **评分**: 7.76
- **内容介绍**: vLLM 官方博客回顾 vLLM Ascend 在硬件插件 RFC 发布两年后的架构演进。文章详细介绍了多进程钩子、CustomOp 与 PluggableLayer 分发、定制 KV Cache、ACLGraph 以及跨仓库 CI 等关键设计，说明如何从厂商维护的分支转向原生插件架构。该演进降低了昇腾硬件适配 vLLM 的维护成本，提升了代码复用性与上游兼容性，为其他硬件后端提供了可借鉴的插件化范式。

#### 3. [The 2KB Token: Attending Directly to a Shared Cross-Layer KV Cache](https://arxiv.org/abs/2612.40502) （2KB Token：直接注意力于共享跨层 KV Cache）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.72
- **内容介绍**: 长上下文推理受 KV Cache 瓶颈限制，Qwen3-4B 单 token bf16 KV 达 147KB。论文将所有层的 K/V 压缩 64-128 倍为单个共享 2KB int4 码，并在融合 CUDA 内核中直接对其做注意力，无需解包回 bf16；每层仅读取深度局部循环切片，逻辑缓存读取减少 2.67 倍。冻结模型权重，离线自蒸馏 KL 修复训练轻量编解码器 2.3-6.4 小时。在 Qwen3-4B、Llama-3.1-8B、Qwen3-32B 上保留 98.8-100.6% bf16 精度，32k RULER 检索 100%，与 SnapKV 组合达 1KB/token（144 倍）。24GB L4 上解码比 FlashDecoding bf16 快 7.9-9.0 倍，支持 169 个并发 32k 序列。

#### 4. [Bits Are Cheap, Dimensions Are Not: Compression Hurts Language Models by Erasing Their Own Signal](https://arxiv.org/abs/2612.43177) （比特便宜，维度不便宜：压缩通过抹除模型自身信号损害语言模型）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 7.57
- **内容介绍**: 该工作指出 MSE 无法预测压缩对语言模型的功能损害：将 1-bit Lloyd-Max 量化隐状态放大时 MSE 增加 16%，输出 KL 散度反而降低最多 48%；在相同每 token MSE 下，丢弃主成分造成的损害是随机噪声的 5.5–11.7 倍。作者将压缩误差正交分解为信号抹除（自身状态衰减）与不相关噪声，发现模型对噪声的容忍度远高于抹除，从而统一精度与秩：3-bit 量化抹除 3%，1-bit 为 36%，丢维度为 100%。在 23 种压缩器、5 个 LLM、3 个深度、2 个领域共 460 种设置中，仅复制子空间抹除与噪声能量的合成扰动可在 96% 情况下将输出 KL 复现到 1.5 倍以内（仅误差幅度为 36%），并在 15/15 设置中预测缩放方向。门控 MLP 中 76–91% 的额外损害流经每 token 约 20% 的活跃下游神经元，该抹除惩罚在 19 个 LLM（0.4B–15B）上成立。对 sub-2-bit KV Cache，惩罚被丢弃块并重缩放衰减值，可将 GSM8K 与 HumanEval 合并准确率从 28.3% 提升至 48.4%。

#### 5. [Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention](https://arxiv.org/abs/2612.38694) （Linear Indexer：理解并加速 DeepSeek 稀疏注意力）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.5
- **内容介绍**: DeepSeek 的 Lightning Indexer 需对每个 query 与所有可见 key 打分，带来二次方预填充开销；在 DeepSeek-V4-Flash 的 256K 上下文 profile 中占预填充 GPU 忙碌时间的 33.3%。作者发现去掉其逐头 ReLU 后检索能力基本保持，由此提出免训练的 Linear Indexer：在全局扫描前将 64 个加权 query 头精确折叠为一个，把每 key 的 64 次点积降为 1 次，线性分数直接选 key，必要时用原打分器对扩大的线性候选重排。在 V4-Flash 上 256K 的 LongBench-v2 与 RULER 质量相当，H20 上索引器加速 10.4×、端到端 TTFT 加速 1.39×；DeepSeek-V3.2 128K 上 TTFT 加速 1.73×。

#### 6. [LEND: Ultra-Long-Context Speculative Decoding Needs Only One Reader](https://arxiv.org/abs/2612.45079) （LEND：超长上下文投机解码只需一个读者）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.42
- **内容介绍**: 针对长上下文投机解码中草稿模型需长上下文训练且 KV Cache 膨胀的问题，LEND 发现目标模型的一组注意力头已读完整输入，可冻结后借给草稿层读取其 KV Cache。草稿层仅关注最近 token，并通过冻结头借用远距离上下文，从而在固定 KV Cache 大小下将 4K 训练扩展到 1M 输入。在 Qwen3.5-4B 上，LendSpark 在 32K-1M 长输入集平均每步接受 4.91 个 token（DSpark 为 1.87），SGLang 中解码速度达目标模型单独解码的 3.1-3.4 倍。

#### 7. [TreeStack: Bounded-State Tree Verification for Language Models with Recurrent Layers](https://arxiv.org/abs/2612.44947) （TreeStack：面向循环层语言模型的有界状态树验证）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.42
- **内容介绍**: 树状投机解码在含循环层（Gated DeltaNet、Kimi Delta Attention、Mamba-2）的混合模型中，因原地状态更新会覆盖兄弟分支所需的父状态，迫使快照式验证器逐节点克隆大状态，挤占 KV 与前缀缓存。TreeStack 提出无快照的精确循环树验证器：采用 Ershov-Last 调度使活跃辅助状态槽达到对数下界，跨所有循环层共享栈，配合无快照短卷积与融合跨层状态提交；在共享批预算下用 Target-Only 验证使期望收益可加，并用 LexTopK 在单个 GPU block 内确定性选出祖先闭合子树。在 SGLang 上实现，将每请求循环验证内存降低 28×–70×，扩展 KV 与前缀缓存容量，并持续优于同宽度的逐节点快照验证。

#### 8. [Extracting a Bit More from Microscaling Formats](https://arxiv.org/abs/2612.45276) （从 Microscaling 格式中再榨取一点：MXpand(4,6) 权重格式）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 7.35
- **内容介绍**: MXpand(4,6) 是一种权重格式，利用 AMD MI355X GPU 上 MXFP4 与 MXFP6 峰值吞吐相同以及 LLM 权重组仅使用部分 E8M0 缩放范围的特点，用可用缩放位在 FP6 格点派生的 4 位码本间选择，保持 4.25 BPV 的紧凑存储，并将 4 位索引解包为 FP6 操作数用原生 MXFP6 算术执行。通过格点约束搜索构建码本，结合 GPTQ 等离线量化方法评估组级码本与缩放选择。在 MI355X 上实现 Llama 3.1 405B 单 GPU 执行，输出吞吐达优化双 GPU FP8 参考的 1.74 倍。

#### 9. [FlashAdapter-KV: Post-Training Cross-Layer Latent Indexing for SSD-Based Sparse Attention Serving](https://arxiv.org/abs/2612.39343) （FlashAdapter-KV：面向 SSD 稀疏注意力服务的训练后跨层潜在索引）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.35
- **内容介绍**: 针对 KV 缓存超出 HBM 后卸载到 NVMe SSD 时，同层稀疏选择器会把 SSD 读延迟暴露在解码关键路径上的问题，FlashAdapter-KV 提出训练后跨层潜在索引：采用保留头结构的跨 M 层组共享 INT4 锚点键、零初始化 Pre-RoPE 有符号 w=4 软探针池化、Complex RRR 预热单层图 Mass-KL 蒸馏（50M token，主干冻结），以及无 GIL 的 4 KiB 异步 O_DIRECT SSD 引擎（io_uring/KAIO）。在冻结的 Qwen3-8B 上维持 18.0 B/tok/layer 的常驻索引预算，将 32K MK3 恢复至 90.0%/92.0%，RULER-128K 达 68.77%，32K Long-CoT AIME 匹配全 KV，128K B=32 解码达 81.38 tok/s。

#### 10. [SpliceServe: Making Position-Independent KV Caching Pay Off for Concurrent Reasoning](https://arxiv.org/abs/2612.45125) （SpliceServe：让位置无关 KV 缓存并发推理真正获益）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.27
- **内容介绍**: SpliceServe 针对并发长推理中检索文档重复但前缀缓存命中率低的问题，改进位置无关缓存（PIC）的实用化。它将修复计算按层组切片并与解码步骤交错，避免分块重读权重导致解码停顿；单 GPU 副本共享主机内存 KV 缓存，每节点每文档仅预计算一次。控制器基于模型-GPU 时序剖面权衡修复成本与前缀节省，动态选择 PIC 或前缀缓存并适应负载。在 H20 上五个推理模型（8B-235B）上，稠密模型吞吐达 SGLang 主机内存前缀缓存的 1.60-3.00 倍，MoE 模型 1.19-1.43 倍，同时解码暂停 90 分位保持在 0.109-0.223 秒。

#### 11. [FastRSI Technical Report: Fast, Non-Intrusive Recursive Self-Improvement on Production Inference Engines](https://arxiv.org/abs/2612.45300) （FastRSI 技术报告：生产推理引擎上的快速非侵入式递归自改进）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 7.2
- **内容介绍**: FastRSI 提出一种可移除的闭环优化系统，用于未修改的生产推理引擎，通过五方法适配器实现无分支集成。其运行时替换引擎代际（调度器、内存池、捕获图）而非工作进程，在 SGLang 压力测试中重建代际仅需 4.4-8.8 秒，511GB MoE 上为 13.6-30.2 秒；不兼容编辑使用工作组替换并预 CUDA 暂存与权重库复用。内部性能模型 RevaFX 在虚拟时钟上重放未修改的 Python 调度器，结合 FX 容量检查与候选排序。新上游进程零依赖认证提升产物。在 DeepSeek-V4.1-Flash 等模型上达到 2.26 倍吞吐。

#### 12. [Efficient Serving of LLM Agents on MoE Models](https://arxiv.org/abs/2612.44757) （MoE 模型上 LLM Agent 的高效服务）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 7.2
- **内容介绍**: 针对 Agent 工作流在 MoE 模型上服务时专家数据移动瓶颈与高层工作流行为割裂的问题，论文提出 slice 抽象，表示请求在 Agent 工作流中的角色，并发现每个 slice 偏好激活特定专家块。系统在生成前已知请求的 slice，因此按 slice 而非请求进行调度，将每个 slice 导向专用 GPU 池以提高专家局部性，并提前预置专家工作集，支持 HBM+CPU DRAM 卸载与多 GPU 场景。在 SGLang 中实现，相同 TBT 预算下解码吞吐提升最高 1.40 倍（专家并行）、1.45 倍（CPU DRAM 卸载）和 1.39 倍（单 GPU）。

#### 13. [KV-Kashin: Codebook-Free Two-Bit KV-Cache Compression](https://arxiv.org/abs/2612.44913) （KV-Kashin：无码本的两比特 KV 缓存压缩）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 7.2
- **内容介绍**: 现有 2-bit KV key 量化器要么在白噪声假设下选旋转导致困难检索任务急剧退化，要么依赖向量量化码本增加解码查表开销。KV-Kashin 提出无解码查表的 2-bit key 量化器：将每个 key 表示为两个符号向量加打包标量增益，在固定随机 DCT 基下实现 2.125 bit/元素（d=128），结合查询加权的符号精化编码器与按量化器实测注意力加权误差拟合的闭式逐头变换更新。在单张 H200 的 SGLang 服务中，KV 容量相对 BF16 扩大 6.9×，端到端吞吐提升至 1.3×，冷启动满批稳态解码加速 1.35×（最高 2.26×），32K WikiText-2 困惑度为 2-bit 方法最低，RULER-13 领先所有变换基线 7 分以上。

#### 14. [Gumbo: Gumbel Optimized High-Temperature Speculative Sampling](https://arxiv.org/abs/2612.44440) （Gumbo：面向高温采样的 Gumbel 优化投机采样）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.2
- **内容介绍**: 针对 EAGLE 等动态草稿树在高温采样下因贪心草稿导致接受率下降的问题，Gumbo 提出基于 Gumbel 分数的草稿树扩展与重排序方法，仅需 O(|V|) 计算即可实现无偏分布校正，避免朴素方法 O(|V|^k) 的不可行开销。Gumbo 具有草稿器无关性，验证阶段无需草稿分布，并推广了无通信耦合与 Gumbel 采样理论。实验表明其在高温度设置下提升平均接受长度与加速比。

#### 15. [Knock! Knock! Nobody Home: KV Pages Evicted for Good, Revealing Only Length](https://arxiv.org/abs/2612.43371) （Knock! Knock! Nobody Home：KV 页被永久驱逐，仅暴露长度）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.13
- **内容介绍**: 论文指出 KV 驱逐方法常以保留 token 数比较，但服务系统按固定大小页回收内存。作者证明：若页的驱逐分数仅由该页自身的 key 计算，则固定容量下的在线决策与全知 hindsight 策略保留完全相同的集合，因此每次决策都是终局，被驱逐页可立即归还分配器且无需拷贝。基于此对 14 种驱逐分数分类，并在 1.7B–8B 三个模型上测量：查询相关分数在线决策损失高达 46.15 个准确率点，而页分数最多 1.54。EvictOnce 以 368 行 Python 接入 vLLM，无新内核与新内存布局，关闭驱逐时逐 token 复现原版，相同 KV 内存下可运行 1.45–1.68× 请求数，输出吞吐提升 1.17–1.39×。

#### 16. [Obscura: Reshaping MoE Computation with Hidden Communication](https://arxiv.org/abs/2612.44469) （Obscura：以隐藏通信重塑 MoE 计算）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 7.13
- **内容介绍**: Obscura 观察到 MoE 流水线执行中残余负载不均衡导致的计算尾部会暴露通信气泡，进而利用隐藏通信进行跨服务器专家复制而不延长关键路径。该系统基于执行反馈推导通信预算，动态重平衡专家计算并隐藏新增通信。在 64 张 H20 GPU 上，64 路专家并行下算法带宽较 MoonEP 提升最高 19.6%，完整预填充首 token 时间降低 13.2%，集成 Megatron-LM 后 rank 级偏斜降低 22.4%，训练迭代时间减少 6.0%。

#### 17. [[ggml-org/llama.cpp Release] b13791](https://github.com/ggml-org/llama.cpp/releases/tag/b13791) （llama.cpp 修复 SWA 缓存槽位恢复时窗口外单元被回收的问题）
- **来源**: GitHub llama.cpp | **方向**: KV Cache 与长上下文优化 | **评分**: 7.07
- **内容介绍**: llama.cpp 在启用 --swa-full 时，滑动窗口注意力缓存虽为全尺寸，但 find_slot 仍会回收窗口外的单元，且 state_write 会跳过这些单元，导致恢复的槽位若偏离窗口过深则需完全重新处理。本次提交新增 swa_keep_all 标志，在 find_slot 的两条回收路径和 state_write 中检查该标志，保留所有 SWA 单元。注意力掩码不变。新增服务器测试验证：在 64 token 窗口下，恢复的槽位可复用窗口外的前缀。该修复提升了 SWA 模型在槽位保存/恢复场景下的前缀复用效率，减少重复计算。

#### 18. [WicketKV: Coordinating KV Cache I/O and GPU Admission in LLM Serving](https://arxiv.org/abs/2612.39579) （WicketKV：协调 KV Cache I/O 与 GPU 准入的 LLM 服务系统）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.05
- **内容介绍**: 分层 KV Cache 中从 SSD 取回 KV 可能慢于重计算，SGLang 的超时重计算仍可能取回随后被丢弃的页面，且及时取回的页面也可能在使用前被驱逐。WicketKV 提出控制平面协调存储 I/O 与 GPU 准入：Page Lifecycle Ledger 区分传输丢弃与使用前驱逐，仅在观察到驱逐后推进就绪请求，并按紧急请求等待时间限制推进；StreamRelease 在读取威胁截止时间且重计算更快时跨张量并行 rank 协调提前停止，保留最长连续前缀；后台写分块以让读穿插。在 Llama 3.1 8B + SATA SSD 上提升平均 TTFT 目标达成率。

#### 19. [DSparse: Long-Context KV Retrieval for Parallel Speculative Decoding](https://arxiv.org/abs/2612.45354) （DSparse：面向并行投机解码的长上下文 KV 检索）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.05
- **内容介绍**: 针对并行投机草稿器在长序列下缓存全部隐藏状态代价高昂、局部窗口又丢失早期重复段落的问题，DSparse 利用目标模型现有 KV 缓存进行稀疏检索：离线选取四个注意力头定位连续 KV 片段，对齐旋转位置后每轮最多检索 32 个条目与局部上下文联合注意力。在三个目标模型、六个长上下文与 Agent 基准上，贪心平均接受长度较 DFlash 2 提升 14.9%-21.2%，单请求解码加速 11.5%-19.2%。

#### 20. [FloodGate: Request Reordering and Throttled Admission for Offline LLM Batch Inference](https://arxiv.org/abs/2612.43420) （FloodGate：离线 LLM 批量推理的请求重排与限流准入）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.98
- **内容介绍**: 离线 LLM 批量任务（合成数据生成、评估、蒸馏）一次性提交所有请求且只关心吞吐，但 vLLM 等引擎沿用在线服务的 FCFS 准入、延迟调优参数和 KV 溢出后才抢占，导致稀疏纯解码步算术强度极低，且反应式抢占浪费高达 20.8% 的已调度工作用于重计算被驱逐 KV。FloodGate 利用全工作负载先验知识：闭式规则设定批大小（距最优约 1%），优先准入长解码请求使每步混合 prefill 与 decode，并增加准入门 E 在缓存溢出前限制已准入请求的 KV 占用。在 ShareGPT + Llama-3.1-8B + A100 上端到端快 17.8%，KV 重计算减少 83%。

#### 21. [The Convexity Law of Prefix Caching: The Price of Prefix-Closure, Throughput-Tail-Latency Tradeoffs, and Competitive Eviction](https://arxiv.org/abs/2612.43476) （前缀缓存的凸性定律：前缀闭包代价、吞吐-尾延迟权衡与竞争性驱逐）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.98
- **内容介绍**: 本文针对 LLM 前缀缓存中缺失后缀重计算代价随深度递增的凸性，形式化定义了前缀闭包代价，并证明即使离线最优 oracle 也无法避免 Theta(1+rho(L)) 的最坏情况惩罚。进一步提出凹尾守恒定律，揭示均匀尾驱逐在最小化最大首次返回代价与最大化总计算量之间的权衡，并给出 Radix-LRU 等策略的竞争比下界及自适应 Prefix-Landlord 算法的竞争性保证。该工作为前缀缓存驱逐策略设计提供了严格理论指导。

#### 22. [Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention](https://arxiv.org/abs/2612.44477) （检索层：基于稀疏注意力的快速端到端检索）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.98
- **内容介绍**: 针对标准 RAG 需预填充大量检索文本、增加上下文长度并拖慢生成的问题，Retrieval Layers 提出可端到端学习的稀疏交叉注意力层，在潜空间直接查找外部文本，而非将检索内容预填充进上下文。该层可低成本后训练集成到现有模型。作者将其插入 Qwen3-4B 并经 SFT/RL 微调得到 ReLay-LM，在多跳 QA 基准上准确率高于原始模型和后训练 RAG，同时将每查询首 token 时间降低 3 倍以上，并在长对话回忆上表现强劲。

#### 23. [[ggml-org/llama.cpp Release] b13789](https://github.com/ggml-org/llama.cpp/releases/tag/b13789) （llama.cpp 修复 K-shift 时重复应用 RoPE 幅度因子的问题）
- **来源**: GitHub llama.cpp | **方向**: KV Cache 与长上下文优化 | **评分**: 6.92
- **内容介绍**: llama.cpp 修复了 K-shift 操作中重复应用 RoPE 幅度因子的问题。缓存的 K 已携带首次 RoPE 的 attn_factor 和 YaRN mscale，但 build_rope_shift 再次传入相同因子，导致每次移位都额外缩放保留的键（N 次移位后变为 mscale^(N+1)）。修复后传入使移位成为纯旋转的因子。--kv-shift 测试在 YaRN 下运行，未修复时 242/246 用例失败。该修复保证了长上下文 KV 移位时的数值正确性。

#### 24. [FastLoop: Accelerating Inference of Looped Language Models](https://arxiv.org/abs/2612.43564) （FastLoop：加速循环语言模型推理）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.9
- **内容介绍**: FastLoop 是面向循环语言模型的免训练推理库，提供 CUDA 引擎及 llama.cpp/MLX 移植。它并行执行连续 token 的循环、仅为近期 token 保留每循环缓存、并用单循环预填充提示。并行解码器在精确算术下可证明与顺序解码输出一致（贪心与 top-p 均适用），两项缓存捷径为近似但经下游任务验证。在 Dory1.0-4B 上，四循环解码速度提升超 2 倍且内存接近单循环，推理、指令跟随、长上下文与 Agent 基准无显著精度损失。

#### 25. [Profiling Batch-1 Serving for a Frozen 552B Sparse MoE: Bandwidth Walls, Limits of Linear Reconstruction, and Geometry-Aware Approximations](https://arxiv.org/abs/2612.38926) （冻结 552B 稀疏 MoE 的 Batch-1 服务剖析：带宽墙、线性重建极限与几何感知近似）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 6.9
- **内容介绍**: 该工作剖析冻结 552B 稀疏 MoE 在冷提示、慢尾吞吐约束（一秒提交窗口 p05）下的 batch-1 单会话服务。在双路 DDR4 主机（448 GiB RAM）、两块 Tesla P40 与 1 GbE 外部表服务器上，预注册证伪实验给出三点发现：批量 TCP 将外部表取数延迟从 129.7 降至 0.685 ms/token，p05 解码从 3.95 提升至 11.49 tok/s 且零比特差异；即使 100% oracle 接受，宽度 8 验证的插值内部时钟 p05 仅达 16.49 tok/s（日语）与 16.04 tok/s（代码），平均轮次读取 7.225 与 13.275 GB，128 token 追赶预填充需 10.07–10.29 秒，epoch 成员关系使索引器加速 14.5–16.3 倍，而 BF16 门融合增加 GPU 等待；零读取岭回归未通过预注册门槛（第 20、32 层残差比 0.8869–0.9662），独立剪枝因果电路落后于更强等读取基线；压缩状态恢复达代码 KL 0.0486（125/128 top-1），LogSumExp 梯度面将第 20 层全身体时间降低 15.1–28.5% 但未通过严格输出一致性（492/512 固定位置 top-1、141/256 自由生成匹配）。

#### 26. [Shallow-Recompute, Deep-Offload: The Telescoping Value Law and Contiguous Split Architecture for Multi-Tier LLM Prefix Caching](https://arxiv.org/abs/2612.43473) （浅层重算、深层卸载：多层 LLM 前缀缓存的可伸缩价值定律与连续分割架构）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.83
- **内容介绍**: 针对多层 KV 缓存（HBM、DRAM/RDMA、NVMe SSD）中统一卸载策略对浅层与深层块一视同仁的问题，论文在深度线性 prefill 成本模型下证明盲目 Tier-2 卸载的负效用和单层 Landlord 的过度保护。提出精确 K 层可伸缩价值分解，建立倒置层特化，并设计 Contiguous Depth-Split：HBM 保持 100% 原生前缀闭包，Tier-2 并行服务单一连续深层段，GPU 浅层重算，无需自定义注意力内核。证明离线等价性、离散极小极大重叠支配及 K 层需求分页界。

#### 27. [FreeInference: Serving Agents, with Agents, for Free](https://arxiv.org/abs/2612.43282) （FreeInference：用 Agent 服务 Agent 的免费推理平台）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.83
- **内容介绍**: FreeInference 是一个免费公共推理服务，已处理超 1900 万请求和约 2 万亿 token，仅由三名兼职维护者运营。其核心 HybridInference 网关结合本地推理引擎与弹性外部算力，并采用简化系统设计与 AI 辅助开发运维。生产测量揭示 Agent 负载特征：编码请求中位未缓存输入量与 API 请求相当，但预填充突发常短于引擎初始化时间。该工作开源了服务软件与匿名生产负载，为推理系统研究提供可观测平台。

#### 28. [WIDE: In-Cache Decompression for High-Bandwidth Weight Delivery in LLM Decoding](https://arxiv.org/abs/2612.43237) （WIDE：面向 LLM 解码高带宽权重交付的缓存内解压缩）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.83
- **内容介绍**: 权重压缩减少 DRAM 流量，但可能将带宽瓶颈转移到矩阵引擎。针对 AQLM 双码本配置（128 位索引展开为 1,024 位 FP16 权重），WIDE 提出分布式权重交付引擎：四组末级缓存 bank 使用位并行数字存内计算（DCIM）为独立矩阵加速器重建权重，每条 lane 在 SRAM 感测接口开始两个码字相加并本地传播进位；离线编译器配对输出行，使 bank 经固定路径供给两个输出列，仅需重排完成输出。在行为级 SRAM 接口下，三级 RTL 每周期维持 64 个 FP16 权重，是单列 Vortex 查找优先路径的两倍。在五种提示长度、batch 8–16 的周期模拟中优于 Vortex 自动调度（batch 1–7 落后）；batch 16、1,024 提示 token 且 MAC 数相同时，Llama 2 7B 与 Mistral 7B 建模解码加速分别为 1.70 倍和 1.80 倍，Llama 2 每步能耗降低 14.04%。

#### 29. [[ggml-org/llama.cpp Release] b13774](https://github.com/ggml-org/llama.cpp/releases/tag/b13774) （llama.cpp 为 Hexagon 后端二进制算子增加置换 src0/dst 支持）
- **来源**: GitHub llama.cpp | **方向**: 异构硬件与端侧推理 | **评分**: 6.77
- **内容介绍**: llama.cpp 为 Hexagon 后端二进制算子增加了对置换 src0/dst 的支持，同时 OpenCL 对非连续 src0 使用通用内核，测试中派生原地操作并增加更多置换用例。此外修复了 hex-kparams 中二进制算子求解器的 dim2 连续性检查，并在算子融合中拒绝置换和不匹配布局的张量。该改进提升了 Hexagon NPU 上非连续张量运算的正确性与覆盖范围，对端侧推理的算子完备性有积极意义。

#### 30. [Revisiting Execution and Persistence Granularity for Hybrid LLM Prefill](https://arxiv.org/abs/2612.44169) （重新审视混合 LLM Prefill 的执行与持久化粒度）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.76
- **内容介绍**: 针对 PCIe-only GPU 集群上混合模型（含循环状态与稀疏注意力）的 prefill 优化，现有动态分块方法基于稠密自注意力成本建模，且将执行分块与循环状态检查点耦合，导致状态缓存压力增大、可复用前缀被驱逐。论文提出双时间尺度调度器，解耦执行粒度与状态持久化粒度：快速负载感知控制器选择执行分块，慢速检查点步长控制器管理循环状态持久化。在 SGLang 中于 8-GPU PCIe 集群上服务稠密模型 Qwen2.5-14B 和 MoE 模型 GLM-5.3-Flash 进行验证。

#### 31. [SMCCL: Multi-Rank NCCL on a Single GPU](https://arxiv.org/abs/2612.43155) （SMCCL：单 GPU 上的多 Rank NCCL）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 6.76
- **内容介绍**: SMCCL 在单 GPU 上原样运行 NCCL 的算法、原语与协议，解决分布式 GPU 代码测试需多卡的问题。每个 rank 分配一组 SM，主机 shim 替换 NCCL 初始化、拓扑、传输与启动代码，rank 间连接器为 GPU 全局内存缓冲区。支持三种模式：所有 rank 一个协作内核、每 rank 一个 green context、每 rank 一进程配合 CUDA MPS；实现 ncclCommSplit 与 group 调用，NCCL API 层可原样运行应用代码与 nccl-tests。因设备代码与 NCCL 相同，归约顺序一致。用 1,142 个集合测试用例、全部 12 种数据类型与 5 种归约算子验证；单 B200 8 通道下带宽接近双 B200 NCCL 的百分之几以内，每 rank 一进程时 8 字节 all-reduce 为 7.8 微秒（NCCL 为 13.2 微秒）。案例研究在单 GPU 上以 16 rank、2 节点训练 GPT 模型。

#### 32. [Thrashing in the KV Cache: Load Control for Multi-Agent LLM Serving](https://arxiv.org/abs/2612.45137) （KV Cache 抖动：多 Agent LLM 服务的负载控制）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.68
- **内容介绍**: 针对多 Agent 任务中 KV Cache 压力导致的抖动问题，本文比较了在未修改 vLLM 上的四种调控手段，包括按调用优先级重排和准入控制。关键洞察在于任务等待位置的影响：进行中的任务持有 KV Cache 且最终调用需要更多，而客户端等待的任务不占缓存。提出 Cardea，根据 KV Cache 大小和每个任务的 KV 占用上限来限制进行中的任务数。该工作为多 Agent 负载下的 KV Cache 管理提供了系统性的负载控制方案，有助于减少抢占与重计算。

#### 33. [QUESO: Storage-Assisted Quantization Error Compensation for On-Device LLM Inference](https://arxiv.org/abs/2612.44512) （QUESO：面向端侧 LLM 推理的存储辅助量化误差补偿）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.68
- **内容介绍**: 端侧 LLM 推理受限于统一内存容量与带宽，低比特量化精度损失大，而现有残差补偿方法需常驻内存或从主机内存读取，不适合边缘设备。QUESO 首次利用存储设备补偿量化误差：将残差存入存储层，并在多 token 处理（如投机解码、扩散 LLM）使解码不再完全受内存带宽限制时，利用空闲时间预取残差。系统集成低精度残差量化、自适应精度选择和优化 GPU GEMM 内核。在投机解码下平均仅增加约 5% 吞吐开销，在块扩散下几乎无开销，显著恢复低比特量化精度。

#### 34. [Plait: Keeping LLM Inference Alive Across Accelerator Vendors and Pipeline Layouts](https://arxiv.org/abs/2612.43396) （Plait：跨加速器厂商与流水线布局保持 LLM 推理存活）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.68
- **内容介绍**: Plait 探索当工作节点故障且备用加速器来自不同厂商时，同一请求能否继续生成。它把输入阶段的远程检查点与采样阶段的本地撤销镜像配对，均指向最后发布给调度器的 token，使替换节点可按层恢复注意力与循环状态，即使流水线边界移动。在双机 BF16 Qwen3.5-35B-A3B 流水线上，于第 12 个 token 后杀死 RTX 3090 工作节点，由 T-Head 真武 810E 接管其 8 层；另一次运行还从存活加速器接管 4 层，切分从 8/32 变为 12/28，原请求均以单 token 步恢复。原切分下三次受保护运行与无中断生成的 28 个 token ID 完全一致；从 kill 信号到下一 token 的中位时间为 4.71 s（状态传输）对比 33.26 s（重启），但正常解码时每 token 间隔中位数从 96 ms 升至 396 ms。

#### 35. [Slower Where It Counts: Layer-Selective FlashAttention Under a Fixed Time Budget](https://arxiv.org/abs/2612.44163) （在关键处放慢：固定时间预算下的层选择性 FlashAttention）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 6.68
- **内容介绍**: 该工作研究 bfloat16 训练中 FlashAttention 与 PyTorch Math 后端的取舍：FlashAttention 吞吐更高，但 Math 的梯度可能更接近 FP32 参考。作者发现并非所有层都适合 FlashAttention，在 Pythia-410M 上仅最后三层使用 Math 即可在相同时间内优于统一后端；而在 SmolLM2-360M 上同样切换却提高损失。注意力内部局部梯度误差无法预测哪些检查点受益；在 12 个检查点中，softmax 前绝对注意力分数最高的 5 个在 FlashAttention 下损失增幅最大。降低 Pythia-410M 最后三层的这些分数几乎弥合了后端在全模型梯度对齐上的差距。作者用梯度对齐识别层，并设置峰值分数阈值以在新检查点上复用该放置；排除 Phi 家族校准后，单次前向扫描推荐切换 Phi-2 最后三层，在匹配时间下混合运行即使最差也优于任一单一后端，全模型训练与 LoRA 均如此。

#### 36. [PCLI: A Progressively Compensated Linear Indexer for Sparse Attention](https://arxiv.org/abs/2612.41318) （PCLI：面向稀疏注意力的渐进补偿线性索引器）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.68
- **内容介绍**: 针对多头稀疏注意力中线性索引器筛选长前缀时丢弃键导致最终打分器信息损失的问题，PCLI 利用早期候选估计各头激活率，其渐进变体 PCLI† 按对成对分数差异的估计贡献顺序恢复非线性项，并延迟部分项至候选池收缩后，使更多键获得完整分数。在 GLM-5.3 固定轨迹 prefill 回放中，将相同头分两轮且索引工作量相等，156 个输入上注意力输出相对误差全部降低，prompt 平均误差降 8.57%，agent 历史降 7.49%；在 DeepSeek-V3.2 的 LongBench v2 上，初始扫描是漏键主因，将首轮池从 24,576 扩至 32,768 键可在更少索引乘积下获得更低误差。

#### 37. [LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex](https://arxiv.org/abs/2612.44721) （LLaDA3.0-Live：实时全双工语音对话模型）
- **来源**: HF Papers ↑33 / arXiv | **方向**: 推理系统综合架构 | **评分**: 6.61
- **内容介绍**: LLaDA3.0-Live 是一个开源全双工语音到语音模型，集成流式音频编码器、7.9B MoE 语言主干（激活 1.3B）和流式音频解码器。为降低延迟，Thinker 在共享主干上联合优化自回归与块扩散目标以实现自投机解码，Talker 首帧延迟约 10ms。模型在对话动态基准上得分 94.3，中断与恢复延迟分别为 600ms 和 990ms。该工作主要聚焦于语音交互模型架构与解码策略，而非通用推理基础设施。

#### 38. [coManager: Coordinating Heterogeneous Workloads through SLO-Driven GPU API Gating](https://arxiv.org/abs/2612.44240) （coManager：通过 SLO 驱动的 GPU API 门控协调异构工作负载）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.61
- **内容介绍**: 针对边缘服务器与工作站 GPU 需并发执行 AI 推理、图形渲染、图像生成等异构负载，而现有软件栈假设独占访问导致严重资源争用的问题，coManager 提出通过用户态 GPU API 门控实现 SLO 驱动调度的 GPU 资源管理器。它利用应用级 SLO 反馈协调并发工作负载的 GPU 提交，无需合并到单一运行时或修改 GPU 驱动：当前台延迟余量充足时保持并发共享，余量低于安全边际时临时限制竞争提交，并随争用变化自适应共享，同时利用空闲期执行后台工作。

#### 39. [[ggml-org/llama.cpp Release] b13792](https://github.com/ggml-org/llama.cpp/releases/tag/b13792) （llama.cpp 修复 Intel GPU 上 OpenCL Flash Attention 在上下文≥2048 时的错误）
- **来源**: GitHub llama.cpp | **方向**: 高性能算子与图编译 | **评分**: 6.55
- **内容介绍**: llama.cpp 提交修复了 Intel GPU 上 OpenCL 后端 Flash Attention 在上下文长度达到 2048 或以上时出现的错误。该问题影响长上下文推理的正确性，修复后确保了 OpenCL 路径在长序列下的稳定运行。虽然改动范围较小，但对使用 Intel GPU 进行长上下文推理的用户具有实际意义，属于特定硬件后端的算子正确性修复。

#### 40. [Vulformer: Memory-Adaptive LLM Inference through Joint Buffer Resizing and CPU-GPU Execution](https://arxiv.org/abs/2612.43328) （Vulformer：通过联合缓冲区调整与 CPU-GPU 执行实现内存自适应 LLM 推理）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.53
- **内容介绍**: 针对商品 GPU 上 LLM 推理中 KV Cache 与计算工作区对显存需求动态变化的问题，现有 VMM 和逐页物理迁移方案受限。Vulformer 提出内存自适应架构，通过物理迁移可变大小连续缓冲区动态调整 KV Cache 与计算工作区，不依赖应用控制 VMM 或分页组织，使执行宽度适应可用内存；通过保护未完成执行权所需内存区域，支持独立推理继续时重配置缓冲区。显存不足时可将单层 KV Cache 降级到主机内存，由 CPU 执行对应注意力计算，并支持跨独立请求的乱序层执行以维持 GPU 利用率。在 Vulkan 推理引擎中实现，跨两家厂商 GPU 验证。

#### 41. [Characterizing and Exploiting Dispatch Regimes in Heterogeneous On-Device LLM Inference](https://arxiv.org/abs/2612.44062) （异构端侧 LLM 推理中的调度机制刻画与利用）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.53
- **内容介绍**: 针对机器人等嵌入式异构平台（Jetson AGX Orin、x86+NPU）上 LLM 请求应分配给哪个处理器的问题，作者刻画了决定执行路径的关键信息，并提出基于离线映射表的 regime-aware 调度器：仅在输出长度可能影响路径时才预测输出长度。实验表明，仅凭能耗-延迟偏好即可在 67% 的案例中确定路径；四个长度组合的 profile 已能排除这些案例，并在 1% 最优误差内保留所有无固定路径的案例。在 trace 评估中，总成本控制在逐请求最优的约 3.6% 以内，优于最佳固定路径的 8.7%。

#### 42. [Trading Off Autonomy and Learning with Adaptive LLM Cascades](https://arxiv.org/abs/2612.45373) （自适应 LLM 级联中自主性与学习的权衡）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.53
- **内容介绍**: 该工作提出在线部署中的自适应级联系统：大教师模型与小学生在查询流中协作，路由器决定每个查询是否需要教师。每当查询教师时，系统持续更新路由器并从教师蒸馏到学生，形成路由器与学生均不断适应的非平稳系统，在整体性能与小模型自主性（反映计算隐私）之间权衡。作者将路由建模为上下文赌博机问题，并在多种非平稳数据流分布上实验，证明该方法有效，且即使无法访问教师 logits（即 API 模型场景），也能平衡竞争激励，显著推进 LLM 服务的帕累托效率。

#### 43. [You Can't Read My Mind: Non-interactive Secure Autoregressive LLM Inference](https://arxiv.org/abs/2612.43682) （You Can't Read My Mind：非交互式安全自回归 LLM 推理）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.31
- **内容介绍**: 针对 FHE 下自回归 LLM 推理中逐 token 生成需做昂贵词表级操作、近似 token 选择引入语义错误的问题，TELEX 提出非交互式框架：服务器在密文上完成推理，轻量客户端模型利用返回的推理潜变量在本地生成答案，从而把依赖词表的操作移出 FHE 求值。固定长度潜空间推理将加密解码从 GSM8K-Aug 平均 26.7 步降至 5 步；并提出布局兼容的 KV 缓存解码算法，高效复用 prefill KV 缓存而无需重打包，显著加速 FHE 解码阶段。

#### 44. [QRPE: Taming Quantization Errors via Quantization-guided Relative Prompt Evolution](https://arxiv.org/abs/2612.44586) （QRPE：以量化引导的相对提示进化驯服量化误差）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.31
- **内容介绍**: 针对 PTQ 中激活异常值导致精度下降且静态校准数据难以捕捉量化敏感特征的问题，QRPE 提出免训练框架，通过量化损失作为奖励信号，利用自然语言反馈进化生成提示，合成“量化友好”的校准数据。在 Qwen3-8B 上，INT4 量化下平均精度较 GPTQ 提升 1.19 分、较 FAQ 提升 0.62 分，并验证了跨量化器泛化性。该方法为低比特部署提供了一种无需标签的校准数据增强思路。

#### 45. [mdx-MaaS: A Scalable AI Inference Service on the Academic Cloud mdx](https://arxiv.org/abs/2612.44181) （mdx-MaaS：学术云 mdx 上的可扩展 AI 推理服务）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.24
- **内容介绍**: 面向大学与国家计算中心自建 LLM 推理服务的需求，mdx-MaaS 在虚拟化学术 IaaS 云 mdx 上构建开放权重模型即服务平台。系统在 Kubernetes 上运行 vLLM 和 llama.cpp，结合 Knative 缩容到零与 VM 层，提供 OpenAI/Anthropic 兼容 API、批处理层、GakuNin 学术身份登录的聊天界面、按 key 并发限制，并将请求日志与 vLLM OpenTelemetry span 及每 GPU 计数器关联。基于 13 周生产窗口（211 万请求、59 亿 token、32 用户）分析发现：流量以程序化为主（脚本占 70-96%），长请求受解码及 120 秒后排队与冷启动主导，KV 缓存压力与抢占集中在单一高负载模型。

#### 46. [Same Text, Different Cache: Characterizing KV Cache Interventions in LLM Agents](https://arxiv.org/abs/2612.44916) （Same Text, Different Cache：LLM Agent 中 KV 缓存干预的刻画）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.24
- **内容介绍**: LLM Agent 的上下文随每次工具响应增长，服务系统可通过从 KV 缓存中移除已被 agent 处理过的响应来释放内存，但 agent 自身消息的缓存条目仍依赖被移除内容。作者提出重放单次 LLM 调用并改变缓存内容的方法，在三个开源模型与编码/搜索基准上测量 agent 下一步动作的变化：移除最多 81.4% 上下文时，动作改变比移除全部历史消息至少少 83.7%；当缓存后续被驱逐时，仅从剩余上下文重算首 token 比从完整上下文重算快最多 12.7 倍，且动作改变至少少 84.9%。作者将其作为未来 Agent 缓存管理研究的协议提出。

#### 47. [[ggml-org/llama.cpp Release] b13782](https://github.com/ggml-org/llama.cpp/releases/tag/b13782) （llama.cpp b13782：Metal 后端基于归档扫描日志重建并评分 fa-vec 表）
- **来源**: GitHub llama.cpp | **方向**: 高性能算子与图编译 | **评分**: 6.03
- **内容介绍**: llama.cpp 的一次常规发布，主要改动是 Metal 后端根据归档的 sweep 日志重建并重新评分 fa-vec（FlashAttention 向量化）查找表，用于在 Apple Silicon 上为不同头维度/序列长度选择更优的注意力内核配置。属于算子参数表维护与调优数据更新，未引入新的内核算法或系统架构变化，对端侧 Metal 推理性能有边际收益。

#### 48. [OmniRUA: A Unified Model for Real-Time and Full-Duplex Robot-Use Agents](https://arxiv.org/abs/2612.45239) （OmniRUA：面向实时全双工机器人使用代理的统一模型）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 5.94
- **内容介绍**: OmniRUA 面向机器人代理的实时全双工交互，将连续监控、原生语音打断与有界记忆统一到混合视觉语言模型中。它用词表锚定语音桥与 token 门控适配器稳定多模态训练并保留非音频输出，采用中层早退配合异步 KV 回填解决早退跳过上层导致的 KV 不完整，并以 O(1) 分层记忆与打断回滚控制线性增长的 KV 缓存。在 12 项双语音频测试中，27B 模型在 10 dB 噪声英文指令上比外部 ASR 流水线高 13.7~27.5 分；异步回填在 B200 上将 8K token 前台 prefill 加速 3.8~5.8 倍，单卡 RTX 5090 上 9B 模型以 27~35 Hz 监控、57~85 ms 发出停机指令，六项桌面任务成功率达 86.7%~100%。

#### 49. [Weight-Generative Distillation for Efficient Semantic Filtering](https://arxiv.org/abs/2612.43837) （权重生成式蒸馏：面向高效语义过滤）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 5.72
- **内容介绍**: WGD 针对数据库语义谓词过滤中逐元组调用 LLM 或蒸馏代理模型仍需昂贵推理的问题，训练单个超网络将自然语言谓词直接映射为轻量分类器。查询时超网络一次前向生成低成本分类器，扫描整个集合输出预测，无需标注样本或参数更新。在 80 个谓词、四个语料库（平均 11,772 文档）上，WGD 分类准确率与 Transformer 交叉编码器相当（87.13% vs 87.93%），吞吐量提升数个数量级：RTX A6000 上 117.84M token/s，AMD Ryzen 7 9700X 上 28.90M token/s，分别为交叉编码器的 5,716 倍和 51,384 倍。

#### 50. [Orrery: Structure-Aware Sparse Emulation with a Zero-FP64 Tensor Core Datapath](https://arxiv.org/abs/2612.44817) （Orrery：零 FP64 张量核心数据通路的结构感知稀疏仿真）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 5.5
- **内容介绍**: Orrery 面向科学计算稀疏矩阵乘，在缺乏原生 FP64 的消费级/推理 GPU 上，通过结构感知稀疏 Ozaki-II 引擎在 INT8 Tensor Core 上恢复 FP64 精度，核心数据通路零 FP64 指令，并配合定向舍入 FP32 列误差证书保证 rel_L2 < 2e-15。在 RTX 5090/4090/3090 Ti 上较 GEMMul8 快 2.36-2.77 倍，工作空间小至 6 倍，稳态求解较 cuSPARSE CSR 快 2.18-2.50 倍。

#### 51. [SERAM: Self-Evolving Runtime Anomaly Detection for LLM Agents](https://arxiv.org/abs/2612.44287) （SERAM：面向 LLM 智能体的自演化运行时异常检测）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 4.98
- **内容介绍**: SERAM 针对 LLM 智能体多步执行中局部错误传播的问题，提出一种自演化运行时检测器。它保持 LLM 冻结，将可编辑行为图与轻量检索/评分模型耦合：行为图编码智能体行为、转移与异常规则，轻量模型处理大部分步骤，不确定样本在预算内升级至 LLM 分析。面对延迟标签，SERAM 按检索到的行为节点分组错误，修订规则或新增节点，并重训轻量模型；更新异步准备，通过验证后部署。在 StreamAD 流式基准上验证了不间断检测、验证更新与预算化推理三项部署要求。

#### 52. [Modular: Mojo Language Design: The Case for enum and union](https://www.modular.com/blog/mojo-language-design-the-case-for-enum-and-union) （Modular：Mojo 语言设计——enum 与 union 的论证）
- **来源**: Modular Blog (MAX / Mojo) | **方向**: 高性能算子与图编译 | **评分**: 3.91
- **内容介绍**: 该博客讨论 Mojo 语言中 enum 与 union 类型系统的设计考量，属于编程语言特性设计范畴，未涉及推理引擎、算子优化或系统调度等推理基础设施核心内容。
