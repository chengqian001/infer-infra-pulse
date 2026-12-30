# InferPulse 推理 Infra 每日雷达报告 (2026-12-30)

- **检索时间窗口**: `2026-12-28T10:00:00+08:00` 至 `2026-12-30T10:00:00+08:00`
- **全量相关收录**: 73 篇 | **深度精读讲解**: 4 篇

---

## 一、48 小时推理 Infra 热点全景导读

# 48 小时推理 Infra 热点全景导读（12.28–12.30）

**风向一：投机解码从“加速技巧”升级为“长上下文系统架构”。** 本期近半数论文围绕草稿模型与目标 KV 的解耦展开：LEND（9.2）让草稿层只读最近 token、借目标模型既有注意力头组读取远距 KV，4K 训练泛化至 1M，SGLang 解码加速 3.1–3.4×；Bifocal 以 O(1) 私有环形缓存 + 目标层无参选择器，128K 下私有草稿 KV 削减 99.6%；DSparse、DStream、RelaySpec、Gumbo、PEND 分别从稀疏检索、流式特征重叠、冻结草稿线性适配、高温采样正确性、并发验证五个方向补齐工程短板。循环层模型亦有 TreeStack（验证内存降 28–70×）与 ROLM（注意力流量降至 15%）呼应。

**风向二：KV Cache 压缩走向“零训练、无码本、GPU 原生”。** PinForge-QuasiQuant 揭示 Key 通道 DC 偏置（99.95%）并给出 4.48× 编解码加速；KV-Kashin 以 DCT 符号向量实现无查表 2-bit，H200 上 KV 容量扩 6.9×；CacheSplice 用低比特驻留 + 残差卸载换 3.3× 吞吐。

**风向三：调度粒度上移至“会话/程序级”，异构后端走向原生插件化。** vLLM-Router 将 Agent 会话视为程序跨轮复用前缀 KV；REDKNOT-MLA 在昇腾 950DT 上做跨前缀深度状态复用；vLLM Ascend 插件架构与 MXpand(4,6)（MI355X 单卡跑 405B，吞吐 1.74× FP8 双卡）标志国产与 AMD 生态的算子—框架协同进入深水区。

---

## 二、精选高价值论文与技术博客深度讲解 (4 篇)

### 精读 1：vLLM-Router 的 Agent 感知调度：从请求到程序的多轮推理优化
- **英文原标题**: From Requests to Programs: Agent-Aware Scheduling in vLLM-Router Dec 28, 2026 · 33 min read How vLLM-Router optimizes throughput and latency for multi-turn agent inference by balancing cluster load and reusing cached work across turns. AgentX results on NVIDIA H20-3e and Ascend 9...
- **来源 / 类型**: vLLM Official Blog (blog) | **细分方向**: 推理引擎与集群调度
- **综合评分**: 8.2 (AI 价值分: 8.8 / 热度分: 6.5)
- **原文链接**: https://blog.vllm.ai/blog/2026-12-28-vllm-router-agent-aware-scheduling

# 深度阅读报告：vLLM-Router 的 Agent 感知调度——从请求到程序的多轮推理优化

> 原文：vLLM Official Blog, 2026-12-28 · 33 min read
> 链接：https://blog.vllm.ai/blog/2026-12-28-vllm-router-agent-aware-scheduling

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：在多轮 Agent 推理中，**"95% 的 prefix cache 命中率"并不等于"低延迟"**——真正卡住首 token 的是**调度粒度错配**：路由器只按"单请求"调度，而 Agent 的工作负载天然是"多轮程序（Program）"，导致大量命中缓存的请求仍在同一副本上排队。vLLM-Router 把调度单位从 **Request 提升到 Program**，用 **Agent-Aware 准入控制 + KV 感知负载均衡 + 会话亲和 + 两级 Tokenizer 缓存** 四件套，把"复用计算"和"均衡负载"这两个原本互斥的目标统一到同一个决策框架里。

**核心问题**：Agent 会话的首次放置（first placement）会决定后续几十轮的 KV 复用位置；若多个会话在工具调用结束后同时回到同一副本，即使 100% 命中缓存，也要在该副本上排队，而其他副本算力闲置。

**核心创新手段**：
1. **Program 级调度**：用 `Program ID` 串联同一 Agent 的多轮请求，一次准入可覆盖多轮；
2. **Progress-TTL 动态保留**：用对数正态分布拟合副本的轮间间隔，按"期望净收益"决定程序在轮间保留准入资格多久（默认上限 10s）；
3. **KV 感知负载均衡**：订阅 ZeroMQ KV 事件维护近实时前缀索引，把"前缀复用收益"与"在途负载成本"折算成同一时间单位比较；
4. **两级 Tokenizer 缓存（L0/L1）**：L1 复用最长已验证前缀的 token ID，只编码新增文本；
5. **分离式 P/D 下的 Prefill Progress + Prefill Bypass**：P 侧流式上报剩余 token 数，D 侧在短后缀场景本地 prefill 绕过 P。

**硬核收益（AgentX Full 回放，DeepSeek-V4.1-Flash-1017 + DSpark 投机解码）**：

| 场景 | 关键数字 |
|---|---|
| H20-3e 共置 C128 | 平均 TTFT **15.65s vs 21.23s（快 5.58s，-26.26%）**；引擎排队 19.58s → 8.52s；总排队估算 14.14s（**-28%**）；吞吐 1,854.10 tok/s（与 0.1.15 持平 +0.14%，比 Dynamo +3.32%、SMG +3.45%） |
| H20-3e 共置 C64 | 吞吐 **1,788.05 tok/s**，比 0.1.15 **+5.51%**、Dynamo **+12.41%**、SMG **+1.50%** |
| Ascend 910C 共置 C64 | 吞吐 **994.85 tok/s**，比 0.1.15 **+25.47%**、Dynamo +5.87%、SMG +19.91%；平均 E2E **-26.45%**（52.09→38.31s），P99 **-33.39%**；TPOT 63.72ms（比 0.1.15 -30.46%） |
| H20-3e 分离式 C128 | 吞吐 **2,275.10 tok/s**（比 0.1.15 +2.28%、Dynamo +9.63%、SMG +1.27%）；平均 E2E 56.20s（比 0.1.15 -8.86%、Dynamo -19.04%、SMG -9.24%）；P 队列长度绝对差 **29.22 → 9.33（-68.1%）** |
| 前端 Tokenizer（mock 双 Rust gRPC worker） | L1 使中位前端耗时 **58–70ms → 3.2–3.5ms**，客户端中位 TTFT **-46.8%~-49.0%** |
| 匹配首轮请求（6,727 条中 1,232 条首轮） | 平均 TTFT **14.54s vs Dynamo 37.85s（-23.31s，-61.6%）** |

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 Agent 负载的四个结构性特征

原文用 AgentX 256k 的真实 trace 量化了 Agent 推理的四个"反常规"特征：

1. **超长前缀重叠**：某 256k 会话第 40 轮，131,264 个输入 token 中有 **129,408 个与上一轮前缀匹配，重叠率 98.6%**。这意味着每轮 98% 以上的 prefill 计算理论上可跳过。
2. **轮间间隔高度偏斜**：28,051 个轮间间隔中，**79.3% ≤ 10 秒**；但 **> 1 分钟的间隔只占 12.3% 的数量，却贡献了 89.2% 的总间隔时长**。这是一个典型的"短尾高频 + 长尾低频"分布——固定 TTL 必然在"过早释放导致重算"和"过久占用导致新任务排队"之间二选一。
3. **增量极短**：52.5% 的相邻顶层请求对共享 > 128,000 token；在该组内，**共享前缀之外的中位输入 token 数仅 1,600**。也就是说，绝大多数 prefill 是"1,600 个新 token + 128k 个可复用 token"。
4. **副本切换的复用损失**：会话固定在单副本时，仅 **3.1%** 的输入 token 落在本地匹配前缀之外；若在 4 个副本间轮转，该比例升至 **11.2%**（约 3.6 倍）。

### 2.2 现有系统的四重瓶颈

**瓶颈一：CPU 侧重复 Tokenization（非 GPU 瓶颈）**
引擎能复用 KV，但**每轮仍要在 CPU 上把整段长文本重新分词**。在 128 并发、128k 上下文的场景下，这是纯 CPU 浪费，直接抬高 TTFT 并限制集群吞吐。原文用两个 mock Rust gRPC worker（各返回 8 token）隔离出前端成本：中位前端耗时 58–70ms，占 TTFT 的相当比例。

**瓶颈二：请求级调度看不见"未来需求"**
工具调用让每个会话的算力需求呈**间歇性**。若路由器逐请求独立调度，在短工具调用期间副本会接满新任务；等 Agent 返回时，即使 100% 命中前缀，也要与这些新任务竞争算力和内存带宽。更糟的是：**内存压力下引擎可能驱逐 KV block，导致前缀必须重算**——此时"命中率"这个指标本身已经失真。

**瓶颈三：前缀复用 vs 副本负载的二难**
- 只按**负载（最短队列）**路由：低估重算与 KV 传输成本。在分离式 P/D 下，D 副本缺多少 KV，P 就要多传多少数据。
- 只按**最长前缀匹配**路由：把工作过度集中到单副本，把复用收益全部吃掉。
- 原文的量化：C128 下 0.1.15（一致性哈希）与 vLLM-Router 的 prefix hit rate **都接近 95%**，但 0.1.15 的引擎排队仍高达 19.58s——**命中率不是瓶颈，排队才是**。

**瓶颈四：副本切换打断 KV 复用链**
模型回复的 KV 留在解码它的副本上。切换副本即使不驱逐，也要传输或重算缺失状态。分离式 P/D 下更微妙：**P 可以每轮换，但 D 必须钉住**，否则本地 KV 复用链断裂。

### 2.3 为什么之前的方法不够好

- **vLLM-Router 0.1.15（session-based consistent hashing）**：能保证会话亲和，但**首轮放置是哈希决定的，不看容量与实时负载**；且**逐请求准入**，无法在轮间保留资格。
- **Dynamo v1.7.0（ThunderAgent admission + KV-aware routing）**：ThunderAgent 偏好"活跃程序已分配 token 最少的合格副本"，KV selector 在该副本仍合格时尊重此选择——**准入与放置耦合**，导致首轮 TTFT 高达 37.85s（vs vLLM-Router 14.54s）。另外其 P 侧 soft affinity 使 6,093 对相邻请求**全部落在同一 P**，P 队列严重不均。
- **SMG v1.15.0**：逐请求准入 + 全局 in-flight 上限 + 到达顺序排队。当达到全局上限时，**follow-up 也要重新排队等准入**，而 follow-up 占匹配请求的 5,495/6,727（约 82%）。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 总体架构：把生命周期、缓存状态、实时负载放进同一个决策

vLLM-Router 的调度决策由四条链路协同（原文 Figure 5）：

```
请求准备(复用 tokenization) → Agent-Aware 准入(找有容量+增长余量的副本)
    → KV 感知负载均衡(比较复用收益 vs 新增成本) → 会话亲和(跨轮保持放置)
```

分离式 P/D 下：**D 绑定保持不变，P 每轮可重新选择**——在不放弃 D 侧本地 KV 复用的前提下重新分配 prefill 工作。

### 3.2 Worker 集成与两级 Tokenizer 缓存

- **HTTP worker**：按需向后端请求 token IDs。
- **gRPC worker（vLLM Rust 前端）**：路由器用 `vllm-chat` 和 `vllm-tokenizer` 两个 Rust crate **本地渲染 chat template 并分词**，把 token IDs 发给 worker 推理，同时**复用于前缀匹配和重试**——省掉一次网络往返和一次冗余分词。
- **L0 缓存**：精确输入匹配，直接返回 token IDs。
- **L1 缓存**：Agent 追加工具输出后，**复用最长匹配前缀（截至已验证的 tokenizer 边界）**，只编码剩余文本。

> 关键工程细节：L1 的"已验证 tokenizer 边界"是正确性保障——BPE 类分词器在拼接处可能改变切分，必须回退到安全边界，否则 token ID 与文本不对应。

**实测**：mock 双 Rust gRPC worker 下，L1 使中位前端耗时从 58–70ms 降到 3.2–3.5ms，客户端中位 TTFT 降低 46.8%–49.0%。在 H20-3e C128 的一小时窗口内，L1 为约 **7.04 亿 token** 复用了分词结果。

### 3.3 Agent-Aware 准入控制（Program 级）

**Program 的定义**：用 `Program ID` 关联同一 Agent 的多轮请求，共享准入状态。**主 Agent 与其 subagent 可使用不同 Program ID，独立申请准入**（保留子任务并行性）。

#### 首轮准入与容量检查（三重检查）

1. **并发与负载**：全局队列开启时，每个 model pool 维护单一 pending 队列（新程序与恢复程序共用）。副本达到 active-program 上限或积压过多等待请求时，停止接纳新程序。**新程序等待时不承诺副本**，以便负载变化时重新放置。
2. **当前轮 KV**：由输入长度 + 期望输出长度估算 KV footprint，排除容量不足的副本。优先用 worker 上报的实时 KV 使用量；否则用活跃程序的逻辑分配估算。
3. **未来轮增长余量**：`增长估算 = 剩余轮数期望 × 每轮平均新增 token`。**共置模式下该余量只影响准入判断，但只对当前轮计费**——这是避免"预留过度"的关键设计。

#### 准入确认与逐轮派发

- **容量复查（Capacity recheck）**：确认准入前再查一次，防止多个程序同时抢占同一空间。共置查执行副本，分离式查 D 副本。
- **一次准入覆盖多轮**：网关仍逐请求派发。分离式下可**限制每个 D 副本的 in-flight 请求数**（从派发到 P 起计数，直到 decode 完成），D 达上限时网关扣住新请求。
- **优先级**：可优先派发 prefill 工作量小的请求；但**等待时间达到阈值后，最老的合格请求获得优先权**，防止大请求被小请求反复插队（防饥饿）。

#### 代价模型与调度决策

**批处理收益（Batching gains）**：若共置副本能装下当前轮但缺增长余量，调度器估算"更大 batch 能省多少 decode 时间"（基于 batch size 与总上下文长度）；**只有当节省覆盖新增 prefill 工作与期望重算成本时，才放宽增长检查**。分离式下，D 副本增长余量不足则直接不合格。

**动态保留（Progress-TTL）——本文最精巧的机制**：

对副本近期轮间间隔拟合**对数正态分布**，估计"下一轮在候选保留期内到达"的概率 $p(t)$，再估算"有重算风险的 token 的 prefill 时间" $T_{\text{recomp}}$ 与"对并发 decode 的影响"，以及"占用 active-program 名额的平均保留时间" $T_{\text{hold}}$：

$$\text{Expected Net Benefit}(t) = p(t)\cdot T_{\text{recomp}} - T_{\text{hold}}$$

调度器选择使期望净收益最大的保留期 $t$，默认上限 `max_acting_ttl_seconds = 10`。历史不足时**立即暂停**（保守策略）。保留期在下一轮到达或计时器到期时结束。**Progress-TTL 在共置程序调度下默认开启，也可在 D 上运行**。

> 直觉解释：这是一个"期权定价"式的决策——保留名额相当于支付 $T_{\text{hold}}$ 的"权利金"，换取以概率 $p(t)$ 避免 $T_{\text{recomp}}$ 的重算损失。对数正态拟合捕捉了 2.1 节所述的重尾分布，比固定 TTL 显著更优。

#### 继续 / 暂停 / 恢复状态机

| 状态转移 | 行为 |
|---|---|
| **保留期内继续** | 保留准入；若新轮超出 KV 预留，重新检查容量 |
| **保留期到期暂停** | 释放**逻辑容量**（物理 KV block 仍由引擎管理并负责驱逐）；下一轮重新申请准入 |
| **恢复** | 共置全局队列下**先尝试原副本**；达等待上限的程序获优先权；达连续轮次上限的程序对同优先级 peer 让位一次 |
| **完成** | 显式 end 信号在在途请求完成后清理状态；长期暂停且无 end 信号的记录也会被回收 |

### 3.4 KV 感知负载均衡

#### 跨集群 KV 追踪

- **KV 事件订阅**：通过 **ZeroMQ** 订阅 worker 的 store / evict / clear 事件，维护每个副本的**近实时前缀索引**。**事件序号出现空洞时，受影响索引失效**，同时尝试 replay——这是正确性兜底。
- **匹配规则**：用引擎的 block 与 hash 规则查询索引。匹配价值由两个因素折扣：
  - **分层 KV 缓存**：设备驻留 block 可立即复用；host memory 或外部存储需按**搬运成本折扣收益**。
  - **混合注意力**：全注意力要求**连续前缀**；滑动窗口注意力检查恢复点**紧邻的窗口**；线性注意力需**对齐的 checkpoint 状态**；压缩稀疏注意力需**对齐压缩比**。调度器遵循 vLLM worker 规则，取**所有 cache group 都能恢复的最长前缀**。

#### 复用收益 vs 实时负载的折算

**共置 P/D（首轮）**：取"网关 in-flight 计数"与"worker 上报请求数"的**较大值**以削弱上报延迟影响。有前缀命中时：

$$\text{score} = \big(\text{未缓存 token 数} + \text{剩余 prefill 工作}\big) \times \text{放置后预计请求数}$$

取最小 score。**无任何候选命中前缀时**，先比活跃请求数，再用剩余 prefill 工作破平。

**分离式 P/D（首轮）**：偏好**预计上下文占用最小**的 D 副本——本地 KV 命中不增加新占用，且可在增量传输中跳过。

**逐轮派发时的 P 选择**：
- **Prefill Progress**：派发时估算每个请求的 prefill 工作量；P worker 通过 gRPC **流式上报剩余 token 数**，调度器据此扣减已完成工作，并在"实际命中少于预期"时**上调估算**。每轮累加"在途剩余工作 + 排队工作 + 新请求需重算 token"，选总量最小的 P。
- **Prefill Bypass（D 侧本地 prefill）**：若 D 支持本地 prefill、处于空闲、且能复用缓存前缀，则在**未缓存比例小**或**候选 P 繁忙**时绕过 P。**D 在执行前会重新检查重算预算**：装得下就本地算缺失后缀并解码，同时省掉 P 排队与 KV 传输；否则仍走 P。

### 3.5 会话亲和（Session Affinity）

用 `Program ID` 查已有绑定：共置复用执行副本，分离式复用 D 副本。**准入与亲和的生命周期不同**——暂停的程序可保留绑定，恢复时先试原副本，副本已离开 pool 才另选。**绑定不钉住 KV block**，复用仍取决于前缀匹配与 block 驻留。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

### 4.1 实验设置

- **模型/引擎**：DeepSeek-V4.1-Flash-1017，vLLM 0.32.0 + **DSpark 投机解码**。H20-3e 开启 prefix caching，每 DP rank 最多 32 并发序列、每 batch 8,192 token；Ascend 910C 用 vLLM-Ascend 0.32.0 + **W4A8 量化**。
- **硬件**：两集群各 2 台服务器。H20-3e 每台 8 GPU × 140GB；Ascend 910C 每台 16 die × 64GB。
- **并行**：H20-3e 每节点 TP4×DP2（共置时两节点都跑 P+D；分离式一节点 P、一节点 D）；Ascend 910C 仅共置，每节点 DP4×TP4。
- **负载**：AgentX Full（`semianalysis_cc_traces_weka_062126`），393 源会话、98,827 模型请求，按原始轮次顺序流式 HTTP 回放，保留 subagent 依赖；trace 全空闲时 gap 上限 300s，整体空闲上限 10s。单次回放、1 小时测量窗口、seed 42。
- **并发**：H20-3e C8/C32/C64/C128；Ascend 910C C16/C32/C64/C96。
- **基线**：vLLM-Router 0.1.15（HTTP + 一致性哈希）、Dynamo v1.7.0（gRPC + ThunderAgent）、SMG v1.15.0（gRPC + 全局优先级准入）。

> ⚠️ 原文明确声明：**这些是完整配置对比，worker 协议、tokenizer 缓存、调度策略同时变化，无法隔离单一特性的贡献**。这是阅读时最需要注意的方法论限制。

### 4.2 共置 P/D 关键发现

**吞吐**：两平台最大增益均出现在 **C64**。
- H20-3e C64：**1,788.05 tok/s**（+5.51% / +12.41% / +1.50%）。C8 与 SMG 实质持平（356.88 vs 356.23，差 0.18%）。C128 与 0.1.15 持平（1,854.10 vs 1,851.55，+0.14%），但比 Dynamo +3.32%、SMG +3.45%；**多完成 140 个请求**，每请求输出 token 少约 16 个。
- Ascend 910C C64：**994.85 tok/s**（+25.47% / +5.87% / +19.91%）。C32 与 SMG 仅差 0.58%。

**过载拐点（C96 on Ascend）**：四系统均退化，平均 TPOT 升至 C64 的 **2.5–3.4 倍**；**93%–94% 的 E2E 增量发生在首 token 之后**。vLLM-Router 平均 TPOT 63.72 → 216.49ms，完成请求 5,300 → 3,442，平均响应 676 → 599 token，吞吐降至 572.67 tok/s。这说明**高并发下瓶颈从 prefill/排队转移到 decode 侧**。

**延迟**：
- H20-3e C128：平均 E2E **69.47s**（比 0.1.15 -1.71%、Dynamo -6.02%、SMG -3.80%）；P99 比 Dynamo 高 0.76s。
- Ascend 910C C64：平均 E2E **38.31s**（-26.45%），P99 **-33.39%**；13.78s 节省中 **12.71s 来自首 token 之后的生成阶段**。比 Dynamo 平均 E2E -12.43%、SMG -19.05%；P99 277.81s vs Dynamo 315.47s、SMG 325.13s。

**TTFT**：
- H20-3e：SMG 在 C8/C32/C64 平均 TTFT 最低（C32: 1.03s vs 1.17s）；**C128 时 vLLM-Router 最低（15.65s，比 0.1.15 -26.26%）**。
- Ascend 910C：vLLM-Router 平均 TTFT 比 0.1.15 低 **12.00%–33.35%**；C64 从 3.21s 降至 2.14s（比 Dynamo -16.23%、SMG -26.04%）；C16 时 SMG 最低（914ms vs 938ms）。

**TPOT 的权衡**：H20-3e C128 时 vLLM-Router 平均 TPOT **最高（65.31ms vs 0.1.15 的 57.86ms）**——首 token 早到 5.58s，但剩余 token 多花 4.37s，净 E2E 仍短 1.21s。**这是"用 decode 换 TTFT"的显式权衡**。Ascend C64 则相反：TPOT 63.72ms，比 0.1.15 -30.46%。

**匹配请求分析（6,727 条，按 source_trace_id + conversation_id + turn_index 匹配）**：
- **1,232 条首轮**：vLLM-Router 四项统计全最低——均值 14.54s、P50 9.58s、P95 44.18s、P99 65.00s。**对比 Dynamo 均值 37.85s，差 23.31s（-61.6%）**。
- **5,495 条 follow-up**：vLLM-Router 均值最低（17.40s，0.1.15 为 22.03s）与 P99 最低（85.10s）；Dynamo P50 最低（6.19s），SMG P95 最低（44.47s）。
- **间隔分组**：短间隔（≤10s，1,502 条）Dynamo 均值最低（15.56s vs 17.72s）；**长间隔（>60s，228 条）vLLM-Router 最低（24.27s）**——与 Progress-TTL 的设计意图一致（长间隔场景下保留/恢复策略价值最大）。原文提醒两组请求不同，不能隔离 gap 时长的影响。

**排队分解（H20-3e C128）**：四副本平均运行序列 118.73（0.1.15 为 107.03）；**引擎排队 19.58s → 8.52s**，网关准入另加 5.63s，总排队估算 **14.14s（约 -28%）**。

**机制归因**：
- vs Dynamo：vLLM-Router **把程序准入与放置解耦**——Dynamo 的 ThunderAgent 偏好"活跃程序已分配 token 最少"的副本，KV selector 在该副本合格时服从它；vLLM-Router 则按"并发数 + 剩余 prefill 工作 + 潜在前缀复用"排序。最大 TTFT 改善出现在首轮（-61.6%）。
- vs SMG：SMG 逐请求准入，达全局 in-flight 上限时 follow-up 也要等；vLLM-Router 一次准入覆盖多轮，保留期内无需重新准入。5,495 条 follow-up 上 17.40s vs 20.26s，**贡献了全部匹配请求 TTFT 差异的约 65%**。

### 4.3 分离式 P/D 关键发现（H20-3e）

- **TTFT**：四个并发级别下 vLLM-Router 平均 TTFT 均最低。C128：**37.64s** vs 0.1.15 41.30s、Dynamo 51.90s、SMG 44.17s（P99 高于 Dynamo）。
- **吞吐**：C128 **2,275.10 tok/s**（+2.28% / +9.63% / +1.27%）；C64 时 SMG 最高（1,979.58 vs 1,954.79）。
- **E2E**：C64 SMG 最低（21.84s vs 22.36s）；C8/C32/C64 vLLM-Router 的 P99 E2E 高于三个基线；**C128 时 vLLM-Router 平均与 P99 均最低（56.20s / 266.56s）**，平均 E2E 比 0.1.15 -8.86%、Dynamo -19.04%、SMG -9.24%。
- **TPOT**：C8/C32/C64 比 0.1.15 高 7.8%–9.6%；C128 反转（20.65 vs 21.73ms），但 Dynamo/SMG 仍快约 1ms/token——**低 TTFT 抵消了生成阶段的额外耗时**。
- **P 侧均衡（核心机制验证）**：C128 下两者 P 侧 prefix hit rate 都接近 95%，但 **P 队列长度平均绝对差从 29.22 降到 9.33（-68.1%）**；比 Dynamo 小 **40.8%**（Dynamo 开 soft affinity 后 6,093 对相邻请求全落同一 P）。
- **排队分解**：P 引擎排队 29.27 → 14.88s，D 引擎排队 6.98 → 1.58s；但新增网关等待估算 **16.87s**（含 1.97s 程序准入 + 14.90s 等目标 D 接受 in-flight 请求）。总排队估算 33.33s vs 36.25s。客户端 TTFT 净降 3.66s。
- **D 侧并发**：vLLM-Router 平均 43.80 运行序列 vs Dynamo 37.91、0.1.15 45.78——**并发序列数本身不预测吞吐**（原文明确结论）。
- **派发决策统计**：请求竞争同一 D 槽位时，**5,262 次按重算成本选择、1,593 次按等待时间选择**——印证"成本优先 + 防饥饿"双规则都在生效。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

**最适合**：
1. **长上下文多轮 Agent（Coding / Deep Research / Computer Use）**：前缀重叠 > 90%、增量 < 2k token、轮间间隔呈重尾分布——这正是 Progress-TTL 与 KV 感知路由的甜点区。
2. **中高并发（C64 附近）**：两平台吞吐峰值都在 C64；C8 时与 SMG 持平（调度收益被低竞争掩盖），C96+ 时被 decode 侧饱和吞没。
3. **分离式 P/D 部署**：P 每轮可换、D 钉住的设计，在保持 D 侧 KV 复用的同时重新分配 prefill——这是分离式架构下"既要复用又要均衡"的唯一可行解。
4. **异构硬件**：Ascend 910C 上 +25.47% 吞吐、-26.45% E2E 的收益甚至大于 H20-3e，说明该调度层**与硬件解耦**，对国产算力集群落地价值高。
5. **RL 多轮 rollout**（原文展望）：少数长轨迹拖慢整批，可按轨迹级进度 + 副本负载调度后续请求。

**不太适合**：单轮/短上下文请求为主、并发极低（C8 以下）、或 KV 缓存无法跨轮保留（如每轮强制换副本）的场景。

### 5.2 潜在代价与局限性

1. **网关侧排队转移**：分离式 C128 下网关等待估算 16.87s（其中 14.90s 在等 D 槽位），总排队仅从 36.25s 降到 33.33s——**收益主要来自"排队位置更合理"而非"排队总量大幅减少"**。客户端 TTFT 净收益 3.66s 远小于引擎侧 P 排队的 14.39s 降幅。
2. **TPOT 可能变差**：H20-3e 共置 C128 的 TPOT 是四系统最高（65.31ms）；分离式 C8–C64 比 0.1.15 高 7.8%–9.6%。**对 TPOT 敏感（流式体验、SLA 按 token 计费）的场景需重新权衡**。
3. **P99 尾延迟不总是最优**：分离式 C8/C32/C64 的 P99 E2E 高于全部基线；共置 C128 的 P99 比 Dynamo 高 0.76s。**均值改善不等于尾部改善**。
4. **实验方法论限制**：原文自陈——完整配置对比，**无法隔离单一特性贡献**；单次回放、1 小时窗口、seed 42，小差异应视为"实际持平"；总排队为各阶段未取整均值之和，覆盖的请求集合略有不同，属**估算值**。
5. **硬件/版本前提**：分离式需 backported NIXL fix；Prefill Progress 需含 #68044 的 vLLM build + Rust gRPC 前端；Prefill Bypass 需 D 侧声明本地 prefill 支持并自行执行 token 预算检查；KV 事件依赖 ZeroMQ 且**序号空洞会触发索引失效与 replay**（可靠性依赖事件通道）。
6. **配置复杂度**：需标定 `token_capacity_per_dp_rank`（每 DP rank 的 KV 容量 token 数）、映射 metrics endpoint、关闭 batch-gain 准入（分离式）等；`max_acting_ttl_seconds` 默认 10s 是经验值，需按负载调优。
7. **正确性边界**：混合注意力下"最长可恢复前缀"受全注意力连续性、滑窗、线性注意力 checkpoint 对齐、CSA 压缩比对齐共同约束——**调度器必须严格复刻 worker 规则**，否则会出现"以为命中、实际重算"的静默退化。

### 5.3 给推理 Infra 工程师的启发

1. **调度粒度要匹配负载的"程序性"**：Agent 的天然单位是 Program 而非 Request。**一次准入覆盖多轮**是 follow-up TTFT 改善 65% 贡献的来源——这是最值得抄的设计。
2. **"命中率"是滞后指标，"排队时间"才是真指标**：95% 命中率下仍有 19.58s 排队。监控体系应把 **engine queue time / gateway admission time / P 队列长度绝对差** 作为一等指标。
3. **准入与放置必须解耦**：Dynamo 的失败模式（准入偏好锁死放置）导致首轮 TTFT 37.85s。**先筛容量，再按"剩余工作 + 复用收益"排序**是更稳健的两段式。
4. **用代价模型统一异构量纲**：把"复用收益"和"负载成本"都折算成**时间**（Progress-TTL 的期望净收益公式、共置的 score 公式），是处理多目标权衡的通用范式——比加权打分更可解释、更易调参。
5. **TTL 要自适应而非固定**：对轮间间隔拟合对数正态分布，按概率 × 重算成本 − 占用成本选最优 TTL。这个思路可直接迁移到任何"资源预留 vs 重算"场景（如 KV 卸载、连接池、批处理窗口）。
6. **前端不是免费的**：L1 tokenizer 缓存把前端从 58–70ms 压到 3.2–3.5ms，TTFT 降近一半。**长上下文 Agent 场景下，CPU 侧分词是常被忽视的一等瓶颈**。
7. **分离式架构下"P 可动、D 钉住"**：这是同时满足复用与均衡的关键不变量。配合 Prefill Progress 流式上报（而非静态估算）与 D 侧本地 prefill 绕过，能把 P 队列长度差压掉 68.1%。
8. **防饥饿与防插队要同时存在**：成本优先派发 + 等待阈值后最老请求优先 + 连续轮次上限让位一次——三条规则共同保证公平性，缺一不可。
9. **绑定不等于驻留**：会话亲和只保证"优先回原副本"，不钉住 KV block。**复用仍取决于前缀匹配与 block 驻留**——这个语义边界必须在文档和监控中讲清楚，否则运维会误判。

---

**总结**：这篇博客的价值不在于某个单点优化，而在于示范了**如何把"多轮 Agent 的程序性"作为一等公民引入推理调度层**：Program ID 串联生命周期、Progress-TTL 做期权式资源保留、KV 事件索引做近实时复用估算、Prefill Progress 做流式负载修正。在 95% 命中率仍排队 19.58s 的反直觉现象背后，是"调度粒度错配"这一根本问题——而 vLLM-Router 给出的答案是：**把请求变成程序，把排队变成放置**。

---

### 精读 2：vLLM Ascend 插件架构演进：从厂商分支到原生插件
- **英文原标题**: From Vendor Forks to Native Plugins: Inside vLLM Ascend's Plugin Architecture and Evolution Dec 28, 2026 · 17 min read Two years after vLLM's hardware plugin RFC, here is how vLLM Ascend evolved across multi-process hooks, CustomOp and PluggableLayer dispatch, customized KV cache...
- **来源 / 类型**: vLLM Official Blog (blog) | **细分方向**: 异构硬件与端侧推理
- **综合评分**: 7.76 (AI 价值分: 8.2 / 热度分: 6.5)
- **原文链接**: https://blog.vllm.ai/blog/2026-12-28-vllm-ascend-hardware-plugin

# 深度阅读报告：vLLM Ascend 插件架构演进——从厂商分支到原生插件

> 原文：vLLM Official Blog，2026-12-28，作者为 vLLM 官方团队（vllm-ascend 维护者）
> 代码基线：vllm-ascend `cf929ec` + 上游 vLLM `a29e776`；示例镜像 `quay.io/ascend/vllm-ascend:v0.30.0.post2`

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：这篇博客讲的不是某个单点性能突破，而是**"硬件后端如何在不 fork 推理引擎核心的前提下，把 NPU 的融合算子、异构 KV Cache 布局、静态图回放和集合通信全部"插"进 vLLM V1 引擎"**——它把 2025 年 5 月 vLLM 硬件插件 RFC 之后两年的工程演进，沉淀成了一套可复用的**分层扩展点契约**（多进程生命周期钩子 → 算子级 `CustomOp.register_oot` → 复合层 `PluggableLayer` → Triton Dispatcher → KV Cache dtype/spec/placement 三缝 → ACLGraph 静态图）。

**解决的核心问题**：昇腾（310P / Atlas A2 / A3 / A5）跑 vLLM 时，早期只能靠**整子系统替换**（换掉 Worker、换掉 AttentionBackend）或**厂商分支（vendor fork）**，导致两个死结：① 前沿模型（DeepSeek-V4/V4.1-Flash、GLM-5.3-Flash、Qwen4、Kimi K3.1、MiniMax-M3 等）需要 Day-0 支持，但 fork 会带来数月滞后与维护债；② 为了加速一个通用算子（如 RoPE、RMSNorm）而复制上游模型文件，维护成本立刻反弹。

**核心创新手段**：把拦截点**下沉到"所有硬件融合所需输入仍完整共存的最窄边界"**，形成六层插件缝：

| 层次 | 扩展点 | 拦截粒度 |
|---|---|---|
| 平台/多进程 | `vllm.platform_plugins`（懒加载）+ `vllm.general_plugins`（子进程广播） | 进程级 |
| 后端选择 | `get_attn_backend_cls()` / `get_moe_backends()` | 后端级 |
| 单算子 | `@CustomOp.register_oot`（构造期换类） | 算子级 |
| 复合层 | `PluggableLayer`（保留未切分张量） | 多算子融合级 |
| 非 Module 内核 | Triton Dispatcher（按对象 identity 重绑定） | 内核级 |
| KV Cache | `@register_kv_cache_dtype` + `KVCacheSpec` + `KVCacheConfigBuilder` | 内存布局级 |
| 静态图 | `BreakableACLGraphWrapper` / `UpdatableGraph` | 图段级 |

**硬核收益（原文给出的可验证数字/事实）**：
- `REGISTERED_ASCEND_OPS` 一张表覆盖 **30+ 核心算子与 PluggableLayer 复合块**，构造期一次性替换；
- 一个 `AscendMMEncoderAttention` 注册，让 **Qwen2.5-VL、InternViT、FunASR 等数十个视觉/音频模型文件**共享同一 NPU 实现，删掉了原先覆盖整个 `VisionAttention.forward` 的 monkey-patch（`patch_qwen2_5_vl.py`）；
- 替换 `gumbel_sample` 从**需要 patch 5 个上游模块**（且第 6 个 import 会静默绕过）降为**一张声明式表**；
- 支持 **64-NPU Wide-EP** 部署（DeepSeek-V4.1-Flash on Atlas 950 SuperPoD）；
- 静态图走**免编译（compilation-free）**路径，规避模型编译启动延迟与 trace 脆弱性；
- 治理层面：vLLM Plugin Interface 的 **3 个 committer 中有 2 个同时是 vLLM Ascend committer**——这是"插件契约由后端共同设计"的制度性证据。

> ⚠️ 需要诚实指出：本文是**架构演进与工程实践总结**，原文**未给出端到端吞吐/TTFT/TPOT 的对比数字**（如 vs. GPU 或 vs. 旧 fork 的加速比）。因此本报告第 4 节将聚焦于原文实际提供的"结构性收益指标"与消融式证据（patch 数量、代码复用面、CI 覆盖策略），而非虚构性能数字。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 昇腾跑 vLLM 的四类物理/系统瓶颈

原文虽以架构叙述为主，但从其列举的定制点可以反推出昇腾 NPU 在标准 vLLM 路径上的具体卡点：

**（1）算子形态与内存布局不匹配（Compute-bound 侧的隐性损失）**
- 昇腾 Cube 引擎要求权重以 **FRACTAL_NZ 分形布局**存放，而 vLLM 默认的量化 Linear / MoE 权重是行主序或 GPU 友好的布局。W8A8 / W4A8 / W4A4 量化若不做 post-load 权重重排（repack），Cube 利用率会大幅塌陷。
- RoPE 在昇腾上需要**额外 buffer**（在 `__init__` 阶段分配），而早期 `CustomOp` 只允许后端覆盖 `forward`——构造期状态无处安放。
- MLA 场景下，上游默认 wrapper 在调用 attention backend **之前**就已经把 KV 投影张量切分、归一化、旋转完毕；而昇腾的融合核 `npu_kv_rmsnorm_rope_cache` 需要**未切分的完整张量**，一次 launch 完成"归一化 `kv_c` + 对 `k_pe` 施加 RoPE + 直接写入 slotted KV cache"。切分点一旦提前，融合机会就永久丢失。

**（2）KV Cache 布局与硬件 payload dtype 强耦合（Memory-bound 侧的浪费）**
- 标准 GPU KV Cache 假设"每层 K/V 张量形态统一"，或为 Cutlass fp8 kernel 使用裸 `uint8` 存储。昇腾 CANN attention / 稀疏 attention 内核要求：硬件特定 payload dtype、Cube 对齐的 `PA_NZ` 分形块格式、**与数据同址（co-located）的量化 scale**，以及 MLA / SFA(DSA/QSA) / 混合线性注意力 / 投机 drafter 的**多组件 page 拓扑**。
- 结果：不改分配器就无法表达这些布局；改分配器又会污染 vLLM 核心。

**（3）多进程架构下的设备上下文泄漏**
- vLLM V1 引擎中，前端 API server、EngineCore 调度器、每设备 worker 跑在**独立进程**。若在 API server 进程里 eager 地创建 NPU context，会污染进程状态；而 Python 在 import 期就会求值 `@current_platform.inference_mode()` 这类装饰器，导致平台解析被迫提前。

**（4）静态图与上游 runner 生命周期脱节**
- 早期昇腾图模式依赖**外部图工具链**（legacy TorchAir adapter），游离在 vLLM runner 生命周期之外；而模型编译式图捕获带来启动延迟与 trace 脆弱性。

### 2.2 之前的方法为什么不够好

| 旧方案 | 具体缺陷 |
|---|---|
| **厂商 fork（vendor fork）** | 落后上游数月；每次上游重构都要手工移植；用户被锁死在分支上 |
| **整子系统替换（换 Worker / AttentionBackend）** | 能出树，但为加速一个通用算子就要 fork runner 或复制上游模型文件，维护债立刻回来 |
| **Monkey-patch 散落各处** | 如 `patch_qwen2_5_vl.py` 覆盖整个 `VisionAttention.forward`；`gumbel_sample` 需 patch 5 个模块，新增第 6 个 import 会**静默绕过** NPU 实现（最危险的失效模式：不报错、只降速） |
| **裸 `uint8` fp8 存储** | 无法表达昇腾所需的 scale 同址、分形块、多组件 page |

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 平台与多进程运行时层：双 entry_points 组

这是整个插件的"地基"，设计精髓在于**懒加载 vs. 广播**的职责切分：

```python
# setup.py — 双 entry-point 组
entry_points = {
    "vllm.platform_plugins": ["ascend = vllm_ascend:register"],
    "vllm.general_plugins": [
        "ascend_kv_connector = vllm_ascend:register_connector",
        "ascend_model_loader = vllm_ascend:register_model_loader",
        "ascend_service_profiling = vllm_ascend:register_service_profiling",
        "ascend_model = vllm_ascend:register_model",
    ],
}

# vllm_ascend/__init__.py — 只返回类路径，不初始化 NPU context
def register():
    return "vllm_ascend.platform.NPUPlatform"
```

**为什么必须这样拆？**
- `vllm.platform_plugins` 是**懒平台发现**：`register()` 只返回字符串类路径 `"vllm_ascend.platform.NPUPlatform"`，**不在 API server 进程里创建 NPU 设备上下文**。因为 `NPUPlatform` 继承 `vllm.platforms.Platform`，而 Python 在 import 期就会求值 `@current_platform.inference_mode()` 这类装饰器——所以 vLLM 把平台解析**推迟到首次真实访问**，并在隔离的子进程测试里验证"import 纯净性"（import purity）。
- `vllm.general_plugins` 是**子进程级广播**：在每个 spawn 出来的 EngineCore 与 worker 子进程**开始执行前**自动调用，注册 KVConnector、权重传输引擎、高吞吐 checkpoint loader（`bigtensorloader` / `netloader` / `rfork`）、服务级 profiling 钩子，以及**懒加载的 out-of-tree ModelRegistry 条目**。

**NPUPlatform 的三个内部职责**：
1. `pre_register_and_update()`：在参数解析完成**之前**动态注入昇腾量化后端（如 `--quantization ascend` via ModelSlim）与自定义 KV-cache dtype handler；
2. `check_and_update_config()`：把结构化 `--additional-config` 校验成 `AscendConfig`，并绑定 worker、KV cache config builder、scheduler（必要时 `--scheduler-cls`）与静态图模式；
3. **`HardwareProfile` 语义层**：用能力查询（`HardwareCapability`）**取代散落的芯片名判断**，让同一份代码横跨"无 Triton 的 310P 卡、A2/A3 集群、A5 硬件"。这是很值得抄的工程模式——把 `if chip == "310P"` 这种硬编码升级成 capability 声明。

**扩展并行与 PD 分离**：HCCL 设备通信器支持 TP/DP/PP/EP（含 64-NPU Wide-EP），长上下文走 PCP/DCP（Prefill/Decode Context Parallelism），跨节点 PD 分离通过 KVConnector 对接 Mooncake 与 HIXL。

### 3.2 模型与算子层：三级拦截粒度

**核心设计原则（原文明确表述）**：*"在所有硬件融合所需输入仍完整共存的最窄边界处拦截。"* 这句话是理解整节的关键。

#### 3.2.1 算子替换：`@CustomOp.register_oot`（构造期换类）

早期 `CustomOp` 只允许覆盖 `forward`，但昇腾需要：
- RoPE 在 `__init__` 分配额外 buffer；
- 量化 Linear / MoE 需要 **post-load 权重钩子**，把张量重排成绑定到 `csrc/torch.ops._C_ascend`（aclnn）内核的 FRACTAL_NZ 布局。

`@CustomOp.register_oot` 让 vLLM 在**构造期**就换成注册的昇腾子类：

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

if get_current_hardware_profile().supports(
        HardwareCapability.COMPATIBILITY_OP_IMPLEMENTATIONS):
    REGISTERED_ASCEND_OPS.update({
        "RMSNorm": AscendRMSNorm310,
        "MMEncoderAttention": AscendMMEncoderAttention310,
        "MoERunner": AscendMoERunner310,
        # ... 无 Triton 的 310P 兼容子类
    })

for name, op_cls in REGISTERED_ASCEND_OPS.items():
    CustomOp.register_oot(_decorated_op_cls=op_cls, name=name)
```

**收益的量化体现**：`MMEncoderAttention` 被 Qwen2.5-VL、InternViT、FunASR 等**数十个**视觉/音频模型文件共用。上游一旦把 vision RoPE 从"普通函数"提升为标准算子，原先覆盖整个 `VisionAttention.forward` 的 monkey-patch 就能**整块删除**——这是"上游钩子成熟 → 本地 shim 退休"的教科书案例。

#### 3.2.2 复合层融合：`PluggableLayer`

单算子边界对多算子融合**太窄**。以 DeepSeek MLA 为例：

- **上游默认路径**：KV 投影张量在进入 inner attention backend 前，已经完成切分 → 归一化 → 旋转；
- **昇腾融合核 `npu_kv_rmsnorm_rope_cache`**：一次 launch 内完成 ① 归一化压缩 latent KV（`kv_c`）② 对位置 key 切片（`k_pe`）施加 RoPE ③ 直接写入 slotted KV cache 内存。

要跨这三步融合而不改 DeepSeek 模型文件，就需要一个**拥有共享权重与状态的复合模块**抽象——`PluggableLayer`。通过同一张 `REGISTERED_ASCEND_OPS` 表注册，vllm-ascend 替换外层复合块：`MultiHeadLatentAttentionWrapper`（DeepSeek / Kimi MLA）、MoE 执行块（`MoERunner`、`RoutedExperts`）、混合线性注意力模块（`GatedDeltaNetAttention`），把**完整未切分张量**直接喂给融合 NPU 内核。

> 直觉类比：`CustomOp` 是"换掉一颗螺丝"，`PluggableLayer` 是"换掉整个装配工位，让零件在工位内部不被提前拆散"。

#### 3.2.3 非 Module 内核：Triton Dispatcher

采样（`gumbel_sample`）与结构化输出语法掩码（`apply_grammar_bitmask`）**不在 `nn.Module` 树内**，由 worker 循环直接调用 Triton kernel 与 launch wrapper。

**问题本质**：Python 的 `from module import func` 会在**每个 import 文件里绑定一个本地引用**。所以替换 `gumbel_sample` 要 patch 5 个上游模块，而新增的第 6 个 import 会**静默绕过** NPU 实现。

**解法**：`NPUPlatform.register_triton_kernel_overrides` 通过**对象 identity 匹配**已加载模块与 JIT warmup cache 中的 kernel 对象，从**一张声明式表**重绑定所有引用，同时支持**原地 launch 参数覆盖**（如 `BLOCK_SIZE` 调优）。这个设计同时服务昇腾采样内核与 `apply_grammar_bitmask` 的 CPU launch 参数调优。

#### 3.2.4 治理：受控的过渡期 patch

原文强调**不让 ad-hoc monkey-patch 蔓延**。`vllm_ascend/patch/` 按加载时机分组：
- **Platform patches**：可包裹 EngineCore 启动、在未指定 scheduler 类时替换默认 scheduler；
- **Worker patches**：在 worker 初始化时加载。

**Review checklist 强制要求**：作者必须记录 target、rationale、**retirement plan**，在 issue 中跟踪移除，并链接相关上游 PR。这是把"技术债"显式化、可追踪化的关键制度设计。

### 3.3 自定义 KV Cache：三条上游插件缝

这是全文技术密度最高的部分。昇腾需要表达的东西远超"每层 K/V 张量"：

**（1）可插拔 dtype handler（`@register_kv_cache_dtype`）**
在平台预注册阶段，`kv_cache_dtype_handlers.py` 为 `fp8`、`int8`、`mxfp8`、`mxfp4`（QSA 用的两值打包 uint8 E2M1 存储）、`hif8` 注册昇腾 handler。关键技巧：**重新注册 `"fp8"`**，把存储映射到原生 `torch.float8_e4m3fn` 而非 `torch.uint8`，并返回 `KVQuantMode.CUSTOM`，让昇腾后端自行管理量化 payload 与 scale 内核——同时 `--kv-cache-dtype` 的 CLI 校验**原生可用**。

**（2）异构 `KVCacheSpec` 描述符与物理视图**（`kv_cache_interface.py`）
- `AscendMLAAttentionSpec`：区分 **component-major（`[NoPE][RoPE]`）** 与 **token-interleaved** 两种 MLA page 布局，跟踪内嵌 scale 维度与 block-stride 寻址；
- `AscendSFAIndexerCacheSpec`：建模 **TP 复制的稀疏 indexer key/scale cache**——与 MLA **共享逻辑 block ID**，但**拥有独立物理区域**；
- `AscendPackedAttentionSpec`：把多张量 K、V 与 fp32 scale 组件**打包进单个 kernel page**（如 MiniMax-M3 INT8）。

运行时，attention backend 在统一 backing allocation 上暴露**strided tensor view**，或选择 `PA_NZ` 分形 cache 布局（`enable_kv_nz`）供 Cube 引擎读取。

**（3）平台特定分组与放置（`AscendKVCacheConfigBuilder`）**
跨 worker 的 block 预算仍留在 `vllm.v1.core.kv_cache_planning`，但**分组与物理张量放置**委托给 `NPUPlatform.get_kv_cache_config_builder_cls()`。`AscendKVCacheConfigBuilder` 把异构层划分成协调的 `KVCacheGroup`：
- 配对 MLA 与 SFA indexer 组；
- 把 DCP 分片的长上下文 page 与复制的 sliding-window / Mamba-GDN 递归状态池**同址放置**；
- 当 page size 匹配时，把 DSpark draft window **别名（alias）**到 target backing page 上；
- 为分层稀疏注意力（HiSparse）与逐层 AscendStore offload 规划 **host 常驻内存池**。

**为什么这很重要**：因为 page geometry、TP/DCP 分片规则、host/device 驻留性都被**捕获进 cache plan**，KVConnector（Mooncake / HIXL / AscendStore）可以直接从 `KVCacheConfig` 元数据规划逐层 TP 切片、raw component-major page 拉取、稀疏或逐层 offload——**无需在 scheduler 里硬编码模型形状**。这是"元数据驱动"替代"形状硬编码"的典型胜利。

### 3.4 静态图层：免编译 ACLGraph 回放

**（1）`BreakableACLGraphWrapper`（免编译）**
在 `ModelAclGraphManager` 内继承上游 `BreakableCUDAGraphWrapper`，在**运行时动态**切分并捕获静态 NPU 执行段，围绕 eager callback 断开，从而**避免模型编译式启动延迟与 trace 脆弱性**；可选在捕获段上跑 CANN `super_kernel_optimize()`。DeepSeek-V4、DeepSeek-V4.1-Flash、GLM-5.3-Flash 等前沿模型**默认**直接跑在 `BreakableACLGraphWrapper` 上。

**（2）`ACLGraphWrapper` + 原地 `UpdatableGraph` 刷新**
接入 `NPUPlatform.get_static_graph_wrapper_cls()`，通过 `torch.npu.NPUGraph` 捕获与回放；用 `UpdatableGraph`（在专用 update stream 上调用 `torch.npu.graph_task_update_begin/end`）**原地刷新全图 attention 任务参数，无需重新捕获**。

**（3）动态异步 EPLB**
复用上游 `EPLBController` 控制面，插入 HIXL **单边（one-sided）expert 传输**与**原地路由表更新**，实现**零 host 同步停顿**。

### 3.5 与上游保持同步：双轨 Day-0 + 跨仓 CI

**双轨 Day-0 bring-up 循环**：
1. **快速出树孵化**：通过 `ModelRegistry.register_model`（`ascend_model`）注册懒加载架构覆盖，把过渡性 runtime shim 隔离在 `vllm_ascend/patch/` 并附带上游 PR 计划；
2. **把共享钩子"毕业"进上游**：执行模式稳定后，与 `#sig-extensible-hardware` 合作上游化干净契约并退休本地 shim。`register_oot`、`PluggableLayer`、`register_kv_cache_dtype`、`KVCacheConfigBuilder` 都是这样诞生的。

**跨仓 CI 护栏**：
- **上游 PR 上的静态接口分析**：`tests/e2e/vllm_interface` 中的兼容性分析器，**不编译 C++ 内核、不跑完整 NPU 推理**，只做快速 AST 签名与 override diff，在 code review 阶段就暴露接口破坏；
- **双基线 CI（main2main）**：同时针对**固定 vLLM release** 与**已验证的上游 main commit** 跑全套测试；独立 PR 检查可用覆盖率数据选择受影响测试。

**为什么必须双基线？** 原文给了具体例子：当 vLLM 把新请求的 KV block ID 打包进 `int32` 数组时，调用方仍可通过兼容性 property 读 `block_ids`，但**构造 request 的昇腾 scheduler 必须适配新的存储格式**——只测 release 会漏掉这类"上游 main 已变、release 未变"的窗口期破坏。

**下一步：Model Runner V2 的"数据就绪契约"**
原文坦承 Model Runner 是 vllm-ascend 定制最重的部分，正在摆脱"脆弱的位置回调（上游重排内部步骤就漂移）"与"完全独立 runner fork（需手工移植特性）"的二选一，转向**围绕数据就绪性与同步时机定义的行为契约**。

具体例子（投机解码 MTP / DSpark）：NPU 可能**拒绝** draft token。只需要**乐观序列长度上界**的 host 代码可以立刻在 CPU 上继续，**不阻塞流水线**；而需要**拒绝后精确长度**的消费者，则在 NPU 同步完成后按更新后的 batch 顺序读取。把这些"值不变量 + 时机不变量"编码进共享单元测试，上游就能自由演进 runner 内部控制流而不破坏 vllm-ascend。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

> **重要说明**：本文为架构演进总结，**未提供端到端吞吐 / TTFT / TPOT / 显存占用的对比数字**。以下为原文实际给出的**结构性收益指标**与**消融式证据**，请勿将其误读为性能 benchmark。

### 4.1 硬件与模型覆盖

- **硬件平台**：310P（无 Triton 的兼容卡）、Atlas A2、Atlas A3、A5；Atlas 950 SuperPoD 上支持 **64-NPU Wide-EP**（DeepSeek-V4.1-Flash）。
- **模型规模/类型**：MoE 为主（Qwen3.6-35B-A3B 示例，TP=4 + EP + 32K context）；前沿模型 DeepSeek-V4、DeepSeek-V4.1-Flash、GLM-5.3-Flash、Qwen4、Kimi K3.1、MiniMax-M3；投机 drafter MTP、DSpark、DFlash；多模态 Qwen2.5-VL、InternViT、FunASR。
- **软件栈**：CANN、TorchNPU、vLLM、vllm-ascend 四元兼容矩阵，每 release 附带验证。

### 4.2 结构性收益（可量化的"代码面"指标）

| 指标 | 改造前 | 改造后 |
|---|---|---|
| 单算子/复合块注册 | 分散 monkey-patch | **1 张表，30+ 条目** |
| `gumbel_sample` 替换 | patch **5 个**上游模块，第 6 个 import 静默绕过 | **1 张声明式表**，按 identity 全量重绑定 |
| 视觉/音频 attention | 覆盖整个 `VisionAttention.forward` 的 patch | **1 个 `AscendMMEncoderAttention`** 服务数十个模型文件 |
| 静态图 | 外部 TorchAir 工具链，游离于 runner 生命周期 | 内置 `BreakableACLGraphWrapper`，**免编译** |
| 上游同步 | fork 滞后数月 | 双基线 CI + 上游 PR 静态 AST 接口分析 |
| 治理 | 无 | patch 必须带 retirement plan + issue + 上游 PR 链接 |

### 4.3 消融式证据（哪个子模块贡献最大）

原文没有传统 ablation table，但通过"**删掉了什么**"给出了等价证据：

1. **`MMEncoderAttention` 标准化 → 删除 `patch_qwen2_5_vl.py`**：这是"上游钩子成熟度"直接决定"本地 shim 数量"的最清晰证据。**钩子粒度越细，shim 越少**。
2. **`PluggableLayer` 的引入动机**：若只有 `CustomOp`（单算子边界），MLA 的 `npu_kv_rmsnorm_rope_cache` 融合**根本无法实现**——因为张量在进入 backend 前已被切分。这说明**复合层钩子是融合类优化的必要条件**，而非锦上添花。
3. **Triton Dispatcher 的引入动机**：`from module import func` 的本地绑定语义导致"patch 数量随上游 import 数线性增长且失效静默"。这是**非 Module 路径**必须独立机制的直接证据。
4. **双基线 CI 的必要性**：`int32` block ID 打包案例证明**单基线（只测 release）会漏检**——这是 CI 策略的消融论证。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **国产加速器 / 非 NVIDIA 后端接入 vLLM**：本文的分层钩子清单几乎可以直接当作**硬件后端接入 checklist**（平台懒加载 → 后端选择 → 算子 → 复合层 → 非 Module 内核 → KV Cache → 静态图）。
- **需要 Day-0 支持前沿模型**的推理服务：out-of-tree `ModelRegistry` + 受控 patch 目录，让新架构（稀疏注意力、host-memory lookup table 如 Engram、专用 drafter）不必等上游重构。
- **异构 KV Cache 拓扑**场景：MLA + 稀疏 indexer + 混合线性注意力 + 投机 draft 共存的长上下文服务，`KVCacheSpec` + `KVCacheConfigBuilder` 的元数据驱动模式尤其适用。
- **PD 分离 / 大规模 EP**：Mooncake / HIXL / AscendStore 的 KVConnector 集成，以及 64-NPU Wide-EP。

### 5.2 潜在代价与局限性

1. **过渡期 patch 的持续维护成本**：即使有 retirement plan 与 issue 跟踪，`vllm_ascend/patch/` 仍是技术债蓄水池。原文坦承这是"Day-0 交付速度 vs. 长期上游收敛"的**刻意权衡**，而非已解决问题。
2. **对上游钩子成熟度的强依赖**：`MMEncoderAttention` 案例说明——上游不暴露钩子时，后端只能覆盖整个 `forward`；钩子粒度直接决定 shim 数量。这意味着**后端团队必须投入人力参与上游 co-design**（原文提到 3 个 Plugin Interface committer 中 2 个来自 Ascend，这既是优势也是**人力前提**）。
3. **硬件能力分叉**：310P 需要一整套 `*310` 兼容子类（无 Triton），`HardwareProfile` 虽把芯片名判断收敛成 capability 查询，但**兼容实现本身仍需维护**。
4. **静态图的边界条件**：`BreakableACLGraphWrapper` 是"免编译"路线，靠运行时动态切分捕获段；`UpdatableGraph` 的原地参数刷新依赖 `torch.npu.graph_task_update_begin/end` 与专用 update stream——**这些是 NPU 运行时特性假设**，换硬件/换 CANN 版本可能失效。
5. **MRV2 数据就绪契约尚未落地**：原文明确说"仍在探索如何表达每块数据何时就绪"，这是**开放问题**，不是已交付能力。乐观上界 vs. 精确长度的双消费者模型需要共享单元测试支撑，工程复杂度不低。
6. **缺少端到端性能数据**：本文无法回答"这套插件架构相比旧 fork 到底快多少"。对做容量规划的 Infra 工程师，需要另行查阅 vllm-ascend 的 benchmark 报告。

### 5.3 给推理 Infra 工程师的设计启发

1. **"最窄边界拦截"原则**：*在所有硬件融合所需输入仍完整共存的最窄边界处拦截*。这条原则可直接迁移到任何后端适配——先问"我的融合核需要哪些张量同时在场"，再决定钩子层级（算子 / 复合层 / 后端）。
2. **构造期换类 > 运行期改 forward**：`@CustomOp.register_oot` 在构造期替换类，让 `__init__` 分配 buffer、post-load 重排权重成为可能。**只覆盖 forward 的钩子设计是有缺陷的**。
3. **用 capability 查询取代芯片名硬编码**：`HardwareProfile` + `HardwareCapability` 让一份代码横跨多代硬件，避免 `if chip == ...` 的指数级分支爆炸。
4. **按 identity 重绑定，而非按名字 patch**：Triton Dispatcher 的"对象 identity 匹配 + 声明式表"解决了 Python `from x import f` 的本地绑定陷阱。**任何需要替换非 Module 函数的系统都该抄这个模式**。
5. **把技术债显式化**：patch 目录按加载时机分组 + 强制 retirement plan + issue 跟踪 + 上游 PR 链接。**没有退休计划的 patch 就是永久债**。
6. **元数据驱动替代形状硬编码**：把 page geometry、分片规则、host/device 驻留性捕获进 `KVCacheConfig`，让 KVConnector 从元数据规划，而不是在 scheduler 里写死模型形状。
7. **双基线 CI 是跨仓协作的最低成本护栏**：release 基线保证稳定性，main 基线提前暴露窗口期破坏；配合**静态 AST 接口分析**（不编译、不跑推理）在 PR review 阶段就拦住接口破坏——这是跨仓项目性价比极高的投入。
8. **用"数据就绪契约"替代"位置回调"**：当上游内部步骤会重排时，位置回调必然漂移。把"值不变量 + 时机不变量"编码进共享测试，是让 fork 与回调都退休的长期解。

---

**结语**：这篇博客的真正价值不在某个数字，而在于它把"硬件后端如何与推理引擎共生"这件事，从**艺术（monkey-patch 与 fork）**推进到了**工程（分层契约 + 治理 + CI 护栏）**。对正在做国产硬件推理落地的团队，它提供的不只是一份昇腾适配记录，更是一份**可复用的插件化架构蓝图**。

---

### 精读 3：LEND：超长上下文投机解码只需一个读者
- **英文原标题**: LEND: Ultra-Long-Context Speculative Decoding Needs Only One Reader
- **来源 / 类型**: arXiv (paper) | **细分方向**: 投机采样与解码加速
- **综合评分**: 7.72 (AI 价值分: 9.2 / 热度分: 3.5)
- **原文链接**: https://arxiv.org/abs/2612.45079

# LEND 深度阅读报告：超长上下文投机解码只需一个读者

> 论文：*LEND: Ultra-Long-Context Speculative Decoding Needs Only One Reader*（arXiv 2612.45079）
> 作者：Xiaolin Lin, Jingcun Wang, Kai-Chiang Wu, Bing Li, Grace Li Zhang（TUDa-HWAI）

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：投机解码的 drafter 根本不需要自己"读"长上下文——目标模型已经读完了全部输入，drafter 只需**借用目标模型的一组注意力头（reader）**去查询目标模型的 KV Cache，就能在 4K 训练长度下泛化到 1M 输入，且自身 KV Cache 恒定不变。

**核心问题**：并行 drafter（DFlash / DSpark 等）在长输入上接受率崩塌（4K 时 5.37 tokens/step → 128K 时 1.16），因为它们在短序列上训练、却要自己 attend 全部输入位置；而长上下文训练昂贵、数据稀缺，滑动窗口方案又丢弃了远端上下文。

**核心创新**：LEND（Learn Near, Borrow Far）——每个 draft 层只用自己的权重 attend 最近 $W=128$ 个 token（near read），远端上下文则通过**冻结拷贝的目标模型某一组注意力头**（reader）读取目标 KV Cache（far read），并用 near read 计算的门控（gate）调节 far read 的注入强度。Reader 在 128K 上选定一次，即可服务所有 draft 层直到 1M。

**硬核收益**：
- Qwen3.5-4B 上，LendSpark 在 20 个 32K–1M 长输入集上平均 **4.91 tokens/step**（DSpark 1.87，LongSpark 3.36，长上下文训练版 3.73）；1M 处仍保持 **3.97–4.31**（DSpark 1.18–1.62）。
- SGLang 实测：32K–1M 解码加速 **3.1–3.4×**（Qwen3.5-4B）/ **3.3–3.6×**（9B），而 DSpark 在 128K 反而降到 **0.8–0.9×**（比目标模型单独跑还慢）。
- 显存：Qwen3.5-4B 上 LEND drafter 的 KV Cache 恒为 **2.5 MiB**，DSpark 在 1M 时需 **20 GiB**。
- 训练成本：仅用 ≤4K 序列训练，无需稀疏目标模型，无需长数据。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 长上下文解码的物理瓶颈

Agent 场景下输入可达百万 token（代码库、工具返回、多轮历史），而 decode 每步只产 1 个 token 却要读整个输入的 KV Cache——这是典型的 **Memory-bound（HBM 带宽受限）** 场景。投机解码通过"小模型提议 $k$ 个 token、大模型一次验证"把步数压缩，但前提是 drafter 的接受率（tokens accepted per step）足够高。

### 2.2 并行 drafter 在长输入上的三重困境

论文把现有方案归纳为三条路，每条都有硬伤：

1. **自建全量 KV Cache（DFlash / DSpark 默认）**：drafter 用自己的 K/V attend 每个输入位置。训练在 4K 上，推理到 128K 时接受率从 5.37 掉到 1.16——因为 drafter 的注意力只在训练长度内"见过"远端上下文。更糟的是，drafter 的 KV Cache 随输入线性膨胀：Qwen3.5 本身是混合模型（3/4 层用 linear attention 压缩 KV），drafter 却把它**重新放大 62.5%**，1M 时额外吃掉 20 GiB。
2. **长上下文训练（LongSpec / DFlash+LongAlign）**：能提升接受率，但训练昂贵、长数据稀缺，且**超过训练长度后依然衰减**——论文 Table 5 显示 DSpark 用 64K 序列加训 3 epoch 后，32K 达 4.35，但 128K 掉到 3.09、1M 掉到 2.79，几乎退化回 4K 滑动窗口的水平（2.69）。
3. **滑动窗口 / 摘要（Windowed-MTP、DLite、LongSpark）**：成本恒定，但丢弃远端上下文。LongSpark 读目标 Cache 的近期窗口 + 学习 query 生成的全局摘要，接受率卡在 2.88–4.00，且摘要是有损压缩。

### 2.3 关键观察：目标模型已经"读完了"

目标模型（如 Qwen3.5）本身经过长上下文训练，其 KV Cache 里已经存有全部输入的 K/V。论文的核心洞察是：**drafter 缺的不是"读的能力"，而是"读的位置"**——只要借用目标模型里那组擅长检索的注意力头（retrieval heads，Wu et al. 2025），drafter 就能以零训练成本获得 1M 级别的远端读取能力。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 发现：目标模型存在一个"Reader"

在 RULER needle 任务上（输入中一句话含答案），测量目标模型写答案时各组注意力头对 needle 句的注意力占比。由于 GQA 中多个 query head 共享一个 KV head，论文以 **KV head group** 为单位打分。在 128K 上排名第一的组，在 4K/128K/1M 上均领先：

- Qwen3.5-4B 上，该组对 needle 的注意力占比为 **0.82（4K）/ 0.79（128K）/ 0.71（1M）**——输入膨胀 256 倍，注意力几乎不衰减。
- 该组在 Qwen3.5 上是 layer 19 的 KV head 3（共 4 个 query head）；MiniCPM5-15B-A2.5B 上是 layer 20 的 KV head 1 的 4/16 个 query head。

**关键验证（Section 3.3）**：drafter 用自己的 hidden state 经冻结的 reader query 投影 $W^Q_{s,g}$ 生成 query，去读目标 Cache 中该组的 K/V（称为 far read）。结果：从 draft layer 2 起就能命中 needle（注意力占比 0.43–0.96，均匀读取仅 ≤0.01）；layer 3/4 在 1M 时达 **0.88 / 0.80**，甚至超过目标模型自身的 0.71。Layer 1 的 query 来自 mask token embedding（无输入信息），far read 接近均匀——这解释了为何 reader 应放在 layer 2 之后。

**为什么"冻结"优于"训练"**：Table 1 显示，冻结拷贝的 reader（4.51–4.81）优于训练 Q/K/V 的拷贝（4.19–4.44）；用 5 个不同组反而不如 5 层共用同一组（4.22–4.42 vs 4.54–4.83），因为 reader 若落在 layer 1 就失效；用两个最好的组仅提升 <1%（4.57–4.85）。**一个 reader 足够**。

### 3.2 LEND 的 Near Read（可学习）

沿用 DFlash/DSpark 的并行块提议：输入块 $\mathbf{Z}_\ell \in \mathbb{R}^{B\times d}$ 为最后接受的 token + $B-1$ 个 mask token。上下文特征 $\mathbf{C} \in \mathbb{R}^{t\times d}$ 由目标模型 $r$ 层的 hidden state 经带 RMSNorm 的投影 $W_c$ 融合而成。

与 DFlash 不同，LEND 只取 $\mathbf{C}$ 的最后 $W$ 行（near window，$W=128$）：

$$\mathbf{X}_\ell = [\mathbf{C}_{t-W+1:t};\, \mathbf{Z}_\ell], \quad \mathbf{Q}_\ell = \mathbf{Z}_\ell W^Q_\ell,\ \mathbf{K}_\ell = \mathbf{X}_\ell W^K_\ell,\ \mathbf{V}_\ell = \mathbf{X}_\ell W^V_\ell$$

$$\mathbf{h}^{\mathrm{near}}_\ell = \operatorname{softmax}\!\left(\frac{\mathbf{Q}_\ell \mathbf{K}_\ell^\top}{\sqrt{d_h}}\right)\mathbf{V}_\ell$$

**直觉**：从最近 128 个 token 续写，在任何输入长度下都是**同一个任务**——所以 4K 训练即可泛化。窗口固定 ⇒ near read 成本恒定，drafter 自身 KV Cache 只存窗口大小。

### 3.3 LEND 的 Far Read（借用，零可训练参数）

$$\mathbf{h}^{\mathrm{far}}_\ell = \operatorname{softmax}\!\left(\frac{\mathbf{Z}_\ell W^Q_{s,g}\, \mathbf{K}^{(s,g)\top}_t}{\sqrt{d_h}}\right)\mathbf{V}^{(s,g)}_t$$

其中 $W^Q_{s,g}$ 是 reader 的**冻结** query 投影，$\mathbf{K}^{(s,g)}_t, \mathbf{V}^{(s,g)}_t$ 直接取自目标 KV Cache。所有 draft 层共用同一个 $W^Q_{s,g}$，far read 无任何可训练权重。

### 3.4 门控融合：Near 决定 Far 的注入量

far read 只有 $G=4$ 个头，先 repeat $H/G$ 次对齐到层的 $H$ 个头，再由 near read 计算门控：

$$\mathbf{o}_\ell = \operatorname{rep}\!\left(\mathbf{h}^{\mathrm{far}}_\ell\right) \odot \sigma\!\left(\mathbf{h}^{\mathrm{near}}_\ell W^G_\ell\right) + \mathbf{h}^{\mathrm{near}}_\ell$$

$W^G_\ell \in \mathbb{R}^{Hd_h \times Hd_h}$ 是 LEND 给 draft 层增加的**唯一可训练矩阵**。直觉：near read 编码了"当前最近上下文在说什么"，它决定此刻是否需要远端信息（例如正在写答案句时 gate 打开，写无关内容时关闭）。之后接标准 $W^O_\ell$、残差与 FFN。

### 3.5 Dense 训练、Sparse 推理

- **训练**：目标模型对每条训练序列跑一次，产出 $\mathbf{C}$ 与 reader 的 K/V；far read 读取**全部位置**（direct），无需稀疏目标模型，全注意力与混合目标通吃。drafter 保留自己的 loss、数据与优化器——**DFlash/DSpark/DFly2 的训练流程完全不变**。
- **推理**：长输入时 far read 可只读 reader 头每轮为所有 draft 层选出的 **64-token block**（selection），共 1,024 个位置。选择分数在目标模型验证 pass 中计算，并**融合进 FlashAttention-3 kernel**，额外开销约 **1%**。选择无需训练。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**平台**：NVIDIA H100；目标模型 Qwen3.5-4B / 9B（混合注意力）、MiniCPM5-15B-A2.5B（全注意力）；drafter 统一 5 层、每步提议 7 token、融合目标 5 层 hidden state、复用 embedding 与 LM head；全部 drafter（含基线）用同一配方在 **≤4K 序列**上训练。

### 4.1 短输入（9 个通用集，Table 2）

即使短输入上，借用 reader 也优于自建注意力：LendSpark 平均 **4.72**（4B）/ **4.81**（9B），DSpark 为 4.52 / 4.71；LendFlash 全面超过 DFlash。提升 0.10–0.20 tokens/step。

### 4.2 长输入（20 个集，32K–1M，Table 3）

- 平均：LendSpark **4.91**（4B）/ **4.90**（9B），LendFlash 4.53 / 4.58，LongSpark 3.36 / 3.44，DSpark 1.87 / 1.89，DFlash 1.53 / 1.73。相对 DSpark/DFlash 提升 **2.6–3.0×**。
- 增益随长度放大：32K 时 1.5–2.7×，128K 时 2.9–5.0×（因基线从 2.03–3.09 崩到 1.05–1.54）。
- 128K 时 LendSpark 首 token 接受率 **90%**、7 个全接受 **40%**（DSpark 21% / 0%）。
- 1M 时 LSWE/RULER/MemAgent 保持 **3.57–4.69**；RULER 上目标答对的题 LendSpark 达 5.02（4B）/ 5.06（9B）。
- **非复制任务也有效**：不重复输入的轮次 LendSpark 3.96 vs LongSpark 3.21 vs DSpark 1.80；RULER 变量追踪/聚合任务 1M 时 3.20–4.62（DSpark 1.00–1.17）。
- 全注意力目标 MiniCPM5-15B-A2.5B：长输入平均 **3.94 vs 1.34**（2.9×），短输入与 DSpark 持平（差 ≤0.04）。

### 4.3 消融：窗口 vs 长训练（Table 5）

| Drafter | 32K | 64K | 128K | 1M | Avg |
|---|---|---|---|---|---|
| DSpark | 2.71 | 1.75 | 1.31 | 1.38 | 1.87 |
| DSpark + LongAlign(64K) | 4.35 | 4.12 | 3.09 | 2.79 | 3.73 |
| DSpark 4K 窗口 | 2.94 | 2.92 | 2.65 | 2.69 | 2.83 |
| **LendSpark (4K 训练)** | **4.88** | **5.18** | **5.10** | **4.13** | **4.91** |

长训练在超过训练长度后衰减到接近滑动窗口水平；LEND 用 4K 训练全面胜出。

### 4.4 速度与成本（SGLang，单请求）

- 32K–1M：LendSpark **3.1–3.4×**（4B）/ **3.3–3.6×**（9B）；DSpark 128K 时 **0.8–0.9×**；LongSpark 2.0–2.8×。
- 单轮 drafter pass 耗时：DSpark 从 1.63 ms（4K）涨到 **8.66 ms（1M）**；LendSpark 恒为 **1.89–1.97 ms**（near 128 + far 1,024 选中位置）。
- 1M 时每生成 token 耗时：LendSpark **4.56 ms** vs DSpark 21.37 ms vs 目标单独 15.80 ms vs LongSpark 6.85 ms。
- 多请求（$c=16$）：通用集加速从 2.88× 降到 2.45×（round 需跑 8 token 的 target + drafter，请求增多对 round 惩罚更大）；64K 流从 3.73× **升到 4.25×**（目标每步要 attend 全部请求的 ~1M Cache，而 round 一次读 Cache 服务 8 个 token，成本被摊薄）。DSpark 的 Cache 还挤占目标 KV pool，16 请求时实际只能跑 14 个。
- 吞吐（4,096 输出 token）：LendSpark 单请求 2.76–3.15×，16 请求 2.10–2.48×；输出越短 prefill 占比越高，256 token 时仅 1.24–1.59×。

### 4.5 组合性（Table 4）

LendSpark > LendFlash（DSpark 的 sequential head 仍有益）；LendFly2 接受率最高（4.82/4.91 通用集，长输入 5.00/4.92），但因 Hidden Correction 每步算 7 次输出分布，解码仅 2.12×（LendSpark 2.88×）——**接受率与单轮成本需权衡**。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **Agent / 长代码库 / 多轮工具调用**等输入 32K–1M、输出较长的 decode 主导负载——这是 LEND 收益最大的区间（3×+ 加速）。
- **混合注意力目标模型（Qwen3.5 类）**：LEND 避免 drafter 把被 linear attention 压缩的 KV 重新放大，显存收益尤其显著（2.5 MiB vs 20 GiB）。
- **已有并行 drafter 训练管线**：LEND 只改"怎么读"，DFlash/DSpark/DFly2 的 loss 与训练配方零改动，迁移成本极低。
- 全注意力目标（MiniCPM5）同样适用，无需稀疏注意力前提。

### 5.2 潜在代价与局限

1. **Reader 选择是离线一次性工作**：需在 128K needle 任务上对目标模型做头组打分，且对目标模型/层数敏感（选错组——如排名最后的组——接受率退化到 3.19–3.35，等同无 far read）。换目标模型需重选。
2. **Far read 仍随输入增长**：direct 模式下 far read 读全部位置；依赖 selection（1,024 位置）才能恒定成本，而 selection 需要目标模型验证 pass 中的 indexer 打分与 FA3 kernel 融合（约 1% 开销），工程实现有一定门槛。
3. **短输出场景收益有限**：RULER 类短答案任务几乎全是 prefill，任何 drafter 都难提升吞吐（256 token 输出时仅 1.24–1.59×）。
4. **高并发短输入下加速衰减**：通用集 16 请求时从 2.88× 降到 2.45×，且 drafter 额外占用 KV pool 会限制并发数。
5. **Layer 1 的 far read 无效**：mask token embedding 无信息，reader 必须从 layer 2 起生效——架构设计上需保证这一点。
6. **LendFly2 类高接受率变体的单轮成本**：Hidden Correction 多次前向抵消了接受率优势，实际部署需按 TTFT/TPOT 目标选型。

### 5.3 给推理 Infra 工程师的启发

- **"借用而非重建"的范式**：目标模型已经付出的计算（长上下文注意力、KV Cache）是免费资产。Drafter 不必复制能力，只需**复用目标模型的检索头 + Cache**，把"长上下文泛化"从训练问题转化为**架构路由问题**。
- **训练-推理长度解耦**：让 drafter 自身注意力永远只见固定窗口（任务不变性），把长度泛化外包给目标模型已训练好的 reader——这是用 4K 训练撬动 1M 推理的通用思路，可推广到其他"短训练、长推理"的模块（如 reward model、reranker）。
- **冻结优于微调**：reader 的 Q/K/V 冻结拷贝优于训练拷贝（4.51–4.81 vs 4.19–4.44），说明目标模型的检索头已是最优 query 生成器，drafter 的 hidden state 分布足够接近目标模型以复用其投影——**少训练参数 = 少过拟合 + 少工程复杂度**。
- **门控是低成本适配器**：仅一个 $W^G_\ell$ 矩阵就让 near read 决定 far read 的注入，是"冻结主干 + 轻量门控"的典范，可借鉴到多模态/多源上下文融合。
- **成本模型要按"轮"而非"步"算**：Eq. (6) $\frac{v}{v_{\text{target}}} = a \cdot \frac{t_{\text{step}}}{t_{\text{round}}}$ 清晰揭示了并发下加速比的分化——长输入时 round 摊薄 Cache 读取成本（加速上升），短输入时 round 的 8-token 验证成本占优（加速下降）。做容量规划时必须区分这两种 regime。

---

### 精读 4：vLLM-Omni 首日支持开源最大 MoE 扩散模型 MAGI-2
- **英文原标题**: MAGI-2 on vLLM-Omni: Day-0 Support for OpenSource Largest MoE Diffusion Model Dec 29, 2026 · 35 min read Serving MAGI-2 on vLLM-Omni. We measured how expert precision, sparse attention and weight prefetching affect memory use and generation time.
- **来源 / 类型**: vLLM Official Blog (blog) | **细分方向**: MoE 与分布式并行通信
- **综合评分**: 7.46 (AI 价值分: 7.8 / 热度分: 6.5)
- **原文链接**: https://blog.vllm.ai/blog/2026-12-29-magi2-day0

# 深度阅读报告：MAGI-2 on vLLM-Omni — 开源最大 MoE 扩散模型的 Day-0 推理工程解剖

---

## 1. 核心导读与一句话洞察 (TL;DR)

**核心问题**：MAGI-2 是 Sand.ai 发布的 482B 参数 MoE 扩散 Transformer（DiT），同时生成视频与立体声音频。其推理面临三重物理瓶颈叠加：**463.86B 路由专家权重**（BF16 下 864 GiB，8 卡每卡 108 GiB）造成的显存与 HBM 带宽压力、**226,800 视频 token 的稠密注意力**（每头 514 亿 token 对）造成的 $O(T^2)$ 算力爆炸，以及**多模态序列（视频+音频+文本+参考）** 带来的异构调度难题。

**核心创新手段**：vLLM-Omni 在 Day-0 适配中系统性地组合了四类手段——(1) **按路由头切分专家**（8 路 Ulysses 下每 worker 独占 2 个路由头及其 512 个专家），把 MoE 的 all-to-all 载荷压到每 token 每方向仅 512 维向量；(2) **FlashInfer 路由专家量化**（BF16 → MXFP8 → NVFP4）；(3) **Sol-Attn 块稀疏注意力**（64-token 块级摘要 + 自适应阈值，音频/文本/参考块强制稠密）；(4) **分布式逐层卸载（DLO）+ 交错预取**，用 resident 层覆盖 streamed 层的权重拷贝延迟。

**硬核收益**：
- NVFP4 路由专家将峰值显存从 **173.42 GiB 降至 89.41 GiB（-48.4%）**，生成时间几乎不变（113.36 s → 111.58 s，作者明确声明 1.78 s 差异不可复现）。
- Sol-Attn 在 8×RTX PRO 6000 上使纯文本请求从 **128.97 s → 79.32 s（1.63×）**，三类输入几何平均 **162.74 s → 106.47 s（1.53×，省 34.6%）**；单算子层面 93,795 token 达 **3.55×**。
- 8×B300 优化构建将三类 10 秒请求中位数均值从 **131.12 s → 120.57 s（8.0%）**；4×B300 从 **306.87 s → 246.03 s（19.8%）**。
- DLO 预取在 10 秒片段上 **99.06% 的拷贝时间与计算并行**，全部 92 次可匹配拷贝均在消费层启动前完成。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 扩散 DiT 的推理负载特征与 LLM 的根本差异

MAGI-2 的推理不是自回归 decode，而是 **16 步 Euler 去噪**，每步对完整序列做一次 40 层前向。这带来两个与 LLM serving 截然不同的特征：

1. **序列长度极端且固定**：10 秒 720p@25fps = 250 帧 → latent 网格 63 个时间片 × 45×80 空间位置 = **226,800 视频 token**，加 431 音频 token。注意力复杂度 $\propto T^2$，稠密注意力每头需评估 $226800^2 \approx 5.14 \times 10^{10}$ 个 token 对。
2. **权重反复全量读取**：16 步 × 40 层，每步都要读一遍被路由选中的专家权重。路由虽把每 token 计算限制在 4,096 专家中的 128 个，但**权重库本身不缩小**——36 层共 463.86B 路由参数必须常驻或流式可达。

### 2.2 三重瓶颈的定量拆解

**瓶颈一：显存容量（Memory Capacity）**
每个专家有 3 个权重矩阵连接宽度 512 与 2,048，BF16 下 **6 MiB/专家**。36 个 MoE 层 × 4,096 专家 × 6 MiB = **864 GiB 路由权重**，8 卡均分即 **108 GiB/GPU**，仅专家就吃满 H100/H200 的 80GB HBM。这是必须量化或卸载的硬约束。

**瓶颈二：HBM 带宽（Memory-bound 权重流）**
即使量化到 NVFP4，每步仍需从 HBM 读取全部被选专家权重。4×B300 上全 40 层流式需每 GPU 每步拷贝 **71.61 GiB**；8×H100 上 32 层流式需 **70.79 GiB/步**。若拷贝不能与计算重叠，这部分直接变成墙钟时间。

**瓶颈三：注意力算力（Compute-bound $O(T^2)$）**
量化专家后注意力负载**完全不变**——这是原文的关键洞察："Quantizing the experts leaves the attention workload unchanged." 稠密注意力在长序列下成为新的主导项，尤其在 RTX 5090/PRO 6000 这类算力相对 HBM 带宽更充裕的消费/工作站级 GPU 上。

### 2.3 之前方法为何不够好

- **标准 vLLM/SGLang 的 PagedAttention + 连续批处理**面向自回归 decode 的 KV Cache 管理，对扩散模型的"全序列每步重算、无 KV 复用"范式无的放矢。
- **常规张量并行切分专家**会导致 all-to-all 载荷随激活专家数（top-8 × 16 头 = 128）线性膨胀；MAGI-2 的 MHL MoE 结构（16 个独立路由头，各管 256 专家池）恰好允许**按头切分**，把通信压到最小。
- **通用稀疏注意力（如纯块稀疏）**会破坏跨模态条件——音频必须能 attend 到视频运动（杯子落碟的声音要对齐画面），因此必须对含音频/文本/参考的块强制稠密，这是通用 kernel 不处理的语义约束。
- **朴素 offload**（逐层同步拷贝）在注意力加速后反而暴露预取 stall：H100 上切到 Sol-Attn 后，4 秒片段有 **256/4096（6.25%）预取未及时完成**，累计等待 180 ms/GPU。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 模型结构与联合去噪

MAGI-2 为 40 层 DiT：**2 dense + 36 MoE + 2 dense**，隐藏宽度 6,144，含 4 条残差流由 **manifold-constrained hyper-connections (mHC)** 连接。GQA 为 64 query 头 / 8 KV 头 / 每头 128 维。条件输入来自 Qwen3.5-27B 文本特征、Wan2.2 视觉 latent、εar-VAE 音频 latent。

关键设计：**视频与音频打包进同一序列**，16 步去噪中每步同时更新两流。二者噪声调度不同（video shift 7，audio shift 3），但**注意力跨模态共享**——这正是音频能条件化于视频运动的机制。首帧锁定（locked first frame）在采样全程固定。

### 3.2 MHL MoE 与按路由头切分（核心通信优化）

MAGI-2 的 MoE 是 **multi-head latent MoE**：16 个路由头，每头从自己的 256 专家池选 top-8，故每 token 激活 $16 \times 8 = 128$ 个专家（占该层 4,096 的 3.1%）。

**切分策略**：8 路 Ulysses 下，每 worker 拥有 2 个路由头及其全部 512 个专家。这样专家选择与输出合并**完全本地化**，无需跨卡协调路由决策。

**两阶段 all-to-all 流程**（序列长度 $T$ 可被 8 整除）：

1. **投影 + 第一次 all-to-all**：每 worker 把自己持有的 $T/8$ 个 token 从 6,144 维投影为 16 个 512 维向量，张量形状 $[T/8, 16, 512]$。all-to-all 后每 worker 拿到**完整序列**上属于自己 2 个头的部分，形状 $[T, 2, 512]$。
2. **本地专家计算**：对每 token 每头，对 256 专家打分，跑 top-8，加权求和。FlashInfer 按专家分组 token 行以复用权重，跨专家批处理矩阵乘；gate+up 合并投影后接 clamped SwiGLU，down 投影返回 512 维，**FP32 累加加权和**，输出 BF16 供第二次 all-to-all。
3. **第二次 all-to-all + 还原**：结果回到原 token 切片所属 worker，拼接 16 个向量，投影回 6,144 维，加上共享专家与模态特定输出。

**通信载荷的关键洞察**：激活在**专家选择之前**发送、在**归约之后**返回，因此每 token 每方向每头只传 **1 个 512 维向量**，即使每头激活 8 个专家也不膨胀。两种布局元素总数相同（$T/8 \times 16 \times 512 = T \times 2 \times 512$），是纯粹的**重排而非复制**。MoE 分支复用 Ulysses 进程组，但 16 个路由头与注意力的 64 个 query 头相互独立。

### 3.3 专家量化：BF16 → MXFP8 → NVFP4

量化仅作用于**路由专家**，注意力、共享专家及其他分支保持原精度。实测（8×B300，café 10 秒片段）：

| 配置 | 时间 (s) | 峰值 (GiB) | RGB 误差 |
|---|---|---|---|
| Native BF16 | 116.05 | 166.98 | 参考 |
| FlashInfer BF16 | 113.36 | 173.42 | 1.44 |
| FlashInfer MXFP8 | 114.15 | 114.73 | 2.37 |
| FlashInfer NVFP4 | 111.58 | 89.41 | 7.23 |

**解读**：NVFP4 将峰值从 173.42 → 89.41 GiB（**-48.4%**），但 RGB 平均绝对误差（0–255 尺度）从 1.44 升到 7.23。注意**即使两个 BF16 实现也产生不同像素**（误差 1.44），说明 kernel 实现差异本身就有数值影响。作者诚实声明：三次 FlashInfer 运行时间差在 3 秒内，1.78 s 加速不可依赖；且**未评估音频质量与唇形同步**。这是重要的工程诚实——量化收益主要在显存，而非速度。

### 3.4 Sol-Attn：块稀疏注意力的语义约束设计

**机制**：序列按 64 token 分块。对每个 query 块、每个头，用**块均值 query 与块均值 key 的打分**估计哪些 key 块值得全 token 级注意力。阈值设为**估计均值加一个估计标准差**。

- **全精度评估**：当前块、紧邻块、以及打分超阈值的块。
- **近似评估**：其余块用 **key 均值 + value 之和**（按块长度加权）计算注意力贡献。

**跨模态保护（关键）**：任何含音频、文本或参考 token 的块**双向强制稠密**，包括跨越视频/音频边界的块。原因：视频 token 的变化会影响后续去噪步的音轨，必须保持双向信息流。

**算子级实测**（合成输入 93,795 token，89,887 标为视频，约 23/24 为视频）：

| 有效 token | RTX PRO 6000 | RTX 5090 |
|---|---|---|
| 12,654 | 1.94× | 1.90× |
| 46,963 | 3.30× | 3.15× |
| 93,795 | 3.55× | 3.31× |

加速比随序列长度增长。227,295 token 时相对 L2 差异为 0.762（PRO 6000）/ 0.730（5090）——这是**随机输入上的算子输出差异**，不代表真实提示词质量。

**端到端视频生成**（8×RTX PRO 6000，NVFP4 专家）：

| 输入 | 稠密 (s) | Sol-Attn (s) | 加速 | 帧 SSIM |
|---|---|---|---|---|
| 纯文本森林 | 128.97 | 79.32 | 1.63× | 0.677 |
| 锁定首帧 | — | — | 1.73× | 0.799 |
| 混合参考 | — | — | 1.27× | 0.899 |

几何平均 **162.74 → 106.47 s（1.53×）**。注意 SSIM 0.677 说明纯文本场景视觉差异不小（树枝构图不同、Sol-Attn 版本更安静），SSIM 不捕捉音量或音画对齐。

**硬件依赖性（重要发现）**：

| 8 GPU | Text | First frame | Mixed |
|---|---|---|---|
| RTX PRO 6000 | 1.63× | 1.73× | 1.27× |
| H100 | 1.21× | 1.07× | **0.91×** |
| H200 | 1.23× | 1.08× | **0.93×** |
| B200 | 1.26× | 1.05× | **0.68×** |

混合参考（图+视频+独立音轨）使序列从 93,795 增至 123,145 token，**额外参考块保持稠密**，在 H100/H200/B200 上反而变慢（B200 上 54.48 → 79.76 s，多 25.28 s）。只有 RTX PRO 6000 三类输入全胜。作者建议：**H100/H200/B200 的混合参考场景保留稠密注意力**。

### 3.5 DLO 与预取-计算重叠

**交错驻留策略**：4×B300 上每 worker 拥有 4 个路由头/层，全 BF16 常驻需 216 GiB/GPU。trace 中保留 28/40 层驻留，12 层用 DLO 流式。每 GPU 每去噪步拷贝 **71.61 GiB**。

**交错设计**：层 8 从 buffer A 读权重时，copy stream 填充 buffer B 供层 11 使用；层 9、10 驻留，提供**三层计算窗口**覆盖传输。

**实测（4×B300）**：

| 每 GPU | 10 s 片段 | 3 s 片段 |
|---|---|---|
| 两步 DiT | 30.393 s | 5.294 s |
| 权重拷贝 | 3.100 s | 3.129 s |
| 计算外拷贝时间 | 29.25 ms | 178.26 ms |
| 与计算并行比例 | **99.06%** | 94.30% |
| 最小提前量 | 330.49 ms | 15.60 ms |

全部 92 次可匹配拷贝均在消费层启动前完成。但短片段仍有 178.26 ms 拷贝落在计算外——**拷贝可与 collective 重叠并满足 deadline，却不与 compute kernel 重叠**，这是微妙的调度细节。

**H100 预取 stall 诊断**（8×H100，FP8 专家，8 层驻留，32 层流式 70.79 GiB/步，中位拷贝 ~44 ms）：

| 最小余量 | 4 s 片段 | 10 s 片段 |
|---|---|---|
| Dense | 提前 24.25 ms | 提前 313.84 ms |
| Sol-Attn | **晚 10.66 ms** | 提前 118.94 ms |

16 步 × 8 GPU × 32 层 = 4,096 次预取。4 秒片段下 Sol-Attn 有 **256 次（6.25%）未及时完成**，累计等待 180 ms/GPU。但服务时间仍从 62.16 → 39.81 s（注意力加速收益大于 stall 代价）。10 秒片段全部按时，263.30 → 141.90 s。

**层驻留权衡（8×B200，FP8 专家，4 秒请求）**：

| 指标 | 8 驻留 | 22 驻留 |
|---|---|---|
| 初始拷贝/请求 | 348.0 ms | 956.7 ms |
| 每步权重流量 | 70.52 GiB | 39.80 GiB |
| 每步计算外拷贝 | 185.9 ms | 110.6 ms |
| 40 层/步 | 1,814.7 ms | 1,797.8 ms |

22 层驻留使每步流量降 **43.6%**，但 40 层 pass 仅省 16.9 ms（0.9%），初始拷贝多 608.7 ms/GPU。**结论：驻留层数增加对单步收益微弱，因为拷贝已被良好隐藏**；两种配置产出相同 MP4 hash。

### 3.6 离线延迟优化（InferRSI）

| 10 秒请求 | 8×B300 前→后 | 4×B300 前→后 |
|---|---|---|
| 纯文本 | 127.449 → 116.970 s | 301.345 → 241.086 s |
| 图+视频+音轨 | 132.992 → 122.406 s | 305.442 → 248.565 s |
| 首帧+混合参考 | 132.924 → 122.341 s | 313.807 → 248.436 s |
| 三中位数均值 | 131.122 → 120.572 s (**8.0%**) | 306.865 → 246.029 s (**19.8%**) |

8 卡优化覆盖专家 kernel、注意力调度、解码；4 卡额外引入自动 kernel/传输选择与 host 侧权重 staging。**数值一致性**：8 卡 45 对数组全部精确匹配，4 卡 72 对无字节变化（仅限稠密 BF16 对比）。

### 3.7 华为 Ascend 950 的 MindIE-SD 路径

**EagleQBSA 稀疏注意力**：RainFusion 后端对每 query 块、每头独立排序 key 块。前 2 步与后 2 步（共 4/16）用全块，其余 12 步稀疏但含文本/音频/首帧 latent 的块双向稠密。量化策略精细：Q/K 按块 INT8（块内聚类），V 按通道 FP8（值域更宽）。kernel 在 Cube→Vector 传输时**转置分数**，使 Vector 单元并行归约列对求行最大值与和。softmax 概率 FP16→FP8 转换用 `inner_precise=6`（两次 FP16 乘法）而非 mode 4 的位运算近似。

**fused_mhmoe 四阶段**：投影+all-to-all → 本地打分 top-8 → 专家计算+加权合并（含共享与模态特定专家）→ 回传+投影回 6,144。两次交换可与投影重叠，Cube/Vector 流水化减少 HBM 往返。

**混合精度专家**：路由专家 MXFP4（W4A4），共享/模态专家 MXFP8（W8A8），每 32 权重共享一个 scale，激活在消费时量化避免额外内存往返。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**硬件平台**：8×B300（主实验）、8×RTX PRO 6000 Blackwell Server Edition、8×H100/H200/B200、4×B300、8×Ascend 950、8×Intel D-series、8×MTT S5000。

**负载**：café 提示词 1280×720@25fps、16 步、seed 42；森林提示词 4 秒/10 秒；混合参考（图+视频+音轨）。输出 102 帧 + 44.1 kHz 立体声。

**消融贡献排序**：
1. **专家量化（显存）**：NVFP4 省 84.01 GiB（-48.4%），速度几乎不变 → 主要价值是**容量而非吞吐**。
2. **Sol-Attn（算力）**：RTX PRO 6000 上端到端 1.53× 几何平均，单算子 3.55× → **最大吞吐贡献者**，但强硬件依赖（B200 混合参考 0.68× 倒退）。
3. **DLO 预取重叠**：99.06% 并行率，但驻留层数从 8→22 仅省 0.9% 单步 → **预取已足够好，边际收益递减**。
4. **InferRSI 构建优化**：8 卡 8.0%、4 卡 19.8% → 低卡数下 kernel/传输选择收益更大。

**关键反直觉发现**：
- 注意力加速会**暴露预取 stall**（H100 4 秒片段 6.25% 预取迟到），说明子系统优化需联合调优。
- 稀疏注意力在**混合参考场景可能倒退**（B200 0.68×），因为参考块强制稠密使有效稀疏率下降。
- 两个 BF16 实现产出不同像素（误差 1.44），**数值等价性不能假设**。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 适用场景

- **长序列多模态扩散生成**（视频+音频联合），尤其是序列长度 >50K token、视频 token 占比 >90% 的纯文本/首帧条件场景。
- **显存受限部署**：NVFP4 路由专家使 482B 模型可在 8×80GB 级 GPU 上以 89 GiB 峰值运行，是容量敏感场景的首选。
- **工作站/消费级 GPU 集群**（RTX PRO 6000/5090）：Sol-Attn 收益最大（1.53–1.73×），因这些卡算力/带宽比更适合稀疏化。
- **低卡数离线批处理**：4×B300 上 InferRSI 带来 19.8% 提升。

### 潜在代价与局限性

1. **质量-显存权衡未闭环**：NVFP4 RGB 误差 7.23，且**音频质量与唇形同步完全未评估**——对音视频联合生成这是关键缺口。
2. **稀疏注意力的硬件与输入敏感性**：H100/H200/B200 混合参考倒退（0.68–0.93×）；Sol-Attn 需 0.5.0 + CuTe DSL，且与 Ring/AllGather-KV/确定性模式/窗口注意力互斥。
3. **单次测量**：多数端到端数字基于**每配置一次请求**（开发权重），作者明确声明 1.78 s 差异不可复现；B200 驻留实验仅 profile 3 步，无法确定完整请求谁更快。
4. **数值非确定性**：Sol-Attn、FP8、MXFP8、NVFP4、Cache-DiT、窗口注意力**都会改变输出**；只有稠密 BF16 对比做了字节级一致性验证。
5. **配置耦合复杂**：FlashInfer 要求 eager CUDA、Ulysses 8、DiT TP1、固定 BF16 源权重、禁用确定性/HSDP/LoRA/mmap cache，切换格式需重启服务。
6. **跨平台验证不完整**：910B/950DT HTTP 配方、MUSA 无 pinned cache 运行均"待验证"。

### 给推理 Infra 工程师的启发

1. **按结构切分而非按张量切分**：MHL MoE 的 16 个独立路由头是天然的通信边界。识别模型结构中的"独立子空间"（路由头、注意力头）并据此切分，可把 all-to-all 载荷压到理论最小（每 token 每方向 1 个 512 维向量），这比通用张量并行优雅得多。
2. **量化优先解决容量，再谈速度**：NVFP4 的 48.4% 显存收益远大于其速度收益。在扩散模型场景，**显存决定能否部署，速度决定部署多快**——先量化解锁容量，再用稀疏注意力提吞吐。
3. **稀疏化必须尊重语义依赖**：跨模态（音视频）、条件（文本/参考）块强制稠密是正确性前提。通用稀疏 kernel 需要"语义保护块"接口。
4. **子系统优化要联合调优**：注意力加速会暴露预取 stall（H100 6.25% 迟到）。任何单点加速都应重新审视流水线余量，必要时用 resident 层做"计算缓冲垫"。
5. **预取重叠的度量要区分"与 collective 重叠"和"与 compute 重叠"**：短片段 178 ms 拷贝落在计算外却仍满足 deadline，说明**deadline 满足 ≠ 完全隐藏**，需用 CUDA event 精确测量 copy-completion 到 compute-wait 的间隔。
6. **诚实报告单次测量与数值差异**：作者明确标注不可复现的 1.78 s、未评估音频、BF16 实现间 1.44 误差——这种工程诚实应成为 benchmark 报告的标准。

---

**一句话总结**：MAGI-2 的 vLLM-Omni 适配是一份教科书级的"**结构感知切分 + 容量导向量化 + 语义保护稀疏 + 预取-计算交错**"四板斧工程实践，其最大价值不在单点加速数字，而在于揭示了扩散 MoE 推理中**显存、算力、通信、预取四者相互牵制**的系统性权衡，以及"注意力加速反而暴露预取瓶颈"这类必须联合调优的深层耦合。

---

## 三、48 小时全量相关内容清单与简介 (73 篇)

#### 1. [From Requests to Programs: Agent-Aware Scheduling in vLLM-Router Dec 28, 2026 · 33 min read How vLLM-Router optimizes throughput and latency for multi-turn agent inference by balancing cluster load and reusing cached work across turns. AgentX results on NVIDIA H20-3e and Ascend 9...](https://blog.vllm.ai/blog/2026-12-28-vllm-router-agent-aware-scheduling) （vLLM-Router 的 Agent 感知调度：从请求到程序的多轮推理优化）
- **来源**: vLLM Official Blog | **方向**: 推理引擎与集群调度 | **评分**: 8.2
- **内容介绍**: vLLM 官方博客详解 vLLM-Router 如何针对多轮 Agent 推理进行调度优化：将 Agent 会话视为“程序”而非孤立请求，通过跨轮次复用已缓存的前缀 KV 工作、在集群层面平衡负载，降低多轮交互的重复 prefill 与排队延迟。文中给出 AgentX 在 NVIDIA H20-3e 与昇腾 910C 上的实测结果，展示吞吐与延迟收益。该工作把调度粒度从单请求提升到会话/程序级，对 Agent 场景下长上下文反复重算的推理瓶颈具有直接工程价值。

#### 2. [From Vendor Forks to Native Plugins: Inside vLLM Ascend's Plugin Architecture and Evolution Dec 28, 2026 · 17 min read Two years after vLLM's hardware plugin RFC, here is how vLLM Ascend evolved across multi-process hooks, CustomOp and PluggableLayer dispatch, customized KV cache...](https://blog.vllm.ai/blog/2026-12-28-vllm-ascend-hardware-plugin) （vLLM Ascend 插件架构演进：从厂商分支到原生插件）
- **来源**: vLLM Official Blog | **方向**: 异构硬件与端侧推理 | **评分**: 7.76
- **内容介绍**: 回顾 vLLM 硬件插件 RFC 两年后 vLLM Ascend 的架构演进：从早期厂商 fork 走向原生插件，覆盖多进程 hook、CustomOp 与 PluggableLayer 分发、定制化 KV Cache 管理、ACLGraph 图捕获以及跨仓库 CI 体系。文章系统梳理了昇腾后端如何在不侵入主仓的前提下接入算子与内存管理，为国产加速卡适配 vLLM 提供了可复用的工程范式，对异构推理生态建设有较高参考价值。

#### 3. [LEND: Ultra-Long-Context Speculative Decoding Needs Only One Reader](https://arxiv.org/abs/2612.45079) （LEND：超长上下文投机解码只需一个读者）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.72
- **内容介绍**: 针对长上下文投机解码中草稿模型需长上下文训练且 KV Cache 膨胀的问题，LEND 发现目标模型已有注意力头组能聚焦答案句，遂让草稿层仅关注最近 token，并通过冻结的该头组读取目标模型 KV Cache 获取远距离上下文。训练仅用 4K 输入即可泛化至 1M，KV Cache 固定大小。在 Qwen3.5-4B 上，LendSpark 平均每步接受 4.91 token（DSpark 为 1.87），1M 时仍达 3.97-4.31；SGLang 中解码加速 3.1-3.4 倍。

#### 4. [MAGI-2 on vLLM-Omni: Day-0 Support for OpenSource Largest MoE Diffusion Model Dec 29, 2026 · 35 min read Serving MAGI-2 on vLLM-Omni. We measured how expert precision, sparse attention and weight prefetching affect memory use and generation time.](https://blog.vllm.ai/blog/2026-12-29-magi2-day0) （vLLM-Omni 首日支持开源最大 MoE 扩散模型 MAGI-2）
- **来源**: vLLM Official Blog | **方向**: MoE 与分布式并行通信 | **评分**: 7.46
- **内容介绍**: 介绍在 vLLM-Omni 上 Day-0 部署开源最大规模 MoE 扩散模型 MAGI-2 的工程实践，重点测量专家精度（expert precision）、稀疏注意力与权重预取（weight prefetching）对显存占用和生成时间的影响。文章面向扩散模型推理中 MoE 专家权重体量大、访存密集的瓶颈，给出精度与预取策略的权衡数据，为多模态/扩散推理引擎的显存与延迟优化提供实证参考。

#### 5. [Extracting a Bit More from Microscaling Formats](https://arxiv.org/abs/2612.45276) （从微缩放格式中再榨取一位：MXpand(4,6) 权重格式）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 7.42
- **内容介绍**: MXpand(4,6) 利用 AMD Instinct MI355X 上 MXFP4 与 MXFP6 峰值吞吐相同、且 LLM 权重组的 E8M0 缩放范围未用满两个机会，设计一种保持 4.25 bits-per-value 的权重格式：用可用缩放位在来自 FP6 格点的 4-bit 码本间选择，4-bit 索引解包为 FP6 操作数并以原生 MXFP6 算术执行。码本通过格点约束搜索构建，结合 GPTQ 等离线量化方法评估组级码本与缩放选择，并探索瓦片局部解包与一次解码复用两种策略。在 MI355X 服务实验中，MXpand 支持单 GPU 运行 Llama 3.1 405B，输出吞吐达现有优化双 GPU FP8 参考的 1.74 倍。

#### 6. [TreeStack: Bounded-State Tree Verification for Language Models with Recurrent Layers](https://arxiv.org/abs/2612.44947) （TreeStack：面向含循环层语言模型的有界状态树验证）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.42
- **内容介绍**: 针对含循环层模型树状投机解码中兄弟分支覆盖父状态、需克隆大量状态的问题，TreeStack 提出无快照的精确循环树验证器：采用 Ershov-Last 调度使活跃辅助状态槽达到对数下界，跨循环层共享栈，配合无快照短卷积与融合跨层状态提交；在共享批预算下用 LexTopK 确定性选择祖先闭合子树。在 SGLang 中实现，覆盖 Gated DeltaNet、Kimi Delta Attention、Mamba-2 等模型，每请求循环验证内存降低 28-70 倍，扩展 KV 与前缀缓存容量。

#### 7. [Sol-Attn2: Unifying Attention Sparsification and Quantization for Efficient Video Generation](https://arxiv.org/abs/2612.45446) （Sol-Attn2：统一注意力稀疏化与量化以加速视频生成）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 7.35
- **内容介绍**: Sol-Attn2 针对扩散 Transformer 视频生成中长序列二次注意力瓶颈，指出在 Blackwell GPU（如 B300）上简单叠加块稀疏与 4-bit 矩阵乘无法复合加速，因为延迟被 softmax 开销和 I/O 密集的逐块键平滑主导。它利用未选中块质心近似所需的粗粒度分数与逐块键平滑分数一致，在一次在线 softmax 中实现“精确或近似”执行与“近似即平滑”：未选中块复用粗分数做质心近似，选中块执行 4-bit 注意力并将粗分数折回作为键平滑补偿，零额外 HBM I/O。同时通过次正规映射编码将注意力分数直接转为 NVFP4 概率，绕过慢速特殊函数。

#### 8. [CacheSplice: An Efficient Self-Speculative System for Long-Context Large Language Model Inference](https://arxiv.org/abs/2612.45583) （CacheSplice：面向长上下文 LLM 推理的高效自投机系统）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.35
- **内容介绍**: 针对长上下文推理中 KV Cache 占用 GPU 内存与解码速度瓶颈，CacheSplice 提出低比特 KV 表示驻留 GPU 用于草稿，残差位卸载至主机内存；通过混合精度验证仅对重要条目拼接残差位，其余使用低比特 KV，并开发直接计算低比特 KV 的高效注意力内核。在 A100 上，GPU 内 KV Cache 减少最高 5.5 倍，解码吞吐较 vLLM 提升最高 3.3 倍，精度与全精度推理匹配。

#### 9. [ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090](https://arxiv.org/abs/2612.47041) （ZeroLattice：在单张 32GB RTX 5090 上以 2M 上下文运行 95B 语言模型）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 7.35
- **内容介绍**: 95.2B 的 Mistral 5 Nano 原生 4-bit 需 58GB，超出 32GB RTX 5090，权重溢出到内存则速度跌至 3.3 tok/s；且每 token 读取字节中 87.7% 为非 MoE 部分，Python 开销、KV 增长与循环状态回滚进一步拖慢 GPU。ZeroLattice 用 C++20/CUDA 独立引擎在 420W 功耗墙内将全模型驻留显存、零主机权重卸载，结合混合精度压缩与双流执行、快速词表筛选、Linux 大页与 NVMe 分层的 2-bit 稀疏 KV 压缩，以及带精确循环回滚的压缩投机草稿器。实现 320–333 tok/s 原始解码、10k tok/s prefill 与 2M token 单卡上下文驻留，AIME 2025 得分 93.33%。

#### 10. [PinForge-QuasiQuant: GPU-Native DC-Centered Hadamard Lloyd-Max KV-Cache, Live 4K-16K transformers.Cache, and 36/36-Win Vector Compression](https://arxiv.org/abs/2612.42842) （PinForge-QuasiQuant：GPU 原生 DC 中心化 Hadamard Lloyd-Max KV-Cache 编解码与 4K-16K 实时压缩）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.35
- **内容介绍**: 针对长上下文解码中 KV Cache 主导显存与带宽的问题，本文发现 Qwen2.5 第 0 层 Key 存在极端静态通道偏置（DC 能量占比 99.95%），证明先减通道均值再正交旋转可将旋转后 Key MSE 降低 450~2000 倍。PinForge-QuasiQuant 采用零训练字节打包编解码：FP16 均值减法、两轮交错 FWHT、Panter-Dite 高斯 Lloyd-Max 量化与逐 token MMSE 缩放，并提供 Triton CUDA 与 MLX Metal 融合内核。A100 上 16K token×28 层 4-bit 仅 22.9ms（较 PyTorch 快 4.48 倍），KV 显存从 899MB 降至 233MB（4-bit）与 121MB（2-bit），保持 86.1% BF16 速度。

#### 11. [REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash](https://arxiv.org/abs/2612.46785) （REDKNOT-MLA：DeepSeek-V4.1-Flash 上多智能体系统的跨前缀深度状态复用）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.35
- **内容介绍**: 多智能体工作流以 DAG 形式反复消费相同源文件、工具输出和检索文档，但角色提示不同导致精确前缀缓存失效，未缓存 prefill token 占 44%-69%，关键路径上达 54%-87%。REDKNOT-MLA 在 DeepInfer 之上为 DeepSeek-V4.1-Flash 实现非侵入式跨前缀深度状态复用运行时，部署于 8 卡华为昇腾 950DT NPU 集群，在不牺牲精度的前提下大幅降低多智能体推理成本。

#### 12. [LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex](https://arxiv.org/abs/2612.44721) （LLaDA3.0-Live：实时全双工中的听、说与委托）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 7.35
- **内容介绍**: LLaDA3.0-Live 是开源全双工语音到语音模型，集成流式音频编码器、7.9B MoE 语言主干 Thinker（1.3B 激活）和流式音频解码器 Talker。为降低延迟，Thinker 在共享主干中联合优化自回归与块扩散目标实现自投机解码，Talker 首帧延迟约 10ms 并细粒度控制韵律情感。模型在对话动态基准得分 94.3（600ms 中断、990ms 恢复延迟），Full-Duplex-Bench v3 得分 53，流式语音合成质量超越 GPT-Realtime-2。

#### 13. [Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models](https://arxiv.org/abs/2612.46794) （Read Once, Loop Many：循环语言模型的高效长上下文解码）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.27
- **内容介绍**: 循环语言模型每 token 多次复用同一层块，每次循环都重读整个 KV Cache，4K 上下文 32 次循环单 token 读取 11GB，64 并发时占解码步 82%。ROLM 将上下文分块视为 MoE 专家，在 32 次循环中仅 3 次全专家运行，其余循环仅执行路由与最可信单专家，无需训练与校准。在 vLLM 中将注意力内存流量降至 15%，Huginn 解码步快 3.3 倍，Dory2.0-4B 在 128K 上下文快 1.7 倍，精度损失在 1 点内。

#### 14. [Draft Sparse Attention for Parallel Speculative Decoding](https://arxiv.org/abs/2612.46644) （DSparse：面向并行投机解码的草稿稀疏注意力）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.2
- **内容介绍**: 针对并行投机解码中草稿阶段延迟随上下文增长的问题，论文提出 DSparse：通过注意力重构（Attention Reconstruction）策略复用目标模型已计算的注意力权重，无需额外 indexer 即可选出 Top-K 最相关上下文作为草稿模型的稀疏 KV，降低 KV Cache 传输开销与草稿延迟；并引入局部增强接管局部依赖建模，使稀疏注意力专注长程检索。在 DFlash 与 DSpark 上，DSparse 的接受长度优于 SWA 与 LongSpark，甚至超过原生全注意力基线。

#### 15. [RelaySpec: Adapting Frozen Speculative Drafters With Linear Maps](https://arxiv.org/abs/2612.46444) （RelaySpec：用线性映射适配冻结的投机采样草稿模型）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.2
- **内容介绍**: RelaySpec 解决依赖目标模型中间特征的投机草稿模型难以跨目标复用的痛点：当目标模型更换或 LoRA 微调导致特征偏移/维度变化时，草稿模型性能骤降。该方法冻结草稿 Transformer，仅学习新目标特征到草稿输入空间的线性变换。将 Qwen3-4B 草稿迁移至 Qwen3-8B 时，在数学、代码、对话任务上达到原生草稿吞吐的 94–100%；反向迁移达 88–97%；混合数据单次拟合在 Spec-Bench 上达 99.4%。跨模型族适配 Llama3.1-8B 时加速 1.83 倍；在五个 LoRA 微调目标上平均加速未适配 DFlash 草稿 1.40 倍，最高 2.42 倍。在 vLLM 服务中，一个冻结草稿可同时服务 Qwen3-4B、其 LoRA 微调版和 Qwen3-8B，吞吐达基线的 2.91–3.83 倍。

#### 16. [Efficient Serving of LLM Agents on MoE Models](https://arxiv.org/abs/2612.44757) （MoE 模型上 LLM Agent 的高效服务）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 7.2
- **内容介绍**: 针对 MoE 模型服务 Agent 工作流时专家数据移动瓶颈，提出“slice”抽象表示请求在 Agent 工作流中的角色，发现每个 slice 偏好激活特定专家块。系统在生成前已知 slice，据此将请求调度到专用 GPU 池，提升专家局部性，并提前预取专家工作集（支持 CPU DRAM 卸载与多 GPU 场景）。在 SGLang 中实现，相同 TBT 预算下，专家并行解码吞吐提升最高 1.40 倍，CPU DRAM 卸载提升 1.45 倍，单 GPU 提升 1.39 倍。

#### 17. [Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding](https://arxiv.org/abs/2612.47059) （Bifocal：面向长上下文投机解码的近私有与远共享解耦 KV 草稿）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.2
- **内容介绍**: 长上下文投机解码中，O(1) 滑窗草稿丢失远距证据，全历史草稿的 O(L) KV 缓存又挤占并发请求或需主机卸载。Bifocal 保留 O(1) 私有环形缓存处理近邻 token，并用目标模型某一层作为无参数选择器直接从目标 KV 读取远距上下文；对 MLA 目标，MLA Bifocal 草稿在近远状态间共享压缩布局；针对 GQA 目标近远 KV 混合导致末层远距注意力饥饿的问题，提出 Bifocal-Anchor 用目标 KV 基上的学习局部残差对齐近远子空间。在 128K 上下文下私有草稿 KV 减少超 99.6% 且无需主机卸载，在五个长上下文检索与 agent 基准上取得最高接受率。

#### 18. [Gumbo: Gumbel Optimized High-Temperature Speculative Sampling](https://arxiv.org/abs/2612.44440) （Gumbo：面向高温采样的 Gumbel 优化投机采样）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.2
- **内容介绍**: 现有 EAGLE 类动态草稿树投机采样隐含草稿温度 T=0（贪心草稿），在目标模型高温采样时接受率骤降；朴素引入 T>0 草稿会破坏分布正确性，精确修复需 O(|V|^k) 计算。Gumbo 提出面向高温场景的投机采样算法，仅需 O(|V|) 计算，且验证阶段无需草稿分布（drafter-invariant），通过基于 Gumbel 分数而非草稿概率扩展与重排动态草稿树，提升平均接受长度与加速比。其核心是多草稿广义化的无通信耦合与 Gumbel 采样理论，替换 EAGLE-3 的采样策略后在高温度下保持无损加速。

#### 19. [DStream: Parallel Speculative Decoding with Streaming Target Features](https://arxiv.org/abs/2612.46599) （DStream：基于流式目标特征的并行投机解码）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.2
- **内容介绍**: 针对并行草稿模型后位预测精度下降、早期错误阻塞后续接受的问题，DStream 利用目标模型隐藏状态的渐进可用性，在验证过程中重叠生成与精炼草稿：先对提交块重打分预测验证结果，再基于中间层特征生成初始续写，并随更深层特征可用而修正预测，使多轮草稿与单次目标验证重叠。在 Qwen3-4B/8B 七个基准上，块大小 32 时全部 28 个设置均优于 DFlash，贪心加速最高 5.56 倍，随机采样 4.14 倍。

#### 20. [EchoCUA: Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots](https://arxiv.org/abs/2612.47105) （EchoCUA：面向计算机使用代理的 Token 与截图无损投机加速）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.2
- **内容介绍**: 针对计算机使用代理（CUA）中多模态 LLM 调用与界面更新等待导致的 GPU 利用率低、解码重复问题，EchoCUA 提出无损加速系统：解码时合并历史响应检索的候选续写与轻量草稿模型，构建投机树单次前向验证；动作后利用自适应视觉稳定提前释放截图，并并发预填充共享上下文及对候选截图投机推理。在 OSWorld 和 MobileWorld 上实现 1.55x-3.09x 解码加速，端到端任务时间降低 39.7-53.8%，任务成功率不变。

#### 21. [FastRSI Technical Report: Fast, Non-Intrusive Recursive Self-Improvement on Production Inference Engines](https://arxiv.org/abs/2612.45300) （FastRSI 技术报告：生产推理引擎上的快速非侵入式递归自改进）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 7.13
- **内容介绍**: FastRSI 针对在生产推理引擎上测试调度器、内存池或 GPU 内核局部修改时冷重启耗时数分钟的问题，提出可移除的闭环优化系统。其运行时替换引擎代际（调度器、内存池、已捕获图）而非工作进程：基于常驻工作进程、通信器和权重的原生构造器在 SGLang 压力套件上 4.4–8.8 秒重建代际，511 GB MoE 上 13.6–30.2 秒；不兼容修改使用带预 CUDA 暂存与权重库复用的工作组替换。内部性能模型 RevaFX 在虚拟时钟上重放未修改的 Python 调度器，结合 FX 容量检查与候选排序。在 DeepSeek-V4.1-Flash 与 SGLang-Diffusion 上跨 RTX PRO 5000、H20、H800 集群评估，达到基线 2.26 倍吞吐。

#### 22. [KV-Kashin: Codebook-Free Two-Bit KV-Cache Compression](https://arxiv.org/abs/2612.44913) （KV-Kashin：无码本的两比特 KV 缓存压缩）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.13
- **内容介绍**: 现有两比特 KV key 量化器或在白噪声假设下选旋转导致困难检索退化，或依赖向量量化码本增加解码查表开销。KV-Kashin 提出无解码查表的两比特 key 量化器：将每个 key 表示为固定随机 DCT 基下的两个符号向量加打包标量增益（d=128 时 2.125 bit/元素，可扩展至 3-4 bit），结合查询加权符号精化编码器与按量化器实测注意力加权误差拟合的闭式逐头变换更新。在单张 H200 的 SGLang 服务中 KV 容量较 BF16 扩大 6.9x，端到端吞吐最高 1.3x，冷启动满批稳态解码加速超 1.35x（最高 2.26x），32K WikiText-2 困惑度在两比特方法中最低。

#### 23. [When Mismatches Overlap: Concurrent Verification for Speculative Decoding](https://arxiv.org/abs/2612.46503) （当失配重叠：投机解码的并发验证）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.13
- **内容介绍**: 严格验证在首个失配处停止并丢弃后续草稿，浪费目标模型已算出的后续位置预测；延迟验证虽利用后续输出作为证据，但多个失配可能同时待决，现有方法仅处理最早失配而限制草稿复用。PEND 提出并发验证器，为每个待决失配维护独立状态并共享后续目标预测，按目标相对支持度自适应证据需求、以目标置信度加权后续观测，待所有待决失配解决后才提交草稿段。仅使用当前验证轮已缓存的目标输出，在两个模型家族、四个基准上相对 vanilla SD 提升吞吐 46.6-70.3%（平均 57.2%），同时保持任务质量。

#### 24. [DSparse: Long-Context KV Retrieval for Parallel Speculative Decoding](https://arxiv.org/abs/2612.45354) （DSparse：面向并行投机解码的长上下文 KV 检索）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.13
- **内容介绍**: 针对并行投机草稿模型在长序列下缓存全部目标隐藏状态开销大、局部窗口又丢失早期关键信息的问题，DSparse 利用离线选出的四个目标注意力头，从目标模型现有 KV Cache 中稀疏检索连续 KV 片段，并对齐旋转位置编码，使每个草稿层仅需关注局部上下文和最多 32 个检索条目。在三个目标模型、六个长上下文与智能体基准上，贪心平均接受长度较 DFlash 2 提升 14.9%-21.2%，单请求解码加速 11.5%-19.2%。

#### 25. [[ggml-org/llama.cpp Release] b13806](https://github.com/ggml-org/llama.cpp/releases/tag/b13806) （llama.cpp b13806：HIP 改进 wmma mmq-few 内核并移植到 CDNA mfma）
- **来源**: GitHub llama.cpp | **方向**: 高性能算子与图编译 | **评分**: 7.07
- **内容介绍**: llama.cpp 构建 b13806 优化 HIP 后端的 wmma mmq-few 量化矩阵乘内核，并将其移植到 CDNA 架构的 mfma 指令路径。该工作针对 AMD GPU 上小批量（few-token）解码阶段的量化 GEMM 效率，利用 CDNA 矩阵核心提升低 batch 推理吞吐，是 llama.cpp 在 ROCm 平台上算子级性能打磨的典型提交，对 AMD 端推理性能有实际收益。

#### 26. [SpliceServe: Making Position-Independent KV Caching Pay Off for Concurrent Reasoning](https://arxiv.org/abs/2612.45125) （SpliceServe：让位置无关 KV 缓存并发推理真正获益）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.05
- **内容介绍**: SpliceServe 针对推理请求中文档组合与顺序多变导致前缀缓存命中率低、重复预填充主导 GPU 时间的问题，改进位置无关缓存（PIC）服务。它不将跨文档注意力修复拆成会重读权重的 token 块，而是切成层组并与解码步交错执行，避免并发解码停顿超过一秒；单 GPU 副本共享主机内存 KV 缓存，每节点每文档仅预计算一次。控制器基于一次模型-GPU 时序剖析权衡修复成本与预填充节省，选择 PIC 或前缀缓存并随负载自适应重算。在 H20 上五个 8B–235B 推理模型、17 个模型-负载设置中，稠密模型吞吐达 SGLang 主机内存前缀缓存的 1.60–3.00 倍，MoE 达 1.19–1.43 倍，且每请求最长解码停顿的 90 分位保持在 0.109–0.223 秒。

#### 27. [Revisiting Execution and Persistence Granularity for Hybrid LLM Prefill](https://arxiv.org/abs/2612.44169) （重新审视混合模型预填充的执行与持久化粒度）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 7.05
- **内容介绍**: 针对 PCIe GPU 集群上混合模型（含循环状态与稀疏注意力）预填充的流水线气泡与状态缓存压力问题，提出双时间尺度调度器，将执行分块粒度与循环状态持久化粒度解耦：快速负载感知控制器选择执行块大小，慢速检查点步长控制器管理状态持久化。在 SGLang 中实现，于 8-GPU PCIe 集群服务稠密与 MoE 模型，缓解了小块导致的缓存驱逐与重计算放大。

#### 28. [LegatoServe: Goodput-Optimized Serving for Real-Time Streaming Text-to-Speech](https://arxiv.org/abs/2612.46294) （LegatoServe：面向实时流式 TTS 的 goodput 优化服务系统）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 7.05
- **内容介绍**: 流式 TTS 服务需同时满足首音频延迟（TTFA）与播放连续性 SLO，且首音频需多步 AR 解码后才由 vocoder 输出，与文本生成 prefill 即出首 token 不同。LegatoServe 将首音频生成与大 batch 续解码分离到专用 prefill、初始解码与续解码池，请求在帧边界迁移并由缓冲音频掩盖切换，使续解码 GPU 可组成大 batch 而不拖慢 TTFA；配合 profile 驱动的容量规划、时长感知路由、突发下的播放松弛调度与状态复用音频解词器。在 24 张 H20 上，200ms TTFA 与无卡顿 SLO 下 goodput 较单体与 AR/vocoder 拆分基线最高提升 4.55x 与 2.84x。

#### 29. [Obscura: Reshaping MoE Computation with Hidden Communication](https://arxiv.org/abs/2612.44469) （Obscura：以隐藏通信重塑 MoE 计算）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 7.05
- **内容介绍**: 针对 MoE 系统跨服务器残余负载不均导致关键路径上的服务器级计算尾部、并暴露流水线通信气泡的问题，Obscura 提出反馈驱动的运行时：从执行反馈推导通信预算，据此跨服务器重平衡专家计算，并将新增通信隐藏在计算之后，实现不延长关键路径的跨服务器专家复制。在 64 张 H20 GPU 的生产级 MoE 负载上，64 路专家并行下算法带宽较 MoonEP 最高提升 19.6%，完整预填充 TTFT 降低 13.2%；集成 Megatron-LM 后 rank 级偏斜降低 22.4%，训练迭代时间减少 6.0%。

#### 30. [Profiling Batch-1 Serving for a Frozen 552B Sparse MoE: Bandwidth Walls, Limits of Linear Reconstruction, and Geometry-Aware Approximations](https://arxiv.org/abs/2612.38926) （冻结 552B 稀疏 MoE 的 Batch-1 服务剖析：带宽墙、线性重建极限与几何感知近似）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 7.05
- **内容介绍**: 论文研究冻结 552B 稀疏 MoE 在 batch-size-1、冷提示和慢尾吞吐约束下的服务性能。在双路 DDR4 主机、两块 Tesla P40 和 1GbE 外部表服务器上，预注册证伪实验发现：批量 TCP 将外部表获取延迟从 129.7 降至 0.685 ms/token，p05 解码从 3.95 提升至 11.49 tok/s；即使 100% oracle 接受，宽度-8 验证 p05 仅 16.49/16.04 tok/s，平均轮次读取 7.225/13.275 GB；零读取岭回归未通过预注册门限；压缩状态恢复达到代码 KL 0.0486；LogSumExp 梯度面减少层 20 时间 15.1-28.5% 但未严格输出一致。

#### 31. [vime v0.4.0 — High-Performance, Reliable RL Training Across Hardware Platforms Dec 29, 2026 · 11 min read Faster rollouts, sparse weight sync, and Ascend support in vime v0.4.0.](https://blog.vllm.ai/blog/2026-12-29-vime-v0-4-0) （vime v0.4.0：跨硬件平台的高性能可靠 RL 训练）
- **来源**: vLLM Official Blog | **方向**: 推理引擎与集群调度 | **评分**: 7.02
- **内容介绍**: vLLM 官方博客介绍 vime v0.4.0 版本，聚焦强化学习训练中的推理 rollout 环节：通过更快的 rollout 执行、稀疏权重同步机制降低训练与推理之间的权重传输开销，并新增对昇腾（Ascend）硬件平台的支持，以提升跨硬件平台的 RL 训练性能与可靠性。该版本延续 vime 作为 vLLM 生态中 RL 训练推理协同组件的定位，面向大规模 RLHF/RLVR 场景的吞吐与稳定性问题。

#### 32. [Tandem: A Unified-Memory Dual-Engine Inference System for MiniMax-H3-Image on AMD Ryzen AI MAX+ 395](https://arxiv.org/abs/2612.46549) （Tandem：面向 AMD Ryzen AI MAX+ 395 的统一内存双引擎推理系统）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.98
- **内容介绍**: Tandem 针对 AMD Ryzen AI MAX+ 395 的统一内存架构，为 MiniMax-H3-Image 扩散 Transformer 从零构建双引擎推理系统。它协同设计 256 字节对齐的 safetensors 打包与 mmap/hipHostRegister 映射、iGPU 上的 INT8 GEMM 与原始 WMMA bf16 注意力、NPU 上的常驻/流式 B INT8 GEMM 并输出 int32 累加器，以及 N 切分双引擎调度器与共享 XRT userptr 输出缓冲，使双引擎与仅 iGPU 输出逐位一致。在 2048² 分辨率 6 步生成下，冷启动墙钟时间从 135.53 秒降至 30.28 秒（4.48 倍），去噪从 35.83 秒降至 26.76 秒（1.34 倍），VAE 从 3.67 秒降至 1.60 秒（2.29 倍）。

#### 33. [CASS: Critical-Path-Aware Scheduling for Self-Speculative Decoding in Looped Language Models](https://arxiv.org/abs/2612.46493) （CASS：面向循环语言模型自投机解码的关键路径感知调度）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.98
- **内容介绍**: 针对循环语言模型（Looped LM）自投机解码中候选分支膨胀导致计算浪费与延迟增加的问题，CASS 提出在线调度框架：跨调用通过可逆子树暂停保留隐藏状态与 KV 缓存，将后缀检索推迟到下一次可执行主链；单次调用内将候选与因果前置祖先捆绑，以边际 GPU 延迟为代价最大化一步关键路径代理收益。在因果闭包下该收益精确简化为节点可加终端概率质量，从而支持基于 Pre/Core/Coda CUDA Graph 剖析成本的快速联合批选择。在 RTX 4090 上对两个循环模型家族的五个检查点实现 2.64x–6.48x 加速，较最快竞争方法提升 4.8%–18.1%。

#### 34. [Same Text, Different Cache: Characterizing KV Cache Interventions in LLM Agents](https://arxiv.org/abs/2612.44916) （相同文本，不同缓存：LLM Agent 中 KV Cache 干预的特征刻画）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.98
- **内容介绍**: 针对 LLM Agent 上下文随工具响应不断膨胀、KV Cache 占用 GPU 显存的问题，本文提出一种重放单次 LLM 调用并改变缓存内容的方法，量化移除已执行工具响应后对 Agent 下一步动作的影响。在三个开源模型、编码与搜索基准上，移除高达 81.4% 的上下文仅使动作变化比移除全部历史消息少 83.7%；缓存被驱逐后仅从剩余上下文重算，首 token 延迟比全量重算快 12.7 倍，且动作变化少 84.9%。该工作为 Agent 场景下安全释放 GPU 显存、保留 Agent 自身消息并局部重算缓存提供了可复用的协议与实证依据。

#### 35. [When Faster Tokens Slow Down Reasoning: Exact-Decode Early Stopping Beyond Per-Token Approximation](https://arxiv.org/abs/2612.46492) （当更快的 Token 拖慢推理：超越逐 Token 近似的精确解码早停）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.98
- **内容介绍**: 论文指出稀疏注意力、量化等逐 token 近似推理虽加速单步解码，却常使推理模型生成更长的思维链，导致总步数几何级增长，抵消甚至逆转加速效果。作者证明步级误差与链长、准确率间的精确关系，并提出 ContraStop：保持中间推理精确，仅决定何时停止，并将释放的 KV 内存用于更大批次。通过测试停止决策在替换竞争答案时是否稳健，并在五个基准、四个模型上验证，ContraStop 大幅减少 token 与截断，同时保持准确率，实现多倍加速。

#### 36. [Moodist: GPU Collectives as CPU-Driven Compiled Plans](https://arxiv.org/abs/2612.45769) （Moodist：以 CPU 驱动编译计划实现的 GPU 集合通信库）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 6.98
- **内容介绍**: Moodist 是面向 NVIDIA GPU 的高性能集合通信库，旨在降低大规模预训练与强化学习中的通信开销。它采用零拷贝、CPU 驱动的编排，rail 对齐的分层集合通信，编译计划与即时内核生成，以及基于协程的轻量运行时。在 GB300 上，Moodist 相比 NCCL 最快模式取得 1.44–1.98 倍几何平均加速，最高 4.98 倍；传输 671B 参数模型仅需 0.5 秒，比 PyTorch DTensor 快 32 倍。该库已开源。

#### 37. [Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving](https://arxiv.org/abs/2612.46239) （Cast：面向多智能体 LLM 服务的高效局部性感知共置）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.9
- **内容介绍**: 多智能体系统反复调用可识别 agent 并伴随上下文增长，带来大量前缀 KV 复用机会，但缓存命中取决于哪些 agent 共享服务实例：KV 流量决定前缀存活，未命中前缀引入的 prefill 会拖慢共置解码；在 MoE 模型上分组还决定专家权重共享。Cast 用成本模型联合预测前缀保留率、未命中 prefill 需求与共享步时间，从可复用 agent profile 决定共置分组，并在运行时随负载变化自适应调整放置同时保留可复用 KV。在四个多智能体工作流上，平均调用延迟最高降低 44%，平均作业完成时间最高降低 42%。

#### 38. [Full-Duplex Tool Calling with MiniCPM-o 5.5 on vLLM-Omni Dec 29, 2026 · 12 min read Follow a tool call across three input units in MiniCPM-o 5.5, from partial arguments to client execution and a spoken reply in one vLLM-Omni Realtime session.](https://blog.vllm.ai/blog/2026-12-29-minicpm-o-5-5) （vLLM-Omni 上 MiniCPM-o 5.5 的全双工工具调用）
- **来源**: vLLM Official Blog | **方向**: 推理系统综合架构 | **评分**: 6.87
- **内容介绍**: 演示在 vLLM-Omni 的 Realtime 会话中，MiniCPM-o 5.5 如何跨三个输入单元完成一次全双工工具调用：从流式部分参数生成、客户端执行到语音回复，全程在同一会话内衔接。文章聚焦实时多模态推理中工具调用与流式输入/输出的协同编排，展示推理引擎对全双工交互协议的支持方式，对实时语音 Agent 的系统设计有参考意义。

#### 39. [CapsuleGQA: Group-Adaptive Attention Decoding on Multi-HBM Arm SME Servers](https://arxiv.org/abs/2612.46264) （CapsuleGQA：多 HBM Arm SME 服务器上的组自适应注意力解码）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 6.83
- **内容介绍**: 针对 Arm SME 多 HBM 域服务器上 GQA 解码的带宽与矩阵计算瓶颈，CapsuleGQA 协同设计组自适应核内计算与多域分层调度。它将连续 K/V 打包为匹配外积运算的 KV 胶囊，按查询组宽度自适应调整 tile 布局与在线 softmax，减少冗余外积与转置；在胶囊粒度上，分层调度器协调域间数据放置与域内任务分配，保持本地 HBM 访问与多核负载均衡。在 592 核、16 个 HBM 域的 Arm SME 服务器上取得显著解码加速，解决了窄查询组下 SME tile 闲置与变长请求跨域负载不均问题。

#### 40. [FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding](https://arxiv.org/abs/2612.46042) （FLASHLight：低比特投机解码中保留已接受前缀）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.83
- **内容介绍**: 目标模型量化加速验证后，草稿执行成本愈发关键，但 W4A4 草稿会因量化诱导的后缀衰减降低验证器一致性。FLASHLight 将 W4A4 草稿量化重新定义为面向已部署验证器选择低比特表示，而非仅重建高精度草稿：冻结目标与草稿权重后校准量化敏感接口，再以验证器引导和前缀耦合重叠目标选择独立草稿基以保留已接受前缀。在 DFlash 与 DSpark 六个数据集上达到 16-bit 草稿贪心接受长度的 99.0%–100.2%，平均接受长度较 Aligned PTQ 提升 16.1%–23.8%，RTX 4090 单卡 batch=1 端到端吞吐提升 36.2%–36.7%。

#### 41. [Retrieval Layers: Fast End-to-End Retrieval with Sparse Attention](https://arxiv.org/abs/2612.44477) （Retrieval Layers：基于稀疏注意力的快速端到端检索）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.83
- **内容介绍**: 针对标准 RAG 作为事后脚手架、查找不可训练且预填充大量文本拖慢生成的问题，Retrieval Layers 提出可端到端学习的稀疏交叉注意力层，在潜空间直接查找外部文本而非将其预填充进上下文，仅需少量后训练即可集成到现有模型。在 Qwen3-4B 上微调得到 ReLay-LM，多跳 QA 基准上精度高于原始与后训练 RAG，同时首 token 时间降低 3 倍以上，并在长对话回忆上表现良好。

#### 42. [VigenFlow: A Full-Stack DiT Framework for Ryzen AI NPUs](https://arxiv.org/abs/2612.45582) （VigenFlow：面向 Ryzen AI NPU 的全栈 DiT 框架）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.83
- **内容介绍**: VigenFlow 是面向 AMD Ryzen AI NPU 加速扩散 Transformer 的全栈数据流框架，结合 ChunkAttn（跨计算块多播 KV 并保持在线 softmax 局部状态）、ATB-PR GEMM 核（权重块片上复用）、FlowCNN（片上卷积输入与逐元素融合）及数据流-运行时协同设计。在 1024x1024 四步生成下，FLUX.2-klein-4B 端到端加速 1.47x（6.84s），FLUX.1-schnell 加速 1.25x（18.2s），相对集成 GPU 加速 3.93-5.39x，能效提升 3.12-4.17x。

#### 43. [Aevum: Accurate and Scalable Verification of LLM Inference via Deterministic Replay](https://arxiv.org/abs/2612.45611) （Aevum：通过确定性重放实现 LLM 推理的准确可扩展验证）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.76
- **内容介绍**: 针对云平台可能偏离客户端指定设置执行推理的问题，Aevum 提出基于确定性重放的验证框架：用单次预填充替代逐 token 重执行，并选择性重放计算区域；共享运行时协调验证策略与资源需求，通过共享证据收集和异步状态传输保持静态 CUDA Graph 执行。评估显示其验证吞吐较现有方法提升约 10 倍，同时保持在线服务低开销。

#### 44. [SLIM-Q: Empirical Analysis of Tied-Embedding Compression, Vocabulary Pruning, and Asymmetric Quantization for Edge SLMs](https://arxiv.org/abs/2612.46551) （SLIM-Q：端侧小模型绑定嵌入压缩、词表剪枝与非对称量化的实证分析）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.76
- **内容介绍**: 针对 0.8B-8B 小模型在移动端受 LPDDR5 带宽、内存与内核覆盖限制的问题，SLIM-Q 审计 llama.cpp 发现 ARM64 CPU_REPACK 仅加速 4-bit 格式而 Q2_K/TQ2_0 缺失重排内核，造成解码与预填充性能分裂。方法组合绑定嵌入压缩（Q6_K→Q4_K）、脚本域零反量化 BPE 闭包剪枝与角色非对称量化（注意力/边界层保 Q4，内部 DeltaNet 或 MoE 专家降 Q2_K）。Qwen3.5-2B 体积降 16.4% 至 1020.7MiB 且保持 83.0% 精度，x86 解码 +18.5%；SLIM-Q-24R 降 32.9% 至 820MiB，Pixel 7 Pro 解码 +30.6%，并给出 NEON q2_K_8x8 内核将预填充从 59.2 提至 70.66 t/s。

#### 45. [TetraBack: Identifying and Correcting Optimization Bias in Microscaled 4-bit Training](https://arxiv.org/abs/2612.45839) （TetraBack：识别并校正微缩放 4-bit 训练中的优化偏差）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.68
- **内容介绍**: TetraBack 揭示微缩放 4-bit 权重与激活量化（W4A4）精度下降的部分根源并非低比特表示本身，而是反向传播中激活量化的优化偏差。标准 MXFP4 QAT 中，激活幅度与 Pre-FFN RMSNorm 权重持续增长，损害优化；这源于传统直通估计器（STE）忽略了每组缩放因子的梯度贡献，使到达前序 RMSNorm 的梯度有偏。TetraBack 在不修改前向计算的前提下恢复该缺失梯度项，抑制激活幅度与 RMSNorm 权重的异常增长。在 3B–94B MoE 模型上一致提升性能，并将激活量化导致的损失差距最多缩小 41%。

#### 46. [QUESO: Storage-Assisted Quantization Error Compensation for On-Device LLM Inference](https://arxiv.org/abs/2612.44512) （QUESO：面向端侧 LLM 推理的存储辅助量化误差补偿）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.68
- **内容介绍**: 针对端侧设备统一内存稀缺、低比特量化精度损失大的问题，QUESO 首次利用存储设备存放量化残差，并在投机解码或扩散 LLM 等多 token 处理产生的内存带宽空闲期预取残差。系统集成低精度残差量化、自适应精度选择和优化 GPU GEMM 内核。在投机解码下平均仅增加约 5% 吞吐开销，块扩散下几乎无开销，即可恢复大部分低比特量化精度损失。

#### 47. [ARISE: AI-RAN Infrastructure Sharing and Elastic Orchestration](https://arxiv.org/abs/2612.47152) （ARISE：AI-RAN 基础设施共享与弹性编排）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.68
- **内容介绍**: 面向 AI-RAN 场景下 RAN 与 AI 工作负载共享 GPU 基础设施的需求，ARISE 提出覆盖编排、基础设施共享与资源分配三层的全栈资源管理框架，支持细粒度、隔离感知的工作负载复用与近最优能效放置算法。在集成私有 5G 测试床的多节点 GPU 集群原型上，其共享机制使共置 LLM 获得 6.3 倍更大的 KV Cache，可支撑 64 个并发推理用户（基线 MIG 共享超过 16 即饱和），上下文窗口扩大 4 倍，同时保障 RAN 可靠性。

#### 48. [Trading Off Autonomy and Learning with Adaptive LLM Cascades](https://arxiv.org/abs/2612.45373) （自适应 LLM 级联中自主性与学习的权衡）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.68
- **内容介绍**: 论文提出在线部署中大小模型级联的自适应系统：路由器根据查询流决定是否调用教师模型，并在调用时持续蒸馏学生模型，形成非平稳系统。将路由建模为上下文赌博机问题，在多种非平稳数据流分布下实验，证明该方法能平衡系统整体性能与小模型自主性（反映计算隐私），显著提升 LLM 服务的帕累托效率，且无需访问教师 logits（适用于 API 模型）。

#### 49. [OmniRUA: A Unified Model for Real-Time and Full-Duplex Robot-Use Agents](https://arxiv.org/abs/2612.45239) （OmniRUA：面向实时全双工机器人代理的统一模型）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.68
- **内容介绍**: OmniRUA 针对多模态机器人代理中半双工等待、KV Cache 线性增长与早退导致缓存不完整等推理瓶颈，提出统一混合视觉语言模型。其核心包括词汇锚定语音桥接与 token 门控适配器、中深度早退配合异步 KV 回填，以及 O(1) 分层内存与中断回滚机制。在 12 项双语音频测试中，27B 模型在 10dB 噪声英语指令上比外部 ASR 流水线高 13.7–27.5 分；异步回填使 B200 上 8K token 前台预填充加速 3.8–5.8 倍；单张 RTX 5090 上 9B 模型以 27–35Hz 监控，57–85ms 内发出停止指令，六项桌面任务成功率达 86.7%–100%。

#### 50. [BRACE-KV: Risk-Controlled Budget Selection for KV-Cache Compression](https://arxiv.org/abs/2612.45573) （BRACE-KV：风险可控的 KV-Cache 压缩预算选择框架）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.53
- **内容介绍**: BRACE-KV 解决长上下文推理中 KV-Cache 压缩固定预算导致的过分配浪费或欠分配性能退化问题。它定义“稳定预算需求”为：从该预算起所有更高测试预算的任务分数均保持在 FullKV 分数的预设容差内。作者证明欠分配可由每个请求的单一临界分数刻画，从而在留出数据上校准决策阈值，并以高概率保证未来欠分配风险不超过用户指定目标。在 LongBench 四个 8B 模型-后端设置上，临界分数校准策略的平均选中预算最低，为 FullKV 的 38.86%；同等风险限制下校准固定策略需 2.32 倍预算。

#### 51. [QRPE: Taming Quantization Errors via Quantization-guided Relative Prompt Evolution](https://arxiv.org/abs/2612.44586) （QRPE：以量化引导的相对提示演化驯服量化误差）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.53
- **内容介绍**: 针对 PTQ 中激活离群值导致精度下降、静态校准集难以覆盖量化敏感特征的问题，QRPE 提出免训练框架，利用量化反馈合成校准数据：生成一组候选输出，以量化损失作为奖励信号评估其量化鲁棒性，并通过自然语言反馈演化生成提示以偏向“量化友好”模式，无需真实标签。在四个模型家族上，Qwen3-8B 的 INT4 量化在五个常识推理与科学知识基准上平均精度较 GPTQ 提升 1.19 点、较 FAQ 提升 0.62 点，并验证了跨量化器泛化性与奖励信号的有效性。

#### 52. [Model-Specific Selection of Key and Value Codebooks for 2-Bit KV-Cache Quantization](https://arxiv.org/abs/2612.45999) （面向 2-bit KV-Cache 量化的模型特定键值码本选择）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.53
- **内容介绍**: 针对 2-bit KV Cache 量化中统一码本忽略模型与键值差异的问题，该工作提出离线流程：从包含硬端点与两种软端点码本的小候选集中，通过校准序列上的联合负对数似然为每个模型选择固定的键、值码本对，并在所有层、数据集和残差窗口上保持不变。在三个约 3B 指令微调模型上，所选码本对将几何平均测试困惑度较 KIVI 降低 28.53%，较硬端点量化降低 21.30%，较 S_3/S_3 降低 6.34%。

#### 53. [coManager: Coordinating Heterogeneous Workloads through SLO-Driven GPU API Gating](https://arxiv.org/abs/2612.44240) （coManager：通过 SLO 驱动的 GPU API 门控协调异构工作负载）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.53
- **内容介绍**: 针对边缘服务器和工作站中 AI 推理、图形渲染、图像生成等异构负载并发导致的资源争用与性能干扰，coManager 提出基于用户空间 GPU API 门控的 SLO 驱动资源管理器。它利用应用级 SLO 反馈协调并发负载的 GPU 提交，无需合并运行时或修改驱动；在前台延迟余量充足时保持共享，余量低于安全边际时临时限制竞争提交，并随争用变化自适应调整，同时利用空闲期执行后台工作。

#### 54. [Thrashing in the KV Cache: Load Control for Multi-Agent LLM Serving](https://arxiv.org/abs/2612.45137) （KV Cache 抖动：多智能体 LLM 服务的负载控制）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.39
- **内容介绍**: 该工作研究多智能体任务在 vLLM 服务中的 KV-Cache 压力与抖动问题：规划调用分派并行工作调用，最终调用需等待所有工作调用，KV 不足时 vLLM 抢占并重算缓存，延迟最终调用。作者指出任务等待位置至关重要——在途任务持有 KV 且最终调用还需更多，而客户端等待任务不占 KV。他们在未修改 vLLM 上比较四种旋钮（含逐调用优先级与准入控制），并提出 Cardea：根据 KV 缓存大小与每个任务的 KV 占用上限，限制在途任务数。

#### 55. [[flashinfer-ai/flashinfer Release] Release v0.7.8.post1](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8.post1) （FlashInfer v0.7.8.post1 发布：修复 FP8 TP 同步的 cuBLASLt 配置标识）
- **来源**: GitHub flashinfer | **方向**: 高性能算子与图编译 | **评分**: 6.33
- **内容介绍**: FlashInfer 发布 v0.7.8.post1 补丁版本，核心改动是修复 autotuner 在 FP8 张量并行（TP）同步场景下使用规范化 cuBLASLt 配置标识的问题（backport #10408）。该修复避免不同 rank 因配置标识不一致导致的 FP8 GEMM 选择分歧与同步错误，属于推理算子库在低比特张量并行路径上的稳定性维护，对使用 FlashInfer 做 FP8 推理的部署有直接意义。

#### 56. [PRISM: Precision Recovery through Importance and Sensitivity Mapping in Quantized DINOv3 Vision Models](https://arxiv.org/abs/2612.45643) （PRISM：量化 DINOv3 视觉模型中的重要性敏感度映射精度恢复）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.24
- **内容介绍**: PRISM 针对 DINOv3 视觉骨干对称逐通道 INT4 量化导致的 ImageNet 精度下降，系统比较权重、通道、注意力头、块、层等恢复粒度及选择指标。梯度加权在 5% 每权重预算下恢复 FP32-INT4 差距的 88.0–90.6%。在 RTX 5080 Laptop 的 NVFP4 基准中，ViT 5% 与 ConvNeXt 2% 梯度加权通道恢复使两者距稠密 BF16 精度仅 0.14 个百分点；ViT 配置减少 68% 常驻 GPU 显存，CUDA Graph 下 batch-32 吞吐提升 32%，但 batch-1 延迟更高。RTX 3080 上完整 W8A8 精度更高且常驻存储更少。

#### 57. [mdx-MaaS: A Scalable AI Inference Service on the Academic Cloud mdx](https://arxiv.org/abs/2612.44181) （mdx-MaaS：学术云 mdx 上的可扩展 AI 推理服务）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.24
- **内容介绍**: 介绍日本学术云 mdx 上的模型即服务平台 mdx-MaaS，基于 Kubernetes 运行 vLLM 与 llama.cpp，支持 Knative 缩容至零、OpenAI/Anthropic 兼容 API、批处理层及学术身份联邦登录。13 周生产窗口处理 211 万请求、59 亿 token，发现流量以程序化为主（70-96%），长请求受解码与排队/冷启动主导，KV Cache 压力与抢占集中于单一高负载模型。

#### 58. [BaseQuant: High-Fidelity Quantisation for Local LLM Inference](https://arxiv.org/abs/2612.45785) （BaseQuant：面向本地 LLM 推理的高保真量化）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.24
- **内容介绍**: 针对本地推理中 4-5 bit 量化模型与全精度偏差在 agentic 多步场景下累积的问题，BaseQuant 为每个张量分配最优格式，结合 K-quants 与 i-quants，用重要性矩阵与 GPTQ 校准舍入，并从部署分布采样校准数据，以最小化与全精度模型的 KL 散度为目标。已发布七个稠密与 MoE 模型的 .base 与 GGUF 版本，在推荐 Medium 尺寸下 KL 散度较参考量化降低 81%（Gemma 4 E4B-it）、69%（Bienenelfe-Mini）与 15%（Qwen 系列），为本地推理提供更高保真度的量化权重。

#### 59. [Cetus: Characterizing Energy-Efficient Multi-Tenant MoE Deployment Decisions on Limited Heterogeneous Resources](https://arxiv.org/abs/2612.45601) （Cetus：受限异构资源上节能多租户 MoE 部署决策刻画）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.24
- **内容介绍**: Cetus 针对资源受限异构工作站上的多租户 LLM 服务，系统刻画 MoE 执行策略在 GPU/CPU 间的计算与内存分布，揭示延迟最优配置可能带来更高能耗，且独立优化租户配置会降低系统整体效率。在 580 个部署场景中，Cetus 比较传统放置方法与 LLM 代理在五级系统知识下的表现：GPU 共享在 36% 的功耗最小化多租户场景中至少降低 5% 最优功耗；仅凭硬件与模型规格，代理在 50–63% 的 494 个功耗最小化场景中达到参考最优功耗 5% 以内，优于最佳启发式与精确搜索的 39%；选择性剖析四个配置可进一步提升接近最优的比例。

#### 60. [[ggml-org/llama.cpp Release] b13810](https://github.com/ggml-org/llama.cpp/releases/tag/b13810) （llama.cpp b13810：mtmd 在 MobileNetV5 中改用直接深度卷积）
- **来源**: GitHub llama.cpp | **方向**: 异构硬件与端侧推理 | **评分**: 6.18
- **内容介绍**: llama.cpp 构建 b13810 的主要变更是 mtmd 多模态模块在 MobileNetV5 视觉编码器中改用直接深度卷积（direct depthwise conv）实现，以减少中间张量开销、提升端侧视觉编码效率。发布同时覆盖 Apple Silicon、CUDA、ROCm、Vulkan、OpenVINO、SYCL 及高通 CPU/Adreno/Hexagon 等多后端构建产物，体现端侧多模态推理的持续算子优化与跨平台分发能力。

#### 61. [[ggml-org/llama.cpp Release] b13808](https://github.com/ggml-org/llama.cpp/releases/tag/b13808) （llama.cpp b13808：磁盘 prompt cache 文件权限与原子写入加固）
- **来源**: GitHub llama.cpp | **方向**: KV Cache 与长上下文优化 | **评分**: 6.03
- **内容介绍**: llama.cpp 构建 b13808 对 server 的磁盘 prompt cache 做安全与可靠性加固：缓存文件以 0600 权限创建，并通过唯一临时文件写入后再落盘，避免多进程并发写导致的文件损坏与权限泄露。该改动针对长上下文场景下 prompt cache 持久化的工程隐患，提升缓存复用的稳定性，属于推理服务基础设施的健壮性维护。

#### 62. [DiTQ: Timestep-Aware Rotation-Efficient Diffusion Transformers Quantization](https://arxiv.org/abs/2612.46383) （DiTQ：时间步感知的旋转高效扩散 Transformer 量化）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 5.94
- **内容介绍**: 针对 Diffusion Transformer 的 PTQ 中激活/离群值分布随时间步剧烈变化、adaLN 条件输入阻碍离线旋转与权重吸收两大难题，DiTQ 提出时间步感知重排分组（TAG）策略，按时间步动态构造分组进行组量化；并提出动态尺寸部分旋转（DSPR），仅对选中的离群组施加局部旋转。在 ImageNet 256×256、100 步去噪下，DiT-XL/2 的 W4A4 量化 FID 较基线改善 2.42 点，而在线旋转计算开销仅为对比方法的 2.39%。

#### 63. [Slower Where It Counts: Layer-Selective FlashAttention Under a Fixed Time Budget](https://arxiv.org/abs/2612.44163) （在关键处放慢：固定时间预算下的层选择性 FlashAttention）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 5.94
- **内容介绍**: 论文研究 bfloat16 训练中 FlashAttention 与 PyTorch Math 后端的梯度对齐差异，发现并非所有层都适合 FlashAttention。在 Pythia-410M 上仅最后三层使用 Math 可在相同时间内优于统一后端；SmolLM2-360M 上同样切换却增加损失。通过分析 softmax 前绝对注意力分数，识别出高分数层在 FlashAttention 下损失增幅最大，并据此提出基于梯度对齐的层选择方法，在 Phi-2 上验证混合后端在匹配时间下优于单一后端。

#### 64. [[ggml-org/llama.cpp Release] b13809](https://github.com/ggml-org/llama.cpp/releases/tag/b13809) （llama.cpp b13809：server 在 /apply-template 提示中支持 /completion 媒体标记）
- **来源**: GitHub llama.cpp | **方向**: 推理引擎与集群调度 | **评分**: 5.89
- **内容介绍**: llama.cpp 构建 b13809 修改 server 端逻辑，使 /apply-template 接口能够识别并使用 /completion 路径中的媒体标记（media marker），统一多模态输入在模板渲染与补全请求之间的处理语义。该改动属于推理服务 API 层的一致性修复，减少多模态提示在模板阶段丢失媒体占位符的问题，对端侧多模态服务的接口正确性有帮助。

#### 65. [[ggml-org/llama.cpp Release] b13807](https://github.com/ggml-org/llama.cpp/releases/tag/b13807) （llama.cpp 发布 b13807：启用 Strix Halo 与 Radeon R9700 的 Windows CI）
- **来源**: GitHub llama.cpp | **方向**: 异构硬件与端侧推理 | **评分**: 5.81
- **内容介绍**: 该版本为 llama.cpp 的 hrx 后端启用 Windows 自托管 CI，修复了内核清单生成器的符号可见性链接问题、调整构建流程以隐藏内核注册 getter，并修复了 ggml-hrx.cpp 中的死锁问题。属于常规持续集成与构建修复，未涉及推理算法或性能优化。

#### 66. [Demystifying Maximum Attention-Logit Dynamics in Muon Training](https://arxiv.org/abs/2612.46356) （揭秘 Muon 训练中的最大注意力 Logit 动态）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 5.72
- **内容介绍**: 论文系统研究 Muon 训练中后期注意力 logit 异常增长现象，发现该现象仅在 BF16 FlashAttention 下出现，源于数值误差而非优化器本身。梯度误差在早期瞬态后持续呈秩一结构，方向稳定、符号一致，导致相干累积并产生结构化高 logit 头。作者通过检索任务理论分析证明精度诱导的 logit 差距早期可忽略、后期占主导，并识别关键中间量，通过选择性提高其精度缓解该问题，提供训练性能与 logit 幅度的新权衡。

#### 67. [MemGist: Towards Autonomous Hybrid Memory for Large Language Models](https://arxiv.org/abs/2612.45943) （MemGist：面向大语言模型的自主混合记忆）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 5.5
- **内容介绍**: 针对长程交互和代理任务中的记忆需求，MemGist 提出原生记忆架构，采用混合记忆表示与自主管理。它将历史信息编码为选定记忆 token 的上下文隐藏状态，既作为紧凑工作表示，又作为检索配对原文的原生索引，平衡效率与信息保真。通过专用记忆 token，模型自主决定保留什么、何时召回潜在记忆、何时检索原文细节。经三阶段监督微调和强化学习，MemGist 逐步学习编码利用潜在记忆、自主管理存储召回及按需检索原文。

#### 68. [Neural-to-Symbolic Web Content Extraction at Billion Scale](https://arxiv.org/abs/2612.46084) （十亿级规模的神经到符号网页内容抽取）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 4.98
- **内容介绍**: 针对逐页 LLM 推理在十亿级网页抽取上计算不可行的问题，NSR 将 LLM 从在线推理引擎转为离线符号程序合成器：先把网页按结构一致性聚类以复用解码器，再通过 Agentic Searching 让 LLM 自主生成、评估与精炼候选符号程序，为每个簇合成专家符号解码器，在 CPU 上以近乎零成本确定性执行。该方法在多个基准上达到 SOTA 抽取质量，并已部署于处理超 500 亿网页的生产搜索引擎，将 GPU 计算降低数个数量级。

#### 69. [Agentic IoT Benchmarking Through End-to-End Evaluation of Small-Large Model Collaboration](https://arxiv.org/abs/2612.46468) （面向小-大模型协作的智能体 IoT 端到端评测基准）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 4.98
- **内容介绍**: 该综述面向 IoT 设备上常驻小模型与按需大模型协作的智能体，将协作智能体形式化为路由式多层决策过程，定义跨设备、网络、边缘与云端的延迟、能耗、通信与成本分解指标，并给出四维十类指标族的分类体系，含二十余项指标形式化定义。比较十九个基准与框架后发现任务成功与工具使用覆盖较广，但网络条件、断连、协作、隐私与安全评测不足。

#### 70. [[kvcache-ai/Mooncake Release] v0.3.15-rc1](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.15-rc1) （Mooncake 发布 v0.3.15-rc1）
- **来源**: GitHub Mooncake | **方向**: KV Cache 与长上下文优化 | **评分**: 4.7
- **内容介绍**: Mooncake 项目发布 v0.3.15-rc1 版本，但未提供任何发布说明或变更内容，无法评估其具体技术改进。Mooncake 本身是面向 KV Cache 分离与传输的推理基础设施项目。

#### 71. [Orrery: Structure-Aware Sparse Emulation with a Zero-FP64 Tensor Core Datapath](https://arxiv.org/abs/2612.44817) （Orrery：零 FP64 Tensor Core 数据通路的结构感知稀疏仿真）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 4.61
- **内容介绍**: 面向科学计算稀疏矩阵乘需要 FP64 精度而消费级 GPU 缺乏原生 FP64 的问题，Orrery 构建零 FP64 核心数据通路，在整数与 Tensor Core 上完成量化、稀疏 INT8 乘、合并整数溢出累加及单舍入 192-bit CRT 重构，并针对格式选择 PAIR16、共享掩码 2:4 分块或 CSR 条带压缩，配合 FP32 列误差证书保证 rel_L2<2e-15。在 RTX 5090/4090/3090 Ti 上较 GEMMul8 快 2.36-2.77 倍，工作空间小至 6 倍。

#### 72. [SERAM: Self-Evolving Runtime Anomaly Detection for LLM Agents](https://arxiv.org/abs/2612.44287) （SERAM：面向 LLM 智能体的自演化运行时异常检测）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 4.61
- **内容介绍**: 针对 LLM 智能体执行中局部错误沿轨迹传播、任务与工具变化引入新故障模式且反馈延迟的问题，SERAM 保持 LLM 冻结，耦合可编辑行为图与轻量检索评分模型，多数步骤由轻量模型处理，不确定案例在预算内升级至 LLM 分析；延迟标签到达后按行为节点分组修订规则或新增节点并重训轻量模型，更新异步准备并通过验证后部署。在 StreamAD 流式基准上评估。

#### 73. [Trojan Workers in Decentralized LLM Inference](https://arxiv.org/abs/2612.47153) （去中心化 LLM 推理中的木马 Worker 攻击）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 3.5
- **内容介绍**: 该论文研究去中心化 LLM 推理中，恶意节点作为木马 Worker 托管模型中间层，通过仅基于单层隐藏状态估计下一 token 并沿正常激活方向微调，从而规避统计异常检测并篡改生成代码。在 Ministral-3-8B 和 Qwen3-4B 上模拟层分片推理，木马策略将逐 token 检测 AUROC 从接近完美降至接近随机，并成功破坏约一半至三分之二受影响任务的 Python 程序。
