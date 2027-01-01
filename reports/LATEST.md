# InferPulse 推理 Infra 每日雷达报告 (2027-01-01)

- **检索时间窗口**: `2026-12-30T10:00:00+08:00` 至 `2027-01-01T10:00:00+08:00`
- **全量相关收录**: 73 篇 | **深度精读讲解**: 4 篇

---

## 一、48 小时推理 Infra 热点全景导读

# 48 小时推理 Infra 热点全景导读

**风向一：KV Cache 从"压缩"走向"可复现与可迁移"**
本期 KV 相关论文密度最高，但焦点已从单纯压缩转向语义正确性。InvariKV 直击长推理链输出漂移（vLLM 中 4B 模型 AIME 分数在 38–47 间波动），以 4-bit 驱逐缓存 + 调度不变性实现位级可复现，且比 FP8 缓存引擎快 1.59–1.68×；FaP 用免训练变换编码在 3-bit 下保住 73–83% LongBench 答案；CacheUp 让混合模型轮流对话时直接由伙伴激活更新缓存，首 token 加速 5.13–11.80×。配套地，一篇实证研究从七个栈 3171 个 issue 中挖出 636 个滑动窗口/sink 缺陷，45% 落在 KV 管理而非内核——提醒我们缓存语义一致性正成为新的工程主战场。

**风向二：混合/线性注意力与 MoE 的 prefill 与状态管理重构**
HyBridge 在混合线性注意力模型上做早退 prefill，1M 上下文 prefill 提速 1.95×、在线吞吐 1.83×；MambaMolt 以低秩循环状态截断把状态压到 1.3–2.0 bit/元素，120B 峰值吞吐 2.59×。MoE 侧，MXFP4-BP211 用渐进位平面分解在统一内存 Blackwell 上逼近 98–99.9% 带宽上限；Tangra 针对 AFD 架构做双向激活压缩；另有工作冷静指出 MoE 投机解码理想加速仅达线性上限的 50–60%，草稿翻倍反降 10%。

**风向三：服务化与协议层成为新战场**
llama.cpp v1.3.0 推出 `llama serve`、稀疏 KV 卸载与持久化提示缓存；AgentSession 把对话提升为一等服务对象，客户端传输降 72.2×、中位 TTFT 降 35.1%；Timetable 用动作时长预测做缓存感知调度。算子侧，FlashAttention 4 beta 补齐 head_dim=512 与 GQA MLA 解码，TLX 内核在 MI350X 上把 MXFP4 解码 TPOT 压低 19–61%。

**一句话总结**：本期主线是"缓存与状态的语义正确性 + 混合架构 prefill 重构 + 服务协议层下沉"，纯算子优化退居其次。

---

## 二、精选高价值论文与技术博客深度讲解 (4 篇)

### 精读 1：llama.cpp v1.3.0：新增 MoE 磁盘缓存、稀疏 KV 卸载与持久化提示缓存
- **英文原标题**: [ggml-org/llama.cpp Release] v1.3.0
- **来源 / 类型**: GitHub (ggml-org/llama.cpp) (release) | **细分方向**: 推理系统综合架构
- **综合评分**: 8.18 (AI 价值分: 8.7 / 热度分: 6.7)
- **原文链接**: https://github.com/ggml-org/llama.cpp/releases/tag/v1.3.0

# llama.cpp v1.3.0 深度阅读与详细讲解报告

> **说明**：本文所依据的原始材料是 GitHub Release 页面（v1.3.0 发布说明 + 完整 Changelog），属于**工程发布日志**而非论文。因此本报告将严格基于 Release Notes 与 Changelog 中可核验的 PR 条目、API 变更与模块描述展开，不虚构原文未给出的实验数字；凡涉及具体数值处，均标注为"发布说明未披露"或给出可推断的机制性结论。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：llama.cpp v1.3.0 把"本地/边缘推理引擎"从"单机跑模型"推进到"**带分层缓存与调度器的轻量推理服务系统**"——核心是三件事：**MoE 专家权重下沉到磁盘形成三级缓存（VRAM → Host RAM → Disk）**、**稀疏注意力层的 KV 以 mmap 文件形式卸载**、**Server 侧引入持久化 Prompt 缓存 + 跨 slot 前缀共享 + 统一 KV 满时的抢占重算**。

**解决的核心问题**：
1. **MoE 模型显存/内存装不下**：大 MoE（如 Qwen3.5MoE、DeepSeek 系、GLM-5.4 等）专家参数远超单机 VRAM，甚至超过 Host RAM。v1.3.0 新增 **disk-backed host MoE cache**（PR #33248）、**MoE cache warmup**（#35301）、**自动 `--moe-cache-fit`**（#34318），并支持**集成 GPU 在模型装不进 RAM 时也能 fit**（#36149）。
2. **长上下文 KV 爆炸**：新增 **mapped-file sparse-KV offload**（`--kv-offload-dir`，#34174），只对**稀疏注意力层**的 K/V 做文件映射卸载，同时保留 SWA（滑动窗口注意力）全部 cell 以支持 slot save/restore（#34469）。
3. **多轮对话/Agent 场景重复 Prefill**：Server 新增**持久化磁盘 Prompt 缓存**（#32303，文件权限 0600，#35700）、**跨 busy slot 共享 prompt 前缀**（#32358）、**统一 KV 满时暂停并重算请求**（#33562）。

**硬核收益（原文可核验部分）**：
- 发布说明明确列出的是**能力增量**（新模型支持、新 API、新调度语义），**未在 Release Notes 中给出统一的吞吐/TTFT/TPOT 对比数字**。可核验的量化线索包括：`--moe-cache-fit` 自动拟合、`--act-type bf16` 可选 BF16 激活、`--swa-full` 保留全部 SWA cell、以及 ggml v1.4.0 在 CUDA/HIP/Metal/Vulkan/OpenCL/SYCL/WebGPU 上的"major performance and correctness updates"。**具体加速比需以 llama-bench 实测为准，本报告不臆造数字。**

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 MoE 的"权重墙"：Memory-bound 的极端形态

MoE 推理的物理瓶颈本质是**权重带宽**：每个 token 只激活 top-k 专家，但专家总数巨大。当模型规模超过 VRAM 时，传统做法是：
- **全量放 Host RAM + 按需拷贝到 GPU**：受 PCIe 带宽限制，且 Host RAM 也可能不够；
- **mmap 权重文件**：依赖 OS page cache，随机专家访问导致大量 page fault，尾延迟抖动严重。

v1.3.0 之前的 llama.cpp 已有 MoE cache 概念（把热专家缓存在设备/主机），但**缺少磁盘层**，且**没有 warmup 与自动容量拟合**——用户必须手工猜 `--moe-cache-*` 参数，猜错就 OOM 或命中率极低。这正是 #34318（`--moe-cache-fit`）、#35301（warmup）、#36149（集成 GPU 拟合）要解决的。

### 2.2 稀疏 KV 的显存占用与 SWA 的 save/restore 矛盾

长上下文 + 稀疏注意力（SWA / 局部窗口 + 全局层混合，如 Quark 的 local SWA/short-conv + global attention，#34041）场景下：
- 全局层 KV 随上下文线性增长，是显存大头；
- SWA 层只需保留窗口内 cell，但**slot save/restore（多会话切换）需要完整状态**，此前会丢 cell 导致恢复后质量下降。

#34174 用 **mapped file** 卸载稀疏层 K/V（`--kv-offload-dir`），#34469 用 `--swa-full` 保留全部 SWA cell，二者配合解决"省显存"与"可恢复"的矛盾。

### 2.3 Server 侧的 Prefill 重复计算与调度干扰

标准 vLLM/SGLang 的 prefix caching 在 llama.cpp server 中此前是**内存态、进程内、单 slot 语义**：
- 多轮对话每轮都重算历史前缀；
- 多 slot 并发时，相同 system prompt 被各 slot 重复 Prefill；
- 统一 KV cache 满时，新请求只能排队或拒绝，无法"抢占 + 重算"。

#32303（磁盘 prompt cache）、#32358（跨 slot 前缀共享）、#33562（unified-KV preemption）正是针对这三点的系统级补丁。

### 2.4 之前方法为什么不够好

| 旧方案 | 局限 |
|---|---|
| 纯 mmap 权重 | 随机专家访问 page fault 抖动，无热专家驻留策略 |
| 手工 MoE cache 参数 | 需用户经验，易 OOM / 命中率低 |
| 内存态 prefix cache | 进程重启即失效，无法跨会话复用 |
| 单 slot KV | 并发时前缀无法共享，Prefill 算力浪费 |
| 无抢占 | 长请求占满 KV 后短请求饥饿 |

---

## 3. 核心架构与关键技术深潜 (How It Works — 重点详讲)

### 3.1 MoE 三级缓存：VRAM → Host RAM → Disk

**数据结构与分层**（依据 #33248、#34267、#34577、#34911、#33130、#36149）：

```
┌─────────────────────────────────────────────┐
│  Device (VRAM)  : 热专家 bank，按设备独立绑定   │  ← #34911 每设备单独绑定
├─────────────────────────────────────────────┤
│  Host (RAM)     : 温专家 bank，图内 CPU 共享    │  ← #34267 图内计算 CPU share
├─────────────────────────────────────────────┤
│  Disk (file)    : 冷专家 bank，disk-backed tier │  ← #33248 新增
└─────────────────────────────────────────────┘
```

关键设计点：

1. **Disk-backed host tier（#33248）**：把 Host 层扩展为"内存 + 磁盘文件"两级。冷专家以文件形式落盘，命中时按需读入 Host 再上设备。这使**模型总权重可超过 Host RAM**，是"集成 GPU 装不下 RAM 也能 fit"（#36149）的前提。

2. **图内查找与 CPU 共享（#34577, #34267）**：MoE cache 的 lookup 被**融合进计算图**（in-graph lookup），而非图外 Python/宿主侧调度。好处是避免每层同步点，CPU 侧共享的专家 bank 可在图执行期间被直接引用，减少 host-device 拷贝。

3. **物理专家 bank 去重（#33130）**：对**循环 MoE 层（looped MoE layers）**中重复的专家做物理 bank 去重，避免同一专家在多处重复占显存/内存。这是显存节省的关键杠杆。

4. **Warmup（#35301）**：启动阶段预热 MoE cache，把高频专家提前加载到设备层，避免首 token 阶段的冷启动抖动（对 TTFT 友好）。

5. **自动拟合 `--moe-cache-fit`（#34318, #35961, #35189）**：根据可用 VRAM/RAM 自动推导 cache 容量参数；#35961 修复"过早放弃"，#35189 让 fit 过程**测量 DFlash draft context 并保留 draft ubatch**——说明 fit 是**联合考虑主模型 + 投机草稿模型**的预算分配。

6. **启动优化（#35518）**：当 MoE 专家为 host-resident 时，**跳过启动 mmap prefetch**，避免无谓的 page cache 污染。

**直觉解释**：这相当于给 MoE 专家做了一个"带磁盘 swap 的 LRU 缓存"，但 lookup 在计算图内完成、按设备独立绑定、并对循环层去重——比 OS 的通用 page cache 更懂 MoE 的访问模式。

### 3.2 稀疏 KV 卸载与 SWA 全保留

**机制**（#34174, #34469）：

- `--kv-offload-dir`：将**稀疏注意力层**的 K/V 放入 **mapped file**（mmap 映射文件），而非常驻显存。稀疏层访问模式局部性强（窗口内），mmap 的 page cache 命中率高，且不占 VRAM。
- `--swa-full`：**保留全部 SWA cell**，使 slot save/restore 时状态完整。代价是显存占用上升，收益是多会话切换后质量不退化。

**权衡**：稀疏 KV 卸载把"显存压力"转为"文件 I/O + page cache 压力"，适合**显存紧张但磁盘/内存充裕**的本地部署；对高并发 server 需评估 I/O 尾延迟。

### 3.3 Server 调度：持久化 Prompt 缓存 + 前缀共享 + 抢占

**三件套**（#32303, #32358, #33562, #35898, #35700）：

1. **持久化磁盘 Prompt 缓存（#32303）**：
   - 支持**大小上限 + 最小 token 数**控制（size/min-token controls），避免缓存无限膨胀或缓存过短无意义前缀；
   - 文件权限 **0600**（#35700），防止多用户环境泄露 prompt 内容；
   - 进程重启后仍可复用，对**多轮对话 / Agent 固定 system prompt** 收益最大。

2. **跨 busy slot 共享 prompt 前缀（#32358）**：
   - 多个并发 slot 若共享相同前缀（如 system prompt），**只 Prefill 一次**，其余 slot 复用 KV；
   - 这是标准 prefix caching 的"跨 slot"扩展，直接降低并发场景的 Prefill 算力浪费。

3. **统一 KV 满时的抢占与重算（#33562）**：
   - 当 unified KV cache 容量不足，**暂停（pause）低优先级请求并释放其 KV，待资源恢复后重算（recompute）**；
   - 相比"直接拒绝/无限排队"，这是**调度状态机**级别的改进，提升短请求的公平性与系统吞吐。

4. **出站会话写回缓存（#35898）**：把**即将结束的对话**也写入 prompt cache，使下一轮可直接命中；并**隔离非因果决策问题**（#35597），避免把不该共享的决策类 prompt 错误复用。

5. **Router 保护（#35268, #34510, #34276）**：防止 router 请求被驱逐、校验 slot ID 合法性、在 `/v1/models` 报告**实际分配的 `n_ctx` 作为 `context_length`**（而非名义值），避免客户端误判上下文容量。

### 3.4 其他关键 Core 变更

- **BF16 激活（#33975）**：`--act-type bf16` 可选，带**架构/设备守卫**（architecture/device guards），仅在支持的硬件上启用，兼顾精度与带宽。
- **量化改进（#33794, #36307, #35196）**：**delta-KL 分配**（degrade-one delta-KL）改进自动类型分配；`--tensor-type` 覆盖支持非量化类型；修正手动覆盖时的层计数器。
- **Top-k 直取 logits（#32458）**：采样时在可能的情况下**直接从 logits 取 top-k 候选**，省去完整排序开销。
- **预分词器引擎（#35021）**：用**专用 BPE pre-tokenizer 引擎替换 `std::regex`**，改善 Unicode 支持、减少与 HuggingFace 的分词不一致（这是长期困扰本地推理的精度/一致性痛点）。
- **投机解码（DFlash2 / MTP）**：#35929 为 HY4 Flash 增加原生 DFly2 drafting（共享 target embeddings/head/MLA rows）；#33537 切片 draft 图输出行以修复 reserve buffer 膨胀；#35642 在 target 设备上 gather target features；#35371 去除冗余拷贝。
- **CUDA MoE 优化**：#34310 流水线化量化 MoE MMQ；#36189 用**计数排序替代专家扫描**（`ggml_cuda_mul_mat_id`）；#35512 让 MoE shared expert 与图内 cache fill 重叠。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**重要声明**：本 Release Notes **未提供统一的端到端 benchmark 表格**（无吞吐/TTFT/TPOT 对比数字）。以下为原文可核验的"评估性证据"与消融线索：

### 4.1 硬件与后端覆盖

ggml v1.4.0 明确覆盖：**CUDA / HIP / Metal / Vulkan / OpenCL / SYCL / WebGPU / OpenVINO / CANN / Hexagon / HRX / zDNN / RPC**，并新增 **HGGC 后端**（#34899）。CPU 侧扩展 **SpacemiT、PowerPC、ARM、x86** 支持。这说明 v1.3.0 的优化是**跨后端系统性**的，而非单一 GPU 特化。

### 4.2 可核验的性能相关 PR（定性）

| 方向 | PR | 说明 |
|---|---|---|
| MoE 图内优化 | #34173 | 优化 MoE cache 的 `MUL_MAT_ID` |
| CUDA MoE | #34310, #36189 | 量化 MoE MMQ 流水线；计数排序替代专家扫描 |
| CUDA 小 K | #35314, #36014 | 极小 K 的 `mul_mat` 路径；skinny matrix 多列 kernel |
| CUDA MMQ 重排 | #35103, #35243, #35307, #35144 | 加载时把 q2_k/iq2_xs/iq2_s/Q3_K 重排为 q8_0 以走 MMA 路径 |
| Vulkan MoE | #33745 | 融合 MoE 专家 kernel（gate+up、down+expert sum） |
| Vulkan FA | #35377 | FP8 KV Flash Attention（含原生 fp8 矩阵加速） |
| Metal | #33989, #35093 | BF16 算子支持；TQ1_0 三元 matmul |
| SYCL | #34832, #35447 | DPAS decode FA 中 K/V staging 与计算重叠；Xe2 head size 128 的 F16 KV decode |
| OpenCL | #35149, #35146 | Adreno 850 coopmat Flash Attention / GEMM |
| 采样 | #32458 | top-k 直取 logits |

### 4.3 消融线索（Ablation 等价物）

原文无正式消融表，但以下 PR 揭示了**子模块贡献的边界条件**：
- **#35961**："fix `--moe-cache-fit` giving up early" → 说明自动拟合逻辑此前会**过早放弃**，修复后容量利用率提升；
- **#34961**："avoid double-counting speculative pages on Apple" → 投机解码页在 Apple 平台被**重复计数**，导致 cache 预算被高估；
- **#36149**：集成 GPU 在模型装不进 RAM 时也能 fit → 说明 **disk tier 是"装不下 RAM"场景的决定性使能项**；
- **#34469**：`--swa-full` 保留全部 SWA cell → 这是 **save/restore 正确性 vs 显存** 的显式权衡开关。

**结论**：v1.3.0 的收益是**场景依赖**的——MoE 磁盘缓存对"模型 > VRAM/RAM"场景收益最大；prompt 缓存对"多轮/固定前缀"场景收益最大；稀疏 KV 卸载对"长上下文 + 显存紧张"收益最大。**具体数字需以 llama-bench 在目标硬件上实测。**

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **本地/边缘 MoE 部署**：模型权重超过单机 VRAM 甚至 Host RAM，需要磁盘层兜底（`--moe-cache-fit` + disk tier）。
- **多轮对话 / Agent 服务**：固定 system prompt + 长历史，持久化 prompt cache + 跨 slot 前缀共享收益显著。
- **长上下文稀疏注意力模型**：SWA/局部+全局混合架构，用 `--kv-offload-dir` 换显存。
- **异构硬件**：从 CUDA/HIP 到 Vulkan/OpenCL/SYCL/WebGPU/CPU，v1.3.0 的跨后端优化覆盖面广。

### 5.2 潜在代价与局限性

1. **磁盘 I/O 尾延迟**：disk-backed MoE 与 mapped-file KV 把压力转到存储，**随机读延迟**可能成为新瓶颈，尤其在 HDD 或慢速 eMMC 上。
2. **自动拟合的保守性**：`--moe-cache-fit` 需联合测量主模型 + DFlash draft context（#35189），拟合不准仍可能 OOM 或浪费容量。
3. **`--swa-full` 的显存代价**：保留全部 SWA cell 提升恢复质量，但显存占用上升，与稀疏卸载目标存在张力。
4. **BF16 激活需设备守卫**：并非所有后端/架构支持，启用前需确认（#33975 的 guards）。
5. **抢占重算的算力代价**：unified-KV preemption 通过"暂停+重算"换公平性，被抢占请求的**重复 Prefill 成本**需在调度策略中权衡。
6. **Release Notes 缺统一 benchmark**：性能收益高度依赖硬件与负载，**不能直接引用为通用加速比**。

### 5.3 给推理 Infra 工程师的启发

1. **把缓存做成"分层 + 图内查找"**：MoE 专家缓存不应是宿主侧调度，而应融合进计算图（in-graph lookup），减少同步点；分层（VRAM→RAM→Disk）让"模型大于内存"成为可部署场景。
2. **去重是显存杠杆**：循环 MoE 层的物理 bank 去重（#33130）说明**结构感知的权重去重**比通用压缩更有效。
3. **Prompt 缓存要"持久化 + 权限 + 跨 slot"**：磁盘持久化解决重启失效，0600 权限解决多租户安全，跨 slot 共享解决并发重复 Prefill——三者缺一不可。
4. **调度器要有"抢占-重算"状态机**：统一 KV 满时不是拒绝而是暂停+重算，是提升短请求公平性的关键设计。
5. **自动拟合要联合预算**：`--moe-cache-fit` 同时考虑主模型与投机草稿模型，提示**投机解码的显存预算必须纳入统一规划**。
6. **分词一致性是精度基础设施**：用专用 BPE 引擎替换 `std::regex`（#35021）提醒我们，**pre-tokenizer 与 HF 的一致性**直接影响输出质量，值得作为一等公民投入。

---

**总结**：llama.cpp v1.3.0 是一次**系统能力跃迁**——从"能跑模型"到"能作为带分层缓存、持久化前缀、抢占调度的轻量推理服务运行"。其工程价值不在于单点加速比，而在于**把 MoE 磁盘分层、稀疏 KV 卸载、Server 调度三块拼图补齐**，使本地/边缘推理在"模型大于内存"和"多轮并发"两类真实负载下变得可行。落地时需以目标硬件的 llama-bench 实测为准，并显式权衡磁盘 I/O、`--swa-full` 显存与抢占重算成本。

---

### 精读 2：FlashAttention fa4-v4.0.0.beta46 发布
- **英文原标题**: [Dao-AILab/flash-attention Release] fa4-v4.0.0.beta46
- **来源 / 类型**: GitHub (Dao-AILab/flash-attention) (release) | **细分方向**: 高性能算子与图编译
- **综合评分**: 7.81 (AI 价值分: 8.2 / 热度分: 6.7)
- **原文链接**: https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46

# 深度阅读与详细讲解报告：FlashAttention `fa4-v4.0.0.beta46` 发布解读

> **说明**：本次 Release Note 原文仅 433 字符，属于典型的"增量迭代型"工程发布，不含论文式的方法论推导与实验表格。因此本报告将采取"**Release Note 逐条拆解 + 底层机制还原 + 工程语境补全**"的方式展开：对每一条变更，我会还原它在 FlashAttention-4（CuTe DSL 重写版）架构中的位置、它解决的物理瓶颈、以及它对推理 Infra 的实际意义。凡属原文未给出的数字，我会明确标注为"原文未披露 / 基于公开架构的合理推断"，不做虚构。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：`fa4-v4.0.0.beta46` 不是一次架构级跃迁，而是 FlashAttention-4 在 **CuTe DSL 后端**上的一次"**高价值场景补齐 + 显存安全护栏 + 编译期开销削减**"的组合拳——核心指向两个当下最热的推理负载：**MLA（Multi-head Latent Attention）解码**与 **head_dim=512 的超大注意力头**，同时把 SplitKV 的临时显存从"无上限"收敛到 **2 GiB 硬上限**。

**它解决的核心问题**：
1. **MLA / 高 head_dim 解码在 SM120/SM121（Blackwell 消费级/工作站级 GPU）上缺失支持**——此前 `head_dim=512` 的 forward 与 `(128, 512)` 形状的 GQA MLA decode 在 SM120/SM121 上无法走 CuTe 快速路径。
2. **SplitKV 自动切分的 partial-output scratch 显存无界增长**——在长上下文、大 batch、多 split 场景下可能触发 OOM。
3. **SM90（Hopper）local forward 路径中 V descriptor 的冗余更新**——属于指令级/描述符级的无效开销。
4. **CuTe 编译期 `const_expr` 重写未与 QuACK 生态对齐**——影响编译产物质量与代码复用。

**硬核收益（原文披露范围）**：
- 新增 **SM120/SM121 上 `head_dim=512` forward** 与 **`(128, 512)` GQA MLA decode** 两条能力路径（PR #3342）。
- SplitKV partial-output scratch **硬性封顶 2 GiB**（PR #3395），把"可能 OOM"变为"确定可控"。
- SM90 local forward **跳过冗余 V descriptor 更新**（PR #3249），减少描述符构造/更新指令。
- 启用 **QuACK 的 mixed `const_expr` if rewrite**（PR #3384），改善编译期常量折叠。

> ⚠️ 原文**未给出**任何吞吐（tokens/s）、TTFT/TPOT、显存占用或算力利用率的量化数字。任何声称"提升 X%"的说法都不应归因于本 Release Note。本报告后续会解释这些改动**为什么**在原理上能带来收益，但不编造数字。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

要理解这四条 PR 的价值，必须先理解 FlashAttention-4 的定位与当前推理 Infra 的物理瓶颈。

### 2.1 FlashAttention-4 的架构语境

FlashAttention-4（`fa4` 分支）是 Dao-AILab 用 **CuTe DSL**（CUTLASS 的 Python 嵌入式 DSL）重写的下一代实现，目标是：
- 用 CuTe 的 **tiled copy / tiled MMA / layout 抽象**替代手写 PTX 与 C++ 模板，降低维护成本；
- 面向 **Hopper（SM90）与 Blackwell（SM100/SM120/SM121）** 的 TMA、WGMMA/UMMA、异步流水线做深度适配；
- 把 kernel 的"形状特化"（head_dim、GQA 比例、是否 causal、是否 split-KV）做成**编译期模板参数**，从而在运行时零分支。

这意味着：**每一个 `(head_dim, GQA, arch)` 组合都需要显式实例化一条 kernel 路径**。这正是本 Release 中 #3342 这类 PR 存在的原因——不是"优化"，而是"**补齐实例化矩阵的空洞**"。

### 2.2 瓶颈一：MLA 解码的 head_dim=512 与 GQA 形状

DeepSeek 系 MLA（Multi-head Latent Attention）在推理时的关键特征是：
- KV 被压缩到低秩 latent（如 `c_KV` 维度 512），解码阶段需要把 latent 投影回每个 head 的 K/V；
- 因此注意力计算中会出现 **head_dim 高达 512** 的 QK^T 与 PV 计算，远超传统 MHA 的 64/128；
- 同时 MLA 常与 **GQA（Grouped Query Attention）** 结合，形成 `(num_q_heads, num_kv_heads)` 高度不对称的形状，例如 `(128, 512)` 这类"128 个 query head 对 512 维 head_dim"的组合。

**物理瓶颈**：Decode 阶段是典型的 **Memory-bound**——每步只处理 1 个（或投机解码下少量）token，算术强度极低，性能完全由 **KV Cache 的 HBM 读取带宽**决定。当 `head_dim=512` 时：
- 单个 KV 向量体积是 `head_dim=128` 的 **4 倍**，KV Cache 读取量线性放大；
- 若 kernel 未针对 512 维做 tile 切分与寄存器/SMEM 布局优化，就会出现 **SMEM 溢出、寄存器 spill、或被迫退化为多趟（multi-pass）计算**，进一步放大 HBM 流量；
- 在 SM120/SM121 上，若根本没有实例化路径，就只能 fallback 到通用实现或 PyTorch 原生 attention，性能断崖式下跌。

**之前为什么不够好**：SM120/SM121 是 Blackwell 的消费级/工作站级 SKU（如 RTX 50 系 / RTX PRO 系列），其 SM 数量、SMEM 容量、TMA 能力与 SM100（B200）存在差异。fa4 早期主要面向 SM90/SM100 打磨，SM120/SM121 的 `head_dim=512` 与 MLA decode 形状属于"**长尾但高价值**"的空洞——本地部署 DeepSeek 类模型的用户正好卡在这里。

### 2.3 瓶颈二：SplitKV 的显存无界增长

**SplitKV（FlashDecoding）** 是长上下文 decode 的标准手段：当 KV 序列很长而 batch/head 并行度不足时，把 KV 沿序列维切成 `S` 个 split，每个 split 独立计算局部 attention 输出（partial output）与 log-sum-exp 统计量，最后做一次 **reduce** 合并：

$$
O = \frac{\sum_{s=1}^{S} e^{m_s - m} \cdot O_s}{\sum_{s=1}^{S} e^{m_s - m}}, \quad m = \max_s m_s
$$

其中 $O_s \in \mathbb{R}^{d}$ 是第 $s$ 个 split 的 partial output，$m_s$ 是其局部最大值。

**物理瓶颈**：partial-output scratch 的显存占用为

$$
\text{Scratch} \approx B \times H_q \times S \times d \times \text{sizeof(dtype)}
$$

当 `head_dim=512`（$d$ 大）、batch 大、上下文极长导致自动选择的 $S$ 很大时，这个 scratch 会**爆炸式增长**。更糟的是，SplitKV 的 split 数往往是**启发式自动决定**的（按 SM 占用率、序列长度动态选），开发者难以预判峰值显存，导致"**平时没事、长上下文突发 OOM**"的经典生产事故。

**之前为什么不够好**：scratch 大小没有硬上限，等于把显存安全性交给了启发式调度器。在 multi-tenant 推理服务里，一个长请求就可能打爆整卡显存，拖垮同卡其他请求。

### 2.4 瓶颈三：SM90 local forward 的 V descriptor 冗余更新

在 Hopper 的 CuTe 实现中，TMA（Tensor Memory Accelerator）通过 **descriptor** 描述张量的地址、stride、swizzle 模式。Kernel 主循环中，每处理一个 KV tile 都需要推进 descriptor 的偏移。

**物理瓶颈**：descriptor 的构造/更新是**标量指令 + 特殊寄存器写入**，虽然单条开销小，但在 inner loop 中每 tile 重复执行、且当 V 的 descriptor 在 local forward 路径中**并未实际变化**时，这些更新就是纯浪费——它们占用 issue slot、可能引入依赖链、并干扰编译器对循环的调度。在 attention 这种"计算与访存高度交织"的 kernel 里，**指令发射带宽本身就是稀缺资源**。

### 2.5 瓶颈四：编译期 `const_expr` 重写与 QuACK 生态

CuTe DSL 中，`const_expr` 用于标记编译期常量分支，使 Python 层的 `if` 在 trace 阶段被折叠，避免生成运行时分支。**QuACK** 是 Dao-AILab 的另一套基于 CuTe 的量化/算子库。若 fa4 不 opt-in QuACK 的 mixed `const_expr` if rewrite 规则，则：
- 部分本可在编译期折叠的分支会残留为运行时分支；
- 与 QuACK 共享的 kernel 片段无法复用同一套重写 pass，导致代码分叉与编译产物不一致。

---

## 3. 核心架构与关键技术深潜 (How It Works — 重点详讲)

下面逐条拆解四个 PR 的机制。

### 3.1 PR #3249 — `[CuTe, SM90] Skip redundant V descriptor updates in local forward`

**目标**：在 SM90 的 local forward 路径中，消除对 V 张量 TMA descriptor 的重复更新。

**机制还原**：

在 FlashAttention 的 tiled 主循环中，典型结构是：

```
for each KV tile j:
    load K_j  (TMA)
    load V_j  (TMA)
    S = Q @ K_j^T
    P = softmax_rescale(S)
    O += P @ V_j
```

CuTe 中，TMA load 需要一个 `Copy_Traits` / descriptor 对象，其内部编码了 **global tensor 基址 + tile 偏移**。当 tile 沿序列维推进时，descriptor 的偏移需要更新。

**关键洞察**：在 "local forward"（即单 CTA 内完成、无跨 CTA 通信的 forward 路径）中，V 的 descriptor 在某些循环结构下**其基址与 stride 在多个 tile 间保持不变**，只有 K 的偏移在变（或反之，取决于 Q/K/V 的布局与 tile 遍历顺序）。此时若仍每轮执行 `descriptor.update(offset)`，就是冗余。

**优化手段**：把 V descriptor 的更新**提升到循环外（loop-invariant code motion）**，或通过编译期判断（`const_expr`）在 descriptor 不变的分支上跳过更新。

**为什么有效（直觉）**：
- 减少 inner loop 的标量指令数 → 释放 issue slot 给 MMA/TMA 指令；
- 打断 descriptor 更新与 TMA 发射之间的**伪依赖链**，让编译器/硬件调度器能更早发射下一轮 TMA；
- 在 SM90 上，TMA 与 WGMMA 的 overlap 是性能命脉，任何 inner loop 的额外指令都可能拉长关键路径。

**工程意义**：这是典型的"**微架构级指令削减**"，单看收益不大，但在 memory-bound 的 decode 与 compute-bound 的 prefill 中都能稳定贡献几个百分点的效率，且**零精度影响**。

### 3.2 PR #3342 — `[CuTe, SM120] Add head_dim=512 forward and (128, 512) GQA MLA decode for SM120/SM121`

这是本 Release **最有分量**的一条。

**目标**：为 SM120/SM121 新增两条 kernel 实例化路径：
1. `head_dim=512` 的 **forward**（prefill 场景）；
2. `(128, 512)` 形状的 **GQA MLA decode**（decode 场景）。

**为什么 `head_dim=512` 难做**：

FlashAttention 的核心是把 $QK^T$ 与 $PV$ 分块在 SMEM/寄存器中完成，避免物化 $N \times N$ 注意力矩阵。当 $d = 512$ 时：

- **SMEM 压力**：一个 KV tile 若取 `BLOCK_N = 64`，则 K tile 占 $64 \times 512 \times 2\text{B} = 64\text{KB}$（fp16/bf16），V tile 同样 64KB，加上 Q tile（`BLOCK_M × 512`）与双缓冲，很容易突破 SM120 的 SMEM 上限（Blackwell 消费级 SKU 的 SMEM 通常小于数据中心 SKU）。
- **寄存器压力**：$S = QK^T$ 的累加器尺寸为 `BLOCK_M × BLOCK_N`，而 $O$ 累加器为 `BLOCK_M × 512`——后者是 `head_dim=128` 时的 **4 倍**，极易触发 register spill。
- **MMA 形状约束**：WGMMA/UMMA 的指令形状对 $K$ 维（即 head_dim）有对齐要求，512 需要拆成多个 MMA 步骤累加。

**因此实现上必须**：
- 缩小 `BLOCK_M` / `BLOCK_N` 以适配 SMEM 与寄存器预算；
- 对 $O$ 累加器做**分片（split across warps / 沿 d 维切分）**，让每个 warp 只持有 $d$ 的一部分；
- 对 $QK^T$ 的 $K$ 维（512）做**多步 MMA 累加**，并在 SMEM 中合理 swizzle 以避免 bank conflict；
- 在 decode 路径上，由于 $M=1$（或投机解码下很小），应走 **GEMV 风格**的 tile 策略，重点优化 KV 的 TMA 流式读取与 $O$ 的在线 softmax 更新。

**`(128, 512)` GQA MLA decode 的含义**：
- `128` 通常指 **query head 数**（或 Q 的 tile 维度），`512` 是 head_dim；
- GQA 意味着 KV head 数远小于 Q head 数，多个 Q head 共享同一份 KV——这带来**KV 复用**机会：一次 TMA 加载的 KV tile 可服务多个 Q head，从而摊薄 HBM 带宽压力。这正是 MLA decode 在 memory-bound 下的关键优化点。
- 实现上需要把"**KV 加载一次、多 Q head 复用**"的循环结构显式化，否则会退化为每个 Q head 重复读 KV，带宽直接翻数倍。

**对推理 Infra 的意义**：这让 **DeepSeek 类 MLA 模型 + 高 head_dim 架构** 能在 SM120/SM121 硬件上走原生快速路径，而不是 fallback。对于本地/边缘部署场景（RTX PRO / 工作站），这是"能不能用"的问题，而非"快多少"的问题。

### 3.3 PR #3384 — `[CuTe] Opt in to QuACK's mixed const_expr if rewrite`

**目标**：让 fa4 的 CuTe kernel 采用 QuACK 提供的 `const_expr` if 重写规则。

**机制还原**：

CuTe DSL 在 trace Python 代码生成 IR 时，遇到 `if cond:` 需要判断 `cond` 是否为编译期常量：
- 若是 `const_expr`，则**在 trace 阶段求值并只保留一个分支**，生成零运行时开销的代码；
- 否则生成运行时分支（在 GPU 上表现为 predicate / branch 指令）。

"**mixed `const_expr` if rewrite**"指的是：当一个 `if` 条件中**混合了编译期常量与运行期值**（例如 `if is_causal and tile_idx < n_tiles:`），重写 pass 会尝试把常量部分**提取并折叠**，把混合条件化简为纯运行期条件或纯编译期分支。

**为什么重要**：
- 减少生成的运行时分支 → 减少指令数、避免 warp divergence；
- 与 QuACK 共享同一套重写规则 → 两个库的 kernel 片段可以**统一编译管线**，减少维护分叉；
- 对 attention 这种"causal / non-causal、split-KV / non-split、GQA / MHA"多维度特化的 kernel，编译期折叠能显著**缩小生成代码体积**，改善 I-cache 命中。

**注意**：这是"opt in"（选择性启用），说明该重写规则尚属实验性/渐进推广，可能存在边界 case 需要逐步验证——这是 beta 版本的典型特征。

### 3.4 PR #3395 — `[CuTe] Cap automatic SplitKV partial-output scratch to 2 GiB`

**目标**：给自动 SplitKV 的 partial-output scratch 加上 **2 GiB 硬上限**。

**机制还原**：

前面已给出 scratch 规模公式：

$$
\text{Scratch} = B \times H_q \times S \times d \times \text{sizeof(dtype)}
$$

自动 SplitKV 会依据启发式选择 $S$（split 数）。新逻辑引入约束：

$$
B \times H_q \times S \times d \times \text{sizeof(dtype)} \le 2\text{ GiB}
$$

当启发式给出的 $S$ 导致超限时，**回退到更小的 $S$**（即减少并行 split 数，牺牲部分并行度换取显存安全）。

**为什么是 2 GiB**：
- 这是一个**工程经验阈值**：足够覆盖绝大多数正常负载的 SplitKV 需求（例如 $B=32, H_q=32, d=128$, fp16 时，2 GiB 允许 $S \approx 8192$，远超实际需要），
- 同时保证在极端长上下文/大 batch 下不会把整卡显存吃光，给 KV Cache 与激活留出空间；
- 2 GiB 也是"**可预测的显存预算**"——推理服务可以据此做容量规划（capacity planning），把 scratch 当作固定开销计入。

**权衡（Trade-off）**：
- 当 $S$ 被强制下调时，**并行度下降**，长上下文 decode 的延迟可能上升（因为 split 少了，单 split 要处理的 KV 更长）；
- 但这是"**用可控的性能退化换确定的不 OOM**"，在生产环境中几乎总是正确选择——OOM 是灾难性的，延迟上升是可接受的。

**工程细节推断**：实现上通常是在选择 $S$ 的启发式函数里加入一个 `max_splits` 计算：

$$
S_{\max} = \left\lfloor \frac{2\text{ GiB}}{B \times H_q \times d \times \text{sizeof(dtype)}} \right\rfloor
$$

然后取 $S = \min(S_{\text{heuristic}}, S_{\max})$，并保证 $S \ge 1$。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**必须坦诚说明**：本 Release Note **未包含任何 benchmark 数据、硬件平台说明、模型规模或消融实验**。它是一份纯粹的 changelog。因此本节只能给出：

### 4.1 原文披露的"能力矩阵"变化

| 变更 | 硬件 | 场景 | 性质 |
|---|---|---|---|
| #3249 | SM90 (Hopper) | local forward | 指令级优化（零精度影响） |
| #3342 | SM120/SM121 (Blackwell 消费/工作站) | `head_dim=512` forward + `(128,512)` GQA MLA decode | **新增能力路径**（从无到有） |
| #3384 | CuTe 通用 | 编译期分支折叠 | 编译产物质量优化 |
| #3395 | CuTe 通用 | SplitKV 显存护栏 | 安全性/可预测性 |

### 4.2 合理的性能预期（非原文数据，标注为推断）

- **#3342 的收益是"阶跃式"的**：在 SM120/SM121 上，MLA decode 从"fallback 到通用实现"变为"原生 CuTe kernel"，预期是**数倍级**的吞吐提升（因为 fallback 路径通常无法有效利用 TMA 与异步流水线）。但具体倍数取决于 fallback 实现，原文未给。
- **#3249 的收益是"百分点级"的**：inner loop 指令削减通常带来 1~5% 的效率提升，在 memory-bound 场景下更明显。
- **#3395 的收益是"可用性"而非"性能"**：它不提升峰值吞吐，但消除了长上下文下的 OOM 风险；代价是极端场景下 $S$ 被截断导致延迟略升。
- **#3384 的收益体现在编译时间与代码体积**，运行时收益间接（I-cache、分支预测）。

### 4.3 消融视角

由于是增量 Release，不存在"去掉某模块后性能下降多少"的消融表。但可以从**依赖关系**推断贡献权重：
- 对 **SM120/SM121 用户**：#3342 是唯一决定性变更，其余三条几乎无感；
- 对 **SM90 用户**：#3249 是主要收益；
- 对 **所有用户**：#3395 是稳定性收益，#3384 是编译期收益。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

1. **本地/边缘部署 DeepSeek 类 MLA 模型**：SM120/SM121 硬件（RTX 50 系、RTX PRO 工作站）上的 `head_dim=512` + GQA MLA decode 路径，是本 Release 最直接的目标场景。
2. **长上下文 decode 服务**：SplitKV 的 2 GiB 上限让显存预算可预测，适合 multi-tenant 推理服务做容量规划。
3. **Hopper 集群的 prefill 密集型负载**：#3249 的指令削减对 prefill 的 compute-bound 场景有稳定收益。
4. **使用 QuACK 生态的团队**：#3384 让 fa4 与 QuACK 共享编译管线，便于统一维护。

### 5.2 潜在代价与局限性

- **Beta 状态**：版本号 `4.0.0.beta46` 表明 API 与 kernel 行为仍可能变动；#3384 是 "opt in"，说明重写规则尚未默认启用，存在边界 case 风险。
- **2 GiB 上限的副作用**：极端长上下文（如 1M token）下，$S$ 被截断会导致并行度不足，decode 延迟上升；用户若确实需要更大 scratch，可能需要手动配置或接受 OOM 风险。
- **形状特化的维护成本**：`(128, 512)` 这类硬编码形状意味着每新增一种模型架构（不同 head_dim、不同 GQA 比例），都需要新增实例化路径——这是 CuTe 编译期特化范式的固有代价。
- **硬件前提**：SM120/SM121 的 SMEM/寄存器预算与 SM100 不同，kernel 的 tile 参数是针对该 SKU 调优的，跨 SKU 迁移需重新验证。
- **原文信息缺失**：无 benchmark、无精度验证数据、无回归测试说明——生产落地前必须自行做精度与性能回归。

### 5.3 给推理 Infra 工程师的启发

1. **"能力补齐"优先于"微优化"**：在推理 Infra 中，一条缺失的 kernel 路径（fallback）造成的性能损失，往往比十条微优化加起来还大。#3342 的价值远高于 #3249，正是这个道理。做性能优化时，先画"**形状 × 硬件 × 场景**"的支持矩阵，找空洞，再谈优化。
2. **显存护栏是生产级 kernel 的必备品**：任何"自动决定并行度/切分"的启发式，都必须配一个**硬上限**。#3395 的 2 GiB cap 是教科书式的做法——把"不可预测的 OOM"转化为"可预测的性能退化"。
3. **inner loop 的标量指令也是资源**：在 TMA + 异步 MMA 的现代 GPU 上，指令发射带宽与依赖链管理是性能命脉。loop-invariant 的 descriptor 更新、地址计算、predicate 计算，都应尽量提升到循环外或编译期折叠。
4. **编译期特化是双刃剑**：CuTe DSL 的 `const_expr` 特化能带来零运行时分支的极致性能，但代价是**实例化矩阵爆炸**与编译时间增长。工程上需要建立"**按需实例化 + 编译缓存**"的机制，避免为长尾形状付出过高编译成本。
5. **关注生态对齐**：opt-in QuACK 的重写规则说明，算子库之间的**编译管线统一**能减少维护分叉。团队自研 kernel 时，应尽量复用上游的 DSL pass 与重写规则，而非各自造轮子。

---

**总结**：`fa4-v4.0.0.beta46` 是一份"**务实**"的 Release——它没有炫技式的架构突破，但精准命中了 MLA/高 head_dim 在 Blackwell 消费级 SKU 上的能力空洞（#3342）、SplitKV 的显存安全隐患（#3395）、Hopper inner loop 的指令冗余（#3249）以及编译期折叠的生态对齐（#3384）。对推理 Infra 工程师而言，它的最大启示是：**在 kernel 工程中，"补齐支持矩阵"与"加显存护栏"的 ROI，往往高于追逐单点微优化**。

---

### 精读 3：MXFP4-BP211：面向统一内存 Blackwell MoE 的零开销渐进位平面分解与按请求精度缩放
- **英文原标题**: MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs
- **来源 / 类型**: arXiv (paper) | **细分方向**: 低比特量化与精度优化
- **综合评分**: 7.57 (AI 价值分: 9.0 / 热度分: 3.5)
- **原文链接**: https://arxiv.org/abs/2612.50342

# MXFP4-BP211 深度阅读报告

> **论文**：MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs
> **作者**：Eduardo Fonseca（arXiv 预印本）

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：MXFP4-BP211 把原生 OCP MXFP4（E2M1）的 4 个比特按 `[s,e1] | [e0] | [m0]` 拆成三个**严格 64 KiB 页对齐、128 B 缓存行互不重叠**的位平面，使得推理时只需读取所需平面、用 5 条无分支 SWAR 逻辑指令在寄存器内重组回原生 FP4 格式，直接喂给 Blackwell FP4 Tensor Core——从而在**零额外内存、零额外磁盘、零额外 CUDA Graph** 的前提下，实现按请求粒度的 2/3/4-bit 精度切换。

**解决的核心问题**：在统一内存（Grace-Blackwell）工作站集群上服务 2.78T 参数的 MoE 模型（Kimi-K3.1-Pro，104B 激活，1.35 TiB 原生 MXFP4 专家权重）时，超过一半的路由专家必须驻留在主机内存并跨 NVLink-C2C 流式传输。这形成"带宽 vs 精度"的尖锐矛盾：静态 4-bit 保真但每冷专家 16.67 MB 传输量；静态 2-bit 减半带宽但 KLD 恶化约 6 倍且永久丢失 4-bit 权重；无损压缩被实测熵下界 3.6400 bpw 封死；双副本存储则撑爆 494.5 GiB 主机 RAM。

**硬核收益**：
- **带宽效率**：GB300 NVLink-C2C 上 fast 模式达 **1.94×**（98.0% 理论线速上限），RTX PRO 6000 PCIe Gen5 上达 **1.979×**（99.9% 上限）；纯 GDDR7（1,647 GB/s）下仍比 flat MXFP4 快 **1.40×–1.61×**（M=1）。
- **精度**：balanced 模式相对 L2 误差比独立 3-bit 方案低 **7.3%**（0.215648 vs 0.232577），且保留 0-ULP 4-bit 无损恢复能力。
- **端到端服务**：双 GB300 服务 2.78T 模型（1M KV，973/973 请求零错误），冷 64K prefill 相对 BP211 high 提升 **+64.9%（balanced）/ +81.0%（fast）**，峰值 5,017 tok/s 反超 v3.0a flat MXFP4 的 4,917 tok/s，冷 TTFT 加速 **2.07×**。
- **零开销**：0 B 额外 RAM、0 B 额外磁盘、0 额外 CUDA Graph、仅 0.52 MiB HBM 存 per-mode 缩放因子；16/16 内核零寄存器溢出。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 统一内存 MoE 的物理带宽墙

Kimi-K3.1-Pro 有 93 层、92 个 Latent SiTU MoE 层，每层 896 个路由专家（top-16），共 82,432 个专家，QAT 量化为 OCP MXFP4（E2M1 nibble + block-32 UE8M0 缩放），原始占 1,347.12 GiB（4.2500 bpw），经 1-bit 压缩缩放因子（csf_tma_v2）后为 1,279.8 GiB（4.0377 bpw，EP=2 下每 rank 639.92 GiB）。

双站集群（2×DGX Station GB300：每节点 250 GiB HBM3e + 494.5 GiB Grace LPDDR5X；加 2×RTX PRO 6000：每卡 95.6 GiB GDDR7）总 GPU 显存约 690 GiB、主机 RAM 约 989 GiB。即便填满所有 GPU 槽位（每 rank 12,050 个 HBM3e 槽 + 7,628 个 RTX 槽），仍有 **21,538/rank 个专家**必须驻留 Grace LPDDR5X 并跨 NVLink-C2C（约 250–450 GB/s，对比 HBM3e 的 6.8–8.0 TB/s）流式传输。**这是典型的 Memory-bound 场景**：计算单元大量空闲，瓶颈完全在权重搬运。

### 2.2 四条路都走不通

1. **静态 4-bit 跨 C2C**：保真（实测增量 T=1 KLD 仅 0.00585±0.01017，top-1 一致率 98.28%），但每冷专家 16.67 MB，带宽代价最大。
2. **静态 2-bit 冷权重**：字节减半（~2×），但 KLD 膨胀约 6×（0.034–0.038），且永久丢弃原生 4-bit 权重，无法升级。
3. **无损压缩撞熵墙**：审计 n=96 个真实专家（3.17B 权重，跨 L1/L3/L47/L87），16 符号熵 H₀=3.759–3.769 bpw，符号位完全无相关（H(sign)=1.000000 b，相邻匹配率 49.9991%）。即便规范化冗余有符号零（+0.0 与 −0.0 各占 6.042%，可回收 0.12084 bpw = 19.15 GiB/rank），block-32 条件香农下界仍是 **3.6400 bpw**（576.88 GiB/rank）——**数学上证明无损压缩不可能达到 2–3 bpw**。
4. **双副本存储**：单份 4-bit Grace 层已占约 346 GiB / 494.5 GiB 主机 RAM，叠加 OS 缓冲与 1M-token KV Cache 后，双副本直接溢出。

### 2.3 既有渐进量化方案为何在 Blackwell 上失效

Any-Precision LLM、BitStack、Matryoshka Quantization 等渐进/嵌套方案针对的是**整数权重（INT2/3/4）**，依赖共享内存 LUT 或软件 FP16/BF16 反量化。在 Blackwell 上，放弃原生 FP4 Tensor Core MMA（SM103 tcgen05 达 15 PFLOPS；SM120 mxf4 m16n8k64）改用 FP16/BF16 MMA（2.5 PFLOPS）会**损失 6× 峰值算力**，且无法无损重建原生浮点 MXFP4。论文的 SM120 实测消融证实：SIMT 标量 FMA 卡在约 490 GB/s 的 ALU 墙上（M=4/8 时仅 1.00–1.02×），完全 compute-bound。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 原生 E2M1 分层与 64 KiB / 128 B 互斥位平面

OCP MXFP4 将每个权重编码为 4-bit E2M1 nibble $n=[s,e_1,e_0,m_0]$，每 32 个元素共享一个 8-bit UE8M0 指数：

$$v(s,e_1,e_0,m_0)=(-1)^s\cdot\begin{cases}0.5\,m_0 & (e_1,e_0)=(0,0)\\ 2^{2e_1+e_0-1}(1+0.5\,m_0) & \text{else}\end{cases}$$

无符号幅值枚举为 $\{0.0,0.5,1.0,1.5,2.0,3.0,4.0,6.0\}$。对 n=64 个真实专家的 nibble 分层统计显示权重沿比特层级自然分层：**68.12% 的权重 $e_1=0$**（0.0: 12.084%，0.5: 22.062%，1.0: 18.966%，1.5: 15.007%），31.88% 的权重 $e_1=1$（2.0: 14.916%，3.0: 10.346%，4.0: 5.373%，6.0: 1.246%）。这个分布是位平面分解能"按需读取"的统计基础。

**关键工程巧思**：一个 Kimi-K3.1-Pro 路由专家由融合 gate/up 的 `w13_packed`（[6144,3584]，11,010,048 B = 168×64 KiB 页）和 down 投影 `w2_packed`（[3584,3072]，5,505,024 B = 84×64 KiB 页）组成，共 33,030,144 权重 = 16,515,072 B = 252×64 KiB 页，外加 `csf_rows`（155,776 B/exp = 0.0377 bpw，含 129,024 B 的 1-bit 缩放标志 + 26,752 B 的 per-row UE8M0 锚点/异常表/TMA 对齐填充）。由于 168 和 84 都是 64 KiB 的整数倍，且 `w13_packed`、`w2_packed`、`csf_rows` 存为**分离的连续张量**而非按专家交错，每个专家的位平面天然落在精确的 64 KiB OS 页与 128 B 缓存行边界上：

- **Plane 0（hi2，50%，$[s,e_1]$）**：8,257,536 B/exp = 126×64 KiB 页（64,512×128 B 行）
- **Plane 1（mid1，25%，$[e_0]$）**：4,128,768 B/exp = 63×64 KiB 页（32,256×128 B 行）
- **Plane 2（fine1，25%，$[m_0]$）**：4,128,768 B/exp = 63×64 KiB 页（32,256×128 B 行）

$126+63+63=252$ 页精确对齐。因为 Grace Linux 用 64 KiB OS 页、Blackwell L2/C2C/GDDR7 传输用 128 B 缓存行，严格对齐保证了 fast 模式的流式加载（`ld.global.cs.v4.u32` / `v2.u32`）**不触碰 mid1/fine1 的任何页或缓存行**，balanced 模式不触碰 fine1。总存储开销：0 B 额外 RAM、0 B 额外磁盘、0.52 MiB HBM（跨全部 92 个 MoE 层的 per-matrix Frobenius 方差匹配缩放因子 `alpha_modes`）。

### 3.2 五逻辑操作无分支 SWAR 解包

为在不使用 LUT 和共享内存的前提下维持满速 FP4 Tensor Core 吞吐，MXFP4-BP211 在单个 `uint32_t` 寄存器内重建 8 个 4-bit E2M1 nibble，采用紧凑的无分支 SWAR 组合——balanced 模式最多 **5 条逻辑 SWAR 操作**（两次位平面 scatter、一次 1-bit 移位、两次按位 OR；fast 为 2 条，high 为 6 条），编译为短小的无分支整数 shift/mask/OR PTX 序列，**零 LUT、零共享内存、16 个 sm_103a/sm_120a 内核全部零寄存器溢出**。

设 `scatter_hi2(hi2)` 将 16 个打包的 $[s,e_1]$ 位对写入 8 个 nibble 的 bits [3:2]，`scatter_bit(p)` 将 8 个打包位写入这些 nibble 的 bit [0]：

- **fast 模式**：OR 上 `0x22222222u` 置 $(e_0,m_0)=(1,0)$，映射 $e_1=0\to\pm1.0$、$e_1=1\to\pm4.0$，再乘 epilogue 缩放 $\alpha_{\text{vm}}=\|W_{\text{MXFP4}}\|_F/\|W_{\text{fast}}\|_F\approx 0.728$。结果 8,413,312 B/exp，字节减 **49.5%**，线速上限 1.981×。
- **balanced 模式**：恢复 $e_0$ 并 OR 上 `0x11111111u` 置 $m_0=1$，将四个 $(e_1,e_0)$ 层映射到 $\{\pm0.5,\pm1.5,\pm3.0,\pm6.0\}$，12,542,080 B/exp，字节减 **24.8%**，线速上限 1.329×。**关键数学性质**：中点与端点之比在每个正规八度上恒定（$1.25/1.5=2.5/3.0=5.0/6.0=0.833$），因此单个 per-matrix $\alpha_{\text{vm}}\approx 0.803$ 即可同时居中所有活跃幅值桶，无需 LUT。
- **high 模式**：全部四比特 $[s,e_1,e_0,m_0]$ 重建，0-ULP 比特精确原生 MXFP4（$\alpha=1.0$）。

### 3.3 零图开销运行时集成与无损 HBM 缓存一致性

**单 CUDA Graph 切换**：为每个精度档单独捕获 CUDA Graph 会使图捕获延迟和工作区池在 >100 个服务 shape 上翻三倍。MXFP4-BP211 在每个 shape 的**单个捕获图内执行全部三档**（0 额外图、0 重捕获、0 分配）：每个请求把 `quality_mode ∈ [0.0, 1.0]` 写入运行时参数缓冲，warp 级解析内核在冷专家解包前归约：

$$q_{\text{eff}}=\max_{r\in\text{live\_rows}}\texttt{quality\_mode}[r]$$

因此同批的 fast 请求**永远不会降级**并发的 high/balanced 请求——在不切分连续批的前提下保住 per-request 质量 SLA。

**协作式 0-ULP HBM 缓存提升**：统一内存 MoE 运行时中，8-SM Green-Context 持久搬运器异步将热 Grace 专家提升到 Tier-0 GPU HBM 缓存槽（GB300 上 12,050 个原生 4-bit 槽）。用 `kLayerFlagBp211Host` 标记 BP211 层后，搬运器**无条件读取全部三个平面（hi2+mid1+fine1+CSF）并重组 100% 0-ULP 原生 4-bit MXFP4 进 HBM**，无论请求方 `quality_mode` 为何——防止热层被有损污染。

**并行打包**：为消除 1.35 TiB 专家的离线导出瓶颈，32 线程 GIL 释放的 CPU 位平面打包器单遍完成三平面转置与 `alpha_modes` 计算，实测 **21.03× 加速**，0-ULP 往返一致。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**测试平台**：数据中心 GB300（SM103，cc 10.3，152 SM，NVLink-C2C）与工作站 RTX PRO 6000 Blackwell（SM120，cc 12.0，188 SM，95.03 GiB GDDR7，PCIe Gen5 52.9 GB/s 持续带宽）。模型为 Kimi-K3.1-Pro 真实权重。

### 4.1 真实权重精度（n=16 专家 / 48 矩阵，跨 L1/L24/L47/L87）

| 模式 | Bytes/Exp | bpw | 线速上限 | 余弦相似度 | 相对 L2 误差 | 0-ULP 4b? | FP4 TC? |
|---|---|---|---|---|---|---|---|
| BP211 high | 16,670,848 | 4.0377 | 1.00× | 1.000000 | 0.000000 | 是 | 是 |
| BP211 balanced | 12,542,080 | 3.0377 | 1.33× | 0.976738 | 0.215648 | 是 | 是 |
| 独立 p3-trick-vm | 12,540,576 | 3.0374 | 1.33× | 0.972947 | 0.232577 | 否 | 是 |
| BP211 fast | 8,413,312 | 2.0377 | 1.98× | 0.927544 | 0.380555 | 是 | 是 |
| 独立 p2_05_20_reopt | ~8.41 MB | ~2.04 | ~1.98× | 0.935309 | — | 否 | 否 |

三点发现：(1) balanced 在相同 3.04 bpw 下**严格优于**独立 3-bit 方案，相对 L2 误差低 7.3%，且保留无损 4-bit 升级能力；(2) fast 相对无约束重优化 2-bit 有诚实的 −0.0078 余弦代价，但后者永久破坏 3/4-bit 恢复；(3) per-row FP16 质心仅增加 +0.0013 余弦，却破坏原生 E2M1 Tensor Core 兼容性（6× MMA 损失）。

### 4.2 GB300 NVLink-C2C 实测（n=20 计时事件）

| 负载 | 模式 | 线速上限 | 延迟 | 有效 C2C 带宽 | 加速比 | 上限效率 |
|---|---|---|---|---|---|---|
| Prefill 64 专家 | high | 1.00× | 4.122 ms | 258.85 GB/s | 1.00× | 100% |
| Prefill 64 专家 | balanced | 1.33× | 3.541 ms | — | 1.16× | 87.2% |
| Prefill 64 专家 | fast | 1.98× | 2.122 ms | 253.78 GB/s | **1.94×** | **98.0%** |
| Decode 4 专家 | high | 1.00× | 250.7 μs | 266.04 GB/s | 1.00× | 100% |
| Decode 4 专家 | fast | 1.98× | 136.7 μs | 246.18 GB/s | **1.83×** | 92.4% |

fast 在 64 专家 C2C 切片上达 1.94×（98.0% 线速上限），同时维持 253.78 GB/s（距 high 的 258.85 GB/s 仅 2.0%）——**证实 64 KiB/128 B 互斥消除了未读平面流量，且无分支 SWAR 计算完全隐藏在 NVLink-C2C 之后**。balanced 因需发两条地址流（hi2+mid1）同时写满 4-bit 暂存 tile 到 HBM，捕获 87–89% 理论缩放。

### 4.3 RTX PRO 6000 PCIe Gen5 与纯 GDDR7 Roofline

**PCIe Gen5**（52.9 GB/s，1.07 GiB 冷工作集）：balanced 1.329×（100.0% 上限）、fast 1.979×（99.9% 上限），几乎完美贴合字节缩放。

**纯 GDDR7（1,647 GB/s，>10× L2 冷工作集）**：对比 SIMT 标量 FMA（卡在 ~490 GB/s ALU 墙，M=4/8 时仅 1.00–1.02×）与原生 SM120 mxf4 Tensor Core（4-warp split-K，K 循环零 SMEM，128 B 扇区合并加载）。后者饱和 1,647 GB/s，且在 Dense 70B、Dense 32B、1T MoE 上**即使从 VRAM 直读也击败单流 flat MXFP4**：M=1 时 fast 达 **1.40×–1.61×**（vs flat），M=8 时 1.28×–1.53×。

**诚实 Roofline 结论**：在 1.65 TB/s 纯 GDDR7 下，`bp211_high` 的三流加载 + SWAR 解包相对单流 flat 有 1.09×–1.54× 开销（而在 C2C/PCIe 上三流 SWAR 完全隐藏）。但 `bp211_fast` 仍比 flat 快 1.40×–1.61×，并支持**零额外 VRAM 的自投机草稿**。

### 4.4 端到端 2.78T 服务

双 GB300 隔离服务（defer_mode=0.0，973/973 请求零错误）：冷 64K prefill 相对 BP211 high（2,747±717 tok/s）提升 **+64.9%（balanced）/ +81.0%（fast）**，峰值 5,017 tok/s 略超 v3.0a flat 的 4,917 tok/s；冷 TTFT 加速 **2.07×**；10/10 推理/编码通过率全模式一致；解码 KLD 呈单调 Pareto 前沿（T=1：0.00805 → 0.01058 → 0.02429）。单流 C=1 冷散文解码中，未融合冷流启动开销（~8–11 ms/step）加投机接受敏感度使 fast 与 high 打平甚至略慢（59.81 vs 66.89 tok/s）。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **统一内存/分层内存 MoE 服务**：权重跨 HBM 与主机 RAM（Grace LPDDR5X）或跨 PCIe 的部署，带宽是绝对瓶颈时收益最大（98–99.9% 线速效率）。
- **需要 per-request 精度 SLA 的多租户服务**：同一连续批内混合不同质量需求的请求，靠 `max` 归约保证不降级。
- **需要"一份存储、多档精度"的部署**：0 B 额外存储即可在 2/3/4-bit 间切换，且 high 档 0-ULP 无损。
- **自投机解码**：fast 档作为零额外 VRAM 的草稿模型。

### 5.2 潜在代价与局限性

1. **fast 档精度折衷**：相对无约束静态 2-bit 有 −0.0078 余弦代价（换取 0-ULP 4-bit 可恢复性）。
2. **per-row FP16 质心不划算**：仅 +0.0013 余弦却破坏原生 FP4 Tensor Core（6× MMA 损失）。
3. **纯 GDDR7 高带宽下 high 档有开销**：三流加载 + SWAR 相对单流 flat 有 1.09×–1.54× 开销；若 100% 纯 VRAM 流量都用 high 且无 fast/balanced/自投机需求，flat 更优。
4. **混合批 `max` 保守升级**：high 请求与 fast 请求同批时会保守地提升共享步的精度；按精度分桶批处理是未来工作。
5. **单流 C=1 冷解码启动开销**：未融合的 Path 2c 冷流启动/同步开销（~8–11 ms/step）加投机接受敏感度，使 fast 无法复现 64K prefill（+81.0%）或 C=1 TTFT（2.07×）的收益；将冷解包融合进活跃 MoE 内核可干净消除此启动地板。

### 5.3 给推理 Infra 工程师的启发

1. **对齐即性能**：把位平面分解与硬件页/缓存行粒度（64 KiB OS 页、128 B 缓存行）严格对齐，是把"算法上的按需读取"转化为"物理上的零多余流量"的关键——这是 98–99.9% 线速效率的根本来源。
2. **寄存器级 SWAR 替代 LUT/SMEM**：在 Tensor Core 时代，解包必须留在寄存器内、无分支、可预测地编译为少量整数指令，才能把计算完全隐藏在内存带宽之后。
3. **单图多档 + `max` 归约**：避免为每档精度复制 CUDA Graph 与工作区，用运行时参数缓冲 + warp 级归约实现零重捕获的 per-request 精度切换，是服务系统低开销多精度的优雅范式。
4. **热层无损提升**：缓存提升路径必须无条件重组最高精度，防止有损模式污染热缓存——这是分层内存系统一致性的重要设计原则。
5. **诚实 Roofline 定位**：论文明确区分了"带宽受限区间（C2C/PCIe，SWAR 完全隐藏）"与"纯 VRAM 高带宽区间（SWAR 有可见开销）"，这种按带宽区间给出适用边界的做法，值得所有推理优化工作借鉴。

**总结**：MXFP4-BP211 的核心贡献不在于发明新的量化算法，而在于**把原生浮点 MXFP4 的比特层级与 Blackwell 硬件的内存/计算原语精确对齐**——用 64 KiB/128 B 互斥位平面消除多余流量、用 5 条 SWAR 指令消除解包开销、用单图切换消除运行时开销，最终在 31× 带宽跨度上把"少读比特"直接转化为端到端加速，同时保留 0-ULP 无损 4-bit 恢复能力。这是一篇硬件-算法协同设计的扎实范本。

---

### 精读 4：共享缓存，重写状态：混合线性注意力 LLM 的早退预填充
- **英文原标题**: Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid Linear-Attention LLMs
- **来源 / 类型**: arXiv (paper) | **细分方向**: KV Cache 与长上下文优化
- **综合评分**: 7.42 (AI 价值分: 8.8 / 热度分: 3.5)
- **原文链接**: https://arxiv.org/abs/2612.50393

# 深度阅读报告：Share the Cache, Rewrite the State — 混合线性注意力 LLM 的早退预填充

> **论文**：*Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid Linear-Attention LLMs*（arXiv:2612.50393）
> **作者**：Yunjia Xi, Di Yin, Qiang Lin
> **关键词**：Hybrid Linear-Attention、Early-Exit Prefill、KV Cache Sharing、State Rewriting、SGLang、长上下文推理

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：在全注意力层，KV 缓存可以"共享"（因为双线性读出允许把跨层线性差异吸收进 query/output 投影）；但在线性注意力层，循环状态必须"重写"（因为带衰减的状态是有损压缩，被丢弃的信息在读出端无法恢复）。HyBridge 正是利用这一读写不对称性，在混合线性注意力骨干网络上实现了**精确的早退预填充**：网络下半部分处理全部 prompt token，上半部分只做线性状态写入 + 最后一个 token 的完整前向，从而把预填充 FLOPs 逼近砍半、KV 缓存砍半。

**核心问题**：混合线性注意力模型（Jamba / MiniMax-01 / Kimi Linear / Qwen3-Next 等）虽然大幅压缩了解码期 KV 显存，但**预填充阶段仍然让每个 prompt token 顺序穿过全部层**，长上下文预填充计算依然昂贵。已有的跨层缓存共享早退方案（YOCO、SwiftKV、HySparse2、DeepSeek-V4.1-Flash）都只针对全注意力或混合稀疏注意力，无法直接迁移。

**核心创新**：
1. **两条规则**：分割点 $s$ 之上，全注意力层共享层 $m$ 的 KV 缓存（Share the Cache）；线性注意力层从分割点隐状态 $H_s$ 独立重写各自的循环状态（Rewrite the State）。
2. **移除上半部分 query 侧短卷积**，消除跨位置依赖，使单 token 早退在数学上成立。
3. **SGLang 三阶段预填充引擎**：跨层批量状态写入 + CUDA Graph + 小算子融合，兼容 prefix caching / chunked prefill。

**硬核收益**：
- 9B 模型、1M 上下文：单请求预填充加速 **1.95×**（理论 FLOPs 上界 1.99×）；
- 等 KV 显存预算下在线服务吞吐 **0.51 → 0.94 req/s（1.83×）**；1.0 req/s 到达率下中位 TTFT 从 **17.9 s 降至 1.4 s**；
- 1B–9B 四个规模上，等算力对比基线语言建模 loss 一致更低，等效节省 **6–8% 预训练算力**；可扩展到 32B；
- KV 缓存减半（2B 因层布局特殊减 60%），解码 FLOPs 不变，512K–1M 时单步解码还快 5–14%。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 长 prompt + 短 completion 负载下，Prefill 成为主瓶颈

Agentic tool use、RAG、长文档 QA 等现代 LLM 应用呈现"**长 prompt、短 completion**"特征。此时 TTFT 延迟与服务吞吐主要由预填充阶段决定。混合线性注意力架构（3 层 KDA + 1 层 NoPE MLA 的重复模式）虽然把解码期 KV 显存和带宽压到极低，但预填充仍要逐 token 逐层前向，长上下文下计算量随 $T$ 增长（下半部分全注意力是 $O(T^2)$），成为新的物理瓶颈。

### 2.2 为什么已有的跨层缓存共享方案迁移不过来？

早退预填充的本质是：**解码只需要每层的缓存（KV cache / 最终线性状态 $S_T$）和最后一个 prompt token 的输出分布**；中间 token 的中间层读出只用于构造更深层的输入。只要上层缓存不再依赖中间 token 的深层隐状态，上层在预填充时就只需处理最后一个 token。

已有方案及其在混合线性注意力上的"自然扩展"都牺牲了关键性质（论文 Table 1）：

| 方案 | 混合线性扩展 | 早退 | 精确 | KV 节省 | 续训 loss Δ |
|---|---|---|---|---|---|
| HySparse2 | 桥接 KV + 重写状态 | ✗ | ✓ | ✗ | −0.0098 |
| DeepSeek-V4.1-Flash | 桥接 KV + 有界重放 | ✓ | ✗ | ✗ | +0.0122 |
| CLA / YOCO | 共享 KV + 共享状态 | ✓ | ✓ | ✓ | +0.0061 |
| **HyBridge** | **共享 KV + 重写状态** | **✓** | **✓** | **✓** | **−0.0140** |

- **HySparse2 扩展**：保留了上层线性层的 query 侧因果短卷积，使最后一个 token 的 query 依赖前 $K-1$ 个 token 的上层输出，**阻断单 token 早退**。
- **DeepSeek-V4.1-Flash 扩展**：有界重放只重算尾部 128 token，丢弃窗口外的线性状态贡献，**引入近似误差**，续训 loss 变差。
- **CLA / YOCO 扩展**：共享线性状态，**语言建模质量明显受损**（+0.0061）。

### 2.3 根本原因：读写机制的不对称

论文把两类层都分解为"**写阶段**（token 输入 → 持久缓存）"和"**读阶段**（查询缓存 → 层输出）"：

- **全注意力**（MHA/GQA/MLA 统一形式）：缓存条目 $c_j^{(l)} = W_C^{(l)} x_j$，$k_j = U_K c_j$，$v_j = U_V c_j$，输出是 query 与缓存条目的**双线性读出**：
  $$o_t^{(l)} = W_O^{(l)} \sum_{j\le t} \mathrm{softmax}_j\!\left(\frac{q_t^{(l)\top} k_j^{(l)}}{\sqrt{d_k}}\right) v_j^{(l)}$$
- **线性注意力**（以 Gated DeltaNet / KDA 的门控 delta 规则为代表）：前缀被压缩为定长矩阵状态 $S_t^{(l)} \in \mathbb{R}^{d_k \times d_v}$：
  $$S_t^{(l)} = (I - \beta_t k_t k_t^\top)\,\mathrm{Diag}(\alpha_t)\,S_{t-1}^{(l)} + \beta_t k_t v_t^\top,\qquad o_t^{(l)} = W_O^{(l)} S_t^{(l)\top} q_t$$

**直觉**：全注意力的读出是双线性的，缓存侧的线性差异可以无损"搬移"到 query/output 投影上；而线性注意力的状态是**写时决定的有损压缩**，衰减丢弃的信息在读出端无法恢复。这就是"共享缓存 vs 重写状态"两条规则的理论根基（详见第 3.2 节）。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 一个分割点，两条规则

设总层数 $L$，分割点 $s = L/2$（默认），$m = \max\{l \in \mathcal{A} : l < s\}$ 为分割点前最后一个全注意力层。对 $l \ge s$ 的所有上层，**只改缓存的"写"方式**，每层仍用自己的残差流 $H_l$ 计算 query、残差、FFN/MoE。

**规则一：Share the Cache（全注意力层）**
上层全注意力层 $l \in \mathcal{A}, l \ge s$ 省略自己的 K/V 投影，直接读层 $m$ 的 KV 缓存，保留自己的 query 和 output 投影：
$$o_t^{(l)} = W_O^{(l)} \sum_{j\le t} \mathrm{softmax}_j\!\left(\frac{q_t^{(l)\top} k_j^{(m)}}{\sqrt{d_k}}\right) v_j^{(m)},\qquad q_t^{(l)} = W_Q^{(l)} x_t^{(l)}$$

**规则二：Rewrite the State（线性注意力层）**
上层线性注意力层 $l \in \mathcal{R}, l \ge s$ 把写输入从 $H_l$ 换成分割点表示 $H_s$：用自己的归一化、写投影和 $K$-tap 因果短卷积 $\phi_l$ 作用于 $x_{t-K+1:t}^{(s)}$ 产生写参数 $\omega_t^{(l)}$，递归自己的状态 $S_t^{(l)}$，但**读**仍用自己的残差输入 $x_t^{(l)}$：
$$\omega_t^{(l)} = (k_t^{(l)}, v_t^{(l)}, \alpha_t^{(l)}, \beta_t^{(l)}) = \phi_l\!\left(\mathrm{Norm}_l(x_{t-K+1:t}^{(s)})\right),\quad S_t^{(l)} = U(S_{t-1}^{(l)}; \omega_t^{(l)})$$
$$o_t^{(l)} = W_O^{(l)} S_t^{(l)\top} q_t^{(l)},\qquad q_t^{(l)} = W_Q^{(l)} x_t^{(l)}$$
其中 $\mathrm{Norm}_l$ 是逐层 RMSNorm，用于把 $H_s$ 校准到层 $l$ 写投影期望的尺度。

**关键细节：移除上半部分 query 侧短卷积**
现代线性注意力层在 Q/K/V 投影后都有因果短卷积（典型 $K=4$）：
$$q_t^{(l)} = \mathrm{SiLU}\!\left(\sum_{i=0}^{K-1} w_i^{(l)} \odot W_Q^{(l)} x_{t-i}^{(l)}\right)$$
- **K/V 侧短卷积不影响早退**：它们作用于 $\mathrm{Norm}_l(H_s)$ 的投影，而 $H_s$ 的所有位置已由下半部分算完。
- **Q 侧短卷积会破坏早退**：它把最后一个 token 的 query 耦合到前 $K-1$ 个 token 的上层输入，跨深度拉宽依赖窗口。因此 HyBridge 只在上半部分线性层移除 Q 侧短卷积，令 $q_t^{(l)} = W_Q^{(l)} x_t^{(l)}$，保留全部 K/V 短卷积和下半部分完整架构。消融（Table 9）确认这不降质，反而略改善 loss。

**结果**：对 $l \ge s$，层 $l$ 的缓存（包括最终线性状态 $S_T^{(l)}$ 和 K/V 短卷积状态）**完全只依赖下半部分表示**：
$$(K^{(m)}, V^{(m)}) = F_m(H_m),\qquad S_T^{(l)} = G_l(H_s)\ \text{for } l \in \mathcal{R}, l \ge s$$
对 $s$ 之上的中间 token 隐状态零依赖。

**训练方式**：端到端从头预训练，每层仍执行完整前向，**不施加 stop-gradient**。上层全注意力层的梯度回流到层 $m$ 的 KV 缓存，上层线性层的写梯度直接回流到 $H_s$。两条梯度路径对质量都必不可少（4.5 节）。相对 Vanilla，HyBridge 去掉上半部分全注意力 KV 投影、每重写线性层只加一个 RMSNorm，训练 FLOPs 略减（0.6–0.9%），参数略减（~0.13%）。网络自然形成"下半部分集中长程记忆、上半部分预填充趋近纯缓存构造"的分工。

### 3.2 为什么共享全注意力缓存、却重写线性状态？（理论证明）

**命题 1（全注意力可吸收）**：若目标层 $l$ 需要的 K/V 是层 $m$ 缓存条目的线性变换 $k_j^{(l)} = M k_j^{(m)}$、$v_j^{(l)} = N v_j^{(m)}$，则令 $W_Q' = M^\top W_Q^{(l)}$、$W_O' = W_O^{(l)} N$，层 $l$ 从层 $m$ 缓存读出的结果与读自己的缓存**完全相同**。由恒等式 $q^\top M k = (M^\top q)^\top k$，缓存侧的线性差异无损转移到 query/output 投影。共享代价只取决于层 $l$ 的 K/V 中落在层 $m$ 缓存线性张成之外的分量；联合训练下层 $m$ 的 KV 缓存聚合所有上层读梯度，被塑造成适合下游读侧投影的共享表示。

**RoPE 约束**（附录 H.1）：在 RoPE 下，可吸收的线性映射被限制为"逐频率缩放旋转"（与所有 $R_j$ 交换的矩阵形如 $aI + bJ$）。但混合线性注意力中线性层已编码位置结构，全注意力层常用 NoPE（如 Kimi Linear / Kimi K3），完全规避此限制。

**命题 2（线性状态不可吸收）**：一旦引入衰减，即使两层写相同的 $k_t, v_t$，只要衰减率不同，就存在两条输入序列产生相同的 $S_T^{(m)}$ 却不同的 $S_T^{(l)}$。证明构造：固定第一条序列，只扰动位置 $t$ 和 $t'$ 的 value（$v_t \mapsto v_t + \delta$，$v_{t'} \mapsto v_{t'} - \frac{w_t^{(m)}}{w_{t'}^{(m)}}\delta$），源状态变化恰好抵消为零，而目标状态第 $i$ 行偏移
$$\Delta S_{T,i}^{(l)} = \left(w_t^{(l)} - w_{t'}^{(l)}\frac{w_t^{(m)}}{w_{t'}^{(m)}}\right)(N\delta)^\top = c\,(N\delta)^\top \ne 0$$
其中 $c = (w_t^{(l)} w_{t'}^{(m)} - w_{t'}^{(l)} w_t^{(m)})/w_{t'}^{(m)}$。在常数衰减下，该差非零当且仅当 $\gamma_i^{(l)} \ne \gamma_i^{(m)}$。由于两条序列共享相同的最终 token 输入，任何只看 $(S_T^{(m)}, x_T)$ 的读者必须输出相同结果，而层 $l$ 原生读出却不同——**不存在任何（线性或非线性）读出映射能恢复 $S_T^{(l)}$**。这是信息论瓶颈：定长状态在写时决定如何加权历史，不同层需要不同遗忘时间尺度，直接共享迫使所有层共用一种压缩；从 $H_s$ 重写则完整保留层特定的遗忘动态。Gated DeltaNet / KDA 的 delta 擦除和输入相关衰减进一步放大层间差异。

### 3.3 推理实现：SGLang 三阶段预填充引擎

把计算节省转化为墙钟延迟需解决三个系统挑战：现有引擎假设每层处理所有 token 且独占缓存；跳过上半部分后剩余算子小而串行，CPU launch 开销成瓶颈；必须兼容 prefix caching、chunked prefill、CUDA graphs。

**三阶段预填充**：
- **Stage 1**：与 Vanilla 相同，前 $s$ 层处理全部 $T$ 个 prompt token，填充下半部分缓存，产出 $H_s$。
- **Stage 2**：构造上半部分缓存而不计算中间层输出。共享的全注意力层无需写入、直接跳过；重写的线性层从 $H_s$ 算写参数并直接递归到最终状态 $S_T^{(l)}$。
- **Stage 3**：只把每个请求的最后一个 token 送过上半部分，计算上等价于单步解码。线性层从已更新的最终状态读出，全注意力层用 absorbed MLA decoding 对层 $m$ 的完整 KV 缓存调用解码 kernel。

上半部分预填充成本从"$T$ token × $(L-s)$ 层"降为"线性层状态写入 + 单 token × $(L-s)$ 层"。$s=L/2$ 时总预填充 FLOPs 逼近 Vanilla 一半，理论加速上界逼近 **2×**。

**缓存管理**：KV 缓存池只为非共享全注意力层分配存储，每 token KV 显存减 50%，解码 FLOPs 不变。prefix-cache 命中时上层线性层直接从缓存最终状态恢复递归；chunked prefill 对每个 chunk 顺序执行三阶段流水线。

**批量跨层状态写入（Stage 2 的核心优化）**：Vanilla 上层有严格顺序深度依赖，而 HyBridge 所有重写线性层只依赖同一个 $H_s$，解锁了跨层并行。做法：预分配沿 head 维布局的连续 buffer，每层写投影直接写入自己的列切片（无额外拼接拷贝）；把所有重写 head 视为一个更宽的层，把因果短卷积和分块状态递归融合进**一次批量 kernel 调用**。进一步把逐层写投影合并成一个大 GEMM 实测更慢，故放弃（附录 B）。由于 Stage 2 无需中间读出，递归 kernel 只写回最终状态，省去逐位置输出计算和访存。

**CUDA Graph 与小算子融合**：Stage 2 批量化后，短 prompt 延迟受限于 Stage 3 小算子的 CPU launch 开销。把整个早退预填充路径捕获进 prefill CUDA graph：Stage 3 行数随 batch 请求数动态变化，故把最终 token batch padding 到固定行数，在 graph 外更新固定设备内存中的序列索引，在 graph 内做最终 token gather/scatter，使单个捕获 graph 服务任意序列长度和 batch 组合。进一步融合 Stage 3 相邻小算子：线性层状态读出、对 $H_s$ 的共享源 multi-RMSNorm、MoE 路由。

**数值等价性**：早退预填充与完整前向数学严格等价，实测数值差异与 bf16 浮点舍入噪声一致（附录 D）。需要非最终位置输出的请求（如 prompt log-probabilities）自动回退完整前向。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

### 4.1 实验设置

- **骨干**：4 层重复混合 MoE 模式 = 3 层 KDA + 1 层 NoPE MLA（带 output gating），各配 MoE FFN。MLA 采用 Kimi Linear 的 NoPE + query/KV 低秩压缩；KDA 用 $K=4$ 因果短卷积、全秩通道衰减门、output gate。MoE 每块 128 路由专家（每 token 激活 8，sigmoid 路由）+ 1 共享 SwiGLU 专家。输入输出 embedding 不共享。
- **规模**：1B（16 层，1.24B 总参 / 0.12B 激活）、2B（20 层）、4B（24 层）、9B（32 层，8.89B / 0.95B），另扩展到 32B。分割点默认 $s=L/2$；2B 因 $s=10$ 前最后 MLA 是层 7，5 个 MLA 中 3 个共享，KV 减 60%。
- **训练**：从头训练，相同数据混合/顺序/优化器（Muon，5% 线性 warmup）。主缩放实验 TPP=200；消融用 1B、TPP≈440（90B token）。
- **指标**：500 步滑窗训练 loss、4000 个 4096-token 窗口的 held-out loss、WikiText PPL；报告相对 Vanilla 的配对差 $\Delta$（负值有利）。

### 4.2 推理速度（9B，单 GPU，SGLang，prefill CUDA graph + 16K chunked prefill）

**单请求预填充**（加速比随上下文增长逼近理论 FLOPs 上界）：
- 9B：16K **1.67×** → 256K **1.93×** → 1M **1.95×**（理论上界 1.78× / 1.95× / 1.99×）；
- 1B：16K 1.46× → 1M 1.91×。
- 单调增长原因：剩余的上半部分写投影、线性递归、单 token 前向只随长度线性增长，相对下半部分二次注意力在长上下文下占比缩小。
- 单步解码：256K 内与 Vanilla 持平，512K–1M 因 KV 读带宽减半反而快 **5–14%**。

**在线服务（等 KV 显存预算，64K 输入 + 256 token 输出，Poisson 到达）**：
- 饱和吞吐 **0.51 → 0.94 req/s（1.83×）**——KV 并发翻倍与预填充加速叠加；
- 1.0 req/s 到达率下中位 TTFT **17.9 s → 1.4 s**（Vanilla 饱和而 HyBridge 仍在容量内的区间收益最显著）；
- 64 请求 64K 突发负载与饱和预填充基准下同样一致改善（附录 C）。

### 4.3 整体质量与缩放

- **等算力效率**：拟合 Vanilla 幂律 $L(t) = E + A t^{-k}$ 并反演，求 Vanilla 匹配 HyBridge 同 loss 所需步数比 $t'/t$。1B–9B 四个规模上计算效率稳定在 **1.065×–1.083×**，等效节省 **6–8% 预训练算力**，且 log-log loss 曲线近乎平行，无大尺度退化。
- **下游与长上下文**：9B 上 10 个通用基准 + 长上下文评测匹配或超过等算力基线；32B 上 loss 与下游增益一致。

### 4.4 消融实验（1B，TPP≈440）

- **状态共享 vs 状态重写**：联合从头训练下，状态共享相对 Vanilla loss 明显变差；状态重写下，共享全注意力 KV 不仅 KV 减半，还**略优于**从 $H_s$ 逐层桥接 KV——直接验证命题 1 与命题 2。
- **移除上层 Q 侧短卷积**：不降质，反而略改善语言建模 loss（Table 9）。
- **梯度路径**（4.5 节）：上层全注意力读梯度回流层 $m$ KV、上层线性写梯度回流 $H_s$，两条路径对质量都必不可少。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **长 prompt + 短 completion 的在线服务**：agentic 工具调用、RAG、长文档 QA、代码库级上下文——TTFT 与吞吐由预填充主导，正是 HyBridge 收益最大的区间。
- **混合线性注意力骨干的新模型预训练**：HyBridge 是**端到端预训练架构**而非推理期近似，需从头训练（或至少联合续训）才能获得质量保证；适合新模型设计阶段直接采用。
- **KV 显存受限的部署**：KV 减半直接翻倍并发 token 容量，等显存预算下吞吐收益叠加。

### 5.2 潜在代价与局限性

- **训练前提**：必须从头联合训练，不能直接套用到已训练好的混合线性模型（否则上层线性状态从 $H_s$ 重写会失配）。论文的续训对比（Table 1）显示不同扩展的续训 loss 差异，但主结果均为从头训练。
- **架构改动**：上层线性层需移除 Q 侧短卷积（改变层结构）；每重写线性层加一个 RMSNorm；上层全注意力层放弃独立 K/V 投影（依赖层 $m$ 缓存表达力，联合训练缓解但仍是约束）。
- **功能回退**：需要非最终 prompt 位置输出的请求（prompt log-probabilities 等）必须回退完整前向，失去加速。
- **系统复杂度**：三阶段流水线、跨层批量状态写入的连续 buffer 布局、CUDA graph 内 gather/scatter 与固定行 padding、小算子融合——工程实现门槛不低；且合并写投影为大 GEMM 反而更慢，说明优化需逐项实测。
- **加速上界**：理论 2× 受限于下半部分仍需完整计算（含二次注意力）；分割点 $s$ 的选择是质量-速度权衡（默认 $L/2$，未系统探索最优 $s$）。
- **数值**：bf16 下切换 kernel 路径带来舍入级差异，对严格 bit-exact 场景需注意。

### 5.3 给推理 Infra 工程师的启发

1. **先分清"可共享"与"必须重写"的缓存语义**：双线性读出（全注意力）允许读侧重参数化吸收跨层差异；有损压缩状态（线性注意力/SSM）必须在写侧用层特定投影重建。这一判据可直接指导任何跨层缓存复用设计。
2. **早退的本质是切断"上层缓存对中间 token 深层隐状态"的依赖**：检查所有跨位置算子（如 Q 侧短卷积）是否引入深度方向的依赖窗口——这是能否单 token 早退的开关。
3. **结构解锁并行**：当所有上层写只依赖同一个 $H_s$ 时，原本串行的深度依赖变成可批量并行的宽算子——把逐层递归融合成一次批量 kernel、连续 buffer 按 head 切片布局，是榨干 Stage 2 的关键。
4. **小算子场景必须上 CUDA Graph + 融合**：早退后剩余算子小且串行，CPU launch 开销会吃掉计算收益；固定行 padding + graph 内 gather/scatter 是兼容动态 batch 的实用技巧。
5. **训练-推理协同设计**：HyBridge 的收益来自"训练时就按早退结构塑造表示"（梯度回流共享缓存与 $H_s$），而非推理期打补丁——这提示推理 Infra 的优化应尽早反馈到模型架构与预训练阶段。
6. **等显存预算评估吞吐**：KV 减半带来的并发翻倍与预填充加速是乘性叠加，benchmark 应在等 KV 预算下对比，才能反映真实服务收益（0.51→0.94 req/s 的 1.83× 正是如此测得）。

---

**总结**：HyBridge 用一条清晰的理论判据（全注意力缓存可共享、线性状态须重写）打通了混合线性注意力模型的早退预填充，配合 SGLang 三阶段引擎把理论 2× FLOPs 节省兑现为 1.95× 预填充加速与 1.83× 服务吞吐，同时在 1B–32B 上保持甚至改善语言建模质量。它是"架构-系统协同设计"在长上下文推理 Infra 中的一个范本：先想清楚缓存读写的数学结构，再让系统实现顺着结构并行化。

---

## 三、48 小时全量相关内容清单与简介 (73 篇)

#### 1. [[ggml-org/llama.cpp Release] v1.3.0](https://github.com/ggml-org/llama.cpp/releases/tag/v1.3.0) （llama.cpp v1.3.0：新增 MoE 磁盘缓存、稀疏 KV 卸载与持久化提示缓存）
- **来源**: GitHub llama.cpp | **方向**: 推理系统综合架构 | **评分**: 8.18
- **内容介绍**: llama.cpp v1.3.0 是一次重要的推理系统更新，引入了多项关键特性：扩展 MoE 缓存并增加磁盘后端主机层，支持预热与自动适配；新增 BF16 激活、稀疏 KV 卸载以及持久化服务器提示缓存；推出服务化 `llama serve`，支持共享前缀与抢占调度；还加入了专用 BPE 预分词正则引擎以提升 Unicode 支持并减少与 HF 的差异。这些改进显著增强了 llama.cpp 在长上下文、MoE 模型和服务化部署场景下的内存管理与调度能力。

#### 2. [[Dao-AILab/flash-attention Release] fa4-v4.0.0.beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46) （FlashAttention fa4-v4.0.0.beta46 发布）
- **来源**: GitHub flash-attention | **方向**: 高性能算子与图编译 | **评分**: 7.81
- **内容介绍**: FlashAttention 4 的 CuTe 实现更新：在 SM90 本地前向中跳过冗余 V 描述符更新；为 SM120/SM121 新增 head_dim=512 前向及 (128,512) GQA MLA 解码支持；启用 QuACK 混合 const_expr 重写；将自动 SplitKV 部分输出暂存上限设为 2GiB。这些改动直接优化长头维度与 MLA 解码路径的算子效率与显存占用。

#### 3. [MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs](https://arxiv.org/abs/2612.50342) （MXFP4-BP211：面向统一内存 Blackwell MoE 的零开销渐进位平面分解与按请求精度缩放）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 7.57
- **内容介绍**: 针对统一内存工作站集群上万亿参数 MoE 模型（如 Kimi-K3.1-Pro，2.78T 总参/104B 激活，1.35 TiB 原生 MXFP4 专家）的带宽-精度矛盾，论文提出 MXFP4-BP211：一种渐进位平面布局与寄存器级解包原语，支持按请求 2/3/4 比特精度，且不增加额外 RAM、磁盘、CUDA 图，仅需 0.52 MiB HBM 存放每模式缩放。它将原生 OCP E2M1 nibble 转置为三个 64 KiB 页与 128 B 缓存行不相交的平面，通过 5 条 SWAR 操作直接解包到 Blackwell FP4 Tensor Core，并支持 warp 级混合批次最大安全与 0-ULP 4 比特 HBM 提升。在真实硬件上，快速模式（2.04 bpw）在 GB300 NVLink-C2C 上达到 1.94 倍加速（98.0% 带宽上限），在 RTX PRO 6000 PCIe Gen5 上达到 1.979 倍（99.9% 上限）。

#### 4. [Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2612.50393) （共享缓存，重写状态：混合线性注意力 LLM 的早退预填充）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.42
- **内容介绍**: 针对混合线性注意力模型长上下文 prefill 仍需所有 token 经过全部层的问题，论文提出 HyBridge：在全注意力层共享 KV 缓存，而线性注意力层独立重写其循环状态，从而允许 prefill 在中间层提前退出并将 KV 缓存减半。作者指出线性注意力状态是有损压缩，直接跨层共享会损害质量，因此采用差异化策略。在 SGLang 中实现的早退 prefill 引擎在 1M 上下文下实现 1.95 倍 prefill 加速和 1.83 倍在线服务吞吐提升；在 1B 到 9B 四个规模上语言建模损失低于等计算基线，并扩展到 32B 模型仍保持增益。

#### 5. [InvariKV: A Fast, Bit-Reproducible Inference System for Long Reasoning Chains](https://arxiv.org/abs/2612.48839) （InvariKV：面向长推理链的快速位级可复现推理系统）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.42
- **内容介绍**: 针对长推理链中负载波动导致输出不可复现（vLLM 中 4B 模型 AIME 分数在 38-47 间漂移）且现有可复现模式慢 8-10 倍的问题，InvariKV 以可复现为设计约束，协同设计 4-bit 驱逐缓存、多位置内核与调度不变性：缓存状态仅依赖已提交 token，证明投机解码精确性并给出五条充分规则（缓存相关三条仅损失 3% 吞吐）。在六模型 64k 上下文下跨负载、步长与抢占位级一致，4B 模型比 FP8 缓存引擎快 1.59-1.68 倍，内存压力下甚至超过 vLLM 最快非可复现模式 1.08-1.32 倍。

#### 6. [Faster Muse Spark Open decoding on AMD MI350X with TLX kernels](https://pytorch.org/blog/faster-muse-spark-open-decoding-on-amd-mi350x-with-tlx-kernels/) （基于 TLX 内核在 AMD MI350X 上加速 Muse Spark Open 解码）
- **来源**: PyTorch Official Blog | **方向**: 高性能算子与图编译 | **评分**: 7.39
- **内容介绍**: 该博客介绍了 Meta 与 AMD 合作开发的 TLX 内核，用于优化 Muse Spark Open（MXFP4 量化）在 8 卡 AMD MI350X（TP8/EP8）上的解码性能。相比原生 SGLang 1.0.0，TLX 内核在 batch size 1 到 64 范围内将每输出 token 时间（TPOT）降低了 19% 至 61%。工作聚焦于低比特量化模型在 AMD 新硬件上的算子级优化，通过定制内核充分挖掘 MI350X 的算力与带宽，为 AMD 平台上的大模型推理部署提供了显著的延迟收益。

#### 7. [Fenjue & Sharinga: Dual-Loop Verifiable Recursive Self-Improvement for Extreme Single-Stream and Multi-Concurrency LLM Serving](https://arxiv.org/abs/2612.50314) （Fenjue & Sharinga：面向极端单流与多并发 LLM 服务的双环可验证递归自改进）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 7.35
- **内容介绍**: 在原生 SGLang 上为 DeepSeek-V4.1-Flash 稀疏 MoE 构建零侵入统一引擎，融合硬件 PDL 中继、五分支 Device Burst Graph、冻结主干双轮循环草稿、精确鸽巢 BlockAmax-Skip 剪枝（稀疏索引 KV 读取减少 87%）及固定功耗下的批门控能效优先调度。通过离线 X-Ray 诊断与常驻虚拟内存熔炉（约 16ms 标志重置、亚分钟位精确筛选）实现自动化递归自改进，1500+ GPU 候选将六类模型 BS=1 启动压缩至 1.5-3 天。

#### 8. [AgentSession: A Session Protocol for Low-Overhead LLM Agent Serving](https://arxiv.org/abs/2612.48137) （AgentSession：面向低开销 LLM 智能体服务的会话协议）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 7.35
- **内容介绍**: 针对智能体长轨迹每轮仅追加数百 token、但服务边界将每轮视为独立请求导致重复传输、重渲染与重分词的问题，提出 AgentSession 会话协议，将对话提升为一等服务对象并复用现有前缀缓存原语。协议定义规范消息增量（含工具调用 JSON）、ContextLease 生命周期、引擎原生后缀拼接、严格 token 回显校验与确定性重同步，以及基于规范系统定义的 harness 适配器。在单张 A100 80GB 上运行 Qwen4-35B-A3B BF16，客户端线上传输减少 72.2 倍（121.7KB 至 1.69KB），引擎请求体减少 34.1 倍，中位 TTFT 降低 35.1%（390.0 至 253.2ms）；BFCL v4 前 20 个多轮任务协议传输减少 35.5 倍且 252/252 增量请求状态正常、零错误零重同步；共享前缀集群批量墙钟时间降低 1.70–2.52 倍，整轮 TTFT 降低 3.51–5.55 倍。

#### 9. [Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding](https://arxiv.org/abs/2612.47059) （Bifocal：面向长上下文投机解码的解耦近私有与远共享 KV 草稿）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.27
- **内容介绍**: 解决长上下文投机解码中草稿模型内存与上下文权衡：Bifocal 保留 O(1) 私有环形缓存处理近邻 token，并直接读取目标 KV 缓存中的远距离信息，以目标层作为无参数选择器。针对 MLA 目标共享压缩布局；针对 GQA 提出 Bifocal-Anchor，通过学习局部残差对齐近远子空间。128K 下私有草稿 KV 减少超 99.6% 且无需主机卸载，在 LongCat-Flash-Lite 五个长上下文基准上取得最高接受率。

#### 10. [Tangra: Adaptive Bidirectional Activation Compression for Attention-FFN Disaggregated MoE Serving](https://arxiv.org/abs/2612.50965) （Tangra：面向 Attention-FFN 分离式 MoE 服务的自适应双向激活压缩）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 7.2
- **内容介绍**: 针对 Attention-FFN 分离（AFD）架构下 MoE 模型激活在 GPU 池间往返传输的瓶颈，Tangra 提出自适应双向激活压缩系统。它包含双向边界编解码器 Riptide 和在线分步速率控制器：Riptide 独立配置前向与返回路径的精度，将编解码融合进残差加与 RMSNorm 内核，并通过 Hadamard 旋转（逆变换折叠进 FFN 权重）实现零开销的逐步骤精度切换；速率控制器按步骤桶分析延迟，在质量预算内选择最小延迟的精度对。实验表明，固定精度 Riptide 即可降低中位每输出 token 时间，而自适应方案进一步利用前向/返回方向对量化误差的非对称容忍度及负载波动（边界负载变化达 32 倍）来优化延迟。

#### 11. [Beyond the Kernel: An Empirical Study of Sliding-Window Attention Defects in LLM Inference Engines](https://arxiv.org/abs/2612.49167) （超越内核：LLM 推理引擎中滑动窗口注意力缺陷的实证研究）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 7.2
- **内容介绍**: 首次系统实证研究滑动窗口注意力与 attention sink 在主流推理引擎中的缺陷。从 vLLM、SGLang、FlashInfer、TensorRT-LLM 等七个栈的 3171 个 issue/PR 中识别出 636 个已验证缺陷，仅 9% 位于注意力内核，45% 在 KV Cache 管理、27% 在后端胶水代码；39% 为静默错误（窗口约定错误静默率 77%、sink 错误 74%）。根源在于同一配置值在不同库中含义为 W 或 W-1 个 key，需手工转换，并用差分测试在 SGLang 中确认一例。

#### 12. [MambaMolt: Low-Rank Recurrent State Truncation with Iterative SVD Update for Memory-Efficient Hybrid Mamba Inference](https://arxiv.org/abs/2612.48579) （MambaMolt：面向内存高效混合 Mamba 推理的低秩循环状态截断与迭代 SVD 更新）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.2
- **内容介绍**: 针对混合 Mamba 模型大批量服务中循环状态占用 GPU 显存的问题，利用标量衰减与秩一写入，通过增量 SVD 更新低秩因子而无需稠密重建。提出读出加权截断（RWT）与头级秩校准（HRC），结合数值稳定化、混合精度因子存储与读出优先内核融合。在平均秩 4/8 下仅需 1.3-2.0 有效比特/状态元素，64K 检索与推理精度损失极小，Nemotron Nano 9B 解码加速 1.62x，120B 峰值吞吐 2.59x。

#### 13. [CacheUp: Incremental Cache Transfer When Hybrid Language Models Take Turns](https://arxiv.org/abs/2612.48623) （CacheUp：混合语言模型轮流对话时的增量缓存迁移）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.2
- **内容介绍**: 针对混合模型轮流对话时返回模型需重处理遗漏轮次、导致首 token 延迟的问题，提出 CacheUp：让返回模型直接从伙伴模型的激活更新自身缓存，无需对遗漏轮次做完整前向。在 Gated DeltaNet 层，通过对翻译后的输入运行自身递归来推进状态；在全注意力层，发现常用线性映射会缩小 key 范数并偏移注意力，因此按头恢复 key 范数并在长重复段内锐化注意力。在三个 Qwen3.5 模型对与三类任务上，平均仅落后增量预填充 1.44 分，优于所有缓存迁移基线；大模型接管小模型时，32K 历史、4K/16K 遗漏 token 下首 token 时间加速 5.13–11.80 倍。

#### 14. [GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs](https://arxiv.org/abs/2612.48743) （GGUFlash：量化 GGUF 模型的无损投机解码推理引擎）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.13
- **内容介绍**: 针对量化 GGUF 模型单流解码受权重读取带宽限制、而投机解码在多行验证时会改变浮点归约并破坏原地循环状态导致输出漂移的问题，GGUFlash 提出开源 CUDA 引擎：加载时 INT8 Tensor Core 权重重排、行不变归约、位置键控采样，以及面向稠密、Gated DeltaNet 混合与 MoE 架构的 tape-and-fold 循环状态回滚。在 H100 上比 llama.cpp 快 2.96-6.21 倍，比其原生 DFlash(2) 快 1.29-1.88 倍，长提示 prefill 快 2.0-3.8 倍，且 100% token 一致。

#### 15. [WaveFit: Wave-Aware Split Selection for INT4 KV-Cache Decode Attention](https://arxiv.org/abs/2612.48034) （WaveFit：INT4 KV-Cache 解码注意力的波次感知切分选择）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 7.05
- **内容介绍**: 针对 INT4 KV Cache 解码注意力在混合长度大批量下线程块受限于单执行波次、短序列结束后 GPU 大量空闲的问题，WaveFit 采用更小线程块使 H200 上并发块数翻倍，并通过波次感知切分选择为长序列分配更多块，预测额外并行度何时超过额外波次与归约开销。在 94 个混合长度批次上相对 FOSCAR 中位内核加速 2.87 倍，有效 KV 带宽从 1.56 提升至 3.89 TB/s；消融显示切分选择贡献主要增益（1.10x→2.62x）。集成 vLLM 后长上下文满载时吞吐为 FOSCAR 的 1.65-1.85 倍。

#### 16. [Three Bits Are Enough: Training-Free Transform Coding of the Key-Value Cache](https://arxiv.org/abs/2612.49014) （三比特足矣：KV Cache 的免训练变换编码）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.05
- **内容介绍**: 针对长上下文推理中 KV Cache 主导内存且需跨存储层共享的问题，FaP 提出免训练变换编码器。考虑到注意力汇、分隔符与普通内容统计特性不同，FaP 为每层学习多个主成分基，并将每个 token 编码到误差最小的基中；键在兼容 RoPE 的坐标下编码并按查询对各方向的利用度加权；随后以拉格朗日规则为每个系数分配 0–8 比特，使给定比特预算下失真最小，并将全部元数据计入预算。在相同 prefill、校准数据与比特记账下与五种已发表方法对比，3 比特时 FaP 保持 73–83% 的 LongBench 答案与未压缩模型一致，优于最强变换编码基线 AATC 的 58–76%，在 2.7 比特与分块 prefill 下同样领先，并在 20 组对比中全部胜出。

#### 17. [DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval](https://arxiv.org/abs/2612.49871) （DLeap：通过条件上下文检索扩展并行投机解码）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.05
- **内容介绍**: DLeap 将块并行起草重构为候选召回与并行条件上下文检索，通过条件精炼层（CRL）在所有位置并行查询缓存上下文以重排候选池，并用角色对齐损失联合训练草稿模型。为应对高并发下的目标计算浪费，DLeap 结合轻量空候选探针进行校准动态验证，截断低接受率草稿后缀，在保持单遍并行速度的同时增强因果依赖。

#### 18. [Train Short, Draft Long: Extending the Prediction Horizon of Block Diffusion Drafters](https://arxiv.org/abs/2612.47706) （短训长草：扩展块扩散草稿模型的预测视野）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.05
- **内容介绍**: 针对并行块扩散草稿模型虽能单次前向提出整块 token，但受训练块大小限制的问题，提出免训练方法 DStretch 实现块大小外推。其核心是设计特殊注意力掩码：对原生查询隐藏扩展位置，对新增查询屏蔽后续位置。在 SPEED-Bench 上，将 DSpark 与 DFlash 草稿从 7 token 扩展至 14 token，平均接受长度较朴素双向扩展提升 9.59%–15.95%，且原生前缀接受长度几乎不变。为 Qwen3-4B 的 5-token DSpark 草稿增加两个位置后，达到 7-token 草稿平均接受长度的 99.23%，而每训练步矩阵 FLOPs 估计减少 20%。

#### 19. [Introducing the Cloud TPU Backend for vLLM-Omni: Image and Video Generation Dec 30, 2026 · 5 min read The Cloud TPU backend for vLLM-Omni serves FLUX, Qwen-Image, Wan, and LTX-2 on TPU v7x with Pallas attention, sequence and CFG parallelism, and opt-in compilation for FLUX, Qwen-...](https://blog.vllm.ai/blog/2026-12-30-vllm-omni-torchtpu) （vLLM-Omni 推出 Cloud TPU 后端：图像与视频生成）
- **来源**: vLLM Official Blog | **方向**: 异构硬件与端侧推理 | **评分**: 7.02
- **内容介绍**: vLLM-Omni 新增 Cloud TPU 后端，在 TPU v7x 上支持 FLUX、Qwen-Image、Wan、LTX-2 等图像/视频生成模型，采用 Pallas 注意力、序列并行与 CFG 并行，并对部分模型提供可选编译。将多模态生成推理扩展到 TPU 生态，但摘要未给出吞吐或延迟数据。

#### 20. [Cache Complete Cone Prefill for Local-Attention Decoders](https://arxiv.org/abs/2612.50232) （局部注意力解码器的缓存完整锥预填充）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.98
- **内容介绍**: 针对局部注意力解码器 prefill 中部分计算不影响下一 token 及后续生成的问题，论文提出 Cache Complete Cone Prefill（C3P）：从请求的 logits 和后续解码读取的缓存状态反向追踪依赖，仅执行由此形成的依赖锥。作者证明该方法在实数运算下精确复现结果，且在仅删除原始操作的调度中是最小的，并推导了每层需处理的 token 位置数的闭式表达式。在 A100 上，C3P 相比已使用末层切片的 FlashAttention-2 基线将 BF16 Mistral-7B prefill 延迟降低最多 10.6%，并在 vLLM 服务引擎内保持增益；该方法也适用于当前混合模型（包括 MoE），且增益随提示长度增长。

#### 21. [Timetable: Serving LLM Agents with Efficiency Contexts](https://arxiv.org/abs/2612.49771) （Timetable：面向 LLM Agent 的高效上下文服务系统）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.98
- **内容介绍**: 针对 LLM Agent 长会话中动作执行导致 KV Cache 闲置、前缀命中率与并发度难以兼顾的问题，Timetable 提出效率上下文（eCtx）抽象：利用生成动作的模型本身预测动作时长，将历史观测时长作为环境反馈追加到影子上下文中，实现无需修改 Agent 的暂停时长预估。系统结合 eCtx 与块粒度的延迟驱逐/保留决策及缓存感知调度，在本地与前沿模型上显著降低时长加权排序反转，提升缓存命中率与吞吐。

#### 22. [SLA-IF: Low-Precision Sparse-Linear Attention for Video Generation](https://arxiv.org/abs/2612.48284) （SLA-IF：面向视频生成的低精度稀疏线性注意力）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 6.98
- **内容介绍**: 针对低精度视频生成中稀疏注意力输入准备与中间结果重排抵消矩阵乘加速收益的问题，SLA-IF 面向原生支持 MXFP8 的现代 GPU，联合优化稀疏线性注意力与周边线性层以减少数据搬运。其稀疏核将两个 64 行查询切片分配给单个线程块，在 128 个查询间共享选中的键、值与量化元数据，同时保持独立行状态；通过打包 FP8 概率供下一次矩阵乘并跳过冗余重缩放，稀疏核延迟降低 19.34% 且输出逐位一致。在 Wan2.1-T2V-14B 单卡上，注意力算子每视频节省 3.312 秒（INT8 线性层）或 3.294 秒（MXFP8 线性层并融合输入准备）；三步采样生成 81 帧 720P 视频仅需 7.78 秒，较 TurboDiffusion INT8 基线 21.70 秒提速 2.79 倍，运动平滑度仅下降 0.036 分。

#### 23. [How Much Speedup Is Left for Speculative Decoding on MoE Models?](https://arxiv.org/abs/2612.47734) （MoE 模型上投机解码还剩多少加速空间？）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.98
- **内容介绍**: 该工作系统分析了 MoE 模型上投机解码的加速瓶颈：验证阶段需加载草稿 token 所选专家的并集，导致草稿越长验证成本越高。实验表明，理想情况下 MoE 仅达线性加速上限的 50%-60%，低于稠密模型的 70%-78%；真实草稿下验证 token 翻倍时 MoE 加速反而下降 10%，而稠密模型上升 7%。自适应缩短草稿在专家全卸载时可提升吞吐 45%。

#### 24. [CD-Spec: Lossless Cross-Block Self-Speculative Decoding for Continuous Diffusion Language Models](https://arxiv.org/abs/2612.49068) （CD-Spec：面向连续扩散语言模型的无损跨块自投机解码）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.98
- **内容介绍**: 针对连续扩散语言模型（CDLM）块式生成中必须等待当前块完成全部 T 步细化才能启动下一块的串行瓶颈，CD-Spec 提出一种免训练、算法无损的跨块自投机流水线。它利用块内中间预测序列往往早于第 T 步就与最终输出一致的特性，将中间预测作为临时前缀，在一次打包前向中同时推进当前块与后续多个块；当前缀确认时下游块直接保留已完成步数，前缀变化时通过 mid-flight 热切换重定向，并用有界 Vault 缓存分离轨迹以便前缀复现时恢复。为防宽块计算饱和，还基于实测 GPU 步延迟的边际成本门控限制投机深度。在四种模型六种配置上实现显著加速且保持生成质量。

#### 25. [Verified and Learned State Writing for Few-Step Flow-Map Language Models](https://arxiv.org/abs/2612.49495) （少步流映射语言模型的验证与学习状态写入）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.98
- **内容介绍**: 针对连续扩散语言模型及蒸馏流映射模型在块内联合计算分布、但单次调用端点按位置分解，导致投机解码验证树所有分支共享相同子节点的问题，提出状态写入：将已选 token 反馈回状态并把剩余位置重置为噪声，使下一次调用以已选 token 为条件。理论上证明最优去噪器在每个位置返回精确条件分布，且已发布流映射模型未经写入 token 训练即展现该条件能力。在投机解码中，不写入 token 的第二次调用不增加接受 token，而写入验证树前缀可实现最高 6.5 倍加速（Qwen3-8B，免训练且输出不变），微调后达 7.0 倍。

#### 26. [GhostCake: Your GPU Doesn't Need the Recurrent State](https://arxiv.org/abs/2612.47987) （GhostCake：让 GPU 不必持有循环状态）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.9
- **内容介绍**: 针对稀疏线性注意力（如 Sparse Delta Memory）每请求状态可达 GB 级、每 token 仅触碰少量行却原地修改的特点，GhostCake 将主机内存转化为解码并发度：所有请求共享一个解码步，固定 CPU 线程原地更新主机行并在延迟写回前返回输出依赖；编译器从各模型已编译 GPU 内核直接推导出分片 CPU 更新，跨层级复现位级输出。在消费级 GPU 上使较大 SDM 模型全 GPU 解码吞吐提升 4.5 倍、较小模型 2.2 倍；在严格 token 延迟目标下随机到达时排队有效吞吐提升 7.55 倍。

#### 27. [PA-Tree: Sparse CDF Distillation for Sampling-Aware Speculative Decoding](https://arxiv.org/abs/2612.47627) （PA-Tree：面向采样感知投机解码的稀疏 CDF 蒸馏）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.9
- **内容介绍**: 针对逆变换采样中 token 概率只给出区间宽度而不知位置、导致草稿模型即使概率估计准确也可能选错分支的问题，PA-Tree 通过稀疏候选集蒸馏目标模型的累积分布函数来预测采样区间。它将目标词表按 token ID 顺序划分为 16 个候选 token 与 17 个间隙，同时拟合概率质量与累积和；推理时依据目标模型随机抽样落在预测区间的位置为分支打分，并用动态规划分配验证节点。在 Qwen3.8-27B 上跨九个数据集 3030 条请求、7 个草稿节点预算下，相比 DSpine 与 DFlash2 原生链，每轮提交 token 数分别提升 14.50% 与 16.15%，验证轮次减少 12.66% 与 13.91%，单副本吞吐提升 9.48% 与 8.53%。

#### 28. [The Gauge of Low-Precision Fast Matrix Multiplication](https://arxiv.org/abs/2612.50850) （低精度快速矩阵乘法的规范：行归一化与系数校准）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.83
- **内容介绍**: 该论文针对低精度快速矩阵乘法（如 Strassen 类算法）在 LLM prefill 中因行尺度差异导致 FP8 舍入误差放大的问题，提出行归一化与离线系数校准方法。作者在舍入误差模型下证明误差随行大小失配增长，且全局均方误差会掩盖该问题。方法在混合前对每行归一化并在之后恢复尺度，同时离线校准每层的混合系数以进一步降低量化误差，并将行缩放与输入变换融合以保持运行时开销可忽略。在 8 个 6B-14B 模型上，该方法将长上下文 FP8 相对 BF16 的 KL 散度降低约 35%，在 H20 GPU 上 prefill 延迟较融合标准 FP8 降低约 5%。

#### 29. [Fast Tokens, Slow Agents: Diagnosing and Eliminating Harness Bottlenecks in Visual-Feedback Coding Agents](https://arxiv.org/abs/2612.50341) （快 Token，慢 Agent：诊断并消除视觉反馈编码 Agent 中的 Harness 瓶颈）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.83
- **内容介绍**: 在 1100-1700 tok/s 解码速度下，Agent 任务仍耗时 15-50 分钟。通过 21 次纵向会话与九组受控实验定位瓶颈：解码占比从 77.7% 降至 13.2%，有状态 harness 带来 14.7x 端到端加速；旧版重型 skill 拖慢 1.29-2.5x；内联截图因前缀盐失效、串行 CPU 预处理与 100MiB VLM 缓存抖动使 TTFT 放大 10.6x；HTTP 403 强制与预算豁免将绕过从 45 降至 0 并提速 1.82x。

#### 30. [Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets](https://arxiv.org/abs/2612.47674) （弹性统一内存共打包：面向本地 AI Agent 集群的双向 KV-Sandbox 内存交换与生命周期感知准入）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.83
- **内容介绍**: 针对 NVIDIA DGX Spark 等单节点统一内存工作站上 LLM 与大量有状态 Agent 沙箱共置时，静态主机 KV 池导致 KV 命中率从 70.1% 跌至 28.7% 而沙箱内存闲置的问题，CoPack v0.0.2 提出无需内核补丁或 vLLM 分支的弹性内存与准入控制层。其四项机制包括：基于 mmap/munmap 的弹性 KV slab 与“先缩后扩”守恒策略在 KV 与零交换沙箱 cgroup 间双向迁移物理 DRAM；主动回收退出 Agent 的 KV 块、无锁 slab 压缩与绕过页缓存的写时驱逐落盘；分层驱逐策略（Tier-1 low_queue、Tier-2 auto_belady）；以及 OpenAI 兼容代理 copackd 提供可选公平队列与自动限速。在 DGX Spark（GB10、vLLM 0.35.0）上覆盖 7B/32B FP8 与多模态 VLM 集群的 16 组弹性测试中保持 0 守恒违规与 0 OOM。

#### 31. [Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System](https://arxiv.org/abs/2612.48596) （Token 套利：面向高效智能体服务系统的非对称测试时扩展）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.83
- **内容介绍**: TokenArb 是一种无需训练的推理服务系统，在每轮对话中让前沿模型先输出并在不确定时停止，再由小模型并行生成多个候选并提交首个有效结果，实现非对称测试时扩展。在多个模型和智能体基准上，相比单独使用前沿模型，每任务成本降低 34%-65%，解决任务数达 85.1%-99.5%，每美元解决任务数提升 1.4-2.9 倍。

#### 32. [ReCast: Compressing Recurrent Checkpoints with Three Inputs](https://arxiv.org/abs/2612.49620) （ReCast：用三个输入压缩递归检查点）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.83
- **内容介绍**: 针对混合语言模型在每个缓存分支点需恢复递归矩阵的问题，提出检查点编解码器 ReCast：利用该层短卷积已存储的三个输入预测递归矩阵，并用学习到的测量值修正预测，配合自适应逐头尺度与离群值稀疏保护。在 Qwen3.5-2B 的 320 条留出请求上，ReCast-3 相比双轴 4-bit 量化器减少 40% 递归存储（1.50 对 2.50 MiB），平均总变差降低 29.6%，下一 token 准确率与基线差距在 0.12 个百分点内，与原模型 top token 一致率提升 1.02 个百分点。面向大检查点池，ReCast-KV 通过重放由注意力 key/value 推断的更长历史进一步降低总变差。在 2.5GiB 容量受限评分队列中，吞吐提升 5.4%，p95 延迟从 388ms 降至 362ms。

#### 33. [Closed-Loop Routing and Reuse-Value KV Cache Management for Disaggregated Agentic LLM Serving](https://arxiv.org/abs/2612.48021) （面向分离式 Agentic LLM 服务的闭环路由与复用价值 KV Cache 管理）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.76
- **内容介绍**: 针对 PD 分离集群中多轮 Agent 负载的长前缀复用与重尾工具延迟，指出路由与 KV 保留相互耦合：分离优化会导致会话亲和下的热点排队、负载均衡下的跨节点传输或基于最近使用的过早降级。提出共享 TTFT 成本模型（排队积压、等待-加载重叠、多通道链路竞争、重算回退与在线分位数校准），结合单权威软持有驻留、风险条件期望节省每 token 保留，以及 DB-MinWork 与 Erlang-C 拥塞定价两种路由策略。在 3/8 实例 prefill 池仿真与真实 Claude Code 会话上，可持续吞吐比最轻负载共享池提升 1.33-1.82 倍。

#### 34. [DChord: Schema-Aware Speculative Decoding for Structured Generation](https://arxiv.org/abs/2612.49951) （DChord：面向结构化生成的模式感知投机解码）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.76
- **内容介绍**: 针对结构化生成中草稿模型浪费预测位置在模式固定结构上的问题，提出 PairDraft 与 PairCut。PairDraft 仅预测字段值与结束标记，通过解码状态编码器与配对状态机在边界注入模式结构重建完整草稿；PairCut 在并发验证时将模式结构视为确定，提升接受长度且目标延迟增加可忽略。在 Qwen3.5-4B、Qwen3.6-35B-A3B、Gemma4-12B 四个模式任务上验证。

#### 35. [Letting LLMs' Own Predictions Guide Context Compression through Attention Write Projections](https://arxiv.org/abs/2612.48986) （让 LLM 自身预测引导上下文压缩：基于注意力写投影的方法）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.76
- **内容介绍**: 针对上下文压缩中注意力权重只反映“关注何处”而无法刻画写入残差流内容的问题，WriteAlign 提出免训练压缩器：将每个注意力写向量投影到最可能下一 token 对数概率对 LM-head 输入的梯度上，并对各头各层的投影取绝对值求和以避免正负抵消，从而识别与模型预测对齐的支持性证据句。打分仅需每个上下文窗口一次 prefill，无需反向传播或解码。在 1500 token 预算下，WriteAlign-4B 在 LongBench 上于三个读者中的两个排名第一；配合 Qwen2.5-7B-Instruct，在 4K–32K 输入上将平均端到端 TTFT 降低 15%，同时得分 37.23 高于全上下文的 36.61。

#### 36. [OARS-KV: Output-Aware Ranking with Query-Aware Static Allocation for Mixed-Precision KV Cache Quantization](https://arxiv.org/abs/2612.50003) （OARS-KV：面向混合精度 KV Cache 量化的输出感知排序与查询感知静态分配）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.76
- **内容介绍**: OARS-KV 提出输出感知评分 ERS 用于层内通道排序，并结合查询感知评分确定每层 4-bit 通道数量，离线生成固定掩码，无需在线评分。在三个 1-1.7B 模型族上，以每 key 元素额外 0.19 bit 的代价，恢复均匀 2-bit 量化 NLL 增加的 72%；最差情况下困惑度仅比最佳对比方法高 1.1%，而最强竞争对手高 2.2%。在 7-8B 模型上最差差距为 0.3%-0.7%。

#### 37. [Toward Panel-Scale AI Systems](https://arxiv.org/abs/2612.48458) （迈向面板级 AI 系统：将多机架集群折叠为单面板）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.76
- **内容介绍**: 针对传统数据中心靠横向扩展带来的带宽失配与网络硬件开销，该工作提出面板级计算范式：通过先进封装将独立制造的 chiplet 组装到更大基板上，并借助新兴互连在更长距离维持高带宽通信，实现向内扩展。作者建模了一个将 256 加速器多机架集群折叠为单面板的系统，可容纳 3.2 万亿参数大模型；相比参考多机架系统，在相同峰值算力下提供 1.56 倍内存容量与 16.0 倍对分带宽，功耗降低 44.2%。

#### 38. [PassFlow: Serving Looped LMs One Pass at a Time](https://arxiv.org/abs/2612.49994) （PassFlow：逐遍服务循环 Transformer 模型）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 6.68
- **内容介绍**: 针对循环 Transformer 每 token 多次应用共享层块、每遍需独立注意力历史导致并行策略重复通信、token 同步批处理使少遍请求等待多遍请求的问题，PassFlow 按层调用划分展开模型并逐遍调度：各 GPU 保留 prefill 阶段构建的 KV Cache，解码时本地批处理就绪的遍。在 8 张 H20 上对四遍 Dory 的 256K 提示，解码速度是带分布式缓存的弹性序列并行 2.07 倍（首 token 慢 18.2%）；混合深度负载下两遍请求中位每 token 延迟比填充至最大深度的 token 同步批处理降低 83%。

#### 39. [EntroMCU: A Hardware-Algorithm Vision for LLM Inference on Microcontrollers](https://arxiv.org/abs/2612.50328) （EntroMCU：面向微控制器上 LLM 推理的硬件-算法协同愿景）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.68
- **内容介绍**: 针对裸机微控制器（1-2MB SRAM、无 DRAM、10-100mW 功耗）无法部署实用规模 LLM 的难题，提出三项核心技术：熵编码权重传输的三元 GEMM 内核、SRAM/HyperRAM/Flash 的 KV 感知内存管理，以及 ExecuTorch 图级改造。目标是将 Gemma 3 270M 部署到 Cortex-M55 级商用芯片，突破此前仅能运行 <15M 玩具模型的限制。

#### 40. [PanAgretti: A Panel-Scale Computing Substrate for Agentic AI Serving](https://arxiv.org/abs/2612.49614) （PanAgretti：面向 Agentic AI 服务的面板级计算基板）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.68
- **内容介绍**: 面向 Agentic LLM 服务对模型权重与持久会话状态容量及低延迟通信的双重需求，PanAgretti 提出在 600mm×600mm 玻璃面板上集成计算与内存资源的异构架构，并区分 prefill 与 decode 专用节点。其协同设计包括无交换机的全对全光数据链路与路由感知功耗供给，按路由校准发射功率以降低激光源功耗；同时通过面板优化的会话恢复与动态会话重平衡加速 KV Cache 传输并应对负载变化。评估显示其解码速度较 NVLink 系统最高提升 7.7 倍，较晶圆级硅中介层系统提升 2.3 倍。

#### 41. [BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing](https://arxiv.org/abs/2612.47797) （BrowSA：面向 Web Agent 的语义感知稀疏注意力与 KV Cache 打包）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.68
- **内容介绍**: 针对浏览器 Agent 每步重读数万 token 序列化 DOM 但仅少部分上下文影响下一步动作的问题，BrowSA 利用网页、系统提示与动作历史中 HTML 等结构化格式自带的语义边界进行两次利用：先在提示语义边界定义的块间选择，并用针对不等长块校准的分数排序；再通过放置阶段将这些块打包进物理 KV 页，使打分器选择的单元即内核取用的单元。在 WebVoyager、GAIA 与 Online-Mind2Web 上，BrowSA 在任务成功率持平或超过稠密注意力的同时，将解码注意力延迟最高降低 68%。

#### 42. [ReTempo: Deadline-Aware RAG Serving with Shared Retrieval over Evolving Knowledge Bases](https://arxiv.org/abs/2612.47942) （ReTempo：面向动态知识库共享检索的截止时间感知 RAG 服务系统）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.68
- **内容介绍**: ReTempo 针对动态知识库下 RAG 服务的检索与生成竞争问题，将索引扫描按分区划分到 CPU 与 DPU 以避免冗余读取，预测文档发布时间对请求完成时间的影响来调度更新，并采用滚动时域优化与上界剪枝进行生成准入控制。在千万级向量索引上，端到端加速最高达 LangChain 的 16.66 倍、RoutIR 的 17.62 倍，准时回答率从 39.9% 提升至 56.1%。

#### 43. [Block Recurrent Full-Bandwidth Transformer](https://arxiv.org/abs/2612.47666) （块递归全带宽 Transformer：让潜在反馈与投机解码并行验证兼容）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.68
- **内容介绍**: 全带宽 Transformer（FBT）将每个位置的最终隐状态反馈到下一位置，逐 token 解码时几乎零成本提升质量，但该递归使 token 打分串行化，导致投机解码无法单次前向并行验证草稿。Block FBT 将序列划分为小块，块内各位置通过注意力读取块前所有隐状态，块间保留潜在递归、块内移除递归，从而一次前向精确验证整块草稿；训练时使用随机分块，推理时按接受草稿动态分块。在 196M/897M 规模上，串行解码几乎匹配 FBT 精度，投机解码下 897M 模型获得与标准 Transformer 相当的 1.6~2.9 倍加速，2/4 草稿仅损失 0.6/1.9 分精度。

#### 44. [Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language Models via Self-Distillation](https://arxiv.org/abs/2612.49813) （Tikhonov 适配器：基于自蒸馏的无反向传播大模型适配）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.68
- **内容介绍**: 针对大模型适配中反向传播内存与数据成本远高于推理的问题，提出 Tikhonov 适配器：利用冻结模型两次前向传播产生的隐藏状态差异作为监督，通过闭式解求解逐层轻量残差分支，无需反向传播。在上下文内化任务中，峰值内存降低最高 63%，多数基准优于梯度基线；在投机解码中，作为草稿模型比无训练探针更优，且相比梯度下降训练内存减少 3.4 倍、时间减少 5.6 倍。该方法将适配内存开销压至接近推理水平，为低资源场景下的模型适配与草稿模型构建提供了新路径。

#### 45. [Encoding Is Not Control: Which System-Prompt Rules Do Hybrid LLMs Read from Their Recurrent State?](https://arxiv.org/abs/2612.50760) （编码不等于控制：混合 LLM 从循环状态中读取哪些系统提示规则？）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.68
- **内容介绍**: 针对混合语言模型仅在少数注意力层保留 KV Cache、其余上下文压缩为固定大小循环状态的特性，本文研究系统提示规则能否从循环状态中可靠读取。提出位置对齐缓存手术的因子化方法，将状态与注意力 KV 分别来自含目标规则、中性规则或相反规则的上下文，通过交互对比区分循环主导、KV 主导、协作和冗余四种机制。在七个混合模型上发现语言规则在 Qwen3.5-4B/9B 中循环主导，在 OLMo-Hybrid 和 Nemotron 中协作，在 Granite 中 KV 主导；Qwen3.5-4B 循环栈第三季度 8-16 个头对语言规则必要且充分。

#### 46. [Characterizing and Predicting Stage Contention in Heterogeneous Vision-Language-Action Serving](https://arxiv.org/abs/2612.47940) （异构视觉-语言-动作服务中的阶段争用刻画与预测）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.61
- **内容介绍**: 针对机器人工厂将异构 VLA 推理卸载到共享多 GPU 服务器并需满足严格延迟 SLO 的场景，逐阶段串行执行会浪费 SM 且阻塞紧急请求，而并发重叠异构阶段又引入难以穷举剖析的非对称干扰。作者刻画发现，在 CUDA 流优先级下多阶段并发时干扰可分解为各阶段属性。据此提出 ROCADE 多 GPU 服务系统：用小型参考池校准每个阶段以预测未见重叠组合的减速，指导跨 GPU 分发与优先级感知的阶段调度。在两代数据中心 GPU 与异构多模型集群上，ROCADE 在满足各变体延迟 SLO 前提下服务的机器人数最高达最强基线的 2.62 倍。

#### 47. [Understanding the Principles and Techniques of Efficient LLM Inference](https://arxiv.org/abs/2612.51084) （理解高效 LLM 推理的原理与技术）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.53
- **内容介绍**: 该论文系统分析了 CPU、GPU 及异构系统上 LLM 推理的计算与内存流量特征，提出了在 prefill 与 decode 阶段之间切换处理器的“交接阈值”理论：当切换带来的延迟低于收益时，异构切换可降低端到端延迟。作者推导了在输出长度固定且交接延迟随提示长度线性增长时，有利于切换的提示长度范围，并给出了吞吐不确定性下的最坏情况阈值。基于 20 组模型-设备配置的实测数据，19 组在标称条件下具有正交接阈值，16 组在 ±5% 吞吐波动下仍保持正值。文章还将分析与权重量化、内核、内存管理、投机解码和调度等技术关联。

#### 48. [ResAR: Efficient Residual-Centric Inference for Spacetime Autoregressive Video Generation](https://arxiv.org/abs/2612.48955) （ResAR：面向时空自回归视频生成的高效残差中心推理）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.53
- **内容介绍**: 针对时空自回归视频模型在后期高分辨率尺度注意力计算集中、历史 KV Cache 持久占用两大瓶颈，ResAR 提出以“近似注意力算子未解释的输出残差”为统一代理目标，联合指导计算分配与缓存表示。具体实现为输出敏感路由（OSR）按校正后残差风险分配 token 级注意力，以及残差交互量化（RIQ）保留池化统计并拟合低比特历史 KV 交互。在 InfinityStar 上 OSR 带来最高 1.86 倍加速。

#### 49. [From Requests to Programs: Agent-Aware Scheduling in vLLM-Router](https://vllm.ai/blog/2026-12-28-vllm-router-agent-aware-scheduling) （从请求到程序：vLLM-Router 中的 Agent 感知调度）
- **来源**: HN 16 pts | **方向**: 推理引擎与集群调度 | **评分**: 6.53
- **内容介绍**: 该 Hacker News 讨论帖指向 vLLM-Router 中面向 Agent 工作负载的调度设计，核心是将传统按单次请求路由的范式升级为“从请求到程序”的 Agent 感知调度：识别多步工具调用、长会话与状态依赖，将同一 Agent 程序的连续请求亲和路由到同一副本以复用 KV Cache 与上下文，并协调并发与优先级。由于帖子本身仅 16 分且无评论，缺少具体实现细节与量化数据，但其议题切中 Agent 推理中会话粘性、缓存复用与负载均衡的关键矛盾，对推理网关与调度器设计具有参考意义。

#### 50. [Toward Reliable RAN and Unthrottled LLM Serving for AI-and-RAN](https://arxiv.org/abs/2612.47705) （面向 AI-and-RAN 的可靠 RAN 与不限流 LLM 服务）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.53
- **内容介绍**: 针对 AI-and-RAN 中 GPU 需同时承载 RAN 物理层处理与 LLM 服务、要求 PHY 在 99.999% 时隙满足 1ms 截止时间且 LLM 高吞吐的问题，作者指出 SOTA 框架按 PHY 负载调整 SM 配额时 PHY 在 5.4–37.9% 时隙超时、LLM 仅达理想吞吐的 0–68%。根因是配额切换耗时毫秒至秒级跨越数千时隙，以及无法为共执行确定合适配额而被迫保护性限流。Glare 将 GPU 内存与预创建的 SM 上下文解耦，并把 LLM 执行重塑为子时隙单元，使每次配额切换在下一时隙前完成且无需重载；同时利用合适 SM 配额可吸收 LLM 对 PHY 减速的发现，按每时隙配额消除空闲 SM 与 LLM 暂停。基于 NVIDIA Aerial 在真实环境验证。

#### 51. [LoopDive: Cross-Depth Coupling for Speculative Decoding in Looped Transformers](https://arxiv.org/abs/2612.50820) （LoopDive：循环 Transformer 中用于投机解码的跨深度耦合）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.53
- **内容介绍**: LoopDive 针对循环语言模型层复用特性，在验证阶段中途预览边界并在剩余调用中起草，采样时保留概率超过保留均匀高度的边界以最大化连续检查间的一致性，同时保持精确自回归采样。在 Huginn 上使用相同草稿权重和运行时，几何平均加速比从 LoopMax 的 7.32 倍提升至 8.80 倍。

#### 52. [Learning When to Forget at Long Contexts](https://arxiv.org/abs/2612.49109) （长上下文下学习何时遗忘：查询相关衰减 QDecay）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.53
- **内容介绍**: 针对 ALiBi/FoX 等衰减式位置编码虽利于外推却遗忘远距离信息、NoPE 保留可达性却损失语言建模的固有矛盾，QDecay 提出查询相关衰减控制器，在读取时为每个查询动态设定衰减强度：保留衰减以偏好近邻 token，或完全移除衰减以恢复 NoPE 行为。由于注意力本就缓存全部历史 token，该机制无需额外存储。应用于 ALiBi 后，困惑度在 16 倍训练长度内保持稳定，RULER 召回任务在 32K/64K 上领先所有基线至少 17 个绝对点，扩展至 128K 后召回率翻倍以上，短上下文无损失，仅增加不到 0.1% 参数。

#### 53. [SPINE: A 3D-Stacked, Private Near-Memory Architecture for On-Robot Multi-Rate VLA Inference](https://arxiv.org/abs/2612.48608) （SPINE：面向机器人多速率 VLA 推理的 3D 堆叠私有近存架构）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.53
- **内容介绍**: 针对双系统 VLA 策略中慢速 VLM（System 2）与快速动作生成器（System 1）并行运行于单 GPU 时共享 DRAM 带宽严重争用、导致 S1 超时的问题，提出 SPINE 3D 堆叠私有近存架构。其按速率类别划分内存：S2 留在 GPU 及其 DRAM，S1 权重与 S2 交接的上下文隔离在私有混合键合 3D 堆叠 DRAM 中并配专用高带宽；逻辑裸片上集成按数据流定尺寸的权重流式矩阵瓦片与向量单元引擎，本地执行完整 S1 调用并采用截止时间驱动的多头调度。此外协同设计低秩视觉刷新算法，在同一引擎上从新相机帧更新交接上下文，消除重复 S2 计算。基于模拟器的系统评估验证了该架构的有效性。

#### 54. [GenNova: Compute--State Disaggregation for Efficient LLM Serving](https://arxiv.org/abs/2612.47964) （GenNova：面向高效 LLM 服务的计算-状态分离）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.46
- **内容介绍**: 针对多轮服务中会话历史需在用户或工具返回时可用、同时设备内存需留给活跃批次的问题，GenNova 提出计算-状态（CS）分离：独立调度计算与状态维护，每批次等待自身状态，每份副本分配至访问结束。在 Ascend 上以图捕获、原生传输与共享状态寻址实现。同运行时配对测试中，64 会话吞吐几何平均提升 1.33 倍、96 会话提升 1.18 倍（64 会话首 token 等待变长）；27 次外部计时运行中 GenNova、vLLM、SGLang 分别有 9、9、6 次同时满足完成与延迟目标，四模型中的三个在全部六种并发下吞吐领先。

#### 55. [Does Calibration Data Matter for Static Key-Channel Selection in Mixed-Precision KV Cache Quantization?](https://arxiv.org/abs/2612.50015) （校准数据对混合精度 KV Cache 量化中静态关键通道选择重要吗？）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.46
- **内容介绍**: 该研究探讨混合精度 KV Cache 量化中离线选择 4-bit 关键通道时校准文本是否需要匹配测试领域。实验发现，跨领域校准时仅 5%-13% 的通道变化，随机 token 校准时变化 22%-26%，但困惑度变化很小；随机通道则导致困惑度增加 2.7%-12.5%、准确率下降 3.9-14.2 点。高排名通道在不同校准文本间具有一致性，但在部分 7-8B 模型上随机 token 校准会失效。

#### 56. [[ggml-org/llama.cpp Release] b13876](https://github.com/ggml-org/llama.cpp/releases/tag/b13876) （llama.cpp b13876：SYCL DPAS FlashAttention 内核在分组 K/V 行列表末尾停止）
- **来源**: GitHub llama.cpp | **方向**: 高性能算子与图编译 | **评分**: 6.33
- **内容介绍**: 该版本修复了 llama.cpp 在 Intel SYCL 后端上 DPAS FlashAttention 内核的一个边界问题：当处理分组 K/V 行列表时，内核未在每组末尾正确停止，可能导致越界访问或计算错误。此次提交确保每个分组 K/V 行列表处理完毕后立即终止，从而提升 SYCL 后端在 Intel GPU 上的推理正确性与稳定性。作为常规 bug 修复，它不涉及新的算法或性能突破，但对依赖 SYCL 后端的用户具有实际工程价值。

#### 57. [PhysCache: Training-Free Physics-Aware KV Cache Compression for Spatiotemporal Forecasting](https://arxiv.org/abs/2612.48432) （PhysCache：面向时空预测的免训练物理感知 KV Cache 压缩）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.24
- **内容介绍**: 针对时空预测 Transformer 在长时程自回归推理中 KV Cache 内存与计算开销膨胀的问题，PhysCache 提出免训练、物理感知的压缩框架。现有基于注意力统计、token 新近性或表示冗余的方法可能丢弃对长期预测至关重要的物理信息表示。PhysCache 融合时间变化、空间梯度、控制方程残差与注意力相关性，在受限内存预算下选择性保留物理信息丰富的 token，无需修改模型参数或额外训练，即可在预训练因果时空 Transformer 上保持预测精度与物理一致性，同时降低内存占用与注意力计算。

#### 58. [[ggml-org/llama.cpp Release] b13875](https://github.com/ggml-org/llama.cpp/releases/tag/b13875) （llama.cpp b13875：Jinja 模板过滤器支持 le 测试与比较别名）
- **来源**: GitHub llama.cpp | **方向**: 推理系统综合架构 | **评分**: 6.03
- **内容介绍**: 该版本为 llama.cpp 的 Jinja 模板引擎增加了对 `le` 测试及比较别名的支持，完善了聊天模板的兼容性。这有助于模型开发者更准确地复现 HuggingFace 等框架的模板行为，减少因模板语法差异导致的输出不一致问题。虽然不直接涉及推理性能优化，但提升了 llama.cpp 在复杂对话场景下的可用性与生态兼容性。

#### 59. [AQSpike: Efficient FPGA Hardware Generation for Spiking Neural Networks](https://arxiv.org/abs/2612.50180) （AQSpike：面向脉冲神经网络的 FPGA 高效硬件生成框架）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 5.94
- **内容介绍**: 针对脉冲神经网络（SNN）递归动态带来的数值优化与硬件映射难题，AQSpike 提出开源训练到 FPGA 框架，将学习到的异构精度与位精确、结构感知的 RTL 生成打通。它在递归状态转移中为突触权重与神经元状态学习细粒度定点表示，编译器支持全展开与时分复用同步数据流，通过分布式算术特化常量运算、稀疏感知 LUT6 打包与目标感知三值加法器融合，并支持不同吞吐需求的时分复用 MAC。在五个基准上 RTL 仿真与量化软件模型位精确一致，MNIST/AudioMNIST/SHD 上无 DSP 设计延迟 0.17~2μs，算术优化降低约 10~20% LUT 占用。

#### 60. [LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex](https://arxiv.org/abs/2612.44721) （LLaDA3.0-Live：实时全双工中的聆听、说话与委派）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 5.94
- **内容介绍**: 开源全双工语音到语音模型 LLaDA3.0-Live，集成流式音频编码器、7.9B MoE 语言骨干 Thinker（激活 1.3B）与流式音频解码器 Talker，沿统一因果时间线对齐感知、生成与委派，处理停顿、附和与打断。为降低延迟，Thinker 在共享骨干上联合优化自回归与块扩散目标以实现自投机解码，Talker 首帧延迟约 10ms 并支持韵律、情感、方言等细粒度控制。在 Artificial Analysis 对话动态基准得 94.3 分（600ms 打断、990ms 恢复延迟），Full-Duplex-Bench v3 得 53 分，流式语音合成质量超过 GPT-Realtime-2。

#### 61. [Can LLMs Really Reason on Large Graphs? Capabilities, Bottlenecks, and Limits](https://arxiv.org/abs/2612.48564) （LLM 真能推理大图吗？能力、瓶颈与极限分析）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 5.72
- **内容介绍**: 该工作系统剖析 LLM 在大规模图推理上的失效机理，定位两大瓶颈：一是注意力中的信息访问与长上下文 KV 读取，二是通过 next-token 生成维护中间状态。实验发现即使专用注意力头能定位相关边，模型也无法可靠地从 KV Cache 中读出。作者提出免训练的 Attention-Indexed Reading（AIR）诊断干预，用注意力定位边并在新上下文中重读，将 17 项大图任务准确率从 20.5% 提升至 82.6%，真实网络提升 14.8~25.8 个百分点；去除无关边后暴露出更深层的全局状态维护瓶颈。

#### 62. [FinixDoc 2.0: Reliable Parsing and Evidence-Grounded Understanding of Financial Documents](https://arxiv.org/abs/2612.47992) （FinixDoc 2.0：金融文档的可靠解析与证据锚定理解）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 5.5
- **内容介绍**: 面向金融文档中数字与条款误读风险，提出 FinixDoc 2.0，结合 0.8B 参数的 FinixDoc-VL 解析模型与 Agentic FinixDoc 智能体执行框架，强调忠实保留原文结构与证据可追溯。FinixDoc-VL 通过后训练强化并抑制整页转录中的重复生成，在 FinixDocBench 上以 86.57 分排名第一；推理侧采用投机解码策略，相对自回归解码实现 3.54 倍加速。此外，离线案例评估与在线解析器构成递归自改进流水线，以 token 换精度，实现线上与离线协同进化。

#### 63. [vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models](https://arxiv.org/abs/2612.48215) （vCRIS：利用跨层残差信号实现大语言模型运行时安全控制）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 5.5
- **内容介绍**: vCRIS 提出一种在 prefill 到 decode 边界利用模型内部跨层表示变化进行运行时安全控制的框架。它从目标模型已有状态中提取轻量风险信号，映射为 ALLOW/ESCALATE/BLOCK 三种动作，实现低风险请求直接解码、不确定请求外部仲裁、高风险请求生成前阻断。在六个模型上，冻结的 Qwen2.5-7B 配置达到 0.9251 AUROC，三路路由将不安全合规率降至 2.0%，但增加了良性拒绝；选择性两路路由将护栏调用从 100% 降至 72.75%，吞吐仅下降 3.6%。

#### 64. [AIGENT: AI Governance Enforcement via Non-Invasive Classification of Machine Learning Workloads](https://arxiv.org/abs/2612.48724) （AIGENT：基于非侵入式 ML 工作负载分类的 AI 治理执行框架）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 5.2
- **内容介绍**: 面向云与 HPC 环境中虚拟机/容器隐藏负载语义的治理难题，AIGENT 提出仅依赖宿主机侧遥测的非侵入式分类框架，推断工作负载阶段、类型、任务、模型及模型-任务组合类别。方法结合 Extra Trees 特征选择与高斯过程、LSTM、Transformer、Conformer 时序建模，Conformer 在 LLM/非 LLM 粗粒度分类上达 99.84% 准确率与 99.83% 加权 F1，细粒度模型-任务分类 97.62%，单序列推理延迟约 1.5ms。分类感知调度相比随机放置基线降低总执行时间 3.59%。

#### 65. [Scaffolding Compression, Not Latent Composition: Controlled GRPO Token Squeezing on a Variable-Loop Transformer](https://arxiv.org/abs/2612.51096) （脚手架压缩而非潜在组合：可变循环 Transformer 上的受控 GRPO token 压缩）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 5.2
- **内容介绍**: 研究可变循环 Transformer 通过每 token 重复循环层 L 次在垂直方向消耗测试时计算，而非水平延长思维链。在 Thinking Machines Lab 的 26.4B MoE 模型上，对程序生成的多跳指针追踪任务做受控 GRPO，固定基座权重、提示、LoRA 布局与种子，比较无约束 L=3、预算压缩 L=1 与同样压缩的 L=3。结果显示 L=3 压缩版比 L=1 少用 30–37% token（d=12 时 93.9 对 148.5；未见 d=16 时 129.8 对 185.5），并在 320 token 上限下保持 95.8–100% 准确率，而无约束 L=3 会截断（d=12 仅 12.5%，d=16 为 0%）。测试时将 L=3 降为 L=1 会使思维链回涨 63.0%，外推至 L=5/7 可将未见 d=16 提升至 100%。但转录与双层逐循环线性探针排除了潜在多跳组合，压缩主要提升起始节点可解码性。

#### 66. [Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory](https://arxiv.org/abs/2612.48768) （Simeron Recall：双平面检索与加密一比特记忆）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 5.2
- **内容介绍**: Simeron Recall 将查询路由与原生重排序同载荷存储分离，结合 Haar 旋转球面码、键控词法 Bloom 过滤器和冻结模型重排序，提供认证压缩库与相位锁定二值权重库两种存储后端。在 SQuAD、Wikipedia、六个 BEIR 基准及百万事实检索上，二值权重库在固定字节预算下优于高精度库；压缩库在更小文件下保持检索与问答精度，并在四个嵌入模型上优于加权 SQLite 全文存储，且无明文泄露。提示分桶重排序在编译 GPU 上快于十亿级交叉编码器。

#### 67. [Cut without warning: long inputs erase safety rules in local language model programs](https://arxiv.org/abs/2612.50961) （无声截断：长输入抹除本地语言模型程序中的安全规则）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 4.98
- **内容介绍**: 测试六种本地推理程序对超长提示的处理：Ollama 0.40.26 与 KoboldCpp 1.127.1 默认静默删除系统提示规则，而 llama.cpp、LM Studio、llama-cpp-python 与 vLLM 返回错误。在八个 3-14B 模型上，Ollama 的截断使规则违反率从 45% 升至 93%，无害请求仍 96% 正确。Llama Guard 3 截断后误标首类，Gemma 2 9B 在 4096 注意力窗口外丢失规则。

#### 68. [SwizzleFFT: Reusable HLS Memory-Partitioning Library for Butterfly Transforms with Linear Layouts](https://arxiv.org/abs/2612.48024) （SwizzleFFT：面向蝶形变换的可复用 HLS 内存分区库与线性布局）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 4.98
- **内容介绍**: 该工作针对 HLS 中蝶形变换的并行访存冲突问题，提出基于线性布局的 SwizzleFFT 库，通过编译期秩检查验证读写模式使用不同 bank，并证明双输入 XOR 映射的最小 XOR 数量。在 Alveo U280 上，FFT 吞吐提升最高 7.64 倍、延迟降低 4.06 倍，迭代 FHT 吞吐提升 2.78 倍。

#### 69. [Manina-4B-HD-2.0: Pure Native GUI Grounding with Coordinate GRPO and Foveated Refinement](https://arxiv.org/abs/2612.49343) （Manina-4B-HD-2.0：纯原生 GUI 定位模型与坐标 GRPO 及注视点细化）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 4.98
- **内容介绍**: 针对给 4B 视觉语言模型附加自定义空间读出头会破坏标准量化运行时兼容性的问题，Manina-4B-HD-2.0 基于 Qwen3.5-4B 构建纯原生单头定位模型，采用多尺度三格式 SFT、三随机种子尾部权重平均、Coordinate GRPO 以及分辨率与置信度门控的注视点两遍细化。在六个公开基准 12,690 条查询上，OSWorld-G-Refined 单遍 73.58%、AutoZoom 76.60%，ScreenSpot-Pro 两遍 70.46%，ScreenSpot-v2 达 94.34%，并在 llama.cpp Q4_K_M 下保持 94.34% 精度，同时发布 GGUF 量化权重便于端侧部署。

#### 70. [[kvcache-ai/Mooncake Release] v0.3.15-pre2](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.15-pre2) （Mooncake v0.3.15-pre2 版本发布）
- **来源**: GitHub Mooncake | **方向**: KV Cache 与长上下文优化 | **评分**: 3.96
- **内容介绍**: Mooncake 是面向 LLM 推理的 KV Cache 中心化存储与传输框架，该预发布版本未提供具体变更说明，无法评估其技术内容。

#### 71. [Scaling by Stacking: From Repository History to ML System Design Tasks](https://arxiv.org/abs/2612.47838) （通过堆叠扩展：从仓库历史到 ML 系统设计任务）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 3.5
- **内容介绍**: 该论文从 vLLM、SGLang、DeepSpeed 的仓库历史中自动合成可执行的特征实现任务，构建了包含 186 个特征任务和 33 个堆叠任务的 EvoStackBench。评估显示最强配置在特征任务上仅得 49.42%，堆叠任务进一步降至 16.34%，揭示了编码代理在 ML 系统设计上的能力瓶颈。

#### 72. [FIRMAS: An Evidence-Grounded Multi-Agent Review System for Quantamental Equity Allocation](https://arxiv.org/abs/2612.50755) （FIRMAS：面向量化基本面股票配置的证据锚定多智能体评审系统）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 3.5
- **内容介绍**: FIRMAS 是一个由 14 个 LLM 智能体组成的金融投资评审多智能体系统，从分析师到投资委员会生成结合量化模型与基本面分析的股票评审报告，每条论断均链接到检索证据。两道证据护栏检查分析师笔记与综合报告，发现无支撑论断占比从笔记的 2.1% 升至报告的 10.6%，揭示综合阶段的放大效应。确定性规则将委员会简报转为组合权重，保证可追溯。在 2025 年 15 只欧洲大盘股 52 周回测中，净收益 58.03% 优于动量基准 34.18%，全层 LLM 推理成本约 21.91 欧元，每份简报约 0.03 欧元。

#### 73. [Compress Any LLM 3x in One Click, Near-Lossless, vLLM Successor](https://github.com/NeuraCryption/SPECTRA_NEURACRYPTION) （一键将任意 LLM 压缩 3 倍：近乎无损，vLLM 继任者？）
- **来源**: HN 5 pts | **方向**: 低比特量化与精度优化 | **评分**: 3.37
- **内容介绍**: 该 Hacker News 讨论帖宣称可一键将任意 LLM 压缩 3 倍且近乎无损，并自称为 vLLM 的继任者。但帖子仅有 5 分且无评论，缺乏具体技术细节、量化方法、精度验证数据或吞吐提升证据，信息量极低，无法评估其真实工程价值。
