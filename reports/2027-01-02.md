# InferPulse 推理 Infra 每日雷达报告 (2027-01-02)

- **检索时间窗口**: `2026-12-31T10:00:00+08:00` 至 `2027-01-02T10:00:00+08:00`
- **全量相关收录**: 34 篇 | **深度精读讲解**: 4 篇

---

## 一、48 小时推理 Infra 热点全景导读

# 48 小时推理 Infra 热点全景导读（2026-12-31 ~ 2027-01-02）

**风向一：Prefill 从"全量计算"走向"按需计算"。** 本期最集中的突破在 prefill 阶段的计算削减。HyBridge（8.8）针对混合线性注意力模型提出全注意力层共享 KV、线性层独立重写状态的早退 prefill，1M 上下文加速 1.95×、服务吞吐 1.83×，是本期最具系统影响力的工作；C3P（8.3）从 logits 反向追踪依赖锥，证明局部注意力解码器可精确跳过无效计算，Mistral-7B prefill 延迟降 10.6%。两者共同指向一个判断：prefill 的冗余正在被结构化地识别和消除。

**风向二：低比特量化进入"内核级精调"阶段。** llama.cpp 连续两个版本（b13894/b13887）围绕 MXFP4 的 32 位对齐加载与 HIP/CUDA get_rows 线程映射做底层优化；MXFP4-BP211（8.7）以渐进位平面布局实现按请求 2/3/4 bit 切换，快速模式在 GB300 上达 1.94× 加速。量化竞争已从算法层下沉到访存与解包原语。

**风向三：投机解码与循环模型的服务化。** DLeap（8.5）用条件上下文检索重构块并行草稿，DChord（8.1）针对结构化生成消除模式决定 token 的无效拒绝；LoopDive（8.0）、PassFlow（7.8）、ReCast（8.0）则集中攻克循环 Transformer 的跨深度投机与服务调度，LoopDive 将几何平均加速从 7.32× 推至 8.80×。

**值得留意的边缘信号：** PanAgretti（8.8）的面板级光学互连架构、Tangra（8.5）的 AFD 双向激活压缩，以及 EntroMCU 对 MCU 上 100M+ 参数模型的可行性探索，分别代表互连、分离式服务与超低功耗端侧三条长线方向。

---

## 二、精选高价值论文与技术博客深度讲解 (4 篇)

### 精读 1：llama.cpp b13894：CUDA 上 MXFP4 的 32 位对齐加载与 AMD 配置调优
- **英文原标题**: [ggml-org/llama.cpp Release] b13894
- **来源 / 类型**: GitHub (ggml-org/llama.cpp) (release) | **细分方向**: 低比特量化与精度优化
- **综合评分**: 7.51 (AI 价值分: 7.8 / 热度分: 6.7)
- **原文链接**: https://github.com/ggml-org/llama.cpp/releases/tag/b13894

# 深度阅读与详细讲解报告：llama.cpp b13894

> **说明**：该 Release 页面正文为 GitHub 自动生成的构建产物清单，真正的技术内容集中在 PR 标题与提交说明（commit message）中。本报告将基于这些提交说明、llama.cpp 的 CUDA 后端架构（`ggml-cuda`）以及 MXFP4 量化格式的公开规范，进行机制级拆解与工程推演。凡属推断而非原文直述之处，均会明确标注。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：b13894 是一次**面向 MXFP4 量化内核的底层访存与架构特化调优**——在 CUDA 上把 MXFP4 权重加载从零散字节/16-bit 访问升级为**对齐的 32-bit 向量化加载（配合 `__ldg` 只读缓存路径）**，同时**把 AMD/HIP 的 MXFP4 MMVQ/MMQ 配置回退到 `vdr=2` 并恢复 master 的 tile loader**，避免 HIP 占用率（occupancy）回退与 prefill 变慢；并新增 Vega 20（RDNA1）与 RDNA3/4、CDNA1 的 MMVQ 调优参数。

**解决的核心问题**：
- MXFP4 权重在 `MMVQ`（矩阵-向量量化乘，对应 decode 阶段）与 `MMQ`（矩阵-矩阵量化乘，对应 prefill/batch 阶段）中，加载路径未充分利用 32-bit 对齐访存，导致指令数偏多、访存事务效率低。
- 同一套"对齐 32-bit tile loader"被误用到 HIP 后端，造成 AMD GPU 上寄存器压力上升、occupancy 下降、prefill 变慢。

**核心创新手段**：
1. CUDA 侧：`ggml_cuda_load_mxfp4_block` 改为**五次对齐 32-bit 权重加载**，并使用 `__ldg`（只读数据缓存路径）。
2. HIP 侧：**架构分流**——CUDA 用新 loader，HIP 恢复旧 loader body，避免跨厂商"一刀切"。
3. 配置调优：AMD MXFP4 MMVQ 的 `vdr`（vector/row 相关分块参数）回到 `vdr=2`；Vega 20 上 dense `N=2–8` 采用 **one wave + VDR=4**。

**硬核收益**：原文未给出具体吞吐/TTFT/TPOT 数字（Release note 性质），但明确给出了**定性收益与回退规避**：CUDA 侧访存指令数与事务效率改善；HIP 侧避免 occupancy regression 与 prefill slowdown。**注意**：本报告不会编造具体加速比数字，凡涉及量化收益处均标注为"推断"。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 MXFP4 的格式约束决定了访存粒度

MXFP4（Microscaling FP4，OCP 规范）的核心结构是：**每 32 个 4-bit 元素共享一个 8-bit E8M0 缩放因子（scale）**。即一个 block 的物理布局大致为：

$$
\text{block} = \underbrace{s}_{\text{1 byte, E8M0}} \;+\; \underbrace{32 \times 4\text{bit}}_{\text{16 bytes}}
$$

一个 block 共 **17 字节**，这带来一个非常"反直觉"的工程麻烦：**17 不是 2 的幂，也不是 4 的倍数**。如果按 block 顺序紧凑排布，相邻 block 的起始地址会不断错位，导致：

- 无法保证 32-bit（4 字节）对齐；
- 编译器难以把加载合并成 `LDG.E.32` / `LDG.E.128` 这类宽访存指令；
- 只能退化为 8-bit 或 16-bit 加载，**指令发射数（instruction issue）成倍增加**。

在 **decode 阶段（MMVQ）**，这是典型的 **Memory-bound** 场景：每个 token 都要把整个权重矩阵从 HBM 读一遍，算术强度极低。此时瓶颈不在 FMA 吞吐，而在：

$$
\text{有效带宽利用率} = \frac{\text{有用字节数}}{\text{发射的访存事务数} \times \text{事务粒度}}
$$

零散加载会让每个 warp 发出更多 load 指令、产生更多 L1/L2 sector 请求，直接压低有效带宽。**这就是"对齐 32-bit 加载"的价值所在**：把 5 次 32-bit 加载覆盖一个 block 的 16 字节权重（$5 \times 4 = 20 \ge 16$，含边界冗余），用少量宽指令替代大量窄指令。

### 2.2 为什么之前的方法不够好

- **旧路径**：MXFP4 的 block 加载按字节/半字逐段读取，指令数多、地址计算开销大，且未走 `__ldg` 只读缓存路径（权重是只读的，走 texture/read-only cache 可减少 L1 污染、提升命中）。
- **跨厂商误用**：新 loader 假设了 CUDA 的寄存器与调度特性。HIP（AMD）的 wavefront 宽度（64 for CDNA，32/64 for RDNA）与寄存器文件组织不同，**更宽的向量加载会显著抬高寄存器占用**，进而压低 occupancy——在 prefill（MMQ，Compute/带宽混合受限）阶段表现为明显变慢。
- **配置未分架构**：MXFP4 MMVQ 的 `vdr` 参数（决定每个线程处理的行/向量分块方式）在 AMD 上沿用 CUDA 调优值，导致 wave 利用率不佳。

### 2.3 瓶颈归类总结

| 阶段 | 内核 | 瓶颈类型 | 本 PR 的针对性 |
|---|---|---|---|
| Decode | MMVQ | Memory-bound（HBM 带宽 + 访存指令数） | 对齐 32-bit 加载 + `__ldg` |
| Prefill | MMQ | 混合受限（tile 加载 + 寄存器/occupancy） | CUDA 用新 loader，HIP 回退旧 loader |
| AMD 全阶段 | MMVQ/MMQ | Occupancy / wave 利用率 | `vdr=2` 回退、Vega20 `VDR=4` + one wave |

---

## 3. 核心架构与关键技术深潜 (How It Works — 重点详讲)

### 3.1 `ggml_cuda_load_mxfp4_block`：对齐 32-bit 加载的机制

提交说明明确写道：

> - add in-bounds comment in `ggml_cuda_load_mxfp4_block`
> - use `__ldg` for the five aligned 32-bit weight loads

**机制拆解（推断 + 规范推演）**：

一个 MXFP4 block 含 16 字节权重（32 个 4-bit）+ 1 字节 scale。为了用 32-bit 对齐加载覆盖这 16 字节，需要 **4 次 32-bit 加载**即可覆盖 16 字节；提交中用了 **5 次**，说明实现采用了**带重叠/带边界余量的加载策略**——即从对齐基址起连续读 5 个 32-bit word（20 字节），再在寄存器内做位移与掩码，提取出 16 字节有效权重与 1 字节 scale。

伪代码示意（推断）：

```cuda
// 假设 block 起始地址已按 4 字节对齐（由量化布局保证）
const uint32_t* p = reinterpret_cast<const uint32_t*>(block_ptr);
uint32_t w0 = __ldg(p + 0);
uint32_t w1 = __ldg(p + 1);
uint32_t w2 = __ldg(p + 2);
uint32_t w3 = __ldg(p + 3);
uint32_t w4 = __ldg(p + 4);   // 覆盖 scale 字节 + 边界余量
// 通过移位/掩码重组出 32 个 4-bit 值与 E8M0 scale
```

**为什么是 5 次而不是 4 次？** 因为 scale 字节位于 block 的特定偏移，且 17 字节的 block 在内存中若按 4 字节对齐排布，scale 可能落在第 5 个 word 内。多读一个 word 换取**完全对齐、无分支、无逐字节处理**的加载路径，是典型的"用少量冗余带宽换指令效率"的权衡。

**`__ldg` 的作用**：`__ldg` 走只读数据缓存（read-only data cache / texture path），对权重这种**只读、流式、低复用**的数据：
- 避免污染 L1 数据缓存（L1 留给激活/中间结果）；
- 在部分架构上提供更高的只读带宽与更低的延迟。

**in-bounds 注释的意义**：提交特意加了"in-bounds comment"，说明第 5 次加载可能**越过 block 末尾**，需要论证其仍在合法分配范围内（例如量化张量末尾有 padding，或加载发生在 tile 边界内）。这是向量化加载最常见的正确性风险点——**越界读在 GPU 上通常不崩溃但可能读到垃圾或触发 sanitizer 报错**，因此必须显式论证。

### 3.2 MMVQ 与 MMQ 两条路径的差异化处理

- **MMVQ（Matrix-Vector Quantized）**：decode 阶段，`N=1`（或小 batch）。每个线程负责若干输出行，权重按 block 流式读取。此处对齐加载收益最大，因为**访存指令数直接决定吞吐**。
- **MMQ（Matrix-Matrix Quantized）**：prefill 阶段，`N` 较大。采用 **tile loader**（把权重与激活分块载入 shared memory / 寄存器），受寄存器压力与 occupancy 约束更强。

提交说明：

> The aligned 32-bit MXFP4 tile loader is meant for CUDA only. Restore the previous loader body for HIP in both MXFP4 MMQ tile loaders to avoid the HIP occupancy regression and prefill slowdown.

**关键设计决策**：**同一份代码，按后端编译期分流**。CUDA 编译路径启用新 tile loader；HIP 编译路径保留旧 loader body。这是"**架构特化（architecture specialization）**"的典型做法——不追求跨厂商统一，而是承认硬件差异，用 `#ifdef` 或模板特化隔离。

### 3.3 AMD 配置调优：`vdr` 与 wave 调度

提交说明：

> - cuda : keep AMD MXFP4 MMVQ configs at vdr=2
> - restore AMD/HIP MMVQ configs for MXFP4 back to vdr=2
> - Tune RDNA3/4 and CDNA1
> - ggml-cuda : tune MXFP4 MMVQ for Vega 20 — Use one wave and VDR=4 for dense N=2-8. Four-row blocks require #36164.

**`vdr` 是什么（推断）**：在 llama.cpp 的 MMVQ 内核中，`vdr`（vector/row divisor 或 vec_dot_rows 相关参数）控制**每个线程块/线程处理的行数与向量化宽度**。它直接影响：
- 每个线程的寄存器占用；
- 每个 wave 能容纳的线程块数（occupancy）；
- 权重加载的合并度。

**为什么 AMD 要回到 `vdr=2`**：AMD wavefront 更宽（CDNA 64 lanes），若 `vdr` 过大，单线程寄存器需求上升，导致每 CU 可驻留 wave 数下降，occupancy 崩塌。`vdr=2` 是经验上在 AMD 上平衡"向量化收益"与"occupancy"的甜点。

**Vega 20（RDNA1/gfx906 系）的特殊调优**：
- **one wave**：限制每个 block 只用 1 个 wave，减少同步与调度开销，适合小 `N`（dense `N=2–8`）场景；
- **VDR=4**：在 one wave 前提下提高每线程向量化度，弥补 wave 数少的并行度损失；
- **"Four-row blocks require #36164"**：说明四行分块（four-row block）依赖另一个 PR（#36164）的前置改动，本 PR 只覆盖 `N=2–8` 的 dense 路径。这体现了**变更的依赖管理与灰度**——不强行合并未就绪的优化。

### 3.4 整体执行流程（decode 路径）

```
Token 输入
  → 激活量化/准备
  → MMVQ kernel 启动（按架构选择 vdr / wave 配置）
      → 每个线程：循环读取 MXFP4 block
          → ggml_cuda_load_mxfp4_block（CUDA: 5×__ldg 32-bit；HIP: 旧路径）
          → 解包 4-bit → 与激活做点积 → 累加
      → 写回输出
  → 下一层
```

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**重要声明**：本 Release 页面**未包含任何 benchmark 数字、硬件型号表或消融实验数据**。以下为基于提交说明的**定性评估与推断**，不构成实测结论。

### 4.1 可确认的评估结论（来自 commit message）

| 变更 | 预期效果 | 证据强度 |
|---|---|---|
| CUDA 对齐 32-bit 加载 + `__ldg` | 减少访存指令数、提升只读缓存效率 | 提交明确声明，无数字 |
| HIP 恢复旧 MMQ tile loader | **避免 occupancy regression 与 prefill slowdown** | 提交明确声明"avoid"，说明此前已观测到回退 |
| AMD MMVQ `vdr=2` | 恢复/保持 occupancy | 提交明确"restore back to vdr=2" |
| Vega 20 one wave + VDR=4（N=2–8） | 小 batch dense 场景调优 | 提交明确，依赖 #36164 |

### 4.2 消融逻辑（推断）

从提交结构可反推其**消融维度**：
1. **加载方式**：对齐 32-bit vs 旧窄加载 → 影响 MMVQ/MMQ 指令效率；
2. **后端分流**：CUDA 新 loader vs HIP 旧 loader → 影响 AMD occupancy；
3. **配置参数**：`vdr=2` vs `vdr=4`、one wave vs 多 wave → 影响 wave 利用率；
4. **N 维度**：dense `N=2–8` 单独调优，说明**小 batch 是 MXFP4 在 AMD 上的关键负载**。

### 4.3 构建产物覆盖（原文清单）

Release 覆盖极广的构建矩阵：macOS arm64（含 KleidiAI）、iOS XCFramework、Linux x64/arm64/s390x（CPU/Vulkan/CUDA 12/13/ROCm 10.0/OpenVINO/SYCL）、Snapdragon（CPU/Adreno/Hexagon）、Android、Windows（CPU/CUDA/Vulkan/OpenCL）、openEuler（310p/910b ACL Graph）。**注意**：`Ubuntu x64 (ROCm 10.0)` 标记为 **DISABLED**，而 Windows ROCm 10.0 可用——说明 ROCm 构建在部分平台存在 CI 问题，这与本 PR 的 AMD 调优形成呼应（AMD 路径仍在积极维护但构建稳定性有波动）。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **本地/边缘推理**：llama.cpp 的核心场景，MXFP4 用于在消费级 GPU（含 AMD RDNA、Vega、CDNA）上以低显存跑大模型。
- **Decode 主导的交互式推理**：MMVQ 对齐加载直接受益于 memory-bound 场景。
- **小 batch（N=2–8）dense 负载**：Vega 20 调优明确针对此区间。
- **多厂商部署**：需要在 NVIDIA 与 AMD 上同时提供 MXFP4 支持的推理服务。

### 5.2 潜在代价与局限性

1. **冗余加载**：5 次 32-bit 加载覆盖 16 字节，存在约 25% 的冗余字节读取（20 vs 16）。在带宽极度紧张时，这可能抵消指令数下降的收益——**需要实测权衡**。
2. **越界读风险**：依赖 in-bounds 论证与张量 padding，若量化布局变更或边界处理不当，可能触发越界访问。
3. **架构分叉维护成本**：CUDA/HIP 两套 loader body 增加代码维护负担，未来优化需双路径同步。
4. **配置硬编码**：`vdr=2`、`VDR=4`、one wave 等为经验值，**泛化性有限**，新架构（如 RDNA4 新卡、CDNA4）需重新调优。
5. **依赖未合并 PR**：four-row block 依赖 #36164，说明当前优化是**不完整的增量**。
6. **无公开 benchmark**：无法量化收益，工程决策需自行 A/B 测试。

### 5.3 给推理 Infra 工程师的启发

1. **量化格式的物理布局决定内核上限**：MXFP4 的 17 字节 block 是"对齐噩梦"。设计量化格式时，**优先考虑 block 大小与对齐的兼容性**（如 padding 到 20/32 字节），可从根本上简化内核。
2. **向量化加载是 memory-bound 内核的第一杠杆**：用 `__ldg` + 32-bit/128-bit 对齐加载替代窄加载，是低成本高回报的优化范式。
3. **跨厂商必须架构特化，而非统一抽象**：CUDA 与 HIP 的寄存器/occupancy 特性差异巨大，"一套 loader 打天下"往往导致一方回退。**用编译期分流 + 独立调优表**是务实选择。
4. **配置参数（vdr/wave）应做成按架构查表**：把 `vdr`、wave 数、tile 大小做成 per-arch 配置表，便于灰度与回滚。
5. **变更要带"回退护栏"**：本 PR 明确"restore previous loader for HIP to avoid regression"，体现了**性能回退优先于新特性**的工程纪律——这在推理 Infra 中至关重要，因为一次 occupancy 回退可能让线上 prefill 延迟翻倍。
6. **小 batch 是量化内核的独立调优维度**：`N=2–8` 单独调优说明 batch 维度不能一概而论，**应按 N 区间维护内核配置**。

---

### 附：关键术语速查

| 术语 | 含义 |
|---|---|
| MXFP4 | OCP Microscaling FP4，32 元素共享 1 个 E8M0 scale，block=17 字节 |
| MMVQ | 量化矩阵-向量乘，decode 阶段内核 |
| MMQ | 量化矩阵-矩阵乘，prefill/batch 阶段内核 |
| `vdr` | MMVQ 中控制行/向量分块的调优参数（推断） |
| `__ldg` | CUDA 只读数据缓存加载指令 |
| occupancy | GPU 上每 SM/CU 可驻留的 warp/wave 数，决定延迟隐藏能力 |
| one wave | 每线程块仅 1 个 wave，减少调度开销 |

> **总结**：b13894 不是架构级突破，而是一次**高质量的底层内核工程迭代**——它展示了推理 Infra 优化的真实日常：对齐访存、只读缓存、跨厂商分流、按架构调参、以及"宁可回退也不引入性能回退"的纪律。这些细节虽小，却直接决定 MXFP4 在异构 GPU 上的实际可用性。

---

### 精读 2：共享缓存、重写状态：混合线性注意力 LLM 的早退 Prefill
- **英文原标题**: Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid Linear-Attention LLMs
- **来源 / 类型**: arXiv (paper) | **细分方向**: KV Cache 与长上下文优化
- **综合评分**: 7.42 (AI 价值分: 8.8 / 热度分: 3.5)
- **原文链接**: https://arxiv.org/abs/2612.50393

# 深度阅读报告：Share the Cache, Rewrite the State — 混合线性注意力 LLM 的早退 Prefill

> **论文**：*Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid Linear-Attention LLMs*（arXiv:2612.50393）
> **作者**：Yunjia Xi, Di Yin, Qiang Lin
> **一句话定位**：首个面向混合线性注意力架构的**精确早退 Prefill** 方案，通过"全注意力层共享 KV Cache + 线性注意力层独立重写状态"的非对称设计，在 SGLang 中实现 1M 上下文 **1.95× Prefill 加速**与 **1.83× 在线吞吐提升**，同时 KV Cache 减半、语言建模质量不降反升。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**核心问题**：混合线性注意力模型（Jamba、MiniMax-01、Kimi Linear、Qwen3-Next 等）用线性注意力层压缩历史上下文，大幅削减了 Decode 阶段的 KV Cache 显存与带宽，但 **Prefill 阶段仍然要把每一个 prompt token 顺序送过全部 $L$ 层**。在"长 prompt + 短 completion"的 Agentic / RAG / 长文档 QA 负载下，TTFT 与吞吐完全由 Prefill 主导，长上下文 Prefill 算力依然昂贵。

**核心创新**：作者发现了一个**结构性不对称**——全注意力层的 KV Cache 可以跨层共享（因为双线性读出允许把 KV 差异吸收进 query/output 投影），而线性注意力层的循环状态**必须重写**（因为带衰减的状态是有损压缩，读出端无法恢复被丢弃的信息）。据此提出 **HyBridge**：在网络深度 $s = L/2$ 处设分裂点，上半部分所有全注意力层共享分裂点前最后一个全注意力层 $m$ 的 KV Cache（**Share the Cache**），所有线性注意力层则从分裂点隐状态 $H_s$ 独立重写各自的循环状态（**Rewrite the State**）。Prefill 时上半部分对前缀 token 只做状态写入，仅最后一个 token 走完整前向——数学上与完整前向**严格等价**。

**硬核收益**：
- **Prefill 加速**：9B 模型单请求 Prefill 在 16K 时 1.67×，256K 时 1.93×，**1M 时 1.95×**（理论 FLOPs 上界 1.99×）；1B 模型 1M 时 1.91×。
- **在线服务吞吐**：等 KV 显存预算下（KV 减半 → 并发翻倍），64K 输入/256 输出、Poisson 到达，饱和吞吐从 0.51 → 0.94 req/s，**1.83×**；1.0 req/s 负载下中位 TTFT 从 17.9s 降至 1.4s。
- **质量**：1B–9B 四个规模上，等算力对比（iso-compute）持续获得 **6–8% 预训练算力节省**（compute efficiency 1.065×–1.083×），10 个通用基准与长上下文评测持平或更优，并扩展到 32B。
- **显存**：KV Cache 直接减半（2B 因层布局特殊为 60% 削减），Decode FLOPs 不变，512K–1M 时单步 Decode 还因 KV 读带宽减半而快 5–14%。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 混合线性注意力模型的 Prefill 瓶颈

混合架构（如 Kimi Linear 的 3 KDA + 1 NoPE MLA 重复模式）把大部分层换成线性注意力/状态空间层，将前缀压缩为固定尺寸状态 $S_t^{(l)} \in \mathbb{R}^{d_k \times d_v}$，实现线性单层计算与常数显存。但这只优化了 **Decode**：Prefill 阶段每个 token 仍要穿过全部 $L$ 层，其中下半部分的全注意力层是 $O(T^2)$ 复杂度，长上下文下 Prefill 算力成为绝对瓶颈。

### 2.2 为什么已有的跨层缓存共享方案迁移不过来

早退 Prefill 的核心思想是：Decode 只需要每层的最终缓存 + 最后一个 prompt token 的输出分布；如果上层缓存只依赖某个中间隐状态，那么非末尾 token 可以在分裂点提前退出。已有工作分两类：

- **共享型**（YOCO、CLA）：上层直接复用下层 KV 张量。扩展到混合模型时，自然做法是**连线性状态也共享**——但实验显示这显著劣化语言建模质量（1B 续训 loss 差 +0.0061）。
- **桥接型**（HySparse2、SwiftKV、DeepSeek-V4.1-Flash）：从中间隐状态 $H_s$ 重新投影上层 KV。HySparse2 的自然扩展虽能重写线性状态，但保留了上层线性层的 **query 侧因果短卷积**（kernel $K=4$），使最后一个 token 的 query 依赖前 $K-1$ 个 token 的上层输出，**阻断了单 token 早退**；DeepSeek-V4.1-Flash 的 bounded replay 只重算尾部 128 token，引入近似误差（loss 差 +0.0122）。

**关键洞察（论文的理论基石）**：两种层族的读写机制存在本质差异。

- **全注意力**：缓存条目 $c_j^{(l)} = W_C^{(l)} x_j$，读出是双线性形式
  $$o_t^{(l)} = W_O^{(l)} \sum_{j \le t} \mathrm{softmax}_j\!\left(\frac{q_t^{(l)\top} k_j^{(l)}}{\sqrt{d_k}}\right) v_j^{(l)}$$
  若目标层需要的 KV 是源层缓存的线性变换 $k_j^{(l)} = M k_j^{(m)},\ v_j^{(l)} = N v_j^{(m)}$，则令 $W_Q' = M^\top W_Q^{(l)}$、$W_O' = W_O^{(l)} N$，由恒等式 $q^\top M k = (M^\top q)^\top k$，**任何缓存侧的线性差异都能无损转移到 query/output 投影**（Proposition 1，RoPE 下需 $M$ 与旋转矩阵可交换，即逐频率缩放旋转；混合模型的全注意力层常用 NoPE，天然规避此限制）。
- **线性注意力**：以 Gated DeltaNet / KDA 的门控 delta 规则为代表
  $$S_t^{(l)} = (I - \beta_t k_t k_t^\top)\,\mathrm{Diag}(\alpha_t)\,S_{t-1}^{(l)} + \beta_t k_t v_t^\top,\qquad o_t^{(l)} = W_O^{(l)} S_t^{(l)\top} q_t$$
  一旦引入衰减 $\alpha_t$，即使两层写入完全相同的 $k_t, v_t$，只要衰减率不同，就存在两条输入序列产生**相同的 $S_T^{(m)}$ 却不同的 $S_T^{(l)}$**（Proposition 2 构造性证明：扰动位置 $t, t'$ 的 value 使源状态变化相消，而目标状态因 $w_t^{(l)} w_{t'}^{(m)} - w_{t'}^{(l)} w_t^{(m)} \neq 0$ 产生非零偏移）。这是**信息论瓶颈**：写入时已丢弃的历史区分无法在读出端用任何（线性或非线性）映射恢复。

因此：**全注意力缓存可共享，线性状态必须重写**。这正是 HyBridge 两条规则的由来。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 一条分裂点，两条规则

设总层数 $L$，分裂点 $s = L/2$（默认），$m = \max\{l \in \mathcal{A} : l < s\}$ 为分裂点前最后一个全注意力层。对 $l \ge s$ 的上半部分，**只改缓存的写入方式**，每层的 query、残差流、FFN/MoE 仍基于自身隐状态 $H_l$ 正常计算：

**规则一：Share the Cache（全注意力层）**。上层全注意力层 $l \in \mathcal{A}, l \ge s$ 省略自己的 K/V 投影，直接读层 $m$ 的 KV Cache，保留自己的 query/output 投影：
$$o_t^{(l)} = W_O^{(l)} \sum_{j \le t} \mathrm{softmax}_j\!\left(\frac{q_t^{(l)\top} k_j^{(m)}}{\sqrt{d_k}}\right) v_j^{(m)},\qquad q_t^{(l)} = W_Q^{(l)} x_t^{(l)}$$

**规则二：Rewrite the State（线性注意力层）**。上层线性层 $l \in \mathcal{R}, l \ge s$ 把写入输入从 $H_l$ 换成 $H_s$：对 $x_{t-K+1:t}^{(s)}$ 施加本层 RMSNorm、写入投影与 $K$-tap 因果短卷积 $\phi_l$ 得到写参数 $\omega_t^{(l)} = (k_t^{(l)}, v_t^{(l)}, \alpha_t^{(l)}, \beta_t^{(l)})$，递归自己的状态 $S_t^{(l)} = U(S_{t-1}^{(l)}; \omega_t^{(l)})$，但读出仍用自身残差输入 $x_t^{(l)}$ 的 query：
$$o_t^{(l)} = W_O^{(l)} S_t^{(l)\top} q_t^{(l)},\qquad q_t^{(l)} = W_Q^{(l)} x_t^{(l)}$$

**关键细节：移除上半部分的 query 侧短卷积**。现代线性层（Mamba2、DeltaNet、Gated DeltaNet、KDA）在 Q/K/V 投影后都有 kernel $K=4$ 的因果短卷积：
$$q_t^{(l)} = \mathrm{SiLU}\!\left(\sum_{i=0}^{K-1} w_i^{(l)} \odot W_Q^{(l)} x_{t-i}^{(l)}\right)$$
K/V 侧短卷积无碍早退（它们作用于 $\mathrm{Norm}_l(H_s)$ 的投影，而 $H_s$ 的所有位置已由下半部分算完）；但 **query 侧短卷积把最后一个 token 的 query 耦合到前 $K-1$ 个 token 的上层输入**，破坏单 token 早退。HyBridge 仅在上半部分线性层去掉 query 短卷积（$q_t^{(l)} = W_Q^{(l)} x_t^{(l)}$），保留全部 K/V 短卷积与下半部分完整架构。消融显示这不降质、反而略降 loss。

由此，对 $l \ge s$，每层缓存（含最终线性状态 $S_T^{(l)}$ 与 K/V 短卷积状态）**纯粹依赖下半部分表示**：
$$(K^{(m)}, V^{(m)}) = F_m(H_m),\qquad S_T^{(l)} = G_l(H_s)\ \text{for } l \in \mathcal{R}, l \ge s$$
与 $s$ 以上的中间 token 隐状态零依赖。训练时每层仍执行完整前向、**无 stop-gradient**：上层全注意力层的梯度回流到层 $m$ 的 KV Cache，上层线性层的写入梯度直接回流到 $H_s$——两条梯度通路共同塑造"下半部分集中长程记忆、上半部分接近纯缓存构造"的分工。因此 HyBridge 是**端到端预训练架构**而非推理期近似，训练 FLOPs 还略降（0.6–0.9%）。

### 3.2 推理引擎实现（SGLang 三阶段流水线）

把算力节省转化为墙钟延迟，需解决三个系统挑战：现有引擎假设每层处理全部 token 且独占缓存；跳过上层后剩余算子小而串行，CPU launch 开销成瓶颈；需兼容 prefix caching、chunked prefill、CUDA graphs。实现如下：

**三阶段 Prefill**：
- **Stage 1**：前 $s$ 层处理全部 $T$ 个 token，填充下半缓存，产出 $H_s$（与 Vanilla 相同）。
- **Stage 2**：构造上半缓存而不算中间层输出。共享的全注意力层直接跳过；重写的线性层从 $H_s$ 算写参数并直接递归到最终状态 $S_T^{(l)}$。
- **Stage 3**：仅最后一个 token 穿过上半部分，计算上等价于一次 Decode step——线性层从已更新的最终状态读出，全注意力层用 absorbed MLA decoding 对层 $m$ 的完整 KV Cache 调 decode kernel。

上半 Prefill 成本从"$T$ token × $(L-s)$ 层"降为"线性层状态写入 + 单 token × $(L-s)$ 层"，$s=L/2$ 时总 FLOPs 逼近一半，理论上界接近 2×。

**缓存管理**：KV 池只为非共享全注意力层分配，每 token KV 显存减半，Decode FLOPs 不变。prefix cache 命中时上层线性层直接从缓存最终状态续递归；chunked prefill 对每个 chunk 顺序执行三阶段。

**批量跨层状态写入（Stage 2 的核心优化）**：Vanilla 上层有严格深度串行依赖，而 HyBridge 所有重写线性层都只依赖同一个 $H_s$——**解锁了跨层并行**。实现上预分配沿 head 维布局的连续 buffer，各层写投影直接写入自己的列切片（免拼接拷贝），把所有重写 head 视为一个更宽的层，将其因果短卷积与 chunked 状态递归**融合为单次 batched kernel 调用**。且 Stage 2 无需中间读出，递归 kernel 只写回最终状态，省去逐位置输出计算与访存。（把各层写投影合并成一个大 GEMM 实测更慢，故放弃。）

**CUDA Graphs 与小算子融合**：Stage 2 批量化后，短 prompt 延迟受限于 Stage 3 小算子的 CPU launch 开销。将整个早退 Prefill 路径捕获进 prefill CUDA graph：Stage 3 行数随 batch 动态变化，故把最终 token batch padding 到固定行数，序列索引在 graph 外固定设备内存更新，gather/scatter 在 graph 内完成，使单个 graph 服务任意序列长度与 batch 组合。进一步融合 Stage 3 相邻小算子（线性层状态读出、对 $H_s$ 的共享源 multi-RMSNorm、MoE 路由）。

**数值等价性**：早退 Prefill 与完整前向数学严格等价，实测差异与 bf16 舍入噪声同量级；需要非末尾位置输出（如 prompt log-prob）的请求自动回退完整前向。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**硬件与设置**：单 GPU（SGLang，prefill CUDA graphs + 16K chunked prefill，真实无共享前缀 prompt）。模型为 4 层重复混合 MoE 模式（3 KDA + 1 NoPE MLA，MLA 带输出门控与低秩压缩，KDA 用 $K=4$ 短卷积、全秩通道衰减门、输出门；MoE 128 路由专家 + 8 激活 + 1 共享 SwiGLU 专家），规模 1B/2B/4B/9B（层数 16/20/24/32，总参 1.24B–8.89B，激活 0.12B–0.95B），另扩展 32B。Vanilla 与 HyBridge 同数据、同顺序、同优化器（Muon，5% warmup），主实验 TPP=200，消融用 1B 训至 TPP≈440（90B token）。

**推理速度（9B）**：
- 单请求 Prefill 加速随上下文单调逼近理论 FLOPs 上界：16K 1.67×（上界 1.78×）→ 256K 1.93×（1.95×）→ **1M 1.95×（1.99×）**；1B 从 1.46× 升至 1.91×。原因：剩余上半写入/递归/单 token 前向仅线性增长，相对下半二次注意力在长上下文下占比缩小。
- 单步 Decode：256K 内与 Vanilla 持平，512K–1M 因 KV 读带宽减半快 5–14%。
- 在线服务（等 KV 显存预算，64K 输入/256 输出，Poisson 到达）：饱和吞吐 0.51 → 0.94 req/s（**1.83×**）；1.0 req/s 时中位 TTFT 17.9s → 1.4s。64 请求 64K 突发负载下结论一致。

**质量与 Scaling**：以 compute efficiency（匹配同 loss 所需算力比 $C_{\text{Vanilla}}/C_{\text{HyBridge}}$，用幂律 $L(t)=E+At^{-k}$ 拟合反演）衡量，1B–9B 四规模稳定在 **1.065×–1.083×**，即省 6–8% 预训练算力；log-log loss 曲线近乎平行，无大模型退化。9B 上 10 个通用基准与长上下文评测持平或更优，32B 延续一致增益。

**消融关键发现**（对应理论命题）：
- 联合从头训练下，**状态共享**相对 Vanilla 显著劣化 loss（+0.0061），验证 Proposition 2；
- **状态重写 + 全注意力 KV 共享**不仅 KV 减半，还略优于从 $H_s$ 逐层桥接 KV（−0.0140 vs −0.0098），验证 Proposition 1 的读出端吸收能力；
- 移除上层 query 短卷积不降质、略降 loss；
- 两条梯度通路（上层全注意力 → 层 $m$ KV；上层线性写入 → $H_s$）对质量均不可或缺。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

**适用场景**：最适合**长 prompt、短 completion** 的生产负载——Agentic 工具调用、RAG、长文档 QA、代码库理解等，且模型本身是混合线性注意力架构（Kimi Linear/K3、Qwen3-Next、MiniMax-01 类）。对纯全注意力模型，YOCO/CLA 类方案已覆盖；HyBridge 的价值在于填补混合架构的空白。等 KV 预算下并发翻倍 + Prefill 近 2× 加速的复合收益，在 Prefill 主导的在线服务中尤为可观。

**潜在代价与局限性**：
1. **必须从头联合预训练**（或至少大规模续训），无法直接后训练套用到已发布模型——这是最大的落地门槛；论文的 1B 续训实验（Appendix F）显示后训练迁移效果有限。
2. **架构约束**：需移除上层线性层的 query 侧短卷积；若全注意力层使用 RoPE，可吸收的线性映射受限于逐频率缩放旋转（混合模型常用 NoPE 规避）。
3. **分裂点固定** $s=L/2$，未探索自适应分裂点；2B 因层布局导致 KV 削减为 60% 而非 50%，说明收益依赖层排布。
4. **非末尾位置输出**（prompt log-prob 等）需回退完整前向，损失该请求的加速。
5. Stage 3 依赖 CUDA graph padding 与固定行数，短 prompt 场景收益有限（加速随长度增长）；合并写投影 GEMM 反而更慢，说明跨层批处理的收益边界需实测调优。

**给推理 Infra 工程师的启发**：
- **"读写分离"是分析缓存共享可行性的通用框架**：判断一个缓存能否跨层共享，看读出端是否具备可重参数化的双线性/线性结构；有损压缩状态（带衰减递归、量化摘要）必须保留独立写入路径。这一判据可推广到其他状态型架构（SSM、RWKV、线性 RNN）。
- **算法-系统协同设计**：HyBridge 的跨层并行（所有上层线性层只依赖 $H_s$）是算法结构直接解锁的系统优化机会——把深度串行依赖改造成宽度并行，再配合连续 buffer 布局、batched kernel、CUDA graph 固定形状捕获，是把理论 FLOPs 节省兑现为墙钟加速的完整链路。
- **精确等价优于近似**：早退 Prefill 保持数学等价（仅 bf16 舍入差异），避免了投机/近似方法的质量风险与验证复杂度，是生产系统更易接受的形态。
- **等显存预算评估口径**：KV 减半带来的并发翻倍与 Prefill 加速是乘性收益，做 serving benchmark 时应以等 KV 预算而非等 batch 对比，才能反映真实容量收益。

---

### 精读 3：Fenjue & Sharinga：面向极端单流与多并发 LLM 服务的双环可验证递归自改进
- **英文原标题**: Fenjue & Sharinga: Dual-Loop Verifiable Recursive Self-Improvement for Extreme Single-Stream and Multi-Concurrency LLM Serving
- **来源 / 类型**: arXiv (paper) | **细分方向**: 推理引擎与集群调度
- **综合评分**: 7.42 (AI 价值分: 8.8 / 热度分: 3.5)
- **原文链接**: https://arxiv.org/abs/2612.50314

# 深度阅读报告：Fenjue & Sharinga —— 面向极端单流与多并发的双环可验证递归自改进推理引擎

> **论文**：*Fenjue & Sharinga: Dual-Loop Verifiable Recursive Self-Improvement for Extreme Single-Stream and Multi-Concurrency LLM Serving*（Baidu Inc. Technical Report, Dec. 2026）
> **一句话定位**：在**零侵入 vanilla SGLang** 之上，用"硬件 PDL 接力 + 五分支 Device Burst Graph + 冻结骨干 DLoop 循环草稿 + 精确鸽巢 BlockAmax-Skip"四件套，把稀疏 MoE（DeepSeek-V4.1-Flash）的单流解码推到 1.4k–2.1k tok/s、950K 上下文 1.83k tok/s、BS=64 纯解码 14.3k–21.2k tok/s，同时把 TP4 能耗砍掉 9.2×；而整套 CUDA/SASS/引擎优化代码由**双环可验证递归自改进工厂（Fenjue + Sharinga）**自动合成，人类零行手写。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**核心问题**：生产推理长期被"集群吞吐账本"统治（$/M tokens），但 reasoning 长思维链与 agentic 串行工具调用让**单流解码延迟（TTFT/TPOT）与集群吞吐同等决定性**。现实部署却把"裸金属单流 runtime"（如 TileRT、Baseten deepseek-ultrafast）与"通用 serving 引擎"（vLLM/SGLang）割裂开——前者单流快但每 rank 吞吐密度悬崖高达 40–70×，后者通用但单流慢。

**核心创新手段**（四层叠加，全部 additive、default-off、0/40 基础层改动、ΔNLL=0.0）：

1. **硬件 PDL 接力（40 层）**：用 Programmatic Dependent Launch 把"专家 kernel 链"在 CUDA Graph 内串起来，实测 **0.73 μs/hop** 中位无插桩延迟，替代软件 barrier，并总结出三条"共驻留现场规则"（SMEM 共驻留上限、2-CTA/SM 驻留 + 侧流 SM 余量、热态截断）。
2. **五分支 Device Burst Graph + 冻结骨干 DLoop**：单个 device-side CUDA Graph Conditional WHILE 节点包住 K≤64 步草稿+验证，主机尾步归零（省 65–85 μs/step）；图内捕获 W4/W8/W12/W15 四个验证宽度 + 三层 draft 分支；DLoop 双轮循环草稿（7 micro-step × 2 轮 → 最多 14 槽，W=15），40 层基础权重严格冻结，只加载 additive draft overlay 与 L-BFGS 置信头。
3. **精确鸽巢 BlockAmax-Skip TopK-512**：Stage-1 顺带输出 1/8 大小的 block-max 数组，Stage-2 先扫 amax 定出第 512 名下界 τ₅₁₂，再 bit-exact 跳过所有 amax_b < τ₅₁₂ 的原始块 HBM 重读——**消除 87% 稀疏 indexer KV-score 读**，省 64–68 μs/step。
4. **恒定 P_TDP 下的 batch-gated 能量优先调度**：推导出 Power-Wall Reversal 判据 η_P < 1，在 BS=32–64 自动关闭 pre-attention fusion / Split-K / 整批 DLoop，改走能量优先的非融合 MoE + 独立 AllReduce。

**硬核收益数字**：
- 单流 BS=1 开放 chat/code：**1.4k–2.1k tok/s**（T=1.0，无损）；Fixed8k：**3.25k tok/s**；950K 上下文：**1.83k tok/s**。
- BS=64 纯解码：**14.3k–21.2k tok/s**；TP4 能耗降低 **9.2×**。
- 单流隔离图延迟：**2.274 ms (W8) / 2.716 ms (W15)**，比自家 Phase-II 独立 Rust PDL 原型在匹配宽度下快 **10%**（2.27 vs 2.53 ms），W15 vs W16 净快 ~0.35 ms。
- 自动化工厂：>1,500 个 GPU 候选、6 个模型家族、短中上下文 BS=1 bring-up 压缩到 **1.5–3 天**（全上下文+多 BS 矩阵 3–7 天），并**证伪 6 条死路**。

**一句话洞察**：这篇论文的真正贡献不是某个单点 kernel，而是把"**硅片物理定律（roofline / 关键路径定价 / 功率墙反转）→ 硬件原生 kernel 编排 → 不可腐蚀的自动验证闭环**"三者统一成一套可复用的工程方法论，并用它证明：**通用 Python/CUDA 框架（SGLang）可以在单流延迟上反超裸金属专用 runtime，同时不牺牲多并发与 1M 上下文**。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 目标模型与负载画像

DeepSeek-V4.1-Flash（基于 V3 演进）：**40 个异构稀疏 MoE 目标层**（零 dense FFN 块）、**384 个 FP4 routed experts（top-6 路由）+ 1 个 FP8 shared expert**、压缩稀疏 KV cache（带 sparse indexer 与 Engram hash lookup）、**3 层 MTP draft head**。两个冻结 checkpoint：1017（早期权重）与 1214（更新紧凑权重）。

单流解码速度服从直接比值：

$$\text{tok/s}=\frac{\mathbb{E}[C]}{\mathbb{E}[t_{\text{step}}]}$$

其中 $C$ 是每轮投机验证提交的 token 数，$t_{\text{step}}$ 是端到端墙钟步延迟（含草稿、通信、验证、接受、同步）。**要同时推高分子与压低分母，且不改变输出分布**，是全文的优化目标函数。

### 2.2 三层物理 Roofline：瓶颈到底卡在哪

论文给出 TP8 部署下的三层下界（Table 1），这是理解全文的钥匙：

**Tier 0A（串行化物理下界）**：

$$t_{\text{Tier0A}}=\frac{\sum_i B_i^{\text{unique}}}{B_{\text{peak}}}+N_{\text{sync}}\cdot\text{RTT}_{\text{peer}}+\frac{B_{\text{comm}}}{B_{\text{peer}}}$$

- 每步有 **N_sync = 93 次不可避免的 peer 同步**（主 AllReduce、draft AllReduce、rank 间 Markov draft-sampling 广播）。
- 评估结果：**0.85 ms (W8) / 1.11 ms (W16)**，仅占实测墙钟的 **33.3%**。
- 计入 0.90·B_peak 持续 HBM 效率 + Tensor-Core tile 对齐 → 0.94 / 1.24 ms（36.8%）。
- Tier 0B（加 38 层稀疏 KV、8 层 Indexer/TopK、MoE 写回）：1.11 / 1.48 ms。

**Tier 1（持久化 MegaKernel 架构极限）**：1.65–1.85 ms (W8) / 2.15–2.35 ms (W16)——**在硅片上被证伪**（Phase I 在 78 层 GLM-5.1 上发现 monolithic megakernel 的 occupancy 天花板：最坏情况寄存器+SMEM 占用迫使所有算子 1-CTA/SM）。

**Tier 2（逐算子 CUDA Graph 上限）**：2.25–2.40 ms (W8) / 2.75–2.95 ms (W16)，保留 ~10 kernels/layer。SGLang 实测 2.274 ms (W8) / 2.716 ms (W15 ≈ 2.80 ms 等效 W16)——**已经贴住 Tier 2 上限**。

**Width-8 完整瀑布（849 μs → 2,550 μs，缺口 +1,701 μs）**：

| 瀑布项 | 增量 | 占比 | 可约性 |
|---|---|---|---|
| Tier 0A 物理下界 | 849 μs | 33.3% | 不可约（HBM + 93 同步） |
| 实用 HBM (0.90 B_peak) + tile pad | +90 μs | 3.5% | 基本固定 |
| **450+ 串行 hop / spread / drain** | **+420 μs** | **16.5%** | **硬件 PDL (0.726 μs/hop) 胜软件 barrier** |
| **200 个小 dense GEMM (4–9 MB)** | **+510 μs** | **20.0%** | 部分可约（2-CTA/SM + panel fusion） |
| MoE gate-up/down + shared-expert 尾 | +260 μs | 10.2% | 部分可约（shared-first、sentinel、spin cleanup） |
| 38L 稀疏 attn + Idx/Comp/Engram | +200 μs | 7.8% | 部分可约（2-CTA/SM、2-wide FMA、async） |
| 3L draft + peer poll/verify 尾 | +221 μs | 8.7% | draft 162→208–212 μs（lock-free）+ comm 59 μs（HW multicast） |

**关键洞察**：近 **37%** 的墙钟来自 450+ 串行 kernel hop 与 200 个小 dense 投影——受 CTA launch spread、cluster reduction、epilogue drain 支配，**而非峰值带宽**。这就是为什么"继续压 HBM 读"收益有限，而"压 hop 与 launch 开销"收益巨大。

### 2.3 之前方法为什么不够好

- **持久化 MegaKernel（TileRT 路线）**：试图跨 40 层摊销 launch 开销，但寄存器/SMEM 最坏占用把 occupancy 锁死在 1-CTA/SM，反而丧失 2-CTA/SM 的延迟隐藏能力，且跨算子融合在硅片上被证伪（Tier 1 达不到）。
- **裸金属单流 runtime（Baseten deepseek-ultrafast 路线）**：单流快，但每 rank 吞吐密度悬崖 40–70×，只在交互 SLA 或 RL straggler 消除主导集群成本时才划算；且无法统一 BS=1→64 与 1M 上下文。
- **标准 SGLang / vLLM**：通用但单流慢——每步一次 host Python 调用、软件 barrier、无 PDL、无循环草稿、稀疏 indexer 全量重读 KV score。
- **朴素 PDL 启用**：论文明确指出"在异构 MoE 层上朴素开 PDL 常常零加速"，因为 SMEM 分区冲突会让硬件**静默串行化** launch。
- **朴素加宽投机（W24–W32）**：在稀疏 MoE 上撞上 ~4+ ms 带宽墙（见下节 U(W) 税）。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 两条稀疏 MoE 专属物理定律（决定一切设计）

**（a）活跃专家并集税 U(W)（模型固有）**

与 dense 模型"自助餐式"加宽验证（读同样权重）根本不同，384 专家 top-6 MoE 上每多验证一个 token 就激活部分不同专家：唯一 routed 专家并集从单 token 的 6 个 → **W8 约 26 个 → W16 约 44 个**。受控 Phase-II 曲线显示平均 **+79 μs/slot**，把 W24–W32 推入 ~4+ ms 带宽墙；而多流 batch 在 BS=32–64 时饱和 >300/384 专家。**结论**：单流循环草稿宽度上限被钉在 15–16；中等并发下"预算守恒的槽位捐赠"优于"无条件预算翻倍"。

**（b）离散 SM-Wave 量化台阶（调度相关）**

叠加在 U(W) 之上的是算子 grid 溢出到额外 SM wave 时的离散跳变。Phase-II 原型与早期 SGLang M1 上台阶落在 **W8→W12**（~112–116 μs/slot，而 W12 之后仅 ~28–42 μs/slot）。当最终 SGLang M3 恢复稀疏注意力的 2-CTA/SM occupancy 并把 W12 砍掉 ~289 μs 后，台阶**外移到 W12→W15**（~104 μs/slot），W8→W12 变便宜（~32 μs/slot）。**结论**：最优宽度路由必须在每个新 kernel 调度上**重新实测 t_w**。

宽度加权步模型：

$$\text{ms/step}=\sum_{w\in\{4,8,12,15\}}p_w t_w,\qquad \text{tok/s}=\frac{1000\,\mathbb{E}[C]}{\text{ms/step}}$$

这把"真实延迟压缩"与"沿宽度–接受率 Pareto 前沿的移动"分离开来。

### 3.2 关键路径定价定律（Critical-Path Pricing Law）

这是全文最反直觉、也最工程化的洞察。受控删除实验：

- 删除占**动态指令 30.3%** 的 spin loop → 只回收 **2.4%** 墙钟（转化比 **0.08**）。
- 重写占**stall-rate 超额 43.4%** 的 barrier → 墙钟**回退 +0.61 μs**，因为扰动调度延迟了下游关键路径生产者。

**定律**：在内存/张量/warp-specialized 流水线高度重叠的 GPU 上，**非关键路径的 profiler 占比对墙钟的边际价值为零**；硅片只为"缩短最晚到达的依赖链"付费。这直接否定了"按 profiler 热点排序优化"的常规做法。

### 3.3 恒定 P_TDP 功率墙反转（Power-Wall Reversal）

高并发（TP4 上 BS=32–64）时 GPU 持续钉在 >99% P_TDP，SM 时钟被压到 0.94–0.98 F_max（>600 μs/step 税）。此时全时钟微基准的赢家会**反转**成多卡回归。因为每步能量 $E=P\cdot t_{\text{iso-clk}}$，在 P_TDP 钉死时：

$$t_{\text{step}}=\frac{E}{P_{\text{TDP}}},\qquad \Delta t_{\text{step}}<0\iff\Delta E<0\iff\eta_P\triangleq\frac{\Delta P/P}{-\Delta t_{\text{iso-clk}}/t_{\text{iso-clk}}}<1$$

**直觉**：任何靠提高功率密度换取 iso-clock 加速的变换（η_P > 1）都会招致更深的时钟节流，反而拖慢墙钟。**高并发要赢，必须"省焦耳买时钟"**——这直接催生了引擎里的 batch-gated 截断规则。

### 3.4 引擎四大机制详解

**（1）40 层硬件 PDL 接力 + 三条共驻留现场规则**

在 CUDA Graph 内用硬件 PDL 串接"尺寸合适的专家 kernel"（0.73 μs/hop），后继 kernel 在主输出完成瞬间即发射，把 epilogue drain 与下一层权重预取重叠，同时保住 2-CTA/SM 几何。三条规则：

- **规则 (i) SMEM 共驻留上限**：$\text{SMEM}_{\text{prod}}+\text{SMEM}_{\text{succ}}\leq C_{\text{SMEM}}$。硬件在前驱释放 SMEM 分区前无法共调度后继 CTA；draft/LM head 这类重 2-CTA 生产者几乎吃满 C_SMEM，直接链上的后继必须塞进紧凑残余 SMEM，否则 PDL **静默串行化**。
- **规则 (ii) 2-CTA/SM 驻留 + 侧流 SM 余量**：把全部 N_SM 以 1-CTA/SM 打满、或全局 40 层 Cluster-8（碎片化 GPC，而局部 Cluster-8 只在稀疏注意力上赢）、或把 output projection 与 AllReduce 融合（occupancy 减半）都会饿死后继重叠。收紧稀疏注意力使两 CTA 共驻 C_SMEM 恢复 2-CTA/SM（W12 省 ~289 μs）；在 MoE down-projection 留 ~15–20% SM 空闲，把侧流元数据、异步 hash、末层 draft KV 投影完全藏出关键路径。
- **规则 (iii) 热态截断**：关键路径 PDL 在 launch-bound 的 BS=1 干净获胜；但在恒定 P_TDP 的 BS=64 保持 pre-attention fusion 会抬高功率密度（η_P > 1）导致步时回归，需自动 batch-gated 截断。

三项 PDL 收益（attention Early-PDL、sparse-indexer PDL、draft collective chaining）在 BS=1 合计 **~75 μs/step**。

**（2）Device Burst Graph + 五分支宽度路由 + 冻结骨干 DLoop**

- 单个 device-side CUDA Graph Conditional WHILE 节点包住 **K≤64** 连续 draft+verify 步，消除每步 CPU dispatch，主机尾步归零（省 **65–85 μs/step**）。K 是可调旋钮，平衡交互 SSE chunk 粒度与长输出主机开销。
- 图内捕获**五分支**：W4/W8/W12/W15（1+14 槽）四个验证宽度 + 三层 draft 分支。M3 恢复 2-CTA/SM 稀疏注意力后，窄宽度略增开销但 W12 大降 ~289 μs，台阶外移，匹配接受率的 Fixed8k 步时降 **10%**。
- **DLoop**：每轮循环让三层 MTP draft head 走 7 个 micro-step；把 round-1 隐状态喂给 round-2，最多提 14 个草稿槽。验证前，一个极小的**代价加权 L-BFGS 置信头**（融合进 post-draft gating，零额外 launch）在无损 Block Verification 下把每步路由到 {W4,W8,W12,W15} 最优宽度。**40 层基础权重严格冻结（ΔNLL=0.0）**，只加载 additive draft overlay + 紧凑置信头；kernel 改进移动 SM-wave 拐点时，L-BFGS 代价权重自动重标定 p_w。

**（3）精确鸽巢 BlockAmax-Skip TopK-512**

稀疏 KV 索引分两阶段（均 HBM-bound）：Stage-1 算每位置 indexer 分数 $s_j$；Stage-2 从分数中选 TopK-512 KV 块。技巧：让 Stage-1 顺带输出 **1/8 大小的标量 block-max 数组** $\mathrm{amax}_b=\max_{j\in b}s_j$（每 8 位置一块）。Stage-2 先只扫 amax_b 建立第 512 名下界 $\tau_{512}$——因为 top-512 的块最大值已保证至少 512 个原始位置分数 $\geq\tau_{512}$——然后**bit-exact 跳过**所有 $\mathrm{amax}_b<\tau_{512}$ 的原始块 HBM 重读。硅片上消除 **87%** Stage-2 稀疏 indexer KV-score HBM 读，高并发与 950K 场景省 **64–68 μs/step**，ΔNLL=0.0。

**（4）Always-On 通用核 + 三档 batch-gated 调度**

四个架构收益随 BS 增大而增值：epilogue logits 摘要（BS=64 省 33 MiB/rank 读）、idle-warp draft 摘要、split-stream 末层 draft KV 投影、**双量化 attention AllReduce 一次发射 BF16 + MXFP8 + scales**。三档自动切换：

1. **单流**：五宽度 Device Burst Graph + 双轮 DLoop + 全 Early-PDL。
2. **中并发（BS=4–16）**：静态 W8 + 高后缀/post-`</think>` 门控槽位捐赠（屏蔽低后缀流）+ 单 CTA Zero-RoPE KV prep + BlockAmax-Skip。
3. **高并发（BS=32–64）**：激活恒定 P_TDP 门（η_P < 1），关闭 pre-attention fusion、Split-K GEMM、整批 DLoop，改走能量优先非融合 MoE + 独立 AllReduce + BlockAmax-Skip + L2 保留共享 Radix 前缀。

**（5）零侵入实现与四条硬件通用原则**

从初始 W16-DLoop 移植 M0 到统一 All-BS 1M 引擎（Fixed8k ~3.24→2.75 ms）靠四条可移植原则：(1) 保 2-CTA/SM 驻留 + 15–20% 空闲 SM 做侧流隐藏；(2) 把微小摘要搭便车到现有 pass 与 idle warp（双量化 collective、shared-first MoE tile sentinel 做硬件 multicast、紧凑 epilogue/draft 摘要）；(3) 消除主机尾步（K≤64）并按行数 key 捕获期状态防重复投影；(4) **fail-closed 的 post-capture SASS 调度**只施加于自编译 JIT CUDA kernel，且仅在 C++ 结构收敛后热替换经静态审计的目标（零审计违规、冷 L2 0-ULP 一致、绝不改第三方/厂商库二进制）。全部以 additive、default-off JIT CUDA 扩展形式发布在 Apache-2.0 vanilla SGLang 上，**零改动既有上游文件**。

### 3.5 双环可验证递归自改进工厂（Fenjue & Sharinga）

- **Sharinga**：离线玻璃盒可观测栈，四层 X-Ray 诊断。
- **Fenjue**：常驻虚拟内存坩埚（resident VMM crucible）——**~16 ms 仅改 flag 的重置**（无需重捕获 graph）、亚分钟级 bit-exact 筛选、默认关闭的二进制等价检查。
- **双环**：Inner/Outer Evolution 分别对应离线/常驻开发工厂；人类设定物理模型、架构与验证契约，agent 合成全部 CUDA/SASS/引擎优化代码（**零行手写**）。
- 成果：>1,500 GPU 候选、6 模型家族、bring-up 1.5–3 天、证伪 6 条死路（含持久化 megakernel、全局 Cluster-8、output-proj+AllReduce 融合等）。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**硬件平台**：TP8+EP1（主实验）、TP4（能耗实验）；符号化平台上限（N_SM、B_peak、B_peer、C_L2、C_SMEM、P_TDP、F_max）。

**模型**：DeepSeek-V4.1-Flash（40 层稀疏 MoE、384 FP4 专家 top-6、FP8 shared、3 层 MTP），冻结 checkpoint 1017 与 1214；另在 78 层 GLM-5.1 上做 Phase-I 基线分析，跨 6 个模型家族做工厂验证。

**基线**：vanilla upstream SGLang（Apache-2.0）、自家 Phase-II 独立 Rust PDL 原型（16K）、TileRT 风格持久化 megakernel 基线。

**核心结果**：

| 场景 | 指标 | 数值 |
|---|---|---|
| BS=1 开放 chat/code（T=1.0，无损） | tok/s | **1.4k–2.1k** |
| BS=1 Fixed8k | tok/s | **3.25k** |
| BS=1 950K 上下文 | tok/s | **1.83k** |
| BS=64 纯解码 | tok/s | **14.3k–21.2k** |
| TP4 能耗 | 降低 | **9.2×** |
| 单流隔离图延迟 W8 | ms | **2.274**（vs Phase-II 2.53，快 10%） |
| 单流隔离图延迟 W15 | ms | **2.716**（≈2.80 等效 W16，净快 ~0.35 ms） |
| Fixed8k 步时（M0→M3） | ms | **3.24 → 2.75** |
| BlockAmax-Skip | KV-score 读消除 | **87%**，省 64–68 μs/step |
| PDL 三项合计（BS=1） | μs/step | **~75** |
| Device Burst Graph 主机尾步 | μs/step | 省 **65–85** |
| 2-CTA/SM 稀疏注意力（W12） | μs | 省 **~289** |

**精度**：1017 匹配完整无损公开精度；1214 引擎在 T=1.0 下无损；全栈 ΔNLL=0.0、0/40 基础层改动、冷 L2 0-ULP 一致。

**消融与关键发现**：

- **SM-wave 台阶迁移**：M3 恢复 2-CTA/SM 后，台阶从 W8→W12 外移到 W12→W15，W8→W12 从 ~112–116 μs/slot 降到 ~32 μs/slot——证明**宽度路由必须随 kernel 调度重测**，静态宽度表会失效。
- **PDL 贡献**：三项 PDL 合计 ~75 μs/step（BS=1），但高并发下 pre-attention fusion 因 η_P>1 回归，必须 batch-gated 关闭——这是"单流赢家在高并发反转"的直接证据。
- **BlockAmax-Skip**：87% 读消除、64–68 μs/step，且 bit-exact（ΔNLL=0.0），是"无损精确剪枝"的典范。
- **PD 分离证明**：论文验证了在高 churn 下 **100% prefix caching 无法替代 prefill–decode (PD) 分离**。
- **证伪 6 条死路**：持久化 megakernel（Tier 1 达不到）、全局 40 层 Cluster-8（GPC 碎片化）、output-proj+AllReduce 融合（occupancy 减半）、W24–W32 加宽（带宽墙）、朴素 PDL（SMEM 冲突静默串行化）、按 profiler 热点优化（关键路径定价定律否定）。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 适用场景

- **交互式 reasoning / agentic 串行工具链**：单流延迟是 SLA 主约束，且需要与高并发共享同一引擎（避免 40–70× 吞吐密度悬崖）。
- **稀疏 MoE + 压缩稀疏 KV + MTP draft head 架构**（DeepSeek-V3/V4 系）：U(W) 税与 SM-wave 台阶分析直接适用。
- **超长上下文（950K–1M）与 BS=1→64 统一部署**：BlockAmax-Skip 与三档 batch-gated 调度在此收益最大。
- **能耗敏感的多卡集群**：恒定 P_TDP 下的能量优先调度与 9.2× TP4 能耗降低直接可迁移。

### 潜在代价与局限性

- **硬件前提强**：依赖硬件 PDL、CUDA Graph Conditional WHILE、2-CTA/SM SMEM 几何、特定 peer fabric 延迟——非 NVIDIA 或旧架构不可直接移植；平台上限以符号表示，跨平台需重标定。
- **模型/权重绑定**：DLoop 依赖 3 层 MTP draft head 与冻结骨干；L-BFGS 置信头需按 checkpoint 训练/重标定；换模型需重跑宽度路由标定。
- **调度复杂度**：三档 batch-gated 切换、五分支图捕获、SMEM 共驻留约束、post-capture SASS 审计——工程维护成本高，且 SASS 调度虽 fail-closed 但仍需严格审计流程。
- **自动化工厂依赖**：Fenjue/Sharinga 的 1.5–3 天 bring-up 依赖常驻 VMM 坩埚与四层 X-Ray 基础设施，冷启动搭建成本不低；"零行手写"背后是人类设定的物理模型与验证契约。
- **边界条件**：W24–W32 加宽不划算；高 churn 下 prefix caching 不能替代 PD 分离；朴素 PDL 可能零收益甚至回归。

### 给推理 Infra 工程师的启发

1. **先建物理模型，再改 kernel**：三层 roofline + 瀑布分解能在动手前定位"37% 在 hop 不在带宽"，避免无效优化。
2. **关键路径定价定律**：不要按 profiler 热点排序，要按"最晚到达依赖链"排序；删除 30% 指令可能只换 2.4% 墙钟。
3. **功率墙反转判据 η_P < 1**：高并发优化必须"省焦耳买时钟"，全时钟微基准赢家会在 TDP 饱和下反转——把 η_P 做成调度门控。
4. **SMEM 共驻留是 PDL 的隐形开关**：朴素开 PDL 常零收益，必须显式满足 SMEM_prod + SMEM_succ ≤ C_SMEM 并留 15–20% 空闲 SM 做侧流隐藏。
5. **精确剪枝优于近似剪枝**：BlockAmax-Skip 用鸽巢下界做到 bit-exact 87% 读消除，是"无损"契约下可复用的范式。
6. **宽度路由必须随调度重测**：SM-wave 台阶会随 occupancy 改进迁移，静态宽度表会失效；用轻量置信头 + 自动重标定。
7. **可验证自动化是放大器**：常驻 VMM 坩埚（16 ms flag-only 重置）+ bit-exact 筛选 + fail-closed SASS 审计，把"1,500 候选"变成可行工程，而非碰运气。

**总结**：这篇论文的工程价值在于把"硅片物理 → 硬件原生编排 → 自动验证闭环"打通，并用一套零侵入、无损、统一 All-BS 的 SGLang 扩展证明：**通用框架可以在单流延迟上反超裸金属专用 runtime，同时不牺牲多并发与 1M 上下文**。其四条硬件通用原则（2-CTA/SM 驻留 + 侧流余量、摘要搭便车、消除主机尾步、fail-closed post-capture SASS）与三条物理定律（U(W) 税、关键路径定价、功率墙反转）是可直接迁移到下一代推理 Infra 的核心资产。

---

### 精读 4：PanAgretti：面向 Agentic AI 服务的面板级计算基板
- **英文原标题**: PanAgretti: A Panel-Scale Computing Substrate for Agentic AI Serving
- **来源 / 类型**: arXiv (paper) | **细分方向**: 异构硬件与端侧推理
- **综合评分**: 7.42 (AI 价值分: 8.8 / 热度分: 3.5)
- **原文链接**: https://arxiv.org/abs/2612.49614

# PanAgretti 深度阅读报告：面板级异构集成 + 无源光互连，为 Agentic AI 推理重塑“计算基板”

> **论文**：*PanAgretti: A Panel-Scale Computing Substrate for Agentic AI Serving*（arXiv:2612.49614）
> **作者**：Tianqi Zhang, Jason Kong, Ryan Baum, Benjamin Scott, Yuyang Wang, Yue Pan 等
> **一句话定位**：把 8 个 Prefill xPU + 56 个 NMP Decode 节点铺到一块 600 mm × 600 mm 玻璃面板上，用**无交换机、无源、全对全光互连**替代 NVLink/NVSwitch 与晶圆级硅中介层，并配套 AASR 会话恢复与解码步重平衡调度，在 Agentic 负载下取得最高 **7.7×**（vs NVLink）与 **2.3×**（vs 晶圆级 SiP）的解码加速。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**核心问题**：Agentic LLM 服务（如自主软件工程、Web 导航）把“LLM 调用”与“外部工具执行”交替串联，带来两个硬约束——(a) 万亿参数 MoE 模型权重约需 **2 TB** 显存，长上下文单会话 KV Cache 可达**数十 GB**，且需跨轮次持久驻留；(b) 每次工具调用返回后都要**恢复会话**（KV 重载 → Prefill → 回写 KV），而每轮只解码少量 token，导致 KV 搬运开销被极少量解码 token 摊薄，直接顶高 TTFT；同时 MoE 专家并行（EP）在每层都要做 all-to-all 的 token dispatch/combine，在 NMP–NVLink 系统中**占解码延迟高达 84%**。

**核心创新**：
1. **面板级异构集成**：600×600 mm 玻璃面板（GIP），几何面积约为 300 mm 晶圆的 **5.1×**，容纳 8 个 Prefill xPU 节点 + 56 个 NMP Decode 节点（M3D-DRAM 混合键合到逻辑 die）。
2. **无源全对全光互连**：64 节点需要 $64\times63=4032$ 条有向链路，用两层 SiN 波导 RDL 直接铺出，**无中间交换开关、无热调谐重配置**；每链路 64λ × 32 Gb/s ≈ **2 Tb/s**，单节点聚合双向带宽 **31.5 TB/s**。
3. **RAPP（Route-Aware Power Provisioning）**：按每条固定路径的实测损耗做**非均匀分光**，把激光源电功率从 ~1.82 kW 降到 **~0.79 kW（2.3× 节省）**。
4. **AASR（辅助节点辅助会话恢复）**：把点对点 KV 重载**条带化**到直连链路 + 经辅助节点的两跳路径，聚合原本闲置的 62 条链路带宽。
5. **解码步细粒度迁移**：在 decode-step 边界做 context-length-aware 的字典序重打包，把活跃会话在 DP 节点间迁移，平均 attention 延迟比 AB/RR/JSQ 分别降 **63% / 46% / 14%**，迁移开销仅占 **2.3% 个 TPOT**。

**硬核收益**：解码 TPOT 相对 NMP-NVL 加速 **2.9–7.7×**，相对 Wafer-SiP 加速 **1.3–2.3×**；在 TTFT SLO 下可支撑 **2.1–4.0×** 更多并发会话（GLM-5.2，256K 上下文，512-token chunked prefill）。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 Agentic 负载把两类通信推到临界路径

Agentic 服务的执行图是“LLM 调用 → 工具执行 → LLM 调用”的依赖链，延迟沿关键路径累积。分离式服务（disaggregated serving）把 compute-bound 的 Prefill 与 memory-bound 的 Decode 拆开，xPU 做 Prefill、NMP 做 Decode，方向正确，但引入了两类通信：

- **低延迟 All-to-All（EP 通信）**：MoE 每层都要 dispatch/combine。解码时每 peer 消息很小，传输时间 $T \approx \alpha + S/\beta$ 中**启动开销 $\alpha$ 主导**。软件 kernel 优化能降开销，但接口延迟、交换机穿越、共享链路争用仍在。这类交换在解码中**反复发生**，直接决定 TPOT。
- **跨轮次 KV 搬运**：工具调用导致会话暂停/恢复，KV 在 Prefill 池、Decode 池、KV 池之间来回搬。长上下文数十 GB，而每轮只解码几个 token，$S/\beta$ 项主导，直接决定 TTFT；多会话并发恢复时更糟。

### 2.2 现有封装与互连方案的天花板

- **硅中介层 / 晶圆级硅**：光罩尺寸 die 约 800 mm²，晶圆级受 300 mm 直径约束，**横向可放置面积封顶**；混合键合提升垂直密度但不扩大横向面积。
- **Wafer-on-Wafer 混合键合**：电链路只连接上下晶圆重叠的光罩，**物理位置决定直连性**；非相邻区域通信要穿多跳中间链路与路由器，all-to-all 流量争用共享资源——**局部高带宽 ≠ 全局高 all-to-all 吞吐**。这正是 Wafer-SiP 基线在多跳下出现区域拥塞、有效吞吐下降的根因。
- **面板级光子交叉开关（如 Hsueh et al. [25]）**：用热控 crossbar 建立路由，重叠路由必须时分复用（限制并发），有源开关带来面积开销、加热功耗、累积光损，热调谐还引入**重配置延迟**——对延迟敏感的 all-to-all 是灾难。

**结论**：要同时满足“更大集成面积 + 高并发低延迟 all-to-all + 大带宽 KV 搬运”，必须换一种互连范式：**固定无源光路 + 高密度 DWDM**。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 面板布局与节点封装（从面板到 die）

- **面板**：600×600 mm GIP，8×8 节点拓扑（8 Prefill + 56 Decode）。Prefill 节点为 B200-like xPU（2.25 PFLOP/s，8 TB/s HBM）；Decode 节点为 NMP。
- **Decode 节点垂直堆叠**（图 2b）：4 颗 M3D-DRAM die 通过**密集 Cu–Cu 混合键合**贴到逻辑 die 上（保证 NMP 所需的高内部带宽电连接）；逻辑 die 集成 NMP 计算、DRAM 控制器、以及光接口的**电驱动部分**。
- **PIC 嵌入**：单独流片的 PIC 通过后硅组装嵌入 GIP 腔体，其内部波导与 GIP 光学 RDL 中的**无源 SiN 波导直接耦合**；PIC 与逻辑 die 用 Cu–Cu 凸点短电连接（driver/receiver ↔ 光子器件）。电、光 die 分开流片，各自用最优工艺。
- **供电与控制**：底面 GIP 凸点 + 金属填充 TGV（玻璃通孔）引入，电 RDL 分发到 PIC 与上层 die。

**设计直觉**：节点内保持电互连（高带宽、低能耗的 DRAM 访问），只有**跨节点流量才出光**——把光电转换的能耗/损耗只花在真正需要长距离的地方。

### 3.2 NMP 解码微架构

- 每个 PU 从分配的 bank 流式读取权重与 KV，计算直接吃 M3D-DRAM 的内部带宽（16 TB/s/die）。
- MoE 专家分布在各 decode 节点，单个专家的权重在其所属节点内**条带化到多个 bank 与 PU**；token 激活进入 PU I/O buffer，矩阵单元用本地权重算 FFN。
- **PU-local reducer**：在 PU 内部先累加矩阵单元的部分和，再送 I/O datapath——把中间部分和留在 PU 内，**减少 I/O 流量**（这是 NMP 架构里容易被忽略但很关键的一笔）。
- Attention：单会话 KV 分布在其当前 owner 节点的各 bank，PU 并行处理不同 KV 分区。

### 3.3 逻辑 die 通信接口：队列解耦 + 辅助转发

每个 source–destination 对有**独立的 Tx/Rx 队列**，由专用光链路支撑。All-to-all 模式下 reorder fabric 把出站 NMP 数据映射到目的专属 Tx 队列，入站数据映射到本地 buffer。**独立队列把链路服务与 NMP buffer 访问解耦**，从而支持**并发向不同 peer 传输**——这是“无交换机”能成立的关键：并发性由端点队列而非网络交换提供。

**辅助辅助 P2P 模式（AASR 的硬件基础）**：直连 P2P 无法利用为其他 peer 预留的带宽。于是把传输条带化到“直连链路 + 经辅助节点的可用路径”，每条间接路径经过**一个辅助节点、两跳光链路**。辅助节点上做**电旁路**：Rx 数据直接转发进目的 Tx 队列，**绕过 NMP DRAM 与计算 buffer**。代价是多一跳 + 一次 O/E/O 转换，但**无需光路重配置、无 DRAM 写读往返**。

### 3.4 面板级光数据链路

- **链路规格**：每链路 64 波长 × 32 Gb/s（NRZ）。逻辑 die 时钟 1 GHz，故每个 Tx 队列每波长每周期供 32 bit，形成 $64\times32$-bit 电数据通路，串行化为 64 路驱动 MRR 调制器。光源为**面板外频率梳**提供 64 个载波。
- **两级奇偶解交织**：把 64 载波分成 4 条 16 通道总线，**波长间距扩大 4 倍**。这降低 off-resonant MRR 穿越次数，限制累积插入损耗并放宽串扰约束。效果（表 II）：非交织时每侧最多穿越 63 个 off-resonant MRR，损耗 12.6 dB；4 路划分后每侧仅 15 个（3.0 dB），加上 2.1 dB 交织器损耗，**净省 7.5 dB**。链路在面板路由前损耗 13.3 dB，加 SiN RDL 路径损耗后端到端 **13.6–19.6 dB**。
- **无源路由**：两层 SiN RDL，水平/垂直分段分属不同层；10 μm 波导间距在 600 mm 面板上仍留足布线空间。每有向链路 $64\times32\ \mathrm{Gb/s}\approx 2\ \mathrm{Tb/s}$；63 个 peer 的聚合双向带宽 $126\times2\ \mathrm{Tb/s}=31.5\ \mathrm{TB/s}$/节点。

### 3.5 RAPP：按路径损耗非均匀分光

面板级光路长度差异大，即使 SiN 传播损耗 <0.1 dB/cm，**最高损耗路径所需发射功率可达最低损耗路径的 4×**。等分光会为低损耗连接过度供给。由于所有路由固定，PanAgretti 在系统 bring-up 标定时一次性配置分光比：

$$f_{sd}=\frac{10^{L_{sd}/10}}{\sum_{j\neq s}10^{L_{sj}/10}}$$

其中 $L_{sd}$ 为该路径光损（dB）。长路径分得更大功率份额，短路径避免按最坏情况供给。**因为物理路径不随负载/调度变化，运行时无需任何光功率重配置**——这是“无源”设计的直接红利。结果：最坏路径需 ~0.24 dBm/λ，全板光功率 ~273 W（15% 效率下 ~1.82 kW 电功率），RAPP 降至 **~0.79 kW（2.3×）**。

### 3.6 服务层机制一：AASR 会话恢复

会话 KV 常驻其 owner decode 节点（支持 $M$-way DP attention），$N=xy$ 个 Prefill 节点组织为 $y$-way DP × $x$-way TP 且**轮次间无状态**：工具完成后，Prefill 副本从 owner 取历史 KV → 处理追加 token → 把新 KV 回写 owner。**每轮开始和结束都有一次跨面板 KV 传输**。

问题：每轮 KV 重载是 TTFT 路径上的点对点传输，每有向对仅一条 2 Tb/s 链路，而 owner 的另外 62 条链路可能闲置。AASR 建模为：对每个 TP 组，设 $d_{mp}$ 为接收 rank $p$ 向 owner $m$ 请求的 KV 量，路径集合

$$\Pi_{mp}=\{(m,p)\}\cup\{(m,a,p): a\in\mathcal{A}_{mp}\}$$

其中 $\mathcal{A}_{mp}$ 为可用转发节点。每条辅助路径消耗两条有向链路 + 中间转发接口容量，需在并发恢复间共享。优化目标是最小化带宽主导的完成时间 $T$：

$$\min_{z\ge0}\ T,\quad \text{s.t.}\ \sum_{\pi\in\Pi_{mp}} z_{mp\pi}=d_{mp},\ \sum_{m,p}\sum_{\pi\in\Pi_{mp}} A_{r\pi} z_{mp\pi}\le C_r T$$

$A_{r\pi}$ 是路径 $\pi$ 对资源 $r$ 的单位体积消耗，$C_r$ 是扣除在途流量（含 prefill 集合通信）后的残余带宽。**联合约束所有资源**，防止多个 TP rank 各自声称同一条 memory→auxiliary 链路的全部带宽。

在线近似：轮询待恢复请求，每块分配给“投影瓶颈服务时间 + 固定路径延迟”最小的路径，每次分配更新所有途经资源的预留；调度器把路径分配与目的偏移交给 IO 控制器，临时重配 reorder 网络把数据包导向选定 NMP buffer 或辅助路径。

### 3.7 服务层机制二：解码步细粒度迁移

会话异步暂停/恢复/增长，导致**准入时平衡的放置逐渐倾斜**（图 4：会话 B 恢复后 DP0 变重）。仅准入批处理（AB）无法纠正已驻留会话的失衡。PanAgretti 在 decode-step 边界做**上下文长度感知的字典序重打包**：

$$\underset{\mathbf{a}\in\mathcal{F}}{\operatorname{lex\ min}}\left(\max_m \sum_{s:a_s=m}\ell_s,\ \sum_s K_s\,\mathbf{1}[a_s\neq o_s]\right)$$

主目标最小化最大活跃上下文负载（$\ell_s$ 为会话 $s$ 当前上下文长度，作解码负载代理），次目标最小化迁移的 KV 量（$K_s$ 为 KV 大小，$o_s$ 为当前 owner，$a_s$ 为下一步分配）。**等待工具的会话仍驻留但不计入活跃 DP 负载**。

轻量贪心近似：每步找最高/最低负载节点，选一个内存可行、最能缩小负载差的会话迁移，平局偏好更小 KV 传输；仅当严格缩小所选对的负载差才接受；更新投影负载直到失衡比低于阈值。迁移会话在 KV 传输完成后于新 owner 恢复。

---

## 4. 实验评估与 Benchmark 关键发现

### 4.1 平台与基线

- **硬件**：8×8 系统（8 Prefill + 56 Decode NMP），600×600 mm 面板；Prefill 节点 B200-like（2.25 PFLOP/s，8 TB/s）；NMP 节点 4 颗 M3D-DRAM（32 GB/die，16 pCH/chip，16 bank/pCH，256-bit 内部 I/O/bank，$t_{RCD}/t_{RP}/t_{RAS}=23/4.8/50.3$ ns，16 TB/s 内部带宽，0.43 pJ/bit）；逻辑 die 1 GHz、16 PU、32 矩阵单元/PU、32×32 MAC/单元、4 MB buffer/PU（2 MB 计算 + 2 MB I/O）、16 MB 共享内存、63 TX + 63 RX 链路、256 KB 队列/链路。Verilog 用 Synopsys DC + 7-nm ASAP7 综合，SRAM 用 FinCACTI 建模。
- **基线**：① **GPU**：64×B200 + NVL72 风格 1.8 TB/s 第五代 NVLink，同样 8/56 分配；② **NMP-NVL**：同处理器设计，互连换成 1.8 TB/s NVSwitch；③ **WaferSiP**：wafer-on-wafer 混合键合 WSI 封装 + 优化晶圆级数据流，8×8 2-D mesh，每邻居链路 4 TB/s/方向，内部节点聚合双向 $4\times2\times4=32$ TB/s（与 PanAgretti 的 31.5 TB/s 接近，**公平对比**）。
- **仿真**：profile-driven 模拟器（仿 AIConfigurator），集成 LLMCompass 做算子建模、Ramulator 做内存仿真；NVLink 通信按 TensorRT-LLM kernel 实测标定；跨互连保持相同负载、算子执行与软件/启动开销。
- **负载**：GLM5.2-744B-A40B 与 Qwen3-235B-A22B，FP16 解码；用 TraceLab 的 Codex trace 建模 Agentic 特征。

### 4.2 关键结果

- **会话恢复（图 5）**：GLM-5.2，256K 上下文，512-token chunked prefill，突发恢复。PanAgretti 在 TTFT SLO 下支撑 **2.1–4.0×** 更多并发会话。无源全对全降低通信争用，AASR 进一步改善尾延迟——把瞬时突发**分散到更多节点**而非集中在恢复节点。
- **解码 TPOT（图 6）**：NMP 加速内存密集算子后，MoE all-to-all 成为主瓶颈（NVLink 系统中占 TPOT 高达 84%）。PanAgretti 相对 NMP-NVL 加速 **2.9–7.7×**，相对 Wafer-SiP 加速 **1.3–2.3×**。Wafer-SiP 虽链路带宽高，但多跳 all-to-all 造成**区域拥塞**，有效吞吐下降。
- **DP 调度（图 7）**：Qwen3 + TraceLab Codex trace。P.A-RB 相对 AB / RR / JSQ 平均 attention 延迟分别降 **63% / 46% / 14%**；重平衡在 **2.3% 个 TPOT** 内完成（得益于高带宽全对全）。
- **光功率**：RAPP 把面板激光源电功率从 ~1.82 kW 降到 ~0.79 kW（**2.3×**）。
- **面积/功耗/热**：M3D-DRAM die 121 mm²；逻辑 die 372.3 mm² 有效面积（计算 221.4 mm² = 59.5%，DRAM PHY/控制器 110 mm²，光 I/O 电子 22.64 mm² = 6.1%）。每 DRAM die 58.9 W，逻辑 die 344.7 W（含光 I/O driver 17.7 W = 5.1%），PIC 约 3 W（交织器/调制器/滤波器加热器）。3D-ICE 热仿真：300 K 冷却边界 + H200 级 HTC 40.8 kW/m²K 下，PIC 66.03 °C、DRAM 65.83 °C，距 85 °C 限值约 **19 °C 余量**；308 K 冷却时峰值约 74 °C。

### 4.3 消融启示

论文虽未给标准消融表，但从对比可读出贡献分解：**NMP-NVL → PanAgretti 的 2.9–7.7×** 主要来自无源全对全光互连（消除交换机穿越与共享链路争用）；**Wafer-SiP → PanAgretti 的 1.3–2.3×** 来自消除多跳区域拥塞；**AASR** 贡献体现在突发恢复的尾延迟与并发会话数（2.1–4.0×）；**P.A-RB** 贡献体现在 attention 延迟（14–63%）。光 I/O 电子仅占逻辑 die 面积 6.1%、功耗 5.1%，说明**光互连的“税”很轻**。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **超大规模 Agentic 服务**：万亿参数 MoE + 长上下文（256K+）+ 高频工具调用导致会话反复暂停/恢复，KV 搬运与 EP all-to-all 同时是瓶颈。
- **需要“大横向面积 + 高并发 all-to-all”的异构集成**：Prefill（xPU+HBM）与 Decode（NMP+M3D-DRAM）工艺不同、需分开流片再组装。
- **对尾延迟敏感的多租户突发恢复**：AASR 的条带化在突发场景收益最大。

### 5.2 潜在代价与局限性

- **制造与良率**：600×600 mm 面板级封装、PIC 腔体嵌入、混合键合、多层 SiN RDL 都是前沿工艺，**已知良品 die（KGD）组装与面板级良率**是量产最大不确定性；论文用 ASAP7 7-nm 预测工艺 + 仿真评估，非流片实测。
- **无源 = 不灵活**：路由固定、分光比 bring-up 时一次性标定，**无法适应拓扑变化或故障重路由**；RAPP 依赖精确的路径损耗表征，标定误差会直接吃掉功率余量。
- **辅助转发开销**：AASR 每条间接路径多一跳 + 一次 O/E/O，且辅助节点转发占用其 I/O 队列容量；高并发下辅助节点可能成为新热点。
- **光功率与热**：即使 RAPP 后仍需 ~0.79 kW 电功率驱动激光；PIC 加热器（MRR 调谐）带来热预算压力，308 K 冷却时峰值 74 °C，余量收窄。
- **调度开销**：迁移虽仅 2.3% TPOT，但贪心重平衡是近似解，且迁移期间会话不可用；高频迁移可能引入抖动。
- **基线公平性**：WaferSiP 用 2-D mesh 多跳，PanAgretti 用全对全直连，拓扑差异是性能差的重要来源；GPU 基线为 64×B200 + NVLink，未含 NVSwitch 全对全的完整建模细节。

### 5.3 给推理 Infra 工程师的启发

1. **“端点队列解耦”替代“网络交换”**：当互连拓扑固定且规模可控时，用每对端点的独立 Tx/Rx 队列 + 无源直连，可以把并发性从网络层下推到端点，消除交换机穿越延迟与共享链路争用——这对任何 all-to-all 密集的 EP 系统都有借鉴意义。
2. **把“固定性”变成优势**：路由固定 → 可分光比一次性优化（RAPP）→ 省 2.3× 激光功率；同理，**静态拓扑 + 运行时零重配置**是延迟敏感系统的设计原则。
3. **辅助节点条带化**：点对点传输受单链路带宽限制时，用空闲节点做**电旁路转发**（不碰 DRAM/计算）聚合闲置带宽，是低成本提升尾延迟的通用手段，可映射到现有 RDMA/NVLink 集群的“多路径 + 中继”设计。
4. **调度要感知“上下文长度”而非仅队列长度**：Agentic 负载下会话负载随上下文增长而漂移，准入时平衡会失效；decode-step 边界的轻量贪心重打包（主目标均衡、次目标最小迁移）是可直接移植到 vLLM/SGLang 调度器的思路。
5. **光电转换只花在跨节点**：节点内保持电互连、跨节点才出光，把光 I/O 的面积/功耗税压到 6.1%/5.1%，是异构集成中“分层互连”的典范。
6. **波长交织降损耗**：4 路奇偶解交织把 off-resonant MRR 穿越从 63 降到 15，省 7.5 dB——在 DWDM 光互连设计中，**通道分组以放宽串扰与损耗约束**是低成本高回报的工程技巧。

**一句话总结**：PanAgretti 的价值不只在 7.7× 的数字，而在于它示范了一种**“面板级面积 + 无源全对全光互连 + 固定性换功率/延迟”**的推理基板设计范式，以及**把 Agentic 会话生命周期（暂停/恢复/增长）显式纳入硬件-调度协同设计**的方法论——这两点对下一代推理 Infra 的架构师都极具启发，尽管其量产可行性仍待工艺与良率的检验。

---

## 三、48 小时全量相关内容清单与简介 (34 篇)

#### 1. [[ggml-org/llama.cpp Release] b13894](https://github.com/ggml-org/llama.cpp/releases/tag/b13894) （llama.cpp b13894：CUDA 上 MXFP4 的 32 位对齐加载与 AMD 配置调优）
- **来源**: GitHub llama.cpp | **方向**: 低比特量化与精度优化 | **评分**: 7.51
- **内容介绍**: 该版本针对 llama.cpp 中 MXFP4 低比特量化推理的 CUDA 内核进行了优化：在 MMVQ 和 MMQ 中使用 32 位对齐加载（__ldg）提升权重读取效率，并针对 AMD/HIP 平台恢复 vdr=2 的 MMVQ 配置以避免占用率回退和 prefill 变慢。同时为 Vega 20 等 RDNA3/4 与 CDNA1 架构调优 MXFP4 MMVQ 参数（单 wave、VDR=4），并保留 HIP 原有的 MMQ tile loader。这些改动直接优化了低比特量化模型在 GPU 上的矩阵乘向量与矩阵乘矩阵内核性能，对端侧和边缘推理场景有实际加速价值。

#### 2. [Share the Cache, Rewrite the State: Early-Exit Prefill for Hybrid Linear-Attention LLMs](https://arxiv.org/abs/2612.50393) （共享缓存、重写状态：混合线性注意力 LLM 的早退 Prefill）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.42
- **内容介绍**: 针对混合线性注意力模型长上下文 prefill 仍需所有 token 通过全部层的问题，论文提出 HyBridge：全注意力层共享 KV 缓存，线性注意力层独立重写其循环状态，从而允许 prefill 在中间层早退并将 KV 缓存减半。关键洞察是线性注意力状态是有损压缩，直接跨层共享会损害质量，而全注意力可通过查询/输出投影吸收跨层 KV 差异。在 SGLang 中实现该早退 prefill 引擎，1M 上下文下 prefill 加速 1.95 倍，在线服务吞吐提升 1.83 倍；在 1B 到 9B 四个规模上语言建模损失低于等计算基线，并扩展到 32B 模型仍保持增益。

#### 3. [Fenjue & Sharinga: Dual-Loop Verifiable Recursive Self-Improvement for Extreme Single-Stream and Multi-Concurrency LLM Serving](https://arxiv.org/abs/2612.50314) （Fenjue & Sharinga：面向极端单流与多并发 LLM 服务的双环可验证递归自改进）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 7.42
- **内容介绍**: 在原生 SGLang 上为稀疏 MoE 模型 DeepSeek-V4.1-Flash 构建零侵入统一引擎，兼顾单流解码延迟与集群吞吐。集成硬件程序化依赖启动（PDL）中继、五分支设备突发图与冻结骨干双轮循环草稿（DLoop）、精确鸽巢 BlockAmax-Skip 剪枝（稀疏索引器 KV 分数读取减少 87%），以及固定功耗限制下的批门控能量优先调度。提出 Fenjue & Sharinga 双环可验证递归自改进工厂，结合离线 X-Ray 诊断与常驻虚拟内存坩埚（约 16ms 标志重置、亚分钟位精确筛选），在 1500+ GPU 候选上压缩短中上下文 BS=1 启动至 1.5-3 天。

#### 4. [PanAgretti: A Panel-Scale Computing Substrate for Agentic AI Serving](https://arxiv.org/abs/2612.49614) （PanAgretti：面向 Agentic AI 服务的面板级计算基板）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 7.42
- **内容介绍**: 针对 Agentic LLM 服务对模型权重和持久会话状态的大容量与低延迟需求，PanAgretti 提出一种在 600mm×600mm 玻璃面板上集成计算与内存的异构架构，包含专用的 prefill 和 decoding 节点。其核心是免交换机的全对全光学数据链路和路由感知功耗配置，通过按路由校准发射功率降低激光源功耗。面板优化的会话恢复和动态会话重平衡加速 KV-cache 传输并应对负载变化。相比 NVLink 系统解码速度提升最高 7.7 倍，相比晶圆级硅中介层系统提升 2.3 倍。

#### 5. [MXFP4-BP211: Zero-Overhead Progressive Bit-Plane Decomposition for Per-Request Precision Scaling on Unified-Memory Blackwell MoEs](https://arxiv.org/abs/2612.50342) （MXFP4-BP211：统一内存 Blackwell MoE 上零开销渐进位平面分解与按请求精度缩放）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 7.35
- **内容介绍**: 针对统一内存工作站集群上万亿参数 MoE 模型的带宽-精度矛盾，论文提出 MXFP4-BP211：一种渐进位平面布局与寄存器级解包原语，支持按请求选择 2/3/4 比特精度，且不增加额外 RAM、磁盘、CUDA 图，仅需 0.52 MiB HBM 存放每模式尺度。它将原生 OCP E2M1 nibble 转置为三个 64 KiB 页和 128 B 缓存行不相交的平面，通过 5 个 SWAR 操作直接解包到 Blackwell FP4 Tensor Core，并支持 warp 级混合批次最大安全与 0-ULP 4 比特 HBM 提升。在真实专家上，平衡模式（3.04 bpw）相对 L2 误差降低 7.3%，快速模式（2.04 bpw）在 GB300 NVLink-C2C 上达到 1.94 倍加速。

#### 6. [Tangra: Adaptive Bidirectional Activation Compression for Attention-FFN Disaggregated MoE Serving](https://arxiv.org/abs/2612.50965) （Tangra：面向 Attention-FFN 分离式 MoE 服务的自适应双向激活压缩）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 7.2
- **内容介绍**: 针对 Attention-FFN 分离（AFD）MoE 服务中激活在注意力池与 FFN 池之间往返传输的瓶颈，Tangra 提出动态选择边界精度的方法。其核心组件 Riptide 是双向边界编解码器，独立配置前向与返回路径的精度，将注意力侧编解码融合进残差加和 RMSNorm 内核，并通过 Hadamard 旋转（逆变换在加载时折叠进 FFN 输入权重）实现每步精度切换且无额外开销。在线步桶速率控制器按步类型剖析延迟，在用户质量预算内选择最小延迟的精度对。固定精度 Riptide 可降低中位每输出时间，且能适应 decode-only 与混合步之间高达 32 倍的负载波动。

#### 7. [DLeap: Scaling Parallel Speculative Decoding via Conditional Context Retrieval](https://arxiv.org/abs/2612.49871) （DLeap：通过条件上下文检索扩展并行投机解码）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.2
- **内容介绍**: DLeap 旨在解决投机解码中草稿并行性与 token 间因果性的矛盾。它将块并行草稿重新表述为候选召回后并行条件上下文检索：一次并行骨干前向传播为每个位置捕获紧凑候选池，然后条件细化层（CRL）并行查询缓存上下文以重新排序候选。角色对齐损失联合训练草稿器，优先骨干的候选召回和 CRL 的条件准确性。为避免高并发下浪费目标计算，DLeap 将 CRL 条件概率与轻量空候选探针结合，实现校准的动态验证，截断低接受率的草稿后缀。

#### 8. [[ggml-org/llama.cpp Release] b13887](https://github.com/ggml-org/llama.cpp/releases/tag/b13887) （llama.cpp b13887：HIP/CUDA 上每值一线程的 get_rows 优化（行宽≤32））
- **来源**: GitHub llama.cpp | **方向**: 高性能算子与图编译 | **评分**: 7.07
- **内容介绍**: 该版本针对 llama.cpp 中 HIP/CUDA 后端的 get_rows 算子进行了优化：对于行宽不超过 32 个值的行，采用每值一个线程的并行策略，替代原有的线程映射方式。这有助于提升嵌入查找、索引收集等内存访问密集型算子的并行度和带宽利用率，对推理中的 embedding 层和某些稀疏操作有直接加速作用。属于底层算子级别的常规性能改进。

#### 9. [The Gauge of Low-Precision Fast Matrix Multiplication](https://arxiv.org/abs/2612.50850) （低精度快速矩阵乘法的误差度量与修正）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 7.05
- **内容介绍**: 该论文研究用快速矩阵乘法（如 Strassen 类算法，用 7 次块乘替代 8 次）加速 LLM prefill 时的低精度数值问题。在 FP8 下，将大行加到小行会导致舍入误差破坏小行，且全局均方误差会掩盖该问题。作者在舍入误差模型下证明误差随行大小失配增长，并提出：先对每行归一化再混合、之后恢复尺度，以消除失配且不改变精确乘积；同时离线校准每层的混合系数以进一步降低量化误差，并融合行缩放与共享输入变换以保持运行时开销可忽略。在 8 个 6B-14B 模型上，长上下文 FP8 KL 散度相对基线降低约 35%，在 H20 上 prefill 延迟比融合标准 FP8 降低约 5%。

#### 10. [Cache Complete Cone Prefill for Local-Attention Decoders](https://arxiv.org/abs/2612.50232) （Cache Complete Cone Prefill：面向局部注意力解码器的精确预填充加速）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 7.05
- **内容介绍**: 针对局部注意力解码器（如 Mistral-7B）的预填充阶段存在大量对后续 token 无贡献的计算，提出 C3P 方法：从请求的 logits 和后续解码读取的缓存状态反向追踪依赖锥，仅执行锥内操作，并证明在实数算术下精确复现且是仅删除原操作调度中的最小方案。推导了每层需处理的 token 位置闭式表达式，揭示提示长度、注意力窗口和模型深度对节省量的影响。在 A100 上，相比已使用末层切片的 FlashAttention-2 基线，BF16 Mistral-7B 预填充延迟降低最高 10.6%，且增益在 vLLM 服务引擎内保持，并适用于 MoE 等混合模型，随提示长度增长。

#### 11. [Unified PyTorch+Triton lib for 1-layer shared KV cache inference and training](https://github.com/Zefan-Cai/LastKV) （统一的 PyTorch+Triton 库：支持单层共享 KV Cache 的推理与训练）
- **来源**: HN 11 pts | **方向**: KV Cache 与长上下文优化 | **评分**: 6.98
- **内容介绍**: 该 HN 讨论介绍了一个基于 PyTorch 和 Triton 的统一库，用于实现单层共享 KV Cache 的推理与训练。通过跨层共享 KV 缓存，可显著减少长上下文场景下的显存占用，并可能提升吞吐。库的设计兼顾训练与推理，利用 Triton 编写高效算子。虽然讨论热度不高，但共享 KV 是长上下文推理的重要优化方向，该工作提供了可复用的工程实现。

#### 12. [OARS-KV: Output-Aware Ranking with Query-Aware Static Allocation for Mixed-Precision KV Cache Quantization](https://arxiv.org/abs/2612.50003) （OARS-KV：面向混合精度 KV Cache 量化的输出感知排序与查询感知静态分配）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.98
- **内容介绍**: OARS-KV 提出一种混合精度 KV Cache 量化方法，离线固定一个掩码，将少量关键通道保留为 4-bit，无需在线评分。它使用新的输出感知分数 ERS 对每层通道排序，并利用现有的查询感知分数确定每层通道数。实验表明，大部分增益来自通道选择。在 1-1.7B 模型上，以每 key 元素额外 0.19 bit 的代价，恢复了均匀 2-bit 量化带来的 NLL 增加的 72%。最坏情况下困惑度比最佳对比方法高 1.1%，而最强竞争对手高 2.2%。在 7-8B 模型上，最坏差距为 0.3-0.7%。

#### 13. [LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex](https://arxiv.org/abs/2612.44721) （LLaDA3.0-Live：实时全双工语音交互中的监听、说话与任务委派）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.98
- **内容介绍**: LLaDA3.0-Live 是一个开源全双工语音到语音模型，集成流式音频编码器、7.9B MoE 语言主干（1.3B 激活）和流式音频解码器。为降低延迟，Thinker 在共享主干中联合优化自回归与块扩散目标以实现自投机解码，Talker 首帧延迟约 10ms，并支持韵律、情感、方言等细粒度控制。系统将对话与后台搜索/代理执行解耦，在 Artificial Analysis 对话动态基准上得分 94.3，中断与恢复延迟分别为 600ms 和 990ms，Full-Duplex-Bench v3 得分 53，流式语音合成质量超过 GPT-Realtime-2。

#### 14. [DChord: Schema-Aware Speculative Decoding for Structured Generation](https://arxiv.org/abs/2612.49951) （DChord：面向结构化生成的模式感知投机解码）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.9
- **内容介绍**: 针对结构化生成中现有投机解码方法为模式决定的结构 token 分配预测位置、导致不必要拒绝的问题，提出 DChord 框架。PairDraft 仅预测字段值和结束标记，通过解码状态编码器条件于当前位置，并用配对状态机在预测边界注入模式决定的结构以重建完整草稿。PairCut 在并发服务验证时将模式决定的结构视为确定，以可忽略的额外目标延迟提高接受长度。在 Qwen3.5-4B、Qwen3.6-35B-A3B 和 Gemma4-12B 上跨四个模式决定任务评估，优于自回归基线。

#### 15. [Understanding the Principles and Techniques of Efficient LLM Inference](https://arxiv.org/abs/2612.51084) （理解高效 LLM 推理的原理与技术：CPU/GPU 异构切换与调度分析）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.83
- **内容介绍**: 该论文系统分析了计算与内存流量如何塑造 LLM 在 CPU、GPU 及异构系统上的推理性能。核心贡献是建立了 prefill 与 decode 之间处理器切换的 handoff 阈值模型：当切换延迟随 prompt 长度线性增长时，识别出适合切换的 prompt 长度区间，并给出输出长度预测误差下的额外延迟上界及吞吐不确定性下的最坏情况阈值。在 20 个模型-设备配置的已发表数据上验证，19 个在名义条件下具有正 handoff 阈值，16 个在 ±5% 吞吐波动下仍保持正阈值。文章还将分析联系到权重表示、计算内核、内存管理、投机解码和调度等技术。

#### 16. [Timetable: Serving LLM Agents with Efficiency Contexts](https://arxiv.org/abs/2612.49771) （Timetable：基于效率上下文的 LLM Agent 高效服务系统）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.83
- **内容介绍**: 针对 LLM Agent 长会话中动作执行期间 KV Cache 闲置导致前缀命中率与并发度权衡的问题，提出 Timetable 服务系统。核心抽象是效率上下文（eCtx）：一个对未修改 Agent 不可见的影子上下文，复用会话上下文并追加历史观测到的动作时长作为环境反馈，利用模型自身预测动作持续时间。结合连续、块粒度的延迟或驱逐决策以及缓存感知调度，在本地和前沿模型上，eCtx 降低了时长加权的排序反转，提升了前缀命中率与并发效率。

#### 17. [LoopDive: Cross-Depth Coupling for Speculative Decoding in Looped Transformers](https://arxiv.org/abs/2612.50820) （LoopDive：循环 Transformer 中用于投机解码的跨深度耦合）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.83
- **内容介绍**: 针对循环语言模型（Looped LM）中投机解码的边界预测难题，LoopDive 提出跨深度耦合方法。它观察到验证边界虽难预测但易于保留：在验证阶段中途预览边界，并在剩余调用中起草。采样时，若采样边界的概率超过保留的均匀高度，则保留该边界，从而最大化连续检查间的不间断一致性，同时保持精确自回归采样。在 Huginn 模型上，相同草稿权重和运行时下，几何平均加速比从 LoopMax 的 7.32 倍提升至 8.80 倍。

#### 18. [ReCast: Compressing Recurrent Checkpoints with Three Inputs](https://arxiv.org/abs/2612.49620) （ReCast：用三个输入压缩循环检查点）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.83
- **内容介绍**: 针对混合语言模型在每个缓存分支点需恢复循环矩阵的问题，ReCast 提出一种检查点编解码器，利用短卷积层已存储的三个输入预测该矩阵，并通过学习测量修正、自适应每头缩放和稀疏离群值保护提升精度。在 Qwen3.5-2B 的 320 个留出请求上，ReCast-3 比双轴 4-bit 量化器减少 40% 循环存储（1.50 vs 2.50 MiB），平均总变差降低 29.6%，下一 token 准确率与基线差距在 0.12 个百分点内。在 2.5 GiB 容量受限评分队列中，吞吐提升 5.4%，p95 延迟从 388ms 降至 362ms。

#### 19. [PassFlow: Serving Looped LMs One Pass at a Time](https://arxiv.org/abs/2612.49994) （PassFlow：循环语言模型的一次一遍分布式服务系统）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 6.68
- **内容介绍**: 针对循环 Transformer（Looped LM）推理中权重共享但每遍需独立注意力历史、现有并行策略通信重复且 token 同步批处理导致浅层请求等待深层请求的问题，提出 PassFlow 分布式服务系统。按层调用划分展开模型，一次调度一个循环遍；每个 GPU 保留预填充阶段构建的 KV Cache，并在解码时本地批处理就绪的遍。在 8 张 H20 上运行四遍 Dory 与 256K 提示，解码速度比带分布式缓存的弹性序列并行快 2.07 倍，首 token 延迟增加 18.2%；在混合深度负载下，两遍请求的中位每 token 延迟降低 83%。

#### 20. [Does Calibration Data Matter for Static Key-Channel Selection in Mixed-Precision KV Cache Quantization?](https://arxiv.org/abs/2612.50015) （校准数据对混合精度 KV Cache 量化中静态关键通道选择重要吗？）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.68
- **内容介绍**: 该论文研究混合精度 KV Cache 量化中，离线选择 4-bit 关键通道时校准文本是否需要与推理文本匹配。实验表明，跨领域校准时仅 5-13% 的通道变化，随机 token 校准时变化 22-26%，但困惑度变化很小。在最大预算下，域内校准与 web 文本校准的困惑度差异在 ±0.5% 内（9 组中 8 组）。然而随机通道会导致困惑度增加 2.7-12.5%，准确率下降 3.9-14.2 点。通道交换实验表明，高排名通道贡献了大部分收益。在 7-8B 模型上，域内校准仍很少需要，但随机 token 校准在一个模型上失败。

#### 21. [From Requests to Programs: Agent-Aware Scheduling in vLLM-Router](https://vllm.ai/blog/2026-12-28-vllm-router-agent-aware-scheduling) （从请求到程序：vLLM-Router 中的 Agent 感知调度）
- **来源**: HN 17 pts | **方向**: 推理引擎与集群调度 | **评分**: 6.54
- **内容介绍**: Hacker News 热门讨论（17 points，0 comments），主题为 vLLM-Router 中面向 Agent 的调度，将请求视为程序而非孤立请求。由于摘要信息有限，具体技术方案与量化结果未在提供内容中展开，但涉及推理路由层对 Agent 工作负载的感知与调度优化。

#### 22. [Fast Tokens, Slow Agents: Diagnosing and Eliminating Harness Bottlenecks in Visual-Feedback Coding Agents](https://arxiv.org/abs/2612.50341) （快 Token，慢 Agent：诊断并消除视觉反馈编码 Agent 中的框架瓶颈）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.53
- **内容介绍**: 针对高解码速度（1100-1700 tok/s）下视觉反馈编码 Agent 任务仍耗时 15-50 分钟的现象，通过 21 次纵向会话与 9 组受控实验诊断瓶颈。发现：解码速度提升至 1566 tok/s 时，有状态框架端到端加速 14.7 倍，但裸框架中解码占比从 77.7% 降至 13.2%；内联截图通过前缀盐失效、串行 CPU 预处理和 100MiB VLM 缓存抖动使代理 TTFT 累积增加 10.6 倍；旧式重技能耗时是裸运行的 1.29-2.5 倍。提出无损双阶段方案与 HTTP 403 强制及预算豁免，将绕过从 45 降至 0，相同提示加速 1.82 倍。

#### 23. [Tikhonov Adapters: Backpropagation-Free Adaptation of Large Language Models via Self-Distillation](https://arxiv.org/abs/2612.49813) （Tikhonov 适配器：通过自蒸馏实现大语言模型的无反向传播适配）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.46
- **内容介绍**: Tikhonov 适配器提出一种无需反向传播的轻量级逐层残差分支，仅通过前向传播以闭式解求解。它适用于任何表示为隐藏状态差异的适配任务，内存接近推理。在上下文内化任务中，适配器运行最快，峰值内存降低最高 63%，并在多数基准上优于基于梯度的基线。在投机解码中，Tikhonov 适配器桥接了免训练探针和训练草稿器，其草稿器优于免训练基线，内存减少最高 3.4 倍，时间减少 5.6 倍。

#### 24. [EntroMCU: A Hardware-Algorithm Vision for LLM Inference on Microcontrollers](https://arxiv.org/abs/2612.50328) （EntroMCU：面向微控制器的 LLM 推理硬件-算法协同愿景）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.24
- **内容介绍**: 探索在仅有 1-2MB SRAM、无外部 DRAM、单核顺序执行、10-100mW 功耗的裸机微控制器上部署 100M-500M 参数 LLM（如 Gemma 3 270M）的可行性。提出三项关键技术：带熵编码权重传输的三值 GEMM 内核、SRAM/HyperRAM/Flash 的 KV 感知内存管理，以及 ExecuTorch 中的图操作集成。旨在突破当前 MCU 上仅能运行小于 15M 参数合成模型的限制，为超低功耗端侧推理提供硬件-算法协同设计路径。

#### 25. [[ggml-org/llama.cpp Release] b13895](https://github.com/ggml-org/llama.cpp/releases/tag/b13895) （llama.cpp b13895：chat 模板在 add_generation_prompt 为 false 时正确传递 Jinja 参数）
- **来源**: GitHub llama.cpp | **方向**: 推理系统综合架构 | **评分**: 5.81
- **内容介绍**: 该版本修复了 llama.cpp 中 chat 模板处理逻辑：当 add_generation_prompt 为 false 时，正确将该参数传递给 Jinja 模板引擎，并移除了相关测试。这属于推理引擎前端 prompt 构造的正确性修复，确保不同对话模板在生成与非生成场景下行为一致，避免因模板参数缺失导致的输出格式错误。对推理系统的稳定性和兼容性有间接价值，但不涉及核心计算或调度优化。

#### 26. [AQSpike: Efficient FPGA Hardware Generation for Spiking Neural Networks](https://arxiv.org/abs/2612.50180) （AQSpike：面向脉冲神经网络的高效 FPGA 硬件生成）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 5.72
- **内容介绍**: AQSpike 是一个开源的训练到 FPGA 框架，用于脉冲神经网络（SNN）。它学习突触权重和神经元状态的细粒度定点表示，并生成位精确、结构感知的 RTL。编译器支持全展开和时间复用同步数据流，通过分布式算术、稀疏感知 LUT6 打包和目标感知三进制加法器融合来优化常数算术。在五个基准上，RTL 仿真与量化软件模型位精确一致。在 MNIST 等任务上实现 0.17-2 微秒延迟，算术优化减少约 10-20% LUT 利用率。

#### 27. [How Hungry Is AI? Benchmarking Energy, Water, Carbon Footprint of LLM Inference](https://cacm.acm.org/research/how-hungry-is-ai-benchmarking-energy-water-and-carbon-footprint-of-llm-inference/) （AI 有多耗能？LLM 推理的能源、水与碳足迹基准测试）
- **来源**: HN 6 pts | **方向**: 推理系统综合架构 | **评分**: 5.68
- **内容介绍**: 该讨论关注 LLM 推理的能源、水资源和碳足迹基准测试，属于可持续性评估范畴，而非推理系统架构或性能优化。内容可能涉及不同模型和硬件下的能耗测量方法，但未提供具体的推理加速或系统设计细节。对于推理 Infra 工程师而言，这类工作有助于理解部署成本与环境影响，但技术深度有限。

#### 28. [[ggml-org/llama.cpp Release] b13888](https://github.com/ggml-org/llama.cpp/releases/tag/b13888) （llama.cpp b13888：Jinja 字符串长度、索引、切片与循环按字符而非字节计数）
- **来源**: GitHub llama.cpp | **方向**: 推理系统综合架构 | **评分**: 5.59
- **内容介绍**: 该版本修复了 llama.cpp 中 Jinja 模板引擎对字符串长度、索引、切片和循环的处理，改为按 UTF-8 字符而非字节计数，并简化了 UTF-8 字符辅助函数。这提升了多语言 prompt 模板的正确性，属于推理引擎前端文本处理的兼容性修复，对核心推理性能无直接影响。

#### 29. [Encoding Is Not Control: Which System-Prompt Rules Do Hybrid LLMs Read from Their Recurrent State?](https://arxiv.org/abs/2612.50760) （编码不等于控制：混合 LLM 从循环状态中读取哪些系统提示规则？）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 5.5
- **内容介绍**: 该工作研究混合语言模型仅保留少量注意力层 KV Cache、其余上下文压缩为固定大小循环状态时，系统提示规则究竟从何处读取。作者提出位置对齐的因子化缓存手术，将循环状态与注意力 KV 分别来自目标、中性或相反规则上下文，通过交互对比区分循环主导、KV 主导、协作和冗余四种机制。在四个开发者的七个混合模型上，语言规则在 Qwen3.5-4B/9B 中循环主导，在 2B、OLMo-Hybrid 和 Nemotron 中协作，在 Granite 中 KV 主导；Qwen3.5-4B 循环栈后四分之一中的 8-16 个头对语言规则必要且充分。

#### 30. [[ggml-org/llama.cpp Release] b13893](https://github.com/ggml-org/llama.cpp/releases/tag/b13893) （llama.cpp b13893：统一 Jinja 字符串默认过滤器与 default_value）
- **来源**: GitHub llama.cpp | **方向**: 推理系统综合架构 | **评分**: 5.44
- **内容介绍**: 该版本将 Jinja 模板引擎中重复的字符串默认值处理逻辑统一为 default_value，使关键字参数和未定义回退在字符串上也能正常工作，并增加了参数校验。这是推理引擎 prompt 模板解析层的代码重构与健壮性改进，不涉及模型计算、内存管理或调度等核心推理基础设施。

#### 31. [Scaffolding Compression, Not Latent Composition: Controlled GRPO Token Squeezing on a Variable-Loop Transformer](https://arxiv.org/abs/2612.51096) （脚手架压缩而非潜在组合：可变循环 Transformer 上的受控 GRPO Token 压缩）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 5.2
- **内容介绍**: 该工作研究可变循环 Transformer 在测试时通过垂直重复循环层而非水平延长 CoT 来分配计算。作者在 26.4B MoE 模型上固定权重、提示、LoRA 布局和种子，对程序生成的指针追踪任务进行受控 GRPO 实验。结果显示，预算压缩的 L=3 模型比 L=1 少用 30-37% token 且保持 95.8-100% 准确率；测试时减少循环次数会使 CoT 膨胀 63%，增加循环次数可提升未见深度准确率。但线性探针表明压缩并未实现潜在多跳组合，而是增强了起始节点的可解码性。

#### 32. [Cut without warning: long inputs erase safety rules in local language model programs](https://arxiv.org/abs/2612.50961) （无声截断：长输入在本地语言模型程序中抹除安全规则）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 4.98
- **内容介绍**: 测试六种本地推理程序在超长提示下的行为，发现 Ollama 0.40.26 和 KoboldCpp 1.127.1 默认静默删除系统提示规则，而 llama.cpp、LM Studio、llama-cpp-python 和 vLLM 返回错误。在八个 3-14B 聊天模型上，Ollama 的截断使规则违反率从 45% 升至 93%；Llama Guard 3 在截断后仍标记有害请求但几乎全归为第一类；Gemma 2 9B 在规则超出 4096 token 注意力窗口时丢失规则。提出通过设置或包装器缩短文档而非规则可消除损失。

#### 33. [[ggml-org/llama.cpp Release] b13897](https://github.com/ggml-org/llama.cpp/releases/tag/b13897) （llama.cpp 发布 b13897：gguf-py 检查 PTQ1_0 CLI 四维张量）
- **来源**: GitHub llama.cpp | **方向**: 低比特量化与精度优化 | **评分**: 4.7
- **内容介绍**: llama.cpp 的一个常规发布版本，主要更新为 gguf-py 在 PTQ1_0 命令行工具中检查所有四个张量维度。属于量化格式解析与工具链的细节修复，未涉及推理引擎核心调度、算子或系统架构的重大改进。

#### 34. [FIRMAS: An Evidence-Grounded Multi-Agent Review System for Quantamental Equity Allocation](https://arxiv.org/abs/2612.50755) （FIRMAS：面向量化基本面股票配置的基于证据的多智能体评审系统）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 3.5
- **内容介绍**: FIRMAS 是一个金融投资评审多智能体系统，包含 14 个 LLM 智能体，从分析师到投资委员会，撰写结合量化模型与基本面分析的股票评审。每个声明链接到检索证据，两个证据护栏检查分析师笔记和合成报告，标记无支持或矛盾的声明。在 2025 年 52 周回测中，组合净回报 58.03%，超过动量基准。LLM 推理成本总计 21.91 欧元，每份简报约 0.03 欧元。
