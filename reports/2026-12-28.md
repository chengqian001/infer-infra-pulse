# InferPulse 推理 Infra 每日雷达报告 (2026-12-28)

- **检索时间窗口**: `2026-12-26T10:00:00+08:00` 至 `2026-12-28T10:00:00+08:00`
- **全量相关收录**: 1 篇 | **深度精读讲解**: 1 篇

---

## 一、48 小时推理 Infra 热点全景导读

# 48 小时推理 Infra 热点全景导读（12.26–12.28）

本期收录量偏薄，仅一条高相关度技术博客，但信号值得记录。

**风向一：Apple Silicon 低比特算力被“手写内核”重新打开。** WholeChip 项目绕过 MLX 等高层框架，直接用 Swift 调用 Metal 4.1 底层 API，手写内核并显式调度内存与线程组，在 FP8 训练路径上相对 MLX 取得 2.1–2.4 倍加速，同时针对 M6 芯片做了硬件探针测试，验证了 FP8 在 Apple GPU 上的数值稳定性。其方法论——放弃框架抽象、直抵 Metal 4.1 新特性——对端侧推理同样成立：KV Cache 量化、低精度 GEMM 在 Apple 平台长期受限于框架封装，手写内核是当前最现实的突破口。

**风向二：端侧低精度从“训练实验”向“推理可复用”外溢。** 本期工作虽属训练侧，但 FP8 数值稳定性结论与 M6 探针数据可直接迁移至端侧推理的精度-吞吐权衡评估，是 Apple 生态推理 Infra 少见的底层实测参考。

**判断：** 本期无框架级架构演进或 KV Cache 方案集中涌现，属低密度窗口。建议持续跟踪 WholeChip 后续是否放出推理侧内核与 M6 实测细节——这可能是端侧 FP8 推理工程化的早期信号。

---

## 二、精选高价值论文与技术博客深度讲解 (1 篇)

### 精读 1：WholeChip：基于 Swift Metal 4.1 的 FP8 训练实现（较 MLX 提速 2.1–2.4 倍）与 M6 探针
- **英文原标题**: Show HN: WholeChip – Swift Metal 4.1 FP8 training (2.1–2.4× MLX) & M6 probes
- **来源 / 类型**: Hacker News (blog) | **细分方向**: 异构硬件与端侧推理
- **综合评分**: 6.24 (AI 价值分: 5.8 / 热度分: 7.51)
- **原文链接**: https://github.com/RavenscarAI/WholeChip

# WholeChip 深度阅读与详细讲解报告

> **原始标题**：Show HN: WholeChip – Swift Metal 4.1 FP8 training (2.1–2.4× MLX) & M6 probes
> **作者**：Barnaby Carter-Scofield & Jo Fletcher（Ravenscar AI）
> **仓库**：https://github.com/RavenscarAI/WholeChip （AGPL-3.0 + 商业双许可，DOI: 10.5281/zenodo.25623941）

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：WholeChip 是一套用**零依赖纯 Swift** 从零重写的 Apple Silicon 训练/推理引擎，它把 M6 芯片上"标准 Mac ML 工具链基本闲置"的两块硬件——**GPU 的 8-bit FP8 (E4M3) NAX 矩阵单元**与**16 核 Apple Neural Engine (ANE)**——同时榨干，通过 **Metal 4.1 `matmul2d` FP8 内核 + 延迟激活缩放 + 直接设备 FlashAttention-2 + BF16 梯度/AdamW 动量 + ANE‖GPU 流水线蒸馏**，在**一台 16 GB 的 M6 Mac mini** 上把 Stories110M 训练吞吐从 MLX 的 13.8k tok/s 拉到 **32.9k–34.3k tok/s（2.38–2.40×）**，400 步收敛墙钟时间缩短 **1.66×**，且 held-out 验证损失仅差 **+0.028 nats**。

**核心问题**：Apple Silicon 上主流训练栈（MLX / MPS）在训练时**只用了 GPU 的 FP16/BF16 路径**，FP8 硬件单元和 ANE 基本空转；同时 M6 上 MLX 的 `glimmer_trellis.py` 甚至**编译失败**（`get_destination_cooperative_tensor` 无匹配重载），非 NAX Mac 还会回退到 `plain()` 分配 265 MB FP16 稠密矩阵。

**核心创新手段**（四层叠加）：
1. **Metal 4.1 (0x40001) FP8 E4M3 NAX `matmul2d`（64×128, sg=4）+ 延迟激活缩放**；
2. **Direct-Device NAX FlashAttention-2**（前向 6.25 KB / 反向 8.25 KB SRAM）+ 融合 QKV / W13 + 合并转置 `wLMHead_T`；
3. **硬件 BF16 2D 梯度与 AdamW 动量**（Stories110M 省 755 MB，28L 447M 省 2.62 GB）；
4. **单 BLOBFILE 冻结 ANE Teacher 与 FP8 GPU Student 并发流水线**（ANE 116.9 ms ‖ GPU 147.0 ms = **1.80× 流水线增益**）。

**硬核收益数字**：
| 指标 | 数值 |
|---|---|
| Stories110M b=8,m=4 FP8 vs MLX BF16 | 32,876 vs 13,837 tok/s（**2.38×**） |
| b=8,m=8 | 34,251 vs 14,263 tok/s（**2.40×**） |
| 400 步墙钟 | 108.2 s vs 180.0 s（**1.66×**），val 3.2388 vs 3.2105 |
| 同内核 4096³ 控制实验 | FP8 35.45 TF vs FP16 17.46 TF（**2.03×**）；全芯片 FP8+ANE+CPU **42.03 TF**（2.22× MPS FP16） |
| Qwen3-0.6B-MHA 同 batch | 8,794 vs 4,916 tok/s（**1.79×**） |
| 30B Muse Glimmer 2-bit 推理 | 26.97–103.73 tok/s vs solo 16.35–17.38 tok/s（**1.55×–6.34×**） |

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 硬件侧的"半张芯片闲置"问题

Apple Silicon 的算力版图在 M6 上出现了**三块异构算力**：GPU（含 FP8 NAX 单元）、ANE（16 核）、CPU（AMX/SME）。但标准 Mac ML 工具链的现状是：

- **MLX 0.33.0** 在 4096³ 上只跑出 **15.26 TF (FP16) / 15.30 TF (BF16)**，而同一块 GPU 的 Metal 4.1 NAX `matmul2d` FP16 控制组能到 **17.46 TF（冷启动）/ 15.92 TF（热态）**，FP8 更是 **35.45 TF / 32.75 TF**。也就是说 MLX 连 GPU 的 FP16 峰值都没吃满（0.84–0.85× MPS FP16），更别说 FP8。
- **ANE 完全没参与训练**。ANE 单独跑 FP16 4×conv1x1 2048×2048×256 能到 **15.56–17.85 TF**，与 GPU 同量级，但训练框架里它基本是"死硬件"。
- **CPU 的 AMX/SME** 只有 2.11 TF，单独看微不足道，但在全芯片聚合时是"免费的边际算力"。

### 2.2 为什么之前的方案不够好

1. **精度路径受限**：MLX/MPS 训练默认 FP16/BF16，FP8 的 2× 算力红利完全没吃到。而 FP8 训练的核心难点是**缩放因子（scaling factor）的放置**——如果每步都做激活量化+反量化同步，延迟会吃掉算力收益。
2. **内存墙**：16 GB 统一内存是硬约束。FP32 梯度 + FP32 AdamW 动量在 28L 447M 模型上要多占 **2.62 GB**；MLX 的 `mx.compile` 展开在 16 GB 上 Trial 1–2 直接**触发内存压力**（原文明确记录 b=8,m=8 的 Trial 1–2 因 unrolled `mx.compile` 内存压力失败，Trial 3 才成功）。
3. **Attention 的 SRAM 与访存**：标准实现把 QKV 写回 HBM 再读，FlashAttention-2 的收益在端侧小模型上被 kernel launch 开销稀释；需要**直接设备（direct-device）** 的 NAX 版本把 SRAM 压到 6.25 KB 前向 / 8.25 KB 反向。
4. **ANE 的私有 API 陷阱**：`AppleNeuralEngine.framework` / `Espresso.framework` 是**未文档化私有接口**，macOS 27.2 改过行为，且有一堆反直觉约束（见 §3.4），没有工程化封装根本用不起来。
5. **30B 模型在 16 GB 上的推理**：`glimmer_trellis.py` 在 macOS 27.2.1 M6 上**编译失败**；非 NAX Mac 回退 `plain()` 时**每个 FFN slab 分配 265 MB FP16 稠密矩阵**，直接 OOM。

### 2.3 瓶颈归类

| 场景 | 瓶颈类型 | 具体表现 |
|---|---|---|
| FP16 训练 | **Compute-bound（但算力未吃满）** | MLX 仅 0.84× MPS FP16 峰值 |
| FP8 训练 | **Scaling 同步开销 + 内存带宽** | 激活缩放若同步会抵消 2× 算力 |
| 16 GB 内存 | **Memory capacity-bound** | FP32 梯度/动量 + unrolled compile 爆内存 |
| Attention | **SRAM/访存 + launch 开销** | 需 direct-device 融合 |
| ANE 训练 | **API 约束 + 数据搬运** | 私有 API、BLOBFILE 打包、CPU 中转 |
| 30B 推理 | **权重带宽 + 量化 kernel 编译** | 265 MB/slab 稠密回退、Trellis 编译失败 |

---

## 3. 核心架构与关键技术深潜 (How It Works — 重点详讲)

### 3.1 整体分层架构

```
┌─────────────────────────────────────────────────────────────┐
│  WholeChip.app  (SwiftUI + Swift Charts, 原生 macOS 界面)     │
├─────────────────────────────────────────────────────────────┤
│  ServingEngine   │  HybridEngine      │  Engine              │
│  (Metal 3.0/4.1  │  (Metal 4.1 FP8    │  (Dynamic-weight ANE │
│   + ANE 合成权重  │   NAX + FlashAttn2 │   transformer blocks │
│   仿真器)         │   + BF16 grad/Adam)│   PersistentANELM)   │
├─────────────────────────────────────────────────────────────┤
│  Reference (FP32 CPU/Accelerate 参考算子 + 有限差分梯度校验)   │
├─────────────────────────────────────────────────────────────┤
│  Bridge + BridgeObjC (170 行)                                │
│   · dlopen / NSClassFromString 动态解析 _ANEInMemoryModel     │
│   · page-aligned 零拷贝 IOSurface ↔ MTLBuffer 共享            │
│   · 单 BLOBFILE 权重打包                                      │
└─────────────────────────────────────────────────────────────┘
```

**关键设计哲学**：**零第三方 Swift 包**，全部用 `dlopen` + `NSClassFromString` 在运行时解析私有框架，因此 **SIP 保持开启**也能跑（不需要关闭系统完整性保护）。

### 3.2 FP8 训练内核：Metal 4.1 NAX `matmul2d` + 延迟激活缩放

**内核配置**：`metal_fp8_e4m3_format`，`matmul2d`，tile **64×128**，`sg=4`（simdgroup 数 4）。

**为什么是 64×128 / sg=4**：这是 NAX（Neural Accelerator eXtension）矩阵单元的寄存器/SRAM 分块甜点——64×128 的 tile 让每个 simdgroup 负责 16×128 的输出条带，4 个 simdgroup 覆盖 64 行，正好匹配 NAX 的吞吐粒度。原文的 4096³ 控制实验证明这个配置在 FP8 下达到 **35.45 TF（冷）/ 32.75 TF（热）**，是 FP16 同内核（17.46 / 15.92 TF）的 **2.03–2.06×**，接近 FP8 理论 2× 算力比。

**延迟激活缩放（Delayed Activation Scaling）**——这是 FP8 训练能真正提速的关键：

FP8 E4M3 的动态范围极窄（约 $[-448, 448]$，尾数 3 bit），激活值必须按 tile 或按 tensor 量化：

$$
\hat{A} = \text{quant}_{E4M3}\!\left(\frac{A}{s_A}\right), \qquad \hat{W} = \text{quant}_{E4M3}\!\left(\frac{W}{s_W}\right)
$$

$$
C \approx s_A \cdot s_W \cdot (\hat{A} \cdot \hat{W})
$$

朴素做法是**每步同步计算 $s_A$（amax 归约）→ 量化 → matmul → 反量化**，其中 amax 归约是一次全 tensor 的 reduction，会插入 GPU pipeline stall。**延迟缩放**的做法是：用**上一步（或上一步的滑动估计）的 $s_A$** 来量化当前激活，把 amax 归约**推迟到下一个 kernel 的尾部或与 matmul 重叠**，从而让 matmul 的发射不被 reduction 阻塞。代价是缩放因子有一拍的滞后，但因为激活分布在小 batch 训练中变化平滑，实测精度损失可忽略（见 §4 的 +0.028 nats）。

**BF16 梯度与 AdamW 动量**：这是内存优化的核心。梯度 $g$ 和动量 $m, v$ 全部用 BF16 存储：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t, \quad v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2
$$

$$
\theta_t = \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon}
$$

BF16 相对 FP32 省一半字节：Stories110M 省 **755 MB**，28L 447M 省 **2.62 GB**。BF16 的 8-bit 指数与 FP32 相同，所以动量这种跨数量级变化的量不会溢出，只是尾数精度从 23 bit 降到 7 bit——对 AdamW 的二阶矩估计足够。

**自动 FP16 回退**：`supportsHardwareFP8()` 的判据是**实测 FP8 matmul2d 相对 FP16 是否 ≥ 1.15×**。在 M1 上实测 FP16 1.99 TF vs 模拟 FP8 1.62 TF（FP8 反而慢），于是自动留在 FP16 路径。这是一个很工程化的设计——**不信任硬件标志位，信任实测**。

### 3.3 Direct-Device NAX FlashAttention-2

**SRAM 占用**：前向 **6.25 KB**，反向 **8.25 KB**。这个数字极小，说明它是为端侧小 head dim / 小序列块设计的——把 Q/K/V tile 全部驻留在 NAX 的片上 SRAM，避免 HBM 往返。

标准 FlashAttention-2 的 online softmax 递推：

$$
m_i^{\text{new}} = \max(m_i, \tilde{m}_i), \quad \ell_i^{\text{new}} = e^{m_i - m_i^{\text{new}}} \ell_i + \sum_j e^{\tilde{s}_{ij} - m_i^{\text{new}}}
$$

$$
O_i^{\text{new}} = \frac{e^{m_i - m_i^{\text{new}}} \ell_i O_i + \sum_j e^{\tilde{s}_{ij} - m_i^{\text{new}}} V_j}{\ell_i^{\text{new}}}
$$

WholeChip 的"direct-device"含义是：**不经过 MPS 的中间 buffer，直接在 NAX 设备内存上完成 QK^T → softmax → PV 的融合**，配合 **融合 QKV 投影**（一次 kernel 出 Q、K、V 三个矩阵）和 **融合 W13**（SwiGLU 的 gate+up 投影合并），把 transformer 层的 kernel launch 数压到最低。另外 `wLMHead_T` 做了**合并转置（coalesced transposed）**，解决 LM head 权重转置访问的 bank conflict。

### 3.4 ANE 私有 API 的工程化封装与"踩坑清单"

这是全文最有工程价值的部分之一。WholeChip 用 `Bridge + BridgeObjC`（仅 170 行）做三件事：

1. **运行时符号解析**：`dlopen("AppleNeuralEngine.framework")` + `NSClassFromString("_ANEInMemoryModel")`，绕过编译期头文件依赖；
2. **零拷贝共享**：`IOSurface ↔ MTLBuffer` 按页对齐映射，GPU 写、ANE 读不需要 CPU 拷贝；
3. **单 BLOBFILE 权重打包**：ANE 的权重以 BLOBFILE 格式加载，WholeChip 把整个 transformer 层打包进**一个** `_ANEInMemoryModel` 程序（而不是每算子一个），减少编译与加载开销。

**原文记录并 CPU-FP32 参考验证的 ANE 行为约束**（这些是"文档里查不到、只能试出来"的）：

| 约束 | 说明 |
|---|---|
| **two-BLOBFILE rejection** | 某些配置下 ANE 拒绝双 BLOBFILE 输入 |
| **stale cached weights** | 文件重写后 + unload/reload 会读到**陈旧缓存权重**——必须显式失效 |
| **alphabetical multi-output ordering** | 多输出按**字母序**返回，不是声明序 |
| **_ANECompiler 拒绝 `constexpr_affine_dequantize` (int8)** | int8 仿射反量化不被编译器接受 |
| **`constexpr_lut_to_dense` (4-bit LUT) 可执行** | CPU 验证：`cos = 1.000000`，`maxErr = 0.0004`，**lo-nibble-first** 打包，编译 19.7 ms，eval 169.9 µs；0.52 MB vs 2.10 MB 输入 blob |

最后一条特别值得注意：4-bit LUT 权重在 blob 里是 0.52 MB，但输入 blob 是 2.10 MB——原文诚实注明"**编译期在 `aned` 内部的内存膨胀从用户态不可观测**"，即 ANE 编译时可能把 LUT 展开成稠密，这部分内存开销你测不到但确实存在。

**空间批处理（spatial batching）**：`aneBatch=8`，把 batch 维度映射到 ANE 的空间维度上并行，这是 ANE 提升利用率的常规手法。

### 3.5 ANE‖GPU 流水线蒸馏（Pipelined Distillation）

这是"WholeChip"名字的由来——**整块芯片同时干活**。

**执行流程**：
```
时间 →
GPU (Student, FP8):  [step t 前向+反向]  [step t+1 前向+反向] ...
ANE (Teacher, 冻结):      [step t 前向]        [step t+1 前向] ...
                          ↑ 提前一步，与 GPU 重叠
```

Teacher 是**冻结的**（`FrozenANETeacher`，单 BLOBFILE），所以只需要前向；Student 在 GPU 上做 FP8 前向+反向。Teacher 的输出（hidden states / logits）通过 **KL 散度** 监督 Student：

$$
\mathcal{L} = \mathcal{L}_{\text{CE}}(y, p_{\text{student}}) + \lambda \, D_{\text{KL}}\!\left(p_{\text{teacher}} \,\|\, p_{\text{student}}\right)
$$

**实测流水线增益**：GPU 147.0 ms ‖ ANE 116.9 ms → **1.80×**（相对串行 147.0 + 116.9 = 263.9 ms，实际 147.0 ms，即 $\frac{263.9}{147.0} \approx 1.80$）。

**诚实的代价核算**（原文明确写出）：
- 加 Teacher 后端到端吞吐从 **73,766 → 55,718 tok/s（−24.5%）**；
- 原因：GPU 还要算 Teacher 的 **V=32k LM-head + KL loss**，且 **Teacher hidden states 目前要经 CPU 中转做 RMSNorm/transpose**（这是明显的优化空间）；
- 在 `--mode hybrid` 数据并行下，**纯 GPU FP8（32.9k tok/s）在热态下反而优于 hybrid（~21.6k tok/s）**——说明流水线蒸馏的收益是"精度换吞吐"，不是"免费加速"。

**精度收益**：150 步蒸馏后 Student held-out val loss **4.0429 vs 无 Teacher 基线 4.0686**（Teacher 自身训到 3.4427）。即用 24.5% 吞吐换 0.026 nats 的验证损失改善。

### 3.6 30B 推理路径：Trellis 内核修复 + DFlash-2 投机解码

**问题**：`glimmer_trellis.py` 在 macOS 27.2.1 M6 上编译失败（`no matching member function for call to 'get_destination_cooperative_tensor'`），作者提交的 Metal 4.1 修复已被 NetProjects 上游合并（commit `2d96c0e`，12 月 26 日）。非 NAX Mac（M1–M4）回退 `plain()` 时**每个 FFN slab 分配 265 MB FP16 稠密矩阵**。

**WholeChip 的补丁**（`scripts/trellis_kernels.py`，49/49 测试通过）：
- **纯 Metal 3.0 `simdgroup_half8x8` 非 NAX 内核**：在 M6 上强制走非 NAX 路径实测，M=2..32 范围内比 `plain()` 快 **1.17×–10.35×**，临时内存 **0–1.3 MB vs 265 MB**，`cos ≥ 0.999999`；
- **融合 M6 NAX MLP/Attention/RMSNorm 内核**。

**DFlash-2 投机解码 runner**（自定义 MLX 实现）：
- `mx.set_wired_limit()` **内存钉住**（防止 16 GB 下 swap）；
- **加载期 shader 预热**；
- **Q3（8.89 GB active）/ Q4（9.21 GB）drafter 重量化**；
- **自适应块大小 B=8..16**；
- **64 MB Metal buffer cache 上限**；
- 16K–24K 输出上限、HF commit SHA 钉住、真实 `sysctl vm.swapusage` 遥测、thinking-budget 预留。

**投机解码的收益来源**：原文明确指出 1.55×–6.34× 的加速"**主要由 Meta 的 DFlash-2 drafter 驱动**"，而 WholeChip 的融合只贡献 solo M=1 的 **+5.3%–9.5%**（15.58–15.93 → 16.41–17.37 tok/s）。这是一个非常诚实的归因。

**投机解码的数学**：draft 模型生成 $\gamma$ 个候选 token，target 模型一次前向验证，接受概率 $\alpha$，期望加速比约为：

$$
\mathbb{E}[\text{speedup}] \approx \frac{1 - \alpha^{\gamma+1}}{(1-\alpha)(1 + \gamma \cdot c_{\text{draft}}/c_{\text{target}})}
$$

其中 $c_{\text{draft}}/c_{\text{target}}$ 是 draft 与 target 单步成本比。DFlash-2 的 4-bit drafter 成本极低，所以 $\gamma$ 可以取大，加速比高。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

### 4.1 测试平台

- **主平台**：Apple M6 Mac mini（`Mac18,5`），**16 GB 统一内存**，macOS 27.2.1 (26B131)，**SIP 开启**；
- **对照平台**：Apple M1（macOS 27.3 26C62），用于验证非 NAX 回退路径；
- **模型**：Stories110M (134.11M)、Qwen3-0.6B-MHA (447.28M, 28L, V=32k)、WholeChip-50M (60.04M)、Meta Muse Glimmer 1.5 30B (2-bit LayerFit TCQ)；
- **基线**：Python MLX 0.33.0 (BF16)、MPS FP16、Metal 4.1 NAX FP16 控制组。

### 4.2 训练吞吐（Warm Medians）

| 模型 & 模式 | 配置 | 中位吞吐 | 对比 |
|---|---|---|---|
| Stories110M, MLX bf16 | b=8,m=1 | 12,725 tok/s | 基线（3 trials） |
| Stories110M, WC FP16 | b=8,m=1 | 15,980 tok/s | **1.26× MLX** |
| Stories110M, WC FP8 NAX | b=8,m=1 | 26,549 tok/s | **2.09× MLX / 1.66× WC FP16** |
| Stories110M, MLX bf16 | b=8,m=4 | 13,837 tok/s | 基线 |
| Stories110M, WC FP8 NAX | b=8,m=4 | **32,876 tok/s** | **2.38× MLX** |
| Stories110M, WC FP8 NAX | b=8,m=8 | **34,251 tok/s** | **2.40× MLX**（T3: 14,263） |
| Qwen3-0.6B-MHA, FP16→FP8 | b=4,m=4 | 4,916 → 8,794 | **1.79× 同 batch**（b=8,m=4 达 9,334） |
| WholeChip-50M, Student alone→+Teacher | b=8,m=4 | 73,766 → 55,718 | val 4.0429 vs 4.0686 |

**关键观察**：
- **FP8 相对同引擎 FP16 的增益是 1.66×（m=1）**，而相对 MLX 是 2.09×——说明**约 1.26× 来自引擎本身（融合/内存优化），约 1.66× 来自 FP8**，两者相乘 ≈ 2.09×。这是很好的归因分解。
- **m=8 时 MLX 的 Trial 1–2 因 unrolled `mx.compile` 内存压力失败**，只有 Trial 3 成功——16 GB 内存墙是真实约束。
- **Qwen3-0.6B 的 1.79× 低于 Stories110M 的 2.38×**，因为 447M 模型更大、Attention 占比更高，FP8 的 matmul 收益被非 matmul 部分稀释。

### 4.3 400 步收敛曲线（精度 A/B）

| 指标 | FP8 | FP16 |
|---|---|---|
| 墙钟时间 | **108.2 s** | 180.0 s |
| 吞吐 | 31,382 tok/s | 18,645 tok/s |
| Held-out val loss | **3.2388** | 3.2105 |
| 差值 | **+0.028 nats** | — |

**精度差距在缓慢扩大**：step 150 时 −0.012，step 300 时 +0.014，step 400 时 +0.028。原文诚实指出这是"still widening slowly"——意味着**长训练下 FP8 的精度劣势可能继续累积**，这是 FP8 训练的经典问题（量化噪声在权重更新中累积）。

**重要免责声明**：原文明确说明这个对比**不是纯净的精度 A/B**——FP8 路径同时包含了 `matmul2d` attention/QKV 融合和 BF16 梯度/动量（vs MPS + FP32 梯度/动量）。**纯净的精度 A/B 是同内核 4096³ 控制实验**。

### 4.4 全芯片合成算力控制实验（`ne-probe --whole-chip --trials 3`）

| 配置 | 冷启动中位 | 热态中位 | vs MPS FP16 |
|---|---|---|---|
| CPU Solo (AMX/SME FP32 1024³) | 2.11 TF | 2.10 TF | 0.11–0.12× |
| MLX 0.33.0 FP16/BF16 (4096³) | — | 15.26 / 15.30 TF | 0.84–0.85× |
| Metal 4.1 NAX matmul2d FP16 | 17.46 TF | 15.92 TF | 0.88–0.92× |
| ANE Solo (FP16 4×conv1x1 2048³×256) | 15.56 TF | 17.85 TF | 0.82–0.99× |
| **MPS FP16 Solo (4×2048³)** | **18.96 TF** | **18.07 TF** | **1.00×** |
| FP16 GPU + ANE + CPU 同时 | 30.84 TF | 27.95 TF | 1.55–1.63× |
| **Metal 4.1 NAX FP8 E4M

---

## 三、48 小时全量相关内容清单与简介 (1 篇)

#### 1. [Show HN: WholeChip – Swift Metal 4.1 FP8 training (2.1–2.4× MLX) & M6 probes](https://github.com/RavenscarAI/WholeChip) （WholeChip：基于 Swift Metal 4.1 的 FP8 训练实现（较 MLX 提速 2.1–2.4 倍）与 M6 探针）
- **来源**: HN 23 pts | **方向**: 异构硬件与端侧推理 | **评分**: 6.24
- **内容介绍**: 该项目在 Apple Silicon 上使用 Swift 直接调用 Metal 4.1 底层 API，实现 FP8 低精度训练路径，并针对 M6 芯片做了硬件探针测试。作者报告相较 MLX 取得 2.1–2.4 倍加速，核心思路是绕过高层框架抽象、以手写 Metal 内核与显式内存/线程组调度榨取 GPU 算力，同时验证 FP8 在 Apple GPU 上的可行性与数值稳定性。内容偏训练侧与端侧实验，对推理 Infra 的直接参考价值有限，但展示了 Metal 4.1 新特性与 Apple 芯片低比特算力的工程潜力。
