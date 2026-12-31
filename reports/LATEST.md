# InferPulse 推理 Infra 每日雷达报告 (2026-12-31)

- **检索时间窗口**: `2026-12-29T10:00:00+08:00` 至 `2026-12-31T10:00:00+08:00`
- **全量相关收录**: 79 篇 | **深度精读讲解**: 4 篇

---

## 一、48 小时推理 Infra 热点全景导读

# 48 小时推理 Infra 热点全景导读（12.29–12.31）

**风向一：KV Cache 压缩从"省内存"走向"可证明正确"。** 本期最密集的战场。FaP 用免训练多主成分基变换编码，3 bit 下保住 73–83% LongBench 答案，20 组对比全胜；PinForge-QuasiQuant 抓住第 0 层 Key 的极端 DC 偏置（能量占比 99.95%），先减均值再旋转，4-bit 下 KV 缩 3.86x、速度仍达 BF16 的 86%。更值得关注的是 InvariKV 把"位级可复现"作为设计约束，用 4-bit 驱逐缓存 + 调度不变性，在内存压力下反超 vLLM 最快非可复现模式 1.08–1.32x——可复现性不再是性能税。

**风向二：投机解码进入"结构性反思"期。** 一篇系统分析给 MoE 目标泼了冷水：验证需加载草稿 token 专家并集，真实草稿下 MoE 加速反降 10%。但工程侧仍在推进：DStream 用目标隐藏状态渐进可用性边验证边细化草稿（贪心最高 5.56x）、Bifocal 把私有草稿 KV 砍掉 99.6% 以上、RelaySpec 用线性映射让冻结草稿跨模型复用（vLLM 中单草稿服务三模型达 2.91–3.83x）、FLASHLight 重新定义 W4A4 草稿为"为验证器选表示"。

**风向三：异构硬件与多模态生成服务化提速。** vLLM-Omni 双线推进：MAGI-2（开源最大 MoE 扩散模型）Day-0 支持，以及 Cloud TPU v7x 后端（Pallas 注意力 + CFG 并行）；Meta/AMD 用 TLX 内核在 MI350X 上把 MXFP4 解码 TPOT 提升 19–61%；REDKNOT-MLA 在 8x Ascend 950DT 上做跨前缀深度状态复用，直击多智能体 44–69% 的未命中 prefill。

**一句话总结：** 压缩与投机两条主线都在从"堆技巧"转向"守约束"——正确性、可复现性、验证器一致性成为新的优化目标函数。

---

## 二、精选高价值论文与技术博客深度讲解 (4 篇)

### 精读 1：MAGI-2 在 vLLM-Omni 上的 Day-0 支持：开源最大 MoE 扩散模型服务化
- **英文原标题**: MAGI-2 on vLLM-Omni: Day-0 Support for OpenSource Largest MoE Diffusion Model Dec 29, 2026 · 35 min read Serving MAGI-2 on vLLM-Omni. We measured how expert precision, sparse attention and weight prefetching affect memory use and generation time.
- **来源 / 类型**: vLLM Official Blog (blog) | **细分方向**: 推理引擎与集群调度
- **综合评分**: 7.76 (AI 价值分: 8.2 / 热度分: 6.5)
- **原文链接**: https://blog.vllm.ai/blog/2026-12-29-magi2-day0

# MAGI-2 on vLLM-Omni 深度阅读报告：开源最大 MoE 扩散模型的服务化工程解剖

> **论文/博客**：vLLM Official Blog《MAGI-2 on vLLM-Omni: Day-0 Support for OpenSource Largest MoE Diffusion Model》
> **核心命题**：当扩散模型从"单卡小模型"走向 **482B 参数、MoE 路由、音视频联合去噪** 的生成式负载时，推理系统会撞上哪些新墙？vLLM-Omni 的 Day-0 支持给出了第一份可复用的工程答案。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**它解决了什么核心问题**：MAGI-2 是 Sand.ai 的 482.26B 参数扩散 Transformer（DiT），其中 **463.86B 是路由专家参数**，单次前向却只激活 26.72B（含 14.50B 路由参数）。在 8 卡 B300 上，仅 36 层 MoE 的 BF16 路由权重就占 **864 GiB（每卡 108 GiB）**，叠加 226,800 个视频 token 的稠密注意力（每头 51.4B token 对），显存与算力双双爆炸。传统 vLLM 的 PagedAttention + 连续批处理范式是为自回归 LLM 设计的，无法直接承载"多模态联合序列 + 每步全量重算 + 专家权重海量常驻"的扩散负载。

**核心创新手段**（四板斧）：
1. **按路由头切分专家（Expert Sharding by Routing Head）**：16 个路由头各管 256 专家池，8 路 Ulysses 下每 worker 独占 2 个头及其 512 专家，使专家选择与加权归约完全本地化，All-to-All 只传 512 维向量而非 8 个专家输出。
2. **FlashInfer 路由专家内核 + 多精度量化**：BF16 → MXFP8 → NVFP4，把峰值显存从 173.42 GiB 压到 89.41 GiB（**-48.4%**，绝对值 -84.01 GiB）。
3. **Sol-Attn 块稀疏注意力**：64-token 分块，用块均值/和做代理估计，仅对超阈值块做全 token 级注意力；音视频/文本/参考块强制稠密。
4. **分布式逐层卸载（DLO）+ 双缓冲预取**：常驻层与流式层交错排布，用 copy stream 在计算层之间隐藏权重搬运。

**硬核收益数字**：
- 显存：NVFP4 峰值 **89.41 GiB** vs BF16 173.42 GiB（**-48.4%**），生成时间几乎不变（113.36 → 111.58 s，作者明确声明单次计时、不承诺 1.78 s 可复现）。
- 注意力算子：93,795 token 下 Sol-Attn 相对 FlashAttention-2 达 **3.55×（RTX PRO 6000）/ 3.31×（RTX 5090）**。
- 端到端（8×RTX PRO 6000）：三组输入几何平均服务时间 162.74 → 106.47 s（**1.53×，-34.6%**）。
- 离线延迟（8×B300）：三组中位数均值 131.12 → 120.57 s（**-8.0%**）；4×B300 从 306.87 → 246.03 s（**-19.8%**）。
- 预取隐藏率：4×B300 上 **99.06%** 的权重拷贝时间与计算并行。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 负载画像：这不是 LLM，是"多模态联合去噪"

先看 MAGI-2 的请求形态。一个 10 秒 720p@25fps 的 café 片段：
- 250 帧 → latent 网格 **63 个时间片 × 45 × 80 空间位置 = 226,800 视频 token**；
- 对应音频仅 **431 token**；
- 文本 + 参考输入再叠加，总序列轻松破 227K。

40 层 Transformer 在 16 个去噪步中**每步都更新音视频双流**，且注意力跨模态——这是"声音要对齐杯子落碟的动作"的物理前提。关键差异在于：**扩散去噪没有 KV Cache 复用**，每一步都是全序列重算，序列长度即算力与显存的双重乘数。

### 2.2 三重物理瓶颈

**瓶颈一：专家权重的 HBM 容量墙（Memory Capacity-bound）**
每个专家有 3 个权重矩阵连接宽度 512 ↔ 2048，BF16 下 **6 MiB/专家**。36 层 × 4,096 专家 × 6 MiB = **864 GiB**。8 卡均摊 108 GiB/卡——这还没算注意力、共享专家、文本编码器、VAE 解码器。B300 单卡 HBM 约 288 GiB 级别，看似够，但叠加激活、KV、解码器后立刻吃紧；H100/H200 则必须卸载。

**瓶颈二：注意力的 O(T²) 算力墙（Compute-bound）**
226,800² ≈ 5.14×10¹⁰ token 对/头。64 个 query head 下这是天文数字。且扩散模型**不能像 LLM 那样靠 KV Cache 摊薄**——每步都要重算全量注意力。

**瓶颈三：MoE 的 All-to-All 通信与权重搬运墙**
路由是 per-token、per-head 的：每个 token 在每层激活 16 头 × 8 专家 = **128 / 4,096 专家**，且下一个 token 选的集合完全不同。这意味着权重访问模式高度随机，且跨卡通信不可避免。更糟的是：**稀疏路由只减少计算量，不减少权重占用**——463.86B 参数必须全部可达。

### 2.3 之前的方法为什么不够好

- **标准 vLLM**：为自回归 LLM 设计，PagedAttention 假设 KV 可复用、连续批处理假设 decode 步短小。扩散的"全序列每步重算 + 音视频异构 token 混合"完全不在其抽象内。
- **FlashAttention-2 稠密注意力**：在 227K 序列上无差别计算所有 token 对，而视频 token 的注意力分布高度局部化（相邻帧强相关），大量计算是浪费。
- **朴素专家并行**：若按专家编号切分，token 需先 All-to-All 到专家所在卡、算完再 All-to-All 回来，且每头 8 个激活专家意味着 payload 放大 8 倍。MAGI-2 的"按路由头切分"巧妙规避了这一点（见下节）。
- **全量常驻 vs 全量卸载的两难**：常驻吃显存，卸载吃 PCIe/NVLink 带宽且引入预取 stall。原文在 H100 上实测到：Sol-Attn 加速注意力后，**反而暴露了预取 stall**（4 秒片段 4,096 次预取中 256 次即 6.25% 未及时完成，累计等待 180 ms/GPU）——这是"加速一个模块反而拖慢整体"的经典系统级陷阱。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 模型骨架与序列打包

| 组件 | 规格 |
|---|---|
| DiT | 482.26B（463.86B 路由专家） |
| 层布局 | 2 dense + 36 MoE + 2 dense |
| 隐藏宽度 | 6,144，**4 条残差流**由 mHC（manifold-constrained hyper-connections）连接 |
| GQA | 64 Q head / 8 KV head / head dim 128 |
| 路由 FFN | 16 头 × 宽 512，每头独立 256 专家池，top-8 |
| 采样 | 16 Euler 步，video shift 7，audio shift 3，**无 CFG** |

注意"无 classifier-free guidance"——这直接砍掉一半前向计算，是扩散推理的重要工程红利。音视频用**不同噪声调度**但**共享注意力**，这是跨模态对齐的机制基础。

### 3.2 按路由头切分专家：通信量的精妙压缩

这是全文最值得细品的系统设计。MAGI-2 的 MoE 是 **MHL MoE（multi-head latent MoE）**：16 个路由头，每头从自己的 256 专家池选 8 个。8 路 Ulysses 下，**每 worker 拥有 2 个头 + 全部 512 专家**。

执行流程（设序列长 T，可被 8 整除）：

1. **投影**：每 worker 把自己那份序列 `[T/8, 6144]` 投影为 `[T/8, 16, 512]`（每 token 16 个宽 512 的向量）。
2. **第一次 All-to-All**：交换后每 worker 拿到**完整序列**上属于自己 2 个头的切片 → `[T, 2, 512]`。
3. **本地专家计算**：对每 token 每头，给 256 专家打分，跑 top-8，加权求和。**完全本地，无通信**。
4. **第二次 All-to-All**：结果回传给拥有原始 token 切片的 worker，拼接 16 个向量，投影回 6,144，加共享专家与模态专属输出。

**关键洞察**：payload 是"每 token 每头一个 512 维向量"，**与激活 8 个专家无关**。若按专家切分，payload 会放大 8 倍。两种布局元素总数相同（`[T/8,16,512]` vs `[T,2,512]`），但通信语义完全不同——这是"先传激活、后归约"的经典 trade-off：把归约放在专家本地完成，通信只搬输入和最终结果。

MoE 分支复用 Ulysses 进程组，但 16 个路由头与注意力的 64 个 query head **相互独立**——这为后续"通信与注意力重叠"留了接口。

### 3.3 FlashInfer 路由专家内核

FlashInfer 的核心是**按专家分组 token 行**：同一专家的行复用其权重，跨专家批量做 GEMM。B200 BF16 路径上：
- 第一次乘法把 gate 和 up 投影合并计算，接 clamped SwiGLU；
- down 投影返回每专家 512 值；
- **FP32 累加加权和**，返回 BF16 供第二次 All-to-All。

这个 FP32 累加是精度关键——8 个专家的加权和在 BF16 下会累积误差。

### 3.4 专家精度：BF16 → MXFP8 → NVFP4 的实测权衡

| 配置 | 时间 (s) | 峰值 (GiB) | RGB MAE |
|---|---|---|---|
| Native BF16 | 116.05 | 166.98 | 参考 |
| FlashInfer BF16 | 113.36 | 173.42 | 1.44 |
| FlashInfer MXFP8 | 114.15 | 114.73 | 2.37 |
| FlashInfer NVFP4 | 111.58 | **89.41** | 7.23 |

**解读**：
- 显存收益巨大：NVFP4 相对 FlashInfer BF16 降 **48.4%**（-84.01 GiB），MXFP8 降 33.8%。
- 时间几乎无差异（三次 FlashInfer 运行相差 <3 s）——说明**该负载在 B300 上不是纯带宽受限**，量化省下的带宽没转化为明显加速，但省下的显存是实打实的容量红利。
- **精度代价需正视**：RGB MAE 从 1.44 升到 7.23（0–255 尺度）。作者诚实声明"未评估音频质量与唇同步"。注意连两个 BF16 实现都产生不同像素（1.44），说明扩散对数值扰动天然敏感。**NVFP4 的 7.23 是否可接受，取决于业务对画质的要求**——这是生产落地的关键决策点。

### 3.5 Sol-Attn：块稀疏注意力的工程实现

**算法**：序列分 64-token 块。对每个 query 块、每个 head：
- 估计哪些 key 块值得全 token 级注意力；
- 当前块、相邻块、以及**超过自适应阈值**的块做全量计算；
- 其余块用**key 均值 + value 之和**做代理（按块长加权）。

**阈值机制**：每 head 用块均值 query 对块均值 key 打分，阈值 = 估计均值 + 1 倍估计标准差。全量块比例随输入自适应。

**多模态保护**：含音频/文本/参考 token 的块**双向强制稠密**，包括跨视频-音频边界的块。这是正确性底线——否则视频 token 变化无法影响后续步的音轨。

**实测**（合成输入，93,795 token，89,887 标为视频，约 23/24 为视频）：

| Valid tokens | RTX PRO 6000 | RTX 5090 |
|---|---|---|
| 12,654 | 1.94× | 1.90× |
| 46,963 | 3.30× | 3.15× |
| 93,795 | **3.55×** | **3.31×** |

加速比随序列长度增长——符合 O(T²) 稀疏化的预期。但注意：227,295 token 时相对 L2 差异达 0.762/0.730（随机输入），说明**算子输出与稠密有实质偏差**，这是近似方法的固有代价。

**端到端（8×RTX PRO 6000，NVFP4 专家）**：

| 输入 | 加速比 | 节省 | 帧 SSIM |
|---|---|---|---|
| 纯文本 | 1.63× | 49.65 s | 0.677 |
| 锁定首帧 | 1.73× | 61.23 s | 0.799 |
| 混合参考 | 1.27× | 49.14 s | 0.899 |

**关键发现**：混合参考加速比最低（1.27×），因为参考块强制稠密，稀疏收益被稀释。更严重的是**硬件分化**：

| 8 GPUs | Text | First frame | Mixed |
|---|---|---|---|
| RTX PRO 6000 | 1.63× | 1.73× | 1.27× |
| H100 | 1.21× | 1.07× | **0.91×** |
| H200 | 1.23× | 1.08× | **0.93×** |
| B200 | 1.26× | 1.05× | **0.68×** |

**B200 混合参考反而慢 25.28 s（54.48 → 79.76 s）**。作者结论明确：H100/H200/B200 上混合参考应保持稠密注意力。这是"稀疏化不是免费午餐"的教科书级证据——预处理开销 + 稠密块比例上升，在算力更强的卡上反而得不偿失。

### 3.6 DLO 预取与计算重叠：系统级调优的精髓

**4×B300 追踪**（每 worker 4 路由头，全常驻需 216 GiB/卡，故 28 层常驻 + 12 层 DLO，每卡每步搬 71.61 GiB）：

设计是**常驻层与流式层交错**：层 8 从 buffer A 读权重时，copy stream 填 buffer B 供层 11 用；层 9、10 常驻，提供 3 层计算覆盖传输。

| 每 GPU | 10 s 片段 | 3 s 片段 |
|---|---|---|
| 两步 DiT | 30.393 s | 5.294 s |
| 权重拷贝 | 3.100 s | 3.129 s |
| 拷贝在计算外 | 29.25 ms | 178.26 ms |
| **并行率** | **99.06%** | **94.30%** |
| 最小提前量 | 330.49 ms | 15.60 ms |

92 次可匹配拷贝全部在消费层开始前完成。但短片段仍有 178.26 ms 落在计算外——**拷贝可与 collective 重叠而不与 compute kernel 重叠**，这是细粒度调度的盲区。

**H100 预取 stall 诊断**（8 层常驻，32 层流式，70.79 GiB/步，中位拷贝 ~44 ms）：

| 最小余量 | 4 s 片段 | 10 s 片段 |
|---|---|---|
| Dense | 早 24.25 ms | 早 313.84 ms |
| Sol-Attn | **晚 10.66 ms** | 早 118.94 ms |

4 秒片段下，Sol-Attn 使 4,096 次预取中 **256 次（6.25%）未及时完成**，累计等待 180 ms/GPU。但服务时间仍从 62.16 → 39.81 s（Sol-Attn 净收益远大于 stall 损失）。10 秒片段全部按时完成，263.30 → 141.90 s。

**B200 常驻层数权衡**（8 vs 22 常驻，FP8 专家，4 秒请求）：

| 指标 | 8 常驻 | 22 常驻 |
|---|---|---|
| 初始拷贝/请求 | 348.0 ms | 956.7 ms |
| 每步权重流量 | 70.52 GiB | 39.80 GiB（**-43.6%**） |
| 计算外拷贝/步 | 185.9 ms | 110.6 ms |
| 40 层/步 | 1,814.7 ms | 1,797.8 ms（仅 -0.9%） |

**反直觉结论**：多常驻 14 层省了 43.6% 流量，但 40 层总时间只快 16.9 ms（0.9%），而初始拷贝多花 608.7 ms/GPU。**对短请求，多常驻可能净亏**——因为预取已被充分隐藏，流量减少不再转化为时间收益，反而增加冷启动成本。两种配置产出相同 MP4 hash（确定性验证）。

### 3.7 离线延迟与确定性验证

8×B300（全常驻，BF16，稠密注意力）：三组中位数均值 131.12 → 120.57 s（**-8.0%**），改进覆盖专家内核、注意力调度、解码。4×B300（全流式，单卡解码）：306.87 → 246.03 s（**-19.8%**），靠自动内核/传输选择 + host 侧权重暂存。

**确定性检查**：8 卡对比 45 对数组**逐字节完全一致**；4 卡 72 对无变化字节。这仅适用于稠密 BF16 对比——量化与稀疏化都会改变输出。

### 3.8 Ascend 950 的 MindIE-SD 路径（异构补充）

- **EagleQBSA 稀疏注意力**：RainFusion 后端按 head 排序 key 块；前 2 步 + 后 2 步全稠密，中间 12 步稀疏但保护多模态块。Q/K 用 **INT8 per-block**（块内聚类），V 用 **FP8 per-channel**（跨度大）。Cube→Vector 传输时转置 scores 以并行归约。softmax 概率 FP16→FP8 用 `inner_precise=6`（两次 FP16 乘法）替代 mode 4 的位运算近似。
- **fused_mhmoe 四阶段**：投影+All-to-All → 本地打分选 top-8 → 专家计算+加权归约（含共享/模态专家）→ 回传+投影。两次交换与各自投影重叠，Cube/Vector 流水线减少 HBM 往返。
- **混合精度专家**：路由专家 **MXFP4（W4A4）**，共享/模态专家 **MXFP8（W8A8）**，每 32 权重共享一个 scale，激活消费时即时量化。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

**硬件平台**：8×B300（主实验）、8×RTX PRO 6000 Blackwell Server Edition、8×H100/H200/B200、4×B300（卸载追踪）、Ascend 950 NPU、Intel D-series XPU、Moore Threads MTT S5000。

**负载**：café 提示词，1280×720@25fps，16 步，seed 42，10 秒（250 帧 + 441,344 音频采样/声道）；另有 4 秒 forest 提示词、3 秒双图请求。

**核心发现汇总**：

1. **量化消融（B300，单次计时）**：NVFP4 显存 -48.4%，时间无显著变化，RGB MAE 7.23。**显存是主收益，速度不是**。
2. **稀疏注意力消融**：算子级 3.55×，端到端 1.53×（几何平均）。**算子加速到端到端有 ~2.3× 的衰减**——因为注意力只占端到端的一部分，且预处理、稠密块、通信不参与稀疏化。
3. **硬件分化是最大警示**：RTX PRO 6000 全场景受益，B200 混合参考 **0.68×（倒退）**。稀疏化的收益高度依赖"视频 token 占比"与"硬件算力/预处理开销比"。
4. **预取隐藏率**：99.06%（长片段）/ 94.30%（短片段），证明 DLO 双缓冲设计有效，但短请求存在细粒度盲区。
5. **常驻层数消融**：22 vs 8 常驻，流量 -43.6% 但时间仅 -0.9%，初始成本 +608.7 ms——**流量优化不等于延迟优化**。
6. **确定性**：稠密 BF16 路径逐字节一致；任何量化/稀疏/缓存都会改变输出（Cache-DiT、窗口注意力、Sol-Attn 均标注"可改变输出"）。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **高显存压力的大 MoE 扩散服务**：当路由权重远超单卡 HBM 时，按路由头切分 + 量化 + DLO 是成熟组合拳。
- **长视频/高分辨率生成**：Sol-Attn 在纯文本、长序列、视频 token 占比 >95% 时收益最大（1.63–1.73×）。
- **多卡异构部署**：vLLM-Omni 已覆盖 CUDA / Ascend / XPU / MUSA，适合国产化与混合集群。
- **离线批处理**：本文所有计时均为单请求离线（`--max-num-seqs 1`），在线高并发场景尚未验证。

### 5.2 潜在代价与局限性

- **精度代价**：NVFP4 RGB MAE 7.23，音频质量与唇同步**未评估**——这是生产上线的最大未知数。
- **硬件强依赖**：Sol-Attn 在 B200 混合参考倒退 32%；FlashInfer 要求 CuTe DSL + `multi_head_latent_moe` + Ulysses 8 + DiT TP1 + 固定 BF16 源权重，切换格式需重启服务。
- **单次计时**：作者明确声明"每个配置只计时一次，不承诺 1.78 s 可复现"——所有加速比应视为方向性证据而非 SLA 承诺。
- **功能互斥矩阵复杂**：Sol-Attn 与 Ring/AllGather-KV/确定性模式/窗口注意力互斥；HSDP 需 DiT TP1 且禁用卸载；LoRA 排除路由专家适配器与量化权重。工程配置空间极易踩坑。
- **验证范围有限**：TP、Ring、AllGather-KV、HSDP、LoRA 仅在**小模型或单算子**上验证；Ascend 910B/950DT 的 HTTP 配方"仍需端到端验证"；MUSA 无 pinned cache 的运行"未验证"。
- **并发缺失**：全部实验为单请求，连续批处理、请求间缓存复用、调度公平性均未涉及。

### 5.3 给推理 Infra 工程师的启发

1. **"按路由头切分"是可迁移的通信压缩范式**：当 MoE 有多个独立路由头时，把专家池绑定到头、让归约本地化，可将 All-to-All payload 从 O(激活专家数) 降到 O(1)。这比按专家编号切分优雅得多。
2. **加速单模块可能暴露系统瓶颈**：H100 上 Sol-Attn 加速注意力却触发预取 stall（6.25% 未及时完成）。**优化必须做端到端归因**，否则会得到"局部更快、整体更慢"的假象。
3. **流量优化 ≠ 延迟优化**：B200 常驻层数实验（-43.6% 流量、-0.9% 时间）是绝佳反例。当预取已被隐藏，继续减流量只增加冷启动成本。**先测隐藏率，再决定是否优化流量**。
4. **稀疏化的收益是输入分布与硬件的联合函数**：混合参考场景稠密块比例上升，B200 上直接倒退。生产系统应做**运行时自适应**（按参考数量/序列构成切换后端），而非全局开关。
5. **确定性是扩散服务的隐藏需求**：作者专门做逐字节校验，并明确标注哪些优化会改变输出。对需要可复现生成的生产场景（如内容审核、A/B 对比），这是必须暴露给用户的元数据。
6. **多模态保护块是稀疏注意力的正确性底线**：跨模态边界块强制稠密，否则"视频动作驱动音轨"的因果链断裂。任何多模态稀疏化设计都应显式建模模态边界。

---

**一句话总结**：MAGI-2 的 Day-0 支持展示了 vLLM-Omni 如何用"路由头切分 + 多精度量化 + 块稀疏注意力 + 双缓冲卸载"四件套，把一个 482B 音视频联合扩散模型塞进 8 卡集群；而它最有价值的产出，恰恰是那些**诚实的负面结果**——B200 上稀疏注意力的倒退、常驻层数的边际收益递减、以及"单次计时不承诺复现"的克制。这些比任何加速比数字都更值得推理 Infra 工程师反复咀嚼。

---

### 精读 2：vLLM-Omni 推出 Cloud TPU 后端：支持图像与视频生成
- **英文原标题**: Introducing the Cloud TPU Backend for vLLM-Omni: Image and Video Generation Dec 30, 2026 · 5 min read The Cloud TPU backend for vLLM-Omni serves FLUX, Qwen-Image, Wan, and LTX-2 on TPU v7x with Pallas attention, sequence and CFG parallelism, and opt-in compilation for FLUX, Qwen-...
- **来源 / 类型**: vLLM Official Blog (blog) | **细分方向**: 异构硬件与端侧推理
- **综合评分**: 7.76 (AI 价值分: 8.2 / 热度分: 6.5)
- **原文链接**: https://blog.vllm.ai/blog/2026-12-30-vllm-omni-torchtpu

# 深度阅读报告：vLLM-Omni Cloud TPU 后端（vllm-omni-torchtpu 0.34.0）

> **说明**：原文是一篇工程发布博客（约 6k 字符），以"能力清单 + 使用方式 + 架构定位"为主，**未公开吞吐/TTFT/TPOT 等量化性能数字**。因此本报告在忠实还原原文全部技术细节的基础上，对未披露的部分会明确标注"原文未给出"，并基于 TPU v7x（Ironwood）与扩散模型推理的物理特性做机制层面的合理推演，帮助你把这篇"薄博客"读厚。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：vLLM-Omni 通过一个**树外（out-of-tree）平台插件**，把"扩散模型 serving 栈"与"TPU 硬件层"彻底解耦——上层 diffusion engine / worker / model runner / scheduler / OpenAI API server **一行不改**，下层仅替换为 Pallas 手写 kernel + 分布式通信 + 可选 `torch.compile`，从而让 FLUX、Qwen-Image、Wan、LTX-2 四大图像/视频生成模型族在单机 8 卡 TPU v7x 上跑起来。

- **解决的核心问题**：vLLM-Omni 此前只有 GPU（CUDA）路径；多模态生成（文生图、图像编辑、文生视频、图生视频）无法在 Cloud TPU 上以统一 serving 栈部署。本次发布补齐了 TPU 侧的"平台适配层"。
- **核心创新手段**（四件套）：
  1. **Out-of-tree platform plugin 架构**：`vllm-omni-torchtpu` 叠在 `vllm-torchtpu-core` 之上，运行时 patch vLLM，自动被 vLLM-Omni 探测加载；
  2. **Pallas 自定义 kernel**：Pallas flash attention 作为默认 diffusion attention 后端（PyTorch SDPA 为 fallback），以及 Wan 专用的 **fused QK-norm + RoPE** kernel；
  3. **四维并行**：TP（权重切分）、CFG 并行（条件/无条件两路 guidance 分离）、Ulysses 序列并行（按 attention head 交换）、Ring attention（KV block 环形传递），单机最高 8 卡；
  4. **Opt-in 编译**：`VLLM_OMNI_COMPILE=regional|full` 对 FLUX / Qwen-Image / Wan 的 transformer 做 `torch.compile`，默认 eager。
- **硬核收益（原文口径）**：模型覆盖上"对齐 vLLM-Omni 的模型矩阵"（4 大模型族、10+ checkpoint 通过 nightly 验证）；并行规模 **单 host 8× TPU v7x**；CI 中每个 PR 自动在 TPU v7x 上跑，输出与 `diffusers` 参考结果逐一对齐。**注意：原文未给出任何加速比、延迟或显存数字**，这是本篇博客最大的信息缺口（详见第 4 节）。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 扩散/视频生成 serving 的物理瓶颈

与 LLM decode 的"KV Cache 显存爆炸 + HBM 带宽受限"不同，扩散模型（DiT 类）推理的瓶颈结构是**三重叠加**：

1. **Compute-bound 的迭代去噪**：`num_inference_steps=40`（原文示例）意味着同一个 DiT transformer 要被反复前向 40 次，每次都是大矩阵乘 + attention。视频模型（Wan 2.2 I2V A14B、81 帧 832×480）的 token 数随 `T×H×W/patch²` 线性膨胀，attention 的 $O(N^2)$ 项迅速成为主导。
2. **CFG 带来的 2× 冗余计算**：classifier-free guidance 每步要跑 conditional 与 unconditional 两次前向，再线性组合：
   $$\hat{\epsilon} = \epsilon_{\text{uncond}} + s \cdot (\epsilon_{\text{cond}} - \epsilon_{\text{uncond}})$$
   其中 $s$ 为 `guidance_scale`（示例中 5.0）。这两路**完全独立**，天然适合并行——这正是 CFG 并行存在的理由。
3. **动态 shape 导致的编译/重编译开销**：扩散 serving 的请求维度是 `(width, height, num_frames, num_inference_steps)` 四元组，组合爆炸。原文明确警告："TPU compiles the model on the first request at each new resolution, frame count, or step count"——**每个新 shape 首次请求都要触发编译**，这是 TPU 上扩散 serving 最反直觉的尾延迟来源。

### 2.2 为什么"直接搬 CUDA 路径"不够好

- **Attention 后端不可移植**：GPU 上依赖 FlashAttention-2/3 的 CUDA kernel；TPU 的 MXU（矩阵单元）与 VMEM/SMEM 层次结构完全不同，需要 Pallas 重写 tiling 与流水线。
- **并行原语语义不同**：GPU 上常用的 SP（sequence parallel）+ all-to-all 在 TPU 的 ICI（Inter-Chip Interconnect）拓扑上需要重新设计通信模式；Ulysses 的 head 交换与 Ring 的 KV block 环形传递，在 TPU 上分别对应不同的集合通信代价。
- **编译模型差异**：GPU 上 `torch.compile` 是可选优化；TPU 上 XLA 编译是**必经路径**，但扩散模型的动态 shape 让"编译一次、复用多次"变得困难，必须靠 shape bucketing（原文列为 roadmap）缓解。
- **多模态栈的耦合**：vLLM-Omni 的 diffusion engine、scheduler、API server 若为 TPU 做侵入式改造，会破坏与 GPU 路径的一致性，维护成本翻倍。原文的解法是**只替换最底层的 platform 层**。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 分层架构：插件如何"零侵入"接入

原文给出的分层是清晰的四层：

```
┌─────────────────────────────────────────────────┐
│  vLLM-Omni 上层（unmodified）                    │
│  diffusion engine / workers / model runner /     │
│  schedulers / OpenAI-compatible API server       │
├─────────────────────────────────────────────────┤
│  vllm-omni-torchtpu 0.34.0（本插件）             │
│  TPU attention / Pallas kernels / distributed    │
│  setup / 运行时 patch vLLM                       │
├─────────────────────────────────────────────────┤
│  vllm-torchtpu-core（TPU platform for vLLM）     │
├─────────────────────────────────────────────────┤
│  Cloud TPU v7x (Ironwood) + PyTorch/XLA          │
└─────────────────────────────────────────────────┘
```

**关键工程约束**（原文明确点出，极易踩坑）：
- `vllm-torchtpu` 与 `vllm-omni-torchtpu` **必须同版本**（0.34.0），且**必须针对同一个 vLLM release 构建**——因为两者都在**运行时 patch vLLM**。这意味着版本矩阵是硬约束，升级 vLLM 必须同步重编两个插件。
- 安装时用 `--extra-index-url https://download.pytorch.org/whl/cpu`，目的是**把 CUDA wheel 挡在 TPU host 之外**，避免误装 GPU 版 PyTorch 造成 ABI/驱动冲突。这是一个很实用的部署细节。
- 环境要求：**Python 3.12**，Cloud TPU v7x。

### 3.2 Pallas Kernel：两个具体例子

原文只给了两个例子，但信息量足够定位设计取向：

**(a) Pallas flash attention（默认 diffusion attention 后端）**
- 作用：替代 PyTorch SDPA，作为 diffusion attention 的默认实现；SDPA 保留为 fallback。
- 为什么重要：扩散 attention 的序列长度 $N$ 远大于 LLM decode 的 $N$（视频场景 $N$ 可达数万 token），标准 SDPA 会物化 $N\times N$ 的 attention 矩阵，显存与带宽双爆。Flash attention 通过 **online softmax + 分块（tiling）** 把中间结果留在片上 SRAM/VMEM，避免 HBM 往返：
  $$O_i^{\text{new}} = \frac{e^{m_i^{\text{old}} - m_i^{\text{new}}} O_i^{\text{old}} + e^{m_{ij} - m_i^{\text{new}}} \tilde{O}_{ij}}{l_i^{\text{new}}}$$
  在 TPU 上，Pallas 允许显式控制 block size、VMEM 分配与 MXU 流水线，这是手写 kernel 相对通用 SDPA 的收益来源。

**(b) Wan 专用 fused QK-norm + RoPE kernel**
- 作用：把 QK 归一化与旋转位置编码**融合进单个 kernel**。
- 直觉：QK-norm 与 RoPE 都是逐元素/逐 head 的轻量算子，若分开执行，会产生两次 HBM 读写；融合后中间张量不落 HBM，直接片上完成。对 Wan 这类视频 DiT，attention 前的 Q/K 张量体积巨大，融合收益显著。
- 这也说明插件的 kernel 策略是**"按模型热点定制"**而非"通用一套"——Wan 有专属 kernel，其他模型走默认 Pallas attention。

### 3.3 编译策略：eager 默认 + opt-in `torch.compile`

- **默认 eager**：降低首次请求的编译延迟与调试复杂度，适合快速验证与 shape 多变的场景。
- **opt-in 编译**：`export VLLM_OMNI_COMPILE=regional` 或 `full`，对 **FLUX、Qwen-Image、Wan** 的 transformer 启用 `torch.compile`。
  - `regional` vs `full` 的语义原文未展开，但从命名可推断：`regional` 只编译热点子图（如 transformer block 内部），`full` 编译整个模型前向。前者编译时间短、对动态 shape 更鲁棒；后者峰值性能更高但重编译风险大。
- **LTX-2 的编译在 roadmap 上**——说明 LTX-2 当前只能 eager 运行，是性能洼地。
- **Shape 敏感性**：原文反复强调"每个新 resolution / frame count / step count 首次请求触发编译"，并建议"**测量延迟前先发一个 warm-up 请求**"。这是 TPU 扩散 serving 的**必做运维动作**，也是 roadmap 中 **shape bucketing** 要解决的问题（把连续 shape 归入有限桶，复用编译产物）。

### 3.4 四维并行：切什么、怎么切

原文表格给出了四个正交维度，这是本插件最核心的系统设计：

| 维度 | 切分对象 | Flag | 机制直觉 |
|---|---|---|---|
| **TP** | 模型权重 | `--tensor-parallel-size` | 每卡持权重分片，前向做 all-reduce；适合权重大的模型（Wan A14B） |
| **CFG 并行** | conditional / unconditional 两路 | `--cfg-parallel-size` | 两路前向完全独立，**零通信**，是最"干净"的并行；代价是每路只分到一半设备 |
| **Ulysses SP** | 序列维，按 attention head 交换 | `--ulysses-degree` | 每卡持完整序列的一个 head 子集，attention 前 all-to-all 重排为"每卡持全 head、序列分片"，attention 后 all-to-all 还原 |
| **Ring attention** | 序列维，KV block 环形传递 | `--ring-degree` | 每卡持序列分片，KV block 沿 ring 逐跳传递，用通信掩盖计算 |

**原文示例的并行布局**（Wan2.2 I2V A14B，v7x-8 即 8 卡）：
```
--cfg-parallel-size 2 --ulysses-degree 4
```
即 $2 \times 4 = 8$ 卡：CFG 把 8 卡劈成两组（cond / uncond 各 4 卡），每组内再用 Ulysses degree=4 做序列并行。**这个组合的巧妙之处**：CFG 并行零通信，先把最"便宜"的并行度吃满；剩下的卡再用 Ulysses 切序列，把 attention 的 $O(N^2)$ 摊薄。若换成 TP，则要付出 all-reduce 通信代价，且对 A14B 这种大模型 TP 度受显存约束。

**Ulysses 的通信量直觉**：设序列长 $N$、head 数 $H$、head dim $d$、并行度 $P$。Ulysses 在 attention 前后各做一次 all-to-all，每次搬运 $N \cdot H \cdot d / P$ 量级的数据；换来的是每卡 attention 计算量降为 $1/P$。当 $N$ 很大时，计算节省远超通信开销——这正是视频生成场景（$N$ 极大）适合 Ulysses 的原因。

**Ring attention 的定位**：与 Ulysses 同为序列并行，但通信模式是**点对点环形**而非 all-to-all，在 TPU ICI 拓扑上可能更友好；原文将其列为独立 flag（`--ring-degree`），说明两者可组合或按模型选择，具体验证过的布局见"parallelism guide"（原文未展开）。

### 3.5 请求路径与 API

- **同步视频生成端点**：`POST /v1/videos/sync`，multipart 表单传 `prompt`、`input_reference`（图生视频的输入图）、`width/height/num_frames/fps/num_inference_steps/guidance_scale/seed`，返回 `output.mp4`。
- 注意 `/sync` 后缀——说明存在异步路径（原文未展开），同步端点适合短任务与调试。
- 超时参数：`--stage-init-timeout 600`、`--init-timeout 1800`（秒），反映 TPU 上模型加载 + 首次编译的耗时量级（**初始化可达 30 分钟**，这是部署时必须预留的冷启动预算）。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

### 4.1 原文实际给出的"数字"

必须诚实指出：**本篇博客没有吞吐、TTFT、TPOT、显存占用、加速比等任何性能数字**。可提取的量化信息仅有：

- **硬件**：Cloud TPU v7x（Ironwood），单 host 最多 **8 设备**；roadmap 含 TPU v6e recipe。
- **模型覆盖**：4 大族、**10 个 checkpoint** 通过 nightly 验证，其中 **4 个进入 PR CI**（FLUX.1 schnell、Qwen-Image-Edit、Wan 2.1 T2V 1.3B，以及表格中标注 Yes 的项）。
- **CI 验证方式**：输出与 `diffusers` 参考结果比对（**精度对齐**，非性能 benchmark）。
- **并行上限**：单 host 8 卡；**多 host 尚不支持**。
- **冷启动量级**：`init-timeout` 默认给到 1800s，`stage-init-timeout` 600s。
- **示例负载**：832×480、81 帧、16 fps、40 步、guidance 5.0、seed 42。

### 4.2 从 CI 矩阵反推的"成熟度梯度"

原文的 PR CI / Nightly 双列设计本身就是一份**成熟度分级**：

| 成熟度 | 模型 | 含义 |
|---|---|---|
| **PR CI + Nightly**（最高） | FLUX.1 schnell、Qwen-Image-Edit、Wan 2.1 T2V 1.3B | 每次 PR 都回归，可作为生产候选 |
| **仅 Nightly** | FLUX.1 dev、FLUX.2 klein 4B、Qwen-Image、Qwen-Image-Edit-2511、Wan 2.1 T2V 14B、LTX-2、Wan 2.1 I2V 480P/720P、VACE 1.3B、Wan 2.2 I2V A14B、TI2V 5B | 每日验证，可用但回归保护弱 |

**规律**：进入 PR CI 的都是**小模型或快模型**（schnell、1.3B、Edit），大模型（14B、A14B）与 LTX-2 只在 nightly——说明**大模型单次测试耗时过长**，无法承受 PR 级回归频率。这也间接暗示大模型在 TPU 上的单次推理延迟仍偏高。

### 4.3 消融实验（Ablation）

**原文未提供任何消融实验**。但 roadmap 的优先级排序本身透露了团队对"哪个优化最值钱"的判断：

1. **shape bucketing**（解决重编译）——被列在最前，说明动态 shape 编译开销是当前最大痛点；
2. **TeaCache / Cache-DiT 缓存**（"after quality checks"）——跨步复用去噪中间结果，直接砍计算量，但需先过质量关；
3. **FP8 支持**——量化降带宽/算力；
4. **LTX-2 的 torch.compile**——补齐编译覆盖。

这个排序可视为**隐式的收益预期**：编译/shape 问题 > 缓存复用 > 低精度 > 编译覆盖。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **已在 Cloud TPU 上、需要统一多模态 serving 栈的团队**：尤其是同时跑 LLM（vllm-torchtpu）与图像/视频生成（vllm-omni-torchtpu），希望复用同一套 OpenAI 兼容 API、scheduler 与运维体系。
- **单机 8 卡以内的中等规模生成服务**：文生图（FLUX/Qwen-Image）、短视频生成（Wan 1.3B/5B/14B、LTX-2）。**多 host 不支持**，因此超大规模部署暂不适用。
- **对精度一致性要求高的场景**：CI 与 `diffusers` 逐一对齐，适合需要"TPU 与 GPU 输出可比"的迁移验证。
- **固定分辨率/帧数/步数的生产负载**：shape 稳定则编译一次长期复用，TPU 的编译优势才能兑现。

### 5.2 潜在代价与局限性

1. **冷启动与重编译开销**：每个新 `(W, H, frames, steps)` 组合首次请求触发编译；`init-timeout` 高达 1800s。生产环境必须做 **warm-up + shape 白名单**，否则尾延迟不可控。
2. **版本强耦合**：两个插件必须同版本、同 vLLM release，且运行时 patch——升级链路脆弱，需建立严格的版本矩阵与回归流程。
3. **并行维度受单机 8 卡限制**：`cfg × ulysses × tp × ring` 的乘积 ≤ 8，大模型（A14B）的并行布局选择空间有限；多 host 缺失意味着无法横向扩展。
4. **编译覆盖不全**：LTX-2 无 `torch.compile`；默认 eager 模式下性能未榨干。
5. **缺少缓存与低精度**：TeaCache / Cache-DiT / FP8 均在 roadmap，当前版本在"减少计算量"这一维度上仍是空白。
6. **性能数据缺失**：博客未给任何 benchmark，选型前必须自行在目标 shape 上实测（并记得先 warm-up）。
7. **Python 3.12 + TPU v7x 硬约束**：v6e 仅有 recipe 在 roadmap，老硬件暂不可用。

### 5.3 给推理 Infra 工程师的启发

- **"平台插件化"是跨硬件复用的正解**：把硬件差异压缩到最底层的 platform 层（attention kernel、分布式 setup、编译开关），上层 engine/scheduler/API 零改动。这样 GPU 与 TPU 两条路径共享同一套调度与 serving 逻辑，维护成本从 $O(2)$ 降到 $O(1) + O(\text{platform})$。
- **并行维度的"成本排序"思维**：CFG 并行零通信 → 优先吃满；Ulysses/Ring 有通信但换 $O(N^2)$ 计算 → 序列长时用；TP 有 all-reduce → 权重受限时用。示例的 `cfg=2 × ulysses=4` 正是这一排序的产物，可直接借鉴到其他多路独立前向的场景（如多候选采样、多条件生成）。
- **把"编译"当作一等公民来运维**：TPU/XLA 场景下，shape 管理（bucketing、warm-up、白名单）与 kernel 优化同等重要。博客里"先发 warm-up 再测延迟"这句话，背后是一整套 shape 治理工程。
- **CI 分级（PR vs Nightly）是模型矩阵扩张的必需品**：小模型进 PR 保回归速度，大模型进 nightly 保覆盖广度——这是多模型 serving 项目的标准做法。
- **融合轻量算子（QK-norm + RoPE）的通用价值**：任何"逐元素 + 逐 head"的预处理链，在 HBM 带宽受限时都值得融合；TPU 上通过 Pallas 显式控制片上内存，收益比 GPU 更直接。

---

**总结**：这是一篇"架构定位清晰、工程细节扎实、但性能数据留白"的发布博客。它的真正价值不在数字，而在于展示了一条**可复制的跨硬件 serving 移植范式**：out-of-tree platform plugin + Pallas 热点 kernel + 正交并行维度 + opt-in 编译 + 分级 CI。对于正在做多模态生成 Infra 的团队，这套分层与并行组合策略比任何单点加速比都更值得借鉴。

---

### 精读 3：ZeroLattice：在单张 32GB RTX 5090 上以 2M 上下文运行 95B 语言模型
- **英文原标题**: ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090
- **来源 / 类型**: arXiv (paper) | **细分方向**: 异构硬件与端侧推理
- **综合评分**: 7.57 (AI 价值分: 9.0 / 热度分: 3.5)
- **原文链接**: https://arxiv.org/abs/2612.47041

# ZeroLattice 深度阅读报告：单张 32GB RTX 5090 上跑 95B 模型 @ 2M 上下文

> **论文**：ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090
> **作者**：Chafik Moucharaf, Ashish Gupta, Prayush Adhikari（arXiv 预印本）
> **一句话定位**：一篇把"量化算法 + CUDA 内核 + 调度器 + Linux 内存分层"全栈协同设计做到极致的消费级单卡推理系统论文。

---

## 1. 核心导读与一句话洞察 (TL;DR)

**核心问题**：Mistral 5 Nano（95.2B 参数，A7B 激活）原生 MXFP4 权重占 **58.1 GB**，几乎是 RTX 5090 的 32 GB GDDR7 显存的两倍。传统做法把溢出层 offload 到系统 RAM，解码速度直接崩到 **3.28 tok/s**——完全不可交互。

**核心创新**：ZeroLattice 是一个**零 PyTorch 的 C++20 + CUDA 独立引擎**，在**锁定 420W 功耗墙**下把整个 95B 模型塞进 32 GB 显存、**零主机权重 offload**。六大协同手段：

1. **2-Stream 并行重叠**：利用 Shortcut Latent MoE 的残差独立性，让 routed experts 与 mixer/shared experts 在两条 CUDA Stream 上并行，**bit-exact**（$\max|\Delta|=0.0$）。
2. **快速词表筛选（lm_head shortlist）**：4-bit 代理 + Cauchy-Schwarz 上界剪枝掉 99.9% 的 262k 词表，再精确 FP8 重打分。
3. **2-bit 稀疏 KV（ZL2）+ 2M 上下文**：RHT-128 旋转 + 8D 向量量化，KV 体积压缩 **3.71×**，单卡容纳 2M token。
4. **投机解码 + 精确回滚**：0.495 GiB 压缩原生 drafter + 后缀自动机，候选分支在 scratch buffer 验证，拒绝 token 不污染 GDP 递归状态。
5. **零 PyTorch 运行时**：砍掉 Python/PyTorch 回收 **1.3 GiB 显存**，启动时间 22s → **~3.5s**。
6. **三层 Linux 内存层级**：HugeTLB RAM 交换 + io_uring NVMe slab，毫秒级恢复 500k 上下文。

**硬核收益（stock 420W 时钟）**：
- 原始解码 **320–333 tok/s**（vs llama.cpp 的 202.98 tok/s，**1.58–1.64×**）
- Prefill **10k tok/s**（2k）/ 8.67k tok/s（32k FP8）
- bit-exact 代码编辑 **1,830 tok/s**
- **2M token 单卡常驻**（峰值 31,421 MiB）
- 公开基准：AIME 2025 **93.33%**、LiveCodeBench v6 **89.33%**、SWE-bench Verified 首轮 **39/50**（重试后 41/50）
- 25 分钟混沌压测：**3,382 请求零错误**、零 KV 页泄漏、0.0 MiB 显存漂移

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 模型结构：混合递归 + 稀疏注意力的"非典型"架构

Mistral 5 Nano 不是普通 dense transformer，而是：
- **32 层 Gated DeltaProduct (GDP) 线性递归层**（Householder 乘积状态跟踪）
- **8 层 DeepSeek Sparse Attention (DSA)**
- **512 个 shortcut-latent MoE 专家**（6.7B 激活参数）

这种混合架构带来两个特殊难题：递归状态是**原地更新**的（投机解码拒绝 token 会破坏状态），以及 MoE 与 mixer 的**残差读取结构**存在并行机会。

### 2.2 三道墙（论文的核心诊断）

**墙 1：Offload Cliff（卸载悬崖）**
把溢出层跨 PCIe 搬运，解码速度掉到 3.28 tok/s。这是消费级单卡跑大模型最经典的死法——PCIe 带宽（~64 GB/s）比 GDDR7（1,792 GB/s 名义）低一个数量级。

**墙 2：87.7% Non-MoE Wall（非 MoE 字节墙）**
这是本文最有洞察力的发现。直觉上大家以为"MoE 模型压缩 routed experts 就够了"，但精确流量剖析显示：**10 个激活专家只占每 token 读取字节的 12.3%**，剩下 **87.7%** 分布在：
- GDP mixers：28.9%
- shared experts + router：23.8%
- FP8 输出头（806 MB）：20.8%
- dense FFNs：7.8%
- DSA attention：6.3%

也就是说，只压 routed experts 会迅速遇到边际收益递减——**必须对 dense 部分、输出头、KV 全面下手**。

**墙 3：运行时、内存与回滚开销**
- Python + PyTorch 偷走 **>1.3 GiB 显存**（正好是 1.5M → 2.0M 上下文的临界余量）
- 粗粒度 KV page bucket 让长 batch 扫描大量空 padding（2k 直接跳到 34k，16k batch 要扫 ~30k 空槽）
- 朴素 cache admission 每 5 步才接受一个前缀命中，导致共享 100k 的 agent 卡顿 414 ms
- 投机解码拒绝 token 会**原地破坏** GDP 递归状态

### 2.3 为什么之前的方法不够好

- **llama.cpp**：虽然 100% GPU 常驻（UD-IQ2_XXS，24.9 GiB），但 `-c 131072` 时只剩 4.9 GiB 余量，无法支撑 2M 上下文；且随机 token + 每步 host sync 的 harness 无法发挥 CUDA Graph 潜力。
- **vLLM / SGLang**：面向 datacenter GPU（sm_100 有 tcgen05/TMEM），消费级 sm_120a 缺少这些指令；且 Python 运行时开销在 32 GB 卡上是致命的。
- **常规量化**：低秩 SVD 或 2–3 bit 压缩对 806 MB 输出头的高秩结构无效（论文记为 G028 死路）。

---

## 3. 核心架构与关键技术深潜 (How It Works)

### 3.1 零 PyTorch C++20 运行时

启动时从 `zerolattice_m5.zlbin` 流式加载 **1,704 个 packed tensor** 到单一对齐 GPU 分配：
- 26.52 GiB base + 0.422 GiB shortlist + 0.495 GiB MTP-3 = **27.44 GiB**
- 显式断言**零 host-memory fallback**
- Host RAM 降到 422 MiB，启动 22s → ~3.5s
- 轻量 FastAPI 网关支持 OpenAI Chat/Responses、Tekken v15 工具调用、MCP 2.x

### 3.2 2-Stream 并行重叠（核心机制）

Mistral 5 Nano 的 Shortcut Latent MoE 设计里，routed experts 读取的**与 attention/recurrence mixer 相同的 pre-mixer 残差状态**，且直到 `shared_w1` 之后才合并回来。这个结构分裂给了每个 MoE block 一个**免费的并行执行窗口**：

```
Pre-fork (s_main): 融合 384-thread norm kernel 一次准备两个输入状态，signal ev_fork_
   ├─ Branch A (s_moe): routing → 激活 MoE experts (gaussvq8z_256 或 MXFP4) → FP8 up-proj → signal ev_join_
   └─ Branch B (s_main): 32 GDP (或 8 DSA) mixers → o_proj → FFN norm → shared_w1（并行）
Join (s_main): wait ev_join_ → 把 routed 输出直接融合进 shared_w2 的残差写
```

因为两条 stream 触碰**不相交的权重和 buffer**，输出相对顺序执行是 **bit-exact**（$\max|\Delta|=0.0$）。单因子消融显示：2-stream 单独让 $B=1$ 解码 **+15.2%**（278.06 → 320.43 tok/s），$B=8$ **+18.0%**（1,479.04 → 1,745.58 agg tok/s）。

### 3.3 消费级 Blackwell (sm_120a) 内核设计

关键约束：sm_120a **缺少 tcgen05.mma 和 TMEM**（datacenter sm_100 才有）。所有内核通过反汇编检查确认零 datacenter-only 指令，且**不用 `--use_fast_math`** 以保证 IEEE-exact FP32 递归在 2M token 后仍稳定。

- **MoE decode**：$B=1$ 用寄存器精简的标量 W1 kernel + 无 bank conflict 的 shared-memory W2 reduction（`s_h[64][33]`）；$K\ge2$ 切到 Tensor Core `mma.m16n8k16` + 16 KB 预签名查找表 + 4-warp split-K reduction。
- **ncu 指导的融合**：融合 norm 让 `layernorm_bf16_3072` 降 **4.5×**（9.34 → 2.06 μs）；`MQA_SPLIT_K=32` 让稀疏注意力解码降 **28%**（51.60 → 36.96 μs）。
- **Prefill**：2D work-queue + 双缓冲 `cp.async` MoE kernel（比 1D 循环快 **13×**）+ 零 shared-memory 双行 GDP（2.45×）+ Tensor Core DSA + 确定性 warp prefix-sum top-k。

### 3.4 Roofline 分析与调度器取证

无词表筛选时每步读 **3.88 GB** 激活权重；Stage-1 shortlist 后降到 **3.46 GB/tok**。

对照 RTX 5090 GDDR7 四个参考点：名义 1,792 GB/s、stock-P1 理论 1,766.5、实测流式上限 1,564.9、实测 D2D copy 1,510.54。在 332.90 tok/s graph replay 下，解析流量 **1,152.0 GB/s**——达到流式上限的 **73.6%**、D2D copy 的 **76.3%**、名义峰值的 **64.3%**（未 shortlist 字节等效 82.6%）。

**两个比内核微调更大的调度器修复**：
- **细粒度 KV 容量桶（+10.3%）**：原来 bucket 从 2k 直接跳到 34k，16k batch 要扫 ~30k 空 padding。加中间桶后 $B=4@16k$ 从 799.6 → 882.01 agg tok/s。
- **Co-Batched 前缀准入（+81.2% live）**：原来每 5 步才接受一个缓存前缀命中，共享 100k agent 卡 414 ms。引入 `fast_tail_` 队列 + epoch 跟踪 + 惰性后缀匹配后，100k swarm（c=1024）从 478.8 → 867.58 agg tok/s（$B=8$），$B=16$ 达 943.11，$B=32$ 达 965.66（GPU graph 1,512.05）。

### 3.5 快速词表筛选（lm_head shortlist）

FP8 输出头 $[262{,}144, 3{,}072]$（806 MB）单独占基础解码流量的 **20.8%**，且高秩结构让低秩 SVD / 2–3 bit 压缩失效。两阶段 Cauchy-Schwarz 过滤（在 CUDA Graph 内）：

**阶段 1**：453.5 MB 的 4-bit 代理 $\hat{W}$ 给全词表打分，同时找到精确 FP8 参考 logit $L_{\text{best}} = w_{\text{idx}_{\max}}^\top x$。

**阶段 2**：只保留上界能通过 `min_p` 的行：

$$U_i = \hat{w}_i^\top x + \|E_i\|_2 \|x\|_2 \ge L_{\text{best}} + \mathbb{I}(T>0)\, T \ln(\text{min\_p}) - \epsilon(T)$$

其中 $\|E_i\|_2$ 是保守的 FP16 逐行误差范数，$\epsilon(T) = 2\times10^{-3}\max(1,T)$。幸存者由 persistent 340-CTA kernel 精确 FP8 重打分；若幸存者 >8,192 自动回退全精确 FP8（$B\ge4$ 时跨 lane 共享）。

**效果**：head 延迟 0.475 → 0.259 ms（**1.83×**），$B=1$ 提升 **+5.0%**；Stage-2 dispatch 从 107.8 → 30.8 μs。`min_p=0.005` 时经验分歧可忽略（$\mathrm{KL}_{\text{FP64}}=3.25\times10^{-12}$，$B=1$ 16/16、$B=2$ 32/32 greedy 精确匹配）。

### 3.6 2-bit 稀疏 KV（ZL2）与 2M 常驻

每个 token 在 8 个 DSA 层存 640 个值（256 K + 256 V + 128 $K_{\text{idx}}$），FP8 下 5,280 B/tok。ZL2 编解码器：
- **RHT-128 旋转** + 8D 向量用 2 KB codebook（`gaussvq8z_256`）编码
- 附加 FP16 scales + 每页 $[k_{\min}, k_{\max}]$ 包围盒（64-token 页）
- 保留 4 页 FP8 热窗口（sink + 近期 token）

**字节账**：
- 仅 codes：160 B/tok/layer（2.000 bits/val）
- 加 FP16 scales：170 B/tok/layer（2.125 bits/val）
- 加 page boxes：178 B/tok/layer（2.225 bits/val）= 8 层共 **1,424 B/tok**，比 FP8 小 **3.71×**，2M token 时 **2.78125 GiB**

**Dual-Profile 策略**：2-bit 量化会软化逐字复制（MRCR 15/20 vs FP8 18/20），所以 ≤128k 默认无损 FP8，超长上下文和大 swarm 才切 ZL2。

**2M 里程碑**（Table 1）：2,097,152 token 在 **31,421 MiB** 内常驻，FP32 递归稳定（`ssm_rms=0.0539`），2.0M prompt 逐字召回通过。Prefill 5,756 tok/s，解码 244.22 tok/s。

### 3.7 投机解码与精确 GDP 回滚

原生 MTP-3 drafter（1.75 GiB）压缩 **3.54×** 到 0.495 GiB（1.125 bpw RHT-128），配 HotSAM 后缀自动机（0.28 μs）+ RepoSuffixStore（0.02 μs）。

**关键难点**：拒绝一个猜测 token 会破坏原地 3-Householder GDP 状态。解法是每个候选分支在**非变异 scratch buffer** 中验证（`slot0_mutation=0.0`），只回放被接受的前缀（23–112 μs）。错误分支对照会发散 13.78。

**成绩**：新推理 504.64 tok/s（novel0）、bit-exact 代码编辑 **1,830 tok/s**；SWE-bench 真实轨迹上 295,117 步投机维持 **2.47 accepted tokens/step**。

### 3.8 三层工作站内存与 CPU Sidecar

GPU 解码到 300–1,800 tok/s 后，host 侧工作（冷 prefill、哈希、沙箱、语法检查）成为真瓶颈。ZeroLattice 把 GPU server 钉在 CCD0（`OOMScoreAdjust=-900`），CPU helper 隔离到 CCD1（`sandbox.slice`）：

- **Tier-2 HugeTLB RAM Pool（28 GiB）**：2 MiB 大页，FP8 达 **19.72 GB/s（3.41×）**、ZL2 达 14.67 GB/s（2.79×），bit-exact。
- **Tier-3 Direct NVMe Slabs**：10 GiB `io_uring O_DIRECT` slab（CPU-direct M.2_1），BLAKE3 键控，冷 500k 上下文 **114.28 ms** 恢复（6.49 GB/s）。刻意跳过 cuFile（GeForce 上 bounce-buffer 回退）和 LZ4/Zstd（熵饱和 2-bit cache 压不动）。
- **零 VRAM CPU 协处理器**：tmpfs 6 GiB + /dev/shm 2 GiB + zstd zram 8 GiB，承载 XXH3_128 哈希（1M 时 0.155 ms）、bwrap 沙箱（12–16 ms）、ONNX INT8 effort router（0.08 ms）、CPU repo 索引（7.3 ms）——全部 **0 MiB GPU VRAM**。

---

## 4. 实验评估与 Benchmark 关键发现

### 4.1 硬件与基线

- **平台**：RTX 5090（32 GB GDDR7，sm_120a），Ubuntu 26.04.1，nvidia-open 620.70.10，CUDA 13.5.79，**锁定 420.00 W**（允许 <1s 的 432–438 W 瞬时尖峰）
- **基线**：llama.cpp（commit 8899c49，UD-IQ2_XXS，24.9 GiB 权重，F16 KV，100% GPU 常驻）

### 4.2 吞吐对比（Table 2）

| 系统 | GiB | Raw $B=1$ | Prefill 2k/32k | Batch/Spec | WT-2 PPL |
|---|---|---|---|---|---|
| Native MXFP4 (2-tier offload) | 54.11 | 3.28 | – | – | 5.5228 |
| llama.cpp UD-IQ2_XXS | 24.90 | 202.98 ± 5.42 | 4,952.9 / 4,525.0 | -c 131072 | 6.1252* |
| **ZeroLattice (FP8 default)** | 27.44 | **320.43 (332.90)** | **10,069.7 / 8,669.2** | $B=8$: 1,745.58 / edit 1,830.00 | 6.4512 |
| **ZeroLattice (ZL2 KV)** | 27.44 | 313.82 | – / 8,441.7 | 100k $B=8$ live: 867.58 (graph 1,512.05) | – |

**关键**：引擎套件 **1.58×**、graph replay **1.64×** 快于 llama.cpp；prefill **2.03×**（2k）/ **1.92×**（32k）。

**PPL 不可直接比较的诚实说明**：llama-perplexity 每 2,048 chunk 只评 warm 后半段（8,184 预测，每 chunk 重置 BOS），ZeroLattice 评全部 16,384 cold-start token 且用不同 checkpoint。两者都标为未校准。

### 4.3 公开基准（Table 3）

- **AIME 2025**：avg@16 **93.33%**（448/480），maj@16 = 29/30，pass@16 = 30/30
- **LiveCodeBench v6**：**89.33%**（469/525，19,611 hidden tests），pass@3 = 161/175，Hard 79.2%
- **OpenAI-MRCR**：19/20（95.0%，≤128k），均值 0.9496
- **BFCL v3**：278/300（92.7%），0 JSON 失败
- **MATH-500 L5**：52/54（96.3%）
- **SWE-bench Verified**（n=50）：首轮 **39/50**（1.54× 生成墙钟），重试 2 个截断任务后 **41/50**（1.28×）；生成速度 190.5 vs 100.8 tok/s（**1.89×**），92.3% 前缀缓存命中（30.2M prompt token）
- **Terminal-Bench 2.0**：28/50（18 timeout）vs llama 32/50（10 timeout）；**零非超时错答损失**，25 个 clean both_pass 对中 17/25 更快（中位 1.53×）

### 4.4 25 分钟混沌生产压测

199 波混沌流量：**3,382 请求**、394 中途取消、197 工具往返、99.5% 缓存命中（含驱逐抖动）、197 个恶意 401/400 探测。**10/10 硬门通过**，零错误、零 KV 页泄漏、0.0 MiB 稳态显存漂移、峰值 65.42°C。

### 4.5 消融实验（Table 4，单因子隔离）

| 单因子 | Control | Treatment | Delta |
|---|---|---|---|
| 2-stream vs 1-stream ($B=1$) | 278.06 | 320.43 | **+15.2%** |
| 2-stream vs 1-stream ($B=8$ graph) | 1,479.04 | 1,745.58 | **+18.0%** |
| lm_head shortlist ($B=1$) | 241.48 | 253.43 | +5.0% |
| 384-thr norm fusion (graph) | 314.97 | 332.90 | +5.7% |
| Fine PAGE_CAP_BUCKETS ($B=4$ 16k) | 799.56 | 882.01 | **+10.3%** |
| fast_tail_ queue (100k $B=8$ live) | 478.80 | 867.58 | **+81.2%** |
| T=2048 prefill (1s_nt2→2s_nt4) | 8,121.5 | 10,069.7 | +24.0% |
| PDL / griddepcontrol ($B=1$) | 320.43 | 315.79 | **−1.5%（杀掉）** |

**贡献最大**：调度器修复（+81.2% live、+10.3% batch）> 2-stream 重叠（+15–18%）> norm 融合（+5.7%）> shortlist（+5.0%）。

### 4.6 量化配方消融（Table 5 Part A）

- **A0**：均匀 2.0 bpw RTN（无 RHT）→ lastKL 4.8423，Top-1 **0.00%**（灾难性崩溃，证明旋转不可省）
- **A1a**：RHT + gaussvq8z_256（精确 $0^8$ 槽）→ lastKL 0.7356，Top-1 43.75%
- **A1b**：$0^8 \to 1^8$ → lastKL 0.7131，Top-1 46.88%（**退役 $0^8$ 假设**，$\Delta$lastKL = −0.0225，+3.13 pp）
- **A2b**：w1 LDLQ + w2 3-gain RTN → lastKL 0.6219，allKL 0.2316（避免 pooled-$w_2$ 尖峰 +0.18–0.20）
- **A4+**：U4_plus8vip16（26.79 GiB）→ lastKL 0.2218，Top-1 **75.00%**

**跨架构迁移**：同配方迁移到 Qwen3-30B-A3B（61.1 GB BF16）：Sub9（8.6 GB，2.06 bpw）lastKL=0.1751、Top-1 90.6%；Flagship（10.7 GB，2.63 bpw）lastKL=0.1794、Top-1 87.5%——远超 llama.cpp UD-IQ1_S（lastKL=0.7055，62.5%）。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **消费级/工作站单卡跑大 MoE**：32–96 GB 显存卡（RTX 5090 / RTX PRO 6000）上的本地 agentic coding、长上下文 RAG、私有化部署。
- **超长上下文常驻**：需要 1M–2M token 单卡驻留、且能接受 2-bit KV 精度折损的场景（Dual-Profile 自动路由）。
- **高并发共享前缀 swarm**：多 agent 共享 100k 前缀的负载（`fast_tail_` 队列收益最大）。
- **对启动时间敏感**：~3.5s 冷启动适合 serverless / 快速迭代。

### 5.2 潜在代价与局限性

- **2-bit KV 精度折损**：MRCR 15/20 vs FP8 18/20；1.0M/1.5M 单次试验检索 miss（默认粗筛只保留 512 页 = 2M prompt 的 1.56%）。作者明确把"stage-by-stage survival logging + RULER 多针扫描"列为下一步。
- **投机解码在超长上下文关闭**：Table 1 显示 1.0M 以上 `Draft+SL=Off`，因为 drafter 收益被长上下文开销淹没。
- **硬件前提假设**：sm_120a 专属内核（无 tcgen05/TMEM）、CUDA 13.5、nvidia-open 驱动、`pcie_aspm=off`、Resizable BAR、非 XMP DDR4——**14 条硬件/内核地雷**（Appendix A）说明这套系统对裸机调优极度敏感（如 `-lmc` 会掉 16–20%、`expandable_segments:True` 与 CUDA Graph 冲突）。
- **PPL 未校准**：6.4512 vs llama 6.1252 不可直接比较，作者诚实标注。
- **SWE-bench n=50 样本小**：非劣性声明受限，且 2 任务重试是非对称的。
- **RTX PRO 6000 投影未实测**：Appendix D 只是解析外推。

### 5.3 给推理 Infra 工程师的启发

1. **先做字节流量剖析，再谈优化**。"87.7% Non-MoE Wall" 这个发现直接推翻了"MoE 只压专家"的直觉——**任何优化前先量化每 token 的真实字节分布**。
2. **调度器 bug 常常比内核微调大一个数量级**：+81.2%（fast_tail_）和 +10.3%（细粒度 bucket）远超任何单内核优化。**live HTTP trace vs 纯 CUDA Graph replay 的对比**是发现系统 bug 的利器。
3. **结构性并行窗口值得挖掘**：残差独立性让 2-stream 重叠做到 bit-exact +15–18%，这是"免费午餐"式的架构级收益。
4. **诚实记录死路（GRAVEYARD.md）**：论文列出 12+ 条失败尝试（$0^8$ 槽、pooled w2 LDLQ、PDL、MQA_SPLIT_K=64、MoE self-speculation 等），这种**负结果工程纪律**极值得借鉴。
5. **内存分层要按"熵"决策**：2-bit VQ cache 熵饱和，LZ4/Zstd 压不动——**不要盲目套通用压缩**；GeForce 上 cuFile 会 bounce-buffer 回退——**要按硬件实测选路径**。
6. **CPU/GPU 隔离到不同 chiplet**：当 GPU 解码到 300–1,800 tok/s，host 侧工作成为真瓶颈，CCD 隔离 + `OOMScoreAdjust` 是低成本高收益的系统级手段。
7. **精确回滚的 scratch buffer 模式**：对任何有原地状态（SSM/递归/线性注意力）的模型做投机解码，**非变异验证 + 前缀回放**是通用范式。

---

**总结**：ZeroLattice 是一篇罕见的"全栈协同设计"范本——它没有发明单一银弹，而是把量化算法（QuIP#/QTIP 血统）、Blackwell 消费级内核、CUDA Graph 调度、Linux 内存分层、投机回滚五层同时打磨到极致，最终在 420W 单卡上实现了 95B 模型 2M 上下文的可用推理。其最大方法论价值在于：**用精确字节剖析定位真瓶颈，用调度器取证发现大 bug，用负结果纪律避免重复踩坑**。

---

### 精读 4：基于 TLX 内核在 AMD MI350X 上加速 Muse Spark Open 解码
- **英文原标题**: Faster Muse Spark Open decoding on AMD MI350X with TLX kernels
- **来源 / 类型**: PyTorch Official Blog (blog) | **细分方向**: 高性能算子与图编译
- **综合评分**: 7.46 (AI 价值分: 8.5 / 热度分: 4.5)
- **原文链接**: https://pytorch.org/blog/faster-muse-spark-open-decoding-on-amd-mi350x-with-tlx-kernels/

# 深度阅读报告：基于 TLX 内核在 AMD MI350X 上加速 Muse Spark Open 解码

> **论文/博客**：Faster Muse Spark Open decoding on AMD MI350X with TLX kernels
> **来源**：PyTorch Official Blog（Meta × AMD 联合发布）
> **核心对象**：816B MoE 模型（MXFP4 量化）在 8×AMD MI350X 上的 Decode 阶段算子级优化

---

## 1. 核心导读与一句话洞察 (TL;DR)

**一句话洞察**：这篇博客用 Meta 自研的硬件原生 Triton 扩展 **TLX**，把 Muse Spark Open（816B MoE，MXFP4）在 8×MI350X（TP8/EP8）上的 decode 路径从"几十个小 kernel 拼装"重构为"少量融合 kernel + 单层 monokernel"，在**数学等价、精度无回归**的前提下，把 batch=1 的 TPOT 从 **9.34 ms 压到 3.59 ms（−61.6%）**，单卡吞吐从 **13 → 34 tokens/s（2.6×）**。

**核心问题**：标准 SGLang 1.0.0 在 AMD MI350X 上服务 MXFP4 MoE 模型时，decode 阶段被大量 4–6 µs 的小 kernel 启动开销、专家并行（EP）的负载不均衡、以及 KV/权重访存带宽利用不足所拖累。

**核心创新手段**（四类，按贡献占比）：
1. **跨 GPU 负载均衡**（约 38%）：把 EP 专家改为 **TP 专家副本**，每张卡对每个 token 做等量工作；pooler/router 按卡切分而非全卡重复计算。
2. **吃满带宽与 CU**（约 32%）：FP8 K/V 经 LDS 传输、split-KV 计划填满 256 个 CU、decode GEMM 逼近 HBM 带宽下限（5.41 TB/s）。
3. **融合削减 launch**（约 30%）：小 kernel 链合并；batch 1–8 时整层用 **monokernel 单次 persistent launch** 完成，batch=1 再降 33%（5.33 → 3.59 ms）。
4. **通信与计算重叠**：all-reduce / all-gather 内嵌进 GEMM 与 MoE kernel，monokernel 提前发权重加载、用带 tag 的 mailbox 跨卡传值。

**硬核收益**（batch 1–64，三次运行中位数）：
- TPOT：9.34 → 3.59 ms（B=1，−61.6%）；15.97 → 10.41 ms（B=16，−34.8%）；25.38 → 20.47 ms（B=64，−19.3%）。
- 单卡吞吐：13 → 34 tokens/s（B=1）；278 → 349 tokens/s（B=64）。
- 精度：GSM8K 97.80% vs 97.73%，所有配对差值的 95% bootstrap 区间均含 0，**无回归**。
- 代价：权重显存 87.4 → 186.5 GB/GPU，KV pool 19.2M → 3.1M tokens。

---

## 2. 背景痛点与系统瓶颈剖析 (Why It Matters)

### 2.1 模型与负载特征

Muse Spark Open 是 816B 参数、**每 token 激活约 42B** 的多模态 MoE，1M 上下文。语言 decoder 共 62 层：
- **46 层滑动窗口注意力**（窗口 2048）+ **16 层全局注意力**；128 个 query head 共享 16 个 KV head，每 head 64 维。
- 每层 router 从 256 个 SwiGLU 专家中选 top-8；**pooler 把 8192 维压到 4096 维**喂给专家，unpooler 再还原。
- 每个选中专家输出先做 RMSNorm 再加权求和——**这意味着若把单个专家切到多卡，必须先加完部分和再做 norm**，这是后面 TP 专家设计的约束来源。
- 层 1–60 的路由专家被 AMD Quark 量化为 **OCP MXFP4**（4-bit E2M1 值 + 每 32 元素一个 E8M0 scale），其余保持 BF16；MoE kernel 对激活也量化到 MXFP4（A4W4）。

### 2.2 物理瓶颈定位

Decode 阶段是典型的 **Memory-bound + Launch-bound 双重受限**：

1. **Launch 开销主导**：profile 显示 batch=16 时一个 decode step 有 **1,402 次 kernel launch**，GPU 时间 14.69 ms。单个滑动窗口层有 **23 个 kernel 仅 207 µs**，其中 norm、RoPE、KV 写、量化、routing 这些小 kernel 只搬几 KB 数据，却各耗 4–6 µs——几乎全是启动成本。
2. **EP 负载不均衡**：基线用 expert-parallel，每个专家独占一张卡。decode 时各卡抽到的专家数不同，**整个 step 要等抽到最多专家的那张卡**（straggler 效应）。且 finalize、unpooler、all-reduce 是串行独立 launch。
3. **注意力 CU 利用不足**：TP8 下每卡只持有 16 个 KV head 中的 2 个，KV 序列切分不够细，**256 个 CU 填不满**；KV tile 以 BF16 存 LDS，占用翻倍。
4. **Dense GEMM 带宽墙**：decode 的 dense 投影是 1–64 行的 skinny GEMM，理论下限 = 权重字节 / 5.41 TB/s（实测 HBM 读带宽）。SGLang 的 Triton split-K GEMM 与 AITER Triton GEMM 离这个下限有距离。
5. **通信暴露**：all-reduce / all-gather 作为独立 launch 暴露在关键路径上。

### 2.3 之前方法为何不够好

- SGLang 1.0.0 的 QKV epilogue 已折叠了部分小算子，但**跨层边界（o_proj → routing）仍有 11 次 launch**，且**每张卡都完整计算 pooler 和 router**，浪费 8× 算力。
- EP 方案在 MoE 稀疏路由下天然不均衡，且专家部分和需要跨卡聚合后再 norm，难以融合。
- 通用 Triton kernel 在 AMD 上无法精细控制 LDS 布局、CU 映射与跨卡通信时序，难以逼近硬件下限。

---

## 3. 核心架构与关键技术深潜 (How It Works — 重点详讲)

TLX 是 Meta 对 Triton 的**硬件原生扩展**，允许 kernel 显式 pin 内存布局、控制 CU 映射、在 kernel 内发起跨卡通信。整体替换策略是"**数学等价、逐组替换**"，按 batch size 决定哪些 kernel 生效。下面按优化组深潜。

### 3.1 小 kernel 融合：消灭 4–6 µs 的 launch

**机制**：把作用于同一批行的连续小 kernel 合并为一个 kernel，**中间结果留在寄存器**，并在相同位置做舍入（保证数值一致）。

- `tlx.ops.qk_norm_rope_kv_cache`：每个 token 一个 program，一次完成 q/k RMSNorm、RoPE、FP8 KV-cache 写入、query 量化。
- attention 输出的 `norm × sigmoid gate`、层边界 norm 同样融合。

**收益**：batch=16 时该阶段 1.20 → 1.13 ms/step（因 SGLang 已折叠部分，增益有限）；端到端 TPOT 10.77 → 9.97 ms（B=4）、16.19 → 15.60 ms（B=16）。

### 3.2 MoE：TP 专家 + 单次 persistent launch（最核心创新）

**问题**：EP 下 straggler 等待 + 多段串行 launch。

**设计**：`tlx.ops.tpmoe_mxfp4` 在**每张卡上保留每个专家的 TP 副本**（每个专家中间列与输出列的 1/8），于是**每张卡对每个 token 做完全等量的工作**，彻底消除 straggler。整个 decode MoE block 在**一次 persistent launch** 内完成：

1. pooled 行的 MXFP4 量化；
2. 两次专家 GEMM（gate/up 与 down）；
3. 中间结果的 all-gather；
4. 本卡列上的 per-expert RMSNorm + 加权求和（**先聚合部分和再 norm**，满足模型语义）；
5. unpooler 的本卡切片；
6. all-reduce；
7. 下一层的 norm 边界。

**关键约束与代价**：TP 副本使权重显存翻倍（87.4 → 186.5 GB/GPU），KV pool 从 19.2M 缩到 3.1M tokens——这是用显存换负载均衡与融合的典型 trade-off。

**收益**：配合 MoE 前端（router/pooler/top-k/sort 融合），batch=16 时 TPOT 15.60 → 13.39 ms。

### 3.3 注意力：FP8 K/V 端到端 + split-KV 填满 CU

**机制**：
- K/V 全程保持 **FP8 存于 LDS**，读出后再 upcast，**KV tile 的 LDS 占用减半**，可容纳更大 tile / 更多并发。
- TP8 下每卡仅 2 个 KV head，因此 decode 计划**把 KV 序列切得足够细以填满 256 个 CU**（split-KV）。
- 直接接受 SGLang 的 int64 序列长度，**省掉每层一次 cast kernel**。
- 在 split-K reduce 阶段**按位一致地**应用输出 RMSNorm × sigmoid gate。
- 16 个全局注意力层复用同一 kernel，只是计划适配更长上下文。

**收益**：batch=16 时 attention 0.89 ms vs 2.51 ms/step；TPOT 13.39 → 11.78 ms。

### 3.4 Dense GEMM：逼近 HBM 带宽下限

**机制**：decode 的 dense 投影是 1–64 行 skinny GEMM，下限 = 权重字节 / 5.41 TB/s。改用两个 `tlx.ops.mm` kernel：
- **≤8 / 16 / 32 行**（按 shape 选择，o_proj 全行）：**unsplit register kernel**，权重流经 L2 而不驻留；
- **更大行数**：**split-K kernel**，用 512–1,152 个 program 覆盖 256 CU，FP32 部分和按**固定顺序**累加（保证确定性）。

**收益**：TPOT 8.14 → 7.85 ms（B=4）、11.78 → 11.53 ms（B=16）。

### 3.5 层边界：o_proj → routing 一次 launch

**问题**：attention 后依次是 o_proj GEMM、all-reduce、边界 norm、pooler、router、top-8、专家排序——**11 次独立 launch**，且每卡重复算完整 pooler/router。

**设计**：一个融合 TLX kernel 作为**每层一次 persistent launch**：
1. 每卡算自己的 o_proj 部分和；
2. 通过 **AMD Infinity Fabric** 交换部分和，**按 rank 顺序**累加；
3. 在求和后的行上做边界 norm；
4. **每卡只算自己那份 pooler（FP8 + per-row scale）和 router logits**；
5. gather 后每卡各自选 top-8，**直接把 routing 交给 `tpmoe_mxfp4`**。

**确定性设计（亮点）**：TLX 允许 kernel **pin 布局**。all-reduce 中每个 lane 从 8 张卡加载**相同的 16 字节切片**，按 rank 顺序在 FP32 累加、**只舍入一次到 BF16**。所有 all-reduce 路径共用此求和，因此**无论 token 数多少，每个 rank、每条路径产出完全相同的比特**——这对分布式推理的可复现性至关重要。

**收益**：batch=16 时该阶段 2.01 ms vs 4.34 ms/step；TPOT 7.85 → 6.70 ms（B=4）、11.53 → 10.37 ms（B=16）。

### 3.6 Decode Monokernel：batch 1–8 整层一次 launch

**动机**：即使经过上述融合，batch 1–8 时一层仍有 **6 次 launch**，每次都有 ramp-up/drain。

**设计**：`tlx.ops.muse_decode_monokernel` 把层 1–60 的**整层**做成**每卡一次 persistent launch**：
- **256 个 program，每个 CU 一个，整层常驻**；
- **静态计划**把各阶段（QKV 投影 → 专家 → unpooler）按序分配到 program；
- 每个 program **在等待输入之前就先发权重加载**（prefetch 隐藏延迟）；
- 每卡只读自己 1/8 的 pooler/unpooler/router；
- **Mailbox 传值**：每个 32-bit 值带 per-launch tag，用**一次 8 字节 store** 写出——**值本身就是 ready flag**，无需 fence、无需清零、无需跨 graph replay 的 host 状态；跨卡值经 Infinity Fabric push；
- **无死锁保证**：所有 program 常驻 + 每阶段只读更早阶段写入的值 ⇒ 结构上不可能死锁；等待超时则 **trap 而非 hang**；
- 首个 stage 把 launch 代码**预热进每个 XCD 的 L2**。

**收益**：相比同套 TLX kernel 无 monokernel，TPOT 5.33 → 3.59 ms（B=1，−33%）、5.81 → 4.16（B=2）、6.70 → 5.35（B=4）、8.11 → 7.29（B=8，−10%）。

**图 6 的 in-kernel 时间线**（B=4，滑动窗口层）：attention + routing 占前 36 µs（含 3 次跨卡交换）；专家 GEMM 约 21 µs；最后 14 µs 是**大部分 program 在等待的交换链**——作者明确指出这是下一步优化目标（尾部等待 + 在 routing 完成前就发专家权重）。

---

## 4. 实验评估与 Benchmark 关键发现 (Numbers & Ablations)

### 4.1 测试平台与基线

- **硬件**：8×AMD MI350X 单节点，TP8/EP8。
- **模型**：`amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4`（rev 17159bf7）。
- **基线**：`lmsysorg/sglang-rocm:v1.0.0-rocm10-mi35x-20261203`（SGLang main 22b626be16，ROCm 10.0.0，PyTorch 2.11，ROCm Triton 3.8.0，AITER，FlyDSL 0.4.2），启用公开 ROCm recipe flags（`SGLANG_USE_AITER=1`、`MUSE_MOE_BACKEND=flydsl`、`--attention-backend aiter`、`--kv-cache-dtype fp8_e4m3`、`--context-length 32768`、`--mem-fraction-static 0.85` 等），无投机解码。
- **TLX 侧**：同镜像，仅三处改动——换 `facebookexperimental/triton@6f4f919e`（3.9.0+fb）、SGLang 分支 `zztbit/sglang:muse-fbtriton-tlx`（加 `tlx_ops.py`/`tlx_tp_moe.py`/`tlx_monokernel.py` 及开关）、`--mem-fraction-static 0.86`。
- **负载**：random prompts，~8K 输入 / 1K 输出，batch 1–64，每档 3 次取中位数。

### 4.2 端到端结果（Table 1）

| Batch | 1 | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|---|
| TPOT SGLang (ms) | 9.34 | 9.83 | 10.66 | 12.18 | 15.97 | 20.32 | 25.38 |
| TPOT TLX (ms) | 3.59 | 4.16 | 5.35 | 7.29 | 10.41 | 14.16 | 20.47 |
| 变化 | −61.6% | −57.7% | −49.8% | −40.1% | −34.8% | −30.3% | −19.3% |
| 吞吐 SGLang (tok/s/GPU) | 13 | 24 | 45 | 77 | 114 | 177 | 278 |
| 吞吐 TLX (tok/s/GPU) | 34 | 56 | 88 | 126 | 177 | 254 | 349 |

**关键观察**：**小 batch 收益最大**（launch 开销与 straggler 占比最高），大 batch 收益收窄（compute 占比上升，融合红利递减）。吞吐提升 1.26–2.6×。

### 4.3 精度验证（Table 2）

| Benchmark | SGLang | TLX | 差值 [95% CI] |
|---|---|---|---|
| GSM8K (1,319) | 97.80% | 97.73% | −0.08 [−0.61, +0.45] |
| AIME26 (30×8) pass@1/pass@8 | 96.25%/100% | 96.25%/100% | +0.00 [−3.75, +2.92] |
| GPQA Diamond (198×8) | 89.20% | 90.59% | +1.39 [0.00, +2.90] |
| MindCube tinybench (1,050) | 78.86% | 77.81% | −1.05 [−3.81, +1.71] |
| Video-MME short (900) | 89.67% | 89.56% | −0.11 [−1.56, +1.44] |

**所有配对差值的 95% bootstrap 区间均含 0**。作者解释：多数 TLX kernel 与被替换 kernel **按位一致或仅差几个 ulp**；TP 专家与 monokernel 因 **FP32 部分和累加顺序不同**，长生成可能发散——这是数值差异的唯一来源。

### 4.4 消融与归因（batch=16，TPOT 16.19 → 10.37 ms）

按优化组逐步叠加（端到端）：
- 小 kernel 融合：16.19 → 15.60 ms
- MoE（TP 专家 + 前端）：15.60 → 13.39 ms（**最大单步贡献**）
- Attention（FP8 K/V + split-KV）：13.39 → 11.78 ms
- Dense GEMM：11.78 → 11.53 ms
- 层边界融合：11.53 → 10.37 ms

**四类归因占比**（batch=16）：负载均衡 ~2.2 ms（38%）> 带宽/CU 利用 ~1.9 ms（32%）> 融合减 launch ~1.75 ms（30%）；通信重叠内嵌在上述收益中，不单列。

**Profile 佐证**：batch=16 单步 GPU 时间 14.69 → 8.56 ms，launch 数 **1,402 → 478**；滑动窗口层 23 kernel/207 µs → 7 kernel/128 µs（B=16），B=4 时 21 kernel/170 µs → 6 kernel/97 µs → monokernel 单次 71 µs。

---

## 5. 工程落地启发与局限性审视 (Takeaways & Trade-offs)

### 5.1 适用场景

- **超大 MoE 模型的低延迟 decode 服务**（尤其 batch 1–16 的在线交互场景），TPOT 是核心 SLA 指标时收益最显著。
- **AMD MI350X/MI355X 平台**上的 MXFP4 量化模型（Quark 量化链路）。
- 对**数值可复现性有要求**的分布式推理（确定性 all-reduce 设计可直接借鉴）。
- 显存充裕、可接受权重副本翻倍的部署（186.5 GB/GPU 需 MI350X 的 288 GB HBM3e 级别容量）。

### 5.2 潜在代价与局限性

1. **显存代价显著**：TP 专家副本使权重 87.4 → 186.5 GB/GPU，KV pool 19.2M → 3.1M tokens（约 6× 缩水）。长上下文、高并发场景需重新权衡。
2. **batch 上限**：monokernel 仅覆盖 batch 1–8、层 1–60；batch >8 回退到分层 kernel 路径，收益递减。
3. **编译器依赖**：结果基于 TLX 自带 Triton（3.9.0+fb）；**uTLX（stock-Triton 插件）当前更慢**，因编译器缺口尚未补齐——上游化受阻。
4. **集成未上游**：需自定义 SGLang 分支与开关，尚未进入主线（PR #51303、#57078 在推进）。
5. **硬件绑定**：依赖 AMD Infinity Fabric、XCD L2 预热、256 CU 拓扑等 MI350X 特性；MI450 需移植（计划用 Tensor Data Mover 做异步 HBM–LDS 拷贝）。
6. **尾部等待**：monokernel 最后 14 µs 大部分 program 空等，且专家权重在 routing 完成前未充分预取——仍有优化空间。

### 5.3 给推理 Infra 工程师的启发

1. **"融合到单次 persistent launch"是 decode 优化的终极形态**：当单层 kernel 数降到个位数后，launch 的 ramp-up/drain 成为新瓶颈，monokernel + 静态计划 + mailbox 同步是可行解。**值自带 tag 的 8 字节 store 作为 ready flag** 是极优雅的无 fence 同步原语。
2. **用显存换负载均衡**：MoE 的 EP straggler 在 decode 小 batch 下代价极高；TP 专家副本虽贵，但换来"每卡等量工作 + 全块融合"，在显存允许时是正确选择。
3. **确定性优先的通信设计**：pin 布局 + 固定 rank 顺序累加 + 单次舍入，使 all-reduce 跨路径按位一致——这是生产级分布式推理的必备属性，值得作为设计准则。
4. **带宽下限思维**：skinny GEMM 的优化目标应是"权重字节 / 实测 HBM 带宽"，据此选择 unsplit register kernel（小行数）vs split-K（大行数），而非盲目调参。
5. **按 batch size 分档选择 kernel 计划**：不同 batch 下瓶颈不同（launch vs compute vs 带宽），静态分档 + 运行时开关是务实工程策略。
6. **精度验证要用配对 bootstrap CI**：仅看均值差会误判；配对差值 + 95% 区间含 0 才是"无回归"的严谨证据。

---

**总结**：这篇博客是 AMD 平台上 MoE decode 优化的教科书级案例——它没有发明新算法，而是通过 **TLX 对硬件布局/通信时序的精细控制**，把"负载均衡、带宽利用、launch 融合、通信重叠"四类经典手段做到极致，并用严谨的精度统计与逐步消融证明了每一分收益的来源。其 monokernel 与确定性 all-reduce 设计，对任何异构推理栈都有直接借鉴价值。

---

## 三、48 小时全量相关内容清单与简介 (79 篇)

#### 1. [MAGI-2 on vLLM-Omni: Day-0 Support for OpenSource Largest MoE Diffusion Model Dec 29, 2026 · 35 min read Serving MAGI-2 on vLLM-Omni. We measured how expert precision, sparse attention and weight prefetching affect memory use and generation time.](https://blog.vllm.ai/blog/2026-12-29-magi2-day0) （MAGI-2 在 vLLM-Omni 上的 Day-0 支持：开源最大 MoE 扩散模型服务化）
- **来源**: vLLM Official Blog | **方向**: 推理引擎与集群调度 | **评分**: 7.76
- **内容介绍**: vLLM 官方博客详细介绍了在 vLLM-Omni 上对开源最大 MoE 扩散模型 MAGI-2 的 Day-0 支持。文章通过实测分析了专家精度、稀疏注意力和权重预取对内存占用与生成时间的影响，为大规模 MoE 扩散模型的推理部署提供了系统性的性能特征与优化方向。

#### 2. [Introducing the Cloud TPU Backend for vLLM-Omni: Image and Video Generation Dec 30, 2026 · 5 min read The Cloud TPU backend for vLLM-Omni serves FLUX, Qwen-Image, Wan, and LTX-2 on TPU v7x with Pallas attention, sequence and CFG parallelism, and opt-in compilation for FLUX, Qwen-...](https://blog.vllm.ai/blog/2026-12-30-vllm-omni-torchtpu) （vLLM-Omni 推出 Cloud TPU 后端：支持图像与视频生成）
- **来源**: vLLM Official Blog | **方向**: 异构硬件与端侧推理 | **评分**: 7.76
- **内容介绍**: vLLM-Omni 正式支持 Google Cloud TPU v7x 后端，为 FLUX、Qwen-Image、Wan、LTX-2 等图像/视频生成模型提供推理服务。核心实现包括基于 Pallas 的注意力算子、序列并行与 CFG（无分类器引导）并行策略，以及针对 FLUX、Qwen-Image、Wan 的可选编译优化。该工作将 vLLM 的多模态生成能力扩展到 TPU 生态，利用 TPU 高带宽与矩阵单元加速扩散模型推理，为异构硬件部署提供新路径。

#### 3. [ZeroLattice: Running a 95B Language Model at 2M Context on a Single 32 GB RTX 5090](https://arxiv.org/abs/2612.47041) （ZeroLattice：在单张 32GB RTX 5090 上以 2M 上下文运行 95B 语言模型）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 7.57
- **内容介绍**: ZeroLattice 是独立 C++20/CUDA 推理引擎，在 32GB RTX 5090 上零主机权重卸载运行 95.2B 的 Mistral 5 Nano，并支持 2M token 上下文。它结合混合精度压缩与双流执行、快速词表筛选、2-bit 稀疏 KV 压缩（Linux 大页与 NVMe 分层）以及带精确循环回滚的压缩投机草稿器。在 420W 功耗上限下，原始解码达 320-333 tok/s（较 llama.cpp 提升 1.58-1.64x），prefill 10k tok/s，位精确代码编辑 1,830 tok/s，并通过 AIME 2025 93.33%、LiveCodeBench v6 89.33% 等基准。

#### 4. [Faster Muse Spark Open decoding on AMD MI350X with TLX kernels](https://pytorch.org/blog/faster-muse-spark-open-decoding-on-amd-mi350x-with-tlx-kernels/) （基于 TLX 内核在 AMD MI350X 上加速 Muse Spark Open 解码）
- **来源**: PyTorch Official Blog | **方向**: 高性能算子与图编译 | **评分**: 7.46
- **内容介绍**: Meta 与 AMD 合作在 PyTorch 博客上展示了 TLX 内核在 8 卡 AMD MI350X（TP8/EP8）上加速 Muse Spark Open（MXFP4）解码的成果。相比原生 SGLang 1.0.0，在 batch size 1-64 范围内将每输出 token 时间（TPOT）提升了 19-61%，显著改善了 AMD 平台上的解码延迟，为异构硬件推理提供了可落地的算子优化方案。

#### 5. [vime v0.4.0 — High-Performance, Reliable RL Training Across Hardware Platforms Dec 29, 2026 · 11 min read Faster rollouts, sparse weight sync, and Ascend support in vime v0.4.0.](https://blog.vllm.ai/blog/2026-12-29-vime-v0-4-0) （vime v0.4.0：跨硬件平台的高性能可靠 RL 训练）
- **来源**: vLLM Official Blog | **方向**: 推理引擎与集群调度 | **评分**: 7.46
- **内容介绍**: vLLM 官方博客发布 vime v0.4.0，聚焦强化学习训练中的推理侧优化。该版本通过更快的 rollout 生成、稀疏权重同步以及华为 Ascend 硬件支持，提升跨平台 RL 训练的性能与可靠性。稀疏权重同步可减少训练与推理引擎间的通信开销，Ascend 支持扩展了异构硬件生态。虽然面向 RL 训练，但其 rollout 加速与权重同步机制直接关联推理引擎的吞吐与延迟优化，对推理 Infra 有参考价值。

#### 6. [InvariKV: A Fast, Bit-Reproducible Inference System for Long Reasoning Chains](https://arxiv.org/abs/2612.48839) （InvariKV：面向长推理链的快速、位级可复现推理系统）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.42
- **内容介绍**: 针对长推理链中可复现推理模式速度过慢（比 vLLM 最快模式慢 8-10 倍）的问题，InvariKV 以可复现性为设计约束，协同设计了 4-bit 驱逐缓存、多位置内核和调度不变性调度。其核心是使缓存状态仅依赖于已提交 token，从而证明投机解码的精确性，并给出五条充分规则。在 4B 模型上，InvariKV 比带 FP8 缓存的可复现引擎快 1.59-1.68 倍，在内存压力下甚至超过 vLLM 最快非可复现模式 1.08-1.32 倍，且输出在负载、步长和抢占变化下保持位级一致。

#### 7. [Read Once, Loop Many: Fast Long-Context Decoding for Looped Language Models](https://arxiv.org/abs/2612.46794) （一次读取，多次循环：循环语言模型的长上下文快速解码）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.42
- **内容介绍**: 循环语言模型每个 token 多次复用同一层块，每次循环都重读整个 KV Cache，导致严重内存带宽瓶颈：4K 上下文、32 次循环时生成一个 token 需读取 11GB，64 并发请求下读取占解码步 82%。ROLM 提出将上下文分块视为 MoE 专家，在 32 次循环中的 3 次运行全部专家，其余循环仅运行路由器和最信任的单个专家，无需训练与校准。在 vLLM 中，ROLM 将注意力内存流量降至 15%，Huginn 解码步加速 3.3 倍，Dory2.0-4B 在 128K 上下文加速 1.7 倍。相比 FlashLoop 和 WISE，在相近精度下每步耗时减半，跨四个模型家族和六个基准保持精度。

#### 8. [GhostCake: Your GPU Doesn't Need the Recurrent State](https://arxiv.org/abs/2612.47987) （GhostCake：你的 GPU 不需要循环状态）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.35
- **内容介绍**: 针对稀疏线性注意力（如 Sparse Delta Memory）中每请求状态可达 GB 级但每 token 仅触及少量行的特点，GhostCake 将主机内存转化为解码并发度。所有请求共享一个解码步，固定 CPU 线程原地更新主机行，并在延迟写入前返回输出依赖；编译器从每个模型的 GPU 内核直接推导出这种拆分 CPU 更新，跨层级复现位级输出。在消费级 GPU 上，卸载使较大 SDM 模型达到全 GPU 解码吞吐的 4.5 倍，较小模型达到 2.2 倍；在严格 token 延迟目标下，服务器接受 7.55 倍的排队有效吞吐。

#### 9. [Bifocal: Decoupled Near-Private and Far-Shared KV Drafting for Long-Context Speculative Decoding](https://arxiv.org/abs/2612.47059) （Bifocal：面向长上下文投机解码的解耦近私有与远共享 KV 草稿）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.35
- **内容介绍**: 长上下文投机解码中，滑动窗口草稿器丢弃远距证据，全历史草稿器则需 O(L) KV 缓存挤占并发请求。Bifocal 保留 O(1) 私有环形缓存处理近邻 token，并直接用目标模型一层作为无参数选择器从目标 KV 缓存读取远距 KV。针对 MLA 目标，共享压缩布局；针对 GQA 目标，提出 Bifocal-Anchor 通过学习局部残差对齐近远子空间。在 128K token 下，两种设计将私有草稿 KV 减少超过 99.6% 且无需主机卸载，在 LongCat-Flash-Lite 上取得最高接受率。

#### 10. [REDKNOT-MLA: Cross-Prefix Deep-State Reuse for Multi-Agent Systems on DeepSeek-V4.1-Flash](https://arxiv.org/abs/2612.46785) （REDKNOT-MLA：面向多智能体系统的跨前缀深度状态复用（基于 DeepSeek-V4.1-Flash））
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.35
- **内容介绍**: REDKNOT-MLA 针对多智能体 LLM 工作流（DAG 子代理反复消费相同源文件、工具输出和检索文档但角色提示不同）中传统精确前缀缓存无法命中跨前缀共享的问题。论文指出跨前缀共享占未缓存 prefill token 的 44%-69%，DAG 关键路径上达 54%-87%，导致商业 API 每任务成本 0.88-5.12 美元。该运行时构建于 DeepInfer 之上，部署在 8x 华为 Ascend 950DT NPU 集群，实现非侵入式跨前缀深度状态复用，在不牺牲准确率的前提下大幅降低多智能体推理成本。

#### 11. [AgentSession: A Session Protocol for Low-Overhead LLM Agent Serving](https://arxiv.org/abs/2612.48137) （AgentSession：面向低开销 LLM Agent 服务的会话协议）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 7.35
- **内容介绍**: 针对 LLM Agent 多轮对话中每轮仅追加少量 token 却重复传输完整历史、网关重复渲染分词、引擎缺乏会话级契约的问题，AgentSession 将 Agent 会话抽象为一等服务对象，定义规范消息增量（含工具调用 JSON）、ContextLease 生命周期、引擎原生后缀拼接、严格 token 回显校验与确定性重同步，并在现有前缀缓存原语上实现。在 A100 80GB 上运行 Qwen4-35B-A3B BF16，客户端线缆数据量降低 72.2 倍（121.7KB→1.69KB），引擎请求体降低 34.1 倍，中位 TTFT 降低 35.1%（390.0→253.2ms）；BFCL v4 前 20 个多轮任务协议线缆降低 35.5 倍且 252/252 增量请求状态正常、零错误零重同步；共享前缀集群批处理墙钟时间降低 1.70-2.52 倍，整轮 TTFT 降低 3.51-5.55 倍。

#### 12. [GGUFlash: An Inference Engine for Fast, Lossless Speculative Decoding of Quantized GGUF LLMs](https://arxiv.org/abs/2612.48743) （GGUFlash：面向量化 GGUF 模型的无损投机解码推理引擎）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.27
- **内容介绍**: GGUFlash 是一个开源 CUDA 推理引擎，针对量化 GGUF 模型实现快速且严格无损的投机解码。它解决了混合架构上并行多行验证改变浮点归约以及草稿拒绝时原地循环状态被破坏的问题，通过加载时 INT8 张量核权重重打包、行不变归约、位置键控采样以及磁带折叠循环状态回滚，覆盖稠密、Gated DeltaNet 混合和 MoE 架构。在 H100 上比 llama.cpp 快 2.96-6.21 倍，比原生 DFlash(2) 快 1.29-1.88 倍，且输出 100% token 一致。

#### 13. [MambaMolt: Low-Rank Recurrent State Truncation with Iterative SVD Update for Memory-Efficient Hybrid Mamba Inference](https://arxiv.org/abs/2612.48579) （MambaMolt：面向内存高效混合 Mamba 推理的低秩循环状态截断与迭代 SVD 更新）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.2
- **内容介绍**: 混合 Mamba 模型虽用循环层减少 KV 增长，但大 batch 服务中每请求循环状态仍占大量显存。MambaMolt 观察到状态能量集中在少数奇异方向且随解码演化，利用标量衰减与秩一写入，通过增量 SVD 更新低秩因子而无需稠密重构；引入读出加权截断（RWT）与头级秩校准（HRC）按头敏感度分配秩，并结合混合精度因子存储与读出优先核融合降低解码开销。在 Mamba-2 混合模型上平均秩 4 时仅需 1.3-2.0 有效比特/状态元素，64K 检索与推理精度接近 FP32，解码加速最高 1.62x，峰值吞吐提升 2.59x。

#### 14. [How Much Speedup Is Left for Speculative Decoding on MoE Models?](https://arxiv.org/abs/2612.47734) （MoE 模型上投机解码还剩多少加速空间？）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.2
- **内容介绍**: 系统分析 MoE 目标模型上投机解码的加速上限：验证需加载草稿 token 所选专家的并集，草稿越长成本越高。对比理想加速（草稿免费且全接受）与真实草稿在 6 个 MoE 和 4 个稠密目标上的表现，MoE 在每 token 选不同专家时仅达线性加速上限的 50%、共享专家时 60%，稠密为 70-78%。真实草稿下验证 token 翻倍仅多产出约 1 个 token，MoE 实际加速反降 10%；自适应缩短 DFlash 草稿在全专家驻留 GPU 时吞吐降 5%，全卸载时提升 45%。

#### 15. [DStream: Parallel Speculative Decoding with Streaming Target Features](https://arxiv.org/abs/2612.46599) （DStream：基于流式目标特征的并行投机解码）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.2
- **内容介绍**: DStream 针对并行草稿投机解码中后位预测准确率下降、早期错误阻塞后续正确 token 接受的问题，利用目标模型隐藏状态的渐进可用性，在验证过程中生成并细化草稿。它先对提交块重新打分以预判验证结果，再针对每个选定结果用中间目标特征生成初始续写，并随更深特征可用而修正预测，使多次草稿过程与单次目标验证重叠。在 Qwen3-4B 和 Qwen3-8B 的七个基准上，贪心解码平均加速最高 5.56 倍，随机采样最高 4.14 倍；块大小 32 时在全部 28 个设置上均优于 DFlash。

#### 16. [CacheUp: Incremental Cache Transfer When Hybrid Language Models Take Turns](https://arxiv.org/abs/2612.48623) （CacheUp：混合语言模型轮流对话时的增量缓存迁移）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.2
- **内容介绍**: 针对混合语言模型在对话轮流切换时需重处理遗漏轮次导致首 token 延迟的问题，CacheUp 允许返回模型从伙伴模型的激活增量更新缓存，无需对遗漏轮次做完整前向。在 Gated DeltaNet 层，返回模型通过翻译输入运行自身递归来推进状态；在全注意力层，作者发现常用线性映射会缩小 key 范数并使注意力偏离迁移 token，CacheUp 按头恢复 key 范数并在长重复段内锐化注意力。在三个 Qwen3.5 模型对和三个任务组上，CacheUp 平均仅落后增量预填充 1.44 分，优于所有缓存迁移基线。当较大模型接管较小模型时，在 32K 历史、4K 或 16K 遗漏 token 下，首 token 时间相比增量预填充加速 5.13 至 11.80 倍。

#### 17. [Moodist: GPU Collectives as CPU-Driven Compiled Plans](https://arxiv.org/abs/2612.45769) （Moodist：以 CPU 驱动编译计划实现的 GPU 集合通信库）
- **来源**: arXiv | **方向**: MoE 与分布式并行通信 | **评分**: 7.2
- **内容介绍**: 大规模预训练与强化学习中通信仍是显著开销，现有集合通信库仅实现固定操作集。Moodist 是面向 NVIDIA GPU 的集合通信库，采用零拷贝 CPU 驱动编排、轨道对齐的分层集合通信、带即时内核生成的编译计划，以及可通过高效协程规划执行通信的轻量运行时。在 GB300 上，Moodist 相对 NCCL 各配置最快模式取得 1.44-1.98 倍几何平均加速，最高 4.98 倍，并以 0.5 秒传输 671B 参数模型，比 PyTorch DTensor 快 32 倍。项目已开源。

#### 18. [WaveFit: Wave-Aware Split Selection for INT4 KV-Cache Decode Attention](https://arxiv.org/abs/2612.48034) （WaveFit：面向 INT4 KV 缓存解码注意力的波感知分块选择）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.13
- **内容介绍**: WaveFit 针对 INT4 KV 缓存解码注意力在混合长度大批量场景下的 GPU 负载不均问题，提出波感知分块选择策略。它使用更小的线程块使 H200 上可并发执行的块数翻倍，并为长序列分配更多块，同时预测额外执行波次与归约开销是否值得。在 94 个混合长度大批量上，相比 FOSCAR 实现中位 2.87 倍内核加速，有效 KV 带宽从 1.56 提升至 3.89 TB/s；在 vLLM 中，当长上下文填满 KV 缓存时吞吐提升 1.65-1.85 倍。

#### 19. [FLASHLight: Preserving Accepted Prefixes in Low-Bit Speculative Decoding](https://arxiv.org/abs/2612.46042) （FLASHLight：在低比特投机解码中保留已接受前缀）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.13
- **内容介绍**: 目标模型量化加速投机验证后，草稿执行成本愈发关键。W4A4 草稿虽降低成本，但验证器一致性下降。FLASHLight 发现量化导致的后缀衰减现象，将 W4A4 草稿量化重新定义为为部署验证器选择低比特表示，而非仅重构高精度草稿。在冻结目标与草稿权重下，校准量化敏感接口，再以验证器引导与前缀耦合重叠目标选择独立草稿基。在 DFlash 与 DSpark 六个数据集上，达到 16-bit 草稿接受长度的 99.0-100.2%，平均接受长度较 Aligned PTQ 提升 16.1-23.8%；RTX 4090 上 batch=1 端到端吞吐提升 36.2-36.7%。

#### 20. [Three Bits Are Enough: Training-Free Transform Coding of the Key-Value Cache](https://arxiv.org/abs/2612.49014) （三比特足矣：KV Cache 的免训练变换编码）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 7.13
- **内容介绍**: 针对 KV Cache 主导长上下文推理内存的问题，FaP 提出免训练变换编码器。考虑到 attention sink、分隔符与普通内容 token 统计特性差异大，单一基难以适配，FaP 为每层学习多个主成分基，并为每个 token 选择重构误差最小的基；Key 在兼容 RoPE 的坐标下编码，并按 query 对各方向的利用度加权；随后用 Lagrangian 规则在比特预算内为每个系数分配 0~8 bit，且所有元数据均计入预算。在相同 prefill、校准数据与比特记账下与五种已发表方法对比，3 bit 时 FaP 保持 73-83% 的 LongBench 答案与未压缩模型一致（最强基线 AATC 为 58-76%），在 2.7 bit 与 chunked prefill 下同样领先，并在 20 组对比中全胜。

#### 21. [[Dao-AILab/flash-attention Release] fa4-v4.0.0.beta46](https://github.com/Dao-AILab/flash-attention/releases/tag/fa4-v4.0.0.beta46) （FlashAttention fa4-v4.0.0.beta46 版本发布）
- **来源**: GitHub flash-attention | **方向**: 高性能算子与图编译 | **评分**: 7.07
- **内容介绍**: FlashAttention 发布 fa4-v4.0.0.beta46，主要变更包括：CuTe SM90 本地前向跳过冗余 V 描述符更新；SM120 新增 head_dim=512 前向及 (128,512) GQA MLA 解码支持（覆盖 SM120/SM121）；CuTe 启用 QuACK 的 mixed const_expr if 重写；自动 SplitKV 部分输出暂存上限设为 2 GiB。这些改动面向新一代 GPU 的 MLA 解码与显存安全，对长上下文与 DeepSeek 类模型推理有直接算子收益。

#### 22. [Closed-Loop Routing and Reuse-Value KV Cache Management for Disaggregated Agentic LLM Serving](https://arxiv.org/abs/2612.48021) （面向分离式 Agentic LLM 服务的闭环路由与复用价值 KV 缓存管理）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 7.05
- **内容介绍**: 针对多轮 Agentic 工作负载中长前缀可复用但工具执行延迟重尾的特点，该工作联合优化 PD 分离集群中的预填充路由与分层 KV 保留策略。两者共享一个考虑排队积压、等待负载重叠、多通道链路竞争、重算回退和在线分位数校准的结构化 TTFT 成本模型。结合单权威软持有驻留、风险条件期望节省每 token 保留策略，以及截止时间约束最小工作路由和 Erlang-C 拥塞定价路由，在 3 和 8 实例预填充池的离散事件仿真中，相比最轻负载共享池策略将可持续吞吐提升 1.33-1.82 倍。

#### 23. [RelaySpec: Adapting Frozen Speculative Drafters With Linear Maps](https://arxiv.org/abs/2612.46444) （RelaySpec：用线性映射适配冻结的投机草稿模型）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.05
- **内容介绍**: 高性能草稿模型常依赖目标模型中间特征，导致目标更换或 LoRA 微调后草稿模型难以复用。RelaySpec 保持草稿 Transformer 冻结，仅学习新目标特征到草稿输入的线性变换。Qwen3-4B 草稿迁移至 Qwen3-8B 时达到原生草稿吞吐的 94–100%，反向迁移 88–97%；混合数据单次拟合在 Spec-Bench 上达 99.4%；跨家族适配 Llama3.1-8B 比自回归快 1.83 倍；在 5 个 LoRA 微调目标上平均加速未适配 DFlash 草稿 1.40 倍，最高 2.42 倍。vLLM 服务中单个冻结草稿同时服务 Qwen3-4B、其 LoRA 微调版与 Qwen3-8B，吞吐达基线的 2.91–3.83 倍。

#### 24. [LegatoServe: Goodput-Optimized Serving for Real-Time Streaming Text-to-Speech](https://arxiv.org/abs/2612.46294) （LegatoServe：面向实时流式文本转语音的 goodput 优化服务系统）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 7.05
- **内容介绍**: 流式 TTS 服务需平衡首音频延迟（TTFA）与播放连续性 SLO 及每 GPU goodput。LegatoServe 将首音频生成与大 batch 续解码分离到专用 prefill、初始解码与续解码池，请求在帧边界迁移并由缓冲音频掩盖切换，使续解码 GPU 可形成大 batch 而不延迟 TTFA。系统结合 profile 驱动的容量规划、时长感知续解码路由、突发下的播放松弛调度与状态复用音频解码头。在 24 张 H20 上，200ms TTFA 与无卡顿播放 SLO 下，goodput 较优化单体与 AR/vocoder 分离基线最高提升 4.55x 与 2.84x。

#### 25. [PinForge-QuasiQuant: GPU-Native DC-Centered Hadamard Lloyd-Max KV-Cache, Live 4K-16K transformers.Cache, and 36/36-Win Vector Compression](https://arxiv.org/abs/2612.42842) （PinForge-QuasiQuant：GPU 原生 DC 中心化 Hadamard Lloyd-Max KV Cache 编解码与 4K-16K 在线压缩）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 7.05
- **内容介绍**: 针对 KV Cache 主导长上下文解码内存与带宽的问题，作者在 WikiText-2 上发现 Qwen2.5-1.5B/7B 第 0 层 Key 存在极端静态通道偏置（DC 能量占比 99.95%/99.78%，中位数仅约 50%），并证明先减通道均值再做正交旋转可将旋转后 Key 的期望 MSE 降低 (1-f_DC)^-1 倍（第 0 层达 450x-2000x）。PinForge-QuasiQuant 据此组合 prompt 局部 FP16 均值减法（2B/head/ch，为 KIVI 元数据一半）、两轮交错 FWHT、Panter-Dite 高斯 Lloyd-Max 量化与逐 token FP16 MMSE 缩放，并提供单次启动 K-tiled Triton CUDA 与融合 MLX Metal 内核，作为 Transformers Cache 子类即插即用。A100 上 16,384 token×28 层 4-bit 仅 22.90 ms（较 PyTorch CUDA 快 4.48x），KV 从 899.45 MB 降至 233.17 MB（4-bit，3.86x）与 120.96 MB（2-bit，7.44x），保持 86.1% BF16 速度。

#### 26. [When Mismatches Overlap: Concurrent Verification for Speculative Decoding](https://arxiv.org/abs/2612.46503) （当不匹配重叠：投机解码的并发验证）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 7.05
- **内容介绍**: 针对严格验证在首个不匹配处停止并丢弃后续草稿、延迟验证在多个待决不匹配重叠时仅处理最早一个的问题，PEND 为每个待决不匹配维护独立状态并共享后续目标预测，按目标相对支持度自适应证据需求、按目标置信度加权后续观测，待所有待决不匹配解决后才提交草稿段。仅使用当前验证轮的缓存目标输出，在两个模型家族、四个基准上相对 vanilla SD 吞吐提升 46.6-70.3%（平均 57.2%），任务质量保持。

#### 27. [Learning When to Forget at Long Contexts](https://arxiv.org/abs/2612.49109) （长上下文下学习何时遗忘：查询依赖衰减）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 7.05
- **内容介绍**: 针对 ALiBi、FoX 等衰减位置编码在长上下文召回上的不足，以及 NoPE 缺乏近因偏置的问题，论文提出查询依赖衰减（QDecay）。QDecay 是一个控制器，为每个查询动态设置衰减强度：保留衰减以偏好近期 token，或完全移除衰减以恢复 NoPE 的全局可达性。由于注意力已缓存所有历史 token，每个查询可在读取时独立决定衰减。实验表明，QDecay 应用于 ALiBi 时，困惑度在 16 倍训练长度内保持稳定；在 RULER 召回任务上，32K 和 64K 上下文下比所有基线至少高 17 个绝对点；扩展到 128K 后召回率翻倍以上。短上下文下性能与最佳编码持平且优于 RoPE，仅增加不到 0.1% 参数。

#### 28. [Draft Sparse Attention for Parallel Speculative Decoding](https://arxiv.org/abs/2612.46644) （DSparse：面向并行投机解码的草稿稀疏注意力）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.98
- **内容介绍**: 并行投机解码的草稿阶段延迟随上下文长度增长，而滑动窗口注意力（SWA）会丢弃长程信息导致接受长度下降。DSparse 提出目标对齐的稀疏注意力：通过注意力重构策略精确恢复目标模型已计算的注意力权重，无需额外索引器；据此选取 Top-K 最相关上下文作为草稿模型的稀疏 KV，降低 KV 传输开销与草稿延迟；并引入局部增强接管局部依赖建模，使稀疏注意力专注长程检索。在 DFlash 与 DSpark 上，DSparse 的接受长度高于 SWA 与 LongSpark，甚至超过原生全注意力基线。

#### 29. [Elastic Unified-Memory Co-Packing: Bidirectional KV-Sandbox Slab Swapping and Lifecycle-Aware Admission for Local AI Agent Fleets](https://arxiv.org/abs/2612.47674) （弹性统一内存协同打包：面向本地 AI Agent 集群的双向 KV-Sandbox Slab 交换与生命周期感知准入）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.98
- **内容介绍**: 针对 NVIDIA DGX Spark 等统一内存工作站上 LLM 与大量有状态 Agent 沙箱共置时，vLLM 静态主机 KV 池与沙箱内存割裂导致 KV 命中率从 70.1% 跌至 28.7% 的问题，CoPack 提出无需内核补丁或 fork vLLM 的弹性内存与准入层。其核心机制包括：基于 mmap/munmap 的弹性 KV slab 与先缩后扩的 DRAM 双向守恒交换；主动回收退出 Agent 的 KV 块、无锁 slab 压缩与写时驱逐磁盘溢出；分层驱逐策略（Tier-1 low_queue、Tier-2 auto_belady）；以及 OpenAI 兼容代理 copackd 的公平队列与自动节流。在 DGX Spark（GB10，零 swap，vLLM 0.35.0）上覆盖 7B/32B FP8 与多模态 VLM 集群，16 组弹性配置下保持 0 守恒违规、0 OOM。

#### 30. [BrowSA: Semantic Aware Sparse Attention for Web Agents with KV cache packing](https://arxiv.org/abs/2612.47797) （BrowSA：面向 Web Agent 的语义感知稀疏注意力与 KV Cache 打包）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.98
- **内容介绍**: 针对 Web Agent 每步重复读取数万 token 序列化 DOM 的推理瓶颈，BrowSA 利用 HTML 等结构化格式的语义边界进行两阶段优化：先按语义块选择并校准不等长块的评分，再将选中的块打包到物理 KV 页，使评分器选择的单元与内核实际取用的单元一致。在 WebVoyager、GAIA 和 Online-Mind2Web 上，解码注意力延迟最高降低 68%，任务成功率持平或超过稠密注意力。

#### 31. [CD-Spec: Lossless Cross-Block Self-Speculative Decoding for Continuous Diffusion Language Models](https://arxiv.org/abs/2612.49068) （CD-Spec：连续扩散语言模型的无损跨块自投机解码）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.98
- **内容介绍**: CD-Spec 针对连续扩散语言模型（CDLM）块式生成中需等待当前块完成全部 T 步细化才能开始下一块的延迟瓶颈，提出免训练、算法无损的跨块自投机轨迹流水线。它利用块内中间预测作为临时前缀，在一次打包前向中同时推进当前块和后续多个块；当临时预测变化时，通过热切换重定向下游块，并用有界 Vault 缓存分离轨迹以备恢复。边际成本门控根据 GPU 步延迟限制投机深度以避免计算饱和。在四个模型的六种配置上验证了加速效果。该工作为扩散语言模型推理加速提供了新思路。

#### 32. [EchoCUA: Accelerating Computer-Use Agents with Lossless Speculation on Tokens and Screenshots](https://arxiv.org/abs/2612.47105) （EchoCUA：通过 token 与截图的损失less 投机加速计算机使用智能体）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.98
- **内容介绍**: 针对计算机使用智能体在解码时输出重复、动作后固定等待界面更新导致 GPU 利用率低的问题，EchoCUA 提出无损加速系统。解码阶段，它将从历史响应检索的候选续写与轻量草稿模型的候选合并为投机树，单次前向验证。动作后，它采用自适应视觉稳定机制及时释放截图，同时并发预填充共享上下文并对候选截图启动投机推理。在 OSWorld 和 MobileWorld 上，EchoCUA 实现 1.55 至 3.09 倍解码加速，端到端任务时间相比自回归基线减少 39.7% 至 53.8%，同时保持任务成功率。该系统将投机解码与多模态环境等待时间利用相结合，具有明确的工程落地价值。

#### 33. [SPINE: A 3D-Stacked, Private Near-Memory Architecture for On-Robot Multi-Rate VLA Inference](https://arxiv.org/abs/2612.48608) （SPINE：面向机器人多速率 VLA 推理的 3D 堆叠私有近存架构）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.98
- **内容介绍**: 双系统 VLA 策略中慢速 VLM（System 2）与快速动作生成器（System 1）并行运行于单 GPU 时，共享 DRAM 带宽争用严重导致 S1 超时，且每次 S1 调用需重复流式读取全部权重并重算视觉上下文。SPINE 提出按速率类别划分内存的 3D 堆叠私有近存架构：S2 保留在 GPU 及其 DRAM，S1 权重与 S2 交接的上下文隔离在混合键合 3D 堆叠 DRAM 中并配专用高带宽；逻辑裸片上集成权重流式矩阵瓦片与向量单元的数据流引擎，本地执行完整 S1 调用并采用截止时间驱动的多头调度；同时协同设计低秩视觉刷新算法，在同一引擎上从新相机帧更新交接上下文，消除重复 S2 计算。

#### 34. [CASS: Critical-Path-Aware Scheduling for Self-Speculative Decoding in Looped Language Models](https://arxiv.org/abs/2612.46493) （CASS：循环语言模型自投机解码的关键路径感知调度）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.9
- **内容介绍**: 循环语言模型通过复用共享 Transformer 块扩展有效深度，但逐 token 串行递归严重制约自回归解码。自投机解码跨位置与深度流水候选 token，但盲目扩大执行批次会浪费算力于被拒分支并抬高单步延迟。CASS 提出在线框架：跨调用通过可逆子树暂停保留缓存隐藏与 KV 状态，将后缀检索推迟到下一可执行主链；调用内将候选与其因果前置祖先打包，最大化一步关键路径代理收益与边际 GPU 延迟之比，在因果闭包下该收益化简为节点可加终止概率质量，从而按剖析的 Pre/Core/Coda CUDA Graph 成本快速联合选批。在两类循环模型五个检查点上，RTX 4090 上相对全深度自回归加速 2.64–6.48 倍，在全部十个评测面板上领先最快竞品 4.8%–18.1%。

#### 35. [Cast: Locality-Aware Co-location for Efficient Multi-Agent LLM Serving](https://arxiv.org/abs/2612.46239) （Cast：面向高效多智能体 LLM 服务的局部性感知共置）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.9
- **内容介绍**: 多智能体系统反复调用可识别智能体并伴随增长上下文，带来前缀 KV 复用机会。Cast 通过成本模型联合预测前缀保留、未命中 prefill 需求与共享步时间，决定哪些智能体共置到同一服务实例；在 MoE 模型上，分组同时决定专家权重共享。运行时随负载变化自适应调整放置并保留可复用 KV。在四个多智能体工作流上，Cast 较 Agentix 将平均调用延迟降低最高 44%，平均任务完成时间降低最高 42%。

#### 36. [Train Short, Draft Long: Extending the Prediction Horizon of Block Diffusion Drafters](https://arxiv.org/abs/2612.47706) （短训练，长草稿：扩展块扩散草稿模型的预测视野）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.9
- **内容介绍**: 针对并行块扩散草稿模型在投机解码中受训练块大小限制的问题，论文发现其能正确预测超出训练块大小的 token，并提出免训练的块大小外推方法 DStretch。该方法设计特殊注意力掩码，对新增查询隐藏扩展部分，并让原生查询及后续位置不可见新增查询。在 SPEED-Bench 上，将 DSpark 和 DFlash 草稿从 7 token 扩展到 14 token，DStretch 相比朴素双向扩展将平均接受长度提升 9.59% 至 15.95%，且几乎所有起始位置的原生前缀接受长度不变。对于 Qwen3-4B，五 token DSpark 草稿加两个 DStretch 位置达到七 token 草稿平均接受长度的 99.23%，而每训练步矩阵 FLOPs 估计减少 20%。

#### 37. [Full-Duplex Tool Calling with MiniCPM-o 5.5 on vLLM-Omni Dec 29, 2026 · 12 min read Follow a tool call across three input units in MiniCPM-o 5.5, from partial arguments to client execution and a spoken reply in one vLLM-Omni Realtime session.](https://blog.vllm.ai/blog/2026-12-29-minicpm-o-5-5) （MiniCPM-o 5.5 在 vLLM-Omni 上的全双工工具调用）
- **来源**: vLLM Official Blog | **方向**: 推理系统综合架构 | **评分**: 6.87
- **内容介绍**: vLLM 官方博客演示了 MiniCPM-o 5.5 在 vLLM-Omni 实时会话中实现全双工工具调用的完整流程：工具调用跨越三个输入单元，从部分参数生成到客户端执行再到语音回复，全部在一个会话内完成。该实践展示了多模态实时推理引擎对复杂交互式工作流的支持能力。

#### 38. [ResAR: Efficient Residual-Centric Inference for Spacetime Autoregressive Video Generation](https://arxiv.org/abs/2612.48955) （ResAR：面向时空自回归视频生成的高效残差中心推理）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.83
- **内容介绍**: 针对时空自回归视频生成中注意力集中在高分辨率后期阶段以及历史 KV 缓存持续增长的双重瓶颈，ResAR 提出以残差为中心的推理框架。其核心观察是：当被省略的注意力由廉价池化校正替代后，关键量不再是原始注意力重要性或独立张量重建误差，而是近似注意力算子未解释的输出残差。基于此，ResAR 实例化了输出敏感路由（OSR）和残差交互量化（RIQ），在 InfinityStar 上实现最高 1.86 倍加速。

#### 39. [Tandem: A Unified-Memory Dual-Engine Inference System for MiniMax-H3-Image on AMD Ryzen AI MAX+ 395](https://arxiv.org/abs/2612.46549) （Tandem：AMD Ryzen AI MAX+ 395 上统一内存双引擎图像推理系统）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.83
- **内容介绍**: Tandem 为 AMD Ryzen AI MAX+ 395（40-CU RDNA 3.5 iGPU + 32-AIE XDNA 2 NPU + 128GB 统一内存）从零构建 MiniMax-H3-Image 扩散 Transformer 推理系统。采用 W8A8 ConvRot 量化（256 路 Hadamard 旋转 + 逐通道缩放），注意力/逐元素/VAE 保持 bf16，DiT+文本编码器占 48.1GB。协同设计包括：256 字节对齐 safetensors 打包与 mmap/hipHostRegister 映射、iGPU 上 int8 GEMM 与原始 WMMA bf16 注意力、NPU 上常驻 B/流式 B 的 int8 GEMM 输出 int32 累加器、N 切分双引擎调度与共享 XRT userptr 输出缓冲，使双引擎与纯 iGPU 输出逐位一致。2048² 下冷启动墙钟从 135.53s 降至 30.28s（4.48 倍），去噪 1.34 倍，VAE 2.29 倍；1024² 冷启动 12.46 倍。

#### 40. [CapsuleGQA: Group-Adaptive Attention Decoding on Multi-HBM Arm SME Servers](https://arxiv.org/abs/2612.46264) （CapsuleGQA：面向多 HBM Arm SME 服务器的组自适应注意力解码）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 6.83
- **内容介绍**: 针对 Arm SME 多 HBM 域服务器上的 GQA 解码，CapsuleGQA 提出组自适应核内计算与多域分层调度协同设计。它将连续 K/V 打包为匹配外积计算的 KV 胶囊，根据查询组宽度自适应调整 tile 布局与在线 softmax，减少冗余外积与转置；在胶囊粒度上，分层调度器协调域间数据放置与域内任务分配，保持本地 HBM 访问与多核负载均衡。在 592 核、16 HBM 域的 Arm SME 服务器上取得显著加速。

#### 41. [SLA-IF: Low-Precision Sparse-Linear Attention for Video Generation](https://arxiv.org/abs/2612.48284) （SLA-IF：面向视频生成的低精度稀疏线性注意力）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 6.83
- **内容介绍**: 低精度视频生成中，稀疏注意力输入准备与中间结果重排常抵消矩阵乘加速收益。SLA-IF 面向支持原生 MXFP8 的现代 GPU，联合优化稀疏线性注意力与周边线性层以减少数据移动。稀疏核将两个 64 行查询切片分配给同一线程块，在 128 个查询间共享选中的 K/V 与量化元数据，同时保持独立行状态；打包 FP8 概率并跳过冗余重缩放，使稀疏核延迟降低 19.34% 且输出逐位一致。在 Wan2.1-T2V-14B 单卡上，三步采样生成 81 帧 720P 视频仅需 7.78s，较 TurboDiffusion INT8 基线加速 2.79x。

#### 42. [PA-Tree: Sparse CDF Distillation for Sampling-Aware Speculative Decoding](https://arxiv.org/abs/2612.47627) （PA-Tree：面向采样感知投机解码的稀疏 CDF 蒸馏）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.83
- **内容介绍**: 逆变换采样中 token 概率只决定采样区间宽度而不决定位置，因此仅估计概率的 drafter 可能偏向错误分支。PA-Tree 通过稀疏候选集蒸馏目标模型的累积分布函数：按 token ID 顺序将词表划分为 16 个候选 token 与 17 个间隙，同时拟合概率质量与累积和；推理时依据目标模型随机采样落点相对预测区间的位置为分支打分，并用动态规划分配验证节点。在 Qwen3.8-27B、9 个数据集 3030 条请求、7 个草稿节点预算下，相比 DSpine 与 DFlash2 原生链，每轮提交 token 数提升 14.50% 与 16.15%，验证轮次减少 12.66% 与 13.91%，单副本吞吐提升 9.48% 与 8.53%。

#### 43. [Toward Reliable RAN and Unthrottled LLM Serving for AI-and-RAN](https://arxiv.org/abs/2612.47705) （Glare：面向 AI-and-RAN 共置场景的可靠 RAN 与无节流 LLM 服务框架）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.83
- **内容介绍**: 针对 AI-and-RAN 中 GPU 同时承载 RAN PHY 与 LLM 推理时，现有 SM 配额切换开销达毫秒至秒级、且保护性节流导致 PHY 错过 1ms 时隙 5.4-37.9%、LLM 仅达理想吞吐 0-68% 的问题，Glare 将 GPU 内存与预创建的 SM 上下文解耦，并把 LLM 执行重塑为子时隙单元，使配额切换在下一时隙前完成且无需重载；同时利用合适 SM 配额吸收 LLM 对 PHY 的减速，消除空闲 SM 与 LLM 暂停。

#### 44. [When Faster Tokens Slow Down Reasoning: Exact-Decode Early Stopping Beyond Per-Token Approximation](https://arxiv.org/abs/2612.46492) （当更快的 token 拖慢推理：超越逐 token 近似的精确解码早停）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.83
- **内容介绍**: 论文指出稀疏注意力、量化等逐 token 近似推理虽加速单步解码，却常使推理模型生成更长推理链，导致额外步骤几何级累积，抵消单 token 加速甚至使总推理更慢、精度下降。作者证明了一个精确公式，将步级误差与链长及准确率关联，并在真实 GPU 上验证了更长轨迹、更多截断以及每正确回答时间停滞或变慢的现象。为此提出 ContraStop，保持中间推理精确，仅决定何时停止，并将释放的 KV 内存再投资于更大批次。ContraStop 通过测试停止决策在替换竞争答案后是否仍成立，并在在线停止点上校准。在五个基准和四个模型上，它大幅减少 token 与截断，同时保持准确率，实现多倍加速。

#### 45. [Letting LLMs' Own Predictions Guide Context Compression through Attention Write Projections](https://arxiv.org/abs/2612.48986) （让 LLM 自身预测引导上下文压缩：基于注意力写投影的 WriteAlign）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.76
- **内容介绍**: 现有上下文压缩多依赖注意力权重，但注意力只反映模型关注位置，无法刻画写入残差流的内容与预测的相关性。WriteAlign 提出免训练压缩器：将每个注意力写向量投影到最可能下一 token 对数概率对 LM-head 输入的梯度上，并对各头各层的投影取绝对值求和以避免正负抵消，从而识别真正支撑预测的证据句。评分仅需对上下文窗口做一次 prefill，无需反向传播或解码。在 1500 token 预算下，WriteAlign-4B 在 LongBench 上以两个 reader 排名第一；配合 Qwen2.5-7B-Instruct 在 4K-32K 输入上平均端到端 TTFT 降低 15%，同时得分 37.23 优于全上下文的 36.61。

#### 46. [Block Recurrent Full-Bandwidth Transformer](https://arxiv.org/abs/2612.47666) （块循环全带宽 Transformer）
- **来源**: arXiv | **方向**: 投机采样与解码加速 | **评分**: 6.76
- **内容介绍**: 全带宽 Transformer（FBT）将每个位置的最终隐藏状态反馈到下一位置，以几乎零成本提升生成质量，但该循环使 token 评分串行化，导致投机解码无法在一次前向中并行验证草稿。Block FBT 将序列划分为小块，每个位置通过注意力读取其块之前的所有潜在状态，保留跨块潜在循环但移除块内循环，从而一次前向精确验证一块草稿。模型在随机块上训练，推理时根据接受的草稿动态划分序列。在 196M 和 897M 参数上预训练并微调，串行解码下 Block FBT 几乎匹配标准 FBT 准确率；投机解码下 897M 模型获得约 1.6-2.9 倍加速，2 和 4 草稿时准确率分别损失 0.6 和 1.9 点。

#### 47. [GenNova: Compute--State Disaggregation for Efficient LLM Serving](https://arxiv.org/abs/2612.47964) （GenNova：面向高效 LLM 服务的计算-状态解耦架构）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.68
- **内容介绍**: 针对多轮对话服务中会话历史需常驻设备内存、挤占活跃批次空间的问题，GenNova 提出计算-状态解耦（CS disaggregation）架构，将计算调度与状态维护独立管理：每个批次等待自身状态就绪，状态副本在访问完成前保持分配。在昇腾平台上通过捕获图、原生传输与共享状态寻址实现。同运行时配对测试中，64 会话吞吐提升 1.33 倍、96 会话提升 1.18 倍（但 64 会话首 token 等待变长）；27 次外部计时运行中，GenNova 与 vLLM、SGLang 分别有 9、9、6 次同时满足完成与延迟目标，且在 4 个模型中的 3 个上于全部 6 种并发设置下吞吐领先。

#### 48. [Token Arbitrage: Asymmetric Test-Time Scaling for an Efficient Agentic Serving System](https://arxiv.org/abs/2612.48596) （Token 套利：面向高效智能体服务系统的非对称测试时扩展）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.68
- **内容介绍**: 针对智能体多轮任务中前沿模型成本高、小模型能力弱的问题，TokenArb 提出非对称测试时扩展：每轮由前沿模型开头并在不确定时继续生成，随后小模型并行生成多个候选，首个有效者直接提交而无需裁判。作为部署叠加层可运行于任意前沿-小模型对。在两个开源前沿模型、两个小模型和两个智能体基准上，每任务成本比单用前沿模型低 34-65%，解决任务数为 85.1-99.5%，每美元解决任务数提升 1.4-2.9 倍。

#### 49. [Toward Panel-Scale AI Systems](https://arxiv.org/abs/2612.48458) （迈向面板级 AI 系统）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.68
- **内容介绍**: 论文提出面板级计算作为 AI 训练与推理系统的新架构范式，通过将异构组件集成在大面板上实现向内扩展，而非传统数据中心向外扩展。利用芯粒封装和长距离高带宽互连，作者建模了一个将 256 加速器多机架集群折叠为单面板的系统，可容纳 3.2 万亿参数大模型。与参考多机架系统相比，该面板在相同峰值算力下提供 1.56 倍内存容量和 16.0 倍二分带宽，功耗降低 44.2%。该工作展示了结合分布式系统规模与单机集成度的潜力，但属于架构建模与愿景，尚未给出实际推理负载的端到端性能数据。

#### 50. [Characterizing and Predicting Stage Contention in Heterogeneous Vision-Language-Action Serving](https://arxiv.org/abs/2612.47940) （异构视觉-语言-动作服务中的阶段争用刻画与预测）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.61
- **内容介绍**: 机器人工厂将异构 VLA 推理卸载到共享多 GPU 服务器并受严格延迟 SLO 约束，逐阶段串行执行会浪费 SM 且阻塞紧急请求，而重叠异构阶段又引入组合爆炸的非对称干扰。作者刻画发现，在 CUDA stream 优先级下并发执行时，干扰可分解为各阶段自身属性。据此提出 ROCADE：对每个阶段用小型参考池校准，预测未见重叠组合的减速比，进而指导跨 GPU 分发与优先级感知的阶段调度。在两代数据中心 GPU 与异构多模型集群上，ROCADE 在满足各变体延迟 SLO 的前提下最多可服务 2.62 倍于最强基线的机器人数量。

#### 51. [[flashinfer-ai/flashinfer Release] Release v0.7.8.post1](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8.post1) （FlashInfer v0.7.8.post1 发布：修复 FP8 TP 同步的 cuBLASLt 配置标识）
- **来源**: GitHub flashinfer | **方向**: 高性能算子与图编译 | **评分**: 6.55
- **内容介绍**: FlashInfer 发布 v0.7.8.post1 补丁版本，主要修复了自动调优器在 FP8 张量并行同步场景下使用规范 cuBLASLt 配置标识的问题。该修复确保了 FP8 算子在 TP 通信同步时的配置一致性，避免因配置标识不匹配导致的性能退化或正确性风险，是推理算子库的常规维护更新。

#### 52. [TetraBack: Identifying and Correcting Optimization Bias in Microscaled 4-bit Training](https://arxiv.org/abs/2612.45839) （TetraBack：识别并修正微缩放 4-bit 训练中的优化偏差）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.53
- **内容介绍**: 微缩放 4-bit 权重与激活量化（W4A4）可加速 LLM 推理，但精度下降严重。TetraBack 指出该差距部分源于反向近似的优化偏差而非低比特表示本身：标准 STE 忽略每组缩放因子的梯度贡献，使到达前置 RMSNorm 的梯度有偏，导致激活幅值与 Pre-FFN RMSNorm 权重在 MXFP4 QAT 中持续增长。TetraBack 在不改动前向计算的前提下恢复缺失的梯度贡献，抑制异常增长，在 3B–94B MoE 模型上一致提升性能，将激活量化导致的损失差距最多缩小 41%。

#### 53. [BaseQuant: High-Fidelity Quantisation for Local LLM Inference](https://arxiv.org/abs/2612.45785) （BaseQuant：面向本地 LLM 推理的高保真量化）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 6.53
- **内容介绍**: BaseQuant 针对本地推理中量化模型与全精度模型的偏差（在 agentic 多步场景会累积），为每个张量分配最优格式，结合 K-quants 与 i-quants，用重要性矩阵与 GPTQ 校准舍入，并从部署分布采样校准数据。已发布七个稠密与 MoE 模型的量化版本（.base 与 GGUF）。在推荐 Medium 尺寸下，KL 散度较参考量化显著降低：Gemma 4 E4B-it 降低 81%，Bienenelfe-Mini 降低 69%，Qwen4-35B-A3B 与 Qwen3.8-27B 降低 15%。

#### 54. [ARISE: AI-RAN Infrastructure Sharing and Elastic Orchestration](https://arxiv.org/abs/2612.47152) （ARISE：AI-RAN 基础设施共享与弹性编排）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.53
- **内容介绍**: AI-RAN 愿景下 GPU 需同时承载 RAN 与 AI 负载，但无约束共享会危及 RAN 可靠性，严格分区又浪费资源。ARISE 提出覆盖资源管理三层的全栈框架：编排层支持 RAN 与 AI 负载端到端生命周期；基础设施共享层实现动态、细粒度、隔离感知的负载复用，并提出面向 AI-RAN 的新型共享机制；资源分配层给出快速近优的能效放置算法。作者在集成商用 RU 与手机的私有 5G 测试床多节点 GPU 集群上完成原型验证，并辅以大规模仿真。结果显示，其共享机制使共置 LLM 获得 6.3 倍 KV Cache 容量，可支撑 64 个并发推理用户（基线 MIG 共享在 16 用户后饱和），上下文窗口扩大 4 倍且不破坏 RAN 可靠性。

#### 55. [ReTempo: Deadline-Aware RAG Serving with Shared Retrieval over Evolving Knowledge Bases](https://arxiv.org/abs/2612.47942) （ReTempo：面向演化知识库的共享检索与截止时间感知 RAG 服务）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 6.53
- **内容介绍**: 针对 RAG 知识库频繁更新与并发检索竞争有限推理资源的问题，ReTempo 按索引分区在 CPU 与 DPU 间划分扫描以避免冗余读取；调度更新时预测文档发布时间对依赖请求完成时间的影响；生成准入采用滚动时域优化考虑请求间干扰，并用上界剪枝降低决策开销。在千万级向量索引、物理硬件检索与模型计算 trace 回放下，端到端相对 LangChain 最高加速 16.66 倍、相对 RoutIR 17.62 倍；即使 LangChain 具备同等异构共享检索能力，平均仍加速 1.76 倍，准时回答率从 39.9% 提升至 56.1%。

#### 56. [vCRIS: Cross-Layer Residual Signals for Runtime Safety Control in Large Language Models](https://arxiv.org/abs/2612.48215) （vCRIS：基于跨层残差信号的 LLM 运行时安全控制）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.53
- **内容介绍**: 现有 LLM 运行时防御多在执行前检查输入或解码后检查输出，忽视了 prefill 到 decode 边界。vCRIS 利用目标模型在该边界已有的状态，从跨层表示变化中提取轻量风险信号，映射为 ALLOW、ESCALATE、BLOCK 三种动作，实现低风险请求直接解码、不确定请求外部裁决、高风险请求生成前阻断。在四个模型家族六个目标模型上，跨层表示在开发阶段区分度强，但冻结评估显示迁移性依赖架构且未一致优于单层基线。冻结的 Qwen2.5-7B 配置在新确认集上 AUROC 0.9251、XSTest 上 0.9139；独立 400 请求端到端测试中三路路由将不安全合规降至 2.0%，选择性两路路由将护栏调用从 100% 降至 72.75% 且未增加良性拒绝；并发 16 下插桩使吞吐下降 3.6%。

#### 57. [SLIM-Q: Empirical Analysis of Tied-Embedding Compression, Vocabulary Pruning, and Asymmetric Quantization for Edge SLMs](https://arxiv.org/abs/2612.46551) （SLIM-Q：面向端侧小模型的绑定嵌入压缩、词表剪枝与非对称量化实证分析）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 6.46
- **内容介绍**: 针对 0.8B-8B-A1B 小模型在移动端受 LPDDR5 带宽、内存与 CPU/GPU 内核覆盖不均制约的问题，SLIM-Q 审计 llama.cpp（b12774）发现 ARM64 在线 CPU_REPACK 仅加速 Q4_0/Q4_K，而 Q2_K/TQ2_0 缺少 repack 内核造成 decode 与 prefill 性能分裂；同时极端三值/1-bit 格式在 0.8B-2B 稠密模型与窄专家 MoE 上失效。SLIM-Q 组合绑定嵌入压缩（Q6_K→Q4_K）、脚本域零反量化 BPE 闭包剪枝与角色非对称量化（全注意力、边界与 ffn_down 保留 Q4，内部 DeltaNet 或 MoE gate/up 降至 Q2_K）。在 200 例测试集上，SLIM-Q-4M 将 Qwen3.5-2B GGUF 体积减少 16.4% 且保持 83.0% 准确率，x86 decode 提升 18.5%；SLIM-Q-24R 体积减少 32.9%、Pixel 7 Pro decode 提升 30.6%，并自研 NEON q2_K_8x8 内核将 prefill 从 59.20 提升至 70.66 t/s。

#### 58. [Dory2.0 4B: A Looped Language Model That Teaches Itself](https://arxiv.org/abs/2612.47240) （Dory2.0 4B：可自教的循环语言模型）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.39
- **内容介绍**: Dory2.0 是 4B 参数循环语言模型，结合 Gated DeltaProduct 与注意力层，共享循环块可执行 1–4 次，单检查点服务多种推理计算预算。循环机制含自适应 delta 更新与循环条件化；深度蒸馏让多循环模型指导少循环自身。13 个基准上循环数从 1 增至 4 使平均分从 43.3 升至 58.6，媲美参数量近 9 倍的模型，输出长度减少 44%。推理侧采用末循环 KV 缓存将注意力 KV 内存保持在一循环规模，自投机解码达标准四循环解码吞吐的 1.78 倍。权重以 BF16、NVFP4、GGUF 发布。

#### 59. [PhysCache: Training-Free Physics-Aware KV Cache Compression for Spatiotemporal Forecasting](https://arxiv.org/abs/2612.48432) （PhysCache：面向时空预测的无训练物理感知 KV Cache 压缩）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 6.24
- **内容介绍**: 针对时空预测 Transformer 在长时自回归推理中 KV Cache 内存与计算开销大的问题，PhysCache 提出一种无需训练、物理感知的 KV Cache 压缩框架。它不依赖纯注意力统计或 token 新近度，而是融合时间变化、空间梯度、控制方程残差和注意力相关性，在有限内存预算下选择性保留物理信息丰富的 token。该方法直接作用于预训练因果时空 Transformer，无需修改模型参数或架构。通过考虑历史表示的动力学重要性，旨在保持预测精度和物理一致性的同时降低内存消耗与注意力计算。该工作为科学计算场景的 KV Cache 管理提供了新思路，但评估范围限于时空预测任务。

#### 60. [FinixDoc 2.0: Reliable Parsing and Evidence-Grounded Understanding of Financial Documents](https://arxiv.org/abs/2612.47992) （FinixDoc 2.0：金融文档的可靠解析与证据 grounded 理解）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 6.09
- **内容介绍**: FinixDoc 2.0 面向金融文档解析与理解，结合 FinixDoc-VL 解析模型与 Agentic FinixDoc 执行框架。FinixDoc-VL 通过后训练强化并针对整页转录中的重复生成问题优化，0.8B 参数模型在 FinixDocBench 上取得 86.57 分，排名第一。推理性能方面，采用投机解码策略实现相比自回归解码 3.54 倍加速。此外，离线案例评估与在线解析器组成递归自改进流水线，以 token 换精度，促进在线与离线阶段协同进化。Agentic FinixDoc 将引用段落和计算数值链接到原文位置，实现证据可追溯。该工作展示了小模型在垂直文档场景的推理加速与系统化部署。

#### 61. [PanPipe: Generalized Sequence Pipeline Parallelism across Attention Mechanisms for Long-Context LLM Training](https://arxiv.org/abs/2612.40826) （PanPipe：跨注意力机制的通用序列流水并行长上下文 LLM 训练）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 5.94
- **内容介绍**: 现有序列流水并行（SPP）多面向稠密注意力，用单一代价函数建模 chunk 并做均衡切分；但稀疏、线性与混合注意力使算子、前反向 pass 与流水阶段的代价高度异构，前反向峰值可能落在不同 chunk，即使代价均衡也会抬高 1F1B 槽时长上界。PanPipe 直接最小化 1F1B 槽时长上界，在统一但异构感知的代价模型（含吞吐校准的 pass 与阶段相关系数）上做预算解耦的双层求解，并用注意力机制无关的 chunk 调度器执行切分。在三种架构、最长 1M token 上，相比 Megatron 最高 1.45x 加速、峰值内存降低 2.15x，并在 Megatron OOM 的 18 种配置下可完成训练；相比均匀切分最高 1.30x 加速。

#### 62. [DiTQ: Timestep-Aware Rotation-Efficient Diffusion Transformers Quantization](https://arxiv.org/abs/2612.46383) （DiTQ：时间步感知的高效旋转扩散 Transformer 量化）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 5.94
- **内容介绍**: 针对扩散 Transformer 的 PTQ 中激活/离群值分布随去噪时间步变化、以及 adaLN 条件输入阻碍离线旋转与权重吸收的问题，DiTQ 提出时间步感知重排分组（TAG）动态分组量化，以及动态尺寸部分旋转（DSPR）对选定离群组做局部旋转。在 ImageNet 256×256、100 步去噪下，DiT-XL/2 的 W4A4 量化 FID 比基线改善 2.42 点，在线旋转计算成本仅为对比方法的 2.39%。

#### 63. [LLaDA3.0-Live: Listening, Speaking, and Delegating in Real-Time Full Duplex](https://arxiv.org/abs/2612.44721) （LLaDA3.0-Live：实时全双工语音交互模型）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 5.94
- **内容介绍**: LLaDA3.0-Live 是开源全双工语音到语音模型，集成流式音频编码器、7.9B MoE 语言主干 Thinker（激活 1.3B）与流式音频解码器 Talker，沿统一因果时间线对齐感知、生成与委派，处理停顿、附和与打断。为降低延迟，Thinker 在共享主干上联合优化自回归与块扩散目标实现自投机解码，Talker 首帧延迟约 10ms 并细粒度控制韵律、情感、方言与副语言特征。在 Artificial Analysis 对话动态基准得分 94.3（600ms 打断、990ms 恢复延迟），Full-Duplex-Bench v3 得分 53，流式语音合成质量超过 GPT-Realtime-2。

#### 64. [[kvcache-ai/Mooncake Release] v0.3.15-pre2](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.15-pre2) （Mooncake v0.3.15-pre2 版本发布）
- **来源**: GitHub Mooncake | **方向**: KV Cache 与长上下文优化 | **评分**: 5.44
- **内容介绍**: Mooncake（kvcache-ai/Mooncake）发布 v0.3.15-pre2 预发布版本。该仓库是面向 LLM 推理的 KV Cache 中心化传输与存储引擎，支撑 PD 分离架构下的 KV 传输与复用。本次发布未附带变更说明，无法从摘要中获取具体功能、性能数据或修复内容，仅可作为版本迭代信号参考。

#### 65. [[kvcache-ai/Mooncake Release] v0.3.15-rc1](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.15-rc1) （Mooncake v0.3.15-rc1 版本发布）
- **来源**: GitHub Mooncake | **方向**: KV Cache 与长上下文优化 | **评分**: 5.44
- **内容介绍**: Mooncake（kvcache-ai/Mooncake）发布 v0.3.15-rc1 候选发布版本。该仓库聚焦 LLM 推理的 KV Cache 传输与存储，服务于 PD 分离与长上下文场景。本次发布同样未提供变更日志或性能说明，无法提取具体技术改进点，仅反映版本进入 RC 阶段。

#### 66. [Demystifying Maximum Attention-Logit Dynamics in Muon Training](https://arxiv.org/abs/2612.46356) （解析 Muon 训练中最大注意力 Logit 的动态行为）
- **来源**: arXiv | **方向**: 低比特量化与精度优化 | **评分**: 5.2
- **内容介绍**: Muon 优化器因效率优势被广泛用于语言模型训练，但其后期注意力 logit 异常增长来源不明。本文系统研究发现，该现象仅在 FlashAttention 配合 BF16 时出现，说明并非优化器固有而是数值误差所致；梯度误差在早期瞬态后持续呈秩一结构，方向稳定、符号一致，因而相干累积而非抵消，形成结构化高 logit 头。作者在带加性秩一梯度误差的检索任务上证明精度导致的 logit 差距早期可忽略、后期占主导，直接关联两阶段 logit 增长；并定位 FlashAttention 中最关键的中间量，通过选择性提高其精度缓解该现象，在训练性能与 logit 幅度间提供新权衡。

#### 67. [MemGist: Towards Autonomous Hybrid Memory for Large Language Models](https://arxiv.org/abs/2612.45943) （MemGist：面向大语言模型的自主混合记忆架构）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 5.05
- **内容介绍**: 针对长期交互与长程 Agent 任务对高效可靠记忆的需求，现有原生记忆架构因潜在压缩导致信息损失、因预定义管理策略缺乏适应性。MemGist 提出混合记忆表示与自主管理：将历史信息编码为选定记忆 token 的上下文化隐藏状态，既作紧凑工作表示又作检索配对逐字文本的原生索引，平衡效率与信息保真；通过专用记忆 token 自主决定保留什么、何时召回潜在记忆、何时检索逐字细节。经三阶段监督微调逐步学习编码利用潜在记忆、自主管理存储召回、按需检索逐字细节，再用强化学习进一步优化。

#### 68. [Neural-to-Symbolic Web Content Extraction at Billion Scale](https://arxiv.org/abs/2612.46084) （十亿级网页内容抽取的神经到符号推理）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 4.98
- **内容介绍**: 针对逐页 LLM 推理在十亿级网页抽取上算力不可承受的问题，NSR 将 LLM 从在线推理引擎转为离线符号程序合成器：先按结构一致性对网页聚类，使同布局页面复用同一解码器；再通过 Agentic Searching 让 LLM 自主生成、评估并精炼候选符号程序，为每个簇合成可解释、确定性的 Symbolic Decoder，在 CPU 上以近乎零成本执行。NSR 在多个基准上达到 SOTA 抽取质量，并为预训练与 Web-QA 产出更高质量语料，已在处理超 500 亿网页的生产搜索引擎中部署，将 GPU 计算量降低数个数量级。

#### 69. [SwizzleFFT: Reusable HLS Memory-Partitioning Library for Butterfly Transforms with Linear Layouts](https://arxiv.org/abs/2612.48024) （SwizzleFFT：面向蝶形变换的可复用 HLS 内存分区库与线性布局）
- **来源**: arXiv | **方向**: 高性能算子与图编译 | **评分**: 4.98
- **内容介绍**: 针对 HLS 中蝶形变换并行阶段因固定 bank 分配导致读写冲突、需定制内存分区与选择逻辑的问题，SwizzleFFT 将线性布局应用于蝶形变换，通过编译期秩检查验证读写模式使用不同 bank，并证明两输入 XOR 最小数量并以成对 XOR 映射达到。在 Alveo U280 上，FFT 吞吐最高提升 7.64 倍、延迟降低 4.06 倍，迭代 FHT 吞吐提升 2.78 倍。

#### 70. [Can LLMs Really Reason on Large Graphs? Capabilities, Bottlenecks, and Limits](https://arxiv.org/abs/2612.48564) （LLM 真的能推理大图吗？能力、瓶颈与极限）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 4.98
- **内容介绍**: 该论文分析 LLM 在大图推理上的能力瓶颈，识别出两个关键限制：注意力中的信息访问与长上下文 KV 读取，以及通过下一 token 生成维护中间状态。作者提出免训练的 Attention-Indexed Reading（AIR）诊断干预，通过注意力定位相关边并在新上下文中重读，将 17 个大图任务准确率从 20.5% 提升至 82.6%，真实网络提升 14.8 至 25.8 个百分点。但移除无关边后，准确率仍随相关子图扩大而下降，表明全局状态维护是更深层瓶颈。该工作虽涉及 KV 读取，但核心是模型能力分析而非推理系统优化。

#### 71. [Agentic IoT Benchmarking Through End-to-End Evaluation of Small-Large Model Collaboration](https://arxiv.org/abs/2612.46468) （面向端到端评估的智能物联网基准测试：小模型与大模型协同）
- **来源**: arXiv | **方向**: 异构硬件与端侧推理 | **评分**: 4.98
- **内容介绍**: 该论文针对物联网设备上常驻小模型与按需云端大模型协同的智能体，提出端到端评估框架。它形式化了一个路由的多层决策过程，并定义了跨设备、网络、边缘和云端的延迟、能耗、通信与成本分解指标。作者构建了包含四个维度和十个指标族的分类法，涵盖有效性、效率、协作与韧性、可信度与统计有效性，并形式化定义了二十余个指标。通过比较十九个基准和框架，发现现有评估广泛覆盖任务成功与工具使用，但对网络条件、断连、协作、隐私与安全评估不足。该工作为端侧智能体系统评估提供了统一视角，但未涉及具体推理引擎优化。

#### 72. [DriftSID-Bench: Measuring Semantic-ID Codebook Drift, Head-vs-Cold Trade-Offs, and Serving Physics in Generative Recommendation](https://arxiv.org/abs/2612.42339) （DriftSID-Bench：生成式推荐中语义 ID 码本漂移、头冷权衡与服务物理的度量基准）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 4.98
- **内容介绍**: 生成式推荐用残差量化得到的紧凑 L-token 语义 ID 替代百万级物品嵌入表，但现有离线评估在划分前用全量多年目录拟合分词器，泄漏未来分布并掩盖码本漂移。DriftSID-Bench 构建严格因果的 12 窗口基准，覆盖 396,166 次时序交互、22,993 用户与 12,259 物品，57.3% 物品在 T4 分词器冻结后到达，产生 83,304 个 Day-0 冷启动事件。评估四种分词器与六种序列推荐器发现：尺度感知正交投影 SRQ-VAE 将层间残差耦合降低 1.9-6.7 倍且 OOD 碰撞率最低；连续稠密检索在零样本冷召回上优于离散 SID 模型 1.9-6.7 倍，而离散前缀解码 SID 在紧凑参数下将头部重复记忆锐化至多 2.1 倍。

#### 73. [Simeron Recall pairs dual-plane retrieval with encrypted and one-bit memory](https://arxiv.org/abs/2612.48768) （Simeron Recall：双平面检索与加密一比特记忆）
- **来源**: arXiv | **方向**: KV Cache 与长上下文优化 | **评分**: 4.76
- **内容介绍**: Simeron Recall 将查询路由与原生重排从载荷存储中分离，结合 Haar 旋转球面码、带密钥的词法 Bloom 过滤器与冻结模型重排，并提供认证压缩库与相位锁定二值权重库两种可互换存储。在线性权重叠加下，Bussgang 符号量化使更宽的二值权重在任意固定字节预算下优于更高精度库。在 SQuAD、Wikipedia、六个 BEIR 基准、长上下文检索与百万事实存储上评估显示：二值库替换为压缩库可在更小文件下保持检索与问答精度，并在四个开源嵌入器上于精度和同 CPU 服务器延迟上均优于加权 SQLite 全文存储且零明文泄漏；提示分桶重排在编译 GPU 上快于 GB 级交叉编码器。

#### 74. [Scaling by Stacking: From Repository History to ML System Design Tasks](https://arxiv.org/abs/2612.47838) （通过堆叠扩展：从仓库历史到 ML 系统设计任务）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 4.61
- **内容介绍**: 针对代码智能体评测局限于局部补丁的问题，FIRE 从仓库历史中重建跨 PR 的连贯特性并组合成特性栈，FAST 将历史实现转化为可执行任务。作者对 vLLM、SGLang、DeepSpeed 应用 FIRE，识别 1943 个特性与 711 个栈候选，构建含 186 个特性任务和 33 个栈任务的 EvoStackBench。六个配置中最高平均特性任务分仅 49.42%，联合实现栈任务时降至 16.34%。

#### 75. [WeaveWAM: Weaving Public Human and Robotic Data into a Causal World Action Model](https://arxiv.org/abs/2612.48085) （WeaveWAM：融合公共人类与机器人数据的因果世界动作模型）
- **来源**: HF Papers ↑8 | **方向**: 推理系统综合架构 | **评分**: 4.08
- **内容介绍**: WeaveWAM 是一个约 31B 参数的因果世界动作模型，仅使用公开的人类、手持和机器人视频进行预训练与中期训练。它采用稀疏视频骨干与紧凑动作专家，通过非对称块因果注意力分离自生成视觉目标与动作条件未来动态，实现稀疏目标复用和无视频闭环更新。数据引擎处理 6 万小时第一人称视频，包含相机跳变过滤、3D 手-相机重建和 VLM 审核的反后见字幕。在 RoboTwin 2.0 上达到 96.37% 的最高总体准确率。该工作属于机器人学习与多模态预训练，与推理基础设施关联较弱。

#### 76. [Compress Any LLM 3x in One Click, Near-Lossless, vLLM Successor](https://github.com/NeuraCryption/SPECTRA_NEURACRYPTION) （一键将任意 LLM 压缩 3 倍：近无损、vLLM 继任者？）
- **来源**: HN 5 pts | **方向**: 低比特量化与精度优化 | **评分**: 3.74
- **内容介绍**: Hacker News 上仅 5 分、0 评论的讨论帖，标题宣称可一键将任意 LLM 压缩 3 倍且近无损，并称其为 vLLM 继任者。但摘要信息极度单薄，未提供任何技术方案、量化方法、精度评测或吞吐数据，无法判断其真实性与工程价值。

#### 77. [Trojan Workers in Decentralized LLM Inference](https://arxiv.org/abs/2612.47153) （去中心化 LLM 推理中的木马工作节点）
- **来源**: arXiv | **方向**: 推理系统综合架构 | **评分**: 3.5
- **内容介绍**: 该论文研究去中心化 LLM 推理中，恶意节点作为木马工作节点托管单个中间层，通过仅凭单层隐藏状态估计下一 token 并沿正常激活方向微调激活，以逃避统计异常检测并破坏生成代码。在 Ministral-3-8B 和 Qwen3-4B 上模拟层分片推理，木马策略将逐 token 检测 AUROC 从接近完美降至接近随机，并改变约一半至三分之二受影响任务的生成代码。该工作属于推理安全与对抗攻击，而非推理性能优化。

#### 78. [AIGENT: AI Governance Enforcement via Non-Invasive Classification of Machine Learning Workloads](https://arxiv.org/abs/2612.48724) （AIGENT：通过非侵入式机器学习工作负载分类实现 AI 治理执行）
- **来源**: arXiv | **方向**: 推理引擎与集群调度 | **评分**: 3.5
- **内容介绍**: AIGENT 是一个非侵入式、运营商侧框架，仅利用虚拟化边界外收集的主机级遥测数据，推断 ML 工作负载的阶段、类型、任务、模型及组合类别。它结合 Extra Trees 特征选择与高斯过程、LSTM、Transformer 和 Conformer 时序建模。Conformer 分类器在粗粒度类型分类（LLM vs 非 LLM）上达到 99.84% 准确率和 99.83% 加权 F1，细粒度模型-任务分类准确率 97.62%，推理延迟约 1.5 毫秒。分类感知调度相比随机放置基线减少 3.59% 的总执行时间。该工作侧重治理与合规，而非推理性能优化。

#### 79. [Modular: Modular Community Grant Program: Floki, an HTTP Client in Mojo](https://www.modular.com/blog/modular-community-grant-program-floki-an-http-client-in-mojo) （Modular 社区资助计划：Floki，一个用 Mojo 编写的 HTTP 客户端）
- **来源**: Modular Blog (MAX / Mojo) | **方向**: 异构硬件与端侧推理 | **评分**: 3.17
- **内容介绍**: 这是 Modular 社区资助计划的一篇博客，介绍用 Mojo 语言实现的 HTTP 客户端 Floki。内容仅提及项目名称，未提供技术细节、性能数据或系统设计。与推理基础设施无直接关联。
