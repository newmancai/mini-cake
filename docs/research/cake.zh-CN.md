# CAKE 的编译器与智能体协同设计

**独立文献综述与公开代码核查** · GPU 内核生成、验证及库级分派

## 摘要

CAKE 把硬件调度作为智能体与编译器交换信息的对象。智能体决定并行分工与执行顺序，编译器据此检查约束、估计代价并生成代码。本文以 [Ye 等的论文](https://arxiv.org/html/2608.12629v1)、作者说明和公开合并记录为依据，考察三个问题。系统如何把失败转化为可复用的分析能力？单一形状的优化何时可以推广到算子库？最近的代码变更能证明哪些能力已经交付？

**主要发现**　公开证据支持硬件显式调度、局部错误诊断、按形状组织实现，以及某些算子的多后端导出。近期开源变更还涉及输入相关的运行时分派。本文检索范围内未见能独立重放作者全部生成与演化过程的完整工具链。由此，复核导出物与复现实验系统应分开验收。

![图 1　编译器与智能体之间的证据流。依据论文图 1、图 4 与第 4 节重新绘制。](figures/cake-evolution.svg)

### 研究范围与证据等级

| 证据 | 本文采用的判据 | 所能支持的结论 |
|---|---|---|
| 论文与作者说明 | 技术定义、实验协议、比较对象 | 作者提出的方法和自报结果 |
| 合并记录与固定版本源码 | 合入分支、提交号、清单和实现 | 该版本可检查的具体行为 |
| 开放提案与追踪议题 | 提交者、状态、适用前提 | 待验证的设计方向或需求 |

本文为独立研究综述，未经原作者审定。文献与仓库状态截至 2026 年 12 月 21 日 UTC。全文的“复核”指读取公开文件与重算统计量，未重跑论文的 GPU 实验。

<!-- page -->

## 01　调度表示与编译前验证

### 1.1　调度中需要保留的信息

以矩阵分块为例，数学表达式只要求得到同一个乘积。若生产者与消费者在共享内存里交替使用多个缓冲槽，结果是否可靠还取决于谁拥有该槽、何时取得数据、何时完成最后一次读取。CAKE IR 将这些关系写入有类型的中间表示，使检查器在生成代码之前就能定位依赖冲突。[论文图 3 与附录 B](https://arxiv.org/html/2608.12629v1#A2)

| 程序对象 | 调度作者作出的决定 | 编译器需要验证或推导的内容 |
|---|---|---|
| 角色与资源 | 哪些 warp 搬运，哪些 warp 计算 | 线程归属、参与范围、资源可用性 |
| 数据视图 | 存储层级、分块位置、访问方式 | 偏移、对齐、描述符及两端表示相容性 |
| 同步与流水 | 屏障、阶段深度、消费和释放顺序 | 阶段切换、就绪条件、旧槽能否重用 |
| 指令与目标 | 选择目标机可表达的计算和搬运 | 指令准入、资源限制及目标代码生成 |

![图 2　一个复用缓冲槽的最小依赖关系。图示抽象了实际指令，虚线标明下一轮覆盖的前提。](figures/slot.svg)

### 1.2　区分三类分析结果

硬性检查可拒绝已建模的非法同步、指令、数据表示或调度语义。成本报告用于排列候选。优化建议只提示可能的改进方向。如果对象超出分析能力，结论应写为“未覆盖”。即使静态检查通过，候选仍须与外部参考做数值对照并在目标设备上计时。[论文表 1 与附录 C](https://arxiv.org/html/2608.12629v1#A3)

> **架构支持与性能校准的边界**　附录 B.5 在 SM90a 项下列出 H100 和 H200。论文同时说明，性能模型以 B200 为测量基准，并单独校准 H100。仅据这张指令支持表，无法确认 H200 上已有同等精度的成本模型。

<!-- page -->

## 02　如何检验协同设计的贡献

### 2.1　固定表示以外的实验条件

作者在 B200 上比较两组冷启动盲测。两组使用相同的模型、推理设置、任务、参考判据与基准程序。模型记为 `GPT-5.6-sol`，推理设置为 `xhigh`。允许查看数学定义和正确性接口，禁止查看既有目标的低层实现。一组提交 CAKE IR，另一组直接编写 CUDA C++ 与内联 PTX。[论文第 4、5 节](https://arxiv.org/html/2608.12629v1#S5)

任务为 Flash-KMeans 的 Assign 步骤。输入形状 (B, N, K, D) = (32, 65,536, 1,024, 128)，BF16 输入，FP32 累积。参考为调优后的 FlashML Triton 实现，耗时 0.938 ms。每组独立运行 3 次，每次预算 8,000 万 Token。通过 CUPTI 计时，每次计时前清理 L2。

![图 3　预算截止时各次运行最佳有效候选的相对性能。点为三次中位数，线段为最小到最大值。数据来自论文表 2。](figures/cake-range.svg)

| 表示方式 | 达到平台期的运行数 | 活跃优化时间中位数 | 相对参考的中位数 |
|---|---:|---:|---:|
| CAKE IR | 3 / 3 | 1.89 小时 | 1.144× |
| Direct CUDA/PTX | 0 / 3 | 3.73 小时 | 0.928× |

### 2.2　哪些推论超出了实验

“平台期”沿用作者的停止判据。论文将详细计时和停止规则留在实验产物中。Direct 组虽无一次进入平台期，最高仍达 1.151×。两组范围相交，图中的线段也不代表置信区间。该对照支持协同设计在本任务上的中位优势，无法拆分表示、验证器和成本模型各自的贡献，也不足以推断其他模型或硬件的收益。

<!-- page -->

## 03　从单一形状扩展到算子库

### 3.1　先获得强实现，再评价路由

单形状搜索固定输入，便于比较执行顺序和硬件资源分配。算子库则需要在预先声明的输入域内组织若干实现，按有序条件选择路径，并验证边界、重叠、空缺和回退。报告整体性能时应计入分派成本，评测样本也应和调优样本分开。[论文第 6 节](https://arxiv.org/html/2608.12629v1#S6)

**FlashLib 的可核查实例**　[PR #18](https://github.com/FlashML-org/flashlib/pull/18) 合并到了 `nightly`。八个桶原来分别维护精确维度实现和可处理越界的实现。当维度恰好对齐时，后一种实现也不会读出边界。复用它可以保持路由条件不变，并把设备内核数由 38 减至 30。独立读取[导出清单](https://github.com/FlashML-org/flashlib/blob/033e0f3c43a59c18df69e55cda3a42e3e69640b3/cake_exports/kmeans/EXPORT_MANIFEST.json)确认当前该快照包含 30 个设备内核，声明 124 条评测记录。

### 3.2　同一导出物的三种计时口径

| FlashLib 导出记录，GB200 | 比值的分母包含哪些工作 | 几何平均 |
|---|---|---:|
| 两侧预计算范数 | 调用者看到的完整调用时间 | 1.3463× |
| CUPTI 设备跨度 | 首个至最后一个相关 GPU 内核的执行跨度 | 1.8026× |
| 双侧各自承担范数开销 | 候选内部计算范数，参考执行其范数链 | 1.3640× |

上表速度比均为参考耗时除以导出物耗时，见[随包计时说明](https://github.com/FlashML-org/flashlib/blob/033e0f3c43a59c18df69e55cda3a42e3e69640b3/cake_exports/kmeans/RESULTS.md)。论文第 6 节对同类库级 KMeans 任务报告设备跨度 1.803×。它与第 2 节的 1.144× 使用了不同硬件、样本和统计方法。将两项相除无法估计泛化收益。

### 3.3　两个不同的代价估计问题

[FlashInfer #10573](https://github.com/flashinfer-ai/flashinfer/pull/10573) 为有界门控、FP32 状态的 KDA 预填充引入 split-K 扫描实现并重拟合路由参数。其[运行时决策](https://github.com/flashinfer-ai/flashinfer/blob/ae07c6e6485341b869bffceb985b33a7dfddbd41/flashinfer/cake_kda_tf32_runtime.py#L655-L693)比较已注册的执行路径。生成期模型面对的是尚未实测的新候选。前者的源码不能用于推断后者的内部特征、预测精度或搜索算法。

> **复现入口**　核查时 FlashLib 的 `main` 树中未找到 `cake_exports`。复核本页应使用 [nightly 固定快照](https://github.com/FlashML-org/flashlib/blob/033e0f3c43a59c18df69e55cda3a42e3e69640b3/cake_exports/kmeans/README.md)，避免把分支差异误判成导出物缺失。

<!-- page -->

## 04　编译器演进的可见证据

### 4.1　同一调度如何产生两种后端

[FlashInfer #5783](https://github.com/flashinfer-ai/flashinfer/pull/5783) 介绍了 Kimi K3 MXFP4 × MXFP8 SiTU MoE 的两种交付形式。提交说明将 CUDA C++ 与 CuTe DSL 归于同一份源 IR，并记录了一次求值器扩展、复现测试和屏障验证。这条记录说明两个后端共用调度描述。完整的生成器和验证器仍不能由输出清单重建。

后续 [#6577](https://github.com/flashinfer-ai/flashinfer/pull/6577) 记录了仅出现在 CuTe DSL 路径上的初始化同步修复。一个 CTA 进入后续操作时，另一个 CTA 可能尚未完成张量内存分配。修复在初始化后增加集群会合。这说明核对两份启动配置之外，还要比较后端实际发出的同步序列。

### 4.2　固定主干快照的独立核查

在 FlashInfer 提交 `ae07c6e64853` 上，本文读取 [CUDA 清单](https://github.com/flashinfer-ai/flashinfer/blob/ae07c6e6485341b869bffceb985b33a7dfddbd41/csrc/fused_moe/cake_mxfp4_situ_moe/cake_mxfp4_situ_moe_manifest.json)及 [CuTe DSL 清单](https://github.com/flashinfer-ai/flashinfer/blob/ae07c6e6485341b869bffceb985b33a7dfddbd41/csrc/fused_moe/cake_mxfp4_situ_moe/cake_mxfp4_situ_moe_cute_manifest.json)。两份文件均标注 `cake.library_export.v5`，生成方修订号为 `d28a547564d7`。以模块角色和完整 `route.form` 组成唯一键，再逐键比较 `launch`。

![图 4　SM103a 导出清单的配对结果。数值为模块数，仅比较声明层面的可见字段。](figures/manifest.svg)

| 检查层 | 本次观测 | 仍然缺少的证据 |
|---|---|---|
| 调度与启动字段 | 124 对同键记录的启动字段均相同 | 后端指令与控制流完全等价 |
| 单侧实现 | CUDA 另有 9 个协作排序、3 个初始化模块 | 两个后端覆盖面完全相同 |
| 生成与验收 | 合并记录报告了验证器与同步修复 | 可由外部重复执行的完整生成实验 |

[论文 §3.2](https://arxiv.org/html/2608.12629v1#S3.SS2) 给出两条演进路径。一条从硬件手册和生产内核提取缺失原语，另一条把反复出现的错误或预测偏差转化为检查规则或校准目标。二者都要在既有内核上回归。清单配对仅能验证导出结果中的结构关系。

<!-- page -->

## 05　近期进展与交付状态

**核查截点为 2026-12-21 UTC。** FlashInfer 的[最新正式发行版 v0.7.8](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8) 发布于 12 月 16 日。本次核查的[主干快照](https://github.com/flashinfer-ai/flashinfer/tree/ae07c6e6485341b869bffceb985b33a7dfddbd41)提交于 12 月 20 日。晚于该版本的合并记录只计入主干。

### 5.1　已合并的实现

| 合并日期 | 公开记录 | 变更及证据范围 |
|---|---|---|
| 12-10 | [#10573](https://github.com/flashinfer-ai/flashinfer/pull/10573) | KDA 预填充按架构重拟合执行成本，增加 split-K 扫描实现。针对 SM100 与 SM103。 |
| 12-18 | [#10858](https://github.com/flashinfer-ai/flashinfer/pull/10858) | KDA 推测解码支持指定父节点，复用树结构中的历史状态。属于状态管理接口。 |
| 12-19 | [#11021](https://github.com/flashinfer-ai/flashinfer/pull/11021) | GDP 预填充在图重放时探测各头衰减特征，对慢衰减路径做精确修正。分派结果依赖输入值。 |

GDP 指 Gated DeltaProduct。这里的 [GPU 探针](https://github.com/flashinfer-ai/flashinfer/blob/ae07c6e6485341b869bffceb985b33a7dfddbd41/flashinfer/cake_gdp_backend/cake_gdp_zx_probe.cu#L164-L240)读取模型输入，与采集硬件性能计数器的 profiler 有不同用途。固定形状也可能因门控值不同而需要不同计划。

### 5.2　提案与草案

| 状态 | 提案 | 需要验证的问题 |
|---|---|---|
| 开放 | [#11092](https://github.com/flashinfer-ai/flashinfer/pull/11092) | 将长序列 H40 慢衰减路径扩展到 148 SM 的 SM100a 设备，目标范围有限。 |
| 开放 | [#11132](https://github.com/flashinfer-ai/flashinfer/pull/11132) | 在特定 152 SM 设备上跨头打包扫描区间，默认关闭。应分别验证常规输入与特殊行。 |
| 开放 | [#11135](https://github.com/flashinfer-ai/flashinfer/pull/11135) | 为 Hopper MSA 等路径补充提前编译覆盖。减少部署首调等待与减少搜索编译次数属于不同问题。 |
| 草案 | [#11137](https://github.com/flashinfer-ai/flashinfer/pull/11137) | 复用符合条件的 GDP 预填充计划，约束序列边界和张量布局。改变这些条件后需要重建计划。 |
| 开放 | [#11142](https://github.com/flashinfer-ai/flashinfer/pull/11142) | 在 FP4 分派前校验缩放张量的布局。形状与字节数相同仍可能有不同的物理顺序。 |

在审项来自不同贡献者，状态以核查时为准。它们可揭示部署中的成本与接口风险，不能作为 CAKE 内部新增通用搜索能力的证明。

<!-- page -->

## 06　结论与文献索引

### 6.1　哪些主张可以重复验证

公开材料足以让第三方研究调度表示的设计原则、复核已交付的代码结构，并验证个别算子的路由条件。最强的工程证据来自可同时定位到提交说明、清单条目和具体运行路径的变更。对智能体的内部提示、候选生成分布、完整验证器和生成期成本模型，当前证据不足以支持逐项等价的复现主张。

**与 KDA 相关的结论**　论文在 6 个 B200 BF16 预填充形状上报告相对 FlashKDA 的几何平均加速 2.05×，并另行报告在 SGLang 的服务验证。该数字描述预填充算子。模型服务验证证明此实现进入过服务流程，不能据此认定整个模型吞吐提升 2.05×。[论文 §5.1](https://arxiv.org/html/2608.12629v1#S5.SS1) · [预填充 #4262](https://github.com/flashinfer-ai/flashinfer/pull/4262) · [解码 #4279](https://github.com/flashinfer-ai/flashinfer/pull/4279)

### 6.2　检索与版本控制

资料范围包括 arXiv 版本记录、作者项目页、FlashInfer 和 FlashLib 的公开源码、PR 与项目追踪议题。近期检索以标题或正文含 CAKE 的条目为起点，再按实现内容筛选。该方法可能遗漏未提及 CAKE 的改动，也可能检出仅修改测试或构建的记录。主干与在审分支分别固定提交号。

| 类别 | 一手资料与复核位置 |
|---|---|
| 论文 | [Ye, Z. et al. CAKE: Compiler-Agent Co-Design for Frontier Kernel Evolution](https://arxiv.org/abs/2608.12629)，arXiv:2608.12629v1，2026-08-12。重点为图 1、3、4，表 1、2 及附录 B、C。 |
| 项目说明 | [作者 Zhongming Yu 的项目页](https://fishmingyu.github.io/projects/cake/) · [FlashInfer 总追踪 #4254](https://github.com/flashinfer-ai/flashinfer/issues/4254) · [训练方向 #4642](https://github.com/flashinfer-ai/flashinfer/issues/4642) · [生成物可审阅性 #5768](https://github.com/flashinfer-ai/flashinfer/issues/5768) |
| 库级发布 | [FlashLib PR #18](https://github.com/FlashML-org/flashlib/pull/18) · [KMeans 结果](https://github.com/FlashML-org/flashlib/blob/033e0f3c43a59c18df69e55cda3a42e3e69640b3/cake_exports/kmeans/RESULTS.md) · [FlashInfer v0.7.8](https://github.com/flashinfer-ai/flashinfer/releases/tag/v0.7.8) |
| 编译器证据 | [MoE 双后端 #5783](https://github.com/flashinfer-ai/flashinfer/pull/5783) · [同步修复 #6577](https://github.com/flashinfer-ai/flashinfer/pull/6577) · [KDA 代价表](https://github.com/flashinfer-ai/flashinfer/blob/ae07c6e6485341b869bffceb985b33a7dfddbd41/flashinfer/cake_kda_tf32_runtime.py#L430-L479) |

本报告所附 [版本与文件摘要](sources.json)记录核查用的提交与 SHA-256。[复核程序](verify.py)可按固定提交重新读取公开数据，并检查清单配对。上游来源保有各自的许可，示意图与二次统计由本文独立整理。
