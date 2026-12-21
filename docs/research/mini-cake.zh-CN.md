# Mini Cake 在 H200 上的调度选择与验证

**独立实现与实证研究** · BF16 最近质心分配及分段归约搜索轨迹

## 摘要

本研究考察两个可分别验收的问题。第一，编译器能否在生成代码前发现非法的缓冲区交接？第二，在给定的候选集合中，校准后的代价估计能否以更少试跑选出接近最快的实现？研究以公开提交 [e305ba2](https://github.com/newmancai/mini-cake/commit/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2) 为检验对象，分别重算调度、核对已发布的双卡测量，并对原始逐形状数据进行配对分析。

**结果**　在 1,280 个形状上，两种排序各试跑 3,810 个组合。公开源码复测中，独立验收差距从 1.023% / 1.037% 降至 0.166% / 0.165%，空编译缓存下多用约 4 秒。普通热调用加速约 2%。原始数据中，5 个形状在两卡上都从达标变为超限，即新版耗时超过同形状最快候选的 1.10 倍。

![图 1　Mini Cake 中程序生成与调度选择的不同路径。在线命中计划后直接执行。](figures/mini-system.svg)

### 版本与研究对象

| 研究对象 | 可复核的产物 | 本文用途 |
|---|---|---|
| 统一工程 2026.12.20.4 | SM90a 编译、H200 定价表和 Assign 运行时 | 解释多形状调度、分派成本及反例 |
| 历史 IR v0.5 | 三条独立的八轮 ArgMax 搜索轨迹 | 核对提案、反馈和时间预算下的收敛 |

两行对应不同算子和实验。公开包不内置生成候选的大模型。本文沿用 CAKE 的研究问题，自行实现了调度结构、检查器、代价表与计时方法。本文给出的性能均来自本项目实验。

<!-- page -->

## 01　表示、绑定和静态检查

### 1.1　数学任务与执行计划

给定 B 批输入，每批有 N 个 D 维点和 K 个质心，输出每个点的最近质心编号。对固定点 x，所有候选共用同一项 ‖x‖²，因此只需比较 ‖c[j]‖² − 2 x·c[j]。输入为 BF16，累积为 FP32。相同最小值取较小编号。该任务只产生标签，不更新质心。

在 [ScheduleIR](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake/ops/assign/schedule.py) 中，搬运与计算循环、归约和尾部写回分别声明。绑定操作把形状和分片数附加到计划。检查器根据绑定结果推导实际分块、共享内存、缓冲槽、同步对象和归并需求。通过检查后，[Lowering](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake/ops/assign/lower.py) 才生成对应的 CUDA 与 PTX。

### 1.2　可证伪实例

令计划为 `assign.tma(3)`，即包含三级质心缓冲的调度。在 CPU 上调用 `verify` 并生成源模块，得到以下结果。分片只沿质心块划分。

| (B, N, K, D) | 分片 | 共享内存 / 块 | 归并临时空间 | 模块摘要前缀 |
|---|---:|---:|---:|---|
| (1, 128, 128, 64) | 1 | 65 KiB | 0 B | `295a1e5c99` |
| (2, 129, 1025, 128) | 4 | 129 KiB | 8,256 B | `3c17856a12` |
| (2, 1408, 1472, 128) | 4 | 129 KiB | 90,112 B | `3c17856a12` |

后两行的生成摘要相同，临时空间却相差十倍以上。复用代码时，启动网格和存储约束仍需按输入重新绑定。若分片数 P 大于 1，每点每片写 4 字节分数和 4 字节编号，临时空间为 8BNP 字节，另需一次归并启动。

> **负例**　对第三行只删除循环体的 `mbarrier.wait`。检查器返回 `PROXY`，位置为 `body[0].op[1]/dot/fence.proxy`。这个位置是第一次需要已取得数据的指令。恢复等待后，原程序通过检查。

该反例能定位一个已建模的同步错误。它没有证明任意 CUDA 无竞争。检查覆盖范围受[循环分析](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake/core/loop.py)和[验证器](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake/core/verifier.py)支持的操作限制。

<!-- page -->

## 02　候选空间与校准方法

### 2.1　将硬件约束变为可搜索的选择

| 族 | 调度条件 | 主要自由度 |
|---|---|---|
| `cp` | D ≤ 128 | 异步复制到共享内存，质心块可分片 |
| `tma2`、`tma3` | D ≤ 128 | TMA 搬运，分别使用两级、三级流水线 |
| `slab2`、`slab3` | D > 128 | 每次流式处理 64 列特征 |
| `one` | K ≤ 128 | 单质心块路径，不做分片归并 |

令 G = B × ceil(N/128)，T = ceil(K/128)。当前标定域为 132 SM 的 H200，B ≤ 8，G ≤ 1,056，T ≤ 64，GT ≤ 20,000。D 为 16 至 512 内的 16 倍数。P 从 1、2、4、8 中选择，分片非空，且受调用者预算和 4 MiB 上限约束。域外行为见[运行时实现](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake_evolve/runtime.py)。

### 2.2　估计一个候选的代价

对实现族、物理宽度和计时目标划分参数组。对每个可用候选，按特征与系数的加权和预测时间。特征包含最长分片、额外执行波次、尾块、分片不均和归并开销等。用非负加权最小二乘拟合，分组四折验证选择模型。拟合后要求已支持的参数组具有正的预测下界。[特征定义](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake_evolve/pricing.py) · [拟合脚本](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/tools/evolve-fit.cjs)

**数据隔离**　5,888 个校准形状提供 46,010 条候选计时中位数。校准与合成评测按 (G,T,D) 键隔离。主集 1,280 个形状中，512 个为窄特征，768 个为宽特征。公开后这些输入可作回归，后续泛化主张需使用新的留出集。

### 2.3　计时目标也是选择条件

`live` 计入主机调用相关开销，`graph` 针对固定地址的 CUDA Graph 重放，`cold` 的直接标定范围限于 K ≤ 128。没有在线性能试跑。只有离线筛选实验才会从排序结果中选出短名单逐一计时。

> **样本 #67**　形状为 (2, 1408, 1472, 128)。普通调用的模型首选 `cp/8`，与第二名 `cp/4` 的预测差约 0.0024 µs。A 卡最快为前者，B 卡最快为后者。图重放两卡都选中最快的 `tma3/4`。两类计时不可直接相除。

<!-- page -->

## 03　控制试跑预算的筛选实验

**问题**　预算相同时，新排序能否缩小与池内最快候选的差距？对照采用[旧版代价表](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake_family/rank.py)，新版使用第 2 节的校准方法。本节采用[公开源码复测](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/docs/release.md)，每张卡均使用相同的 1,280 个形状，次序为 A / B。

新旧排序都取前 3 个候选，原池不足 3 个时以原池大小为限。全量组试遍可用候选。每个候选用 6 个配对样本选版。更换输入种子和计时批次后，每个实现另测 16 个图重放样本。独立验收差距为各形状所选耗时与验收最快耗时之比的几何平均减 1。

![图 2　空编译缓存下，筛选时间与独立验收差距。点为两台 H200 的结果，两个坐标均越小越好。](figures/screen.svg)

| 方法 | 试跑数 / 卡 | 空缓存差距 | 空缓存用时 (s) | 已有缓存用时 (s) |
|---|---:|---:|---:|---:|
| 旧排序 | 3,810 | 1.023% / 1.037% | 87.86 / 88.46 | 12.84 / 12.87 |
| 新排序 | 3,810 | 0.166% / 0.165% | 92.26 / 92.77 | 12.92 / 12.94 |
| 全量试跑 | 10,841 | 0.063% / 0.062% | 117.95 / 118.42 | 38.60 / 38.71 |

**解读**　与旧排序相比，选版更准，空缓存用时增加约 4 秒。与全量组相比，新排序少试 64.9% 的候选，空缓存节省约 22% 的时间，复用缓存后节省约 67%。筛选时间含排序与构建，独立验收另算。即使第一轮测全池，换种子验收后仍可能选不到最快值。

每卡 3,810 次候选试跑合计 255,585 次逻辑调用、457,722 次内核启动。重复调用和分片归并使三种计数不能互换。原始冻结实验的新短名单差距为 0.176% / 0.165%，与本节采用的第二次执行分开报告。

<!-- page -->

## 04　热调用的长尾与新增误选

### 4.1　同一形状的前后变化

本节对[原始冻结数据](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/data/warm.csv)进行配对复算。对每一行，用动态调用时间除以同一形状强制运行的最快候选时间。比值严格大于 1.10 记为超限。阈值衡量不同形状上的相对损失，不描述请求延迟的第 99 百分位。

| 设备 | 旧、新均未超限 | 旧超限后恢复 | 新增超限 | 两版均超限 |
|---|---:|---:|---:|---:|
| H200 A | 1,148 | 126 | 5 | 1 |
| H200 B | 1,145 | 127 | 6 | 2 |

A 卡超限数从 127 降到 6，B 卡从 129 降到 8。旧版时间除以新版时间的几何平均值分别为 1.0216× 和 1.0211×。两张卡上均新增超限的 5 个编号为 #43、#53、#169、#344、#1193。另有 #939 在两张卡上始终超限。

![图 3　两台设备均新增超限的五个形状。虚线为 10% 判据。横轴为新版相对最快候选的额外耗时。](figures/regressions.svg)

### 4.2　反例 #344 揭示了什么

输入 (5, 7616, 8192, 80) 的新版选择是 `tma2/8`，两台设备的最快实现均为 `cp/8`。A 卡的动态调用与池内最快值为 160.47 和 133.46 µs，B 卡为 160.01 和 132.93 µs。两种方案分片数相同，说明只搜索分片数会遗漏实现族的差异。

这里按观测结果事后选择反例。它可以指导下一轮对照，但还不能断言是缓存、指令或某个特征导致。若修正定价表，需要在新的形状集上重新评价。

<!-- page -->

## 05　调用边界与外部对照

### 5.1　相同代码在不同计时口径下的表现

下表均来自[第二次执行的汇总数据](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/data/replication.json)，速度比为各行参考耗时除以候选耗时的几何平均。大于 1 表示候选更快。主集 1,280 个形状的热调用采用两组输入轮换，正逆序配对，包含地址绑定和动态分派。

| 对照和测试条件 | 数量 | H200 A | H200 B |
|---|---:|---:|---:|
| 旧版 / 新版，普通热调用 | 1,280 | 1.0214× | 1.0207× |
| 旧版 / 新版，小 K 图重放 | 384 | 1.1916× | 1.1933× |
| 旧版 / 新版，小 K 普通调用 | 384 | 1.0026× | 1.0015× |
| 旧版 / 新版，窄维计划移除后首次调用 | 512 | 0.8175× | 0.8187× |
| 旧版 / 新版，同条件连用 32 次 | 512 | 0.9673× | 0.9674× |
| H200 Triton / 新版，预计算两组范数 | 124 | 1.9786× | 1.9670× |
| H200 Triton / 新版，含范数与输出分配 | 124 | 1.3612× | 1.3712× |

**计划重算的代价**　移除计划前已预热编译产物和数据。新建一次决策的耗时中位数约 103 / 102 µs。窄维子集首调在两张卡上均为 0 胜，复用 32 次仍未追平旧版。这一结果支持保留显式选择入口，不足以确定所有形状通用的切换次数。

### 5.2　如何解释外部比较

外部参考是固定 FlashLib 快照中的 [H200 Triton 基准程序](https://github.com/FlashML-org/flashlib/blob/033e0f3c43a59c18df69e55cda3a42e3e69640b3/cake_exports/kmeans/benchmarks/flash_kmeans_triton_h200.py)。124 条公开记录包含 123 个不同形状。第一种条件下双方均有范数和输出缓冲。第二种条件额外计入两组范数与输出分配。即使点范数可从 argmin 中约去，完整调用的计时仍包含这项工作。

> **归因限制**　上表不提供对作者的 CAKE 后端、完整 Lloyd 迭代或模型服务的直接加速比。公开源码复测沿用了原始输入集。它说明相同条件下结果可重复，不能作为新增的未见形状证据。

<!-- page -->

## 06　八轮搜索的独立证据

### 6.1　为什么要单列 Agent 实验

最近有完整八轮搜索的版本为 Mini Cake IR v0.5，任务是 FP32 变长分段 ArgMax。三次冷启动均使用 `gpt-6.3-astra`，推理设置为 `persistent`，各限 600 秒。每轮在 P（输入段）和 Q（回复段）上测试同一提案，成本包含设备时间和按 128 次复用摊销的准备时间。该任务以调优后 CUB 为参照，独立于 Assign 实验。

![图 4　按各轮结束时的在线反馈选版，再用独立双卡长测打分。100% 为调优后 CUB 参考线。](figures/trajectory.svg)

| 执行者 | 时间 (s) | Token | 选中轮次 P / Q | 复测 | 留出窗口 |
|---|---:|---:|---:|---:|---:|
| [route_a](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/trajectories/latest/argmax-real-A.json) | 72.105 | 174,401 | 7 / 1 | 75.64% | 51.90% |
| [route_d](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/trajectories/latest/argmax-real-D.json) | 74.146 | 174,590 | 8 / 7 | 98.51% | 67.47% |
| [route_e](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/trajectories/latest/argmax-real-E.json) | 79.109 | 174,309 | 2 / 1 | 74.05% | 53.97% |

入选先看各输入在截止时间前的最低在线成本。复测成绩为两种输入、两台设备共四项「调优后 CUB 成本 ÷ 候选成本」的几何平均。达标要求这四项和两项在线比值均不小于 1。三次均未达标。留出列为 8 个额外窗口在两卡上的几何平均，未参与选版。

`route_d` 在 60 秒时完成 6 轮，按当时信息选择第 2 和第 1 轮，得分 73.99%。第 7、8 轮改变了选择。若用最终版本回填早期截面，会高估收敛速度。三次使用同一基模，无法比较不同模型。

<!-- page -->

## 07　复现、局限与后续验证

### 7.1　可以由读者重做的检验

本研究沿用两台 132 SM H200 的既有测量结果。报告编制期间重跑的是 CPU 侧静态检查、排序和统计复算。GPU 环境版本与采样程序见[实验协议](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/docs/reproduce.md)。在仓库根目录使用 Python 3.10 或更新版本。

```bash
python -m unittest discover -s tests -q
python -m tools.replay --check-plans
python -m tools.trajectories --check-all
python docs/research/verify.py
```

前三项检查 13 项测试、2,816 个合成输入上的调度决策，以及 57 条历史轨迹中的 456 轮记录。末项重算本报告的超限迁移表、共同反例和代表性调度。重新拟合定价表另需 Node.js 22 及以上版本，执行 `node tools/evolve-refit.cjs`。

### 7.2　正确性和外推范围

有界整数样本要求与 FP64 参考的标签一致，包括重复质心。公开与冷缓存实验对浮点近似并列允许误差。所选距离平方相对最小值的增量，除以 1 与最小距离平方中的较大者，不得超过 1e-5。候选必须输出有效标签。外部实现无法启动的行单独列出，不能计作胜出。

**下一项可证伪假设**　若对相同分片数下的搬运族差异进行独立校准，能否在新输入上减少 #344 类误选，同时保持热调用收益？应预先固定保留集、覆盖率和首次规划时间上限。若换基模，另行固定工具接口、执行预算和初始提案规则，隔离历史轨迹与验收数据。

### 7.3　资料索引

| 证据层 | 固定提交中的可核查位置 |
|---|---|
| 程序语义 | [硬件对象](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake/core/ir.py) · [调度绑定](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake/ops/assign/schedule.py) · [验证规则](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake/core/verifier.py) |
| 估计与分派 | [排序](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake_evolve/pricing.py) · [拟合与回归](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/tools/evolve-refit.cjs) · [运行时](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake_evolve/runtime.py) |
| 性能证据 | [数据字典](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/data/README.md) · [复测汇总](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/docs/release.md) · [外部参考约束](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/benchmarks/reference.py) |
| 模型搜索 | [v0.5 轨迹](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/trajectories/README.md) · [任务协议](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/trajectories/protocol.md) · [署名与计量](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/trajectories/schema.md) |

设计参考 Ye 等的 [CAKE 论文](https://arxiv.org/html/2608.12629v1)和 [FlashLib #18](https://github.com/FlashML-org/flashlib/pull/18)。前述模型参数、分片域、测量协议、实现限制和 H200 结果均由 Mini Cake 项目独立给出。
