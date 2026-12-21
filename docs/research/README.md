# CAKE 与 Mini Cake 的能力对照

**研究索引** · 核查日期 2026-12-21 UTC · 两项工作均涉及 GPU 硬件调度，证据来自不同的实验系统。

| 独立报告 | 阅读入口 | 适合回答的问题 |
|---|---|---|
| A　CAKE 公开技术综述 | [全文](cake.zh-CN.md) · [PDF](cake.zh-CN.pdf) | 论文提出了什么？哪些行为已进入公开实现？ |
| B　Mini Cake 自研实证 | [全文](mini-cake.zh-CN.md) · [PDF](mini-cake.zh-CN.pdf) | H200 上实际实现了什么？收益和失败能否复核？ |

## 逐项对照

| 问题 | 上游 CAKE 的公开证据 | Mini Cake 的证据与边界 |
|---|---|---|
| 谁设计调度 | [论文 §2](https://arxiv.org/html/2608.12629v1#S2) 描述硬件显式 IR，智能体安排角色、资源、同步与流水 | [类型与循环](https://github.com/newmancai/mini-cake/tree/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake/core) 支持特定调度模板，缺少上游内部 IR 的等价性证据 |
| 如何发现错误 | [表 1、附录 C](https://arxiv.org/html/2608.12629v1#A3) 区分硬性检查、数值验证与性能提示 | [检查器](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake/core/loop.py) 可定位等待缺失，不能覆盖任意 CUDA |
| 如何选择候选 | [论文 §4](https://arxiv.org/html/2608.12629v1#S4) 在生成期验证和排序。[KDA 实现](https://github.com/flashinfer-ai/flashinfer/pull/10573) 在运行时选已有路径 | [H200 成本表](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/minicake_evolve/pricing.py) 对限定族排序。热调用无试跑，离线筛选单独计时 |
| 怎样跨形状 | [FlashLib #18](https://github.com/FlashML-org/flashlib/pull/18) 将相邻桶的物理实现合并，保留边界和回退 | 同一调度可绑定多形状。向部署系统推广需计入首次规划与地址管理 |
| 能否跨后端 | [MoE #5783](https://github.com/flashinfer-ai/flashinfer/pull/5783) 描述从同一源 IR 导出 CUDA 和 CuTe DSL | 当前重点是 H200 的 SM90a 路径，未经双后端和跨架构等价验证 |
| 能否持续演进 | [论文 §3.2](https://arxiv.org/html/2608.12629v1#S3.SS2) 提出将重复失败转化为可回归的编译器变更 | [历史轨迹](https://github.com/newmancai/mini-cake/blob/e305ba2a3d1e6cf5bd67b811b029ab0d6abad0d2/trajectories/README.md) 可复核一次次选择，尚未证明通用闭环和跨基模收益 |
| 哪些性能可比较 | B200 单形状冷启动、GB200 库级和 KDA 服务验证各有独立条件 | H200 Assign 与 ArgMax 是两项实验。不同设备、分母和预算的倍数不可直接排名 |

> **结论**　Mini Cake 已经实现受约束调度的表达、检查、代码生成和实测校准。最直接的证据来自同一硬件、同一候选池下的配对实验。上游生成器内部实现、自动演进方式和完整模型收益仍是独立的研究问题。

[一页对照 PDF](comparison.zh-CN.pdf) · [版本与摘要清单](sources.json) · [离线与上游复核脚本](verify.py)

在仓库根目录运行 `python docs/research/verify.py` 复算本地证据，添加 `--upstream` 可只读核对固定的外部快照。两份报告均由 Mini Cake 项目独立整理。
