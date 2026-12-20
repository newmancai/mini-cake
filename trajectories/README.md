# Mini Cake · 当前调优轨迹

[三条轨迹索引](latest/index.csv) · [任务和计分条件](protocol.md) · [字段与归档规范](schema.md) · [English overview](#english-overview)

这里默认只比较**最近完成八轮独立搜索的 Mini Cake IR v0.5**。任务为 H200 上的 FP32 变长分段 ArgMax。当前发布包的 H200 Assign 校准与路由实验另见[测量数据](../data/README.md)，该实验没有八轮 Agent 搜索记录。两个实验的版本和计时口径各自独立。

## 谁运行了这三次搜索

三次均为独立上下文，自由选择首轮，各自只能看到当次契约、初始摘要和自己的反馈。记录中的模型名称和推理设置取自当次运行元数据。点击轨迹编号可展开原始提案和逐轮反馈。

| 轨迹 | 执行者 | 基模 | 推理设置 | 耗时 | Token | P / Q 入选轮次 | 双卡复测 | 留出集 |
|---|---|---|---|---:|---:|---:|---:|---:|
| [A](latest/argmax-real-A.json) | `route_a` | `gpt-6.3-astra` | `persistent` | 72.105 s | 174,401 | 7 / 1 | 75.64% | 51.90% |
| [D](latest/argmax-real-D.json) | `route_d` | `gpt-6.3-astra` | `persistent` | 74.146 s | 174,590 | 8 / 7 | 98.51% | 67.47% |
| [E](latest/argmax-real-E.json) | `route_e` | `gpt-6.3-astra` | `persistent` | 79.109 s | 174,309 | 2 / 1 | 74.05% | 53.97% |

**怎样读 98.51%**　这是 D 轨迹选中方案在两个输入和两张卡上「调优后 CUB 耗时 ÷ 候选耗时」的几何平均值。100% 表示平均持平。达标要求两项在线比值和四项复测比值均达到 1。本组 0/3 达标。三条轨迹的双卡复测中位数为 75.64%，八个留出窗口的组内中位数为 53.97%。三次来自同一基模，不能据此评价不同模型的优劣。

## 重放一个时间截面

在仓库根目录使用 Python 3.10 及以上版本。默认只读取 `latest/`，不需要 GPU、网络或第三方包。

```bash
python -m tools.trajectories
python -m tools.trajectories --seconds 30
python -m tools.trajectories --seconds 60
```

例如 D 在 60 秒时仅收到六次反馈，按当时成绩选 P 的第 2 轮和 Q 的第 1 轮，双卡复测得 73.99%。跑完后两轮才变成第 8 和第 7 轮，得 98.51%。计算时先按在线时间锁定两个赢家，再读独立复测值。未完成的轮次不能回填进预算。

每条 JSON 记录一次独立搜索。`initial_feedback` 是首轮前可见的摘要。`rounds` 依次给出提案、反馈、成本、独立复测与各轮截止时的赢家。历史输出只供主控分析，给新模型出题时请单独准备任务输入。已发布的形状可用于回归，正式盲测需要新的隐藏输入。

## 后续基模怎么接入

先锁定[协议](protocol.md)。给每个新运行分配从未使用过的 ID，记录执行者、实际模型标识、推理设置和基础设施版本。相同版本、任务、首轮规则和预算可放入同一对照组。旧版本移入[独立历史目录](archive/README.md)，保留原始 ID 和哈希。当前核验器针对本次冻结快照，添加新实验时应同步更新校验和与测试条件。

## English overview

The active set contains three eight-round **Mini Cake IR v0.5** searches on segmented ArgMax. These are the latest recorded agent trials. The H200 Assign release has a separate calibration dataset. Each trace identifies its worker, model and recorded effort. Run `python -m tools.trajectories --seconds 60` to reconstruct choices using only the observations available at the cutoff. Offline validation timings never select a winner. The scores are tuned CUB time divided by candidate time, aggregated geometrically. Higher is better.
