# 轨迹格式与署名规则 · schema 1

每个 JSON 文件是一条轨迹。路径索引以 `trajectories/` 为根，文件内容的 SHA-256 对应索引的 `sha256`。建议用标准 CSV 解析器读取索引，编码和标识符按字符串处理。所有候选代码都作为历史数据提供，其中含失败版本，核验工具不编译或执行它们。

## 谁提出了候选

- `project` 指归档项目。`id` 在本次发布中唯一，`track` 是原实验内的短编号。不同实验会复用字母，不能用字母单独连接表格。`study` 区分实验，`strategy` 是原实验组，`version` 记录 IR 代次。直接生成 CUDA 的四组没有 IR 版本。
- `kind=model` 表示候选由模型提出。`runner` 是该次工作代理的短名，`model` 与 `effort` 逐次取自执行元数据，保留原始标识。它们无法唯一指定服务端权重快照。运行代理与仓库维护者是两个概念。
- `attribution=run_metadata_and_usage` 表示用执行者标识匹配运行元数据，再核对逐轮累计 Token 和收尾用量。后期的 `run_usage_record` 来自逐轨迹结构化用量记录。公开记录不含私有会话 ID、对话原文或内部推理。
- `kind=algorithm` 的 `runner` 标明算法及实例，`model` 和 `effort` 为 null，`attribution=algorithm_and_seed`。种子随轮保存。算法对照没有消耗模型 Token。

## 每轮内容

| 字段 | 解读 |
|---|---|
| round、valid、proposal | 轮次从 1 起。提案可能是 CUDA 源码、IR 对象、11 位调度编码、CSR 代码片段或 ArgMax 配置文本 |
| wall_s、elapsed_s | 本轮与累计墙钟秒数。不同实验的计时起点和工具开销有差异 |
| input_tokens、cached_input_tokens、output_tokens、total_tokens | 缓存输入是输入的子集。总量为输入加输出，开环一次性规划计首轮。跨分词器不宜直接比较数量 |
| compile_attempts、gpu_trials、candidate_launches | 实际编译次数、候选评测次数、候选内核启动数。缺少独立计数的字段留空。零表示记录到的零 |
| costs | 额外的编译、分析、采集、验证、去重和启动计数。以 _s 结尾的字段为秒。不同实验可能只保留部分项 |
| p50_ms、time_us、P_us、Q_us | 不同算子的原始计时，分别以毫秒或微秒表示。无效候选没有有效延迟 |
| feedback_kind | metrics_only 为保留下来的测量摘要，receipt 为评测回执，evaluator_reply 为后期结构化反馈。回执存在并不代表模型看到全部字段，开环预先锁定了全部提案 |
| feedback、measurements、initial_feedback | 评测器的结构化结果、历史测量字段和可选的首轮前信息。历史测量中部分数值沿用原表字符串格式 |
| ir、generated_cuda、cuda_sha256 | 可选的 IR 和生成源码。SHA-256 对应 UTF-8 源码字节。直接 CUDA 组从 proposal 读取源码 |
| online、retest、prefix、final、held_out | 搜索时计量、事后独立复测、每个前缀的锁定结果、整条结果和留出集。只有当次允许的在线反馈可进入下一轮 |
| device | 在独立复测中 A、B 为两张 H200 的匿名标识，和轨迹短编号无关 |

## 验证边界

`python -m tools.trajectories --check-all` 对照两个索引核对文件、署名字段、轮次、计数、源代码哈希和回执。对真实分布的 ArgMax 还会按各轮已知输入重算入选顺序、全部六个门槛与留出分数。公开哈希用于验证发布文件的一致性，外部读者无法凭这些哈希独立证明私有运行元数据的来源。原始实验按各自协议运行，不能把不同算子、不同反馈和不同预算的轨迹合成模型排行榜。
