# Mini Cake 中文说明

**RTX 5090 · 直接优化 CAKE 生成代码**　[实验与退化案例](data/postcake/README.zh-CN.md) · [源码补丁](data/postcake/flashinfer-0.7.6.post1.patch) · [复现](benchmarks/postcake/README.md)

改写 Sparse MLA 的地址交换后，K512 冷缓存吞吐提高 1.88%，连续重放提高 1.31%。K128 有退化反例，特化版逐次检查索引还可能抵消收益。数据来自单卡算子实验，未计整模型服务性能。H200 包和默认运行路径保持原样。

**H200 更新 · 2026.12.21.2**　[从调度筛选到 GLM‑5.3‑Flash](docs/h200.zh-CN.md) · [复现实验](docs/h200-run.md) · [逐轮数据](data/sglang/) · [Assign 候选](data/assign/)

新增分组拷贝调度、限定工具链的候选去重，以及两种 GLM‑5.3‑Flash 文本推理实验。四张 H200、SGLang TP4、29 输入与 48 输出时，原生解码 5.445 ms/token，仅替换 Mini Cake mHC Post 为 5.417，仅调 SGLang 原有 MoE 内核为 5.080。两项单独测试，组合实验缺少完整数据。下文保留早期 Assign 的独立结果。

[English](README.md) · [调度设计](docs/scheduling.md) · [完整复现步骤](docs/reproduce.md) · [公开数据字典](data/README.md) · [发布复核](docs/release.md)

**学术报告** · [上游与自研能力对照](docs/research/README.md) · [一页对照表 PDF](docs/research/comparison.zh-CN.pdf)

| 报告 | 研究问题 | 阅读入口 |
|---|---|---|
| A · CAKE 上游技术综述 | 截至 2026-12-21，论文、公开内核、已合并实现和在审提案分别能证明什么？ | [全文](docs/research/cake.zh-CN.md) · [PDF](docs/research/cake.zh-CN.pdf) |
| B · Mini Cake 自研实证 | 自研编译器能检查哪些调度？在 H200 上如何选择实现？在哪些输入上仍会误选？ | [全文](docs/research/mini-cake.zh-CN.md) · [PDF](docs/research/mini-cake.zh-CN.pdf) |

**从一个形状看懂 Mini Cake**　[10 页 PDF](docs/mini-cake.zh-CN.pdf) · [三分钟速讲和逐页讲稿](docs/talk.zh-CN.md) · [下载离线交互演示](https://raw.githubusercontent.com/newmancai/mini-cake/main/docs/mini-cake.zh-CN.html)

将 HTML 保存到本地，用浏览器打开即可。可以删除一条同步操作、修改质心分片数，或从 1,280 个形状中挑一个，比较普通调用和 CUDA Graph 的预测与实测。演示使用公开数据，无需 GPU。

**[当前 Agent 调优轨迹](trajectories/README.md)** · [v0.5 三条署名索引](trajectories/latest/index.csv) · [实验条件与计分规则](trajectories/protocol.md)

运行 `python -m tools.trajectories --seconds 60` 可比较最近一组分段 ArgMax 八轮搜索在第 60 秒的选择。每条记录标明执行者、基模、推理设置和逐轮提案、反馈与成本。下文的 Assign 分派性能来自另一项实验。

Mini Cake 是围绕 **H200 上的 BF16 K-Means 最近质心分配**构建的独立实验编译器。一份调度可以绑定不同形状，经过资源、同步和流水线检查后生成 CUDA 与 PTX。运行时用离线校准的成本表选调度，热调用不做在线试跑。

设计参考 [CAKE 论文](https://arxiv.org/html/2608.12629v1)图 3、附录 B 及 [FlashLib PR #18](https://github.com/FlashML-org/flashlib/pull/18) 的公开导出。这里的 H200 调度族、定价方法、分桶阈值和实测均由本项目独立完成。仓库不含 CAKE 团队未公开的编译器、智能体或训练数据，也不运行大模型。

## 没有 GPU 也可以复现的部分

在仓库根目录用 Python 3.10 及以上版本运行前两条命令。第三条使用 Node.js 22 及以上版本，重新拟合当前定价表并逐字节比对。

```bash
python -m unittest discover -s tests -v
python -m tools.replay --check-plans
node tools/evolve-refit.cjs
```

静态检查覆盖序列化、合法性、模板生成、资源约束、计时和独立计分。重放检查 2,816 个合成测试形状的调度选择，以及它们与 5,888 个校准形状是否按调度键隔离。拟合只使用校准集的 46,010 组候选计时中位数。

## 在 H200 上使用

需要 Linux、单张空闲的 132 SM H200、可用的 CUDA PyTorch、SM90a 工具链及 C++17 主机编译器。先按环境安装 PyTorch、setuptools 和 wheel。将以下卡号改成本机空闲卡号。

```bash
export CUDA_VISIBLE_DEVICES=0
export PATH=/usr/local/cuda/bin:$PATH
python -m pip install --no-build-isolation --no-deps .
python -I -B examples/evolved_assign.py --shape 2 129 1025 128
python -m benchmarks.run warm --group main --limit 4 --output results/smoke.jsonl
python -m tools.score results/smoke.jsonl --partial
```

```python
from minicake.runtime import Session
from minicake_evolve.runtime import CalibratedAssign

assign = CalibratedAssign(Session(limit=4 << 20))
# x 和 c 分别为连续 BF16 张量 [B,N,D] 与 [B,K,D]，out 为 int32 [B,N]。
# 质心改变后重算 c_sq，也可以省略它，让入口自行计算。
c_sq = assign.compute_norms(c)
labels = assign(x, c, c_sq=c_sq, out=out)
```

单一主机线程复用同一个实例。首次调用可能编译内核，编译缓存应由自己控制。固定地址重放前先在图外绑定和预热，保持原设备、流及张量存储有效。

## 结果怎么读

以下是原始冻结实验。每个样本先计算耗时比，再对所有可比较样本取等权几何平均。A 和 B 分别代表两台 H200。

| 口径 | A | B |
|---|---:|---:|
| 1,280 条主集，动态热调用，旧版耗时 / 新版耗时 | 1.0216× | 1.0211× |
| 动态入口距同一候选池实测最佳的差距 | 3.42% → 1.24% | 3.40% → 1.27% |
| 384 条 K≤128 专项，CUDA Graph，旧版 / 新版 | 1.1929× | 1.1922× |
| 640 条独立形状，冷 L2 设备时间，原策略 / 新策略 | 1.0345× | 1.0347× |
| 124 条公开记录，预计算范数，H200 Triton / 新版 | 1.9888× | 1.9846× |
| 同样的 124 条，计入两组范数和输出分配 | 1.3765× | 1.3752× |

![热调用比最快候选慢超过 10% 的形状数，A 从 127 降到 6，B 从 129 降到 8。](docs/gaps.svg)

每一行统计相对最快候选超过对应差距的形状数，行与行之间有重叠。用 `python -m tools.plot --check` 可以对照原始 CSV 检查图中数据。

主集动态收益主要来自重新估计质心分片的代价。新增的小 K 调度对图重放收益明显，同一组的动态调用仅快约 0.25%。窄维度计划未命中时，首次调用速度比约为 0.82×，连续 32 次仍约 0.967×。因此新版保留为可选入口，老版本 `KMeansAssign` 仍可使用。

离线筛选从 10,841 次候选试跑缩减到 3,810 次。赢家用独立输入和另一批计时打分，距逐形状最佳还差 0.176% / 0.165%。同一形状现在已经公开，后续泛化评估要留出新输入。

## 使用边界

- D 取 16 到 512 的 16 倍数。成本表要求 B≤8、G=B×ceil(N/128)≤1056、T=ceil(K/128)≤64、G×T≤20000，分片工作区上限 4 MiB。
- `live` 用于普通动态调用，`graph` 用于固定地址重放，`cold` 的标定范围为 K≤128。[设备策略示例](examples/device_plan.py)在已知冷缓存且 K>128 的域内借用图模式排名。该示例没有探测缓存状态。
- 外部对照为固定版本的 FlashLib H200 Triton 基准程序。出现共享内存不足的额外形状单独计数，不能计为胜出。见[40 点独立复现](upstream/h200_repro/README.md)。
- 上述结论针对分配算子。质心更新、完整 K-Means、真实模型后端和其他架构都需要单独评测。浮点近似并列可能改变标签，误差判定见[实验协议](docs/reproduce.md)。

本项目采用 [Apache-2.0](LICENSE)，外部依赖和引用见[来源说明](THIRD_PARTY.md)。
