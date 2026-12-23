# Mini Cake

**RTX 5090 · Post-generation study** · [Patch and reproduction](benchmarks/postcake/README.md) · [Report in Chinese](data/postcake/README.zh-CN.md) · [Replay results](data/postcake/replay.csv)

We changed address shuffles in two FlashInfer CAKE NVFP4 Sparse MLA prefill kernels. Cold K512 throughput improved 1.88%. Repeated graph tests exposed a K128 regression and showed how a synchronous input scan can outweigh a specialized kernel's gains. These are single-GPU operator measurements. The H200 package and runtime defaults are unchanged.

**H200 update · 2026.12.21.2** · [Study in Chinese](docs/h200.zh-CN.md) · [Run and audit](docs/h200-run.md) · [Service measurements](data/sglang/summary.json) · [Assign experiments](data/assign/)

This release adds grouped copy schedules, compiler-scoped candidate equivalence and experimental GLM‑5.3‑Flash text inference. In a four-H200 SGLang TP4 test with 29 input and 48 output tokens, median time per output token was 5.445 ms for stock, 5.417 ms for Mini Cake mHC Post, and 5.080 ms for tuning SGLang's existing MoE kernels alone. These are separate interventions. No complete combined timing record is available. The figures below describe the earlier Assign study.

[中文说明](README.zh-CN.md) · [Reproduce the measurements](docs/reproduce.md) · [How scheduling works](docs/scheduling.md) · [Data](data/README.md) · [Release verification](docs/release.md)

**Research reports in Chinese** · [Scope and evidence matrix](docs/research/README.md) · [One-page PDF](docs/research/comparison.zh-CN.pdf)

| Report | Research question | Read |
|---|---|---|
| A · CAKE literature and public code | What do the paper, released kernels, merged changes and pending proposals establish as of 2026-12-21? | [Review](docs/research/cake.zh-CN.md) · [PDF](docs/research/cake.zh-CN.pdf) |
| B · Mini Cake experiments | Which schedules can this project verify, how well does selection work on H200, and where does it fail? | [Study](docs/research/mini-cake.zh-CN.md) · [PDF](docs/research/mini-cake.zh-CN.pdf) |

**A worked example in Chinese** · [10-page PDF](docs/mini-cake.zh-CN.pdf) · [Speaker notes](docs/talk.zh-CN.md) · [Download the interactive walkthrough](https://raw.githubusercontent.com/newmancai/mini-cake/main/docs/mini-cake.zh-CN.html)

Save the HTML file and open it locally to break a synchronization rule, change the number of partitions, or compare predictions with recorded H200 timings for 1,280 shapes. No GPU or network connection is required.

**[Current agent trajectories](trajectories/README.md)** · [Three named v0.5 runs](trajectories/latest/index.csv) · [Evaluation protocol](trajectories/protocol.md)

Run `python -m tools.trajectories --seconds 60` to compare the latest eight-round agent study on segmented ArgMax. Each run records its worker, model, effort, proposals, feedback and costs. The Assign dispatcher measurements below are a separate experiment.

Mini Cake is an independent research compiler for **BF16 nearest-centroid assignment on the NVIDIA H200**. It separates a hardware schedule from the input shape, checks it, lowers it to CUDA and PTX, and chooses a launch plan using measured cost models. The warmed dispatcher does no online benchmarking.

The project follows the public [CAKE paper](https://arxiv.org/abs/2608.12629) and studies the schedules and deployment interface in [FlashLib PR #18](https://github.com/FlashML-org/flashlib/pull/18). The implementation, fitted models and H200 experiments here are independent. This repository has no affiliation with the CAKE authors and does not contain their private compiler, agent or training data.

## Start without a GPU

From the repository root, use Python 3.10+ and the standard library. The pricing and verifier paths have no PyTorch dependency.

```bash
python -m unittest discover -s tests -v
python -m tools.replay --check-plans
```

Inspect a ranking and the workspace the verifier computed for each candidate.

```python
from minicake_evolve.pricing import rank

for choice in rank((2, 129, 1025, 128), 132, "NVIDIA H200", mode="live")[:3]:
    print(choice.code, round(choice.us, 3), choice.workspace, choice.launches)
```

To reproduce the fitted price table from **5,888 calibration shapes and 46,010 candidate medians**, use Node.js 22+ and run `node tools/evolve-refit.cjs`. It performs grouped four-fold selection, checks positive lower bounds and compares the regenerated Python table byte for byte. It reads the calibration file only, without the evaluation CSVs.

## Run on an H200

Use Linux, a 132-SM H200, a CUDA-enabled PyTorch environment, the SM90a CUDA toolkit and a compatible host compiler. The tested setup is listed in the [reproduction guide](docs/reproduce.md). Install PyTorch separately to match your CUDA environment. Work in a trusted, writable directory for the local compiler cache.

```bash
# Select an idle H200 on your machine.
export CUDA_VISIBLE_DEVICES=0
export PATH=/usr/local/cuda/bin:$PATH
python -m pip install --no-build-isolation --no-deps .
python -I -B examples/evolved_assign.py --shape 2 129 1025 128
python -m benchmarks.run warm --group main --limit 4
```

```python
import torch
from minicake.runtime import Session
from minicake_evolve.runtime import CalibratedAssign

assign = CalibratedAssign(Session(limit=4 << 20))
x = torch.randn((2, 129, 128), device="cuda", dtype=torch.bfloat16)
c = torch.randn((2, 1025, 128), device="cuda", dtype=torch.bfloat16)
out = torch.empty(x.shape[:2], device=x.device, dtype=torch.int32)
c_sq = assign.compute_norms(c)
labels = assign(x, c, c_sq=c_sq, out=out)
```

Inputs must be contiguous, finite and on the active CUDA device. Recompute `c_sq` after changing the centers, or omit it to compute norms inside the call. Reuse an instance in one host thread. The first call may invoke `nvcc`. Bind and warm prepared calls outside CUDA Graph capture, and keep their tensors, addresses and stream alive.

## What changed on H200

Speedups are equal-weight geometric means of paired timings. The two columns are independent H200 runs of the same frozen policy. The previous dispatcher is `KMeansAssign`. The opt-in dispatcher is `CalibratedAssign`.

| Experiment | Run A | Run B |
|---|---:|---:|
| Warm dynamic calls, 1,280 held-out shapes, previous / new | 1.0216× | 1.0211× |
| Warm gap to the fastest forced candidate, previous → new | 3.42% → 1.24% | 3.40% → 1.27% |
| CUDA Graph, 384 targeted shapes with K ≤ 128, previous / new | 1.1929× | 1.1922× |
| Explicit cold-L2 policy, 640 separate shapes, original / revised GPU span | 1.0345× | 1.0347× |
| 124 public workloads, H200 Triton helper / new, precomputed norms | 1.9888× | 1.9846× |
| Same workloads including both sets of norms and allocation | 1.3765× | 1.3752× |

![Counts of held-out shapes more than 10% slower than the best forced schedule dropped from 127 to 6 on A and from 129 to 8 on B.](docs/gaps.svg)

Each row of the plot counts shapes exceeding the indicated gap to the best forced candidate. The thresholds overlap. Run `python -m tools.plot --check` to verify the figure against the CSV.

The biggest general improvement came from estimating the cost of splitting the centers across blocks. The single-tile kernel helped graph replay on small K, with only about 0.25% improvement in warm dynamic calls there. Narrow, short-lived requests can regress because the initial planning cost is higher. The existing dispatcher remains available.

The Triton comparison is with a specific H200 benchmark helper. These are assignment results, with no claim about full K-Means convergence, an end-to-end model, or an official CAKE-vs-Mini-Cake comparison. The separate [shared-memory reproducer](upstream/h200_repro/README.md) documents failed launches outside the 124 public records. Failures receive no speedup credit.

## Scope and limits

- The measured feature widths are 16 through 512 in steps of 16. For the calibrated region, B ≤ 8, G = B × ceil(N/128) ≤ 1056, T = ceil(K/128) ≤ 64, and G × T ≤ 20000. The split workspace budget is capped at 4 MiB. Other hardware needs separate validation and calibration.
- `live` ranks dynamic launches, `graph` ranks prepared replay, and `cold` is restricted to K ≤ 128. The optional [device policy](examples/device_plan.py) borrows graph rankings above that bound for workloads known to have cold L2. It does not infer cache state.
- Exact bounded-integer tests include duplicate centers. On random BF16 values, near ties can change labels. See the numerical criterion and cold-start regressions in the [measurement notes](docs/reproduce.md).
- The package also contains centroid, CSR and segmented reduction work from earlier studies. The released calibration and headline measurements are specific to assignment. The project does not train or invoke an LLM.

## Source map

| Directory | Role |
|---|---|
| [minicake/core](minicake/core) | Typed roles, resources, transfers, waits, reuse and loops |
| [minicake/ops/assign](minicake/ops/assign) | Shape binding, split reduction, CUDA templates and lowering |
| [minicake/compiler](minicake/compiler) | Build identity, resource extraction and binary cache |
| [minicake_family](minicake_family) and [minicake_host](minicake_host) | Wide feature streams, original dispatcher and row norms |
| [minicake_evolve](minicake_evolve) | Calibrated models, single-tile lowering and runtime |
| [benchmarks](benchmarks) and [tools](tools) | Paired measurements, offline replay and model fitting |

## License

Mini Cake is released under [Apache-2.0](LICENSE). See [third-party references](THIRD_PARTY.md) for the upstream revisions and separately installed dependencies.
