# Release verification · 2026.12.20.4

The [main results](../README.md) describe the original frozen evaluation. This page reports a **second execution of the public source** on two 132-SM H200s. Both runs reuse the same input groups and price tables. The repetition tests packaging and measurement reproducibility. It provides no additional unseen shapes.

The [replication data](../data/replication.json) contain numerical aggregates produced by [independent scoring](../tools/score.py). The file has no node names, command output or original profiler traces. Run the commands in [the reproduction guide](reproduce.md) to collect and score your own samples.

## Dynamic and prepared launches

| Measure | Run A | Run B |
|---|---:|---:|
| Warm dynamic calls, previous / calibrated, 1,280 inputs | 1.0214× | 1.0207× |
| Dynamic gap to fastest forced candidate | 3.43% → 1.26% | 3.36% → 1.26% |
| Shapes more than 10% slower than that candidate | 130 → 5 | 130 → 7 |
| Shapes where the new dynamic call won | 860 / 1,280 | 798 / 1,280 |
| Median dynamic time minus the forced time for the same route | 0.063 µs | 0.070 µs |
| Median time to compute a new decision | 103.18 µs | 102.12 µs |
| Small K, graph replay, 384 inputs | 1.1916× | 1.1933× |
| Same small K inputs, dynamic | 1.0026× | 1.0015× |
| Narrow features, first call after removing the plan | 0.8175× | 0.8187× |
| Narrow features, 32 calls after removing the plan | 0.9673× | 0.9674× |

The dynamic-minus-forced number is a paired difference with measurement noise. It excludes replanning. Both runs lost on the first call of every narrow-feature input in the 512-row subset. Long-lived shape reuse and first-use latency need separate decisions.

## Equal screening budgets

Each column pair reports runs A and B. A new empty cache was used for each pool. The same pool then ran with its own previously compiled binaries. The time covers the measurement loop, including builds and the repeated ranking. The independent scoring pass is excluded. Each winner was judged on a separate seed and an independent graph sweep.

| Pool | Trials per run | Empty cache, seconds | Reused cache, seconds | Empty-cache winner gap | Reused-cache winner gap |
|---|---:|---:|---:|---:|---:|
| Previous shortlist | 3,810 | 87.86 / 88.46 | 12.84 / 12.87 | 1.023% / 1.037% | 1.017% / 1.024% |
| Calibrated shortlist | 3,810 | 92.26 / 92.77 | 12.92 / 12.94 | 0.166% / 0.165% | 0.155% / 0.172% |
| Entire candidate pool | 10,841 | 117.95 / 118.42 | 38.60 / 38.71 | 0.063% / 0.062% | 0.058% / 0.075% |

The two shortlists have the same trial budget. The calibrated one improves selection accuracy and pays about four additional seconds from an empty cache. Its 255,585 logical calls caused 457,722 kernel launches, including merges. The complete search used 732,434 calls and 1,245,470 launches. Even an exhaustive trial can select a different winner than the independent measurement, which explains its nonzero gap.

## Cold L2 and the external comparison

| Measure | Run A | Run B |
|---|---:|---:|
| Original / explicit device policy, 640 inputs | 1.0335× | 1.0327× |
| Same ratio at K = 256, 192 inputs | 1.2355× | 1.2351× |
| Same ratio at K ≤ 128, 192 controls | 1.0010× | 1.0006× |
| Median binding time on the 640 inputs, excluded from device span | 269.66 µs | 270.51 µs |
| Public workloads, precomputed norms, Triton / dynamic wall | 1.9786× | 1.9670× |
| Public workloads, both norms and allocation, Triton / dynamic wall | 1.3612× | 1.3712× |
| Public workloads, Triton / dynamic device span | 2.2943× | 2.2867× |
| Public workloads, Triton / explicit device span | 2.4057× | 2.4181× |

On each run the dynamic plan won all 124 public wall comparisons and 118 public cold-span comparisons. Explicit device binding won all 124 cold-span comparisons. On the separate synthetic device cohort, 9 of 640 Triton launches exceeded the shared-memory limit. The device policy beat the external implementation on 628 of the remaining 631. The small-K control had 11 such failures and 158 / 157 wins on the 181 valid records. No failed launch contributes to a speedup.

## Build verification

The two Linux builds used Python 3.12.3, pip 24.0, setuptools 81.0.0 and `SOURCE_DATE_EPOCH=1797724800`. Both produced the same wheel from the [original release tree](https://github.com/newmancai/mini-cake/tree/d4ad894539b78446b6e5a4373ae13b5936eb020a). Use that revision for the hash below. Later changes to the README also change the wheel metadata.

```text
2b69ea64f6fb658010181a8208f6921243e5378e023e74a8f8fa6c8b0f05b789  minicake_h200-2026.12.20.4-py3-none-any.whl
```

The wheel contains 86 package files, including 23 CUDA templates and headers, and the Apache license. The assignment kernel sources, dispatch tables and executable logic match those used for the measurements. Release preparation changed packaging metadata, two module descriptions and whitespace on one blank line in the separate CSR template. Wheel bytes may vary with packaging tools.

The isolated test exercises 32 feature widths, 224 general checks, 576 small-K checks and 22 rejected calls on each device. For the optional weighted CSR path, run `python -I -B examples/check_csr.py` with the wheel installed. It compares direct and packed reductions with an FP64 CPU result, tests empty rows and validates the bound topology after the caller changes its original index tensor.
