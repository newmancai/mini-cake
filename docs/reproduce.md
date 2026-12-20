# Reproducing the H200 assignment experiments

Each layer below answers a different question. Start with the CPU replay to check published numbers. GPU measurements generate new samples and may vary with clocks, CPU scheduling and toolchain versions.

## 1. Check the released data without a GPU

From the repository root, use Python 3.10+ with assertions enabled. This part has no third-party Python dependencies.

```bash
python -m unittest discover -s tests -v
python -m tools.replay --check-plans
node tools/evolve-refit.cjs
```

The tests check IR round trips, negative examples, coverage across feature widths, timing records, independent screening and the external revision pin. The replay verifies data checksums, disjoint keys, candidate validity, both policies on 2,816 synthetic shapes and the graph screening budget. It recomputes speedups and gaps from the released per-row medians. The Node.js 22+ command fits the current price table from scratch. It does not use the evaluation timings or overwrite the table. To inspect the fit report, pass `--report` and redirect standard error to a local file.

The original test cohorts have been revealed. Use them for reproduction and regression. New claims of generalization require a newly held-out set.

## 2. Build and test the wheel

The measured environment used Linux, Python 3.12.3, NVIDIA H200 with 132 SMs, PyTorch 2.12.0+cu130, CUDA runtime 13.0, CUDA Toolkit 13.2, Triton 3.7.0 and CUPTI 13. Use a compatible glibc and C++17 toolchain. These are the versions tested. Other combinations have not been validated. Install CUDA-enabled PyTorch in your virtual environment first, then install the build tools if needed.

```bash
python -m pip install 'setuptools>=65' wheel
export PATH=/usr/local/cuda/bin:$PATH
export CUDA_VISIBLE_DEVICES=0
nvidia-smi
nvcc --version
ptxas --version
cuobjdump --version
g++ --version
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_properties(0))'
```

Choose a single idle H200, and replace the example device index accordingly. Use a fresh checkout or an empty output directory. Keep the code, compiler and on-disk cache under your control. The runtime compiles native libraries and loads them into the process. Do not import someone else's cache.

```bash
export SOURCE_DATE_EPOCH=1797724800
python -m pip wheel --no-build-isolation --no-index --no-deps -w dist .
python -I -B tools/evolve-wheel.py dist/minicake_h200-2026.12.20.4-py3-none-any.whl
python -m pip install --no-index --no-deps dist/minicake_h200-2026.12.20.4-py3-none-any.whl
python -I -B examples/evolved_assign.py --shape 2 129 1025 128
```

The wheel test extracts the **locally built** artifact into a temporary directory and checks that each package came from it. Expected totals are 32 widths, 224 general checks, 576 small-K checks and 22 rejected calls. The test covers graph capture, cross-stream guards, address changes, workspace limits and a legal out-of-calibration fallback. Never pass an untrusted archive. The wheel provides the runtime. Keep this checkout for the examples, benchmark scripts and summaries.

## 3. Warm calls and CUDA Graphs

Run benchmark commands from the source checkout. The tests do not install anything or fetch data. Start with a prefix. A partial run is only a smoke test.

```bash
python -m benchmarks.run warm --group main --limit 4 --output results/smoke.jsonl
python -m tools.score results/smoke.jsonl --partial
```

For full comparisons, choose fresh output names. Existing result files are never overwritten.

```bash
python -m benchmarks.run warm --group main --output results/main.jsonl
python -m benchmarks.run warm --group low --output results/low.jsonl
python -m benchmarks.run first --output results/first.jsonl
python -m tools.score results/main.jsonl
python -m tools.score results/low.jsonl
python -m tools.score results/first.jsonl
```

- `main` has 512 narrow and 768 wide shapes. `low` includes 384 shapes at K ≤ 128 and 128 adjacent controls. The measured actors are the original dispatcher, revised prices without the new family, and the complete revision. The dynamic path includes validation, address rebinding, scratch handling, descriptors and dispatch. Each batch alternates two independent tensor sets for 24 calls. Five randomized orders and their reversals produce ten batches per candidate.
- The graph experiment uses fixed addresses. It checks and captures every candidate independently and measures 16 samples with CUDA events. The reported winner is the best measured schedule in this particular legal pool. A ratio against it is not a hardware performance limit.
- `first` removes only the per-shape plan after prewarming compilation and data. It times 1 or 32 calls with three forward/reverse pairs. On narrow shapes the original/new ratios were about 0.82× and 0.967×. At this workload mix the new planner loses for short-lived invocations. It is opt-in.
- Labels on bounded integer data must match an FP64 reference exactly, including repeated centers and lowest-index ties. Floating inputs in the public and cold tests permit near ties. All labels must be in range. The allowed excess in squared distance divided by max(1, best squared distance) is 1e-5. An error beyond that threshold fails the experiment. Device comparisons additionally recompute discrepant reference and chosen distances directly on the CPU.

## 4. Screen on one seed, evaluate on another

```bash
python -m benchmarks.run screen --pool new --output results/new.jsonl
python -m benchmarks.run screen --pool old --output results/old.jsonl
python -m benchmarks.run screen --pool all --output results/all.jsonl
python -m tools.score results/main.jsonl --screen results/new.jsonl
python -m tools.score results/main.jsonl --screen results/old.jsonl
python -m tools.score results/main.jsonl --screen results/all.jsonl
```

The old and new shortlists use min(3, size of the original pool). The full screen runs all eligible candidates. Each screen uses six paired samples per candidate. The selected candidate is scored again using its independent 16-sample graph validation time in the warm file. The scorer checks the input index, seed, ranked list, timing order and winner before joining. A 3,810-trial shortlist versus 10,841 full trials yielded a gap of 0.176% / 0.165% for the new shortlist. Trial counts differ from logical calls and kernel launches because graphs repeat operations and split candidates run a merge.

The commands above share a warmed compilation cache. For an empty-cache comparison run each pool in a separate fresh, trusted checkout with no `.cache/minicake` directory. Use a new result name for the second run in each checkout to measure cache reuse. Compare runs with the same cache state. The JSON field `seconds` measures the measurement loop, including any builds in that loop. It excludes interpreter startup and the initial decision snapshot. Clock time on another host is expected to vary.

## 5. Check the public workloads against Triton

Use the [pinned FlashLib export](https://github.com/FlashML-org/flashlib/tree/033e0f3c43a59c18df69e55cda3a42e3e69640b3/cake_exports/kmeans) in a separate trusted checkout. The [reader](../benchmarks/reference.py) checks the exact bytes of the H200 comparator and the two input lists. Keep the checkout's LF endings. The comparator executes locally. The generated FlashLib kernels and their published speed ratios are not used as timings.

```bash
git clone https://github.com/FlashML-org/flashlib.git ../flashlib-reference
git -C ../flashlib-reference checkout --detach 033e0f3c43a59c18df69e55cda3a42e3e69640b3
export REF=../flashlib-reference
python -m benchmarks.run public --timing wall --flashlib "$REF" --output results/public-wall.jsonl
python -m benchmarks.run public --timing span --flashlib "$REF" --output results/public-span.jsonl
python -m tools.score results/public-wall.jsonl
python -m tools.score results/public-span.jsonl
```

The 124 records include 123 distinct shapes. Labels, seeds and order are reconstructed from the upstream metadata. The wall experiment times 10 calls per batch in 8 paired orders. In `assign`, both implementations receive precomputed norms and output buffers. In `refresh`, each recomputes center norms. In `raw`, both pay for explicit point and center norms and a fresh output allocation. That comparison deliberately charges point norms even though the argmin cancels them. None of these measurements includes centroid update or an entire model.

## 6. Measure an explicit GPU-span target

The CUPTI recorder requires CUDA 13 headers and `libcupti.so.13` under the virtual environment's `site-packages/nvidia/cu13/{include,lib}`. See [the build helper](../benchmarks/activity.py). Run without a competing profiler. The program stops on missing activity records. It does not substitute CUDA events for CUPTI.

```bash
for group in device k256 control public; do
    python -m benchmarks.run device --group "$group" --flashlib "$REF" --output "results/device-$group.jsonl"
    python -m tools.score "results/device-$group.jsonl"
done
```

Use `--reverse` on a second machine for the opposite per-shape order. The three synthetic groups can omit `--flashlib` to compare the two native policies only. The public group requires the external workload files.

The GPU timer runs ten warmups, then 16 samples with an eviction kernel touching four times the reported L2 capacity. It measures the first business kernel's start to the last one's completion, including any merge. Eviction time, host binding and host synchronization are excluded. Eviction is controlled input preparation, not an observed cache-hit metric. The public span experiment uses the ordinary live decision. The device experiment binds the [explicit alternate policy](../examples/device_plan.py). It does not detect the L2 state automatically.

There were 9 external launch failures on 640 device cases and 11 on 192 control cases. The K=256 group and the 124 public cases completed. Omit failed comparisons only from the ratio against that external implementation and preserve them in the count. See the [standalone boundary grid](../upstream/h200_repro/README.md). Six fresh shapes remained more than 5% slower than the original device policy on both H200s. The alternate route is workload dependent.

See [data definitions](../data/README.md), [the compiler design](scheduling.md) and [release verification](release.md).
