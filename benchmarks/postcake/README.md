# SM120 Sparse MLA after CAKE code generation

[中文实验报告](../../data/postcake/README.zh-CN.md) · [Source patch](../../data/postcake/flashinfer-0.7.6.post1.patch) · [Replay results](../../data/postcake/replay.csv) · [Cold measurements](../../data/postcake/hold_export.csv)

This independent, source-guided study modifies FlashInfer **v0.7.6.post1** single-cache NVFP4 prefill kernels for H64 and H128, four tiles per CTA. The published patch preserves the original interface and index masks. It does not change decode, dual-cache kernels, smaller tiles, or dispatch. It leaves the installed library alone. No model, serving engine or production traffic is part of these tests.

The original IO warp fetches one row index per lane modulo 16. Lanes 0–15 can supply the payload addresses while lanes 16–31 supply the corresponding scale addresses. Selecting the source lane before shuffling saves one 64-bit pointer exchange per 16-byte copy, across 12 copy sites. The static SHFL count falls from 93 to 69 on the test build. Both versions use 168 registers per thread with no reported spill.

On one RTX 5090 the complete patched translation unit improved cold kernel throughput **1.88%** across eight K512 shapes. With graph replay and no forced cache eviction, K512 gained **1.31%** across 18 shape/profile combinations. One repeat-heavy K128 case lost **1.40%** in aggregate and lost on all six inputs. The separate, all-valid K512 specialization gained 2.25% in repeated replay when validity was guaranteed upstream. Checking the index minimum and synchronizing on every call instead gave **−15.53%** against the same original baseline. The scan is an explicit negative control. It checks only the lower bound on inputs already known to be in range. Never route arbitrary requests to the specialization.

## Audit archived results without a GPU

From the repository root, using Python 3.10 or later with assertions enabled, run

```bash
python -m benchmarks.postcake.audit
python -m benchmarks.postcake.review
```

The first command verifies per-input medians, output comparisons, held-out shapes, binary manifests and boundary tests. The second verifies both replay passes and reports relative throughput. The archive records raw timing samples and shape summaries. To rebuild the CSVs, add `--csv`. Sweep console output is provisional. Reported ratios use the median over inputs within each shape, followed by an equal-weight geometric mean of baseline time divided by candidate time.

## Reproduce on a single allocated RTX 5090

Tested with Linux, CUDA toolkit 13.0 including nvcc and CUPTI, Python 3.10, PyTorch 2.11.0+cu130 and FlashInfer 0.7.6.post1 with its matching dependencies. Start from a clean working directory at the repository root. Use your scheduler to expose exactly one allocated RTX 5090 via `CUDA_VISIBLE_DEVICES`. The public harness checks for one visible device. It does not select a host or device. The upstream dependencies are separate from this repository.

```bash
set -euo pipefail
: "${CUDA_VISIBLE_DEVICES:?select your allocated device}"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export PATH="$CUDA_HOME/bin:$PATH"
export FLASHINFER_CUDA_ARCH_LIST=12.0a
export POSTCAKE_BENCH="$PWD/.cache/postcake-bench.py"
mkdir -p .cache
curl -fL https://raw.githubusercontent.com/flashinfer-ai/flashinfer/v0.7.6.post1/benchmarks/bench_cake_sparse_mla_sm120_dsv4_nvfp4_prefill.py -o "$POSTCAKE_BENCH"
src=$(python -c 'from pathlib import Path; import flashinfer; print(Path(flashinfer.__file__).resolve().parent / "data/csrc/cake_dsv4/sm_120a")')
test ! -e results/postcake
python -m benchmarks.postcake.build "$src" stock genericroute routevalid routevalidearly
sha256sum results/postcake/{stock,genericroute,routevalid,routevalidearly}{64,128}.so > results/postcake/seal.txt
python -m benchmarks.postcake.bench hold_main stock genericroute routevalid routevalidearly
python -m benchmarks.postcake.stress build "$src"
python -m benchmarks.postcake.stress check
python -m benchmarks.postcake.bench hold_export routevalidearly exported stock genericroute
python -m benchmarks.postcake.audit results/postcake --csv
python -m benchmarks.postcake.stress pair "$src"
python -m benchmarks.postcake.replay
python -m benchmarks.postcake.replay --reverse
python -m benchmarks.postcake.review results/postcake --csv
```

The harness checks SHA-256 of the upstream helper before importing it. The generator checks both upstream source hashes. `stress build` builds the entire patched source with launch flags for the original cold shapes. `stress pair` builds both complete translation units with a common wrapper that takes grid order and Q eviction from the FlashInfer planner. The replay uses the same captured graph invocation interface on both sides and checks output and LSE against the installed CAKE backend before timing. For the standalone memory smoke test, after the cold build run

```bash
nvcc -O2 -std=c++17 -arch=sm_120 benchmarks/postcake/check.cu -ldl -o results/postcake/check
compute-sanitizer --tool memcheck --error-exitcode 73 results/postcake/check
```

## Inspect the change

Use `python -m benchmarks.postcake.export "$src" ./patched-sm120` to generate the two modified files in a new directory. Alternatively, run `git apply --check /absolute/path/to/flashinfer-0.7.6.post1.patch` in a clean FlashInfer v0.7.6.post1 source checkout. Only the mask-preserving change is included. The specialized kernel uses 32-bit offsets and assumes contiguous pages of 64 rows, 384 bytes per row, 2²⁰ rows, K512, D512, valid indices, no per-row lengths and no sink. Its minimal C ABI is for controlled test inputs only.

The [provenance notice](../../THIRD_PARTY.md) covers the generated CUDA snippets. The experiments were designed after reading the public implementation, without a blind agent search or upstream endorsement.
