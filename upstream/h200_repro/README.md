# H200 BF16 assignment benchmark · shared memory at the N=65536 boundary

This is an independent reproducer for the [configuration selector](https://github.com/FlashML-org/flashlib/blob/033e0f3c43a59c18df69e55cda3a42e3e69640b3/cake_exports/kmeans/benchmarks/flash_kmeans_triton_h200.py#L20-L78) and [launch](https://github.com/FlashML-org/flashlib/blob/033e0f3c43a59c18df69e55cda3a42e3e69640b3/cake_exports/kmeans/benchmarks/flash_kmeans_triton_h200.py#L131-L143) in a pinned FlashLib **benchmark helper**. It requires neither Mini Cake nor a change to FlashLib. It does not test the generated CAKE kernel.

## Run

On a 132-SM NVIDIA H200, select an idle GPU. We used PyTorch 2.12.0+cu130, CUDA runtime 13.0 and Triton 3.7.0. Use a trusted checkout of [FlashLib at 033e0f3](https://github.com/FlashML-org/flashlib/tree/033e0f3c43a59c18df69e55cda3a42e3e69640b3) and the same Python environment as the benchmark.

```bash
# Start in the FlashLib checkout. Adjust the GPU index and the path to this script.
CUDA_VISIBLE_DEVICES=0 python -I -B /path/to/probe.py \
    --baseline cake_exports/kmeans/benchmarks/flash_kmeans_triton_h200.py > results.json
python -c 'import json; r=json.load(open("results.json")); print(len(r["rows"]), r["failed"], r["wrong"])'
```

The script checks SHA-256 `b451fbba737458dc235bff2af026c666e2782e05e84b530dbcf3d2e54d436596` before importing the helper. It generates bounded integer BF16 inputs with duplicate centers and compares all returned labels against a chunked FP64 calculation. It records Triton resource exceptions separately. A label mismatch or another exception fails the run. A later version that handles these shapes may have a different count.

## What to look for

Each of two H200s returned `40 6 0`. The 34 successful cases matched the reference exactly. Dimensions are batch, point count, center count and feature width.

| B | N | K | D | Observed result |
|---:|---:|---:|---:|---|
| 1 | 65536 | 65 | 272 | 262144 bytes requested, 232448 available |
| 1 | 65535 | 65 | 272 | OK |
| 1 | 65536 | 64 | 272 | OK |
| 1 | 65536 | 65 | 256 | OK |
| 1 | 65536 | 65 | 496 | Same resource error |
| 1 | 65536 | 65 | 512 | OK |

At the first row the helper selects `BLOCK_N=128`, `BLOCK_K=64`, `D_PAD=512`, four warps and two stages. At D=512 the reported configuration uses eight warps and one stage. See [all 40 combinations](boundary.csv), [run A](run-a.json) and [run B](run-b.json). The two reports coincide because shapes, seeds, configuration and outcomes are deterministic and no timings or host identifiers are recorded.

Among 3,456 earlier distinct synthetic shapes, all [61 observed resource failures](observed_failures.csv) satisfied `N >= 65536 and K > 64 and 256 < D < 512`. No successful shape in that sample satisfied the same predicate. This is a post-hoc description. The grid above was selected to probe it, and does not prove a universal rule. The 124 public benchmark records completed on both devices. Failed launches are excluded from speed comparisons and never counted as wins. No change to the benchmark is proposed here.
