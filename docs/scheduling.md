# How the dispatcher chooses a program

## What came from the public record

The [CAKE paper](https://arxiv.org/html/2608.12629v1) describes a compiler and agent working together. Figure 3 and Appendix B motivate explicit roles, the hardware resources they use, and synchronization. The public [FlashLib export](https://github.com/FlashML-org/flashlib/pull/18) shows a compact set of schedules chosen by input buckets. These sources motivate the engineering questions below.

The Python types, verifier rules, SM90a lowering, local model features, cross-validation, shape partition, timing protocol and optional device policy are specific to Mini Cake. There is no claim of reproducing an unpublished IR schema, optimizer, agent trajectory or end-to-end result. The code can be used by a separate search agent through normal Python APIs.

## Inspect a schedule on a CPU

```python
from dataclasses import replace
from minicake import Finding, verify, lower
from minicake.ops import assign

schedule = assign.tma(2)
for shape in [(1, 128, 128, 64), (2, 129, 1025, 128)]:
    program = assign.bind(schedule, shape, parts=1)
    info = verify(program)
    print(info["slices"], info["workspace"], lower(program).digest[:9])

# Remove an acquire operation and inspect the first rejected use.
body = tuple(op for op in schedule.loop.body if op.kind != "mbarrier.wait")
broken = replace(schedule, loop=replace(schedule.loop, body=body))
try:
    verify(assign.bind(broken, (2, 129, 1025, 128)))
except Finding as error:
    print(error.dump())
```

The single schedule covers one and nine centroid tiles in the two examples. The emitted modules can differ because binding determines layout, width and tail handling. The broken schedule is rejected before invoking a toolchain. The first failing use is the consumer fence, reported with code `PROXY`. The structured record includes a location, detail and status.

The [typed nodes](../minicake/core/ir.py) describe role membership, storage pools, data views, fragments, pipeline depths and barrier participants. [Loop checking](../minicake/core/loop.py) and [verification](../minicake/core/verifier.py) reason about the supported copy and matrix operations. This is a constrained language. Passing the verifier does not prove arbitrary CUDA code correct. Numerical checks, memory diagnostics and measured execution remain separate steps.

## Map inputs to candidates

The task is to choose, for each row of X, the smallest center index attaining the minimum squared Euclidean distance. The score drops the point norm shared by all centers. Ties are resolved in favor of the lower index. Inputs X and C have shapes [B,N,D] and [B,K,D]. Center norms and outputs have shapes [B,K] and [B,N].

| Family | Applicable shape | Data movement |
|---|---|---|
| `cp` | D ≤ 128 | Asynchronous copies into shared storage |
| `tma2`, `tma3` | D ≤ 128 | Two- or three-stage tensor memory accelerator pipeline |
| `slab2`, `slab3` | D > 128 | Stream points and centers in 64-column feature slabs |
| `one` | K ≤ 128 | One 64-point block tile and a physical center bucket of 64 or 128 |

All widths are positive multiples of 16 up to 512. A suffix such as `/4` partitions the **center tiles** among four producers. Each partial produces a score and an index, so a split with P parts needs 8 × B × N × P temporary bytes and a second reduction launch. One part uses no split workspace. Each part must have at least one centroid tile. The candidate set uses P in {1,2,4,8}, capped by the caller's budget and 4 MiB. The `one` family always has one part.

The calibrated domain requires a 132-SM H200 and B ≤ 8. With G = B × ceil(N/128) and T = ceil(K/128), the bounds are G ≤ 1056, T ≤ 64 and G × T ≤ 20000. A legal shape outside the price table can use an earlier fallback. An invalid shape still fails verification. An explicit out-of-domain `cold` request fails.

## How the prices are learned

[Calibration](../data/README.md) provides per-candidate medians. [Fitting](../tools/evolve-fit.cjs) uses nonnegative weighted least squares. The basis candidates describe work across waves, the longest and average partitions, tail inefficiency, launch and partial-result costs. We compare weighting by inverse time and inverse squared time. Four folds group identical (G,T,D) keys together. The selection criterion uses held-out fold time relative to the best measured candidate on the same input. The evaluation CSV files are never used by the fit.

[Model selection](../tools/evolve-refit.cjs) rejects a fit lacking a strictly positive lower bound for each supported bucket. A score can be positive because of a constant, at least one tile, or the minimum nonempty share of a wave. This prevents nonpositive estimates without clamping extrapolations. It gives no guarantee about the accuracy of the ranking.

The `graph` model uses replay timings. The `live` model also accounts for host launch costs and distinguishes copy, tensor-map and split ABIs. The `cold` model uses measured device spans on K ≤ 128. The separate [device example](../examples/device_plan.py) uses this last model on small K and borrows the graph ordering above that bound. It runs an ordinary launch and takes no measurements to infer cache state.

## Read a decision

```python
from minicake_evolve.pricing import rank

for mode in ("live", "graph"):
    top = rank((2, 129, 1025, 128), 132, "NVIDIA H200", mode=mode)[0]
    print(mode, top.code, round(top.us, 3), top.workspace, top.launches)
    print(top.components)
```

The fitted table chooses `cp/8` for dynamic calls and `tma3/8` for graph replay here. Both require 16,512 temporary bytes and two launches. The predicted values, 17.197 and 5.611 microseconds, describe **different timing scopes**. Comparing those two predictions does not measure a speedup. The component list sums to `model_us`, before any host transform. The final score is `us`.

For a search experiment, keep the program family, input contract, correctness gate and timing scope fixed. Compare explicit candidates with `rank`. Select from a screening run, then evaluate that choice on independent measurements. See the [reproduction protocol](reproduce.md). When adding a verifier rule or cost feature, keep these released shapes as regression tests and reserve a separate, unseen cohort for a new generalization claim.
