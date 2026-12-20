# Data dictionary

The released files contain numerical summaries from independent H200 experiments. Each file has a checksum in [the replay program](../tools/replay.py). All timings are in microseconds unless indicated. Read this directory with `python -m tools.replay --check-plans` from the project root. This only needs the Python standard library.

## Calibration inputs

[calibration.json](calibration.json) contains 5,888 rows, each shaped as follows.

```text
[[B, N, K, D], [[candidate, graph_us, live_us, cold_span_us_or_null], ...]]
```

Each of the 46,010 candidate measurements is a median for one forced schedule on run A. The calibration combines 5,120 initial shapes with 768 additional shapes. For the 204 initial shapes at K ≤ 128 the extended measurement supersedes the first pass. A set of 972 shapes has a measured cold span, comprising 780 shapes with K ≤ 128 and 192 neighboring controls. Only the 780 contribute to the bounded cold fit. Null denotes an unmeasured value.

[cohorts.json](cohorts.json) stores synthetic inputs as `[B,N,K,D,seed]`, in evaluation order. None shares a (G,T,D) key with the calibration or another evaluation shape. Here G = B × ceil(N/128) and T = ceil(K/128). These cohorts are now public regression cases.

| Name | Size | Use |
|---|---:|---|
| main | 1,280 | Warm dynamic and replay evaluation, plan misses and screening |
| low | 512 | 384 cases at K ≤ 128 and 128 adjacent cases at K from 129 through 320 |
| device | 640 | Follow-up cold-L2 policy on fresh inputs |
| k256 | 192 | Targeted K = 256 device comparison |
| control | 192 | K ≤ 128, same reference and device selection |

Warm measurements alternate the seed in the file with seed + 1. The screening seed is 39,453,010 + index and the plan-miss seed is 64,710,000 + 2 × index. The cold experiment reuses its seed for both integer and Gaussian input construction. Public cases are indexed by the pinned [FlashLib order](https://github.com/FlashML-org/flashlib/blob/033e0f3c43a59c18df69e55cda3a42e3e69640b3/cake_exports/kmeans/benchmarks/expected_routes.json). Use [the reader](../benchmarks/reference.py) on a separate checkout to reconstruct the 124 records, including the two distinct seeds for one repeated shape. No external timing values from that checkout are used as Mini Cake measurements.

## Results

The three CSVs report the original frozen experiment. [replication.json](replication.json) contains independent remeasurements summarized by run, experiment and group. Its speed fields are geometric means of paired ratios, gap fields are timing ratios to the measured best before subtracting one, and fields ending in `_us` are medians. Screen entries also include elapsed seconds, calls, launches, candidate counts and the number more than 10% above the validation best. See [release verification](../docs/release.md).

The first three CSV fields form a unique key within each file. `run` is A or B, `cohort` is the group name, and `index` is zero based. Join to the input array by cohort and index. There are no machine identifiers, input tensors, profiler traces or compiled libraries in these tables.

- [warm.csv](warm.csv) has 3,584 rows. `plan_*_us` measures rebuilding a decision outside the warmed path. `live` includes the dynamic API and rotates tensor addresses. `graph` uses replay timing at fixed addresses. The `best` fields select the fastest measured forced candidate in each scope. `screen_new` is the winner of an independent trial and `screen_new_us` is its validation time. `call_1_*` and `call_32_*` are per-call microseconds after clearing the shape plan and retaining compiled code. Screening and first-call fields are empty on the low cohort.
- [device.csv](device.csv) has 2,296 rows. `ref` uses the explicit cold fit at K ≤ 128 and the live ranking otherwise, subject to domain checks. `device` uses the alternate device policy. `optimal` identifies the fastest forced schedule in this experiment. `binding_us` is the separately measured host setup. `different` counts label disagreements and `relative_loss` is the maximum excess in squared distance normalized by max(1, best squared distance). `OutOfResources` means the external comparison could not launch and `triton_us` is blank.
- [public.csv](public.csv) has 248 rows. `code` is the dynamic route. `wall_assign` precomputes both sets of norms. `wall_refresh` charges center norm refresh. `wall_raw` charges both norm calculations and output allocation. `span_assign` measures this same dynamic choice after cache eviction. The alternate explicit device choice is recorded separately in device.csv.

For a speed ratio divide the reference implementation's time by the candidate under test on each row, then take the geometric mean. Values below one indicate a slowdown. For a gap divide measured time by the fastest forced time, take the geometric mean and subtract one. Noise and the call path can make an individual dynamic ratio slightly below one. Never turn a failed external launch into a timing sample. See [the protocol](../docs/reproduce.md) for commands and limitations.
