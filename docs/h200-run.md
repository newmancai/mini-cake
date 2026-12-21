# H200 experiment guide

[Results and limitations in Chinese](h200.zh-CN.md) · [Original Assign reproduction](reproduce.md)

The source release is 2026.12.21.2. The numerical observations were made on the original Linux H200 working tree. This distribution renames machines to runA and runB, removes connection details, and updates public paths and the EQ1 lock. No new run on the published checkout is implied.

## Replay without GPU access

Use Python 3.10 or newer from the root of a source checkout, with assertions enabled. The standard library is sufficient.

```bash
python -B -m unittest discover -s tests -q
python -B -m minicake_evolve.eq_search
python -B -m tests.flash_report
python -B -m minicake_sgl.validate data/sglang
python -B -m tests.sgl_report
```

The EQ1 command reports the archived ranking if the compiler or source differs. The new release retains the public calibration guard header. We verified that its executable body matches the original, then pinned the public file hash and regenerated the EQ1 scope and lock digest with anonymous run labels. Tool binary checks remain in force. The public model and timing rows are unchanged.

## FP8 SGLang service

Use a dedicated Linux host, four idle H200 GPUs on the same node, Python 3.12, CUDA toolkit 13.2 with NVCC, cuobjdump, g++, Python headers and a compatible NVIDIA driver. Provide a local, trusted [GLM‑5.3‑Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) checkpoint under its own terms. Weights and GPU binaries are excluded. The measured system used driver 610.57.04 and SGLang 1.0.1. Its wheel warned that its tested CUDA version is 13.4 while the installed Torch 2.15.0+cu132 uses 13.2. This is one tested deployment, with no general compatibility guarantee. The [package snapshot](../data/sglang/packages.txt) is an inventory. The CPython 3.12 x86-64 SGLang wheel used here had SHA-256 `5afc54852b2842395dbac8ab3ac5fb8f87442a1ce0d2dac2accb1009c8d6ab15`.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --only-binary=:all: sglang==1.0.1
python -m pip check
export MC_WEIGHTS=/path/to/local/GLM-5.3-Flash
export W="$MC_WEIGHTS"
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export CPATH=/usr/include/python3.12:/usr/include
export TORCH_CUDA_ARCH_LIST=9.0
export SGLANG_JIT_DEEPGEMM_PRECOMPILE=0
export HF_HUB_OFFLINE=1
```

Compare actual installed versions to the snapshot. Use a fresh directory for runtime plans and results. From the source root, calibrate on **one free card** before enabling a replacement. The two MoE runs write local configuration directories. The extension expects the first run's moe.json. A local single-card test also replays the opt-in Post hook on new buffers.

```bash
export PYTHONPATH="$PWD"
export CUDA_VISIBLE_DEVICES=0
python tests/sgl_post.py
python tests/sgl_post.py --wide
MC_SGL_POST="$PWD/wide.json" PYTHONPATH="$PWD/sgl_hook:$PWD" python tests/sgl_hook.py
python tests/sgl_moe.py
python tests/sgl_moe.py --extend
python -m minicake_sgl.validate . moe_multi
unset PYTHONPATH
```

Use separate server and client shells with the same environment and checkout. The local port defaults to 31953. The server checks for four idle H200 cards and only binds to loopback. Use a new local admin secret in both shells when profiling. Supply it via a private environment and keep it out of logs, commands and Git. Regular generation requires no profiling access.

```bash
CUDA_VISIBLE_DEVICES=0,1,2,3 bash sgl_mode.sh native
```

The available modes are native, post, moe and both. Start one at a time. The Post adapter runs through an isolated Python import hook scoped to this server process tree and a single SGLang module. It verifies versions, generated source and SASS, uses measured input sizes, and delegates unsupported inputs to SGLang. Inspect MC_READY and MC_ROUTE in the local logs and verify actual execution in a GPU trace. The original SGLang installation stays unchanged. The MoE mode loads the local configuration via SGLANG_MOE_CONFIG_DIR. Run native first. Repeat after changing toolchain, weights or device.

```bash
source .venv/bin/activate
export W=/path/to/local/GLM-5.3-Flash
python tests/sgl_bench.py stock
python tests/sgl_bench.py stock2
```

Stop your server with Ctrl-C and wait for GPU release between stages. Repeat those two commands with the matching labels.

| Mode | Timing labels | Independent profile labels |
|---|---|---|
| native | stock, stock2 | none |
| post | opt, opt2 | opt, optlong |
| native restart | back, back2 | back, backlong |
| moe | tune, tune2 | tune, tunelong |

When a local admin secret has been configured, run the following after timing, substituting the correct label. Profiling requires the SGLang admin environment variable `SGLANG_ADMIN_API_KEY` and working CUPTI. Avoid any other requests during the experiment. The test flushes the server cache, so use a dedicated test instance.

```bash
python tests/sgl_bench.py opt --profile 1 29 12
python tests/sgl_trace.py opt
python tests/sgl_bench.py optlong --profile 1 3072 3
python tests/sgl_trace.py optlong
```

The published summary reads data/sglang. To analyze fresh results without editing the archive, run `python -c 'from pathlib import Path; from tests import sgl_report as r; r.ROOT=Path.cwd(); r.main(list(r.LABELS))'` from the directory with all four stages. The JSON files include per-request timing and synthetic token IDs. Released GPU summaries keep each rank's total and selected kernel counters. CUDA activity intervals can overlap. No original profiler trace, external traffic, server logs, model output text or access secrets are distributed. The optional combined mode has no complete archived run here.

## Separate Transformers experiment

Use a separate Python 3.12 checkout with Torch 2.12.0+cu130, Triton 3.7.0, CUPTI, and [requirements-flash.txt](../requirements-flash.txt). Checkpoint layout hashes are in [glm.py](../minicake_kda/glm.py). Set MC_WEIGHTS as above. With a free GPU run `python -m tests.flash_kda`, `python -m tests.flash_mix` and `python -m tests.flash_inductor` in order. Use a clean checkout to avoid stale JSON. Then run `CUDA_VISIBLE_DEVICES=0,1 python -m tests.flash_model 5` followed by `CUDA_VISIBLE_DEVICES=0,1,2,3,4,5 python -m tests.flash_model 45`. The inference entry point is `python -m minicake_kda.infer --prompt "What is 7 times 8?"` on the same six cards. This path uses sequential layer placement and a BF16 load conversion. Its mHC normalization is distinct from SGLang's standalone Post path.

## Assign experiments

[Candidate tables](../data/assign/) cover P0, EQ1, MC1 and MC2. The P0 pool includes grouped copy schedules. EQ1 checks candidate equivalence before compilation. MC1 retained a cross-split collision and must be excluded from independent validation. MC2 corrects the split.

The fresh-study drivers are for a matched pair of workspaces. Use one free H200 per workspace, the original [build environment](reproduce.md), and set MC_RUN to runA or runB. Leave CPATH, CPLUS_INCLUDE_PATH, LIBRARY_PATH and NVCC overrides unset for the pinned EQ1 scope. A different toolchain requires new verification. Use `python -m tools.assign_inputs` on identical clean source trees to stamp study manifests. Run `python -m tests.cake_reference` to fetch only the hash-pinned independent comparator if needed. Stages write to results and refuse to overwrite old trials.

| Experiment | First stage | Synchronize before testing | Following stages in order |
|---|---|---|---|
| P0 | tests.p0_run fit | tests.p0_freeze --write | top, all, confirm |
| EQ1 | tests.eq_run fit | tests.eq_freeze --write | top, raw, plain, unique, confirm |
| MC1 | tests.mc_run probe | tests.mc_freeze --write | search, confirm |
| MC2 | tests.mc2_run probe | tests.mc2_freeze --write | search, confirm |

Invoke each entry with python -m. At the synchronization step collect both fit.json or probe.json files under evidence/{p0,eq1,mc1,mc2}/{runA,runB}/ on one coordinator. Run the listed freeze module and distribute the resulting frozen.json for P0 or lock.json for the others to the two results subdirectories named p0, eq, mc1 and mc2 respectively. Keep the original fit and probe records for the later experiments. MC2 uses the earlier study data. Source manifests and local hardware logs are private run artifacts. Never use the measurement tables as new calibration observations.
