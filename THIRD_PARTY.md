# Provenance and third-party references

## SM120 post-generation study

Copyright (c) 2026 by FlashInfer team. The patch in [data/postcake](data/postcake/) contains excerpts and modifications of the Apache-2.0 [FlashInfer v0.7.6.post1 SM120a prefill sources](https://github.com/flashinfer-ai/flashinfer/tree/v0.7.6.post1/csrc/cake_dsv4/sm_120a). Mini Cake changed the single-cache four-tile gather for 64 and 128 heads. The [generator](benchmarks/postcake/build.py) also includes research variants adapted from the same sources. It retains the original file notices and marks modified output. The applicable license text is in [LICENSE](LICENSE).

The external [FlashInfer benchmark helper](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/benchmarks/bench_cake_sparse_mla_sm120_dsv4_nvfp4_prefill.py) and the official baseline are supplied separately by the user. FlashInfer and NVIDIA binaries are not redistributed. No upstream support or endorsement is implied.

## H200 inference and scheduling update

The optional inference experiments integrate [SGLang](https://github.com/sgl-project/sglang), [Transformers](https://github.com/huggingface/transformers), [Flash Linear Attention](https://github.com/fla-org/flash-linear-attention), [TileLang](https://github.com/tile-ai/tilelang), [Triton](https://github.com/triton-lang/triton), PyTorch and the NVIDIA CUDA toolkit as external dependencies under their respective licenses. The MoE experiment selects configuration parameters for SGLang's kernels. The Mini Cake Post template is an independent CUDA implementation. The package inventory is for reproducibility and grants no rights to dependency binaries.

The [GLM‑5.3‑Flash checkpoint](https://huggingface.co/zai-org/GLM-5.3-Flash) and its tokenizer must be obtained separately and are subject to the publisher's terms. The repository contains measurements from synthetic prompts, output token identifiers and aggregate kernel counters. No model shards, tokenizer, upstream model code or profiler captures are included. Fixture files describe experimental inputs and pin an external baseline by hash. All references to CAKE describe public evidence or independent experiments.

Mini Cake is an independent implementation. Its public source, documentation and locally derived numerical tables are provided under the [Apache License, Version 2.0](LICENSE).

- [CAKE: Compiler–Agent Co-Design for Frontier Kernel Evolution](https://arxiv.org/abs/2608.12629) describes the research direction. Figure 3 and Appendix B informed the representation. The cost features, splits, thresholds and measurement protocols in this repository are specific to this implementation.
- [FlashML-org/flashlib, revision 033e0f3](https://github.com/FlashML-org/flashlib/tree/033e0f3c43a59c18df69e55cda3a42e3e69640b3) is licensed under [Apache-2.0](https://github.com/FlashML-org/flashlib/blob/033e0f3c43a59c18df69e55cda3a42e3e69640b3/LICENSE). Its [K-Means export](https://github.com/FlashML-org/flashlib/tree/033e0f3c43a59c18df69e55cda3a42e3e69640b3/cake_exports/kmeans) informed the layout of the wide feature loop and the semantics of the norm calculation. Its H200 Triton helper is an optional external comparator. The 124 public benchmark inputs are reconstructed from the user's separate checkout. Public timing rows here contain this project's measurements indexed by the upstream order.
- The lower-level `Assign` adapter can import an installed FlashLib implementation on an explicitly requested fallback path. The calibrated native example does not require that package.
- [PyTorch](https://github.com/pytorch/pytorch/blob/main/LICENSE), [Triton](https://github.com/triton-lang/triton/blob/main/LICENSE), the [NVIDIA CUDA Toolkit](https://docs.nvidia.com/cuda/eula/index.html), [CUPTI](https://docs.nvidia.com/cupti/), [CCCL/CUB](https://github.com/NVIDIA/cccl) and host compilers are external dependencies. Their code, headers, libraries, binaries and documentation are not bundled. Install them under their own terms.

The package contains no upstream generated kernel archive, CUDA binaries, model weights, paper figures or upstream benchmark source. The scripts use public interfaces, PTX instruction names and independent generated inputs. The optional external comparator is loaded only after checking its pinned bytes. Use a trusted checkout and toolchain. No contributor or external project is represented as endorsing this work.

## Historical search trajectories

The [trajectories](trajectories/README.md) include Mini Cake's candidate submissions, generated code and measurements under the project license. The model and worker fields identify the recorded proposal generator. Historical source strings can contain invalid or incomplete CUDA. The audit reads them as data. No external benchmark implementations, private conversations, raw traces of individual requests or profiler binaries are distributed.

The ArgMax study selected contiguous windows of public length columns, constructed synthetic scores and computed aggregate statistics. The first two sources supplied the search inputs. Held-out windows included all three sources. The following original datasets retain their own terms.

- Pratyush Patel et al., [Splitwise](https://www.microsoft.com/en-us/research/publication/splitwise-efficient-generative-llm-inference-using-phase-splitting/), ISCA 2024. Microsoft [Azure LLM inference trace 2023](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md), [source license](https://github.com/Azure/AzurePublicDataset/blob/master/LICENSE). Conversation input lengths form P.
- Yuxin Wang et al., HPMLL, [BurstGPT](https://github.com/HPMLL/BurstGPT), KDD 2025, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Response lengths form Q.
- Ruoyu Qin et al., Moonshot AI and Tsinghua University, [Mooncake](https://www.usenix.org/conference/fast25/presentation/qin), FAST 2025. Held-out input lengths came from the [public release](https://github.com/kvcache-ai/Mooncake/blob/main/FAST25-release/README.md).
