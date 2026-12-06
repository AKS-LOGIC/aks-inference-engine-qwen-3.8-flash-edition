# The Fused Kernel: A Single-Kernel Inference Engine for Qwen3.8-Flash-Next on Blackwell

**Technical white paper**

| | |
| --- | --- |
| Project | AKS Inference Engine — Qwen3.8-Flash-Next Edition |
| Code | https://github.com/AKS-LOGIC/aks-inference-engine-qwen-3.8-flash-edition |
| Target model | Qwen3.8-Flash-Next (`Qwen4ExpForConditionalGeneration`) |
| Target hardware | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120a`) |
| Status | Architecture description and prior-art assessment. Reproducible performance evaluation in progress. |

## Abstract

Autoregressive language model inference at batch size one is limited by memory bandwidth and by the fixed cost of launching hundreds of GPU kernels per token. This paper describes the AKS Inference Engine, a single-purpose engine that runs Qwen3.8-Flash-Next inside one resident GPU kernel, which the project calls the fused kernel. The engine handles a hybrid model with linear attention, sparse attention, a 512-expert mixture-of-experts layer, a 28.8 GB n-gram table held in host memory, and a speculative draft model, all coordinated within a single kernel launch. The GPU stages are written in Rust and compiled to GPU assembly. Eleven groups of stage kernels carry machine-checked proofs in Lean 4. The engine is reported by its maintainer to reach over 200 tokens per second in single-stream decode on its target hardware; reproducible benchmark artifacts are not yet published. This paper describes the architecture, compares it with prior work, and separates measured claims from claims that remain to be measured.

## 1. Introduction

Each token a language model generates requires one pass through every layer. A conventional serving engine runs each mathematical operation as a separate GPU kernel, so one token triggers hundreds of launches. Every launch has a fixed cost, and between launches the GPU's memory system can sit idle. At small batch sizes, where the work per token is small, this overhead is a large share of total time.

Prior work showed that an entire model can run as one persistent GPU kernel, removing those boundaries. That work used Llama-1B, a dense transformer with uniform layers. This paper describes what happens when the same idea is applied to a model that is far less uniform:

- **Mixed layer types.** 36 of 48 layers use linear attention with a fixed-size state. 12 use sparse attention with a learned indexer.
- **Extreme expert sparsity.** Each layer routes each token to 10 of 512 experts, so the weights read depend on the token.
- **Off-GPU memory.** A 28.8 GB n-gram table does not fit alongside the weights and stays in host memory.
- **Speculative decoding.** A draft model runs alongside the main model.

The engine handles all four inside one kernel. Section 8 assesses which parts of this are new.

## 2. Target model and hardware

### 2.1 Model

| Property | Value |
| --- | --- |
| Layers | 48 (36 linear-attention, 12 sparse-attention) |
| Hidden size | 2,560 |
| Vocabulary | 248,320 |
| Routed experts per layer | 512, with 10 selected per token |
| Shared expert | 1 per layer |
| MoE intermediate size | 640 |
| Attention heads | 24 query heads, 2 key-value heads, head size 256 |
| Sparse indexer | 4 heads, up to 2,051 positions per token |
| Hyper-connections | 4 streams, rank 320 |
| N-gram table | 128 shards, 2,500,012 rows each, 160 columns |
| Native context | 262,144 tokens; supported up to 1,000,000 |

All values are defined in `crates/core/src/lib.rs`.

### 2.2 Weight formats

| Component | Format | Bytes on GPU |
| --- | --- | --- |
| Routed experts | NVFP4 (4-bit values, 8-bit block scales) | 65.71 GB |
| Dense projections, attention output, LM head, hyper-connections | MXFP8 (8-bit values, 8-bit block scales) | 5.29 GB |
| Embeddings and n-gram projections | BF16 | 1.43 GB |
| **Total resident on GPU** | | **73.77 GB** |
| Draft model | MXFP8 | 0.81 GB |

The n-gram table adds 28.80 GB in host memory.

### 2.3 Hardware

| Component | Value |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition |
| Compute capability | `sm_120a` |
| Streaming multiprocessors | 188 |
| Memory bandwidth used in planning | 1,792 GB/s |
| GPU memory | 97,887 MiB |
| Host memory | 60.1 GiB usable, of which 28.8 GB is pinned |

The engine refuses to start unless the GPU reports the expected power limit and clock settings, which keeps performance runs comparable across reboots.

## 3. Why one kernel

The engine's own accounting shows where time went before fusion. The fused decode walk for 48 layers passed through 694 synchronization barriers at an earlier stage of development. Structural fusion reduced this to 486, then to 195 for the served configuration. The verify pass fell from 793 barriers to 196, and the draft pass from 82 to 2.

Each barrier is a point where all thread blocks wait for the slowest one. Fewer barriers mean less waiting. These counts are enforced by compile-time assertions in `crates/engine/src/lib.rs`, so they cannot drift without a build failure.
## 4. Architecture

### 4.1 One program and one argument block

The host prepares a single 48 KB argument block before each launch. The block is divided into 96 windows of 64 words. Each stage of the model owns one window and reads its pointers, sizes and counters only from there. Decode occupies windows 0 to 36, prefill 37 to 63, and the draft model 64 to 95. A pairwise-disjointness property over these windows is checked by Kani.

On the GPU, 376 thread blocks stay resident for the whole forward pass: two per streaming multiprocessor. Each block runs 256 threads. The kernel is compiled with a limit of 128 registers per thread and is required to use zero stack bytes and zero register spills. The build script that produces the kernel assembly fails if any of these limits is exceeded.

### 4.2 Stages switch without leaving the kernel

The model is expressed as an ordered list of stages. A stage finishes its work, signals completion through a named barrier, and the next stage begins. A grid-wide barrier coordinates all thread blocks at the points where one stage's output must be complete before another stage reads it.

The number of grid barriers per decode step is 195. A conventional engine would instead launch a separate kernel for each operation and synchronize between each pair.

### 4.3 Mixture-of-experts inside the kernel

Each token selects 10 of 512 experts. The engine computes routing scores in the kernel, groups tokens by expert, and streams expert weights from GPU memory with hardware bulk copies into a ring of shared-memory buffers. The router builds a 512-bin histogram in shared memory and a two-level prefix sum to form the groups without leaving the kernel. The argument block carries a fixed split factor for the expert matrix products, chosen to keep the shared-memory footprint within budget while using the tensor cores.

### 4.4 Host memory for the n-gram table

The n-gram table is 28.8 GB and is kept in pinned host memory. The GPU reads individual rows over the PCIe bus as needed, and each token needs only a few rows. For prefill, where many rows are needed at once, the host gathers rows into a staging buffer using eight threads and copies double-buffered chunks to the GPU.

This frees GPU memory for weights. Keeping the whole table in GPU memory would leave no room for the 65.7 GB of expert weights.

### 4.5 Key-value storage and attention

The 12 sparse-attention layers use a learned indexer to select up to 2,051 earlier positions per token. Keys are stored as 8-bit values and values as 4-bit values, after a fixed rotation that preserves inner products. Each layer stores 804 bytes per position, and a page holds 512 tokens.

The 36 linear-attention layers use a gated delta rule that updates a per-head state matrix of fixed size for each token. Their cost per token is the same at position 100 and at position 900,000, which is what makes a million-token context practical on one GPU.

### 4.6 Speculative decoding in the same kernel

A small draft model proposes a block of tokens and the main model checks them all in one pass. Accepted tokens are kept and the rest are discarded, so one step can emit more than one token. The draft model is a five-layer network that reads hidden states from main-model layers 5, 15, 25, 35 and 45. It runs inside the same fused kernel as the main model, using the draft windows of the argument block. The verify pass checks up to eight rows at a time.

### 4.7 Multi-agent batching

Several conversations can share one decode step, up to the engine's configured agent limit, so that one weight read serves several sequences. The engine estimates the cost of each candidate schedule and chooses the one with the lowest predicted round time.

## 5. Implementation in Rust

The GPU kernels are written in Rust and compiled to GPU assembly with the `cuda-oxide` toolchain from NVIDIA's `cuda-rust` project. The compiled assembly is committed to the repository, so the engine builds without a Rust GPU toolchain.

The assembly exposes ten entry points: `fused_decode`, `fused_prefill`, `fused_verify`, `fused_draft`, `fused_draft_ctx`, `fused_spec_round`, `fused_batch_decode`, `fused_compose`, `fused_mixed`, and `fused_step_advance`. Each pairs a host-side argument builder with the same on-GPU program.

The engine is about 112,870 lines of Rust in the workspace crates and 147,805 lines in the GPU kernel crate.

## 6. Formal verification

Eleven groups of stage kernels carry proofs in Lean 4, discharged with no admitted goals and no `unsafe` blocks inside the verified bodies. The groups cover the smoke kernels, hyper-connections and trunk, the MoE tensor-memory ring, the MoE router and shared expert, sparse attention, the QSA projection and output stages, the linear-attention stages, the n-gram gather stages, the fused argument layout, the DFlash2 drafter, and the sampling and reduction leaves.

The engine also carries 50 Kani proofs, five TLA+ models, six Z3 modules, Miri checks, and Compute Sanitizer runs.

Two limits should be stated plainly. The proofs cover individual stage kernels, not the fused megakernel as a whole. And they cannot be reproduced from this repository alone, because they depend on the `oxide-proofs-preview` component of the `cuda-rust` project, which is not published here.
## 7. Performance

The maintainer reports single-stream decode at over 200 tokens per second on the target hardware. No reproducible benchmark artifacts are published with this paper, so this figure should be treated as a reported result rather than a measured one. Section 10 gives the commands needed to reproduce it.

The roofline explains why the number is plausible. Resident weights total 73.77 GB. Each token reads the dense weights once, plus the expert weights for 10 of 512 experts in each of 48 layers. At a planning bandwidth of 1,792 GB/s, the byte traffic per token sets an upper bound on the decode rate, and the engine's purpose is to approach that bound by removing launch and synchronization overhead.

## 8. Prior art and what is new

| Prior work | What it established |
| --- | --- |
| Hazy Research, "Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B" (2025) | Fusing an entire model into one persistent kernel, with large gains in memory-bandwidth utilization |
| Mirage Persistent Kernel (MPK) | Compiling a model's execution graph into a single persistent kernel |
| NVIDIA `cuda-rust` / `cuda-oxide` | Writing GPU kernels in Rust and compiling them to GPU assembly; the toolchain this engine builds on |
| EAGLE-3 | Multi-layer feature fusion for speculative decoding |
| DFlash | Block-diffusion drafting for speculative decoding |
| Qwen3-Next / Qwen3.5 model family | Hybrid linear attention with sparse mixture-of-experts and large n-gram embedding tables |

The fused-kernel idea itself is not new, and neither is speculative decoding inside a kernel. What appears specific to this engine is the combination:

- A fused kernel for a hybrid model with both linear and sparse attention, a 512-expert MoE, and a host-resident n-gram table, rather than a uniform dense transformer.
- A draft model running in the same kernel and argument block as the target model.
- A 28.8 GB n-gram table read from host memory from within the kernel, keeping GPU memory for weights.
- Machine-checked proofs for eleven groups of stage kernels in a production inference engine.

This assessment is based on a limited literature search. A full survey would be needed before any of these claims is treated as established novelty.

## 9. Limitations

- No published comparison against other engines on the same model and hardware.
- The proofs do not cover the fused megakernel as a whole.
- The kernels cannot be rebuilt from this repository alone.
- The engine targets one model on one GPU and has not been evaluated elsewhere.
- No third party has reproduced the reported performance.

## 10. Reproducibility and benchmark plan

Build and serve:

```
cargo build --release
./target/release/aksie start --model-file <tokenizer.json> --container <model.aksie>
```

Measure:

```
python3 tools/bench_decode.py --url http://127.0.0.1:8080
python3 tools/bench_41k.py --url http://127.0.0.1:8080 --prompt-tokens 40900 --max-tokens 128
```

Record for each run: the prompt set, decode tokens per second, time per output token, the speculative acceptance rate, the number of draft tokens proposed and accepted, and the barrier count reported by the engine.

The comparison table to fill in:

| Engine | Model | Quantization | Decode tok/s | TPOT (ms) | Acceptance rate | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| This engine | Qwen3.8-Flash-Next | NVFP4 + MXFP8 | TBD | TBD | TBD | Fused kernel |
| Baseline A | Qwen3.8-Flash-Next | TBD | TBD | TBD | TBD | TBD |
| Baseline B | Qwen3.8-Flash-Next | TBD | TBD | TBD | TBD | TBD |

## 11. Conclusion

This paper described a single-kernel inference engine for a hybrid, sparsely activated model with host-resident memory and in-kernel speculative decoding. The architecture removes kernel-launch and synchronization overhead for a model whose layers are not uniform. The reported decode speed is over 200 tokens per second. The claims that need measurement, and the claims that need a wider literature search, are identified above.

## References

References are given by name. Consult the original publications for full details.

- Hazy Research, "Look Ma, No Bubbles! Designing a Low-Latency Megakernel for Llama-1B", 2025.
- Mirage Persistent Kernel (MPK), project repository.
- NVIDIA, `cuda-rust` and `cuda-oxide`, project repository and documentation.
- EAGLE-3, speculative decoding, original publication.
- DFlash, block-diffusion speculative decoding, original publication.
- Qwen3-Next and Qwen3.5, model cards and technical reports.
