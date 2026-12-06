# AKS Inference Engine — Qwen3.8-Flash-Next Edition

A single-purpose LLM inference engine built for **speed**. It serves
Qwen3.8-Flash-Next on a workstation-class NVIDIA Blackwell GPU and reaches
**200+ tokens per second** during single-stream decode.

The engine is written in Rust, including its GPU kernels, and targets exactly
one model on exactly one GPU. Every layer of the model runs inside one resident
GPU kernel, which this project calls the **fused kernel**.

## Performance

| Metric | Result |
| --- | --- |
| Decode throughput | 200+ tok/s (single stream) |
| Target GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition |
| GPU architecture | `sm_120a`, 188 SMs |
| Served context | 262,144 tokens (up to 1,000,000) |

Throughput comes from three things: keeping the whole model resident on the GPU,
launching one kernel instead of hundreds, and speculatively decoding several
tokens per step.

## Hardware

This engine is written against specific hardware and will not run elsewhere
without porting work.

| Component | Requirement |
| --- | --- |
| GPU | NVIDIA RTX PRO 6000 Blackwell Workstation Edition (`sm_120a`, 96 GB) |
| Host memory | 60 GB usable; about 28.8 GB is pinned for the n-gram table |
| CUDA | 13.x toolkit for building the auxiliary kernels |
| Rust | 2024 edition; the GPU kernels build with Rust 1.99.1 |

The kernels use Blackwell-specific instructions, including block-scaled matrix
multiply for FP4 and FP8, 256-bit vector loads, and bulk asynchronous copies.

## The fused kernel

A conventional inference engine launches a separate GPU kernel for every
operation in every layer. For this model that would be hundreds of launches per
token, and each launch adds fixed overhead.

This engine takes a different route. The model's 48 layers are expressed as a
single program of ordered stages that share one block of GPU shared memory. The
GPU switches between stages with in-kernel barriers instead of returning to the
host, so one launch carries a token through the whole model.

- **One argument block.** Every stage reads its pointers and sizes from one
  48 KB block that the host writes before each launch.
- **No register spills.** The kernel is held to at most 128 registers per thread
  and zero stack usage, so nothing is spilled to slower memory.
- **Separate entry points per phase.** `fused_decode`, `fused_prefill`,
  `fused_verify`, `fused_draft`, and `fused_spec_round` each pair a host-side
  argument builder with the same on-GPU program.
- **Written in Rust.** The kernels are Rust source compiled to GPU assembly.

## Model and weight formats

| Part of the model | Format |
| --- | --- |
| 512 routed experts | NVFP4 (4-bit) with block scales |
| Dense projections | MXFP8 (8-bit) with block scales |
| Embeddings and PLE projections | BF16 |

Weights are loaded from a single `.aksie` container that is memory-mapped at
startup. A repacking tool converts Hugging Face safetensors into this format.

## Speculative decoding

A small draft model proposes several tokens and the main model checks them all in
one pass. Accepted tokens are kept and the rest are discarded, so one step can
emit more than one token. The draft model runs inside the same fused kernel as
the main model.

## Long-context handling

- **KV cache.** Keys are stored as 8-bit and values as 4-bit values.
- **Linear attention.** 36 of the 48 layers use a design whose state has a fixed
  size, so its cost does not grow with context length.
- **Sparse attention.** The other 12 layers use a learned indexer to attend to a
  subset of earlier tokens.
- **N-gram table.** A 28.8 GB table stays in host memory and is read over the
  PCIe bus, which keeps GPU memory free for weights.

## Repository layout

```
crates/
  core/            model geometry, tokenizer, chat templates, container reader
  engine/          session scheduling, argument builders, weight loading
  kernels/         prebuilt GPU assembly and the auxiliary CUDA kernel
  cli/             the `aksie` binary: command-line interface and HTTP server
  repack/          converts safetensors checkpoints into `.aksie` containers
  bench/           capacity and speed projections
  weight-formats/  descriptions of the supported weight formats
rustgpu/           GPU kernel sources (Rust) and their verification binaries
verification/      TLA+ models and Z3 proofs
tools/             build, benchmark, audit and verification scripts
```

## HTTP API

The server speaks the OpenAI and Anthropic message formats.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/v1/models` | List the served model |
| `POST` | `/v1/chat/completions` | Chat, with streaming support |
| `POST` | `/v1/completions` | Text completion |
| `POST` | `/v1/messages` | Anthropic-style messages |
| `POST` | `/tokenize`, `/detokenize` | Token conversion |
| `GET` | `/health`, `/stats` | Status and counters |

## Building and running

The workspace builds with plain Cargo:

```
cargo build --release
```

Building the GPU kernels from their Rust sources needs the `cuda-oxide`
toolchain and the sibling `cuda-rust` repository. That repository is not
published here, so a fresh clone cannot rebuild the kernels. The compiled kernel
assembly is included, so the engine itself builds without it.

To serve the model:

```
./target/release/aksie start --model-file <tokenizer.json> --container <model.aksie>
```

The server listens on `127.0.0.1:8080` by default. Default paths resolve under
`$HOME/model-weights` and can be overridden with environment variables such as
`AKS_OPTIMAL_CONTAINER`.

## Verification

The repository includes formal checks that run separately from the normal build:

- **TLA+** models of the session lifecycle, barrier rings and batching.
- **Z3** proofs of arithmetic overflow bounds, memory-layout bijections and
  quantization bit patterns.
- **Kani** and **Miri** checks on the host-side Rust code.
- **Compute Sanitizer** runs on the GPU kernels.

The scripts under `tools/` named `verify-*` run each of these.

## License

Apache-2.0.
## White paper

See [WHITEPAPER.md](WHITEPAPER.md) for the architecture description, prior-art assessment, and benchmark plan.
