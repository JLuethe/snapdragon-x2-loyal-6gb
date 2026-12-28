# Loyal 6GB on Snapdragon X2 Elite

[![Loyal 6GB with Fetch. Ternary weights compress a 26.9B parameter model to 6.16 GB. The graphic explains hybrid attention, Hadamard transforms and the Snapdragon X2 CPU implementation.](assets/Loyal-6GB-Fetch-v3.png)](assets/Loyal-6GB-Fetch-v3.png)

**12 CPU threads, 14.03 tokens/s median.** The fused Hadamard path using original LoyalAI weights matched all logits and tokens in three 16-output trials. [See results and limitations](BENCHMARKS.md#release-confirmation).

## Quick start

Download the [ARM64 Linux release](https://github.com/JLuethe/snapdragon-x2-loyal-6gb/releases/latest) and its `SHA256SUMS` into the same folder. The archive contains CPU libraries, the launcher and licenses. Weights download separately. Tested with glibc 2.43 and GCC 16 on the A16. Use the source build if the dynamic loader reports incompatible glibc or libstdc++ versions.

```sh
sha256sum -c SHA256SUMS
tar -xzf loyal-x2-arm64.tar.gz
cd loyal-x2-arm64
./loyal "The capital of France is"
```

The archive requires Bash, Python 3.11+, curl, coreutils, flock and pgrep. Use `--upstream` for the reference implementation or `--q2-match` for the repacked checkpoint. These modes run locally.

## Build from source

Run `./loyal "The capital of France is"` from a checkout on ARM64 Linux. The first invocation downloads the pinned 6.16 GB model and runtime sources, verifies them, builds the CPU libraries and runs the prompt. Install Bash, Python 3.11+, Git, curl, tar, CMake, GNU Make, a C++17 compiler, flock and pgrep first. Use a Snapdragon X2 with dot-product and i8mm support. The hardware tested here is the ASUS Zenbook A16.

The default launcher generates raw greedy completions using the original TQ1_0 weights and fused Hadamard. It defaults to 12 CPU threads and ten output tokens. Set `THREADS` and `STEPS` to change them. Keep the prompt and generation within 512 tokens. Output goes to the terminal and diagnostics go to `~/local-ai/loyal-x2/launcher.log`. The CPU launcher does not require a Qualcomm SDK. Build on an idle device.

[Read the measured CPU and physical NPU results](BENCHMARKS.md) or [build the CPU and Hexagon runtimes, run the simulator and benchmark on an idle device](EXPERIMENTS.md)

CPU and Hexagon v81 experiments on the ASUS Zenbook A16 running ARM64 Linux. The first test checks whether the [Femto Mini](https://github.com/JLuethe/snapdragon-x2-femto-mini) two-bit repacking approach preserves sampled Loyal weights and whether both ARM dot products agree with scalar calculations.

[Loyal 6GB](https://huggingface.co/LoyalAI/loyal-6gb) uses dense Qwen35 projections. Its 400 TQ1_0 tensors hold 24,326,963,200 weights. Each 54-byte block stores 256 weights. Four Q2_0 blocks store those same 256 positions in 72 bytes. The released GGUF is 7,874,329,344 bytes, including an extra 224 bytes of descriptive metadata compared with the benchmark file. All 24,326,963,200 decoded ternary weights matched before writing. The patched runtime recognized all 400 Q2_0 tensors and initialized a CPU context in simulation mode.

The model requires Loyal's [runtime patch](https://huggingface.co/LoyalAI/loyal-6gb/tree/main/runtime). Its explicit-post transform applies signs after the Hadamard operation. The scripts use the pinned upstream llama.cpp revision and check the archive, patch and GGUF against SHA-256 digests.

[Hugging Face project page](https://huggingface.co/Jpluethe/Loyal-6GB-Snapdragon-X2-GGUF) · [Overnight checklist](OVERNIGHT.md)

## Experimental Q2_0 release

Run `./loyal --q2-match "The capital of France is"` to download only the [community Q2_0 repack](https://huggingface.co/Jpluethe/Loyal-6GB-Snapdragon-X2-GGUF/tree/main), verify the digest and build the matched Q8_K activation kernel. The command uses the original tokenizer and explicit-post transform. This larger file is for two-bit kernel development. The original TQ1_0 file ran faster in our tests. Both models are Apache-2.0 licensed.

## Hexagon v81 integration

The ARM plugin and dedicated DSP library built on the A16. The host solver accepted all 400 ternary matrix shapes for batches of 1, 5 and 512 tokens with simulated resources. Qualcomm’s v81 simulator matched 345 reference outputs across 20 synthetic shapes and passed two 512-weight slices from Loyal. It also checked malformed descriptors, insufficient scratch space and rounding.

On physical Hexagon v81 the sampled graphs passed all 800 comparisons. Hybrid runs were slower than CPU, and runs that included layer 0 exceeded the logit tolerance. Keep this backend experimental. Run `python bench.py` to preview the benchmark configuration without loading a model.

The [real-row replay](EXPERIMENTS.md#replay-real-projections-before-full-inference) matched upstream on all **800 outputs** in both the CPU graph and the v81 simulator. A separate [Q2_0 comparison](EXPERIMENTS.md#activation-parity-on-the-repacked-model) showed that preserving the weights alone still changed projection outputs. The optional `q2-match` NEON kernel retained the original Q8_K activation format and matched **1,600 of 1,600** sampled outputs.

The [layer 0 CPU check](EXPERIMENTS.md#layer-0-cpu-comparison) carried recurrent state across three token embeddings. Paired NEON, fused Hadamard, their combination and `q2-match` matched the TQ1_0 reference at all eight measured stages. Standard Q2_0 changed the final residual by 0.22–0.48% in relative L2 error.

## A16 results

The 6,163,839,520-byte GGUF passed the publisher's SHA-256 check. All 8,699,904 sampled weights from 1,200 rows across 400 tensors decoded to exactly the same values after repacking.

| ARM CPU dot product | Maximum normalized error |
| --- | ---: |
| TQ1_0 × Q8_K | 9.42 × 10⁻⁹ |
| Q2_0 × Q8_0 | 1.33 × 10⁻⁸ |

The patched runtime also initialized a 512-token CPU context in simulation mode. It reported 64 active layers, 26,895,998,464 parameters and 248,320 vocabulary entries. The prompt tokenized to five tokens.

These are correctness checks on one CPU core. See [full-model measurements](BENCHMARKS.md) for generation speed and logit checks.

## Reproduce the CPU checks

Use an ARMv8.7-A or newer Linux CPU with dot product and i8mm, a recent C++ compiler, CMake, Make, Git, curl, tar, coreutils and util-linux. Allow 10 GB of free disk space for the original or 20 GB for both checkpoints. Files go under `~/local-ai/loyal-x2` by default. Set `LOYAL_HOME` to use a different absolute path.

```sh
./setup.sh
./probe.sh
```

Setup uses one build job and a 20 MiB/s download cap. Override with `JOBS` and `RATE`. Use `./setup.sh model` or `./setup.sh runtime` for either stage alone. If a checksum fails, remove the named corrupt file before retrying.

The probe reads the first, middle and last row of each ternary tensor. It expands each row to floats, repacks it in memory and checks every decoded value for equality. It also runs both CPU dot products using deterministic inputs. TQ1_0 uses Q8_K activations and Q2_0 uses Q8_0. Each reference uses its own unpacked activation values. The reported error is the absolute difference divided by the larger of one and the sum of absolute products. The threshold is 1e-5.

The probe skips the model graph, including Hadamard transforms and recurrent layers. It produces no converted checkpoint. Passing the probe cannot establish token parity or generation speed.

## Check the patched runtime

Run `./preflight.sh` to build the llama library and check model metadata, tokenize a short prompt and initialize a 512-token CPU context with batch size 32. The runtime uses `no_alloc` to simulate model buffer allocations. This checks graph setup without running a forward pass.

## Full-model smoke test

On an idle A16, run `./smoke.sh` to build the patched llama-simple example and request eight raw completion tokens on CPU. This takes longer than the kernel check and streams the model weights. The script skips known local benchmark processes, but its process list cannot detect every workload. No Hexagon or GPU offload is enabled.

## License

Original code in this repository is under the [MIT License](LICENSE). The [Loyal model and patch](https://huggingface.co/LoyalAI/loyal-6gb/blob/main/LICENSE) and [llama.cpp](https://github.com/ggml-org/llama.cpp/blob/master/LICENSE) retain their upstream licenses. Downloads stay outside this repository by default.
