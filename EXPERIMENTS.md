# Loyal on Snapdragon X2

Run `./setup.sh` and `./preflight.sh` first. The CPU experiments target the pinned Makefiles build on ARM64 Linux. Allow 20 GB free for both models and the runtime. All checks below use local files. Model weights, generated SDK files and binaries stay out of Git.

## Conversion

```sh
OUTPUT_MIB=32 ./convert.sh
python plan.py --format q2
```

The converter streams the GGUF, changes the file type and recodes all 400 dense TQ1_0 tensors. Every group of 256 weights keeps its FP16 scale in all four Q2_0 blocks. Source and destination decoders must agree on each value before writing. Other tensors pass through unchanged. The converter checks output size and reopens the tensor table before publishing `loyal-q2.gguf`. A failed run leaves a diagnostic `.part` file. Move it aside before retrying. The conversion manifest is `tensors.csv`.

## Activation parity on the repacked model

After conversion run `./check-q2.sh`. It reads two complete rows per matrix from both GGUFs, verifies that their decoded weights match and computes two deterministic inputs per row. One input is smooth and the second has one outlier per 256 features. These are synthetic activation vectors using real weights.

| Input | Standard Q2_0 RMS difference | Standard Q2_0 maximum absolute difference | q2-match maximum absolute difference |
| --- | ---: | ---: | ---: |
| Smooth | 0.003246889 | 0.013921142 | 0 |
| Outliers | 0.014228818 | 0.055595577 | 0 |

All 1,600 standard Q2_0 outputs differed from upstream TQ1_0. The experimental `q2-match` graph matched all 1,600 exactly. This path uses Q8_K activation blocks and accumulates 256 integer products before applying the original half scale. It requires the repeated scales produced by this converter. Use it only with this repack. It supports contiguous matrices with even output row counts for prompt and decode. The [short full-model comparison](BENCHMARKS.md) also found an exact match for q2-match.

## CPU experiments

```sh
./check-cpu.sh
python build-cpu.py
python compare.py build
python -m unittest test_tools
```

The graph overlay relinks the graph and its transform validator into a separate libllama in `$LOYAL_HOME/experimental`. The original library stays intact. The paired NEON kernel consumes GGUF trits directly and shares Q8_K activation loads between two output rows. Each worker quantizes the input once per projection. Single-token contiguous dense projections use the new path. Other shapes use upstream multiplication.

The fast Walsh-Hadamard transform uses a 1,024-element scratch tile. Its last butterfly applies the 1/32 normalization and explicit-post signs together. The upstream grouped GDN permutation precedes the transform. A different addition order can change logits. The runtime's metadata dry run skips loading rotation tensors, so use the graph and decode checks below for numerical comparisons.

On the A16, the two-row kernel matched all 800 upstream dot products on the first two rows of every ternary matrix. All 1,024 outputs of a deterministic signed transform matched the direct Sylvester formula. A small ggml graph ran both operations together on real weights.

## Compare full-model outputs on an idle machine

```sh
python compare.py control
python compare.py pair
python compare.py fwht
python compare.py both
python compare.py q2
python compare.py q2-match
```

Each command builds the trace tool and runs two sequential greedy CPU decodes. The reference uses Loyal's original weights and patched upstream runtime. Control repeats the reference. Other modes select the paired kernel, fused transform, both, upstream with the repacked checkpoint, or the repacked checkpoint with Q8_K activations. The experimental library reports whether requested callbacks actually ran. Use at least two steps for the single-token path with a multi-token prompt.

The comparator reports maximum absolute error and RMS across all logits at each matching prefix. It fails on nonfinite values, a different token or length, or maximum error above `--atol` (default 0.0001). It stops comparison at the first divergent token. Identical weights can produce different scores because Q2_0 uses Q8_0 activations. Adjust `--prompt`, `--steps` and `--threads` as needed. A process check before each decode covers known local benchmarks only.

## Hexagon v81 hybrid backend

Build from the pinned runtime with the Qualcomm v81 SDK and Hexagon tools 21.0.04. Set `HEXAGON_SDK_ROOT` and `HEXAGON_TOOLS_ROOT` if they differ from the paths in the scripts. On ARM hosts using x86 tools through QEMU, set `QEMU_LD_PREFIX` and point `SIM_LIBS` to the x86 runtime library directory for the simulator.

```sh
./check-cpu.sh
./hvx.sh
./rpc/check.sh
./build-htp.sh
./backend/check.sh
python compare.py build
python -m unittest test_bench test_tools
python bench.py
```

These commands compile, test and preview without starting a physical DSP session. The host solver test uses stubbed resource queries and the real GGUF tensor table. The simulator runs the DSP dispatch function with a serial work queue that visits partitions in reverse order. It tests the math and tensor descriptors. The [device tests](BENCHMARKS.md) measure mapping and execution costs separately.

The build copies ggml into build/loyal-ggml and applies the integration there. The separate ARM plugin `build/v81/libggml-loyal.so` requests `libloyal-htp-v81.so` by name. Keep the pair together. This dedicated DSP library retains the upstream queue, mapping and fence code and accepts native TQ1_0 matrix products. Unrelated compute operations stay on CPU.

The host checks flat 2D projections, FP32 inputs and outputs, block alignment, batch sizes through 512 and the VTCM budget. FastRPC descriptors carry the original weights and FP32 activations. The DSP validates byte ranges and strides, packs each activation into Q8_K once in VTCM and distributes four-row tiles among HVX workers. Each tile shares activation loads across up to four rows. The last tile handles fewer rows. The largest Loyal width uses 19,856 bytes of scratch per activation. The worker queue joins before that scratch is reused.

The host enables the single-session resident mapping policy. Idle mappings are retained until a new batch needs their space. Before eviction the policy drains outstanding requests. A cyclic scan larger than the budget may still thrash. The experimental path disables DMA64, automatic tiling, operation fusion and activation lowering. Use the runner to supply the matching settings.

## Replay real projections before full inference

```sh
./backend/replay.sh
./hvx.sh replay
python bench.py --replay
```

The first command extracts one deterministic full-width row from each of the 400 ternary tensors, computes ARM reference outputs and runs direct CPU graphs. The second generates the same fixture and runs the v81 simulator. The third previews an optional device test. The 909,720-byte fixture and row index stay under the ignored build directory. They contain model data and should stay local.

The fixture groups rows by width and uses two synthetic FP32 activation vectors per group. Each graph computes a matrix product with one row per selected tensor. These sampled graphs omit the rest of the model. The CPU graph and simulated dispatch both matched all 800 upstream dot products exactly on the A16. All 224 Q8_K activation blocks matched, including scales and group sums.

| Width | Real rows | Outputs |
| ---: | ---: | ---: |
| 5,120 | 272 | 544 |
| 6,144 | 64 | 128 |
| 17,408 | 64 | 128 |

On an idle device after building both libraries, `python bench.py --replay --execute` runs only those three graphs directly on HTP. No full GGUF is loaded. The test requires a completion record for each width and checks every output against the local reference with tolerance `1e-5 * (1 + abs(reference))`. The [physical v81 run](results/replay.json) passed.

## Benchmarks on an idle A16

Use the original and converted models, the experimental CPU library, both Hexagon libraries and the trace executable from the build steps above. Set `FASTRPC_LIB` to the directory containing the local ARM FastRPC libraries. The preview prints settings and reads temperatures. Only `--execute` starts models.

```sh
python bench.py --execute --modes htp --layers 0 --steps 4
python bench.py --execute --threads 6 --repeat 3 --steps 16
```

Each repetition starts with the upstream CPU baseline. Default candidates are paired NEON, signed Hadamard, both CPU changes, Q2_0, q2-match, then hybrid HVX on the original weights. Layer 0 is the initial hardware trial. Supply more layer numbers after checking memory and parity. The runner reads exact tensor names from the conversion manifest and requires DSP completion records for each selected matrix on every step. CPU fallback fails the placement check.

The runner checks for known benchmark processes before each run and during sampling. It stops its own trial if another known benchmark appears, sensors become unavailable, the hottest reading reaches `--stop-c` (default 75 °C), or `--timeout` expires (default 600 seconds per process). These are operating choices for the experiment. Process matching cannot detect every workload.

Results under `$LOYAL_HOME/benchmarks` include settings, a JSON Lines summary, per-mode logs, raw logits and tokens, comparisons, sampled peak RSS, and temperatures by zone. The trace records wall and process CPU seconds around model processing and logits retrieval. Decode tokens per second excludes prompt processing, file writes and sampling. DSP times and cycles come from profiled operation responses and overlap host timing. Profiled runs include instrumentation overhead. A failed token or logit comparison sets a nonzero exit code. Keep the logs with the measurements.

## Placement

`python plan.py --format tq1 --budget-mib 1536 --timings measurements.csv` reads a CSV with columns `layer,format,cpu_us,htp_us`. Use one row per measured layer, format tq1 or q2, with combined dense projection times per token under equivalent conditions. Include transfers and mapping costs in HTP time or charge a common extra cost per selected layer with `--overhead-us`. Reserve space for activations and other buffers before choosing the weight budget.

The planner maximizes additive estimated savings across the 64 groups of dense projections under an exact byte budget. It emits JSON with selected tensor names. Other operations and unmeasured groups remain on CPU. It supplies recommendations, not a runtime placement override. No device speeds are assumed.

## Layer 0 CPU comparison

After preflight and conversion, run these checks from the repository root.

```sh
./check-block.sh
./check-block.sh --attention
```

The first command feeds three independent embeddings directly into layer 0's feed-forward block and writes `build/block.csv`. The second runs token IDs 42, 31415 and 123456 in order through recurrent attention and the feed-forward block, writing `build/layer.csv`. Each variant starts with zeros and carries its own convolution history and gated delta network state. Replaying the final embedding with cleared reference state must change both the state and the final residual.

The harness reconstructs layer 0 with the pinned ggml operators on one CPU thread. It compares each stage with the same graph using standard TQ1_0 projections. Any numerical difference fails the check for paired NEON, fused Hadamard, their combination or `q2-match`. Standard Q2_0 differences are recorded because its activation quantization differs. All variants must produce finite values and execute the expected callbacks.

The A16 [feed-forward results](results/ffn0.csv) and [recurrent results](results/layer0.csv) report changed element counts, maximum absolute error, RMS error and the error vector's L2 norm divided by the reference norm. With attention enabled, standard Q2_0 final residual errors were 0.219%, 0.410% and 0.481% respectively. The four optimized variants matched every measured stage. This test shares graph construction across variants, so it cannot independently validate that construction or establish full-model logit parity.

## Build the CPU release

Run `JOBS=3 ./package.sh` from a source checkout with GNU Make as the CMake generator. This creates a separate build under `$LOYAL_HOME`, compiles the pinned original and experimental libraries, strips local library search paths and packages the CPU launcher. The outputs are `build/loyal-x2-arm64.tar.gz` and `build/SHA256SUMS`. The first line of the build log identifies the retained build directory. The script does not upload anything.
