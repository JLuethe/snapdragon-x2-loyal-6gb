# Loyal on Snapdragon X2

Run `./setup.sh` and `./preflight.sh` first. The CPU experiments target the pinned Makefiles build on ARM64 Linux. Allow 20 GB free for both models and the runtime. All checks below use local files. Model weights, generated SDK files and binaries stay out of Git.

## Conversion

```sh
OUTPUT_MIB=32 ./convert.sh
python plan.py --format q2
```

The converter streams the GGUF, changes the file type and recodes all 400 dense TQ1_0 tensors. Every group of 256 weights keeps its FP16 scale in all four Q2_0 blocks. Source and destination decoders must agree on each value before writing. Other tensors pass through unchanged. The converter checks output size and reopens the tensor table before publishing `loyal-q2.gguf`. A failed run leaves a diagnostic `.part` file. Move it aside before retrying. The conversion manifest is `tensors.csv`.

## CPU experiments

```sh
./check-cpu.sh
python build-cpu.py
python compare.py build
python -m unittest test_tools
```

The graph overlay relinks a separate libllama in `$LOYAL_HOME/experimental`. The original library stays intact. The paired NEON kernel consumes GGUF trits directly and shares Q8_K activation loads between two output rows. Each worker quantizes the input once per projection. Single-token contiguous dense projections use the new path. Other shapes use upstream multiplication.

The fast Walsh-Hadamard transform uses a 1,024-element scratch tile. Its last butterfly applies the 1/32 normalization and explicit-post signs together. The upstream grouped GDN permutation precedes the transform. A different addition order can change logits. The runtime's metadata dry run skips loading rotation tensors, so use the graph and decode checks below for numerical comparisons.

On the A16, the two-row kernel matched all 800 upstream dot products on the first two rows of every ternary matrix. All 1,024 outputs of a deterministic signed transform matched the direct Sylvester formula. A small ggml graph ran both operations together on real weights.

## Compare full-model outputs on an idle machine

```sh
python compare.py control
python compare.py pair
python compare.py fwht
python compare.py both
python compare.py q2
```

Each command builds the trace tool and runs two sequential greedy CPU decodes. The reference uses Loyal's original weights and patched upstream runtime. Control repeats the reference. Other modes select the paired kernel, fused transform, both, or upstream with the repacked checkpoint. The experimental library reports whether requested callbacks actually ran. Use at least two steps for the single-token path with a multi-token prompt.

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

These commands compile, test and preview without starting a physical DSP session. The host solver test uses stubbed resource queries and the real GGUF tensor table. The simulator runs the DSP dispatch function with a serial work queue that visits partitions in reverse order. It tests the math and tensor descriptors. Actual FastRPC mappings, concurrency, cache coherence and throughput need device tests.

The build copies ggml into build/loyal-ggml and applies the integration there. The separate ARM plugin `build/v81/libggml-loyal.so` requests `libloyal-htp-v81.so` by name. Keep the pair together. This dedicated DSP library retains the upstream queue, mapping and fence code and accepts native TQ1_0 matrix products. Unrelated compute operations stay on CPU.

The host checks flat 2D projections, FP32 inputs and outputs, block alignment, batch sizes through 512 and the VTCM budget. FastRPC descriptors carry the original weights and FP32 activations. The DSP validates byte ranges and strides, packs each activation into Q8_K once in VTCM and distributes four-row tiles among HVX workers. Each tile shares activation loads across up to four rows. The last tile handles fewer rows. The largest Loyal width uses 19,856 bytes of scratch per activation. The worker queue joins before that scratch is reused.

The host enables the single-session resident mapping policy. Idle mappings are retained until a new batch needs their space. Before eviction the policy drains outstanding requests. A cyclic scan larger than the budget may still thrash. The experimental path disables DMA64, automatic tiling, operation fusion and activation lowering. Use the runner to supply the matching settings.

## Benchmarks on an idle A16

Use the original and converted models, the experimental CPU library, both Hexagon libraries and the trace executable from the build steps above. Set `FASTRPC_LIB` to the directory containing the local ARM FastRPC libraries. The preview prints settings and reads temperatures. Only `--execute` starts models.

```sh
python bench.py --execute --modes htp --layers 0 --steps 4
python bench.py --execute --threads 6 --repeat 3 --steps 16
```

Each repetition starts with the upstream CPU baseline. Default candidates are paired NEON, signed Hadamard, both CPU changes, Q2_0, then hybrid HVX on the original weights. Layer 0 is the initial hardware trial. Supply more layer numbers after checking memory and parity. The runner reads exact tensor names from the conversion manifest and requires DSP completion records for each selected matrix on every step. CPU fallback fails the placement check.

The runner checks for known benchmark processes before each run and during sampling. It stops its own trial if another known benchmark appears, sensors become unavailable, the hottest reading reaches `--stop-c` (default 75 °C), or `--timeout` expires (default 600 seconds per process). These are operating choices for the experiment. Process matching cannot detect every workload.

Results under `$LOYAL_HOME/benchmarks` include settings, a JSON Lines summary, per-mode logs, raw logits and tokens, comparisons, sampled peak RSS, and temperatures by zone. The trace records wall and process CPU seconds around model processing and logits retrieval. Decode tokens per second excludes prompt processing, file writes and sampling. DSP times and cycles come from profiled operation responses and overlap host timing. Profiled runs include instrumentation overhead. A failed token or logit comparison sets a nonzero exit code. Keep the logs with the measurements.

## Placement

`python plan.py --format tq1 --budget-mib 1536 --timings measurements.csv` reads a CSV with columns `layer,format,cpu_us,htp_us`. Use one row per measured layer, format tq1 or q2, with combined dense projection times per token under equivalent conditions. Include transfers and mapping costs in HTP time or charge a common extra cost per selected layer with `--overhead-us`. Reserve space for activations and other buffers before choosing the weight budget.

The planner maximizes additive estimated savings across the 64 groups of dense projections under an exact byte budget. It emits JSON with selected tensor names. Other operations and unmeasured groups remain on CPU. It supplies recommendations, not a runtime placement override. No device speeds are assumed.
