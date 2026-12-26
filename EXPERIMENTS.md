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

## Hexagon v81

```sh
./check-cpu.sh
./hvx.sh
./rpc/check.sh
```

Set `HEXAGON_SDK_ROOT` and `HEXAGON_TOOLS_ROOT` for Qualcomm SDK tools 21.0.04. ARM hosts running the x86 SDK through QEMU also need `QEMU_LD_PREFIX` and may need `SIM_LIBS` pointing to x86 runtime libraries.

The standalone HVX kernel consumes row-major TQ1_0 and Q8_K blocks and returns FP32 results. It uses byte shuffles and signed vector dot products. Qualcomm's v81 simulator matched six synthetic outputs and two real 512-weight slices. The small fixture is generated locally under build/. The kernel still needs a DSP dispatch entry, activation transport and on-device testing before llama.cpp can offload native TQ1_0.

The FastRPC check generates the SDK interface, applies the host patch to a build copy and compiles the backend object. To integrate into an HTP build, apply `rpc/resident.patch` in ggml/src/ggml-hexagon with `patch -p1` and copy `rpc/resident.hpp` alongside it. With `LOYAL_RESIDENT=1`, one session counts DMA64 buffers toward the VMEM cap, retains idle mappings and drains outstanding work before evicting least recently used buffers. Unset the variable for upstream behavior. Queue space is already reserved. Mock tests cover retention, eviction and oversized demand. Cyclic scans larger than the budget may still thrash. Measure mapping time and generation separately on hardware.

## Placement

`python plan.py --format tq1 --budget-mib 1536 --timings measurements.csv` reads a CSV with columns `layer,format,cpu_us,htp_us`. Use one row per measured layer, format tq1 or q2, with combined dense projection times per token under equivalent conditions. Include transfers and mapping costs in HTP time or charge a common extra cost per selected layer with `--overhead-us`. Reserve space for activations and other buffers before choosing the weight budget.

The planner maximizes additive estimated savings across the 64 groups of dense projections under an exact byte budget. It emits JSON with selected tensor names. Other operations and unmeasured groups remain on CPU. It supplies recommendations, not a runtime placement override. No device speeds are assumed.
