# Loyal on the ASUS Zenbook A16

This is an ARM64 Linux **raw completion** experiment. The 12-thread CPU run continued “The capital of France is” with “ Paris.” and repeated the sentence. The reference uses the original TQ1_0 weights and Loyal's patched runtime. Timings exclude model loading, tokenization, sampling and writing logits. Short runs are sensitive to clock, cache, scheduler and temperature changes.

## CPU

The [CPU measurements](results/cpu.csv) use five input tokens, ten greedy outputs and nine timed decode steps. The first six rows are the thread sweep. Sampled peak RSS is the process high-water mark observed during polling. Temperatures are maxima across readable thermal zones. These are single trials.

| Threads | Prompt seconds | Decode tokens/s | Sampled RSS GiB | Peak °C |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2.862 | 1.55 | 6.05 | 51.3 |
| 2 | 1.466 | 2.91 | 6.07 | 53.9 |
| 4 | 0.743 | 5.60 | 6.07 | 59.4 |
| 6 | 0.501 | 8.03 | 6.07 | 57.5 |
| 8 | 0.382 | 10.36 | 6.07 | 63.3 |
| 12 | 0.266 | 13.72 | 6.07 | 65.1 |

All six traces have SHA-256 `861a4a2e4d90873d875078b2fa2af7c2c091e2529a21cb4430163b02f274681b`. Each file starts with a 32-bit vocabulary size, followed by the selected 32-bit token and 248,320 float32 logits per step in little-endian order. The output IDs were `11751 13 198 760 6511 314 9338 369 11751 13`. Keep the traces local and use the digest to verify reproduction.

| 12-thread candidate | Decode tokens/s | Paired CPU tokens/s | Maximum logit difference |
| --- | ---: | ---: | ---: |
| Paired NEON | 12.21 | 13.84 | 0 |
| Fused Hadamard | 13.85 | 13.80 | 0 |
| Both | 12.53 | 13.80 | 0 |
| Standard Q2_0 | 9.64 | 13.62 | 0.251529 |
| Q2_0 with Q8_K activations | 12.45 | 13.62 | 0 |

All ten generated tokens agreed. Standard Q2_0 failed the 0.0001 logit tolerance. The repack increased sampled RSS to approximately 7.6 GiB. The fused transform's small lead in a single trial is within the observed variation across controls.

## Physical Hexagon v81

The [physical replay](results/replay.json) checked 800 sampled outputs across all 400 matrices, with three completed FastRPC graphs and 2,230 µs of reported DSP operation time. The kernel uses full vector loads where 128 bytes remain in the row, with short copies for the last two blocks. The resident mapping policy builds eviction lists only under pressure.

The [hybrid measurements](results/hybrid.csv) use 12 CPU threads and four generated tokens. Each run required DSP completion for every requested matrix on every step. The table reports three timed decode steps. Host timing includes profiling and waiting. DSP operation time includes activation packing and kernel execution.

| Layers sent to HTP | Hybrid tokens/s | Logit check | DSP ms per decode token |
| --- | ---: | --- | ---: |
| 0 only, recurrent | 8.38 | Failed | 41.96 |
| 3 only, full attention | 2.60 | Passed | 41.08 |
| 0–1 | 6.00 | Failed | 83.86 |
| 0–3 | 3.64 | Failed | 166.85 |
| 0–7 | 2.31 | Failed | 333.72 |
| 0–15 | 1.25 | Failed | 667.66 |
| 0–31 | 0.66 | Failed | 1,335.85 |

All seven runs generated the same four token IDs as their controls. The first recurrent layer already produced a maximum absolute logit difference of 0.221. The cause remains unresolved. The single full-attention trial included a 749 ms decode outlier. The evidence supports keeping all layers on CPU for this build.

The CSV counts host buffer copies during decode, including shared constants. For layer 0, three steps copied 405,504 bytes to HTP and 13,664,256 bytes back in 377 µs combined. There were no additional mapping calls during decode through 16 layers. At 32 layers the three steps required 33 maps and 33 unmaps taking 15.75 ms total. These host measurements cover raw memcpy and initial FastRPC map/unmap calls. They exclude retries, queue waits, cache maintenance and DSP-side unmapping. Uninstrumented CPU rows use zeros for DSP counters.

[Placement inputs](results/placement.csv) compare median whole-step CPU and hybrid latency for each isolated layer, including the unchanged CPU work on both sides. Only the difference is relevant. The [1,536 MiB plan](results/placement.json) selects zero offloads. The other 62 layers lack individual cost measurements. The CPU control validates that choice among the tested configurations. A global optimum has not been established.

## Reproduction

Follow [the build instructions](EXPERIMENTS.md) first. Run the following commands individually on an idle A16. A comparison failure returns nonzero and leaves its measurements in the printed directory. Check temperatures and let the device cool between trials.

```sh
for t in 1 2 4 6 8 12; do
    python bench.py --execute --threads "$t" --steps 10 --modes cpu
done
python bench.py --execute --threads 12 --steps 10 --modes pair
python bench.py --execute --threads 12 --steps 10 --modes fwht both
python bench.py --execute --threads 12 --steps 10 --modes q2 q2-match
python bench.py --execute --replay
python bench.py --execute --threads 12 --steps 4 --stop-c 82 --modes htp --layers 3
for n in 1 2 4 8 16 32; do
    python bench.py --execute --threads 12 --steps 4 --stop-c 82 --modes htp --layers $(seq 0 $((n-1)))
done
python plan.py --timings results/placement.csv --budget-mib 1536
```

Run `python summarize.py RUN_DIRECTORY ...` to extract CSV rows for the short trials. Raw timing logs, GGUFs, trace files and vendor SDK components stay local.
