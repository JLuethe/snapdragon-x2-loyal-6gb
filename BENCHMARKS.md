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

## Sustained Q8 cache and retrieval

The A16 processed a continuous 32,768-token sequence in 64 batches of 512. We placed a fact about a secret animal at the start, repeated a short village passage, and asked for the animal at five boundaries. Each probe measured the next-token rank of “ dolphin” (ID 94784). We retained the questions and omitted the predictions from later input. The probes share one history. This is a single synthetic task, and there is no FP16 control for this long sequence.

| Context | Target rank | Top-1 correct | Elapsed | Input tokens/s in segment |
| ---: | ---: | --- | ---: | ---: |
| 2,048 | 1 | Yes | 8m 26s | 4.05 |
| 4,096 | 1 | Yes | 16m 35s | 4.19 |
| 8,192 | 2 | No | 34m 10s | 3.88 |
| 16,384 | 2 | No | 1h 18m 01s | 3.11 |
| 32,768 | 2 | No | 4h 15m 30s | 1.54 |

The [context report](results/context.json) records all 64 batches, the target ranks and sensor totals. The run completed with three retrieval misses. All three predicted token 357. Completion alone does not demonstrate reliable long-context recall.

We used cores 0–5, Q8_0 keys and values, and flash attention. The allocated KV buffer was 1,088 MiB, in addition to 149.62 MiB of recurrent state. Sampled peak RSS was 7.25 GiB. The highest readable temperature was 75.7 °C. Two early cooling pauses added approximately 43 seconds to wall time while simulator checks were also running. Later, repacking, hashing and uploading the release file overlapped part of the sequence on other cores. The run is useful for sustained behavior but is not an isolated speed comparison.

The active cluster reported 3,609,600 kHz for all 51,877 unpaused samples. There was no observed clock reduction on that cluster. The input throughput decline coincided with a growing attention history. These observations do not isolate every source of latency. USB power was online for 52,033 of 52,034 samples. The available battery sensor cannot establish total device energy on external power, so we omit watts and tokens per joule.

Earlier attempts on faster cores stopped at 85 °C and 82 °C. For the completed run we extended the watchdog from four to six hours with the same thermal policy. Use the final timeout from the outset to reproduce it.

```sh
taskset -c 0-5 python bench.py --execute --threads 6 --modes cpu --context 32768 --kv-q8 --timeout 21600 --stop-c 85
python context_report.py RUN_DIRECTORY
```

The runner pauses its own context process at 10 °C below the selected stop temperature and resumes 18 °C below it. A failed probe returns a nonzero status after writing all checkpoints. Run the report even when the comparison fails.

### Short correctness checks

With a 512-token context, Q8_0 reduced the KV buffer from 32 to 17 MiB. For the prompt `2 + 3 = 5. 4 + 4 = 8. 7 + 5 =`, both FP16 and Q8_0 continued with 12 and matched all six generated tokens. Their maximum absolute logit difference reached 0.217964. Thread placement differed between the two runs. No speed conclusion follows from that comparison.

The prompt `The code word is violet. Keep it in mind. The code word is` produced “ violet”. The launcher also returned “ Rome.” for `The capital of Italy is`. These are smoke checks. They do not measure general reasoning accuracy.

## Release confirmation

Three more 12-thread comparisons used the same five-token prompt with 16 greedy outputs. We ran upstream first in every pair and waited five seconds between pairs. The [confirmation traces](results/confirmation.csv) show exact agreement for all output tokens and logits. Fused Hadamard reached 13.98–14.04 tokens/s with a median of 14.03. Upstream reached 13.66–13.84 with a median of 13.81. The 1.6% median advantage is modest and specific to this workload. The fixed order and small sample limit the precision of the comparison.

The release defaults to fused Hadamard on the original weights. Use `./loyal --upstream "The capital of France is"` for the reference path. To repeat the measurements, run `python bench.py --execute --threads 12 --steps 16 --modes fwht --stop-c 82` three times, allowing a cooldown between runs.
