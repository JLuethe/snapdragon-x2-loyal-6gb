# Loyal overnight checklist

Start with the remaining long-context checkpoints. Keep the benchmark lock for one trial at a time. When it finishes, preserve the data even on a retrieval miss. Use the remaining time for confirmation runs and release checks. Follow-up experiments below are a backlog. Checkmarks mean completed work, including experiments that returned a negative result.

## 1. Protect the current run

- [x] Confirm Fermion's archive job exited successfully.
- [x] Check available RAM and disk space.
- [x] Confirm external power at launch.
- [x] Keep the 32K job on CPU cores 0–5.
- [x] Monitor CPU frequency by cluster.
- [x] Sample temperature sensors and peak RSS.
- [x] Record battery power and USB state separately.
- [x] Pause the context process for cooling at 75 °C.
- [x] Resume below the configured recovery threshold of 67 °C.
- [x] Retain the hard stop at 85 °C.
- [x] Tie the temporary idle inhibitor to the test process.
- [ ] Verify the inhibitor has released when testing finishes.

## 2. Record long-context behavior

- [x] Verify the target word encodes as one token.
- [x] Confirm a 32,768-token context allocation.
- [x] Check the Q8 KV buffer size.
- [x] Check the separate recurrent state size.
- [x] Record the 2K target rank.
- [x] Record the 4K target rank.
- [x] Record the 8K target rank, including the miss.
- [ ] Record the 16K target rank.
- [ ] Record the 32K target rank.
- [ ] Check that all 64 batches completed in order.
- [ ] Confirm that all five probes used the same target ID.
- [ ] Report per-segment prefill speed and total elapsed time.
- [ ] Report the sampled RSS high-water mark.
- [ ] Count cooling intervals and estimate paused time.
- [ ] Check clock behavior on the active cluster.
- [ ] Separate rising attention costs from possible thermal effects.
- [ ] Verify power coverage before computing energy efficiency.
- [ ] Keep unmeasurable energy figures out of performance claims.

## 3. Confirm the CPU recommendation

- [x] Run the original model through llama-simple.
- [x] Save a reference trace with complete vocabulary logits.
- [x] Compare traces at 1, 2, 4, 6, 8 and 12 threads.
- [x] Record the reference digest and generated token sequence.
- [x] Verify callback execution for paired NEON.
- [x] Verify callback execution for fused Hadamard.
- [x] Verify both CPU changes together.
- [x] Compare standard Q2_0 against upstream.
- [x] Compare Q2_0 with Q8_K activations against upstream.
- [x] Verify short arithmetic generation under FP16 and Q8 caches.
- [x] Verify short word recall.
- [ ] Repeat the closest CPU candidates under comparable conditions.
- [ ] Compare median speeds and run-to-run spread.
- [ ] Retain the original path when improvements are inconclusive.
- [ ] Check the selected release launcher on a fresh prompt.
- [x] Check invalid thread and step settings.
- [ ] Check launcher behavior while the benchmark lock is held.

## 4. Physical NPU evidence

- [x] Check CDSP access and FastRPC library discovery.
- [x] Correct the DSP search path separator.
- [x] Confirm the v81 library loads on hardware.
- [x] Replay 800 real-weight dot products on the DSP.
- [x] Check all three matrix widths.
- [x] Exercise the four-row worker on hardware.
- [x] Measure layer 0 recurrent projections.
- [x] Measure layer 3 full-attention projections.
- [x] Run 1, 2, 4, 8, 16 and 32-layer offloads.
- [x] Require per-step device completion records.
- [x] Count host uploads and downloads.
- [x] Measure host copy times.
- [x] Count maps and unmaps during decode.
- [x] Track DSP time separately from wall time.
- [x] Verify the resident mapping policy on mock buffers.
- [x] Test the wide HVX load and row-tail fallback in simulation.
- [x] Generate the measured placement plan.
- [x] Compare its CPU-only recommendation against hybrid controls.

## 5. Publish the release

- [x] Commit the short-run CSVs and benchmark methodology.
- [x] Document the selected CPU configuration.
- [x] Add a one-command installer and launcher.
- [x] Document the SDK-free CPU path.
- [x] Publish a Hugging Face project page.
- [x] Link the original LoyalAI checkpoint.
- [x] Link the benchmark tables and source code.
- [x] Check the public page from an unauthenticated request.
- [ ] Publish the full context results, including misses.
- [x] Run Python regression tests.
- [ ] Check shell syntax and Git whitespace.
- [ ] Verify the release file list excludes weights, raw traces and SDK files.
- [ ] Verify the remote commit and release tag.
- [ ] Publish a GitHub source release.
- [ ] Check that the release links work.
- [ ] Summarize the fastest supported configuration and remaining risks.

## 6. Follow-up experiments for another idle window

### Investigate recurrent-layer drift

- [ ] Capture real activations before each layer 0 projection.
- [ ] Replay each captured activation independently on HVX.
- [ ] Compare every packed Q8_K activation scale.
- [ ] Compare signed group sums and tie rounding.
- [ ] Locate the first differing matrix and row.
- [ ] Compare partial sums before applying the half scale.
- [ ] Check floating-point contraction on ARM and DSP.
- [ ] Exercise single-worker and multi-worker DSP runs.
- [ ] Verify the grouped GDN head permutation.
- [ ] Compare convolution state after each token.
- [ ] Compare gated delta state after each token.
- [ ] Probe odd rows and partial four-row tiles.
- [ ] Re-run layer 0 after fixing the first confirmed mismatch.

### Reduce hybrid overhead

- [ ] Identify the 4 MiB repeated host download.
- [ ] Separate constants from activation traffic in logs.
- [ ] Profile host queue wait times.
- [ ] Measure DSP packing separately from the dot loop.
- [ ] Compare one-row, two-row and four-row tiles.
- [ ] Check alignment of packed activation loads.
- [ ] Estimate VTCM usage for double buffering.
- [ ] Compare smaller weight mapping windows at 32 layers.
- [ ] Compare grouped and alternating attention placements.
- [ ] Retest the layer 3 timing outlier.
- [ ] Record cold and warm DSP startup separately.
- [ ] Add per-layer measurements before extrapolating placement savings.

### Extend quality and power measurements

- [ ] Repeat the 8K probe with FP16 KV on the same cores.
- [ ] Repeat with an independent sequence per length.
- [ ] Move the target fact to the middle of the context.
- [ ] Move the target fact near the end of the context.
- [ ] Vary filler passages to reduce repetition effects.
- [ ] Try multiple target words and report top-1 accuracy.
- [ ] Record the gap between target and winner logits.
- [ ] Add multi-step arithmetic problems with fixed expected answers.
- [ ] Separate raw completion and chat-template evaluations.
- [ ] Evaluate Q8 versus FP16 memory at each context size.
- [ ] Collect calibrated whole-system wattage when available.
- [ ] Measure idle power in the same power mode.
- [ ] Report gross and incremental energy per token separately.
- [ ] Compare sustained decode against short-run throughput.
