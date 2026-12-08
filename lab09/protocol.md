# Lab 09 - Benchmark protocol

## Workload and setup

- Use the Lab 08 FP32 Fashion-MNIST CNN checkpoint and its matching ONNX export. Set PyTorch to evaluation mode, disable gradients, and run both runtimes on the CPU.
- Set seed 42. Select inputs from the official Fashion-MNIST test split with a seeded permutation and materialize them as contiguous FP32 NCHW tensors before timing. Use the same first image for every single-sample comparison.
- Plug the laptop into AC power, keep the same power plan, and close idle applications where possible. Record AC status, CPU, core count, OS, library versions, and any background activity that remains. Run the measurements sequentially with no concurrent benchmark jobs.

## Measurement procedure

| Experiment | Settings and measurement boundary |
|---|---|
| Latency and cold start | One CPU thread, batch 1. Measure the first forward pass separately after checkpoint loading. Warm up with 10 calls, then time 100 individual synchronous forward passes with a monotonic high-resolution wall clock. Report p50, p95, and p99 and plot the distribution of warm timings. Exclude checkpoint loading and input preparation. |
| Batch scaling | One CPU thread. Test batches of 1, 2, 4, 8, 16, 32, 64, and 128 using a prefix of the same input sequence. Use 10 warm-ups and 100 timed calls for each point. Compute images/s as total images divided by total timed duration. Report the highest observed throughput and what happens at larger batches. |
| Thread scaling | Fix batch 1. Test 1, 2, 4, 8, and the maximum logical CPU count, in that order. Use 10 warm-ups and 100 timed calls per setting. Divide the one-thread p50 by each setting's p50. Plot this speedup and the ideal line where speedup equals threads. Use one inter-op thread. |
| Runtime comparison | Fix batch 1 and one intra-op and inter-op thread for both runtimes. Check logits and predicted labels on 32 held-out images with absolute and relative tolerances of 0.0001. Collect 10 paired blocks per runtime, alternating which runtime goes first. Use 10 warm-ups and 100 timed calls for each runtime in each block. Report p50, p95, p99, and throughput for the pooled calls, and retain every block median. Bootstrap the median paired difference across blocks with seed 42 and 10,000 resamples. Call the difference larger than run-to-run variation only if this descriptive 95% interval excludes zero and the absolute paired median difference exceeds the larger of the two runtimes' block-median IQRs. |

## Roofline-style experiment

Run FP32 matrix multiplication at sizes 128, 256, 512, 1,024, and 2,048 and FP32 element-wise addition on two vectors of 32 million elements. Use one intra-op thread per physical core and preallocate inputs and output. Apply 10 warm-ups and 100 timed calls per case, and use median call time. Count `2*n^3` FLOPs for matrix multiplication and `3*4*N` bytes for addition. Count a minimum of `3*4*n^2` bytes for matrix multiplication and one FLOP per element for addition.

Derive FP32 compute peak from AMD's published base clock and core count and the Zen 2 AVX2 FMA issue rate. Derive a theoretical memory ceiling from the supported DDR4 transfer rate and two 64-bit channels. Record those assumptions and use the ridge point (compute peak divided by memory bandwidth) to classify the workloads. Compare achieved rates with the corresponding ceilings. Cache residency, write allocation, and low utilization can change observed performance.

## Energy and emissions

Use CodeCarbon in offline mode with Poland's grid-intensity profile and a one-second sampling interval. Track one CPU training run of one epoch on 2,048 seeded Fashion-MNIST training images (batch 64, four threads, Adam, FP32) and one CPU inference run over the 10,000 test images (batch 1, one thread, same pretrained CNN as the benchmarks). Prepare the inputs outside both tracking windows. Report elapsed time, estimated energy in kWh, and estimated emissions in kg CO2e for each workload. Record the measurement method and limitations.

Protocol structure follows the [Machine Learning Systems benchmarking reference](https://harvard-edge.github.io/cs249r_book_dev/explore/framework-reference.html).
