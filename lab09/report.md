# Lab 09 - Benchmarking and Acceleration Concepts

## 1. Benchmark protocol and environment

I benchmarked the FP32 Fashion-MNIST CNN from Lab 08 on an AMD Ryzen 5 4600H with six physical cores, 12 logical threads, and 15.36 GiB of usable RAM. The laptop ran Windows 10 on AC power with the Balanced power plan. Brave, ChatGPT, Discord, and Steam background processes remained active, so background load was only partially controlled. PyTorch 2.3.1, ONNX Runtime 1.18.0, and CodeCarbon 2.4.2 ran under Python 3.11.

The protocol fixed the model, test inputs, seed, measurement boundary, and comparison criteria before timing. Each configuration used seed 42, ten warm-up calls, and 100 timed calls. Timings cover synchronous forward calls on preloaded inputs. [Benchmark protocol](protocol.md)

## 2. Single-image latency and cold start

| Warm p50 | Warm p95 | Warm p99 | Warm throughput | First forward pass |
|---:|---:|---:|---:|---:|
| 0.786 ms | 1.056 ms | 1.214 ms | 1,216 images/s | 36.834 ms |

The first forward pass took about **46.9 times** the warm median. Model loading occurred before timing. Lazy operator initialization and cold caches could contribute to the first-call cost. The benchmark did not isolate their individual effects.

![Histogram of warm single-image latency with percentile markers](results/latency_histogram.png)

## 3. Batch scaling

| Batch size | Throughput (images/s) | Median batch latency (ms) |
|---:|---:|---:|
| 1 | 1,281 | 0.759 |
| 2 | 1,346 | 1.465 |
| 4 | 1,683 | 2.354 |
| 8 | 1,978 | 4.028 |
| 16 | 2,200 | 7.264 |
| 32 | 2,289 | 13.934 |
| 64 | 2,300 | 27.285 |
| 128 | 2,346 | 53.738 |

Throughput began to level off around batch 32. It still increased through batch 128, the largest tested batch. That increase from batch 32 was only **2.46%**, while median batch latency rose from 13.934 to 53.738 ms.

![Throughput by batch size](results/batch_throughput.png)

## 4. CPU thread scaling

| Threads | Median single-image latency (ms) | Measured speedup | Ideal speedup |
|---:|---:|---:|---:|
| 1 | 0.751 | 1.00× | 1× |
| 2 | 0.597 | 1.26× | 2× |
| 4 | 0.580 | 1.29× | 4× |
| 8 | 0.565 | 1.33× | 8× |
| 12 | 0.669 | 1.12× | 12× |

Eight threads gave the lowest median latency. Four threads gave the highest average throughput in this sweep, about 1,648 images/s. The decline at 12 threads is consistent with limited parallel work and the cost of coordinating threads for a small input.

![Measured thread speedup and the ideal linear reference](results/thread_speedup.png)

## 5. Roofline-style analysis

AMD publishes a 3.0 GHz base clock and DDR4-3200 support for the Ryzen 5 4600H. Two 256-bit FMA units per Zen 2 core process eight FP32 lanes apiece and count a multiply and an add as two operations. With six cores, the theoretical base-clock peak is **576 GFLOP/s**. Assuming two 64-bit DDR4-3200 channels, the theoretical bandwidth is **51.2 GB/s**, which puts the ridge at **11.25 FLOP/byte**. These ceilings are derived from published specifications and architecture information. The memory channel configuration and sustained CPU frequency were not measured. [AMD CPU specifications](https://www.amd.com/en/support/downloads/drivers.html/processors/ryzen/ryzen-4000-series/amd-ryzen-5-4600h.html) · [Zen 2 architecture reference](https://orbilu.uni.lu/bitstream/10993/44603/1/2020-10-23_Best-Practice-Guide-Modern-Processors-Accelerators.pdf#page=70) · [Roofline paper](https://escholarship.org/uc/item/5tz795vq)

| FP32 workload | Median time (ms) | FLOP/byte | GFLOP/s | Effective GB/s | Roofline classification |
|---|---:|---:|---:|---:|---|
| Matrix multiply 128 × 128 | 0.0236 | 21.33 | 177.72 | — | Compute-bound |
| Matrix multiply 256 × 256 | 0.1242 | 42.67 | 270.27 | — | Compute-bound |
| Matrix multiply 512 × 512 | 0.8167 | 85.33 | 328.70 | — | Compute-bound |
| Matrix multiply 1,024 × 1,024 | 8.0684 | 170.67 | 266.16 | — | Compute-bound |
| Matrix multiply 2,048 × 2,048 | 57.6731 | 341.33 | 297.88 | — | Compute-bound |
| Vector add, 32 million elements | 16.0923 | 0.0833 | 1.99 | 23.86 | Memory-bound |

Matrix multiplication used `2n³ / t` and a minimum traffic estimate of `12n²` bytes. Its highest observed rate was 328.70 GFLOP/s, or 57.1% of the theoretical compute peak. Vector addition used `12N / t`, including two reads and one write per float. It reached 23.86 GB/s, or 46.6% of the theoretical DDR4 ceiling. The compute and memory labels describe where each workload falls in the model. Kernel overhead, cache behavior, and extra memory traffic can explain part of the gap to the ceilings.

![FP32 roofline with all measured workloads](results/roofline.png)

## 6. Energy and carbon estimates

| CodeCarbon tracking window | Elapsed time (s) | Energy (kWh) | Emissions (kg CO₂e) |
|---|---:|---:|---:|
| Training, one epoch on 2,048 images | 1.398 | 1.51437 × 10⁻⁵ | 9.58941 × 10⁻⁶ |
| Inference, 10,000 single-image passes | 7.831 | 8.44477 × 10⁻⁵ | 5.34747 × 10⁻⁵ |

CodeCarbon ran in offline machine mode with Poland's grid profile and one-second power sampling. It used a constant 27 W CPU estimate, modeled RAM power, and included idle GPU draw even though both workloads ran on the CPU. The short windows and active background processes limit repeatability. The two workloads process different numbers of images, and the longer inference window consumed more total estimated energy in this trial. [CodeCarbon results](results/emissions.csv) · [CodeCarbon methodology](https://docs.codecarbon.io/3.2/explanation/methodology/)

## 7. PyTorch versus ONNX Runtime

Both CPU runtimes received the same input and used one intra-op thread. The logits agreed within the protocol tolerance on 32 test images, with a maximum absolute difference of 0.00000477 and 32 matching predictions.

| Runtime | p50 (ms) | p95 (ms) | p99 (ms) | Throughput (images/s) |
|---|---:|---:|---:|---:|
| PyTorch | 0.778 | 0.942 | 1.153 | 1,251 |
| ONNX Runtime | 0.266 | 0.401 | 0.457 | 3,436 |

Across ten paired blocks, the median paired difference (PyTorch minus ONNX Runtime) was **0.500 ms**. The descriptive 95% block-bootstrap interval was **0.496 to 0.512 ms**. The larger block-median IQR was 0.054 ms. The interval excluded zero and the difference exceeded that IQR, so ONNX Runtime's advantage exceeded run-to-run variation under this protocol on this machine.

![Runtime latency medians over ten paired blocks](results/runtime_comparison.png)

## Reproduce the benchmark

From the repository root, use a Python 3.11 environment and run these commands. The download flag is only needed if Fashion-MNIST is missing.

```bash
python -m pip install -r lab09/requirements.txt
python lab09/src/lab09.py --download
```

Use `--data-dir` to point to a different directory containing the `FashionMNIST` dataset. The run writes the [summary metrics](results/metrics.json), [individual timings](results/measurements.csv), figures, and CodeCarbon measurements to `lab09/results/`.
