# Lab 08 — Quantization and Export

**Student:** Artem Yuhai  
**Student ID:** 72709

## 1. Objective

This lab evaluates how post-training quantization, pruning, and knowledge distillation affect the accuracy, inference latency, and checkpoint size of a Fashion-MNIST classifier. It also checks that an exported ONNX model reproduces the original PyTorch outputs within the required tolerance.

The experiments reused the baseline CNN and the distilled student checkpoint from Lab 07. All seven variants were evaluated on the same Fashion-MNIST test set. Latency is the median of 100 single-image CPU inferences after 20 warm-up runs, using one thread. Model size is the saved checkpoint size in KiB.

## 2. Manual quantization

I quantized the weights of the baseline model’s second convolutional layer using symmetric quantization with zero-point 0. For a bit width \(b\), I used the symmetric integer range \([-Q,Q]\), where \(Q=2^{b-1}-1\). The scale was the maximum absolute weight divided by \(Q\).

For each weight \(w\), I divided by the scale, rounded to the nearest integer, and clipped to the selected integer range. To reconstruct the weight, I multiplied the integer by the same scale. In per-tensor quantization, all weights shared one scale. In per-channel quantization, each output channel had its own scale.

For example, with 8-bit per-tensor quantization, a weight of approximately `-0.027325` and a scale of `0.004604` give `round(-0.027325 / 0.004604) = -6`. The reconstructed weight is approximately `-6 × 0.004604 = -0.027625`. I calculated mean squared error (MSE) across the entire tensor by averaging the squared differences between the original and reconstructed weights.

| Bit width | Symmetric integer range | Per-tensor MSE | Per-channel MSE |
|---|---:|---:|---:|
| 8 | −127 to 127 | 1.778833e-06 | 6.032477e-07 |
| 4 | −7 to 7 | 6.018630e-04 | 1.988395e-04 |
| 2 | −1 to 1 | 6.967294e-03 | 5.198563e-03 |

The reconstruction error increased as the bit width decreased because fewer integer levels were available. Per-channel scaling reduced MSE at every tested bit width. At 8 bits, it reduced MSE by about 66% because channels with smaller weights could use a finer scale. The 4-bit and 2-bit experiments simulated the integer ranges for the error analysis.

[Manual quantization results](results/manual_quantization.csv)

## 3. Dynamic and static post-training quantization

Both quantization methods used PyTorch’s `fbgemm` backend. Dynamic quantization converted the weights of the supported linear layers to INT8 and calculated activation quantization parameters during inference.

Static quantization estimated activation ranges before inference. I sampled 500 Fashion-MNIST training images without replacement using seed 42, then ran them through the prepared model to collect activation statistics. Representative calibration images matter because the observed ranges determine how future activations are mapped to integers. A range that is too narrow can clip values, while a range that is too wide leaves fewer levels to represent typical values accurately.

Dynamic quantization achieved **90.68%** accuracy and reduced the checkpoint to **1,062.455 KiB**. Static quantization achieved **90.47%** accuracy with a **1,017.717 KiB** checkpoint and lower measured latency, **0.556 ms** versus **0.697 ms**.

[Calibration settings](results/calibration.json)

## 4. ONNX export and validation

I exported the FP32 baseline with `torch.onnx.export` and ran it using ONNX Runtime’s CPU execution provider. I compared the PyTorch and ONNX output logits on the same 32 test images.

| Metric | Result |
|---|---:|
| Validation images | 32 |
| Maximum absolute output error | 5.722 × 10⁻⁶ |
| Required tolerance | 1 × 10⁻⁴ |
| Validation | Passed |
| Median ONNX Runtime latency | 0.231 ms/image |
| ONNX model size | 4,008.656 KiB |

The maximum absolute difference was below the required tolerance. ONNX Runtime also ran the exported baseline faster than PyTorch in this single-image CPU benchmark.

[ONNX validation results](results/onnx_validation.json)

## 5. Model comparison and deployment

I removed 25% of the output channels from each convolutional layer and fine-tuned the resulting model for one epoch. The two combined variants applied static INT8 quantization to the pruned model and the distilled student.

| Model variant | Test accuracy (%) | Median CPU latency (ms/image) | Checkpoint size (KiB) |
|---|---:|---:|---:|
| Baseline | 90.77 | 0.711 | 4,010.387 |
| Pruned | 91.65 | 0.511 | 2,998.113 |
| Distilled | 89.05 | 0.282 | 391.898 |
| Dynamic quantization | 90.68 | 0.697 | 1,062.455 |
| Static quantization | 90.47 | 0.556 | 1,017.717 |
| Pruned + static quantization | 91.70 | 0.501 | 764.426 |
| Distilled + static quantization | 89.06 | 0.438 | 107.514 |

[Full model comparison](results/variant_comparison.csv)

![Test accuracy versus CPU inference latency](results/accuracy_vs_latency_ms.png)

![Test accuracy versus checkpoint size](results/accuracy_vs_size_kib.png)

| Deployment target | Selected variant | Reason |
|---|---|---|
| Cloud | Pruned + static quantization | It had the highest measured accuracy at 91.70%. |
| Edge | Pruned + static quantization | It had the lowest latency among variants that met the 89.77% accuracy threshold. |
| Mobile | Pruned + static quantization | It had the smallest checkpoint among variants that met the same accuracy threshold. |
| TinyML | Distilled + static quantization | Its 107.514 KiB checkpoint was within the illustrative 256 KiB budget. Deployment still requires checking the converted model’s flash usage, working RAM, and operator support on the target microcontroller. |

The edge and mobile threshold allowed a drop of up to one percentage point from the baseline. All timings were measured on the lab computer’s CPU, so these deployment choices are candidates for testing on the target devices.

## 6. Individual project milestone

I reused the Lab 04 data pipeline to train a logistic regression baseline on the UCI Adult dataset, OpenML version 2. I used the configured stratified split with seed 42 and removed duplicate records from the training partition. The final training set contained 34,165 rows and the test set contained 14,653 rows.

The baseline achieved **85.40% accuracy** and an **F1 score of 0.6601**. The trained pipeline and metrics were committed in `61dfb69` (`Complete Lab 08 project milestone`).

- [Trained baseline pipeline](results/project/baseline_pipeline.joblib)
- [Project metrics](results/project/metrics.json)

## 7. Conclusion

Pruning followed by static quantization gave the best accuracy in this experiment. Compared with the baseline, its checkpoint was about **81% smaller**, its median CPU latency was about **30% lower**, and its test accuracy was **0.93 percentage points higher**. The distilled and quantized model achieved the smallest checkpoint at **107.514 KiB**, with an accuracy of **89.06%**. The results show why checkpoint size, latency, and accuracy need to be measured separately. For example, quantizing the distilled model made its checkpoint smaller while increasing its measured CPU latency.