# Lab 7 — Model Compression with Pruning and Knowledge Distillation

## 1. Baseline CNN

I trained a CNN with **1,025,866 parameters** on Fashion-MNIST for five epochs. All configurations used the same dataset split of 60,000 training images and 10,000 test images. The baseline CNN served as the reference for compression and as the teacher for knowledge distillation.

## 2. Magnitude Pruning

I compared three pruning methods:

- **Global pruning** ranks weights by absolute value across all convolutional and linear layers.
- **Layer-wise pruning** ranks weights separately within each layer.
- **Structured pruning** removes convolutional filters with the smallest L2 norms and rebuilds the network with fewer channels.

The global and layer-wise sparsity targets were 0%, 25%, 50%, 75%, 90%, and 95%. The structured targets were 10%, 25%, and 50% of filters per convolutional layer. I fine-tuned each configuration for three epochs, keeping the masks fixed for unstructured pruning. The 0% control received the same three extra epochs of training.

![Fashion-MNIST test accuracy after pruning](results/pruning_accuracy.png)

The plot uses the percentage of baseline weights zeroed or removed as its x-axis. For structured pruning, that percentage can differ from the filter target because removing a filter also changes the input dimensions of later layers.

## 3. Latency and Checkpoint Size

I measured median inference latency on the CPU using one image and one thread. I saved each model in dense and CSR formats to compare checkpoint sizes. The latency benchmark used the models' dense inference operators.

Unstructured pruning keeps the original layer dimensions, so dense CPU kernels still process the zeroed weights. CSR can reduce checkpoint size at high sparsity, while its index overhead can make files larger at low sparsity. Structured pruning reduces layer dimensions and therefore reduces the number of operations performed by the dense kernels.

## 4. Knowledge Distillation

I trained two student CNNs with **99,550 parameters** each. Both started with identical weights and saw the same batches over five epochs. The plain student learned from the true labels using cross-entropy. The distilled student also learned from the baseline teacher using KL divergence with temperature **T = 4** and loss weight **α = 0.5**.

## 5. Efficiency Summary and Conclusion

The table compares the four efficiency pillars. Include the six configurations below and add the remaining pruning levels from `results/efficiency_summary.csv` if you want the full sweep in the report.

| Configuration | Data: train / test images | Model: accuracy (%) | Model: parameters | Model: dense / CSR (KiB) | Compute: million MACs/image | Compute: CPU ms/image | Energy: estimated ratio vs. baseline |
|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline teacher | 60,000 / 10,000 | [accuracy] | 1,025,866 | [dense / CSR] | 4.845 | [latency] | 1.000 |
| Global pruning ([target]%) | 60,000 / 10,000 | [accuracy] | 1,025,866 | [dense / CSR] | 4.845 | [latency] | [ratio] |
| Layer-wise pruning ([target]%) | 60,000 / 10,000 | [accuracy] | 1,025,866 | [dense / CSR] | 4.845 | [latency] | [ratio] |
| Structured pruning ([target]% of filters) | 60,000 / 10,000 | [accuracy] | [parameters] | [dense / CSR] | [MACs] | [latency] | [ratio] |
| Plain student | 60,000 / 10,000 | [accuracy] | 99,550 | [dense / CSR] | 1.111 | [latency] | [ratio] |
| Distilled student | 60,000 / 10,000 | [accuracy] | 99,550 | [dense / CSR] | 1.111 | [latency] | [ratio] |

MACs cover the dense convolutional and linear layers. The energy ratio uses model latency divided by baseline latency as a proxy under an equal-average-power assumption. The benchmark measured latency only.

### Conclusion

The smallest unstructured CSR checkpoint came from **[global or layer-wise] pruning at [target]%**. It occupied **[CSR size] KiB** compared with **[dense size] KiB** in dense format, with a measured CPU speedup of **[speedup]×** relative to the baseline.

The fastest structured model removed **[target]%** of filters per convolutional layer, reached **[accuracy]%** test accuracy, and achieved a CPU speedup of **[speedup]×** relative to the baseline.

The distilled student reached **[distilled accuracy]%** test accuracy, compared with **[plain accuracy]%** for the plain student. Distillation changed accuracy by **[signed difference] percentage points** with the same student architecture and parameter count.