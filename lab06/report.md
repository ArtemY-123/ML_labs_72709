# Lab 06 - Training Efficiency and Experiment Tracking

## 1. Setup

The experiment trained a PyTorch CNN on Fashion-MNIST. It used 55,000 images for training, 5,000 for validation, and 10,000 for testing. The training and validation split used seed 42. The CNN used two convolutional blocks with ReLU and max pooling, followed by a linear classifier for the ten clothing categories. MLflow recorded experiment settings, metrics, and artifacts. [Configuration](src/config.yaml)

## 2. Baseline

The baseline trained for five epochs using Adam at a learning rate of 0.001, a batch size of 128, and zero data loader workers. From epoch 1 to epoch 5, training accuracy increased from 81.04% to 90.66%, and validation accuracy increased from 86.06% to 89.78%. The final model achieved **89.49% test accuracy** with a test loss of **0.2904**. [Epoch metrics](results/tables/baseline.csv) · [MLflow database](results/mlflow.db)

## 3. Training profile

| Phase | Time (s) | Share of timed phases |
|---|---:|---:|
| Data loading | 17.59 | 59.54% |
| Forward pass | 5.51 | 18.66% |
| Backward pass | 5.86 | 19.85% |
| Optimizer step | 0.58 | 1.96% |

Data loading consumed the largest share of the profiled epoch. Convolution backward was the most expensive individual tensor operation by self CPU time in the saved operator table. [Profiling chart](results/plots/profiling.png) · [Timing table](results/tables/profiling.csv) · [Operator summary](results/profile/operators.txt)

## 4. Data loader workers

Each worker setting ran for one epoch at batch size 128.

| Workers | Training throughput (images/s) |
|---:|---:|
| 0 | 653 |
| 1 | 4,692 |
| 2 | 6,303 |
| 4 | 5,015 |
| 8 | 6,753 |

Eight workers gave the highest measured throughput in this sweep, about 10.34 times the zero-worker run. All five settings reached 85.60% test accuracy after one epoch. The zero-worker baseline run used a separate timing window, so the speed ratio uses the matched one-epoch worker measurements. [Throughput chart](results/plots/worker_throughput.png) · [Worker results](results/tables/workers.csv)

## 5. Batch size and remaining experiments

| Configuration | Epochs | Final validation accuracy | Test accuracy | Training throughput (images/s) | Peak reported memory (MiB) |
|---|---:|---:|---:|---:|---:|
| Baseline, batch 128 | 5 | 89.78% | 89.49% | 2,989 | 661.1 |
| Batch 32 | 5 | 90.14% | 90.19% | 715 | 3,650.3 |

The completed batch-32 run improved test accuracy by 0.70 percentage points relative to the baseline. Its reported throughput was lower, and its peak memory varied considerably across epochs. Both are measurements from separate runs, so the incomplete sweep gives limited evidence about the effect of batch size. The batch-64 run stopped after recording two epochs, with 88.34% validation accuracy in epoch 2. [Batch-32 epoch metrics](results/tables/batch_32.csv) · [MLflow database](results/mlflow.db)

The saved results end during the batch-size sweep. The script also implements SGD and Adam comparisons across three learning-rate schedulers, a comparison of batch size 256 with four accumulated batches of 64, and a comparison of uninterrupted training with a restart from the epoch-3 checkpoint. Those three comparisons still need measured results.

## 6. Reproducibility

Run these commands from the repository root.

```bash
cd lab06/src
python lab06.py
```

The script reads `config.yaml` from the current directory and writes a new run under `lab06/src/results/` with the checked-in settings. The existing run artifacts linked above are under `lab06/results/`.
