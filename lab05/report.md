# Lab 05 - Automatic Differentiation and PyTorch Benchmarks

## 1. Scalar automatic differentiation

The custom `Value` class stores a scalar, its gradient, its parent nodes, and the local derivative for each operation. Calling `backward()` seeds the output gradient with 1 and visits the computation graph in reverse topological order, accumulating contributions along every path.

For `ReLU((a*b + c)^2)` at `(a, b, c) = (2, 3, 1)`, the inner term is 7 and the output is 49. ReLU has derivative 1 at this positive input. Applying the chain rule gives gradients `2*7*3 = 42` for `a`, `2*7*2 = 28` for `b`, and `2*7 = 14` for `c`. The shared-node test `ReLU(x*x + x)` gave a gradient of 5 at `x = 2`, confirming that repeated uses of the same value contribute to its gradient.

## 2. Gradient verification

The custom gradients matched PyTorch's double-precision autograd for all three tested inputs. The maximum absolute error against centered finite differences with a step of `1e-6` was `3.0734e-10`, below the `1e-6` tolerance.

## 3. Binary classification on Two Moons

Both implementations used the same 100 standardized samples from `make_moons` with noise 0.15 and seed 42. The network had two inputs, eight ReLU hidden units, and one sigmoid output. Both runs started from identical weights and used binary cross-entropy and full-batch gradient descent for 20 epochs at a learning rate of 0.5.

| Implementation | Training accuracy | Median training time over five runs |
|---|---:|---:|
| Custom scalar autograd | 86.00% | 0.546461 s |
| PyTorch autograd | 86.00% | 0.007807 s |

PyTorch finished about 70 times faster in this CPU run. Its tensor operations process the batch together, while the custom implementation builds a Python computation graph for individual scalar operations. Accuracy was measured on the training samples, so this experiment checks the two implementations on the same data.

## 4. Eager execution, tracing, and memory layout

Eager and traced inference produced a maximum absolute output difference of 0.0 on the checked input. The memory-layout benchmark used equal `(1024, 512)` tensors with strides `(512, 1)` for the contiguous copy and `(1024, 2)` for the strided view. The timed operation multiplied the tensor by 1.2, applied ReLU, and summed each row. The timings exclude creation of the contiguous copy.

| Benchmark | First configuration | Second configuration |
|---|---:|---:|
| Inference on 2,048 inputs | Eager 0.082098 ms | Traced 0.080752 ms |
| Multiply, ReLU, and row sum | Contiguous 0.627352 ms | Strided 0.844441 ms |

Tracing gave a small speed difference in this workload. The strided view took about 1.35 times as long as the contiguous tensor. These are medians after warm-up from a single-threaded CPU run and can vary by machine.

## 5. Reproducibility

Run this command from the repository root.

```bash
python lab05/src/lab05.py
```

The script prints the gradient checks and benchmark results. With an interactive Matplotlib backend, it displays three timing comparisons and the training loss curves.
