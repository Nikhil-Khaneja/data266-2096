# METRICS — HW1 (SID4=2096, SEED=2096, HP_ID=2)

## Part 2: Diabetes NN — test accuracy over 3 seeds (SEED, SEED+1, SEED+2)

| Framework  | Model    | Mean test accuracy | Std |
|------------|----------|---------------------|-----|
| PyTorch    | baseline | 0.6579              | 0.0000 |
| PyTorch    | modified | 0.7602              | 0.0109 |
| TensorFlow | baseline | 0.7632              | 0.0072 |
| TensorFlow | modified | 0.7602              | 0.0041 |

Note: PyTorch baseline (lr=0.001, 30 full-batch epochs) collapses to predicting the majority
class for every test example on all 3 seeds — hence std=0.0000. Loss is still decreasing at
epoch 30 (0.71 -> 0.61) but has not moved past always predicting the majority class in that
many steps. The HP_ID-2 modified model (lr=0.003) actually converges past that point.

## Part 3: CUDA matrix multiplication

GPU: Tesla T4 (Google Colab). Profiler used: nvprof (available on this Colab CUDA image;
the `nsys` fallback was not needed).

| Matrix size | CPU (ms) | GPU kernel (ms) | H2D+D2H (ms) | Speedup |
|-------------|----------|------------------|--------------|---------|
| 256         | 20.32    | 0.23             | 0.39         | 32.35   |
| 1024        | 3353.29  | 7.90             | 4.82         | 263.64  |
| 4096        | 603595.49| 319.19           | 76.15        | 1526.76 |

### Crossover analysis

Across the three required sizes, the GPU already wins at the smallest one tested (N=256:
32x end-to-end speedup), so the measured crossover point is at or below 256. It is not at
size zero because every GPU run pays fixed costs regardless of matrix size: a kernel launch
has API/driver overhead, and every run pays the H2D+D2H transfer cost (~0.4-0.6ms here) even
before the kernel does any work. For a small enough matrix (well under 256, e.g. tens of
elements per side), the O(n^3) compute the GPU can parallelize away shrinks below that fixed
cost, and a single CPU thread doing the same tiny amount of work would win instead. At N=256
the compute already outweighs that fixed overhead, which is why GPU wins there and beyond.
