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

Profiler used: TODO (nvprof / Nsight Systems / Nsight Compute)

| Matrix size | CPU (ms) | GPU kernel (ms) | H2D+D2H (ms) | Speedup |
|-------------|----------|------------------|--------------|---------|
| 256         | TODO     | TODO             | TODO         | TODO    |
| 1024        | TODO     | TODO             | TODO         | TODO    |
| 4096        | TODO     | TODO             | TODO         | TODO    |
