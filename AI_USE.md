# AI_USE.md — HW1 (SID4=2096)

1. **Which parts did you use an assistant for, and which did you write yourself?**
   I used an assistant to scaffold the repo structure, write the PyTorch/TensorFlow training
   code in neural_networks.ipynb, write the CUDA kernel in matmul.cu, and write the cuda.ipynb
   driver notebook. I ran everything myself (locally for the neural network notebook, on Colab
   GPU for the CUDA notebook), reviewed the generated code, and made the final calls on what
   numbers and conclusions to report.

2. **Give one specific thing it produced that was wrong — a tensor shape error, a deprecated
   API, a loss function that trained but was wrong, a plausible-looking metric computed
   incorrectly. Paste the wrong output.**
   The assistant initially assumed the diabetes CSV had the standard Pima Indians Diabetes
   header row and an `Outcome` column, writing `df = pd.read_csv("data/diabetes.csv")`. The
   real downloaded file had no header row at all, and its 8 feature columns were already
   min-max scaled to roughly [-1, 1] instead of raw values (e.g. row 1: `-0.294118,0.487437,
   0.180328,-0.292929,0,0.00149028,-0.53117,-0.0333333,0`). Running that original code would
   have silently treated the first data row as column headers and produced a garbage/degenerate
   dataframe.

3. **How did you find out? What did the failure look like?**
   Before running the notebook, I inspected the raw CSV directly (`head`, and a small Python
   script checking min/max per column and unique values of the last column). That showed 9
   columns, no header text, feature ranges of roughly [-1, 1] instead of raw glucose/BMI-style
   values, and a binary {0, 1} last column — inconsistent with the "standard Pima CSV with
   Outcome header" assumption baked into the original loading code.

4. **What did you change, and why does your version work?**
   Changed the loading cell to `pd.read_csv("data/diabetes.csv", header=None, names=COLUMN_NAMES)`
   with `COLUMN_NAMES = [f"feature_{i}" for i in range(8)] + ["Outcome"]`, and removed the
   now-redundant `StandardScaler` step since the features were already scaled in the source
   file. This works because it matches the actual on-disk format of the file instead of an
   assumed one, verified by checking split shapes (531/114/114), class balance across splits,
   and confirming zero NaNs after loading.

   A second, separate issue: the first CUDA run showed the GPU as *slower* than the CPU at
   N=256 (speedup 0.19x), which didn't make sense given N=1024 and N=4096 both showed large
   GPU speedups. I found out by comparing GPU kernel time across sizes — N=256's kernel time
   (111.6ms) was larger than N=1024's (5.9ms), which is backwards for a compute-bound kernel.
   The `nvcc` compile warning about deprecated architecture targeting was the clue: without an
   explicit `-arch` flag, the CUDA driver JIT-compiles the kernel from PTX on its first launch,
   and that one-time cost landed entirely on whichever size ran first (256). I added an untimed
   warm-up kernel launch before the timed section in matmul.cu to move that cost out of the
   measurement, and reran — after the fix, N=256 correctly beat the CPU (32x speedup) and all
   three sizes' kernel times scaled sensibly with N.
