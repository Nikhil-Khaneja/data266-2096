import ast
import nbformat as nbf

part2 = nbf.read("tools/_part2.ipynb", 4).cells
nb = nbf.v4.new_notebook(); C = nb.cells
import os
STAGE_MAX = int(os.environ.get("HW12_STAGE", "99")); CUR = [1]
def S(n): CUR[0] = n
def _add(c): c.metadata["stage"] = CUR[0]; C.append(c)
md = lambda s: _add(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: _add(nbf.v4.new_code_cell(s.strip()))

md("""
# HW12 -- GPTQ quantization and knowledge distillation (Colab, T4 GPU)

- **Part 1** -- GPTQ 4-bit quantization of `facebook/opt-125m` (pinned revision), compared with the fp16 base on
  Wikitext2 perplexity, p50/p95 latency, peak GPU memory and on-disk size.
- **Part 2** -- distil the instructor's fine-tuned BERT-base AG News teacher (`teacher_model/`) into
  `distilbert-base-uncased` with a CE + temperature-KL loss.

Run on a Colab **T4 GPU** runtime. Upload `teacher_model.zip` to `/content` before Part 2.
""")
md("""
## Step 0 -- Environment verification and personal parameters

Same Step 0 convention as the rest of this repo: print the environment, declare the SID4-derived personal
parameters, fix the seed everywhere. Only `SEED` is used in this assignment.
""")
code("""
import subprocess, sys
# gptqmodel pulls a newer torch (CUDA 13.2); the preinstalled torchaudio/torchvision (CUDA 13.0) then no longer match and
# break `import transformers` (audio_utils imports torchaudio). Neither is needed here, so remove them. Restart the
# runtime after this cell if torch was already imported.
for cmd in (["install", "-q", "gptqmodel", "datasets", "scikit-learn", "accelerate"], ["uninstall", "-y", "-q", "torchaudio", "torchvision"]):
    r = subprocess.run([sys.executable, "-m", "pip"] + cmd, capture_output=True, text=True)
    print(" ".join(cmd[:2]), "->", r.returncode, r.stderr[-300:])
""")
code("""
import os, sys, platform, random, time, json, math, shutil, glob, gc
import numpy as np, torch

SID4 = 2096
SEED = SID4                 # 2096
SLICE = SID4 % 100          # 96  (not used)
HP_ID = SID4 % 3            # 2   (not used)
CLS_A, CLS_B = SID4 % 10, (SID4 // 10) % 10   # not used
print(f"SID4={SID4} SEED={SEED} SLICE={SLICE} HP_ID={HP_ID} CLS_A={CLS_A} CLS_B={CLS_B}")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
os.environ["PYTHONHASHSEED"] = str(SEED)

import transformers, datasets, pandas as pd, matplotlib
import matplotlib.pyplot as plt
import importlib.metadata as im
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("python      ", sys.version.split()[0]); print("platform    ", platform.platform())
print("torch       ", torch.__version__, "| device:", DEVICE, "| cuda:", torch.version.cuda)
if DEVICE == "cuda":
    p = torch.cuda.get_device_properties(0)
    print("gpu         ", p.name, f"{p.total_memory/1e9:.1f} GB", f"sm_{p.major}{p.minor}")
print("transformers", transformers.__version__); print("datasets    ", datasets.__version__)
print("gptqmodel   ", im.version("gptqmodel"))
HERE = os.path.abspath(".")
RES, FIG, CACHE = [os.path.join(HERE, d) for d in ("results", "figures", "local_data")]
for d in (RES, FIG, CACHE): os.makedirs(d, exist_ok=True)
""")

S(2)
md("""
# Part 1 -- LLM optimisation with GPTQ

**Base model:** `facebook/opt-125m`, pinned to an exact revision (printed below). The same checkpoint is used for the
unquantized and the GPTQ runs. **Data:** Wikitext2 (`Salesforce/wikitext`, `wikitext-2-raw-v1`) -- the *train* split is
used only for GPTQ calibration, the *test* split only for perplexity evaluation.

**Quantization:** 4-bit, group size 128, GPTQ with 128 calibration sequences of 512 tokens.
""")
code("""
from huggingface_hub import HfApi
from transformers import AutoTokenizer, AutoModelForCausalLM
MODEL_ID = "facebook/opt-125m"
REVISION = HfApi().model_info(MODEL_ID).sha            # exact commit of the base model
print("MODEL_ID", MODEL_ID, "| REVISION", REVISION)
BITS, GROUP, N_CAL, CAL_LEN, PPL_LEN = 4, 128, 128, 512, 2048
tok1 = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
wt = {s: datasets.load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split=s) for s in ("train", "test")}
print({k: len(v) for k, v in wt.items()})

# calibration: 128 random 512-token windows from the TRAIN split
train_ids1 = tok1("\\n\\n".join(wt["train"]["text"]), return_tensors="pt").input_ids[0]
g = np.random.default_rng(SEED)
starts = g.integers(0, len(train_ids1) - CAL_LEN - 1, N_CAL)
calib = [{"input_ids": train_ids1[s:s+CAL_LEN].tolist(), "attention_mask": [1]*CAL_LEN} for s in starts]
# evaluation text: the TEST split, concatenated and cut into non-overlapping 2048-token blocks
test_ids1 = tok1("\\n\\n".join(wt["test"]["text"]), return_tensors="pt").input_ids
print("calibration seqs:", len(calib), "x", CAL_LEN, "| test tokens:", test_ids1.shape[1], "->", test_ids1.shape[1] // PPL_LEN, "blocks of", PPL_LEN)
""")
md("### 1.1 Base model (fp16): save a copy, perplexity")
code("""
def dir_size_mb(path):
    return sum(os.path.getsize(f) for f in glob.glob(os.path.join(path, "*")) if f.endswith((".safetensors", ".bin", ".pt"))) / 1e6

BASE_DIR, Q_DIR = os.path.join(CACHE, "opt125m_fp16"), os.path.join(CACHE, "opt125m_gptq_w4g128")
base = AutoModelForCausalLM.from_pretrained(MODEL_ID, revision=REVISION, torch_dtype=torch.float16).to(DEVICE).eval()
base.save_pretrained(BASE_DIR, safe_serialization=True); tok1.save_pretrained(BASE_DIR)

@torch.no_grad()
def perplexity(fwd, ids=test_ids1, L=PPL_LEN):
    n = ids.shape[1] // L; nll = 0.0
    for i in range(n):
        x = ids[:, i*L:(i+1)*L].to(DEVICE)
        logits = fwd(x).float()
        nll += torch.nn.functional.cross_entropy(logits[0, :-1], x[0, 1:], reduction="sum").item()
    return math.exp(nll / (n * (L - 1)))

ppl_base = perplexity(lambda x: base(x).logits)
print(f"base fp16 Wikitext2 test perplexity: {ppl_base:.3f}")
""")
S(3)
md("### 1.2 GPTQ quantization (calibrated on Wikitext2 train)")
code("""
from gptqmodel import GPTQModel, QuantizeConfig, CalibrationConfig, RuntimeConfig
# Colab has 2 vCPUs: GPTQModel's default cpu_workers (= cpus // 2 = 1) is below its model-loader pool size (2), so set it explicitly
RUNTIME = RuntimeConfig(cpu_workers=2)
t0 = time.time()
qm = GPTQModel.load(MODEL_ID, QuantizeConfig(bits=BITS, group_size=GROUP), runtime=RUNTIME)
qm.quantize(CalibrationConfig(dataset=calib, batch_size=4))
quant_seconds = time.time() - t0
qm.save(Q_DIR); tok1.save_pretrained(Q_DIR)
print(f"quantization wall time: {quant_seconds:.0f}s | saved to {Q_DIR}"); print(os.listdir(Q_DIR))
del qm; gc.collect(); torch.cuda.empty_cache()
""")
code("""
qmodel = GPTQModel.load(Q_DIR, device=DEVICE, runtime=RUNTIME)
print("loaded quantized model;", type(qmodel.model).__name__)
ppl_q = perplexity(lambda x: qmodel.model(x).logits)
print(f"GPTQ-{BITS}bit Wikitext2 test perplexity: {ppl_q:.3f}  (base {ppl_base:.3f}, delta {ppl_q-ppl_base:+.3f})")
""")
S(4)
md("""
### 1.3 Latency, peak GPU memory, on-disk size

Same hardware, same prompts for both models. Latency = wall time of one `generate` call (prompt of 128 Wikitext2-test
tokens, 64 new tokens, batch 1, greedy) after 5 warm-up calls, 50 timed calls, p50/p95 reported. We also report
forward-only latency on a 512-token input. Peak memory is `torch.cuda.max_memory_allocated` after resetting the counter
for each model (the base model is unloaded before the quantized one is measured; its measurement includes its own
weights, activations, KV cache and the perplexity pass).
""")
code("""
prompt = test_ids1[:, :128].to(DEVICE)
x512 = test_ids1[:, :512].to(DEVICE)
gen_kw = dict(max_new_tokens=64, min_new_tokens=64, do_sample=False, pad_token_id=tok1.pad_token_id)
sync = torch.cuda.synchronize if DEVICE == "cuda" else (lambda: None)

def bench(gen_fn, fwd_fn, n=50, warm=5):
    for _ in range(warm): gen_fn(); fwd_fn()
    g_t, f_t = [], []
    for _ in range(n):
        sync(); t = time.perf_counter(); gen_fn(); sync(); g_t.append((time.perf_counter() - t) * 1000)
    for _ in range(n):
        sync(); t = time.perf_counter(); fwd_fn(); sync(); f_t.append((time.perf_counter() - t) * 1000)
    pct = lambda a, q: float(np.percentile(a, q))
    return dict(gen_p50_ms=pct(g_t, 50), gen_p95_ms=pct(g_t, 95), fwd_p50_ms=pct(f_t, 50), fwd_p95_ms=pct(f_t, 95),
                tok_per_s=64 / (pct(g_t, 50) / 1000))

results1 = []
# ---- base fp16 ----
gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    r = bench(lambda: base.generate(prompt, **gen_kw), lambda: base(x512))
    perplexity(lambda x: base(x).logits)
r.update(model="base fp16", perplexity=ppl_base, peak_gpu_mem_mb=torch.cuda.max_memory_allocated() / 1e6, disk_mb=dir_size_mb(BASE_DIR))
results1.append(r)
del base; gc.collect(); torch.cuda.empty_cache()

# ---- GPTQ ----
torch.cuda.reset_peak_memory_stats()
with torch.no_grad():
    r = bench(lambda: qmodel.generate(input_ids=prompt, **gen_kw), lambda: qmodel.model(x512))
    perplexity(lambda x: qmodel.model(x).logits)
r.update(model=f"GPTQ int{BITS} g{GROUP}", perplexity=ppl_q, peak_gpu_mem_mb=torch.cuda.max_memory_allocated() / 1e6, disk_mb=dir_size_mb(Q_DIR))
results1.append(r)

df1 = pd.DataFrame(results1)[["model", "perplexity", "gen_p50_ms", "gen_p95_ms", "fwd_p50_ms", "fwd_p95_ms", "tok_per_s", "peak_gpu_mem_mb", "disk_mb"]]
df1["size_ratio"] = df1["disk_mb"] / df1.loc[0, "disk_mb"]; df1["speedup_gen_p50"] = df1.loc[0, "gen_p50_ms"] / df1["gen_p50_ms"]
df1.to_csv(os.path.join(RES, "part1_gptq_summary.csv"), index=False)
json.dump(dict(model_id=MODEL_ID, revision=REVISION, bits=BITS, group_size=GROUP, n_calib=N_CAL, calib_len=CAL_LEN, ppl_len=PPL_LEN,
               quantize_seconds=quant_seconds, device=DEVICE, gpu=torch.cuda.get_device_name(0) if DEVICE == "cuda" else None,
               gptqmodel=im.version("gptqmodel"), torch=torch.__version__, results=results1),
          open(os.path.join(RES, "part1_run_stats.json"), "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
df1.round(3)
""")
code("""
fig, ax = plt.subplots(1, 4, figsize=(17, 3.6)); nm = ["base fp16", f"GPTQ int{BITS}"]
for a_, col, t in zip(ax, ["perplexity", "gen_p50_ms", "peak_gpu_mem_mb", "disk_mb"],
                      ["Wikitext2 perplexity", "generate p50 latency (ms)", "peak GPU memory (MB)", "on-disk size (MB)"]):
    a_.bar(nm, df1[col]); a_.set_title(t); a_.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "part1_gptq.png"), dpi=130); plt.show()
del qmodel; gc.collect(); torch.cuda.empty_cache()
""")
md("""
## Part 1 findings

Recorded run: Colab **Tesla T4**, `facebook/opt-125m` @ `27dcfa74d334bc871f3234de431e71c6eeba5dd6`, GPTQ 4-bit / group 128 /
128 Wikitext2-train calibration sequences, GPTQModel 7.12.2 (auto-selected ExLlamaV2 kernel). Perplexity is over the 140
non-overlapping 2048-token blocks of Wikitext2 test.

| | base fp16 | GPTQ int4 g128 | change |
|---|---|---|---|
| Wikitext2 perplexity | 27.656 | 30.976 | +3.32 (+12.0 %) |
| generate p50 / p95 latency (64 new tokens) | 582 / 777 ms | 986 / 1370 ms | **1.69x / 1.76x slower** |
| forward p50 / p95 (512 tokens) | 10.2 / 13.2 ms | 19.2 / 24.2 ms | 1.88x slower |
| throughput | 109.9 tok/s | 64.9 tok/s | 0.59x |
| peak GPU memory | 1412 MB | 1155 MB | -18 % |
| on-disk size | 250.5 MB | 125.1 MB | -50.1 % |

* **Accuracy:** 4-bit GPTQ costs +3.3 perplexity (12 % relative). That is the expected cost for a 125M-parameter model, which
  has little redundancy to spare; the base fp16 number (27.66) matches the published OPT-125M Wikitext2 figure, so the
  evaluation harness is sound.
* **Size:** the checkpoint halves rather than shrinking 4x, because the token embedding (50,272 x 768 = 38.6M params, 77 MB in
  fp16), position embeddings and LayerNorms stay in fp16; only the 72 linear layers are packed to int4.
* **Memory:** peak memory falls only 18 %. For a model this small the weights are 250 MB against a 1.4 GB peak that is dominated
  by the 2048-token fp32 logits (2048 x 50,272 x 4 B = 412 MB), activations and the KV cache, none of which GPTQ shrinks.
* **Speed - GPTQ was slower here, not faster.** The most likely reason (not separately profiled here): at 125M parameters a fp16 decode step is launch/overhead-bound, not
  memory-bandwidth-bound, so there is no bandwidth to save, while the int4 path adds dequantization work and extra kernels per
  linear layer. The T4 (Turing, sm_75) also lacks the Marlin kernels that give GPTQ its large speedups on Ampere+ GPUs. GPTQ's
  latency benefit should be expected for multi-billion-parameter models, where weight loading dominates; this experiment
  shows the accuracy and size trade-off but not that speedup.
* **Caveats:** one GPU, one model, one seed (2096); latency is batch-1 wall time on a shared Colab VM, so absolute numbers
  will vary by a few percent between runs. The base and quantized runs share model revision, hardware, prompts and
  perplexity code.
""")

S(5)
md("""
# Part 2 -- Knowledge distillation (BERT teacher -> DistilBERT student)
""")
code("""
# ---- locate the instructor-provided teacher folder (teacher_model.7z on Google Drive) ----
TEACHER_DIR = os.path.join(HERE, "teacher_model")
if not os.path.exists(os.path.join(TEACHER_DIR, "config.json")):
    ARCHIVE = "/content/drive/MyDrive/GEN_AI dataset/teacher_model.7z"
    if not os.path.exists(ARCHIVE):
        from google.colab import drive
        drive.mount("/content/drive")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "py7zr"], check=True)
    import py7zr
    with py7zr.SevenZipFile(ARCHIVE) as z: z.extractall(os.path.join(HERE, "_teacher_extract"))
    cand = glob.glob(os.path.join(HERE, "_teacher_extract", "**", "config.json"), recursive=True)
    cand = [c for c in cand if "__MACOSX" not in c]
    TEACHER_DIR = os.path.dirname(cand[0])
print("TEACHER_DIR:", TEACHER_DIR, os.listdir(TEACHER_DIR))
MAX_LEN, BATCH, EPOCHS, LR, ALPHA = 128, 64, 2, 5e-5, 0.5
print(dict(MAX_LEN=MAX_LEN, BATCH=BATCH, EPOCHS=EPOCHS, LR=LR, ALPHA=ALPHA))
""")
md("""
Teacher: the instructor-provided fine-tuned BERT (`teacher_model/`, 12-layer BERT-base). Student: `distilbert-base-uncased` (6 layers).

`loss = alpha * CE(student, true label) + (1 - alpha) * T^2 * KL(softmax(teacher/T) || softmax(student/T))`

T = 1 is the no-softening baseline; T > 1 softens the teacher distribution. Runs: (a) student with CE only (no teacher),
(b) distillation T=1, (c) distillation T=4.
""")
for c in part2[3:]:
    if c.source.lstrip().startswith("## 4. Distillation loss"): S(6)
    if c.source.lstrip().startswith("## 7. Evaluation"): S(7)
    (md if c.cell_type == "markdown" else code)(c.source)

md("## Part 2 findings\n\n*(written after the recorded run)*")
C[:] = [c for c in C if c.metadata["stage"] <= STAGE_MAX]
for i, c in enumerate(C):
    if c.cell_type == "code":
        ast.parse(c.source)
nbf.write(nb, "hw12_gptq_distillation_colab.ipynb")
print("cells:", len(C))
