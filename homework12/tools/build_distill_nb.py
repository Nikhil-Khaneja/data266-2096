import nbformat as nbf
nb = nbf.v4.new_notebook(); C = nb.cells
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# HW12 Part 2 -- Knowledge distillation on AG News

Teacher: the instructor-provided fine-tuned BERT (`teacher_model/`, 12-layer BERT-base).
Student: `distilbert-base-uncased` (6 layers). The student is trained on AG News with

`loss = alpha * CE(student, true label) + (1 - alpha) * T^2 * KL(softmax(teacher/T) || softmax(student/T))`

T = 1 is the no-softening baseline; T > 1 softens the teacher distribution.
Runs: (a) student with CE only (no teacher), (b) distillation T=1, (c) distillation T=4 (main).
""")
md("""
## Step 0 -- Environment verification and personal parameters

Same Step 0 convention as the rest of this repo: print the environment, declare the
SID4-derived personal parameters, and fix the seed everywhere. Only `SEED` is used here.
""")
code("""
import os, sys, platform, random, time, json, math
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
matplotlib.use("Agg")
import matplotlib.pyplot as plt
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("python      ", sys.version.split()[0]); print("platform    ", platform.platform())
print("torch       ", torch.__version__, "| device:", DEVICE)
print("transformers", transformers.__version__); print("datasets    ", datasets.__version__)
HERE = os.path.abspath(".")
RES, FIG, CACHE = [os.path.join(HERE, d) for d in ("results", "figures", "local_data")]
for d in (RES, FIG, CACHE): os.makedirs(d, exist_ok=True)
TEACHER_DIR = os.path.join(HERE, "teacher_model")
MAX_LEN, BATCH, EPOCHS, LR, ALPHA = 128, 64, 2, 5e-5, 0.5
print(dict(MAX_LEN=MAX_LEN, BATCH=BATCH, EPOCHS=EPOCHS, LR=LR, ALPHA=ALPHA))
""")
md("## 1. Data: AG News (`fancyzhx/ag_news`)\n\n120,000 train / 7,600 test, 4 classes (World, Sports, Business, Sci/Tech). The teacher's `id2label` uses the same order.")
code("""
from datasets import load_dataset
ds = load_dataset("fancyzhx/ag_news")
train, test = ds["train"], ds["test"]
print(ds); print(np.bincount(np.array(list(train["label"]))), np.bincount(np.array(list(test["label"]))))
from transformers import AutoTokenizer, AutoModelForSequenceClassification
tok = AutoTokenizer.from_pretrained(TEACHER_DIR)
stu_tok = AutoTokenizer.from_pretrained("distilbert-base-uncased")
print("same vocab teacher/student:", tok.get_vocab() == stu_tok.get_vocab())
""")
md("""
Both models use the same uncased WordPiece vocabulary, so one tokenization serves both.
Sequences are tokenized once (max 128 tokens, dynamic padding per batch).
""")
code("""
def tokenize(split):
    return tok(list(split["text"]), truncation=True, max_length=MAX_LEN)["input_ids"]
t0 = time.time()
train_ids, test_ids = tokenize(train), tokenize(test)
train_y, test_y = np.array(list(train["label"])), np.array(list(test["label"]))
print(f"tokenized in {time.time()-t0:.1f}s | mean len train {np.mean([len(x) for x in train_ids]):.1f}, max {max(len(x) for x in train_ids)}")

def collate(ids_list):
    L = max(len(x) for x in ids_list)
    ids = torch.zeros(len(ids_list), L, dtype=torch.long); att = torch.zeros_like(ids)
    for i, x in enumerate(ids_list):
        ids[i, :len(x)] = torch.tensor(x); att[i, :len(x)] = 1
    return ids, att

def dir_size_mb(path):
    return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path) if f.endswith(".safetensors")) / 1e6

@torch.no_grad()
def predict(model, ids_list, bs=128, order=True):
    # returns logits (N,4) and wall time (s) for the pure forward passes
    model.eval()
    idx = np.argsort([len(x) for x in ids_list]) if order else np.arange(len(ids_list))
    out = torch.zeros(len(ids_list), 4); fwd = 0.0
    for s in range(0, len(idx), bs):
        b = idx[s:s+bs]
        ids, att = collate([ids_list[i] for i in b]); ids, att = ids.to(DEVICE), att.to(DEVICE)
        if DEVICE == "cuda": torch.cuda.synchronize()
        t = time.perf_counter()
        lg = model(input_ids=ids, attention_mask=att).logits
        if DEVICE == "cuda": torch.cuda.synchronize()
        elif DEVICE == "mps": torch.mps.synchronize()
        fwd += time.perf_counter() - t
        out[torch.tensor(b)] = lg.float().cpu()
    return out, fwd
""")
md("## 2. Load the teacher locally and extract logits for all 120k training samples")
code("""
teacher = AutoModelForSequenceClassification.from_pretrained(TEACHER_DIR).to(DEVICE)
print("teacher params:", sum(p.numel() for p in teacher.parameters())/1e6, "M | labels:", teacher.config.id2label)
LOGIT_FILE = os.path.join(CACHE, "teacher_train_logits.npy")
if os.path.exists(LOGIT_FILE):
    teacher_train_logits = torch.from_numpy(np.load(LOGIT_FILE)); print("loaded cached teacher logits")
else:
    t0 = time.time(); teacher_train_logits, _ = predict(teacher, train_ids)
    np.save(LOGIT_FILE, teacher_train_logits.numpy()); print(f"extracted teacher logits in {time.time()-t0:.0f}s")
print("logits shape:", tuple(teacher_train_logits.shape))
tacc = (teacher_train_logits.argmax(1).numpy() == train_y).mean()
print(f"teacher accuracy on the train set (agreement with true labels): {tacc:.4f}")
print("example teacher softmax T=1 :", torch.softmax(teacher_train_logits[0], 0).numpy().round(3))
print("example teacher softmax T=4 :", torch.softmax(teacher_train_logits[0]/4, 0).numpy().round(3))
""")
md("## 3. Teacher on the test set (reference for the comparison)")
code("""
def evaluate(model, name, reps=3):
    _ = predict(model, test_ids[:256])             # warm-up
    times = []
    for _r in range(reps):
        lg, t = predict(model, test_ids); times.append(t)
    acc = float((lg.argmax(1).numpy() == test_y).mean())
    # per-sample latency at batch 1 over 200 samples (online-style)
    model.eval(); lat = []
    with torch.no_grad():
        for i in range(200):
            ids, att = collate([test_ids[i]]); ids, att = ids.to(DEVICE), att.to(DEVICE)
            if DEVICE == "mps": torch.mps.synchronize()
            t = time.perf_counter(); model(input_ids=ids, attention_mask=att)
            if DEVICE == "mps": torch.mps.synchronize()
            lat.append((time.perf_counter() - t) * 1000)
    from sklearn.metrics import f1_score
    return dict(model=name, accuracy=acc, macro_f1=float(f1_score(test_y, lg.argmax(1).numpy(), average="macro")),
                test_set_seconds=float(np.median(times)), ms_per_sample_batched=float(np.median(times)/len(test_ids)*1000),
                b1_latency_p50_ms=float(np.percentile(lat, 50)), b1_latency_p95_ms=float(np.percentile(lat, 95)),
                params_M=sum(p.numel() for p in model.parameters())/1e6)
res = {}
res["teacher"] = evaluate(teacher, "teacher (BERT-base)")
res["teacher"]["size_mb"] = dir_size_mb(TEACHER_DIR)
print(json.dumps(res["teacher"], indent=1))
""")
md("""
## 4. Distillation loss and training loop

`distill_loss` = `alpha * CE + (1 - alpha) * T^2 * KL(p_teacher^T || p_student^T)`.
The `T^2` factor keeps the soft-target gradient on the same scale as the CE gradient as T grows
(Hinton et al., 2015). With `alpha = 1` the loss is plain CE (no teacher), which is the
"student trained from scratch on hard labels" control.
""")
code("""
import torch.nn.functional as F
def distill_loss(s_logits, t_logits, y, T, alpha):
    ce = F.cross_entropy(s_logits, y)
    kl = F.kl_div(F.log_softmax(s_logits / T, -1), F.softmax(t_logits / T, -1), reduction="batchmean") * (T * T)
    return alpha * ce + (1 - alpha) * kl, ce.detach(), kl.detach()

# sanity checks of the loss
_s, _t, _y = torch.randn(8, 4), torch.randn(8, 4), torch.randint(0, 4, (8,))
assert abs(distill_loss(_t, _t, _y, 2.0, 0.5)[2].item()) < 1e-6          # KL(p||p)=0
assert abs(distill_loss(_s, _t, _y, 1.0, 1.0)[0].item() - F.cross_entropy(_s, _y).item()) < 1e-6   # alpha=1 -> CE
print("loss sanity checks passed")
""")
code("""
from transformers import get_linear_schedule_with_warmup
def train_student(tag, T, alpha, epochs=EPOCHS, log_every=100):
    torch.manual_seed(SEED); np.random.seed(SEED)
    stu = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=4).to(DEVICE)
    opt = torch.optim.AdamW(stu.parameters(), lr=LR, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=(DEVICE == "cuda"))
    steps_per_epoch = math.ceil(len(train_ids) / BATCH); total = steps_per_epoch * epochs
    sch = get_linear_schedule_with_warmup(opt, int(0.06 * total), total)
    log, g = [], np.random.default_rng(SEED); step = 0; t0 = time.time()
    for ep in range(epochs):
        perm = g.permutation(len(train_ids)); stu.train(); run = []
        for s in range(0, len(perm), BATCH):
            b = perm[s:s+BATCH]
            ids, att = collate([train_ids[i] for i in b]); ids, att = ids.to(DEVICE), att.to(DEVICE)
            y = torch.tensor(train_y[b]).to(DEVICE); tl = teacher_train_logits[b].to(DEVICE)
            with torch.autocast("cuda", dtype=torch.float16, enabled=(DEVICE == "cuda")):   # fp16 mixed precision (T4 tensor cores)
                s_logits = stu(input_ids=ids, attention_mask=att).logits
            loss, ce, kl = distill_loss(s_logits.float(), tl, y, T, alpha)               # loss itself in fp32
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(stu.parameters(), 1.0); scaler.step(opt); scaler.update(); sch.step()
            step += 1; run.append((loss.item(), ce.item(), kl.item()))
            if step % log_every == 0:
                m = np.mean(run[-log_every:], 0)
                log.append(dict(tag=tag, epoch=ep + 1, step=step, loss=m[0], ce=m[1], kl=m[2], elapsed_s=time.time() - t0))
                print(f"[{tag}] ep {ep+1} step {step}/{total} loss {m[0]:.4f} ce {m[1]:.4f} kl {m[2]:.4f} ({time.time()-t0:.0f}s)")
        lg, _ = predict(stu, test_ids); acc = float((lg.argmax(1).numpy() == test_y).mean())
        log.append(dict(tag=tag, epoch=ep + 1, step=step, test_acc=acc, elapsed_s=time.time() - t0))
        print(f"[{tag}] === epoch {ep+1} test accuracy {acc:.4f}")
    return stu, pd.DataFrame(log), time.time() - t0
""")
md("""
## 5. Train the three students

All three runs share the seed, data order, optimizer and schedule (AdamW, lr 5e-5, 6 % warm-up then linear decay, batch 64, 2 epochs,
max length 128); only the loss differs. Training uses **fp16 mixed precision** (`torch.autocast` + `GradScaler`, loss computed in fp32)
because fp32 on a T4 ran at ~1.7 steps/s (> 1 h per run); with AMP it runs at ~6 steps/s (~11 min per run). Evaluation and
inference timing stay in fp32 for both teacher and students.
""")
code("""
RUNS = [("student_CE_only", 1.0, 1.0), ("distill_T1", 1.0, ALPHA), ("distill_T4", 4.0, ALPHA)]
students, logs, train_time = {}, [], {}
for tag, T, a in RUNS:
    students[tag], lg, train_time[tag] = train_student(tag, T, a); logs.append(lg)
    lg.to_csv(os.path.join(RES, f"train_log_{tag}.csv"), index=False)
    print(f"{tag}: trained in {train_time[tag]/60:.1f} min")
""")
md("## 6. Loss trends")
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for lg, (tag, T, a) in zip(logs, RUNS):
    d = lg.dropna(subset=["loss"])
    ax[0].plot(d["step"], d["loss"], label=tag); ax[1].plot(d["step"], d["ce"], label=tag)
    if tag != "student_CE_only": ax[2].plot(d["step"], d["kl"], label=f"{tag} (T^2*KL)")
ax[0].set_title("total training loss"); ax[1].set_title("CE vs true labels"); ax[2].set_title("T^2 * KL(teacher||student)")
for a_ in ax: a_.set_xlabel("step"); a_.legend(); a_.grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(FIG, "loss_trends.png"), dpi=130); plt.show()
""")
md("## 7. Evaluation on the AG News test set: accuracy, inference time, size")
code("""
for tag, T, a in RUNS:
    path = os.path.join(CACHE, tag); students[tag].save_pretrained(path)
    r = evaluate(students[tag], tag); r["size_mb"] = dir_size_mb(path); r["train_minutes"] = train_time[tag] / 60
    res[tag] = r
res["teacher"]["train_minutes"] = None
df = pd.DataFrame(res).T.set_index("model") if False else pd.DataFrame(res.values())
df["speedup_vs_teacher"] = df.loc[0, "test_set_seconds"] / df["test_set_seconds"]
df["size_vs_teacher"] = df["size_mb"] / df.loc[0, "size_mb"]
df["acc_gap_vs_teacher_pts"] = (df["accuracy"] - df.loc[0, "accuracy"]) * 100
df.to_csv(os.path.join(RES, "summary_metrics.csv"), index=False)
json.dump(dict(device=DEVICE, config=dict(MAX_LEN=MAX_LEN, BATCH=BATCH, EPOCHS=EPOCHS, LR=LR, ALPHA=ALPHA, SEED=SEED), results=res),
          open(os.path.join(RES, "run_stats.json"), "w"), indent=1)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
df.round(4)
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8)); names = [m.replace(" (BERT-base)", "") for m in df["model"]]
ax[0].bar(names, df["accuracy"] * 100); ax[0].set_ylim(df["accuracy"].min() * 100 - 1, 100); ax[0].set_title("test accuracy (%)")
ax[1].bar(names, df["test_set_seconds"]); ax[1].set_title(f"test-set inference time (s, {DEVICE})")
ax[2].bar(names, df["size_mb"]); ax[2].set_title("model size on disk (MB)")
for a_ in ax: a_.tick_params(axis="x", rotation=25); a_.grid(alpha=.3, axis="y")
plt.tight_layout(); plt.savefig(os.path.join(FIG, "comparison.png"), dpi=130); plt.show()
""")
md("""
## 8. Agreement analysis and findings
""")
code("""
lg_t, _ = predict(teacher, test_ids); pt = lg_t.argmax(1).numpy()
for tag, _T, _a in RUNS:
    lg_s, _ = predict(students[tag], test_ids); ps = lg_s.argmax(1).numpy()
    print(f"{tag:16s} agrees with teacher on {(ps == pt).mean()*100:.2f}% of test samples | "
          f"correct when teacher wrong: {((ps == test_y) & (pt != test_y)).sum()} | wrong when teacher right: {((ps != test_y) & (pt == test_y)).sum()}")
""")
md("*(findings are written after the recorded run -- see the next cell)*")
nbf.write(nb, "tools/_part2.ipynb")
print("written", len(C), "cells")
