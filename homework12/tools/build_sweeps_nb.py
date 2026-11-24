"""Builds hw12_part2_sweeps_colab.ipynb: self-contained Part 2 'Measurement and analysis' notebook
(T sweep, alpha sweep, per-class analysis, Table HW12.2). Reuses data/teacher/loss/training cells of _part2.ipynb."""
import os
import nbformat as nbf
part2 = nbf.read("tools/_part2.ipynb", 4).cells
STAGE_MAX = int(os.environ.get("HW12_STAGE", "99")); CUR = [1]
nb = nbf.v4.new_notebook(); C = nb.cells
def S(n): CUR[0] = n
def _add(c):
    c.metadata["stage"] = CUR[0]
    if CUR[0] <= STAGE_MAX: C.append(c)
md = lambda s: _add(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: _add(nbf.v4.new_code_cell(s.strip()))

md("""
# HW12 Part 2 -- Distillation: temperature sweep, loss weighting, per-class analysis (Colab T4)

Teacher: instructor `teacher_model/` (BERT-base, AG News). Student: `distilbert-base-uncased`, reinitialised from the same
pretrained checkpoint for every run, SEED = 2096, all other settings fixed.
`loss = alpha * CE + (1 - alpha) * T^2 * KL(softmax(teacher/T) || softmax(student/T))`.

1. **Temperature sweep** T in {1, 2, 5, 10} at alpha = 0.5 -> best T.
2. **Loss-weighting sweep** alpha in {0.25, 0.5, 0.75} (three fresh students) at the best T.
3. **Per-class accuracy**, teacher vs best student, and five examples the teacher gets right and the student gets wrong.
4. **Table HW12.2**: teacher vs best distilled student (accuracy, p50/p95 latency, peak GPU memory, size on disk).
""")
S(1)
code("""
import subprocess, sys
for cmd in (["install", "-q", "datasets", "scikit-learn", "accelerate", "py7zr"],):
    r = subprocess.run([sys.executable, "-m", "pip"] + cmd, capture_output=True, text=True)
    print(" ".join(cmd[:2]), "->", r.returncode, r.stderr[-300:])
""")
code("""
import os, sys, platform, random, time, json, math, glob, gc
import numpy as np, torch
SID4 = 2096; SEED = SID4; SLICE = SID4 % 100; HP_ID = SID4 % 3; CLS_A, CLS_B = SID4 % 10, (SID4 // 10) % 10
print(f"SID4={SID4} SEED={SEED} SLICE={SLICE} HP_ID={HP_ID} CLS_A={CLS_A} CLS_B={CLS_B}  (only SEED is used)")
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED); os.environ["PYTHONHASHSEED"] = str(SEED)
import transformers, datasets, pandas as pd, matplotlib
import matplotlib.pyplot as plt
DEVICE = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
print("python", sys.version.split()[0], "| torch", torch.__version__, "| transformers", transformers.__version__, "| datasets", datasets.__version__, "| device", DEVICE)
if DEVICE == "cuda":
    p = torch.cuda.get_device_properties(0); print("gpu", p.name, f"{p.total_memory/1e9:.1f} GB")
HERE = os.path.abspath(".")
RES, FIG, CACHE = [os.path.join(HERE, d) for d in ("results", "figures", "local_data")]
for d in (RES, FIG, CACHE): os.makedirs(d, exist_ok=True)
MAX_LEN, BATCH, EPOCHS, LR, ALPHA = 128, 64, 2, 5e-5, 0.5
print(dict(MAX_LEN=MAX_LEN, BATCH=BATCH, EPOCHS=EPOCHS, LR=LR, ALPHA=ALPHA))
""")
code("""
# ---- locate the instructor-provided teacher folder (teacher_model.7z on Google Drive) ----
TEACHER_DIR = os.path.join(HERE, "teacher_model")
if not os.path.exists(os.path.join(TEACHER_DIR, "config.json")):
    ARCHIVE = "/content/drive/MyDrive/GEN_AI dataset/teacher_model.7z"
    if not os.path.exists(ARCHIVE):
        from google.colab import drive
        drive.mount("/content/drive")
    import py7zr
    with py7zr.SevenZipFile(ARCHIVE) as z: z.extractall(os.path.join(HERE, "_teacher_extract"))
    cand = [c for c in glob.glob(os.path.join(HERE, "_teacher_extract", "**", "config.json"), recursive=True) if "__MACOSX" not in c]
    TEACHER_DIR = os.path.dirname(cand[0])
print("TEACHER_DIR:", TEACHER_DIR, os.listdir(TEACHER_DIR))
""")
# data, teacher, logits, teacher test eval, loss + train_student cells reused from the Part 2 builder
start = next(i for i, c in enumerate(part2) if c.source.lstrip().startswith("## 1. Data"))
end = next(i for i, c in enumerate(part2) if c.source.lstrip().startswith("## 5. Train the three students"))
S(2)
for c in part2[start:end]:
    (md if c.cell_type == "markdown" else code)(c.source)

S(3)
md("""
## 5. Experiment bookkeeping

Every run uses `train_student` above (fp16 mixed precision for the forward pass, loss in fp32; AdamW lr 5e-5, 6 % warm-up then linear
decay, batch 64, 2 epochs, max length 128, `torch.manual_seed(SEED)` before the student is created and the same data order).
After each run the student is saved, its test logits are stored and its weights are freed; results are written to
`results/sweep_results.json` after every run so a disconnect does not lose finished runs.
""")
code("""
RESJSON = os.path.join(RES, "sweep_results.json")
sweep = json.load(open(RESJSON)) if os.path.exists(RESJSON) else {}
def run(tag, T, alpha, group):
    if tag in sweep and os.path.exists(os.path.join(CACHE, tag + "_test_logits.npy")):
        print(f"{tag}: already done -> test acc {sweep[tag]['test_acc']:.4f}"); return
    stu, lg, tt = train_student(tag, T, alpha)
    stu.save_pretrained(os.path.join(CACHE, tag))
    tl, _ = predict(stu, test_ids); np.save(os.path.join(CACHE, tag + "_test_logits.npy"), tl.numpy())
    acc = float((tl.argmax(1).numpy() == test_y).mean())
    ep = lg.dropna(subset=["test_acc"])["test_acc"].tolist()
    lg.to_csv(os.path.join(RES, f"train_log_{tag}.csv"), index=False)
    sweep[tag] = dict(group=group, T=T, alpha=alpha, test_acc=acc, epoch_acc=ep, train_minutes=tt / 60,
                      final_loss=float(lg.dropna(subset=["loss"]).iloc[-1]["loss"]))
    json.dump(sweep, open(RESJSON, "w"), indent=1)
    del stu; gc.collect(); torch.cuda.empty_cache()
    print(f"{tag}: T={T} alpha={alpha} -> test accuracy {acc:.4f} (epochs {ep}) in {tt/60:.1f} min")
""")
S(4)
md("""
## 6. Temperature sweep (alpha = 0.5): T in {1, 2, 5, 10}

One fresh student per temperature. (Selecting the best T by test accuracy is optimistic -- the assignment asks for accuracy on the
AG News test set and has no validation split; this is flagged again in the findings.)
""")
for T in (1, 2, 5, 10):
    S(4)
    code(f'run("T{T}_a0.5", {float(T)}, ALPHA, "T-sweep")')
S(5)
code("""
tsw = pd.DataFrame([dict(T=v["T"], accuracy=v["test_acc"], epoch1=v["epoch_acc"][0], epoch2=v["epoch_acc"][1]) for k, v in sweep.items() if v["group"] == "T-sweep"]).sort_values("T")
print(tsw.round(4).to_string(index=False))
BEST_T = float(tsw.sort_values(["accuracy", "T"], ascending=[False, True]).iloc[0]["T"])
print("best temperature:", BEST_T, "| spread across T:", f"{(tsw.accuracy.max()-tsw.accuracy.min())*100:.2f} pts; binomial SE ~ {math.sqrt(.945*.055/len(test_y))*100:.2f} pts")
""")
md("""
## 7. Loss-weighting sweep at the best temperature: alpha in {0.25, 0.5, 0.75}

Three fresh students (alpha = 0.5 is retrained rather than reused, so the difference between it and the T-sweep run with the same
configuration measures run-to-run noise from fp16 non-determinism).
""")
S(6)
for a in (0.25, 0.5, 0.75):
    code(f'run(f"a{a}_T{{int(BEST_T)}}", BEST_T, {a}, "alpha-sweep")')
S(7)
code("""
asw = pd.DataFrame([dict(alpha=v["alpha"], accuracy=v["test_acc"], epoch1=v["epoch_acc"][0], epoch2=v["epoch_acc"][1]) for k, v in sweep.items() if v["group"] == "alpha-sweep"]).sort_values("alpha")
print(f"T = {BEST_T}"); print(asw.round(4).to_string(index=False))
ref = sweep[f"T{int(BEST_T)}_a0.5"]["test_acc"]; same = sweep[f"a0.5_T{int(BEST_T)}"]["test_acc"]
print(f"same config (T={BEST_T}, alpha=0.5) trained twice: {ref:.4f} vs {same:.4f} -> run-to-run difference {abs(ref-same)*100:.2f} pts")
pd.concat([tsw.assign(sweep="T (alpha=0.5)"), asw.assign(sweep=f"alpha (T={BEST_T})")]).to_csv(os.path.join(RES, "sweeps_summary.csv"), index=False)
""")
code("""
fig, ax = plt.subplots(1, 3, figsize=(16, 4))
for k, v in sweep.items():
    d = pd.read_csv(os.path.join(RES, f"train_log_{k}.csv")).dropna(subset=["loss"])
    ax[0].plot(d["step"], d["loss"], label=k); ax[1].plot(d["step"], d["ce"], label=k); ax[2].plot(d["step"], d["kl"], label=k)
ax[0].set_title("total training loss"); ax[1].set_title("CE vs true labels"); ax[2].set_title("T^2 * KL(teacher||student)")
ax[2].set_yscale("log")
for a_ in ax: a_.set_xlabel("step"); a_.grid(alpha=.3)
ax[0].legend(fontsize=6); plt.tight_layout(); plt.savefig(os.path.join(FIG, "sweep_loss_trends.png"), dpi=130); plt.show()
""")
S(8)
md("""
## 8. Best distilled student vs teacher (Table HW12.2)

The best distilled student = highest test accuracy over all distilled runs (both sweeps). Latency is measured over the same 200
single-sample calls (batch 1) for both models; peak GPU memory is `torch.cuda.max_memory_allocated` during a batch-128 pass over 1,024 test
samples with only that model resident on the GPU; size on disk is the `save_pretrained` directory.
""")
code("""
BEST_TAG = max(sweep, key=lambda k: (sweep[k]["test_acc"], -sweep[k]["T"]))
print("best distilled student:", BEST_TAG, sweep[BEST_TAG])
best = AutoModelForSequenceClassification.from_pretrained(os.path.join(CACHE, BEST_TAG)).to(DEVICE)
def peak_gb(m):
    for o in (teacher, best): o.to("cpu")
    gc.collect(); torch.cuda.empty_cache(); m.to(DEVICE); torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
    predict(m, test_ids[:1024]); torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / 1e9
rows = []
for name, m, d in (("Teacher (BERT-base)", teacher, TEACHER_DIR), (f"Best distilled student (DistilBERT, T={sweep[BEST_TAG]['T']:g}, alpha={sweep[BEST_TAG]['alpha']})", best, os.path.join(CACHE, BEST_TAG))):
    mem = peak_gb(m); r = evaluate(m, name)
    rows.append(dict(config=name, accuracy=r["accuracy"], p50_ms=r["b1_latency_p50_ms"], p95_ms=r["b1_latency_p95_ms"], peak_mem_gb=mem,
                     size_mb=dir_size_mb(d), test_set_s=r["test_set_seconds"], params_M=r["params_M"]))
for o in (teacher, best): o.to(DEVICE)
t2 = pd.DataFrame(rows); t2.to_csv(os.path.join(RES, "table_hw12_2.csv"), index=False)
t2.round(4)
""")
S(9)
md("""
## 9. Where the compression hurts: per-class accuracy

Per-class accuracy = recall of each AG News class on the 1,900 test samples per class (teacher vs best distilled student).
""")
code("""
names = [teacher.config.id2label[i] for i in range(4)]
pt = teacher_test_pred = predict(teacher, test_ids)[0].argmax(1).numpy()
ps = predict(best, test_ids)[0].argmax(1).numpy()
pc = pd.DataFrame(dict(class_=names,
    n=[int((test_y == c).sum()) for c in range(4)],
    teacher_acc=[float((pt[test_y == c] == c).mean()) for c in range(4)],
    student_acc=[float((ps[test_y == c] == c).mean()) for c in range(4)]))
pc["delta_pts"] = (pc.student_acc - pc.teacher_acc) * 100
pc["teacher_right_student_wrong"] = [int(((pt == c) & (ps != c) & (test_y == c)).sum()) for c in range(4)]
pc["student_right_teacher_wrong"] = [int(((ps == c) & (pt != c) & (test_y == c)).sum()) for c in range(4)]
pc.to_csv(os.path.join(RES, "per_class_accuracy.csv"), index=False); print(pc.round(4).to_string(index=False))
WORST = int(pc["delta_pts"].idxmin()); print("class that degrades most:", names[WORST], f"({pc.delta_pts[WORST]:+.2f} pts)")
from sklearn.metrics import confusion_matrix
print("teacher confusion:\\n", confusion_matrix(test_y, pt)); print("student confusion:\\n", confusion_matrix(test_y, ps))
""")
code("""
mask = (pt == test_y) & (ps != test_y) & (test_y == WORST)
idx = np.where(mask)[0]; print(f"{len(idx)} test samples of class {names[WORST]} where teacher is right and student is wrong")
pick = np.random.default_rng(SEED).choice(idx, size=min(5, len(idx)), replace=False)
sm = lambda m_: torch.softmax(predict(m_, [test_ids[i] for i in pick], order=False)[0], -1).numpy()
pT, pS = sm(teacher), sm(best)
for j, i in enumerate(pick):
    print(f"--- test #{i} | true={names[test_y[i]]} | teacher={names[pt[i]]} ({pT[j].max():.2f}) | student={names[ps[i]]} ({pS[j].max():.2f})")
    print("   ", test["text"][int(i)])
lens = np.array([len(x) for x in test_ids])
print("\\ntoken length of the 5 examples:", lens[pick].tolist(), "| mean over all test:", round(lens.mean(), 1), "| mean over all teacher-right/student-wrong:", round(lens[(pt == test_y) & (ps != test_y)].mean(), 1))
conf = pd.Series([f"{names[test_y[i]]} -> {names[ps[i]]}" for i in np.where((pt == test_y) & (ps != test_y))[0]]).value_counts()
print("\\nstudent's wrong label on ALL teacher-right/student-wrong samples:\\n", conf.to_string())
""")
S(10)
md("*(findings are written after the recorded run)*")
nbf.write(nb, "hw12_part2_sweeps_colab.ipynb")
print("cells:", len(C), "stage max:", STAGE_MAX)
