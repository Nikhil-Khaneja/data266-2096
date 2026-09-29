# METRICS — HW5 (SID4=2096, SEED=2096, SLICE=96)

Model: google/flan-t5-small (76,961,152 parameters). Dataset: neil-code/dialogsum-test.
Training: 1000 train dialogues (train index 96-1095), 3 epochs, batch size 8 (375 steps),
lr 1e-3, weight decay 0.01, LoRA on the `q` and `v` attention projections, dropout 0.05.
Validation loss: 200 validation dialogues. Test: all 167 unique test dialogues, greedy
decoding, max 128 new tokens, ROUGE F1 (with stemming) against the best of the ~3 references.
Device: Apple MPS.

## LoRA parameters

| model | r | alpha | total params | trainable params | trainable % |
|---|---|---|---|---|---|
| LoRA r=4 | 4 | 8 | 77,133,184 | 172,032 | 0.223% |
| LoRA r=16 | 16 | 32 | 77,649,280 | 688,128 | 0.886% |

## Training

| model | avg training loss (whole run) | last logged train loss (step 375) | val loss epoch 1 / 2 / 3 | train time |
|---|---|---|---|---|
| LoRA r=4 | 1.6042 | 1.5188 | 1.3460 / 1.3163 / 1.3173 | 368.0 s |
| LoRA r=16 | 1.5517 | 1.4575 | 1.3319 / 1.2979 / 1.2954 | 348.5 s |

Loss curves: `lora_loss.png`. Training time is from the final run and changes between runs on my laptop
(earlier runs gave 609-621 s and 248-355 s), the losses were exactly the same every run.

## Output quality (167 unique test dialogues)

| model | ROUGE-1 | ROUGE-2 | ROUGE-L | avg words |
|---|---|---|---|---|
| baseline (no fine-tuning) | 0.1424 | 0.0364 | 0.1295 | 7.5 |
| LoRA r=4 | 0.4453 | 0.1981 | 0.3725 | 22.3 |
| LoRA r=16 | 0.4422 | 0.1910 | 0.3659 | 23.7 |
| human references | - | - | - | 19.3 |

## Summary

- Fine-tuning with LoRA roughly triples ROUGE-L (0.130 -> 0.366 for r=16) while training
  under 1% of the parameters. The baseline mostly outputs a short question or a copied line
  instead of a summary.
- r=16 reaches a slightly lower loss than r=4, but test quality is effectively the same.
  r=4 is 0.007 higher on ROUGE-L, which is too small a gap to count as a real difference.
  For this model and data size, r=4 is enough.
- The remaining errors are repetition loops, mixing up speakers or names, and overly long
  summaries that copy details and get cut off at 128 tokens. Examples are in the notebook's
  error analysis section.

## Checkpoints

- `lora_r16_adapter/` (main model) and `lora_r4_adapter/`: PEFT adapter weights plus the
  tokenizer. Load them with `PeftModel.from_pretrained(AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small"), "lora_r16_adapter")`.
- Command that trained them (run inside Homework5/): `../.venv/bin/python -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 HW5_LoRA.ipynb`
- `baseline_outputs.json`: saved baseline outputs for the 2 demo dialogues. `results.json`: all numbers above.
