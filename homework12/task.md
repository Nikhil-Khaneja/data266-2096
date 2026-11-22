HW12 -- GPTQ quantization and knowledge distillation

Be sure to follow the same Step 0 instructions as shown in assignment 1.

Part 1 -- LLM optimisation with GPTQ: speed and accuracy comparison (5 points)
- Use the instructor-provided or instructor-approved base LLM for the GPTQ exercise and record the exact model ID/revision.
  Use Wikitext2 only for calibration/evaluation as specified; do not change the base model between the unquantized and GPTQ runs.
- Load and quantize the model.
- Evaluate the base and quantized LLMs on the same Wikitext2 quality metric (perplexity or evaluation loss) and measure inference
  latency on the same hardware. Report p50 and p95 latency, peak GPU memory, and on-disk size for both.
- Document the findings, which may be added directly in a notebook cell.

Part 2 -- Knowledge distillation (7 points)
- Use the fine-tuned teacher model in the teacher_model folder, a BERT-based model trained on AG News. It contains all required
  files to load the model locally.
- Load the teacher locally and use it to extract logits for all training samples from AG News.
- Use distilbert-base-uncased as the student model and train it using knowledge distillation.
- Implement the distillation loss as a weighted combination of cross-entropy (student against true labels) and KL divergence
  (student against teacher logits) using temperature T. T=1 is the no-softening baseline; values above 1 soften the teacher distribution.
- Provide a sample training log, summary metrics and loss trends.
- Evaluate the distilled model on the AG News test set, reporting accuracy, inference time, and model size.
- Document and compare the effectiveness of the distilled student against the original teacher.
