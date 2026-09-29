# AI_USE.md — HW5 (SID4=2096)

1. **Which parts did you use an assistant for, and which did you write yourself?**
   I used an assistant to write the first version of the notebook: the data preparation, the
   PEFT `LoraConfig` / `get_peft_model` setup, the `Seq2SeqTrainer` training loop and the ROUGE
   evaluation code. I chose the settings myself (flan-t5-small, 1000 training dialogues starting
   at SLICE, r=16/alpha=32 as the main model, keeping alpha/r = 2 for the r=4 run so only the
   rank changes), ran the notebook on my laptop (Apple M-series, MPS), read the outputs and
   wrote the comparison and conclusions from my own results.

2. **Give one specific thing it produced that was wrong. Paste the wrong output.**
   The first version picked the 2 test dialogues as `test_raw[0]` and `test_raw[1]`, where
   `test_raw = dataset["test"].select(range(SLICE, SLICE + 100))`, and computed ROUGE on those
   100 rows. It assumed every row of the test split is a different dialogue. The output looked
   fine at first glance:

   ```
   Dialogue 1 (test index 96 )
   #Person1#: Is this the workshop to prepare for an interview?
   ...
   REFERENCE: #Person1# joins #Person2#'s interview workshop. They discuss the tips to improve their interview performance.
   BASELINE:  What are some of the things you think of the workshop?
   Dialogue 2 (test index 97 )
   #Person1#: Is this the workshop to prepare for an interview?
   ...
   REFERENCE: #Person1# takes an interview workshop. #Person2# offer #Person1# some useful tips on getting ready for an interview.
   BASELINE:  What are some of the things you think of the workshop?
   ```

3. **How did you find out? What did the failure look like?**
   Both "dialogues" had the exact same text and the model gave the exact same output for both,
   before and after fine-tuning, only the reference summaries were different. I counted unique
   dialogues per split: train 1999/1999 and validation 499/499 are unique, but test is only
   167 unique out of 499 rows. The test split of DialogSum has around 3 human summaries per
   dialogue, stored as separate rows. So the "2 dialogues" were really 1, and the 100-row ROUGE
   set was about 33 dialogues each counted around 3 times.

4. **What did you change, and why does your version work?**
   I group the test split by dialogue text and keep all the reference summaries of each
   dialogue. The 2 demo dialogues are the dialogue at test row SLICE and the next *different*
   dialogue, and ROUGE is computed on all 167 unique dialogues, scoring each prediction against
   every reference and keeping the best one (the usual way to use multiple references). Now
   the 2 demo dialogues are actually different conversations and no dialogue is counted more
   than once in the averages.

   A second issue: the first run of the notebook hung for about 45 minutes without printing
   anything. With a `faulthandler` stack dump I saw it was stuck inside
   `tensorflow/python/platform/self_check.py` with `[mutex.cc : 452] RAW: Lock blocking`.
   `transformers` imports TensorFlow if it is installed (it is in my venv from HW1), and that
   import deadlocks after torch is loaded. I added `os.environ["USE_TF"] = "0"` before importing
   transformers so it only uses PyTorch, and the notebook ran normally after that.
