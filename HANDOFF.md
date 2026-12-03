# Handoff: Arabic Medical Question Classification (HW1, NLP lab)

Context for a coding agent picking up this project. Written 3 Dec 2026. `README.md` describes every notebook in detail; this file adds the rules, the state of the work, the findings so far and the open tasks.

## 1. Rules that constrain the agent

These come from the assignment (`توصيف الوظيفة.docx`). They outrank anything else in this file.

- Coding agents are allowed, but the student must understand 100% of the code. There is an oral exam on it. Keep code plain and readable, comment what each step does, and explain changes in chat.
- **It is forbidden to use AI to write the conclusions, observations or justifications.** Every notebook section ends with a markdown cell `**Conclusion:** _write your own_`. Never fill these cells. The README states facts and numbers only, never interpretations. Explaining results to the student in chat is fine; the student writes the conclusions.
- Work in groups of 2 or 3. Deadline: Saturday night, 5 Dec 2026 (it was extended).

## 2. Task and data

- Classify Arabic medical questions from altibbi.com into 10 categories. Scored in a Kaggle competition on accuracy and macro-F1.
- Train / validation / test: 58,135 / 7,267 / 7,267 questions. All CSVs are UTF-8 with a BOM: read them with `encoding='utf-8-sig'`. Questions can contain line breaks.
- The raw `category` column has 14 values. Five categories also appear spelled without the hamza; these are mapped to the 10 official names in `label_mapping.csv`.
- 8 training rows whose question text appears with more than one category are dropped, leaving 58,127.
- **Submission format:** columns `id, category`, where `category` is the **label id (0–9)**, not the name. Kaggle rejects names with `Evaluation Exception: The input string 'أمراض' was not in a correct format.` Every notebook now writes ids and asserts it.

## 3. Environment and how the work is done

- Windows 11, PowerShell and Git Bash. The Python environment is managed with `uv` (`uv sync`). Lab 1 runs locally on CPU; Labs 2 to 4 run on Kaggle (GPU, Internet on).
- On this machine the previous agent could **not run Python**: Application Control blocks it. The notebooks were never executed locally by the agent. The `.ipynb` files were edited with small Node.js scripts that load the notebook JSON, replace exact text in the cell sources (failing if the text is not found exactly once), and write the JSON back. Those scripts lived in a temporary folder and are not in the repo.
- **The workflow:** the agent edits the notebooks in the repo. The student imports them into Kaggle, runs them, and pastes the output back. The agent explains the results and makes the next change. Always ask for a `SMOKE_TEST = True` run before a long commit.

**Kaggle notes learned the hard way:**
- The competition page has no Code tab. Create a notebook and attach the competition data with Add Input.
- Only **Save Version → Save & Run All (Commit)** produces output files that can be downloaded or attached to another notebook. Files written to `/kaggle/working` in an interactive session are lost when the session stops.
- An attached notebook input is pinned to one version. Remove and re-add it after a new commit.
- `farasa-api.qcri.org` (where `farasapy` downloads the Farasa jar files) was unreachable from Kaggle. Lab 3 downloads the same jars from the farasapy GitHub repository (`raw.githubusercontent.com/MagedSaeed/farasapy/toolkit-bins-released/farasa/farasa_bin/`). This worked in the smoke test.

## 4. Notebooks and their state

| Notebook | What it does | State |
|---|---|---|
| `HW1_medical_questions.ipynb` (Lab 1) | EDA, data quality, preprocessing experiments, TF-IDF baseline, submission, TF-IDF improvements | Sections 0–6 run. **Section 7** (regularization, character n-grams, `submission_tfidf_v2.csv`, `tfidf_*_scores.npy`) **not run yet**. |
| `HW1_transformer_kaggle.ipynb` (Lab 2) | Fine-tunes MARBERTv2 and CAMeLBERT-mix (plain PyTorch loop), TF-IDF model, ensemble, submissions | Training run done (results below). The output of the section 6 ensemble was **never shared** by the student. |
| `HW1_large_models_kaggle.ipynb` (Lab 3) | Large AraBERT models plus MARBERTv2 × 3 seeds with an improved recipe; blend with all earlier models | Smoke test passed. **Unknown whether the full run (run 1) was committed**: ask. Last edit (finding attached files) not yet tested. |
| `HW1_dapt_kaggle.ipynb` (Lab 4) | Domain-adaptive pretraining: masked-language modelling of MARBERTv2 on the training questions; saves `MARBERTv2-dapt/` | Full training ran **interactively** (results below), so its output was not kept. Needs a **commit** before Lab 3 can attach it. |

### Lab 3 details worth knowing

- **Recipe:** gradient accumulation (16 × 2 for large models), label smoothing 0.1, no weight decay on biases and LayerNorm, linear warmup 10%, AMP, gradient clipping, best epoch by validation macro-F1.
- **Collapse check:** if macro-F1 after epoch 1 is below `COLLAPSE_F1 = 0.3`, the run is retried with seed + 100. The check is off in smoke mode.
- **`MODELS` list in the settings cell:**
  - active: `aubmindlab/bert-large-arabertv2` (Farasa-segmented input), `aubmindlab/bert-large-arabertv02-twitter` (max_len 64), and `UBC-NLP/MARBERTv2` with seeds 42, 43 and 44 (lr 3e-5, batch 32);
  - commented out: `bert-large-arabertv02` (fallback without Farasa), three `MARBERTv2-dapt` entries using `attached_model('MARBERTv2-dapt')`, and CAMeLBERT-mix.
- **Run names:** an entry with a `seed` key gets the run name `<model>-s<seed>`, for example `MARBERTv2-s43`. Probabilities are saved as `<run>_val_probs.npy` and `<run>_test_probs.npy`.
- **Section 5:** adds a "seeds averaged" row for each model trained with several seeds.
- **Section 6 (blend):**
  - Loads every `*_val_probs.npy` under `/kaggle/input`, skipping names that start with `ensemble` or `blend`.
  - Averages the runs of each model, so each model counts once.
  - Drops models listed in `BLEND_SKIP` and models with macro-F1 below 0.3.
  - Averages the remaining models, then adds a TF-IDF SVM with a weight chosen on validation (optimistic on validation; the leaderboard is the honest check).
- **Section 7:** one submission per run, one `submission_<model>_seed_avg.csv` per model with several seeds, and `submission_blend.csv`.
- **Uncommitted change in git:** `find_files()` uses `os.walk(followlinks=True)` instead of `rglob`, and `attached_model()` lists the mounted folders when the model is missing. Reason: the student attached Lab 4 and still got `MARBERTv2-dapt not found under /kaggle/input`. The most likely cause is that Lab 4 had no committed output.

## 5. Results so far (validation)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Majority class | 0.1373 | 0.0242 |
| Lab 1 baseline: TF-IDF word 1-2 grams + class-balanced LinearSVC | 0.8602 | 0.8399 |
| Lab 2 MARBERTv2, 4 epochs (first run) | 0.8785 | 0.8586 |
| Lab 2 MARBERTv2, 3 epochs | 0.8788 | 0.8599 |
| Lab 2 CAMeLBERT-mix, 3 epochs | 0.8737 | 0.8545 |
| Lab 3 smoke test, `bert-large-arabertv2` (2,000 rows, 1 epoch) | 0.1643 | 0.0893 |
| Lab 3 smoke test, `bert-large-arabertv02-twitter` (2,000 rows, 1 epoch) | 0.7352 | 0.6011 |

- The Lab 3 smoke-test numbers are **not comparable**. They come from about 63 weight updates; Lab 2 had about 5,400. They only show the notebook runs end to end. The v2 large model was still at chance level after those updates. It is not yet known whether this is the usual slow start of large models or a Farasa preprocessing problem. The student was asked to check the section 2 examples for `+` segmentation marks and the tokens for `[UNK]`.
- **Lab 4** (`DAPT_TEXT = 'train'`, about 56,100 questions, 2,000 held out, 2 epochs, 8 minutes per epoch): held-out perplexity 64.4 before, 20.3 after epoch 1, 17.3 after epoch 2.
- **Per-class F1, baseline then MARBERTv2:**
  - all classes improved;
  - the weakest are الطب العام (0.719 then 0.761), أمراض الجهاز التنفسي (0.741 then 0.767) and أمراض الدم (0.678 then 0.701, recall stuck around 0.67).

### Facts the agent has used when explaining results

These are for explanations in chat only. They must not be written into the notebooks as conclusions.

- Validation noise is about ±0.4–0.5 macro-F1 points (7,267 rows). Seed-to-seed variance is about ±0.3–0.5.
- 3 epochs were as good as 4.
- Expected gains discussed with the student, typical ranges rather than measurements:
  - seed averaging: +0.5 to +1.0;
  - Lab 3 recipe for MARBERT: +0.2 to +0.5;
  - final fit on train + validation: +0.3 to +0.5 on test, which can't be measured on validation;
  - domain-adaptive pretraining: +0.3 to +1.0.
- Judged not worth it: more epochs, a longer max_len, more text cleaning for the transformers.
- Domain-adaptive pretraining on the test text (`DAPT_TEXT = 'all'`) is a gray area. The student should ask the instructor first. The default, `'train'`, keeps validation an honest estimate.

## 6. Open tasks, in order

1. **Lab 4:** commit it with `SMOKE_TEST = False`, then check that the Output tab of the version holds `MARBERTv2-dapt/model.safetensors`.
2. **Lab 3 run 1:** confirm whether the full commit (large models + MARBERTv2 × 3) was done. If not, run it: about 3.3 hours.
3. **Lab 3 run 2:**
   - comment out the entries trained in run 1 and uncomment the three `MARBERTv2-dapt` entries;
   - attach the Lab 4 output, the Lab 3 run 1 output and the Lab 2 output;
   - commit.

   The fair comparison is `MARBERTv2-dapt, 3 seeds averaged` against `MARBERTv2, 3 seeds averaged`.
4. Read the results with the student. Add facts and numbers (no conclusions) to the README, where results are still "will be added here".
5. Optional, if time allows:
   - a `FINAL_FIT` switch that retrains on train + validation with the chosen epochs and blend weight (discussed, **not implemented**);
   - more DAPT epochs;
   - running Lab 1 section 7.
6. Help the student choose the final Kaggle submission, most likely `submission_blend.csv` from the last Lab 3 run.
7. Commit to git only when the student asks.

## 7. Oral-exam topics the student was pointed to

- Why AraBERT v2 needs Farasa segmentation and v02 does not.
- Gradient accumulation, label smoothing, no weight decay on LayerNorm and biases, the collapse check.
- Why averaging seeds helps; why runs of one model count once in the blend.
- Masked-language modelling (15% of tokens chosen; 80% `[MASK]`, 10% random, 10% unchanged), perplexity, why the held-out masks are fixed.
- Why the pooler is copied back when saving the Lab 4 model.
- Why `DAPT_TEXT = 'train'` keeps the validation score honest.
- What the `UNEXPECTED` and `MISSING` weight reports mean when loading a model into a different architecture.
