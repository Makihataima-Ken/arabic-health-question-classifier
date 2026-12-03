# Arabic Medical Question Classification

Homework 1 of the NLP lab (5th year, Artificial Intelligence department). The task is to classify Arabic medical questions collected from altibbi.com into 10 medical categories. The work is scored in a Kaggle competition, on accuracy and macro-F1.

The assignment description is in `توصيف الوظيفة.docx`.

## Task

| | |
|---|---|
| Input | One question in Arabic (Modern Standard Arabic mixed with dialects, some Latin terms) |
| Output | One of 10 categories |
| Train / validation / test | 58,135 / 7,267 / 7,267 questions |
| Class imbalance | Largest class is about 4.9 times the smallest |

The categories and their ids (from `label_mapping.csv`):

| id | Category | | id | Category |
|---|---|---|---|---|
| 0 | أمراض العيون | | 5 | أمراض الأطفال |
| 1 | الأمراض الجلدية | | 6 | ارتفاع ضغط الدم |
| 2 | الطب العام | | 7 | صحة الأسنان |
| 3 | أمراض نسائية | | 8 | أمراض الدم |
| 4 | أمراض الغدد الصماء | | 9 | أمراض الجهاز التنفسي |

## Repository contents

| File | What it is |
|---|---|
| `HW1_medical_questions.ipynb` | Lab 1: EDA, data quality, preprocessing experiments, TF-IDF baseline, submission, TF-IDF improvements. Runs locally on CPU. |
| `HW1_transformer_kaggle.ipynb` | Lab 2: fine-tuning pretrained Arabic BERT base models and blending them with TF-IDF. Runs on Kaggle with a GPU. |
| `HW1_large_models_kaggle.ipynb` | Lab 3: fine-tuning large Arabic BERT models and MARBERTv2 with several seeds, and blending them with the Lab 2 models. Runs on Kaggle with a GPU. |
| `HW1_dapt_kaggle.ipynb` | Lab 4: domain-adaptive pretraining of MARBERTv2 (masked-language modelling on the question text). Its output is fine-tuned in Lab 3. Runs on Kaggle with a GPU. |
| `train.csv`, `validation.csv` | Columns `id`, `question`, `category` |
| `test.csv` | Columns `id`, `question` |
| `label_mapping.csv` | Category name to label id |
| `sample_submission.csv` | Submission template (`id`, `category`) |
| `submission.csv` | Baseline submission produced by Lab 1, section 6 |
| `pyproject.toml`, `uv.lock`, `.python-version` | Python environment (managed with uv) |

All CSV files are UTF-8 with a byte order mark, so they are read with `encoding='utf-8-sig'`. Questions can contain line breaks.

## Setup

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12.

```bash
uv sync
```

Then open `HW1_medical_questions.ipynb` in VS Code or Jupyter, select the `.venv` kernel and run all cells. The NLTK Arabic stop-word list is downloaded on the first run.

To use Jupyter in the browser instead:

```bash
uv run --with jupyter jupyter lab
```

## Lab 1: `HW1_medical_questions.ipynb`

| Section | Content |
|---|---|
| 0. Setup | Imports, random seed, helper to draw Arabic text in matplotlib |
| 1. Load the data | The five CSV files |
| 2. EDA | Class distribution, text length, vocabulary, scripts and symbols, manual reading, duplicates and split overlap |
| 3. Data quality | Missing values, label problems, text problems, log of every row change |
| 4. Text preprocessing | Each step tested as an experiment against the same fixed model, then the final pipeline |
| 5. Baseline model | TF-IDF features, five simple classifiers, per-class report, confusion matrix, error reading |
| 6. Submission | Refit on train plus validation, write `submission.csv` |
| 7. Improving the TF-IDF model | Regularization strength, character n-grams, word plus character features, second submission |

### Data cleaning applied

- **Label unification.** The raw `category` column has 14 distinct values, because 5 categories also appear spelled without the hamza (for example `امراض العيون` next to `أمراض العيون`). These are mapped to the official names, leaving 10 classes. The original value is kept in `category_raw`.
- **Conflicting labels.** 8 training rows whose question text appears with more than one category are dropped (58,135 to 58,127 rows).

### Final preprocessing pipeline

Applied in this order, to train, validation and test alike:

1. Punctuation to space
2. Lowercase (Latin letters)
3. Split a digit glued to an Arabic letter (Latin tokens such as `b12` are left intact)
4. `ة` to `ه`
5. `ى` to `ي`
6. ISRI stemming
7. Removal of the most frequent words
8. Whitespace cleanup

### Features and model

- TF-IDF bag of words: word unigrams and bigrams, whitespace tokens, `min_df=2`, sublinear term frequency (152,582 features).
- Baseline classifier: linear SVM with balanced class weights.

### Results on validation

| Model | Train accuracy | Validation accuracy | Validation macro-F1 |
|---|---|---|---|
| Majority class | 0.1374 | 0.1373 | 0.0242 |
| Multinomial Naive Bayes | 0.9536 | 0.8174 | 0.7639 |
| Logistic Regression | 0.9166 | 0.8519 | 0.8279 |
| Linear SVM | 0.9963 | 0.8590 | 0.8362 |
| **Linear SVM (balanced)** | 0.9953 | **0.8602** | **0.8399** |

F1 per class for the baseline:

| Category | F1 | Validation rows |
|---|---|---|
| صحة الأسنان | 0.944 | 409 |
| أمراض العيون | 0.939 | 998 |
| أمراض نسائية | 0.926 | 994 |
| أمراض الأطفال | 0.903 | 999 |
| الأمراض الجلدية | 0.871 | 996 |
| أمراض الغدد الصماء | 0.844 | 932 |
| ارتفاع ضغط الدم | 0.835 | 500 |
| أمراض الجهاز التنفسي | 0.741 | 202 |
| الطب العام | 0.719 | 995 |
| أمراض الدم | 0.678 | 242 |

Section 7 (regularization and character n-grams) has not been run yet; its results will be added here.

### Output files

| File | Produced by |
|---|---|
| `submission.csv` | Section 6, baseline |
| `submission_tfidf_v2.csv` | Section 7.4, improved TF-IDF model |
| `tfidf_val_scores.npy`, `tfidf_test_scores.npy` | Section 7.4, decision scores for blending with Lab 2 |

## Lab 2: `HW1_transformer_kaggle.ipynb`

Fine-tunes pretrained Arabic BERT models for the same task, trains a short TF-IDF model next to them, and blends all of them into one ensemble. It is self-contained: it loads the data, unifies the labels and drops the conflicting rows on its own.

| Section | Content |
|---|---|
| 0–2 | Setup, data loading, light text cleaning |
| 3. Tokenization | Subword example and question length in tokens, per model |
| 4. Fine-tuning | Every model in `MODEL_NAMES` is trained in turn; the best epoch's probabilities are kept |
| 5. TF-IDF model | Word 1-2 grams plus character 2-5 grams, class-balanced linear SVM |
| 6. Ensemble | Transformers averaged, then the TF-IDF model added with a weight chosen on validation |
| 7. Submission | One file per transformer and one for the ensemble |

### How to run

1. On the Kaggle competition page, create a new notebook (this attaches the competition data) and import `HW1_transformer_kaggle.ipynb`.
2. In the notebook settings, set **Accelerator** to GPU and **Internet** to On (needed to download the pretrained model).
3. Run all cells.

### Settings

| Setting | Value |
|---|---|
| Models | `UBC-NLP/MARBERTv2` and `CAMeL-Lab/bert-base-arabic-camelbert-mix` |
| Maximum length | 128 tokens |
| Batch size | 32 |
| Epochs | 3 per model, best epoch by validation macro-F1 is kept |
| Learning rate | 2e-5, linear schedule with 10% warmup |
| Weight decay | 0.01 |
| Seed | 42 |

Text is cleaned lightly only: diacritics and tatweel removed, repeated letters collapsed, digits split from Arabic letters, whitespace tidied. There is no stemming or stop-word removal here.

The training loop is written in plain PyTorch (mixed precision, gradient clipping), not with the Hugging Face `Trainer`.

### Output files (in `/kaggle/working`)

| File | Content |
|---|---|
| `submission_ensemble.csv` | Test predictions of the final blend |
| `submission_<model>.csv` | Test predictions of each transformer alone |
| `<model>_val_probs.npy`, `<model>_test_probs.npy` | Class probabilities of each transformer |
| `ensemble_val_probs.npy`, `ensemble_test_probs.npy` | Class probabilities of the final blend |

`<model>` is the short model name, for example `MARBERTv2`.

### Results on validation

First run, MARBERTv2 alone, 4 epochs:

| Model | Validation accuracy | Validation macro-F1 |
|---|---|---|
| Lab 1 baseline | 0.8602 | 0.8399 |
| MARBERTv2 | 0.8785 | 0.8586 |

Second run, 3 epochs each:

| Model | Validation accuracy | Validation macro-F1 |
|---|---|---|
| MARBERTv2 | 0.8788 | 0.8599 |
| CAMeLBERT-mix | 0.8737 | 0.8545 |

The ensemble results of this run will be added here.

## Lab 3: `HW1_large_models_kaggle.ipynb`

Fine-tunes large Arabic BERT models (24 layers, about 370M parameters) and blends them with the Lab 2 models and a TF-IDF model. Self-contained like Lab 2.

| Section | Content |
|---|---|
| 0. Setup | Installs `arabert` and `farasapy`, checks for Java, copies the Farasa jar files from the farasapy GitHub repository (the official download server `farasa-api.qcri.org` was unreachable), settings |
| 1. Load the data | Same loading, label unification and conflicting-label drop as Labs 1 and 2 |
| 2. Text preparation | Light cleaning, then the official AraBERT preprocessing (Farasa segmentation for v2) |
| 3. Tokenization | Question length in tokens per model |
| 4. Fine-tuning | Gradient accumulation, label smoothing, no weight decay on biases and LayerNorm, collapse check |
| 5. Evaluation | Comparison with Labs 1 and 2, F1 per class |
| 6. Blend | Loads attached Lab 2 probabilities, adds a TF-IDF model, averages |
| 7. Submission | One file per model and one for the blend |

### Models

| Model | Max length | Learning rate | Batch | Epochs |
|---|---|---|---|---|
| `aubmindlab/bert-large-arabertv2` (Farasa-segmented input) | 128 | 1.5e-5 | 16 × 2 accumulation | 3 |
| `aubmindlab/bert-large-arabertv02-twitter` | 64 | 1.5e-5 | 16 × 2 accumulation | 3 |
| `UBC-NLP/MARBERTv2`, 3 runs (seeds 42, 43, 44) | 128 | 3e-5 | 32 | 3 |

An entry with a `seed` key trains the same model again; its file names get the seed (`MARBERTv2-s43`). Runs of one model are averaged in the evaluation, the blend and the submissions. If a run does not learn (macro-F1 below 0.3 after epoch 1), it is retried with the seed plus 100.

Commented entries in the settings cell: `bert-large-arabertv02` (no Farasa), MARBERTv2 after Lab 4 (`MARBERTv2-dapt`, 3 seeds) and CAMeLBERT-mix with the Lab 3 recipe.

In the blend, runs of one model count as one model. Models listed in `BLEND_SKIP`, or with validation macro-F1 below 0.3, are left out. Probability files whose names start with `ensemble` or `blend` are not loaded.

### How to run

1. Kaggle notebook with GPU and Internet on, competition data attached. Optionally attach the Lab 2 output (or its `.npy` files as a private dataset) for the blend.
2. Run all with `SMOKE_TEST = True` (about 15 minutes, 2,000 training questions, 1 epoch) to check the notebook.
3. Set `SMOKE_TEST = False` and use **Save Version → Save & Run All (Commit)**. About 3.3 hours: 2.5 for the two large models, about 16 minutes per MARBERTv2 run.
4. Optional second run after Lab 4: comment out the entries already trained, uncomment the `MARBERTv2-dapt` entries, attach the Lab 4 output and the first run's output, commit again.

### Output files

| File | Content |
|---|---|
| `submission_blend.csv` | Test predictions of the final blend |
| `submission_<run>.csv` | Test predictions of each run trained here |
| `submission_<model>_seed_avg.csv` | Test predictions of a model trained with several seeds, runs averaged |
| `<run>_val_probs.npy`, `<run>_test_probs.npy` | Class probabilities of each run trained here |
| `blend_val_probs.npy`, `blend_test_probs.npy` | Class probabilities of the final blend |
| `lab3_history.csv` | Loss and validation scores per epoch |

`<run>` is the short model name, plus `-s<seed>` for entries with a seed.

### Results

Smoke test only so far (2,000 training questions, 1 epoch, not comparable with Lab 2): it ran end to end with the Farasa files from GitHub. Full-run results will be added here.

## Lab 4: `HW1_dapt_kaggle.ipynb`

Domain-adaptive pretraining: MARBERTv2 continues its masked-language-model pretraining on the competition questions before it is fine-tuned in Lab 3.

| Section | Content |
|---|---|
| 0. Setup | Imports, settings |
| 1. Text | Same light cleaning as Lab 3, duplicates removed, 2,000 questions held out |
| 2. Masked-language-model data | 15% of tokens chosen per batch (80% `[MASK]`, 10% random, 10% unchanged); fixed masks for the held-out questions |
| 3. Continued pretraining | Held-out loss and perplexity before and after each epoch |
| 4. Save | Adapted encoder with the original MARBERTv2 pooler, plus tokenizer, saved to `MARBERTv2-dapt/` |

| Setting | Value |
|---|---|
| Text (`DAPT_TEXT`) | `'train'`: training questions only (default). `'all'`: training, validation and test questions, text only |
| Epochs | 2 |
| Maximum length | 128 tokens |
| Batch size | 32 |
| Learning rate | 5e-5, linear schedule with 6% warmup |

### How to run

1. Kaggle notebook with GPU and Internet on, competition data attached.
2. Run all with `SMOKE_TEST = True`, then set it to `False` and commit. About 16 minutes (8 minutes per epoch).
3. In Lab 3, attach this notebook's output and uncomment the `MARBERTv2-dapt` entries.

### Results

`DAPT_TEXT = 'train'`: about 56,100 training questions (1,754 batches of 32), 2,000 held out.

| Epoch | Training loss | Held-out loss | Held-out perplexity | Minutes |
|---|---|---|---|---|
| 0 (before) | | 4.165 | 64.4 | |
| 1 | 3.371 | 3.011 | 20.3 | 7.9 |
| 2 | 2.935 | 2.851 | 17.3 | 8.1 |

The effect on classification is measured in Lab 3 (`MARBERTv2-dapt` against plain MARBERTv2, same seeds).

### Output files

| File | Content |
|---|---|
| `MARBERTv2-dapt/` | Adapted model and tokenizer, loaded by Lab 3 |
| `dapt_history.csv` | Training loss, held-out loss and perplexity per epoch |

## Submission format

A CSV with the columns `id` and `category`, one row per test question, in the order of `sample_submission.csv`. `category` holds the label id (0–9) from `label_mapping.csv`, not the category name. Kaggle rejects names with `Evaluation Exception: The input string 'أمراض' was not in a correct format`.

