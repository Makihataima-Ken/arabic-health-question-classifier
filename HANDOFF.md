# Handoff: Arabic medical question classification (HW1)

Working handoff for a coding agent or student continuing the project. Updated 5 Dec 2026. It records the repository state, the experiments, and the competition scores reported by the student. Labs 9, 10 and 11 have now run; the student reported leaderboard scores for both Lab 10 submissions and Lab 11's selected submission.

## Assignment and working rules

- The assignment is in `توصيف الوظيفة.docx`. Coding agents are allowed, but the student must understand all code for the oral exam. Use plain, commented code and explain changes to the student.
- The assignment forbids using AI to write the student's conclusions, observations, or justifications. Do not fill notebook conclusion cells; the student writes those. Discussing experiments in chat and recording factual results in this handoff is allowed. The README should contain facts and numbers, not agent-authored interpretations.
- Work is in groups of two or three. The handoff previously recorded an extension to Saturday night, 5 Dec 2026; verify any later changes with the student.
- Do not commit to git unless the student asks. Do not overwrite locally saved executed notebook output just to change its source; preserve the user's work.
- For a new or changed Kaggle notebook, start with `SMOKE_TEST = True`, then run the full experiment with `False`. Smoke scores and smoke submissions are not valid competition results.

## Data and evaluation

- The task is to classify Arabic medical questions collected from altibbi.com into ten categories. CSV sizes are 58,135 train, 7,267 validation, and 7,267 test rows. Read using `encoding='utf-8-sig'`; questions can include line breaks.
- Normalize the five category spelling variants using `label_mapping.csv`. Within the training split, eight rows in four exact whitespace-normalized question groups have conflicting labels and are removed, leaving 58,127 rows. Same-label duplicates remain.
- Submission format is exactly `id,category`, where `category` is the numeric label ID 0–9. Preserve test/sample-submission ID order. Kaggle rejects category names.
- The assignment mentions accuracy and macro-F1. The student has reported the leaderboard's single numeric score but its exact metric and public/private split have not been independently verified here. Do not assume the public score uses all 7,267 test rows or that the final ranking must match it.
- Nine validation questions match retained training questions after whitespace normalization; five have matching unified labels and four have conflicting labels. Do not delete rows from `validation.csv`: previously saved probabilities assume its exact row order and length. Lab 8 reports an additional score excluding the nine rows using a mask; its epoch selection still used full validation. Near-duplicate or external-pretraining overlap is not resolved by that mask.
- The validation set has been reused for checkpoint selection, blend weights, and experiment choices. Even the later tune/check halves are not pristine holdouts. Final-fit models use validation labels for training, so they have no independent validation score.

## Competition submissions and reported scores

These scores were reported by the student; the repo does not contain Kaggle's scoring results or all submission CSVs. The leaderboard leader was reported as **0.89102**, at the time discussed.

| Submission / approach | Reported Kaggle score | Notes |
|---|---:|---|
| `submission_blend.csv` from the DAPT run of Lab 3 | 0.88076 | Three DAPT MARBERTv2 seeds plus TF-IDF; TF-IDF weight 0.70. |
| `submission_lab5_final_fit.csv` | 0.88116 | Three DAPT MARBERT seeds plus Lab 5 TF-IDF, refit on train + validation. |
| `submission_lab7_medical_with_lab5_final.csv` | 0.87958 | An earlier run blended train-only single-seed vioBERT with Lab 5 final-fit predictions. |
| `submission_lab7_medical_final_fit_blend.csv` | 0.88113 | A later run combined a train + validation vioBERT model with Lab 5 final-fit predictions. Its selected epoch and weight differ from the earlier Lab 7 run, so the scores are not an isolated comparison of final fitting. |
| `submission_lab8_viobert_final_fit.csv` | 0.87922 | Three vioBERT seeds plus TF-IDF, fit on train + validation. |
| `submission_lab10_light_final.csv` | 0.88050 | Newly retrained DAPT seeds plus light-word/light-character TF-IDF, fit on train + validation. |
| `submission_lab10_heavy_final.csv` | 0.88278 | Best reported score before Lab 11. The same newly retrained DAPT seeds plus heavy-word/light-character TF-IDF, fit on train + validation. |
| `submission_lab11_selected.csv` | 0.88375 | Lab 11's selected retuned heavy TF-IDF/DAPT log blend, fit on train + validation. |
| `submission_lab12_nbsvm.csv` | 0.88417 | Best reported score before Lab 14. Lab 11's recipe with the lexical branch replaced by the average of the temperature-scaled SVM and NB-SVM (C=0.3), same log blend at weight 0.30; differs from Lab 11 selected on 30 of 7,267 test labels. |
| `submission_lab13_more_seeds_plus_variants.csv` | 0.88405 | Lab 12 blend with Lab 5's train-only four-epoch DAPT model added to the three Lab 10 final-fit seeds; differs from Lab 12 on 64 of 7,267 test labels. No new seeds were included. |
| `submission_lab14_more_seeds.csv` | **0.88756** | Current best reported score. Lab 12's blend with the transformer branch averaged over nine final-fit DAPT seeds (Lab 10 seeds 42-44 plus new Lab 14 seeds 45-50) instead of three; differs from Lab 12 on 84 of 7,267 test labels. +0.00339 versus Lab 12. |

Keep the Lab 14 nine-seed final-fit submission as the current best reported reference, with Lab 12 NB-SVM, Lab 11 selected, Lab 10 heavy and Lab 5 as fallbacks. A Kaggle public leaderboard can use only part of the test set; small score differences should not be treated as conclusive. Confirm the competition's final-submission selection rules before the deadline.

## Notebooks and current state

| Lab | Notebook | State |
|---|---|---|
| 1 | `HW1_medical_questions.ipynb` | Executed EDA, cleaning, preprocessing comparison and classical baseline. The heavy word pipeline has stemming and normalization; later transformer labs do not use that full pipeline. Section 7 was previously not run; check its current cell outputs if needed. |
| 2 | `HW1_transformer_kaggle.ipynb` | Source notebook for MARBERTv2/CAMeLBERT fine-tuning and ensemble. The local copy currently has no saved outputs. Earlier validation results are below. |
| 3 | `HW1_large_models_kaggle.ipynb` | The current local notebook contains the executed three-seed DAPT run and outputs. The Kaggle committed version supplied the `MARBERTv2-dapt-s{42,43,44}_val_probs.npy` and `_test_probs.npy` files used by later labs. An earlier separate model-blending run was reported by the student to perform worse than the DAPT seeds + TF-IDF blend; its detailed scores were not supplied. |
| 4 | `HW1_dapt_kaggle.ipynb` | Source for continued masked-language-model pretraining of MARBERTv2. The local notebook has no saved outputs, but the committed Kaggle model was successfully attached and used by later runs. |
| 5 | `HW1_improved_blend_kaggle.ipynb` | Executed. Tests SVM settings, calibration, four-epoch DAPT and optional final fit. Its final-fit submission scored 0.88116. The committed Kaggle output contains `lab5_selected_val_probs.npy`, `lab5_selected_test_probs.npy`, and `lab5_final_test_probs.npy`. |
| 6 | `HW1_retrieval_kaggle.ipynb` | Executed word/character TF-IDF nearest-neighbor experiment. Selected retrieval weight was 0.0; the generated final-fit retrieval submission therefore has the same predictions as its Lab 5 final-fit input. |
| 7 | `HW1_medical_checkpoint_kaggle.ipynb` | Executed single-seed `Vionex-digital/vioBERT-v3`, train-only and final-fit blends. Both leaderboard submissions scored below Lab 5. See the checkpoint provenance warning below. |
| 8 | `HW1_viobert_three_seeds_kaggle.ipynb` | Executed three-seed vioBERT replacement and final fit; its final-fit submission scored 0.87922. |
| 9 | `HW1_diagnostics_kaggle.ipynb` | Executed with all four experiment switches enabled and `SMOKE_TEST=False`. Results and filenames are recorded below. |
| 10 | `HW1_heavy_tfidf_final_kaggle.ipynb` | Executed final fit with `SMOKE_TEST=False`; `ACCELERATOR='auto'` selected a Tesla T4 GPU. Light scored 0.88050; heavy scored 0.88278. TPU support exists but this run did not exercise it. |
| 11 | `HW1_tfidf_tuning_kaggle.ipynb` | Executed uncommitted Kaggle version with `SMOKE_TEST=False`. CPU-only retuning of the heavy TF-IDF part used grouped 5-fold CV on train for `C`, character weight and feature variants, then temperature and blend selection on validation tune/check, before final fitting with Lab 10's saved final-fit DAPT seed average. Its tune-selected recipe was the `heavy_C0.2_cw1.0` lexical model, temperature scaling, and a log blend with TF-IDF weight 0.30. It reproduced Lab 10 heavy final probabilities exactly and saved `submission_lab11_selected.csv`, reported at 0.88375. |
| 12 | `HW1_nbsvm_challenger_kaggle.ipynb` | Executed with `SMOKE_TEST=False`; the optional Lab 9 grouped check and AraBERT path were not run. Fixed challenger: average of Lab 11's temperature-scaled SVM and NB-SVM (C=0.3) in the same log blend at lexical weight 0.30, with no new weight selection. Reproduced Lab 11 selected test probabilities exactly. `submission_lab12_nbsvm.csv` reported at 0.88417. |
| 13 | `HW1_more_seeds_blend_kaggle.ipynb` | Executed with `SMOKE_TEST=False`. Keeps Lab 12's lexical branch and log blend at 0.30 and changes only the transformer average. This run had no new final-fit seeds attached and no Lab 9 variants; only Lab 5's four-epoch train-only model was available as a variant. It reproduced Lab 12 test probabilities exactly and saved only `submission_lab13_more_seeds_plus_variants.csv` (Lab 10 seeds 42-44 plus Lab 5 four-epoch), reported at 0.88405. |
| 14 | `HW1_more_seeds_final_kaggle.ipynb` | Executed 5 Dec 2026 on a Kaggle T4 with `SMOKE_TEST=False`, `TIME_BUDGET_MINUTES=140`. Rebuilds Lab 12's lexical branch (code copied verbatim) on train + validation, loads Lab 10 seeds 42-44, reproduces Lab 12 exactly, then trained all six new final-fit DAPT seeds 45-50 (Lab 10 recipe, 3 epochs) in 108 minutes. `submission_lab14_more_seeds.csv` is the equal-weight average of nine final-fit seeds (42-50) in Lab 12's log blend; the student reported **0.88756** (Lab 12: 0.88417). |
| 15 | `HW1_final_submission_summary.ipynb` | Created 5 Dec 2026; markdown only, no code. Factual record of the final submission (`submission_lab14_more_seeds.csv`, 0.88756): pipeline diagram, final settings and the lab where each was chosen, each lab's contribution with recorded results, experiments not used, Kaggle scores by lab, limits of the numbers, and reproduction steps (Labs 4, 10, 14). The conclusion cell is left for the student. |

### Notebook details and saved artifacts

- Lab 3 DAPT recipe uses seeds 42, 43 and 44, learning rate `3e-5`, batch size 32, label smoothing 0.1, 10% warmup, AdamW without decay on biases/LayerNorm, AMP, clipping, and best epoch by validation macro-F1. The completed DAPT run blended **only those three DAPT seeds** with TF-IDF; no earlier transformer probability files were loaded in that run.
- Lab 5's final-fit blend used word and character TF-IDF plus balanced `LinearSVC(C=0.3)`, character feature weight 2.0, and TF-IDF blend weight 0.7. It retrained the transformer seeds on train + validation for 3, 3 and 2 epochs with a three-epoch schedule, and retrained the SVM on the combined data. Conflicting questions were filtered again, leaving **65,386 rows**. The weight was chosen using earlier validation predictions and is reused for final fit.
- Lab 5 tested `C=0.1/0.3/1.0`, class weighting, character feature weights and sigmoid calibration. Its tune-selected configuration was `char_2.0`; its check-split score was lower than the original Lab 3 blend's check score. The four-epoch replacement seed did not improve the blend in the saved run.
- Lab 6 tested k = 3, 5, 10, 20 and weights 0–0.30. Five neighbors with weight 0.05 gave 0.8905 full-validation accuracy versus 0.8901 for the Lab 5 train-only baseline, but was worse on the tune subset; the tune-selected weight was 0.0.
- Lab 7's later final-fit run selected a medical blend weight of 0.10 and epoch 3. The earlier train-only submission run selected 0.20 and epoch 2. Both used one vioBERT seed; do not infer the effect of final fit alone by comparing those leaderboard scores.
- Lab 8 fine-tuned three vioBERT seeds with `3e-5`, then averaged them with the same Lab 5 TF-IDF recipe. All three validation seeds selected epoch 3; final fit used the previously fixed 3/3/2 epoch schedule to mirror Lab 5.
- Lab 9 compared heavy word / light character TF-IDF with light word / light character TF-IDF. The full-validation blends scored respectively 0.8916 accuracy / 0.8732 macro-F1 and 0.8901 / 0.8712. The heavy option scored 0.8907 on tune and 0.8924 on check, versus 0.8902 and 0.8899 for the light option. The saved `submission_lab9_tfidf_train_only.csv` uses training data only, unlike the Lab 5 final fit.
- Lab 9 also tried replacing one of three DAPT seeds with alternative fine-tuning settings. The class-weighted variant scored 0.8916 / 0.8732 on full validation but was below the baseline on the tune subset; the baseline recipe was selected on tune. Three grouped out-of-fold models, trained from original MARBERTv2 on roughly two-thirds of training data each, had overall OOF accuracy 0.8750 and macro-F1 0.8585. They generated `lab9_oof_label_review.csv` for human review; a confident disagreement is not proof of a wrong label. The semantic retrieval experiment selected weight 0.0 on tune. Four train-only submission files were generated.
- Lab 10 fit both the Lab 9 heavy-word/light-character and light-word/light-character TF-IDF models on 65,386 combined train + validation rows after conflict filtering. It retrained DAPT seeds 42/43/44 for 3/3/2 epochs with a three-epoch schedule and the Lab 5 recipe. It blends the same new seed average into both TF-IDF variants at TF-IDF weight 0.7; their test labels differ on **46 of 7,267** rows. The student reported scores of 0.88278 for `submission_lab10_heavy_final.csv` and 0.88050 for `submission_lab10_light_final.csv`. These final-fit models have no independent validation score. The newly retrained seeds may differ from the original Lab 5 final-fit seeds.
- Lab 10 saves `lab10_dapt_s{42,43,44}_test_probs.npy`, `lab10_dapt_seed_average_test_probs.npy`, both SVM test-probability arrays and both blend-probability arrays. These can be reused from the committed Kaggle output if available. The code supports one TPU device through PyTorch/XLA, but only the CUDA/Tesla T4 path is evidenced by the completed run.
- Lab 11's full run selected the retuned `heavy_C0.2_cw1.0` lexical model from its training-only grouped CV. On the reused validation tune/check split, its selected temperature-scaled log blend with Lab 3's DAPT validation average used a TF-IDF weight of 0.30 and scored 0.8927/0.8763 (accuracy/macro-F1) on tune, 0.8913/0.8711 on check, and 0.8920/0.8738 on full validation. Final fitting on 65,386 filtered train + validation rows reproduced Lab 10 heavy exactly, then saved `submission_lab11_selected.csv` and `submission_lab11_features_only.csv`; the selected submission differs from Lab 10 heavy on 78 of 7,267 test labels. The student reported 0.88375 for the selected submission.
- Lab 12 recomputed the same out-of-fold temperatures as Lab 11 (SVM 0.299, NB-SVM 0.355). On training-only grouped 5-fold OOF lexical predictions, the SVM + NB-SVM average changed 1,085 of 58,127 labels (536 fixed, 351 broken): accuracy 0.86616 to 0.86934, macro-F1 0.84847 to 0.85123. After the log blend with Lab 3's DAPT validation average, 30 of 7,267 validation labels changed (15 fixed, 12 broken): full validation 0.89198 to 0.89239 accuracy and 0.87382 to 0.87428 macro-F1; tune half -0.00055 and check half +0.00138 accuracy. The exact-overlap mask removed none of the changed rows. The final fit changed 30 of 7,267 test labels versus Lab 11 selected; the student reported 0.88417.
- Lab 13 validation (train-only Lab 3 seeds, Lab 12 lexical branch, log blend 0.30): mean over seed subsets of size 1/2/3 gave full-validation blend accuracy 0.88771/0.89065/0.89239 and macro-F1 0.86722/0.87148/0.87428; transformer-alone accuracy 0.88290/0.88464/0.88537. Adding Lab 5's four-epoch model (seed 42) to the three seeds gave tune 0.89265 (reference 0.89210), check 0.88993 (reference 0.89268), full 0.89129/0.87166 (reference 0.89239/0.87428), 22 fixed and 30 broken. The submitted variant file scored 0.88405 versus Lab 12's 0.88417.
- Lab 14 (final fit, no validation measurement possible because the seeds train on validation): Lab 12 reproduced with 0 differing labels and maximum probability difference 0.0. Each new seed took 17.6-17.9 minutes (about 5.8 minutes per epoch); epoch-3 training loss 0.6341-0.6374 (Lab 10 seeds 42/43: 0.6360/0.6355; Lab 10 seed 44 ran 2 epochs). Each new seed agreed with the Lab 10 three-seed average on 0.9652-0.9664 of test labels (Lab 10 members: 0.9773/0.9752/0.9656). Test labels changed versus Lab 12 as seeds were added: 4 seeds 43, 5 seeds 72, 6 seeds 76, 7 seeds 90, 8 seeds 86, 9 seeds 84 of 7,267. The student reported 0.88756 for the nine-seed submission, +0.00339 versus Lab 12's 0.88417.

## Validation results recorded so far

These are validation results, **not** Kaggle scores. The validation data and model-selection conditions vary by row.

| Model or blend | Accuracy | Macro-F1 |
|---|---:|---:|
| Majority class | 0.1373 | 0.0242 |
| Lab 1 word TF-IDF baseline, balanced LinearSVC | 0.8602 | 0.8399 |
| Lab 2 MARBERTv2, 3 epochs | 0.8788 | 0.8599 |
| Lab 2 CAMeLBERT-mix, 3 epochs | 0.8737 | 0.8545 |
| Lab 3 DAPT MARBERTv2, three seeds averaged | 0.8854 | 0.8655 |
| Lab 3 word + character TF-IDF SVM | 0.8687 | 0.8494 |
| Lab 3 three DAPT seeds + TF-IDF, weight 0.70 | 0.8905 | 0.8716 |
| Lab 5 train-only selected `char_2.0` blend | 0.8901 | 0.8712 |
| Lab 8 three vioBERT seeds + TF-IDF | 0.8901 | 0.8700 |
| Lab 9 three DAPT seeds + heavy-word/light-character TF-IDF | 0.8916 | 0.8732 |
| Lab 11 selected retuned heavy TF-IDF/DAPT log blend | 0.8920 | 0.8738 |

- Lab 3's final blend had 796 validation mistakes. Its weaker per-class F1 scores included الطب العام 0.780, أمراض الدم 0.710 and أمراض الجهاز التنفسي 0.789. Categories overlap semantically; inspect actual examples rather than assuming all disagreement means an incorrect label.
- Lab 8's validation comparison without the nine exact overlaps was 0.8905 accuracy / 0.8716 macro-F1 for the Lab 5 train-only blend and 0.8903 / 0.8703 for the vioBERT blend.
- Lab 4 used training text only for DAPT, with about 56,100 training questions and 2,000 held out, and reported held-out perplexity 64.4 before, 20.3 after epoch 1, and 17.3 after epoch 2. Lower MLM perplexity does not itself establish downstream classification improvement.
- Earlier speculative gain estimates and noise ranges were not measured in this project and should not be represented as guaranteed results.

## Text preparation

- Lab 1 tested various preprocessing pipelines. Its selected heavy word pipeline replaces punctuation, lowercases, separates Arabic letters and digits, normalizes `ة` and `ى`, applies ISRI stemming, and removes words from its top-ten list. Its word-only final preprocessing experiment scored 0.8590 accuracy and 0.8362 macro-F1.
- Later MARBERT/vioBERT training and DAPT instead use `light_clean`: remove diacritics and tatweel, collapse letters repeated three or more times, separate adjacent Arabic letters and digits, and normalize whitespace. They retain punctuation and do not apply Lab 1 stemming or `ة`/`ى` normalization. Their tokenizers further process the text.
- Later TF-IDF and lexical retrieval apply the same light cleaning followed by punctuation-to-space and lowercase. Lab 9 compares a heavy word branch with a light character branch.
- Some AraBERT v2 experiments in Lab 3 use the model's preprocessing and Farasa segmentation; this is separate from the MARBERT recipe.

## Checkpoint provenance and leakage

The default Lab 7/8 checkpoint, `Vionex-digital/vioBERT-v3`, is a MARBERTv2 model further pretrained on medical text. Its [model card](https://huggingface.co/Vionex-digital/vioBERT-v3) identifies an Altibbi-derived AHD corpus in pretraining. This assignment's questions also come from Altibbi; overlap with the assignment validation/test questions is possible and was not ruled out. The model card's exclusion of its own benchmark splits does not establish exclusion of this competition's splits. Ask the instructor and check the competition rules before relying on or submitting results from this checkpoint. The student has already submitted Lab 7 and Lab 8 results; preserve that history.

Avoid using competition test text for DAPT or pseudo-labeling without explicit permission under the competition and instructor rules. Using a different model or a fresh validation split does not automatically remove overlap in an external pretrained checkpoint.

## Kaggle workflow and local environment

- Create a Kaggle notebook and attach the competition data plus required committed notebook outputs with Add Input. Select a GPU for transformer experiments and turn Internet on if models/packages need downloading.
- Only **Save Version → Save & Run All** produces a committed version whose output can be attached or downloaded later. Reattach a notebook input after a new commit because attachments are version-pinned.
- The local workspace is Windows/PowerShell and uses `uv` / `.venv`. The current `.venv` successfully ran pandas, scikit-learn, SciPy, NLTK and CPU smoke tests using synthetic predictions; it lacked PyTorch when last checked. GPU notebook paths still require a Kaggle smoke run. Earlier handoff claims that all Python was blocked are outdated.
- No `.npy` prediction arrays or Lab 5/Lab 8/Lab 10 submission CSVs were present in the repo at this update. They are Kaggle output artifacts. Saved notebook outputs contain metrics and printed filenames, not necessarily the files themselves.
- `farasa-api.qcri.org` was unreachable from Kaggle. Lab 3 source includes a GitHub mirror for the farasapy jars for AraBERT v2 segmentation.

## Next steps

1. Preserve the best reported candidate, `submission_lab14_more_seeds.csv` at **0.88756**, with `submission_lab12_nbsvm.csv` at 0.88417, `submission_lab11_selected.csv` at 0.88375, `submission_lab10_heavy_final.csv` at 0.88278 and the Lab 5 final-fit candidate at 0.88116 as fallbacks. Confirm the competition's final-submission selection rules before the deadline.
2. Compare promising changes using the same validation rows, both accuracy and macro-F1, and the competition's actual ranking metric. The validation set has already been reused; prefer consistent effects across folds or a fresh holdout to tiny gains on a single split. Fold MARBERT results are not directly comparable to DAPT models as if only the split changed.
3. If desired, review the Lab 9 OOF disagreement file manually. Avoid automatic changes to labels based solely on model confidence.
4. Help the student document factual results in the README and prepare their own notebook conclusions and oral-exam explanations. Do not commit unless asked.

## Oral exam topics

- Light vs heavy Arabic preprocessing; why TF-IDF and pretrained transformers may need different treatment.
- Word/character TF-IDF, LinearSVC decision scores, softmax vs calibrated probabilities, and blend weights.
- Fine-tuning, DAPT/MLM, warmup, AdamW, label smoothing, AMP, gradient clipping, seeds and ensembling.
- Validation leakage, exact/near duplicates, cross-validation, out-of-fold predictions, train-only vs train + validation final fit, and leaderboard uncertainty.
- Why model provenance matters, including the possible vioBERT/Altibbi overlap.
- Why AraBERT v2 may require Farasa segmentation and how to interpret expected `MISSING`/`UNEXPECTED` weights when switching model heads.
