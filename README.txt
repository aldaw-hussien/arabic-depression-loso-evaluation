CODE AND RESULTS FOR
Out-of-Source Generalisation of Arabic Depression Text Classifiers: A Leave-One-Source-Out Evaluation
Aldaw Hussien and Bassam Alkindy (Mustansiriyah University, Baghdad, Iraq)
Contact: aldaw@uomustansiriyah.edu.iq   ORCID of the first author: 0009-0000-0512-2814
Study registration: https://osf.io/fx564

----------------------------------------------------------------------
1. WHAT THIS IS
----------------------------------------------------------------------
This package holds the scripts, the aggregate results and the per-text predictions behind every table and figure of the paper and its supplement. The study trains classifiers of depressed against not-depressed Arabic text on two of three sources and tests them on the third (AraDepSu, DCAT10, AMG), with a fourth source (Alhuri) as an extra test set. Models: a TF-IDF logistic-regression baseline, three fine-tuned encoders (AraBERT v02, MARBERT, CAMeLBERT-mix; five seeds, majority vote) and a zero-shot language model (Qwen3-8B).

NO TEXT OF ANY SOURCE IS IN THIS PACKAGE. Per-text results are keyed only by the source's own sequential row index (N, train:N or test:N), with the label, the part and the prediction or score. No text, no tweet or user identifier and no text-derived hash is released. The only Arabic text of the package is the list of cue words (results/cue_word_lists/cue_lists_per_fold.json, as printed in Section S26 of the Supplement), a table of counts per cue word (results/registered_run_analyses/cue_word_label_purity_counts_by_source.csv) and short test strings inside scripts.

----------------------------------------------------------------------
2. CONTENT
----------------------------------------------------------------------
scripts/
  data_preparation/      cleaning of the sources, split lists and cue-word lists
  registered_runs/       baseline, encoder fine-tuning and zero-shot scripts of the registered runs
  analysis_registered_runs/   tables and numbers computed from the registered predictions (10,000 resamples for Tables 2 and 3 and S19)
  encoders_stored_scores/     encoder scripts of the second platform that store scores (main folds, label B, in-source ceiling, retraining without words, test-time input changes, single-source training, nested search)
  analysis_stored_scores/     analyses of the stored scores, and release-time extraction scripts (they carry that remark in their header)
  leakage_audit/         character-similarity audit, sentence-embedding audit, pretraining-exposure probe
  random_word_control/   random-word control for the encoders and the baseline
  baseline_exploratory/  optimiser search, source-to-source transfer, pooled against single-source (baseline)
  figures/               the five figures redrawn with matplotlib
tools/privacy_scan_counts_only.py   the scan that checked this package (prints counts only); result in PRIVACY_SCAN_RESULT.txt
results/
  data_preparation/      split list (fold, part, source, row index), removal log (source, row index, reason), cleaning and split counts
  cue_word_lists/        the 50 words per fold in three classes
  registered_runs/predictions/   228 files: one per model, word condition, held-out source and seed (baseline: 3 files); rows [source, row index, label, prediction] for the parts in_source_reference, test_unseen_source, extra_test_Alhuri
  registered_run_analyses/       aggregate results computed from the registered predictions
  stored_scores/         scores (logit margin) and predictions of the second-platform runs, rows [source, row index, position, label, prediction, margin]
  stored_score_analyses/ aggregate results computed from the stored scores
  zero_shot_llm/         prompt, predictions of the language model (row index, label, prediction, parseable) and its analysis
  leakage_audit/, pretraining_exposure_probe/, random_word_control/, baseline_exploratory/, encoders_exploratory/   aggregate results of the exploratory analyses
supplement/             Supplementary Material of the paper (PDF), Sections S1-S26, Tables S1-S36, Figures S1-S11
README.txt, TABLE_TO_FILE_MAP.txt, ENVIRONMENT.txt, SCRIPT_CHECKSUMS.txt, PRIVACY_SCAN_RESULT.txt, LICENSE, CITATION.cff

----------------------------------------------------------------------
3. TABLE-TO-FILE MAP
----------------------------------------------------------------------
TABLE_TO_FILE_MAP.txt lists, for every table and figure of the main text and the supplement, the result file, the script that produced it and whether it can be re-run from the files of this package. Tables and figures without a source file in the package are listed in its last section (S28 and Figure S5; the per-run files behind S16, S17 and the encoder random-word control).

----------------------------------------------------------------------
4. WHAT IS NOT RELEASED, AND WHY
----------------------------------------------------------------------
  - The texts of AraDepSu. They are available from the authors of the dataset (Hassib et al., 2022, WANLP) and were used with their permission.
  - The texts of DCAT10 (Nassar, Helmy and Ramadan, 2022, Harvard Dataverse, doi 10.7910/DVN/YHMYEQ), AMG (Alkasem et al., 2026, Discover Artificial Intelligence, doi 10.1007/s44163-026-00842-y) and Alhuri (Alhuri, 2023, GitHub repository Depression-detector). They are cited in the paper with their access details. The Alhuri repository states no licence, so its texts are not redistributed. The MSA mood and depression dataset (Maghraby and Ali, 2022, Data in Brief, doi 10.1016/j.dib.2022.107999) is used only for the counts of Table S25.
  - The cleaned file that the scripts read (clean_sources_INTERNAL_not_for_release.csv). It is built by scripts/data_preparation/build_clean_sources.py from the original files of the four sources, so anyone with legitimate access to the sources can rebuild it (the file name is the name the scripts expect).
  - Per-text numbers that need the text to be useful or carry a text-derived value (for example the per-text similarity files of the leakage audit and the per-run files of the random-word control).
  - Per-run training files of some exploratory runs (single-source encoders, nested search). Their summaries are released where the paper uses them (see TABLE_TO_FILE_MAP.txt, section E).
  - Model weights and the language-model checkpoints (public; revisions in ENVIRONMENT.txt).

----------------------------------------------------------------------
5. HOW TO RE-RUN
----------------------------------------------------------------------
Level 1: from the released files only (CPU, no text). Run each script from any folder with Python 3 (numpy, pandas, scipy, scikit-learn, matplotlib; versions in ENVIRONMENT.txt) and write to a folder of your own. Examples (P = results/registered_runs/predictions, S = results/stored_scores/main_folds):
  python3 -I scripts/analysis_registered_runs/same_source_loss_and_pooled_gap.py P/ table3.csv           (Table 2; 10,000 resamples)
  python3 -I scripts/analysis_registered_runs/cue_removal_and_model_comparisons.py P/ outdir                      (Table 3, model comparisons)
  python3 -I scripts/analysis_registered_runs/equal_class_share_loss.py                                           (Table S19; writes to the current folder)
  python3 -I scripts/analysis_registered_runs/alhuri_extra_test_summary.py results alhuri.csv                     (Table S2)
  python3 -I scripts/analysis_registered_runs/overfitting_diagnostics.py                                          (Table S11)
  python3 -I scripts/analysis_stored_scores/seen_part_sensitivity_specificity_auroc.py S/ outdir                   (Table S20, Figure 2)
  python3 -I scripts/analysis_stored_scores/ideation_excluded_vs_main_summary.py results/stored_scores label_b.csv         (Table S21, encoders)
  python3 -I scripts/analysis_stored_scores/in_source_ceiling_vs_registered_summary.py results ceiling.csv        (Table S33)
  python3 -I scripts/analysis_stored_scores/removal_retrained_summary.py results removal.csv                      (Table S34)
  Scripts that import other scripts of the package find them from their own location; the package root is taken from the location of the script, or from the environment variable LOSO_RELEASE_ROOT.
Level 2: from the texts. Obtain the four sources (section 4), run scripts/data_preparation/build_clean_sources.py and build_splits_and_cue_lists.py (they reproduce results/data_preparation/*), then the scripts of registered_runs/, leakage_audit/, random_word_control/ and baseline_exploratory/ as stated in the header of each script. Encoder scripts need a GPU (we used one Tesla T4). Re-running a seed reproduces a result closely, not bit for bit (ENVIRONMENT.txt, section 5).
Every script starts with a header saying what it does, what it reads and what it produces.

Check of this package: 21 scripts were re-run on the released files and their outputs compared with the released result files; every number was identical (list in TABLE_TO_FILE_MAP.txt: status REPRODUCED). The other scripts were checked to compile; those that need texts or per-run files were not re-run here.

----------------------------------------------------------------------
6. NOTES ON NUMBERS
----------------------------------------------------------------------
  - Tables 2 and 3, Table S19 and the model comparisons use 10,000 bootstrap resamples. Figure S9, the near-duplicate sensitivity of Table S1, Table S2, the seed-aware intervals (2,000) and the exploratory tables use the number of resamples stated in the table or the text; results with different resample counts are never mixed in one table.
  - Encoder results are majority votes of five seeds unless stated otherwise.
  - Registered runs (results/registered_runs) and the second-platform runs with stored scores (results/stored_scores) are separate sets; the paper never mixes them in one table, and each analysis file says which it uses.
  - The file prevalence_paired_difference_original_runs.csv is the file named in the caption of Table S19.

----------------------------------------------------------------------
7. LICENCE AND CITATION
----------------------------------------------------------------------
Scripts and result files: MIT licence (LICENSE). The licence does not cover the source texts, which are not in this package. See CITATION.cff to cite.
