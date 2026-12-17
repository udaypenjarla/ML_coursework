# MLNN diabetes workbook pipeline

## Layout

project/
├── data/
│   └── MLNN_assignment_data_2026A.xlsx
├── scripts/
│   ├── clean_eda.py
│   ├── model_eval.py
│   ├── charts/                 (written by the scripts)
│   └── results_summary.json    (written by model_eval.py)
├── requirements.txt
└── README.md

Both scripts resolve `../data/MLNN_assignment_data_2026A.xlsx` relative to
their own file location, so run them from inside `scripts/` (or anywhere —
the path isn't tied to your current working directory).

## Setup

pip install -r requirements.txt

## Running

cd scripts
python clean_eda.py      # recovery check + 4 EDA charts only
python model_eval.py      # full pipeline: re-runs clean_eda's EDA, then models

`model_eval.py` imports `clean_eda.py`, so you only need to run `model_eval.py`
for the complete set of outputs; `clean_eda.py` on its own is useful if you
just want the recovery tallies and EDA charts without the ~15-20 minute model
run.

## What clean_eda.py does

- Parses the Data sheet, recovering 396 format-mangled feature values (unit
  suffixes, quoted numbers, comma-decimals, the word "zero") and 326 Outcome
  cells across ten spellings (0/1, true/false, yes/no, pos/positive,
  neg/negative) — 722 recoveries total.
- Separately tallies 157 missing tokens (?, N/A, None, null, missing, and
  the -999 Blood Pressure sentinel) — kept apart from the recovery count and
  from any filling, as requested.
- Drops the 8 byte-identical duplicate rows (776 → 768).
- apply_masking() — the in-pipeline masking step — turns physiologically
  impossible zeros (Glucose/BP/Skin/Insulin/BMI) and ages outside 18-100
  into NaN, and builds one missing-flag column per affected feature
  (Pregnancies, Glucose, BP, Skin, Insulin, BMI, Age) before imputation.
- Writes 4 BuGn, 300 dpi charts to charts/: class proportions with a
  majority-class baseline, per-feature violin+strip by Outcome, a masked
  lower-triangle Kendall correlation heatmap, and positive rate by age
  decile / BMI band.

## What model_eval.py does

- Two independent stratified outer splits, 83/17 and 69/31, random_state=401.
- Pipeline (fit on train only, per split/fold — no leakage): masking +
  missing flags (from clean_eda) → IterativeImputer(estimator=
  HuberRegressor()) → MinMaxScaler → classifier.
- RandomForest and XGBoost: fit with library defaults first, then tuned via
  GridSearchCV over StratifiedKFold(n_splits=8), scored on balanced accuracy
  and PR-AUC (refit on balanced accuracy). n_jobs=1 throughout; XGBoost
  additionally pinned to nthread=1, random_state=401, eval_metric="logloss".
- Full metrics per split/model/stage (default vs. tuned), led by balanced
  accuracy and PR-AUC, then F1, recall, precision, F2, ROC AUC, MCC, accuracy.
- Confusion matrices for every tuned model on its outer test set
  (charts/fig5_confusion_matrices.png).
- A missed-vs-false-alarm comparison: for each tuned model's outer-test
  false negatives (missed diabetics) and false positives (false alarms),
  the mean z-scored feature profile of each group, as a grouped bar chart
  per split/model (charts/fig6_missed_vs_false_alarms_*.png).
- Convergence curves by RF tree count and XGB boosting round count,
  computed on a fixed inner train/validation split carved out of each
  outer train set only (test_size=0.20, same seed) — the outer test set is
  never touched by these curves (charts/fig7_rf_tree_curve_*.png,
  charts/fig8_xgb_round_curve_*.png).
- Everything — recovery tallies, split sizes, full metrics, confusion
  matrices, best grid-search params, missed-vs-false-alarm feature means —
  is written to results_summary.json.

## Repeatability

Every source of randomness (outer splits, inner split, IterativeImputer,
RandomForestClassifier, XGBClassifier, StratifiedKFold) is seeded from the
single SEED = 401 constant, and both estimators are pinned to
single-threaded execution (n_jobs=1, XGBoost nthread=1), so re-running
model_eval.py against the same workbook reproduces the same
results_summary.json and charts byte-for-byte (aside from PNG metadata).

## Assumptions worth checking

- Duplicates are dropped as plain rows, not kept as a group. The 8
  byte-identical rows in the raw sheet are removed before either outer
  split, and the splits are row-stratified (not group-stratified). If you
  want the duplicate pairs kept together as groups instead, the split step
  needs a group-aware splitter.
- Grid sizes. Neither grid was specified, so both were kept small (2×2×2 = 8
  candidates each) to keep the 8-fold search tractable on modest hardware.
  Widen RF_GRID / XGB_GRID at the top of model_eval.py for a more thorough
  search — runtime scales roughly linearly with the number of candidates.
- Missing-flag set. Built for the 7 columns that ever go missing
  (Pregnancies, Glucose, BP, Skin, Insulin, BMI, Age); DPF has no
  missingness in this sheet, so it gets no flag.
- No extra Excel output — only charts/*.png and results_summary.json are
  written, as requested.