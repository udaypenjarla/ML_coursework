# MLNN outcome analysis

Place the original workbook at `../data/MLNN_assignment_data_2026A.xlsx` relative to the scripts. Keep both Python files together. From their directory, run the following commands in a Python 3.12 Linux environment.

    python -m pip install -r requirements.txt
    python clean_eda.py
    python model_eval.py

## Outputs

The scripts write seven 300-dpi BuGn PNGs under `charts/` and one `results_summary.json` beside the scripts. They only read the workbook. The JSON contains holdout metrics, error comparisons, grid candidates and fold scores, count-curve points, and split membership. All row IDs are original Excel row numbers.

## Cleaning and EDA

Row 1 is blank and row 2 contains headers. Parse units, quoted numbers, comma decimals and written zero. Normalize the ten text outcome spellings to 0/1. The script checks 396 repaired readings, 326 text labels and 157 missing cells, including BP -999, before removing eight duplicate records. The resulting 768 rows contain 156 missing cells.

EDA uses the cleaned recorded values. The class chart marks the positive proportion and reports majority-class accuracy. The violins include jittered observations. The lower-triangle heatmap uses pairwise Kendall tau-b. Age deciles keep tied ages together and include the recorded extremes of -25 and 500. BMI zeros have a separate band. Age and BMI rate charts show group sizes and the overall positive-rate baseline.

## Model evaluation

Seed 401 drives both stratified outer splits (637/131 and 529/239), the shuffled eight-fold stratified searches, the inner splits and the classifiers. Pipeline preprocessing masks ages outside the inclusive interval 18–100 and zeros in glucose, blood pressure, skin thickness, insulin and BMI. Pregnancy zeros are retained. Eight binary flags mark missingness after masking. IterativeImputer uses HuberRegressor, followed by MinMaxScaler. The imputer uses its default ten-round limit. Some fits reach this limit before convergence. A temporary cache reuses preprocessing only for identical training inputs and settings.

Each default model uses package defaults apart from the specified seed, single-thread settings and XGB log-loss evaluation metric. RF searches depth {unlimited, 6, 12} and minimum leaf size {1, 3, 6}. XGB searches depth {2, 4, 6} and learning rate {0.03, 0.1, 0.3}. Each grid scores balanced accuracy and average precision and refits the best mean balanced-accuracy candidate on the full outer training set.

Positive class is 1. Confusion counts and threshold metrics use predict. Ranking and probability metrics use positive-class probabilities. Each holdout entry lists false-positive and false-negative rows. Each pairwise comparison reports errors shared by both models, errors unique to each and the number both classified correctly. Compare models within the same split.

## Tree-count and boosting-round curves

For each outer split, make one stratified 80/20 split of its training rows. Reuse that inner split for both algorithms and every count (25, 50, 100, 200, 400). Each curve uses default classifier settings except for count and the common execution settings. Fit preprocessing and the classifier on inner training rows and score both inner partitions. Outer test rows never enter the curves. The curves are diagnostics and do not select the holdout models.

## Reproducibility

Run with the pinned packages on the same platform. The JSON uses relative source paths, sorted keys and deterministic row ordering. It omits timings, timestamps and cache locations. Running again replaces the JSON and charts.