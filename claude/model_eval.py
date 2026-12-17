"""
model_eval.py
Modelling pipeline for the MLNN diabetes workbook: RF/XGB, two stratified
outer splits, 8-fold grid search, full metrics, confusion matrices, a
missed-vs-false-alarm feature comparison, and fixed inner train/val
convergence curves by tree count / boosting round.

Run directly:
    python model_eval.py
writes charts/*.png and results_summary.json (repeatable: every RNG in this
file is seeded from SEED).
"""
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import HuberRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import (balanced_accuracy_score, average_precision_score, f1_score,
                              recall_score, precision_score, fbeta_score, roc_auc_score,
                              matthews_corrcoef, accuracy_score, confusion_matrix)
from xgboost import XGBClassifier

from clean_eda import (run_eda, load_raw, recover_and_clean, apply_masking, MaskAndFlag,
                        FEATURE_COLS, CHARTS_DIR, HERE, BUGN)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

SEED = 401
RESULTS_PATH = HERE / "results_summary.json"

METRIC_ORDER = ["balanced_accuracy", "pr_auc", "f1", "recall", "precision", "f2", "roc_auc", "mcc", "accuracy"]

RF_GRID = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [None, 10],
    "clf__min_samples_leaf": [1, 2],
}
XGB_GRID = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [3, 6],
    "clf__learning_rate": [0.05, 0.1],
}
RF_TREE_CHECKPOINTS = [10, 25, 50, 75, 100, 150, 200, 300, 400]
XGB_ROUND_CHECKPOINTS = [10, 25, 50, 75, 100, 150, 200, 300, 400]


# ---------------------------------------------------------------------------
# pipeline / metrics helpers
# ---------------------------------------------------------------------------
def make_pipeline(clf) -> Pipeline:
    return Pipeline([
        ("mask_flag", MaskAndFlag()),
        ("impute", IterativeImputer(estimator=HuberRegressor(max_iter=300), random_state=SEED)),
        ("scale", MinMaxScaler()),
        ("clf", clf),
    ])


def compute_metrics(y_true, y_pred, y_proba) -> dict:
    return {
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "pr_auc": average_precision_score(y_true, y_proba),
        "f1": f1_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "f2": fbeta_score(y_true, y_pred, beta=2),
        "roc_auc": roc_auc_score(y_true, y_proba),
        "mcc": matthews_corrcoef(y_true, y_pred),
        "accuracy": accuracy_score(y_true, y_pred),
    }


def model_specs():
    # fresh estimator instances per call, so repeated splits never share state
    return {
        "RF": (RandomForestClassifier(random_state=SEED, n_jobs=1), RF_GRID),
        "XGB": (XGBClassifier(random_state=SEED, n_jobs=1, nthread=1, eval_metric="logloss"), XGB_GRID),
    }


# ---------------------------------------------------------------------------
# confusion matrices (one grid figure: splits x models, tuned model)
# ---------------------------------------------------------------------------
def fig_confusion_matrices(cm_entries: list, path: Path = None):
    path = path or CHARTS_DIR / "fig5_confusion_matrices.png"
    splits = list(dict.fromkeys(e["split"] for e in cm_entries))
    models = list(dict.fromkeys(e["model"] for e in cm_entries))
    fig, axes = plt.subplots(len(splits), len(models), figsize=(5 * len(models), 4.5 * len(splits)))
    axes = np.atleast_2d(axes)
    for i, split in enumerate(splits):
        for j, model in enumerate(models):
            entry = next(e for e in cm_entries if e["split"] == split and e["model"] == model)
            cm = np.array(entry["cm"])
            ax = axes[i, j]
            sns.heatmap(cm, annot=True, fmt="d", cmap="BuGn", cbar=False, square=True,
                        xticklabels=["Pred Neg", "Pred Pos"], yticklabels=["True Neg", "True Pos"], ax=ax)
            ax.set_title(f"{model} -- split {split} (tuned)")
    fig.suptitle("Confusion matrices (tuned models, outer test)", fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# missed (false negative) vs false-alarm (false positive) feature profile
# ---------------------------------------------------------------------------
def fig_missed_vs_false_alarms(X_test: pd.DataFrame, y_test: pd.Series, y_pred: np.ndarray,
                                split_name: str, model_name: str, path: Path = None):
    """X_test is the raw (un-masked) outer-test slice that was actually fed
    to the pipeline. For this diagnostic only, the physiologically
    impossible zeros are masked to NaN before z-scoring -- otherwise they'd
    read as real low values and skew the comparison. This never touches
    what the model was trained/scored on; it's purely for the chart."""
    path = path or CHARTS_DIR / f"fig6_missed_vs_false_alarms_{split_name.replace('/', '-')}_{model_name}.png"
    y_test = np.asarray(y_test)
    fn_mask = (y_test == 1) & (y_pred == 0)
    fp_mask = (y_test == 0) & (y_pred == 1)

    cols = FEATURE_COLS
    X_test_masked = apply_masking(X_test[FEATURE_COLS])[cols]
    z = (X_test_masked - X_test_masked.mean()) / X_test_masked.std(ddof=0)
    fn_mean = z[fn_mask].mean()
    fp_mean = z[fp_mask].mean()

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(cols))
    width = 0.38
    ax.bar(x - width / 2, fn_mean.values, width, label=f"Missed diabetics (FN, n={fn_mask.sum()})",
           color=BUGN(0.85), edgecolor="white")
    ax.bar(x + width / 2, fp_mean.values, width, label=f"False alarms (FP, n={fp_mask.sum()})",
           color=BUGN(0.45), edgecolor="white")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(cols, rotation=30, ha="right")
    ax.set_ylabel("Mean z-score vs. outer-test population")
    ax.set_title(f"What missed diabetics share vs. false alarms -- {model_name}, split {split_name}")
    ax.legend()
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)
    return {"fn_n": int(fn_mask.sum()), "fp_n": int(fp_mask.sum()),
            "fn_feature_zmeans": fn_mean.to_dict(), "fp_feature_zmeans": fp_mean.to_dict()}


# ---------------------------------------------------------------------------
# fixed inner train/val convergence curves
# ---------------------------------------------------------------------------
def rf_tree_curve(X_inner_tr, y_inner_tr, X_inner_val, y_inner_val):
    pre = Pipeline([("mask_flag", MaskAndFlag()),
                    ("impute", IterativeImputer(estimator=HuberRegressor(max_iter=300), random_state=SEED)),
                    ("scale", MinMaxScaler())])
    Xtr_t = pre.fit_transform(X_inner_tr)
    Xval_t = pre.transform(X_inner_val)

    rf = RandomForestClassifier(random_state=SEED, n_jobs=1, warm_start=True, n_estimators=0)
    rows = []
    for n in RF_TREE_CHECKPOINTS:
        rf.set_params(n_estimators=n)
        rf.fit(Xtr_t, y_inner_tr)
        for name, X_, y_ in [("train", Xtr_t, y_inner_tr), ("val", Xval_t, y_inner_val)]:
            pred = rf.predict(X_)
            proba = rf.predict_proba(X_)[:, 1]
            rows.append({"n_trees": n, "set": name,
                         "balanced_accuracy": balanced_accuracy_score(y_, pred),
                         "pr_auc": average_precision_score(y_, proba)})
    return pd.DataFrame(rows)


def xgb_round_curve(X_inner_tr, y_inner_tr, X_inner_val, y_inner_val):
    pre = Pipeline([("mask_flag", MaskAndFlag()),
                    ("impute", IterativeImputer(estimator=HuberRegressor(max_iter=300), random_state=SEED)),
                    ("scale", MinMaxScaler())])
    Xtr_t = pre.fit_transform(X_inner_tr)
    Xval_t = pre.transform(X_inner_val)

    max_n = max(XGB_ROUND_CHECKPOINTS)
    xgb = XGBClassifier(random_state=SEED, n_jobs=1, nthread=1, eval_metric="logloss", n_estimators=max_n)
    xgb.fit(Xtr_t, y_inner_tr)

    rows = []
    for n in XGB_ROUND_CHECKPOINTS:
        for name, X_, y_ in [("train", Xtr_t, y_inner_tr), ("val", Xval_t, y_inner_val)]:
            proba = xgb.predict_proba(X_, iteration_range=(0, n))[:, 1]
            pred = (proba >= 0.5).astype(int)
            rows.append({"n_rounds": n, "set": name,
                         "balanced_accuracy": balanced_accuracy_score(y_, pred),
                         "pr_auc": average_precision_score(y_, proba)})
    return pd.DataFrame(rows)


def fig_curve(curve_df: pd.DataFrame, x_col: str, title: str, path: Path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    colors = {"train": BUGN(0.5), "val": BUGN(0.95)}
    for metric, ax in zip(["balanced_accuracy", "pr_auc"], axes):
        for set_name, sub in curve_df.groupby("set"):
            ax.plot(sub[x_col], sub[metric], marker="o", ms=4, label=set_name, color=colors[set_name])
        ax.set_xlabel(x_col)
        ax.set_ylabel(metric)
        ax.set_title(metric)
        ax.legend()
        sns.despine(ax=ax)
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main():
    eda_report = run_eda()  # also (re)writes fig1-4 so charts/ stays in sync

    raw = load_raw()
    df = recover_and_clean(raw)
    # NOTE: no apply_masking() here -- masking + missing flags now live
    # inside make_pipeline()/rf_tree_curve()/xgb_round_curve() as the
    # MaskAndFlag step, so every split/fold gets raw (recovered, deduped,
    # un-masked) columns and does its own masking independently.

    X = df[FEATURE_COLS]
    y = df["Outcome"]

    outer_splits = {
        "83/17": train_test_split(X, y, test_size=0.17, random_state=SEED, stratify=y),
        "69/31": train_test_split(X, y, test_size=0.31, random_state=SEED, stratify=y),
    }

    metrics_rows = []
    cm_entries = []
    missed_vs_alarms = {}
    best_params_log = {}

    for split_name, (X_tr, X_te, y_tr, y_te) in outer_splits.items():
        for model_name, (clf, grid) in model_specs().items():
            pipe = make_pipeline(clf)

            # -- defaults baseline --
            pipe.fit(X_tr, y_tr)
            pred = pipe.predict(X_te)
            proba = pipe.predict_proba(X_te)[:, 1]
            row = {"split": split_name, "model": model_name, "stage": "default"}
            row.update(compute_metrics(y_te, pred, proba))
            metrics_rows.append(row)

            # -- stratified 8-fold grid search, refit on balanced accuracy --
            cv = StratifiedKFold(n_splits=8, shuffle=True, random_state=SEED)
            gs = GridSearchCV(pipe, grid,
                               scoring={"balanced_accuracy": "balanced_accuracy", "pr_auc": "average_precision"},
                               refit="balanced_accuracy", cv=cv, n_jobs=1)
            gs.fit(X_tr, y_tr)
            best = gs.best_estimator_
            pred = best.predict(X_te)
            proba = best.predict_proba(X_te)[:, 1]
            row = {"split": split_name, "model": model_name, "stage": "tuned"}
            row.update(compute_metrics(y_te, pred, proba))
            metrics_rows.append(row)
            best_params_log[f"{split_name}_{model_name}"] = gs.best_params_

            cm = confusion_matrix(y_te, pred)
            cm_entries.append({"split": split_name, "model": model_name, "cm": cm.tolist()})

            missed_vs_alarms[f"{split_name}_{model_name}"] = fig_missed_vs_false_alarms(
                X_te, y_te, pred, split_name, model_name)

            print(f"done: outer {split_name} / {model_name}")

        # -- fixed inner train/val split carved out of this outer train only --
        X_inner_tr, X_inner_val, y_inner_tr, y_inner_val = train_test_split(
            X_tr, y_tr, test_size=0.20, random_state=SEED, stratify=y_tr)

        rf_curve_df = rf_tree_curve(X_inner_tr, y_inner_tr, X_inner_val, y_inner_val)
        tag = split_name.replace("/", "-")
        fig_curve(rf_curve_df, "n_trees", f"RF convergence by tree count -- outer split {split_name}",
                  CHARTS_DIR / f"fig7_rf_tree_curve_{tag}.png")

        xgb_curve_df = xgb_round_curve(X_inner_tr, y_inner_tr, X_inner_val, y_inner_val)
        fig_curve(xgb_curve_df, "n_rounds", f"XGB convergence by boosting round -- outer split {split_name}",
                  CHARTS_DIR / f"fig8_xgb_round_curve_{tag}.png")
        print(f"done: inner curves for {split_name}")

    fig_confusion_matrices(cm_entries)

    metrics_df = pd.DataFrame(metrics_rows)[["split", "model", "stage"] + METRIC_ORDER]
    print(metrics_df.to_string(index=False, float_format=lambda v: f"{v:.3f}"))

    summary = {
        "seed": SEED,
        "recovery_report": eda_report,
        "outer_splits": {k: {"train_n": len(v[0]), "test_n": len(v[1])} for k, v in outer_splits.items()},
        "metrics": metrics_df.to_dict(orient="records"),
        "confusion_matrices": cm_entries,
        "best_params": best_params_log,
        "missed_vs_false_alarms": missed_vs_alarms,
    }
    with open(RESULTS_PATH, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"saved {RESULTS_PATH}")


if __name__ == "__main__":
    main()