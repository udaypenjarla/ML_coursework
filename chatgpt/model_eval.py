import json
import os
from itertools import combinations
from tempfile import TemporaryDirectory

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

from clean_eda import COLORS, DATA, FEATURES, HERE, SEED, load_data, save
import matplotlib.pyplot as plt
import numpy as np
from sklearn import metrics as m
from sklearn.ensemble import RandomForestClassifier
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import HuberRegressor
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, MinMaxScaler
from xgboost import XGBClassifier

COUNTS = [25, 50, 100, 200, 400]
SCORING = ["balanced_accuracy", "average_precision"]
GRIDS = {
    "RF": {"model__max_depth": [None, 6, 12], "model__min_samples_leaf": [1, 3, 6]},
    "XGB": {"model__max_depth": [2, 4, 6], "model__learning_rate": [.03, .1, .3]},
}


def mask_flags(frame):
    x = frame[FEATURES].copy()
    cols = ["Glucose", "Blood pressure", "Skin thickness", "Insulin", "BMI"]
    x[cols] = x[cols].mask(x[cols].eq(0))
    x["Age"] = x.Age.where(x.Age.between(18, 100))
    return np.column_stack((x, x.isna().astype(float)))


def pipeline(kind, cache):
    if kind == "RF":
        clf = RandomForestClassifier(random_state=SEED, n_jobs=1)
    else:
        clf = XGBClassifier(random_state=SEED, n_jobs=1, nthread=1, eval_metric="logloss")
    return Pipeline([
        ("mask", FunctionTransformer(mask_flags)),
        ("fill", IterativeImputer(estimator=HuberRegressor(max_iter=2000),
                                  skip_complete=True, random_state=SEED)),
        ("scale", MinMaxScaler()), ("model", clf)
    ], memory=cache)


def metrics(y, pred, prob):
    tn, fp, fn, tp = map(int, m.confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, accuracy=m.accuracy_score(y, pred),
                balanced_accuracy=m.balanced_accuracy_score(y, pred),
                average_precision=m.average_precision_score(y, prob),
                precision=m.precision_score(y, pred, zero_division=0),
                recall=tp/(tp+fn), specificity=tn/(tn+fp),
                negative_predictive_value=tn/(tn+fn) if tn+fn else None,
                f1=m.f1_score(y, pred), roc_auc=m.roc_auc_score(y, prob),
                mcc=m.matthews_corrcoef(y, pred), cohen_kappa=m.cohen_kappa_score(y, pred),
                brier=m.brier_score_loss(y, prob), log_loss=m.log_loss(y, prob))


def count_curve(kind, X, y, a, b, cache):
    points = []
    for n in COUNTS:
        pipe = pipeline(kind, cache).set_params(model__n_estimators=n)
        pipe.fit(X.loc[a], y.loc[a])
        row = {"count": n}
        for part, idx in [("train", a), ("validation", b)]:
            pred = pipe.predict(X.loc[idx])
            prob = pipe.predict_proba(X.loc[idx])[:, 1]
            row[part] = {k: v for k, v in metrics(y.loc[idx], pred, prob).items() if k in SCORING}
        points.append(row)
    return points


def plot_curves(splits, kind):
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, layout="constrained")
    unit = "RF trees" if kind == "RF" else "XGB boosting rounds"
    for row, (split, result) in enumerate(splits.items()):
        points = result["inner"]["curves"][kind]
        for ax, metric in zip(axes[row], SCORING):
            for part, shade, style in [("train", .55, "--"), ("validation", .9, "-")]:
                ax.plot(COUNTS, [p[part][metric] for p in points], ls=style, marker="o",
                        color=COLORS(shade), label=part)
            ax.set(title=f"{split} · {metric.replace('_', ' ')}", xlabel=unit, ylim=(0, 1.03),
                   xticks=COUNTS)
            ax.legend()
    save(fig, f"{kind.lower()}_count_curves")


def run_split(X, y, test_size, cache):
    tr, te = train_test_split(X.index, test_size=test_size, stratify=y, random_state=SEED)
    a, b = train_test_split(tr, test_size=.2, stratify=y.loc[tr], random_state=SEED)
    assert set(a).isdisjoint(b) and set(a) | set(b) == set(tr) and set(tr).isdisjoint(te)
    cv = list(StratifiedKFold(8, shuffle=True, random_state=SEED).split(X.loc[tr], y.loc[tr]))
    result = {"train_rows": tr.tolist(), "test_rows": te.tolist(),
              "cv_validation_rows": [tr[v].tolist() for _, v in cv],
              "inner": {"train_rows": a.tolist(), "validation_rows": b.tolist(), "curves": {}},
              "holdout": {}, "grid": {}, "error_comparisons": {}}
    errors = {}
    for kind in GRIDS:
        result["inner"]["curves"][kind] = count_curve(kind, X, y, a, b, cache)
        default = pipeline(kind, cache).fit(X.loc[tr], y.loc[tr])
        search = GridSearchCV(pipeline(kind, cache), GRIDS[kind], cv=cv, scoring=SCORING,
                              refit="balanced_accuracy", n_jobs=1, error_score="raise")
        search.fit(X.loc[tr], y.loc[tr])
        cvt = search.cv_results_
        candidates = []
        for i, params in enumerate(cvt["params"]):
            item = {"params": params}
            for metric in SCORING:
                item[metric] = {"mean": cvt[f"mean_test_{metric}"][i],
                                "folds": [cvt[f"split{j}_test_{metric}"][i] for j in range(8)]}
            candidates.append(item)
        result["grid"][kind] = {"best_params": search.best_params_, "candidates": candidates}
        for label, model in [("default", default), ("tuned", search.best_estimator_)]:
            name = f"{kind}_{label}"
            actual = y.loc[te].to_numpy()
            pred = model.predict(X.loc[te])
            prob = model.predict_proba(X.loc[te])[:, 1]
            fp = te[(actual == 0) & (pred == 1)].tolist()
            fn = te[(actual == 1) & (pred == 0)].tolist()
            errors[name] = set(fp + fn)
            result["holdout"][name] = {"metrics": metrics(actual, pred, prob),
                                      "false_positive_rows": fp, "false_negative_rows": fn}
    for first, second in combinations(errors, 2):
        u, v = errors[first], errors[second]
        result["error_comparisons"][f"{first} vs {second}"] = {
            "both_wrong": sorted(u & v), "first_only_wrong": sorted(u - v),
            "second_only_wrong": sorted(v - u), "both_correct_count": len(te) - len(u | v)}
    return result


def main():
    frame = load_data()
    splits = {}
    with TemporaryDirectory() as cache:
        for label, size in [("83/17", .17), ("69/31", .31)]:
            splits[label] = run_split(frame[FEATURES], frame.Outcome, size, cache)
    for kind in GRIDS:
        plot_curves(splits, kind)
    summary = {"seed": SEED, "source": DATA.as_posix(), "rows": len(frame),
               "selection_metric": "balanced_accuracy", "splits": splits}
    (HERE / "results_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()