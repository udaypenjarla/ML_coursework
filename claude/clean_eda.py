"""
clean_eda.py
Recovery + cleaning + exploratory BuGn figures for the MLNN diabetes workbook.

Run directly:
    python clean_eda.py
writes charts/fig1..fig4 and prints the recovery/missing/duplicate tallies.

Also imported by model_eval.py for load_and_clean() / apply_masking() /
FEATURE_COLS / FLAG_COLS / CHARTS_DIR / recovery_report().
"""
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
import openpyxl
import matplotlib.pyplot as plt
import seaborn as sns

# ---------------------------------------------------------------------------
# paths (relative to this file, so it doesn't matter where you invoke it from)
# ---------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "../data/MLNN_assignment_data_2026A.xlsx"
CHARTS_DIR = HERE / "charts"
CHARTS_DIR.mkdir(exist_ok=True)

RAW_COLS = ["Pregnancies", "Glucose", "BP", "Skin", "Insulin", "BMI", "DPF", "Age", "Outcome"]
FEATURE_COLS = ["Pregnancies", "Glucose", "BP", "Skin", "Insulin", "BMI", "DPF", "Age"]
FLAG_SOURCE_COLS = ["Pregnancies", "Glucose", "BP", "Skin", "Insulin", "BMI", "Age"]
FLAG_COLS = [f"{c}_missing" for c in FLAG_SOURCE_COLS]

BUGN = plt.get_cmap("BuGn")
sns.set_style("whitegrid")

# ---------------------------------------------------------------------------
# recovery parsing
# ---------------------------------------------------------------------------
_MISSING_TOK = {"?", "n/a", "none", "null", "missing", "na", "nan", ""}
_UNIT_RE = re.compile(r"(mg/dl|mmhg|kg/m2)", re.I)
_POS_TOK = {"1", "true", "yes", "pos", "positive"}
_NEG_TOK = {"0", "false", "no", "neg", "negative"}


def _parse_num(v):
    """Recover a feature cell: strips units/quotes, fixes comma-decimals and
    the word 'zero'; returns NaN for any recognised missing token or the -999
    sentinel."""
    if v is None:
        return np.nan
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip()
    low = s.lower()
    if low == "-999" or low in _MISSING_TOK:
        return np.nan
    s2 = s.strip('"').strip()
    if s2.lower() == "zero":
        return 0.0
    s2 = _UNIT_RE.sub("", s2).strip()
    s2 = s2.replace(",", ".")
    try:
        return float(s2)
    except ValueError:
        return np.nan


def _parse_outcome(v):
    """Collapse the ten Outcome spellings to 0/1; NaN if unrecognised."""
    s = str(v).strip().lower()
    if s in _POS_TOK:
        return 1
    if s in _NEG_TOK:
        return 0
    return np.nan


def load_raw() -> pd.DataFrame:
    wb = openpyxl.load_workbook(DATA_PATH, data_only=False)
    ws = wb["Data"]
    rows = list(ws.iter_rows(min_row=3, max_row=778, values_only=True))
    return pd.DataFrame(rows, columns=RAW_COLS)


def recovery_report(raw: pd.DataFrame) -> dict:
    """Tally format-recoveries and missing tokens on the RAW sheet, kept
    separate from any filling/imputation. Mirrors the one-off recovery check:
    722 recoveries (396 features + 326 labels), 157 missing incl. the -999
    Blood Pressure sentinel, 8 duplicate rows."""
    feature_recover, feature_missing, sentinel = {}, {}, {}
    for col in FEATURE_COLS:
        rec = miss = sent = 0
        for v in raw[col]:
            if not isinstance(v, str):
                continue
            s = v.strip()
            low = s.lower()
            if low == "-999":
                sent += 1
                miss += 1
            elif low in _MISSING_TOK:
                miss += 1
            elif not np.isnan(_parse_num(v)):
                rec += 1
        feature_recover[col] = rec
        feature_missing[col] = miss
        if sent:
            sentinel[col] = sent

    outcome_str_mask = raw["Outcome"].apply(lambda v: isinstance(v, str))
    outcome_spellings = (
        raw.loc[outcome_str_mask, "Outcome"].str.strip().str.lower().value_counts().to_dict()
    )
    outcome_recoveries_total = int(outcome_str_mask.sum())

    dupe_mask = raw.duplicated(keep="first")
    report = {
        "feature_recoveries": feature_recover,
        "feature_recoveries_total": sum(feature_recover.values()),
        "feature_missing": feature_missing,
        "feature_missing_total": sum(feature_missing.values()),
        "sentinel_hits": sentinel,
        "outcome_spellings": outcome_spellings,
        "outcome_distinct_spellings": len(outcome_spellings),
        "outcome_recoveries_total": outcome_recoveries_total,
        "duplicate_rows_dropped": int(dupe_mask.sum()),
        "grand_total_recoveries": sum(feature_recover.values()) + outcome_recoveries_total,
    }
    return report


def recover_and_clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Parse every column, drop the byte-identical duplicate rows. No
    masking/imputation here -- that happens in apply_masking()."""
    df = pd.DataFrame({c: raw[c].apply(_parse_num) for c in FEATURE_COLS})
    df["Outcome"] = raw["Outcome"].apply(_parse_outcome).astype(int)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    return df


def apply_masking(df: pd.DataFrame) -> pd.DataFrame:
    """In-pipeline masking: zeros in Glucose/BP/Skin/Insulin/BMI and ages
    outside 18-100 become NaN, each with a fixed missing-flag column built
    before imputation. Returns a new DataFrame; does not touch df in place."""
    out = df.copy()
    for c in ["Glucose", "BP", "Skin", "Insulin", "BMI"]:
        out.loc[out[c] == 0, c] = np.nan
    out.loc[(out["Age"] < 18) | (out["Age"] > 100), "Age"] = np.nan
    for c in FLAG_SOURCE_COLS:
        out[f"{c}_missing"] = out[c].isna().astype(int)
    return out


from sklearn.base import BaseEstimator, TransformerMixin

class MaskAndFlag(BaseEstimator, TransformerMixin):
    """sklearn-pipeline-safe version of apply_masking.

    Stateless (fit needs no statistics from the training fold), so it is
    safe to run independently inside every outer split, every GridSearchCV
    fold, and every inner train/val curve fit -- there is nothing here that
    could leak information from validation/test rows into training rows.
    Put this as the first pipeline step and feed it raw (recovered, deduped,
    un-masked) FEATURE_COLS; it outputs FEATURE_COLS + FLAG_COLS."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        df = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=FEATURE_COLS)
        return apply_masking(df)

    def get_feature_names_out(self, input_features=None):
        return np.array(FEATURE_COLS + FLAG_COLS)


# ---------------------------------------------------------------------------
# EDA figures (BuGn, 300 dpi)
# ---------------------------------------------------------------------------
def fig_class_proportions(df: pd.DataFrame, path: Path = None):
    path = path or CHARTS_DIR / "fig1_class_proportions.png"
    counts = df["Outcome"].value_counts().sort_index()
    props = counts / counts.sum()
    labels = ["Negative", "Positive"]
    baseline = props.max()

    fig, ax = plt.subplots(figsize=(7, 3.6))
    colors = [BUGN(0.45), BUGN(0.85)]
    bars = ax.barh(labels, props.values, color=colors, edgecolor="white", height=0.6)
    ax.axvline(baseline, color=BUGN(0.99), linestyle="--", linewidth=1.6, zorder=3)
    ax.annotate(f"majority-class baseline = {baseline:.1%}",
                xy=(baseline, 1.0), xytext=(baseline, 1.28),
                ha="center", va="bottom", fontsize=9.5, color="dimgray",
                arrowprops=dict(arrowstyle="-", color=BUGN(0.99), lw=1.2))
    for bar, p, n in zip(bars, props.values, counts.values):
        ax.text(p + 0.012, bar.get_y() + bar.get_height() / 2, f"{p:.1%}  (n={n})",
                va="center", fontsize=10)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.5, 1.6)
    ax.set_xlabel("Share of rows")
    ax.set_title("Outcome class proportions vs. majority-class baseline", pad=14)
    ax.set_xticks(np.arange(0, 1.01, 0.1))
    ax.set_xticklabels([f"{t:.0%}" for t in np.arange(0, 1.01, 0.1)])
    sns.despine(left=True, bottom=False)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_outcome_violins(df_masked: pd.DataFrame, path: Path = None):
    path = path or CHARTS_DIR / "fig2_outcome_violins.png"
    palette = {0: BUGN(0.4), 1: BUGN(0.85)}
    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for ax, col in zip(axes.flat, FEATURE_COLS):
        sub = df_masked[[col, "Outcome"]].dropna()
        sns.violinplot(data=sub, x="Outcome", y=col, hue="Outcome", palette=palette,
                        inner=None, cut=0, legend=False, ax=ax)
        sns.stripplot(data=sub, x="Outcome", y=col, color="black", size=1.8,
                      alpha=0.35, jitter=0.25, ax=ax)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["Neg", "Pos"])
        ax.set_xlabel("")
        ax.set_title(col)
    fig.suptitle("Feature distributions by Outcome (violin + strip)", y=1.02, fontsize=14)
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def fig_kendall_lower_triangle(df_masked: pd.DataFrame, path: Path = None):
    path = path or CHARTS_DIR / "fig3_kendall_lower_triangle.png"
    corr_cols = FEATURE_COLS + ["Outcome"]
    kendall = df_masked[corr_cols].corr(method="kendall")
    mask = np.triu(np.ones_like(kendall, dtype=bool), k=1)
    fig, ax = plt.subplots(figsize=(8, 7))
    sns.heatmap(kendall, mask=mask, cmap="BuGn", vmin=-1, vmax=1, annot=True, fmt=".2f",
                square=True, linewidths=0.5, cbar_kws={"label": "Kendall's tau"}, ax=ax)
    ax.set_title("Kendall rank correlation (lower triangle)")
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def fig_positive_rate_grouped(df_masked: pd.DataFrame, path: Path = None):
    path = path or CHARTS_DIR / "fig4_positive_rate_grouped.png"
    age_decile = pd.qcut(df_masked["Age"], 10, duplicates="drop")
    age_labels = [f"{int(iv.left)}-{int(iv.right)}" for iv in age_decile.cat.categories]

    bmi_bins = [0, 18.5, 25, 30, 35, 40, np.inf]
    bmi_labels_raw = ["Underweight", "Normal", "Overweight", "Obese I", "Obese II", "Obese III"]
    bmi_band = pd.cut(df_masked["BMI"], bins=bmi_bins, labels=bmi_labels_raw)
    bands = [b for b in bmi_labels_raw if b in bmi_band.cat.categories]

    tmp = pd.DataFrame({"age_decile": age_decile, "bmi_band": bmi_band, "Outcome": df_masked["Outcome"]})
    rate_table = tmp.groupby(["age_decile", "bmi_band"], observed=False)["Outcome"].mean().unstack("bmi_band")
    count_table = tmp.groupby(["age_decile", "bmi_band"], observed=False)["Outcome"].size().unstack("bmi_band")
    rate_table = rate_table.reindex(columns=bands)
    count_table = count_table.reindex(columns=bands)

    n_decile = len(age_labels)
    n_band = len(bands)
    width = 0.8 / n_band
    band_colors = [BUGN(0.3 + 0.6 * j / max(n_band - 1, 1)) for j in range(n_band)]

    fig, ax = plt.subplots(figsize=(15, 6))
    x = np.arange(n_decile)
    for j, band in enumerate(bands):
        offset = (j - (n_band - 1) / 2) * width
        rates = rate_table[band].values
        counts = count_table[band].values
        heights = np.nan_to_num(rates, nan=0.0)
        bars = ax.bar(x + offset, heights, width=width * 0.92, color=band_colors[j],
                      edgecolor="white", label=band)
        for xi, r, n, bar in zip(x + offset, rates, counts, bars):
            if np.isnan(r) or n == 0:
                continue
            label = f"{r:.0%}" if n >= 3 else f"{r:.0%}*"
            ax.text(xi, bar.get_height() + 0.012, label, ha="center", va="bottom",
                    fontsize=6.5, rotation=90)

    ax.set_xticks(x)
    ax.set_xticklabels(age_labels, rotation=35, ha="right")
    ax.set_xlabel("Age decile")
    ax.set_ylabel("Positive rate")
    ax.set_ylim(0, 1.15)
    ax.set_title("Diabetes positive rate by age decile, grouped by BMI band\n"
                  "(* = fewer than 3 rows in that decile x band cell)")
    ax.legend(title="BMI band", ncol=n_band, loc="upper left", fontsize=8, title_fontsize=9)
    sns.despine(ax=ax)
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def run_eda() -> dict:
    raw = load_raw()
    report = recovery_report(raw)
    df = recover_and_clean(raw)
    df_masked = apply_masking(df)

    fig_class_proportions(df)
    fig_outcome_violins(df_masked)
    fig_kendall_lower_triangle(df_masked)
    fig_positive_rate_grouped(df_masked)

    report["rows_after_dedup"] = len(df)
    report["negative_rows"] = int((df["Outcome"] == 0).sum())
    report["positive_rows"] = int((df["Outcome"] == 1).sum())
    return report


if __name__ == "__main__":
    rep = run_eda()
    print(json.dumps(rep, indent=2))