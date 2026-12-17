from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from openpyxl import load_workbook

HERE = Path(__file__).parent
DATA = Path("../data/MLNN_assignment_data_2026A.xlsx")
CHARTS = HERE / "charts"
SEED = 401
FEATURES = ["Pregnancies", "Glucose", "Blood pressure", "Skin thickness",
            "Insulin", "BMI", "Pedigree function", "Age"]
LABELS = dict.fromkeys(["0", "false", "negative", "neg", "no"], 0)
LABELS.update(dict.fromkeys(["1", "true", "positive", "pos", "yes"], 1))
COLORS = plt.get_cmap("BuGn")


def parse(i, v):
    if i == 2 and v == -999:
        return np.nan
    if not isinstance(v, str):
        return v
    s = v.strip().lower()
    if i == 8:
        return LABELS[s]
    if s in {"?", "n/a", "none", "missing", "null"} or (i == 2 and s == "-999"):
        return np.nan
    if s == "zero":
        return 0
    s = re.sub(r"\s*(mg/dl|mmhg|kg/m2)$", "", s.strip('"'))
    return float(s.replace(",", "."))


def load_data():
    book = load_workbook(HERE / DATA, read_only=True, data_only=True)
    try:
        blank, header, *rows = book["Data"].values
    finally:
        book.close()
    assert all(x is None for x in blank) and len(header) == 9
    frame = pd.DataFrame([[parse(i, v) for i, v in enumerate(r)] for r in rows],
                         columns=FEATURES + ["Outcome"], index=range(3, 3 + len(rows)))
    texts = [r[-1] for r in rows if isinstance(r[-1], str)]
    fixes = sum(isinstance(v, str) and pd.notna(parse(i, v))
                for r in rows for i, v in enumerate(r[:-1]))
    assert (fixes, len(texts), len(set(texts)), frame.isna().sum().sum()) == (396, 326, 10, 157)
    assert len(rows) - len(set(rows)) == 8
    frame = frame.drop_duplicates()
    assert len(frame) == 768 and frame.isna().sum().sum() == 156
    assert set(frame.Outcome) == {0, 1}
    return frame


def save(fig, name):
    CHARTS.mkdir(exist_ok=True)
    fig.savefig(CHARTS / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def positive_rate_plot(d):
    age = pd.qcut(d.Age, 10, duplicates="drop")
    limits = d.groupby(age, observed=True).Age.agg(["min", "max"])
    labels = [str(lo) if lo == hi else f"{lo}–{hi}"
              for lo, hi in limits.itertuples(index=False)]

    bands = ["Zero", "(0,18.5)", "18.5–<25", "25–<30", "30–<35", "35–<40", "40+"]
    bmi = pd.cut(d.BMI.replace(0, -1), [-np.inf, 0, 18.5, 25, 30, 35, 40, np.inf],
                 labels=bands, right=False)
    groups = d.groupby([age, bmi], observed=True).Outcome.agg(["mean", "size"])
    rates = groups["mean"].unstack().reindex(index=limits.index, columns=bands)
    counts = groups["size"].unstack().reindex_like(rates).fillna(0).astype(int)

    fig, ax = plt.subplots(figsize=(16, 6), layout="constrained")
    centers = np.arange(len(limits))
    width = .86 / len(bands)
    shades = COLORS(np.linspace(.28, .94, len(bands)))
    for j, band in enumerate(bands):
        present = counts[band].to_numpy() > 0
        x = centers[present] + (j - (len(bands) - 1) / 2) * width
        heights = rates.loc[present, band].to_numpy()
        bars = ax.bar(x, heights, width=.94 * width, color=shades[j], label=band)
        zero = heights == 0
        ax.scatter(x[zero], heights[zero], color=shades[j], s=20, zorder=3)
        ax.bar_label(bars, labels=counts.loc[present, band].astype(str), fontsize=7, padding=3)

    overall = d.Outcome.mean()
    ax.axhline(overall, color=COLORS(.98), ls="--", lw=1.2,
               label=f"Overall positive rate ({overall:.1%})", zorder=1)
    ax.set_xticks(centers, labels)
    ax.set(xlabel="Age decile (observed years)", ylabel="Positive rate", ylim=(-.025, 1.10),
           title="Positive outcomes by BMI band within each age decile")
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(title="BMI bands (kg/m²)", loc="lower center", bbox_to_anchor=(.5, 1.07),
              ncols=8, frameon=False)
    fig.text(.01, .005, "Numbers show group sizes. Dots mark 0% positive. Empty slots have no observations.",
             fontsize=9)
    fig.get_layout_engine().set(rect=(0, .04, 1, .96))
    save(fig, "positive_rate_age_bmi")


def main():
    d = load_data()
    p = d.Outcome.mean()
    fig, ax = plt.subplots(figsize=(9, 2.2))
    for left, width, label, shade in [(0, 1-p, "Negative", .35), (1-p, p, "Positive", .85)]:
        ax.barh(0, width, left=left, color=COLORS(shade))
        ax.text(left + width/2, 0, f"{label}  {width:.1%}  (n={round(width*len(d))})",
                ha="center", va="center", color="white" if label == "Positive" else "black")
    ax.axvline(max(p, 1-p), color=COLORS(.98), ls="--", lw=1.6)
    ax.set(xlim=(0, 1), yticks=[], title=f"Outcome proportions · majority baseline {max(p, 1-p):.1%}")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    save(fig, "class_proportions")

    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 4, figsize=(13, 7), layout="constrained")
    for ax, col in zip(axes.flat, FEATURES):
        for i in [0, 1]:
            v = d.loc[d.Outcome == i, col].dropna()
            body = ax.violinplot(v, positions=[i], widths=.8, showextrema=False)["bodies"][0]
            body.set_facecolor(COLORS(.45 + .4*i))
            body.set_alpha(.75)
            ax.scatter(i + rng.uniform(-.08, .08, len(v)), v, s=3, alpha=.25, color=COLORS(.95))
        ax.set(title=col, xticks=[0, 1], xticklabels=["Negative", "Positive"])
    fig.suptitle("Feature distributions by outcome · recorded values")
    save(fig, "feature_violins")

    corr = d.corr(method="kendall")
    fig, ax = plt.subplots(figsize=(9, 8), layout="constrained")
    upper = np.triu(np.ones(corr.shape, dtype=bool), 1)
    im = ax.imshow(np.ma.array(corr, mask=upper), cmap="BuGn", vmin=-1, vmax=1)
    for i, j in zip(*np.where(~upper)):
        v = corr.iloc[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", color="white" if v > .35 else "black")
    ax.set(xticks=range(9), yticks=range(9), yticklabels=corr.columns, title="Kendall τ-b")
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    fig.colorbar(im, ax=ax, shrink=.75)
    save(fig, "kendall_heatmap")

    positive_rate_plot(d)


if __name__ == "__main__":
    main()