"""Step 2 (Member 2): exploratory charts for the report and the website.

Run from the project root (after build_hybrid):
    python -m src.eda

Saves PNG charts to app/static/img/plots/.
Colors: one fixed color per class everywhere (validated colour-blind-safe palette).
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

from src import config as C  # noqa: E402

# ---------------------------------------------------------------- style
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"

CLASS_ORDER = ["Normal", "Suspicious", "Fake"]
CLASS_COLORS = {"Normal": "#2a78d6", "Suspicious": "#eb6834", "Fake": "#1baf7a"}
SEQ_BLUE = LinearSegmentedColormap.from_list("seq", ["#cde2fb", "#2a78d6", "#0d366b"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#2a78d6", "#f0efec", "#e34948"])

SOURCE_NAMES = {
    "d1_kaggle": "D1 Kaggle",
    "d2_instafake_fake": "D2 InstaFake fake",
    "d3_instafake_automated": "D3 InstaFake bots",
}

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2,
    "legend.frameon": False, "legend.labelcolor": INK_2,
    "font.size": 10, "font.family": "DejaVu Sans",
})


def _save(fig, name):
    C.PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = C.PLOTS_DIR / name
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path


def load():
    hybrid = pd.read_csv(C.HYBRID_DATASET)
    hybrid["class"] = hybrid["label"].map(C.LABEL_NAMES)
    cleaned = pd.concat([pd.read_csv(p) for p in (C.CLEANED_D1, C.CLEANED_D2, C.CLEANED_D3)],
                        ignore_index=True)
    return hybrid, cleaned


def _bar_labels(ax, bars):
    for b in bars:
        h = b.get_height()
        if h > 0:
            ax.annotate(f"{int(h):,}", (b.get_x() + b.get_width() / 2, h),
                        xytext=(0, 3), textcoords="offset points",
                        ha="center", va="bottom", fontsize=9, color=INK_2)


# ---------------------------------------------------------------- charts
def class_counts_by_source(df):
    tab = pd.crosstab(df["source"].map(SOURCE_NAMES), df["class"]).reindex(
        index=list(SOURCE_NAMES.values()), columns=CLASS_ORDER, fill_value=0)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    x = np.arange(len(tab))
    w = 0.26
    for i, cls in enumerate(CLASS_ORDER):
        bars = ax.bar(x + (i - 1) * w, tab[cls], w - 0.03, color=CLASS_COLORS[cls], label=cls)
        _bar_labels(ax, bars)
    ax.set_xticks(x, tab.index)
    ax.set_ylabel("Accounts")
    ax.set_ylim(0, tab.values.max() * 1.15)
    ax.grid(axis="x", visible=False)
    ax.set_title("Accounts per class in each original dataset", pad=28)
    ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.0), borderaxespad=0.2)
    return _save(fig, "class_counts_by_source.png")


def class_balance(df):
    counts = df["class"].value_counts().reindex(CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(6, 3.8))
    bars = ax.bar(CLASS_ORDER, counts, 0.55, color=[CLASS_COLORS[c] for c in CLASS_ORDER])
    total = counts.sum()
    for b, n in zip(bars, counts):
        ax.annotate(f"{n:,}  ({n / total:.0%})", (b.get_x() + b.get_width() / 2, n),
                    xytext=(0, 3), textcoords="offset points", ha="center",
                    fontsize=9, color=INK_2)
    ax.set_ylabel("Accounts")
    ax.set_ylim(0, counts.max() * 1.12)
    ax.grid(axis="x", visible=False)
    ax.set_title(f"Hybrid dataset: {total:,} accounts, uneven classes")
    return _save(fig, "class_balance.png")


def availability_heatmap(cleaned):
    avail = (cleaned.groupby("source")[C.FEATURE_COLUMNS].apply(lambda g: g.notna().mean() * 100)
             .reindex(list(SOURCE_NAMES)))
    fig, ax = plt.subplots(figsize=(10, 2.8))
    ax.imshow(avail.values, cmap=SEQ_BLUE, vmin=0, vmax=100, aspect="auto")
    ax.set_xticks(range(len(C.FEATURE_COLUMNS)), C.FEATURE_COLUMNS, rotation=40, ha="right")
    ax.set_yticks(range(len(avail)), [SOURCE_NAMES[s] for s in avail.index])
    ax.grid(False)
    for (i, j), v in np.ndenumerate(avail.values):
        ax.text(j, i, "✔" if v == 100 else "–", ha="center", va="center",
                color="#ffffff" if v == 100 else INK_2, fontsize=11)
    ax.set_title("Which columns each dataset has before merging (– = filled later)")
    return _save(fig, "column_availability.png")


def feature_distributions(df):
    panels = [
        ("log_followers", "log(1 + followers)"),
        ("log_following", "log(1 + following)"),
        ("log_posts", "log(1 + posts)"),
        ("follower_following_ratio", "log(1 + followers/following)"),
        ("bio_length", "Bio length (characters)"),
        ("username_digit_ratio", "Digits in username (ratio)"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5))
    for ax, (col, title) in zip(axes.flat, panels):
        vals = [df.loc[df["class"] == c, col] for c in CLASS_ORDER]
        if col == "follower_following_ratio":
            vals = [np.log1p(v) for v in vals]
        bp = ax.boxplot(vals, patch_artist=True, widths=0.55, showfliers=False,
                        medianprops={"color": "#ffffff", "linewidth": 2},
                        whiskerprops={"color": MUTED}, capprops={"color": MUTED})
        for patch, c in zip(bp["boxes"], CLASS_ORDER):
            patch.set(facecolor=CLASS_COLORS[c], edgecolor=SURFACE, linewidth=2)
        # a flat box (most values identical) is invisible -> say it in words
        for i, v in enumerate(vals, start=1):
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            if q3 - q1 == 0:
                ax.annotate(f"median {med:g}", (i, med), xytext=(0, 6),
                            textcoords="offset points", ha="center", fontsize=8, color=INK_2)
        ax.set_xticks([1, 2, 3], CLASS_ORDER)
        ax.grid(axis="x", visible=False)
        ax.set_title(title, fontsize=10)
    fig.suptitle("How Normal, Suspicious and Fake accounts differ (boxes = middle 50%, white line = median)",
                 x=0.01, ha="left", fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, "feature_distributions.png")


def followers_vs_following(df):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharex=True, sharey=True)
    x_all, y_all = df["following"] + 1, df["followers"] + 1
    for ax, cls in zip(axes, CLASS_ORDER):
        ax.scatter(x_all, y_all, s=8, color=GRID, linewidths=0)
        sub = df[df["class"] == cls]
        ax.scatter(sub["following"] + 1, sub["followers"] + 1, s=10, alpha=0.6,
                   color=CLASS_COLORS[cls], linewidths=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"{cls} ({len(sub):,})", fontsize=10)
        ax.set_xlabel("Following + 1")
    axes[0].set_ylabel("Followers + 1")
    fig.suptitle("Followers vs following (grey = all accounts)", x=0.01, ha="left",
                 fontweight="bold", color=INK)
    fig.tight_layout()
    return _save(fig, "followers_vs_following.png")


def correlation_heatmap(df):
    # label is a category (0/1/2), not a measurement, so it is left out
    cols = C.MODEL_FEATURES
    corr = df[cols].corr().round(2)
    fig, ax = plt.subplots(figsize=(10, 8.5))
    ax.imshow(corr.values, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right")
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for (i, j), v in np.ndenumerate(corr.values):
        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                color="#ffffff" if abs(v) > 0.6 else INK_2)
    ax.set_title("Correlation between features (blue = negative, red = positive)")
    return _save(fig, "correlation_heatmap.png")


def summary_table(df):
    cols = ["followers", "following", "posts", "bio_length", "username_digit_ratio",
            "has_profile_pic", "has_external_url", "is_private"]
    return df.groupby("class")[cols].median().reindex(CLASS_ORDER).round(2)


def main():
    hybrid, cleaned = load()
    paths = [
        class_counts_by_source(hybrid),
        class_balance(hybrid),
        availability_heatmap(cleaned),
        feature_distributions(hybrid),
        followers_vs_following(hybrid),
        correlation_heatmap(hybrid),
    ]
    for p in paths:
        print("saved", p.relative_to(C.ROOT))
    print("\nMedian values per class:")
    print(summary_table(hybrid).to_string())


if __name__ == "__main__":
    main()
