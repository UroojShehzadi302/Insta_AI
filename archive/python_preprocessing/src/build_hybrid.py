"""Step 2 (Member 2): merge the 3 cleaned datasets into one hybrid dataset and clean it again.

Run from the project root (after step 1):
    python -m src.build_hybrid

Reads  data/processed/cleaned_d1/d2/d3.csv
Writes data/hybrid/hybrid_dataset.csv
       data/hybrid/hybrid_report.json
       models/feature_caps.json        (used again by the website)

Steps
 1. Combine the 3 files.
 2. Remove duplicates ACROSS sources, and rows whose features are identical but labels differ.
 3. Fill the empty columns with KNN imputation that uses ONLY the features,
    never the label or the source (no leakage of the answer).
 4. Fix types again (0/1 columns, whole-number counts, ratios 0-1).
 5. Cap extreme follower/following/post counts.
 6. Add engineered features.
 7. Final checks + leakage check (can the features tell which dataset a row is from?).

Balancing (SMOTE / class weights) is NOT done here: it must be done on the
training split only, during training (Member 3), so the test set stays real.
"""
import json

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import KNNImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src import config as C
from src import features as F

KNN_NEIGHBORS = 5


# ---------------------------------------------------------------- 1. combine
def load_cleaned():
    parts = [pd.read_csv(p) for p in (C.CLEANED_D1, C.CLEANED_D2, C.CLEANED_D3)]
    return pd.concat(parts, ignore_index=True)


def availability_by_source(df):
    """% of rows that HAVE a value, per source and column (for the report / EDA)."""
    avail = df.groupby("source")[C.FEATURE_COLUMNS].apply(lambda g: g.notna().mean() * 100)
    return avail.round(1)


# ---------------------------------------------------------------- 2. duplicates
def remove_duplicates(df):
    before = len(df)
    df = df.drop_duplicates(subset=C.FEATURE_COLUMNS + ["label"])
    dup_removed = before - len(df)

    # same features, different labels -> we can't trust either row
    n_labels = df.groupby(C.FEATURE_COLUMNS, dropna=False)["label"].transform("nunique")
    conflicts = int((n_labels > 1).sum())
    df = df[n_labels <= 1]
    return df.reset_index(drop=True), dup_removed, conflicts


# ---------------------------------------------------------------- 3a. known facts
def apply_known_facts(df):
    """Fill values we KNOW from how a dataset was collected, before guessing anything.

    D3 (InstaFake automated) has per-post likes, hashtags and upload times for
    every account. Instagram only shows posts of PUBLIC accounts, so every D3
    account is public -> is_private = 0.
    """
    df = df.copy()
    mask = (df["source"] == "d3_instafake_automated") & df["is_private"].isna()
    df.loc[mask, "is_private"] = 0
    return df, {"d3_is_private_set_to_0": int(mask.sum())}


# ---------------------------------------------------------------- 3b. impute
def impute_missing(df):
    """KNN imputation on scaled features. Label and source are never used."""
    X = df[C.FEATURE_COLUMNS].astype(float).copy()
    missing_counts = X.isna().sum()

    # counts are very skewed -> log first so followers don't dominate distances
    X[C.COUNT_COLUMNS] = np.log1p(X[C.COUNT_COLUMNS])
    scaler = StandardScaler()                     # ignores NaN when fitting
    Xs = scaler.fit_transform(X)
    Xs = KNNImputer(n_neighbors=KNN_NEIGHBORS).fit_transform(Xs)
    X = pd.DataFrame(scaler.inverse_transform(Xs), columns=C.FEATURE_COLUMNS, index=df.index)
    X[C.COUNT_COLUMNS] = np.expm1(X[C.COUNT_COLUMNS])

    out = df.copy()
    out[C.FEATURE_COLUMNS] = X
    return out, {c: int(v) for c, v in missing_counts.items() if v}


# ---------------------------------------------------------------- 4. types
def fix_types(df):
    df = df.copy()
    for col in C.BINARY_COLUMNS:
        df[col] = (df[col] >= 0.5).astype(int)
    for col in C.RATIO_COLUMNS:
        df[col] = df[col].clip(0, 1).round(2)
    for col in C.COUNT_COLUMNS:
        df[col] = df[col].clip(lower=0).round().astype("int64")
    df["label"] = df["label"].astype(int)
    return df


# ---------------------------------------------------------------- 7. checks
def validate(df):
    problems = []
    if df[C.MODEL_FEATURES + C.META_COLUMNS].isna().any().any():
        problems.append("empty values left")
    if not set(df["label"].unique()) <= set(C.LABEL_NAMES):
        problems.append("labels outside 0/1/2")
    for col in C.BINARY_COLUMNS:
        if not df[col].isin([0, 1]).all():
            problems.append(f"{col} not 0/1")
    for col in C.RATIO_COLUMNS:
        if not df[col].between(0, 1).all():
            problems.append(f"{col} outside 0-1")
    if (df[C.COUNT_COLUMNS] < 0).any().any():
        problems.append("negative counts")
    if problems:
        raise ValueError("hybrid dataset failed checks: " + "; ".join(problems))


def source_leakage_check(df):
    """How well can the model features guess the SOURCE dataset?

    Each source only has some labels, so if this is very high the model may
    learn 'which dataset' instead of 'fake or not'. Member 3 should compare
    test scores per source.
    """
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    acc = cross_val_score(rf, df[C.MODEL_FEATURES], df["source"], cv=cv, scoring="accuracy")
    majority = df["source"].value_counts(normalize=True).max()
    return {"source_guess_accuracy": round(float(acc.mean()), 3),
            "majority_baseline": round(float(majority), 3)}


# ---------------------------------------------------------------- main
def build():
    report = {}
    df = load_cleaned()
    report["rows_combined"] = len(df)
    report["availability_before_fill_pct"] = availability_by_source(df).to_dict(orient="index")

    df, dup_removed, conflicts = remove_duplicates(df)
    report["dropped_cross_source_duplicates"] = dup_removed
    report["dropped_conflicting_labels"] = conflicts

    df, facts = apply_known_facts(df)
    report["values_filled_by_known_facts"] = facts
    df, filled = impute_missing(df)
    report["values_filled_by_knn"] = filled
    df = fix_types(df)

    caps = F.compute_caps(df)
    F.save_caps(caps)
    report["caps"] = caps
    report["rows_capped"] = {c: int((df[c] > caps[c]).sum()) for c in C.CAP_COLUMNS}
    df = F.apply_caps(df, caps)
    for col in C.CAP_COLUMNS:
        df[col] = df[col].astype("int64")

    df = F.add_engineered(df)
    df = df[C.MODEL_FEATURES + C.META_COLUMNS]
    validate(df)

    report["rows_final"] = len(df)
    report["label_counts"] = {C.LABEL_NAMES[k]: int(v)
                              for k, v in df["label"].value_counts().sort_index().items()}
    report["label_by_source"] = (pd.crosstab(df["source"], df["label"].map(C.LABEL_NAMES))
                                 .to_dict(orient="index"))
    classes = np.sort(df["label"].unique())
    weights = compute_class_weight("balanced", classes=classes, y=df["label"])
    report["class_weights_balanced"] = {C.LABEL_NAMES[int(c)]: round(float(w), 3)
                                        for c, w in zip(classes, weights)}
    report["leakage_check"] = source_leakage_check(df)
    return df, report


def main():
    C.HYBRID_DIR.mkdir(parents=True, exist_ok=True)
    df, report = build()
    df.to_csv(C.HYBRID_DATASET, index=False)
    with open(C.HYBRID_REPORT, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Combined rows:                {report['rows_combined']}")
    print(f"Cross-source duplicates:      -{report['dropped_cross_source_duplicates']}")
    print(f"Same features, diff. labels:  -{report['dropped_conflicting_labels']}")
    print(f"Filled by known facts:        {report['values_filled_by_known_facts']}")
    print(f"Values filled by KNN:         {report['values_filled_by_knn']}")
    print(f"Caps (99.5th percentile):     {report['caps']}  rows capped: {report['rows_capped']}")
    print(f"Final rows:                   {report['rows_final']}")
    print(f"Labels:                       {report['label_counts']}")
    print(f"Balanced class weights:       {report['class_weights_balanced']}")
    print(f"Leakage check:                {report['leakage_check']}")
    print(f"\nSaved {C.HYBRID_DATASET.relative_to(C.ROOT)}, "
          f"{C.HYBRID_REPORT.relative_to(C.ROOT)}, {C.FEATURE_CAPS.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
