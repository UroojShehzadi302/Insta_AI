"""Step 1 (Member 1): clean each original dataset and map it onto the shared schema.

Run from the project root:
    python -m src.data_cleaning

Reads the untouched files in data/raw/ and writes:
    data/processed/cleaned_d1.csv   Kaggle fake/spammer/genuine   -> Normal / Fake
    data/processed/cleaned_d2.csv   InstaFake fake vs real        -> Normal / Fake
    data/processed/cleaned_d3.csv   InstaFake automated vs real   -> Normal / Suspicious
    data/processed/cleaning_report.json

Rule: a column the original dataset does not have is left EMPTY (NaN).
We never invent values here. Member 2 decides how to fill them after merging.
"""
import json

import numpy as np
import pandas as pd

from src import config as C


# ---------------------------------------------------------------- loaders
def load_json(path):
    with open(path, encoding="utf-8") as f:
        return pd.DataFrame(json.load(f))


# ---------------------------------------------------------------- per-dataset cleaners
def clean_d1_kaggle():
    """Kaggle 'Instagram fake spammer genuine accounts' (train + test = 696 rows)."""
    raw = pd.concat(
        [pd.read_csv(C.RAW_KAGGLE_TRAIN), pd.read_csv(C.RAW_KAGGLE_TEST)],
        ignore_index=True,
    )
    df = pd.DataFrame({
        "has_profile_pic": raw["profile pic"],
        "username_length": np.nan,                      # not in this dataset
        "username_digit_ratio": raw["nums/length username"],
        "fullname_words": raw["fullname words"],
        "fullname_digit_ratio": raw["nums/length fullname"],
        "name_equals_username": raw["name==username"],
        "bio_length": raw["description length"],
        "has_external_url": raw["external URL"],
        "is_private": raw["private"],
        "posts": raw["#posts"],
        "followers": raw["#followers"],
        "following": raw["#follows"],
    })
    df["original_label"] = raw["fake"].map({0: "genuine", 1: "fake_or_spammer"})
    df["label"] = raw["fake"].map({0: C.LABEL_NORMAL, 1: C.LABEL_FAKE})
    return finalize(df, "d1_kaggle", len(raw))


def _instafake_common(raw):
    """Columns shared by both InstaFake files."""
    length = raw["usernameLength"].replace(0, np.nan)
    return pd.DataFrame({
        "username_length": raw["usernameLength"],
        "username_digit_ratio": (raw["usernameDigitCount"] / length).round(2),
        "fullname_words": np.nan,                       # not in InstaFake
        "fullname_digit_ratio": np.nan,
        "name_equals_username": np.nan,
        "bio_length": raw["userBiographyLength"],
        "posts": raw["userMediaCount"],
        "followers": raw["userFollowerCount"],
        "following": raw["userFollowingCount"],
    })


def clean_d2_instafake_fake():
    """InstaFake fake-v1.0: hand-labelled fake vs real accounts."""
    raw = pd.concat(
        [load_json(C.RAW_INSTAFAKE_FAKE), load_json(C.RAW_INSTAFAKE_REAL)],
        ignore_index=True,
    )
    df = _instafake_common(raw)
    df["has_profile_pic"] = raw["userHasProfilPic"]
    df["is_private"] = raw["userIsPrivate"]
    df["has_external_url"] = np.nan                     # not in this file
    df["original_label"] = raw["isFake"].map({0: "real", 1: "fake"})
    df["label"] = raw["isFake"].map({0: C.LABEL_NORMAL, 1: C.LABEL_FAKE})
    return finalize(df, "d2_instafake_fake", len(raw))


def clean_d3_instafake_automated():
    """InstaFake automated-v1.0: bot (automated) vs normal accounts.

    Bots are labelled SUSPICIOUS: they are real accounts run by software
    (follow-for-follow, auto-likes, spam), not empty dummy accounts.
    The per-post lists (likes, hashtags, upload times) are not used because
    they are not in the other two datasets.
    """
    raw = pd.concat(
        [load_json(C.RAW_INSTAFAKE_AUTOMATED), load_json(C.RAW_INSTAFAKE_NONAUTOMATED)],
        ignore_index=True,
    )
    df = _instafake_common(raw)
    df["has_profile_pic"] = np.nan                      # not in this file
    df["is_private"] = np.nan                           # not in this file
    df["has_external_url"] = raw["userHasExternalUrl"]
    df["original_label"] = raw["automatedBehaviour"].map({0: "non_automated", 1: "automated"})
    df["label"] = raw["automatedBehaviour"].map({0: C.LABEL_NORMAL, 1: C.LABEL_SUSPICIOUS})
    return finalize(df, "d3_instafake_automated", len(raw))


# ---------------------------------------------------------------- shared cleaning
def finalize(df, source, raw_rows):
    """Same cleaning steps for every dataset. Returns (clean_df, report)."""
    report = {"source": source, "raw_rows": raw_rows}
    df = df.copy()
    df["source"] = source

    # 1. numeric types (bad text -> NaN)
    for col in C.FEATURE_COLUMNS + ["label"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # 2. rows with no label or missing core counts cannot be used
    core = ["followers", "following", "posts", "label"]
    before = len(df)
    df = df.dropna(subset=core)
    report["dropped_missing_core"] = before - len(df)

    # 3. validity checks (impossible values = data error)
    bad = pd.Series(False, index=df.index)
    for col in C.COUNT_COLUMNS:
        bad |= df[col] < 0
    for col in C.RATIO_COLUMNS:
        bad |= (df[col] < 0) | (df[col] > 1)
    for col in C.BINARY_COLUMNS:
        bad |= df[col].notna() & ~df[col].isin([0, 1])
    bad |= df["bio_length"] > C.MAX_BIO_LENGTH
    bad |= df["username_length"] > C.MAX_USERNAME_LENGTH
    bad |= df["following"] > C.MAX_FOLLOWING
    bad |= ~df["label"].isin(C.LABEL_NAMES)
    report["dropped_invalid"] = int(bad.sum())
    df = df[~bad]

    # 4. exact duplicate rows inside this dataset
    before = len(df)
    df = df.drop_duplicates()
    report["dropped_duplicates"] = before - len(df)

    # 5. final types and column order
    df["label"] = df["label"].astype(int)
    for col in ["posts", "followers", "following"]:
        df[col] = df[col].astype("int64")
    df = df[C.ALL_COLUMNS].reset_index(drop=True)

    report["clean_rows"] = len(df)
    report["label_counts"] = {
        C.LABEL_NAMES[k]: int(v) for k, v in df["label"].value_counts().sort_index().items()
    }
    report["empty_columns"] = [c for c in C.FEATURE_COLUMNS if df[c].isna().all()]
    return df, report


# ---------------------------------------------------------------- main
def main():
    C.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    jobs = [
        (clean_d1_kaggle, C.CLEANED_D1),
        (clean_d2_instafake_fake, C.CLEANED_D2),
        (clean_d3_instafake_automated, C.CLEANED_D3),
    ]
    reports = []
    for cleaner, out_path in jobs:
        df, report = cleaner()
        df.to_csv(out_path, index=False)
        report["output"] = str(out_path.relative_to(C.ROOT))
        reports.append(report)
        print(f"\n[{report['source']}] -> {report['output']}")
        print(f"  raw rows: {report['raw_rows']}  clean rows: {report['clean_rows']}")
        print(f"  dropped: missing={report['dropped_missing_core']} "
              f"invalid={report['dropped_invalid']} duplicates={report['dropped_duplicates']}")
        print(f"  labels: {report['label_counts']}")
        print(f"  not in this dataset (left empty): {report['empty_columns']}")

    with open(C.CLEANING_REPORT, "w", encoding="utf-8") as f:
        json.dump(reports, f, indent=2)
    print(f"\nReport saved to {C.CLEANING_REPORT.relative_to(C.ROOT)}")


if __name__ == "__main__":
    main()
