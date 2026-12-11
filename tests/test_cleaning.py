"""Checks the files made by R/01_clean_datasets.R. Run: python -m pytest tests/"""
import pandas as pd
import pytest

from src import config as C

FILES = {
    "d1_kaggle": (C.CLEANED_D1, {C.LABEL_NORMAL, C.LABEL_FAKE}),
    "d2_instafake_fake": (C.CLEANED_D2, {C.LABEL_NORMAL, C.LABEL_FAKE}),
    "d3_instafake_automated": (C.CLEANED_D3, {C.LABEL_NORMAL, C.LABEL_SUSPICIOUS}),
}


@pytest.mark.parametrize("source", FILES)
def test_cleaned_file(source):
    path, expected_labels = FILES[source]
    assert path.exists(), f"{path} missing - run R/01_clean_datasets.R first"
    df = pd.read_csv(path)

    assert list(df.columns) == C.ALL_COLUMNS
    assert len(df) > 0
    assert set(df["label"].unique()) == expected_labels
    assert (df["source"] == source).all()
    assert not df.duplicated().any()
    assert df[["followers", "following", "posts", "label"]].notna().all().all()

    for col in C.BINARY_COLUMNS:
        assert df[col].dropna().isin([0, 1]).all(), col
    for col in C.RATIO_COLUMNS:
        assert df[col].dropna().between(0, 1).all(), col
    for col in C.COUNT_COLUMNS:
        assert (df[col].dropna() >= 0).all(), col
