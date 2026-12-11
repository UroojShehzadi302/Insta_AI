"""Checks the files made by R/02_build_hybrid.R, and src/features.py. Run: python -m pytest tests/"""
import pandas as pd
import pytest

from src import config as C
from src import features as F


@pytest.fixture(scope="module")
def hybrid():
    assert C.HYBRID_DATASET.exists(), "run R/02_build_hybrid.R first"
    return pd.read_csv(C.HYBRID_DATASET)


def test_columns_and_no_empty_values(hybrid):
    assert list(hybrid.columns) == C.MODEL_FEATURES + C.META_COLUMNS
    assert not hybrid.isna().any().any()


def test_labels_and_sources(hybrid):
    assert set(hybrid["label"]) == {C.LABEL_NORMAL, C.LABEL_SUSPICIOUS, C.LABEL_FAKE}
    assert set(hybrid["source"]) == {"d1_kaggle", "d2_instafake_fake", "d3_instafake_automated"}
    # every cleaned row survives (no duplicates across sources in this data)
    cleaned = sum(len(pd.read_csv(p)) for p in (C.CLEANED_D1, C.CLEANED_D2, C.CLEANED_D3))
    assert len(hybrid) <= cleaned


def test_value_ranges(hybrid):
    for col in C.BINARY_COLUMNS:
        assert hybrid[col].isin([0, 1]).all(), col
    for col in C.RATIO_COLUMNS:
        assert hybrid[col].between(0, 1).all(), col
    assert (hybrid[C.COUNT_COLUMNS] >= 0).all().all()
    caps = F.load_caps()
    for col, cap in caps.items():
        assert (hybrid[col] <= cap).all(), col


def test_no_leaky_columns_in_model_features():
    for col in ("source", "original_label", "label"):
        assert col not in C.MODEL_FEATURES


def test_d3_accounts_are_public(hybrid):
    assert (hybrid.loc[hybrid["source"] == "d3_instafake_automated", "is_private"] == 0).all()


def test_engineered_features_match_formula(hybrid):
    rebuilt = F.add_engineered(hybrid[C.FEATURE_COLUMNS])
    pd.testing.assert_frame_equal(rebuilt[C.ENGINEERED_COLUMNS], hybrid[C.ENGINEERED_COLUMNS],
                                  check_dtype=False, atol=1e-3)


def test_profile_to_features():
    f = F.profile_to_features(username="@shop_deals_2024", full_name="Best Deals 99",
                              bio="DM to order", external_url="https://wa.me/123",
                              has_profile_pic=False, is_private=False,
                              posts=3, followers=12, following=4500)
    assert f["username_length"] == len("shop_deals_2024")
    assert f["username_digit_ratio"] == round(4 / 15, 2)
    assert f["fullname_words"] == 3
    assert f["fullname_digit_ratio"] == round(2 / 13, 2)
    assert f["name_equals_username"] == 0
    assert f["bio_length"] == len("DM to order")
    assert f["has_external_url"] == 1 and f["has_profile_pic"] == 0
    assert set(f) == set(C.FEATURE_COLUMNS)


def test_empty_names_do_not_crash():
    f = F.profile_to_features(username="abc", full_name="", bio=None)
    assert f["fullname_words"] == 0 and f["fullname_digit_ratio"] == 0.0
    assert f["name_equals_username"] == 0


def test_build_model_input_for_live_profile():
    row = F.profile_to_features(username="x", followers=50_000_000, following=10, posts=5)
    X = F.build_model_input([row])
    assert list(X.columns) == C.MODEL_FEATURES
    assert not X.isna().any().any()
    assert X.loc[0, "followers"] == F.load_caps()["followers"]   # capped like training


def test_build_model_input_rejects_missing_values():
    row = F.profile_to_features(username="x")
    row["followers"] = None
    with pytest.raises(ValueError):
        F.build_model_input([row])
