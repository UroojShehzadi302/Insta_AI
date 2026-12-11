"""Feature engineering shared by training (Member 2/3) AND the website (Member 3/4).

Training and live prediction must compute features in exactly the same way,
so both use the functions in this file.

    profile_to_features(...)  live profile details  -> dict of FEATURE_COLUMNS
    build_model_input(df)     FEATURE_COLUMNS rows   -> DataFrame of MODEL_FEATURES
"""
import json

import numpy as np
import pandas as pd

from src import config as C


# ---------------------------------------------------------------- live profile -> base features
def _digit_ratio(text):
    """Digits / length, 2 decimals (same as the Kaggle dataset). Empty text -> 0."""
    text = text or ""
    if not text:
        return 0.0
    return round(sum(ch.isdigit() for ch in text) / len(text), 2)


def profile_to_features(username, full_name="", bio="", external_url=None,
                        has_profile_pic=True, is_private=False,
                        posts=0, followers=0, following=0):
    """Turn public profile details into the shared-schema feature dict."""
    username = (username or "").strip().lstrip("@")
    full_name = (full_name or "").strip()
    return {
        "has_profile_pic": int(bool(has_profile_pic)),
        "username_length": len(username),
        "username_digit_ratio": _digit_ratio(username),
        "fullname_words": len(full_name.split()),
        "fullname_digit_ratio": _digit_ratio(full_name),
        "name_equals_username": int(bool(full_name) and full_name.lower() == username.lower()),
        "bio_length": len(bio or ""),
        "has_external_url": int(bool(external_url)),
        "is_private": int(bool(is_private)),
        "posts": int(posts),
        "followers": int(followers),
        "following": int(following),
    }


# ---------------------------------------------------------------- caps for huge counts
def compute_caps(df, quantile=C.CAP_QUANTILE):
    return {col: float(np.ceil(df[col].quantile(quantile))) for col in C.CAP_COLUMNS}


def save_caps(caps, path=C.FEATURE_CAPS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(caps, f, indent=2)


def load_caps(path=C.FEATURE_CAPS):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def apply_caps(df, caps):
    df = df.copy()
    for col, cap in caps.items():
        df[col] = df[col].clip(upper=cap)
    return df


# ---------------------------------------------------------------- engineered features
def add_engineered(df):
    df = df.copy()
    df["follower_following_ratio"] = (df["followers"] / (df["following"] + 1)).round(4)
    df["posts_per_follower"] = (df["posts"] / (df["followers"] + 1)).round(4)
    df["log_followers"] = np.log1p(df["followers"]).round(4)
    df["log_following"] = np.log1p(df["following"]).round(4)
    df["log_posts"] = np.log1p(df["posts"]).round(4)
    return df


def build_model_input(rows, caps=None):
    """rows: DataFrame or list of dicts with FEATURE_COLUMNS -> DataFrame[MODEL_FEATURES].

    Use this for live prediction: build_model_input([profile_to_features(...)])
    """
    df = pd.DataFrame(rows) if not isinstance(rows, pd.DataFrame) else rows
    missing = [c for c in C.FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"missing feature columns: {missing}")
    df = df[C.FEATURE_COLUMNS].astype(float)
    if df.isna().any().any():
        raise ValueError("feature values must not be empty")
    if caps is None:
        caps = load_caps()
    df = apply_caps(df, caps)
    return add_engineered(df)[C.MODEL_FEATURES]
