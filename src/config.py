"""Shared settings for the whole project.

Every member imports paths and column names from here.
Do NOT rename these columns or paths later: the next steps depend on them.
"""
from pathlib import Path

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
HYBRID_DIR = DATA_DIR / "hybrid"
MODELS_DIR = ROOT / "models"
PLOTS_DIR = ROOT / "app" / "static" / "img" / "plots"

# Original datasets (never edited)
RAW_KAGGLE_TRAIN = RAW_DIR / "kaggle_fake_spammer" / "train.csv"
RAW_KAGGLE_TEST = RAW_DIR / "kaggle_fake_spammer" / "test.csv"
RAW_INSTAFAKE_FAKE = RAW_DIR / "instafake" / "fakeAccountData.json"
RAW_INSTAFAKE_REAL = RAW_DIR / "instafake" / "realAccountData.json"
RAW_INSTAFAKE_AUTOMATED = RAW_DIR / "instafake" / "automatedAccountData.json"
RAW_INSTAFAKE_NONAUTOMATED = RAW_DIR / "instafake" / "nonautomatedAccountData.json"

# Cleaned outputs (one per dataset)
CLEANED_D1 = PROCESSED_DIR / "cleaned_d1.csv"   # Kaggle fake/spammer/genuine
CLEANED_D2 = PROCESSED_DIR / "cleaned_d2.csv"   # InstaFake fake vs real
CLEANED_D3 = PROCESSED_DIR / "cleaned_d3.csv"   # InstaFake automated (bot) vs real
CLEANING_REPORT = PROCESSED_DIR / "cleaning_report.json"

HYBRID_DATASET = HYBRID_DIR / "hybrid_dataset.csv"
HYBRID_REPORT = HYBRID_DIR / "hybrid_report.json"

# Caps for very large counts, learned on the hybrid data. Saved next to the model
# because the website must apply the SAME caps to live profiles.
FEATURE_CAPS = MODELS_DIR / "feature_caps.json"

# ---------------------------------------------------------------- labels
# 3 output classes shown on the website
LABEL_NORMAL = 0
LABEL_SUSPICIOUS = 1
LABEL_FAKE = 2
LABEL_NAMES = {LABEL_NORMAL: "Normal", LABEL_SUSPICIOUS: "Suspicious", LABEL_FAKE: "Fake"}

# ---------------------------------------------------------------- shared schema
# Only features that can ALSO be read from a live Instagram profile
# (so the website can compute them from a URL / username).
FEATURE_COLUMNS = [
    "has_profile_pic",       # 1/0
    "username_length",       # characters in username
    "username_digit_ratio",  # digits in username / username length (2 decimals)
    "fullname_words",        # words in full name
    "fullname_digit_ratio",  # digits in full name / full-name length (2 decimals)
    "name_equals_username",  # 1/0
    "bio_length",            # characters in bio
    "has_external_url",      # 1/0
    "is_private",            # 1/0
    "posts",                 # number of posts
    "followers",             # number of followers
    "following",             # number of accounts followed
]

# Extra columns kept for tracking (not model features)
META_COLUMNS = ["source", "original_label", "label"]

ALL_COLUMNS = FEATURE_COLUMNS + META_COLUMNS

BINARY_COLUMNS = ["has_profile_pic", "name_equals_username", "has_external_url", "is_private"]
RATIO_COLUMNS = ["username_digit_ratio", "fullname_digit_ratio"]
COUNT_COLUMNS = ["username_length", "fullname_words", "bio_length", "posts", "followers", "following"]

# Step 2 (Member 2): engineered features, added by src/features.py
ENGINEERED_COLUMNS = [
    "follower_following_ratio",  # followers / (following + 1)
    "posts_per_follower",        # posts / (followers + 1)
    "log_followers",             # log(1 + followers)
    "log_following",             # log(1 + following)
    "log_posts",                 # log(1 + posts)
]

# Exactly what the model is trained on (never include source / original_label)
MODEL_FEATURES = FEATURE_COLUMNS + ENGINEERED_COLUMNS

CAP_COLUMNS = ["posts", "followers", "following"]
CAP_QUANTILE = 0.995

# Instagram's own limits, used for validity checks
MAX_BIO_LENGTH = 150
MAX_USERNAME_LENGTH = 30
MAX_FOLLOWING = 7500
