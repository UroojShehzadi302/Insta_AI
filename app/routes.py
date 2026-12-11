import json
from pathlib import Path

import pandas as pd
from flask import Blueprint, render_template, request

from src.predictor import check_account, predict_features
from src.instagram_fetcher import FetchError

main = Blueprint("main", __name__)
ROOT = Path(__file__).resolve().parent.parent
METRICS_PATH = ROOT / "models" / "metrics.json"
TEST_SET_PATH = ROOT / "models" / "test_set.csv"


def load_metrics():
    try:
        with METRICS_PATH.open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return {"best_model": "Unavailable", "models": {}, "classification_report": {}}


def get_test_distribution():
    """Return class counts from the held-out test set, not live website scans."""
    try:
        df = pd.read_csv(TEST_SET_PATH)
        names = {0: "Normal", 1: "Suspicious", 2: "Fake"}
        counts = df["label"].value_counts().to_dict()
        return {names.get(int(key), str(key)): int(value) for key, value in counts.items()}
    except (OSError, ValueError, KeyError, pd.errors.ParserError):
        return {}


@main.route("/")
def home():
    metrics = load_metrics()
    return render_template("index.html", best_model=metrics.get("best_model", "XGBoost"))


@main.route("/dashboard")
def dashboard():
    metrics = load_metrics()
    return render_template(
        "dashboard.html",
        metrics=metrics,
        distribution=get_test_distribution(),
        best_model=metrics.get("best_model", "Unavailable"),
    )


@main.route("/about")
def about():
    return render_template("about.html")


@main.route("/models")
def models():
    metrics = load_metrics()
    return render_template("models.html", metrics=metrics)


@main.route("/check", methods=["POST"])
def check():
    username = request.form.get("username", "").strip()
    if not username:
        return render_template("result.html", error="Please enter an Instagram username.")

    try:
        result = check_account(username)
        return render_template("result.html", result=result)
    except (FetchError, ValueError, FileNotFoundError) as error:
        return render_template("result.html", error=str(error))


@main.route("/manual", methods=["GET", "POST"])
def manual():
    if request.method == "GET":
        return render_template("manual.html")

    try:
        profile = {
            "username": request.form.get("username", "").strip(),
            "full_name": request.form.get("full_name", "").strip(),
            "bio": request.form.get("bio", "").strip(),
            "external_url": request.form.get("external_url", "").strip(),
            "has_profile_pic": request.form.get("has_profile_pic") == "yes",
            "is_private": request.form.get("is_private") == "yes",
            "posts": int(request.form.get("posts", 0)),
            "followers": int(request.form.get("followers", 0)),
            "following": int(request.form.get("following", 0)),
        }
        if not profile["username"]:
            return render_template("manual.html", error="Please enter a username.")
        if min(profile["posts"], profile["followers"], profile["following"]) < 0:
            return render_template("manual.html", error="Posts, followers and following cannot be negative.")

        result = predict_features(profile)
        result["data_source"] = "Manual profile details"
        return render_template("result.html", result=result)
    except ValueError:
        return render_template("manual.html", error="Please enter valid numbers for posts, followers and following.")
    except Exception as error:
        return render_template("manual.html", error=f"Analysis error: {error}")
