import joblib

from src import config as C
from src import features
from src.instagram_fetcher import fetch_profile, FetchError
from src.scam_rules import analyze_scam_rules


MODEL_PATH = C.ROOT / "models" / "best_model.pkl"
_model = None

LABELS = {
    0: "Normal",
    1: "Suspicious",
    2: "Fake"
}


def load_model():
    """Load the trained model only once."""
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Trained model not found: {MODEL_PATH}")
        _model = joblib.load(MODEL_PATH)
    return _model


def _profile_indicators(profile):
    """Return transparent, observable profile indicators for the result page.

    These are review prompts, not proof of fraud and not the ML model's
    feature-attribution values. Thresholds are intentionally conservative.
    """
    username = str(profile.get("username", "")).strip().lstrip("@")
    full_name = str(profile.get("full_name", "")).strip()
    bio = str(profile.get("bio", "")).strip()

    try:
        posts = max(0, int(profile.get("posts", 0) or 0))
        followers = max(0, int(profile.get("followers", 0) or 0))
        following = max(0, int(profile.get("following", 0) or 0))
    except (TypeError, ValueError):
        posts = followers = following = 0

    indicators = []
    if profile.get("has_profile_pic") is False:
        indicators.append("No profile picture was reported for this account.")

    if len(username) >= 5:
        digit_ratio = sum(ch.isdigit() for ch in username) / len(username)
        if digit_ratio >= 0.30:
            indicators.append("The username contains a relatively high proportion of digits.")

    if full_name:
        name_digit_ratio = sum(ch.isdigit() for ch in full_name) / len(full_name)
        if name_digit_ratio >= 0.20:
            indicators.append("The display name contains several digits.")

    if not bio:
        indicators.append("The profile bio is empty or was not provided.")
    elif len(bio) < 10:
        indicators.append("The profile bio is very short.")

    if posts <= 2:
        indicators.append("The account has very few posts (2 or fewer).")

    if following >= 100 and followers > 0 and following > followers * 10:
        indicators.append("The following count is more than 10 times the follower count.")
    elif following >= 500 and followers == 0:
        indicators.append("The account follows many profiles but has no reported followers.")

    return indicators


def _build_detection_reasons(final_label, model_label, rule_result, profile):
    """Create label-aware explanations without presenting heuristics as proof."""
    rule_reasons = list(rule_result.get("reasons", []))
    indicators = _profile_indicators(profile)

    reasons = []
    if final_label == "Normal":
        reasons.append(
            "The ML model classified this profile as Normal based on its profile features."
        )
        if rule_reasons:
            reasons.extend(rule_reasons)
        else:
            reasons.append(
                "No scam warning signs were found in the username, bio or link."
            )
        if indicators:
            reasons.append("Points worth checking:")
            reasons.extend(indicators)

    elif final_label == "Suspicious":
        reasons.append(
            "The ML model classified this profile as Suspicious based on its profile features."
        )
        reasons.extend(rule_reasons)
        if indicators:
            reasons.append("Warning signs in the profile:")
            reasons.extend(indicators)
        elif not rule_reasons:
            reasons.append(
                "No scam rule matched; the result comes from the profile numbers "
                "(followers, following, posts, username)."
            )

    else:  # Fake
        reasons.append(
            "The ML model classified this profile as Fake based on its profile features."
        )
        reasons.extend(rule_reasons)
        if indicators:
            reasons.append("Warning signs in the profile:")
            reasons.extend(indicators)
        elif not rule_reasons:
            reasons.append(
                "No scam rule matched; the result comes from the profile numbers "
                "(followers, following, posts, username)."
            )

    return reasons, indicators


def predict_features(profile):
    """Predict an Instagram account using the trained ML model and scam rules."""
    model = load_model()

    feature_row = features.profile_to_features(
        username=profile.get("username", ""),
        full_name=profile.get("full_name", ""),
        bio=profile.get("bio", ""),
        external_url=profile.get("external_url"),
        has_profile_pic=profile.get("has_profile_pic", True),
        is_private=profile.get("is_private", False),
        posts=profile.get("posts", 0),
        followers=profile.get("followers", 0),
        following=profile.get("following", 0)
    )
    model_input = features.build_model_input([feature_row])

    prediction = int(model.predict(model_input)[0])
    model_label = LABELS.get(prediction, "Unknown")
    raw_probabilities = model.predict_proba(model_input)[0]

    probabilities = {}
    for class_id, probability in zip(model.classes_, raw_probabilities):
        label = LABELS.get(int(class_id), "Unknown")
        probabilities[label] = round(float(probability) * 100, 2)

    rule_result = analyze_scam_rules(profile)
    final_label = model_label
    override_reasons = []

    if model_label == "Normal" and rule_result["rule_count"] >= 2:
        final_label = "Suspicious"
        override_reasons.append(
            "The final result was raised to Suspicious because two or more scam rules matched."
        )
    elif model_label == "Suspicious" and rule_result["has_strong_rule"]:
        final_label = "Fake"
        override_reasons.append(
            "The final result was raised to Fake because a strong scam warning rule matched."
        )

    reasons, indicators = _build_detection_reasons(
        final_label, model_label, rule_result, profile
    )
    reasons.extend(override_reasons)

    return {
        "username": profile.get("username", "Unknown"),
        "label": final_label,
        "model_label": model_label,
        "probabilities": probabilities,
        "reasons": reasons,
        "profile_indicators": indicators,
        "matched_rules": rule_result.get("matched_rules", []),
        "rule_strength": rule_result.get("strength", "none"),
        "profile": profile
    }


def check_account(value):
    """Fetch a public Instagram profile and predict its category."""
    profile = fetch_profile(value)
    return predict_features(profile)


def predict_bulk(accounts):
    """Check multiple Instagram accounts (usernames or profile dictionaries)."""
    results = []
    for account in accounts:
        try:
            result = predict_features(account) if isinstance(account, dict) else check_account(account)
            results.append(result)
        except (FetchError, ValueError, FileNotFoundError) as error:
            results.append({
                "username": str(account),
                "label": "Error",
                "model_label": None,
                "probabilities": {},
                "reasons": [str(error)],
                "profile": None
            })
    return results
