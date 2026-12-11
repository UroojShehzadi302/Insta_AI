
from src.scam_rules import analyze_scam_rules


def test_outside_payment_rule():
    profile = {
        "username": "shop123",
        "bio": "Pay through Easypaisa",
        "posts": 10
    }

    result = analyze_scam_rules(profile)

    assert "outside_payment" in result["matched_rules"]
    assert result["has_strong_rule"] is True


def test_fake_offer_rule():
    profile = {
        "username": "offers",
        "bio": "Double money guaranteed",
        "posts": 10
    }

    result = analyze_scam_rules(profile)

    assert "fake_offer" in result["matched_rules"]


def test_suspicious_link_rule():
    profile = {
        "username": "user123",
        "bio": "Visit my link",
        "external_url": "https://bit.ly/example",
        "posts": 10
    }

    result = analyze_scam_rules(profile)

    assert "suspicious_link" in result["matched_rules"]


def test_empty_shop_rule():
    profile = {
        "username": "newshop",
        "bio": "Shop now, order today",
        "posts": 1
    }

    result = analyze_scam_rules(profile)

    assert "empty_shop" in result["matched_rules"]


def test_normal_profile():
    profile = {
        "username": "normal_user",
        "bio": "I love photography and travelling",
        "posts": 50
    }

    result = analyze_scam_rules(profile)

    assert result["rule_count"] == 0
    assert result["strength"] == "none"
