
import re


# Words related to outside payments
PAYMENT_KEYWORDS = [
    "whatsapp", "cash app", "cashapp",
    "easypaisa", "jazzcash",
    "bank transfer", "bank account",
    "advance payment", "pay first",
    "send payment"
]

# Too-good-to-be-true offers
FAKE_OFFER_KEYWORDS = [
    "guaranteed", "double money",
    "crypto investment", "free iphone",
    "giveaway", "prize fee",
    "100% profit", "investment return"
]

# Suspicious links
SUSPICIOUS_LINKS = [
    "bit.ly", "tinyurl", "wa.me", "t.me"
]

# Common brands used for impersonation checks
BRANDS = [
    "nike", "adidas", "apple", "samsung",
    "zara", "gucci", "dior", "puma"
]

PROMOTIONAL_KEYWORDS = [
    "shop", "order", "buy now",
    "dm to buy", "delivery", "sale",
    "available", "products"
]


def analyze_scam_rules(profile):
    """
    Analyze an Instagram profile and identify
    possible scam-related warning signs.
    """

    username = str(profile.get("username", "")).lower()
    bio = str(profile.get("bio", "")).lower()
    external_url = str(profile.get("external_url", "")).lower()

    text = username + " " + bio + " " + external_url

    posts = profile.get("posts", 0)

    # Handle missing or invalid post counts
    try:
        posts = int(posts)
    except (TypeError, ValueError):
        posts = 0

    matched_rules = []
    reasons = []
    strong_rule = False

    # Rule 1: Outside payment requests
    if any(word in text for word in PAYMENT_KEYWORDS):
        matched_rules.append("outside_payment")
        reasons.append(
            "Profile mentions outside payment methods or advance payment."
        )
        strong_rule = True

    # Rule 2: Unrealistic offers
    if any(word in text for word in FAKE_OFFER_KEYWORDS):
        matched_rules.append("fake_offer")
        reasons.append(
            "Profile contains unrealistic offers or profit claims."
        )
        strong_rule = True

    # Rule 3: Suspicious links
    if any(link in text for link in SUSPICIOUS_LINKS):
        matched_rules.append("suspicious_link")
        reasons.append(
            "Profile contains a potentially suspicious external link."
        )
        strong_rule = True

    # Rule 4: Possible brand impersonation
    has_brand = any(brand in username or brand in bio for brand in BRANDS)
    has_promotion = any(
        word in text for word in ["sale", "official", "deals"]
    )
    has_digits = bool(re.search(r"\d", username))

    if has_brand and has_promotion and has_digits:
        matched_rules.append("brand_copying")
        reasons.append(
            "Username may be copying a brand using promotional terms and numbers."
        )
        strong_rule = True

    # Rule 5: Empty shop
    is_shop = any(word in bio for word in PROMOTIONAL_KEYWORDS)

    if posts <= 2 and is_shop:
        matched_rules.append("empty_shop")
        reasons.append(
            "Account has very few posts but uses promotional selling language."
        )

    # Determine overall rule strength
    if strong_rule:
        strength = "strong"
    elif matched_rules:
        strength = "medium"
    else:
        strength = "none"

    return {
        "matched_rules": matched_rules,
        "reasons": reasons,
        "rule_count": len(matched_rules),
        "has_strong_rule": strong_rule,
        "strength": strength
    }
