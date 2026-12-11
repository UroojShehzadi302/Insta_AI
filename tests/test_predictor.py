
from src import predictor


class DummyModel:
    """A simple fake model for testing."""

    classes_ = [0, 1, 2]

    def __init__(self, prediction=0):
        self.prediction = prediction

    def predict(self, data):
        return [self.prediction]

    def predict_proba(self, data):
        return [[0.8, 0.1, 0.1]]


def setup_mock(monkeypatch, prediction=0):
    """Replace the real ML model and feature functions."""

    model = DummyModel(prediction)

    monkeypatch.setattr(
        predictor, "load_model", lambda: model
    )

    monkeypatch.setattr(
        predictor.features,
        "profile_to_features",
        lambda **profile: {}
    )

    monkeypatch.setattr(
        predictor.features,
        "build_model_input",
        lambda rows, caps=None: [[0]]
    )


def test_normal_prediction(monkeypatch):
    setup_mock(monkeypatch, prediction=0)

    profile = {
        "username": "normal_user",
        "bio": "I love photography",
        "posts": 50
    }

    result = predictor.predict_features(profile)

    assert result["model_label"] == "Normal"
    assert result["label"] == "Normal"


def test_normal_changed_to_suspicious(monkeypatch):
    setup_mock(monkeypatch, prediction=0)

    profile = {
        "username": "shop123",
        "bio": "Double money, pay first",
        "posts": 10
    }

    result = predictor.predict_features(profile)

    assert result["model_label"] == "Normal"
    assert result["label"] == "Suspicious"


def test_suspicious_changed_to_fake(monkeypatch):
    setup_mock(monkeypatch, prediction=1)

    profile = {
        "username": "shop123",
        "bio": "Pay first through Easypaisa",
        "posts": 10
    }

    result = predictor.predict_features(profile)

    assert result["model_label"] == "Suspicious"
    assert result["label"] == "Fake"


def test_bulk_prediction(monkeypatch):
    setup_mock(monkeypatch, prediction=0)

    accounts = [
        {
            "username": "user_one",
            "bio": "Photography lover",
            "posts": 30
        },
        {
            "username": "user_two",
            "bio": "Travel lover",
            "posts": 20
        }
    ]

    results = predictor.predict_bulk(accounts)

    assert len(results) == 2
    assert results[0]["label"] == "Normal"
    assert results[1]["label"] == "Normal"


def test_check_account(monkeypatch):
    setup_mock(monkeypatch, prediction=0)

    profile = {
        "username": "test_user",
        "bio": "I love nature",
        "posts": 25
    }

    monkeypatch.setattr(
        predictor, "fetch_profile", lambda value: profile
    )

    result = predictor.check_account("test_user")

    assert result["username"] == "test_user"
    assert result["label"] == "Normal"
